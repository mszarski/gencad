"""Dimensioned engineering drawings of our parts with SolidCraft (https://github.com/tangency-labs/solidcraft), with the
list of every dimension placed (its kind and true value), for drawing -> CAD training data and dimension-reading tests.

Style v4 fixes:
  - Orthographic views render with `visible_hidden` + `tangent_edges: show` so interiors, shells, blind pockets,
    counterbores, and fillets are actually visible; isometric view renders `shaded_visible` + `tangent_edges: show`.
  - Scale-relative geometric tolerances (instead of hardcoded 0.1 / 0.5 mm) so 10 mm and 500 mm parts work identically.
  - Fallback candidate edges on repeated-hole ("NX Ød") callouts so one rejected edge doesn't drop the group diameter.
  - Alternating +/- `offset_mm` across both sides of each view so parallel dimensions don't collide in one pile.
  - Temporary STEP files live inside `TemporaryDirectory` (zero `/tmp` leaks), and exported PNGs are optionally cropped
    around drawn content so ~70 % of visual tokens aren't wasted on blank paper border.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mm.sysutil import usable_cpus  # noqa: E402

# view label -> (axis it looks along, horizontal axis, vertical axis) in SolidCraft's standard views
VIEWS = {"Front": (1, 0, 2), "Above Front": (2, 0, 1), "Right of Front": (0, 1, 2)}


def _run(cli, cmds, tmp, tag, extra=()):
    js, out = os.path.join(tmp, f"{tag}.json"), os.path.join(tmp, f"{tag}.out")
    json.dump({"commands": cmds}, open(js, "w"))
    p = subprocess.run([cli, "run", js, "--results", "--quiet", "--json-out", out, *extra],
                       capture_output=True, text=True, timeout=300)
    try:
        o = json.load(open(out))
    except Exception:  # noqa: BLE001
        o = {"error": {"step": -1, "error": (p.stderr or p.stdout)[-300:]}}
    return o


def _edge_points(shape, n=24):
    """Points sampled along every edge (B-rep vertices alone miss the extremes of round parts)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Circle
    pts = []
    for e in shape.Edges():
        try:
            ad = BRepAdaptor_Curve(e.wrapped)
            if ad.GetType() == GeomAbs_Circle:
                c = ad.Circle()
                cen, r = np.array(c.Location().Coord()), c.Radius()
                nrm = np.array(c.Axis().Direction().Coord())
                if e.IsClosed():                     # exact extremes of a full circle along each axis
                    for j in range(3):
                        u = np.eye(3)[j] - nrm[j] * nrm
                        if np.linalg.norm(u) > 1e-9:
                            u = u / np.linalg.norm(u)
                            pts += [tuple(cen + r * u), tuple(cen - r * u)]
                    pts += [e.positionAt(t).toTuple() for t in np.linspace(0, 1, n)]
                else:
                    pts += [e.positionAt(t).toTuple() for t in np.linspace(0, 1, 4 * n)]
            else:
                pts += [e.positionAt(t).toTuple() for t in np.linspace(0, 1, n)]
        except Exception:  # noqa: BLE001
            pass
    return np.array(pts)


def choose_dims(shape, rng, max_circles=8, max_arcs=3, max_levels=2, max_per_centre=3):
    """-> list of (view label, kind params, record[, fallback_edges]) chosen from the B-rep of a cadquery shape."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Circle
    pts = _edge_points(shape)
    verts = np.array([v.toTuple() for v in shape.Vertices()])
    if len(pts) < 2 or len(verts) < 1:
        return []
    lo, hi = pts.min(0), pts.max(0)                  # the part's true extent (edges sampled, circle extremes exact)
    span = hi - lo
    smax = max(float(span.max()), 1e-6)
    tol = max(1e-4 * smax, 1e-6)
    cen_quantum = max(5e-4 * smax, 1e-5)             # scale-relative centre & radius quantization (works at 10 mm and 500 mm)
    rad_quantum = max(1e-4 * smax, 1e-5)
    min_hole_off = 0.0025 * smax                     # 0.5 mm on a 200 mm part -> 0.025 mm on a 10 mm part
    out = []

    def q_val(x, q):
        return round(float(x) / q) * q

    def corner(axis, side):                          # a B-rep vertex at the true min / max of one axis
        sel = verts[np.abs(verts[:, axis] - (lo if side == 0 else hi)[axis]) <= tol]
        return sel[np.argmin(np.linalg.norm(sel - lo, axis=1))] if len(sel) else None

    big = {}                                         # per axis: a full circle seen edge-on whose diameter is the span
    for e in shape.Edges():
        ad = BRepAdaptor_Curve(e.wrapped)
        if ad.GetType() != GeomAbs_Circle or not e.IsClosed():
            continue
        c = ad.Circle()
        nrm = np.array(c.Axis().Direction().Coord())
        k = int(np.argmax(np.abs(nrm)))
        if abs(abs(nrm[k]) - 1) > 1e-6:
            continue
        for axis in range(3):
            if axis != k and abs(2 * c.Radius() - span[axis]) <= 2 * tol:
                big.setdefault(axis, (k, e.positionAt(0.5).toTuple()))

    cyl = {}                                         # per axis, per side: a cylindrical face whose outline is the extreme
    for f in shape.Faces():
        if f.geomType() != "CYLINDER":
            continue
        try:
            from OCP.BRepAdaptor import BRepAdaptor_Surface
            cy = BRepAdaptor_Surface(f.wrapped).Cylinder()
            nrm = np.array(cy.Axis().Direction().Coord())
            cen, r = np.array(cy.Location().Coord()), cy.Radius()
            fp = f.positionAt(0.5, 0.5).toTuple()
        except Exception:  # noqa: BLE001
            continue
        k = int(np.argmax(np.abs(nrm)))
        if abs(abs(nrm[k]) - 1) > 1e-6:
            continue
        for axis in range(3):
            if axis == k:
                continue
            if abs(cen[axis] - r - lo[axis]) <= 2 * tol:
                cyl.setdefault((axis, 0), (k, fp))
            if abs(cen[axis] + r - hi[axis]) <= 2 * tol:
                cyl.setdefault((axis, 1), (k, fp))

    levels = {0: set(), 1: set(), 2: set()}          # flat faces square to an axis, strictly inside the part
    for f in shape.Faces():
        if f.geomType() != "PLANE":
            continue
        try:
            nrm = np.array(f.normalAt().toTuple())
            c = np.array(f.Center().toTuple())
        except Exception:  # noqa: BLE001
            continue
        k = int(np.argmax(np.abs(nrm)))
        if abs(abs(nrm[k]) - 1) < 1e-6 and min(c[k] - lo[k], hi[k] - c[k]) > 0.02 * span[k]:
            levels[k].add(q_val(c[k], rad_quantum))

    axes = {0: ("Front", "horizontal"), 2: ("Front", "vertical"), 1: ("Right of Front", "horizontal")}
    chained_axes = set()
    for axis, (view, d) in axes.items():
        if span[axis] <= 1e-5 * smax:
            continue
        a, b = corner(axis, 0), corner(axis, 1)
        rec = {"kind": "overall", "axis": "xyz"[axis], "value": float(span[axis])}
        if a is not None and b is not None:
            # Style v5: on ~45% of axes with interior steps, omit the explicit overall callout in favor of a chain stack
            cands_L = sorted(L for L in levels[axis] if min(L - lo[axis], hi[axis] - L) > 0.08 * span[axis])
            mid_pts, mid_vals = [], [float(lo[axis])]
            if cands_L and rng.random() < 0.45:
                for L in cands_L:
                    if L - mid_vals[-1] >= 0.08 * span[axis] and hi[axis] - L >= 0.08 * span[axis] and len(mid_pts) < 3:
                        on = verts[np.abs(verts[:, axis] - L) <= max(2 * tol, rad_quantum * 2)]
                        if len(on):
                            pt_m = on[np.argmin(np.linalg.norm(on - lo, axis=1))]
                            mid_pts.append(pt_m.tolist())
                            mid_vals.append(float(pt_m[axis]))
            if mid_pts:
                mid_vals.append(float(hi[axis]))
                segs = [round(mid_vals[i + 1] - mid_vals[i], 4) for i in range(len(mid_vals) - 1)]
                lin_fb = {"linear": {"a": a.tolist(), "b": b.tolist(), "direction": d}}
                out.append((view, {"chain": {"points": [a.tolist(), *mid_pts, b.tolist()], "direction": d}},
                            {"kind": "chain_overall", "axis": "xyz"[axis], "value": float(span[axis]),
                             "segments": segs, "_fallback_linear": lin_fb}))
                chained_axes.add(axis)
            else:
                out.append((view, {"linear": {"a": a.tolist(), "b": b.tolist(), "direction": d}}, rec))
        elif axis in big:                            # a round part: the edge-on circle's line, in a view that sees it so
            k, pt = big[axis]
            v2 = next((v for v, (look, h, vv) in VIEWS.items() if look != k and look != axis and axis in (h, vv)), None)
            if v2:
                dd = "horizontal" if VIEWS[v2][1] == axis else "vertical"
                out.append((v2, {"length": {"edge": list(pt), "direction": dd}}, rec))
        elif (axis, 0) in cyl and (axis, 1) in cyl and cyl[(axis, 0)][0] == cyl[(axis, 1)][0]:
            k = cyl[(axis, 0)][0]                    # rounded ends: between the two end cylinders' far outlines
            v2 = next((v for v, (look, h, vv) in VIEWS.items() if look != k and look != axis and axis in (h, vv)), None)
            if v2 and cyl[(axis, 0)][1] != cyl[(axis, 1)][1]:
                dd = "horizontal" if VIEWS[v2][1] == axis else "vertical"
                out.append((v2, {"silhouettes": {"a": {"face": list(cyl[(axis, 0)][1]), "side": "far"},
                                                 "b": {"face": list(cyl[(axis, 1)][1]), "side": "far"},
                                                 "direction": dd}}, rec))
    for axis, (view, d) in axes.items():
        if axis in chained_axes:
            continue
        L_ = sorted(levels[axis])
        rng.shuffle(L_)
        for L in L_[:max_levels]:
            on = verts[np.abs(verts[:, axis] - L) <= max(2 * tol, rad_quantum * 2)]
            a = corner(axis, 0)
            if not len(on) or a is None:
                continue
            b = on[np.argmin(np.linalg.norm(on - lo, axis=1))]
            out.append((view, {"linear": {"a": a.tolist(), "b": b.tolist(), "direction": d}},
                        {"kind": "level", "axis": "xyz"[axis], "value": float(L - lo[axis])}))
    circles, arcs, seen = [], [], {}
    for e in shape.Edges():
        ad = BRepAdaptor_Curve(e.wrapped)
        if ad.GetType() != GeomAbs_Circle:
            continue
        c = ad.Circle()
        ax = np.array(c.Axis().Direction().Coord())
        k = int(np.argmax(np.abs(ax)))
        if abs(abs(ax[k]) - 1) > 1e-6:
            continue
        cen = np.array(c.Location().Coord())
        view = next(v for v, (look, _, _) in VIEWS.items() if look == k)
        pt = e.positionAt(0.5).toTuple()
        key = (view, tuple(q_val(v, cen_quantum) for v in np.delete(cen, k)))
        radii = seen.setdefault(key, set())
        rq = q_val(c.Radius(), rad_quantum)
        if rq in radii or len(radii) >= max_per_centre:
            continue
        radii.add(rq)
        (circles if e.IsClosed() else arcs).append((view, k, cen, c.Radius(), pt, len(radii) == 1, rq))
    main = {}                                        # per view: the largest full circle (datum for round parts)
    for view, k, cen, r, pt, first, _ in circles:
        if view not in main or r > main[view][1]:
            main[view] = (cen, r, pt)
    rng.shuffle(circles)
    rng.shuffle(arcs)
    groups, group_pts = {}, {}
    for view, k, cen, r, pt, first, rq in circles:
        groups.setdefault((view, rq), []).append(cen)
        group_pts.setdefault((view, rq), []).append(list(pt))
    called, called_n = set(), {}
    for view, k, cen, r, pt, first, rq in circles[:max_circles]:
        n_same = len(groups[(view, rq)])
        if n_same > 1:                               # repeated holes: one "4X Ø6.0" callout (with fallback edges!)
            if (view, rq) in called and called_n.get((view, rq), 0) >= 2:
                continue
            if (view, rq) not in called:
                called.add((view, rq))
                alts = [p for p in group_pts[(view, rq)] if p != list(pt)]
                out.append((view, {"radial": {"edge": list(pt), "diameter": True}},
                            {"kind": "diameter", "value": 2 * r, "count": n_same, "_alt_edges": alts}))
            called_n[(view, rq)] = called_n.get((view, rq), 0) + 1
        else:
            out.append((view, {"radial": {"edge": list(pt), "diameter": True}},
                        {"kind": "diameter", "value": 2 * r}))
        if not first:
            continue
        _, h, v = VIEWS[view]
        for ax, d in ((h, "horizontal"), (v, "vertical")):
            a = corner(ax, 0)
            if a is not None:
                ref, aa, kind = a[ax], a.tolist(), "hole_position"
            elif view in main and not np.allclose(main[view][0], cen):
                ref, aa, kind = main[view][0][ax], {"centre": list(main[view][2])}, "hole_centre_distance"
            else:
                continue
            if abs(cen[ax] - ref) > min_hole_off:
                out.append((view, {"linear": {"a": aa, "b": {"centre": list(pt)}, "direction": d}},
                            {"kind": kind, "axis": "xyz"[ax], "value": float(abs(cen[ax] - ref))}))
    rad_q = max(1e-3 * smax, 0.05)
    radii = [round(round(r / rad_q) * rad_q, 3) for *_, r, _, _, _ in arcs]
    common = max(set(radii), key=radii.count) if radii else None
    if common is not None and radii.count(common) >= 3 and rng.random() < 0.7:
        out.append(("NOTE", f"ALL RADII {common:g} UNLESS OTHERWISE MARKED", {"kind": "note_radius", "value": common}))
        arcs = [a for a in arcs if round(round(a[3] / rad_q) * rad_q, 3) != common]
    for view, k, cen, r, pt, _, _ in arcs[:max_arcs]:
        out.append((view, {"radial": {"edge": list(pt)}}, {"kind": "radius", "value": r}))
    return out


def _slots(keep):
    """-> per dimension its index among the same-view dims of its family (linear/chain: per direction; radial)."""
    seen, out = {}, []
    for v, kind, _ in keep:
        fam = (v, "radial") if "radial" in kind else (v, next(iter(kind.values())).get("direction", "aligned"))
        out.append(seen.get(fam, 0))
        seen[fam] = seen.get(fam, 0) + 1
    return out


def _place(view_id, kind, rec, i, decimals):
    """dimension.add params with alternating-side staggered placement so labels do not collide, and 'NX' callouts."""
    p = {"view": view_id, "kind": kind, "decimals": decimals}
    if "radial" in kind:
        sx = 1 if i % 2 == 0 else -1
        sy = 1 if (i // 2) % 2 == 0 else -1
        p["text"] = {"at": [sx * (28 + 9 * (i // 2)), sy * (22 + 9 * (i // 2))]}
    else:
        sign = 1 if i % 2 == 0 else -1
        p["offset_mm"] = sign * (10 + 9 * (i // 2))      # split parallel dims across both sides of the view
    if rec.get("count", 1) > 1:
        p["override_text"] = f"{rec['count']}X \u00d8{rec['value']:.{decimals}f}"
    return p


def _pick_iso_scale(max_model_mm: float, avail_paper_mm: float) -> str:
    presets = [(5.0, "5:1"), (2.0, "2:1"), (1.0, "1:1"), (0.5, "1:2"), (0.2, "1:5"), (0.1, "1:10")]
    for fac, txt in presets:
        if max_model_mm * fac <= avail_paper_mm:
            return txt
    return "1:20"


def _has_sheet_bend_signature(shape) -> bool:
    """Fast (<0.5 ms) B-rep pre-check for concentric inner/outer bend cylinders before calling SolidCraft sheet.recognize."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    cyls = []
    faces = shape.Faces()
    if len(faces) > 120:
        return False
    for f in faces:
        if f.geomType() != "CYLINDER":
            continue
        try:
            cy = BRepAdaptor_Surface(f.wrapped).Cylinder()
            du = abs(BRepAdaptor_Surface(f.wrapped).LastUParameter() - BRepAdaptor_Surface(f.wrapped).FirstUParameter())
            if 0.35 <= du <= 2.8:
                cyls.append((np.array(cy.Location().Coord()), np.array(cy.Axis().Direction().Coord()), float(cy.Radius())))
        except Exception:  # noqa: BLE001
            pass
    for i in range(len(cyls)):
        c1, a1, r1 = cyls[i]
        for j in range(i + 1, len(cyls)):
            c2, a2, r2 = cyls[j]
            if abs(abs(np.dot(a1, a2)) - 1.0) < 1e-3:
                d_perp = np.linalg.norm((c2 - c1) - np.dot(c2 - c1, a1) * a1)
                if d_perp < 1e-2 and 0.4 <= abs(r2 - r1) <= 25.0:
                    return True
    return False


def _try_flat_pattern_sheet(cli, step, shape, dims, rng, tmp):
    """Style v5 Upgrade 3: build a 2D flat-pattern + folded orthographic + top-right shaded iso sheet with bend notes."""
    o0 = _run(cli, [{"command": "file.insert_step", "params": {"path": os.path.abspath(step)}}], tmp, "sm_ins")
    if not isinstance(o0, list) or not o0[0].get("bodies"):
        return None
    bname = o0[0]["bodies"][0]
    sc = os.path.join(tmp, "sm.sc")
    o_sm = _run(cli, [
        {"command": "file.insert_step", "params": {"path": os.path.abspath(step)}},
        {"command": "sheet.recognize", "params": {"body": bname, "new_rule": "auto_sm"}},
        {"command": "sheet.flat_pattern", "params": {}},
        {"command": "drawing.create", "params": {"standard_views": False, "units": "mm",
                                                 "projection": rng.choice(["first", "third"]),
                                                 "first_sheet_paper": {"size": {"standard": "a2"},
                                                                       "orientation": "landscape"}}},
    ], tmp, "sm_rec", ("--save", sc))
    if not isinstance(o_sm, list):
        return None
    fp = o_sm[2]
    bends = fp.get("bends") or []
    if not bends:
        return None
    dr = o_sm[-1]
    sh_name = dr["sheets"][0]["name"]
    bb = shape.BoundingBox()
    flat_sz = fp.get("flat_size_mm") or [bb.xlen, bb.ylen, bb.zlen]
    sc_flat = _pick_iso_scale(max(float(flat_sz[0]), float(flat_sz[1])), 210.0)
    sc_fold = _pick_iso_scale(max(bb.xlen, bb.ylen, bb.zlen), 130.0)
    iso_dir = rng.choice(["iso", "iso_front_left"])
    sc2 = os.path.join(tmp, "sm_v.sc")
    o_v = _run(cli, [
        {"command": "drawing.open", "params": {"drawing": dr["id"]}},
        {"command": "drawing.view.flat", "params": {"sheet": sh_name, "scale": sc_flat, "position_mm": [175.0, 290.0]}},
        {"command": "drawing.view.base", "params": {"sheet": sh_name, "view": "front", "scale": sc_fold,
                                                    "position_mm": [145.0, 120.0],
                                                    "visual_style": "visible_hidden", "tangent_edges": "show"}},
        {"command": "drawing.view.base", "params": {"sheet": sh_name, "view": "right", "scale": sc_fold,
                                                    "position_mm": [305.0, 120.0],
                                                    "visual_style": "visible_hidden", "tangent_edges": "show"}},
        {"command": "drawing.view.base", "params": {"sheet": sh_name, "view": iso_dir, "scale": sc_fold,
                                                    "position_mm": [465.0, 295.0],
                                                    "visual_style": "shaded_visible", "tangent_edges": "show"}},
        {"command": "drawing.inspect", "params": {}},
    ], tmp, "sm_views", ("--in", sc, "--save", sc2))
    if not isinstance(o_v, list):
        return None
    dr_full = o_v[-1]
    views = dr_full["sheets"][0]["views"]
    vid = {}
    for v in views:
        lbl = str(v.get("label", "")).lower()
        if v["kind"] == "base" and lbl == "front":
            vid["Front"] = v["id"]
        elif v["kind"] == "base" and lbl == "right":
            vid["Right of Front"] = v["id"]
    t_mm = round(float(fp.get("thickness", 2.0)), 2)
    bend_lines = [f"ALL MEASUREMENTS MM", f"SHEET THICKNESS {t_mm:g}"]
    bend_angs = []
    for b in bends[:6]:
        ang = round(float(b["angle_deg"]), 1)
        rad = round(float(b["radius"]), 2)
        d_str = str(b.get("direction", "up")).upper()
        bend_lines.append(f"BEND {b['bend']}: {d_str} {ang:g}\u00b0 R{rad:g}")
        bend_angs.append(ang if d_str == "UP" else -ang)
    sm_rec = {"kind": "sheet_metal", "thickness": t_mm, "bends": bend_angs,
              "bend_radius": round(float(bends[0]["radius"]), 2)}
    return {"sc": sc2, "dr_id": dr["id"], "sheet_name": sh_name, "vid": vid, "paper": "a2",
            "extra_note": "\n".join(bend_lines), "sm_rec": sm_rec}


def make(args):
    r = _make(args)
    if "collapsed curve" in str(r.get("error", "")):
        r = _make(args, paper="a4")
    return r


def _make(args, paper=None):
    src, name, cli, out_dir, seed, dpi, do_crop = args[:7] if len(args) >= 7 else (*args, True)
    import cadquery as cq
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory() as tmp:
        if src.lower().endswith((".step", ".stp")) and os.path.exists(src):
            step = src
            shape = cq.importers.importStep(step).val()
        else:                                             # CadQuery source: build inside tmp so /tmp never leaks
            from mm.cadquery_io import run_cadquery
            shape = run_cadquery(src)
            if shape is None:
                return {"name": name, "error": "program does not build"}
            step = os.path.join(tmp, f"{name}.step")
            cq.exporters.export(cq.Workplane().add(shape), step)
        dims = choose_dims(shape, rng)

        # Style v5 Upgrade 3: 2D flat-pattern + bend-table sheet for constant-thickness bent sheet metal (~65% rate)
        sm_info = None
        if paper is None and rng.random() < 0.65 and _has_sheet_bend_signature(shape):
            sm_info = _try_flat_pattern_sheet(cli, step, shape, dims, rng, tmp)

        extra_cmds = []
        sm_records = []
        if sm_info is not None:
            paper = sm_info["paper"]
            sc = sm_info["sc"]
            dr_id = sm_info["dr_id"]
            sheet_name = sm_info["sheet_name"]
            vid = sm_info["vid"]
            iso_id = None
            sm_records.append(sm_info["sm_rec"])
            extra_cmds.append({"command": "drawing.note.add",
                               "params": {"anchor": {"sheet": sheet_name}, "content": sm_info["extra_note"],
                                          "at": [35.0, 185.0], "cap_mm": 3.4}})
        else:
            sc = os.path.join(tmp, "d.sc")
            paper = paper or rng.choices(["a2", "a3", "a4"], weights=[0.45, 0.40, 0.15])[0]
            o = _run(cli, [{"command": "file.insert_step", "params": {"path": os.path.abspath(step)}},
                           {"command": "drawing.create", "params": {
                               "standard_views": True, "units": "mm", "projection": rng.choice(["first", "third"]),
                               "first_sheet_paper": {"size": {"standard": paper}, "orientation": "landscape"}}},
                           {"command": "drawing.scene", "params": {"sheet": "Sheet 1"}}],
                     tmp, "p1", ("--save", sc))
            if isinstance(o, dict):
                return {"name": name, "error": str(o.get("error"))[:200]}
            dr = o[1]
            dr_id = dr["id"]
            sheet = dr["sheets"][0]
            sheet_name = sheet["name"]
            vid, iso_id = {}, None
            for v in sheet["views"]:
                lbl = str(v.get("label", "")).lower()
                if v["kind"] == "base" and lbl.startswith("iso"):
                    iso_id = v["id"]
                elif v["kind"] == "base":
                    vid["Front"] = v["id"]
                elif v.get("side") in ("above", "below"):
                    vid["Above Front"] = v["id"]
                elif v.get("side") in ("left", "right"):
                    vid["Right of Front"] = v["id"]

            # Style v5 Upgrade 2: hatched SECTION A-A and zoomed DETAIL B views in open right-half sheet space
            scene_views = o[-1].get("views", []) if isinstance(o[-1], dict) else []
            vx_max = max((float(sv["boundary_mm"]["max"][0]) for sv in scene_views if "boundary_mm" in sv), default=280.0)
            w_mm, h_mm = {"a2": (594.0, 420.0), "a3": (420.0, 297.0), "a4": (297.0, 210.0)}[paper]
            bb = shape.BoundingBox()
            if vx_max + 115.0 < w_mm - 20.0:
                rx_place = round(0.5 * (vx_max + 25.0 + w_mm - 25.0), 1)
                sec_parent = vid.get("Above Front") or vid.get("Front")
                if sec_parent and len(shape.Faces()) >= 7 and rng.random() < 0.42:
                    half_w = round(0.62 * max(bb.xlen, 10.0), 2)
                    sec_cmd = {"command": "drawing.view.section", "params": {
                        "parent": sec_parent,
                        "line": {"kind": "full", "points": [[-half_w, 0.0], [half_w, 0.0]],
                                 "arrows": rng.choice(["left", "right"])},
                        "place": {"at": [rx_place, round(0.70 * h_mm, 1)]},
                    }}
                    sc_sec = os.path.join(tmp, "d_sec.sc")
                    if isinstance(_run(cli, [{"command": "drawing.open", "params": {"drawing": dr_id}}, sec_cmd],
                                       tmp, "p_sec", ("--in", sc, "--save", sc_sec)), list):
                        sc = sc_sec
                if "Front" in vid and rng.random() < 0.25:
                    det_r = round(0.20 * max(bb.xlen, bb.zlen, 10.0), 2)
                    det_cmd = {"command": "drawing.view.detail", "params": {
                        "parent": vid["Front"],
                        "boundary": {"circle": {"centre": [round(0.18 * bb.xlen, 2), 0.0], "radius": det_r}},
                        "place": {"at": [rx_place, round(0.38 * h_mm, 1)]},
                    }}
                    sc_det = os.path.join(tmp, "d_det.sc")
                    if isinstance(_run(cli, [{"command": "drawing.open", "params": {"drawing": dr_id}}, det_cmd],
                                       tmp, "p_det", ("--in", sc, "--save", sc_det)), list):
                        sc = sc_det

        width_mm = {"a2": 594, "a3": 420, "a4": 297}[paper]
        dpi = dpi or int(round(2800 / (width_mm / 25.4)))            # higher base DPI before cropping
        notes = [d for d in dims if d[0] == "NOTE"]
        vals = [rec["value"] for v, _, rec in dims if v != "NOTE"]
        decimals = 0 if vals and all(abs(x - round(x)) < 0.01 for x in vals) else rng.choices([1, 2], [0.7, 0.3])[0]
        keep = [[v, dict(kind), dict(rec)] for v, kind, rec in dims if v in vid]
        png = os.path.abspath(os.path.join(out_dir, f"{name}.png"))
        style_cmds = []
        if sm_info is None and "Front" in vid:
            style_cmds.append({"command": "drawing.view.edit",
                               "params": {"view": vid["Front"], "set": {"visual_style": "visible_hidden",
                                                                        "tangent_edges": "show"}}})
        if iso_id:
            style_cmds.append({"command": "drawing.view.edit",
                               "params": {"view": iso_id, "set": {"visual_style": "shaded_visible",
                                                                  "tangent_edges": "show"}}})
        n_pre = 1 + len(style_cmds)
        for _ in range(18):                          # drop or swap refused dimensions one at a time
            cmds = [{"command": "drawing.open", "params": {"drawing": dr_id}}, *style_cmds]
            cmds += [{"command": "drawing.dimension.add", "params": _place(vid[v], kind, rec, sl, decimals)}
                     for (v, kind, rec), sl in zip(keep, _slots(keep))]
            cmds += extra_cmds
            cmds += [{"command": "drawing.note.add", "params": {
                "anchor": {"sheet": sheet_name}, "content": txt, "at": [25, 45 + 8 * j], "cap_mm": 3.5}}
                for j, (_, txt, _) in enumerate(notes)]
            cmds += [{"command": "drawing.export", "params": {"format": "png", "path": png, "dpi": dpi,
                                                              "sheet": sheet_name}}]
            o = _run(cli, cmds, tmp, "p2", ("--in", sc))
            if not isinstance(o, dict):
                break
            st = o.get("error", {}).get("step", -1)       # 1-based
            idx = st - n_pre - 1
            if not (0 <= idx < len(keep)):
                return {"name": name, "error": str(o.get("error"))[:200]}
            alts = keep[idx][2].get("_alt_edges") or []
            fb_lin = keep[idx][2].get("_fallback_linear")
            if alts and "radial" in keep[idx][1]:         # try another hole in the same NX pattern before dropping!
                nxt_edge = alts.pop(0)
                keep[idx][1] = {"radial": {**keep[idx][1]["radial"], "edge": nxt_edge}}
            elif fb_lin and "chain" in keep[idx][1]:      # fall back from chain stack to direct overall linear dim!
                keep[idx][1] = fb_lin
                keep[idx][2] = {"kind": "overall", "axis": keep[idx][2]["axis"], "value": keep[idx][2]["value"]}
            else:
                keep.pop(idx)
        else:
            return {"name": name, "error": "too many refused dimensions"}
        if do_crop and os.path.exists(png):
            from PIL import Image
            from mm.vlm_cad import crop_drawing_sheet
            im = crop_drawing_sheet(Image.open(png).convert("RGB"))
            im.save(png, optimize=True)
    clean_dims = [{**{k: val for k, val in rec.items() if not k.startswith("_")}, "view": v}
                  for v, _, rec in keep + notes] + [{**r, "view": "SHEET"} for r in sm_records]
    return {"name": name, "dims": clean_dims, "n_tried": len(dims), "paper": paper, "decimals": decimals,
            "sheet_metal": bool(sm_records)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default=None, help="folder of STEP files")
    ap.add_argument("--codes_parquet", default=None, help="or: parquet with uid, code (CadQuery programs)")
    ap.add_argument("--cli", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dpi", type=int, default=0, help="0: per sheet size, ~2800 px wide before crop")
    ap.add_argument("--crop", action="store_true", default=True, help="crop empty white margin around views/dims")
    ap.add_argument("--no_crop", dest="crop", action="store_false")
    ap.add_argument("--workers", type=int, default=usable_cpus())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from pebble import ProcessPool
    os.makedirs(a.out, exist_ok=True)
    codes = {}
    if a.codes_parquet:
        import pandas as pd
        T = pd.read_parquet(a.codes_parquet)
        T = T.sample(frac=1.0, random_state=a.seed).head(a.limit) if a.limit else T
        items = [(str(u).replace("/", "_"), c) for u, c in zip(T.uid, T.code)]
        codes = dict(items)
    else:
        files = sorted(f for f in os.listdir(a.steps) if f.lower().endswith((".step", ".stp")))
        random.Random(a.seed).shuffle(files)
        items = [(os.path.splitext(f)[0], os.path.join(a.steps, f)) for f in files[:a.limit]]
    res = {}
    with ProcessPool(max_workers=a.workers, max_tasks=100) as pool:
        futs = [(n, pool.schedule(make, args=((src, n, a.cli, a.out, a.seed + i, a.dpi, a.crop),), timeout=600))
                for i, (n, src) in enumerate(items)]
        for f, fu in futs:
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                r = {"name": f, "error": str(e)[:200]}
            res[r["name"]] = r
    ok = {k: v["dims"] for k, v in res.items() if "dims" in v}
    dec = {k: v.get("decimals", 1) for k, v in res.items() if "dims" in v}
    json.dump(ok, open(os.path.join(a.out, "dims.json"), "w"), indent=0)
    if codes:
        import pandas as pd
        pd.DataFrame([{"uid": k, "code": codes[k], "png": f"{k}.png", "dims": json.dumps(v), "decimals": dec[k]}
                      for k, v in ok.items()]
                     ).to_parquet(os.path.join(a.out, "drawings.parquet"))
    n = [len(v) for v in ok.values()]
    print(f"[draw] {len(ok)}/{len(res)} drawings, dims per drawing median {np.median(n) if n else 0}; errors: "
          f"{[v['error'][:80] for v in res.values() if 'error' in v][:5]}", flush=True)


if __name__ == "__main__":
    main()
