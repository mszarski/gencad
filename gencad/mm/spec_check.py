"""Deterministic B-rep specification consistency against a '# read: ...' drawing summary line.

Inspired by Parametric CAD Bench v3 (arXiv:2611.02659): instead of relying on shape consensus alone, programmatically
measure each built candidate solid's axis-aligned extents, coaxial hole/boss diameters and counts, fillet/torus radii,
planar step levels, and hole-to-edge offsets directly from OpenCascade surface adaptors (<1 ms/solid, no booleans), and
score compliance against the dimensions read off the drawing.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np


def parse_readout(line: str) -> dict:
    """Parse '# read: size ...; dia ...; r ...; levels ...; from edge ...; from centre ...' into structured checks."""
    spec = {"overall_xyz": None, "overall_axes": {}, "dias": [], "radii": [], "all_radius": None,
            "levels": [], "from_edge": [], "from_centre": []}
    if not line:
        return spec
    body = line.strip()
    if body.startswith("# read:"):
        body = body[7:].strip()
    for raw_seg in body.split(";"):
        seg = raw_seg.strip()
        if not seg:
            continue
        if seg.startswith("size "):
            rest = seg[5:].strip()
            if " x " in rest:
                nums = re.findall(r"[-+]?\d+(?:\.\d+)?", rest)
                if len(nums) == 3:
                    spec["overall_xyz"] = tuple(float(v) for v in nums)
            else:
                for ax, val in re.findall(r"\b([xyz])\s+([-+]?\d+(?:\.\d+)?)", rest):
                    spec["overall_axes"][ax] = float(val)
        elif seg.startswith("dia "):
            for item in seg[4:].split(","):
                item = item.strip()
                m = re.match(r"(?:(\d+)\s*[xX]\s*)?([-+]?\d+(?:\.\d+)?)", item)
                if m:
                    cnt = int(m.group(1)) if m.group(1) else 1
                    spec["dias"].append((cnt, float(m.group(2))))
        elif seg.startswith("r "):
            for item in seg[2:].split(","):
                item = item.strip()
                m_all = re.match(r"all\s+([-+]?\d+(?:\.\d+)?)", item)
                if m_all:
                    spec["all_radius"] = float(m_all.group(1))
                else:
                    m = re.match(r"([-+]?\d+(?:\.\d+)?)", item)
                    if m:
                        spec["radii"].append(float(m.group(1)))
        elif seg.startswith("levels "):
            for ax, val in re.findall(r"\b([xyz])\s+([-+]?\d+(?:\.\d+)?)", seg[7:]):
                spec["levels"].append((ax, float(val)))
        elif seg.startswith("from edge "):
            for ax, val in re.findall(r"\b([xyz])\s+([-+]?\d+(?:\.\d+)?)", seg[10:]):
                spec["from_edge"].append((ax, float(val)))
        elif seg.startswith("from centre "):
            for ax, val in re.findall(r"\b([xyz])\s+([-+]?\d+(?:\.\d+)?)", seg[12:]):
                spec["from_centre"].append((ax, float(val)))
        elif seg.startswith("chain "):
            for item in seg[6:].split(","):
                m = re.match(r"\s*([xyz])\s+([0-9.+ -]+)", item)
                if m:
                    ax = m.group(1)
                    vals = [float(v) for v in re.findall(r"\d+(?:\.\d+)?", m.group(2))]
                    if vals:
                        if spec["overall_xyz"] is None and ax not in spec["overall_axes"]:
                            spec["overall_axes"][ax] = float(sum(vals))
                        acc = 0.0
                        for v in vals[:-1]:
                            acc += v
                            spec["levels"].append((ax, acc))
        elif seg.startswith("sheet "):
            m_r = re.search(r"\br\s+([-+]?\d+(?:\.\d+)?)", seg)
            if m_r:
                spec["radii"].append(float(m_r.group(1)))
    return spec


def measure_shape(shape) -> dict | None:
    """Extract exact bbox extents, coaxial cylinders (diameters, counts, centres), fillet radii, and planar steps."""
    if shape is None:
        return None
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.TopoDS import TopoDS

    bb = shape.BoundingBox()
    mins = {"x": float(bb.xmin), "y": float(bb.ymin), "z": float(bb.zmin)}
    maxs = {"x": float(bb.xmax), "y": float(bb.ymax), "z": float(bb.zmax)}
    spans = {"x": float(bb.xlen), "y": float(bb.ylen), "z": float(bb.zlen)}
    diag = max(spans["x"], spans["y"], spans["z"], 1e-6)
    pos_q = max(1e-3 * diag, 0.02)

    plane_coords = {"x": set(), "y": set(), "z": set()}
    cyl_coaxial = defaultdict(lambda: [0.0, None, None, 0.0])  # key -> [sum_du, u_vec, p_perp, diam]
    arc_radii = []

    for f in shape.Faces():
        surf = BRepAdaptor_Surface(TopoDS.Face_s(f.wrapped))
        st = int(surf.GetType())
        if st == 0:  # PLANE
            pl = surf.Plane()
            n = pl.Axis().Direction()
            p = pl.Location()
            nx, ny, nz = n.X(), n.Y(), n.Z()
            if abs(nx) > 0.999:
                plane_coords["x"].add(round(p.X() / pos_q) * pos_q)
            elif abs(ny) > 0.999:
                plane_coords["y"].add(round(p.Y() / pos_q) * pos_q)
            elif abs(nz) > 0.999:
                plane_coords["z"].add(round(p.Z() / pos_q) * pos_q)
        elif st == 1:  # CYLINDER
            cyl = surf.Cylinder()
            r = float(cyl.Radius())
            d = 2.0 * r
            du = abs(float(surf.LastUParameter() - surf.FirstUParameter()))
            u = np.array([cyl.Axis().Direction().X(), cyl.Axis().Direction().Y(), cyl.Axis().Direction().Z()], float)
            norm = np.linalg.norm(u)
            if norm < 1e-9:
                continue
            u /= norm
            # Canonicalize sign of axis direction u
            for c in u:
                if abs(c) > 1e-4:
                    if c < 0:
                        u = -u
                    break
            p0 = np.array([cyl.Axis().Location().X(), cyl.Axis().Location().Y(), cyl.Axis().Location().Z()], float)
            p_perp = p0 - np.dot(p0, u) * u
            key = (tuple(np.round(u, 3)), tuple(np.round(p_perp / pos_q)), round(d / pos_q))
            rec = cyl_coaxial[key]
            rec[0] += du
            rec[1], rec[2], rec[3] = u, p_perp, d
            if du < 3.0:
                arc_radii.append(r)
        elif st == 2:  # CONE (e.g. countersunk hole rim)
            pass
        elif st == 4:  # TORUS (filleted circular edge)
            arc_radii.append(float(surf.Torus().MinorRadius()))

    # Separate true full/majority cylinders (>= ~170 deg coaxially) from partial fillet/slot arcs
    diam_groups = defaultdict(list)  # quantized_d -> list of (d, u, p_perp)
    all_cyl_centres = []
    for sum_du, u, p_perp, d in cyl_coaxial.values():
        if sum_du >= 2.95:
            qd = round(d / max(0.01 * d, 0.05))
            diam_groups[qd].append((d, u, p_perp))
            all_cyl_centres.append((u, p_perp))
        else:
            arc_radii.append(0.5 * d)

    dias_measured = []  # list of (mean_diam, count)
    for grp in diam_groups.values():
        # Count coaxial axes with parallel direction u
        by_dir = defaultdict(int)
        for _, u, _ in grp:
            by_dir[tuple(np.round(u, 2))] += 1
        dias_measured.append((float(np.mean([x[0] for x in grp])), max(by_dir.values())))

    # Planar levels per axis: offsets from min, offsets from max, and pairwise step heights
    levels = {"x": [], "y": [], "z": []}
    for ax in "xyz":
        cs = sorted(plane_coords[ax])
        vals = set()
        for c in cs:
            vals.add(abs(c - mins[ax]))
            vals.add(abs(maxs[ax] - c))
        if len(cs) <= 24:
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    vals.add(abs(cs[j] - cs[i]))
        levels[ax] = sorted(v for v in vals if v > 1e-4)

    # Hole-to-edge and hole-to-centre distances along each coordinate axis (for axes perpendicular to cylinder axis u)
    edge_dists = {"x": [], "y": [], "z": []}
    cen_dists = {"x": [], "y": [], "z": []}
    part_cen = {"x": 0.5 * (mins["x"] + maxs["x"]), "y": 0.5 * (mins["y"] + maxs["y"]),
                "z": 0.5 * (mins["z"] + maxs["z"])}
    for i, (u, p_perp) in enumerate(all_cyl_centres):
        for idx, ax in enumerate("xyz"):
            if abs(u[idx]) < 0.25:  # axis-perpendicular coordinate of cylinder line is well-defined!
                coord = float(p_perp[idx])
                edge_dists[ax].append(abs(coord - mins[ax]))
                edge_dists[ax].append(abs(maxs[ax] - coord))
                cen_dists[ax].append(abs(coord - part_cen[ax]))
                for j in range(i + 1, len(all_cyl_centres)):
                    u2, p2 = all_cyl_centres[j]
                    if abs(u2[idx]) < 0.25:
                        cen_dists[ax].append(abs(coord - float(p2[idx])))

    return {
        "spans": spans,
        "dias": dias_measured,
        "radii": sorted(set(round(r, 4) for r in arc_radii if r > 1e-4)),
        "levels": levels,
        "from_edge": edge_dists,
        "from_centre": cen_dists,
    }


def _phi(pred: float, target: float, tol_full: float = 0.012, tol_zero: float = 0.15, abs_floor: float = 0.12) -> float:
    """Smooth continuous compliance in [0, 1]: 1.0 within max(1.2%, 0.12 mm), decaying smoothly to 0 at 15%."""
    err = abs(pred - target)
    if err <= abs_floor:
        return 1.0
    rel = err / max(abs(target), 0.5)
    if rel <= tol_full:
        return 1.0
    if rel >= tol_zero:
        return 0.0
    return float(1.0 - (rel - tol_full) / (tol_zero - tol_full))


def _best_match(target: float, candidates: list[float], **kw) -> float:
    if not candidates:
        return 0.0
    return max(_phi(c, target, **kw) for c in candidates)


def spec_score(shape, readout: str) -> dict:
    """Score a built solid against `readout` ('# read: ...'). Returns {'total', 'size', 'feat', 'obb_ok'}."""
    m = measure_shape(shape)
    if m is None:
        return {"total": -1.0, "size": 0.0, "feat": 0.0, "obb_ok": False}
    sp = parse_readout(readout)
    spans = m["spans"]

    # 1. Overall size compliance (both ordered axes and sorted OBB gate)
    obb_ok = True
    if sp["overall_xyz"] is not None:
        tx, ty, tz = sp["overall_xyz"]
        q_ord = np.mean([_phi(spans["x"], tx), _phi(spans["y"], ty), _phi(spans["z"], tz)])
        s_pred = sorted([spans["x"], spans["y"], spans["z"]])
        s_tgt = sorted([tx, ty, tz])
        q_srt = np.mean([_phi(p, t) for p, t in zip(s_pred, s_tgt)])
        max_rel = max(abs(p - t) / max(abs(t), 0.5) for p, t in zip(s_pred, s_tgt) if abs(p - t) > 0.2) if any(
            abs(p - t) > 0.2 for p, t in zip(s_pred, s_tgt)) else 0.0
        obb_ok = max_rel < 0.20
        q_size = float(0.75 * q_ord + 0.25 * q_srt) * (1.0 if obb_ok else 0.25)
    elif sp["overall_axes"]:
        vals = [_phi(spans[ax], v) for ax, v in sp["overall_axes"].items() if ax in spans]
        # For round parts with 1-2 overall axes + a main outer cylinder (cnt == 1), check outer diameter on remaining axes
        single_dias = [d for cnt, d in sp["dias"] if cnt == 1]
        if single_dias:
            max_d = max(single_dias)
            ref_s = max(sp["overall_axes"].values())
            rem = [spans[ax] for ax in "xyz" if ax not in sp["overall_axes"]]
            if rem and max_d >= 0.35 * ref_s:
                vals.append(max(_phi(r, max_d) for r in rem))
        q_size = float(np.mean(vals)) if vals else 0.5
        obb_ok = q_size > 0.2
    else:
        q_size = 0.5

    # 2. Feature-level compliance (diameters + counts, radii, planar levels, hole offsets)
    checks = []
    cand_dias = [d for d, _ in m["dias"]] + [2.0 * r for r in m["radii"]]
    for cnt, d_tgt in sp["dias"]:
        best_d = 0.0
        for d_c, cnt_c in m["dias"]:
            s_d = _phi(d_c, d_tgt)
            mult = 1.0 if cnt_c >= cnt else (0.65 + 0.35 * (cnt_c / max(cnt, 1)))
            best_d = max(best_d, s_d * mult)
        if best_d < 0.5 and m["radii"]:
            best_d = max(best_d, 0.8 * _best_match(0.5 * d_tgt, m["radii"]))
        checks.append(best_d)

    all_r_cands = m["radii"] + [0.5 * d for d, _ in m["dias"]]
    for r_tgt in sp["radii"]:
        checks.append(_best_match(r_tgt, all_r_cands, abs_floor=0.15))
    if sp["all_radius"] is not None:
        checks.append(_best_match(sp["all_radius"], all_r_cands, abs_floor=0.15))

    for ax, lv in sp["levels"]:
        checks.append(_best_match(lv, m["levels"].get(ax, []), abs_floor=0.15))

    for ax, he in sp["from_edge"]:
        checks.append(_best_match(he, m["from_edge"].get(ax, []) + m["levels"].get(ax, []), abs_floor=0.20))

    for ax, hc in sp["from_centre"]:
        checks.append(_best_match(hc, m["from_centre"].get(ax, []), abs_floor=0.20))

    q_feat = float(np.mean(checks)) if checks else q_size
    total = float(0.60 * q_size + 0.40 * q_feat)
    return {"total": total, "size": q_size, "feat": q_feat, "obb_ok": obb_ok, "n_checks": len(checks)}


def harmonic_consensus_spec(agree: float, spec: float) -> float:
    """Parametric CAD Bench v3 (arXiv:2611.02659 Eq. 4) harmonic combination of geometry consensus and spec consistency."""
    a = max(float(agree), 0.0)
    s = max(float(spec), 0.0)
    if a <= 1e-6 and s <= 1e-6:
        return 0.0
    if a <= 1e-6:
        return 0.5 * s
    return float(2.0 * a * s / (a + s))
