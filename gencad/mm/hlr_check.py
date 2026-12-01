"""Deterministic OCCT hidden-line-removal (HLR) view-matching checker for engineering drawings.

Projects a candidate 3D B-rep solid with OpenCascade `HLRBRep_Algo` (~20 ms/view) into clean 2D visible-edge line
drawings (preserving aspect ratio) and scores symmetric Distance-Transform Chamfer F1 against the isometric and
orthographic view panels extracted from the input drawing sheet. Complements `mm/spec_check.py`: `# read:` verifies
printed numerical dimensions, while `hlr_score` checks un-dimensioned visual shape topology and feature orientation.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _uniform_canvas(mask: np.ndarray, canvas: int = 192, pad: int = 12) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None
    sub = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = sub.shape
    scale = (canvas - 2 * pad) / max(h, w, 1)
    nh, nw = max(int(round(h * scale)), 2), max(int(round(w * scale)), 2)
    pil = Image.fromarray((sub * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)
    arr = np.asarray(pil) > 48
    if not arr.any():
        return None
    out = np.zeros((canvas, canvas), dtype=bool)
    y0, x0 = (canvas - nh) // 2, (canvas - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = arr
    return out


def hlr_canvas(
    shape,
    look_dir: tuple[float, float, float],
    up_dir: tuple[float, float, float] = (0.0, 0.0, 1.0),
    canvas: int = 192,
    pad: int = 12,
    include_hidden: bool = False,
) -> np.ndarray | None:
    """Project `shape` along `look_dir` (vector from origin toward viewer) using OCCT `HLRBRep_Algo` onto a square
    boolean canvas with uniform scale (aspect ratio preserved)."""
    import cadquery as cq
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape

    try:
        algo = HLRBRep_Algo()
        algo.Add(shape.wrapped if hasattr(shape, "wrapped") else shape)
        n = np.asarray(look_dir, dtype=float)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        u = np.asarray(up_dir, dtype=float)
        rx = np.cross(u, n)
        if np.linalg.norm(rx) < 1e-6:
            rx = np.array([1.0, 0.0, 0.0])
        else:
            rx = rx / float(np.linalg.norm(rx))
        algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*n.tolist()), gp_Dir(*rx.tolist()))))
        algo.Update()
        algo.Hide()
        hlr = HLRBRep_HLRToShape(algo)
    except Exception:  # noqa: BLE001
        return None

    comps = [hlr.VCompound(), hlr.OutLineVCompound()]
    if include_hidden:
        comps += [hlr.HCompound(), hlr.OutLineHCompound()]
    segs = []
    for comp in comps:
        if comp is not None and not comp.IsNull():
            for e in cq.Shape(comp).Edges():
                try:
                    pts = np.array([e.positionAt(t).toTuple()[:2] for t in np.linspace(0.0, 1.0, 21)])
                    segs.append(pts)
                except Exception:  # noqa: BLE001
                    pass
    if not segs:
        return None
    all_pts = np.vstack(segs)
    lo, hi = all_pts.min(0), all_pts.max(0)
    span = hi - lo
    smax = max(float(span.max()), 1e-6)
    scale = (canvas - 2 * pad) / smax
    nw, nh = int(round(span[0] * scale)), int(round(span[1] * scale))
    x0, y0 = (canvas - nw) // 2, (canvas - nh) // 2
    out = np.zeros((canvas, canvas), dtype=bool)
    for pts in segs:
        px = (pts[:, 0] - lo[0]) * scale + x0
        py = (hi[1] - pts[:, 1]) * scale + y0
        for k in range(len(pts) - 1):
            n_st = max(int(np.hypot(px[k + 1] - px[k], py[k + 1] - py[k]) * 2.0) + 2, 2)
            xs = np.clip(np.round(np.linspace(px[k], px[k + 1], n_st)).astype(int), 0, canvas - 1)
            ys = np.clip(np.round(np.linspace(py[k], py[k + 1], n_st)).astype(int), 0, canvas - 1)
            out[ys, xs] = True
    return out if out.any() else None


def chamfer_f1(target_canvas: np.ndarray | None, cand_canvas: np.ndarray | None,
               target_dt: np.ndarray | None = None, tau: float = 3.0) -> float:
    """Symmetric Gaussian-buffered Chamfer F1 in [0, 1] between two uniformly scaled edge canvases."""
    import scipy.ndimage as ndi
    if target_canvas is None or cand_canvas is None or not target_canvas.any() or not cand_canvas.any():
        return 0.0
    if target_dt is None:
        target_dt = ndi.distance_transform_edt(~target_canvas)
    cand_dt = ndi.distance_transform_edt(~cand_canvas)
    prec = float(np.mean(np.exp(-(target_dt[cand_canvas] / tau) ** 2)))
    rec = float(np.mean(np.exp(-(cand_dt[target_canvas] / tau) ** 2)))
    return 2.0 * prec * rec / max(prec + rec, 1e-9)


def extract_sheet_views(png_or_im, canvas: int = 192) -> dict:
    """Segment a drawing sheet into its un-dimensioned isometric view and thick-stroke orthographic views, using
    view-cluster-relative coordinates so small centered parts on A2 sheets work identically to large A4 sheets."""
    import scipy.ndimage as ndi
    im = png_or_im.convert("L") if isinstance(png_or_im, Image.Image) else Image.open(png_or_im).convert("L")
    arr = np.asarray(im)
    h, w = arr.shape
    nonwhite = arr[arr < 250]
    is_faint = len(nonwhite) >= 100 and float(np.percentile(nonwhite, 50)) > 140.0
    if is_faint:
        p10 = float(np.percentile(nonwhite, 10))
        strength = np.clip((252.0 - arr.astype(np.float32)) / max(252.0 - p10, 28.0), 0.0, 1.0) ** 0.65
        arr = np.clip(np.round(255.0 * (1.0 - 0.92 * strength)), 0, 255).astype(np.uint8)
    ink = (arr < 215).copy()

    # Strip border margins and straight frame lines without deleting views that graze the border
    ink[:int(0.028 * h), :] = False
    ink[int(0.972 * h):, :] = False
    ink[:, :int(0.020 * w)] = False
    ink[:, int(0.980 * w):] = False
    for c in list(range(int(0.08 * w))) + list(range(int(0.92 * w), w)):
        if ink[:, c].mean() > 0.45:
            ink[:, max(0, c - 3):min(w, c + 4)] = False
    for r in list(range(int(0.08 * h))) + list(range(int(0.92 * h), h)):
        if ink[r, :].mean() > 0.45:
            ink[max(0, r - 3):min(h, r + 4)] = False
    ink[int(0.74 * h):, int(0.49 * w):] = False

    # 2x2 opening breaks 1-px dimension/extension bridges between neighboring views while keeping >=2-px model strokes
    core = ink if is_faint else ndi.binary_opening(ink, structure=np.ones((2, 2)))
    if int(core.sum()) < 200:
        core = ink
    lbl, _ = ndi.label(ndi.binary_dilation(core, iterations=2))
    comps = []
    for idx, sl in enumerate(ndi.find_objects(lbl), 1):
        if sl is None:
            continue
        sy, sx = sl
        bw, bh = sx.stop - sx.start, sy.stop - sy.start
        if bw < 0.035 * w or bh < 0.040 * h:
            continue
        mask_local = ndi.binary_dilation(lbl[sy, sx] == idx, iterations=2)
        sub = ink[sy, sx] & mask_local
        if int(sub.sum()) < 150:
            continue
        comps.append((sx.start, sx.stop, sy.start, sy.stop, sub))

    if not comps:
        return {"layout": "none", "iso": None, "iso_dt": None, "ortho": [], "canvas": canvas}

    x0 = min(c[0] for c in comps)
    x1 = max(c[1] for c in comps)
    y0 = min(c[2] for c in comps)
    y1 = max(c[3] for c in comps)
    span_x, span_y = max(x1 - x0, 1), max(y1 - y0, 1)

    iso_idx = None
    layout = "none"
    bl = []
    tr = []
    tr_has_view = int(ink[:int(0.55 * h), int(0.70 * w):].sum()) > int(0.0022 * h * w)
    for k, (sx0, sx1, sy0, sy1, sub) in enumerate(comps):
        cx_s = 0.5 * (sx0 + sx1) / w
        cy_s = 0.5 * (sy0 + sy1) / h
        rx = (0.5 * (sx0 + sx1) - x0) / span_x
        ry = (0.5 * (sy0 + sy1) - y0) / span_y
        if rx < 0.48 and ry > 0.35:
            bl.append((ry - rx, k))
        if tr_has_view and cx_s > 0.71 and cy_s < 0.58 and rx > 0.55:
            tr.append((rx - ry, k))
    # SolidCraft places isometric at bottom-left of the view cluster (top-right of sheet is empty);
    # Mecado places isometric in the top-right quadrant of the sheet (cx_s > 0.60).
    if tr:
        iso_idx = max(tr)[1]
        layout = "tr"
    elif bl:
        iso_idx = max(bl)[1]
        layout = "bl"

    iso_c = _uniform_canvas(comps[iso_idx][4], canvas=canvas) if iso_idx is not None else None
    iso_dt = ndi.distance_transform_edt(~iso_c) if iso_c is not None else None

    ortho = []
    for k, (_, _, _, _, sub) in enumerate(comps):
        if k == iso_idx:
            continue
        osub = sub if is_faint else ndi.binary_opening(sub, structure=np.ones((3, 3)))
        if int(osub.sum()) < 60:
            osub = sub
        oc = _uniform_canvas(osub, canvas=canvas)
        if oc is not None:
            ortho.append((oc, ndi.distance_transform_edt(~oc)))

    return {"layout": layout, "iso": iso_c, "iso_dt": iso_dt, "ortho": ortho, "canvas": canvas}


def hlr_score(shape, sheet_views: dict) -> dict:
    """Compare a candidate 3D shape's OCCT HLR projections against extracted `sheet_views`."""
    if shape is None or not sheet_views:
        return {"iso": 0.0, "ortho": 0.0, "total": 0.0}
    canvas = int(sheet_views.get("canvas", 192))
    iso_c, iso_dt = sheet_views.get("iso"), sheet_views.get("iso_dt")
    layout = sheet_views.get("layout", "none")

    iso_sc = 0.0
    if iso_c is not None:
        if layout == "bl":
            # SolidCraft uses fixed isometric camera (1, -1, 1), up=(0, 0, 1)
            ci = hlr_canvas(shape, (1.0, -1.0, 1.0), (0.0, 0.0, 1.0), canvas=canvas)
            iso_sc = chamfer_f1(iso_c, ci, target_dt=iso_dt)
        else:
            # External CAD sheets may use any of the 4 upper isometric octants
            iso_sc = max(
                chamfer_f1(iso_c, hlr_canvas(shape, d, (0.0, 0.0, 1.0), canvas=canvas), target_dt=iso_dt)
                for d in ((1.0, -1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, -1.0, 1.0), (-1.0, 1.0, 1.0))
            )

    ortho_list = sheet_views.get("ortho") or []
    ortho_sc = 0.0
    if ortho_list:
        c_front = hlr_canvas(shape, (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), canvas=canvas)
        c_top = hlr_canvas(shape, (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), canvas=canvas)
        c_bot = hlr_canvas(shape, (0.0, 0.0, -1.0), (0.0, -1.0, 0.0), canvas=canvas)
        c_right = hlr_canvas(shape, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), canvas=canvas)
        c_left = hlr_canvas(shape, (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), canvas=canvas)

        s_front = max((chamfer_f1(tc, c_front, target_dt=tdt) for tc, tdt in ortho_list), default=0.0)
        s_tb = max(
            max((chamfer_f1(tc, c_top, target_dt=tdt) for tc, tdt in ortho_list), default=0.0),
            max((chamfer_f1(tc, c_bot, target_dt=tdt) for tc, tdt in ortho_list), default=0.0),
        )
        s_rl = max(
            max((chamfer_f1(tc, c_right, target_dt=tdt) for tc, tdt in ortho_list), default=0.0),
            max((chamfer_f1(tc, c_left, target_dt=tdt) for tc, tdt in ortho_list), default=0.0),
        )
        ortho_sc = (s_front + s_tb + s_rl) / 3.0

    if iso_c is not None and ortho_list:
        tot = 0.65 * iso_sc + 0.35 * ortho_sc
    elif iso_c is not None:
        tot = iso_sc
    else:
        tot = ortho_sc
    return {"iso": float(iso_sc), "ortho": float(ortho_sc), "total": float(tot)}
