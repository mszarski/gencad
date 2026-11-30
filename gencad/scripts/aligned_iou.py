"""Rotation-aligned own IoU: how much of a prediction's error is only orientation?

For each part, both solids are fitted to their own unit box (as for own IoU); points sampled on their surfaces; the
prediction is rigidly aligned to the GT by ICP (rotation + small translation), started from each of the 24
axis-aligned rotations, keeping the best fit; then the own IoU of the aligned prediction is computed. Comparing the
drop of plain vs aligned IoU between two input conditions (e.g. normal vs rotated cameras) separates "right part,
turned wrong" from "wrong part". Symmetric parts can align a little better than the true pose even on normal renders,
which is why both conditions are scored the same way.

  python scripts/aligned_iou.py --preds results/<run>/rich_preds.pkl --method vlm_cq:view4 --out results/<run>/aligned.pkl
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mm.sysutil import usable_cpus  # noqa: E402


def axis_rotations():
    mats = []
    for perm in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        for signs in np.ndindex(2, 2, 2):
            m = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                m[i, p] = -1 if s else 1
            if np.linalg.det(m) > 0:
                mats.append(m)
    return mats


def icp(src, tree, dst, R0, iters=25):
    """Similarity ICP of points src onto dst (KD-tree `tree`) from rotation R0, compensating AABB scale inflation."""
    R, s, t, msrc = R0.copy(), 1.0, np.zeros(3), src.mean(0)
    for _ in range(iters):
        p = s * (src @ R.T) + t
        _, j = tree.query(p)
        q = dst[j]
        mp, mq = p.mean(0), q.mean(0)
        pc, qc = p - mp, q - mq
        U, S, Vt = np.linalg.svd(pc.T @ qc)
        D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(Vt.T @ U.T)))])
        dR = Vt.T @ D @ U.T
        denom = float((pc ** 2).sum())
        ds = float(np.sum(S * np.diag(D)) / denom) if denom > 1e-12 else 1.0
        R = dR @ R
        s = float(np.clip(s * ds, 0.55, 1.85))
        t = mq - s * (R @ msrc)
    d, _ = tree.query(s * (src @ R.T) + t)
    return R, t, float(d.mean())


def work(args):
    gt_code, pred = args
    import cadquery as cq
    import trimesh
    from scipy.spatial import cKDTree
    from mm.cadquery_io import iou, run_cadquery
    from mm.detail import _fit, mesh
    gt, p = run_cadquery(gt_code), run_cadquery(pred) if pred else None
    if gt is None:
        return None
    if p is None:
        return {"valid": False, "own": 0.0, "aligned": 0.0, "angle": 0.0}
    a, b = _fit(gt), _fit(p)
    own = float(min(iou(a, b), 1.0))
    ma, mb = mesh(a), mesh(b)
    pa = trimesh.sample.sample_surface(ma, 1500, seed=0)[0]
    pb = trimesh.sample.sample_surface(mb, 1500, seed=1)[0]
    tree = cKDTree(pa)
    coarse = sorted((icp(pb, tree, pa, R0, iters=15) for R0 in axis_rotations()), key=lambda r: r[2])[:3]
    pb_sub = pb[:800]
    best_R, best_cost = coarse[0][0], float("inf")
    for R_init, t_init, _ in coarse:
        init = np.eye(4)
        init[:3, :3], init[:3, 3] = R_init, t_init
        try:
            M, _, cost = trimesh.registration.icp(
                pb_sub, ma, initial=init, scale=True, reflection=False, max_iterations=100, threshold=1e-7
            )
            if float(cost) < best_cost:
                best_cost, best_R = float(cost), M[:3, :3]
        except Exception:  # noqa: BLE001
            pass
    # Project R onto exact SO(3), apply rigid BRepBuilderAPI_Transform (preserving analytic faces), then refit unit box
    U, _, Vt = np.linalg.svd(best_R)
    R = U @ np.diag([1.0, 1.0, float(np.linalg.det(U @ Vt))]) @ Vt
    try:
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
        from OCP.gp import gp_Trsf
        T = gp_Trsf()
        T.SetValues(float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), 0.0,
                    float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), 0.0,
                    float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), 0.0)
        b2 = _fit(cq.Shape.cast(BRepBuilderAPI_Transform(b.wrapped, T, True).Shape()))
        aligned = float(min(iou(a, b2), 1.0))
    except Exception:  # noqa: BLE001
        aligned = own
    angle = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return {"valid": True, "own": own, "aligned": max(aligned, own), "angle": angle}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--method", default="vlm_cq:view4")
    ap.add_argument("--workers", type=int, default=usable_cpus())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from pebble import ProcessPool
    P = pickle.load(open(a.preds, "rb"))
    rows = []
    with ProcessPool(max_workers=a.workers) as pool:
        futs = [pool.schedule(work, args=((g, c),), timeout=300) for g, c in zip(P["gt_code"], P["preds"][a.method])]
        for fu in futs:
            try:
                rows.append(fu.result())
            except Exception:  # noqa: BLE001
                rows.append({"valid": False, "own": 0.0, "aligned": 0.0, "angle": 0.0, "failed": True})
    pickle.dump({"uids": P["uids"], "rows": rows}, open(a.out, "wb"))
    r = [x for x in rows if x is not None]
    print(f"[aligned] {a.preds} {a.method}: n {len(r)}, own {100 * np.mean([x['own'] for x in r]):.1f}, aligned "
          f"{100 * np.mean([x['aligned'] for x in r]):.1f}, median ICP angle "
          f"{np.median([x['angle'] for x in r if x['valid']]):.1f} deg", flush=True)


if __name__ == "__main__":
    main()
