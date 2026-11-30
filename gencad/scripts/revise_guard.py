"""Render-agreement guard for the revision turn: keep a revision only when its render matches the input views better
than the turn-1 program's render (scripts/select_render.py "pix" score, input views only, no GT).

Works both standalone (no `--rows`: writes `<out>_preds.pkl` containing the guarded winning CadQuery programs) and for
benchmark evaluation (`--rows` given: also reports per-mode IoU of turn 1, unguarded revision, guarded revision).
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mm.sysutil import usable_cpus  # noqa: E402


def agreement_refs(code, refs, views, size=128):
    """Mean pix agreement of `code` against pre-loaded greyscale `refs` (or lighting-normalized agreement if non-white bg)."""
    from mm.cadquery_io import run_cadquery
    from scripts.render_views import DIRS, render_matched, tessellate_cq
    shape = run_cadquery(code) if code else None
    if shape is None:
        return None
    tris, fid = tessellate_cq(shape)
    vals = []
    for k, ref in zip(views, refs):
        img = np.asarray(render_matched(tris, fid, DIRS[k], size=size), np.float32)
        # If reference background is white (~255, standard render), matched pixel L1 is exact; otherwise blend z-score + silhouette
        corner_bg = float(np.median([ref[0, 0], ref[0, -1], ref[-1, 0], ref[-1, -1]]))
        if corner_bg >= 245.0:
            vals.append(-float(np.abs(img - ref).mean()))
        else:
            im_n = (img - img.mean()) / max(float(img.std()), 1.0)
            rf_n = (ref - ref.mean()) / max(float(ref.std()), 1.0)
            vals.append(-float(np.abs(im_n - rf_n).mean()) * 50.0)
    return float(np.mean(vals))


def agreement(args):
    """-> mean pix agreement of `code`'s render with the input views (higher = better); None if it does not build."""
    code, stem, views, size = args
    from scripts.select_render import load_input
    return agreement_refs(code, load_input(stem, views, size), views, size=size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--rows", default=None, help="optional precomputed IoU rows for benchmark reporting")
    ap.add_argument("--data", default="data")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=usable_cpus())
    ap.add_argument("--out", required=True)
    ap.add_argument("--out_preds", default=None, help="output preds pickle with guarded programs (default: <out>_preds.pkl)")
    a = ap.parse_args()
    from pebble import ProcessPool
    P = pickle.load(open(a.preds, "rb"))
    R = None
    if a.rows:
        R = pickle.load(open(a.rows, "rb"))
        R = R["rows"] if "rows" in R else R
    stems = P.get("stems") or [os.path.join(a.data, "renders", u) for u in P["uids"]]
    key = "own" if "family" in P else "gt"
    base = sorted({m.split("@")[0] for m in P["preds"]})
    report, picks = {}, {"uids": P["uids"], "key": key, "picked": {}, "picked_method": {}}
    guarded_preds = dict(P["preds"])
    with ProcessPool(max_workers=a.workers) as pool:
        for b in base:
            views = [0, 1, 2, 3] if "view4" in b else [0]
            rounds = sorted(m for m in P["preds"] if m.startswith(b + "@"))
            cands = [b] + rounds
            futs = {m: [pool.schedule(agreement, args=((c, s, views, a.size),), timeout=120)
                        for c, s in zip(P["preds"][m], stems)] for m in cands}
            agr = {}
            for m, fs in futs.items():
                agr[m] = []
                for fu in fs:
                    try:
                        agr[m].append(fu.result())
                    except Exception:  # noqa: BLE001
                        agr[m].append(None)
            n = len(P["uids"])
            ok = [i for i in range(n) if R[b][i] is not None] if R is not None else list(range(n))
            score = (lambda m, i: R[m][i][key] if R[m][i] else 0.0) if R is not None else None  # noqa: E731
            res = {b: 100 * float(np.mean([score(b, i) for i in ok]))} if score else {"n": n}
            for m in rounds:
                upto = rounds[:rounds.index(m) + 1]
                chosen_methods, chosen_codes = {}, list(P["preds"][b])
                pick_scores = []
                for i in range(n):
                    best = b
                    for r in upto:
                        if agr[r][i] is not None and (agr[best][i] is None or agr[r][i] > agr[best][i]):
                            best = r
                    chosen_methods[i] = best
                    chosen_codes[i] = P["preds"][best][i]
                    if score and i in ok:
                        pick_scores.append(score(best, i))
                guarded_preds[m + "+guard"] = chosen_codes
                picks["picked_method"][m + "+guard"] = chosen_methods
                if score:
                    picks["picked"][m + "+guard"] = dict(zip(ok, pick_scores))
                    res[m] = 100 * float(np.mean([score(m, i) for i in ok]))
                    res[m + "+guard"] = 100 * float(np.mean(pick_scores))
            report[b] = res
            if score:
                print(f"[guard] {b} ({key} IoU, n={len(ok)}): " + "  ".join(f"{k} {v:.1f}" for k, v in res.items()),
                      flush=True)
            else:
                print(f"[guard] {b} (n={n}): wrote guarded predictions for {rounds}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=1)
    pickle.dump(picks, open(os.path.splitext(a.out)[0] + "_picks.pkl", "wb"))
    out_preds = a.out_preds or (os.path.splitext(a.out)[0] + "_preds.pkl")
    pickle.dump({**P, "preds": guarded_preds}, open(out_preds, "wb"))
    print(f"[done] {a.out} (preds -> {out_preds})")


if __name__ == "__main__":
    main()
