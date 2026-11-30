"""Best-of-N at inference: pick one program per part among greedy + samples (scripts/sample_real.py layout, methods
`g`, `s1..sN`) by render agreement with the input views (revise_guard.agreement, matched pix score; no GT needed).

Works both standalone (`--rows` omitted: writes `<out>_preds.pkl` with the picked program per part) and for benchmark
evaluation (`--rows` given: also reports own IoU, detail, and oracle vs greedy).
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mm.sysutil import usable_cpus  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--rows", default=None, help="optional rich_iou.py rows file for benchmark scoring")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=usable_cpus())
    ap.add_argument("--out", required=True)
    ap.add_argument("--out_preds", default=None, help="output preds pickle with best-of-N picked code (default: <out>_preds.pkl)")
    a = ap.parse_args()
    from pebble import ProcessPool
    from scripts.revise_guard import agreement
    P = pickle.load(open(a.preds, "rb"))
    R = None
    if a.rows:
        R = pickle.load(open(a.rows, "rb"))
        R = R["rows"] if "rows" in R else R
    methods = (["g"] if "g" in P["preds"] else []) + sorted(
        (m for m in P["preds"] if m != "g"), key=lambda m: int(m[1:]) if m[1:].isdigit() else m)
    views = [0, 1, 2, 3] if P.get("mode", "view4") == "view4" else [0]
    n = len(P["uids"])
    with ProcessPool(max_workers=a.workers) as pool:
        futs = {m: [pool.schedule(agreement, args=((c, s, views, a.size),), timeout=120)
                    for c, s in zip(P["preds"][m], P["stems"])] for m in methods}
        agr = {}
        for m, fs in futs.items():
            agr[m] = []
            for fu in fs:
                try:
                    agr[m].append(fu.result())
                except Exception:  # noqa: BLE001
                    agr[m].append(None)
    ok = [i for i in range(n) if R[methods[0]][i] is not None] if R is not None else list(range(n))
    val = (lambda m, i, k: R[m][i][k] if R[m][i] and R[m][i]["valid"] else 0.0) if R is not None else None  # noqa: E731
    picks, res = {}, {"n": len(ok)}
    ks = sorted({k for k in (1, 3, 5, len(methods)) if 1 <= k <= len(methods)})
    for K in ks:
        cand = methods[:K]
        pk = {}
        for i in range(n):
            sc = [(agr[m][i] if agr[m][i] is not None else -1e9, m == methods[0]) for m in cand]
            pk[i] = cand[max(range(K), key=lambda j: sc[j])]
        picks[K] = pk
        if val is not None:
            res[f"pick{K}"] = {k: 100 * float(np.mean([val(pk[i], i, k) for i in ok])) for k in ("own", "detail")}
            res[f"pick{K}"]["valid"] = 100 * float(np.mean([bool(R[pk[i]][i] and R[pk[i]][i]["valid"]) for i in ok]))
    full_k = len(methods)
    res["picked_greedy_share"] = float(np.mean([picks[full_k][i] == methods[0] for i in ok])) if ok else 0.0
    if val is not None and ok:
        res["oracle_own"] = 100 * float(np.mean([max(val(m, i, "own") for m in methods) for i in ok]))
        if len(methods) > 1:
            res["mean_sample_own"] = 100 * float(np.mean([val(m, i, "own") for m in methods[1:] for i in ok]))
        gd = np.array([val(methods[0], i, "own") for i in ok])
        pd_ = np.array([val(picks[full_k][i], i, "own") for i in ok])
        d = pd_ - gd
        res["paired_vs_greedy_own"] = {"d": 100 * float(d.mean()), "se": 100 * float(d.std() / len(d) ** .5),
                                       "better>0.05": int((d > 0.05).sum()), "worse>0.05": int((d < -0.05).sum())}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    pickle.dump({"uids": P["uids"], "picks": picks, "agr": agr}, open(os.path.splitext(a.out)[0] + "_picks.pkl", "wb"))
    out_preds = a.out_preds or (os.path.splitext(a.out)[0] + "_preds.pkl")
    picked_codes = {f"pick{K}": [P["preds"][picks[K][i]][i] for i in range(n)] for K in ks}
    pickle.dump({**P, "preds": picked_codes}, open(out_preds, "wb"))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
