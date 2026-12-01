"""Evaluate OCCT HLR view-matching (`mm/hlr_check.py`) across all candidates on a `bon_drawings.py` run.

Reuses saved `bon_cands.pkl`, `bon.json` (3D consensus), and `spec_pick.json` (`mm/spec_check.py` + `gt_iou`) so zero
redundant 3D boolean intersections are needed (~1 min on `cpu-xl` for all 559 `draw3_val` sheets).
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
from pebble import ProcessPool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mm.cadquery_io import run_cadquery  # noqa: E402
from mm.hlr_check import extract_sheet_views, hlr_score  # noqa: E402
from mm.spec_check import harmonic_consensus_spec  # noqa: E402
from mm.sysutil import usable_cpus  # noqa: E402


def _eval_one(args):
    uid, png_path, cands, valid = args
    sv = extract_sheet_views(png_path)
    iso_s, ort_s, tot_s = [], [], []
    for k, code in enumerate(cands):
        if not valid[k]:
            iso_s.append(-1.0)
            ort_s.append(-1.0)
            tot_s.append(-1.0)
            continue
        try:
            sh = run_cadquery(code)
        except Exception:  # noqa: BLE001
            sh = None
        if sh is None:
            iso_s.append(-1.0)
            ort_s.append(-1.0)
            tot_s.append(-1.0)
            continue
        sc = hlr_score(sh, sv)
        iso_s.append(float(sc["iso"]))
        ort_s.append(float(sc["ortho"]))
        tot_s.append(float(sc["total"]))
    return uid, sv["layout"], iso_s, ort_s, tot_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--spec_json", required=True)
    ap.add_argument("--bon_json", required=True)
    ap.add_argument("--drawings", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=usable_cpus())
    a = ap.parse_args()

    C = pickle.load(open(a.cands, "rb"))
    S = json.load(open(a.spec_json))["rows"]
    B = json.load(open(a.bon_json))["rows"]

    jobs = []
    meta = {}
    for (u, p), cands in zip(C["items"], C["cands"]):
        if u.startswith("x_") or u not in S or not S[u] or "gt_iou" not in S[u]:
            continue
        png_path = os.path.join(a.drawings, os.path.basename(p))
        if not os.path.exists(png_path):
            continue
        rs = S[u]
        rb = B.get(u)
        agree = rb["agree"] if (rb and "agree" in rb) else rs["specs"]
        meta[u] = {"valid": rs["valid"], "specs": rs["specs"], "agree": agree, "gt_iou": rs["gt_iou"],
                   "has_cons": bool(rb and "agree" in rb)}
        jobs.append((u, png_path, cands, rs["valid"]))

    t0 = time.time()
    hlr_res = {}
    with ProcessPool(max_workers=a.workers, max_tasks=40) as pool:
        futs = [(j[0], pool.schedule(_eval_one, args=(j,), timeout=90)) for j in jobs]
        for k, (u, fu) in enumerate(futs, 1):
            try:
                _, lay, iso_s, ort_s, tot_s = fu.result()
                hlr_res[u] = {"layout": lay, "iso": iso_s, "ortho": ort_s, "total": tot_s}
            except Exception:  # noqa: BLE001
                hlr_res[u] = {"layout": "timeout", "iso": [-1.0] * 8, "ortho": [-1.0] * 8, "total": [-1.0] * 8}
            if k % 100 == 0:
                print(f"[hlr_pick] {k}/{len(jobs)} ({time.time() - t0:.1f}s)", flush=True)

    methods = {
        "greedy": lambda i, ag, sp, iso, ort, tot: 1.0 if i == 0 else -1.0,
        "consensus": lambda i, ag, sp, iso, ort, tot: ag,
        "spec_only": lambda i, ag, sp, iso, ort, tot: sp,
        "hlr_iso": lambda i, ag, sp, iso, ort, tot: iso,
        "hlr_ortho": lambda i, ag, sp, iso, ort, tot: ort,
        "hlr_total": lambda i, ag, sp, iso, ort, tot: tot,
        "harm_cons_spec": lambda i, ag, sp, iso, ort, tot: harmonic_consensus_spec(ag, sp),
        "tri_70_30": lambda i, ag, sp, iso, ort, tot: 0.70 * harmonic_consensus_spec(ag, sp) + 0.30 * max(tot, 0.0),
        "tri_80_20": lambda i, ag, sp, iso, ort, tot: 0.80 * harmonic_consensus_spec(ag, sp) + 0.20 * max(tot, 0.0),
        "tri_80_20_iso": lambda i, ag, sp, iso, ort, tot: 0.80 * harmonic_consensus_spec(ag, sp) + 0.20 * max(iso, 0.0),
        "harm3": lambda i, ag, sp, iso, ort, tot: 3.0 / (1.0 / max(ag, 1e-3) + 1.0 / max(sp, 1e-3) + 1.0 / max(tot, 1e-3)),
    }

    def summarize(uids):
        out = {"n": len(uids)}
        base_h = []
        base_c = []
        for u in uids:
            m = meta[u]
            hr = hlr_res[u]
            val = m["valid"]
            rk_h = [round(harmonic_consensus_spec(m["agree"][i], m["specs"][i]), 4) if val[i] else -1.0 for i in range(len(val))]
            pk_h = max(range(len(val)), key=lambda i: (rk_h[i], i == 0)) if any(val) else 0
            rk_c = [round(m["agree"][i], 6) if val[i] else -1.0 for i in range(len(val))]
            pk_c = max(range(len(val)), key=lambda i: (rk_c[i], i == 0)) if any(val) else 0
            base_h.append(m["gt_iou"][pk_h])
            base_c.append(m["gt_iou"][pk_c])
        base_h = np.array(base_h)
        base_c = np.array(base_c)

        for name, fn in methods.items():
            ious, rec, gt_r, val_p = [], [], [], []
            for u in uids:
                m = meta[u]
                hr = hlr_res[u]
                val = m["valid"]
                if name == "greedy":
                    pk = 0
                else:
                    rks = [round(fn(i, m["agree"][i], m["specs"][i], hr["iso"][i], hr["ortho"][i], hr["total"][i]), 4)
                           if val[i] else -1.0 for i in range(len(val))]
                    pk = max(range(len(val)), key=lambda i: (rks[i], i == 0)) if any(val) else 0
                v_iou = m["gt_iou"][pk]
                ious.append(v_iou)
                val_p.append(bool(val[pk]))
                if u.startswith(("g0", "gt", "g20", "real")):
                    gt_r.append(v_iou)
                else:
                    rec.append(v_iou)
            arr = np.array(ious)
            dh = 100.0 * (arr - base_h)
            dc = 100.0 * (arr - base_c)
            out[name] = {
                "abs_iou": round(100.0 * float(arr.mean()), 2),
                "recode": round(100.0 * float(np.mean(rec)), 2) if rec else 0.0,
                "rich_gt": round(100.0 * float(np.mean(gt_r)), 2) if gt_r else 0.0,
                "valid": round(100.0 * float(np.mean(val_p)), 2),
                "vs_harm_cs": f"{dh.mean():+.2f} +- {dh.std() / np.sqrt(len(dh)):.2f}",
                "vs_consensus": f"{dc.mean():+.2f} +- {dc.std() / np.sqrt(len(dc)):.2f}",
                "wins_5pt_vs_harm": int((dh > 5.0).sum()),
                "losses_5pt_vs_harm": int((dh < -5.0).sum()),
            }
        out["oracle"] = round(100.0 * float(np.mean([max(meta[u]["gt_iou"]) for u in uids])), 2)
        return out

    u_all = sorted(meta.keys())
    u_533 = [u for u in u_all if meta[u]["has_cons"]]
    res = {
        "elapsed_s": round(time.time() - t0, 1),
        "n_554": summarize(u_all),
        "n_533": summarize(u_533),
        "rows": {u: {**meta[u], "hlr": hlr_res[u]} for u in u_all},
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"))
    print(json.dumps({"n_554": res["n_554"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
