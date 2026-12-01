"""Best-of-N on engineering drawings with a picker that sees only the candidates (no ground truth).

Per drawing: the greedy answer plus N-1 samples (vLLM). Each candidate is built; the picker keeps the valid candidate
that agrees most with the others (mean centred volume IoU in mm, i.e. a consensus / minimum-Bayes-risk pick; ties go
to the greedy answer). Reported against the GT program: greedy, pick, oracle (best candidate), all as abs IoU (both
solids centred, no rescale), plus validity. Programs for --extra drawings (e.g. CADGenBench sheets) are picked the same
way and saved.

  python scripts/bon_drawings.py --model results/<run>/model --drawings data/draw_val --n 8 --out results/<run>/bon.json
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mm.sysutil import usable_cpus  # noqa: E402


def _centred(s):
    return s.translate(-s.BoundingBox().center)


def pick(args):
    """(gt_code or None, [codes][, picker[, png_path]]) -> dict with validity, agreement, spec, HLR, GT IoUs and pick."""
    gt_code, codes = args[0], args[1]
    picker = args[2] if len(args) > 2 else "tri"
    png_path = args[3] if len(args) > 3 else None
    from mm.cadquery_io import iou, run_cadquery
    from mm.hlr_check import extract_sheet_views, hlr_score
    from mm.spec_check import harmonic_consensus_spec, spec_score
    sols = []
    for c in codes:
        try:
            s = run_cadquery(c) if c else None
            sols.append(_centred(s) if s is not None else None)
        except Exception:  # noqa: BLE001
            sols.append(None)
    n = len(codes)
    valid = [s is not None for s in sols]
    ro = next((c.splitlines()[0] for c in codes if c and c.lstrip().startswith("# read:")), "")
    specs = [spec_score(sols[i], ro)["total"] if (valid[i] and ro) else -1.0 for i in range(n)]

    hlrs = [-1.0] * n
    if png_path and os.path.exists(png_path) and any(valid):
        try:
            sv = extract_sheet_views(png_path)
            hlrs = [hlr_score(sols[i], sv)["total"] if valid[i] else -1.0 for i in range(n)]
        except Exception:  # noqa: BLE001
            hlrs = [-1.0] * n

    if picker == "spec" and ro:
        agree = specs
        rank = [round(specs[i], 4) if valid[i] else -1.0 for i in range(n)]
    elif picker == "hlr" and any(h >= 0 for h in hlrs):
        agree = hlrs
        rank = [round(hlrs[i], 4) if valid[i] else -1.0 for i in range(n)]
    else:
        A = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                if sols[i] is not None and sols[j] is not None:
                    try:
                        A[i, j] = A[j, i] = min(iou(sols[i], sols[j]), 1.0)
                    except Exception:  # noqa: BLE001
                        pass
        agree = [A[i].sum() / max(n - 1, 1) if valid[i] else -1.0 for i in range(n)]
        if picker == "tri" and ro and any(h >= 0 for h in hlrs):
            rank = [round(0.70 * harmonic_consensus_spec(agree[i], specs[i]) + 0.30 * max(hlrs[i], 0.0), 4)
                    if valid[i] else -1.0 for i in range(n)]
        elif picker == "harmonic" and ro:
            rank = [round(harmonic_consensus_spec(agree[i], specs[i]), 4) if valid[i] else -1.0 for i in range(n)]
        else:
            rank = [round(agree[i], 6) if valid[i] else -1.0 for i in range(n)]

    best = max(range(n), key=lambda i: (rank[i], i == 0)) if any(valid) else 0
    out = {"valid": valid, "agree": [float(x) for x in agree], "specs": [float(x) for x in specs],
           "hlr": [float(x) for x in hlrs], "pick": best}
    if gt_code:
        g = run_cadquery(gt_code)
        if g is None:
            return None
        g = _centred(g)
        gi = []
        for s in sols:
            try:
                gi.append(float(min(iou(g, s), 1.0)) if s is not None else 0.0)
            except Exception:  # noqa: BLE001
                gi.append(0.0)
        out["gt_iou"] = gi
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--reader_model", default=None,
                    help="optional fine-tuned or base VLM to read sheet dimensions into '# read: ...'")
    ap.add_argument("--drawings", required=True)
    ap.add_argument("--extra", default=None)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--picker", choices=["tri", "harmonic", "consensus", "spec", "hlr"], default="tri",
                    help="tri: 0.7*H(consensus, spec) + 0.3*HLR (default); harmonic: H(consensus, spec); spec: B-rep spec only")
    ap.add_argument("--max_new_tokens", type=int, default=1536)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--crop", action="store_true", help="crop empty white margin for the CAD writer")
    ap.add_argument("--reader_crop", action="store_true", default=True,
                    help="crop empty white margin for --reader_model (default: True)")
    ap.add_argument("--no_reader_crop", dest="reader_crop", action="store_false")
    ap.add_argument("--skip_pick", action="store_true", help="only write *_cands.pkl on GPU and skip CPU OCCT picking")
    ap.add_argument("--score_cands", default=None, help="existing *_cands.pkl to score on CPU without loading vLLM")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import gc
    import multiprocessing as mp
    import pandas as pd
    D = pd.read_parquet(os.path.join(a.drawings, "drawings.parquet")).head(a.limit)
    items = [(u, os.path.join(a.drawings, f), c) for u, f, c in zip(D.uid, D.png, D.code)]
    if a.extra and os.path.isdir(a.extra):
        items += [("x_" + os.path.splitext(f)[0], os.path.join(a.extra, f), None) for f in sorted(os.listdir(a.extra))
                  if f.endswith(".png")]
    if a.score_cands:
        saved = pickle.load(open(a.score_cands, "rb"))
        by_u = {u: c for (u, _), c in zip(saved["items"], saved["cands"])}
        items = [(u, p, g) for u, p, g in items if u in by_u]
        cands = [by_u[u] for u, _, _ in items]
    else:
        if not a.model:
            raise ValueError("--model is required unless --score_cands is provided")
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        from mm.vlm_cad import DRAWING_PROMPT, _messages, configure, load_drawing, run_reader_subprocess, vllm_mm_kwargs
        import mm.vlm_cad as V
        configure(a.model)
        side = V.DRAWING_SIDE or 2048
        pre = (run_reader_subprocess(a.reader_model, [p for _, p, _ in items], side=side, crop=a.reader_crop)
               if a.reader_model else [""] * len(items))
        proc = AutoProcessor.from_pretrained(a.model)
        stop = [proc.tokenizer.convert_tokens_to_ids("<|im_end|>"), proc.tokenizer.eos_token_id]
        text = proc.apply_chat_template(_messages(object(), DRAWING_PROMPT), tokenize=False, add_generation_prompt=True)
        llm = LLM(model=a.model, dtype="bfloat16", max_model_len=8192, limit_mm_per_prompt={"image": 1},
                  mm_processor_kwargs=vllm_mm_kwargs(side), gpu_memory_utilization=0.85, generation_config="vllm", seed=0)
        reqs = [{"prompt": text + pf, "multi_modal_data": {"image": load_drawing(p, side, crop=a.crop)}}
                for (_, p, _), pf in zip(items, pre)]
        greedy = llm.generate(reqs, SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens, stop_token_ids=stop),
                              use_tqdm=False)
        if a.n > 1:
            samp = llm.generate(reqs, SamplingParams(temperature=a.temperature, n=a.n - 1, max_tokens=a.max_new_tokens,
                                                     stop_token_ids=stop), use_tqdm=False)
            cands = [[(pf + g.outputs[0].text).strip()] + [(pf + o.text).strip() for o in s.outputs]
                     for g, s, pf in zip(greedy, samp, pre)]
        else:
            cands = [[(pf + g.outputs[0].text).strip()] for g, pf in zip(greedy, pre)]
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        cands_path = os.path.splitext(a.out)[0] + "_cands.pkl"
        pickle.dump({"items": [(u, p) for u, p, _ in items], "cands": cands}, open(cands_path, "wb"))
        del llm
        gc.collect()
        if a.skip_pick:
            print(f"[bon] wrote {cands_path} ({len(cands)} items, --skip_pick)", flush=True)
            return
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    from pebble import ProcessPool
    res = {}
    with ProcessPool(max_workers=usable_cpus(), max_tasks=50, context=mp.get_context("spawn")) as pool:
        fs = [(u, pool.schedule(pick, args=((g, c, a.picker, p),), timeout=120))
              for (u, p, g), c in zip(items, cands)]
        for u, f in fs:
            try:
                res[u] = f.result()
            except Exception:  # noqa: BLE001
                res[u] = None
    R = [r for u, r in res.items() if r and "gt_iou" in r]
    summ = {"n_parts": len(R), "n": a.n, "temperature": a.temperature, "picker": a.picker}
    if R:
        summ.update({
            "greedy": round(100 * float(np.mean([r["gt_iou"][0] for r in R])), 1),
            "pick": round(100 * float(np.mean([r["gt_iou"][r["pick"]] for r in R])), 1),
            "oracle": round(100 * float(np.mean([max(r["gt_iou"]) for r in R])), 1),
            "greedy_valid": round(100 * float(np.mean([r["valid"][0] for r in R])), 1),
            "pick_valid": round(100 * float(np.mean([r["valid"][r["pick"]] for r in R])), 1),
        })
        d = np.array([r["gt_iou"][r["pick"]] - r["gt_iou"][0] for r in R])
        summ["pick_minus_greedy"] = f"{100 * d.mean():+.1f} +- {100 * d.std() / np.sqrt(len(d)):.1f}"
        by = {}
        for u, r in res.items():
            if r and "gt_iou" in r:
                k = u.split("_")[0] if u.startswith(("g0", "gt", "g20", "real")) else "recode"
                by.setdefault(k, []).append((r["gt_iou"][0], r["gt_iou"][r["pick"]]))
        summ["by_source_greedy_pick"] = {k: [round(100 * float(np.mean([x[i] for x in v])), 1) for i in (0, 1)]
                                         for k, v in by.items()}
    else:
        M = [r for u, r in res.items() if not u.startswith("x_") and r]
        if M:
            summ["n_no_gt"] = len(M)
            summ["greedy_valid"] = round(100 * float(np.mean([r["valid"][0] for r in M])), 1)
            summ["pick_valid"] = round(100 * float(np.mean([r["valid"][r["pick"]] for r in M])), 1)
    X = {u: r for u, r in res.items() if u.startswith("x_")}
    if X:
        summ["extra_valid_greedy_pick"] = [sum(bool(r and r["valid"][0]) for r in X.values()),
                                           sum(bool(r and r["valid"][r["pick"]]) for r in X.values()), len(X)]
    json.dump({"summary": summ, "rows": res}, open(a.out, "w"))
    print(f"[bon] {a.model}: {json.dumps(summ)}", flush=True)


if __name__ == "__main__":
    main()
