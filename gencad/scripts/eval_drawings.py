"""Drawing -> CadQuery evaluation: generate programs from engineering drawings with vLLM and score them in absolute
millimetres.

Supports single-model inference, `--prefill oracle` (upper-bound check with true `# read:` line), and `--reader_model`
(two-stage local inference: a base or fine-tuned VLM with intact OCR reads the dimensions off the sheet first, then the
CAD model builds the solid at true mm size).
"""
import argparse
import gc
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mm.sysutil import usable_cpus  # noqa: E402


def score(args):
    gt_code, code = args
    from mm.cadquery_io import iou, run_cadquery
    from mm.detail import _fit
    g = run_cadquery(gt_code)
    if g is None:
        return None
    p = run_cadquery(code) if code else None
    if p is None:
        return {"valid": False, "abs_iou": 0.0, "own_iou": 0.0, "size_err": 1.0}
    bg, bp = g.BoundingBox(), p.BoundingBox()
    try:
        a = float(min(iou(g.translate(-bg.center), p.translate(-bp.center)), 1.0))
    except Exception:  # noqa: BLE001
        a = 0.0
    try:
        o = float(min(iou(_fit(g), _fit(p)), 1.0))
    except Exception:  # noqa: BLE001
        o = 0.0
    eg, ep = np.array([bg.xlen, bg.ylen, bg.zlen]), np.array([bp.xlen, bp.ylen, bp.zlen])
    return {"valid": True, "abs_iou": a, "own_iou": o, "gt_size": float(max(eg)), "pred_size": float(max(ep)),
            "size_err": float(np.mean(np.abs(np.sort(ep) - np.sort(eg)) / np.maximum(np.sort(eg), 1e-6))),
            "axis_size_err": float(np.mean(np.abs(ep - eg) / np.maximum(eg, 1e-6)))}


def builds(code):
    from mm.cadquery_io import run_cadquery
    return run_cadquery(code) is not None if code else False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--reader_model", default=None,
                    help="optional VLM (e.g. Qwen/Qwen3-VL-2B-Instruct) to read sheet dimensions into '# read: ...'")
    ap.add_argument("--drawings", required=True)
    ap.add_argument("--extra", default=None)
    ap.add_argument("--drawing_side", type=int, default=None, help="default: the model's gencad_vlm.json, else 2048")
    ap.add_argument("--crop", action="store_true", help="crop empty white margin of drawing sheets before resizing")
    ap.add_argument("--max_new_tokens", type=int, default=1536)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--prefill", choices=["none", "oracle"], default="none",
                    help="oracle: start each answer with the true '# read:' line from drawings.parquet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import pandas as pd
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from mm.vlm_cad import DRAWING_PROMPT, _messages, configure, load_drawing, vllm_mm_kwargs
    import mm.vlm_cad as V
    configure(a.model)
    side = a.drawing_side or V.DRAWING_SIDE or 2048
    D = pd.read_parquet(os.path.join(a.drawings, "drawings.parquet")).head(a.limit)
    items = [(u, os.path.join(a.drawings, f), c) for u, f, c in zip(D.uid, D.png, D.code)]
    pre = [""] * len(items)
    if a.prefill == "oracle":
        from mm.vlm_cad import dims_readout
        pre = [dims_readout(d, int(k)) + "\n" for d, k in zip(D.dims, D.decimals)]
    if a.extra and os.path.isdir(a.extra):
        items += [("x_" + os.path.splitext(f)[0], os.path.join(a.extra, f), None) for f in sorted(os.listdir(a.extra))
                  if f.endswith(".png")]
    pre += [""] * (len(items) - len(pre))

    if a.reader_model and a.prefill == "none":
        import subprocess, tempfile
        with tempfile.TemporaryDirectory() as rtmp:
            in_pkl = os.path.join(rtmp, "items.pkl")
            out_pkl = os.path.join(rtmp, "pre.pkl")
            pickle.dump([p for _, p, _ in items], open(in_pkl, "wb"))
            helper = (
                "import os, pickle, sys; "
                "os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0'); "
                "from transformers import AutoProcessor; from vllm import LLM, SamplingParams; "
                "from mm.vlm_cad import _messages, load_drawing, vllm_mm_kwargs; "
                "from infer import READER_PROMPT, parse_reader_to_readout; "
                "model, side, crop, inp, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3] == '1', sys.argv[4], sys.argv[5]; "
                "paths = pickle.load(open(inp, 'rb')); "
                "proc = AutoProcessor.from_pretrained(model); "
                "stop = [proc.tokenizer.convert_tokens_to_ids('<|im_end|>'), proc.tokenizer.eos_token_id]; "
                "txt = proc.apply_chat_template(_messages(object(), READER_PROMPT), tokenize=False, add_generation_prompt=True); "
                "llm = LLM(model=model, dtype='bfloat16', max_model_len=8192, limit_mm_per_prompt={'image': 1}, "
                "mm_processor_kwargs=vllm_mm_kwargs(side), gpu_memory_utilization=0.85, generation_config='vllm', seed=0); "
                "reqs = [{'prompt': txt, 'multi_modal_data': {'image': load_drawing(p, side, crop=crop)}} for p in paths]; "
                "outs = llm.generate(reqs, SamplingParams(temperature=0.0, max_tokens=256, stop_token_ids=stop), use_tqdm=False); "
                "pickle.dump([parse_reader_to_readout(o.outputs[0].text) + '\\n' for o in outs], open(outp, 'wb'))"
            )
            subprocess.run([sys.executable, "-c", helper, a.reader_model, str(side), "1" if a.crop else "0",
                            in_pkl, out_pkl], check=True)
            pre = pickle.load(open(out_pkl, "rb"))

    proc = AutoProcessor.from_pretrained(a.model)
    stop = [proc.tokenizer.convert_tokens_to_ids("<|im_end|>"), proc.tokenizer.eos_token_id]
    text = proc.apply_chat_template(_messages(object(), DRAWING_PROMPT), tokenize=False, add_generation_prompt=True)
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=8192, limit_mm_per_prompt={"image": 1},
              mm_processor_kwargs=vllm_mm_kwargs(side), gpu_memory_utilization=0.85, generation_config="vllm", seed=0)
    reqs = [{"prompt": text + pf, "multi_modal_data": {"image": load_drawing(p, side, crop=a.crop)}}
            for (_, p, _), pf in zip(items, pre)]
    outs = llm.generate(reqs, SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens, stop_token_ids=stop),
                        use_tqdm=False)
    codes = [(pf + o.outputs[0].text).strip() or None for o, pf in zip(outs, pre)]
    from pebble import ProcessPool
    rows, extra = {}, {}
    with ProcessPool(max_workers=usable_cpus()) as pool:
        fs = [(u, pool.schedule(score, args=((g, c),), timeout=120)) for (u, _, g), c in zip(items, codes) if g]
        fx = [(u, pool.schedule(builds, args=(c,), timeout=120)) for (u, _, g), c in zip(items, codes) if not g]
        for u, f in fs:
            try:
                rows[u] = f.result()
            except Exception:  # noqa: BLE001
                rows[u] = {"valid": False, "abs_iou": 0.0, "own_iou": 0.0, "size_err": 1.0}
        for u, f in fx:
            try:
                extra[u] = bool(f.result())
            except Exception:  # noqa: BLE001
                extra[u] = False
    R = [r for r in rows.values() if r is not None]
    summ = {k: round(100 * float(np.mean([r[k] for r in R])), 1) if R else 0.0 for k in ("valid", "abs_iou", "own_iou")}
    summ["size_err_median"] = round(float(np.median([r["size_err"] for r in R if r["valid"]] or [1.0])), 3)
    summ["n"] = len(R)
    V_ok = [r for r in R if r["valid"] and r.get("pred_size", 0) > 0 and r.get("gt_size", 0) > 0]
    if len(V_ok) > 2:
        lg, lp = np.log([r["gt_size"] for r in V_ok]), np.log([r["pred_size"] for r in V_ok])
        corr = float(np.corrcoef(lg, lp)[0, 1]) if lg.std() > 1e-9 and lp.std() > 1e-9 else 0.0
        summ["size_corr_log"] = round(corr if np.isfinite(corr) else 0.0, 3)
        summ["size_within_5pct"] = round(100 * float(np.mean([abs(r["pred_size"] / r["gt_size"] - 1) <= 0.05
                                                               for r in V_ok])), 1)
    by = {}
    for u, r in rows.items():
        if r:
            src_k = u.split("_")[0] if u.startswith(("g0", "gt", "g20", "real")) else "recode"
            by.setdefault(src_k, []).append(r["abs_iou"])
    summ["abs_iou_by_source"] = {k: round(100 * float(np.mean(v)), 1) for k, v in by.items()}
    if extra:
        summ["extra_valid"] = round(100 * float(np.mean(list(extra.values()))), 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"summary": summ, "rows": rows, "extra_valid": extra}, open(a.out, "w"))
    pickle.dump({"items": [(u, p) for u, p, _ in items], "codes": codes},
                open(os.path.splitext(a.out)[0] + "_codes.pkl", "wb"))
    print(f"[draweval] {a.model}: {json.dumps(summ)}", flush=True)


if __name__ == "__main__":
    main()
