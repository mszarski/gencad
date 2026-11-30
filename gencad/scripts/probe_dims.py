"""Zero-shot dimension-reading probe: can a VLM read the numbers on an engineering drawing?

Fixes over the original probe:
  - Strips hole/feature count prefixes (`4X Ø6.0` -> `6.0`, not `4.0` + `6.0`).
  - Parses both `<value> : <label>` and `<label> : <value>`, while rejecting raw CadQuery code dumps (`import cadquery`,
    `Workplane(`, `.segment(`) so mode-collapsed code writers don't score accidental literal hits.
  - Evaluates distinct-value recall/precision cleanly (deduplicating `true` consistently with `pred`) as well as
    multiset recall (`recall_all`), and passes `mm.vlm_cad.vllm_mm_kwargs` so saved `processor_config.json` never
    silently downscales high-resolution sheets.
"""
import argparse
import gc
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROMPT = ("This is a mechanical engineering drawing. List every dimension written on it, one per line, as "
          "'<value> : <what it measures>' (for example '12.5 : overall width', 'Ø6.6 : hole diameter', "
          "'R2 : fillet radius'). Include every number that is a dimension; do not list title-block text.")
COUNT_PREFIX = re.compile(r"\b\d+\s*[xX]\s*(?=[ØøRr\d])")
NUM = re.compile(r"(?<![A-Za-z\d.])(\d+(?:\.\d+)?)")
CODE_HINT = re.compile(r"(\bimport\s+cadquery\b|\bcq\.Workplane\b|\.sketch\(\)|\.extrude\()")


def numbers(text):
    if not text or CODE_HINT.search(text):
        return []
    out = []
    for line in text.splitlines():
        line = COUNT_PREFIX.sub("", line.strip())
        if not line:
            continue
        if ":" in line:
            left, right = line.split(":", 1)
            got = NUM.findall(left) or NUM.findall(right)
        else:
            got = NUM.findall(line)
        out += [float(x) for x in got]
    return out


def score(pred, true, tol=0.051):
    T, P = list(true), list(pred)
    hit = 0
    for t in T:
        j = next((j for j, p in enumerate(P) if abs(p - t) <= tol), None)
        if j is not None:
            hit += 1
            P.pop(j)
    return hit, len(T), len(pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--extra", default=None)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--sides", type=int, nargs="+", default=[3100, 1600], help="longest image side in px")
    ap.add_argument("--crop", action="store_true", help="crop empty white margin before resizing")
    ap.add_argument("--max_tokens", type=int, default=1500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from mm.vlm_cad import load_drawing, vllm_mm_kwargs
    dims = json.load(open(os.path.join(a.data, "dims.json")))
    items = [(n, os.path.join(a.data, f"{n}.png"), [round(d["value"], 2) for d in v]) for n, v in dims.items()]
    extra = [(os.path.splitext(f)[0], os.path.join(a.extra, f), None) for f in sorted(os.listdir(a.extra))
             if f.endswith(".png")] if a.extra else []
    res = {}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for m in a.models:
        big = max(a.sides)
        proc = AutoProcessor.from_pretrained(m)
        stop = [proc.tokenizer.convert_tokens_to_ids("<|im_end|>"), proc.tokenizer.eos_token_id]
        llm = LLM(model=m, max_model_len=12288, limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=0.85,
                  mm_processor_kwargs=vllm_mm_kwargs(big), generation_config="vllm", trust_remote_code=True)
        sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, repetition_penalty=1.05, stop_token_ids=stop)
        text = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
                                        tokenize=False, add_generation_prompt=True)
        for side in a.sides:
            reqs, keys = [], []
            for name, path, true in items + extra:
                im = load_drawing(path, side=side, crop=a.crop)
                reqs.append({"prompt": text, "multi_modal_data": {"image": im}})
                keys.append((name, true))
            outs = llm.generate(reqs, sp, use_tqdm=False)
            hits = tot = npred = hits_all = tot_all = 0
            per = {}
            for (name, true), o in zip(keys, outs):
                txt = o.outputs[0].text
                per[name] = txt
                if true is None:
                    continue
                nums = numbers(txt)
                # Distinct values on both sides so repeated dimensions (e.g. 100 x 100) can reach 100 % recall
                true_uniq = []
                for tv in sorted(true):
                    if not true_uniq or abs(tv - true_uniq[-1]) > 0.051:
                        true_uniq.append(tv)
                pred_uniq = []
                for pv in sorted(set(nums)):
                    if not pred_uniq or abs(pv - pred_uniq[-1]) > 0.051:
                        pred_uniq.append(pv)
                h, t, p = score(pred_uniq, true_uniq)
                ha, ta, _ = score(nums, true)
                hits, tot, npred = hits + h, tot + t, npred + p
                hits_all, tot_all = hits_all + ha, tot_all + ta
            r = {"recall": round(hits / max(tot, 1), 3), "precision": round(hits / max(npred, 1), 3),
                 "recall_multiset": round(hits_all / max(tot_all, 1), 3),
                 "n_true": tot, "n_pred": npred, "answers": per}
            res[f"{m}@{side}"] = r
            print(f"[probe] {m} @{side}px: recall {r['recall']} precision {r['precision']} "
                  f"multiset_recall {r['recall_multiset']} ({tot} distinct true dims)", flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
        del llm
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
