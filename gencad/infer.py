"""Standalone local inference CLI: images, STEP file, or engineering drawing -> executable CadQuery (.py) + .step/.stl + preview.

Requires zero ground truth, zero benchmark parquets, and zero cloud APIs. Emitted `.py` scripts inline `near()` when
used so they run directly in standard Python or CQ-editor.

Examples:
  # 1 or 4 renders (+ optional text) -> CadQuery + STEP, with best-of-9 render agreement + orientation search + revision
  python infer.py --model results/vlm_grpo_self/model --images v0.png v1.png v2.png v3.png --best_of 9 --orient --revise --out out/part

  # Reverse-engineer an existing STEP file into clean editable CadQuery code
  python infer.py --model results/vlm_grpo_self/model --step input.step --best_of 9 --out out/rebuilt

  # Engineering drawing -> true-scale STEP in mm (optional two-stage base VLM dimension reader + CAD builder)
  python infer.py --model results/vlm_draw3/model --reader_model Qwen/Qwen3-VL-2B-Instruct --drawing sheet.png --best_of 8 --out out/drawn
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

READER_PROMPT = (
    "Read every dimension printed on this mechanical engineering drawing and summarize them in one line starting with "
    "'# read: ' using these sections separated by '; ':\n"
    "- 'size <X> x <Y> x <Z>' (overall bounding dimensions in mm)\n"
    "- 'dia <count>x <D>, ...' (hole/cylinder diameters, e.g. '4x 6.0, 20.0')\n"
    "- 'r <R>, ...' (fillet/arc radii, or 'all <R>' from general notes)\n"
    "- 'levels x <v>, y <v>, z <v>' (step heights/depths)\n"
    "- 'from edge x <v>, y <v>' (hole centre offsets from edges)\n"
    "Output ONLY the single '# read: ...' line using the exact numbers printed on the sheet."
)


def parse_reader_to_readout(text: str) -> str:
    """Normalize a reader VLM's output to a clean single `# read: ...` comment line."""
    for ln in text.strip().splitlines():
        ln = ln.strip().strip("`")
        if ln.lower().startswith("# read:"):
            return "# read: " + ln.split(":", 1)[1].strip()
    # Fallback: extract `<val> : <kind>` lines (probe_dims style) into `# read: ...`
    clean = re.sub(r"\s+", " ", text.strip())
    return "# read: " + clean[:400]


class LocalRunner:
    """Unified local generator supporting vLLM (fast GPU) or HuggingFace transformers (GPU/CPU fallback)."""

    def __init__(self, model_path: str, backend: str = "auto", drawing_side: int = 0, max_len: int = 8192,
                 gpu_mem: float = 0.85):
        import torch
        from mm.vlm_cad import configure, vllm_mm_kwargs
        configure(model_path, drawing_side=drawing_side or None)
        self.model_path = model_path
        self.drawing_side = drawing_side
        if backend == "auto":
            try:
                import vllm  # noqa: F401
                backend = "vllm" if torch.cuda.is_available() else "hf"
            except ImportError:
                backend = "hf"
        self.backend = backend
        if backend == "vllm":
            os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
            from transformers import AutoProcessor
            from vllm import LLM
            self.proc = AutoProcessor.from_pretrained(model_path)
            self.stop = [self.proc.tokenizer.convert_tokens_to_ids("<|im_end|>"), self.proc.tokenizer.eos_token_id]
            self.llm = LLM(model=model_path, dtype="bfloat16", max_model_len=max_len,
                           limit_mm_per_prompt={"image": 2}, mm_processor_kwargs=vllm_mm_kwargs(drawing_side or None),
                           gpu_memory_utilization=gpu_mem, generation_config="vllm", seed=0)
        else:
            from mm.vlm_cad import VLMCad
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            self.vlm = VLMCad.from_pretrained(model_path, dtype=dtype)
            if drawing_side:
                self.vlm.set_drawing_side(drawing_side)
            self.vlm.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def generate(self, images, prompt: str | None, prefill: str = "", n: int = 1, temp: float = 0.8,
                 max_new_tokens: int = 1280) -> list[str]:
        from mm.vlm_cad import _messages
        if self.backend == "vllm":
            from vllm import SamplingParams
            msg = self.proc.apply_chat_template(_messages(images, prompt), tokenize=False, add_generation_prompt=True)
            mm = {"multi_modal_data": {"image": images if isinstance(images, list) else images}} if images is not None else {}
            req = {"prompt": msg + prefill, **mm}
            outs = []
            g = self.llm.generate([req], SamplingParams(temperature=0.0, max_tokens=max_new_tokens,
                                                        stop_token_ids=self.stop), use_tqdm=False)
            outs.append((prefill + g[0].outputs[0].text).strip())
            if n > 1:
                s = self.llm.generate([req], SamplingParams(temperature=temp, n=n - 1, max_tokens=max_new_tokens,
                                                            stop_token_ids=self.stop), use_tqdm=False)
                outs.extend((prefill + o.text).strip() for o in s[0].outputs)
            return outs
        import torch
        dev = self.vlm.device
        # HF fallback (supports prefill via input_ids continuation)
        from mm.vlm_cad import encode_batch
        enc = encode_batch(self.vlm.processor, [images], [prompt])
        if prefill:
            pf_ids = self.vlm.tok(prefill, add_special_tokens=False, return_tensors="pt")["input_ids"]
            enc["input_ids"] = torch.cat([enc["input_ids"], pf_ids], dim=1)
            enc["attention_mask"] = torch.cat([enc["attention_mask"], torch.ones_like(pf_ids)], dim=1)
            if "mm_token_type_ids" in enc:
                enc["mm_token_type_ids"] = torch.cat([enc["mm_token_type_ids"], torch.zeros_like(pf_ids)], dim=1)
        enc = enc.to(dev)
        P = enc["input_ids"].shape[1]
        outs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            g = self.vlm.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                        pad_token_id=self.vlm.tok.pad_token_id)
            outs.append((prefill + self.vlm.tok.decode(g[0, P:], skip_special_tokens=True)).strip())
            if n > 1:
                enc_rep = {k: (v.repeat(n - 1, *([1] * (v.dim() - 1))) if k != "pixel_values" else v.repeat(n - 1, 1))
                           if torch.is_tensor(v) else v for k, v in enc.items()}
                if "image_grid_thw" in enc:
                    enc_rep["image_grid_thw"] = enc["image_grid_thw"].repeat(n - 1, 1)
                s = self.vlm.model.generate(**enc_rep, max_new_tokens=max_new_tokens, do_sample=True,
                                            temperature=temp, top_p=1.0, top_k=0,
                                            pad_token_id=self.vlm.tok.pad_token_id)
                for row in s:
                    outs.append((prefill + self.vlm.tok.decode(row[P:], skip_special_tokens=True)).strip())
        return outs


def orient_candidate(code: str, refs: list[np.ndarray], views: list[int], size: int = 128, margin: float = 0.5) -> str:
    """24-rotation search around the solid's bounding-box center against input `refs` (no files on disk required)."""
    from mm.cadquery_io import run_cadquery
    from scripts.orient_fix import AX, candidates
    from scripts.render_views import DIRS, render_matched, tessellate_cq
    shape = run_cadquery(code)
    if shape is None:
        return code
    tris, fid = tessellate_cq(shape)
    scores = []
    for _, m in candidates():
        t = tris @ m.T
        scores.append(float(np.mean([-np.abs(np.asarray(render_matched(t, fid, DIRS[k], size=size), np.float32) - ref).mean()
                                     for k, ref in zip(views, refs)])))
    best = int(np.argmax(scores))
    if best == 0 or scores[best] <= scores[0] + margin:
        return code
    bb = shape.BoundingBox()
    cx, cy, cz = round((bb.xmin + bb.xmax) / 2, 6), round((bb.ymin + bb.ymax) / 2, 6), round((bb.zmin + bb.zmax) / 2, 6)
    rot_lines = [f"r = r.rotate(({cx}, {cy}, {cz}), ({cx + AX[ax][0]}, {cy + AX[ax][1]}, {cz + AX[ax][2]}), {deg})"
                 for ax, deg in candidates()[best][0]]
    return code.rstrip() + "\n" + "\n".join(rot_lines)


def main():
    ap = argparse.ArgumentParser(description="Local images / STEP / drawing -> CadQuery + STEP")
    ap.add_argument("--model", required=True, help="path or Hub id of fine-tuned VLM (e.g. results/vlm_grpo_self/model)")
    ap.add_argument("--reader_model", default=None,
                    help="optional base VLM (e.g. Qwen/Qwen3-VL-2B-Instruct) to read drawing dimensions before building")
    ap.add_argument("--images", nargs="*", default=[], help="1 to 4 view PNG/JPG images")
    ap.add_argument("--step", default=None, help="input STEP file to render into 4 canonical views and reconstruct")
    ap.add_argument("--drawing", default=None, help="input engineering drawing PNG/JPG")
    ap.add_argument("--crop_drawing", action="store_true", default=True, help="crop empty white margin for the reader")
    ap.add_argument("--no_crop_drawing", dest="crop_drawing", action="store_false")
    ap.add_argument("--crop_writer", action="store_true", default=False,
                    help="crop empty white margin for the CAD writer (default: False for models trained uncropped)")
    ap.add_argument("--drawing_side", type=int, default=2048)
    ap.add_argument("--text", default=None, help="optional text description / constraint")
    ap.add_argument("--best_of", type=int, default=1, help="number of candidates (1 = greedy; e.g. 9 for renders, 8 for drawings)")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--orient", action="store_true", help="run 24-orientation search on render inputs")
    ap.add_argument("--revise", action="store_true", help="run 1 guarded visual self-revision turn on render inputs")
    ap.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--max_new_tokens", type=int, default=1280)
    ap.add_argument("--out", required=True, help="output stem (writes <out>.py, <out>.step, <out>.stl, <out>_preview.png)")
    a = ap.parse_args()

    if sum([bool(a.images), bool(a.step), bool(a.drawing)]) != 1:
        ap.error("Provide exactly one of --images, --step, or --drawing.")

    import cadquery as cq
    from mm.cad_helpers import make_standalone
    from mm.cadquery_io import run_cadquery
    from mm.vlm_cad import (DRAWING_PROMPT, READOUT_ONLY_PROMPT, compose_views, configure, is_readout_only_model,
                            load_drawing, normalize_readout_line, revision_text)
    from scripts.render_views import DIRS, render, tessellate_cq
    from scripts.revise_guard import agreement_refs

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    meta = {"model": a.model, "best_of": a.best_of}

    if a.drawing:
        prefill = ""
        if a.reader_model:
            ro_mode = is_readout_only_model(a.reader_model)
            reader = LocalRunner(a.reader_model, backend=a.backend, drawing_side=a.drawing_side, gpu_mem=0.4)
            sheet_r = load_drawing(a.drawing, side=a.drawing_side, crop=a.crop_drawing)
            r_prompt = READOUT_ONLY_PROMPT if ro_mode else READER_PROMPT
            raw_read = reader.generate(sheet_r, r_prompt, n=1, max_new_tokens=256)[0]
            prefill = (normalize_readout_line(raw_read) if ro_mode else parse_reader_to_readout(raw_read)) + "\n"
            meta["readout"] = prefill.strip()
            del reader
            import gc
            gc.collect()
        runner = LocalRunner(a.model, backend=a.backend, drawing_side=a.drawing_side, gpu_mem=0.45 if a.reader_model else 0.85)
        sheet = load_drawing(a.drawing, side=a.drawing_side, crop=a.crop_writer)
        cands = runner.generate(sheet, DRAWING_PROMPT, prefill=prefill, n=max(1, a.best_of), temp=a.temp,
                                max_new_tokens=a.max_new_tokens)
        if len(cands) > 1:
            from scripts.bon_drawings import pick as pick_drawing
            info = pick_drawing((None, cands, "tri", a.drawing))
            best_idx = info["pick"]
            meta["agreement"] = info["agree"][best_idx]
            meta["spec_score"] = info["specs"][best_idx]
            meta["hlr_score"] = info["hlr"][best_idx]
        else:
            best_idx = 0
        code = cands[best_idx]
    else:
        configure(a.model)
        if a.step:
            in_shape = cq.importers.importStep(a.step).val()
            tris_in, fid_in = tessellate_cq(in_shape)
            view_ims = [render(tris_in, fid_in, d, size=448) for d in DIRS]
        else:
            view_ims = [Image.open(p).convert("RGB") for p in a.images[:4]]
        views = [0] if len(view_ims) == 1 else list(range(min(len(view_ims), 4)))
        refs_128 = [np.asarray(im.convert("L").resize((128, 128), Image.BILINEAR), np.float32) for im in view_ims[:len(views)]]
        runner = LocalRunner(a.model, backend=a.backend)
        grid = compose_views(view_ims[:len(views)])
        cands = runner.generate(grid, a.text, n=max(1, a.best_of), temp=a.temp, max_new_tokens=a.max_new_tokens)
        if a.orient:
            cands = [orient_candidate(c, refs_128, views) if c else c for c in cands]
        scores = [agreement_refs(c, refs_128, views, size=128) for c in cands]
        best_idx = max(range(len(cands)), key=lambda i: (scores[i] if scores[i] is not None else -1e9, i == 0))
        code, best_agr = cands[best_idx], scores[best_idx]

        if a.revise:
            from scripts.build_revision import error_of
            sh1, err1 = error_of(code) if code else (None, "empty program")
            if err1 is None and sh1 is not None:
                t1, f1 = tessellate_cq(sh1)
                att_grid = compose_views([render(t1, f1, DIRS[k], size=448) for k in views])
                rev_imgs = [grid, att_grid]
            else:
                rev_imgs = [grid]
            rev_prompt = revision_text(a.text, code or "", err1 if sh1 is None else None)
            rev_code = runner.generate(rev_imgs, rev_prompt, n=1, max_new_tokens=a.max_new_tokens)[0]
            if a.orient and rev_code:
                rev_code = orient_candidate(rev_code, refs_128, views)
            rev_agr = agreement_refs(rev_code, refs_128, views, size=128)
            if rev_agr is not None and (best_agr is None or rev_agr > best_agr):
                code, best_agr = rev_code, rev_agr
                meta["revised"] = True
        meta["render_agreement"] = best_agr

    standalone = make_standalone(code or "")
    with open(f"{a.out}.py", "w") as f:
        f.write(standalone + ("\n" if not standalone.endswith("\n") else ""))
    shape = run_cadquery(standalone)
    meta["valid"] = shape is not None
    if shape is not None:
        bb = shape.BoundingBox()
        meta["bbox_mm"] = [round(bb.xlen, 3), round(bb.ylen, 3), round(bb.zlen, 3)]
        cq.exporters.export(cq.Workplane().add(shape), f"{a.out}.step")
        cq.exporters.export(cq.Workplane().add(shape), f"{a.out}.stl")
        tris, fid = tessellate_cq(shape)
        prev = compose_views([render(tris, fid, d, size=448) for d in DIRS], grid_side=896)
        prev.save(f"{a.out}_preview.png")
    with open(f"{a.out}.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
