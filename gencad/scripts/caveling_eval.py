"""Zero-Qwen evaluation + fine-tune probe for `caveman-so/caveling-2-mini` (Inkling-2-Mini concise-reasoning MoE).

Tests whether an Inkling-2-Mini-class model can replace Qwen3-VL-2B end-to-end across:
  1. 3D renders -> CadQuery (`test_real` Fusion 360 Gallery stratified subset: greedy, Bo4+orient, +1 guarded repair)
  2. 2D engineering drawings -> true-mm CadQuery (`draw5_val` stratified subset + all 49 external `CADGenBench` sheets)
  3. On-GPU multimodal LoRA SFT timing, peak VRAM, and loss curve probe (`--probe_ft`, isolated subprocess)

All vLLM and Unsloth GPU passes run in isolated child subprocesses so the main coordinator stays CUDA-free (preventing
`fork`-after-CUDA hangs in OCCT/CadQuery worker pools and freeing 100% of VRAM between stages).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import multiprocessing as mp
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mm.sysutil import usable_cpus  # noqa: E402

MODEL_DEFAULT = "caveman-so/caveling-2-mini"
INKLING_EOS_ID = 200006  # <|content_model_end_sampling|>

NEAR_DOC = (
    "- `near((x, y, z), ...)` is pre-imported in the execution namespace: `wp.edges(near((x, y, z))).fillet(r)` selects "
    "the edge (including circular edges) whose closest point is nearest `(x, y, z)`."
)

REAL_PROMPT = f"""The image is a 2x2 grid of orthographic renders of one mechanical part, all at the same scale:
- Top-left: isometric view from direction (+1, +1, +1) towards the origin (Z up)
- Top-right: isometric view from direction (-1, -1, -1) from below (Z up)
- Bottom-left: front view from -Y looking towards +Y (X right, Z up)
- Bottom-right: top view from +Z looking down towards -Z (X right, Y up)

Reconstruct this part as an executable CadQuery Python program:
- Use any CadQuery features needed: `cq.Workplane` sketches (`.box`, `.cylinder`, `.rect`, `.circle`, `.segment`, `.arc`, `.close().assemble()`), `.extrude`, `.revolve`, `.hole` / `.cboreHole` / `.cskHole`, `.fillet`, `.chamfer`, `.shell`, and boolean `.union` / `.cut` / `.intersect`.
{NEAR_DOC}
- Prefer clean, reliable solid primitives and explicit workplane origins (`cq.Workplane('XY', origin=(0, 0, z0))`) combined with `.union()` / `.cut()` over brittle chained topological face selectors; keep fillet/chamfer radii safely smaller than adjacent wall thicknesses so OpenCascade succeeds.
- Centre the part near the origin and match the exact axes, orientation, and proportions shown across all four views.
- Start with `import cadquery as cq` and assign the final single `cq.Workplane` or `cq.Shape` solid to `r`.
Return only one ```python code block."""

DRAW_PROMPT = f"""Reconstruct the 3D mechanical part shown on this 2D engineering drawing as an executable CadQuery Python program at exact millimetre scale:
- Read every printed dimension, diameter (`Ø`), radius (`R`), hole count (`Nx`), section/detail callout (`SECTION`, `DETAIL`), and note carefully in millimetres.
- Sum collinear chain or ordinate dimensions across views to determine true overall spans (`X`, `Y`, `Z`). Do NOT multiply geometry by `DETAIL (2:1)` view magnification — always use the printed numeric mm values.
- If the drawing shows a 2D unfolded sheet-metal flat pattern with dashed bend lines or bend callouts (`BEND`, `PLIAGE`, `90°`, thickness `t`), fold the flanges in 3D to build the finished 3D bent sheet-metal part (not the flat 2D blank).
- Standard view alignment when views are arranged orthographically: Front view looks from `-Y` towards `+Y` (`X` right, `Z` up); Top view looks from `+Z` down (`X` right, `Y` up); Side view looks along `X` (`Z` up). Centre the finished solid near `(0, 0, 0)`.
{NEAR_DOC}
- First line inside the code block MUST be a summary comment in mm:
  `# read: size <X> x <Y> x <Z>; dia <count>x <D>, ...; r <R>, ...`
- Then `import cadquery as cq` and build the exact 3D solid in mm, assigning the final solid to `r`.
Return only one ```python code block."""


def parse_caveling_output(raw: str) -> dict:
    """Split Inkling/Caveling raw output into thinking trace, `# read:` header (if any), and clean CadQuery code."""
    from mm.vlm_cad import normalize_readout_line
    raw = raw or ""
    think = ""
    body = raw
    if "<|content_thinking|>" in raw:
        after_t = raw.split("<|content_thinking|>", 1)[1]
        think = after_t.split("<|end_message|>", 1)[0].strip()
    if "<|content_text|>" in raw:
        body = raw.split("<|content_text|>")[-1]
        body = body.split("<|end_message|>", 1)[0].split("<|content_model_end_sampling|>", 1)[0].strip()
    else:
        body = raw.replace("<|end_message|>", "\n").replace("<|content_model_end_sampling|>", "").strip()

    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", body, flags=re.S | re.I)
    if not blocks and raw != body:
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.S | re.I)
    code = (blocks[-1] if blocks else body).strip()

    readout = ""
    for src in (code, body):
        for ln in src.splitlines():
            s = ln.strip().strip("`")
            if s.lower().startswith("# read:") or s.lower().startswith("read:"):
                readout = normalize_readout_line(s)
                break
        if readout:
            break

    # Strip any markdown fences or stray special tokens inside code
    clean_lines = []
    for ln in code.splitlines():
        if ln.strip().startswith("```") or "<|" in ln:
            continue
        if ln.strip().lower().startswith("# read:"):
            continue
        clean_lines.append(ln)
    clean_code = "\n".join(clean_lines).strip()
    if clean_code and not re.search(r"(?:^|\n)\s*r\s*=", clean_code):
        m_alt = re.findall(r"(?:^|\n)\s*(result|part|solid|body)\s*=", clean_code)
        if m_alt:
            clean_code = f"{clean_code}\nr = {m_alt[-1]}"
    if readout and clean_code:
        clean_code = f"{readout}\n{clean_code}"
    return {"think": think, "body": body, "readout": readout, "code": clean_code or None}


def run_cq_trace(code: str | None):
    """Execute `code` in our CadQuery namespace (`cq` + `near`), returning `(shape_or_None, error_str_or_None)`."""
    if not code or not code.strip():
        return None, "Empty program."
    import cadquery as cq
    from mm.cad_helpers import namespace
    from mm.cadquery_io import run_cadquery
    try:
        s = run_cadquery(code)
        if s is not None:
            return s, None
    except Exception:  # noqa: BLE001
        pass
    ns = namespace()
    try:
        exec(code, ns)
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc().splitlines()
        return None, "\n".join(tb[-6:]) if tb else f"{type(e).__name__}: {e}"
    r = ns.get("r")
    if r is None:
        alt = [k for k in ("result", "part", "solid", "body") if k in ns and ns[k] is not None]
        if alt:
            return None, f"Variable `r` was not assigned (found `{alt[0]}`; end your script with `r = {alt[0]}`)."
        return None, "Program finished without assigning the final solid to variable `r`."
    if hasattr(r, "vals"):
        vals = [o for o in r.vals() if isinstance(o, cq.Shape)]
        if len(vals) != 1:
            return None, f"`r.vals()` has {len(vals)} shapes instead of 1 combined solid (use `.union()` / `.cut()`)."
        sh = vals[0]
    elif isinstance(r, cq.Shape):
        sh = r
    else:
        return None, f"`r` has unsupported type `{type(r).__name__}` instead of CadQuery Workplane/Shape."
    if not sh.Solids():
        return None, "`r` contains 0 3D solids (e.g. un-extruded 2D wire/sketch)."
    if not sh.isValid() or sh.Volume() <= 1e-9:
        return None, "`r` is an invalid or zero-volume OpenCascade solid."
    return sh, None


def _pil_to_data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.standard_b64encode(buf.getvalue()).decode()


def _vllm_worker(in_pkl: str, out_pkl: str) -> None:
    """Isolated GPU subprocess: runs batched vLLM generation on `caveling-2-mini` and exits to release all VRAM."""
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    payload = pickle.load(open(in_pkl, "rb"))
    model_id = payload["model"]
    tasks = payload["tasks"]  # list of dicts: {images: [png_bytes, ...], prompt: str, effort: float, n: int, temp: float, max_tokens: int}
    max_len = payload.get("max_len", 32768)
    chunk = payload.get("chunk", 64)

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(model_id)
    eos_id = getattr(proc.tokenizer, "eos_token_id", None) or INKLING_EOS_ID
    stop_ids = list({INKLING_EOS_ID, eos_id})

    llm = LLM(
        model=model_id,
        max_model_len=max_len,
        max_num_seqs=32,
        limit_mm_per_prompt={"image": 2},
        gpu_memory_utilization=0.88,
        seed=0,
    )
    print(f"[vllm-worker] loaded {model_id} in {time.time() - t0:.1f}s for {len(tasks)} tasks", flush=True)

    def build_prompt_req(t):
        ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in t["images"]]
        content = [{"type": "image"} for _ in ims] + [{"type": "text", "text": t["prompt"]}]
        txt = proc.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=t.get("effort", 0.7),
        )
        mm = ims[0] if len(ims) == 1 else ims
        return {"prompt": txt, "multi_modal_data": {"image": mm}}, ims

    # Quick 1-item smoke check on raw prompt+multi_modal_data; fallback to llm.chat if needed
    use_chat = False
    if tasks:
        try:
            req0, _ = build_prompt_req(tasks[0])
            _ = llm.generate([req0], SamplingParams(temperature=0.0, max_tokens=4, stop_token_ids=stop_ids,
                                                    skip_special_tokens=False), use_tqdm=False)
        except Exception as e:  # noqa: BLE001
            print(f"[vllm-worker] raw generate smoke raised ({e}); switching to llm.chat()", flush=True)
            use_chat = True

    results = [None] * len(tasks)
    # Group tasks by identical (n, temp, max_tokens, effort) so vLLM batches them cleanly
    groups: dict[tuple, list[int]] = {}
    for idx, t in enumerate(tasks):
        key = (int(t.get("n", 1)), round(float(t.get("temp", 0.0)), 3), int(t.get("max_tokens", 8192)),
               round(float(t.get("effort", 0.7)), 2))
        groups.setdefault(key, []).append(idx)

    for (n, temp, max_tok, eff), idxs in groups.items():
        sp = SamplingParams(
            n=n,
            temperature=temp,
            top_p=0.95 if temp > 0 else 1.0,
            max_tokens=max_tok,
            stop_token_ids=stop_ids,
            skip_special_tokens=False,
        )
        for s in range(0, len(idxs), chunk):
            sub = idxs[s:s + chunk]
            t1 = time.time()
            if not use_chat:
                reqs = [build_prompt_req(tasks[i])[0] for i in sub]
                outs = llm.generate(reqs, sp, use_tqdm=False)
            else:
                msgs = []
                for i in sub:
                    ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in tasks[i]["images"]]
                    c = [{"type": "image_url", "image_url": {"url": _pil_to_data_url(im)}} for im in ims]
                    c.append({"type": "text", "text": tasks[i]["prompt"]})
                    msgs.append([{"role": "user", "content": c}])
                outs = llm.chat(msgs, sp, chat_template_kwargs={"reasoning_effort": eff}, use_tqdm=False)

            tot_tok = 0
            for i, o in zip(sub, outs):
                cand_list = []
                for out_item in o.outputs:
                    tot_tok += len(out_item.token_ids)
                    parsed = parse_caveling_output(out_item.text)
                    parsed["n_tokens"] = len(out_item.token_ids)
                    cand_list.append(parsed)
                results[i] = cand_list
            dt = max(time.time() - t1, 1e-3)
            print(f"[vllm-worker] group(n={n},T={temp},eff={eff}) {min(s + chunk, len(idxs))}/{len(idxs)} "
                  f"in {dt:.1f}s ({tot_tok / dt:.0f} tok/s, {tot_tok / max(len(sub) * n, 1):.0f} tok/out)", flush=True)

    pickle.dump(results, open(out_pkl, "wb"))


def call_vllm_subprocess(model: str, tasks: list[dict], max_len: int = 32768, chunk: int = 64) -> list[list[dict]]:
    if not tasks:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        inp = os.path.join(tmp, "in.pkl")
        outp = os.path.join(tmp, "out.pkl")
        pickle.dump({"model": model, "tasks": tasks, "max_len": max_len, "chunk": chunk}, open(inp, "wb"))
        subprocess.run([sys.executable, os.path.abspath(__file__), "--_vllm_worker", inp, outp], check=True)
        return pickle.load(open(outp, "rb"))


def _img_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _eval_real_cand_worker(args):
    """Evaluate 3D-render candidates for one part without GT: orient each valid solid across 24 rotations, return best."""
    codes, stem = args
    from scripts.orient_fix import AX, candidates as rot_candidates
    from scripts.render_views import DIRS, render_matched, render, tessellate_cq
    from scripts.select_render import load_input
    from mm.vlm_cad import compose_views

    views = [0, 1, 2, 3]
    refs = load_input(stem, views, 128)
    best_idx, best_mae, best_code, best_err = 0, 1e9, codes[0] if codes else None, None
    cand_info = []
    for idx, code in enumerate(codes):
        shape, err = run_cq_trace(code)
        if shape is None:
            cand_info.append({"valid": False, "mae": 1e9, "err": err, "oriented_code": code})
            if idx == 0:
                best_err = err
            continue
        try:
            tris, fid = tessellate_cq(shape)
            maes = []
            for _, m in rot_candidates():
                t = tris @ m.T
                mae = float(np.mean([np.abs(np.asarray(render_matched(t, fid, DIRS[k], size=128), np.float32) - ref).mean()
                                     for k, ref in zip(views, refs)]))
                maes.append(mae)
            r_best = int(np.argmin(maes))
            mae_0, mae_b = maes[0], maes[r_best]
            ocode = code
            if r_best != 0 and mae_b + 0.5 < mae_0:
                calls = rot_candidates()[r_best][0]
                bb = shape.BoundingBox()
                cx = round((bb.xmin + bb.xmax) / 2, 6)
                cy = round((bb.ymin + bb.ymax) / 2, 6)
                cz = round((bb.zmin + bb.zmax) / 2, 6)
                rlines = [f"r = r.rotate(({cx}, {cy}, {cz}), ({cx + AX[ax][0]}, {cy + AX[ax][1]}, {cz + AX[ax][2]}), {deg})"
                          for ax, deg in calls]
                ocode = code.rstrip() + "\n" + "\n".join(rlines)
                mae_use = mae_b
            else:
                mae_use = mae_0
            cand_info.append({"valid": True, "mae": mae_use, "err": None, "oriented_code": ocode})
            if mae_use < best_mae:
                best_idx, best_mae, best_code, best_err = idx, mae_use, ocode, None
        except Exception as e:  # noqa: BLE001
            cand_info.append({"valid": False, "mae": 1e9, "err": str(e), "oriented_code": code})

    # Render a 4-view 896px preview of best_code if valid (for optional Turn 1 visual self-repair)
    preview_png = None
    if best_mae < 1e8 and best_code:
        sh2, _ = run_cq_trace(best_code)
        if sh2 is not None:
            try:
                t2, f2 = tessellate_cq(sh2)
                ims = [render(t2, f2, DIRS[k], size=448) for k in views]
                preview_png = _img_bytes(compose_views(ims, grid_side=896))
            except Exception:  # noqa: BLE001
                preview_png = None
    return {"best_idx": best_idx, "best_mae": best_mae, "best_code": best_code, "best_err": best_err,
            "cands": cand_info, "preview_png": preview_png}


def _orient_and_pick_draw_worker(args):
    """Orient drawing candidates via 24-rot HLR view check (no GT), run `tri` picker, and prepare audit string + GT IoU."""
    gt_code, codes, png_path = args
    from mm.cadquery_io import iou, run_cadquery
    from mm.hlr_check import extract_sheet_views, hlr_score
    from mm.spec_check import measure_shape, spec_score
    from scripts.bon_drawings import _centred, pick as bon_pick
    from scripts.orient_fix import AX, candidates as rot_candidates

    sv = None
    if png_path and os.path.exists(png_path):
        try:
            sv = extract_sheet_views(png_path)
        except Exception:  # noqa: BLE001
            sv = None

    oriented_codes = []
    traces = []
    for c in codes:
        sh, err = run_cq_trace(c)
        traces.append(err)
        if sh is None or sv is None or not sv.get("views"):
            oriented_codes.append(c)
            continue
        try:
            base_h = hlr_score(_centred(sh), sv)["total"]
            best_h, best_calls = base_h, None
            # Test the 6 principal face-up orientations + Z spins only when base HLR is weak (< 0.62)
            if base_h < 0.62:
                bb = sh.BoundingBox()
                cx, cy, cz = (bb.xmin + bb.xmax) / 2, (bb.ymin + bb.ymax) / 2, (bb.zmin + bb.zmax) / 2
                for calls, _ in rot_candidates()[1:]:
                    s_rot = sh
                    for ax, deg in calls:
                        ux, uy, uz = AX[ax]
                        s_rot = s_rot.rotate((cx, cy, cz), (cx + ux, cy + uy, cz + uz), deg)
                    h = hlr_score(_centred(s_rot), sv)["total"]
                    if h > best_h + 0.06:
                        best_h, best_calls = h, calls
            if best_calls:
                bb = sh.BoundingBox()
                cx = round((bb.xmin + bb.xmax) / 2, 6)
                cy = round((bb.ymin + bb.ymax) / 2, 6)
                cz = round((bb.zmin + bb.zmax) / 2, 6)
                rlines = [f"r = r.rotate(({cx}, {cy}, {cz}), ({cx + AX[ax][0]}, {cy + AX[ax][1]}, {cz + AX[ax][2]}), {deg})"
                          for ax, deg in best_calls]
                oriented_codes.append(c.rstrip() + "\n" + "\n".join(rlines))
            else:
                oriented_codes.append(c)
        except Exception:  # noqa: BLE001
            oriented_codes.append(c)

    picked = bon_pick((gt_code, oriented_codes, "tri", png_path))
    p_idx = picked["pick"] if picked else 0
    p_code = oriented_codes[p_idx] if oriented_codes else None
    p_sh, p_err = run_cq_trace(p_code)

    audit = ""
    qual = -1.0
    if p_sh is None:
        audit = f"Build failed with error:\n{p_err or traces[p_idx] or 'Unknown CadQuery error'}"
    else:
        cs = _centred(p_sh)
        info = measure_shape(cs) or {"spans": {"x": 0.0, "y": 0.0, "z": 0.0}, "dias": []}
        ro = p_code.splitlines()[0] if p_code and p_code.lstrip().startswith("# read:") else ""
        sp_s = spec_score(cs, ro)["total"] if ro else 0.5
        hl_s = hlr_score(cs, sv)["total"] if (sv and sv.get("views")) else 0.5
        qual = 0.6 * sp_s + 0.4 * hl_s
        bx, by, bz = info["spans"]["x"], info["spans"]["y"], info["spans"]["z"]
        dias = [f"{cnt}x Ø{d:.2f}" for d, cnt in sorted(info.get("dias", []))[:10]]
        audit = (f"Program built a valid solid, with bounding box {bx:.2f} x {by:.2f} x {bz:.2f} mm "
                 f"(sorted {sorted([round(bx, 2), round(by, 2), round(bz, 2)])}), "
                 f"detected cylindrical hole/boss diameters {dias}, spec match={sp_s:.2f}, "
                 f"orthographic HLR view IoU={hl_s:.2f}.")

    return {
        "oriented_codes": oriented_codes,
        "picked": picked,
        "pick_idx": p_idx,
        "pick_code": p_code,
        "pick_valid": p_sh is not None,
        "pick_qual": qual,
        "audit": audit,
    }


def _score_single_draw_repair(args):
    """Check if repaired drawing code beats prior pick on GT-free `0.6*spec + 0.4*hlr` and compute GT IoU if GT exists."""
    gt_code, orig_code, orig_valid, orig_qual, rep_code, png_path = args
    from mm.cadquery_io import iou, run_cadquery
    from mm.hlr_check import extract_sheet_views, hlr_score
    from mm.spec_check import spec_score
    from scripts.bon_drawings import _centred
    from scripts.orient_fix import AX, candidates as rot_candidates

    sv = None
    if png_path and os.path.exists(png_path):
        try:
            sv = extract_sheet_views(png_path)
        except Exception:  # noqa: BLE001
            sv = None

    final_code = orig_code
    used_repair = False
    if rep_code:
        sh, _ = run_cq_trace(rep_code)
        if sh is not None:
            # Allow HLR orientation snap on repaired solid too
            if sv and sv.get("views"):
                base_h = hlr_score(_centred(sh), sv)["total"]
                best_h, best_calls = base_h, None
                if base_h < 0.62:
                    bb = sh.BoundingBox()
                    cx, cy, cz = (bb.xmin + bb.xmax) / 2, (bb.ymin + bb.ymax) / 2, (bb.zmin + bb.zmax) / 2
                    for calls, _ in rot_candidates()[1:]:
                        s_rot = sh
                        for ax, deg in calls:
                            ux, uy, uz = AX[ax]
                            s_rot = s_rot.rotate((cx, cy, cz), (cx + ux, cy + uy, cz + uz), deg)
                        h = hlr_score(_centred(s_rot), sv)["total"]
                        if h > best_h + 0.06:
                            best_h, best_calls = h, calls
                if best_calls:
                    bb = sh.BoundingBox()
                    cx = round((bb.xmin + bb.xmax) / 2, 6)
                    cy = round((bb.ymin + bb.ymax) / 2, 6)
                    cz = round((bb.zmin + bb.zmax) / 2, 6)
                    rlines = [f"r = r.rotate(({cx}, {cy}, {cz}), ({cx + AX[ax][0]}, {cy + AX[ax][1]}, {cz + AX[ax][2]}), {deg})"
                              for ax, deg in best_calls]
                    rep_code = rep_code.rstrip() + "\n" + "\n".join(rlines)
                    sh, _ = run_cq_trace(rep_code)
            if sh is not None:
                cs = _centred(sh)
                ro = rep_code.splitlines()[0] if rep_code.lstrip().startswith("# read:") else (
                    orig_code.splitlines()[0] if orig_code and orig_code.lstrip().startswith("# read:") else ""
                )
                sp_s = spec_score(cs, ro)["total"] if ro else 0.5
                hl_s = hlr_score(cs, sv)["total"] if (sv and sv.get("views")) else 0.5
                new_qual = 0.6 * sp_s + 0.4 * hl_s
                if (not orig_valid) or (new_qual > orig_qual + 0.02):
                    final_code = rep_code
                    used_repair = True

    f_sh, _ = run_cq_trace(final_code)
    gt_iou_val = None
    if gt_code:
        g = run_cadquery(gt_code)
        if g is not None:
            if f_sh is not None:
                try:
                    gt_iou_val = float(min(iou(_centred(g), _centred(f_sh)), 1.0))
                except Exception:  # noqa: BLE001
                    gt_iou_val = 0.0
            else:
                gt_iou_val = 0.0
    return {"final_code": final_code, "final_valid": f_sh is not None, "used_repair": used_repair, "gt_iou": gt_iou_val}


# Reasoning-effort per stage; defaults reproduce the zero-shot / v1 evaluations, `--effort` overrides them
# (models trained at effort 0.25-0.55 should be scored near 0.45 so wild sheets stay under the 8k-token cap).
EFF = {"real_g": 0.7, "real_s": 0.6, "draw_g": 0.75, "draw_s": 0.65}


def run_real_suite(model: str, real_dir: str, n_real: int, out_dir: str) -> dict:
    import pandas as pd
    from pebble import ProcessPool
    from mm.vlm_cad import compose_views
    from scripts.rich_iou import score as rich_score

    dfs = [pd.read_parquet(os.path.join(real_dir, sh, "parts.parquet")).assign(shard=sh)
           for sh in sorted(os.listdir(real_dir)) if os.path.exists(os.path.join(real_dir, sh, "parts.parquet"))]
    df = pd.concat(dfs, ignore_index=True)

    # Deterministic stratified selection across all families (e.g. 25 each of chamfer, fillet, plain, revolve)
    rng = np.random.RandomState(0)
    fams = sorted(df.family.unique())
    per_fam = max(1, n_real // len(fams))
    chosen = []
    for f in fams:
        sub = df[df.family == f].sort_values("uid")
        take = rng.choice(len(sub), size=min(per_fam, len(sub)), replace=False)
        chosen.append(sub.iloc[sorted(take)])
    sub_df = pd.concat(chosen, ignore_index=True)

    uids = list(sub_df.uid)
    families = list(sub_df.family)
    gt_codes = list(sub_df.code)
    stems = [os.path.join(real_dir, sh, "renders", u) for sh, u in zip(sub_df.shard, sub_df.uid)]

    grid_bytes = []
    for st in stems:
        ims = [Image.open(f"{st}_{k}.png").convert("RGB") for k in range(4)]
        grid_bytes.append(_img_bytes(compose_views(ims, grid_side=896)))

    print(f"[real] running Turn 0 greedy + 3 samples on {len(uids)} stratified Fusion 360 test parts", flush=True)
    tasks_g = [{"images": [gb], "prompt": REAL_PROMPT, "effort": EFF["real_g"], "n": 1, "temp": 0.0, "max_tokens": 8192}
               for gb in grid_bytes]
    tasks_s = [{"images": [gb], "prompt": REAL_PROMPT, "effort": EFF["real_s"], "n": 3, "temp": 0.9, "max_tokens": 8192}
               for gb in grid_bytes]
    outs_all = call_vllm_subprocess(model, tasks_g + tasks_s)
    outs_g, outs_s = outs_all[:len(uids)], outs_all[len(uids):]

    all_cands = [[outs_g[i][0]["code"]] + [x["code"] for x in outs_s[i]] for i in range(len(uids))]
    greedy_codes = [c[0] for c in all_cands]
    mean_tok_g = float(np.mean([outs_g[i][0]["n_tokens"] for i in range(len(uids))]))

    # Orient + pick best candidate by input-render match (zero GT)
    with ProcessPool(max_workers=usable_cpus(), max_tasks=40, context=mp.get_context("spawn")) as pool:
        futs = [pool.schedule(_eval_real_cand_worker, args=((all_cands[i], stems[i]),), timeout=180)
                for i in range(len(uids))]
        bo4_picks = []
        for i, fu in enumerate(futs):
            try:
                bo4_picks.append(fu.result())
            except Exception as e:  # noqa: BLE001
                bo4_picks.append({"best_idx": 0, "best_mae": 1e9, "best_code": greedy_codes[i],
                                  "best_err": str(e), "cands": [], "preview_png": None})

    bo4_codes = [p["best_code"] for p in bo4_picks]

    # Also orient greedy alone for fair comparison
    with ProcessPool(max_workers=usable_cpus(), max_tasks=40, context=mp.get_context("spawn")) as pool:
        futs_g = [pool.schedule(_eval_real_cand_worker, args=(([greedy_codes[i]], stems[i]),), timeout=180)
                  for i in range(len(uids))]
        greedy_orient_codes = []
        for i, fu in enumerate(futs_g):
            try:
                greedy_orient_codes.append(fu.result()["best_code"])
            except Exception:  # noqa: BLE001
                greedy_orient_codes.append(greedy_codes[i])

    # Turn 1 Guarded Self-Repair on parts that failed to build or have noticeable render mismatch (MAE > 5.0)
    repair_idx, repair_tasks = [], []
    for i, p in enumerate(bo4_picks):
        if p["best_mae"] > 5.0:
            repair_idx.append(i)
            if p["preview_png"] is not None:
                rp = (
                    "Image 1 is the target 2x2 orthographic render grid (+iso, -iso, front -Y, top +Z). "
                    "Image 2 is the 2x2 render grid of your current CadQuery program below:\n"
                    f"```python\n{p['best_code']}\n```\n"
                    "Compare Image 1 and Image 2 carefully (check proportions, missing holes/cuts/revolve profiles, "
                    "chamfers/fillets, and orientation) and return an improved executable CadQuery program assigning `r`."
                )
                repair_tasks.append({"images": [grid_bytes[i], p["preview_png"]], "prompt": rp,
                                     "effort": EFF["real_g"], "n": 1, "temp": 0.2, "max_tokens": 8192})
            else:
                rp = (
                    f"{REAL_PROMPT}\n\nYour previous attempt failed to build:\n"
                    f"```python\n{p['best_code'] or ''}\n```\nError:\n{p['best_err']}\n"
                    "Fix the bug and return a clean working CadQuery program in one ```python block."
                )
                repair_tasks.append({"images": [grid_bytes[i]], "prompt": rp,
                                     "effort": EFF["real_g"], "n": 1, "temp": 0.2, "max_tokens": 8192})

    print(f"[real] running Turn 1 guarded repair on {len(repair_tasks)}/{len(uids)} parts", flush=True)
    rep_outs = call_vllm_subprocess(model, repair_tasks) if repair_tasks else []

    full_codes = list(bo4_codes)
    if repair_tasks:
        with ProcessPool(max_workers=usable_cpus(), max_tasks=40, context=mp.get_context("spawn")) as pool:
            rfuts = [pool.schedule(_eval_real_cand_worker, args=(([ro[0]["code"]], stems[i]),), timeout=180)
                     for i, ro in zip(repair_idx, rep_outs)]
            kept = 0
            for i, fu in zip(repair_idx, rfuts):
                try:
                    rr = fu.result()
                    if rr["best_mae"] + 0.25 < bo4_picks[i]["best_mae"]:
                        full_codes[i] = rr["best_code"]
                        kept += 1
                except Exception:  # noqa: BLE001
                    pass
            print(f"[real] guarded repair improved & kept {kept}/{len(repair_idx)} parts", flush=True)

    # Score all 4 stages with exact rich_iou.py protocol
    preds_dict = {
        "caveling:greedy": greedy_codes,
        "caveling:greedy+orient": greedy_orient_codes,
        "caveling:bo4+orient": bo4_codes,
        "caveling:full": full_codes,
    }
    preds_pkl = {
        "uids": uids, "dup": [False] * len(uids), "family": families, "gt_code": gt_codes,
        "stems": stems, "kind": "cadquery", "preds": preds_dict,
        "raw_greedy": [outs_g[i][0] for i in range(len(uids))],
    }
    os.makedirs(out_dir, exist_ok=True)
    pickle.dump(preds_pkl, open(os.path.join(out_dir, "real_preds.pkl"), "wb"))

    summary = {"n": len(uids), "mean_greedy_tokens": round(mean_tok_g, 1), "methods": {}}
    rows_by_m = {}
    with ProcessPool(max_workers=usable_cpus(), max_tasks=40, context=mp.get_context("spawn")) as pool:
        for m, clist in preds_dict.items():
            futs = [pool.schedule(rich_score, args=((g, c),), timeout=120) for g, c in zip(gt_codes, clist)]
            rows = []
            for fu in futs:
                try:
                    rows.append(fu.result())
                except Exception:  # noqa: BLE001
                    rows.append({"valid": False, "gt": 0.0, "own": 0.0, "detail": 0.0, "failed": True})
            rows_by_m[m] = rows
            valid_r = [r for r in rows if r is not None]
            fam_arr = np.array(families)
            summary["methods"][m] = {
                "IoU_own": round(100 * float(np.mean([r["own"] for r in valid_r])), 2),
                "IoU_gt": round(100 * float(np.mean([r["gt"] for r in valid_r])), 2),
                "detail": round(100 * float(np.mean([r.get("detail", 0.0) for r in valid_r])), 2),
                "IR": round(100 * float(np.mean([not r["valid"] for r in valid_r])), 2),
                "by_family_own": {
                    f: round(100 * float(np.mean([r["own"] for r, fm in zip(rows, fam_arr) if fm == f and r is not None])), 2)
                    for f in fams
                },
            }
            print(f"[real] {m:24s}: own={summary['methods'][m]['IoU_own']:.2f}% "
                  f"detail={summary['methods'][m]['detail']:.2f}% IR={summary['methods'][m]['IR']:.1f}%", flush=True)

    pickle.dump({"uids": uids, "family": families, "rows": rows_by_m}, open(os.path.join(out_dir, "real_rows.pkl"), "wb"))
    json.dump(summary, open(os.path.join(out_dir, "real_report.json"), "w"), indent=2)
    return summary


def run_draw_suite(model: str, draw_dir: str, n_draw: int, cgb_dir: str | None, out_dir: str, side: int = 2560) -> dict:
    import pandas as pd
    from pebble import ProcessPool
    from mm.vlm_cad import load_drawing

    D = pd.read_parquet(os.path.join(draw_dir, "drawings.parquet"))

    def src_bucket(u: str) -> str:
        if "bent_sheet" in u or u.startswith("sheet"):
            return "sheet"
        if u.startswith("real"):
            return "real"
        if u.startswith(("g0", "gt", "g20")):
            return "gen"
        return "recode"

    D = D.assign(bucket=[src_bucket(u) for u in D.uid])
    rng = np.random.RandomState(0)
    buckets = sorted(D.bucket.unique(), key=lambda b: int((D.bucket == b).sum()))
    chosen = []
    rem = n_draw
    for bi, b in enumerate(buckets):
        sub = D[D.bucket == b].sort_values("uid")
        quota = max(1, rem // (len(buckets) - bi))
        take = rng.choice(len(sub), size=min(quota, len(sub)), replace=False)
        chosen.append(sub.iloc[sorted(take)])
        rem -= len(take)
    sub_D = pd.concat(chosen, ignore_index=True)

    items = [(u, os.path.join(draw_dir, f), c, b) for u, f, c, b in zip(sub_D.uid, sub_D.png, sub_D.code, sub_D.bucket)]
    if cgb_dir and os.path.isdir(cgb_dir):
        # Support either flat *.png directory or CADGenBench task folders (<id>/<id>.png)
        flat_pngs = sorted(f for f in os.listdir(cgb_dir) if f.endswith(".png"))
        if flat_pngs:
            for f in flat_pngs:
                items.append(("x_" + os.path.splitext(f)[0], os.path.join(cgb_dir, f), None, "cgb49"))
        else:
            for sub in sorted(os.listdir(cgb_dir)):
                sp = os.path.join(cgb_dir, sub)
                if os.path.isdir(sp):
                    pngs = sorted(f for f in os.listdir(sp) if f.endswith(".png"))
                    if pngs:
                        items.append((f"x_{sub}", os.path.join(sp, pngs[0]), None, "cgb49"))

    img_bytes = [_img_bytes(load_drawing(p, side=side, crop=True)) for _, p, _, _ in items]
    print(f"[draw] running Turn 0 + 3 samples on {len(items)} sheets ({len(sub_D)} draw5_val + {len(items) - len(sub_D)} CGB49)",
          flush=True)
    tasks_g = [{"images": [ib], "prompt": DRAW_PROMPT, "effort": EFF["draw_g"], "n": 1, "temp": 0.1, "max_tokens": 8192}
               for ib in img_bytes]
    tasks_s = [{"images": [ib], "prompt": DRAW_PROMPT, "effort": EFF["draw_s"], "n": 3, "temp": 0.9, "max_tokens": 8192}
               for ib in img_bytes]
    outs_all = call_vllm_subprocess(model, tasks_g + tasks_s)
    outs_g, outs_s = outs_all[:len(items)], outs_all[len(items):]

    all_cands = [[outs_g[i][0]["code"]] + [x["code"] for x in outs_s[i]] for i in range(len(items))]
    mean_tok_g = float(np.mean([outs_g[i][0]["n_tokens"] for i in range(len(items))]))

    with ProcessPool(max_workers=usable_cpus(), max_tasks=40, context=mp.get_context("spawn")) as pool:
        futs = [pool.schedule(_orient_and_pick_draw_worker, args=((items[i][2], all_cands[i], items[i][1]),), timeout=180)
                for i in range(len(items))]
        picks = []
        for i, fu in enumerate(futs):
            try:
                picks.append(fu.result())
            except Exception as e:  # noqa: BLE001
                picks.append({
                    "oriented_codes": all_cands[i], "picked": None, "pick_idx": 0,
                    "pick_code": all_cands[i][0], "pick_valid": False, "pick_qual": -1.0,
                    "audit": f"Evaluation worker timeout/error: {e}",
                })

    # Turn 1 Guarded Repair for invalid builds or low spec/HLR quality (< 0.68)
    rep_idx, rep_tasks = [], []
    for i, pk in enumerate(picks):
        if (not pk["pick_valid"]) or pk["pick_qual"] < 0.68:
            rep_idx.append(i)
            rp = (
                f"{DRAW_PROMPT}\n\nYour previous CadQuery attempt:\n```python\n{pk['pick_code'] or ''}\n```\n"
                f"Automated B-rep / orthographic check feedback:\n{pk['audit']}\n"
                "Re-verify every dimension, view alignment, and feature on the drawing and output a corrected "
                "```python CadQuery program starting with `# read: ...`."
            )
            rep_tasks.append({"images": [img_bytes[i]], "prompt": rp,
                              "effort": EFF["draw_g"], "n": 1, "temp": 0.2, "max_tokens": 8192})

    print(f"[draw] running Turn 1 guarded repair on {len(rep_tasks)}/{len(items)} sheets", flush=True)
    rep_outs = call_vllm_subprocess(model, rep_tasks) if rep_tasks else []
    rep_map = {i: ro[0]["code"] for i, ro in zip(rep_idx, rep_outs)}

    with ProcessPool(max_workers=usable_cpus(), max_tasks=40, context=mp.get_context("spawn")) as pool:
        rfuts = [pool.schedule(
            _score_single_draw_repair,
            args=((items[i][2], picks[i]["pick_code"], picks[i]["pick_valid"], picks[i]["pick_qual"],
                   rep_map.get(i), items[i][1]),),
            timeout=180,
        ) for i in range(len(items))]
        finals = []
        for i, fu in enumerate(rfuts):
            try:
                finals.append(fu.result())
            except Exception:  # noqa: BLE001
                finals.append({"final_code": picks[i]["pick_code"], "final_valid": picks[i]["pick_valid"],
                               "used_repair": False, "gt_iou": 0.0 if items[i][2] else None})

    # Summarize draw5_val (where GT exists) + CGB49 validity
    val_rows = []
    cgb_rows = {}
    for i, (u, p, g, b) in enumerate(items):
        pk = picks[i]["picked"]
        fn = finals[i]
        if g is not None:
            g_iou0 = pk["gt_iou"][0] if (pk and "gt_iou" in pk) else 0.0
            g_ioup = pk["gt_iou"][pk["pick"]] if (pk and "gt_iou" in pk) else 0.0
            g_iouf = fn["gt_iou"] if fn["gt_iou"] is not None else g_ioup
            v0 = bool(pk["valid"][0]) if pk else False
            vp = bool(pk["valid"][pk["pick"]]) if pk else False
            val_rows.append({
                "uid": u, "bucket": b,
                "greedy_iou": g_iou0, "bo4_iou": g_ioup, "full_iou": g_iouf,
                "greedy_valid": v0, "bo4_valid": vp, "full_valid": bool(fn["final_valid"]),
                "used_repair": bool(fn["used_repair"]),
                "greedy_code": picks[i]["oriented_codes"][0],
                "bo4_code": picks[i]["pick_code"],
                "full_code": fn["final_code"],
            })
        else:
            v0 = bool(pk["valid"][0]) if pk else False
            cgb_rows[u] = {
                "greedy_valid": v0,
                "bo4_valid": bool(picks[i]["pick_valid"]),
                "full_valid": bool(fn["final_valid"]),
                "used_repair": bool(fn["used_repair"]),
                "greedy_code": picks[i]["oriented_codes"][0],
                "bo4_code": picks[i]["pick_code"],
                "full_code": fn["final_code"],
            }

    by_b = {}
    for b in buckets:
        br = [r for r in val_rows if r["bucket"] == b]
        if br:
            by_b[b] = {
                "n": len(br),
                "greedy": round(100 * float(np.mean([r["greedy_iou"] for r in br])), 2),
                "bo4": round(100 * float(np.mean([r["bo4_iou"] for r in br])), 2),
                "full": round(100 * float(np.mean([r["full_iou"] for r in br])), 2),
            }

    summary = {
        "n_val": len(val_rows),
        "mean_greedy_tokens": round(mean_tok_g, 1),
        "draw5_val": {
            "greedy_iou": round(100 * float(np.mean([r["greedy_iou"] for r in val_rows])), 2) if val_rows else 0.0,
            "bo4_iou": round(100 * float(np.mean([r["bo4_iou"] for r in val_rows])), 2) if val_rows else 0.0,
            "full_iou": round(100 * float(np.mean([r["full_iou"] for r in val_rows])), 2) if val_rows else 0.0,
            "greedy_valid": round(100 * float(np.mean([r["greedy_valid"] for r in val_rows])), 2) if val_rows else 0.0,
            "bo4_valid": round(100 * float(np.mean([r["bo4_valid"] for r in val_rows])), 2) if val_rows else 0.0,
            "full_valid": round(100 * float(np.mean([r["full_valid"] for r in val_rows])), 2) if val_rows else 0.0,
            "repairs_kept": sum(r["used_repair"] for r in val_rows),
            "by_bucket": by_b,
        },
        "cgb49": {
            "n": len(cgb_rows),
            "greedy_cq_valid": sum(v["greedy_valid"] for v in cgb_rows.values()),
            "bo4_cq_valid": sum(v["bo4_valid"] for v in cgb_rows.values()),
            "full_cq_valid": sum(v["full_valid"] for v in cgb_rows.values()),
            "repairs_kept": sum(v["used_repair"] for v in cgb_rows.values()),
        },
    }
    print(f"[draw] summary: {json.dumps(summary)}", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    pickle.dump({"val_rows": val_rows, "cgb_rows": cgb_rows, "raw_greedy": [outs_g[i][0] for i in range(len(items))]},
                open(os.path.join(out_dir, "draw_results.pkl"), "wb"))
    json.dump(summary, open(os.path.join(out_dir, "draw_report.json"), "w"), indent=2)
    return summary


def _ft_probe_worker(model_id: str, out_json: str) -> None:
    """Isolated GPU subprocess: verify real multimodal (image -> CadQuery) LoRA fine-tuning on `caveling-2-mini`."""
    try:
        t_install = time.time()
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes", "peft", "trl"],
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--no-cache-dir", "--no-deps",
             "https://github.com/unslothai/unsloth/archive/refs/heads/main.zip",
             "https://github.com/unslothai/unsloth-zoo/archive/refs/heads/main.zip",
             "transformers>=5.24.0"],
            check=True,
        )
        install_s = round(time.time() - t_install, 1)

        import torch
        from transformers import AutoProcessor
        from unsloth import FastModel
        from mm.cadquery_io import run_cadquery
        from mm.vlm_cad import compose_views
        from scripts.render_views import DIRS, render, tessellate_cq

        # Synthesize 8 zero-leakage procedural CadQuery parts + renders on the fly
        synth = []
        for k in range(8):
            w, d, h, hd = 60 + 10 * k, 40 + 6 * k, 20 + 4 * k, 8 + (k % 4) * 2
            code = (f"import cadquery as cq\n"
                    f"r = cq.Workplane('XY').box({w}, {d}, {h}).faces('>Z').workplane().hole({hd})")
            sh = run_cadquery(code)
            tr, fi = tessellate_cq(sh)
            grid = compose_views([render(tr, fi, DIRS[v], size=448) for v in range(4)], grid_side=896)
            synth.append((grid, f"```python\n{code}\n```"))

        t0 = time.time()
        proc = AutoProcessor.from_pretrained(model_id)
        model, _ = FastModel.from_pretrained(
            model_name=model_id,
            max_seq_length=2048,
            load_in_4bit=True,
            full_finetuning=False,
        )
        model = FastModel.get_peft_model(
            model,
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=16,
            lora_alpha=16,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )
        load_s = round(time.time() - t0, 1)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in model.parameters())

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        model.train()
        torch.cuda.reset_peak_memory_stats()

        losses = []
        step_times = []
        msg_model_id = proc.tokenizer.convert_tokens_to_ids("<|message_model|>")
        for step in range(12):
            ts = time.time()
            opt.zero_grad(set_to_none=True)
            acc_loss = 0.0
            for mb in range(4):
                im, target = synth[(step * 4 + mb) % len(synth)]
                convo = [
                    {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": REAL_PROMPT}]},
                    {"role": "assistant", "reasoning_content": "Box with centred through-hole.", "content": target},
                ]
                enc = proc.apply_chat_template(
                    convo, tokenize=True, add_generation_prompt=False, return_dict=True,
                    return_tensors="pt", reasoning_effort=0.2,
                )
                ids = enc["input_ids"]
                labels = ids.clone()
                pos = (ids[0] == msg_model_id).nonzero(as_tuple=True)[0]
                if len(pos) > 0:
                    labels[:, :int(pos[0])] = -100
                enc = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in enc.items()}
                out = model(**enc, labels=labels.to("cuda"))
                loss = out.loss / 4.0
                loss.backward()
                acc_loss += float(out.loss.detach().cpu()) / 4.0
            opt.step()
            torch.cuda.synchronize()
            dt = time.time() - ts
            losses.append(round(acc_loss, 4))
            step_times.append(round(dt, 3))
            print(f"[ft-probe] step {step + 1}/12: loss={acc_loss:.4f} time={dt:.2f}s", flush=True)

        peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        rep = {
            "ok": True,
            "model": model_id,
            "install_s": install_s,
            "load_s": load_s,
            "trainable_params": trainable,
            "total_params": total_p,
            "peak_vram_gb": peak_gb,
            "median_step_s_bs4": round(float(np.median(step_times[2:])), 3),
            "losses": losses,
        }
        json.dump(rep, open(out_json, "w"), indent=2)
        print(f"[ft-probe] {json.dumps(rep)}", flush=True)
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        print(f"[ft-probe] FAILED:\n{tb}", flush=True)
        json.dump({"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": tb[-2000:]},
                  open(out_json, "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--_vllm_worker", nargs=2, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_ft_worker", nargs=2, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--real_dir", default="data/rich/real")
    ap.add_argument("--n_real", type=int, default=100)
    ap.add_argument("--draw_dir", default="data/draw5_val")
    ap.add_argument("--n_draw", type=int, default=100)
    ap.add_argument("--cgb_dir", default="data/cgb_gen49")
    ap.add_argument("--probe_ft", action="store_true")
    ap.add_argument("--effort", type=float, default=None, help="greedy + repair reasoning effort (all suites)")
    ap.add_argument("--sample_effort", type=float, default=None, help="Bo4 sampling reasoning effort (all suites)")
    ap.add_argument("--out_dir", required=False, default="results/caveling_test")
    a = ap.parse_args()

    if a._vllm_worker:
        _vllm_worker(a._vllm_worker[0], a._vllm_worker[1])
        return
    if a._ft_worker:
        _ft_probe_worker(a._ft_worker[0], a._ft_worker[1])
        return

    if a.effort is not None:
        EFF["real_g"] = EFF["draw_g"] = a.effort
    if a.sample_effort is not None:
        EFF["real_s"] = EFF["draw_s"] = a.sample_effort
    os.makedirs(a.out_dir, exist_ok=True)
    report = {"model": a.model, "effort": dict(EFF), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    if a.n_real > 0 and os.path.isdir(a.real_dir):
        report["real"] = run_real_suite(a.model, a.real_dir, a.n_real, a.out_dir)
        json.dump(report, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=2)

    if a.n_draw > 0 and os.path.isdir(a.draw_dir):
        report["draw"] = run_draw_suite(a.model, a.draw_dir, a.n_draw, a.cgb_dir, a.out_dir)
        json.dump(report, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=2)

    if a.probe_ft:
        ft_json = os.path.join(a.out_dir, "ft_probe.json")
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--_ft_worker", a.model, ft_json], check=False)
        if rc.returncode == 0 and os.path.exists(ft_json):
            report["ft_probe"] = json.load(open(ft_json))
        else:
            report["ft_probe"] = {"ok": False, "returncode": rc.returncode}
        json.dump(report, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=2)

    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(report, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=2)
    print(f"[caveling_eval] DONE -> {a.out_dir}/summary.json", flush=True)


if __name__ == "__main__":
    main()
