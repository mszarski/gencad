"""Multimodal SFT of `caveman-so/caveling-2-mini` (`Inkling2LoopForConditionalGeneration`) for 3D-render & 2D-drawing
-> executable CadQuery reconstruction, with lossless in-place saving back to the native 19.5 GB NVFP4/MXFP8 format.

Following Caveman's exact recipe on Inkling-2-Mini:
  1. Dequantize frozen NVFP4 (layers 0..19) & MXFP8 (layers 20..23) MoE experts on load via transformers>=5.24.0 while
     keeping the vision encoder, merger, embeddings, and routed experts 100% frozen (preserving OCR & wild-sheet scale
     reasoning).
  2. Train ONLY the 168 unquantized LLM `self_attn` linear projections (7 per layer x 24 layers = 645.4M params) using
     FP32 master weights + BF16 autocast + activation checkpointing + target-masked `lm_head` cross-entropy.
  3. Supervise concise (~80-200 token) grounded `<|content_thinking|>` traces (chain arithmetic, sheet-metal folding,
     orthographic view & feature plans) followed by `<|content_text|>` ```python CadQuery blocks and EOS (`200006`).
  4. Patch ONLY the 168 updated BF16 attention tensors back into `model-00001-of-00001.safetensors` alongside the
     original `config.json` + `hf_quant_config.json`, so vLLM serves the fine-tuned checkpoint natively in 18.2 GiB
     VRAM at ~1,100+ tok/s.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.data import DataLoader, IterableDataset

from mm.vlm_cad import compose_views, dims_readout, load_drawing
from scripts.caveling_eval import DRAW_PROMPT, INKLING_EOS_ID, MODEL_DEFAULT, REAL_PROMPT

MSG_MODEL_ID = 200001      # <|message_model|>
CONTENT_THINK_ID = 200008  # <|content_thinking|>
CONTENT_TEXT_ID = 200004   # <|content_text|>

# Exact 1-to-1 bijection between PyTorch `Inkling2LoopForConditionalGeneration` param suffixes
# and `model-00001-of-00001.safetensors` keys for each layer L in 0..23 (24 * 7 = 168 tensors).
ATTN_PAIRINGS: tuple[tuple[str, str], ...] = (
    ("self_attn.q_proj.linear.weight", "attn.wq_du.weight"),
    ("self_attn.k_proj.linear.weight", "attn.wk_dv.weight"),
    ("self_attn.v_proj.linear.weight", "attn.wv_dv.weight"),
    ("self_attn.relative_position_bias.linear.weight", "attn.wr_du.weight"),
    ("self_attn.o_proj.gate_proj.weight", "attn.gate_attn.weight"),
    ("self_attn.o_proj.linear.weight", "attn.wo_ud.weight"),
    ("self_attn.sink_proj.weight", "attn.attn_sink_proj.weight"),
)

AUX_PATTERNS = [
    "*.json",
    "*.jinja",
    "tiktoken/*",
    "model-00001-of-00001.safetensors",
    "mtp.safetensors",
]

EFFORT_LEVELS = (0.2, 0.5, 0.6, 0.65, 0.7, 0.75)
# Option 4+: train at concise efforts so inference at ~0.45 never runs into the 8k-token overthinking cliff.
OPT4P_EFFORT_LEVELS = (0.25, 0.35, 0.45, 0.55)


def _summarize_cq_ops(code: str) -> str:
    """Extract concise, truthful CadQuery structural operations from a target script without leaking hidden state."""
    wps = sorted(set(re.findall(r"Workplane\(\s*['\"](XY|XZ|YZ)['\"]", code)))
    feats = []
    if ".revolve(" in code:
        feats.append("revolve")
    if ".sketch(" in code:
        sk_parts = [k for k in ("segment", "arc", "circle", "rect", "polygon") if f".{k}(" in code]
        feats.append("2D sketch (" + "/".join(sk_parts[:3]) + ")" if sk_parts else "2D sketch")
    elif ".polyline(" in code:
        feats.append("polyline profile")
    for prim in ("box", "cylinder", "sphere", "makeCone", "wedge"):
        if f".{prim}(" in code:
            feats.append(prim)
    n_ext = code.count(".extrude(")
    if n_ext:
        feats.append(f"{n_ext}x extrude" if n_ext > 1 else "extrude")
    for op, label in (
        (".shell(", "thin-wall shell"),
        (".cboreHole(", "counterbore holes"),
        (".cskHole(", "countersunk holes"),
        (".hole(", "drilled holes"),
        (".union(", "boolean union"),
        (".cut(", "boolean cut"),
        (".intersect(", "boolean intersect"),
        (".fillet(", "edge fillets"),
        (".chamfer(", "edge chamfers"),
    ):
        if op in code:
            feats.append(label)
    if "near(" in code:
        feats.append("near() edge selection")
    wp_txt = f"Workplane({'/'.join(wps)})" if wps else "CadQuery Workplane"
    feat_txt = ", ".join(feats[:7]) if feats else "solid primitives"
    return f"{wp_txt} with {feat_txt}"


def synthesize_render_thinking(code: str) -> str:
    """Concise (~50-100 token) grounded thinking trace for 4-view orthographic render reconstruction."""
    ops = _summarize_cq_ops(code)
    has_rot = ".rotate(" in code
    orient_note = "orient to match (+iso, -iso, front -Y, top +Z) views" if has_rot else "align axes with (+iso, -iso, front -Y, top +Z) views"
    return (
        f"Inspect the 4 orthographic renders: build centred 3D solid via {ops}; "
        f"{orient_note} and assign single valid solid to `r`."
    )


def synthesize_drawing_thinking(dims_raw: Any, decimals: int, readout: str, code: str) -> str:
    """Concise (~90-180 token) grounded geometric & arithmetic thinking trace for 2D engineering drawings."""
    dims = json.loads(dims_raw) if isinstance(dims_raw, str) else (dims_raw or [])
    fmt = lambda v: f"{float(v):.{decimals}f}"
    notes = []

    # 1. Explicit collinear chain summation before overall size
    for d in dims:
        if d.get("kind") == "chain_overall" and d.get("segments"):
            ax = d.get("axis", "?").upper()
            segs = " + ".join(fmt(s) for s in d["segments"])
            notes.append(f"Chain {ax}: {segs} = {fmt(d['value'])} mm.")

    # 2. Overall bounding spans
    ov = {d["axis"]: fmt(d["value"]) for d in dims if d.get("kind") in ("overall", "chain_overall") and "axis" in d}
    if ov:
        if all(a in ov for a in "xyz"):
            notes.append(f"Overall span: X={ov['x']}, Y={ov['y']}, Z={ov['z']} mm.")
        else:
            notes.append("Spans: " + ", ".join(f"{a.upper()}={ov[a]} mm" for a in "xyz" if a in ov) + ".")

    # 3. Sheet-metal unfolded flat pattern -> 3D folded flanges
    for d in dims:
        if d.get("kind") == "sheet_metal":
            bends = ", ".join(f"{b:g}°" for b in (d.get("bends") or []))
            br = f", R{d['bend_radius']:g}" if d.get("bend_radius") is not None else ""
            notes.append(f"Unfolded sheet-metal flat pattern (t={d['thickness']:g} mm, bends [{bends}]{br}): fold into 3D part.")

    # 4. Holes, radii, step levels
    dias = [(f"{d['count']}x " if d.get("count", 1) > 1 else "") + f"Ø{fmt(d['value'])}"
            for d in dims if d.get("kind") == "diameter"]
    if dias:
        notes.append("Diameters: " + ", ".join(dias[:6]) + ".")
    rads = [f"R{fmt(d['value'])}" for d in dims if d.get("kind") == "radius"]
    rads += [f"all R{d['value']:g}" for d in dims if d.get("kind") == "note_radius"]
    if rads:
        notes.append("Radii: " + ", ".join(rads[:5]) + ".")
    lvls = [f"{d['axis']}={fmt(d['value'])}" for d in dims if d.get("kind") == "level"]
    if lvls:
        notes.append("Levels: " + ", ".join(lvls[:5]) + ".")

    ops = _summarize_cq_ops(code)
    notes.append(f"Write the `# read:` summary line in mm, then build via {ops}, centred near origin, assigned to `r`.")
    return " ".join(notes)


def format_code_block(code: str, readout: str | None = None) -> str:
    clean = code.strip()
    if readout:
        # Avoid duplicate `# read:` if already present
        lines = [ln for ln in clean.splitlines() if not ln.strip().lower().startswith("# read:")]
        clean = readout.strip() + "\n" + "\n".join(lines).lstrip("\r\n")
    return f"```python\n{clean}\n```"


def load_render_grid(stem: str) -> Image.Image:
    ims = [Image.open(f"{stem}_{k}.png").convert("RGB") for k in range(4)]
    return compose_views(ims, grid_side=896)


def collect_datasets(a, is_rank0: bool = True):
    """Load and validate all 3D-render and 2D-drawing pools, holding out deterministic validation splits."""
    excluded_designs = set()
    if a.exclude_designs and os.path.exists(a.exclude_designs):
        with open(a.exclude_designs) as f:
            excluded_designs = {ln.strip() for ln in f if ln.strip()}

    def _is_test_design(uid_or_stem: str) -> bool:
        base = os.path.basename(str(uid_or_stem))
        design_id = base.split("_", 1)[0]
        return design_id in excluded_designs

    # 1. Real Fusion 360 3D 4-view renders (claude_teacher + self_real)
    real_teacher, real_self = [], []
    if a.real_teacher and os.path.exists(a.real_teacher):
        tp = pd.read_parquet(a.real_teacher)
        if "own" in tp:
            tp = tp[tp.own >= a.real_min_iou]
        tp = tp[tp.code.str.len() <= a.max_code_chars]
        for st, c, u in zip(tp.stem, tp.code, tp.uid if "uid" in tp else tp.stem):
            if _is_test_design(u) or _is_test_design(st):
                raise RuntimeError(f"Test design leak detected in real_teacher: {u}")
            if os.path.exists(f"{st}_0.png"):
                real_teacher.append({"kind": "render", "src": "real_teacher", "stem": st, "code": c})

    if a.real_self and os.path.exists(a.real_self):
        sp = pd.read_parquet(a.real_self)
        if "own" in sp:
            sp = sp[sp.own >= max(a.real_min_iou, 0.84)]
        sp = sp[sp.code.str.len() <= a.max_code_chars]
        for st, c, u in zip(sp.stem, sp.code, sp.uid if "uid" in sp else sp.stem):
            if _is_test_design(u) or _is_test_design(st):
                raise RuntimeError(f"Test design leak detected in real_self: {u}")
            if os.path.exists(f"{st}_0.png"):
                real_self.append({"kind": "render", "src": "real_self", "stem": st, "code": c})

    # 2. Rich 21-family procedural 3D renders
    rich_items = []
    if a.rich and os.path.isdir(a.rich):
        for sh in sorted(os.listdir(a.rich)):
            pq = os.path.join(a.rich, sh, "parts.parquet")
            if os.path.exists(pq):
                df = pd.read_parquet(pq)
                df = df[df.code.str.len() <= a.max_code_chars]
                for u, c in zip(df.uid, df.code):
                    st = os.path.join(a.rich, sh, "renders", u)
                    if os.path.exists(f"{st}_0.png"):
                        rich_items.append({"kind": "render", "src": "rich", "stem": st, "code": c})

    # 3. CAD-Recode 3D renders
    recode_items = []
    if a.recode and os.path.exists(a.recode) and a.recode_renders and os.path.isdir(a.recode_renders):
        rc = pd.read_parquet(a.recode)
        status = {}
        for fn in os.listdir(a.recode_renders):
            if fn.startswith("status_") and fn.endswith(".json"):
                with open(os.path.join(a.recode_renders, fn)) as f:
                    status.update(json.load(f))
        rc = rc[(rc.split == "train") & rc.path.map(lambda p: status.get(p) in ("ok", "skip"))
                & (rc.code.str.len() <= a.max_code_chars)]
        for p, c in zip(rc.path, rc.code):
            st = os.path.join(a.recode_renders, p[:-3])
            if os.path.exists(f"{st}_0.png"):
                recode_items.append({"kind": "render", "src": "recode", "stem": st, "code": c})

    # 4. 2D Engineering Drawings (Style-v5 + Style-v3)
    draw_by_grp: dict[str, list[dict]] = {"sheet": [], "gen": [], "real": [], "recode": []}
    for d in a.drawings:
        pq = os.path.join(d, "drawings.parquet")
        if not os.path.exists(pq):
            continue
        dp = pd.read_parquet(pq)
        dp = dp[dp.code.str.len() <= a.max_code_chars]
        if a.clean_draw:
            # parametric Workplane programs only: no CAD-Recode `.sketch()` coordinate soup, no giant scripts
            dp = dp[(~dp.code.str.contains(".sketch(", regex=False)) & (dp.code.str.len() <= a.max_draw_chars)]
        bn = os.path.basename(os.path.normpath(d)).lower()
        grp = "sheet" if "sheet" in bn else ("real" if "real" in bn else ("gen" if "gen" in bn else "recode"))
        decs = dp.decimals if "decimals" in dp else [1] * len(dp)
        for u, c, fn, dm, dec in zip(dp.uid, dp.code, dp.png, dp.dims, decs):
            png_p = os.path.join(d, fn)
            if not os.path.exists(png_p):
                continue
            dec_i = int(dec)
            ro = dims_readout(dm, dec_i)
            draw_by_grp[grp].append({
                "kind": "drawing",
                "src": f"draw_{grp}",
                "uid": str(u),
                "png": png_p,
                "dims": dm,
                "decimals": dec_i,
                "readout": ro,
                "code": c,
            })

    # Hold out deterministic tail items for validation NLL tracking (zero overlap with training!)
    val_renders, val_drawings = [], []
    n_vr = a.val_n // 2
    n_vd = a.val_n - n_vr

    render_pools_raw = [("real_teacher", real_teacher), ("real_self", real_self),
                        ("rich", rich_items), ("recode", recode_items)]
    active_r = [(k, v) for k, v in render_pools_raw if len(v) > 20]
    for idx_p, (k, pool) in enumerate(active_r):
        take = max(1, n_vr // len(active_r)) if idx_p < len(active_r) - 1 else max(1, n_vr - len(val_renders))
        take = min(take, max(1, len(pool) // 20))
        val_renders.extend(pool[-take:])
        del pool[-take:]

    active_d = [(k, v) for k, v in draw_by_grp.items() if len(v) > 20]
    for idx_p, (k, pool) in enumerate(active_d):
        take = max(1, n_vd // len(active_d)) if idx_p < len(active_d) - 1 else max(1, n_vd - len(val_drawings))
        take = min(take, max(1, len(pool) // 20))
        val_drawings.extend(pool[-take:])
        del pool[-take:]

    if is_rank0:
        print(
            f"[data] renders: real_teacher={len(real_teacher)} real_self={len(real_self)} "
            f"rich={len(rich_items)} recode={len(recode_items)} | "
            f"drawings: { {k: len(v) for k, v in draw_by_grp.items()} } | "
            f"held-out val: {len(val_renders)} renders + {len(val_drawings)} drawings",
            flush=True,
        )

    render_buckets: list[tuple[float, list[dict]]] = []
    if real_teacher or real_self:
        if real_teacher and real_self:
            render_buckets.append((a.real_p * 0.58, real_teacher))
            render_buckets.append((a.real_p * 0.42, real_self))
        else:
            render_buckets.append((a.real_p, real_teacher or real_self))
    if rich_items:
        render_buckets.append((a.rich_p, rich_items))
    if recode_items:
        render_buckets.append((a.recode_p, recode_items))

    draw_weights = {"sheet": 0.14, "gen": 0.26, "real": 0.28, "recode": 0.32}
    if a.draw_weights:
        draw_weights.update({k: float(v) for k, v in (kv.split("=") for kv in a.draw_weights.split(","))})
    draw_buckets: list[tuple[float, list[dict]]] = [
        (draw_weights[k], pool) for k, pool in draw_by_grp.items() if pool and draw_weights[k] > 0
    ]

    if not render_buckets and not draw_buckets:
        raise RuntimeError("No training data found in any render or drawing bucket!")

    return render_buckets, draw_buckets, val_renders + val_drawings


def encode_item(proc, item: dict, drawing_side: int, crop_p: float, effort: float, deterministic: bool, max_seq_tokens: int):
    """Convert one dataset dict into tokenized Inkling2 tensors + exact label boundaries."""
    if item["kind"] == "drawing":
        do_crop = True if deterministic else (random.random() < crop_p)
        im = load_drawing(item["png"], side=drawing_side, crop=do_crop)
        prompt = DRAW_PROMPT
        think = synthesize_drawing_thinking(item["dims"], item["decimals"], item["readout"], item["code"])
        ans = format_code_block(item["code"], readout=item["readout"])
    else:
        im = load_render_grid(item["stem"])
        prompt = REAL_PROMPT
        think = synthesize_render_thinking(item["code"])
        ans = format_code_block(item["code"], readout=None)

    convo = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
        {"role": "assistant", "thinking": think, "content": ans},
    ]
    full_text = proc.apply_chat_template(
        convo, tokenize=False, add_generation_prompt=False, reasoning_effort=effort
    )
    enc = proc(text=[full_text], images=[im], return_tensors="pt")
    ids = enc["input_ids"][0]
    if ids.shape[0] > max_seq_tokens:
        # Keep sequence within memory cap (practically never hit at 896/2048px + <=3200 char code)
        enc["input_ids"] = enc["input_ids"][:, :max_seq_tokens]
        enc["attention_mask"] = enc["attention_mask"][:, :max_seq_tokens]
        ids = enc["input_ids"][0]

    labels = enc["input_ids"].clone()
    msg_pos = (ids == MSG_MODEL_ID).nonzero(as_tuple=True)[0]
    if len(msg_pos) == 0:
        raise RuntimeError("Token `<|message_model|>` (200001) not found in encoded sequence.")
    first_model_pos = int(msg_pos[0])
    labels[:, :first_model_pos] = -100

    # Locate assistant `<|content_text|>` (second `<|message_model|>` block) to track think vs code NLL separately
    txt_pos_all = (ids[first_model_pos:] == CONTENT_TEXT_ID).nonzero(as_tuple=True)[0]
    code_start_pos = (first_model_pos + int(txt_pos_all[0])) if len(txt_pos_all) > 0 else first_model_pos

    enc["labels"] = labels
    enc["code_start_pos"] = code_start_pos
    enc["kind"] = item["kind"]
    enc["src"] = item["src"]
    return enc


class SyncedModalityStream(IterableDataset):
    """Yields deterministically scheduled microbatches so all DDP ranks process the SAME modality (`render` vs
    `drawing`) on every micro-step `(step, m)`, eliminating multi-GPU straggler idle time."""

    def __init__(self, proc, render_buckets, draw_buckets, total_microsteps: int,
                 drawing_p: float, drawing_side: int, crop_p: float, max_seq_tokens: int,
                 rank: int, seed: int = 0, efforts: tuple = EFFORT_LEVELS):
        super().__init__()
        self.efforts = tuple(efforts)
        self.proc = proc
        self.render_buckets = render_buckets
        self.draw_buckets = draw_buckets
        self.total_microsteps = total_microsteps
        self.drawing_p = drawing_p if (render_buckets and draw_buckets) else (1.0 if draw_buckets else 0.0)
        self.drawing_side = drawing_side
        self.crop_p = crop_p
        self.max_seq_tokens = max_seq_tokens
        self.rank = rank
        self.seed = seed

        self.r_probs = self._norm([w for w, _ in render_buckets]) if render_buckets else []
        self.d_probs = self._norm([w for w, _ in draw_buckets]) if draw_buckets else []

    @staticmethod
    def _norm(ws: list[float]) -> np.ndarray:
        arr = np.asarray(ws, dtype=np.float64)
        return arr / arr.sum()

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        w_id = wi.id if wi is not None else 0
        n_w = wi.num_workers if wi is not None else 1

        for ms in range(w_id, self.total_microsteps, n_w):
            # Shared RNG across all ranks picks modality so image token counts match across GPUs!
            shared_rng = np.random.RandomState((self.seed * 1_000_003 + ms) & 0x7FFFFFFF)
            use_draw = shared_rng.rand() < self.drawing_p

            # Rank-specific RNG picks independent bucket, item, crop, and effort level
            rk_rng = np.random.RandomState((self.seed * 1_000_003 + ms * 31 + self.rank * 9973) & 0x7FFFFFFF)
            effort = float(self.efforts[rk_rng.randint(len(self.efforts))])
            if use_draw:
                bi = int(rk_rng.choice(len(self.draw_buckets), p=self.d_probs))
                pool = self.draw_buckets[bi][1]
            else:
                bi = int(rk_rng.choice(len(self.render_buckets), p=self.r_probs))
                pool = self.render_buckets[bi][1]

            # Retry up to 4 times in case an image is corrupt
            for attempt in range(4):
                item = pool[int(rk_rng.randint(len(pool)))]
                try:
                    random.seed(int(rk_rng.randint(0x7FFFFFFF)))
                    yield encode_item(
                        self.proc, item, self.drawing_side, self.crop_p,
                        effort=effort, deterministic=False, max_seq_tokens=self.max_seq_tokens,
                    )
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 3:
                        raise e


def compute_masked_ce(model, batch: dict, device: torch.device):
    """Memory-optimal exact causal LM loss: runs `lm_head` + `logit_softcap` ONLY on supervised target positions
    (saving ~5.5 GB of `(seq_len, 201024)` fp32 logit allocations with 0.00e+00 gradient difference)."""
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    pixel_values = batch["pixel_values"].to(device, non_blocking=True)
    image_grid_thw = batch["image_grid_thw"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)

    with torch.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16):
        outputs = model.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            use_cache=False,
        )
        shift_h = outputs.last_hidden_state[:, :-1, :]
        shift_y = labels[:, 1:]
        mask = shift_y != -100
        active_h = shift_h[mask]
        active_y = shift_y[mask]
        logits = model.logit_softcap(model.lm_head(active_h).float())
        per_tok = F.cross_entropy(logits, active_y, reduction="none")
        loss = per_tok.mean()

    # Detach separate think vs code token losses for diagnostics
    with torch.no_grad():
        cs = int(batch["code_start_pos"])
        pos_idx = mask[0].nonzero(as_tuple=True)[0]  # indices in shift_y (predicting pos_idx + 1)
        is_code = (pos_idx + 1) >= cs
        think_l = float(per_tok[~is_code].mean().item()) if (~is_code).any() else 0.0
        code_l = float(per_tok[is_code].mean().item()) if is_code.any() else float(loss.item())
        n_sup = int(per_tok.numel())

    return loss, think_l, code_l, n_sup, int(input_ids.shape[1])


@torch.no_grad()
def evaluate_val(model, proc, val_items: list[dict], drawing_side: int, max_seq_tokens: int,
                 device: torch.device, rank: int, world_size: int, effort: float = 0.65) -> dict:
    was_training = model.training
    model.eval()
    tot_loss, think_loss, code_loss, count = 0.0, 0.0, 0.0, 0
    draw_code_l, draw_n = 0.0, 0
    rend_code_l, rend_n = 0.0, 0

    for i in range(rank, len(val_items), world_size):
        it = val_items[i]
        enc = encode_item(proc, it, drawing_side, crop_p=1.0, effort=effort,
                          deterministic=True, max_seq_tokens=max_seq_tokens)
        loss, tl, cl, _, _ = compute_masked_ce(model, enc, device)
        tot_loss += float(loss.item())
        think_loss += tl
        code_loss += cl
        count += 1
        if it["kind"] == "drawing":
            draw_code_l += cl
            draw_n += 1
        else:
            rend_code_l += cl
            rend_n += 1

    stats = torch.tensor([tot_loss, think_loss, code_loss, float(count),
                          draw_code_l, float(draw_n), rend_code_l, float(rend_n)],
                         dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    s = stats.cpu().tolist()
    n_all = max(s[3], 1.0)
    if was_training:
        model.train()
    return {
        "val_loss": round(s[0] / n_all, 4),
        "val_think_loss": round(s[1] / n_all, 4),
        "val_code_loss": round(s[2] / n_all, 4),
        "val_draw_code_loss": round(s[4] / max(s[5], 1.0), 4),
        "val_render_code_loss": round(s[6] / max(s[7], 1.0), 4),
        "val_n": int(s[3]),
    }


def patch_caveling_safetensors(base_dir: str, model, out_model_dir: str) -> dict:
    """Losslessly write the 168 updated BF16 LLM attention weights into a fresh native 19.53 GB safetensors checkpoint,
    staging via local `/tmp` SSD first so `/work` FUSE never sees mmap writes or `.tmp*` leftovers."""
    src_st = os.path.join(base_dir, "model-00001-of-00001.safetensors")
    if not os.path.exists(src_st):
        raise FileNotFoundError(f"Missing base safetensors shard: {src_st}")

    num_layers = int(model.config.text_config.num_hidden_layers)
    named_params = dict(model.named_parameters())

    updates: dict[str, torch.Tensor] = {}
    for L in range(num_layers):
        for pt_suf, st_suf in ATTN_PAIRINGS:
            pt_key = f"model.language_model.layers.{L}.{pt_suf}"
            st_key = f"model.llm.layers.{L}.{st_suf}"
            if pt_key not in named_params:
                raise KeyError(f"Missing trained parameter `{pt_key}` in model!")
            updates[st_key] = named_params[pt_key].detach().to(dtype=torch.bfloat16, device="cpu").contiguous()

    tensors: dict[str, torch.Tensor] = {}
    rel_deltas: list[float] = []
    with safe_open(src_st, framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        all_keys = list(f.keys())
        missing = [k for k in updates if k not in all_keys]
        if missing:
            raise KeyError(f"Safetensors shard missing expected attention keys: {missing[:5]}")
        for k in all_keys:
            orig = f.get_tensor(k)
            if k in updates:
                upd = updates[k]
                if upd.shape != orig.shape or upd.dtype != orig.dtype:
                    raise ValueError(f"Shape/dtype mismatch for {k}: {upd.shape}/{upd.dtype} vs {orig.shape}/{orig.dtype}")
                denom = float(orig.float().norm().item()) + 1e-12
                diff = float((upd.float() - orig.float()).norm().item())
                rel_deltas.append(diff / denom)
                tensors[k] = upd
            else:
                tensors[k] = orig

    os.makedirs(out_model_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="cav_save_") as tmpd:
        tmp_st = os.path.join(tmpd, "model-00001-of-00001.safetensors")
        t0 = time.time()
        save_file(tensors, tmp_st, metadata=metadata)
        write_s = round(time.time() - t0, 1)
        size_gb = round(os.path.getsize(tmp_st) / (1024 ** 3), 3)
        dst_st = os.path.join(out_model_dir, "model-00001-of-00001.safetensors")
        shutil.copy2(tmp_st, dst_st)

    # Copy all original config/tokenizer/quant/mtp files (keeping native `"quantization_config"` intact for vLLM!)
    copied_files = ["model-00001-of-00001.safetensors"]
    for root, _, files in os.walk(base_dir):
        rel_root = os.path.relpath(root, base_dir)
        for fn in files:
            if fn == "model-00001-of-00001.safetensors" or fn.startswith("."):
                continue
            if fn.endswith((".mp4", ".png", ".md")) or fn == "LICENSE":
                continue
            src_f = os.path.join(root, fn)
            dst_dir = out_model_dir if rel_root == "." else os.path.join(out_model_dir, rel_root)
            os.makedirs(dst_dir, exist_ok=True)
            shutil.copy2(src_f, os.path.join(dst_dir, fn))
            copied_files.append(fn if rel_root == "." else os.path.join(rel_root, fn))

    # Clean any accidental `.tmp*` files in out_model_dir (1 TB storage hygiene rule)
    for fn in os.listdir(out_model_dir):
        if ".tmp" in fn:
            try:
                os.remove(os.path.join(out_model_dir, fn))
            except OSError:
                pass

    return {
        "patched_tensors": len(updates),
        "total_tensors": len(tensors),
        "shard_size_gb": size_gb,
        "local_write_s": write_s,
        "mean_rel_weight_delta": round(float(np.mean(rel_deltas)), 6),
        "max_rel_weight_delta": round(float(np.max(rel_deltas)), 6),
        "copied_files": sorted(copied_files),
    }


def run_dry_cpu_test():
    """Fast CPU self-test of thinking synthesis, chat template label masking, forward/backward, and safetensors patching."""
    from transformers import AutoConfig, AutoProcessor, Inkling2LoopForConditionalGeneration
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopTopKRouter

    proc = AutoProcessor.from_pretrained(MODEL_DEFAULT)
    with tempfile.TemporaryDirectory() as tmp:
        # 1. Synthetic render + drawing items
        st = os.path.join(tmp, "r0")
        for k in range(4):
            Image.new("RGB", (448, 448), (235, 235, 235)).save(f"{st}_{k}.png")
        r_item = {
            "kind": "render", "src": "rich", "stem": st,
            "code": "import cadquery as cq\nr = cq.Workplane('XY').box(40, 30, 15).edges(near((20, 15, 0))).fillet(2.0)",
        }
        png_p = os.path.join(tmp, "sheet.png")
        Image.new("RGB", (1600, 1130), (255, 255, 255)).save(png_p)
        dims = [
            {"kind": "chain_overall", "axis": "x", "value": 60.0, "segments": [15.0, 30.0, 15.0]},
            {"kind": "overall", "axis": "y", "value": 40.0},
            {"kind": "overall", "axis": "z", "value": 20.0},
            {"kind": "diameter", "value": 6.0, "count": 4},
        ]
        ro = dims_readout(dims, 1)
        d_item = {
            "kind": "drawing", "src": "draw_gen", "uid": "d0", "png": png_p,
            "dims": dims, "decimals": 1, "readout": ro,
            "code": "import cadquery as cq\nr = cq.Workplane('XY').box(60, 40, 20)",
        }
        er = encode_item(proc, r_item, 1024, 0.0, 0.65, True, 4096)
        ed = encode_item(proc, d_item, 1024, 0.0, 0.65, True, 4096)
        assert int(er["labels"][0, -1]) == INKLING_EOS_ID
        assert int(ed["labels"][0, -1]) == INKLING_EOS_ID
        assert ed["code_start_pos"] > int((ed["labels"][0] != -100).nonzero(as_tuple=True)[0][0])

        # 2. Tiny model + safetensors patch round-trip
        cfg = AutoConfig.from_pretrained(MODEL_DEFAULT)
        if hasattr(cfg, "quantization_config"):
            delattr(cfg, "quantization_config")
        tc = cfg.text_config
        tc.num_hidden_layers = 2
        tc.loop_config = {"core_start": 0, "core_end": 2, "num_passes": 2, "gate_rank": 16, "is_varloop": False}
        tc.hidden_size = 64; tc.intermediate_size = 32
        tc.num_attention_heads = 2; tc.num_key_value_heads = 2; tc.head_dim = 32
        tc.swa_num_attention_heads = 2; tc.swa_num_key_value_heads = 2; tc.swa_head_dim = 32
        tc.n_routed_experts = 4; tc.num_experts_per_tok = 2
        tc.vocab_size = 201024; tc.unpadded_vocab_size = 200058
        vc = cfg.vision_config
        vc.num_hidden_layers = 1; vc.hidden_size = 64; vc.projection_hidden_dim = 64
        vc.num_attention_heads = 2; vc.text_hidden_size = 64

        m = Inkling2LoopForConditionalGeneration(cfg).to(torch.bfloat16)
        for mod in m.modules():
            if isinstance(mod, Inkling2LoopTopKRouter):
                mod.weight.data = mod.weight.data.float()
                mod.e_score_correction_bias = mod.e_score_correction_bias.float()

        base_d = os.path.join(tmp, "base")
        os.makedirs(base_d)
        fake_sd = {"untouched_expert_u8": torch.tensor([1, 2, 3, 4], dtype=torch.uint8)}
        named_p = dict(m.named_parameters())
        for L in range(2):
            for pt_suf, st_suf in ATTN_PAIRINGS:
                fake_sd[f"model.llm.layers.{L}.{st_suf}"] = named_p[f"model.language_model.layers.{L}.{pt_suf}"].detach().clone()
                named_p[f"model.language_model.layers.{L}.{pt_suf}"].data = (
                    named_p[f"model.language_model.layers.{L}.{pt_suf}"].data.float() + 0.01
                )
        save_file(fake_sd, os.path.join(base_d, "model-00001-of-00001.safetensors"))
        open(os.path.join(base_d, "config.json"), "w").write('{"quantization_config": {"quant_algo": "NVFP4"}}')

        out_d = os.path.join(tmp, "patched")
        info = patch_caveling_safetensors(base_d, m, out_d)
        assert info["patched_tensors"] == 14 and info["total_tensors"] == 15
        assert info["mean_rel_weight_delta"] > 0
        with safe_open(os.path.join(out_d, "model-00001-of-00001.safetensors"), framework="pt") as f:
            assert torch.equal(f.get_tensor("untouched_expert_u8"), fake_sd["untouched_expert_u8"])
        assert "quantization_config" in json.load(open(os.path.join(out_d, "config.json")))
        print(f"[dry_cpu_test] PASSED! patch_info={info}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--name", default="caveling_sft_v1")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--real_teacher", default="data/claude_teacher/teacher.parquet")
    ap.add_argument("--real_self", default="data/self_real/targets.parquet")
    ap.add_argument("--real_min_iou", type=float, default=0.80)
    ap.add_argument("--exclude_designs", default="datagen/real_test_designs.txt")
    ap.add_argument("--rich", default="data/rich/train")
    ap.add_argument("--recode", default="data/cad_recode.parquet")
    ap.add_argument("--recode_renders", default="data/recode_renders")
    ap.add_argument("--drawings", nargs="*", default=[
        "data/draw5_gen_a", "data/draw5_sheet", "data/draw5_real", "data/draw5_recode", "data/draw3_recode_c",
    ])
    ap.add_argument("--drawing_side", type=int, default=2048)
    ap.add_argument("--crop_p", type=float, default=0.85)
    ap.add_argument("--max_code_chars", type=int, default=3200)
    ap.add_argument("--max_seq_tokens", type=int, default=4096)
    ap.add_argument("--drawing_p", type=float, default=0.42)
    ap.add_argument("--real_p", type=float, default=0.26)
    ap.add_argument("--rich_p", type=float, default=0.20)
    ap.add_argument("--recode_p", type=float, default=0.12)
    ap.add_argument("--steps", type=int, default=1300)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--val_n", type=int, default=48)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=96.0,
                    help="Wall-clock cap (from script start) reserving time for final val + atomic 19.5 GB save.")
    ap.add_argument("--opt4plus", type=int, default=0,
                    help="1 = Option 4+: grouped_mm MoE + r=lora_rank ExpertLoRA on all experts + routers + vision merger "
                         "+ attn, saved by merging and re-quantizing to native NVFP4/MXFP8")
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--lora_alpha", type=float, default=32.0)
    ap.add_argument("--lora_lr", type=float, default=1e-4)
    ap.add_argument("--clean_draw", type=int, default=0, help="1 = drop `.sketch()` / long drawing programs")
    ap.add_argument("--max_draw_chars", type=int, default=2800)
    ap.add_argument("--draw_weights", default="", help="e.g. sheet=0.2,gen=0.45,real=0.35,recode=0")
    ap.add_argument("--dry_cpu_test", action="store_true")
    a = ap.parse_args()

    if a.dry_cpu_test:
        run_dry_cpu_test()
        return

    t_job_start = time.time()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_rank0 = rank == 0

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        import datetime
        # long timeout: ranks 1..N idle at a barrier while rank 0 merges, re-quantizes and uploads 19.5 GB
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"),
                                timeout=datetime.timedelta(minutes=60))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(a.seed + rank)
    np.random.seed(a.seed + rank)
    random.seed(a.seed + rank)

    out_run = os.path.join(a.out_dir, a.name)
    if is_rank0:
        os.makedirs(out_run, exist_ok=True)
        with open(os.path.join(out_run, "args.json"), "w") as f:
            json.dump({**vars(a), "world_size": world_size}, f, indent=2)

    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoProcessor, Inkling2LoopForConditionalGeneration
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopTopKRouter

    base_local = "/tmp/caveling_base_ckpt"
    if is_rank0:
        t_dl = time.time()
        if os.path.isdir(a.model):
            base_local = a.model
        else:
            snapshot_download(
                repo_id=a.model,
                local_dir=base_local,
                allow_patterns=AUX_PATTERNS,
            )
        print(f"[load] base snapshot ready at {base_local} in {time.time() - t_dl:.1f}s", flush=True)
    if world_size > 1:
        if os.path.isdir(a.model):
            base_local = a.model
        dist.barrier()

    proc = AutoProcessor.from_pretrained(base_local)
    render_buckets, draw_buckets, val_items = collect_datasets(a, is_rank0=is_rank0)

    t_load = time.time()
    cfg = AutoConfig.from_pretrained(base_local)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    if a.opt4plus:
        cfg.text_config._experts_implementation = "grouped_mm"

    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        base_local,
        config=cfg,
        dtype=torch.bfloat16,
        device_map={"": f"cuda:{local_rank}"} if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        model.to(device)

    groups: dict[str, list[torch.nn.Parameter]] = {}
    if a.opt4plus:
        from scripts.gate_caveling_opt4plus import configure_opt4plus_trainable
        model.config.text_config._experts_implementation = "grouped_mm"
        groups = configure_opt4plus_trainable(model, lora_rank=a.lora_rank, lora_alpha=a.lora_alpha)
        # identical, deterministic ordering on every rank for the flat all-reduce
        trainable_params = [p for k in ("attn", "router", "merger", "expert_lora") for p in groups[k]]
        if len(groups["attn"]) != 7 * int(cfg.text_config.num_hidden_layers) or not groups["expert_lora"]:
            raise RuntimeError(f"Option 4+ setup failed: { {k: len(v) for k, v in groups.items()} }")
    else:
        # Keep MoE router weights in exact fp32 as required by Inkling2LoopTopKRouter.forward
        for mod in model.modules():
            if isinstance(mod, Inkling2LoopTopKRouter):
                mod.weight.data = mod.weight.data.float()
                mod.e_score_correction_bias = mod.e_score_correction_bias.float()

        # Freeze everything except the 168 LLM self_attn linear projections, promoted to FP32 master weights
        attn_suffixes = tuple(pt_suf for pt_suf, _ in ATTN_PAIRINGS)
        trainable_params = []
        for name, p in model.named_parameters():
            if name.startswith("model.language_model.layers.") and name.endswith(attn_suffixes):
                p.data = p.data.float()
                p.requires_grad_(True)
                trainable_params.append(p)
            else:
                p.requires_grad_(False)

        expected_tensors = 7 * int(cfg.text_config.num_hidden_layers)
        if len(trainable_params) != expected_tensors:
            raise RuntimeError(f"Expected {expected_tensors} trainable attention tensors, got {len(trainable_params)}!")
    n_trainable = sum(p.numel() for p in trainable_params)

    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    if is_rank0:
        alloc_gb = torch.cuda.memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
        print(
            f"[model] loaded & dequantized in {time.time() - t_load:.1f}s | "
            f"trainable={len(trainable_params)} tensors ({n_trainable:,} params = {n_trainable * 4 / 1e9:.2f} GB fp32) | "
            f"GPU0 alloc={alloc_gb:.2f} GiB | world_size={world_size} eff_bs={world_size * a.accum}",
            flush=True,
        )

    if a.opt4plus:
        param_groups = [
            {"params": groups["attn"] + groups["router"] + groups["merger"], "lr": a.lr, "weight_decay": a.wd,
             "base_lr": a.lr},
            {"params": groups["expert_lora"], "lr": a.lora_lr, "weight_decay": 0.0, "base_lr": a.lora_lr},
        ]
        if is_rank0:
            print(f"[opt4plus] groups: { {k: sum(p.numel() for p in v) for k, v in groups.items()} }", flush=True)
    else:
        param_groups = [{"params": trainable_params, "lr": a.lr, "weight_decay": a.wd, "base_lr": a.lr}]
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(device.type == "cuda"))
    val_effort = 0.45 if a.opt4plus else 0.65
    best = {"val": float("inf"), "step": -1, "state": None}

    effective_steps = [a.steps]

    def lr_at(step_idx: int) -> float:
        """Schedule factor in (0, 1]; each param group scales its own `base_lr`."""
        tot = max(effective_steps[0], a.warmup + 1)
        if step_idx < a.warmup:
            return (step_idx + 1) / max(a.warmup, 1)
        prog = min(1.0, (step_idx - a.warmup) / max(1, tot - a.warmup))
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        return a.min_lr_ratio + (1.0 - a.min_lr_ratio) * cos

    total_microsteps = (a.steps + 5) * a.accum
    stream = SyncedModalityStream(
        proc=proc,
        render_buckets=render_buckets,
        draw_buckets=draw_buckets,
        total_microsteps=total_microsteps,
        drawing_p=a.drawing_p,
        drawing_side=a.drawing_side,
        crop_p=a.crop_p,
        max_seq_tokens=a.max_seq_tokens,
        rank=rank,
        seed=a.seed,
        efforts=OPT4P_EFFORT_LEVELS if a.opt4plus else EFFORT_LEVELS,
    )
    loader = DataLoader(
        stream,
        batch_size=None,
        num_workers=a.workers,
        prefetch_factor=2 if a.workers > 0 else None,
        pin_memory=(device.type == "cuda"),
    )
    it = iter(loader)

    log_f = open(os.path.join(out_run, "log.jsonl"), "a") if is_rank0 else None

    # Step 0 baseline validation NLL before any weight update
    val0 = evaluate_val(model, proc, val_items, a.drawing_side, a.max_seq_tokens, device, rank, world_size, val_effort)
    if is_rank0:
        rec0 = {"step": 0, **val0, "elapsed_min": round((time.time() - t_job_start) / 60.0, 2)}
        print(f"[val] step 0: {json.dumps(rec0)}", flush=True)
        log_f.write(json.dumps(rec0) + "\n")
        log_f.flush()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    step_times: list[float] = []
    win_loss, win_think, win_code, win_toks, win_n = 0.0, 0.0, 0.0, 0, 0
    final_step = 0

    for step in range(1, a.steps + 1):
        t_step = time.time()
        fac = lr_at(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * fac
        cur_lr = a.lr * fac
        opt.zero_grad(set_to_none=True)

        step_loss, step_tl, step_cl, step_seq = 0.0, 0.0, 0.0, 0
        for _ in range(a.accum):
            batch = next(it)
            loss, tl, cl, _, seq_l = compute_masked_ce(model, batch, device)
            (loss / a.accum).backward()
            step_loss += float(loss.detach().item()) / a.accum
            step_tl += tl / a.accum
            step_cl += cl / a.accum
            step_seq += seq_l

        # Coalesced flat gradient synchronization across ranks (avoids DDP reentrant loop issues!)
        # Bucketed (~256 MB) so the 1.47B-param Option 4+ gradients never need a second full-size flat copy.
        if world_size > 1:
            grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in trainable_params]
            for p, g in zip(trainable_params, grads):
                p.grad = g
            bucket, nb = [], 0
            for g in grads + [None]:
                if g is not None:
                    bucket.append(g)
                    nb += g.numel()
                if bucket and (g is None or nb >= 64 * 1024 * 1024):
                    flat = torch._utils._flatten_dense_tensors(bucket)
                    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
                    for gb, uf in zip(bucket, torch._utils._unflatten_dense_tensors(flat, bucket)):
                        gb.copy_(uf)
                    del flat
                    bucket, nb = [], 0

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, a.grad_clip).item())
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.time() - t_step
        step_times.append(dt)

        win_loss += step_loss
        win_think += step_tl
        win_code += step_cl
        win_toks += step_seq
        win_n += 1
        final_step = step

        # At step 12, calibrate cosine schedule horizon to wall-clock budget if needed
        if step == 12:
            med_dt = float(np.median(step_times[2:]))
            t_tensor = torch.tensor([med_dt], dtype=torch.float64, device=device)
            if world_size > 1:
                dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
            med_dt = float(t_tensor.item())
            rem_budget_s = max(60.0, a.max_minutes * 60.0 - (time.time() - t_job_start))
            # Allow ~4% overhead for periodic val evals
            reachable = step + int((rem_budget_s * 0.95) / max(med_dt, 0.1))
            if reachable < a.steps:
                effective_steps[0] = max(a.warmup + 20, reachable)
                if is_rank0:
                    print(
                        f"[pace] median={med_dt:.2f}s/step -> capping cosine horizon to {effective_steps[0]} steps "
                        f"to fit {a.max_minutes:.0f}m wall-clock budget cleanly",
                        flush=True,
                    )
            elif is_rank0:
                proj_min = (time.time() - t_job_start + (a.steps - step) * med_dt) / 60.0
                print(f"[pace] median={med_dt:.2f}s/step -> projected finish in {proj_min:.1f} min for all {a.steps} steps",
                      flush=True)

        if step == 1 or step % 20 == 0:
            stats = torch.tensor([win_loss / win_n, win_think / win_n, win_code / win_n],
                                 dtype=torch.float64, device=device)
            if world_size > 1:
                dist.all_reduce(stats, op=dist.ReduceOp.AVG)
            sl, stl, scl = stats.cpu().tolist()
            if is_rank0:
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                rec = {
                    "step": step,
                    "loss": round(sl, 4),
                    "think_loss": round(stl, 4),
                    "code_loss": round(scl, 4),
                    "gnorm": round(gnorm, 3),
                    "lr": round(cur_lr, 8),
                    "sec_per_step": round(float(np.mean(step_times[-min(20, len(step_times)):])), 2),
                    "peak_vram_gib": round(peak_gb, 2),
                    "elapsed_min": round((time.time() - t_job_start) / 60.0, 2),
                }
                print(
                    f"[train] step {step:4d}/{effective_steps[0]} | loss={rec['loss']:.4f} "
                    f"(think={rec['think_loss']:.4f} code={rec['code_loss']:.4f}) | gnorm={rec['gnorm']:.2f} "
                    f"lr={cur_lr:.2e} | {rec['sec_per_step']:.2f}s/st | VRAM={rec['peak_vram_gib']:.1f}G "
                    f"| t={rec['elapsed_min']:.1f}m",
                    flush=True,
                )
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
            win_loss, win_think, win_code, win_toks, win_n = 0.0, 0.0, 0.0, 0, 0

        if a.eval_every > 0 and step % a.eval_every == 0 and step < effective_steps[0]:
            vr = evaluate_val(model, proc, val_items, a.drawing_side, a.max_seq_tokens, device, rank, world_size, val_effort)
            if a.opt4plus and is_rank0 and vr["val_code_loss"] < best["val"]:
                # CPU fp32 snapshot of the trainable state (~5.9 GB RAM) instead of extra 19.5 GB checkpoints
                best.update(val=vr["val_code_loss"], step=step,
                            state=[p.detach().to("cpu", copy=True) for p in trainable_params])
            if is_rank0:
                vrec = {"step": step, **vr, "elapsed_min": round((time.time() - t_job_start) / 60.0, 2)}
                print(f"[val] step {step}: {json.dumps(vrec)}", flush=True)
                log_f.write(json.dumps(vrec) + "\n")
                log_f.flush()

        # Check synchronized wall-clock budget guard
        stop_flag = torch.tensor([1 if ((time.time() - t_job_start) >= a.max_minutes * 60.0 or step >= effective_steps[0]) else 0],
                                 dtype=torch.int32, device=device)
        if world_size > 1:
            dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
        if int(stop_flag.item()) > 0:
            if is_rank0 and step < a.steps:
                print(f"[stop] reached planned horizon at step {step} ({(time.time() - t_job_start) / 60.0:.1f} min)",
                      flush=True)
            break

    # Final validation check
    v_fin = evaluate_val(model, proc, val_items, a.drawing_side, a.max_seq_tokens, device, rank, world_size, val_effort)
    if is_rank0:
        vrec = {"step": final_step, "final": True, **v_fin, "elapsed_min": round((time.time() - t_job_start) / 60.0, 2)}
        print(f"[val] FINAL step {final_step}: {json.dumps(vrec)}", flush=True)
        log_f.write(json.dumps(vrec) + "\n")
        log_f.flush()

    # Free GPU memory before rank 0 streams & patches the 19.53 GB safetensors file
    if world_size > 1:
        dist.barrier()

    if is_rank0 and a.opt4plus:
        import gc
        from scripts.gate_caveling_opt4plus import repack_caveling_opt4plus
        out_model = os.path.join(out_run, "model")
        used_step = final_step
        if best["state"] is not None and best["val"] < v_fin["val_code_loss"]:
            with torch.no_grad():
                for p, b in zip(trainable_params, best["state"]):
                    p.copy_(b.to(p.device))
            used_step = best["step"]
        print(f"[save] Option 4+ weights from step {used_step} (final val_code={v_fin['val_code_loss']}, "
              f"best={best['val']}@{best['step']}) -> merge + NVFP4/MXFP8 repack -> {out_model}", flush=True)
        best["state"] = None
        opt.zero_grad(set_to_none=True)
        del opt
        for p in model.parameters():
            p.grad = None
        gc.collect()
        torch.cuda.empty_cache()
        t_sv = time.time()
        save_info = repack_caveling_opt4plus(base_local, model, out_model, quant_device=device)
        for fn in os.listdir(out_model):
            if ".tmp" in fn:
                os.remove(os.path.join(out_model, fn))
        save_info.update(total_save_s=round(time.time() - t_sv, 1), final_step=final_step, used_step=used_step,
                         best_val_code=best["val"], val_step0=val0, val_final=v_fin)
        with open(os.path.join(out_run, "save_summary.json"), "w") as f:
            json.dump(save_info, f, indent=2)
        print(f"[save] DONE in {save_info['total_save_s']}s: {json.dumps(save_info)}", flush=True)
        log_f.close()
    elif is_rank0:
        out_model = os.path.join(out_run, "model")
        print(f"[save] patching 168 BF16 attention tensors into native NVFP4/MXFP8 checkpoint -> {out_model}", flush=True)
        t_sv = time.time()
        save_info = patch_caveling_safetensors(base_local, model, out_model)
        save_info["total_save_s"] = round(time.time() - t_sv, 1)
        save_info["final_step"] = final_step
        save_info["val_step0"] = val0
        save_info["val_final"] = v_fin
        with open(os.path.join(out_run, "save_summary.json"), "w") as f:
            json.dump(save_info, f, indent=2)
        print(f"[save] DONE in {save_info['total_save_s']}s: {json.dumps(save_info)}", flush=True)
        log_f.close()

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
