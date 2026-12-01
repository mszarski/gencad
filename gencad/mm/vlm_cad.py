"""Image(s) and/or text -> CAD program with a pretrained vision-language model, fine-tuned end to end.

Follows cadrille (arXiv 2505.22914): instead of a small decoder trained from scratch (which mostly memorised the
duplicated DeepCAD training set, see CLAUDE.md), a pretrained VLM (Qwen3-VL-2B-Instruct) reads the render(s) and the
prompt natively and writes the program as plain text (either legacy DeepCAD command tokens or CadQuery Python).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

try:
    import torch
except ImportError:  # lightweight CPU jobs (e.g. drawgen in python:3.12-trixie) use image/readout helpers without torch
    torch = None

SIDE = 448                                                           # model input image side (14 x 32 px patches)
INSTRUCTION = "Write the CAD program for this part."
CFG_FILE = "gencad_vlm.json"          # per-model input settings, saved next to the weights
GRID_SIDE = SIDE                      # side of the 2-4 view grid; 2 * SIDE keeps every view at full resolution
DRAWING_SIDE = 0                      # longest side of an engineering-drawing input (0 = no drawings); its pixel budget
DRAWING_PROMPT = ("Write the CadQuery program for the part in this engineering drawing, with its real dimensions in "
                  "millimetres.")
READOUT_ONLY_PROMPT = ("Read every printed dimension and note on this engineering drawing and write the single "
                       "'# read: ...' summary line in millimetres.")

_DEEPCAD_TABLES = None


def _deepcad_tables():
    """Lazy-import upstream cadlib.macro only for legacy DeepCAD-token models, so VLM CadQuery runs standalone."""
    global _DEEPCAD_TABLES
    if _DEEPCAD_TABLES is None:
        from cadlib.macro import (ARC_IDX, CIRCLE_IDX, CMD_ARGS_MASK, EOS_IDX, EXT_IDX, LINE_IDX, N_ARGS, PAD_VAL,
                                  SOL_IDX)
        letter = {LINE_IDX: "L", ARC_IDX: "A", CIRCLE_IDX: "R", SOL_IDX: "S", EXT_IDX: "E"}
        cmd = {v: k for k, v in letter.items()}
        used = {c: np.nonzero(CMD_ARGS_MASK[c])[0] for c in letter}
        _DEEPCAD_TABLES = (letter, cmd, used, EOS_IDX, N_ARGS, PAD_VAL)
    return _DEEPCAD_TABLES


def configure(path=None, grid_side=None, drawing_side=None):
    """Set the multi-view grid side (and the drawing side): explicitly, or from <path>/gencad_vlm.json (absent =
    SIDE, the original layout). Every loader (HF or vLLM) calls this so a model is always fed the layout it was
    trained on."""
    global GRID_SIDE, DRAWING_SIDE
    if path is not None and (grid_side is None or drawing_side is None):
        import json
        import os
        f = os.path.join(path, CFG_FILE)
        cfg = json.load(open(f)) if os.path.exists(f) else {}
        grid_side = cfg.get("grid_side", SIDE) if grid_side is None else grid_side
        drawing_side = cfg.get("drawing_side", 0) if drawing_side is None else drawing_side
    if grid_side is not None:
        GRID_SIDE = int(grid_side)
    if drawing_side is not None:
        DRAWING_SIDE = int(drawing_side)
    return GRID_SIDE


def save_config(path, extra=None):
    import json
    import os
    cfg = {"grid_side": GRID_SIDE, "drawing_side": DRAWING_SIDE}
    if extra:
        cfg.update(extra)
    with open(os.path.join(path, CFG_FILE), "w") as f:
        json.dump(cfg, f)


def is_readout_only_model(path: str | None) -> bool:
    import json
    import os
    if not path:
        return False
    f = os.path.join(path, CFG_FILE)
    if not os.path.exists(f):
        return False
    try:
        return bool(json.load(open(f)).get("readout_only"))
    except Exception:  # noqa: BLE001
        return False


def program_to_text(vec) -> str:
    letter, _, used, eos_idx, _, _ = _deepcad_tables()
    lines = []
    for row in np.asarray(vec):
        c = int(row[0])
        if c == EOS_IDX if False else c == eos_idx:
            break
        args = row[1:][used[c]]
        lines.append(" ".join([letter[c], *(str(int(x)) for x in args)]))
    return "\n".join(lines)


def text_to_program(text: str):
    """-> (L, 17) int array (no EOS row, like the other decoders' output), or None if the text is malformed."""
    _, cmd, used, _, n_args, pad_val = _deepcad_tables()
    rows = []
    for line in text.strip().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] not in cmd:
            return None
        c = cmd[parts[0]]
        try:
            args = [int(x) for x in parts[1:]]
        except ValueError:
            return None
        if len(args) != len(used[c]) or any(not 0 <= x <= 255 for x in args):
            return None
        row = np.full(1 + n_args, pad_val, dtype=np.int64)
        row[0] = c
        row[1 + used[c]] = args
        rows.append(row)
    if not rows:
        return None
    return np.stack(rows)


def compose_views(images, side=SIDE, grid_side=None):
    """List of PIL renders -> one RGB image: a single view resized to side x side, or 2-4 views in a 2x2 grid of
    grid_side (default: the configured GRID_SIDE) with unused cells white."""
    images = [im.convert("RGB") for im in images]
    if len(images) == 1:
        return images[0].resize((side, side), Image.BICUBIC)
    gs = grid_side or GRID_SIDE
    cell = gs // 2
    grid = Image.new("RGB", (gs, gs), (255, 255, 255))
    for k, im in enumerate(images[:4]):
        grid.paste(im.resize((cell, cell), Image.BICUBIC), ((k % 2) * cell, (k // 2) * cell))
    return grid


def _messages(image, prompt):
    """image: None, one PIL image, or a list of them (input first; a revision turn adds the attempt's render)."""
    images = [] if image is None else (image if isinstance(image, list) else [image])
    content = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": prompt if prompt else INSTRUCTION})
    return [{"role": "user", "content": content}]


def revision_text(prompt, attempt, error=None, features=None):
    """Prompt of a revision turn (build-inspect-fix): the task, the previous program, and what happened when it was
    built: the build error, or (error None) its render, given as the second image with the same cameras as the input,
    plus optionally a feature summary of what it builds (mm.features.summary: holes, fillets, chamfers, ...)."""
    head = (prompt + "\n\n") if prompt else INSTRUCTION + "\n\n"
    if error:
        result = f"It failed to build: {error}"
    else:
        result = "The second image shows what it builds, rendered with the same cameras as the first image."
        if features:
            result += f"\nFeature check of what it builds: {features}."
    return (f"{head}A previous attempt:\n{attempt}\n\n{result}\n"
            "Write the corrected program (or repeat it if it is already right).")


def encode_batch(processor, images, prompts, targets=None, mask_readout=False):
    """images: list of PIL or None; prompts: list of str or None; targets: list of program texts (training) or None
    (generation). Returns processor tensors (left padded), with `labels` masking everything but the target (and, when
    `mask_readout=True`, also masking a leading `# read: ...\\n` prefix so writer SFT conditions on prefilled dimensions
    without penalising the CAD writer for reading sheet digits). A plain function so DataLoader workers can run it."""
    tok = processor.tokenizer
    texts, prompt_texts, ims = [], [], []
    for k, (im, p) in enumerate(zip(images, prompts)):
        ps = processor.apply_chat_template(_messages(im, p), tokenize=False, add_generation_prompt=True)
        prompt_texts.append(ps)
        s = ps + (targets[k] + tok.eos_token if targets is not None else "")   # "<|im_end|>" closes the answer
        texts.append(s)
        if im is not None:
            ims.extend(im if isinstance(im, list) else [im])
    enc = processor(text=texts, images=ims or None, return_tensors="pt", padding=True)
    if targets is not None:
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        # Find exact assistant start boundary (`<|im_start|>assistant\n`) so BPE merges at target start never shift mask
        marker = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        m_len = len(marker)
        for i, t in enumerate(targets):
            row = enc["input_ids"][i].tolist()
            start = None
            if m_len >= 2:
                for pos in range(len(row) - m_len, -1, -1):
                    if row[pos: pos + m_len - 1] == marker[:-1]:
                        # If target began with '\n', marker[-1] ('\n') may have merged with leading newlines into one token
                        start = pos + m_len if row[pos + m_len - 1] == marker[-1] else pos + m_len - 1
                        break
            if start is None:
                n = len(tok(t + tok.eos_token, add_special_tokens=False)["input_ids"])
                start = labels.shape[1] - n
            if mask_readout and isinstance(t, str) and t.startswith("# read:") and "\n" in t:
                for pos in range(start, len(row)):
                    if "\n" in tok.decode(row[start: pos + 1]):
                        start = pos + 1
                        break
            labels[i, :start] = -100
        enc["labels"] = labels
    return enc


def pixel_bounds(drawing_side=None):
    """(shortest_edge_pixels, longest_edge_pixels) for Qwen2VL/Qwen3VL image processor."""
    ds = DRAWING_SIDE if drawing_side is None else int(drawing_side)
    big = max(max(SIDE, GRID_SIDE) ** 2, ds * ds)
    return SIDE * SIDE, big


def set_pixel_range(processor, drawing_side=None):
    """Images are fed at their own size: 448 px single views (196 visual tokens), GRID_SIDE grids, and DRAWING_SIDE sheets."""
    lo, hi = pixel_bounds(drawing_side)
    processor.image_processor.size = {"shortest_edge": lo, "longest_edge": hi}


def vllm_mm_kwargs(drawing_side=None):
    """Consistent mm_processor_kwargs for vLLM so saved processor_config.json never downscales high-res drawings."""
    lo, hi = pixel_bounds(drawing_side)
    return {"size": {"shortest_edge": lo, "longest_edge": hi}}


class VLMCad:
    """Thin wrapper: chat formatting, loss masking and generation around a Qwen-VL model + processor."""

    def __init__(self, model, processor):
        self.model, self.processor = model, processor
        self.tok = processor.tokenizer

    @classmethod
    def from_pretrained(cls, path, dtype=None, **kw):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if dtype is None:
            dtype = torch.float32
        processor = AutoProcessor.from_pretrained(path)
        configure(path)
        set_pixel_range(processor)
        processor.tokenizer.padding_side = "left"
        model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype, **kw)
        return cls(model, processor)

    def set_grid_side(self, grid_side):
        configure(grid_side=grid_side)
        set_pixel_range(self.processor)

    def set_drawing_side(self, drawing_side):
        configure(drawing_side=drawing_side)
        set_pixel_range(self.processor)

    def save(self, path):
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        save_config(path)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def batch(self, images, prompts, targets=None):
        return encode_batch(self.processor, images, prompts, targets)

    def loss(self, images, prompts, targets):
        enc = self.batch(images, prompts, targets).to(self.device)
        return self.model(**enc).loss

    def generate(self, images, prompts, max_new_tokens=1024, parse_deepcad=True, **kw):
        """-> (list of (L, 17) programs or None, raw texts)."""
        with torch.no_grad():
            enc = self.batch(images, prompts).to(self.device)
            kw.setdefault("do_sample", False)
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id, **kw)
            texts = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        if not parse_deepcad:
            return [None] * len(texts), texts
        try:
            progs = [text_to_program(t) for t in texts]
        except Exception:  # noqa: BLE001
            progs = [None] * len(texts)
        return progs, texts


def dims_readout(dims, decimals=1):
    """One comment line listing what a drawing's dimensions say (from scripts/make_drawing.py records), written before
    the program so the model first reads the sheet, then builds from those numbers:
    '# read: chain x 42.5+36.2; size 78.7 x 80.0 x 25.0; sheet t 2.5, bends -90, 90, r 1.2; dia 4x 6.0; ...'."""
    import json as _j
    if isinstance(dims, str):
        dims = _j.loads(dims)
    f = lambda v: f"{v:.{decimals}f}"
    parts = []
    # Emit printed chain segments BEFORE `size` so causal left-to-right decoding sums them naturally into overall size
    ch = [f"{r['axis']} " + "+".join(f(s) for s in r["segments"])
          for r in dims if r.get("kind") == "chain_overall" and r.get("segments")]
    if ch:
        parts.append("chain " + ", ".join(ch))
    ov = {r["axis"]: f(r["value"]) for r in dims if r.get("kind") in ("overall", "chain_overall") and "axis" in r}
    if ov:
        if all(a in ov for a in "xyz"):
            parts.append("size " + " x ".join(ov[a] for a in "xyz"))
        else:
            parts.append("size " + ", ".join(f"{a} {ov[a]}" for a in "xyz" if a in ov))
    for r in dims:
        if r.get("kind") == "sheet_metal":
            sm = [f"t {r['thickness']:g}"]
            if r.get("bends"):
                sm.append("bends " + " ".join(f"{b:g}" for b in r["bends"]))
            if r.get("bend_radius") is not None:
                sm.append(f"r {r['bend_radius']:g}")
            parts.append("sheet " + ", ".join(sm))
    dia = [(f"{r['count']}x " if r.get("count", 1) > 1 else "") + f(r["value"]) for r in dims if r.get("kind") == "diameter"]
    if dia:
        parts.append("dia " + ", ".join(dia))
    rad = [f(r["value"]) for r in dims if r.get("kind") == "radius"]
    rad += [f"all {r['value']:g}" for r in dims if r.get("kind") == "note_radius"]
    if rad:
        parts.append("r " + ", ".join(rad))
    lv = [f"{r['axis']} {f(r['value'])}" for r in dims if r.get("kind") == "level"]
    if lv:
        parts.append("levels " + ", ".join(lv))
    hp = [f"{r['axis']} {f(r['value'])}" for r in dims if r.get("kind") == "hole_position"]
    if hp:
        parts.append("from edge " + ", ".join(hp))
    hc = [f"{r['axis']} {f(r['value'])}" for r in dims if r.get("kind") == "hole_centre_distance"]
    if hc:
        parts.append("from centre " + ", ".join(hc))
    return "# read: " + "; ".join(parts)


def crop_drawing_sheet(im: Image.Image, pad_frac: float = 0.03, threshold: int = 248) -> Image.Image:
    """Crop empty white sheet border and outer frame/title-block around actual drawing views, dimensions, and notes."""
    arr = np.asarray(im.convert("L"))
    h, w = arr.shape
    ink = (arr < threshold).copy()
    try:
        import scipy.ndimage as ndi
        # Detect if sheet has an outer border frame before erasing straight frame lines (safe even if a view touches frame)
        has_frame = False
        for c in list(range(int(0.08 * w))) + list(range(int(0.92 * w), w)):
            if ink[:, c].mean() > 0.45:
                ink[:, max(0, c - 3):min(w, c + 4)] = False
                has_frame = True
        for r in list(range(int(0.08 * h))) + list(range(int(0.92 * h), h)):
            if ink[r, :].mean() > 0.45:
                ink[max(0, r - 3):min(h, r + 4)] = False
                has_frame = True
        my, mx = int(0.032 * h), int(0.028 * w)
        ink[:my, :] = False
        ink[h - my:, :] = False
        ink[:, :mx] = False
        ink[:, w - mx:] = False
        if has_frame:
            # Strip bottom-right title block and adjacent disclaimer boilerplate
            ink[int(0.68 * h):, int(0.49 * w):] = False
        lbl, n = ndi.label(ndi.binary_dilation(ink, iterations=2))
        if n > 0:
            keep = ink.copy()
            for idx, sl in enumerate(ndi.find_objects(lbl), 1):
                if sl is None:
                    continue
                sy, sx = sl
                # Drop tiny isolated border-grid numbers/ticks near sheet perimeter
                if (sx.stop - sx.start) < 0.025 * w and (sy.stop - sy.start) < 0.025 * h:
                    if sx.start < 0.06 * w or sx.stop > 0.94 * w or sy.start < 0.06 * h or sy.stop > 0.94 * h:
                        keep[lbl == idx] = False
            ys, xs = np.nonzero(keep)
            if len(xs) >= 50:
                pad = int(round(pad_frac * max(int(xs.max() - xs.min()), int(ys.max() - ys.min())))) + 12
                x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
                x1, y1 = min(w, int(xs.max()) + pad), min(h, int(ys.max()) + pad)
                if (x1 - x0) * (y1 - y0) < 0.94 * w * h:
                    return im.crop((x0, y0, x1, y1))
    except ImportError:
        pass
    iy0, iy1 = int(0.05 * h), int(0.95 * h)
    ix0, ix1 = int(0.04 * w), int(0.96 * w)
    ys, xs = np.nonzero(arr[iy0:iy1, ix0:ix1] < threshold)
    if len(xs) < 50:
        return im
    pad = int(round(pad_frac * max(h, w)))
    x0, y0 = max(0, ix0 + int(xs.min()) - pad), max(0, iy0 + int(ys.min()) - pad)
    x1, y1 = min(w, ix0 + int(xs.max()) + pad), min(h, iy0 + int(ys.max()) + pad)
    if (x1 - x0) * (y1 - y0) >= 0.94 * w * h:
        return im
    return im.crop((x0, y0, x1, y1))


def _enhance_faint_strokes(im: Image.Image, scale: float = 1.0) -> Image.Image:
    """Darken faint subpixel grey vector CAD exports (median non-white > 140) so 1-px lines survive downsampling.
    SolidCraft sheets have median non-white == 0 (pure black) and are returned completely unchanged."""
    arr = np.asarray(im.convert("L"))
    nonwhite = arr[arr < 250]
    if len(nonwhite) < 100 or float(np.percentile(nonwhite, 50)) <= 140.0:
        return im
    p10 = float(np.percentile(nonwhite, 10))
    denom = max(252.0 - p10, 28.0)
    strength = np.clip((252.0 - arr.astype(np.float32)) / denom, 0.0, 1.0) ** 0.65
    out = np.clip(np.round(255.0 * (1.0 - 0.92 * strength)), 0, 255).astype(np.uint8)
    if scale < 0.85:
        try:
            import scipy.ndimage as ndi
            # Preserve 1-px darkened lines across LANCZOS downsampling without blurring text digits together
            thin = ndi.minimum_filter(out, size=2)
            out = np.where(out < 220, np.minimum(out, (0.55 * out + 0.45 * thin).astype(np.uint8)), out)
        except ImportError:
            pass
    return Image.fromarray(np.stack([out, out, out], axis=-1), mode="RGB")


def load_drawing(path, side=None, crop=False):
    """An engineering-drawing sheet, optionally cropped to its content, longest side scaled down to `side`."""
    im = path.convert("RGB") if isinstance(path, Image.Image) else Image.open(path).convert("RGB")
    if crop:
        im = crop_drawing_sheet(im)
    side = side or DRAWING_SIDE or max(im.size)
    k = side / max(im.size)
    im = _enhance_faint_strokes(im, scale=min(k, 1.0))
    if k < 1:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    return im


def normalize_readout_line(raw: str) -> str:
    """Clean a fine-tuned '# read: ...' model output into a single canonical '# read: ...' line, removing runaway repeats."""
    import re
    line = ""
    for ln in (raw or "").splitlines():
        s = ln.strip().strip("`")
        if not s:
            continue
        if s.startswith("# read:"):
            line = s
            break
        if s.startswith("read:"):
            line = "# " + s
            break
    if not line:
        first = (raw or "").strip().splitlines()[0].strip() if (raw or "").strip() else ""
        line = f"# read: {first}" if first else "# read:"
    body = line[len("# read:"):].strip()
    if not body:
        return "# read:"
    clauses = []
    for cl in body.split(";"):
        cl = cl.strip()
        if not cl:
            continue
        # Deduplicate runaway comma-item loops (keep up to 3 occurrences of identical items per clause)
        items = [it.strip() for it in cl.split(",") if it.strip()]
        if len(items) > 1:
            head_m = re.match(r"^(chain|size|sheet|dia|r|levels|from edge|from centre)\s+(.*)$", items[0])
            prefix = (head_m.group(1) + " ") if head_m else ""
            if head_m:
                items[0] = head_m.group(2).strip()
            kept, counts = [], {}
            for it in items:
                # Drop truncated trailing token ending in '.' or letter without number (from max_tokens cutoff)
                if it is items[-1] and (it.endswith(".") or re.fullmatch(r"[xyz]|from|dia|r|all|\d+x", it)):
                    continue
                counts[it] = counts.get(it, 0) + 1
                if counts[it] <= 3:
                    kept.append(it)
            if kept:
                clauses.append(prefix + ", ".join(kept))
        else:
            if not cl.endswith("."):
                clauses.append(cl)
    return "# read: " + "; ".join(clauses) if clauses else "# read:"


def run_reader_subprocess(reader_model: str, paths: list[str], side: int = 2048, crop: bool = True) -> list[str]:
    """Run `reader_model` (either a fine-tuned `# read:` reader or a zero-shot base VLM) in an isolated child process
    so vLLM V1 EngineCore frees 100 % of GPU memory before loading the CAD builder. Returns `['# read: ...\\n', ...]`."""
    import os
    import pickle
    import subprocess
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as rtmp:
        in_pkl = os.path.join(rtmp, "items.pkl")
        out_pkl = os.path.join(rtmp, "pre.pkl")
        pickle.dump(paths, open(in_pkl, "wb"))
        helper = (
            "import os, pickle, sys; "
            "os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0'); "
            "from transformers import AutoProcessor; from vllm import LLM, SamplingParams; "
            "from mm.vlm_cad import READOUT_ONLY_PROMPT, _messages, is_readout_only_model, load_drawing, "
            "normalize_readout_line, vllm_mm_kwargs; "
            "from infer import READER_PROMPT, parse_reader_to_readout; "
            "model, side, crop, inp, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3] == '1', sys.argv[4], sys.argv[5]; "
            "paths = pickle.load(open(inp, 'rb')); "
            "ro_mode = is_readout_only_model(model); "
            "prompt = READOUT_ONLY_PROMPT if ro_mode else READER_PROMPT; "
            "proc = AutoProcessor.from_pretrained(model); "
            "stop = [proc.tokenizer.convert_tokens_to_ids('<|im_end|>'), proc.tokenizer.eos_token_id]; "
            "txt = proc.apply_chat_template(_messages(object(), prompt), tokenize=False, add_generation_prompt=True); "
            "llm = LLM(model=model, dtype='bfloat16', max_model_len=8192, limit_mm_per_prompt={'image': 1}, "
            "mm_processor_kwargs=vllm_mm_kwargs(side), gpu_memory_utilization=0.85, generation_config='vllm', seed=0); "
            "reqs = [{'prompt': txt, 'multi_modal_data': {'image': load_drawing(p, side, crop=crop)}} for p in paths]; "
            "outs = llm.generate(reqs, SamplingParams(temperature=0.0, repetition_penalty=1.06, max_tokens=256, stop_token_ids=stop), use_tqdm=False); "
            "fmt = normalize_readout_line if ro_mode else parse_reader_to_readout; "
            "pickle.dump([fmt(o.outputs[0].text) + '\\n' for o in outs], open(outp, 'wb'))"
        )
        subprocess.run([sys.executable, "-c", helper, reader_model, str(side), "1" if crop else "0", in_pkl, out_pkl],
                       check=True)
        return pickle.load(open(out_pkl, "rb"))

