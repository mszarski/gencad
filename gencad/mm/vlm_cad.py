"""Image(s) and/or text -> CAD program with a pretrained vision-language model, fine-tuned end to end.

Follows cadrille (arXiv 2505.22914): instead of a small decoder trained from scratch (which mostly memorised the
duplicated DeepCAD training set, see CLAUDE.md), a pretrained VLM (Qwen3-VL-2B-Instruct) reads the render(s) and the
prompt natively and writes the program as plain text (either legacy DeepCAD command tokens or CadQuery Python).
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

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


def encode_batch(processor, images, prompts, targets=None):
    """images: list of PIL or None; prompts: list of str or None; targets: list of program texts (training) or None
    (generation). Returns processor tensors (left padded), with `labels` masking everything but the target.
    A plain function so DataLoader workers can run it."""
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
    def from_pretrained(cls, path, dtype=torch.float32, **kw):
        from transformers import AutoModelForImageTextToText, AutoProcessor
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

    @torch.no_grad()
    def generate(self, images, prompts, max_new_tokens=1024, parse_deepcad=True, **kw):
        """-> (list of (L, 17) programs or None, raw texts)."""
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
    '# read: size 120.0 x 80.0 x 25.0; dia 40.0, 4x 6.0; r 5.0, all 2.5; levels z 8.0; from edge x 15.0, y 30.0'."""
    import json as _j
    if isinstance(dims, str):
        dims = _j.loads(dims)
    f = lambda v: f"{v:.{decimals}f}"
    ov = {r["axis"]: f(r["value"]) for r in dims if r.get("kind") == "overall" and "axis" in r}
    parts = []
    if ov:
        if all(a in ov for a in "xyz"):
            parts.append("size " + " x ".join(ov[a] for a in "xyz"))
        else:
            parts.append("size " + ", ".join(f"{a} {ov[a]}" for a in "xyz" if a in ov))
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


def crop_drawing_sheet(im: Image.Image, pad_frac: float = 0.03, threshold: int = 242) -> Image.Image:
    """Crop empty white sheet border and outer frame/title-block around actual drawing views, dimensions, and notes."""
    arr = np.asarray(im.convert("L"))
    h, w = arr.shape
    ink = arr < threshold
    try:
        import scipy.ndimage as ndi
        lbl, n = ndi.label(ndi.binary_dilation(ink, iterations=1))
        if n > 0:
            slices = ndi.find_objects(lbl)
            keep = ink.copy()
            stripped_frame = False
            for idx, sl in enumerate(slices, 1):
                if sl is None:
                    continue
                sy, sx = sl
                if (sx.stop - sx.start) > 0.70 * w and (sy.stop - sy.start) > 0.70 * h:
                    keep[lbl == idx] = False
                    stripped_frame = True
            if stripped_frame:
                for idx2, sl2 in enumerate(slices, 1):
                    if sl2 is None:
                        continue
                    sy2, sx2 = sl2
                    if (sx2.start > 0.52 * w and sy2.start > 0.76 * h
                            and (sx2.stop - sx2.start) < 0.18 * w and (sy2.stop - sy2.start) < 0.08 * h):
                        keep[lbl == idx2] = False
            my, mx = int(0.025 * h), int(0.025 * w)
            keep[:my, :] = False
            keep[h - my:, :] = False
            keep[:, :mx] = False
            keep[:, w - mx:] = False
            ys, xs = np.nonzero(keep)
            if len(xs) >= 50:
                pad = int(round(pad_frac * max(int(xs.max() - xs.min()), int(ys.max() - ys.min())))) + 12
                x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
                x1, y1 = min(w, int(xs.max()) + pad), min(h, int(ys.max()) + pad)
                if (x1 - x0) * (y1 - y0) < 0.92 * w * h:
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
    if (x1 - x0) * (y1 - y0) >= 0.92 * w * h:
        return im
    return im.crop((x0, y0, x1, y1))


def load_drawing(path, side=None, crop=False):
    """An engineering-drawing sheet, optionally cropped to its content, longest side scaled down to `side`."""
    im = path.convert("RGB") if isinstance(path, Image.Image) else Image.open(path).convert("RGB")
    if crop:
        im = crop_drawing_sheet(im)
    side = side or DRAWING_SIDE or max(im.size)
    k = side / max(im.size)
    if k < 1:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    return im


def normalize_readout_line(raw: str) -> str:
    """Clean a fine-tuned '# read: ...' model output into a single canonical '# read: ...' line."""
    for ln in (raw or "").splitlines():
        s = ln.strip().strip("`")
        if not s:
            continue
        if s.startswith("# read:"):
            return s
        if s.startswith("read:"):
            return "# " + s
    first = (raw or "").strip().splitlines()[0].strip() if (raw or "").strip() else ""
    return f"# read: {first}" if first else "# read:"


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
            "outs = llm.generate(reqs, SamplingParams(temperature=0.0, max_tokens=256, stop_token_ids=stop), use_tqdm=False); "
            "fmt = normalize_readout_line if ro_mode else parse_reader_to_readout; "
            "pickle.dump([fmt(o.outputs[0].text) + '\\n' for o in outs], open(outp, 'wb'))"
        )
        subprocess.run([sys.executable, "-c", helper, reader_model, str(side), "1" if crop else "0", in_pkl, out_pkl],
                       check=True)
        return pickle.load(open(out_pkl, "rb"))

