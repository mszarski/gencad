"""Fine-tune Qwen3-VL to write CadQuery programs (CAD-Recode style) from renders and/or prompts, on DeepCAD (converted
by scripts/convert_deepcad.py) plus CAD-Recode's ~1M procedural programs (scripts/render_cad_recode.py renders).

Same model, inputs and recipe as train_vlm_cad.py (DeepCAD-token output); what changes is the target language and the
data. Each sample comes from DeepCAD with probability --deepcad_p (else CAD-Recode); DeepCAD samples draw an input mode
like train_vlm_cad.py (1 view / 4-view grid / + random-level prompt / prompt only), CAD-Recode samples have no prompts,
so they use the image modes only. Validation: --eval_n DeepCAD validation parts, generated code executed and scored by
volume IoU against the GT solid (scripts/cq_iou.py).

  python train_vlm_cq.py --data data --name vlm_cq_v1
  python train_vlm_cq.py --data data --predict results/vlm_cq_v1/model --uids_from results/baselines_vlm_final/preds.pkl \
      --out_preds results/vlm_cq_v1/test_preds.pkl          # then: jobs/launch.sh cqiou (PREDS=...)
"""
import argparse
import json
import math
import os
import pickle
import random
import time

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from mm.vlm_cad import (DRAWING_PROMPT, READOUT_ONLY_PROMPT, VLMCad, compose_views, dims_readout, load_drawing,
                        normalize_readout_line, revision_text, save_config)
from train_vlm_cad import Collate, load_views

IMAGE_MODES = ("view1", "view4")


class Samples(Dataset):
    """items: (image stem, code, uid with prompts or None[, fixed input]). A fixed input (views, prompt) comes from
    rejection sampling (--rft): the target program was the model's best answer to exactly that input."""

    def __init__(self, items, text_index, levels, mode_p):
        self.items, self.text_index, self.levels = items, text_index, levels
        self.modes, self.mode_p = list(mode_p), np.array(list(mode_p.values())) / sum(mode_p.values())

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        stem, code, uid = self.items[i][:3]
        if len(self.items[i]) > 4:                    # revision turn: input + attempt render (or its build error)
            (views, prompt), rev = self.items[i][3], self.items[i][4]
            image = compose_views([load_views("", stem, [v])[0] for v in views])
            if rev["attempt_stem"]:
                image = [image, compose_views([load_views("", rev["attempt_stem"], [v])[0] for v in views])]
            return image, revision_text(prompt, rev["attempt"], rev["error"], rev.get("features")), code
        if len(self.items[i]) > 3 and isinstance(self.items[i][3], dict):   # engineering drawing -> program or #read
            d = self.items[i][3]
            do_crop = random.random() < d.get("crop_p", 0.0)
            if d.get("readout_only"):
                return load_drawing(d["drawing"], d["side"], crop=do_crop), READOUT_ONLY_PROMPT, d["readout"]
            if d.get("readout"):                      # read the sheet first, then write the program
                code = d["readout"] + "\n" + code.lstrip("\r\n")
            return load_drawing(d["drawing"], d["side"], crop=do_crop), DRAWING_PROMPT, code
        if len(self.items[i]) > 3:
            views, prompt = self.items[i][3]
            return compose_views([load_views("", stem, [v])[0] for v in views]), prompt, code
        prompts = self.text_index.get(uid, {}) if uid else {}
        have = [lv for lv in self.levels if prompts.get(lv)]
        mode = self.modes[np.random.choice(len(self.modes), p=self.mode_p)]
        if "text" in mode and not have:
            mode = mode.split("+")[0] if "+" in mode else random.choice(IMAGE_MODES)
        prompt = prompts[random.choice(have)] if "text" in mode else None
        image = None
        if mode.startswith("view"):
            views = [0, 1, 2, 3] if mode.startswith("view4") else [random.randrange(4)]
            image = compose_views([load_views("", stem, [v])[0] for v in views])
        return image, prompt, code


def predict(vlm, uids, render_dir, text_index, modes, bs=32, max_new_tokens=1024, n_samples=0, temp=1.0):
    """Greedy-decode CadQuery text for each uid under each mode -> {mode: [code or None]}. With n_samples > 0, instead
    sample n_samples programs per uid at temperature temp -> {f"{mode}@s{k}": [code or None]} (candidates for
    scripts/select_render.py)."""
    if n_samples:
        out = {}
        for mode in modes:
            per = max(1, bs // n_samples)                  # uids per generate call; each repeated n_samples times
            res = [[None] * len(uids) for _ in range(n_samples)]
            for s in range(0, len(uids), per):
                part = _decode(vlm, uids[s: s + per], render_dir, text_index, [mode], per, max_new_tokens,
                               rep=(n_samples, temp))[mode]
                for j, codes in enumerate(part):
                    for k in range(n_samples):
                        res[k][s + j] = codes[k]
                if s % (per * 25) == 0:
                    print(f"[sample] {mode} {s}/{len(uids)}", flush=True)
            out.update({f"{mode}@s{k}": res[k] for k in range(n_samples)})
        return out
    return _decode(vlm, uids, render_dir, text_index, modes, bs, max_new_tokens)


def _decode(vlm, uids, render_dir, text_index, modes, bs, max_new_tokens, rep=None):
    out = {}
    for mode in modes:
        rows = []
        for s in range(0, len(uids), bs):
            chunk = uids[s: s + bs]
            images, prompts = [], []
            for u in chunk:
                p = text_index.get(u, {}).get("expert") if "expert" in mode else None
                stem = os.path.join(render_dir, u)
                if mode.startswith("view") and os.path.exists(f"{stem}_0.png"):
                    images.append(compose_views(load_views("", stem, range(int(mode[4])))))
                else:
                    images.append(None)
                    p = p if not mode.startswith("view") else None
                prompts.append(p)
            keep = [i for i, (im, p) in enumerate(zip(images, prompts)) if im is not None or p]
            n, kw = (rep[0], dict(do_sample=True, temperature=rep[1], top_p=1.0, top_k=0)) if rep else (1, {})
            row = [[None] * n if rep else None for _ in chunk]
            if keep:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=vlm.device.type == "cuda"):
                    _, texts = vlm.generate([images[i] for i in keep for _ in range(n)],
                                            [prompts[i] for i in keep for _ in range(n)],
                                            max_new_tokens=max_new_tokens, parse_deepcad=False, **kw)
                for j, i in enumerate(keep):
                    got = [t.strip() or None for t in texts[j * n: (j + 1) * n]]
                    row[i] = got if rep else got[0]
            rows += row
        out[mode] = rows
    return out


def iou_scores(codes, gt_vecs, workers=16, timeout=60):
    """Mean IoU (gt / own normalisation, %) and invalid rate of CadQuery code against GT DeepCAD programs."""
    from pebble import ProcessPool
    from scripts.cq_iou import score
    rows = []
    with ProcessPool(max_workers=workers) as pool:
        futs = [pool.schedule(score, args=((g, c, "cadquery"),), timeout=timeout) for g, c in zip(gt_vecs, codes)]
        for fu in futs:
            try:
                rows.append(fu.result())
            except Exception:  # noqa: BLE001
                rows.append({"valid": False, "gt": 0.0, "own": 0.0})
    rows = [r for r in rows if r is not None]
    return {"iou_gt": round(100 * float(np.mean([r["gt"] for r in rows])), 2),
            "iou_own": round(100 * float(np.mean([r["own"] for r in rows])), 2),
            "invalid": round(float(np.mean([not r["valid"] for r in rows])), 4), "n": len(rows)}


def gt_vec(data, u):
    with h5py.File(os.path.join(data, "cad_vec", u + ".h5"), "r") as f:
        return f["vec"][:].astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--name", default="vlm_cq")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--deepcad_cq", default="data/deepcad_cq.parquet")
    ap.add_argument("--recode", default="data/cad_recode.parquet")
    ap.add_argument("--recode_renders", default="data/recode_renders")
    ap.add_argument("--min_fidelity", type=float, default=0.95, help="drop DeepCAD conversions below this IoU")
    ap.add_argument("--deepcad_p", type=float, default=0.3, help="share of samples drawn from DeepCAD")
    ap.add_argument("--revision", nargs="*", default=None,
                    help="revision-turn data dirs (scripts/build_revision.py, scripts/sample_rich_rev.py)")
    ap.add_argument("--revision_p", type=float, default=0.15, help="share of samples drawn from --revision")
    ap.add_argument("--rev_keep_rich", type=float, default=None,
                    help="rich revision rows (with input_stem) whose attempt scores >= this keep the attempt as target "
                         "(own IoU >= 0.98 is rare on rich parts, so 'leave it' examples are scarce otherwise)")
    ap.add_argument("--rich", default=None, help="rich-feature shards dir (scripts/gen_rich_data.py: <dir>/<shard>/)")
    ap.add_argument("--rich_p", type=float, default=0.4, help="share of samples drawn from --rich")
    ap.add_argument("--rich_max_chars", type=int, default=3000)
    ap.add_argument("--teacher", default=None, help="teacher targets on real parts (scripts/build_teacher.py "
                    "teacher.parquet: stem, code); images only, like --rich")
    ap.add_argument("--teacher_p", type=float, default=0.2, help="share of samples drawn from --teacher")
    ap.add_argument("--drawings", nargs="*", default=[], help="dirs from scripts/make_drawing.py (drawings.parquet + "
                    "PNGs): engineering drawing -> the program that built it")
    ap.add_argument("--drawing_p", type=float, default=0.0, help="share of samples drawn from --drawings")
    ap.add_argument("--drawing_side", type=int, default=2048, help="longest side of drawing inputs in px")
    ap.add_argument("--readout", action="store_true", help="drawing targets start with a '# read: ...' line listing "
                    "the sheet's dimensions (needs drawings.parquet with a decimals column)")
    ap.add_argument("--mask_readout", action="store_true",
                    help="with --readout (writer SFT): keep '# read: ...\\n' as prefilled assistant context but mask "
                         "its tokens in labels so loss is computed only on the CadQuery program")
    ap.add_argument("--readout_only", action="store_true",
                    help="train a dedicated drawing-dimension reader: input sheet -> single '# read: ...' line only")
    ap.add_argument("--val_drawings", default=None, help="validation drawings dir (drawings.parquet + PNGs) for readout eval")
    ap.add_argument("--crop_drawings_p", type=float, default=None,
                    help="probability of cropping drawing borders during training (default: 0.8 for --readout_only, else 0.0)")
    ap.add_argument("--rft", default=None, help="rejection-sampling targets (scripts/build_rft.py parquet)")
    ap.add_argument("--rft_p", type=float, default=0.5, help="share of samples drawn from --rft (rest as before)")
    ap.add_argument("--levels", nargs="*", default=["abstract", "beginner", "intermediate", "expert", "description"])
    ap.add_argument("--mode_p", default="view1=0.3,view4=0.25,view1+text=0.15,view4+text=0.15,text=0.15")
    ap.add_argument("--max_code_chars", type=int, default=2500)
    ap.add_argument("--grid_side", type=int, default=None, help="multi-view grid side (896 = full-res views); "
                    "default: the init model's setting")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--eval_n", type=int, default=256)
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--predict", default=None, help="model dir: only write test predictions")
    ap.add_argument("--uids_from", default=None)
    ap.add_argument("--out_preds", default=None)
    ap.add_argument("--predict_modes", nargs="*", default=["view1", "view4", "view1+expert", "expert"])
    ap.add_argument("--n_samples", type=int, default=0, help="with --predict: sample this many programs per part")
    ap.add_argument("--temp", type=float, default=0.8, help="sampling temperature for --n_samples")
    ap.add_argument("--predict_prefix", default="vlm_cq", help="method name prefix in the predictions file")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.readout_only:
        a.readout = True
        if a.drawing_p <= 0:
            a.drawing_p = 1.0
    if a.crop_drawings_p is None:
        a.crop_drawings_p = 0.8 if a.readout_only else 0.0
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    render_dir = os.path.join(a.data, "renders")
    ti_path = os.path.join(a.data, "text_index.json")
    text_index = json.load(open(ti_path)) if os.path.exists(ti_path) else {}

    if a.predict:                                     # test-set predictions for scripts/cq_iou.py
        with open(a.uids_from, "rb") as f:
            P = pickle.load(f)
        vlm = VLMCad.from_pretrained(a.predict, dtype=torch.bfloat16)
        vlm.model.to(a.device).eval()
        preds = predict(vlm, P["uids"], render_dir, text_index, a.predict_modes, bs=64, n_samples=a.n_samples,
                        temp=a.temp)
        os.makedirs(os.path.dirname(a.out_preds) or ".", exist_ok=True)
        with open(a.out_preds, "wb") as f:
            pickle.dump({"uids": P["uids"], "dup": P["dup"], "kind": "cadquery",
                         "preds": {f"{a.predict_prefix}:{m}": v for m, v in preds.items()}}, f)
        print(f"[done] {a.out_preds}")
        return

    if a.drawings and a.drawing_p <= 0:
        raise ValueError("--drawings specified with --drawing_p <= 0; pass e.g. --drawing_p 0.7")

    out = os.path.join(a.out_dir, a.name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)

    # --- DeepCAD: converted programs with a faithful conversion and a render, deduplicated by code
    items_dc, val_uids, val_gt = [], [], []
    status_path = os.path.join(render_dir, "status.json")
    if os.path.exists(a.deepcad_cq) and os.path.exists(status_path):
        dc = pd.read_parquet(a.deepcad_cq)
        with open(status_path) as f:
            rendered = {u for u, st in json.load(f).items() if st in ("ok", "skip")}
        dc = dc[dc.ok & (dc.iou >= a.min_fidelity) & (dc.iou <= 1.001) & dc.uid.isin(rendered)
                & (dc.code.str.len() <= a.max_code_chars)]
        tr_dc = dc[dc.split == "train"].drop_duplicates("code")
        val = dc[dc.split == "validation"]
        if text_index:
            val = val[val.uid.map(lambda u: bool(text_index.get(u, {}).get("expert")))]
        val = val.head(a.eval_n)
        items_dc = [(os.path.join(render_dir, u), c, u) for u, c in zip(tr_dc.uid, tr_dc.code)][: a.max_items]
        val_uids = [u for u in val.uid if os.path.exists(os.path.join(a.data, "cad_vec", u + ".h5"))]
        val_gt = [gt_vec(a.data, u) for u in val_uids]
    # --- CAD-Recode: programs that rendered
    items_rc = []
    if os.path.exists(a.recode) and os.path.isdir(a.recode_renders):
        rc = pd.read_parquet(a.recode)
        status = {}
        for fn in os.listdir(a.recode_renders):
            if fn.startswith("status_") and fn.endswith(".json"):
                with open(os.path.join(a.recode_renders, fn)) as f:
                    status.update(json.load(f))
        rc = rc[(rc.split == "train") & rc.path.map(lambda p: status.get(p) in ("ok", "skip"))
                & (rc.code.str.len() <= a.max_code_chars)]
        items_rc = [(os.path.join(a.recode_renders, p[:-3]), c, None) for p, c in zip(rc.path, rc.code)][: a.max_items]
    items_rft = []
    if a.rft:
        rf = pd.read_parquet(a.rft)
        items_rft = [(os.path.join(render_dir, u), c, u, (list(map(int, json.loads(v))), p if p else None))
                     for u, c, v, p in zip(rf.uid, rf.code, rf.views, rf.prompt)]
    items_rich = []
    if a.rich:
        for sh in sorted(os.listdir(a.rich)):
            pq = os.path.join(a.rich, sh, "parts.parquet")
            if os.path.exists(pq):
                df = pd.read_parquet(pq)
                df = df[df.code.str.len() <= a.rich_max_chars]
                items_rich += [(os.path.join(a.rich, sh, "renders", u), c, None) for u, c in zip(df.uid, df.code)]
        items_rich = items_rich[: a.max_items] if a.max_items else items_rich
        print(f"[data] rich parts {len(items_rich)} from {a.rich}, share {a.rich_p}", flush=True)
    items_teacher = []
    if a.teacher:
        tp = pd.read_parquet(a.teacher)
        tp = tp[tp.code.str.len() <= a.rich_max_chars]
        items_teacher = [(st, c, None) for st, c in zip(tp.stem, tp.code)]
        print(f"[data] teacher targets {len(items_teacher)} from {a.teacher}, share {a.teacher_p}", flush=True)
    items_draw, w_draw_raw = [], []
    draw_groups = []
    for d in a.drawings:
        dp = pd.read_parquet(os.path.join(d, "drawings.parquet"))
        if not a.readout_only:
            dp = dp[dp.code.str.len() <= a.rich_max_chars]
        ro = ([dims_readout(x, int(k)) for x, k in zip(dp.dims, dp.decimals)] if a.readout and "decimals" in dp
              else [None] * len(dp))
        bn = os.path.basename(os.path.normpath(d)).lower()
        grp = "real" if "real" in bn else ("gen" if ("gen" in bn or "sheet" in bn) else "recode")
        chunk = [(None, c, None, {"drawing": os.path.join(d, f), "side": a.drawing_side, "readout": r,
                                  "readout_only": a.readout_only, "crop_p": a.crop_drawings_p})
                 for c, f, r in zip(dp.code, dp.png, ro) if (not a.readout_only or r)]
        items_draw += chunk
        draw_groups += [grp] * len(chunk)
    if items_draw:
        if a.readout_only:
            target_sh = {"recode": 0.35, "gen": 0.40, "real": 0.25}
            cnts = {g: draw_groups.count(g) for g in ("recode", "gen", "real")}
            active = {g: target_sh[g] for g, n in cnts.items() if n > 0}
            tot_sh = sum(active.values()) or 1.0
            w_draw_raw = [active[g] / tot_sh / cnts[g] for g in draw_groups]
            print(f"[data] readout_only drawings {len(items_draw)} ({cnts}) from {a.drawings}", flush=True)
        else:
            w_draw_raw = [1.0 / len(items_draw)] * len(items_draw)
            print(f"[data] drawings {len(items_draw)} from {a.drawings}, share {a.drawing_p}", flush=True)

    val_draw_items = []
    if a.val_drawings and os.path.exists(os.path.join(a.val_drawings, "drawings.parquet")):
        vdp = pd.read_parquet(os.path.join(a.val_drawings, "drawings.parquet")).head(a.eval_n)
        val_draw_items = [(os.path.join(a.val_drawings, f), dims_readout(x, int(k)))
                          for f, x, k in zip(vdp.png, vdp.dims, vdp.decimals)]
        print(f"[data] val_drawings {len(val_draw_items)} from {a.val_drawings}", flush=True)
    items_rev, w_rev = [], []
    if a.revision:
        rv = pd.concat([pd.read_parquet(os.path.join(d, "revision.parquet")).assign(root=d) for d in a.revision],
                       ignore_index=True)
        rv = rv[rv.target.str.len() <= a.max_code_chars]
        if "input_stem" not in rv:
            rv["input_stem"] = None
        if a.rev_keep_rich is not None:
            hit = rv.input_stem.notna() & (rv.attempt_iou >= a.rev_keep_rich) & (rv.kind != "keep")
            rv.loc[hit, "target"], rv.loc[hit, "kind"] = rv.loc[hit, "attempt"], "keep"
            print(f"[data] rich revision rows relabelled keep (attempt >= {a.rev_keep_rich}): {int(hit.sum())}",
                  flush=True)
        rv["k2"] = rv.kind.map(lambda k: "keep" if k == "keep" else "fix")
        n_kind = rv.k2.value_counts().to_dict()
        n_root_kind = rv.groupby(["root", "k2"]).size().to_dict()
        for row in rv.itertuples():
            rev = {"attempt": row.attempt, "error": row.error if isinstance(row.error, str) else None,
                   "features": getattr(row, "features", None) if isinstance(getattr(row, "features", None), str)
                   else None,
                   "attempt_stem": os.path.join(row.root, row.attempt_stem) if isinstance(row.attempt_stem, str)
                   else None}
            stem = row.input_stem if isinstance(row.input_stem, str) else os.path.join(render_dir, row.uid)
            items_rev.append((stem, row.target, row.uid, (list(map(int, json.loads(row.views))), row.prompt or None),
                              rev))
            w_rev.append(1.0 / n_root_kind[(row.root, row.k2)])   # each dir equal; keep : fix = 1 : 1 within a dir
        w_rev = np.array(w_rev) / sum(w_rev)
        print(f"[data] revision examples {len(items_rev)} ({n_kind}) from {a.revision}, share {a.revision_p}",
              flush=True)
    p_rft = a.rft_p if items_rft else 0.0
    p_rich = a.rich_p if items_rich else 0.0
    p_teacher = a.teacher_p if items_teacher else 0.0
    p_rev = a.revision_p if items_rev else 0.0
    p_draw = a.drawing_p if items_draw else 0.0
    rest = 1.0 - p_rft - p_rich - p_teacher - p_rev - p_draw
    if rest < -1e-6:
        raise ValueError(f"Sampling shares exceed 1.0 (sum={1.0 - rest:.3f}); adjust --rft_p/--rich_p/--teacher_p/--revision_p/--drawing_p")
    rest = max(0.0, rest)
    dc_share = a.deepcad_p if (items_dc and items_rc) else (1.0 if items_dc else 0.0)
    rc_share = (1.0 - a.deepcad_p) if (items_dc and items_rc) else (1.0 if items_rc else 0.0)
    items = items_dc + items_rc + items_rft + items_rich + items_teacher + items_rev + items_draw
    if not items:
        raise ValueError("No training items loaded from any source.")
    w = np.concatenate([np.full(len(items_dc), rest * dc_share / max(len(items_dc), 1)),
                        np.full(len(items_rc), rest * rc_share / max(len(items_rc), 1)),
                        np.full(len(items_rft), p_rft / max(len(items_rft), 1)),
                        np.full(len(items_rich), p_rich / max(len(items_rich), 1)),
                        np.full(len(items_teacher), p_teacher / max(len(items_teacher), 1)),
                        p_rev * np.asarray(w_rev, float),
                        p_draw * np.asarray(w_draw_raw, float)])
    if w.sum() <= 0:
        w = np.ones(len(items), dtype=float)
    w = w / w.sum()
    if items_rft:
        print(f"[data] rft targets {len(items_rft)} from {a.rft}, share {p_rft}", flush=True)
    print(f"[data] deepcad train {len(items_dc)}, cad-recode {len(items_rc)}, val {len(val_uids)}; deepcad share {dc_share}", flush=True)
    mode_p = {k: float(v) for k, v in (kv.split("=") for kv in a.mode_p.split(","))}

    vlm = VLMCad.from_pretrained(a.model, dtype=torch.float32)
    if a.grid_side:
        vlm.set_grid_side(a.grid_side)
    if items_draw:
        vlm.set_drawing_side(a.drawing_side)
    print(f"[data] view grid {__import__('mm.vlm_cad', fromlist=['GRID_SIDE']).GRID_SIDE} px", flush=True)
    vlm.model.to(a.device)
    vlm.model.config.use_cache = False
    vlm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for name, its in [("deepcad", items_dc), ("cad-recode", items_rc)]:
        n_tok = [len(vlm.tok(c)["input_ids"]) for _, c, _ in its[:2000]]
        if n_tok:
            print(f"[data] {name} code tokens: mean {np.mean(n_tok):.0f}, p95 {np.percentile(n_tok, 95):.0f}, "
                  f"max {max(n_tok)}", flush=True)
    params = [p for p in vlm.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95), fused=a.device.startswith("cuda"))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    amp = a.device.startswith("cuda")
    log = open(os.path.join(out, "log.jsonl"), "a")
    best_ro = [-1.0]

    def _ro_nums(s):
        import re
        return [float(m) for m in re.findall(r"(?<![0-9.])\d+(?:\.\d+)?(?![0-9.xX])", s)]

    def _ro_size_str(s):
        for seg in s.replace("# read:", "").split(";"):
            seg = seg.strip()
            if seg.startswith("size "):
                return seg[5:].strip()
        return ""

    def evaluate_readout(step):
        if not val_draw_items:
            return None
        if amp:
            torch.cuda.empty_cache()
        vlm.model.eval()
        vlm.model.gradient_checkpointing_disable()
        vlm.model.config.use_cache = True
        t0 = time.time()
        preds = []
        vbs = 8
        for s in range(0, len(val_draw_items), vbs):
            chunk = val_draw_items[s: s + vbs]
            ims = [load_drawing(p, a.drawing_side, crop=True) for p, _ in chunk]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                _, txts = vlm.generate(ims, [READOUT_ONLY_PROMPT] * len(ims), max_new_tokens=192, parse_deepcad=False)
            preds.extend(normalize_readout_line(t) for t in txts)
        f1s, precs, recs, exact_ln, size_ex = [], [], [], [], []
        for pr, (_, gt) in zip(preds, val_draw_items):
            exact_ln.append(float(pr == gt))
            size_ex.append(float(bool(_ro_size_str(gt)) and _ro_size_str(pr) == _ro_size_str(gt)))
            gn, pn = _ro_nums(gt), _ro_nums(pr)
            used = [False] * len(pn)
            hit = 0
            for g in gn:
                for j, p in enumerate(pn):
                    if not used[j] and abs(p - g) <= max(0.01 * abs(g), 0.05):
                        used[j] = True
                        hit += 1
                        break
            rc = hit / max(len(gn), 1)
            pc = hit / max(len(pn), 1)
            recs.append(rc)
            precs.append(pc)
            f1s.append(2 * pc * rc / max(pc + rc, 1e-9))
        sc = 0.6 * float(np.mean(size_ex)) + 0.4 * float(np.mean(f1s))
        is_best = sc >= best_ro[0]
        if is_best:
            best_ro[0] = sc
        rec = {"step": step, "read_f1": round(100 * float(np.mean(f1s)), 2),
               "read_recall": round(100 * float(np.mean(recs)), 2),
               "read_prec": round(100 * float(np.mean(precs)), 2),
               "size_exact": round(100 * float(np.mean(size_ex)), 2),
               "exact_line": round(100 * float(np.mean(exact_ln)), 2),
               "best": is_best, "eval_sec": round(time.time() - t0, 1)}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        with open(os.path.join(out, f"val_readout_{step}.json"), "w") as f:
            json.dump([{"gt": gt, "pred": pr} for pr, (_, gt) in zip(preds[:25], val_draw_items[:25])], f, indent=1)
        vlm.model.config.use_cache = False
        vlm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        vlm.model.train()
        if amp:
            torch.cuda.empty_cache()
        return is_best

    def evaluate(step):
        if not val_uids:
            return
        vlm.model.eval()
        vlm.model.gradient_checkpointing_disable()
        vlm.model.config.use_cache = True
        t0 = time.time()
        preds = predict(vlm, val_uids, render_dir, text_index, ["view1", "view4", "view1+expert"])
        rec = {"step": step}
        for k, codes in preds.items():
            rec[k] = iou_scores(codes, val_gt)
        rec["eval_sec"] = round(time.time() - t0)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        with open(os.path.join(out, f"val_samples_{step}.json"), "w") as f:
            json.dump({k: v[:20] for k, v in preds.items()}, f, indent=1)
        vlm.model.config.use_cache = False
        vlm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        vlm.model.train()

    def save(step):
        sd = {k: v.to(torch.bfloat16) for k, v in vlm.model.state_dict().items()}
        vlm.model.save_pretrained(os.path.join(out, "model"), state_dict=sd, safe_serialization=True)
        vlm.processor.save_pretrained(os.path.join(out, "model"))
        save_config(os.path.join(out, "model"), extra={"readout_only": True} if a.readout_only else None)
        with open(os.path.join(out, "model", "step.json"), "w") as f:
            json.dump({"step": step, "args": vars(a)}, f)

    def _seed_worker(_):
        s = torch.initial_seed() % 2**32
        np.random.seed(s)
        random.seed(s)

    ds = Samples(items, text_index, a.levels, mode_p)
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=a.steps * a.bs * a.accum,
                                    replacement=True)
    loader = DataLoader(ds, batch_size=a.bs, sampler=sampler, num_workers=a.workers, drop_last=True,
                        collate_fn=Collate(vlm.processor, mask_readout=a.mask_readout and not a.readout_only),
                        pin_memory=True, persistent_workers=a.workers > 0, worker_init_fn=_seed_worker)
    vlm.model.train()
    step, micro, t0, acc_loss = 0, 0, time.time(), 0.0
    for enc in loader:
        enc = enc.to(a.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = vlm.model(**enc).loss / a.accum
        loss.backward()
        acc_loss += loss.item()
        micro += 1
        if micro % a.accum:
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 50 == 0:
            rec = {"step": step, "loss": round(acc_loss / 50, 5), "lr": sched.get_last_lr()[0],
                   "sec": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            acc_loss = 0.0
        if step % a.eval_every == 0 or step == a.steps:
            if a.readout_only and val_draw_items:
                if evaluate_readout(step):
                    save(step)
            else:
                save(step)
                evaluate(step)
                if a.readout_only:
                    evaluate_readout(step)
        if step >= a.steps:
            break
    print(f"[done] {out}/model", flush=True)


if __name__ == "__main__":
    main()
