"""Regression tests for all audit fixes across VLM CadQuery, rendering, pickers, scaling, SolidCraft, and drawings."""
import base64
import io
import os
import pickle
import random
import subprocess
import sys
import tempfile

import cadquery as cq
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_standalone_near_and_run_cadquery():
    from mm.cad_helpers import make_standalone
    from mm.cadquery_io import run_cadquery

    code = (
        "import cadquery as cq\n"
        "r = cq.Workplane('XY').box(100, 60, 20).edges(near((50, 30, 0), (-50, 30, 0))).fillet(5)\n"
    )
    sa = make_standalone(code)
    assert "def near(" in sa
    # Must execute cleanly in a vanilla Python namespace without mm
    ns = {"__builtins__": __builtins__}
    exec(sa, ns)
    assert ns["r"].val().isValid()

    # Dangling 2D sketch on top of workplane stack must be rejected by run_cadquery
    dangling = "import cadquery as cq\nr = cq.Workplane('XY').box(40, 40, 10).faces('>Z').workplane().rect(10, 10)"
    assert run_cadquery(dangling) is None


def test_vlm_cad_decoupled_readout_and_crop():
    from mm.vlm_cad import crop_drawing_sheet, dims_readout, pixel_bounds

    # Missing X overall dimension must keep explicit axis labels (`y 80.0, z 25.0`), and note_radius matches `:g`
    dims = [
        {"kind": "overall", "axis": "y", "value": 80.0},
        {"kind": "overall", "axis": "z", "value": 25.0},
        {"kind": "note_radius", "value": 2.5},
    ]
    ro = dims_readout(dims, decimals=2)
    assert "size y 80.00, z 25.00" in ro
    assert "r all 2.5" in ro and "2.50" not in ro

    # Pixel bounds should allow full 2048^2 sheets without 0.72 truncation
    lo, hi = pixel_bounds(2048)
    assert lo == 448 * 448 and hi == 2048 * 2048

    # Drawing sheet crop trims white margin around central ink
    sheet = Image.new("RGB", (1000, 700), (255, 255, 255))
    for x in range(300, 600):
        for y in range(200, 450):
            sheet.putpixel((x, y), (30, 30, 30))
    cropped = crop_drawing_sheet(sheet)
    assert cropped.width < 500 and cropped.height < 400


def test_scale_program_fixes():
    from mm.cadquery_io import run_cadquery
    from scripts.scale_program import scale_and_check

    # Top-level variables, multiplication `0.5 * 40`, `2 * R`, and positional `makeCylinder(..., Vector(0,1,0))`
    code = (
        "import cadquery as cq\n"
        "L = 100\n"
        "R = 8\n"
        "cyl = cq.Solid.makeCylinder(R, 40, cq.Vector(0, -20, 0), cq.Vector(0, 1, 0))\n"
        "r = cq.Workplane('XY').box(L, 2 * R + 40, 0.5 * 40).cut(cq.Workplane('XY').add(cyl))\n"
    )
    scaled = scale_and_check(code, 2.5)
    assert scaled is not None
    s0, s1 = run_cadquery(code), run_cadquery(scaled)
    assert np.isclose(s1.BoundingBox().xlen, 2.5 * s0.BoundingBox().xlen, rtol=1e-3)
    assert np.isclose(s1.Volume(), (2.5 ** 3) * s0.Volume(), rtol=1e-2)


def test_render_matched_and_gt_free_pickers():
    from mm.cadquery_io import iou, normalise, run_cadquery
    from scripts.orient_fix import work as orient_work
    from scripts.render_views import DIRS, render, render_matched, tessellate_cq
    from scripts.revise_guard import agreement

    # Filleted, holed part: exact GT candidate must beat featureless plain block on render agreement!
    filleted = (
        "import cadquery as cq\n"
        "r = cq.Workplane('XY').box(100, 60, 30).edges('|Z').fillet(10).faces('>Z').workplane().hole(24)"
    )
    plain = "import cadquery as cq\nr = cq.Workplane('XY').box(100, 60, 30)"
    with tempfile.TemporaryDirectory() as tmp:
        stem = os.path.join(tmp, "part")
        tris, fid = tessellate_cq(run_cadquery(filleted))
        for k, d in enumerate(DIRS):
            render(tris, fid, d, size=448).save(f"{stem}_{k}.png")
            # render_matched at 128 must have 0.0 difference with downsampled 448 render
            ref = np.asarray(Image.open(f"{stem}_{k}.png").convert("L").resize((128, 128), Image.BILINEAR), np.float32)
            cand = np.asarray(render_matched(tris, fid, d, size=128), np.float32)
            assert np.abs(cand - ref).max() == 0.0

        ag_true = agreement((filleted, stem, [0, 1, 2, 3], 128))
        ag_plain = agreement((plain, stem, [0, 1, 2, 3], 128))
        assert ag_true == 0.0 and ag_true > ag_plain + 0.5

        # Off-origin rotated part: orient_fix should rotate around bbox center and recover orientation without losing center
        off_rot = (
            "import cadquery as cq\n"
            "r = cq.Workplane('XY').box(100, 60, 30).edges('|Z').fillet(10).faces('>Z').workplane().hole(24)"
            ".rotate((0,0,0),(1,0,0),90).translate((200, -150, 80))"
        )
        fixed_code, best = orient_work((off_rot, stem, [0, 1, 2, 3], 128, 0.5))
        assert best != 0
        sh_fixed = run_cadquery(fixed_code)
        assert sh_fixed is not None
        bb = sh_fixed.BoundingBox()
        assert np.allclose([(bb.xmin + bb.xmax) / 2, (bb.ymin + bb.ymax) / 2, (bb.zmin + bb.zmax) / 2],
                           [200, -150, 80], atol=1.0)
        assert iou(normalise(run_cadquery(filleted)), normalise(sh_fixed)) > 0.99

        # pick_render and revise_guard CLI without --rows (GT-free mode)
        p_path = os.path.join(tmp, "preds.pkl")
        pickle.dump({"uids": ["u0"], "stems": [stem], "mode": "view4",
                     "preds": {"g": [plain], "s1": [filleted]}}, open(p_path, "wb"))
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts/pick_render.py"),
                            "--preds", p_path, "--out", os.path.join(tmp, "pick.json"), "--workers", "1"],
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0
        picked = pickle.load(open(os.path.join(tmp, "pick_preds.pkl"), "rb"))
        assert picked["preds"]["pick2"][0] == filleted


def test_build_feature_edits_cutblind_and_sketch_fillet():
    from mm.cadquery_io import run_cadquery
    from scripts.build_feature_edits import candidates

    # Comment with apostrophe + 2D sketch fillet + 3D cutBlind
    code = (
        "import cadquery as cq\n"
        "# don't break on apostrophes\n"
        "w0 = cq.Workplane('XY').sketch().rect(100, 60).vertices().fillet(8).finalize().extrude(20)\n"
        "r = w0.faces('>Z').workplane().rect(30, 20).cutBlind(-8)\n"
    )
    cands = candidates(code)
    # 2D sketch fillet must NOT be treated as a 3D fillet candidate; cutBlind must strip `.faces...>Z...rect...cutBlind`
    assert all(k != "fillet" for k, _, _ in cands)
    hole_cands = [(s, e) for k, s, e in cands if k == "hole"]
    assert len(hole_cands) == 1
    s, e = hole_cands[0]
    ablated = code[:s] + code[e:]
    sh = run_cadquery(ablated)
    assert sh is not None and sh.Volume() > run_cadquery(code).Volume()


def test_to_solidcraft_shell_enclosure():
    from datagen.families import enclosure
    from scripts.to_solidcraft import convert

    code = enclosure.generate(random.Random(3))
    shape, cmds, _ = convert(code)
    assert shape is not None and any(c["command"] == "solid.shell" for c in cmds)


def test_aligned_iou_and_rigid_camera_variants():
    from scripts.aligned_iou import work as aligned_work
    from scripts.render_variants import random_rot_matrix
    from scripts.render_views import DIRS

    gt = "import cadquery as cq\nr = cq.Workplane('XY').box(100, 50, 20)"
    rot30 = "import cadquery as cq\nr = cq.Workplane('XY').box(100, 50, 20).rotate((0,0,0),(0,0,1),30)"
    res = aligned_work((gt, rot30))
    assert res["aligned"] > 0.98 and res["aligned"] > res["own"] + 0.15

    # Rigid camera rig rotation preserves pairwise angles between all 4 views
    rng = np.random.default_rng(42)
    R = random_rot_matrix(25.0, rng)
    D0 = DIRS / np.linalg.norm(DIRS, axis=1, keepdims=True)
    D1 = (DIRS @ R.T) / np.linalg.norm(DIRS @ R.T, axis=1, keepdims=True)
    assert np.allclose(D0 @ D0.T, D1 @ D1.T, atol=1e-6)


def test_probe_dims_and_claude_grid_resolution():
    from scripts.claude_baseline import extract_code, grid_png
    from scripts.probe_dims import numbers, score

    assert numbers("4X Ø6.0 : bolt holes\nOverall width : 120.5") == [6.0, 120.5]
    assert numbers("import cadquery as cq\nw0=cq.Workplane('XY',origin=(0,0,-10))") == []
    h, t, p = score([20.0, 100.0], [20.0, 100.0])
    assert h == 2 and t == 2 and p == 2
    assert extract_code("Here is code:\n```py\nimport cadquery as cq\nr = 1\n```") == "import cadquery as cq\nr = 1"

    with tempfile.TemporaryDirectory() as tmp:
        stem = os.path.join(tmp, "v")
        for k in range(4):
            Image.new("RGB", (448, 448), (200, 200, 200)).save(f"{stem}_{k}.png")
        b64 = grid_png(stem, "view4")
        im = Image.open(io.BytesIO(base64.b64decode(b64)))
        assert im.size == (896, 896)


def test_features_no_tmp_leak():
    from mm.features import recognise

    before = set(os.listdir(tempfile.gettempdir()))
    sh = cq.Workplane("XY").box(40, 40, 15).faces(">Z").workplane().hole(10).val()
    res = recognise(sh)
    after = set(os.listdir(tempfile.gettempdir()))
    assert res is not None and any(f["family"] == "holes" for f in res[1])
    assert after - before == set()


def test_spec_check_and_harmonic_picker():
    from scripts.bon_drawings import pick

    ro = "# read: size 100.0 x 60.0 x 12.0; dia 4x 6.0; r 5.0; from edge x 15.0, y 12.0\n"
    no_holes = ro + "import cadquery as cq\nr = cq.Workplane('XY').box(100, 60, 12).edges('|Z').fillet(5)"
    exact = (ro + "import cadquery as cq\n"
             "r = cq.Workplane('XY').box(100, 60, 12).edges('|Z').fillet(5)"
             ".faces('>Z').workplane().rect(70, 36, forConstruction=True).vertices().hole(6)")
    # Two plain-slab candidates have high mutual volume IoU (~1.0), but harmonic(consensus, spec) picks `exact` (index 2)!
    info = pick((None, [no_holes, no_holes, exact], "harmonic"))
    assert info["pick"] == 2
    info_sp = pick((None, [no_holes, exact], "spec"))
    assert info_sp["pick"] == 1


def test_hlr_check_and_faint_stroke_norm():
    from mm.hlr_check import chamfer_f1, hlr_canvas
    from mm.vlm_cad import load_drawing, normalize_readout_line

    # Upright L-bracket (+Z flange at +X) vs upside-down (-Z flange at +X): identical bbox & spec, opposite HLR iso!
    upright = cq.Workplane("XY").box(80, 50, 10).union(cq.Workplane("XY").transformed(offset=(35, 0, 25)).box(10, 50, 60)).val()
    flipped = cq.Workplane("XY").box(80, 50, 10).union(cq.Workplane("XY").transformed(offset=(35, 0, -25)).box(10, 50, 60)).val()
    c_up = hlr_canvas(upright, (1.0, -1.0, 1.0), (0.0, 0.0, 1.0))
    c_fl = hlr_canvas(flipped, (1.0, -1.0, 1.0), (0.0, 0.0, 1.0))
    assert c_up is not None and c_fl is not None
    assert chamfer_f1(c_up, c_up) > 0.99
    assert chamfer_f1(c_up, c_fl) < 0.75

    # Faint grey strokes (230/255) are darkened while pure black SolidCraft strokes (0/255) remain untouched
    faint = Image.new("RGB", (400, 300), (255, 255, 255))
    arr = np.asarray(faint).copy()
    arr[80:220, 100:102] = 230
    arr[80:82, 100:300] = 230
    out_faint = np.asarray(load_drawing(Image.fromarray(arr), side=300, crop=False).convert("L"))
    assert out_faint.min() < 120

    assert normalize_readout_line("# read: size 50 x 50 x 10; dia 2x 3.0, 2x 3.0, 2x 3.0, 2x 3.0, 2x 3.") == (
        "# read: size 50 x 50 x 10; dia 2x 3.0, 2x 3.0, 2x 3.0"
    )


def test_style_v5_chain_and_sheet_readout():
    from mm.spec_check import parse_readout, spec_score
    from mm.vlm_cad import dims_readout

    dims = [
        {"kind": "chain_overall", "axis": "x", "value": 107.8, "segments": [40.95, 25.9, 40.95]},
        {"kind": "overall", "axis": "y", "value": 50.4},
        {"kind": "overall", "axis": "z", "value": 113.6},
        {"kind": "sheet_metal", "thickness": 3.3, "bends": [-90.0, 90.0], "bend_radius": 4.9},
    ]
    ro = dims_readout(dims, decimals=2)
    assert ro.startswith("# read: chain x 40.95+25.90+40.95; size 107.80 x 50.40 x 113.60; sheet t 3.3, bends -90 90, r 4.9")
    sp = parse_readout(ro)
    assert sp["overall_xyz"] == (107.8, 50.4, 113.6)
    assert ("x", 40.95) in sp["levels"] and ("x", 66.85) in sp["levels"]
    assert 4.9 in sp["radii"]

    # Also verify chain sum populates overall_axes even if explicit size is absent
    sp_no_sz = parse_readout("# read: chain x 40.0+60.0; dia 2x 6.0")
    assert sp_no_sz["overall_axes"]["x"] == 100.0
    sh = cq.Workplane("XY").box(100, 50, 12).faces(">Z").workplane().pushPoints([(-25, 0), (25, 0)]).hole(6).val()
    assert spec_score(sh, "# read: chain x 40.0+60.0; dia 2x 6.0")["size"] > 0.99


def test_encode_batch_mask_readout():
    import torch
    from mm.vlm_cad import encode_batch

    class _CharTok:
        eos_token = "\x03"

        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]

        def decode(self, ids):
            return "".join(chr(i) for i in ids if i >= 0)

        def __call__(self, s, add_special_tokens=False):
            return {"input_ids": self.encode(s)}

    class _DummyProc:
        tokenizer = _CharTok()

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"

        def __call__(self, text, images=None, return_tensors="pt", padding=True):
            rows = [[ord(c) for c in s] for s in text]
            mx = max(len(r) for r in rows)
            ids = [[0] * (mx - len(r)) + r for r in rows]
            mask = [[0] * (mx - len(r)) + [1] * len(r) for r in rows]
            return {"input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.tensor(mask, dtype=torch.long)}

    proc = _DummyProc()
    t_draw = "# read: chain x 40.0+60.0; size 100.0 x 50.0 x 12.0\nimport cadquery as cq\nr = 1"
    t_empty_ro = "# read:\nimport cadquery as cq\nr = 2"
    t_render = "import cadquery as cq\nr = 3"

    enc_masked = encode_batch(proc, [None, None, None], ["p1", "p2", "p3"],
                              [t_draw, t_empty_ro, t_render], mask_readout=True)
    for k, expected in enumerate(["import cadquery as cq\nr = 1\x03",
                                  "import cadquery as cq\nr = 2\x03",
                                  "import cadquery as cq\nr = 3\x03"]):
        unmasked = [i for i in enc_masked["labels"][k].tolist() if i != -100]
        assert proc.tokenizer.decode(unmasked) == expected

    enc_unmasked = encode_batch(proc, [None], ["p1"], [t_draw], mask_readout=False)
    unmasked0 = [i for i in enc_unmasked["labels"][0].tolist() if i != -100]
    assert proc.tokenizer.decode(unmasked0) == t_draw + "\x03"


def test_caveling_opt4plus_nvfp4_mxfp8_roundtrip():
    """Verify closed-form NVFP4 & MXFP8 expert quantizers + deinterleave_gate_up match transformers Inkling2LoopDequantizeExperts."""
    import torch
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave
    from scripts.gate_caveling_opt4plus import (
        deinterleave_gate_up,
        quantize_mxfp8_experts,
        quantize_nvfp4_experts,
    )

    torch.manual_seed(42)
    deq = Inkling2LoopDequantizeExperts()
    inter = Interleave(dim=1)
    denom = torch.tensor([2688.0], dtype=torch.float32)

    # 1. Interleave / deinterleave exact inverse
    gu = torch.randn(4, 64, 64, dtype=torch.float32)
    w13 = deinterleave_gate_up(gu)
    gu_rec = inter.convert({"w13": w13}, ["w13"], ["gate_up_proj"])["gate_up_proj"]
    assert torch.equal(gu, gu_rec)

    # 2. NVFP4 round-trip + idempotence
    pw, ps, pa, pd_ = quantize_nvfp4_experts(w13, denom, chunk_experts=2)
    src = ["w", "s", "a", "d"]
    w13_deq = deq.convert({"w": pw, "s": ps, "a": pa, "d": pd_}, src, ["out"])["out"].float()
    cos_nv = torch.nn.functional.cosine_similarity(w13.flatten(), w13_deq.flatten(), dim=0).item()
    assert cos_nv > 0.99
    pw2, ps2, pa2, pd2 = quantize_nvfp4_experts(w13_deq, denom, chunk_experts=2)
    w13_deq2 = deq.convert({"w": pw2, "s": ps2, "a": pa2, "d": pd2}, src, ["out"])["out"].float()
    assert torch.nn.functional.cosine_similarity(w13_deq.flatten(), w13_deq2.flatten(), dim=0).item() > 0.9999
    assert (w13_deq - w13_deq2).abs().max().item() <= 0.03125  # <= 2 bf16 ULPs from deq output cast

    # 3. MXFP8 round-trip + idempotence
    qm, sm = quantize_mxfp8_experts(w13, chunk_experts=2)
    w13_mx = deq.convert({"w": qm, "s": sm}, ["w", "s", "a", "d"], ["out"])["out"].float()
    cos_mx = torch.nn.functional.cosine_similarity(w13.flatten(), w13_mx.flatten(), dim=0).item()
    assert cos_mx > 0.999
    qm2, sm2 = quantize_mxfp8_experts(w13_mx, chunk_experts=2)
    w13_mx2 = deq.convert({"w": qm2, "s": sm2}, ["w", "s", "a", "d"], ["out"])["out"].float()
    assert torch.equal(w13_mx, w13_mx2)
