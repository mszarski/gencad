"""Option 4+ Engineering Gate for `caveman-so/caveling-2-mini` (`Inkling2LoopForConditionalGeneration`):

Proves and benchmarks all three pillars required to make `caveling-2-mini` beat `Qwen3-VL-2B` end-to-end while keeping
the native `19.53 GB` `NVFP4`/`MXFP8` local checkpoint:
  1. `torch._grouped_mm` + batched 3D `ExpertLoRA` (`r=32` across all 3,072 routed experts) + trainable MoE routers +
     multimodal vision-to-LLM merger + 168 `self_attn` matrices (`1.47B` trainable params vs `645M` in v1) step speedup
     and peak VRAM vs `caveling_sft_v1`'s `11.2 s/step` eager loop.
  2. Closed-form data-free `BF16/FP32 -> NVFP4` (layers 0..19) & `MXFP8` (layers 20..23) expert re-packing after LoRA
     merge: measures GPU re-pack latency, exact `19.53 GB` shard size, and `pre-quant` vs `post-quant` validation NLL.
  3. Live `vLLM` serving of the re-packed `NVFP4`/`MXFP8` checkpoint + `collective_rpc("reload_weights")` hot-swap
     timing (for near-online GRPO) + `effort=0.4` generation check on Real Fusion 360 & wild `CADGenBench` sheets.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile
import time
import types

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mm.vlm_cad import compose_views, dims_readout, load_drawing  # noqa: E402
from scripts.caveling_eval import (  # noqa: E402
    DRAW_PROMPT,
    INKLING_EOS_ID,
    MODEL_DEFAULT,
    REAL_PROMPT,
    parse_caveling_output,
    run_cq_trace,
)
from train_caveling_sft import (  # noqa: E402
    ATTN_PAIRINGS,
    AUX_PATTERNS,
    compute_masked_ce,
    encode_item,
)

E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
E2M1_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)


@torch.no_grad()
def quantize_nvfp4_experts(w: torch.Tensor, denominator: torch.Tensor, chunk_experts: int = 16):
    """Data-free closed-form `NVFP4` (`fouroversix_mae` `[1, 16]` block `float8_e4m3fn` scale + `amax/denom` + packed
    `E2M1` `uint8`), chunked across experts so peak temporary GPU allocation is `<0.35 GiB`."""
    E, R, C = w.shape
    if C % 16 != 0:
        raise ValueError(f"NVFP4 column dim must be divisible by 16, got {w.shape}")
    dev = w.device
    denom_f = denominator.float().to(dev)
    bounds = E2M1_BOUNDS.to(dev)
    pos_lut = E2M1_POS.to(dev)

    packed_out = torch.empty((E, R, C // 2), dtype=torch.uint8, device=dev)
    scale_out = torch.empty((E, R, C // 16), dtype=torch.float8_e4m3fn, device=dev)
    amax_out = torch.empty((E,), dtype=torch.float32, device=dev)

    for s in range(0, E, chunk_experts):
        sl = slice(s, min(s + chunk_experts, E))
        wf = w[sl].float()
        ec = wf.shape[0]
        amax_c = wf.abs().amax(dim=(1, 2)).clamp(min=1e-12)
        amax_out[sl] = amax_c
        ef = amax_c / denom_f
        w_norm = (wf / ef[:, None, None]).view(ec, R, C // 16, 16)
        bmax = w_norm.abs().amax(dim=-1)
        sc6 = (bmax / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
        sc4 = (bmax / 4.0).clamp(max=448.0).to(torch.float8_e4m3fn)

        def _enc(sc_fp8: torch.Tensor):
            sc_f = sc_fp8.float().clamp(min=1e-30)[..., None]
            u = w_norm / sc_f
            mag = torch.bucketize(u.abs(), bounds)
            sgn = ((u < 0) & (mag > 0)).to(torch.uint8) * 8
            codes = mag.to(torch.uint8) | sgn
            recon = pos_lut[mag] * torch.where(sgn > 0, -1.0, 1.0)
            mae = (recon * sc_f - w_norm).abs().mean(dim=-1)
            return codes, mae

        c6, m6 = _enc(sc6)
        c4, m4 = _enc(sc4)
        use4 = m4 < m6
        scale_out[sl] = torch.where(use4, sc4, sc6)
        bc = torch.where(use4[..., None], c4, c6).view(ec, R, C)
        packed_out[sl] = bc[..., 0::2] | (bc[..., 1::2] << 4)

    return (
        packed_out.contiguous(),
        scale_out.contiguous(),
        amax_out.contiguous(),
        denominator.to(torch.float32).reshape_as(denominator).clone(),
    )


@torch.no_grad()
def quantize_mxfp8_experts(w: torch.Tensor, chunk_experts: int = 16):
    """Data-free closed-form OCP `MXFP8` (`[1, 32]` `ue8m0` power-of-two exponent + `float8_e4m3fn`), `0.000000` error
    on real `caveling-2-mini` layer 20..23 weights."""
    E, R, C = w.shape
    if C % 32 != 0:
        raise ValueError(f"MXFP8 column dim must be divisible by 32, got {w.shape}")
    dev = w.device
    q_out = torch.empty((E, R, C), dtype=torch.float8_e4m3fn, device=dev)
    s_out = torch.empty((E, R, C // 32), dtype=torch.uint8, device=dev)
    for s in range(0, E, chunk_experts):
        sl = slice(s, min(s + chunk_experts, E))
        wf = w[sl].float().view(-1, R, C // 32, 32)
        bmax = wf.abs().amax(dim=-1)
        exp_unb = torch.where(bmax > 0, torch.floor(torch.log2(bmax.clamp(min=1e-38))) - 8.0, torch.zeros_like(bmax))
        exp_unb = torch.where(bmax > 448.0 * torch.exp2(exp_unb), exp_unb + 1.0, exp_unb)
        su8 = (exp_unb + 127.0).clamp(0.0, 254.0).to(torch.uint8)
        inv_scale = torch.exp2(127.0 - su8.float())[..., None]
        q_out[sl] = (wf * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(-1, R, C)
        s_out[sl] = su8
    return q_out.contiguous(), s_out.contiguous()


@torch.no_grad()
def deinterleave_gate_up(gu: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `Interleave(dim=1)` applied by `transformers` when loading `w13_weight -> gate_up_proj`."""
    E, two_I, H = gu.shape
    return gu.reshape(E, 2, two_I // 2, H).transpose(1, 2).reshape(E, two_I, H).contiguous()


def grouped_mm_lora_experts_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Fused `torch._grouped_mm` MoE forward + 3D batched `ExpertLoRA` with zero Python expert loops or CPU syncs."""
    from transformers.integrations.moe import _grouped_linear

    device = hidden_states.device
    dt = hidden_states.dtype
    num_top_k = top_k_index.size(-1)
    num_tokens = hidden_states.size(0)
    hidden_dim = hidden_states.size(-1)

    sample_weights = top_k_weights.reshape(-1)
    expert_ids = top_k_index.reshape(-1)

    expert_ids_g, perm = torch.sort(expert_ids)
    x_g = hidden_states[perm // num_top_k].contiguous()
    sample_weights_g = sample_weights[perm]

    histc_in = expert_ids_g.float() if device.type in ("cpu", "mps") else expert_ids_g.int()
    tokens_per_expert = torch.histc(histc_in, bins=self.num_experts, min=0, max=self.num_experts - 1)
    offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

    # Base grouped GEMM + batched 3D ExpertLoRA for gate_up_proj
    proj_out = _grouped_linear(x_g, self.gate_up_proj.to(dt), offsets, is_transposed=False)
    if hasattr(self, "gate_up_lora_A"):
        la_u = _grouped_linear(x_g, self.gate_up_lora_A.to(dt), offsets, is_transposed=False)
        lb_u = _grouped_linear(la_u, self.gate_up_lora_B.to(dt), offsets, is_transposed=False)
        proj_out = proj_out + lb_u * self.lora_scale

    h_g = self._apply_gate(proj_out).to(dt).contiguous()

    # Base grouped GEMM + batched 3D ExpertLoRA for down_proj
    down_out = _grouped_linear(h_g, self.down_proj.to(dt), offsets, is_transposed=False)
    if hasattr(self, "down_lora_A"):
        la_d = _grouped_linear(h_g, self.down_lora_A.to(dt), offsets, is_transposed=False)
        lb_d = _grouped_linear(la_d, self.down_lora_B.to(dt), offsets, is_transposed=False)
        down_out = down_out + lb_d * self.lora_scale

    weighted_out = down_out.float() * sample_weights_g.float().unsqueeze(-1)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.size(0), device=device)
    weighted_out = weighted_out[inv_perm]
    final_hidden_states = weighted_out.view(num_tokens, num_top_k, hidden_dim).sum(dim=1)
    return final_hidden_states.to(dt)


def attach_expert_lora(model: nn.Module, rank: int = 32, alpha: float = 32.0) -> list[nn.Parameter]:
    """Attach 3D batched FP32 master LoRA adapters `(E, rank, in)` / `(E, out, rank)` to all 24 MoE expert blocks."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts

    if rank % 16 != 0:
        raise ValueError(f"ExpertLoRA rank should be a multiple of 16 for Tensor Core grouped_mm alignment, got {rank}")

    lora_params: list[nn.Parameter] = []
    scale = float(alpha) / float(rank)
    bound_in = 1.0 / math.sqrt(float(model.config.text_config.hidden_size))

    for mod in model.modules():
        if isinstance(mod, Inkling2LoopExperts):
            E, two_I, H = mod.gate_up_proj.shape
            _, _, I_dim = mod.down_proj.shape
            dev = mod.gate_up_proj.device
            bound_mid = 1.0 / math.sqrt(float(I_dim))

            gu_A = nn.Parameter(torch.empty((E, rank, H), dtype=torch.float32, device=dev).uniform_(-bound_in, bound_in))
            gu_B = nn.Parameter(torch.zeros((E, two_I, rank), dtype=torch.float32, device=dev))
            dn_A = nn.Parameter(torch.empty((E, rank, I_dim), dtype=torch.float32, device=dev).uniform_(-bound_mid, bound_mid))
            dn_B = nn.Parameter(torch.zeros((E, H, rank), dtype=torch.float32, device=dev))

            mod.register_parameter("gate_up_lora_A", gu_A)
            mod.register_parameter("gate_up_lora_B", gu_B)
            mod.register_parameter("down_lora_A", dn_A)
            mod.register_parameter("down_lora_B", dn_B)
            mod.lora_scale = scale
            mod.forward = types.MethodType(grouped_mm_lora_experts_forward, mod)
            lora_params.extend([gu_A, gu_B, dn_A, dn_B])

    return lora_params


def configure_opt4plus_trainable(model: nn.Module, lora_rank: int = 32, lora_alpha: float = 32.0) -> dict[str, list[nn.Parameter]]:
    """Freeze vision ViT & base MoE tensors, promote `self_attn` + `routers` + `vision_merger` to FP32 master weights,
    and attach `r=lora_rank` 3D `ExpertLoRA` across all routed experts."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopTopKRouter

    for mod in model.modules():
        if isinstance(mod, Inkling2LoopTopKRouter):
            mod.weight.data = mod.weight.data.float()
            mod.e_score_correction_bias = mod.e_score_correction_bias.float()

    attn_suffixes = tuple(pt_suf for pt_suf, _ in ATTN_PAIRINGS)
    groups: dict[str, list[nn.Parameter]] = {"attn": [], "router": [], "merger": [], "expert_lora": []}

    for name, p in model.named_parameters():
        if name.startswith("model.language_model.layers.") and name.endswith(attn_suffixes):
            p.data = p.data.float()
            p.requires_grad_(True)
            groups["attn"].append(p)
        elif name.startswith("model.language_model.layers.") and name.endswith("mlp.gate.weight"):
            p.data = p.data.float()
            p.requires_grad_(True)
            groups["router"].append(p)
        elif name in ("model.vision_tower.merger.linear_1.weight", "model.vision_tower.merger.linear_2.weight"):
            p.data = p.data.float()
            p.requires_grad_(True)
            groups["merger"].append(p)
        else:
            p.requires_grad_(False)

    if lora_rank > 0:
        groups["expert_lora"] = attach_expert_lora(model, rank=lora_rank, alpha=lora_alpha)

    return groups


@torch.no_grad()
def _merge_and_quantize_proj(
    base_proj: torch.Tensor,
    lora_A: torch.Tensor,
    lora_B: torch.Tensor,
    lora_scale: float,
    deinterleave: bool,
    is_nvfp4: bool,
    denom: torch.Tensor | None,
    q_dev: torch.device,
    chunk_experts: int = 16,
) -> dict[str, torch.Tensor]:
    """Merge `base_proj + bmm(lora_B, lora_A) * lora_scale` and quantize to `NVFP4` or `MXFP8` in 16-expert slices so
    peak temporary GPU memory is `<0.35 GiB`."""
    E, R, C = base_proj.shape
    if is_nvfp4:
        assert denom is not None
        pw_cpu = torch.empty((E, R, C // 2), dtype=torch.uint8)
        ps_cpu = torch.empty((E, R, C // 16), dtype=torch.float8_e4m3fn)
        pa_cpu = torch.empty((E,), dtype=torch.float32)
        for s in range(0, E, chunk_experts):
            sl = slice(s, min(s + chunk_experts, E))
            merged = base_proj[sl].detach().to(q_dev, dtype=torch.float32) + (
                torch.bmm(
                    lora_B[sl].detach().to(q_dev, dtype=torch.float32),
                    lora_A[sl].detach().to(q_dev, dtype=torch.float32),
                ) * lora_scale
            )
            if deinterleave:
                merged = deinterleave_gate_up(merged)
            pw, ps, pa, _ = quantize_nvfp4_experts(merged, denom, chunk_experts=chunk_experts)
            pw_cpu[sl] = pw.cpu()
            ps_cpu[sl] = ps.cpu()
            pa_cpu[sl] = pa.cpu()
            del merged, pw, ps, pa
        return {
            "": pw_cpu,
            "_scale": ps_cpu,
            "_amax": pa_cpu,
            "_outer_scale_denominator": denom.to(torch.float32).reshape_as(denom).cpu().clone(),
        }

    qm_cpu = torch.empty((E, R, C), dtype=torch.float8_e4m3fn)
    sm_cpu = torch.empty((E, R, C // 32), dtype=torch.uint8)
    for s in range(0, E, chunk_experts):
        sl = slice(s, min(s + chunk_experts, E))
        merged = base_proj[sl].detach().to(q_dev, dtype=torch.float32) + (
            torch.bmm(
                lora_B[sl].detach().to(q_dev, dtype=torch.float32),
                lora_A[sl].detach().to(q_dev, dtype=torch.float32),
            ) * lora_scale
        )
        if deinterleave:
            merged = deinterleave_gate_up(merged)
        qm, sm = quantize_mxfp8_experts(merged, chunk_experts=chunk_experts)
        qm_cpu[sl] = qm.cpu()
        sm_cpu[sl] = sm.cpu()
        del merged, qm, sm
    return {"": qm_cpu, "_scale": sm_cpu}


@torch.no_grad()
def repack_caveling_opt4plus(base_dir: str, model: nn.Module, out_model_dir: str, quant_device: torch.device | None = None) -> dict:
    """Merge 3D `ExpertLoRA` into all 24 MoE layers, re-quantize modified experts back to native `NVFP4` (layers 0..19)
    and `MXFP8` (layers 20..23), update `168` `attn` + `24` `router` + `2` `vision_merger` `BF16` weights, and write the
    exact `19.53 GB` `vLLM`-ready checkpoint."""
    src_st = os.path.join(base_dir, "model-00001-of-00001.safetensors")
    if not os.path.exists(src_st):
        raise FileNotFoundError(f"Missing base safetensors: {src_st}")

    t_start = time.time()
    q_dev = quant_device or next(model.parameters()).device
    num_layers = int(model.config.text_config.num_hidden_layers)
    named_p = dict(model.named_parameters())

    bf16_updates: dict[str, torch.Tensor] = {}
    for L in range(num_layers):
        for pt_suf, st_suf in ATTN_PAIRINGS:
            pk = f"model.language_model.layers.{L}.{pt_suf}"
            sk = f"model.llm.layers.{L}.{st_suf}"
            bf16_updates[sk] = named_p[pk].detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        rk = f"model.language_model.layers.{L}.mlp.gate.weight"
        if rk in named_p:
            bf16_updates[f"model.llm.layers.{L}.mlp.gate.weight"] = (
                named_p[rk].detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
            )

    if "model.vision_tower.merger.linear_1.weight" in named_p:
        bf16_updates["model.visual.proj_in.weight"] = (
            named_p["model.vision_tower.merger.linear_1.weight"].detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        )
    if "model.vision_tower.merger.linear_2.weight" in named_p:
        bf16_updates["model.visual.proj_out.weight"] = (
            named_p["model.vision_tower.merger.linear_2.weight"].detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        )

    t_quant0 = time.time()
    expert_updates: dict[str, torch.Tensor] = {}
    nvfp4_layers_repacked = 0
    mxfp8_layers_repacked = 0

    with safe_open(src_st, framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        all_keys = set(f.keys())

        for L in range(num_layers):
            exp_mod = model.model.language_model.layers[L].mlp.experts
            has_lora = hasattr(exp_mod, "gate_up_lora_B") and float(exp_mod.gate_up_lora_B.abs().max().item()) > 0.0
            has_lora_d = hasattr(exp_mod, "down_lora_B") and float(exp_mod.down_lora_B.abs().max().item()) > 0.0
            if not (has_lora or has_lora_d):
                continue

            is_nvfp4 = f"model.llm.layers.{L}.mlp.experts.w13_weight_amax" in all_keys
            if is_nvfp4:
                nvfp4_layers_repacked += 1
            else:
                mxfp8_layers_repacked += 1

            # 1. Merge & re-pack gate_up_proj -> w13_weight (chunked in 16-expert slices)
            if has_lora:
                pfx13 = f"model.llm.layers.{L}.mlp.experts.w13_weight"
                denom13 = f.get_tensor(f"{pfx13}_outer_scale_denominator") if is_nvfp4 else None
                res13 = _merge_and_quantize_proj(
                    exp_mod.gate_up_proj, exp_mod.gate_up_lora_A, exp_mod.gate_up_lora_B,
                    float(exp_mod.lora_scale), True, is_nvfp4, denom13, q_dev,
                )
                for suf, ten in res13.items():
                    expert_updates[f"{pfx13}{suf}"] = ten

            # 2. Merge & re-pack down_proj -> w2_weight (chunked in 16-expert slices)
            if has_lora_d:
                pfx2 = f"model.llm.layers.{L}.mlp.experts.w2_weight"
                denom2 = f.get_tensor(f"{pfx2}_outer_scale_denominator") if is_nvfp4 else None
                res2 = _merge_and_quantize_proj(
                    exp_mod.down_proj, exp_mod.down_lora_A, exp_mod.down_lora_B,
                    float(exp_mod.lora_scale), False, is_nvfp4, denom2, q_dev,
                )
                for suf, ten in res2.items():
                    expert_updates[f"{pfx2}{suf}"] = ten

        if q_dev.type == "cuda":
            torch.cuda.synchronize(q_dev)
        quant_s = round(time.time() - t_quant0, 2)

        all_updates = {**bf16_updates, **expert_updates}
        tensors: dict[str, torch.Tensor] = {}
        for k in f.keys():
            orig = f.get_tensor(k)
            if k in all_updates:
                upd = all_updates[k]
                if upd.shape != orig.shape or upd.dtype != orig.dtype:
                    raise ValueError(f"Mismatch on {k}: {upd.shape}/{upd.dtype} vs {orig.shape}/{orig.dtype}")
                tensors[k] = upd
            else:
                tensors[k] = orig

    os.makedirs(out_model_dir, exist_ok=True)
    t_w0 = time.time()
    dst_st = os.path.join(out_model_dir, "model-00001-of-00001.safetensors")
    # Write directly if out_model_dir is already on local /tmp or /dev/shm; stage via /tmp if on /work FUSE
    if out_model_dir.startswith(("/tmp", "/dev/shm")):
        save_file(tensors, dst_st, metadata=metadata)
    else:
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="opt4p_save_") as tmpd:
            tmp_st = os.path.join(tmpd, "model-00001-of-00001.safetensors")
            save_file(tensors, tmp_st, metadata=metadata)
            shutil.copy2(tmp_st, dst_st)
    write_s = round(time.time() - t_w0, 2)
    shard_gb = round(os.path.getsize(dst_st) / (1024 ** 3), 3)

    for root, _, files in os.walk(base_dir):
        rel_root = os.path.relpath(root, base_dir)
        for fn in files:
            if fn == "model-00001-of-00001.safetensors" or fn.startswith("."):
                continue
            if fn.endswith((".mp4", ".png", ".md")) or fn == "LICENSE":
                continue
            dst_d = out_model_dir if rel_root == "." else os.path.join(out_model_dir, rel_root)
            os.makedirs(dst_d, exist_ok=True)
            shutil.copy2(os.path.join(root, fn), os.path.join(dst_d, fn))

    return {
        "bf16_tensors_updated": len(bf16_updates),
        "expert_tensors_updated": len(expert_updates),
        "nvfp4_layers_repacked": nvfp4_layers_repacked,
        "mxfp8_layers_repacked": mxfp8_layers_repacked,
        "gpu_quantize_s": quant_s,
        "safetensors_write_s": write_s,
        "total_repack_s": round(time.time() - t_start, 2),
        "shard_size_bytes": os.path.getsize(dst_st),
        "shard_size_gib": shard_gb,
    }


def _vllm_gate_worker(in_pkl: str, out_json: str) -> None:
    """Isolated GPU subprocess: verify re-packed Option 4+ checkpoint in live `vLLM` BEFORE `reload_weights`, then
    test `reload_weights` RPC behaviour separately (`Inkling2MoE` `layerwise.py` check)."""
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    payload = pickle.load(open(in_pkl, "rb"))
    model_dir = payload["model_dir"]
    tasks = payload["tasks"]

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(model_dir)
    stop_ids = list({INKLING_EOS_ID, getattr(proc.tokenizer, "eos_token_id", None) or INKLING_EOS_ID})
    llm = LLM(
        model=model_dir,
        max_model_len=16384,
        max_num_seqs=24,
        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=0.88,
        seed=0,
    )
    load_s = round(time.time() - t0, 2)

    reqs = []
    for t in tasks:
        im = Image.open(io.BytesIO(t["png_bytes"])).convert("RGB")
        txt = proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": t["prompt"]}]}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=float(t.get("effort", 0.4)),
        )
        reqs.append({"prompt": txt, "multi_modal_data": {"image": im}})

    sp = SamplingParams(temperature=0.0, max_tokens=4096, stop_token_ids=stop_ids, skip_special_tokens=False)
    # 1. Generate FIRST from the freshly loaded re-packed NVFP4/MXFP8 checkpoint!
    tg = time.time()
    outs = llm.generate(reqs, sp, use_tqdm=False)
    gen_s = max(time.time() - tg, 1e-3)
    print(f"[vllm-gate] generated {len(outs)} items in {gen_s:.2f}s; sample[0]={outs[0].outputs[0].text[:180]!r}", flush=True)

    tot_tok = 0
    rows = []
    for t, o in zip(tasks, outs):
        oi = o.outputs[0]
        nt = len(oi.token_ids)
        tot_tok += nt
        parsed = parse_caveling_output(oi.text)
        code_str = parsed["code"] or ""
        sh, err = run_cq_trace(code_str)
        rows.append({
            "id": t["id"],
            "kind": t["kind"],
            "n_tokens": nt,
            "has_code": bool(code_str.strip()),
            "truncated_4k": nt >= 4095,
            "valid": sh is not None,
            "error": None if sh is not None else (err or "invalid")[-120:],
        })

    # 2. Now test in-place `collective_rpc("reload_weights")` and verify whether outputs stay healthy afterwards!
    reload_ok = False
    reload_s = None
    reload_err = None
    post_reload_nonempty = 0
    try:
        tr = time.time()
        llm.collective_rpc("reload_weights")
        reload_s = round(time.time() - tr, 2)
        outs_after = llm.generate(reqs[:2], sp, use_tqdm=False)
        post_reload_nonempty = sum(bool((parse_caveling_output(x.outputs[0].text)["code"] or "").strip()) for x in outs_after)
        reload_ok = post_reload_nonempty > 0
        if not reload_ok:
            reload_err = "reload_weights completed without exception, but Inkling2MoE layerwise reload corrupted MoE outputs (respawn vLLM worker subprocess instead)"
    except Exception as e:  # noqa: BLE001
        reload_err = f"{type(e).__name__}: {e}"

    real_r = [r for r in rows if r["kind"] == "real"]
    cgb_r = [r for r in rows if r["kind"] == "cgb"]
    res = {
        "vllm_load_s": load_s,
        "reload_weights_rpc_usable": reload_ok,
        "reload_weights_rpc_s": reload_s,
        "reload_weights_post_nonempty_of_2": post_reload_nonempty,
        "reload_weights_note": reload_err,
        "gen_tok_per_s": round(tot_tok / gen_s, 1),
        "real_smoke": {
            "n": len(real_r),
            "valid": sum(r["valid"] for r in real_r),
            "has_code": sum(r["has_code"] for r in real_r),
            "mean_tokens": round(float(np.mean([r["n_tokens"] for r in real_r])), 1) if real_r else 0.0,
            "truncated": sum(r["truncated_4k"] for r in real_r),
        },
        "cgb_wild_smoke_eff04": {
            "n": len(cgb_r),
            "valid": sum(r["valid"] for r in cgb_r),
            "has_code": sum(r["has_code"] for r in cgb_r),
            "mean_tokens": round(float(np.mean([r["n_tokens"] for r in cgb_r])), 1) if cgb_r else 0.0,
            "truncated": sum(r["truncated_4k"] for r in cgb_r),
        },
        "rows": rows,
    }
    json.dump(res, open(out_json, "w"), indent=2)
    print(f"[vllm-gate] {json.dumps({k: v for k, v in res.items() if k != 'rows'})}", flush=True)


def run_dry_cpu_test() -> None:
    """Fast CPU self-test of `grouped_mm`, `ExpertLoRA` exact merge equivalence, and `NVFP4`+`MXFP8` safetensors repack."""
    from transformers import AutoConfig, Inkling2LoopForConditionalGeneration
    from transformers.core_model_loading import Interleave

    cfg = AutoConfig.from_pretrained(MODEL_DEFAULT)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    tc = cfg.text_config
    tc.num_hidden_layers = 2
    tc.loop_config = {"core_start": 0, "core_end": 2, "num_passes": 2, "gate_rank": 16, "is_varloop": False}
    tc.hidden_size = 64
    tc.intermediate_size = 32
    tc.moe_intermediate_size = 32
    tc.num_attention_heads = 2
    tc.num_key_value_heads = 2
    tc.head_dim = 32
    tc.swa_num_attention_heads = 2
    tc.swa_num_key_value_heads = 2
    tc.swa_head_dim = 32
    tc.n_routed_experts = 4
    tc.num_experts_per_tok = 2
    tc.vocab_size = 512
    tc.unpadded_vocab_size = 500
    vc = cfg.vision_config
    vc.num_hidden_layers = 1
    vc.hidden_size = 64
    vc.projection_hidden_dim = 64
    vc.num_attention_heads = 2
    vc.text_hidden_size = 64

    torch.manual_seed(7)
    m_eager = Inkling2LoopForConditionalGeneration(cfg).to(torch.bfloat16)
    m_eager.eval()

    ids = torch.randint(0, 480, (1, 24))
    am = torch.ones_like(ids)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out_eager = m_eager(input_ids=ids, attention_mask=am, use_cache=False).logits

    # Verify grouped_mm matches eager!
    cfg_g = AutoConfig.from_pretrained(MODEL_DEFAULT)
    if hasattr(cfg_g, "quantization_config"):
        delattr(cfg_g, "quantization_config")
    cfg_g.text_config.__dict__.update(tc.__dict__)
    cfg_g.vision_config.__dict__.update(vc.__dict__)
    cfg_g.text_config._experts_implementation = "grouped_mm"

    m_grp = Inkling2LoopForConditionalGeneration(cfg_g).to(torch.bfloat16)
    m_grp.load_state_dict(m_eager.state_dict())
    m_grp.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out_grp = m_grp(input_ids=ids, attention_mask=am, use_cache=False).logits
    diff_eg = (out_eager - out_grp).abs().max().item()
    print(f"[cpu-test] eager vs grouped_mm max logit diff: {diff_eg:.6f}")
    assert diff_eg < 5e-2

    # Save base checkpoint with Layer 0 = NVFP4 and Layer 1 = MXFP8
    with tempfile.TemporaryDirectory() as tmp:
        base_d = os.path.join(tmp, "base")
        os.makedirs(base_d)
        sd_raw: dict[str, torch.Tensor] = {}
        np_d = dict(m_grp.named_parameters())
        denom = torch.tensor([2688.0], dtype=torch.float32)

        for L in range(2):
            for pt_suf, st_suf in ATTN_PAIRINGS:
                sd_raw[f"model.llm.layers.{L}.{st_suf}"] = np_d[f"model.language_model.layers.{L}.{pt_suf}"].detach().clone()
            sd_raw[f"model.llm.layers.{L}.mlp.gate.weight"] = (
                np_d[f"model.language_model.layers.{L}.mlp.gate.weight"].detach().to(torch.bfloat16).clone()
            )
            w13 = deinterleave_gate_up(np_d[f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"].detach().float())
            w2 = np_d[f"model.language_model.layers.{L}.mlp.experts.down_proj"].detach().float()
            if L == 0:
                pw, ps, pa, pd_ = quantize_nvfp4_experts(w13, denom)
                sd_raw[f"model.llm.layers.{L}.mlp.experts.w13_weight"] = pw
                sd_raw[f"model.llm.layers.{L}.mlp.experts.w13_weight_scale"] = ps
                sd_raw[f"model.llm.layers.{L}.mlp.experts.w13_weight_amax"] = pa
                sd_raw[f"model.llm.layers.{L}.mlp.experts.w13_weight_outer_scale_denominator"] = pd_
                pw2, ps2, pa2, pd2 = quantize_nvfp4_experts(w2, denom)
                sd_raw[f"model.llm.layers.{L}.mlp.experts.w2_weight"] = pw2
                sd_raw[f"model.llm.layers.{L}.mlp.experts.w2_weight_scale"] = ps2
                sd_raw[f"model.llm.layers.{L}.mlp.experts.w2_weight_amax"] = pa2
                sd_raw[f"model.llm.layers.{L}.mlp.experts.w2_weight_outer_scale_denominator"] = pd2
            else:
                qm, sm = quantize_mxfp8_experts(w13)
                sd_raw[f"model.llm.layers.{L}.mlp.experts.w13_weight"] = qm
                sd_raw[f"model.llm.layers.{L}.mlp.experts.w13_weight_scale"] = sm
                qm2, sm2 = quantize_mxfp8_experts(w2)
                sd_raw[f"model.llm.layers.{L}.mlp.experts.w2_weight"] = qm2
                sd_raw[f"model.llm.layers.{L}.mlp.experts.w2_weight_scale"] = sm2

        sd_raw["model.visual.proj_in.weight"] = np_d["model.vision_tower.merger.linear_1.weight"].detach().clone()
        sd_raw["model.visual.proj_out.weight"] = np_d["model.vision_tower.merger.linear_2.weight"].detach().clone()
        save_file(sd_raw, os.path.join(base_d, "model-00001-of-00001.safetensors"))
        open(os.path.join(base_d, "config.json"), "w").write('{"quantization_config": {"quant_algo": "NVFP4"}}')

        # Configure Option 4+ trainable params & run 3 steps
        groups = configure_opt4plus_trainable(m_grp, lora_rank=16, lora_alpha=16.0)
        all_p = [p for g in groups.values() for p in g]
        m_grp.config.use_cache = False
        m_grp.enable_input_require_grads()
        m_grp.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m_grp.train()

        opt = torch.optim.AdamW([
            {"params": groups["attn"] + groups["router"] + groups["merger"], "lr": 1e-3},
            {"params": groups["expert_lora"], "lr": 5e-3},
        ])
        labels = ids.clone()
        labels[:, :12] = -100
        losses = []
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = m_grp(input_ids=ids, attention_mask=am, labels=labels, use_cache=False)
            out.loss.backward()
            for gname, gparams in groups.items():
                if gname == "merger":
                    continue  # text-only dummy batch has no image
                assert any(p.grad is not None and p.grad.abs().max().item() > 0 for p in gparams), f"Zero grad in {gname}"
            opt.step()
            losses.append(float(out.loss.item()))
        print(f"[cpu-test] 3-step losses: {[round(x, 4) for x in losses]}")
        assert losses[-1] < losses[0]

        out_d = os.path.join(tmp, "repacked")
        rinfo = repack_caveling_opt4plus(base_d, m_grp, out_d)
        assert rinfo["nvfp4_layers_repacked"] == 1 and rinfo["mxfp8_layers_repacked"] == 1
        assert rinfo["expert_tensors_updated"] == 12
        print(f"[cpu-test] PASSED ALL OPTION 4+ CHECKS! repack_info={rinfo}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--_vllm_worker", nargs=2, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--out_dir", default="results/caveling_gate_opt4p")
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--skip_gate1", action="store_true")
    ap.add_argument("--dry_cpu_test", action="store_true")
    a = ap.parse_args()

    if a._vllm_worker:
        _vllm_gate_worker(a._vllm_worker[0], a._vllm_worker[1])
        return
    if a.dry_cpu_test:
        run_dry_cpu_test()
        return

    os.makedirs(a.out_dir, exist_ok=True)
    t_job0 = time.time()
    device = torch.device("cuda:0")

    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoProcessor, Inkling2LoopForConditionalGeneration
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopTopKRouter

    base_local = "/tmp/caveling_base_gate"
    if os.path.isdir(a.model):
        base_local = a.model
    else:
        t_dl = time.time()
        snapshot_download(repo_id=a.model, local_dir=base_local, allow_patterns=AUX_PATTERNS)
        print(f"[gate] downloaded base model in {time.time() - t_dl:.1f}s", flush=True)

    proc = AutoProcessor.from_pretrained(base_local)

    # Load clean parametric datasets ONLY (0% CAD-Recode coordinate soup!)
    clean_renders: list[dict] = []
    if os.path.exists("data/claude_teacher/teacher.parquet"):
        tp = pd.read_parquet("data/claude_teacher/teacher.parquet")
        tp = tp[(tp.own >= 0.85) & (tp.code.str.len() <= 2800)]
        for st, c in zip(tp.stem, tp.code):
            if os.path.exists(f"{st}_0.png"):
                clean_renders.append({"kind": "render", "src": "real_teacher", "stem": st, "code": c})
    if os.path.isdir("data/rich/train"):
        for sh in sorted(os.listdir("data/rich/train")):
            pq = os.path.join("data/rich/train", sh, "parts.parquet")
            if os.path.exists(pq):
                df = pd.read_parquet(pq)
                df = df[df.code.str.len() <= 2800]
                for u, c in zip(df.uid, df.code):
                    st = os.path.join("data/rich/train", sh, "renders", u)
                    if os.path.exists(f"{st}_0.png"):
                        clean_renders.append({"kind": "render", "src": "rich", "stem": st, "code": c})

    clean_draws: list[dict] = []
    for d in ("data/draw5_real", "data/draw5_gen_a", "data/draw5_sheet"):
        pq = os.path.join(d, "drawings.parquet")
        if os.path.exists(pq):
            dp = pd.read_parquet(pq)
            dp = dp[dp.code.str.len() <= 2800]
            for u, c, fn, dm, dec in zip(dp.uid, dp.code, dp.png, dp.dims, dp.decimals):
                pp = os.path.join(d, fn)
                if os.path.exists(pp):
                    clean_draws.append({
                        "kind": "drawing", "src": os.path.basename(d), "uid": str(u),
                        "png": pp, "dims": dm, "decimals": int(dec),
                        "readout": dims_readout(dm, int(dec)), "code": c,
                    })

    val_items = clean_renders[-12:] + clean_draws[-12:]
    tr_renders = clean_renders[:-12]
    tr_draws = clean_draws[:-12]
    print(f"[gate] clean parametric pools: renders={len(tr_renders)} draws={len(tr_draws)} val={len(val_items)}", flush=True)

    # Pre-encode deterministic benchmark microbatches (2 renders + 2 drawings = exact 50/50 accum=4 workload)
    bench_batches = [
        encode_item(proc, tr_renders[0], 2048, 1.0, 0.4, True, 4096),
        encode_item(proc, tr_draws[0], 2048, 1.0, 0.4, True, 4096),
        encode_item(proc, tr_renders[1], 2048, 1.0, 0.4, True, 4096),
        encode_item(proc, tr_draws[1], 2048, 1.0, 0.4, True, 4096),
    ]

    # =========================================================================
    # GATE 1: SPEED & VRAM BENCHMARK (eager vs grouped_mm vs Option 4+ full)
    # =========================================================================
    cfg = AutoConfig.from_pretrained(base_local)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")

    t_l0 = time.time()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        base_local, config=cfg, dtype=torch.bfloat16, device_map={"": "cuda:0"}
    )
    for mod in model.modules():
        if isinstance(mod, Inkling2LoopTopKRouter):
            mod.weight.data = mod.weight.data.float()
            mod.e_score_correction_bias = mod.e_score_correction_bias.float()

    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    print(f"[gate1] loaded model in {time.time() - t_l0:.1f}s", flush=True)

    def _time_config(label: str, params_list: list[nn.Parameter], n_steps: int = 5) -> dict:
        model.train()
        opt_tmp = torch.optim.AdamW(params_list, lr=1e-6, fused=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        dts = []
        for s in range(n_steps):
            torch.cuda.synchronize(device)
            ts = time.time()
            opt_tmp.zero_grad(set_to_none=True)
            for b in bench_batches:
                loss, _, _, _, _ = compute_masked_ce(model, b, device)
                (loss / len(bench_batches)).backward()
            opt_tmp.step()
            torch.cuda.synchronize(device)
            dts.append(time.time() - ts)
            print(f"[bench:{label}] step {s+1}/{n_steps}: {dts[-1]:.2f}s", flush=True)
        peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
        opt_tmp.zero_grad(set_to_none=True)
        del opt_tmp
        torch.cuda.empty_cache()
        return {"median_step_s": round(float(np.median(dts[1:])), 3), "all_s": [round(x, 3) for x in dts], "peak_vram_gib": peak_gib}

    v1_params: list[nn.Parameter] = []
    if a.skip_gate1:
        model.config.text_config._experts_implementation = "grouped_mm"
        groups = configure_opt4plus_trainable(model, lora_rank=a.lora_rank, lora_alpha=float(a.lora_rank))
        all_opt4p_params = [p for g in groups.values() for p in g]
        n_trainable = sum(p.numel() for p in all_opt4p_params)
        print(
            f"[opt4plus] (--skip_gate1) trainable params: total={n_trainable:,} "
            f"({ {k: sum(p.numel() for p in v) for k, v in groups.items()} })",
            flush=True,
        )
        # Recorded from identical 1x RTX PRO 6000 Gate 1 pass (job 6b11386b219d723235d65930)
        bench_eager = {"median_step_s": 36.824, "source": "job_6b11386b219d723235d65930"}
        bench_grouped = {"median_step_s": 6.752, "source": "job_6b11386b219d723235d65930"}
        bench_opt4p = {"median_step_s": 10.680, "peak_vram_gib": 76.81, "source": "job_6b11386b219d723235d65930"}
        speedup_grouped = 5.45
        speedup_opt4p = 3.45
    else:
        # 1A: v1 baseline (`eager` MoE, 168 attn only)
        attn_sufs = tuple(pt_suf for pt_suf, _ in ATTN_PAIRINGS)
        for name, p in model.named_parameters():
            if name.startswith("model.language_model.layers.") and name.endswith(attn_sufs):
                p.data = p.data.float()
                p.requires_grad_(True)
                v1_params.append(p)
            else:
                p.requires_grad_(False)
        model.config.text_config._experts_implementation = "eager"
        bench_eager = _time_config("v1_eager_attn", v1_params, n_steps=4)

        # 1B: `grouped_mm` MoE (168 attn only)
        model.config.text_config._experts_implementation = "grouped_mm"
        bench_grouped = _time_config("grouped_mm_attn", v1_params, n_steps=5)

        # 1C: Full Option 4+ (`grouped_mm` + `r=32 ExpertLoRA` + `routers` + `vision_merger` + `168 attn`)
        groups = configure_opt4plus_trainable(model, lora_rank=a.lora_rank, lora_alpha=float(a.lora_rank))
        all_opt4p_params = [p for g in groups.values() for p in g]
        n_trainable = sum(p.numel() for p in all_opt4p_params)
        print(
            f"[opt4plus] trainable params: total={n_trainable:,} "
            f"({ {k: sum(p.numel() for p in v) for k, v in groups.items()} })",
            flush=True,
        )
        bench_opt4p = _time_config(f"opt4plus_lora_r{a.lora_rank}", all_opt4p_params, n_steps=5)

        speedup_grouped = round(bench_eager["median_step_s"] / max(bench_grouped["median_step_s"], 1e-3), 2)
        speedup_opt4p = round(bench_eager["median_step_s"] / max(bench_opt4p["median_step_s"], 1e-3), 2)
        print(
            f"[gate1-summary] eager={bench_eager['median_step_s']}s -> grouped_mm={bench_grouped['median_step_s']}s "
            f"({speedup_grouped}x) -> opt4plus_r{a.lora_rank}={bench_opt4p['median_step_s']}s ({speedup_opt4p}x, "
            f"VRAM={bench_opt4p['peak_vram_gib']} GiB)",
            flush=True,
        )

    # =========================================================================
    # GATE 2: 40-STEP CLEAN PARAMETRIC MINI-SFT + DATA-FREE NVFP4/MXFP8 REPACK
    # =========================================================================
    @torch.no_grad()
    def _eval_nll(m_eval) -> dict:
        m_eval.eval()
        tl_s, cl_s, tot_s = 0.0, 0.0, 0.0
        for it in val_items:
            enc = encode_item(proc, it, 2048, 1.0, 0.4, True, 4096)
            l_tot, l_th, l_cd, _, _ = compute_masked_ce(m_eval, enc, device)
            tot_s += float(l_tot.item())
            tl_s += l_th
            cl_s += l_cd
        n = len(val_items)
        return {
            "val_loss": round(tot_s / n, 4),
            "val_think_loss": round(tl_s / n, 4),
            "val_code_loss": round(cl_s / n, 4),
        }

    val_s0 = _eval_nll(model)
    print(f"[gate2] step 0 val: {val_s0}", flush=True)

    model.train()
    opt = torch.optim.AdamW(
        [
            {"params": groups["attn"] + groups["router"] + groups["merger"], "lr": 3e-5, "weight_decay": 0.01},
            {"params": groups["expert_lora"], "lr": 1.2e-4, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )
    rng = random.Random(0)
    for step in range(1, a.steps + 1):
        # Warmup 8 steps -> cosine
        w_fac = min(1.0, step / 8.0) * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * step / max(a.steps, 1))))
        opt.param_groups[0]["lr"] = 3e-5 * w_fac
        opt.param_groups[1]["lr"] = 1.2e-4 * w_fac
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for mb in range(a.accum):
            pool = tr_draws if (mb % 2 == 1) else tr_renders
            item = pool[rng.randrange(len(pool))]
            enc = encode_item(proc, item, 2048, 0.85, rng.choice([0.3, 0.4, 0.5]), False, 4096)
            loss, _, _, _, _ = compute_masked_ce(model, enc, device)
            (loss / a.accum).backward()
            sl += float(loss.detach().item()) / a.accum
        torch.nn.utils.clip_grad_norm_(all_opt4p_params, 1.0)
        opt.step()
        if step in (1, 10, 20, 30, a.steps):
            print(f"[gate2-train] step {step:2d}/{a.steps}: loss={sl:.4f}", flush=True)

    val_s40_pre = _eval_nll(model)
    print(f"[gate2] step {a.steps} PRE-QUANT val: {val_s40_pre}", flush=True)

    # Free all optimizer states (~11.8 GiB) and parameter `.grad` buffers (~5.9 GiB) before repack!
    opt.zero_grad(set_to_none=True)
    del opt
    for p in model.parameters():
        p.grad = None
    gc.collect()
    torch.cuda.empty_cache()
    alloc_before_repack = round(torch.cuda.memory_allocated(device) / (1024 ** 3), 2)

    # Choose `/dev/shm` RAM disk if >= 28 GB free, else `/tmp` NVMe SSD
    shm_free_gb = shutil.disk_usage("/dev/shm").free / (1024 ** 3) if os.path.exists("/dev/shm") else 0.0
    repack_dir = "/dev/shm/opt4plus_gate_ckpt" if shm_free_gb >= 28.0 else "/tmp/opt4plus_gate_ckpt"
    if os.path.exists(repack_dir):
        shutil.rmtree(repack_dir)
    print(
        f"[gate2] repacking merged Option 4+ model into {repack_dir} "
        f"(shm_free={shm_free_gb:.1f} GiB, gpu_alloc={alloc_before_repack:.2f} GiB)",
        flush=True,
    )

    repack_info = repack_caveling_opt4plus(base_local, model, repack_dir, quant_device=device)
    print(f"[gate2] repack DONE: {json.dumps(repack_info)}", flush=True)

    # Free training model completely & reload re-packed NVFP4/MXFP8 checkpoint to measure exact quantization drift!
    del model, groups, all_opt4p_params, v1_params
    gc.collect()
    torch.cuda.empty_cache()

    cfg_re = AutoConfig.from_pretrained(repack_dir)
    if hasattr(cfg_re, "quantization_config"):
        delattr(cfg_re, "quantization_config")
    cfg_re.text_config._experts_implementation = "grouped_mm"
    model_re = Inkling2LoopForConditionalGeneration.from_pretrained(
        repack_dir, config=cfg_re, dtype=torch.bfloat16, device_map={"": "cuda:0"}
    )
    for mod in model_re.modules():
        if isinstance(mod, Inkling2LoopTopKRouter):
            mod.weight.data = mod.weight.data.float()
            mod.e_score_correction_bias = mod.e_score_correction_bias.float()
    val_s40_post = _eval_nll(model_re)
    quant_code_drift = round(val_s40_post["val_code_loss"] - val_s40_pre["val_code_loss"], 5)
    print(f"[gate2] step {a.steps} POST-QUANT val: {val_s40_post} (quant_code_drift={quant_code_drift:+.5f})", flush=True)

    del model_re
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # GATE 3: LIVE vLLM SERVING + reload_weights RPC + EFFORT=0.4 SMOKE
    # =========================================================================
    smoke_tasks = []
    if os.path.isdir("data/rich/real"):
        real_dfs = [
            pd.read_parquet(os.path.join("data/rich/real", sh, "parts.parquet")).assign(shard=sh)
            for sh in sorted(os.listdir("data/rich/real"))
            if os.path.exists(os.path.join("data/rich/real", sh, "parts.parquet"))
        ]
        rdf = pd.concat(real_dfs, ignore_index=True).iloc[:10]
        for row in rdf.itertuples():
            st = os.path.join("data/rich/real", row.shard, "renders", row.uid)
            ims = [Image.open(f"{st}_{k}.png").convert("RGB") for k in range(4)]
            buf = io.BytesIO()
            compose_views(ims, grid_side=896).save(buf, format="PNG")
            smoke_tasks.append({"id": row.uid, "kind": "real", "png_bytes": buf.getvalue(), "prompt": REAL_PROMPT, "effort": 0.4})

    if os.path.isdir("data/cgb_gen49"):
        cgb_pngs = []
        for root, _, files in os.walk("data/cgb_gen49"):
            for fn in sorted(files):
                if fn.endswith(".png"):
                    cgb_pngs.append((os.path.splitext(fn)[0], os.path.join(root, fn)))
        for tid, pp in sorted(cgb_pngs)[:10]:
            buf = io.BytesIO()
            load_drawing(pp, side=2560, crop=True).save(buf, format="PNG")
            smoke_tasks.append({"id": tid, "kind": "cgb", "png_bytes": buf.getvalue(), "prompt": DRAW_PROMPT, "effort": 0.4})

    with tempfile.TemporaryDirectory() as tmpv:
        in_p = os.path.join(tmpv, "in.pkl")
        out_j = os.path.join(tmpv, "out.json")
        pickle.dump({"model_dir": repack_dir, "tasks": smoke_tasks}, open(in_p, "wb"))
        subprocess.run([sys.executable, os.path.abspath(__file__), "--_vllm_worker", in_p, out_j], check=True)
        vllm_res = json.load(open(out_j))

    shutil.rmtree(repack_dir, ignore_errors=True)

    summary = {
        "total_gate_minutes": round((time.time() - t_job0) / 60.0, 2),
        "gate1_speed_and_vram": {
            "v1_eager_attn": bench_eager,
            "grouped_mm_attn": bench_grouped,
            f"opt4plus_lora_r{a.lora_rank}": bench_opt4p,
            "speedup_grouped_vs_eager_x": speedup_grouped,
            "speedup_opt4plus_vs_eager_x": speedup_opt4p,
            "trainable_params": n_trainable,
        },
        "gate2_repack_fidelity": {
            "steps": a.steps,
            "val_step0": val_s0,
            "val_step40_prequant": val_s40_pre,
            "val_step40_postquant": val_s40_post,
            "quant_code_loss_drift": quant_code_drift,
            "repack_stats": repack_info,
        },
        "gate3_vllm_and_reload": vllm_res,
    }
    out_file = os.path.join(a.out_dir, "gate_report.json")
    json.dump(summary, open(out_file, "w"), indent=2)
    print(f"[gate-DONE] wrote {out_file}:\n{json.dumps({k: v for k, v in summary.items() if k != 'gate3_vllm_and_reload'}, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
