#!/usr/bin/env python3
"""
UOR-R4 Gemma-4 E4B (4B Effective) 1.58-bit QAT + Tsallis-16 Adaptation & UOR4 v3 Exporter
==========================================================================================

Converts and fine-tunes `google/gemma-4-E4B-it` (or `google/gemma-4-E2B-it`) into a
pure 1-plane 1.58-bit Z/256Z + Softmax-free Tsallis-16 `.uor-r4.bin` (UOR4 v3) checkpoint
that runs directly inside the UOR-R4 Browser Studio via WebGPU `countOneBits()` / WASM `i32.popcnt`
(0 MatMul, 0 Softmax, ~1.7 GB active GPU VRAM because the PLE lookup table stays in CPU RAM!).

Designed specifically for a SINGLE 24 GB NVIDIA RTX 4090 (`wick`) + local ZFS 1B-token corpus:
  1. Drops multimodal vision/audio towers immediately (text backbone only).
  2. Offloads frozen 1.58-bit `embed_tokens_per_layer` (2.82B PLE params) to CPU RAM (saves 5.6 GB VRAM!).
  3. Quantizes all text linear projections + tied `embed_tokens` via exact Z/256Z STE
     with progressive `--alpha-warmup` ramp and bit-exact `w / clamp(scale, 1e-6)` export parity.
  4. Replaces attention Softmax with exact compact-support Tsallis-16 (`(1 + (z - z_max)/16)^16`).
  5. Uses `bf16` + gradient checkpointing + 8-bit AdamW (`bitsandbytes`) + resumable corpus cursor.
  6. Mixes 5% Gemma-4 `<|turn>...<turn|>` Studio `<tool_call>` dialogues (`web_search`, `github_clone`,
     `fs_read`, `fs_write`, `fs_list`, `run_js_sandbox`) into your 1B DeepSeek distillation stream.

Quick Start on `wick` (RTX 4090):
  pip install "torch>=2.5" "transformers>=4.52" accelerate bitsandbytes sentencepiece pyarrow numpy

  # 1. 10-second self-test (no HF download needed):
  python3 qat_gemma4_uor_r4.py --smoke-test

  # 2. Optional zero-shot export baseline (before QAT):
  python3 qat_gemma4_uor_r4.py --model google/gemma-4-E4B-it --export-only --out gemma4-e4b-zeroshot.uor-r4.bin

  # 3. Full 1.58-bit QAT + Tsallis-16 + Studio Tool-Use run on your ZFS 1B DeepSeek corpus:
  python3 qat_gemma4_uor_r4.py \\
      --model google/gemma-4-E4B-it \\
      --data-dir /mnt/zfs/deepseek-1b \\
      --out gemma4-e4b-uor-r4.uor-r4.bin \\
      --planes 1 \\
      --seq-len 1024 \\
      --batch-size 1 \\
      --grad-accum 16 \\
      --max-steps 8000 \\
      --alpha-warmup 500 \\
      --lr 1e-4 \\
      --save-every 1000
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

UOR4_MAGIC = 0x34524F55  # "UOR4" little-endian
UOR4_VERSION_GEMMA4 = 3


# ---------------------------------------------------------------------------
# 1. Exact Z/256Z 1.58-bit (1-plane) / 3-plane STE & Bit-Exact Exporter
#    Guaranteed B2 (tied embed quantized) & B4 (identical w / clamp(scale, 1e-6)) parity!
# ---------------------------------------------------------------------------

@torch.no_grad()
def _quantize_z256_nograd(
    w: torch.Tensor,
    num_planes: int = 1,
    chunk_rows: int = 16384,
) -> torch.Tensor:
    """
    Computes exact Z/256Z quantized weight tensor under `torch.no_grad()` in row chunks
    so huge tied vocab matrices (262,144 x 2,560) peak at ~0.35 GB temp instead of ~9 GB.
    Matches `pack_ternary_matrix_z256` bit-for-bit.
    """
    rows, cols = w.shape
    blocks = (cols + 31) // 32
    pad = blocks * 32 - cols

    def _quant_block(sub: torch.Tensor) -> torch.Tensor:
        r = sub.shape[0]
        w_f = sub.float()
        if pad > 0:
            w_f = F.pad(w_f, (0, pad))
        w_blk = w_f.view(r, blocks, 32)
        if num_planes == 1:
            scale = w_blk.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
            q = torch.round(w_blk / scale).clamp(-1.0, 1.0)
        else:
            scale = (w_blk.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-6)
            q = torch.round(w_blk / scale).clamp(-7.0, 7.0)
        return (q * scale).view(r, blocks * 32)[:, :cols].to(w.dtype)

    if rows <= chunk_rows:
        return _quant_block(w)

    w_q = torch.empty_like(w)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        w_q[start:end] = _quant_block(w[start:end])
    return w_q


def ste_quantize_z256(
    w: torch.Tensor,
    num_planes: int = 1,
    alpha: float = 1.0,
    chunk_rows: int = 16384,
) -> torch.Tensor:
    """Straight-Through Estimator matching `pack_ternary_matrix_z256` bit-for-bit."""
    if alpha <= 0.0:
        return w
    w_q = _quantize_z256_nograd(w, num_planes=num_planes, chunk_rows=chunk_rows)
    if not w.requires_grad:
        if alpha >= 1.0:
            return w_q
        return w_q.mul_(alpha).add_(w, alpha=1.0 - alpha)
    with torch.no_grad():
        delta = w_q.sub_(w)
        if alpha < 1.0:
            delta.mul_(alpha)
    return w + delta


def chunked_lm_head_loss(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    lm_head_module: nn.Module,
    final_softcap: float = 30.0,
    grad_accum: int = 1,
    chunk_tokens: int = 128,
    amp_enabled: bool = False,
    teacher_topk_ids: Optional[torch.Tensor] = None,
    teacher_topk_logits: Optional[torch.Tensor] = None,
    kl_alpha: float = 0.0,
    kl_temp: float = 2.0,
) -> float:
    """
    Memory-safe exact lm_head + softcap + (CE or Top-K KL + CE) forward & backward:
      1. Quantizes `lm_head` weight ONCE in 16k-row chunks under `torch.no_grad()` (~0.35 GB temp).
      2. Computes logits + softcap + CE/KL in `chunk_tokens`-sized slices (~0.2 GB instead of ~3.2 GB).
      3. When `teacher_topk_ids` & `teacher_topk_logits` are provided with `kl_alpha > 0`,
         computes full-vocab normalized student log-softmax against teacher top-k distribution at
         temperature `kl_temp` (scaled by `T^2`) blended as `kl_alpha * KL + (1 - kl_alpha) * CE`.
      4. Frees temporary quantized `lm_head` weight BEFORE backpropagating through the 42-layer backbone.
      5. Bit-exact loss and exact STE gradients for both `--freeze-embed` ON and OFF (including tied weights).
    Returns the unscaled mean loss (float) for logging.
    """
    h_flat = hidden.reshape(-1, hidden.size(-1))
    t_flat = targets.reshape(-1)
    total_tokens = int(h_flat.size(0))
    valid_tokens = int((t_flat != -100).sum().item())
    denom = float(max(1, valid_tokens) * max(1, grad_accum))

    has_kl = (
        teacher_topk_ids is not None
        and teacher_topk_logits is not None
        and kl_alpha > 0.0
    )
    tk_ids_flat = teacher_topk_ids.reshape(total_tokens, -1) if has_kl else None
    tk_logits_flat = teacher_topk_logits.reshape(total_tokens, -1) if has_kl else None
    temp = float(max(kl_temp, 1e-3))

    is_ternary = isinstance(lm_head_module, TernaryLinearQAT)
    w_raw = lm_head_module.weight
    bias = getattr(lm_head_module, "bias", None)
    need_w_grad = bool(w_raw.requires_grad)
    quantize_acts = bool(is_ternary and lm_head_module.qat_state.quantize_acts and lm_head_module.qat_state.alpha > 0.0)

    with torch.no_grad():
        if is_ternary and lm_head_module.qat_state.alpha > 0.0:
            alpha = lm_head_module.qat_state.alpha
            w_eff = _quantize_z256_nograd(w_raw, num_planes=lm_head_module.qat_state.num_planes)
            if alpha < 1.0:
                w_eff.mul_(alpha).add_(w_raw.detach(), alpha=1.0 - alpha)
        else:
            w_eff = w_raw.detach()

    w_for_linear = w_eff.detach().requires_grad_(True) if need_w_grad else w_eff
    h_grad_flat = torch.empty_like(h_flat)
    total_loss_sum = 0.0

    for start in range(0, total_tokens, chunk_tokens):
        end = min(start + chunk_tokens, total_tokens)
        h_c = h_flat[start:end].detach().requires_grad_(True)
        t_c = t_flat[start:end]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            h_in = ste_quantize_activations_6bit(h_c) if quantize_acts else h_c
            logits_c = F.linear(h_in, w_for_linear, bias)
            if final_softcap > 0.0:
                logits_c = final_softcap * torch.tanh(logits_c / final_softcap)
            logits_c_f = logits_c.float()
            ce_sum_c = F.cross_entropy(
                logits_c_f, t_c, ignore_index=-100, reduction="sum"
            )
            if has_kl and tk_ids_flat is not None and tk_logits_flat is not None:
                tk_ids_c = tk_ids_flat[start:end].long()
                tk_logits_c = tk_logits_flat[start:end].float()
                s_log_probs_k = F.log_softmax(logits_c_f / temp, dim=-1).gather(-1, tk_ids_c)
                t_log_probs_k = F.log_softmax(tk_logits_c / temp, dim=-1)
                t_probs_k = t_log_probs_k.exp()
                kl_per_tok = (t_probs_k * (t_log_probs_k - s_log_probs_k)).sum(dim=-1) * (temp * temp)
                valid_c = (t_c != -100).float()
                kl_sum_c = (kl_per_tok * valid_c).sum()
                loss_sum_c = kl_alpha * kl_sum_c + (1.0 - kl_alpha) * ce_sum_c
                del tk_ids_c, tk_logits_c, s_log_probs_k, t_log_probs_k, t_probs_k, kl_per_tok, valid_c, kl_sum_c
            else:
                loss_sum_c = ce_sum_c
            loss_scaled_c = loss_sum_c / denom
        loss_scaled_c.backward()
        h_grad_flat[start:end] = h_c.grad
        total_loss_sum += float(loss_sum_c.detach().item())
        del logits_c, logits_c_f, ce_sum_c, loss_sum_c, loss_scaled_c, h_c

    if need_w_grad and w_for_linear.grad is not None:
        if w_raw.grad is None:
            w_raw.grad = w_for_linear.grad.to(w_raw.dtype)
        else:
            w_raw.grad.add_(w_for_linear.grad.to(w_raw.dtype))

    # Free the 1.25 GiB temporary quantized lm_head BEFORE backbone checkpointed backward!
    del w_for_linear, w_eff

    if hidden.requires_grad:
        hidden.backward(h_grad_flat.view_as(hidden))
    del h_grad_flat

    return total_loss_sum / float(max(1, valid_tokens))


def ste_quantize_activations_6bit(x: torch.Tensor) -> torch.Tensor:
    """Optional 6-bit per-32-block activation STE matching WebGPU `GPU_ACT_PLANES_STRIDE = 7`."""
    orig_shape = x.shape
    cols = orig_shape[-1]
    blocks = (cols + 31) // 32
    pad = blocks * 32 - cols
    xf = x.float().reshape(-1, cols)
    if pad > 0:
        xf = F.pad(xf, (0, pad))
    xb = xf.view(-1, blocks, 32)
    scale = (xb.abs().amax(dim=-1, keepdim=True) / 63.0).clamp(min=1e-12)
    q = torch.round(xb / scale).clamp(-63.0, 63.0)
    xq = (q * scale).view(-1, blocks * 32)[:, :cols].reshape(orig_shape).to(x.dtype)
    return x + (xq - x).detach()


class QatState:
    """Shared mutable handle so the training loop can smoothly ramp STE alpha 0 -> 1."""
    def __init__(self, num_planes: int = 1, alpha: float = 1.0, quantize_acts: bool = False):
        self.num_planes = num_planes
        self.alpha = alpha
        self.quantize_acts = quantize_acts


class TernaryLinearQAT(nn.Module):
    """Drop-in replacement for `nn.Linear` using Z/256Z STE weights (and optional 6-bit act STE)."""
    def __init__(self, orig: nn.Linear, state: QatState):
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.weight = orig.weight
        self.bias = orig.bias
        self.qat_state = state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_state.quantize_acts and self.qat_state.alpha > 0.0:
            x = ste_quantize_activations_6bit(x)
        w_eff = ste_quantize_z256(self.weight, self.qat_state.num_planes, self.qat_state.alpha)
        return F.linear(x, w_eff, self.bias)


def _as_float_scalar(val: Any, default: float) -> float:
    if val is None:
        return float(default)
    if isinstance(val, torch.Tensor):
        return float(val.detach().float().item())
    return float(val)


class TernaryEmbeddingQAT(nn.Module):
    """Drop-in replacement for Gemma-4 `embed_tokens` ensuring B2 parity (lookup == tied LM head!)."""
    def __init__(self, orig: nn.Embedding, state: QatState):
        super().__init__()
        self.num_embeddings = orig.num_embeddings
        self.embedding_dim = orig.embedding_dim
        self.padding_idx = orig.padding_idx
        self.embed_scale = _as_float_scalar(getattr(orig, "embed_scale", None), math.sqrt(orig.embedding_dim))
        self.weight = orig.weight
        self.qat_state = state

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Quantize only the unique active rows when possible to save VRAM during embedding lookup!
        if self.qat_state.alpha <= 0.0:
            emb = F.embedding(input_ids, self.weight, self.padding_idx)
        else:
            unique_ids, inv = torch.unique(input_ids, return_inverse=True)
            rows = self.weight.index_select(0, unique_ids)
            q_rows = ste_quantize_z256(rows, self.qat_state.num_planes, self.qat_state.alpha)
            emb = q_rows.index_select(0, inv.view(-1)).view(*input_ids.shape, self.embedding_dim)
        return emb * self.embed_scale


class CpuOffloadedFrozenPLE(nn.Module):
    """
    Keeps Gemma-4's massive 2.82B-param `embed_tokens_per_layer` in CPU RAM (pre-quantized to Z/256Z)
    so it consumes ZERO RTX 4090 VRAM (saves 5.6 GB!) while matching browser serving bit-for-bit.
    """
    def __init__(self, orig: nn.Embedding, num_planes: int = 1):
        super().__init__()
        self.num_embeddings = orig.num_embeddings
        self.embedding_dim = orig.embedding_dim
        self.padding_idx = orig.padding_idx
        self.embed_scale = _as_float_scalar(getattr(orig, "embed_scale", None), 1.0)
        # Pre-quantize row-by-row on CPU in-place (avoids 11 GB FP32 RAM spike on 2.82B PLE!)
        with torch.no_grad():
            src = orig.weight.detach()
            if src.device.type == "cpu" and src.dtype == torch.bfloat16:
                w_cpu = src
            else:
                w_cpu = src.to("cpu", dtype=torch.bfloat16)
            chunk = 8192
            for start in range(0, w_cpu.shape[0], chunk):
                end = min(start + chunk, w_cpu.shape[0])
                w_cpu[start:end] = _quantize_z256_nograd(w_cpu[start:end], num_planes=num_planes, chunk_rows=chunk)
            self.weight_cpu = w_cpu

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        dev = input_ids.device
        ids_cpu = input_ids.detach().to("cpu")
        out = F.embedding(ids_cpu, self.weight_cpu, self.padding_idx)
        return (out * self.embed_scale).to(dev, non_blocking=True)


class CpuOffloadedFloatPLE(nn.Module):
    """
    Keeps the unquantized BF16 teacher `embed_tokens_per_layer` (2.82B params) in CPU RAM
    during `--cache-teacher-logits` so the full FP16/BF16 Gemma-4 teacher fits easily on a 24 GB 4090.
    """
    def __init__(self, orig: nn.Embedding):
        super().__init__()
        self.num_embeddings = orig.num_embeddings
        self.embedding_dim = orig.embedding_dim
        self.padding_idx = orig.padding_idx
        self.embed_scale = _as_float_scalar(getattr(orig, "embed_scale", None), 1.0)
        with torch.no_grad():
            src = orig.weight.detach()
            self.weight_cpu = src if (src.device.type == "cpu" and src.dtype == torch.bfloat16) else src.to("cpu", dtype=torch.bfloat16)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        dev = input_ids.device
        ids_cpu = input_ids.detach().to("cpu")
        out = F.embedding(ids_cpu, self.weight_cpu, self.padding_idx)
        return (out * self.embed_scale).to(dev, non_blocking=True)


def pack_ternary_matrix_z256(
    w_tensor: torch.Tensor,
    num_planes: int = 1,
    chunk_rows: int = 8192,
) -> Dict[str, Any]:
    """
    Vectorized chunked NumPy packer producing exact UOR-R4 Z/256Z bit-planes:
      - 1-plane: 2 x uint32/block [sign, m0] + 1 x float32 scale/block (exact `w / clamp(scale, 1e-6)`)
      - 3-plane: 4 x uint32/block [sign, m0, m1, m2] + 1 x float32 scale/block
    Chunks rows > 8192 so 2.82B PLE export stays under ~1 GB temp RAM instead of ~34 GB!
    Matches `packFloatMatrixToTernaryBitPlanes` & `ste_quantize_z256` bit-for-bit.
    """
    rows, cols = int(w_tensor.shape[0]), int(w_tensor.shape[1])
    blocks = (cols + 31) // 32
    pad = blocks * 32 - cols
    bit_shifts = np.arange(32, dtype=np.uint32)

    packed_parts: List[bytes] = []
    scales_parts: List[bytes] = []
    sig_pow_sum = 0.0
    err_pow_sum = 0.0
    zero_count = 0
    diag_elems = 0
    diag_limit = min(rows, 4096)

    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        r_len = end - start
        w = w_tensor[start:end].detach().to("cpu", dtype=torch.float32).numpy()
        if pad > 0:
            w_pad = np.pad(w, ((0, 0), (0, pad)), mode="constant")
        else:
            w_pad = w

        blk = w_pad.reshape(r_len, blocks, 32)
        if num_planes == 1:
            scales = np.maximum(np.mean(np.abs(blk), axis=-1), 1e-6).astype(np.float32)
            q = np.clip(np.rint(blk / scales[..., None]), -1.0, 1.0).astype(np.int32)
        else:
            scales = np.maximum(np.max(np.abs(blk), axis=-1) / 7.0, 1e-6).astype(np.float32)
            q = np.clip(np.rint(blk / scales[..., None]), -7.0, 7.0).astype(np.int32)

        if pad > 0:
            q[:, -1, 32 - pad:] = 0

        if start < diag_limit:
            take = min(r_len, diag_limit - start)
            recon = q[:take].astype(np.float32) * scales[:take, :, None]
            orig = blk[:take]
            sig_pow_sum += float(np.sum(orig * orig))
            err_pow_sum += float(np.sum((orig - recon) ** 2))
            zero_count += int(np.sum(q[:take] == 0))
            diag_elems += int(orig.size)

        mag = np.abs(q).astype(np.uint32)
        sign_flag = (q < 0).astype(np.uint32)
        sign_word = np.bitwise_or.reduce(sign_flag << bit_shifts, axis=-1)
        m0_word = np.bitwise_or.reduce((mag & 1) << bit_shifts, axis=-1)

        if num_planes == 1:
            packed = np.stack([sign_word, m0_word], axis=-1).astype(np.uint32).reshape(-1)
        else:
            m1_word = np.bitwise_or.reduce(((mag >> 1) & 1) << bit_shifts, axis=-1)
            m2_word = np.bitwise_or.reduce(((mag >> 2) & 1) << bit_shifts, axis=-1)
            packed = np.stack([sign_word, m0_word, m1_word, m2_word], axis=-1).astype(np.uint32).reshape(-1)

        packed_parts.append(np.ascontiguousarray(packed, dtype="<u4").tobytes())
        scales_parts.append(np.ascontiguousarray(scales.reshape(-1), dtype="<f4").tobytes())

    sig_pow = sig_pow_sum / max(diag_elems, 1)
    err_pow = err_pow_sum / max(diag_elems, 1)
    snr_db = 10.0 * math.log10(max(sig_pow, 1e-12) / max(err_pow, 1e-12))
    zero_frac = float(zero_count) / float(max(diag_elems, 1))

    return {
        "rows": rows,
        "cols": cols,
        "blocksPerRow": int(blocks),
        "numPlanes": int(num_planes),
        "snrDb": round(snr_db, 2),
        "zeroFraction": round(zero_frac, 4),
        "packed_bytes": b"".join(packed_parts),
        "scales_bytes": b"".join(scales_parts),
    }


# ---------------------------------------------------------------------------
# 2. Softmax-Free Tsallis-16 Attention Registration for HuggingFace Gemma-4
# ---------------------------------------------------------------------------

def uor_tsallis16_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float = 1.0,
    dropout: float = 0.0,
    softcap: Optional[float] = None,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Exact differentiable Softmax-free Tsallis-16 attention matching WebGPU/WASM Q15 kernel:
      u = clamp(1 + (z - z_max) / 16, 0, 1)
      w = u^16 / sum(u^16)

    Transformers 5.27 passes attention_mask=None to custom attention functions and expects
    the kernel itself to enforce causal masking and per-layer sliding_window bounds.
    """
    bsz, num_heads, q_len, head_dim = query.shape
    k_len = key.shape[-2]
    num_kv_heads = key.shape[1]
    if num_kv_heads != num_heads:
        n_rep = num_heads // num_kv_heads
        key = key[:, :, None, :, :].expand(bsz, num_kv_heads, n_rep, k_len, head_dim).reshape(
            bsz, num_heads, k_len, head_dim
        )
        value = value[:, :, None, :, :].expand(bsz, num_kv_heads, n_rep, k_len, head_dim).reshape(
            bsz, num_heads, k_len, head_dim
        )

    scores = torch.matmul(query, key.transpose(-1, -2)) * scaling
    if softcap is not None and softcap > 0:
        scores = softcap * torch.tanh(scores / softcap)

    scores_f = scores.float()

    # Always enforce causal + optional sliding-window bounds (transformers 5.27 passes attention_mask=None)
    is_causal = bool(kwargs.get("is_causal", getattr(module, "is_causal", True)))
    sw_raw = kwargs["sliding_window"] if "sliding_window" in kwargs else getattr(module, "sliding_window", None)
    sliding_window = int(sw_raw) if sw_raw is not None else 0

    q_pos = torch.arange(q_len, device=scores_f.device)[:, None] + (k_len - q_len)
    k_pos = torch.arange(k_len, device=scores_f.device)[None, :]
    if is_causal:
        allowed = k_pos <= q_pos
    else:
        allowed = torch.ones((q_len, k_len), dtype=torch.bool, device=scores_f.device)
    if sliding_window > 0:
        allowed = allowed & ((q_pos - k_pos) < sliding_window)
    allowed_mask = allowed[None, None, :, :]

    if attention_mask is not None:
        am = attention_mask[:, :, :, :k_len]
        if am.dtype == torch.bool:
            allowed_mask = allowed_mask & am
        else:
            scores_f = scores_f + am.float()
            allowed_mask = allowed_mask & (am > -1e4)

    # Mask disallowed entries BEFORE z_max so future/out-of-window logits never affect z_max or weights
    scores_f = scores_f.masked_fill(~allowed_mask, -1e9)
    z_max = scores_f.amax(dim=-1, keepdim=True)
    u = (1.0 + (scores_f - z_max) * (1.0 / 16.0)).clamp(0.0, 1.0)
    u = u.masked_fill(~allowed_mask, 0.0)
    u2 = u * u
    u4 = u2 * u2
    u8 = u4 * u4
    w = (u8 * u8).masked_fill(~allowed_mask, 0.0)
    attn_weights = (w / w.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(value.dtype)
    if dropout > 0.0 and module.training:
        attn_weights = F.dropout(attn_weights, p=dropout, training=True)

    attn_out = torch.matmul(attn_weights, value)
    attn_out = attn_out.transpose(1, 2).contiguous()
    return attn_out, None


def register_tsallis16_attention() -> bool:
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        ALL_ATTENTION_FUNCTIONS["uor_tsallis16"] = uor_tsallis16_attention
        return True
    except Exception as exc:
        print(f"[warn] Could not register ALL_ATTENTION_FUNCTIONS['uor_tsallis16']: {exc}")
        return False


# ---------------------------------------------------------------------------
# 3. Gemma-4 Model Patcher (Text-Only Extraction + 1.58-bit STE + CPU PLE)
# ---------------------------------------------------------------------------

def get_text_backbone_and_head(model: nn.Module) -> Tuple[nn.Module, nn.Module, Any]:
    """
    Extracts `(text_model, lm_head, text_config)` from either:
      - `Gemma4ForConditionalGeneration` (`model.model.language_model`, `model.lm_head`, `config.text_config`)
      - `Gemma4ForCausalLM` (`model.model`, `model.lm_head`, `config`)
    """
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", cfg)

    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        # Multimodal wrapper (Gemma4ForConditionalGeneration): drop vision & audio towers to save VRAM!
        for tower_name in ("vision_tower", "audio_tower", "embed_vision", "embed_audio", "multi_modal_projector"):
            if hasattr(model.model, tower_name):
                setattr(model.model, tower_name, None)
        text_model = model.model.language_model
        lm_head = model.lm_head
    elif hasattr(model, "language_model"):
        text_model = model.language_model
        lm_head = model.lm_head
    else:
        text_model = model.model
        lm_head = model.lm_head

    return text_model, lm_head, text_cfg


def patch_gemma4_for_uor_qat(
    text_model: nn.Module,
    lm_head: nn.Module,
    qat_state: QatState,
    freeze_embed: bool = False,
    cpu_offload_ple: bool = True,
) -> Dict[str, int]:
    """Wraps all text linear projections & tied embeddings in exact Z/256Z STE."""
    wrapped_linears = 0
    for parent_name, parent in list(text_model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, child_name, TernaryLinearQAT(child, qat_state))
                wrapped_linears += 1

    # Wrap embed_tokens with B2-consistent Z/256Z STE
    if hasattr(text_model, "embed_tokens") and isinstance(text_model.embed_tokens, nn.Embedding):
        orig_emb = text_model.embed_tokens
        if freeze_embed:
            orig_emb.weight.requires_grad_(False)
        text_model.embed_tokens = TernaryEmbeddingQAT(orig_emb, qat_state)

    # Wrap lm_head with Z/256Z STE (preserves tied weight object!)
    if isinstance(lm_head, nn.Linear):
        lm_head_wrapped = TernaryLinearQAT(lm_head, qat_state)
        if freeze_embed:
            lm_head_wrapped.weight.requires_grad_(False)
    else:
        lm_head_wrapped = lm_head

    # Freeze + CPU-offload 2.82B PLE lookup table so it takes 0 RTX 4090 VRAM!
    ple_offloaded = 0
    if hasattr(text_model, "embed_tokens_per_layer") and isinstance(
        text_model.embed_tokens_per_layer, nn.Embedding
    ):
        orig_ple = text_model.embed_tokens_per_layer
        orig_ple.weight.requires_grad_(False)
        if cpu_offload_ple:
            text_model.embed_tokens_per_layer = CpuOffloadedFrozenPLE(
                orig_ple, num_planes=qat_state.num_planes
            )
            ple_offloaded = 1

    return {
        "wrapped_linears": wrapped_linears,
        "lm_head_wrapped": lm_head_wrapped,
        "ple_offloaded": ple_offloaded,
    }


# ---------------------------------------------------------------------------
# 4. Gemma-4 `<|turn>...<turn|>` Formatting + Studio Tool-Use Mix + ZFS Streamer
# ---------------------------------------------------------------------------

STUDIO_SYSTEM_PROMPT = (
    "You are UOR-R4 Gemma-4 running locally inside UOR-R4 Browser Studio on 1.58-bit Z/256Z "
    "ternary bit-planes (0 MatMul, 0 Softmax via Tsallis-16). Use <tool_call>{...}</tool_call> "
    "when asked to search the web, clone GitHub repositories, inspect workspace files, or run JS code."
)

STUDIO_TOOL_DIALOGUES: List[List[Dict[str, str]]] = [
    [
        {"role": "system", "content": STUDIO_SYSTEM_PROMPT},
        {"role": "user", "content": "What architecture are you running on right now?"},
        {
            "role": "model",
            "content": (
                "I am running on UOR-R4 v3 (Gemma-4 E4B distilled into 1-plane 1.58-bit Z/256Z ternary "
                "bit-planes with hardware WebGPU countOneBits / WASM popcnt and Softmax-free Q15 Tsallis-16 "
                "sparse attention). My Per-Layer Embedding table stays in CPU RAM so active GPU VRAM stays under 2 GB."
            ),
        },
    ],
    [
        {"role": "system", "content": STUDIO_SYSTEM_PROMPT},
        {"role": "user", "content": "Search the web for WebAssembly SIMD popcnt browser benchmarks."},
        {
            "role": "model",
            "content": (
                '<tool_call>{"name": "web_search", "arguments": {"query": "WebAssembly SIMD popcnt browser benchmarks"}}</tool_call>'
            ),
        },
    ],
    [
        {"role": "system", "content": STUDIO_SYSTEM_PROMPT},
        {"role": "user", "content": "Clone https://github.com/facebookresearch/llama into the workspace and list its files."},
        {
            "role": "model",
            "content": (
                '<tool_call>{"name": "github_clone", "arguments": {"repo": "facebookresearch/llama", "dest": "llama"}}</tool_call>'
            ),
        },
    ],
    [
        {"role": "system", "content": STUDIO_SYSTEM_PROMPT},
        {"role": "user", "content": "Read src/index.ts in my workspace and check for syntax issues."},
        {
            "role": "model",
            "content": '<tool_call>{"name": "fs_read", "arguments": {"path": "src/index.ts"}}</tool_call>',
        },
    ],
    [
        {"role": "system", "content": STUDIO_SYSTEM_PROMPT},
        {"role": "user", "content": "Write a TypeScript file hello.ts that exports a fib(n) function."},
        {
            "role": "model",
            "content": (
                '<tool_call>{"name": "fs_write", "arguments": {"path": "hello.ts", '
                '"content": "export function fib(n: number): number {\\n  if (n <= 1) return n;\\n  return fib(n - 1) + fib(n - 2);\\n}\\n"}}</tool_call>'
            ),
        },
    ],
    [
        {"role": "system", "content": STUDIO_SYSTEM_PROMPT},
        {"role": "user", "content": "Compute the sum of primes below 200 using the JS sandbox."},
        {
            "role": "model",
            "content": (
                '<tool_call>{"name": "run_js_sandbox", "arguments": {"code": '
                '"let s=0; for(let n=2;n<200;n++){let p=true; for(let d=2;d*d<=n;d++) if(n%d===0){p=false;break;} if(p) s+=n;} return s;"}}</tool_call>'
            ),
        },
    ],
]


def format_gemma4_turns(messages: List[Dict[str, str]]) -> str:
    """Formats messages into exact Gemma-4 `<|turn>role\\n...<turn|>\\n` chat syntax."""
    out = ["<bos>"]
    for m in messages:
        role = m.get("role", "user").strip().lower()
        if role == "assistant":
            role = "model"
        content = str(m.get("content", "")).strip()
        if not content:
            continue
        out.append(f"<|turn>{role}\n{content}<turn|>\n")
    return "".join(out)


def record_to_gemma4_text(rec: Any) -> Optional[str]:
    """Converts diverse DeepSeek JSONL/Parquet distillation records into Gemma-4 turn text."""
    if isinstance(rec, str):
        s = rec.strip()
        return f"<bos>{s}" if s else None
    if not isinstance(rec, dict):
        return None

    if isinstance(rec.get("messages"), list) and len(rec["messages"]) > 0:
        return format_gemma4_turns(rec["messages"])

    prompt = (
        rec.get("prompt")
        or rec.get("instruction")
        or rec.get("question")
        or rec.get("input")
        or ""
    )
    reasoning = rec.get("reasoning_content") or rec.get("thought") or ""
    answer = (
        rec.get("response")
        or rec.get("output")
        or rec.get("answer")
        or rec.get("completion")
        or rec.get("content")
        or ""
    )
    if prompt and (answer or reasoning):
        model_body = f"<|thought>\n{reasoning.strip()}\n<thought|>{answer.strip()}" if reasoning else str(answer).strip()
        return format_gemma4_turns([
            {"role": "user", "content": str(prompt).strip()},
            {"role": "model", "content": model_body},
        ])

    text = rec.get("text")
    if isinstance(text, str) and text.strip():
        return f"<bos>{text.strip()}"
    return None


class ResumableCorpusStreamer:
    """Streams ZFS DeepSeek JSONL / JSONL.GZ / Parquet / TXT with exact B5 resumable cursor."""
    def __init__(
        self,
        data_dir: str,
        tokenizer: Any,
        seq_len: int,
        tool_mix_ratio: float = 0.05,
        seed: int = 42,
        start_file_idx: int = 0,
        start_record_idx: int = 0,
    ):
        self.files = self._discover_files(data_dir)
        if not self.files:
            raise FileNotFoundError(f"No .jsonl/.jsonl.gz/.parquet/.txt files found under {data_dir}")
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.tool_mix_ratio = tool_mix_ratio
        self.rng = random.Random(seed)
        self.file_idx = start_file_idx % len(self.files)
        self.record_idx = start_record_idx
        self.epoch = 0

    @staticmethod
    def _discover_files(data_dir: str) -> List[Path]:
        root = Path(data_dir)
        if root.is_file():
            return [root]
        exts = (".jsonl", ".jsonl.gz", ".parquet", ".txt")
        found = [p for p in sorted(root.rglob("*")) if p.is_file() and any(p.name.endswith(e) for e in exts)]
        return found

    def _iter_file_records(self, path: Path) -> Iterator[Any]:
        name = path.name.lower()
        if name.endswith(".parquet"):
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=2048):
                for row in batch.to_pylist():
                    yield row
        elif name.endswith(".jsonl.gz"):
            with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        elif name.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        else:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                buf: List[str] = []
                for line in f:
                    buf.append(line)
                    if len(buf) >= 32:
                        yield "".join(buf)
                        buf.clear()
                if buf:
                    yield "".join(buf)

    def iter_token_blocks(self) -> Iterator[List[int]]:
        token_buf: List[int] = []
        eos_id = getattr(self.tokenizer, "eos_token_id", None) or 1

        while True:
            path = self.files[self.file_idx]
            skip = self.record_idx
            for idx, rec in enumerate(self._iter_file_records(path)):
                if idx < skip:
                    continue
                self.record_idx = idx + 1

                if self.rng.random() < self.tool_mix_ratio:
                    dlg = self.rng.choice(STUDIO_TOOL_DIALOGUES)
                    tool_txt = format_gemma4_turns(dlg)
                    ids = self.tokenizer.encode(tool_txt, add_special_tokens=False)
                    token_buf.extend(ids)
                    token_buf.append(eos_id)

                txt = record_to_gemma4_text(rec)
                if not txt:
                    continue
                ids = self.tokenizer.encode(txt, add_special_tokens=False)
                if not ids:
                    continue
                token_buf.extend(ids)
                token_buf.append(eos_id)

                while len(token_buf) >= self.seq_len + 1:
                    block = token_buf[: self.seq_len + 1]
                    del token_buf[: self.seq_len]
                    yield block

            self.record_idx = 0
            self.file_idx = (self.file_idx + 1) % len(self.files)
            if self.file_idx == 0:
                self.epoch += 1


# ---------------------------------------------------------------------------
# 4b. Pre-Cached FP16 Teacher Top-K Logits (Zero Dual-Model VRAM Overhead!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_chunked_teacher_topk(
    hidden: torch.Tensor,
    lm_head_module: nn.Module,
    top_k: int = 64,
    final_softcap: float = 30.0,
    chunk_tokens: int = 128,
    amp_enabled: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes exact FP16/BF16 teacher top-k token IDs (int32) and post-softcap logits (float16)
    in `chunk_tokens` slices so peak VRAM stays tiny (~70 MB) on a 24 GB GPU.
    """
    bsz, seq_len, h_dim = hidden.shape
    h_flat = hidden.reshape(-1, h_dim)
    total_tokens = int(h_flat.size(0))
    w = lm_head_module.weight
    bias = getattr(lm_head_module, "bias", None)
    k = min(int(top_k), int(w.shape[0]))

    out_ids = torch.empty((total_tokens, k), dtype=torch.int32, device="cpu")
    out_logits = torch.empty((total_tokens, k), dtype=torch.float16, device="cpu")

    for start in range(0, total_tokens, chunk_tokens):
        end = min(start + chunk_tokens, total_tokens)
        h_c = h_flat[start:end]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits_c = F.linear(h_c, w, bias)
            if final_softcap > 0.0:
                logits_c = final_softcap * torch.tanh(logits_c / final_softcap)
        vals, idx = torch.topk(logits_c.float(), k=k, dim=-1, largest=True, sorted=True)
        out_ids[start:end] = idx.to(device="cpu", dtype=torch.int32)
        out_logits[start:end] = vals.to(device="cpu", dtype=torch.float16)
        del logits_c, vals, idx

    return out_ids.view(bsz, seq_len, k), out_logits.view(bsz, seq_len, k)


def _load_gemma4_causal_lm(
    model_name: str,
    text_attn: str = "sdpa",
    log_prefix: str = "[init]",
) -> nn.Module:
    """
    Loads a Gemma-4 multimodal checkpoint safely across transformers 5.x.
    Gemma4AudioModel rejects global `attn_implementation="sdpa"`, so for non-custom
    attention backends we request `sdpa` on `text_config` only and `eager` on the
    unused `audio_config`/`vision_config` towers, falling back cleanly to `"eager"`.
    """
    from transformers import AutoModelForCausalLM

    if text_attn == "uor_tsallis16":
        print(f"{log_prefix} Loading {model_name} (bf16, attn_implementation=uor_tsallis16)...")
        return AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="uor_tsallis16",
            low_cpu_mem_usage=True,
        )

    if text_attn == "eager":
        print(f"{log_prefix} Loading {model_name} (bf16, attn_implementation=eager)...")
        return AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        )

    attempts: List[Tuple[str, Any]] = [
        (
            "dict(text=sdpa, audio=eager, vision=eager)",
            {"text_config": "sdpa", "audio_config": "eager", "vision_config": "eager"},
        ),
        (
            "dict(root=eager, text=sdpa, audio=eager, vision=eager)",
            {"": "eager", "text_config": "sdpa", "audio_config": "eager", "vision_config": "eager"},
        ),
        (
            "eager",
            "eager",
        ),
    ]
    last_err: Optional[Exception] = None
    for label, attn_impl in attempts:
        try:
            print(f"{log_prefix} Loading {model_name} (bf16, attn_implementation={label})...")
            return AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_impl,
                low_cpu_mem_usage=True,
            )
        except (ValueError, TypeError, KeyError) as exc:
            print(f"{log_prefix} attn_implementation={label} rejected ({exc}); trying fallback...")
            last_err = exc
    raise RuntimeError(f"Failed to load {model_name}: {last_err}") from last_err


def cache_teacher_topk_logits(
    model_name: str,
    data_dir: str,
    cache_dir: str,
    seq_len: int,
    num_blocks: int,
    top_k: int = 64,
    shard_size: int = 256,
    tool_mix_ratio: float = 0.05,
    chunk_tokens: int = 128,
    seed: int = 42,
    cpu_offload_ple: bool = True,
    teacher_attn: str = "auto",
) -> None:
    """
    Runs the unquantized FP16/BF16 Gemma-4 teacher (standard Softmax, 0 ternary STE)
    one sequence at a time and writes sharded `(tokens, topk_ids, topk_logits)` `.pt` files
    to `cache_dir` so teacher and student never occupy RTX 4090 VRAM simultaneously.
    """
    from transformers import AutoTokenizer

    out_root = Path(cache_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_on = device.type == "cuda"

    requested_attn = "eager" if teacher_attn == "eager" else "sdpa"
    print(
        f"[kl-cache] Caching FP16/BF16 teacher {model_name} (teacher_attn={teacher_attn}) "
        f"-> {num_blocks} blocks (seq_len={seq_len}, top_k={top_k}, shard_size={shard_size}, tool_mix={tool_mix_ratio})..."
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = _load_gemma4_causal_lm(model_name, text_attn=requested_attn, log_prefix="[kl-cache]")
    text_model, lm_head, text_cfg = get_text_backbone_and_head(model)
    if cpu_offload_ple and hasattr(text_model, "embed_tokens_per_layer") and isinstance(
        text_model.embed_tokens_per_layer, nn.Embedding
    ):
        text_model.embed_tokens_per_layer = CpuOffloadedFloatPLE(text_model.embed_tokens_per_layer)
        print("[kl-cache] Offloaded unquantized BF16 teacher PLE to CPU RAM.")

    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = False

    # Reclaim CPU RAM from dropped multimodal vision/audio towers before moving text backbone to GPU
    del model
    gc.collect()

    text_model.eval()
    lm_head.eval()
    text_model.to(device)
    lm_head.to(device)

    actual_text_attn = getattr(text_cfg, "_attn_implementation", requested_attn)
    vram_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[kl-cache] Teacher ready on {device} | text_attn={actual_text_attn} | VRAM={vram_gb:.2f} GB")

    final_softcap = float(_safe_cfg_attr(text_cfg, "final_logit_softcapping", 30.0) or 0.0)
    streamer = ResumableCorpusStreamer(
        data_dir=data_dir,
        tokenizer=tokenizer,
        seq_len=seq_len,
        tool_mix_ratio=tool_mix_ratio,
        seed=seed,
    )
    block_iter = streamer.iter_token_blocks()

    num_shards = (num_blocks + shard_size - 1) // shard_size
    shard_files: List[str] = []
    t0 = time.time()
    blocks_written = 0

    for shard_idx in range(num_shards):
        take = min(shard_size, num_blocks - shard_idx * shard_size)
        shard_name = f"shard_{shard_idx:05d}.pt"
        shard_path = out_root / shard_name

        # Advance corpus deterministically even when skipping already-completed shards on resume
        raw_blocks = [next(block_iter) for _ in range(take)]
        if shard_path.exists():
            shard_files.append(shard_name)
            blocks_written += take
            print(f"[kl-cache] Skipping existing {shard_name} ({blocks_written}/{num_blocks} blocks)")
            continue

        tok_buf = torch.empty((take, seq_len + 1), dtype=torch.int32)
        ids_buf = torch.empty((take, seq_len, top_k), dtype=torch.int32)
        log_buf = torch.empty((take, seq_len, top_k), dtype=torch.float16)

        with torch.no_grad():
            for i, blk in enumerate(raw_blocks):
                tok_buf[i] = torch.tensor(blk, dtype=torch.int32)
                inp = torch.tensor([blk[:-1]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                    outputs = text_model(input_ids=inp, use_cache=False)
                    hidden = outputs.last_hidden_state
                tk_ids, tk_logits = compute_chunked_teacher_topk(
                    hidden=hidden,
                    lm_head_module=lm_head,
                    top_k=top_k,
                    final_softcap=final_softcap,
                    chunk_tokens=chunk_tokens,
                    amp_enabled=amp_on,
                )
                ids_buf[i] = tk_ids[0]
                log_buf[i] = tk_logits[0]
                del outputs, hidden, inp, tk_ids, tk_logits

        tmp_path = out_root / f"{shard_name}.tmp"
        torch.save(
            {
                "tokens": tok_buf,
                "topk_ids": ids_buf,
                "topk_logits": log_buf,
            },
            tmp_path,
        )
        os.replace(tmp_path, shard_path)
        shard_files.append(shard_name)
        blocks_written += take
        dt = max(time.time() - t0, 1e-3)
        print(
            f"[kl-cache] Saved {shard_name} ({blocks_written}/{num_blocks} blocks | "
            f"{blocks_written * seq_len / dt:,.0f} tok/s | {shard_path.stat().st_size / (1024 * 1024):.1f} MB)"
        )

    total_mb = sum((out_root / sf).stat().st_size for sf in shard_files) / (1024 * 1024)
    manifest = {
        "format": "uor-r4-teacher-topk-v1",
        "teacher_model": model_name,
        "seq_len": seq_len,
        "top_k": top_k,
        "final_softcap": final_softcap,
        "num_blocks": blocks_written,
        "shard_size": shard_size,
        "shards": shard_files,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[kl-cache] DONE -> {out_root} ({blocks_written} blocks across {len(shard_files)} shards, "
        f"{total_mb:.1f} MB total, {time.time() - t0:.1f}s)"
    )


class CachedTeacherLogitStreamer:
    """Streams `(tokens, topk_ids, topk_logits)` tuples from pre-cached teacher shards with resume support."""
    def __init__(
        self,
        cache_dir: str,
        seed: int = 42,
        start_shard_idx: int = 0,
        start_item_idx: int = 0,
    ):
        self.root = Path(cache_dir)
        manifest_path = self.root / "manifest.json"
        if manifest_path.exists():
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.shards = [self.root / s for s in self.manifest.get("shards", [])]
        else:
            self.manifest = {}
            self.shards = sorted(self.root.glob("shard_*.pt"))
        if not self.shards:
            raise FileNotFoundError(f"No teacher cache shards found under {cache_dir}")
        self.seed = seed
        self.file_idx = start_shard_idx % len(self.shards)
        self.record_idx = start_item_idx
        self.epoch = 0

    def iter_kl_blocks(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        while True:
            shard_order = list(range(len(self.shards)))
            if self.epoch > 0:
                random.Random(self.seed + self.epoch).shuffle(shard_order)

            start_pos = self.file_idx if self.epoch == 0 else 0
            for pos in range(start_pos, len(shard_order)):
                self.file_idx = pos
                shard_path = self.shards[shard_order[pos]]
                data = torch.load(shard_path, map_location="cpu", weights_only=True)
                tokens = data["tokens"]
                topk_ids = data["topk_ids"]
                topk_logits = data["topk_logits"]
                n = int(tokens.shape[0])

                item_order = list(range(n))
                if self.epoch > 0:
                    random.Random(self.seed + self.epoch * 9973 + pos).shuffle(item_order)

                skip = self.record_idx
                for i in range(skip, n):
                    self.record_idx = i + 1
                    idx = item_order[i]
                    yield tokens[idx], topk_ids[idx], topk_logits[idx]

                self.record_idx = 0
                del data, tokens, topk_ids, topk_logits

            self.file_idx = 0
            self.epoch += 1


# ---------------------------------------------------------------------------
# 5. Exact UOR4 v3 Binary Exporter (Byte-Exact Match with `deserializeUorR4Binary`)
# ---------------------------------------------------------------------------

def _get_layer_cfg(text_cfg: Any, layer_idx: int) -> Any:
    """Safely retrieves per-layer config in transformers >= 5.27 without raising on global ambiguous attrs."""
    if text_cfg is None:
        return None
    for getter_name in ("get_layer_config",):
        getter = getattr(text_cfg, getter_name, None)
        if callable(getter):
            try:
                lc = getter(layer_idx)
                if lc is not None:
                    return lc
            except Exception:
                pass
    for list_name in ("layer_configs", "layers_config"):
        try:
            lcs = getattr(text_cfg, list_name, None)
            if isinstance(lcs, (list, tuple)) and 0 <= layer_idx < len(lcs):
                return lcs[layer_idx]
        except Exception:
            pass
    return None


def _safe_cfg_attr(cfg: Any, name: str, default: Any = None, layer_idx: Optional[int] = None) -> Any:
    """
    Reads an attribute from `text_cfg` (or its per-layer config in transformers >= 5.27)
    without failing on `AmbiguousGlobalPerLayerAttributeError`.
    """
    if layer_idx is not None:
        lc = _get_layer_cfg(cfg, layer_idx)
        if lc is not None:
            try:
                val = getattr(lc, name)
                if val is not None:
                    return val
            except Exception:
                pass
    if cfg is not None:
        try:
            val = getattr(cfg, name)
            if val is not None:
                return val
        except Exception:
            pass
        # Fallback to raw __dict__ so we bypass property getters that raise AmbiguousGlobalPerLayerAttributeError
        raw_dict = getattr(cfg, "__dict__", None)
        if isinstance(raw_dict, dict) and name in raw_dict and raw_dict[name] is not None:
            return raw_dict[name]
    return default


def _extract_rope_cfg(text_cfg: Any, is_global: bool, sample_layer_idx: Optional[int]) -> Dict[str, Any]:
    """Resolves sliding or full-attention RoPE dict across transformers 4.52 and 5.27+."""
    key = "full_attention" if is_global else "sliding_attention"
    # 1. Per-layer config (transformers 5.27+)
    if sample_layer_idx is not None:
        lp = _safe_cfg_attr(text_cfg, "rope_parameters", None, layer_idx=sample_layer_idx)
        if isinstance(lp, dict):
            if key in lp and isinstance(lp[key], dict):
                return lp[key]
            if "rope_theta" in lp or "partial_rotary_factor" in lp or "rope_type" in lp:
                return lp
        l_theta = _safe_cfg_attr(text_cfg, "rope_theta", None, layer_idx=sample_layer_idx)
        if l_theta is not None:
            return {"rope_theta": l_theta}
    # 2. Global dict keyed by attention type
    rp = _safe_cfg_attr(text_cfg, "rope_parameters", None)
    if isinstance(rp, dict):
        if key in rp and isinstance(rp[key], dict):
            return rp[key]
        if "rope_theta" in rp or "partial_rotary_factor" in rp:
            return rp
    return {}


def compute_gemma4_kv_source_layers(
    text_cfg: Any,
    layers: Optional[Any] = None,
) -> Tuple[List[bool], List[int]]:
    """
    Computes `(is_global_flags, kv_source_layers)` matching HuggingFace `modeling_gemma4.py`
    (both transformers 4.52 and 5.27+):
      - Detects full_attention vs sliding_attention from `layer_types`, per-layer config,
        or actual `layer.layer_type` / `self_attn.is_sliding`.
      - Verifies KV-sharing directly against missing `k_proj` as well as `num_kv_shared_layers`.
    """
    num_layers = len(layers) if layers is not None else int(_safe_cfg_attr(text_cfg, "num_hidden_layers", 0))
    layer_types = _safe_cfg_attr(text_cfg, "layer_types", None)
    is_global: List[bool] = []
    if isinstance(layer_types, (list, tuple)) and len(layer_types) == num_layers:
        is_global = [str(t) == "full_attention" for t in layer_types]
    else:
        for i in range(num_layers):
            lt = _safe_cfg_attr(text_cfg, "layer_type", None, layer_idx=i)
            if lt is None and layers is not None:
                lt = getattr(layers[i], "layer_type", None)
            if lt is not None:
                is_global.append(str(lt) == "full_attention")
            elif layers is not None and hasattr(layers[i].self_attn, "is_sliding"):
                is_global.append(not bool(layers[i].self_attn.is_sliding))
            else:
                is_global.append(((i + 1) % 6 == 0) or (i == num_layers - 1))

    num_shared = int(_safe_cfg_attr(text_cfg, "num_kv_shared_layers", 0) or 0)
    first_shared = num_layers - num_shared if num_shared > 0 else num_layers

    last_sliding = -1
    last_global = -1
    kv_sources: List[int] = []
    for i in range(num_layers):
        # Actual module structure is ground truth: a layer with no k_proj MUST be KV-shared!
        has_k_proj = True
        if layers is not None:
            has_k_proj = getattr(layers[i].self_attn, "k_proj", None) is not None
        is_shared = (not has_k_proj) or (i >= first_shared and not has_k_proj)
        if layers is None:
            is_shared = i >= first_shared

        if not is_shared:
            kv_sources.append(-1)
            if is_global[i]:
                last_global = i
            else:
                last_sliding = i
        else:
            kv_sources.append(last_global if is_global[i] else last_sliding)

    return is_global, kv_sources


def _extract_weight(mod: Any) -> torch.Tensor:
    if hasattr(mod, "weight_cpu"):
        return mod.weight_cpu
    return mod.weight


def _infer_layer_head_dim(layer: nn.Module, text_cfg: Any, layer_idx: int, num_heads: int) -> int:
    """Infers exact per-layer head_dim from live tensor shapes (100% immune to transformers 5.27 config splits)."""
    attn = layer.self_attn
    if getattr(attn, "q_norm", None) is not None:
        return int(_extract_weight(attn.q_norm).shape[0])
    if getattr(attn, "head_dim", None) is not None:
        return int(attn.head_dim)
    cfg_hd = _safe_cfg_attr(text_cfg, "head_dim", None, layer_idx=layer_idx)
    if cfg_hd is not None:
        return int(cfg_hd)
    q_out = int(_extract_weight(attn.q_proj).shape[0])
    return q_out // max(1, num_heads)


def export_gemma4_uor_r4_v3(
    text_model: nn.Module,
    lm_head: Optional[nn.Module],
    text_cfg: Any,
    tokenizer_json: Dict[str, Any],
    out_path: str,
    model_id: str,
    num_planes: int = 1,
    max_seq_len: int = 1024,
) -> Dict[str, Any]:
    """Exports Gemma-4 E4B / E2B into exact `UOR4 v3` `.uor-r4.bin` ready for Browser Studio."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    layers = text_model.layers
    num_layers = len(layers)
    embed_w = _extract_weight(text_model.embed_tokens)
    vocab_size = int(embed_w.shape[0])
    hidden_size = int(embed_w.shape[1])
    intermediate_size = int(_extract_weight(layers[0].mlp.gate_proj).shape[0])

    is_global_list, kv_sources = compute_gemma4_kv_source_layers(text_cfg, layers=layers)
    first_sliding_idx = next((i for i, g in enumerate(is_global_list) if not g), 0)
    first_global_idx = next((i for i, g in enumerate(is_global_list) if g), None)

    num_heads = int(_safe_cfg_attr(text_cfg, "num_attention_heads", 0, layer_idx=first_sliding_idx) or 0)
    if num_heads <= 0:
        q0_out = int(_extract_weight(layers[0].self_attn.q_proj).shape[0])
        hd0 = int(_extract_weight(layers[0].self_attn.q_norm).shape[0]) if getattr(layers[0].self_attn, "q_norm", None) is not None else 256
        num_heads = q0_out // max(1, hd0)

    # Resolve exact per-layer head_dim directly from live tensors (sliding=256, full_attention=512 on Gemma-4 E4B!)
    per_layer_head_dims = [_infer_layer_head_dim(layers[i], text_cfg, i, num_heads) for i in range(num_layers)]
    head_dim = per_layer_head_dims[first_sliding_idx]
    global_head_dim = (
        per_layer_head_dims[first_global_idx]
        if first_global_idx is not None
        else int(_safe_cfg_attr(text_cfg, "global_head_dim", head_dim) or head_dim)
    )

    # Resolve num_kv_heads directly from actual k_proj shapes and detect any global/sliding KV head difference
    sliding_kv_heads_set = set()
    global_kv_heads_set = set()
    for i, layer in enumerate(layers):
        if kv_sources[i] < 0 and getattr(layer.self_attn, "k_proj", None) is not None:
            k_out = int(_extract_weight(layer.self_attn.k_proj).shape[0])
            l_kv_h = k_out // max(1, per_layer_head_dims[i])
            if is_global_list[i]:
                global_kv_heads_set.add(l_kv_h)
            else:
                sliding_kv_heads_set.add(l_kv_h)

    num_kv_heads = (
        next(iter(sliding_kv_heads_set))
        if sliding_kv_heads_set
        else int(_safe_cfg_attr(text_cfg, "num_key_value_heads", 1, layer_idx=first_sliding_idx) or 1)
    )
    if global_kv_heads_set and global_kv_heads_set != {num_kv_heads}:
        print(
            f"[warn] Global layers have num_kv_heads={sorted(global_kv_heads_set)} vs sliding={num_kv_heads}! "
            "Report this to Studio so per-layer KV head count can be matched if needed."
        )

    sliding_window = int(_safe_cfg_attr(text_cfg, "sliding_window", 512, layer_idx=first_sliding_idx) or 0)
    rms_eps = float(_safe_cfg_attr(text_cfg, "rms_norm_eps", 1e-6, layer_idx=first_sliding_idx))
    final_softcap = float(_safe_cfg_attr(text_cfg, "final_logit_softcapping", 30.0) or 0.0)
    ple_dim = int(_safe_cfg_attr(text_cfg, "hidden_size_per_layer_input", 0) or 0)
    if ple_dim <= 0 and getattr(text_model, "per_layer_projection_norm", None) is not None:
        ple_dim = int(_extract_weight(text_model.per_layer_projection_norm).shape[0])
    tie_emb = bool(_safe_cfg_attr(text_cfg, "tie_word_embeddings", True))

    slide_rope = _extract_rope_cfg(text_cfg, is_global=False, sample_layer_idx=first_sliding_idx)
    full_rope = _extract_rope_cfg(text_cfg, is_global=True, sample_layer_idx=first_global_idx)
    rope_theta = float(slide_rope.get("rope_theta", _safe_cfg_attr(text_cfg, "rope_theta", 10000.0, layer_idx=first_sliding_idx)))
    global_rope_theta = float(full_rope.get("rope_theta", 1000000.0))
    global_partial_rotary = float(full_rope.get("partial_rotary_factor", 0.25))

    embed_scale_val = _as_float_scalar(getattr(text_model.embed_tokens, "embed_scale", None), math.sqrt(hidden_size))
    ple_scale_val = (
        _as_float_scalar(getattr(text_model.embed_tokens_per_layer, "embed_scale", None), math.sqrt(ple_dim))
        if (ple_dim > 0 and getattr(text_model, "embed_tokens_per_layer", None) is not None)
        else (math.sqrt(ple_dim) if ple_dim > 0 else 1.0)
    )

    print(
        f"[export] Resolved Gemma-4 geometry: layers={num_layers} | hidden={hidden_size} | inter={intermediate_size} "
        f"| heads={num_heads} | kv_heads(slide={sorted(sliding_kv_heads_set)}, full={sorted(global_kv_heads_set)}) "
        f"| head_dim(slide={head_dim}, full={global_head_dim}) | ple_dim={ple_dim} "
        f"| kv_shared={sum(1 for s in kv_sources if s >= 0)}/{num_layers} "
        f"| rope(slide={rope_theta:g}, full={global_rope_theta:g}, partial={global_partial_rotary})"
    )

    data_chunks: List[bytes] = []
    tensors_meta: List[Dict[str, Any]] = []
    data_offset = 0
    snr_vals: List[float] = []
    sparsity_vals: List[float] = []
    orig_bytes = 0

    def align4(n: int) -> int:
        return (n + 3) & ~3

    def push_bytes(raw: bytes) -> int:
        nonlocal data_offset
        start = data_offset
        data_chunks.append(raw)
        pad = align4(len(raw)) - len(raw)
        if pad > 0:
            data_chunks.append(b"\x00" * pad)
        data_offset += len(raw) + pad
        return start

    def add_ternary(name: str, w: torch.Tensor) -> None:
        nonlocal orig_bytes
        orig_bytes += w.numel() * 2  # bf16 baseline
        packed = pack_ternary_matrix_z256(w, num_planes=num_planes)
        bits_off = push_bytes(packed["packed_bytes"])
        scales_off = push_bytes(packed["scales_bytes"])
        snr_vals.append(packed["snrDb"])
        sparsity_vals.append(packed["zeroFraction"])
        tensors_meta.append({
            "name": name,
            "kind": "ternary",
            "rows": packed["rows"],
            "cols": packed["cols"],
            "blocksPerRow": packed["blocksPerRow"],
            "numPlanes": packed["numPlanes"],
            "snrDb": packed["snrDb"],
            "zeroFraction": packed["zeroFraction"],
            "bitsOffset": bits_off,
            "bitsBytes": len(packed["packed_bytes"]),
            "scalesOffset": scales_off,
            "scalesBytes": len(packed["scales_bytes"]),
        })

    def add_f32(name: str, t: torch.Tensor) -> None:
        nonlocal orig_bytes
        arr = np.ascontiguousarray(t.detach().to("cpu", dtype=torch.float32).numpy().reshape(-1), dtype="<f4")
        orig_bytes += arr.size * 2
        raw = arr.tobytes()
        off = push_bytes(raw)
        tensors_meta.append({
            "name": name,
            "kind": "f32",
            "f32Offset": off,
            "f32Bytes": len(raw),
        })

    print(f"[export] Packing UOR4 v3 ({num_planes}-plane Z/256Z) tensors -> {out_file} ...")

    # Global embeddings & norms
    add_ternary("embed", embed_w)
    if not tie_emb and lm_head is not None:
        add_ternary("lm_head", _extract_weight(lm_head))
    add_f32("final_norm", _extract_weight(text_model.norm))

    # Optional Gemma-4 Per-Layer Embeddings (PLE)
    if ple_dim > 0 and hasattr(text_model, "embed_tokens_per_layer") and text_model.embed_tokens_per_layer is not None:
        print("[export] Packing embed_tokens_per_layer (stays in CPU RAM during browser serving)...")
        add_ternary("embed_ple", _extract_weight(text_model.embed_tokens_per_layer))
        add_ternary("ple_model_proj", _extract_weight(text_model.per_layer_model_projection))
        add_f32("ple_proj_norm", _extract_weight(text_model.per_layer_projection_norm))

    layer_meta: List[Dict[str, Any]] = []
    for i, layer in enumerate(layers):
        is_glob = is_global_list[i]
        kv_src = kv_sources[i]
        l_head_dim = per_layer_head_dims[i]
        attn = layer.self_attn
        mlp = layer.mlp

        # Detect k_eq_v directly from module structure OR per-layer config!
        cfg_k_eq_v = bool(_safe_cfg_attr(text_cfg, "attention_k_eq_v", False, layer_idx=i))
        l_k_eq_v = (kv_src < 0 and getattr(attn, "v_proj", None) is None) or (cfg_k_eq_v and is_glob)

        add_f32(f"l{i}.in_norm", _extract_weight(layer.input_layernorm))
        add_f32(f"l{i}.post_norm", _extract_weight(layer.post_attention_layernorm))
        add_ternary(f"l{i}.q", _extract_weight(attn.q_proj))

        if kv_src < 0:
            add_ternary(f"l{i}.k", _extract_weight(attn.k_proj))
            if not l_k_eq_v and getattr(attn, "v_proj", None) is not None:
                add_ternary(f"l{i}.v", _extract_weight(attn.v_proj))

        add_ternary(f"l{i}.o", _extract_weight(attn.o_proj))

        if getattr(attn, "q_norm", None) is not None:
            add_f32(f"l{i}.qn", _extract_weight(attn.q_norm))
        if kv_src < 0 and getattr(attn, "k_norm", None) is not None:
            add_f32(f"l{i}.kn", _extract_weight(attn.k_norm))

        add_f32(f"l{i}.pre_ffn", _extract_weight(layer.pre_feedforward_layernorm))
        add_f32(f"l{i}.post_ffn", _extract_weight(layer.post_feedforward_layernorm))
        add_ternary(f"l{i}.gate", _extract_weight(mlp.gate_proj))
        add_ternary(f"l{i}.up", _extract_weight(mlp.up_proj))
        add_ternary(f"l{i}.down", _extract_weight(mlp.down_proj))

        if ple_dim > 0 and getattr(layer, "per_layer_input_gate", None) is not None:
            add_ternary(f"l{i}.ple_gate", _extract_weight(layer.per_layer_input_gate))
            add_ternary(f"l{i}.ple_proj", _extract_weight(layer.per_layer_projection))
            add_f32(f"l{i}.ple_norm", _extract_weight(layer.post_per_layer_input_norm))

        layer_scalar = 1.0
        if getattr(layer, "layer_scalar", None) is not None:
            layer_scalar = float(layer.layer_scalar.detach().float().item())

        meta_entry: Dict[str, Any] = {
            "layerHeadDim": l_head_dim,
            "vNormUnscaled": True,
        }
        if is_glob:
            meta_entry["isGlobalLayer"] = True
        if kv_src >= 0:
            meta_entry["kvSourceLayer"] = kv_src
        if l_k_eq_v:
            meta_entry["kEqV"] = True
        if abs(layer_scalar - 1.0) > 1e-6:
            meta_entry["layerScalar"] = round(layer_scalar, 6)
        layer_meta.append(meta_entry)

        if (i + 1) % 6 == 0 or i == num_layers - 1:
            print(f"[export] Packed layer {i + 1}/{num_layers}")

    config_out = {
        "modelId": model_id,
        "architecture": "gemma4",
        "vocabSize": vocab_size,
        "hiddenSize": hidden_size,
        "intermediateSize": intermediate_size,
        "numLayers": num_layers,
        "numAttentionHeads": num_heads,
        "numKeyValueHeads": num_kv_heads,
        "headDim": head_dim,
        "rmsNormEps": rms_eps,
        "ropeTheta": rope_theta,
        "maxSeqLen": max(4096, int(max_seq_len)),
        "tieWordEmbeddings": tie_emb,
        "numPlanes": num_planes,
        "originalBytes": orig_bytes,
        "convertedBytes": data_offset,
        "avgSnrDb": round(float(np.mean(snr_vals)) if snr_vals else 0.0, 2),
        "avgSparsity": round(float(np.mean(sparsity_vals)) if sparsity_vals else 0.0, 4),
        "embedScale": embed_scale_val,
        "finalLogitSoftcapping": final_softcap,
        "hiddenActivation": "gelu_pytorch_tanh",
        "attentionScaling": 1.0,
        "slidingWindow": sliding_window,
        "globalHeadDim": global_head_dim,
        "globalRopeTheta": global_rope_theta,
        "globalPartialRotaryFactor": global_partial_rotary,
        "hiddenSizePerLayerInput": ple_dim,
        "perLayerInputScale": ple_scale_val,
        "perLayerProjectionScale": 1.0 / math.sqrt(hidden_size),
        "perLayerCombScale": 2.0 ** -0.5,
    }

    manifest = {
        "config": config_out,
        "tokenizerJson": tokenizer_json,
        "tensors": tensors_meta,
        "layerMeta": layer_meta,
    }
    manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    manifest_padded = align4(len(manifest_bytes))
    header = struct.pack("<IIII", UOR4_MAGIC, UOR4_VERSION_GEMMA4, len(manifest_bytes), manifest_padded)

    with open(out_file, "wb") as f:
        f.write(header)
        f.write(manifest_bytes)
        if manifest_padded > len(manifest_bytes):
            f.write(b"\x00" * (manifest_padded - len(manifest_bytes)))
        for chunk in data_chunks:
            f.write(chunk)

    total_mb = out_file.stat().st_size / (1024 * 1024)
    print(
        f"[export] DONE -> {out_file} ({total_mb:.1f} MB | UOR4 v3 | "
        f"avgSNR={config_out['avgSnrDb']} dB | avgSparsity={config_out['avgSparsity']:.1%})"
    )
    return config_out


# ---------------------------------------------------------------------------
# 6. Synthetic 2-Layer Gemma-4 Smoke Test (Zero Downloads, Full QAT + UOR4 v3)
# ---------------------------------------------------------------------------

class _TinyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        return x * inv * self.weight


class _TinyGemma4Layer(nn.Module):
    def __init__(
        self,
        hidden: int,
        inter: int,
        heads: int,
        kv_heads: int,
        h_dim: int,
        ple_dim: int,
        kv_shared: bool,
        k_eq_v: bool = False,
    ):
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(hidden)
        self.post_attention_layernorm = _TinyRMSNorm(hidden)
        self.pre_feedforward_layernorm = _TinyRMSNorm(hidden)
        self.post_feedforward_layernorm = _TinyRMSNorm(hidden)
        self.post_per_layer_input_norm = _TinyRMSNorm(hidden)
        self.per_layer_input_gate = nn.Linear(hidden, ple_dim, bias=False)
        self.per_layer_projection = nn.Linear(ple_dim, hidden, bias=False)
        self.layer_scalar = nn.Parameter(torch.tensor(0.95))

        attn = nn.Module()
        attn.q_proj = nn.Linear(hidden, heads * h_dim, bias=False)
        if not kv_shared:
            attn.k_proj = nn.Linear(hidden, kv_heads * h_dim, bias=False)
            if not k_eq_v:
                attn.v_proj = nn.Linear(hidden, kv_heads * h_dim, bias=False)
            attn.k_norm = _TinyRMSNorm(h_dim)
        attn.o_proj = nn.Linear(heads * h_dim, hidden, bias=False)
        attn.q_norm = _TinyRMSNorm(h_dim)
        self.self_attn = attn

        mlp = nn.Module()
        mlp.gate_proj = nn.Linear(hidden, inter, bias=False)
        mlp.up_proj = nn.Linear(hidden, inter, bias=False)
        mlp.down_proj = nn.Linear(inter, hidden, bias=False)
        self.mlp = mlp

    def forward(self, x: torch.Tensor, ple_in: torch.Tensor) -> torch.Tensor:
        h = self.input_layernorm(x)
        q = self.self_attn.q_proj(h)
        x = x + self.post_attention_layernorm(self.self_attn.o_proj(q))
        m = self.pre_feedforward_layernorm(x)
        m = F.gelu(self.mlp.gate_proj(m), approximate="tanh") * self.mlp.up_proj(m)
        x = x + self.post_feedforward_layernorm(self.mlp.down_proj(m))
        g = F.gelu(self.per_layer_input_gate(x), approximate="tanh") * ple_in
        x = x + self.post_per_layer_input_norm(self.per_layer_projection(g))
        return x * self.layer_scalar


def run_smoke_test(out_path: str, num_planes: int = 1) -> None:
    print("[smoke-test] Building synthetic 3-layer Gemma-4 E4B (transformers 5.27 mixed head_dim=16/32, kEqV, KV-shared, PLE)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class _LayerCfg:
        def __init__(self, layer_type: str, head_dim: int, rope_parameters: Dict[str, Any]):
            self.layer_type = layer_type
            self.head_dim = head_dim
            self.rope_parameters = rope_parameters

    class _Cfg527:
        num_hidden_layers = 3
        hidden_size = 64
        intermediate_size = 128
        vocab_size = 256
        num_attention_heads = 2
        num_key_value_heads = 1
        sliding_window = 16
        rms_norm_eps = 1e-6
        final_logit_softcapping = 30.0
        hidden_size_per_layer_input = 32
        tie_word_embeddings = True
        num_kv_shared_layers = 1
        layer_types = ["sliding_attention", "full_attention", "sliding_attention"]
        layer_configs = [
            _LayerCfg("sliding_attention", 16, {"rope_type": "default", "rope_theta": 10000.0}),
            _LayerCfg("full_attention", 32, {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}),
            _LayerCfg("sliding_attention", 16, {"rope_type": "default", "rope_theta": 10000.0}),
        ]

        @property
        def head_dim(self):
            raise RuntimeError("AmbiguousGlobalPerLayerAttributeError: head_dim varies per layer")

    cfg = _Cfg527()
    text_model = nn.Module()
    text_model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
    text_model.embed_tokens.register_buffer("embed_scale", torch.tensor(float(math.sqrt(cfg.hidden_size))))
    text_model.embed_tokens_per_layer = nn.Embedding(cfg.vocab_size, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input)
    text_model.embed_tokens_per_layer.register_buffer("embed_scale", torch.tensor(float(math.sqrt(cfg.hidden_size_per_layer_input))))
    text_model.per_layer_model_projection = nn.Linear(cfg.hidden_size, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input, bias=False)
    text_model.per_layer_projection_norm = _TinyRMSNorm(cfg.hidden_size_per_layer_input)
    text_model.norm = _TinyRMSNorm(cfg.hidden_size)
    text_model.layers = nn.ModuleList([
        _TinyGemma4Layer(cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads, 16, cfg.hidden_size_per_layer_input, kv_shared=False, k_eq_v=False),
        _TinyGemma4Layer(cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads, 32, cfg.hidden_size_per_layer_input, kv_shared=False, k_eq_v=True),
        _TinyGemma4Layer(cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads, 16, cfg.hidden_size_per_layer_input, kv_shared=True, k_eq_v=False),
    ])
    lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    lm_head.weight = text_model.embed_tokens.weight

    qat_state = QatState(num_planes=num_planes, alpha=1.0)
    patch_info = patch_gemma4_for_uor_qat(text_model, lm_head, qat_state, freeze_embed=False, cpu_offload_ple=True)
    lm_head_qat = patch_info["lm_head_wrapped"]
    text_model.to(device)
    lm_head_qat.to(device)

    # Verify exact mathematical equivalence of chunked_lm_head_loss vs naive full logits (both frozen & unfrozen!)
    for freeze_test in (True, False):
        for alpha_test in (0.35, 1.0):
            qat_state.alpha = alpha_test
            lm_head_qat.weight.requires_grad_(not freeze_test)
            h_ref = torch.randn(2, 15, cfg.hidden_size, device=device, requires_grad=True)
            h_chk = h_ref.detach().clone().requires_grad_(True)
            tgt_test = torch.randint(0, cfg.vocab_size, (2, 15), device=device)
            if lm_head_qat.weight.grad is not None:
                lm_head_qat.weight.grad = None
            logits_ref = 30.0 * torch.tanh(lm_head_qat(h_ref) / 30.0)
            loss_ref = F.cross_entropy(logits_ref.float().reshape(-1, cfg.vocab_size), tgt_test.reshape(-1))
            (loss_ref / 4.0).backward()
            g_h_ref = h_ref.grad.detach().clone()
            g_w_ref = lm_head_qat.weight.grad.detach().clone() if not freeze_test else None

            lm_head_qat.weight.grad = None
            loss_chk = chunked_lm_head_loss(
                h_chk, tgt_test, lm_head_qat, final_softcap=30.0, grad_accum=4, chunk_tokens=7, amp_enabled=False
            )
            assert abs(loss_chk - float(loss_ref.item())) < 1e-4, f"Chunked loss mismatch: {loss_chk} vs {loss_ref.item()}"
            assert (h_chk.grad - g_h_ref).abs().max().item() < 1e-4, "Chunked hidden grad mismatch"
            if not freeze_test:
                assert (lm_head_qat.weight.grad - g_w_ref).abs().max().item() < 1e-4, "Chunked lm_head weight grad mismatch"

    # Verify exact mathematical equivalence of chunked Top-K KL + CE distillation vs naive full-vocab KL
    qat_state.alpha = 1.0
    lm_head_qat.weight.requires_grad_(True)
    h_kl_ref = torch.randn(2, 15, cfg.hidden_size, device=device, requires_grad=True)
    h_kl_chk = h_kl_ref.detach().clone().requires_grad_(True)
    tgt_kl = torch.randint(0, cfg.vocab_size, (2, 15), device=device)
    tgt_kl[0, -1] = -100  # also test ignore_index masking in KL
    teacher_logits_full = 30.0 * torch.tanh(torch.randn(2, 15, cfg.vocab_size, device=device) / 30.0)
    tk_vals, tk_ids = torch.topk(teacher_logits_full, k=16, dim=-1)
    kl_alpha_test, kl_temp_test = 0.7, 2.0

    lm_head_qat.weight.grad = None
    s_logits_ref = 30.0 * torch.tanh(lm_head_qat(h_kl_ref) / 30.0).float()
    ce_ref = F.cross_entropy(s_logits_ref.reshape(-1, cfg.vocab_size), tgt_kl.reshape(-1), ignore_index=-100, reduction="sum")
    s_lp_k = F.log_softmax(s_logits_ref / kl_temp_test, dim=-1).gather(-1, tk_ids)
    t_lp_k = F.log_softmax(tk_vals.float() / kl_temp_test, dim=-1)
    valid_mask = (tgt_kl != -100).float()
    kl_ref = ((t_lp_k.exp() * (t_lp_k - s_lp_k)).sum(dim=-1) * (kl_temp_test ** 2) * valid_mask).sum()
    denom_ref = float(valid_mask.sum().item())
    tot_ref = (kl_alpha_test * kl_ref + (1.0 - kl_alpha_test) * ce_ref) / denom_ref
    (tot_ref / 4.0).backward()
    g_h_kl_ref = h_kl_ref.grad.detach().clone()
    g_w_kl_ref = lm_head_qat.weight.grad.detach().clone()

    lm_head_qat.weight.grad = None
    loss_kl_chk = chunked_lm_head_loss(
        h_kl_chk,
        tgt_kl,
        lm_head_qat,
        final_softcap=30.0,
        grad_accum=4,
        chunk_tokens=7,
        amp_enabled=False,
        teacher_topk_ids=tk_ids.to(torch.int32),
        teacher_topk_logits=tk_vals.to(torch.float32),
        kl_alpha=kl_alpha_test,
        kl_temp=kl_temp_test,
    )
    assert abs(loss_kl_chk - float(tot_ref.item())) < 1e-4, f"Chunked KL loss mismatch: {loss_kl_chk} vs {tot_ref.item()}"
    assert (h_kl_chk.grad - g_h_kl_ref).abs().max().item() < 1e-4, "Chunked KL hidden grad mismatch"
    assert (lm_head_qat.weight.grad - g_w_kl_ref).abs().max().item() < 1e-4, "Chunked KL lm_head weight grad mismatch"

    # Verify chunked teacher top-k extractor & CachedTeacherLogitStreamer roundtrip
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        tk_ids_ext, tk_log_ext = compute_chunked_teacher_topk(
            h_kl_ref.detach(), lm_head_qat, top_k=16, final_softcap=30.0, chunk_tokens=7, amp_enabled=False
        )
        assert tk_ids_ext.shape == (2, 15, 16) and tk_ids_ext.dtype == torch.int32
        assert tk_log_ext.shape == (2, 15, 16) and tk_log_ext.dtype == torch.float16
        tok_dummy = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.int32)
        torch.save({"tokens": tok_dummy, "topk_ids": tk_ids_ext, "topk_logits": tk_log_ext}, Path(tmpdir) / "shard_00000.pt")
        (Path(tmpdir) / "manifest.json").write_text(json.dumps({"shards": ["shard_00000.pt"]}), encoding="utf-8")
        kl_stream = CachedTeacherLogitStreamer(tmpdir, seed=42)
        t0_tok, t0_ids, t0_log = next(kl_stream.iter_kl_blocks())
        assert torch.equal(t0_tok, tok_dummy[0]) and torch.equal(t0_ids, tk_ids_ext[0]) and torch.equal(t0_log, tk_log_ext[0])
    print("[smoke-test] Chunked Top-K KL + CE equivalence & cache roundtrip PASSED.")
    lm_head_qat.weight.requires_grad_(True)
    qat_state.alpha = 1.0
    # Verify chunked vs unchunked packer produce bit-identical bytes
    p_full = pack_ternary_matrix_z256(text_model.embed_tokens.weight, num_planes=num_planes, chunk_rows=1024)
    p_chunk = pack_ternary_matrix_z256(text_model.embed_tokens.weight, num_planes=num_planes, chunk_rows=37)
    assert p_full["packed_bytes"] == p_chunk["packed_bytes"] and p_full["scales_bytes"] == p_chunk["scales_bytes"]

    # Verify uor_tsallis16_attention has ZERO future-token leakage and exact sliding_window isolation when attention_mask=None
    dummy_attn = nn.Module()
    dummy_attn.training = False
    q_t = torch.randn(1, 4, 32, 16, device=device)
    k_t = torch.randn(1, 2, 32, 16, device=device)
    v_t = torch.randn(1, 2, 32, 16, device=device)
    out_full_a, _ = uor_tsallis16_attention(dummy_attn, q_t, k_t, v_t, attention_mask=None, scaling=0.25, sliding_window=None)
    q_mut, k_mut, v_mut = q_t.clone(), k_t.clone(), v_t.clone()
    q_mut[:, :, 16:, :] += 50.0
    k_mut[:, :, 16:, :] += 50.0
    v_mut[:, :, 16:, :] += 50.0
    out_full_b, _ = uor_tsallis16_attention(dummy_attn, q_mut, k_mut, v_mut, attention_mask=None, scaling=0.25, sliding_window=None)
    causal_leak = (out_full_a[:, :16] - out_full_b[:, :16]).abs().max().item()
    assert causal_leak == 0.0, f"Causal future-token leak detected in uor_tsallis16_attention: {causal_leak}"

    out_sw_a, _ = uor_tsallis16_attention(dummy_attn, q_t, k_t, v_t, attention_mask=None, scaling=0.25, sliding_window=8)
    k_sw_mut, v_sw_mut = k_t.clone(), v_t.clone()
    k_sw_mut[:, :, :4, :] += 50.0
    v_sw_mut[:, :, :4, :] += 50.0
    out_sw_b, _ = uor_tsallis16_attention(dummy_attn, q_t, k_sw_mut, v_sw_mut, attention_mask=None, scaling=0.25, sliding_window=8)
    sw_leak = (out_sw_a[:, 12:] - out_sw_b[:, 12:]).abs().max().item()
    assert sw_leak == 0.0, f"Sliding-window leak detected in uor_tsallis16_attention: {sw_leak}"
    sw_in_window = (out_sw_a[:, :8] - out_sw_b[:, :8]).abs().max().item()
    assert sw_in_window > 1e-3, f"Sliding-window unexpectedly ignored in-window tokens: {sw_in_window}"
    print(f"[smoke-test] Tsallis-16 mask check PASSED (causal_leak={causal_leak}, sliding_window_leak={sw_leak}).")

    opt = torch.optim.AdamW([p for p in text_model.parameters() if p.requires_grad], lr=1e-3)
    for step in range(1, 6):
        ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
        x = text_model.embed_tokens(ids)
        ple_tok = text_model.embed_tokens_per_layer(ids).view(2, 16, 3, cfg.hidden_size_per_layer_input)
        ple_proj = text_model.per_layer_model_projection(x).view(2, 16, 3, cfg.hidden_size_per_layer_input)
        ple_all = (text_model.per_layer_projection_norm(ple_proj) + ple_tok) * (2.0 ** -0.5)
        for li, layer in enumerate(text_model.layers):
            x = layer(x, ple_all[:, :, li, :])
        opt.zero_grad(set_to_none=True)
        loss_val = chunked_lm_head_loss(
            text_model.norm(x)[:, :-1],
            ids[:, 1:],
            lm_head_qat,
            final_softcap=30.0,
            grad_accum=1,
            chunk_tokens=7,
            amp_enabled=False,
        )
        torch.nn.utils.clip_grad_norm_(text_model.parameters(), 0.2)
        opt.step()
        print(f"[smoke-test] step {step}/5 | loss={loss_val:.4f} | wrapped_linears={patch_info['wrapped_linears']}")

    tiny_tok = {
        "model": {"vocab": {f"<t{i}>": i for i in range(cfg.vocab_size)}, "merges": []},
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": True},
            {"id": 1, "content": "<eos>", "special": True},
            {"id": 2, "content": "<bos>", "special": True},
            {"id": 3, "content": "<|turn>", "special": True},
            {"id": 4, "content": "<turn|>", "special": True},
        ],
    }
    smoke_out = out_path or "smoke_gemma4_v3.uor-r4.bin"
    export_gemma4_uor_r4_v3(
        text_model=text_model,
        lm_head=None,
        text_cfg=cfg,
        tokenizer_json=tiny_tok,
        out_path=smoke_out,
        model_id="gemma-4-smoke-test",
        num_planes=num_planes,
        max_seq_len=128,
    )

    raw = Path(smoke_out).read_bytes()
    magic, version, mlen, mpad = struct.unpack("<IIII", raw[:16])
    assert magic == UOR4_MAGIC and version == UOR4_VERSION_GEMMA4, f"Bad header: {magic:#x}, v={version}"
    manifest = json.loads(raw[16 : 16 + mlen].decode("utf-8"))
    assert manifest["config"]["architecture"] == "gemma4"
    assert manifest["config"]["headDim"] == 16, f"Expected sliding headDim=16, got {manifest['config']['headDim']}"
    assert manifest["config"]["globalHeadDim"] == 32, f"Expected globalHeadDim=32, got {manifest['config']['globalHeadDim']}"
    assert manifest["config"]["globalRopeTheta"] == 1000000.0
    assert manifest["config"]["globalPartialRotaryFactor"] == 0.25
    assert len(manifest["layerMeta"]) == 3
    assert manifest["layerMeta"][0]["layerHeadDim"] == 16
    assert manifest["layerMeta"][1]["layerHeadDim"] == 32 and manifest["layerMeta"][1].get("isGlobalLayer") is True
    assert manifest["layerMeta"][1].get("kEqV") is True
    assert manifest["layerMeta"][2].get("kvSourceLayer") == 0
    print(f"[smoke-test] PASSED! Verified UOR4 v3 transformers-5.27 mixed head_dim + kEqV + KV-shared + PLE ({len(raw)} bytes).")


# ---------------------------------------------------------------------------
# 6b. Optional Option 3 Distilled D11 Speculative Draft Table Exporter
# ---------------------------------------------------------------------------

def _mix_key_u32(h: int, v: int) -> int:
    x = (h ^ (v & 0xFFFFFFFF)) & 0xFFFFFFFF
    return (x * 0x01000193) & 0xFFFFFFFF


def export_d11_draft_table(
    token_blocks: List[List[int]],
    out_json_path: str,
    max_entries: int = 32768,
) -> None:
    """
    Distills a tiny (<1 MB) D11 speculative draft transition table from corpus/Gemma-4 rollouts
    keyed by exact FNV-1a token unigram/bigram hashes matching `SpeculativeHopfDraftEngine`.
    """
    from collections import Counter, defaultdict

    counts: Dict[int, Counter] = defaultdict(Counter)
    for seq in token_blocks:
        n = len(seq)
        for i in range(1, n):
            nxt = int(seq[i])
            h1 = _mix_key_u32(0x811C9DC5, int(seq[i - 1]))
            k1 = _mix_key_u32(h1, 1)
            counts[k1][nxt] += 1
            if i >= 2:
                h2 = _mix_key_u32(h1, int(seq[i - 2]))
                k2 = _mix_key_u32(h2, 2)
                counts[k2][nxt] += 2

    ranked = sorted(
        ((sum(c.values()), k, c.most_common(1)[0]) for k, c in counts.items()),
        key=lambda t: t[0],
        reverse=True,
    )[:max_entries]

    entries = []
    for total, key, (tok_id, best_cnt) in ranked:
        prob = min(0.95, max(0.15, float(best_cnt) / float(max(1, total))))
        entries.append([int(key), int(tok_id), round(prob, 4)])

    payload = {
        "format": "uor-r4-d11-draft-v1",
        "num_entries": len(entries),
        "entries": entries,
    }
    Path(out_json_path).write_text(json.dumps(payload), encoding="utf-8")
    print(f"[d11-draft] Exported {len(entries)} distilled transitions -> {out_json_path}")


# ---------------------------------------------------------------------------
# 7. Main RTX 4090 QAT Training & Export Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="UOR-R4 Gemma-4 E4B 1.58-bit QAT + Tsallis-16 + UOR4 v3 Exporter")
    ap.add_argument("--model", type=str, default="google/gemma-4-E4B-it", help="HuggingFace model ID or local dir")
    ap.add_argument("--data-dir", type=str, default="", help="Path to ZFS DeepSeek 1B corpus directory")
    ap.add_argument("--out", type=str, default="gemma4-e4b-uor-r4.uor-r4.bin", help="Output .uor-r4.bin path")
    ap.add_argument("--checkpoint-dir", type=str, default="checkpoints_gemma4_qat", help="Resume checkpoint dir")
    ap.add_argument("--planes", type=int, choices=[1, 3], default=1, help="1 = 1.58-bit ternary (default), 3 = 3-plane Z/256Z")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--alpha-warmup", type=int, default=500, help="Steps to ramp STE quantization strength 0 -> 1")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--lr-warmup", type=int, default=0, help="Linear LR warmup steps (0.1*lr -> lr) before cosine decay")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=0.2)
    ap.add_argument("--tool-mix", type=float, default=0.05, help="Fraction of Studio <tool_call> Gemma-4 turns")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for corpus/cache ordering")
    ap.add_argument("--quantize-acts", action="store_true", help="Enable 6-bit per-block activation STE during QAT")
    ap.add_argument("--freeze-embed", action="store_true", help="Freeze embed_tokens to save ~2.7 GB VRAM on 24 GB GPUs")
    ap.add_argument("--ce-chunk-tokens", type=int, default=128, help="Token chunk size for memory-safe lm_head + CE/KL loss")
    ap.add_argument("--no-paged-optim", action="store_true", help="Disable bitsandbytes PagedAdamW8bit unified-memory paging")
    ap.add_argument("--no-cpu-ple", action="store_true", help="Keep PLE table on GPU (requires >32 GB VRAM)")
    ap.add_argument("--no-tsallis", action="store_true", help="Keep standard Softmax during QAT (not recommended)")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume", action="store_true", help="Resume weights, optimizer, step, and cursor from --checkpoint-dir/train_state.pt")
    ap.add_argument(
        "--resume-weights-only",
        type=str,
        default="",
        help="Load ONLY text_model weights from a saved train_state.pt into a fresh optimizer at step 0 (ideal for KL recovery pass)",
    )
    ap.add_argument(
        "--cache-teacher-logits",
        type=str,
        default="",
        help="Pre-cache FP16/BF16 teacher top-k logits to this directory (runs teacher only, then exits)",
    )
    ap.add_argument("--cache-num-blocks", type=int, default=4096, help="Number of seq_len+1 blocks to cache for KL distillation")
    ap.add_argument("--cache-shard-size", type=int, default=256, help="Blocks per teacher cache shard (.pt)")
    ap.add_argument(
        "--kl-cache-dir",
        type=str,
        default="",
        help="Train student with Top-K KL + CE distillation from pre-cached teacher shards in this directory",
    )
    ap.add_argument("--kl-topk", type=int, default=64, help="Top-K teacher logits cached per token position")
    ap.add_argument("--kl-alpha", type=float, default=0.7, help="KL distillation weight (1 - kl_alpha goes to CE anchor)")
    ap.add_argument("--kl-temp", type=float, default=2.0, help="Distillation temperature T (KL scaled by T^2)")
    ap.add_argument(
        "--teacher-attn",
        type=str,
        choices=["auto", "sdpa", "eager"],
        default="auto",
        help="Teacher attention backend for --cache-teacher-logits (auto tries text-only sdpa + audio/vision eager, then eager)",
    )
    ap.add_argument("--export-only", action="store_true", help="Zero-shot export directly to UOR4 v3 without QAT")
    ap.add_argument("--export-d11-draft", type=str, default="", help="Optional JSON path to export distilled Option 3 D11 speculative draft table")
    ap.add_argument("--smoke-test", action="store_true", help="Run 10-second synthetic 3-layer Gemma-4 self-test (incl. KL)")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test(out_path=args.out if args.out != "gemma4-e4b-uor-r4.uor-r4.bin" else "smoke_gemma4_v3.uor-r4.bin", num_planes=args.planes)
        return

    if args.cache_teacher_logits:
        if not args.data_dir:
            raise SystemExit("ERROR: --data-dir is required with --cache-teacher-logits.")
        cache_teacher_topk_logits(
            model_name=args.model,
            data_dir=args.data_dir,
            cache_dir=args.cache_teacher_logits,
            seq_len=args.seq_len,
            num_blocks=args.cache_num_blocks,
            top_k=args.kl_topk,
            shard_size=args.cache_shard_size,
            tool_mix_ratio=args.tool_mix,
            chunk_tokens=args.ce_chunk_tokens,
            seed=args.seed,
            cpu_offload_ple=not args.no_cpu_ple,
            teacher_attn=args.teacher_attn,
        )
        return

    from transformers import AutoTokenizer

    tsallis_ok = False if args.no_tsallis else register_tsallis16_attention()
    attn_impl = "uor_tsallis16" if tsallis_ok else "sdpa"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer_json = json.loads(tokenizer.backend_tokenizer.to_str())

    model = _load_gemma4_causal_lm(args.model, text_attn=attn_impl, log_prefix="[init]")
    text_model, lm_head, text_cfg = get_text_backbone_and_head(model)
    gc.collect()

    if args.export_only:
        export_gemma4_uor_r4_v3(
            text_model=text_model,
            lm_head=None if bool(_safe_cfg_attr(text_cfg, "tie_word_embeddings", True)) else lm_head,
            text_cfg=text_cfg,
            tokenizer_json=tokenizer_json,
            out_path=args.out,
            model_id=f"{args.model}-uor-r4-zeroshot",
            num_planes=args.planes,
            max_seq_len=max(1024, args.seq_len),
        )
        return

    use_kl_cache = bool(args.kl_cache_dir)
    if not use_kl_cache and not args.data_dir:
        raise SystemExit("ERROR: --data-dir or --kl-cache-dir is required for QAT (or pass --smoke-test / --export-only / --cache-teacher-logits).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qat_state = QatState(
        num_planes=args.planes,
        alpha=0.0 if args.alpha_warmup > 0 else 1.0,
        quantize_acts=args.quantize_acts,
    )
    patch_info = patch_gemma4_for_uor_qat(
        text_model=text_model,
        lm_head=lm_head,
        qat_state=qat_state,
        freeze_embed=args.freeze_embed,
        cpu_offload_ple=not args.no_cpu_ple,
    )
    model.lm_head = patch_info["lm_head_wrapped"]
    tie_emb = bool(_safe_cfg_attr(text_cfg, "tie_word_embeddings", True))
    print(
        f"[qat] Wrapped {patch_info['wrapped_linears']} linear layers in {args.planes}-plane Z/256Z STE "
        f"| CPU-offloaded PLE={bool(patch_info['ple_offloaded'])} | Tsallis-16={tsallis_ok} "
        f"| KL-distill={use_kl_cache}"
    )

    if hasattr(text_model, "gradient_checkpointing_enable"):
        text_model.gradient_checkpointing_enable()
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = False

    text_model.to(device)
    model.lm_head.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_m = sum(p.numel() for p in trainable_params) / 1e6
    print(f"[qat] Trainable params: {trainable_m:.1f}M | VRAM allocated: {torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0:.2f} GB")

    try:
        import bitsandbytes as bnb
        if not args.no_paged_optim and hasattr(bnb.optim, "PagedAdamW8bit"):
            optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
            print("[qat] Using bitsandbytes PagedAdamW8bit (prevents 24 GB RTX 4090 OOM on optimizer.step)")
        else:
            optimizer = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
            print("[qat] Using bitsandbytes 8-bit AdamW (optimal for 24 GB RTX 4090)")
    except Exception:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
        print("[qat] bitsandbytes not installed — using standard torch.optim.AdamW")

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_path = ckpt_dir / "train_state.pt"

    start_step = 0
    cursor_file = 0
    cursor_rec = 0
    if args.resume and state_path.exists():
        print(f"[resume] Loading full checkpoint state from {state_path}...")
        st = torch.load(state_path, map_location="cpu")
        incompat = text_model.load_state_dict(st["text_model"], strict=False)
        if tie_emb:
            model.lm_head.weight = text_model.embed_tokens.weight
        optimizer.load_state_dict(st["optimizer"])
        start_step = int(st.get("step", 0))
        cursor_file = int(st.get("file_idx", 0))
        cursor_rec = int(st.get("record_idx", 0))
        print(
            f"[resume] Resuming at step={start_step}, file_idx={cursor_file}, record_idx={cursor_rec} "
            f"(missing={len(incompat.missing_keys)}, unexpected={len(incompat.unexpected_keys)})"
        )
    elif args.resume_weights_only:
        w_path = Path(args.resume_weights_only)
        if not w_path.exists():
            raise SystemExit(f"ERROR: --resume-weights-only checkpoint not found: {w_path}")
        print(f"[resume-weights] Loading weights ONLY from {w_path} into fresh optimizer at step 0...")
        st = torch.load(w_path, map_location="cpu")
        sd = st["text_model"] if isinstance(st, dict) and "text_model" in st else st
        incompat = text_model.load_state_dict(sd, strict=False)
        if tie_emb:
            model.lm_head.weight = text_model.embed_tokens.weight
        prev_step = int(st.get("step", 0)) if isinstance(st, dict) else 0
        print(
            f"[resume-weights] Loaded weights from step={prev_step} "
            f"(missing={len(incompat.missing_keys)}, unexpected={len(incompat.unexpected_keys)}) | fresh optimizer"
        )

    if use_kl_cache:
        kl_streamer = CachedTeacherLogitStreamer(
            cache_dir=args.kl_cache_dir,
            seed=args.seed,
            start_shard_idx=cursor_file,
            start_item_idx=cursor_rec,
        )
        kl_iter = kl_streamer.iter_kl_blocks()
        streamer: Any = kl_streamer
        block_iter = None
        print(
            f"[kl-distill] Streaming cached teacher top-k logits from {args.kl_cache_dir} "
            f"(kl_alpha={args.kl_alpha}, T={args.kl_temp}, shards={len(kl_streamer.shards)})"
        )
    else:
        streamer = ResumableCorpusStreamer(
            data_dir=args.data_dir,
            tokenizer=tokenizer,
            seq_len=args.seq_len,
            tool_mix_ratio=args.tool_mix,
            seed=args.seed,
            start_file_idx=cursor_file,
            start_record_idx=cursor_rec,
        )
        block_iter = streamer.iter_token_blocks()
        kl_iter = None

    final_softcap = float(_safe_cfg_attr(text_cfg, "final_logit_softcapping", 30.0) or 0.0)
    text_model.train()
    model.lm_head.train()
    t0 = time.time()
    running_loss = 0.0

    for step in range(start_step + 1, args.max_steps + 1):
        # Progressive STE ramp: 0 -> 1 over alpha_warmup steps
        if args.alpha_warmup > 0:
            qat_state.alpha = min(1.0, step / float(args.alpha_warmup))
        else:
            qat_state.alpha = 1.0

        # Optional linear LR warmup + cosine LR schedule
        if args.lr_warmup > 0 and step <= args.lr_warmup:
            warm_frac = step / float(args.lr_warmup)
            lr_now = args.lr * (0.1 + 0.9 * warm_frac)
        else:
            decay_steps = max(1, args.max_steps - args.lr_warmup)
            progress = min(1.0, max(0.0, (step - args.lr_warmup - 1) / float(max(1, decay_steps - 1))))
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum):
            if use_kl_cache and kl_iter is not None:
                batch_items = [next(kl_iter) for _ in range(args.batch_size)]
                tokens = torch.stack([b[0] for b in batch_items], dim=0).to(device=device, dtype=torch.long)
                tk_ids = torch.stack([b[1] for b in batch_items], dim=0).to(device=device, non_blocking=True)
                tk_logits = torch.stack([b[2] for b in batch_items], dim=0).to(device=device, non_blocking=True)
            else:
                batch_blocks = [next(block_iter) for _ in range(args.batch_size)]
                tokens = torch.tensor(batch_blocks, dtype=torch.long, device=device)
                tk_ids = None
                tk_logits = None

            inp = tokens[:, :-1]
            tgt = tokens[:, 1:]

            amp_on = device.type == "cuda"
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                outputs = text_model(input_ids=inp, use_cache=False)
                hidden = outputs.last_hidden_state

            micro_loss = chunked_lm_head_loss(
                hidden=hidden,
                targets=tgt,
                lm_head_module=model.lm_head,
                final_softcap=final_softcap,
                grad_accum=args.grad_accum,
                chunk_tokens=args.ce_chunk_tokens,
                amp_enabled=amp_on,
                teacher_topk_ids=tk_ids,
                teacher_topk_logits=tk_logits,
                kl_alpha=args.kl_alpha if use_kl_cache else 0.0,
                kl_temp=args.kl_temp,
            )
            del outputs, hidden, tk_ids, tk_logits
            step_loss += micro_loss / args.grad_accum

        torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
        optimizer.step()
        running_loss += step_loss

        if step % args.log_every == 0 or step == start_step + 1:
            dt = max(time.time() - t0, 1e-3)
            tok_done = (step - start_step) * args.batch_size * args.grad_accum * args.seq_len
            vram_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            avg_l = running_loss / (args.log_every if step > start_step + 1 else 1)
            running_loss = 0.0
            mode_tag = f"kl({args.kl_alpha:g})" if use_kl_cache else "ce"
            print(
                f"[step {step:5d}/{args.max_steps}] {mode_tag}={avg_l:.4f} | alpha={qat_state.alpha:.3f} "
                f"| lr={lr_now:.2e} | tok/s={tok_done / dt:,.0f} | vram={vram_gb:.2f}GB "
                f"| cursor=({streamer.file_idx}:{streamer.record_idx})"
            )

        if step % args.save_every == 0 or step == args.max_steps:
            torch.save(
                {
                    "step": step,
                    "file_idx": streamer.file_idx,
                    "record_idx": streamer.record_idx,
                    "text_model": {k: v.cpu() for k, v in text_model.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                },
                state_path,
            )
            export_gemma4_uor_r4_v3(
                text_model=text_model,
                lm_head=None if tie_emb else model.lm_head,
                text_cfg=text_cfg,
                tokenizer_json=tokenizer_json,
                out_path=args.out,
                model_id=f"{args.model}-uor-r4-{'kl-' if use_kl_cache else ''}step{step}",
                num_planes=args.planes,
                max_seq_len=max(1024, args.seq_len),
            )

    if args.export_d11_draft:
        if use_kl_cache and kl_iter is not None:
            draft_blocks = [next(kl_iter)[0].tolist() for _ in range(min(128, max(8, args.batch_size * 16)))]
        else:
            draft_blocks = [next(block_iter) for _ in range(min(128, max(8, args.batch_size * 16)))]
        export_d11_draft_table(draft_blocks, args.export_d11_draft)


if __name__ == "__main__":
    main()
