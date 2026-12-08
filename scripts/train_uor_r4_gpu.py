#!/usr/bin/env python3
"""
UOR-R4 Native GPU Trainer & `.uor-r4.bin` Exporter (RTX 4090 Edition — UOR4 v1 Dense + v2 Sparse 4D Hopf-MoE)

Trains a sovereign UOR-R4 Ternary Bit-Plane + Q15 Tsallis-16 Sparse Attention
causal language model directly on a local GPU (e.g., an RTX 4090 on `wick` over
a 1B-token distilled DeepSeek JSONL/Parquet/TXT corpus on ZFS), using:
  - Straight-Through Estimator (STE) Z/256Z Ternary Bit-Plane Linear Layers
    (1-plane 1.58-bit BitNet OR 3-plane 4-bit signed NAF ternary)
  - Softmax-Free Compact-Support Tsallis-16 Sparse Attention (0 exp() in browser):
      u = clamp(1 + (z - z_max)/16, 0, 1) -> w = u^16 / sum(u^16)
  - Sparse 4D Hopf-Routed Ternary Mixture-of-Experts (`UOR4 v2`):
      Routes tokens via linear router + learned 4D S^3 quaternion phase bias,
      activating only Top-K (K=2) ternary experts per token with Tsallis-16 weights
      and Switch load-balancing loss -> 5x-15x faster in-browser WebGPU speed!
  - Built-in Studio Agent Tool-Use & Self-Awareness Mixer (`--mix-studio-tools 0.05`):
      Teaches native `<tool_call>` JSON execution for `linux_exec`, `web_search`,
      `github_fetch`, `github_clone`, `workspace_list/read/write`, and `studio_view`.
  - Exact binary `.uor-r4.bin` (UOR4 v1 / v2) export loadable directly into the
    browser Studio via "Import .uor-r4.bin" (0 MatMul, 0 Softmax, WebGPU/WASM).

Quickstart on `wick` (RTX 4090 24 GB):
  # 1. 10-second GPU & export self-test:
  python3 train_uor_r4_gpu.py --smoke-test --preset hopf-moe-120m --planes 1

  # 2. Recommended RTX 4090 1B-token DeepSeek run (~403M total / ~53M active params, ~135 MB .uor-r4.bin):
  python3 train_uor_r4_gpu.py \\
    --data /path/to/zfs/deepseek_1b \\
    --tokenizer HuggingFaceTB/SmolLM2-135M-Instruct \\
    --preset hopf-moe-380m \\
    --planes 1 \\
    --seq-len 1024 \\
    --batch-size 4 \\
    --grad-accum 8 \\
    --mix-studio-tools 0.05 \\
    --steps 30000 \\
    --save-every 2000 \\
    --out uor_r4_hopf_moe_380m_deepseek.uor-r4.bin

Browser Speed & Size Guide (WebGPU `countOneBits()` / WASM 4x `i32.popcnt`):
  - hopf-moe-120m (12L x 512d, 16E top-2, ~109M total / 17M active, ~38 MB @ 1p): ~250-350 tok/s WebGPU
  - hopf-moe-380m (16L x 768d, 24E top-2, ~403M total / 53M active, ~135 MB @ 1p): ~110-180 tok/s WebGPU
  - hopf-moe-1b   (20L x 1024d, 32E top-2, ~1.11B total / 115M active, ~370 MB @ 1p): ~60-100 tok/s WebGPU
  - nano-18m      (6L x 384d dense, ~12 MB): ~220+ tok/s WebGPU
  - compact-48m   (12L x 512d dense, ~30 MB): ~120+ tok/s WebGPU
  - studio-135m   (30L x 576d dense, ~82 MB): ~65+ tok/s WebGPU
"""

import argparse
import glob
import gzip
import json
import math
import os
import random
import struct
import time
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint_fn


PRESETS: Dict[str, dict] = {
    # Strict Non-MoE UOR-R4 Native (UOR4 v1: 0 MoE, 0 Sparse-Routing, 0 MatMul, 0 Softmax in browser)
    "nano-18m": dict(layers=6, hidden=384, inter=1024, heads=6, kv_heads=2, max_seq=1024),
    "compact-48m": dict(layers=12, hidden=512, inter=1536, heads=8, kv_heads=2, max_seq=1024),
    "studio-135m": dict(layers=30, hidden=576, inter=1536, heads=9, kv_heads=3, max_seq=1024),
    "uor-r4-dense-350m": dict(layers=24, hidden=1024, inter=2816, heads=16, kv_heads=4, max_seq=1024),
    # Experimental Side-Branch: Sparse 4D Hopf-Routed Ternary MoE (UOR4 v2, tagged `uor-r4-exp/...`)
    "exp-hopf-moe-120m": dict(
        layers=12,
        hidden=512,
        inter=256,
        heads=8,
        kv_heads=2,
        max_seq=1024,
        num_experts=16,
        top_k=2,
        expert_inter=256,
    ),
    "exp-hopf-moe-380m": dict(
        layers=16,
        hidden=768,
        inter=384,
        heads=12,
        kv_heads=4,
        max_seq=1024,
        num_experts=24,
        top_k=2,
        expert_inter=384,
    ),
    "exp-hopf-moe-1b": dict(
        layers=20,
        hidden=1024,
        inter=512,
        heads=16,
        kv_heads=4,
        max_seq=1024,
        num_experts=32,
        top_k=2,
        expert_inter=512,
    ),
}
# Backwards-compatible preset aliases for exp-hopf-moe-*
PRESETS["hopf-moe-120m"] = PRESETS["exp-hopf-moe-120m"]
PRESETS["hopf-moe-380m"] = PRESETS["exp-hopf-moe-380m"]
PRESETS["hopf-moe-1b"] = PRESETS["exp-hopf-moe-1b"]

STUDIO_SYSTEM_PROMPT = (
    "You are UOR-R4, a sovereign in-browser 4D Hopf-Routed Ternary language model inside UOR-R4 Studio.\n"
    "You run locally with zero floating-point MatMuls and zero Softmax (Z/256Z bit-planes + Q15 Tsallis-16).\n"
    "For normal conversation, reply directly and concisely without calling tools.\n"
    "When the user asks to run shell commands, search the web, inspect/clone GitHub repos, edit files, "
    "or switch views, emit ONLY a single JSON tool call:\n"
    '<tool_call>{"name": "tool_name", "arguments": {...}}</tool_call>\n'
    "Available tools: linux_exec, web_search, github_fetch, github_clone, workspace_list, "
    "workspace_read, workspace_write, studio_view."
)

# Diverse ChatML multi-turn templates teaching exact Studio tool syntax + self-awareness + normal chat
STUDIO_TOOL_EXAMPLES: List[List[Tuple[str, str]]] = [
    [
        ("system", STUDIO_SYSTEM_PROMPT),
        ("user", "Hi! Who are you?"),
        (
            "assistant",
            "I'm UOR-R4, running natively in your browser inside UOR-R4 Studio using Z/256Z ternary bit-plane "
            "popcount arithmetic, 4D Hopf-routed sparse experts, and Q15 Tsallis-16 sparse attention. "
            "I can chat directly, run Linux commands, search the web, clone GitHub repos, or edit files in your workspace. What would you like to work on?",
        ),
    ],
    [
        ("system", STUDIO_SYSTEM_PROMPT),
        ("user", "List the files in my workspace."),
        ("assistant", '<tool_call>{"name": "workspace_list", "arguments": {}}</tool_call>'),
        ("user", "<tool_response name=\"workspace_list\">\nREADME.md\nsrc/app.ts\npackage.json\n</tool_response>"),
        ("assistant", "Your workspace contains `README.md`, `src/app.ts`, and `package.json`. Let me know which file you'd like me to inspect or edit."),
    ],
    [
        ("system", STUDIO_SYSTEM_PROMPT),
        ("user", "Run `uname -a && ls -la` in the Linux terminal."),
        ("assistant", '<tool_call>{"name": "linux_exec", "arguments": {"command": "uname -a && ls -la"}}</tool_call>'),
        ("user", "<tool_response name=\"linux_exec\">\nLinux studio 6.8.0 x86_64 GNU/Linux\ntotal 16\ndrwxr-xr-x 3 user user 4096 src\n-rw-r--r-- 1 user user 512 README.md\n</tool_response>"),
        ("assistant", "The shell is running Linux 6.8.0 (x86_64) and the workspace directory contains `src/` and `README.md`."),
    ],
    [
        ("system", STUDIO_SYSTEM_PROMPT),
        ("user", "Search the web for BitNet b1.58 ternary quantization."),
        ("assistant", '<tool_call>{"name": "web_search", "arguments": {"query": "BitNet b1.58 ternary quantization"}}</tool_call>'),
        (
            "user",
            "<tool_response name=\"web_search\">\n1. The Era of 1-bit LLMs (BitNet b1.58) — Weights constrained to {-1, 0, +1} match FP16 perplexity while eliminating floating-point multiplies.\n</tool_response>",
        ),
        (
            "assistant",
            "BitNet b1.58 constrains neural network weights to ternary values `{-1, 0, +1}` (~1.58 bits per weight), "
            "matching FP16 LLM accuracy at scale while replacing floating-point matrix multiplications with integer additions and bitwise popcount operations.",
        ),
    ],
    [
        ("system", STUDIO_SYSTEM_PROMPT),
        ("user", "Clone uor-foundation/uor-r4 into my workspace so we can inspect its files."),
        ("assistant", '<tool_call>{"name": "github_clone", "arguments": {"repo": "uor-foundation/uor-r4", "max_files": 12}}</tool_call>'),
        (
            "user",
            "<tool_response name=\"github_clone\">\nCloned uor-foundation/uor-r4 (branch main) into repos/uor-foundation-uor-r4 (8 files):\n- repos/uor-foundation-uor-r4/README.md\n- repos/uor-foundation-uor-r4/Cargo.toml\n</tool_response>",
        ),
        (
            "assistant",
            "I cloned `uor-foundation/uor-r4` into `repos/uor-foundation-uor-r4` and opened the first file in the Editor. "
            "Want me to read `Cargo.toml` or inspect a specific module?",
        ),
    ],
    [
        ("system", STUDIO_SYSTEM_PROMPT),
        ("user", "Check the README of torvalds/linux on GitHub without cloning it."),
        ("assistant", '<tool_call>{"name": "github_fetch", "arguments": {"repo": "torvalds/linux", "path": "README"}}</tool_call>'),
        ("user", "<tool_response name=\"github_fetch\">\nLinux kernel\n============\nThere are several guides for kernel developers and users.\n</tool_response>"),
        ("assistant", "The `torvalds/linux` README introduces the Linux kernel documentation and directs developers to the `Documentation/` guides."),
    ],
    [
        ("system", STUDIO_SYSTEM_PROMPT),
        ("user", "Create a file hello.py that prints the first 10 Fibonacci numbers and run it."),
        (
            "assistant",
            '<tool_call>{"name": "workspace_write", "arguments": {"path": "hello.py", "content": "a, b = 0, 1\\nfor _ in range(10):\\n    print(a)\\n    a, b = b, a + b\\n"}}</tool_call>',
        ),
        ("user", "<tool_response name=\"workspace_write\">\nWrote hello.py (68 bytes).\n</tool_response>"),
        ("assistant", '<tool_call>{"name": "linux_exec", "arguments": {"command": "python3 hello.py"}}</tool_call>'),
        ("user", "<tool_response name=\"linux_exec\">\n0\n1\n1\n2\n3\n5\n8\n13\n21\n34\n</tool_response>"),
        ("assistant", "I created `hello.py` and ran it — it printed the first 10 Fibonacci numbers (`0` through `34`)."),
    ],
    [
        ("system", STUDIO_SYSTEM_PROMPT),
        ("user", "Switch the studio to the 4D Hopf view."),
        ("assistant", '<tool_call>{"name": "studio_view", "arguments": {"view": "hopf"}}</tool_call>'),
        ("user", "<tool_response name=\"studio_view\">\nSwitched studio view to hopf.\n</tool_response>"),
        ("assistant", "Switched back to the live 4D Hopf fiber visualization."),
    ],
    [
        ("system", STUDIO_SYSTEM_PROMPT),
        ("user", "Read src/app.ts and tell me what it exports."),
        ("assistant", '<tool_call>{"name": "workspace_read", "arguments": {"path": "src/app.ts"}}</tool_call>'),
        ("user", "<tool_response name=\"workspace_read\">\nexport function greet(name: string) { return `Hello ${name}`; }\n</tool_response>"),
        ("assistant", "`src/app.ts` exports a single `greet(name: string)` function that returns `Hello ${name}`."),
    ],
]


def format_chatml(turns: List[Tuple[str, str]]) -> str:
    return "".join(f"<|im_start|>{role}\n{content}<|im_end|>\n" for role, content in turns)


def ste_quantize_z256(w: torch.Tensor, num_planes: int = 1) -> torch.Tensor:
    """Straight-through Z/256Z per-32-weight-block ternary/NAF quantization."""
    orig_shape = w.shape
    rows, cols = w.shape
    pad = (32 - (cols % 32)) % 32
    w_pad = F.pad(w, (0, pad)) if pad else w
    blocks = w_pad.view(rows, -1, 32)
    if num_planes == 1:
        scale = blocks.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        q = torch.clamp(torch.round(blocks / scale), -1.0, 1.0)
    else:
        scale = (blocks.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-6)
        q = torch.clamp(torch.round(blocks / scale), -7.0, 7.0)
    deq = (q * scale).view(rows, -1)[:, :cols].view(orig_shape)
    return w + (deq - w).detach()


class TernaryLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, num_planes: int = 1):
        super().__init__()
        self.num_planes = num_planes
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = ste_quantize_z256(self.weight, self.num_planes)
        return F.linear(x, wq)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        norm = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * norm).to(orig_dtype) * self.weight


def apply_half_split_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)


def tsallis16_simplex(scores: torch.Tensor) -> torch.Tensor:
    """Softmax-Free Compact-Support Tsallis-16 kernel (matches browser Q15 & WGSL kernels!)."""
    s = scores.float()
    z_max = s.amax(dim=-1, keepdim=True)
    d = s - z_max
    u = torch.clamp(1.0 + d / 16.0, min=0.0, max=1.0)
    # 4 squarings -> u^16 (exact zero for d <= -16)
    u = u * u
    u = u * u
    u = u * u
    w = u * u
    return (w / w.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(scores.dtype)


def compute_token_hopf_s3(idx: torch.Tensor) -> torch.Tensor:
    """
    Deterministic unit S^3 quaternion [qa, qb, qc, qd] per token/position for training
    4D Hopf phase bias (`hopf_phase_bias`) cleanly on GPU without sequential Python loops.
    """
    B, T = idx.shape
    pos = torch.arange(T, device=idx.device, dtype=torch.float32).unsqueeze(0)
    tok = (idx & 4095).float()
    # Hopf coordinates on S^3: (cos(eta)*cos(xi1), cos(eta)*sin(xi1), sin(eta)*cos(xi2), sin(eta)*sin(xi2))
    eta = 0.5 * math.pi * ((tok * 0.61803398875 + pos * 0.03125) % 1.0)
    xi1 = 2.0 * math.pi * ((tok * 0.38196601125 + pos * 0.078125) % 1.0)
    xi2 = 2.0 * math.pi * ((tok * 0.23606797750 + pos * 0.125) % 1.0)
    ce, se = torch.cos(eta), torch.sin(eta)
    return torch.stack(
        [ce * torch.cos(xi1), ce * torch.sin(xi1), se * torch.cos(xi2), se * torch.sin(xi2)],
        dim=-1,
    )  # [B, T, 4], exact unit norm on S^3


class TernarySwiGLUExpert(nn.Module):
    def __init__(self, hidden: int, expert_inter: int, num_planes: int):
        super().__init__()
        self.gate_proj = TernaryLinear(hidden, expert_inter, num_planes)
        self.up_proj = TernaryLinear(hidden, expert_inter, num_planes)
        self.down_proj = TernaryLinear(expert_inter, hidden, num_planes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class HopfSparseMoe(nn.Module):
    """
    UOR4 v2 Sparse 4D Hopf-Routed Ternary Mixture-of-Experts.
    Matches `HOPF_MOE_ROUTER_WGSL` + `MOE_TERNARY_MATVEC_WGSL` in WebGPU and CPU WASM byte-for-byte.
    """

    def __init__(self, hidden: int, expert_inter: int, num_experts: int, top_k: int, num_planes: int):
        super().__init__()
        self.hidden = hidden
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(hidden, num_experts, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        self.hopf_phase_bias = nn.Parameter(torch.empty(num_experts, 4))
        nn.init.normal_(self.hopf_phase_bias, mean=0.0, std=0.02)
        self.experts = nn.ModuleList(
            [TernarySwiGLUExpert(hidden, expert_inter, num_planes) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor, hopf_q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)  # [N, C]
        q_flat = hopf_q.reshape(-1, 4).to(x.dtype)  # [N, 4]

        # Router score = dot(routerW[e], xb) + dot(hopfPhaseBias[e], [qa, qb, qc, qd])
        logits = self.router(x_flat) + F.linear(q_flat, self.hopf_phase_bias.to(x.dtype))  # [N, E]

        # Switch load-balancing auxiliary loss (prevents expert collapse!)
        full_probs = tsallis16_simplex(logits).float()  # [N, E]
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)  # [N, K]
        topk_weights = tsallis16_simplex(topk_vals)  # [N, K], 0 exp()!

        with torch.no_grad():
            one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float().sum(dim=1) / float(self.top_k)
            frac_tokens = one_hot.mean(dim=0)  # [E]
        mean_prob = full_probs.mean(dim=0)  # [E]
        aux_loss = float(self.num_experts) * torch.sum(frac_tokens * mean_prob)

        # Sparse expert dispatch: only compute active tokens per expert!
        out_flat = torch.zeros_like(x_flat)
        for e_idx, expert in enumerate(self.experts):
            token_indices, slot_indices = torch.where(topk_idx == e_idx)
            if token_indices.numel() == 0:
                continue
            x_e = x_flat.index_select(0, token_indices)
            y_e = expert(x_e)
            w_e = topk_weights[token_indices, slot_indices].unsqueeze(-1)
            out_flat.index_add_(0, token_indices, (y_e * w_e).to(out_flat.dtype))

        return out_flat.view(B, T, C), aux_loss


class UorR4Block(nn.Module):
    def __init__(
        self,
        hidden: int,
        inter: int,
        heads: int,
        kv_heads: int,
        num_planes: int,
        num_experts: int = 0,
        top_k: int = 2,
        expert_inter: int = 0,
    ):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // heads
        self.is_moe = num_experts > 1

        self.input_norm = RMSNorm(hidden)
        self.q_proj = TernaryLinear(hidden, heads * self.head_dim, num_planes)
        self.k_proj = TernaryLinear(hidden, kv_heads * self.head_dim, num_planes)
        self.v_proj = TernaryLinear(hidden, kv_heads * self.head_dim, num_planes)
        self.o_proj = TernaryLinear(heads * self.head_dim, hidden, num_planes)
        self.post_norm = RMSNorm(hidden)

        if self.is_moe:
            self.moe = HopfSparseMoe(hidden, expert_inter or inter, num_experts, top_k, num_planes)
        else:
            self.gate_proj = TernaryLinear(hidden, inter, num_planes)
            self.up_proj = TernaryLinear(hidden, inter, num_planes)
            self.down_proj = TernaryLinear(inter, hidden, num_planes)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        hopf_q: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        h = self.input_norm(x)
        q = self.q_proj(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        q = apply_half_split_rope(q, cos, sin)
        k = apply_half_split_rope(k, cos, sin)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(mask[:, :, :T, :T] == 0, -1e4)
        attn_w = tsallis16_simplex(scores)
        out = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o_proj(out)

        h2 = self.post_norm(x)
        if self.is_moe:
            moe_out, aux_loss = self.moe(h2, hopf_q)
            x = x + moe_out
            return x, aux_loss
        else:
            x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
            return x, x.new_zeros(())


class UorR4Model(nn.Module):
    def __init__(self, vocab_size: int, cfg: dict, num_planes: int = 1, use_grad_checkpoint: bool = False):
        super().__init__()
        self.vocab_size = vocab_size
        self.cfg = cfg
        self.num_planes = num_planes
        self.use_grad_checkpoint = use_grad_checkpoint
        self.head_dim = cfg["hidden"] // cfg["heads"]
        self.is_moe = int(cfg.get("num_experts", 0)) > 1

        self.embed = nn.Embedding(vocab_size, cfg["hidden"])
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList(
            [
                UorR4Block(
                    cfg["hidden"],
                    cfg["inter"],
                    cfg["heads"],
                    cfg["kv_heads"],
                    num_planes,
                    num_experts=int(cfg.get("num_experts", 0)),
                    top_k=int(cfg.get("top_k", 2)),
                    expert_inter=int(cfg.get("expert_inter", cfg["inter"])),
                )
                for _ in range(cfg["layers"])
            ]
        )
        self.final_norm = RMSNorm(cfg["hidden"])

        # Precompute RoPE tables (matches browser half-split RoPE with theta=10000)
        half = self.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / self.head_dim))
        t = torch.arange(cfg["max_seq"], dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(cfg["max_seq"], cfg["max_seq"]))[None, None, :, :],
            persistent=False,
        )

    def forward(self, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        # B2 parity fix: use quantized Z/256Z STE embedding table for BOTH lookup and tied LM head
        w_embed = ste_quantize_z256(self.embed.weight, self.num_planes)
        x = F.embedding(idx, w_embed)
        cos = self.rope_cos[:, :, :T, :].to(x.dtype)
        sin = self.rope_sin[:, :, :T, :].to(x.dtype)
        hopf_q = compute_token_hopf_s3(idx)

        total_aux = x.new_zeros((), dtype=torch.float32)
        for layer in self.layers:
            if self.use_grad_checkpoint and self.training:
                x, aux = grad_checkpoint_fn(layer, x, cos, sin, self.causal_mask, hopf_q, use_reentrant=False)
            else:
                x, aux = layer(x, cos, sin, self.causal_mask, hopf_q)
            total_aux = total_aux + aux.float()

        x = self.final_norm(x)
        logits = F.linear(x, w_embed)
        return logits, total_aux / max(1, len(self.layers))


def pack_ternary_z256_numpy(weight_f32: np.ndarray, num_planes: int = 1) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Exact bit-for-bit packer matching `packFloatMatrixToTernaryBitPlanes` in browser."""
    rows, cols = weight_f32.shape
    blocks_per_row = (cols + 31) // 32
    pad = blocks_per_row * 32 - cols
    w = np.pad(weight_f32, ((0, 0), (0, pad))) if pad > 0 else weight_f32
    w_blocks = w.reshape(rows * blocks_per_row, 32)

    if num_planes == 1:
        scales = np.maximum(np.mean(np.abs(w_blocks), axis=1), 1e-6).astype(np.float32)
        q = np.clip(np.round(w_blocks / scales[:, None]), -1, 1).astype(np.int32)
    else:
        scales = np.maximum(np.max(np.abs(w_blocks), axis=1) / 7.0, 1e-6).astype(np.float32)
        q = np.clip(np.round(w_blocks / scales[:, None]), -7, 7).astype(np.int32)

    mag = np.abs(q)
    bit_shifts = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, :]
    sign_bits = np.sum(((q < 0).astype(np.uint32) * bit_shifts), axis=1, dtype=np.uint32)
    m0 = np.sum((((mag & 1) != 0).astype(np.uint32) * bit_shifts), axis=1, dtype=np.uint32)

    if num_planes == 3:
        m1 = np.sum((((mag & 2) != 0).astype(np.uint32) * bit_shifts), axis=1, dtype=np.uint32)
        m2 = np.sum((((mag & 4) != 0).astype(np.uint32) * bit_shifts), axis=1, dtype=np.uint32)
        packed = np.stack([sign_bits, m0, m1, m2], axis=1).reshape(-1).astype(np.uint32)
    else:
        packed = np.stack([sign_bits, m0], axis=1).reshape(-1).astype(np.uint32)

    recon = (q * scales[:, None])[:, :32]
    sig = float(np.sum(w_blocks * w_blocks))
    err = float(np.sum((w_blocks - recon) ** 2))
    snr_db = 10.0 * math.log10(sig / max(err, 1e-12)) if sig > 0 else 40.0
    zero_frac = float(np.mean(q == 0))
    return packed, scales, snr_db, zero_frac


def export_uor_r4_binary(
    model: UorR4Model,
    tokenizer_json: dict,
    model_id: str,
    out_path: str,
) -> None:
    """Exports exact `UOR4` v1 (dense) or v2 (Sparse 4D Hopf-MoE) binary checkpoint for Browser Studio."""
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    chunks: List[bytes] = []
    tensors: List[dict] = []
    data_offset = 0
    snr_list: List[float] = []
    zero_list: List[float] = []
    orig_bytes = 0

    def push_bytes(raw: bytes) -> int:
        nonlocal data_offset
        start = data_offset
        chunks.append(raw)
        pad = ((len(raw) + 3) & ~3) - len(raw)
        if pad:
            chunks.append(b"\x00" * pad)
        data_offset += len(raw) + pad
        return start

    def add_ternary(name: str, tensor: torch.Tensor) -> None:
        nonlocal orig_bytes
        arr = tensor.detach().float().cpu().numpy()
        rows, cols = arr.shape
        orig_bytes += rows * cols * 2
        packed, scales, snr_db, zero_frac = pack_ternary_z256_numpy(arr, raw_model.num_planes)
        snr_list.append(snr_db)
        zero_list.append(zero_frac)
        bits_raw = packed.tobytes()
        scales_raw = scales.tobytes()
        tensors.append(
            {
                "name": name,
                "kind": "ternary",
                "rows": rows,
                "cols": cols,
                "blocksPerRow": (cols + 31) // 32,
                "numPlanes": raw_model.num_planes,
                "snrDb": snr_db,
                "zeroFraction": zero_frac,
                "bitsOffset": push_bytes(bits_raw),
                "bitsBytes": len(bits_raw),
                "scalesOffset": push_bytes(scales_raw),
                "scalesBytes": len(scales_raw),
            }
        )

    def add_f32(name: str, tensor: torch.Tensor) -> None:
        raw = tensor.detach().float().cpu().numpy().astype(np.float32).tobytes()
        tensors.append(
            {
                "name": name,
                "kind": "f32",
                "f32Offset": push_bytes(raw),
                "f32Bytes": len(raw),
            }
        )

    add_ternary("embed", raw_model.embed.weight)
    add_f32("final_norm", raw_model.final_norm.weight)
    for i, layer in enumerate(raw_model.layers):
        add_f32(f"l{i}.in_norm", layer.input_norm.weight)
        add_f32(f"l{i}.post_norm", layer.post_norm.weight)
        add_ternary(f"l{i}.q", layer.q_proj.weight)
        add_ternary(f"l{i}.k", layer.k_proj.weight)
        add_ternary(f"l{i}.v", layer.v_proj.weight)
        add_ternary(f"l{i}.o", layer.o_proj.weight)
        if layer.is_moe:
            add_f32(f"l{i}.router", layer.moe.router.weight)
            add_f32(f"l{i}.hopf_bias", layer.moe.hopf_phase_bias)
            for e_idx, ex in enumerate(layer.moe.experts):
                add_ternary(f"l{i}.e{e_idx}.gate", ex.gate_proj.weight)
                add_ternary(f"l{i}.e{e_idx}.up", ex.up_proj.weight)
                add_ternary(f"l{i}.e{e_idx}.down", ex.down_proj.weight)
        else:
            add_ternary(f"l{i}.gate", layer.gate_proj.weight)
            add_ternary(f"l{i}.up", layer.up_proj.weight)
            add_ternary(f"l{i}.down", layer.down_proj.weight)

    cfg = raw_model.cfg
    config_dict = {
        "modelId": model_id,
        "architecture": "uor-hopf-moe" if raw_model.is_moe else ("bitnet" if raw_model.num_planes == 1 else "llama"),
        "vocabSize": raw_model.vocab_size,
        "hiddenSize": cfg["hidden"],
        "intermediateSize": cfg["inter"],
        "numLayers": cfg["layers"],
        "numAttentionHeads": cfg["heads"],
        "numKeyValueHeads": cfg["kv_heads"],
        "headDim": raw_model.head_dim,
        "rmsNormEps": 1e-5,
        "ropeTheta": 10000.0,
        "maxSeqLen": cfg["max_seq"],
        "tieWordEmbeddings": True,
        "numPlanes": raw_model.num_planes,
        "originalBytes": orig_bytes,
        "convertedBytes": data_offset,
        "avgSnrDb": float(np.mean(snr_list)),
        "avgSparsity": float(np.mean(zero_list)),
    }
    if raw_model.is_moe:
        config_dict["numExperts"] = int(cfg["num_experts"])
        config_dict["numExpertsPerToken"] = int(cfg.get("top_k", 2))
        config_dict["expertIntermediateSize"] = int(cfg.get("expert_inter", cfg["inter"]))

    manifest = {
        "config": config_dict,
        "tokenizerJson": tokenizer_json,
        "tensors": tensors,
    }
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    manifest_padded = (len(manifest_bytes) + 3) & ~3
    version = 2 if raw_model.is_moe else 1
    header = struct.pack("<IIII", 0x34524F55, version, len(manifest_bytes), manifest_padded)

    tmp_path = f"{out_path}.tmp"
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(manifest_bytes)
        if manifest_padded > len(manifest_bytes):
            f.write(b"\x00" * (manifest_padded - len(manifest_bytes)))
        for c in chunks:
            f.write(c)
    os.replace(tmp_path, out_path)

    kind_str = f"UOR4 v{version} ({'Hopf-MoE' if raw_model.is_moe else 'Dense'})"
    print(f"[Exported {kind_str}] {out_path} ({os.path.getsize(out_path) / 1048576:.1f} MB · SNR {np.mean(snr_list):.1f} dB · sparsity {np.mean(zero_list)*100:.1f}%)")


def discover_data_files(data_spec: str) -> List[str]:
    """Recursively discovers .jsonl, .jsonl.gz, .json, .parquet, .txt, .md files."""
    valid_exts = (".jsonl", ".jsonl.gz", ".json", ".parquet", ".txt", ".md")
    if os.path.isdir(data_spec):
        found: List[str] = []
        for root, _, names in os.walk(data_spec):
            for n in sorted(names):
                if n.lower().endswith(valid_exts):
                    found.append(os.path.join(root, n))
        return found
    matched = sorted(glob.glob(data_spec, recursive=True))
    return matched if matched else ([data_spec] if os.path.exists(data_spec) else [])


def extract_record_text(obj: dict) -> Optional[str]:
    """Converts common DeepSeek / ShareGPT / Alpaca / ChatML / raw text JSON schemas to ChatML."""
    if not isinstance(obj, dict):
        return None
    if "messages" in obj and isinstance(obj["messages"], list):
        parts = []
        for m in obj["messages"]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            reasoning = m.get("reasoning_content")
            if reasoning and role == "assistant":
                content = f"<think>\n{reasoning}\n</think>\n{content}"
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        return "".join(parts) if parts else None
    if "conversations" in obj and isinstance(obj["conversations"], list):
        parts = []
        role_map = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}
        for m in obj["conversations"]:
            if not isinstance(m, dict):
                continue
            role = role_map.get(str(m.get("from", m.get("role", "user"))).lower(), "user")
            val = str(m.get("value", m.get("content", "")))
            parts.append(f"<|im_start|>{role}\n{val}<|im_end|>\n")
        return "".join(parts) if parts else None
    if "prompt" in obj and ("response" in obj or "completion" in obj or "output" in obj):
        ans = obj.get("response", obj.get("completion", obj.get("output", "")))
        reasoning = obj.get("reasoning_content") or obj.get("reasoning")
        if reasoning:
            ans = f"<think>\n{reasoning}\n</think>\n{ans}"
        return f"<|im_start|>user\n{obj['prompt']}<|im_end|>\n<|im_start|>assistant\n{ans}<|im_end|>\n"
    if "instruction" in obj and ("output" in obj or "response" in obj):
        inp = str(obj.get("input", "")).strip()
        user_msg = f"{obj['instruction']}\n\n{inp}" if inp else str(obj["instruction"])
        ans = obj.get("output", obj.get("response", ""))
        return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{ans}<|im_end|>\n"
    if "question" in obj and "answer" in obj:
        return f"<|im_start|>user\n{obj['question']}<|im_end|>\n<|im_start|>assistant\n{obj['answer']}<|im_end|>\n"
    for key in ("text", "content", "body", "markdown"):
        if key in obj and obj[key]:
            return str(obj[key])
    return None


def stream_text_records(data_spec: str, mix_studio_tools: float = 0.05) -> Iterator[str]:
    """Infinite streaming corpus iterator supporting JSONL, JSONL.GZ, Parquet, and TXT + Studio Tool Mixer."""
    files = discover_data_files(data_spec)
    if not files:
        raise FileNotFoundError(f"No readable corpus files found for --data {data_spec!r}")
    print(f"[Corpus] Discovered {len(files)} file(s) (e.g. {files[0]}) · studio_tool_mix={mix_studio_tools*100:.1f}%")

    rng = random.Random(42)
    tool_texts = [format_chatml(ex) for ex in STUDIO_TOOL_EXAMPLES]

    def maybe_yield_tool() -> Optional[str]:
        if mix_studio_tools > 0 and rng.random() < mix_studio_tools:
            return rng.choice(tool_texts)
        return None

    while True:
        order = list(files)
        rng.shuffle(order)
        for fp in order:
            low = fp.lower()
            if low.endswith(".parquet"):
                try:
                    import pyarrow.parquet as pq  # pip install pyarrow
                except ImportError as exc:
                    raise RuntimeError(
                        f"Found Parquet file {fp}, but `pyarrow` is not installed. Run: pip install pyarrow"
                    ) from exc
                pf = pq.ParquetFile(fp)
                for rg in range(pf.num_row_groups):
                    table = pf.read_row_group(rg)
                    for row in table.to_pylist():
                        tool_sample = maybe_yield_tool()
                        if tool_sample:
                            yield tool_sample
                        txt = extract_record_text(row)
                        if txt:
                            yield txt
                continue

            opener = gzip.open if low.endswith(".gz") else open
            with opener(fp, "rt", encoding="utf-8", errors="ignore") as f:
                if low.endswith(".json"):
                    try:
                        data = json.load(f)
                        items = data if isinstance(data, list) else [data]
                        for item in items:
                            tool_sample = maybe_yield_tool()
                            if tool_sample:
                                yield tool_sample
                            txt = extract_record_text(item)
                            if txt:
                                yield txt
                    except Exception:
                        continue
                    continue

                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    tool_sample = maybe_yield_tool()
                    if tool_sample:
                        yield tool_sample
                    if low.endswith(".jsonl") or low.endswith(".jsonl.gz") or line.startswith("{"):
                        try:
                            txt = extract_record_text(json.loads(line))
                            if txt:
                                yield txt
                        except Exception:
                            continue
                    else:
                        yield line + "\n"


def stream_smoke_records() -> Iterator[str]:
    tool_texts = [format_chatml(ex) for ex in STUDIO_TOOL_EXAMPLES]
    i = 0
    while True:
        yield tool_texts[i % len(tool_texts)]
        i += 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train native UOR-R4 (v1 Dense or v2 Sparse 4D Hopf-MoE) Ternary + Tsallis-16 model on GPU"
    )
    parser.add_argument("--data", default="", help="File, directory, or glob to DeepSeek JSONL/Parquet/TXT corpus")
    parser.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M-Instruct", help="HF repo or local tokenizer.json")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="studio-135m")
    parser.add_argument("--planes", type=int, choices=[1, 3], default=1, help="1 = 1.58-bit BitNet (fastest!), 3 = 4-bit NAF")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation micro-steps per optimizer step")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--aux-loss-coef", type=float, default=0.01, help="MoE load-balancing auxiliary loss weight")
    parser.add_argument("--mix-studio-tools", type=float, default=0.05, help="Fraction of Studio tool-use dialogues mixed in")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable activation checkpointing (recommended for 350M-1B)")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile() on CUDA")
    parser.add_argument("--resume", default="", help="Optional .pt training checkpoint to resume from")
    parser.add_argument("--ckpt-path", default="", help="Path for periodic PyTorch resume checkpoint (defaults to <out>.pt)")
    parser.add_argument("--out", default="uor_r4_native.uor-r4.bin")
    parser.add_argument("--smoke-test", action="store_true", help="Run a 3-step synthetic GPU & .uor-r4.bin export test")
    args = parser.parse_args()

    if not args.smoke_test and not args.data:
        parser.error("--data is required unless --smoke-test is set")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    from tokenizers import Tokenizer  # pip install tokenizers

    if os.path.isfile(args.tokenizer):
        tok_path = args.tokenizer
    else:
        from huggingface_hub import hf_hub_download  # pip install huggingface_hub
        tok_path = hf_hub_download(args.tokenizer, "tokenizer.json")

    with open(tok_path, "r", encoding="utf-8") as f:
        tokenizer_json = json.load(f)
    tok = Tokenizer.from_file(tok_path)
    vocab_size = tok.get_vocab_size()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dict(PRESETS[args.preset])
    if args.seq_len > cfg["max_seq"]:
        cfg["max_seq"] = args.seq_len

    model = UorR4Model(
        vocab_size,
        cfg,
        num_planes=args.planes,
        use_grad_checkpoint=args.grad_checkpoint,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    if model.is_moe:
        expert_params = sum(
            p.numel() for layer in model.layers for p in layer.moe.experts.parameters()
        )
        active_expert_params = expert_params * (cfg["top_k"] / cfg["num_experts"])
        active_params = (total_params - expert_params) + active_expert_params
        arch_desc = f"Sparse 4D Hopf-MoE ({cfg['num_experts']}E top-{cfg['top_k']} · {total_params/1e6:.1f}M total / {active_params/1e6:.1f}M active)"
    else:
        arch_desc = f"Dense ({total_params/1e6:.1f}M params)"

    print(
        f"[UOR-R4 Native GPU Trainer] {args.preset} · {arch_desc} · "
        f"{args.planes}-plane Z/256Z · Tsallis-16 · dtype={args.dtype} · device={device}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    start_step = 0
    ckpt_path = args.ckpt_path or f"{args.out}.pt"

    if args.resume and os.path.isfile(args.resume):
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start_step = int(state.get("step", 0))
        print(f"[Resumed] Loaded {args.resume} at step {start_step}")

    if args.compile and device.type == "cuda":
        model = torch.compile(model)

    use_amp = device.type == "cuda" and args.dtype in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    use_scaler = device.type == "cuda" and args.dtype == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if args.smoke_test:
        args.steps = start_step + 3
        args.seq_len = min(args.seq_len, 128)
        args.batch_size = min(args.batch_size, 2)
        args.grad_accum = 1
        stream = stream_smoke_records()
    else:
        stream = stream_text_records(args.data, mix_studio_tools=args.mix_studio_tools)

    token_buf: List[int] = []
    t0 = time.time()
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(f"[Schedule] steps={args.steps} · tokens/step={tokens_per_step:,} · total={(args.steps - start_step) * tokens_per_step / 1e6:.1f}M tokens")

    for step in range(start_step + 1, args.steps + 1):
        # Cosine LR schedule with warmup
        warmup = min(400, max(10, args.steps // 20))
        if step < warmup:
            lr = args.lr * step / float(warmup)
        else:
            progress = (step - warmup) / max(1, args.steps - warmup)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        accum_ce = 0.0
        accum_aux = 0.0

        for _ in range(args.grad_accum):
            need = args.batch_size * (args.seq_len + 1)
            while len(token_buf) < need:
                token_buf.extend(tok.encode(next(stream)).ids)

            chunk = token_buf[:need]
            token_buf = token_buf[need:]
            batch = torch.tensor(chunk, dtype=torch.long, device=device).view(args.batch_size, args.seq_len + 1)
            x, y = batch[:, :-1], batch[:, 1:]

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, aux_loss = model(x)
                ce_loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
                loss = (ce_loss + args.aux_loss_coef * aux_loss) / float(args.grad_accum)

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            accum_ce += float(ce_loss.item()) / float(args.grad_accum)
            accum_aux += float(aux_loss.item()) / float(args.grad_accum)

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step % 50 == 0 or step == start_step + 1 or args.smoke_test:
            dt = max(1e-3, time.time() - t0)
            toks_seen = (step - start_step) * tokens_per_step
            print(
                f"step {step:6d}/{args.steps} | ce {accum_ce:.4f} | aux {accum_aux:.3f} | "
                f"lr {lr:.2e} | {toks_seen / dt:,.0f} tok/s"
            )

        if not args.smoke_test and args.save_every > 0 and step % args.save_every == 0:
            raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
            label_ns = "uor-r4-exp" if raw_m.is_moe else "uor-r4"
            export_uor_r4_binary(model, tokenizer_json, f"{label_ns}/{args.preset}-deepseek", args.out)
            torch.save({"step": step, "model": raw_m.state_dict(), "opt": opt.state_dict()}, ckpt_path)
            print(f"[Checkpoint] Saved resume state -> {ckpt_path}")

    raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
    label_ns = "uor-r4-exp" if raw_m.is_moe else "uor-r4"
    export_uor_r4_binary(model, tokenizer_json, f"{label_ns}/{args.preset}-deepseek", args.out)
    if not args.smoke_test:
        torch.save({"step": args.steps, "model": raw_m.state_dict(), "opt": opt.state_dict()}, ckpt_path)
        print(f"[Done] Final `.uor-r4.bin` ready to drop into UOR-R4 Studio: {args.out}")


if __name__ == "__main__":
    main()
