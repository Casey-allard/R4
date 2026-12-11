# UOR-R4 Native (`uor-r4-native`)

Pure **Rust + CUDA** native UOR-R4 architecture (zero Python, zero PyTorch, zero dense MatMul, zero Softmax, zero WebGPU required for serving).

## Core Mathematical Primitives (Train = Serve, Bit-Identical)
1. **2-Bit Z/256Z Bit-Plane Ternary Arithmetic (`{-1, 0, +1}`)** — packed `(pos, neg)` bit-planes executed via `i8x16.popcnt` / `u64::count_ones()` on laptop & phone CPUs (WASM SIMD128 / AVX2 / NEON) and unpacked in registers into native SM_89 INT8 Tensor Cores (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) on `wick`'s RTX 4090.
2. **$O(1)$ Hopf $S^3 \to S^2 \times S^1$ + Spherical Harmonics ($L=4$) + $\text{Cl}(0,6)$ Holonomy** — replaces $O(T)$ KV-cache attention with a constant-size L1-resident Q15 harmonic field (25 real harmonics × 8 heads × 4 radial $U(1)$ winding shells).
3. **Exact Addressed Clifford Object Store** — zero-crosstalk associative memory keyed by `(64-bit Theorem 4.1 sign code, Hopf S² base, U(1) speaker phase, Cl(0,6) frame)` with orthogonal speaker phases (`User=0`, `Assistant=π/2`, `Tool=π`) and Integer Epanechnikov Sparsemax.
4. **H4 120-Icosian Hopf-Routed Sparse 2-Bit Experts** — routes directly via `Hamilton_IcosianHard` on $S^3$ to Top-2 of 120 geometric experts per block.
5. **256-Cell $E_8$ Prime-Zeta Two-Stage CSR Readout** — scores 256 cells, then only the 256 candidates in the top-2 cells (`~16–32 KB` readout instead of a 210 MB dense LM head).

## Operating Tiers (Identical Architecture, Two Active Budgets)
| Tier | Blocks × Width | Experts (Top-2) | Total 2-Bit Params | Active / Token | Target Laptop / Phone CPU (No WebGPU) |
|---|---|---|---|---|---|
| `uor-hopf-256k` | `6 × 256` (`inter=128`) | `120` H4 | 55.6M (~14 MB) | **233.4 KB** (L2-resident) | 15,000–40,000 tok/s native laptop · 4,000+ browser WASM |
| `uor-hopf-1.5m` | `8 × 512` (`inter=384`) | `120` H4 | 394.4M (~99 MB) | **1,612.5 KB** (L2-resident) | 4,000–12,000 tok/s native laptop · 1,000+ browser WASM |

## Gate 0: Prove Real CPU Speed Before Training 1 Step ($0 GPU Cost)
```bash
# Native CPU benchmark on laptop / wick
RUSTFLAGS="-C target-cpu=native" cargo run --release -p uor-r4-cpu-serve -- --tier 256k --tokens 8192
RUSTFLAGS="-C target-cpu=native" cargo run --release -p uor-r4-cpu-serve -- --tier 1.5m --tokens 4096

# Compile zero-WebGPU WASM SIMD128 binary for phones & browsers
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown -p uor-r4-cpu-serve
```

## Gate 0 & Gate 1 on `wick` (RTX 4090, Pure Rust + CUDA)
```bash
# Gate 0 GPU kernel + Tensor Core parity verification (5 minutes)
cargo run --release -p uor-r4-cuda-train -- --gate0-gpu --tier 256k

# Gate 1 30-60 minute recall + routing + distillation proof before any scale-up
cargo run --release -p uor-r4-cuda-train \
  --gate1-recall \
  --tier 256k \
  --shards /path/to/tokenized_shards \
  --teacher-logits /path/to/teacher_topk \
  --steps 2000 \
  --out uor_hopf_256k_gate1.uor-lut
```
