# UOR-R4 Architecture Lock (Canonical Law 0)

> **Status:** Immutable canonical lock committed 2026-12-23 at Casey's explicit order.
> Every session, subagent, compaction pickup, and PR MUST obey this file before touching code.
> Detailed historical logs live in `docs/uor-r4-complete-roadmap.md`; this file is the short, hard contract.

---

## 1. Pure Multi-Tiered Spherical Harmonic Serving Format (`UORL-H` + `.uort` v2 + `UORPK01`)

ALL shipping R4 models use ONE unified, pure-integer, zero-float, zero-softmax, bit-exact (`GPU == CPU == Browser WASM SIMD128`) architecture:

- **Algebraic Tower & Data Structure:** `E8 ≅ 2I ⊕ φ·2I ⊂ ℝ⁸ → S⁷ → S⁴ → S³ → S² × S¹` (twisted `U(1)` bundle, chart singular fibre explicit). Vectors split into gain–shape 4-blocks `x_b = r_b · u_b` (`r_b = |x_b|`, `u_b ∈ 2I ⊂ S³`, 120 vertices of the 600-cell = `30` `S²` base × `4` `S¹` fibre). Never drop radial gain `r_b`.
- **Zero-Multiply `S³` Spherical Harmonic Scoring:** `s(q,k) = Σ_b r_{q,b} r_{k,b} · c[class(q̂_b⁻¹ k̂_b)]` using the **`14.4 KB` L1-resident `120×120` `2I` Cayley + 9-class table** (`c[0..8] = Σ_{ℓ=0}^{8} g_ℓ χ_ℓ`, McKay affine `E8`). Dynamic degree scales `ℓ = 1` (fast) ↔ `ℓ = 2..8` + Wigner-D (deep).
- **Trainable `isqrt`-Renormalized Lie Rotor & `Cl(0,6)` Weight Reuse:** `U(1) → SU(2) → Spin(4) → Spin(6) / Cl(0,6)` with `S¹` Kuramoto clock. `Cl(0,6)` 15 bivectors (`exp(θ B_ij) = cos θ·I + sin θ·B_ij`, `g⁻¹ = g³`) act as zero-multiply signed permutations enabling **64 orthogonal `E8` frames to reuse the same physical canonical tile weights**.
- **`O(1)` Bounded State:** `V11-F` (`mode 10`) Q18 delta-rule associative memory + cubic rational surprise gate `β(z)` (zero KV-cache growth).
- **Multi-Tiered `R4-on-R4` Execution:**
  - **Lower R4 (`Stage 3A`):** L2/L3-cache-resident fast trunk (`L=1`), exiting predictable tokens early.
  - **Upper R4 (`Stage 3B`):** Chunk-rate planner (`S = 8..16`, causal `c - 1` shift, `ℓ = 2..8`, `Cl(0,6)` multi-frame reuse).
- **Nested `S³`-in-`S³` Capacity & Sub-1-Bit Packing:** `2T(24) → 2I(120) → 2I×2I(14,400) → 2I³(1.73M)` product-key micro-experts (`2×120` routing scores) composed as Shared Base + `2I`-Rotated Deltas over canonical `UOR-ADDR` symmetry tiles (`.uort` v2, OPFS-streamed `< 4 GB` active RAM).
- **2-Stage Readout & MTP:** `256`-cell `E8/2I` CSR readout (`256` centroids + top-`k` cells) + `MTP-4` (`γ = 4..8` drafter/verifier).
- **Canonical Trainer Preset (`--uorlh-canonical`, Engram OFF):** ALL native R4 training and evaluation MUST start from `--uorlh-canonical` in `uor-r4-cuda-train`: full 9-class `S³ ≅ SU(2)` spherical harmonics (`--s3-primary --s3-bandlimit 8 --s3-grow-steps 400,900,1400 --s3-sobolev`) + multi-tiered `Stage 3B` `R4-on-R4` + `SO(2)` `2I→2I×2I` (`--moe-2i2i --moe-2i2i-delta-start 300 --moe-2i2i-delta-ramp 300 --moe-2i2i-lr-mult 1.4`) + `uor-addr-tile4` (`--tile4-l2-scale`) + `V11-F` (`mem_mode=10`) + `256`-cell CSR (`topk=2`) + `MTP-4`, **with Engram OFF**. Prime Router / Tier-A Engram is strictly a late-stage optional external memory attachment, NEVER a substitute for or distraction ahead of the core spherical harmonic stack.
- **Prime Router (`UORPK01`, Optional Late Attachment):** Tier-A Engram prime-modulus N-gram tables + Tier-C generative `2I` semantic IDs (`<addr> c₁ c₂ c₃ </addr>`, BLAKE3 `κ` + sorted-prime-factor `gcd`/containment store).

## 2. Hard Size & Per-Token DRAM Read Budget

| Metric | Hard Budget |
|---|---|
| Total package @ `30B–45B` addressable | **`< 1.00 GB`** |
| Total package @ `500B–1T` addressable | **`< 5.00 GB`** (`< 1.00 GB` hot boot) |
| Active browser RAM (OPFS streaming) | **`< 4.00 GB`** |
| **Non-cache DRAM read per token (avg)** | **`≤ 128 KB/token` (`131,072 B`)** |
| Lower-R4 hot trunk | L2/L3-cache-resident (`~0 KB` DRAM miss/tok) |
| `2I×2I` tile gather + Tier-A Engram + CSR + amortized `Stage 3B` | Must sum to **`≤ 131,072 B/tok`** (verified by exact header formula) |

## 3. All-Core CPU-Only Minimum Serving Spec

- **Execution Model:** **`COOP: same-origin` + `COEP: credentialless`** → `crossOriginIsolated === true` → **`SharedArrayBuffer` + `Atomics` spin-wait worker pool (`W = 8..16` CPU cores)** collaborating **inside a single user stream** (NOT independent multi-stream throughput reported as single-stream).
- **SIMD Kernels:** Pure-integer WASM SIMD128 (`i8x16.popcnt`, `i8x16.swizzle` / `relaxed_swizzle`, `i32x4.dot_i16x8_s`, `0` FP opcodes).
- **Minimum Bound (CPU-Only, Single Stream):** **`≥ 5,000 tok/s` floor / `10,000+ tok/s` target**.
- **Rule:** NEVER artificially restrict serving to 1 thread / 1 core. WebGPU/Metal is optional acceleration and NEVER substitutes for passing the CPU-only multi-core minimum bound.

## 4. One-Pass Tiling Instead of Gradient (End-to-End Training Pipeline)

1. **One-Pass Geometric Tiling (ZERO SGD for Capacity/Knowledge):**
   - Project pretrained frontier weights (`Qwen4-35B-A3B`, `Muse-Glimmer-1.5-30B`) in one deterministic pass (Hessian-weighted Block-LDLQ + FWHT + canonical `UOR-ADDR` tile clustering + Shared-Base/`2I`-Rotated-Delta + `Cl(0,6)` 64-frame sharing) into `.uort` v2 tile banks.
   - Populate Prime Router Tier-A Engram & Tier-C `UORPK01` knowledge/tool/self-knowledge stores in one deterministic pass.
2. **Structural Folding:** Fold into Lower-R4 (`Stage 3A`) + Upper-R4 (`Stage 3B`, `S=8`, `Cl(0,6)` frame reuse) + `256`-cell `E8/2I` CSR readout.
3. **Frozen-Bank Core Healing (Hours on `wick`, NOT Months):** Freeze the tiled `UOR-ADDR` bank (`0` AdamW states on 30B/500B). Run pure top-32 KL + hidden-state alignment (`Q15 + INT4` low-state optimizer) ONLY on the compact active core (`S³` class tables, rotors, `Cl(0,6)` selectors, `Stage 3A/3B` gates, `2I×2I` routers, CSR centroids, `MTP-4`, tile scales).
4. **Agentic RLVR:** Compiler/harness-verified multi-turn tool-use + coding trajectories (`python3`/`rustc`/`node` + VFS) via low-negative-pressure replay-anchored GRPO on the compact active core.

## 5. Explicit Bans (Immediate Stop If Violated)

1. **BANNED — Dense `> 1 MB/tok` Serving Extensions:** `UORQ40` (`e5_polish512_step256`, `1,141 MB/tok`) is **frozen as a reference/teacher artifact only**. Do NOT build new dense 40-layer serving paths.
2. **BANNED — Blank-Trunk Toy Pretraining:** Do NOT launch training/fine-tuning on blank or toy from-scratch checkpoints (`P4B`, `P6-B8A`). See `experiments/wick-logs/p7-l2a-failed-pivot/POSTMORTEM.md`.
3. **BANNED — Assumed / Hand-Waved Calculations:** Zero "initial calculations assumed..." ever. Every byte count, op count, and `tok/s` claim MUST come from an exact tensor-shape formula or a measured hardware receipt (with hardware, threads, load avg, and SHA-256).
4. **BANNED — Reporting Multi-Stream Throughput as Single-Stream Speed:** Always report single-stream intra-token `tok/s` separately from concurrent multi-stream throughput.
5. **BANNED — Metal/WebGPU-First Detours Before CPU Minimum Spec:** Always verify CPU-only multi-core WASM SIMD128 first.
6. **BANNED — Engram-First Detours & `L=1`-Throttled Spherical Harmonic Runs:** Do NOT center experiments around Tier-A Engram hash tables or throttle `S³` spherical harmonics to `L_max=1`. All native R4 training/evaluation MUST start from `--uorlh-canonical` (full `L=1→2→4→8 + Sobolev` + multi-tiered `R4-on-R4` + `SO(2)` `2I×2I`, Engram OFF), progressing directly to non-abelian Wigner-D `D^j_{m,m'}` and `Cl(0,6)` 64-frame multi-tier reuse.
