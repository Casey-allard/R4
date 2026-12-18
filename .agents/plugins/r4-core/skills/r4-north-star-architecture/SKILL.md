---
name: r4-north-star-architecture
description: >-
  Complete source-verified 15-mechanism blueprint for the UOR-R4 frontier model
  (500B-1T effective params, <5 GB file, 10,000+ tok/s browser-native, near-Neon
  capability, <=1-day 4090 training). Read before designing, auditing, or modifying
  any native model, CUDA kernel, or serving mechanism.
---

# UOR-R4 North-Star Architecture & Verified Mechanism Blueprint

**North Star (Immutable):** Frontier / near-Neon reasoning & coding (`DeepSeek-V4.1-Flash` / Opus-tier), **500B–1T effective addressable parameters** in **`< 5 GB`** (`< 1 GB` instant hot boot), **`10,000+ tok/s`** browser-native serving (`< 4 GB` active browser RAM, zero softmax, zero dense float matmul, bit-exact `GPU == CPU == Browser WASM SIMD128`), and **≤ 1-day** RTX 4090 training/population (Phase 2).

---

## 1. The 15 Source-Verified Mechanisms (Ordered Core-to-Scale)

### 1. UOR-Native Bitwise `Z/256Z` Bit-Plane `AND/XOR + POPCNT` & Exact Power-of-2 Bit-Shift MatMul/Softmax Replacement
- **What it replaces:** Every dense floating-point MatMul and Softmax in serving, and forward GEMMs in training.
- **Exact mechanism:** Decompose ternary / discrete integer weights (`P, N` bit-planes or packed `2I`/`E8` index symbols) and quantized activations into signed `Z/256Z` bit-planes (`sign + magnitude bit-planes`). Inner products execute as parallel bitwise `AND`/`XOR` + `POPCNT` followed by exact power-of-2 bit-shifts (`<< k`, zero float multiply) and integer accumulation:
  - **RTX 4090 (`SM 8.9`) Training Forward:** Execute `Z/256Z` bit-plane products natively on 1-bit Binary Tensor Cores (`mma.sync ... b1.b1.s32.xor.popc` / `and.popc`, `~1,320–2,640 TOPS`, vs `~41 TOPS` scalar CUDA `popcnt`) or bit-exact `INT8 wmma` (`~660 TOPS`).
  - **RTX 4090 Backward Gradient Fidelity:** Keep backward `dy` in **block-scaled INT8** on `INT8` Tensor Cores (`W^T @ dy`, `dy^T @ x`) so 1-bit forward speed NEVER injects 1-bit gradient variance that collapses later stages.
  - **CPU & Browser Serving:** Native `AVX-512 VPOPCNTDQ` / `NEON vcnt`; Browser `WASM SIMD128` (`i8x16.popcnt` + `i8x16.relaxed_swizzle` T-MAC-style LUTs) + WebGPU `countOneBits` (`vec4<u32>` coalesced loads, subgroup reductions).

### 2. Blockwise Gain–Shape 4-Block Representation (`x_b = r_b · u_b ∈ ℝ₊ × S³`)
- Partition vectors `x ∈ ℝ^d` into `B = d/4` quaternion blocks `x_b = r_b · u_b` (`r_b = |x_b|`, `u_b ∈ S³ ≅ SU(2)`).
- **Mandatory invariant:** NEVER drop radial gain `r_b` (dropping gain costs 2–4 dB and destroys gating amplitude).

### 3. Unified Algebraic Sphere-Packing Tower (`E8 ≅ 2I ⊕ φ·2I ⊂ ℝ⁸ → S⁷ → S⁴ → S³ → S² × S¹`)
- Cayley–Dickson doubling (`ℝ → ℂ → ℍ → 𝕆`) builds `S¹ ↪ S³ → S²` (twisted `U(1)` bundle with Hopf invariant 1, not a global product; chart singular fibre handled explicitly) and `S³ ↪ S⁷ → S⁴`.
- `240` `E8` roots on `S⁷` split identically into `2I ⊕ φ·2I` over `ℤ[φ]` (`φ² = φ + 1`), and `π(2I)` maps `120` icosians onto `30` `S²` vertices × `4` `S¹` fibre phases (`90°` apart).
- **`E8` ties INTO spherical harmonics; it NEVER replaces them.** Use the `2I` group orbit (`MSE 0.107` at 2 b/dim vs `0.132` Hopf-coordinate grid) + multiplier-free `ℤ[φ]` lookup-GEMV (`a + bφ`).
- **`ℤ[φ]` Decay No-Go:** Any decay `0 < |λ| < 1` in `ℤ[φ]` grows coefficients `~0.694 bits/step` under Galois conjugation (`φ⁻¹ ↦ -φ`). Pure group lanes stay exact; decaying states round fixed-point every step.

### 4. True `S³ ≅ SU(2)` Spherical Harmonics: `2I` 9-Class Character Filter & Wigner-D (`D^j_{m,m'}`)
- For gain–shape 4-blocks snapped to `2I`:
  $$s(q, k) = \sum_b r_{q,b}\, r_{k,b}\, c\big[\mathrm{class}(\hat{q}_b^{-1} \hat{k}_b)\big]$$
- `2I` has **9 conjugacy classes** (`Re g ∈ {±1, ±φ/2, ±½, ±1/(2φ), 0}`). The restrictions of `SU(2)` characters `χ₀…χ₈` (`χ_ℓ(θ) = sin((ℓ+1)θ)/sin θ`) form a **full-rank 9×9 matrix** (by McKay correspondence, `2I`'s 9 irreps `[1,2,3,4,5,6,4,2,3]` ARE the affine `E8` Dynkin diagram).
- **Learning the 9-entry class table `c[0..8]` IS learning a band-limited `S³` spherical harmonic filter `f = Σ_{ℓ=0}^{8} g_ℓ χ_ℓ`** with **zero shape multiplies** (`14 KB` L1-resident `120×120` Cayley + class LUT).
- **Dynamic Harmonic Scaling:** Scale degree up/down (`ℓ = 1` fast path vs `ℓ = 2..8` & Wigner-D `D^j_{m,m'}` deep path) for speed vs resolution.

### 5. Cayley Graph Word Metric & Rational Cayley Transform
- `120×120` `2I` Cayley LUT (`12` generators, diameter `5`, hops `0..5` tracking `S³` geodesic angle monotonically with zero `acos`/`sqrt`/`float`), implemented in `hopf2i.rs` & `uorAddrCodebook.ts`.
- Rational Cayley transform `(1+u)(1-u)⁻¹` maps Lie tangent vectors onto `S³` via pure integer ratios (zero `sin`/`cos`/`exp`).

### 6. Trainable `isqrt`-Renormalized Lie Rotor (`U(1) → SU(2) → Spin(4) → Spin(6) / Cl(0,6)`) + `S¹` Kuramoto Clock
- `R_t = isqrt_norm(R_{t-1} · exp(ω_t + Ω_h J₀))` fixes off-sphere `|q| → 1.40` drift and enters backward gradient with exact step renormalization.
- `S¹` fibre acts as per-head **Kuramoto clock** (phase-locking across heads + 2 free quadrant bits + `S³`-RoPE rotation of keys/queries).
- **`Cl(0,6)` 3-Role Integration:** (1) **Content-gated `Spin(6)` 8-D rotor** over paired `S³`/`E8` blocks (`15` bivectors `B_ij`, `exp(θ_t B_ij) = cos θ_t·I + sin θ_t·B_ij` as zero-multiply signed permutations, `g⁻¹ = g³`, gated rather than blindly scrambling prose); (2) **64-element symmetry group in `UOR-ADDR` tiles** (upgrading `tilebank.rs` 16 → 64 symmetries = `4×` larger orbits); (3) **Zero-extra-byte Upper-R4 / loop multi-frame conditioning** across 64 orthogonal `E8` frames (`15` cross-polytope orbits) at Stage 3B chunk boundaries.

### 7. `O(1)` Integer Gated Delta-Rule Associative Memory (`V11-F`, `mode 10`) + Cubic Rational Write Gate
- Bounded Q18 state with `‖k‖=1` projection erase, cubic rational surprise gate `β(z) = ½(128/(128+|z|))³`, Q10 multi-scale decays (`[512..1023]`).
- Upgrade target: widen to quaternion-block `d_k × d_v` (`64×64`) capacity + chunkwise-parallel CUDA scan saturating all `128` SMs on `wick`.

### 8. `R4-on-R4` Self-Similar Multi-Scale Routing (Spatial 3A + Temporal 3B)
- **Spatial 3A:** Exit `70–85%` easy tokens on the fast `L=1`/`H4` trunk; fire deep `φ·H4` specialists only when the cubic surprise gate trips (must use unpadded sparse dispatch).
- **Temporal 3B:** Lean token-rate **Lower R4** + chunk-rate **Upper R4** running once every `S = 8–16` tokens (`c - 1` causal chunk shift, Q10 `w_up_inj`), giving `8×–16×` planning horizon at `1/S` amortized cost (`S3B-Chunk8` built & winning on `stage3-r4-on-r4`).

### 9. Nested `S³`-in-`S³` Ultra-Sparse Product-Key MoE (`2T → 2I → 2I×2I → 2I³`)
- Level-1 `ι₁ ∈ 2I` (`120` coarse cells) × Level-2 `ι₂ ∈ 2I` (`14,400` micro-experts) × Level-3 (`1.73M`) routed in `2×120` scores + `k²` merge, with smooth all-expert class-function affinity + per-step aux-loss-free bias.
- Decouples `500B–1T` total parameters from `~5M–150M` active ops/token.

### 10. Sub-1-Bit `UOR-ADDR` Canonical Tile Codebook + Shared Base + `2I`-Rotated Deltas (`Stage 3C`)
- Train experts natively to compose from a shared `65,536`-entry canonical `8×8` integer tile codebook (`uor://sha256/...` / BLAKE3 `κ`) transformed by the **full 64-element `Cl(0,6)` signed-permutation symmetry group** (`6 bits`, `4×` larger orbits than `tilebank.rs`'s current `16` dihedral symmetries) + `2I` rotations + log scale (`0.41 bpw` raw, `~0.08–0.12` effective bpw over shared base + rotated deltas) → **`< 5 GB` total for 500B–1T** without violating Shannon's limit.

### 11. Prime Router Knowledge Store (Tiers A, B, C)
- **Tier A (Engram prime-modulus N-gram tables):** Deterministic `O(1)` lookup gated into carrier (`~4k` ops/tok, host/OPFS prefetchable).
- **Tier B (Product-key memory):** `2I×2I` learned soft gather.
- **Tier C (Generative `2I` Semantic-ID Store):** Model emits `<addr> c₁ c₂ c₃ </addr>` (`120³ = 1.73M` or `120⁴ = 207M` residual `2I` codes trained via dense CE) → BLAKE3 `κ` + sorted-prime-factor exact `gcd`/containment store (externalizes world/self-knowledge + allows 0-retrain post-training fact inserts).

### 12. Vocab Lift (`4,096 → 32k–50k`) + Two-Stage E8/2I CSR Readout
- `256` centroids + top-2 cells × `vocab/256` rows doubles effective bytes/token (`1.86 → 3.5–4.0 B/tok`) and enables same-tokenizer teacher logit distillation.

### 13. Browser Streaming, `COOP/COEP` Multi-Threading, `MTP`, & `κ` State Snapshots
- `< 1 GB` hot core opens in seconds; lazy `2–10 MB` `κ`-verified OPFS SSD chunks via `FileSystemSyncAccessHandle` stay strictly `< 4 GB` active browser RAM.
- `COOP/COEP` `SharedArrayBuffer` WASM threads + Multi-Token Prediction / Drafter-Verifier (`γ = 4–8`) + `κ`-keyed fixed-size state snapshots (`< 20 ms` warm TTFT) push effective serving toward `10,000+ tok/s`.

### 14. Teacher Logit Distillation + Verifiable Coding RL (RLVR)
- Top-K KL distillation cuts tokens `10×–30×` (`distill_and_rlvr.py` / `UORD` v1), paired with compiler/test-verified RLVR + self-knowledge corpus.

### 15. R4 1-Day 4090 Training Architecture (Phase 2, After Native Geometry Locks Under AdamW)
- (1) `50M–150M` active core decoupled from `1T` NVMe `UOR-ADDR` shards, (2) one-pass `UOR-ADDR` fact/tile population (zero SGD for raw facts), (3) zero-AdamW discrete Cayley-hop / low-state optimizer + chunkwise/block-local updates (`≥ 4×` VRAM cut), (4) function-preserving Lie & harmonic growth (`L=1→2→4`, `2T→2I→2I×2I`, `U(1)→SU(2)→Spin(4)→Spin(6)`), (5) cubic surprise-gated sparse backprop (skip `70–80%` boilerplate backward work).

---

## 2. Proxy vs. Native Status Table (Preventing False Falsification)

| Variant / Branch | What It Actually Tested | Result | What It Did NOT Falsify |
|---|---|---|---|
| `stage2b-hopf2i` (`ca65fb9`) | Unstructured 4-D `2I` snap on existing dense MLP vs `E8` | `L=1` (`3.00 bpw`) trailed `E8` (`+0.0046`); `L=2` (`4.75 bpw`) beat `E8` (`-0.0189`) | **PROXY:** Never tested Hamilton-block `ℤ[φ]` LUT-GEMV or `S³` harmonic coupling |
| `stage2c-lie-holonomy` (`f43c66c`) | Flat `M=4→9→16` QK-channel masking, per-token `Cl+(0,6)` key rotation, flat `24→120` split | Failed 2k-step bars | **PROXY:** Never tested `χ₀..χ₈` / Wigner-D `S³` harmonics or `2I×2I` product-key MoE |
| `stage3-r4-on-r4` (`4f88c14`) | Temporal `R4-on-R4` `(4,4,4)@S=8` (`V11-F + E8` scaffold) | `S3B-Chunk8` beat `F9` (`-0.0302` NLL, `0` fuses, `WO-04 13/13`) | Validated Stage 3B temporal hierarchy; **still needs Mechanisms 1–6 & 9–15** |
