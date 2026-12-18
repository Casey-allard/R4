# UOR-R4 — Pure-Integer `S³` Spherical-Harmonic Lie-Group & `Z/256Z` Model + Browser Studio

> **Immutable North Star (NEVER Downgrade):**
> - **Capability:** Frontier / near-Neon reasoning & coding (`DeepSeek-V4.1-Flash` / Opus-tier reasoning + coding)
> - **Scale & Footprint:** **500B–1T effective addressable parameters** in a **`< 5 GB` total browser package** (**`< 1 GB`** instant hot-core boot)
> - **Browser-Native Speed:** **`10,000+ tok/s`** inside **`< 4 GB` active browser RAM** (zero softmax, zero dense float matmul, bit-exact integer train = serve: `GPU == CPU == Browser WASM SIMD128`)
> - **Training Target (Phase 2):** **`≤ 1-day`** training / manifold population on a single **24 GB RTX 4090 (`wick`)**

---

## The 6 Immutable Architectural Pillars (ALL Required; NONE Replaces Another)

1. **Pillar 1 — UOR-Native Bitwise `Z/256Z` Bit-Plane Arithmetic (MatMul & Softmax Replacement):**
   Replace dense floating-point MatMul and Softmax with parallel bitwise `AND`/`XOR` + `POPCNT` + exact power-of-2 bit-shifts over discrete bit-plane weights and `Z/256Z` activation planes across CPU (`AVX-512 VPOPCNTDQ` / `NEON`), Browser (`WASM SIMD128 i8x16.popcnt` / `relaxed_swizzle` LUT + WebGPU `countOneBits`), and RTX 4090 `SM 8.9` 1-bit Binary Tensor Cores (`mma.sync ... b1.b1.s32.xor.popc`/`and.popc`, `~1,320–2,640 TOPS`) paired with block-scaled `INT8` Tensor Cores (`~660 TOPS`) for backward `dy` gradient fidelity.
2. **Pillar 2 — Unified Algebraic Tower (`E8 ≅ 2I ⊕ φ·2I ⊂ ℝ⁸ → S⁷ → S⁴ → S³ → S² × S¹`) + Cayley Integer Metrics:**
   Cayley–Dickson doubling (`ℝ → ℂ → ℍ → 𝕆`) builds `S¹ ↪ S³ → S²` (twisted `U(1)` bundle, not global product) and `S³ ↪ S⁷ → S⁴`. `E8 = 2I ⊕ φ·2I` over `ℤ[φ]` **ties into and feeds** the spherical-harmonic Lie-group tower — it **never** replaces it. Uses the exact `120×120` `2I` Cayley word-metric hop LUT (`0..5` hops, diameter `5`) and rational Cayley transform `(1+u)(1-u)⁻¹` (zero trig/sqrt/float), respecting the `ℤ[φ]` decay no-go (pure group lanes stay exact; decaying states round fixed-point).
3. **Pillar 3 — Native `S³ ≅ SU(2)` Spherical Harmonics & Trainable Lie Rotor (`2I` 9-Class Character Filter + Wigner-D + `S¹` Kuramoto Clock):**
   Gain–shape 4-blocks `x_b = r_b · u_b` (never drop radial gain `r_b`). Relative rotations `q̂_b⁻¹ k̂_b ∈ 2I` index a learned **9-entry class table `c[0..8]` = band-limited `S³` spherical harmonic character filter `Σ_{ℓ=0}^{8} g_ℓ χ_ℓ`** (`14 KB` L1 Cayley LUT, zero shape multiplies; by McKay correspondence the 9 irreps ARE the affine `E8` Dynkin diagram). Harmonic degree (`ℓ = 1 → 2 → 8` & Wigner-D `D^j_{m,m'}`) scales dynamically up/down for speed, paired with a trainable, `isqrt`-renormalized Lie rotor (`U(1) → SU(2) → Spin(4) → Spin(6) / Cl(0,6)`) whose `S¹` fibre is the Kuramoto clock.
4. **Pillar 4 — `O(1)` Integer Associative Memory (`V11-F`) + `R4-on-R4` Self-Similar Multi-Scale Routing:**
   Zero KV-cache growth via bounded Q18 delta-rule memory + cubic rational surprise gate `β(z)`. Stacks R4 on top of R4 via Spatial `φ`-scale early exit (`Stage 3A`) and Temporal chunk-rate Upper R4 (`Stage 3B`, causal `c - 1` shift).
5. **Pillar 5 — Nested `S³`-in-`S³` Ultra-Sparse MoE (`2T → 2I → 2I×2I → 2I³`) + Sub-1-Bit `UOR-ADDR` Packing + Prime Router Knowledge Store:**
   Product-key `2I×2I` (`14,400`) / `2I³` (`1.73M`) micro-experts decouple `500B–1T` capacity from `~5M–150M` active ops/token. Experts train natively over Shared Base + `2I`-Rotated Deltas + `65,536`-tile Canonical `8×8` `UOR-ADDR` Codebook (`Cl(0,6)`/`2I` symmetries → `0.41 bpw` raw, `~0.08–0.12` effective bpw → `< 5 GB` total, `< 1 GB` hot boot, `< 4 GB` active browser RAM via OPFS streaming). World and self-knowledge externalize into Prime Router Tiers A/B/C (Tier-A Engram prime-modulus N-gram tables + Tier-C generative residual-`2I` `<addr> c₁ c₂ c₃ </addr>` BLAKE3 `κ` / sorted-prime-factor exact store).
6. **Pillar 6 — High-Density Intelligence & 1-Day 4090 Training (Phase 2):**
   `32k–50k` vocab with two-stage E8/2I CSR readout + strong-to-weak teacher logit distillation (`10×–30×` token efficiency) + compiler-verified RLVR; followed by Phase-2 1-day 4090 levers (surprise-gated sparse backprop, function-preserving Lie/harmonic growth, discrete Cayley-hop / low-state optimizer, chunkwise-parallel scan, one-pass `UOR-ADDR` NVMe population).

---

## Anti-Proxy / No-Silent-Kill Law

> **No agent, workflow, or contributor may declare any North Star pillar (`Pillar 1..6`) "closed", "falsified", or "ruled out".** Only **Casey** can retire a pillar or lower a target. Every experiment MUST declare `NATIVE` vs `PROXY (CANNOT FALSIFY PILLAR)`. Archived branches `stage2a-rotor` (`1f49806`), `stage2b-hopf2i` (`ca65fb9`), and `stage2c-lie-holonomy` (`f43c66c`) tested **proxy/shortcut variants only** — never true `S³` 9-class spherical harmonic filters, Hamilton-block `ℤ[φ]` LUT-GEMV, or `2I×2I` product-key MoE. All 6 pillars remain **ACTIVE & REQUIRED**.

---

## Canonical Index

- [`AGENTS.md`](./AGENTS.md) — Always-on repo constitution loaded automatically into every agent, window, and subagent
- [`docs/uor-r4-complete-roadmap.md`](./docs/uor-r4-complete-roadmap.md) — Complete staged roadmap, status table, and milestone estimates
- [`docs/uor-r4-architecture-diagram.md`](./docs/uor-r4-architecture-diagram.md) — End-to-end process and token-flow architecture diagrams
- [`.agents/plugins/r4-core/`](./.agents/plugins/r4-core/plugin.json) — Workspace plugin bundling the 4 specialist R4 agents, architecture & `wick` self-healing skills, and mechanical `guard.py` hook
