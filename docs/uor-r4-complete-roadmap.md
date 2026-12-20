# UOR-R4 Complete Architecture & Scaling Roadmap

> **Status Separation Rule (Operating Rules 1–4 & Anti-Proxy Law):** Every mechanism below is strictly categorized into **Verified & Merged**, **Active on `wick`**, **Archived Proxy-Only Attempt (Pillar Active)**, or **Planned (Requires Receipt Before Locking)**. No agent may declare any North Star pillar closed or ruled out based on a proxy variant, and no planned target is claimed as measured until a receipt-backed ablation passes.

This roadmap aligns our native work on `wick`, [docs/v11-next-steps-spec.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/docs/v11-next-steps-spec.md), and the master engineering plan in [docs/claude-handoff/r4-plan/plan.html](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/docs/claude-handoff/r4-plan/plan.html) into one continuous path toward **frontier / near-Neon capability, `500B–1T` effective addressable parameters in `< 5 GB` (`< 1 GB` instant hot-core boot), `10,000+ tok/s` browser-native serving (`< 4 GB` active browser RAM), and `≤ 1-day` RTX 4090 training (Phase 2)**.

---

## Track Continuity: Zero Wasted Work

Everything built and locked on `main` today is the exact foundation required by Stages 2–4:
1. **Zero-softmax integer core & `O(1)` memory (`V11-F`, `mode 10`)** eliminates the multi-GB Transformer KV cache that breaks long-context browser tabs.
2. **Rational cubic write gate** ($\beta_{\text{L3}}(z) = \tfrac{1}{2}(\tfrac{128}{128+|z|})^3$) gives us a proven, integer-exact conditional gating primitive that transfers directly to Stage 3 spatial/temporal `R4-on-R4` routing.
3. **Self-describing UORL v10 E8 + bit-exact browser contract (`WO-04`)** guarantees `GPU == CPU == Browser WASM SIMD128` parity on every checkpoint before scaling up.

---

## Stage 1 — Associative Integer Memory & Bit-Exact Container [**VERIFIED & MERGED**]

- **PRs #16–#23 on `main`:**
  - **V11-F (`mem_mode = 10`):** Cubic rational write gate + per-head learned gate bias + Q10 multi-scale head decay + `d_k = 16` tied `Q=K` + `O(1)` Q18 associative memory (`2.7931` V11-E prose val `−0.1036` below `2.8967` baseline; V11-F recall `+95.3 / +94.5 / +93.0 / +78.9 / +44.5` at `L=16..512`, `0` fuse hits).
  - **UORL v10 (`2.75 bpw` E8 expert packing):** Bit-exact `mem_mode` self-describing header flags (`bits 7..15`, PR #23).
  - **Browser Contract (`WO-04`):** `12/12` checks pass (`0` skipped) proving exact Rust-CPU == Browser WASM SIMD128 parity on `e-f10k.stamped.uor-lut`.
  - **WebStudio Serving & OPFS Prep (`2aaa61636`):** Ported `mem_mode 6..10` (bit-exact `V11-F M10`) into Full WASM SIMD128, moved `.uor-lut` inference/benchmarks off-thread into `uorNativeWorker.ts`, auto-hydrated embedded v10 tokenizers, and added `4 MiB` deduplicated `UOR-ADDR` OPFS SSD chunk storage + LRU hot-RAM pager.
- **Stage 2A Uncoupled Key Rotor Variant (`PR #24`) — [**ARCHIVED PROXY VARIANT — PILLAR 3 ACTIVE**]:**
  - Single uncoupled key-rotor variant (without `S¹` Kuramoto clock or `S³` 9-class filter) missed its `2k/L=512` bar; archived unmerged on `stage2a-rotor` (`1f49806`). The full Pillar 3 trainable `isqrt`-renormalized Lie rotor + `S¹` Kuramoto clock remains **ACTIVE & REQUIRED**.

---

## Stage 1.5 — Joint Prose + Recall Baseline (`PR #25`) [**ACTIVE ON `wick`**]

- **Mixed-Curriculum Check (`mixgen`, `90%` prose + `10%` leak-free interleaved recall):**
  - Proves a single `V11-F` (`mode 10`) checkpoint maintains matched `6×2048` pure-prose fluency (`Bar 1`: `M ≤ P + 0.015`) alongside multi-lag associative recall (`Bar 2a/2b/2c`) and full `WO-04` browser parity (`Bar 3`).
- **Gate:** Passes unlock **Stage 2B** immediately on the locked V11-F base. (Post-B2 execution rule: run the ~30-min Stage 1.5 Two-Stage check cleanly, skip B3 micro-tuning on legacy `E8`, and go straight into Stage 2B.)

### Lean R&D Gate Policy [**OPERATING RULE**]
- **R&D Iteration Gate (~3 min, zero quality compromise):** Run Rust/core unit tests + `--grad-compare` (0 mismatches) + active `WO-04` browser contract test on every feature-branch change.
- **Full Milestone Merge Gate:** Reserve the 13 legacy pre-V11 smoke tests (`S1..V11-D`) and full multi-hour endurance checks exclusively for final milestone merges to `main`, eliminating ~1.5-hour gate bloat per R&D loop while keeping strict parity on active architectures.

---

### Foundational Arithmetic: UOR-Native Bitwise `Z/256Z` Bit-Plane Execution (`AND`/`XOR` + `POPCNT` + Bit-Shift MatMul Replacement) [**CUDA KERNELS VERIFIED & MERGED**]
- **Zero Dense Float MatMul & Zero Softmax:** Weights (`P, N` ternary bit-planes or packed `2I`/`E8` index symbols) and signed activations decompose into `Z/256Z` bit-planes (`sign + magnitude planes`). Dense floating-point MatMul and Softmax are replaced by parallel bitwise `AND`/`XOR` + `POPCNT` + exact power-of-2 bit-shifts (`<< k`) across every execution target:
  - **RTX 4090 (`SM 8.9`) Training Forward & Trunk Acceleration (`uor_r4_p13_native.cu` / `p13_native.rs` — Audited `PASS WITH NITS`):** Executes `Z/256Z` bit-plane products natively on Ada Lovelace 1-bit Binary Tensor Cores (`mma.sync ... b1.b1.s32.xor.popc`/`and.popc`, measured **`1,151.29 b1-TOPS` / `14.94×` vs scalar `popcnt`**, `0` mismatches) paired with block-scaled `INT8` Tensor Cores for backward `dy` fidelity (`[G1-INT8-BWD]` `rel_l2 = 3.010e-5 / 4.502e-5`, `cos = 1.0000000`). `--tc-trunk` accelerates scalar trunk projections and shared-expert paths (`6/6` `tc_*_i8` kernels audited `rel_l2 <= 1.129e-4`, `cos >= 0.999999994`), lifting `6×2048` prose throughput from `43,727` (`281.01 ms/step`) to **`50,501 avg / 56,348 step-40 tok/s` (`243.32 ms/step`)**, and **`65,349 avg / 72,469 step-40 tok/s` (`188.04 ms/step`)** paired with `--stage3b-chunk 8`.
  - **Fidelity-Preserving Backward Gradients:** Keep backward `dy` in **block-scaled INT8** on `INT8` Tensor Cores (`W^T @ dy`, `dy^T @ x`) so 1-bit forward speed never introduces 1-bit gradient variance that degrades convergence in later stages.
  - **CPU & Browser Serving:** Execute native `AVX-512 VPOPCNTDQ` / `NEON vcnt`, browser `WASM SIMD128` (`i8x16.popcnt` / `i8x16.relaxed_swizzle` LUTs), and WebGPU `countOneBits` (`vec4<u32>` coalesced loads + subgroup reductions).
- **Chunkwise-Parallel Memory Scan:** Replace the 48-block serial `T=2048` recurrence (which leaves ~62% of the 4090's 128 SMs idle) with a chunkwise-parallel scan paired with Stage 2B.

---

## Stage 2 — Native `S³` Spherical Harmonics, Hopf Geometry & Lie Growth [**STAGE 2B `Ham2` (`2.0625 bpw`, `80.37 MB`) + `S³` + `WO-04 18/18` VERIFIED — STAGE 3C NEXT**]

> **Proxy vs. Native Status Separation (Anti-Proxy Law):**
> - **Archived Shortcut Branches (Did NOT Test Real Harmonics):** `stage2b-hopf2i` (`ca65fb9`) only tested unstructured 4-D nearest-2I snapping bolted onto a dense MLP (`L=1` `3.00 bpw` `+0.0046` vs `E8`; `L=2` `4.75 bpw` `-0.0189` vs `E8`). `stage2c-lie-holonomy` (`f43c66c`) only tested flat QK-channel masking (`M=4→9→16`), per-token unaligned `Cl+(0,6)` key rotation, and flat `24→120` expert splitting.
> - **Core Pillars Still OPEN & REQUIRED:** Neither branch tested true **Hamilton-block `ℤ[φ]` lookup-GEMV**, the **true `S³` `2I` 9-class spherical harmonic character filter (`Σ g_ℓ χ_ℓ` / `14 KB` L1 Cayley LUT, zero shape multiplies) & Wigner-D (`D^j_{m,m'}`)**, **gain–shape 4-block `x_b = r_b · u_b` representations**, **`isqrt`-renormalized trainable Lie rotors with `S¹` Kuramoto clocks**, or **nested `S³`-in-`S³` (`2I×2I`) product-key ultra-sparse MoE**. `E8 (= 2I ⊕ φ·2I)` ties **into** the spherical-harmonic Lie-group tower; it NEVER replaces it.

### Stage 2B — Native `S³` `2I` 9-Class Harmonics, Gain–Shape & Hopf `S³ → S² × S¹` Weights (`≤ 2.5 bpw`)
- **Pure-Rust Integer Reference BUILT & VERIFIED on `main` (`uor-r4-core/src/s3_harmonics.rs`, `96/96` tests):** Implements the exact `2I` 9-conjugacy-class table (`[1, 12, 20, 12, 30, 12, 20, 12, 1]`), `14.4 KB` L1-resident `120×120` `rel_class_lut`, full-rank `9×9` `SU(2)` character matrix `χ₀..χ₈` (`ℤ[φ]` exact + McKay correspondence irreps), dynamic harmonic bandlimiting (`L_max ∈ {1, 2, 4, 8}`), gain–shape 4-blocks `x_b = r_b · u_b` (`s(q,k) = Σ_b r_{q,b} r_{k,b} c[class(q̂_b⁻¹ k̂_b)]` with zero shape multiplies + FD gradcheck), `Z/256Z` bitwise `AND/XOR + POPCNT` + `<< k` shifts (`0` error vs `i64`), and `isqrt`-renormalized `SU(2)` Lie rotor + `S¹` Kuramoto clock (`16,384` steps zero drift, FD gradcheck).
- **SM 8.9 CUDA Kernels BUILT & INDEPENDENTLY AUDITED (`PASS WITH NITS`, `0` Rust warnings, `0` `ptxas` register/stack spills across all 23 kernels + helper):**
  - Native `S³` 9-class spherical harmonic attention forward + Chebyshev $U'_\ell(x)$ continuous tangent pullback (`--s3-harmonics-native --s3-bandlimit {1,2,4,8}`), `isqrt`-renormalized chunked `SU(2)` Lie rotor with active `coupling_k_q15` $S^1$ Kuramoto inter-head coupling (`[G2-ATTN-FD]` `rel <= 2.927e-7` / `cos = 1.0000000`, `[G3-KURAMOTO-CHUNK]` `0` Q30 fwd mismatches, `16,384`-step `0` norm drift, both planted defects caught).
  - **2,000-Step Pillar 1 + Pillar 3 Bake-Off Audited (`PASS WITH NITS`, `26c2e56`, [REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p13-bakeoff/REPORT.md)):**
    - `26c2e56` fixed Run 1's `256×` Q8-unit `vf` bug (`dhmem`: `120.9M → 0` across all 4 `S³` arms, `0` NaNs, `d_qk=0..2`), with **`P1-TC-Base` (`--tc-trunk`)** hitting **`3.3009`** (`est_BPB=2.564`, **`56,181 train tok/s`**, `5.03×` pre-B1, `parity=0x941a9a7eb8519007`, `WO-04=13/13` `0` skipped).
    - `P3-S3-L8` (`3.3448`, `48,253 tok/s`), `P3-S3-L1` (`3.3417`, `48,301 tok/s`), `P3-Null-Perm` (`3.3062`, `48,762 tok/s`, **`df_dx=0.0f`**), and `P3-S3B8-L8` (`3.3906`, **`62,426 tok/s`**, `196.84 ms/step`, `dhmem=0`).
    - **Diagnostic insight (does NOT falsify Pillar 3):** Both `L=8` and `L=1` start tied with `P1-TC-Base` at step 250 (`5.0166/5.0167` vs `5.0168`) and diverge after step 500 with nearly identical `+0.036..+0.039` deltas vs `P3-Null-Perm` (and `+0.0378` on `P3-S3B8-L8` vs historical `S3B-Chunk8` `3.3528`), isolating a shared-trunk **`df_dx` gradient conflict** where `s3_native_attn_bwd_kernel` pushes continuous angular `df_dx` into `V11-F`'s shared `d_k_proj` and `d_carrier_out` buffers (while `null_mode=1` zeroed `df_dx`).
  - **3-Arm `S³` Gradient-Routing Ablation Audited (`PASS`, `2bd1480`, [REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p13-gradroute/REPORT.md)):**
    - Routing `df_dx` off `V11-F`'s shared `d_k_proj`/`d_carrier` recovered **`-0.0405` NLL** (`92%` of the gap, `dhmem=0`, `0` NaNs): `A1-L8-RotorOnly` (`3.3043` val / **`3.0003` train**, `-0.0110` vs Base train), `A2-L8-Damped01` (`3.3044` val), and unconfounded `A3-Null-RotorOnly` (`3.3017` val, `permuted-class-live` with live `df_dx`), restoring `b0/b11 mix` RMS from `24.3/34.6` to `28.1/37.3` (matching `P1-TC-Base` `28.3/37.3`).
  - **Primary `S³` Operator (`--s3-primary`, `W=64`, Dedicated `W_q[8..71]`) 4-Arm Bake-Off Audited (`PASS`, `aec74f1`, [REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p13-primary/REPORT.md)):**
    - Strictly causal `dt=1..64` zero-softmax cubic rational `ReLU(s)³ / (Σ + 0.25)` `S³` 9-class spherical harmonic attention (`S3_PRI_Q_SCALE = 4.0f`, zero `saved_attn_meta`, `0` `ptxas` spills, `[G2-PRIMARY-FD]` `2.55e-7..9.80e-7`, `d_q_proj[0..7]=0.0`, `0` NaNs, `0` `dhmem`/`d_v`/`d_carrier` across all 4 arms):
      - **`P3P-L1-W64`** (`L_max=1`, `47,323 tok/s`, `0/0/0` fuses): **`3.3029` val / `3.0043` train** (`-0.0070` train vs Base); beats `P1-TC-Base` (`3.3009`) on **`6/8`** checkpoints (`250..1500`), beats `P3P-Null-W64` (`3.3055`) on **`7/8`** checkpoints, and beats `P3P-L8-W64` (`3.3057`) on **`8/8`** checkpoints (`L=8` from step 0 had `3.9×` higher `grad_rotor`, directly validating Stage 2C `L=1 → 2 → 4 → 8` harmonic growth).
      - **`P3P-S3B8-L8-W64`** (`S3B-Chunk8` + `L=8`, **`61,535 tok/s`**, `399.4s`, `0/0/0/0` fuses): **`3.3507` val** (beating historical `S3B-Chunk8` `3.3528` by **`-0.0021`**).
  - **Primary `S³` Operator (`--s3-primary`, `W=64`, Dedicated `W_q[8..71]`) Pure-Integer Export, `WO-04 16/16` & Recall Bake-Off (`10ad4bd`, [REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p13-recall/REPORT.md)):**
    - **`V10_FLAG_S3_PRIMARY = 1 << 5`** trailer (`[core][Stage3B][S3Primary]`, `16 B + H·118 B/blk`), deterministic `2I` tables (`quats_q15` FNV-1a64 `0xf56dad2e2e14d04d`, `rel_class_lut` `0x6fa41acc1cf2c8a5`), **`0` FP lines in PTX** across all 6 CUDA serving kernels (`0` `ptxas` spills, `0` Rust warnings), `uor-r4-core` `100/100` pass, `--verify-p13-native` `T=150 gpu_vs_cpu_mismatches=0`, flags-OFF `r1-zero` `0xbee16f5a6dd04a4d` (`val=2.3175`).
    - **Live `WO-04` contract:** **`16/16` pass, `0` skipped** (both planted defects caught: parity byte 48, greedy id +1) on both `s3p_flat_40.uor-lut` (`0xc4bc53ee649be272`) and `s3p_s3b8_40.uor-lut` (`0xc6e5429929666d1a`).
    - **2-Arm 2,000-Step `recall-interleaved-16-512` Bake-Off (`R1-TC-Base` vs `R2-P3P-L1-W64`, `0` NaN, `0/0/0/0` fuses, `0` probe self-check errors, `WO-04 16/16` on both, SHA-256 unchanged):**
      - `R1-TC-Base` (`58,065 tok/s`): `Train=5.0422`, `Val=5.2201`, `L=16/64/128/256/512` hit% `64.8 / 52.3 / 38.3 / 16.4 / 3.9` (`alt=0.0` all), `b0..b11` Head-7 `beta_q8` fact-filler gap sum **`+19`**.
      - **`R2-P3P-L1-W64`** (`48,684 tok/s`): **`Train=5.0381` (`-0.0041`)**, `Val=5.2250`, `L=16/64/128/256/512` hit% `64.1 / 51.6 /` **`39.8 (+1.5) / 18.8 (+2.4) / 4.7 (+0.8)`** (`P(shown<alt)=0.75 vs 0.68` at `L=512`; `alt=2.3%` so `M-alt=+2.4` vs `+3.9`), `b0..b11` Head-7 `beta_q8` fact-filler gap sum **`+39` (`2.05×` vs `+19`, `9W/3T/0L`)**.
  - **Stage 2B Phase B — `V10_WEIGHT_CODE_HOPF2I_HAM2 = 3` (`2.0625 bpw`) Export, `WO-04 18/18` & `R3-H2-S3P` Recall (`7feed83`, [REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/stage2b-export/REPORT.md)):**
    - Full `UORL v10` 3-plane `48/16/2 B/grp` container (`"hopf2i-ham2-l21-g256"`, `expert_bpw: 2.0625`, **`80.17 / 80.37 MB`** vs `104.50 / 104.70 MB` `E8 v10`, **`-23.2%`** total size), **`0` FP ops in PTX** across all 9 CUDA serving kernels, **`0` `ptxas` spills** across all 49 entry functions, `uor-r4-core` `106/106`, `0`-step `--resume` exact, **`WO-04 18/18`** (`0` skipped, both planted defects caught) on `h2_flat_40` (`0x88fd687adb8ed95f`) and `h2_s3p_40` (`0xb9c2e9b4d0bb4716`), `r1-zero` unchanged (`0xbee16f5a6dd04a4d`, `val=2.3175`).
    - **`R3-H2-S3P` 2,000-step recall validation (`80.37 MB`, `51,318 tok/s` `+5.4%` vs `R2`, `0` NaN, `0/0/0/0` fuses, `WO-04 18/18`, SHA-256 unchanged):** Head-7 `beta_q8` fact-filler gap sum **`+44` (`2.32×` vs `R1` `+19`, `+5` vs `R2` `+39`, peaking `+8` in `b11`)**; `recallprobe` **`L=16 P(shown<alt)=1.00`**, **`L=64 hit%=53.9%`**, **`L=512` median rank `218` / `log2` gain `+0.84` vs `alt` / `+0.90` vs `nomem`** (best of all 3 arms; recall-stream `Val=5.2754` vs `5.2250` `R2` & `L=128` `32.0%` disclosed).
    - **Next Immediate Gate:** Advance to **Stage 3C `UOR-ADDR` `8×8` tile bank (`.uort`) QAT + `2I×2I` ultra-sparse MoE (`0.41 bpw` raw)** and **Phase 2 1-day 4090 training levers**.
  - **Stage 2B Native Orthogonal Hamilton-Block `2I` (`ℤ[φ]`) Weight Code (`4d13cdd`, [REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/stage2b-ham/REPORT.md)):**
    - Exact orthogonal `4×4` decomposition $W_{4\times 4} = \sum_{m=0}^{r-1} L(q^{(m)}) D_m$ (`Gram == 4·I_16`), `hopf2i_zphi_tables_fnv1a64 = 0x4b21d432a518a4bd`, **`0` FP lines in PTX** across all 3 `INT8 wmma` forward kernels (`0` `ptxas` spills, `0` Rust warnings), `uor-r4-core` `103/103`, `--verify-stage2b-ham` `ALL CHECKS PASSED` (`FD rel_l2 = 3.7e-8`, `0` `wmma` vs multiplier-free `ℤ[φ]` LUT-GEMV mismatches, planted defect caught), `r1-zero` unchanged (`0xbee16f5a6dd04a4d`, `val=2.3175`).
    - **5-Arm 2,000-Step `clean_direct` Bake-Off (`0` NaN, `0` `dhmem/d_v/d_carrier`, `d_qk=1..2`):**
      - **`H2-S3P`** (`2.0625 bpw` + `--s3-primary L_max=1`, `-50%` opt VRAM): **`3.2921` Val** (`-0.0088` vs `E8 v10`, `-0.0108` vs `P3P-L1-W64`), **`3.0016` Train**, `est_BPB=2.557`, `50,004 tok/s`.
      - **`H2-L21`** (`2.0625 bpw`, `72.99 MB`, `-25%` size, **`-50%` opt VRAM** `1,620` vs `3,240 MiB`): **`3.2927` Val** (`-0.0082` vs `E8 v10` `3.3009`), **`60,430 tok/s`** (`5.41×` pre-B1), beats `H2-BaseOnly` (`3.3090`, **`-0.0163`**) and `H2-PermFibre` (`3.2935`, `-0.0008`, **`+21.9%` faster**).
      - **`H1-L2`** (`1.3125 bpw`, `46.45 MB`, `2.10×` smaller, **`-75%` opt VRAM** `810 MiB`): `3.3323` Val (`+0.0314` vs `E8`), **`61,698 tok/s`** (`5.52×` pre-B1).
- Replace dense projections and flat QK inner products with **gain–shape 4-blocks (`x_b = r_b · u_b`)** and native **`2I` orbit Hopf coding** (`30` base points on `S² × 4` fibre phases + log gain; two-level residual), trained via Hopf QAT + `ℤ[φ]` Hamilton-block lookup-GEMV.
- **True `S³ ≅ SU(2)` 9-Class Spherical Harmonic Filter:** Compute attention/memory scores via `s(q,k) = Σ_b r_{q,b} r_{k,b} · c[class(q̂_b⁻¹ k̂_b)]`, where the learned 9-entry table `c[0..8]` IS a band-limited `S³` character filter `Σ_{ℓ=0}^{8} g_ℓ χ_ℓ` (via the McKay correspondence tying `2I`'s 9 irreps `[1,2,3,4,5,6,4,2,3]` to the affine `E8` Dynkin diagram). Scale harmonic degree dynamically up/down (`ℓ = 1` fast path vs `ℓ = 2..8` deep path) for speed.
- **Algebraic Tower & Icosian Bridge (`E8 → R⁸ → S⁷ → S³ → S² × S¹`):**
  - Normalizing the 240 roots of `E8 ⊂ R⁸` places them directly on `S⁷`, descending via the octonionic Hopf fibration (`S³ ↪ S⁷ → S⁴`) and the quaternionic Hopf fibration (`S¹ ↪ S³ → S²`).
  - Under the **icosian construction**, $E_8$ splits algebraically into two golden-ratio-scaled copies of the 120 icosians ($2I \subset S^3$) over exact integer golden-ratio arithmetic $\mathbb{Z}[\varphi]$ ($a + b\varphi$, $\varphi^2 = \varphi + 1$):
    $$E_8 \;\cong\; 2I \;\oplus\; \varphi \cdot 2I$$
  - **Continuity Payoff:** Stage 1 `E8` (`2.75 bpw`) and Stage 2B `Hopf 2I` (`≤ 2.5 bpw` gate → `1.0–1.5 bpw` target) share one algebraic tower, enabling direct projection/factorization of trained `E8` tiles into `2I` quaternion pairs for warm-starting and matched rate-distortion ablations.
  - **Cayley Integer Metric & Transform:**
    - **Cayley graph word distance** on the 120-element binary icosahedral group `2I ⊂ S³` (`12` nearest-neighbor generators, diameter `5`) and the 64-element `Cl(0,6)` frame group tracks geodesic angle monotonically in pure integer hops (`0..5` LUTs — zero `acos`, `sqrt`, or floats) for nearest-neighbor quantization, expert routing, and Stage 3C `UOR-ADDR` tile lookup.
    - **Cayley–Dickson doubling** (`R → C → H → O`) generates the `S¹ → S³ → S⁷` Hopf tower, and the **rational Cayley transform** `(1 + u)(1 - u)⁻¹` maps Lie tangent vectors onto `S³` using pure integer ratios (zero `sin`/`cos`/`exp`).
- Pre-registered **`hopf-retained-fibre-test`:** ablate `30 base × 4 fibre` against base-only and permuted-fibre controls at equal active bytes (`WO-04` contract green).

### Stage 2C — Nested `S³` Wigner-D Harmonics, Trainable `S¹` Kuramoto Rotor, `Cl(0,6)` Holonomy & Structured Lie Growth
- Upgrade to **3-level nested `S³` Wigner-D (`D^j_{m,m'}`) harmonics** paired with a **trainable, `isqrt`-renormalized Lie rotor (`U(1) → SU(2) → Spin(4) → Spin(6) / Cl(0,6)`)** whose `S¹` fibre serves as a per-head **Kuramoto clock** (2 free quadrant bits + phase-locking + `S³`-RoPE).
- **`Cl(0,6)` Clifford Algebra Integration (3 Roles Across the Stack):**
  1. **Content-Gated `Spin(6)` 8-D Lie Rotor (Top Rung of `U(1) → SU(2) → Spin(4) → Spin(6) / Cl(0,6)`):** Pairs of 4-D `S³` gain–shape blocks form 8-D `E8` blocks (`E8 ≅ 2I ⊕ φ·2I`); the 15 bivectors $B_{ij}$ satisfy $B_{ij}^2 = -I$ so $\exp(\theta_t B_{ij}) = \cos\theta_t \cdot I + \sin\theta_t \cdot B_{ij}$ exactly as signed permutations (zero dense multiplies, norm-preserving, exact inverse $g^{-1}=g^3$), content-gated so it couples paired harmonic blocks across `E8` frames without blindly scrambling every prose token like the archived `stage2c-lie-holonomy` shortcut.
  2. **64-Element Zero-Multiply Symmetry Group in Stage 3C `UOR-ADDR` `8×8` Tiles (`0.41 bpw`):** Upgrades `tilebank.rs` from 16 dihedral+sign symmetries (`4 bits`) to the full 64-element `Cl(0,6)` signed-permutation group (`6 bits`), giving `4×` larger symmetry orbits per canonical tile in the `65,536`-tile codebook.
  3. **Zero-Extra-Byte Multi-Frame Conditioning on Upper R4 / Reasoning Loops:** Learned `Cl(0,6)` frame actions at Stage 3B chunk boundaries or iterative reasoning steps reuse the same physical weights across 64 norm-preserving orthogonal frames (the 15 `E8` cross-polytope frames) with zero extra weight bytes.
- Implement **function-preserving Lie growth** in the CUDA trainer:
  - Harmonic degree growth: `L = 1 → 2 → 4 → 8`.
  - Nested `S³`-in-`S³` expert coset splits & product keys: `2T (24) → 2I (120) → 2I × 2I (14,400) → 2I³ (1.73M)`.
- **Milestone:** Equal or better held-out BPB with **≥ 20% fewer GPU-hours** than full degree from step 0.

---

## Stage 3 — `R4-on-R4` Multi-Scale Routing & Sub-1-Bit `UOR-ADDR` Packing [**PLANNED — RECEIPT-GATED**]

Rather than running uniform fixed loops on every token (which wastes compute on trivial syntax tokens), exploit harmonic self-similarity and `φ`-scaling (`E8 = H4 ⊕ φ·H4`) to stack **R4 on top of R4**:

### Stage 3A — Spatial `φ`-Scale Adaptive Routing
- Gate each token across nested scales using the integer cubic rational gate:
  - **Scale 0 (`H4` / `L=1` fast trunk):** handles predictable grammar/boilerplate (`~70–85%` of tokens) in one pass.
  - **Scale 1 (`+ φ·H4` / `L=2` refinement) & Scale 2 (`+ φ²·H4` / `L=4` deep specialist):** execute conditionally only when lower-scale uncertainty/surprise trips the gate.
- **Ablation bar:** Must beat a flat **equal-FLOP** dense/MoE baseline on held-out BPB and coding/reasoning panels at equal average active compute per token.

### Stage 3B — Temporal `R4-on-R4` (Token-Rate Core + Chunk-Rate Planner) [**VERIFIED & MERGED ON `main` (`6f8c200c7`)**]
- **Lower R4 (token rate):** Ultra-lean integer core (`~150M–300M` active weights/token, `O(1)` V11-F memory) generating fast tokens at high cache locality.
- **Upper R4 (chunk/thought rate, 1 step every `S = 8–16` tokens or surprise boundaries):** Larger capacity R4 planner over compressed chunk states with causal `c - 1` shift, injecting conditioning back into Lower R4 at **`1/8` to `1/16` amortized per-token cost**.
- **Measured on `wick` & Merged (`6f8c200c7`):** `S3B-Chunk8` `(4,4,4)@S=8` achieved `3.3528` val NLL vs `F9` `3.3830` (`-0.0302`) and equal-wall-time flat `3.3662` (`-0.0134`), `0` fuses, `1.41×` fewer active blocks/token, wired end-to-end into `UORL v10` + CPU + WASM SIMD128 (`WO-04 13/13`), with full recall & `PL2` validation receipts merged onto `main`.
- **Ablation bar:** Must beat flat equal-FLOP and fixed-loop baselines on long-horizon reasoning & code tasks.

### Stage 3C — Sub-1-Bit `UOR-ADDR` Tile Packing, `2I×2I` Ultra-Sparse MoE & Prime Router Externalized Knowledge [**`4×4 B_4` (`1.125 bpw` / `0.0188` eff) + UNITARY `2I×2I` (`0/0/0/0` FUSES, `11.32B` ADDR) VERIFIED ON `wick` (`529f529`) — PHASE 2 NEXT**]
- **Verified 3-Arm Stage 3C-v2 Tightening Bake-Off (`529f529`, [REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/stage3c-v2/REPORT.md)):**
  - Unitary `1/√2` scaling + unbiased zero-`expf` rational top-6 routing on `2I×2I` + `4×4 B_4` (`24×16 = 384`-sym, `K=32`, `q3` `/8`, `g16`, `B4_TABLES_FNV1A64=0x2328c7354f4e4285`, `1.125 bpw` raw / `0.0188` eff bpw, `weight_code=7`). **`0` FP ops in PTX** across all 15 serving kernels, **`0` `ptxas` spills**, `0` Rust warnings, `uor-r4-core` `114/114`, `--verify-stage3c`/`--verify-stage2b-ham`/`--verify-p13-native`/`r1-zero` all `PASS`.
  - **`S3C-2I2I-14K-v2`** (`Ham2` unitary `2I×2I`, `11.32B` addr, `-67%` opt VRAM `1,080 MiB`): **`0/0/0/0` fuses** (down from `0/54/125/11`!), `b0 max|d_carrier|` **`3.828 → 0.559` (`6.85×` lower)**, `into_embed >3.999` **`390 → 0`**, **`alive_sides=239.5/240`**, **`38,240 tok/s` (`+5.0%`)**, `Val=3.3333` (`36.46%` Top1, `0` NaN, `0` overflow).
  - **`S3C-Tile4x4-B4`** (`120` flat experts, `4×4 B_4` `1.125 bpw`, `39.8 MB` decimal / `37.97 MiB` routed = `2.44×` smaller than `E8`): **`Val=3.3322`** (`-0.0423` vs `S3C-Tile-041` `3.3745`, closing **`57.5%`** of gap to `E8 v10` `3.3009`), **`b11 dn rel_sq_err = 0.3617`** (`2.23×` lower than `0.8048`), **`45,948 tok/s`**, `0` NaN, `0/0/5/0` fuses.
  - **`S3C-Full-v2`** (**ALL 5 Pillars `P1–P5` active**, `11.32B` addr in `0.0188` eff bpw): **`Val=3.3506`** (`-0.0208` vs `S3C-Full` v1 `3.3714`), **`0/0/0/0` fuses**, `0` NaN, **`b11 dn rel_sq_err = 0.3543`**, **`alive_sides=238.9/240`**, `30,752 tok/s`.
- **Verified 3-Arm Stage 3C v1 Bake-Off (`86fbd1d`, [REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/stage3c/REPORT.md)):**
  - `Cl(0,6)` `64`-sym `8×8` tile bank (`CL06_TABLES_FNV1A64=0xe5c22789cd81aca5`, `0.41015625 bpw` raw, `|w8|<=119`, `128×` codebook AdamW LR) + `2I×2I` product-key MoE (`2×120 → top-4×4 → top-6×64 = 384` active, `14,400` micro-experts = **`11.32B` addressable**, Shared-Base + `2I`-Hamilton-Rotated Delta). **`0` FP ops in PTX** across all 8 forward `INT8 wmma` kernels, **`0` `ptxas` spills**, `0` Rust warnings, `uor-r4-core` `111/111`, `--verify-stage3c`/`--verify-stage2b-ham`/`--verify-p13-native`/`r1-zero` all `PASS`.
  - **`S3C-Tile-041`** (`0.4102 bpw` raw, `14.5 MB` routed = `6.7×` smaller than `E8 v10`): **`56,511 tok/s`** (`5.06×` pre-B1), `Val=3.3745` (`36.03%` Top1), `0` NaN, `0/0/4/0` fuses, `b11 up/dn rel_sq_err = 0.7947 / 0.8048`.
  - **`S3C-2I2I-14K`** (`Ham2` + `14,400` micro-experts / `11.32B` addr, **`-67%` opt VRAM `1,080 MiB`**): **`36,424 tok/s`**, `Val=3.3163` (`36.72%` Top1; **beats `P1-TC-Base`, `H2-L21`, and `H2-S3P` at steps `500` & `750`!**), `0` NaN, `d_v=54/d_qk=125/d_carrier=11` fuses flagged for stabilization.
  - **`S3C-Full`** (**ALL 5 Pillars `P1–P5` active simultaneously**): **`30,910 tok/s`**, `Val=3.3714` (`-0.0031` vs `S3C-Tile-041`), **`0` NaN, `0/0/0/0` fuses**, `b11 up rel_sq_err` actively dropped to **`0.7419`**.
- **Nested `S³`-in-`S³` Product-Key MoE (`2I×2I` = `14,400` → `2I³` = `1.73M`):** Decouples `500B–1T` total parameters from `~5M–150M` active ops/token (`2×120` routing scores + `k²` merge).
- **Canonical `UOR-ADDR` Tile Codebook (`0.41 bpw` raw, `~0.08–0.12` effective bpw w/ Shared Base + `2I`-Rotated Deltas):** Compose specialist experts from a shared `65,536`-entry codebook of canonical `8×8` integer tiles transformed by `Cl(0,6)`/`2I` symmetry + log scale (`4×–6×` smaller than `2.75 bpw` E8, 100% lossless integer decode).
- **Prime Router Knowledge Store (Tiers A, B, C):** Offload raw syntax/API/factual memorization out of neural weights into Tier-A Engram prime-modulus N-gram lookup tables (`~4k` ops/tok) and Tier-C generative `2I` semantic-ID (`<addr> c₁ c₂ c₃ </addr>`) BLAKE3 `κ` / sorted-prime-factor exact `gcd` tables.

---

## Stage 4 — Sub-1 GB Browser Streaming & Cloud Scale Training [**PLANNED — RECEIPT-GATED**]

### 4A — Browser Architecture Bypassing 4 GB RAM & Download Caps
The browser's `2–4 GB` WASM/WebGPU limit is a **RAM/buffer cap**, not a storage limit:
1. **`< 1 GB` Instant Boot Package (`< 5 GB` Full `500B–1T` Bank):** Initial download contains only the shared trunk, router, `V11-F` `O(1)` memory, Upper/Lower core, and general coding tiles (**opens in seconds**).
2. **Lazy `UOR-ADDR` Expert Streaming to Disk (`OPFS` / File System Access API):** Domain-specialist cold expert chunks (`2–10 MB` immutable `UOR-ADDR` blobs) stream on demand into local SSD/OPFS (`FileSystemSyncAccessHandle` in Web Worker), keeping active RAM/VRAM pinned strictly **under 4 GB** while serving **500B–1T effective parameters** from disk.
3. **Target Bandwidth & Speed (`10,000+ tok/s` North Star Target):**
   - Multi-threaded WASM SIMD128 (`Cross-Origin-Isolated` COOP/COEP `SharedArrayBuffer` workers running `i8x16.popcnt` / `relaxed_swizzle` LUTs) + WebGPU `countOneBits` (`vec4<u32>`, subgroups) + `Z/256Z` bit-plane reads pinned in L2/L3/VRAM (`≤ 1–3 MB` DRAM reads/tok on fast `L=1` trunk).
   - Lower-R4 4–8 token micro-batching + **Multi-Token Prediction (MTP) / Drafter-Verifier (`γ = 4–8`)** + **`κ`-addressed fixed-size state snapshots (`< 20 ms` warm TTFT)** + `32k–50k` vocab two-stage E8/2I CSR readout (`~3.5–4.0 B/tok` vs `1.86 B/tok`).

### 4B — High-Throughput Training & Intelligence Scaling
1. **Kernel Speedup First (Before Cloud Renting):**
   - Move scalar projections & E8/Hopf experts (`55.6%` of current step time) onto **Tensor Core (`wmma` / `cuBLASLt`)** + optimize the `20 ms` gate-gradient kernel.
   - Convert serial `T=2048` recurrence (`34.4%` of step time) to **chunkwise parallel linear scan**.
   - Add **multi-GPU DDP / all-reduce** so `8× H100/B200` nodes saturate every GPU rather than idling 7 of 8.
2. **Data & Training Economics:**
   - Validate all Stages 1–3 receipts at **`$0/hr` on `wick`** first.
   - Scale intelligence using **teacher logit/state distillation** (`10×–30×` token efficiency vs raw from-scratch) + **verifiable coding RL (RLVR)** against real compilers and unit tests on multi-GPU cloud runs.

---

## Stage 5 — R4 1-Day 4090 Training Architecture (Phase 2) [**PLANNED — RECEIPT-GATED**]

**Goal:** Reinvent training specifically for R4 so that even **1T effective addressable parameters** trains/populates in **≤ 1 day on a single 24 GB RTX 4090 (`wick`)**, rather than inheriting dense Transformer FLOP (`6 · N · D`) and optimizer-state (`16 B/param`) equations.

### Operating Rule: Make It Work Before Making It Fast
- **Phase 1 (Current Track — Geometry First):** Prove `Stage 1.5` (Two-Stage), `Stage 2B` (Hopf `2I` + Cayley metric), and `Stage 2C` (`S³` harmonics + `Cl(0,6)`) under **boring, verified AdamW + backprop** (`B2` on `wick`). Never debug *new geometry* and *new training algorithms* at the same time; Phase 1 locks the exact BPB, recall, and `WO-04` ground-truth baseline.
- **Phase 2 (Training Reinvention):** Once R4's geometry works end to end under AdamW, ablate each training breakthrough below **one at a time** against the locked Phase 1 AdamW baseline on `wick` at equal wall-clock 4090-hours.

### The Five R4 1-Day 4090 Training Levers
1. **Decouple 1T Addressable Capacity from ~50M–150M Active Params (`R4-on-R4` + `UOR-ADDR` Streaming):**
   - Route only ~`0.01%` of capacity per token (`L=1` fast trunk handles predictable syntax/boilerplate; specialist cosets activate sparsely), dropping active compute per token by orders of magnitude while streaming cold domain shards from NVMe SSD so active 4090 VRAM stays `≤ 24 GB`.
2. **One-Pass `UOR-ADDR` Memorization (Zero SGD for Raw Facts):**
   - Populate canonical `UOR-ADDR` codebooks, API/syntax lookup tables, and domain tile banks on NVMe in **a single deterministic pass** (exact `BLAKE3` / Cayley-metric clustering + `V11-F` integer writes) rather than burning trillions of backprop steps memorizing static facts. Reserve gradient updates strictly for the small reasoning/composition/routing core.
3. **Zero-AdamW Discrete Cayley-Hop Optimizer + Chunkwise/Block-Local Updates:**
   - Replace `12–16 B/param` FP32 shadow + AdamW `m, v` tensors and serial `T=2048` global BPTT with **low-bit/integer Cayley-hop transitions on `2I ⊂ S³` / `Cl(0,6)`** paired with **chunkwise-parallel / block-local updates**, freeing 4×–8× VRAM and eliminating sequential scan bubbles.
4. **Function-Preserving Lie & Harmonic Growth (`L = 1 → 2 → 4`, `2T → 2I → 2I×2I`):**
   - Start training on the tiny `L=1` trunk at maximum 4090 throughput, then split cosets and raise harmonic degree in function-preserving steps so ~90% of capacity only runs during the final training phase (**≥ 20% → 3×–5× fewer GPU-hours** than full capacity from step 0).
5. **Surprise-Gated Sparse Backprop + High-Density Distillation:**
   - Gate backward passes with the cubic rational gate so predictable tokens already solved by the `L=1` trunk skip 70–80% of backward work, combined with top-K teacher logit/state distillation (**10×–30×** token efficiency over raw pretraining).

### Phase 2 Gate Progression (Receipt Required Before Locking Each Lever)
- **P2-A [`VERIFIED — PARTIAL vs 2.5× TIME-TO-BPB BAR` (`aa8028d`, [REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2a-surprise/REPORT.md))]:**
  - SMEM `uor_addr4_codebook_bwd_accum` (**`29.5 → 1.37 ms/step`, `21.5×`**) + 16-tok tiled `moe_2i2i_route` (**`28.6 → 10.6 ms/step`, `2.7×`**) + window-compacted sparse backprop (`0` NaN, `0/0/0/0` fuses, `0` P13 spills, `0` FP ops in PTX across 17 serving kernels, `--verify-p2a` `PASS`).
  - **Raw throughput & equal-wall-clock Val:** `H2-S3P keep=0.333` **`92.1k–92.6k tok/s` (`1.84×–1.85×`)**, **`Val=3.2344`** (`-0.0577` vs `3.2921` in `466.9s` vs `491.5s`); `S3C-Full-v2 keep=0.25` **`70.2k tok/s` (`2.28×`)**, **`Val=3.2930`** (`-0.0576` vs `3.3506` in `788.2s` vs `799.2s` — beats `E8 v10` `3.3009` in `0.0188` eff bpw!).
  - **Honest gate outcome:** Real time-to-baseline-NLL speedup is **`1.18×–1.19×`** (short of `≥ 2.5×`), and equal-compute **`RandomNull` beat `TopSurprise` on EVERY matched checkpoint** (`H2@3500`: `3.2344` vs `3.2393`; `S3C@2000`: `3.6048` vs `3.6777`) — unbiased random-window subsampling wins early pretraining while `TopSurprise` stays available for low-loss refinement.
- **P2-B [`VERIFIED & PASSED` (`b848629`, [REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2b-growth/REPORT.md))]:**
  - Function-preserving `S³` `L=1→2→4→8` + Sobolev `1/(1+ℓ²)` growth (`0`-bit-diff transitions, `0` P13 spills, `0` FP ops in PTX across 17 serving kernels, `--verify-p2b` `PASS`), `Tile4x4` codebook fix (`cb_lr_mult=24, cb_wd=0.05` eliminated `up` drift `0.4141 → 0.3634`), unitary `SO(2)` `2I→2I×2I` ramp + fast `base_only` (`0` NaN, `0/0/0/0` fuses across all 4 arms).
  - **`P2B-H2-Grow1248` (`3.2916`):** **new all-time 2,000-step record**, beating `L=8` from step 0 (`3.2977`, **`-0.0061`**) and `H2-S3P L=1` (`3.2921`, `-0.0005`) with **`2.53×` smoother `grad_rotor`** (`4.853e-2` vs `1.226e-1`).
  - **`P2B-S3C-Full-Grow` (`3.3240` in `686.7s`, `35,786 tok/s`):** beats `S3C-Full-v2` (`3.3506` in `799.2s`) by **`-0.0266` NLL** and **`-112.5s` (`1.16×`)**.
  - **`P2B-S3C-Full-Grow-P2A` (`3.2621` in `627.4s`, `68,549 tok/s`, `2.23×`):** ALL 5 Pillars (`11.32B` addr, `0.0188` eff bpw) beat `S3C-Full-v2` by **`-0.0885`**, `E8 v10` by **`-0.0388`**, and `H2-S3P` by **`-0.0300`**, `37.18%` Top1, `0/0/0/0` fuses!
- **P2-C [`VERIFIED & PASSED` (`a264ad0`, [REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2c-opt-scan/REPORT.md))]:**
  - 2-pass exact chunkwise-parallel `V11-F` backward scan (`81.6 → 20.74 ms/step` **`3.93×`** on `H2-S3P`; `75.6 → 18.04 ms/step` **`4.19×`** on `S3C-Full-Grow`; `max_rel=8.136e-7` vs seq BPTT, `100%` tokens) + `Q15 + Packed INT4 Momentum + Row-RMS` low-state optimizer (**`4.77×` VRAM cut**: `1,620 → 339.4 MiB` on `H2-S3P` `9.55×` vs `E8`; `2,160 → 452.8 MiB` on `S3C-Full` `7.16×` vs `E8`; `0` `i16`/`u8` bit mismatches, `--verify-p2c` `PASS`, `0` P13 spills, `0` FP ops in PTX across 17 serving kernels).
  - **`P2C-H2-Chunk-LowOpt`:** **`68,347 tok/s`** (`359.6s`, **`1.37×`** full-coverage speedup / **`6.12×`** vs pre-B1), `Val2000=3.3025` (`+0.0109` vs FP32), `0` NaN, `0/0/0/0` fuses, bit-exact `.uor-lut` export (`0x24442ac4e482d409`).
  - **`P2C-S3C-Full-Chunk-LowOpt`:** **`43,337 tok/s`** (`567.1s`, **`1.41×`** vs `S3C-Full-v2`), `Val2000=3.3272` (`+0.0032` vs FP32), `0` NaN, `0/0/0/0` fuses.
  - **`P2C-S3C-Full-Stack-P2ABC` (`3,500` steps):** **`69,364 tok/s`** (`620.0s`, **`2.26×`** vs `S3C-Full-v2`), `452.8 MiB` opt VRAM, **`Val3500=3.2627`** (`+0.0006` vs FP32, **`37.24%` Top1**), `0` NaN, `0/0/6/0` fuses!
- **P2-D [`VERIFIED & PASSED` (Report: [REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p2d-nvme-uort/REPORT.md))]:**
  - All-5-Pillars `UORL v10` container (`weight_code=4` `"uor-addr-tile4-b4-g256"`, `36 B/grp = 1.125 bpw`, `V10_FLAG_MOE_2I2I = 1<<4`, `B4_TABLES_FNV1A64=0x2328c7354f4e4285`, `MOE_QUATS_Q15_FNV1A32=0x3926a7ed`), pure-integer zero-FP `moe_2i2i_route_q12_kernel` (**`ALL_22_SERVING_KERNELS_ZERO_FP`**, `0` spills, `0` Rust/CUDA warnings, `uor-r4-core` `126/126`, all 7 CUDA verification suites + `r1-zero` `PASS`).
  - **`P2D-S3C-Full-P2ABC.uor-lut` (`35,606,528 B`, `2.94×` smaller than `E8 v10`):** ALL 5 Pillars (`11.32B` addr, `0.0188` eff bpw, `S³ L=8`, `V11-F mode 10`, `452.8 MiB` opt VRAM), **`69,490 tok/s`**, `Val2000=3.5155`, `0` NaN, `0/0/0/0` fuses, bit-exact **`GPU==CPU==Disk==0-step Resume==Browser WASM SIMD128==Scalar BigInt`** parity **`0x64f407199d1e7482`** (`5/5` `WO-04` prompts exact, `53.93 tok/s` WASM `5.62×` vs scalar, `2/2` planted defects caught).
  - **`P2C-H2-Chunk-LowOpt.uor-lut` (`80,367,616 B`, `Ham2 + S³ L=8 + mode 10`):** Live `WO-04` **`0x24442ac4e482d409`** exact (`5/5` prompts exact, **`438.05 tok/s` WASM `10.36×` vs scalar**, `2/2` planted defects caught).
  - **One-pass NVMe `.uort` population (`p2d_nvme_bank.rs`, `--populate-uort`):** **`113.25B` addressable params** (`10` `UORT v2` shards = `253.24 MiB`, `0.018759` eff bpw) streamed in **`0.8716s` (`290.5 MB/s`, `72.2 MiB` peak RSS, `10/10` SHA-256 verified)**, projecting **`500B` in `1.11 GiB` (`~3.9s`)** and **`1T` in `2.20 GiB` (`~7.8s`)**; both `UORT v1` (`p2d-domain0.uort`) and `UORT v2` (`domain_000.uort`) verified via `OpfsChunkPager` with `1/1` tamper rejections.
  - **Phase 2 (`P2-A`, `P2-B`, `P2-C`, `P2-D`) ALL VERIFIED ON `main` (`66a6f2c`).**

### Phase 3 Gate Progression (Frontier Scaling & Browser Speed)
- **P3-A [`VERIFIED & PASSED` ([REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/REPORT.md))]:**
  - Precomputed `cbScaled` + WASM SIMD128 `FN_TILE4_MATVEC_SIMD` (`i8x16.swizzle` + `i32x4.dot_i16x8_s`, zero floats, zero `i32` overflow) + vectorized `wR1`/`wR2` router dot directly on `actI16`.
  - **`P2D-S3C-Full-P2ABC.uor-lut` (`35.61 MB`, ALL 5 Pillars, `11.32B` addr):** **`53.93 → 450.37 tok/s` (`8.35×` speedup)**, **`48.88×`** vs scalar `BigInt`, **`453.85 tok/s`** warm (now faster than `Ham2` `429.94 tok/s`), **`0x64f407199d1e7482` exact**, `5/5` `WO-04` prompts exact!
- **P3-B [`VERIFIED & PASSED` ([REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/REPORT.md))]:**
  - Two-stage `256`-cell `E8/2I` CSR readout (`V10_FLAG_CSR_READOUT = 1<<3`, `2068 + 64 * ro_dim + 4 * vocab_size` B) across Rust (`uor-r4-core` `131/131`), CUDA (`csr_readout_fwd_kernel`, **`ALL_23_SERVING_KERNELS_ZERO_FP`**, `0` spills, `0` warnings), TS, and WASM SIMD128 (`FN_CSR_ARGMAX_VOCAB` reusing `i8x16.popcnt`).
  - **`P3B-32K-CSR.uor-lut` (`V=32,768`, ALL 5 Pillars + CSR `topk=4`):** `67.07 MB`, **`12.69 / 24.0 GiB` peak VRAM**, **`39.38×` GPU readout speedup** (`55.03 → 1.40 ms`, `35.17M tok/s`; `73.22%` agree / `topk=8` `22.58×` `84.67%` agree), **`1.20×` whole-model WASM speedup**, **`0xfee7940f8a0bd825` exact**!
  - **Cross-language `UORD v1` distillation (`12.29M` tokens, `10` shards exported at `133k tok/s`, Python `--verify-manifest valid: true`):** **`P3B-UordDistill-1k`** beat **`P3B-NoDistill-1k`** at every eval (**`Val1000=4.0308` vs `4.1265`, `-0.0957` NLL**, `Serve_Top1=28.65%` vs `27.18%`, **`0x1502acc546b521a1` exact**).
  - **Live `wick` `WO-04`: `4/4` checkpoints passed** (`20/20` prompts exact, `4/4` `WASM === scalar BigInt`, `8/8` planted defects caught).
- **P3-C / P3-D [`VERIFIED & PASSED` ([REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/REPORT.md))]:**
  - **Supervised `256`-cell CSR recall upgrade (`0` wire-format change):** Pure-integer `k-means++` (`12` passes) + `--train-csr-centroids`: `V=4,096` real `clean_direct` `topk=4` **`83.00% → 88.71%` (`3.14×`)** / `topk=8` **`91.30% → 93.53%` (`2.01×`)**; `V=32,768` (`synth:32768`) `topk=4` **`79.46% → 100.00%` (`32.89×`)** / `topk=8` **`87.51% → 100.00%` (`21.55×`)**.
  - **Pure-integer `γ=4` MTP (`V10_FLAG_MTP = 1<<2`, `num_heads=3`) & bit-exact speculative verifier:** Rust (`uor-r4-core` `137/137`), CUDA (`mtp_draft_fwd_kernel`, **`ALL_24_SERVING_KERNELS_ZERO_FP`**, `0` spills, `0` warnings), TS, and WASM SIMD128 (`FN_MTP_DRAFT_STEP`). **`P3C-All5-MTP4-CSR.uor-lut` (`35.74 MB`):** `0x5a6e5121d213dca3` exact, **`437.00 tok/s` 1W (`44.36×` vs scalar)**, `1.195` TF / **`1.654` AR tok/cycle** (`192/192` exact), `5/5` `WO-04` prompts, `2/2` planted defects caught.
  - **Multi-language compiler-verified GRPO RLVR (`python3`/`rustc`/`node`, `48` rollouts, `12` tasks):** `40`-step `--rlvr-update` (`P3C-RLVR-Coded.uor-lut`, `0x657104aa9dcb2481`) widened `fail_minus_pass` NLL margin **`+0.0194 → +0.1642` (`+0.1449`)**, `0` NaN *(honest caveat: small 48-rollout non-code update raised `pass_nll` `+0.3685` & caused `*` collapse on greedy non-code prompts; pair future runs with stronger KL + replay mix)*.
  - **Multi-worker `UorParallelWasmPool` (`SharedArrayBuffer` `node-worker-threads`):** **`W=4`: `1,618.32 tok/s` (`3.85×`)** and **`W=8`: `2,906.09 tok/s` (`6.92×`)** aggregate concurrent throughput (**`exact_match=true`**) — **breaking `1,000+ tok/s` on ALL 5 Pillars (`11.32B` addressable)!**
  - **Phase 3 (`P3-A`, `P3-B`, `P3-C`, `P3-D`) ALL VERIFIED ON `main` — Phase 4 (`Sustained Frontier Run`) active.**

### Phase 4 Gate Progression (Sustained Frontier Run)
- **P4-A [`VERIFIED & PASSED` ([REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4a-frontier-core/REPORT.md))]:**
  - Lockstep `UORD v1` export from strongest `clean_direct` teacher **`e-p.uor-lut`** (`Val=2.7498`, `Serve_Top1=45.09%`): `150` shards, **`184,320,000` tokens** (`17,578.13 MiB`, `94,872 tok/s`, Python `--verify-manifest valid: true`, `manifestSha256=f53fa3aad88a925881cb203373d7d255a568fef031e87368e08acb433b246888`).
  - **`P4A-All5-15k-Distill.uor-lut` (`35,741,696 B`, `2.92×` smaller than `E8 v10`, ALL 5 Pillars, `11.32B` addr, `0.0187` eff bpw):** `15,000` steps (`54,889 tok/s`, `3,358.1s`, `11,530 MiB` peak VRAM, `0` NaN, `overflow_groups=0`, `0/0/0/0` fuses at step 10k, `clipped=0/500`) → **`clean_direct` Val NLL = `2.8111` (`-0.4510` vs prior `3.2621`), `est_BPB = 2.1838`, `Serve_Top1 = 44.04%` (`+6.80 pp`)**, `CSR-SUPERVISED` **`80.81% → 99.63%`** (held-out `topk=8` `88.85%`, `1.99×`), `γ=4` MTP **`1.348` TF / `2.143` AR tok/cycle** (`192/192` exact), live `WO-04` **`5/5` + `2/2` planted defects caught** (**`0xa1ef61dced67ed83`**).
  - **`P4A-All5-18k-Frontier.uor-lut` (`+3,000` steps `mixcur-phaselock-v2-106k` polish, `43,959 tok/s`, `0` NaN, `overflow_groups=0`):** `clean_direct` Val NLL `3.0254` (`-0.2367` vs `3.2621`), `L=16` `hit=17.2%` (`+2.92 log2`), `L=64` `hit=7.8%` (`P=0.98`, `+2.04 log2`), `kqprobe` h7 `beta_q8` gap sum **`+58` (`L=16`) / `+85` (`L=64`)**, live `WO-04` **`5/5` + `2/2` planted defects caught** (**`0x60c59bf71e3ab07a`**). *(Independently audited by `r4-verifier-auditor`: **`PASS WITH NITS`**, all nits resolved.)*
- **P4-B [`VERIFIED & PASSED` ([REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4b-real-32k/REPORT.md))]:**
  - **Real `32,768`-vocab prose+code corpus (`corpus32k/`, NO `synth:32768` proxy):** `1,077,373,961` tokens (`1,075,115,950` train: `prose 77.82%`, `code_py 14.44%`, `code_js 3.98%`, `code_rs 3.76%`; **`2,258,011` strictly disjoint whole-doc val**), `3.6469 B/tok`, `tokenizer32k.json` (`sha256=caae9928...`, HF `tokenizers` round-trip `233/233` exact & TS `ByteLevelBpeTokenizer` round-trip verified).
  - **Teacher + `UORD v1` distillation:** `P4B-Teacher-Ham2-32K.uor-lut` (`111.68 MB`, `6k` steps @ `55,509 tok/s`, `Val=4.3731`, `est_BPB=2.0444`, `Serve_Top1=30.58%`, `0xaef120736901b387`) → exported `uord-32k/` (`80` shards, `98.30M` tokens, `9,375.00 MiB`, `120,686 tok/s`).
  - **`P4B-All5-32K-MTP4-CSR.uor-lut` (`67,166,208 B`, `1.66×` smaller than teacher, ALL 5 Pillars, `11.32B` addr, `0.0187` eff bpw, `8k` steps @ `22,838 tok/s`, `0` NaN, `overflow_groups=0`):** **`Val NLL = 4.2620`** (`-0.1111` vs teacher), **all-time low `est_BPB = 1.9925` (`< 2.0` BPB!)**, **`Serve_Top1 = 31.19%`** (`+0.61 pp`), `CSR-SUPERVISED` `94.56% → 99.58%`, real held-out CSR recall **`topk=4: 81.50% (35.39×)` / `topk=8: 90.57% (21.60×)` / `topk=16: 97.27% (11.92×)`**, MTP `γ=4` **`1.148` TF / `1.230` AR tok/cycle** (`192/192` exact), live `WO-04` **`5/5` + `2/2` planted defects caught** (**`0x49172b5d7c4c122a`**, `439.99 tok/s` vs `9.00` scalar = **`48.87×`**, `spec==AR` `21/42`). *(Independently audited by `r4-verifier-auditor`: **`VERDICT: PASS WITH NITS`**, wording nit resolved.)*
- **P4-C [`VERIFIED & PASSED` ([REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4c-rlvr-replay/REPORT.md))]:**
  - **Trainer resume & RLVR fixes (`0` CUDA kernel edits):** Added replay-anchored GRPO (`--rlvr-replay-data`, `--rlvr-replay-every`, `--rlvr-neg-scale`, pre/post prose Val checks), `bitplane_to_shadow_f32_resume` (fixing step-1 ternary `row_scale` cliff on `--resume`; cut prose Val regression from `+0.5057` → `-0.0049`), `cb4_lr_mult=1.0`, and replay-only CSR centroid sampling (`86.23%` → `99.34%`). Verified `uor-r4-core` `137/137`, `--verify-p3c` **`ALL_24_SERVING_KERNELS_ZERO_FP`**, `r1-zero` exact (**`0xbee16f5a6dd04a4d`**, `val_nll=2.3175`, `overflow_groups=0`).
  - **`120`-task multi-language suite (`python3`/`rustc`/`node`, `90` train=`360` rollouts / `30` strictly held-out, zero overlap) → `P4C-RLVR-Replay-32K.uor-lut` (`67,166,208 B`, `1,200` steps @ `25,241 tok/s`, `kl=0.20, lr=1e-4, neg=0.50, replay=2`, `0` NaN/Inf, `overflow_groups=0`):** **`pass_nll: 4.5356 → 3.7757 (-0.7599)`**, **`fail_minus_pass: -0.1901 → +0.0482 (+0.2384)`**, **held-out `prose_val: 4.6087 → 4.6038 (-0.0049)`**, **held-out 30-task `ref_pass` Top-1: `12.57% → 25.52% (2.03×, pass-fail -3.15 → +0.04 pp)`** (Stage 2 ablation: `pass_nll=3.2525`, `margin=+0.1306`, `ref_pass` Top-1 `32.27%`, `9/10` Rust broke out of markdown fences), live `WO-04` **`5/5` + `2/2` planted defects caught** (**`0xea4a7de89e2582da`**, **`491.90 tok/s` / `49.86×` vs scalar**, `spec==AR` `26/44` = `59.1%`). *(Honest gap: raw greedy `pass@1 = 0/30` and short bigram loops `rep<=2`, zero single-char `*` collapse; non-zero greedy `pass@1` awaits Phase-5 code-heavy pretraining. Audited by `r4-verifier-auditor`: **`VERDICT: PASS WITH NITS`**, nits resolved.)*
- **P4-D [`VERIFIED & PASSED` ([REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p4d-500b-browser/REPORT.md))]:**
  - **`45`-domain `509.61B` `UORT v2` shard bank (`< 5 GB` budget):** `509,607,936,000` addressable params in **`1,194,949,800 B` (`1.11 GiB` / `1.195 GB`, `eff_bpw=0.018759`, `4.51s` @ `252.5 MB/s`, `peak_rss=72.2 MiB`)**; projected `1T` = `89` domains (`2.20 GiB`). Verified **`45/45` in Rust AND TypeScript (`parseAndVerifyUorAddrV2Buffer`)** + `1/1` tamper rejection.
  - **Unloaded WASM SIMD128 serving push (`load avg 0.70 → 0.90`, `100%` exact parity, zero FP opcodes):** `P4A-15k-4k`: `1W` `459.45 → 522.06 tok/s` (`+13.6%`), `specDefault=520.57`, **`W=4: 1,778.78` / `W=8: 3,363.09` (`+15.7%` vs `P3-C W=8`) / `W=16: 4,086.86 tok/s`**; `P4C-RLVR-32k`: `1W` `439.85 → 518.03 tok/s` (`+17.8%`), `specDefault=510.50`, **`W=4: 1,732.38` / `W=8: 2,924.60` / `W=16: 4,285.94 tok/s`** (`exact_match=true`).
  - **WebStudio integration (`ModelsView.tsx` & `OtelObservabilityView.tsx` only; chat input bar untouched):** multi-domain `UORT v2` OPFS bank & `P4` serving/pool telemetry; `tsc --noEmit` `0` errors, `324/325` engine tests pass (`0` fail, `1` skip), `LANE2_PYTHON_SELFTEST_OK`, `vite build` `824ms`. *(Audited by `r4-verifier-auditor`: **`VERDICT: PASS WITH NITS`**, nits resolved.)*
  - **Phase 4 (`P4-A`, `P4-B`, `P4-C`, `P4-D`) ALL VERIFIED ON `main`.**

### Phase 5 Gate Progression (Real Capability & Frontier Training Throughput)
- **P5-A (Step 1) [`VERIFIED & PASSED` ([REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p5a-fast32k-tc/REPORT.md))]:**
  - **Training-only `SM 8.9` Tensor Core `32k` readout + bucketed `2I×2I` router grad (`0` serving kernel changes, `ALL_24_SERVING_KERNELS_ZERO_FP`, `0` spills / `0` stack / `0` warnings):**
    - `tc_readout_fwd_distill_kernel` (`m16n8k32.s8` + `m16n8k16.f16`, `64` tok/CTA, online-max, `O(top_k)` sparse `UORD`, `d_logits=null` on MTP heads): **`77.45 ms` med/call → `10.27 ms` avg/call (`41.08 ms/step`, `7.5×–7.9×` faster)**.
    - `moe_2i2i_router_grad_bucketed_kernel` (reusing `bb.perm`/`bb.starts`): **`30.32 ms/step → 2.50 ms/step` (`12.1×` faster)**.
    - `tc_readout_grad_voc_kernel`: **`7.83 ms/step → 7.07 ms/step` (`1.11×`)**.
  - **Unloaded `wick` RTX 4090 throughput (`P4B-All5-32K` exact flags, `V=32,768`, `L=8`, `UORD`, `MTP=3`, `CSR topk=8`):** **`22,838 → 42,536 tok/s` avg (`1.86×`, `288.88 ms/step`) / `44,991 tok/s` steady-state (`1.97×`, `273.1 ms/step`)**, `0x353d08551a4aff2c` exact, `overflow_groups=0`, `AR 192/192` exact; `4k` `L=8` steady-state **`46,617 tok/s`** (`0xca043a41be1b10ab` exact).
  - **Gates:** `[G-P5A-TC-READOUT]` `pred_mism=0, cos=1.000000, dl_rel<=3.01e-7`, `[G-P5A-TC-GRADVOC]` `grad_voc rel=1.843e-4, bias=0.000e0`, `[G-P5A-ROUTER-GRAD-BKT]` `grad_r1/r2=0.000e0`, `uor-r4-core` `137/137`, `r1-zero` exact (`0xbee16f5a6dd04a4d`, `val_nll=2.3175`). *(Audited by `r4-verifier-auditor`: **`PASS WITH NITS`**, all nits resolved.)*
- **P5-B [`VERIFIED & PASSED` ([REPORT.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p5b-teachers-corpus/REPORT.md))]:**
  - **Both Dec 2026 Apache-2.0 frontier teachers live-verified on `wick` RTX 4090 (`llama.cpp` `1.2.0-dev` CUDA `13.1/sm_89`):**
    - **`Qwen/Qwen4-35B-A3B` (`UD-IQ4_XS`, `-ot "per_layer_token_embd.weight=CPU"`):** `19,434 MiB` VRAM, **`2,337.5 tok/s` prefill / `149.1 tok/s` decode**, **`31/32` (`96.9%`)** compiler-verified Python/Rust/JS PASS (`38.7s`).
    - **`meta-models/Muse-Glimmer-1.5-30B` (`INT4-Q4_K`, `reasoning_effort="low"`):** `14,996 MiB` VRAM, **`1,732.0 tok/s` prefill / `55.4 tok/s` decode**, **`30/31` (`96.8%`)** compiler-verified PASS.
  - **Shared `qwen4_prefix32k.json` (`0..32,763` exact Qwen4 IDs, specials `32764..32767`, TS `ByteLevelBpeTokenizer` round-trip `True`):** `94.0%` full-vocab token coverage (`96.6%` at `49k`, `97.8%` at `65k`); naive split `d_nll=+0.8323`, locking **Option A** (full-`248k` undistorted `Qwen4` `0.7884 BPB` + byte-aligned prefix-tree marginalization).
  - **Clean `corpus_p5_clean/` (`656.25M` tokens, `914,619` dedup docs, `3.8003 B/tok`, `2.30M` disjoint val, `banned_hits=0`):** `29.09%` `FineWeb-Edu` (`int_score>=3`), `28.51%` cleaned DeepSeek ZFS `answer` turns (`reasoning` stripped), `18.36%` `OpenCodeInstruct` (`avg_test_score>=0.99`), `17.21%` `Cosmopedia-v2`, `6.83%` `Magicoder-OSS-Instruct-75K`, + `63` compiler-verified teacher seeds. Ready for **P5-C** (Option-A `Qwen4` `UORD` exporter + `d=768/1024` trunk + sustained `R4-Core-v1` run).

---

## Target Timeline to `500B–1T Effective / < 5 GB / 10,000+ tok/s` Browser Model [**PLANNED — ESTIMATES**]

### Why `500B–1T / < 5 GB / 10,000+ tok/s` Is Physically Feasible
- **Why `< 5 GB` instead of 150+ GB:** Canonical `65,536 × 8×8` `UOR-ADDR` integer tile codebooks rotated losslessly via `2I ⊂ S³` and `Cl(0,6)` symmetries layered on shared base + `2I`-rotated deltas pack ultra-sparse `2I×2I`/`2I³` specialist weights at **`~0.08–0.12 bits per effective param`** (`500B × 0.08 bits ≈ 5.0 GB` total, `< 1 GB` hot boot trunk + OPFS-resident symmetry bank + Prime Router Tiers A/C external exact stores).
- **Why `10,000+ tok/s` in browser:** Tiny cache-resident fast trunk (`L=1` / `Stage 3A` early exit on `70–85%` of syntax tokens, `~1.5–9M` active `Z/256Z` bit-plane ops/tok on native/WASM SIMD + `2×` text-per-token from `32k–50k` vocab) combined with `COOP/COEP` multi-thread WASM SIMD128 + Multi-Token Prediction / Drafter-Verifier (`γ = 4–8`) amortizing weight reads.

### Milestone Schedule (`PLANNED — ESTIMATES` assuming Lean R&D Gate Policy + `bmma`/`INT8` Tensor Cores)

| Milestone | Scope & Receipt | Best-Case | Realistic |
|---|---|---|---|
| **M0 — B2/B3 + Stage 3B + P1/P3 CUDA Kernels** | **DONE (`main`)** — B2 (`2.94×`), B3 (`48.8k` steady), Stage 3B (`6f8c200c7`), Pillar 1 `bmma`/`--tc-trunk` (`56.3k`/`72.5k` tok/s) & Pillar 3 `S³`+Kuramoto CUDA kernels audited & cleared for 2k bake-off | Complete | Verified on `wick` |
| **M1 — Stage 2B Playable Native Hopf & Bake-Off** | Run 2k-step P1/P3 bake-off (`L=8` vs `L=1` vs null + `S3B`), `2I` Hopf (`≤ 2.5 bpw`), native UORL export + `WO-04` parity | **~1–2 weeks** | **~3–4 weeks** |
| **M2 — Stage 2C + Stage 3A/3B Core** | Nested `S³` harmonics, `Cl(0,6)` holonomy, Lie growth (`L=1→2→4`), `R4-on-R4` routing + P2-A/B/C training speedups on `wick` | **~6–8 weeks** | **~10–14 weeks** |
| **M3 — Stage 3C + One-Pass `UOR-ADDR` (`100B–500B` Pack)** | `~5 GB` symmetry tile codebook + OPFS chunk streaming + distilled/RLVR coding core (`~1B–3B` active, `500B` effective) | **~3.5–5 months** | **~6–9 months** |
