# Lens: Architecture and mathematics of the native R4 model (13 Dec 2026)

Reviewer lens: ARCHITECTURE. Judged on its own terms: how to make Casey's geometry (Hopf S³ → S², S¹ fibre, spherical harmonics, Cl(0,6), 2I/600-cell, H4 experts, Kuramoto clock, Cayley–Dickson/SpiralCore scoring) carry information *and be trained*, at integer serving. Labels: **VERIFIED** = seen in code/log/file (path:line); **INFERRED** = my reasoning. Code citations are R4 @ 7e5b8b7 (`/home/claude/casey-allard/r4/uor-r4-native/crates/...`), which already contains UORL v8 (Gate 2E's format).

---

## 1. Summary

1. The current native model is a good *integer substrate* (bit-exact GPU = CPU = disk; ternary popcount kernels; 10k tok/s/thread at 1.5m) wrapped around geometry that is **not yet in the gradient path**: `w_rotor` gets no update, the S³ state is never renormalised, the S¹ fibre is discarded in v8, and the SH basis is evaluated at one random-walk point per block. Of Casey's updated-goal elements, only "integer S³ rotor + Hopf base point + L=4 S² harmonics" and "120 H4 experts" are BUILT; none is BUILT+MEASURED as carrying information. Nested S³ / Lie growth, S³ (not S²) harmonics, Kuramoto clock, Cayley–Dickson/SpiralCore attention and Cl(0,6)/icosian weight codes in the native model are DESCRIBED-ONLY or ABSENT.
2. Gate 2E's 6m model reached **2.164 BPB at step 4,000 = 49.2M tokens**, matching 1.5m's 2.160 BPB at **262M tokens**: per token seen, the bigger model was ~5× more sample-efficient *until it destabilised*. "4× params gave no gain" is better read as "the run broke after step 4,000".
3. Three code-level causes explain most of the break (INFERRED from code + log): (a) batches are drawn from a ~2.5M-token window that walks the corpus in order (non-i.i.d. stream), (b) the router trains only the two selected experts' score difference while the balancing bias moves ≤ 4 units per 20 steps inside ±512, (c) hard caps (`max_q10 = 2048`) and ±4 per-element gradient clamps on every block. Rung 3 additionally fails because the sequence mixer is a rank-8, ≤ 88-token-half-life diagonal cache plus a 4-tap conv: it cannot copy from a prompt, and nothing else can either.
4. Proposed target, "R4-H": the same integer substrate, with (i) a **trained, renormalised Lie-algebra rotor** whose generators grow U(1) → SU(2) → Spin(4) = S³×S³ → Spin(6) (Cl(0,6) bivectors), its S¹ fibre used as a per-head **Kuramoto clock**; (ii) a **quaternion-block gated delta-rule memory** (64×64 state per head, keys rotated by the clock = RoPE on S³); (iii) an **exact sparse read** whose score is Casey's Cayley–Dickson form Σ_b |q_b||k_b| f(q̂_b⁻¹k̂_b) with f a learned 9-entry class function on 2I (= a band-limited S³ harmonic filter), trained with entmax/sparsemax + margin loss, served as integer sparsemax; (iv) **600-cell-addressed experts** with a smooth, all-expert-gradient router, grown 2T(24) → 2I(120) → 2I×2I(14,400) by function-preserving splits ("S³ inside S³, a bigger S³ over the top"); (v) **icosian-pair / icosian+gain weight codes** (the one geometry result that matched dense) served as multiplier-free ℤ[φ] lookup-GEMV.
5. Every geometric part ships with its null (frozen / permuted / shuffled copy at equal bytes). The ten G-experiments cost ~25 RTX 4090 GPU-hours in total at the 1.5m–6m scale; they should run before any scale-up.
6. Hard tensions, stated once: < 1 GB cannot hold DeepSeek-V4-Flash-class *knowledge* (284B total / 13B active; ~71× more knowledge capacity), and 10k tok/s on one CPU thread caps *active* weights at ~9M per token on today's kernel. Routes: knowledge in a prime-addressed UOR object store read by the learned exact read; drafter + verifier speculative decoding; product-key ultra-sparse experts; multi-thread/WebGPU for the verifier.

---

## 2. What the evidence says

### 2.1 Gap map for Casey's updated goal (for reconciliation with AI Studio's gap list)

| Element | Status | Evidence |
|---|---|---|
| Integer S³ rotor state (Q1.30 quaternion, integer isqrt) | BUILT-UNMEASURED | VERIFIED `uor-r4-core/src/model.rs:982-1005` (dq = normalise(4096 + w_rotor·x), `s3_states[b] = mul_s3_q30(...)`). No ablation, no gradient. |
| Rotor trained (`w_rotor` gradient) | ABSENT | VERIFIED: CUDA forward reads `w_rotor` (`cuda/uor_r4_gate1.cu:215,263-265`); no backward kernel or optimizer step for it (diagnosis.md §3.2, re-checked at R4@7252cc3). |
| S³ state renormalised | ABSENT | Only the increment dq is normalised (`model.rs:994-1004`); state drifts, |q| 1.01–1.40 by 16k tokens (diagnosis §3.2, L-GEOMETRY re-check). |
| Hopf map S³ → S² | BUILT-UNMEASURED | VERIFIED `uor-r4-core/src/lib.rs:165-191` (north chart only, returns (1,0) at the singular fibre). |
| S¹ fibre used | BUILT then DROPPED | v8 sets `phase_sign = 1` (`model.rs:1036`); fibre only feeds a 2-bit `radial_shell` used by the legacy (non-v8) router. |
| "S³ → S² × S¹" as a product | Mathematically false globally | Principal U(1) bundle, π₁(S³)=0 ≠ π₁(S²×S¹)=ℤ (hopf-data-structure.md §1.2). Code is fine as a one-chart encoding. |
| Spherical harmonics as data structure | BUILT-UNMEASURED (S² only, L=4, 25 values, at one point per block per token) | `model.rs:1013`, `lib.rs:196`. S³ harmonics / Wigner-D / characters χ_ℓ: ABSENT everywhere (ledger-geometry C8). |
| "Structured Lie growth" in SH; nested S³ (S³ inside S³, a bigger S³ over the top) | DESCRIBED-ONLY (Casey's mandate) / ABSENT in code | No growth operator in R4, lexlean-r4, uor-r4 (searched). uor-r4 plan mentions "recurrent state in 2I irrep blocks (Wigner-D)" as intent only (`docs/plans/2026-09-29-path-to-chat.md:112`). |
| Cl(0,6) | BUILT as exact algebra (signed-permutation bivectors, 64-element group, 15 E8 frames) in uor-r4/SpiralCore; in R4-native only a 6-bit counter `cl06_frames` | `model.rs:1008-1009` (frame = counter mod 64, not a Cl(0,6) action); stage1/spiralcore.md MECH-02 (recomputed). |
| Cl(0,6)/icosian weights natively trained | ABSENT in R4-native (weights are ternary bit-planes). Icosian-pair code BUILT+MEASURED in float lab: **1.5148 vs 1.5136 BPB dense**, ~5 bits/weight; never served (G4) | L-GEOMETRY-19 RECHECKED; diagnosis §4.4. |
| Attention via Cayley–Dickson | DESCRIBED / abandoned: CD mixer 8.8487 vs SH 8.4660 at 3.3× cost; `cayley_dickson.rs` not compiled | ledger-geometry L-GEOMETRY-23, L-GEOMETRY-12. |
| Attention via SpiralCore/FBS | BUILT+MEASURED (negative at its config): learned FBS routing lost to frozen random routing 8/8; identity transport lowest loss | spiralcore.md MECH-04/05. Not in R4-native. |
| Kuramoto clock | ABSENT in any model; exists only as a network warm-cache codec cell | uor-r4 `projects/spiralcore/warm-cache/rust/warm-cache-proto/src/replay.rs:30,45`. |
| No softmax at serving | BUILT+MEASURED | Serve = integer argmax (`model.rs:1755-1774`); training loss is float softmax CE on integer logits (`uor_r4_gate1.cu:820-844`), the D97 pattern. |
| Attention over positions (any read of earlier tokens by content) | ABSENT in the native model except (a) rank-8 diagonal gated cache, (b) hard-coded token→next-token hash store (+2048 logit) | `model.rs:1056-1077`; `model.rs:1182-1205,1796`. L-READ-23, L-READ-24. |
| Sparsemax/entmax read | BUILT in the studio TS lane only (`src/engine/reads.ts:40-102`), not in the trained model | VERIFIED. |
| 120 H4 experts, top-2 | BUILT+MEASURED (trains, collapses 120→94 at ~5.7k steps) | v8 learned router `model.rs:453-485`; Gate 2E log. "H4/icosian" is a name: v8 scores are a plain ternary linear map, no 600-cell structure. |
| Bit-exact integer train = serve | BUILT+MEASURED | parity `0x3d4a07c547beadbc`, wick log. |

### 2.2 What the 6m model actually is (VERIFIED arithmetic from `lib.rs:84-96`, `model.rs:66-89`)

- 6m tier: 12 blocks, d = 512, 8 heads × d_head 64, 8 SH modes/head, shared FFN 384, 120 experts × inter 192, readout 512→256→4096. **Total ≈ 295M ternary weights** (experts 283M); **active ≈ 15.3M per token**. File 79.9 MB ≈ 295M × 2 bits + Q8 embeddings. ✓
- 1.5m tier (v7): 8 blocks, d = 512, experts inter 128, ro 192: total ≈ 68M, active ≈ 4.6M.
- So "1.5m → 6m" was ~3.3× active, ~4.3× total, **same width, same sequence-mixer state size (d × 8 per block)**.
- Serving rate: 15.3M × 5,990 tok/s ≈ 92G ternary weight-ops/s/thread; 1.5m: 4.6M × 10.5k ≈ 48G. (INFERRED kernel throughput from VERIFIED numbers.)

### 2.3 Why Gate 2E failed Rung 3 and did not beat 1.5m in BPB (architecture side)

**F0. It did beat it per token, then broke.** Best val NLL 2.786 (2.164 BPB) at step 4,000 × 24 × 512 = **49.2M tokens** (VERIFIED log + arithmetic) vs 1.5m 2.160 BPB after 262M. After step 4,000 val rose to 2.384 (step 5k), 2.487 (6k), ended 2.255.

**F1. Non-i.i.d. data stream (INFERRED, high confidence; training-lens issue but it confounds every architecture comparison).** `fill_batch_from_slice` (`cuda-train/src/gate1.rs:218-243`) places all 24 rows at `cursor + b·(seq+1) + b·104729`, i.e. inside a ~2.5M-token window, and the cursor advances linearly (`gate1.rs:1469-1484`). Train NLL swings 2.49 ↔ 3.85 between consecutive 100-step logs (VERIFIED, e.g. steps 4,800 → 5,400 → 5,700). The free-run samples drift into Arabic, Russian, Vietnamese, LaTeX: consistent with the model tracking whichever corpus segment it is currently walking through. The router collapse at 5.6–5.9k coincides with a high-loss window (train NLL 3.69–3.85).

**F2. Router collapse mechanism (INFERRED from code).** The router gradient touches only the two selected experts, as ±(score₀ − score₁) (`uor_r4_gate1.cu:1299,1310-1336`), so unselected experts never get pulled toward tokens they would serve well. Balancing is a host-side bias: ±4 every 20 steps, clamped ±512 (`gate1.rs:2357-2372`): ≤ 0.2 units/step, 2,560 steps to cross its range, while raw scores `raw·row_scale >> 8` are unnormalised and can exceed the bias range. DeepSeek's aux-loss-free method updates every step on *normalised* (sigmoid) affinities, so bias and score share units ([arXiv 2408.15664](https://arxiv.org/abs/2408.15664v1)). "H4_alive" counts experts with ≥ 1 hit; it hides load skew (should log max-load/mean and entropy).

**F3. Caps pinned = parametrisation mismatch.** `w_conv`, `w_sh_out` hit `max_q10 = 2048` (2.000) by step ~8k (`gate1.rs:2241`; log). In Gate 2D.1 they pinned at 0.5. Raising a cap 4× delayed pinning by ~5k steps. The mixer read `acc_h = Σ_m (q·M)>>12` (`model.rs:1076`) is small (rank-8 state), so the model asks for more gain. Fix is structural (normalise the mixer output, learn a log-scale), not a bigger cap.

**F4. Sequence mixer cannot integrate context.** Per head, 8 scalar keys, each mode an independent gated EMA: a data-dependent *diagonal* forget gate, not a delta rule; half-life ≤ 88 tokens in the slowest head (L-READ-23, re-derived equations match `model.rs:1056-1077`). State per block = d × 8 = 4,096 numbers, identical in 1.5m and 6m. Gated DeltaNet uses d_k × d_v = 128 × 256-class states per head with a projection erase ([arXiv 2412.06464](https://arxiv.org/abs/2412.06464)). Zoology shows recall gaps between efficient models are explained by associative-recall capacity ([arXiv 2312.04927](https://arxiv.org/abs/2312.04927)). Adding experts (FFN capacity) cannot fix a context bottleneck: this is the best architectural explanation for "more params, same BPB".

**F5. Rung 3 specifics.** Every greedy reply starts " Question:" then off-prompt script. Contributing: (a) ~205 "Assistant:" tags per 262k tokens (data), (b) no prompt-copy mechanism (F4), (c) the hash store adds +2048 to the token that last followed the current token for the same speaker (`model.rs:1796`; key = token id + speaker, `model.rs:922-924,1184-1203`), which can lock greedy decoding into loops (`\boxed{\text{or}\quad\text{or}…`). INFERRED; cheap test: Rung 3 with store off.

**F6. Geometry is a random feature.** With `w_rotor` frozen and |q| drifting, `k_m = clamp(w_sh_k·Y(π(q_t))>>19 + k_proj)` (`model.rs:1029-1040`) adds a fixed random, slowly drifting basis to the keys: a positional hash at best.

**F7. Gradient surrogate distortions.** Per-element clamps to ±4 on `d_carrier` at every block (`uor_r4_gate1.cu:1474`), on `dhmem`, `d_q/d_k`; conv path gradient arbitrarily halved (`d_from_conv * 0.5f`, same line); backward uses `0.25·wout` scaling vs forward shifts. With 12 blocks these truncations compound (INFERRED): depth stops helping.

**F8. Residual stream renormalised every sublayer.** v5+ uses `base_c = normed` (`model.rs:1134,1171`), deltas clamped ±512 (`model.rs:966`). This is a crude nGPT (hypersphere residual) without nGPT's learned interpolation rates ([arXiv 2410.01131](https://arxiv.org/abs/2410.01131)). Fine in spirit; needs learnable step sizes instead of clamps.

**F9. Readout bottleneck.** 512 → 256 ternary → INT4 3-plane (15 levels) → 4,096 ternary rows. A narrow low-precision bottleneck limits logit rank (softmax bottleneck class); untested.

---

## 3. Hard constraints and bounds (arithmetic shown)

**C1. Throughput vs active weights (CPU, one thread).** Measured kernel ≈ 48–92G ternary weight-ops/s/thread (§2.2). At 10,000 tok/s: active ≤ 9.2M weights/token (≈ 2.3 MB at 2 bits). DeepSeek-V4-Flash activates **13B of 284B** (256 experts, 6 routed + 1 shared; [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/); [NVIDIA model card](https://build.nvidia.com/deepseek-ai/deepseek-v4-flash/modelcard)): 13B / 9.2M ≈ **1,400× too many** for one thread at 10k tok/s. Route (§4): a ≤ 9M-active drafter carries the 10k tok/s single-thread budget; a larger verifier checks γ drafted tokens per weight pass (one weight read verifies γ tokens) on 16–32 threads (measured 14–14.5× scaling, VERIFIED) or WebGPU.

**C2. Storage vs knowledge (< 1 GB).** 1 GB = 8×10⁹ bits. Knowledge capacity ≈ 2 bits/parameter, and quantised models keep ≈ 2 bits/param down to int4 ([arXiv 2404.05405](https://arxiv.org/abs/2404.05405)), so a 1 GB package stores ≤ ~8×10⁹ bits of facts at best. DeepSeek-V4-Flash: 284B × 2 = 5.7×10¹¹ bits, **~71× more**. Route: the 1 GB package is a reasoning/language core; long-tail knowledge lives in a prime-addressed UOR object store (exact content addressing already measured: 80/80 with true address, diagnosis §4.1), streamed into OPFS on demand, and read by the trained exact read (§4.3). Capability target per [AA Intelligence Index v4.3.2 total 34.3](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/); MMLU/GPQA not on that page (other lenses).

**C3. Bits per weight at 1 GB.** ternary 1.58–2 bits → ≤ 4–5B weights; icosian single + gain ≈ 2–2.5 bits → 3.2–4B; icosian pair ≈ 5 bits → 1.6B. So the package mixes codes: pair codes only on attention/readout/router (≤ 10% of weights), ternary or icosian+gain on experts.

**C4. Exactness vs forgetting in ℤ[φ].** Any decay 0<|λ|<1 in ℤ[φ] grows coefficients by ~0.694 bits/step (L-GEOMETRY-17). So decaying states (memory, rotor-with-damping) must be rounded fixed-point each step; only pure group lanes (products of units) stay exact. Design: exact ℤ[φ] arithmetic for weights × activations within one step; rounded fixed point for recurrent state.

**C5. Non-associativity.** Octonion/Cayley–Dickson products beyond ℍ are non-associative; table composition of transports breaks (L-GEOMETRY-23). Use CD algebras for *scoring* (Re(a·b̄) = ⟨a,b⟩ holds in all CD algebras), not for composing state.

**C6. Gradient at selection.** Hard top-1/argmax has zero derivative almost everywhere; sparsemax/entmax give gradient only inside the support (diagnosis §3.1, Prop 5.1). Every learned address needs a full-support or margin signal in training.

**C7. Training compute (4090).** Current trainer: ~16.5k tok/s at 6m (VERIFIED). 49M tokens ≈ 50 min. 10B tokens at 6m ≈ 7 days; a 50M-active model is ~3× slower per token (INFERRED) → ~3 weeks per 10B tokens on one 4090; an 8×H100 node is roughly 15–25× a 4090 for this kind of kernel (INFERRED, depends on porting).

---

## 4. Recommended work

### 4.1 Target architecture "R4-H" (equations)

Notation: carrier x ∈ ℝ^d, d = 4B, split into quaternion blocks x_b = r_b u_b (gain r_b ≥ 0, shape u_b ∈ S³). Train in float (or integer-shadow as now) with QAT in the serving arithmetic; serve integer, bit-exact.

**(A) Weight code: icosian gain–shape, multiplier-free.** Every linear map is a quaternion-block matrix W = [w_ij], w_ij ∈ ℍ (4× fewer free parameters than a real d×d map for the same width, as in quaternion networks, [arXiv 1806.04418](https://arxiv.org/abs/1806.04418)). Code: w_ij = g_ij·ι_ij (ι ∈ 2I, g on a 2–3 bit log grid) ≈ 9–10 bits per quaternion ≈ 2.4 bits/weight; or the residual pair w = g·(ι₁ + 2^{−m} ι₂) ≈ 19–20 bits/quaternion (dense-quality, L-GEOMETRY-19). Product y_i = Σ_j w_ij ⊗ x_j. Since ι has coordinates in ½{0, ±1, ±φ, ±φ⁻¹}, ι ⊗ x_j = ½(A + Bφ) with A, B integer signed sums of the 4 components of x_j: **adds only, kept as a ℤ[φ] pair** and collapsed to fixed point once per output (multiply by φ in Q-format, or (a + bφ) → a + (b ≪ k)·φ_Q). Serving as a lookup-GEMV: per input block precompute the 120 products (or the 24 of 2T plus 5 coset reps), then each weight is one gather + 4 adds: the same op count per weight as today's ternary popcount path, with a richer codebook. QAT = STE through nearest-2I snap (equivariant: snap(gx) = g·snap(x)). Compare against ternary, E8 lattice codes (QuIP#, [arXiv 2402.04396](https://arxiv.org/abs/2402.04396)) and BitNet b1.58 ([arXiv 2504.12285](https://arxiv.org/abs/2504.12285)) at equal bits (G4/G9/G10).

**(B) Trained Lie-algebra rotor with Kuramoto clock (the Hopf part, made trainable).** Per head h, a state R_t^h in a Lie group G_ℓ, driven by the token:

ω_t = W_ω x_t ∈ 𝔤_ℓ, R_t = R_{t−1} · exp(ω_t + Ω_h J₀), then renormalise.

- Stage ℓ=1, G = U(1): ω scalar; R_t = e^{iθ_t}. With intrinsic frequency Ω_h and weak coupling K this is a **Kuramoto oscillator bank**: θ_t^h = θ_{t−1}^h + Ω_h + K Σ_{h'} a_{hh'} sin(θ_{t−1}^{h'} − θ_{t−1}^h) + ω_t^h. Learned Ω_h at geometric spacing reproduces RoPE-style multi-frequency position; input drive makes it content-dependent; coupling lets heads phase-lock on structure (AKOrN shows Kuramoto units trained by backprop bind features, [arXiv 2410.13821](https://arxiv.org/abs/2410.13821v2)). The "extra bit for free": the quadrant of θ (2 bits/head) is available at no cost as a sign/shell feature, exactly the `radial_shell` R4 already computes.
- Stage ℓ=2, G = SU(2) = S³: ω ∈ ℝ³ (su(2)), exp(ω) = (cos|ω|, sin|ω|·ω̂) (half-angle convention absorbed). Hopf-decompose R_t: base π(R_t) ∈ S² is the slow content state ("what"), fibre phase ψ_t ∈ S¹ is the head's clock ("when"). Stage 1's oscillator *is* the fibre of stage 2 (function-preserving growth: initialise the two new generators at 0).
- Stage ℓ=3, G = Spin(4) = SU(2)×SU(2): action x_b ↦ a x_b b̄ on each quaternion block: **"a bigger S³ over the top"**, i.e. the second S³ factor (6 generators).
- Stage ℓ=4, G = Spin(6) ≅ SU(4), generated by the 15 Cl(0,6) bivectors B_ij acting on 8-D blocks. Because B_ij² = −I, **exp(θB_ij) = cos θ·I + sin θ·B_ij exactly**, and B_ij is a signed permutation (spiralcore MECH-02). Serve R as an ordered product of 15 such factors: each is a signed-permutation add scaled by LUT cos/sin (or CORDIC shift-add): integer, multiplier-light, exactly invertible (B³ = B⁻¹).

Training: R_t is a unitary recurrence (gradient norms preserved; cf. LRU, [arXiv 2303.06349](https://www.arxiv.org/abs/2303.06349)), BPTT through quaternion products is smooth. Serving: angle quantised to 2⁻¹² turns, integer isqrt renormalisation every step (fixes the drift), bit-exact to the training forward if QAT uses the same rounding.

Use of the rotor: (i) **rotate keys and queries by the head's state** (RoPE generalised to S³/Spin(4), as LieRE does for rotation groups, [arXiv 2406.10322](https://arxiv.org/abs/2406.10322v5)): k̃_s = R_s k_s R̄_s, q̃_t = R_t q_t R̄_t, so q̃_t·k̃_s depends on R_t⁻¹R_s: relative position *and* relative state; (ii) the **S³ harmonic features** of R_t (Wigner-D entries D^j_{mm'}(R_t), j ≤ 2: 1+4+9 = 14 values, or characters) replace the 25 S² harmonics as gating features.

**(C) Sequence memory: quaternion gated delta rule (replaces the rank-8 diagonal cache).** Per head, keys/queries k̃_t, q̃_t ∈ ℝ^{d_k}, L2-normalised, values v_t ∈ ℝ^{d_v}, gates α_t ∈ (0,1), β_t ∈ (0,1):

S_t = α_t S_{t−1} (I − β_t k̃_t k̃_tᵀ) + β_t v_t k̃_tᵀ, o_t = S_t q̃_t.

With d_k = d_v = 64 the state is 4,096 per head (8× the current 8 × 64 = 512 per head, and key dimension 64 instead of 8 scalar modes), and ‖I − βkkᵀ‖ ≤ 1 for β ∈ [0,2] with ‖k‖ = 1, so the integer state is bounded without clamps (Gated DeltaNet, [arXiv 2412.06464](https://arxiv.org/abs/2412.06464); RWKV-7's generalised delta rule, [arXiv 2503.14456](https://arxiv.org/abs/2503.14456)). Training is chunk-parallel (WY form), no softmax, no exp at serving (α, β via LUT of sigmoid). Cost per token per head 2·d_k·d_v ≈ 8k integer MACs, independent of context length. Integer serving: S in int16 Q12 with stochastic-free deterministic rounding, bit-exact to QAT. Note for Casey: this is a small state matvec on activations, not a dense weight matmul; if even that is unwanted, snap k̃ to 600-cell blocks so kkᵀ products become Cayley-table reads (variant C′, tested only after C works).

**(D) Exact sparse read: Cayley–Dickson / 600-cell class-table attention, trainable.** For long context and facts (KV cache or UOR object store), score per candidate j:

s_tj = Σ_b |q_b| |k_jb| · f_h( class( q̂_b⁻¹ k̂_jb ) ),

with q̂, k̂ snapped to 2I, f_h a learned 9-entry table per head. Re(q̄k) is the Cayley–Dickson inner product in every CD algebra; the plain dot product is the ℓ=1 character; a learned f is a **band-limited harmonic filter on S³** (9 characters χ₀…χ₈ ↔ 9 classes, full rank, hopf-data-structure §1.5). Candidates come from an exact address (2I index of the leading blocks ↔ primes; product = composite; gcd = shared prefix: the prime-router role). Weights: α-entmax (α = 1.5) or sparsemax in training ([arXiv 1905.05702](https://arxiv.org/abs/1905.05702v1)), plus a **margin loss** max(0, γ − s_t,pos + s_t,neg) over sampled negatives and a short softmax-teacher distillation warm-up (G7), so the address gets gradient outside the support. Serve: integer sparsemax (already written in `src/engine/reads.ts:47-102`) or top-k. 8-D variant: E8 frames from the 15 Cl(0,6) orbits (16-way cross-polytope per frame, 4 bits) as octonion-block codes.

**(E) 600-cell experts, smooth router, grown by group refinement.** Router quaternion r_t = normalise(W_r x_t) ∈ S³; expert e sits at icosian ι_e; affinity a_e = σ(g_r · f_R(class(ι_e⁻¹ r_t)) + u_e·x_t) with f_R a learned class function (smooth in r_t, so **all 120 experts get gradient**), top-k on a_e + b_e, gate weights a_e/Σ_selected a. Bias b_e updated every step: b_e ← b_e + γ·sign(mean_load − load_e), γ = 10⁻³ in affinity units (aux-loss-free, [arXiv 2408.15664](https://arxiv.org/abs/2408.15664v1)), plus a 10⁻⁴ sequence-level balance loss. Control G5: same router with ι_e permuted.

**Structured Lie growth / nested S³ (Casey's "S³ inside S³, bigger S³ over the top"), concretely, as function-preserving progressive training:**
1. *Group-chain growth of experts and codebooks.* Q8 (8) ⊂ 2T (24) ⊂ 2I (120) is a subgroup chain (note 2O ⊄ 2I, so the ladder is 2T → 2I, index 5). Train 24 experts at 2T; split each into its 5 cosets of 2T in 2I → 120 experts initialised as copies + small noise (sparse upcycling, [arXiv 2212.05055](https://arxiv.org/abs/2212.05055)); weight codebooks likewise refine 2T → 2I (every 2T codeword is exactly a 2I codeword, so the step is lossless).
2. *Product (nested) addressing.* Level-2 address = (ι₁, ι₂) ∈ 2I × 2I = 14,400 experts; level 3 = 1.73M. Select by product keys: top-k over 120 for each sub-quaternion, then top-k of the k² pairs (PKM/PEER, [arXiv 2407.04153](https://arxiv.org/abs/2407.04153v1)). This is S³ inside S³: the coarse icosian picks a cell, the fine one a point within it. Each icosian index ↔ a prime, an address ↔ a product, gcd ↔ shared coarse cell (UOR content addressing).
3. *SH degree growth.* Class-function filters f_h, f_R start at ℓ ≤ 1 (= dot product), new characters χ₂…χ₈ unfrozen with zero-initialised coefficients at milestones; Wigner-D gating features grow j = 0 → ½ → 1 → 2.
4. *Lie-algebra growth of the rotor* U(1) → SU(2) → Spin(4) → Spin(6), zero-init new generators (§B).
5. *Width/depth growth* by function-preserving operators (Masked Structural Growth, [arXiv 2305.02869](https://arxiv.org/abs/2305.02869)); quaternion blocks make width growth natural (add blocks with zero output projections).

**(F) Residual and readout.** Hypersphere residual with learned per-channel step sizes (nGPT form h ← Norm(h + α ⊙ (Norm(f(h)) − h)), α in log space, no hard caps); mixer and memory outputs RMS-normalised before the step. Readout: tie to embeddings, ro_dim ≥ d, rows coded icosian+gain, 2-stage argmax (cluster then rows).

### 4.2 Phases with milestones (track progress and trigger path decisions; none blocks the march)

**Phase 0: make comparisons trustworthy (1–2 engineer-days, ~3 GPU-h).**
- M0.1 Global random offsets for every batch row (shuffle over all 747M tokens). Measure: 6m, 4,000 steps, val BPB on the 2M clean_direct slice, RTX 4090; train-NLL step-to-step SD should fall by > 2× vs Gate 2E (from swings of ~1.3 nats). If 6m then keeps improving past step 4,000 → F1 confirmed.
- M0.2 KN5 baseline (G6) on the same 262M tokens / val slice (CPU, ~1 h). Bar to beat for every later run.
- M0.3 Router logging: max-load/mean, routing entropy, dead-expert count per block.
- M0.4 Rung 3 with store off on the Gate 2E checkpoint (minutes).

**Phase 1: which geometric component carries information (≈ 20 GPU-h on one 4090, 1.5m–6m, 4,000 steps = 49M tokens each, ~0.5–1 h/arm, 2 seeds).** Order chosen so cheap and decisive go first:
1. G8 memory ablation (hmem off / conv off / both) + MQAR recall at 64–512 tokens, 8–64 pairs. (3 arms, 3 h)
2. G3 trained + renormalised rotor vs frozen vs permuted-rows vs no-SH (4 arms, 4 h). Requires a backward through Hopf → SH → keys (≈ 2–3 engineer-days).
3. G1 kept fibre: fibre phase used vs discarded vs permuted (3 arms, 3 h).
4. G5 shuffled-S³ control on the router/key path (1 arm, 1 h).
5. Router fix: smooth sigmoid router + per-step bias vs current vs fixed random partition (3 arms, 3 h). Milestone: dead experts ≤ 2/120 through 20k steps; no val regression > 0.02 BPB.
6. Memory capacity: current rank-8 cache vs quaternion gated delta rule (d_k = 64) (2 arms, 3 h + ~5 engineer-days for the chunked kernel + integer serve path). Milestone: MQAR ≥ 90% at 256 tokens / 32 pairs; clean_direct BPB ≤ 2.0 at 49M tokens.
7. G7 exact read with entmax + margin vs hard top-1 (2 arms on MQAR + told-fact recall, 2 h).
8. G2 class-table score (learned f) vs plain dot vs fixed cos θ table, inside the read (3 arms, 2 h).

Each component's milestone: beats its own frozen/permuted copy by ≥ 2× the seed-to-seed SD (measured, not assumed) at equal bytes and equal tokens. A component that ties its null is kept as a cheap positional/feature hash only if it costs < 2% of step time; otherwise it moves to the "parked, re-test at 10× scale" list (not deleted).

**Phase 2: weight code (≈ 8 GPU-h + G4 kernel 3–5 engineer-days).** G4/G9/G10 at 1.5m QAT, equal bits: ternary vs icosian+gain (2.4 b) vs icosian pair (5 b) vs E8 lattice (2 b, correct decoder). Milestones: BPB gap to the float/dense arm ≤ 0.01 at ≤ 2.5 bits/weight; served CPU tok/s within 1.3× of ternary at equal active weights (Ryzen 9950X, 1 thread); bit-exact parity.

**Phase 3: growth (≈ 10 GPU-h).** 2T(24) → 2I(120) expert split at step 2,000 vs 120 from scratch at equal total tokens; SH degree growth vs full-degree from step 0; rotor U(1) → SU(2) → Spin(4). Milestone: growth arm ≤ scratch arm BPB at equal tokens with ≥ 20% fewer GPU-hours to reach it.

**Phase 4: first conversational R4-H (≈ 1–2 weeks on one 4090, or ~1 day on 8×H100).** ~25M active / ~600M total (d = 768, 16 blocks, 120 experts × inter 256, 2 shared), icosian/ternary mixed, 5–10B shuffled tokens with an assistant-format mixture fixed by the data lens. Milestones: val BPB ≤ KN5 − 0.5; MQAR ≥ 95%; sealed QA panel (Rung 3, ≥ 100 prompts, blind) ≥ 30% correct short answers; CPU 1-thread ≥ 4k tok/s; parity exact.

**Phase 5: scale to the 1 GB package (§4.3).**

### 4.3 Scaling from 6M-active to the target

| Model | Active / token | Total | Bytes (mixed 2–2.5 b) | Experts | Role / tok/s target |
|---|---|---|---|---|---|
| Now (6m) | 15.3M | 295M | 80 MB | 12×120, top-2 | 6k tok/s 1T (VERIFIED) |
| Drafter D | ≤ 9M | ~300M | ~80 MB | 120, top-1 + shared | ≥ 10k tok/s, 1 thread (C1) |
| Phase 4 | ~25M | ~600M | ~170 MB | 120, top-2 | 4k 1T / 50k 32T |
| Verifier V1 | ~150M | ~3B | ~0.8 GB | 2I×2I = 14,400 tiny experts, top-16 product-key | γ = 8 drafts verified per pass |
| Package | D + V1 + embeddings + tokenizer | ~3.3B | **< 1 GB** | | effective ≥ 10k tok/s if acceptance ≥ 5/8 and V1 on 16–32 threads or WebGPU (INFERRED) |
| Knowledge | read by (D) | unbounded | UOR object store, streamed | prime addresses | outside the 1 GB |

Why sparse experts make this feasible: total parameters (knowledge, skills) scale with the number of experts at near-constant active cost; product-key addressing over 2I×2I keeps routing at 2×120 scores + k² merge per token instead of 14,400. PEER reports a better compute-performance frontier with very many tiny experts ([arXiv 2407.04153](https://arxiv.org/abs/2407.04153v1)); DeepSeek-V4-Flash runs at 4.6% active. R4-H V1 at 150M/3B is 5% active. Verifier arithmetic (INFERRED): 150M active × (1 pass / 5 accepted tokens) = 30M weight-ops per accepted token ≈ 3× the 1-thread budget, so V1 needs ≥ 4 threads, or WebGPU, to keep 10k tok/s; the measured 14× scaling at 32 threads covers it on desktop CPUs.

Training cost to Phase 5 (INFERRED): V1 at ~150M active needs ~50–100B tokens (MoE models train well past 20 tok/active-param); at ~1.5–3k tok/s per 4090 that is impractical on one card (≈ 1–2 years); on 64 H100s for ~2–4 weeks it is ordinary. The plan should budget rented compute for Phase 5 only after Phase 1–4 milestones show the per-token efficiency curve.

---

## 5. Decision points

1. **M0.1 (shuffle) result.** If 6m keeps improving past step 4,000 and beats 1.5m by > 0.1 BPB at equal tokens → scaling works; proceed. If not → the bottleneck is the mixer (F4): prioritise item 6 of Phase 1 before any size increase.
2. **G3/G1/G5.** Trained rotor beats frozen/permuted → keep S³ in the key path and continue the Lie-growth ladder. Ties → keep the rotor only as the clock/positional code (stage U(1)/SU(2)), drop Spin(6) from the forward, keep Cl(0,6) as the 8-D weight/E8 frame code.
3. **Gated delta memory vs rank-8 cache.** If delta rule wins MQAR by > 30 points (expected from literature) → it becomes the default mixer; the SH/S³ parts then enter as key rotation and gating features, which is where G3 is re-run.
4. **G7.** If entmax + margin learns addresses (MQAR ≥ 90%, told-fact recall ≥ 80%) → the prime-router knowledge offload (C2 route) is viable; if not → keep a full-support teacher (Tsallis-16 / softmax) in training permanently with integer sparsemax at serving (D97 pattern).
5. **Weight code contest.** Icosian+gain within 0.01 BPB of dense at ≤ 2.5 bits and served at ≤ 1.3× ternary cost → icosian becomes the package format (Casey's "Cl(0,6)/S³ weights natively trained" realised); otherwise ternary experts + icosian pair for attention/readout only.
6. **Growth.** If 2T → 2I splitting saves ≥ 20% GPU-hours → all scale-ups proceed by growth (24 → 120 → 14,400 experts).

---

## 6. Top risks and the cheapest early test

| Risk | Cheapest test |
|---|---|
| Data order, not architecture, caused Gate 2E's regression; architecture work misattributed | M0.1 shuffle rerun, 1 GPU-h |
| Geometry still a random feature after training (absorbed by learned projections) | G3/G5/G1 with permuted/frozen nulls, ~8 GPU-h |
| Router collapse recurs at larger expert counts | Smooth router + per-step bias, 20k-step run with load CV logged, 4 GPU-h |
| Delta-rule integer serving drifts from training (state rounding) | Bit-exact parity test of S_t over 16k tokens, CPU, < 1 h |
| Hard reads still get no gradient | G7 on MQAR, 2 GPU-h |
| Icosian LUT-GEMV slower than ternary popcount on CPU/WASM | G4 microbenchmark on 9950X and Chrome WASM SIMD, 1 engineer-day, no GPU |
| Spin(6) rotor too slow (15 factors/8-block/token) | Microbenchmark vs SU(2) rotor; grow only if G3 shows value |
| 1 GB package can't carry enough knowledge | Closed-book vs object-store-open-book QA on the Phase 4 model |
| Speculative acceptance too low with a 9M drafter | Measure acceptance of D vs Phase 4 model on held-out chat, CPU, hours |

---

## 7. Expected disagreements with other lenses

- **Training/data:** I attribute much of Gate 2E's post-4k regression to the sequential cursor (F1); the data lens may emphasise assistant-turn scarcity. Both are needed; F1 should be fixed first because it confounds every A/B.
- **Kernels/speed:** they may resist the gated-delta state matvec (8k MACs/head/token) and Spin(6) rotors as threats to 10k tok/s. My answer: the drafter keeps today's cheap mixer; the richer mixer lives in the verifier where cost is amortised by γ.
- **Measurement/risk:** they may want each geometric component killed if it ties its null. I recommend "park and re-test at 10× scale" for cheap components, kill only on cost.
- **UOR/prime router:** I place primes at the *addressing* layer (expert/product keys, object store), not inside arithmetic of the forward; they may want prime structure in the forward.
- **Studio/product:** the package (§4.3) is two models (drafter + verifier) plus a streamed store; the studio loader must support that, and UORL v7/v8 first.
- **Casey vs literature:** the gated delta rule and entmax come from outside work; I present them as the trainable bodies into which the S³ clock, class-table scores and icosian codes are inserted, not as replacements for the geometry.

---

## 8. Open questions for Casey (max 5)

1. "Structured Lie growth": is the ladder U(1) → SU(2) → Spin(4) → Spin(6) (Cl(0,6) bivectors), with experts 2T → 2I → 2I×2I, what you meant, or did you have a specific SH-degree growth schedule (L = 1 → 2 → 4 → 8) in mind?
2. Is a small per-head state matvec on *activations* (gated delta memory, O(d_k·d_v) per token, independent of context) acceptable under "no matmul", if weights stay icosian/ternary lookup?
3. Is a two-model package (fast drafter + larger verifier, both native R4) acceptable as the way to keep 10k tok/s single-thread while raising capability?
4. Can long-tail knowledge live outside the < 1 GB package in a prime-addressed UOR object store that the browser streams on demand, or must the 1 GB file be fully self-contained?
5. May training keep a full-support teacher signal (entmax/Tsallis or softmax CE, already used in the loss today) while serving stays integer sparsemax/argmax?

Sources (external): [DeepSeek-V4-Flash, Raschka](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/) · [NVIDIA card](https://build.nvidia.com/deepseek-ai/deepseek-v4-flash/modelcard) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [RWKV-7](https://arxiv.org/abs/2503.14456) · [LRU](https://www.arxiv.org/abs/2303.06349) · [AKOrN](https://arxiv.org/abs/2410.13821v2) · [LieRE](https://arxiv.org/abs/2406.10322v5) · [nGPT](https://arxiv.org/abs/2410.01131) · [entmax](https://arxiv.org/abs/1905.05702v1) · [Aux-loss-free MoE](https://arxiv.org/abs/2408.15664v1) · [PEER](https://arxiv.org/abs/2407.04153v1) · [Sparse Upcycling](https://arxiv.org/abs/2212.05055) · [MSG growth](https://arxiv.org/abs/2305.02869) · [Quaternion RNN](https://arxiv.org/abs/1806.04418) · [QuIP#](https://arxiv.org/abs/2402.04396) · [BitNet b1.58 2B4T](https://arxiv.org/abs/2504.12285) · [MatMul-free LM](https://arxiv.org/abs/2406.02528) · [Zoology/MQAR](https://arxiv.org/abs/2312.04927) · [Knowledge capacity](https://arxiv.org/abs/2404.05405) · [GATr](https://arxiv.org/abs/2305.18415v3).
