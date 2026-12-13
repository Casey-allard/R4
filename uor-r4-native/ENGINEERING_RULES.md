# UOR-R4 Native Engineering & Epistemic Rules (Post-Gate 2E Remediation)

## Root Cause Audit: What Went Wrong in v14–v19 (Gate 2B → 2E)

1. **Name-Laundering / Architecture Drift**
   - `cl06_frames[b]` in `uor-r4-core` was reduced to a dummy 6-bit counter instead of the real 64-element Fano-octonion `Cl+(0,6)` group table (`COMPOSE`, `INVERSE`, 15 bivectors).
   - `s3_states[b]` was a single flat quaternion per block with no nested $S^3$ hierarchy (`micro -> meso -> macro`), and v8 dropped `radial_shell` from routing entirely.
   - `uor-r4-native` had **no Epanechnikov Sparsemax** (dropped in favor of linear delta-rule EMA in forward and float Softmax CE in training), **no Kuramoto phase-locked clock**, and **no Structured Lie Growth** ($L=1 \to L=2 \to L=4$).
   - `UorlV2Model` stored >99% of weights as flat 2-bit ternary matrices rather than native spherical-harmonic spectral / Lie-algebraic operators.
   - Rung 1 ("100% recall across 4,096 tokens") was satisfied exclusively by an external exact token-pair ring buffer (`ExactCliffordObjectStore`) adding `+2048` directly to output logits. Pure neural/SH recall with `store=OFF` was **0%**.

2. **Unverified Hand-Written CUDA Backward Pass**
   - Forward GPU==CPU parity was verified bit-for-bit, creating false confidence, while `uor_r4_gate1.cu` backward kernels used arbitrary ad-hoc damping constants (`* 0.25f`, `* 0.5f`), omitted saturation Jacobians on clamped `conv_out`/`mix_out` (causing `w_conv` and `w_sh_out` to pin to whatever ceiling was configured), and used an approximate router gradient whose `±4/20-step` bias lost control against `w_gate` scale `512` at step 4,000–5,700 (`H4_alive` collapsed `119.2 -> 94.0/120`).

3. **Corpus & Windowing Mismatch**
   - `extract_clean_qa_turns` had zero language/script or turn-length filtering. D87 multilingual (Arabic/Russian/Vietnamese) + LaTeX dumps (~1,279 tok/turn) flooded a tiny `4,096`-token vocab.
   - `fill_batch_from_slice` sliced arbitrary mid-stream 512-token chunks and zeroed recurrent state at `t=0`, so most training windows started mid-answer without a `User:` prompt.

4. **Browser & Serving Lag**
   - `src/engine/uorLutLoader.ts` only parsed UORL v2–v6 (broken on v7/v8), executed slow scalar JS + `BigInt` loops instead of compiled WASM SIMD128 (`i8x16.popcnt`), required manual dual-file upload (`.uor-lut` + `tokenizer.json`), had no HuggingFace streaming download or IndexedDB cache, and was not wired into Studio Chat.

---

## Current Implementation Status (Built vs. Planned — Verified 13 Dec 2026)

- **UORL v9 (`v9.rs` / `uorLutWasmEngine.ts`)**: Forward pass **only**. There is **no CUDA trainer for v9 yet**, its current linear projections are still 2-bit bit-planes (`TernaryBitPlaneMatrix`), and **none of v9 has been trained**.
- **UORL v8 (`uor_r4_gate1.cu`)**: Trained on `wick`, bit-exact GPU == CPU == disk serving, currently undergoing training-loop diagnostics (`WO-01`).
- **UORL v10 / Hopf Weight Code (`WO-05`)**: Planned target projection format replacing 2-bit bit-planes with the Hopf $S^3 \to S^2 \times S^1$ weight code before v9/v10 training starts.

---

## Seven Non-Negotiable Engineering Rules (UORL v9+ / v10)

1. **No Name-Laundering:** Every named mathematical primitive (`Cl+(0,6)`, Nested $S^3$ Hopf, $L=4$ Spherical Harmonics, Kuramoto Clock, Epanechnikov Sparsemax, Structured Lie Growth) must execute its genuine mathematical equations, receive gradient in training, pass algebraic-law unit tests, and carry an ablation null.
2. **Mandatory Numerical `gradcheck`:** Every custom backward kernel must pass finite-difference numerical gradient verification (`cos_sim >= 0.995`, zero sign flips) on the CUDA path before any GPU training run; every clamp/cap must log its saturation share.
3. **Mandatory Pure-Neural Recall & Overfit-32 Gate (External Store OFF):** Before training on any large corpus, the pure neural + SH + $Cl(0,6)$ + Kuramoto + Sparsemax model (with any external hash-table lookup disabled) must pass both pure-neural associative recall and a 32-pair English Q&A overfit test.
4. **Zero `exp()`, Zero Softmax, Zero Dense Float MatMul on Serving Hot Path — Hopf $S^3 \to S^2 \times S^1$ Weight Code (Amended 13 Dec 2026):** Linear projections use the **Hopf $S^3 \to S^2 \times S^1$ weight code** — each 4 weights = unit quaternion on $S^3$ stored as a base point on $S^2$ from the $2I$ orbit (30 icosidodecahedron vertices), a fibre phase on $S^1$ (4 phases, $90^\circ$ apart), and a log-scale gain (with a two-level residual on sensitive layers), served via add-only $\mathbb{Z}[\varphi]$ lookup tables — **not** 2-bit bit-plane popcount. Attention uses Exact Integer Epanechnikov Sparsemax (`w_j = max(0, z_j - tau)`, exact Q15 sum = 32768); holonomy uses zero-multiply $Cl^+(0,6)$ signed-axis permutations; Kuramoto uses 256-entry integer `COS256`/`SIN256` LUTs.
5. **Single-Package Bit-Exact Train == Serve == Browser Contract Test:** Every `.uor-lut` package embeds its tokenizer, chat template, and stop rule inside a SHA-256 verified manifest, and must pass the automated contract test confirming Studio greedy replies match the trainer character-for-character and browser BPE encoding matches the val token stream byte-for-byte.
6. **Turn-Aligned Clean Data & Signed Receipts:** Training batches align to turn boundaries with script/length hygiene, and every eval checkpoint writes a signed JSON receipt with KN5 and matched-transformer baselines printed beside R4.
7. **Honest Benchmark Attribution:** Browser `tok/s` benchmarks must run on real trained `.uor-lut` weights with threads, context length, and hardware stated—never substituting synthetic loops, random weights, or hard-coded labels for measured performance.
