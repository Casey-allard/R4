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

## Seven Non-Negotiable Engineering Rules (UORL v9+)

1. **No Name-Laundering:** Every named mathematical primitive (`Cl+(0,6)`, Nested $S^3$ Hopf, $L=4$ Spherical Harmonics, Kuramoto Clock, Epanechnikov Sparsemax, Structured Lie Growth) must execute its genuine mathematical equations and pass algebraic-law unit tests.
2. **Mandatory Numerical `gradcheck`:** Every custom backward kernel must pass finite-difference numerical gradient verification (`cos_sim >= 0.98`, zero sign flips) on a small reference model before any GPU training run.
3. **Mandatory Pure-Neural Recall & Overfit-32 Gate (External Store OFF):** Before training on any large corpus, the pure neural + SH + $Cl(0,6)$ + Kuramoto + Sparsemax model (with any external hash-table lookup disabled) must pass both pure-neural associative recall and a 32-pair English Q&A overfit test.
4. **Zero `exp()`, Zero Softmax, Zero Dense Float MatMul on Serving Hot Path:** Attention uses Exact Integer Epanechnikov Sparsemax (`w_j = max(0, z_j - tau)`, exact Q15 sum = 32768); linear projections use 2-bit bit-plane popcount (`i8x16.popcnt` / `count_ones()`); holonomy uses zero-multiply $Cl^+(0,6)$ signed-axis permutations; Kuramoto uses 256-entry integer `COS256`/`SIN256` LUTs.
5. **Single-Package Bit-Exact Train == Serve == Browser WASM SIMD128:** Every `.uor-lut` UORL v9 package embeds its tokenizer + self-identity manifest so a single HuggingFace download boots immediately in browser at >10,000 tok/s with bit-exact parity checksum matching GPU & CPU.
6. **Turn-Aligned Clean Data & Per-Eval Live QA Probes:** Training batches align to turn boundaries with script/length hygiene, and every eval checkpoint prints live Q&A generations so regressions are caught in minutes rather than hours.
7. **Honest Benchmark Attribution:** Browser tok/s benchmarks must run on the actual loaded `.uor-lut` WASM SIMD128 engine—never substituting synthetic benchmarks or external lookup tables for neural capability.
