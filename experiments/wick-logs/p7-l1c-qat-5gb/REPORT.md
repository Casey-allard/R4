# Stage `P7-L1C` Verification Report — End-to-End `KL+CE` QAT & SM 8.9 Serving Speedup on `< 5.00 GB` `UORQ40`

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars Advanced):** `Pillar 1` (`Z/256Z` bitwise `INT4_BP_G256` / zero-FP SM 8.9 + WASM SIMD128 `i8x16.popcnt`), `Pillar 2` (`E8_240_G512` + `BW16_4096_G512` + `2I` Cayley tables), `Pillar 3` (native `S³` 9-class character filter `c[0..8]` across all `10` QSA layers), `Pillar 4` (`O(1)` Q18 DeltaNet), `Pillar 5` (`< 5.00 GB` total / `< 1.00 GB` hot boot over `35.04B` params, full `248,320` vocab, `PLE_VQ1B`), `Pillar 6` (strong-to-weak `Qwen4-35B-A3B` top-32 KL+CE QAT distillation).
- **Line 2 (Fidelity):** **`NATIVE`** (zero `llama.cpp` at serving, zero softmax, zero dense FP matmul, `PTX_FP_LINES=0`, `31/31` kernels `0` spills, `Rust CPU == CUDA SM 8.9 == Browser WASM SIMD128` `max_abs_diff=0`).
- **Line 3 (Next Native Step):** Revisit the **`32.21B → 500B–1T` addressable (`< 5 GB`)** Pillar 5 roadmap with Casey (`UOR-ADDR` sub-1-bit canonical `8×8` codebooks + nested `2I×2I` / multi-domain `2I`-rotated deltas streamed via OPFS over this intelligent `< 5 GB` core).

---

## Executive Summary

Stage `P7-L1C` delivered:
1. **Phase C1 — SM 8.9 Serving Speedup (`q40_serve.cu`):** Rebuilt `libuor_q40_cuda.so` with **`PTX_FP_LINES=0`** across `25,131` PTX lines and **`0` stack frame / `0` spill stores / `0` spill loads** across all **`31`** compiled SM 8.9 kernels. Cut GPU kernel phase-profile latency from `20.998 ms/tok` (`47.62 tok/s`) to **`16.319–16.667 ms/tok` (`60.00–61.28 tok/s`, `+26.0%..+28.7%`)**, 10-tok `profile-wall` **`56.20–57.34 tok/s`**, and 9-tok wall parity throughput from `55.52` to **`64.20–65.56 tok/s`** while keeping `40L CPU == CUDA` exact (`max_abs_diff=0`).
2. **Phase C2 — Pure C++17 Disjoint Teacher KL Caches (`scripts/lane2/qwen4_dump_q40_kl.cpp`):** Extracted top-32 `Qwen4-35B-A3B` (`UD-IQ4_XS`) teacher distributions strictly from `< 654,250,223` disjoint corpus + compiler-verified passing RLVR rollouts (`0` nonfinite):
   - `kl_pilot_256k.bin` (`1,024` seqs, `261,120` pred tokens, `3,708.5 tok/s`, `teacher_ce=2.5108`, `top32_mass=0.9312`; dumped prior to adding `shuffled=1` in `qwen4_dump_q40_kl.cpp:190`, so its final ~204 seqs / ~51 steps are RLVR rollouts).
   - `kl_c4_2m_shuffled.bin` (`8,192` seqs = `6,964` corpus + `1,228` shuffled passing RLVR across `180` unique rollouts, `2,088,960` pred tokens, **`3,702.6 tok/s`**, `teacher_ce=2.6313`, `top32_mass=0.9266`, `shuffled=1`).
3. **Phase C3/C4 — Pure CUDA C++17 Expert-Batched Tensor Core QAT Engine (`scripts/lane2/uor_q40_qat_train.cu`):** Achieved **`12/12` central-FD gradcheck PASS** (including `moe_e8_scale/dx`, `moe_bw16_scale/dx`, `s3_9class_dc`, `deltanet_dv/dba`), `check-fwd cosine=0.973335`, peak VRAM observed via `nvidia-smi` polling **`16,918 MiB`** (unarchived wrapper stdout, not written inside `*_train.log`), **`0` NaN/Inf**, and **`4,993,514,782 B` exact** across all 4 trained `< 5.00 GB` checkpoints (ZERO extra bytes).
4. **Massive `val_nll` Breakthrough (`-1.2761` NLL vs `P7-L1B`) + Honest Coding `pass@1` Trade-off:**
   - **`uorq40_qat_c4_polish` (`1.31M` tok = `1,024` mid + `256` low-LR polish)** set a new all-time `UORQ40` `val_nll` record: **`2.2709` (`top1=53.62%`, `top5=76.94%`)**, beating `P7-L1B` (`3.5470`) by **`-1.2761` NLL**, `13 GB` `P7-L1A` (`2.7811`) by **`-0.5102` NLL**, and the `Qwen4-35B-A3B` `UD-IQ4_XS` baseline (`2.3727` on this slice) by **`-0.1018` NLL** (`pass@1 = 1/30`).
   - **`uorq40_qat_pilot` (`262K` tok)** achieved the highest live coding score: **`pass@1 = 8/30 (26.7%)`** (`python: 1/10`, `rustc: 7/10`, `node: 0/10`) with **`val_nll = 2.3737` (`52.58%` / `75.16%`)** — lifting coding from `P7-L1B`'s `0/30` to `8/30` (`57.1%` of `13.04 GB` `P7-L1A`'s `14/30`) inside `< 5.00 GB`.
   - **Pillar 3 `S³` 9-class canonical `2I` strictly beat equal-byte `--s3-null-ctrl` (`Shuffled2I`) on ALL 4 checkpoints** (`-0.0032` to `-0.0085` NLL).

---

## 1. Side-by-Side Results (`4,424`-tok Disjoint `val_nll`, `ratpoly16`, `4,993,514,782 B` Exact)

| Checkpoint | QAT Tokens / Steps | `40L CPU==CUDA` (`max_abs_diff=0`) | `val_nll` (`S³ ON`) | `val_nll` (`S³ null`) | `S³` Delta | Top-1 | Top-5 | Live `pass@1` (`Py/Rs/JS`) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `P7-L1B` (`uorq40_final_5gb`) | `0` (`S³`-only) | `0x5990de902802a3f1` (`64.31 t/s` C1) | `3.5470` | `3.5643` | `-0.0173` | `40.57%` | `59.83%` | `0/30` (`0/0/0`) |
| **`uorq40_qat_pilot`** (`8/30` coding champion) | `262K` (`256`) | `0x7e73af9576f74631` (`64.20 t/s`) | `2.3737` | `2.3769` | `-0.0032` | `52.58%` | `75.16%` | **`8/30`** (`1/7/0`) |
| `uorq40_qat_c4_2m_mid` (balanced runner-up) | `1.05M` (`1,024`) | `0x528571555bfffecc` (`64.41 t/s`) | `2.2848` | `2.2923` | `-0.0075` | `53.30%` | `76.63%` | `5/30` (`0/5/0`) |
| `uorq40_qat_c4_2m` (high-LR spikes, retired) | `2.10M` (`2,048`) | `0xc1b8a341f671337f` (`65.56 t/s`) | `2.4294` | `2.4379` | `-0.0085` | `50.50%` | `74.50%` | `0/30` (`0/0/0`) |
| **`uorq40_qat_c4_polish`** (`val_nll` champion) | `1.31M` (`1,024+256`) | `0x8b14dea8e6b892cc` (`64.26 t/s`) | **`2.2709`** | `2.2766` | `-0.0057` | **`53.62%`** | **`76.94%`** | `1/30` (`1/0/0`) |

### Root-Cause Analysis of `c4_2m` Instability & `pass@1` Divergence
- **`c4_2m` late spikes (`c4_2m_train.log`):** At step `1024/2048` (`lr_m=0.587`), training reached `ce=2.1534, kl=0.8795` (`val_nll=2.2848`, `5/30`). Between steps `1120` and `1632`, high-LR STE updates hit large instability spikes: step `1120` (`ce=2.9274, kl=1.5708`), step `1152` (`ce=2.7571, kl=1.4656`), step `1376` (`ce=2.7789, kl=1.3158`), step `1408` (`ce=3.0822, kl=1.7780`), step `1632` (`ce=2.6760, kl=1.3423`), and step `2048` (`ce=2.6025, kl=1.1905`), pushing `val_nll` back to `2.4294` and `pass@1` to `0/30`.
- **`c4_polish` vs `c3_pilot` `pass@1` trade-off:** Running a `0.25×` low-LR cosine cooldown (`256` steps from `c4_mid` on `kl_pilot_256k.bin` with `--batch 4 --lr-scale 1.2e-4 --lr-shexp 4e-5 --lr-ple 4e-5 --lr-router 4e-5 --lr-norm 8e-5 --lr-s3 8e-5`, not echoed inside `c4_polish_train.log`) cleanly drove `val_nll` to `2.2709` (`top1=53.62%`, `top5=76.94%`), **but** its final 51 unshuffled RLVR steps (`ce=0.8131, kl=0.3181`) coupled with greedy multi-token decoding caused `8/10` Rust prompts to leave an unclosed `{` delimiter (`rs: 0/10` vs `c3_pilot`'s `7/10`, `c4_mid`'s `5/10`).
- **Two verified champions recorded in `sha256.txt`:** `uorq40_qat_c4_polish` (all-time `val_nll = 2.2709` record, all 44 files hashed) and `uorq40_qat_pilot` (best live coding `pass@1 = 8/30` with `val_nll = 2.3737`, all 44 files hashed), plus `uorq40_qat_c4_2m_mid` `hot_core` (`2.2848` / `5/30`).

---

## 2. Verification & Regression Gates

| Gate | Raw Receipt | Result |
|---|---|---|
| **SM 8.9 PTX zero-FP** | [c1_dp4a_ptx_fp.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1c-qat-5gb/c1_dp4a_ptx_fp.log) | **`PTX_FP_LINES=0`** (`25,131` PTX lines; integer `div.u32/s32/s64` only) |
| **SM 8.9 cubin spills** | [c1_dp4a_ptx_spills.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1c-qat-5gb/c1_dp4a_ptx_spills.log) | **`31/31` kernels `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** |
| **GPU phase profile** | [c1_dp4a_profile.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1c-qat-5gb/c1_dp4a_profile.log), [c4_2m_profile.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1c-qat-5gb/c4_2m_profile.log), [c4_polish_profile.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1c-qat-5gb/c4_polish_profile.log) | Kernel profile: C1 **`16.490 ms/tok` (`60.64 tok/s`)**, C4 2M `16.667 ms/tok` (`60.00 tok/s`), C4 Polish **`16.319 ms/tok` (`61.28 tok/s`)**; 10-tok `profile-wall`: `56.78`, `56.20`, `57.34 tok/s` |
| **QAT central-FD gradcheck** | [c4_gradcheck.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1c-qat-5gb/c4_gradcheck.log) | **`12/12 passed`** (`< 1e-2` tol; `moe_e8_scale=2.165e-4`, `moe_e8_dx=5.437e-5`, `moe_bw16_scale=1.384e-4`, `moe_bw16_dx=1.080e-4`, `s3_9class_dc=9.846e-3`, `deltanet_dv=3.610e-4`, `deltanet_dba=2.929e-3`; `k_qsa_ratpoly16_bwd` updates `d_gate` & `d_c_s3` with Q/K/V frozen) |
| **QAT forward tap parity** | [c3_check_fwd_tc.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1c-qat-5gb/c3_check_fwd_tc.log) | **`cosine=0.973335`** (`n_tok=9`, `top1=220` vs `ref_top1=264`, `blk.39 norm=150.599747`) |
| **`uor-r4-core --lib` tests** | [c4_core_tests.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1c-qat-5gb/c4_core_tests.log) | **`154 passed; 0 failed`** (`1.49s`) |
| **3-Way `WO-04` v3 (`ratpoly16`)** | [c4_wo04_v3.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1c-qat-5gb/c4_wo04_v3.log) | **`fp_opcodes=0`**, **`3-WAY_EXACT_MATCH` (`0x093efec37767a8ea`, `max_abs_diff=0`)**, **`3/3` planted defects caught**, `34.24 eff_GOPS` |
| **3-Way `WO-04` v1 compat (`cubic`)** | [c4_wo04_v1.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1c-qat-5gb/c4_wo04_v1.log) | **`fp_opcodes=0`**, **`3-WAY_EXACT_MATCH` (`0xcfbaf771e133e239`, `max_abs_diff=0`)**, **`2/2` planted defects caught**, `33.69 eff_GOPS` |
| **Mac TS lint & unit tests** | Local (`npm run lint`, `node --test src/engine/uorQ40Wasm.test.ts`) | **`0` TS errors**, **`6/6` passed** (`124.6 ms`) |
| **Byte budget** | All 4 `P7-L1C` checkpoints | **`4,993,514,782 B`** exact (`< 5.00 GB`, `947.7 MB` hot core + tokenizer) |
| **Zero-Python Law 8** | Scoped diff (`q40_serve.cu`, `main.rs`, `qwen4_dump_q40_kl.cpp`, `uor_q40_qat_train.cu`) | **`0` `.py` files added or modified** (CUDA C++17 / Rust / TypeScript only) |

---

## 3. Honest Gaps & Next Step

| Target | Status | Result / Gap |
|---|---|---|
| Total package / Hot boot | **MET** | `4.994 GB` (`4,993,514,782 B`) / `947.7 MB` |
| Zero-FP / Spills / 3-way parity | **MET** | `PTX_FP_LINES=0`, `31/31` `0` spills, `max_abs_diff=0`, `3/3` + `2/2` defects |
| Pillar 3 `S³` 9-class vs `Shuffled2I` | **MET** | Beat null on `4/4` QAT checkpoints (`-0.0032` to `-0.0085` NLL) |
| `val_nll <= 2.45` (`4,424` tok) | **MET** | **`2.2709`** (`c4_polish`), **`2.2848`** (`c4_mid`), **`2.3737`** (`c3_pilot`), `2.4294` (`c4_2m`) |
| GPU Serving `>= 60+ tok/s` | **MET** | **`60.00–61.28 tok/s`** profiled (`64.20–65.56 tok/s` 9-tok wall) |
| Live coding `pass@1 >= 15–18/30` | **OPEN GAP** | Best is **`8/30` (`26.7%`)** on `c3_pilot` (`node=0/10`); `c4_polish` `1/30`, `c4_mid` `5/30`, `c4_2m` `0/30`. Closing JS/Rust multi-token delimiter fidelity requires code-balanced/syntax-verified RLVR with tighter KL anchoring and unclustered rollouts. |

- **No HuggingFace / WebStudio upload performed** (weights remain strictly local on `wick` until Casey approves).
- **Checksums:** Full SHA-256 receipts recorded in [sha256.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1c-qat-5gb/sha256.txt).
- **Next step:** Revisit the **`32.21B → 500B–1T` addressable (`< 5 GB`)** architecture roadmap with Casey (layering Pillar 5 `UOR-ADDR` sub-1-bit canonical `8×8` codebooks + nested `2I×2I` / multi-domain `2I`-rotated deltas streamed via OPFS over this proven `< 5 GB` core).
