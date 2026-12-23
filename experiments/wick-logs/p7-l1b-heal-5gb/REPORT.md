# Stage `P7-L1B` Verification Report — `< 5.00 GB` Pure-Integer `UORQ40` + Pillar 3 `S³` 9-Class + 3-Way `WO-04`

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars Advanced):** `Pillar 1` (`Z/256Z` bitwise `INT4_BP_G256` / `INT3_BP_G256` / zero-FP SM 8.9 + WASM SIMD128 `i8x16.popcnt`), `Pillar 2` (`E8_240_G512` + `BW16_4096_G512` + `2I` Cayley tables), `Pillar 3` (native `S³` 9-class character filter `c[0..8]` across all `10` QSA layers), `Pillar 4` (`O(1)` Q18 DeltaNet), `Pillar 5` (`< 5.00 GB` total / `< 1.00 GB` hot boot over `35.04B` params, full `248,320` vocab, `PLE_VQ1B`).
- **Line 2 (Fidelity):** **`NATIVE`** (zero `llama.cpp` at serving, zero softmax, zero dense FP matmul, `PTX_FP_LINES=0`, `0` spills, `Rust CPU == CUDA SM 8.9 == Browser WASM SIMD128` `max_abs_diff=0`).
- **Line 3 (Next Native Step):** **Stage `P7-L1C`** — End-to-end KL+CE QAT distillation & compiler-verified RLVR healing on the locked `< 5.00 GB` `UORQ40` container to close the zero-shot PTQ gap (`val_nll 3.5470 → <= 2.45`, `pass@1 0/30 → >= 15–18/30`, and GPU matvec optimization toward `>= 60+ tok/s`).

---

## Executive Summary

Stage `P7-L1B` locks the **`4,993,514,782 B` (`4.994 GB` decimal / `4.651 GiB`)** pure-integer 40-layer `UORQ40` package (`Qwen4-35B-A3B` direct transfer, `35.04B` params, full `248,320` vocab, **`947,663,774 B` / `947.7 MB` hot core + tokenizer**), proves **strictly zero floating-point instructions and zero register spills** across all SM 8.9 CUDA kernels, proves **on-manifold Pillar 3 `S³` 9-class healing** improves held-out `val_nll` over **both** `S³=0` and equal-byte `--s3-null-ctrl` (`Shuffled2I`), and passes **3-way bit-exact `WO-04`** (`Rust CPU == CUDA SM 8.9 == Browser WASM SIMD128`, `max_abs_diff=0`, `fp_opcodes=0`, **`3/3` planted defects caught**).

**Honest status on capability / speed targets:** Zero-shot PTQ at `1.14 bpw` effective overall (only `1,440` `S³` Q16 class params = `5,760 B` trained; zero trunk/MoE/shexp QAT) lands at `val_nll = 3.5470` (`40.57%` top-1, `59.83%` top-5), **`pass@1 = 0/30`**, and **`47.62 tok/s`** GPU (`55.52 tok/s` on 9-tok parity run). Those gaps versus aspirational post-heal targets (`val_nll <= 2.45`, `pass@1 >= 15–18/30`, `>= 60+ tok/s`) are explicitly carried forward to **`P7-L1C`** rather than hidden or overstated.

---

## 1. Exact Byte Budget (`cand_A` / `uorq40_final_5gb`)

Source: [sizes_final_5gb.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/sizes_final_5gb.txt)

| Component | Format / Details | Exact Bytes | Share |
|---|---|---:|---:|
| `uorq40_hot_core.bin` | `INT4_BP_G256` trunk + `Q16_VEC` + `10×16×9` `S³` 9-class (`769` tensors) | `938,714,368` | `18.8%` |
| `uorq40_tokenizer.bin` | Full `248,320`-token tokenizer | `8,949,406` | `0.2%` |
| **Hot Boot Subtotal** | **`hot_core + tokenizer` (`< 1.00 GB` target)** | **`947,663,774`** | **`19.0%`** |
| `uorq40_vocab.bin` | Full `248,320` vocab (`32k/32k` `INT4_BP_G256` hot, tail `E8_240_G256`) | `186,466,624` | `3.7%` |
| `uorq40_ple_vq1b.bin` | `160,003,584 × 128`, `1 B/row` MSE-shrunk (`avg_nrm=2.7837`, `avg_cos=0.2608`, `eff_scale=0.0017`) | `160,005,696` | `3.2%` |
| `22 × E8_240_G512` MoE | `L00..L05` + `L24..L39` (`103,809,088 B/layer`, `1.03125 bpw`, `0 B` cb) | `2,283,799,936` | `45.7%` |
| `18 × BW16_4096_G512` MoE | `L06..L23` (`78,643,264 B/layer`, `0.78125 bpw`, `0 B` cb) | `1,415,578,752` | `28.3%` |
| **Total Package** | **Strictly `< 5,000,000,000 B` (`4.994 GB` / `4.651 GiB`)** | **`4,993,514,782`** | **`100.0%`** |

---

## 2. Diagnostic Findings & 4-Candidate `< 5.00 GB` Bake-Off

### 2a. `pass@1` Isolation (`v1` baseline `13/30` = Py `1/10`, Rs `9/10`, JS `3/10`)
- [pass1_ab_ple4b_only.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/pass1_ab_ple4b_only.log): `v1_hot + v3_ple4b + v1_moe` → **`8/30`** (`Py 2/10, Rs 4/10, JS 2/10`). Unshrunk `PLE_VQ4B` alone caused `-5/30` (`Rs 9 → 4` vs `wick` baseline `pass1_l1a_ratpoly16.log`: `13/30`) by injecting full-norm noise.
- [pass1_ab_v3hotvoc_only.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/pass1_ab_v3hotvoc_only.log): `v3_hot + v3_vocab + v1_ple18b + v1_moe` → **`10/30`** (`Py 2/10, Rs 8/10, JS 0/10`).

### 2b. `shexp` Residual MSE Overfitting Exposed (`healed2`)
- [heal_v4_e8_healed2.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/heal_v4_e8_healed2.log), [nll_h2_s3on.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/nll_h2_s3on.log), [nll_h2_s3null.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/nll_h2_s3null.log), [pass1_h2_s3on.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/pass1_h2_s3on.log):
  Training `125.9M`-param `shexp` on `3,532` tokens against off-manifold teacher `t_ffn` + re-quantizing to `INT4_BP_G256` improved layerwise dev MSE (`40/40`) **but degraded** full `4,424`-tok `val_nll` from `3.0614` (`wick` `eval_v4_e8_b085_full.log`) `→ 3.1787` (`+0.1173`, `Shuffled2I = 3.1947`, `pass@1 = 3/30`). This motivated switching `P7-L1B` healing to **on-manifold `S³`-only (`--shexp-steps 0 --no-alpha --s3-self-softmax`)**.

### 2c. MSE-Shrunk `PLE_VQ1B` & 4-Candidate `< 5.00 GB` Bake-Off (`1,062` tok, `ratpoly16`)
Sources: [ple_vq1b.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/ple_vq1b.log), [nll_e8_ple_vq1b.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/nll_e8_ple_vq1b.log), [bakeoff_5gb.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/bakeoff_5gb.log)

- On `uorq40_v4_e8_b085` (`5.95 GB`), MSE-shrunk `PLE_VQ1B` (`160.0 MB`) scored `1.6637` (`top1=64.22%`, `top5=85.03%`).
- 4-candidate `< 5.00 GB` bake-off:

| Candidate | Total Bytes | Hot+Tok (w/ Vocab) | `val_nll` | Top-1 | Top-5 | `tok/s` |
|---|---:|---:|---:|---:|---:|---:|
| **`cand_A` (Winner)** — `INT4` trunk + `vocab_32k32k` + `PLE_VQ1B` + `22 E8 / 18 BW16` | **`4,993,508,062`** | **`947.7 MB`** (`1,134.1 MB`) | **`1.8483`** | **`62.24%`** | **`82.96%`** | **`48.6`** |
| `cand_B_sym` — `INT3` attn + `vocab_32k32k` + `PLE_VQ1B` + `28 E8 (sym) / 12 BW16` | `4,984,103,646` | `787.3 MB` (`973.7 MB`) | `2.2645` | `55.74%` | `77.59%` | `47.3` |
| `cand_C_vq4b` — `INT3` attn + `vocab_32k32k` + `PLE_VQ4B` + `9 E8 / 31 BW16` | `4,985,962,206` | `787.3 MB` (`973.7 MB`) | `2.3037` | `55.46%` | `76.93%` | `51.8` |
| `cand_B_tail` — `INT3` attn + `vocab_32k32k` + `PLE_VQ1B` + `28 E8 (tail) / 12 BW16` | `4,984,103,646` | `787.3 MB` (`973.7 MB`) | `2.3079` | `53.67%` | `76.74%` | `47.3` |

Keeping trunk attention in full `INT4_BP_G256` beat `INT3` by **`-0.4162` NLL (`+6.50 pp` Top-1)** even with 6 fewer `E8` layers.

---

## 3. On-Manifold Pillar 3 `S³` 9-Class Healing (`cand_A` → `uorq40_final_5gb`)

Source: [heal_final_5gb.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/heal_final_5gb.log)
- Parameters trained: `10 × 16 × 9 = 1,440` Q16 `S³` class entries (`5,760 B`); `40` MoE shards copied byte-identically; `shexp_steps=0`, `no-alpha`, `s3_self_softmax=1`, train/dev split `tr=3,532 [16 seqs], dev=564 [3 seqs]`, strictly `< 654,250,223`.
- Result: **`s3_improved = 10/10`**, **`6.17%–31.30%` held-out dev MSE cut** across all 10 QSA layers (`max|c| = 0.0195–0.0522`, smoothly inside `±0.25`):
  `L03: -30.82%`, `L07: -27.01%`, `L11: -12.05%`, `L15: -19.64%`, `L19: -6.17%`, `L23: -20.35%`, `L27: -12.00%`, `L31: -8.14%`, `L35: -31.30%`, `L39: -30.26%`.

### Full `4,424`-Token Disjoint Validation NLL (`--val-offset 654250223`, `ratpoly16`)
| Run | Raw Log | `val_nll` | Top-1 | Top-5 | Delta vs `S³=0` |
|---|---|---:|---:|---:|---:|
| `S³ = 0` (`uorq40_winner_preheal`) | [nll_final_5gb_s3zero.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/nll_final_5gb_s3zero.log) | `3.5712` | `40.39%` | `59.61%` | — |
| `S³` Null Ctrl (`--s3-null-ctrl`, `Shuffled2I`) | [nll_final_5gb_s3null.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/nll_final_5gb_s3null.log) | `3.5643` | `40.46%` | `59.70%` | `-0.0069` |
| **`S³` ON (`uorq40_final_5gb`, canonical `2I`)** | [nll_final_5gb_s3on.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/nll_final_5gb_s3on.log) | **`3.5470`** | **`40.57%`** | **`59.83%`** | **`-0.0242` (`-0.0173` vs `Shuffled2I`)** |

Canonical `2I` strictly outperforms both `S³ = 0` and equal-byte `Shuffled2I` across NLL, Top-1, and Top-5.

---

## 4. Zero-FP, Parity, Speed, Unit Tests & 3-Way `WO-04`

| Gate | Receipt | Result |
|---|---|---|
| **CUDA PTX zero-FP & cubin spills** | [ptx_zero_fp_final.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/ptx_zero_fp_final.log) | **`PTX_FP_LINES=0`**, **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** across all SM 8.9 kernels |
| **`40L CPU == CUDA` (`ratpoly16`)** | [verify_final_5gb_cpu_gpu.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/verify_final_5gb_cpu_gpu.log) | **`EXACT_MATCH`** (`0x5990de902802a3f1`, `max_abs_diff=0`, `top1_gpu=264`, `55.52 tok/s`) |
| **GPU Phase Profile** | [profile_final_5gb.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/profile_final_5gb.log) | **`20.998 ms/tok` (`47.62 tok/s`)** — `emb=0.00 ple=0.09 hc=5.26 ssm_qsa=5.06 moe=6.40 shexp=1.21 head=2.82 d2h=0.16` |
| **`uor-r4-core --lib` unit tests** | [core_tests_final.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/core_tests_final.log) | **`154 passed; 0 failed`** (`1.45s`) |
| **3-Way `WO-04` v3 (`uorq40_micro_v3.bin`, `ratpoly16`)** | [wo04_q40_v3.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/wo04_q40_v3.log) | **`fp_opcodes=0`**, **`3-WAY_EXACT_MATCH`** (`0x093efec37767a8ea`, `max_abs_diff=0`), **`planted_defects_caught=3/3`** (`moe`: `0x5e42f07cdd257d62`, `ple`: `0xb93b9e2159e2bb98`, `s3`: `0x6a0ed6e743cdd1f8`), `34.49 eff_GOPS` |
| **3-Way `WO-04` v1 compat (`uorq40_micro.bin`, `cubic`)** | [wo04_q40_v1_compat.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/wo04_q40_v1_compat.log) | **`fp_opcodes=0`**, **`3-WAY_EXACT_MATCH`** (`0xcfbaf771e133e239`, `max_abs_diff=0`), **`planted_defects_caught=2/2`**, `34.58 eff_GOPS` |
| **Mac TypeScript lint & unit tests** | Local (`tsc --noEmit`, `node --test`) | **`0` TS errors**, **`6/6` tests pass** (`107ms`). *(Note: Mac has Node `v26.4.0` where pre-existing `node_modules/tapable/lib/defineHookType.js` throws on `npx vite build`; CI runs Node 22.)* |
| **Live 30-task coding `pass@1`** | [pass1_final_5gb.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/pass1_final_5gb.log) | **`0/30`** (`Py 0/10, Rs 0/10, JS 0/10`) — honest zero-shot PTQ gap |

### Checksums
Full SHA-256 receipts for `uorq40_{hot_core,vocab,tokenizer,ple_vq1b}.bin`, `uorq40_micro_v3.bin`, and all archived logs are recorded in [sha256.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p7-l1b-heal-5gb/sha256.txt).

---

## 5. Honest Gaps & Next Stage (`P7-L1C`)

| Axis | `P7-L1B` Target (Aspirational) | `P7-L1B` Verified | Gap / Root Cause |
|---|---|---|---|
| Total package / Hot boot | `< 5.00 GB` / `< 1.00 GB` | **`4.994 GB` / `947.7 MB`** | **MET** |
| Zero-FP / Spills / Parity | `PTX_FP_LINES=0`, `max_abs_diff=0` | **`0`, `0 spills`, `0` diff (`3-way`), `3/3` defects** | **MET** |
| Pillar 3 `S³` 9-class | Beat `S³=0` & `Shuffled2I` | **`3.5470` < `3.5643` < `3.5712`** (`10/10` dev cuts) | **MET** |
| `val_nll` (`4,424` tok) | `<= 2.45` | **`3.5470`** | **`+1.0970`** — zero-shot PTQ at `1.14 bpw` eff.; needs end-to-end KL+CE QAT (`P7-L1C`) |
| Coding `pass@1` (`30` tasks) | `>= 15–18/30` | **`0/30`** | Unhealed `18×BW16` + `PLE_VQ1B` cliff; needs end-to-end KL+CE QAT + RLVR (`P7-L1C`) |
| GPU Serving Speed | `>= 60+ tok/s` | **`47.62 tok/s`** profile (`55.52` 9-tok) | `-12.4 tok/s` — `moe=6.40 ms` (`E8`+`BW16`) & `hc=5.26 ms` kernel fusion queued for `P7-L1C` |

- **No HuggingFace / WebStudio upload performed** (awaiting Casey's approval after `P7-L1C` capability healing).
- **Bug fixed during Step 3 verification:** `uor-r4-core/src/q40/forward.rs` `Q40Model::load_dir_with` previously sized `exp_buf` from layer 0 (`E8`) without taking `max` across layers or slicing `read_expert` to `rd.exp_bytes` on smaller `BW16` layers; fixed and verified via `40L CPU == CUDA max_abs_diff=0`.
- **Zero Python tooling (Operating Law 8):** All new/updated tooling is Rust, CUDA C++, and TypeScript/Node ESM (`0` `.py` files added).
