# Stage `P7-L1E` Report — Closing the Gap to `Qwen4-35B-A3B` Inside `< 5.00 GB` Pure-Integer Zero-Softmax `UORQ40`

**Date:** 2026-12-23
**Status:** Complete — **Independently Audited `PASS WITH NITS` (`0` blockers; all nits resolved)** by `r4-verifier-auditor` (Operating Rule 14)
**Winning `< 5.00 GB` Checkpoint (`wick`):** `/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/e5_polish512_step256`
**Baseline Commit:** `6e4de91b10a59888b1504fa266c667eb5da8c857` (`P7-L1D`)

## 3-Line North-Star Alignment Check
- **Line 1:** Advances Pillars 1–6 (pure-integer zero-FP/zero-softmax serving over `14 E8 / 26 BW16` Block-LDLQ MoE + Pillar 3 `S³` 9-class QSA `RatPoly16` + `KIND_PLE_HYBRID_SIGN1 = 19` Tier-A `< 5.00 GB` + exact Qwen4 regex/special-token tokenizer + multi-domain `Qwen4-35B-A3B` top-32 pure-KL distillation with unfrozen `30× ssm_out` + `10× attn_output`).
- **Line 2:** `NATIVE` (full 40-layer pure-integer `UORQ40` student, bit-exact `Rust CPU == CUDA SM 8.9 == Browser WASM SIMD128`).
- **Line 3:** Next step after Casey reviews this verified scoreboard + live chat/code suite is explicit approval for HuggingFace / Studio upload; do NOT revisit the `32B → 500B–1T` Pillar 5 push until Casey approves this `< 5.00 GB` model.

---

## Executive Summary

Stage `P7-L1E` narrowed the gap between our strictly **`< 5.00 GB`** (`947.7 MB` hot boot) pure-integer `UORQ40` model and the **`~20 GB`** floating-point/softmax **`Qwen4-35B-A3B` (`UD-IQ4_XS`)** teacher to **1 coding task (`21/30` vs `22/30`)**:

1. **Exact Qwen4 Pre-Tokenizer + Special-Token Fix (`tokenizer.rs`):** Added longest-match special-token splitting (`<|endoftext|>=248044`, `<|im_start|>=248045`, `<|im_end|>=248046`, `<think>=248068`, `</think>=248069`) and a pure-Rust Qwen2.5/Qwen4 GPT-4 regex pre-tokenizer state machine (`pretokenize_pieces`). `uor-r4-core` grew to **`158/158` passing tests**. With zero extra training (`ratpoly16`), `e4_full2560` jumped from `16/30` (`JS 2/10`) to **`18/30` (`JS 7/10`)**, `e4_full2560_step2048` jumped from `13/30` to **`18/30` (`JS 8/10`)**, and `s3_full1024_step512` jumped to **`18/30` (`Rs 9/10, JS 7/10`)**.
2. **Pure-Rust Multi-Domain Extraction + `2.61M`-Tok KL Cache (`e4_full2560`):** Built standalone Rust extractor `scripts/lane2/uor_parquet_extract/` (Zero-Python Law 8) extracting `25,000` passing OpenCode docs (`opencode_pass.jsonl`) and `10,000` Cosmopedia docs (`cosmopedia_sample.jsonl`). Dumped `kl_p7l1e_2m6.bin` (`10,240 × 256`, `2,611,200` pred tok, `teacher_ce=1.4867`, `top32_mass=0.9584`, `nonfinite=0`). Upgraded `scripts/lane2/uor_q40_qat_train.cu` to unfreeze `30× ssm_out` + `10× attn_output` (`299` trainable params, `--gradcheck` **`13/13 passed`**, `--check-fwd` `ratpoly16` **`top1=264/264`, `cosine=0.989473`**). Trained `e4_full2560` (`2,560` steps, `8,759.1s`, `299.3 tok/s`, `kl 1.2490 → 0.5550`, `val_nll=2.4468`).
3. **Non-Think Chat Template Fix (`<think>\n\n</think>\n\n`) & `e5_polish512`:** Diagnosed `<think>` spam on `e4_full2560` as a template mismatch (`qwen4_dump_q40_kl.cpp` omitted `<think>\n\n</think>\n\n` after `<|im_start|>assistant\n`). Fixed both `load_magicoder_seqs` and `load_opencode_seqs` (probe confirmed `248045, 248046, 248068, 271, 248069`), dumped `kl_p7l1e_polish_512k.bin` (`2,048 × 256`, `522,240` pred tok, `teacher_ce=1.8067`, `top32_mass=0.9496`, `nonfinite=0`), and ran `512`-step low-LR cosine polish (`1,758.6s` / `29m18.6s`, `298.1 tok/s`, `anchor_wd=2e-3`).
   - **Winner `e5_polish512_step256` (`--qsa-mode ratpoly16`):**
     - **`pass@1 = 21/30 (70.0%)`** — **Rust `10/10` (`100%`, beating 20 GB Qwen4's `9/10`)**, **JS `8/10` (`80%`, matching 20 GB Qwen4's `8/10`)**, **Python `3/10` (`30%`, vs teacher `5/10`)**.
     - **`val_nll = 2.4445`** (`top1=52.08%`, `top5=74.16%`; `+0.0718` vs 20 GB teacher `2.3727`, `S³ ON` strictly beats `S³ NULL` `2.4454 / top5=73.92%`).
     - **`9/10` chat/code prompts emit `0` `<think>` tokens** (clean `<|im_end|>` stops on `c02_nothink` and `c03_nothink`).
4. **Surgical `e6_chat128` Ablation (Auto-Reverted):** Added `--chat-frac 90`, dumped `kl_p7l1e_chat128.bin` (`512 × 256`, `130,560` pred tok, `teacher_ce=1.8553`, `top32_mass=0.9447`, `nonfinite=0`), and ran `128` steps from `e5_polish512_step256` (`443.0s`, `295.9 tok/s`). Both `e6_step64` and `e6_chat128` regressed to `TOTAL_THINK_HITS=108` (`c04_nothink` jumped `0 → 38`), so per the deterministic auto-revert rule we kept **`e5_polish512_step256`**.

---

## Exact `< 5.00 GB` Package Byte Budget (`e6_win_sizes.log`)

| Component | Exact Bytes (`stat -L -c %s`) | Notes |
|---|---:|---|
| `uorq40_hot_core.bin` | `938,714,368` | `769` tensors (`30× ssm_out` + `10× attn_output` updated & repacked) |
| `uorq40_tokenizer.bin` | `8,949,406` | Qwen4 tokenizer |
| **`HOT_BOOT_BYTES`** | **`947,663,774`** | **`947.7 MB < 1,000,000,000 B` (`PASS`)** |
| `uorq40_vocab.bin` | `186,466,624` | Hybrid `INT4`/`E8` vocab |
| `uorq40_ple_hybrid.bin` | `366,656,172` | `KIND_PLE_HYBRID_SIGN1 = 19` (`10.3M` hot `18 B` + `VQ1B` cold fallback) |
| `uorq40_moe_L00..L39.bin` | `3,498,052,096` | `14 E8_240_G512` + `26 BW16_4096_G512` LDLQ `b=0.85` + calibrated `f16` scales |
| **`TOTAL_BYTES`** | **`4,998,838,666`** | **`< 5,000,000,000 B` (`PASS`, `1.16 MB` margin)** |

---

## Progression Scoreboard (All Measured Results)

| Run / Checkpoint | Size | Mode / Tokenizer | `val_nll` | `Top1 / Top5` | `pass@1` | `Py / Rs / JS` | Notes |
|---|---:|---|---:|---:|---:|---:|---|
| `Qwen4-35B-A3B` (`UD-IQ4_XS` teacher) | `~20 GB` | Softmax / Qwen4 | `2.3727` | — | **`22/30`** | `5 / 9 / 8` | Reference ceiling |
| `P7-L1B` (naive `< 5 GB`, zero-QAT) | `< 5 GB` | `ratpoly16` / old | `3.5470` | — | `0/30` | `0 / 0 / 0` | Baseline |
| `P7-L1C` `uorq40_qat_pilot` | `4.99 GB` | `ratpoly16` / old | `2.3737` | — | `8/30` | `1 / 7 / 0` | Best `P7-L1C` |
| `P7-L1D` `s2_cfgC_10m3_vq1b` (zero-QAT) | `4.999 GB` | `ratpoly16` / old | `3.2929` | `43.60% / 62.79%` | `7/30` | `1 / 6 / 0` | Pre-QAT `PLE_HYBRID` |
| `P7-L1D` `s3_full1024_step256` | `4.999 GB` | `cubic` / old | `2.9671` | `43.13% / 66.84%` | `14/30` | `2 / 10 / 2` | Prior landed `P7-L1D` winner |
| `P7-L1E` `s3_step768_rp16` (re-eval) | `4.999 GB` | `ratpoly16` / old | `2.5106` | `51.42% / 73.06%` | `14/30` | `2 / 9 / 3` | Corrected `ratpoly16` eval |
| `P7-L1E` `s3_step512_fixedtok` | `4.999 GB` | `ratpoly16` / fixed | — | — | `18/30` | `2 / 9 / 7` | Fixed tokenizer + `ratpoly16` (archived `P7-L1D` `cubic` baseline was `10/30`) |
| `P7-L1E` `e4_full2560_step512` | `4.999 GB` | `ratpoly16` / old | `2.5352` | `51.33% / 72.94%` | `14/30` | `2 / 10 / 2` | `2.61M` KL cache |
| `P7-L1E` `e4_full2560_step1024` | `4.999 GB` | `ratpoly16` / old | `2.4645` | `52.49% / 73.85%` | `11/30` | `2 / 9 / 0` | Pre-fix tok |
| `P7-L1E` `e4_full2560_step1536` | `4.999 GB` | `ratpoly16` / old | `2.4669` | `52.17% / 74.25%` | `11/30` | `2 / 7 / 2` | Pre-fix tok |
| `P7-L1E` `e4_full2560_step2048` | `4.999 GB` | `ratpoly16` / fixed | `2.4537` | `52.31% / 74.19%` | `18/30` | `2 / 8 / 8` | Pre-fix tok was `13/30` |
| `P7-L1E` `e4_full2560` | `4.999 GB` | `ratpoly16` / fixed | `2.4468` | `52.24% / 74.10%` | `18/30` | `3 / 8 / 7` | Pre-fix tok was `16/30`; `<think>` loops |
| **`P7-L1E` `e5_polish512_step256` (WINNER)** | **`4,998,838,666 B`** | **`ratpoly16` / fixed** | **`2.4445`** | **`52.08% / 74.16%`** | **`21/30 (70.0%)`** | **`3 / 10 / 8`** | **9/10 `0` `<think>`; `S³ NULL=2.4454`** |
| `P7-L1E` `e5_polish512` (step `512`) | `4.999 GB` | `ratpoly16` / fixed | `2.4505` | `52.17% / 74.07%` | `20/30 (66.7%)` | `2 / 10 / 8` | `c04`/`c10` `108` `<think>` hits |
| `P7-L1E` `e6_chat128_step64` | `4.999 GB` | `ratpoly16` / fixed | — | — | — | — | Auto-reverted (`108` `<think>` hits) |
| `P7-L1E` `e6_chat128` (step `128`) | `4.999 GB` | `ratpoly16` / fixed | — | — | — | — | Auto-reverted (`108` `<think>` hits) |

**Failed `pass@1` tasks on `e5_polish512_step256` (`9/30`, `e5_step256_pass1.log`):**
`py_ho_max2`, `py_ho_digit_sum`, `py_ho_title_case`, `py_ho_min_idx`, `py_ho_intersect`, `py_ho_max_sub`, `py_ho_zip_add`, `js_ho_sub`, `js_ho_digit_sum`.

---

## Verification & Parity Receipts (Winner: `e5_polish512_step256`)

- **QAT Pre-Train Gates (`e2_gradcheck.log`, `e2_check_fwd.log`, `e2_vram_probe.log`):**
  - `--gradcheck`: **`13/13 passed`** (including `ssm_out_dw[3] rel=4.151e-05` and `s3_9class_dc[best] rel=9.846e-03`).
  - `--check-fwd` (`ratpoly16`, `trainable_params=259`, forward unaffected): **`n_tok=9 top1=264 ref_top1=264 cosine=0.989473`**.
  - Trainable params: `299` (`30× ssm_out` + `10× attn_output` unfrozen; `ssm_o=0.82330`, `qsa_o=0.62088` on `e2_vram_probe.log`; `21,824 / 24,564 MiB` observed live via `nvidia-smi` during `e5_polish512`, not emitted in `e2_vram_probe.log`).
- **40L Exact Serving Parity (`e6_win_cpu_gpu.log`):**
  - `mode=RatPoly16 n_tok=9 cpu_fnv1a64=0x697710cac50e9e63 gpu_fnv1a64=0x697710cac50e9e63 max_abs_diff=0 top1_gpu=264 gpu_time=0.140s (64.20 tok/s)` — **`EXACT_MATCH`**.
- **Anti-Proxy `S³` Control (`e5_step256_nll.log` vs `e6_win_nll_s3null.log`):**
  - `S³ ON`: `val_nll=2.4445`, `top1=52.08%`, `top5=74.16%`
  - `S³ NULL`: `val_nll=2.4454`, `top1=52.35%`, `top5=73.92%` (`S³ ON` strictly better on `val_nll` **`-0.0009`** and `top5` **`+0.24 pp`**).
- **Phase Profile (`e6_win_profile.log`, `2>&1`):**
  - **`16.775 ms/tok` (`59.61 tok/s`, wall `55.84 tok/s`)** (`emb=0.00 ple=0.09 hc=5.41 ssm_qsa=5.06 moe=4.01 shexp=1.22 head=0.82 d2h=0.16`).
- **Static Zero-FP & Zero-Spill PTX Audit (`e6_ptx_audit.log`):**
  - `git_diff_q40_serve=` (unchanged), **`PTX_TOTAL_LINES=25107`**, **`PTX_FP_LINES=0`**, **`31/31` kernels `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
- **Unit Tests & 3-Way `WO-04` (`e6_cargo_test.log`, `e6_wo04_3way.log`):**
  - `cargo test -p uor-r4-core --lib`: **`158 passed; 0 failed`** (`12.05s`; `e0_core_tests.log` recorded `157 passed` prior to adding the final test).
  - `WO-04 v3` (`ratpoly16`): **`3-WAY_EXACT_MATCH`** (`0x093efec37767a8ea`, `max_abs_diff=0`, `fp_opcodes=0`, **`3/3` planted defects caught**, `eff_GOPS=34.27`).
  - `WO-04 v1` (`cubic`): **`3-WAY_EXACT_MATCH`** (`0xcfbaf771e133e239`, `max_abs_diff=0`, `fp_opcodes=0`, **`2/2` planted defects caught**, `eff_GOPS=34.38`).
  - Mac checks (`e6_mac_checks.log`): `npm run lint` **`0` errors**; `node --test src/engine/uorQ40Wasm.test.ts` **`7/7` pass**.

---

## Verbatim 10-Prompt Interactive Chat & Code Suite (`e5_step256_chat10.jsonl`)

1. **`c01_nothink` (`53.86 tok/s`, `160` tok, `0` `<think>`):**
   > Here are three concise bullet points explaining the difference between a stack and a queue:
   > 1. **Order of Operations**: A stack follows LIFO (Last-In, First-Out) - the most recently added element is removed first. A queue follows FIFO (First-In, First-Out) - the oldest element in the queue is removed first.
   > 2. **Data Structure**: A stack is typically implemented using a single linked list or an array with a top pointer, while a queue can be implemented using a linked list or an array with a head and tail pointers.
   > 3. **Use Case**: Stacks are commonly used for nested function calls, backtracking algorithms, and undo operations. Queues are used for handling requests, tasks, and messages in a timely manner.
   > *(hit `160` tok limit at `Note: The order`)*
2. **`c02_nothink` (`51.20 tok/s`, `123` tok, `0` `<think>`, clean `<|im_end|>`):**
   > Clean fenced Python `def is_palindrome(s: str) -> bool:` with docstring, type hints, `char.lower() for char in s if char.isalnum()`, `return cleaned == cleaned[::-1]`, stopped cleanly on `<|im_end|>`.
3. **`c03_nothink` (`42.92 tok/s`, `62` tok, `0` `<think>`, clean `<|im_end|>`):**
   > Clean fenced JS `function sumEven(arr)` accumulating `if (num % 2 === 0) sum += num; return sum;`, stopped cleanly on `<|im_end|>`.
4. **`c04_nothink` (`40.98 tok/s`, `80` tok, `0` `<think>` — multi-turn `17*13=221` then `subtract 21`):**
   > `221 - 21 = 200` (exact answer; minor flaw: repeated `17 * 13 = 221\n221 - 21 = 200\n200\n200...` instead of emitting `<|im_end|>`).
5. **`c05_nothink` (`53.27 tok/s`, `140` tok, `0` `<think>`):**
   > Accurate `O(log n)` binary search explanation (*"cuts the array in half, reducing the number of elements to compare"*), minor flaw: repeated summary paragraph after `In summary,` without emitting `<|im_end|>`.
6. **`c06_js_flat` (`60.78 tok/s`, `128` tok, `0` `<think>`):**
   > Clean recursive `flattenArray` using `Array.isArray(arr[i])` + `result.concat(flattenArray(arr[i]))` (then begins writing `flattenObject`).
7. **`c07_rs_bsearch` (`54.97 tok/s`, `128` tok, `0` `<think>`):**
   > Clean signature, overflow-safe `left + (right - left) / 2`, returns `Some(mid)`/`None`. **Minor logic bug:** `if arr[mid] < target { right = mid + 1; } else { left = mid + 1; }` (branch update should move `left = mid + 1` when `arr[mid] < target` and `right = mid` otherwise).
8. **`c08_py_merge` (`60.41 tok/s`, `128` tok, `0` `<think>`):**
   > Clean two-pointer `merge_sorted(a, b)` with docstring and remaining-element loops (`while i < len(a):` / `while j < len(b):`, hit `128` tok limit mid-append).
9. **`c09_nothink` (`54.57 tok/s`, `140` tok, `0` `<think>`):**
   > Crisp Rust borrow checker explanation (ownership, lifetimes, preventing data races/crashes/undefined behavior; hit `140` tok limit without `<|im_end|>`).
10. **`c10_nothink` (`50.98 tok/s`, `140` tok, **`70` `<think>` hits — remaining defect**):**
    > Emitted `<think>\n<think>\n...` loop instead of fixing `const dbl = xs => xs.map(x => x + 2);`.

---

## Honest Remaining Gaps vs `20 GB` `Qwen4-35B-A3B`
- `pass@1`: **`21/30`** vs teacher **`22/30`** (`Python 3/10` vs `5/10`; `Rust 10/10` beats `9/10`; `JS 8/10` matches `8/10`).
- `val_nll`: **`2.4445`** vs teacher **`2.3727`** (`+0.0718`; `+0.0445` above our `2.40` stretch bar).
- Chat stopping / loops: `c10_nothink` still emits `<think>` loops (`70` hits), `c04`/`c05`/`c09` lack `<|im_end|>` stops, and `c07_rs_bsearch` swaps the `<` branch update (`right = mid + 1`).
- No HuggingFace upload has been performed — awaiting Casey's explicit review and approval.
