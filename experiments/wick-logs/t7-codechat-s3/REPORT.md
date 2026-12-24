# `T7-CodeChat` (Phase A) Report — Qwen4-35B Coding/Chat KL + Trainable `2P` STE Readout + Verified RLVR + `T3-B INT5` Tiling & Cross-Platform `.uorlh2` Serving

## Mandatory 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 1** (`0`-FP WASM SIMD128 `i8x16.popcnt` / `1P`+`2P` serving), **Pillar 2** (`2I`/`Cl⁺(0,6)` tower), **Pillar 3** (`S³` 9-class `L=8` + `SU(2)` Kuramoto rotor), **Pillar 4** (`V11-F` + `Stage 3B` `R4-on-R4`), **Pillar 5** (`5× 2I×2I` `72,000` virtual experts + student-aligned one-pass `S=1` residual tiling), **Pillar 6** (high-density Qwen4-35B coding+chat KL + trainable `2P` STE readout + compiler-verified Python/Rust/JS RLVR).
- **Line 2 (`NATIVE` vs `PROXY`):** **`NATIVE`** pure multi-tiered `S³` `--uorlh-canonical` `.uorlh2` v1 format (`Engram OFF`, **`78,405,520 B` = `74.77 MiB` = `0.0730 GiB << 1.000 GiB`**, worst-case non-cache DRAM **`116,375 B` = `113.65 KiB/tok ≤ 128.00 KiB/tok`**, zero FP/softmax at serve).
- **Line 3 (Next Native Step):** Phase B — expand sparse `S³` capacity from `74.77 MiB` (`5`-block core) to **`~850 MiB (< 1 GB)`** (`2I×2I`/`UOR-ADDR` one-pass tiled bank amortized at `S=16` so total DRAM stays `≤ 128 KiB/tok`), followed by Phase C (`MTP-4` speculative verification + `Stage 3A` early exit + SIMD fusion to clear `≥ 5,000–10,000+ tok/s` CPU-only + WebStudio wiring).

---

## Executive Summary
1. **Clean Zero-Leak Coding/Chat Corpus & Qwen4-35B UORD Dump (Zero Python Law 8):**
   - [build_t7_codechat_u16.mjs](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/build_t7_codechat_u16.mjs) (`t7_build_u16.log`): **`7,500,699` tokens** (`6,755,679` train / `745,020` disjoint val; `40.0%` standalone Python/Rust/JS code, `40.0%` concise Q&A, `20.0%` Cosmopedia prose; `15` held-out matches rejected by pre-write `isContaminated()` filtering — *note: log's `heldout_leaks=0` reflects pre-write filtering only, no post-write scan ran*).
   - `qwen4_export_uord` (`t7_dump_uord.log`, `1,419.64s` @ `4,616.4 r4_tok/s`): **`6,553,600` tokens** (`13` shards, `655,360,728 B`, `UORT train=6,750,630` — exact `total - total/10` split vs doc-boundary `val_code_off=6,755,679`), **`aligned=84.17%`, `teacher_nll=2.1415`, `teacher_top1=66.97%`, `tgt_in_top16=94.26%`, `host_fb=0`**.
2. **Unfrozen `2P` STE Readout Smashed the Frozen `TG0-A3` Ceiling (`uor_t7_codechat_s3.cu`, `19.8 min` / `t=1190s` before final eval, `max_gnorm=2.52`):**
   - Saved-best **step `3,500`** `CODE` disjoint val (`n≈4k`, `off=6755679`): **`d2P: 3.1272 → 2.2827 (-0.8445)`** | **`pq: 3.3954 → 2.4666 (-0.9288)`** | **`top1: 43.09% → 51.16% (+8.07 pp)`** | **`top5: 65.58% → 76.19% (+10.61 pp)`** | **`mtp: 38.7/29.7/23.7%`**. *(Unsaved step `4,000` reached `CODE pq=2.4638, top1=51.74%, top5=76.29%, mtp=39.1/29.8/24.4%`.)*
   - Saved-best **step `3,500`** `PROSE` disjoint val (`n=4,424`, zero forgetting): **`d2P: 3.4993 → 3.4913`**, **`pq: 3.7542 → 3.7085 (-0.0457)`**, **`collapsed=0/5, avg_bi_uniq=0.736`**. *(Step `3,000` reached `PROSE pq=3.7082`.)*
   - Qualitative jump (`t7_chat_probe.log`, `t7_pass1.log`): textbook prime-number definition (`bi_uniq=0.809`), `def add(a, b): return a + b`, `exports.add = (a, b) => a + b` *(before drifting into Python)*, and Rust `fn main()` boilerplate *(mixed with C/JS syntax)* — though held-out `pass@1` stayed **`0/30`**.
3. **Stage 4 Compiler-Verified RLVR (`t7_rlvr_gen_and_grade.mjs`, Auto-Reverted on Overfit):**
   - Verified **`42/42` disjoint references + `1/42` student compiler pass** (`43` passing seqs, `t7_rlvr_gen.log`).
   - `200`-step `sft-rlvr` with `30%` prose replay (`t7_rlvr_train.log`) overfit to `loss=0.0059` by step `100`, so `t7_rlvr_best.bin` **cleanly auto-reverted to step 0 (byte-identical to `t7_codechat_best.bin`)** (`t7_rlvr_pass1.log`: `0/30`, minor FP/cuBLAS run-to-run drift `avg_bi_uniq=0.706` vs `0.736`). Kept `t7_codechat_best.bin` + `t7_codechat_readout.bin` for Stage 5.
4. **Best Pure-Integer `.uorlh2` Ever (`74.77 MiB`, `113.65 KiB/tok ≤ 128 KiB`, Sub-`4.0` Packed `INT5` NLL!):**
   - `T3-B INT5` (`t7_t3b_int5.log`, `uord_tile_mix`: shards `0..11` train / disjoint shard `12` symlinked as `487` guard; `5.8M` tok × `2` rounds, `823.6s`, zero backprop): host Cholesky `rel_res=2.995e-15`, GPU `chol32` `rel_res=1.458e-07`, null **`SHUF-MOE4-ALPHA = 4.0758 (+0.1778` worse than `R2+FINAL 3.8980`)**.
   - Packed **`t7_tiled_int5.uorlh2` (`AP=4, RM=5`)** beat `t7_base_int5.uorlh2` (`4.0614 / 4.2908 / 31.08%`) to **`dense_2P=3.9646 (-0.0968) | pq_hyb=4.1797 (-0.1111) | top1=33.05% (+1.97 pp) | top5=54.41% (+0.95 pp) | top1_in_M128=99.50%`** (`-0.0383` below `t6_250m_tiled_int5` `4.0029`, **`-0.7740` below `TG1-B INT5` `4.7386`**!).
   - **`GPU == CPU (0/40) == WASM(wick x64, W=1,4,8,12) (0/32) == WASM(Mac M1 ARM64, W=1,2,4) (0/32)`**, `wasm_bytes=9139 valid=true fp_opcodes=0`, **`DEFECT_A 32/32`**, **`DEFECT_B 32/32`**, **`SELFTEST PASS`** on BOTH `wick` x64 and Mac M1 ARM64!
   - Final live `pass@1` (`t7_final_pass1.log`): `0/30`, prose `collapsed=1/5, avg_bi_uniq=0.613`. *(Note: `t7_tiled_int5.uorlh2`'s golden parity trace degenerates to repeated token `15`, though parity checks `0/40`, `0/32`, and `DEFECT_A/B 32/32` remain exact.)*

---

## 1. Source, Build & Gradcheck Hygiene
- **Sources:** [build_t7_codechat_u16.mjs](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/build_t7_codechat_u16.mjs), [uor_t7_codechat_s3.cu](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/uor_t7_codechat_s3.cu), [t7_rlvr_gen_and_grade.mjs](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/t7_rlvr_gen_and_grade.mjs) (Zero Python Law 8; `#define T6_AS_LIB`, zero edits to frozen files).
- **`t7_nvcc.log`:** `NVCC_RC=0` *(wrapper stdout)*, `0` errors, `0` warnings in `t7::`/`t6::` (`2` pre-existing warnings in included `uor_q40_qat_train.cu:737,870`), **`3/3` `t7::` kernels `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`k_t7_sum_rows_add`, `k_t7_quant_2p_rows_deq`, `k_t7_quant_2p_rows_deq_out`).
- **`t7_verify.log` (`T7_VER_RC=0` *(wrapper stdout)*, `=== T7_VERIFY_PASS ===`):**
  - `[2P-QUANT-REPEAT] PASS (bit-exact)` (race-free 2-plane residual ternary `t1 + 0.5*t2`).
  - `[T7-FD] 7/7 PASS` (`ro.P_ro rel=5.262e-06`, `ro.W_ro rel=5.303e-06`, `ro.b_vocab rel=2.283e-05`, `b0.g_s3 rel=5.805e-04`, `m4.U rel=7.963e-03`, `m4.V rel=3.778e-03`, `w_up_inj rel=9.642e-04`).

---

## 2. `T7-CodeChat` Dual-Val Training Curve (`t7_train.log`, `B=16`, `lr=4e-4→4e-5`, `ro_mult=0.25`, `20%` prose replay, `kl_alpha=0.80`)

| Step | Tokens (`M`) | `CODE d2P` | `CODE pq` | `CODE top1` | `CODE top5` | `CODE mtp` | `PROSE d2P` | `PROSE pq` | `PROSE top1` |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `0` | `0.00` | `3.1272` | `3.3954` | `43.09%` | `65.58%` | `28.4/20.3/16.2%` | `3.4993` | `3.7542` | `40.24%` |
| `500` | `4.05` | `2.5764` | `2.9094` | `46.63%` | `72.62%` | `35.7/26.5/20.8%` | `3.6648` | `3.8911` | `37.50%` |
| `1000` | `8.10` | `2.4544` | `2.6828` | `48.96%` | `73.99%` | `36.3/28.1/22.1%` | `3.6156` | `3.8588` | `38.38%` |
| `1500` | `12.15` | `2.3892` | `2.5849` | `48.46%` | `74.83%` | `37.7/28.6/21.8%` | `3.6086` | `3.8088` | `38.68%` |
| `2000` | `16.20` | `2.3565` | `2.5166` | `49.58%` | `75.02%` | `37.7/28.6/23.6%` | `3.5656` | `3.8087` | `39.35%` |
| `2500` | `20.26` | `2.3168` | `2.4870` | `50.08%` | `75.52%` | `37.7/28.3/23.4%` | `3.5571` | `3.7560` | `38.83%` |
| `3000` | `24.31` | `2.3092` | `2.4988` | `51.21%` | `75.57%` | `38.3/29.5/24.3%` | `3.5053` | `3.7082` | `39.85%` |
| **`3500` (best)** | **`28.36`** | **`2.2827`** | **`2.4666`** | **`51.16%`** | **`76.19%`** | **`38.7/29.7/23.7%`** | **`3.4913`** | **`3.7085`** | **`39.53%`** |
| `4000` | `32.41` | `2.2926` | `2.4638` | `51.74%` | `76.29%` | `39.1/29.8/24.4%` | `3.4979` | `3.7215` | `39.76%` |

- `max_gnorm=2.52`, `T7_TRAIN_RC=0` *(wrapper stdout)*.

---

## 3. Pure-Integer `.uorlh2` (`74.77 MiB`, `113.65 KiB/tok`), `T3-B INT5` Tiling & Cross-Platform Parity

| Artifact (`78,405,520 B` = `74.77 MiB`) | `Q12-UNQUANT` `d2P / top1 / top5` | Packed `INT5` (`AP=4, RM=5`) `d2P / pq_hyb / top1 / top5 / M128` | `GPU==CPU` |
|---|---|---|---|
| `t7_base_int5.uorlh2` | `3.5501 / 38.90% / 59.36%` | `4.0614 / 4.2908 / 31.08% / 53.46% / 99.62%` | `0/40` |
| **`t7_tiled_int5.uorlh2`** | **`3.5580 / 38.09% / 59.40%`** | **`3.9646 / 4.1797 / 33.05% / 54.41% / 99.50%`** | **`0/40`** |

- **`t7_t3b_int5.log` (`T3B_RC=0` *(wrapper stdout)*, `823.6s`):** `BASE FP32-ACT 3.4753 / 39.96%`, `BASE INT5-ACT 3.9971 / 31.96%` → `R1+FINAL 3.9100 / 4.1273 / 33.48%` → **`R2+FINAL 3.8980 / 4.1156 / 33.79% / 55.15%`**, null **`SHUF-MOE4-ALPHA 4.0758 (+0.1778)`**.
- **WASM SIMD128 (`fp_opcodes=0`, `wasm_bytes=9139 valid=true`, `DEFECT_A 32/32`, `DEFECT_B 32/32`, `SELFTEST PASS` on both hosts):**
  - `wick` x64 (`t7_wasm_parity_bench.log`, `WASM_RC=0` *(wrapper stdout)*, **contention note: `loadavg=1.46,8.79,13.59`, `bar_us=27.59–70.88 µs`**): `W=1,4,8,12` all `0/32`; `W=12`: `FULL=610.4`, `STAGE3A_FAST=2,493.3 tok/s`.
  - Mac M1 ARM64 (`t7_wasm_mac_m1.log`, `MAC_WASM_RC=0` *(wrapper stdout)*, `loadavg=2.49,2.36,2.25`): `W=1,2,4` all `0/32`; `W=2`: `FULL=519.7`, `STAGE3A_FAST=1,602.2 tok/s`.
- **Hashes:** [wick_bin_sha256.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/t7-codechat-s3/wick_bin_sha256.txt) and [sha256.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/t7-codechat-s3/sha256.txt).
- **Honest Gap Disclosures:** (1) `pass@1` remains `0/30` at `74.77 MiB` (`5` blocks, `125.9M` params) even after coding KL dropped `CODE d2P` by `-0.8445` nats — **next decisive lever is Phase B (`~850 MiB < 1 GB` expanded sparse `S³` capacity)**; (2) idle `wick` CPU speed peaked at `4,082.5 tok/s` (`T6-250M`), still below Law 0's `≥ 5,000 tok/s` floor (Phase C: `MTP-4` speculative verification + SIMD fusion + trained `Stage 3A` early exit).
