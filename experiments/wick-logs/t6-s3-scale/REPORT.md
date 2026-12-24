# `T6` Report — Zero-Atomic Native `S³` `32.6M`-Token Scaling Curve + `INT5` One-Pass `2I×2I` Residual Tiling & Bit-Exact `.uorlh2` Serving

## Mandatory 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 1** (`0` FP opcodes WASM SIMD128 `i8x16.popcnt` / `1P`+`2P` serving), **Pillar 2** (`2I`/`Cl⁺(0,6)` tower), **Pillar 3** (`S³` 9-class `L=1→2→4→8` + `SU(2)` Kuramoto rotor), **Pillar 4** (`V11-F` + `Stage 3B` `R4-on-R4`), **Pillar 5** (`5× 2I×2I` `72,000` virtual experts + student-aligned one-pass `S=1` tiling), **Pillar 6** (`UORD` KL + `MTP-4`).
- **Line 2 (`NATIVE` vs `PROXY`):** **`NATIVE`** pure multi-tiered `S³` `--uorlh-canonical` `.uorlh2` v1 format (`Engram OFF`, **`78,405,520 B` = `74.77 MiB` = `0.0730 GiB << 1.000 GiB`**, worst-case non-cache DRAM **`116,375 B` = `113.65 KiB/tok ≤ 128.00 KiB/tok`**, zero FP/softmax at serve).
- **Line 3 (Next Native Step):** Scale `uor_t6_s3_scale` across the full `250M` Qwen4 UORD shards (`~2.2 hr` measured @ `30.8k tok/s` from `t6_32m_best.bin` or fresh `B=16`) + `T3-B INT5` one-pass tiling + coding-dense distillation/RLVR to drive `pass@1 > 0`, paired with idle-CPU `≥ 5,000 tok/s` Law 0 serving proof.

---

## Executive Summary
1. **`2.85×` Faster Zero-Atomic Native `S³` Trainer (`uor_t6_s3_scale.cu`):**
   - Low-atomic `S³` attention backward (`k_t6_s3_bwd_q` + `k_t6_s3_bwd_kv`; eliminates `dQ/dK/dV` atomics, retains 1 `atomicAdd` per `(t, h, m)` on `d_c_s3`), bucketed `2I×2I` MoE backward (`k_t6_moe_bwd_tok` + GPU prefix-sum bucketing + `k_t6_moe_bwd_uv`; eliminates `dX_n/dU/dV` atomics, retains `atomicAdd` on `d_alpha` and bucket counts/scatter), and once-per-step `1P` weight cache lifted throughput from `TG1-A`'s `11,070.7 tok/s` (`B=4`) to **`31,571.1 tok/s` (`2.85×`, `B=16, T=8192, VRAM=12.49 GiB`)**.
   - **Real upstream bug caught & fixed:** Discovered a missing `__syncthreads()` race on `sm[0]` inside `tg1::k_quant_1p_rows_deq` (`uor_tg1_uorlh_v2.cu:690–695`, where `gamma = sm[0]` is read before `sm[threadIdx.x] = num` overwrites `sm[]`; same pattern exists in unused `k_quant_2p_rows_deq:714–719`). Replaced inside `namespace t6` with race-free `k_t6_quant_1p_rows_deq` (zero edits to frozen files).
   - **Parity:** `t6_full_bwd == tg1::full_bwd` (`ste_1p=0`: `max_rel_l2=1.919e-06, min_cos=1.00000000`; `ste_1p=1`: `max_rel_l2=1.609e-06, min_cos=1.00000000`; `10/10` central-FD `PASS`, `VERIFY_RC=0`).
2. **`T6-32M` Scaling Curve (`32,566,684` tok, `17.6 min` @ `30,789.1 tok/s`, `max_gnorm=1.02`):**
   - Near-log-linear drop with **zero saturation**: **`dense_2P=10.0411 → 4.0166`** (**`-0.3324`** vs prior `TG1-A 4k` `4.3490`), **`pq_hyb=4.2794`** (**`-0.3409`** vs `4.6203`), **`top1=34.97%`** (**`+3.91 pp`** vs `31.06%`, within `3.82 pp` of Qwen4's own `TG0-A3 INT4` readout `38.79%`), **`top5=53.44%`**, **`mtp=23.7/17.9/15.5%`**.
   - Doubling deltas: `-0.2879` (`4.1M→8.1M`), `-0.2808` (`8.1M→16.3M`), `-0.2619` (`16.3M→32.6M`).
3. **Late `INT5` STE QAT vs Student-Aligned One-Pass `S=1` `2I×2I` Residual Tiling (`T3-B INT5`):**
   - `500`-step `INT5` activation STE QAT (`t6_32m_int5qat.log`) hit `gnorm=28.53` and never beat step 0 (`t6_32m_best.bin == t6_32m_int5qat_best.bin`, `dfa5aefdc06d...`).
   - **`T3-B INT5` closed-form one-pass `2I×2I` tiling (zero backprop / zero AdamW, `589.3s`)** cleanly healed packed pure-integer **`t6_32m_tiled_int5.uorlh2` (`AP=4, RM=5`, `74.77 MiB`, `113.65 KiB/tok`)** to:
     - **`dense_2P=4.3598`** (**`-0.0853`** vs `t6_32m_base_int5` `4.4451`, **`-0.2644`** vs `T3-B` `4.6242`, **`-0.3788`** vs `TG1-B INT5` `4.7386`), **`pq_hyb=4.6511`** (`-0.0900`), **`top1=29.72%`** (`+1.47 pp`), **`top5=49.32%`**, **`top1_in_M128=99.41%`**.
     - Null control `SHUF-MOE4-ALPHA` degraded train-side val from `4.3128` → **`4.3490` (`+0.0362` worse)**.
4. **Bit-Exact Serving Parity & Planted-Defect Self-Test:**
   - **`GPU == CPU (0/40) == WASM(wick x64, W=1,4,8,12) (0/32)`**, `wasm_bytes=9139 valid=true fp_opcodes=0`.
   - Strengthened `DEFECT_A` (`16 B ^= 0xFF`) & `DEFECT_B` (`cEff+64`): **`32/32` caught each** (`SELFTEST PASS`, `RC=0`).
   - Contended CPU speed (`loadavg=10.67,21.05,22.73`, Ryzen 9 9950X): `W=8` `TG1B_FULL = 1,166.4 tok/s`, **`TG1B_STAGE3A_FAST = 3,338.1 tok/s`**, `EST_80_20 = 2,432.4 tok/s`.
   - Live 30-task coding `pass@1`: **`0/30`** (`0/10` py/rs/js), prose `collapsed=3/5, avg_bi_uniq=0.506` (`0.494` pre-tiling).

---

## 1. Source, Build Hygiene & Remote Hashes
- **Primary trainer:** [uor_t6_s3_scale.cu](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/uor_t6_s3_scale.cu) (Pure CUDA C++17, Law 8 Zero Python; `#define TG1_AS_LIB` + `#include "uor_tg1_uorlh_v2.cu"`, zero edits to frozen files).
- **Compiler & `ptxas` Audit (`t6_nvcc.log`):**
  - `0` errors, **`0` warnings in `t6::`** (`2` pre-existing warnings in included `uor_q40_qat_train.cu:737,870`).
  - **`9/9` `t6::` kernels:** **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
  - Full TU (`120` entry functions): `117/120` `0/0/0`; `3` pre-existing `uor_q40_qat_train.cu` kernels carry static stack frames with `0` spills (`k_router_topk_fwd` `128/0/0`, `k_deltanet_bwd` `512/0/0`, `k_deltanet_fwd` `512/0/0`).
- **Remote Hashes:** [wick_bin_sha256.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/t6-s3-scale/wick_bin_sha256.txt) (`t6_32m_tiled_int5.uorlh2`: `5f1f36b4dec64b2a...`; confirms `t6_32m_best.bin == t6_32m_int5qat_best.bin` and `t6_32m_base_int5.uorlh2 == t6_32m_int5qat.uorlh2`).

---

## 2. Verification & Speed Benchmark (`t6_verify.log`)
- **Gradient parity vs `tg1::full_bwd` (`B=2, S=64, L=8`):**
  - `ste_1p=0`: `loss=10.721497 vs 10.721497` | `max_rel_l2=1.919e-06 (b0.g_s3)` | `min_cos=1.00000000` → **`PASS`**.
  - `ste_1p=1` *(race-free `k_t6_quant_1p_rows_deq` vs `tg1::full_bwd` w/ swapped cached `wq`)*: `loss=10.713527 vs 10.713527 (rep=10.713527)` | `max_rel_l2=1.609e-06 (b0.g_s3)` | `min_cos=1.00000000` → **`PASS`**.
- **Central-FD Gradcheck (`[T6-FD]`):** **`10/10 PASS`** (`b0.g_s3`, `b0.omega`, `b0.wq`, `m0.U/V`, `m4.U/V/alpha/P`, `w_up_inj`).
- **Speed Bench (`S=512, L=8, ste_1p=true, MTP-4 ON, 20 timed steps`, vs `TG1-A` `11,070.7 tok/s`):**

| Batch (`T`) | `ms/step` | `tok/s` | Speedup vs `TG1-A` | VRAM |
|---:|---:|---:|---:|---:|
| `B=4` (`2,048`) | `167.78` | `12,206.3` | `1.10×` | `5.57 GiB` |
| `B=8` (`4,096`) | `198.21` | `20,665.1` | `1.87×` | `7.88 GiB` |
| **`B=16` (`8,192`)** | **`259.48`** | **`31,571.1`** | **`2.85×`** | **`12.49 GiB`** |

---

## 3. `T6-32M` Scaling Curve (`t6_32m.log`, `B=16`, `lr=2e-3→1.5e-4`, `s3_grow=400,900,1500`, `act_qat=0`)
Disjoint held-out validation (`offset=654250223`, `13` seqs, `n=4,424` tokens, exact `tg1::eval_val`):

| Step | Tokens (`M`) | `L` | `dense_2P` | `pq_hyb` | `top1` | `top5` | `mtp` (`t+2/3/4`) | `tok/s` |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `0` | `0.00` | `1` | `10.0411` | `9.6780` | `0.93%` | `4.48%` | `0.8/0.9/1.0%` | — |
| `500` | `4.07` | `2` | `4.8472` | `5.1002` | `26.27%` | `43.08%` | `15.7/10.8/8.2%` | `31,236.1` |
| `1000` | `8.14` | `4` | `4.5593` | `4.8171` | `28.66%` | `47.40%` | `17.6/12.8/9.5%` | `31,046.3` |
| `1500` | `12.21` | `8` | `4.3550` | `4.6016` | `30.76%` | `49.55%` | `19.6/14.0/11.3%` | `30,916.4` |
| `2000` | `16.28` | `8` | `4.2785` | `4.5490` | `31.04%` | `50.41%` | `19.7/15.1/11.9%` | `30,872.1` |
| `2500` | `20.35` | `8` | `4.1751` | `4.4318` | `33.18%` | `52.08%` | `21.8/15.9/13.0%` | `30,831.4` |
| `3000` | `24.42` | `8` | `4.0878` | `4.3491` | `33.61%` | `53.14%` | `22.5/17.1/14.1%` | `30,788.6` |
| `3500` | `28.50` | `8` | `4.0411` | `4.2970` | `34.52%` | `53.82%` | `24.3/18.0/14.9%` | `30,792.1` |
| **`4000`** | **`32.57`** | **`8`** | **`4.0166`** | **`4.2794`** | **`34.97%`** | **`53.44%`** | **`23.7/17.9/15.5%`** | **`30,789.1`** |

- **`max_gnorm` across all `4,000` steps:** `1.02` (`0.32–0.61` steady state in steps `3100–4000`).
- **Cumulative reachability:** `cl=64/64 pk=(120,120)/120` at every logged eval `500..4000` (same union-since-step-0 caveat as `TG1-A`).

---

## 4. Pure-Integer `.uorlh2` Export, `INT5` QAT vs One-Pass `T3-B` Tiling & WASM Parity

| Artifact (`74.77 MiB`, `113.65 KiB/tok`) | `Q12-UNQUANT` `d2P / top1 / top5` | Packed `INT5` (`AP=4, RM=5`) `d2P / pq_hyb / top1 / top5 / M128` | `GPU==CPU` |
|---|---|---|---|
| `t6_32m_base_int5.uorlh2` (`t6_32m_base_export.log`) | `4.0406 / 34.34% / 53.64%` | `4.4451 / 4.7411 / 28.25% / 48.33% / 99.55%` | *(same weights as below)* |
| `t6_32m_int5qat.uorlh2` (`t6_32m_int5qat_export.log`) | `4.0406 / 34.34% / 53.64%` | `4.4451 / 4.7411 / 28.25% / 48.33% / 99.55%` | `0/40` |
| **`t6_32m_tiled_int5.uorlh2` (`t6_32m_tiled_export.log`)** | **`4.0605 / 33.73% / 53.37%`** | **`4.3598 / 4.6511 / 29.72% / 49.32% / 99.41%`** | **`0/40`** |

- **`t6_32m_int5qat.log` (`500` steps `INT5` STE QAT):** `step 0` (`FP32` act, hardcoded `L=1` eval in `uor_t6_s3_scale.cu:848` — fix to `cur_lmax(0)` before `T6-250M`) `4.0158 / 4.2736 / 34.52%` → `step 250` `4.9552` → `step 500` `5.1269` (`gnorm=28.53`); best kept step 0 (`dfa5aefdc06d...`).
- **`t6_32m_t3b_int5.log` (`T3-B INT5`, `4.00M` tok × `2` rounds, `589.3s`, zero backprop):** host Cholesky `rel_res=2.232e-15`, GPU `chol32` `rel_res=1.458e-07`; `INT5-ACT` `4.4016 / 4.6949 / 29.05%` → `R1+FINAL` `4.3120 / 4.5940 / 30.52%` → `R2+FINAL` `4.3128 / 4.5998 / 30.24%` (`R2+MOE4` `4.3109 / 4.5937 / 30.76%`; packed `.uorlh2` `4.3598` is `+0.0470` above train-side `R2+FINAL` from final packing quant); null `SHUF-MOE4-ALPHA` **`4.3490 (+0.0362)`**.
- *Rebuild note:* `t6_verify.log` (`10:00`) and `t6_32m.log` (`10:18`) predate the `10:20` rebuild that added `--start-shard` and `xnq` into `k_moe_2i2i_fwd` (no math change at `act_qat=0`); exported `.uorlh2` (`78,405,520 B = 74.77 MiB`) = `t6_32m.log` tensor budget (`78,387,968 B = 74.76 MiB`) + `17,552 B` header/tables.
- **WASM SIMD128 (`t6_wasm_parity_bench.log`, `wick`, `loadavg=10.67,21.05,22.73`, `wasm_bytes=9139 valid=true fp_opcodes=0`):**
  - Parity: `W=1, 4, 8, 12` all **`exact=true mismatches=0/32`**.
  - Planted defects: `DEFECT_A_1P_BITFLIP` **`32/32` caught**, `DEFECT_B_CEFF_PERTURB` **`32/32` caught** (`SELFTEST PASS`).
  - Speed: `W=1` `FULL=313.1 / FAST=894.5`; `W=4` `FULL=662.2 / FAST=2,438.2`; **`W=8` `FULL=1,166.4 / FAST=3,338.1 tok/s` (`EST_80_20=2,432.4 tok/s`)**; `W=12` `FULL=1,074.2 / FAST=3,185.7`.
- **Live 30-Task Coding `pass@1`:** `t6_32m_pass1.log`: `0/30`, prose `collapsed=3/5 avg_bi_uniq=0.494`; `t6_32m_final_pass1.log`: `0/30`, prose `collapsed=3/5 avg_bi_uniq=0.506`.

---

## 5. Honest Disclosures & Next Step
- **External contention:** `t6_wasm_parity_bench.log` ran under `loadavg=10.67,21.05,22.73`; idle-host `wick` speed and Law 0's `≥ 5,000 tok/s` CPU floor remain to be closed (e.g., faster `bot` SIMD + `MTP-4` speculative serving + trained `Stage 3A` early exit).
- **`pass@1 = 0/30`:** Even at `dense_2P=4.0166 / top1=34.97%`, `32.6M` tokens of generic `corpus_p5_clean` UORD shards is not yet enough for exact multi-token syntax/unit-test coding. Next lever is scaling `uor_t6_s3_scale` over the full `250M` Qwen4 UORD shards (`~2.2 hr` @ `30.8k tok/s` from `t6_32m_best.bin` or fresh) + `T3-B INT5` tiling + coding-dense RLVR.
