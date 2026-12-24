# `T4`: One-Pass Qwen4-35B Layer-by-Layer Spherical-Harmonic Projection & Capacity Audit

**Status:** `NATIVE` (exact `.uorlh2` v1 format, Engram OFF, **`78,405,520 B` = `74.77 MiB` = `0.0730 GiB << 1.000 GiB`**, worst-case DRAM **`116,375 B` = `113.65 KiB/tok ≤ 128 KiB`**, zero FP/softmax at serve, **zero backprop / zero AdamW states**).

## 3-Line North-Star Alignment Check (Law 6)
- **Pillars advanced:** Pillars 1, 2, 3, 4, 5, 6 (`Z/256Z` `1P/2P`, `S³ ≅ SU(2)` 9-class `χ₀..χ₈` + Sobolev, `SU(2)` Lie rotor/`S¹` Kuramoto, `V11-F` delta-rule memory, `Cl⁺(0,6)` 64-frame multi-tier reuse, `Stage 3B` `R4-on-R4`, `5× 2I×2I` `72,000` virtual experts, one-pass zero-backprop Qwen4-35B layer projection).
- **Classification:** `NATIVE` (direct `.uorlh2` v1 container & bit-exact `GPU == CPU == WASM` serving path; no proxy format).
- **Next native step:** Replace unweighted `H^(40)` L2 MSE targets with **logit-weighted / `TG0-A3`-projected targets** (and capture post-`hc_ffn_norm` activations if testing `TG0-B2 v2` verbatim `6.44B` Qwen4 experts natively), so one-pass `S³` projection sharpens `top1` / `pq_hyb` / coding `pass@1` rather than matching broad variance alone.

---

## 1. Build, Spills & Disjoint Teacher Trajectory Capture
- **Source:** [uor_t4_qwen_s3_proj.cu](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/uor_t4_qwen_s3_proj.cu) (Pure CUDA C++17, zero Python, zero modifications to frozen `UORQ40` / `tg0b2` / `tg0a3` / `uor_tg1_uorlh_v2.cu`).
- **Build & Spills (`t4_nvcc.log`):** Build exited `0` (rc printed in wrapper log, not in `t4_nvcc.log`), **`0` errors**, **`0` warnings in `uor_t4_qwen_s3_proj.cu`** (`2` pre-existing warnings in included `uor_q40_qat_train.cu:737,870`), **`ALL 25/25` `t4::` kernels verified `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (3 included `uor_q40_qat_train.cu` kernels have stack frames `128–512 B` with `0` spills).
- **Solver Self-Checks (`t4_full_s3_int5.log`):**
  - Host double-precision Cholesky (`512×512 H_z⁻¹`): **`rel_res=2.130e-15`** (`< 1e-12`).
  - GPU batched `32×32` Cholesky (`k_t4_batched_chol32`): **`rel_res=1.458e-07`** (`< 1e-5`).
- **`dump-traj` (`t4_dump_traj.log`, split loops sum `299.9s` = `11.9 + 16.7 + 271.3s`, `483.1 tok/s` train, 6 boundaries `{0,8,16,24,32,40}` in `FWHT_2048` `__half`):**
  - Mandatory `TG0-A3` `INT4` oracle self-check: **`dense_2P=3.2696` (ref `3.2641`), `pq_hyb=3.4836` (ref `3.4708`), `top1=38.79%` (ref `39.20%`), `top1_rec=99.66%` — PASS**.
  - `traj_val.bin`: `offset=654,250,223`, `13` seqs, `total_T=4,496`, **`n_valid=4,424`** (strictly held-out).
  - `traj_guard.bin`: `offset=500,000,000`, `16` seqs, `total_T=8,192`, **`n_valid=8,176`** (guard-only).
  - `traj_train.bin`: `offset=0`, `256` seqs, `total_T=131,072`, **`n_valid=130,816`**, `3,222,800,436 B` (`3.00 GiB`).

---

## 2. Equal-Data Controlled Ablation (Zero Backprop, Zero AdamW, `130,816` Teacher Tokens)

*(Disclosure: `pca-null` uses the old `T3-A` PCA `Q/K/V`, dummy `g_s3`/`V11-F`, and **static** `Cl⁺(0,6)` frames `{0,7,15,31}`; `full-s3` uses cross-cov `Q/K` + ridge `V` + `9×9` Sobolev `S³` `g_s3` + Lie rotor/Kuramoto + per-head `V11-F` decay sweep + **fitted dynamic** `Cl⁺(0,6)` 64-frame routing.)*

### A. Training-Side Held-Out Val (`n=4,424`, `t4_pca_null_int5.log`, `t4_full_s3_int5.log`, `t4_full_s3_int4.log`)
| Variant | Wall | `dense_2P` | `pq_hyb` | `top1` | `top5` | `top1_rec` | `H40_mse` | `H40_cos` | Null (`SHUF-MOE4-ALPHA`) |
|---|---|---|---|---|---|---|---|---|---|
| `T4 pca-null` (`INT5`) | `30.4s` | `8.3652` | `8.2272` | `3.14%` | `9.22%` | `100.00%` | `6.94304` | `0.5373` | `8.4867` (`+0.1215`) |
| **`T4 full-s3` (`INT5`)** | **`37.9s`** | **`7.5665` (`-0.7987`)** | **`7.6518` (`-0.5754`)** | **`5.20%`** *(pre-GN `6.19%`)* | **`16.46%` (`+7.24 pp`)** | `99.98%` | **`5.13797` (`-26.0%`)** | **`0.6784` (`+0.1411`)** | `7.8880` (`+0.3215`) |
| **`T4 full-s3` (`INT4`)** | **`43.2s`** | **`7.5384` (`-0.8268`)** | **`7.6246` (`-0.6026`)** | **`5.02%`** *(pre-GN `5.81%`)* | **`16.09%` (`+6.87 pp`)** | `99.98%` | **`5.05490` (`-27.2%`)** | **`0.6847` (`+0.1474`)** | `7.8526` (`+0.3143`) |

### B. Packed Pure-Integer `.uorlh2` Export Eval (`78,405,520 B` = `74.77 MiB`, `113.65 KiB/tok`, `t4_export_eval.log`)
| Packed `.uorlh2` Binary | `AP/RM` | `dense_2P` | `pq_hyb` | `top1` | `top5` | `top1_in_M128` | Notes |
|---|---|---|---|---|---|---|---|
| `T3-A` zero-grad ref (from blank) | `3/3` | `8.3109` | `8.2476` | **`8.59%`** | **`18.83%`** | `97.22%` | `719.9s`, readout KL+CE target |
| `t4_pca_null_int5.uorlh2` | `4/5` | `7.9260` | `8.8924` | `2.74%` | `12.14%` | `100.00%` | `30.4s`, static `Cl⁺(0,6)` |
| **`t4_full_s3_int5.uorlh2`** | `4/5` | **`7.7136`** | **`8.5282`** | `3.80%` | `14.65%` | `99.95%` | **`-0.2124` vs null, `-0.5973` vs `T3-A`** |
| **`t4_full_s3_int4.uorlh2`** | `3/3` | **`7.6832`** | **`8.4946`** | `4.11%` | `14.38%` | `100.00%` | **`-0.2428` vs null, `-0.6277` vs `T3-A`** |
| `TG1-A` FP32 STE ref (`4k` SGD) | FP32 | `4.3490` | `4.6203` | `31.06%` | `48.76%` | — | `8.14M` tok w/ backprop |

### C. Key Mechanism Diagnostics (`t4_full_s3_int5.log`, `t4_full_s3_int4.log`)
- **Real `S³` harmonic `L=8 > L=1` + Kuramoto lift (`L=1` baseline at `lam_sob=1e-2`, `L=8` selected `lam_sob=1e-3`):**
  - `INT5 bot->H8`: `R²(L=1)=0.26552 → R²(L=8)=0.26717` (`E(l≥2)=10.8%`), `kura_k=0.15 → 0.27059`.
  - `INT5 up_m0->H16`: `R²(L=1)=0.47996 → R²(L=8)=0.54608` (**`+0.06612`**), `kura_k=0.05 → 0.57833`.
  - `INT4 up_m0->H16`: `R²(L=1)=0.53664 → R²(L=8)=0.59719` (**`+0.06056`**), `kura_k=0.05 → 0.60971`.
  - `INT5 up_m1->H24`: `R²(L=1)=0.09376 → R²(L=8)=0.09922` (`+0.00545`), `kura_k=0.05 → 0.10205`.
  - `top0->H32` and `top1->H40` stayed largely low-order (`E(l≥2)=0.1–0.5%`, `dR²=+0.0001..+0.0003`).
- **`Cl⁺(0,6)` 64-frame routers:** **`64/64` active frames** pre-`1P` quantization on ALL 4 Upper-R4 macro-blocks (`INT5 ent = 3.475..3.799`, max `4.159`).
- **`V11-F` multi-scale decays:** Swept `sigmoid(graw) = lam ∈ [0.500, 0.997]` → effective `k_v11f_fwd` decay `gamma = 0.85 + 0.145 * lam` spanned **`0.9225` to `0.9946`** per head (`top1->H40` selected `lam=0.997` / `gamma=0.9946` on **`7/16` heads in `INT5`**, **`9/16` in `INT4`**).
- **`2I×2I` active experts:** `1,524–2,137 / 14,400` in chunk-rate Upper-R4 (`T=512`), `9,031–9,624 / 14,400` in token-rate `moe4` (`T=8,192`); `moe4` alone dropped `guard_mse` `9.68368 → 6.09171` (`-3.59197`).

---

## 3. Bit-Exact Parity, Zero-FP WASM & Live 30-Task Coding `pass@1`
- **Parity (`t4_parity_gpu_cpu.log`, `t4_parity_gpu_cpu_int4.log`, `t4_wasm_wick.log`):**
  - `t4_full_s3_int5.uorlh2`: **`GPU == CPU (0/40) == WASM(wick x64, W=1,4,8,12) (0/32)`**, **`wasm_bytes=9139 valid=true fp_opcodes=0`**.
  - `t4_full_s3_int4.uorlh2`: **`GPU == CPU (0/40)`**.
  - Planted-defect self-test: `DEFECT_A_1P_BITFLIP` **`6/32` caught**, `DEFECT_B_CEFF_PERTURB` **`32/32` caught** → **`[SELFTEST] caught_A=true caught_B=true => PASS`**.
- **Single-Stream CPU-Only Throughput (`wick`, AMD Ryzen 9 9950X, `loadavg=15.01,15.51,9.48`):**
  - `W=8`: **`TG1B_FULL = 1,239.0 tok/s` (`807.1 µs`)**, **`TG1B_STAGE3A_FAST = 4,070.2 tok/s` (`245.7 µs`)**, `EST_80_20 = 2,793.5 tok/s` (still below Law 0 `≥ 5,000 tok/s` floor, though measured under heavy external `loadavg=15.01`).
- **Live 30-Task Coding `pass@1` & Prose Check (`t4_full_s3_int5_pass1.log`, `t4_full_s3_int5.bin`):**
  - **`pass@1 = 0/30 (0.0%)`** (`python: 0/10, rustc: 0/10, node: 0/10`).
  - Prose: **`collapsed=5/5, avg_bi_uniq=0.089`** (greedy decoding collapses into `"and"`/`"the"` repeats).

---

## 4. Capacity Audit (`t4_capacity_audit.log`, `val n=4,424`)
| Tier / Oracle | `mse` | `cos` | `R²` | Notes |
|---|---|---|---|---|
| `T4` `bot (emb->H8) [cas]` | `0.19727` | `0.4942` | `0.2363` | `74.77 MiB` `INT5` |
| `T4` `top0 (H24->H32) [TF]` | `0.36681` | `0.4204` | `-0.0050` | Teacher-forced |
| `T4` `top0 (inj->H32) [cas]` | `0.32711` | `0.4062` | `0.1037` | Cascaded |
| `T4` `moe4 (H32->H40) [TF]` | `6.94774` | `0.6138` | `0.2685` | Teacher-forced |
| `T4` `moe4 (top0->H40) [cas]` | `6.23027` | `0.5903` | `0.3440` | Cascaded |
| `T4` `top1 (H32->H40) [TF]` | `6.35207` | `0.6083` | `0.3312` | Teacher-forced |
| `T4` `top1 (m4->H40) [cas]` | `5.41839` | `0.6556` | `0.4295` | Cascaded |
| **`T4` `final affine->H40 [cas]`** | **`5.13583`** | **`0.6786`** | **`0.4593`** | **45.9% of `H^(40)` variance** |
| `TG0-B2 v2` `L08 (BW16, top1/top8)` | `0.29292 / 0.29282` | `0.0291 / 0.0348` | `0.0008 / 0.0012` | **Caveat:** pre-HC-norm FWHT `H^(b)` |
| `TG0-B2 v2` `L18 (BW16, top1/top8)` | `0.22632 / 0.22624` | `0.0156 / 0.0242` | `0.0002 / 0.0006` | **Caveat:** 8-layer delta target |
| `TG0-B2 v2` `L28 (BW16, top1/top8)` | `0.33942 / 0.33875` | `0.0364 / 0.0575` | `0.0013 / 0.0033` | **Caveat:** not post-`hc_ffn_norm` |
| `TG0-B2 v2` `L38 (E8, top1/top8)` | `9.00438 / 9.00040` | `0.0136 / 0.0250` | `0.0002 / 0.0006` | **Caveat:** not post-`hc_ffn_norm` |

## 5. Brutally Honest Diagnosis & Open Gaps
1. **Why Option 2 (`full-s3`) succeeded scientifically:** Adding closed-form cross-cov `Q/K`, ridge `V`, `9×9` Sobolev `S³` harmonic filter `g_s3`, Lie rotor/Kuramoto, `V11-F` multi-scale decays, and fitted `64/64` `Cl⁺(0,6)` routing cleanly beat `pca-null` (`dense_2P -0.7987` train / `-0.2124` packed, `H40_mse -26.0%`, `H40_cos +0.1411`) in **37.9 seconds with zero backprop and zero AdamW**.
2. **Why it still collapsed (`0/30` coding `pass@1`, `"and"`/`"the"` repeats):**
   - `T4` optimized **unweighted FWHT `H^(40)` L2 MSE**, capturing **`45.9%`** of broad variance (`dense_2P=7.68–7.71`, beating `T3-A`'s `8.31` by `-0.60` nats in `19×` less time) — **but** NOT the sharp logit-aligned directions separating top-1 tokens (`top1=3.80–4.11%` vs `T3-A`'s `8.59%`, `pq_hyb=8.49–8.53` vs `T3-A`'s `8.25`).
   - Also, `L=32→40` accounts for `~9.0` variance (vs `0.23–0.34` on earlier jumps), far beyond what a single `5`-block `74.77 MiB` one-pass projection fits without logit-weighted / joint refinement.
3. **Important `TG0-B2 v2` Caveat:** The low `R²=0.0002–0.0033` measured on `TG0-B2 v2` verbatim `6.44B` experts is **NOT** a falsification of the bank's capacity — `traj_val.bin` stores pre-`hc_ffn_norm` FWHT `H^(b)` and 8-layer deltas `H^(b+8)-H^(b)`, whereas `UORQ40` experts expect post-`hc_ffn_norm`+gate activations inside a single layer.
4. **CPU Floor:** Under `loadavg=15.01`, `STAGE3A_FAST` hit `4,070.2 tok/s` (`W=8`), still below Law 0's `≥ 5,000 tok/s` floor.
