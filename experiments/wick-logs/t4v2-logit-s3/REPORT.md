# `T4-v2`: Logit-Weighted `S³` Projection, 2-Round Full-32K KL Gauss-Newton Polish & Fair Post-`hc_ffn_norm` `bank-oracle`

**Status:** `NATIVE` (exact `.uorlh2` v1 format, Engram OFF, **`78,405,520 B` = `74.77 MiB` = `0.0730 GiB << 1.000 GiB`** [`78,387,968 B` trainer payload estimate before exporter header/alignment], worst-case DRAM **`116,375 B` = `113.65 KiB/tok ≤ 128.00 KiB`**, zero FP/softmax at serve, **zero backprop / zero AdamW states**).

## 3-Line North-Star Alignment Check (Law 6)
- **Pillars advanced:** Pillars 1, 2, 3, 4, 5, 6 (`Z/256Z` `1P/2P`, `S³ ≅ SU(2)` 9-class `χ₀..χ₈` + Sobolev, `SU(2)` Lie rotor/`S¹` Kuramoto, `V11-F` delta-rule memory, `Cl⁺(0,6)` 64-frame multi-tier reuse, `Stage 3B` `R4-on-R4`, `5× 2I×2I` `72,000` virtual experts, one-pass zero-backprop logit-weighted Qwen4-35B projection + 2-round full-32K Qwen4-KL Gauss-Newton polish).
- **Classification:** `NATIVE` (direct `.uorlh2` v1 container & bit-exact `GPU == CPU == WASM` serving path; no proxy format).
- **Next native step:** Fold verbatim **`TG0-B2 v2` `6.44B` Qwen4 experts** (`723.92 MiB < 1 GB`, `120.25 KiB/tok ≤ 128 KiB`, with learned `opt_a ≈ 0.25–0.30` top-1 scaling) into `.uorlh2` v2 + logit-weighted `S³` core healing, since `bank-oracle` proved verbatim `top-1` captures **`8.7×–60.0×`** more real Qwen4 MoE variance than single-layer `2I×2I r_e=32`.

---

## 1. Build, Spills & Self-Checks
- **Source:** [uor_t4v2_logit_s3_proj.cu](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/uor_t4v2_logit_s3_proj.cu) (Pure CUDA C++17, zero Python; `scripts/lane2/tg1b_wasm_multicore.mjs` and frozen `UORQ40` / `tg0b2` / `tg0a3` / `uor_tg1_uorlh_v2.cu` untouched).
- **Build & Spills (`t4v2_nvcc.log`):** Build exited `0`, **`0` errors**, **`4` warnings** (`2` pre-existing in included `uor_q40_qat_train.cu:737,870` for unused `"c"` and `"xr"`, and `2` inside unused `k_v2_kl_ce_full32k` at `uor_t4v2_logit_s3_proj.cu:492,493` for unused `"tv"` and `"ce"`). **`26/26` `t4v2::` / `k_v2_*` kernels** verified **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`134/137` compiled entry functions are `0/0/0`: `26/26` `t4v2::`/`k_v2_*`, `57/57` `tg1::`, and `51/54` anonymous-namespace; the remaining `3` are included `uor_q40_qat_train.cu` kernels: `k_router_topk_fwd` `128 B` stack / `0` spills, `k_deltanet_bwd` `512 B` stack / `0` spills, `k_deltanet_fwd` `512 B` stack / `0` spills).
- **Unused Symbol Disclosure:** `k_v2_kl_ce_full32k` (line 456, triggering the `2` warnings above) is defined in `uor_t4v2_logit_s3_proj.cu` and is never called; `k_v2_kl_ce_full32k_exact` (line 502) is the live kernel executed at lines 1965, 2198, 2214, and 2225.
- **Disjoint Teacher Trajectories:** Reused `T4` `traj_{train,guard,val}.bin` (`train=256` seqs / `131,072 T`, `guard=16` / `8,192 T`, `val=13` / `4,496 T`; `n_valid=4,424` on `val`), passing exhaustive stride-1 finiteness checks.
- **`ReadoutMetricOp` Cholesky Self-Checks (`M_ro = H_z^(1/2) P_ro`):**
  - Host double-precision Cholesky (`512×512 H_z⁻¹`): `rel_res=1.801e-15` (`bank-oracle`), `1.571e-15` (`INT5`), `2.543e-15` (`INT4`).
  - GPU batched `32×32` Cholesky (`chol32`): `rel_res=1.458e-07` across all three runs.
- **Startup Nullspace-Free `H40_proj` → Locked `TG0-A3` Oracle (`val n=4,424`):**
  - `INT5` run log (`t4v2_logit_s3_int5.log`): `INT4: 3.2710 / 3.4833 / top1=39.17% / top5=63.31% / rec=99.71%`; `INT5: 3.2268 / 3.4361 / top1=39.83% / top5=63.77% / rec=99.73%`.
  - `INT4` run log (`t4v2_logit_s3_int4.log`): `INT4: 3.2706 / 3.4829 / top1=39.17% / top5=63.34% / rec=99.71%`; `INT5: 3.2264 / 3.4357 / top1=39.83% / top5=63.81% / rec=99.73%`.
- **Per-Boundary Logit Readout Probes `A_{b→Z}` (`b=1..4`):** ALL `Spotrs OK` (`lam=1.681e+03, 1.570e+03, 1.286e+03, 2.371e+03`).
- **Compiled Binary Hashes (`wick_bin_sha256.txt`):** `uor_t4v2_logit_s3_proj`, `t4v2_logit_s3_int5.bin`, `t4v2_logit_s3_int4.bin`, `t4v2_logit_s3_int5.uorlh2`, `t4v2_logit_s3_int4.uorlh2` recorded verbatim.

---

## 2. Fair Post-`hc_ffn_norm` `bank-oracle`: `TG0-B2 v2` (`6.44B`) vs `2I×2I` (`r_e=32`, `top_k=2`)

From `t4v2_bank_oracle.log` (`guard=8,176` valid tokens captured in `16.7s`, `val=4,424` valid tokens captured in `11.8s`). Single-layer `2I×2I` (`r_e=32`, `top_k=2`) was fitted strictly on `guard_seqs` (including `gate_sc`) with zero `val` leakage. `R²raw` evaluates the unscaled output; `R²a` applies the optimal scalar gain `opt_a` (correcting softmax `top-1` overscaling).

| Layer | Fmt | `TG0-B2 top-8` (`cos / R²raw / R²a`) | `TG0-B2 top-1` (`cos / R²raw / R²a`) | `2I×2I r_e=32` (`cos / R²raw / R²a`) | `top-1 / 2I×2I` (`R²a`) |
|---|---|---|---|---|---|
| `L03` | `E8` | `+0.9999 / +0.9999 / +0.9999` | `+0.7022 / -3.2317 / +0.4930` | `+0.1689 / +0.0258 / +0.0285` | **`17.3×`** |
| `L08` | `BW16` | `+0.9999 / +0.9999 / +0.9999` | `+0.7109 / -3.2101 / +0.5053` | `+0.1792 / +0.0304 / +0.0321` | **`15.7×`** |
| `L13` | `BW16` | `+0.9999 / +0.9998 / +0.9998` | `+0.6538 / -3.9028 / +0.4275` | `+0.1372 / +0.0143 / +0.0188` | **`22.7×`** |
| `L18` | `BW16` | `+1.0000 / +1.0000 / +1.0000` | `+0.7127 / -2.5796 / +0.5079` | `+0.2096 / +0.0399 / +0.0439` | **`11.6×`** |
| `L23` | `BW16` | `+0.9999 / +0.9998 / +0.9998` | `+0.6706 / -4.5830 / +0.4497` | `+0.1405 / +0.0159 / +0.0197` | **`22.8×`** |
| `L28` | `BW16` | `+1.0000 / +0.9999 / +0.9999` | `+0.7183 / -2.9420 / +0.5160` | `+0.1312 / +0.0147 / +0.0172` | **`30.0×`** |
| `L33` | `E8` | `+1.0000 / +0.9999 / +0.9999` | `+0.7432 / -2.7441 / +0.5523` | `+0.0958 / +0.0049 / +0.0092` | **`60.0×`** |
| `L38` | `E8` | `+1.0000 / +1.0000 / +1.0000` | `+0.7107 / -3.2254 / +0.5051` | `+0.2412 / +0.0513 / +0.0582` | **`8.7×`** |

- **`TG0-B2 top-8` hits `cos=+0.9999..+1.0000, R²=+0.9998..+1.0000` on ALL 8 layers**, ruling out any input-space, routing, or loader bug.
- **`TG0-B2 top-1` explains `42.8%–55.2%` of the entire 256-expert Qwen4-35B MoE layer** once scaled by `opt_a` (`R²raw` is `-2.58..-4.58` solely because a single softmax-renormalized top-1 expert is overscaled relative to the full top-8 mixture).
- **Cosmetic log note:** `[MOE oracle_2i]` prints `guard 0.00000 -> 0.00000` on `L03..L18`, `0.00001 -> 0.00001` on `L23`/`L33`, `0.00001 -> 0.00000` on `L28`, and `0.00002 -> 0.00001 (d=-0.00001)` on `L38` (5-decimal truncation) because single-layer `M_ro`-projected `Y_moe` residual variance is `~1e-5`; `gate_sc` itself solved cleanly to `0.6619–0.9365` (`1,953–2,478/14,400` active experts, `120/120` exact Cholesky), and `val` `cos`/`R²raw`/`R²a` are full precision.
- **Fit vs. eval metric caveat:** `tile_moe_logit_2i2i` fits `2I×2I` using `op.d_M_ro` (logit space) on `guard_seqs`, while `score_pred` evaluates `cos`/`R²raw`/`R²a` in raw FWHT space on `val_seqs` — slightly conservative for `2I×2I` in raw space, though consistent with the logit-weighted `T4-v2` design.

---

## 3. `project-logit-s3` Results (Zero Backprop, Zero AdamW, `130,816` Teacher Tokens)

### A. Training-Side Held-Out Val (`n=4,424`, `t4v2_logit_s3_int5.log`, `t4v2_logit_s3_int4.log`)
| Variant / Stage | Wall | `dense_2P` | `pq_hyb` | `top1` | `top5` | `rec` | `H40p_mse` | `Z_cos` | Null (`SHUF-MOE4-ALPHA`) |
|---|---|---|---|---|---|---|---|---|---|
| `T4 full-s3` (`INT5`, ref) | `37.9s` | `7.5665` | `7.6518` | `5.20%` | `16.46%` | `99.98%` | *(unweighted)* | — | `7.8880` (`+0.3215`) |
| `T4 full-s3` (`INT4`, ref) | `43.2s` | `7.5384` | `7.6246` | `5.02%` | `16.09%` | `99.98%` | *(unweighted)* | — | `7.8526` (`+0.3143`) |
| `T4-v2 INT5` pre-GN | — | `7.0921` | `7.2509` | `6.94%` | `19.01%` | `100.00%` | `2.32456` | `0.3994` | — |
| `T4-v2 INT5` after R1 | — | `6.8339` | `6.9859` | `10.78%` | `24.12%` | `100.00%` | `2.42894` | `0.3695` | — |
| **`T4-v2 INT5` FINAL (R2)** | **`139.9s`** | **`6.7722` (`-0.7943`)** | **`6.9226` (`-0.7292`)** | **`10.85%` (`+5.65 pp`)** | **`25.16%` (`+8.70 pp`)** | `100.00%` | `2.49655` | `0.3592` | `7.3894` (`+0.6172`) |
| `T4-v2 INT4` pre-GN | — | `7.0210` | `7.1910` | `8.30%` | `19.94%` | `100.00%` | `2.26709` | `0.4045` | — |
| `T4-v2 INT4` after R1 | — | `6.7158` | `6.8781` | `12.09%` | `24.68%` | `100.00%` | `2.34768` | `0.4002` | — |
| **`T4-v2 INT4` FINAL (R2)** | **`84.5s`** | **`6.6264` (`-0.9120`)** | **`6.7974` (`-0.8272`)** | **`12.52%` (`+7.50 pp`)** | **`25.52%` (`+9.43 pp`)** | `100.00%` | `2.38527` | `0.4194` | `7.0767` (`+0.4504`) |

- **`GN-ORACLE` (`best_eta=0.015` on both):** `INT5` `guard_klce 3.5616 -> 2.1647 (d=-1.3969)`; `INT4` `guard_klce 3.4484 -> 2.1269 (d=-1.3216)`.
- **Active `moe4` experts:** `INT5` `11,129/14,400` (`r1_m4` `blend_a=0.7500`, `r2_m4` `10,149` / `blend_a=0.0000`); `INT4` `11,236/14,400` (`r1_m4` `blend_a=0.7500`, `r2_m4` `10,688` / `blend_a=1.0000`).

### B. Packed Pure-Integer `.uorlh2` Export Eval (`78,405,520 B` = `74.77 MiB`, `113.65 KiB/tok`, `t4v2_export_eval.log`)
| Packed `.uorlh2` Binary | `AP/RM` | `dense_2P` | `pq_hyb` | `top1` | `top5` | `top1_in_M128` | Notes |
|---|---|---|---|---|---|---|---|
| `TG1-A` FP32 STE ref (`4k` SGD) | FP32 | `4.3490` | `4.6203` | `31.06%` | `48.76%` | — | `8.14M` tok w/ backprop |
| `T3-A` zero-grad ref (blank) | `3/3` | `8.3109` | `8.2476` | `8.59%` | `18.83%` | `97.22%` | `719.9s` |
| `t4_full_s3_int5.uorlh2` (ref) | `4/5` | `7.7136` | `8.5282` | `3.80%` | `14.65%` | `99.95%` | unweighted `H^(40)` |
| `t4_full_s3_int4.uorlh2` (ref) | `3/3` | `7.6832` | `8.4946` | `4.11%` | `14.38%` | `100.00%` | unweighted `H^(40)` |
| **`t4v2_logit_s3_int5.uorlh2`** | `4/5` | **`7.6332`** | **`7.7227`** | **`8.45%`** | **`20.71%`** | `99.80%` | `-0.0804` vs `T4` packed (`+0.8610` vs train) |
| **`t4v2_logit_s3_int4.uorlh2`** | `3/3` | **`7.1139`** | **`7.3975`** | **`10.83%`** | **`23.28%`** | **`100.00%`** | **`-0.5693` vs `T4`, `-1.1970` vs `T3-A`, `+2.24 pp` `top1` vs `T3-A`** (`+0.4875` vs train) |

*(Note: `T4-v2` did not run STE QAT with the exact integer bit-shift rounding of `uor_tg1_export_pack`, leaving a `+0.8610` nat pack gap on `INT5` and `+0.4875` nats on `INT4`. Exporter table checksums: `fnv_2i=0x036333726ab24309`, `fnv_cl06=0xb51522f411ed931d`, `fnv_sig=0xe3a00017e4677529`, `b_vocab max_abs=12.5692` → `Q10 int16`.)*

### C. Mechanism Diagnostics (Honest Apples-to-Apples)
- **`S³-9×9` `L=8` vs `L=1` at the same `lam=1e-03`:**
  - `bot->H8`: `INT5` `0.07955 -> 0.08305` (`+0.00350`, `E(l≥2)=1.8%`, `kura_k=0.15 -> 0.08403`); `INT4` `0.08174 -> 0.08535` (`+0.00361`, `E(l≥2)=1.7%`, `kura_k=0.05 -> 0.08635`).
  - `up_m0->H16`: `INT5` `0.27801 -> 0.26443` (**`-0.01358`**, `E(l≥2)=1.6%`, `kura_k=0.15 -> 0.27524`); `INT4` `0.20296 -> 0.19098` (**`-0.01198`**, `E(l≥2)=1.7%`, `kura_k=0.05 -> 0.19632`).
  - `up_m1->H24`: `INT5` `0.09265 -> 0.08611` (**`-0.00654`**, `E(l≥2)=1.5%`, `kura_k=0.05 -> 0.08733`); `INT4` `0.04096 -> 0.03402` (**`-0.00694`**, `E(l≥2)=2.6%`, `kura_k=0.05 -> 0.03827`).
  - `top0->H32`: `INT5` `0.15961 -> 0.16163` (`+0.00202`, `E(l≥2)=0.4%`, `kura_k=0.15 -> 0.16241`); `INT4` `0.15771 -> 0.15977` (`+0.00206`, `E(l≥2)=0.3%`, `kura_k=0.15 -> 0.16085`).
  - `top1->H40p`: `INT5` `0.00725 -> 0.00742` (`+0.00017`, `E(l≥2)=0.1%`, `kura_k=0.15 -> 0.00750`); `INT4` `0.01077 -> 0.01093` (`+0.00016`, `E(l≥2)=0.1%`, `kura_k=0.15 -> 0.01109`).
- **Post-`1P` `Cl⁺(0,6)` Guard Routing (`n=512`, `max ent=4.159`):**
  - `INT5`: `up_m0` `48/64` (`ent=3.264`), `up_m1` `45/64` (`3.328`), `up_m2` `48/64` (`3.304`), `up_m3` `45/64` (`3.070`).
  - `INT4`: `up_m0` `48/64` (`ent=3.432`), `up_m1` `51/64` (`3.348`), `up_m2` `54/64` (`3.314`), `up_m3` `49/64` (`3.080`).
- **`V11-F` Effective Decays:** Per-head effective `gamma` spanned **`0.9225` to `0.9946`** (`up_m1->H24` selected `0.9946` on `11/16` heads in `INT5`, `14/16` heads in `INT4`; `up_m0->H16` in `INT4` selected `0.9225` on `16/16` heads).

---

## 4. Parity, Zero-FP WASM, Planted-Defect Self-Test, Speed & Live `pass@1`
- **Bit-Exact Parity (`t4v2_parity_gpu_cpu.log`, `t4v2_parity_gpu_cpu_int4.log`, `t4v2_wasm_wick.log`, `t4v2_wasm_wick_int4.log`):**
  - `t4v2_logit_s3_int5.uorlh2`: **`GPU == CPU (0/40) == WASM(wick x64, W=1,4,8,12) (0/32)`**, `wasm_bytes=9139 valid=true fp_opcodes=0 mem_pages=1245`.
  - `t4v2_logit_s3_int4.uorlh2`: **`GPU == CPU (0/40) == WASM(wick x64, W=1,4,8,12) (0/32)`**, `wasm_bytes=9139 valid=true fp_opcodes=0 mem_pages=1245`.
- **Planted-Defect Self-Test (HONEST FINDING — GATE `FAIL` ON UNMODIFIED `tg1b_wasm_multicore.mjs`):**
  - Single-bit `DEFECT_A_1P_BITFLIP` (`u8[P.blk[0].wq] ^= 0x01`) returned **`caught_A=false` (`0/32` mismatches, `WASM_RC=3 => FAIL`)** on **both** `INT5` and `INT4`; `DEFECT_B_CEFF_PERTURB` returned **`caught_B=true` (`32/32` mismatches)** on both.
  - **Root-cause diagnostic (`t4v2_defect_a_diag.log`, temp `/tmp` copy changing `^= 0x01` → `^= 0xFF`):** `INT5` caught byte-0 corruption at **`s=30,31` (`2/32` mismatches, `caught_A=true, caught_B=true => PASS, DIAG_INT5_RC=0`)**, proving `blk[0].wq` IS live and read; coarser `INT4` (`AP=3, RM=3`) remained **`0/32` (`DIAG_INT4_RC=3`)** for a single-byte flip in row 0.
- **Single-Stream CPU-Only Throughput (`wick`, AMD Ryzen 9 9950X, heavy external contention `loadavg=15.24–16.88`):**
  - `INT5` (`loadavg=16.88,17.11,11.11`): `W=1` `FULL=334.4 / FAST=990.8`; `W=4` `578.2 / 1,655.0`; `W=8` `733.4 / 2,266.9`; `W=12` **`FULL=814.2 tok/s` (`1,228.3 µs`), `STAGE3A_FAST=2,231.6 tok/s` (`448.1 µs`), `EST_80_20=1,655.2 tok/s`**.
  - `INT4` (`loadavg=15.24,16.67,11.22`): `W=1` `FULL=373.5 / FAST=1,219.7`; `W=4` `666.3 / 2,018.9`; `W=8` `872.1 / 2,243.4`; `W=12` **`FULL=907.8 tok/s` (`1,101.6 µs`), `STAGE3A_FAST=2,343.7 tok/s` (`426.7 µs`), `EST_80_20=1,780.4 tok/s`**.
- **Live 30-Task Coding `pass@1` & Prose Check (`t4v2_logit_s3_int5_pass1.log`, `t4v2_logit_s3_int4_pass1.log`):**
  - `t4v2_logit_s3_int5.bin`: **`pass@1 = 0/30 (0.0%)`** (`python: 0/10, rustc: 0/10, node: 0/10`), prose **`collapsed=5/5, avg_bi_uniq=0.140`** (`"00000..."`, `"11111..."`, `"of the of"` repeats).
  - `t4v2_logit_s3_int4.bin`: **`pass@1 = 0/30 (0.0%)`** (`python: 0/10, rustc: 0/10, node: 0/10`), prose **`collapsed=5/5, avg_bi_uniq=0.157`** (same collapse mode).

---

## 5. Brutally Honest Diagnosis & Open Gaps
1. **What worked decisively:** Switching from unweighted `H^(40)` L2 MSE (`T4`) to exact `TG0-A3` logit-space metric `M_ro = H_z^(1/2) P_ro` + nullspace-free `H40_proj` + per-boundary readout probes + 2-round full-32K Qwen4-KL Gauss-Newton polish slashed zero-backprop val loss by **`-0.7943` nats (`INT5`) / `-0.9120` nats (`INT4`)**, more than doubled `top1` (**`5.02% → 12.52%` train, `4.11% → 10.83%` packed `INT4`**), and beat `T3-A` packed by **`-1.1970` nats / `+2.24 pp` `top1`** in **`84.5s`** with zero backprop and zero AdamW.
2. **Why it still collapsed (`0/30 pass@1`):** The `74.77 MiB` `r_e=32` `2I×2I` bank (`21.53 MiB` of MoE weights) is capacity-starved relative to Qwen4-35B. `bank-oracle` proved verbatim **`TG0-B2 v2` `top-1`** experts capture **`8.7×–60.0×` more real Qwen4 MoE variance** (`R²a=0.4275–0.5523` vs `0.0092–0.0582`).
3. **Open gaps:** (a) Folding `TG0-B2 v2` verbatim `6.44B` Qwen4 experts (`723.92 MiB < 1 GB`, `120.25 KiB/tok ≤ 128 KiB`, with learned `opt_a` scaling) into `.uorlh2` v2; (b) pack-aware STE/shift calibration to close the `+0.4875` (`INT4`) / `+0.8610` (`INT5`) train-to-packed gap; (c) idle-host `wick` WASM measurement and Law 0 `≥ 5,000 tok/s` CPU floor; (d) `S³` `L=8` dipped `-0.012..-0.014` vs `L=1` on `up_m0`/`up_m1` under `logit_mse` (investigate Sobolev regularization `lam` / chunk-rate `T=512` sample variance); (e) strengthen `DEFECT_A` planted-defect probe in `tg1b_wasm_multicore.mjs` (or test multi-bit/active-row flip) so coarser `INT4` builds catch weight corruption cleanly.
