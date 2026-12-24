# `T3`: One-Pass Streaming Spherical-Harmonic Tiling Instead of Gradient (Law 0 §4)

**Status:** `NATIVE` (exact `.uorlh2` v1 format, Engram OFF, **`78,405,520 B` = `74.77 MiB` = `0.0730 GiB << 1.000 GiB`**, worst-case DRAM **`116,375 B` = `113.65 KiB/tok ≤ 128 KiB`**, zero FP/softmax at serve, **zero backprop / zero AdamW states**).

## 3-Line North-Star Alignment Check (Law 6)
- **Pillars advanced:** Pillars 1, 2, 3, 4, 5, 6 (pure-integer `Z/256Z`, `S³ ≅ SU(2)` 9-class + `Cl⁺(0,6)` + `V11-F` + `5× 2I×2I` `72,000` virtual experts + `Stage 3B` + one-pass zero-SGD tiling).
- **Classification:** `NATIVE` (direct `.uorlh2` v1 container & bit-exact `GPU == CPU == WASM` serving path; no proxy format).
- **Next native step:** Combine `T3-B`'s proven one-pass closed-form `2I×2I` tiling with (a) `T3-C` coding+reasoning-dense `uord` shards + larger `50M–250M`-tok one-pass tiling (`4×–10×` faster with cached forward activations), (b) trained `Stage 3A` early-exit / `MTP-4` speculative CPU serving to clear Law 0 `≥ 5,000 tok/s`, and (c) compact active-core KL/RLVR healing (Law 0 §4.3) to lift coding `pass@1` off `0/30`.

---

## 1. Why We Pivoted Immediately From Gradient Speedups (`TG1-C` Profile)
- Unmodified `TG1-A` (`uor_tg1_uorlh_v2.cu`, `B=4, S=512`) profiled at **`183.338 ms/step` (`11,070.7 tok/s`)** (`experiments/wick-logs/tg1c-fast-qat/tg1c_profile_baseline.log`):
  - **`bwd_top_moe` (`91.702 ms`, `50.0%`) + `bwd_bot` (`47.916 ms`, `26.1%`) + `bwd_up` (`12.457 ms`, `6.8%`) = `82.9%` of step time.**
  - Forward trunk (`fwd_bot + fwd_up + fwd_top_moe`) was only **`8.071 ms` (`4.4%`)**.
- Partial uncompiled `TG1-C` gradient-kernel edits in `scripts/lane2/uor_tg1_uorlh_v2.cu` were cleanly reverted, keeping only the minimal `#ifndef TG1_AS_LIB` guard around `main()`.

## 2. Method (`scripts/lane2/uor_t3_onepass_tile.cu`, Zero Python / Zero Backprop)
- **Exact Readout Gauss-Newton Target Operator (`ReadoutTargetOp`):**
  - Precomputes $H_z^{-1} = (\frac{1}{V} W_{\text{ro,2P}}^T W_{\text{ro,2P}} + \mu_z I)^{-1}$ (`mu_z = 0.20·tr/512`) and $P_{\text{ro}}^+ = P_{\text{ro,2P}}^T (P_{\text{ro,2P}} P_{\text{ro,2P}}^T + \mu_p I)^{-1}$.
  - Host double Cholesky self-check (`512×512`): **`rel_res = 1.661e-15..2.670e-15`**.
  - GPU batched `32×32` Cholesky self-check (`k_batched_chol32_solve`): **`rel_res = 1.458e-07`**.
  - Oracle check (`--mode check-target`, `t3_check_target.log`): **`T3_TARGET_ORACLE_PASS`**:
    - `tg1_canonical_4k`: `kl_ce 3.2884 → 1.2881` (**`-2.0003` nats** at `eta=0.02`, `ce 3.9655 → 1.6361`).
    - `raw_emb_2p_only`: `kl_ce 9.0161 → 1.9609` (**`-7.0553` nats** at `eta=0.03`, `ce 9.6615 → 2.0994`).
- **Build & Spill Hygiene (`t3_nvcc.log`, `t3_export_nvcc.log`):**
  - `0` warnings in `t3::`, `tg1::`, `tg1b::` (only 2 pre-existing warnings in included `uor_q40_qat_train.cu`).
  - **`ALL 0/0/0`** (`0` bytes stack frame, `0` spill stores, `0` spill loads) on ALL `t3::` and `k_int_*` kernels.
- **Root-Cause Bug Caught & Fixed Mid-Run:**
  - Initial `T3` v1 had `eval_t3_val` mutating caller's `SeqMeta` (`sm.T: 8192 → 368`), discarding `95.5%` of each batch. Fixed permanently by allocating local `sm_ev` inside `eval_t3_val` + fatal `sm.T != T` guards, and added strict monotonic `cal_batch` (`shard-000487.uord`, disjoint from `stream_batches` and `val_seqs`) line-search guards on every `2I×2I`, `W_o`, `W_d`, and `affine` update.
- **Algorithms:**
  - **`T3-B` (`--mode tile-experts`):** Warm-started from `tg1_canonical_4k_best.bin`, `4.00M` tokens × `2` rounds (`B=16, S=512`, `5.84 GiB` VRAM, **zero backprop, zero AdamW**), serving-matched activation quantization (`INT4`: `AP=3, RM=3`; `INT5`: `AP=4, RM=5`), closed-form Cholesky `V[bj]` (`120×32×32`) + GPU-batched `α[bi, bj]` (`14,400×32×32`) across all `5` banks (`72,000` virtual experts) + `blk[0,3,4]` `W_o/W_d` + guarded `sc_out/b_out` affine refit.
  - **`T3-A` (`--mode tile-full`):** Starts from **zero trained trunk weights** (frozen `V32 emb_2p` + frozen `TG0-A3` readout only), streaming PCA (`2048→512`) rotated by `Cl⁺(0,6)` frames `0,7,15` for `wq/wk/wv`, PCA for `wu`, cross-covariance `xn2^T dz*` for `wg`, balanced spherical product-key routers (`2×120`), cross-cov `U[bi]`, closed-form `V[bj]`, `14,400` `α[bi,bj]`, `W_o/W_d`, and affine refit over `4.00M` tok × `2` rounds (**zero backprop**).

## 3. Verified Results (`n=4,424` Disjoint Held-Out Val Tokens)

### A. T3 Training-Side Evaluations (`t3b_int4_tiled.log`, `t3b_int5_tiled.log`, `t3a_zerograd_full.log`)
| Run | Wall | VRAM | `cal` (shard 487) | `dense_2P` | `pq_hyb` | `top1` | `top5` | Null (`SHUF-MOE4-ALPHA`) |
|---|---|---|---|---|---|---|---|---|
| `T3-B INT4` base (`INT4-ACT`) | — | 5.84 GiB | `3.9005` | `4.8341` | `5.0805` | `24.03%` | `44.24%` | — |
| **`T3-B INT4` R2+FINAL** | `573.2s` | 5.84 GiB | **`3.7510`** | **`4.6890` (`-0.1451`)** | **`4.9405` (`-0.1400`)** | **`26.18%` (`+2.15 pp`)** | **`46.02%`** | `5.1939` (`+0.5049` worse) |
| `T3-B INT5` base (`INT5-ACT`) | — | 5.84 GiB | `3.7433` | `4.6908` | `4.9564` | `25.20%` | `46.02%` | — |
| **`T3-B INT5` R2+FINAL** | `573.6s` | 5.84 GiB | **`3.6368`** | **`4.5795` (`-0.1113`)** | **`4.8414` (`-0.1150`)** | **`27.42%` (`+2.22 pp`)** | **`47.42%`** | `4.8686` (`+0.2891` worse) |
| `T3-A INT4` blank init | — | — | — | `10.0301` | `9.6675` | `0.99%` | `4.18%` | — |
| **`T3-A INT4` R2+FINAL** | `719.9s` | — | **`7.1042`** | **`7.7547` (`-2.2754`)** | **`7.7317` (`-1.9358`)** | **`11.14%` (`11.25×`)** | **`21.59%`** | — |

### B. Packed Pure-Integer `.uorlh2` Export Eval (`78,405,520 B` = `74.77 MiB`, `113.65 KiB/tok`, `t3_export_eval.log`)
| Packed `.uorlh2` Binary | `AP/RM` | `dense_2P` | `pq_hyb` | `top1` | `top5` | `top1_in_M128` | Δ vs `TG1-B` post-hoc |
|---|---|---|---|---|---|---|---|
| `TG1-B` post-hoc `INT4` (ref) | `3/3` | `4.8969` | `5.1514` | `22.45%` | `43.63%` | `99.48%` | baseline |
| **`t3b_int4_tiled.uorlh2` (0 bwd)** | **`3/3`** | **`4.7403`** | **`4.9940`** | **`25.52%`** | **`45.05%`** | **`99.59%`** | **`-0.1566` / `-0.1574` / `+3.07 pp`** |
| `TG1-B` post-hoc `INT5` (ref) | `4/5` | `4.7386` | `5.0041` | `24.32%` | `45.48%` | `99.50%` | baseline |
| **`t3b_int5_tiled.uorlh2` (0 bwd)** | **`4/5`** | **`4.6242`** | **`4.8915`** | **`27.01%`** | **`46.23%`** | **`99.50%`** | **`-0.1144` / `-0.1126` / `+2.69 pp`** |
| `t3a_zerograd_full.uorlh2` (0 grad) | `3/3` | `8.3109` | `8.2476` | `8.59%` | `18.83%` | `97.22%` | from blank `10.03 / 0.99%` |

*(Highlight: **`t3b_int4_tiled.uorlh2`** is within `0.0017` nats of `TG1-B`'s post-hoc `INT5` on `dense_2P` (`4.7403` vs `4.7386`) and beats it on `pq_hyb` (`4.9940` vs `5.0041`) and `top1` (`+1.20 pp`) with **one fewer bit-plane** and **zero backprop**!)*

### C. Bit-Exact Cross-Platform Parity, Expanded Zero-FP Scanner & CPU Speed
- **Expanded `countFpOpcodes` in `scripts/lane2/tg1b_wasm_multicore.mjs`:** Covers `0xa8..0xab, 0xae..0xb1`, `0xfc` saturating float-to-int truncations (`sub <= 7`), SIMD FP (`0x5e,0x5f,0x67..0x6a,0x74,0x75,0x7a,0x94`), and `0xfe 0x03` 1-byte immediate (corrected `0xac/0xad` integer `i64.extend_i32_{s,u}` false positive caught live during verification); `-1e18` sentinels replaced with `-2147483648`. Result: **`wasm_bytes=9139 valid=true fp_opcodes=0`**.
- **Parity (`t3_parity_gpu_cpu.log`, `t3_parity_gpu_cpu_int4.log`, `t3_wasm_wick.log`, `t3_wasm_mac.log`):**
  - **`t3b_int5_tiled.uorlh2`:** `GPU == CPU (0/40)` == `WASM(wick x64, W=1,2,4,8,12,15) (0/32)` == `WASM(Mac M1 ARM64, W=1,2,4,8) (0/32)`.
  - **`t3b_int4_tiled.uorlh2`:** `GPU == CPU (0/40)` == `WASM(wick x64, W=8) (0/32)`.
  - **Planted-defect self-test (both hosts):** `DEFECT_A_1P_BITFLIP`: **`32/32` caught**; `DEFECT_B_CEFF_PERTURB`: **`32/32` caught** → **`SELFTEST PASS`**.
- **Single-Stream CPU-Only Throughput (raw measured):**
  - **`wick` (`AMD Ryzen 9 9950X 16-Core`, idle `loadavg=1.58,1.94,2.70`):**
    - `t3b_int5_tiled.uorlh2`: `W=12` **`FULL = 1,213.2 tok/s` (`824.3 µs`)**, **`STAGE3A_FAST = 3,248.1 tok/s` (`307.9 µs`)**, `EST_80_20 = 2,432.2 tok/s`.
    - `t3b_int4_tiled.uorlh2`: `W=8` **`FULL = 1,183.2 tok/s` (`845.1 µs`)**, **`STAGE3A_FAST = 3,586.7 tok/s` (`278.8 µs`)**, `EST_80_20 = 2,550.6 tok/s`.
  - **Mac M1 (`Apple M1 ARM64`, `loadavg=3.52→7.26`):** `t3b_int5_tiled.uorlh2` `W=2` **`FULL = 602.0 tok/s`**, **`STAGE3A_FAST = 1,657.0 tok/s`** (`W=8` oversubscribes 4P+4E cores).

## 4. Honest Disclosures & Open Gaps
1. **Zero-grad `T3-A` (`7.7547 / 8.3109` packed)** proves one-pass PCA + cross-cov + `72,000`-expert Cholesky tiling learns real signal (`0.99% → 11.14%` top-1 from blank with ZERO backprop!), **but** lags `TG1-A` (`4.3490`) because `S³` harmonic gains, Lie rotors, `V11-F` decays, and `Cl⁺(0,6)` routers were fixed at analytic init rather than jointly optimized.
2. **`T3-B` packed gap vs FP32 STE (`4.3490`):** Closed `~28%` of `INT4` gap (`4.8969 → 4.7403`, **`+0.3913` nats remaining**) and `~29%` of `INT5` gap (`4.7386 → 4.6242`, **`+0.2752` nats remaining**) in a single `4M`-tok zero-backprop pass. Reaching `≤ 0.08` nats requires either stronger activation-QAT-aware core healing (compact `~13 MiB` active core only, Law 0 §4.3) or per-group activation scaling in `.uorlh2` v2.
3. **CPU `≥ 5,000 tok/s` Law 0 floor:** Even idle on `wick` (`loadavg=1.58`), `STAGE3A_FAST` (`bot + ro`, `33.25 KiB/tok`) measured **`3,248–3,587 tok/s`**. Clearing `≥ 5,000 / 10,000+ tok/s` single-stream CPU requires faster `bot` SIMD kernels (and/or `MTP-4` speculative verification + trained `Stage 3A` early exit).
4. **Live 30-task coding `pass@1`:** Not yet re-run on `T3-B` (still requires coding-dense `uord` shards + compiler-verified RLVR on compact core).
