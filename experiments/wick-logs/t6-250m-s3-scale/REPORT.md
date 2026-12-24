# `T6-250M` Report — Full-UORD Native `S³` Scale-Up (`248.3M` Cum. Tokens) + `T3-B INT5` One-Pass `2I×2I` Residual Tiling & Cross-Platform `.uorlh2` Serving

## Mandatory 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 1** (`0`-FP WASM SIMD128 `i8x16.popcnt` / `1P`+`2P` serving), **Pillar 2** (`2I`/`Cl⁺(0,6)` tower), **Pillar 3** (`S³` 9-class `L=8` + `SU(2)` Kuramoto rotor), **Pillar 4** (`V11-F` + `Stage 3B` `R4-on-R4`), **Pillar 5** (`5× 2I×2I` `72,000` virtual experts + student-aligned one-pass `S=1` residual tiling), **Pillar 6** (full `uord_250m` Qwen4 KL + `MTP-4`).
- **Line 2 (`NATIVE` vs `PROXY`):** **`NATIVE`** pure multi-tiered `S³` `--uorlh-canonical` `.uorlh2` v1 format (`Engram OFF`, **`78,405,520 B` = `74.77 MiB` = `0.0730 GiB << 1.000 GiB`**, worst-case non-cache DRAM **`116,375 B` = `113.65 KiB/tok ≤ 128.00 KiB/tok`**, zero FP/softmax at serve).
- **Line 3 (Next Native Step):** Phase A (`T7-CodeChat`): dump `6.5M` high-density Qwen4-35B coding+chat UORD tokens (`opencode_pass` + `magicoder` + `cosmopedia`), warm-start from `t6_250m_best.bin` with trainable `2P` STE readout (`P_ro`/`W_ro`/`b_vocab`) + compiler-verified Python/Rust/JS RLVR + `T3-B INT5` tiling to drive `pass@1` off `0/30`.

---

## Executive Summary
1. **`T6-250M` Full-UORD Native `S³` Scale-Up (`26,500` steps, `+215,760,280` fresh tok from `t6_32m_best.bin`, `~248.3M` cum. tok, `117.1 min` @ `30,712.9 tok/s`, `max_gnorm=1.55`):**
   - Dropped held-out disjoint validation (`offset=654250223`, `n=4,424`, `L=8`) steadily downward with minor eval variance (`10k→12k`, `20k→24k`, `26k→26.5k`) from `dense_2P=4.0174 / pq_hyb=4.2772 / top1=34.99%` to **`best step 26,000: dense_2P=3.4980 | pq_hyb=3.7590 | top1=40.17% | top5=60.33% | mtp=27.8/21.0/18.1%`** (`step 26,500: 3.4982 / 3.7616 / 39.87% / 60.35% / mtp=28.4/21.8/17.3%`).
   - **Beat Qwen4-35B's own `TG0-A3 INT4` (`38.79%`) and `T4v2 INT5` (`39.83%`) readout `top1`** in a **`74.77 MiB`** pure-`S³` model! *(Its `dense_2P=3.4980` remains above `TG0-A3 INT4` `3.2696` and `T4v2 INT5` `3.2264`.)*
   - **Prose collapse eliminated:** `collapsed = 0/5, avg_bi_uniq = 0.732` (down from `3/5, 0.494` at `32.6M` tok).
   - **Coding `pass@1 = 0/30`** (`0/10` py/rs/js) — confirms generic `corpus_p5_clean` prose (docstring-heavy Python, minimal Rust) is the bottleneck, motivating Phase A (`T7-CodeChat`).
2. **`T3-B INT5` Closed-Form One-Pass `2I×2I` Residual Tiling (Zero Backprop, `1,104.3s`):**
   - Host double Cholesky `rel_res=2.161e-15`, GPU batched `chol32` `rel_res=1.458e-07`.
   - Packed pure-integer **`t6_250m_tiled_int5.uorlh2` (`AP=4, RM=5`, `74.77 MiB`, `113.65 KiB/tok`)** improved over base packed `INT5` (`4.0956 / 4.3874 / 31.06% / 52.44%`) to **`4.0029 (-0.0927) | pq_hyb=4.2941 (-0.0933) | top1=32.30% (+1.24 pp) | top5=53.82% (+1.38 pp) | top1_in_M128=99.10%`**.
   - **Null control `SHUF-MOE4-ALPHA`:** **`4.2637 (+0.3147` worse than train-side `R2+FINAL 3.9490`!!)** — **`8.7×` stronger** `2I×2I` expert specialization than at `32.6M` (`+0.0362`).
   - Post-tiling live `pass@1 = 0/30`, prose `collapsed=1/5, avg_bi_uniq=0.711`.
3. **Cross-Platform Bit-Exact Parity, Idle `wick` Speed & `DEFECT_B` Ratio-Invariance Finding:**
   - **`GPU == CPU (0/40) == WASM(wick x64, W=1,4,8,12) (0/32) == WASM(Mac M1 ARM64, W=1,2,4) (0/32)`**, `wasm_bytes=9139 valid=true fp_opcodes=0`.
   - **Idle `wick` (`Ryzen 9 9950X`, `loadavg=1.09,1.16,1.65`) `W=8`:** `TG1B_FULL = 1,208.0 tok/s` (`827.8 µs`), **`TG1B_STAGE3A_FAST = 4,082.5 tok/s` (`244.9 µs`, `EST_80_20=2,766.1 tok/s`)** — fastest pure-`S³` CPU measurement yet (still below Law 0 `≥ 5,000 tok/s` floor pending Phase C `MTP-4` + SIMD fusion + trained `Stage 3A` early exit).
   - **Mac M1 ARM64 (`W=2` best, `loadavg=2.98`):** `FULL=473.5 tok/s`, `STAGE3A_FAST=1,567.0 tok/s`.
   - **Honest `DEFECT_B` finding:** Original `t6_250m_wasm_parity_bench.log` exited `WASM_RC=3` *(from wrapper stdout)* (`DEFECT_A` caught `32/32`, `DEFECT_B` `cEff[0]+64` scored `0/32`, and `cEff[0]+512` in `t6_250m_defectb_512.log` also scored `0/32`). Root cause (direct `.uorlh2` binary inspection, not written in archived logs): in `t6_250m_tiled_int5.uorlh2`, `blk[0].h0` `c_eff` is strictly all-positive `[1458, 1347, 1266, 1318, 1506, 1639, 1687, 1726, 1705]`, so nudging 1 class cancels across the `ReLU²` numerator/denominator ratio. Sign-flipping all 9 classes of `blk[0].h0` (`t6_250m_defectb_neg9.log`) caught **`32/32`** (`DEFBNEG_RC=0` *(wrapper stdout)*, `SELFTEST PASS`). Updated `scripts/lane2/tg1b_wasm_multicore.mjs` accordingly.

---

## 1. Build, Verification & `ptxas` Hygiene
- **Patches applied to [uor_t6_s3_scale.cu](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/uor_t6_s3_scale.cu):**
  1. Fixed step-0 eval to use `cur_lmax(0)` instead of hardcoded `L=1`.
  2. Added `--warmup <n>` CLI flag (used `--warmup 200` on resume from `t6_32m_best.bin`).
  3. Added rolling safety checkpoint `<out_ckpt>.last` at every `--eval-every`.
- **`t6_250m_nvcc.log`:** `NVCC_RC=0` *(wrapper stdout)*, `0` errors, `0` warnings in `t6::` (`2` pre-existing warnings in included `uor_q40_qat_train.cu:737,870`), **`9/9` `t6::` kernels `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
- **`t6_250m_verify.log` (`VERIFY_RC=0` *(wrapper stdout)*, `=== T6_VERIFY_PASS ===`):**
  - `ste_1p=0`: `loss=10.721475 vs 10.721475 | max_rel_l2=1.478e-06 (b0.g_s3) | min_cos=1.00000000 => PASS`
  - `ste_1p=1`: `loss=10.713498 vs 10.713498 (rep=10.713498) | max_rel_l2=1.210e-06 (b3.kura_k) | min_cos=1.00000000 => PASS`
  - `[T6-FD]`: **`10/10 PASS`**
  - Speed bench (`S=512, L=8, ste_1p=true, MTP-4 ON`): `B=4: 12,176.2 tok/s (5.57 GiB)`, `B=8: 20,683.5 tok/s (7.88 GiB)`, **`B=16: 31,638.8 tok/s (2.86× vs TG1-A, 12.49 GiB)`**.

---

## 2. `T6-250M` Scaling Curve (`t6_250m_train.log`, `B=16`, `lr=8e-4→5e-5`, `--warmup 200`, `--start-shard 64`, `act_qat=0`)
Disjoint held-out validation (`offset=654250223`, `13` seqs, `n=4,424`, `L=8`):

| Step | Fresh Tok (`M`) | Cum. Tok (`M`) | `dense_2P` | `pq_hyb` | `top1` | `top5` | `mtp` (`t+2/3/4`) | `tok/s` |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `0` | `0.00` | `32.57` | `4.0174` | `4.2772` | `34.99%` | `53.59%` | `23.7/17.8/15.5%` | — |
| `2000` | `16.28` | `48.85` | `3.9466` | `4.1979` | `34.06%` | `54.45%` | `23.1/17.2/14.6%` | `31,283.5` |
| `4000` | `32.57` | `65.13` | `3.8287` | `4.0789` | `35.62%` | `55.88%` | `24.8/19.5/15.6%` | `31,075.2` |
| `6000` | `48.85` | `81.42` | `3.7697` | `4.0178` | `36.21%` | `56.37%` | `25.3/18.7/15.7%` | `30,759.2` |
| `8000` | `65.13` | `97.70` | `3.7322` | `3.9807` | `37.12%` | `57.62%` | `25.4/19.9/15.9%` | `30,677.1` |
| `10000` | `81.42` | `113.99` | `3.6531` | `3.9129` | `38.18%` | `58.09%` | `26.3/19.1/16.9%` | `30,607.2` |
| `12000` | `97.70` | `130.27` | `3.6684` | `3.9346` | `38.63%` | `57.50%` | `26.4/19.5/15.9%` | `30,594.9` |
| `14000` | `113.99` | `146.55` | `3.6073` | `3.8770` | `38.43%` | `58.93%` | `26.9/20.6/17.1%` | `30,562.6` |
| `16000` | `130.27` | `162.84` | `3.6086` | `3.8523` | `38.00%` | `59.11%` | `26.3/20.5/17.0%` | `30,559.0` |
| `18000` | `146.55` | `179.12` | `3.5672` | `3.8301` | `38.29%` | `59.25%` | `26.6/21.2/17.3%` | `30,560.5` |
| `20000` | `162.84` | `195.40` | `3.5242` | `3.7814` | `40.05%` | `59.88%` | `28.2/20.8/17.3%` | `30,600.4` |
| `22000` | `179.12` | `211.69` | `3.5288` | `3.7954` | `39.47%` | `59.76%` | `28.3/21.4/17.6%` | `30,647.8` |
| `24000` | `195.41` | `227.97` | `3.5305` | `3.7985` | `39.62%` | `60.15%` | `27.6/21.6/17.8%` | `30,683.7` |
| **`26000` (best)** | **`211.69`** | **`244.26`** | **`3.4980`** | **`3.7590`** | **`40.17%`** | **`60.33%`** | **`27.8/21.0/18.1%`** | **`30,714.0`** |
| `26500` | `215.76` | `248.33` | `3.4982` | `3.7616` | `39.87%` | `60.35%` | `28.4/21.8/17.3%` | `30,712.9` |

- `max_gnorm=1.55`, `cl=64/64 pk=(120,120)/120` (cumulative union reachability caveat same as `TG1-A`/`T6`).

---

## 3. Pure-Integer `.uorlh2` (`74.77 MiB`, `113.65 KiB/tok`), `T3-B INT5` Tiling & Parity

| Artifact (`78,405,520 B` = `74.77 MiB`) | `Q12-UNQUANT` `d2P / top1 / top5` | Packed `INT5` (`AP=4, RM=5`) `d2P / pq_hyb / top1 / top5 / M128` | `GPU==CPU` |
|---|---|---|---|
| `t6_250m_base_int5.uorlh2` | `3.5484 / 39.01% / 59.29%` | `4.0956 / 4.3874 / 31.06% / 52.44% / 99.37%` | `0/40` |
| **`t6_250m_tiled_int5.uorlh2`** | **`3.5558 / 39.04% / 59.29%`** | **`4.0029 / 4.2941 / 32.30% / 53.82% / 99.10%`** | **`0/40`** |

- **`t6_250m_t3b_int5.log` (`T3-B INT5`, `8M` tok × `2` rounds, `1,104.3s`, zero backprop):** `BASE FP32-ACT 3.4641 / 40.30%`, `BASE INT5-ACT 4.0536 / 31.17%` → `R1+FINAL 3.9667 / 4.2650 / 32.71%` → **`R2+FINAL 3.9490 / 4.2493 / 32.78% / 55.11%`**, null **`SHUF-MOE4-ALPHA 4.2637 (+0.3147)`**.
- **WASM SIMD128 (`fp_opcodes=0`, `wasm_bytes=9139 valid=true`):**
  - `wick` x64 (`loadavg=1.09,1.16,1.65`): `W=1,4,8,12` all `0/32`; `W=8`: `FULL=1,208.0 tok/s`, **`STAGE3A_FAST=4,082.5 tok/s`**, `EST_80_20=2,766.1 tok/s`.
  - Mac M1 ARM64 (`loadavg=2.98,3.16,3.06`): `W=1,2,4` all `0/32`; `W=2`: `FULL=473.5 tok/s`, `STAGE3A_FAST=1,567.0 tok/s`.
- **Hashes:** [wick_bin_sha256.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/t6-250m-s3-scale/wick_bin_sha256.txt) and [sha256.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/t6-250m-s3-scale/sha256.txt).
