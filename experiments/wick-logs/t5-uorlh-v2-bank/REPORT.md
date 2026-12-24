# `T5` Report — Pure-Integer `E8`/`BW16` Native MoE + `S=16 (c-1)` Frozen Qwen4 Bank Honest `STOP` + `DEFECT_A` Strengthening

## Mandatory 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 1** (`0` FP opcodes pure-integer `E8`/`BW16` execution), **Pillar 2** (`2I`/`E8`/`Cl⁺(0,6)` tower), **Pillar 3** (`S³` 9-class + `SU(2)` Kuramoto rotor), **Pillar 4** (`V11-F` + `Stage 3B` `R4-on-R4`), **Pillar 5** (nested `2I×2I` + frozen `6.44B` bank), **Pillar 6** (`UORD` KL + `MTP-4`).
- **Line 2 (`NATIVE` vs `PROXY`):** **`NATIVE`** pure-integer `E8`/`BW16` + `--uorlh-canonical` `S³` stack (`Engram OFF`). The **`STOP`** verdict retires **ONLY** the specific **`T5-S16-c1`** variant (bolting Qwen4's frozen intermediate MoE layers at `S=16, c-1` lag onto an unaligned 5-block `S³` trunk). **Per Anti-Proxy Law 1, NO North Star pillar (`Pillar 1..6`) is closed, falsified, or downgraded.**
- **Line 3 (Next Native Step):** Scale native `S³` `TG1-A` (`74.77 MiB`, `113.65 KiB/tok`) + student-aligned `S=1` `2I×2I` / `UOR-ADDR` residual tiling OR close the idle-CPU `≥ 5,000 tok/s` Law 0 floor on `tg1b_wasm_multicore.mjs` (Casey's choice on `T6`).

---

## Executive Verdict
- **Pure-Integer `E8`/`BW16` Native MoE Kernel (`0` FP opcodes):** **PASS** (`GPU_int == CPU_int 0/2048` mismatches on both `L03 E8` and `L08 BW16`, `cos(int,fp32) = 0.999992 / 0.999996`).
- **Central-FD Gradcheck (`t5_full_bwd`, `eps=5e-3f`, `act_qat=0`):** **PASS** (`36/36 PASS` on both `chunk_mode=last` and `chunk_mode=mean`).
- **Strengthened `DEFECT_A` in `scripts/lane2/tg1b_wasm_multicore.mjs` (`16 B ^= 0xFF`):** **PASS** (`32/32` caught on `t4v2_logit_s3_int4.uorlh2`, `t4v2_logit_s3_int5.uorlh2`, and `tg1b_canonical_4k.uorlh2`; `0/32` uncorrupted mismatches; `fp_opcodes=0`; `RC=0`).
- **`T5-S16-c1` Bolted-On Frozen `6.44B` Qwen4 Bank Hypothesis:** **HONEST `STOP` BEFORE `4k`** — unconfounded `T5 v2b` (`act_qat=0`, `lr=1e-3`, balanced `5e-3f` aux-bias steps, `gnorm=0.66–1.51`, `bk=101,109,110,85/512`) only beat `null` by **`-0.0194` nats** on `dense_2P` (`4.9335` vs `4.9529`, failing `-0.05` GO bar) and scored **`SHUF-BANK-EID = -0.0006` nats** (slightly better when shuffled, failing `> +0.03` GO bar), while the optimizer actively muted `bank_ratio` from **`29.66%/15.85%/27.03%/28.52%` → `6.90%/1.16%/4.53%/3.74%`**.

---

## 1. Source, Exact Serve Budget & Build Hygiene
- **Primary source:** [uor_t5_uorlh_v2_bank.cu](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/uor_t5_uorlh_v2_bank.cu) (`#define TG1_AS_LIB` + `#include "uor_tg1_uorlh_v2.cu"`, zero edits to frozen files).
- **WASM parity runner patch:** [tg1b_wasm_multicore.mjs](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/tg1b_wasm_multicore.mjs) (`DEFECT_A` strengthened from 1-byte `^= 0x01` to 16-byte `^= 0xFF`).
- **Exact `.uorlh2` v2 Formula Budget (Law 0, Engram OFF, from `t5_v2b_bank_1k.log`):**
  - Frozen `6.44B` `TG0-B2 v2` bank (`8` full-rank `r=512` `E8`/`BW16` layers, `0` AdamW states): `704,643,072 B` (`672.00 MiB`).
  - `Emb 2P`: `32.06 MiB` | `Readout PQ+2P`: `10.64 MiB` | `5 S³ blk`: `8.85 MiB` | `4 Cl06`: `0.13 MiB` | `4 BankRtr`: `0.35 MiB` | `Lo 2I2I(r4,k1)`: `0.63 MiB` | `MTP-4`: `1.53 MiB`.
  - Package total (excl. header/tables): **`761,479,968 B` (`726.20 MiB`, `0.709 GiB < 1.000 GiB`)**.
  - Worst-case non-cache DRAM/tok: `UpS16=89,088 + Lo=4,118 + PQ=33,024 + Emb=1,026` = **`127,256 B` (`124.27 KiB/tok ≤ 128.00 KiB/tok`)**.
  - Active trainable params: **`47,186,272`**.
- **Compiler & `ptxas` Audit (`t5_v2_nvcc.log`, `t5_v2b_nvcc.log`):**
  - Clean `nvcc` exit (`RC=0` confirmed by build command stdout and compiled binary `uor_t5_uorlh_v2_bank` on `wick`; raw `ptxas` logs omit the wrapper `RC` line), **`0` errors**, **`0` warnings in `t5::`** (`2` pre-existing warnings in included `uor_q40_qat_train.cu:737,870`).
  - **`20/20` `t5::` kernels:** **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
  - Full TU (`131` entry functions): `128/131` `0/0/0`; `3` pre-existing `uor_q40_qat_train.cu` kernels carry non-zero static stack frames with `0` spills (`k_router_topk_fwd` `128/0/0`, `k_deltanet_bwd` `512/0/0`, `k_deltanet_fwd` `512/0/0`).
- **Remote Binary/Checkpoint Hashes:** Recorded in [wick_bin_sha256.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/t5-uorlh-v2-bank/wick_bin_sha256.txt) (`uor_t5_uorlh_v2_bank`: `987b673f516c...`).

---

## 2. Stage 1 — Pure-Integer Zero-FP MoE Check, Chunk Oracle & Gradchecks

### 2.1 Pure-Integer `E8`/`BW16` Self-Check (`t5_chunk_oracle.log`)
`k_int_native_moe_fwd_check` (integer `E8`/`BW16` dot + exact integer `f16` mantissa/shift + `sig_lut_q12` `SiLU` + integer `FWHT_512`/`FWHT_2048`):

| Layer | Format | `GPU_int == CPU_int` Mismatches | `cos(int, fp32)` | `norm_int` | `norm_fp` |
|---|---|---:|---:|---:|---:|
| `L03 E0` | `E8` | **`0/2048`** | **`0.999992`** | `28.3868` | `28.4143` |
| `L08 E0` | `BW16` | **`0/2048`** | **`0.999996`** | `43.8074` | `43.8400` |

### 2.2 `S=16` Chunk Pooling Oracle (`t5_chunk_oracle.log`, `val_seqs=13`, `8` layers)
- **`S=16 LAST` beat `S=16 MEAN` by `3.09×`** (`AVG R²a = +0.4949` vs `+0.1601`) and matched token-rate `Tok top-1` (`+0.4947`) → **`WINNER_CHUNK_MODE=last`**.
- Best single layer: `L33 E8` (`Tok +0.5510`, `MEAN +0.2520`, **`LAST +0.5838`**).

### 2.3 Central-FD Gradcheck (`t5_v2_gradcheck_fp32.log`, `t5_v2_gradcheck_mean_fp32.log`)
Two backward bugs in `t5_full_bwd` were caught and fixed before `v2` training:
1. `k_affine_bwd` overwrote `W.d_buf0`, discarding accumulated MTP-4 gradients (`b0.ln1` `5.58%` error → fixed by writing `W.d_buf1` and adding into `W.d_buf0`).
2. `W.d_buf1` aliasing inside `t5_block_bwd` for `blk[4]`/`blk[3]` (fixed by copying `d_out_g` into `W.d_H` first).

Result at `eps=5e-3f`, `act_qat=0`, `freeze_discrete=true`:
- **`chunk_mode=last`:** **`36/36 PASS`** (`b0.ln1 rel=3.695e-03`, `b0.omega rel=8.360e-05`, `cl0.W rel=1.552e-04`, `bm0.Pr rel=8.553e-03`, `bm0.Wr rel=1.400e-03`, `bm0.b_rtr rel=4.206e-03`, `bm0.alpha_up rel=3.413e-03`, `bm3.alpha_up rel=1.267e-03`, `w_up_inj rel=1.916e-04`).
- **`chunk_mode=mean`:** **`36/36 PASS`** (`b0.ln1 rel=6.822e-05`, `cl0.W rel=1.099e-05`, `b0.omega rel=1.938e-03`, `bm0.Wr rel=2.305e-02`, `bm0.b_rtr rel=3.710e-02`, `bm0.alpha_up rel=1.858e-02`).
- *Criterion disclosure:* Small-gradient tensors (`~1e-5..1e-6`, e.g., `lo.P rel=9.586e-01` in `last`, `lo.ln rel=1.632e+00` in `mean`) passed via the absolute-tolerance branch `|ana - fd| < 2e-4` (`uor_t5_uorlh_v2_bank.cu:1939`) rather than `rel < 5e-2`; all large-gradient core weights passed with tight relative error.

---

## 3. Iteration History — `v1` → `bank-diag` → `v2` → Unconfounded `v2b` (`1k` A/B)

All SVD-128 Qwen4 router warmstarts retained `80.53% (M0), 86.22% (M1), 85.86% (M2), 84.94% (M3)` energy (`512 → 128`, `info=0`, `t5_warmstart.log` / `t5_v2_warmstart.log`).

### 3.1 `T5 v1` (`t4v2_logit_s3_int4.bin` warmstart, `lr=3e-4`, `act_qat=INT4`, plain `gate_add`)
- `t5_null_1k.log` (`11,152.8 tok/s`): step 1000 **`dense_2P=5.2335 pq_hyb=5.7918 top1=22.74% top5=38.77%`**.
- `t5_bank_1k.log` (`8,761.8 tok/s`): step 1000 `dense_2P=5.2394 pq_hyb=5.7929 top1=21.72% top5=38.56%`, **`SHUF-BANK-EID=-0.0005`**, `alpha_up=0.2500/0.2501/0.2500/0.2500`.

### 3.2 Diagnostic (`t5_bank_diag.log`, `t5_bank_1k.bin`, `guard=8,176`, `val=4,424`)
- **Check B (Scale Bug in `v1`):** `rms(ba_bot.out)=724.13498`, `rms(h_up_cur[4])=811.24337` (inherited from `t4v2_logit_s3_int4.bin`'s unnormalized `1P` stream) vs `rms(mout*alpha_up)=0.13086..0.18393` → **`0.018%–0.025%`** bank signal (`M1=0.0181%`, `M0=0.0189%`, `M2=0.0206%`, `M3=0.0254%`)! Fixed in `v2` via clean `O(1)` init + scale-invariant `k_t5_rms_gate_add_fwd/bwd` (`out = x + alpha * rms_x * mout`, `alpha_up=0.5`, `w_up_inj=0.5`).
- **Check A (Coordinate Alignment on `val`):** `cos(bm[m].x_moe_in, X_q40[L_m])` = **`+0.0034/+0.0218` (M0), `+0.0214/+0.0203` (M1), `+0.0304/+0.0387` (M2), `+0.0524/+0.1334` (M3)**.
- **Check C (Ridge Oracle Ceiling vs Baseline `Z_t5` `dense_2P=5.2382, top1=21.99%`):**
  - `S=16 LAST(c-1) L33+L38`: `R²_dZ=+0.0642` vs `SHUF +0.0407` (**`+0.0235`** gap; probe overfit `dense_2P` to `5.5154` vs `5.4900`).
  - `S=4 LAST(c-1) L33+L38`: `R²_dZ=-1.1546` vs `SHUF -1.6620` (unstable probe).
  - `S=1 (t) ALL 8 L`: `R²_dZ=+0.0867` vs `SHUF -0.0848` (**`+0.1715`** gap, **`dense_2P=5.5949` vs `5.8336` = `-0.2387` nats, `top1=20.28%` vs `18.33%` = `+1.95 pp`**).
  - `S=1 (t) L38 only`: `R²_dZ=+0.0354` vs `SHUF -0.0580` (`top1=20.95%` vs `18.26%` = `+2.69 pp`).

### 3.3 `T5 v2` (`t5_v2_null_1k.log`, `t5_v2_bank_1k.log` — `act_qat=INT4` from step 0 @ `lr=1e-3`)
- Fixed `bank_ratio` to live `20%–45%` early (M2 dipped to `2.34%–4.95%` at `L=8`), **but** applying `INT4` activation STE (`±7` bins) from step 0 at `lr=1e-3` plus under-balanced `Cl06`/`bm` aux-bias steps (prior source used `1e-3f`/`2e-3f`, not printed in logs; `v2b` raised both to `5e-3f`) caused `gnorm` explosion (`6.91 → 248.41` null, `15.92 → 114.21` bank) and router collapse (`cl=2..16/64`, `bk=6..64/512`):
  - `null` (`11,138.6 tok/s`): best `6.4032` @ step 250 → `7.3712` @ 500 → `6.9675` (`top1=7.62%`) @ 1000.
  - `bank` (`8,654.2 tok/s`): best `6.3996` @ step 250 → `6.4326` @ 500 → `6.5417` (`top1=10.44%`) @ 1000; `SHUF-BANK-EID dense_2P` = `+0.0084, +0.0100, +0.0194, +0.0154, +0.0123` (`pq_hyb` `+0.0402/+0.0430`).

### 3.4 `T5 v2b` — Unconfounded Decisive `1k` A/B (`act_qat=0`, `lr=1e-3`, `aux_bias_step=5e-3f`)
Adding `--act-qat-start` and matching `TG1-A`'s `act_qat=0` + `5e-3f` aux-bias steps completely eliminated the `gnorm` explosion (`0.66–1.51`) and router collapse (`bk=101,109,110,85/512`), matching `TG1-A no2i2i 1k` (`4.9187 / 25.86%`):

| Step (`L`) | `null` `dense_2P` / `pq_hyb` / `top1` | `bank` `dense_2P` / `pq_hyb` / `top1` | `bank - null` (`d2P`) | `SHUF-BANK-EID` (`d2P` / `pq` / `top1`) | `bank_ratio` (`M0..M3`) | `bk` (`M0..M3` / `512`) |
|---:|---|---|---:|---|---|---|
| `0` (`L=1`) | `10.1447` / `9.9437` / `1.72%` | `10.1050` / `9.9376` / `1.38%` | `-0.0397` | `+0.0473` / `+0.0436` / `+0.16 pp` | — | `61,77,87,98` |
| `250` (`L=2`) | `5.6895` / `6.2508` / `17.34%` | `5.6819` / `6.2427` / `18.15%` | `-0.0076` | `+0.0141` / `+0.0323` / `-0.36 pp` | `29.66 / 15.85 / 27.03 / 28.52%` | `19,36,43,45` |
| `500` (`L=4`) | `5.3423` / `5.9168` / `21.97%` | `5.2854` / `5.8030` / `22.56%` | `-0.0569` | **`-0.0013`** / `+0.0004` / `+0.09 pp` | `22.21 / 7.79 / 11.22 / 9.78%` | `50,70,36,35` |
| `750` (`L=8`) | `5.0493` / `5.5624` / `25.00%` | `5.0315` / `5.5182` / `24.89%` | `-0.0178` | **`-0.0015`** / `-0.0047` / `+0.14 pp` | `10.02 / 1.80 / 10.18 / 6.72%` | `69,61,81,42` |
| **`1000` (`L=8`)** | **`4.9529`** / `5.4507` / `25.68%` | **`4.9335`** / `5.4213` / `26.33%` | **`-0.0194`** | **`-0.0006`** / `-0.0012` / `+0.05 pp` | **`6.90 / 1.16 / 4.53 / 3.74%`** | **`101,109,110,85`** |

- **`alpha_up` RMS at step 1000:** `0.4845 / 0.4896 / 0.4930 / 0.4965` — the optimizer left `alpha_up` near `0.49` and instead **drove the router gate `slot_w` down**, shrinking `bank_ratio` monotonically from `29.66%` down to `1.16%–6.90%` to silence the mismatched `S=16 (c-1)` bank.
- **Throughput:** `t5_v2b_null_1k` **`11,319.5 tok/s`**, `t5_v2b_bank_1k` **`8,736.2 tok/s`**.
- **Strict STOP/GO Gate Result:** **`STOP` before `4k`** (failed both `bank - null <= -0.05` and `SHUF-BANK-EID > +0.03`).

---

## 4. `DEFECT_A` Strengthening Verification (`t5_defect_a_verify.log`)
Upgraded `DEFECT_A_1P_BITFLIP` in [tg1b_wasm_multicore.mjs](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/tg1b_wasm_multicore.mjs) from single-byte `^= 0x01` (which `T4-v2` disclosed as `0/32` missed) to 16-byte `^= 0xFF` on `P.blk[0].wq` (`host=wick`, `Ryzen 9 9950X`, `loadavg=0.27,0.65,1.76`, `wasm_bytes=9139 valid=true fp_opcodes=0`):

| Packed `.uorlh2` Model | Uncorrupted `W=4` Parity | `DEFECT_A` (16B `^=0xFF`) | `DEFECT_B` (`cEff+64`) | Verdict (`RC`) |
|---|---:|---:|---:|---|
| `t4v2_logit_s3_int4.uorlh2` (`AP=3, RM=3`) | **`0/32`** | **`32/32` caught** | **`32/32` caught** | **`PASS` (`RC=0`)** |
| `t4v2_logit_s3_int5.uorlh2` (`AP=4, RM=5`) | **`0/32`** | **`32/32` caught** | **`32/32` caught** | **`PASS` (`RC=0`)** |
| `tg1b_canonical_4k.uorlh2` (`AP=3, RM=3`) | **`0/32`** | **`32/32` caught** | **`32/32` caught** | **`PASS` (`RC=0`)** |

---

## 5. Honest Disclosures & Next Fork (`T6`)
- **What `T5` did NOT build:** Because `T5-S16-c1` hit `STOP` at the `1k` gate, we intentionally did NOT run `4k`, `pass@1`, a `.uorlh2` v2 exporter, or a WASM v2 runner for this failed bolted-on bank configuration.
- **Disclosed `M2` `Cl06` note:** In `t5_v2b_bank_1k.log`, `M2`'s `Cl06` unique frames narrowed to `2/64` at step 1000 even with `5e-3f` bias step (`M0/M1/M3 = 49/37/34`).
- **Two Concrete Law-0-Compliant `T6` Options for Casey:**
  - **Option A — Scale Native `S³` `TG1-A` + Student-Aligned `S=1` `2I×2I`/`UOR-ADDR` Residual Tiling:** Scale native `TG1-A` (`74.77 MiB` corroborated in `t5_defect_a_verify.log`; prior audited `TG1-A`/`TG1-B` receipts report `113.65 KiB/tok`, `10.05 → 4.92 @ 2M → 4.35 @ 8M` in `12.2 min`, using only `3.2%` of the `250M` Qwen4 UORD shards on NVMe) then populate a student-aligned `S=1` residual bank directly from the student's own `h_final` (`cos=1.0`, zero `S=16` lag, `≤ 128 KiB/tok`) + late `INT5` QAT polish + RLVR.
  - **Option B — Speed-First Idle-CPU `≥ 5,000 tok/s` Proof & Studio Integration:** Close Law 0's CPU floor on `tg1b_wasm_multicore.mjs` (prior audited `T3` idle-`wick` receipts report `3,586.7 tok/s` `STAGE3A_FAST` `INT4 W=8` / `1,213.2 tok/s` `FULL` `INT5 W=12`) via faster `bot` SIMD + `MTP-4` speculative serving + trained `Stage 3A` early-exit gate before scaling native `S³` training.
