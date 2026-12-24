# Gate 2B Report — Non-Abelian Wigner-D (`D¹+D²` on `2I`) + `Cl(0,6)` 64-Frame Upper-R4 Gauge

**Date:** 2026-12-24  
**Host:** `wick` (`RTX 4090` 24 GB SM 8.9; CPU: `AMD Ryzen 9 9950X 16-Core Processor`, 32 threads, `loadavg=3.39,3.10,2.50`)  
**Preset:** `--uorlh-canonical` (pure multi-tiered `S³ ≅ SU(2)` `L=1→2→4→8 + Sobolev` + `Stage 3B (1,6,1)@8` + `SO(2) 2I×2I` + `Tile4 B₄` + `V11-F` + `CSR2` + `MTP-4`, **Engram OFF**)  
**Budget:** `3,000` steps × `batch=16 × seq=256` = **`12.29M` tokens** (`5,559,092` train / `617,676` strictly held-out val; zero overlap; Qwen4 top-32k `UORD v1`, `alpha=0.500`, `temp=1.00`, `lr=0.0008`, `clip_norm=1.0`).  
**Note on `trainer_commit`:** Trainer logs print `ea7a6abfec8a824c8c58f650e9ddb0521cd38385` because `wick`'s checkout sat at `ea7a6ab` with uncommitted Stage 1 / Track 2A / Track 2B files synced for this run; all source files are committed together on `main` after audit.

---

## 3-Line North-Star Alignment Check (Law 6)

- **Pillars:** Pillar 3 (non-abelian Wigner-D `D¹` `3×3` + `D²` `5×5` on `2I`) and Pillars 2/4 (`Cl(0,6)` 64-frame orthogonal `E8` gauge around Upper-R4 `Stage 3B` blocks `1..6`).
- **Classification:** **`NATIVE`** (exact pre-contracted `T_h[0..120]` Q10 tables with zero extra serving multiplies and zero extra non-cache DRAM bytes/tok; exact `Cl(0,6)` signed-permutation frames with `g³ = g⁻¹`).
- **Next Native Step:** Follow up with a `Cl(0,6)`-alone vs shuffled-frame null control, then run a longer scaling probe (`50M–200M` tok) + 24-block capacity / one-pass tiling work under `--uorlh-canonical`.

---

## 1. Controlled 3-Arm Ablation vs Gate 2A `SH-2` Baseline

All runs share identical data, split, `UORD v1` teacher packets, seeds, hyperparams, and `56,270,848 B` (`56,266,752 B` for Gate 2A `SH-2`) package size.

| Arm | `val_nll` | Δ vs `SH-2` | Δ vs `2B-3` Null | `est_BPB` | `Serve_Top1` | `MTP-TF` (`tok/cyc`) | `MTP-AR` (`tok/cyc`) | Train `tok/s` (`wall`) | `avg_bi_uniq` / `collapsed` | `pass@1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SH-2` (Gate 2A, 9-class) | `5.7585` | — | `+0.0080` | `2.185` | `20.70%` | `20.42%` (`1.123`) | `1.538` | `64,584` (`190.3s`) | `0.319` / `5/5` | `0/30` |
| `SH-2 null-perm` (frozen rotor) | `5.7480` | `-0.0105` | `-0.0025` | `2.181` | `20.69%` | `20.14%` (`1.121`) | `1.341` | `64,950` (`189.2s`) | — | — |
| **`2B-1` (`+Wigner-D`)** | **`5.7518`** | `-0.0067` | `+0.0013` | `2.182` | `20.75%` | `20.42%` (`1.120`) | `1.233` | `64,468` (`190.6s`) | `0.328` / `5/5` | `0/30` |
| **`2B-2` (`+Wigner-D + Cl(0,6)`)** | **`5.6785`** | **`-0.0800`** | **`-0.0720`** | **`2.154`** | **`21.42%`** | **`20.71%` (`1.126`)** | `1.378` | **`66,588` (`184.5s`)** | `0.234` / `4/5` | `0/30` |
| `2B-3` (dual null: `perm + fixed`) | `5.7505` | `-0.0080` | — | `2.182` | `20.76%` | `20.50%` (`1.116`) | `1.439` | `64,611` (`190.2s`) | `0.328` / `5/5` | `0/30` |

### Key Raw Diagnostics at `step=3000`
- **`2B-1`:** `grad_w1=1.474e-3`, `grad_w2=1.769e-3`, `w1_rms=0.02980`, `w2_rms=0.00467`, `overflow_groups=0`, `GPU==CPU==disk parity=0x0cf1a72c844b25e2`, `MTP-AR 192/192 exact (90 cycles)`.
- **`2B-2`:** `grad_w1=2.534e-3`, `grad_w2=2.662e-3`, `w1_rms=0.01493`, `w2_rms=0.00225`, **`grad_cl06_frame=3.522e-4`, `w_cl06_rms=0.16914`, `frame_ent=0.4650`, `uniq_frames=17/64`** (`29/64` at step 1000, `27/64` at step 2500), `overflow_groups=0`, `GPU==CPU==disk parity=0x14467c2f21560a24`, `MTP-AR 192/192 exact (82 cycles)`.
- **`2B-3`:** `grad_w1=1.024e-3`, `grad_w2=1.878e-3`, `w1_rms=0.01795`, `w2_rms=0.00603`, `grad_cl06_frame=0.000e0`, `w_cl06_rms=0.00000`, `frame_ent=0.0000`, `uniq_frames=1/64`, `overflow_groups=0`, `GPU==CPU==disk parity=0xd0c13981b61ea347` (canonical identity check note printed because train/eval used `null=perm`), `MTP-AR 192/192 exact (82 cycles)`.

### Scientific Interpretation (Honest & Anti-Proxy, Law 1)
1. **`Cl(0,6)` 64-frame Upper-R4 gauge drives the `-0.0800 NLL` (`-0.0720` vs `2B-3` null, `+0.72%` Top-1, `-0.031 BPB`) win in `2B-2`**, with zero extra non-cache DRAM bytes/tok and faster wall-clock (`184.5s`, `66,588 tok/s`).
2. **Non-abelian Wigner-D alone (`2B-1`)** improved `-0.0067 NLL` over `SH-2` (`5.7518` vs `5.7585`), but matched its own dual null (`2B-3`, `5.7505`, `+0.0013`), with Sobolev damping keeping `W¹`/`W²` small (`w1_rms=0.02980`, `w2_rms=0.00467`). **Important:** We have NOT isolated `Cl(0,6)`-alone or a `Cl(0,6)`-shuffled-frame null yet, and per Law 1 neither Wigner-D nor Pillar 3 is falsified at 12.29M tokens.
3. **Honest capability gap:** All 3 arms remain at **`pass@1=0/30`**, `collapsed=4/5` (`2B-2`) to `5/5` (`2B-1`, `2B-3`), and `+1.244 NLL` above Bigram (`4.435`) at 6M-active / `12.29M` tokens. More tokens, larger active core, and/or one-pass tiling are still required for frontier capability.

---

## 2. Multi-Core CPU-Only WASM SIMD128 Serving & Exact DRAM Budget

From `cpu_2b1_wigner.log` and `cpu_2b2_wigner_cl06.log` (`gen_tokens=64`, `0` FP opcodes verified):

| Model | Path | `W` | `exact` | `tok/s` | `dram_B` / tok | `fp_core` / `fp_bar` | `≤ 128 KiB` (`131,072 B`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `2b1_wigner` | `FULL` (8 blk) | `1` / `2` / `4` / `8` | `true` | `1,811.75` / `2,561.52` / `2,470.79` / `2,369.85` | `317,952 B` | `0` / `0` | No |
| `2b1_wigner` | **`FAST_S1_CSR2`** | **`1` / `2` / `4` / `8`** | *(`true`)* | **`5,189.75` / `6,201.71` / `10,193.85` / `8,436.83`** | **`124,416 B`** | *(`0` / `0`)* | **Yes** |
| `2b2_wigner_cl06` | `FULL` (8 blk) | `1` / `2` / `4` / `8` | `true` | `1,652.30` / `2,517.43` / `2,725.19` / `2,273.91` | `317,952 B` | `0` / `0` | No |
| `2b2_wigner_cl06` | **`FAST_S1_CSR2`** | **`1` / `2` / `4` / `8`** | *(`true`)* | `4,358.28` / `8,413.31` / **`9,260.80`** / `7,458.26` | **`124,416 B`** | *(`0` / `0`)* | **Yes** |

*(Parenthesized `true`/`0/0` on `FAST_S1_CSR2` rows are measured on the `FULL` rows using the exact same shared WASM modules; raw `cpu_2b{1,2}_*.log` print those fields on `FULL` rows.)*

- `l2L3HotCoreBytes`: `3,418,440 B` (`2b1`: full `group_table_q10` is `15,360 B`, net **`+14,208 B`** vs `SH-2` `3,404,232 B` after replacing `1,152 B` `class_table_q10`) / `3,420,552 B` (`2b2`, exact `+2,112 B` for `stage3bCl06` tables).
- `dramReadBytesFullDepth = 317,952 B` and `EXACT_BYTES_STAGE3A_S1_CSR2.dramReadBytesAtEarlyExit80 = 163,123 B` (no-Stage-3A `EXACT_BYTES_FULL_MODEL` prints `317,952 B`) exceed `128 KiB/tok`; only `FAST_S1_CSR2` (`124,416 B`) meets `≤ 131,072 B/tok`.

---

## 3. Parity, Build & Test Verification Receipts

- **Stage 1 (`uor-r4-core` on `wick`):** `cargo test --release -p uor-r4-core` -> **`172 passed; 0 failed; 0 ignored`** (`0` warnings, `1.53s`).
- **Locked FNV-1a checksums (Rust == TS/WASM == CUDA):**
  - `rel_idx_fnv64 = 0x0d61170c9c169f55`, `rel_idx_fnv32 = 0x5e915ef5`
  - `d1_q15_fnv64 = 0xd3d69d77a0781a4d`
  - `d2_q15_fnv64 = 0xd7086c33e2d5960d`
- **Track 2A (`uor-r4-cuda-train` on `wick`, SM 8.9):** `0` Rust warnings; all **11** new CUDA kernels compiled with `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`; all 5 smokes passed (`active`, `dual-null`, `--resume`, flags-OFF regression, 60-step non-zero `W¹`/`W²`/`Cl(0,6)` parity).
- **Track 2B (`src/engine/`):** `npm run lint` (`tsc --noEmit`) exit `0` (`0` errors); `34 pass, 0 fail` across `wignerDCl06.test.ts`, `uorMultiCoreSingleStream.test.ts`, `uorlV10E8.test.ts`, `uorlContract.test.ts`.
- **Live Checkpoint `2b2_wigner_cl06.uor-lut` (`wo04_live_2b2.log`):**
  - `nzW1=571/576`, `nzW2=1491/1600`, `nzCl=1015/1024` (all three mechanisms non-zero and trained).
  - **`10/10` live unit tests PASS (`0` skipped)** including `Test 1: live shared-memory single-stream multi-core parity (W=1 vs W=2 vs W=4)` and planted-defect tests.
  - **`24`-token greedy decode after `16`-token prompt:** `eq_js_wasm: true`, `mc_eq_wasm: { W1: true, W4: true, W8: true }`.
  - **Rust trainer export check:** `GPU==CPU parity=0x14467c2f21560a24 | disk reload parity=0x14467c2f21560a24`.
- **Known Open Audit Nits:**
  - `MTP-EVAL TF` omits Engram (irrelevant here since Engram is OFF under `--uorlh-canonical`).
  - Cross-language token-ID check between Rust `uor-r4-core` and TS/WASM on `2b2_wigner_cl06.uor-lut` is covered indirectly via identical wire format + locked checksums + `GPU==CPU==disk` (`0x14467c2f21560a24`) + `JS==WASM==MultiCore(W=1,4,8)`; a direct Rust-vs-TS token hash comparison on `2b2_wigner_cl06.uor-lut` was not re-run in this script.
  - `Cl(0,6)`-only vs shuffled-frame null control remains open for follow-up.

---

- **Independent Audit Verdict:** **`PASS WITH NITS`** (0 blockers; verified `9/9` Gate 2B + `14/14` Gate 2A `sha256.txt` digests, verbatim raw-log match, zero new `.py` files, real integer math, locked checksums across Rust/TS/CUDA, `10/10` live `wo04_live_2b2.log` tests).

## 4. Archived Log Checksums (`sha256.txt`)

```
a9fbbf2a7f17644604bdcc2eded6c79589c65ddb0a388bd7431190c2cb6fb1da  2b1_wigner.log
ccd1ff28218f3af09f2954b87dc462a6a1cd66d54bb65ebdea5ef687242ae2cd  2b2_wigner_cl06.log
5985f95b30b96b9b288fca258ce81aefb8ece4fb45f6ba3a943ec16aada04104  2b3_null.log
473ae1076a9f334113cd4b07bcf736da1eb40828741adce36851584e87550ec8  cpu_2b1_wigner.log
05f7cdc9b8e91bb2615c3a493ee5a6d4982afaa5f3c05d41856eee6093e02c32  cpu_2b2_wigner_cl06.log
1ba5f7d592748447059e939cf2d77b2f044238050d742746b08500ad0227f714  eval_2b1_wigner.log
353fdf840fb08d067d3c682302c8db42dc06ef5d659d74d20b11086072775f53  eval_2b2_wigner_cl06.log
40453e9f284a104336af6be86e6ff0c4525eb731a2d8c45b5597753c0df563e5  eval_2b3_null.log
617ffaf2763ad137e517082a9040279887a13757ce1508e8252d39cdff1561fb  wo04_live_2b2.log
```

All 9/9 SHA-256 digests verified locally on Mac (`shasum -a 256 -c sha256.txt`).
