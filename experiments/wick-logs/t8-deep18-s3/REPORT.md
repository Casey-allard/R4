# `T8-Deep18` (Phase B1) Report — 18-Effective-Layer `Cl⁺(0,6)` `CHUNK_S=8` Pure-`S³` Trunk + Balanced Multi-Language Distillation + Differential-LR Growth

## Mandatory 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 1** (`1P`/`2P` `Z/256Z` bit-plane STE weights), **Pillar 2** (`2I`/`Cl⁺(0,6)` orthogonal frame reuse), **Pillar 3** (`S³` 9-class `L=8` + `SU(2)` Kuramoto rotor across `18` effective layers), **Pillar 4** (`V11-F` + `CHUNK_S=8` `Stage 3B` `R4-on-R4` eliminating the `pos < 16` dead Upper-R4 zone), **Pillar 5** (`6× 2I×2I` `K=1` `86,400` virtual experts), and **Pillar 6** (balanced `Py`/`Rs`/`JS`/`Prose` Qwen4-35B UORD distillation + unfrozen `2P` STE readout + `MTP-4`).
- **Line 2 (`NATIVE` vs `PROXY`):** **`NATIVE`** pure multi-tiered `S³` `--uorlh-canonical` architecture (`Engram OFF`, runtime exact budget **`103,207,296 B` = `98.43 MiB` = `0.096 GiB << 1.000 GiB`**, worst-case non-cache DRAM **`124,607 B` = `121.69 KiB/tok ≤ 128.00 KiB/tok`**). *(Note: `T8-Deep18` has NOT yet been exported to `.uorlh2` or WASM-verified; audited pure-integer serving remains `t7_tiled_int5.uorlh2`.)*
- **Line 3 (Next Native Step):** **Phase C** (clear Law 0's `≥ 5,000–10,000+ tok/s` single-stream CPU-only WASM SIMD128 floor via `MTP-4` speculative verification + `Stage 3A` early-exit gate + fused SIMD128 kernels), then **Phase B2** (expand sparse `S³` capacity from `98.43 MiB` toward `~800 MiB < 1.000 GiB` via `UOR-ADDR`/`2I³` one-pass tiling at `≤ 128 KiB/tok` + non-abelian Wigner-D `D^j_{m,m'}`).

---

## Executive Summary
1. **Architecture Root-Cause Fixed (`CHUNK_S=8`, `18` Effective `S³` Layers, `220.38M` Trainable Params):**
   - `T6`/`T7`'s `CHUNK_S=16` `k_causal_inject_fwd` zeroed out Upper-R4 for all `pos < 16` (the entirety of short coding prompts) and ran only `3` token-rate blocks at `S_INTER=512`.
   - `T8-Deep18` ([uor_t8_deep18_s3.cu](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/uor_t8_deep18_s3.cu)) grows `T7` into **`8` physical `1P` blocks** (`blk[0]` `bot` `S_INTER=512`, `blk[1..7]` `S_INTER=1024`), **`8` `CHUNK_S=8` Upper-R4 `Cl⁺(0,6)` stages** (reusing `blk[1..2]`), **`8` token-rate `Cl⁺(0,6)` stages** (reusing `blk[3..6]`), `blk[7]` `top_out`, **`4×` Upper-R4 `2I×2I` (`r_e=48, K=1`)**, and **`2×` Lower-R4 `2I×2I` (`r_e=32, K=1`)** = **`18` effective `S³` layers** (`10` live from `pos=0`, `8` Upper-R4 live from `pos >= 8`).
   - Exact runtime budget (`t8_verify.log` `print_t8_budget()`): **`103,207,296 B` (`98.43 MiB`, `0.096 GiB << 1.000 GiB`)** serve package *(stale header comment in `uor_t8_deep18_s3.cu` fixed post-run to match exact runtime printout)*; worst-case non-cache sparse DRAM **`124,607 B` (`121.69 KiB/tok ≤ 128.00 KiB/tok`)** (`up_S8=24697 + lo=65860 + PQ_M128=33024 + emb=1026`, with the `19.43 MiB` `1P` trunk + `528,384 B` `Cl⁺(0,6)` routers assumed cache-resident per `T6`/`T7` convention).
2. **Balanced Multi-Language Corpus w/ Post-Write Contamination Audit (Law 8 Zero Python):**
   - [build_t8_multilang_u16.mjs](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/build_t8_multilang_u16.mjs) (`t8_build_u16.log`): **`13,300,354` tokens** written (`12,137,626` train / `1,162,728` val, `val_code_off=12137626`, `26,600,772 B`). Unique source pools: `py=5,440,130` (`22,415` docs incl. `11,130` OpenCode Python), `rs_uniq=1,377,685` (`code=4,275, qa=948`), `js_uniq=1,440,581` (`code=4,539, qa=1,526`), `cosmo=3,389,380` (`7,510` docs) — split **before** repeating only train-side Rust/JS code up to `2×` *(pre-split diagnostic print `rs=2,370,308, js=2,277,026` was discarded before write)*; `heldout_pre_filtered=28`, **real post-write decoded-buffer audit: `post_write_audited_docs=49147, post_write_leaks=0, out_of_range=0`**.
   - `qwen4_export_uord` (`t8_dump_uord.log`, `3,048.10s` @ `3,897.0 r4_tok/s`): **`11,878,400` tokens** (`24` shards, `1,187,841,344 B`, `aligned=84.14%`, `teacher_nll=2.2340`, `teacher_top1=65.36%`, `tgt_in_top16=93.55%`, `host_fb=0`).
3. **All-Time Best Overall Score, `PROSE d2P`, and `MTP-4` (`t8_s3_train.log`, `t8_deep18_s3_best.bin`):**
   - Diagnosed and fixed the step-2 `Cl⁺(0,6)` frame-scrambling bug (see Section 2), then ran 3-stage differential-LR growth (`Stage 1` frozen readout `1,500` steps → `Stage 2` joint unfreeze `3,500` steps → `Stage 3` zero-WD deep-block wake-up `3,500` steps).
   - **Stage 2 best (`step 3,500`):** `CODE d2P=2.3655 | pq=2.5391 | top1=49.71% | top5=73.84% | mtp=39.1/30.9/25.7% | PROSE d2P=3.4988 | pq=3.6970 | top1=40.30%` (`score=3.2402`, all-time best `PROSE pq` & `top1`).
   - **Stage 3 best (`step 3,500`, `t8_deep18_s3_best.bin`):** **`CODE d2P=2.3539 | pq=2.5285 | top1=49.53% | top5=74.24% | mtp=39.1/31.0/26.2% | PROSE d2P=3.4894 | pq=3.7009 | top1=39.99%`** (**`best_score=3.2262`**, beating `T7`'s unperturbed warm-start `3.2358`, `T6-250M`'s `PROSE d2P=3.4980`, and `T7`'s `PROSE d2P=3.4913`!).
4. **Honest Live Eval & Open Gaps (`pass@1 = 0/30`):**
   - Both Stage 2 (`t8_pass1.log`) and Stage 3 (`t8_s3_pass1.log`) scored **`pass@1=0/30` (`0.0%`: Py `0/10`, Rs `0/10`, JS `0/10`)** with `collapsed=1/5`, `avg_bi_uniq=0.643` (S2) / `0.621` (S3) at `~123–135 tok/s` CUDA stdio.
   - Qualitative leap in multi-language syntax (`t8_s3_chat_probe.log`): exact `add(a, b)` prefix in Python (`return a + b`), Rust (`a + b\n}`), and JavaScript (` a + b`, followed by Python `print`/`def sum` drift); `sumEven` produces a `for`-loop skeleton (with duplicate `sum = 0;` and malformed `if (arr[i] === arr[i[i] {`), and `is_palindrome` emits a palindrome slice idiom (with mismatched variable names `sanitized_string == filtered_chars[::-1`). Remaining failure modes: semantic binding (`sub` → `a + b`, `square` → `x * 1`, `digit_sum` → factorial), boilerplate drift on chat questions, repetition loops, and `blk[4..6]` still at ~17–30% of `blk[3]`'s RMS norm.
   - **Not yet exported to `.uorlh2` or WASM-verified:** `T8-Deep18` stays a CUDA checkpoint milestone (`t8_deep18_s3_best.bin` + `t8_deep18_s3_readout.bin`); audited browser/WASM `.uorlh2` serving stays on `t7_tiled_int5.uorlh2` (`74.77 MiB`, `113.65 KiB/tok`).

---

## 1. Source, Build & Gradcheck Hygiene
- **New Sources (Law 8 Zero Python; zero edits to frozen files):**
  - [build_t8_multilang_u16.mjs](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/build_t8_multilang_u16.mjs)
  - [uor_t8_deep18_s3.cu](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/uor_t8_deep18_s3.cu) (`#define T6_AS_LIB`)
- **`t8_nvcc.log`:** `T8_NVCC_RC=0`, `0` errors, `0` warnings in `t8::`/`t6::` (`2` pre-existing warnings in included `uor_q40_qat_train.cu:737,870`), **`13/13` `t8::` kernels `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
- **`t8_verify.log` (`T8_VER_RC=0`, `=== T8_VERIFY_PASS ===`):**
  - `[MODEL] trainable_params=220382976 (220.38 M)`
  - **`[T8-FD] 11/11 PASS`** (`b0.g_s3 rel=2.400e-03` at `eps=5e-5` after diagnosing 18-layer nonlinearity curvature at `eps=2e-4`, `b4.wq 3.773e-03`, `b4.wg 8.183e-04`, `clm0.W 1.406e-04`, `mu0.U 4.969e-04`, `mu0.V 4.959e-05`, `ml1.U 4.146e-03`, `ml1.alpha 9.792e-04`, `ro.P_ro 1.647e-05`, `ro.W_ro 2.385e-04`, `ro.b_vocab 2.551e-05`).
  - `[WARM-START] CODE d2P=2.3554 pq=2.5291 top1=49.89% | PROSE d2P=3.5216 pq=3.7532 top1=39.53%`
  - `[BENCH B=8 T=4096] 601.22 ms/step | 6812.8 tok/s | VRAM=15.91 GiB / 23.52 GiB`

---

## 2. Root-Cause Diagnosis & All 4 Training Runs (Disclosed Honestly)

1. **Initial Hot-LR Run (`t8_train.log`, `B=8`, `8,000` steps, `4,897.2s`, `lr=5e-4→4e-5`, `ro_mult=0.25`, `unfreeze_ro=1`):**
   - Shocked `step 0 → 1000` (`CODE d2P: 2.3554 → 2.7614`, `PROSE: 3.5216 → 3.8115`), then recovered monotonically to `step 8000: CODE d2P=2.4509 pq=2.7048 top1=49.58% mtp=39.6/31.1/26.3% | PROSE d2P=3.5638 pq=3.9062 top1=39.47%` (`best_score` stayed at step 0 `3.2358`).
   - Also discovered a missing `.last` readout save (fixed in subsequent rebuild via `if (unfreeze_ro) ro.save_pq_bin(out_ro + ".last", fa);`).
2. **Root-Cause Bug Caught — Step-2 `Cl⁺(0,6)` Frame Scrambling:**
   - `clr_mid[0,4]` wrapped live pre-trained `T7` `blk[3]` with `W_cl=0, bias=0`. At step 1, `k_update_bias_bal` penalized `bias[0]` and boosted `bias[1..31]`, ejecting live `blk[3]` out of its trained identity frame `0` on step 2.
   - **Fix:** Copy `clr_up[0..3] → clr_up[4..7]`, pin `clr_mid[0,4]` to identity frame `0` (`bias[0]=2.0`, skip `k_update_bias_bal`), break symmetry on `clr_mid[1,2,3,5,6,7]`, tame `k_update_bias_bal` (`5e-4`), add `--old-lr-mult`, and disable weight decay on newly grown layers when `old_lr_mult < 0.5`.
3. **3-Minute Zero-Shock Probe (`t8_probe300.log`, `300` steps, `195s`, `lr=2e-4→1.5e-4, old_mult=0.10`, frozen readout):**
   - `step 0: 2.8507` *(higher than `2.3554` because copying `clr_up[4..7]` changed initial Upper-R4 frames)* → `step 100: 2.6331` → `step 200: 2.5446` → `step 300: 2.4992` (`PROSE 3.9025 → 3.6239`, `best_score=3.4051`). Zero post-step-0 shock, strictly monotonic.

### Stage 1 (`t8_s1_train.log`, `901.1s`, `lr=2e-4→6e-5, old_mult=0.10`, frozen readout)
| Step | Tokens (`M`) | `CODE d2P` | `CODE pq` | `CODE top1` | `CODE mtp` | `PROSE d2P` | `PROSE pq` | `PROSE top1` |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `0` | `0.00` | `2.8507` | `3.0852` | `42.33%` | `30.8/22.8/18.7%` | `3.9025` | `4.2218` | `33.48%` |
| `500` | `2.02` | `2.4462` | `2.6259` | `48.71%` | `37.4/28.9/24.4%` | `3.6055` | `3.8624` | `38.70%` |
| `1000` | `4.05` | `2.3893` | `2.5599` | `49.31%` | `37.6/30.0/24.9%` | `3.5527` | `3.8010` | `39.22%` |
| `1500` | `6.07` | `2.3753` | `2.5471` | `49.67%` | `38.2/29.7/25.0%` | `3.5331` | `3.7871` | `39.53%` |

### Stage 2 (`t8_s2_train.log`, `2,164.3s`, `lr=1e-4→1.5e-5, old_mult=1.00, ro_mult=0.20, unfreeze_ro=1`)
| Step | Tokens (`M`) | `CODE d2P` | `CODE pq` | `CODE top1` | `CODE top5` | `CODE mtp` | `PROSE d2P` | `PROSE pq` | `PROSE top1` |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `0` | `0.00` | `2.3753` | `2.5471` | `49.67%` | `73.18%` | `38.2/29.7/25.0%` | `3.5331` | `3.7871` | `39.53%` |
| `500` | `2.02` | `2.4336` | `2.5878` | `49.20%` | `73.00%` | `37.6/28.8/24.3%` | `3.6036` | `3.8174` | `38.97%` |
| `1000` | `4.05` | `2.4190` | `2.5949` | `48.36%` | `73.18%` | `38.1/29.6/24.6%` | `3.5630` | `3.7670` | `39.08%` |
| `1500` | `6.07` | `2.4244` | `2.5818` | `49.13%` | `72.89%` | `37.5/29.6/24.2%` | `3.5617` | `3.7864` | `38.81%` |
| `2000` | `8.09` | `2.4097` | `2.5782` | `49.47%` | `73.13%` | `38.6/29.4/25.3%` | `3.5386` | `3.7553` | `39.35%` |
| `2500` | `10.12` | `2.4003` | `2.5599` | `49.76%` | `73.84%` | `38.6/29.7/25.4%` | `3.5201` | `3.7494` | `39.81%` |
| `3000` | `12.14` | `2.3831` | `2.5401` | `49.84%` | `74.02%` | `38.5/30.2/25.5%` | `3.5074` | `3.7250` | `39.96%` |
| `3500` | `14.16` | `2.3655` | `2.5391` | `49.71%` | `73.84%` | `39.1/30.9/25.7%` | `3.4988` | **`3.6970`** | **`40.30%`** |

### Stage 3 Deep-Block Wake-Up (`t8_s3_train.log`, `2,242.1s`, `lr=6e-4→6e-5, old_mult=0.05, ro_mult=0.025` [printed `0.03`], zero-WD on new layers)
| Step | Tokens (`M`) | `CODE d2P` | `CODE pq` | `CODE top1` | `CODE top5` | `CODE mtp` | `PROSE d2P` | `PROSE pq` | `PROSE top1` |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `0` | `0.00` | `2.3655` | `2.5267` | `49.71%` | `73.84%` | `39.1/30.9/25.7%` | `3.4988` | `3.7097` | `40.30%` |
| `500` | `2.02` | `2.4331` | `2.5863` | `48.84%` | `73.58%` | `38.2/29.2/24.8%` | `3.5870` | `3.7939` | `39.40%` |
| `1000` | `4.05` | `2.4007` | `2.5704` | `49.09%` | `73.98%` | `38.0/30.1/24.9%` | `3.5656` | `3.7869` | `38.83%` |
| `1500` | `6.07` | `2.4062` | `2.5677` | `49.56%` | `73.47%` | `38.0/30.1/25.2%` | `3.5477` | `3.7757` | `38.88%` |
| `2000` | `8.09` | `2.3939` | `2.5894` | `49.78%` | `73.56%` | `38.9/29.9/25.7%` | `3.5210` | `3.7584` | `39.67%` |
| `2500` | `10.12` | `2.3826` | `2.5632` | `49.93%` | `73.82%` | `38.9/30.7/25.2%` | `3.5104` | `3.7254` | `39.96%` |
| `3000` | `12.14` | `2.3636` | `2.5221` | `49.47%` | `73.89%` | `38.7/30.4/25.6%` | `3.4914` | `3.7252` | `39.85%` |
| `3500` | `14.16` | **`2.3539`** | `2.5285` | `49.53%` | **`74.24%`** | **`39.1/31.0/26.2%`** | **`3.4894`** | `3.7009` | `39.99%` |

- **Saved best:** `score=3.2262 -> t8_deep18_s3_best.bin + t8_deep18_s3_readout.bin` *(best `MTP-4` among saved/winning checkpoints; discarded hot-LR `t8_train.log` reached `40.0/30.6/26.2%` at step `7000` and `39.6/31.1/26.3%` at step `8000` with worse `CODE d2P=2.4509 / PROSE d2P=3.5638`)*.
- **Woken RMS weight norms (`t8_deep18_best.bin → t8_deep18_s3_best.bin`, measured directly on `wick`):**
  - `blk[4].wo`: `0.0310 → 0.0508` (`+64%`), `wd`: `0.0127 → 0.0257` (`2.02×`)
  - `blk[5].wo`: `0.0117 → 0.0330` (`2.82×`), `wd`: `0.0116 → 0.0245` (`2.11×`)
  - `blk[6].wo`: `0.0109 → 0.0288` (`2.64×`), `wd`: `0.0117 → 0.0247` (`2.11×`)
  - `moe_lo[1].gate_sc`: `0.0307 → 0.0587` (`1.91×`)
  - Warm-started trunk stayed rock-solid (`blk[0..3,7].wo`: `0.1123, 0.1583, 0.1699, 0.1689, 0.1808`; `moe_up[0..3].gate_sc`: `0.3526, 0.4044, 0.3934, 0.4025`; `moe_lo[0].gate_sc`: `0.4306`).

---

## 3. Live 30-Task Coding `pass@1` & 10-Prompt Chat/Code Probes
- **Stage 2 (`t8_pass1.log`, `t8_chat_probe.log`):** `pass@1=0/30` (`py 0/10, rs 0/10, js 0/10`), `collapsed=1/5, avg_bi_uniq=0.643`, CUDA stdio `~124.8 tok/s` mean (`109.5–139.6`). Notable generations: `pub fn add(a: i64, b: i64) -> i64 {\n` → `"    a + b\n}\n\n"`; `exports.add = (a, b) =>` → `" a + b\n"` *(then repeats `a + b` and stray `}`)*; `js_ho_square` → `"    return (x * x)\n"`.
- **Stage 3 (`t8_s3_pass1.log`, `t8_s3_chat_probe.log`):** `pass@1=0/30` (`py 0/10, rs 0/10, js 0/10`), `collapsed=1/5, avg_bi_uniq=0.621`, CUDA stdio `~129.7 tok/s` mean (`116.2–140.5`). Notable generations: `def add(a, b):\n` → `"    return a + b\n"`; `pub fn add(a: i64, b: i64) -> i64 {\n` → `"    a + b\n}\n"`; `exports.add = (a, b) =>` → `" a + b\n"` *(followed by Python `print`/`def sum` drift)*; `function sumEven(arr) {\n` → JS `for`-loop skeleton *(with duplicate `sum = 0;` and `if (arr[i] === arr[i[i] {`)*; `def is_palindrome(s):\n` → `"    return sanitized_string == filtered_chars[::-1"` *(mismatched variable names)*.
- **Honest Failure Analysis:** `blk[4..6]` are still at ~17–30% of `blk[3]`'s amplitude, `98.43 MiB` `1P` leaves `~900 MiB` of `< 1 GB` capacity unused, and semantic binding (`sub → a + b`, `square → x * 1`, Magicoder competitive-programming boilerplate in chat answers) remains the main blocker to non-zero `pass@1`.

---

## 4. Checksums
- Local raw logs & report checksums: [sha256.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/t8-deep18-s3/sha256.txt)
- Remote `wick` binary & checkpoint checksums: [wick_bin_sha256.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/t8-deep18-s3/wick_bin_sha256.txt)
