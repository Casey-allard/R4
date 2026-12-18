# Stage 3 (`R4-on-R4`) Report: Spatial Adaptive Routing (3A) & Temporal Chunk-Rate Upper R4 (3B)

- **Branch:** `stage3-r4-on-r4` (branched off `main` at `b7f4c7c`)
- **Trainer Commit:** `4343f55` (implementation + zero warnings) | **Runner Commit:** `ba9ddee`
- **Hardware:** `wick` (NVIDIA RTX 4090 `sm_89`)
- **Dataset / Config (`VBASE`):** `clean_direct`, `6 × 2048` (`140,083,200` train tokens, `2,000,000` held-out val tokens), `uor-hopf-6m` (`d=512`, `inter=192`, `ne=120`, `nh=8`, `vocab=4096`), `--mem-mode v11f` (`mode 10`), `--weight-code e8v10`, `--carrier-exact-bwd --norm-true-scale --mid-norm-penalty 4 --conv-gain-max 1.20 --w-sh-out-init-q10 2048 --lr 0.0020 --clip-norm 1e30 --steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100`.
- **Runner:** [run_stage3.sh](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/stage3/run_stage3.sh)

---

## 1. Pre-Flight Verification & Integrity (`Bar 3-I`: PASS)

| Check | Result | Details |
|---|---|---|
| Pure-Rust Core + Causality Tests | **PASS (`88/88`)** | `cargo test -p uor-r4-core` on `wick` (includes Stage 3A/3B strict causality, FD gradient checks, FLOP accounting in `stage3.rs`) |
| Release Build & CUDA Register Spills | **PASS (`0` warnings, `0` spills)** | `cargo build --release` zero Rust warnings; `nvcc -arch=sm_89 --ptxas-options=-v` confirmed `0` bytes stack frame / spill stores / spill loads on all 11 new `stage3*` kernels |
| Flags-OFF `0`-step V11-F Resume | **PASS (Bit-Exact)** | `VAL step=0 NLL=2.3175`, `GPU==CPU parity = disk reload parity = 0xbee16f5a6dd04a4d` |
| Flags-OFF Step-1 `--grad-compare` | **PASS (`0` mismatches)** | `132` B3 lines (`B3_EXACT_ZERO`), `243` B2 lines (`B2_EXACT_ZERO`), `12` B1 lines |
| `40`-Step Smokes & `F8` `WO-04` | **PASS (`0` NaNs)** | `F8` (`WO-04` `12/12`, parity `0x63feeb2e4c2adbd5`), `S3A-Gate` (`frac 0.4531 -> 0.3555`, `val 7.0395`), `S3A-Rand` (`frac 0.3242`, `val 7.1203`), `S3B-Chunk4` (`val 7.2781`), `S3B-Chunk8` (`val 7.1114`) |
| Bake-Off Exported `WO-04` & Parity | **PASS (`12/12` on all 3)** | `F12` (`0x8b69be4ce7d3224e`), `F8` (`0x2b44b0a617a8422d`), `F9` (`0xdf0f8d6966505d17`) all passed `WO-04` `12/12` (`0` fail, `0` skipped) |

---

## 2. Seven-Arm `2,000`-Step Bake-Off Results (`clean_direct`, `6 × 2048`)

| Arm | Config | Total Blocks | Avg Active Blocks/Tok | Val2000 NLL | BPB | Train tok/s | Wall s | `dhmem` | `d_qk` | Extra / Export |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`F12`** | 12 flat blocks | 12 | 12.00 | **3.3021** | 2.565 | 47,807 | 514.1 | 0 | 0 | `WO-04=12/12`, parity `0x8b69be4ce7d3224e` |
| **`F8`** | 8 flat blocks | 8 | 8.00 | **3.4105** | 2.649 | 75,252 | 326.6 | 0 | 2 | `WO-04=12/12`, parity `0x2b44b0a617a8422d` |
| **`F9`** | 9 flat blocks | 9 | 9.00 | **3.3830** | 2.628 | 67,356 | 364.9 | 0 | 10 | `WO-04=12/12`, parity `0xdf0f8d6966505d17` |
| **`S3A-Gate`** | `6 + 6` causal gate (`p=0.333`) | 12 | 7.76 (eval) | **3.3757** | 2.622 | 55,782 | 440.6 | 0 | 163,037 | `eval_active_frac=0.2937`, `b_s3a=-947` |
| **`S3A-Rand`** | `6 + 6` random (`p=0.333`) | 12 | 7.99 (eval) | **3.3902** | 2.634 | 64,725 | 379.7 | 0 | 47,196 | `eval_active_frac=0.3320`, `b_s3a=0` |
| **`S3B-Chunk4`** | `(3,6,3)`, stride `S=4` | 12 | **7.50** | **3.3767** | 2.623 | 67,976 | **361.5** | 0 | **1** | `w_up_inj`: mean `+0.2795`, rms `0.3082`, max `0.7402` |
| **`S3B-Chunk8`** | `(4,4,4)`, stride `S=8` | 12 | **8.50** | **3.3528** | 2.605 | 62,089 | **395.8** | 0 | **0** | `w_up_inj`: mean `+0.1970`, rms `0.2385`, max `0.7871` |

### Validation NLL Trajectory (every 250 steps)

| Arm | 0 | 250 | 500 | 750 | 1000 | 1250 | 1500 | 1750 | 2000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F12` | 8.4399 | 5.0174 | 4.2546 | 3.9104 | 3.7008 | 3.5474 | 3.4558 | 3.3745 | **3.3021** |
| `F8` | 8.4297 | 5.2408 | 4.4225 | 4.0428 | 3.8240 | 3.6665 | 3.5687 | 3.4840 | **3.4105** |
| `F9` | 8.4296 | 5.2210 | 4.4079 | 4.0298 | 3.8094 | 3.6512 | 3.5524 | 3.4650 | **3.3830** |
| `S3A-Gate` | 8.4366 | 5.0725 | 4.3230 | 3.9914 | 3.7812 | 3.6285 | 3.5259 | 3.4564 | **3.3757** |
| `S3A-Rand` | 8.4367 | 5.1012 | 4.3386 | 3.9990 | 3.7926 | 3.6418 | 3.5457 | 3.4629 | **3.3902** |
| `S3B-Chunk4` | 8.4424 | 5.1165 | 4.3485 | 3.9961 | 3.7815 | 3.6303 | 3.5346 | 3.4475 | **3.3767** |
| `S3B-Chunk8` | 8.4383 | 5.0864 | 4.3281 | 3.9706 | 3.7539 | 3.6050 | 3.5061 | 3.4235 | **3.3528** |

---

## 3. Pre-Registered Bar Grading

1. **`Bar 3-I` (Integrity):** **PASS.** Zero NaNs across all 7 runs, `dhmem = 0` on all 7 runs, causality & FD checks pass (`88/88`), flags-OFF zero-regression bit-exact, `WO-04` `12/12` on `F8`/`F9`/`F12`.
2. **`Bar 3A-1` (Spatial Adaptive Routing):** **PARTIAL / FAIL ON THROUGHPUT.**
   - **NLL Quality: PASS.** `S3A-Gate` (`3.3757`, only `7.76` active blocks/tok on eval) beats `F8` (`3.4105`, `8.00` active blocks/tok) by **`-0.0348` NLL** (bar: `>= 0.010`), beats `S3A-Rand` (`3.3902`) by **`-0.0145` NLL** (bar: `>= 0.005`), and even beats `F9` (`3.3830`, `9.00` blocks).
   - **Training Wall Speed: FAIL (`440.6s` vs `F8` `326.6s`).** Why:
     1. Across `B = 6` sequences, dense compaction pads to `k_max = max_b(k_b)`, which reached `~989–1297 / 2048` (`~55%` instead of `33%`) as the learned gate specialized by sequence content, reducing GPU savings (`k_max` batch skew).
     2. All `12` blocks still run `AdamW` weight commits (`e8v10`), and blending residuals induced `163,037` `d_qk` fuse hits (`47,196` in `S3A-Rand`).
3. **`Bar 3B-1` (Temporal `R4-on-R4` Chunk-Rate Upper Planner):** **NLL MARGIN PASS (3.0×–3.4×); MIXED ON LITERAL `F8`/`F9` WALL TIME — BUT STRICTLY BREAKS THE EQUAL-TIME FLAT PARETO FRONTIER.**
   - **Equal-FLOP NLL Quality: STRONG PASS.**
     - `S3B-Chunk4` (`7.50` active blocks/tok — **strictly fewer active FLOPs than `F8`'s `8.00`**) hits **`3.3767`**, beating `F8` (`3.4105`) by **`-0.0338` NLL** (`3.4×` the `0.010` bar) and beating `F9` (`3.3830`, `9.00` blocks) by `-0.0063`.
     - `S3B-Chunk8` (`8.50` active blocks/tok — **strictly fewer active FLOPs than `F9`'s `9.00`**) hits **`3.3528`**, beating `F9` (`3.3830`) by **`-0.0302` NLL** (`3.0×` the `0.010` bar)!
   - **Literal Wall Time vs `F8` / `F9`:** `S3B-Chunk4` took `361.5s` (longer than `F8`'s `326.6s`, **faster** than `F9`'s `364.9s`); `S3B-Chunk8` took `395.8s` (longer than `F9`'s `364.9s`). Why? During training, optimizer `adamw_v10_split` commits still execute for all `12` blocks regardless of `T_up < T` (whereas `F8`/`F9` only commit `8`/`9` blocks' `adamw_v10` E8 planes).
   - **Flat Pareto Frontier Check (`Wall Time` vs `Val2000 NLL` across `F8`, `F9`, `F12`):**
     - `F8 -> F9`: `326.6s -> 364.9s` (`3.4105 -> 3.3830`), **`S3B-Chunk4`** lands at **`361.5s` and `3.3767`** — **strictly dominating `F9` in both time and NLL!**
     - `F9 -> F12`: linear time interpolation at `395.8s` gives flat `F9.2` ≈ `3.3662` NLL; **`S3B-Chunk8`** hits **`3.3528`**, beating the equal-wall-time flat curve by **`-0.0134` NLL** (`+29.5%` faster than `F12` while recovering **`53.3%`** of the `F8 -> F12` NLL gap!).
   - **Stability:** `S3B-Chunk4` had only `1` `d_qk` fuse hit and `0` `dhmem` fuse hits; **`S3B-Chunk8` had `0` `dhmem` AND `0` `d_qk` fuse hits** (`0` across the entire 2,000-step run!), with smooth `w_up_inj` evolution (`+0.2500 -> +0.1970` mean, `0.2385` rms).

---

## 4. Key Takeaways & Next Decisions

1. **Temporal `R4-on-R4` (`S3B`) is the clear Stage 3 winner:**
   - **Zero `d_qk` / `dhmem` instabilities** (`0` fuse hits in `S3B-Chunk8`), cleanly beats every equal-FLOP and equal-wall-time flat baseline (`F8`, `F9`, interpolated `F9.2`), and shrinks active inference FLOPs to `8.5/12` (`S=8`) or `7.5/12` (`S=4`) with **no optimizer step overhead at serve time** (`1.41×–1.60×` fewer block evals per token at inference, PLUS `4×–8×` longer effective associative memory horizon in Upper R4!).
2. **Spatial `S3A` (`S3A-Gate`) validates content-adaptive specialization** (`-0.0145` NLL over `S3A-Rand` and `-0.0348` over `F8`), showing the causal threshold gate routes meaningfully without future leakage, though batch `k_max` skew makes dense GPU training slower than `S3B` unless batch-flattened across sequences (`(total_active)` rather than `B × k_max`).
3. **Recommended Next Step (Ready on `stage3-r4-on-r4`):**
   - **Test `S3B-Chunk8` vs `F8` / `F12` on `recall-interleaved-16-512` (10–15 min on `wick`)** to measure whether the `8×` longer Upper-R4 horizon directly boosts `L=512` recall; OR
   - **Promote `S3B-Chunk8` (`(4,4,4)`, `S=8`)** by adding `UORL v11` header serialization (`Stage 3B` layout + `w_up_inj_q10`) and matching browser/WASM inference support so Stage 3 models export directly to WebStudio (`WO-04`).
