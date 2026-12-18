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

---

## 5. Stage 3B End-to-End Promotion (`UORL v10`, Streaming `O(1)` CPU, CUDA Export/Resume, WASM SIMD128)

Committed on `stage3-r4-on-r4` (`a84d355`, `47a3d3b`, `51c2d5b`, `4f88c14`):

- **Container Format (`V10_FLAG_STAGE3B = 1 << 6 = 0x40`):** Appends a `16 + 2 * d_model`-byte Stage 3B trailer at the end of the `UORL v10` body (`u32le n_low, n_up, n_post, stride` + `[i16le; d_model] w_up_inj_q10`) while preserving `V11-B`/`V11-C` `gate_bytes` dispatch via pre-stripped `core_body_end` parsing across Rust (`uor-r4-core`), CUDA export/resume (`uor-r4-cuda-train`), TypeScript scalar BigInt (`src/engine/uorLutLoader.ts`), and WebStudio WASM SIMD128 (`src/engine/uorlWasmSimd128Full.ts`).
- **Streaming `O(1)` Inference:** Both Rust (`UorlV2Model::forward_backbone_with`) and WASM SIMD128 (`FN_RUN_BLOCK_RANGE` + `FN_FORWARD_STEP`) execute the causal `c - 1` chunk-rate Upper R4 schedule in `O(1)` per-token memory (`s3b_tok_pos`, `s3b_chunk_accum`, `s3b_prev_up`, `s3b_scratch`), bit-exact against the batched CUDA forward pass.

### Verification Gates (Step 4 Lean R&D Gate + Full Merge Gate)

| Gate / Check | Result | Exact Evidence | Raw Log |
|---|---|---|---|
| Pure-Rust Core Unit & Causality Tests | **PASS (`90/90`)** | `cargo test -p uor-r4-core` on `wick` (`0` failed, `0` ignored) | — |
| WebStudio TS + WASM SIMD128 Engine Tests | **PASS (`23/23`)** | `node --test src/engine/uorlV10E8.test.ts src/engine/uorLutLoader.test.ts` (`0` fail, `0` skipped, includes Stage 3B roundtrip + 20-tok WASM==scalar parity) | — |
| Flags-OFF `0`-step V11-F Resume (`e-f10k`) | **PASS (Bit-Exact)** | `parity=0xbee16f5a6dd04a4d`, `VAL=2.3175`, `weights-equal=yes` | [`step4-gate.log`](logs-stage3b/step4-gate.log) |
| Flags-OFF Step-1 `--grad-compare` (`clean_direct`) | **PASS (`0` exact mismatches)** | `132` B3 lines (`1,512,377,856` exact vals, `0` exact mismatches, worst atomic `rel_l2 1.078e-07`, `cos 1.000000000`, `0` malformed) + `243/243` B2 exact | [`step4-gate.log`](logs-stage3b/step4-gate.log) |
| Stage 3B 40-Step Smoke + `0`-Step Resume (`(4,4,4)@8`) | **PASS (Bit-Exact)** | `parity=0xbf32c5a35f1e94b7`, `val=8.0065`, `WO-04=13/13` (`0` fail, `0` skipped), `2/2` planted defects caught (`parity byte 48`, `greedy id +1`), `recallprobe` self-check `= 0` | [`step4-gate.log`](logs-stage3b/step4-gate.log) |
| Full Milestone Merge Gate (`g_legacy_smokes`) | **PASS (`13/13`)** | All 13 legacy smokes (`plain..v11f`) match `g0ref` bit-exact / within G0 tolerance (`v11d` 1-byte `-1` at offset `8225756`); `ALL 13 LEGACY SMOKES PASSED` | [`legacy-smokes.log`](logs-stage3b/legacy-smokes.log) |

---

## 6. Stage 3B Recall & `PL2` Validation (Partial — `PL2-S3B8` Stopped Early Per User Request)

Runner: [`run_stage3b_recall.sh`](run_stage3b_recall.sh) (`2,000` steps, `6 × 2048`, canonical `VBASE` flags, commit `4f88c14`). Arm 5 (`PL2-S3B8`) was terminated early on user request before completing.

| Arm | Dataset | Active Blocks/Tok | Val2000 NLL | `Serve_Top1` | Train tok/s | Wall s | `GPU==CPU` Parity | `WO-04` | `dhmem` / `d_qk` | `recallprobe` `M` hit% (`L=16/64/128/256/512`) | Self-check |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|
| **`R-F9`** (`9` flat) | `recall-interleaved-16-512` | 9.00 | **5.5675** | 23.92% | 69,932 | 351.4 | `0x155c18bb6a9c10d8` | `13/13` | `0 / 0` | `59.4 / 42.2 / 24.2 / 13.3 / 2.3` | `0` |
| **`R-S3B8`** (`(4,4,4)@8`) | `recall-interleaved-16-512` | 8.50 | **5.6371** | 23.31% | 65,261 | 376.6 | `0xbfde1597836ec6b6` | `13/13` + `2/2` planted | `0 / 0` | `57.0 / 46.1 / 16.4 / 11.7 / 0.8` | `0` |
| **`R-F12`** (`12` flat) | `recall-interleaved-16-512` | 12.00 | **5.2229** | 29.10% | 49,210 | 499.4 | `0x66e56aaa3730498e` | `13/13` | `0 / 0` | `68.8 / 57.8 / 41.4 / 16.4 / 1.6` | `0` |
| **`PL2-F9`** (`9` flat) | `mixcur-phaselock-v2-106k` | 9.00 | **3.8297** | 31.64% | 68,194 | 360.4 | `0x0bb10b432cffdf6b` | `13/13` | `0 / 4` | `34.4 / 10.9 / 7.0 / 3.1 / 0.0` | `0` |
| **`PL2-S3B8`** (`(4,4,4)@8`) | `mixcur-phaselock-v2-106k` | 8.50 | — | — | — | — | — | — | — | **STOPPED EARLY** per user request | — |

- **Bar Grading:**
  - **`Bar 3B-I` (Integrity & Contract):** **PASS.** Zero NaNs, `dhmem = 0` across all completed runs, `WO-04 13/13` on all 4 exported checkpoints, `2/2` planted defects caught on `R-S3B8`, and `recallprobe` self-check `= 0` across all 4 arms.
  - **`Bar 3B-R1` (Pure-Recall `L=512` vs `R-F9` at 2k steps):** **FAIL.** `R-S3B8` trailed `R-F9` at `L=512` (`0.8%` vs `2.3%`, median rank `266` vs `199`) and `L=128` (`16.4%` vs `24.2%`) while ahead at `L=64` (`46.1%` vs `42.2%`), consistent with 8-token mean-pooling smearing sharp single-token `[k, v]` pairs in Upper R4.
  - **`PL2` Joint Bar (`PL2-S3B8` vs `PL2-F9`):** **UNGRADED (STOPPED EARLY)** on user instruction prior to merge.
- **Anti-Proxy / No-Silent-Kill Compliance:** This partial validation evaluates **only** 2,000-step mean-pooled `(4,4,4)@8` on synthetic single-token `[k, v]` recall. It retires nothing architectural and does **not** falsify Pillar 4 (`R4-on-R4`) or any North Star pillar. Raw logs archived in [`logs-stage3b/`](logs-stage3b/recall.log).
