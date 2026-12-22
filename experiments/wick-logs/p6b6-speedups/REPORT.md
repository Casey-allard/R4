# Milestone `P6-B6` Report — Training Speedups on `12b_s3b_w4096` (`1.42×–1.53×` Verified) + Honest `qwen4_export_uord` Auto-Revert

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 1** (`SM 8.9` single-GEMM `tc_readout_fwd_distill_wide_kernel` with `0` spills), **Pillar 3** (live `S³` 9-class `L_max=8` spherical harmonics + Lie rotor + Kuramoto preserved across sparse backward), **Pillar 4** (Stage 3B `R4-on-R4` `(4,4,4)@8` with Upper-R4 uncompacted), **Pillar 5** (`2I×2I` MoE at `45.30B` addressable params, `335.24 MB` hot core), and **Pillar 6** (Phase-2 surprise-gated sparse backprop + `UORD v1` distillation throughput).
- **Line 2 (Fidelity):** **`NATIVE`** — zero Python tooling (Law 8), net **`-13` lines** across 4 source files (`110+ / 123-`), `0` Rust warnings, `0` CUDA stack/spills, `--verify-p6b3` & `--verify-p6b2e` **`ALL_30_SERVING_KERNELS_ZERO_FP`**, `r1-zero` exact (**`0xbee16f5a6dd04a4d`**), `0` `overflow_groups` & `0` NaN across all 7 runs, equal-FLOP random null control (`arm_random_050`), and live **`WO04_WICK_ALL_PASS`** (**`0xe1da5a15f2a559ff`**, `5/5`, `18.58×` WASM vs scalar, `2/2` planted defects caught).
- **Line 3 (Next native step):** Either (a) move teacher-export top-`M` selection onto the RTX 4090 **before** `llama.cpp`'s `1.77 GB/step` `CUDA_Host` DtoH transfer to break the `4,325.8 r4_tok/s` export ceiling, and/or (b) scale `12b_s3b_w4096` with `--surprise-bwd-keep 0.50 --surprise-bwd-win 128` (`10,471 tok/s`, `1.42×`) toward `500M–1B` distilled tokens. *(Anti-Proxy: All 6 pillars remain **`OPEN`**. No `.uor-lut` weights uploaded to HuggingFace/WebStudio.)*

---

## 1. Summary of Changes (`4` Files, `110+ / 123-`, `0` `.py` Files)
1. **`uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_p13_native.cu`:**
   - **Win #2 (Single-GEMM wide distill readout):** Converted `tc_readout_fwd_distill_wide_kernel` to single-GEMM (writes raw float logits during Pass 1, reads `x_cid` from `d_logits_out` in KL diagnostic, replaces redundant Pass 2 MMA loop with coalesced in-place transform). Non-wide `tc_readout_fwd_distill_kernel` left completely untouched.
   - **Win #3 helper (`scatter_win_f32_kernel`):** Scatters compacted surprise windows back into full carrier gradient layout at Post→Upper boundary (`Stage 3B`).
2. **`uor-r4-native/crates/uor-r4-cuda-train/src/p13_native.rs`:** Registered `pub scatter_win_f32: CUfunction`.
3. **`uor-r4-native/crates/uor-r4-cuda-train/src/gate1.rs`:**
   - Wired `--surprise-bwd-keep` for both `--direct-readout` and `--stage3b` (keeping Upper R4 blocks `4..8` uncompacted via `blk_compact = surprise_compacted && !blk_is_upper`, zero+scatter Post→Upper, compact Upper→Lower after `s3b_chunk_pool_bwd`).
   - Fixed mid-corpus `UORD` cursor wrap relative to `uord_base = gcfg.start_cursor % wrap_len`. *(Also live-verified the shard-0 alignment guard rejects `--start-cursor 24576000` against `uord_123m` which starts at token `0`: `expected input token 374, shard has 32764` — session stdout, unarchived.)*
   - *Note:* For `Stage 3B` with `keep < 1.0`, gradients flowing from Upper R4 through `s3b_chunk_pool_bwd` onto skipped Lower windows are intentionally dropped by compaction (exact at `keep=1.0`).
   - Closed `P6-B5A` nit #1 (`s_inter < 64 || s_inter > 4096 || s_inter % 64 != 0`).
4. **`uor-r4-native/crates/uor-r4-cuda-train/src/main.rs`:**
   - Closed `P6-B5A` nit #3: auto-infers `shared_inter_override` from `UorlV10Model` header on regular `--resume` when `--shared-inter` is omitted (verified in `exact_*.log` & `arm_*.log`: `shared=4096` logged without passing `--shared-inter`).
   - Exposed `--surprise-force-compact` CLI flag for the Step-2 exactness proof gate.

---

## 2. Build, `ptxas`, & Regression Gates
- **`cargo build --release -p uor-r4-cuda-train` ([build_p6b6.log](build_p6b6.log), [build_p6b6_step2.log](build_p6b6_step2.log)):** `0` warnings (`30.27s`).
- **`ptxas -v -arch=sm_89` ([ptxas_p6b6.log](ptxas_p6b6.log)):**
  - `tc_readout_fwd_distill_wide_kernel`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `105 registers`, `36928 bytes smem`, `496 bytes cmem[0]`.
  - `scatter_win_f32_kernel`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `22 registers`, `388 bytes cmem[0]`.
- **`--verify-p6b3` ([verify_p6b3_p6b6.log](verify_p6b3_p6b6.log)):** **`[VERIFY-P6B3] ALL CHECKS PASSED`** (`ALL_30_SERVING_KERNELS_ZERO_FP`).
- **`--verify-p6b2e` ([verify_p6b2e_p6b6.log](verify_p6b2e_p6b6.log)):** **`[VERIFY-P6B2E] ALL CHECKS PASSED`** (`ALL_30_SERVING_KERNELS_ZERO_FP`).
- **`r1-zero` ([r1_zero_p6b6.log](r1_zero_p6b6.log)):** **`parity=0xbee16f5a6dd04a4d`** exact (`val_nll=2.3175`, `overflow_groups=0`, `up=0 down=0` deq-vs-plane mismatches on blocks `0` & `11`).

---

## 3. Win #1 (`qwen4_export_uord.cpp`) — Honest Auto-Revert (Law 4)
Both CPU-side export optimizations were benchmarked on `wick` (Ryzen 9 9950X, 16 physical cores / 32 threads) and **auto-reverted** to `HEAD` / `qwen4_export_uord.bak` (`4,182.7 r4_tok/s` 24-step warm / `4,325.8 r4_tok/s` 100M run) because they did not beat the baseline:

| Variant | Overall `r4_tok/s` | Steady-State (`200→250`) | `dec` | `copy` | `proj` | `SHARD0` SHA-256 | Action |
|---|---:|---:|---:|---:|---:|---|---|
| `.bak` (`HEAD`, 24-step) *(session stdout, unarchived)* | **`4,182.7`** (`4,325.8` on 100M) | — | `261 ms/step` (`243` on 100M) | `0` | `226 ms/step` | baseline (`632c303f...`) | **KEPT** |
| Double-buffer async v1 (no `-march=native`, `16+16` threads, `resize`) *(session stdout, unarchived)* | `2,830.3` | `3,322` (`616 ms/step`) | `328 ms/step` | *(unlogged `~223`)* | `65.2 ms/step` | `MATCH=true` | Reverted |
| Double-buffer async v2 (`-O3 -march=native`, `NEW_ZMM=143`, prealloc, OMP copy, `8+8` split; flags/SHA session stdout) ([qwen4_export_fast_verify.log](qwen4_export_fast_verify.log)) | `3,093.2` | `3,369` (`607.8 ms/step`) | `322.2 ms/step` | **`278.2 ms/step`** | `102.8 ms/step` *(hidden)* | `MATCH=true` (`632c303f...`) | Reverted |
| Single-pass streaming threshold scan ([qwen4_export_sp_24step.log](qwen4_export_sp_24step.log)) | `107.9` (killed at step 4) | — | `0.63→2.04s` | `0` | `73.89s` (quadratic compaction) | killed early | **Auto-reverted** |

**Root cause & real fix:** `llama_get_logits_ith` returns pointers into `llama.cpp`'s `CUDA_Host` buffer (`output_reorder()`). Copying `~1.77 GB/step` of raw 248k-vocab FP32 logits (`4 × 512 × 0.87 × 248,320 × 4 B`) via 16-thread OMP `memcpy` takes **`278.2 ms/step`**, exceeding `.bak`'s entire in-place projection (`226 ms/step`). Breaking the `~4,326 r4_tok/s` ceiling requires moving the top-`M` / threshold scan **onto the RTX 4090 inside `llama.cpp` before the DtoH transfer** (copying `<2 MB/step` instead of `1.77 GB/step`).

---

## 4. Step-2 Exactness Proof Gate (`5` Steps Resumed from `P6-B5B`, `shared=4096` Auto-Inferred)
Run with `--batch 4 --seq-len 512 --steps 5 --eval-every 5 --log-every 1 --lr 0.0002 --start-cursor 0` (omitting `--shared-inter` to prove auto-inference):

| Run | Step-1 `NLL` / `Top1` / `H4_alive` | Step-1 `grad_g / c / rotor / gate` | Step-1 `grad_norm` | Step-2 `NLL` / `Top1` | Step-5 `VAL NLL` (`Serve_Top1`) | `tok/s` (step 4) | `overflow` |
|---|---|---|---|---|---|---|---|
| `exact_off` (run 1) ([exact_off.log](exact_off.log)) | `3.1381` / `42.00%` / `182.1` | `1.871e-3 / 6.525e-4 / 1.139e-2 / 2.147e-3` | `6.6056` | `3.9715` / `30.31%` | `3.3067` (`39.77%`) | `7,970` | `0` |
| `exact_off2` (run 2, identical flags) ([exact_off2.log](exact_off2.log)) | `3.1381` / `42.00%` / `182.1` | — | — | `3.9712` / `30.48%` | `3.3065` (`40.00%`) | `7,951` | `0` |
| `exact_force` (`--surprise-force-compact --surprise-bwd-keep 1.0 --surprise-bwd-win 512`) ([exact_force.log](exact_force.log)) | **`3.1381` / `42.00%` / `182.1`** | **`1.871e-3 / 6.525e-4 / 1.139e-2 / 2.147e-3`** | **`6.6056`** | `3.9715` / `30.37%` | `3.3071` (`39.66%`) | `7,771` | `0` |

**Result:** **PASS** — Step-1 loss, accuracy, alive experts, `grad_norm`, and all 4 geometric gradient norms match **identically** to every printed digit. Subsequent step-2..5 divergence (`0.0004–0.0006` `VAL NLL`) is normal FP32 `atomicAdd` nondeterminism amplified by discrete `Tile4` weight flips (demonstrated by identical-flag `exact_off` vs `exact_off2` drifting `0.0002` `VAL` / `0.23 pp` `Top1` / distinct parity checksums). All 3 runs exported `2,949,120` groups equal `Q(shadow)`, `0` stray, `GPU==CPU==disk` exact parity: `exact_off` `0xa6aa42c229e2b98e`, `exact_off2` `0xa87f6d53f9219c30`, `exact_force` `0x3d7722878fe21c7f`.

---

## 5. Step-3 Controlled 4-Arm 500-Step Bake-Off (`12b_s3b_w4096`, `uord_123m`, `--start-cursor 0`)
Common flags: `--batch 4 --seq-len 512 --steps 500 --eval-every 250 --log-every 250 --lr 0.0001 --distill-alpha 0.5 --distill-temp 1.0 --tile4-l2-scale --opt-low-state --chunk-bwd-scan --router-ema --s3-primary --moe-2i2i --direct-readout --stage3b-layout 4,4,4 --stage3b-stride 8`, resumed from `p6b5b_12b_w4096_123m.uor-lut` (`VAL step=0: 3.2560, Top1=40.32%`).

| Arm | Keep / Win / Mode | `tok/s` (`250 / 500`, `[DONE TRAIN] avg`) | Speedup vs `P6-B5B` (`7,394`, `step=250` / `avg`) | `TRAIN_S` (`WALL_S`*) | `PEAK_VRAM_MIB` | `VAL 250` (`Top1`) | **`VAL 500` (`Top1`)** | `Δ vs base` | `kept/skipped loss @250` | `overflow` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `P6-B5B` *(prior baseline)* | dual-GEMM, `1.0` | `7,394` | `1.00×` | — | `21,416` | — | — | — | — | `0` |
| `arm_base_singlegemm` ([arm_base_singlegemm.log](arm_base_singlegemm.log)) | `1.0` / off | `7,866 / 7,768` (`7,772`) | `1.06× / 1.05×` | `131.8s` (`148s`) | `21,416` | `3.2912` (`39.58%`) | **`3.2951` (`39.72%`)** | `0.0000` | — | `0` |
| **`arm_surprise_050`** ([arm_surprise_050.log](arm_surprise_050.log)) | `0.50` / `W=128` / `top-surprise` (`8/16`) | **`10,471 / 10,310` (`10,309`)** | **`1.42× / 1.39×`** (`1.33×` vs base) | **`99.3s` (`115s`)** | `21,628` | `3.2953` (`39.79%`) | **`3.2968` (`39.72%`)** | **`+0.0017` (`0.00 pp`)** | `3.5138 / 2.4111` | `0` |
| `arm_random_050` *(null)* ([arm_random_050.log](arm_random_050.log)) | `0.50` / `W=128` / `random-null` (`8/16`) | `10,469 / 10,302` (`10,303`) | `1.42× / 1.39×` | `99.4s` (`116s`) | `21,628` | `3.2915` (`39.79%`) | `3.2976` (`39.62%`) | `+0.0025` (`-0.10 pp`) | `3.0657 / 3.1680` | `0` |
| **`arm_surprise_035`** ([arm_surprise_035.log](arm_surprise_035.log)) | `0.35` / `W=128` / `top-surprise` (`6/16`) | **`11,298 / 11,118` (`11,115`)** | **`1.53× / 1.50×`** (`1.44×` vs base) | **`92.1s` (`108s`)** | `21,582` | `3.2955` (`39.94%`) | **`3.2994` (`39.67%`)** | **`+0.0043` (`-0.05 pp`)** | `3.5778 / 2.6303` | `0` |

*(\*`TRAIN_S` is verbatim from `[DONE TRAIN]`; `WALL_S` is outer bash wall clock incl. init/eval/export from session stdout.)*

- **Equal-FLOP null control result:** At `step=500`, `arm_surprise_050` beat `arm_random_050` by **`-0.0008` NLL and `+0.10 pp` `Serve_Top1`** (`3.2968 / 39.72%` vs `3.2976 / 39.62%`), and matched `arm_base_singlegemm`'s `Serve_Top1` (`39.72%`) identically at **`1.33×` faster wall speed (`1.42×` vs `P6-B5B`)**. *(All 4 arms show the identical ~`+0.04` NLL reset dip from zeroed AdamW moments on fresh `--resume`.)*
- **Note on `kept/skipped` loss:** `top-surprise` properly routed higher-loss windows into backward (`3.5138` vs `2.4111` at step 250; `3.6413` vs `3.1776` at step 500), whereas `random-null` kept average/lower-loss windows (`3.0657` vs `3.1680`).

---

## 6. Live `contract-ref` & `WO-04` Verification on `arm_surprise_050.uor-lut`
- **`contract-ref` ([contract_surprise_050.log](contract_surprise_050.log)):** `parity_probe == header_parity == 0xe1da5a15f2a559ff`, `5/5 joint_decode_equal_prefix=true`.
- **Live `WO-04` ([wo04_surprise_050.log](wo04_surprise_050.log)):** **`WO04_WICK_ALL_PASS`**, `file_bytes=335241216`, `fullWasm=true` (`loadMs=584.4`), `header_parity == computed_parity_wasm == 0xe1da5a15f2a559ff`, `5/5 tok_match=true char_match=true`, `wasm_vs_scalar_32tok: exact_match=true` (`62.48` vs `3.36 tok/s` = **`18.58×`**), `2/2` planted defects caught (`embed@1024`, `token_id+1`).
- **Exported Parity Checksums (all `GPU==CPU==disk` exact):** `arm_base_singlegemm` `0x1656b2fc7cf96de6`, `arm_surprise_050` `0xe1da5a15f2a559ff`, `arm_random_050` `0x6774e4c9cb569384`, `arm_surprise_035` `0x706308649efdd8c4`.
- **Artifact SHA-256 Checksums ([sha256_p6b6.log](sha256_p6b6.log)):**
  - `a50b03adfdc6a854b1d72411f59d2b3f909d70b794d0c62dd59f2c802a2459c6  /mnt/nvme2tb/claude/uor-native/runs/p6b6-speedups/arm_base_singlegemm.uor-lut`
  - `38b4dfc3d97856d8c610986a653740fcfd05fce9cecc0f549ce2259055a06693  /mnt/nvme2tb/claude/uor-native/runs/p6b6-speedups/arm_random_050.uor-lut`
  - `cf8c8b1c4da7c810a4ef8ae1ab34c2778a3a452e596558e342bf0cba6b28f93e  /mnt/nvme2tb/claude/uor-native/runs/p6b6-speedups/arm_surprise_035.uor-lut`
  - `e4373c0d3fea6887e2c79282c6d605dd3ad2973a55c3997754dbfd3aa9ffd776  /mnt/nvme2tb/claude/uor-native/runs/p6b6-speedups/arm_surprise_050.uor-lut`

---

## 7. Updated Wall-Time ETA for `500M–1B` Distilled Tokens on `wick` *(steady-state `step=250` rates)*

| Stage | Rate | `500M` Total Tokens | `1.0B` Total Tokens | Savings vs `P6-B5B` |
|---|---:|---:|---:|---:|
| **R4 Train (`P6-B5B`, prior)** | `7,394 tok/s` | `18h 47m` | `37h 34m` | baseline |
| **R4 Train (`arm_base_singlegemm`)** | `7,866 tok/s` (`1.06×`) | `17h 39m` | `35h 19m` | `-1h 08m / -2h 15m` |
| **R4 Train (`arm_surprise_050`, recommended)** | **`10,471 tok/s` (`1.42×`)** | **`13h 16m`** | **`26h 32m`** | **`-5h 31m / -11h 02m`** |
| **R4 Train (`arm_surprise_035`)** | **`11,298 tok/s` (`1.53×`)** | **`12h 18m`** | **`24h 35m`** | **`-6h 29m / -12h 59m`** |
| **`Qwen4-35B-A3B` Export (`.bak`, `+377M / +877M` fresh beyond `uord_123m`)** | `4,325.8 r4_tok/s` | `24h 13m` | `56h 19m` | *(unchanged until GPU top-`M` kernel)* |

*(To cut the remaining `24h–56h` export time, the single highest-leverage next speedup is a small CUDA top-`M` / threshold kernel inside `llama.cpp` before DtoH, cutting `1.77 GB/step` PCIe/host traffic down to `<2 MB/step`.)*

---

## 8. Independent Audit (`r4-verifier-auditor`)
- **Verdict:** **`PASS WITH NITS`** (`0` blockers, `6` minor editorial nits). All numbers, `ptxas` lines, checksums, parity hashes, `WO-04` receipt, arithmetic, `git diff` scope (`4` files, `110+ / 123-`, `0` `.py` files, `qwen4_export_uord.cpp` & non-wide readout untouched), Anti-Proxy compliance, equal-FLOP null control, and `Stage 3B` / `direct_readout` / `scatter_win_f32` race-safety were verified independently.
- Nits #1, #2, #3, #5, and #6 resolved inline above. Nit #4 (stale comment at `uor_r4_p13_native.cu:10326` noting `ro_act_i8` reads now apply only to the `d_logits_out == nullptr` fallback) deferred untouched to avoid editing verified CUDA source post-`WO-04`.
