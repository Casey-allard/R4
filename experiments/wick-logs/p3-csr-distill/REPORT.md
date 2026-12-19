# Phase 3 / P3-A + P3-B Report — WASM SIMD128 `8.35×` `Tile4+MoE` Speedup, `32,768`-Vocab `256`-Cell CSR Readout, & `UORD v1` Teacher Distillation

**Status:** **`VERIFIED & PASSED`** (Independently audited by `r4-verifier-auditor`: **`VERDICT: PASS`**)
**Branch / Base Commit:** `main` (base `66a6f2cc8`)
**Execution Host:** `wick` (`RTX 4090`, `24,564 MiB` VRAM, `Node v22.23.4`) — GPU left idle (`0%`, `4 MiB / 24,564 MiB`).

## 3-Line North-Star Alignment Check
- **Pillars advanced:** **Pillars 1, 5, and 6** — `8.35×` WASM SIMD128 `Tile4 + MoE 2I×2I` speedup, `32,768`-vocab two-stage `256`-cell `E8/2I` CSR readout (`39.38×` GPU readout speedup), and cross-language `UORD v1` sparse top-`K` teacher logit distillation (`-0.0957` NLL at matched 1k steps).
- **Mode:** **`NATIVE`** — zero floating-point ops in serving (**`ALL_23_SERVING_KERNELS_ZERO_FP`**), zero softmax at serving, `0` `ptxas` spills, pure integer `GPU == CPU == Disk == Browser WASM SIMD128 == Scalar BigInt`.
- **Next native step:** **P3-C / P3-D** — compiler-verified RLVR coding loop on `wick`, learned CSR centroid fine-tuning / `top_k=8..16` for near-lossless `97%+` recall, Multi-Token Prediction (`γ=4`) integer drafter-verifier, and multi-thread `COOP/COEP` browser serving.

---

## 1. Key Deliverables Verified

1. **P3-A — WASM SIMD128 `Tile4 + MoE 2I×2I` Acceleration ([uorlWasmSimd128Full.ts](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/src/engine/uorlWasmSimd128Full.ts)):**
   - Precomputed load-time `cbScaled` (`8 × kTiles × 16` `i8` bytes per `up`/`down` per block, clamping `cb` to `[-127, 127]` so `trunc(q * s * cb / 8) === s * trunc(q * cb / 8)` unconditionally; `|cbScaled| <= 111`) + `B4_SIMD_LUT` (`736 B`).
   - New hand-assembled pure-integer SIMD128 `FN_TILE4_MATVEC_SIMD` (`v128.load` + `i8x16.swizzle` + `i16x8.extend_*` + `v128.load64_splat` + `i16x8.mul` + `i32x4.dot_i16x8_s`, zero `i32` overflow, zero floats) + vectorized `wR1`/`wR2` router dot directly on `actI16`.
   - **`P2D-S3C-Full-P2ABC.uor-lut` (`35.6 MB`, ALL 5 Pillars, `11.32B` addr):** **`53.93 → 450.37 tok/s` (`8.35×` speedup)**, **`48.88×`** vs scalar `BigInt` (`9.21 tok/s`), **`453.85 tok/s`** warm — now **faster than `Ham2`** (`80.4 MB`, `429.94 tok/s`)!
2. **P3-B — Two-Stage `256`-Cell `E8/2I` CSR Readout (`V10_FLAG_CSR_READOUT = 1 << 3`):**
   - Byte-exact trailer `[stage3b?][s3_primary?][tile4_codebooks?][moe_2i2i?][csr_readout?]` (`2068 + 64 * ro_dim + 4 * vocab_size` bytes: `34,836 B` at `V=4096, ro_dim=256`; `149,524 B` at `V=32768, ro_dim=256`).
   - Pure-integer zero-FP implementation across Rust ([p3_csr_distill.rs](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/uor-r4-native/crates/uor-r4-core/src/p3_csr_distill.rs)), CUDA (`csr_readout_fwd_kernel`, `ALL_23_SERVING_KERNELS_ZERO_FP`), TypeScript (`csrArgmaxVocabRowsInt4Ref`), and WASM SIMD128 (`FN_CSR_ARGMAX_VOCAB` reusing `i8x16.popcnt`).
3. **P3-B — Cross-Language `UORD v1` Teacher Distillation Pipeline:**
   - Byte-exact `UORD v1` (`UORD_MAGIC=0x554F5244`, `version=1`, `<6I` header, canonical `manifestSha256`) across Rust (`p3_csr_distill.rs`), CUDA (`--export-uord` & `readout_fwd_distill_kernel`, arbitrary `V <= 65536`), and Python ([distill_and_rlvr.py](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/distill_and_rlvr.py)).

---

## 2. Build, PTX Zero-FP, & Verification Gates (`wick`)

- `nvcc -cubin -O3 --use_fast_math --ptxas-options=-v -arch=sm_89`: **`0` warnings, `0` bytes stack frame, `0` spills** across all kernels.
- `cargo build --release -p uor-r4-cuda-train` & `contract-ref`: **`0` warnings**.
- `cargo test -p uor-r4-core`: **`131 passed; 0 failed; 0 ignored`** (`0` warnings).
- `tsc --noEmit`: **`0` errors**; `vite build`: **`PASS` (`733ms`)**.
- `node --experimental-strip-types --test` on the 5 core/contract suites (`uorlV10E8`, `uorlContract`, `uorAddrCodebook`, `uorLutLoader`, `uorDistillSchema`) on `wick`: **`42 pass, 0 fail, 1 skipped`** (optional live env-gated hook). *(Note: unrelated browser/Vite UI tests require the Vitest/DOM harness rather than bare `node --test`.)*
- `--verify-p3b` ([verify_p3b.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/verify_p3b.log)): **`ALL CHECKS PASSED`** (`G-P3B-CSR-EXACT` `0` mismatches at `V=4096` & `V=32768`, **`ALL_23_SERVING_KERNELS_ZERO_FP`**, `G-P3B-DISTILL-FD` `d_logits rel_l2 ≤ 4.0e-8` / `FD rel_l2 ≤ 2.9e-8` / planted defect `4.0e-1`, `G-P3B-UORD-CROSS-LANG` OK + tamper rejected, `G-P3B-32K-SMOKE` OK).
- `--verify-p2d` ([verify_p2d.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/verify_p2d.log)): **`ALL CHECKS PASSED`**.
- `r1-zero` ([r1_zero.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/r1_zero.log)): **`PASS`** (`parity=0xbee16f5a6dd04a4d`, `val_nll=2.3175`, `overflow_groups=0`).

---

## 3. Clean Unloaded P3-A WASM SIMD128 Benchmark ([p3a-wasm-bench.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/p3a-wasm-bench.log))

`p3a-wasm-bench.log` SHA-256: `787560353f13dce86f6461b7fef4c81a36489724f3941a7b114da7b31b480c60`

| Model | Size | Parity | `WO-04` | Baseline | **New SIMD128** | Warm 32-tok | vs Baseline | vs Scalar `BigInt` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`P2D-S3C-Full-P2ABC.uor-lut`** (ALL 5 Pillars) | `35.61 MB` | `0x64f407199d1e7482` | `5/5` (`1.22s`) | `53.93 tok/s` | **`450.37 tok/s`** | **`453.85 tok/s`** | **`8.35×`** | **`48.88×`** (`9.21 tok/s`) |
| **`P2C-H2-Chunk-LowOpt.uor-lut`** (`Ham2`) | `80.37 MB` | `0x24442ac4e482d409` | `5/5` (`1.95s`) | `438.05 tok/s` | `429.94 tok/s` | `431.37 tok/s` | `0.98×` (jitter) | **`9.60×`** (`44.78 tok/s`) |

---

## 4. Proof 1 — `32,768`-Vocab All-5-Pillars + `256`-Cell CSR Readout ([p3b_32k_csr.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/p3b_32k_csr.log), [csr_recall_32k.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/csr_recall_32k.log), [csr_recall_4k.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/csr_recall_4k.log))

- **`P3B-32K-CSR.uor-lut`** (`V=32,768`, `batch=6 × seq=2048`, `100` steps on synthetic induction stream, All-5-Pillars + `--build-csr-topk 4`):
  - **File size:** **`67,067,904 B` (`63.96 MiB`)** (including `149,524 B` CSR trailer).
  - **Peak VRAM:** **`12,990 MiB` (`12.69 GiB / 24.0 GiB`)** ([p3b_32k_vram.txt](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/p3b_32k_vram.txt)).
  - **Speed & Stability:** `36,792 train tok/s` (`333.99 ms/step`), `0` NaN, `val NLL 10.5796 → 4.1040` (`Serve_Top1=93.11%`).
  - **Parity:** `GPU == CPU == Disk == WASM SIMD128 == Scalar BigInt` = **`0xfee7940f8a0bd825`**.
- **GPU CSR Readout Speedup & Recall *(honest caveat: 4-pass integer clustering trades recall for speed; learned centroids / `topk=8..16` targeted in P3-C)*:**
  - `V=32,768` (`P3B-32K-CSR`, `39,936` active): full `55.03 ms` (`0.89M tok/s`) vs `topk=4` **`1.40 ms` (`35.17M tok/s`, `39.38×`)**, `73.22%` agree (`68.83%` vs `93.10%` Top1) | `topk=8` **`2.44 ms` (`20.17M tok/s`, `22.58×`)**, `84.67%` agree (`79.57%` Top1).
  - `V=4,096` (`P2D-S3C-Full-P2ABC` held-out `clean_direct`, `64,926` active): full `7.87 ms` vs `topk=4` **`2.52 ms` (`3.13×`)**, `76.37%` agree (`30.40%` vs `34.08%` Top1) | `topk=8` **`4.15 ms` (`1.89×`)**, `87.11%` agree (`32.65%` Top1).

---

## 5. Proof 2 — Strong-to-Weak `UORD v1` Distillation Bake-Off (`1,000` Steps, `clean_direct`)

- **Teacher Export (`--export-uord` from `P2C-H2-Chunk-LowOpt.uor-lut`, [export_uord.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/export_uord.log), [verify_uord_manifest.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/verify_uord_manifest.log)):**
  - `12,288,000` tokens (`top_k=16`, `10` shards, `1,228,800,560 B`) exported in **`92.4s` (`133,029 tok/s`)**.
  - Python `scripts/lane2/distill_and_rlvr.py --verify-manifest`: **`{"valid": true, "shardCount": 10, "totalTokens": 12288000}`** (`manifestSha256=1b228c176940cc9a051867f96ec7c18e90ef588dd13cacdbf4f4529944fc1fdd`).
- **Matched `1,000`-Step All-5-Pillars Bake-Off *(honest caveat: early 1k-step horizon vs 20k convergence)*:**

| Arm | `Val1000` | `est_BPB` | `Serve_Top1` | `Train1000` | Speed | Parity |
|---|---:|---:|---:|---:|---:|---|
| **`P3B-NoDistill-1k`** (`alpha=0.0`) | `4.1265` | `3.206` | `27.18%` | `3.9991` | `42,951 tok/s` | `0x2ff2e1d01d6c8808` |
| **`P3B-UordDistill-1k`** (`alpha=0.5, T=1.0`) | **`4.0308` (`-0.0957`)** | **`3.131` (`-0.075`)** | **`28.65%` (`+1.47 pp`)** | **`3.8995`** | `41,554 tok/s` | **`0x1502acc546b521a1`** |

  Beat the CE baseline at every eval (`250`: `4.8105` vs `4.9464`; `500`: `4.2346` vs `4.3495`; `750`: `4.0607` vs `4.1651`; `1000`: `4.0308` vs `4.1265`).

---

## 6. Live `wick` `WO-04` Across All 4/4 Real Checkpoints ([wo04-p3-wick.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3-csr-distill/wo04-p3-wick.log))

`wo04-p3-wick.log` SHA-256: `fc359fb370d1843e8bb222755a81e35a71cdf5aaae367268ba786ea99bc56e27`

| Checkpoint | Size | Parity (`GPU==CPU==Disk==WASM==BigInt`) | `WO-04` Prompts | WASM Decode* | vs Scalar | Planted Defects |
|---|---:|---|---:|---:|---:|---:|
| **`P2D-S3C-Full-P2ABC`** (non-CSR) | `35.61 MB` | `0x64f407199d1e7482` exact | **`5/5`** | `285.64 tok/s`* | **`41.01×`** | **`2/2`** (`@7565144`, `tok+1`) |
| **`P2C-H2-Chunk-LowOpt`** (`Ham2`) | `80.37 MB` | `0x24442ac4e482d409` exact | **`5/5`** | `264.80 tok/s`* | **`9.34×`** | **`2/2`** (`@33793`, `tok+1`) |
| **`P3B-32K-CSR`** (`V=32,768`, `topk=4`) | `67.07 MB` | `0xfee7940f8a0bd825` exact | **`5/5`** | `288.76 tok/s`* | **`34.81×`** | **`2/2`** (`@40373368`, `tok+1`) |
| **`P3B-UordDistill-1k`** (`V=4,096`, `topk=4`) | `35.64 MB` | `0x1502acc546b521a1` exact | **`5/5`** | `289.66 tok/s`* | **`38.96×`** | **`2/2`** (`@9063544`, `tok+1`) |

*\*Honest Host-Load Caveat: Absolute `tok/s` inside `wo04-p3-wick.log` were uniformly scaled `~0.62×` by concurrent external CPU load on `wick` (observed outside the log: `load avg 63.92` from two unrelated `python3` processes). Unloaded P3-A speed on `P2D-S3C-Full-P2ABC` is **`450.37 tok/s`** (`453.85` warm, Section 3). Under identical contention, `P3B-32K-CSR` delivered **`1.20×` whole-model WASM speedup** (`287.26` vs `239.23 tok/s` full `32k` readout, saving `698.9 us/tok`).*
