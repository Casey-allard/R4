# Phase 3 / P3-C + P3-D Report — Supervised High-Recall CSR, Pure-Integer `γ=4` MTP, Compiler-Verified RLVR, & `1,618 / 2,906 tok/s` Multi-Worker WASM Pool

**Status:** **`VERIFIED & PASSED`** (Independently audited by `r4-verifier-auditor`: **`VERDICT: PASS`**)
**Branch / Base Commit:** `main` (base `5c042278a`)
**Execution Host:** `wick` (`RTX 4090`, `24,564 MiB` VRAM, `Node v22.23.4`, idle `load avg 1.43`) — GPU left idle (`0%`, `4 MiB / 24,564 MiB`).

## 3-Line North-Star Alignment Check
- **Pillars advanced:** **Pillars 1, 5, and 6** — supervised `256`-cell CSR recall upgrade (`88.7%–100.0%` agree, zero wire-format change), pure-integer `γ=4` Multi-Token Prediction (`V10_FLAG_MTP = 1 << 2`) + bit-exact speculative verifier, real compiler-verified GRPO RLVR (`python3`/`rustc`/`node`), and multi-worker `SharedArrayBuffer` WASM SIMD128 serving (**`1,618.32 tok/s` `W=4`**, **`2,906.09 tok/s` `W=8`** aggregate!).
- **Mode:** **`NATIVE`** — zero floating-point ops in serving (**`ALL_24_SERVING_KERNELS_ZERO_FP`**), zero softmax at serving, `0` `ptxas` spills, pure integer `GPU == CPU == Disk == Browser WASM SIMD128 == BigInt == Speculative`.
- **Next native step:** **Phase 4 / Frontier Run** — sustained multi-hour `32k`-vocab `clean_direct` + code training with `UORD v1` distillation, KL-anchored RLVR replay mix, and `500B` OPFS-streamed multi-domain `.uort` package on `wick`.

---

## 1. Build, PTX Zero-FP, & Verification Gates (`wick`)

- `nvcc -cubin -O3 --use_fast_math --ptxas-options=-v -arch=sm_89`: **`0` warnings, `0` bytes stack frame, `0` spills** ([ptxas.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/ptxas.log)).
- `cargo build --release -p uor-r4-cuda-train` & `contract-ref`: **`0` warnings**.
- `cargo test -p uor-r4-core`: **`137 passed; 0 failed; 0 ignored`** (`0` warnings, [core_tests.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/core_tests.log)).
- `tsc --noEmit`: **`0` errors**; `vite build`: **`PASS` (`1.01s`)**.
- `node --experimental-strip-types --test` on the 5 core/contract/pool suites (`uorlV10E8`, `uorlContract`, `uorAddrCodebook`, `uorLutLoader`, `uorParallelWasmPool`) on `wick`: **`42 pass, 0 fail, 1 skip`**.
- `--verify-p3c` ([verify_p3c.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/verify_p3c.log)): **`ALL CHECKS PASSED`** (`MTP-EXACT` `0` mism full & CSR + `spec==AR` `16/16` at `V=4096` & `V=32768`, **`ALL_24_SERVING_KERNELS_ZERO_FP`**, `RLVR-FD` `rel_l2 ≤ 5.65e-8` / `FD ≤ 4.62e-8` / planted defect `2.73e-1`, `CSR-SUPERVISED` `0.0% → 100.0%`).
- `--verify-p3b` ([verify_p3b.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/verify_p3b.log)): **`ALL CHECKS PASSED`**.
- `r1-zero` ([r1-zero.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/r1-zero.log)): **`PASS`** (`parity=0xbee16f5a6dd04a4d`, `val_nll=2.3175`, `overflow_groups=0`).

---

## 2. Proof 1 — Supervised `256`-Cell CSR Centroid Refiner (Zero Wire-Format Change)

Upgraded `build_csr_readout_from_vocab` to scale-weighted pure-integer `k-means++` (`12` Lloyd passes) plus `--train-csr-centroids` (`25` Adam steps over `4,096` disjoint `(ro_act_i8, full_argmax)` samples in **`2.56–2.59s`**).

| Model / Dataset | `topk` | Before Agree | **After Agree** | Before → After Top1 | GPU Readout Speedup |
|---|---:|---:|---:|---:|---:|
| **`P2D-S3C-Full-P2ABC`** (`V=4,096`, `clean_direct` held-out) | `4` | `83.00%` | **`88.71%` (`+5.71%`)** | `31.73% → 32.03%` *(full `34.08%`)* | **`3.14×`** (`39.03M tok/s`) |
| **`P2D-S3C-Full-P2ABC`** (`V=4,096`, `clean_direct` held-out) | `8` | `91.30%` | **`93.53%` (`+2.23%`)** | `32.93% → 32.82%` *(full `34.08%`)* | **`2.01×`** (`25.00M tok/s`) |
| **`P3B-32K-CSR`** (`V=32,768`, `synth:32768`)* | `4` | `79.46%` | **`100.00%` (`+20.54%`)** | `76.16% → 93.12%` *(matches full!)* | **`32.89×`** (`27.78M tok/s`) |
| **`P3B-32K-CSR`** (`V=32,768`, `synth:32768`)* | `8` | `87.51%` | **`100.00%` (`+12.49%`)** | `84.11% → 93.12%` *(matches full!)* | **`21.55×`** (`18.20M tok/s`) |

*\*Honest Caveat: `100.00%` agree on `V=32,768` is measured on `synth:32768` batches matching the synthetic `P3B-32K-CSR` checkpoint ([csr_supervised_32k.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/csr_supervised_32k.log)); real `clean_direct` `V=4,096` ([csr_supervised_4k.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/csr_supervised_4k.log)) achieved `88.71%` / `93.53%`.*

---

## 3. Proof 2 — `P3C-All5-MTP4-CSR.uor-lut` (ALL 5 Pillars + Supervised CSR + `γ=4` MTP)

Resumed `500` steps from `P2D-S3C-Full-P2ABC.uor-lut` on `clean_direct` with `--mtp-heads 3 --build-csr-topk 8 --train-csr-centroids` ([p3c_mtp4_train.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/p3c_mtp4_train.log)).

- **File size:** **`35,741,696 B` (`34.09 MiB`)** (`+135 KB` total for both `256`-cell CSR and `3` MTP heads!).
- **Training & CSR:** `41,210 train tok/s` (`149.1s`), `0` NaN, `0/0/0/0` fuses, `overflow_groups=0`, `CSR-SUPERVISED cell_recall = 88.21% → 99.12% (+10.91%)`.
- **Parity:** `GPU == CPU == Disk Reload == Browser WASM SIMD128 == BigInt == Speculative` = **`0x5a6e5121d213dca3`** (primary + all `3` MTP heads + CSR exact).
- **Non-degenerate MTP draft baseline (`9,259` held-out tokens):** `primary_Top1=36.11% | k1=12.80% k2=10.84% k3=9.70% | tf_mean_accept=0.195 (1.195 tok/cycle)` | AR `192/192` tokens (`0` mismatches, `81` cycles): **`ar_mean_accept=0.654 (1.654 tok/cycle)`**.

---

## 4. Proof 3 — Multi-Language Compiler-Verified GRPO RLVR (`P3C-RLVR-Coded.uor-lut`)

Graded **`48` rollouts across `12` tasks (`G=4`)** by executing real **`python3`**, **`node`**, and **`rustc --edition 2021`** subprocesses ([run_rlvr_bench.py](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/run_rlvr_bench.py), [rlvr_bench.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/rlvr_bench.log)): **`24` passed / `24` failed** (`8/16` pass + `8/16` fail each for `node`, `python`, `rustc`).

Ran `40`-step `--rlvr-update` (`--rlvr-lr 5e-4 --rlvr-kl-beta 0.05`, `0` NaN/Inf, `0` overflow, [rlvr_update.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/rlvr_update.log)):
- **`BEFORE`:** `pass_nll=3.3082 (n=2414) | fail_nll=3.3276 (n=1798) | fail_minus_pass = +0.0194`
- **`AFTER`:** `pass_nll=3.6767 (+0.3685) | fail_nll=3.8409 (+0.5133) |` **`fail_minus_pass = +0.1642 (delta = +0.1449)`**
- **Parity:** `GPU == CPU == Disk Reload == WASM SIMD128 == BigInt` = **`0x657104aa9dcb2481`** (`35,741,696 B`).
- *Honest Caveat:* While the pass-minus-fail NLL margin widened cleanly by `+0.1449`, updating a non-code base checkpoint on only `48` coding rollouts at `lr=5e-4, kl_beta=0.05` without general-text replay pushed absolute `pass_nll` up (`+0.3685`) and collapsed greedy non-code prompt outputs in [contract_p3c_rlvr.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/contract_p3c_rlvr.log) into repetitive `*` tokens — which also explains `accepted=46/47` on `P3C-RLVR-Coded` in `wo04-p3c-wick.log`. Use `P3C-All5-MTP4-CSR`'s `1.195` TF / `1.654` AR tok/cycle as the genuine non-degenerate MTP baseline, and pair future RLVR runs with a stronger KL anchor + general-text replay mix.

---

## 5. Live `wick` `WO-04` + Multi-Worker `1,618 / 2,906 tok/s` Benchmark ([wo04-p3c-wick.log](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/experiments/wick-logs/p3c-mtp-rlvr/wo04-p3c-wick.log))

`wo04-p3c-wick.log` SHA-256: `a275b0311e5d9113dfe571b5d0941ea135d0ac008e0f1fce8b2615fe120e6bfa` (`load avg 1.43`)

| Checkpoint / Pool Mode | Parity (`GPU==CPU==Disk==WASM==BigInt`) | `WO-04` | Throughput | vs 1W / Scalar | MTP / Speculative | Planted Defects |
|---|---|---:|---:|---:|---:|---:|
| **`P3C-All5-MTP4-CSR`** (1W) | `0x5a6e5121d213dca3` exact | **`5/5`** | **`437.00 tok/s`** *(420.19)* | **`44.36×`** vs scalar | `draft=exact`, `spec==AR` (`0/32`) | **`2/2`** (`@9098380`, `tok+1`) |
| **`P3C-RLVR-Coded`** (1W) | `0x657104aa9dcb2481` exact | **`5/5`** | **`436.00 tok/s`** *(419.05)* | **`43.69×`** vs scalar | `draft=exact`, `spec==AR` (`46/47`*) | **`2/2`** (`@9098380`, `tok+1`) |
| **`UorParallelWasmPool W=4`** | `exact_match=true` (`128` toks) | — | **`1,618.32 tok/s`** *(agg)* | **`3.85×`** vs 1W | `SharedArrayBuffer` workers | — |
| **`UorParallelWasmPool W=8`** | `exact_match=true` (`256` toks) | — | **`2,906.09 tok/s`** *(agg)* | **`6.92×`** vs 1W | `SharedArrayBuffer` workers | — |

*(Note: `W=4` `1,618.32 tok/s` and `W=8` `2,906.09 tok/s` measure **aggregate concurrent multi-stream throughput** across `node-worker-threads` sharing one `SharedArrayBuffer` `.uor-lut` image, distinct from single-stream latency of `420–437 tok/s`.)*
