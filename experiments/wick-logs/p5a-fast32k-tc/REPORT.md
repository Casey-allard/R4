# Milestone `P5-A` (Step 1) Report — Fast `32,768`-Vocab Tensor Core Readout & Bucketed `2I×2I` Router Gradient

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1, 5, and 6** — eliminates the `32,768`-vocab training readout/MTP/distillation wall (`~310–325 ms → 41.08 ms/step`, `7.5×–7.9×` faster) and the `2I×2I` router gradient scan (`30.32 ms → 2.50 ms/step`, `12.1×` faster) using RTX 4090 `SM 8.9` `m16n8k32.s8` + `m16n8k16.f16` Tensor Cores. Zero serving kernels changed (`ALL_24_SERVING_KERNELS_ZERO_FP`).
- **Line 2 (Fidelity):** **`NATIVE`** — exact same loss equations, exact same `int32` readout scores (`pred_mism=0`), exact same `UORD v1` distillation KL & `γ=4` MTP heads, exact same `V11-F` / `S³` / `2I×2I` / `tile4` architecture. Training-only acceleration; zero approximation to serving parity.
- **Line 3 (Next native step):** Real clean prose+code corpus + real open-weights frontier teacher `UORD v1` distillation + wider trunk (`d=1024`, filling `24 GB` RTX 4090 VRAM) to train the first coherent, non-looping R4 model (`pass@1 > 0`).

---

## 1. Root Causes Fixed (Training-Only Kernels in `uor_r4_p13_native.cu`)

1. **`unpack_voc_ternary_i8_kernel`:** Unpacks `voc_pos/neg` ternary bit-planes into `int8` `{-1, 0, +1}` once per step (`8 MB` at `V=32,768, ro_dim=256`, fits entirely inside RTX 4090 `72 MB` L2 cache). `0` stack, `0` spills, `34` regs.
2. **`prepare_uord_teacher_pt_kernel`:** Precomputes normalized top-`K` teacher probabilities `p_T` and `(mt, log_z)` once per token. `0` stack, `0` spills, `18` regs, `256 B` SMEM.
3. **`tc_readout_fwd_distill_kernel`:** Batched `64` tokens/CTA (`8` warps), `SM 8.9` INT8 Tensor Core (`m16n8k32.s8`) Pass 1 & 2, FP16→FP32 Tensor Core (`m16n8k16.f16`) Pass 2 `d_ro_dact`, online-max accumulation (no per-tile block sync), `O(top_k)` sparse `UORD` teacher subtraction (instead of `O(V × top_k)`), and **`d_logits_out = nullptr` on all 3 MTP heads** (eliminating `4.83 GB` dead writes + `9.66 GB` dead reads per step — Pass 1B and Pass 2 each previously read `d_logits`). `0` stack, `0` spills (`build.rs` enforced).
4. **`tc_readout_grad_voc_kernel`:** `SM 8.9` FP16→FP32 Tensor Core `d_logits^T × ro_act_i8` with exact integer `ro_act_i8` in FP16 and single final `1/3` scale + exact FP32 bias reduction. `0` stack, `0` spills, `64` regs, `17,664 B` SMEM.
5. **`moe_2i2i_router_grad_bucketed_kernel`:** Reuses the already-built `bb.perm`/`bb.starts` buckets over `expert_ids240` (`0..120 = i1`, `120..240 = 120 + i2`) instead of scanning all `6 × N` slots per expert (`120×` less work). `0` stack, `0` spills, `36` regs.

*Wired in `p13_native.rs` and `gate1.rs` (eval, `r1-zero`, parity probes, and readout `--grad-compare` remain untouched on the reference path; `moe_2i2i_router_grad_bucketed` matches the reference bit-identically with `rel_l2=0.000e0`).*

---

## 2. Before / After `nsys` Kernel Timings (`RTX 4090`, `B=6 × Seq=2048 = 12,288 tok/step`, `V=32,768`, `MTP=3`, `UORD`)

| Kernel | Before (`nsys_p4b_before.log`, `5` steps) | After (`nsys_p5a_32k.log` + `nsys_p5a_extra.log`, `50` steps) | Speedup |
|---|---:|---:|---:|
| Readout fwd+bwd (`4` launches/step: primary + 3 MTP) | `77.45 ms` med/call (`~310–325 ms/step`, `readout_fwd_distill_kernel`) | **`10.27 ms` avg/call (`41.08 ms/step`, `tc_readout_fwd_distill_kernel`)** | **`7.5×–7.9×`** |
| `2I×2I` router gradient (`12` launches/step) | `30.32 ms/step` (`2.53 ms` avg, `moe_2i2i_router_grad_kernel`) | **`2.50 ms/step` (`0.21 ms` avg, `moe_2i2i_router_grad_bucketed_kernel`)** | **`12.1×`** |
| Readout weight gradient (`grad_voc` + bias) | `7.83 ms/step` (`seqred_readout_grad_kernel`) | **`7.07 ms/step`** (`tc_readout_grad_voc_kernel`) | **`1.11×`** |
| Helper pre-passes (`unpack_voc_ternary_i8` + `prepare_uord_teacher_pt`) | `—` | `0.0115 ms/step` + `0.0090 ms/step` | overhead `<0.01%` |

*(Footnote: `nsys_p5a_32k.log:29` shows `16` instances of the reference `readout_fwd_distill_kernel` totaling `227.6 ms` (`14.2 ms` avg) — those are the `--eval-every 50` validation calls, which intentionally stay on the reference path. `verify_p3c` tests `N=130` (`N%64!=0`) at `V=4096, 32768`; the `V%64!=0` tail branch is verified by inspection.)*

**Remaining top trunk kernels (now dominating the step, `nsys_p5a_32k.log`):**
- `moe_2i2i_bwd_p1_kernel`: `25.9 ms/step` (`2.16 ms × 12`)
- `s3_primary_attn_bwd_kernel`: `21.9 ms/step` (`1.82 ms × 12`)
- `hopf_qkn_m10_seq_fwd_scan_kernel`: `18.5 ms/step` (`1.54 ms × 12`)
- `uor_addr4_quantize_expand_q15_kernel`: `17.4 ms/step` (`0.71 ms × 24`)

---

## 3. Clean Unloaded End-to-End Throughput Benchmarks

| Run | Config | Before (`tok/s`) | After Avg (`tok/s`) | After Steady-State (`tok/s`) | Export Parity / Checks |
|---|---|---:|---:|---:|---|
| **`P5A-32K` (`100` steps, `bench_32k_100.log`)** | Exact `P4B-All5-32K` flags (`V=32,768`, `L=8`, `UORD`, `MTP=3`, `CSR topk=8`) | `22,838` (`538.06 ms/step`) | **`42,536` (`288.88 ms/step`, `1.86×`)** | **`44,991` (`273.1 ms/step`, `1.97×`)** | `0x353d08551a4aff2c` exact, `ovf=0`, `0` deq mism, `AR 192/192` exact |
| **`P5A-4K` (`50` steps, `bench_4k_50.log`)** | `V=4,096`, `L=8` from step 0, `UORD`, `MTP=3`, `CSR topk=8` | *(no iso-`L=8` baseline; `P4A-15k` w/ `L=1→8` was `54,889`)* | `41,959` (`292.86 ms/step`) | **`46,617`** (`263.6 ms/step`) | `0xca043a41be1b10ab` exact, `ovf=0`, `0` deq mism, `AR 192/192` exact |

---

## 4. Verification Gates (`verify_p3c.log`, `core_tests.log`, `r1-zero.log`)

- **Release build:** `0` warnings, `0` register spills, `0` stack frames across all kernels in `uor_r4_p13_native.cu`.
- **`ALL_24_SERVING_KERNELS_ZERO_FP`:** `PASS` (`0` FP ops in PTX).
- **`[G-P5A-TC-READOUT]`** (non-multiple-of-64 `N=130`, duplicate `cand_ids`):
  - `V=4096 ro=128 distill=false write_dl=true`: `pred_mism=0 | accum_rel=1.48e-7 | loss_rel=2.00e-8 | dl_rel=1.82e-7 | dro_rel=1.13e-4 cos=1.000000 | PASS`
  - `V=4096 ro=128 distill=true write_dl=true`: `pred_mism=0 | accum_rel=2.22e-7 | loss_rel=2.77e-8 | dl_rel=2.55e-7 | dro_rel=1.67e-4 cos=1.000000 | PASS`
  - `V=32768 ro=256 distill=false write_dl=false`: `pred_mism=0 | accum_rel=2.02e-7 | loss_rel=1.93e-8 | dl_rel=0.00e0 | dro_rel=1.39e-4 cos=1.000000 | PASS`
  - `V=32768 ro=256 distill=true write_dl=true`: `pred_mism=0 | accum_rel=3.03e-7 | loss_rel=2.70e-8 | dl_rel=3.01e-7 | dro_rel=1.63e-4 cos=1.000000 | PASS`
- **`[G-P5A-TC-GRADVOC]`** `V=32768 ro=256 N=130`: `grad_voc rel_l2=1.843e-4 cos=1.0000000 | bias rel_l2=0.000e0 | PASS`
- **`[G-P5A-ROUTER-GRAD-BKT]`** `N=256 ro=512`: `grad_r1 rel_l2=0.000e0 | grad_r2 rel_l2=0.000e0 | PASS`
- **`uor-r4-core`:** `137 passed; 0 failed` (`core_tests.log`).
- **`r1-zero` (`recall-interleaved-16-512`):** `GPU==CPU parity=0xbee16f5a6dd04a4d == disk reload parity`, `val_nll=2.3175`, `overflow_groups=0`, `0` deq mismatches (`r1-zero.log`).

*Pre-existing note surfaced during testing (not introduced here):* `run_eval_mtp` crashes with `CUDA_ERROR_ILLEGAL_ADDRESS` when `csr_readout` is `None` and `vocab_size > 4096` because line `13238` falls back to `full_readout_fwd` (4k SMEM). All real `32k` runs use `--build-csr-topk 8`, which passes cleanly.

---

## 5. Log Checksums (`experiments/wick-logs/p5a-fast32k-tc/`)
- `bench_32k_100.log`: `f87e6af75a5f5264934e083db4e3bed67707ccdb5d9a385f7d2ea83e150dd2f4`
- `bench_4k_50.log`: `b403356e450740cf4d53ad2d0e4887db8634947492546c126ff25e31c87d15ee`
- `core_tests.log`: `f74236aaa1ed47089ea515b49efc0b391ce03400bd26c69e6d49db774d9b3d5c`
- `nsys_p4b_before.log`: `5d5de030dcb9b27e23a12f008320b4b9ac4adf4868905f0e1436f9a111d09c80`
- `nsys_p5a_32k.log`: `4e3beb2b935e721c3cb52ac8ec0bc91aa4bbdcb8770dc70edbd12dfd48c471a3`
- `nsys_p5a_extra.log`: `9f539c1d59d535fb544b9bcae3898e58d6dcd1aaa426b0e6c7476c318a2357e4`
- `r1-zero.log`: `5f83d41229871da7dc49e08d5b586cf7cf9355f40666e1ee8f32dbe3ed596ade`
- `verify_p3c.log`: `259c9cbc9c5d009edb88ccf233cd385e657fe43015f4012a749e12bf7fe966d2`
