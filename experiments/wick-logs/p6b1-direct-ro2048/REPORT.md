# Milestone `P6-B1` Report — Direct `ro_dim = d_model = 2048` Readout (`V10_FLAG_DIRECT_READOUT`) + Wide SM 8.9 TC Kernels + `10b`/`12b` Sizing

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1, 2, 3, 4, 5, and 6** — eliminates the `ro_dim = 256` readout bottleneck by adding direct `ro_dim = d_model = 2048` (`V10_FLAG_DIRECT_READOUT = 1 << 16`) across Rust (`uor-r4-core`), CUDA SM 8.9 Tensor Cores (`uor-r4-cuda-train`), and Browser TS/WASM SIMD128 (`src/engine/`), enabling `Qwen4-35B-A3B`'s full `2048`-dim `output.weight` geometry to lift directly into `Z/256Z` bit-plane tables (`49.22%` zero-training agreement at `2 bpw` vs `3.91%` at `ro_dim=256`).
- **Line 2 (Fidelity):** **`NATIVE`** — zero softmax / zero exp / zero float at serve time (`ALL_24_SERVING_KERNELS_ZERO_FP`), bit-exact `GPU == CPU == Disk == Browser WASM SIMD128` (`WO04_WICK_ALL_PASS` at `d=2048, ro_dim=2048, nh=32`).
- **Line 3 (Next native step):** **`P6-B2`** — streaming 4-stage `Qwen4-35B-A3B → R4 d=2048` Direct Geometric Transplant (Global Walsh-Hadamard frame `Q` + Stage 1 embed/readout/Engram lift → Stage 2 one-pass shared/routed `2I×2I` `UOR-ADDR` expert lift → Stage 3 local block-wise `S³`/`V11-F` alignment → Stage 4 `Qwen4` `UORD v1` logit polish + `Muse-Glimmer-1.5` compiler-verified RLVR).

---

## 1. Exact Code Changes & `P6-A` Nit Resolutions

- **`uor-r4-core` (`model.rs`, `v10.rs`, `v10/tests.rs`):**
  - Added `V10_FLAG_DIRECT_READOUT = 1 << 16`, `direct_readout: bool` on `UorlV2Model`, `core_body_byte_len_ex`, `read_body_ex`, `ro_proj` omission on disk, direct `act_pos/act_neg -> ro_pos/ro_neg` bypass in `forward_backbone_with`, and `ro_dim == d_model` validation.
  - Updated unknown-flag tests from `1 << 16` → `1 << 17`.
  - Added `direct_readout_v10_round_trips_skips_ro_proj_and_steps_deterministically` and `direct_readout_d2048_with_csr_and_mtp_round_trips`.
- **Browser TS & WASM SIMD128 (`src/engine/uorlV10E8.ts`, `uorLutLoader.ts`, `uorlWasmSimd128Full.ts`, `uorlV10E8.test.ts`):**
  - Added `UORL_V10_FLAG_DIRECT_READOUT = 1 << 16`, omitted `roProj` when set, bypassed `roProj` in JS scalar `forwardBackbone`, and added `i32[md + 64]` (byte offset `256` inside 288-byte `modelDesc`) + `memoryCopy()` bypass in both `FN_FORWARD_STEP` and `FN_FORWARD_BATCH4`.
  - Updated unknown-flag test to bit `17` and added `Direct readout (UORL_V10_FLAG_DIRECT_READOUT)` test covering single-step + MTP batch-4 WASM SIMD128 === JS scalar `BigInt` parity and `roDim != dModel` rejection.
- **CUDA Kernels & Trainer (`uor_r4_p13_native.cu`, `uor_r4_gate1.cu`, `p13_native.rs`, `gate1.rs`, `main.rs`):**
  - Added wide Tensor Core readout kernels: `tc_readout_fwd_distill_wide_kernel` (`0` spills) and `tc_readout_bwd_dro_kernel` (`64` regs, `17,728` B smem, `0` spills).
  - Widened `s_ap/s_an` to `[96]` (`ro_dim <= 2048`) in `csr_readout_fwd_kernel`, `readout_fwd_distill_kernel`, `teacher_logprob_topk_kernel`, `mtp_draft_fwd_kernel` (also `s_ro_vec[2048]`), `rlvr_adv_readout_bwd_kernel`, and `full_readout_fwd_kernel`; widened the `ro_dim` loop in `full_readout_grad_voc_kernel`, and widened `s_dro[2048]` + loop in `ro_proj_bwd_dcarrier_kernel`.
  - Fixed `moe_2i2i_router_grad_bucketed_kernel` and latent `ro > 512` bug in reference `moe_2i2i_router_grad_kernel` (`float acc[4]`), verified at both `ro=512` and `ro=2048` (`0.000e0`).
  - Added `--direct-readout` CLI flag and `P6-A` nit #1 guard (`if !moe_2i2i && d > 512`).
  - Fixed `run_eval_mtp` (`gate1.rs:13420–13450`) to route non-CSR `vocab_size > 4096` through `pk.readout_fwd_distill` and pass `d_ro_act_pos/neg` (populated when `direct_readout` is set) to `mtp_gpu.launch_draft_fwd`.
- **`scripts/lane2/qwen4_readout_lift_probe.py`:** Cleaned `"randomized SVD"` log string and unused `rng` (`P6-A` nit #3).
- **`P6-A` Nit Closure Status:**
  - Nit #1 (`!moe_2i2i && d > 512` guard): **RESOLVED** in `gate1.rs`.
  - Nit #2 (`ptxas -cubin` spill audit, Mac TS test log archived): **RESOLVED** (`build.log`, `mac_ts_tests.log`).
  - Nit #3 (SVD log string / unused `rng`): **RESOLVED** in `qwen4_readout_lift_probe.py`.
  - Nit #4 (stale block-size comments in `uor_r4_p13_native.cu`, `G-P5A-ROUTER-GRAD-BKT` at `ro=2048`): **RESOLVED** (comments cleaned; `ro=2048` added and verified in `verify_p3c.log:14`). *(Note: cosmetic `wo04_d2048_ro2048_4b.log` line `inter=64` / `csr=true(topk=0)` remains a display-only quirk in `run_wo04_wick.mjs`.)*

---

## 2. Verification Gates & `d=2048, ro_dim=2048` Parity Receipts

*(Runs executed on uncommitted working tree atop `e16d97ae6832dcde2f7059cc67c489695828da30`, synced to `wick:/mnt/nvme2tb/claude/uor-native/runs/r4-main`.)*

| Gate / Run | Result | Key Metrics (exact from logs) |
|---|---|---|
| `uor-r4-core` tests (`core_tests.log`) | **PASS** | `140 passed; 0 failed` (`direct_readout_v10_round_trips_skips_ro_proj_and_steps_deterministically` L138, `direct_readout_d2048_with_csr_and_mtp_round_trips` L153) |
| Mac TS tests (`mac_ts_tests.log`) | **PASS** | `uorlV10E8.test.ts`: `19 pass; 0 fail; 0 skipped` (`2230.467459 ms`, archived in `mac_ts_tests.log`); `npx tsc --noEmit` (`0` errors) ran interactively on Mac |
| Release CUDA build + `ptxas -cubin` (`build.log`) | **PASS** | `uor-r4-cuda-train` (`58.96s`) & `contract-ref` (`5.03s`): `0` Rust warnings. `nvcc -arch=sm_89 --ptxas-options=-v -cubin uor_r4_p13_native.cu`: **`0` non-zero spill/stack-frame lines** (incl. `tc_readout_fwd_distill_wide_kernel`, `tc_readout_bwd_dro_kernel`, `moe_2i2i_router_grad_bucketed_kernel`, `moe_2i2i_router_grad_kernel`, `mtp_draft_fwd_kernel`, `csr_readout_fwd_kernel`). *Note: 1 pre-existing `nvcc` warning `#550-D` (`s_best_tok` unused at line 9235).* |
| `--verify-p3c` (`verify_p3c.log`) | **PASS** | **`ALL_24_SERVING_KERNELS_ZERO_FP`**; **`[G-P5A-ROUTER-GRAD-BKT] N=256 ro=512: grad_r1=0.000e0 grad_r2=0.000e0`** & **`ro=2048: grad_r1=0.000e0 grad_r2=0.000e0`**; **`[G-P6B-TC-RO2048] V=4096 ro=2048 N=67 distill=true: pred_mism=0 | accum=1.94e-7 | loss=1.50e-8 | dl=8.12e-8 | dro=2.25e-4 cos=1.000000 | gv=1.55e-4 gb=7.96e-8 | PASS`** |
| `--verify-p3b` (`verify_p3b.log`) | **PASS** | **`[G-P3B-CSR-EXACT] V=4096 ro_dim=2048 topk=8 N=37: 0 mismatches | PASS`**; `ALL_24_SERVING_KERNELS_ZERO_FP`; `G-P3B-DISTILL-FD` & `G-P3B-UORD-CROSS-LANG` & `G-P3B-32K-SMOKE` `PASS` |
| `r1-zero` regression (`r1_zero.log`) | **PASS** | `GPU==CPU parity=0xbee16f5a6dd04a4d | disk reload parity=0xbee16f5a6dd04a4d | overflow_groups=0 | val_nll=6.9549` (`0` steps from `e-f10k.stamped.uor-lut` on `batch=4×512`) |
| **`p6b1_d2048_ro2048_4b`** (`p6b1_d2048_ro2048_4b.log`) | **PASS** | `blocks=4 d=2048 qk_dim=512 ro_dim=2048 shared=512 experts=120 vocab=32768`, `batch=4×seq=256`, `20` steps (`4220 train tok/s`, `242.63 ms/step` total; step 20 instantaneous `4926 tok/s`), train NLL `11.5190 -> 10.6315`, val NLL `11.5186 -> 10.6473`, `PEAK_VRAM_MIB=10374` (external `nvidia-smi` 0.25s poll), `201,216,000 bytes`, `983040 equal Q(shadow)`, `deq-vs-plane mismatches up=0 down=0`, `overflow_groups=0`, **`GPU==CPU==disk parity=0xee66906ace420727`**, **`MTP-EVAL AR spec==AR 192/192 exact tokens (0 mismatches, 96 cycles)`** (both in-trainer and standalone `--eval-mtp`) |
| **`contract-ref`** (`contract_d2048_ro2048_4b.log`) | **PASS** | `parity_probe=0xee66906ace420727 header_parity=0xee66906ace420727`, 5/5 cases `joint_decode_equal_prefix=true` |
| **Live `WO-04`** (`wo04_d2048_ro2048_4b.log`) | **`WO04_WICK_ALL_PASS`** | `file_bytes=201216000`, `header_parity=0xee66906ace420727 == computed_parity_wasm`, `wasm_tok_s=126`, `5/5` greedy prompts `PASS`, `wasm_vs_scalar_32tok: exact_match=true` (`87.61` vs `4.51 tok/s`, `19.43x`), `speculative_vs_autoregressive_64tok: exact_match=true`, **`2/2` planted defects caught** (`1-byte flip mtp.num_heads`, `token_id+1`) |

---

## 3. `10b` / `12b` `d=2048, ro_dim=2048` Sizing Probes (`p6b1_sizing_10b_12b.log`)

All probes ran `8` steps at **`batch=4 × seq=512` (`2,048 tok/step`)**, `V=32,768`, `--direct-readout --build-csr-topk 8 --s3-primary --moe-2i2i --weight-code uor-addr-tile4 --mem-mode v11f --opt-low-state --chunk-bwd-scan` on the 24 GB RTX 4090 (`wick`) with `0` OOM fallbacks required:

| Config | Addressable Params | Opt State (`w_q15+m_i4+row_rms` vs FP32) | `PEAK_VRAM_MIB` | Exported Size (`bytes`) | `train tok/s` (`ms/step` / step-8) | `overflow_groups` | `GPU==CPU==disk parity` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`10b_flat`** | `37.75B` | `1505.9` vs `7200.0 MiB` (`4.78x`) | **`15900`** | `268,046,336` | `5135` (`398.84 ms` / `7321`) | `0` | `0x7548e944a0f3ec5b` |
| **`10b_s3b` `(3,4,3)@8`** (`avg 6.50/10` active) | `37.75B` | `1505.9` vs `7200.0 MiB` (`4.78x`) | **`15882`** | `268,050,432` | `6041` (`339.03 ms` / `8675`) | `0` | `0x8f3db2c96c383a5f` |
| **`12b_s3b` `(4,4,4)@8`** (`avg 8.50/12` active) | `45.30B` | `1807.0` vs `8640.0 MiB` (`4.78x`) | **`18318`** | `291,381,248` | `5170` (`396.09 ms` / `7245`) | `0` | `0x27011a8278ec08ca` |

**Sizing Takeaway for `P6-B2`:** Both **`10b_s3b` (`~255.6 MiB`, `15,882 MiB` VRAM, `8,675` step-8 `tok/s`)** and **`12b_s3b` (`~277.9 MiB`, `18,318 MiB` VRAM, `7,245` step-8 `tok/s`)** fit comfortably inside the 24 GB RTX 4090 at full `batch=4 × seq=512` with `ro_dim=2048` and `>6 GiB` headroom for `UORD v1` distillation buffers (with `~15.5–18.0 GiB` total leaving room even for `10b_s3b + MTP` during Stage 4).

---

## 5. Independent Audit Verdict (`r4-verifier-auditor`): **`PASS WITH NITS`**

All `10/10` log SHA-256 checksums matched verbatim, zero blockers, exact 13-file diff scope, `package-lock.json` and `uor-r4-native/target/` untouched/untracked, `ALL_24_SERVING_KERNELS_ZERO_FP` verified in both `verify_p3c.log` and `verify_p3b.log`, all 4 `P6-A` nits verified resolved, and `0xee66906ace420727` 4-way parity (`GPU == CPU == disk == contract-ref == Browser WASM SIMD128`) + `10b`/`12b` sizing numbers verified verbatim against raw logs.

Non-blocking nits recorded for `P6-B2`:
1. **`MTP-EVAL TF` `k2` 1-token diff (`p6b1_d2048_ro2048_4b.log:42` vs `:45`):** In-trainer call reported `k2=0.00%` (`:42`) while standalone `--eval-mtp` reported `k2=0.02%` (`:45`, 1 hit / `6,297` tokens). Follow-up `3×` standalone `--eval-mtp` reruns on `wick` deterministically returned `k2=0.02%` and `MTP-EVAL AR 192/192 exact` on all 3 runs; cause of the 1-token in-trainer vs standalone difference remains open (non-blocking).
2. **`tsc` output not archived:** `mac_ts_tests.log` records `node --test` output (`19/19 pass`); `npx tsc --noEmit` (`0` errors) ran interactively.
3. **`ptxas -cubin` scope (`build.log:8`):** Spill audit covered `uor_r4_p13_native.cu` (`0` spills), not `uor_r4_gate1.cu`.
4. **Kernel-list wording (`REPORT.md` §1):** Resolved above — separated `s_ap/s_an[96]` widening from `full_readout_grad_voc_kernel` loop widening and `ro_proj_bwd_dcarrier_kernel` `s_dro[2048]` + loop widening.
5. **Pre-existing display/tokenizer/nvcc quirks (unchanged):** `wo04_d2048_ro2048_4b.log:4` prints `wc=`, `inter=64`, `csr=true(topk=0)`; `contract_d2048_ro2048_4b.log:17` prints `trainer re-encode equal=false`; `build.log:9` retains 1 pre-existing `nvcc` `#550-D` warning (`s_best_tok` unused at `uor_r4_p13_native.cu:9235`).

---

## 6. Log Checksums (`experiments/wick-logs/p6b1-direct-ro2048/`)
- `build.log`: `ff53a0bdd07cb8fdc1c490a4abdb7c917cec9f5a1b1f3f706955422287fe0a36`
- `contract_d2048_ro2048_4b.log`: `e3d82f545245b22b97dd44cea8b73cb6f9a5cff4cf65ab208eb3f3d1dd6932a3`
- `core_tests.log`: `ae862f1ea03ddbfb30ccfc5f9419c5ad2c031d3d6ffd96bbe4a325e20ddcfe34`
- `mac_ts_tests.log`: `8b5cee15c2ffef8c89e33dd63456143cb79751220defb183e7608683b826b018`
- `p6b1_d2048_ro2048_4b.log`: `6c3156293bccda31ded74f0b143a2c1d6497c45966637cbb49c0941e3f9a64ed`
- `p6b1_sizing_10b_12b.log`: `976f1a45d7b2acad0b21ea6fa7b8ae3affdd539b11dcf3379e163181af8dba3c`
- `r1_zero.log`: `80a050f32008e092f26cf99a7f01ba067274cf956f325c5ca691f2b02909c326`
- `verify_p3b.log`: `0c92163c500758604a3001c2ed89a0ea4645309f46db3690323d175e2ba41a72`
- `verify_p3c.log`: `983880643b1078d77b964e45446253f99720f39a6b60ff18c2790b3a35fbd957`
- `wo04_d2048_ro2048_4b.log`: `6e5a3bc5bc74ef3c283b092c773bccf68957e9465c4c1f9db15f8ec40716d3c5`
