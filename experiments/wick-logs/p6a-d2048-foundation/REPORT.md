# Milestone `P6-A` Report — `d=2048` Native R4 Engine (`Qwen4-35B-A3B` 1:1 Width) + `WO-04` Parity + Zero-Training Readout Lift Probe

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1, 2, 3, 4, 5, and 6** — widens the full All-5-Pillars R4 engine (`Z/256Z` bit-planes, `S³` 9-class harmonics + Lie rotor, `V11-F` `O(1)` memory, `2I×2I` + `UOR-ADDR` `tile4`, `γ=4` MTP, `256`-cell CSR readout) to **`d_model=2048, num_heads=32, d_head=64, s_inter=512`**, matching `Qwen4-35B-A3B`'s exact residual width (`embedding_length=2048`, `expert_shared_feed_forward_length=512`) for 1:1 Direct Geometric Transfer (`Qwen4-35B-A3B` at `$0` → `552B` `DeepSeek-V4.1-Flash-1214` MIT).
- **Line 2 (Fidelity):** **`NATIVE`** — zero softmax / zero exp / zero float at serve time (`ALL_24_SERVING_KERNELS_ZERO_FP`), bit-exact `GPU == CPU == Disk == Browser WASM SIMD128` (`WO04_WICK_ALL_PASS` at `d=2048, num_heads=32`).
- **Line 3 (Next native step):** **`P6-B`** — add direct **`ro_dim=2048`** readout support (motivated directly by the Stage-1 lift probe below: `49.22%` vs `3.91%` zero-training agreement!), then run the 4-stage streaming **`Qwen4-35B-A3B → R4 d=2048`** Direct Geometric Transplant (Stage 1 embed/readout/Engram lift → Stage 2 one-pass `UOR-ADDR` expert projection → Stage 3 local block-wise `S³`/`V11-F` alignment at **`51,815 tok/s` per block** → Stage 4 `UORD v1` polish + `Muse-Glimmer-1.5` RLVR).

---

## 1. Exact Code Changes (`d=2048, num_heads=32, s_inter=512`)

- **`uor-r4-core`:**
  - `src/lib.rs`: added `TIER_QWEN4_2048` (`num_blocks=24, d_model=2048, expert_inter=192, num_experts=120, num_heads=32, vocab_size=32768, csr_top_cells=8`).
  - `src/model.rs`: `default_v5_shared_inter` returns `512` for `d_model >= 2048`; `default_v5_ro_dim` returns `256` for `num_blocks >= 12 || d_model >= 1024`.
  - `src/v10/tests.rs`: added `d2048_nh32_sinter512_round_trips_and_steps_deterministically`.
- **`uor-r4-cuda-train`:**
  - `cuda/uor_r4_gate1.cu`: widened SMEM arrays (`s_ap/s_an[96]`, `sh_q[2048]`, `s_y/s_g[2048]`, `s_dc[2048]`, `s_dq/s_dk[512]` with loop load, `s_dv[2048]`).
  - `cuda/uor_r4_p13_native.cu`: tiled `moe_2i2i_route_kernel` in `256`-wide chunks (works for arbitrary `ro_dim`, zero extra SMEM), widened `moe_2i2i_route_q12_kernel` `h[8][2048]` (inside existing `30.72 KB` union), `moe_2i2i_combine_shared_kernel` (`s_ap/an[96], s_hp[48], s_exp_out[2048]`), `moe_2i2i_fwd_f32_kernel` (`s_x/y[2048]`), `moe_2i2i_bwd_p1_kernel` (`s_dc/din[2048]`), `mtp_draft_fwd_kernel` (`s_fp/fn[96]`), and widened `s3_rotor_omega_proj_fwd*_kernel` `__launch_bounds__` from `(32, 4)` → `(256, 2)`.
  - `src/p13_native.rs`: **critical `H=32` bug fix** — all 3 `s3_omega_proj_fwd*` launches used hardcoded `block=(32, 1, 1)` instead of `(num_heads * 3).next_multiple_of(32).min(256)` (`96` threads for `H=32`, fixing heads `11..31`!).
  - `src/gate1.rs`: relaxed `d > 512` → `d > 2048`, guarded `b2_shared` (`s_inter <= 384 && d <= 512`) and `b2_qkv_tok` (`d <= 512 && qk_dim <= 128`), removed stale `|| nh > 8` check at line `5437`.
  - `src/main.rs`: wired `--tier 2048|qwen4-2048` and `--tier 1024|sub1gb`.
- **`src/engine/uorlWasmSimd128Full.ts`:** **0 edits required** — dynamically handles `d=2048, num_heads=32, s_inter=512` out of the box!

---

## 2. Verification Gates & `d=2048` Parity Receipts

| Gate / Run | Result | Key Metrics |
|---|---|---|
| `uor-r4-core` tests (`core_tests.log`) | **PASS** | `138` passed, `0` failed *(quiet/dots log; new test `d2048_nh32_sinter512_round_trips_and_steps_deterministically` verified at `uor-r4-core/src/v10/tests.rs:2081`)* |
| Release CUDA build (`build.log`) | **PASS** | `0` warnings (`build.log` is 2-line cargo release summary; `ptxas` spill output not archived in `build.log`) |
| `--verify-p3c` (`verify_p3c.log`) | **PASS** | **`ALL_24_SERVING_KERNELS_ZERO_FP`**, all P3-C/P5-A kernel checks `PASS` *(note: `G-P5A-ROUTER-GRAD-BKT` tested at `ro=512`; `ro=2048` test scheduled for `P6-B`)* |
| `r1-zero` regression (`r1_zero.log`, `--weight-code e8v10`) | **PASS** | **`GPU==CPU==disk parity=0xbee16f5a6dd04a4d`**, `overflow_groups=0` *(run at `batch=4×seq=512`, `val_nll=3.3216`)* |
| **`p6a_d2048_4b`** (`4` blocks, `d=2048, nh=32, s_inter=512`, All 5 Pillars) | **PASS** | `15.10B` addr, `183.8 MB` hot core, `602.3 MiB` low-state opt (`4.78×`), `9,184 MiB` peak VRAM *(external `nvidia-smi` sample)*, `9,379 tok/s` (`batch=4×256`), `overflow_groups=0`, **`0x25f2fd325e356154`**, **`MTP-EVAL AR 192/192` exact** |
| **Live `WO-04` (`wo04_d2048_4b.log`)** | **`WO04_WICK_ALL_PASS`** | `header_parity == computed_parity_wasm` (`0x25f2fd325e356154`), `5/5` greedy prompts, **`266.27 tok/s` WASM SIMD128 (`33.07×` vs scalar)**, `spec==AR 64tok`, **2/2 planted defects caught** *(cosmetic JS log note: line 4 prints `inter=64` physical `moe_2i2i` inter & `csr=true(topk=0)` vs header `expert_inter=192, topk=8`; parity unaffected)* |
| **`p6a_d2048_1b`** (`1` block `d=2048`, `batch=8×seq=512`, Phase 6B alignment bench) | **PASS** | **`51,815 train tok/s` (`79.05 ms/step`, `186.5M tok/hr` per block!)**, **`6,504 MiB` peak VRAM** *(external `nvidia-smi` sample; `18.0 GiB` free)*, `150.6 MiB` opt state, **`0x4b36eb8765bb38d6`**, **`MTP-EVAL AR 192/192` exact** |
| Local Mac checks | **PASS** | `tsc --noEmit` (`0` errors), `uorlV10E8.test.ts` (`18/18` pass) *(run interactively; not archived as `.log`)* |

---

## 3. Phase 6A-2: `Qwen4-35B-A3B` Stage-1 Zero-Training Readout Algebraic Lift Probe

Scripts: `scripts/lane2/qwen4_dump_hidden.cpp` + `scripts/lane2/qwen4_readout_lift_probe.py` (`N=256` clean tokens from `corpus_p5_clean`, evaluating `V_prefix=32,764`).
**Sanity Verification:** `Q6_K` dequant of `output.weight` `[2048, 32764]` vs live `llama.cpp` FP32 logits: **`cos=0.999996`**, `max_abs_diff=1.6244e-1` (`qwen4_readout_lift.log`).

| Readout Configuration (`V=32,764` prefix) | `top1_agree` vs FP32 `Qwen4` | `tgt_top1` | `nll32k` | 2-bpw Table Size (`V=32,768`) |
|---|---:|---:|---:|---:|
| **`FP32 Qwen4 reference`** | `100.00%` | `41.80%` | **`2.7943`** | `256.00 MiB` (FP32) |
| `Q6_K dequant` (sanity) | `98.44%` | `41.41%` | `2.7931` | `~53 MiB` |
| `ro_dim = 256` FP32 SVD | `5.86%` | `6.64%` | `6.6242` | — |
| `ro_dim = 256` SVD + `Z/256Z` ternary | **`3.91%`** | `5.08%` | **`7.9628`** | `2.00 MiB` |
| `ro_dim = 512` FP32 SVD | `8.98%` | `10.55%` | `6.0792` | — |
| `ro_dim = 512` SVD + `Z/256Z` ternary | `6.25%` | `6.25%` | `7.8601` | `4.00 MiB` |
| **`ro_dim = 2048` Direct `Z/256Z` ternary (2 bpw, ZERO SVD!)** | **`49.22%` (`12.6×`!)** | **`27.34%`** | **`3.8678` (`-4.095` NLL!)** | **`16.00 MiB`** |

**Architectural Takeaway for Phase 6B:**
- Truncating `Qwen4`'s `2048`-dim `lm_head` to `ro_dim=256` destroys **`94.1%`** of top-1 predictions even in **full FP32** (`5.86%` agree, `6.62` NLL).
- Keeping **`ro_dim=2048`** directly in **`Z/256Z` ternary (`2 bpw`, zero float, zero SVD)** costs only **`16.00 MiB`** plane table (`+64 KiB` `row_scale_q15`, `+32 KiB` `vocab_bias_q8`) and delivers **`49.22%` top-1 agreement (`12.6×` higher!)** and **`3.8678` NLL (`-4.095` NLL!)** with **ZERO training steps**.

---

## 4. Independent Audit Verdict (`r4-verifier-auditor`): **`PASS WITH NITS`**

All 10 log SHA-256 checksums verified `10/10` exact. Zero blockers; non-blocking follow-ups recorded for `P6-B`:
1. **Latent SMEM OOB in 4 legacy non-`moe_2i2i` kernels (`uor_r4_gate1.cu`):** `h4_routed_experts_fwd_kernel`, `h4_routed_experts_fwd_deq_kernel`, `h4_routed_experts_fwd_e8v10_kernel`, and `h4_experts_combine_e8v10_kernel` still have `s_exp_out[512]` (and `s_a[512]`). All `P6-A` `d=2048` runs used `--moe-2i2i` (which uses `s_exp_out[2048]`) and are unaffected; add an explicit `if !moe_2i2i && d > 512` guard in `gate1.rs` (or widen those 4 buffers) at the start of `P6-B`.
2. **Archived log precision:** `build.log` is a 2-line cargo release summary (0 warnings; `ptxas` spill output not archived), `core_tests.log` uses dots format (`d2048_nh32_sinter512_round_trips_and_steps_deterministically` confirmed at `v10/tests.rs:2081`), peak VRAM (`9,184 MiB` / `6,504 MiB`) came from external `nvidia-smi` sampling, and Mac `tsc`/`uorlV10E8.test.ts` were run interactively without a `.log` archive.
3. **Probe methodology notes (`qwen4_readout_lift_probe.py`):** Computes exact Eckart–Young `np.linalg.eigh(W.T @ W)` (despite a `"randomized SVD"` log string and unused `rng`), uses continuous FP32 row scales (not yet `i16` Q15), evaluates `N=256` tokens from the first clean doc chunk over `V_prefix=32,764` (out of `248,320`), and reports plane-matrix size (`16.00 MiB`, excl. `+96 KiB` scale/bias).
4. **Cosmetic notes:** `wo04_d2048_4b.log:4` prints `inter=64` (physical `moe_2i2i` inter) and `csr=true(topk=0)` (header `expert_inter=192, topk=8`; parity unaffected); stale block-size comments remain at `uor_r4_p13_native.cu:1686,3788`; `G-P5A-ROUTER-GRAD-BKT` in `verify_p3c.log:13` tests `ro=512` (`ro=2048` test scheduled in `P6-B`).

---

## 5. Log Checksums (`experiments/wick-logs/p6a-d2048-foundation/`)
- `build.log`: `4f10bd6af99a19f3abf81a50660620582be94b122d1abe5006679a2b41507b5a`
- `contract_d2048_4b.log`: `b1264e3422e282ace17d2e4b0e65bebd54f6aef5b901de34d86a2f7b349c3427`
- `core_tests.log`: `76afc9761df631b71890e32a03d36fa7f4c18ad89147177d7778f7a8f520ca66`
- `p6a_d2048_1b.log`: `07c16400f3f23a679195f32582fffaddf0a0e305c52e2151dafc5fe9adf4ae29`
- `p6a_d2048_4b.log`: `4945da071890d315416cd027097a1041b0730fabc684d34e4f873267d3dbf1d2`
- `qwen4_dump_hidden.log`: `d6b20e779167e29ba757c59c39915e9f620d923c162c7e5eef72a54fed02a795`
- `qwen4_readout_lift.log`: `a6b2d0fe9b8d58ea7182675fbc332f3cc1ef04054994ef6f425baafc2a23db16`
- `r1_zero.log`: `bea84596129a865e9d80083d2780f8cf329cddf8d387704bd446d5f69f3afb31`
- `verify_p3c.log`: `d8ebc696166068ba0fa51fa368cedcfa86f148e9c3f56b29a319fc53fc5720a1`
- `wo04_d2048_4b.log`: `a332b2fa7215ce4175e0d6df1ddb5180f5d61117174e5fe94603438b50cc87d8`
