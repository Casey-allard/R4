# B3: Coalesced Warp-per-Head Mode-10 Memory Scan & Dual-Stream Weight-Gradient Overlap

## Result

**`B3_GATES_PASS`** at commit `8f8c84b` (trainer binary `f741242872601437`, built on `wick` RTX 4090 SM_89 from `b3-scan-speedup` on top of `origin/main` `b8c754f` / B2 `f9d08097e6ceb821`).

- **2,000-step N1 prose throughput (`6 x 2048`, `mode 10`, `e8v10`, eval every 250 steps):**
  - **B3:** **`47,845 train tok/s`** (`513.7s`, `val NLL = 3.2999`)
  - **B2 (`main` `b8c754f`):** `33,289 train tok/s` (`738.3s`, `val NLL = 3.2979`)
  - **Speedup:** **`1.44x`** over B2 (`~4.28x` over pre-B1 `main` `11,172 tok/s`).
- **Steady-state `nsys` wall time (`steps 90 - 30`, prose `6 x 2048`, no eval/diag):**
  - **B3(a) only (`UOR_B3_NO_OVERLAP=1`):** `256.7 ms/step` (`47,875 steady tok/s`, `255.8 ms` kernel sum).
  - **B3(a) + B3(b) dual-stream overlap:** **`251.7 ms/step`** (**`48,826 steady tok/s`**, `265.0 ms` raw kernel sum across streams).

---

## Gate Summary (`logs/b3.log`)

| Gate | Bar | Result |
|---|---|---|
| **P0** | Clean HEAD on `origin/main`; builds B3, `main`, `contract-ref`; `gates/selftest.sh` | **PASS** (`B3 f741242872601437`, `main f9d08097e6ceb821`) |
| **S1** | 13 legacy mode smokes keep `main` reference files | **PASS** (`13/13`; `v11d` 1-byte G0 rule at offset `8225756`: `21` vs `20`) |
| **S2 / X1** | Fresh `e8v10` smoke: `0` stray, `0` overflow, parity, step-20 val within `0.002` | **PASS** (parity `0x0da788b983189f2d`, `val20` `B3=8.1732` vs `main=8.1732`, `368,640` equal `Q(shadow)`, `0` stray, `overflow_groups=0`) |
| **R1** | 0-step V11-F resume bit-exact; `WO-04` `12/12` (`0` skipped) | **PASS** (parity `0xbee16f5a6dd04a4d`, val `2.3175`, byte-identical weights outside manifest, `WO-04` `12/12`) |
| **G1** | Step-1 `--grad-compare` on V11-F prose, V11-F recall, fresh smoke (`d=256`) + parser check | **PASS**: `clean_direct` (`132` B3 lines, `1,512,377,856` exact vals, `0` mismatches; worst atomic `rel_l2 6.827e-08`, `cos 1.000000000`), `recall-interleaved-16-512` (`132` B3 lines, `1,512,377,856` exact vals, `0` mismatches; worst atomic `9.536e-08`), `smoke` (`66` B3 lines, `8,308,992` exact vals, `0` mismatches; worst atomic `4.080e-08`); all B2 (`243`/`243`/`123`) `0` mismatches; all B1 (`12`/`12`/`6`) pass; parser rejects mutated & missing lines |
| **G2** | Two planted defects fail prose G1 | **PASS**: `prevk` (`1,281,549,048` exact mismatches, `fwd_carriers 6112276/6291456`), `droppend` (`18,160,261` exact mismatches, `bwd_dk 1342505/1572864 rel_l2=6.556e-1 cos=0.756035215`) |
| **X2** | `--grad-compare-steps 10` on V11-F prose and recall | **PASS**: both datasets `1,320` B3 lines (`15,123,778,560` exact vals, `0` exact mismatches, worst atomic `1.376e-07` / `1.387e-07`), `2,430` B2 lines (`0` mismatches), `120` B1 blocks (`worst rel_l2 3.023e-07`) |
| **N1** | 2,000-step prose (`6 x 2048`): B3 val `<= main + 0.005`, `>= 1.35x` tok/s, `WO-04` `12/12` | **PASS**: `B3 3.2999` vs `main 3.2979` (bar `3.3029`), `47,845` vs `33,289 train tok/s` (`1.44x`), `WO-04` `12/12` (`0` skipped), `dhmem` `0 / 0`, parity `0xee6436508a4a0d1c` |

---

## What Changed

### 1. B3(a): Coalesced Mode-10 Scan Split (`cuda/uor_r4_gate1.cu`)
All existing kernels (modes `0..=9` and reference kernels for `--grad-compare`) are untouched. For training on `mem_mode == 10` (`--carrier-exact-bwd`, `d_head` multiple of `32` up to `64`):
- **`hopf_qkn_m10_prep_kq_kernel`**: Half-warp (`16` lanes) parallel reduction across `k[0..15]`, computing `isqrt`, `saved_kq_sh`, `saved_kq_r`, and precomputing `saved_beta_q8`.
- **`hopf_qkn_m10_seq_fwd_scan_kernel`** (`32` threads/block, `0` barriers, `0` register spills): Splits each head across `warps_per_head` blocks (`96` blocks on `6m`), removes all per-token `__syncthreads()`, loads `w_sh_out` once outside `T`, and writes `saved_hmem_q18` in **coalesced layout** `((tok_idx * num_heads + head) * 16 + m) * d_head + c`. Forward scan kernel time dropped from **`62.8 ms` to `18.5 ms/step` (`3.39x`)**.
- **`hopf_qkn_m10_seq_bwd_scan_kernel`** (`32` threads/block, `0` barriers, `0` register spills, `192 B` shared): Uses shift-registered `x0..x3` and `hm_cur`/`hm_prev` (halving coalesced `saved_hmem_q18` reads), keeps `d_qm`/`dfm` out of register arrays, and writes per-warp `dq`/`d_km` partials + `db` partials. Backward scan kernel time dropped from **`139.6 ms` to `75.5 ms/step` (`1.85x`)**.
- **`hopf_qkn_m10_bwd_kq_post_kernel` & `hopf_qkn_m10_bwd_bias_kernel`**: Reduces per-warp partials across `warps_per_head`, applies uncontracted `__fmul_rn`/`__fadd_rn` for `gt_own` (matching original `d_head=32` and `d_head=64` to **0 bits**), and writes `d_q_out`, `d_k_out`, and `grad_w_sh_q` bias.
- **`hopf_clamp_stats_kernel` & `p2_mix_diag_kernel`**: Support `read_mode == 4` for the coalesced `saved_hmem_q18` training layout.

### 2. B3(b): Dual-Stream Weight-Gradient Overlap (`cuda_driver.rs`, `gate1.rs`)
- Resolved `cuStreamCreate`, `cuStreamDestroy_v2`, `cuEventCreate`, `cuEventDestroy_v2`, `cuEventRecord`, and `cuStreamWaitEvent` in `CudaDriver`.
- Off-critical-path `expert_grad_gemm_kernel` and `h4_router_grad_bucketed_kernel` launch on a non-blocking secondary stream (`stream_wg`) after `ev_prep_done`, overlapping concurrently with the memory-scan backward and trunk input/projection gradients (`256.7 ms -> 251.7 ms/step` wall time), synchronized via `ev_wg_done` before reusing shared `b1_bufs` or entering global clip/AdamW.

---

## Profile Breakdown (`logs/profile.txt`, `steps 90 - 30`, prose `6 x 2048`)

| Build | Kernel Sum (`ms/step`) | Wall Time (`ms/step`) | Steady Throughput (`tok/s`) |
|---|---|---|---|
| **B2 (`main` `b8c754f`)** | `362.0` | — | `33,289` (`2,000`-step avg) |
| **B3(a) only (`UOR_B3_NO_OVERLAP=1`)** | `255.8` | `256.7` | `47,875` |
| **B3(a) + B3(b) stream overlap** | `265.0` | **`251.7`** | **`48,826`** |
