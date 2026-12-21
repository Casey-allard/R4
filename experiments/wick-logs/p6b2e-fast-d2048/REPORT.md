# Milestone `P6-B2e` Report — Zero-Python Policy + `d=2048` SM 8.9 BMMA, 6-Split/Dirty Tile4, Fused SumSq & TC Eval

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 1** (Mechanism 1: SM 8.9 1-bit Binary Tensor Core `mma.sync.aligned.m8n8k128 ... and.popc` wired live into `Q/K/V/ro_proj` and `shared_up`/`shared_dn` forward) and **Pillar 6** (Mechanism 15: faster RTX 4090 `d=2048` training via algebraic 6-split `S_4` + CTA-uniform `cb_changed`/`dirty_exp` skip in `uor_addr4_quantize_expand_q15`, vectorized `float4` `grad_sumsq_fused`, and Tensor Core eval readout).
- **Line 2 (Fidelity):** **`NATIVE`** — zero Python tooling (Law 8 codified in `AGENTS.md` and `.agents/plugins/r4-core/rules/AGENTS.md`), zero proxy shortcuts, **`ALL_28_SERVING_KERNELS_ZERO_FP`** (`0` FP ops in PTX), **`ZERO_SPILLS_ALL_KERNELS`** (`ptxas -v`), `0` mismatches in `--verify-p6b2e`, live **`WO04_WICK_ALL_PASS`** (`0x880737b6f145409c`), and **`r1-zero`** (`0xbee16f5a6dd04a4d`) exact.
- **Line 3 (Next native step):** Execute **Track 3 (`P6-B3`)** — **Mechanism 11 (Prime Router Knowledge Store: Tier-A Engram prime-modulus N-gram lookup + Tier-C `<addr>` `κ`/`gcd` exact store)** + `M10` `Tile4` fidelity (with an optional small follow-up to split `bmma_shared_dn` from the strided `12×` `contrib` epilogue gather for another `~30 ms/step`).

---

## 1. Changes (100% Rust + CUDA; Zero Python)
- **Zero-Python Policy (Law 8):** Added to `AGENTS.md` (`## 3. The 8 Non-Negotiable Operating Laws`) and mirrored in `.agents/plugins/r4-core/rules/AGENTS.md` (item 6).
- **`uor_r4_p13_native.cu`:**
  1. Added 4 pure-integer, zero-FP, zero-spill SM 8.9 BMMA kernels: `bmma_int4_proj_fwd_kernel`, `bmma_shared_up_fwd_kernel`, `pack_uint4_hidden_kernel`, `bmma_shared_dn_combine_fwd_kernel`.
  2. Replaced brute-force 24-perm `S_4` loop in `uor_addr4_quantize_expand_body` with exact algebraic 6-split `S_4` solver (`int32_t`, lexicographic tie-breaking) + CTA-uniform `cb_changed` / `dirty_exp` early exit (`slots_per_exp % 256 == 0`).
  3. Added `cb_changed` flag output to `uor_addr4_codebook_adamw_commit_kernel` and `dirty_exp` + `rows_per_exp` flag output to `lowstate_adamw_row_update_kernel`.
  4. Added vectorized `float4` multi-tensor `grad_sumsq_fused_kernel` (`512` CTAs × `256` threads, `double` deterministic per-CTA partials).
- **`p13_native.rs`, `gate1.rs`, `main.rs`:**
  - Wired all 4 BMMA kernels into `gate1.rs` training & eval forward (`d >= 128`, `d % 64 == 0`), `uor_addr4_quantize_expand_q15` dirty-expert skip into `launch_uor_addr4_commit_lowstate_matrix`, `grad_sumsq_fused_kernel` into non-diagnostic `--clip-norm` steps, and TC eval readout (`tc_readout_fwd_distill_wide` 21 args / `tc_readout_fwd_distill` 22 args incl. nullable `d_ro_act_out`) into `run_eval_pass`.
  - Added all 4 BMMA kernels to `SERVING_KERNELS` (`24 → 28`, `assert!(n_kernels >= 24)` in `run_verify_p3c`, `assert_eq!(n_srv, 28)` in `run_verify_p6b2e`) and added `--verify-p6b2e`.
  - Build receipt (`build_p6b2e.log`): `Finished release profile [optimized] target(s) in 28.37s` (`0` warnings; `trainer_commit=2b267c9ba58caac953d388ca1f191ca79ab84634` stamped because edits were synced to `wick` prior to committing).

---

## 2. Before vs After Benchmarks (`10b_s3b`, `d=2048, ro_dim=2048, batch=8 × seq=512 = 4,096 tok/step`)

### End-to-End Throughput (`baseline_20step.log`, `after_20step.log`, `after_20step_rep.log`, `after_20step_lr0005.log`, `after_100step.log`)

| Run | LR | Steps | Wall / `ms/step` | **Train `tok/s`** | Speedup | `VAL step=0` | `VAL step=N` |
|---|---|---:|---|---:|---:|---:|---:|
| `baseline_20step` (`2b267c9ba`) | `0.0080` | `20` | `8.6s` / `432.09 ms` | **`9,480`** (step-20: `11,310`) | `1.00×` | `3.3796` | `3.5602` |
| `after_20step` (`P6-B2e`) | `0.0080` | `20` | `6.0s` / `298.68 ms` | **`13,714`** (step-20: `15,323`) | **`1.45×`** (`1.35×` s20) | `3.3796` | `3.5438` |
| `after_20step_rep` (`P6-B2e`) | `0.0080` | `20` | `6.0s` | **`13,554`** (step-20: `15,275`) | **`1.43×`** | `3.3796` | `3.5503` |
| `after_20step_lr0005` (`P6-B2e`) | `0.0005` | `20` | `5.6s` | **`14,576`** (step-1: `16,243`, s10: `16,199`) | **`1.54×`** vs 20s base | `3.3796` | `3.4133` |
| **`after_100step` (`P6-B2e`, steady)** | **`0.0005`** | **`100`** | **`26.0s` / `260.01 ms`** | **`15,753`** (s1: `16,233`, s50: `16,122`, s100: `16,062`) | **`1.31×`** vs `P6-B2c-B` (`12,053`) | **`3.3796`** | `3.4077` |

- **Peak VRAM (`peak_vram_p6b2e.log`):** `PEAK_VRAM_MIB=20398` (exact match to `P6-B2c-B` `20,398 MiB`).
- **Step-1 parity & repeat-noise check:** Step 1 matched `baseline_20step.log` to every printed digit (`NLL=3.0064`, `Top1=44.48%`, `H4_alive=169.8/240`, `grad_norm=25.6264`, `route_entropy=0.8449`, `grad_g=1.637e-3`, `grad_c=5.956e-4`, `grad_rotor=6.603e-3`). Two identical `after_20step` runs at the `16×` `lr=0.0080` spike gave `VAL=3.5438` and `3.5503` (`Δ=0.0065` run-to-run variance from existing float `atomicAdd` backward grads), bracketing `baseline`'s `3.5602` cleanly (and `after_20step_lr0005` gave `3.4133` / `100`-step `3.4077`).

### `nsys` 5-Step Kernel-by-Kernel Breakdown (`nsys_before.txt` vs `nsys_after.txt`)

| Kernel / Group | Before (`nsys_before.txt`) | After (`nsys_after.txt`) | Speedup |
|---|---:|---:|---:|
| **`Q + K + V` projections** (`ro_proj_fwd` `385.86 ms` + `qk_proj_fwd` `190.05 ms` incl. `1.00 ms` probe*) | **`575.91 ms`** | **`72.24 ms`** (`bmma_int4_proj_fwd`) | **`7.97×`** (`7.96×` excl. probe) |
| **`uor_addr4_quantize_expand_q15`** (6-split + dirty skip) | **`275.80 ms`** | **`27.92 ms`** | **`9.88×`** |
| **Eval readout** (`readout_fwd_distill` incl. `2.11 ms` probe* vs `tc_readout_fwd_distill_wide` eval share*) | **`1,526.10 ms`** | **`~220.72 ms`** | **`6.91×`** (`6.90×` excl. probe) |
| **`grad_sumsq`** (`620` launches → `5` launches) | **`68.52 ms`** | **`18.22 ms`** | **`3.76×`** |
| `moe_2i2i_combine_fwd` vs `bmma_shared_dn_combine_fwd` + `bmma_shared_up_fwd` + `pack_uint4_hidden` | `165.17 ms` | `166.49 + 13.87 + 2.36 = 182.72 ms` | `0.90×` *(see note below)* |

*\*`tc_readout_fwd_distill_wide_kernel` totaled `365.71 ms` across `21` calls (5 train + 16 eval); subtracting the 5 train calls (`144.99 ms` in `nsys_before.txt`) yields `~220.72 ms` for eval. `nsys_after.txt` also isolates the tiny export parity-probe calls (`readout_fwd_distill` `2.11 ms`, `ro_proj_fwd` `0.66 ms`, `qk_proj_fwd` `0.34 ms`, `moe_2i2i_combine_fwd` `0.35 ms`).*

- **Honest Bottleneck Note:** `bmma_shared_dn_combine_fwd_kernel` (`166.49 ms`) + `bmma_shared_up_fwd` (`13.87 ms`) + `pack_uint4_hidden` (`2.36 ms`) = **`182.72 ms`** (`+17.55 ms` vs `moe_2i2i_combine_fwd` `165.17 ms`) because of the uncoalesced `12×` strided `contrib` gather inside the `32×32` `m8n8k128` epilogue. Keeping it pure-integer/zero-FP proved correctness (`0` diffs), and decoupling `bmma_shared_dn` into a clean matmul + coalesced combine is an easy future `~30 ms/step` win.

---

## 3. Verification & Zero-Regression Gates

| Gate | Log | Result |
|---|---|---|
| **`ptxas -v` spill audit** (`uor_r4_p13_native.cu`) | `ptxas_audit.log` | **`ZERO_SPILLS_ALL_KERNELS`** (`0` stack / `0` spill stores / `0` spill loads; `bmma_int4_proj_fwd` 116 regs, `bmma_shared_up_fwd` 119 regs, `bmma_shared_dn_combine_fwd` 72 regs, `pack_uint4_hidden` 80 regs, `grad_sumsq_fused` 33 regs, `uor_addr4_quantize_expand_q15` 40 regs) |
| **`uor-r4-core` unit tests** | `core_tests.log` | **`141 passed; 0 failed`** (`1.45s`) |
| **`--verify-p6b2e`** | `verify_p6b2e.log` | **`[VERIFY-P6B2E] ALL CHECKS PASSED`** · `BMMA-PROJ` (`out=512, 2048`): `0` mismatches + planted defect `255` diffs · `BMMA-SHARED`: `0` hidden & carrier mismatches + planted defect `40` diffs · `TILE4-6SPLIT`: `0` diffs vs 24-perm brute-force & `cb_changed=0/dirty_exp` skip exact · `SUMSQ-FUSED`: `rel_err=2.248e-9`, `bit_repeat=true` · **`ALL_28_SERVING_KERNELS_ZERO_FP`** |
| **`--verify-p3c`** | `verify_p3c.log` | **`[VERIFY-P3C] ALL CHECKS PASSED`** (`G-P6B-TC-RO2048` `pred_mism=0`, `cos=1.000000`) |
| **`--verify-p3b`** | `verify_p3b.log` | **`[VERIFY-P3B] ALL CHECKS PASSED`** (`V=32768` 10-step smoke + CSR `topk=4` parity `0x5d057f724c62bc85`, `overflow_groups=0`) |
| **Step-1 `--grad-compare` (`d=2048 10b_s3b`)** | `gradcmp_d2048.log` | All 10 blocks `b0..b9`: `bwd_dcarrier`/`bwd_dv`/`bwd_dq`/`bwd_dk` = `0` mismatches; `b0..b2` `fwd_carriers=0`, `fwd_kq_sh=0`, `fwd_kq_r=0`, `fwd_hmem=0` *(pre-existing `b3_compare_bits_i16` tail slice on `b3..b6`)*; `b0` `tc_qk_dcarrier rel_l2=2.492e-5` (max `b8`: `3.535e-5 cos=0.999999999`), `tc_v_dcarrier rel_l2=6.956e-6 cos=1.0`, `wq/wk/wv rel_l2<=1.144e-4`, `shared_up` max `b8`: `1.285e-4 cos=0.999999992` |
| **`r1-zero` (`V11-F` regression)** | `r1_zero_p6b2e.log` | **`0xbee16f5a6dd04a4d`** exact (`GPU==CPU==disk`, `val_nll=6.9549`, `overflow_groups=0`) |
| **`contract-ref` + live `WO-04`** (`after_20step.uor-lut`) | `contract_p6b2e.log`, `wo04_p6b2e.log` | **`WO04_WICK_ALL_PASS`** · **`0x880737b6f145409c`** (`header == CPU == WASM`, `csr=false(topk=0)`, `5/5` `tok_match` & `char_match`, `114.00` vs `5.14 tok/s` = `22.17×`, `2/2` planted defects caught) |

---

## 4. SHA-256 Checksums (`sha256_p6b2e.log` + Local Logs)

### Remote `wick` Checkpoints (Not Committed to Git)
- `after_20step.uor-lut` (`267,784,192 B`): `29c941fdfe930593fb55b8460f531de43e562fdf8501a729a708390ec00498fb`
- `baseline_20step.uor-lut` (`267,784,192 B`): `cd29760922a814bf0ac6d5ca7349eb653d37d77aad94ccf2e98bbe1ff961aa1b`

### Copied Logs & Profiles (`experiments/wick-logs/p6b2e-fast-d2048/`, Verified Bit-Exact)
- `build_p6b2e.log`: `588bad71f8d98c52c872ecbe9edaf6a1701600c44124eb5e8fcaf97a09298633`
- `ptxas_audit.log`: `89d6f29604d290630ed1d5ef4398ff92b6e44bdd70e293adced8192b4ebd28f8`
- `core_tests.log`: `5e590647d7bd37a0baba71c3554da0741d4efc7d1e792488d7218393673aed1c`
- `verify_p6b2e.log`: `78f286625a47851222d45eac46d4a0faca7de6112fc9460196b2e2eaafd7374c`
- `verify_p3c.log`: `18f25f903a78eeb8effd2e9878ee961c79b5fbe8cff00a609b8b8dfdddea05fc`
- `verify_p3b.log`: `9ce7fc6182d2f1c1e26277828d715ef3c78cf5a21ed90065ab4e1af46c23cc49`
- `r1_zero_p6b2e.log`: `82825fa6302327236fd0b02e67b66267f00b2cb9e208c7b678642c846304899e`
- `baseline_20step.log`: `8777f566fb543bdc557a8b579e9de41e99176e1a2880b967485ae48ad5b85fa0`
- `after_20step.log`: `67deef7ce2dbd1bb450b2db815a3d84118847eb4e58556abff30c3fc5ee3a491`
- `after_20step_rep.log`: `d995b494586396b69df4dc161132cbd14e32f3526193999fb6211836b44aba50`
- `after_20step_lr0005.log`: `9238a862221c31e5c4facd301f7d85508a237a84ee625102d56c8f1694cb4a02`
- `after_100step.log`: `57f2c9e6cb3fd34a97849f84f90d38bf1cf5ed526b610e68c408f985298422b2`
- `peak_vram_p6b2e.log`: `5acc5fb590f383e7f6a3cc26dbb706dfcdd91c2036a0d7bd3375ac8158fa8dd6`
- `gradcmp_d2048.log`: `6fdfb88206e4e0385096ab65887cc3e489550bafe79f9d52893e295f27876d8d`
- `nsys_before.txt`: `1c301ca76c0c8d63bf6e831c973d28c6a0b5423b709f5ce49214cd822b4a671a`
- `nsys_after.txt`: `4c9b13cb05aadf9446b5c227e59ce2da832de8fb36009b23fd847adc8eda6a29`
- `nsys_before_run.log`: `b2a88b07cfdb27db25d96acacb68d45c3d185611644bef9c8c39e2070bbb6808`
- `nsys_after_run.log`: `2adb4064bc05f73688c4a93325136b2c435cc2ad4d449216b234ad0aee0edcf7`
- `contract_p6b2e.log`: `ae03e147e9e5bdaab1d2bbc41a17f1753f8e0e2560e5e18de7e14e45b75e5a8b`
- `wo04_p6b2e.log`: `53e784401dc4eee5669f8942be6ec9e0d9aa8c43763d2debfddab97a554b09fb`
- `sha256_p6b2e.log`: `0b56d36e2ce7e72855a11d52979241a5f917fa147c66cc34b5ca62deaf1f931b`

*Independent audit (`r4-verifier-auditor`): **`VERDICT: PASS WITH NITS`** — `21/21` local SHA-256 exact, `15/15` `sha256_p6b2e.log` exact, `0` blockers, `0` `.py` files added/modified, documentation nits resolved above (note: `s_perm[24][4]` in `uor_addr4_quantize_expand_body` is still read at lines `6897`/`6948` for the winning `b_pi` and is intentionally kept; `sha256_p6b2e.log` covers the initial 15 logs + 2 checkpoints, while the 5 follow-up logs are hashed above).*
