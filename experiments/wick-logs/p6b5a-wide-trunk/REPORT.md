# Milestone `P6-B5A` Report — Scaled Pure Spherical-Harmonic Trunk (`12b_s3b_w4096`)

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1–6** together (`Z/256Z` 1-bit `bmma` + `INT8` TC, `Tile4-L2` `B_4` codebooks, live `S³` 9-class `L_max=8` spherical harmonics + `SU(2)` Lie rotor + `S¹` Kuramoto clock, `V11-F` `O(1)` memory + Stage 3B `R4-on-R4` `(4,4,4)@8`, `2I×2I` ultra-sparse MoE at **`45.30B`** addressable params, and `Qwen4-35B-A3B` `UORD v1` teacher-logit distillation).
- **Line 2 (Fidelity):** **`NATIVE`** — zero Python tooling (Law 8), zero proxy shortcuts, zero edits to `src/engine/`, zero serving-kernel FP edits (**`ALL_30_SERVING_KERNELS_ZERO_FP`**), `0` stack / `0` spills on widened `moe_2i2i_combine_fwd_kernel`, `--verify-p6b3` / `--verify-p6b2e` / `r1-zero` (`0xbee16f5a6dd04a4d`) all PASS, and live **`WO04_WICK_ALL_PASS`** on both `smoke20_12b_w4096` (`0x9571ee9c3bd65507`) and `p6b5a_12b_w4096_4k` (`0xdbd60e57d964eea1`).
- **Line 3 (Next native step):** Advance directly to **`P6-B5B`** — sustained `122.88M`-token fresh `Qwen4-35B-A3B` `UORD v1` teacher-logit distillation on `12b_s3b_w4096` (`24.58M` existing `uord_25m` + freshly exported `98.30M` `uord_100m`), followed by compiler-verified `Muse-Glimmer-1.5` RLVR toward coherent English and `pass@1 > 0`. *(Anti-Proxy: All 6 pillars and `Ham2`/Pillar 2 remain **`OPEN`**. No `.uor-lut` weights uploaded to HuggingFace/WebStudio.)*

---

## 1. Minimal Edits (3 Files, `122 insertions(+)`, `15 deletions(-)`, Zero `src/engine/` Edits)
1. [uor_r4_p13_native.cu](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_p13_native.cu#L6114-L6115): Widened `moe_2i2i_combine_fwd_kernel` static shared memory (`s_hid[512] -> s_hid[4096]`, `s_hp[48] -> s_hp[192]`) so `shared_inter=4096` runs on SM 8.9 without spilling or OOB access.
2. [main.rs](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/uor-r4-native/crates/uor-r4-cuda-train/src/main.rs#L588-L1535): Added `shared_inter_override: Option<usize>`, CLI flag `--shared-inter <N>`, preserved `h.shared_inter` during `rlvr_update`, and wired it into `Gate1Config`.
3. [gate1.rs](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/uor-r4-native/crates/uor-r4-cuda-train/src/gate1.rs#L148-L5868):
   - Added `pub shared_inter_override: Option<usize>` (default `None` in all literals).
   - Validated `s_inter <= 4096` and multiple of `64`; wrote `h.shared_inter = s_inter as u32` in `download_model_from_gpu` and resized `shared_up`/`shared_down` on resume/init when needed.
   - Mapped `--init-qwen4-bundle` macro-blocks monotonically across `nb > 10` blocks (`(bi * 9) / (nb - 1)`), and performed **function-preserving width growth** when `s_inter > 512` on a `512`-wide bundle (quantizes `base_dn[d, 512]` first for `1.0x` scale preservation, zero-pads cols `512..s_inter`, and fills extra `shared_up` rows deterministically at `base_up_rms`).
   - Updated the stale non-TC input-gradient guard to `if (s_inter > 512 && !gcfg.tc_trunk) || d > 2048`.

Zero edits were needed in `src/engine/` — WebStudio's WASM SIMD128 engine already executed `shared_inter=4096` bit-exact.

---

## 2. Gate & Parity Receipts (Raw Logs on `wick` and Committed Here)

| Gate | Raw Log | Verified Result |
|---|---|---|
| `ptxas -v -arch=sm_89` (`moe_2i2i_combine_fwd_kernel`) | [ptxas_p6b5a.log](ptxas_p6b5a.log) | **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `68 registers`, `27648 bytes smem` |
| `--verify-p6b3` | [verify_p6b3_p6b5a.log](verify_p6b3_p6b5a.log) | **`[VERIFY-P6B3] ALL CHECKS PASSED`** (`ALL_30_SERVING_KERNELS_ZERO_FP: 0 FP ops in PTX`) |
| `--verify-p6b2e` | [verify_p6b2e_p6b5a.log](verify_p6b2e_p6b5a.log) | **`[VERIFY-P6B2E] ALL CHECKS PASSED`** (`ALL_30_SERVING_KERNELS_ZERO_FP: 0 FP ops in PTX`) |
| `r1-zero` (`e-f10k.stamped.uor-lut`, `0` steps) | [r1_zero_p6b5a.log](r1_zero_p6b5a.log) | `GPU==CPU parity=0xbee16f5a6dd04a4d`, `disk reload parity=0xbee16f5a6dd04a4d`, `val_nll=2.3175`, `overflow_groups=0` |
| `smoke20_12b_w4096` (`20` steps) | [smoke20_12b_w4096.log](smoke20_12b_w4096.log), [smoke20_peak_vram.log](smoke20_peak_vram.log) | `335,241,216 B`, `PEAK_VRAM_MIB=21418`, `overflow_groups=0`, `VAL 10.7889 -> 10.2285`, `parity=0x9571ee9c3bd65507` |
| `smoke20` `0`-step resume (`--shared-inter 4096`) | [smoke20_r0.log](smoke20_r0.log) | `GPU==CPU parity=0x9571ee9c3bd65507`, `disk reload parity=0x9571ee9c3bd65507`, `val_nll=10.2300` (`+0.0015` vs `10.2285` pre-export), `overflow_groups=0` |
| `smoke20` `contract-ref` + live `WO-04` | [contract_smoke20.log](contract_smoke20.log), [wo04_smoke20.log](wo04_smoke20.log) | `WO04_WICK_ALL_PASS`, `0x9571ee9c3bd65507`, `fullWasm=true`, `loadMs=568.4`, `5/5`, `63.34` vs `3.28 tok/s` (`19.32x`), `2/2` planted defects caught |
| `p6b5a_12b_w4096_4k` `contract-ref` + live `WO-04` | [contract_4k.log](contract_4k.log), [wo04_4k.log](wo04_4k.log) | `WO04_WICK_ALL_PASS`, `0xdbd60e57d964eea1`, `fullWasm=true`, `loadMs=571.7`, `5/5 joint_decode_equal_prefix=true`, `76.15` vs `3.54 tok/s` (`21.52x`), `2/2` planted defects caught |

---

## 3. Controlled 4,000-Step (`8.19M` Fresh `Qwen4` Distilled Tokens) Scaling Comparison

Matched `Tile4-L2` QAT setup on `wick` (`d=2048, ro_dim=2048, vocab=32768`, `S³ L_max=8`, `SU(2)` Lie rotor + `S¹` Kuramoto, `V11-F mode 10`, `2I×2I` MoE, `batch=4 x seq=512 = 2,048 tok/step`, `steps=4000`, `lr=0.001`, `--freeze-embed-readout-steps 100`, `--tile4-l2-scale`, `uord_25m` `alpha=0.5 temp=1.0`, `corpus_p5_clean`). Raw logs: [p6b5a_12b_w4096_4k.log](p6b5a_12b_w4096_4k.log), [p6b5a_4k_peak_vram.log](p6b5a_4k_peak_vram.log), [arm_a_tile4_l2.log](../p6b4-ham2-ab/arm_a_tile4_l2.log).

| Metric | `10b_s3b` (`s_inter=512`, `37.75B`) | **`12b_s3b_w4096` (`s_inter=4096`, `45.30B`)** | Delta |
|---|---:|---:|---:|
| Stage 3B layout | `(3,4,3)@8` | `(4,4,4)@8` | `+2` blocks |
| Checkpoint size | *(Arm A exited before export: missing `--v10-run`)* | `335,507,456 B` (`320.0 MiB`) | — |
| Step-0 `recon_rel_sq_err` | `0.3881` | **`0.3797`** | `-0.0084` |
| `--opt-low-state` VRAM (`4.78x` vs FP32) | `1,505.9 MiB` (vs `7,200.0 MiB`) | `1,807.0 MiB` (vs `8,640.0 MiB`) | `+301.1 MiB` |
| `PEAK_VRAM_MIB` (`batch=4`) | `15,880 MiB` | `21,416 MiB` | `< 24 GB` RTX 4090 |
| Train speed (`4,000` steps) | `11,823 tok/s` (`173.22 ms/step`) | **`7,366 tok/s`** (`278.02 ms/step`, `1,112.1s`) | `0.62x` |
| `overflow_groups` | `0` | **`0`** | tie (`0` NaN) |
| `CSR-SUPERVISED` (`V=32768, topk=8`) | *(no export)* | **`73.24% -> 100.00%`** (`+26.76%`) | — |
| `VAL 0` | `10.7500` (`0.04%`) | `10.7889` (`0.03%`) | `+0.0389` |
| `VAL 500` | `5.8610` (`18.39%`) | **`5.7330`** (`19.03%`) | **`-0.1280` (`+0.64 pp`)** |
| `VAL 1000` | `4.8951` (`24.93%`) | **`4.8700`** (`24.45%`) | **`-0.0251` (`-0.48 pp`)** |
| `VAL 1500` | `4.6628` (`26.66%`) | **`4.6180`** (`27.17%`) | **`-0.0448` (`+0.51 pp`)** |
| `VAL 2000` | `4.5231` (`27.84%`) | **`4.4887`** (`28.04%`) | **`-0.0344` (`+0.20 pp`)** |
| `VAL 2500` | `4.4484` (`28.47%`) | **`4.3985`** (`28.80%`) | **`-0.0499` (`+0.33 pp`)** |
| `VAL 3000` | `4.4011` (`28.91%`) | **`4.3441`** (`29.26%`) | **`-0.0570` (`+0.35 pp`)** |
| `VAL 3500` | `4.3664` (`28.98%`) | **`4.3082`** (`29.61%`) | **`-0.0582` (`+0.63 pp`)** |
| **`VAL 4000`** | `4.3528` (`est_BPB=1.865`, `29.37%`) | **`4.2918`** (`est_BPB=1.839`, **`30.05%`**) | **`-0.0610` (`+0.68 pp`)** |
| `Train 4000` | `2.7476` (`Top1=43.26%`) | **`2.6722`** (`Top1=44.91%`) | **`-0.0754` (`+1.65 pp`)** |

**Key takeaway:** Active trunk capacity was a major real lever. `12b_s3b_w4096` beat `10b_s3b` at **every** evaluated step (`500..4000`), and the validation gap widened monotonically from step `2,000` (`-0.0344`) to step `4,000` (`-0.0610` NLL, `+0.68 pp` Top-1, `100.00%` CSR recall) with `0` overflows and full bit-exact WASM SIMD128 parity. Note that `4,000` steps (`8.19M` tokens) is strictly a scaling proof — raw completions in [contract_4k.log](contract_4k.log) are still early-training quality (e.g., `"The first is a 1900s, the 190s, the 190s..."`, `"def main()\n    if (int): ..."`), so **`P6-B5B`** (`122.88M` fresh `Qwen4` `UORD v1` distilled tokens) runs next.

---

## 4. Artifact SHA-256 Checksums ([sha256_p6b5a.log](sha256_p6b5a.log))
- `690a1b3aa803e7fff16931c4d64a32afdceb1c2f8d2ed34564044898fa289bb8  /mnt/nvme2tb/claude/uor-native/runs/p6b5a-wide-trunk/p6b5a_12b_w4096_4k.uor-lut`
- `b900c14379681149594aab4a6210d9f740dbcdb97a84ac665ddbcafb69011b23  /mnt/nvme2tb/claude/uor-native/runs/p6b5a-wide-trunk/smoke20_12b_w4096.uor-lut`

---

## 5. Independent Audit (`r4-verifier-auditor`)
- **Verdict:** **`PASS WITH NITS`** (zero blockers; every metric, parity hash, delta, and SHA-256 digest verified line-for-line against raw logs; zero `.py` files, zero `src/engine/` edits, Anti-Proxy compliant).
- **Non-blocking nits noted for follow-up:**
  1. `gate1.rs:4245-4247`: `s_inter == 0` guard should reject `0` explicitly (`s_inter < 64 || s_inter > 4096 || s_inter % 64 != 0`).
  2. `gate1.rs:4909-4919`: non-bundle fallback initializes `shared_down.row_scale_q15` to `128` (overwritten by `--init-qwen4-bundle`).
  3. `main.rs:1362`: regular `--resume` requires explicit `--shared-inter 4096` (auto-inferred only on `--rlvr-update`; `v10_resume_shape_diff` protects against mismatch). `P6-B5B` passes `--shared-inter 4096` explicitly.
  4. `wo04_4k.log:4` / `wo04_smoke20.log:4`: pre-existing display quirk prints `wc= ` and `csr=true(topk=0)` though `p6b5a_12b_w4096_4k.log:129` has `csr_readout(cells=256,topk=8)` (parity unaffected).
  5. `trainer_commit=9f7daf5a5a914d38fe7b5f0eed0aca45e06b6fb8` reflects pre-commit `HEAD` with the 3 audited edits applied. `smoke20` used `--freeze-embed-readout-steps 5` vs `4k`'s `100`.

