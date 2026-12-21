# Milestone `P6-B4` Report — `Ham2` Hopf `2I` vs `Tile4-L2` A/B & `Qwen4` `alpha=0.85` Distillation Probe

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1–6** together (`Z/256Z` 1-bit `bmma` + `INT8` TC, Hopf `2I` `Ham2` `ℤ[φ]` vs `Tile4-L2` `B_4` weight codes, live `S³` 9-class `L_max=8` spherical harmonics + `SU(2)` Lie rotor + `S¹` Kuramoto clock, `V11-F` `O(1)` memory + Stage 3B `R4-on-R4`, `2I×2I` ultra-sparse MoE, `Qwen4-35B-A3B` `UORD v1` teacher logit distillation).
- **Line 2 (Fidelity):** **`NATIVE`** — zero Python tooling (Law 8), zero proxy shortcuts, zero serving-kernel FP edits (**`ALL_30_SERVING_KERNELS_ZERO_FP`**), `0` stack / `0` spills on widened `hopf2i_ham_lowstate_adamw_update_kernel`, `--verify-p2c` / `--verify-p6b3` / `r1-zero` (`0xbee16f5a6dd04a4d`) all exact, and live **`WO04_WICK_ALL_PASS`** (`0x14ad7365076f08f1`, `2/2` planted defects caught).
- **Line 3 (Next native step):** Keep **`Tile4-L2`** as the working default for sustained distillation (`1.125 bpw`, `1.83×` smaller raw weight code than `Ham2`, `+4.1%` faster, `0` overflow, already full WASM SIMD128 verified) and advance directly to **sustained fresh `Qwen4-35B-A3B` `UORD v1` teacher-distilled training** (`100M+` fresh distilled tokens, followed by compiler-verified `Muse-Glimmer-1.5` RLVR) toward coherent English and `pass@1 > 0`. *(Anti-Proxy: Pillar 2 and Hopf `2I` `Ham2` remain **`OPEN`** — this single 4k-step QAT A/B does NOT falsify `Ham2` or Pillar 2. No `.uor-lut` weights uploaded to HuggingFace/WebStudio.)*

---

## 1. Two Standalone Bug Fixes Landed (`d=2048` `Ham2 + moe_2i2i`)
1. **`uor-r4-native/crates/uor-r4-cuda-train/src/gate1.rs:4252-4256`:** Unblocked `--init-qwen4-bundle` for `weight_code == 5` (`hopf2i-ham2`) alongside `weight_code == 7` (`uor-addr-tile4`).
2. **`uor-r4-native/crates/uor-r4-cuda-train/cuda/uor_r4_p13_native.cu:7623-7646`:** Widened `hopf2i_ham_lowstate_adamw_update_kernel` static shared memory from `s_dq[1024]` / `s_m[1024]` (which caused `CUDA_ERROR_ILLEGAL_ADDRESS` at `0x3000` for `K=2048, r=2`!) to `s_dq[4096]` / `s_m[4096]` with `__launch_bounds__(256, 2)` and an explicit `K * r > 4096` guard.
   - `ptxas -v -arch=sm_89` ([ptxas_ham2_fix.log](ptxas_ham2_fix.log)): **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`, `37 registers`, `33792 bytes smem`**.
   - `--verify-p2c` ([verify_p2c_p6b4.log](verify_p2c_p6b4.log)): **`ALL CHECKS PASSED`** (`0 i16/u8 mismatches`, `0` q15 expand mismatches).
   - `--verify-p6b3`: **`[VERIFY-P6B3] ALL CHECKS PASSED`** ([verify_p6b3_p6b4.log](../p6b4-distill-25m/verify_p6b3_p6b4.log), **`ALL_30_SERVING_KERNELS_ZERO_FP`**).
   - `r1-zero`: **`0xbee16f5a6dd04a4d`** exact ([r1_zero_p6b4.log](../p6b4-distill-25m/r1_zero_p6b4.log), `val_nll=6.9549`, `overflow_groups=0`).

---

## 2. `P6-B4-AB` — Controlled 4,000-Step (`8.19M` Fresh `Qwen4` Distilled Tokens) A/B

Both arms ran sequentially on `wick` with identical `10b_s3b` (`d=2048, ro_dim=2048`, `S³ L_max=8`, `SU(2)` Lie rotor + `S¹` Kuramoto, `V11-F mode 10`, `2I×2I` MoE, Stage 3B `(3,4,3)@8`), identical `Qwen4` FWHT bundle, identical `uord_25m` teacher logits (`alpha=0.5, temp=1.0`), `corpus_p5_clean`, `batch=4 × seq=512 = 2,048 tok/step`, `steps=4000`, `lr=0.001`, `--freeze-embed-readout-steps 100`. Logs: [arm_a_tile4_l2.log](arm_a_tile4_l2.log), [arm_b_ham2_hopf.log](arm_b_ham2_hopf.log), [smoke20_ham2.log](smoke20_ham2.log).

| Metric | Arm A: `Tile4-L2` (`1.125 bpw` / `0.0187` eff) | Arm B: `Ham2` Hopf `2I` (`2.0625 bpw`) | Winner |
|---|---:|---:|---|
| Step-0 `recon_rel_sq_err` | `0.3881` | **`0.0570`** (`6.8×` lower) | `Ham2` |
| Final `[BAKEOFF-RECON]` | *(exited at export: missing `--v10-run`)* | `0.0567–0.0568` | `Ham2` |
| `--opt-low-state` VRAM | `1,505.9 MiB` | **`759.7 MiB`** (`-49.6%`) | `Ham2` |
| `PEAK_VRAM_MIB` (`batch=4`) | `15,880 MiB` | **`15,718 MiB`** | `Ham2` |
| Train speed (`batch=4`) | **`11,823 tok/s`** (`173.22 ms/step`) | `11,362 tok/s` (`180.25 ms/step`) | **`Tile4-L2` (`+4.1%`)** |
| `VAL 0` | `10.7500` (`0.04%`) | `10.7528` (`0.05%`) | tie |
| `VAL 500` | `5.8610` (`18.39%`) | **`5.8271`** (`18.39%`) | `Ham2` (`-0.0339`) |
| `VAL 1000` | `4.8951` (`24.93%`) | **`4.8721`** (`24.89%`) | `Ham2` (`-0.0230`) |
| `VAL 1500` | `4.6628` (`26.66%`) | **`4.6526`** (`26.63%`) | `Ham2` (`-0.0102`) |
| `VAL 2000` | `4.5231` (`27.84%`) | **`4.5215`** (`27.51%`) | `Ham2` (`-0.0016`) |
| `VAL 2500` | `4.4484` (`28.47%`) | **`4.4465`** (`28.34%`) | `Ham2` (`-0.0019`) |
| `VAL 3000` | **`4.4011`** (`28.91%`) | `4.4153` (`28.44%`) | **`Tile4-L2` (`-0.0142`)** |
| `VAL 3500` | **`4.3664`** (`28.98%`) | `4.3754` (`28.51%`) | **`Tile4-L2` (`-0.0090`)** |
| **`VAL 4000`** | **`4.3528`** (`est_BPB=1.865`, **`29.37%`**) | `4.3596` (`est_BPB=1.868`, `29.05%`) | **`Tile4-L2` (`-0.0068`, `+0.32 pp`)** |
| `Train 4000` | **`2.7476`** (`Top1=43.26%`) | `2.7775` (`Top1=41.62%`) | **`Tile4-L2` (`-0.0299`)** |
| `H4_alive` / `route_entropy` | **`193.7/240` / `0.8635`** | `188.4/240` / `0.8524` | **`Tile4-L2`** |
| `grad_norm mean / max` | **`8.1444 / 29.6241`** | `11.4637 / 37.7770` | **`Tile4-L2`** |
| `overflow_groups` | **`0`** | `6` (within steps `0..20`; `0` additional in steps `20..4000`) | **`Tile4-L2`** |

**Conclusion (`P6-B4-AB`):** `Ham2`'s `6.8×` lower step-0 quantization error gave it an early lead (`-0.0339` at step 500), but with learned `B_4` codebooks and Q15 shadow QAT, **`Tile4-L2` (`1.125 bpw`, `1.83×` smaller raw weight code, `+4.1%` faster, `0` overflow, already full WASM SIMD128 verified) caught and passed `Ham2` from step 3,000 onward.** This selects `Tile4-L2` strictly as the working default for this QAT stack — Hopf `2I` `Ham2` and Pillar 2 remain **`OPEN`** (not falsified by a single 4k-step A/B). *(Note: Arm A completed all 4,000 steps and `[V10-PLANES]`/`[V10-V2]` with `0` mismatches, then exited at final `export_v10` only because `--v10-run` was omitted.)*

---

## 3. `P6-B4-Distill25M` — Strong `Qwen4` Distillation Probe (`alpha=0.85`, `Tile4-L2`)

Resumed from `p6b2c_b_10b_s3b_650m.uor-lut` (`steps=176,000`) on `uord_25m` (`24.58M` tokens, `cursor 0..24.58M` — the same 3.7% slice `p6b2b` previously saw), `batch=4 × seq=512`, `steps=12,000` (`2,114.3s`, **`11,624 tok/s`**, `PEAK_VRAM_MIB=15,880`, **`overflow_groups=0`**, `0` NaN). Logs: [p6b4_distill_25m.log](../p6b4-distill-25m/p6b4_distill_25m.log), [contract_p6b4_distill25m.log](../p6b4-distill-25m/contract_p6b4_distill25m.log), [wo04_p6b4_distill25m.log](../p6b4-distill-25m/wo04_p6b4_distill25m.log), [live_eval_p6b4.log](../p6b4-distill-25m/live_eval_p6b4.log).

- **Hard-CE `VAL` curve (`n=13,156`):** `3.2676` (`40.76%`) → `3.3578` (2k) → `3.3664` (4k) → `3.3671` (6k) → `3.3550` (8k) → `3.3546` (10k) → **`3.3538`** (`est_BPB=1.437`, `Serve_Top1=39.13%` at 12k). `train NLL` moved `3.1509 → 3.9415` under `alpha=0.85` KL against `Qwen4`.
- **CSR:** `77.27% → 99.80%` (`+22.53%`).
- **End-to-end parity (`p6b4_distill_25m.uor-lut`, `268,050,432 B`):**
  - `contract-ref`: `parity_probe == header_parity == 0x14ad7365076f08f1`, `5/5 joint_decode_equal_prefix=true`.
  - Live `WO-04`: **`WO04_WICK_ALL_PASS`**, `header_parity == computed_parity_wasm == 0x14ad7365076f08f1`, `fullWasm=true` (`loadMs=491.6`), `5/5 tok_match=true char_match=true`, `wasm_vs_scalar_32tok: exact_match=true` (`165.03` vs `5.81 tok/s` = `28.43×`), `2/2` planted defects caught.
- **Qualitative before/after vs raw-CE `p6b2c_b` & honest coding gap:**
  - `Write a Python function add(a, b)` (`pen=0`): `p6b4` emitted a valid Python fence, `def is_valid_email(a, b):`, and a docstring (`"```python\ndef is_valid_email(a, b):\n    \"\"\"\n    Returns a dictionary..."`, wrong function name & repetitive body) vs `p6b2c_b` `[NATIVE code_py]` (`eval_native_template_650m.log:4`): `"```python\ndef add(a, a,b, b):\n    a,b,c,d,d,d,d,d,d,d..."`.
  - `What is the capital of France?`:
    - `pen=0`: `p6b4` stayed repetitive (`"The first **The Fibon is a **The Fibon is a ..."`) vs `p6b2c_b` (`eval_native_template_650m.log:1`): `"The main function is **The **Russian** is **Rose**. It is **Rose**..."`.
    - `pen=64`: `p6b4` stayed on topic (`"The first **Cultation of the French and France, which is a **Danest region in Europe."`) vs `p6b2c_b` (`p6b2d-muse-rlvr/eval_pen64.log:3`): `"\nThe most important is the first to be the second in 1980, which is a major problem..."`.
  - **Honest gap:** 30-task held-out coding **`pass@1 = 0/30`** at both `pen=0` and `pen=64`, and `p6b4` still has factual/syntactic hallucination and loops at `pen=0`. Zero `.uor-lut` weights uploaded to HuggingFace/WebStudio.

### Artifact SHA-256 Checksums ([sha256_p6b4.log](../p6b4-distill-25m/sha256_p6b4.log))
```text
2ad644dbf9c9d18c4a93630a5d489ca7d1a5547051b49ee0c946a31ab0c58f64  /mnt/nvme2tb/claude/uor-native/runs/p6b4-distill-25m/p6b4_distill_25m.uor-lut
b071947942ec1368e682780ef96b9bd27bc63bfda289e8f90fb218d48f88f878  /mnt/nvme2tb/claude/uor-native/runs/p6b4-distill-25m/p6b4_distill_25m.step6000.uor-lut
36919dbece4ce18e72415d8c67c47a6c21de49d9082de448b0cebc636a2bf517  /mnt/nvme2tb/claude/uor-native/runs/p6b4-distill-25m/p6b4_distill_25m.step12000.uor-lut
```
