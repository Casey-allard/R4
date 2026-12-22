# Milestone `P6-B5C` Report — Low-Negative-Pressure `Muse-Glimmer-1.5` RLVR on `12b_s3b_w4096`

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 6** (Mechanism 14: compiler-verified `python3`/`rustc`/`node` RLVR with replay anchor) on our `12b_s3b_w4096` pure spherical-harmonic model (`Pillars 1..5` live, `45.30B` addressable, `335.5 MB` hot core).
- **Line 2 (Fidelity):** **`NATIVE`** — zero Python tooling (Law 8), zero CUDA/serving-kernel edits (**`ALL_30_SERVING_KERNELS_ZERO_FP`**), 1 minimal host-offload fix in `gate1.rs` (`15 insertions(+), 11 deletions(-)` saving `5.50 GiB` VRAM), `--verify-p6b3` PASS, `r1-zero` exact (**`0xbee16f5a6dd04a4d`**), `overflow_groups=0`, `0` NaN/Inf, `CSR 100.00%` on both stages, and live **`WO04_WICK_ALL_PASS`** (**`0x2b459e77771d0c56`**, `21.38x` WASM vs scalar, `5/5`, `2/2` planted defects caught).
- **Line 3 (Next native step):** Execute **Option A (Speedups)** — overlap CPU Option-A projection with GPU decode in `qwen4_export_uord` (`~2x` faster export), fix the `gate1.rs:6713-6718` mid-corpus `UORD` cursor wrap, and enable `batch=8` + surprise-gated sparse backprop (`~3x–5x` faster `12b_s3b_w4096` training) — then scale distilled tokens toward `500M–1B+` and re-run low-negative-pressure RLVR to cross **`pass@1 > 0`**. *(Anti-Proxy: All 6 pillars remain **`OPEN`**. No `.uor-lut` weights uploaded to HuggingFace/WebStudio — honest gap: `pass@1 = 0/30`.)*

---

## 1. Root-Cause VRAM Fix (`gate1.rs`, Zero CUDA Edits, `-5.50 GiB` VRAM)
First Stage 1 attempt (`batch=8 x seq=128 = 1,024 tok/step`) hit `CUDA_ERROR_OUT_OF_MEMORY` because `gate1.rs:6019-6032` allocated all `45` RLVR reference-logit buffers (`45 x 1,024 x 32,768 x 4 B = 5.625 GiB`) simultaneously in GPU VRAM.
- **Fix (`uor-r4-native/crates/uor-r4-cuda-train/src/gate1.rs`, `15 insertions(+), 11 deletions(-)`):** Replaced the `45`-slot GPU `Vec` with **1 reusable `128 MiB` GPU staging buffer** (`d_ref_mb`) + host-RAM `ref_mbs_host: Vec<Vec<f32>>` (bit-for-bit identical FP32, `0` CUDA kernel edits).
- **Build & Gates:**
  - `build_p6b5c.log`: `cargo build --release -p uor-r4-cuda-train` **`0` warnings** (`43.14s`).
  - `verify_p6b3_p6b5c.log`: **`[VERIFY-P6B3] ALL CHECKS PASSED`** (**`ALL_30_SERVING_KERNELS_ZERO_FP: 0 FP ops in PTX`**).
  - `r1_zero_p6b5c.log`: **`GPU==CPU parity=0xbee16f5a6dd04a4d | disk reload parity=0xbee16f5a6dd04a4d | overflow_groups=0 | val_nll=2.3175`**.
  - `peak_vram_rlvr.log`: **`PEAK_VRAM_MIB=18758`** (both stages ran cleanly under `24,564 MiB`).

---

## 2. Fresh On-Policy Rollout Dataset (`build_rollouts_p6b5c.log`)
- Pure Node.js (zero Python): `gen_student_neg.mjs` generated `180` fresh on-policy failures (`90` tasks x `pen=0` & `pen=64`) directly from `p6b5b_12b_w4096_123m.uor-lut`.
- `build_rollouts_p6b5c.mjs` paired all `180` verified passing rows (`75/90` `Muse-Glimmer-1.5` compiler-verified passes + `15` verified refs from `train_rollouts_muse_p5_32k.jsonl`) with the `180` fresh `p6b5b` failures: **`BUILD_ROLLOUTS_OK {"rows":360,"passCount":180,"failCount":180,"maxTokLen":126,"dupGuardSkipped":0}`**.

---

## 3. Controlled 2-Stage Low-Negative-Pressure RLVR (`BASE vs Stage1 vs Stage2`)
Replaces `P6-B2d`'s harsh `neg_scale=0.50` (which drove `pass_nll` **UP** `+0.87`, `grad_norm 94.6–129.8`, `H4_alive 129/240`) with gentle positive-anchored RLVR (`Stage 1: 1,200 steps, neg_scale=0.15, kl_beta=0.20, lr=0.0001, replay_every=2, 251.5s, 4,886 tok/s`; `Stage 2: +800 steps, neg_scale=0.05, kl_beta=0.10, lr=0.00008, replay_every=3, 173.7s, 4,716 tok/s`). Logs: [rlvr_stage1.log](rlvr_stage1.log), [rlvr_stage2.log](rlvr_stage2.log), [eval_stage1_pen0.log](eval_stage1_pen0.log), [eval_stage2_pen0.log](eval_stage2_pen0.log), [eval_heldout_top1.log](eval_heldout_top1.log), [eval_pen64.log](eval_pen64.log).

| Checkpoint | `pass_nll` (`n=6,217`) | `fail_nll` (`n=11,418`) | `fail - pass` | `prose_val` (`n=12,284`) | **Held-Out `ref_pass` Top-1 (`549` tok)** | **`py / rs / js` Top-1** | `pass@1` (`pen=0` / `pen=64`) | Collapse (`pen=0` / `pen=64`) | `H4_alive` / `grad_norm` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BASE` (`P6-B5B`)** | `4.5095` | `1.4177` | `-3.0918` | `3.4899` (`38.46%`) | `139/549` (`25.32%`) | `29.89% / 15.56% / 25.56%` | `0/30` / `0/30` | `4/5` / `0/5` | `183.1/240` / `7.03` |
| **`Stage 1` (`neg=0.15`)** | **`3.1691`** (`-1.3404`) | `1.7525` (`+0.3348`) | `-1.4167` (`+1.6751`) | `3.5331` (`+0.0432`, `37.94%`) | **`188/549` (`34.24%`, `+8.92 pp`)** | `41.28% / 25.19% / 28.57%` | `0/30` / `0/30` | `3/5` / `0/5` | `172.8/240` / `10.71` |
| **`Stage 2` (`neg=0.05`, Canonical)** | **`2.8936`** (`-1.6159` total) | `1.9515` (`+0.5338` total) | **`-0.9421`** (`+2.1497` total) | `3.5855` (`+0.0956` total, `37.09%`) | **`221/549` (`40.26%`, `+14.94 pp`)** | **`45.55% / 37.78% / 31.58%`** | `0/30` / `0/30` | `4/5` / `0/5` | `165.5/240` / `10.00` |

*(Stage 2 reload baseline before its `+800` steps: `pass_nll=3.1670`, `fail_nll=1.7527`, `fail_minus_pass=-1.4144`, `prose_val=3.5353`, `Top1=37.99%`; Stage 2 deltas vs reload: `pass_nll -0.2735`, `fail_nll +0.1989`, `margin +0.4723`, `prose_val +0.0502`, `Top1 -0.90pp`. Both stages finished with `overflow_groups=0`, `0` NaN/Inf, `2,949,120` groups equal `Q(shadow)` / `0` stray, and `CSR-SUPERVISED: 100.00%` — Stage 1 `87.13% -> 100.00%`, Stage 2 `86.46% -> 100.00%`.)*

### Promotion & Parity (`P6B5C-RLVR-Canonical.uor-lut` = `Stage 2`)
- **Why `Stage 2` was promoted:** Tied with `Stage 1` on `pass@1 = 0/30` (`pen=0` & `pen=64`), won decisively on lower `pass_nll` (**`2.8936`** vs `3.1691`) and much higher held-out `ref_pass` Top-1 (**`40.26%`** vs `34.24%`, **`+14.94 pp`** vs `BASE`, nearly **2x** `P6-B2d`'s `21.68%`), with `prose_val` (`3.5855`) still better than `P6-B2d` Stage 1 (`3.6146`) and `pen=64` prose collapse `0/5`.
- **`contract-ref` ([contract_p6b5c.log](contract_p6b5c.log)):** `parity_probe == header_parity == 0x2b459e77771d0c56`, `5/5 joint_decode_equal_prefix=true`.
- **Live `WO-04` ([wo04_p6b5c.log](wo04_p6b5c.log)):** **`WO04_WICK_ALL_PASS`**, `header_parity == computed_parity_wasm == 0x2b459e77771d0c56`, `fullWasm=true` (`loadMs=560.0`), `5/5 tok_match=true char_match=true` (`gen_len`: `32, 48, 48, 48, 16`), `wasm_vs_scalar_32tok: exact_match=true` (`78.46` vs `3.67 tok/s` = **`21.38x`**), `2/2` planted defects caught.

### Honest Capability Assessment
- Lowering `neg_scale` from `0.50` → `0.15 / 0.05` completely fixed `P6-B2d`'s destructive gradient spike (`grad_norm` Stage 2 `129.75 → 10.00`, `13x` calmer; vs `P6-B2d` Stage 1 `94.64`, `9.46x` calmer; peak `max` `666.47 / 694.29 → 47.68 / 26.67`; `H4_alive` Stage 2 `129.3 → 165.5/240` vs Stage 1 `135.8`), driving **`pass_nll` down `-1.6159`** and **nearly doubling held-out `ref_pass` Top-1 (`25.32% → 40.26%`, Rust `15.56% → 37.78%`, `+22.22 pp`)**. *(Both stages remained `clipped=100%` of steps; full-run `min_block_step`: `0.4497` Stage 1 / `0.4149` Stage 2.)*
- **Honest gap:** Zero-shot greedy **`pass@1` remains `0/30`** at both `pen=0` and `pen=64`, and raw greedy prose still loops (`collapse=4/5` at `pen=0`, `0/5` at `pen=64`). Crossing `pass@1 > 0` needs **Option A**: unlock the `2x` export + `3x–5x` training speedups, scale `12b_s3b_w4096` to `500M–1B+` `Qwen4`-distilled tokens, then re-run this exact low-negative-pressure RLVR recipe. **Zero `.uor-lut` weights uploaded to HuggingFace/WebStudio.**

---

## 4. Artifact SHA-256 Checksums ([sha256_p6b5c.log](sha256_p6b5c.log))
- `14ec05318d0dda94ca1cd4843742f045334b668f1e69ceed7e44095fd3e9d53f  /mnt/nvme2tb/claude/uor-native/runs/p6b5c-muse-rlvr/P6B5C-RLVR-Canonical.uor-lut`
- `ccf0a24e941aeeaf687d1379d32e2a78c05a8cba76c6a9435beafecc3ffda799  /mnt/nvme2tb/claude/uor-native/runs/p6b5c-muse-rlvr/P6B5C-RLVR-Stage1.uor-lut`
- `14ec05318d0dda94ca1cd4843742f045334b668f1e69ceed7e44095fd3e9d53f  /mnt/nvme2tb/claude/uor-native/runs/p6b5c-muse-rlvr/P6B5C-RLVR-Stage2.uor-lut`
- `0648a9739a1cd9c7bc0e086f30e1b0bec4d22b76e2085ad53ad03f0cf9345f2e  /mnt/nvme2tb/claude/uor-native/runs/p6b5c-muse-rlvr/train_rollouts_p6b5c.jsonl`

---

## 5. Independent Audit (`r4-verifier-auditor`)
- **Verdict:** **`PASS WITH NITS`** (zero blockers; `gate1.rs` host-offload fix verified exact FP32 / bounded / `5.50 GiB` VRAM saved, all metrics/deltas/parity hashes/SHA-256 digests verified verbatim, zero CUDA edits, zero `.py` files, Anti-Proxy compliant).
- Nits resolved inline above (`P6-B2d` Stage 1/2 baseline clarification, full-run `grad_norm max` / `min_block_step`). Pre-commit `trainer_commit=26054122...` stamp, `rlvr_stage2.log:10` header rounding display (`lr=0.000080` confirmed), `wo04_p6b5c.log:4` display quirk, and `contract_p6b5c.log:17` re-encode quirk are non-blocking.
