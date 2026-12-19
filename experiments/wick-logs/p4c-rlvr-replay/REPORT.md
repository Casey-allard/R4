# Milestone `P4-C` Report — Replay-Anchored Multi-Language Compiler-Verified RLVR (`32,768`-Vocab)

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 6** (multi-language compiler-verified GRPO RLVR via real `python3`, `rustc --edition 2021`, and `node` execution + general-text replay anchoring + clean replay-only supervised `256`-cell CSR readout).
- **Line 2 (Fidelity):** **`NATIVE`** — real `32,768`-vocab All-5-Pillars checkpoint (`P4B-All5-32K-MTP4-CSR.uor-lut`), real `120`-task suite (`90` train = `360` rollouts, `30` strictly held-out, zero overlap), real `corpus32k` CE replay, real compiler execution, and live `WO-04` `GPU == CPU == Disk == Browser WASM SIMD128` parity.
- **Line 3 (Next native step):** **`P4-D`** — `45`-domain `509.61B` `UORT v2` OPFS bank (`1.11 GiB`), WASM SIMD128 `1W` & `W=4/8/16` throughput benchmarks, `verify_lane2.sh`, WebStudio integration, and live GitHub Pages QA.

---

## 1. Root-Cause Fixes in Trainer (`uor-r4-cuda-train/src/{main.rs,gate1.rs}`, 0 CUDA Kernel Changes)

1. **Replay & Negative-Advantage Controls:** Added `--rlvr-replay-data <dir>`, `--rlvr-replay-every <N>`, `--rlvr-neg-scale <f32>` (host-side scaling for `adv < 0`), plus held-out pre/post prose Val checks (`[RLVR-PROSE-VAL-BEFORE/AFTER]`).
2. **Step-1 Ternary `row_scale` Cliff on Resume (`gate1.rs`):** `bitplane_to_shadow_f32` initialized non-zeros to `±(row_scale_q15/512)`, causing `adamw_ste_commit_2bit_kernel`'s `gamma = mean(|shadow|)` to slash every ternary row scale by `30–50%` on step 1 of any `--resume` / `--rlvr-update`. Added `bitplane_to_shadow_f32_resume(mat, max_row_scale)` (`nz_val = min(sc * cols / nnz, max_w)`) used ONLY when `resume_path.is_some()` (fresh init untouched; `r1-zero` stays bit-exact `0xbee16f5a6dd04a4d`). This slashed prose Val regression by **`10×+`** (`+0.5057` in `R1` → `+0.0501` in `R2` → `-0.0049` in Stage 1!).
3. **Codebook LR Spike in Short RLVR (`main.rs`):** Set `uor_addr4_cb_lr_mult = 1.0`, `uor_addr4_cb_wd = 0.01` inside `--rlvr-update` (preventing `24×` LR shock to the 32 shared `4×4` `tile4` codebook tiles on cold AdamW moments).
4. **Replay-Only Supervised CSR Sampling (`gate1.rs`):** Restricted `csr_samp_i8`/`csr_samp_tgts` collection during `--rlvr-update` to replay steps (`rlvr_plan.is_none() || is_replay_step`), because `rlvr_adv_readout_bwd_kernel` does not update `d_pred_tok`. Restored `CSR-SUPERVISED` recall from `86.23%` (`R3`) to **`99.34%`** (Stage 1) / **`99.41%`** (Stage 2).

### Regression Gates Verified on `wick`
- `uor-r4-core`: `137 passed; 0 failed` (`0` warnings on `uor-r4-cuda-train` release build).
- `--verify-p3c` (`verify_p3c.log`): **`[VERIFY-P3C] ALL CHECKS PASSED`** — `ALL_24_SERVING_KERNELS_ZERO_FP` (0 FP ops in serving PTX), `RLVR-FD rel_l2 <= 5.651e-8`, `MTP-EXACT` `0` mismatches, `CSR-SUPERVISED` `0.0% → 100.0%`.
- `r1-zero` (`r1-zero.log`): **`PASS`** — `parity=0xbee16f5a6dd04a4d`, `val_nll=2.3175`, `overflow_groups=0`, `0` deq mismatches (blocks `0` and `11`), `trainer_commit=d11ab04d5f1c950efa0631e3f59d9ca9a177f649`.

---

## 2. Canonical Suite & Progression (`120` Tasks: `90` Train / `30` Strictly Held-Out, Zero Overlap)

- Built with `tasks_p4c.py` + `run_p4c_rlvr_suite.py` (`python3`, `rustc --edition 2021`, `node`).
- `train_rollouts_32k.jsonl`: `360` rollouts (`187` pass, `173` fail), `sha256=cf60057b7c037fb9a2c01c0178b86d7091d70330f5b683a2727a0b1071a80a94`.
- `heldout_tasks_32k.jsonl`: `30` strictly disjoint held-out tasks (`10` Python, `10` Rust, `10` Node.js), `sha256=62727ad21c31cff4936a92cd3b92439b246858d405a22bdcff362c7de8ccd685`.

| Run | Fix / Config | Steps | `pass_nll` (Δ vs base) | `fail_minus_pass` (Δ vs base) | Held-out `prose_val` (Δ vs `P4B` `4.6087`) | `CSR` Recall | Held-out `ref_pass` Top-1 (`pass-fail`) | `pass@1` | Single-char `*` loop |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `P4B-Base` | pre-RLVR | `8,000` | `4.5356` | `-0.1901` | `4.6087` | `94.56%→99.58%` | `12.57%` (`-3.15 pp`) | `0/30` | None (`rep=2`) |
| `R1` (ablation) | pre-fix, `kl=0.25 lr=8e-5 neg=0.30 rep=2` | `+120` | `4.8845` (`+0.3489`) | `-0.2739` (`-0.0837`) | `5.1144` (`+0.5057`) | `90.50%` | — | `0/30` | None (`rep<=3`) |
| `R2` (ablation) | shadow+cb4 fix, `kl=0.25 lr=1e-4 neg=0.25 rep=3` | `+160` | `4.5505` (`+0.0149`) | `-0.2468` (`-0.0566`) | `4.6588` (`+0.0501`) | `99.68%` | — | `0/30` | None (`rep<=2`) |
| `R3` (ablation) | shadow+cb4 fix, `kl=0.20 lr=1e-4 neg=0.75 rep=2` | `+280` | `4.4443` (`-0.0912`) | `-0.1121` (`+0.0780`) | `4.6388` (`+0.0301`) | `86.23%` | — | `0/30` | None (`rep<=2`) |
| **`P4C-RLVR-Replay-32K` (Canonical, Stage 1)** | **all fixes, `kl=0.20 lr=1e-4 neg=0.50 rep=2`** | **`+1,200`** | **`3.7757` (`-0.7599`)** | **`+0.0482` (`+0.2384`)** | **`4.6038` (`-0.0049`)** | **`99.34%`** | **`25.52%` (`+0.04 pp`)** | **`0/30`** | **None (`rep<=2`)** |
| `P4C-Stage2-Ablation-32K` (Stage 2, `π_ref=S1`) | `kl=0.20 lr=1e-4 neg=0.20 rep=4` | `+1,000` | `3.2525` (`-1.2831`) | `+0.1306` (`+0.3207`) | `4.6326` (`+0.0239`) | `99.41%` | `32.27%` (`-2.64 pp`) | `0/30` | None (`rep<=2`) |

### Why Stage 1 Is Canonical (`P4C-RLVR-Replay-32K.uor-lut`)
- **`pass_nll` strictly drops** by **`-0.7599`** (`4.5356 → 3.7757`).
- **`fail_minus_pass` NLL margin strictly widens** by **`+0.2384`** (`-0.1901 → +0.0482`, flipping from negative to positive!).
- **Held-out `RLVR-PROSE-VAL` strictly IMPROVES** by **`-0.0049`** (`4.6087 → 4.6038`, well inside `<= +0.02` tolerance).
- **Strictly held-out 30-task `ref_pass` token Top-1 DOUBLES (`2.03×`):** **`12.57% (67/533) → 25.52% (136/533)` (`+12.95 pp`)**, and held-out `pass - fail` Top-1 margin flips **`-3.15 pp → +0.04 pp` (`+3.19 pp`)** (`eval_heldout_top1.log`).
- Stage 2 ablation pushed `pass_nll` further to `3.2525` (`-1.2831` vs `P4B`), `ref_pass` Top-1 to `32.27%` (`172/533`), and broke **`9/10` held-out Rust prompts** out of markdown fences into real Rust syntax (`let mut s=0; for x in ...`), at the cost of `prose_val +0.0239` vs `P4B` (`+0.0292` vs Stage 1's `4.6034`, slightly past `+0.02`), two near-empty early newlines (`".\n"`, `"\n"`), and held-out `pass - fail` Top-1 slipping back to `-2.64 pp`. *(Note: `eval_stage2.log` records the filename prior to rename to `P4C-Stage2-Ablation-32K.uor-lut`, matching `parity=0xb581e968b97b8142`.)*

### Honest Gap Disclosure (No Metric Gaming)
- **Zero-shot greedy `pass@1`:** Remained **`0/30`** on both Stage 1 and Stage 2 under strict `eval_pass1_live.mjs` (raw greedy, no repetition penalty). At `ref_pass` Top-1 `25.52%–32.27%`, exact multi-token zero-shot synthesis across ~10+ consecutive tokens has probability ~`0.32^10`, and `P4B-All5-32K` (`67 MB`, `12` blocks, `8k` steps, `77.82%` `gemma4` chat markdown) still prefers ```` ```\n ```` or `<|thought>\n` on bare prompts. Reaching non-zero greedy `pass@1` requires Phase-5 multi-billion-token code-heavy pretraining + larger capacity, not small-checkpoint post-training.
- **Non-code repetition check:** Zero single-char `*` repetition collapse (`max_repeat_run <= 2` on all 5 prompts in both Stage 1 and Stage 2), though short phrase/bigram loops lowered `unique_bigram_ratio` (`0.064–0.170` in Stage 1, triggering `collapse=5/5` under the strict `bi < 0.25` threshold vs `2/5` on `P4B`).

---

## 3. Live `WO-04` (`GPU == CPU == Disk == Browser WASM SIMD128`, `wo04-p4c-wick.log`)

- **Model:** `P4C-RLVR-Replay-32K.uor-lut` (`67,166,208 B`, `sha256=4a892eb2decd07fc37c441f1a45d7f4f04c2f20332f80dc94ee94477bca8b8e8`, `parity=0xea4a7de89e2582da`, `trainer_commit=d11ab04d5f1c950efa0631e3f59d9ca9a177f649`, `overflow_groups=0`, `0` deq mismatches).
- `header_parity=0xea4a7de89e2582da == computed_parity_wasm=0xea4a7de89e2582da` (`match=true`, `wasm_tok_s=481`, `2079 us/tok`).
- `wo04_contract: passed=true v2ParityOk=true trained=true contractMs=1530.0` — **`5/5` prompts PASS** (`tok_match=true char_match=true`).
- `wasm_vs_scalar_32tok: exact_match=true` (`65.05ms` = **`491.90 tok/s`** vs `3243.51ms` = `9.87 tok/s`, **`49.86×`** speedup).
- `speculative_vs_autoregressive_64tok: exact_match=true accepted=26 total_drafted=44 heads=3` (`59.1%` draft acceptance!).
- **Planted Defects (`2/2` caught):**
  - `A` (`mtp.num_heads@40522892`): `caught=true` (`parse_error:mtp trailer length mismatch: got 99856, expected 66576`).
  - `B` (`token_id+1`): `caught=true` (`Greedy token ID mismatch for prompt "The quick brown fox"`).
- Final sentinel: **`WO04_WICK_ALL_PASS`**.

*(Note: `contract_p4c.log` reproduces the exact same benign `BpeFastEncoder::encode_greedy` Ukrainian `val slice` note audited in `P4-B`: `first_diff=Some(51)`, zero bug in `tokenizer32k.json`.)*

---

## 4. Artifact & Log Checksums
- `P4C-RLVR-Replay-32K.uor-lut` (Stage 1 canonical): `4a892eb2decd07fc37c441f1a45d7f4f04c2f20332f80dc94ee94477bca8b8e8`
- `P4C-Stage2-Ablation-32K.uor-lut` (Stage 2 ablation): `d30d73126df61a8992525c6988772c3928cc6bf64cd15a1fce132525176ba35d`
- `train_rollouts_32k.jsonl`: `cf60057b7c037fb9a2c01c0178b86d7091d70330f5b683a2727a0b1071a80a94`
- `heldout_tasks_32k.jsonl`: `62727ad21c31cff4936a92cd3b92439b246858d405a22bdcff362c7de8ccd685`
- `contract_p4c.log`: `6a8d1b2a017ca12e90c83f809aa987f58f91bef2bec9c3a0b72d26a50541e86b`
- `eval_final.log`: `2afd0c168191725021ffcc429a64b61fdb668d8d9002e412a2e8aab7c61caaf0`
- `eval_heldout_top1.log`: `cb88cfd328b1d0b9882792c791c4d7663e9349dbff5848d70e00d391fff94a60`
- `eval_pre_rlvr.log`: `9855360626e5dc453397110dd220309200f086b8fb97056a034c3f605b12e4a2`
- `eval_r1.log`: `82ea0fcddbafee2f73edfb1df77914a79ee4ad88cd757d4877e0a78755f85334`
- `eval_r2.log`: `02cea298ace29c6885fc4db1d4c13c16ed045be93cb6811c8d2afe93c0b9974f`
- `eval_r3.log`: `2143ce588eee62094310b568e6bbb37613632caa12db46f6b3227af74c480985`
- `eval_stage2.log`: `6ef26c0c85a57b57f4c1092d076da3ef2a826e15dc5cf00fccd58cb752a92632`
- `r1-zero.log`: `5a762376d00d6857479ce5fc4cbae5c106b10b98537d56fc8c3b05a9e1944afb`
- `rlvr_r1.log`: `f21b5981fd8b5aabeb3f9c0744b2cfecd1e3c668e46e1a023cc3db267d8b798d`
- `rlvr_r2.log`: `f042b111bd1f5ea1894d3a5a1d8affbde90ea6205234124f297bfe8468d6010b`
- `rlvr_r3.log`: `8193b3f0146d9c83a69ec436f4f7b394f355dd02e4d52b568503a6ba83f080af`
- `rlvr_stage1.log`: `223a27e003120e5c624f4deb2ed0e51922d64cef0910fd2d8a81254c47bb9e0a`
- `rlvr_stage2.log`: `3ea1541fe03917d0c4a69b4ce7546827101c99640d49e978c52228f1d2064066`
- `verify_p3c.log`: `d8f0fc1f30ab069217a0a84d903ff5c04b35275f7b3222d84d7836bdf17c0085`
- `wo04-p4c-wick.log`: `93265443a07b029147017d51daf0515e78d9491d7be9aa76573e044769253d0b`
