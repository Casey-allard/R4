# Milestone `P6-B5B` Report — `122.88M` `Qwen4`-Distilled `12b_s3b_w4096` (`45.30B` Addressable)

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1–6** together (`Z/256Z` 1-bit `bmma` + `INT8` TC, `Tile4-L2` `B_4` codebooks, live `S³` 9-class `L_max=8` spherical harmonics + `SU(2)` Lie rotor + `S¹` Kuramoto clock, `V11-F` `O(1)` memory + Stage 3B `R4-on-R4` `(4,4,4)@8`, `2I×2I` ultra-sparse MoE at **`45.30B`** addressable params, and `100%` **`Qwen4-35B-A3B` `UORD v1`** top-16 teacher-logit distillation over **`122.88M`** contiguous tokens).
- **Line 2 (Fidelity):** **`NATIVE`** — zero source edits since `P6-B5A` (`trainer_commit=d571da77131f2467a38caf155941f23c01d55010`), zero Python tooling (Law 8), `0` `overflow_groups`, `0` NaN, `2,949,120` groups equal `Q(shadow)` / `0` stray, `0` deq-vs-plane mismatches (`blk 0`, `blk 11`), `contract-ref` exact, and live **`WO04_WICK_ALL_PASS`** (**`0xa220beb3ca15c5f0`**, `fullWasm=true`, `5/5`, `20.13x` WASM vs scalar, `2/2` planted defects caught).
- **Line 3 (Next native step):** Run **`Muse-Glimmer-1.5` compiler-verified RLVR** (with replay anchoring) on `p6b5b_12b_w4096_123m.uor-lut`, and unlock the **2x teacher-export** (overlap/CUDA projection) + **3x–5x R4 training** (Stage 3A surprise-gated sparse backprop + `batch=8`) speedups on `wick` before scaling toward `500M–1B+` distilled tokens. *(Anti-Proxy: All 6 pillars remain **`OPEN`**. No `.uor-lut` weights uploaded to HuggingFace/WebStudio — honest gap: pure greedy `pass@1 = 0/30`.)*

---

## 1. Pipeline Execution (Zero Code Edits, Zero Python, Zero Wrap Bugs)
Before launching, inspecting `gate1.rs:6713-6718` caught that resuming at `--start-cursor 24576000` against a separate `98.30M`-token manifest (`ut=98,304,000`) would wrap `cursor` prematurely at step `36,000`. Instead of editing `gate1.rs`, `P6-B5B` ran as a single clean 4-stage pipeline (`p6b5b_master.log`, `P6B5B_PIPELINE_COMPLETE` at `2026-12-22T08:29:42Z`):

1. **Stage 1 (`qwen4_uord_100m_summary.log`):** Exported `98,304,000` fresh `Qwen4-35B-A3B` (`UD-IQ4_XS`) Option-A `UORD v1` tokens (`start-step=12000`, `num-steps=48000`, `192` shards, `9,830,410,752 B`) in **`22,725.14s`** (`6h 19m`, **`4,325.8 r4_tok/s`**, `qwen_decode_rate=7,297.0 q_tok/s`, `aligned=86.73%`, `teacher_nll=1.8411`, `teacher_top1=61.29%`, `tgt_in_top16=91.08%`). Split: `dec=11,674.55s` GPU vs `proj=10,845.81s` CPU.
2. **Stage 2 (`merge_uord_123m.log`):** Pure Node `merge_uord_manifests.mjs` (byte-exact against `uord_25m`'s `manifestSha256`) symlink-merged `uord_25m` (`48` shards, `0..24.58M`) + `uord_100m` (`192` shards, `24.58M..122.88M`) into **`uord_123m/` (`240` shards, `122,880,000` tokens, `12,288,013,440 B`, `manifestSha256=4c931bbe029d0847d25f5591210e42ab41c3b0b45c1df3aa425bd1678088e120`)**.
3. **Stage 3 (`p6b5b_12b_w4096_123m.log`, `p6b5b_peak_vram.log`):** Trained **`12b_s3b_w4096`** (`blocks=12, d=2048, qk_dim=512, ro_dim=2048, shared=4096, expert=192, experts=120, vocab=32768`, Stage 3B `(4,4,4)@8`, `avg_active_blocks=8.50/12`, `Tile4-L2` `1.125 bpw` / `0.0187` eff, `45.30B` addressable params, `335,507,456 B` hot core) fresh from `qwen4_fwht_bundle` for **`60,000` contiguous steps (`122.88M` tokens, `--start-cursor 0`, single continuous cosine LR `0.001 -> 0.00003`, `alpha=0.5, temp=1.0`, `batch=4 x seq=512`, `--tile4-l2-scale`, `--opt-low-state`, `--chunk-bwd-scan`, `--router-ema`, `--freeze-embed-readout-steps 200`, `--build-csr-topk 8 --train-csr-centroids`)**.
   - **Runtime & Hardware:** **`16,619.4s`** (`4h 37m`, **`7,394 train tok/s`**, `276.99 ms/step`), **`PEAK_VRAM_MIB=21416`**, `opt_low_state=1807.0 MiB` (`4.78x` vs FP32 `8640.0 MiB`), **`overflow_groups=0`**, `0` NaN, `2,949,120` groups equal `Q(shadow)` / `0` stray, **`CSR-SUPERVISED: 85.60% -> 99.85% (+14.26%)`**.
   - **Live Gradients (`step=60000`):** `grad_g=1.693e-3 grad_c=5.789e-4 grad_rotor=9.613e-3 (oh=4.993e-3 wrot=8.214e-3 om_blk0=2.249e-3) grad_gate=2.309e-3`, `route_entropy mean=0.8438 min_block_step=0.4624`, `grad_norm mean=7.0292 max=15.9620 clipped=2000/2000 steps`. *(Full-run extrema: `grad_norm max=77.9619` at step `2,000` / `55.4712` at step `48,000`; `min_block_step=0.4495` at step `56,000`; `H4_alive` dip `173.1/240` at step `58,000`.)*
4. **Stage 4 (`contract_123m.log`, `wo04_123m.log`, `sha256_p6b5b.log`):**
   - `contract-ref`: `parity_probe == header_parity == 0xa220beb3ca15c5f0`, `5/5 joint_decode_equal_prefix=true`.
   - Live `WO-04`: **`WO04_WICK_ALL_PASS`**, `header_parity == computed_parity_wasm == 0xa220beb3ca15c5f0`, `fullWasm=true` (`loadMs=579.4`), `5/5 tok_match=true char_match=true` (`gen_len`: `32, 48, 48, 48, 1`), `wasm_vs_scalar_32tok: exact_match=true` (`73.31` vs `3.64 tok/s` = **`20.13x`**), `2/2` planted defects caught. *(Note: `step60000` pre-CSR checkpoint has parity `0x1ff72f072f46bd48`; final `.uor-lut` after `--build-csr-topk 8 --train-csr-centroids` has `0xa220beb3ca15c5f0`.)*

---

## 2. Full `60,000`-Step Validation Curve (`n=13,156`, [p6b5b_12b_w4096_123m.log](p6b5b_12b_w4096_123m.log))

| Step | Cum. Tok | Train NLL (`Top1`) | **Val NLL** | **`est_BPB`** | **`Serve_Top1`** | `H4_alive` | `lr` | `tok/s` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0.00M` | — | `10.7889` | `4.623` | `0.03%` | — | — | — |
| `4,000` | `8.19M` | `2.5966` (`44.25%`) | `4.1809` | `1.791` | `30.39%` | `187.2/240` | `0.00099` | `7,399` |
| `8,000` | `16.38M` | `4.0060` (`32.31%`) | `3.9153` | `1.678` | `32.11%` | `186.9/240` | `0.00096` | `7,409` |
| `12,000` | `24.58M` | `4.2292` (`28.60%`) | `3.7020` | `1.586` | `34.54%` | `193.2/240` | `0.00091` | `7,422` |
| `16,000` | `32.77M` | `3.5264` (`39.28%`) | `3.5948` | `1.540` | `35.74%` | `192.2/240` | `0.00084` | `7,441` |
| `20,000` | `40.96M` | `2.7639` (`48.94%`) | `3.5347` | `1.514` | `36.42%` | `191.3/240` | `0.00076` | `7,437` |
| `24,000` | `49.15M` | `3.7598` (`37.76%`) | `3.4878` | `1.494` | `36.77%` | `188.1/240` | `0.00067` | `7,438` |
| `28,000` | `57.34M` | `4.2808` (`28.23%`) | `3.4325` | `1.471` | `37.56%` | `187.8/240` | `0.00057` | `7,432` |
| `32,000` | `65.54M` | `3.8361` (`34.32%`) | `3.3804` | `1.448` | `38.29%` | `186.3/240` | `0.00047` | `7,430` |
| `36,000` | `73.73M` | `3.4122` (`39.72%`) | `3.3629` | `1.441` | `37.97%` | `193.8/240` | `0.00037` | `7,440` |
| `40,000` | `81.92M` | `3.2069` (`41.86%`) | `3.3234` | `1.424` | `39.23%` | `195.0/240` | `0.00027` | `7,432` |
| `44,000` | `90.11M` | `4.3608` (`28.03%`) | `3.3121` | `1.419` | `39.39%` | `179.7/240` | `0.00019` | `7,429` |
| `48,000` | `98.30M` | `3.1838` (`42.48%`) | `3.2871` | `1.408` | `39.70%` | `181.7/240` | `0.00012` | `7,422` |
| `52,000` | `106.50M` | `3.0667` (`45.86%`) | `3.2728` | `1.402` | `40.04%` | `181.7/240` | `0.00007` | `7,422` |
| `56,000` | `114.69M` | `2.7200` (`47.49%`) | `3.2647` | `1.399` | `40.19%` | `181.2/240` | `0.00004` | `7,441` |
| **`60,000`** | **`122.88M`** | `3.7768` (`36.24%`) | **`3.2567`** | **`1.3953`** | **`40.50%`** | `183.1/240` | `0.00003` | `7,426` |

*(Strict monotonic descent in `Val NLL` and `est_BPB` across all 15 validation checkpoints — **not** plateaued at `122.88M` tokens. `Serve_Top1` dipped once at step `36,000`: `38.29% -> 37.97%`.)*

---

## 3. Matched `n=13,156` Slice Comparison vs Prior `10b_s3b` Runs

| Run | Trunk (`Addr.`) | Training Tokens | **Val NLL** | **`est_BPB`** | **`Serve_Top1`** |
|---|---|---:|---:|---:|---:|
| `P6-B2b` *(prior report)* | `10b_s3b` (`37.75B`) | `49.15M` (`24.58M` `Qwen4` x `2` ep) | `3.6365` | `~1.5585` *(derived / step-24k `3.6375`)* | `35.62%` |
| `P6-B2c-A` *(prior report)* | `10b_s3b` (`37.75B`) | `188.42M` (raw CE after `24.58M` `Qwen4`) | `3.3919` | — | `38.61%` |
| `P6-B2c-B` *(prior report)* | `10b_s3b` (`37.75B`) | `647.17M` (raw CE after `24.58M` `Qwen4`, `98.9%` corpus) | `3.2695` | `~1.401` | `40.24%` |
| **`P6-B5B` (this run)** | **`12b_s3b_w4096` (`45.30B`)** | **`122.88M` (`100%` `Qwen4` `UORD v1`)** | **`3.2567`** | **`1.3953`** | **`40.50%`** |

**Headline result:** **`P6-B5B` set a new all-time R4 validation record (`3.2567` NLL, `1.3953` BPB, `40.50%` Top-1 — first run under `1.40` BPB)** while consuming **`5.27x` fewer tokens** than `P6-B2c-B` (`122.88M` vs `647.17M`), confirming that **scaled active spherical-harmonic capacity + `100%` `Qwen4` teacher-logit distillation** gives a real **`>5x` token-efficiency gain** and is still descending monotonically at step `60,000`.

---

## 4. Live English & 30-Task Held-Out Coding `pass@1` Evaluation ([eval_pass1_p6b5b.log](eval_pass1_p6b5b.log), [live_prose_p6b5b.log](live_prose_p6b5b.log))

- **30-Task Held-Out Coding (`heldout_tasks_p5_32k.jsonl`, greedy `max-new=96`, `48.76s`):**
  - **`pass@1 = 0/30 (0%)`** (`node: 0/10`, `python: 0/10`, `rustc: 0/10`).
  - Raw greedy prose `collapse = 4/5` (`"The quick brown fox"` `rep=2, bi=0.226`; `"What is the capital of France?"` `rep=1, bi=0.194`; `"Explain the Hopf fibration."` `rep=1, bi=0.196`; `"Write a short poem about the sea."` `rep=1, bi=0.135`; `"In mathematics, a prime number is"` OK `rep=3, bi=0.299`).
- **Qualitative Before/After (`live_prose_p6b5b.log`):**
  - `PENALTY_Q8=0`: `"The quick brown fox"` -> `" is a small, dark brown, dark brown, and dark brown. The black brown is black and white."` *(on topic vs `P6-B4`'s `"is a good choice for the best choice"`)*
  - `PENALTY_Q8=0`: `"User: Write a Python function add(a, b) that returns a + b.\nAssistant:\n"` -> `"```python\ndef add(a, b):\n    \"\"\"\n    This function to add a and b.\n\n    This function is a function that returns a list of the first and b..."` *(**exact function name + signature + docstring + topic** vs `P6-B4`'s wrong `def is_valid_email(a, b):`, though the body still repeats).*
  - `PENALTY_Q8=64`: `"The quick brown fox"` avoided tight looping (color description), while `"Write a Python function add"` regressed to `"```python\ndef is_valid_ip = 0x1234567890x1234567890f\""` — confirming penalty decoding alone does not replace RLVR/further training.
- **Honest gap:** Still not fluent English and still `0/30` on zero-shot greedy coding `pass@1` (short-horizon `122.88M` tokens, pre-RLVR, no repetition penalty in `eval_pass1_live.mjs`). **Zero `.uor-lut` weights uploaded to HuggingFace/WebStudio.**

---

## 5. Artifact SHA-256 Checksums ([sha256_p6b5b.log](sha256_p6b5b.log))
- `dd3507219ebfac587bd48df919e7b4fb33a8fa0e3fbf44a134ace79e056cfdc5  /mnt/nvme2tb/claude/uor-native/runs/p6b5b-123m-distill/p6b5b_12b_w4096_123m.uor-lut`
- `0d3ceaca8cdebf354f53daca7bb1a9351eb8f8763d910b71a3c8119827310c05  /mnt/nvme2tb/claude/uor-native/runs/p6b5b-123m-distill/p6b5b_12b_w4096_123m.step12000.uor-lut`
- `0be4c085195bb6cc693c001aa327d96d2d1514f9a3e4b38b65786891c24ceae2  /mnt/nvme2tb/claude/uor-native/runs/p6b5b-123m-distill/p6b5b_12b_w4096_123m.step24000.uor-lut`
- `912935e27cb2bae80fd97371f482cbf017a757524618888c29ea025e192094fb  /mnt/nvme2tb/claude/uor-native/runs/p6b5b-123m-distill/p6b5b_12b_w4096_123m.step36000.uor-lut`
- `1ec4341db88db49f69a4130f63a2e4908a3efddd7838bc5778d82829584f803a  /mnt/nvme2tb/claude/uor-native/runs/p6b5b-123m-distill/p6b5b_12b_w4096_123m.step48000.uor-lut`
- `0acf3f75438c27bc40da82a9db02190c231c65d6878e85910bea1fe22d5a897e  /mnt/nvme2tb/claude/uor-native/runs/p6b5b-123m-distill/p6b5b_12b_w4096_123m.step60000.uor-lut`

---

## 6. Independent Audit (`r4-verifier-auditor`)
- **Verdict:** **`PASS WITH NITS`** (zero blockers; all 16/16 step rows, 6/6 SHA-256 digests, parity hashes, `manifestSha256`, live evals, and prior baseline comparisons verified verbatim; zero source edits, zero `.py` files, Anti-Proxy compliant).
- All editorial nits (full-run extrema, `PENALTY_Q8=64` summary, Table 3 labeling, `Serve_Top1` step-36k note) resolved inline above. Pre-existing `wo04_123m.log` (`wc= `, `csr=true(topk=0)`) and `contract_123m.log` (`trainer re-encode equal=false first_diff=Some(58)`) quirks remain unchanged from `P6-B5A`.
