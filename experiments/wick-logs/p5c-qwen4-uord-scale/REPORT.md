# Milestone `P5-C` Report — Scaled `24×512 Stage 3B` R4 Trunk + C++ `libllama` Option-A `Qwen4-35B-A3B` `UORD v1` Exporter

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1, 2, 3, 4, 5, and 6** — doubles the R4 active trunk to `24` blocks (`Stage 3B (8,8,8)@stride=8`, `17.00/24` active blocks/tok, **`22.65B` single-domain / `>1T` 45-domain addressable params**, `93.7 MiB` hot core) and ships a zero-warning C++ `libllama` Option-A `Qwen4-35B-A3B` (`248,044`-vocab) → `qwen4_prefix32k` (`32,768`-vocab) `UORD v1` teacher logit exporter with exact byte-aligned prefix-tree probability marginalization.
- **Line 2 (Fidelity):** **`NATIVE`** — zero softmax/exp/float at serve time, exact integer serving `GPU == CPU == Browser WASM SIMD128` (`WO04_WICK_ALL_PASS` on both raw and distilled `24×512 Stage 3B` checkpoints), and real frontier `35B` MoE teacher logits over clean `corpus_p5_clean/` (`banned_hits=0`).
- **Line 3 (Next native step):** Launch overnight `Qwen4-35B-A3B` `UORD v1` export (`50M`–`100M` tokens, `4.35–8.7 hrs` at measured `3,188.5 r4_tok/s`) followed by sustained **`R4-Core-v1`** training (`24×512 Stage 3B`, `--batch 16 --seq-len 512`, `0.5–1.0 hr` for `50M–100M` tokens at `~28.6k–30.3k tok/s`) + `Muse-Glimmer-1.5` compiler-verified RLVR; upload to HuggingFace & WebStudio ONLY once prose is coherent and coding `pass@1 > 0`.

---

## 1. Scaled Active Trunk Benchmark (`wick` RTX 4090, `40` steps, `corpus_p5_clean`, `V=32,768`, All-5-Pillars)

Flags: `--tier 6m --vocab-size 32768 --mem-mode v11f --carrier-exact-bwd --norm-true-scale --weight-code uor-addr-tile4 --opt-low-state --chunk-bwd-scan --s3-primary --s3-lmax 8 --moe-2i2i --mtp-heads 3 --build-csr-topk 8 --tc-trunk --seq-len 512 --lr 0.002 --clip-norm 1.0 --mid-norm-penalty 4 --conv-gain-max 1.2 --w-sh-out-init-q10 2048`.

| Arm | Layout | Active Blocks/Tok | Batch × Seq (`tok/step`) | Train VRAM (MiB) | Peak w/ `run_eval_mtp` | Avg `tok/s` (`ms/step`) | Export / `MTP-EVAL` |
|---|---|---:|---|---:|---:|---:|---|
| **`arm_a_s3b_24x512_b16` (LOCKED)** | **`24×512 Stage 3B (8,8,8)@8`** | **`17.00 / 24`** | **`16 × 512 = 8,192`** | **`16,456`** | **`21,324`** (`3.2 GiB` free) | **`28,632`** (`286.11`) | **`RC=0`**, `0xc26ef16a44279d4e`, `AR 192/192` *(distilled `WO-04 PASS`)* |
| `arm_a_s3b_24x512_b20` | `24×512 Stage 3B (8,8,8)@8` | `17.00 / 24` | `20 × 512 = 10,240` | `19,332` | OOM in `run_eval_mtp` | `29,908` (`342.39`) | Export OK (`0xa04e1ab2d11f138c`), `eval_mtp` OOM |
| `arm_a_s3b_24x512_b24` | `24×512 Stage 3B (8,8,8)@8` | `17.00 / 24` | `24 × 512 = 12,288` | `22,068` | OOM in `run_eval_mtp` | `31,984` (`384.19`) | Export OK (`0x2815936adb8ce925`), **`WO-04 PASS`** |
| `arm_b_flat_24x512_b24` | `24×512 flat` | `24.00 / 24` | `24 × 512 = 12,288` | `22,316` | *(not exported)* | `25,444` (`482.94`) | Missing `--v10-run` (bench only) |
| `arm_b_flat_24x512_b16` | `24×512 flat` | `24.00 / 24` | `16 × 512 = 8,192` | `16,626` | *(not exported)* | `23,390` (`350.24`) | Missing `--v10-run` (bench only) |
| `arm_c_s3b_32x512_b16` | `32×512 Stage 3B (10,12,10)@8` | `21.50 / 32` | `16 × 512 = 8,192` | `20,968` | *(not exported)* | `23,125` (`354.25`) | Missing `--v10-run` (bench only) |

*(Note: `arm_a_s3b_24x512_b24` and `b20` export cleanly because training itself finishes under `22.1 GiB`; only the post-export `run_eval_mtp` call allocates a second GPU model/buffer copy while training buffers are still resident. Dropping training buffers before `run_eval_mtp` is a future ~5-line optimization that unlocks `batch=24` at `31,984 tok/s`. Peak VRAM figures above were recorded by an external `nvidia-smi` polling loop during each run.)*

**Locked `R4-Core-v1` Config:** `24×512 Stage 3B (8,8,8)@stride=8`, `--batch 16 --seq-len 512` (`8,192 tok/step`), `22.65B` single-domain addressable params (`905.6 MiB` low-state optimizer vs `4,320.0 MiB` FP32 AdamW, `4.77×` compression), **`98,263,040 B` (`93.7 MiB`)** `.uor-lut` hot core.

---

## 2. Option-A Tables & C++ `libllama` `Qwen4-35B-A3B` `UORD v1` Exporter

- **`scripts/lane2/prep_qwen4_option_a_tables.py`** → `wick:/mnt/nvme2tb/claude/uor-native/teachers/tokenizers/qwen4_option_a_tables.bin`:
  - `851,094` bytes, `sha256=2291cc25247e57370e961a5ab0a1a42ddcc9dd18267b111a35343547cce72afd`
  - `vocab_32k=32768`, `prefix_end=32764`, `vocab_full=248044`, `merges32k=32474`, `raw_bytes=191142`
  - **`prefix_verified=248044/248044`**, `mapped_normal=215280`, `mapped_special=0`, `mapped_missing=0`, `first_byte_fallback=0`
- **`scripts/lane2/qwen4_export_uord.cpp`** → `wick:/mnt/nvme2tb/claude/uor-native/tools/qwen4_export_uord`:
  - Compiled cleanly with **0 warnings** (`g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Wno-deprecated-declarations`) against `llama.cpp 1.2.0-dev` (`7e99755`) + OpenSSL `EVP_SHA256`.
  - Cross-verified **`prefix_verified=32764/32764`** raw token bytes directly against the loaded GGUF vocab (`gguf_n_vocab=248320`) at startup.
  - Replicates `gate1.rs::fill_batch_from_slice()` indexing exactly (`cursor = (step * B * T) % cursor_mod`, `off = (cursor + b*(T+1) + b*104729) % cursor_mod`).

### Key Root-Cause Fix Discovered During Smoke
- Initial smoke with `--n-seq-max 4 --kv-unified` hit `teacher_top1=24.96%`, `teacher_nll=12.8684`, and `proj=73.90s` vs `dec=36.75s` because (a) `Qwen4-35B-A3B`'s hybrid attention/SSM state corrupted `seq_id >= 1` logits during multi-sequence packing (`SEQ 0`: `49.3%`, `SEQ 1`: `3.6%`, `SEQ 3`: `10.7%`), and (b) Pass 2 ran `std::exp()` over all `248,320` logits per token.
- Switching to **`--n-seq-max 1`, `kv_unified=false`**, removing `std::exp()` from the full-V scan (collecting only `lv >= max_l - 14.0f` for a tight truncated-partition `log_z`), and using direct `logits[task.tgt_tok]` lookup (clamped to `[0.0, 20.0]` when missing from `sorted32`, `tgt_p` floored at `1e-10` when found) fixed both completely *(note: the initial `n_seq_max=4` "Before" telemetry below was captured from stdout prior to overwriting `qwen4_uord_smoke.log`)*:

| Metric (`16` steps = `131,072` R4 tokens, `uord_smoke`) | Before (`n_seq_max=4`) | **After (`n_seq_max=1`, zero-`exp` scan)** | Improvement |
|---|---:|---:|---:|
| **`teacher_top1` (exact Option-A `32k`)** | `24.96%` | **`62.35%`** | **`2.50×` (`+37.39 pp`)** |
| **`tgt_in_top16`** | `42.88%` | **`91.35%`** | **`+48.47 pp`** |
| **Projected `teacher_nll`** | `12.8684` | **`1.8106`** | **`-11.0578` NLL** |
| **Aligned / Interior / Special / Fallback** | `86.76%` / `15,617` / `849` / `1,620` | `86.76%` / `15,617` / `849` / `1,620` (`1.24%` UTF-8 boundary) | Exact |
| **CPU `proj` time** | `73.90s` | **`14.82s`** | **`4.99×` faster** |
| **GPU `dec` time (`113,643` q_toks)** | `36.75s` (`3,092.5 q_tok/s`) | **`26.07s` (`4,358.4 q_tok/s`)** | **`1.41×` faster** |
| **End-to-end export rate** | `1,182.0 r4_tok/s` | **`3,188.5 r4_tok/s` (`11.48M r4_tok/hr`)** | **`2.70×` faster** |
| **Peak VRAM** | `20,482 MiB` | **`20,264 MiB` (`4.3 GiB` free)** | `-218 MiB` |

- **Per-sequence check (`per_seq_check.log`, `SEQ 0..15`):** All `15/15` non-fallback sequences scored **`46.0%–69.1%` top-1** and **`85.8%–96.5%` `in_top16`** (`SEQ 5` was a single UTF-8 slice-boundary fallback: `q_bytes=1292` vs `seg_bytes=1290`, emitting sharp `tgt_toks`).
- **Python verifier (`verify_manifest_smoke.log`):** `{"valid": true, "shardCount": 2, "totalTokens": 131072, "totalBytes": 13107312, "manifestSha256": "2ad7c5893894a4b47bdaa88cacc83e30d453d5d1b677f1875c848e0215dc8959"}`.

---

## 3. End-to-End Distilled `24×512 Stage 3B` Training Smoke & Live `WO-04` Parity

- **`p5c_distill_smoke.log`** (`16` steps, `--distill-uord .../uord_smoke/manifest.uord.json --distill-alpha 0.5 --distill-temp 1.0`):
  - **`DISTILL_SMOKE_RC=0`**, **`PEAK_VRAM_MIB=21,326`** (`3.2 GiB` free headroom)
  - **`0`** `UordShardReader` alignment mismatches across all `131,072` tokens
  - **`30,300 tok/s` steady-state** (`26,597 tok/s` avg incl. warmup, `308.01 ms/step`)
  - `train NLL 10.5257 -> 10.3655 | val NLL 10.5314 -> 10.3731`
  - `1,474,560` groups equal Q(shadow), `0` stray, **`overflow_groups=0`**, `0` deq mismatches
  - **`GPU==CPU parity=0xb3fe65de968133e9 | disk reload parity=0xb3fe65de968133e9`**
  - **`[MTP-EVAL AR] spec==AR 192/192 exact tokens (0 mismatches, 96 cycles)`**
- **`wo04_24x512_s3b.log` (`arm_a_s3b_24x512_b24.uor-lut`):** **`WO04_WICK_ALL_PASS`**, `header_parity=0x2815936adb8ce925 == computed_parity_wasm`, `5/5` greedy prompts, `wasm_vs_scalar exact_match=true` (`180.18 tok/s`, `34.66×` vs scalar), `speculative_vs_autoregressive_64tok: exact_match=true`, both planted defects caught.
- **`wo04_distill_smoke.log` (`p5c_distill_smoke.uor-lut`):** **`WO04_WICK_ALL_PASS`**, `header_parity=0xb3fe65de968133e9 == computed_parity_wasm`, `5/5` greedy prompts, `wasm_vs_scalar exact_match=true` (**`340.57 tok/s`**, `41.79×` vs scalar; `probe=338 tok/s`), `speculative_vs_autoregressive_64tok: exact_match=true`, both planted defects caught.

---

## 4. Measured Overnight ETA (`R4-Core-v1` on `wick` RTX 4090)

| Stage | Tokens / Steps | Measured Rate | Wall Time | Output Size |
|---|---:|---:|---:|---:|
| **`Qwen4-35B-A3B` `UORD v1` Export (`50M` tok)** | `6,104` steps (`50,003,968` tok) | `3,188.5 r4_tok/s` | **`4.36 hrs`** | `~4.66 GiB` |
| **`Qwen4-35B-A3B` `UORD v1` Export (`100M` tok)** | `12,208` steps (`100,007,936` tok) | `3,188.5 r4_tok/s` | **`8.71 hrs`** | `~9.31 GiB` |
| **`R4-Core-v1` Training (`24×512 Stage 3B`, `50M` tok)** | `6,104` steps | `~29,500 tok/s` | **`~0.47 hrs` (`28 min`)** | `93.7 MiB` hot core |
| **`R4-Core-v1` Training (`24×512 Stage 3B`, `100M` tok)** | `12,208` steps | `~29,500 tok/s` | **`~0.94 hrs` (`56 min`)** | `93.7 MiB` hot core |
| **`R4-Core-v1` Clean-Only Continuation (`+200M` tok)** | `24,414` steps | `~30,000 tok/s` | **`~1.85 hrs`** | `93.7 MiB` hot core |

*(Exact 1-line chunk export: `/mnt/nvme2tb/claude/uor-native/tools/qwen4_export_uord --batch 16 --seq-len 512 --start-step 0 --num-steps 6104 --tokens-per-shard 131072 --top-k 16 --max-batch-toks 1024 --n-seq-max 1 --threads 16 --out-dir /mnt/nvme2tb/claude/uor-native/runs/r4-core-v1/uord_qwen4_50m`. When running multiple `--start-step > 0` chunks, pass a distinct `--out-dir` per chunk since each invocation starts shard numbering at `shard-000000.uord`.)*

*(Pre-existing minor notes: both `wo04` logs print `csr=true(topk=0)` as a display quirk vs header `csr_readout(cells=256,topk=8)`, and `contract-ref`'s informational `val slice` re-encode reports `equal=false` because `BpeFastEncoder::encode_greedy` omits BPE merge ranks; HF `tokenizers` round-trip was verified exact in `P5-B`.)*

---

## 5. Log Checksums (`experiments/wick-logs/p5c-qwen4-uord-scale/`)
- `arm_a_s3b_24x512_b16_export.log`: `4b2f40f3ea8f4a842b80a1778178680f9e7d47964490dba5982ec17303971d50`
- `arm_a_s3b_24x512_b20.log`: `88d0eb6e29f3c54b225966b9c6f2e6d7f4b4fa8431cf9ff0840f3b8da7fc3734`
- `arm_a_s3b_24x512_b24_export.log`: `dd7cdde163a257238508ba6371019959970d77f4f4370b6079264a4d5a16c7aa`
- `arm_b_flat_24x512_b16.log`: `c228e477890687a4af250e0ef254b6314af222f9e29eb9a2d515848c6f45c2e8`
- `arm_b_flat_24x512_b24.log`: `5165469589f8da42aa0ff87cc148f1f5f124799add904d47360b20fed0de0a39`
- `arm_c_s3b_32x512_b16.log`: `cffe6b86bcf53c156e31e79bebc0e4db6be94751609a5a443c074b34143d71bd`
- `contract_24x512_s3b.log`: `aed257b805c3348e8a5ae16c2c67d75867ddcd4cab5c76d52c8bd0ce1978bb6d`
- `contract_distill_smoke.log`: `d2bd130402043fe6733dd0c9c41bce63d61d6d0f7b620dadef6dfbc93aa125f8`
- `p5c_distill_smoke.log`: `26d63c3ebcb6d62b61204e564c7a6c2794057815fe95943608f6f9629587dc0d`
- `per_seq_check.log`: `698518c035ca66257886f263c417f5874ccc90944889438328905f7d514d6bd4`
- `qwen4_uord_smoke.log`: `206cbb1758a56acd06817f49d7b0110ee71c982cce624354ef06902b4e949856`
- `verify_manifest_smoke.log`: `937641d7a3ae4b8f4671b31e2b9a5f154b5e6f2ad854652239a533c709f9520c`
- `wo04_24x512_s3b.log`: `ec56e0ca70093209140ebf407111a8dc27d6449ab31120ec40f452a8c8812374`
- `wo04_distill_smoke.log`: `b42f6467bb66ae58b661cb3729b361a0ea09b277d6bb44a6ef6348ca7c40bd7b`
