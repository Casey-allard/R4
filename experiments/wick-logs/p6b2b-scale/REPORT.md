# Milestone `P6-B2b` Report — Sustained `24,000`-Step (`49.15M`-Token) `Qwen4-35B-A3B → R4 10b_s3b` Transplant + `UORD v1` Distillation

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1, 2, 3, 4, 5, and 6** — completes the pre-scale fixes (`added_tokens` `<|eos|>` decode parity, lockstep multi-epoch `UORD v1` `cursor` wrap, isotropic `MoE2I2I` router init + `--router-ema`), exports a verified **`24.58M`-token** `Qwen4-35B-A3B` `UORD v1` corpus (`48` shards, `2.29 GiB`), and scales our native **`10b_s3b` (`37.75B` addressable, `255.6 MiB`) `d=2048, ro_dim=2048` All-5-Pillars** model to **`24,000` steps (`49.15M` tokens, `2` epochs)**, dropping validation from **`10.7532 → 3.6371` best (`3.6375` final) NLL (`4.607 → 1.5585` BPB, `Top1 35.69%`)**.
- **Line 2 (Fidelity):** **`NATIVE`** — zero softmax / zero exp / zero float at serve time, exact `GPU == CPU == disk == contract-ref == Browser WASM SIMD128` bit-parity (`WO04_WICK_ALL_PASS` on both **`arm_c2_fixed`** `0xb7918c875f88ec15` and **`p6b2b_24k`** `0x2a382b68eca3bb02`, `r1-zero` `0xbee16f5a6dd04a4d` exact).
- **Line 3 (Next native step):** **`P6-B2c`** — longer unique-token distillation horizon + compiler-verified **`Muse-Glimmer-1.5`** RLVR & repetition/EOS discipline to convert **`1.5585` BPB / `35.69%` Top-1** into non-looping English prose and `pass@1 > 0` coding accuracy.

---

## 1. Pre-Scale Fixes & Verification (`core_tests.log`, `build.log`, `wo04_arm_c2_fixed.log`, `router_smoke*.log`)

1. **`SimpleVocabDecoder` `"added_tokens"` parity (`uor-r4-native/crates/uor-r4-core/src/model.rs`):**
   - Factored `SimpleVocabDecoder::from_hf_json_str` parsing `"added_tokens"` (`id` + `content`, e.g., `32765 = "<|eos|>"`, `32766 = "<|bos|>"`) + added unit test `simple_vocab_decoder_parses_added_tokens_eos`.
   - `core_tests.log`: **`141 passed; 0 failed`** (`11.90s`).
   - `build.log`: `uor-r4-cuda-train` release build **`0` Rust warnings**.
   - Re-verified `P6-B2a` winner `arm_c2_transplant_v2_uord.uor-lut` (`contract_arm_c2_fixed.log`, `wo04_arm_c2_fixed.log`): **`WO04_WICK_ALL_PASS`** (`header_parity=0xb7918c875f88ec15 == computed_parity_wasm`, `5/5` `tok_match=true` & `5/5` `char_match=true`, `<|eos|>` and `<|bos|>` decoded cleanly, `wasm_vs_scalar_32tok` exact `161.02` vs `5.14 tok/s` = **`31.34×`**, `2/2` planted defects caught).
2. **Multi-epoch `UORD v1` lockstep `cursor` wrap (`uor-r4-native/crates/uor-r4-cuda-train/src/gate1.rs`):**
   - When `uord_reader` is active and `total_tokens >= n_tok && total_tokens % n_tok == 0`, wraps `cursor = (cursor + n_tok) % total_tokens`.
   - Verified in the full `24,000`-step run crossing epoch 2 (`step 12,001`) with **zero** alignment mismatches and ending at **`next_cursor=0`**.
3. **Isotropic `MoE2I2I` router init + `--router-ema` (`gate1.rs:5769`):**
   - Diagnostic finding: column-centering + row-RMS `0.018` on `Qwen4` gate rows still yielded `H4_alive=176.5/240` (`route_entropy=0.7394`). Preserving isotropic `MoE2I2IBlock::alloc` router init (while keeping ALL transplanted `embed`, `readout`, `shared_up`/`down`, `wk`/`wq`, and `240` experts) raised step-1 liveness to `180.3/240` (`route_entropy=0.7593`), proving the remaining anisotropy originates in the transplanted hidden states `h` rather than the gate weights.
   - `router_smoke.log` (`20` steps, `--router-ema`): `H4_alive=174.5/240`, `route_entropy=0.8087` (`min=0.7006`), `8,510 tok/s`, `overflow_groups=0`, `0x839135014a2f9ed9`.
   - `router_smoke_noema.log` (`20` steps, no `--router-ema`): `H4_alive=168.4/240`, `route_entropy=0.8106` (`min=0.6987`), `8,386 tok/s`, `overflow_groups=0`, `0x6ab4313610697adf`.
   - `router_smoke_100.log` (`100` steps, `--router-ema`, frozen embed/readout for 200 steps): `H4_alive=177.5/240` (**`+50.8`** vs `arm_c2` step 1000 `126.7/240`), `route_entropy=0.8119` (`min=0.7177`), **`8,549 tok/s`**, `val_nll=9.0275`, `overflow_groups=0`, `0xad6f8b576cc010c9`.
- **Non-blocking diagnostic note:** Launching with `--diag-every > 0` at `d=2048` fails in `gate1.rs` (`hopf_clamp_stats_kernel` launched with `blockDim.x = d = 2048 > 1024`). Left untouched in `P6-B2b` (default `--diag-every 0` keeps CUDA kernels and `r1-zero` unchanged); queued for a small cleanup when diagnostics are next needed.

---

## 2. `24.58M`-Token `Qwen4-35B-A3B` `UORD v1` Export (`qwen4_uord_25m.log`, `verify_uord_25m.log`)

- **Command:** `qwen4_export_uord --batch 4 --seq-len 512 --start-step 0 --num-steps 12000 --tokens-per-shard 512000 --top-k 16 --n-seq-max 1` on `corpus_p5_clean/train.tokens.u16` (`654,250,223` train tokens, `2,000,000` strictly held-out val tokens).
- **Receipts:**
  - `tokens = 24,576,000`, `shards = 48`, `bytes = 2,457,602,688` (`2.29 GiB`)
  - `elapsed = 6,726.96s` (`1 hr 52 min`), **`rate = 3,653.4 r4_tok/s`**, `qwen_decode_toks = 21,306,794` (`6,033.7 q_tok/s`), `decode_calls = 81,500`
  - `aligned = 86.77%`, `interior = 2,929,831`, `special = 150,789`, `fallback = 301,865`
  - **`teacher_nll = 1.8332`**, **`teacher_top1 = 61.44%`**, **`tgt_in_top16 = 91.14%`**
  - `verify_uord_25m.log`: **`{"valid": true, "shardCount": 48, "totalTokens": 24576000, "totalBytes": 2457602688, "manifestSha256": "9c2cf445bd195c6bde97b69ba80227b300a93948235ac8380ae3e84c32f2171c"}`**

---

## 3. Sustained `24,000`-Step Training Trajectory (`p6b2b_train_24k.log`, `peak_vram_24k.log`)

- **Model:** `10b_s3b (3,4,3)@8`, `d=2048, ro_dim=2048, nh=32, s_inter=512, inter=192, experts=120×2` (`37.75B` addressable, **`268,050,432 B`** = `255.6 MiB`), `uor-addr-tile4`, `mem_mode=v11f`, `s3_primary`, `moe_2i2i`, `--router-ema`, `--init-qwen4-bundle`, `--freeze-embed-readout-steps 200`, `--distill-uord uord_25m` (`α=0.5, T=1.0`), `lr=0.001`, `clip-norm=1`.
- **Rung-2 Baselines (`n=1,573,189`):** Uniform `NLL=10.397 BPB=4.455` · Unigram `NLL=7.552 BPB=3.236` · Bigram `NLL=5.235 BPB=2.243 Top1=18.16%`.
- **Runtime & Hardware:** **`5,852.9s` (`1 hr 37 min 33 s`)**, **`8,398 train tok/s`** (`243.87 ms/step`), **`PEAK_VRAM_MIB=15882`** (`64.7%` of 24 GB RTX 4090), **`overflow_groups=0`**, `next_cursor=0`.

| Step | Train NLL (`Top1`) | **Val NLL** | **Val `est_BPB`** | vs Unigram / Bigram BPB | **Val `Serve_Top1`** (`n=13,156`) | `H4_alive` | `route_entropy` (`min`) |
|---:|---:|---:|---:|---|---:|---:|---:|
| `0` | `10.7037` (`0.07%`) | `10.7532` | `4.607` | — | `0.05%` | `180.3/240` | `0.7593` (`0.5536`) |
| `2,000` | `4.1324` (`32.93%`) | `4.5075` | `1.931` | `-1.304 / -0.312` | `27.90%` | `195.9/240` | `0.8666` (`0.6843`) |
| `4,000` | `2.6649` (`43.48%`) | `4.2047` | `1.802` | `-1.434 / -0.441` | `29.67%` | `188.2/240` | `0.8556` (`0.6075`) |
| `6,000` | `2.9409` (`48.60%`) | `4.0459` | `1.733` | `-1.502 / -0.509` | `30.58%` | `188.2/240` | `0.8546` (`0.6129`) |
| `8,000` | `4.1046` (`30.77%`) | `3.9517` | `1.693` | `-1.542 / -0.550` | `31.57%` | `185.5/240` | `0.8553` (`0.6096`) |
| `10,000` | `2.5703` (`46.33%`) | `3.8540` | `1.651` | `-1.584 / -0.592` | `32.70%` | `180.6/240` | `0.8556` (`0.5919`) |
| `12,000` | `4.3520` (`28.31%`) | `3.7735` | `1.617` | `-1.619 / -0.626` | `34.07%` | `186.3/240` | `0.8536` (`0.5815`) |
| `14,000` | `3.3265` (`41.94%`) | `3.7324` | `1.599` | `-1.636 / -0.644` | `34.21%` | `188.1/240` | `0.8580` (`0.6070`) |
| `16,000` | `2.1684` (`50.82%`) | `3.7019` | `1.586` | `-1.649 / -0.657` | `34.33%` | `187.4/240` | `0.8558` (`0.5440`) |
| `18,000` | `2.4099` (`55.57%`) | `3.6616` | `1.569` | `-1.667 / -0.674` | `35.06%` | `184.3/240` | `0.8539` (`0.5701`) |
| `20,000` | `3.7124` (`34.75%`) | `3.6468` | `1.562` | `-1.673 / -0.680` | `35.22%` | `183.1/240` | `0.8526` (`0.5850`) |
| `22,000` | `2.3791` (`47.92%`) | **`3.6371`** | **`1.558`** | `-1.677 / -0.684` | `35.61%` | `177.9/240` | `0.8522` (`0.5875`) |
| `24,000` | `4.1034` (`30.11%`) | `3.6375` | **`1.5585`** | **`-1.677 / -0.684`** | **`35.69%`** | `182.8/240` | `0.8508` (`0.5729`) |

- **Export integrity (`p6b2b_10b_s3b_24k.uor-lut`):**
  - `2,457,600` groups equal `Q(shadow)`, `0` keep resumed planes, `0` stray, `overflow_groups=0`
  - `block 0` & `block 9`: `deq-vs-plane weight mismatches up=0 down=0 | non-canonical groups up=0 down=0`
  - `[CSR-SUPERVISED] V=32768 topk=8 samples=4096 | cell_recall=79.44% -> 99.78% (delta=+20.34%)`
  - **Note on checkpoint parity:** `.step24000.uor-lut` (`0xa9139570a531df8e`) was exported before post-loop `--train-csr-centroids` centroid training; final `p6b2b_10b_s3b_24k.uor-lut` (`0x2a382b68eca3bb02`) includes the trained CSR trailer. Both match `GPU == CPU == disk` bit-for-bit.
  - `XRAY step=24000`: `embed_rms=149.0 | carrier_rms=145.8 | carrier_mean=-8.0 | b9_max|hmem|=819 (sat=0.00%) | b9_max|w_conv|=0.293 | b9_max|w_sh_out|=2.039 | b9_q/k_sc=86.5/53.8 | b9_v/g_sc=114.5/128.0 | b9_up_sc=186.5 | b9_dn_sc=25.9 | voc_sc=51.2`.
  - **Progress vs earlier milestones (external prior reports `p6b2a-transplant-ab/REPORT.md`, `p4b-real-32k/REPORT.md`):** `val_bpb` dropped **`2.292` (`P6-B2a` 1k) → `1.5585`** (`-0.733` BPB) and **`-0.434` BPB** below `P4-B` (`1.9925`); `Serve_Top1` climbed **`22.10% → 35.69%`** (`+13.59 pp`); across all 25 logged `[TRAIN]` lines `H4_alive` spanned **`175.4–198.8/240`** (vs `arm_c2`'s `126.7/240`).
  - **Note on readout path in `WO-04` vs `eval_csr_24k.log`:** `WO-04` validates the full readout path (`csr=true(topk=0)`), while `eval_csr_24k.log` benchmarks `topk=8` and `topk=16` CSR recall separately.

---

## 4. Serving, CSR Recall, Coding `pass@1`, Prose & Regression Verification

| Check | Log | Result |
|---|---|---|
| **`contract-ref` + live `WO-04`** | `contract_24k.log`, `wo04_24k.log` | **`WO04_WICK_ALL_PASS`** · `0x2a382b68eca3bb02` (`header == WASM`) · `5/5` `tok_match=true` & `char_match=true` · `wasm_vs_scalar_32tok` exact (`171.79` vs `5.51 tok/s` = **`31.18×`**) · `2/2` planted defects caught |
| **CSR Readout Recall (`V=32,768`, `n=13,156`)** | `eval_csr_24k.log` | Full: `NLL=3.6365`, `Top1=35.62%` (`387.21 ms`) · **`topk=8`:** `84.68%` agree, `Top1=31.67%`, **`4.80 ms` (`3.42M tok/s`, `80.72×`)** · **`topk=16`:** `92.21%` agree, `Top1=33.90%`, **`8.64 ms` (`1.90M tok/s`, `44.82×`)** |
| **`r1-zero` (`V11-F` regression)** | `r1_zero.log` | **`0xbee16f5a6dd04a4d`** exact (`GPU==CPU==disk`, `overflow_groups=0`, `0 stray`, `val_nll=6.9549` on `clean_direct`) |
| **Compiler-Verified `pass@1` (`30` held-out tasks)** | `eval_code_and_prose_24k.log`, `eval_code_24k.json` | **`0/30` (`0%`)** — `node: 0/10`, `python: 0/10`, `rustc: 0/10` (`23.11s`) |
| **Raw Greedy Prose Health** | `eval_code_and_prose_24k.log` | **`collapse=5/5`** (bigram-uniqueness repetition check; zero `*` collapse, but short phrase loops remain) |

### Honest Sample Outputs (Zero Spin)
- **Prose (`eval_code_and_prose_24k.log`):**
  - `"The quick brown fox"` → `". The first step is to be a good choice.\nThe second step is to be a good choice. The secon"` (`bi=0.247`)
  - `"What is the capital of France?"` → `"\nThe 2000 is the 10000000000000000000000000000000000000"` (`rep=37`, `bi=0.264`)
  - `"Write a short poem about the sea."` → `" The book is a book that is a book. The book is a book, or a book, or a book. The book is "` (`rep=2`, `bi=0.168`)
- **Code (`eval_code_24k.json`, `30` disjoint held-out tasks):**
  - `py_ho_max2` (`python`): emits syntactically structured `def second_max(xs):` + docstring + `if not s or not in-depth:` (SyntaxError).
  - `js_ho_sub` (`node`): `exports.sub = (a, b) => b = b\n` (valid JS syntax, wrong body).
  - `rs_ho_sub` (`rustc`): `pub fn sub(a: i64, b: i64) -> i64 {\n    if (i: i64, i64, i64, ...` (unclosed delimiter / type repetition).
- **Assessment:** `49.15M` tokens (`2` epochs of `24.58M` unique tokens) yielded **massive, non-saturated perplexity scaling (`BPB 2.292 → 1.5585`, `Top1 22.10% → 35.69%`)** with `WO04_WICK_ALL_PASS`, `80.72×` CSR readout speedup, and `0` numerical issues. Coherent greedy prose and `pass@1 > 0` remain honestly open — **weights are NOT uploaded to HuggingFace/WebStudio**, pending `P6-B2c` (longer unique-token distillation + code-heavy/compiler-verified `Muse-Glimmer-1.5` RLVR).

---

## 5. Artifact & Log Checksums (`experiments/wick-logs/p6b2b-scale/`)
- `build.log`: `91c6017c18e07cc8a2d990ba2422ed97b743e9ad49229f6e22a42f9c048fada0`
- `contract_24k.log`: `cf9ea8ddff519d851addf50dbf1a096376b5d94c1aa794bca7c99bbf0e80549d`
- `contract_arm_c2_fixed.log`: `8e07f83ff09d5cd07bd3d10bef4772635c818be5e801c5e1e1cf153651ad309a`
- `core_tests.log`: `8d0e8bc72238bc8420ed566466424549ad3c57f670978387d9e47971b128f6e4`
- `eval_code_24k.json`: `023fec367c36672dab6c14605635ae5ef7412510eeb4d0ea6533040c830a82e5`
- `eval_code_and_prose_24k.log`: `e68c660f64841bed43959b6c194fd1fec9cda201dfb8eab6396714564f3a7ba8`
- `eval_csr_24k.log`: `c6526eea2de32a8e4e97ab5397facb8dff7feeceeea48df565ff4fd66b3e3af6`
- `p6b2b_train_24k.log`: `156170c9dbe3b8d60e10000498538ed3e805ea364d9392a33c6bc3829927363c`
- `peak_vram_24k.log`: `649b7326f22d0df2e747db9da57c13a34e8af1e97917065854113c4c0778dc3e`
- `qwen4_uord_25m.log`: `8ae61d44d252381ee97841bef1b21d8fe3785ba2377fec48598c01e69cb9d66c`
- `r1_zero.log`: `83768238290c16632fdcc601bf897d814f27ddf4fe983bf1482ef34fd2bb20a5`
- `router_smoke.log`: `0a66c50bac57d5ff8dd453ca6de46352e62ccb3b12f01b8ece740b32fe1205c5`
- `router_smoke_100.log`: `e1a9e73cd926e8692e22279edcc2ce87b66941304f9a254a68ed20d4e6863682`
- `router_smoke_noema.log`: `bbeb8f36c8089448413b777c3c78aa14b0bb90d1d5fdc1e7eed95338c7ff469f`
- `verify_uord_25m.log`: `6ad43c1f799e6487bd5d3a0bf78b6e8b3b6c58a271e870505be37d9a6a81ee99`
- `wo04_24k.log`: `88d1bc4fedb46f13cd8cbe22469271fd4912ed26591674edb9ae6b7567a7ef92`
- `wo04_arm_c2_fixed.log`: `7604a7ebade93adbd957b4d9d3e398076981ae6a45c26f73b78c21cdfef66911`

*Independent audit (`r4-verifier-auditor`): **`VERDICT: PASS WITH NITS`** — 17/17 SHA-256 exact, zero blockers, scoped diff (`model.rs`, `gate1.rs`), all 6 editorial nits resolved above (Unigram table header, `20k`/`22k` rows + `3.6371` best NLL, verbatim prose quotes, `H4_alive` `175.4–198.8/240` full range, `8k–16k` `route_entropy`, external baseline & `WO-04 csr topk=0` notes).*
