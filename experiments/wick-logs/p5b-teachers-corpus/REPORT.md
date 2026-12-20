# Milestone `P5-B` Report — Frontier Open-Weights Teachers (`Qwen4-35B-A3B` & `Muse-Glimmer-1.5-30B`) + Clean `656M`-Token Corpus

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillar 6** (real December 2026 Apache-2.0 frontier teachers for `UORD v1` distillation + compiler-verified coding seed + clean zero-scratchpad prose/code corpus) while preserving `32,768`-vocab `u16` compatibility with **Pillars 1–5** (`44,991 tok/s` `SM 8.9` TC trainer, `518 tok/s` WASM CSR browser engine).
- **Line 2 (Fidelity):** **`NATIVE`** — real `Qwen/Qwen4-35B-A3B` (`35B` MoE, `3B` active, N-gram table) and `meta-models/Muse-Glimmer-1.5-30B` (`29.6B` dense) live-verified on `wick`'s RTX 4090; real unit-test-verified code (`OpenCodeInstruct average_test_score >= 0.99`), real educational prose (`FineWeb-Edu int_score >= 3`, `Cosmopedia-v2`), real `Magicoder-OSS-Instruct-75K`, and cleaned ZFS DeepSeek `answer` turns (`reasoning` strictly stripped). Zero banned scratchpad markers (`banned_hits=0`).
- **Line 3 (Next native step):** **`P5-C`** — build fast `libllama` **Option A** undistorted `248k` `Qwen4-35B-A3B` `UORD v1` exporter (byte-aligned prefix-tree marginalization onto `qwen4_prefix32k`), widen R4 trunk (`d=768/1024, 16 blocks`), and run sustained `R4-Core-v1` training with live coherent prose + `pass@1 > 0` exit gate.

---

## 1. Live-Verified December 2026 Apache-2.0 Teachers on `wick` (`RTX 4090`, `24,564 MiB` VRAM)

Built `llama.cpp` `1.2.0-dev` (commit `7e99755`, CUDA `13.1 / sm_89`) on `wick:/mnt/nvme2tb/claude/uor-native/tools/llama.cpp`.

| Teacher | Quant & Size | Placement / Flags | VRAM Used | Prefill (`tok/s`) | Decode (`tok/s`) | Coding Seed (`python3`/`rustc`/`node`) | Best Role |
|---|---|---|---:|---:|---:|---:|---|
| **`Qwen/Qwen4-35B-A3B`** (`unsloth/Qwen4-35B-A3B-GGUF`) | `UD-IQ4_XS` (`20G + 11G`) | `-ngl 99 -ot "per_layer_token_embd.weight=CPU"` (911 MoE+attn tensors GPU, 11G N-gram table RAM) | **`19,434 MiB`** (`5.1 GB` free) | **`2,337.5 tok/s`** (`2048`-tok) | **`149.1 tok/s`** | **`31/32` (`96.9%`)** (`16/16` Py, `8/8` Rs, `7/8` JS*) in `38.7s` | **#1 Bulk `UORD v1` Logit & Pretraining Teacher** |
| **`meta-models/Muse-Glimmer-1.5-30B`** (`meta-models/Muse-Glimmer-1.5-30B-GGUF`) | `INT4-Q4_K` (`15G`) | `-ngl 99` (100% GPU, `reasoning_effort="low"`) | **`14,996 MiB`** (`9.5 GB` free) | **`1,732.0 tok/s`** | **`55.4 tok/s`** | **`30/31` (`96.8%`)** (`15/15` Py, `7/8` Rs, `8/8` JS) | **#1 Clean Code/Agentic & RLVR Teacher** |

*\*Note: The sole `Qwen4` JS mismatch (`js_debounce_like`) returned an `Object.create(null)` null-prototype dictionary (prototype-pollution-safe equivalent) under strict `assert.deepStrictEqual`. Combined verified seed: **`61/63`** clean solutions in `teacher_seed_combined.jsonl`.*

*(Note on `Muse-Glimmer-1.5`: keeps chain-of-thought in `reasoning_content` separate from `content`; passing `reasoning_effort="low"` + `max_tokens>=1024` yields concise clean answers with a ~99-char internal thought.)*

---

## 2. Shared `qwen4_prefix32k.json` Tokenizer & Option A Architecture Decision

Built `/mnt/nvme2tb/claude/uor-native/teachers/tokenizers/qwen4_prefix32k.json` (`2,269,396 B`, `sha256=024cfb19cbd9dbc0ce0f4a7f991e2a18d5ce00c3da9d717b60d3dad69c20a0de`):
- Tokens **`0..32,763`**: exact `Qwen4-35B-A3B` BPE IDs (`32,474` merges strictly inside `< 32,764`).
- Special tokens: **`32764="<|bos|>"`, `32765="<|eos|>"`, `32766="<|unk|>"`, `32767="<|pad|>"`** (zero collision with Qwen4 IDs `0..3`).
- Verified exact byte round-trip in Python `tokenizers` AND TypeScript **`ByteLevelBpeTokenizer`** (`vocab: 32768`, `roundtrip: true`, `first5: [727, 7620, 62, 1773, 7]`).

### Measured BPE-Prefix Coverage (Full Teacher Vocab → R4 `u16` Prefix)
- **`Qwen4-35B-A3B` (`248,044` vocab):** **`32k = 94.0%`** (`3.85 B/tok`), `49k = 96.6%` (`3.97 B/tok`), `65k = 97.8%` (`4.02 B/tok`).
- **`Muse-Glimmer-1.5` (`202,048` vocab):** `32k = 87.8%` (`3.99 B/tok`), `49k = 91.0%` (`4.13 B/tok`), `65k = 93.2%` (`4.23 B/tok`).
- **Live `Qwen4-35B-A3B` NLL check (`qwen4_prefix_nll.log`, 6 snippets / 120 positions, top-64 hit with 10.0 miss cap):**
  - Exact ID match (first 15 tokens of sample 0): **`15/15` (`100%`)**, `199/219` (`90.9%`) of sample 0 full tokens already `< 32,764`.
  - Full `248k` native tokenization: **`avg_nll=2.5253`** (`top64_hit=109/120`, `est_bpb=0.7884`).
  - Naive split `qwen4_prefix32k` input: `avg_nll=3.3576` (`top64_hit=105/120`, `est_bpb=1.1445`), **`d_nll=+0.8323`**.
- **Locked Design — Option A (Zero Split-Token Distortion):** Feed `Qwen4-35B-A3B` its **full native `248k`-vocab text** (`0.7884 BPB`) during `UORD v1` export and apply exact byte-aligned prefix-tree marginalization onto `qwen4_prefix32k` (direct ID-for-ID soft logits on the `~94%` common vocabulary with zero split-token distortion).

---

## 3. Clean `corpus_p5_clean/` (`656.25M` Tokens, `banned_hits=0`)

Built by [build_corpus_p5_clean.py](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/scripts/lane2/build_corpus_p5_clean.py) on `wick:/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/` in `887.7s`:

- **Total:** **`914,619` deduplicated clean docs** (`911,381` train + `3,238` strictly disjoint whole-doc val), **`656,250,223` tokens** (`2.49 GB` raw text, **`3.8003 B/tok`**), **`disjoint_val=true`**, **`val_tokens=2,295,930` (`>= 2,000,000`)**.
- **Root-cause fix verified:** ZFS `/mnt/plexpool/uor-r4-corpus/donor-jsonl/` (`225` shards, `~457k` docs) kept ONLY clean `turns[0].answer` (`0.79 GB`) and **strictly dropped `turns[0].reasoning` (`2.36 GB` of `"We need answer. Need maybe mention..."`)**. **`banned_hits=0`** across the entire corpus (`Need maybe mention`, `We need answer`, `<|thought>`, `<|thought|>`, `<think>`, `</think>`).
- **Balanced Train Mix:**
  - `prose_fineweb_edu` (`int_score >= 3`): `190,224,133` tok (**`29.09%`**)
  - `deepseek_clean_chat` (clean `answer` only): `186,433,796` tok (**`28.51%`**)
  - `code_opencode` (`average_test_score >= 0.99`): `120,065,116` tok (**`18.36%`**)
  - `prose_cosmopedia` (textbooks): `112,557,574` tok (**`17.21%`**)
  - `code_magicoder` (OSS coding): `44,661,521` tok (**`6.83%`**)
  - `teacher_seed` (`Muse` + `Qwen4` compiler-verified): `63` docs (`12,153` tok)
- **Artifacts:**
  - `train.tokens.u16` (`1,312,500,510 B`): `sha256=f2c547085e963a33262e7a8a368633f08adb48c694093dea5b51fbc76e2b7cdd`
  - `train.mask.u8` (`656,250,287 B`): `sha256=4ea1eb1775234df05c9d9282a33084fbb03e20cfddc9edb6529a43efac41fbc8`
  - `tokenizer32k.json` (`2,269,396 B`): `sha256=024cfb19cbd9dbc0ce0f4a7f991e2a18d5ce00c3da9d717b60d3dad69c20a0de`
- *(Minor note: in `corpus_samples.log`, samples 6–9 duplicated 1–4 because the preview picker re-iterated `val_docs[0..]` without skipping already-picked indices; the actual `train.tokens.u16` corpus is 100% BLAKE2b-deduplicated.)*

---

## 4. `d_model <= 512` Trunk Scaling Audit (for `P5-C` `d=768/1024`)

Exact hardcoded `512` limits located for Phase 5C trunk scaling (currently `d=512, 12 blocks` leaves `~10–13 GB` VRAM idle on RTX 4090):
- **`uor_r4_gate1.cu`:** `~12` static SMEM arrays (`sh_red[512]`, `sh_q[512]`, `s_hid[512]`, `s_exp_out[512]`, `s_y[512]`, `s_g[512]`, `s_dc[512]`, `s_dhid[512]`, `s_act[512]`, `s_din[512]`, `s_dv[512]`, `s_a[512]`, `s_hq[512]`) + `block=(d_model,1,1)` launch assumptions at lines `227` and `1371`.
- **`uor_r4_p13_native.cu`:** `3` kernel blocks (`s_hid[512]/s_exp_out[512]` at `6079`, `s_x[512]/s_y[512]` at `6189`, `s_dc[512]/s_din[512]` at `6460`, plus `s_ro_vec[512]` at `8587` — fine when `ro_dim=256`).
- **`gate1.rs`:** `b1` guard at line `5115-5116` (`inter > 256 || d > 512`) and input-grad guard at lines `5119-5120` (`s_inter > 512 || d > 512`), plus `B2_TOK_SH` comment at line `1284`.

---

## 5. Archived Log Checksums (`experiments/wick-logs/p5b-teachers-corpus/`)
- `build_corpus_p5.log`: `f92444b814118bfd151adecb21445ecdfbcc6f3f3b298e265e2f2d384a2b5e44`
- `corpus_samples.log`: `292a01bedf696c0339a0a19522af5bba0702e16885851310478377d228ab3fd8`
- `manifest.txt`: `eeb32961e1303b307bfe49424405ccafcb49549aeba64eec7b84be9acd13e3d8`
- `muse_prefix_check.log`: `498fcd5004d52ca5c2ebdc89da1638474d28bf6708acb38f619d0859a1d3ea5f`
- `muse_prose_smoke.log`: `b93a53e417b7117532ee416d69a3a1f51a8b538742ed5cab7e0cf45c403e994c`
- `muse_seed32.log`: `42b4b69b66dc40f902a6c3ca574f5ecf5298c245b8e8ba20590be6c66c6e11f6`
- `muse_seed_rest.log`: `a2894ff4ebdf9efa7bc04b5026eddd0460d2a8b67b679ea101e64d557c6425dc`
- `qwen4_prefix_nll.log`: `ffe4e33a1bc3275b2bfa35b3760be67cdd2c02004818eb66a64ce9cd83139dcc`
- `qwen4_seed32.log`: `188d1293987f4bfec31eea67f7781a7101ef9ef63d17c75b1cd50d8648046963`
- `qwen4_smoke.log`: `64185933d3ef95add518d9a44200073647397725dc1adc28eee45085f2be8ab0`
