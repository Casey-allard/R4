# Milestone `P6-B2c-A` (Option A) Report — `+163.84M` Fresh `corpus_p5_clean` Tokens on `10b_s3b d=2048, ro_dim=2048`

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1, 2, 3, 4, 5, and 6** — fixes `--resume --direct-readout` shape validation (`gate1.rs`), unlocks a **`+42.6%` sustained / `+45.5%` peak RTX 4090 throughput lift** via `batch=8 × seq=512` (`8,488 → 12,100` avg / `12,352` peak tok/s), and scales our native **`10b_s3b` (`37.75B` addressable, `255.6 MiB`) `d=2048, ro_dim=2048` All-5-Pillars** model from `24.58M` → **`188.42M` unique `corpus_p5_clean` tokens** (`cursor 24,576,000 → 188,416,000`), lowering matched `13,156`-token val NLL from **`3.6365 → 3.3919` (`-0.2446` NLL, `Top1 35.62% → 38.61%`)**.
- **Line 2 (Fidelity):** **`NATIVE`** — zero softmax / zero exp / zero float at serve time, exact `GPU == CPU == disk == contract-ref == Node WASM SIMD128` bit-parity (**`WO04_WICK_ALL_PASS`** on `wick`, `0x774ceab93874459c`, `r1-zero` **`0xbee16f5a6dd04a4d`** exact).
- **Line 3 (Next native step):** **`P6-B2c-B` (Option B)** — train across the remaining **`+465.8M` fresh `corpus_p5_clean` tokens** (now `~10.7 hrs` at `12.1k tok/s`), followed by compiler-verified **`Muse-Glimmer-1.5`** RLVR & repetition/EOS discipline targeting non-looping English prose and `pass@1 > 0`.

---

## 1. `--resume --direct-readout` Fix, `0`-Step Parity & `batch=4/6/8` Speed Sweep (`build.log`, `probe_resume0.log`, `probe_b*.log`)

- **Source change (`uor-r4-native/crates/uor-r4-cuda-train/src/gate1.rs:4406-4428`):** Validated `loaded.base.direct_readout == direct_readout` and applied the matching empty `ro_proj` + `(vocab, ro_dim)` `vocab_rows` configuration to the v10 resume shape skeleton. **`0` CUDA/serving-kernel edits**; `build.log`: **`0` Rust warnings**.
- **`0`-step resume parity (`probe_resume0.log`):** Loaded `p6b2b_10b_s3b_24k.uor-lut` (`mem_mode=10, weight_code=tile4, moe_2i2i=true, prev_steps=24000, start_cursor=24576000`): `VAL step=0 NLL=3.6366` (`est_BPB=1.558, Serve_Top1=35.73%`), `2,457,600` groups equal `Q(shadow)`, `0` stray, `overflow_groups=0`, `GPU==CPU==disk parity=0xa9139570a531df8e` (exact match to `.step24000.uor-lut`).

| Batch (`seq=512`) | `tok/step` | `TRAIN step=10` `tok/s` | `P13-SPEED` avg (incl. val) | `PEAK_VRAM_MIB` | `VAL step=0 → 10` NLL (`n`) | `overflow_groups` |
|---:|---:|---:|---:|---:|---|---:|
| `4` | `2,048` | `8,488` | `6,434` | `15,882` | `3.6366 → 3.6488` (`13,156`) | `0` |
| `6` | `3,072` | `10,661` | `7,788` | `18,226` | `3.7374 → 3.7384` (`19,467`) | `0` |
| **`8` (selected)** | **`4,096`** | **`12,352`** | **`8,696`** | **`20,398`** | `3.7632 → 3.7595` (`26,144`) | **`0`** |

*(Different `VAL step=0` across `batch=4/6/8` reflects the larger 8-batch evaluation slice `n=13,156 / 19,467 / 26,144`, not a weight difference.)*

---

## 2. Sustained `40,000`-Step (`+163.84M` Fresh Tokens) Training Trajectory (`p6b2c_a_train.log`, `peak_vram_190m.log`)

- **Run config:** Resumed `p6b2b_10b_s3b_24k.uor-lut` at `start_cursor=24,576,000` on `corpus_p5_clean` (`654,250,223` train / `2,000,000` disjoint val tokens), `batch=8 × seq=512` (`4,096 tok/step`), `steps=40,000` (`163.84M` fresh tokens → `next_cursor=188,416,000`, `total_steps=64,000`), `--lr 0.0006`, `--router-ema`, `--clip-norm 1`, `--train-csr-centroids`, `--save-every 8000`.
- **Rung-2 Baselines (`n=1,573,189`):** Uniform `NLL=10.397 BPB=4.455` · Unigram `NLL=7.552 BPB=3.236` · Bigram `NLL=5.235 BPB=2.243 Top1=18.16%`.
- **Runtime & Hardware:** **`13,540.8s` (`3 hr 45 min 41 s`)**, **`12,100 train tok/s`** (`338.52 ms/step`), **`PEAK_VRAM_MIB=20398`** (`83.0%` of `24,564 MiB` RTX 4090), **`overflow_groups=0`**, `next_cursor=188,416,000`.

| Step (Total) | Fresh Tok | Train NLL (`Top1`) | **Val NLL** (`n=26,144`) | **Val `est_BPB`** | vs Unigram / Bigram BPB | **Val `Serve_Top1`** | `H4_alive` | `route_entropy` (`min`) |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `0` (`24k`) *(`TRAIN`/`P0` @ step `1`)* | `+0.0M` | `3.3919` (`37.51%`) | `3.7632` | `1.612` | — | `34.88%` | `190.9/240` | `0.8450` (`0.7089`) |
| `4,000` (`28k`) | `+16.4M` | `3.8706` (`34.51%`) | `3.7071` | `1.588` | `-1.647 / -0.654` | `35.49%` | `194.0/240` | `0.8748` (`0.6215`) |
| `8,000` (`32k`) | `+32.8M` | `4.2273` (`29.15%`) | `3.6729` | `1.574` | `-1.662 / -0.669` | `35.92%` | `194.4/240` | `0.8753` (`0.6219`) |
| `12,000` (`36k`) | `+49.2M` | `3.4516` (`39.78%`) | `3.6421` | `1.560` | `-1.675 / -0.682` | `36.29%` | `199.8/240` | `0.8790` (`0.6005`) |
| `16,000` (`40k`) | `+65.5M` | `4.0262` (`31.28%`) | `3.6131` | `1.548` | `-1.688 / -0.695` | `36.72%` | `195.1/240` | `0.8769` (`0.6127`) |
| `20,000` (`44k`) | `+81.9M` | `4.1054` (`31.70%`) | `3.5826` | `1.535` | `-1.701 / -0.708` | `37.04%` | `194.4/240` | `0.8729` (`0.6288`) |
| `24,000` (`48k`) | `+98.3M` | `3.6097` (`33.80%`) | `3.5717` | `1.530` | `-1.705 / -0.712` | `37.36%` | `172.5/240` | `0.8348` (`0.4786`) |
| `28,000` (`52k`) | `+114.7M` | `3.8180` (`31.85%`) | `3.5346` | `1.514` | `-1.721 / -0.728` | `37.51%` | `173.3/240` | `0.8395` (`0.4931`) |
| `32,000` (`56k`) | `+131.1M` | `3.6602` (`36.19%`) | `3.5191` | `1.508` | `-1.728 / -0.735` | `37.81%` | `172.8/240` | `0.8382` (`0.4952`) |
| `36,000` (`60k`) | `+147.5M` | `3.9655` (`31.07%`) | `3.5107` | `1.504` | `-1.731 / -0.739` | `37.86%` | `170.3/240` | `0.8371` (`0.4836`) |
| `40,000` (`64k`) | `+163.8M` | `3.3842` (`40.40%`) | **`3.5048`** | **`1.502`** *(export `1.5016`)* | **`-1.734 / -0.741`** | **`37.94%`** | `173.9/240` | `0.8374` (`0.4816`) |

- **Router / scale diagnostics to watch in Option B (`P6-B2c-B`):**
  - Across all 21 logged `[TRAIN]` lines, `H4_alive` spanned **`170.3–199.8/240`** (dropping from `194.4 → 172.5/240` and `route_entropy` `0.8729 → 0.8348` between steps `20k` and `24k`, then holding steady **`170.3–174.1/240`** including `step=34000: 174.1/240`).
  - `XRAY step=40000`: `embed_rms=147.3 | carrier_rms=135.2 | carrier_mean=-7.4 | b9_max|hmem|=728 (sat=0.00%) | b9_max|w_conv|=0.426 | b9_max|w_sh_out|=2.000 | b9_q/k_sc=81.6/47.6 | b9_v/g_sc=101.2/2048.0 | b9_up_sc=211.3 | b9_dn_sc=25.5 | voc_sc=43.0` (note `b9_g_sc=2048.0` hit the gate-scale ceiling).
- **Export integrity (`p6b2c_a_10b_s3b_190m.uor-lut`):**
  - `268,050,432 B` (`255.6 MiB`), `2,457,600` groups equal `Q(shadow)`, `0` keep resumed planes, `0` stray, `overflow_groups=0`
  - `[CSR-SUPERVISED] V=32768 topk=8 samples=4096 | cell_recall=80.15% -> 99.66% (delta=+19.51%)`
  - Pre-CSR `.step40000.uor-lut` parity: `0x8f5141a9f65cfb10`; final post-CSR `p6b2c_a_10b_s3b_190m.uor-lut` parity: **`0x774ceab93874459c`** (both exact `GPU == CPU == disk`).
  - Intermediate checkpoints saved cleanly on `wick`: `step8000` (`0xb7bea34affb1cd54`), `step16000` (`0x603168b6decccfb4`), `step24000` (`0xf687a2bc6411e88d`), `step32000` (`0x06b834d6080690c1`), `step40000` (`0x8f5141a9f65cfb10`).

---

## 3. Serving, CSR Recall, Coding `pass@1`, Prose & Native-Template Verification

| Check | Log | Result |
|---|---|---|
| **`contract-ref` + live `WO-04`** | `contract_190m.log`, `wo04_190m.log` | **`WO04_WICK_ALL_PASS`** · `0x774ceab93874459c` (`header == WASM`, `csr topk=0` full readout path) · `5/5` `tok_match=true` & `char_match=true` · `wasm_vs_scalar_32tok` exact (`170.76` vs `5.60 tok/s` = **`30.51×`**) · `2/2` planted defects caught |
| **CSR Readout Recall (`V=32,768`, `n=13,156`, same slice as `P6-B2b`!)** | `eval_csr_190m.log` | Full: **`NLL=3.3919` (`-0.2446` vs `P6-B2b` `3.6365`!), `Top1=38.61%` (`+2.99 pp` vs `35.62%`!)** (`389.16 ms`) · **`topk=8`:** `83.60%` agree, `Top1=32.72%`, **`4.67 ms` (`3.51M tok/s`, `83.39×`)** · **`topk=16`:** `91.32%` agree, `Top1=35.12%`, **`8.23 ms` (`1.99M tok/s`, `47.28×`)** |
| **`r1-zero` (`V11-F` regression)** | `r1_zero.log` | **`0xbee16f5a6dd04a4d`** exact (`GPU==CPU==disk`, `overflow_groups=0`, `0 stray`, `val_nll=6.9549`) |
| **Compiler-Verified `pass@1` (`30` held-out tasks)** | `eval_code_and_prose_190m.log`, `eval_code_190m.json` | **`0/30` (`0%`)** — `node: 0/10`, `python: 0/10`, `rustc: 0/10` (`21.09s`) |
| **Raw Greedy Prose Health** | `eval_code_and_prose_190m.log` | **`collapse=3/5`** (improved from `5/5` in `P6-B2b`, though phrase repetition remains) |
| **Native-Template Probe (`<|bos|>User:\n...\nAssistant:\n`)** | `eval_native_template_190m.log` | **`0/5` coherent/non-looping** (all hit `tok=96 stop=len`; `code_py` opened ```` ```python\nimport sys\nimport sys\n\ndef solve(): ```` boilerplate) |

### Honest Verbatim Sample Outputs (Zero Spin)
- **`eval_pass1_live.mjs` (`eval_code_and_prose_190m.log`):**
  - `[PROSE OK] "The quick brown fox"` → `"-sensitive, and the world’s most important. The most important thing is to be a bit of a b"` (`rep=1, bi=0.308`)
  - `[PROSE COLLAPSE] "What is the capital of France?"` → `"\nThe capital of the capital of the capital of the capital of the capital of the capital of"` (`rep=1, bi=0.068`)
  - `[PROSE COLLAPSE] "Explain the Hopf fibration."` → `"\nThe first step is to be a bit of the first step. The second step is to be a bit of the se"` (`rep=1, bi=0.213`)
  - `[PROSE OK] "Write a short poem about the sea."` → `"\n\n**The `main`` is a `numpy` is a `n` is a `n` is a `n` is a `n` is a `n` is a `n` is a `n"` (`rep=2, bi=0.276`)
  - `[PROSE COLLAPSE] "In mathematics, a prime number is"` → `" a number of years of the first time.\nThe second is the second largest and largest number "` (`rep=1, bi=0.237`)
- **Native-template (`eval_native_template_190m.log`):**
  - `[NATIVE qa_france]`: `"**The **factorial** is **factorial** is **factorial** is ..."` (`tok=96 stop=len`)
  - `[NATIVE prose_poem]`: `"**Title:**\n\n**Title:**\n**Title:**\n..."` (`tok=96 stop=len`)
  - `[NATIVE code_py]`: ```` "```python\nimport sys\nimport sys\n\ndef solve():\n    data = list(map(int, int, int):\n    data = list(map(int, int) for a, b)..." ```` (`tok=96 stop=len`)
- **Assessment:** Strict, non-saturated scaling across `163.84M` fresh tokens (`3.6365 → 3.3919` NLL / **`-0.2446`**, `35.62% → 38.61%` Top-1 on the exact same `13,156`-token slice, `collapse 5/5 → 3/5`, `83.39×` CSR readout speedup, `WO04_WICK_ALL_PASS`). Pure greedy generation still loops on markdown/boilerplate cycles and **`pass@1` remains `0/30`**. **No weights uploaded to HuggingFace/WebStudio** — ready for **`P6-B2c-B` (Option B: remaining `+465.8M` fresh tokens at `12.1k tok/s` ≈ `10.7 hrs`, then `Muse-Glimmer-1.5` RLVR)**.

---

## 4. Artifact & Log Checksums (`experiments/wick-logs/p6b2c-a-190m/`)
- `build.log`: `93f2411701f616e0036ed93094007ea41bfc6c24966b9e60868b2b996419de79`
- `contract_190m.log`: `e14640900af643bf646e9780e75797fab784338ccacb5fec7f2ca4aa9e75a0ab`
- `eval_code_190m.json`: `72ad286798aeb532d1415bbf5342fc795dccf2dcdef9e15cd28cdd8ee0f72442`
- `eval_code_and_prose_190m.log`: `f89b3e7a3eb2fa8db0db93befc8b07664dbe254960c005813d769737b4ffd999`
- `eval_csr_190m.log`: `9934bda7e213d79fae65b90689f284c0112fa793ca67561b55d8d2b55d8eba66`
- `eval_native_template_190m.log`: `2fb529530e383e2c714623a64dd6342bb0e1f54dccfa8dcfd2ab911c94412a5c`
- `p6b2c_a_train.log`: `135f871e3017381cc05c22ec977eaecbf13d2d0bc2d05a46324c1ea2dfe71fde`
- `peak_vram_190m.log`: `4597c83d7bae1c59ba89196c42b2abd1563ab40821c53595ea9d89ea6c3422c9`
- `probe_b4.log`: `9569124f30c3d2daa8bd5d6672c6f28a516b13fcc71309cf103b851554d67edb`
- `probe_b4_vram.log`: `c0476ef53f77a44c0242278f34bd720d25526c53e2d851172e17e5f8f32464f9`
- `probe_b6.log`: `745bf940b0731dffb35203e5a9169293a1bdc7c296678ba0146b04366a3cf317`
- `probe_b6_vram.log`: `a38ee42263fc1cfe7ff672027172910e28040bc0d7dad33e34e07d377401a35c`
- `probe_b8.log`: `e42478c6a0144a1b5e7758eb58bcef9eba83f129637a0dd2511c89913a85e449`
- `probe_b8_vram.log`: `5acc5fb590f383e7f6a3cc26dbb706dfcdd91c2036a0d7bd3375ac8158fa8dd6`
- `probe_resume0.log`: `090da7cb96ab062e9207ae77e3f7fac50497e065379814ed667edea17b0b2503`
- `r1_zero.log`: `e5c1fa64a3db661b5e82994e356cb445c2efcca8e0b59af3eefd0a8a651cc5d5`
- `wo04_190m.log`: `f3a0d0d53ced977f52c0550b9115dce36367c7ce883629a3299970fc24ae5cd4`

*Independent audit (`r4-verifier-auditor`): **`VERDICT: PASS WITH NITS`** — 17/17 SHA-256 exact, zero blockers, scoped diff (`gate1.rs` 23 insertions, zero CUDA/serving-kernel edits), all 6 precision nits resolved above (`+42.6%` avg / `+45.5%` peak, `Node WASM SIMD128` shorthand, `gate1.rs:4406-4428`, `step=0`/`step=40000` labels, `step=34000` `174.1/240`, duplicated `import sys`).*
