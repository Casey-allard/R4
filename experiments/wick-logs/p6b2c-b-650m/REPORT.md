# Milestone `P6-B2c-B` (Option B) Report — Full-Corpus `647.17M` Unique Tokens on `10b_s3b d=2048, ro_dim=2048`

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1, 2, 3, 4, 5, and 6** — completes a **`98.9%` 1-epoch pass across `corpus_p5_clean`** (`188.42M → 647.17M` unique tokens, `total_steps=176,000`, `10 hr 34 min` inside the `≤ 1-day` RTX 4090 budget) on our native **`10b_s3b` (`37.75B` addressable, `255.6 MiB`) `d=2048, ro_dim=2048` All-5-Pillars** model, driving matched `n=13,156` validation down **`3.6365 → 3.3919 → 3.2695` NLL (`~1.401` derived `est_BPB`, `Top1 40.24%`)**.
- **Line 2 (Fidelity):** **`NATIVE`** — zero softmax / zero exp / zero float at serve time, exact `GPU == CPU == disk == contract-ref == Node WASM SIMD128` bit-parity (**`WO04_WICK_ALL_PASS`** on `wick`, `0x2e38bb8b8df505a3`, `csr topk=0` full readout path, `r1-zero` **`0xbee16f5a6dd04a4d`** exact).
- **Line 3 (Next native step):** **`P6-B2d`** — **`Muse-Glimmer-1.5-30B`** compiler-verified RLVR + repetition/EOS discipline (and diagnose why greedy `argmax` still loops at `~1.401` derived `est_BPB` / `40.24%` Top-1, including checking lightweight integer repetition-penalty / `top-k` decoding & trunk/gradient scale stability) targeting non-looping English prose and `pass@1 > 0`.

---

## 1. Full-Corpus `112,000`-Step (`+458.75M` Fresh Tokens) Training Trajectory (`p6b2c_b_train.log`, `peak_vram_650m.log`)

- **Run config (zero source edits, `main @ fda545483`):** Resumed `p6b2c_a_10b_s3b_190m.uor-lut` at `start_cursor=188,416,000` on `corpus_p5_clean` (`654,250,223` train / `2,000,000` disjoint val tokens), `batch=8 × seq=512` (`4,096 tok/step`), `steps=112,000` (`458.75M` fresh tokens → `next_cursor=647,168,000`, `total_steps=176,000`), `--lr 0.0005`, `--router-ema`, `--clip-norm 1`, `--train-csr-centroids`, `--eval-every 8000`, `--save-every 16000`.
- **Rung-2 Baselines (`n=1,573,189`):** Uniform `NLL=10.397 BPB=4.455` · Unigram `NLL=7.552 BPB=3.236` · Bigram `NLL=5.235 BPB=2.243 Top1=18.16%`.
- **Runtime & Hardware:** **`38,061.5s` (`10 hr 34 min 21.5 s`)**, **`12,053 train tok/s`** (`339.83 ms/step`), **`PEAK_VRAM_MIB=20398`** (`83.0%` of `24,564 MiB` RTX 4090), **`overflow_groups=0`**, `next_cursor=647,168,000`.

| Step (Total) | Cum. Fresh Tok | Train NLL (`Top1`) | **Val NLL** (`n=26,144`) | **Val `est_BPB`** | vs Unigram / Bigram BPB | **Val `Serve_Top1`** | `H4_alive` | `route_entropy` (`min`) |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `0` (`64k`) *(`TRAIN`/`P0` @ `1`)* | `188.4M` | `2.9769` (`47.28%`) | `3.5036` | `1.501` | — | `37.87%` | `171.9/240` | `0.8462` (`0.6275`) |
| `8,000` (`72k`) | `221.2M` | `3.3144` (`40.93%`) | `3.5175` | `1.507` | `-1.728 / -0.736` | `37.80%` | `173.9/240` | `0.8369` (`0.4670`) |
| `16,000` (`80k`) | `254.0M` | `3.1813` (`38.23%`) | `3.5184` | `1.507` | `-1.728 / -0.735` | `37.95%` | `172.2/240` | `0.8372` (`0.4803`) |
| `24,000` (`88k`) | `286.7M` | `3.3718` (`40.57%`) | `3.5012` | `1.500` | `-1.735 / -0.743` | `38.31%` | `172.4/240` | `0.8352` (`0.4663`) |
| `32,000` (`96k`) | `319.5M` | `3.5231` (`38.00%`) | `3.4863` | `1.494` | `-1.742 / -0.749` | `38.30%` | `173.2/240` | `0.8336` (`0.4587`) |
| `40,000` (`104k`) | `352.3M` | `4.1452` (`30.78%`) | `3.4600` | `1.482` | `-1.753 / -0.760` | `38.50%` | `172.2/240` | `0.8334` (`0.4383`) |
| `48,000` (`112k`) | `385.0M` | `3.8018` (`34.56%`) | `3.4709` | `1.487` | `-1.748 / -0.756` | `38.44%` | `167.7/240` | `0.8345` (`0.4699`) |
| `56,000` (`120k`) | `417.8M` | `3.4495` (`36.29%`) | `3.6073` | `1.546` | `-1.690 / -0.697` | `36.51%` | `186.3/240` | `0.8298` (`0.4498`) |
| `64,000` (`128k`) | `450.6M` | `3.7344` (`34.07%`) | `3.4634` | `1.484` | `-1.752 / -0.759` | `38.64%` | `168.7/240` | `0.8358` (`0.4281`) |
| `72,000` (`136k`) | `483.3M` | `3.3990` (`40.39%`) | `3.4245` | `1.467` | `-1.768 / -0.776` | `39.11%` | `170.0/240` | `0.8324` (`0.4361`) |
| `80,000` (`144k`) | `516.1M` | `3.3991` (`37.39%`) | `3.4139` | `1.463` | `-1.773 / -0.780` | `39.49%` | `171.3/240` | `0.8332` (`0.4441`) |
| `88,000` (`152k`) | `548.9M` | `3.5070` (`37.34%`) | `3.4014` | `1.457` | `-1.778 / -0.785` | `39.65%` | `171.0/240` | `0.8333` (`0.4506`) |
| `96,000` (`160k`) | `581.6M` | `3.0849` (`45.47%`) | `3.3902` | `1.453` | `-1.783 / -0.790` | **`39.86%`** | `169.4/240` | `0.8328` (`0.4518`) |
| `104,000` (`168k`) | `614.4M` | `3.5558` (`36.48%`) | `3.3819` | `1.449` | `-1.787 / -0.794` | `39.79%` | `171.2/240` | `0.8338` (`0.4663`) |
| `112,000` (`176k`) | `647.2M` | `3.5714` (`35.02%`) | **`3.3796`** | **`1.448`** *(export `1.4480`)* | **`-1.788 / -0.795`** | `39.80%` | `169.9/240` | `0.8328` (`0.4546`) |

- **Stability & diagnostic observations:**
  - Across all `29` logged `[TRAIN]` / `[P0]` lines (4k cadence), `H4_alive` spanned **`167.7–186.3/240`** and `route_entropy` spanned **`0.8257–0.8462`** (minimum `0.8257` at `step=52,000`).
  - Transient mid-run bump at `step=56,000` (`val_nll=3.6073`, `H4_alive=186.3/240`, `b9_max|hmem|` spiked to `1712`), followed by `carrier_rms` jumping from `117.7` (`56k`) → `238.8` (`64k`) and holding `~246–248` through `112k`; validation cleanly recovered by `step=64,000` (`3.4634`) and descended smoothly through `step=112,000` (`3.3796`, `sat=0.00%`, `overflow_groups=0`).
  - `grad_norm mean` drifted upward (`13.73` @ `8k` → **`23.50`** @ `112k`; full-run 4k-cadence peak **`max=83.20` @ `92k`**, also `77.23` @ `60k` and `68.99` @ `100k`; `clipped=4000/4000` on every 4k window from `8k..112k`, `3999/3999` @ `4k`, `1/1` @ `1`).
  - `XRAY step=112000`: `embed_rms=143.8 | carrier_rms=247.6 | carrier_mean=-6.2 | b9_max|hmem|=1218 (sat=0.00%) | b9_max|w_conv|=0.521 | b9_max|w_sh_out|=2.000 | b9_q/k_sc=70.5/33.0 | b9_v/g_sc=76.5/2048.0 | b9_up_sc=255.7 | b9_dn_sc=26.4 | voc_sc=35.9`. *(Note: `b9_g_sc=2048.0` is the unused legacy flat-router `w_gate` placeholder under `--moe-2i2i`.)*
- **Export integrity (`p6b2c_b_10b_s3b_650m.uor-lut`):**
  - `268,050,432 B` (`255.6 MiB`), `2,457,600` groups equal `Q(shadow)`, `0` keep resumed planes, `0` stray, `overflow_groups=0`.
  - `[CSR-SUPERVISED] V=32768 topk=8 samples=4096 | cell_recall=77.32% -> 99.76% (delta=+22.44%)`.
  - Checkpoints on `wick`: `step16000` (`0x6ff79bf326bf7a42`), `step32000` (`0x59d05aca24ad53ba`), `step48000` (`0xf075d03a3743b9f2`), `step64000` (`0x34e6d03451cbf9ce`), `step80000` (`0xf91bae3496712c1c`), `step96000` (`0xfb1d2c9e93485182`), pre-CSR `step112000` (`0xa436d21dfc5c60e0`), final post-CSR **`0x2e38bb8b8df505a3`** (all exact `GPU == CPU == disk`).

---

## 2. Matched `n=13,156` Held-Out Validation Progression (`P6-B2b → P6-B2c-A → P6-B2c-B`)

| Milestone | Unique Tokens | Full Val NLL | Delta NLL | Full `Top1` | `CSR topk=8` Agree (`Speedup`) | `CSR topk=16` Agree (`Speedup`) |
|---|---:|---:|---:|---:|---|---|
| `P6-B2b` *(external prior report)* | `24.58M` (`2` ep) | `3.6365` | — | `35.62%` | `84.68%` (`80.72×`) | `92.21%` (`44.82×`) |
| `P6-B2c-A` *(external prior report)* | `188.42M` | `3.3919` | `-0.2446` | `38.61%` | `83.60%` (`83.39×`) | `91.32%` (`47.28×`) |
| **`P6-B2c-B` (`eval_csr_650m.log`)** | **`647.17M` (`98.9%`)** | **`3.2695`** | **`-0.3670` total** (`-0.1224` vs `A`) | **`40.24%`** (`+4.62 pp`) | `79.20%` (`79.69×`, `3.34M tok/s`) | `88.09%` (`45.31×`, `1.90M tok/s`) |

*(Note: Full `3.2695` NLL uses `eval_csr_650m.log` exact slice `tokens=16384 active=13156`, `full_readout_time=390.97ms`, `topk=8` `csr_Top1=33.86%` @ `4.91ms`, `topk=16` `csr_Top1=36.67%` @ `8.63ms`.)*

---

## 3. Serving, Coding `pass@1`, Prose, Native-Template & Regression Verification

| Check | Log | Result |
|---|---|---|
| **`contract-ref` + live `WO-04`** | `contract_650m.log`, `wo04_650m.log` | **`WO04_WICK_ALL_PASS`** · `0x2e38bb8b8df505a3` (`header == WASM`, `csr=true(topk=0)` full readout path) · `5/5` `tok_match=true` & `char_match=true` · `wasm_vs_scalar_32tok` exact (`171.17` vs `5.81 tok/s` = **`29.44×`**) · `2/2` planted defects caught |
| **`r1-zero` (`V11-F` regression)** | `r1_zero.log` | **`0xbee16f5a6dd04a4d`** exact (`GPU==CPU==disk`, `overflow_groups=0`, `0 stray`, `val_nll=6.9549`) |
| **Compiler-Verified `pass@1` (`30` held-out tasks)** | `eval_code_and_prose_650m.log`, `eval_code_650m.json` | **`0/30` (`0%`)** — `node: 0/10`, `python: 0/10`, `rustc: 0/10` (`22.23s`) |
| **Raw Greedy Prose Health** | `eval_code_and_prose_650m.log` | **`collapse=3/5`** (same count as `P6-B2c-A`, improved vs `5/5` in `P6-B2b`) |
| **Native-Template Probe (`<|bos|>User:\n...\nAssistant:\n`)** | `eval_native_template_650m.log` | **`0/5` coherent/non-looping** (all hit `tok=96 stop=len`) |

### Honest Verbatim Sample Outputs (Zero Spin)
- **`eval_pass1_live.mjs` (`eval_code_and_prose_650m.log`):**
  - `[PROSE COLLAPSE] "The quick brown fox"` → `" is a small, and a small, a small, and a small, a small, a small, a small, a small, a smal"` (`rep=2, bi=0.097`)
  - `[PROSE COLLAPSE] "What is the capital of France?"` → `"\nThe most important is the most important in the world is the most important in the world."` (`rep=1, bi=0.134`)
  - `[PROSE COLLAPSE] "Explain the Hopf fibration."` → `"\nThe first of the first-fat is the second-fat is the second-fat.\nThe second-fat is the sec"` (`rep=1, bi=0.238`)
  - `[PROSE OK] "Write a short poem about the sea."` → `"\n\n### 1. The main function of the 1960\n\n```\n\nThe `calm` is the first line of the 1960. The"` (`rep=3, bi=0.561`)
  - `[PROSE OK] "In mathematics, a prime number is"` → `" a prime number, and a prime number is a prime number, and a prime example of a prime, a i"` (`rep=4, bi=0.341`)
- **Native-template (`eval_native_template_650m.log`):**
  - `[NATIVE qa_france]`: `"The main function is **The **Russian** is **Rose**. It is **Rose**. It is **Rose**..."` (`tok=96 stop=len`)
  - `[NATIVE prose_poem]`: `"### 1. **The “Better”** — **“Better”** — **“Better”** — ..."` (`tok=96 stop=len`)
  - `[NATIVE code_py]`: ```` "```python\ndef add(a, a,b, b):\n    a,b,c,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d,d" ```` (`tok=96 stop=len`)
- **Honest Assessment:** Full-corpus scaling drove **`val_nll` steadily down `3.6365 → 3.3919 → 3.2695` (`-0.3670` NLL, `40.24%` Top-1)** in `255.6 MiB` (`WO04_WICK_ALL_PASS`, `overflow_groups=0`). However, **pure greedy `argmax` on a `255.6 MiB` `10`-block model trained on raw next-token CE still attracts into repetition loops and scores `pass@1 = 0/30`**. **No weights uploaded to HuggingFace/WebStudio.** `P6-B2d` should test **`Muse-Glimmer-1.5-30B` compiler-verified RLVR + repetition/EOS discipline** alongside integer decoding checks (e.g., exact repetition penalty / `top-k` vs greedy `argmax`) and deeper/better-conditioned scaling.

---

## 4. Artifact & Log Checksums (`experiments/wick-logs/p6b2c-b-650m/`)
- `contract_650m.log`: `dd778827730b4c5d759665e36af36311587a24847143eee57e0ff78ef6ff3d8b`
- `eval_code_650m.json`: `2a2ac8a3044ed41ee66f7bb3fee38e0a28d38ef1477ec17d4b5bd811ffdeeba8`
- `eval_code_and_prose_650m.log`: `c0baee7f6cc7c7f33cc7e88d80ed0c1dcc1c65fd0b18ad273341413466cc6957`
- `eval_csr_650m.log`: `e82ef40c079a83d5af5d1797fb99d12fe472a85f7b7168a9019db57a71b930e8`
- `eval_native_template_650m.log`: `1422f471ec0ad14710a7c45bc6c30cade91df6cfac633e61b6d5fa672d47db88`
- `p6b2c_b_train.log`: `28366491137ce7d273b564b91a717da1225a886b747f8cd7b355c71b05f16463`
- `peak_vram_650m.log`: `33e3904921409a8e6ca8d09c676da48c192259c0eaf0d1e2113bfa7b9c4d389d`
- `r1_zero.log`: `21bbdd0dc3093da5fda093e0e8c81f1d66c10971f121ed53954416728455bd32`
- `wo04_650m.log`: `a163c3d052786a76822dde0072d7125d65a54c790cb646a70a8e1893c4577326`

*Independent audit (`r4-verifier-auditor`): **`VERDICT: PASS WITH NITS`** — 9/9 SHA-256 exact, zero tracked source edits, zero blockers, all 5 nits resolved above (4k-cadence `grad_norm max=83.20 @ 92k`, `route_entropy min=0.8257 @ 52k`, derived `~1.401 est_BPB` label, `10 hr 34 min` rounding, and `step=56k` `b9_max|hmem|=1712` / `carrier_rms 117.7→238.8` stability note).*
