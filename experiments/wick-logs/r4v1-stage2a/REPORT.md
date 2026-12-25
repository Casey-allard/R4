# R4-v2 Stage-2A Report: Sole Interior FFN `2T(24)` `UOR-ADDR` MoE + SubLN/ReGLU + `R4-Corpus-v2` (`50M` Tokens)

> **Date:** 2026-12-25 | **Host:** `wick` (RTX 4090 24 GB) | **Source:** `scripts/lane2/uor_r4v2_moe_native.cu`, `scripts/lane2/build_r4_corpus_v2.mjs`
> **Mandatory 3-Line North-Star Alignment Check:**
> - **Pillars:** Pillars 1, 2, 3, 4, 5, 6 (pure `1P`/`2P` + `S³` Wigner-D `D¹+D²` + `V11-F 64×64` + `Cl⁺(0,6)` 64-frame + sole interior FFN `2T(24)` `0.50 bpw` codebook-native `UOR-ADDR` `Cl⁺(0,6)` `8×8` MoE + SubLN/ReGLU + `R4-Corpus-v2` `Qwen4-35B` distillation).
> - **Status:** `NATIVE` (Law 0 canonical: `< 1 GB`, `≤ 128 KiB/tok`, `0` FP / `0` softmax at serve, Engram OFF).
> - **Next native step:** Fix Upper-R4 `mu0..3` routing diversity (`9–14/24` on small val) + nested `2T(24) → 2I(120)` coset expansion, upgrade `R4-Corpus-v2` → `R4-Corpus-v3` (heavier `Reason` & `Chat`, which lag median `2.5225` by `+27.9%` / `+39.5%`), and scale to `250M → 2B–5B` tokens + `Muse-1.5` RLVR.

---

## 1. Law 0 Serve Budget & Gate 1 Verification (`r4v2_nvcc.log`, `r4v2_verify.log`)

- **Model:** `159,985,664` trainable params (`159.99 M`, **`-37.7%`** vs Stage-1 `256.96 M`).
- **Serve package (exact formula):** **`71,357,696 B` (`68.05 MiB`, `0.066 GiB << 1.000 GiB`)** (`-16.79 MiB` vs Stage-1 `84.84 MiB`).
  - `Emb 2P`: `33,619,968 B` (`32.06 MiB`) | `Readout PQ+2P`: `11,154,688 B` (`10.64 MiB`)
  - `8` phys `1P` blk (`R_ATTN=1024, HD=64, S_INTER=512,0×6,512 + Wigner-D + SubLN`): `18,505,984 B` (`17.65 MiB`)
  - `16` `Cl⁺(0,6)` rtr: `528,384 B` | Shared `K=16,384` INT8 Codebook: `1,048,576 B` (`1.00 MiB`)
  - `4×` up `2T(24)` `UOR-ADDR` MoE (`r=112, K=2, 0.50 bpw`): `4,211,072 B` (`4.02 MiB`)
  - `4×` lo `2T(24)` `UOR-ADDR` MoE (`r=16, K=2, 0.50 bpw`): `672,128 B` (`0.64 MiB`)
  - `MTP-4`: `1,600,512 B` | `misc`: `16,384 B`
- **Worst-case non-cache DRAM read/token:** **`126,210 B` (`123.25 KiB/tok ≤ 128.00 KiB/tok`)** (`up_S8=43,008 + lo=49,152 + PQ=33,024 + emb=1,026`).
- **Compiler & Parity:** `0` errors, `0` warnings in `uor_r4v2_moe_native.cu` (`2` pre-existing in `uor_q40_qat_train.cu:737,870`), **`0/0/0` stack/spills on all `37/37` `namespace r4v2` and `57/57` `namespace tg1` kernels** (`51/54` anonymous `0/0/0`; `3` legacy unused `uor_q40_qat_train.cu` kernels have `128–512 B` stack frames, `0/0` spills; `148` total kernels), `cmem[3]=51,164 B`; `rel_idx_lut` `14,400/14,400` exact; standalone zero-FP `GPU_int==CPU_int` Wigner-D Q10 **`0/1920`** (`W¹=W²=0`: `0/1920`) and `UOR-ADDR Cl⁺(0,6)` `8×8` **`0/2048`**.
- **Gradcheck & Throughput:** **`18/18` central-FD `PASS`** (`b0.g_s3` `5.273e-03`, `b0.w1_wd` `4.035e-03`, `b0.wg` `2.788e-03`, `cb.C` `3.337e-03`, `mu0.R` `8.590e-03`, `mu0.Wg.ts` `1.107e-02`, `mu0.Wg.W` `3.917e-08`, `mu0.gate_sc` `2.153e-03`, `ml1.Wd.ts` `6.083e-03`); `B=4` `13,295.3 tok/s` (`9.36 GiB`), **`B=8` `17,629.7 tok/s` (`13.99 GiB / 23.52 GiB`)** (`+21.8%` faster, `-2.18 GiB` VRAM vs Stage-1).

---

## 2. Root-Cause Breakthrough: Eliminating the `79×–158×` Layer-0 Residual Explosion

Three controlled `1,000`–`2,500`-step probes isolated why both Stage-1 and initial `r4v2` showed dormant MoE signals (`SHUF-EXPERT ≈ +0.001..+0.020`):

| Probe / Run (`t8_multilang`, `--lr-steps 12200`) | `[RMS blk0]` (`x_in → ratio`) | `[RMS ml0..3]` ratio | `CODE d2P` | `PROSE d2P` | `SHUF-TILE-ID` | `SHUF-EXPERT` | `MOE-ZERO` |
|---|---|---|---:|---:|---:|---:|---:|
| Probe 1 (`gate2b`, `ReLU²`, no SubLN, `reassign=50`, `step=2500`) | `0.916 → 78.806` | `0.030–0.068` | `3.9712` | `4.9182` | `+0.0210` | `+0.0199` | `+0.0212` |
| Probe 2A (`reassign=0, lam=0`, `ReLU²`, no SubLN, `step=1000`) | `0.574 → 50.361` | `0.073–0.097` | `4.5334` | `5.3488` | `+0.0229` | `+0.0211` | `+0.0228` |
| Probe 2B (`--no-vq` FP32 upper bound, `ReLU²`, `step=1000`) | `0.595 → 157.842` | `0.039–0.145` | `4.6023` | `5.3982` | `0.0000` | `+0.0358` | `+0.0360` |
| **Gate 2C (SubLN `0.5f` + ReGLU, `reassign=0, lam=0`, `step=2500`)** | **`1.358 → 0.419`** | **`0.175–0.212`** *(v1_code: `0.188–0.260`)* | **`3.7289`** | **`4.7851`** | **`+0.1544`** | **`+0.0984`** | **`+0.0993`** |

1. **Cubic `ReLU(g)²·u` without Post-FFN/Post-MoE SubLN exploded `blk0` by `79×–158×`**, inflating `x_in` to `82–120` downstream and drowning `ml0..3` to `3%–6.8%` of residual norm.
2. **Pure `0.50 bpw` codebook-native `UOR-ADDR` (`reassign=0, lam=0`) beat unquantized FP32 `--no-vq` by `-0.0689` NLL** at `step=1000` (`4.5334` vs `4.6023`).
3. **Gate 2C passed ALL 5/5 hard criteria** at exact matched `10.16M` tokens & LR (`4.61e-4`), beating Stage-1 `R4-v1` (`3.9664 / 4.8867`) by **`-0.2375` NLL on `t8_multilang` CODE** and **`-0.1016` NLL on `p5` PROSE**.

---

## 3. `R4-Corpus-v2` Build & `Qwen4-35B` Distillation (`build_v2.log`, `manifest.json`, `qwen4_uord_50m_tail.log`)

- **Corpus:** `50,000,000` exact tokens (`sha256=adaeadb4ca760b89894ebde9756706226483eeca92ed15c6473849ba24ac5c41`), **`post_write_leaks = 0`**, **`wraps = 0` on ALL 6 pillars**.
  - `code` (`30%`): `14,999,706` tok (`50/50` split: `bare=7,500,024`, `chat=7,500,514`), `47,200` docs.
  - `reason` (`20%`): `10,000,070` tok (stem-deduped `MetaMathQA` + `cot_alpaca_gpt4`), `49,718` docs.
  - `agent` (`15%`): `7,499,952` tok (JSON-validated `Hermes FC` + `Glaive v2`), `11,222` docs.
  - `chat` (`15%`): `7,500,034` tok (cleaned `OpenHermes-2.5`, roleplay/joke/wordgame excluded), `19,555` docs.
  - `stem` (`15%`): `7,499,875` tok (pure `CamelAI` + `Platypus`, **zero unfiltered fallback**), `13,247` docs.
  - `recall` (`5%`): `2,499,826` tok (`12` varied prompt templates, `5` KV/state formats, `180–1,536`-tok allowed / `350–1,200`-tok target spans), `2,224` docs.
- **Distillation:** `49,999,872` tokens, `98` shards (`4,999,992,688 B`), `10,950.39s` (`3h 02m 30.4s`), `4,566.0 r4_tok/s`, `aligned=88.11%`, `host_fb=0`, `teacher_nll=1.6804`, `teacher_top1=69.85%`, `tgt_in_top16=95.10%`.

---

## 4. Full `50M`-Token Stage-2A Training & Apples-to-Apples Results (`r4v2_train_50m.log`, `r4v2_diag_*.log`)

- **Training:** `12,200` steps, `3,599.0s` (`59m 59.0s`), `49,451,235` valid target tokens (`13,740.2 tok/s`), `0` NaNs.
  - `step=200 → 12200`: blended loss `6.1282 → 1.9086`, student CE `6.4497 → 2.3227` (**`+0.6423` nats above teacher `1.6804`**, closing **`-0.2719` nats** vs Stage-1's `+0.9142`!).
  - Best saved checkpoint (`step=12000`, `score=3.4654`): `v2_code d2P=2.4146 pq=2.5021 top1=44.38% top5=77.38% mtp=33.9/22.9/16.3%`, `p5 prose d2P=4.2032 pq=4.4550 top1=31.01%`.
- **Note on `CB mean_R2=0.4598` (`step=12000` best ckpt; `step=12200` was `0.4594`):** In pure codebook-native mode (`reassign=0, lam=0`), `cb.C` and `tile_s` train directly on task gradients while shadow `W.w` remains frozen at step 0; `mean_R2` therefore reflects divergence from the unused step-0 matrix (NOT quantization error). Active codebook usage stayed **`16,383 / 16,384 (100.0%)`** throughout. *(Benign `pq` shift between `r4v2_train_50m.log` `2.5021 / 4.4550` and `r4v2_diag_v2_code.log` `2.5089 / 4.4439` comes from `save_pq_bin` re-running 12-iter PQ k-means on checkpoint save.)*
- **Router & Residual Health (`r4v2_diag_v2_code.log`):**
  - Lower-R4 `ml0..3`: **`23–24/24` active**, `H=0.876–0.913` (`tot=1024`).
  - Upper-R4 `mu0..3`: `9–14/24` active, `H=0.488–0.711` (`tot=128` chunks). *(Audit note: in the archived `r4v2_diag_v2_code.log`, `tot=128/1024` reflect only the single last val sequence because `r4v2_moe_fwd` reset `d_h` per sequence; fixed post-audit via `clear_hits=false` in `eval_r4v1` inside `scripts/lane2/uor_r4v2_moe_native.cu`.)*
  - `[RMS]`: `blk0 x_in=1.679 ratio=0.393`, `blk7 x_in=3.706 ratio=0.209`, `mu0..3 ratio=0.275–0.293`, `ml0..3 ratio=0.127–0.150`.

### Stage-1 (`R4-v1`) vs Stage-2A (`R4-v2`) Apples-to-Apples (`r4v2_6pillar_audit.log`)

| Eval Set | Stage-1 `R4-v1` (`84.84 MiB`, `257M`) | Stage-2A `R4-v2` (`68.05 MiB`, `160M`) | Delta | Stage-2A `SHUF-TILE-ID` / `SHUF-EXPERT` / `MOE-ZERO` |
|---|---:|---:|---:|---|
| **`v1_code`** | `2.4914` (`46.66%`) | **`2.1275` (`51.61%`)** | **`-0.3639` (`+4.95%`)** | `+0.1841` / `+0.1147` / `+0.1217` |
| **`v1_agent`** | `2.3502` (`50.78%`) | **`2.1991` (`52.91%`)** | **`-0.1511` (`+2.13%`)** | `+0.1620` / `+0.0990` / `+0.1114` |
| **`v1_chat`** | `3.3587` (`40.51%`) | **`3.3522` (`40.57%`)** | **`-0.0065` (`+0.06%`)** | `+0.1779` / `+0.1268` / `+0.1339` |
| **`p5` prose (OOD)** | `4.2413` (`30.74%`) | **`4.2032` (`31.01%`)** | **`-0.0381` (`+0.27%`)** | *(from `r4v2_diag_ood_t8p5.log`)* |
| `t8_multilang` (OOD) | `3.0214` (`40.27%`) | `3.1365` (`40.16%`) | `+0.1151` *(v2=50% bare code)* | `+0.1736` / `+0.1161` / `+0.1256` |
| `v1_reason` *(v1 had dup MetaMath)* | `1.5586` (`62.07%`) | `1.6184` (`59.74%`) | `+0.0598` | `+0.1605` / `+0.1011` / `+0.1085` |
| `v1_stem` *(v1 had unfiltered cosmo)* | `4.2970` (`27.90%`) | `4.7412` (`24.13%`) | `+0.4442` | `+0.2042` / `+0.1534` / `+0.1767` |
| `v1_recall` *(v1 had 3 fixed templates)* | `0.8148` (`73.99%`) | `1.5641` (`62.87%`) | `+0.7493` | `+0.1113` / `+0.0750` / `+0.0854` |

*(Note: `WIGNER-ZERO` across all 13 eval sets — 12 in `r4v2_6pillar_audit.log` plus `t8_multilang` in `r4v2_diag_ood_t8p5.log` — was positive on **`9/13`** sets (`+0.0005..+0.0037`), `1/13` `-0.0000` (`v1_agent`), and `3/13` negative (`v2_agent -0.0007`, `v1_chat -0.0008`, `v1_recall -0.0040`).)*

---

## 5. Second Recurring 6-Pillar Mid-Training Corpus Audit (`docs/R4_CORPUS_V1_SPEC.md` §4)

| `R4-Corpus-v2` Pillar | `d2P` | `pq` | `top1` | `top5` | vs Median (`2.5225`) | `SHUF-TILE-ID` / `SHUF-EXPERT` / `MOE-ZERO` | Flag |
|---|---:|---:|---:|---:|---:|---|---|
| **F. Recall** | `0.8027` | `0.7995` | `73.12%` | `88.93%` | `-68.2%` | `+0.0774` / `+0.0509` / `+0.0594` | OK (live needle still missed) |
| **E. STEM** *(pure)* | `1.9325` | `2.0079` | `55.48%` | `80.69%` | `-23.4%` | `+0.1822` / `+0.1092` / `+0.1212` | Fixed! (Stage-1 was `4.2970`) |
| **A. Code** *(50% bare)* | `2.4146` | `2.5089` | `44.38%` | `77.38%` | `-4.3%` | `+0.1680` / `+0.0972` / `+0.1104` | OK (`code_bare` loops Python!) |
| **C. Agent** | `2.6304` | `2.7854` | `47.07%` | `70.81%` | `+4.3%` | `+0.1575` / `+0.0952` / `+0.1091` | OK (emits valid `</tool_call>`) |
| **B. Reason** | `3.2252` | `3.3967` | `38.75%` | `62.64%` | **`+27.9%`** | `+0.1767` / `+0.1140` / `+0.1247` | **FLAG (`> +25%`)** |
| **D. Chat** | `3.5185` | `3.7418` | `38.97%` | `59.57%` | **`+39.5%`** | `+0.1597` / `+0.1150` / `+0.1194` | **FLAG (`> +25%`)** |

*(Median of `{0.8027, 1.9325, 2.4146, 2.6304, 3.2252, 3.5185}` = `(2.4146 + 2.6304)/2 = 2.5225`.)*

### Live Evaluations (`r4v2_eval30.log`, `r4v2_6pillar_live.log`)
- **Prose Summary:** `collapsed = 4/5`, **`avg_bi_uniq = 0.443`** (**`+48.7%`** vs Stage-1 `collapsed=5/5, avg_bi_uniq=0.298`). Live serving speed **`122.9–148.6 tok/s`** (`r4v2_eval30.log`), **`112.52–129.97 tok/s`** short-context (`r4v2_6pillar_live.log`), and **`29.97 tok/s`** at `prompt_tok=972` (`recall_512`).
- **30-Task Held-Out Coding `pass@1`:** `0/30` (`0.0%` across Python/Rust/JS — expected at `50M` tokens without RLVR or scaling).
- **6-Pillar Live Greedy Probes:**
  - `code_bare`: emitted genuine Python loop + modulo-2 filter (`for num in nums: if num % 2 == 0:`).
  - `agent`: closed `</tool_call>` JSON cleanly and switched to `<|user|>...<|assistant|>`, though it emitted the wrong tool name (`"Weather"` vs `"get_weather"`), omitted `"arguments"`, and duplicated the `"description"` key.
  - `stem`: emitted genuine Nernst electrochemistry terms (*"cell potential... electrons transferred"*), fixing Stage-1's SQL CRUD leak.
  - `chat`: emitted `"Blue"` (primary color), though greedy-looped.
  - `recall_512` (`prompt_tok=972`, untruncated with `MAX_T=1024`): missed `tok_ab42f9` (`hit=false`, hallucinated `cfg_net_beta_3 = 1500`).

### Stage-2B Curriculum & Architecture Decision
1. **Re-weight `R4-Corpus-v3`:** Raise **Chat (`15% → 20%`)** and **Reason (`20% → 25%`)** (using cleaner multi-turn chat + verified math/logic CoT) while lowering STEM (`15% → 10%`, now already at `1.9325`!), keeping Code `30%` (50/50 bare/chat), Agent `10%`, Recall `5%` (with exact-copy reinforcement so `V11-F 64×64` stops hallucinating keys at `972` tok).
2. **Architecture & Scale:** Keep SubLN+ReGLU pure codebook-native `UOR-ADDR` (`reassign=0, lam=0`). Next step: raise Upper-R4 `mu0..3` router diversity (`9–14/24 → 20+/24`), expand **`2T(24) → 2I(120)`**, and scale training **`50M → 250M → 2B–5B` unique tokens + `Muse-1.5` RLVR**.
