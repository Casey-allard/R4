# R4-v2B Stage-2B Report: `2I(120)` + `K_CB=65,536` + `R4_RTR_SCALE=0.125f` + `R4-Corpus-v3` (`133.9M` Fresh / `183.4M` Cum. Tokens)

> **Date:** 2026-12-26 | **Host:** `wick` (RTX 4090 24 GB) | **Source:** `scripts/lane2/uor_r4v2b_2i120.cu`, `scripts/lane2/build_r4_corpus_v3.mjs`
> **Mandatory 3-Line North-Star Alignment Check (Law 6):**
> - **Pillars:** Pillars 1, 2, 3, 4, 5, 6 (pure `1P`/`2P` + `S³` Wigner-D `D¹+D²` + `V11-F 64×64` + `Cl⁺(0,6)` 64-frame + sole interior FFN **`2I(120)`** `0.50 bpw` VRAM-optimal pure codebook-native `UOR-ADDR` `Cl⁺(0,6)` `8×8` MoE with `K_CB=65,536` + SubLN/ReGLU + `R4_RTR_SCALE=0.125f` (`>> 3` at serve) + zero-mean `[-8,+8]` aux-loss-free balancer + `R4-Corpus-v3` `Qwen4-35B` distillation + `25%` `uord_250m` fluency replay).
> - **Status:** `NATIVE` (Law 0 canonical: **`89.43 MiB << 1 GB`**, **`123.25 KiB/tok ≤ 128 KiB/tok`**, `0` FP / `0` softmax at serve, Engram OFF).
> - **Next native step:** Stage-2C — `R4-Corpus-v4` (`Reason` +10%, strict `Agent` turn-closure & tool-name fidelity, `Recall` needle-copy reinforcement), `Muse-1.5` compiler-verified RLVR on `py`/`rs`/`js`, bit-exact pure-integer `.uorlh2` v2 WASM SIMD128 browser export, and `2I×2I` (`14,400`) one-pass `.uort` v2 scale-out.

---

## 1. Law 0 Serve Budget & Gate 1 Verification (`r4v2b_nvcc.log`, `r4v2b_verify.log`)

- **Model:** `93,925,376` trainable params (`93.93 M` — VRAM-optimal pure codebook-native representation with zero shadow `W` and zero persistent `W_hat`/`dW_hat`; `5,898,240` tiles across `8×` `2I(120)` banks = `960` experts total).
- **Serve package (exact formula):** **`93,774,080 B` (`89.43 MiB`, `0.087 GiB << 1.000 GiB`)** (`+21.38 MiB` vs Stage-2A `68.05 MiB` for `5×` experts + `4×` codebook).
  - `Emb 2P`: `33,619,968 B` (`32.06 MiB`) | `Readout PQ+2P`: `11,154,688 B` (`10.64 MiB`)
  - `8` phys `1P` blk (`R_ATTN=1024, HD=64, S_INTER=512,0×6,512 + Wigner-D + SubLN`): `18,505,984 B` (`17.65 MiB`)
  - `16` `Cl⁺(0,6)` rtr: `528,384 B` | Shared `K=65,536` INT8 Codebook: `4,194,304 B` (`4.00 MiB`)
  - `4×` up `2I(120)` `UOR-ADDR` MoE (`r=112, K=2, 0.50 bpw`): `20,924,288 B` (`19.95 MiB`)
  - `4×` lo `2I(120)` `UOR-ADDR` MoE (`r=16, K=2, 0.50 bpw`): `3,229,568 B` (`3.08 MiB`)
  - `MTP-4`: `1,600,512 B` | `misc`: `16,384 B`
- **Worst-case non-cache DRAM read/token:** **`126,210 B` (`123.25 KiB/tok ≤ 128.00 KiB/tok`)** (`up_S8=43,008 + lo=49,152 + PQ=33,024 + emb=1,026`, identical to Stage-2A).
- **Compiler & Parity:** `0` errors, `0` warnings in `uor_r4v2b_2i120.cu` (`2` pre-existing in `uor_q40_qat_train.cu:737,870`), **`0/0/0` stack/spills on all `38/38` `namespace r4v2b` and `57/57` `namespace tg1` kernels** (`51/54` anonymous `0/0/0`; `3` legacy unused `uor_q40_qat_train.cu` kernels have `128–512 B` stack frames, `0/0` spills; `149` total kernels), `cmem[3]=51,164 B`; `rel_idx_lut` `14,400/14,400` exact; standalone zero-FP `GPU_int==CPU_int` Wigner-D Q10 **`0/1920`** (`W¹=W²=0`: `0/1920`) and `UOR-ADDR Cl⁺(0,6)` `8×8` **`0/2048`**.
- **Gradcheck & Throughput:** **`18/18` central-FD `PASS`** (`b0.g_s3 3.969e-03`, `b0.w1_wd 1.435e-03`, `b0.w2_wd 2.083e-04`, `b0.g_v11f 2.955e-03`, `b0.wq 1.068e-02`, `b0.wg 8.012e-03`, `clm0.W 8.308e-04`, `cb.C 1.181e-04`, `mu0.R 1.663e-03`, `mu0.Wg.ts 1.213e-03`, `ml1.R 1.556e-03`, `mu0.gate_sc 3.806e-03`, `ro.W_ro 2.551e-07`); `B=4` `12,751.7 tok/s` (`8.82 GiB`), **`B=8` `17,113.7 tok/s` (`13.46 GiB / 23.52 GiB`)** (`-0.53 GiB` less VRAM than Stage-2A despite `5×` experts and `4×` codebook!).

---

## 2. Router Saturation Fix: Gate 2B-1 → Gate 2B-2 (`r4v2b_gate2b1_*.log`, `r4v2b_gate2b2_*.log`)

| Gate (`2,500` steps on `r4_corpus_v2`) | Step-0 `v2_code` | Step-2500 `v2_code` | `atRail` (`mu0..3`) | `mu0..3` active / `H` | `ml0..3` active / `H` | `SHUF-T / SHUF-E / MOE-Z` |
|---|---:|---:|---|---|---|---|
| **Gate 2B-1** *(unscaled `R`, `lr=2.5e-4` flat, `bstep=2e-2`)* | `2.4236` | `2.5733` | `19, 24, 22, 12` *(stdout)* | `68–86/120` (`0.584–0.820`) | `119–120/120` (`0.920–0.940`) | `+0.1623 / +0.1038 / +0.1014` *(step-0 best)* |
| **Gate 2B-2** *(`R4_RTR_SCALE=0.125f`, `1.2e-4→2e-5`, `bstep=5e-3`)* | **`2.4181`** | **`2.4142`** | **`0, 0, 0, 0`** *(stdout)* | `77–104/120` (`0.829–0.902`) | **`117–120/120` (`0.932–0.959`)** | **`+0.1006 / +0.1037 / +0.0520`** |

- Inspecting `r4v2b_gate2b1_best.bin.last` directly (session stdout; `r4v2b_atrail.log` archives the final Stage-2B checkpoint) revealed unscaled `1P` router logits (`||xn|| = sqrt(2048) ≈ 45.25`) pinned **`19, 24, 22, 12`** `mu0..3` experts (and `11, 14, 4, 4` `ml0..3`) at `±8.000`, saturating `sigmoid(sr)` (`w*(1-w)=0`).
- Adding **`R4_RTR_SCALE = 0.125f`** (exact integer `>> 3` at serve), resetting coset biases (`0.0f` / `-0.25f`), and lowering `bstep_up=5e-3f, bstep_lo=2e-3f` eliminated rail saturation completely (**`atRail = 0` on all 8/8 banks**), preserved function (`2.4181` vs `2.4146`), and beat Stage-2A in 2,500 steps (`2.4142 < 2.4146`, `CB = 65,532/65,536 = 99.99%`). *(Approved to proceed to `100M` distillation with `mu0=77/120, H=0.833` and `mu1=92/120, H=0.829` noted on the `1,134`-chunk val sample, `max=51..61`.)*

---

## 3. `R4-Corpus-v3` Build & `Qwen4-35B` Distillation (`build_v3.log`, `manifest.json`, `qwen4_uord_100m_tail.log`)

- **Corpus:** `104,000,000` exact tokens (`sha256=c83f51468c2ebfe584d36e59a4c8d2ff6cd3cd8ea85fd1492d983ce94f55ff74`), **`post_write_leaks = 0`**, **`wraps = 0` on ALL 6 pillars** (zero Python; task wall time `1m 19s`).
  - `code` (`30%`): `31,199,512` emitted (`50/50` split: `bare=15,600,182`, `chat=15,600,091`), `97,040` docs, `contam=41` dropped.
  - `reason` (`25%`): `25,999,572` emitted (`oh_reason` + full stem-deduped `MetaMathQA-395K`, **`121,460` duplicates dropped**), `105,734` docs.
  - `agent` (`10%`): `10,400,244` emitted (`hermes_fc` + full `glaive-function-calling-v2`, **`25,737`** total `invalid_dropped` across the 4-check strict `<tool_call>` validator plus length/empty-conv/special-token filters), `15,570` docs.
  - `chat` (`20%`): `20,799,604` emitted (cleaned `OpenHermes-2.5`), `52,035` docs.
  - `stem` (`10%`): `10,400,281` emitted (pure `CamelAI` + `Platypus` + strict `STEM_RE` Cosmopedia, **zero unfiltered fallback**), `20,184` docs.
  - `recall` (`5%`): `5,200,184` emitted (`16` templates, `6` KV/state formats, exact verbatim copy + multi-key disambiguation), `5,170` docs.
- **Distillation (`qwen4_export_uord`):** `99,999,744` tokens, `196` shards (`9,999,985,376 B`), `20,682.01s` (`5h 44m 42.0s`), **`4,835.1 r4_tok/s`**, **`aligned=88.70%`**, **`host_fb=0`**, **`teacher_nll=1.6180`**, **`teacher_top1=71.42%`**, **`tgt_in_top16=95.21%`** (every metric stronger than `R4-Corpus-v2`).

---

## 4. Full Stage-2B Training (`r4v2b_train_133m.log`, `r4v2b_diag_*.log`, `r4v2b_atrail.log`)

- **Training:** `33,000` steps (`11,021.8s` = `3h 03m 41.8s`), **`133,908,009` valid target tokens** (`99,814,797` `R4-Corpus-v3` + `34,093,212` `uord_250m` fluency replay, `12,149.4 tok/s`), **`0` NaNs**.
  - `step=300 → 33,000`: blended loss `2.2648 → 1.7789`, student CE `2.7364 → 2.2449`, MTP loss `1.3492 → 1.1904` (`+0.6269` nats above `R4-Corpus-v3` teacher `1.6180` while absorbing `25%` OOD fluency replay!).
  - Best saved checkpoint (`step=31,500`, **`score=2.7902`**, **`-0.6752`** vs Stage-2A `3.4654`): **`v3_code d2P=1.9581 pq=2.0387 top1=50.97% top5=82.65% mtp=44.6/31.5/22.6%`**, **`p5` prose `d2P=3.3285 pq=3.4975 top1=41.68%`**. *(Benign `pq` shifts in `r4v2b_diag_*.log` — e.g. `2.0503 / 3.4925` — come from `save_pq_bin` re-running 12-iter PQ k-means on checkpoint save.)*
- **Codebook & Router Health (ALL 8 banks `atRail = 0`!):**
  - `CB`: **`65,532 / 65,536 (99.99%)`** active, `tile_s_rms=0.1845` (`5,898,240` tiles).
  - Final saved `d_b` biases (`r4v2b_atrail.log`): **`atRail = 0` on ALL 8/8 banks** (`mu0..3 std=0.692..0.921`, `ml0..3 std=0.323..0.526`).
  - Across all 16 eval sets: `ml0..3 = 107..120/120 (H=0.721..0.981)` (`v3_code`: `119–120/120 H=0.921–0.942`); `mu0..3 = 32..105/120 (H=0.372..0.875)` (`v3_code`: `73–89/120 H=0.808–0.841`; `t8_multilang`: `90–98/120 H=0.821–0.849`).
  - `[RMS]` (`r4v2b_diag_v3_code.log`): `blk0 x_in=1.409 ratio=0.501`, `blk7 x_in=3.567 ratio=0.258`, `mu0..3 ratio=0.331–0.446`, `ml0..3 ratio=0.167–0.201`.

### Stage-2A (`R4-v2`, `68.05 MiB`) vs Stage-2B (`R4-v2B`, `89.43 MiB`) Apples-to-Apples (`r4v2b_6pillar_audit.log`)

| Eval Set | Stage-2A `R4-v2` (`2T`, `16K`) | Stage-2B `R4-v2B` (`2I`, `64K`) | Delta | Stage-2B `SHUF-T` / `SHUF-E` / `MOE-Z` |
|---|---:|---:|---:|---|
| **`v2_code`** | `2.4146` (`44.38%`) | **`2.1192` (`48.81%`)** | **`-0.2954` (`+4.43%`)** | `+0.1462` / `+0.1370` / `+0.0887` |
| **`v2_reason`** | `3.2252` (`38.75%`) | **`2.9128` (`41.66%`)** | **`-0.3124` (`+2.91%`)** | `+0.1803` / `+0.1565` / `+0.1172` |
| **`v2_agent`** | `2.6304` (`47.07%`) | **`2.2561` (`51.89%`)** | **`-0.3743` (`+4.82%`)** | `+0.1542` / `+0.1521` / `+0.0951` |
| **`v2_chat`** | `3.5185` (`38.97%`) | **`3.1643` (`42.88%`)** | **`-0.3542` (`+3.91%`)** | `+0.1788` / `+0.1729` / `+0.1351` |
| **`v2_stem`** | `1.9325` (`55.48%`) | **`1.7546` (`58.98%`)** | **`-0.1779` (`+3.50%`)** | `+0.1887` / `+0.1673` / `+0.1253` |
| **`v2_recall`** | `0.8027` (`73.12%`) | **`0.7892` (`73.00%`)** | **`-0.0135` (`-0.12%`)** | `+0.0772` / `+0.0780` / `+0.0465` |
| **`v1_code`** *(Stage-1: `2.4914`)* | `2.1275` (`51.61%`) | **`1.8513` (`55.10%`)** | **`-0.2762` (`+3.49%`)** | `+0.1545` / `+0.1574` / `+0.0971` |
| **`v1_agent`** *(Stage-1: `2.3502`)* | `2.1991` (`52.91%`) | **`1.9829` (`56.34%`)** | **`-0.2162` (`+3.43%`)** | `+0.1526` / `+0.1402` / `+0.0943` |
| **`v1_chat`** *(Stage-1: `3.3587`)* | `3.3522` (`40.57%`) | **`3.1351` (`43.19%`)** | **`-0.2171` (`+2.62%`)** | `+0.1609` / `+0.1477` / `+0.1219` |
| **`t8_multilang` (OOD)** *(Stage-1: `3.0214`)* | `3.1365` (`40.16%`) | **`2.4816` (`49.62%`)** | **`-0.6549` (`+9.46%`)** | `+0.1538` / `+0.1338` / `+0.0945` |
| **`p5` prose (OOD)** *(T8 best: `3.4894`)* | `4.2032` (`31.01%`) | **`3.3285` (`41.68%`)** | **`-0.8747` (`+10.67%`)** | *(from `r4v2b_diag_ood_t8p5.log`)* |

- **ALL `16/16` eval sets** show massive MoE contribution: `SHUF-TILE-ID = +0.0772..+0.1887`, `SHUF-EXPERT = +0.0780..+0.1729`, `MOE-ZERO = +0.0465..+0.1351`.
- **`WIGNER-ZERO` across all 16 sets:** **`15/16` positive (`+0.0001..+0.0043`)**, `0/16` zero, `1/16` negative (`v3_code -0.0003`). *(Strongest signal yet — keep Wigner-D ON!)*

---

## 5. Third Recurring 6-Pillar Mid-Training Corpus Audit (`docs/R4_CORPUS_V1_SPEC.md`)

| `R4-Corpus-v3` Pillar | `d2P` | `pq` | `top1` | `top5` | vs Median (`2.0480`) | `SHUF-T / SHUF-E / MOE-Z` | Flag |
|---|---:|---:|---:|---:|---:|---|---|
| **F. Recall** | `0.7990` | `0.8013` | `76.58%` | `88.85%` | `-61.0%` | `+0.1442 / +0.1266 / +0.0965` | OK (live needle still missed) |
| **E. STEM** *(10%)* | `1.8731` | `1.9697` | `57.49%` | `80.23%` | `-8.5%` | `+0.1723 / +0.1647 / +0.1152` | OK (clean electrochemistry!) |
| **A. Code** *(30%)* | `1.9581` | `2.0503` | `50.97%` | `82.65%` | `-4.4%` | `+0.1386 / +0.1287 / +0.0966` | OK (`code_bare` solved `sum_even`!) |
| **C. Agent** *(10%)* | `2.1380` | `2.2711` | `54.17%` | `76.63%` | `+4.4%` | `+0.1285 / +0.1208 / +0.0678` | OK (live probe drifted to `<|user|>`) |
| **D. Chat** *(20%)* | `2.4099` | `2.5439` | `50.51%` | `74.11%` | `+17.7%` | `+0.1682 / +0.1641 / +0.1197` | **Fixed!** (was `+39.5% FLAG`) |
| **B. Reason** *(25%)* | `2.7568` | `2.9139` | `45.19%` | `69.66%` | **`+34.6%`** | `+0.1745 / +0.1625 / +0.1165` | **FLAG (`> +25%`)** |

*(Median of `{0.7990, 1.8731, 1.9581, 2.1380, 2.4099, 2.7568}` = `(1.9581 + 2.1380)/2 = 2.04805`.)*

### Live Evaluations (`r4v2b_eval30.log`, `r4v2b_6pillar_live.log`)
*(Note: `r4v2b_6pillar_live.log:1` prints an inherited hardcoded `STAGE-2A` banner from `eval_r4v2_6pillar_live.mjs`; it ran on `uor_r4v2b_2i120` + `r4v2b_stage2b_best.bin`.)*
- **Prose Summary:** **`collapsed = 3/5`**, **`avg_bi_uniq = 0.536`** (**`+79.9%`** vs Stage-1 `5/5 (0.298)`, **`+21.0%`** vs Stage-2A `4/5 (0.443)`). Live GPU FP32 `--eval-stdio` throughput: **`80.5–105.2 tok/s`** (`r4v2b_eval30.log`), **`72.84–85.65 tok/s`** short-context (`r4v2b_6pillar_live.log`), **`25.85 tok/s`** at `prompt_tok=972` (`recall_512`).
- **30-Task Held-Out Coding `pass@1`:** `0/30` (`0.0%` across Python/Rust/JS — expected without RLVR / higher scale, though `def is_palindrome` hit `bi_uniq=0.809` and `function sumEven` hit `0.894`).
- **6-Pillar Live Greedy Probes:**
  - **`code_bare` (BREAKTHROUGH):** emitted a **complete, logically correct `sum_even(nums)` Python body** (1-space indent mismatch on `even_sum = 0` vs `for num in nums:`: `even_sum = 0; for num in nums: if num % 2 == 0: even_sum += num; return even_sum`)!
  - `code_chat`: clean explanation intro + Python fence (minor syntax typo `sum_of_even_odd(nums(nums):`).
  - `stem`: coherent Nernst electrochemistry (*"The Nernst equation relates the reduction of the concentrations of the species in a given solution to the reduction potential of the reaction."*), though repetitive afterward.
  - `reason`: real CoT opening (*"Okay, we need to find..."*), but arithmetic wrong (`$22`).
  - `agent`: **regression on live prompt** — skipped `</tool_call>` JSON and emitted `<|user|>` turn instead.
  - `chat`: repeated `"Blue"` in numbered list.
  - `recall_512` (`prompt_tok=972`, untruncated): missed `tok_ab42f9` (`hit=false`, emitted `tok_242286`).

### Stage-2C Next-Step Decision
1. **Curriculum (`R4-Corpus-v4`):** Raise **`Reason` (`25% → 30%`)** (still `+34.6%` above median — add diverse verified algorithmic/logic CoT beyond MetaMathQA), keep **`Code` `30%`** (heavy Rust/JS syntax alongside Python), **`Chat` `15%`**, **`Agent` `15%`** (reinforce strict `<tool_call>...</tool_call>` closure on short prompts), **`STEM` `5%`**, **`Recall` `5%`** (longer `768–1024` tok exact-copy distance so `V11-F 64×64` stops drifting on `972`-tok needles).
2. **Capabilities & Serving:** Launch **`Muse-1.5` compiler-verified RLVR** (`python3`/`rustc`/`node`) to break `pass@1 = 0/30`, export Stage-2B to bit-exact pure-integer `.uorlh2` v2 WASM SIMD128 (`GPU == CPU == Browser`), and prepare `2I×2I` (`14,400`) one-pass `.uort` v2 scale-out toward `< 1 GB` / `≥ 5,000–10,000+ tok/s`.
