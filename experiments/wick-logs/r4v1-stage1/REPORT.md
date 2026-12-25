# Stage 1 Report: Pure Native `R4-v1` + `R4-Corpus-v1` (`50M`-Token End-to-End Proof)

> **Status:** `NATIVE — STAGE 1 AUDITED PASS WITH NITS (0 blockers, r4-verifier-auditor)`
> **Date:** 2026-12-25 (`wick` RTX 4090 24 GB)
> **Source Files:** `scripts/lane2/uor_r4v1_native.cu`, `scripts/lane2/build_r4_corpus_v1.mjs`, `docs/R4_CORPUS_V1_SPEC.md`

---

## 3-Line North-Star Alignment Check
- **Line 1 (Pillars):** Advances **Pillars 1, 2, 3, 4, 5, 6** (`Z/256Z` bit-plane `1P`/`2P`/`INT8` + `2I ⊂ S³` + `S³` `L=1→2→4→8` Sobolev + non-Abelian Wigner-D `D¹+D²` + `V11-F 64×64` + `Cl⁺(0,6)` 64-frame multi-tier `Stage 3A/3B` + Codebook-Native `UOR-ADDR` `8×8` `Cl⁺(0,6)` `2I×2I` + `TG0-A3 PQ` + `MTP-4`, Engram OFF).
- **Line 2 (Classification):** **NATIVE** (pure Law 0 canonical architecture; paired with equal-byte `--wigner-null` `PermutedGroup`, `WIGNER-ZERO`, `SHUF-TILE-ID`, and `SHUF-EXPERT` controls).
- **Line 3 (Next Native Step):** Fix the dormant `2I×2I` MoE capacity bottleneck uncovered by `SHUF-EXPERT`/`SHUF-TILE-ID` (Stage 2A), upgrade `R4-Corpus-v1` → `R4-Corpus-v2` based on the 6-pillar Mid-Training Corpus Audit below, and scale to `2B–5B` distilled tokens + Muse-1.5 RLVR.

---

## 1. Exact Law 0 Serve Budget (Formula-Verified, Engram OFF, Zero FP/Softmax at Serve)

From `r4v1_verify.log`:

| Component | Bytes | MiB |
|---|---:|---:|
| `V32` `2P` Embeddings | `33,619,968` | `32.06` |
| `TG0-A3 PQ + 2P` Readout | `11,154,688` | `10.64` |
| `8` phys `1P` blk (`R_ATTN=1024`, `HD=64`, `S_INTER=512/1024`, Wigner-D `D¹+D²`) | `28,797,184` | `27.46` |
| `16` `Cl⁺(0,6)` routers | `528,384` | `0.50` |
| Shared `K=16,384` `8×8` `INT8` Codebook | `1,048,576` | `1.00` |
| `4×` up `UOR-ADDR` MoE (`r=48, K=2, 0.50 bpw`) | `9,093,376` | `8.67` |
| `2×` lo `UOR-ADDR` MoE (`r=32, K=2, 0.50 bpw`) | `3,102,848` | `2.96` |
| `MTP-4` + misc | `1,616,896` | `1.54` |
| **Total Serve Package** | **`88,961,920`** | **`84.84 MiB` (`0.083 GiB << 1.000 GiB`)** |

- **Worst-Case Non-Cache DRAM Read / Token (`UOR-ADDR` `4 B / 8×8 tile`):**
  `up_S8=12,338 + lo=32,904 + PQ=33,024 + emb=1,026 =` **`79,292 B` (`77.43 KiB/tok <= 128.00 KiB/tok`)**
  *(Reference if MoE were `1P` `2 bpw` instead of `UOR-ADDR`: `210.12 KiB/tok` — exceeds Law 0!)*
- **Trainable Parameters:** `256,956,416` (`256.96M`).

---

## 2. Compiler Audit, Zero-Atomic Speedup, Integer Parity & `15/15` Central-FD Gradcheck

- **Compiler (`r4v1_nvcc.log`):** `EXIT:0`. **`0` errors**, **`0` warnings in `uor_r4v1_native.cu`** (`2` pre-existing benign unused-variable warnings in included `uor_q40_qat_train.cu:737,870`, plus `1` remark).
- **Register Spills (`r4v1_nvcc.log`):** **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** on all **`32/32` `r4v1::` kernels** (`cmem[3] = 51,164 B`, `14.3 KiB` under SM 8.9 64 KB limit).
- **Scope Note (Pure-Integer Serving):** Zero-FP `GPU_int == CPU_int` parity is verified for standalone `k_r4v1_wigner_contract_q10_int` (`0/1920`) and `k_r4v1_uort_matvec_int` (`0/2048`). The Stage-1 training/eval harness still executes in FP32 (including `expf` sigmoid in `V11-F`); full pure-integer `.uorlh2` + `WO-04` browser WASM SIMD128 export is scheduled for Stage 2 after fixing MoE utilization.
- **`V11-F 64×64` Speedup:** Initial `k_r4v1_v11f_bwd` used 64-way serialized shared-memory `atomicAdd` loops (`82.7%` of GPU time via `nsys`, `2,597.3 tok/s` @ `B=8` pre-fix). Replacing with 100% coalesced `s_hist` transfers and a zero-atomic row→column shared-memory transpose (`36,096 B` smem, `48` regs, `0/0/0` spills) lifted `B=8` throughput **`5.57×`** (`14,470.5 tok/s`):
  - `B=4, T=2048`: `181.04 ms/step` | **`11,312.1 tok/s`** | `VRAM = 11.40 GiB / 23.52 GiB`
  - `B=8, T=4096`: `283.06 ms/step` | **`14,470.5 tok/s`** | `VRAM = 16.17 GiB / 23.52 GiB`
  - `REASSIGN`: `173.13 ms` (`6.93 ms/step` amortized `/25` steps)
- **Pure-Integer (`0` FP) `GPU_int == CPU_int` Parity (`r4v1_verify.log`):**
  - `rel_idx_lut` vs `c_2i_rel`: **`14,400/14,400 exact`** (`id=0`)
  - Wigner-D Q10 `T_h[120]`: **`mism = 0/1920`** | `W¹=W²=0` `0`-bit-diff: **`mism = 0/1920`**
  - `UOR-ADDR` `Cl⁺(0,6)` `8×8` matvec: **`mism = 0/2048`**
  - Initial codebook: `active = 16,384/16,384 (100.0%)`, `mean_R2 = 0.2397`, `mean_cos = 0.4896`
- **Central-FD Gradcheck (`15/15 PASS`, `r4v1_verify.log`):**

| Param | Analytic | FD | Rel Err | Status |
|---|---:|---:|---:|---|
| `b0.g_s3` | `+7.33635e+00` | `+7.39954e+00` | `8.541e-03` | PASS |
| `b0.w1_wd` | `+8.30308e-01` | `+8.26607e-01` | `4.458e-03` | PASS |
| `b0.w2_wd` | `-1.06847e-01` | `-1.07192e-01` | `3.225e-03` | PASS |
| `b0.g_v11f` | `-2.41606e-03` | `-2.40989e-03` | `2.554e-03` | PASS |
| `b0.wq` | `-9.42121e-02` | `-9.35454e-02` | `7.076e-03` | PASS |
| `b4.wg` | `+4.22484e-02` | `+4.22635e-02` | `3.586e-04` | PASS |
| `clm0.W` | `-3.01833e-02` | `-3.01886e-02` | `1.752e-04` | PASS |
| `cb.C` | `+7.57830e+00` | `+7.57839e+00` | `1.224e-05` | PASS |
| `mu0.ts` | `-2.59993e-02` | `-2.61255e-02` | `4.828e-03` | PASS |
| `mu0.U.W` | `+3.07658e-01` | `+3.07658e-01` | `4.604e-08` | PASS (`STE+commit`) |
| `mu0.alpha` | `+1.09530e-01` | `+1.09873e-01` | `3.127e-03` | PASS |
| `ml1.ts` | `-1.74664e-03` | `-1.74634e-03` | `1.734e-04` | PASS |
| `ro.P_ro` | `+4.88002e-02` | `+4.88000e-02` | `3.181e-06` | PASS |
| `ro.W_ro` | `-4.70920e-01` | `-4.70919e-01` | `1.881e-06` | PASS |
| `ro.b_vocab` | `-2.87339e-02` | `-2.87346e-02` | `2.294e-05` | PASS |

---

## 3. Stage-1A Controls: `10M` Wigner-D vs `--wigner-null` & `4M` MoE Wake-Up

### 3.1 Matched `10.12M`-Token Wigner-D Ablation (`uord_multilang` + `20%` `uord_250m`, `r4v1_ablation_*.log`)
| Arm | `CODE d2P` | `CODE pq` | `CODE top1` | `CODE top5` | `PROSE d2P` | `PROSE top1` | `MTP t+2/3/4` |
|---|---:|---:|---:|---:|---:|---:|---|
| `--wigner-null` (`PermutedGroup`) | `3.1770` | **`3.3386`** | `41.18%` | `64.71%` | **`4.1897`** | `31.83%` | `33.6/26.7/21.2%` |
| **`R4-v1 Full`** (`D¹+D²` true `SU(2)`) | **`3.1739`** | `3.3442` | **`41.33%`** | **`65.13%`** | `4.2115` | **`32.26%`** | `33.7/26.2/21.9%` |

*(Note: pre-MoE-wake-up `lam_commit=0.05` runs. `r4v1_ablation_diag.log` caught dormant MoE: `SHUF-TILE-ID=-0.0001`, `SHUF-EXPERT=0.0000`, `WIGNER-ZERO=+0.0024`.)*

### 3.2 `4.05M`-Token (`1,000`-Step) MoE Wake-Up Fix (`r4v1_moe_wake.log`, `r4v1_moe_wake_diag.log`)
Applying healthy MoE init (`U: 2/√D`, `V: 1/√r_e`, `alpha=1.0`, `gate_sc=1.0`), `lam_commit=1e-5`, `lam_cb=1e-4`, `--moe-lr-mult 2.0`, and zero weight decay on codebook/tile-coded weights boosted step-0 MoE gradients `22×–92×` and improved every step-`1,000` metric:

| Metric @ `step=1,000` (`4.05M` tok) | Before (`ablation_full`) | After (`moe_wake`) | Delta |
|---|---:|---:|---:|
| `CODE d2P` | `3.6865` | **`3.6631`** | **`-0.0234`** |
| `CODE pq` | `3.9548` | **`3.9030`** | **`-0.0518`** |
| `CODE top5` | `57.73%` | **`59.27%`** | **`+1.54%`** |
| `PROSE d2P` | `4.6190` | **`4.5803`** | **`-0.0387`** |
| `PROSE top1` | `28.82%` | **`29.16%`** | **`+0.34%`** |
| `gnorm` | `6.54` | **`2.87`** | Task-dominated |
| `SHUF-TILE-ID` / `SHUF-EXPERT` / `WIGNER-ZERO` | `-0.0001 / 0.0000` | **`+0.0003 / +0.0024 / +0.0018`** | All flipped positive |
| Codebook | `16,358/16,384 (R²=0.9999)` | `16,377/16,384 (100.0%, R²=0.9608)` | Healthy |

---

## 4. Custom 6-Pillar `R4-Corpus-v1` (`50M` Unique Tokens) & `Qwen4-35B` Distillation

Built with pure Node ESM `scripts/lane2/build_r4_corpus_v1.mjs` (zero Python, SHA-256 doc dedup, JSON-schema validation on every `<tool_call>`, answer verification on math CoT, deterministic long-context state/recall generator, pre/post-write contamination audit against all 30 heldout tasks → **`post_write_leaks = 0`**).

| Pillar | Emitted Tokens | Share | Unique Docs | Drops (Dedup/Invalid/Contam) | Wraps | Val File Tokens |
|---|---:|---:|---:|---:|---:|---:|
| **A. Code** (`Magicoder` + `OpenCode`) | `15,000,203` | `30%` | `25,280` | `0 / 77 / 10` | `0` | `131,477` |
| **B. Reason** (`MetaMathQA` `<think>`) | `9,999,766` | `20%` | `35,791` | `118 / 47 / 0` | `0` | `131,308` |
| **C. Agent** (`Hermes FC` + `Glaive v2`) | `9,999,737` | `20%` | `14,974` | `220 / 25,004 / 5` | `0` | `131,371` |
| **D. Chat** (`OpenHermes-2.5`) | `7,500,043` | `15%` | `21,135` | `0 / 634 / 0` | `0` | `131,470` |
| **E. STEM** (`Cosmopedia` filtered) | `4,999,741` | `10%` | `6,540` | `1,629 / 561 / 0` | `0` | `131,098` |
| **F. Recall** (deterministic state/KV) | `2,500,484` | `5%` | `2,774` | `0 / 49 / 0` | `0` | `131,733` |

- **Teacher Distillation (`qwen4_uord_50m_tail.log`):** `49,999,872` tokens, `98` shards, `9,585.92s` (`2h 40m`), `5,216.0 r4_tok/s`, `host_fb=0`.
  - **`aligned = 89.92%`** (vs `86.64%` on prior `corpus_p5_clean` `qwen4_uord_127m_summary.log` run)
  - **`teacher_nll = 1.5633`** (vs `2.0695`)
  - **`teacher_top1 = 70.98%`** (vs `61.31%`, **`+9.67 pp`**)
  - **`tgt_in_top16 = 95.22%`** (vs `91.08%`, **`+4.14 pp`**)
  - *(Note: `r4_corpus_v1_build.log` recorded the headerless payload SHA-256 `e403b1a7...`; the 64-byte `UORT v1` headered file SHA-256 in `manifest.json`/`wick_bin_sha256.txt` is `fc05639b...`, identical payload. Pillar `emitted_tokens` sum to `49,999,974` — 26 tokens from final truncated-doc break. `qwen4_export_uord` holds out the final `2M` tokens, so `49,999,872` tokens wrap `~4%` = `1.04×`, within `< 1.1×`. Also `build_r4_corpus_v1.mjs:381-386` includes an unfiltered `cosmoP` fallback when `STEM_RE` falls short of `10%`, directly explaining non-STEM docs spotted in `val_stem`.)*

---

## 5. `50M`-Token `R4-v1 Full` Run & Mandatory 6-Pillar Mid-Training Corpus Audit

- **Training (`r4v1_train_50m.log`):** `12,200` steps (`49,559,665` valid tokens), **`58m 09.7s` (`3,489.7s`)**, **`14,201.8 tok/s`**, `0` NaNs. Total blended loss dropped **`5.9208 → 2.0725`** (`mtp=1.2334`, `gnorm=1.64`); apples-to-apples **student CE dropped `6.2622 → 2.4775`** (**`+0.9142` nats above the 35B teacher's CE `1.5633`**).
- **Best checkpoint (`step=12,000`, `r4v1_stage1_best.bin`):**
  - `OOD t8_multilang CODE`: `d2P = 3.0214 | pq = 3.1772` (`3.1525` in `r4v1_diag.log` after k-means PQ re-sync) `| top1 = 40.27% | top5 = 66.56% | mtp = 28.0/19.2/13.4%`
  - `OOD p5 PROSE`: `d2P = 4.2413 | pq = 4.4693` (`4.4496` in `r4v1_diag.log`) `| top1 = 30.74%`
  - Codebook: **`16,301 / 16,384 (99.5%)` active tiles**, `mean_R2 = 0.9983`, `mean_cos = 0.9991`

### 6-Pillar Disjoint Val & Ablation Audit (`r4v1_6pillar_audit.log`, `r4v1_diag.log`)

| Eval Set | `d2P` NLL | `pq` Hybrid | `top1` | `top5` | `Δ SHUF-TILE-ID` | `Δ SHUF-EXPERT` | `Δ WIGNER-ZERO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **F. Recall** | **`0.8148`** | **`0.8098`** | **`73.99%`** | **`88.36%`** | `-0.0001` | `-0.0008` | **`+0.0012`** |
| **B. Reason** | **`1.5586`** | **`1.5992`** | **`62.07%`** | **`85.30%`** | `-0.0004` | `-0.0012` | **`+0.0015`** |
| **C. Agent** | **`2.3502`** | **`2.4652`** | **`50.78%`** | **`74.04%`** | `-0.0009` | **`+0.0003`** | **`+0.0009`** |
| **A. Code** | **`2.4914`** | **`2.6202`** | **`46.66%`** | **`74.77%`** | `-0.0002` | **`+0.0012`** | **`+0.0002`** |
| **D. Chat** | `3.3587` | `3.5511` | `40.51%` | `60.98%` | **`+0.0010`** | **`+0.0013`** | **`+0.0003`** |
| **E. STEM** | `4.2970` | `4.5323` | `27.90%` | `46.72%` | `-0.0007` | **`+0.0009`** | **`+0.0008`** |
| *(OOD `t8_multilang`)* | `3.0214` | `3.1525` | `40.27%` | `66.56%` | **`+0.0002`** | **`+0.0021`** | **`+0.0034`** |

### Live 30-Task Coding Benchmark & 6-Pillar Qualitative Probes (`r4v1_eval30.log`, `r4v1_6pillar_live.log`)
- **Live `pass@1`:** `0/30` (`0/10` Python, `0/10` Rust, `0/10` JS; `collapsed=5/5`, `avg_bi_uniq=0.298`).
- **Format Acquisition Confirmed:** All 6 domains learned distinct syntax/structure (`[code]` emits fenced Python/Rust `let mut sum = 0;`/`Vec::new()`/JS `(a, b) => {`; `[reason]` emits `"To find the total revenue, we need to multiply..."`; `[agent]` emits JSON `{"name": "Weather", "description": ...}`; `[chat]` emits numbered lists; `[stem]` emits numbered textbook points). However, greedy decoding still loops heavily at `50M` tokens (`0.1%` of frontier token scale) and failed the exact needle recall token (`tok_ff0099`).

---

## 6. Honest Findings & Stage-2 Action Plan (Go / No-Go Verdict)

**Verdict: `STAGE-1 PIPELINE GO` — `R4-v1` + `R4-Corpus-v1` proven fast (`14.2K tok/s`), spill-free (`32/32`), bit-exact (`0` int mismatches), and Law 0 compliant (`84.84 MiB`, `77.43 KiB/tok`), WITH two clear discoveries to fix BEFORE scaling to `2B–5B` tokens:**

1. **Architecture Finding — `Wigner-D` Is Consistently Positive (`7/7`!), While `14,400`-Expert `2I×2I` MoE Is Still Under-Utilized:**
   - `WIGNER-ZERO` degraded NLL on **7/7** eval sets (`+0.0002` to `+0.0034`). Keep non-Abelian `D¹+D²` Wigner-D ON.
   - `SHUF-TILE-ID` (`-0.0009..+0.0010`) and `SHUF-EXPERT` (`-0.0012..+0.0021`) remain near noise even after `50M` tokens — proving the compact `27.46 MiB` 8-block `S³`+Wigner-D+`V11-F 64×64`+`Cl⁺(0,6)` trunk did virtually all the learning while the sparse `14,400`-expert `2I×2I` bank barely contributed (`~0.04%`). **Before scaling to `2B–5B` tokens, test a stronger Stage-2 MoE variant** (e.g., dense/shared-base + `16..64` routed `UOR-ADDR` experts OR `K_MOE = 4..8` + router z-loss/entropy balancing + higher `gate_sc`/`alpha` learning signal) and require **`SHUF-EXPERT > +0.05` and `SHUF-TILE-ID > +0.05`** at `50M` tokens.
2. **Corpus Audit Finding — Concrete `R4-Corpus-v2` Upgrades (per `docs/R4_CORPUS_V1_SPEC.md` §4):**
   - **E. STEM (`4.2970`, weakest, `+77.5%` above the 6-pillar median `2.4208`):** Remove the unfiltered `cosmoP` fallback in `build_r4_corpus_v1.mjs`, tighten `STEM_RE` to pure CS/math/physics/engineering, and raise share **`10% → 15%`**.
   - **D. Chat (`3.3587`, lagging):** Keep `15%` and add cleaner multi-turn reasoning/instruction dialogues (e.g. `Tulu-3` / `deepseek_clean_chat`).
   - **A. Code (`2.4914` in-domain / `3.0214` OOD):** Mix **bare standalone function-completion + compiler-error→fix pairs** (not 100% `<|user|>...<|assistant|>` wrapped, to match direct code completion prompts).
   - **B. Reason (`1.5586`):** Replace `MetaMathQA` (minor duplicate-question noise) with cleaner `OpenR1-Math` / `NuminaMath` verified traces at `2B–5B` scale.
   - **F. Recall (`0.8148` NLL but live needle missed):** Vary prompt templates and extend needle distances (`512 → 2048 → 4096`) to force real `V11-F` state lookup rather than template prediction.
