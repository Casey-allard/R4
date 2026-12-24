# UORL-H v1 Gate 0 + Gate 1 Receipt & Zero-Leakage 3-Arm Ablation Report

## Mandatory 3-Line North-Star Alignment Check
- **Pillars:** Advances **Pillars 1, 2, 3, 4, 5, and 6** (`Z/256Z` integer arithmetic + `2I` Cayley LUT + `S³` 9-class spherical harmonics + Lie rotor + `V11-F` Q18 delta-rule memory + `Stage 3A` early exit + `2I×2I` micro-experts in `uor-addr-tile4` + 256-cell CSR readout + Tier-A Engram one-pass sketch + Tier-C `UORPK01` + Qwen4 top-32k `UORD v1` KL distillation + MTP `gamma=5`).
- **Classification:** **`NATIVE`** (pure multi-tiered spherical harmonic `.uor-lut` format; `FAST_S1_CSR2` reads `125,440 B ≤ 131,072 B` non-cache DRAM per token with zero FP/softmax opcodes in WASM SIMD128).
- **Next native step:** Casey reviews this re-audited zero-leakage Gate 1 receipt before deciding whether to scale `UORL-H v1` capacity/tokens/Engram or refine the training recipe inside `≤ 128 KiB/tok` (no multi-hour run started automatically).

---

## Live Baseline Reality Note (Frozen `UORQ40`)
Per Casey's direct test in WebStudio on an M1 laptop (2026-12-23): frozen `UORQ40` (`30B`) served at **~3 tok/s** and **ignored user input** — confirming it is **not usable** as a chat model. Per Law 0 (`docs/ARCHITECTURE_LOCK.md`), `UORQ40` remains frozen as a reference/teacher artifact only and was NOT modified or extended.

---

## Audit-Caught Leakage Confound & Remediation (Full Transparency)
1. **First-pass audit (`FAIL`):** `r4-verifier-auditor` caught that `gate0_populate_engram.log` ran `populate_engram_onepass` over **all `6,176,768` tokens** of `train.tokens.u16`, while `gate1.rs:4450` splits off the **last 10% (`617,676` tokens)** as `[SPLIT] Strictly Held-Out Val`. Thus the first `Arm 2` run (`arm2_kl_engram.log`, `val_nll=5.5283`, `Serve_Top1=24.66%`) and its `--engram-null-perm` check (`arm2_engram_null_perm.log`) had 100% of the trainer val slice hashed into the Tier-A Engram table.
2. **Fix:** Added `max_tokens: Option<usize>` to `populate_engram_onepass` (`uor-r4-native/crates/uor-r4-core/src/uorlh_prep.rs`), wired the existing `--max-tokens` CLI flag in `uor-r4-native/crates/uor-r4-cuda-train/src/main.rs` (removing a duplicate shadowed arm), and added a bit-identical zero-tail-leakage unit test (`populate_engram_onepass_respects_max_tokens_cap`, **`3/3` `uorlh_prep` tests PASS** on `wick`).
3. **Clean zero-leakage re-run (`tokens_scanned=5559092`):** Re-populated `uorlh_v1_step0_eng_trainonly.uor-lut` strictly on `[0..5,559,092]` (`gate0_populate_engram_trainonly.log`, hard `grep -q "tokens_scanned=5559092 "` gate PASSED — zero overlap with `[5,559,092..6,176,768]`) and re-ran `Arm 2` (`arm2_kl_engram_clean.log`) + clean null-perm control + clean evals + clean CPU bench.
   - **Result:** Clean `val_nll=5.5380` vs leaked `5.5283` (**only `+0.0097 NLL` difference**), confirming almost all of the Tier-A Engram gain was genuine generalization, not val memorization. Earlier leaked logs remain archived for provenance only; **only the clean `*_trainonly.log` / `*_clean.log` numbers are used as Gate 1 headline results below.**

---

## Gate 0 — Data Prep, One-Pass Engram Population, Grad-Compare & Step-0 Parity

- **Trainer Commit:** `bec666060d1a4ff28c62ce96d0bd06ee8e4049c7` (plus uncommitted Gate 0/1 edits on `uorlh_prep.rs`, `lib.rs`, `main.rs`, `gate1.rs`, `uorlV10E8.ts`, `uorlWasmSimd128Full.ts`, `uorMultiCoreSingleStream.ts`, `eval_uorlh_gate1.mjs`).
- **Model Shape (`UORL-H v1`):** `numBlocks=8, d=512, numHeads=8, qk_dim=128, roDim=192, shared_inter=384, expert_inter=64, numExperts=240 (moe_2i2i = 14,400 micro-experts, 7.55B addressable), vocab=32768, weightCode=4` *(note: trainer logs print internal `weight_code=7` for `uor-addr-tile4`; `.uor-lut` header maps it to `weightCode=4` at `gate1.rs:12954, 13122`)*, `tile4_l2_scale=true`, `s3_primary L=1`, `mem_mode=10 (V11-F)`, `stage3a split=1 (target_frac=0.20)`, `csr cells=256 topk=2`, `mtp gamma=5`, `engram sites=[0] (65,676 rows)`.
- **Dataset (`prep_qwen4_uord.log`):** Pure-Rust remap from 4 cached `UORK v1` files to Qwen4 top-32,764 `UORD v1` (`UORD_FLAG_CONTIGUOUS=1`):
  - `total_seqs=24576`, `train_seqs=24128` (`6,176,768` tokens), `val_seqs=448` (`114,688` tokens), `seq_len=256`, `out_topk=16`, `shard_count=12`
  - `exact_1to1_coverage_pct=99.2651%`, `teacher_top1_in_32k_pct=98.2781%`
  - `manifest_sha256=b72d1dec5505f99442bf4d97557c9153de36925a9eb17575dcd80562f8ffb1db`
- **Clean Train-Only One-Pass Tier-A Engram + Tier-C Store (`gate0_populate_engram_trainonly.log`):**
  - `tokens_scanned=5559092` (exact match to `gate1.rs:4450` train split `[0..5,559,092]`, zero val overlap), `sites=1`, `active_rows=65676/65676 (100.00%)`
  - `uorlh_v1.uorpk`: `815 B`, `prime_store_kappa=ac1edb5d5e3dd9b761f99d24b973625ec2dbc84912e07b553a6ad1dff0822b40` *(note: contains 4 static hardcoded smoke facts from `uorlh_prep.rs:607-611`, NOT corpus-extracted facts).*
- **Step-1 `--grad-compare` (`gate0_step0_gradcmp.log`, exact cross-block maxima across blocks `0..7`):**
  - Exact zero-mismatch tensors: `fwd_carriers` (all blocks `0..7`), `fwd_hmem` (all blocks `0..7`), `fwd_kq_r` (all blocks `0..7`), `bwd_dcarrier` (all blocks `0..7`), `readout_voc` (`0/6291456`), `readout_bias` (`0/32768`) — all `bit_mismatches=0`, `rel_l2=0.000e0`, `cos=1.000000000`.
  - **`fwd_kq_sh` disclosure:** block `0` has `bit_mismatches=0/1048576`; **blocks `1..7` each have `bit_mismatches=499692/1048576`**.
  - Tensor Core / projection maxima across blocks `0..7`:
    - `wq`: max `rel_l2=5.600e-5` (`cos=0.999999998`, blk 7)
    - `wk`: max `rel_l2=5.528e-5` (`cos=0.999999998`, blk 2)
    - `wv`: max `rel_l2=5.024e-5` (`cos=0.999999999`, blk 7)
    - `tc_qk_dcarrier`: max `rel_l2=1.325e-6` (`cos=1.000000000`, blk 2)
    - `tc_v_dcarrier`: max `rel_l2=6.119e-7` (`cos=1.000000000`, blk 2)
    - `tc_shared_dhid`: max `rel_l2=4.654e-5` (`cos=0.999999999`, blk 0)
    - `tc_shared_din`: max `rel_l2=6.270e-5` (`cos=0.999999998`, blk 7)
    - `shared_up`: max `rel_l2=2.357e-5` (`cos=1.000000000`, blk 0)
    - `shared_down`: max `rel_l2=1.863e-5` (`cos=1.000000000`, blk 1)
    - `ro_proj`: `rel_l2=1.567e-5` (`cos=1.000000000`, blk -1)
    - `bwd_grad_w_conv`: max `rel_l2=9.007e-8` (blk 2); `bwd_grad_w_sh_out`: max `rel_l2=9.591e-8` (blk 2); `bwd_grad_w_sh_q`: max `rel_l2=1.295e-7` (blk 4); all `cos=1.000000000`.
    - `overflow_groups=0`.
  - Notes: `gate0_step0_gradcmp.log` omitted `--tokenizer`, so it printed `Uniform: NLL=10.397 BPB=6.000` (vs `3.944` with `--tokenizer`) and exited at export (`v10 export needs --tokenizer`). `gate0_step0_export.log` ran with `--tokenizer` (`clip_norm=0`, hence `grad_norm mean=NaN`), exported `uorlh_v1_step0_raw.uor-lut` (`60,534,784 B`) with `GPU==CPU parity=0xaf873f3d1ff70be7`, `disk reload parity=0x940d87350ca83dac`, `CSR cell_recall=6.57% -> 81.37%`.
- **Gate 0 Multi-Core CPU WASM SIMD128 (`gate0_multicore_cpu.log`, idle `loadavg=0.75`):**
  - `exact=true` across ALL `W=1,2,4,8`, `fp_core=0`, `fp_bar=0`.
  - `l2L3HotCoreBytes=3,404,232 B` (`3.25 MiB`), **`dramReadBytesStage3AFast=125,440 B ≤ 131,072 B`** (`meets128KiBFast: true`). *(Caveat: `dramReadBytesFullDepth=899,584 B` and `dramReadBytesAtEarlyExit80=280,269 B` exceed `128 KiB`; only the `FAST_S1_CSR2` path meets `≤ 128 KiB/tok`.)*
  - `FAST_S1_CSR2` (`122.5 KiB/tok`, zero MTP): `W=1: 4,064.61`, `W=2: 5,157.25`, `W=4: 6,272.06`, **`W=8: 7,410.07 raw tok/s`** (`135.0 µs/tok`: `dense=18.7, moe=27.6, csr=8.9, glue=78.4`).
  - `FULL` (8 blocks, step-0 untrained Stage 3A gate): `W=1: 2,008.30`, `W=2: 2,844.78`, `W=4: 3,223.07`, `W=8: 3,423.52 raw tok/s`.

---

## Gate 1 — Zero-Leakage 3-Arm Controlled Ablation (`3,000` steps = `12.29M` tokens, RTX 4090)

**Note on aborted initial runs (`arm0_ce_aborted1000.log`, `arm1_kl_aborted1000.log`):**
On the first pass (`--eval-every 1000`), `Arm 0` (`val_nll=6.5699`) and `Arm 1` (`val_nll=6.5787`) tripped the legacy 4k-vocab health gate at `gate1.rs:10868` (`step >= 500 && step == eval_every && val_nll >= Unigram - 1.0`, threshold `6.400`, vs `Uniform=10.397, Unigram=7.400, Bigram=4.435`). All 3 arms below ran to full `3,000` steps with `--eval-every 400` and identical hyperparameters.

| Metric (step 3,000) | Arm 0: CE Control (`arm0_ce.log`) | Arm 1: + Qwen4-32k KL `α=0.85` (`arm1_kl.log`) | **Arm 2 Clean: + Train-Only Engram + KL (`arm2_kl_engram_clean.log`)** |
|---|---:|---:|---:|
| Engram tokens scanned | N/A | N/A | **`5,559,092` (zero val overlap)** |
| Checkpoint size (bytes) | `56,266,752` | `56,266,752` | `60,534,784` |
| Train speed (`tok/s`) / wall | `51,467` (`238.8s`) | `48,709` (`252.3s`) | `43,867` (`280.1s`) |
| `val_nll` (step 0 → 3,000) | `10.5003 → 5.8847` (best `5.8801` @2800) | `10.5003 → 5.9087` | **`10.4213 → 5.5380`** |
| `est_BPB` (vs Uni `2.807` / Bi `1.683`) | `2.232` (`-0.575` / `+0.550`) | `2.242` (`-0.566` / `+0.559`) | **`2.101`** (`-0.706` / `+0.418`) |
| `Serve_Top1` (`n=64696`) | `19.66%` | `19.16%` | **`24.49%`** |
| `train_nll` (final) | `6.0151` | `5.5777` | `5.1379` |
| `Stage 3A` `eval_active_frac` / `active_blocks` | `0.2363` / `2.65` (`b=-2048`) | `0.2220` / `2.55` (`b=-2048`) | **`0.1971` / `2.38`** (`b=629`) |
| `b7_v/g_sc` (`XRAY step=3000`) | `139.6/128.0` | `140.5/128.0` | `138.3/2048.0` *(saturated at commit bound)* |
| `CSR` `topk=2` `cell_recall` | `85.79% → 97.05%` | `78.88% → 95.07%` | `81.62% → 95.21%` |
| `MTP-EVAL TF` (`n=8080`, **no Engram**) `primary_Top1` / `tok/cyc` | `18.12%` / `1.113` | `17.71%` / `1.109` | `15.56%` / `1.110` |
| `MTP-EVAL AR` (`192/192` exact, **has Engram**) `tok/cyc` | `1.887` (`71` cycles) | `1.688` (`77` cycles) | `1.369` (`84` cycles) |
| `overflow_groups` / plane mismatches | `0` / `0` | `0` / `0` | `0` / `0` |
| Prose `collapsed` / `avg_bi_uniq` (`5` prompts) | `5/5` / `0.136` | `5/5` / `0.145` | **`2/5` / `0.587`** |
| 30-task coding `pass@1` (`py/rs/js`) | `0/30` (`0/0/0`) | `0/30` (`0/0/0`) | `0/30` (`0/0/0`) |

*(Note: clean Arm 2 beats Arm 0 by **`-0.3467 NLL` / `+4.83% Serve_Top1`** and beats Arm 1 by **`-0.3707 NLL` / `+5.33% Serve_Top1`** on strictly disjoint held-out validation data. Also note `Arm 1` KL converged faster at steps 400–800 than `Arm 0`, then slightly trailed `Arm 0` at step 3,000 without Engram while showing lower train NLL `5.5777` vs `6.0151`. For provenance, the earlier leaked run `arm2_kl_engram.log` had `val_nll=5.5283`, `Serve_Top1=24.66%`.)*

### Clean Equal-Byte `--engram-null-perm` Control (`arm2_kl_engram_clean.uor-lut`)
Evaluated on identical `arm2_kl_engram_clean.uor-lut` bytes (`--steps 1 --lr 0.0`, reading `[VAL step=   0]` before step 1; temp re-export `tmp_null_perm_discard.uor-lut` was `60,391,424 B` because 1-step re-export omits the `143,360 B` `csr_readout` trailer — does not affect `[VAL step=0]` — and was deleted):
- **Live Engram (`arm2_engram_live_ctrl_clean.log`, `null_perm=false`):** `val_nll = 5.5379`, `est_BPB = 2.101`, **`Serve_Top1 = 24.49%`**
- **Permuted Engram (`arm2_engram_null_perm_clean.log`, `null_perm=true`):** `val_nll = 6.0295`, `est_BPB = 2.287`, **`Serve_Top1 = 15.68%`**
- **Zero-Leakage Causal Engram Delta:** **`-0.4916 NLL` (`-0.186 BPB`), `+8.81%` Serve_Top1**. Engram gate opened cleanly from `0.334 (bias=-128, wv_sc=16.0)` at step 1 to `0.751±0.122 (bias=229, tbl_rms=82.43, wv_sc=397.1)` at step 3,000.

### Confirmed Trainer Bug: `MTP-EVAL TF` Omits Engram
`run_v10_backbone_forward` (`gate1.rs:13524-13561`) has **no Engram parameter**, and `run_eval_mtp` (`gate1.rs:14447-14640`) runs teacher-forced forward without Engram. That is why `Arm 2 Clean` prints `MTP-EVAL TF primary_Top1=15.56%` vs `[VAL step=3000] Serve_Top1=24.49%`, and why `MTP-EVAL TF` showed near-zero delta between live (`16.37%`) and `null_perm` (`16.31%`). (`MTP-EVAL AR` calls CPU `forward_step_exact_with` at `gate1.rs:14654-14665`, which *does* run Engram.)

---

## Verbatim Greedy Prompt Completions (`eval_arm{0,1}.log`, `eval_arm2_clean.log`)

### `Arm 2 Clean` (`eval_arm2_clean.log`, `collapsed=2/5`, `avg_bi_uniq=0.587`, `pass=0/30`, `2,256–3,517 tok/s` single-thread)
- `"The quick brown fox"` → `", and the \`get\` that takes a list of integers.\n    \"\"\"\n    if n == 0:\n        return 0\n    return [1, 2, 3, 4, 5, "` (`bi_uniq=0.851`, `rep=7`, `2256.0 tok/s`)
- `"What is the capital of France?"` → `"\n\n</, b) {\n        return self._\n        self._1:\n        return self._1:\n        return self._1:\n        return self._1:\n        return sel"` (`bi_uniq=0.383`, `rep=29`, `2336.4 tok/s`)
- `"In mathematics, a prime number is"` → `" a list of the \`get\` that takes a list of integers.\n    \"\"\"\n    if n == 0:\n        return 0\n    return [1, 2, 3, 4, 5,"` (`bi_uniq=0.830`, `rep=8`, `3207.9 tok/s`)
- `"def is_palindrome(s: str) -> bool:\n"` → `"    def __n) {\n        return self._1:\n        return 0;\n        }\n    }\n}\n\`\`\`\n\n**Sample Input:**\n\`\`\`\n\`\`\`\n\n**Sample Input:**\n\`\`\`\n\`\`\`\n\n"` (`bi_uniq=0.660`, `rep=16`, `3517.4 tok/s`)
- `"function sumEven(arr) {\n"` → `"        return self._\n        self._1:\n        return self._\n        self._1:\n        return self._1:\n        return self._1:\n        return"` (`bi_uniq=0.213`, `rep=37`, `2345.8 tok/s`)

### `Arm 0` (`eval_arm0.log`, `collapsed=5/5`, `avg_bi_uniq=0.136`, `pass=0/30`)
- `"The quick brown fox"` → `":\n    \"\"\"\n    }\n    }\n    }\n..."` (`bi_uniq=0.128`, `rep=41`)
- `"What is the capital of France?"` → `"\n- A list of the \`n\` that the \`n\`..."` (`bi_uniq=0.213`, `rep=37`)
- `"def is_palindrome(s: str) -> bool:\n"` → `"    \"\"\"\n    \"\"\"\n    }\n    }\n..."` (`bi_uniq=0.106`, `rep=42`)

### `Arm 1` (`eval_arm1.log`, `collapsed=5/5`, `avg_bi_uniq=0.145`, `pass=0/30`)
- `"The quick brown fox"` → `":\n    return [\n    return [\n..."` (`bi_uniq=0.106`, `rep=42`)
- `"What is the capital of France?"` → `"\n- \`n\`\n- \`n\`\n- \`n\`\n    return 1\n    return 1..."` (`bi_uniq=0.213`, `rep=37`)
- `"def is_palindrome(s: str) -> bool:\n"` → `"    return 1\n    return 1\n    }\n    }\n..."` (`bi_uniq=0.149`, `rep=40`)

*(Note: `eval_arm0.log` and `eval_arm1.log` single-thread `tps` were `857–1,901 tok/s` due to concurrent GPU/CPU load on `wick`.)*

---

## Multi-Core CPU WASM SIMD128 Benchmark on Clean `Arm 2` (`arm2_multicore_cpu_clean.log`)

- **Host & Load:** `wick` (AMD Ryzen 9 9950X, `32` logical CPUs), `loadavg=3.77,2.31,2.42` → `3.95,2.37,2.44`.
- **Exactness & DRAM Budget:** `exact=true` across ALL `W=1,2,4,8`; `fp_core=0`; `fp_bar=0`; **`dram_fast_B = 125,440 B ≤ 131,072 B`** (`meets128KiBFast: true`); `l2L3HotCoreBytes=3,404,232 B`. *(Caveat: `dramReadBytesFullDepth=899,584 B` and `dramReadBytesAtEarlyExit80=280,269 B` exceed `128 KiB`.)*
- **Clean `Arm 2` (`arm2_multicore_cpu_clean.log`, `loadavg=3.77`):**
  - `FULL` (live trained Stage 3A early-exit): `W=1: 3,875.51`, **`W=2: 5,567.46`**, `W=4: 5,506.66`, `W=8: 4,416.48 tok/s`
  - `FAST_S1_CSR2` (`122.5 KiB/tok`): `W=1: 4,058.28`, **`W=2: 5,677.91`**, `W=4: 4,629.29`, **`W=8: 6,438.62 raw tok/s`** (`155.3 µs/tok`: `dense=21.2, moe=31.1, csr=6.3, glue=94.7`; `ref_mtp123=7,919`, `ref_mtp214=13,798`).
- **Earlier Contended Run (leaked `arm2_multicore_cpu.log`, `loadavg=8.91 → 9.08`):** `FULL W=2: 5,413.63`, `FAST_S1_CSR2 W=8: 4,832.10 raw tok/s`.
- **Uncontended Step-0 Reference (`gate0_multicore_cpu.log`, identical `60,534,784 B` shape, `loadavg=0.75`):** `FAST_S1_CSR2 W=8: 7,410.07 raw tok/s` (`ref_mtp123=9,114`, `ref_mtp214=15,880`).

---

## Honest Assessment & Next Options

**What is proven (clean, zero-leakage):**
1. Native **`UORL-H v1` (`60.5 MB`, `122.5 KiB/tok` `FAST_S1_CSR2` fast path)** runs end-to-end with zero FP opcodes, bit-exact `GPU == CPU == Multi-Core WASM SIMD128`, `overflow_groups=0`, `95.21%` CSR `topk=2` recall over `32,768` tokens, and **`6,438.62 raw tok/s` at `W=8` (`5,677.91` at `W=2`, `5,567.46` live `FULL W=2`)** even under `loadavg=3.77–3.95` (`7,410.07 raw tok/s` at `loadavg=0.75` in Gate 0).
2. **Train-only one-pass Tier-A Engram works causally and dramatically:** **`-0.4916 NLL` (`-0.186 BPB`) / `+8.81% Serve_Top1`** vs its own equal-byte `--engram-null-perm` control, **`-0.3467 NLL` / `+4.83% Serve_Top1`** vs CE control, **`4.3×` higher bigram diversity** (`0.587` vs `0.136`, `2/5` collapsed vs `5/5`), and fewer active blocks (`2.38` vs `2.65`).

**What is NOT proven yet (honest capability gap):**
- At `6M`-active / `12.29M` tokens (`3,000` steps, `< 5 min` on a 4090), clean `val_nll` is **`5.5380`** — still **`+1.103 NLL` above the Bigram baseline (`4.435`)** — prose/code completions are incoherent mixed-template fragments (`2/5` collapsed), and `pass@1` is **`0/30`**. This is a **pipeline proof**, nowhere near usable chat or frontier quality yet.

**Next options for Casey:**
1. **Option A (Fix `MTP-EVAL TF` + Gate 2 Scale Probe ~20–30 min):** Wire Engram into `run_v10_backbone_forward` / `run_eval_mtp` (`gate1.rs`), stop `b7_v/g_sc` saturating at `2048.0`, expand one-pass Engram (`sites=[0,1]` / higher-order N-grams), and run a short Gate 2 probe on a larger Qwen4 `UORD` stream to test crossing below `Bigram=4.435` and getting nonzero `pass@1` before any multi-hour run.
2. **Option B (Commit Gate 0/1 Clean Tooling + Receipts First):** Commit the audited Gate 0/1 edits and archived logs to `main` (pushed to `origin/main`) and update `docs/uor-r4-complete-roadmap.md`, then execute Option A.
