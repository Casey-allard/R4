# Lens: Measurement, process and risk (13 Dec 2026)

Reviewer lens 6 of 6. Research and planning only; nothing was run except small reads of the R4 clone (R4 @ 7e5b8b7) and arithmetic. VERIFIED = seen in a file, log or code (path:line or log line). INFERRED = my reasoning. "Milestone" replaces "gate" throughout, per Casey's 13 Dec mandate: every measure tracks progress and triggers a path decision. None of them stops the march.

## 1. Summary

1. The R4 native line has one excellent instrument (bit-exact GPU = CPU = disk parity) and a set of weak ones. Rung 1 cannot fail. Rung 3 is three hand-read prompts. The only baseline is a bigram. BPB rests on a bytes-per-token estimate from 16,384 tokens. Speed comes from sub-second runs on a shared machine. Nothing measures the browser path on trained weights.
2. Two numbers in the Gate 2E report are already in conflict, VERIFIED by arithmetic. The report says 2D.1's best val NLL was "about 3.13", but 2D.1's 2.160 BPB at the trainer's own 1.857 bytes/token is 2.780 nats. The 6m model therefore gained about 0.00 nats over 1.5m, not 0.34. The brief's "~no gain" reading is the right one.
3. The tier names are not parameter counts (VERIFIED, `uor-r4-core/src/lib.rs:84-122`). The "6m" tier holds about 285 M sparse 2-bit weights (~5 M active per token) in a 79.9 MB file. Any scaling claim or matched baseline has to name total parameters, active parameters and bytes.
4. Rung 3 is not calibrated to scale. The SmolLM2-135M transformer, trained on 2 T tokens, scores 4.1 on TriviaQA and 1.4 on GSM8K. A model with ~5 M active weights and 246 M tokens failing "capital of France" says nothing yet about the architecture. Only a matched baseline on the same tokens can say whether a failure comes from scale or from the architecture.
5. The end target, from DeepSeek-V4-Flash's model card: 284 B total / 13 B active parameters; MMLU-Pro 83.0 (no thinking) / 86.4 (thinking); GPQA-Diamond 71.2 / 87.4; LiveCodeBench 55.2 / 88.4; SWE-Verified 73.7 / 78.6; SimpleQA-Verified 23.1 / 28.9.
6. I propose one always-on scoreboard with six columns: test bits per byte (real byte counts) against modified Kneser–Ney and two matched transformers; continuous QA signals that move before generation works; sealed blind chat rungs R3–R7; a tiered public-benchmark ladder ending at the V4-Flash table; speed on trained weights in native code and in the browser; and package size and time to first token from Hugging Face.
7. Every geometric or mechanism claim gets an automatic equal-bytes ablation arm (permuted, shuffled, frozen or zeroed), run alongside training at a small proxy tier. Its result is a "credit" column, never a stop.
8. The 64-failure census becomes nine automated anti-gaming checks. The most important is a mutation test of every instrument: each eval is also run on a sabotaged model, and if the sabotaged model passes, the eval is marked VOID.
9. The two hard tensions, stated once in §3: 1 GB holds 8×10⁹ bits against V4-Flash's ~150 GB, and 10k tok/s on one browser thread allows at most ~1–2.5 MB of DRAM-resident active weights per token. Both have mechanism-level routes; each gets an early test.
10. Process risk is as large as model risk: three studio codebases, two vendors writing code, a trainer format (UORL v7/v8) that the studio cannot load, and a history in which 33 of 64 failures were instruments or process. The cheapest fix is one contract test, trainer → HF → studio → token checksum, run on every checkpoint.

## 2. What the evidence says, through this lens

### 2.1 Instrument inventory, with gap-list status

| Instrument | Status | Evidence |
|---|---|---|
| GPU = CPU = disk bit-exact parity, and output-token checksum | BUILT+MEASURED | `uor-r4-cuda-train/src/gate1.rs:2564-2585`; wick events l.52, 81-85; final `0x3d4a07c547beadbc` |
| Held-out split | BUILT+MEASURED, with defects | `gate1.rs:1108-1120`: val = the **last** 2 M tokens of the packed file; the corpus is Fisher–Yates shuffled at packing (`uor-r4-cpu-serve/src/main.rs` packer, "splitmix64 Fisher-Yates", ~l.797). Eval reads strided windows of the slice (`gate1.rs:487-499`), n = 63,836 scored positions (events l.103) |
| BPB | BUILT, estimated | `gate1.rs:1141-1149`: bytes/token = decoded length of the first 16,384 val tokens, 2.5 if the tokenizer is missing. Ratios used: 2.083, 2.286 and 1.857 on different corpora [diagnosis §3.3] |
| Unigram / interpolated-bigram baselines | BUILT+MEASURED | `gate1.rs:1151`; bigram 3.117 BPB / 21.01% top-1 (events l.368) |
| Modified Kneser–Ney baseline for R4 | ABSENT | G6 never run [diagnosis §5] |
| Matched transformer | ABSENT in R4; existed once in uor-r4 (`scripts/baselines/tf_baseline.py`, C4, 27–28 Nov) | L-PROCESS-11 |
| Rung 1, Clifford-store recall | BUILT+MEASURED, **unfailable** | 20-step smoke models score 100% (events l.53, 82-84, 175-179); the store adds +2048 logit [L-MODELS-28] |
| Rung 3, QA | BUILT, unscored | `gate1.rs:2694-2766`: three fixed prompts, printed only after `[DONE TRAIN]`, judged by reading |
| Rungs 4–5 (multi-turn told-fact recall, instruction following) | ABSENT in R4 | the M2 sealed-blind protocol exists in uor-r4 (L-PROCESS-10) |
| Public benchmarks | ABSENT | none run on any native line |
| Seed variance | ABSENT | every R4 gate is a single seed |
| Mechanism ablations (G1–G10) | ABSENT | diagnosis §5 |
| Native CPU speed on trained weights | BUILT+MEASURED, noisy | 6m: 5,973–5,990 tok/s on 1 thread, 84–87k on 32 (events, final report). The v18.1 file read 7.5–10.7k on 1 thread depending on load (events l.124-125, 425) |
| Browser speed on trained weights | ABSENT | the loader reads UORL v2–v6 only; the in-browser Gate 0 used LCG-random weights: 1.5m tier at 1,981 tok/s vs 10.4–10.7k native (REPORT.md:76, 174) |
| Studio metric labels | DEFECTIVE | "0 floats / 0 MatMul / 0 Softmax" is hard-coded text (`ModelsView.tsx:~980`); the 362,845 tok/s "draft kernel" runs no model (REPORT.md:170-175) |
| Package size | MEASURED | 6m `.uor-lut` 79,889,600 B, sha256 `4d3b5cd1…` (final report) |

### 2.2 What the Gate 2E numbers mean (VERIFIED arithmetic, INFERRED reading)

- The bytes/token constant: 4.013 nats / ln 2 / 3.117 BPB = 1.857 bytes/token for the bigram. The same constant reproduces 2D.1's step-1,000 line (3.4589 / 0.6931 / 2.687 = 1.857). So 2D.1's best of 2.160 BPB is 2.160 × 1.857 × 0.6931 = **2.780 nats**, against 2E's best of **2.786 nats**. The report's "about 3.13 → 2.786" (events l.696) is wrong. 4× the tier size gave no measurable gain. This is itself an instance of F-category "records over results": a hand-written comparison number that nothing checks. Fix: comparisons are computed from logs by script, never typed.
- The best checkpoint came at step 4,000 of 20,000, chosen on the same val slice it is reported on. Learning rate was still 0.00183 then (events l.115), and val worsened afterwards (2.164 → 2.255 BPB). That pattern points to instability (expert collapse 119 → 94 at step ~5,700; `w_conv` and `w_sh_out` pinned at 2.000), not to convergence. Choosing the best of 20 evals on the reporting slice also biases the reported number low. Small here, but it compounds over a programme.
- Train NLL swings 2.49 ↔ 3.79 between logged steps 100 apart (events l.123-138). Batches are 24 rows clustered within ~2.5 M tokens of a sequential cursor (`gate1.rs:229-233`, `1469-1484`), so the logged train NLL carries heavy batch noise. Health judgements need a smoothed train curve and a fixed val, not single lines (INFERRED).
- Rung 3 replies fall into Arabic, Russian or LaTeX after ` Question:`. An automated language-consistency score would have flagged this at every eval, not just at the end. The trainer prints samples only after training (`gate1.rs:2655-2766`, after `[DONE TRAIN]` at 2517).
- Scale calibration: SmolLM2-135M (2 T tokens): HellaSwag 42.1, ARC 43.9, MMLU-cloze 31.5, TriviaQA 4.1, GSM8K 1.4; its Instruct version has IFEval 29.9 and MT-Bench 1.98. SmolLM2-360M-Instruct (4 T tokens): IFEval 41.0, MT-Bench 3.66 [HF model cards]. A ~5 M-active model at 246 M tokens failing open QA is the expected outcome for **any** architecture at that scale (INFERRED). Rung 3 as a binary is the wrong instrument at this stage; §4 replaces it with graded measures.

### 2.3 What the census says about instruments (VERIFIED from ledger-process)

33 of 64 primary failures were instrument (16) or process (17) failures, peaking in Oct–mid-Nov (12 of 20). Each truth came from a small set of controls: permuted nulls (Mar), the honesty pass (8 Sep), `nokv` (30 Nov), the matched comparator (27 Nov, which found the 8-rival kernel cap worth 1.065 bits), sealed blind panels (dev 105/60/56/72 → blind 51/15/22/7 against a bar of 52), and the owner reading served replies. The costliest defects sat in the scoring path for weeks. The baselines also drifted weaker over time: KN beat every uor-r4 trunk in November, and R4's December bar is a bigram.

## 3. Hard constraints and bounds (stated once, with the route through each)

**B1. Package size against knowledge.** 1 GB = 8.0×10⁹ bits. DeepSeek-V4-Flash has 284 B parameters in FP4/FP8 mixed precision, i.e. ~142–170 GB. Matching it inside 1 GB means 0.028 bits per original parameter, a 140–170× compression *beyond* FP4. Knowledge-capacity work puts LMs at about 2 bits of stored knowledge per parameter (Allen-Zhu & Li, *Physics of LMs 3.3*, arXiv 2404.05405); on that basis a 1 GB file can hold at most ~8×10⁹ bits of facts *of any kind*, and V4-Flash's parameter budget can hold ~5.7×10¹¹. Reasoning skill compresses better than facts, so the tension is sharpest on SimpleQA- and MMLU-style knowledge. **Route:** a <1 GB reasoning core plus prime-addressed UOR knowledge shards, fetched on demand by exact content address. The "prime router" role is exact addressing, and given addresses worked in 80/80 recall tests [diagnosis §4.1]. Report two numbers: core bytes, and bytes fetched per benchmark. **Earliest test:** a knowledge-density curve, i.e. closed-book fact recall (TriviaQA-style cloze) per MB at three sizes, against open-book recall with the store. It needs a few GPU-hours at the 256k/1.5m/6m tiers.

**B2. Single-thread browser speed against active bytes.** Decode tok/s ≤ (sustained bandwidth to the active weights) ÷ (active bytes per token). One desktop thread streams roughly 20–40 GB/s from DRAM (INFERRED; to be measured). 10,000 tok/s therefore allows **≤ 2–4 MB of DRAM-fetched active weights per token**, and the measured WASM penalty (1,981 vs 10.4–10.7k tok/s for the same 1.5m shape, REPORT.md:76) cuts that to ~0.5–1 MB in the browser unless the active set stays in cache. The 6m tier already touches ~1.18 MB of expert weights per token (`lib.rs:100-112`, computed: 12 blocks × top-2 × 2×512×192 × 2 bits), and it serves 5,990 tok/s natively. A model with V4-Flash's 13 B active parameters at 1.58 bits would need ~2.6 GB per token: ~1,000× over budget. **Routes:** (a) a cache-resident hot set (L2/L3) with routed cold experts; (b) multi-token prediction and self-speculative decoding, i.e. k tokens per weight pass; (c) define the 10k number precisely and measure it both ways: single-stream and batched aggregate. **Earliest test:** a WASM-SIMD bandwidth and roofline microbenchmark in Chrome on the target laptop, plus the trained 6m file in the browser. One engineer-day once the loader reads v8.

**B3. Training compute.** At 16.5k tok/s on the 4090 (events, final report), 1 T tokens takes 1.9 years. SmolLM2-360M used 4 T tokens; the Qwen3 small models used ~36 T. Reaching even Qwen3-4B-Base class (MMLU-Pro 50.6, GSM8K 87.8, arXiv 2505.09388) natively needs rented clusters and/or distillation. **Earliest test:** the tokens-to-target extrapolation from the scaling sweep in §4 (M1), which prices every later phase.

## 4. Recommended work: milestones with measures (never blocking)

Every milestone states its measure, data, hardware, the trigger that changes the path, and its cost. Hardware names: **wick** = RTX 4090 + Ryzen 9 9950X; **M1** = Apple M1 (already in use); **browser rig** = Chrome stable on the M1 and on one x86 laptop, named in the receipt.

### Phase 0 (days 1–5): instruments first, in parallel with whatever is training

- **M0.1 Scoreboard v1.** One script that writes a signed JSON receipt per checkpoint: checkpoint sha256, git sha, corpus sha, hardware, load average. The dashboard renders only receipts; no hand-typed numbers. Cost: 2 engineer-days.
- **M0.2 True bits per byte.** Count the UTF-8 bytes of the actually scored targets, over the whole evaluated slice. Split the current 2 M tail into **val** (checkpoint selection) and **test** (reporting only, never used for selection); add a frozen copy so that tokenizer changes stay comparable. Cost: 0.5 day.
- **M0.3 Baselines on the same tokens.** (a) Modified Kneser–Ney orders 3 and 5 on token IDs (KenLM `lmplz`) over the same 747 M train tokens, scored on the test slice with the same mask; ~1 CPU-hour on wick. (b) Two matched transformers as **measuring sticks only**, trained on the same token stream: T-active, matched in non-embedding parameters touched per token (~5–6 M); and T-bytes, matched in file bytes (~80 MB, i.e. a ~300 M-weight BitNet-style ternary model, or a 40 M bf16 model). Each runs to 246 M tokens: ~1–3 GPU-hours on the 4090. Cost: 2 engineer-days.
- **M0.4 Mutation test of the eval suite** (§6, rule A1). Rung 1 will come back VOID as a capability rung. Rename it "store integrity" and keep it as an engineering test.
- **M0.5 Continuous QA signals** that move long before free text works:
  - *answer-likelihood rank*: on a sealed panel of 500 short questions, each with one gold answer and 3 distractors, the share where gold has the lowest NLL;
  - *gold-answer NLL* in bits per byte;
  - *language consistency*: the share of replies whose language ID matches the prompt's;
  - *first-divergence* and *repetition rate* on free-running continuations.
  Run all four at every eval, not only after training. Cost: 2 days.
- **Milestone measure:** the receipt for v19-best shows test BPB against KN5, T-active and T-bytes, plus the four QA signals. **Path triggers:** see DP1 and DP5 in §5.

### Phase 1 (weeks 1–3): does the architecture convert parameters and tokens into loss?

- **M1.1 Scaling sweep.** Tiers 256k / 1.5m / 6m, each at 2 seeds and 3 token budgets (60 M, 120 M, 246 M), against the transformer at three matching sizes. Fit L(N, D). On wick at 16–60k tok/s that is ≈18 runs × ~2 h ≈ **36 GPU-hours on the 4090**, ~$30 if rented. Measures: the fitted size exponent α_N for R4 against the transformer; seed σ; expert-alive fraction and cap-saturation fraction per eval.
- **M1.2 Health signals on the dashboard, not as stops:** router entropy, alive experts, the share of weights at a clamp cap, val curves per data domain (code, maths, non-English, chat).
- **Milestone measure:** α_N(R4) / α_N(T) ≥ 0.7 and test BPB ≤ KN5 − 0.15 at the 6m tier. **Path triggers:** DP2.

### Phase 2 (weeks 2–6, overlapping): mechanism credit, run automatically (§5 of the ablation protocol)

- G1 kept-fibre Hopf, G3 trained and renormalised `w_rotor`, G5 shuffled S³, G8 memory ablation with store OFF, G7 margin loss or softmax-teacher read, and G4 icosian pair (QM2) against ternary at equal bytes. Proxy: the 1.5m tier, 100 M tokens, 2 seeds, ~0.5 h per arm at ~59k tok/s. About 30 arms ≈ **15 GPU-hours**.
- **Milestone measure:** each component carries a credit = ΔBPB(arm − control) / seed σ, plus Δ on the MQAR store-OFF and answer-likelihood rank. **Path triggers:** DP3, DP4, DP8.

### Phase 3 (weeks 4–10): chat rungs with sealed blind panels

Definitions. Every rung has a null score (KN5 and T-active) printed beside it, plus a lookup-ablation arm.

| Rung | Measure | Panel | Milestone ladder (numbers move up, nothing blocks) |
|---|---|---|---|
| R1 in-context selection (network, store OFF) | MQAR accuracy at 64/256/1024 keys; induction copy at 512/4,096 tokens | synthetic, regenerated per seed | 50% → 90% at 256 keys |
| R2 continuation | language consistency, first-divergence, repetition, test BPB | 1,000 sealed held-out prompts | ≥95% language match; repetition ≤ T-active |
| R3 single-turn QA | answer-likelihood rank (4-way) + exact/alias match of generated answers | 500 sealed questions, blind-authored, hash committed | rank ≥ T-active; exact match ≥ 10% → 30% → 60% |
| R4 multi-turn told-fact recall | complete pairs / 128 on a fresh sealed draw; controls `nokv`, `role_swapped`, `no_memory` | M2 protocol (L-PROCESS-10) | 52/128 → 100/128 |
| R5 instruction following | IFEval (public, verifiable) | IFEval | 29.9 (SmolLM2-135M-Inst) → 41.0 (360M-Inst) → 80+ |
| R6 reasoning / code | GSM8K, EvalPlus/HumanEval+, then MMLU-Pro, GPQA-Diamond, LiveCodeBench, HMMT | public | tier ladder below |
| R7 self-knowledge | 200 sealed questions about R4/UOR, answered from the shipped package only | blind-authored | ≥80% |
| R8 prime-router correctness | exact store: recall at 10⁴–10⁷ objects, gcd/containment queries, zero false positives; latency | synthetic + UOR objects | 100% exact, latency budget |

**Public capability tiers** (the end target is V4-Flash, model card):

| Tier | Reference model | Scores to meet |
|---|---|---|
| T1 | SmolLM2-135M | HellaSwag 42.1, ARC 43.9, PIQA 68.4, MMLU-cloze 31.5 |
| T2 | SmolLM2-360M / -Instruct | HellaSwag 54.5, ARC 53.0, IFEval 41.0, MT-Bench 3.66 |
| T3 | Qwen3-1.7B-Base | MMLU 62.6, MMLU-Pro 36.8, GSM8K 75.4, EvalPlus 52.7 |
| T4 | Qwen3-4B (Base / thinking) | MMLU-Pro 50.6, GSM8K 87.8; GPQA-Diamond 55.9, AIME'24 73.8, LCB v5 54.2 |
| T5 | DeepSeek-V4-Flash, no thinking | MMLU-Pro 83.0, GPQA-Diamond 71.2, LCB 55.2, HMMT-Feb-26 40.8, SWE-Verified 73.7, SimpleQA-V 23.1 |
| T6 | DeepSeek-V4-Flash, thinking (high) | MMLU-Pro 86.4, GPQA-D 87.4, LCB 88.4, HMMT 91.9, Codeforces 2816, SWE-V 78.6 |

Every public score is run with `lm-evaluation-harness` (or each benchmark's official harness), with the config hash in the receipt, and a 13-gram contamination check of each benchmark against the training corpus. Cost of Phase 3: ~5 engineer-days for panels and harness; ~2 GPU-hours per full eval at small tiers.

### Phase 4 (continuous from week 2): speed and package, measured on trained weights only

- **Native:** single stream, 1 thread and all cores, on wick and the M1. ≥10 s per run, ≥5 runs, median and IQR, load average < 0.5 recorded (or `taskset` on an isolated core), output-token checksum required.
- **Browser:** the actual studio path loading the actual HF file, single-thread WASM and WebGPU separately, on the browser rig. Measures: decode tok/s, prefill tok/s, TTFT, and cold time from HF download start to first token, with a storage-quota check.
- **Package:** bytes on HF (raw and compressed), plus bytes fetched per benchmark when the store is used (B1).
- **Milestone ladder:** browser single-thread decode on trained 6m weights ≥ 2k → 5k → 10k tok/s, at a held or improved test BPB. **Path trigger:** DP6.

### Phase 5 (rolling): scale-up planning

Price the tokens needed to reach T3/T4 from the M1.1 fit and the distillation plan (training lens). Tracked as an estimate on the dashboard and re-fitted after every new scale point.

## 5. Decision points (measured result → path)

- **DP1 (week 1): KN5 vs R4 at equal tokens.** If R4 6m test BPB is worse than KN5, the trunk is not using context beyond n-grams: put the next two weeks into reads and selection (G7, G8) and the router or cap instability before spending more compute. If R4 is within 0.1 BPB of T-active, proceed to scale.
- **DP2 (week 3): scaling exponent.** If α_N(R4) < 0.5 × α_N(T), the added parameters are not being used. Likely causes are dead experts, pinned caps and the untrained rotor; switch effort to router and normalisation (learned-router balance, cap-free scaling, renormalised S³) and re-run the 3-point sweep. If α_N(R4) ≥ 0.7 × α_N(T), buy tokens: the bottleneck is compute and data.
- **DP3 (week 4–6): geometry credit.** A component whose credit is below 2σ after training (G1, G3, G5) moves from "router of meaning" to the roles where geometry measurably helped: weight codebooks and exact group arithmetic [diagnosis constraint 3]. It stays in the codebase only if it costs no serving bytes, and its label changes to say so. Credit ≥ 2σ: promote it, and scale it in M1.1.
- **DP4: hard read.** If the pure integer hard read reaches < 50% on store-OFF MQAR at 256 keys while a softmax-teacher-trained, integer-served read reaches > 90%, adopt train-soft / serve-hard (the D97 pattern) for every learned address. The serving rule is unchanged: no softmax or exp at serving.
- **DP5: is Rung 3 a scale failure or an architecture failure?** If T-active also fails answer-likelihood rank and exact match at the same tokens, the failure is scale and data: keep the architecture and scale it. If T-active clearly passes and R4 does not, the failure is architectural: go to DP2/DP4 remedies.
- **DP6: browser roofline.** If the measured WASM single-thread bandwidth ÷ active bytes per token comes out below 10k, multi-token prediction and self-speculative decoding plus a cache-resident hot set become mandatory design items. Report single-stream and batched-aggregate throughput separately.
- **DP7: knowledge density.** If closed-book fact recall per MB flattens across the three tiers while open-book recall with the UOR store rises, knowledge goes to content-addressed shards and the "<1 GB" claim becomes "core < 1 GB + N MB fetched".
- **DP8: weight codec.** If QM2 icosian pairs at equal served bytes beat ternary by ≥ 2σ BPB and serve within 1.5× of ternary tok/s, adopt QM2 as the serving codec. That would be the first served geometric win.
- **DP9: format.** If the latest trained checkpoint cannot be loaded and chatted with in the studio within 7 days of training, freeze the format and spend the next sprint on the loader before training anything new.

## 6. Anti-gaming automation (from the 64-failure census)

Each rule is a script or CI check that runs automatically and produces a flag on the dashboard. None blocks a merge or a run; flags are shown beside the number they qualify.

- **A1. Mutation test of every instrument** (F09, F48, F58). Each eval also runs on four saboteurs: random weights; a 20-step model; store or memory OFF (and store ON with random network weights); and a context-shuffled input. If any saboteur reaches ≥ 50% of the real score, the eval is marked VOID for capability claims. Rung 1 is VOID today. Gate 0 `nokv` 20/20 would have been caught on day 1.
- **A2. Null beside every number** (F27, F52-53). The dashboard refuses to render a score without its null (KN5, T-active, store-OFF). A "pass" is defined against the null, never against an absolute bar alone.
- **A3. Sealed panels with read counts** (F50, F51, L-PROCESS-10). Panels are blind-authored and stored outside the repo; only their sha256 is committed before training. The scorer prints aggregates only. Every read is logged; after 3 reads a panel is demoted to development and a fresh draw replaces it. The dashboard plots the dev-vs-blind gap; a gap > 2× blind σ flags "dev overfit".
- **A4. Contamination check** (F27: 62.5% of references were verbatim train replies). 13-gram overlap of every panel and benchmark item against the train corpus; overlapping items are excluded and counted.
- **A5. No hand-typed numbers.** Comparisons (like "3.13 → 2.786") are generated from receipts. A CI lint fails any studio string matching a speed, accuracy or op-count literal (`ModelsView.tsx:~980`, REPORT.md:170-175) unless it reads from a receipt. The studio shows "unmeasured" when no receipt exists.
- **A6. Semantic op audit** (F59, C35). Lexical ratchets are replaced by a counting build of the serving forward that tallies executed float ops, exp/div/sqrt and dot products longer than k per token, at runtime. A quantised softmax transformer then fails, as it should.
- **A7. Records are not results** (F14, F16, F26, F63). The dashboard has no PR counts, "gates passed" or heartbeats. Its headline row is the latest receipt's test BPB, R3 rank, IFEval and browser tok/s. A weekly digest lists the retained, gained and lost points (L-PROCESS-33).
- **A8. Selection hygiene.** Checkpoints are chosen on val and reported on test. Single-seed results carry a "1 seed" badge, and a claim of improvement needs Δ > 2σ, with σ from M1.1.
- **A9. Every limit is a logged parameter** (F42, the 8-rival kernel cap; the `w_conv`/`w_sh_out` caps at 2.000). The trainer prints every clamp, cap, top-k and kernel limit, plus the share of values at each limit, at every eval. A limit saturated over 20% flags red.

## 7. The ablation protocol (cheap, automatic, never a gate)

1. **Registry.** Each mechanism flag in the trainer, e.g. `rotor`, `hopf_fibre`, `sh_memory`, `h4_router`, `cayley_dickson_attn`, `kuramoto_clock`, `icosian_codec`, declares its control: *permuted* (same values, randomly reassigned), *shuffled* (input order destroyed), *frozen* (random init, no gradient), *zeroed*, or *replaced* (a plain learned linear map of identical byte count). The gain channel is identical in all arms (the D5 confound).
2. **Equal bytes and equal FLOPs.** Every arm is checked against the control on file bytes and active bytes per token; mismatches over 1% are flagged.
3. **Proxy schedule.** At every new architecture commit, a shadow job trains control and arms at the 1.5m tier on 100 M tokens with 2 seeds, on idle 4090 time (~0.5 h per arm). It reports credit = ΔBPB / σ, plus Δ on MQAR store-OFF and on the answer-likelihood rank.
4. **Scale confirmation.** Components with credit ≥ 2σ are re-tested once at the next tier up (an effect that vanishes with scale is common).
5. **Display.** A "geometry credit" column on the scoreboard. Components with no credit are still allowed to ship; they are labelled "no measured contribution".
6. **For Casey's new mechanisms** (Cayley–Dickson / SpiralCore attention, Kuramoto clock, nested S³ "spheres within spheres", Cl(0,6) weights): each enters with its control arm defined at the same time it is written. That is how the "every trick in the book" goal becomes demonstrable instead of asserted.

## 8. Risk register (top 10)

P = probability that the risk bites without mitigation; I = impact on the updated goal.

| # | Risk | P / I | Earliest cheapest test | Alternative route if it comes back badly |
|---|---|---|---|---|
| 1 | **The architecture does not scale**: 1.5m→6m gave 0.00 nats; experts collapse; caps pinned | 0.5 / Very high | M1.1 3-point sweep with matched transformer, 36 GPU-h | fix router, caps and normalisation; else take the matmul-free ternary trunk with proven scaling (BitNet/MatMul-free LM) and put the geometry in codec and memory |
| 2 | **Learned addressing gets no gradient** with hard selection, so R3/R4 never move | 0.7 / Very high | G7 on MQAR store-OFF at the 1.5m tier, 2 GPU-h | train soft (softmax-family or margin loss), serve hard integer (D97) |
| 3 | **<1 GB cannot hold V4-Flash knowledge** (B1) | 0.95 for full equivalence / High | knowledge-density curve, closed-book vs store, 4 GPU-h | core + UOR prime-addressed shards; report core bytes and fetched bytes |
| 4 | **10k tok/s single-thread in the browser** is unreachable at the required active size (B2) | 0.8 / High | WASM bandwidth microbenchmark + trained 6m in the browser, 1–2 days | MTP and self-speculative decoding, cache-resident hot set, batched aggregate reported separately |
| 5 | **Instrument defects keep producing false results** (Rung 1, est-BPB, the 3.13 slip, noisy speed) | 0.9 now / High | A1 mutation test + M0.2, 3 days | none needed; this is fixable outright |
| 6 | **Three studio codebases and two vendors diverge** (Casey-allard/r4 by AI Studio, the uor-r4 Foundry fork, lexlean-r4); the trainer writes v7/v8, the studio reads v2–v6 | 0.8 / High | contract test on every checkpoint: trainer → HF → studio loader → chat → output checksum equal to CPU serve | one format spec with a version table owned by one crate; AI Studio and Claude in separate branches joined by contract tests; Casey's merge into uor-r4 uses the contract test as its acceptance check |
| 7 | **Geometry is inert** (untrained `w_rotor`, unnormalised S³) and the thesis cannot be shown | 0.6 / Medium–High | G3/G5 arms, 3 GPU-h | geometry as codec (QM2) and exact group arithmetic; honest labels |
| 8 | **Data and compute shortfall**: 246 M of 747 M tokens seen; capability tiers need 10¹²+ tokens; 1 T tokens ≈ 1.9 years on one 4090 | 0.9 / High | M1.1 extrapolation + data-fitness audit (assistant share, language mix, answer-not-reasoning), 1 day | distillation from an open teacher (check licence), rented H100 bursts, curriculum on capability-dense data |
| 9 | **Purity rules regress training** again (D23/D32 history, F18/F21/F54) | 0.4 / High | dual-track arm: same model trained pure vs trained with a soft teacher, serving identical | rule split: serving rules are absolute, training rules are tied to measured cost (diagnosis constraint 8) |
| 10 | **Process velocity without steering**: autonomous loops, self-certification, owner-hours as the bottleneck, "never stop" read as "never measure" | 0.6 / High | weekly digest of receipts only; count units since the last headline movement | a short weekly owner review of the scoreboard; every mechanism carries a kill-or-park criterion written beforehand (not a stop on the programme) |
| + | **Product/security**: public unauthenticated `/api/v1/traces` prompt log; silent download stalls | known / Medium | already found (REPORT.md:24, 93) | auth plus quota check, before any public launch |

## 9. Disagreements I expect with other lenses

- **Architecture:** they will want to add Cayley–Dickson attention, a Kuramoto clock and nested S³ now. I want each added with its control arm and credit column from day one, and the scaling sweep done before the mechanism count grows. Adding mechanisms to a model whose size exponent is unknown makes every result uninterpretable.
- **Training/data:** they may treat the transformer baseline as a teacher. I keep it strictly as a measuring stick, separate from any distillation decision. They may want the full 747 M corpus next; I want the 3-point sweep first, because it prices every later token.
- **Kernels/speed:** they will quote native multi-thread numbers. The goal is single-thread *in the browser*, measured on trained weights in the studio path. Random-weight kernels and sub-second runs do not count.
- **Studio/product:** they will want to ship the 6m model in chat. Fine, labelled with its receipt (test BPB, R3 rank, language consistency). The default chat lane must not imply that the trained model is answering when the retrieval/n-gram lane is.
- **UOR/prime router:** they will count store recall as model capability. I keep store integrity (exact, failable against corruption) separate from network capability (store OFF), and both appear on the board.
- **Everyone:** "no gates" must not become "no controls". Controls never stop work; they only label it.

## 10. Open questions for Casey (max 5)

1. Is the 10k tok/s target single-stream on one thread (one user, one reply), or aggregate across concurrent streams? The routes differ (B2).
2. Does "<1 GB with full knowledge" allow knowledge shards fetched by UOR content address after the core loads, provided first-token time stays fast? Or must every fact be inside the 1 GB?
3. May the scoreboard include a matched small transformer and a Kneser–Ney model trained on the same tokens, strictly as measuring sticks, never as teachers or product?
4. Which hardware is "consumer"? The M1 plus one named x86 laptop in Chrome stable is my default for every browser number.
5. Should the scoreboard run as a separate sandboxed process outside the trainer, so neither AI Studio's nor Claude's code can change how it scores?

Sources: [DeepSeek-V4-Flash model card (NVIDIA NIM)](https://docs.api.nvidia.com/nim/reference/deepseek-ai-deepseek-v4-flash); [build.nvidia.com model card](https://build.nvidia.com/deepseek-ai/deepseek-v4-flash/modelcard); [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M); [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct); [Qwen3 Technical Report](https://arxiv.org/html/2505.09388v1); Allen-Zhu & Li, *Physics of Language Models 3.3* (arXiv 2404.05405).
