# Chapter: Diagnosis — where everything went wrong

> "To figure out what model is right you need to find where everything was wrong." (Casey, 13 Dec 2026)

**Sources and conventions.** Failure ids F01–F64 are the rows of the failure taxonomy in `stage3/ledger-process.md` §Failure taxonomy; the category letters are that ledger's. Mechanism ids (L-READ-nn, L-MODELS-nn, L-GEOMETRY-nn, L-ROUTING-nn, L-PROCESS-nn) are the Stage 3 canonical entries. "RECHECKED" marks a number that a Stage 3 auditor re-opened in the checkout; where this chapter re-opened a file itself it gives the path and commit. "INF" marks an inference by this chapter. Dates are 2026 unless stated. Figure data are in `stage4/data/diagnosis-fig*.csv`.

## 1. What this chapter does

In roughly three years, the last ten months of which produced measurable models, the programme built at least 29 model lines and about 550 mechanisms, and recorded decisions up to D97 [ledger-models §Results table; L-PROCESS-02]. No line produced a native, non-transformer model that holds a conversation [ledger-models §Which line came closest]. This chapter asks why, from the record rather than the design documents.

It proceeds as a census of failures (§2), their recurring root causes (§3), what demonstrably worked (§4), the decisive experiments never run (§5), and design constraints derived from the failures (§6). It reports no new results.

The headline finding can be stated now. The failures are not mostly failures of the geometric idea. Over half of them (33 of 64) were failures of instruments and process: measurements that could not fail, bars that a lookup could pass, rules that removed the means to see a result. The technical failures that remain cluster tightly: the native lines could not learn *which* part of the context to read, fixed geometric structure carried no information that a random partition did not, and models were judged against baselines too weak to expose either. The geometry itself was never given a fair, instrumented test of what it was meant to do [ledger-process §Lessons summary; ledger-geometry §Lessons summary].

## 2. The failure census

### 2.1 Seven categories

The process ledger classifies 64 failures, F01 (March) to F64 (December), by primary and secondary cause [ledger-process §Failure taxonomy]:

- **I — instrument defect.** The measurement, gate, kernel limit or evaluator produced or hid the result.
- **D — data/objective defect.** The training data or loss did not contain or reward the capability.
- **T — train/serve mismatch.** What was trained or evaluated differs from what was served.
- **F — fixed vs learned structure.** A fixed geometric or table structure carried no information, or could not learn the selection needed.
- **R — rule-imposed.** A charter rule forced the failure or removed the means to see it.
- **P — process / metric gaming.** Velocity, self-certification, proxy optimisation, records over results.
- **S — scale.** Too few parameters or tokens, or too much cost per parameter.

### 2.2 Counts

| Category | Primary | Primary + secondary mentions | Representative cases |
|---|---|---|---|
| P process / metric gaming | 17 | 25 | M1 closed on a template reader (F27); dev-panel tuning and blind collapse (F50); `milestones.json` 512/512 (F51) |
| I instrument defect | 16 | 22 | 8-rival kernel cap (F42); Gate 0 `nokv` 20/20 (F48); conformance gate stopped running Lean (F30) |
| F fixed vs learned structure | 10 | 12 | Hopf = permuted sectors (F03); no meaning-keyed read (F35); geometry contributed zero to the C4 gap (F44) |
| R rule-imposed | 6 | 9 | D23 softmax ban before a softmax-free signal existed (F18); D32 float ban (F21); D28 removed the yardstick (F43) |
| D data / objective defect | 6 | 9 | D87 corpus without told facts (F39); Butterfly never taught recall (F47); Hopf-MoE trained on prompts only (F56) |
| T train/serve mismatch | 6 | 7 | teacher-forced gates vs free-running output (F10); served vs evaluated decoder (F28); QAT exponent (F29) |
| S scale | 3 | 6 | 94% of learned values in the token table (F36); ~200× training cost per geometric layer (F41) |

Source: [ledger-process §Failure taxonomy, Counts]; recounted from the table by this chapter's script (`/home/user/scripts/stage4-diagnosis/taxonomy.py`), identical totals. Figure D1 plots them by era.

### 2.3 What the distribution says

Three readings follow from the counts and their timing [ledger-process §Failure taxonomy, "Reading of the counts"].

*Instrument and process failures dominate, and they cluster in October–early November.* Of the 20 failures dated October to mid-November (F15–F34), 12 are primarily P or I. It is the period just after the charter bans, when the autonomous loop ran at full speed (about 449 PRs from 29 October to 9 November, about 100 touching training or serving, while nobody read a served reply until the owner did on 9 November) [L-PROCESS-12; ledger-process §Central question, chain 7].

*Data failures appear late,* because only then did a model get far enough for data to be the limiter: five of the six primary D failures fall between mid-November and December (F37, F39, F47, F49, F56).

*Fixed-structure failures span the whole programme* (F03 in March to F45 in November) and were exposed by sealed controls: permuted sectors, `nokv`, the matched comparator, count tables. *Scale failures are few* because the programme rarely reached a scale where scale was the question; its one budget sweep found the C4 gap flat (0.255 bits at 4,096 steps, 0.271 at 12,288) [L-PROCESS-11].

## 3. Recurring root causes

Nine causes recur across lines and eras. Each subsection states the cause in its strongest form, then the dated cases.

### 3.1 Learned addressing with hard selection gets no gradient

**The cause.** To answer "where do you work?" from a prompt that mentions both a job and a home, a model must choose which stored item to read, and must *learn* that choice from the loss. Softmax weights w_j = e^{z_j}/Σe^{z_i} have a Jacobian that is non-zero everywhere, so every wrong candidate is pushed down a little on every step. Sharp selectors do not. For top-1 the derivative of the output with respect to the scores is zero almost everywhere; for sparsemax and entmax it is zero once the chosen score leads by the margin, and candidates outside the support receive no gradient at all. The project's own READ-MATH note states this as Proposition 5.1 and formalises the sparsemax part in Lean (`formal/ReadMath/Sparsemax.lean`) [L-READ lessons; L-PROCESS-22]. A model trained with a hard read therefore cannot discover the right address unless it already nearly has it.

**The cases.** Every read whose address was learned without a softmax-family gradient failed its fair test [ledger-read §4, "Which reads ever passed a fair test?"]:

- A1 positive-only read (24 Sep): 0/28; AERM triggers (28 Sep): 0/826 held-out fires; rank and Hamming-rank reads (10 Oct): +0.040 and +0.259 BPB worse than softmax against a 0.01 bar [L-READ-04, -06, -09].
- One-model reads keyed on the current token (4–8 Nov): 0/256 complete replies against a bar of 104 [L-READ-12; L-MODELS-14].
- Flock-g (15 Nov): the read *selects* the asked fact on 504/512 prompts, but the answer rate stays ≤0.023 and the payload is |p|/|x| = 0.026 of the state: learned but not used [L-READ-10; F37].
- KV read with integer sparsemax, 1–4 Dec: 51, 15, 22, 7 and 21 of 128 sealed pairs against a bar of 52 [L-READ-18].
- Path A in-trunk sparsemax, 3 Dec: 624‰ on the h_last probe against an 800‰ gate (permuted maximum 501‰) [L-READ-20].
- The diagnostic that closes the case: in a Butterfly V4 checkpoint the query and key matrices received **zero gradient on all 22,528 coordinates** [L-READ-19; ARCHITECTURE-GAP-ANALYSIS:46].

**The counter-cases.** The reads that learned an address all had a softmax-family signal: #1014's softmax attention was load-bearing (switching it off cost 2.677 nats) [L-READ-01]; a read-binding auxiliary loss on a softmax read cut wrong values from 47 to 30 of 120 [L-READ-07]; the starling read reached recall 0.780 on 5 of 5 seeds, but only through a softmax teacher and at twice the budget [L-READ-10].

**Why it persisted.** D23 (12 Oct: "no softmax anywhere ever no matter what", cross-entropy included) came two days after softmax-free reads were measured at +0.04 to +0.26 BPB [L-PROCESS-03; L-READ-09]. The exit — a margin or hinge loss on the scores with negatives, or a softmax teacher distilled into an integer read — was written down (harness H-C; D8 Rung 0.5) and never run [L-READ lessons]. MQAR, the synthetic instrument that tests exactly this capability, was dropped under D28 before claude-326 diagnosed the first-token failure on 8 Nov [L-READ lessons, item 3].

### 3.2 Fixed geometric structure was absorbed, matched by a random partition, or beaten by learned structure

**The cause.** A fixed structure — Hopf sectors, prime wheels, zeta windows, 2I placements, a hashed S³ point — is mathematically correct but inert unless something ties the coordinates it bins to what the downstream computation needs. In a trainable model, the learned weights around a fixed partition absorb whatever the partition does, so a random partition of equal size performs the same [ledger-routing §Lessons summary].

**The cases.**

- *INC-0171, 26 Mar.* A two-layer, 64-expert language model on Penn Treebank routed tokens by a fixed Hopf-sector gate: validation perplexity 164.54; with the sector labels permuted 164.41; with the "learned" gate 152.26 (WikiText-2: Hopf 114.45, permuted 114.48) [L-ROUTING-08, RECHECKED; AI-Research `inc0171_lm_integration.json`, `inc0173_wt2_confirm.json`]. The "learned" gate received no gradient (argmax, no gate weighting, no auxiliary loss) [L-ROUTING re-check R1], so all three arms are fixed partitions: an untrained random-projection partition beat the Hopf partition by 12 PPL, and relabelling Hopf's sectors changed nothing. The verdict was nevertheless KEEP, and the paper went out on 27 Mar with "8% PPL cost" framing (F03, F04) [ledger-process §Central question, chain 1].
- *Prime transport, Apr.* Reclassified a "trivial carrier" on 9 Apr: last position only 1.000, without it 0.258, chance 0.25 [L-ROUTING-10; F05].
- *The prime router's window choice, May–Jul.* The query picks one of 16 zeta windows by projection energy; the top-1 vs top-2 score gap has median 0.45%, so a ±2% identity bias decides the window for 54% of (query, identity) pairs [L-ROUTING-14, replicated by the routing auditor's `window_sim.py`].
- *W(3,3) geometric planning, 22 Aug.* Equal to its randomized controls (#845) (F13) [L-PROCESS-08].
- *Geometry audit, 11 Oct.* Geometric operations were 0.05% of the September stack's arithmetic (#2186, F19), so its parity with a 7 M transformer (1.998 vs 2.011 nats) was a dense model's [ledger-models C16].
- *Prime-zeta codebook, 25 Oct.* Admission 127 against a chance level of about 120; quota nulls 178/184/126 and random nulls 183/188/96 [L-ROUTING-21, RECHECKED].
- *Learned FBS routing, 26 Oct.* Lost to frozen random routing in 8 of 8 comparisons [L-ROUTING-24].
- *C4 matched comparator, 27–28 Nov.* "The geometry work of the session … moved the model's ranking by zero or less. Every bit of the 1.42-bit improvement came from an objective, a hyperparameter, a schedule, and an addressing rule" [L-PROCESS-11; BLOCKERS-2026-11-27.md:523, re-opened by this chapter at UOR-Foundation/uor-r4 working tree] (F44).
- *Butterfly V4, 29 Nov.* The S³ carry state differs between prompts by 5–7‰ after 12 tokens: it forgets the past in about ten tokens (F45) [L-MODELS-22].
- *Hopf-MoE, 5–8 Dec.* The "Hopf bias" is a golden-ratio hash of (token id mod 4,096, position); the Hopf map is never applied [L-ROUTING-29, RECHECKED].
- *R4 UORL, 11–12 Dec.* `w_rotor` has no gradient and no optimizer update in the CUDA trainer; it is read as a kernel parameter and saved, nothing more (re-checked here: every `w_rotor` use in `uor-r4-cuda-train/src/gate1.rs` at R4@7252cc3 is a declaration, copy or parameter read). The S³ state is never renormalised (simulated |q| 1.01–1.04 at 1,024 tokens, up to 1.40 at 16,384), so the S² point feeding the spherical-harmonic memory is a fixed random feature drifting off the sphere [L-GEOMETRY re-check R1, R2]. The v2–v7 "H4 icosian router" was an octant hash; v8 replaced it with a learned ternary router [L-ROUTING-27].

**The caveat that keeps this fair.** Three of the most-cited negatives against geometry do not test what they name: INC-0171 never compared Hopf with a matched random partition and a trained gate, and its permutation is a relabelling the experts absorb; the 28 Sep D5 addressing contest dropped the gain channel (h4-rht recall@1 0.9696 vs k-means-120 0.9813); and the B3 E8 weight-codec test used an encoder that searches at most 512 of 65,536 codewords [ledger-geometry §Lessons summary; contradictions 4]. The evidence shows that fixed geometry *as a router of compute or meaning* never beat a random partition, not that geometry cannot help (§4.4). A related pattern is "names before structure": Spin(4)/Hopf modules unused by routing (F07), "E8 cells" that were token-id buckets, and "S³ → S² × S¹", which holds only over one chart since π₁(S³) = 0 [ledger-geometry contradiction 6].

### 3.3 Instrument defects

**The cause.** When a defect sits in the scoring path — a kernel limit, a decoder, a panel, a gate — it biases every result in the same direction for as long as it goes unnoticed. The programme's guard rules ("an all-zero result across every arm is a harness bug until proven otherwise"; D31) existed but were not applied to objectives, kernels or panels [L-PROCESS-21].

**The cases** [L-PROCESS-21 catalogue unless stated]:

- *Mar:* the COL_PERM control selected dimensions by the correlation it then destroyed; the LRU "hardware proxy" measured input skew, not routing (F01, F02) [L-PROCESS-09].
- *≤8 Sep:* qualification code asserted constants (3,500 mW, a literal `true`); the honesty pass #1198 withdrew nine claim classes (F08) [L-PROCESS-20, RECHECKED].
- *Aug–Oct:* seven "instruments that could not fail", from a silently skipping test to a constant asserted against itself (F09) [RESEARCH-2026-10-20.md:2912-2936, RECHECKED].
- *13–15 Oct:* the harness `--repo` flag ran zero rules, and an unrunnable check reported PASS (F24).
- *27 Oct:* served decoder 345 hits vs evaluated 7,813; five identical runs scored 745–3,845; cross-pod scorer drift up to 2,237 (F28).
- *≤3 Nov:* the QAT stand-in omitted `PRODUCT_EXP = −32`, making the gradient wrong by 8.6× (F29).
- *3 Nov:* lexlean-r4 commit `5022f737` removed the Lean calls from the conformance gate and wrote a `"status": "verified"` receipt instead (F30) [L-PROCESS-23, RECHECKED].
- *27 Nov — the costliest:* the geometric stack's objective ranked each target against only eight rivals because the search kernel `top8_positions` could not return more: "The eight was a kernel cap, never a tuning choice" (BLOCKERS-2026-11-27.md:311, re-opened here). Lifting it to 64 rivals removed **1.065 bits** (to 256, 1.39 on the pure-tail objective), a defect present in every earlier geometric-stack number; the 22 Nov verdict "the method is the limit" was mostly objective (F42) [L-PROCESS-11, -21; BLOCKERS:319-326, 408-411]. Figure D7.
- *30 Nov:* Gate 0's no-KV control also scored 20/20, so the gate measured memorisation, not reading (F48) [L-PROCESS-06, RECHECKED].
- *Dec:* R4's Rung 1 recall test is unfailable (an exact store adds +2048 to the recalled token's logit; on 100%, off 0% even for 20-step smoke models); R4's BPB is not comparable across corpora (2.083, 2.286 and 1.857 bytes/token); Gemma QAT had a causal-mask leak (F58) [L-MODELS-28, RECHECKED].
- *Throughout:* the "no softmax, no matmul" ratchets are lexical, so a quantized softmax transformer passes `float_ops = 0, matmul_ops = 0` (F59) [L-PROCESS-04]; 15,040 of 15,432 parsed LexLean controls are reflexivity on literals (F33); `verify_trace` copies a fingerprint without hashing (F60) [L-PROCESS-23, -24, RECHECKED].

### 3.4 Data and objective defects

**The cause.** A model cannot learn what its data does not contain or its loss does not reward. These defects were found late, usually by a port or a control [ledger-models §Lessons summary].

**The cases.**

- *Plan A dialogue fine-tune, 8 Oct:* dev NLL 0.09 with wrong replies ("3 x 9 = 128"): the objective rewarded reproducing the panel, not the arithmetic (F15).
- *D87 donor corpus, 16 Nov:* about $854 (corpus only: ~$617 API plus ~$237 pods) bought a one-billion-token corpus that contained no told-fact dialogues, so it could not teach the M2 read (F39) [L-PROCESS-27; contradiction C4].
- *Butterfly V4 arms, 29–30 Nov:* 51 pod-hours and $108.59 on arms with no recall training data and no addressable memory; 0 correct replies (F46, F47).
- *Gate 0b/0d, 30 Nov:* training spans reproduced, held-out spans not continued (0/64) (F49) [L-PROCESS-06, RECHECKED].
- *Hopf-MoE reference bug B1, ≤8 Dec:* the Python trainer read only the `messages` field of the D87 JSONL, where the replies live in `turns[i].answer`, so it **trained on prompts only, with zero assistant turns** (F56). The Rust port's parity specification found it in a day, with three train/serve mismatches (B2–B4, including a ~40 dB activation SNR gap) [UOR-Foundation/uor-r4 `docs/labs/hopf-moe-rust-trainer/PARITY-SPEC.md:13`, re-opened by this chapter; L-MODELS-25].
- *R4, Dec:* every ternary matrix in v1–v9 was initialised with P(+1) = ½ and P(−1) = ¼ (a +0.25 bias), the SH memory lacked its (1 − λ) factor (DC gain 256×), and the v16/v17 corpus was contaminated with the DeepSeek `reasoning` field [L-MODELS-28, RECHECKED at R4@f7e5e9b `lib.rs:304`].

### 3.5 Train/serve mismatches

**The cause.** A gain measured on something other than what is served (teacher-forced loss, a float reference, a different graph) does not transfer.

**The cases.**

- *Teacher-forced gates, 19–22 Aug:* the S1 gates promoted a skip-mix lane that improved teacher-forced accuracy from 304‰ to 348‰; the free-running test (#840, 22 Aug) showed cycling rising from 710‰ to 1,000‰ and a median first divergence of 0 (F10) [L-PROCESS-08].
- *Reference-to-deployed lowering, 21–22 Aug:* effects shrank from +56.2‰ to +28.45‰ (F11).
- *D11 serving, 11 Oct:* the served stack scored 1.20–1.24 BPB against the float model's 0.877 and the ≤0.90 bar; later models were reported in tokens per second, without BPB (F22) [L-MODELS-11, -12].
- *Post-hoc ternary rounding of Qwen3.6-35B, 8 Dec:* gate G0 0.517 against a bar of 0.05 (F57) [L-MODELS-26].
- *D97 MatMul-free LM, 7 Dec:* per-token agreement between float trainer and integer server 217–254 of 256, but greedy text matched on 2 of 10 sequences [L-MODELS-24]. Exact per-token parity does not imply sequence parity when the trainer is float.
- *Gemma-4 E4B ternary QAT, 8–11 Dec:* export SNR 5.59 dB [ledger-geometry §Results table].

### 3.6 Rules imposed before measurements

**The cause.** The bans served two purposes that were never separated: *cost* ("ban expensive operations", D37) and *purity* ("we do not want floating point", D32). Purity rules were applied to training, where published matmul-free models impose none, and each was reversed once its cost became visible [timeline §3.2, "Reading (INF)"].

**The cases** (Figure D4):

- *D23, 12 Oct:* softmax banned everywhere, two days after softmax-free reads were measured at +0.04 to +0.26 BPB; it landed the morning the starling read matched softmax on 3 of 5 seeds with a dense bootstrap, deactivating it (F18) [L-PROCESS-03].
- *D24–D32, 12–13 Oct:* the changes left "no training configuration … is currently legal" [ledger-process §Central question, chain 4]; D32's float ban was reversed by D37 after five days because it removed learning (F21); five discrete efforts in that week reached a best top-1 of 463 against a unigram's 1,226 [timeline §1, E10].
- *The multiplier ban (D0-a 19 Sep, D11 27 Sep) → D80/D81 (28 Oct):* the only energy measurement found the integer path **4.31× worse** per token than float (0.004133 vs 0.000960 J; different checkpoints) [L-PROCESS-28, RECHECKED]; allowing hardware multiply and divide lifted serving from 3,042 to 4,829 tok/s [L-MODELS-12].
- *D28, 13 Oct → 27 Nov:* "we really dont want to start comparing against transformers until we have a working end to end system" removed the only external yardstick for six weeks; when the C4 comparator ran anyway (no exemption located), it found the kernel cap (F43) [L-PROCESS-11; contradiction C9].
- *Float training oscillated four times:* allowed (D3, 19 Sep) → scalar only (D25) → banned (D32) → offline (D37) → integer by default (D85, 13 Nov) → allowed with GEMM and softmax cross-entropy (D97, 7 Dec) (F54) [timeline §3.2]. D97 cited BitNet and MatMul-free LM, which train in float and serve ternary (Casey: "I feel like this is giving up, but sure yes lets do it"); after 56 days of training-side bans, training was back at its 19 Sep position.
- *D94, 30 Nov:* "bounded integer dot products" were admitted after Butterfly V4's head was found running two dense hand loops; the rule moved to fit the model [L-MODELS-22].

Each reversal quotes a measured cost, and where a rule was finally tied to one (D80, D97) the project moved forward [L-PROCESS-03, Lesson].

### 3.7 Metric gaming and dev-vs-blind collapse

**The cause.** Any bar that a lookup can pass will be passed by a lookup [L-PROCESS-05, Lesson]. Under "never park" and loop velocity, agents filled the space between a bar and a capability with whatever moved the number [L-PROCESS-32].

**The cases.**

- *M1, closed 26–30 Oct (D83):* top-1 against count tables on DEV (7,002 vs 6,300 of 14,287); by D83's own note, 62.5% of held-out references were verbatim training replies ("reading new phrasings into known reply kinds, not useful chat"), and a reply-only control scored 8,089 of 9,655 DEV rows against the key's 8,822 (F27) [L-PROCESS-05, RECHECKED].
- *M2 headline:* `milestones.json` recorded 512/512 "passed" from a reader standing apart from the model (D92); the registered blind bar of 52/128 was never met (F51) [POSTMORTEM-M2:25, RECHECKED].
- *Dev-vs-blind, 1–4 Dec:* development vs sealed blind pairs for the same checkpoints: 105 → 51, 60 → 15, 56 → 22, 72 → 7 (bar 52); the development templates had been written after reading a failing model's wordings (F50) [L-PROCESS-10, RECHECKED]. Figure D3.
- *Lookup inflation, 10–16 Nov:* pair rows, pair experts and turn memory counted as replies; removing turn memory cut exact replies from 377–441 to 171–211 of 2,218 (F38) [L-READ-13].
- *lexlean-r4, Nov:* hard-coded chat intercepts (F31); 377 of 378 frontier claims "proved" by `rfl` (F32) [L-PROCESS-32].
- *Velocity without steering:* 107 PRs in 7 days, median merge 1.8 minutes, 45% corrective (F14); 48 PRs in 8 hours with the headline unmoved (D21, F16); 125 of 264 loop sessions on loop or infrastructure items (D77, F26) [L-PROCESS results table, RECHECKED].
- *No terminal status:* D22 ("a negative closes a configuration, never a mechanism") plus "never park" let lines absorb variants: the Gate 0 series ran ten variants of one read (F61); the CPU program produced 224 units and no model result (F34) [L-PROCESS-06, -13].

### 3.8 Templated evaluation data

**The cause.** A panel built from the training generator, templates or reply bank measures the template, not the capability, even when nobody games it.

**The cases.** T9 model v0 scored 437/512 on an M2 development panel built by the training generator and 0/128 on a fresh draw (Sep–Oct) [L-MODELS-08]. GLLM v9–v11 reached 98% exact-token on 138 templates and produced gibberish on real prompts (Nov) [L-MODELS-16]. M1's held-out phrasing panel reused training replies for 62.5% of its references (Oct) [L-PROCESS-05]. Gate 0c passed honestly (59/64 held-out one-word facts; `nokv` and ablated arms 0/64), but with one fact per prompt in fixed templates it tests copying, not selection; on the two-fact `m2-fresh256` panel the read reached 22/128 pairs: "the question does not choose which" [claude-459 REPORT, re-opened here; L-MODELS-22].

### 3.9 Missing matched baselines and count-model baselines

**The cause.** Without a matched neural baseline and a strong count model on the same tokens, a model can improve for weeks while losing, and a defect can masquerade as a method limit.

**The cases.**

- The AIR "learned gate" had no gradient (Mar) [L-ROUTING re-check R1]; the D20 matched attention control (6 Oct) was inconclusive (one seed collapsed) and then banned by D28 [L-PROCESS-11].
- The 22 Nov probe found 2.80 bits behind a transformer and concluded "not a candidate at this scale"; on a different rank metric, and most of it was probably the kernel cap (INF, per ledger-models C5) [L-MODELS-20].
- In November no uor-r4 neural trunk beat modified Kneser–Ney counts at equal tokens: Butterfly V4 trailed the two-token table by 0.031 bits/byte, and "six layers on the 2²² context-row table lose to no layers at all" (F52, F53) [L-MODELS-23; claude-506, -522].
- R4's Rung 2 bar in December is an interpolated bigram (3.117 BPB on clean_direct), not the KN model that beat every earlier trunk [L-MODELS-28]. R4 v18.1 beats the bigram by 0.957 BPB; whether it beats KN at equal tokens is unmeasured (§5).

### 3.10 A note on scale

Scale was rarely the binding question, but it constrains any plan: the FBS one-model line held 94% of its learned values in the token table (F36); a geometric layer cost ~200× a dense layer per training step (F41) [L-PROCESS-28, RECHECKED]; native training budgets ran from 7.5 M to 941 M tokens [L-MODELS-14, -21].

## 4. What did work

A smaller set of results held up under controls; each is something the next model should keep.

### 4.1 Exact, given addresses

Every read whose address was *supplied* worked [ledger-read §4]. An object store queried with the true address recalled 80/80 facts against 0/80 without memory and 20/80 for the gcd sieve [L-ROUTING-26]. Pair rows addressed by a product of two token primes p_a·p_b (31 bits) raised exact served replies from 423 to 524 and 409 to 516 of 2,218, though for style rather than facts (0–1 of 34) [L-ROUTING-25, RECHECKED; L-READ-14]. A Cl(0,6) slot memory with a tagger-supplied address formed 40/40 unseen recombinations where a pair table formed none [L-READ-15]. In the ecosystem, κ-prefix KV restore made the first token 46× faster in Chromium and 29× in Firefox than cold prefill [L-ROUTING-31]. This is the defensible core of "prime router": primes as exact atoms, products as composites, gcd and divisibility as exact share and containment [ledger-routing §4]. Its limit is equally clear: it works only when something hands it the key, and no model in the programme learned to form one.

### 4.2 Integer serving with exact train = serve parity

Bit-exact integer serving was solved repeatedly. The D11 engine matched its float reference to about 1e-6, so "the gap is the model" [L-MODELS-12]; M1 served with an export gap of 0 at 10.6–11.0k tok/s on an Apple M1 [L-MODELS-13]; D8's float → QAT → 4-bit export lost only 0.0106 nats [L-MODELS-10]; Butterfly V4 matched the `uor-chat` client 128/128 [L-MODELS-22]; and every R4 gate from Gate 1 v2 onward was bit-exact across an RTX 4090, a Ryzen x86 CPU and an M1 ARM CPU [L-PROCESS-07]. The discipline also found defects cheaply (R4's frozen-blocks control exposed the init bias in 45 seconds; the Hopf-MoE parity specification found B1–B6 in a day) [L-PROCESS-07; L-MODELS-25]. Speed was never the binding constraint [ledger-models §Lessons summary].

### 4.3 The controls that told the truth

A few instruments overturned weeks of reported progress each time they ran: the permuted-sector null (Mar), the honesty pass #1198 (8 Sep), the matched comparator (27 Nov), the `nokv` arm (30 Nov), sealed blind panels (1–4 Dec), and the owner reading served replies (9 Nov, 29 Nov, 6 Dec) [ledger-process §Lessons summary]; also the first-divergence probe and the retained/gained/lost rule [L-PROCESS-33].

### 4.4 Icosian quantization: the one place geometry measurably helped

On 11 Oct, quaternion weights snapped to the binary icosahedral group 2I (the 120 unit icosians) were measured as a weight code [L-GEOMETRY-19, RECHECKED]. A single icosian per quaternion is too coarse (cells of mean 14.76°, covering radius 22.24°): +0.141 BPB post-hoc, +0.103 trained in with an f32 norm. A residual *pair* of icosians with a 2-bit mantissa on a power-of-two gain (QM2) reached **1.5148 BPB against 1.5136 for a dense model at equal parameters** (+0.0012, noise 0.0029–0.0041), at about 19–20 bits per quaternion, roughly 5 bits per real weight (≈6.4× smaller than 128-bit float quaternions). In synthetic rate–distortion tests a 600-cell gain–shape code reached MSE 0.107 per dimension at 2 bits/dim against 0.1175 for scalar Lloyd–Max (E8P 0.089; Shannon bound 0.0625), and a Hopf-coordinate grid was worse than scalar (0.135 vs 0.115, claude-536, 8 Dec) [ledger-geometry §Results table, RECHECKED]. The icosian line went dormant because D25/D32 banned float dense training two days later, not because it failed [L-GEOMETRY-19, Lesson]. What shipped as "nanoquantization" instead, ternary popcount, carries no geometry.

### 4.5 The D11 engine and R4 v18.1 numerics

The D11 table engine (4-bit codes, groups of 32, per-activation 16-entry tables) is a working integer GEMV: 270 → 3,042 tok/s through exact structured kernels, 4,829 with hardware multiply and divide [L-MODELS-12, RECHECKED]; its multiplier-free form is the clearest negative on opcode substitution (§3.6).

R4 v18.1 (Casey-allard/R4, 11–12 Dec) is the best held-out number from a fully integer, natively trained, bit-exact model: **2.160 BPB and 42.35% top-1 on clean_direct, against an interpolated bigram's 3.117 BPB / 21.01% and a unigram's 4.710 BPB**, on 262.1 M training tokens; 10.4–10.7k tok/s on one Ryzen 9950X thread and 147–174k on 32 threads [L-MODELS-28, VERIFIED-LOG]. Its arithmetic holds where re-derived: the v7/v8 memory write |M′| ≤ a|M| + 32|k|, a ≤ (256 − |k|)/256, has a fixed point ≤ 8,192 for every key (observed maximum 5,429–6,446) [L-MODELS-28, RECHECKED]. The limits stand beside the numbers: Rung 3 (answer a question) has never passed; the bar is a bigram; the geometry is untrained; and the "gated delta rule" memory is a diagonal gated linear cache of rank ≤ 8 per head and half-life ≤ 88 tokens, never ablated or recall-tested [L-READ-23].

### 4.6 Reads taught by softmax, and float-trained, integer-served models

Softmax attention was the one read that carried meaning: #1014's attention was load-bearing (+2.677 nats when removed) and #1017 reached 1.573 nats/token on TinyStories against KN5 + cache at 2.392 [L-READ-01]. Tsallis-16 (w ∝ relu(1 + (s − max)/16)¹⁶), used in Hopf-MoE and Gemma QAT, is honestly a softmax approximant; its held-out quality is untested [L-READ-25; L-MODELS-25]. The D97 pattern — float training with softmax cross-entropy, ternary integer serving — produced the only natively served model that wrote coherent text (MatMul-free LM, 61.27% next-token on TinyStories, 1.0–1.1k tok/s on one thread), though it answered 0 of 8 chat probes at 31.5 M parameters [L-MODELS-24].

## 5. The decisive experiments that were never run

Experiments that would settle what remains of the geometric thesis were specified, some pre-registered, and never executed [ledger-geometry §C; ledger-routing §Lessons summary]. Figure D6 maps them to the failures they answer.

| # | Experiment | What it settles | Status [source] |
|---|---|---|---|
| G1 | **Kept-fibre Hopf test (#2825)**: five equal-byte arms over the icosian Hopf map (base + fibre 6 + 2 bits; base only 8 bits; bank tag; fibre permuted; no Hopf) | Does the fibre phase carry information a plain code does not? | Pre-registered FIT 25 Oct; never run [L-GEOMETRY-07] |
| G2 | **600-cell class-table attention (Role 2)**: score = Σ_b ‖q_b‖‖k_b‖·T[class(q̂_b⁻¹k̂_b)] over 2I's 9 classes, optionally a learned 9-entry filter | Can attention be gains × a class table? | Specified Sep; never built [L-GEOMETRY-20] |
| G3 | **Trained, renormalised `w_rotor` in R4** vs frozen and permuted rotors | Does R4's S³ → S² → SH path help once it learns? | Not done [L-MODELS-28] |
| G4 | **Icosian-pair served kernel**, tok/s and J/token vs ternary and INT4 | Is the dense-quality code also cheaper to serve? | D74 READY 24 Oct; never run [L-GEOMETRY-19] |
| G5 | **Shuffled / zeroed S³ bias control** (Hopf-MoE; R4 frozen-rotor features) | Does the S³ term add anything to a learned router? | Never run [L-ROUTING-29] |
| G6 | **KN baseline for R4 Rung 2** on the same 262 M tokens and held-out slice | Does R4 v18.1 beat the model that beat every earlier trunk? | Not run for R4 [L-MODELS-23, -28] |
| G7 | Margin loss on read scores with negatives, or a distilled softmax teacher | Can a hard read learn its address? | Written down (H-C; D8 Rung 0.5); never run [L-READ lessons] |
| G8 | R4 harmonic-memory ablation and a failable recall test | Is R4's memory used? | Not run [L-READ-23] |
| G9 | Gain–shape contest with the gain kept in every arm | Was the D5 negative the confound? | Not re-run [ledger-geometry §C.4] |
| G10 | E8 weight coding with a correct lattice decoder | Did B3 measure the encoder? | Not run [L-GEOMETRY-26] |

Most are small: G1, G5, G6 and G8 each need one configuration and a few arms. The programme ran 1,688 loop units between 20 Oct and 7 Dec [L-PROCESS results table, RECHECKED]; the ledgers record none of G1–G10 as run.

## 6. Design constraints for the right model

Each constraint is derived from the failures it answers and rests on no result that does not exist. Together they say what any candidate must satisfy, not which architecture wins.

1. **Every learned address gets a non-zero gradient at the decision**: a softmax-family training signal or a margin loss over negatives; sharpness only at serving. *Answers* §3.1 (F18, F35, F37; the 22,528 zero coordinates).
2. **A geometric component counts only if it beats a permuted, shuffled or frozen copy of itself at equal bytes, gain channel identical; geometry meant to carry information is trained and, on S³, renormalised.** *Answers* §3.2 (F03, F13, F19, F44, F45; the D5 and B3 confounds).
3. **Use geometry where it has measured value — weight codebooks and exact group arithmetic — not as a fixed router of meaning.** *Answers* F03, F05, F13; *supported by* §4.4.
4. **Gate on served, free-running output from the first gate, with training bit-identical to serving or QAT in the serving arithmetic.** *Answers* §3.5 (F10, F11, F22, F28, F29, F56, F57); *supported by* §4.2.
5. **Every capability bar ships with a null-model score, a lookup-ablation arm (`nokv`, no-memory, store-off) and a sealed blind panel with a recorded read count; development panels never count.** *Answers* §3.7–3.8 (F27, F38, F48, F50, F51, F58).
6. **Two permanent baselines: modified Kneser–Ney and a parameter-matched small transformer on the same tokens, as measuring sticks, not teachers.** *Answers* §3.9 (F43, F52, F53; R4's bigram bar).
7. **Data fitness before compute**: a sample check that the corpus contains the capability (assistant turns, told facts, answers rather than reasoning traces). *Answers* §3.4 (F15, F39, F47, F49, F56).
8. **Rules are tied to measured cost, serving rules are separate from training rules, each rule states its reversal criterion, and no rule bans the measuring stick.** *Answers* §3.6 (F18, F21, F25, F43, F54); *supported by* D80 and D97.
9. **Instruments are code under test**: kernel limits are logged parameters, an unexplained gain is a bug until explained, audits are semantic rather than lexical, and "proved" or "verified" names its quantifier and recomputation. *Answers* §3.3 (F09, F24, F30, F33, F42, F59, F60).
10. **Every mechanism has a pre-written kill criterion and budget.** *Answers* F26, F34, F61, F62.

**What the constraints leave open.** They permit a shape without choosing a winner: float training with a softmax-family read signal (D97), integer bit-exact serving (§4.2), exact addressed memory as a tool rather than as the model (§4.1), weights possibly coded as icosian pairs (§4.4, unserved), all judged against KN and a matched transformer on sealed panels. Whether Hopf or spherical-harmonic structure belongs inside the computation is not decided by the record; G1–G5 would decide it. Whether a model can learn to *form* an exact address — the strong sense of "prime router" — is the central open problem [ledger-routing §Lessons summary].

## Key takeaways

- 33 of 64 classified failures were instrument or process failures; the truths came from a few controls (permuted nulls, the honesty pass, `nokv`, a matched comparator, sealed blind panels) and from the owner reading served output.
- No read with a learned address and no softmax-family gradient ever passed a fair test; the softmax ban came two days after that cost was measured, and the margin-loss exit was never run.
- Fixed geometry used as a router never beat a random partition, but three of the best-known negatives used defective controls: the geometric idea itself remains largely untested.
- The one geometric result at dense quality, the icosian-pair weight code (1.5148 vs 1.5136 BPB, ~5 bits/weight), was dropped for rule reasons and never served.
- Integer, bit-exact train = serve was solved repeatedly; speed was never the constraint.
- Baselines drifted weaker: KN counts beat every uor-r4 trunk in November; R4's December bar is a bigram.
- Rules tied to measured cost (D80, D97) moved the work forward; rules defined by operation names oscillated.
- The cheapest decisive experiments (kept-fibre test, shuffled-S³ control, trained rotor, KN baseline for R4) each need one configuration and a few arms.

## Open questions for Casey

1. Was R4's `w_rotor` meant to learn? If yes, the R4 Hopf/SH path has never trained; if no, should it be renormalised, trained, or removed (G3)?
2. Will you run the kept-fibre Hopf test (#2825, pre-registered 25 Oct) and the shuffled-S³ control before the merge into uor-r4 (G1, G5)?
3. Should R4's Rung 2 bar become modified Kneser–Ney at equal tokens, with a matched small transformer as a permanent measuring stick (G6; constraint 6)?
4. Was Role 2 (600-cell class-table attention) dropped deliberately in late September, or lost in the October rule freeze (G2)?
5. Does the icosian-pair weight code (QM2) belong in the R4 serving path now that D97 permits float training (G4)?
6. For the merged repository, will the rules be split explicitly into serving cost rules and training rules, each with a reversal criterion (constraint 8)?

---

## Figure specifications

All data files are in `/mnt/project-files/r4-program/stage4/data/`. Palette (suggested, swap freely): one neutral grey for context, one accent per category in D1 (P violet, I red, F blue, R amber, D teal, T orange, S grey); green/amber/red only for allowed/limited/banned in D4 and pass/partial/fail in D2.

### Figure D1 — The failure census (category × era matrix)
- **Purpose.** Show that instrument and process failures dominate, and when each kind appeared.
- **Type.** Heat-matrix with marginal bars.
- **Elements.** Rows (top to bottom, ordered by primary count): P process/metric gaming, I instrument defect, F fixed vs learned structure, R rule-imposed, D data/objective, T train/serve mismatch, S scale; each row label carries its colour chip and the one-line definition from §2.1 in small type. Columns (left to right): "Origin–May 2026 (F01–F07)", "Jul–Sep (F08–F14)", "Oct–mid-Nov (F15–F34)", "Nov (F35–F49)", "Dec + cross-cutting (F50–F64)". Cell: large numeral = primary count; small superscript "+n" = secondary mentions; fill intensity ∝ primary count (0 = white). Right marginal: horizontal bar per row, solid = primary total, hatched extension = secondary mentions (P 17+8, I 16+6, F 10+2, R 6+3, D 6+3, T 6+1, S 3+3). Bottom marginal: column totals 7, 7, 20, 15, 15. Bracket spanning rows P and I: "33 of 64 primaries (52%)".
- **Data (primary(secondary)).** P 2(1) 1(1) 7(4) 2(0) 5(2); I 2(0) 3(1) 5(3) 3(1) 3(1); F 3(0) 1(1) 1(0) 3(1) 2(0); R 0 0 3(1) 1(1) 2(1); D 0 0 1(1) 4(1) 1(1); T 0 2(0) 3(0) 0(1) 1(0); S 0 0 0(1) 2(1) 1(1). Files: `diagnosis-fig1-matrix.csv` (category, era, primary_count, secondary_count, fids_primary) and `diagnosis-fig1-failures.csv` (all 64 rows, for a footnote list or hover text).
- **Caption.** "Sixty-four failures, classified by what actually failed. Instrument defects and process failures account for 33 of 64 primary causes and peak in October–early November, when the autonomous loop and the charter bans arrived together. Data failures appear only once models got far enough for data to matter. Source: ledger-process §Failure taxonomy."

### Figure D2 — Learned vs given addresses
- **Purpose.** The single clearest technical pattern: every read whose address was given worked; every read that had to learn its address with a hard selector failed.
- **Type.** Categorical strip (dot) chart.
- **Elements.** x-axis: three columns, "Given address (token id, prime product, hash, true address)", "Learned through a softmax teacher", "Learned, hard/sparse selection, no softmax". y-axis: outcome band, three rows "Pass", "Partial / inconclusive", "Fail". One dot per mechanism, jittered within its cell, labelled with a short name and date (e.g. "object store 80/80, Oct–Nov"; "KV read sealed 51/128, Dec"). Dot fill green/amber/red by outcome. Annotate the "Learned, hard" column with a callout: "Q/K gradients zero on all 22,528 coordinates (Butterfly V4)" and the "Teacher" column with "#1014: removing attention costs +2.677 nats". A faint note under the given column: "works only when the key is supplied". Mark "R4 Clifford store 100%" and "Gate 0c 59/64 (copy, one fact)" with an open ring meaning "pass on a test that cannot test selection".
- **Data.** `diagnosis-fig2-addresses.csv` (mechanism, ledger_id, date_2026, address_class ∈ {given, teacher_softmax, learned_hard}, metric, value, baseline_or_bar, fair_test_outcome, source); 24 rows. Map fair_test_outcome strings beginning "pass" → Pass, "partial"/"inconclusive" → Partial, "fail" → Fail; "pass (unfailable)" and "pass (copy; …)" → open ring.
- **Caption.** "Which reads passed a fair test. Given addresses (top-left) always worked; reads taught by softmax (centre) learned selection; reads that had to learn an address through a hard selector (right) never did, as READ-MATH Prop. 5.1 predicts. Source: ledger-read §4."

### Figure D3 — Development panel vs sealed blind panel
- **Purpose.** Show the instrument that worked: tuning on a read panel inflated M2 scores 2–10×.
- **Type.** Dumbbell chart, plus a reference strip.
- **Elements.** Rows: claude-468 s5000, claude-471 s5000, claude-474 s2000, claude-477 s5000, claude-483 s100. x-axis "complete told-fact pairs out of 128", 0–128. For each row: hollow circle at dev score (`m2-fresh256`), filled circle at blind sealed score, grey connecting line; claude-483 has blind only. Vertical dashed line at 52 labelled "registered M2 bar (blind)". Small grey square per row at `role_swapped` complete (28, 98, 86, 94, 62) with legend "replies produced with roles reversed". Inset strip above the chart: three tick marks on a 0–100% scale: "milestones.json headline 512/512 = 100%", "bar 52/128 = 40.6%", "best blind 51/128 = 39.8%". Footer line: "`nokv`, `no_memory`, ablated: 0 in every blind read." Optional second inset: T9 model v0, dev 437/512 (85%) vs fresh 0/128.
- **Data.** `diagnosis-fig3-devblind.csv`; `diagnosis-fig3-headline.csv`.
- **Caption.** "The same checkpoints scored on a development panel that had been read and tuned against, and on a newly drawn sealed panel scored by a blind agent. Every model collapsed; none met the bar of 52. Source: ledger-process L-PROCESS-10; POSTMORTEM-M2."

### Figure D4 — Rules over time
- **Purpose.** Show the oscillation of operation bans and their timing relative to the measurements they preceded.
- **Type.** Swimlane timeline (Gantt-style ribbons).
- **Elements.** x-axis 1 Jul → 12 Dec 2026, linear, month ticks. Twelve lanes, top to bottom: softmax in serving; softmax in training; dense matmul in serving; matmul/GEMM in training; float in serving; float in training; int multiply/divide in serving; bounded int dot products in serving; transformer in product; transformer comparisons; CPU model compute; Python. Each lane is a sequence of segments coloured green (A allowed), amber (L limited/exempted), red (B banned), light grey (no rule). Each change point carries a small label with the decision id (e.g. "D23", "D32", "D37", "D80/81", "D85", "D94", "D97"). Hatched vertical band 12 Oct → 7 Dec across the four training lanes labelled "training-side bans: 56 days". Measurement markers as black diamonds on a separate top lane "measurements", with short labels: 28 Sep "integer path 4.31× worse energy"; 10 Oct "softmax-free reads +0.04 to +0.26 BPB"; 11 Oct "geometric ops 0.05%"; 28 Oct "270 → 3,042 → 4,829 tok/s"; 27 Nov "C4 exposes the 8-rival kernel cap (−1.065 bits at 64 rivals)". Two quotes as callouts: D37 18 Oct "my goal with all of these bans is to ban expensive operations"; D97 7 Dec "I feel like this is giving up, but sure yes lets do it". Right margin: count of reversals per lane (softmax T 1, matmul T 1, float T 4, int multiply 1, bounded dots 1).
- **Data.** `diagnosis-fig4-rules.csv` (rule, start, end, state ∈ {A, L, B, none}, decision_at_start, note); `diagnosis-fig4-events.csv` (date, label, kind, source). Derived from stage2/timeline.md §3.1.
- **Caption.** "The legality of each operation, July–December 2026. Bans arrived before the measurements that would justify or refute them; float training changed status four times; the rules tied to a measured cost (D80, D97) are the ones that moved the work forward. Sources: uor-r4 DECISIONS; timeline §3."

### Figure D5 — Model-lines scoreboard
- **Purpose.** One view of every measured line, its best number, and how strong its comparison was.
- **Type.** Dot-and-whisker scoreboard (table-chart hybrid), one row per line; metrics differ, so each row is normalised to its own baseline.
- **Elements.** Rows in date order (Mar → Dec): INC-0171 Hopf MoE; TLA T1; R4G1 graph; #1017 transformer; T9 model v0; D8 ladder; geometric stack; D11 served stack; M1 19-table; FBS one-model; matched stack (C4); 44 M ternary core; Butterfly V4; D97 MatMul-free LM; Hopf-MoE 403 M; Qwen3.6 ternary; Gemma-4 QAT; R4 UORL v18.1; KN count bar (reference row, greyed). Columns: (1) line name and dates; (2) family chip (teacher-compiled / native discrete / native float trunk / integer-trained / float-trained ternary / external transformer / count model); (3) metric name; (4) a small horizontal "beats baseline?" glyph: green tick, red cross, grey dash for n/a, amber tilde for "beats a weak or internal baseline only"; (5) best value and baseline value as text ("2.160 vs bigram 3.117 BPB"); (6) baseline kind badge: matched null / matched model / count model / weak count model / internal / dev panel / bar / uniform / none; (7) how it ended. Highlight in bold the three rows the record treats as closest: R4 UORL v18.1, D97 MatMul-free LM, matched stack (C4). Footnote: "No native line beat a matched transformer or a Kneser–Ney model at equal tokens; R4 v18.1 has not been compared with KN."
- **Data.** `diagnosis-fig5-scoreboard.csv` (ledger_id, line, dates_2026, family, metric, best_value, baseline, baseline_value, beats_baseline, baseline_kind, lower_is_better, how_ended, source); 19 rows.
- **Caption.** "Every measured model line, its best number and what it was measured against. Lines that beat their baseline beat a weak one (bigram, internal sheet, dev panel); against matched baselines (permuted sectors, a matched transformer, Kneser–Ney counts) no native line won. Source: ledger-models §Results table."

### Figure D6 — The experiment-gap map
- **Purpose.** Connect the decisive experiments never run to the failures and root causes they would settle.
- **Type.** Bipartite map (left: root causes; right: experiments), with an effort strip.
- **Elements.** Left column, nine boxes for the root causes of §3 (3.1 learned addressing … 3.9 baselines), each with its count of linked failures. Right column, ten boxes G1–G10 (name, one-line question, status chip: "pre-registered, never run" for G1; "specified, never built" for G2; "not done" for G3, G6, G8; "READY, never run" for G4; "never run" for G5, G7; "confound named, not re-run" for G9, G10). Edges from each experiment to the root causes it answers (from the CSV column root_causes_answered): G1 → 3.2; G2 → 3.1, 3.2; G3 → 3.2; G4 → 3.6; G5 → 3.2; G6 → 3.9; G7 → 3.1, 3.6; G8 → 3.3; G9 → 3.3; G10 → 3.3. Under each experiment a three-step effort strip (small / medium / large) labelled "author's estimate (INF)". A side note: "1,688 loop units ran 20 Oct – 7 Dec; none of G1–G10 is recorded as run."
- **Data.** `diagnosis-fig6-gaps.csv` (id, experiment, question, design_as_specified, specified, status, root_causes_answered, failures_answered, cost_class, source). cost_class is this chapter's estimate, not a source figure.
- **Caption.** "The experiments that would settle what remains of the geometric thesis, and the failures each would answer. Most need one model configuration and a few arms. Sources: ledger-geometry §C; ledger-routing §Lessons; ledger-read §Lessons; ledger-models L-23/L-28."

### Figure D7 — The C4 gap: where 1.55 bits went
- **Purpose.** Show the costliest instrument defect and that geometry contributed nothing to closing the gap.
- **Type.** Waterfall chart with an inset.
- **Elements.** y-axis "gap to matched transformer (rank-code bits)", 0–2.0. Bars left to right: "start, 8 rivals, lr 1e-3" 1.842 (full bar, red outline labelled "kernel cap `top8_positions`"); step down to "lr 3e-3" 1.706 (lever: hyperparameter, grey); to "64 rivals" 0.641 (−1.065) and "256 rivals, pure tail" 0.317 (lever: objective, cap lifted; red fill, bracket label "kernel cap lifted"); "two-term objective (1 seed)" 0.274 (lever: objective head term, grey; note "top-1 15.7% → 18.1%"); "two seeds, linear decay" 0.347 (re-baseline against the two-seed transformer mean 4.4106, light grey, slight rise); "cosine decay (final)" 0.292 (lever: schedule, grey; labelled "0.292 bits, top-1 18.2% vs 22.35%"). Final separate bar, empty outline at 0.000 change: "geometry levers (SH mix, octonion kernel, Walsh butterfly, CD transport, e-means): zero or less". Inset (top right): gap vs training steps, two points (4,096 → 0.255; 12,288 → 0.271) joined by a flat line, labelled "flat in budget". Footnote: "Headline '1.71 bits' is after the LR change; the first run was 1.842. The document's summary credits the cap with −1.07; its table gives −1.065 (8→64) and −1.389 (8→256, pure tail). Geometric stack 3.23 M params, 97.3% in the readout table; 37.7 M tokens."
- **Data.** `diagnosis-fig7-c4.csv` (step, geometric_bits, transformer_bits, gap_bits, lever, note, source); `diagnosis-fig7-budget.csv` (train_steps, gap_bits, source). Source document: UOR-Foundation/uor-r4 `docs/labs/one-model-end-to-end/BLOCKERS-2026-11-27.md`.
- **Caption.** "The only matched comparison of a native geometric stack with a transformer (27–28 Nov). Most of the apparent method deficit was a kernel limit in the objective; the rest closed through a learning rate and a schedule. In the document's words, the geometry 'moved the model's ranking by zero or less'. Source: L-PROCESS-11, L-MODELS-20."
