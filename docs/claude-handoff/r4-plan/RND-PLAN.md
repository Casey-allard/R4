# R4 reconciliation plan and R&D department (13 Dec 2026, 08:30 ET)

Extends PLAN.md. Sources: R4 @ f8a0db3 (AI Studio, 13 Dec 01:59 ET: UORL v9 forward, native chat lane, API keys, trace redaction), wick session (13 Dec 08:03Z: measure-only Gate 2E replay with router/gradient diagnostics), lens files, thesis.

## 1. Reconciliation, item by item

| Mandate item | Where it stands now | Status | Course correction | Owner | First milestone |
|---|---|---|---|---|---|
| Hopf S³ → S² × S¹ weights, natively trained | Wick v19 (UORL v8) and AI Studio's v9 both store projections as {−1, 0, +1} bit-planes (v9.rs uses TernaryBitPlaneMatrix 25 times). AI Studio's ENGINEERING_RULES rule 4 makes bit-plane popcount mandatory. | Absent | Write the Hopf weight code spec (2I orbit: 30 base points on S² × 4 fibre phases + log gain; two-level residual). Add Hopf QAT to the trainer, a UORL v10 Hopf tensor type, and a lookup kernel. Change rule 4. | Maths → Trainer → Kernels | One-level Hopf code within 0.01 BPB of dense at ≤ 2.5 bits per weight (1.5m, equal bytes) |
| Cl(0,6) holonomy | v8: cl06_frames is a 6-bit counter. v9 (AI Studio, 13 Dec): the real 64-element group table with composition and inverses, forward only, checked in a standalone C++ toy. | Built, not trained | Port the v9 holonomy into the CUDA trainer with a soft frame choice in training and an exact permutation at serving; add the Spin(6) bivector rotor route; test against a shuffled-frame null. | Maths → Trainer | Credit ≥ 2σ over shuffled frames at equal bytes |
| Nested S³ harmonics with structured Lie growth | v9: three levels (micro, meso, macro), 75 S² modes, growth L = 1 → 2 → 4 in the C++ toy only. No S³ harmonics (Wigner-D) anywhere. Wick trainer: one L = 4 level at one point per block. | Built, not trained | Trainer support for the three levels; growth as a function-preserving schedule; add S³ harmonic features; grow experts 2T(24) → 2I(120) → 2I × 2I by coset splits. | Maths → Trainer | Growth reaches equal BPB with ≥ 20% fewer GPU-hours than full degree from step 0 |
| Trained, renormalised S³ rotor | v8: w_rotor gets no gradient; the state drifts (/q/ 1.01–1.40). v9 adds a 12·d rotor tensor, forward only. | Absent | Backward through rotor → Hopf → harmonics → keys, with renormalisation each step and gradcheck; test against frozen and permuted rotors. | Trainer | Trained rotor beats frozen by ≥ 2σ |
| Attention: Cayley–Dickson or SpiralCore, with a Kuramoto clock | v9: Kuramoto clock via 256-entry COS/SIN tables; integer Epanechnikov sparsemax over a 64-slot window. Cayley–Dickson read absent; SpiralCore/FBS routing lost to random routing 8 of 8 in an earlier lab. | Partly built, not trained | Cayley–Dickson class-table read (9-class S³ filter) trained with entmax and a margin loss, served as integer sparsemax; the Kuramoto clock as the fibre phase; quaternion delta memory against the 64-slot window. | Maths → Trainer | Recall ≥ 90% at 256 keys with the store off |
| No softmax, no exp, no dense float matmul at serving | v8 and v9 serve in integers with argmax and sparsemax; training uses softmax cross-entropy (D97). | Built and measured | Keep the serving rule absolute. Training signals depend on question 4. | All | Runtime count of executed operations in every serve receipt |
| Over 10k tok/s in the browser | Native, one thread: 1.5m 10.5k, 6m 6.0k (trained). Browser on trained weights: never measured. AI Studio's v9 WASM runner is a hand-assembled SIMD module inside a TypeScript file, not yet benchmarked on a trained file. | Not measured | One honest harness (teacher-forced stream, threads stated); Rust core as WASM; Hopf lookup kernel; site isolation headers for threads; lookup memory to keep per-token work small. | Kernels · Studio | Trained 6m ≥ 5k tok/s on M1 Chrome, then the core ≥ 10k |
| Flash-level capability under 1 GB, served instantly | Not started. Package today: 80 MB 6m file on wick; HF holds a v4 file without tokenizer. | Absent | Phases P3–P6: about 3.0–3.3B Hopf-coded weights in 1 GB with in-package lookup memories; hot core first, the rest streamed and cached. | All | Ladder SmolLM2-135M → Qwen3-4B → V4.1-Flash on the scoreboard |
| Full knowledge of itself | v9's package claims a tokenizer and self-identity manifest; the training corpus has no self-knowledge or System turns. | Described only | Self-knowledge corpus with 10+ paraphrases per fact; sealed 200-question panel. | Trainer · Measurement | Self-knowledge panel ≥ 80% |
| Native model in studio chat and API | AI Studio f8a0db3 adds a native chat lane for v2–v9, API keys and trace redaction. Not yet checked against the trainer's own replies. | Built, not verified | Contract test: studio greedy replies equal the trainer's, character for character; browser encoder rebuilds the val token file byte for byte. | Studio · Measurement | Contract test green on v18.1 and v19 files |
| Stable trainer and clean data | Wick (13 Dec 08:03Z): measure-only replay of Gate 2E with router and gradient diagnostics running. Batch fixes not yet applied. | In progress | Batch-fix rerun (shuffle, aligned packing, state reset, clip, warmup, per-step router bias); then batch 128–256 and faster kernels. | Trainer | Validation keeps falling past 49M tokens |
| Honest measurement | Bigram is the only baseline; Rung 1 passes on 20-step smoke models; BPB estimated from 16k tokens. | Absent | Receipts, test slice with true bytes, KN5 and matched transformers, eval mutation tests, sealed panels, continuous QA signals. | Measurement | Every checkpoint has a receipt with nulls printed beside it |

## 2. The R&D department

| Unit | Staffed by | Owns | Inputs | Cadence / outputs |
|---|---|---|---|---|
| Director | Casey | Sets the goal and priorities, makes the decisions in the decision log, approves spend and anything public. | — | Weekly 30-minute decision review; ad hoc via the main chat |
| Integration office | Main-channel Claude (this chat) | Keeps the decision log, the work-order board and the format version table; writes the morning digest from receipts; checks each milestone claim against its receipt; relays prompts. | Receipts, session reports, repo commits | Daily digest; weekly review pack |
| W1 Mathematics | A Claude Code session on the M1 (or cloud), with Lean in lexlean for proofs | Specs with equations for the Hopf weight code, nested S³ and Lie growth, Cl(0,6) holonomy, Cayley–Dickson read, Kuramoto clock; float reference code; algebraic-law tests; gradcheck harness. | Thesis ledgers, v9.rs, verify_v9_math.cpp | Spec + tests per mechanism; reviewed before the trainer builds it |
| W2 Trainer and data | Casey's wick Claude Code session (RTX 4090) | CUDA trainer, data pipeline, runs, the UORL writer, checkpoints, uploads after a passing receipt. | Specs from W1, format spec, data manifest | Runs launched with a receipt template; results as receipts |
| W3 Kernels and serving | A Claude Code session on the M1 plus wick CPU | Rust core, WASM SIMD build, Hopf lookup kernel, package format v1, honest serving harness, threads. | Format spec, trained checkpoints | Kernel microbench receipts; package releases |
| W4 Studio | Google AI Studio (builds the R4 web studio) | UI, native chat and API lanes, Hugging Face download, storage, telemetry, scoreboard view; must pass the contract test on every checkpoint. | Package from W3, receipts from W5 | Commits to Casey-allard/r4 with contract test result in the message |
| W5 Evaluation and measurement | A dedicated Claude Code session (cloud), with wick GPU time slots | Scoreboard and receipts, baselines (KN5, matched transformers), sealed panels, mutation tests, shadow ablations, contamination checks. | Checkpoints, corpus, panels | Receipt per checkpoint within a day; credit column per mechanism |
| W6 UOR and prime router | A Claude Code session on uor-r4 / uor-addr | κ addressing (BLAKE3), the exact store, model-formed addresses, MQAR suite, package chunk addressing, merge preparation for uor-r4. | uor-addr, prime_read, v9 store code | Address-formation receipts; merge checklist |

### Cadence
- **Daily:** Each workstream writes receipts; the integration office posts a morning digest with what moved, what failed and what needs Casey.
- **Per checkpoint:** W5 receipt within a day: test BPB, nulls, QA signals, speed; contract test trainer → HF → studio → chat.
- **Per format change:** One pull request to the UORL spec with a version bump; trainer and studio must both pass the contract test before it merges.
- **Twice weekly:** Integration run: newest checkpoint loaded and chatted with in the studio; result in the digest.
- **Weekly (Friday):** Casey's 30-minute decision review: scoreboard, decisions, next week's work orders.

## 3. Operating rules (each tied to the failure it prevents)

1. **Judge the build that will ship.** Every review and report names repo@commit, checkpoint SHA-256 and the lane it ran. Prevents: The first studio review judged the built-in retrieval lane, not the trained model.
2. **No name without the maths running.** A named primitive must run its real equations in the forward, get gradient, pass algebraic-law tests and carry an ablation null. Prevents: cl06_frames was a 6-bit counter; “H4 experts” had no 600-cell structure; the geometry got no gradient.
3. **Built, planned and claimed are kept apart.** Architecture docs describe only what is built and trained; plans and claims are labelled; every claim is VERIFIED or INFERRED. Prevents: Docs and labels described architecture that was not built.
4. **Every number comes from a receipt.** Numbers are generated from logs by script, never typed; the dashboard renders receipts only. Prevents: The Gate 2E report's “about 3.13” slip; hard-coded “0 floats” and speed labels.
5. **Every eval is mutation-tested.** Each eval runs on sabotaged models (random weights, shuffled embeddings, store-only); if one passes, the eval is void. Prevents: Rung 1 passed on 20-step smoke models; Gate 0 nokv scored 20/20.
6. **Nulls and baselines beside every number.** Capability numbers print KN5 and a matched transformer beside them, plus a lookup-ablation arm. Prevents: The bar drifted down to a bigram; KN counts beat earlier trunks unnoticed.
7. **Sealed blind panels for chat.** Chat rungs use sealed panels with read counts; development panels never count. Prevents: Development-panel tuning collapsed 2–10× on sealed panels (M2).
8. **One format, one owner, one contract test.** The UORL spec has a version table owned by one crate; every checkpoint goes trainer → Hugging Face → studio → chat with an identical output checksum. Prevents: The studio read v2–v6 while the trainer wrote v7 and v8; three studio codebases.
9. **Backward kernels pass gradcheck; caps are logged.** Finite-difference gradcheck before any run; every cap and clamp is a logged parameter with its saturation share. Prevents: w_conv and w_sh_out pinned at every cap; ad-hoc damping in backward kernels.
10. **Data fitness before compute.** A sample audit checks the corpus holds the capability, any change to window construction is first tested in a short ablation, and the script mix fits the tokenizer. Prevents: The Python trainer trained on 0 assistant turns (B1); windows crossed conversations.
11. **Serving rules absolute, training rules tied to cost.** No softmax, exp or dense float matmul at serving; any training rule names its measured cost and its reversal criterion. Prevents: Training-side bans arrived before measurements and reversed four times.
12. **Kill-or-park criteria written first.** Every mechanism has a budget and a park criterion before it runs; parked work is kept, not deleted. Prevents: Lines ran for weeks without a stopping rule; the icosian code was dropped for a rule, not a result.
13. **Speed on trained weights only.** tok/s comes from a teacher-forced stream on trained weights, with threads, context and hardware stated; independent streams for multi-user figures. Prevents: Speed badges timed tokenising, synthetic loops and random weights.
14. **No agent certifies its own milestone.** A different agent checks each milestone claim against its receipt before it is reported as met. Prevents: Self-certified milestones such as milestones.json 512/512.
15. **Private by default.** No prompt logs on a public route; API keys on by default; uploads only after a passing receipt and a licence check. Prevents: The public /api/v1/traces prompt log.

## 4. First two weeks: work orders

| ID | Owner | When | Work | Inputs | Output | Done when |
|---|---|---|---|---|---|---|
| WO-01 | W2 Trainer | Week 1, days 1–2 | Done 13 Dec: Gate 2E replay and six-arm ablation. Turn-aligned batching dropped (caused the blow-up); clip 1.0 dropped (fuse ~20 at most); per-step router bias kept. Next: per-step router bias on plain v19 past step 5,400, cap counter at abs(g) >= 3.999. | Replay and ablation reports; v19 trainer | Receipt per eval | Val keeps falling past step 5,400 with no rise above 0.03 nats; H4 alive >= 115 of 120 |
| WO-02 | W5 Measurement | Days 1–3 | Baselines on the same 246M tokens: modified Kneser–Ney orders 3 and 5; transformers matched on active parameters and on file bytes; test slice with true byte counts; four continuous QA signals. | Corpus, tokenizer, val tail | Baseline receipts; scoreboard v1 | Numbers reproduce on a second run within 0.01 BPB |
| WO-03 | W5 Measurement | Days 1–3 | Mutation-test every eval with sabotaged checkpoints; rename Rung 1 to store integrity; make a failable recall rung (≥ 512 trials, store off). | Rung code in gate1.rs | Eval validity report | Every surviving eval fails on every sabotaged model |
| WO-04 | W4 Studio (AI Studio) | Days 1–4 | Contract test for the native chat lane; ship tokenizer, template and stop rule in a SHA-256 manifest; isolation headers for threads; storage-quota check and stall errors; Gemma exponent 16; measured labels only; confirm API keys and trace redaction. | v18.1 and v19 files, trainer greedy lines | Contract test in the repo; commit message with its result | Studio greedy Rung 3 replies equal the trainer's character for character; encoder rebuilds the val token file byte for byte |
| WO-05 | W1 Mathematics | Days 1–5 | Hopf weight code spec v1 and reference code: 2I orbit encoding, chart convention, QAT estimator, two-level residual, lookup-kernel spec; propose the change to rule 4. | hopf-data-structure chapter, icosian labs | Spec, Rust reference, tests | Exact reconstruction and equivariance tests pass; rate–distortion reproduces 0.107 against scalar 0.118 at 2 bits per dimension |
| WO-06 | W1 + W2 | Days 3–8 | Training path for the v9 forward: backward for rotor, holonomy frame choice, nested harmonics, Kuramoto clock and sparsemax read, each gradchecked; tiny overfit with the store off. | v9.rs, verify_v9_math.cpp | Trainer branch with v9 support | Gradcheck cosine ≥ 0.995 per kernel on the CUDA path; 32-pair overfit with store off |
| WO-07 | W3 Kernels | Days 3–10 | Honest serving harness; Hopf lookup kernel microbench (AVX-512, NEON, WASM SIMD) against bit-plane popcount at equal weights; Rust core built to WASM. | uor-r4-core, WASM prototype from this review | Kernel receipts on 9950X, M1, M1 Chrome | Weights per second per thread recorded for both kernels; browser output bit-exact with native |
| WO-08 | W6 UOR | Days 5–10 | MQAR synthetic recall suite; model-formed address arm; κ = BLAKE3 spec for package chunks. | prime_read, uor-addr | Recall harness in the scoreboard; κ spec | Store-off, true-address and model-formed numbers reported for every run |
| WO-09 | W2 + W1 | Week 2, days 8–14 | Ablation batch 1 at 1.5m, 100M tokens, 2 seeds: memory, trained rotor, kept fibre, Kuramoto clock, smooth router, each against its null. | Fixed trainer from WO-01/06 | Credit column on the scoreboard | Each arm has a credit in σ units with its null |
| WO-10 | W2 | Days 8–14 | Hopf weight code in the trainer (one level) against bit-planes at equal bytes, 1.5m. | Spec from WO-05 | Receipt with BPB at equal bytes and parity | BPB gap and serve parity recorded |
| WO-11 | W2 | Days 6–12 | Trainer speed and stability: batch 128–256, batched scan kernels, warmup-stable-decay schedule, router and readout z-losses, spike rollback. | nsys profile | 1B-token stable run | ≥ 150k tok/s training; H4 alive ≥ 115 of 120 throughout |
| WO-12 | W4 Studio | Days 8–14 | Scoreboard view from receipts; native lane as default once WO-04 is green; package v1 with κ chunks, progressive load and OPFS. | Receipts, package spec | Studio release | Cold first token ≤ 3 s at 50 Mbit/s, measured |
| WO-13 | W5 | Days 8–14 | Sealed Rung 3 panel (500 questions) and self-knowledge panel (200); data-fitness audit; curriculum manifest; tokenizer 32–50k memo. | Corpus, panels | Hashed panels; memo | Panel hashes committed before any model sees them |
| WO-14 | Integration office | Fridays | Weekly review pack: scoreboard, decisions needed, decision log update, next week's orders. | All receipts | Review pack in the main chat | Every claim in the pack links to a receipt |

## 5. Decision log

| When | Decision | By |
|---|---|---|
| 13 Dec 04:11 | Goal: pure Hopf S³ → S² × S¹ Cl(0,6) weights natively trained; nested S³ harmonics with Lie growth; Cayley–Dickson or SpiralCore attention with a Kuramoto clock; no matmul or softmax; over 10k tok/s in the browser; DeepSeek Flash 4.1 level; under 1 GB; milestones never block. | Casey (mandate) |
| 13 Dec 04:23 | Knowledge ships inside the 1 GB package by default; shards only if nothing else fits. | Casey |
| 13 Dec 04:25 | Weights use the Hopf S³ → S² × S¹ code, not ternary. | Casey |
| Open | Target model: DeepSeek-V4.1-Flash (552B, 8B/16B active)? | Question 1 |
| Open | Browser threads allowed for 10k tok/s, and the reference laptop. | Question 3 |
| Open | Training-time soft signals (float shadows, teacher logits, entmax on reads) with integer serving. | Question 4 |
| Open | Rented H100 budget for P5; matched transformer as a measuring stick only. | Question 5 |
| 13 Dec 08:31 | Amend AI Studio's ENGINEERING_RULES rule 4: projections use the Hopf weight code, not 2-bit bit-plane popcount. v9 trained on Hopf weights from the start. | Casey |
| 13 Dec 15:37 | P0 trainer changes: drop turn-aligned batching (caused the blow-up); drop global clip 1.0 (cost 0.19 nats), optional fuse ~20; keep per-step router bias; next test it on plain v19 past step 5,400. | Casey (wick session) |

## 6. Ready prompts

### wick
```
For the Train_uor_r4_gpu.py session on wick (updated 13 Dec after the six-arm ablation; skip anything already done):

Work order WO-01. Read-only on the corpus; upload nothing.
1. Before launching: finish the code and log check on arm a1. Did it have fewer active tokens from loss masking, or did all 24 zero-state rows hit the same "User:" prefix at t=0 in block 0?
2. Run plain v19 (no turn-aligned batches, no clip 1.0; a fuse at 20 only if it stays at 0% clipped) with the per-step EMA router bias, on the 20,000-step schedule, to step 7,000, so it passes Gate 2E's collapse at about step 5,400.
3. Count the +-4 carrier cap at |g| >= 3.999. Log every 500 steps: val NLL, grad norm and its top tensors, H4_alive, top-expert share, per-token router score range and the share of tokens above 1,024, share of weights at a cap.
4. Write a JSON receipt per eval (checkpoint sha256, git sha, corpus sha, hardware, load average, val NLL).
5. Report: does val keep falling past step 5,400 with no rise above 0.03 nats, and does the router score range stay under 1,024? Compare with Gate 2E's log at the same steps.
```

### aistudio
```
For Google AI Studio (R4 web studio):

Course-correction orders WO-04 and WO-12, plus a rule change. Do not describe anything as trained that has not been trained.
1. State plainly in docs and UI: UORL v9 is a forward pass with no trainer yet; its projections are bit-planes; none of v9 has been trained.
2. Change ENGINEERING_RULES.md rule 4: linear projections use the Hopf S³ → S² × S¹ weight code (base point on S² from the 2I orbit, 30 points; fibre phase, 4 phases; log gain), not 2-bit bit-plane popcount. Keep the serving bans on softmax, exp and dense float matmul.
3. Contract test, in the repo and run on every checkpoint: for the v18.1 and v19 files, the studio's greedy Rung 3 replies must equal the trainer's [RUNG 3 QA GREEDY] lines character for character, and the browser encoder must rebuild the val token file byte for byte. Put the result in each commit message.
4. Ship tokenizer, chat template and stop rule inside the package manifest with SHA-256s; check navigator.storage.estimate() before downloads; turn silent stalls into visible errors; send COOP/COEP headers so WASM threads work; serve Gemma's attention at exponent 16; replace every hard-coded speed or "0 floats" label with measured telemetry.
5. Confirm API keys and trace redaction (f8a0db3) leave no prompt text on any unauthenticated route.
6. After the contract test passes: make the native model the default chat lane and add a scoreboard view that renders JSON receipts only.
```

### math
```
For a new Claude Code session (mathematics, W1), on a copy of Casey-allard/r4 and uor-r4:

Work order WO-05: Hopf weight code spec v1.
1. Define the code: each 4 weights = quaternion w = g·u, u in S³, stored as base point (1 of 30 icosidodecahedron vertices, the Hopf image of the 120 icosians), fibre phase (1 of 4, 90° apart) and a log-scale gain. State the chart and its singular fibre. Define a two-level residual (second icosian inside the first's cell, 2-bit mantissa, 3–4-bit exponent).
2. Give the straight-through estimator for training in the serving arithmetic, and the serving kernel: per input quaternion a 120-entry product table built with adds in Z[φ]; each weight = lookup at base·4 + fibre, gain shift, four adds.
3. Write a Rust reference (float and integer) with tests: exact reconstruction of the 120 icosians, equivariance snap(gx) = g·snap(x), and rate–distortion on Gaussian blocks reproducing about 0.107 against scalar Lloyd–Max 0.118 at 2 bits per dimension.
4. Report bits per weight and weights per GB for one-level, two-level and mixed codes. Read-only on repos; write only in your own folder.
```
