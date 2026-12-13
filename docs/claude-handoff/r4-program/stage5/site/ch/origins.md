# Origins and the arc of the programme

**In brief.** The programme ran for just over three years, from a December 2023 question about how to draw spherical harmonics to a from-scratch Rust and CUDA language model training on 12 December 2026. It passed through eighteen eras (E0–E17). Each one had a clear goal, built real mechanisms, and ended on a measured result, most often a null or a component that worked alone and did nothing once assembled. Three ideas survived every era: structure appears at discrete phase shifts where a group acts (spherical harmonics, then Hopf, then S³ rotors); primes give exact, collision-free identities (prime router, then UOR content addressing); and serving should be integer, cheap and bit-exact (D11, M1, then R4's `.uor-lut`). By December the engineering half was solved several times over: bit-exact integer serving at 1k–77k tokens/s on one core. The language half, a model that answers a question it was not trained on verbatim, was not reached in any era, and the record shows why. The bottleneck each time was data, objective and address formation, not a missing geometric object.

## How to read this chapter

The eras come from the Stage 2 master timeline (`stage2/timeline.md` §1). Its event table numbers 145 dated events; this chapter cites them as **[timeline #NN]**. Ledger ids such as [L-ROUTING-08] link to the mechanism appendix, where each entry carries its sources, re-checks and verdicts. Evidence classes follow the timeline. A *verified log* (VL) is a dated primary record: a commit, a transcript timestamp, a decision row or a lab REPORT. A *doc claim* (DC) is a document's own statement. *Inferred* (INF) marks a reading made by this audit. Numbers are quoted with their baseline wherever the source gives one.

The arc falls into four parts:

- **Part I, before the router** (E0–E2, Dec 2023 → Feb 2026): mathematics without a model.
- **Part II, the router** (E3–E5, Mar → Jun 2026): geometry applied to LLM routing, then the prime router, then the UOR community.
- **Part III, uor-r4** (E6–E16, Jun → Dec 2026): a multi-agent laboratory trying to build a transformerless, matmul-free language model under rules that tightened and then reversed.
- **Part IV, the clean repo** (E17, from 11 Dec 2026): Casey-allard/R4, designed by Google AI Studio and trained on wick.

The time axis is very uneven. 94 of the 145 events fall on or after 1 August 2026, and the uor-r4 repository alone holds 4,901 commits [timeline §6 F-T1; `site/data/origins-commits-week.csv`]. Figure O 01 shows the whole arc with a broken time scale.

[[fig:origins-01]]

## Part I. Before the router (December 2023 – February 2026)

### E0 Golden Harmonics (Nov 2023 → Jan 2024)

- **Goal.** A physics picture, not a data structure. In "Golden Harmonics", each degree $l = 0,\dots,5$ of the spherical harmonics $Y_l^m$ marks a symmetry-breaking epoch of an $\mathfrak{so}(10)$ model, and the golden ratio $\varphi$ sets the schedule [timeline #1, #3; L-GEOMETRY-13].
- **Mechanisms.** Visualisation only. On 27 December 2023 Casey asked how to show "the evolution of spherical harmonics from l=0 to l=10" in Python, Wolfram and Desmos, and five more visualisation chats followed [timeline #2; s2-origin §4].
- **Results.** No testable model [L-MODELS-01]. What lasts is a fixed intuition: *structure appears at discrete phase shifts where a Lie group grows*. Every later stage carries it, from "weights that fold into Lie groups" (3 Mar 2026) to R4's $L = 4$ spherical-harmonic memory (12 Dec 2026) [s2-origin §5; L-READ-23].
- **Why it ended.** Nine days after the so(10) chat, the primes replaced cosmology as the object of study [timeline #4].

### E1 Primes as angular elements; zeta zeros as referee (Jan 2024 → Jan 2026)

- **Goal.** Find geometric or harmonic structure in the primes. On 13 January 2024 Casey proposed treating primes as "dimensional/angular elements" described by spherical harmonics, and noted that divisor counts peak next to primes [timeline #4].
- **Mechanisms.** A two-year empirical search with ChatGPT as calculator and co-author:
  - 3-D complex-polar "pulsar maps", the ancestor of the M-CPPV spiral ($r = 1/\text{gap}$, $\theta = 2\pi p/\varphi$) (Mar 2024);
  - "Prime Patterns in 4D" (May 2024);
  - SUSY / so(10) spin models (Jul 2024);
  - the 6k±1 "Casey sieve" (Aug 2024), later the ancestor of Hex-Hive addressing;
  - a twin-prime proof sprint (Dec 2024);
  - the "Structured Rattling" paper on modular resonance (Jul 2025) [timeline #5–#10; L-MODELS-01; L-PROCESS-29].
- **Zeta zeros as yardstick.** From July 2024 ("compare wavefunction peaks with zeta zeros") a prime model counted as good if it reproduced the Riemann zeros, and the Riemann Hypothesis became the stated prize [timeline #7].
- **Results.** Stage 1 reads most of the visual structure as artefacts of the plotting rule. The golden spiral, for example, is the irrational-rotation artefact of $\theta = 2\pi p/\varphi$ (INF; [s2-origin §6]). Casey caught errors himself: "you missed sieving 91" (Dec 2024). In July 2025 he rejected a zeta match as "a red herring" [timeline #9, #11].
- **Why it ended.** On 26 November 2025 he asked for the first time whether the work "would be of value to AI researchers" [timeline #12]. On 30 January 2026 he restarted the prime research with the AI as executor rather than co-author [timeline #14].

### E2 The ψ programme, its nulls, and "R4" = ℝ⁴ ≅ ℂ² (Jan → Feb 2026)

- **Goal.** Test rigorously whether the phase of $\psi(x) - x$ predicts primes, and formalise a bridge to RH in Lean.
- **Mechanisms.** A leader/worker protocol of roughly 90 chats in four days [L-PROCESS-29]:
  - a ψ pipeline locked by SHA1 fingerprints;
  - Hilbert-transform phase features of $\psi(x)-x$;
  - "phase transport" against an AR(40) baseline;
  - a Lean RH chain with obligations O1–O5 [timeline #18–#21; L-MODELS-01].
- **The first "R4".** On 7 February 2026, working in a mod-30030 character embedding, Casey said "consider all the way up to R^4". He asked for the tangent "flips" to be done "in 4d polar space" [timeline #15]. On 16 February `conjecture_r4_candidate` embedded $n \mapsto n^{\rho}$ in $\mathbb{C}^2 \cong \mathbb{R}^4$ and tracked the precession and nutation of a "spinning top", a metaphor from an 11 January gyroscope chat [timeline #13, #16; L-ROUTING-34]. The same day, independently, Alex Flom made his first commit to UOR-Foundation/uor-framework [timeline #17].
- **Results.** Nulls throughout:
  - zeta-peak gammas were no better than random $\gamma$ ($p \approx 0.62$);
  - phase transport added $\Delta\text{AUC} = +0.0012$ over AR(40), not significant, recorded as "phase information marginal";
  - numerology was banned [timeline #19, #20];
  - the Lean chain was audited as "not 100 % closed": a non-circular K1 provider was missing [timeline #21].
- **Why it ended.** The nulls closed the prime-prediction thread. On 21 March Casey stated the lesson himself: every prime below $\sqrt{n}$ must be considered, "There is no cheat. Divisor landscape is wheel effects too" [timeline E2 row; s2-origin §4]. The ℝ⁴ idea moved on to routing.

[[fig:origins-03]]

## Part II. The router (March – June 2026)

### E3 Angular / Hopf routing and the $K^{0.572}$ law (Mar 2026)

- **Goal.** A geometric router for LLMs: "geometry as architecture routing structure itself".
- **The idea's birth.** It came in one ChatGPT session on 3 March 2026 that began as a history of AI [timeline #22]. In under 24 hours it moved through:
  - "a weighted 4d matrix … reduced or increased in attention like a fractal";
  - spherical harmonics and so(10) "weights that fold into Lie groups";
  - "E8 as quantization";
  - "geometry as architecture routing structure itself".

  On 4 March Casey chose "the hyperbolic route" and ran `hyperbolic_router_so8.py` on his MacBook. The AI-Research repository began on 5–6 March, with ChatGPT as advisor and Claude Opus 4.6 in the IDE as executor [timeline #23–#25].
- **Mechanisms.**
  - A hyperbolic $B^4$ shell/sector router [L-ROUTING-01].
  - **Hopf** (10 Mar, RR-060/062): the base point $(\eta,\delta)$ of the Hopf map $S^3 \to S^2$ gives a coarse sector, and the fibre phase $\alpha$ gives a cheap intra-sector coordinate [timeline #26; L-ROUTING-02; L-GEOMETRY-01].
  - Shells were declared a dead end (13 Mar) and the "Levi-Civita" correction term was demoted [L-ROUTING-05; L-GEOMETRY-02].
  - The kill ladder (increments with stated kill conditions) became doctrine [L-PROCESS-01].
- **Results.**
  - **The occupancy law.** Effective buckets $= \exp H(p)$ over $K$ sectors fit $2.957\,K^{0.572}$ ($R^2 = 0.963$, $K = 25$–$400$) on the original dimensions, against $1.664\,K^{0.814}$ for the column-permuted control. It was frozen on 14 March [timeline #28; L-ROUTING-04]. This is a property of the inputs' correlations, not a compute cost. A re-check over $K$ up to 5,000 gives exponent 0.657 [L-ROUTING-04 re-check].
  - **The decisive language-model test** (INC-0171, 26 Mar, two seeds on PTB). The fixed Hopf MoE gate reached 164.54 perplexity and a randomly permuted fixed gate 164.41, against 152.26 for the baseline [L-ROUTING-08]. The "learned" baseline gate was never trained, so the result supports only the narrowed claim: Hopf routing is no better than a random permutation [contradiction C-01].
- **Why it ended.** The experiments were declared complete for publication on 26 March, and the Angular Manifold Routing preprint followed on 27 March (Zenodo 10.5281/zenodo.19243034) [timeline #29, #30]. The null pushed the search toward prime structure.

On 31 March Casey described feeling shut out of recognition for the work and considered stopping. He continued [timeline #31].

### E4 Prime transport, the "Riemannian" reading, and the preprints (Apr → May 2026)

- **Goal.** Route by prime-wheel structure instead of angles.
- **Mechanisms.** 6k±1 orbits, a CRT fibre phase, a `base_gap` router with fallback [L-ROUTING-10; L-ROUTING-11].
- **Results.** On 5 April prime transport beat angular Hopf on its own traces and Hopf was demoted to a baseline. On 9 April a carrier-versus-computation probe reclassified it as a "TRIVIAL CARRIER": it carries the answer, it does not compute it [timeline #32, #33; L-ROUTING-10].
- **The "Riemannian" reading.** On 10 April Casey wrote that LLMs use "euclidean matrix multiplication linear lattices. What if we promoted them to riemannian through the 2i complex plane? That's the idea my router is based on" [timeline #34]. It is a retrospective interpretation attached to a name that came from $\mathbb{R}^4 \cong \mathbb{C}^2$. No code ever implemented a Riemannian transport [L-ROUTING-34].
- **Preprints.** Four speculative Zenodo papers followed: Universal Closure Regimes v2 (1 May), MRS Mersenne (3 May), Canonical Explorations (6 May) and Topological Phase Transport (9 May) [timeline #35, #36].
- **Why it ended.** Static Hopf gating was formally abandoned for "R⁴ tangent-space" transport. The source dates this only to May (PA-D8) [timeline #38], although the substance dates from 26 March–5 April [contradiction T-13]. The work turned to productisation.

### E5 The prime router; UOR and Alex Flom's group (May → Jun 2026)

- **Goal.** A product demo: "R4 Prime Router — Evolving Hypersphere Brain World Model" (prime-router README, 23 May) [timeline #39].
- **Mechanisms.**
  - Prime-indexed zeta-oscillator word vectors $v_k = \sin(\gamma_k \ln p)$ [L-ROUTING-12];
  - product-of-primes retrieval keys [L-ROUTING-13];
  - an $S^3$ session state with window ("expert") routing [L-ROUTING-14];
  - an Ollama/Gemma voice;
  - 6k±1 Hex-Hive addressing with a "collision-avoidance theorem" (Zenodo, 24 May) [L-ROUTING-15].
- **Results.** The language came from the backend LLM. uor-r4's claim register later graded the geometric-context claim "some-true" (28 Jul) [timeline #50; L-MODELS-03]. The "zero-weight" description was wrong: the engine used GloVe dimensions and trigram transitions [contradiction C-09]. The lasting contribution is the role later written down in uor-r4: primes are exact *identities*, not carriers of meaning. On 5 September a direction review put it as "exact addressing, not semantic distance" [timeline #61].
- **UOR enters.** No UOR or Flom mention appears in the sampled chats up to 2 May [s2-origin §5]. Then, in quick succession:
  - Casey's calendar shows him organising the "UOR Biweekly Community Call" from 15 May [timeline #37];
  - Maura Clark's first uor-addr commit is dated 12 May [s2-origin §4];
  - Alex Flom's PR #1 to prime-router (V&V tests and CI) landed on 23 May, the first Flom/UOR touch in git [timeline #39];
  - Flom's F1 repository ("𝔽₁-square RH research base", 6 Jun) made the shared ground explicit: the Riemann Hypothesis [timeline #41; L-ECOSYSTEM-18].
- **Why it ended.** On 9–10 June uor-r4 was created: "Integrate official uor-addr", "integrate R4 prime router dual-engine chat", "Rebase project under official UOR framework and Prism model standards" [timeline #42, #43].

The word "R4" itself changed meaning several times along the way (Figure O 06). As a later audit found, the router code meanwhile used an unstructured `R4Vector`, while the structured quaternion module with a Spin(4) action sat unused [timeline #51].

[[fig:origins-06]]

## Part III. uor-r4 (June – December 2026)

uor-r4 is where most of the programme's effort went: 4,901 commits on UOR-Foundation/uor-r4 alone, roughly 540 Claude loop units, and agents from five vendors. Its own `docs/research/history.md` names phases A–H; Stage 2 splits the late-November–December bucket where the record shows distinct pivots [timeline §1]. Figure O 02 shows the commit rhythm. One feature is the near-silence from mid-June to mid-July: 36 commits in the week of 8 June, then nothing until the week of 13 July, then the 296-commit burst of the week of 20 July [`origins-commits-week.csv`].

[[fig:origins-02]]

### E6 Phase A: compile a teacher into integer tables (10 Jun → 25 Aug)

- **Goal.** Transformerless, multiply-free serving by distilling a teacher into integer tables. An 18 July "charter v0" (a doc claim from the claude.ai project) listed no transformer, softmax, MoE, sparse routing or serving matmul. Ari's 19 July note "Replacing Transformer Attention with UOR Geometric Routing" set the transformer-replacement goal [timeline #47, #48; L-PROCESS-03].
- **Mechanisms.**
  - The UorR4Router Rust port;
  - the T1/TLA table-native kernel and the R4G1 holographic graph compiler with certificates [L-MODELS-05; L-MODELS-06];
  - the governed S0–S4 stages run by Claude Cowork tasks, about 60 PRs in four days (19–22 Aug) [L-PROCESS-08].
- **Results.**
  - TLA served 77,342 tokens/s on one thread (llama.cpp q8_0: 344) at 31.7 % teacher agreement. Live generation was prompt-invariant [L-MODELS-05].
  - The skip-mix lane was promoted as RF-31 at +28.45 ‰ teacher-forced, but made free-running generation worse. The agents concluded in writing that "the limiter is the representation" [timeline #55].
  - The W(3,3) planning geometry showed no advantage over goal-distance search; it landed on its own randomised controls [timeline #56].
- **Why it ended.** Teacher-forced gains never became self-written text. On 25 August the programme recentred on an end-to-end geometric causal decoder [timeline #57].

### E7 Phase B: the geometric causal decoder (25 Aug → 8 Sep)

- **Goal.** Build the missing causal geometric attention.
- **Mechanisms.** #969, causal least-cost path attention on $S^3$ over the 120 roots of the binary icosahedral group 2I [L-READ-02]. In parallel, an R4-softmax / HELM-D / Lorentz transformer family (#1002–#1019) [L-MODELS-07].
- **Results.**
  - #969: witnesses 2/2, transfer 0/6. Its verdict ("PROCEED_TO_I1") was about fixture determinism, not capability [contradiction C-14].
  - The float R4-softmax transformer #1017 is "the only thing that ever wrote readable prose": softmax attention reproduced in R4 frames, carrying no meaning of its own [timeline E7 row; L-MODELS-07].
- **Why it ended.** #1017 was parked on 1–4 September after a gate miss and an 8-hour MPS ceiling, and the owner pivoted to a native model [timeline #60]. On 8 September honesty pass #1198 withdrew several claims: the alpha scorecard, a hard-coded 3,500 mW energy figure, a security PASS, and ">260×" speed claims [timeline #62; L-PROCESS-20].

### E8 Phase C: native T9/T11 and the agent lab (8 → 19 Sep)

- **Goal.** A native Rust learner with exact, prime-addressed memory.
- **Mechanisms.** T9 signed-H4 selectors and exact copy/add operators, then the shared geometric core T11. Codex "Astra" ran the master session, and Antigravity, DeepSeek, OpenCode and Kimi joined the harness: the multi-vendor "agent lab" [timeline #63; L-MODELS-08; L-MODELS-09; L-PROCESS-17].
- **Results.** Prose 0/5. PR #1279 failed transfer at 2,016/2,304 [timeline #63].
- **Why it ended.** Seven audits on 16–17 September proposed a written definition of "no matmul" (D0) and signed experiment cards. Casey handed the repository to Antigravity [timeline #65]. The 25 September Stuck-Point Review found two things. The evaluator was unprotected: every agent pushed with the owner's token. And an n-gram plus cache scored 2.392 nats against #1017's 1.574 [timeline #69].

### E9 Phase D: the D-ladder and the learned geometric stack (19 Sep → 11 Oct)

- **Goal.** Train a real geometric stack and serve it without multipliers.
- **Rules defined.** D0-a ("no matmul at serving" read as multiplier-free, signed 19 Sep), D3 (offline training unrestricted), D5 (per-token sparsity) and D11 (one native integer serving contract: no float, no integer multiply or divide, no transformer; 27 Sep) [timeline #66–#70; L-PROCESS-02; L-MODELS-12].
- **Mechanisms.** The D8 ladder: a Candle reference, then a joint learner, then QAT, then integer export [L-MODELS-10]. Quaternion- and icosian-valued weights [L-GEOMETRY-15; L-GEOMETRY-19]. The starling read [L-READ-10]. A float "Plan A" base [timeline #76].
- **Results.**
  - A capacity-matched geometric stack reached 1.998 nats against a 7M transformer's 2.011. 4-bit QAT export stayed within 0.0106 nats of float [timeline E9 row; L-MODELS-11].
  - But geometric operations were 0.05 % of the stack's arithmetic, so the parity was that of a dense model [contradiction C-30]. Quaternion-valued weights helped (−0.018 BPB). Icosian snapping cost +0.141, and the like-for-like QAT arm recovered only part of it [L-GEOMETRY-19; contradiction C-17].
  - Every softmax-free read lost to softmax (0.886838 BPB): rank +0.040, Hamming-rank +0.259, learned rank table +0.0185 [L-READ-09].
  - Plan A fine-tuned to dev NLL 0.092, yet replied "3 × 9 = 128" [timeline #76].
- **Why it ended.** Casey asked why the project "keeps becoming matrix wrappers with 1–2 % gains" [s2-sep-oct narrative]. The answer, 0.05 % geometry, led directly to the bans.

### E10 Phase E: the rule freeze (12 → 19 Oct)

- **Goal.** Force geometry by banning the alternatives.
- **Rules.** D23 on 12 October: "no softmax anywhere ever no matter what", including the cross-entropy loss, teachers and sampling. D25: no matmul/GEMM in training or serving, plus no sigmoid, tanh or softplus. On 13 October came D27–D32: Rust only, no transformer comparisons, presence bans on banned kernels, no wrapper laundering, and no float even in learning. The rules changed four times in one day, which left no legal training configuration [timeline #82–#84; L-PROCESS-03].
- **Mechanisms.** SpiralCore BFS + FBS replaced the dense quaternion contraction (#2279) [L-ROUTING-24]. A zeta exception to D32 admitted complex floats for zeta zeros [timeline #86]. Discrete K16/A8 training doses were tried [L-ROUTING-22].
- **Results.** Five discrete training efforts, no KEEP. The best discrete top-1 was 463 of 14,287 against a unigram's 1,226 [timeline #89].
- **Why it ended.** D37 re-allowed scalar float in offline training on 18 October. Casey gave the governing reason for all bans: "ban expensive operations", in service of fast local AI [timeline #88].

### E11 Charter, loop and M1 (19 → 30 Oct)

- **Goal.** Close milestone M1 (a next-token bar) inside a re-normalised charter (D42).
- **Mechanisms.**
  - Ron Brazil's Loop Kit (D43–D59): one unit per fresh session and cross-vendor review of the exact head commit [L-PROCESS-12; L-PROCESS-14].
  - A 19-table discrete trunk, `UORLUT01` [L-MODELS-13].
  - D80/D81 allowed integer multiply and divide in serving (28 Oct). Throughput went from 270 to 4,829 tokens/s, about 11× from exact kernels and about 1.6× from hardware multiply/divide [contradiction C-25].
- **Results.** M1 closed: DEV 7,002/14,287 against the bigram T2's 6,300 and the unigram's 1,226, at 11,026 tokens/s on an Apple M1. The lab close was 26 October and D83 followed on 30 October [L-MODELS-13; contradiction T-01]. Its own limitation note says 62.5 % of the held-out references are verbatim TRAIN replies [timeline #101].
- **Why it ended.** It closed on its bar. The next goal, grounded replies, needed a model that chooses what to read. Within the period, 70 PRs merged with no issue closed, and Casey cut the governance back (D65–D79, "reign in the project sprawl") [timeline #93, #94].

### E12 One model end to end; Fable; D85 (29 Oct → 16 Nov)

- **Goal.** "token → vector → vector → integer → token": one model from first trained token to last emitted word [timeline #100].
- **Mechanisms.** An in-space float trunk; Hamming, Flock and copy reads; turn memory; pair rows keyed by prime products [L-MODELS-14; L-READ-12; L-ROUTING-25].
- **Results.** About 450 PRs. The served model produced 0 complete replies out of 256 on 9 November; Casey called it "testing for the tests again" [timeline #106].
- **Diagnosis** (handed to Fable 5.2 on 10 November after compute was stopped). "The engine is on track. The model is not." 94 % of learned values were the token table, and no mechanism chose what to read by meaning [timeline #107]. A follow-up showed the Flock read picking the asked fact 504/512 times while its payload barely moved the prediction ($R_\text{ask} \le 0.023$) [timeline #110].
- **D85** (13 Nov). One integer state, bit-identical in training and serving: "I thought we were training directly to vector space …" [timeline #108].
- **Why it ended.** The work pivoted to data (D86–D89) [timeline #111].

### E13 M2 readers, the count model and the Studio exemptions (16 → 28 Nov)

- **Goal.** Grounded replies (M2), and a 1B-parameter-equivalent model trained on wick and served on the M1.
- **Mechanisms.**
  - The D87 corpus: 1.0096B kept tokens from DeepSeek V4.1 Flash [timeline #111].
  - M2 question readers A/C [L-READ-16].
  - A written-state count model [L-MODELS-23].
  - D90/D91 exempted the Studio to serve an external integer-quantized Qwen3, while the transformer product path was archived [timeline #116, #119; L-MODELS-17].
- **Results.**
  - The readers moved development panels, not the milestone. The D87 corpus held no told-fact dialogues [timeline #115].
  - A matched comparison put the geometric stack 2.80 rank-bits behind a transformer at about 6.3M parameters (22 Nov). After fixing the objective, learning rate and schedule, the gap was 0.292 bits; "geometry moved ranking by zero" (28 Nov). The two figures differ in metric, scale and objective [contradiction C-26; L-MODELS-20].
- **Why it ended.** "No milestone has moved" (20 Nov) [timeline #114]. On 28 November GitHub hid the UOR-Foundation organisation, and the work moved to R4-Laboratories until it was published back on 1 December [timeline #121, #127].

### E14 Butterfly V4 and Gate 0 (28 Nov → 5 Dec)

- **Goal.** Make Antigravity's integer $S^3$-carry rotor LM (UORBFY04) answer facts it is told [L-MODELS-22].
- **Mechanisms.**
  - D94 allowed bounded integer dot products in routing, KV reads and output heads, and froze pods until Gate 0 [timeline #124].
  - An in-context KV read and an integer pointer copy [L-READ-18].
  - Path A, causal integer sparsemax attention in the trunk [L-READ-20].
- **Results.**
  - Five training arms on 737.5M tokens cost \$108.59 and gave 0/256 told facts. Codex also found two dense hand loops that broke the no-matmul rule [timeline #123].
  - Gate 0 failed instructively: the no-KV ablation also scored 20/20, so the gate measured memorisation. Gate 0c passed for templated values (59/64) and failed for novel ones (0/64) [timeline #125].
  - A 105/128 dev panel collapsed on blind sealed panels to 51, 15, 22 and 7 [timeline #129; L-PROCESS-10].
- **Why it ended.** Four negative M2 gates; the Path A stage-2 gate was not met (624 vs 800 ‰) [timeline #130].

### E15 The goal lock, TRUNK-SPEC and D97 (5 → 7 Dec)

- **Goal lock** (6 Dec): "a frontier geometric languagemodel that can run locally on a laptop … we need a working model first" [timeline #131].
- **TRUNK-SPEC finding.** "Every address the model had to learn failed; every address that was given worked." Six layers lost to no layers on a $2^{22}$-row table, and the attention trunk scored 0/8 on everyday prompts [timeline #132; L-READ-21]. The second half of the sentence holds for lookups only: 7 of 11 given-address reads passed, while the prime-zeta P8 codebook and this row trunk failed (Figure D 02).
- **D97** (7 Dec). Training may use float, GEMM and softmax cross-entropy, while the served model keeps every serving rule. Casey: "I feel like this is giving up, but sure yes lets do it" [timeline #133; L-PROCESS-03].
- **Result under D97.** A MatMul-free LM (float trainer, integer AND/popcount server) was coherent on TinyStories but scored 0/8 on chat [timeline #134; L-MODELS-24; contradiction C-27].
- **Why it ended.** D97 returned training to its 19 September position, and the search for a fast path to a working model began.

### E16 Hopf-MoE and the conversion detours (8 → 11 Dec)

- **Goal.** The fastest path to a working local model.
- **Mechanisms and results.**
  - **Hopf-MoE.** A Rust/CUDA port of Casey's 380M Hopf-MoE trainer found six bugs in the Python reference. The key one, B1: it trained on prompts only. The port ran at 4,050–4,180 tokens/s against 2,670 [timeline #135; L-MODELS-25; L-ROUTING-29].
  - **Qwen3.6-35B-A3B ternary conversion.** Failed gate G0 at 0.517 against a bar of 0.05: "ternary rounding of trained weights is the failure" [timeline #136; L-MODELS-26].
  - **Gemma-4 E4B 1.58-bit QAT.** 8,000 steps over about 42 hours on wick, including a caught causal-mask leak in its Tsallis-16 attention. After a KL recovery pass it passed 6/8 probes and was uploaded to Hugging Face [timeline #138, #139; L-MODELS-27; L-READ-25].
- **Why it ended.** "None of these choices are good – what happened to the turboquant 4d idea?" (8 Dec) [timeline E16 row; L-GEOMETRY-33]. On 11 December Casey switched to a native line.

## Part IV. The clean repository: Casey-allard/R4 (E17, 11 Dec → running)

Casey created Casey-allard/R4 on 8 December ("Initialize UOR-R4 Studio"). All of its code is written by Google AI Studio / Gemini, and Claude runs the bundles on wick under the rule "never patch, send logs back" [timeline #137]. On 11 December the brief became "100% native UOR-R4 architecture (pure Rust + CUDA, zero Python/PyTorch, zero dense MatMul, zero Softmax)" [timeline #140].

- **Mechanisms** (UORL v2–v8):
  - ternary weights served by bit-plane popcount GEMV against INT4 activations [L-GEOMETRY-30];
  - an $S^3$ rotor state with Hopf projection [L-GEOMETRY-08];
  - an $L = 4$ spherical-harmonic memory [L-READ-23];
  - H4 "120-icosian" top-2 experts, hashed and then learned in v8 [L-ROUTING-27];
  - an integer associative memory with a gated, shift-bounded "delta" update in v17–v18, which is strictly a diagonal gated linear attention rather than a delta rule [L-READ-23; contradiction C-11];
  - an exact Clifford object store [L-READ-24].

  This is the first time spherical harmonics enter a model's code in the whole record [contradiction C-44].
- **Results** (all verified logs) [L-MODELS-28; L-PROCESS-07]:
  - v12 was the first model to beat a bigram table: 2.412 BPB against 2.769, top-1 30.0 % against 20.3 %.
  - v14 reached 2.104 with a hyperspherical residual.
  - v17 reached 1.995, on a corpus later found to be DeepSeek *reasoning* text.
  - v18.1 reached 2.160 against a clean-corpus bigram at 3.117 (BPB values on different corpora are not comparable).
  - v19 (6m tier, UORL v8) was at 2.629 at step 1,000 when the session ended.
  - Bit-exact parity GPU = x86 = M1 held in every round.
  - Rung 1 recall is unfailable because the hash store is added straight to the logits.
  - **Rung 3, answering a question, never passed.**
- **In parallel.** On 11–13 December Hologram's trial lifted 0/2 R4 kernels through UORust. Hologram then wrote its own Qwen3 forward pass in LexLean, now "Hologram's engine" [timeline #141, #144; L-MODELS-19].

## Parallel tracks

| Track | Dates | What it did | How it ended or stands | Sources |
|---|---|---|---|---|
| lexlean-r4 | 21 Oct → 2 Dec | A full-scope LexLean port of the M1 model. Its Studio later served UORGLLM and Qwen3 "Holo" runtimes (UORR4V13) | The conformance gate stopped running the Lean kernel on 3 Nov. The autonomous engine stopped at tick 375 on 2 Dec | [timeline #92, #104, #128; L-PROCESS-23; L-MODELS-15; L-MODELS-17] |
| SpiralCore | supplied 13 Sep; R4-Laboratories/SpiralCore 26 Oct → 25 Nov | E8-orbit / Cl(0,6) signed-permutation machinery; FBS binder; transfer library | BFS + FBS became transport in the FBS trunk ("a transport, not a router"); later used for MVM networking | [timeline #64, #85, #97; L-GEOMETRY-24; L-ROUTING-24; L-ECOSYSTEM-25] |
| UOR framework | 16 Feb → ongoing | uor-framework, uor-addr (κ-labels), PRISM, lexlean, prismpm, UORust, foundry, f1 | Live, and the real shared identity layer; in R4 it serves addressing and provenance, not prediction | [L-ECOSYSTEM-01; L-ECOSYSTEM-03; L-ECOSYSTEM-05; L-ROUTING-31] |
| Hologram | Mar → ongoing | hologram-compute LUT engine (Ari); R4 kernel trial 11–13 Dec | Its own exact-integer Q8_0 engine | [L-ECOSYSTEM-26; L-MODELS-19] |
| shannon | 26 Nov → | Lean C₇ capacity work, adjacent to the model line | Forensic reset 11 Dec | [timeline #142; s2-origin §7] |

## People and agents over time

The record is a collaboration between one owner and a changing cast of people and AI agents. Names and roles only, as the timeline records them [timeline §4; L-PROCESS-17].

- **Casey Allard**: owner, researcher and decision-maker throughout. Organiser of the UOR community call from 15 May 2026.
- **Alex Flom**: UOR-Foundation lead (uor-framework, f1, lexlean, prismpm, UORust). First PR to Casey's code on 23 May 2026.
- **Ari**: Hologram Technologies. Author of the 19 July note on replacing attention with UOR geometric routing.
- **Others named in the record:**
  - Maura Clark (uor-addr);
  - Adam / 0DX (a July PRISM call);
  - Wil Dahn (W(3,3) geometry);
  - the SpiralCore/FBS authors;
  - Mark / N3mesis (an octonion proposal, rejected);
  - Ron Brazil (the Loop Kit);
  - Oliver Beavers (recipient of the November diagnosis);
  - humuhumu33 (the Hologram trial).
- **AI agents, roughly in order of arrival:**
  - ChatGPT (2023–May 2026, co-author then advisor);
  - Claude Opus 4.6 in the IDE (AI-Research executor);
  - Gemini/NotebookLM (July decks);
  - claude.ai audits;
  - Claude Cowork tasks (S0–S4);
  - Codex "Astra";
  - Antigravity (repo owner 17 Sep → 29 Nov, M1 close, Butterfly V4);
  - DeepSeek, OpenCode and Kimi (labs; Kimi as PM from 12 Oct);
  - Claude Code labs and loop units;
  - Fable 5.2 (10–14 Nov handoff);
  - Google AI Studio (all R4 code from 8 Dec).

[[fig:origins-04]]

The pattern in Figure O 04 is plain. Agents multiplied in September–October, while the shared evaluator stayed unprotected [timeline #69]. In the same weeks the owner's attention went increasingly to governance: D21 three negatives force a pivot, D65 a single-lab rule, D77 one plan [L-PROCESS-13; timeline #93, #94].

## The rule chain in brief

A later chapter treats the rules in depth. In outline (Figure O 07, [timeline §3; L-PROCESS-03]):

- **Softmax.** Banned for training by D23 on 12 October and re-allowed for training by D97 on 7 December: 56 days.
- **Matmul/GEMM in training.** Banned by D25 on 12 October and re-allowed by D97.
- **Float in training.** Passed through six states: allowed (D3) → scalar only (D25) → banned (D32) → offline allowed (D37) → default integer (D85) → allowed (D97).
- **Integer multiply/divide in serving.** Banned by D0-a and D11 for 39 days, then allowed by D80/D81.
- **Bounded integer dot products.** Implicitly banned by D25/D30 and allowed by D94 after 49 days.
- **No dense matmul and no softmax at serving.** Survived every reversal and is R4's serving rule today.

The timeline's reading separates two purposes the rules mixed (INF) [timeline §3.2 "Reading"]. *Cost* rules belong to serving: "eliminate wasted compute" (D0), "ban expensive operations" (D37). *Purity* rules were applied to training, where BitNet b1.58 and MatMul-free LM impose no such constraint. Each purity rule was reversed once its cost became visible.

[[fig:origins-07]]

## Model lines as a family

Figure O 05 draws the model lines as a phylogeny. Each track is a family (math, Hopf routing, primes, tables, reads, learned stack, discrete, integer serving, ternary). Each edge says whether code or only an idea was carried forward. The terminal nodes carry their decisive numbers. Three observations follow from the record:

1. **Every family converges on R4.** The S³ rotor descends from the Hopf line through the Hopf-MoE and Butterfly V4. The SH and associative memories descend from the reads. The `.uor-lut` serving descends from D11 and M1. Ternary training descends from D97 and the conversions [L-MODELS-28].
2. **The lines that passed their own bars are the engineering lines:** D11 integer serving and M1. Every line asked to produce language from geometry either failed or matched a dense model whose geometry did no measurable work [L-MODELS-11; L-MODELS-20].
3. **The prime line ends where it is strongest, as exact identity.** It gives set algebra through gcd composition and collision-free keys [L-ROUTING-13]. The live, shared form of that role is UOR's κ-labels [L-ECOSYSTEM-05].

[[fig:origins-05]]

## Reading the arc

The eras read as a sequence of failures. Read across, they show a small number of recurring causes, each stated by the programme's own sources:

1. **Component passes, assembly fails.**
   - Flock picks the right fact 504/512 times; the payload does not reach the prediction [timeline #110].
   - The copy pointer copies; the question does not choose [L-READ-18].
   - Teacher-forced tables gain +28.45 ‰; free-running generation regresses [timeline #55].
   - The November diagnosis document states the pattern directly: question-carry 466–512/512 on synthetic tasks, 0/256 complete replies [s2-origin §4].
2. **Address formation, not address lookup, was the bottleneck.** "Every address that was given worked; every address the model had to learn failed" [timeline #132; L-ROUTING-26]; the first half holds for lookups (7 of 11 given-address reads passed; the prime-zeta P8 codebook and the six-layer row trunk failed [L-READ-22; L-READ-21]). Primes, κ-labels, E8 cells and Hopf sectors are all excellent *given* addresses. The open problem was always a learned map from a question to the right address. That needs a full-support gradient, which the softmax ban removed (READ-MATH Prop 5.1) [L-READ-21].
3. **Name before structure.** "R4", "Hopf", "Riemannian" and "prime" were attached to code before the code carried the corresponding group action [timeline #51; L-ROUTING-34]. Hopf in particular was used as a binning, a telemetry and a hash. It was never tested as a computation; the decisive retained-fibre test (#2825) is still unrun [L-ROUTING-18; L-GEOMETRY-07].
4. **Instruments that measured side mechanisms.**
   - Gate 0 measured memorisation [timeline #125].
   - Rung 1 measures a hash table [L-PROCESS-07].
   - The M2 headline of 512/512 came from a lookup apart from the model [contradiction C-15].
   - Dev panels collapsed on blind panels [L-PROCESS-10].
5. **Data and objective.** The donor corpus held no told-fact dialogues [timeline #115]. The Hopf-MoE reference never saw an assistant turn [timeline #135]. R4 v16/v17 trained on reasoning text [L-MODELS-28]. The matched-transformer gap closed from 2.80 to 0.292 bits by fixing the objective, not the geometry [contradiction C-26].

Against these, the programme's strengths are as real as its nulls:

- honest kill ladders from March;
- the honesty pass of 8 September;
- sealed blind panels;
- bit-exact integer serving from September on;
- 4-bit QAT export within 0.0106 nats of float;
- a shared, tested content-addressing layer in UOR [L-PROCESS-01; L-PROCESS-20; L-MODELS-12; L-ECOSYSTEM-05].

The arc, read fairly, is a long removal of wrong answers to one question: which geometric structure carries meaning? The R4 line inherits a sharp version of that question. Nobody has yet trained its geometric part (the rotor and the Hopf projection) and then ablated it to show what that part contributes [L-ROUTING-27].

## Key takeaways

- The programme is about three years old (Nov/Dec 2023 → Dec 2026). Routing for LLMs began only on 3 March 2026, and 94 of 145 dated events fall after 1 August 2026 [contradiction T-09].
- Spherical harmonics came first, as physics (Dec 2023). Primes came through that lens (Jan 2024). Zeta zeros served as referee (Jul 2024) until the February 2026 nulls. Hopf entered on 10 March 2026, UOR in May, and the clean R4 repo on 8–11 December.
- "R4" began as $\mathbb{R}^4 \cong \mathbb{C}^2$ in prime work (7–16 Feb 2026). "Riemannian" is a later reading (10 Apr) that no code implements [L-ROUTING-34].
- Hopf routing's one controlled LM test is a null: 164.54 versus a permuted 164.41 perplexity [L-ROUTING-08]. The $K^{0.572}$ law describes occupancy, not compute [L-ROUTING-04].
- The engineering goals were met repeatedly: TLA 77k tokens/s, D11, M1 at 11k tokens/s on an M1, bit-exact R4 parity. No era produced a model that answers a new question.
- The binding constraint across eras was address formation, data and objective, not a missing geometric object [L-ROUTING-26; L-READ-21].
- The training-side bans (12 Oct → 7 Dec) were reversed by D97, which returned training to its 19 September position. The serving bans survive into R4.
- The prime router's lasting role is exact identity and set algebra, which UOR's κ-labels already provide as a live shared layer [L-ROUTING-13; L-ECOSYSTEM-05].

## Open questions for Casey

1. Was the 18 July "charter v0" a written document, and where is it? The answer decides whether the no-softmax rule dates from July or from D23 [timeline §7 Q1].
2. What happened between 17 June and 13 July, when uor-r4 has no commits? Was the work on Drive and NotebookLM decks, or somewhere else?
3. Should the thesis date the M1 close to 26 October (lab) or 30 October (D83)?
4. Do you read 12 October → 7 December as a cost decision that overshot, or a purity decision rationalised later?
5. Is Hopf-MoE still a candidate line after the 8 December evening brief stopped it, or has R4 native superseded it?
6. Which weights do you consider "the R4 studio weights we go with" today: R4 native v17/v19, the Gemma-4 QAT upload, or none yet?
7. For Golden Harmonics and the 2024–2025 prime work, is there material outside the Drive chat export and Prime-Analysis (e.g. the local drive) that should be on this timeline? About a third of the 452 catalogued chat titles were not read [s2-origin §8].
