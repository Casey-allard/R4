# Appendix: master timeline (Dec 2023 → 12 Dec 2026)

The Stage 2 master timeline (`stage2/timeline.md`, 13 Dec 2026), unchanged except for anchors. Chapters cite its dated events as [timeline #NN] (§2) and its sections as [timeline §n]. The disagreements in §5 were merged into the [contradictions register](contradictions.md) (kind T and others); chapters cite them by register id.


Status: complete (13 Dec 2026). Companion files: `stage2/timeline.csv` (145 dated events, one row each, same as §2), `stage2/activity.csv` (commits per ISO week per repo, 38 repos), generator scripts `/home/user/scripts/s2-timeline/{events.py,activity.py}`.

Evidence classes: **VL** = VERIFIED-LOG (a dated primary record: commit, transcript timestamp, decision row, lab REPORT), **DC** = DOC-CLAIM (a document's own statement, or an undated/month-only claim), **INF** = inferred here. Dates are UTC where a time exists. Sources are cited as the Stage 1 / Stage 2 file that holds the primary pointer (commit, PR, session id); those files carry the full citations.

Method: (1) read the five Stage 2 period summaries and the per-session notes they index; (2) pulled every dated decision and pivot from the Stage 1 files named in the brief (uor-r4-core-docs §5 D0–D97, uor-r4-archive §5, uor-r4-labs §10, uor-r4-loop §5 + loop statistics, r4 §4a/§5, early-routing(-gapfill) §5, prime-analysis §5, lexlean-r4 §5, spiralcore §5, hologram-research §5, r4labs-fork §5, knowledge-bases §5, uor-r4-gapfill §5); (3) computed commit activity from all 38 bare clones (`git log --all`, author date, ISO week); (4) merged and deduplicated into one event list, keeping the earliest primary record per event and noting conflicts in §5.

---

<a id="timeline-s1"></a>

## 1. Eras

Eighteen eras, E0–E17, in sequence. Eras E6–E17 are the uor-r4 "phases" (the repo's own `docs/research/history.md` names A–H; the later eras split its "late Nov–Dec" bucket where the record shows distinct pivots). Four parallel tracks ran beside them and are listed after the table.

| Era | Dates | Goal | Main mechanisms | Outcome | Why it ended |
|---|---|---|---|---|---|
| **E0 Golden Harmonics** | Nov 2023 → Jan 2024 | A physics picture: symmetry breaking at each degree l of Y_lm, scheduled by φ | so(10) model, Y_lm for l = 0…5 as epochs; "spin is time is entropy" | No testable model; the lasting idea is "structure appears at discrete phase shifts where a Lie group grows" | Primes replaced cosmology as the object (13 Jan 2024) |
| **E1 Prime-pattern search** | Jan 2024 → Dec 2025 | Find geometric/harmonic structure in the primes; zeta zeros as referee | M-CPPV polar spirals, 4-D projections, SUSY/so(10) prime models, 6k±1 "Casey sieve", modular rattling, resonance fields | Mostly plotting artefacts read as arithmetic structure (Stage 1 MECH-prime-analysis-13/16, INF); Casey himself rejects zeta matches ("red herring", 31 Jul 2025) | Turned toward AI (26 Nov 2025) and toward a rigorous restart with the AI as executor (30 Jan 2026) |
| **E2 ψ/zeta and Lean RH programme** | 19 Jan → 25 Feb 2026 | Test whether ψ(x)−x phase predicts primes; formalise an RH bridge | SHA1-locked ψ pipeline, Hilbert phase, phase transport vs AR(40), Lean O1–O5 chain; first "R4" = ℝ⁴ ≅ ℂ² spinning-top embedding (16 Feb) | Nulls: zeta peaks ≈ random γ; transport +0.0012 AUC n.s.; Lean chain "not 100 % closed" | The nulls (PA-D3/D4) and the 3 Mar turn to routing; Casey 21 Mar: "There is no cheat. Divisor landscape is wheel effects too" |
| **E3 Angular / Hopf routing** | 2 Mar → 29 Mar 2026 | A geometric router for LLMs: "geometry as architecture routing structure itself" | Hyperbolic B⁴ shell/sector router, H⁴×H⁴ field, Hopf base (η,δ) + fibre phase α, occupancy law eff_b = 2.957·K^0.572, kill ladder | AMR preprint (27 Mar); its own LM test is a null: fixed Hopf gate 164.54 PPL ≈ permuted 164.41 vs learned 152.26 | Experiments declared complete for publication (26 Mar); the null pushed the search to prime transport |
| **E4 Prime transport and preprints** | 5 Apr → 9 May 2026 | Route by prime-wheel structure instead of angles | 6k±1 orbits, CRT fibre phase, base_gap + fallback router, Riemannian "2i" framing | Beat angular Hopf on its own traces (5 Apr) but reclassified "TRIVIAL CARRIER" (9 Apr); four speculative Zenodo papers (Z2–Z5) | Static Hopf gating formally abandoned (May, PA-D8); productisation as the prime router |
| **E5 Prime router and UOR join** | 12 May → 9 Jun 2026 | A product demo: "R4 Prime Router — Evolving Hypersphere Brain World Model" | prime-indexed zeta-oscillator word vectors, prime-product retrieval, S³ session state, Ollama/Gemma voice; uor-addr identity | Language came from the backend LLM (claim later registered "some-true"); Hex-Hive report Z6; Alex Flom's PR #1 (23 May) | Rebased under the UOR framework as uor-r4 (9–10 Jun) |
| **E6 uor-r4 Phase A: compile a teacher into tables** | 10 Jun → 25 Aug 2026 | Transformerless, multiply-free serving by distilling a teacher into integer tables | UorR4Router Rust port; T1/TLA table-native kernel; R4G1 graph compiler + certificates; S0–S4 governed stages; skip-mix RF-31 | 77k tok/s at 31.7 % teacher agreement; teacher-forced +28.45‰ but free-running regresses ("the limiter is the representation"); W(3,3) geometry no advantage | Teacher-forced gains never became self-written text (history.md Phase A) |
| **E7 Phase B: geometric causal decoder** | 25 Aug → 8 Sep 2026 | Build the missing causal geometric attention | #969 S³ least-cost path attention over 2I (120 roots); R4-softmax / HELM-D / Lorentz transformer family (#1002–#1019) | Witnesses 2/2, transfer 0/6; the float R4-softmax transformer #1017 is "the only thing that ever wrote readable prose" — softmax attention reproduced in R4 frames "but carried no meaning of its own" | Owner pivot to a native model (1–4 Sep); honesty pass #1198 (8 Sep) withdrew inflated claims |
| **E8 Phase C: native T9/T11 + multi-agent labs** | 8 Sep → 19 Sep 2026 | A native Rust learner with exact prime-addressed memory | T9 signed-H4 selectors, exact copy/add operators; T11 shared geometric core; Codex "Astra", Antigravity join | Prose 0/5; transfer FAIL 2,016/2,304 | Seven audits (16–17 Sep) and the Stuck-Point Review: no credit path from language to context |
| **E9 Phase D: D-ladder and learned geometric stack** | 19 Sep → 11 Oct 2026 | Train a real geometric stack, serve it multiplier-free | D0–D22; D8 ladder (Candle reference → joint learner → QAT → integer export); D11 integer serving; quaternion/icosian weights; starling read; float Plan A | Capacity-matched stack ≈ 7M transformer (1.998 vs 2.011 nats); QAT 4-bit within 0.0106 nats; but geometric ops 0.05 % of arithmetic, energy 4.3× worse than float, M2 437/512 → 0/128 fresh | Casey's "why the project keeps becoming matrix wrappers with 1–2 % gains" → the bans |
| **E10 Phase E: rule freeze / lawful operators** | 12 Oct → 19 Oct 2026 | Force geometry by banning the alternatives | D23 no softmax anywhere; D25 no matmul in training; D29/D30 presence bans; D32 no float incl. learning; SpiralCore BFS + FBS; prime-zeta codebook; K16/A8 discrete doses | Five discrete training efforts, no KEEP; best top-1 463 vs unigram 1,226 | Rules changed four times in one day and left no legal training configuration; D37 re-allowed offline float (18 Oct); charter re-normalised (D42) |
| **E11 Phase F–G: charter, loop, M1** | 19 Oct → 30 Oct 2026 | Close M1 (a next-token bar) inside the charter | Loop Kit (one unit per session, cross-vendor review); 19-table discrete trunk UORLUT01; D80/D81 integer multiply/divide; exact memory | M1 complete (D83): DEV 7,002/14,287 vs T2 6,300; 11k tok/s on Apple M1 — but 62.5 % of held-out references are verbatim TRAIN replies | Closed on its bar; the next goal (grounded replies) needed a different model |
| **E12 Phase H: one model end-to-end, Fable, D85** | 29 Oct → 18 Nov 2026 | "token → vector → vector → integer → token": one model from first trained token to last emitted word | In-space float trunk, Hamming/Flock/copy reads, turn memory, pair experts/rows, CPU training program (D84), E8 address memory, native Q31 one state (D85) | ~450 PRs; served model 0/256 complete replies (9 Nov); "no mechanism chooses what to read by meaning"; 94 % of learned values = token table; Flock picks the fact 504/512 but the payload is unused | Casey stopped compute (10 Nov), Fable handoff; pivot to data (D86–D89) |
| **E13 M2 readers, count model, exemptions** | 16 Nov → 29 Nov 2026 | Grounded replies (M2); a 1B-param-equivalent model on wick served on the M1 | D87 DeepSeek 1B-token corpus; M2 question readers A/C; written-state count model; Studio Qwen3 exemption (D90/D91); matched-transformer benchmark | Readers raise dev panels, not the milestone; scaling probe 2.80 bits / 31× behind a transformer; gap closed to 0.292 bits by fixing the objective, not geometry | "no milestone has moved" (20 Nov); move to Butterfly V4 and the R4-Laboratories fork (28 Nov) |
| **E14 Butterfly V4 and Gate 0** | 28 Nov → 5 Dec 2026 | Make the integer S³-carry rotor LM answer told facts | UORBFY04; D94 bounded integer dots; in-context KV read, integer pointer copy; Path A integer sparsemax | 0/256 told facts; Gate 0 measured memorisation (no-KV also 20/20); 0c copies templated values 59/64, novel 0/64; dev 105/128 → blind 7–51/128 | Four negative M2 gates (lesson L-008) → write-time slots and count-model gate |
| **E15 Goal lock, TRUNK-SPEC, D97** | 5 Dec → 7 Dec 2026 | Get "a working model first" | Context rows (computed-address row memory = count tables), D97 float training + integer ternary serving, MatMul-free LM | "every address the model had to learn failed; every address that was given worked"; MatMul-free LM coherent on TinyStories, chat 0/8 | D97 returns training to the D0 position; the work moves to Hopf-MoE and to a clean repo |
| **E16 Hopf-MoE and conversion detours** | 8 Dec → 11 Dec 2026 | Fastest path to a working local model | Rust/CUDA port of Casey's Hopf-MoE 380M trainer; Qwen3.6-35B ternary conversion; Gemma-4 E4B 1.58-bit QAT (in R4) | Hopf-MoE reference trained on prompts only (B1); Qwen ternary G0 0.517 vs 0.05 FAIL; Gemma 6/8 probes, uploaded to HF | "none of these choices are good – what happened to the turboquant 4d idea?" (8 Dec); switch to native (11 Dec) |
| **E17 R4 clean repo native line** | 11 Dec → 12 Dec 2026 (running) | A from-scratch Rust + CUDA geometric LM, bit-exact train = serve, `.uor-lut` weights | ternary popcount GEMV × INT4, S³ rotor + Hopf projection, L=4 SH memory, H4 icosian top-2 experts, integer associative memory with delta rule | First bigram-beating model (v12, 2.412 vs 2.769 BPB); v17 1.995; v18.1 2.160 on answer-only corpus; parity gates always pass; **Rung 3 (answer a question) never passes** | Still running (Gate 2E v19) |

**Parallel tracks (not eras):**
- **LexLean-r4** (21 Oct → 2 Dec): Lean/LexLean port of the M1 model, then a Studio that served UORGLLM/Qwen3 "Holo" runtimes; conformance stopped running the Lean kernel on 3 Nov; autonomous engine stopped at tick 375 (2 Dec).
- **SpiralCore** (supplied 13 Sep; R4-Laboratories/SpiralCore 26 Oct → 25 Nov): E8 orbit / Cl(0,6) signed-permutation machinery, FBS binder; later an MVM networking contribution for Ari.
- **UOR framework / Hologram** (16 Feb → ongoing): uor-framework, uor-addr, prism/prismpm, lexlean, UORust, foundry; Hologram's R4 kernel trial (11–13 Dec) ended with Hologram's own engine.
- **shannon** (26 Nov →): Lean C₇ capacity, adjacent.

<a id="timeline-s2"></a>

## 2. Master dated event table (deduplicated)

One row per event; where several sources record the same event, the earliest primary record is kept and the others are noted in §5. Lanes: math (number theory / SH physics), route (angular/Hopf routing), prime (prime router, prime/zeta identity), table (teacher tables, count tables, context rows), stack (learned float geometric stack, QAT, quaternion/icosian weights), discrete (discrete integer learner, M1, D11 serving, D85), read (reads, attention, memory), butterfly (Butterfly V4), ternary (D97, MatMul-free, Hopf-MoE, conversions), r4native (Casey-allard/R4), studio, formal (Lean/LexLean), gov (rules, process), uor (ecosystem, collaborators), people.

| # | Date | Era | Lane | Event | Model line / mechanism | Decision | Source | Ev. |
|---|---|---|---|---|---|---|---|---|
| <a id="timeline-01"></a>1 | 2023-11-19 | E0 | math | Golden Harmonics PDFs (phi + Y_lm as cosmological epochs), oldest programme material | Golden Harmonics (MECH-prime-analysis-16) | — | Prime-Analysis TM/golden-harmonics (file dates); s2-origin | VL |
| <a id="timeline-02"></a>2 | 2023-12-27 | E0 | math | Spherical harmonics enter: Casey asks how to show Y_lm evolution l=0..10 (visualisation only) | spherical harmonics | — | chat export 2023-12-27; s2-origin | VL |
| <a id="timeline-03"></a>3 | 2024-01-04 | E0 | math | Golden Harmonics as so(10) physics: one symmetry break per degree l=0..5; "spin is time is entropy" | Golden Harmonics | — | chat 2024-01-04; s2-origin | VL |
| <a id="timeline-04"></a>4 | 2024-01-13 | E1 | math | Primes enter through spherical harmonics ("primes are dimensional/angular elements"); divisor counts peak near primes | prime-as-angle | — | chat 2024-01-13; s2-origin | VL |
| <a id="timeline-05"></a>5 | 2024-03-18 | E1 | math | Prime "pulsar map" in 3-D complex polar coordinates; ancestor of M-CPPV (r=1/gap, theta=2*pi*p/phi) | M-CPPV (MECH-prime-analysis-13) | — | chat 2024-03-18; s2-origin | VL |
| <a id="timeline-06"></a>6 | 2024-05-31 | E1 | math | "Prime Patterns in 4D": 4-D projections enter | 4-D projections | — | chat 2024-05-31; s2-origin | VL |
| <a id="timeline-07"></a>7 | 2024-07-10 | E1 | math | SUSY/so(10) prime models; zeta zeros become the validation target | zeta-as-referee | — | chat 2024-07-10; s2-origin | VL |
| <a id="timeline-08"></a>8 | 2024-08-28 | E1 | prime | "Casey sieve": 6k+-1 wheel generator, ancestor of Hex-Hive addressing | 6k+-1 wheel | — | chat 2024-08-28; s2-origin | VL |
| <a id="timeline-09"></a>9 | 2024-12-16 | E1 | math | Twin-prime "proof" sprint; Casey catches AI error ("you missed sieving 91") | twin-prime / modular anchors | — | chats 2024-12-16..30; s2-origin | VL |
| <a id="timeline-10"></a>10 | 2025-07-09 | E1 | math | "Structured Rattling" paper (Casey + ChatGPT co-author): modular prime rattling, resonance energy fields | prime rattling (MECH-prime-analysis-15) | — | Prime-Analysis TM/prime-number-theory; s2-origin | VL |
| <a id="timeline-11"></a>11 | 2025-07-31 | E1 | math | Casey rejects a zeta match as "a red herring" | zeta-as-referee | — | chat 2025-07-30; s2-origin | VL |
| <a id="timeline-12"></a>12 | 2025-11-26 | E1 | math | First bridge primes -> AI: "would my work be of value to AI researchers?" | - | — | chat 2025-11-26; s2-origin | VL |
| <a id="timeline-13"></a>13 | 2026-01-11 | E1 | math | Gyroscope-on-magnet chat: origin of the "spinning top" metaphor | - | — | chat 2026-01-11; s2-origin | VL |
| <a id="timeline-14"></a>14 | 2026-01-30 | E2 | math | Prime research restarts with the AI as executor (274 turns to 22 Feb) | leader/worker protocol (MECH-prime-analysis-11) | — | chat 2026-01-30; s2-origin | VL |
| <a id="timeline-15"></a>15 | 2026-02-07 | E2 | math | "consider all the way up to R^4": tangent flips in 4-D polar space; mod-30030 character embedding | R4 = R^4 = C^2 | — | chat 2026-02-06; s2-origin | VL |
| <a id="timeline-16"></a>16 | 2026-02-16 | E2 | math | First "R4" artefact conjecture_r4_candidate: n -> n^rho in C^2=R^4, precession/nutation, zeta spectral score | R4 spinning top (MECH-prime-analysis-17) | — | Prime-Analysis FML/output/conjecture_r4_candidate.md | VL |
| <a id="timeline-17"></a>17 | 2026-02-16 | E2 | uor | Alex Flom's first commit to UOR-Foundation/uor-framework (independent of Casey) | UOR framework | — | uor-framework git | VL |
| <a id="timeline-18"></a>18 | 2026-02-17 | E2 | formal | Lean RH bridge frozen: "RH not fully proved" | Lean RH bridge O1-O5 (MECH-prime-analysis-18) | PA-D1 | prime-analysis.md s5 | VL |
| <a id="timeline-19"></a>19 | 2026-02-22 | E2 | math | psi pipeline locked by SHA1 fingerprints; zeta-peak gammas no better than random | psi Hilbert-phase (MECH-prime-analysis-01..04) | PA-D2/PA-D3 | prime-analysis.md s5 | VL |
| <a id="timeline-20"></a>20 | 2026-02-23 | E2 | math | Phase transport ΔAUC +0.0012 over AR(40), not significant: "phase information marginal"; numerology banned | phase transport (MECH-prime-analysis-06) | PA-D4 | prime-analysis.md s5 | VL |
| <a id="timeline-21"></a>21 | 2026-02-25 | E2 | formal | Closure audit: Lean chain "not 100% closed" (non-circular K1 provider missing) | Lean RH bridge | PA-D5 | prime-analysis.md s5 | VL |
| <a id="timeline-22"></a>22 | 2026-03-03 | E3 | route | Birth of the LLM router idea in one ChatGPT session: "weighted 4d matrix", SH/so(10) "weights that fold into Lie groups", E8 as quantization, "geometry as architecture routing structure" | geometric router concept | — | chat 2026-03-02 (03 Mar 01:26-23:34); s2-origin | VL |
| <a id="timeline-23"></a>23 | 2026-03-04 | E3 | route | "I definitely want to go the hyperbolic route"; hyperbolic_router_so8.py run on MacBook | hyperbolic router | — | chat 2026-03-02; s2-origin | VL |
| <a id="timeline-24"></a>24 | 2026-03-05 | E3 | route | AI-Research INC-0001; k-means R0 yardstick; speed + automation first | routing harness | PA-D6 | early-routing-gapfill s5.1 | VL |
| <a id="timeline-25"></a>25 | 2026-03-06 | E3 | route | AI-Research repo "Initialize router research program"; phase4d R5B provisional leader | hyperbolic shell/sector router (MECH-early-routing-01) | — | AI-Research c4f4449; early-routing s5 | VL |
| <a id="timeline-26"></a>26 | 2026-03-10 | E3 | route | Hopf enters: RR-060 H4/Hopf diagnostics, RR-062 Hopf-base angular law; math contract H4xH4 with Hopf (eta,delta,alpha); kill ladder becomes doctrine | Hopf-base sector law (MECH-early-routing-02) | — | AI-Research c8ff882, b42133d | VL |
| <a id="timeline-27"></a>27 | 2026-03-13 | E3 | route | Shells declared dead end; raw fibre alpha carries the discrimination, Levi-Civita term demoted; PPMI-SVD proxy adopted | fibre phase alpha (MECH-early-routing-03) | — | DECISIONS INC-0141/0147; early-routing-gapfill | VL |
| <a id="timeline-28"></a>28 | 2026-03-14 | E3 | route | Law eff_buckets = 2.957*K^0.572 frozen; shells excluded | occupancy law (MECH-early-routing-05) | — | INC-0169 | VL |
| <a id="timeline-29"></a>29 | 2026-03-26 | E3 | route | INC-0171: fixed Hopf MoE gate 164.54 PPL ~ permuted 164.41 vs learned 152.26; KEEP as paper claim; INC-0172 KILL; "Stage 7 COMPLETE" | fixed Hopf MoE gate (MECH-early-routing-11) | — | INC-0171/0172 | VL |
| <a id="timeline-30"></a>30 | 2026-03-27 | E3 | route | Zenodo Z1 Angular Manifold Routing (10.5281/zenodo.19243034) | AMR paper | — | Zenodo; knowledge-bases B | VL |
| <a id="timeline-31"></a>31 | 2026-03-31 | E3 | people | Casey describes feeling gatekept and his work taken; considers quitting; continues | - | — | chat 2026-03-31; s2-origin | VL |
| <a id="timeline-32"></a>32 | 2026-04-05 | E4 | prime | Prime-transport base_gap+fallback becomes lead routing candidate; angular Hopf demoted to baseline; AI-Research monorepo | prime-tuplet transport (MECH-early-routing-13/14) | — | prime_transport_routing_decision.md | VL |
| <a id="timeline-33"></a>33 | 2026-04-09 | E4 | prime | Prime transport reclassified "TRIVIAL CARRIER" | carrier-vs-computation probe (MECH-early-routing-16) | — | prime_transport_carrier_vs_computation_probe_v1.md | VL |
| <a id="timeline-34"></a>34 | 2026-04-10 | E4 | route | "Riemannian" reading of the router: promote Euclidean matmul lattices "to riemannian through the 2i complex plane" | Riemannian framing | — | chat 2026-04-10; s2-origin | VL |
| <a id="timeline-35"></a>35 | 2026-05-01 | E4 | math | Zenodo Z2 Universal Closure Regimes v2; second angular-routing preprint (30 Apr) | - | — | Zenodo 19935276; angular-routing 546de08 | VL |
| <a id="timeline-36"></a>36 | 2026-05-09 | E4 | prime | Zenodo Z3-Z5 (MRS Mersenne 3 May, Canonical Explorations 6 May, Topological Phase Transport 9 May) | MRS (MECH-prime-analysis-21) | — | Zenodo; knowledge-bases B | VL |
| <a id="timeline-37"></a>37 | 2026-05-15 | E5 | uor | "UOR Biweekly Community Call" series begins (Casey organiser) | - | — | calendar (sources.md); s2-origin | VL |
| <a id="timeline-38"></a>38 | 2026-05-20 | E5 | route | Static Hopf gating abandoned for tangent-space / Riemannian-complex transport ("R4 tangent space") | R4 tangent-space router | PA-D8 | prime-analysis.md s5 (month only) | DC |
| <a id="timeline-39"></a>39 | 2026-05-23 | E5 | prime | prime-router repo: "R4 Prime Router - Evolving Hypersphere Brain World Model"; Alex Flom PR #1 adds V&V tests/CI (first Flom/UOR touch in git) | prime-zeta word vectors + S3 session state (MECH-early-routing-17/18) | — | prime-router 29d02d1, 93136ec | VL |
| <a id="timeline-40"></a>40 | 2026-05-24 | E5 | prime | Zenodo Z6 Hex-Hive / Prime R4 Router Research Report, collision-avoidance theorem | Hex-Hive 6k+-1 (MECH-prime-analysis-27) | — | Zenodo 20370068 | VL |
| <a id="timeline-41"></a>41 | 2026-06-06 | E5 | uor | Flom's F1 repo "F1-square RH research base": shared RH interest | F1 | — | UOR-Foundation/f1 git | VL |
| <a id="timeline-42"></a>42 | 2026-06-09 | E5 | prime | uor-r4 created: uor-addr integration, "R4 prime router dual-engine chat" (Rust/WASM dashboard, zeta_zeros.rs, WebLLM Gemma fallback) | prime router dashboard | — | uor-r4 1cf03c36b, 3e5c2d7be; r4labs-fork | VL |
| <a id="timeline-43"></a>43 | 2026-06-10 | E6 | prime | "Rebase project under official UOR framework and Prism model standards"; PR #1 "R4 prime router" first Rust import (UorR4Router) | UorR4Router (MECH-uor-r4-archive-03) | — | uor-r4 git; uor-r4-archive s5 | VL |
| <a id="timeline-44"></a>44 | 2026-06-27 | E6 | formal | "Formalization Manual of Alex Flom's F1 Terminology" (R4 router + Lean RH) | - | — | Drive (title) | VL |
| <a id="timeline-45"></a>45 | 2026-07-02 | E6 | math | Prime-Analysis archive published ("concluding elements of the R4 Prime Router studies"), 2 Jul-13 Jul | - | PA-D10 | Prime-Analysis git | VL |
| <a id="timeline-46"></a>46 | 2026-07-05 | E6 | uor | NotebookLM-style decks: "R4 Tangent Space Router", UOR E8 box, Wil Dahn W(3,3), Spin(4), S3->S2 Hopf, Gemma as "natural-language de-virtualizer" | - | — | Drive docs | DC |
| <a id="timeline-47"></a>47 | 2026-07-18 | E6 | gov | uor-r4 charter: Rust, no transformer / softmax / MoE / sparse routing / serving matmul (Python prime router retired) | charter v0 | C-0 | knowledge-bases s5 (doc 12a) | DC |
| <a id="timeline-48"></a>48 | 2026-07-19 | E6 | uor | Ari's note "Replacing Transformer Attention with UOR Geometric Routing" (CID + R4 coordinate + graded routing + witness) | - | — | Drive (owner Ari) | VL |
| <a id="timeline-49"></a>49 | 2026-07-20 | E6 | table | Week of 20 Jul: 296 uor-r4 commits (largest burst before Oct) - TLA/R4G1 table-native kernel line | T1/TLA/R4G1 (MECH-uor-r4-archive-04/05) | — | activity.csv | VL |
| <a id="timeline-50"></a>50 | 2026-07-28 | E6 | prime | Claim register #273: geometric-context claim "some-true" (language came from the backend LLM) | prime router S3 state (MECH-uor-r4-archive-01) | — | uor-r4-archive s5 | VL |
| <a id="timeline-51"></a>51 | 2026-07-31 | E6 | route | Claude audit: "R4" means two things (unstructured R4Vector vs unused Spin(4) quaternion module); three unconnected coordinate systems | - | — | claude.ai "Understanding NANDA"; s2-origin | VL |
| <a id="timeline-52"></a>52 | 2026-08-19 | E6 | gov | v0.1 epics closed; #820 R4 Intelligence programme (F0 + S0-S7) live; 22 Cowork autonomous tasks start (~60 PRs in 4 days) | governed programme | — | session_01AiFsqu; s2-aug-sep-cowork | VL |
| <a id="timeline-53"></a>53 | 2026-08-20 | E6 | gov | ADR-0001 one normative R4G1 scorer; S0 PROMOTE; Casey isolates uor-matmul WIP on a fork ("I want to prove it works first") | R4G1 scorer | — | sessions 01Vcu5hj, 01CzwF9P, 01F1Ahmw | VL |
| <a id="timeline-54"></a>54 | 2026-08-21 | E6 | table | S1 segment lane REVISE (ceiling +17.5 per-mille < 20 floor); deployed lane 1/10 vs reference 10/10 | segment lane | — | sessions 01JNGVP6, 01N5x99j | VL |
| <a id="timeline-55"></a>55 | 2026-08-22 | E6 | table | Skip-mix lane promoted RF-31 (+28.45 per-mille teacher-forced) but free-running regresses (cycling 710->1000 per-mille): "the limiter is the representation" | skip-mix / RF-31 (MECH-uor-r4-archive-12) | — | sessions 01VZ3jnC, 018jYv6Q, 01DBLnc6 | VL |
| <a id="timeline-56"></a>56 | 2026-08-22 | E6 | route | #845 W(3,3)/GQ(3,3) planning geometry: NO GEOMETRIC ADVANTAGE vs goal-distance beam (equals randomized controls) | W(3,3) geometry | — | session 01Kt3WVm | VL |
| <a id="timeline-57"></a>57 | 2026-08-25 | E7 | read | S0-S4 closed; #948 recentre on "end-to-end uor-matmul geometric causal decoder" | geometric causal decoder | — | uor-r4-archive s5 | VL |
| <a id="timeline-58"></a>58 | 2026-08-27 | E7 | read | #969 causal S3 least-cost path attention over the 2I 120-root codebook; witnesses 2/2, transfer 0/6 | S3 path attention (MECH-uor-r4-archive-14) | — | uor-r4-archive s5 | VL |
| <a id="timeline-59"></a>59 | 2026-08-30 | E7 | studio | uor-r4-wasm-chat studio v1->v3.3.7 in 4 days (VSA + CORDIC Hopf + E8 snap around transformer weights) | wasm-chat (MECH-early-routing-22) | — | WC tags | VL |
| <a id="timeline-60"></a>60 | 2026-09-01 | E7 | read | #1014/#1017 float R4-softmax transformer: the only thing that ever wrote readable prose; parked 1-4 Sep (gate miss, 8-h MPS ceiling); owner pivots to native model | R4-softmax family (MECH-uor-r4-archive-15) | — | uor-r4-archive; knowledge-bases s5 | VL |
| <a id="timeline-61"></a>61 | 2026-09-05 | E7 | prime | Direction review: "Prime/UOR identity is exact addressing, not semantic distance" | prime identity | — | uor-r4-archive s5 | VL |
| <a id="timeline-62"></a>62 | 2026-09-08 | E8 | gov | Honesty pass #1198 withdraws alpha scorecard, energy (3500 mW hard-coded), security PASS, >260x claims | - | — | uor-r4-archive s5 | VL |
| <a id="timeline-63"></a>63 | 2026-09-12 | E8 | discrete | Codex "Astra" master session; owner adopts shared-core T11 sequence; Hamming pivot; PR #1279 FAIL transfer 2,016/2,304 | native T9/T11 (MECH-uor-r4-archive-19/21) | — | session 011b3GEB; knowledge-bases s5 | VL |
| <a id="timeline-64"></a>64 | 2026-09-13 | E8 | uor | SpiralCore v68 HTML and Atomic Ternary FBS r3.1 PDF supplied to uor-r4 as references | SpiralCore/FBS | — | spiralcore.md s5 | VL |
| <a id="timeline-65"></a>65 | 2026-09-17 | E8 | gov | Seven audits + execution plan (D0 "what does no-matmul ban", cards P1-P6); Casey hands repo to Antigravity | - | — | session 011b3GEB | VL |
| <a id="timeline-66"></a>66 | 2026-09-19 | E9 | gov | D0-a "no matmul at serving" multiplier-free reading, then D0-b additive <=4-bit maps; D1-D3 falsify-first, ablation not verdict, offline matmul training allowed | serving arithmetic | D0-D3 | DECISIONS-2026-10-19; uor-r4-core-docs s5.1 | VL |
| <a id="timeline-67"></a>67 | 2026-09-23 | E9 | gov | #1370 terminal goal: "geometry replaces floating-point matrix multiplication" | - | — | uor-r4-archive s5 | VL |
| <a id="timeline-68"></a>68 | 2026-09-24 | E9 | gov | D4-D8: D5 per-token sparsity terminal invariant; D6 long-range objective; D7 replaced same day by D8 ladder (reference -> joint learner -> QAT -> integer export); Candle autodiff | D8 ladder (MECH-uor-r4-archive-22) | D4-D8 | uor-r4-archive s5 | VL |
| <a id="timeline-69"></a>69 | 2026-09-25 | E9 | gov | Stuck-Point Review: evaluator unprotected (agents push with Casey's token); n-gram+cache 2.392 vs #1017 1.574 nats | - | D9 | session 01PdcSiF | VL |
| <a id="timeline-70"></a>70 | 2026-09-27 | E9 | discrete | D11 one native multiplier-free transformerless integer serving contract R1-R5 (no float, no integer multiply/divide, no transformer) | D11 integer serving (MECH-core-06) | D11 | DECISIONS-2026-10-19 | VL |
| <a id="timeline-71"></a>71 | 2026-09-28 | E9 | stack | D12 gates promote, never kill; B1 2I serving claim retired; cloud track stood down; \$731 review data rescued to orphan branch | rrarra stack, 2I lanes | D12 | uor-r4-gapfill s5; session 018jzJYg | VL |
| <a id="timeline-72"></a>72 | 2026-09-29 | E9 | stack | Owner calls spherical harmonics "the big Lie group win" (never implemented) | spherical harmonics | — | uor-r4-core-docs s2 | DC |
| <a id="timeline-73"></a>73 | 2026-10-01 | E9 | read | D19 grounded conversation and durable memory first | object store | D19 | uor-r4-archive s5 | VL |
| <a id="timeline-74"></a>74 | 2026-10-03 | E9 | gov | Transformer comparisons discontinued (owner direction on #820) | - | — | uor-r4-gapfill s5 | DC |
| <a id="timeline-75"></a>75 | 2026-10-06 | E9 | read | D20 matched MQAR control: geometric read bimodal (0.007/0.9995/1.0) vs control 0.253 - inconclusive | geometric read (MECH-uor-r4-labs-26) | D20 | labs d20-run-2026-10-06 | VL |
| <a id="timeline-76"></a>76 | 2026-10-08 | E9 | stack | Plan A float pretrain NLL 2.0732; AF B8 fine-tune dev NLL 0.092 yet replies wrong ("3 x 9 = 128") | float stack | — | session_01SRHX | VL |
| <a id="timeline-77"></a>77 | 2026-10-09 | E9 | gov | "origin/main is the source of truth"; D21 three negatives force a pivot (48 PRs in 8 h, headline unmoved) | - | D21 | session_01SRHX; #2135 | VL |
| <a id="timeline-78"></a>78 | 2026-10-10 | E9 | read | Softmax-free reads REJECT (+0.040 / +0.259 / +0.0185 BPB vs softmax 0.886838); D22 "a negative closes a configuration, never a mechanism"; 3-hourly lab audit | rank/Hamming reads (MECH-uor-r4-labs-25) | D22 | #2150, #2160, #2165 | VL |
| <a id="timeline-79"></a>79 | 2026-10-11 | E9 | stack | Geometry audit: geometric ops 0.05% of arithmetic; quaternion-valued weights KEEP (-0.018 BPB); icosian snap +0.141, QAT does not recover; icosian pair + 2-bit mantissa ~ dense | quaternion/icosian weights (MECH-uor-r4-labs-19/20) | — | #2186; labs 2026-10-11 | VL |
| <a id="timeline-80"></a>80 | 2026-10-11 | E9 | read | Starling read: addresses learn but readout needs a softmax gradient; "adopt the spiralcore mechanism mechanics ... through all paths" | starling read (MECH-uor-r4-labs-24) | — | labs starling-*; #2032 | VL |
| <a id="timeline-81"></a>81 | 2026-10-12 | E10 | read | Starling with light distillation 0.780 recall 5/5 seeds; dense bootstrap = softmax on 3/5 seeds - same morning as D23 | starling read | — | labs starling-recall / -bootstrap | VL |
| <a id="timeline-82"></a>82 | 2026-10-12 | E10 | gov | D23 "no softmax anywhere ever no matter what" (incl. CE, teachers, sampling); D24 no CPU model compute; Kimi rejoins | softmax ban | D23/D24 | #2251, #2252 | VL |
| <a id="timeline-83"></a>83 | 2026-10-12 | E10 | gov | D25 no matmul/GEMM in training or serving; sigmoid/tanh/softplus banned; Kimi appointed PM | matmul ban (training) | D25 | #2263; #2029 | VL |
| <a id="timeline-84"></a>84 | 2026-10-13 | E10 | gov | Rule freeze (rules changed 4x on 12 Oct; no legal training config); D26 Vast.ai; D27 Rust first; D28 no transformer comparisons; D29 presence counts, NVRTC banned; D30 no wrapper laundering; D31; D32 discrete substrate, no float incl. learning | discrete substrate | D26-D32 | #2261-#2369 | VL |
| <a id="timeline-85"></a>85 | 2026-10-13 | E10 | stack | PR #2279 SpiralCore BFS + FBS replaces the dense quaternion contraction (owner request) | SpiralCore/FBS projection (MECH-spiralcore-04) | — | #2279; spiralcore.md | VL |
| <a id="timeline-86"></a>86 | 2026-10-14 | E10 | prime | Zeta exception to D32 (complex floats for zeta zeros / prime log-phases); prime-zeta complex routing pre-registered | prime-zeta codebook (MECH-core-08) | — | CHARTER:36; labs 2026-10-14 | VL |
| <a id="timeline-87"></a>87 | 2026-10-14 | E10 | uor | SpiralCore attention: NOT YET PROMOTED (review REVISE) | SpiralCore attention (MECH-spiralcore-11) | — | spiralcore.md s5 | VL |
| <a id="timeline-88"></a>88 | 2026-10-18 | E10 | gov | D37 "scalar float is allowed in offline training only"; bans are to "ban expensive operations"; D38 D5 split; D39 M1 closing bar / K16 gate | float offline | D37/D38/D39 | DECISIONS:1742 | VL |
| <a id="timeline-89"></a>89 | 2026-10-19 | E10 | discrete | K16 outcome call: OCCUPANCY_COLLAPSE, no KEEP; best discrete top-1 463 vs unigram 1,226 | K16 redirect (MECH-uor-r4-labs-14) | — | labs k16-outcome-call | VL |
| <a id="timeline-90"></a>90 | 2026-10-19 | E11 | gov | D42 charter adopted (M1 bar: integer top-1 via D11 beats unigram 1,226 and T2 6,300 of 14,287); D41 donor exception (gpt-oss-120b, hard targets) | charter | D41/D42 | DECISIONS.md | VL |
| <a id="timeline-91"></a>91 | 2026-10-20 | E11 | gov | D43-D59 the loop (Ron Brazil's Loop Kit): one unit per fresh session, cross-vendor exact-head review; Python harness retired | loop (MECH-uor-r4-loop-01) | D43-D59 | DECISIONS.md; sessions 01U93G, 01NisM | VL |
| <a id="timeline-92"></a>92 | 2026-10-21 | E11 | formal | lexlean-r4 started: full-scope LexLean port of uor-r4 approved | LexLean pipeline (MECH-lexlean-r4-01) | — | lexlean-r4 design spec | VL |
| <a id="timeline-93"></a>93 | 2026-10-24 | E11 | gov | 70 PRs merged, no issue closed -> D65 single-lab rule, D66-D71 "nothing waits on my decision"; D72 Hopf split (kept fibre READY, sector routing PARKED); D73; D74 | - | D65-D74 | DECISIONS.md | VL |
| <a id="timeline-94"></a>94 | 2026-10-25 | E11 | gov | D76 "dont let us get locked down in CI hell"; D77 PLAN.md one plan ("reign in the project sprawl"); D78 exact solve closed; D79 M1 closes without trunk | - | D76-D79 | DECISIONS.md | VL |
| <a id="timeline-95"></a>95 | 2026-10-25 | E11 | discrete | W2: trained 16-bit address key loses to fixed lists (7,262 vs 6,300 with previous-token table) | address code (MECH-core-09) | — | session_01GE6dZ5 | VL |
| <a id="timeline-96"></a>96 | 2026-10-26 | E11 | discrete | m1-close-saved-model CLOSED_PASS (five bars): 19-table UORLUT01 DEV 7,002/14,287 vs T2 6,300; 11,026 tok/s on Apple M1 | M1 discrete trunk (MECH-uor-r4-labs-11) | — | labs m1-close-saved-model | VL |
| <a id="timeline-97"></a>97 | 2026-10-26 | E11 | uor | SpiralCore exported to R4-Laboratories/SpiralCore (public); Codex leaves to work on lexlean-r4 | SpiralCore library | — | spiralcore.md s5; uor-r4-loop | VL |
| <a id="timeline-98"></a>98 | 2026-10-27 | E11 | discrete | Pipeline map: served decoder 345 vs evaluated 7,813; five identical runs 745-3,845 ("refocus ... first trained token to last emitted word") | - | — | session_014aP9Y7qk6c | VL |
| <a id="timeline-99"></a>99 | 2026-10-28 | E11 | discrete | D80 integer multiply, D81 integer divide allowed in serving (serving 270 -> 4,829 tok/s); "I don't care what we serve as long as it is cheap" | D11 serving | D80/D81 | DECISIONS.md; PLAN.md | VL |
| <a id="timeline-100"></a>100 | 2026-10-29 | E12 | gov | "normalize the mechanisms so they ALL LINE UP ... token -> vector -> vector -> integer -> token"; one-model-end-to-end order; D82 bar (f) | one model end to end (MECH-uor-r4-loop-12) | D82 | PLAN.md | VL |
| <a id="timeline-101"></a>101 | 2026-10-30 | E11 | discrete | D83 M1 complete: six bars both seeds (DEV 7,002/7,001; p-f 7,850/7,872); limitation: 0.625 of p-f references are verbatim TRAIN replies | M1 discrete trunk | D83 | DECISIONS.md | VL |
| <a id="timeline-102"></a>102 | 2026-11-01 | E12 | discrete | D84 CPU training program (DeepSeek lane; 225 units, no model result) | CPU training (MECH-uor-r4-loop-26) | D84 | DECISIONS.md; uor-r4-loop | VL |
| <a id="timeline-103"></a>103 | 2026-11-03 | E12 | stack | Train-as-served 10x fault: QAT stand-in omitted PRODUCT_EXP=-32 (gradient 8.6x wrong) | QAT stand-in | — | session_014aP9Y6SaJN | VL |
| <a id="timeline-104"></a>104 | 2026-11-03 | E12 | formal | lexlean-r4 conformance stops running the Lean kernel (lock check only) | conformance gate (MECH-lexlean-r4-04) | — | lexlean-r4 5022f737 | VL |
| <a id="timeline-105"></a>105 | 2026-11-06 | E12 | discrete | Trunk beats T2 on human held-out text at seed 1 (~16,000 rows); "Yes, one track" | in-space trunk | — | session_01CxjRmm; claude-375 | VL |
| <a id="timeline-106"></a>106 | 2026-11-09 | E12 | gov | "testing for the tests again ... ARE WE ON THE RIGHT TRACK OR NOT???"; served model 0/256 complete replies; ~450 PRs since 29 Oct | - | — | session_01CxjRmm | VL |
| <a id="timeline-107"></a>107 | 2026-11-10 | E12 | read | Compute stopped; handoff to Fable 5.2: "The engine is on track. The model is not." 94% of learned values are the token table; E8 address memory design | E8 address memory | — | claude-345 DESIGN.md | VL |
| <a id="timeline-108"></a>108 | 2026-11-13 | E12 | discrete | D85 native default: one integer state, bit-identical train and serve ("I thought we were training directly to vector space...") | native Q31 (MECH-core-31) | D85 | DECISIONS.md | VL |
| <a id="timeline-109"></a>109 | 2026-11-14 | E12 | read | Mechanism audit #3969: 12 core modules off the served path; V0: vector state gives ~half of exact replies, facts from exact turn table | one-vector roadmap V0-V5 | — | claude-376; #3969 | VL |
| <a id="timeline-110"></a>110 | 2026-11-15 | E12 | read | V2(b): Flock-g picks the asked fact 504/512 but R_ask <=0.023 ("learned but not used"); payload diluted 0.026 | Flock read (MECH-core-13) | — | claude-386/387 | VL |
| <a id="timeline-111"></a>111 | 2026-11-16 | E13 | table | D86-D89 donor corpus: gpt-oss-20b pilot -> DeepSeek V4.1 Flash 1.0096B kept tokens; written-state count model track opens; goal: 1B-param-equivalent model on wick served on M1 | D87 corpus (MECH-uor-r4-loop-17); count model (MECH-uor-r4-loop-16) | D86-D89 | DECISIONS.md; claude-400/409 | VL |
| <a id="timeline-112"></a>112 | 2026-11-16 | E13 | read | V3 pair rows served as integer rows (423->524 exact); "do we have attention working in vectorspace yet?" | pair rows (MECH-uor-r4-loop-13) | — | claude-384; PLAN.md | VL |
| <a id="timeline-113"></a>113 | 2026-11-16 | E13 | studio | lexlean-r4 v0.13.0: Qwen3 GPTQ int4 "Holo" runtime (UORR4V13) plus native Q31 | UORR4V13 (MECH-lexlean-r4-27) | — | lexlean-r4 ffc2be8e | VL |
| <a id="timeline-114"></a>114 | 2026-11-20 | E13 | gov | "no milestone has moved", "dont get lost in mechanisms", "you have already lost the plot again" | - | — | session_014aP9Y7BtXz (summary) | VL |
| <a id="timeline-115"></a>115 | 2026-11-21 | E13 | read | M2 reader line on PR #4136 (claude-443..447): ~95 owner chip answers; claude-446: D87 has no told-fact dialogues | M2 readers (MECH-uor-r4-loop-18) | — | session_014aP9Y7ax7X | VL |
| <a id="timeline-116"></a>116 | 2026-11-22 | E13 | studio | D90 Studio-only exemption: external pure-integer Qwen3-0.6B (UORR4V13); transformer product path archived ("kill it ... return to r4") | Studio exemption (MECH-uor-r4-loop-30) | D90 | DECISIONS:294; R4L c33f27796 | VL |
| <a id="timeline-117"></a>117 | 2026-11-22 | E13 | stack | One-day scaling probe: no-matmul stack 2.80 rank-bits worse and 31x slower than a matched transformer at ~6.3M | matched comparator (MECH-uor-r4-labs-01/06) | — | labs one-model-end-to-end | VL |
| <a id="timeline-118"></a>118 | 2026-11-23 | E13 | gov | LM-track stop rule withdrawn: "we are not giving up on the geometric language model track no matter what" | - | — | R4L 54330ff73 | VL |
| <a id="timeline-119"></a>119 | 2026-11-24 | E13 | studio | D91 extends the exemption to Qwen3-1.7B | Studio exemption | D91 | DECISIONS:295 | VL |
| <a id="timeline-120"></a>120 | 2026-11-28 | E13 | stack | BLOCKERS session: matched-transformer gap 1.71 -> 0.292 rank-bits by objective (rival cap 8->256), LR, schedule; geometry moved ranking by zero; 44M dense ternary core 5.4984 "not usable" | rival-margin hinge (MECH-uor-r4-labs-02); ternary core (MECH-uor-r4-labs-08) | — | labs one-model-end-to-end | VL |
| <a id="timeline-121"></a>121 | 2026-11-28 | E14 | gov | GitHub hides UOR-Foundation; uor-r4 copied to R4-Laboratories (working home 28 Nov-1 Dec) | - | — | r4labs-fork; R4L PR #1 | VL |
| <a id="timeline-122"></a>122 | 2026-11-29 | E14 | butterfly | Antigravity -> Claude handoff of Butterfly V4 (UORBFY04, S3-carry rotor LM): X-ray finds S3 forgets past ~10 tokens | Butterfly V4 (MECH-uor-r4-loop-20) | — | session_014aP9Y8gAAw | VL |
| <a id="timeline-123"></a>123 | 2026-11-29 | E14 | butterfly | claude-448: five arms on 737.5M tokens (\$108.59): chat ~1.86-1.90 BPB, 0/256, two dense hand loops found; Casey: "TRAIN AND SERVER YOUR ALTERNATIVES" | Butterfly V4 | — | session_014aP9Y7XQ3D | VL |
| <a id="timeline-124"></a>124 | 2026-11-30 | E14 | gov | D92 "Drop the reader line"; D93 "Yes, all labs"; D94 bounded integer dot products allowed (routing, KV reads, hierarchical heads); freeze until Gate 0 | bounded dots | D92/D93/D94 | DECISIONS:296-298 | VL |
| <a id="timeline-125"></a>125 | 2026-11-30 | E14 | read | Gate 0 FAILED (no-KV ablation also 20/20 = memorisation); 0b FAILED; 0c PASSED (copy pointer, 59/64 templated, 0/64 novel); 0d FAILED | in-context KV read (MECH-uor-r4-loop-21) | — | claude-457..462 REPORTs; r4labs-fork | VL |
| <a id="timeline-126"></a>126 | 2026-11-30 | E14 | studio | Butterfly V4 runs in the Studio with 15/15 byte parity (claude-460) | Studio | — | session_014aP9Y6UsDK | VL |
| <a id="timeline-127"></a>127 | 2026-12-01 | E14 | gov | 89 R4L merges published back to UOR-Foundation/uor-r4; loop repointed | - | — | UOR f148a8b01 PUBLISH-2026-12-01.md | VL |
| <a id="timeline-128"></a>128 | 2026-12-02 | E14 | formal | lexlean-r4 autonomous engine stops after tick 375 | homeostasis engine (MECH-lexlean-r4-31) | — | lexlean-r4 fee82f8 | VL |
| <a id="timeline-129"></a>129 | 2026-12-04 | E14 | read | claude-468 dev panel 105/128 collapses on blind sealed panels (51, 15, 22, 7); Path A in-trunk integer sparsemax attention merged | Path A (MECH-uor-r4-loop-22) | — | claude-468..485 | VL |
| <a id="timeline-130"></a>130 | 2026-12-05 | E15 | table | Path A stage-2 gate not met (624 vs 800 per-mille); V4 trunk 1.66x behind D87 count reference; pivot after four negative M2 gates; D95/D96 proposed (pods; quaternion block products allowed) | count model; Path A | D95/D96 | DECISION-LOG; owner-decisions.json | VL |
| <a id="timeline-131"></a>131 | 2026-12-06 | E15 | gov | GOAL LOCK: "a frontier geometric languagemodel that can run locally on a laptop ... we need a working model first"; "if we haven't solved attention or prediction then why ... are we spending days training" | - | — | OPERATING-MODEL.md; PLAN.md:53 | VL |
| <a id="timeline-132"></a>132 | 2026-12-06 | E15 | table | TRUNK-SPEC: "every address the model had to learn failed; every address that was given worked"; six layers lose to no layers on 2^22 row table; attention trunk 0/8 everyday prompts; training stop 21:36Z | context rows (MECH-core-36) | — | claude-521..531 | VL |
| <a id="timeline-133"></a>133 | 2026-12-07 | E15 | ternary | D97: training may use float/GEMM/softmax CE; served model keeps every serving rule ("I feel like this is giving up, but sure yes lets do it") | D97 ternary (MECH-uor-r4-loop-25) | D97 | git d01d5c4e | VL |
| <a id="timeline-134"></a>134 | 2026-12-07 | E15 | ternary | claude-534 MatMul-free LM (float trainer, integer XOR/popcount server): TinyStories coherent, chat 0/8 | MatMul-free LM | — | git 4cc40b64 | VL |
| <a id="timeline-135"></a>135 | 2026-12-08 | E16 | ternary | Rust/CUDA port of Casey's train_uor_r4_gpu.py Hopf-MoE 380M: six reference bugs (B1 trains on prompts only); 2,670 -> 4,050-4,180 tok/s; PR #4632 | Hopf-MoE (MECH-uor-r4-labs-10) | — | session_014aP9YAosKn; PARITY-SPEC.md | VL |
| <a id="timeline-136"></a>136 | 2026-12-08 | E16 | ternary | Qwen3.6-35B-A3B served-ternary conversion: G0 0.517 vs 0.05 FAIL ("ternary rounding of trained weights is the failure") | ternary conversion (MECH-r4-24) | — | git a4f0f0fd..0922b69d | VL |
| <a id="timeline-137"></a>137 | 2026-12-08 | E16 | r4native | Casey-allard/R4 created ("Initialize UOR-R4 Studio"); code by Google AI Studio/Gemini, run by Claude under "never patch, send logs back"; Hopf-MoE work stopped 19:22 | R4 Studio (MECH-r4-23) | — | R4 9ea0bcd; r4.md s5 | VL |
| <a id="timeline-138"></a>138 | 2026-12-08 | E16 | ternary | Gemma-4 E4B 1.58-bit QAT detour starts (8,000 steps ~42 h; Tsallis-16 causal leak caught) | Gemma QAT (MECH-r4-19) | — | r4.md s4b | VL |
| <a id="timeline-139"></a>139 | 2026-12-11 | E16 | ternary | Gemma QAT after KL pass 6/8 probes; uploaded to HF | Gemma QAT | — | r4.md s4b | VL |
| <a id="timeline-140"></a>140 | 2026-12-11 | E17 | r4native | Switch to "100% native UOR-R4 ... zero dense MatMul, zero Softmax"; Gate 0 bit-exact CUDA/CPU/WASM parity | R4 native (MECH-r4-13) | — | r4.md s5 | VL |
| <a id="timeline-141"></a>141 | 2026-12-11 | E17 | uor | Hologram R4 kernel trial: UORust lifts 0/2 R4 kernels; Hologram writes its own Qwen3 forward in LexLean | R4 kernel lift (MECH-hologram-research-01) | — | hologram-research s5 | VL |
| <a id="timeline-142"></a>142 | 2026-12-11 | E17 | formal | shannon forensic reset (kill-switches and micro-caps abolished) | shannon C7 | — | spiralcore.md s5 | VL |
| <a id="timeline-143"></a>143 | 2026-12-12 | E17 | r4native | Gate 1 v12 first model to beat bigram (2.412 vs 2.769 BPB); v14 hyperspherical residual 2.104; v17 1.995; v18.1 answer-only corpus 2.160; Rung 3 never passes | R4 native (MECH-r4-02..06) | — | r4.md s4a | VL |
| <a id="timeline-144"></a>144 | 2026-12-12 | E17 | uor | Hologram renames the trial model "Hologram's engine" (exact-integer Q8_0 GGUF) | - | — | hologram-research s5 | VL |
| <a id="timeline-145"></a>145 | 2026-12-12 | E17 | r4native | Gate 2E v19 (6m, UORL v8) training at session end: step 1000 2.629 BPB | R4 native | — | r4.md s4a | VL |

<a id="timeline-s3"></a>

## 3. Decision chain: how each rule was introduced and reversed

Primary sources: `uor-r4@55cbc3b24 docs/integration/DECISIONS.md`, `archive/integration/DECISIONS-2026-10-19.md` (D0–D41 full text), `docs/rules/changes.md`, `PLAN.md` owner-directions table, `docs/decisions/owner-decisions.json` (as extracted in stage1/uor-r4-core-docs §5.1, uor-r4-archive §5, uor-r4-loop §5). S = serving rule, T = training rule.

### 3.1 Rule-state matrix (feeds the rules-over-time chart)
Cell codes: **A** allowed, **B** banned, **L** limited/allowed with conditions, **–** not yet a rule.

| From (date, decision) | softmax S | softmax T | dense matmul S | matmul/GEMM T | float S | float T | int multiply/divide S | bounded int dots S | transformer | CPU compute | Python |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mar–Jun 2026 (AI-Research, prime-router) | A | A | A | A | A | A | A | A | A (backend LLM voice) | A | A |
| 18 Jul (uor-r4 charter v0, DC) | B (DC) | – | B | – | – | – | – | – | B | A | A→Rust |
| 19 Sep (D0-a/D0-b, D3) | A in practice (softmax read served) | A | L (additive ≤4-bit maps, no multiplier) | A (D3 offline unrestricted) | – | A | B (multiplier-free) | L | B | A | A |
| 24 Sep (D5) | A | A | L (+ per-token sparsity is terminal) | A | – | A | B | L | B | A | A |
| 27 Sep (D11) | A | A | L (R3: dense not the end state) | A | **B** (R1) | A | **B** (R2: tables, shift-add) | L | **B** (R4) | A | A |
| 12 Oct (D23, D24, D25) | **B** | **B** | **B** | **B** | B | L (scalar float only) | B | B (handwritten contraction ≠ geometry) | B | **B** (D24) | A |
| 13 Oct (D27–D32) | B (+ presence ban D29) | B | B (+ presence, NVRTC) | B | B | **B** (D32; 14 Oct zeta exception) | B | B | B (+ no comparisons D28) | B | **B** (Rust only D27/D30) |
| 18 Oct (D37) | B | B | B | B | B | **L** (offline float; export gap reported) | B | B | B | B | B |
| 19 Oct (D41, D42) | B | B | B | B | B | L | B | B | L (donor gpt-oss-120b, hard targets only) | L (research only) | B |
| 28 Oct (D80, D81) | B | B | B | B | B | L | **A** (multiply, then divide) | B | B | L | B |
| 1 Nov (D84) | B | B | B | B | B | L | A | B | B | **A** (CPU training program) | B |
| 13 Nov (D85) | B | B | B | B | B | **B by default** (one integer state; float = reference) | A | B | B | A | B |
| 22 Nov (D90/D91) | L (Studio-only Qwen3 exemption) | B | L (Studio only) | B | L (Studio only, integer-quantized) | B | A | B | **L** (Studio-only external Qwen3) | A | B |
| 30 Nov (D94) | B (use integer sparsemax/entmax/top-k) | B | B (MMA/tensor cores still banned) | B | B | B | A | **A** (routing, KV reads, hierarchical heads) | L | A | B |
| 5 Dec (D96 proposed) | B | B | B | B | B | B | A | A (+ per-block quaternion / Cayley–Dickson products) | L | A | B |
| 7 Dec (D97) | B | **A** (softmax CE, training-only code) | B (ternary XOR/popcount "is not a matmul") | **A** (vendor GEMM, tensor cores) | B | **A** | A | A | L | A | L (Python reference trainers ported, R4 Gemma QAT in Python) |
| 11 Dec (R4 native) | B ("zero Softmax") | (float AdamW+STE) | B ("zero dense MatMul"; ternary popcount GEMV) | float training | B | A | A | A | B (after Gemma detour 8–11 Dec) | A | B (pure Rust + CUDA) |

### 3.2 Chains, rule by rule

**No softmax.**
1. *Introduced (claimed)* 18 Jul 2026 in the uor-r4 charter v0 ("no transformer, softmax, MoE, sparse routing or serving matmul"; knowledge-bases, DC). In practice the Oct float stack served a softmax read under D11 (0.886838 BPB; labs era 1), so the July ban did not bind serving.
2. *Tested* 10 Oct: every softmax-free read lost (rank +0.040, Hamming-rank +0.259, learned rank table +0.0185 BPB; #2150/#2160). 11–12 Oct: the starling read learned selection but needed a softmax gradient; with a training-only surrogate or distillation it matched softmax on some seeds.
3. *Made absolute* 12 Oct 12:17Z, **D23** (#2251): "no softmax anywhere ever no matter what" — including log-softmax inside cross-entropy, teachers and sampling. Stated trigger: the 11 Oct geometry audit ("why the project keeps becoming matrix wrappers with 1–2 % gains"; geometric ops 0.05 % of arithmetic). Same day **D25** extended it to sigmoid/tanh/softplus. **D29** (13 Oct): banned kernels may not even exist in a compiled module.
4. *Exempted* 22/24 Nov **D90/D91**: the Studio may serve an external integer-quantized Qwen3 (integer softmax/SiLU inside) "until native M4+".
5. *Narrowed* 30 Nov **D94**: still no softmax, but "use exact integer sparsemax, entmax15, or top-k routing" (Path A integer sparsemax merged 4 Dec).
6. *Reversed for training* 7 Dec **D97**: training-only code may use "standard losses incl. softmax cross-entropy"; serving stays softmax-free. Reason quoted from the decision card: "Every published ternary, matmul-free model that works (MatMul-free LM arXiv 2406.02528, BitNet) trains in float and rounds to ternary, then runs with no matmul." Casey: "I feel like this is giving up, but sure yes lets do it." Duration of the training-side ban: 12 Oct → 7 Dec (56 days).

**No matmul.**
1. *Introduced* 18 Jul charter v0 (serving; DC). Origin of the goal: Ari's 19 Jul note "Replacing Transformer Attention with UOR Geometric Routing" and Casey's 10 Apr framing ("LLMs use euclidean matrix multiplication linear lattices. What if we promoted them to riemannian…").
2. *Defined* 19 Sep **D0-a** (signed by Casey): serving executes no multiplier, no float, no dense contraction touching every parameter per token; table reads of learned values and bit-serial LUT accumulation allowed; "offline training unrestricted" (**D3**). Reason: "The project's objective is to eliminate *wasted compute*." Same day **D0-b** admitted additive ≤4-bit linear maps as a stepping stone.
3. *Sharpened* 24 Sep **D5**: "if serving touches all entries of a learned weight store per token, it is a matrix product regardless of the opcode used" — the per-token sparsity invariant. 27 Sep **D11** R3: dense per-token access not the end state.
4. *Extended to training* 12 Oct **D25**: "No dense matrix multiplication/GEMM in training or serving. Replacing a library call with a handwritten dense matrix contraction is not a geometric replacement" (Casey on #2263: "no matmul at all anywhere, same with softmax - there is a ternary alternative with xor that may work"). 13 Oct **D29/D30**: presence counts (no cuBLAS/cuDNN/MMA in any loaded module; NVRTC banned); no wrapper laundering. 13 Oct PR #2279 replaced the dense quaternion contraction with SpiralCore BFS + FBS.
5. *Loosened for geometry* 30 Nov **D94**: bounded integer dot products allowed in routing, in-context KV reads and hierarchical output heads (the Butterfly V4 head already contained two dense hand loops, found by Codex on 29 Nov; the alternative "replace both dense loops before any fit" was turned down). 5 Dec **D96** (proposed): per-block quaternion / Cayley–Dickson products are geometry, not GEMM.
6. *Reversed for training* 7 Dec **D97**: vendor GEMM and tensor cores allowed in training-only code; a served ternary layer run as XOR/popcount or integer add/sub "is not a matmul". The serving rule survives in R4 (11 Dec: "zero dense MatMul", ternary bit-plane popcount GEMV).

**No float.**
1. *Serving*: 27 Sep **D11** R1 "no float/libm" in the runtime (owner brief "no transformer, no matrix multiplication and no floating point in the runtime"); never reversed for native serving (D80/D81 explicitly "hold on floats"); exempted only for the Studio Qwen3 line by D90/D91 (integer-quantized, `compute_float_ops == 0`).
2. *Training*: allowed by D3 (19 Sep); D25 (12 Oct) kept scalar float legal in offline GPU learning; **banned** 13 Oct by **D32**: "ternary and e8 hamming distances or discrete hamming distances, or quaternions — we do not want floating point"; "spiralcore preserves the e8 geometry through transport". Reason: the owner asked "why the learning path uses gradients instead of the project's own vector/spinor/flock/FBS geometry". 14 Oct zeta exception (complex floats for zeta zeros and prime log-phases, host side): "the bans target expensive operations, not geometry".
3. *Re-allowed offline* 18 Oct **D37**: "I'm revising D32: scalar float is allowed in offline training only"; reason given for all bans: "my goal with all of these bans is to ban expensive operations … fast local ai that can train fast and run fast and reach almost frontier level capability … we just need to stitch the right ones together". 24 Oct **D73**: a float-trained model counts once exported to D11.
4. *Re-banned by default* 13 Nov **D85**: one persistent integer state through training and serving, "instead of an F32 master model or an export gap"; float only as reference. Reason: "I thought we were training directly to vector space, carrying the same space, and serving the same space with identical attention mechanisms in training and serving."
5. *Reversed* 7 Dec **D97**: float training allowed as a second path beside D85. Float training then used in Hopf-MoE (8 Dec), Gemma QAT (8–11 Dec) and R4 native (AdamW + STE on ternary weights, 11–12 Dec).

**Integer multiply / divide (serving).**
1. *Banned* 19 Sep **D0-a** (multiplier-free kernels) and 27 Sep **D11** R2: "no integer multiply/divide instruction (product or quarter-square tables, signed permutations, ℤ[φ] shift-add)".
2. *Reversed* 28 Oct **D80** (multiply) and **D81** (divide). Casey: "ok I think the integer serving for determinism that gets us out of matmul is a worthy goal, unless the other mechanism is just ridiculously faster…", "sounds like reverse d11 is the answer", "allow divide, hold on floats for now". Effect: six exact units made serving 11.3× faster; Stage 1 records 270 → 4,829 tok/s. §3.9 "multiplier-free kernels" became "integer kernels". Duration of the ban: 39 days.

**Bounded dot products.**
1. *Precursor*: D0-b (19 Sep) allowed bounded ≤4-bit linear maps without a multiplier; D5 (24 Sep) required per-token sparsity, i.e. routing that selects rows.
2. *Banned implicitly* 12 Oct **D25** (handwritten dense contractions are not geometry) and **D30** (no wrapper laundering).
3. *Allowed* 30 Nov **D94**: "Bounded integer dot products are permitted in routing, dynamic in-context associative/KV reads, and hierarchical output heads (incl. `block_head_dots_64`, `block_pkm_head_route`…)", with MMA/tensor cores still banned, plus a freeze until Gate 0. Proposed extension 5 Dec D96 (quaternion block products). Duration of the implicit ban: 49 days.

**Float training** (summarised): allowed (19 Sep, D3) → scalar only (12 Oct, D25) → banned (13 Oct, D32) → offline allowed (18 Oct, D37) → default integer (13 Nov, D85) → allowed with GEMM and softmax CE (7 Dec, D97). Net: the programme returned on 7 Dec to its 19 Sep position after ~8 weeks under training-side bans that BitNet b1.58 and MatMul-free LM do not observe (uor-r4-core-docs §5.1 reading, INF).

**Related rules.** No transformer: charter v0 (18 Jul) → D11 R4 (27 Sep) → D28 no transformer comparisons (owner direction 3 Oct, recorded 13 Oct) → D41 donor exception (19 Oct) → matched-transformer benchmark run anyway (22–28 Nov, under the "BLOCKERS" work) → product path killed (22 Nov) while D90 admitted Qwen3 in the Studio (22 Nov) → Gemma-4 QAT conversion in R4 (8–11 Dec) → R4 native (11 Dec). No CPU: D24 (12 Oct, "host runs gave wrong timing/evidence") → scoped to research by D42 (19 Oct) → D84 CPU training program (1 Nov). Rust only: D27/D30 (13 Oct) → Python reference trainers again in December (Casey's `train_uor_r4_gpu.py`, Gemma QAT) → R4 native pure Rust + CUDA (11 Dec).

**Reading (INF).** Two different purposes drove the rules and were never separated: *cost* (D0 "eliminate wasted compute"; D37 "ban expensive operations"; D80 "unless the other mechanism is just ridiculously faster") and *purity* (D25 "not a geometric replacement"; D32 "we do not want floating point"; D85 "the same space … identical attention mechanisms"). Cost rules belong to serving; purity rules were applied to training, where the published matmul-free models put no such constraint. Each purity rule was reversed once its cost became visible: D32 in 5 days, the integer-multiply ban in 39, the training-side GEMM/softmax bans in 56.

<a id="timeline-s4"></a>

## 4. People and agents over time (names and roles only)

### 4.1 People
| Period | Person | Role in the record | Source |
|---|---|---|---|
| Dec 2023 → | Casey Allard | Owner, researcher, decision-maker throughout; organiser of the UOR community call from 15 May 2026 | all |
| 16 Feb 2026 → | Alex (Alexander) Flom | UOR-Foundation lead: uor-framework, F1 (𝔽₁ RH base), lexlean, prismpm, UORust, rule30; first PR to Casey's code 23 May 2026; LexLean/UOR Atlas papers Oct 2026; Hologram co-author | s2-origin; hologram-research |
| 5 Mar 2026 → | Ari | Hologram Technologies (hologram-compute LUT engine); author of "Replacing Transformer Attention with UOR Geometric Routing" (19 Jul); MVM networking work SpiralCore delivered for (Nov) | hologram-research; s2-origin; spiralcore |
| 12 May 2026 → | Maura Clark | uor-addr first commit (UOR content addressing) | s2-origin |
| 2 Jul 2026 | Adam (0DX) | "DTR <> PRISM BTC Deep Dive [W33, R4 Prime]" call | s2-origin (calendar) |
| Jul 2026 | Wil Dahn | Source of the W(3,3) geometry used in the decks and tested in #845 (22 Aug) | s2-origin; s2-aug-sep-cowork |
| 13 Sep 2026 | SpiralCore / FBS authors (external) | SpiralCore v68 and Atomic Ternary FBS r3.1 supplied as references | spiralcore |
| 9 Oct 2026 | Mark (N3mesis) | Octonion-substrate proposal (rejected: fails alternativity) | spiralcore |
| 12 Oct 2026 | (attribution session) | A session titled "Wil Dahn and John Haines attributions"; John Haines's role is not recorded in the programme sources | sessions.tsv |
| 18 Oct 2026 | outside contributor (#2657) | Proposed the D5-a / D5-b split adopted as D38 | uor-r4-archive |
| 20 Oct 2026 | Ron Brazil | Author of the Loop Kit adopted as D43–D59 | uor-r4-loop |
| 10 Nov 2026 | Oliver Beavers | Recipient of the "Research Diagnosis and Lawful Experiments" document | s2-origin |
| Nov–Dec 2026 | humuhumu33 | Hologram developer; ran the 11–13 Dec R4 kernel trial | hologram-research |

### 4.2 AI agents and tools
| Period | Agent | Role | Source |
|---|---|---|---|
| Dec 2023 → May 2026 | ChatGPT (GPT-4 in 2024; GPT-5.3 in 2026) | Calculator, co-author of 2024–25 papers, then "advisor" to the IDE executor; the 3 Mar 2026 router-birth chat | s2-origin |
| Mar 2026 | Claude Opus 4.6 in the IDE | Executor of AI-Research increments (INC-0154…0161 etc.) | s2-origin |
| Jul 2026 | Gemini / NotebookLM | Decks and videos ("R⁴ Tangent Space Router"); 28 Jul takeout | s2-origin |
| Jul 2026 → | Claude (claude.ai chats) | Audits: 31 Jul "R4 means two things"; 18 Sep framing | s2-origin |
| 19–22 Aug 2026 | Claude Cowork tasks | Autonomous issue owner for #820 S0–S4 (~60 PRs) | s2-aug-sep-cowork |
| Sep 2026 | Codex "Astra" (GPT-6) | Master session, T11 shared core, D8 Candle ladder | s2-aug-sep-cowork; uor-r4-archive |
| 17 Sep → 28 Nov 2026 | Antigravity (Gemini) | Repo handed to it 17 Sep; M1 close (antigravity-110, 26–30 Oct); Studio and D90/D91 Qwen exemption; Butterfly V4 author; handoff to Claude 29 Nov | s2-aug-sep-cowork; uor-r4-loop; s2-nov-dec |
| 18–23 Sep 2026 | DeepSeek, OpenCode, Kimi | Added to the harness | s2-aug-sep-cowork |
| Oct 2026 | DeepSeek lab | 33 PRs in 8 h (D21); peer-audits Claude; CPU training program (274 units in week of 2 Nov; last 17 Nov) | s2-sep-oct; uor-r4-loop |
| 30 Sep / 12 Oct → 12 Nov 2026 | Kimi | Stood down 30 Sep, re-joined 12 Oct as fourth lab, appointed PM replacing Codex coordination; 162 units (80 Studio) | s2-sep-oct; uor-r4-loop |
| Oct 2026 → | Claude Code (labs, loop units claude-NNN) | Ran throughout (540 loop units); Plan A; Loop Kit; one model end-to-end; M2 readers; Gate 0; Hopf-MoE port; R4 runner | s2-sep-oct … s2-nov-dec; uor-r4-loop |
| 26 Oct / 11 Nov → 2 Dec 2026 | Codex | Left 26 Oct to work on lexlean-r4; re-registered 11 Nov; 363 units (count model, M2 readers, native V4 studies, NCQ line) | uor-r4-loop; r4labs-fork |
| 10 → 14 Nov 2026 | Fable 5.2 | Handoff owner after the 9 Nov stop: "The engine is on track. The model is not." (claude-345) | s2-oct-nov |
| 29 Nov 2026 | ChatGPT (via PR) | D85 joint-capacity witness (R4L PR #245, unmerged) | r4labs-fork |
| 8 Dec 2026 → | Google AI Studio / Gemini ("Studio") | Author of all Casey-allard/R4 code (Gemma QAT, native Rust+CUDA gates); Claude runs bundles, "never patch, send logs back" | r4.md |
| 11–13 Dec 2026 | Claude Opus 5.5 / Fable 5.2 (in Hologram) | Co-authors of the Hologram R4 kernel trial commits | hologram-research |

<a id="timeline-s5"></a>

## 5. Where the timeline sources disagree

| # | Topic | Source A | Source B | Resolution used here |
|---|---|---|---|---|
| 1 | M1 close date | 26 Oct: `docs/labs/m1-close-saved-model` CLOSED_PASS on five bars (uor-r4-labs §4, §10) | 30 Oct: D83 "M1 complete", six bars incl. held-out-phrasing bar (f) from D82 (uor-r4-core-docs, uor-r4-loop) | Both kept: lab close 26 Oct, milestone declared 30 Oct after bar (f) |
| 2 | When uor-r4 became Rust | 10 Jun: PR #1 "R4 prime router", first Rust import (uor-r4-archive) | 18 Jul: "migrate to uor-r4 Rust; no-matmul/no-transformer charter" (knowledge-bases, from the claude.ai project doc 12a) | Rust import 10 Jun; charter and the migration burst (296 commits, week of 20 Jul in activity.csv) in mid-July |
| 3 | When softmax/matmul were first banned | 18 Jul charter v0 lists no softmax and no serving matmul (knowledge-bases, DC) | D0 (19 Sep) is the first written definition; the Oct float stack served a softmax read until D23 (12 Oct) | The July charter is treated as aspiration (DC); D0 / D23 / D25 as the binding rules |
| 4 | D23 date | "~Oct 11" (uor-r4-core-docs §5.1) | 12 Oct 12:17Z, #2251 (s2-sep-oct, uor-r4-archive) | 12 Oct (primary GitHub record) |
| 5 | D0 | 16–17 Sep: D0 proposed by the Claude audit ("what does no-matmul ban"), cards P1–P6 (s2-aug-sep-cowork, knowledge-bases) | 19 Sep: D0-a signed by Casey (DECISIONS-2026-10-19) | Proposed 16–17 Sep, adopted 19 Sep |
| 6 | Transformer comparisons stopped | 3 Oct, owner direction on #820 (uor-r4-gapfill, ladder-runbook) | 13 Oct, D28 (uor-r4-archive) | Direction 3 Oct, recorded as D28 13 Oct; note the 22–28 Nov matched-transformer benchmark ran despite it |
| 7 | uor-r4 founding date | 9 Jun first commits (repos.tsv, r4labs-fork) | 10 Jun PR #1 (uor-r4-archive); "Jun 9–10 prime-router webapp" (knowledge-bases) | 9 Jun founding, 10 Jun first Rust PR and UOR rebase |
| 8 | Length of the programme | "two-year developmental history" (20 Aug 2026 AI-written audit, DC) | Casey: "almost 3 years of research"; earliest dated material 19 Nov 2023 / 27 Dec 2023 | ~3 years (Nov 2023 → Dec 2026); routing-for-LLMs began only 3 Mar 2026 |
| 9 | First "R4" | 16 Feb 2026 `conjecture_r4_candidate` (ℝ⁴ ≅ ℂ² prime embedding) | 9 Jun 2026 first "R4" in a commit message; 23 May "R4 Prime Router" name; "Riemannian" reading 10 Apr | All kept as stages of one word: ℝ⁴ (Feb) → R⁴ tangent space (May) → product name (May–Jun) |
| 10 | AMR headline | "fixed geometric routing replaces learned gating (top-1, no aux loss) at 8 % PPL cost" (INC-0172 reframe, 26 Mar) | Re-audit 20 Oct: untrained gate, Hopf ≈ permuted, eff_b ≠ work; "headline unsupported" (uor-r4-archive §10) | Event table records the measured null (INC-0171) and the paper separately |
| 11 | Why the repo moved to R4-Laboratories | s2-nov-dec: "work moves ≤28 Nov", cause asked as an open question | r4labs-fork: GitHub hid the UOR-Foundation organization on 28 Nov; no PR could merge; published back 1 Dec | r4labs-fork answers s2-nov-dec's question |
| 12 | Hopf-MoE status on 8 Dec | knowledge-bases: "8 Dec charter reinterpreted; Hopf-MoE 380m main-line" | r4.md: 8 Dec 19:22 Studio brief "STOP all current work on the 300M/403M scratch Hopf-MoE model, the Rust trainer…" | Both true the same day: main line in the morning (port, PR #4632), stopped in the evening for Gemma QAT |
| 13 | Best discrete top-1 under the freeze | 463 (K16; uor-r4-core-docs) | "65 and 463 of 14,287" (uor-r4-archive) | 463 as best; 65 an earlier arm |
| 14 | Serving speed-up from D80/D81 | "six exact units made serving 11.3× faster" (s2-oct-nov) | 270 → 4,829 tok/s, ≈17.9× (uor-r4-core-docs) | Different baselines/configurations; both recorded |
| 15 | Spherical harmonics in the model | Casey 29 Sep: "the big Lie group win"; the thesis brief calls Hopf + SH "our data structure" | uor-r4 has no SH implementation; PI review 16 Nov deferred l ≥ 2; first SH memory is R4's L = 4 "harmonic_mem" (12 Dec) and the causal dyadic SH time mixer (Nov, −0.186 at n = 512) | SH entered code only in Nov–Dec 2026 |
| 16 | Static Hopf gating abandoned | May 2026 (PA-D8, month only, from a PDF) | 26 Mar INC-0171 already showed Hopf ≈ permuted; 5 Apr Hopf demoted to baseline | Placed at 20 May in the CSV with DC; the substance dates from 26 Mar–5 Apr |
| 17 | Lab activity vs commit activity | Loop units peak in the week of 2 Nov (404, DeepSeek CPU program) | uor-r4 commits peak in weeks of 2 Nov (529) and 12 Oct (487); all-repo commits peak week of 9 Nov (4,111, driven by UOR framework/Hologram repos) | Charts should plot uor-r4 separately from ecosystem repos |
| 18 | Codex presence | s2-aug-sep-cowork: Codex "Astra" master session 12–14 Sep | uor-r4-loop: Codex absent from loop until 14 Nov (left 26 Oct, re-registered 11 Nov) | Both: Codex worked pre-loop (Sep), left the loop 26 Oct, returned 11 Nov |

<a id="timeline-s6"></a>

## 6. Figure specifications for the thesis

### F-T1. Swimlane timeline (1 Dec 2023 → 12 Dec 2026)
- Data: `timeline.csv` (date, era, lane, event, model_line, decision). Eras E0–E17 as background bands (alternating light fills), labelled at the top.
- X axis: time, **broken scale**: Dec 2023–Feb 2026 compressed to ~20 % of width (sparse, E0–E2), Mar–Aug 2026 ~30 %, Sep–Dec 2026 ~50 % (density: 94 of 145 events fall on or after 1 Aug 2026). Mark the break with a zig-zag.
- Lanes (top to bottom, grouped): *Foundations* — math, formal; *Routing* — route, prime; *Model lines* — table, stack, discrete, read, butterfly, ternary, r4native; *Product* — studio; *Ecosystem* — uor, people; *Rules* — gov.
- Marks: a dot per event, coloured by lane; bars for each model line's active span (from the era table and the loop's "longest-running lines" table: e.g. table E6, stack E9–E13, discrete E10–E12, read E9–E15, butterfly 15 Nov–7 Dec, ternary 7–11 Dec, r4native 11–12 Dec); outcome glyph at bar end (✕ falsified / ◐ partial / ● passed own bar). Decision ids annotated on the gov lane as vertical ticks, with D23/D25/D32/D37/D80/D85/D94/D97 labelled.
- Callouts (≤8): 3 Mar router birth; 26 Mar Hopf ≈ permuted; 9 Apr trivial carrier; 22 Aug "limiter is the representation"; 12–13 Oct rule freeze; 30 Oct M1; 9 Nov 0/256 stop; 7 Dec D97.

### F-T2. Commits per week
- Data: `activity.csv` (week, repo, group, commits, commits_unique). Use `commits_unique` (mirror repos R4-Laboratories/uor-r4, R4-Laboratories/uor-r4-fork-20261128 and Casey-allard/uor-r4 count only commits absent from UOR-Foundation/uor-r4). Exclude open-telemetry (metadata only; already excluded) and show tinylabscom/mvm only as a faint ecosystem series.
- Panel A (stacked bars, Mar–Dec 2026): Casey's lineage repos — AI-Research, angular-routing, prime-router, Prime-Analysis, uor-r4 (UOR-F), R4-Laboratories/uor-r4 unique, lexlean-r4, R4, shannon, SpiralCore.
- Panel B (line, same x): UOR ecosystem total (uor-framework, uor-addr, uor-matmul, lexlean, prismpm, UORust, prism-devrel, foundry, f1, Hologram, hologram-compute, afflom/*).
- Overlay: era bands; vertical lines at D23/D25 (12 Oct), D42 (19 Oct), 9 Nov stop, D94 (30 Nov), D97 (7 Dec).
- Expected shape (from the data): uor-r4 burst week of 20 Jul (296), quiet Aug–Sep (51–231/week), peaks weeks of 12 Oct (487), 2 Nov (529), 30 Nov (507); all-repo peak week of 9 Nov (4,111). Note the June–mid-July gap in uor-r4 (36 commits in the week of 8 Jun, then 0 until the week of 13 Jul).
- Optional Panel C: loop units per lab per week (uor-r4-loop statistics table: claude/codex/deepseek/kimi/antigravity/ncq, weeks of 19 Oct → 7 Dec).

### F-T3. Rules over time
- Data: §3.1 matrix. Rows = rules (softmax S, softmax T, dense matmul S, matmul/GEMM T, float S, float T, int multiply/divide S, bounded int dots S, transformer, CPU, Python). X = time, 1 Jul → 12 Dec 2026, linear.
- Encoding: a horizontal band per rule, filled red (banned), amber (limited/exempted), green (allowed), grey (no rule). Change points labelled with the decision id; hover/footnote gives the quoted reason.
- Highlight the "training-side ban window" 12 Oct → 7 Dec as a hatched region spanning the T rows, annotated "56 days; reversed by D97: 'I feel like this is giving up'".
- Small multiples beneath: one sparkline per rule showing number of reversals (softmax T 1, matmul T 1, float T 4, int multiply 1, bounded dots 1).

### F-T4. Model lines family tree
- Nodes = model lines/mechanism families; edges = "descends from / reuses idea of" (solid = code or artefact reused, dashed = idea only). Node colour = outcome (falsified / partial / passed own bar / running); node size ∝ number of events or loop units.
- Proposed tree (left = older):
  - Golden Harmonics (E0) ⇢ prime-as-angle / M-CPPV (E1) ⇢ R4 spinning top ℝ⁴ (E2) ⇢ (name) R4 router.
  - ψ/zeta Hilbert phase (E2) ⇢ zeta-phase prime word vectors (E5) → prime-zeta codebook (E10, lost to random nulls) → prime-product pair rows (E12).
  - Hyperbolic router (E3) → Hopf-base sector router + fibre α (E3) → fixed Hopf MoE gate / AMR (E3, null) ⇢ Hopf sector transport #303/#306 (E6, dead) ⇢ Hopf kept-fibre telemetry (E11, never tested) ⇢ Hopf-MoE golden-hash bias (E16) ⇢ R4 S³ rotor + Hopf projection (E17).
  - 6k±1 Casey sieve (E1) ⇢ prime transport (E4, trivial carrier) ⇢ Hex-Hive (E5) → prime router S³ session state (E5) → UorR4Router (E6).
  - Teacher → T1/TLA/R4G1 tables (E6) ⇢ skip-mix RF-31 (E6) ⇢ count tables / written-state count model (E13) → context rows / TRUNK-SPEC (E15).
  - 2I S³ path attention #969 (E7) ⇢ R4-softmax transformer #1017 (E7, only prose) ⇢ T9/T11 native (E8) → Candle D8 geometric stack (E9) → quaternion/icosian weights + QAT (E9) → FBS float trunk (E11–E12) → one-model in-space trunk (E12) → matched-transformer benchmark (E13).
  - SpiralCore/FBS (E8 supplied) → SpiralCore BFS+FBS projection (E10) → integer FBS discrete learning → M1 19-table trunk UORLUT01 (E11, passed) → D85 native Q31 (E12) → LexLean-r4 port (parallel).
  - D11 integer serving (E9) → UORLUT01 serving (E11) → Studio parity engines (E14) → R4 `.uor-lut` (E17).
  - Reads: softmax read (E9) → starling (E9–E10) → Flock / Relation / Hamming (E12) → M2 readers A/C (E13, dropped) → KV read / pointer copy, Gate 0 (E14) → Path A integer sparsemax (E14) → R4 integer associative memory with delta rule (E17).
  - Butterfly V4 (antigravity, E13–E14) ⇢ R4 S³ rotor (E17).
  - Ternary: ternary/XOR assessment (E10) → dense ternary core 44M (E13) → D97 MatMul-free LM (E15) → Hopf-MoE ternary (E16) → Qwen3.6 / Gemma-4 conversions (E16) → R4 ternary bit-plane popcount (E17).
  - External: Qwen3 Holo UORR4V13 (lexlean-r4, E13) → D90 Studio exemption → Hologram engine (12 Dec).
- Layout: time on x (era columns), families as horizontal tracks so that the tree reads as a swimlane-aligned phylogeny; label each terminal node with its decisive number (e.g. "Hopf 164.54 ≈ permuted 164.41", "M1 7,002 vs 6,300", "0/256", "2.412 vs 2.769 BPB").

<a id="timeline-s7"></a>

## 7. Coverage and open questions

**Coverage.** Read fully: the five Stage 2 period summaries; the decision/pivot sections of all 14 Stage 1 files named in the brief; uor-r4-labs §2 and keyword-sampled §10 (360 rows; K16, icosian, starling, M1, BLOCKERS rows read); uor-r4-loop statistics and §5; r4 §4a/§5. Per-session notes in `stage2/sessions/` were used through the period summaries that cite them, not re-read individually. `uor-r4-loop-tasks.tsv` (847 KB) was used through the loop statistics computed in stage1/uor-r4-loop.md, not re-scripted. Git: all 38 bare clones scanned with `git log --all` (author dates; open-telemetry excluded as metadata-only). No tool failures.

**Limits.** Events Jan–May 2026 rest on one agent's sampling of the ChatGPT archive (catalogue incomplete); June–mid-July 2026 is thin (no sessions; uor-r4 nearly idle by commits); September sessions were read partially by Stage 2. Owner words after 9 Oct are often recovered from decision records because agents post as the shared `Casey-allard` login.

**Open questions for Casey.**
1. Was the 18 Jul "charter v0" a written document (where?), or is it the claude.ai project's summary of intentions? It decides whether no-softmax dates from July or from D23.
2. Do you see 12 Oct → 7 Dec as a cost decision that overshot or as a purity decision that was later rationalised? The thesis currently presents both purposes (§3 Reading).
3. What happened in uor-r4 between 17 Jun and 13 Jul (no commits)? Was work on Drive / NotebookLM decks, or elsewhere?
4. Should the thesis treat the M1 close as 26 Oct (lab) or 30 Oct (D83)?
5. Is Hopf-MoE (8 Dec) still a candidate line after the Studio brief that stopped it the same evening, or is it superseded by the R4 native line?
6. Which model line do you consider the "R4 studio weights we go with": R4 native v17/v19, the Gemma-4 QAT upload, or none yet?
