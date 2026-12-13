# R4 and the UOR programme: a research thesis

**In brief.** Three years of work produced the engineering half of the goal several times over (bit-exact integer serving at 1k–77k tokens/s on one CPU core) and never produced the language half: no native model in the record answers a question it was not trained on verbatim. The record says why, and the reason is not a missing geometric object. Exact addresses work whenever they are given; no model learned to form one, because every hard selector the rules allowed has zero gradient at the decision. Fixed geometry used as a router never beat a random partition, while the same geometry used as a weight code matched a dense model. The experiments that would settle the rest are small, specified, and unrun.

## Abstract

R4 should be built as a router of addresses with a learned model doing the language, and the geometry belongs in its weight code and arithmetic, not in fixed routing; the central open problem is *address formation*. This thesis audits the UOR / R4 programme from its first spherical-harmonics question in December 2023 to the clean `Casey-allard/R4` repository training on 12 December 2026: 18 eras, 29 model lines, 166 canonical mechanisms and 179 reconciled results. Primes and UOR κ-labels give exact identities with an algebra (gcd as shared content, divisibility as containment), and given addresses worked as lookups (7 of 11 given-address reads passed a fair test); no learned address ever passed. Reads learned to *copy* a told fact (59/64) but never to *choose* between two (best sealed panel 51/128 against a bar of 52), as the zero-gradient theorem for sharp sparse selectors predicts. Hopf-sector routing tied its permuted control (164.54 vs 164.41 perplexity); a gain × icosian code on $S^3 = SU(2)$ reached dense quality at about 5 bits per weight (1.5148 vs 1.5136 bits/byte) and was dropped for a rule, not a result. Of 64 classified failures, 33 were instrument or process failures. The best natively trained integer model, R4 v18.1, reaches 2.160 bits/byte against a bigram's 3.117 and still cannot answer a question. The cheapest decisive experiments — the kept-fibre Hopf test, a shuffled-$S^3$ control, a trained rotor and a Kneser–Ney baseline for R4 — each need one configuration.

[[fig:intro-01]]

## How to read this thesis

Each chapter opens with an *In brief* paragraph that states its conclusion, and ends with *Key takeaways* and *Open questions for Casey*. Citations in square brackets link to the appendices: mechanism ids such as [L-READ-21] to the [mechanism ledger](ledger.md), [R-099] to the [results table](results.md), [contradiction C-15] to the [contradictions register](contradictions.md) and [timeline #132] to the [master timeline](timeline.md). Figures are numbered by chapter letter: O origins, U UOR, X router, H Hopf, R read, M models, P process, D diagnosis, I this introduction.

**Origins and the arc of the programme** answers *what happened, in what order, and why each era ended*. It walks the eighteen eras E0–E17 from Golden Harmonics (Nov 2023) through the March 2026 Hopf router, the uor-r4 phases and the rule freeze to the clean R4 repository, with the people and agents involved, the rule chain and the model family tree. Its reading of the arc is that three ideas survived every era (structure at discrete phase shifts where a group acts; primes as exact identities; integer, bit-exact serving) and that the bottleneck each time was data, objective and address formation.

**The UOR ecosystem, from first principles, and R4's place in it** answers *what UOR gives R4 and what it does not*. It builds the ecosystem from its two working ideas, the naming convention $\kappa = H(\mathrm{canon}_F(x))$ and a proof discipline of honesty levels and kernel-checked claims, then takes each layer in turn against the code. Verdict: naming and proof transfer; arithmetic, routing, weight identity and distribution were each adopted and then dropped, frozen or left unwired, and `Casey-allard/R4` has no UOR crate dependency [L-ECOSYSTEM-05; L-ECOSYSTEM-04].

**R4 is a prime router: what the router routes** answers *what "prime router" means*. It separates six meanings into two claims: primes as exact identities with an algebra (true, and it works whenever the address is supplied) and fixed structure as a router of computation or meaning (no better than a matched random partition in every controlled test). R4 is reconciled as a router of addresses — requests to engines, keys to exact memory, names to verified objects — with a learned model doing the language [L-ROUTING-13; L-ROUTING-26].

**Hopf, spherical harmonics and the $S^3$ data structure** answers *in what precise sense Hopf and spherical harmonics are "our data structure", and how that enables nanoquantization*. The strongest correct form is a group code: 4-blocks stored as gain × unit quaternion, the quaternion coded as one of the 120 icosians of the 600-cell, so that inner products become gains times a nine-entry class table and learning that table is learning a band-limited harmonic filter on $SU(2)$. As a weight code it reached dense quality; the decisive attention and Hopf-fibre tests were never run, and R4 uses none of it yet [L-GEOMETRY-19; L-GEOMETRY-20].

**The read problem** answers *why no model learned to answer from context*. It writes each of some thirty read mechanisms as a state, an update and a read-out, proves that every attention weight the charter allowed after 12 October has zero score gradient once the read is sharp (READ-MATH Prop 5.1), and shows the measured consequence: copying learned, choosing never [L-READ-21; L-READ-18].

**Every model line, end to end** answers *which model came closest and what stopped each one*. Each of the 29 lines gets a card with size, data, training, serving path and speed, parity, best number against its baseline, and the reason it ended; the best-quality chat the Studio ever served was a 4-bit recompile of Qwen3, and the best native line is R4 v18.1 [L-MODELS-17; L-MODELS-28].

**How the research was run** answers *whether the evidence could be trusted, and which practices to keep*. It reconstructs the decision records (D0–D97), the rule chain, milestones, gates, the agent loop (1,688 units), the sealed blind panels and the instrument defects, and finds that a handful of controls overturned weeks of reported progress each time they ran [L-PROCESS-02; L-PROCESS-12; L-PROCESS-10; L-PROCESS-21].

**Diagnosis — where everything went wrong** answers Casey's question directly. It classifies 64 failures, traces them to recurring root causes, lists what held up under controls, maps the ten decisive experiments that were never run (G1–G10), and derives ten design constraints any candidate model must satisfy.

The **appendices** hold the evidence base: the [mechanism ledger](ledger.md) (all 192 theme entries, 166 canonical, with full entries), the [results table](results.md) by era, the [contradictions register](contradictions.md) (96, 10 open), the [glossary](glossary.md) with its name-collision table, the [34 ranked questions](questions.md), the [master timeline](timeline.md) (145 dated events) and the [sources and coverage](sources.md) page.

## The programme in one page

**What R4 is meant to be.** R4 is the product end of the programme: a language model with no transformer, softmax or matrix multiply at serving time, served from integer tables in the browser and on a single CPU core, inside a Studio, and acting as a *prime router* for the UOR network as well as a speaker of language. The owner's stated plan is that the R4 Studio and the weights finally chosen become the canonical product, and that `Casey-allard/R4` and `Casey-allard/lexlean-r4` are later merged back into `UOR-Foundation/uor-r4`. What the record supports for the router role is narrower and solid: R4 routes *addresses* — a request to an engine, a key to an exact memory, a name to a verified object — and the open problem between that layer and language is a model that emits the right key [L-ROUTING-26; L-ROUTING-33].

**The three-year arc in five sentences.** From December 2023 to February 2026 the work was mathematics: spherical harmonics as physics, then primes seen through that lens with zeta zeros as referee, until the February 2026 nulls; "R4" first appears as $\mathbb{R}^4 \cong \mathbb{C}^2$ in that prime work [L-ROUTING-34]. In March 2026 the question turned to language models — Hopf-base sector routing, a $K^{0.572}$ occupancy law, then prime-wheel transport and a prime-router demo — and UOR joined in May [L-ROUTING-02; L-ROUTING-08]. From June the uor-r4 repository first compiled a teacher into integer tables and then trained a geometric stack served without multipliers, reaching bit-exact integer serving and the icosian weight code by mid-October [L-MODELS-12; L-GEOMETRY-19]. From 12 October bans on softmax, matrix multiply and float training, a loop of fresh agent sessions and milestone bars (M1, M2) drove six weeks of discrete and one-model lines, until the owner's readings of served replies, sealed panels and TRUNK-SPEC (6 Dec) showed no read had learned, and D97 (7 Dec) returned training to float with a softmax-family signal [L-PROCESS-03; L-PROCESS-12; L-READ-21]. On 11–12 December the clean `Casey-allard/R4` repository produced the best natively trained integer model on record, and it still cannot answer a question [L-MODELS-28].

**Main verdicts.**

| question | verdict | evidence |
|---|---|---|
| Address: can primes or geometry route? | Primes and κ-labels give exact identities and set algebra, and given-address lookups worked (7 of 11 given-address reads passed); fixed geometric partitions never beat a matched random one; no model learned to form an address | [L-ROUTING-13]; [L-ROUTING-08]; [L-READ-21]; Figure D 02 |
| Read: can a model choose from context? | Copying learned (59/64 novel facts); choosing never (best sealed 51/128, bar 52). Hard selectors have zero score gradient at a sharp pick; the softmax ban came two days after that cost was measured | [L-READ-18]; [L-READ-21]; [L-READ-09] |
| Geometry: is Hopf / $S^3$ the data structure? | As a weight code, yes: two icosians plus a 2-bit mantissa matched dense (1.5148 vs 1.5136 bits/byte, about 5 bits per weight). As a fixed router, no. R4's rotor is untrained, its quantization is ternary with no geometry | [L-GEOMETRY-19]; [L-GEOMETRY-08]; [L-GEOMETRY-30] |
| Serving: can it run integer and fast? | Solved repeatedly: D11 matched float to about 1e-6, M1 served at 10.6–11.0k tokens/s on an Apple M1, every R4 gate from Gate 1 v2 onward was bit-exact across GPU, x86 and ARM | [L-MODELS-12]; [L-MODELS-13]; [L-PROCESS-07] |
| Evidence: could the tests fail? | 33 of 64 failures were instrument or process; status files passed what the bars failed; baselines drifted weaker until a bigram was the bar | [L-PROCESS-21]; [contradiction C-15]; [L-MODELS-23]; [L-MODELS-28] |
| UOR: what does it give R4? | A naming convention and a proof discipline; integer serving is the precondition for content-addressed outputs; the cheapest real adoption is a uor-addr 0.4 identity for R4's weights | [L-ECOSYSTEM-05]; [L-ECOSYSTEM-07] |

**The most promising untested experiments** (diagnosis §5, G1–G10):

1. **Kept-fibre Hopf test** (#2825, pre-registered 25 Oct): five equal-byte arms over the icosian Hopf map; does the fibre phase carry information a plain code does not? [L-GEOMETRY-07]
2. **600-cell class-table attention**: score $= \sum_b \lVert q_b\rVert\,\lVert k_b\rVert\,T[\mathrm{class}(\hat q_b^{-1}\hat k_b)]$ over the nine classes of 2I, starting by snapping a trained softmax model's query and key blocks to the 600-cell — the concrete Hopf/$S^3$ → QAT bridge for attention [L-GEOMETRY-20; L-READ-27].
3. **Trained, renormalised rotor in R4**, against frozen and permuted rotors, and the **shuffled-$S^3$ control** for the Hopf-MoE router bias [L-MODELS-28; L-ROUTING-29].
4. **A margin loss on read scores with negatives** (or a distilled softmax teacher) — the written exit from the zero-gradient trap [L-READ-21].
5. **An icosian-pair served kernel** measured in tokens/s and joules per token against ternary and INT4 [L-GEOMETRY-19].
6. **Modified Kneser–Ney at equal tokens as R4's baseline**, with a parameter-matched small transformer as a permanent measuring stick [L-MODELS-23].

## Method and evidence classes

The audit ran in stages, each written by agents to files a later stage could check. **Stage 0** inventoried every source: 39 Git repositories with full history, 37,234 documentation files, 5,179 external references, 87 agent sessions (Claude Code, Cowork and channel sessions), the ChatGPT chat-export archive (2023–26, 452 titles catalogued) and the older claude.ai `uor-r4` project (25 knowledge files, 3 chats), plus Hugging Face, Zenodo, published pages, Google Drive and Calendar listings. **Stage 1** read the repositories and the claude.ai project in 18 slice files and wrote one mechanism entry per distinct mechanism, technique, model line, data format, training method, gate or infrastructure component, abandoned and never-run ones included. **Stage 2** built the master timeline (145 dated events, 81 per-session notes). **Stage 3** merged the Stage 1 entries into six theme ledgers (192 entries, 166 canonical mechanisms), re-opened load-bearing numbers in the checkouts, and produced the results table (179 rows), the contradictions register (96), the glossary and the 34 ranked questions. **Stage 4** wrote concept chapters with extracted figure data, and **Stage 5** this site. The [sources and coverage](sources.md) appendix gives, for every slice, what was read fully, skimmed, sampled or not read, and why.

Every number in the thesis carries an evidence class:

- **VERIFIED-CODE** — read in the source at a stated commit (`<repo>@<commit> <path>:<line>`).
- **VERIFIED-LOG** — printed by a trainer, server or test and preserved as a run record (a JSON, log, REPORT or receipt).
- **DOC-CLAIM** — a project document's own statement, not re-run or re-read against code or logs.
- **RECHECKED** — re-opened in the checkout by a Stage 3 or Stage 4 auditor: RECHECKED-OK where it held, RECHECKED-DIFFERS where it did not (the register records which value is right).
- **INF** marks an inference by the audit; everything else is a cited claim.

Where sources disagree, the primary record (run JSON, commit date, decision row) wins over a summary, and both values are kept in the [contradictions register](contradictions.md).

**Scope and status.** This is a read-only audit as of 12–13 December 2026. Repositories were read at fixed heads (`Casey-allard/R4` @7252cc3, `UOR-Foundation/uor-r4` @55cbc3b24, `Casey-allard/lexlean-r4` @fee82f8a, the others as listed in the sources appendix); nothing was pushed, posted, messaged or changed, and no project code was run — only the auditors' own scripts, which re-implement formulas without importing project code. Training that was running on 12 December (R4 Gate 2E v19, the Hopf-MoE) is reported at its last logged step. By the owner's account Google Drive, the local hard drive and the wick machine hold mostly scratch material; Drive was listed and sampled, the local drive and wick were not read beyond what sessions and repositories record.

## Key takeaways

- The engineering goal (integer, bit-exact, fast serving) was met repeatedly; the language goal was never met by a native model.
- Given addresses worked as lookups; learned addresses never passed a fair test. Address formation is the central open problem, and "prime router" is best read as a router of addresses.
- Hard selectors cannot learn a read (zero gradient at the decision); the record shows copying learned and choosing never.
- Hopf / $S^3$ structure earned its place as a weight code (icosian pairs at dense quality), not as a fixed router; the tests that would decide its role in attention and in R4 were specified and never run.
- Half the failures were in the instruments and the process; a few honest controls carried the truth.

## Open questions for Casey

The full ranked list is in the [questions appendix](questions.md); the three the thesis depends on most:

1. What does "R4 is a prime router" mean for the product: exact identities and composition for memory and objects, routing compute per token by geometry, or both? [Q-01]
2. Which model and weights are "the R4 Studio weights we go with", and what exactly merges back into uor-r4? [Q-03]
3. Was R4's `w_rotor` meant to learn, and will the kept-fibre test and the shuffled-$S^3$ control run before the merge? [Q-04]
