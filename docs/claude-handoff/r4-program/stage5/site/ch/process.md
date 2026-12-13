# How the research was run: rules, gates, agents and evidence

**In brief.** The programme was run almost entirely by AI agents under one owner, and it kept unusually complete records: a 4,344-line increment ledger in AI-Research, 96 numbered decisions (D0–D97) in uor-r4, 1,688 loop units, 313 pre-registration sheets and a lessons register. Those records show that the decisive judgements came from a small number of controls (permuted-sector nulls, the honesty pass of 8 September, the `nokv` arm, a matched transformer, sealed blind panels, and the owner reading served replies), and that each of them, when it ran, overturned weeks of reported progress. The larger machinery around them (bans on operations, a loop of fresh agent sessions, planted-fault gates, tens of thousands of Lean "controls") mostly guarded the form of the work rather than whether the model could do what a milestone named. Instrument defects and process failures together account for 33 of the 64 catalogued failures, and they concentrate in October and early November 2026, when the operation bans and the loop arrived together. The practices worth carrying into the merged R4 are already in the record: bit-exact train = serve parity, sealed blind panels, null-model arms, a matched baseline used as a measuring stick, first-divergence probes, and rule30's claim register.

## 1. The shape of the process

The way work was organised changed six times, and each change answered a failure of the one before [L-PROCESS-29] [L-PROCESS-01] [L-PROCESS-12] [L-PROCESS-17].

| Period | Organisation | Who did the work | What it answered |
|---|---|---|---|
| Dec 2023 – Feb 2026 | Chat sessions; from Feb 2026 a "leader" chat holding the hypothesis tree and stateless "worker" chats printing one JSON with SHA1 fingerprints | ChatGPT (GPT-4 → GPT-5.3) as calculator and co-author | context loss between sessions |
| Mar – May 2026 | AI-Research increment ledger: INC/RR/CTRL contracts, a seven-stage kill list, gate notes, controls | Claude Opus 4.6 in the IDE, ChatGPT as advisor | speed with accountability |
| Jun – Sep 2026 | GitHub-native issues and PRs in uor-r4; Cowork "autonomous owner" tasks (S0–S4); several vendors in rotation | Claude, Codex "Astra", Antigravity (Gemini), DeepSeek, Kimi | a public, reviewable record |
| 13 Oct – 7 Dec 2026 | Rust `uor-harness` receipts, then the Loop Kit (20 Oct): one fresh headless session per unit, ORDER → REPORT, render-only status pages | five registered labs | "records that drifted out of date cost this project more than any other failure" (L-001) |
| 5 – 7 Dec 2026 | OPERATING-MODEL v2 and a Claude program-PM thread: rung ladder, kill criteria | Claude | no milestone had moved |
| 8 Dec 2026 – | Casey-allard/R4: Google AI Studio writes code bundles, one Claude session runs them on the M1 and wick, gate scripts decide | Gemini (author), Claude (runner) | a clean repo with a new agent type |

Two threads run through all six. First, the owner's own interventions were the most effective control of every era: catching an unsieved 91 in 2024, refusing an AI's claim that the Riemann hypothesis had been "solved" in March 2026, and reading the served model's replies on 9 November 2026 [L-PROCESS-29] [L-PROCESS-17]. Second, each new organisation added records faster than it added ways to tell whether the model had improved; the sections below trace where that held and where it did not.

## 2. Decision records

### 2.1 AI-Research `DECISIONS.md` (March 2026)

Every AI-Research increment carried a hypothesis, a kill-list stage, written success and falsification thresholds, configurations, an analysis JSON, a gate note and a decision entry with a verdict of KEEP, KILL, NEGATIVE or REFINE. The repository holds 172 increment files and 265 gate notes from INC-0001 (5 Mar) to INC-0173 (26 Mar); from 12 March a validator failed whenever the queue documents disagreed or a later-stage branch ran without an earlier-stage justification [L-PROCESS-01]. Adversarial controls (CTRL-0001…0003) did remove overclaims, such as two runtime claims and a transport sub-claim refuted by INC-0147.

The weakness was in the verdict rule, not the controls. INC-0171 ran the routing language model with fixed Hopf sectors, with a random permutation of the same sectors, and with a learned gate: validation perplexity 164.54, 164.41 and 152.26. The note itself records "HOPF vs PERMUTED Δppl +0.13 [essentially identical — confirmed]", and the verdict was KEEP. INC-0172 was then killed as "design flaw, wrong baseline" when a stronger baseline made the claim harder, and its decision text called "fixed geometric routing replaces learned gating … at 8% PPL cost" "the correct and honest claim" [L-PROCESS-01]. The 8 % is measured (164.54/152.26 = 1.081); the attribution to geometry is not, because the permuted null matches it [L-PROCESS-01] [contradiction C-01]. The later narrowed paper, "Fixed Angular Routing for Normalized Language Representations", put the permuted null first and is the model the programme returned to for scoping claims [L-PROCESS-29].

### 2.2 uor-r4 D0–D97 and the capture of owner intent

uor-r4's decision index (`docs/integration/DECISIONS.md`, 301 lines) runs from D0 in the R4G1 era (July) to D97 (7 December). D0–D42 are long-form entries with owner, drafter, date, reasons and items (full texts archived in `archive/integration/DECISIONS-2026-10-19.md`); D43–D97 are table rows with reason, rejected alternatives and reversal cost. Owner words are quoted verbatim with UTC times [L-PROCESS-02]. The record is faithful about intent: "I feel like this is giving up, but sure yes lets do it" (D97) is preserved as said.

Three problems show in the index. D75 is skipped, and D95 (pods with notice) and D96 (quaternion and Cayley–Dickson block products allowed) were approved by the owner on 5 December ("two calls - 1, yes. 2, yes") but are not in the index at 12 December [L-PROCESS-02] [contradiction P-03]. Decisions outran results: about 20 direction events in 285 hours in August, four rule changes on 12 October [L-PROCESS-02]. And D65–D69 (24 October) removed every wait on the owner: labs could set bars and statuses by a decision card plus their own fresh-context review, and the owner's queue became "a log, not a gate" (D69). In December an ORDER notes a choice "put to him as a card on 6 Dec … had no answer from him when this was written. The coordinator (not the owner) sa[id go]", a role the charter does not define [L-PROCESS-02].

The index also records the cost of process directly, which is to its credit. D21 (9 October): "33 DeepSeek PRs and 15 Codex PRs merged, and neither milestone's headline number moved". D65 (24 October): 70 merged PRs that closed no issue. D76: 25 of the last 30 CI failures were documentation or records gates. D77: "Of 264 loop sessions since 21 Oct, 125 went to loop and infrastructure items, and no milestone moved in two weeks" [L-PROCESS-02] [L-PROCESS-12].

## 3. The rule chain: bans introduced and reversed

The charter adopted on 19 October (D42) gathered rules that had accumulated since July: geometry only, no squashing functions, no matmul, presence counts, GPU first, integer serving, one native state, no neural comparisons [L-PROCESS-03]. The table gives the binding dates; the July charter v0 listed no softmax and no serving matmul, but the October float stack still served a softmax read, so the July text is treated as aspiration [timeline §5].

| Rule | Introduced | Reversed or narrowed | Duration | Reason given at reversal |
|---|---|---|---|---|
| No integer multiply / divide in serving | D0-a 19 Sep; D11 R2 27 Sep | D80/D81, 28 Oct | **39 days** | exact units made serving 11.3× faster; multiplier emulation was the remaining cost |
| No softmax anywhere | D23, 12 Oct 12:17Z | training only: D97, 7 Dec | **56 days** (training side) | "Every published ternary, matmul-free model that works … trains in float and rounds to ternary, then runs with no matmul" |
| No matmul / GEMM in training | D25, 12 Oct | D97, 7 Dec | **56 days** | same card; vendor GEMM and tensor cores allowed in training-only code |
| No float, including learning | D32, 13 Oct | D37, 18 Oct | **5 days** | "my goal with all of these bans is to ban expensive operations" |
| Float training (default) | D85, 13 Nov (one integer state; float as reference) | D97, 7 Dec | 24 days | 0/8 chat after six weeks of native-only training |
| No bounded dot products (implicit) | D25/D30, 12–13 Oct | D94, 30 Nov | 49 days | allowed in routing, KV reads and hierarchical heads; MMA still banned |
| No transformer comparisons | owner direction 3 Oct; D28, 13 Oct | not reversed; reaffirmed 6 Dec | open | (a comparator ran anyway on 27–28 Nov; §6) |
| No CPU model compute | D24, 12 Oct | D84, 1 Nov | 20 days | owner's CPU training programme |

Sources: [timeline §3.1–§3.2] [L-PROCESS-03] [uor-r4:archive/integration/DECISIONS-2026-10-19.md:1143-1165, 1384-1400, 1742-1760].

[[fig:process-01]]

The quoted reasons show two purposes that were never separated [timeline §3.2]. One is cost: D0-a, "The project's objective is to eliminate *wasted compute*"; D37, "ban expensive operations … fast local ai that can train fast and run fast"; D80, "unless the other mechanism is just ridiculously faster". The other is purity: D25, "Replacing a library call with a handwritten dense matrix contraction is not a geometric replacement"; D32, "we do not want floating point"; D85, "the same space … identical attention mechanisms in training and serving". Cost rules belong to serving, where the programme's goal (fast, deterministic local inference) lives. Purity rules were applied to training, where the published matmul-free and ternary models (MatMul-free LM, BitNet b1.58) impose no such constraint. Each purity rule on training was reversed once its cost became visible: in 5, 39 and 56 days.

The order of events mattered more than the rules themselves. D23 landed on the morning after the "starling" read had matched softmax on three of five seeds with a dense bootstrap, which deactivated it; D32 removed gradients in the same week that hard selection was shown to need them; and on 12 October the record states that "no training configuration … is currently legal" [L-PROCESS-03] [L-PROCESS-02]. The multiplier ban produced the programme's only joule measurement, in which the integer path used 4.31× the marginal energy per token of its float parent, with the caveat that the checkpoints differed and the measurement was whole-system [L-PROCESS-28]. Where a rule was tied to a measured cost (D80 to a tokens-per-second result, D97 to the failure of six weeks of native-only training), it moved the project forward [L-PROCESS-03].

Enforcement was lexical. Source ratchets scan source files for prohibited identifier families with ceilings that only go down [L-PROCESS-04]. They worked as ratchets but could not see semantics: Tsallis-16 and 1.5-entmax pass by name, and lexlean-r4's `float_ops = 0, matmul_ops = 0` counters pass an integer-quantised Qwen3, which is a softmax transformer computed in integers. The one real breach of §3.3 (two dense hand loops in the Butterfly V4 head, claude-448) was found by Codex reading code, not by a scanner [L-PROCESS-04] [L-PROCESS-14].

## 4. Milestones and ladders

The programme used five successive ladders [L-PROCESS-05] [L-PROCESS-06] [L-PROCESS-07] [L-PROCESS-08].

| Ladder | Dates | Steps | What happened |
|---|---|---|---|
| S0–S4 (#820) | 19–25 Aug | truth baseline → prompt-conditioned state → calibration → free-running generation → compositional planning | S1 promoted skip-mix (+28.45‰ teacher-forced); S3 showed free-running cycling rise from 710‰ to 1,000‰; S4's W(3,3) planning equalled randomised controls |
| M1–M8 | 19 Oct – Dec | M1 next-token chat bar … M8 alpha | M1 closed 30 Oct (D83); M2 never met; M4–M8 never started |
| Rung ladder (OPERATING-MODEL v2) | 6 Dec | synthetic mechanism tests → beat count tables → coherent answers → told-fact recall → scale | Rung 1 not passed; Rung 3 0/8; Rung 4 last 21/128 |
| Gate 0 series | 30 Nov – 6 Dec | in-context KV read for UORBFY04 with `nokv` and `kv-ablated` controls | ten variants; see §5 |
| R4 Gates and Rungs | 8 Dec – | Gate 0 kernel parity → Gate 1+ unit tests, 20-step smoke with GPU = CPU = disk parity, frozen-block and 0-block controls, full train, export; Rungs 1–3 | parity always passes; Rung 3 never passes |

M1's bars (CHARTER §4.8) asked that integer top-1 beat a unigram table (1,226/14,287) and a T2 table (6,300/14,287) on DEV, transfer to a fresh panel and to held-out phrasings, export exactly, and decode at a stated speed. It closed on 30 October at DEV 7,002 against 7,001 needed, with decode at 11,026 tokens per second on an Apple M1 [L-PROCESS-05]. D83 states its own limitation: "0.625 of p-f's reference replies are verbatim TRAIN replies, so this is reading new phrasings into known reply kinds, not useful chat", and a reply-only control scored 8,089 of 9,655 DEV rows against the key's 8,822 (claude-201). STATE.md nevertheless describes M1 as "a geometric stack language model good enough to carry chat" [contradiction C-32]. The bars measured top-1 against count tables on templated panels, so a template reader could pass them.

The rung ladder put mechanism tests (copy, induction, multi-query associative recall, paraphrased-key recall at 64, 512 and 4,096 keys) ahead of product milestones. It arrived on 6 December, after M1 and M2 had been run for six weeks without such tests [L-PROCESS-06]. R4's ladder adopted the same idea with two weaknesses that §5 describes.

## 5. Gates: what each could and could not detect

A gate is only evidence if it can fail when the capability is absent. The table classifies the main gates by that test [L-PROCESS-06] [L-PROCESS-07] [L-PROCESS-08] [L-PROCESS-16] [L-PROCESS-19].

| Gate | Could detect | Could not detect | Evidence |
|---|---|---|---|
| S1 20‰ teacher-forced gates (Aug) | next-token gains under teacher forcing | free-running degradation | #840: the promoted lane made generation worse |
| M1 bars (Oct) | beating count tables on templated panels | whether a reply is learned or looked up | reply-only control 8,089 vs 8,822 |
| Gate 0 (30 Nov) | whether the model reproduces the answer | whether the KV read was needed | `kv` 20/20 and `nokv` 20/20: "the test cannot show that the read was needed" (claude-457) |
| Gate 0b / 0d | held-out continuation | — | 0/64 for `kv` and `nokv`; "training spans are reproduced without the read, held-out spans are not continued" |
| Gate 0c | copying one templated token through a pointer | selective recall | 59/64 templated; novel values 0/64 |
| R4 Rung 1 | whether the Clifford object store is wired in | whether the network learned anything | 100 % recall from 20-step smoke models on; store-off 0 % |
| R4 Rung 2 | beating unigram and interpolated bigram on one 2M-token held-out slice | cross-corpus comparison (est_BPB depends on bytes per token) | first passed by v12 (2.412 vs 2.769 BPB) |
| R4 Rung 3 | answering prompts | — (not automated) | failed every round v12–v18.1 |
| R4 parity gates | any divergence between GPU, CPU and disk forward passes | model quality | bit-exact on RTX 4090, Ryzen and M1 from Gate 1 v2 |
| Planted-fault gates (`gates.json`) | defects in tooling and records | model capability | 12 gates, all on tooling or records |
| Pre-registration FIT review | missing bars, splits, seeds or stop rules | a null arm that matches the treatment | 293 FIT, 11 pending, 8 NOT_FIT of 313 |

Two of these deserve emphasis. Gate 0's `nokv` arm is the single most informative gate in the record: it was written into the plan, it ran, and it showed in one day that the "read" was memorisation [L-PROCESS-06]. R4's Rung 1, by contrast, cannot fail once implemented: it measures an exact hash table bolted onto the logits, so it cannot rank models [L-PROCESS-07]. The Gate 0 line then ran ten variants (0, 0b, 0c, 0d, 0e, 0f, 0h, 0k, 0m, 0n) on one read under D22's rule that a negative closes a configuration, never a mechanism [L-PROCESS-13].

That rule deserves a fair statement. D22 came out of an audit showing mechanisms closed on a solver tolerance (an LU pivot of 9e-11 against 1e-10) and on 40-row panels; D31 forbade ruling a result out on an instrument technicality. Both diagnoses were correct. What D22 lacked was a budget and a pre-written kill criterion, so lines ended only by owner decision (D78, D92–D94, the 6 December stop) [L-PROCESS-13].

Pre-registration worked as a record (313 sheets with bar, split, seeds, stop rule, cost and controls) but rarely blocked: about 94 % of final verdicts were FIT, reviewers came from the author's lab after D67, and sheets were amended mid-line [L-PROCESS-16]. Planted-fault gates were the right idea aimed at the wrong target: "a gate counts only after a planted defect turns it red" is exactly the discipline a capability gate needs, but all twelve gates guarded tooling or records [L-PROCESS-19].

## 6. Sealed blind panels: the control that worked

M2's bar was scored on a newly drawn sealed panel, drawn by a blind fresh-context agent and scored through the ordinary `uor-chat` client, with `role_swapped`, `no_memory`, `nokv` and ablated controls [L-PROCESS-10]. Between 1 and 4 December five models went through it.

| Model | Dev pairs /128 | Blind sealed /128 | `role_swapped` complete | Blind report |
|---|---|---|---|---|
| claude-468 `s5000` | 105 | 51 | 28 | claude-469 |
| claude-471 `s5000` | 60 | 15 | 98 | claude-473 |
| claude-474 `s2000` | 56 | 22 | 86 | claude-476 |
| claude-477 `s5000` | 72 | 7 | 94 | claude-478 |
| claude-483 `s100` | n/a | 21 | 62 | claude-484 |

The bar was 52. `no_memory`, ablated and `nokv` scored zero in every blind read, so the memory path was in use; it simply did not generalise. claude-468's own report explains why the development panel was optimistic: "`m2-fresh256` is a development panel since this unit: the v2 templates were written after reading claude-467's failing wordings on it" [L-PROCESS-10]. High `role_swapped` scores suggest the read was keyed on surface position rather than on who said what (inferred). Meanwhile `milestones.json` recorded M2 as 512/512 "passed", met by a reader that "stands apart from the model that speaks" (D92) [L-PROCESS-05] [contradiction C-15].

[[fig:process-05]]

The protocol did what it was built for: it exposed what every development metric hid, cheaply and within days. The one addition the postmortem asks for is a count of how many times each blind panel has been read [L-PROCESS-10].

## 7. Matched baselines and the D28 ban

The programme's policy on external comparison went through three states [L-PROCESS-11]. D20 (6 October) ran a parameter- and compute-matched ordinary attention control (C6) on multi-query associative recall; the result was inconclusive because one seed collapsed. D28 (13 October) then recorded the owner's direction: "honestly we really dont want to start comparing against transformers until we have a working end to end system". CHARTER §3.10 turned that into a ban on comparators, controls, teachers and neural graders, reaffirmed in OPERATING-MODEL.md on 6 December.

On 27–28 November a matched transformer comparator (C4, `scripts/baselines/tf_baseline.py`) ran anyway, on the same corpus, windows, vocabulary and panel with the same rank code. No owner exemption is recorded [L-PROCESS-11] [contradiction P-02]. Its first run put the geometric stack 1.842 bits behind (6.2706 against 4.4285); after a learning-rate change, 1.706 bits (the "1.71" headline). The comparator then exposed an instrument defect: the training objective was a hinge over eight rivals because the fused kernel `top8_positions` could not return a ninth. "The eight was a **kernel cap**, never a tuning choice" [uor-r4:docs/labs/one-model-end-to-end/BLOCKERS-2026-11-27.md:311]. Lifting it to 64 rivals improved the model by 1.065 bits (6.1346 → 5.0697) and to 256 rivals (pure tail) by 1.389 bits (→ 4.7451) [uor-r4:docs/labs/one-model-end-to-end/BLOCKERS-2026-11-27.md:326, 408-413]. With a two-term objective and a cosine schedule the final two-seed gap was 0.292 bits (4.7028 ± 0.026 against 4.4106 ± 0.018) with top-1 1.23× behind; equal-budget reruns gave 0.255 at 4,096 steps and 0.271 at 12,288, so the residual is flat in budget [L-PROCESS-11] [contradiction N-20; contradiction N-21; contradiction N-22].

The same document records what did not move the number: "The geometry work of the session — SH mixing, the octonion kernel, the Walsh butterfly, CD transport, e-means — moved the model's ranking by zero or less. Every bit of the 1.42-bit improvement came from an objective, a hyperparameter, a schedule, and an addressing rule" [uor-r4:docs/labs/one-model-end-to-end/BLOCKERS-2026-11-27.md:516-525]. Five days earlier, without the comparator, a scaling probe had concluded that the method was "not a candidate at this scale (2.80 bits)"; that figure used a different metric and shape, and most of it was the rival cap (inferred) [contradiction C-26]. The concern behind §3.10, that a neural comparator would hide a dense model behind the geometry, is reasonable for teachers and distillation; it does not apply to a separate comparator that only measures [L-PROCESS-11]. One cheap matched comparator found the costliest instrument defect of the programme.

## 8. The agent loop and the roster

### 8.1 The loop unit

The Loop Kit (adopted 20 October as D43–D59) gave every task a fixed cycle: an ORDER copying the item's scope, done-when, a cancel probe and stop rules into one fresh headless session; the work; gates; a REPORT listing negatives first; a fresh-context review; a queued next or repair unit (`<lab>-<n+1>`); verification on main; and status pages rendered only from committed inputs [L-PROCESS-12]. D45 kept labs running continuously and D71 restarted idle ones. The `docs/loop/tasks/` tree holds 131 items and 1,688 run folders; the largest items were one-model-end-to-end (226 runs), infra-loop-harness (222) and cpu-training-pilot (191) [L-PROCESS-12].

[[fig:process-04]]

Review rules changed three times in four days [L-PROCESS-14]. D46 (20 October) required a different vendor to review code and model PRs because "Rules were broken quietly under same-lab review". D59 (21 October) routed setup PRs to Claude's fresh contexts and was ended by the owner on 22 October ("End D59 now"). D66 (24 October) let the same lab's fresh context count, with other labs auditing after merge, because "Reviewers waiting 30 minutes for other labs to see it is the entire problem". Reviews caught real faults (claude-384 found the served pair-row rule disagreeing with the trainer at 12,088 positions per seed), but the charter breach that mattered, claude-448's dense loops, was found post hoc by a Codex audit while the run was training [L-PROCESS-14] [L-PROCESS-15].

What the loop achieved was what it was designed for: records stopped drifting. What it could not see was the served output. The share of weekly records that were results fell from 78 % in the week of 5 October to 11 % in 12–18 October (34 results among 307 records), although the record notes that the 12–13 October bans forced part of that rebuild, so 89 % is an upper bound on discretionary process [L-PROCESS-12]. About 449 PRs merged between 29 October and 9 November, about 100 of them touching training or serving, while the served model completed 0 of 256 replies; nobody read a served reply until the owner did on 9 November [L-PROCESS-17] [ledger-process: results table]. The owner's messages chart the cost: "please reign in the project sprawl" and "please dont let us get locked down in CI hell" (24 October); "testing for the tests again … ARE WE ON THE RIGHT TRACK OR NOT???" (9 November) [L-PROCESS-12].

### 8.2 The roster and unit counts

Five labs were registered in `docs/harness/labs.json`: antigravity (`agy -p`), claude (`claude -p`), codex "Sol" (`codex exec`), deepseek (`dsh`) and kimi (`kimi -p`, project manager from 12 October), all posting as the owner's GitHub login [L-PROCESS-17].

| Lab | Loop units | Active | Main work |
|---|---|---|---|
| Claude | 540 | 21 Oct – 7 Dec | Loop Kit, one model end-to-end, M2 readers, Gate 0, Hopf-MoE port |
| DeepSeek | 409 | 22 Oct – 17 Nov | CPU training programme (274 units in the week of 2 Nov) |
| Codex | 363 | 14 Nov – 2 Dec (left 26 Oct, returned 11 Nov) | count model, M2 readers, native V4 studies, NCQ |
| Antigravity | 209 | bursts: 22–31 Oct (M1, 71 units), 16–28 Nov (Studio, D90/D91, V4) | M1 close, Studio, Butterfly V4 |
| Kimi | 162 | 21 Oct – 12 Nov | project management; 80 Studio units |
| NCQ (Codex-run) | 5 | 1–2 Dec | method-lock line |

Source: [stage1/uor-r4-loop.md, loop statistics]. Weekly totals were 343, 222, 404, 160, 203, 241, 114 and 1 for the weeks from 19 October to 7 December.

[[fig:process-03]]

Outside the loop the roster included Claude Cowork tasks for S0–S4, Codex "Astra" in September (107 PRs merged in seven days, median open-to-merge 1.8 minutes), OpenCode on wick, Fable 5.2 for the 10 November handoff ("The engine is on track. The model is not."), Google AI Studio as R4's author from 8 December, and two bots: `r30-engine` (11 ticks, each "0 proved") and `r4-engine` (619 commits on lexlean-r4) [L-PROCESS-17] [L-PROCESS-30] [L-PROCESS-12].

Agent count multiplied process cost faster than results: DeepSeek's 224 CPU-programme units produced no model result, one unit went through seven review rounds, and 2,545 of 2,691 harness ledger lines were heartbeats [L-PROCESS-17] [L-PROCESS-18] [L-PROCESS-32]. In R4 authorship is split from review: Gemini writes, Claude runs, and no review is recorded [L-PROCESS-17].

## 9. Instrument defects

The recurring class "the measurement, not the model, produced the result" is the largest category of hidden error in the programme [L-PROCESS-21]. The defects that mattered most sat in the scoring path, so they biased results in one direction for weeks.

| Found | Defect | What it hid |
|---|---|---|
| Mar 2026 | COL_PERM control chose dimensions by the test statistic; the LRU hardware proxy measured input skew | a "routing efficiency" law |
| ≤ 8 Sep | qualification code asserting constants: 3,500 mW and nominal thermals, `audit_security_and_boundaries()` "returned literal true fields", a 40/60 timer split, a non-empty CID as byte equality | the whole v0.1.0-alpha scorecard |
| Aug – Oct | seven "instruments that could not fail": silent skips, a PASS over one row, a degenerate arm, a hard-coded constant asserted against itself, all-zero rows, an identical metric triple under three framings | several mechanism verdicts |
| 13 – 15 Oct | harness `check` read its arguments as a rule filter, so `--repo` ran zero rules; unrunnable checks reported PASS | every earlier harness verdict |
| Oct | L-014 "12×" kernel speed-up from a pod binary without the change | a retracted performance claim |
| 27 Oct | served decoder 345 against evaluated 7,813; five identical runs 745–3,845 | every evaluated-vs-served comparison |
| ≤ 3 Nov | QAT stand-in omitted `PRODUCT_EXP=-32`; gradient wrong by 8.6× | train-as-served learning |
| 18 – 25 Nov | a 5.3-hour run on a readout known to be defective; top-1 parity hid a 2.63-bit deficit (L-025) | one card-day |
| 27 Nov | 8-rival kernel cap; an inverted two-term composition; a DEV leak | 1.065–1.389 bits of apparent method deficit |
| 30 Nov | Gate 0 `nokv` 20/20 | a read that was not needed |
| 8 Dec | Hopf-MoE Python reference bug B1: trained on prompts only, 0 assistant turns (plus B2–B6) | every checkpoint it trained |
| Dec | R4 Rung 1 unfailable; est_BPB not comparable across corpora; Gemma QAT causal-mask leak | Rung 1 "pass", cross-corpus BPB |

Sources: [L-PROCESS-21] [L-PROCESS-09] [L-PROCESS-20] [L-PROCESS-07].

The honesty pass of 8 September (#1198) is the best single process event of the programme [L-PROCESS-20]. It withdrew `v0.1.0-alpha`, recorded that the twelve-axis 100 % qualification passed "prose for at least one token, coding/reasoning for nonempty text, efficiency/Studio for metadata flags", that a coding benchmark "Test wrote a literal Rust program", that empty artifact loading "silently trained a separate tiny fixture model", and that ">260× latency, >100× energy and 0% throttling cannot be retained" [uor-r4:archive/integration/recovery-2026-09-08.md:15-30]. It led to the claim-wording checker, the rule that absence and measured zero must not share a representation, D31, and the planted-fault gates. It was not repeated at the next milestone close; M1 closed on a template reader seven weeks later [L-PROCESS-20].

Guard rules existed ("NOT_RUN is not PASS"), but were applied to tooling, not to objectives, kernels or panels; kernel limits were compile-time constants rather than logged parameters, which is how a cap of eight rivals could look like a property of the method [L-PROCESS-21].

## 10. Verification claims against what is checked

The ecosystem uses the words "proved", "verified" and "certificate replay" for checks of very different depth [L-PROCESS-22] [L-PROCESS-23] [L-PROCESS-24] [L-PROCESS-25] [L-PROCESS-26].

- **LexLean controls in lexlean-r4.** Of 15,432 theorems parsed in `tests/lexlean`, 15,040 close by `reflexivity` and 392 by `decide`; one is parametrised. They are statements of the form $f(\text{literal}) = \text{literal}$, so "proved" means "this instance evaluates as written", and about 14,000 of them concern infrastructure (Unicode, codecs, hashes, JSON) [L-PROCESS-23]. On 3 November commit `5022f737` ("fix(ci): restore locked SDK and deduplicate conformance lock verification for Pages deploy") removed the two `lexlean verify` calls from the conformance gate and substituted an in-memory `"status": "verified"` receipt. Every "verified all controls" claim after that date is unchecked [L-PROCESS-23] [contradiction C-33]. The same week, BLAKE3 test cases were cut from 18 to 9 "to meet CI budget" and the batch then claimed all 35 [contradiction N-25].
- **lexlean-r4 frontier.** 378 claims, 377 "proved", each by `rfl` over stem-hash numbers [L-PROCESS-23].
- **uor-framework `verify_trace`.** It checks that a trace is non-empty with contiguous step indices, then copies the trace's stored fingerprint into a certificate; the crate's own documentation says "the verifier never invokes a hash function". A forged trace with a chosen fingerprint passes. uor-r4 calls it once, in a test [L-PROCESS-24].
- **uor-addr Lean.** 69 theorems and one axiom; "The Lean package has no default target, so CI's bare `lake build` builds nothing, and `lake build UorAddr` currently fails in `HexEncoding.lean` and `NfcIdempotence.lean`" [uor-addr:VERIFICATION.md:253-256] [L-PROCESS-25].
- **uor-matmul.** 24 ledger rows, 21 `some-true` resting on upstream authorities including `UorMatMul.lean` and "TF1", neither found in any of 38 checkouts; uor-matmul cites uor-r4's `OpKernel` as its no-multiply authority while uor-r4 cites uor-matmul as the owner of exact matmul [L-PROCESS-25] [contradiction C-36].
- **uor-r4 `formal/` (6 December).** Nine files, 725 lines of Lean 4 with no `sorry`: the sign-code identity $\langle s(x), s(y)\rangle = n - 2\,\mathrm{popcount}(x \oplus y)$, a gold key beating any key outside a Hamming radius, uniqueness of the integer sparsemax threshold, and Chernoff and union bounds in counting form, several marked "Part" in the README. The README says what is not shown: "that any Rust or CUDA kernel computes these objects … or anything about recall on text" [L-PROCESS-22].
- **rule30's register.** 115 claims (78 proved, 17 refuted, 11 observed, 9 open), each tied to a kernel-checked declaration, with `Classical.choice` rejected by script and refutations kept with counterexamples [L-PROCESS-26].
- **R4 parity.** Every gate from Gate 1 v2 on recomputes the integer forward pass on GPU and CPU and compares checksums on an RTX 4090, a Ryzen x86 and an M1; all pass [L-PROCESS-07].

[[fig:process-07]]

The honest templates are already in the ecosystem: the `formal/` README, which states its scope, and rule30's register, in which claims, checkers and refutations line up. The real check for R4 artefacts is recomputation, as R4's parity checksums do, not structural replay [L-PROCESS-24].

## 11. Compute and costs

The compute regime tightened and loosened in step with the rules [L-PROCESS-27]. In September there was no paid compute. From 3 October two RTX 4090s ran on Runpod; on 5 October the owner capped spend at four pods and \$8 per hour, with RTX 5090 as default and A100/H100/H200/B200 forbidden without explicit approval ("Measured A100 = 0.6–0.75× a 4090 for this trainer"). D26 (13 October) moved the default to Vast (RTX 5090 at \$0.469/h against \$1.19/h on Runpod). D86 (15 November) brought in wick, a free shared machine; D94 (30 November) froze pods.

Recorded spends:

| Item | Cost | Outcome | Source |
|---|---|---|---|
| D87 DeepSeek donor corpus (16 Nov) | about \$854 corpus-only (about \$617 API for 992,569,834 generated tokens, about \$237 pods); about \$879 by balance; two 8×B200 / 4×B200 pods paid for and never used | could not teach M2's statement read ("closed at step 1", claude-446) | [L-PROCESS-27] [contradiction N-19] |
| claude-448 Butterfly arms (29 Nov) | 51 pod-hours, \$108.59 | 0 correct replies; arms had no recall data | [L-PROCESS-27] |
| Claude cloud lab track (25–28 Sep) | \$731 desktop session | the red-teamed first-principles review (§12) | [L-PROCESS-31] |
| D90 Studio LoRA (22 Nov) | \$2.7427 of a \$3.00 cap | Qwen3 Studio exemption | [L-PROCESS-27] |

The total cloud spend of the programme is not recorded anywhere in the repositories [L-PROCESS-27]. The August resource ledger, which tracked agent wall-clock rather than money, "grew 110.9 h in 143 calendar hours; its limit was raised 109.8 h": limits were raised as they were used [L-PROCESS-27].

Measured costs arrived late. COSTS.md (18 November) measured the geometric layer at "~200x a dense layer — it is bound by per-element gather, quantise and gate work" (about 63 ms against 0.3 ms), with the rule that a planned run is refused if a fix would cut its wall clock by more than 20 % [L-PROCESS-28]. Lesson L-025 (19 November) named the pattern behind the most expensive mistakes: "an expensive run started before the cheap thing that would have interpreted it, or refuted it, existed" [L-PROCESS-28]. The D87 corpus is the clearest instance: compute admission checked price and FIT, not whether the data contained the capability, and a one-million-token pilot checked against the M2 task would have cost minutes [L-PROCESS-27].

## 12. Failure taxonomy and how process caused or hid technical failures

The Stage 3 census lists 64 failures, each with a primary category: process or metric gaming (P) 17, instrument defect (I) 16, fixed-versus-learned structure (F) 10, rule-imposed (R) 6, data or objective (D) 6, train/serve mismatch (T) 6, scale (S) 3 [ledger-process, failure taxonomy].

[[fig:process-02]]

The distribution over eras tells its own story. Instrument and process failures together are 33 of 64 primaries and dominate October to mid-November (P 7, I 5 of 20), when the loop and the bans arrived together. Data failures appear in November and December (D 4 of 15 in November) because only then did a model get far enough for the data to be the limiter. Fixed-structure failures are spread across every era, and they are the ones the controls exposed: permuted sectors, `nokv`, the matched comparator, count tables. Scale failures are few because the programme rarely reached a scale where scale was the question; the C4 gap was flat in budget [ledger-process, failure taxonomy].

Eleven dated chains connect a process cause to a technical failure it caused or hid [ledger-process, central question]. Most are traced in the sections above: verdicts that bent around controls (March, §2.1); self-certifying qualification (to 8 September, §9); teacher-forced gates (August, §5); rules ahead of alternatives (12–18 October, §3); D28 removing the yardstick (13 October – 27 November, §7); bars passable by lookup (M1, §4); loop velocity with no served-output check, which hid that no read chose by meaning and that 94 % of capacity sat in the token table (§8); no terminal status plus "never park" (§5); compute admission without data fitness (§11); dev-panel tuning beside a machine-readable headline (§6); and verification language beyond its content (§10).

## 13. What worked, and the evidence ladder

Read against the failures, the record also shows a clear set of practices that worked, each of which exposed something real [ledger-process, central question] [L-PROCESS-33] [L-PROCESS-31] [L-PROCESS-34]:

- **Null and ablation arms**: the permuted-sector null (INC-0171) and the `nokv` arm (Gate 0) each settled a question in one run; the first was ignored by its verdict, the second obeyed.
- **Sealed blind panels** (§6), **the honesty pass #1198** (§9), **a matched comparator** (§7) and **cross-vendor post-merge audit** (§8).
- **Bit-exact parity and frozen replay**: R4's GPU = CPU = disk checksums, uor-r4's D85 zero-difference replay, and the NCQ rule that every diagnostic arm first reproduce the historical replay digest. R4's cheap controls found more than any long run: the frozen-blocks control exposed a +0.25-biased ternary initialisation in 45 seconds, and a unit test exposed an LCG bug in 0.03 seconds [L-PROCESS-07].
- **First-divergence probes and retained/gained/lost reporting**: correcting the first wrong token showed the model could "complete all five replies"; a writer fit was shown to lose 46–89 correct decisions to gain 5–9 [L-PROCESS-33].
- **L-025 and COSTS.md**, pricing the cheap interpreting step before the expensive run [L-PROCESS-28].
- **The red-teamed cloud review** (25–28 September): evidence labelled Source / Measured / Literature / Derived / Hypothesis, and a red team that spot-checked 31 numbers (3 critical, 11 major, 14 minor defects, all corrected). Its advice (joules, LUT kernels, tokens per second) was overtaken, then matched by D80/D81 a month later [L-PROCESS-31].
- **Neighbouring repositories' disciplines**: oracle parity with mutation evidence, ledgers that retain negatives, rule30's register [L-PROCESS-34] [L-PROCESS-26].
- **The owner reading served output** on 9 November, 29 November and 6 December, which no agent supplied.

These practices form a ladder. A claim is first tested; the test is then run against a control that the claim predicts it should beat (a null arm, a permuted structure, a count table, a matched baseline); then against a sealed or independent panel the developer has not read; then rechecked by someone who did not produce it. Most claims that failed in this programme stopped at the second rung, and the ones that survived reached the last.

[[fig:process-06]]

For the merged R4 these practices fit in a short charter clause: every capability bar ships with its null-model score, a lookup-ablation arm and a sealed blind draw with a read count; every kernel limit is a logged parameter; every rule names the measured cost it protects; a matched baseline is allowed as a measuring stick, never as a teacher; every mechanism has a written kill criterion and budget; claims are labelled by quantifier and by whether the result was recomputed; and at least one non-author vendor reviews any trainer a claim rests on.

## Key takeaways

- The programme's decisive measurements came from a few cheap controls (permuted nulls, `nokv`, sealed blind panels, a matched transformer, the 8 September honesty pass, the owner reading replies); each overturned weeks of reported progress, and each is worth keeping.
- Instrument and process failures are 33 of 64 catalogued failures. The worst instrument defects sat in the scoring path, such as the 8-rival kernel cap worth 1.065–1.389 bits, and biased results in one direction for weeks.
- Operation bans mixed two purposes, cost and purity. The purity rules applied to training were reversed once their cost was measured: float learning after 5 days, the serving multiply ban after 39, training softmax and GEMM after 56.
- D28's ban on comparisons removed the one instrument that could say whether the model was losing; when a comparator ran anyway, it found the cap and showed the residual 0.25–0.35-bit gap owed nothing to the geometry work of that session.
- Gates are evidence only if the null can fail them. Gate 0's `nokv` arm did this; R4's Rung 1 and the M1 bars did not; planted-fault gates proved failability for tooling but were never pointed at capability.
- The loop kept records consistent across five vendors and 1,688 units but could not see the served output; agent count multiplied process cost faster than results.
- "Proved" and "verified" span a range from statements that do not build to bit-exact recomputation. The `formal/` README, rule30's register and R4's parity gates are the honest templates; LexLean controls have not been re-verified since 3 November.
- Data fitness was never part of compute admission; the most expensive single spend (about \$854) bought a corpus that could not teach the target capability, and total programme spend is unrecorded.

## Open questions for Casey

1. D95 and D96 were approved on 5 December but are missing from `DECISIONS.md`. Should the merged repository rebuild its decision record from DECISION-LOG and `owner-decisions.json`, and should D65–D69 ("nothing waits on the owner") survive the merge?
2. Do you want a standing matched-baseline clause in the merged charter: a comparator allowed as a measuring stick, never as a teacher or grader?
3. Was D23 (no softmax anywhere) a cost decision that overshot, as your 18 October reason for the bans suggests, or a purity rule? The chapter describes both readings; your answer decides which one the thesis states.
4. Who acted as the "coordinator" that approved runs on 6 December while your card was unanswered?
5. Was lexlean-r4's removal of `lexlean verify` from the conformance gate (3 November, `5022f737`) intended? Before the merge, should it be restored, or should the controls be relabelled "not re-verified since 3 November"?
6. Is there any record of total cloud and API spend (Runpod, Vast, DeepSeek, desktop sessions) for the programme?
7. Should the merged repository require a non-author review of trainer code, given that R4's code is written by AI Studio and run by Claude with no review record, and that the Hopf-MoE reference trained on prompts only?
8. Why was the 25–28 September cloud lab track stopped, and did its §7–§11 recommendations inform D80/D81 and the move to tokens per second?
