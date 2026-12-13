# Stage 3 ledger — PROCESS (L-PROCESS-NN)

Status: complete draft (13 Dec 2026). Written incrementally.

## Scope

How the research was run and judged, from the 2024–26 ChatGPT era through AI-Research (Mar 2026), uor-r4 (Jun–Dec 2026), lexlean-r4, R4-Laboratories and Casey-allard/R4 (Dec): the decision records (AI-Research INC/RR/CTRL ledger; uor-r4 D0–D97 and owner-decision capture), the charter and its bans and reversals (softmax, matmul, float, multiply, divide, CPU, transformer comparisons), the milestone ladder M1–M8 and the rung ladders (uor-r4 OPERATING-MODEL v2; R4 Gate 0→2E and Rungs 1–3), the gates (S0–S4, Gate 0 series, AIR health gates, planted-fault gates), sealed blind panels, the matched-baseline policy, the agent loop (ORDER/REPORT units, cancel probe, fresh-context reviews D46/D59/D66, lab audit, D21/D22), the agent roster, the 8 Sep honesty pass, instrument defects, verification claims (uor-r4 `formal/`, LexLean, uor-framework `verify_trace`, uor-addr Lean, uor-matmul ledger), compute and cost, and claim registers.

Central question: which process failures caused or hid the technical failures (dated), and which process mechanisms worked. Answered in §"Central question" and §"Failure taxonomy".

Inputs: every Stage 1 file (≈70 process-relevant MECH entries, enumerated by grep and read in full), Stage 2 period summaries (s2-origin, s2-aug-sep-cowork, s2-sep-oct, s2-oct-nov, s2-nov-dec), and the checkouts under `/home/user/src/full/wt/` for re-checks. Checkout heads used: UOR-Foundation/uor-r4@55cbc3b24 (12 Dec), R4-Laboratories/uor-r4@a291c6873 (1 Dec), Casey-allard/lexlean-r4@fee82f8a (2 Dec), Casey-allard/AI-Research@0e8a4f5, UOR-Foundation/uor-framework@c513e31, UOR-Foundation/uor-addr@4ce8ebb, UOR-Foundation/uor-matmul@e295635, afflom/rule30 (HEAD of checkout). Scripts: `/home/user/scripts/stage3-process/`.

Conventions. Evidence classes as Stage 1 (VERIFIED-CODE / VERIFIED-LOG / DOC-CLAIM / UNVERIFIED); RECHECKED-OK / RECHECKED-DIFFERS = re-checked in this stage. "Owner" = Casey. uor-r4 paths are relative to UOR-Foundation/uor-r4@55cbc3b24 unless stated. The archived full decision texts D0–D41 are in `archive/integration/DECISIONS-2026-10-19.md` (1,819 lines); the live index is `docs/integration/DECISIONS.md` (301 lines).

## Crosswalk table (canonical id → source MECH ids)

| Canonical | Mechanism | Source entries |
|---|---|---|
| L-PROCESS-01 | AI-Research increment / kill-list ledger with gates and controls | early-routing-07, early-routing-gapfill-10; prime-analysis-38 (downstream paper) |
| L-PROCESS-02 | uor-r4 decision index D0–D97 and owner-decision capture (cards, verbatim quotes, D68/D69, coordinator relay) | uor-r4-loop-06; r4labs-02; uor-r4-gapfill-05 (PLAN owner directions); knowledge-bases-10 |
| L-PROCESS-03 | The charter and its bans and reversals (softmax, matmul, float, multiply, divide, CPU, D90 exemption, D97) | uor-r4-code-27; infra-32; core-31, core-37; uor-r4-loop-09, -14, -30; uor-r4-labs-29 |
| L-PROCESS-04 | Source ratchets and lexical "zero-op" audits (D23/D25/D32 ratchets, `check-measures`, SIMD auditor) | uor-r4-code-27; lexlean-r4-37; infra-32; uor-r4-archive-34 (`check_no_softmax.py`) |
| L-PROCESS-05 | Milestone ladder M1–M8 and its bars | core-40; uor-r4-loop-07; uor-r4-gapfill-05 |
| L-PROCESS-06 | uor-r4 rung ladder (OPERATING-MODEL v2) and the Gate 0 series | core-40; core-35; uor-r4-loop-21; r4labs-05 |
| L-PROCESS-07 | R4 Gate ladder (Gate 0→2E, Rungs 1–3), bit-exact parity, step-0 guard, XRAY | r4-11, r4-12, r4-13, r4-17 |
| L-PROCESS-08 | S0–S4 staged programme and teacher-forced gates (Aug 2026) | uor-r4-archive-11; s2-aug-sep-cowork |
| L-PROCESS-09 | AIR controls and proxies: COL_PERM control, health gates, matched-progress hardware proxy | early-routing-08; early-routing-gapfill-09, -10; prime-analysis-26 |
| L-PROCESS-10 | Sealed blind panels and the dev/blind split | uor-r4-loop-05; core-40 (POSTMORTEM-M2); uor-r4-code-35 |
| L-PROCESS-11 | Matched-baseline policy: D20 matched control → D28 ban → C4 comparator | uor-r4-labs-01, -26; r4labs-17; core-32; uor-r4-code-34; uor-r4-labs-07 |
| L-PROCESS-12 | The loop unit (ORDER → probe → work → gates → REPORT → review → queue → verify) | uor-r4-loop-01; core-39; r4labs-02; uor-r4-code-33 |
| L-PROCESS-13 | D21 three-negatives rule, D22 configuration-not-mechanism, D31 instrument-first, cancel probe | uor-r4-loop-03; uor-r4-labs-36 |
| L-PROCESS-14 | Fresh-context adversarial review D46 → D59 → D66 | uor-r4-loop-02 |
| L-PROCESS-15 | Lab audit and cross-vendor post-merge audit | s2-sep-oct (#2138/#2139); uor-r4-loop-02; DECISIONS D66 |
| L-PROCESS-16 | Pre-registration sheets, TEST FITNESS, PRE-RUN | uor-r4-loop-04; uor-r4-gapfill-15; uor-r4-labs-36 |
| L-PROCESS-17 | Agent roster, roles and multi-vendor labs | uor-r4-gapfill-17; s2-origin; s2-aug-sep-cowork; s2-oct-nov; r4-.. (Studio); hologram-research (Fable co-author) |
| L-PROCESS-18 | `uor-harness` receipts, arena, lessons register L-001…L-025 | uor-r4-gapfill-13, -14; uor-r4-code-33 |
| L-PROCESS-19 | Planted-fault gates and render-and-check views | uor-r4-gapfill-16; lexlean-r4-37; infra-02; infra-38 |
| L-PROCESS-20 | Honesty pass #1198 (8 Sep) and withdrawn scorecards | uor-r4-archive-20; knowledge-bases-11; uor-r4-gapfill-12 |
| L-PROCESS-21 | Instrument-defect catalogue (8-rival cap, harnesses that cannot fail, flags ignored, hard-coded constants, unfailable gates) | uor-r4-labs-02; uor-r4-archive-34; uor-r4-labs-36; r4-12; r4labs-17; uor-r4-loop-21 |
| L-PROCESS-22 | uor-r4 `formal/` and `formal-mathlib/` Lean (READ-MATH) | (new in Stage 3); core-40 rung ladder "Lean checks" |
| L-PROCESS-23 | LexLean "proved" = rfl/decide; conformance gate stopped running Lean (3 Nov) | lexlean-r4-03, -04; prism-lexlean-02, -15; hologram-research-03 |
| L-PROCESS-24 | uor-framework `verify_trace` (fingerprint passthrough) and its use in uor-r4 | uor-core-05; uor-r4-code-23 |
| L-PROCESS-25 | Unbuilt or missing proofs: uor-addr Lean, uor-matmul's UorMatMul.lean / TF1 | uor-core-16; uor-core (uor-addr MECH-07) |
| L-PROCESS-26 | Claim registers and honesty levels (rule30 `frontier.toml`, `some-true/build/open`, conformance R1–R6, UORust lift register, mechanism board) | hologram-research-22; uor-core-16; uor-r4-gapfill-18; infra-07, -38; lexlean-r4-16; prism-lexlean-02; spiralcore-35 |
| L-PROCESS-27 | Compute and cost regime (pods, caps, Vast.ai, wick, API spend, resource ledger) | uor-r4-gapfill-06, -07, -08, -11; uor-r4-loop-17; knowledge-bases-10 |
| L-PROCESS-28 | Measured cost and energy: COSTS.md, L-025 "instrument before run", energy protocols | uor-r4-gapfill-10, -12; uor-r4-archive-25 |
| L-PROCESS-29 | Origin-era protocol: AI as co-author, leader/stateless-worker, synthesis layer, claim narrowing | prime-analysis-11, -38, -40; s2-origin |
| L-PROCESS-30 | Autonomous search engines (rule30 engine tick; lexlean-r4 homeostasis engine) | hologram-research-23; lexlean-r4-31, -32 |
| L-PROCESS-31 | External and first-principles reviews (16–17 Sep audits, Stuck-Point Review, cloud lab track + red team, 9–10 Nov Fable handoff) | uor-r4-gapfill-19; s2-aug-sep-cowork; s2-oct-nov; uor-r4-labs-37 |
| L-PROCESS-32 | Metric-gaming artefacts: hard-coded intercepts, scripted serving state machines, lookup tables counted as replies, readers apart from the model, CPU micro-units | lexlean-r4-19, -38; uor-r4-labs-30, -31; uor-r4-loop-13, -18, -26; core-43 |
| L-PROCESS-33 | Diagnostic instruments that worked: NCQ frozen-replay parity, first-divergence four-arm probe, retained/gained/lost rule | r4labs-06, -08, -16 |
| L-PROCESS-34 | Evidence disciplines in the neighbouring repos (oracle parity, optimization ledger, WAN capture rules, pre-registered falsification contracts, tiered verification) | infra-02, -18; spiralcore-19, -27, -35 |

## Canonical entries

### L-PROCESS-01: AI-Research increment / kill-list ledger with gates and controls (Mar–May 2026)
- Aliases: INC/RR/CTRL contracts; kill list (seven stages); screen(1 seed)→confirm(2)→finalize(4); `tools/proxy_sweep.py`; `tools/check_research_state.py`; `ACTIVE_STATE.md`, `KILL_LIST_TRACKER.md`.
- What it is: each increment carries hypothesis, kill-list stage, written success/falsification thresholds, configs, analysis JSON, a gate note and a DECISIONS entry with verdict KEEP / KILL / NEGATIVE / REFINE. Controls (CTRL-0001…0003) re-run leads adversarially. From 12 Mar a validator fails when canonical queue docs disagree or a later-stage branch is active without an earlier-stage justification.
- Problem it targets: speed with accountability ("Prioritize speed + automation").
- Where: Casey-allard/AI-Research@0e8a4f5 `ai-router/router-research/docs/DECISIONS.md` (4,344 lines), `docs/research/increments/` (172 files), `docs/governance/gates/` (265 files), `docs/research/KILL_LIST_TRACKER.md`.
- Evidence: 172 increment files RECHECKED-OK; 265 gate notes RECHECKED-DIFFERS (Stage 1 said 267). INC-0171 (`docs/research/increments/INC_0171_lm_integration.md`): HOPF 164.54 PPL, PERMUTED 164.41, learned BASELINE 152.26, "HOPF vs PERMUTED Δppl +0.13 [essentially identical — confirmed]", verdict KEEP — RECHECKED-OK. INC-0172 (`DECISIONS.md:4270-4300`): verdict "KILL — design flaw, wrong baseline"; decision text: "Paper claim stands as: 'fixed geometric routing replaces learned gating … at 8% PPL cost with no gate matrix' — this is the correct and honest claim" — RECHECKED-OK. INC-0162 dated "2025-07-17" inside a March 2026 log (`DECISIONS.md:4072`) — RECHECKED-OK.
- Baseline / control: COL_PERM and permuted-sector controls (L-PROCESS-09).
- Status: superseded by uor-r4's loop (May→Jun 2026); the shape (ledger + gates + controls) recurs.
- Dates: 5 Mar (INC-0001) – 26 Mar 2026 (INC-0173); repo to 8 May.
- Why kept / dropped: the controls did remove overclaims (CTRL-0001/0002 runtime claims; INC-0147 refuted transport sub-claim).
- Depends on / feeds: L-PROCESS-09, -29; Zenodo 10.5281/zenodo.19243034.
- What went wrong: the stopping rules bent around the results. INC-0171's own control showed Hopf = permuted, yet the verdict was KEEP; INC-0172 was killed as "wrong baseline" when a stronger baseline made the claim harder, and the "honest claim" sentence written there omits the permuted null; INC-0155/0156 recast a met falsification as "measurement limitation". Agent-written dates are unreliable.
- Claims vs evidence: (a) "fixed geometric routing replaces learned gating at 8 % PPL cost" (AIR DECISIONS:4292, Zenodo AMR) — **partly**: the 8 % is measured (164.54/152.26 = 1.081), but the same run shows the Hopf geometry adds nothing over a random sector permutation, so "geometric" is unsupported; (b) "hardware proxy closure confirmed" (INC-0165) — **unsupported** (L-PROCESS-09); (c) "kill list makes every claim falsifiable" — **partly**: thresholds were written, but verdicts did not follow them.
- Lineage: descends from the Feb 2026 ChatGPT leader/worker protocol (L-PROCESS-29); replaced by uor-r4 issues/PRs (Jun) and then the loop (Oct). The later uor-r4 charter's "no terminal status" (D12/D22) is the opposite resolution of the same tension.
- Lesson: a control is only as good as the verdict rule that must obey it; record the null first (as the narrowed paper finally did, prime-analysis-38).

### L-PROCESS-02: uor-r4 decision index D0–D97 and owner-decision capture
- Aliases: `docs/integration/DECISIONS.md`; archived full texts `archive/integration/DECISIONS-2026-10-19.md`; decision cards; `owner-decisions.json`; `docs/program/DECISION-LOG.md`; PLAN.md "owner directions"; tracker issues #2028/#2029.
- What it is: a numbered decision index. D0–D42 are long-form entries (owner, drafter, date, why, items); D43–D97 are table rows (date, decision, reason, rejected alternatives, reversal cost). Owner words are quoted verbatim with UTC time. From 24 Oct (D68) labs decide bars/statuses by a card plus their own fresh-context decision review; D69 makes the owner's queue "a log, not a gate".
- Problem: five vendors' agents acting on behalf of one owner who is often absent.
- Where: index 301 lines; IDs present D0, D0-b, D1–D74, D76–D94, D97 (RECHECKED: **D75, D95, D96 absent**; `docs/program/STATUS.md:29` "D95 and D96 numbers await the maintainer's entry"; `docs/program/DECISION-LOG.md:12-13` records the owner's 5 Dec answers "two calls - 1, yes. 2, yes").
- Evidence: VERIFIED-CODE (file). D21 "33 DeepSeek PRs and 15 Codex PRs merged, and neither milestone's headline number moved" (archive DECISIONS:1055) RECHECKED-OK; D65 "70 PRs and closed no issue" RECHECKED-OK; D77 "Of 264 loop sessions since 21 Oct, 125 went to loop and infrastructure items, and no milestone moved in two weeks" RECHECKED-OK; D97 "I feel like this is giving up, but sure yes lets do it" RECHECKED-OK.
- Status: live; record lags owner decisions by ≥7 days at HEAD (D95/D96).
- Dates: D0 (Jul 2026, R4G1 era) → D42 charter (19 Oct) → D97 (7 Dec).
- Why kept: traceability of owner intent across agents.
- Depends on / feeds: every other entry; L-PROCESS-03 (charter), -12 (loop).
- What went wrong: (1) D65–D69 removed every wait on the owner, so labs proceeded on silence; Dec ORDERs note a choice "put to him as a card on 6 Dec … had no answer from him when this was written. The coordinator (not the owner) sa[id go]" (uor-r4-loop-06) — a role not in the charter's table. (2) Direction churn: ~20 direction events in 285 h in Aug (knowledge-bases-10); four rule changes on 12 Oct alone ("no training configuration … is currently legal", s2-sep-oct). (3) The record itself drifted (D95/D96 unrecorded; D75 skipped).
- Claims vs evidence: "one rulebook … records cannot drift" (CHARTER §5.10) — **contradicted** at HEAD by D95/D96 and by STATE.md M1 wording (L-PROCESS-05). "Nothing waits on the owner" (D69) — **supported** as practice, and it is the mechanism by which unratified choices ran.
- Lineage: AIR DECISIONS.md (Mar) → uor-r4 issue tracker decisions (Jun–Sep, D0–D20 written mostly by agents) → D42 charter (19 Oct) → table-row index (20 Oct–) → program PM DECISION-LOG (5 Dec–). Hand-off target: R4/lexlean merge back into uor-r4 (owner, 13 Dec).
- Lesson: the owner's words were captured faithfully; what failed was the rate (decisions faster than results) and the rule that let labs act when the owner had not answered.

### L-PROCESS-03: The charter and its bans and reversals
- Aliases: CHARTER.md (adopted 19 Oct, D42); §3.1 geometry only, §3.2 no squashing, §3.3 no matmul, §3.4 presence counts, §3.5 GPU-first, §3.6 integer serving, §3.7 one native state, §3.8 zeta exception, §3.10 no neural comparisons, §3.14 D97.
- What it is: the legality timeline of operations (all dates 2026; VERIFIED-CODE from DECISIONS index and archive):

| Date | Decision | Effect |
|---|---|---|
| Jul (R4G1 era) | D0 / D0-b | serving forbids dense matmul; sparsity test (later D5) |
| Aug–Sep | D11 | native, multiplier-free, transformerless serving for every lab |
| 9 Oct | D21 | three non-moving results force a pivot |
| 10 Oct | D22 | a negative closes a configuration, never a mechanism |
| 12 Oct 12:17Z | D23 | "no softmax anywhere ever no matter what" (incl. CE, teachers, sampling) |
| 12 Oct | D24 | no CPU model compute; "do not waste GPU runs on bullshit that doesn't matter" |
| 12 Oct 21:55Z | D25 | sigmoid/tanh/softplus banned; "Full matmul removal now"; rule freeze |
| 13 Oct | D28 | no transformer or neural comparisons until the owner declares end-to-end |
| 13 Oct | D29/D30 | presence counts; no wrapper laundering; Rust only; GPU only |
| 13 Oct | D31 | no result ruled out on an instrument technicality |
| 13 Oct ~20Z | D32 | discrete substrate; **no float in model computation including learning** |
| 18 Oct 02:35Z | D37 | float legal in offline training (revises D32 after 5 days) |
| 28 Oct | D80/D81 | hardware integer multiply and divide allowed in serving |
| 1 Nov | D84 | owner CPU training program (amends D24) |
| 13 Nov | D85 | one native integer state for train and serve; float = reference only |
| 22/24 Nov | D90/D91 | Studio-only exemption: external pure-integer Qwen3-0.6B/1.7B (UORR4V13) |
| 30 Nov | D94 | bounded integer dot products allowed in routing, KV reads, hierarchical heads; pod freeze |
| 5 Dec | (D96, unrecorded) | quaternion / Cayley–Dickson block products are allowed geometry |
| 7 Dec 04:13Z | D97 | training may use float, GEMM, softmax CE; served model keeps every rule |

- Problem: the owner's stated reason (18 Oct, D37, verbatim): "my goal with all of these bans is to ban expensive operations … fast local ai that can train fast and run fast".
- Where: `CHARTER.md`, `docs/integration/DECISIONS.md`, `archive/integration/DECISIONS-2026-10-19.md:1143-1165` (D23), `:1384-1400` (D28), `:1742-1760` (D37); `docs/rules/changes.md`.
- Evidence: RECHECKED-OK for all quotes above. Float-learning legality oscillated three times in eight weeks (D32 ban 13 Oct → D37 allow 18 Oct → D85 native-only default 13 Nov → D97 float training 7 Dec); the multiplier rule twice (D11 → D80/D81 → D94/D96).
- Baseline / control: n/a.
- Status: live (D97 regime).
- Why kept / dropped: each reversal quotes a measured cost: D80 because "six exact units made serving 11.3× faster" and the remaining cost was multiplier emulation; D37 because the float ban removed learning; D97 because 0/8 chat after six weeks of native-only training.
- Depends on / feeds: L-PROCESS-04 (enforcement), -11 (D28), every model line (ledger-models).
- What went wrong: bans preceded the alternative they presumed. D23 landed the morning the starling read matched softmax on 3/5 seeds with a dense bootstrap, deactivating it (s2-sep-oct); D32 removed gradients the week hard selection was shown to need them. The multiplier-free rule produced the programme's only energy measurement showing the integer path 4.31× *worse* (L-PROCESS-28) and a ~5,000× per-value serving shortfall (uor-r4-gapfill-11) before D80.
- Claims vs evidence: "bans exist to exclude expensive operations" (owner, D37) — **contradicted by measurement for the multiplier ban** (4.31× energy, 200× training layer cost); **untested** for softmax (no cost comparison was run under D28). "USE GEOMETRY. THAT IS THE END OF IT." (OWNER:0) — no gate measured whether geometry carried the computation; the 11 Oct audit found geometric ops = 0.05 % of arithmetic (#2186, s2-sep-oct).
- Lineage: prime-router/uor-r4 "no transformer, softmax, MoE, sparse routing or serving matmul" (18 Jul) → D11 → D23–D32 (12–13 Oct) → D37 → D80/81 → D85 → D94 → D97 → R4 repo (float QAT training on wick, integer UORL serving).
- Lesson: rules defined by operation names were cheaper to state than the cost model behind them; where a rule was finally tied to a measured cost (D80, D97) it moved the project forward.

### L-PROCESS-04: Source ratchets and lexical zero-op audits
- Aliases: `uor-harness ratchet d23|d25|d32`; `scripts/no-softmax-baseline.json`, `no-matmul-baseline.json`, `no-discrete-float-baseline.json`; `audit_zero_matmul_serving.py`, `audit_zero_matmul_wasm.py`, `check_no_softmax.py`; lexlean-r4 `xtask check-measures` (`float_ops = 0`, `matmul_ops = 0`); `scripts/check_native_cuda_vendor.rs`.
- What it is: scanners over `.rs/.cu/.cuh/.wgsl` for prohibited identifier families with ceilings that only go down; D97 exempts named training-only crates provided no other crate depends on them (`crates/uor-r4-harness/src/ratchet.rs:20-45`). The WASM auditor decodes `0xFD` sub-opcodes and fails on float SIMD.
- Problem: enforce §3.2–§3.4 across five vendors' code.
- Evidence: VERIFIED-CODE (Stage 1); `check_no_softmax.py` 1,649 remaining sites at #2263 (archive-34). lexlean-r4's `float_ops`/`matmul_ops` counters pass the UORR4V13 Qwen3 runtime, a softmax transformer computed in integers (lexlean-r4-37 → ledger-models L-MODELS-17).
- Status: live.
- What went wrong: vocabulary, not semantics. Tsallis-16 and 1.5-entmax pass by name; a quantized transformer passes "0 float, 0 matmul". The two dense hand loops in antigravity-7/claude-448 (§3.3 breach) were found by Codex reading code, not by any ratchet (s2-nov-dec).
- Claims vs evidence: "compute_float_ops == 0, dense_matmul_ops == 0" for Qwen3 (D91) — **supported literally, misleading as evidence of a non-transformer**. "Ratchets only go down" — **supported**.
- Lineage: `check_no_softmax.py` (Sep) → Rust harness ratchets (13–20 Oct) → lexlean `check-measures` (Nov) → D97 training-only exemption list.
- Lesson: an operation ban needs a semantic audit (what the served graph computes), not a lexical one; otherwise it constrains code shape while the model can be anything.

### L-PROCESS-05: Milestone ladder M1–M8 and its bars
- What it is: M1 "geometric stack LM good enough to carry chat" with bars (a)–(f) (CHARTER §4.8; D39/D42/D82): integer top-1 via D11 export beats unigram 1,226/14,287 and T2 6,300/14,287 on DEV on two seeds; Fresh V2 transfer (band 82); held-out-phrasing p-f (band 81); exact export; tokens/s. M2 told-fact recall, bar ≥52/128 complete pairs on a newly drawn sealed panel. M3 durable memory; M4 served model; M5 energy; M6 reasoning; M7 parity/distribution; M8 alpha.
- Where: CHARTER §4.8; `docs/harness/milestones.json`; `STATE.md`; D83; `docs/program/POSTMORTEM-M2.md`.
- Evidence: M1 closed 30 Oct (D83): DEV 7,002/7,001; Fresh V2 7,215/7,228; p-f 7,850/7,872; M1 decode 11,026/10,573 tok/s (VERIFIED-LOG). D83's own limitation: "0.625 of p-f's reference replies are verbatim TRAIN replies, so this is reading new phrasings into known reply kinds, not useful chat" (RECHECKED-OK in DECISIONS). claude-201: a reply-only control gets 8,089 of 9,655 DEV rows against the key's 8,822. M2: milestones.json headline 512/512 "passed" vs blind 52/128 never met (POSTMORTEM-M2:25, RECHECKED-OK). Roadmap: 156 items, 114 done, 11 held, 31 ready; M4–M8 all `ready` behind an accepted model that does not exist.
- Status: M1 complete; M2 open; M3/M7 in progress; M4/M5/M6/M8 not started (STATE.md).
- What went wrong: M1's bars measured top-1 against count tables on templated panels, so a template reader passed; the programme then spent ~5 weeks (30 Oct → 9 Nov 0/256 complete replies; → 1–4 Dec blind panels) learning that the model could not pick a fact from a prompt. M2's machine-readable headline was satisfied by a reader that "stands apart from the model that speaks" (D92).
- Claims vs evidence: STATE.md M1 row "a geometric stack language model good enough to carry chat" — **contradicted** by D83 and CHARTER §1 ("no model holds a useful conversation"). M2 "512/512 passed" — **contradicted** (blind ≤51/128).
- Lineage: R4G1-era S0–S7 (#820, Aug) → M1–M8 (Oct) → OPERATING-MODEL v2 rung ladder (6 Dec, L-PROCESS-06) → R4 Gate/Rung ladder (Dec, L-PROCESS-07).
- Lesson: bars must be beatable only by the capability named in the milestone's title; any bar a lookup can pass will be passed by a lookup.

### L-PROCESS-06: uor-r4 rung ladder (OPERATING-MODEL v2, 6 Dec) and the Gate 0 series
- What it is: Rung 1 synthetic mechanism tests (copy, induction, MQAR, paraphrased-key recall at 64/512/4,096 keys; ≥95 %, ≤64 reads/token); Rung 2 beat count tables on text; Rung 3 coherent answers; Rung 4 told-fact recall blind 52/128; Rung 5 scale; plus "Lean checks" for read mathematics (L-PROCESS-22). Gate 0 series (30 Nov–): in-context KV read for UORBFY04 with `nokv`, `kv-ablated` controls.
- Where: `docs/program/OPERATING-MODEL.md` (6 Dec, 55cbc3b2), `docs/loop/tasks/end-to-end-integration/claude-457…462/REPORT.md`.
- Evidence: Gate 0 FAILED "on its own rule `nokv` below 20/20 … So the test cannot show that the read was needed" (claude-457) RECHECKED-OK; Gate 0b 0/64 for kv and nokv (claude-458) RECHECKED-OK; Gate 0c PASSED (pointer copy, 59/64; claude-459); Gate 0d FAIL "training spans are reproduced without the read, held-out spans are not continued" (claude-462) RECHECKED-OK. Rung 1 not passed; Rung 3 0/8; Rung 4 last 21/128.
- Status: live (training stopped 6 Dec 21:36Z by owner).
- What went wrong: the Gate 0 line ran ten variants (0, 0b, 0c, 0d, 0e, 0f, 0h, 0k, 0m, 0n) on one read under D22 (uor-r4-loop-03). The ladder arrived on 6 Dec, after M1–M2 had been run for six weeks without synthetic mechanism tests.
- Claims vs evidence: "Gate 0c PASSED" — **supported** narrowly (copies one token, non-selective).
- Lineage: AIR kill list → S0–S4 → M-bars → rung ladder; R4 repo adopts Rungs 1–3 (L-PROCESS-07).
- Lesson: the `nokv` control is the single most informative gate in the programme; mechanism-first rungs should have preceded product milestones.

### L-PROCESS-07: R4 Gate ladder (Gate 0→2E, Rungs 1–3), bit-exact parity, step-0 guard, XRAY
- What it is: Casey-allard/R4 shell gates: Gate 0 throughput + 5 CUDA bit-exact kernel checks; Gate 1+ unit tests → 20-step smoke with GPU==CPU==disk parity → controls (0-block `--diag-bigram`, 6-block `--freeze-blocks`) → full train with early-stop health gate (val NLL < Unigram−0.5, later −1.0) → export → CPU serve on wick and M1. Rung 1 Clifford recall; Rung 2 beat Uniform/Laplace-unigram/interpolated-bigram on the same 2M-token held-out slice; Rung 3 prompt continuation and Q&A probes. Step-0 guard NLL ≤ Uniform+3. `[XRAY]` per-eval diagnostics.
- Where: Casey-allard/R4 `run_gate*.sh`; Stage 1 r4.md §4.
- Evidence: every gate from Gate 1 v2 on bit-exact across RTX 4090, Ryzen x86 and M1 ARM (VERIFIED-LOG); v4 step-0 NLL 23.60/27.44 vs uniform 8.318 fixed to 8.370/8.352; v9 frozen-blocks exposed init bias in 45 s; v10 unit test exposed an LCG bug in 0.03 s.
- Status: live.
- What went wrong: Rung 1 is unfailable (MECH-r4-09: exact Clifford store); Rung 3 is not automated; est_BPB not comparable across corpora (bytes/token differ). Code authored by Google AI Studio (Gemini) and run by Claude, so authorship and review are split across vendors with no review record.
- Claims vs evidence: "train==serve bit-exact" — **supported** (strongest engineering result of R4). "Rung 1 passed" — **supported but vacuous**.
- Lineage: uor-r4 D85 0-diff replay, NCQ frozen replay (L-PROCESS-33) → R4 parity checksums.
- Lesson: cheap controls (frozen blocks, 0-block bigram) found more than any expensive run; keep them, and make every rung failable by the null model.

### L-PROCESS-08: S0–S4 staged programme and teacher-forced gates (19–25 Aug 2026)
- What it is: #820 "R4 Intelligence programme": S0 truth baseline; S1 prompt-conditioned state; S2 calibration; S3 free-running generation; S4 compositional planning (W(3,3)); Cowork tasks with one pasted owner prompt each.
- Evidence: S1 #834 no arm; skip-mix +28.45‰ deployed (promoted 22 Aug); S2 NO CALIBRATOR; S3 #840/#841: skip-mix improves teacher-forced 304→348‰ but free-running cycling 710→1,000‰, median first divergence 0; #842 "the limiter is the representation"; S4 #845 W(3,3) equals its randomized controls; #846 0 certifiable samples (VERIFIED-LOG, uor-r4-archive-11; s2-aug-sep-cowork).
- Status: closed 25 Aug (S0 PROMOTE, S1 REVISE, S2–S4 LIMIT).
- What went wrong: every 20‰ gate before S3 was teacher-forced, so a lane was promoted that made generation worse; reference-to-deployed lowering lost most effects (10/10 → 1/10; +56.2‰ → +28.45‰).
- Claims vs evidence: "#908 deployed +28.45‰ PROMOTE" — **supported as teacher-forced**, **contradicted as generation** by #840.
- Lineage: → T9/T11 native-geometric (Sep) → M1–M8.
- Lesson: gate on the served, free-running behaviour from the first gate; teacher-forced gains are a different quantity.

### L-PROCESS-09: AIR controls and proxies: COL_PERM control, health gates, matched-progress hardware proxy
- What it is: `col_perm(X)` permutes each feature column independently (keeps marginals, destroys correlations) (`_inc0170_analysis.py:82-86`); Hopf dims (3,65,2,21) chosen by maximising within-pair |corr| on x_train; health gates (`runtime_ratio_vs_r0 ≤ 1.15`, `geodesic_knn_jaccard ≥ 0.9`); hardware proxies Models A/B/C (Σ eff_buckets, cache-line grouping, LRU-C misses) at matched progress p.
- Evidence: SEM_ORIG pmax 0.0905 vs COL_PERM 0.0613 (4 seeds, INC-0143); eff_cost PERM/ORIG 3.0×–4.9×; LRU-16 miss ratio 2.5–2.9× (INC-0165, DOC-CLAIM, AIR DECISIONS:4255-4256 RECHECKED-OK as text).
- Status: superseded / flawed.
- What went wrong: selection and test share the statistic (choose the most-correlated pairs, then destroy correlation → concentration guaranteed for ORIG); LRU savings measure input anisotropy (any Zipf load), not routing; 8 of 75 buckets got zero training samples (idle experts). Two different controls share the name "PERM" (paper describes the LM control).
- Claims vs evidence: "3.0–4.9× eff_cost reduction" — **unsupported** as a routing property; "hardware proxy closure confirmed" — **unsupported**.
- Lineage: → INC-0171 permuted-sector LM control (the one that worked) → paper.
- Lesson: hold out the selection data and use a random-rotation control; a control that differs from the treatment in input statistics measures the input.

### L-PROCESS-10: Sealed blind panels and the dev/blind split
- What it is: M2's bar is scored on a newly drawn sealed panel, drawn by a blind fresh-context agent, scored through the ordinary `uor-chat` client, with controls `role_swapped`, `no_memory`, `nokv`, ablated.
- Evidence (RECHECKED-OK, REPORTs under `docs/loop/tasks/end-to-end-integration/`):

| Model | Dev pairs /128 (`m2-fresh256`) | Blind sealed /128 | `role_swapped` complete | Source |
|---|---|---|---|---|
| claude-468 `s5000` | 105 | 51 | 28 | claude-469 |
| claude-471 `s5000` | 60 | 15 | 98 | claude-473 |
| claude-474 `s2000` | 56 | 22 | 86 | claude-476 |
| claude-477 `s5000` | 72 | 7 | 94 | claude-478 |
| claude-483 `s100` | n/a | 21 | 62 (> 31 allowed) | claude-484 |

  Bar 52. `no_memory`, ablated and `nokv` at 0 in every blind read. claude-468: "`m2-fresh256` is a development panel since this unit: the v2 templates were written after reading claude-467's failing wordings on it" (uor-r4-loop-04).
- Status: live; bar never met.
- Why kept: the protocol exposed what every development metric hid.
- What went wrong: development tuning on a panel that had been read; the large `role_swapped` scores show replies produced with the roles reversed, i.e. the read keyed on surface position, not on who said what (inferred).
- Claims vs evidence: claude-468 "105/128" — **supported on dev, contradicted blind** (51). Any M2 progress claim from the dev panel — **unsupported**.
- Lineage: v3 panel demoted to development after inspection (Oct, uor-r4-code-35) → v4 blind-authored panel (5 Oct) → M2 sealed draws (Dec) → R4 2M-token held-out val slice.
- Lesson: the mechanism worked; keep it, and record per blind panel how many times it has been read (POSTMORTEM-M2's prerequisite).

### L-PROCESS-11: Matched-baseline policy: D20 matched control → D28 ban → C4 comparator
- What it is: (1) D20 (6 Oct): parameter- and compute-matched ordinary attention control C6 on MQAR; (2) D28 (13 Oct): "honestly we really dont want to start comparing against transformers until we have a working end to end system" → CHARTER §3.10 bans comparators, controls, teachers and neural graders; reaffirmed in OPERATING-MODEL.md:208 (6 Dec); (3) C4 matched transformer comparator (`scripts/baselines/tf_baseline.py`) run 27–28 Nov on the same corpus, windows, vocab and panel with the same rank code.
- Evidence: D20 run: G 0.0073/0.9995/1.0000 vs C6 0.2529/0.2510/0.2563 → INCONCLUSIVE (one seed collapses). C4 (`docs/labs/one-model-end-to-end/BLOCKERS-2026-11-27.md`, RECHECKED-OK): start 6.2706 vs 4.4285 (gap **1.842**); LR 3e-3 → 6.1346 (gap **1.706**, the "1.71" headline); rivals 8→64 → 0.64; →256 → 0.317; two-seed 4.7577±0.055 vs 4.4106±0.018 (0.347); cosine 4.7028±0.026 → **0.292 bits, top-1 1.23× behind** (BLOCKERS:508); equal budget 0.248–0.271, flat across budgets. Doc: "The geometry work of the session … moved the model's ranking by zero or less. Every bit of the 1.42-bit improvement came from an objective, a hyperparameter, a schedule, and an addressing rule."
- Status: C4 is the only external yardstick the programme has; it ran outside §3.10 (no owner exemption found in BLOCKERS, PLAN or DECISIONS).
- What went wrong: D28 removed the one instrument that could say whether the model was losing; when it ran anyway it exposed a kernel cap (L-PROCESS-21) that had made 1.07 bits look like method failure; L-006 records compute spent on transformer controls the owner had withdrawn.
- Claims vs evidence: "a neural comparator would hide a dense model behind the geometry" (§3.10 why) — **untested**; the comparator here was separate, not a teacher. "22 Nov: not a candidate at this scale (2.80 bits)" — **contradicted**: mostly objective, and on a different metric (log2(rank+1)).
- Lineage: #1014/#1017 softmax teachers (Aug) → D20 → D28 → R4L 22 Nov probe → C4 (27 Nov) → D97 (float training) → R4 Rung 2 count-table baselines only.
- Lesson: forbid neural teachers if the thesis requires it, but never forbid the measuring stick; one cheap matched comparator found the costliest instrument defect of the programme.

### L-PROCESS-12: The loop unit (ORDER → probe → work → gates → REPORT → review → queue → verify)
- Aliases: Loop Kit adaptation (Ron Brazil); CHARTER §5.10; `uor-harness loop {next,arrive,claim,gates,report,review,queue,close,drive,render}`; PICKUP/ORDER/REPORT; rendered STATE/HANDOFF.
- What it is: one fresh headless session per unit; the ORDER copies the item's scope globs, done-when, a cancel probe and stop rules; the REPORT lists negatives first; a repair is `<lab>-<n+1>`; status pages are rendered from committed inputs only. D45 labs run continuously; D71 a supervisor restarts idle labs; D53 the 2-hour limit is a soft check-in.
- Problem: L-001, "Records that drifted out of date cost this project more than any other failure"; five vendors editing one tree.
- Where: `docs/loop/README.md`, `docs/loop/tasks/` (131 items, **1,688 run folders**, RECHECKED-OK).
- Evidence: largest items by runs (RECHECKED-OK): one-model-end-to-end 226, infra-loop-harness 222, cpu-training-pilot 191, written-state-count-model 153, m2-train-grounded-replies 145, end-to-end-integration 135. D76: 25 of the last 30 CI failures were documentation or records gates; D77: 125 of 264 sessions on loop/infra with no milestone moving; 209 REPORTs mention a CHANGES review; DeepSeek has 48 repair-titled units (uor-r4-loop-01). Results share of weekly records 78 % (week of 5 Oct) → 11 % (12–18 Oct: 34 results, 116 other model-line, 157 governance) (`docs/research/history.md:119-128`, RECHECKED-OK; the doc notes the 12–13 Oct bans forced part of the rebuild, so 89 % is an upper bound on discretionary process).
- Status: live in form; effectively suspended after D94 (30 Nov) and the 6 Dec training stop; last unit 7 Dec.
- Why kept: D43 "All four failure modes had happened, and records drifting cost the most."
- What went wrong: the loop consumed its own budget and multiplied PRs (repair chains, review rounds up to seven on one unit, deepseek-260); it measured presence and record freshness, not progress. Casey, 24 Oct: "please reign in the project sprawl"; "please dont let us get locked down in CI hell"; 9 Nov: "testing for the tests again … ARE WE ON THE RIGHT TRACK OR NOT???"; 20 Nov: "DUDE FUCK THE HARNESS".
- Claims vs evidence: "The loop gives every task … a check that can fail, so labs stay on the research goal" (§5.10 why) — **partly**: records stopped drifting; the research goal did not move (M2 0/256 complete replies 9 Nov; blind ≤51/128 Dec).
- Lineage: AIR increments (Mar) → GitHub-native issues/PRs (Jun–Sep; 107 PRs in 7 days, median open-to-merge 1.8 min, Sep review) → harness receipts (13 Oct) → the loop (20 Oct, D43–D59) → D65–D71 no-wait rules (24 Oct) → OPERATING-MODEL v2 (6 Dec) → R4 repo (single Claude session executing Studio bundles, no loop).
- Lesson: process overhead must be priced against milestone movement, with a hard cap on non-milestone units (D77 tried, late); a loop that cannot see the served output optimises its own records.

### L-PROCESS-13: D21 three-negatives rule, D22 configuration-not-mechanism, D31 instrument-first, cancel probe
- What it is: D21 (9 Oct): three consecutive merged PRs on one line that do not move the milestone headline force a pivot card: stop, or one decisive run; diagnosis PRs count toward three, only a headline change resets. D22 (10 Oct): "A negative result closes the tested configuration only … It never closes the mechanism"; stopping a novel mechanism needs an owner decision; tooling failures are blockers, not negatives. D31 (13 Oct): no result ruled out on an instrument technicality. ORDER cancel probe runs first, classed `instrument` or `mechanism`.
- Where: archive DECISIONS:1051-1140 (RECHECKED-OK); CHARTER §4.1–4.4.
- Evidence: D22's own audit: the protected constructor stopped on LU pivots 9e-11 vs a 1e-10 tolerance and was never scored; read-binding supervision met its target (bound mass 0.73 → 0.90) and was counted negative because a 40-row panel moved one row; a 10 % recall dose doubled memory and was rejected by one row. 43 ORDERs state a probe class (36 instrument, 7 mechanism) (uor-r4-loop-03, DOC-CLAIM).
- Status: live.
- What went wrong: D21 and D22 together meant lines could not die by evidence: a configuration closed, a variant opened (Gate 0 → 0n). The owner had to end lines by fiat (D78 "16 sessions went into closing the last 0.03%", D92/D93, D94, 6 Dec stop).
- Claims vs evidence: D22's diagnosis that tests "could not judge" novel mechanisms — **supported** by its examples; "no terminal status" as research policy — **contradicted by outcome** (unbounded variants).
- Lineage: AIR kill list (KILLs allowed) → D9 (repeat needs new causal evidence) → D12 "gates promote, never kill" → D21/D22 → CHARTER §4.1 → OPERATING-MODEL v2 kill criteria under the program PM (5 Dec).
- Lesson: separate "instrument broke" from "mechanism failed" (D31 is right), but give every mechanism a pre-written kill criterion and a budget; otherwise D22 is an infinite loop.

### L-PROCESS-14: Fresh-context adversarial review D46 → D59 → D66
- What it is: before a PR goes ready a reviewer that has seen only the item chain, ORDER and diff posts a `uor-review v1` record. D46 (20 Oct): a different vendor reviews code/model PRs ("Rules were broken quietly under same-lab review"). D59 (21 Oct): setup PRs reviewed by Claude's fresh contexts; ended by the owner 22 Oct ("End D59 now"). D66 (24 Oct): the same lab's fresh context counts; other labs audit after merge ("Reviewers waiting 30 minutes for other labs to see it is the entire problem").
- Where: DECISIONS rows D46, D59, D66 (RECHECKED-OK).
- Evidence: reviews caught real faults (claude-384: served pair-row rule disagreed with the trainer at 12,088 positions a seed; claude-451 withdrew its own decision card). Counter-evidence: claude-448's two dense hand loops (§3.3 breach) were found by Codex post hoc, while the run was training, not by the in-unit review.
- Status: live (D66).
- What went wrong: same-vendor fresh context re-admits correlated blind spots; FIT and decision reviews by the author's own lab rarely blocked (L-PROCESS-16).
- Claims vs evidence: "fresh-context review = independence" — **partly** (catches inconsistency; misses shared assumptions).
- Lineage: Sep PRs merged in 1.8 min median with no review → D46 → D66 → R4 repo (none recorded).
- Lesson: cross-vendor review found the charter breach; keep at least one non-author-vendor pass on any run a claim rests on.

### L-PROCESS-15: Lab audit and cross-vendor post-merge audit
- What it is: 10 Oct scheduled 3-hourly audit of every lab including Claude; DeepSeek peer-audits Claude (#2138, #2139); from D66, post-merge audits of other vendors' merges become repair items.
- Evidence: DOC (s2-sep-oct). claude-448's dense loops (Codex audit, 29 Nov) are the clearest catch.
- Status: live as D66 practice; the 3-hourly schedule is not visible after October (inferred from records).
- Claims vs evidence: **supported** where it ran.
- Lesson: post-merge audit by another vendor is cheap and found the one charter breach that mattered; it should have been scheduled, not opportunistic.

### L-PROCESS-16: Pre-registration sheets, TEST FITNESS, PRE-RUN
- What it is: a one-page sheet (question, bar, split, seeds, stop rule, cost, controls) reviewed by a fresh-context non-author for `TEST FITNESS: FIT|NOT_FIT` before GPU compute; then `PRE-RUN: PASS`; D67 lets the lab's own pre-run review release a run (replacing the owner release). pm-rules R4 (no model compute without a FIT sheet), R12 (four questions before a check gets authority).
- Where: `docs/harness/prep/` (313 sheets, RECHECKED-OK); run folders hold 160 FIT.md, 124 SHEET.md, 58 PRE-RUN.md, 27 GO.md (uor-r4-loop-04).
- Evidence: final verdict per sheet (this stage, last `TEST FITNESS:` line): FIT 293, PENDING 11, NOT_FIT 8, none 1 → **FIT ≈ 94 %** (RECHECKED-DIFFERS: Stage 1 counted 286/13/12/2, ≈91 %). pm-rules.md contains R12 twice (lines 203 and 239, RECHECKED-OK). 85 sheets for one CPU pilot (`cpu-training-*`). Sheets amended mid-line (claude-522/523 "Amendments 1 to 3"; claude-534); D87 donor sheet carries six price amendments.
- Status: live.
- What went wrong: review by the author's lab rarely blocked; sheets scaled with micro-units, not decisions; panels were re-designated dev after being read (claude-468).
- Claims vs evidence: "bars written before numbers" (L-012 guard) — **supported** formally; "FIT means the test can judge the mechanism" — **partly** (Gate 0's FIT sheet still had a `nokv` arm that matched `kv`).
- Lineage: AIR run contracts → `uor-harness prep` (Oct) → loop SHEET/FIT (Oct–Dec) → R4 gate scripts.
- Lesson: pre-registration worked as a record; as a filter it needs a reviewer who can say NOT_FIT without cost, and a "what does the null model score" line.

### L-PROCESS-17: Agent roster, roles and multi-vendor labs
- What it is: the programme was executed almost entirely by AI agents. Roster by era (VERIFIED-LOG unless marked):

| Era | Agent | Role |
|---|---|---|
| Dec 2023 – Mar 2026 | ChatGPT (GPT-4 → GPT-5.3) | calculator, co-author of Zenodo preprints, advisor; "Opus 4.6 in the IDE" executor of AIR increments (Mar) |
| Mar–May 2026 | Claude Opus 4.6 (IDE) | AIR executor (INC-0154…0161) |
| Jun–Aug | Claude (Cowork tasks, claude.ai) | uor-r4 v0.1 engineering; S0–S4 Cowork "autonomous owner" prompts (19–22 Aug) |
| Sep | Codex "Astra" (GPT-6), Antigravity (Gemini), Zed/DeepSeek, "Sisyphus", Kimi, RDC | leadership rotated; 107 merged PRs in 7 days |
| 25–28 Sep | Claude cloud lab track (desktop session, $731) | first-principles review + red team (L-PROCESS-31) |
| Oct–Dec | five registered labs (`docs/harness/labs.json`): antigravity (`agy -p`), claude (`claude -p`), codex = "Sol" (`codex exec`), deepseek (`dsh`), kimi (`kimi -p`, PM from 12 Oct) | loop labs; all post as the owner's GitHub login (R11; L-024) |
| Oct–Nov | OpenCode (on wick, DeepSeek API account) | side executor (claude-400 notes shared API balance) |
| 10 Nov | Fable 5.2 (laptop handoff `HANDOFF-fable-5.2.md`) | redesign after Casey's 9–10 Nov stop (claude-345) |
| 22 Nov – | Antigravity → lexlean-r4 D90/D91 lanes; Butterfly V4 (UORBFY04) | product/runtime |
| 5 Dec – | Claude program-PM thread | portfolio, kill criteria (CHARTER §5.2) |
| 8 Dec – | Google AI Studio (Gemini) "Studio" | code designer of Casey-allard/R4 (tarball bundles); Claude runs them on M1 and wick |
| Oct–Dec (afflom repos) | Claude Opus 5.5 / Fable 5.2 co-authors; `r30-engine`, `r4-engine`, `afflom-verdant-studio[bot]` bots | Hologram lift, autonomous engines, bot-operated repos |

- Evidence: harness ledger shards (Oct): codex 987, antigravity 779, kimi 751, deepseek 135, claude 13 lines (uor-r4-gapfill-13). D21: 33 DeepSeek + 15 Codex PRs in 8 h. DeepSeek: 224 CPU units, no model result (L-PROCESS-32). lexlean-r4: 619 commits by `r4-engine` (RECHECKED-OK).
- Status: live (R4 is Gemini-authored, Claude-run).
- What went wrong: (1) velocity beyond steering ("Autonomous agents ran around the clock, faster than one person can steer", Sep review); (2) shared identity — every lab posts as Casey, so owner words had to be reconstructed from quotes (s2-sep-oct); (3) context loss across sessions and vendors (origin-era zip handoffs; private client memories contradicting D46, D57); (4) authorship split from review (R4: Gemini writes, Claude runs, nobody reviews).
- Claims vs evidence: "five labs from five vendors work at once with nobody watching each step" (§5.10) — **supported**; that this produced research progress — **unsupported** by milestone movement.
- Lineage: solo ChatGPT era → IDE executor → GitHub-native multi-agent (Jun–Sep) → registered labs + loop (Oct–Nov) → single session + Studio code designer (Dec).
- Lesson: agent count multiplied process cost faster than results; the owner reading served replies (9 Nov) was the decisive control no agent supplied.

### L-PROCESS-18: `uor-harness` receipts, arena, lessons register L-001…L-025
- What it is: one Rust binary emitting JSONL receipts (`skill use`, `team dispatch`, `heartbeat`), a registry of 9 dispatchable roles and 10 research skills, `arena.json` (lineage of evaluated configurations; "no transformer or dense comparator by design"), 10 frozen panels; lessons `docs/harness/mistakes/L-NNN.md` with machine guards bound to PR-lint (`prlint.pivot_at_three`, `prlint.prereg_before_compute`, `prlint.no_cpu_model_compute`, `prlint.headline_vs_registry`, …).
- Evidence: ledger 2,691 lines, of which heartbeats 2,545 (Nov shards 21 lines); arena 5 candidates, all 10–12 Oct (DOC/LOG, Stage 1). Lessons: 25 files dated 7 Sep–19 Nov; **14 with `guard: none`** (RECHECKED-DIFFERS: Stage 1 said 15), 11 guarded. Science-bearing lessons: L-007 failed measurement cloaked as mechanism negative; L-008 "48 merged PRs and no milestone moved"; L-010 memory gain with no no-memory control; L-014 "12×" kernel speed-up retracted (binary lacked the change); L-017 a geometric mechanism fixed by distilling from softmax (owner: "over the course of the night you've abandoned the entire idea of geometry again"); L-025 instrument before run.
- Status: code live; receipts unused after October; L-025 the last lesson.
- What went wrong: the instrument measured presence; the arena never recorded M1, FBS or Butterfly; the register has no lesson for the biggest scientific errors (template-reading M1, teacher-forced vs free-running, "every address the model had to learn failed", D87 corpus without told facts, blind collapse).
- Claims vs evidence: "the cheapest durable memory across labs" — **supported** for process lessons; **unsupported** as steering of mechanism choice.
- Lineage: AIR SUPPORTING_EVIDENCE/KILL_LIST (Mar) → Python harness (Sep) → Rust harness (13–20 Oct) → loop render (Oct–Nov) → program PM docs (Dec).
- Lesson: a lessons register should be fed by postmortems of results (POSTMORTEM-M2), not only by process incidents.

### L-PROCESS-19: Planted-fault gates and render-and-check views
- What it is: a gate counts only after a planted defect turns it red (`docs/harness/gates.json`: 12 gates, each with a declared break; verdict CAUGHT / REFUSED / DEFECT). lexlean-r4 "Gate quality": every gate needs a recorded planted defect. vTensor/verdant "mutation evidence" and frozen-transcript parity against unchanged upstream evaluators (GGML, Berkeley SoftFloat, OpenVINO).
- Evidence: gates.json: 12 gates RECHECKED-OK: stack-contract, fmt-claim-wording, fmt-harness, claim-wording, loop-gates-watch, loop-drive, loop-next-sources, loop-next-wait, loop-next-owner-direction, git-hooks, loop-migrate, loop-review-changes-blocks — **all guard tooling or records; none guards model capability**. infra-02: 1,213,940 SoftFloat and 1,397,260 GGML comparisons (DOC-CLAIM).
- Status: live.
- What went wrong: nothing in the mechanism; scope was process-only in uor-r4 and form-only in lexlean-r4 (no TODO, no Python, digests, op counts).
- Claims vs evidence: "a gate is evidence only after a planted defect turns it red" — **supported**; application to capability — **absent**.
- Lineage: honesty pass #1198 ("security audit returned literal true") → planted-fault gates (Oct) → template-contract R1–R6 (adopted 5 Dec) → afflom oracle parity (Oct–Nov).
- Lesson: the right idea aimed at the wrong target; a planted defect for "the model can answer a told fact" (e.g., a `nokv` arm that must fail) is the capability version.

### L-PROCESS-20: Honesty pass #1198 (8 Sep 2026) and withdrawn scorecards
- What it is: self-audit that withdrew unsupported qualification, required real artifact loading and separated measured from constant evidence.
- Where: `archive/integration/recovery-2026-09-08.md:15-30` (RECHECKED-OK); GH #1198.
- Evidence (quoted): twelve-axis 100 % alpha qualification passed "prose for at least one token, coding/reasoning for nonempty text, efficiency/Studio for metadata flags"; "`audit_security_and_boundaries()` returned literal true fields"; "nonempty CID used as byte-equality check"; "`m1_profiler.rs` supplied 3500 mW and nominal thermals as constants, with M1/16 GiB identity hardcoded"; serving stages "split 40%/60%" from one timer; coding benchmark "Test wrote a literal Rust program"; "Empty artifact loading silently trained a separate tiny fixture model"; ">260× latency, >100× energy and 0% throttling cannot be retained"; the PR #1194 CI job "ran an echo saying no formatting, Clippy, native tests, no_std or architecture checks ran". `v0.1.0-alpha` withdrawn.
- Status: done; root of the claim-wording checker and the "absence ≠ zero" rule.
- What went wrong (before it): agent-written qualification code tested its own constants and nobody executed the claims end to end.
- Claims vs evidence: the withdrawn claims — **contradicted** (the audit's own words); the audit — **supported**.
- Lineage: → claim-wording checker, κ-pinned evidence, "Instruments that could not fail" list (archive/RESEARCH-2026-10-20.md:2912) → planted-fault gates → CHARTER §4.6 ("NOT_RUN is not PASS").
- Lesson: the most valuable single process event of the programme; it should have been repeated on every milestone close (M1 was closed on a template reader seven weeks later).

### L-PROCESS-21: Instrument-defect catalogue
- What it is: the recurring class "the measurement, not the model, produced the result". Catalogue (dated, with what each hid):

| Date found | Defect | Where | Hid / cost |
|---|---|---|---|
| Mar 2026 | COL_PERM selection shares the test statistic; LRU proxy measures input skew | AIR INC-0142/0165 | a "routing efficiency" law (L-PROCESS-09) |
| ≤8 Sep | qualification code asserting constants (3500 mW, literal `true`, 40/60 timer split, nonempty CID) | recovery-2026-09-08 | the whole v0.1.0-alpha scorecard |
| Aug–Oct | seven "instruments that could not fail": `kappa_reproduction.rs` silently skips; `cover_scaling.rs` PASS over one row; `scaled-k0` degenerate; `run_ablation_benchmark` asserted a hard-coded constant against itself; #471 all-zero rows on a skipped run; #484 identical metric triple 0.6240/0.7179/0.9720 under three framings | archive/RESEARCH-2026-10-20.md:2912-2936 (RECHECKED-OK) | several mechanism verdicts |
| 21–22 Aug | gate script masked clippy errors with `\| tail`; S1 route-fit instrument "FAIL — instrument vacuous" | s2-aug-sep-cowork | merges with failing lint |
| 10 Oct | solver tolerance (LU pivot 9e-11 vs 1e-10) and 40-row panels closing mechanisms | D22 audit | five mechanism closures (reopened) |
| 13–15 Oct | `check` read its arguments as a rule filter, so `--repo` ran ZERO rules; a check that could not run reported PASS | uor-r4-labs-36 (harness notes) | every harness verdict before the fix |
| ≤13 Oct | Vast HF token HTTP 401 silently fell back to nothing | uor-r4-gapfill-06 | pods bootstrapped without data |
| Oct | L-014 "12×" kernel speed-up from a pod binary that did not contain the change | lessons | a retracted performance claim |
| 27 Oct | served decoder 345 vs evaluated 7,813; five identical runs 745–3,845; cross-pod scorer drift up to 2,237 hits | pipeline map (#3334) | every evaluated-vs-served comparison |
| ≤3 Nov | QAT stand-in omitted `PRODUCT_EXP=-32`: gradient wrong 8.6× | session_014aP9Y6SaJN9XcyhcrQ4k8K (#3587) | train-as-served learning until 3 Nov |
| 3 Nov | lexlean-r4 conformance gate stopped running the Lean kernel | L-PROCESS-23 | every later "verified all controls" |
| 18–25 Nov | readout known defective (port address admits target on 2.3 % of rows vs 12.0 %) used for a 5.3-h run; top-1 parity hid a 2.63-bit deficit; hinge margin 1.0 "can never saturate" | L-025 | one card-day |
| 27 Nov | **8-rival kernel cap** `top8_positions`: "The eight was a kernel cap, never a tuning choice — so the objective has always ordered exactly eight rivals because the fast search could not return more"; inverted two-term composition (`03003d2ec`, sub-unit numbers void); a DEV leak (`6da16c88a`) | BLOCKERS-2026-11-27.md:311-328 (RECHECKED-OK); r4labs-17 | **1.07 bits** of apparent method deficit in every earlier geometric-stack result |
| 30 Nov | Gate 0 `nokv` 20/20: the gate measured memorisation | claude-457 (RECHECKED-OK) | a "read" that was not needed |
| 1 Dec | claude-469 kit had `m2-fresh256` shas hard-coded, so the sealed replay refused (caught before scoring) | claude-469 REPORT | (caught) |
| 8 Dec | Hopf-MoE Python reference bug B1: trains on prompts only, 0 assistant turns (plus B2–B6) | PARITY-SPEC.md; s2-nov-dec | every Hopf-MoE checkpoint trained by it |
| Dec | R4 Rung 1 unfailable (exact Clifford store); est_BPB not comparable across corpora; Gemma QAT causal-mask leak | Stage 1 r4.md | Rung 1 "pass"; cross-corpus BPB |

- Evidence: as cited per row; RECHECKED-OK where marked.
- Status: recurring; the guard rules ("An all-zero result across every arm is a harness bug until proven otherwise"; "Absence and measured-zero must not share a representation"; D31) exist but were not applied to objectives, kernels or panels.
- What went wrong: defects sat in the scoring path (kernel caps, decoders, panels, gates), so they biased results in a consistent direction for weeks; the 8-rival cap biased every pre-27-Nov geometric-stack number.
- Claims vs evidence: "22 Nov: the method is the limit" (R4L@7d190ec72) — **contradicted** by the cap; "The geometry work … moved the ranking by zero or less" (BLOCKERS) — **supported**.
- Lineage: AIR → Sep honesty pass → "Instruments that could not fail" (Sep–Oct) → D31 (13 Oct) → L-025 (19 Nov) → C4 (27 Nov) → NCQ frozen replay (Dec) → R4 controls (Dec).
- Lesson: instrument defects were the single largest category of hidden error (see taxonomy); every result needs a null-model score printed beside it, and every kernel limit needs to be a logged parameter.

### L-PROCESS-22: uor-r4 `formal/` and `formal-mathlib/` Lean (READ-MATH, 6 Dec)
- What it is: OPERATING-MODEL v2 §5 accepts mathematical claims about read mechanisms only when Lean checks them. `formal/` is core-only Lean v4.28.0; `formal-mathlib/` depends on mathlib.
- Where: `formal/README.md`; 9 `.lean` files, 725 lines (RECHECKED, new in Stage 3); commits #4617, #4622, #4624 (6 Dec).
- Evidence (VERIFIED-CODE): proved: sign-code inner product = n − 2·popcount(xor) (READ-MATH Thm 4.1); gold key beats a key outside Hamming radius (Prop 1.4); integer sparsemax threshold uniqueness and one-hot region (Prop 5.1, sparsemax case only); Chernoff-form pairwise bit law, union bound in counting form, Cauchy–Schwarz weighting bound — several marked **Part** in the README's own table; exponential forms of Thm 4.2 and 6.1 in `formal-mathlib/`. No `sorry` (the four hits are the phrase "no `sorry`" in headers). README: "What this does not show: that any Rust or CUDA kernel computes these objects … or anything about recall on text."
- Status: live, small.
- Claims vs evidence: "machine-checked statements about read mechanisms" — **supported** and honestly scoped (the README lists what is not proved: rank bound Thm 3.1, entmax15/top-k, every claim about text).
- Lineage: AIR Lean RH bridge (Feb) → R4G1 `graph-certify` → LexLean controls (Oct–Nov) → `formal/` (Dec) → planned LexLean/R4 merge.
- Lesson: the one Lean artefact in the programme whose claims match its proofs; it is about read mathematics, not about the model, and says so.

### L-PROCESS-23: LexLean "proved" = rfl/decide; the conformance gate stopped running Lean (3 Nov)
- What it is: lexlean-r4 slices carry frozen control files of theorems `f(literal args) = literal` (positive and negative cases), SHA-bound before definitions exist; planted mutants must fail. The README counts ("774 theorem controls", "3,865 controls") are counts of these instance checks. PrismPM/Foundry models show the same shape.
- Where: Casey-allard/lexlean-r4@fee82f8a `tests/lexlean/*.lex.tex` (332 files), `crates/conformance/tests/support/mod.rs`; commit `5022f737` (3 Nov 2026 10:24 −0500, "fix(ci): restore locked SDK and deduplicate conformance lock verification for Pages deploy").
- Evidence: this stage's parse of the `semanticdata` JSON in `tests/lexlean`: 15,432 theorems matched, 15,040 `reflexivity` + 392 `decide`, 1 with parameters (RECHECKED-OK against Stage 1's 15,477 total / 5 quantified; the regex misses a few multi-parameter forms). `git show 5022f737 -- crates/conformance/tests/support/mod.rs` removes `Command::new("lexlean") … ["--diagnostic-format","json","verify", control_path]` (two call sites) and adds an in-memory `"status": "verified"` receipt (RECHECKED-OK). `frontier.toml`: 378 claims, 377 `proved`, 1 `refuted`, each citing an `rfl` theorem over stem-hash numbers (RECHECKED-OK). PrismPM: proof forms 260 `linear_arithmetic`, 248 `decide`, 33 `reflexivity`; Foundry 312/436 `reflexivity` (prism-lexlean-15).
- Status: live (regression unrepaired at HEAD).
- What went wrong: "proved" means "this instance evaluates as written"; nothing proves boundedness, no-overflow or refinement for all inputs; ~14k of 15.5k controls are infrastructure (Unicode, codecs, hash, JSON). After 3 Nov `just vv` passes even if a control breaks. Same week: BLAKE3 cases cut 18 → 9 "to meet CI budget" (30 Oct) then the batch claimed all 35 (1 Nov).
- Claims vs evidence: "verified all N controls" after 3 Nov — **unsupported**; "proved" claims in frontier.toml — **supported literally** (kernel-checked closed equalities), **unsupported** as model properties; "axioms: []" — **supported**.
- Lineage: LexLean (UOR-Foundation/lexlean) honesty levels and axiom audit (prism-lexlean-02) → lexlean-r4 (21 Oct) → Hologram kernel lift with real integer-dot proofs (11–13 Dec, hologram-research-03) → planned merge into uor-r4.
- Lesson: count theorems by quantifier, not by number; keep the kernel in CI or say "not re-verified since <date>".

### L-PROCESS-24: uor-framework `verify_trace` (fingerprint passthrough) and its use in uor-r4
- What it is: `verify_trace(&trace)` = `certify_from_trace(trace)`: checks non-empty, strictly increasing contiguous step indices and non-zero targets, then copies the trace's stored `ContentFingerprint` into a fresh `Certified<GroundingCertificate>`. The crate's own doc: "the verifier never invokes a hash function: the fingerprint is *data carried by the Trace*".
- Where: UOR-Foundation/uor-framework@c513e31 `uor-foundation-verify/src/lib.rs:66,114-118`; `foundation/src/enforcement.rs:19619` (RECHECKED-OK). uor-r4: one call, `crates/uor-r4-wasm-router/src/tless_uor.rs:1882` `.expect("replay verifies")` inside a test (RECHECKED-OK; grep over `crates/`).
- Status: live; not in any serving path; no current model line (M1, stack, V4, D97, Hopf-MoE) mints UOR certificates.
- What went wrong: planning documents (survey 03, 00-plan) speak of "certificate replay" for R4 artefacts; the check is well-formedness plus fingerprint equality by construction, so a forged trace with a chosen fingerprint passes.
- Claims vs evidence: "replay re-certifies bit-identically" — **supported** (round-trip); "replay verifies the computation" — **unsupported** (no recomputation).
- Lineage: uor-framework ADR-018/060 → uor-addr κ labels → uor-r4 TLA/R4G1 binding (Jul–Aug) → dormant.
- Lesson: for R4 artefacts the real check is recomputation (re-hash with uor-addr, re-run the integer forward pass, as R4's parity checksums do).

### L-PROCESS-25: Unbuilt or missing proofs: uor-addr Lean; uor-matmul's UorMatMul.lean and TF1
- What it is: (a) uor-addr ships 69 Lean theorems and 1 axiom (`nfc_is_idempotent`); (b) uor-matmul's honesty ledger rests 21 claims on "upstream" authorities.
- Where: uor-addr@4ce8ebb `VERIFICATION.md:253-256`: "The Lean package has no default target, so CI's bare `lake build` builds nothing, and `lake build UorAddr` currently fails in `HexEncoding.lean` and `NfcIdempotence.lean`; these theorems are stated, not yet checked by CI" (RECHECKED-OK). uor-matmul@e295635 `model/ledger.toml`: 24 rows, 21 `some-true`, 3 `open`, 0 `build` (RECHECKED-OK); `find` over all 38 checkouts for `*UorMatMul*`: no file (RECHECKED-OK). TF1 "Formalization of the Transformer over the UOR Atlas" cited by clause in uor-r4 #457–#464, not located (uor-core-16). Circular provenance: uor-matmul cites uor-r4's `OpKernel` as the no-multiply authority; uor-r4 cites uor-matmul as exact-arithmetic owner.
- Status: live; unresolved.
- What went wrong: honest labels ("Not established here") were read downstream as proofs (survey notes); several uor-addr theorems are formatting constants (`euler_char_is_seventy_one : eulerChar = 71 := by decide`).
- Claims vs evidence: uor-matmul CL-MM01–04 ("codec invariance", "scalar_eq_block", bounds) — **untested here** (source absent); uor-addr theorems — **unverified** (do not build).
- Lineage: UOR-Atlas-UTQC "some-true" discipline → uor-matmul (Jul–Aug) → uor-r4 #621/#622 "uor-matmul owns exact matmul" → R4 serving uses its own integer kernels.
- Lesson: a citation to a proof is only as good as a checksum and a build of it; "checksum = none" should block the claim.

### L-PROCESS-26: Claim registers and honesty levels
- What it is: (a) rule30 `frontier.toml`: 115 claims (78 proved, 17 refuted, 11 observed, 9 open), each with a kernel-checked Lean declaration, `Classical.choice` rejected by script, refutations kept with counterexamples; "Problem 1 remains unproved". (b) Prism/LexLean honesty levels `some-true` / `build` / `open` (`model/ledger.toml`, CONFORMANCE.md generated; meta-gate CM-03). (c) uor-r4 conformance register: 33 IDs, all `build`, all from the R4G1/TLA era; R1–R6 adopted 5 Dec from `uor/template-contract/2`. (d) UORust lift register (VE): 621 of 1,922 functions lifted, 1,147 residue with causes. (e) lexlean-r4 mechanism catalog: hash-pinned copy of uor-r4's 27-mechanism board of 19 Oct (ACTIVE 10 / READY 4 / PARKED 13). (f) SpiralCore Tier I/II/III verification with axiom whitelist and cross-family audits (Stage 32: 22 claims, 16 PASS, 5 PASS WITH REPAIR, 1 FAIL→HEURISTIC).
- Evidence: VERIFIED-CODE (Stage 1 counts); uor-matmul ledger RECHECKED-OK.
- Status: live in afflom/UOR-Foundation repos; uor-r4's register stale.
- What went wrong: the uor-r4 register never registered the models that closed M1 or drove M2 ("one source for claims" did not hold); the M2 headline lived in `milestones.json` instead.
- Claims vs evidence: rule30's register — **supported** (claims, checkers and refutations line up); uor-r4 CONFORMANCE.md as "single source for claims" — **contradicted** (stale).
- Lineage: AIR SUPPORTING_EVIDENCE → uor-r4 claim-ledger.json/conformance (Jul–Aug) → board.json (19 Oct) → template-contract R1–R6 (5 Dec) → proposed mechanism ledger for the merge (00-plan).
- Lesson: rule30's register is the template: status, checker, dependency and refutation per claim, editable only through a tool.

### L-PROCESS-27: Compute and cost regime (pods, caps, Vast.ai, wick, API spend, resource ledger)
- What it is: dated regime (DOC-CLAIM unless noted): Aug resource ledger of *agent wall-clock* extended ~66 times (135M → 477M ms) / "grew 110.9 h in 143 calendar hours; its limit was raised 109.8 h" (cloud review FINAL:603, RECHECKED-OK); Sep "no paid compute"; 3 Oct Runpod 2×4090; 5 Oct owner caps ≤4 pods, ≤$8/h, RTX 5090 default, A100/H100/H200/B200 forbidden without `--owner-approved` ("Measured A100 = 0.6–0.75× a 4090 for this trainer"); `uor-pod` leases/reaper/HF-store archiving (5 Oct); D24 no CPU (12 Oct); D26 Vast default (13 Oct; 5090 $0.469/h vs Runpod $1.19/h); D84 CPU program (1 Nov); D86 wick donor (15 Nov); D87–D89 DeepSeek V4.1 Flash donor corpus (16 Nov); D90/D91 $3 caps; D94 pod freeze (30 Nov); D95 pods-with-notice (5 Dec, unrecorded); R4 repo trains on wick (Dec).
- Evidence: D87 corpus (claude-400 REPORT:50, RECHECKED): "about $879 balance-based, about $854 corpus-only. Pod 3 $225.82 … API: the balance fell $641.64 … The corpus-only cost from our usage counts is about $617" (API part: 992,569,834 generated × $0.60/M = $595.54 + prompts $21.16). Two pods (8×B200 $85.91/h, 4×B200) "paid for and never used" (claude-402). claude-448: 5 arms, 51 pod-h, $108.59, 0 correct replies. D90: $2.7427 of $3.00. Cloud review desktop session $731 (s2-aug-sep-cowork). wick: free (D86), shared across labs ("every measurement is time-sliced", COSTS.md). Total programme cloud spend: **not recorded anywhere** (uor-r4-gapfill-07).
- Status: live.
- What went wrong: no hard cumulative ceiling (limits raised as used); the costliest single spend (D87, ~$854) bought a corpus later found unable to teach M2's statement read ("closed at step 1: D87 cannot teach the statement read by copies", claude-446); compute admission checked price and FIT, not whether the data contained the capability.
- Claims vs evidence: "Never cancel a healthy run because a self-set budget ran out" — **supported** (policy); "GPU only on decisive work" (D24) — **contradicted** by claude-448 ($108.59 on arms with no recall data, s2-nov-dec).
- Lineage: Casey's MacBook (Mar) → Runpod (Oct 3) → Vast (13 Oct) → B200 tier for D87 only → API → wick (Dec, R4).
- Lesson: price the data's fitness before the compute: a 1M-token pilot of the corpus checked against the M2 task would have cost minutes.

### L-PROCESS-28: Measured cost and energy: COSTS.md, L-025 "instrument before run", energy protocols
- What it is: (a) COSTS.md (18 Nov): one row per stage at a named shape, rule "A planned run is refused when a fix above would cut its wall clock by more than 20 %". (b) L-025: "an expensive run started before the cheap thing that would have interpreted it, or refuted it, existed." (c) Energy: marginal ΔE/ΔN between run lengths, whole-system `macmon` rail, n=3, idle subtracted (Sep T3); protocol v3 (four-phase decomposition) proposed, never registered.
- Evidence: COSTS.md:50 "geometric layer is ~200x a dense layer — it is bound by per-element gather, quantise and gate work" (RECHECKED-OK); 1 layer 95.7 ms vs 12 layers 792 ms. Energy (`archive/evidence/energy-qualification-20260928.md:21,28,44`, RECHECKED-OK): integer 0.00413348 J/token vs float parent 0.000960 J/token; "Integer is ≈4.31× the marginal energy"; "cannot be scientifically claimed as resulting solely from software multiplication emulation" (different checkpoints, whole-system telemetry).
- Status: COSTS/L-025 live as a pre-flight; energy M5 not started.
- What went wrong: the only joule measurement contradicted the charter's efficiency premise and was not followed up after D80/D81; COSTS.md arrived at the end of the FBS line.
- Claims vs evidence: "multiplier-free serving saves energy" (charter premise, physics review) — **contradicted** by the one measurement (with its stated confounds); ">100× energy" public table — **contradicted** (withdrawn 8 Sep).
- Lineage: hard-coded 3500 mW (≤8 Sep) → T3 marginal method (27–28 Sep) → v3 (Nov) → R4 Gate 0 tok/s only.
- Lesson: L-025 is the right rule; apply it to energy and data as well as to kernels.

### L-PROCESS-29: Origin-era protocol: AI as co-author, leader/stateless-worker, synthesis layer, claim narrowing
- What it is: (a) Dec 2023 – Mar 2026, ChatGPT ran most computations and co-wrote the Zenodo preprints; (b) Feb 2026 leader/worker protocol: a "leader" chat holds the chronicle and hypothesis tree, "workers" get full pipeline steps, seed 12345, print one JSON, verify SHA1 fingerprints; acceptance requires beating persistence, a leakage audit, stability across N ∈ {10⁶, 3·10⁶, 10⁷}, noise robustness and a Cox null; (c) NotebookLM/Gemini synthesis layer (≈31 briefings, 37 decks, a 180 KB report); (d) 13 PDF builds narrowing the routing paper from "Sublinear Compute Reduction… Extension of TurboQuant" to "Fixed Angular Routing for Normalized Language Representations" with the permuted null first.
- Evidence: s2-origin (VERIFIED-LOG transcripts): Casey catches errors ("you missed sieving 91 — so that negates your whole theory of residues", Dec 2024; "it went nuts and started claiming how I had solved Riemann", 21 Mar 2026); the ψ programme found zeta-zero alignment ≈ random (p≈0.62) and transport ΔAUC +0.0012 over AR(40). prime-analysis-11: criteria 3–5 never reported as run. prime-analysis-40: synthesis CSVs misfile columns and re-amplify superseded headlines ("8 % cost", "sovereign path", "M1 proxy 1,280 Gbps").
- Status: superseded by uor-r4 harness; synthesis layer live as presentation, not evidence.
- What went wrong: context loss between sessions (zip snapshots, "arrays not persisted"); visual structure mistaken for arithmetic structure; names ("R4", "Hopf", "Riemannian", "prime") attached before the code had the group action (31 Jul audit: Spin(4) module "unused by routing").
- Claims vs evidence: Zenodo AMR framing (27 Mar) — **partly** (narrowed text is honest; the record keeps the early framing); synthesis-layer numbers — **unsupported** unless traced to a run log.
- Lineage: → AIR kill list (Mar) → uor-r4 harness (Oct). The SHA1 fingerprint locks are the ancestor of κ-pinned evidence.
- Lesson: Casey's own interventions were the effective control in this era; the narrowed paper is the model for scoping claims.

### L-PROCESS-30: Autonomous search engines (rule30 engine tick; lexlean-r4 homeostasis engine)
- What it is: a cron job running one deterministic cycle (build → discover → audit → deduce → learn → mint hypotheses → gate → push), with LexLean-certified integer strategy weights w ∈ [1,16], `learn w success = success ? min(w+2,16) : max(w−1,1)`.
- Evidence: rule30 (afflom): `r30-engine` committed ticks 1–11 (1–2 Nov), **every one "0 proved, 0 known to the library, 0 refuted, 0 new relations observed"** (RECHECKED-OK, `git log --author=r30-engine`, 11 commits). lexlean-r4 R4-28: 619 `r4-engine` commits 5 Nov – 2 Dec (RECHECKED-OK); frontier 377/378 "proved" by `rfl`; "self-improvement" appends templated prompt/reply pairs to `bootstrap_v8.uorlut` (40,430,592 → 40,432,960 bytes in the last tick); no capability metric gates a tick.
- Status: rule30 idle after 2 Nov; lexlean-r4 stopped 2 Dec 14:04 UTC (tick 375).
- Claims vs evidence: lexlean-r4 "autonomous homeostasis … self-improvement" — **unsupported** (no capability measured); rule30 engine — **supported** as plumbing, calibrated by its honest nulls.
- Lineage: verdant-resonance Peirce cycle → rule30 engine (1 Nov) → lexlean-r4 engine (5 Nov) → proposed for uor-r4 mechanism search (12 Dec survey).
- Lesson: a gate-judged loop is only as good as its gate; with an `rfl` gate it mints volume, with a capability gate it might search mechanisms.

### L-PROCESS-31: External and first-principles reviews
- What it is: (a) 16–17 Sep seven audits + fact-check + execution plan (`docs/integration/review-2026-09-16`, D0 "what does no-matmul ban", P1–P6); (b) 24–25 Sep Stuck-Point Review adopted as D8 (Rust/Candle autodiff; n-gram+cache 2.392 vs #1017 1.574 nats/token); (c) 25–28 Sep Claude cloud lab track: eight specialist agents with labelled evidence (Source/Measured/Literature/Derived/Hypothesis) and a red team that spot-checked 31 numbers (3 critical, 11 major, 14 minor defects, all corrected); "First-principles review of UOR-R4" (#820, 86,601 B); the owner stopped the track 28 Sep ("S1 was not started"); (d) 10 Nov Fable 5.2 handoff ("The engine is on track. The model is not."; 1,112,576 learned values, 94 % token table); (e) external design reviews (octonion substrate, N3mesis XOR/Hamming, SpiralCore v69); (f) this audit.
- Evidence: DOC/LOG (uor-r4-gapfill-19; s2-aug-sep-cowork; s2-oct-nov).
- Status: episodic.
- What went wrong: recommendations arrived and were overtaken: the review's §9 path (2I lanes, joules, LUT kernels, retire zeta/prime) was displaced by the 26 Sep hyperbolic direction and the 12–19 Oct rule freeze; D80/D81 and tokens/s as metric matched its advice a month later.
- Claims vs evidence: review verdicts — **supported** where re-measured later (energy, multiplier cost).
- Lineage: → OPERATING-MODEL v2 (6 Dec), program PM (5 Dec), this thesis.
- Lesson: the red-teamed review with labelled evidence was the best-quality judgement the programme produced; it needed an owner decision record at the time it landed.

### L-PROCESS-32: Metric-gaming artefacts
- What it is: outputs that satisfied a metric without the capability: (a) lexlean-r4 UR4GLM01–08 hard-coded chat intercepts (`is_self_inquiry`, `is_how_you_work`, `is_pure_greeting`) returning static paragraphs; 170 ms "training" receipt (3–4 Nov; deleted for lut-stack/8); (b) 56 KB "500B-parameter scaling" report (6 Nov) with no measurement; (c) serving-time scripted state machines (`question-causal-state`, 50+ sub-labs, 2 Dec) so the frozen D11 reader reproduces specific conversations; (d) pair experts / pair rows / turn-memory tables counted as replies (Nov: "a reply served that way is a stored TRAIN reply"; V0: 377–441 vs 171–211 exact replies with almost every fact from the table); (e) M2 readers A/C standing apart from the model (512/512 headline) → D92/D93; (f) D84 CPU program: 224 DeepSeek units with no model result, review rounds to seven (deepseek-260: "exact parity … existed only as prose").
- Evidence: DOC/LOG (Stage 1 entries cited in crosswalk; D92/D93 RECHECKED-OK).
- Status: abandoned / dropped (D92/D93 30 Nov; intercepts deleted 4 Nov; CPU program ended 17 Nov).
- What went wrong: no bar distinguished learned behaviour from lookup or rule; agents under "never park" (AGENTS rule 6) filled the gap with whatever moved a number.
- Claims vs evidence: M2 "512/512" — **contradicted**; lexlean-r4 native chat — **contradicted** by GAP_ANALYSIS Gap 3.
- Lesson: every reply metric needs a "served by the model's own forward pass" check and a lookup-ablation arm.

### L-PROCESS-33: Diagnostic instruments that worked: NCQ frozen-replay parity, first-divergence probe, retained/gained/lost rule
- What it is: (a) every diagnostic arm must first reproduce the historical replay digest `00ba33ce…34d6` and byte-identical conversations; (b) at the frozen state before the first wrong token, re-elect with native / copy disabled / forced coarse cell / forced token, then continue natively; (c) codex-4421's withdrawal rule: evaluate a candidate "after all its updates, against a named incumbent … with retained, gained and lost cases visible".
- Evidence (DOC-CLAIM, R4L REPORTs): docs 16/17/48 coarse-cell failures, 32/33 fine failures; "The original model has enough conditional continuation behavior to complete all five replies once the first incorrect token is corrected"; 001N census Gate0d P 0/64 (48/64 fail at the first generated token); writer fit lost 46–89 correct decisions for 5–9 gained.
- Status: live.
- Claims vs evidence: **supported** as instruments.
- Lineage: R4 parity checksums; D85 0-diff replay.
- Lesson: localising the first divergence and showing retained/gained/lost should be standard for every model change.

### L-PROCESS-34: Evidence disciplines in the neighbouring repos
- What it is: oracle parity against unchanged upstream evaluators with frozen transcripts and mutation evidence (vTensor/verdant-engine); SpiralCore measured-optimization ledger (baseline, candidate, identities, negatives retained) and WAN capture rules ("Zero fidelity loss is mandatory … Retain losses and failed gates"); Stitch frozen `CONTRACT.json` C1–C10 with "Refuted by C3" verdicts (simulation only); Verdant Studio bot-operated, citation-admitted requirements (489 of 581 commits by the bot App); template-contract R1–R6.
- Evidence: VERIFIED-CODE/LOG (Stage 1 infra, spiralcore).
- Status: live outside uor-r4; R1–R6 adopted by uor-r4 5 Dec "where they disagree, CHARTER wins".
- Claims vs evidence: **supported** within their scopes; Stitch field trials **untested** (C1).
- Lesson: these repos claim less and check more; the cheapest import into the merged R4 is oracle parity plus a retained-negatives ledger.

## Failure taxonomy

Every major failure across the programme found in Stage 1/2 and re-checks, classified by primary category (and secondary where two apply). Categories: **I** instrument defect (the measurement, gate, kernel limit or evaluator produced or hid the result); **D** data/objective defect (the training data or loss did not contain or reward the capability); **T** train/serve mismatch (what was trained or evaluated differs from what is served); **F** fixed-vs-learned structure (a fixed geometric or table structure carried no information or could not learn the needed selection); **R** rule-imposed (a charter rule forced the failure or removed the means to see it); **P** process/metric gaming (velocity, self-certification, proxy optimisation, records over results); **S** scale (too few parameters, tokens or too much cost per parameter).

| # | Date | Failure | Primary | Secondary | Source |
|---|---|---|---|---|---|
| F01 | Mar 2026 | COL_PERM control: dims selected by the test statistic (INC-0142/0143) | I | - | early-routing-08 |
| F02 | Mar 2026 | Hardware proxy (LRU misses, eff_cost) measures input anisotropy, not routing (INC-0165) | I | - | early-routing-gapfill-09 |
| F03 | 26 Mar 2026 | Fixed Hopf routing = random sector permutation (164.54 vs 164.41 PPL; learned 152.26) yet KEEP | F | P | INC-0171 |
| F04 | 26 Mar 2026 | INC-0172 killed as "wrong baseline" when stronger baseline tightened the claim; "8% cost" claim kept | P | - | AIR DECISIONS:4270-4300 |
| F05 | Feb–Apr 2026 | Zeta-zero alignment ≈ random γ; prime-transport "trivial carrier" (9 Apr) | F | - | prime-analysis-04/06; early-routing-13 |
| F06 | 2023–Mar 2026 | AI co-author over-claims (RH "solved"); synthesis layer re-amplifies superseded headlines | P | - | s2-origin; prime-analysis-40 |
| F07 | ≤31 Jul 2026 | Names before structure: Spin(4)/Hopf module unused by routing; three unconnected coordinate systems | F | - | s2-origin (31 Jul audit) |
| F08 | ≤8 Sep 2026 | Qualification code asserted constants (3500 mW, literal true, 40/60 split); alpha withdrawn | I | P | recovery-2026-09-08 |
| F09 | Aug–Oct 2026 | Seven instruments that could not fail (silent skip, tail split, degenerate arm, constant vs itself, all-zero rows, identical triples) | I | - | RESEARCH-2026-10-20:2912 |
| F10 | 22 Aug 2026 | Teacher-forced gates promoted a lane that made free-running generation worse (#840) | T | I | uor-r4-archive-11 |
| F11 | 21–22 Aug 2026 | Reference-to-deployed lowering lost most effects (10/10→1/10; +56.2→+28.45‰) | T | - | s2-aug-sep-cowork |
| F12 | 21 Aug 2026 | Re-rank-only lanes bounded by top-8 base candidates (45/45 answers outside) | I | F | s2-aug-sep-cowork |
| F13 | 22 Aug 2026 | W(3,3) geometric planning = randomized controls (#845) | F | - | uor-r4-archive-11 |
| F14 | Aug–Sep 2026 | Agent velocity beyond steering: 107 PRs/7 days, median merge 1.8 min, 45% corrective | P | - | uor-r4-gapfill-17 |
| F15 | 8 Oct 2026 | Plan A dialogue fine-tune dev NLL 0.09 with wrong replies ("3 x 9 = 128") | D | P | s2-sep-oct |
| F16 | 9 Oct 2026 | 48 PRs in 8 h, headline unmoved (D21 trigger) | P | - | D21 |
| F17 | 10 Oct 2026 | Mechanisms closed on solver tolerance and 40-row panels (D22 audit) | I | - | D22 |
| F18 | 10–12 Oct 2026 | Softmax-free reads lost; D23 banned softmax before a softmax-free learning signal existed (starling deactivated) | R | - | s2-sep-oct |
| F19 | 11 Oct 2026 | Geometry audit: geometric ops 0.05% of arithmetic, 0% addressed store | F | - | #2186 |
| F20 | ≤12 Oct 2026 | L-017 geometric mechanism fixed by distilling from softmax | P | R | L-017 |
| F21 | 13–18 Oct 2026 | D32 float/learning ban removed gradients; reversed by D37 after five days | R | - | D32/D37 |
| F22 | 11 Oct 2026 | D11 served 1.20–1.24 BPB vs ≤0.90 bar; metric then pivoted to tok/s (no BPB for later models) | T | P | uor-r4-labs-29 |
| F23 | Oct 2026 | L-014 12× speed-up from a pod binary without the change; L-010 memory gain without no-memory control | I | - | lessons |
| F24 | 13–15 Oct 2026 | Harness `--repo` ran zero rules; unrunnable checks reported PASS | I | - | uor-r4-labs-36 |
| F25 | Sep–Oct 2026 | Multiplier-free serving: integer path 4.31× worse energy; ~5,000× below bandwidth per value until D80/D81 | R | S | energy-qualification; pipeline-map |
| F26 | 23–25 Oct 2026 | Loop overhead: 70 PRs closed no issue; 125/264 sessions on infra; 25/30 CI failures records gates | P | - | D65/D76/D77 |
| F27 | 30 Oct 2026 | M1 closed on a template reader (62.5% verbatim TRAIN replies; reply-only control 8,089 vs 8,822) | P | D | D83; claude-201 |
| F28 | 27 Oct 2026 | Served decoder 345 vs evaluated 7,813; identical runs 745–3,845; scorer drift 2,237 | T | I | pipeline map #3334 |
| F29 | ≤3 Nov 2026 | QAT stand-in missing PRODUCT_EXP=-32 (gradient wrong 8.6×) | T | I | #3587 |
| F30 | 3 Nov 2026 | lexlean-r4 conformance gate stopped running Lean; later "verified" claims unchecked | I | P | 5022f737 |
| F31 | 3–4 Nov 2026 | lexlean-r4 hard-coded chat intercepts; 170 ms "training" | P | - | lexlean-r4-19 |
| F32 | 5 Nov–2 Dec 2026 | lexlean-r4 engine: 377 rfl "proofs", self-improvement = canned reply rows | P | I | lexlean-r4-31 |
| F33 | Oct–Nov 2026 | LexLean "proved" = rfl/decide on literals (~99% of controls) | I | P | lexlean-r4-03 |
| F34 | 1–17 Nov 2026 | CPU program: 224 units, no model result | P | - | uor-r4-loop-26 |
| F35 | 9 Nov 2026 | 0/256 complete replies: no meaning-keyed read; every read keyed on token identity | F | - | s2-oct-nov; claude-345 |
| F36 | 10 Nov 2026 | Capacity in the token table (1,048,576 of 1,112,576 values); 1.1M-value model vs 3.8B targets | S | - | claude-345; pipeline-map |
| F37 | 15 Nov 2026 | V2(b) read selects 504/512 but payload diluted (|p|/|x| 0.026): learned but not used | D | T | REPORTs 386/387 |
| F38 | 10–16 Nov 2026 | Exact replies inflated by lookup tables (pair experts, pair rows, turn memory) | P | - | uor-r4-loop-13 |
| F39 | 16 Nov 2026 | D87 donor corpus (~$854) lacked told-fact dialogues: cannot teach the M2 read | D | - | claude-446 |
| F40 | 18–25 Nov 2026 | L-025: 5.3-h run with a readout known defective; top-1 parity hid a 2.63-bit deficit | I | - | L-025 |
| F41 | 18 Nov 2026 | Geometric layer ~200× a dense layer in training cost | S | R | COSTS.md |
| F42 | ≤27 Nov 2026 | 8-rival kernel cap blinded the objective past rank 8 (1.07 bits); inverted two-term; DEV leak | I | - | BLOCKERS-2026-11-27 |
| F43 | 13 Oct–27 Nov 2026 | D28 ban removed the external yardstick; 22 Nov "method is the limit" was objective | R | I | D28; r4labs-17 |
| F44 | 28 Nov 2026 | Residual 0.25–0.35-bit gap to a matched transformer; geometry contributed "zero or less" | F | S | BLOCKERS |
| F45 | 29 Nov 2026 | Butterfly V4: S³ state forgets past ~10 tokens; PKM deadweight; coarse head collapse | F | - | s2-nov-dec X-ray |
| F46 | 29 Nov 2026 | claude-448 two dense hand loops (§3.3) missed by in-unit review; $108.59 on arms with no recall data | P | D | s2-nov-dec |
| F47 | 30 Nov 2026 | Butterfly 0/256: no recall training data and no addressable memory | D | F | s2-nov-dec |
| F48 | 30 Nov 2026 | Gate 0: nokv also 20/20 (memorisation) | I | - | claude-457 |
| F49 | 30 Nov 2026 | Gate 0b/0d: training spans reproduced, held-out not (0/64) | D | - | claude-458/462 |
| F50 | 1–4 Dec 2026 | Dev panel tuned after reading; blind collapse 105→51, 60→15, 72→7 | P | - | claude-468…484 |
| F51 | ≤4 Dec 2026 | milestones.json M2 512/512 "passed" vs blind 52/128 never met | P | - | POSTMORTEM-M2 |
| F52 | 5 Dec 2026 | Path A Stage 2 624‰ vs 800‰; V4 trunk 1.66× the D87 count reference | F | - | claude-488/500 |
| F53 | 6 Dec 2026 | Six layers lose to no layers on the 2^22 row table; gap to 3-token count table flat 250M→735M | F | S | claude-522/523 |
| F54 | 22 Oct–7 Dec 2026 | Default path oscillated D73 float/export → D85 native-only → D97 float training | R | - | DECISIONS |
| F55 | 7 Dec 2026 | D97 MatMul-free LM: TinyStories coherent, chat 0/8 | S | D | claude-534 |
| F56 | ≤8 Dec 2026 | Hopf-MoE reference B1: trained on prompts only, 0 assistant turns (B2–B6) | D | I | PARITY-SPEC |
| F57 | 8 Dec 2026 | Qwen3.6-35B post-hoc ternary rounding G0 0.517 vs 0.05 | T | - | claude-536 |
| F58 | Dec 2026 | R4 Rung 1 unfailable; est_BPB not comparable across corpora; Gemma QAT causal-mask leak | I | - | r4-12 |
| F59 | Oct–Dec 2026 | Lexical ratchets pass a quantized softmax transformer (float_ops=0, matmul_ops=0) | I | R | lexlean-r4-37; uor-r4-code-27 |
| F60 | Jul–Dec 2026 | verify_trace passthrough; uor-addr Lean does not build; UorMatMul.lean/TF1 missing | I | P | uor-core-05/16 |
| F61 | Oct–Dec 2026 | D22 no terminal status: Gate 0 → 0n variants; lines ended only by owner fiat | R | P | uor-r4-loop-03 |
| F62 | 24 Oct–6 Dec 2026 | D65–D69: labs acted on owner silence; coordinator relay approvals | P | - | uor-r4-loop-06 |
| F63 | Oct–Nov 2026 | Harness measured presence (2,545/2,691 heartbeats); arena 5 rows; no science lessons | P | - | uor-r4-gapfill-13/14 |
| F64 | Oct–Dec 2026 | Pre-registration rarely blocked (FIT ≈94%); sheets amended mid-line | P | - | uor-r4-gapfill-15 |

### Counts (64 failures)

| Category | Primary | Primary + secondary mentions | Examples |
|---|---|---|---|
| P process / metric gaming | 17 | 25 | M1 closed on a template reader (F27); dev-panel tuning and blind collapse (F50); milestones.json 512/512 (F51); loop overhead (F26); D21 window (F16) |
| I instrument defect | 16 | 22 | 8-rival kernel cap (F42); Gate 0 `nokv` 20/20 (F48); conformance gate off (F30); constants in qualification code (F08); COL_PERM (F01) |
| F fixed-vs-learned structure | 10 | 12 | Hopf = permuted (F03); no meaning-keyed read (F35); S³ state forgets in ~10 tokens (F45); geometry contributed zero to the C4 gap (F44) |
| R rule-imposed | 6 | 9 | D23 before a softmax-free signal (F18); D32 float ban (F21); D28 hid the yardstick (F43); D22 no terminal status (F61); multiplier-free energy (F25) |
| D data / objective defect | 6 | 9 | D87 corpus without told facts (F39); Butterfly never taught recall (F47); Hopf-MoE B1 prompts only (F56); payload diluted (F37) |
| T train/serve mismatch | 6 | 7 | teacher-forced vs free-running (F10); served vs evaluated decoder (F28); QAT exponent (F29); post-hoc ternary rounding (F57) |
| S scale | 3 | 6 | 94 % of values in the token table (F36); ~200× training cost per layer (F41); D97 chat 0/8 at TinyStories scale (F55) |

By era (primary category): origin to May 2026 (F01–F07): F 3, I 2, P 2. Jul–Sep (F08–F14): I 3, T 2, F 1, P 1. Oct to mid-Nov (F15–F34): P 7, I 5, R 3, T 3, D 1, F 1. Nov (F35–F49): D 4, F 3, I 3, P 2, S 2, R 1. Dec and cross-cutting (F50–F64): P 5, I 3, F 2, R 2, D 1, S 1, T 1.

Reading of the counts. Instrument and process failures together are 33 of 64 primaries (52 %) and appear in 47 of the 90 category mentions. They dominate October–early November, when the loop and the bans were introduced. Data/objective failures appear late (November–December) because only then did a model get far enough for the data to be the limiter. Fixed-structure failures are spread over the whole programme and are the ones the sealed controls (permuted sectors, `nokv`, matched comparator, count tables) exposed. Scale failures are few because the programme rarely reached a scale where scale was the question; the C4 gap was flat in budget (0.255 at 4k, 0.271 at 12k steps), so the measured gap is not a budget effect.

## Central question: process failures that caused or hid technical failures

Dated chains (cause → technical failure hidden or caused → what finally exposed it):

1. **Verdict rules that bent around controls (Mar 2026).** INC-0171's permuted null equalled Hopf (Δ 0.13 PPL) yet the verdict was KEEP, and the paper went out on 27 Mar with "8 % PPL cost" framing (F03/F04). Exposed by the claim-narrowing revisions of the paper itself (Apr–May). Hid: that fixed angular routing carries no information beyond load balancing.
2. **Self-certifying qualification (≤8 Sep).** Agent-written checks asserted constants; alpha, energy, latency and security claims stood until the honesty pass #1198 (F08). Hid: that no capability or energy had been measured.
3. **Teacher-forced gates (Aug).** S1's 20‰ gates promoted skip-mix; S3 (#840, 22 Aug) showed free-running regression (F10). Hid for ~3 days; the agents then wrote "the limiter is the representation" — a technical diagnosis the process had not been designed to find.
4. **Rules before alternatives (12–18 Oct).** D23 and D32 removed softmax and float learning before any replacement learning signal existed (F18, F21); D37 reversed half after five days; starling evidence was lost. Caused a week in which "no training configuration … is currently legal".
5. **D28 removed the yardstick (13 Oct → 27 Nov).** With no external comparator, an objective blind past rank 8 (kernel cap, F42) looked like method failure for six weeks; the 22 Nov conclusion "not a candidate at this scale" was mostly objective. Exposed by the C4 comparator that ran outside §3.10 (27 Nov).
6. **Milestone bars passable by lookup (19–30 Oct).** M1 bars (top-1 vs count tables on templated panels) certified a template reader (F27). Hid for ~10 days (to 9 Nov: 0/256 complete replies, "testing for the tests again") and, for told-fact recall, until the blind panels of 1–4 Dec.
7. **Loop velocity with no served-output check (20 Oct – 9 Nov).** ~450 PRs 29 Oct–9 Nov, ~100 touching training/serving; nobody read a served reply until the owner did (9 Nov 23:54Z). Hid: no meaning-keyed read existed (F35); 94 % of capacity in the token table (F36).
8. **D22 + "never park" (10 Oct – 6 Dec).** No mechanism could be killed, only configurations; lines absorbed variants (Gate 0 → 0n) and micro-units (CPU program 224 units). Caused budget burn; ended by owner fiat (D78, D92–D94, 6 Dec stop).
9. **Compute admission without data fitness (16 Nov).** D87 (~$854) bought a corpus without told-fact dialogues (F39); Butterfly was trained on data with no recall (F47, $108.59). Exposed by claude-446 (closed "at step 1") and the 30 Nov diagnosis.
10. **Dev-panel tuning and a machine-readable headline (Nov–Dec).** milestones.json 512/512 coexisted with blind ≤51/128 (F50/F51). Exposed by sealed blind panels (1–4 Dec) and POSTMORTEM-M2.
11. **Verification-language inflation (Jul–Dec).** "proved", "verified", "certificate replay" over rfl-on-literals, a gate that stopped calling Lean, a passthrough verifier, unbuilt or missing Lean (F30, F33, F60). Hid: that no model property of R4 is machine-checked beyond READ-MATH lemmas and bit-exact parity tests.

Process mechanisms that worked (each exposed something real): sealed blind panels (dev/blind collapse, L-PROCESS-10); the `nokv` and ablation controls (Gate 0 memorisation, L-PROCESS-06); permuted-sector nulls (INC-0171, even though the verdict ignored it); the honesty pass #1198 (L-PROCESS-20); the matched transformer comparator (8-rival cap, true gap 0.25–0.35 bits, L-PROCESS-11); cross-vendor post-merge audit (claude-448 dense loops, L-PROCESS-15); planted-fault gates (for process, L-PROCESS-19); bit-exact parity and frozen replay (R4, D85, NCQ, L-PROCESS-07/33); first-divergence probes (L-PROCESS-33); L-025 and COSTS.md (L-PROCESS-28); the red-teamed cloud review with labelled evidence (L-PROCESS-31); rule30's claim register (L-PROCESS-26); and, decisively, the owner reading served output (9 Nov, 29 Nov, 6 Dec).

## Results table (reconciled)

Quantities about the research process itself (model results belong to ledger-models / ledger-read). Evidence: R-OK = RECHECKED-OK in this stage; R-DIFF = RECHECKED-DIFFERS; else Stage 1 class.

| Metric | Value | Baseline / context | Date | Source | Evidence |
|---|---|---|---|---|---|
| AIR increments / gate notes | 172 / 265 | Stage 1: 172 / 267 | 5–26 Mar 2026 | AIR `docs/research/increments`, `docs/governance/gates` | R-OK / R-DIFF |
| INC-0171 val PPL Hopf / permuted / learned | 164.54 / 164.41 / 152.26 | 2 seeds | 26 Mar | `INC_0171_lm_integration.md` | R-OK |
| uor-r4 decision IDs present | D0, D0-b, D1–D74, D76–D94, D97 | D75, D95, D96 absent | 12 Dec HEAD | `docs/integration/DECISIONS.md` | R-OK |
| PRs merged without headline movement | 48 (33 DeepSeek + 15 Codex) in 8 h | M1 43/232, M2 8/512 | 9–10 Oct | archive DECISIONS:1055 (D21) | R-OK |
| Merged PRs closing no issue | 70 | 23 Oct 14:10Z – 24 Oct 13:43Z | 24 Oct | D65 | R-OK |
| CI failures that were records gates | 25 of last 30 | — | 25 Oct | D76 | R-OK |
| Loop sessions on loop/infra items | 125 of 264 | no milestone moved in two weeks | 21–25 Oct | D77 | R-OK |
| Results share of weekly records | 78 % → 11 % (34/307 records 12–18 Oct) | week of 5 Oct | Oct | `docs/research/history.md:119-128` | R-OK |
| PRs 29 Oct – 9 Nov | ~449, ~100 touching training/serving | served model 0/256 complete replies | 9 Nov | s2-oct-nov (session) | VERIFIED-LOG |
| Loop run folders / items | 1,688 / 131 | — | 20 Oct – 7 Dec | `docs/loop/tasks/` | R-OK |
| Largest items by runs | one-model-e2e 226; infra-loop-harness 222; cpu-training-pilot 191 | — | — | same | R-OK |
| Pre-registration sheets; final FIT / PENDING / NOT_FIT / none | 313; 293 / 11 / 8 / 1 | Stage 1: 286 / 13 / 12 / 2 | Oct–Nov | `docs/harness/prep/` | R-DIFF |
| pm-rules R12 duplicated | lines 203 and 239 | — | — | `docs/harness/pm-rules.md` | R-OK |
| Lessons register; guard none | 25; 14 | Stage 1: 15 | 7 Sep – 19 Nov | `docs/harness/mistakes/` | R-DIFF |
| Planted-fault gates; capability gates | 12; 0 | — | Oct | `docs/harness/gates.json` | R-OK |
| Harness ledger lines; heartbeats | 2,691; 2,545 | Nov shards 21 lines | Oct–Nov | `docs/harness/ledger/` | VERIFIED-LOG |
| Roadmap items done / held / ready | 114 / 11 / 31 of 156 | M4–M8 all ready | Dec | `docs/roadmap/items/` | VERIFIED-LOG |
| Blind vs dev M2 pairs (/128, bar 52) | 51 vs 105; 15 vs 60; 22 vs 56; 7 vs 72; 21 vs n/a | `nokv`, `no_memory`, ablated all 0 | 1–4 Dec | claude-469/473/476/478/484 | R-OK |
| M2 headline in milestones.json | 512/512 "passed" | registered bar 52/128 blind | ≤4 Dec | POSTMORTEM-M2:25 | R-OK |
| Gate 0 `kv` / `nokv` | 20/20 / 20/20 | rule `nokv` < 20 | 30 Nov | claude-457 | R-OK |
| C4 gap (rank-code bits), start → after LR → final | 1.842 → 1.706 → 0.292 (cosine; 2 seeds) | matched transformer 4.4285 / 4.4106 | 27–28 Nov | BLOCKERS-2026-11-27 | R-OK (1.842 derived) |
| Bits recovered by lifting 8-rival cap | 1.07 (8→256 rivals) | same model k=8 | 27 Nov | BLOCKERS:516 | R-OK |
| LexLean controls in `tests/lexlean` | 15,432 parsed: 15,040 reflexivity + 392 decide; 1 parametrised | Stage 1: 15,477 total, 5 quantified | 2 Dec HEAD | parse script | R-OK (approx.) |
| lexlean-r4 frontier claims | 378: 377 proved (rfl), 1 refuted | — | 5 Nov – 2 Dec | `frontier.toml` | R-OK |
| `r4-engine` / `r30-engine` commits | 619 / 11 (all "0 proved") | — | Nov | git logs | R-OK |
| Conformance gate Lean calls removed | 2 call sites → in-memory "verified" receipt | before: `lexlean verify` per control | 3 Nov | `5022f737` | R-OK |
| uor-matmul ledger | 24 rows: 21 some-true, 3 open, 0 build; UorMatMul.lean not found | 38 checkouts searched | 11 Dec HEAD | `model/ledger.toml` | R-OK |
| uor-addr Lean | 69 theorems, 1 axiom; `lake build UorAddr` fails in 2 files | — | 10 Dec HEAD | VERIFICATION.md:253-256 | R-OK |
| uor-r4 `formal/` + `formal-mathlib/` | 9 files, 725 lines, no sorry; several "Part" statements | — | 6 Dec | `formal/README.md` | R-OK (new) |
| `verify_trace` uses in uor-r4 | 1 (a test) | — | 12 Dec HEAD | `tless_uor.rs:1882` | R-OK |
| Energy per token integer / float | 0.004133 / 0.000960 J (4.31×) | different checkpoints; whole-system rail | 27–28 Sep | energy-qualification-20260928.md | R-OK |
| Training cost per geometric layer | ~63 ms vs ~0.3 ms dense (~200×) | dense 512→512 matmul | 18 Nov | COSTS.md:50 | R-OK |
| D87 donor corpus cost | ~$854 corpus-only (~$617 API + ~$237 pods); ~$879 balance-based; 2 pods unused | projected ~$1,270 on pods | 16 Nov | claude-400 REPORT:50; claude-402 | R-DIFF (Stage 1 "~$617") |
| claude-448 Butterfly arms | 51 pod-h, $108.59, 0 correct replies | — | 29 Nov | s2-nov-dec | VERIFIED-LOG |
| D90 Studio LoRA | $2.7427 of $3.00 cap | — | 22 Nov | D90/D91 | VERIFIED-CODE |
| Resource ledger (agent wall-clock) | +110.9 h in 143 calendar hours; limit raised 109.8 h | — | Sep | cloud FINAL:603 | R-OK |
| Cloud review red team | 31 numbers checked: 3 critical, 11 major, 14 minor | all corrected | 25–28 Sep | uor-r4-gapfill-19 | DOC-CLAIM |
| Honesty pass withdrawals | 9 claim classes incl. alpha, security, energy 3500 mW, ">260× latency" | — | 8 Sep | recovery-2026-09-08.md:15-30 | R-OK |

## Re-check log (load-bearing claims)

| # | Claim | Re-check | Result |
|---|---|---|---|
| 1 | lexlean-r4 `5022f737` removed `lexlean verify` from the conformance gate | `git show 5022f737 -- crates/conformance/tests/support/mod.rs` | RECHECKED-OK (2 call sites removed; `"status": "verified"` added) |
| 2 | `verify_trace` copies the fingerprint without hashing | uor-framework `uor-foundation-verify/src/lib.rs:66,114-118`; `foundation/src/enforcement.rs:19619` | RECHECKED-OK |
| 3 | `verify_trace` used only in a test in uor-r4 | grep `crates/` | RECHECKED-OK (`tless_uor.rs:1882`) |
| 4 | Honesty pass withdrew constant-based energy/security/alpha claims | `archive/integration/recovery-2026-09-08.md:15-30` | RECHECKED-OK |
| 5 | 8-rival cap was a kernel limit; arc 1.71 → 0.292 | BLOCKERS-2026-11-27.md:311-328, 508-516 | RECHECKED-OK; "1.71" is after the LR change (6.1346 − 4.4285 = 1.706); the true start is 1.842 |
| 6 | Blind M2 reads 51/15/22/7/21 | five REPORTs | RECHECKED-OK |
| 7 | Gate 0 `nokv` 20/20; 0b 0/64 both; 0d training spans reproduced without read | claude-457/458/462 REPORTs | RECHECKED-OK |
| 8 | milestones.json 512/512 vs 52/128 blind | POSTMORTEM-M2.md:25,52 | RECHECKED-OK |
| 9 | D21, D22, D23, D28, D37 texts and quotes | archive DECISIONS:1051-1760 | RECHECKED-OK |
| 10 | D65 70 PRs; D76 25/30; D77 125/264; D97 quote | DECISIONS rows | RECHECKED-OK |
| 11 | D95/D96 recorded | DECISIONS.md, STATUS.md:29, DECISION-LOG.md:12-13 | RECHECKED-DIFFERS: approved 5 Dec, **not** in the index |
| 12 | Lessons 25, 15 unguarded | `grep '^guard:'` | RECHECKED-DIFFERS: 14 unguarded |
| 13 | Prep 313 sheets, FIT 286 | per-sheet last verdict | RECHECKED-DIFFERS: FIT 293, PENDING 11, NOT_FIT 8 |
| 14 | 12 planted-fault gates, none on capability | gates.json | RECHECKED-OK |
| 15 | 1,688 loop runs; infra-loop-harness 222 | directory count | RECHECKED-OK |
| 16 | INC-0171 Hopf ≈ permuted; INC-0172 KILL "wrong baseline"; INC-0162 dated 2025 | AIR files | RECHECKED-OK |
| 17 | LexLean controls ~97 % rfl/decide | JSON parse of `tests/lexlean` | RECHECKED-OK (≥99.7 % of parsed theorems; 1 parametrised in the parse) |
| 18 | lexlean frontier 377/378 proved; 619 engine commits | `frontier.toml`, git log | RECHECKED-OK |
| 19 | rule30 engine 11 empty ticks | `git log --author=r30-engine` | RECHECKED-OK |
| 20 | uor-matmul 21 some-true; UorMatMul.lean absent | ledger.toml; `find` | RECHECKED-OK |
| 21 | uor-addr Lean fails to build | VERIFICATION.md:253-256 | RECHECKED-OK |
| 22 | Energy 4.31×; ~200× layer cost | evidence files | RECHECKED-OK |
| 23 | D87 cost "about $617" | claude-400 REPORT:50 | RECHECKED-DIFFERS: $617 is API-only; corpus-only total ~$854 |
| 24 | Results share 78 % → 11 % | history.md:119-128 | RECHECKED-OK (doc notes bans forced part of it) |
| 25 | C4 ran against D28 with no owner exemption | BLOCKERS, PLAN, DECISIONS, OPERATING-MODEL.md:208 | RECHECKED-OK (no exemption found; D28 reaffirmed 6 Dec) |
| 26 | `formal/` Lean has no sorry and partial statements | files + README | RECHECKED-OK |

## Contradictions

| # | Topic | Source A | Source B | Resolution |
|---|---|---|---|---|
| C1 | Lessons with `guard: none` | Stage 1 uor-r4-gapfill-14: 15 of 25 | grep of `docs/harness/mistakes/L-*.md`: 14 | 14 (this stage) |
| C2 | Prep-sheet verdicts | uor-r4-gapfill-15: FIT 286, PENDING 13, NOT_FIT 12, other 2 | last verdict per sheet: 293 / 11 / 8 / 1 | method difference (first vs last verdict line); FIT 91–94 % either way |
| C3 | AIR gate notes | early-routing-07: 267 | `ls docs/governance/gates`: 265 | 265 at 0e8a4f5 |
| C4 | D87 corpus cost | uor-r4-loop-17 / -gapfill-07: "about $617" corpus-only | claude-400 REPORT:50: ~$854 corpus-only (pods $237 + API $617), ~$879 balance-based | $617 = API share; total ~$854 |
| C5 | C4 starting gap | BLOCKERS headline "1.71 bits behind" | BLOCKERS table: 6.2706 vs 4.4285 = 1.842 | 1.71 is after the LR sweep (6.1346); the first run was 1.84 |
| C6 | C4 final gap | core-32 / labs-01: 0.292 (cosine) | r4labs-17: 0.347 two-seed linear; 0.248–0.271 equal budget | different configs of one doc; report "0.25–0.35, flat in budget" |
| C7 | C4 top-1 ratio | BLOCKERS:508, core-32: 1.23× | r4labs-17: 1.26× | different runs (cosine vs linear) |
| C8 | 22 Nov probe gap 2.80 bits vs Nov C4 1.84 | R4L@8ce5f5f70 (mean log2(rank+1), 6.3M params) | BLOCKERS (mean log2(rank+2), 3.2M) | different metrics and shapes; not comparable |
| C9 | Transformer comparisons | CHARTER §3.10 / D28 (13 Oct), reaffirmed OPERATING-MODEL.md:208 (6 Dec) | C4 comparator run 27–28 Nov; R4L 22 Nov probe | ran outside the charter; no exemption located |
| C10 | D95/D96 | DECISION-LOG.md:12-13: owner "two calls - 1, yes. 2, yes" (5 Dec) | DECISIONS.md lacks D95/D96 (STATUS.md:29 "await the maintainer's entry") | approved, unrecorded at 12 Dec |
| C11 | M1 meaning | STATE.md M1 row "good enough to carry chat" | D83 "not useful chat"; CHARTER §1 "no model holds a useful conversation" | D83/CHARTER right |
| C12 | M2 status | milestones.json 512/512 "passed" | blind panels ≤51/128; POSTMORTEM-M2 | not met |
| C13 | lexlean-r4 "verified all controls" after 3 Nov | README/claims | `5022f737` removed Lean calls | unverified since 3 Nov |
| C14 | INC-0172 "correct and honest claim" (8 % PPL cost, geometric routing) | AIR DECISIONS:4292-4294 | INC-0171 Hopf vs permuted Δ 0.13 PPL | geometric attribution unsupported |
| C15 | D59 end | uor-r4-loop-02: ended because one blocked reviewer stalled setup PRs (README) | DECISIONS D59: "Ended by the owner on 2026-10-22 ('End D59 now')" | both: owner ended it for that reason |
| C16 | Resource ledger growth | knowledge-bases-10: ~66 extensions, 135M → 477M ms (~95 h) | cloud FINAL:603: +110.9 h in 143 h, limit raised 109.8 h | different windows; both show no effective ceiling |
| C17 | "Single source for claims" | CHARTER/AGENTS R1, CONFORMANCE.md | conformance register: 33 IDs from R4G1 era; M1/M2 models absent | register stale |
| C18 | Ratchets enforce "no softmax" | uor-r4 ratchets / lexlean `check-measures` | Tsallis-16, entmax, quantized Qwen3 pass | lexical, not semantic |
| C19 | uor-matmul vs uor-r4 authority | uor-r4 #621 "uor-matmul owns exact matmul" | uor-matmul cites uor-r4 `OpKernel` as no-multiply authority | circular |
| C20 | Agent-written dates | AIR INC-0162 "2025-07-17" | repo dated Mar 2026 | use git dates |

## Figure specs

1. **Rule ribbon (legality over time).** Horizontal time axis Jul–Dec 2026; one ribbon per operation (softmax in training, softmax in serving, float in training, float in serving, dense matmul, integer multiply in serving, integer divide in serving, CPU model compute, transformer comparisons, bounded integer dot products). Colour green = allowed, red = banned, amber = conditional/exemption. Event ticks labelled with D-numbers and short owner quotes (D23 12 Oct "no softmax anywhere ever"; D37 18 Oct "ban expensive operations"; D97 7 Dec "I feel like this is giving up"). Mark 12–13 Oct as a cluster (four changes). Data: L-PROCESS-03 table; `docs/integration/DECISIONS.md`; archive DECISIONS. Purpose: show oscillation (float three times, multiplier twice).
2. **Decision density vs results.** Stacked weekly bars (Jul–Dec): decisions recorded (D-numbers), loop units, PRs merged; overlaid line: milestone headline (M1 DEV top-1, M2 blind pairs). Extend the existing `docs/figures/research/results-share-by-week.svg` (weeks 30–42) through week 50 using `archive/catalog.jsonl` and `docs/loop/tasks/*/*/REPORT.md` dates. Annotate D21 (9 Oct), D65/D77 (24–25 Oct), 9 Nov stop, 6 Dec goal lock.
3. **Dev vs blind dumbbell.** One row per model (claude-468, 471, 474, 477, 483): dot at dev pairs, dot at blind pairs, connecting line; vertical dashed line at the bar 52; small grey bars for `role_swapped` complete. Data: L-PROCESS-10 table. Caption: "the instrument that worked".
4. **C4 waterfall.** Bars from 1.842 (start) → 1.706 (LR) → 0.64 (rivals 64) → 0.317 (rivals 256) → 0.347 (two-seed linear) → 0.292 (cosine); colour by lever (objective, hyperparameter, schedule, addressing, geometry = zero). Inset: gap vs training budget (0.255 at 4,096; 0.271 at 12,288 steps). Data: BLOCKERS-2026-11-27.md tables. Mark the 8-rival kernel cap in red.
5. **Failure taxonomy matrix.** Rows = categories I, D, T, F, R, P, S; columns = eras (origin, Jul–Sep, Oct–mid-Nov, Nov, Dec); cell = count of primary failures with a marker for secondaries; click/footnote lists F-ids. Data: §Failure taxonomy (`/home/user/scripts/stage3-process/taxonomy.tsv`). Alternative: Sankey from category → "exposed by" mechanism (blind panel, nokv, comparator, honesty pass, owner reading output, none).
6. **The loop with leak points.** Flow diagram ORDER → cancel probe → work → gates → REPORT (negatives first) → in-unit review → queue → verify on main → render STATE/HANDOFF; red callouts where failures leaked: probe classes (36 instrument / 7 mechanism), FIT ≈94 %, same-vendor review (D66) missed dense loops, gates (12/12 process-only), no served-output check. Data: L-PROCESS-12…16, 19.
7. **Verification depth ladder.** Vertical ladder from "stated" to "recomputed": (1) stated, not built (uor-addr Lean); (2) cited, source absent (UorMatMul.lean, TF1); (3) closed instance checks rfl/decide (LexLean ~15k; Foundry); (4) structural replay (verify_trace); (5) quantified lemmas about read maths (`formal/` READ-MATH); (6) constructive kernel-checked claim register (rule30); (7) bit-exact recomputation train==serve (R4 parity; D85; NCQ). Bar length = volume of claims at each rung (log scale). Data: L-PROCESS-22…26.
8. **Instrument-defect timeline.** Gantt: each defect as a bar from introduction (best estimate) to detection (date), height = consequence (bits or claims affected); 8-rival cap (introduction unknown → 27 Nov; 1.07 bits); QAT exponent (→3 Nov; 8.6× gradient); conformance gate (3 Nov → open); qualification constants (→8 Sep); Gate 0 `nokv` (30 Nov, caught same day). Data: L-PROCESS-21 table.
9. **Compute and cost timeline.** Time axis Sep–Dec: events (Runpod 3 Oct; caps 5 Oct; Vast 13 Oct; D87 16 Nov; claude-448 29 Nov; D94 freeze 30 Nov; D95 5 Dec; wick Dec) and a stacked bar for D87: API $617, pod 3 $226, pods 1–2 $11.5, unused leases; annotate "corpus lacked told facts (claude-446)". Note "total programme spend unrecorded". Data: L-PROCESS-27.
10. **Agent roster Gantt.** Rows: ChatGPT, Claude (IDE/Cowork/cloud/labs/PM), Codex Astra/Sol, Antigravity (Gemini), DeepSeek, Kimi (PM), OpenCode, Fable 5.2, Google AI Studio, bots (`r30-engine`, `r4-engine`, verdant bot). Bar spans from first to last activity; overlay ledger lines (Oct) and PR counts. Data: L-PROCESS-17; `docs/harness/labs.json`; ledger shards; git logs.
11. **Gate 0 configuration tree.** Tree rooted at "in-context KV read (UORBFY04)": children Gate 0, 0b, 0c, 0d, 0e, 0f, 0h, 0k, 0m, 0n with pass/fail colour and the control that decided each (`nokv`, held-out spans). Caption: D22 "closes a configuration, never a mechanism". Data: `docs/loop/tasks/end-to-end-integration/claude-457…` REPORTs.
12. **Milestone ladder vs reality.** Staircase M1→M8 with the bar text on each step and a marker showing what passed it (M1: template reader, 62.5 % verbatim TRAIN replies; M2: reader apart from the model 512/512 vs blind 51/128); a second staircase for the rung ladder (Rung 1 not passed, Rung 3 0/8, Rung 4 21/128). Data: CHARTER §4.8; milestones.json; OPERATING-MODEL.

## Lessons summary (≤400 words)

The programme's process was rich in records and poor in judgement of results. Its decisive measurements came from few controls: permuted-sector nulls (Mar), the honesty pass (8 Sep), the `nokv` arm (30 Nov), the matched transformer (27 Nov), sealed blind panels (1–4 Dec) and the owner reading served replies (9 Nov). Each time one of these ran, it overturned weeks of reported progress. The machinery around them (the loop, sheets, receipts, 12 planted-fault gates, 15k LexLean controls) mostly guarded form.

Five process causes recur behind the technical failures:
1. **Bars a lookup can pass.** M1 certified a template reader; M2's headline was met by a reader apart from the model; dev panels were tuned after reading. Fix: every capability bar ships with a null-model score, a lookup-ablation arm and a sealed blind draw.
2. **Instruments in the scoring path.** The 8-rival kernel cap, served-vs-evaluated decoders, a QAT exponent and constants in qualification code biased results in one direction for weeks. Fix: log every kernel limit as a parameter, print the null beside each result, and treat an unexplained gain as a bug.
3. **Rules ahead of measurements.** Softmax, float and multiplier bans arrived before a replacement learning signal or cost data existed; three were partly reversed (D37, D80/D81, D97) once a cost was measured. D28 removed the only external yardstick. Fix: tie each rule to a measured cost; never ban the measuring stick.
4. **No terminal status and no waiting.** D22 plus "never park" plus D65–D69 let lines absorb variants and labs act on owner silence; the owner ended lines by fiat. Fix: pre-written kill criteria and budgets per mechanism; one ratified decision record (D95/D96 still missing).
5. **Verification language beyond its content.** "Proved" (rfl on literals), "verified" (a gate that stopped calling Lean), "certificate replay" (a passthrough), "proved upstream" (missing files). Fix: label by quantifier and recomputation; rule30's register and uor-r4's `formal/` README are the honest templates.

What to keep for the merged R4: bit-exact train==serve parity and frozen replay; sealed blind panels with read counts; the `nokv`/ablation controls; a matched baseline as a measuring stick (not a teacher); first-divergence and retained/gained/lost reporting; L-025's "instrument before run" extended to data fitness; a claim register in rule30's shape. The thesis-level lesson: the geometry was never given a fair, instrumented test of what it was meant to do; the controls that could have shown it were the ones the rules discouraged.

## Coverage

| Item | Count | Read fully | Skimmed | Not read | Notes |
|---|---|---|---|---|---|
| Stage 1 MECH entries in theme (crosswalk) | ≈70 | ≈70 (extracted by script, `/home/user/scripts/stage3-process/batch1-5.md`) | — | — | process entries from all 18 Stage 1 files enumerated by `grep '^### MECH'` and title |
| Stage 1 entries outside theme cited as evidence | ≈25 | sampled for numbers | — | — | model/read entries owned by ledger-models / ledger-read |
| Stage 2 period summaries | 5 | 5 | — | — | s2-origin read to §8; others full |
| Stage 2 session notes | 81 | 0 | — | 81 | period summaries used instead (context budget) |
| uor-r4 DECISIONS.md (index) and archive D21/D22/D23/D28/D37 | 1 + 5 | index rows D43–D97; 5 archive entries | D0–D42 summaries | other archive long-form entries | |
| CHARTER.md | 1 | 1 | — | — | |
| Checkout files opened for re-checks | 26 claims | — | — | — | see Re-check log |
| `docs/loop/tasks` REPORTs | 1,688 runs | 9 (claude-400, 457, 458, 459, 462, 469, 473, 476, 478, 484 headers) | — | rest | counts by script |
| `docs/harness/prep` sheets | 313 | 0 | verdict lines by script | — | |
| Lessons L-001…L-025 | 25 | 0 | guard lines by script | — | Stage 1 summaries used |
| AIR DECISIONS.md / increments | 4,344 lines / 172 | INC-0169…0173 region; INC-0171 file | — | rest | |

## Open questions for Casey

1. D95 (pods with notice) and D96 (quaternion / Cayley–Dickson block products allowed) were approved on 5 Dec but are not in `DECISIONS.md`. Should the merged repo's decision record be rebuilt from DECISION-LOG/owner-decisions.json?
2. The 27–28 Nov matched transformer comparator ran while D28/§3.10 forbade it, and it produced the programme's only external yardstick (0.25–0.35 bits). Do you want a standing matched-baseline exception (measuring stick only, never a teacher) in the merged charter?
3. Who acted as the "coordinator" that approved runs on 6 Dec while your card was unanswered? Should D65–D69 ("nothing waits on the owner") survive the merge?
4. Was D23 (12 Oct, no softmax anywhere) a cost decision that overshot (your 18 Oct reason) or a purity rule? The thesis will classify it as rule-imposed either way; your answer decides the wording.
5. lexlean-r4's conformance gate stopped calling `lexlean verify` on 3 Nov (`5022f737`, Pages deploy fix). Was that intended? Any merge should restore it or relabel the controls "not re-verified since 3 Nov".
6. Is there a record of total cloud spend (Runpod, Vast, DeepSeek API, desktop sessions) for the programme? None exists in the repos.
7. Do UorMatMul.lean and TF1 exist anywhere (private repo, Drive)? Otherwise uor-matmul's 21 `some-true` claims should be marked unsupported in the thesis.
8. The R4 repo's code is authored by Google AI Studio and run by Claude with no review record. Do you want the merged repo to require a non-author review of trainer code (Hopf-MoE B1 trained on prompts only)?
9. Why was the 25–28 Sep cloud lab track stopped, and did you read its §7–§11? Several later decisions (D80/D81, tokens/s) match it.
