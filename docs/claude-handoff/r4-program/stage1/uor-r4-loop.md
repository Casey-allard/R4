# Stage 1: uor-r4 docs/loop (the autonomous agent loop's task records)

Group: `uor-r4-loop`. Author: Stage 1 agent, 13 Dec 2026. Status: complete (sections 1–10).

## 1. Scope and method

- **Slice.** `UOR-Foundation/uor-r4` at `55cbc3b24` (main, 12 Dec 2026), folder `docs/loop/` only: `README.md`, `PUBLISH-2026-12-01.md`, `templates/{ORDER,PICKUP,REPORT}.md`, and `tasks/<item>/<lab>-<n>/` (131 item folders, 1,688 run folders, 23,880 files; 7,111 of them are in `stage0/docs-index.tsv`: 5,717 md, 1,232 txt, 166 result-json, 9 special). `docs/harness/` belongs to another agent; I read `docs/integration/DECISIONS.md`, `PLAN.md` and `docs/roadmap/items/*.md` only to map run ids to decisions and items.
- **Dating.** Run folders were dated by the earliest commit that added any file in them, taken over three add-logs: `main` of `UOR-Foundation/uor-r4`, `--all` of the same bare repo, and `--all` of `R4-Laboratories/uor-r4` (which carries the granular history that the 1 Dec publish squashed; see `docs/loop/PUBLISH-2026-12-01.md`). Without the third log, 38 Codex runs of 16–30 Nov would wrongly date to 1 Dec.
- **Scripting.** `/home/user/scripts/uor-r4-loop/parse.py` parses every run folder (ORDER/REPORT H1, item, issue and PR references, "Follows" chains, cancel-probe class, the lead paragraph and the "What did not work" section) into `uor-r4-loop-tasks.tsv`; `stats.py` builds the week-by-lab and per-line tables. The **outcome column is a lexical heuristic** on each REPORT's H1, lead paragraph and any Verdict line (classes: positive, negative, withdrawn, held, review/repair, build/doc, no-report). Every REPORT leads with "What did not work, first", so a whole-report keyword count would call almost everything negative; the heuristic therefore reads only the lead. Treat it as a filter, not a verdict (spot-check precision in §9).
- **Reading.** I read in full or in large part the records that (a) are cited by decision rows D60–D97 or by `PLAN.md`, (b) end a line, (c) carry end-to-end model results, or (d) are withdrawals; for the rest of that set (≈170 records) I read the H1, lead and verdict by script. Coverage is in §9.

## 2. Narrative summary

`docs/loop/` is the paper trail of the **five-lab autonomous loop** that ran UOR-R4 from 20 Oct to 7 Dec 2026: 1,688 units of work, each an ORDER (scope, done-when, cancel probe, stop-and-ask) and a REPORT (negatives first, size, measurements, checks at head, plain summary), committed with its PR. It was adapted from Ron Brazil's Loop Kit (D43–D58, 20 Oct) for five vendors: Kimi (Moonshot, PM), Claude (Anthropic, architecture lead), Codex (OpenAI), DeepSeek, Antigravity (Google/Gemini) (`docs/loop/README.md`, "The five labs"). All share one GitHub account and one macOS user, so identity is only a `[lab]` tag (D55).

**Arc.**
1. **20–24 Oct, the loop builds itself.** 343 units in week 1. `infra-loop-harness` alone has 222 runs. D59 (only Claude reviews setup PRs) stalled every setup PR and was ended on 22 Oct. D66 (24 Oct) folded review into the unit as a same-lab fresh-context adversarial review.
2. **22–30 Oct, M1.** The discrete trunk mechanisms (address cells, position, normalization, A8, W2, BVG-K Stage T) were closed one by one as finite probes (D60–D64). M1 was declared complete on 30 Oct (D83, `m1-close-saved-model/antigravity-110`). Both saved `UORLUT01` artifacts passed six bars, but on templated, generator-made data: "0.625 of p-f's reference replies are verbatim TRAIN replies". In parallel the owner reined in sprawl: D76 (CI hell), D77 ("125 of 264 loop sessions … went to loop and infrastructure items, and no milestone moved in two weeks") and D78 (16 sessions spent closing the last 0.03% of an exact solve).
3. **28 Oct–18 Nov, one model end to end.** The pipeline map (claude-148/159) and the serving speed work took the M1 decode from 270 to 4,829 tok/s, byte-identical. This prompted D80/D81, which allow integer multiply and divide. Then `one-model-end-to-end` ran: 226 units, the in-space float trunk exported to D11 and scored on held-out phrasing. The headline never moved: 0 complete replies on `m2-fresh256` in every configuration from 4 to 8 Nov. claude-326's pivot assessment located the failure at the reply's **first token**: choosing which prompt value the question asks for. The owner stopped side tracks ("This whole Q track seems like an enormous waste of time", 2 Nov; "one track", 6 Nov; "T0 is not a track that will advance the project", 10 Nov).
4. **1–17 Nov, DeepSeek's CPU training program** (D84). 224 units, nearly all repair and record chains (13 explicit "Superseded by" reports).
5. **13 Nov, D85 native default.** One integer state for training and serving. Codex returned on 11 Nov and built the Q31 native-space contract.
6. **16 Nov–6 Dec, three parallel lines on a 1B-token DeepSeek-V4.1-Flash donor corpus** (D86–D89).
   - The written-state/count model: Kneser–Ney counts, then a Pick expert, then context rows.
   - Codex's D11 reader chain: about 200 micro-questions about "the first wrong token".
   - Butterfly V4 (`UORBFY04`) and its in-context reads.
   M2's headline of 512/512 rested on a reader that stands apart from the model, keyed by token ids. The owner dropped the reader line (D92/D93, 30 Nov). D94 then rescoped: bounded integer dots were allowed, all labs were frozen until Gate 0, and the 512-byte writer line was closed. A Gate 0 sequence followed. On dev panels claude-468 scored 105/128 pairs; on sealed blind panels the same family scored 51, 15, 22, 7 and 21/128 against a bar of 52.
7. **6–7 Dec.** The owner locked the goal ("a working model first, then we make it frontier", PLAN, 6 Dec 17:59Z) and stopped training until the read works in-model (6 Dec 21:36Z). He then allowed float training with integer serving (D97, 7 Dec: "I feel like this is giving up, but sure yes lets do it"). The last unit, claude-534, served a float-trained ternary model by XOR/popcount: it writes TinyStories and answers 0 of 8 chat prompts.

**Role in the programme.** The loop is the most detailed record of *how* the project searched. It also shows why the search kept failing: instrument rigour without a model that could select facts. The loop measured, sealed and replayed everything. It also spent large shares of its effort on its own machinery, on repair chains and on one-knob variations read on the same panel.

## 3. Mechanism entries

Citations are `uor-r4@55cbc3b24 docs/loop/tasks/<item>/<run>/REPORT.md` unless stated; I shorten that to `<item>/<run>`. Evidence classes: VERIFIED-LOG means a REPORT quoting run files, receipts or hashes committed beside it (I did not re-run anything); DOC-CLAIM means a REPORT's or decision row's statement without evidence beside it.

### A. The loop as a mechanism (process)

### MECH-uor-r4-loop-01: The loop unit (ORDER → probe → work → gates → REPORT → review → queue → verify)
- Aliases / version names: Loop Kit adaptation; CHARTER §5.10; `uor-harness loop {next,arrive,claim,gates,report,review,queue,close,drive,render}`.
- What it is: one fresh headless session per unit. The ORDER copies the item's `scope:` globs, done-when, a cancel probe and stop-and-ask rules. The REPORT puts negatives first and reports size against the estimate. A repair is a new `<lab>-<n+1>` in the same folder, and the highest n is the active ORDER. Shared status pages (STATE, HANDOFF, LESSONS) are rendered from committed inputs only.
- Problem it targets: "Drifting records cost this project more than any other failure" (README; L-001). Five vendors editing one tree.
- Where: `docs/loop/README.md`; templates `docs/loop/templates/`; 1,688 run folders.
- Evidence: 1,688 runs, 20 Oct–7 Dec (TSV). The README marks most steps built by loop PRs 3–12. VERIFIED-CODE for folder structure only.
- Baseline / control used: pre-loop process (NOW.md/STATUS.md, hand-kept).
- Status: live (suspended in effect after D94 froze labs; last unit 7 Dec).
- Dates: 20 Oct (D43) → 7 Dec.
- Why kept: D43, "All four failure modes had happened, and records drifting cost the most".
- Depends on / feeds: every other MECH here.
- What went wrong:
  - The loop consumed its own budget. `infra-loop-harness` has 222 runs, the largest share of any item but one. D77 quotes 125 of 264 sessions on loop/infra with no milestone moving. D76: 25 of the last 30 CI failures were documentation or records gates. D70: "70 merges on 23–24 Oct closed no item".
  - The repair chain multiplied PRs. 209 REPORTs mention a CHANGES review. DeepSeek has 48 repair-titled units and 13 explicit supersession chains (cpu-training-pilot/deepseek-100→101→102→103, each "Superseded by").
- Open questions / contradictions: the README describes a supervisor (`loop drive`) running headless. Several Dec units say they ran in a "cloud session" or as "a side session of the [claude] top session" (claude-451, claude-489), i.e. outside the loop's launcher.

### MECH-uor-r4-loop-02: In-unit fresh-context adversarial review (D46 → D59 → D66)
- What it is: before a PR goes ready, a reviewer that has seen only the item chain, the ORDER and the diff posts a `uor-review v1` record (head sha, lab, model, verdict APPROVE/CHANGES).
  - D46 (20 Oct): another vendor reviews.
  - D59 (21 Oct): only Claude reviews setup PRs.
  - D66 (24 Oct): the same lab's fresh context counts.
- Problem it targets: "Rules were broken quietly under same-lab review" (D46).
- Evidence: D59 was ended on 22 Oct because "with no timeout, one blocked reviewer stalled every setup PR" (README). Reviews caught real faults: claude-384 found its served pair-row rule disagreed with the trainer at 12,088 positions a seed; claude-451 withdrew its own decision card. VERIFIED-LOG.
- Status: live (D66).
- What went wrong: same-vendor review (D66) re-admits correlated blind spots. Inferred evidence: claude-448's dense hand loops (a §3.3 breach) were found by **Codex**, a different vendor, while the run was training, not by the in-unit review.

### MECH-uor-r4-loop-03: Cancel probe and the configuration/mechanism distinction (D22, §4.1–4.2)
- What it is: the probe runs first. Its result is committed and classed `instrument` (a tooling fault) or `mechanism` (a real negative). "A cancel closes this order or configuration only, never a mechanism."
- Evidence: 43 ORDERs state a probe class (36 instrument, 7 mechanism). Many REPORTs close "a configuration, not a mechanism" (e.g. claude-499: "closed on information at the native positions: a closed configuration, not a closed mechanism"). VERIFIED-LOG.
- Status: live.
- What went wrong (inferred): no mechanism could ever be killed, only configurations. A line could therefore absorb unbounded variants (Gate 0, 0b, 0c, 0d, 0e, 0f, 0h, 0k, 0m, 0n, all on one KV read). The owner had to end lines by fiat: D78, D92/D93, D94, and the 6 Dec stop order.

### MECH-uor-r4-loop-04: Pre-registration sheet + non-author TEST FITNESS + PRE-RUN (§4.5, D67)
- What it is: before a GPU run, a one-page sheet fixes arms, panels, bars, controls and stop rules. A non-author fresh-context reviewer stamps `TEST FITNESS: FIT`, then `PRE-RUN: PASS`; D67 lets the lab's own pre-run review release the run.
- Evidence: 160 FIT.md, 124 SHEET.md, 58 PRE-RUN.md, 27 GO.md files in run folders (file census).
- Status: live.
- What went wrong: sheets were often amended mid-line (claude-534 "later runs are added as amendments"; claude-522/523 carry "Amendments 1 to 3"). Dev panels were promoted from sealed to development after being read: claude-468 says "`m2-fresh256` is a development panel since this unit: the v2 templates were written after reading claude-467's failing wordings on it".

### MECH-uor-r4-loop-05: Sealed blind panels and the dev/blind split
- What it is: M2's bar is ≥52/128 complete question pairs on a newly drawn sealed panel, drawn by a blind fresh-context agent and scored through the ordinary `uor-chat` client. Controls: `role_swapped`, `no_memory`, `nokv`, ablated.
- Evidence (L15, VERIFIED-LOG):

| Model | Dev pairs (`m2-fresh256`) | Blind sealed pairs | Source |
|---|---|---|---|
| claude-468 `s5000` | 105 | 51 | claude-469 |
| claude-471 | 60 | 15 | claude-473 |
| claude-474 `s2000` | 56 | 22 | claude-476 |
| claude-477 | 72 | 7 | claude-478 |
| claude-483 `s100` | n/a | 21 | claude-484 |

- Status: live (the bar was never met).
- What went wrong: the dev panel was tuned on, and blind performance collapsed by 2–10×. This is the clearest overfitting-to-the-instrument signature in the slice. The protocol did its job: it exposed the collapse.

### MECH-uor-r4-loop-06: Owner decision capture (decision cards, verbatim quotes, D68/D69)
- What it is: labs decide bars, statuses and scope fixes by a card plus a fresh decision review (D68). The owner's queue is "a log, not a gate" (D69). Owner words are recorded verbatim with UTC time in ORDERs, PLAN and DECISIONS.
- Evidence: owner interventions in the slice include the 2 Nov Q-track stop, the 6 Nov "one track", the 10 Nov "T0 is not a track", D92–D94 (30 Nov), the 6 Dec goal lock, the 6 Dec 21:36Z training stop and D97 (7 Dec). VERIFIED-LOG (quotes in REPORTs).
- What went wrong:
  - The card format let labs proceed while the owner was silent. claude-511-era ORDERs: "the choice … was put to him as a card on 6 Dec and **had no answer from him when this was written**. The coordinator (not the owner) sa[id go]".
  - A non-owner "coordinator" role appears in Dec (relay 6 Dec 17:02Z). It is not in the README's role table.

### B. Model and mechanism lines

### MECH-uor-r4-loop-07: M1 discrete trunk saved model in D11 `UORLUT01` (M1 close)
- What it is: the discrete trunk (address cells, BVG-K block apply, A8 dose, W2 writer) is exported to the integer D11 artifact and scored on DEV, Fresh V2, held-out phrasing p-f, the export gap and decode tok/s.
- Where: `m1-close-saved-model/antigravity-110`; bars in D79, D82, D83.
- Evidence: DEV 7,002/7,001 of 14,287; Fresh V2 7,215/7,228; p-f 7,850/7,872 against T2 at 7,375 (band 81; claude-211); Apple M1 decode 11,026/10,573 tok/s (D83). VERIFIED-LOG (D83 cites artifact runs).
- Baseline / control used: unigram and T2 bigram tables.
- Status: done (M1 closed 30 Oct).
- Why kept: D83.
- What went wrong:
  - claude-201's assessment (29 Oct): "The replies are templated, and none of our panels holds new templates". A reply-only control already gets 8,089 of 9,655 DEV rows against the key's 8,822.
  - D83 itself states the limitation: 0.625 of p-f replies are verbatim TRAIN replies, "not useful chat".
  - So M1 certified template reading, and the project then spent five weeks discovering that the model could not pick a fact from a prompt.

### MECH-uor-r4-loop-08: FBS integer serving kernels (exact Hamilton products, icosian snap, mul/div)
- What it is: exact integer serving of the FBS stack. The cost was found in the icosian snap and in exact products done without a multiplier: "a sixteen-entry table per operand and a read per radix-16 digit" (D80). Fixed by shift-based Hamilton products (claude-169), then by allowing hardware integer multiply and divide (D80/D81, claude-177).
- Evidence (VERIFIED-LOG, Apple M1, replies byte-identical):

| Unit | Decode tok/s |
|---|---|
| claude-163 | 272 |
| claude-169 | 3,042–3,044 |
| claude-177 | 4,829/4,827 (1.59×) |

  On the M1 the six-layer trunk is 98.6% of a token's step (claude-158). In training, the backward pass is 62%/54% of a step (claude-157).
- Status: done (D80, D81).
- What went wrong: the item's bar named a solution (a SIMD kernel in `fbs_simd.rs`) "before its own first unit measured the problem" (claude-170). Neither audit script ran in CI (claude-175), so main's WASM build already violated the old zero-multiply audit unseen.

### MECH-uor-r4-loop-09: D11 exporter for the float trunk / export gap (R6)
- What it is: a fixed-order FBS backward and an exporter whose integer artifact computes what was trained. Supports D73 (float-trained models count once exported, with the gap reported).
- Where: `d11-exporter-float-trunk/claude-179…182` (22 runs, done 29 Oct).
- Evidence: training arms 7.7–8.5 min, with B_fixed no slower than B_base (claude-179). VERIFIED-LOG.
- Status: superseded as default by D85 (13 Nov), then re-admitted as a second path by D97 (7 Dec).
- What went wrong: the default oscillated three times in six weeks: D73 float/export → D85 one native integer state → D97 float training allowed.

### MECH-uor-r4-loop-10: In-space float trunk with prompt conditioning (register vs bag)
- Where: `in-space-trunk-to-text/claude-155`.
- Evidence: (r), a learned 8-slot prompt register, collapses (T 684 and 1,246 of 14,287, openings 0). (g), a plain bag of the user's turn, meets the item's done-when at both seeds. VERIFIED-LOG.
- Status: superseded by the one-model line.
- What went wrong: the learned query collapsed, an early sign of the selection failure diagnosed later (MECH-12).

### MECH-uor-r4-loop-11: Turn memory table (route-plus-memory)
- What it is: an exact table of 26,450 keys of 8 ids (952,200 bytes as u32), with one hash lookup and one 256-coordinate read per token.
- Where: `route-plus-memory/claude-161`; serving in `turn-memory-integer`.
- Evidence: no measurable training cost (31,851/29,564 vs control 31,852/29,543 ctx tok/s). VERIFIED-LOG.
- Status: superseded.

### MECH-uor-r4-loop-12: One model end to end: Hamming read, Flock read, copy heads, point/slot keys, carry, ask heads
- What it is: the FBS float trunk ("b64L") with reads over the context:
  - an XOR/popcount Hamming read;
  - Flock (top-k payload) reads;
  - copy heads keyed on the current token;
  - point and slot keys;
  - question carry and ask heads;
  - a place read.
  It is trained in float, exported to D11, scored on `m2-fresh256` (two facts in a prompt, one asked).
- Where: `one-model-end-to-end` (226 runs; claude 133, deepseek 55, codex 38); assessment `one-model-end-to-end/claude-326/ASSESSMENT.md`.
- Evidence: "0 complete replies and 0 pairs on `m2-fresh256` in every served configuration, 4–8 Nov (bar: 104 of 256 complete, 52 of 128 pairs)". DeepSeek's SFT first-target rank median 956–1,189 of 4,096 (deepseek-34). VERIFIED-LOG.
- Status: abandoned as the main line after 18 Nov.
- Why dropped (claude-326):
  - "The replies fail at one position: the reply's first token, where the model has to choose which value in the prompt the question asks for."
  - "The read's copy heads match the current token, so they cannot make the choice by construction."
  - "Every lever on this line was one knob on (b64L)'s recipe, read on the same panel. None measured the step where the replies fail."
- What went wrong: a mechanism-level gap (question-conditioned selection) was attacked with recipe knobs: EOS ratio, caps, × 6 mixes, batch size (OOM, claude-298), window length (claude-272–276). D21's pivot card "was due long before this unit".

### MECH-uor-r4-loop-13: Pair experts and pair rows (prime-product-addressed token-pair rows)
- What it is:
  - Pair experts (claude-367/368): exact counts from TRAIN check a served reply against the turn's tokens and answer in its place.
  - Pair rows (claude-370 float, claude-384 served): 187,413 rows of 256 i16 at 2^-12, one per unordered token pair seen in ≥2 TRAIN user turns, **addressed by the product of the two tokens' primes**. They are summed into the layer-0 residual while a turn is open.
- Evidence (VERIFIED-LOG):
  - Pair experts: good everyday replies 137/135/134 → 170/171/170 of 239 (M +35.0, bar +15).
  - Pair rows served: exact replies 423→524 (seed 2) and 409→516 (seed 3). G_s 4.69 points against a line of 2.3, equal to the float gain of 4.60. Served picks equal the trainer's at 253,277 of 253,277 positions.
  - Costs: the artifact grows from 19.3 to 116.1 MB, and dropping the rows makes the model worse than one trained without them (322/316 exact).
- Status: superseded (not carried into D85/V4). The rows were F32-trained and Q12-rounded, so not D85-native.
- Why it matters: the only served gains on this line, and the clearest in-repo use of **prime-product addressing** (UOR-style) inside the model. Facts still failed: "Capital: 0 and 1 of 34".

### MECH-uor-r4-loop-14: Native one-state Q31 path (D85)
- What it is: one persistent integer/fixed-point state (addresses, coordinates, carry, routes, memory keys, gradients, optimizer) shared by training and serving. Bit-identical across GPU, CPU and M1.
- Where: `native-space-state-contract/codex-1…17`, `one-model-end-to-end/claude-371,372,389–395`; owner D85 (13 Nov): "I thought we were training directly to vector space, carrying the same space, and serving the same space".
- Evidence: CUDA vs CPU oracle raw words bit-identical (claude-372; codex-6 "Raw forward words bit-identical: 16,384"). The first native training of the read's gates read "not the targets" at both states (claude-395). VERIFIED-LOG.
- Status: live as an allowed path, no longer the only one after D97.
- What went wrong: parity was achieved before any native model could answer. D97's text admits "training in float and rounding cannot be done inside D85's 'no float master'".

### MECH-uor-r4-loop-15: Pick read (exact XOR + popcount hard read) and the S5 Pick expert
- Where: `one-model-end-to-end/claude-408` (kernel and oracle; "No learning claim"); `written-state-count-model/claude-439` (P1).
- Evidence: the Pick expert cuts DEV-tune bits by 66,248–77,388 micro-BPB against pure count, "small by the sheet's own rule" (claude-439). Decision cards claude-440 and claude-442. VERIFIED-LOG.
- Status: superseded by V4.

### MECH-uor-r4-loop-16: Written-state count model (GPU modified Kneser–Ney, R*, PRLL floor)
- What it is: an exact deterministic CUDA n-gram counter over u16 streams (claude-412). Modified KN adjusted counts on device (claude-418, 429). An integer KN scorer (claude-419, 421). A full-support floor that mixes count, order-0 and uniform experts into strictly positive Q48 masses (PRLL, claude-410). Many counter speed units (claude-423–431).
- Where: `written-state-count-model` (153 runs: codex 95, claude 39, antigravity 19); decision card `claude-409/DECISION.md`.
- Evidence: R* tuned on DEV-tune, then a sealed DEV-test run (claude-422). Memory budget cut twice to fit 16 GiB. A BPB figure of 1.3949 appears in the REPORT; I did not confirm its row. Treat as UNVERIFIED.
- Status: live as the **baseline the neural trunks fail to beat** (MECH-21).
- Why it matters: count tables became the yardstick. claude-506: V4 trails the two-token table by e = +0.031 bits/byte.

### MECH-uor-r4-loop-17: Donor corpus D87 (DeepSeek V4.1 Flash, 1B kept tokens)
- What it is: hard text targets only (no logits), with the teacher's reasoning text kept, and a sealed per-split stream (claude-420).
- Where: `m2-donor-corpus-generation/claude-400…405`; D86 → D87 → D88 → D89.
- Evidence: the donor changed twice in a day (gpt-oss-20b on wick, then DeepSeek V4.1 Flash). Pods were leased at $43.41/h, then switched to the DeepSeek API. Two pods (8×B200 at $85.91/h and 4×B200) were "paid for and never used" (claude-402). Corpus-only cost was "about $617" (992,569,834 generated × $0.60/M) (grep of slice). VERIFIED-LOG for amounts quoted from receipts.
- Status: done; protected asset (claude-405).
- What went wrong: claude-446, "closed at step 1: D87 cannot teach the statement read by copies". The corpus lacked the told-fact/recall structure M2 tests.

### MECH-uor-r4-loop-18: M2 question readers A and C (`conjunction` reader, `UORRDR05`)
- What it is: a reader standing apart from the speaking model. Reader A keys on token ids; reader C reads its keys from the trunk's tables.
- Where: `m2-train-grounded-replies/claude-443…451`; D92/D93.
- Evidence: the M2 headline is **512/512** complete correct replies for reader A, with 96% fresh pairs (`docs/harness/milestones.json`, quoted in claude-451). Reader C gives 400/512 and 120/128 fresh. All 128 lost replies are cut at 26 word pieces sharing the newline's frame code. VERIFIED-LOG.
- Status: abandoned (D92/D93, 30 Nov: "Drop the reader line"; "Yes, all labs"). Reader A frozen as a historical release artifact (D94).
- What went wrong: a milestone headline met by a template lookup that the model does not perform. claude-451: "I put it forward before I had read one of its lost replies in words"; the card was withdrawn. Whether M2's headline still names reader A "stays the owner's" (D92).

### MECH-uor-r4-loop-19: Codex D11 geometric reader/writer chain (first-wrong-token analysis; P4 512-byte additive writer)
- What it is: about 200 Codex units (21 Nov–2 Dec) on a fixed D11 writer with geometric source readers: home/job addresses, release/stop actions, scope governors, signed transport, recurrent fact writes. Each asks one narrow question. Ended by the 512-byte writer fit (codex-4414–4420).
- Evidence: titles across codex-4223–4432 repeatedly read "learns training pairs and misses every reserved article pair" (codex-4416), "Four complete answers learned in the native weights, zero complete answers after rewording" (codex-4406), "Paired release updates learned the training contrast and lost it on new wording" (codex-4327). codex-home21: 0/64 exact; supplying the home entry moved 32/64 continuations to the final period. VERIFIED-LOG.
- Status: closed by D94 ("the D11/P4 512-byte additive writer line (codex-4414 to codex-4420) is closed and its proposed joint recurrence plus 512-byte writer fit is not run").
- What went wrong:
  - Micro-diagnosis without convergence: each unit localised a failure more finely ("Where the first wrong token originates"), none fixed transfer.
  - Codex's span reader (codex-4422) opened "three seconds before the owner's answer" to drop readers (D92).

### MECH-uor-r4-loop-20: Butterfly V4 (`UORBFY01`→`UORBFY04`)
- What it is (antigravity Gate 1):
  - a native-integer reversible butterfly-rotor core (UORBFY01);
  - a pure-integer AOT CUDA pilot;
  - pure-integer AdamW;
  - stereographic selectivity and entmax15 loss (UORBFY03);
  - ReGLU, an 8-head PKM, an untied dual head and carry-preserving seq_len 512 (UORBFY04).
- Where: `end-to-end-integration/antigravity-1…8`, `claude-448/449`, speed units claude-496/497/515/517/518.
- Evidence:
  - antigravity-7 verdict `V4_PROGRESS_BELOW_BAR`, while the instrument was 100% PASS (0-float, 0-div, 0-MMA sm_120 cubin; RTX 5090 = M1 replay on both artifacts).
  - Serving speeds: 1,044 → 1,498 tok/s on one Wick core (claude-496/497).
  - Training: 1.894× (claude-515); PKM key-gradient 1.27–1.48× (claude-518).
  - VERIFIED-LOG.
- Status: live as the trunk until D97. V4 is the line behind the Studio's Butterfly V4 client (`uor-chat --butterfly-v4`, claude-534 era).
- What went wrong:
  - claude-448's V4 "runs two hand-written dense loops, in its output head and in its memory route". CHARTER §3.3 bans that, and Codex found it mid-run.
  - The charter was then amended to admit "bounded integer dot products" in exactly those places (D94). The rule moved to fit the model.

### MECH-uor-r4-loop-21: In-context KV read and integer pointer copy (Gate 0 series; `kv-ptr`, `kv-ptr-adv`)
- What it is: a dynamic in-context associative read added to `UORBFY04` (D94). Then an integer pointer/copy readout (Gate 0c), then an advancing copy that steps along the passage (claude-463/464), then gradient to the trunk (claude-467).
- Evidence (VERIFIED-LOG):

| Unit | Result |
|---|---|
| claude-457 Gate 0 | FAILED: `nokv` already 20/20, so the read was not needed |
| claude-458 Gate 0b | FAILED |
| claude-459 Gate 0c | PASSED (high-entropy novel facts) |
| claude-461 | held-out multi-token 0: "the pointer copies one token, then the trained frame takes over" |
| claude-462 | M 17/64, W 2/64 |
| claude-464 | W 8/64 |
| claude-466 | `m2-fresh256` 85/256 complete; "the question does not choose which" |
| claude-467 | pairs 22/128 |
| claude-468 | dev 105/128 |
| claude-469–484 | blind sealed panels 51/15/22/7/21 of 128 (MECH-05) |

  claude-479: "the pretrained trunk does not separate job from home at the query position". claude-480: "the query's direction itself prefers the home key".
- Status: superseded by Path A, then frozen by the 6 Dec stop order.
- What went wrong: the same selection gap as MECH-12, now with a working copy mechanism. Copying was solved; *which* fact to copy was not.

### MECH-uor-r4-loop-22: Path A, in-trunk causal integer sparsemax attention
- What it is: 4-head integer sparsemax self-attention at layers 2/4/6/8 of `UORBFY04` (claude-485). Then a 300M-token D87 pretrain (claude-488).
- Evidence: Stage 1 bars met, with GPU, Wick CPU and M1 replay digests equal (claude-485). Stage 2 gate not met: the `h_last` perceptron scores 624‰ of 1,024 rows at "Assistant:" (claude-488). VERIFIED-LOG.
- Status: abandoned at Stage 2.

### MECH-uor-r4-loop-23: Context rows (computed-address rows) vs count tables
- Where: `written-state-count-model/claude-506, 508, 520–523`.
- Evidence (VERIFIED-LOG):
  - claude-506: V4 trails the two-token count table, e = +0.031 bits/byte (band +0.026 to +0.035).
  - claude-522: "six layers on the 2^22 context-row table lose to no layers at all".
  - claude-523: "three times the tokens leave the zero-layer row model about as far behind the three-token count table".
- Status: abandoned (6 Dec stop order: "no model training until the read mechanism works in-model").
- What went wrong: depth hurt. The neural trunk added nothing over exact counts at equal tokens.

### MECH-uor-r4-loop-24: READ-MATH bets (frame ring read, slot addressing, surprisal address, word codes)
- Where: `m2-train-grounded-replies/claude-490–528`, `docs/program/READ-MATH.md` (outside slice).
- Evidence (VERIFIED-LOG):
  - A1b KILL: name-end alignment 4/24 against a bar of 13, so "A1's 24/24 does not survive removing the supplied positions" (claude-490).
  - claude-513 FAIL (the surprisal address does not find stated values).
  - claude-514 KILL on control (i).
  - claude-526: the dot read passes the additive task, pair rows fail the non-additive probe, the bit read fails.
  - claude-527/528: KILL, "word codes … do not carry M2's paraphrases".
- Status: abandoned (6–7 Dec).
- What went wrong: positive results depended on supplied positions or seen wordings. Paraphrase generalisation never appeared.

### MECH-uor-r4-loop-25: D97 float-trained ternary model served by integer XOR/popcount
- Where: `end-to-end-integration/claude-534` (7 Dec).
- Evidence (VERIFIED-LOG):
  - Chat: 0/8 everyday prompts answered.
  - The integer server agrees with float on the next token at 254/256 (port), 220/225 and 217/220 positions, but greedy text is identical in only 2/10 and 3/16 decodes.
  - Server 1,014–1,094 tok/s, one Ryzen 9 9950X thread with `target-cpu=native` (309–313 default).
  - The Rust/candle trainer runs about 20,600 tok/s against a PyTorch port at about 28,300.
  - TinyStories text is produced, with faults. A token-file header was read as 32 tokens in runs 1–2.
- Status: live (latest).
- What went wrong: one pick difference diverges greedy decodes, so served = trained holds only per token.

### MECH-uor-r4-loop-26: CPU training program (D84)
- What it is: repair of historical lawful training families on CPU behind isolated entry points, with a shared-vector trainer. GPU stays the qualification authority.
- Where: `cpu-training-pilot` (191 runs, deepseek 190) and 7 sibling items; owner D84 (1 Nov).
- Evidence: one bounded shared-vector pilot "retained a negative result" (cpu-training-program/deepseek-6). Most units are audit, timing or record repairs (deepseek-8 "full-path FBS audit coverage", deepseek-150 "bookkeeping"). deepseek-260: "the seventh fresh exact-head review found that deepseek-259 edited … reports outside its declared file scope", and "exact parity … existed only as prose". VERIFIED-LOG.
- Status: abandoned after 17 Nov (DeepSeek's last unit).
- What went wrong: 224 units with no model result. Review rounds reached seven on one unit.

### MECH-uor-r4-loop-27: Hopf retained-fibre test (never run)
- What it is: an equal-byte 5-arm test of keeping the S¹ fibre of the icosian Hopf map. 120 icosians fall onto 30 base points on S² with 4 fibre twists each. Arms: `H_base_fibre` 6b+2b, `C_base_only` 8b, `C_bank_tag` 6b + 2b `pos&3`, `C_fibre_perm`, `C_no_hopf`, plus finite controls I-1..I-6.
- Where: `hopf-retained-fibre-test/antigravity-63`; sheet `docs/harness/prep/hopf-retained-fibre-test-2026-10-25.md`.
- Evidence: the probe found **0** Hopf references in `crates/uor-r4-discrete`. `hopf_state` is `TELEMETRY-ONLY` in `crates/uor-r4-integer/src/model.rs:4023-4041`. VERIFIED-LOG (grep quoted).
- Status: never-run; held 25 Oct (D72 split Hopf: kept-fibre map READY, sector routing PARKED: "its language test never ran; only sector routing failed").
- Why it matters for the thesis: in the R4 loop era the Hopf structure was **not** in the model's computation path. It was telemetry only.

### MECH-uor-r4-loop-28: Prime-zeta address vs injective nulls
- Where: `r-prime-zeta-vs-nulls/claude-112` (25 Oct).
- Evidence: at checkpoint 0, K = 8, P8 loses to Q0 (b/c 122/173) and Q1 (122/179), ties Q2 (122/121), and loses to R0 and R1. VERIFIED-LOG.
- Status: closed negative (D22, configuration only).
- Why it matters: a direct in-loop test of prime/zeta addressing against quota-matched nulls, with no advantage at zero updates.

### MECH-uor-r4-loop-29: Legal construction exact solve
- Evidence: a legal step that satisfies all 380 guards, certified within 0.00685092 (0.03259%) of optimal (D78; `legal-construction-exact-solve/antigravity-55`). "16 sessions went into closing the last 0.03%". The case's gradient came from "that learner's banned pooled-ranking loss". DOC-CLAIM / VERIFIED-LOG.
- Status: closed on its result (D78).

### MECH-uor-r4-loop-30: Studio external model exemption (Qwen3 UORR4V13)
- What it is: a temporary Studio-only exemption to run SHA-locked pure-integer quantized Qwen3-0.6B and 1.7B (`UORR4V13`, lexlean-r4), LoRA-tuned on Foundry's webharness toolset, until native R4 M4+ replaces it.
- Where: `studio-lexlean-mvm-workbench/antigravity-4, 21, 40`; D90/D91.
- Evidence: budget caps $3.00 (0.6B: $2.7427 spent) and +$3.00 (1.7B) (D91). antigravity-40 quarantined `afflom/vTensor` (GGML-based) under §3. DOC-CLAIM.
- Status: live in Studio.
- What went wrong (inferred): the public demo ran a borrowed transformer while the native line had no chat-capable model.

### MECH-uor-r4-loop-31: Studio typed shell / IDE harness (Kimi)
- Where: `studio-typed-shell-upgrade` (44 runs, all Kimi, 2–9 Nov), `studio-ide-harness`, `studio-cursor-hosted`.
- Evidence: the line ends on kimi-81, "resolve final identity and evidence-chain findings"; "The PR remains draft and unqueued". VERIFIED-LOG.
- Status: unknown or stalled (Kimi's last unit 12 Nov).
- What went wrong: the PM lab spent most of its units building on a product surface, not as PM.

## 4. Results table

All rows are from the slice. Evidence: VL = VERIFIED-LOG (REPORT quoting committed run files or hashes), DC = DOC-CLAIM. "Bar" is the registered bar where one existed.

| Metric | Value | Baseline / bar | Model / line | Date | Source | Ev. |
|---|---|---|---|---|---|---|
| DEV integer top-1 | 7,002 / 7,001 of 14,287 | unigram, T2 | M1 saved model (UORLUT01) | 30 Oct | m1-close-saved-model/antigravity-110; D83 | VL |
| Fresh V2 top-1 | 7,215 / 7,228 | T2 6,582/14,479 (45%) | M1 | 30 Oct | D83; infra-loop-harness/claude-201/ASSESSMENT.md | VL |
| Held-out phrasing p-f | 7,850 / 7,872 | T2 7,375, band 81 | M1 | 30 Oct | D83; claude-211 | VL |
| p-f replies verbatim in TRAIN | 0.625 | none | M1 panel | 30 Oct | D83 | DC |
| Reply-only control vs key on DEV | 8,089 vs 8,822 of 9,655 | none | M1-era key | 29 Oct | claude-201/ASSESSMENT.md | VL |
| M1 decode | 11,026 / 10,573 tok/s (Apple M1) | none | M1 | 30 Oct | D83 | VL |
| FBS decode | 272 → 3,042 → 4,829 tok/s | byte-identical replies | FBS integer serve | 29 Oct | fbs-serving-kernels/claude-163,169; integer-mul-div-serving/claude-177 | VL |
| Trunk share of served step | 98.6% | none | FBS on M1 | 28 Oct | fbs-cost-profile/claude-158 | VL |
| Backward share of training step | 62% / 54% | none | FBS (a) | 28 Oct | fbs-cost-profile/claude-157 | VL |
| Prompt register vs bag | T 684 / 1,246 (collapse) vs done-when met | none | in-space trunk | 28 Oct | in-space-trunk-to-text/claude-155 | VL |
| Turn memory table | 26,450 keys, 952,200 B; 0 training cost | empty table | route-plus-memory | 29 Oct | route-plus-memory/claude-161 | VL |
| Complete replies on `m2-fresh256` | 0 (every config, 4–8 Nov) | bar 104/256, 52/128 pairs | one-model (b64L) | 8 Nov | one-model-end-to-end/claude-326/ASSESSMENT.md | VL |
| First-target rank (median of 4,096) | 956–1,189 | none | DeepSeek reply-SFT | 8 Nov | deepseek-34 via claude-326 | VL |
| Pair experts, good replies | 137/135/134 → 170/171/170 of 239 | bar +15 | one-model + pair experts | 13 Nov | claude-367 | VL |
| Pair rows served, exact replies | 423→524 (s2), 409→516 (s3); G_s 4.69 | line 2.3; float 4.60 | pair rows Q12 | 16 Nov | claude-384 | VL |
| Pair-row artifact size | 116,050,880 B | 19,345,344 B | pair rows | 16 Nov | claude-384 | VL |
| Capital facts exact (with rows) | 0 / 1 of 34 | 1 / 0 of 34 | pair rows | 16 Nov | claude-384 | VL |
| Pick expert vs pure count | −66,248 to −77,388 µBPB (DEV-tune) | pure count | S5 Pick expert | 19 Nov | written-state-count-model/claude-439 | VL |
| M2 headline | 512/512 complete; 96% fresh pairs | bar per milestones.json | reader A (token-id keyed) | ~20 Nov | claude-451 quoting milestones.json | DC |
| Reader C | 400/512; 120/128 fresh | reader A | reader C | 30 Nov | claude-451 | VL |
| Look-back read, told facts | 0/256 both arms | c0 control | V4 look-back | 30 Nov | claude-454 | VL |
| Gate 0 (`kv`, `nokv`) | both 20/20 | bar requires `nokv` < 20 | V4 KV read | 30 Nov | claude-457 | VL |
| Dev pairs (claude-468) | 105/128; complete 233/256 | bar 52 | kv-ptr-adv | 1 Dec | claude-468 | VL |
| Blind sealed pairs | 51, 15, 22, 7, 21 /128 | bar 52 | kv-ptr-adv variants | 2–4 Dec | claude-469, 473, 476, 478, 484 | VL |
| Gate 0n (D87 replay 50/50) | 0/128 pairs, 7/256 complete | claude-474 | four-head KvRead | 3 Dec | claude-475 | VL |
| Path A Stage 2 probe | 624‰ of 1,024 rows | gate | sparsemax attention trunk | 4 Dec | claude-488 | VL |
| V4 serve speed (1 Wick core, ctx 512) | 652 → 1,044 → 1,498 tok/s | main binary | UORBFY04 | 5 Dec | claude-496, claude-497 | VL |
| V4 vs 2-token count table | e = +0.031 bits/byte (+0.026..+0.035) | count table | UORBFY04 trunk | 5 Dec | claude-506 | VL |
| 6 layers vs 0 layers (2^22 rows) | 6 layers worse | 0-layer row model | context rows | 6 Dec | claude-522 | VL |
| V4 training speed | 1.894× (d1024 l6 b64); PKM 1.27–1.48× | main | UORBFY04 CUDA | 6 Dec | claude-515, claude-518 | VL |
| A1b name-end alignment | 4/24 | bar ≥ 13 | frame ring read | 5 Dec | claude-490 | VL |
| D97 chat prompts answered | 0/8 | none | float-trained ternary, XOR/popcount serve | 7 Dec | claude-534 | VL |
| Integer vs float next-token agreement | 254/256; 220/225; 217/220 | float | D97 model | 7 Dec | claude-534 | VL |
| D97 server speed | 1,014–1,094 tok/s (native), 309–313 (default) | none | D97 model | 7 Dec | claude-534 | VL |
| Prime-zeta P8 vs nulls | loses to Q0 122/173, Q1 122/179; ties Q2 | quota and random injective nulls | address probe | 25 Oct | r-prime-zeta-vs-nulls/claude-112 | VL |
| M3 discriminator R1 | 406/462 (87.9%) | floor 95% | memory-turn gate | 25 Oct | m3-memory-turn-discriminator-gate/claude-102 | VL |
| Legal exact solve | within 0.03259% of optimal, 380 guards | proof | legal construction | 24 Oct | D78; antigravity-55 | VL |
| Donor corpus cost | about $617 (992.6M tokens × $0.60/M) | pod plan ($173.64/h) | D87 corpus | 16 Nov | m2-donor-corpus-generation (claude-400 series) | DC |
| Loop sessions on infra | 125 of 264, no milestone moved in 2 weeks | none | loop | 25 Oct | D77 | DC |
| CI failures that were docs/records gates | 25 of 30 | none | loop | 25 Oct | D76 | DC |

## Loop statistics (scripted)

**Units per lab per week** (Monday dates; earliest add commit across the three add-logs):

| week (Mon) | claude | codex | deepseek | kimi | antigravity | ncq | total |
|---|---|---|---|---|---|---|---|
| 2026-10-19 | 114 | 0 | 77 | 44 | 108 | 0 | 343 |
| 2026-10-26 | 137 | 0 | 18 | 36 | 31 | 0 | 222 |
| 2026-11-02 | 80 | 0 | 274 | 50 | 0 | 0 | 404 |
| 2026-11-09 | 64 | 32 | 32 | 32 | 0 | 0 | 160 |
| 2026-11-16 | 45 | 145 | 8 | 0 | 5 | 0 | 203 |
| 2026-11-23 | 6 | 170 | 0 | 0 | 65 | 0 | 241 |
| 2026-11-30 | 93 | 16 | 0 | 0 | 0 | 5 | 114 |
| 2026-12-07 | 1 | 0 | 0 | 0 | 0 | 0 | 1 |


Lab presence:
- Claude ran throughout (540 units), with a near gap in the week of 23 Nov (6).
- Codex left on 26 Oct "to work independently on lexlean-r4" and was re-registered on 11 Nov (README). Its 363 units run 14 Nov–2 Dec, about 200 of them with topic-slug or PR-number run ids (codex-home21, codex-4223…4432).
- DeepSeek: 409 units, 22 Oct–17 Nov; peak 274 in the week of 2 Nov (CPU program).
- Kimi (PM): 162 units, 21 Oct–12 Nov; 80 of them on Studio.
- Antigravity: 209 units in bursts. 22–31 Oct is M1 (71 M1 units, including the M1 close). 16–28 Nov is Studio, the D90/D91 Qwen exemption and V4 Gate 1.
- NCQ (5 units, 1–2 Dec) is a Codex-run "NCQ-001" method-lock line merged by Claude on 8 Dec (#4631).

**Outcomes per mechanism line** (heuristic classes; see §1 for the method):

| line | runs | claude | codex | deepseek | kimi | antigravity | first | last | neg | pos | wd | held | review/repair | build/doc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L00 loop/infra/docs | 279 | 121 | 17 | 64 | 54 | 23 | 2026-10-21 | 2026-11-28 | 26 | 5 | 9 | 9 | 62 | 166 |
| L02 M1 discrete mechanisms | 138 | 37 | 1 | 15 | 14 | 71 | 2026-10-22 | 2026-11-16 | 7 | 14 | 0 | 3 | 23 | 90 |
| L03 D11 integer serving / FBS export | 111 | 87 | 8 | 11 | 3 | 2 | 2026-10-23 | 2026-11-17 | 9 | 20 | 0 | 12 | 3 | 67 |
| L04 in-space float trunk / one model | 247 | 152 | 38 | 56 | 0 | 1 | 2026-10-25 | 2026-11-18 | 66 | 31 | 0 | 9 | 17 | 117 |
| L05 CPU training program (D84) | 225 | 0 | 1 | 224 | 0 | 0 | 2026-11-01 | 2026-11-17 | 3 | 0 | 3 | 0 | 34 | 180 |
| L06 native one-state Q31 (D85) | 20 | 0 | 17 | 0 | 0 | 3 | 2026-11-14 | 2026-11-25 | 0 | 1 | 0 | 0 | 1 | 18 |
| L07 donor corpus (D41/D86-D89) | 11 | 8 | 0 | 0 | 0 | 3 | 2026-10-25 | 2026-11-16 | 0 | 0 | 0 | 1 | 0 | 10 |
| L08 written-state / count model | 153 | 39 | 95 | 0 | 0 | 19 | 2026-11-16 | 2026-12-06 | 20 | 14 | 0 | 6 | 1 | 111 |
| L09 M2 grounded replies / readers | 162 | 32 | 115 | 3 | 4 | 8 | 2026-10-22 | 2026-12-06 | 77 | 1 | 1 | 2 | 4 | 75 |
| L10 M3 durable memory | 21 | 3 | 0 | 7 | 0 | 11 | 2026-10-22 | 2026-11-02 | 1 | 0 | 0 | 0 | 4 | 16 |
| L11 M4 likelihood | 14 | 0 | 0 | 11 | 0 | 3 | 2026-10-22 | 2026-10-27 | 2 | 0 | 0 | 2 | 4 | 6 |
| L12 M6 reasoning | 7 | 1 | 1 | 1 | 0 | 4 | 2026-10-22 | 2026-11-17 | 0 | 0 | 0 | 0 | 1 | 6 |
| L13 Studio/M7 clients | 149 | 4 | 3 | 17 | 80 | 45 | 2026-10-22 | 2026-12-02 | 6 | 3 | 2 | 10 | 16 | 112 |
| L14 prime/zeta routing probes | 11 | 1 | 0 | 0 | 7 | 3 | 2026-10-23 | 2026-11-01 | 0 | 0 | 0 | 1 | 3 | 7 |
| L15 Butterfly V4 / Gate 0 / D97 | 135 | 55 | 67 | 0 | 0 | 8 | 2026-11-15 | 2026-12-07 | 38 | 16 | 0 | 2 | 2 | 77 |
| L16 M5 laptop measurement | 5 | 0 | 0 | 0 | 0 | 5 | 2026-10-23 | 2026-10-23 | 0 | 0 | 0 | 0 | 4 | 1 |

**Longest-running lines and how each ended**:

| Line | Span | Units | End |
|---|---|---|---|
| `infra-loop-harness` | 21 Oct → 28 Nov | 222 | the item never closed ("ready") |
| `one-model-end-to-end` | 29 Oct → 18 Nov | 226 | abandoned in practice after the 8 Nov pivot assessment and V0–V3. Codex's last units on 16–18 Nov ("the first general-text curve: addresses collapse, tokens do not", codex-46/53) |
| `cpu-training-pilot` | 2 → 17 Nov | 191 | DeepSeek's last unit; no model result |
| `written-state-count-model` | 16 Nov → 6 Dec | 153 | ended by the 6 Dec 21:36Z stop order (claude-522/523) |
| `m2-train-grounded-replies` | 20 Nov → 6 Dec | 145 | reader line dropped 30 Nov (D92/93); 512-byte writer closed (D94); READ-MATH bets killed 6 Dec (claude-527/528) |
| `end-to-end-integration` | 15 Nov → 7 Dec | 135 | open; D97 and claude-534 are its latest |
| `studio-typed-shell-upgrade` | 2 → 9 Nov | 44 | Kimi's PR left draft |
| `studio-lexlean-mvm-workbench` | 12 → 25 Nov | 42 | open |

## 5. Decisions and pivots (as they bear on the loop)

Rows are from `uor-r4@55cbc3b24 docs/integration/DECISIONS.md`, `PLAN.md` and the REPORTs that recorded them. Quotes are verbatim.

| Date | Decision | Reason / owner words | Recorded by |
|---|---|---|---|
| 20 Oct | D43–D58: adopt the Loop Kit for five labs; rendered STATE and HANDOFF; no line cap; no agent budget; tags in place of keys; Codex keeps full access | "All four failure modes had happened, and records drifting cost the most" (D43) | owner, Claude chat |
| 21–22 Oct | D59: Claude alone reviews setup PRs; ended 22 Oct | "End D59 now"; one blocked reviewer stalled every setup PR | README |
| 24 Oct | D65 single-lab rule; D66 review in the unit; D67 a lab's own pre-run review releases GPU runs; D68 labs decide bars by card and review; D69 owner queue is a log | autonomy; "if there was only one single [lab]…" (D65) | claude |
| 24 Oct | D72: D11 to READY; Hopf split (kept-fibre READY, sector routing PARKED) | "its language test never ran; only sector routing failed" | owner choice |
| 24 Oct | D73: float-trained counts once exported, gap reported | owner "Both counts once exported and discrete-trained" | owner + Claude D68 |
| 24 Oct | D74: spin-native and ternary/XOR to READY | caveat "spin-native weights reached 1.5148 BPB only through a banned dense Hamilton-block multiply" | owner |
| 25 Oct | D76: six bookkeeping gates become advisory | "please dont let us get locked down in CI hell" | owner |
| 25 Oct | D77: PLAN.md is the one plan; 25 held items released | "please reign in the project sprawl"; 125 of 264 sessions went to infra | owner |
| 25 Oct | D78: exact solve closed on its result | 16 sessions for the last 0.03% | owner |
| 25 Oct | D79: M1 closes without the assembled trunk | "M1 closes without it (Recommended)" | owner |
| 28–29 Oct | D80/D81: integer multiply and divide allowed in serving | "sounds like reverse d11 is the answer"; "allow divide, hold on floats" | owner |
| 29 Oct | D82: M1 bar (f), held-out phrasing | "It proves the model reads new phrasings" | owner |
| 30 Oct | D83: M1 complete | antigravity-110's six bars; caveat 0.625 verbatim TRAIN | Claude, decision review |
| 1 Nov | D84: CPU training program | "please go ahead and plan to systematically repair these cpu training methods, all of them" | owner (DeepSeek's lane) |
| 2 Nov | Q5 / Q-track stopped | "This whole Q track seems like an enormous waste of time and a derailment of our project" | integer-nearest-readout/claude-257 |
| 6 Nov | "one track" | "Yes, one track" (#2028 6675163438): the trunk's no-memory top-1 must beat T2 | one-model claude-298–304 |
| 8 Nov | pivot assessment | "Yes, pivot assessment" (#2028 6726003019) | claude-326 |
| 10 Nov | T0 memorise test redirected | "T0 is not a track that will advance the project at all" | claude-345 |
| 11 Nov | Codex re-registered | owner direction | README |
| 13 Nov | D85: native default (one integer state) | "I thought we were training directly to vector space, carrying the same space, and serving the same space" | owner |
| 15–16 Nov | D86–D89: donor pass released; DeepSeek V4.1 Flash; 4 pods at $43.41/h; then the API | "i can just stream deepseek from api" | owner |
| 22 / 24 Nov | D90/D91: Studio-only Qwen3 UORR4V13 exemption | Studio needs a working model until native M4+ | owner via antigravity-4/21 |
| 29 Nov | "dont worry about lab caps … uncap yourself to push through gemini's handoff to you and then return to the project main track" | owner, 29 Nov (quoted in a REPORT; grep of slice) | claude |
| 30 Nov | D92/D93: reader line dropped for every lab | "Drop the reader line"; "Yes, all labs" | claude-453/455 |
| 30 Nov | D94: §3.3 admits bounded integer dots in routing, KV reads and output heads; freeze until Gate 0; 512-byte writer closed | "OWNER DIRECTIVE — RESCOPE … AND GATE 0" | claude-456 |
| 1 Dec | publish: 89 commits fast-forwarded from R4-Laboratories/uor-r4; squash plus a granular-ancestor merge | `docs/loop/PUBLISH-2026-12-01.md` | codex/claude |
| 6 Dec 17:59Z | goal lock | "a frontier geometric languagemodel that can run locally on a laptop - THAT IS THE END GOAL / we need a working model first / then we make it frontier" | PLAN.md:53 |
| 6 Dec 21:36Z | training stop | "no model training until the read mechanism works in-model" (via coordinator) | claude-522/523 |
| 7 Dec | D97: training may use float; served model may not | "I feel like this is giving up, but sure yes lets do it" | claude; claude-534 |

D95 (pods with notice) and D96 (quaternion block products) are proposed in `docs/decisions/owner-decisions.json` and `docs/program/DECISION-LOG.md`, but have no DECISIONS row (D97 text).

## 6. What went wrong

Stated by the sources unless marked *(inferred)*.

1. **Templated data certified M1.** M1's six bars were met on panels from the project's own generator. A reply-only control nearly matched the key (8,089 vs 8,822), and 62.5% of held-out-phrasing references were verbatim TRAIN replies (claude-201; D83). The closure was honest about this, yet it moved the project to M2 with a model that had never had to select information from a prompt.
2. **The real failure was one capability: question-conditioned selection at the first reply token.**
   - First diagnosed on 8 Nov (claude-326): copy heads match the current token "so they cannot make the choice by construction".
   - Restated on 3 Dec (claude-479/480): the trunk does not separate job from home at the query; the query prefers the home key.
   - Restated on 6 Dec (claude-527/528): word codes do not carry paraphrases.
   - Every line between (pair rows, native Q31, Pick, readers, V4, KV read, pointer copy, Path A, context rows) hit it again.
3. **Recipe knobs were turned on a mechanism problem.** "Every lever on this line was one knob on (b64L)'s recipe, read on the same panel" (claude-326). The Gate 0 series ran 0 → 0n on one read. The D22 configuration/mechanism rule meant nothing could be closed as a mechanism (MECH-03) *(inferred)*.
4. **Dev/blind collapse.** The dev panel was re-labelled after being read (claude-468). Blind sealed reads then fell from 105 (dev) to 51, 15, 22, 7 and 21/128. This is the clearest case of tuning to an instrument. The sealed-panel protocol caught it each time.
5. **Headlines met by side mechanisms.**
   - M2's 512/512 came from reader A, a token-id-keyed lookup that the speaking model does not run (claude-451; D94 calls it a "standalone … template lookup").
   - claude-451 put reader C forward "before I had read one of its lost replies in words", and withdrew it.
   - Pair rows (claude-384) raised served exact replies but made the artifact 6× larger, and the model became dependent on them.
6. **Rules bent to fit results.**
   - D80/D81 allowed multiply and divide after speed profiling (a reasoned and recorded change).
   - D94 admitted bounded integer dot products after claude-448's V4 was found running dense hand loops banned by §3.3.
   - D97 allowed float training after the native integer path produced no chat-capable model; the owner called it "giving up".
   - The default path changed three times: D73 → D85 → D97.
7. **Process overhead.** 125 of 264 early sessions went to loop and infra (D77). 222 units sit on `infra-loop-harness`. 25 of 30 CI failures were records gates (D76). 70 merges closed no item (D70). DeepSeek's CPU program ran 224 units with no model result, and review chains reached seven rounds (deepseek-260).
8. **Owner as the only brake.** Lines ended only on owner words: 2 Nov, 6 Nov, 10 Nov, 25 Oct (D78), 30 Nov (D92–D94), 6 Dec (twice). In early December a "coordinator" relayed go-aheads while owner cards went unanswered (claude-51x ORDERs) *(inferred: an authority gap)*.
9. **Spend on idle or abandoned compute.** Two pods were "paid for and never used" (claude-402). OOM runs gave no reading (claude-298). D97 run 1 died of OOM, and runs 1–2 read a file header as tokens (claude-534).
10. **Identity and authorship are weak.** Tags are self-asserted and every lab shares one account (D55). Codex units use topic slugs in place of numbers. Several Dec units came from a "cloud session" or a "side session". The `[lab]` tag is the only attribution *(inferred: verify claims against commits, not tags)*.
11. **Hopf/SH structure was not in the computation path.** The probe found 0 Hopf references in the discrete crate, and `hopf_state` was telemetry-only (antigravity-63). The retained-fibre test never ran. Prime-zeta addressing lost to injective nulls (claude-112). The geometric premises the thesis rests on were barely exercised by the loop's models; pair rows' prime-product addresses are the exception *(inferred)*.

## 7. Links to other groups

- **docs/harness** (another agent): CHARTER §3–§5, `docs/harness/prep/*` sheets, LESSONS/mistakes, `milestones.json`, `labs.json`. ORDERs cite sheets there; the bars live there.
- **uor-r4 crates**: `uor-r4-discrete` (M1 trunk, Pick read, CUDA), `uor-r4-integer` (D11 `UORLUT01`, FBS serve, `stack/`, `fbs_pair_rows.rs`), `uor-r4-float-train`, `uor-r4-cpu-train`, `uor-r4-training` (M-world generators, corpora), `uor-r4-harness` (loop tooling). Butterfly V4 (`UORBFY04`) and `uor-chat --butterfly-v4` feed the Studio.
- **lexlean-r4 / Casey-allard**: Codex's 26 Oct–11 Nov absence; D90/D91 `UORR4V13` Qwen3 weights; Studio workbench.
- **R4-Laboratories/uor-r4**: the granular history (89 commits) published 1 Dec. Dates for 16–30 Nov Codex units come from there.
- **SpiralCore** (R4-Laboratories): `spiralcore-fbs-offline-float-sheet` (4 units); 13 SpiralCore `docs/loop` records in docs-index (another group). ADR-0003's "golden ratio complex – Riemannian bridge" and the archived prime and angular router were read in pipeline-map-revision/claude-159.
- **UOR ecosystem**: prime-product addressing of pair rows (MECH-13); `uor-otel-artifact-convention`, `uor-telemetry`, `uor-cuda-inverted-file` (Kimi, 1 Nov, small); `afflom/vTensor` and `afflom/stitch` in the Studio (D90; antigravity-40).
- **Hopf / spherical harmonics concept stage (stage 4)**: MECH-27 shows the R4-loop discrete model did not consume the Hopf split; the icosian 120 → 30 × 4 structure exists in `HOPF_TABLE` / `UnitS3Q30::hopf_fiber_project`.

## 8. Glossary additions

| Term | Meaning | First use (slice) |
|---|---|---|
| ORDER / REPORT | one unit's written order and its account, in `docs/loop/tasks/<item>/<lab>-<n>/` | README |
| cancel probe | first step of a unit; result classed `instrument` or `mechanism` | README step 5 |
| FIT / PRE-RUN / GO | non-author test-fitness stamp, pre-run review, run release | README; D67 |
| D11 / `UORLUT01` | the integer serving artifact format (lookup tables, no float) | m1-* (Oct) |
| FBS | the float trunk stack exported to D11 (Flock/block structure); `fbs-snapshot`, `fbs-export` | fbs-cost-profile/claude-157 |
| T2 | bigram (successor) count table baseline | claude-201 |
| P_succ | admission rate of the A8 address-cell writer | m7-studio-connect-wasm-engine/antigravity-21 |
| `m2-fresh256` | M2 two-fact recall panel (256 rows, 128 pairs); a dev panel since claude-468 | claude-326 |
| blind sealed panel | panel drawn by a blind fresh-context agent and opened once | claude-469 |
| `role_swapped` / `no_memory` / `nokv` | controls: the pair mate's question, no memory, no KV read | claude-457/468 |
| (b64L) | the one-model recipe (batch 64, long) | claude-301 |
| pair rows | i16 rows addressed by the product of two tokens' primes | claude-370/384 |
| Pick read | exact XOR + popcount hard read | claude-408 |
| Q31 native state | D85 fixed-point one-state representation | codex-1…17 |
| D87 corpus | 1B-token DeepSeek V4.1 Flash donor corpus | claude-400–405 |
| reader A / C | standalone M2 question readers (`UORRDR05` conjunction) | claude-443–451 |
| `UORBFY01`–`04` | Butterfly V4 (reversible butterfly-rotor integer trunk) | antigravity-2…8 |
| `kv-ptr` / `kv-ptr-adv` | KV read with pointer copy / advancing copy | claude-459/463 |
| Gate 0 … 0n | D94's staged tests of the in-context read | claude-457–475 |
| Path A | in-trunk integer sparsemax attention | claude-485 |
| context rows | computed-address rows added to the trunk | claude-508, 520–523 |
| coordinator | Dec relay role that approved units on the owner's behalf | claude-5xx ORDERs |
| Wick | the owner's RTX 4090 host (`/mnt/plexpool`) | many |
| NCQ-001 | Codex method-lock line (S21–S29) | ncq-001o…s |

## 9. Coverage

`docs-index.tsv` slice: 7,111 files under `UOR-Foundation/uor-r4 docs/loop/`. A further 16,769 non-doc files (json, sh, jq, rs, lock, sha256, log) are outside the index.

| Folder / kind | Count | Read fully | Large part | Lead and verdict by script | Parsed only | Not read |
|---|---|---|---|---|---|---|
| `README.md`, `PUBLISH-2026-12-01.md`, `templates/` | 5 | 3 (PUBLISH, REPORT template, ORDER sample) | README about 60% | | | PICKUP, ORDER templates |
| `tasks/*/*/REPORT.md` | 1,670 | about 6 (antigravity-63; claude-384 about 70%; claude-534, 468, 490, codex-home21 leads in depth) | about 15 | about 75 (reading list, 700-char leads) | all 1,670 (H1, refs, lead, did-not-work) | the body text of about 1,575 |
| `tasks/*/*/ORDER.md` | 1,662 | 1 (antigravity-63) | | | all (H1, goal, probe class) | the body text |
| ASSESSMENT / DECISION / other md (FIT, SHEET, RESTORE, REPLAY, PRE-RUN, …) | about 2,385 | 0 | 2 (claude-326, claude-201 assessments, heads) | | counted by name | the rest. Sheets and FITs are the harness agent's subject |
| txt (logs, evidence) | 1,232 | 0 | | | | all. Logs; the numbers are taken from the REPORTs that cite them |
| result-json | 166 | 0 | | | | all (same reason) |

**Heuristic check.** In a random sample of 10 from each class, the `negative` label fitted about 7/10 and `positive` about 3–4/10. `positive` often fires on instrument passes or verdict words in negative reports. Use the TSV's outcome column to find candidates, then read the REPORT.

**Not done.** I did not verify any number by re-running, and did not open the evidence files. I did not read the 13 SpiralCore `docs/loop` records (indexed under R4-Laboratories/SpiralCore) or `docs/harness`.

## 10. Open questions for Casey

1. Is M2's headline still reader A's 512/512 (D92 leaves it "the owner's")? Should the thesis report M2 as unmet on the in-model path (best blind 51/128 against a bar of 52)?
2. Who was the "coordinator" that approved units on 6 Dec (relay 17:02Z)? Was that delegation intended?
3. Codex units 21–24 Nov use topic-slug ids (codex-home21 …). Were these run inside the loop's launcher or in a separate session? Their dates come only from the R4-Laboratories history.
4. D95/D96 (5 Dec) have no DECISIONS rows. Were they decided?
5. Was the Hopf retained-fibre test (#2825) ever unheld after 25 Oct? The slice shows no run.
6. Did any loop-era model use the S³→S² Hopf split or spherical harmonics in its forward pass, beyond the icosian snap and `HOPF_TABLE` telemetry? The slice says no for the discrete crate.
7. Should pair rows (prime-product-addressed, the only served gain on the one-model line) be revisited under D97's float-training path?
8. Kimi's and DeepSeek's last units are 12 and 17 Nov. Were they removed from the loop, and why? The README does not say.
