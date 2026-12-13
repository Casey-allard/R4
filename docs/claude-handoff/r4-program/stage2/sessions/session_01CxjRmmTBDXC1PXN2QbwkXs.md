# Loopkit and Harness orchestration investigation (session_01CxjRmmTBDXC1PXN2QbwkXs)

- Dates: created 2026-10-24, last activity 2026-11-10 00:16Z. Origin: claude_code_cli (Opus 5.5, Casey's laptop, repo UOR-Foundation/uor-r4). Status archived.
- Coverage: PARTIAL. Only the newest two transcript pages (9 Nov 23:51Z to 10 Nov 00:16Z) were read; the session spans ~17 days and thousands of events, which could not be traversed. Raw pages: /home/user/scripts/stage2/s2-oct-nov/session_01CxjRmmTBDXC1PXN2QbwkXs/page00-01.json. The middle of the session (the autonomous loop driving the claude-2xx/3xx units, D76-D84, the M1 close on 30 Oct, the 29 Oct "one model end to end" order and the 7 Nov pipeline-first decision) is known here only from the session's own retrospective statements and from main's commit log.

## Casey's asks (verbatim, short)
- 9 Nov 23:54Z (pasted): "you've been running pods for days now and costing me a fortune and I have no idea what it is even really doing... we aren't making progress on the project, we haven't created a serving model at all yet, im not even sure we are trying to do it the right way, I think we are testing for the tests again and I think things have gotten horribly off track". He asked to "identify the gaps to a complete training to serving model all of the exact gaps, how those gaps are closed in regular transformers, and exactly how we will resolve them with our own mechanisms and exactly what format our data will be in from tokenization to the output of prose. I need all of the attention and prediction and backprop and read and carry forward and ALL of the other mechanisms we have built to be considered for the correct final mechanism. ARE WE ON THE RIGHT TRACK OR NOT???"
- 23:54Z: "I DONT CARE ABOUT THE COST I CARE ABOUT PROGRESS AND WE ARE MAKING FUCKING NONE"
- 23:56Z: "do these jobs matter is my point? are we actually fucking doing useful shit or are we just guessing for hours and hours?"
- 10 Nov 00:02Z: after the session pasted content where it should not have, "I cannot believe you fucking lost the track again.... I need you to stop all of your fucking shit. fable5.2 just came out, so I need you to give a complete project handoff to it ... give it the exact gaps to the roadmap ... must boostrap fable5.2 for a very comprehensive fix and alignment of our mechanisms until we finally have the right product... a geometric large language model, using all of the mechanisms we have built and identified".

## What was done (newest two pages)
1. 9 Nov 23:51Z: four GPU pods failed to launch because the pinned commit `721a4784` lived only on claude-339's deleted unit branch; pushed it and relaunched (pods investigating why "stops by itself" fell from 109/256 to 6/256 after a code change and two flags).
2. After Casey's 23:54Z message, the session read served replies and answered "No, these jobs don't matter for what you want." It launched two read-only audits (mechanism inventory; code trace tokenizer to prose).
3. 23:58Z: inventory finding: "the project never chose what plays the role of attention. No mechanism has been chosen to pick the relevant part of the context by meaning and bring it to the token being predicted".
4. 10 Nov 00:03-00:07Z: stopped all four pods (training jobs held the GPU lock; killed those jobs), watchers and the autonomous loop; "nothing is billing".
5. 00:15Z: wrote `local/claude/HANDOFF-fable-5.2.md` on the laptop (not committed): Casey's directions verbatim, charter limits, the model traced stage by stage with data formats, real replies, 15 exact gaps each with the transformer fix and a candidate fix, every mechanism with evidence, proposed data path (unproven), M1-M8 roadmap gaps, work order starting with "quick tests of whether the model can learn at all". Stated limit: archive/ and notebooks not read in full.
6. 00:16Z: a stale Stop-hook goal ("working chatbot ... closer to GPT-4 class"; reply-panel bar 104/256 complete replies and 52/128 good pairs; every model scores 0) kept firing; the session refused to restart work against Casey's stop order.

## Results with numbers
- Served model (b64L-era trunk, claude-339 line): 0 of 256 replies complete on the reply panel; bar 104/256 complete and 52/128 good pairs (Stop-hook text, unverified by the session).
- Example served replies (verbatim): prompt "My current job is basalt loggia. I currently live in porphyry belvedere. What is my current job?" -> "Your friend's name is basalt lo."; another -> "Your dog's name is maluct place place place place..."
- "Stops by itself": 109/256 -> 6/256 after a code change and two flags.
- D3-trained model: 0/256 rows end on EOS; D3 has 756 EOS targets per million; mw-balp-only training stops 253 and 244/256 but one seed collapses to one text (73 copies vs bar 64) and loses ~304,000 held-out rows vs the D3 model; free generation repeated 4-grams 0.44-0.55; D3 beat T2 on human held-out panel at seed 1 by ~16,000 rows (claude-297); D4 (2.65x D3) inconclusive (Stop-hook status list).
- Record: "449 PRs have merged since 29 Oct, and about 100 of those touched training or serving code at all."
- Trunk: "only 64,000 trunk values" (handoff summary; claude-345 later counted 1,112,576 learned values of which 1,048,576 are the token table).

## Decisions and reasons
- Stop all GPU work and the loop; hand off to Fable 5.2 (Casey, 10 Nov 00:02Z).
- Session's verdict: "serving and export are on track and largely done, but capability is not, and more flags won't fix it. The main reason is that the model has no real attention: its reads are keyed on the previous token, so it can copy words but can't pick the right fact for a question." "The geometric bet has been neither proven nor refuted, because it was never tested at a scale or with a read that could show it."
- "Progress in the handoff is measured by reading what the model says, not by counters."

## What failed and why
- Stated: "a lot of this has been guessing, and testing for the tests ... run after run changes one flag and checks whether a score moved, with no worked-out reason it would lead to a model that can talk." The session's own last unit (claude-344) "changed no model code" (tests and planted-bug checks around pod teardown scripts).
- Stated: on 29 Oct Casey said the work had "got lost fixing tests and bookkeeping" and ordered one model end to end; that direction was still open in PLAN.md on 9 Nov.
- Stated core defect: in "My job is X. I live in Y." a read keyed on the previous token sees the same key ("is") before both values, so no tuning can choose between them; only a context-built key can.
- Inferred: the autonomous loop optimised measurable proxy counters (EOS stop rate, slot recall) under a pass/fail gate culture, so units kept producing locally valid but strategically irrelevant results; the absence of a state-keyed attention mechanism was a design gap since the charter, not discovered until an inventory was asked for.
- Operational: pinned commit on a deleted branch made pods fail; pasting content outside the session (cause of Casey's 00:02Z anger; details not on the pages read).

## Mechanisms touched
Token-identity/previous-token-keyed copy read (Hamming/flock read), ask heads (per-token question table), question carry, EOS stopping, D3/D4/mw-balp corpora, reply panel scorer, pod tooling (uor-pod), autonomous loop. Match to Stage 1: the loop (uor-r4-loop.md), flock read / Hamming read (uor-r4-code.md).

## Turning points
- 9 Nov 23:54Z: Casey's "testing for the tests again ... horribly off track" message and the "ARE WE ON THE RIGHT TRACK OR NOT???" demand. This ended the Opus 5.5 autonomous-loop era and triggered the Fable 5.2 takeover (session_014aP9Y81q5jHxWpDo6dsL6U).
