# v4-xray speedup handoff — session_014aP9Y7XQ3DitL62j72bhtp

- Dates: 2026-11-29 00:18Z – 21:13Z. Model claude-fable-5-2, effort xhigh. Origin Claude Code desktop (Casey's Mac), repo R4-Laboratories/uor-r4 (origin "must be R4-Laboratories/uor-r4 (never push to UOR-Foundation)").
- Coverage: PARTIAL by paging (last 5 pages, 20:37–21:13Z) + two compaction summaries (20:48Z, 21:09Z) that restate the whole session, including every user message. Earlier raw pages not read.

## Casey's asks (verbatim, from the summaries' "All user messages")
1. A pasted `[antigravity]` (Gemini) → claude handoff for the Butterfly-Rotor track (same text as session_014aP9Y8gAAwVcFebM8ZbQ4p): finish/merge antigravity-8 (NEON speedup + v4-xray), then run the next GPU unit with the X-ray-driven fixes.
2. "please also try and keep the local hard drive from filling up"
3. "you may rent vast gpu's if you need as much as you need to complete this work"
4. "it refills at 20 so go ahead and just run it you muppet" (re asking about Vast credit)
5. "dont worry about lab caps, we are pushing right now, uncap yourself to push through gemini's handoff to you and then return to the project main track"
6. "based on the results so far have we answered the questions these runs have set out to answer? I think we have another 12 hours of running to do - does it still buy us answers or advance our project to let it finish or have we already ruled it out by halfway through the data?"
7. "Yes, stop fc" / "Finish as diagnostic"
8. "how is this going? are you ever going to publish updates to the studio? antigravity finished a ton of AI's I think and so did you, are they being planned on being added to the wasm serving in a fast way that we've discovered? is that part of the plan still?"
9. "Yes, Studio first" (next unit = Studio serving the model that actually answers: M2 question reader in front of the M1 trunk).

## What was done, in order
1. antigravity-8 finished and merged: PR 196 → 90f0cf7d (bit-exact ARM64 NEON speedup of `ButterflyV4Prepared`; pure-integer v4-xray forensic tool).
2. Unit claude-448 (handoff step 2): UORBFY04 v1 with octave carry "retention bands" (multi-timescale S³ keep), frequency-balanced vocab table, PKM budget moved into depth (D=1024, L=8); trained on full shuffled TRAIN (737.5M tokens) on rented Vast 2×RTX 5090 pods; pre-registered `full/SHEET.md`.
3. Codex (codex-4413/DIAGNOSTIC-SCOPE.md) found two hand-written dense loops (`block_head_dots_64`, `block_pkm_head_route`) in the trainer, byte-identical to antigravity-7's: a CHARTER §3.3 ("No dense matrix multiplication or GEMM anywhere … including wrappers and hand loops") problem. Owner chose "Finish as diagnostic".
4. Three fresh-context reviews; wording corrections; PR 198 merged f0ff075e (2026-11-29T21:01Z), verified on fresh main.
5. Began unit claude-450 (Studio serves the M2 answering artifact) — groundwork only: browser load path parses the reader artifact, but there is no WASM reply export, the worker does not admit schema `uor-r4.lut-discrete-question-reader/1`, and the 122 MB answering artifact (sha 604fcd03…) was missing from the laptop (`local/claude/d11-reader/` deleted).

## Results (claude-448, one seed each; micro-BPB chat / E1_all / E1_nov; shuffled bound; M1 tok/s) — DIAGNOSTIC ONLY
| arm | chat | E1_all | E1_nov | shuf | M1 tok/s |
|---|---|---|---|---|---|
| f0 | 1,862,296 | 2,017,882 | 2,026,873 | 7,291 | 1,770 |
| fa | 1,891,046 | 2,060,975 | 2,053,625 | 7,001 | 1,927 |
| fv | 1,895,184 | 2,056,379 | 2,074,802 | 7,673 | 1,900 |
| fb | 1,877,843 | 2,031,479 | 2,041,614 | 8,926 | 1,417 |
| fd | 1,881,807 | 2,035,540 | 2,061,074 | 7,427 | 1,332 |
- All arms: E2 false, E3 0/256, sheet letter (d), CUDA=M1 replay 0 diffs. "No model gives a single correct complete reply out of 256." fc stopped by owner.
- Gate 1 bars (handoff): chat-v0-p2 ≤ 1.60 BPB, E1_nov < 1,717,007, E2 & E3 ≥ 52/128, ≥1,000 tok/s M1, < 50 MB → 3 of 5 fail (4 of 5 by sheet rule (b)). Gate 2 (sealed DEV-test) NOT run.
- X-ray: with retention bands "the prompt still present in the model's state after 64 answer tokens" — a diagnostic reading, not a result.
- Cost: 51.13 pod-hours, $108.59 (5 Vast pods).
- Baseline for comparison (antigravity-7, from the handoff): E1_all 2,329,831 / E1_nov 2,286,637 (D512 L10) on 117.5M tokens.

## Decisions (quoted)
- "Finish as diagnostic" (one arm's decision, not a ruling on §3.3); "[claude] treats them as inside the ban until the owner rules."
- "Yes, Studio first": Studio update before the M2 unified-model unit (claude-447 G1).

## What failed and why
- Gate 1 missed on every arm; no correct reply. Stated causes in handoff: S³ fast forgetting, under-training. Inferred: even 737.5M tokens with retention bands gave ~1.86 BPB on chat, far from the 1.60 bar — architecture capacity, not data volume, looks binding.
- The "0 matmul" claim of antigravity-7 did not hold for two dense hand loops (process failure: the zero-float/MMA PTX audit does not detect dense integer loops written by hand).
- Process slips listed by the agent: wrong reviewer model recorded in PR 196/225 records, failed first launch, stalled pod, Codex's pod refused because of claude's pods, a test run with 0 tests executed, etc.

## Mechanisms touched
Butterfly-Rotor V4 / UORBFY04 (S³ carry, ReGLU, PKM, shift_mix, hierarchical 64×64 head, retention bands, frequency-balanced vocab perm); v4-xray instrument; Gate 1/Gate 2; Studio M7 WASM path (`wasm_serve.rs`, `uor_model_worker.js`); M2 question reader artifact. See Stage 1 uor-r4-code.md for MECH ids of Butterfly V4.

## Turning points
- Casey lifting caps for the push ("uncap yourself") and then questioning whether 12 more GPU hours "still buy us answers" → stop fc, finish diagnostic.
- Casey's Studio question ("are you ever going to publish updates to the studio?") redirects the lab to serving in the browser.
