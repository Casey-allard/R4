# Stage 2 period summary — s2-nov-dec (20 Nov – 8 Dec 2026)

Sources: 12 Claude Code sessions (per-session notes in sessions/), plus merged commits and REPORTs on UOR-Foundation/uor-r4 and R4-Laboratories/uor-r4 where transcripts were not paged to their start.

## Dated event list
| date | event | source | evidence |
|---|---|---|---|
| 2026-11-20 | Adversarial review of an external RH "proof" announcement (remark.pdf); verdict: no proof in the document; Lean archive not examined at Casey's choice | session_014aP9Y949katcsLjewz4pUQ | VERIFIED-LOG (transcript) |
| 2026-11-16 | Standing goal (quoted in a later summary): "a 1b param equivalent model that can be trained and served on this laptop … without matmul and softmax"; "prioritize existing engines and mechanisms, even if they are retired or failed" | session_014aP9Y7BtXzvGr2gN4KoY7a (summary) | relay of verbatim quote |
| 2026-11-20 | Casey's frustration: "no milestone has moved", "dont get lost in mechanisms", "DUDE FUCK THE HARNESS…", "you have already lost the plot again" | same | relay of verbatim quote |
| 2026-11-21→29 | M2 reader line (claude-443/446/447) on PR UOR-Foundation/uor-r4#4136: told-turn frames, kin tables, pointers, address arm; ≈95 owner chip answers incl. 28 distinct "Trace …"; claude-446 closes: D87 has no told-fact dialogues | session_014aP9Y7ax7X4mA681MCxSA9; UOR-Foundation/uor-r4@340ad6f9e | VERIFIED-LOG |
| 2026-11-22 / 24 | D90 / D91: Studio-only exemption to serve external pure-integer quantized Qwen3-0.6B / 1.7B (UORR4V13, lexlean-r4) until native M4+ | R4-Laboratories/uor-r4@a291c687 DECISIONS.md:294–295 | VERIFIED-LOG |
| 2026-11-23 | Harness rule `harness.documented_commands` broken by antigravity REPORT; fixed (#4197) then re-broken by the fix's own REPORT, repaired (#4199) | session_014aP9Y8746n94no1g8RUaGA | VERIFIED-LOG |
| 2026-11-27 | PR 4136 conflict loop (stale local main, Auto-fix bound to a session with no worktree); swapped panel re-read as a control (rows 119–124 corrected) | session_014aP9Y7BtXzvGr2gN4KoY7a | VERIFIED-LOG (relay) |
| ≤2026-11-28 | Work moves to R4-Laboratories/uor-r4 (antigravity-7 PR #23: UORBFY04 v1 pure-integer CUDA trainer on RTX 5090) | session_014aP9Y8gAAwVcFebM8ZbQ4p | relay of handoff |
| 2026-11-29 00:10 | Antigravity (Gemini) → claude handoff: NEON speedup (−42–44% instructions), v4-xray, six X-ray findings (S³ forgets past ~10 tokens; PKM deadweight; coarse head collapse) | session_014aP9Y8gAAwVcFebM8ZbQ4p | VERIFIED-LOG |
| 2026-11-29 | claude-448: UORBFY04 retention bands + balanced vocab + depth, full 737.5M TRAIN, 5 arms on Vast (51 pod-h, $108.59): chat ≈1.86–1.90 BPB, E3 0/256, no correct reply; Codex finds two dense hand loops (§3.3); "Finish as diagnostic"; PR 198 f0ff075e | session_014aP9Y7XQ3DitL62j72bhtp | VERIFIED-LOG |
| 2026-11-29 | "Yes, Studio first"; Casey: "there are no new models even listed…", "we explored like 20 different mechanisms… ZERO MENTION", "TRAIN AND SERVER YOUR ALTERNATIVES…"; owner protocol "Own the decision about what is broken…" | session_014aP9Y8uZa1nWShHEefxzxZ (summary) | verbatim |
| 2026-11-30 00:04–02:42 | claude-450 answering model in browser Studio (#231); claude-452 reader artifact released to public Studio (#237); claude-451 trunk-frame reader cuts replies at 26 word pieces (#238) | git UOR-Foundation/uor-r4 main | VERIFIED-LOG |
| 2026-11-30 03:03 | D92 "Drop the reader line"; 03:41 D93 "Yes, all labs" | DECISIONS.md:296–297; session_014aP9Y6MuGetVuzE1RYXKip | VERIFIED-LOG |
| 2026-11-30 ≈04:10 | D94 owner directive: §3.3 permits bounded integer dot products (routing, KV reads, hierarchical heads); freeze on pods/full-corpus runs until Gate 0; Gate 0 bar 20/20 | DECISIONS.md:298; session_014aP9Y6p77AbeobExKx3jCE | VERIFIED-LOG |
| 2026-11-30 04:19 | Diagnosis of 0/256 for all Butterfly arms: no recall training + no addressable memory; recall SFT slice (10.16M tokens) added ("Yes, add it") — run had already launched (agent asked on a false premise) | session_014aP9Y6MuGetVuzE1RYXKip | VERIFIED-LOG |
| 2026-11-30 06:46 | Gate 0 FAILED (nokv also 20/20); 09:58 Gate 0b FAILED (0/64 both arms); 17:52 Gate 0c PASSED (copy pointer, non-selective); 22:32 Gate 0d FAIL | git main claude-457/458/459/462 REPORTs | VERIFIED-LOG |
| 2026-11-30 15:08 | claude-454 look-back read: c0 and lb both 0/256 told facts; "It's 2511." | session_014aP9Y8uZa1nWShHEefxzxZ | VERIFIED-LOG |
| 2026-11-30 16:20 | claude-460 PR 252: Butterfly V4 c0 runs in Studio, 15/15 byte parity; not published | session_014aP9Y6UsDKhYz5sS8HmYcf | VERIFIED-LOG |
| 2026-12-01 20:00 | Harness and loop pointed back at UOR-Foundation/uor-r4 (#4378) | git 516f3777 | VERIFIED-LOG |
| 2026-12-01→04 | claude-468: dev panel 22 → 105/128; blind sealed reads 51, 15, 22, 7 of 128 — none pass | git main claude-468…484 | VERIFIED-LOG |
| 2026-12-02 08:11 | claude-472 (#4399): Studio loads any pinned UORBFY04 catalog entry, 128/128 parity; main does not build serving features (17 errors after #4139/#4315) | session_014aP9Y6M5evq9C7tkRc7wn1 | VERIFIED-LOG |
| 2026-12-04 | claude-486 restores main build; 14:37 owner directive Path A; 20:46 claude-485 in-trunk integer sparsemax attention merged (loss 288,455 vs 293,377 without; decode 903 vs 1,878 tok/s); Stage 2 "Not yet" | session_014aP9Y6p77AbeobExKx3jCE | VERIFIED-LOG |
| 2026-12-05 | claude-488 Path A Stage 2 gate not met (624‰ vs 800‰); pivot note after four negative M2 gates; claude-500 Q0: V4 behind D87 count reference (1.66× R*); D95 (pods for exploration), owner ruling quaternion block products allowed (D96) | git main 8f11d18a, c08352d2, f4d1dddb, 71a27cea | VERIFIED-LOG |
| 2026-12-06 17:59 | GOAL LOCK (verbatim): "a frontier geometric languagemodel that can run locally on a laptop - THAT IS THE END GOAL / we need a working model first / then we make it frontier"; Operating model v2 (ladder, Lean checks); Casey 17:55: "if we haven't solved attention or prediction then why the fuck are we spending days training shit that has no chance of working?" | UOR-Foundation/uor-r4@55cbc3b2 docs/program/OPERATING-MODEL.md; commit 35d6cbf2 | VERIFIED-LOG |
| 2026-12-06 | claude-521…531: zero-layer context-row models, six layers lose to no layers on the 2^22 row table (claude-522), gap to the 3-token count table holds 250M→735M tokens (claude-523), attention trunk answers 0 of 8 everyday prompts (claude-530/531) | git main | VERIFIED-LOG |
| 2026-12-07 04:13 | D97: training may use float/GEMM/softmax CE; served model keeps every serving rule (CHARTER §3.14). Casey: "I feel like this is giving up, but sure yes lets do it" | git d01d5c4e | VERIFIED-LOG |
| 2026-12-07 16:18 | claude-534 MatMul-free LM (float trainer + integer XOR/popcount server): TinyStories coherent, chat 0 of 8 | git 4cc40b64 | VERIFIED-LOG |
| 2026-12-08 05:49→16:14 | Rust/CUDA port of Casey's `train_uor_r4_gpu.py` (Hopf-MoE 380M): six reference bugs B1–B6 (B1: trains on prompts only, 0 assistant turns); gates G1–G4 + data gate; 2,670 → 4,050–4,180 tok/s; live wick run hot-swapped at step 2000 (4,291 tok/s); PR #4632 | session_014aP9YAosKnH6GsSoHw1MDj; PARITY-SPEC.md | VERIFIED-LOG |
| 2026-12-08 16:50→18:02 | claude-536 Qwen3.6-35B-A3B → served ternary: G0 0.517 vs 0.05 FAIL; "ternary rounding of trained weights is the failure"; Hopf weight code slightly worse than rotated scalar Lloyd-Max | git a4f0f0fd…0922b69d | VERIFIED-LOG (owned by Stage 1 r4.md) |
| 2026-12-08 21:11 | Casey-allard/R4 clean repo initial commit (code authored by Google AI Studio / Gemini, run by Claude on M1/wick) | Casey-allard/R4 9ea0bcd; Stage 1 r4.md | VERIFIED-LOG |

## Narrative (≤500 words)
The period opens with the M2 "reader" line at its most granular: a side session on PR #4136 answered roughly ninety-five one-line owner chips, a third of them "Trace …", each moving development-panel counts while the milestone stayed at a 512/512 headline produced by a lookup that "stands apart from the model that speaks". Casey's 20 Nov words — "no milestone has moved", "dont get lost in mechanisms", "fuck the harness" — frame everything after. The harness itself ate sessions (a rule broken, fixed, and broken again by the fix's own report; a PR conflict loop driven by stale local main).

Around 28 Nov the work moved to R4-Laboratories/uor-r4 and to Butterfly V4 (UORBFY04), an integer S³-carry rotor LM from antigravity (Gemini). The handoff's X-ray was honest: the S³ state forgets in ~10 tokens. claude-448 then spent $108 of Vast time training five arms on the full 737.5M-token corpus; none produced a correct reply, and Codex found two dense hand loops that violated the charter's no-matmul rule. Casey's anger peaked on 29–30 Nov ("there are no new models even listed", "TRAIN AND SERVER YOUR ALTERNATIVES") and produced the owner protocol: show the conversation, the competing explanations, and the result that would make you abandon yours; never propose another variant of a failed test.

30 Nov was the hinge: D92/D93 dropped every reader that sits outside the model; D94 relaxed §3.3 to bounded integer dot products and froze pods until Gate 0. The diagnosis of Butterfly's 0/256 named two causes — no recall training data and no addressable memory. Gate 0 then failed in an instructive way (the no-read ablation also scored 20/20: the gate measured memorisation); Gate 0b failed; a copy pointer passed 0c but copied one token and reverted. Dev-panel gains (105/128) collapsed on blind sealed panels (51, 15, 22, 7). Meanwhile the serving stack matured — bit-exact CLI↔browser parity for Butterfly V4 in the Studio — for models that could not answer, and a lossy merge left main unable to build the serving features for two days.

4–6 Dec moved toward attention (Path A, integer sparsemax in the trunk), then to count-table baselines that the V4 trunk could not beat (1.66× the D87 count reference), and to the 6 Dec goal lock: "a frontier geometric languagemodel that can run locally on a laptop … we need a working model first". On 7 Dec D97 allowed float training ("I feel like this is giving up, but sure yes lets do it"). On 8 Dec the Rust port of Casey's Hopf-MoE Python trainer found that the reference had trained on prompts only (B1), plus three train/serve mismatches (B2–B4); the same day a Qwen3.6-35B ternary conversion failed on ternary rounding, and Casey opened the clean Casey-allard/R4 repo with Google AI Studio as designer.

The thread through every failure in this period: data and objective, not geometry. The donor corpus held no told-fact dialogues (claude-446), Butterfly was never taught recall, and the Python reference never saw an assistant turn.

## Coverage
| session | pages read | method | status |
|---|---|---|---|
| session_014aP9Y949katcsLjewz4pUQ (RH review) | 1/1 | full | FULL |
| session_014aP9Y7ax7X4mA681MCxSA9 (M2 TRAIN) | 3 newest | + relay summary + PR #4136 commit body | PARTIAL |
| session_014aP9Y8746n94no1g8RUaGA (Fix main) | 3/3 | full | FULL |
| session_014aP9Y7BtXzvGr2gN4KoY7a (V2(b) 27 Nov) | 2/2 | full (incl. copied compaction summary) | FULL |
| session_014aP9Y7XQ3DitL62j72bhtp (xray) | 5 newest | + 2 compaction summaries (all user msgs) | PARTIAL, summary-complete |
| session_014aP9Y8uZa1nWShHEefxzxZ (xray fork) | 4 newest | + compaction summary (all user msgs) | PARTIAL, summary-complete |
| session_014aP9Y8gAAwVcFebM8ZbQ4p (xray cloud) | 2/2 | full | FULL |
| session_014aP9Y6MuGetVuzE1RYXKip (M2 reader) | 2 newest | + compaction summary (all user msgs) | PARTIAL, summary-complete |
| session_014aP9Y6UsDKhYz5sS8HmYcf (Run Butterfly V4) | 1 newest | + compaction summary | PARTIAL, summary-complete |
| session_014aP9Y6p77AbeobExKx3jCE (D92/Gate 0) | 3 newest | + one segment summary; arc from git REPORTs | PARTIAL |
| session_014aP9Y6M5evq9C7tkRc7wn1 (Butterfly browser) | 4 (first 26 min unread) | — | PARTIAL |
| session_014aP9YAosKnH6GsSoHw1MDj early part | 3 (15:33–16:14Z) | + compaction summary + PARITY-SPEC.md | PARTIAL, summary-complete |
- Failures: none of the list_events calls failed; long sessions (5–20 h, ≈5–20 min per 100-event page) were not paged to their start for budget reasons; compaction summaries and merged-commit evidence used instead. Raw pages: /home/user/scripts/stage2/s2-nov-dec/<session_id>/.

## Open questions for Casey
1. `train_uor_r4_gpu.py` (Hopf-MoE 380M) — who wrote it (you, or AI Studio/Gemini)? Bug B1 means any model it trained before 8 Dec saw 0 assistant turns: were earlier Hopf-MoE checkpoints (e.g. in R4 or the Studio) trained with it?
2. M2's headline still names reader A (512/512) after D92/D93; did you ever rule whether M2 should keep naming it?
3. CHARTER §3.3 vs the two dense hand loops in antigravity-7/claude-448: D94 later admitted them — was that intended as a retroactive ruling on claude-448's numbers?
4. Is the D87 donor corpus's lack of told-fact dialogues (claude-446) the reason you moved to curated/synthetic SFT data in R4?
5. claude-468's 105/128 development result vs 7–51/128 on blind panels: do you consider any M2 result in this period valid evidence of a reading mechanism?
6. The repo moved UOR-Foundation → R4-Laboratories (≈28 Nov) → back (1 Dec): what drove each move?
