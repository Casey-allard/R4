# M2: TRAIN keeps the told turns' forms — session_014aP9Y7ax7X4mA681MCxSA9

- Dates: 2026-11-21 – 2026-12-02 (last activity 29 Nov 02:37Z; idle results to 2 Dec). Claude Code desktop on Casey's Mac; side session started by the V2(b) top session; repo UOR-Foundation/uor-r4 then R4-Laboratories/uor-r4 (PRs #199, #200 there); worktree `claude/stoic-turing-af5179`, branch `claude/corpus-trainer-443`, PR UOR-Foundation/uor-r4#4136 (units claude-443, claude-446, claude-447).
- Coverage: PARTIAL. Session pages read: newest 3 (29 Nov 02:14Z – 2 Dec 03:09Z). The 21–28 Nov body is reconstructed from (a) the V2(b) relay session's compaction summary and relays (session_014aP9Y7BtXzvGr2gN4KoY7a), which quote this session's turn reports, and (b) the squash commit of PR #4136 (UOR-Foundation/uor-r4@340ad6f9e, merged 1 Dec 20:33Z), whose body lists 204 sub-commits, each naming the owner's chip answer that triggered it. Evidence class: VERIFIED-LOG (commits) + relay.

## Casey's asks (verbatim)
- From the PR #4136 commit messages (owner chip answers: 95 quotations, 28 distinct "Trace …" answers among them): "Trace the unread", "Mend the frames", "ok proceed with your recommendation", "Start it here", "Yes, look", "Try another source", "Yes, do that", "Tail by address", "GPU tables first", "Build that arm", "Train that arm", "Train wider limits", "Work on s panels", "Write decision card", "Test the rank", "Test tie order", "Trace the 813", "Trace lost prompts", "Trace blind s", "Trace home rows", "Trace the right slot", …
- From the relay summary: "Build home panel", "Trace home kin", "Whole-word grams"; owner directive "No, GPU first".
- 29 Nov 02:36Z: "CAN YOU PLEASE WIND THIS SESSION THE FUCK DOWN ALREADY?"

## What was done
1. claude-443 (m2-train-grounded-replies): the M2 "reader" — told-turn frames, kin tables, held rows, reply-anchored pointers, address arm — measured on development panels (m2-reply512, s / swapped / untold / blind panels), host and wick GPU; notebook rows to ≈132; decision card adopting reader 68cacae1. Final squash title: "corpus-train, the integer block trainer on any pinned corpus at 4,096 rows".
2. Third panel "by another hand" for "an honest number on the current rules, then stop mending by hand".
3. claude-446: ORDER for a learned read of the told statement; closed at step 1 (below).
4. claude-447: ORDER for "the reader keyed by the trunk" (M2's unified-model item, G1 "a reader with no token-id key"); inventory, host arms, tail-by-address, GPU tables; instrument faults (token header 64 B read as 32 B, twice) recorded.
5. On R4-Laboratories: PR #199 (two red test guards) and PR #200 (`discrete.yml` workflow: `cargo test --locked -p uor-r4-discrete` on PRs touching the crate; 635 passed, 0 failed, 1 ignored; advisory, not required); merged cf5bab0ac 29 Nov.

## Results (numbers from relays; development panels unless noted; "no milestone number changed")
- See the table in session_014aP9Y7BtXzvGr2gN4KoY7a.md (rows 49–52, 118–132; address arm blind s 28 → 160/512 at a loss of 42 and 10 TRAIN-wording replies; 2,786/3,000 wrong replies stop at the 4th id; kin-when-level arm −768 replies).
- M2 harness headline stood at 512/512 (target 256) on reader A — "The trunk takes no part in the read, so this is not yet one unified model" (milestones.json, quoted in session_014aP9Y7XQ3DitL62j72bhtp).

## Decisions and reasons
- claude-446 closed on "Yes, do that": "the source the ORDER named cannot teach the read, D87 being assistant-task data in which none of sixty replies read in the slice and none of sixty read across the whole stream asks about something a person told of themselves; the premise was mine and wrong, D87 recommended as teacher before I looked at what it holds; the ORDER's cancel test tested nothing" (PR #4136 commit body).
- Hand-mending stopped after the third panel (owner: "ok proceed with your recommendation").

## What failed and why
- The reader line produced counts only on panels it was tuned against; the trunk took no part; the line was dropped on 30 Nov (D92/D93).
- The donor corpus D87 contains no told-fact recall dialogues (stated), so no learned read could be trained from it — the same gap later found for Butterfly V4 (no recall training) and, on 8 Dec, B1 in Casey's Python trainer (assistant turns never read).
- Inferred: a long chain of one-word "Trace …" chips (28 distinct) shows the work devolving into tracing individual panel misses — the "lost in mechanisms" pattern Casey named on 20 Nov.

## Mechanisms touched
M2 conjunction reader (frames, kin tables, held rows, pointers, address arm; UORRDR05), corpus-train integer block trainer, discrete crate CI.

## Turning point
- "CAN YOU PLEASE WIND THIS SESSION THE FUCK DOWN ALREADY?" (29 Nov 02:36Z).
