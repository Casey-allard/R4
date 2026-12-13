# V2(b): select one vector-native read (27 Nov continuation) — session_014aP9Y7BtXzvGr2gN4KoY7a

- Dates: 2026-11-27 02:26Z – 02:29Z (all earlier events carry the 02:26:33 stamp: this session is a continuation of the 15–27 Nov "V2(b)" session session_014aP9Y7552F2fcA9aiTF5Ru, whose history was copied in at a compaction/fork). 2 pages, 137 events, read fully.
- Origin: Claude Code desktop on Casey's Mac; repo UOR-Foundation/uor-r4; this session's worktree `.claude/worktrees/payload-probe-387` had been deleted, so it could not run git/gh/builds.
- Role: a relay/monitor ("parent") session for the side session "M2: TRAIN keeps the told turns' forms" (local_7dfeb465…, see session_014aP9Y7ax7X4mA681MCxSA9), which held branch `claude/corpus-trainer-443` / worktree `claude/stoic-turing-af5179` and PR UOR-Foundation/uor-r4#4136 (draft).

## Casey's asks (from the copied compaction summary, quoted there verbatim; and this session)
- Standing goal, 16 Nov: "the goal of the project is at this point a 1b param equivalent model that can be trained and served on this laptop... (well train what is left for training on wick's gpu the 4090 ...) but it all needs to be in the same math and geometry without matmul and softmax because they are expensive and our geometric methods are cheap." / "please prioritize existing engines and mechanisms, even if they are retired or failed" / "only stop and ask me if there is a question about a really large spend".
- 20 Nov (frustration, verbatim in summary): "no milestone has moved / that is the key sentence here…"; "fix all of your mistakes, stay on track and finish the fucking project / … stop making shit up / … dont get lost in mechanisms / fix your own workstyle…"; "DUDE FUCK THE HARNESS STOP LETTING IT FUCK YOU UP / go close all the fucking gaps that are in our way from actually training the model / geometric large language model - no expensive matmul or softmax"; "keep going, make it faster - use more than one thread for fucks sake"; "you have already lost the plot again…".
- Owner directive on M2 headline: "No, GPU first" (CPU-trained/CPU-scored counts are not the headline).
- Earlier user messages in this line: "Fix misses first", "Yes, TRAIN keeps them", "Fix the 256 misses", "Relation tie first", "Yes, fix misroutes"; disk clean-up ("we should have like 50gb free").
- In this stretch, the only Casey input was "Yes, move it" (move PR 4136 Auto-fix to the branch session).

## What was done, in order
1. Relayed ~12 side-session turn reports on PR 4136 to Casey (limits first, "not verified by me").
2. Repeatedly reported PR 4136 as CONFLICTING/DIRTY while the branch session reported "main had nothing new" / MERGEABLE; sent up to five notices; diagnosed stale local `main` (main moved 8a8b0cf3ba → c71b89cff → 9631cc2fd317) and Auto-fix bound to the wrong session (this one, which could not act).
3. Turned Auto-fix off here; the branch session's `set_monitor` was denied by its permission check, so Auto-fix ended on in neither session.
4. Conflict cleared after branch session merged main 9631cc2fd317 → head ea0efe107f29 (MERGEABLE, BLOCKED on 4 pending checks + review).

## Results relayed (all side-session-reported, development panels, host unless noted; "no milestone number changed" in every report)
| item | value | source commit |
|---|---|---|
| M2 harness milestone | headline.current 512 (target 256 of 512), secondary 96, fresh panel m2-fresh256 (SPENT for this reader line) | milestones.json per summary |
| row 49 | 40,704 replies: 31,996 exact, 4,100 unread; controls 512/512 unread; GPU = host 81/81 | 0d6737f1 |
| row 50 | 1,280/2,048 exact per reader, 768 unread; GPU = host 24/24 | 6739feb7 |
| row 52 whole-word grams | gains "What is my career?" (256 rows/reader); GPU = host 210/210 | feb84a87 |
| decision card | adopts reader 68cacae1 over 5aa32190 as development reader; same-lab reviewer recounted, checked no hash (review incomplete) | e998c885 |
| kin-when-level arm | rejected: loses 768 exact dev replies (12,032 vs 12,800) | 9bd3252e |
| trunk controls | tables turned 0 exact; step table alone 34/512 on m2-reply512 vs 76/512 blind same | d31e36d8 |
| wrong-reply trace | 2,786 of 3,000 wrong replies stop at the 4th id named by a held row | 99bbfe3c |
| builder pointer | would name right slot 116/450, 162/400 (s); 326/512, 302/480 (swapped) | 71b55943 |
| swapped panel reinterpreted | it is a control (0 exact = pass); candidate gives stated value 480/512; rows 121–122 had trained arms to move a count that should stay 0 | 1b563739 |
| reply-anchored pointer | TRAIN writes it on 256/256 home rows; on s no held row is read for a home reply | 315cfb73 |
| address arm | blind s 160/512 (was 28), third s 320/512 (was 150); loses 42 and 10 replies in TRAIN's wording | 5a63047f |
| job replies on blind s | find held row then miss value; anchor ids absent in 211/256 prompts | 03d04905 |
| seed 2 | order-free reader keeps 512 on m2-reply512, loses 2 each on blind same/s/stated | 345ce80c |

## Decisions and reasons
- Swapped panel is a control: "the statements exchange values and the references are kept, so 0 exact is the pass." Six notebook rows (119–124) had treated that zero as a fault.
- Kin-when-level rejected because "'based in' has no kin".

## What failed and why
- PR 4136 conflict loop: stated cause, merges against a stale local `main` while `main` kept moving; plus Auto-fix bound to a session with no worktree. Inferred: multi-session orchestration overhead consumed many turns with no model progress.
- Notebook rows 118 and 119–124 had to be corrected (trace read one step early; misread control panel). Inferred: development-panel bookkeeping errors repeatedly produced false findings.

## Mechanisms touched
M2 "reader" (Asked / told-turn frames `route::Frames`, held rows, kin tables, reply-anchored pointers, address arm) in `crates/uor-r4-discrete` — see Stage 1 uor-r4-code.md / uor-r4-loop.md for MECH ids of the discrete reader line.

## Turning points
- 20 Nov frustration quotes above ("no milestone has moved", "dont get lost in mechanisms", "you have already lost the plot again") mark the period's dominant tension: weeks of development-panel counts with no milestone movement.
