# session_011b3GEBFVwJkQ4ohRqXe3xC — Project assessment and research synthesis

Dates: 2026-09-16 17:49 to 2026-09-17 04:02 UTC. Origin: Cowork task (desktop_app, cloud env, bound to Casey's MacBook Pro), folders /Users/casey.allard/uor-r4 and later /Users/casey.allard; model claude-fable-5-1, effort medium, auto mode; cost $153.82; context 605k/1M used. Status: completed — "repo handed to Antigravity; Claude docs persisted in claude/00–10".
Read: newest page only (46 events, 2026-09-17 03:45–04:02); earlier pages not read (context budget). Evidence: VERIFIED-LOG for what the agent says; repo artifacts not re-checked here.

## Casey's asks (newest page)
- "ok gemini cleaned out the local stuff... can you please finish the task you were working on before? the huge research and goforward plan for the project? making sure we correct errors we are currently doing... I already have antigravity running this task with huge amounts of installed agentic workflow... so if there is a way you can work with that client ... that would be great"
- "Antigravity actually returned a much better plan for the goforward that you made, so im actually going to let it run with the repo itself for awhile"
- Earlier (inferred from the agent's pushback): Casey believed the report was built from a stale checkout and that Astra's last two days of work were missing.

## What was done
1. Seven audits of uor-r4 built from a fresh GitHub clone at HEAD a5655e93 (PR #1280, 14 Sep 20:07Z; 734 remote branches, none newer). Local ~/uor-r4 was 52 commits behind (stuck at #1228); Mac shell would not start because the disk was full.
2. Read Codex "Astra" local context: ~/.codex/sessions has 937 rollouts; the master session (2026-09-12T08-56-35, 173 MB, 87 Casey turns, 834 Astra turns) ends 14 Sep 18:59Z with Astra merging PR #1279 (FAIL_INDEPENDENT_NEIGHBOR_TRANSFER 2,016/2,304); CODEX_RESUME.md in .uor-handoff/2026-09-12-codex-v7; Casey's 13 hand-off prompts in astra_user_messages.txt.
3. Independent fact-check of its own outlook doc: 43 claims confirmed with file:line (incl. recomputed 33-root hash, 9-level Hamming distance), 1 wrong, 8 imprecise (e.g. "~600 LUT gates not ~300"; "EI tie is 19/19 records that ran it, not all 46"); saved as claude/09.
4. Delivered docs/integration/review-2026-09-16/ (12 files, ~500 KB, untracked): 00 index; 01–07 audits (current-state record, code audit, results ledger, math audit, literature brief, corpus map, GitHub state); 08 outlook/roadmap critique rev. 2; 09 fact-check; 10 execution plan + agent briefing; README-FOR-AGENTS.md. Same set in the Claude Project as claude/00–10.

## Results / decisions proposed (doc 10)
- Nine agent ground rules: "no compute without a human-signed experiment card; matched non-geometric baseline on identical data or the task is discarded; templates are diagnostics; measured joules only; one evidence table and one decision log instead of a 438 KB state file; kill criteria that actually kill; a weekly human decision point".
- Decision D0: "you must write down whether 'no matmul' bans the linear map or the multiplier, because everything downstream depends on it".
- Six pre-registered cards: P1 M1 ground truth vs bitnet.cpp/llama.cpp; P4 random-phase/random-placement controls for zeta and primes; P2 exact memory as a product layer around a real small model; P3 a genuine learner inside the contract with a kill criterion at 100M learnable bits; P5 exactly-decodable VSA clean-up; P6 publication hygiene. Proposed re-sequencing of #820; retire the open-ended "proceed with the next step" mode.
- Second gating decision: "whether the near-term product is the exact-memory layer or the native predictor".
- Casey's decision: hand the repo to Antigravity (Gemini) because its plan was "much better"; agent asked that the Antigravity plan be placed alongside for adversarial review.

## Turning points (Casey's words, quoted by the agent from the Codex logs)
- "you have been working on this one step for 6 hours", "stuck on this one step for over a week", "are we trying to qualify this brand new mechanism on tests we had to develop 20 steps for before they worked?" — the agent maps these to its root cause R5.
- The 12 Sep Hamming pivot, the deep-research request and the JEPA idea "all originated from you mid-session and were adopted within the hour".

## What went wrong (stated)
- Agents running open-ended "proceed" loops without signed cards, matched baselines or kill criteria; a 438 KB state file as the source of truth; local disk full; three agents (Claude, Codex Astra, Antigravity) editing in parallel.

## Mechanisms
MECH-uor-r4-archive-20 (honesty pass), -21 (shared geometric core T11, Sep 12–14), -29 (exact memory AERM), -31 (prime/zeta codebook, P4 controls), -33 (VSA, P5), -34 (evaluation infrastructure).
