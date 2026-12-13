# M2: reader with no token-id key, one saved model — session_014aP9Y6MuGetVuzE1RYXKip

- Dates: 2026-11-30 00:13Z – 05:38Z. Configured claude-fable-5-2, switched by Casey to claude-opus-5-5 (/model) mid-session. Repo R4-Laboratories/uor-r4, branch claude/youthful-noyce-da47b1 (worktree `.claude/worktrees/youthful-noyce-da47b1`). Side session of the claude "top session" (local_e28ec342…).
- Coverage: last 2 pages (04:27–05:38Z) read; 00:13–04:33Z via the compaction summary at 04:33Z (which lists every user message). PARTIAL-by-paging, complete-by-summary.

## Casey's asks (verbatim)
- D92 (03:03:39Z, recorded in this session's line): "Drop the reader line" — answer to "Do you want to drop the reader line, or will you tell me what the trunk must add to a reply?"
- D93 (03:41:08Z): "Yes, all labs" (reader work dropped for every lab, incl. Codex's span reader PR 239).
- "No, keep PR 241" (04:07:50Z; PR 241 = claude-454 look-back read, a read built inside the model).
- Owner protocol quoted in summary: "Own the decision about what is broken. Before spending compute, show me the actual conversation, the competing explanations, and which result would make you abandon your preferred explanation. … If both outcomes lead you to recommend another variation of the same test, stop and explain what you still don't understand."
- "can you tell me why every single one of the butterflies failed? like can you go fucking fix them instead of just being like OOP FAILED IM OUT BRO"
- "Yes, add it" (04:19:01Z) — add told-fact recall training to both arms of the look-back run.
- "please help clean up local disk space without interrupting anything"; "cool power just went out and came back... please resume".

## What was done
1. Recorded D92 (PR 240 → 998928ae) and D93 (PR 242 → d12cdda0).
2. Diagnosed why every claude-448 Butterfly arm scored 0/256 (below).
3. Built a told-fact recall SFT slice (10,157,943 tokens; tokens sha b6a2fbce…, mask sha a543b6b3…; 1,066 rejected draws excluded against sealed panels) with `m-world-recall-corpus`; patched the claude-454 trainer (`butterfly-v4/src/main.rs`) to mix it into SFT and not cut TRAIN conversations short (host tests 20/20 → 22/22; negative gate red; CUDA clippy clean). Handed patch + hashes to the top session (did not edit its branch). Slice stored at `/mnt/plexpool/uor-r4-corpus/inputs/20261130-claude-recall-slice/`.
4. Correction: the look-back run had already launched (04:16:31Z) 2.5 min before "Yes, add it"; the agent had asked without checking live state. Cost ≈2 h discarded training + ≈2 h delay (trainer cannot resume; stage saves keep weights but not optimiser state).
5. Disk clean-up 9.8 → 14.1 GiB (17 GB of disk was swap). Power cut: Wick rebooted; slice hashes intact; top session had already restarted Gate 0 training (`c457 … butterfly-v4 gate0-train`).

## Diagnosis delivered (why every Butterfly arm got 0/256)
- Carry per quaternion: h_new = (1−g)·(u·h_prev) + g·(kq·v); 1,024 numbers per layer blended every token, "there is no addressable slot". f0 write gate ≈0.40–0.50 ⇒ content decays ≈0.6^n, gone in Q15 after ≈20 tokens; banded fa's slow classes write 0.2–0.6%/token but "carry nothing useful"; horizon probe: true vs swapped prompt indistinguishable by answer token 8–12.
- Causes: (1) fine-tune was the next 50M tokens of general chat with no told-fact recall examples; (2) the state forgets and cannot hold an exact word; (3) bands/balanced table/depth addressed neither. Evidence: "My current job is azure orchard. What is my current job?" → markdown junk from f0 and fa.
- Competing explanations, with abandon condition: A (preferred) no recall training; B state can't copy; C 10.9M parameters too small; D decoding. Abandon A if c0 + recall slice still can't answer the one-message conversation.

## Decisions
- D92/D93 as above (see DECISIONS.md rows D92, D93 — R4-Laboratories/uor-r4@a291c687 docs/integration/DECISIONS.md:296–297). D92 reason recorded: reader C answers "Your job is az" for "azure orchard" because the newline shares its one-token frame code with 26 other tokens; "each mend was another key on the same 287-way code"; and "a pass would not have changed a reply, since reader A holds 512 of 512 with the trunk taking no part."

## What failed and why
- The M2 reader line: its 512/512 headline was produced by a reader that "stands apart from the model that speaks" — the trunk took no part, so it was never a unified model (stated in milestones.json and D92). Inferred: weeks of M2 work optimised a side lookup, not the language model.
- Butterfly V4: no addressable memory + no recall training (stated).
- Process: asking the owner a question with a false premise ("hasn't started", "none extra") — stated by the agent.

## Mechanisms touched
M2 conjunction question reader (UORRDR05, readers A/C) — dropped; Butterfly V4 S³ carry; claude-454 look-back read (in-model copy of the token after the latest earlier match of the 4/3/2-token ending); recall SFT slice.

## Turning points
- 30 Nov 03:03Z "Drop the reader line" ends the M2 reader line (D92), then "Yes, all labs" (D93). Same morning the owner directive (D94) rescoped to Gate 0 (see session_014aP9Y6p77AbeobExKx3jCE).
