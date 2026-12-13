# Register the W2 code-utilization diagnostic (H_mixed next step) (session_01GE6dZ5gqdpGcGLWQgYZUiM)
- Dates: 2026-10-25 (single day). Origin claude_code_cli, uor-r4, unit claude-95 (after claude-93). Coverage: newest page only (final report); raw page00.json.
- Casey's asks: none on the page read; brief came from the coordinating session (Loopkit session).
## Done / results
- PR #3184 (claude-93) moved the item's tool into a standalone crate; PR #3186 (claude-95, `89d8cea20`) merged the W2 code-utilization diagnostic; #3179 closed. Host-only, no GPU. One checkpoint, DEV panel 14,287 rows. HF record `results/claude/w2-utilization-2026-10-25/` (sha256 d9aa6cd1...).
- Every W2 number reproduced exactly three ways before reading bands.
- QA = A1a (admission): a rule keyed on the 16-bit code would admit the target's cell on 9,064 rows vs the writer's 1,920; a fixed list of the 8 most common cells gets 5,935 ("the trained address key loses to it"); caveat: those rules pass ~4x more candidates (median 988 vs 255).
- QB = B2 (more data): code table gained only 69 rows over the last data doubling; registered projection 3,552, below W2's H_law line (~6,435). Full-TRAIN GPU run declined.
- QC = C1: a table keyed by code + previous token reaches 7,262, above the previous-token table's 6,300.
- Arm R (route-learning coverage) not run: Q1-Q3 checkpoints in neither HF store nor archive indexes.
## Decisions / reasons
- "These are count-table diagnostics, not model results." Fed three decisions not taken: whether `m1-address-key-full-vector` (#2834) goes next; change what the read encodes; Stage T's "only if H_law" gate.
## What failed and why
- The loop guard refused edits to the item's own notebook page, contradicting docs/loop/README.md (#3189). Subagents cannot write until issued a sub-order and start near context limit. A hand-typed commit sha was wrong once.
- Session insight: "The model predicts from its 16-bit code alone, so any readout of the code is capped by what that code holds." (Inferred: the learned 16-bit address code is an information bottleneck below the previous-token baseline; this is an early form of the 9 Nov finding that reads keyed on learned state never worked.)
## Mechanisms: W2 writer / address-key code (16-bit), count-table diagnostics, H_law projection, BVG-K Stage T. Stage 1: uor-r4-loop.md / uor-r4-code.md (writer, address key).
