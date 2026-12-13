# Bench feed keeps its checkout on origin/main (session_01UmC32GnLUaPSpPaFtFWAur)
- Dates: 2026-10-25. Origin claude_code_cli, uor-r4, unit claude-111. Coverage: newest page only (final report).
- Casey's asks: none on page read (brief from coordinator).
## Done / results
- PR #3236 merged `d5453ca30`: each `--every` cycle of `loop board --bench` moves its detached checkout to origin/main only if HEAD detached, tree clean, no op in progress, all commits on origin/main; otherwise a red `bench checkout` row first in STATE.md. 6 new host tests (real cycles in temp repos with GIT_* removed), 19 in suite; 4 negative set-asides; `loop gates --full` 11 GREEN; two review rounds APPROVE.
- Open: running feed (pid 49525) uses the old installed binary; main red on non-required "harness rules and tests" after #3231 (antigravity-79) prep sheet lacked verdict/Stop/TEST FITNESS lines.
## Failures: loop guard refuses writes outside worktree (no shared note); `loop close --session` skipped to avoid overwriting claude-110's PICKUP.md.
## Mechanisms: harness/loop infrastructure (bench, STATE.md board). Stage 1: uor-r4-loop.md (MECH loop/harness). Inferred: an example of the infrastructure-heavy unit mix Casey later called "testing for the tests".
