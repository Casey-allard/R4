# Scorer timer: stop re-parsing the artifact per row (session_014aP9Y8YjC7kxb7JdtV7ctC)
- Dates: 2026-11-09. Unit claude-340, dispatched by the Loopkit session (claude-339 main). Coverage: newest page (final report; includes a context-compaction summary).
## Done / results
- PR #3896 merged `add60434a`. Brief premise partly stale: under `--engine integer` the artifact was already parsed outside timers (integer tok/s unchanged: 601->602 s1; 568/639 s2, laptop load). Fixed per-row `CpuFbsForward::from_artifact` parses in CPU rank modes: `teacher_forced` wall 14,429->5,374 ms (s1), 14,435->5,292 (s2); `paired_first` 13,538->4,347, 13,533->4,249; reports byte-identical; I-c stripped hashes match. 28 tests pass; new static test pins parse sites.
- Found a red test on main (`only_the_integer_session_reads_the_ask_heads`) caused by DeepSeek's #3898; not run by required CI.
## Failures: queue refusal masked by `tail` exit code; 34 of 115 cargo tarballs missing from shared cache. Instrument crate has its own [workspace] so library PRs can break its tests unseen.
## Mechanisms: served-reply-panel scorer, CPU port (CpuFbsForward), ask heads + carry. Stage 1: uor-r4-code.md.
