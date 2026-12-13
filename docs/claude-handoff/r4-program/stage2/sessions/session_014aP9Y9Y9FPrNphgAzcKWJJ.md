# Repair the red served-reply-panel test on main (session_014aP9Y9Y9FPrNphgAzcKWJJ)
- Dates: 2026-11-09. Unit claude-341. Coverage: newest page (final report).
## Done / results: PR #3901 merged `80467ef33`; test renamed `both_engines_read_the_ask_heads` (old premise contradicted by #3898 which made the CPU port read ask heads and carry); refusal test renamed `each_engine_refuses_what_it_does_not_score`; negative checks: fails on pre-#3898 CPU crate and with readout carry off ("the fixture's 3-row carry really does change decoded tokens"). 28/28 pass. `--engine cpu` still refuses asking artifacts.
## Open: no CI runs this instrument crate; proposal card "Run one-model instrument tests in CI" left for Casey.
## Mechanisms: reply-panel scorer, ask heads, question carry. Inferred: this and claude-340 are the last units of the Opus loop before the 9 Nov stop; both are scorer plumbing, the pattern Casey named "testing for the tests".
