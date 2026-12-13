# UOR-R4 reentry and starling/murmuration mechanism — session_013YBEjQ6ujLVeFYFRtVSsW7
- Dates: 2026-10-18 02:23Z → 10-19 12:51Z. Origin: claude_code_cli, uor-r4 main (head 232b67a6, dirty), opus-5-5 high; context 684k/1M. post_turn_summary: "A8 dose record merged; checking archived checkpoints for moved targets".
- Coverage: transcript NOT READ; decision record quotes this session verbatim.
## Casey's words (D37, 18 Oct ~02:35Z "in Claude's session", DECISIONS-2026-10-19.md:1742)
- "I'm revising D32: scalar float is allowed in offline training only. Ask Kimi to record a new D-entry with the exact scope."
- Why the bans exist: "my goal with all of these bans is to ban expensive operations and to always optimize for what is best for the project goal... fast local ai that can train fast and run fast and reach almost frontier level capability, we should be able to do it with this geometric method, especially as far along as we are... we have so many mechanisms, at this point we just need to stitch the right ones together".
- D37 keeps D23/D25 (no softmax/softplus/sigmoid/tanh/GELU; no dense GEMM, no wrapper laundering), D24 GPU-only, D27 Rust-first, D28 no transformer comparisons.
## Work (repo, 19 Oct): A8 address-cells learning-dose line — #2764 consumer verifier, #2767 dose record (Relation arm Q1 diagnostic stop; FrozenZero complete), #2770–#2783 verifier hardening and admission-preserving A8 controller (64/64 PASS). VERIFIED (git log); attribution to this window INFERRED.
## Turning point
- Casey reframes every ban as a cost rule ("ban expensive operations"), not a purity rule, and reverses the float-learning ban one week after D25/D32 — the first explicit retreat from the 12–13 Oct tightening.
## Mechanisms: starling/murmuration read (#2355 murmuration S1/S2/M2; #2378 discrete murmuration on D32 carrier), A8 address cells.
