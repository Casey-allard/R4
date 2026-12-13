# Stage 2 period summary — s2-aug-sep-cowork (19 Aug – 28 Sep 2026)

Sources: 22 Cowork "UOR-R4 autonomous implementation"/"Roadmap issue implementation" tasks (19–22 Aug), 4 Cowork tasks 16–25 Sep, desktop cloud session 25–28 Sep. Per-session files: stage2/sessions/session_<id>.md. All evidence below is VERIFIED-LOG (agent statements in transcripts) unless marked; PR/commit ids are as reported by the agents, not re-checked against git here.

## Dated events
| Date (UTC) | Event | Source | Class |
|---|---|---|---|
| 08-19 | v0.1 engineering epics closed (#655 serving, #741 release, #811); #820 "R4 Intelligence programme" (F0 + S0–S7) becomes live epic | 01AiFsqu memory | LOG |
| 08-19 | #829: canonical plan docs/r4_intelligence_completion_plan.md + issue forms, PR #860 d1d1f735 | 01AiFsqu | LOG |
| 08-20 | #830: conformance register scope/reachability/EmpiricalStatus; records earlier S1 route-fit instrument "FAIL — instrument vacuous"; PR #861 bc5a2a92 | 01QJH68w | LOG |
| 08-20 | #831: ADR-0001 one normative R4G1 scorer (two non-equivalent scorers found; Cayley–Dickson term only in R4G1Runtime); PR #862 1c377df7 | 01Vcu5hj | LOG |
| 08-20 | #832 merged; Casey isolates uor-matmul WIP on fork + day-branch explore-matmul-fixed-a ("I want to prove it works first") | 01CzwF9P | LOG |
| 08-20 | arrayref yank fixed by vendoring, PR #870 0cc3d05d | 01K8xhsc | LOG |
| 08-20 | S0 PROMOTE, PR #871 43b7b9e9 | 01F1Ahmw | LOG |
| 08-20 | #835 prompt-state spec, PR #872 8785aedd | 01UTcbpK | LOG |
| 08-21 | #836 segment (Ψ) lane REVISE/dormant: ceiling +17.5‰ (CI ≤19.0‰) < 20‰ floor; run not launched | 01JNGVP6 | LOG |
| 08-21 | #886 deployed segment lane 1/10 vs 6/10 bar (reference 10/10): lowering-fidelity gap, PR #889 | 01N5x99j | LOG |
| 08-21 | Casey asks for decisions as choices; #834 unparked | 01Xe9ZZ1 | LOG |
| 08-21 | S1/S2 REVISE mirrored, redesign RFC approved (25‰ opening bar), PRs #895/#896 | 01J2R2qs | LOG |
| 08-21 | Q1 teacher labels capped at 128 tokens; D1 backed-off mix SELECT +30.6‰ [28.6,32.5]; D2 REVISE; RF-30 selective prediction; PRs #898–#901 | 01QR1VwE | LOG |
| 08-21 | Casey: "always post the questions to me instead of quietly burying it in your hour+ responses"; #897 phase-0 PR #902 | 01PHLz6s | LOG |
| 08-21 | Skip-mix lowering 41/87 → root cause re-rank-only → candidate injection 58/87, PR #907 e478110d | 01R6gqsn | LOG |
| 08-22 | #908 deployed +28.45‰ [25.57,31.32] on 72,130 positions; Casey PROMOTE; RF-31 activated PR #911 eee8f235; S1 closed | 01VZ3jnC | LOG |
| 08-22 | #840 free-running: skip-mix helps teacher-forced (304→348‰) but regresses free-running (cycling 710→1000‰); GENERATION-NOT-ESTABLISHED, PR #912 | 018jYv6Q | LOG |
| 08-22 | #842: 59/100 failures single-step-at-0, state-starvation 0; "the limiter is the representation"; PR #913 | 01DBLnc6 | LOG |
| 08-22 | S3 LIMIT; S4 AMEND+PROCEED, PR #915 | 019B57oG | LOG |
| 08-22 | #844 compositional benchmark + RF-32, PRs #916–#919 | 01MkGBV2 | LOG |
| 08-22 | #843 LIMITED (12/20 cells separate; greedy-solvable families), PR #925 f1938377; Antigravity brain index deleted | 01WEJwcN | LOG |
| 08-22 | #845 W(3,3) geometry: NO GEOMETRIC ADVANTAGE (12–37% more work than goal-distance beam; equals its own randomized controls), PRs #926–#929 | 01Kt3WVm | LOG |
| 09-12..14 | (from logs read 09-17) Codex "Astra" master session; Hamming pivot; PR #1279 FAIL_INDEPENDENT_NEIGHBOR_TRANSFER 2,016/2,304; PR #1280 = HEAD a5655e93 | 011b3GEB | LOG (second-hand) |
| 09-16/17 | Seven audits + fact-check + execution plan docs/integration/review-2026-09-16 (D0 "what does no-matmul ban", P1–P6 cards); Casey hands repo to Antigravity | 011b3GEB | LOG |
| 09-18..23 | DeepSeek/OpenCode/Kimi added to harness (not read) | 01Rcdpt4, 01HyHbCf | tsv |
| 09-24/25 | Stuck-Point Review + Lab Plan; Astra adopted review as D8, Rust/Candle autodiff, #1017 reproduces in Rust; n-gram+cache 2.392 vs #1017 1.574 nats/token | 01PdcSiF | LOG |
| 09-25..28 | Desktop "Geometric language model review" ($731, max effort): cycles c3/c4 data pushed to orphan branch transfer/cloud-data-20260928 a17696f6; WikiText-2 source unrecorded | 018jzJYg | LOG |

## Narrative (≤500 words)
The period opens with uor-r4's v0.1 engineering closed and a new governed research programme (#820, stages S0–S7 plus a Lean track F0). Casey ran one pasted prompt per Cowork task: an autonomous owner that picks the next issue from GitHub's native dependency graph, enforces the deployed invariants (multiplication-free, no float/division in the hot path, allocation-free, deterministic bytes), and refuses long runs whose reachable ceiling is below the target. In four days (19–22 Aug) roughly 60 PRs merged through a protected merge queue. S0 tidied governance (one normative scorer, conformance scopes, UNAVAILABLE ≠ PASS). S1 then tested whether any prompt-conditioned lane could raise teacher-forced next-token accuracy by 20‰. The segment lane failed at its ceiling; the deployed lowering lost almost all of its reference effect (10/10 → 1/10). A redesign RFC and the D1 "backed-off mix" produced the first arm over the bar, lowered as the skip-mix lane; its own fidelity gap (41/87) was traced to a re-rank-only design and fixed by candidate injection (58/87). Deployed it gave +28.45‰ and was promoted as RF-31.

The turn is S3. The same promoted lane made free-running generation worse, and 59% of failures happened at the first generated token even with the teacher prefix. The agents concluded, twice and in writing, that "the limiter is the representation, not more data, decoding, or missing state." S4 then measured planning: the benchmark was partly greedy-solvable (LIMITED), and the W(3,3)/GQ(3,3) geometric mapping showed no advantage over plain goal-distance search, landing on its own randomized controls. In under a week the governance machine had certified that the T1 table bundle predicts better teacher-forced but cannot generate, and that one flagship geometric routing quantization does not help.

Casey's interventions mark the human side: protecting the published uor-matmul until proven; demanding decisions as multiple-choice rather than buried in hour-long replies. By mid-September work had moved to Codex "Astra" (GPT-6) and Antigravity; Casey's own quoted words ("stuck on this one step for over a week", "are we trying to qualify this brand new mechanism on tests we had to develop 20 steps for") show frustration with qualification loops. The 16–17 Sep Claude audit proposed signed experiment cards, matched non-geometric baselines, measured joules and a written definition of "no matmul" (D0); Casey preferred Antigravity's plan and handed it the repo. The 24–25 Sep review found the evaluator unprotected (all agents push with Casey's token) and recommended one lead, not more coders. The month ends with a $731 max-effort cloud review whose data had to be rescued to an orphan branch with provenance gaps.

## Where it went wrong (this period)
1. Teacher-forced metric optimised while free-running generation regressed (#840/#842); 20‰ gates were all teacher-forced.
2. Re-rank-only lanes bounded by the base candidate list (top-8; 45/45 answers outside it) — segment lane and first skip-mix.
3. Reference-to-deployed lowering loses most of the effect (10/10 → 1/10; +56.2‰ off-serving → +28.45‰ deployed).
4. W(3,3) geometry falsified against matched controls (#845); benchmark degeneracy (#843).
5. Process: autonomous agents ran from stale memory; GitHub closing-keyword negation bug twice; gate script masked clippy errors with `| tail`; unprotected evaluator and shared token; three agents editing one repo; provenance not recorded (WikiText-2 source, registry commit).

## Coverage
- Read fully: session_01YL491ouDiGHTMk1Z6LmRK1 (single page). Not achieved: 3–4 August tasks read fully — only the newest page of each was read (context budget).
- Partly (newest page, ~35–70 events, final report + Casey's messages on that page): the other 21 August tasks; 011b3GEB, 01PdcSiF, 018jzJYg.
- Not read: 01Rcdpt4tQ7mHXtnWjuJJM8S, 01HyHbCfcMkc4Xjnb1zUjnya (metadata from sessions.tsv only).
- No list_events failures; Cowork tasks were readable.

## Open questions for Casey
1. D0: does "no matmul" ban the linear map or the multiplier? Was it ever written in DECISIONS.md?
2. After #840/#842 ("the limiter is the representation"), was the T1/R4G1 table bundle formally retired as the language path, and is that what led to the September T9/T11 native-geometric work?
3. Was #846 (S4 certification) ever run, and did F0 (#859 Lean M0) start?
4. What did Antigravity's plan say, and was it reviewed side-by-side as the 17 Sep session asked?
5. What was the 25–28 Sep "Geometric language model review" asked to do, and what did cycles c1–c4 / D1 models conclude?
6. Did the uor-matmul fixed-weight GEMV work (fork branch issue-37) ever get upstreamed?
