# session_01PdcSiFvTiMNDJwKCdy9feD — UOR-R4 project evaluation

Dates: 2026-09-24 19:33 to 2026-09-25 02:08 UTC. Origin: Cowork task, folder /Users/casey.allard/uor-r4; model claude-opus-5-5, effort xhigh, auto mode, memory enabled; cost $51.44. Status BLOCKED (need_input). Artifacts: "UOR-R4 Stuck-Point Review" (claude.ai artifact, 24 Sep 20:53) and "UOR-R4 Lab Plan" (25 Sep 02:08). Project docs saved as claude/13-… with four research reports and a red-team of the draft.
Read: newest page only (68 events; raw page 1.2 MB, mostly tool output); earlier pages not read. Evidence: VERIFIED-LOG.

## Casey's asks
Not on the page read beyond an agent-message relay; from the agent's reply Casey asked about Remote Desktop Commander, Google's "big workflow system", and said Astra (GPT-6) is best at the math. Pending decisions (post_turn_summary): "(1) create agent GitHub identity? (2) paid plans + ceiling? (3) allow cloud GPUs if M1 slow? (4) which standing jobs (nightly report / weekly digest / lit watch)?" plus an HF connector fix.

## What was done / results
- Found that "Astra has already acted on the review. It adopted it as decision D8, added Rust autodiff (Candle with Metal) and closed Rung 0 today in #1387 and #1388. #1017 now reproduces in Rust, and the n-gram-plus-cache baseline scores 2.392 nats/token against #1017's 1.574." (#1017 = the R4-block float transformer, the parked teacher.)
- Agent claims: Antigravity Teamwork (announced 27 Aug) runs on Gemini; FrontierMath Tier 4 Astra 97.6% vs best usable Google model 36.6% (DOC-CLAIM, external, not verified here); 116 of 169 model turns in one Codex log ran on gpt-6-astra; default config is GPT-6 Sol.
- Main recommendation: "don't add more coders to the critical path. The limits are the single M1 GPU, the math step Astra does best, and an evaluator that nothing protects." Proposals: separate GitHub identity for agents and file-ownership rules on the evaluator ("Every agent currently pushes with your personal token, so nothing is actually protected"); a GPU job runner outside agents' control that re-scores every result; one lead and one plan writer (".kimi-code/TEAM.md makes DeepSeek a second 'lead'"); backups/token hygiene; cost $100–1,600/month by tier.

## What went wrong (stated)
Unprotected evaluator (agents can edit the scorer), shared personal token, two "leads", single M1 GPU bottleneck.

## Mechanisms
MECH-uor-r4-archive-22 (D8 reference ladder with Rust/Candle autodiff), MECH-knowledge-bases-07 (#1017 R4-block float transformer), MECH-uor-r4-archive-34.
