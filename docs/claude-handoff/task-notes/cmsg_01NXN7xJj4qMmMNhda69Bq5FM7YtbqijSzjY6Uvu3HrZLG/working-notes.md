# Update uor-r4 docs to match today's R4 (13 Dec 2026)

Target repo: UOR-Foundation/uor-r4 (the product repo; R4-Laboratories/uor-r4 and Casey-allard/uor-r4 are older copies).
Casey asked (13 Dec 18:09Z) for the update, then said to merge the PR himself-free ("you can just merge the PR").

Done:
- PR #4643 merged 13 Dec ~18:21Z as squash commit 2142b898 on main. Branch auto-deleted.
- New: docs/r4-line/README.md (R4 status pinned to R4 main dabab73 + wick-p0-diag bcdfcf9), r4-line-status.svg,
  thesis-errata.md (E1-E6 + additions), records/2026-12-13-deep-review/ (deep review copy, access-control finding withheld).
- Edited: README.md, docs/README.md, docs/start/where-we-are.md, ROADMAP.md, AGENTS.md, PLAN.md, docs/BRIEF.md,
  docs/labs/one-model-end-to-end/HANDOFF-BACKEND.md (superseded note), docs/SUMMARY.md.
- Not touched: CHARTER, STATE/HANDOFF/CONFORMANCE (rendered), archive/, code.
- Fresh-context reviewer found 5 issues; all fixed in 572c49d before merge.

Facts checked (13 Dec): v9 projections still bit-plane (v9.rs:661); Hopf 2I code = primitives only (Rust/TS/CUDA STE), no caller;
w_rotor no gradient in both trainers; no Cayley-Dickson in code; debug cargo test -p uor-r4-core 27/27 at dabab73;
wick: v18.1 2.160 BPB vs bigram 3.117; v19 collapsed after step 4000; EMA arm interim also collapses; contract test vs v19: tokenizer PASS, greedy 5/5 FAIL.

Open / not verified: EMA arm final result; HF uploads after the deep review; docs CI advisory step fails on two pre-existing stale mechanism figures (flock-read.svg, route-read.svg), not from this PR.
Owner decisions still open: charter vs R4 rules on merge; gates vs M1-M8; prime-router meaning; w_rotor meant to train.
