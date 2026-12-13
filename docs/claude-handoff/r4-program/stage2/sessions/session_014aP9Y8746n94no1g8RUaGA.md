# Fix main: REPORT names unknown harness command — session_014aP9Y8746n94no1g8RUaGA

- Dates: 2026-11-23 14:46Z – 15:48Z (idle result 24 Nov 23:48). 3 pages, read fully.
- Origin: Claude Code desktop on Casey's Mac, started by another session (the M2/V2(b) relay line) with a written brief; worktree `.claude/worktrees/loving-proskuriakova-962d6d`; repo UOR-Foundation/uor-r4; lab `claude`.

## Casey's asks
- No direct ask beyond the starting session's brief ("Make the `harness.documented_commands` rule pass on `main` again with the smallest honest change, in its own PR") and one chip answer: "Yes, add them" (add ORDER and REPORT to PR #4197 so the loop queue takes it).

## What was done
1. Confirmed `harnessrules::tests::the_real_repo_passes_the_ported_rules` fails on origin/main a9d8a35a: antigravity-11's REPORT (studio-lexlean-mvm-workbench) line 55 cites `uor-harness claim-wording`; rule resolved against hand-kept table `ACCEPTED` in `crates/uor-r4-harness/src/doccheck.rs`, which lacked it, though `main.rs:526` dispatches the command.
2. PR #4197 (unit claude-444): added `claim-wording` to `ACCEPTED` and `RUST_ONLY_COMMANDS` plus a test; proved red without, green with; same-lab fresh-context review; merged via loop queue 15:12Z at head a835875b.
3. The REPORT added to #4197 quoted `uor-harness claim-wording --bad-flag` in backticks, which the rule refused → main red from 15:12Z. Repair PR #4199 (unit claude-445) reworded the line; merged; named test passes on fresh main 1ccdd925.

## Results
- `harness.documented_commands` green on main at 1ccdd925 (VERIFIED-LOG in transcript).

## What failed and why
- Stated: "I had run the named test at the code head but not again after adding the REPORT." Also: "Nothing in CI stops this rule from merging red" — the harness job does not run on pushes to main nor on docs-only PRs, and `uor-harness loop queue` does not wait for it.
- Left open: `hygiene`, `check-rules` absent from the table; `claim-wording` absent from `PORTED_COMMANDS` in `ruleinventory.rs`; flaky `an_inner_gate_is_respected` (git temp-file error).
- Inferred: the uor-r4 harness (docs-scanning rules, ORDER/REPORT paperwork, loop queue) consumed whole sessions for self-inflicted breakages; this is the "harness" Casey cursed on 20 Nov.

## Mechanisms touched
Infrastructure: uor-harness rule `harness.documented_commands`, loop queue, ORDER/REPORT units (Stage 1 uor-r4-loop.md / infra.md).
