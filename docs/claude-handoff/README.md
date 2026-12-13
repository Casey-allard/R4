# Handoff: R4 work as of Sun 13 Dec 2026, 4:15 PM ET

Start here. Each line points to the file that holds the detail. Every path below is relative to this folder, `docs/claude-handoff/` in Casey-allard/R4. These are the notes of the Claude Duet sessions (copied from their shared project folder on 13 Dec 2026); thread notes are working notes, so check a claim against the code or logs before acting on it. Inside the notes, a path `/mnt/project-files/<x>` means `docs/claude-handoff/<x>` here, and `/mnt/project-files/.task-notes/` means `task-notes/`; `uploads/` (Casey's own uploaded files) was not copied.

## Where things stand
- **r4 (Casey-allard/r4) main = deb3435, plus the commits that added this folder and the README fix.** Holds wick-p0-diag (v19 trainer, P0 diagnostics, logs, STATUS.md), the Rule 4 bake-off code (`--weight-code ternary|e8|hopf`, run_bakeoff.sh) and carrier-grad-fix (flags `--carrier-exact-bwd`, `--norm-true-scale`, `--grad-check`, all default off). 27/27 Rust tests pass; v8 Studio/trainer parity matches over 48 tokens; WO-04 contract check passes 5/5 on the v19 control checkpoint.
- **Detail, newest first:** `r4-deep-review/REVIEW.md` (Update 6 is current). Carrier-gradient cause and fix: `r4-deep-review/carrier-grad.md`.
- **Wick prompt ready to paste:** `r4-deep-review/wick-carrier-prompt.md`. Checks out deb3435, verifies the v19 smoke-test hash first, then 2-block grad check, ±512 clamp saturation counts, 1,000-step A/B, w_conv and per-block gain curves.

## Waiting on GPU (wick, 4090)
1. Byte-identical v19 baseline hash on deb3435.
2. 2-block CUDA finite-difference gradient check.
3. 1,000-step A/B of the carrier fix.
4. 3-arm Rule 4 bake-off (ternary vs E8 vs Hopf), 1,000 steps. 20-step check: weight error Hopf 0.102, E8 0.120, ternary 0.249.

## Remaining gaps, in order
1. No full training run in Hopf code yet.
2. v8/v19 collapse (carrier gradient into ±4 clamp, then router). Fix is on main behind flags; GPU must confirm.
3. Speed (v9 below target), context and vocabulary unchanged.
4. Cl(0,6) table is still not a group.

## Small open items
- Done: the carrier-fix README on main (`experiments/carrier-grad-fix/README.md`) now records the merge (commit 510e77e) instead of "not for merging".

## Standing calls from Casey
- Merge PRs on r4 and uor-r4 without asking him to review ("I hate checking merge requests").
- R4 weights are not ternary; use Hopf LUT / UORL terms. Judge R4 on its own terms, not transformer norms.
- AI Studio (Gemini) leads the r4 repo; a Claude Code session on Casey's M1 runs wick over ssh.

## Other pages and notes
- Thesis: https://claude.ai/artifact/YJMPZdL1eoT4TsGfr5XmqK (notes `r4-program/`; errata in uor-r4 `docs/r4-line/thesis-errata.md`).
- End-to-end plan: https://claude.ai/artifact/DdeFS6XsL3WrbKdWJDFQvg (notes `r4-plan/`, work orders `r4-plan/orders/`).
- uor-r4 status page: UOR-Foundation/uor-r4 `docs/r4-line/README.md` (PR #4643). Pinned to older R4 commits; needs a refresh to deb3435.
- Studio review: `r4-studio-review/REPORT.md` (disputed by Casey, partly corrected).
- Thread notes: `task-notes/<thread id>/working-notes.md` (the `.task-notes` folder, renamed so it isn't hidden). The deep-review thread is `task-notes/cmsg_01NXN7xJj4qMmMNhda69Bq5FRxXsMSvgja5vSQENehyRBh/`.
- Prompt for the Opus session on wick that takes over: `PROMPT-wick-opus.md`.
