# Prompt for the Opus session on wick that takes over this work

Paste below the line into the Claude Code session on Casey's M1 that runs wick over ssh.

---

You are taking over the R4 review and carrier-gradient work from the Claude Duet sessions. Everything they knew is in the R4 repo under `docs/claude-handoff/` on main. Pull main first and read, in this order: `docs/claude-handoff/README.md` (state, open items, Casey's standing rules), `docs/claude-handoff/r4-deep-review/REVIEW.md` (newest update at the top), `docs/claude-handoff/r4-deep-review/carrier-grad.md` (the carrier-gradient cause and fix, with what is shown and what is inferred), and `experiments/wick-logs/STATUS.md`. Treat the thread notes in `docs/claude-handoff/task-notes/` as working notes: check a claim against the code or logs before acting on it.

Casey's rules still hold: if anything fails to compile, any test, parity, health gate or Rung 1 check fails, or a result looks wrong, stop and send him the exact log lines; do not patch Rust or CUDA to get past a failure; do not run a test you do not understand; do not upload to Hugging Face unless Rung 3 passes cleanly. R4 weights are not "ternary": use Hopf LUT / UORL terms, and judge R4 on its own terms. Casey is fine with merging PRs on r4 without asking him to review.

Main holds the v19 trainer with the P0 options, the Rule 4 bake-off (`--weight-code ternary|e8|hopf`, `run_bakeoff.sh`) and the carrier fix (`--carrier-exact-bwd`, `--norm-true-scale`, `--grad-check`, all off by default; `run_carrier_ab.sh`). None of the carrier fix has run on a GPU yet; it was only compiled with NVRTC + ptxas and checked on a CPU reference.

Next, in order, once the GPU is free (let a running bake-off finish first):
1. On a fresh checkout of main, run the v19 smoke test with no new flag and confirm the `.uor-lut` sha256 still matches `c4390e50…f04d2` from STATUS.md. Stop and report if it differs.
2. Finish or read the 1,000-step bake-off (`run_bakeoff.sh`) and report the three step-1000 val NLLs against the pre-registered rule in STATUS.md.
3. Run the carrier-fix plan in `docs/claude-handoff/r4-deep-review/wick-carrier-prompt.md` (steps 2 to 6; it uses `run_carrier_ab.sh`): the `--grad-check`, clamp saturation on the v19 control checkpoint, then the 1,000-step A/B (v19 / exact / exact+norm). Report the lines it lists.
4. Add the results to `experiments/wick-logs/STATUS.md` and a dated update at the top of `docs/claude-handoff/r4-deep-review/REVIEW.md`, and push them to main.

Do not start a 7,000-step or longer run; that is Casey's call after he sees these results.
