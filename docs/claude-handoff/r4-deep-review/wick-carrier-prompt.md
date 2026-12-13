# Prompt for the wick Claude Code session: carrier-gradient fix check and 1,000-step A/B

Paste everything below the line into the wick session once the 1,000-step Rule 4 bake-off has finished. It reads main and changes nothing in the repo, the bake-off, or any existing run folder.

---

Please run the carrier-gradient fix check from R4 main at commit deb3435. Main now holds your bake-off commit a08514d (merged as 15f1f78) and the carrier fix (PR #1, merged as deb3435), so one checkout serves the contract re-test, the bake-off and this A/B. Start only after the 1,000-step Rule 4 bake-off has finished and the GPU is free. Your usual rules hold: if anything fails to compile, any test or check fails, or a result looks wrong, stop at once and send me the exact log lines. Do not patch any Rust or CUDA file, do not upload anything to Hugging Face, and do not change main or any other run folder.

What the carrier fix adds (all off by default; with no new flag the trainer runs the v19/P0 code unchanged, and every kernel from c641a6c and a08514d compiles to the same PTX as before):

- `--carrier-exact-bwd`: a new exact backward for the temporal mixer. The conv path enters the carrier gradient with factor 1.0 instead of 0.5 (line 1474 in the old kernel). The 0.25 on the memory read-out is kept because it is exact. The derivative is zero where the forward clamps saturate: conv ±512, mix ±512, v ±2048, k/q ±256. The ±4 clamps stay as fuses and are counted.
- `--norm-true-scale`: the two RMS-norm backwards around the mixer use 256 / rms of the norm's input (recorded in the forward) instead of about 1. Without this, factor 1.0 makes the per-block gain larger, not smaller.
- `--grad-check`: a finite-difference check of the real kernels on a 2-block chain [norm, mixer, norm, residual], in an unsaturated and a saturated setting (w_conv near its 2.0 cap), for four arms: v19, v19+norm, exact, exact+norm. It needs no data and writes nothing.
- On `--diag-every` steps the trainer now also prints `[P1 ...]` lines: forward clamp saturation per block, the w_conv gain per block (`1+sum(wc)`, and the v19 `1+0.5*sum(wc)`), the true norm scale 256/rms per block, and the ±4 fuse hits of the exact backward. These are read-only.

Steps:

1. Make a fresh checkout in a new folder, for example `/mnt/nvme2tb/claude/uor-native/runs/carrier-grad-fix`: clone `https://github.com/Casey-allard/R4.git` and check out main at `deb3435` (`git checkout deb3435`). Confirm `git rev-parse --short HEAD` prints `deb3435`. Since the bake-off code is now in the same tree, also confirm that a smoke test with no new flag still gives the v19 smoke `.uor-lut` sha256 `c4390e50…f04d2` from STATUS.md before step 3; if it differs, stop and send me both hashes. (`experiments/carrier-grad-fix/README.md` still says the branch is not for merging; that line predates Casey's go-ahead.)
2. From that checkout's `uor-r4-native` folder, read `run_carrier_ab.sh` and `../experiments/carrier-grad-fix/README.md` first so you know what each step runs. Check that the data paths in the script (`D=/mnt/nvme2tb/claude/uor-native/data/...`) and the checkpoint path (`CKPT=/mnt/nvme2tb/claude/uor-native/pair7k-out/v19_control.uor-lut`) exist on wick. If either differs, set `D`, `O` or `CKPT` as environment variables rather than editing the script. Output goes to `O=/mnt/nvme2tb/claude/uor-native/carrier-ab-out` by default; use a new, empty folder.
3. Run `bash run_carrier_ab.sh` (in tmux or nohup, as you did for pair7k). It does, in order:
   - `cargo build --release -p uor-r4-cuda-train`; stops on a build failure.
   - `--grad-check --tier 6m` into `gradcheck.log`; stops before any training unless the last line reads `RESULT: exact+norm matches finite differences on every check`. Expected: in the `exact+norm` column every slope is close to 1.00 (k and q close to 1/sqrt(64) = 0.125), with correlation at least 0.9; the `v19` column is off (about 0.5 to 0.6 unsaturated, 2 to 7 saturated in the CPU reference); and `clamp-stats kernel vs host recount: match`.
   - Resumes the v19 control checkpoint for 20 warmup steps with `--diag-every 20`, into `sat_ckpt.log`. The `[P1 step=20]` lines there are the clamp saturation, w_conv gain and true norm scales of that checkpoint (the exported file is probably the step-4,000 best-val model; say which step the log reports).
   - Three 1,000-step arms on the pair7k Gate 2E settings (tier 6m, B24 L512, lr 0.002, `--steps 20000 --stop-at-step 1000`, clip 1e30 measure-only, `--diag-every 100`, `--eval-every 250`): `A_v19` (no new flag), `B_exact` (`--carrier-exact-bwd`), `C_exact_norm` (`--carrier-exact-bwd --norm-true-scale`). About 15 minutes each going by pair7k's 0.72 s per step.
4. Check that arm A reproduces the first 1,000 steps of `pair7k/v19_control.log` closely (TRAIN loss and the `[DIAG ...] carrier grad` lines at steps 500 and 1000). Small differences from float atomics are fine; a clear difference means stop and report.
5. Send me back, as plain text with the exact lines:
   - from `gradcheck.log`: the two tables, the gain lines and the RESULT and clamp-stats lines;
   - from `sat_ckpt.log`: the `[RESUME]` line and every `[P1 step=20]` line;
   - for each arm: every `[VAL ...]` line, the `[P1 ...] w_conv carrier gain` lines at steps 100, 500 and 1000, the `[DIAG ...] carrier grad d_dcarrier` lines at steps 500 and 1000, the `[P1 ...] forward clamp saturation` line at step 1000, the `[P1 ...] true norm Jacobian scale` line at step 1000, and for B and C the fuse-hit line at step 1000;
   - wall time per arm, and `summary.log`.
6. In two or three sentences, answer: does B (factor 1.0 without the norm scale) make `1+sum(wc)` and the per-block carrier gain grow faster than A? Does C keep the per-block gain at or below about 1.05 with no element at ±4 (`>3.999:0` into the embedding)? Is C's validation at step 1000 within 0.02 of A's? Note that by step 1,000 the control's top-block w_conv is only about 0.33, so these arms will not reach the cap; the saturated regime is covered by the gradient check and the checkpoint measurement.

Do not start a longer run. Whether to run 7,000 steps with C's flags is Casey's decision after seeing these results.
