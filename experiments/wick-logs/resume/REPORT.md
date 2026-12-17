# Part 2: v10 resume, save points, tok/s fix and the shared gate library

Written 17 Dec 2026, under Studio's ruling on PR 26 ("Part 2 first, zero math/kernel changes").
- No CUDA kernel, quantizer or file-layout change.
- The gate run is `part2gates.sh` at the PR head; its log is in `logs/`.

## Failures and surprises first

1. **V11-F (`e-f10k`) cannot write prose: its prose val NLL is 7.2858** (uniform is 8.318).
   - This matters for the Two-Stage plan, which starts from `e-f10k`.
   - V11-F's training stream carried loss on about 2.5% of positions, all of them recall targets, and its recorded val NLL of 2.3175 counts recall targets only.
   - On the 90/10 file's val tail (clean_direct prose), its step-0 val NLL is 7.2858.
   - **This is not a resume error.** The same resume path reproduces V11-F's 2.3175 on its own data, and gives the prose-trained arm M exactly its recorded 2.7599 and its parity `0x2cbea92b4c576b26` on these 90/10 val tokens.
   - In R4, 250 steps of Two-Stage's schedule (`--steps 5000`) bring it to 4.7115.
   - **Consequence:** the approved Two-Stage prose bar (≤ 2.765 at 5,000 steps) means teaching a non-prose model prose from near-uniform, not keeping its prose. Studio may want to rule on that before the run.
2. **39.7% of V11-F's expert groups do not survive a decode → re-quantize round trip** (1,757,371 of 4,423,680).
   - The E8 group quantizer sets G from a projection gain, so re-quantizing a decoded `r1 + r2/2` block gives a different gain.
   - A resume that set the shadows to the decoded weights and quantized at start, as a fresh run does, would change 40% of the expert groups and miss the parity bar. Planted defect `requant` shows exactly this: parity `0x0f26d85e720dbf1c`, step-0 val 2.3114 instead of 2.3175.
   - So the resume uploads the file's planes as the live planes.
   - **The cost:** the first optimizer update to a row moves its groups onto Q(shadow), which for these groups is a step larger than the update itself. After 250 steps of R4, 30,206 groups still hold the file's planes; every other group has been re-quantized from its shadow. The old v8 resume had the same property, because float shadow precision is not in the file.
3. **A rare refusal remains.** On a resume, the export's overflow count also covers rows that still hold the file's planes. If re-quantizing such a row's decoded weights pushed raw G above 32767, the export would refuse with a message saying so, rather than write the file. It did not happen in any gate. A real fix needs a per-group overflow flag from the kernel, so it is left for B1, which changes kernels anyway.
4. **The e8v10 trainer is not run-to-run deterministic.** Two identical 20-step smokes differ in 430,755 bytes, because the backward sums with atomics. So "a run with save points equals one without" cannot be shown by comparing files. It is shown by construction instead, with three deterministic checks:
   - the export writes only scratch buffers (the reviewer confirmed the kernel's `init_only=1` path);
   - the save file and the final file of the same step are byte-identical;
   - a 0-step resume of a save file reproduces its parity.

## What changed

- **`--resume FILE.uor-lut` for modes 7–10 with `--weight-code e8v10`.** It keeps every learned weight, memory weights included (`to_v11c` is skipped).
  - Refused when the file records another mem mode, records none, or names another tokenizer sha256.
  - The shapes are checked against the fresh init of the same mode.
  - Starting state: float shadows from the integer weights; AdamW moments at 0; the LR schedule restarts over the new `--steps`; the router EMA starts fresh. All of this is stated in the `[RESUME]` log line.
- **`--save-every K` and `--save-at a,b,c`** write a full v10 file `OUT.stepN.uor-lut`, with GPU == CPU == disk parity.
  - Each save step must be a multiple of `--eval-every` (so the file carries that step's val pass) and no later than the last step the run completes.
- **Every v10 export, final or save point, goes through `export_v10`.**
  - It re-quantizes the shadows into scratch planes to count overflows.
  - It writes the live planes, after checking each group against Q(shadow) or, on a resume, the file's group (the `[V10-PLANES]` line).
  - A fresh run therefore writes the same planes as the old in-place re-quantization. S2 shows 0 stray groups, and the 13 legacy smokes are unchanged.
- **`[DONE TRAIN]`** reports completed steps, and tokens and tok/s over them. R4: 250 steps, 12,960 tok/s, where the old line would have shown 20× that.
- **`experiments/wick-logs/gates/lib.sh` and `selftest.sh`.** One library of the checks this week's scripts wrote ad hoc. Every check runs on a known-good input and on planted-bad inputs; the self-test lists the cases.
  - smoke G0 rule;
  - the 13 legacy smokes;
  - NaN watch;
  - parity;
  - fuses;
  - v10 weight equality outside the manifest;
  - WO-04 contract and its two planted defects;
  - probes.

## Gates (`part2gates.sh`, final head)

Run 17 Dec, 21:20–21:28 UTC, head `a76ebe8`, trainer `67dcc387809183f9`. Log: `logs/part2-a76ebe8.out`. Result: **PART2_GATES_PASS**.

| Gate | Result |
|---|---|
| P0 | Clean worktree at head; trainer, probes and contract-ref built; gate self-test 41 of 41 cases as expected, every planted-bad case included |
| S1 | 13 of 13 legacy smokes (plain … v11f) produce main's reference files byte for byte |
| S2 | Fresh e8v10 smoke: all 368,640 groups equal Q(shadow), 0 stray; GPU == CPU == disk |
| R1 | 0-step resume of `e-f10k`: parity `0xbee16f5a6dd04a4d`, step-0 val NLL 2.3175, every byte outside the manifest equal to the file; WO-04 12/12, 0 skipped; `trainer_commit` = head |
| R2 | Refused: `--mem-mode v11e` on the mode-10 file; another tokenizer |
| R2 | Planted `reinit` (resume runs `to_v11c`): caught, parity `0xec0095e11b153604`, step-0 val 6.3907 |
| R2 | Planted `requant` (quantize the decoded experts at start): caught, parity `0x0f26d85e720dbf1c`, step-0 val 2.3114 |
| R3 | Smoke with `--save-at 10` of 20: both files pass parity with 0 stray; a 0-step resume of the step-10 file reproduces its parity `0xf44bb5bf2d0a2044` and weights; refused: `--save-at 15` (off the eval grid) and `--save-at 20` with `--stop-at-step 10`; `--save-every 10 --stop-at-step 10` writes exactly the step-10 save and the final file |
| R4 | Real-shape resume of `e-f10k`, 6 × 2048, mode 10, 90/10 data, `--steps 5000 --stop-at-step 250 --save-at 250`. No NaN. `DONE TRAIN` reports 250 steps at 12,960 tok/s. Val NLL 7.2858 → 4.7117. The step-250 save equals the final file; 0 stray (4,393,474 groups re-quantized, 30,206 still the file's); WO-04 12/12; a 0-step resume of it reproduces parity `0x4c12ba7bc043c38f`; fuses dhmem 0, d_qk 0 |

The first full run, at `ad32227` (before the review fixes), also passed every gate. The run at `877b437` stopped at P0: the self-test showed that a review fix had made `g_smoke_check` pass differing files. GNU `cmp -l` exits 0 even when bytes differ, so the status now comes from `cmp -s`, and the planted cases fail again.

The R4 line in `part2.log` prints only the step-0 val, because its pattern misses the `[VAL   step= 250/5000]` spacing; the value above is from `logs/r4.log`.

## Review

A fresh-context review of the Rust found no correctness defect. It raised one finding, fixed: save steps past `--stop-at-step` were accepted silently. Its other point, whether a save point changes training, is covered in item 4 above.

A second review covered the gate scripts and found two ways a bad state could pass. Both are fixed, with self-test cases:
- a corrupt manifest length could hide a whole file from `g_v10_weights_equal`;
- the gates could run a stale trainer if `CARGO_TARGET_DIR` pointed elsewhere.

It also found missing negative cases, now added, and a `cmp` error read as "identical", now a failure.
