# Stage 2A gates: stopped at G5 (rotor gradient check)

Head `412e7ed`, trainer `7824aae20b32a67c`, wick, 17 Dec 2026 UTC. G0 to G4 pass. No arm has run. The trainer, kernels and bars on `stage2a-rotor` are unchanged since the stop.

## Result

- The rotor's own gradient passes all 12 gated checks (slope 0.92 to 1.02, correlation 0.953 to 0.984).
- The planted rotor defect is caught in all 12.
- With zero rotor weights, 0 values differ from mode 10 in all 9 scenarios.
- **11 of 117 checks on the other weights miss the bar** (slope within 20%, correlation at least 0.90, gate bias 0.95). Mode 10 misses 3 of 117 on the same bars.

## The 11 misses

A finite-difference check has two errors. Rounding error shrinks when the step grows; curvature error grows with it. So each miss was repeated at other steps.

| Miss | At the gate's step: slope, corr | At another step: slope, corr | Clears the same bar? |
|---|---|---|---|
| 0x21 saturated b0 w_conv | 0.71, 0.836 | 4x: 0.95, 0.980 | yes |
| 0x21 small-key b0 w_conv | 0.49, 0.718 | 4x: 0.86, 0.942 | yes |
| 0x22 saturated b0 w_conv | 0.59, 0.753 | 4x: 0.98, 0.974 | yes |
| 0x23 saturated b0 w_conv | 0.57, 0.806 | 4x: 0.94, 0.965 | yes |
| 0x23 small-key b0 w_conv | 0.70, 0.836 | 4x: 0.94, 0.968 | yes |
| 0x22 small-key b0 z_in | 0.76, 0.866 | 4x: 1.11, 0.956 | yes |
| 0x23 small-key b0 z_in | 0.56, 0.714 | 4x: 0.92, 0.930 | yes |
| 0x23 saturated b1 gate_bias | 1.37, 0.983 | half: 1.19, 0.994; quarter: 1.10, 0.992 | yes |
| 0x21 small-key b0 z_in | 0.26, 0.555 | 4x: 0.57, 0.801 | **no** |
| 0x21 small-key b0 gate_bias | -0.22, -0.495 | negative at 1/8, 1/4 and 1/2 step too | **no** |
| 0x22 small-key b0 gate_bias | 0.79, 0.985 | 2x: 0.94, 0.996 | yes |

z_in slopes are divided by their expected 0.125.

## Reading

- Nine misses are errors of the measurement: they clear the same bar at a better step.
- Two are not cleared, both seed 0x21, small-key, block 0. With block 1's rotor set to zero they come back to mode 10's level (0.889 and 0.897), which also misses the bar.
- Likely reason: the turned keys are rounded to whole numbers, and block 1's rounding hides the small changes coming from block 0. This fits the data but is not proven for those two.
- The small-key scenario has keys of length about 24. In V11-F's trained checkpoint the 5th percentile is 24 to 37 and the median 47 to 73, so such keys are uncommon but real.

## Proposed ruling

Change the check only, not the trainer or kernels, and run it on fresh seeds 0x24, 0x25, 0x26:

1. w_conv step 32 instead of 8.
2. gate_bias passes if it meets the unchanged bar at step 16 or step 8. Neither step alone passes every row of the present seeds.
3. The small-key scenario is logged, not gated, as it already is for the rotor's own weights.
4. Every other step and bar, and the planted defect test, stay as they are.

Cost: gradients at small keys stay unconfirmed. The alternative is to keep fraction bits in the turned keys, which changes the forward pass in the trainer, the core and the browser, and repeats G0 to G4.

Logs: `logs/gates-stop2.log`, `logs/gradcheck-rotor.log`, `logs/g5diag.log`, `logs/g5gb.log`. The sweeps come from branch `stage2a-g5-diag` (`3dd9a32`, `36be8c2`), which is not for merging.

## Correction and ruling, 17 Dec 2026

The first version of this report said three misses were not cleared. It overlooked the 2x step in `logs/g5diag.log`, where 0x22 small-key b0 gate_bias passes (slope 0.94, correlation 0.996). Studio pointed this out; two misses remain uncleared.

Studio approved points 1 to 4 above, with two conditions: both gate_bias steps are logged, and the planted defect must be caught in all 12 gated checks (before: at least one per seed). The trainer's forward and backward code, the kernels and the browser stay as they are.
