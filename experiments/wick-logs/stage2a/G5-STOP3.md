# Stage 2A gates: stopped at G5 on seeds 0x27 to 0x29 (block-0 gate bias, seed 0x27)

Head `051f12e`, trainer `b97d7cad12aa9690`, wick, 17 Dec 2026 05:54 UTC. No arm has run. Nothing changed after the stop.

## Passed

- G0 (12 reference smoke files, V11-D 1 byte as ruled), G1 to G4 (80 of 80).
- G5: every rotor-weight check passes at h = 8 or 16; the planted defect fails both steps in 12 of 12; zero rotor equals mode 10 in all 9 scenarios; every carrier, w_conv, w_sh_out, v, k and z_in check passes; every gate-bias check of seeds 0x28 and 0x29 passes.

## The miss

```
seed 0x27 unsaturated b0 gate_bias h=16: slope 0.7999 corr 0.780; h=8: slope 0.5478 corr 0.769
seed 0x27 saturated   b0 gate_bias h=16: slope 0.8762 corr 0.947; h=8: slope 0.8031 corr 0.945
```

Same check with block 1's rotor set to zero (diagnosis branch, `logs/g5d27.log`):

| Seed 0x27, block-0 gate bias | Mode 10 (no rotor) | Rotor | Rotor, block 1's rotor zero |
|---|---|---|---|
| unsaturated, h = 16 | 0.756 / 0.944 | 0.796 / 0.780 | 0.875 / 0.928 |
| unsaturated, h = 8 | 0.709 / 0.957 | 0.546 / 0.769 | 0.888 / 0.948 |
| saturated, h = 16 | 1.000 / 0.983 | 0.876 / 0.947 | 0.817 / 0.938 |
| saturated, h = 8 | 1.014 / 0.992 | 0.803 / 0.945 | 0.910 / 0.968 |

(slope / correlation; bar 0.80 to 1.20 / 0.95)

- Mode 10, which has no rotor, misses the slope bar itself on the unsaturated row at both steps.
- Zeroing block 1's rotor brings the rows close to the bar (one passes, the others miss by 0.002 to 0.03). Rounding of block 1's turned keys explains most of the miss; the rest is not explained.
- The gate bias is 8 numbers per block. Its gradient is the sum over tokens of the gradient of z (V11-F's paired check, already gated, shows the bias equals clamp(z + b)), and the z gradient passes its gated check on every seed and scenario here.

## A pattern to weigh

This is the fourth G5 stop. Each time, finite differences at integer keys landed near the bar on some new seed. Each stop so far has been traced to rounding, and the rotor weights' own gradient has fitted b = 1.00 whenever examined, but loosening the check seed by seed is how a real defect could slip through. The planted defect has failed clearly every time.

## Options

1. Gate bias logged only in G5, because the bias gradient is the token sum of the z gradient, which stays gated. Run on fresh seeds 0x2A to 0x2C.
2. Keep the gate bias gated and accept the stop: Stage 2A would need fraction bits in the turned keys (Studio ruled this out).

I recommend option 1.
