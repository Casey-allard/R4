# Stage 2A gates: G0 to G6 pass, stopped at G7 (a gate-script error)

Head `2c65835`, trainer `1262ca755d9e298c`, wick, 17 Dec 2026 06:13 UTC. No arm has run. Nothing changed after the stop.

## Passed

- G0: 52 of 52 kernels of main identical; 13 legacy smokes pass the ruled rule.
- G1 to G4: 80 of 80 core tests; zero rotor equals mode 10 on V11-F's checkpoint at all 2,048 tokens.
- G5 (locked version, seeds 0x2A to 0x2C): `RESULT: PASS (0 miss(es))`. Planted defect fails both steps in 12 of 12; zero rotor equals mode 10 in 9 of 9 scenarios. One rotor-weight row (seed 0x2C saturated, b1, h = 16: slope 1.068, corr 0.947) missed at h = 16 and passed at h = 8, as ruled.
- G6: GPU equals CPU for dq, q and turned keys in 16 of 16 cases (0 differing elements, 10 runs each); memory kernels 40 of 40 cases bit-identical over 50 repeats.

## The stop

```
G7 a1 exit=1  | file
[ROTOR] key rotor on: content rotor, zero init, trained
STOPPED: G7 smoke a1
```
`logs/smoke-a1-2c65835.log` ends with:
```
Error: "--diag-every must be a multiple of 20 with the v19 router rule"
```

The trainer refused the arguments before training. `rotorgates.sh` line 69 gives the three rotor smokes `--diag-every 10`; the existing trainer check (`gate1.rs:1987`, unchanged from main) needs a multiple of 20 without `--router-ema`. My script error; the rotor code is not involved.

The arms and G8 take V11-E's recipe (`--diag-every 100`), so they would not hit it.

## Proposed fix

In `rotorgates.sh` line 69 only, `--diag-every 10` becomes `--diag-every 20` (one rotor diagnostic line at step 20 of the 20-step smoke). No trainer change. Rerun from G0, with G5 locked as it is.
