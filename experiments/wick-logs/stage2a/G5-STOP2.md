# Stage 2A gates: stopped at G5 on fresh seeds (one rotor-weight check)

Head `6b08bbc`, trainer `2307441970f8bfe5`, wick, 17 Dec 2026 05:43 UTC. No arm has run. Nothing changed after the stop.

## Passed

- G0: 52 of 52 kernels of main identical, only the 8 rotor kernels new. 12 smokes give main's reference file; V11-D differs in 1 byte (offset 8225756, 21 vs 20), as ruled.
- G1 to G4: 80 of 80 core tests; zero rotor equals mode 10 on V11-F's checkpoint at all 2,048 tokens.
- G5, seeds 0x24 to 0x26: zero rotor equals mode 10 in all 9 scenarios; the planted defect is caught in 12 of 12; every carrier, w_conv (h = 32), w_sh_out, v, k and z_in check passes; every gate-bias check passes at h = 16 or h = 8 (3 rows missed at one step and passed at the other, as ruled).

## The miss

```
[ROTORGRAD]   seed 0x25 unsaturated b0 w_rotor h=8: slope 0.8200 (want 1.000) corr 0.907 (want >= 0.95)
```

The same check at the three logged steps (same 256 directions); b = corr^2 / slope is the size of the measured change along the computed gradient, 1 when the gradient is right:

| Step | Rotor: slope, corr, b | Planted defect: slope, corr, b |
|---|---|---|
| 4 | 0.590, 0.752, 0.96 | 0.448, 0.584, 0.76 |
| 8 | 0.820, 0.907, 1.00 | 0.611, 0.699, 0.80 |
| 16 | 0.935, 0.968, 1.00 | 0.679, 0.725, 0.77 |

- The measurement improves steadily as the step grows, while b stays at 1.00: this is the rounding pattern seen in the first G5 stop, not a wrong gradient. The planted defect stays wrong at every step (b 0.76 to 0.80).
- Block 0 unsaturated is the weakest row on every seed at h = 4 (0x24: 0.79 / 0.896, 0x26: 0.80 / 0.894); 0x25 is the one where h = 8 also falls below the bar.
- At h = 16 all 12 gated rotor checks pass (slope 0.93 to 1.10, corr 0.952 to 0.996), and the planted defect fails the bar in all 12 (corr 0.549 to 0.769).

## Proposed ruling

Treat the rotor weights like the gate bias: a gated w_rotor check passes at h = 8 or h = 16 with the unchanged bar (slope within 20%, corr at least 0.95). The planted defect must fail the bar at both steps in all 12 checks. Run on fresh seeds 0x27 to 0x29, since this rule was chosen after seeing 0x24 to 0x26; all else as ruled.

Logs: `logs/gates-6b08bbc.log`, `logs/gradcheck-rotor-6b08bbc.log`.
