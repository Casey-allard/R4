# Stage 2A arms: prose results (recall still running)

Head `9147f04`, trainer `1262ca755d9e298c`, wick, 17 Dec 2026 06:44 to 09:27 UTC. Prose: clean_direct, 24 x 512, 2,000 steps, V11-E's recipe. Bars as fixed in `rotorarms.sh` before the first run.

| Arm | What | Val NLL at 2,000 | Fuse hits, 20 logged steps |
|---|---|---|---|
| a0r1 | V11-F, no rotor | 2.7898 | d_qk 3, d_v 3 |
| a0r2 | V11-F, no rotor, repeat | 2.7865 | d_v 7 |
| **a1** | content rotor, trained from zero | **2.7916** | d_qk 13, d_v 7 |
| a2 | content rotor, random +-64, frozen | 2.8146 | d_qk 1, d_v 12 |
| a3 | fixed turn per token | 2.8058 | 0 |

A0 = 2.78815, run gap 0.0033, margin m = 0.010 (the floor).

## Bars

1. **a1 <= A0 - m: FAIL.** a1 is 0.0035 worse than A0, inside the run-to-run gap; the rotor gives no prose gain.
2. a1 <= a2 - m and <= a3 - m: PASS (by 0.023 and 0.014). Training the rotor beats a random frozen one and a fixed turn, which both cost prose.
3. a1 recall: running (10,000 steps, about 1.7 h).
4. **0 fuse hits: FAIL for a1 (20).** A0 fails it too (6 and 7), so this bar could not be met by the baseline either; a1 has about three times A0's d_qk hits. All parity checks pass.

Pre-registered outcome for bar 1 failing: keep V11-F, no tuning, go to Stage 2B. The a1 recall run (fixed in advance to run always) still runs; a2 and a3 do not get recall runs because neither beats A0.

## The learned rotor (a1, step 2,000)

- Mean turn 0.42 to 0.99 degrees per token in every block except block 5 (1.87); W RMS grew from 0 to 65 to 174 (Q10).
- Block 5 has a maximum of 63 to 65 degrees per token at steps 1,000 and 2,000: a few tokens get large turns there. Blocks 0 and 2 reach 18.5 and 15.6.
- Fact against filler turns (Studio's diagnostic) come from the recall run's probe.

Log: `logs/arms-prose.log`.
