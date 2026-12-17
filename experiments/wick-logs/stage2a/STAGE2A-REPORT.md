# Stage 2A report: SU(2) key rotor

Head `9147f04`, trainer `1262ca755d9e298c`, wick, 17 Dec 2026, arms 06:44 to 11:44 UTC. Gates G0 to G8 passed (`logs/gates-9147f04-PASS.log`). One seed per arm.

## Result

**The rotor does not beat V11-F. By the pre-registered rule (bar 1 fails), V11-F stays, with no tuning.**

| Bar (fixed before the runs) | Result |
|---|---|
| 1 a1 prose val NLL <= A0 - 0.010 | **FAIL**: 2.7916 against A0 2.7882 (0.0035 worse, within the run gap of 0.0033) |
| 2 a1 beats a2 and a3 by 0.010 | PASS: by 0.023 (a2 2.8146) and 0.014 (a3 2.8058) |
| 3 a1 recall M-alt >= +85 / +85 / +85 / +70 / +35 | PASS: +94.5 / +96.1 / +91.4 / +80.5 / +35.9 |
| 4 0 fuse hits, parity passes | **FAIL**: a1 20 hits on prose, 5 on recall (d_qk); A0 also 6 and 7 on prose. Every parity check passes. |

## Recall against V11-F (each one seed, V11-F from its own 10k run)

| L | 16 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| V11-F M-alt | +95.3 | +94.5 | +93.0 | +78.9 | +44.5 |
| a1 (rotor) M-alt | +94.5 | +96.1 | +91.4 | +80.5 | **+35.9** |

- Equal within about 2 points up to L = 256; at L = 512 the rotor is 8.6 points lower.
- Recall val NLL 2.3535 against V11-F's 2.3175. V11-F's recall run had 0 fuse hits; a1 had 5.

## Studio's diagnostic: turn per token, fact against filler

From the recall model's probe (`logs/kq-e-a1-recall.log`), per block (the probe does not split by head):

- **Fact tokens turn more than filler in every block at every length**: at L = 512, fact 0.11 to 0.52 degrees per token, filler 0.05 to 0.41. Filler drift does not over-rotate the keys.
- Angle between the key at writing and at reading: about 1 degree at L = 16, 1.3 to 5.5 at L = 64, **6.5 to 28.9 at L = 512** (block 0 largest). The rotor moves a written key away from its later query over long gaps, which fits the L = 512 loss; this is an observation, not a tested cause.
- Learned rotor at step 10,000: mean 0.05 to 0.41 degrees per token, block 0 up to 7; W RMS 140 to 304 (Q10), still growing.

## What this means

- Turning the keys by a learned running rotation is trainable (bar 2) and keeps short-range recall, but buys no prose gain and costs long-range recall.
- Next by the approved plan: the mixed-curriculum check (90% prose, 10% recall) on the winner, V11-F, then Stage 2B.
- The rotor code (modes 11 and 12, gates, browser engine) is in draft PR 24 and changes no older mode (G0).

Logs: `logs/arms-final.log`, `logs/probe-e-a1-recall.log`, `logs/kq-e-a1-recall.log`.
