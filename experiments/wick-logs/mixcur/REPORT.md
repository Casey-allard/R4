# Mixed-curriculum check on V11-F (mode 10): result

Head `80c3195`, trainer `9e01658c2b40c230`, wick, 17 Dec 2026, 13:57 to 20:40 UTC. Gates C0 to C3 passed, including the planted defects. Plan: `PLAN.md`. Stops before this run: `C3-STOP.md` and `C3-STOP2.md`. Logs: `logs/final/`.

## Result

**Prose is kept, but recall is not learned. At 10% of tokens (0.41% of targets), the mixed model recalls no better than the prose-only control.**

| Bar (fixed before the runs) | Result |
|---|---|
| 1 Prose: M ≤ P + 0.015 | **PASS**. M 2.7599, P 2.7498, so M is 0.0101 worse. |
| 2a Recall M−alt ≥ +85 / +85 / +85 / +70 / +35 | **FAIL** at every L: +10.9 / +5.4 / 0.0 / +0.7 / +0.8. |
| 2b M−alt(M) − M−alt(P) ≥ +30 at every L | **FAIL**: +4.7 / +2.3 / −1.6 / +0.7 / +0.8. |
| 2c Head 7 opens on facts at L = 512 in ≥ 10 of 12 blocks | Passes as written, with 12 of 12. **But it carries no information:** P, which never trained on recall, also has 12 of 12, and the medians are equal (+3 and +3). The bar does not separate the two arms. |
| 3 No NaN; GPU == CPU == disk parity; probe self-checks 0; browser contract | **PASS** on both arms. |

Two notes on bar 1:
- M saw 1.0% fewer prose tokens than P (121.65M against 122.88M).
- The measured gap of 0.0101 is about 3 times the Stage 2A run-to-run gap (0.0033, at 24 × 512). Some of it is likely a real prose cost; one seed per arm cannot say how much.

On bar 3: the browser contract passed 12 of 12, with 0 skipped, on both exports. The checkpoints' SHA-256 matched at export, before the browser run and after it: M `d09fee68d0cec543`, P `305c718e4cd426be`. The GPU==CPU==disk parity values were M `0x2cbea92b4c576b26` and P `0x3ed0273e40585b5e`.

The pre-registered outcome table has no row for this case. It covers "bar 1 passes, 2a fails at L = 256 or 512 only", but here 2a fails at every L. The nearest row is "report, and no rerun without a ruling". That is what this is.

## Recall, side by side (recallprobe, 128 trials)

| L | M: M / M0 / alt / **M−alt** | P: M / M0 / alt / **M−alt** | V11-F pure recall, M−alt |
|---|---|---|---|
| 16 | 11.7 / 1.6 / 0.8 / **+10.9** | 6.2 / 1.6 / 0.0 / **+6.2** | +95.3 |
| 64 | 6.2 / 0.0 / 0.8 / **+5.4** | 3.9 / 0.8 / 0.8 / **+3.1** | +94.5 |
| 128 | 0.8 / 0.8 / 0.8 / **0.0** | 1.6 / 0.0 / 0.0 / **+1.6** | +93.0 |
| 256 | 2.3 / 0.8 / 1.6 / **+0.7** | 0.8 / 0.8 / 0.8 / **0.0** | +78.9 |
| 512 | 0.8 / 0.0 / 0.0 / **+0.8** | 0.0 / 0.8 / 0.0 / **0.0** | +44.5 |

## Head 7 BETA median gap (fact minus filler) at L = 512, blocks b0 to b11

| Model | Gaps | Blocks > 0 | Median |
|---|---|---|---|
| M | +1 +2 +2 +3 +2 +3 +6 +4 +3 +8 +4 +3 | 12 of 12 | +3 |
| P | +1 +3 +2 +3 +2 +2 +5 +4 +4 +5 +5 +3 | 12 of 12 | +3 |
| V11-F pure recall | +5 +7 +8 +9 +11 +12 +12 +13 +15 +17 +25 +37 | 12 of 12 | +12 |

## Write strength: what differs from V11-F

kqprobe BETA over all heads (median / p10 / p90 on a 0 to 255 scale; higher means each write erases more of the memory):

| L = 512 | Fact | Filler |
|---|---|---|
| M (mixed) | 229 / 17 / 255 | 229 / 13 / 255 |
| P (prose only) | 225 / 16 / 255 | 227 / 12 / 255 |
| V11-F (pure recall) | 88 / 16 / 235 | 100 / 5 / 236 |

- Both prose-trained models write at nearly full strength on fact and filler alike.
- V11-F's recall model learned writes about 2.5 times weaker.
- This fits the recall result: strong writes overwrite a stored fact within a few tokens, so nothing survives even L = 16.
- This is an observation, not a tested cause. The alternative explanation is that 341,000 recall targets is too few, whatever the gate does. The data cannot separate the two.

## Fuses (reported, not a pass/fail bar)

| Model | dhmem | d_qk |
|---|---|---|
| M | 0 | 28 |
| P | 0 | 57 |
| V11-F, prose at 24 × 512 | 0 | 6–7 |
| V11-F, pure recall at 6 × 2048 | 0 | 0 |

## Cost

| Item | Time |
|---|---|
| Arm M | 3 h 26 min (about 10.7k tok/s against the 16.3k planned) |
| Arm P | 3 h 12 min |
| Total, gates to result | 6 h 43 min |

## What this means and what could come next (not run; Studio decides)

At this dose, mixing keeps prose and gets no recall. Prose training drives the memory writes to near-maximum strength, and 0.41% recall targets do not pull them back. Options, none run:

1. **Raise the recall dose.** For example, 30% recall chunks, or stride 8 inside them (5 times the episodes). This tests the "too few targets" explanation directly.
2. **Train in two stages.** Start from V11-F's recall checkpoint and fine-tune on this 90/10 mix, measuring recall before and after. This tests whether prose training erases a memory the model has already learned.
3. **Keep the prose loss on inside recall windows.** The recall filler currently carries no loss. This needs a small change to `recallgen`, which is an experiment tool, not the trainer, and makes the prose share per window higher.

Option 2 asks the question Stage 2B depends on: can a model that recalls keep recall under prose training? I would run it first.
