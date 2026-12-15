# QK-Norm memory A/B (D1 pure decay vs D2 rank-1 delta), 14 Dec 2026

Studio's design (14 Dec): drop the additive `ks>>19` / `qs>>19` harmonic terms. Normalize each head's keys and
queries to norm 256 with an integer square root, and read the memory by summing first and shifting second. Then
train two write rules on the 100%-recall corpus (`recall-synth-16-64-p100`) for 2,000 steps with Arm A's flags:

- D1: pure decay plus an additive write.
- D2: a rank-1 delta-rule write.

Both use `beta_q8 = 128`. Everything sits behind `--mem-mode d1|d2`. Default runs are byte-identical to main.

**Verdict: FAIL on both arms.** Validation stays flat near 6.25. The matched−mismatched key·query cosine stays
within noise. D2's recall is about 6 points above its control at L = 16, but that is not significant with 128 trials.

## Results against the pre-registered bars (2,000 steps)

| | Arm A (v10 baseline) | D1 | D2 | Pass bar |
|---|---|---|---|---|
| val NLL | 6.2585 | 6.2805 | 6.2046 | clearly < 5.0 |
| recall L=16 M / M0 / alt (%) | 10.2 / 3.9 / 10.2 | 8.6 / 8.6 / 9.4 | 11.7 / 9.4 / 5.5 | M−alt ≥ +20 |
| recall L=16 M−alt | 0.0 | −0.8 | +6.2 | ≥ +20 (Partial: ≥ +10) |
| recall L=64 M−alt | 0.0 | 0.0 | +1.5 | — |
| key at t=1 matched−mismatched cos: mean abs gap over 96 heads, L=16 | 0.033 (projection only) | 0.033 | 0.030 | ≥ +0.10 in a slow head |
| largest gap, L=16 | — | +0.104 (b4 h3, decay 224) | +0.071 (b2 h1, decay 176) | |
| slow heads (decay ≥ 244): mean / max gap, L=16 | — | −0.002 / +0.075 | −0.010 / +0.048 | ≥ +0.10 |
| slow heads: mean / max gap, L=64 | — | +0.004 / +0.085 | +0.003 / +0.057 | |
| dhmem ±4 fuse hits | 0 | **nonzero**: b1 up to 73 per step, b0 up to 9 (steps 100–1900) | 0 | 0 |
| b11 max abs hmem (steps 250–2000) | — | 2,997–5,108 (sat 0%) | 269–468 (sat 0%) | — |
| 1-step carry into b1 at t=1 (relative difference) | 0.089 | 0.082 | 0.106 | — |

With n = 128 trials, the standard error of a difference between two hit rates is about 3.5 points. D2's
+6.2 points at L = 16 is under two standard errors, and its M − M0 is only +2.3.

### RMS of the conv taps wc0/wc1/wc2/wc3 (D1 and D2 start from zero, as Studio specified)

| step | D1 b0 | D1 b4 | D2 b0 | D2 b4 |
|---|---|---|---|---|
| 0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| 500 | .0104/.0105/.0099/.0097 | .0127/.0120/… | .0143/.0181/.0176/.0185 | .0168/.0225/… |
| 1000 | .0158/.0158/.0158/.0152 | .0193/.0206/… | .0233/.0264/.0252/.0245 | .0283/.0322/… |
| 2000 | .0219/.0244/.0235/.0227 | .0307/.0332/.0344/.0326 | .0435/.0524/.0393/.0374 | .0568/.0590/.0445/.0383 |

In D2, wc1 is the largest tap in blocks b0–b4 by step 2,000. That is the start of a 1-step shift preference, which
combo-7k shows at 0.10–0.18 after 7k steps. D1's taps stay about equal. Arm A ended at about 0.05 on all taps.

## Gates (all before the GPU runs)

- **Default path matches main.**
  - The plain, nts and exact smokes give byte-identical shas on the branch and on main c4a598b.
  - The Arm A flag smoke varies from run to run on main too (8 × `081e…`, 1 × `7c7d…`). The branch gives only
    those same two values. Logs: `logs/gates.log`, `logs/diag.log`.
- **D1/D2 GPU == CPU parity.** Both are bit-exact and repeatable:
  - D1: checksum `0x3bba032b8b4ac78f`
  - D2: checksum `0xd10b3a87c74e8a25`
  - Both 2k exports also pass GPU==CPU and disk-reload parity.
- **Planted defect.** With the CPU write beta changed from 128 to 120, both smokes stop with
  `FULL-MODEL PARITY FAILURE` (D1: CPU −120 vs GPU −122; D2: 204 vs 203). After restoring, the shas come back
  byte-identical. Log: `logs/defect.log`. The first attempt used a relative binary path and never ran (exit 127);
  the log records it.
- **Finite-difference gradient check.** Two checks fell outside tolerance; Studio accepted both on 14 Dec:
  - The small-r k/q slopes are 0.098–0.107 against 0.125, with corr 0.99. This is the expected damping from
    eps = 1e-3.
  - v10 saturated b0 k corr 0.89 fails the same way on main.
- **Probes.** `recallprobe` and `kqprobe` take `--mem-mode`. kqprobe's self-check rebuilds hmem, k and q
  with 0 mismatches on both exports at L = 16 and 64.

## CPU pre-flight (Studio addendum)

Logs: `logs/pre-armA.log`, `logs/pre-combo7k.log`.

- **Projection carries identity; the harmonic term does not.** Separately, `k_in/q_in` carry token identity:
  gaps up to −0.14 at t = 1 and −0.25 at t = 0, mostly with the wrong sign. `ks>>19 / qs>>19` add about no identity
  (mean abs gap 0.006–0.011) and a large shared bias.
- **Arm A does carry k into t = 1.** The relative difference is 8.9% at b1, growing to 46% at b11.

## Reading (lab's, for Studio)

Removing the harmonic bias did not make addressing content-addressable within 2,000 steps. With the harmonic term
gone, the key·query gap is now just the projection gap, and that gap is the same size as before training:

| | mean abs gap |
|---|---|
| Arm A projections | 0.033 |
| D1 | 0.033 |
| D2 | 0.030 |

Slow-head gaps average about 0. This is the Fail pattern Studio pre-registered: flat near 6.25, with the cosine
gap around zero. It points away from scale and erase (QK-Norm removes both) and toward the bootstrap. The key at
t = 1 has to encode the previous token through the conv carry before any query can match it. Only D2 began growing
wc1 preferentially by step 2,000.

`w_sh_out` stayed at about its initial 4.0 (b11 max 4.01–4.15 through step 2,000) in both arms. The read-out gain did not move.

Files: `qkrun.sh` is the run script. `logs/runs.log` is the summary; `logs/d1.log` and `logs/d2.log` are the
trainer logs. `logs/probe-*.log` hold recallprobe output and `logs/kq-*.log` hold kqprobe output.
