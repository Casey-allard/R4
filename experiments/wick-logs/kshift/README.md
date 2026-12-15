# S1 / S2: 1-step causal write-key shift on D2 (Studio, 14 Dec 2026)

Branch `qknorm-kshift` (on `qknorm-mem`, PR 14 held unmerged), head `f21f510`, trainer sha `6aa92a1932448f3c`.
Both arms are D2 exactly (`beta_q8 = 128`, QK-Norm `||k_hat|| = 256`, `acc >> 10` read, `SH_MODES = 8`, no
harmonic term) with the write key at token t set to `k_hat[t-1]` (zero at t = 0) and `v0 = v_in[t]`.
S1 (`--mem-mode d2_kshift`) reads with `q_hat[t]`; S2 (`--mem-mode d2_kshift_tied`) reads with `k_hat[t]`.
Runs: Arm A flags, 2,000 steps on `recall-synth-16-64-p100`, eval every 250 (`ksrun.sh`).

## Result

| | val NLL @2k | Serve top-1 | recall L=16 M / M0 / alt | L=16 M−alt | L=64 M / alt | L=512 M / alt | dhmem fuse hits |
|---|---|---|---|---|---|---|---|
| D2 baseline | 6.2046 | | 11.7 / 9.4 / 5.5 | +6.2 | | | 0 |
| **S1** | 6.2150 | 5.66% | 10.2 / 10.2 / 5.5 | +4.7 | 1.6 / 0.0 | 0.8 / 0.8 | 0 (every logged step) |
| **S2** | **4.3442** | **38.47%** | **66.4 / 4.7 / 0.0** | **+66.4** | 8.6 / 0.8 | 0.8 / 0.8 | 0 (every logged step) |

Strong Pass bar (val < 4.5, L=16 M−alt ≥ +30%, dhmem fuse = 0):
- **S1 FAILS** on val (6.215) and recall (+4.7).
- **S2 meets all three** at step 2,000: val 4.344, L=16 M−alt +66.4 (median rank of the shown value 0, vs 192 unseen), fuse 0.

S2's val was still falling ~0.2 per 250 steps at step 2,000 (5.33 → 4.98 → 4.74 → 4.54 → 4.34 over steps
1,000–2,000), so this is not a converged number. S1's curve is flat (6.32 → 6.22), like D1/D2.

L=64: S2 recalls 8.6% (vs 0.8% unseen), median rank 75 vs 195, mean log2-rank gain +1.59. That is a real but
small signal. One checkpoint cannot say whether L=64 has plateaued (SH_MODES = 8 capacity) or is still
under-trained; the run stopped while val was still dropping. L=512 is at chance in both arms.

## kqprobe: k_write(t=1) = k_hat[0] against q_read(t=L−1), cosine per block (mean over 8 heads)

| block | b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7 | b8 | b9 | b10 | b11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 matched | −0.02 | −0.03 | −0.01 | +0.01 | +0.04 | −0.03 | +0.04 | −0.06 | +0.06 | +0.09 | +0.02 | +0.15 |
| S1 mismatched | −0.00 | −0.01 | −0.01 | +0.00 | +0.06 | −0.03 | +0.01 | −0.02 | +0.04 | +0.08 | +0.03 | +0.15 |
| S2 matched | +1.00 | +0.98 | +0.97 | +0.96 | +0.94 | +0.93 | +0.90 | +0.87 | +0.84 | +0.79 | +0.74 | +0.66 |
| S2 mismatched | +0.00 | −0.00 | +0.01 | +0.00 | +0.01 | +0.03 | −0.00 | +0.02 | +0.01 | +0.05 | +0.04 | +0.07 |

(L=16; L=64 is the same within 0.08, see `logs/kq-s*.log`.) S2's block-0 cosine of exactly 1.000 is
structural, not learned: with Q = K tied, the query token equals the key token, and block 0's k comes from
that token alone. What S2 shows is that the tie keeps matched cosine high through all 12 blocks while the
mismatched cosine stays near 0. S1 never learned to align separate `W_k` and `W_q` (matched ≈ mismatched in
every block), which is the same content-blind addressing D1/D2 showed.

## Reading against Studio's split table

"S2 passes, S1 fails → the bilinear W_q/W_k saddle was the blocker; tied Q = K is the v11 candidate."
The L=64 row ("plateaus at L=64") is open: 8.6% is low, but the run was not converged.

## Gates (all before training; `logs/gates.log`)

- Default smokes plain / nts / exact: byte-identical shas to main `c4a598b`. D1/D2 smoke shas unchanged.
- S1 / S2 smokes: BIT-EXACT GPU == CPU, deterministic (S1 `0x890d0e3d49b37bfa`, S2 `0x4b45c9b8099041fd`).
- Gradcheck: S1 k/q and S2 k slopes 0.124–0.135 (small-r 0.102–0.106, the accepted eps damping), corr ≥ 0.93;
  S2 analytic d_q exactly 0 and q_in-perturbed loss change exactly 0. Only the two previously accepted misses remain.
- Planted defect A (CPU write key without the lag): both modes FULL-MODEL PARITY FAILURE (S1 184 vs 180, S2 177 vs 180).
- Planted defect B (k_hat[t] given the unshifted write gradient): 12 S1/S2 k checks fail (slopes −0.07 to +0.10).
- Restored: binary sha and smoke shas identical to the originals.
- Probe self-checks: rebuilt hmem / k / q mismatches 0; recallprobe argmax mismatches 0.

No prose screen or 7k run has been started (Studio: stop after this report).

---

# P1 (S2 on prose, 2k) and S2-4k (S2 on recall, 4k): Studio, 14 Dec 2026

Same branch, head `f21f510`, trainer sha `6aa92a1932448f3c`, no code change (`ks2run.sh`, `logs/runs2.log`).
Both runs use the combined-run flags (`gainbound/gbcombo.sh`: λ4, `--conv-gain-max 1.20`,
`--w-sh-out-init-q10 4096`, `--steps 20000`) plus `--mem-mode d2_kshift_tied`.

Two choices made here, for Studio to check:
- **Q10 4096, not Q10 1024.** The 2k baseline val 2.8967 is the combined run, and it used `--w-sh-out-init-q10 4096`
  (its peak/b11 at 2k is 1.20, the reference Studio quoted). Q10 1024 was the rebal prose arm, which also needed
  `--wv-scale-mult 4` and gave 2.8921.
- **S2-4k is fresh with `--steps 20000 --stop-at-step 4000`.** The LR is cosine over `--steps`, so `--steps 4000` would
  decay to the floor by 4k and change the schedule as well as the length. With 20000, steps 0–2k match the 2k S2 run
  (val 4.3550 here vs 4.3442 there; the trainer is not bit-deterministic on corpus runs).

## P1: S2 trained on prose (`clean_direct`), 2,000 steps

| Bar | P1 (S2) | Combined baseline | Verdict |
|---|---|---|---|
| val NLL @1k | 3.2296 | 3.2414 | (log) |
| val NLL @2k ≤ 2.897 ± 0.01 | **2.9186** | 2.8967 | **FAIL** (+0.012 over 2.907) |
| mix RMS ≥ 10, every block | 43.3 (b0) – 64.9 (b11) at 2k | 17.5 – 39.9 | pass |
| dhmem fuse = 0 | **4,776 hits** over the run; first at step 500; 16 of 20 logged steps; peak 913 at step 1,800; all in b0–b6, most in b0–b3 | 0 at every step to 2k | **FAIL** |
| d_v / d_qk / d_carrier fuse | 0 / 24 (b11, b4, b6) / 0 | 0 / 0 / 0 | d_qk FAIL |
| peak/b11 | 1.45 @1k, 1.58 @2k | 1.04, 1.20 | higher than baseline |
| b11 max\|hmem\| / sat | 416 / 0.00% | 607 / 0.00% | pass |
| GPU == CPU parity | `0x4a336c0a733e9d68`, disk reload equal | | pass |

Recall on the prose-trained export (128 trials, `probe-p1.log`): **no spontaneous recall.**
- L=16: M 1.6 / M0 2.3 / alt 0.0 → M−alt +1.6, and M is below M0. Median rank of the shown value 149 vs 297 unseen
  (log2-rank gain +0.89): a weak ranking effect, no hits.
- L=64: M 0.0 / M0 0.8 / alt 0.8 → M−alt −0.8.

kqprobe (`kq-p1.log`): matched cosine stays 0.85–1.00 in every block (the tie), but the **mismatched** cosine rises
with depth, from 0.01 at b0 to 0.10 at b4 and 0.26–0.33 at b9–b11. Prose-trained keys are much less
selective in the upper blocks than recall-trained S2 keys (mismatched ≤ 0.07 at 2k).

## S2-4k: S2 trained on `recall-synth-16-64-p100` to 4,000 steps

val: 4.3550 @2k → 3.8611 @3k → 3.5336 @4k (top-1 37.7% → 50.7%), still falling ~0.07 per 250 steps at 4k.
Fuse: 2 dhmem hits in the whole run (max 1 in a step); d_v, d_qk, d_carrier 0. b11 max|hmem| 315, sat 0.00%.
GPU == CPU parity `0x443a7f2f5f6638c2`, disk reload equal. peak/b11 2.05 @2k, 2.21 @4k (carrier gradients ~10×
smaller than on prose, so the ratio is of small numbers).

| Recall (128 trials) | S2 @2k (2k run) | **S2 @4k** |
|---|---|---|
| L=16 M / M0 / alt | 66.4 / 4.7 / 0.0 | **87.5 / 8.6 / 0.0** |
| L=16 M−alt, median rank shown/alt | +66.4, 0 / 192 | **+87.5, 0 / 258** |
| L=64 M / M0 / alt | 8.6 / 0.8 / 0.8 | **18.0 / 1.6 / 2.3** |
| L=64 M−alt, median rank shown/alt | +7.8, 75 / 195 | **+15.7, 46 / 283** |
| L=64 mean log2-rank gain vs alt | +1.59 | +2.41 |
| L=512 M / alt | 0.8 / 0.8 | 0.0 / 0.8 (chance) |

kqprobe (`kq-s2-4k.log`), b11 matched / mismatched: L=16 0.69 / 0.16, L=64 0.78 / 0.19 (2k: 0.66 / 0.07, 0.74 / 0.08).
Blocks b0–b8 mismatched stay ≤ 0.03.

### Against Studio's two readings

- "L=64 M−alt ≥ +25% by 4k → mainly undertrained": **not met** (+15.7).
- "L=16 toward 85%+ while L=64 stalls under ~15–20% → contraction ceiling": **met by the numbers** (L=16 87.5,
  L=64 18.0).
- But L=64 has **not stalled**: it doubled from 8.6 to 18.0 in 2,000 steps, the median rank fell 75 → 46, and the
  L=64 / L=16 ratio rose from 0.13 to 0.21. Two checkpoints cannot separate "slow climb toward a low ceiling" from
  "plateau at ~20%". The pre-registered branch is the ceiling one; the curve is still moving.

No 7k run, no v11 format bump, no code change (Studio: stop after this report). PR 14 and PR 15 stay unmerged.

## Step 1 diagnostics + P2 (gain-matched S2 on prose, 2k) — 15 Dec 2026

Head `f21f510`, trainer sha `6aa92a1932448f3c`, no trainer or format change. Driver `p2run.sh`; per-block table `t1a.sh`; probe = `kqprobe` with new `[GEOM]`, `[RNORM]`, `[SURV]` rows (self-checks 0, t=0 hmem nonzero 0 in every run).

### P2 result (Q10 2048, chosen automatically)

Calibration at step 100 (mix RMS, all 12 blocks): combined 16.0–16.4; Q10 2048 20.8–21.2; Q10 1024 10.4–10.7. Mean |ln(mix/combined)|: 2048 0.254, 1024 0.434; distance to the 17.5–39.9 band: 2048 0.0, 1024 7.0. Both rules pick 2048.

| | P2 (S2, Q10 2048) | P1 (S2, Q10 4096) | combined |
|---|---|---|---|
| val 1k / 2k (bar ≤ 2.907) | 3.2207 / **2.8992 PASS** | 3.2296 / 2.9186 | 3.2414 / 2.907 |
| dhmem fuse, whole run | **3** (b1, step 1600) | 4,776 (onset 500, b0–b6) | 0 |
| d_qk / d_v / d_carrier | 0 / 0 / 0 | 24 / 0 / 0 | 0 |
| mix RMS at 2k | 27.8–37.3 | 43.3–64.9 | 17.5–39.9 |
| peak/b11 1k / 2k | 1.16 / 1.29 | 1.45 / 1.58 | 1.04 / 1.20 |
| b11 max\|hmem\| 2k, sat | 522, 0% | 416, 0% | 607, 0% |
| parity / disk reload | 0xcca36253c7348168 both | | |
| kq b11 matched/mismatched L=16 | 0.83 / 0.19 | | |

P2 recall (prose-only model, not expected): L=16 M 0.8 / M0 2.3 / alt 0.8; L=64 0.0 / 0.8 / 0.0.

### Check 1A — per block, P1 vs combined (mix RMS; dhmem fuse)

| step | P1 mix b0..b11 | P1 dhmem b0..b5 | combined mix b0..b11 |
|---|---|---|---|
| 200 | 43.4–48.4 | 0 | 15.9–16.5 |
| 500 | 42.4–54.1 | b1 1 | 15.7–19.6 |
| 1000 | 45.6–60.8 | 17 42 45 15 11 0 | 16.7–28.5 |
| 2000 | 43.3–64.9 | 116 160 250 86 58 12 | 17.5–39.9 |

Fuse hits fall in b0–b5, the blocks with P1's *lowest* mix RMS; b6–b11 (highest mix) have none. Per-block hmem RMS is not logged during training (XRAY gives b11 only).

Pre-norm key radius r = ‖k_raw‖ (per head, over all tokens), median: init (1 step) 32.5–33.6 in b0–b3; S2-4k 41.3–41.7; P1 47.8–51.2; P2 49.6–50.9. p5 never below 20 and no r < 9 except isolated minima. S2-4k has *smaller* keys than P1 yet no pileup, so small-norm keys do not explain the b0–b3 hits.

### Check 1B — S2-4k geometry and single-write survival

d_model 512, 8 heads, d_k 8 key modes, d_v 64; hmem 512 i32/head, 4,096/block. Decay per head fixed, same in every block: [128,176,208,224,236,244,250,254]/256; β = 0.5 fixed. Recall data: episodes of length 16 and 64 only (367,014 / 365,551), packed in 512-token windows; L=512 never trained.

Binding write at t=1, read at t=L−1 (n = L−2 later writes). Medians over 128 trials:

| L | erase ‖E k₁‖ (all heads, median) | h7 erase | read ratio q·Ek₁/q·k₁ | random-key prediction √(1−0.75/8)^n |
|---|---|---|---|---|
| 16 | 0.528 | 0.545 | 0.430 | 0.506 |
| 64 | 0.080 | 0.142 | 0.037 | 0.050 |
| 512 | 0.000 | 0.0005 | 0.000 | ~0 |

Decay alone (integer, measured on the exact write) at L=64: h7 0.73, h6 0.61, h0 0.04. So with the actual intermediate writes the fact is gone by L=64 in every head while pure decay alone keeps 0.6–0.7 in h6/h7: **intermediate-write overwrite, not decay, is the L=64 bottleneck.** At L=512 both kill it.

Integer decay `(x*d)>>8` floors toward −∞: in h7 any negative |x| < 128 never decays and every positive value loses ≥ 1 per step (x₀ = −60 → −60, +60 → 0 after 62 steps). About half the stored elements in the slow heads are frozen at small negatives (column "gone" ≈ 50%).
