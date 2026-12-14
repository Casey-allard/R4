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
