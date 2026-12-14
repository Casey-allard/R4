# kqprobe — v10 memory addressing diagnostic (CPU, read-only), 14 Dec 2026

Studio asked for four numbers before any v11 A/B: key/query size and saturation, the harmonic vs
projection split, the filler retention of the value write, and matched vs mismatched key/query cosine.
`kqprobe` measures them on recallprobe's own episodes (`[k, v] + filler(L-3) + [k]`, same seeds,
User phase, Clifford store OFF), 128 trials at L = 16 and L = 64, on the exact integer v10 forward.

## Gate (planted defect recorded)

Every block's hmem update is rebuilt from the reconstructed k and v_proj and compared with the
forward's `harmonic_mem`, and the last block's k_in/q_in with `state.k_proj`/`q_proj`. Numbers print
only when the mismatch count is 0.

- Defect: `ksh[i] = ks >> 18` (harmonic part doubled). `logs/defect.log`:
  `mismatches = 5104974 (must be 0)` and `self-check FAILED: numbers not printed`.
- Second defect, q only (`qsh[i] = qs >> 18`), after the last block was given a full q check (its read `Σ_m (q·next)>>12` is rebuilt and compared with `state.mix_acc`): `logs/defect-q.log`, `mismatches = 35586`, FAILED. q in the other blocks cannot be checked against the state; it uses the same code path as the last block.
- Restored: `logs/restored.log`: `mismatches = 0`.
- Real runs: `logs/kq-armA.log` and `logs/kq-combo7k.log`, 0 mismatches at L = 16 and 64, ~5 s each on wick CPU.

Models: Arm A = `rr3-runs/recallA-plain.uor-lut` (100%-recall corpus, 2k steps); combo-7k =
`gb-runs/combo-7k.uor-lut` (prose, 7k steps). Per-(block, head) rows are in the logs;
`logs/summary.txt` averages each head over the 12 blocks.

## Results (means over 12 blocks; worst block in brackets)

### 4. Addressing: matched vs mismatched cosine — the decisive number

cos(k at the value write t = 1, q at the read t = L-1), matched query token minus mismatched:

| model | L | heads 0–7: match − mismatch |
|---|---|---|
| Arm A | 16 | −0.009 −0.004 −0.009 +0.003 −0.006 −0.008 +0.005 +0.000 |
| Arm A | 64 | −0.006 +0.000 −0.002 +0.002 −0.000 −0.003 −0.003 +0.004 |
| combo-7k | 16 | +0.004 −0.005 +0.005 −0.001 −0.010 +0.004 −0.003 +0.011 |
| combo-7k | 64 | −0.003 +0.003 −0.018 +0.009 −0.002 −0.008 +0.002 −0.001 |

Every gap is within ±0.02. |cos| itself is 0.06–0.22 (Arm A) and 0.21–0.43 (combo-7k), and it
is the same for the key token, the value token and the filler. Some heads sit at a fixed large cosine
regardless of content (Arm A b11 h7 +0.97, b11 h6 −0.77, b11 h3 +0.67, b5 h2 −0.49). The query does
not depend on which key was shown: **addressing is content-blind in both models.** That matches the
probe's M ≈ alt.

### 1. Size and saturation

- Arm A: mean|k| = 15–26 of 256 (6–10% of range), no k saturation (≤ 0.12%). q saturates only in h7
  (2.0%, from b11 h7 at 19.8%, mean|q| 192).
- combo-7k: mean|k| = 13–59, larger in fast heads (h0–h2 ≈ 55–59) and smaller in slow heads (h7 ≈ 13).
  k saturation ≤ 0.3%, q saturation rises toward the slow heads (h6 3.4%, h7 7.8% at L = 16).
- mean|k| is the same at the key, value, filler and query positions, so no position gets a
  distinctive write.

### 2. Harmonic vs projection split, RMS(ks>>19) / RMS(k_in)

- Arm A: 13.3–16.2 / 12.0–28.1. The two parts are comparable.
- combo-7k: 44.9/42.8 (h0) falling to 7.5/18.7 (h7). The projection part dominates in slow heads.
- The q split matches.

### 3. Retention of the t = 1 write at the read, log10 Π(decay/256)·(256−|k_t|)/256

| head (decay) | Arm A L16 | Arm A L64 | combo L16 | combo L64 | decay-only L64 |
|---|---|---|---|---|---|
| h6 (250) | −0.53 (−0.65) | −2.36 (−2.78) | −0.64 (−1.21) | −2.75 (−4.92) | −0.64 |
| h7 (254) | −0.59 (−1.79) | −2.68 (−7.82) | −0.33 (−0.55) | −1.38 (−2.34) | −0.21 |
| h0 (128) | −4.60 | −20.32 | −5.49 | −24.09 | −18.66 |

The erase term costs a further −1.5 to −2.9 decades at L = 64 in Arm A and −1.2 to −6 decades in
combo-7k, on top of decay. Even in the slowest heads, about 0.2–0.4% of the write survives to L = 64
in Arm A. Full wipes (some filler key at |k| = 256, keep = 0) are rare but not absent: in Arm A at L = 64, 4 of 96 block-heads wipe, with b1 h4 27%, b4 h4 29% and b5 h2 19% of (trial, mode) pairs, and b1 h0 5%. In combo-7k, 23 block-heads wipe, mostly the fast heads, peaking at b11 h1 23%. A slow head (h6/h7) wipes only once (b4 h7, 0.2%).

## Reading

1. **The 3-way erase trap is real but secondary here.** At |k| ≈ 20 the erase gate removes about 8%
   per step. That makes L = 64 retention 30–800× worse than decay alone. But L = 16 retention in
   the slow heads is still 25–30%.
2. **Addressing fails first.** The matched-minus-mismatched cosine is ~0 everywhere at L = 16,
   where retention is fine. So more retention alone cannot give recall: the read cannot tell which
   slot to look at.
3. **Write SNR is low.** Arm A has |k| ≈ 6–10% of range and no saturation, which fits Studio's third
   trap (tiny keys kill write SNR). combo-7k has larger keys, and they still carry no key identity.
