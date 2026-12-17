# Stage 2A gates: stopped at G0 again (S1 smoke hash)

Head `7beb955`, trainer `2307441970f8bfe5`, wick, 17 Dec 2026 UTC. Nothing was changed after the stop; the revised G5 has not run.

```
smoke s1 exit=0 BIT-EXACT file 2a233bef3fe05cef DIFFERENT from 404712997d015117
STOPPED: G0 smoke s1
```

## All 13 smokes repeated (read-only, `logs/smokeset/hashes.txt`)

| Smoke | Main (PR 23) | Rotor branch | Older binaries |
|---|---|---|---|
| plain, nts, exact, d1, d2, s2, v11b, v11c, v11e, v11f | 12 of 12 reference | 12 of 12 reference | |
| s1 | 20 reference, **5 `2a233bef`** | 11 reference, 14 `2a233bef` | v12: 21 / **4**; v11d: 21 / **4** |
| v11d | 11 reference, **1 `3c59f6ba`** | 0 reference, 12 `3c59f6ba` | (earlier: 3 of 12 on v11d's own) |
| v11a | 12 of 12 reference | 10 reference, **2 `47cfbbd8`** | not run |

- Each second file differs from the reference in exactly **1 byte** of about 8.9 million (S1: 200 vs 202; V11-A: 216 vs 214; V11-D: 24 vs 25).
- In every run, the train losses, the post-training val loss, the parity result (BIT-EXACT) and the parity checksum are identical to the reference. One printed number varies on its own: S1's val loss before training reads 8.4021 or 8.4022, on every binary and with either file.
- S1 and V11-D also give two outputs on main and on older accepted binaries. V11-A's second file was seen only from the rotor binary, 2 times in 12; main's 12 runs never gave it, which does not prove it cannot.
- The likely source is the float `atomicAdd` gradient sums, as for V11-D (not proven per byte).

## Proposed G0 rule

A legacy smoke passes when it exits 0, parity is BIT-EXACT, the parity checksum, the train losses and the post-training val loss equal the reference run's (S1's pre-training val loss varies in its 4th decimal on main too, so it is not compared), and its file is the reference file or differs from it in at most 1 byte. The reference files are main's runs above (`rotor-runs/smokeset/files`). Everything else in G0, and G1 to G8, stays as ruled.

The alternative, making the smokes deterministic, needs trainer changes outside Stage 2A.
