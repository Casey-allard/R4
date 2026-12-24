# UORL-H v1 Gate 2A — Pure Multi-Tiered `S³ ≅ SU(2)` Spherical Harmonics Report (ZERO Engram)

## Mandatory 3-Line North-Star Alignment Check
- **Pillars:** Advances **Pillars 1, 2, 3, 4, 5, and 6** (`Z/256Z` integer arithmetic + `2I` 9-class `S³ ≅ SU(2)` spherical harmonic character filter `L=1→2→4→8 + Sobolev` + trainable `isqrt`-renormalized Lie rotor + `S¹` Kuramoto clock + `V11-F` Q18 delta-rule memory + Multi-Tiered `Stage 3B` `R4-on-R4` + `SO(2)` `2I→2I×2I` + `uor-addr-tile4` + 256-cell CSR readout + `MTP-4` + Qwen4 top-32k `UORD v1` KL). **Engram is OFF.**
- **Classification:** **`NATIVE`** (pure multi-tiered spherical harmonic `.uor-lut` format committed as `--uorlh-canonical` at `ea7a6ab`; `FAST_S1_CSR2` reads **`124,416 B ≤ 131,072 B`** non-cache DRAM per token with `0` FP/softmax opcodes in WASM SIMD128).
- **Next native step:** Fix the 2 trainer nuances surfaced here (`--uorlh-canonical` resetting `SO(2)` `cb/cd` on `--resume`, and running a full 3,000-step `--s3-null permuted-class` training arm), then move directly to **non-abelian Wigner-D (`D^j_{m,m'}`)** + **`Cl(0,6)` 64-frame multi-tier weight reuse on Upper-R4** + real scale/tokens.

---

## Permanent Lock Verification (`ea7a6ab`)
- Committed and pushed `--uorlh-canonical` preset (`uor-r4-native/crates/uor-r4-cuda-train/src/main.rs`) plus Ban 6 in `docs/ARCHITECTURE_LOCK.md`, Law 0 in `AGENTS.md`, and Rule 0 in `.agents/plugins/r4-core/rules/AGENTS.md`.
- Every Gate 2A arm printed:
  `[UORLH-CANONICAL] Pure multi-tiered S^3 spherical harmonic preset active (L=1->2->4->8 + Sobolev + SO(2) 2I x 2I + Tile4 + V11-F + CSR2 + MTP4; Engram OFF)`
- `uorlh_prep` unit tests on `wick`: `3/3 PASS`; `uor-r4-cuda-train` release build clean at `ea7a6abfec8a824c8c58f650e9ddb0521cd38385`.

---

## Gate 2A — 3-Arm Pure Multi-Tiered `S³` Comparison (`3,000` steps = `12.29M` tok, RTX 4090, ZERO Engram)

All 3 arms ran with `--gate1 --uorlh-canonical --tier 6m --vocab-size 32768 --num-blocks 8 --shared-inter 384 --batch 16 --seq-len 256 --steps 3000 --eval-every 400 --lr 0.0008 --clip-norm 1 --distill-alpha 0.50 --distill-temp 1.0` on strictly disjoint 90/10 split (`Train=5,559,092`, `Val=617,676`; baselines `Uniform=10.397, Unigram=7.400, Bigram=4.435 Top1=22.45%`).

| Metric (step 3,000) | Gate 1 `Arm 0` (`L=1`, CE, ref) | Gate 1 `Arm 1` (`L=1`, KL `α=0.85`, ref) | `SH-1`: `Stage 3A split=1` + `L=1→8` | **`SH-2`: `Stage 3B (1,6,1)@8` + `L=1→8` (WIN)** | `SH-3`: `Stage 3B (1,7,0)@8` + `L=1→8` |
|---|---:|---:|---:|---:|---:|
| Engram | OFF | OFF | **OFF** | **OFF** | **OFF** |
| Avg active blocks/tok | `2.65` | `2.55` | `2.76` | `2.75` (exact `1+6/8+1`) | **`1.875`** (exact `1+7/8+0`) |
| Size (bytes) | `56,266,752` | `56,266,752` | `56,266,752` | `56,266,752` | `56,266,752` |
| Train speed (`tok/s`) / wall | `51,467` (`238.8s`) | `48,709` (`252.3s`) | `48,731` (`252.2s`) | **`64,584` (`190.3s`)** | **`69,332` (`177.2s`)** |
| `val_nll` | `5.8847` | `5.9087` | `5.8775` | **`5.7585`** | `5.7827` |
| `est_BPB` (vs Uni `2.807` / Bi `1.683`) | `2.232` | `2.242` | `2.230` | **`2.185`** (`-0.623` / `+0.502`) | `2.194` (`-0.613` / `+0.511`) |
| `Serve_Top1` (`n=64696`) | `19.66%` | `19.16%` | `19.83%` | **`20.70%`** | `20.13%` |
| `train_nll` (final) | `6.0151` | `5.5777` | `5.5610` | **`5.3837`** | `5.4127` |
| `CSR topk=2` `cell_recall` | `85.79% → 97.05%` | `78.88% → 95.07%` | `85.16% → 95.83%` | `87.01% → 94.82%` | `81.45% → 95.21%` |
| `MTP-EVAL TF` `primary_Top1` / `tok/cyc` | `18.12%` / `1.113` | `17.71%` / `1.109` | `18.30%` / `1.112` | **`20.42%` / `1.123`** | `19.41%` / `1.111` |
| `MTP-EVAL AR` (`192/192` exact) `tok/cyc` | `1.887` (`71` cyc) | `1.688` (`77` cyc) | **`1.903`** (`72` cyc) | `1.538` (`80` cyc) | `1.381` (`84` cyc) |
| `overflow_groups` / plane mismatches | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` |
| `GPU==CPU` == disk reload parity | diff hashes | diff hashes | diff hashes | **`0x15629ca552a5725b` (exact)** | **`0x55c34f7c844be177` (exact)** |
| `w_up_inj` (`rms` / `max|w|`) | N/A | N/A | N/A | `0.3756` / `0.8213` | `0.3973` / `0.9062` |
| Prose `collapsed` / `avg_bi_uniq` | `5/5` / `0.136` | `5/5` / `0.145` | `5/5` / `0.200` | `5/5` / **`0.319`** (`2.35×` vs Arm 0) | `5/5` / `0.238` |
| 30-task coding `pass@1` (`py/rs/js`) | `0/30` | `0/30` | `0/30` | `0/30` | `0/30` |

### Key Pure-`S³` Transitions Verified in Logs
- In **all 3 arms** (`sh1_s3a_l8.log`, `sh2_s3b161_l8.log`, `sh3_s3b170_l8.log`):
  - `[P2B-SO2  step= 301]` ramp start `(32768, 86)` → `[P2B-SO2  step= 600]` unitary complete `(23170, 23170)`.
  - `[P2B-GROW step= 400]` `S³ L_max: 1 → 2 (sobolev=true)` → `[P2B-GROW step= 900]` `2 → 4` → `[P2B-GROW step=1400]` `4 → 8`.
- **Gain vs Gate 1 `L=1` baselines (ZERO Engram):**
  - `SH-1` beats `Arm 0` (`-0.0072 NLL`) and `Arm 1` (`-0.0312 NLL`).
  - **`SH-2` beats `Arm 0` (`-0.1262 NLL`, `+1.04% Top1`), `Arm 1` (`-0.1502 NLL`, `+1.54% Top1`), and flat `SH-1` (`-0.1190 NLL`, `+0.87% Top1`) while running `1.33×` faster (`64,584` vs `48,731 tok/s`)!**
  - **`SH-3` runs `1.42×` faster (`69,332 tok/s`, `177.2s`) at only `1.875` active blocks/tok and still beats `Arm 0` (`-0.1020 NLL`) and `Arm 1` (`-0.1260 NLL`).**

---

## Equal-Byte `--s3-null` Check on Winning `SH-2` (`win_s3_*.log`)

Evaluated on `sh2_s3b161_l8.uor-lut` (`--steps 1 --lr 0.0 --s3-grow-steps 0,0,0 --stage3b-layout 1,6,1 --stage3b-stride 8`, `L_max=8`, temp output deleted):

| Control | `[VAL step=0]` NLL | `[S3-P13 step=1] grad_rotor` | `[S3-P13 step=1] grad_g` / `grad_c` | `[VAL step=1]` NLL |
|---|---:|---:|---:|---:|
| `null=none` (`win_s3_live_ctrl.log`) | `5.7583` | **`6.826e-2`** (`oh=4.093e-2, wrot=5.463e-2`) | `2.932e-3` / `8.977e-4` | `5.9179` |
| `null=permuted-class` (`win_s3_null_perm.log`) | `5.7583` | **`7.654e-9`** (`oh=2.147e-9, wrot=7.347e-9`) | `9.526e-3` / `1.019e-3` | `5.9177` |
| `null=shuffled-2i` (`win_s3_null_shuf2i.log`) | `5.7583` | `5.983e-2` (`oh=4.539e-2, wrot=3.898e-2`) | `3.758e-3` / `1.375e-3` | `5.9162` |

**Honest Findings / Bugs Caught:**
1. **`null=permuted-class` collapses `grad_rotor` by `8.9 million ×` (`6.826e-2 → 7.654e-9`)**, confirming the `2I` conjugacy-class character table directly routes gradient into the Lie rotor.
2. **Caveat:** `[VAL step=0]` stayed identical (`5.7583`) across all 3 because the 1-step check uses the resumed checkpoint's already-fitted `c[0..8]` table in forward eval without rebuilding a null training trajectory. A full 3,000-step `--s3-null permuted-class` training arm is needed to measure the end-to-end `val_nll` delta (not yet run).
3. **Confirmed `--resume` bug with `--uorlh-canonical`:** Passing `--uorlh-canonical` on `--resume` reset `moe_2i2i` `SO(2)` scales from `(23170, 23170)` back to `(32768, 0)` (seen in `[V10-EXPORT] ... moe_2i2i(cb=32768,cd=0)` in `win_s3_*.log`), which is why `[VAL step=1]` jumped from `5.7583 → 5.9179` even at `lr=0.0`. Fix: guard `moe_2i2i_delta_start` inside `gate1.rs` when resuming a checkpoint whose `SO(2)` ramp is already complete.

---

## Multi-Core CPU WASM SIMD128 Benchmarks (`cpu_sh{1,2,3}_*.log`, `loadavg=1.95→1.96`)

All 3 checkpoints verified **`exact=true` across `W=1,2,4,8`**, **`fp_core=0`**, **`fp_bar=0`**, `l2L3HotCoreBytes=3,404,232 B`, `engramLookupBytesPerToken=0`:

| Checkpoint | `dramReadBytesFullDepth` | `FAST_S1_CSR2` (`124,416 B ≤ 131,072 B`) | `FAST_S2_CSR4` (`W=8`) | `FULL` (`W=8`, no Stage 3A) |
|---|---:|---|---:|---:|
| `SH-1` (`Stage 3A split=1`) | `898,560 B` | `W=1: 4,838.57` / `W=2: 6,873.05` / **`W=4: 9,624.95`** / `W=8: 7,531.15` | `5,048.28` (`248,832 B`) | `3,735.08` |
| **`SH-2` (`Stage 3B (1,6,1)@8`)** | **`317,952 B`** (`2.83×` cut) | `W=1: 5,102.70` / `W=2: 8,054.73` / **`W=4: 9,710.71`** / **`W=8: 9,245.77`** | `3,920.65` (`152,064 B`) | `3,123.72` |
| **`SH-3` (`Stage 3B (1,7,0)@8`)** | **`221,184 B`** (`4.06×` cut) | **`W=1: 5,252.94`** / **`W=2: 8,097.88`** / **`W=4: 9,723.97`** / `W=8: 7,958.48` | **`5,304.89`** (`152,064 B`) | `3,938.15` |

- At `124,416 B ≤ 131,072 B` (`121.5 KiB/tok`), **`SH-2` hits `9,710.71 raw tok/s` (`W=4`) and `9,245.77` (`W=8`)** (`ref_mtp123=11,944`, `ref_mtp214=20,810`); **`SH-3` hits `5,252.94` on 1 core and `9,723.97 raw tok/s` at `W=4`** (`102.8 µs/tok`: `dense=16.1, moe=36.2, csr=3.8, glue=45.4`).
- *(Caveat: `dramReadBytesFullDepth` (`221,184` / `317,952` / `898,560 B`) and `dramReadBytesAtEarlyExit80` (`143,770` / `163,123` / `279,245 B`) still exceed `131,072 B`; only `FAST_S1_CSR2` (`124,416 B`) meets `≤ 128 KiB/tok`.)*

---

## Verbatim Greedy Prompt Completions (`eval_sh{1,2,3}_*.log`)

### `SH-2` (`Stage 3B (1,6,1)@8`, `collapsed=5/5`, `avg_bi_uniq=0.319`, `pass=0/30`)
- `"The quick brown fox"` → `":\n    \"\"\"\n    \"\"\"\n    \"\"\"\n    return \`n\` function should be a list of the \`n\` that takes a list of the \`n\` class.\n\n    \"\"\"\n    \"\"\"\n    retur"` (`bi_uniq=0.489`, `rep=24`, `1821.8 tok/s`)
- `"What is the capital of France?"` → `"\n    \"\"\"\n    \"\"\"\n    \"\"\"\n    \"\"\"\n    \"\"\"\n    \"\"\"\n    \"\"\"\n    \"\"\"\n    return a list of the \`n\` function should be a list of the \`n\` function "` (`bi_uniq=0.319`, `rep=32`, `2026.8 tok/s`)
- `"In mathematics, a prime number is"` → `" a list of the \`n\` and the \`n\` and \`n\` that takes a list of the \`n\` and the \`n\` and the \`n\` and the \`n\` class should be \`n\` and \`n\` that"` (`bi_uniq=0.340`, `rep=31`, `2078.9 tok/s`)
- `"def is_palindrome(s: str) -> bool:\n"` → `"    return 1\n    return 1\n                                      "` (`bi_uniq=0.149`, `rep=40`, `2124.2 tok/s`)
- `"function sumEven(arr) {\n"` → `"    }\n    }\n    }\n    }\n    }\n    return [\n    }\n    return (1) {\n    }\n    return 1\n    return 1\n    return 1\n   "` (`bi_uniq=0.298`, `rep=33`, `2048.7 tok/s`)

### `SH-1` (`avg_bi_uniq=0.200`, `collapsed=5/5`, `pass=0/30`) & `SH-3` (`avg_bi_uniq=0.238`, `collapsed=5/5`, `pass=0/30`)
- `SH-1` `"In mathematics, a prime number is"` → `" a list of the \`n\` that the \`n\` and \`n\` and the \`n\` that the \`n\` and the \`n\` and the \`n\` and the \`n\` and the \`n\` and the"` (`bi_uniq=0.234`)
- `SH-3` `"def is_palindrome(s: str) -> bool:\n"` → `"    \"\"\"\n    \"\"\"\n    return a list of the \`n)\n    \"\"\"\n    \"\"\"\n    return a list of the \`n)\n    \"\"\"\n    return a list of the \`n)\n    return a"` (`bi_uniq=0.255`)

---

## Honest Assessment & Next Pure Spherical-Harmonic Steps
1. **Pure multi-tiered `S³` (`SH-2`) clearly wins over both flat `Stage 3A` and `L=1`:** `-0.1502 NLL` vs `Arm 1`, `-0.1190 NLL` vs `SH-1`, `2.35×` bigram diversity vs `Arm 0`, `1.33×` faster training (`64,584 tok/s`), `2.83×` lower full-depth DRAM, and `9,710.71 raw tok/s` (`W=4`) on CPU WASM SIMD128 at `124,416 B ≤ 131,072 B`.
2. **Honest capability gap:** At `6M`-active / `12.29M` tokens (`3.2 min`), `val_nll=5.7585` is still `+1.324` above Bigram (`4.435`), `collapsed=5/5`, and `pass@1=0/30`.
3. **Immediate next pure spherical-harmonic milestones (no Engram):**
   - Fix `--resume` `SO(2)` ramp reset (`moe_2i2i_delta_start`) and run a full 3,000-step `--s3-null permuted-class` training arm on `SH-2` (~3.2 min) for an unassailable end-to-end `val_nll` causal delta.
   - Implement **non-abelian Wigner-D (`D^j_{m,m'}`)** + **`Cl(0,6)` 64-frame multi-tier weight reuse** on `Stage 3B` Upper-R4 (with per-tier dynamic `L=1` Lower / `L=8` Upper) so Upper-R4 gets deeper directional spherical-harmonic capacity at zero extra DRAM bytes.
   - Then scale width/depth/tokens (at `64–69k tok/s` on `wick`, `50M` tokens takes **~12 min**, `200M` tokens takes **~48 min**).
