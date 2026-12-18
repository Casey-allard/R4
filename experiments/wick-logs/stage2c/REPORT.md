# Stage 2C Report — Structured Lie Growth (`2T -> 2I`, `M=4 -> 9 -> 16`) & `Cl+(0,6)` 64-Frame Holonomy

**Branch:** `stage2c-lie-holonomy` (archived unmerged on `origin`; `main` stays untouched at `b7f4c7c`)
**Hardware:** `wick` RTX 4090 (`sm_89`), `uor-hopf-6m`, `clean_direct` (`batch=6`, `seq_len=2048`, `mode 10` / V11-F, `e8v10` `2.75 bpw`)
**Script & Logs:** [`run_stage2c.sh`](run_stage2c.sh), [`logs/stage2c.log`](logs/stage2c.log), [`logs/A0.log`](logs/A0.log)..[`logs/B2.log`](logs/B2.log)

---

## Executive Verdict

All 7 Stage 2C arms completed cleanly in `1h 1m 42s` (`0` NaNs, all `4` exportable checkpoints `A0..A3` pass `GPU == CPU == disk` parity and **`WO-04` browser contract `12/12`**, `0` skipped). Both pre-registered Stage 2C performance hypotheses **failed** on `clean_direct` (`6 × 2048`), so **`stage2c-lie-holonomy` is archived unmerged** while keeping `main` clean:

- **Part 2C-A (Structured Lie Growth):**
  - **Harmonic degree growth `M = 4 -> 9 -> 16` (`A2`):** Genuine kernel speedup in early phases (`59.2k tok/s` at `M=4`, `55.2k tok/s` at `M=9`, overall `51,539 tok/s` = **`-7.2%` wall time** vs `A0`'s `47,839 tok/s`), smoothly closing `~89%` of its step-500 deficit once unlocked (`4.3313 -> 4.3293` at 500, `3.7495 -> 3.7467` at 1000) to finish at **`3.3093`** (`2.571 BPB`, only `+0.0087` behind `A0`'s `3.3006`). However, it misses both equal-or-better BPB and the `>= 20%` GPU-hour reduction bar.
  - **`2T (24) -> 2I (120)` coset split (`A1`):** Function-preserving split at step `1000` works cleanly (`3.7537 -> 3.7772`, `+0.0235`; `H4_alive` expands from `24.0/24` to `119.9/120` and outperforms static `24`-expert control `A4` by `-0.0133`), but trails `A0` (`120` from step `0`) by **`+0.0401` NLL** (`3.3407` vs `3.3006`) and delivers **no Phase-1 GPU wall speedup** (`48,101 tok/s` for `24` experts vs `47,839 tok/s` for `120`) because B1/B2/B3 already bucket active routes (`2 * N` total).
- **Part 2C-B (`Cl+(0,6)` 64-Frame Holonomy):**
  - Exact `Cl+(0,6)` causal frame transport (`B1`, `0` cocycle violations) scored **`3.3168` (`2.577 BPB`)** vs shuffled-frame equal-budget null (`B2`, `12,090` violations) **`3.3184` (`2.578 BPB`)** — a `-0.0016` noise difference — and both trailed unrotated `A0` (`3.3006`) by `+0.0162` / `+0.0178` NLL.

---

## Pre-Flight Verification (`3e73318`)

- **Core tests:** `cargo test -p uor-r4-core` — `86/86` pass (including `stage2c_cl06_pull_action_is_exact_orthogonal_representation` and `stage2c_wgate_coset_rotation_identity_and_distinct_children`).
- **CUDA compile & `ptxas -v`:** `0` compiler warnings; all 10 new kernels (`hopf_qkn_m10_{prep_kq,seq_fwd_scan,seq_bwd_scan,bwd_kq_post}_{m4,m9}`, `cl06_frame_permute_k_kernel`, `cl06_frame_unpermute_dk_kernel`) report **`0 bytes spill stores, 0 bytes spill loads`** and `0` barriers.
- **Check 1 (Flags OFF zero-regression):** `0`-step `V11-F` resume reproduces `parity=0xbee16f5a6dd04a4d`, `val NLL=2.3175`, byte-identical weights; step-1 `--grad-compare` on `clean_direct` passes with `0` bit mismatches across `132` B3 lines (`worst atomic rel=1.078e-7`, `cos=1.000000000`), `0` across `243` B2 lines, and `B1 worst rel=1.327e-7`.
- **Checks 2–4 (Feature smokes + `WO-04`):** `2T -> 2I` split delta `-0.0080` (`WO-04 12/12`), `4 -> 9 -> 16` deltas `+0.0026`/`+0.0002` (`WO-04 12/12`), `Cl+(0,6)` exact `0` violations vs shuffled `251` violations (`0` NaNs).

---

## Main Ablation Results (`clean_direct`, 2,000 of 20k Schedule)

Common flags: `--gate1 --tier 6m --lr 0.0020 --clip-norm 1e30 --carrier-exact-bwd --norm-true-scale --weight-code e8v10 --mem-mode v11f --w-sh-out-init-q10 2048 --batch 6 --seq-len 2048 --steps 20000 --stop-at-step 2000 --eval-every 250 --diag-every 100 --mid-norm-penalty 4 --conv-gain-max 1.20`.

| Arm | Configuration | Step-2000 Val NLL | vs `A0` | `est_BPB` | `Serve_Top1` | Speed | Wall Time | `dhmem / d_qk` | `WO-04` / Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`A0`** | Full `120` experts, `M=16` | **`3.3006`** | `0.0000` | **`2.564`** | **`36.89%`** | `47,839 tok/s` | `513.7s` | `0 / 1` | `12/12` (`0x18545d0003472cf6`) |
| `A1` | `2T(24) -> 2I(120)` coset @ `1000` | `3.3407` | `+0.0401` | `2.595` | `36.37%` | `47,340 tok/s` | `519.1s` | `0 / 0` | `12/12` (`0x721771e52bd97c00`) |
| `A2` | Harmonic `M=4 -> 9 -> 16` @ `500,1000` | `3.3093` | `+0.0087` | `2.571` | `36.69%` | `51,539 tok/s` | `476.8s` | `0 / 2` | `12/12` (`0x7cc2d69d44c55fe3`) |
| `A3` | Combined (`2T->2I` + `4->9->16`) | `3.3529` | `+0.0523` | `2.605` | `36.17%` | **`52,206 tok/s`** | **`470.8s`** | `0 / 8` | `12/12` (`0x5e52d8284e25f940`) |
| `A4` | Flat-24 control (`24` experts, `M=16`) | `3.3540` | `+0.0534` | `2.606` | `36.14%` | `48,101 tok/s` | `510.9s` | `0 / 1` | training-only |
| `B1` | `Cl+(0,6)` exact (`4` heads) | `3.3168` | `+0.0162` | `2.577` | `36.77%` | `47,770 tok/s` | `514.5s` | `0 / 2` | training-only |
| `B2` | `Cl+(0,6)` shuffled null (`4` heads) | `3.3184` | `+0.0178` | `2.578` | `36.62%` | `47,807 tok/s` | `514.1s` | `0 / 1` | training-only |

### Validation Loss & Wall-Clock Trajectories

| Step | `A0` (Baseline) | `A1` (`2T->2I`) | `A2` (`4->9->16`) | `A3` (Combined) | `A4` (Flat-24) | `B1` (`Cl06 exact`) | `B2` (`Cl06 shuf`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `250` | `5.0162` (`64.25s`) | `5.1535` (`65.12s`) | `5.0572` (`52.62s`) | `5.1897` (`50.12s`) | `5.1539` (`65.11s`) | `5.0242` (`64.49s`) | `5.0286` (`64.37s`) |
| `500` | `4.2546` (`128.81s`) | `4.3405` (`129.47s`) | `4.3313` (`105.37s`) | `4.4174` (`100.08s`) | `4.3392` (`129.43s`) | `4.2736` (`129.14s`) | `4.2736` (`128.95s`) |
| `750` | `3.9096` (`192.77s`) | `3.9721` (`193.84s`) | `3.9621` (`162.53s`) | `4.0290` (`155.15s`) | `3.9748` (`193.68s`) | `3.9404` (`193.26s`) | `3.9378` (`193.21s`) |
| `1000` | `3.7007` (`256.83s`) | `3.7537` (`257.55s`) | `3.7495` (`219.01s`) | `3.8034` (`209.07s`) | `3.7539` (`257.43s`) | `3.7341` (`257.48s`) | `3.7329` (`257.45s`) |
| `1250` | `3.5494` (`320.95s`) | `3.5998` (`325.55s`) | `3.5724` (`284.01s`) | `3.6220` (`277.67s`) | `3.6016` (`321.26s`) | `3.5800` (`321.70s`) | `3.5813` (`321.54s`) |
| `1500` | `3.4575` (`385.17s`) | `3.5023` (`390.18s`) | `3.4698` (`348.26s`) | `3.5161` (`342.15s`) | `3.5053` (`384.80s`) | `3.4840` (`385.99s`) | `3.4828` (`385.69s`) |
| `1750` | `3.3756` (`449.42s`) | `3.4206` (`454.60s`) | `3.3837` (`412.54s`) | `3.4296` (`406.48s`) | `3.4279` (`447.90s`) | `3.3948` (`450.20s`) | `3.3957` (`449.79s`) |
| `2000` | `3.3006` (`513.67s`) | `3.3407` (`519.10s`) | `3.3093` (`476.79s`) | `3.3529` (`470.71s`) | `3.3540` (`510.87s`) | `3.3168` (`514.42s`) | `3.3184` (`514.01s`) |

### Transition & Holonomy Receipts
- `A1` split (`1000`): `2T(24) -> 2I(120) val NLL 3.7537 -> 3.7772 (delta=+0.0235)`; `H4_alive` `24.0/24 -> 119.9/120`.
- `A2` harmonic (`500`, `1000`): `4 -> 9` `4.3313 -> 4.3293 (delta=-0.0021)`; `9 -> 16` `3.7495 -> 3.7467 (delta=-0.0028)`.
- `A3` combined (`500`, `1000`): `4 -> 9` `-0.0025`; `2T -> 2I` `+0.0144`; `9 -> 16` `-0.0024`.
- `B1` vs `B2` holonomy: `B1` had `0` parallel-transport violations; `B2` had `12,090` violations (`B1 - B2 = -0.0016`, within run noise, and both `+0.016..0.018` worse than unrotated `A0`).

---

## Grading of Pre-Registered Stage 2C Bars

| Bar | Outcome | Evidence |
|---|---|---|
| `Bar 2C-A1` (`>= 20%` fewer GPU-hours at equal/better BPB) | **FAIL** | Fastest arm `A3` cut wall time `-8.4%` (`470.8s` vs `513.7s`) at `+0.0523` worse NLL; `A2` cut `-7.2%` (`476.8s`) at `+0.0087` NLL. |
| `Bar 2C-A2` (`A1` `2T->2I` matches `A0` & beats `A4`) | **FAIL** | Beats `A4` (`3.3407` vs `3.3540`, `-0.0133`), but trails `A0` (`+0.0401`) with no Phase-1 speedup. |
| `Bar 2C-A3` (`A2` `4->9->16` matches `A0`) | **FAIL (close)** | Trails `A0` by `+0.0087` NLL (`2.571` vs `2.564 BPB`) in `7.2%` less time. |
| `Bar 2C-B1` (`Cl+(0,6)` exact beats `A0` and shuffled `B2`) | **FAIL** | `B1 = 3.3168` vs `B2 = 3.3184` (`-0.0016`), both worse than `A0 = 3.3006`. |
| `Bar 2C-I` (Integrity, parity, `WO-04`) | **PASS** | `0` NaNs; `WO-04 12/12` on `A0..A3`; `0` spills; flags-OFF `--grad-compare` `0` exact mismatches. |

---

## Key Takeaways for Stage 3 (`R4-on-R4`)

1. **B3 MoE bucketing already neutralizes `2T -> 2I` expert-count cost:** Because active tokens route to `2` experts regardless of `E`, reducing `E = 120 -> 24` saves `< 0.6%` GPU time (`510.9s` vs `513.7s`). Real GPU-hour wins must come from **cutting active per-token work** (Stage 3A spatial `φ`-scale early exit + Stage 3B chunk-rate Upper R4 planner) rather than fewer inactive experts.
2. **Harmonic degree specialization (`m4`/`m9` -> `m16`) is a real, clean primitive:** Keeping `active_modes = 4` speeds full `uor-hopf-6m` training by `~23%` (`59.2k` vs `47.8k tok/s`) with `0` spills and `-0.002` smooth unlocking, making it directly useful inside Stage 3A's fast `L=1` trunk vs conditional `L=4` specialist path.
3. **`Cl+(0,6)` frame holonomy hurts unaligned next-token prose:** Rotating associative keys on every token scatters key-value similarity unless paired with task/structure-aligned transitions (which `B1` vs `B2` proved clearly against `A0`).
