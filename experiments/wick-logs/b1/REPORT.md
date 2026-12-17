# B1: routed-expert weight gradients as a grouped matrix product

Studio rulings, 17 Dec 2026: on PR 26 (order Part 2, then B1, then Two-Stage, then B2/B3, with the gate rule for
backward-kernel speedups) and on PR 27 ("Start B1 immediately under our approved PR #26 gate rules … Also include the
proper fix for the rare resumed-export overflow-count refusal you noted. Merge B1 once all gates pass.").

## Result

**B1_GATES_PASS** at 0758784 (wick, RTX 4090, 17 Dec 22:23–23:26 UTC; `logs/gates/b1.log`). Main = origin/main 6bd3117.
Training throughput on arm P's prose run (6 × 2048, mode 10, e8v10): **21,203 train tok/s vs main 11,172 (1.90×)**.

The first gate run (at 3b47fba) stopped at O1. The check compared the header's recorded val NLL (bytes 84–87), which
legitimately differs: ovfcraft copies V11-F's 2.3175, while the export records 2.3182, measured on the crafted weights.
The weights were identical. Studio approved five gate-script fixes with no trainer change. The rerun at 0758784 used
the same trainer source; the trainer binary hash 0a3e8bb8c1245166 is the same in both runs (`logs/gates/b1-first-run-3b47fba.log`).

| gate | bar | result |
|---|---|---|
| P0 | clean HEAD on origin/main; builds; gate self-test | pass; self-test 41 ok, 0 bad |
| S1 | 13 legacy smokes keep main's reference files | 13/13 |
| S2 | fresh e8v10 smoke: 0 stray, GPU == CPU == disk | parity 0x0da788b983189f2d, 368,640 groups = Q(shadow), 0 stray |
| R1 | 0-step V11-F resume bit-exact; WO-04; main identical | parity 0xbee16f5a6dd04a4d, val 2.3175, weights = file, WO-04 12/12 (0 skipped); main's trainer: same parity, step-0 VAL line and weights |
| G1 | rel L2 ≤ 1e-5, cos ≥ 0.999999 on grad_up and grad_down; d_carrier and d_gate_diff bit-identical | prose: 12 blocks, worst 1.318e-7, cos 1.000000000, 0 mismatches; recall: 1.014e-7; smoke shape: 5.736e-8. The parser rejects inf, NaN and missing fields |
| G2 | planted defect must fail G1 | last partial tile dropped: rel L2 7.58e-2, caught; reported only: 5e-4 mask dropped: rel L2 6.21e-4, caught |
| O1 | main refuses the crafted file; B1 exports it unchanged | main: REFUSED, 120 groups; B1: weights equal the crafted file, parity 0x8f8c12810e10ebf4, "120 raw-G overflows on groups this run never trained" |
| O2 | 1 step from the crafted file exports | exports; 13 of 120 crafted groups untrained and exempt; the other 107 were trained and none overflowed (the training commit clamps shadows to ±1.0 / ±0.75, which is the likely reason) |
| O2b | planted: shadows 1 ulp from the decoded weights must be refused | REFUSED, 120 exported groups |
| C1 | each B1 step-20 smoke val within max(main 20-run spread, 0.002) of main's mean | main mean 8.17177, spread 0.0040 → tolerance 0.0040; B1 mean 8.17320, 0 of 20 outside |
| N1 | B1 val at step 2000 ≤ main + 0.005 | B1 3.3022 vs main 3.3008 (bar 3.3058); arm P logged 3.3004; dhmem fuse 0 / 0 |

N1 val trajectory (main | B1): step 250 5.0175 | 5.0178; 500 4.2573 | 4.2551; 1000 3.7013 | 3.7006;
1500 3.4561 | 3.4573; 2000 3.3008 | 3.3022.

C1 step-20 train NLL (reported, no bar): main mean 8.14112, spread 0.0049; B1 8.14160, spread 0.0000. All 20 B1 smokes
gave the same train NLL. At the smoke size, the atomics that remain in other kernels did not change the step-20 train or val NLL at 4 decimals.

## What changed

**Kernels** (`cuda/uor_r4_gate1.cu`, weight codes 1–3 only; weight code 0 keeps its kernel):

- `h4_routed_experts_bwd_deq_prep_kernel` is `h4_routed_experts_bwd_deq_kernel` with its two atomicAdd loops removed.
  Every other line is unchanged, so `d_carrier` and `d_gate_diff` are bit-identical. For each route m = 2n + k it
  writes three rows with the old loops' masks applied element by element:
  - `gd_rows[m][i]` = g = d_carrier·wf when |g| > 5e-4, else 0;
  - `gu_rows[m][r]` = s_dhid[r] when |s_dhid[r]| > 5e-4, else 0;
  - `hq_rows[m][r]` = s_hq[r].

  The old loops also skipped s_hq ≤ 0 and s_act = 0. Those terms are 0, so skipping them changed nothing.
- `expert_route_count/scan/scatter_kernel` bucket the routes by expert with a stable counting sort (chunks of 256
  routes, one thread per chunk). Within each expert the routes stay in their original order, so the sums below do not
  vary from run to run.
- `expert_grad_gemm_kernel` is a tiled FP32 grouped matrix product: 64 × 64 output tile per block, 4 × 4 per thread,
  16 routes per shared-memory stage. It **stores** each output once, with no atomics:
  - `grad_down[e] = Σ_m gd_rows[m]ᵀ hq_rows[m]`;
  - `grad_up[e] = Σ_m gu_rows[m]ᵀ (act_i8[m/2] / 3)`.

  It needs d_model and expert_inter to be multiples of 64 and at most 256 experts. Both tiers pass (6m: 512/192;
  smoke: 256/64), and the trainer refuses any other shape.

**Trainer** (`src/gate1.rs`, `src/main.rs`):

- `launch_expert_bwd_b1` replaces the single launch.
- `--grad-compare` (training only): at step 1, every block also runs the old kernel on a copy of `d_carrier`, into
  scratch gradients. It prints `[GRAD-COMPARE]` with grad_up and grad_down relative L2 and cosine, and bit mismatches
  for d_carrier and d_gate_diff.

**Resumed-export overflow count** (`export_v10`). Before: the export refused when any group's shadow re-quantized
past raw G 32767, and on a resume that count also covered groups still holding the file's planes. Now overflow is
counted on every group this run trained. A group that was never trained keeps the file's planes, and its shadow is
still, bit for bit, the weights decoded from them (G·W̃·2⁻¹⁹, the resume's starting value). Such a group's overflow
belongs to the file: it is reported, not refused, and the group is exported as the file's own planes. A trained
group counts even if its clamped re-quantization lands back on the file's planes. The count comes from
re-quantizing the matrix once more with the untrained groups' shadows zeroed, which only happens when a matrix has
overflows. Fresh runs are unchanged.

**Fixture**: `b1/ovfcraft` writes a copy of a v10 file in which group 0 of every expert's up matrix in one block is set
to G 32767, q1 15, idx2 = idx1. The group stays canonical and in range, and its decoded weights re-quantize to raw
G ≈ 1.5 × 32767.

## Speed (nsys, 6 × 2048, mode 10, e8v10, 60 steps)

| GPU ms/step | prose (clean_direct) | recall (16–512) |
|---|---|---|
| all kernels, main (PR 26 profile) | 929 | 579 |
| all kernels, B1 | 570 | 553 |
| routed-expert backward, main | 400.1 | 63.4 |
| routed-expert backward, B1 (prep + GEMM + bucketing) | 42.6 (36.1 + 5.1 + 1.4) | 38.9 (32.4 + 5.1 + 1.4) |

The prep kernel now dominates what is left of the routed backward: it computes d_hidden (a d × inter dot per route)
and d_in. The next biggest kernels are unchanged: the qkn scan backward (139 ms) and forward (63 ms), the e8v10
expert forward (57 ms) and `ro_proj_grad` (57 ms). B2/B3 target those.

## Finding outside B1: one resumed step drops recall val from 2.32 to 5.02 (main and B1 alike)

From V11-F (e-f10k, stamped) on the recall data, `--steps 1 --eval-every 1`:

| trainer | lr | step-0 val | step-1 train NLL (before the update) | step-1 val | exported parity |
|---|---|---|---|---|---|
| main 6bd3117 | 0.002 schedule (step-1 lr 0.0004) | 2.3175 | 1.5893 | 5.0154 | 0x285a780ea4a052bc |
| B1 | same | 2.3175 | 1.5893 | 5.0147 | 0x285a780ea4a052bc |
| main | 1e-9 | 2.3175 | 1.5893 | 5.0155 | — |

The jump is the same at lr 1e-9, so it does not come from the size of the update. It comes from what the first step's
commit does to the weights. Three candidates, not yet separated:

1. **The first commit re-quantizes every trained expert row from its decoded shadow.** After one step, 4,099,609 of
   4,423,680 expert groups equal Q(shadow) rather than the file's planes. Q(decode(planes)) is not the identity:
   39.7% of groups do not round-trip, as measured in Part 2.
2. **The ternary weights' float shadows start from the integer weights**, and the first commit re-derives the row
   scales and codes from them.
3. **The router EMA starts fresh on resume.**

The commit also clamps each expert shadow to ±min(4, max_row_scale/256): 1.0 for up, 0.75 for down.

Why it matters: the Two-Stage run resumes from e-f10k, so it would start from a model whose recall loss is 5.0, not
2.3, and its recall-retention bars would measure recovery from this jump rather than retention.

Studio's ruling on the B1 stop: "Hold Two-Stage after B1 merges—do not launch it yet … once B1 is merged, stop for Studio
so we can rule cleanly on handling that shock (e.g., training-only float-shadow checkpoint vs moving straight to B2
first)."

## Two-Stage prose bar (for the record)

Studio's updated bar is Two-Stage@5000 ≤ P@5000 + 0.015. Arm P's logged step-5000 val
(`mixcur-runs/e-p.log`, PR 25) is **2.9495**, so the bar is **≤ 2.9645**. Step 5000 is a quarter of the way through P's
20,000-step schedule.

## Logs

- `logs/gates/b1.log`: the gate log.
- `*.compare.txt`: every `[GRAD-COMPARE]` line.
- `o1-*`, `o2*`, `r1-zero*`, `n1-*`: the gates' trainer lines.
- `c1-step20-*.tsv`: the 20 + 20 smoke values.
- `logs/profile/`: the nsys kernel sums.
- `logs/resume-shock/`: the one-step resume runs.

## Known gaps (from the exact-head review, PASS WITH NITS)

- G1's parser self-check edits `cos=` to NaN, which the cosine bar alone would also reject. No self-check covers a NaN in
  `rel_l2=`. The parser itself rejects it, because its regex accepts only finite unsigned numbers.
- If the O2b or G2 planted build fails, `g_stop` exits before cleanup and leaves the throwaway worktree and plant target
  behind. The next run removes them.
- Not re-checked by the reviewer: the speed table, the resume-shock table's B1 and lr 1e-9 rows, and the 4,099,609 /
  4,423,680 group count. These come from `logs/profile/` and `logs/resume-shock/`.
