# B1: routed-expert weight gradients as a grouped matrix product

Studio rulings, 17 Dec 2026: on PR 26 (order Part 2, then B1, then Two-Stage, then B2/B3, with the gate rule for
backward-kernel speedups) and on PR 27 ("Start B1 immediately under our approved PR #26 gate rules … Also include the
proper fix for the rare resumed-export overflow-count refusal you noted. Merge B1 once all gates pass.").

## Result

GATES_RESULT_PLACEHOLDER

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
