# Trainer speed, v10 resume and a reusable gate runner: profile and plan for Studio approval

Written 17 Dec 2026. Nothing has been changed or trained. The profile used trainer `9e01658c2b40c230` (`main`, PR 23 source, `uor-r4-native` unchanged since `7681436`) on wick's RTX 4090, at mode 10, 6 × 2048, with V11-F's flags. Script: `profile.sh`. Raw nsys tables: `logs/*.csv`. Per-kernel table: `logs/per-step-ms.txt`.

## 1. Profile (ms per training step)

**Method.** Each dataset gets two nsys runs, stopped at step 30 and at step 90; the per-kernel difference is 60 steady-state training steps. Startup, the step-0 val pass and the export appear in both runs and cancel, and the window contains no diag or eval step.
- On prose, kernel time is **929 ms per step against 932 ms of wall time**. The GPU is busy for the whole step, so nothing is lost on the host.
- Memory copies take 0.9 ms per step.

| Group | Kernels | Prose (`clean_direct`) | Share | Recall data (V11-F's) | Share |
|---|---|---|---|---|---|
| **Routed experts, backward** | `h4_routed_experts_bwd_deq` | **400.1** | **43.1%** | 63.4 | 11.0% |
| Memory scan, backward | `hopf_qkn_seq_bwd_…_bias` | 139.6 | 15.0% | 139.7 | 24.1% |
| Memory scan, forward | `hopf_qkn_seq_fwd_…_bias` | 62.8 | 6.8% | 62.9 | 10.9% |
| Routed experts, forward | `h4_routed_experts_fwd_e8v10` | 57.5 | 6.2% | 58.2 | 10.1% |
| Other weight gradients (row reductions over tokens) | `ro_proj_grad` 57.0, `shared_expert_grad_down` 27.9, `_up` 15.4, `h4_content_router_grad` 24.8 | 125.1 | 13.5% | 124.3 | 21.5% |
| Input gradients | `shared_expert_bwd_dcarrier` 35.9, `v_proj_bwd_add` 23.3, `qk_proj_bwd_add` 11.2, `ro_proj_bwd_dcarrier` 1.0 | 71.4 | 7.7% | 70.8 | 12.2% |
| Optimizer | `adamw_ste_commit_v10` 41.4, `grad_sumsq` 4.9, `adamw_2bit` 0.5 | 46.8 | 5.0% | 38.8 | 6.7% |
| Readout | `full_readout_grad_voc` 7.9, `full_readout_fwd` 5.6 | 13.5 | 1.5% | 8.2 | 1.4% |
| Rest | pack, norms, router forward, projection forward, penalty | 12.4 | 1.3% | 12.6 | 2.2% |
| **Total** | | **929.1** | | **578.9** | |

Studio's 55.6% / 34.4% split matches the recall-data column, not prose: memory is 35.0% on recall data and 21.8% on prose.

## 2. Why throughput fell from 16.3k to 10.7k tok/s

**It is the data, not a regression.** One kernel accounts for it.
- `h4_routed_experts_bwd_deq` (`uor_r4_gate1.cu`, lines 2623–2748; the atomics are at lines 2711 and after) forms every expert weight gradient as an outer product, with one global `atomicAdd` per weight per token per routed expert.
- It skips a term when the upstream gradient satisfies `|g| ≤ 5e-4`.
- In V11-F's recall stream about 2.5% of positions carry loss, so almost every gradient is tiny and almost every atomic is skipped: 63 ms.
- In prose about 65% carry loss, so the atomics run and contend: 400 ms. That is a 6.3× gap from this one kernel; every other kernel differs by less than 9 ms.
- The cost also grows during training, as more gradients clear the threshold. The logged tok/s fell from 13.4k at step 100 to about 10.5k from step 2,000 on, and the real runs averaged 1.15 s per step against 0.93 s in the profile window. I attribute about 0.22 s of the late-run cost to this kernel; that is an estimate, to be measured in gate S5.

**The 21.4k and 32.6k figures are the trainer's own counting error.** `DONE TRAIN` divides `--steps × tokens per step` by the wall time, so a run stopped at half its schedule reports double. The real rates were 16.3k for V11-F on recall data and 10.7k to 11.0k for prose arms M and P.

## 3. A chunkwise parallel memory scan would change the math

The mode-10 memory step (`hopf_qkn_seq_fwd_body`, lines 3159–3306) is a delta rule. Each token:
1. reads the memory with an integer square root normalization;
2. forms `err = clamp(v − read, ±2048)`;
3. writes `clamp(decay(h) + (β·k·err) >> 6, ±HMEM_MAX)`.

The rounding shifts and clamps at every step make the recurrence order-dependent and non-associative. A chunkwise scan (the WY or DeltaNet form) cannot reproduce it bit for bit. Under "zero math change" the scan stays sequential in T and has to be made faster as a sequential kernel.

It is also badly under-occupied. One block per (row, head) means 6 × 8 = 48 blocks of 64 threads on 128 SMs, with three `__syncthreads` per token.

## 4. Part 1: CUDA speedup, in three stages

"Zero math change" here means two things:
- **Forward and export integer math stays bit-exact.** That covers GPU == CPU == disk parity, the legacy smokes and WO-04.
- **Backward float math keeps every term, mask and clamp,** including the `|g| ≤ 5e-4` skip and the ReLU gates. Only the float summation order changes. Today's backward already sums in nondeterministic `atomicAdd` order, so this adds no new kind of difference.

| Stage | Change | ms per step, prose (now → after) |
|---|---|---|
| **B1** | Routed-expert backward as a grouped GEMM: route lists sorted by expert, the same `|g| > 5e-4` mask applied to `g` first, then tiled FP32 GEMMs for dW_up, dW_down and d_in. No atomics. About 230 GFLOP per step. | 400 → ~40 (early); ~620 → ~40 (late) |
| **B2** | (a) The four row-reduction weight-gradient kernels become tiled FP32 GEMMs. (b) Routed-expert forward on INT8 tensor cores: E8 weights and int4 activations multiply exactly in int32, so the result is bit-exact. (c) AdamW commit vectorized. | 125 → ~30; 57 → ~15; 47 → ~20 |
| **B3** | (a) Memory scan: keep T sequential, but cut the per-token latency: keep k and q in registers, prefetch the next 32 tokens' inputs into shared memory, use one sync per token instead of three, and keep 64-bit products only where needed. (b) Run the weight-gradient GEMMs (off the critical path) on a second CUDA stream, alongside the scan backward. | 202 → ~120; hides ~50 more |

**Expected speed**, prose, 6 × 2048, mode 10. The baseline is the real runs' 1.15 s per step, including eval and diag:

| Build | s per step | tok/s | 5k steps | 10k steps | Speedup |
|---|---|---|---|---|---|
| Now | 1.15 | 10.7k | 96 min | 3.2 h | 1× |
| + B1 | ~0.57 | ~21.5k | ~48 min | ~1.6 h | ~2.0× |
| + B2 | ~0.35 | ~35k | ~29 min | ~58 min | ~3.3× |
| + B3 | ~0.22 | ~55k | ~18 min | ~37 min | ~5× (least certain) |

**Studio's ≥ 4× target needs B3.** B1 and B2 give about 3.3×, and after them the sequential scan is the floor, at about 40% of the step. The B3 figures are the least certain: 1.7× on a latency-bound kernel is an estimate, not a measurement. A larger batch would fill more SMs during the scan, but it changes training, so it is not in this plan.

## 5. Part 2: v10 resume, mid-run checkpoints, reusable gate runner

- **`--resume` for modes 7–10 from a v10 `.uor-lut`.** It decodes the E8 experts and keeps every memory weight: when resuming, it skips `to_v11b` and `to_v11c`. The recorded mode must equal `--mem-mode`, and an unrecorded or different mode is refused. The float shadows start from the integer weights, the AdamW moments start at zero, and the LR schedule starts at step 0 of the new run's `--steps`. All of this is stated in the log.
- **`--save-every K` (and `--save-at 500,1500,3000`).** Writes a full v10 export at those steps (`OUT.stepN.uor-lut`), with the same GPU == CPU == disk parity check as the final export.
- **Gate runner.** `experiments/wick-logs/gates/lib.sh` is one library of the checks written ad hoc in this week's scripts:
  - build;
  - legacy smokes under the G0 rule;
  - planted-defect wrapper;
  - WO-04 contract with its two planted defects;
  - trained-export sha256 check;
  - training with the NaN watch, parity and fuse totals;
  - recallprobe and kqprobe with their self-checks;
  - bar helpers.

  `gates/selftest.sh` runs every function on a known-good input and on a planted-bad one, and must report the expected pass or fail for each. Unit scripts then become a few lines; `mixcur.sh` is ported as the first user.

## 6. Gates

**Part 1 (each stage):**
- S1: all 13 legacy mode smokes are BIT-EXACT with GPU == CPU parity. For B2(b) the forward kernel changes, so the exported file must equal main's reference under the G0 rule.
- S2: `--fwd-check`, 40 cases × 50 repeats, is bit-identical.
- S3: a new `--grad-compare` mode (training only) runs the old and new backward on the same batch and weights, and every gradient tensor must agree within a relative max error of 1e-5. Planted defects, each of which must fail:
  - B1: drop the `|g| > 5e-4` mask;
  - B2(a): transpose one GEMM operand.

  If dropping the mask shifts the gradients by less than 1e-5, I will report that rather than claim the check can see it. The existing `--grad-check` (finite differences) must pass.
- S4: a 2,000-step prose run on the new build is within the old build's run-to-run gap on val NLL (|Δ| ≤ 0.01), with 0 NaN; fuse counts are reported.
- S5: re-profile at steps 31–90 and around step 2,000, with per-kernel ms against the targets above.
- S6: WO-04 12/12 with 0 skipped, on that run's export.

**Part 2:**
- R1: resume from `e-f10k` with 0 steps exports parity `0xbee16f5a6dd04a4d`, and the bytes equal `e-f10k`'s apart from the header's steps and val fields.
- R2: planted defects, each of which must fail R1 or be refused:
  - resume without skipping `to_v11c`;
  - resume with `--mem-mode v11e` on a mode-10 file.
- R3: `--save-every` on a smoke run leaves the final export equal to a run without it, under the G0 rule. Each step file passes GPU == CPU == disk parity and WO-04.
- R4: `gates/selftest.sh` gives the expected result on every case.

**One decision for Studio.** Once the backward changes (B1 onward), smoke runs can no longer match main's reference file in train NLL to 4 decimals, because the float summation order changes. Smoke forward and export stay bit-exact. I propose this rule for builds that change the backward:
- BIT-EXACT and the parity checksum hold;
- the smoke's train and val NLL fall within the old build's spread over 20 smoke runs.

S3 and S4 carry the backward equivalence.

## 7. Proposed PRs, in this order

1. **PR β: B1 alone.** One kernel, 43% of the step, about 2× on prose. It is the cleanest risk boundary: forward untouched; gates S2, S3, S4, S5 and S6, plus S1 under the new smoke rule.
2. **PR α: Part 2** (resume, save points, gate runner). Then run Two-Stage on it: 5,000 steps take about 48 min on the B1 build, against 96 min now.
3. **PR γ: B2 and B3.** More files and more risk; its own gates.

I would do β and α one after the other, because both edit `gate1.rs`. Work time:
- β: about a day of kernel work plus the gates;
- α: about half a day;
- γ: 2–3 days.
