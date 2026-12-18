# B2: tiled weight gradients, INT8 tensor-core expert forward, split optimizer commit

Studio rulings, 17–18 Dec 2026: on PR 28 ("Move to B2 first (tiled matrix products for the remaining weight gradients,
bit-exact INT8 Tensor-Core expert forward, and faster optimizer step—targeting `~3.3×` total speedup over pre-B1
`main` …)"), then the two B2 rulings after the X2 stop (fix the commit row condition; 20-step X2 on recall and prose;
G1, G2 with a planted commit defect, C1, N1; merge, verify fresh main, leave wick idle).

## Result

**B2_GATES_PASS** at 0a17bc1 (wick, RTX 4090, 18 Dec 01:59–02:44 UTC; `logs/gates/b2.log`). Main = origin/main 2287064,
which has B1 and no trainer change since 9077a34. Training throughput on arm P's prose run (6 × 2048, mode 10, e8v10):
**32,854 train tok/s vs main 21,262 (1.55×)**; against pre-B1 main's 11,172 that is **2.94×**, short of the ~3.3× target.

Every kernel B2 replaces keeps the old kernel's per-output summation order, skip conditions and float expressions; only
memory reuse changes. The trainer's `--grad-compare` runs the old kernel on copies of the same inputs and prints one
`[GRAD-COMPARE-B2]` line per replaced output (3 + 20 per block: 243 lines on the 6m tier, 123 on the smoke tier). Every
line in every gate run shows 0 differing bits.

| gate | bar | result (`logs/gates/b2.log`) |
|---|---|---|
| P0 | clean HEAD on origin/main; builds; gate self-test | pass; self-test 41 ok, 0 bad |
| S1 | 13 legacy smokes keep main's reference files | 13/13 (s1 and v11d: the 1-byte tolerance lib.sh already allows) |
| S2 | fresh e8v10 smoke: 0 stray, GPU == CPU == disk | parity 0x0da788b983189f2d, 368,640 groups = Q(shadow), 0 stray, 0 overflow |
| X1 | the same smoke on main: same parity, VAL line, weights | byte-identical weights, same step-20 VAL line |
| R1 | 0-step V11-F resume bit-exact; WO-04; main identical | parity 0xbee16f5a6dd04a4d, val 2.3175, weights = file, WO-04 12/12; main: same parity, VAL line, weights |
| X2 | see "X2" below | prose and recall: 4,860 compare lines over 20 steps, 0 differing bits; 10 steps: main twice and B2 byte-identical (prose parity 0x2a2de4b783a48c80, recall 0x9a829f27434bf9b3) |
| G1 | step-1 compares 0 bits; B1's rel L2 ≤ 1e-5, cos ≥ 0.999999 | prose, recall: 243 lines, 1,105,481,728 values, 0 differing; smoke shape: 123 lines, 0 differing; B1 worst rel L2 1.312e-7 / 1.014e-7 / 5.749e-8. The parser rejects a 1-bit mismatch, an empty count, a missing field and a missing line |
| G2 | planted defects must fail G1 | INT8 forward skips each expert's last partial tile: caught (21,099,498 values differ); tiled reductions drop negative terms: caught (6,749,076); **commit quantizes the wrong rows: caught (184,612,137)** |
| C1 | each B2 step-20 smoke val within max(main 20-run spread, 0.002) of main's mean | main 8.17320, spread 0.0000 → tolerance 0.0020; B2 8.17320, 0 of 20 outside; 20 of 20 B2 exports byte-identical to main's |
| N1 | B2 val at step 2000 ≤ main + 0.005; B2 ≥ 1.5× main's tok/s | B2 3.3016 vs main 3.2992 (bar 3.3042); 32,854 vs 21,262 tok/s (1.55×); dhmem fuse 0 / 0; step-2000 weights not byte-identical (main's own atomics, see X2) |

## The commit row condition (Studio's item 1)

Main's commit, `adamw_ste_commit_v10_kernel`, returns before both the update and the re-quantize when a row's Σ|g| is 0:

```
if (s_red[0] == 0.0f) return;          // no m/v/shadow update, no re-quantize
```

So on main a zero-gradient row's shadow does **not** change that step (no momentum or weight-decay update either), and
its planes are not re-quantized. B2's split does the same: `adamw_v10_update_kernel` is that code unchanged and records
`row_touched[r]`; `e8v10_quantize_rows_kernel` skips the rows the update skipped. Re-quantizing every row would make B2
differ from main: rows main leaves untouched keep the planes they were resumed with, which need not equal Q(shadow).
Evidence that the split already matches main:

- the commit compare (all eight buffers: shadow, m, v, deq, idx, q, g, overflow) is 0 bits at every one of 20 steps on
  prose and on recall (`--grad-compare-steps 20`, X2);
- B2 and main exports are byte-identical after 1, 2, 5, 10, 11, 13 and 15 recall steps (`logs/bisect.txt`), and the
  plane counts ("equal Q(shadow)" / "keep the resumed file's planes") match at each;
- the planted defect that quantizes the opposite rows is caught (G2 commitrows).

No change was made to the commit.

## X2: why 10-step byte identity plus 20 steps of per-step compares

The first B2 gate run's X2 compared B2 and main after 100 steps and stopped. Both multi-step bars against main turned out
to be unreliable because **main itself is not repeatable**: its trunk gradients use float `atomicAdd`
(`grad_w_sh_q`, `grad_w_sh_k`, `grad_w_conv`, `grad_w_sh_out`; `uor_r4_gate1.cu` lines 1486–1501, 1677–1697,
3588–3592), which B2 runs unchanged. Measured on wick:

- prose (clean_direct) from V11-F, 50 steps: two main runs give val NLL 5.6734 and 5.6730; B2 5.6740 and 5.6725;
- recall (recall-interleaved-16-512) from V11-F: two main runs stopped at step 17 differ in 462,656 bytes; at step 19
  they agreed; one pair of 20-step main runs agreed while B2 did not.

A 20-step "byte-identical to main" bar therefore fails at random whatever B2 does. X2 tests the same thing in two parts
that cannot pass by luck: (a) 20 steps with `--grad-compare-steps 20`, where at every step each replaced kernel is
compared with the old kernel on that step's inputs (4,860 lines, all 0 bits, on prose and on recall); (b) 10 steps on
main twice and on B2, requiring main's two runs to agree (else the gate stops as an instrument fault) and B2 to equal
them byte for byte, with the same parity and VAL line.

The literal 20-step test was also run, three times on each trainer (`logs/x2-20step-repeats.txt`). Prose: all six runs
byte-identical (val 6.6398, parity 0xf87b81dcd169d09e). Recall: main itself gave two outcomes, 4.9446 (m1, m2,
parity 0x97ce…) and 4.9498 (m3, 0x217b…); B2 gave 4.9498 (b1, byte-identical to m3), 4.9446 (b3, byte-identical to m1
and m2) and 4.9501 (b2). So B2 reproduces each of main's outcomes byte for byte; which one a run lands on is decided by
main's float atomics, not by B2.

## What changed

**Kernels** (`cuda/uor_r4_gate1.cu`; the old kernels stay for `--grad-compare` and for shapes past the new limits):

- **(a) Weight-gradient reductions.** `seqred_tile_body<MODE, BM>` tiles ro_proj, W_Q/W_K/W_V, shared up and down, and
  the readout (+ bias) gradients: 64×64 or 32×32 output tiles, 256 threads, tokens staged through shared memory; each
  output keeps one accumulator over tokens in increasing order with the old skip rule. `h4_router_grad_bucketed_kernel`
  walks each expert's own routes (the B1 buckets) instead of all tokens.
- **(b) INT8 tensor-core expert forward.** Each decoded v10 weight is exactly G·w8 (G the 64-group's u16 scale,
  |w8| ≤ 90): `e8v10_pack_i8_kernel` factors and checks it (any inexact weight sets a flag and the trainer refuses the
  step). `expert_fwd_up_i8_kernel` / `expert_fwd_down_i8_kernel` run 64-route × 64-output tiles over the expert buckets
  with wmma s8 16×16×16 → int32 per 64-group, then int64 += G·partial: the same exact integer sums as before.
  `h4_experts_combine_e8v10_kernel` is the old per-token kernel with the routed sums read from those tiles.
- **(c) Commit split.** `adamw_v10_update_kernel` (the old update, block per row) and `e8v10_quantize_rows_kernel` (one
  thread per 64-weight group across the grid; the old kernel used 3 or 8 of its 256 threads for this phase).
- **(d) Input gradients.** `shared_expert_bwd_dcarrier_t16_kernel` (16 tokens per block), `v_proj_bwd_add_dcarrier_tok_kernel`
  and `qk_proj_bwd_add_dcarrier_tok_kernel` (8 tokens per block).
- **(e) Bucketed expert backward prep.** `exbwd_p1_kernel` / `exbwd_p2_kernel` compute B1's prep products as tiles over
  the expert buckets; `h4_experts_bwd_combine_kernel` does the per-token remainder (d_gate_diff, d_carrier).

**Trainer** (`src/gate1.rs`, `src/main.rs`): launches and buffers for the above; `--grad-compare-steps N` runs the
compares at steps 1..N; limits checked at start (B2 kernels need s_inter ≤ 384 and ≤ 256 experts, else the old kernels
run; d_model ≤ 512).

## Speed

Kernel time per prose step (nsys, 90 − 30 steps, 6 × 2048, V11-F; `logs/profile.txt`):

| state | ms/step |
|---|---|
| pre-B1 main | 929 |
| B1 (9077a34) | 570 |
| + (a) tiled weight gradients | 502 |
| + (c) commit split | 462 |
| + (b) INT8 tensor-core forward | 418 |
| + (d) 8-token input gradients | 395 |
| + (e) bucketed prep | 380 |
| + 16-token shared-expert input gradient | 362 |

That is about 2.6× pre-B1 main in kernel time; the ~3.3× target is **not** reached. What remains: the scan backward
(139 ms) and forward (63 ms), which are B3's; the tiled projections 27; shared-expert input gradient 15.6; quantize 15;
prep tile 11.4; V input gradient 9.7; AdamW update 8.2; shared down 7.7; router 6.

Tried and reverted because they were slower: vector (float4) shared loads in the reduction tiles (27 → 32 ms); one warp
per row in the AdamW update (no gain); 4×4-per-thread 32×32 tiles on 64 threads (27 → 43 ms); 16-token V/QK input
gradients (9.7 → 10.3 ms).

## Reviews

Four fresh-context reviews (reductions and commit; INT8 forward; input gradients and prep; host wiring and gate script)
each returned PASS-WITH-NITS. Fixed: the shared-expert input gradient dropped the old `s_dhid == 0` skip, which under
flush-to-zero can turn a −0 output into +0 (now kept); the new size refusals applied to every weight code (now the old
kernels run past the limits); three gate checks passed on empty values (now guarded). Not changed: the old commit
quantized only the first 256 groups of a row and the old readout gradient only the first 256 columns (both
unreachable at today's sizes; the new kernels cover all).

## Logs

`logs/gates/b2.log` (this run), `logs/gates/b2-first-runs.txt` (the stops at e68d6c7, f2ebce8 and b1e2978 and why),
`logs/bisect.txt` (main-vs-main and main-vs-B2 recall exports by step), `logs/x2-20step-repeats.txt`, `logs/profile.txt`.
