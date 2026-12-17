# Stage 2A gates: stopped at G0 (V11-D smoke hash)

Head `e9318e6`, trainer `7824aae20b32a67c`, wick, 17 Dec 2026 UTC. Nothing was patched after the failure. G1 to G8 and the four arms have not run on wick.

```
G0 52 of 52 kernels of main identical; changed: none; new: 8 rotor_* kernels
  smoke plain, nts, exact, d1, d2, s1, s2, v11a, v11b, v11c: BIT-EXACT, file hash same as the reference
  smoke v11d exit=0 BIT-EXACT file 3c59f6bab38a7f3e DIFFERENT from cdec8cb106ae8cb1
STOPPED: G0 smoke v11d
```

## What the read-only check found

The V11-D smoke has two possible output files, and it had them before this branch:

| Binary | runs | `cdec8cb1…` (reference) | `3c59f6ba…` |
|---|---|---|---|
| V11-D's own (`v11d`) | 12 | 9 | 3 |
| V11-F (`v11f`) | 12 | 11 | 1 |
| main after PR 22 (`v12`) | 12 | 11 | 1 |
| main after PR 23 (`memmode`) | 25 | 22 | 3 |
| main after PR 23, `CUDA_LAUNCH_BLOCKING=1` | 12 | 11 | 1 |
| this branch | 25 | 0 | 25 |
| this branch, `CUDA_LAUNCH_BLOCKING=1` | 12 | 0 | 12 |

The two files differ in 1 byte of 8,973,792, by one unit: the row scale of row 62 of `experts_down[52]` in block 5. Every logged loss is equal (val NLL 7.6369), and GPU == CPU parity passes for both.

That weight's gradient is a float `atomicAdd` sum over tokens (`h4_routed_experts_bwd`), so its last bits depend on the order in which the GPU blocks finish.

## What is not shown

This branch gives the second file every time, where older binaries give it in 8% to 25% of runs. The kernels are identical, so the likely reason is that the extra rotor buffers move the other buffers in GPU memory and change the block timing. That is an inference; it was not tested.

## Proposed ruling

Accept either of the two known hashes for the V11-D smoke, change nothing else, and restart the gates from G0.

Logs: `logs/gates.log`, `logs/diag/`. The order in `hashes.txt` is the run order.
