# Two-stage from V11-F: stopped before running (17 Dec 2026)

Studio approved fine-tuning from `e-f10k` on the 90/10 mixed file, with no trainer, kernel or browser code changes. **The current trainer cannot do that without a code change.** Nothing has run; wick is idle.

## Pre-check (read-only): PASS

| File | Flags | Tokenizer sha256 (from the v10 manifest) | Shape fields, header bytes 8..40 |
|---|---|---|---|
| `memmode-runs/e-f10k.stamped.uor-lut` (V11-F, mode recorded) | `0x0a81` (mode 10) | `d36d3e8700a123e6` | equal |
| `v11f-runs/e-f10k.uor-lut` (original) | `0x0001` (mode not recorded) | `d36d3e8700a123e6` | equal |
| `mixcur-runs/e-m.uor-lut` (trained on the 90/10 file) | `0x0a81` (mode 10) | `d36d3e8700a123e6` | equal |
| `data/tokenizer.json` | | `d36d3e8700a123e6` | |

- The 90/10 file is raw tokens with no header, so it carries no tokenizer field of its own.
- It was built from `clean_direct`, and arm M, trained on it, records the same tokenizer.
- Header bytes 40..48 differ, but they hold `train_steps` and `val_bpb`, not shape.

## Why the run is blocked (`uor-r4-native/crates/uor-r4-cuda-train/src/gate1.rs` at `main`)

1. **Line 1604.** `--resume` together with any `--mem-mode` (mode 10 included) returns the error "needs --carrier-exact-bwd and a fresh init (no --resume)".
2. **Lines 1616–1627.** Resume reads only UORL v8 files with the old `ASSOC_MODES_V6` memory shape. `e-f10k` is a v10 file, with E8 experts and the V11 memory shape.
3. **Lines 1644–1650.** After loading, mode ≥ 7 runs `to_v11b` and `to_v11c` with the fixed seed. That re-initializes the memory rows and would overwrite what V11-F learned.
4. **Lines 1657–1660.** The float master weights and the AdamW moments are not in the exported file. Training restarts from the integer weights, with the moments at zero.
5. **Lines 3855–3867.** There are no intermediate checkpoints. The trainer keeps its best checkpoint in memory (`best_ckpt`) and writes one file at the end. So steps 500, 1,500 and 3,000 cannot be probed from a single run.

## Options (Studio decides)

**A. A scoped, training-only trainer change, then the approved run (my recommendation).**
- Allow `--resume` for modes 7–10 from a v10 file:
  - decode the E8 experts;
  - skip `to_v11b` and `to_v11c` when resuming;
  - require the recorded mode to equal `--mem-mode`;
  - float shadows come from the integer weights and the AdamW moments start at zero (stated as a known difference from an uninterrupted run).
- Add `--export-at 500,1500,3000` to write a v10 file at those steps, next to the final export.
- Gates:
  - resume from `e-f10k` with 0 steps must export a file with `e-f10k`'s parity (`0xbee16f5a6dd04a4d`) and, apart from the step and val fields, its bytes;
  - all 13 legacy smokes pass under the Stage 2A G0 rule;
  - the mode-10 fresh-init smoke is unchanged;
  - each planted defect must fail: (a) resume without skipping `to_v11c` changes the parity; (b) a wrong recorded mode is refused.
- Cost:
  - my build plus the gates, about 1 h;
  - the run, 5,000 steps at about 1.15 s per step, about 1.6 h;
  - four probe sets, about 15 min.

**B. No code change: one fresh run whose data file puts pure recall first and the 90/10 mix after it.**
- `--steps 20000 --stop-at-step 15000`: the first 10,000 steps follow V11-F's schedule, then 5,000 steps on the mix.
- The optimizer state and float masters stay intact.
- It needs a new data file (recall stream, then the mixed section, then the prose val tail), which goes against the ruling.
- It gives only the final checkpoint. A trajectory would need four separate runs of 10,500 to 15,000 steps, about 16 h. With only the final checkpoint it costs about 4.6 h.

**C. Stop here.** Keep the mixed-curriculum result as is and move to Stage 2B with pure-recall V11-F.

No code has been written for A or B.
