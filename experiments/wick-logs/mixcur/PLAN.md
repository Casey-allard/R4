# Mixed-curriculum check on V11-F (mode 10): plan for Studio approval

Written 17 Dec 2026. Nothing has run. Base: R4 `main` at `486c059`. The 8 commits since PR 23 (`7681436`) touch no file under `uor-r4-native/`, so the trainer is PR 23's.

**Question.** Can one V11-F checkpoint, trained on 90% prose and 10% interleaved recall, keep prose quality and still recall facts at L = 16 to 512?

## Four things to decide first

1. **A new matched pure-prose control is needed. The 2.7882 bar can't be used.**
   - 2.7882 is the Stage 2A prose val NLL at 24 × 512. A 512-token row can't hold an L = 512 episode, so the recall part of this check needs 6 × 2048.
   - Val NLL at 2048-token context is a different number from val NLL at 512-token context.
   - So arm P (pure prose, 6 × 2048, mode 10) is trained alongside the mixed arm M. Both are scored on the same held-out prose.
   - This adds about 2.1 h.
2. **One new tool is needed: `mixgen`.**
   - The trainer reads one token file and holds out its last 2,000,000 tokens as val (`gate1.rs:1496`). It has no flag for mixing.
   - `mixgen` is a new Rust crate in `experiments/wick-logs/mixgen/`. It only writes data files.
   - No change to Rust or CUDA in `uor-r4-native`, kernels, model or browser code.
3. **Regenerate the recall stream from training prose only.**
   - `recall-interleaved-16-512` drew its filler spans from all of `clean_direct`, including the last 2M tokens that are prose val. About 0.27% of its spans touch that tail.
   - For a strictly held-out prose val, I would regenerate it with the unchanged `recallgen --interleave`: same lengths (16, 64, 128, 256, 512), stride 40 and seed 1, from a copy of `clean_direct` with the val tail cut off.
   - Studio can instead keep the existing file and accept that overlap.
4. **"10% recall" is read as 10% of tokens.**
   - In a recall-stream window only the recalled values carry loss; the filler has mask 0. So 10% of tokens is about **0.41% of loss-bearing targets**: about 30 recall targets per step against about 7,200 prose targets.
   - Over the run M sees about **330 thousand recall targets**. V11-F's pure-recall 10k run saw 3.07 million, about 9 times more.
   - I expect the prose bar to pass. Recall at L = 512 is the risk.

## Data: `data/mixcur-90-10/` (built once, read-only after)

| Part | Tokens | Source |
|---|---|---|
| Training section | 140,083,200 | 684 periods of 204,800 tokens. Each period is 9 prose chunks of 20,480 tokens, then 1 recall chunk of 20,480. |
| prose chunks | 126,074,880 (90.0%) | `clean_direct`, read in order from token 0, mask copied. Every source offset is below N − 2,000,000. |
| recall chunks | 14,008,320 (10.0%) | Regenerated recall stream (decision 3), read in order. |
| Val tail | 2,000,000 | The last 2,000,000 tokens and mask of `clean_direct`, byte for byte, which is exactly arm P's val. |

- N = 749,085,238, from the UORT header of `clean_direct`. Its mask is 65.4% ones; the recall stream has 307.2 targets per 12,288 tokens.
- Batch rows start at scattered offsets (`gate1.rs:567`), so they cannot be aligned to chunks, and some rows cross a boundary. Two things keep that clean:
  - The mask is 0 on the first token of every chunk, so no target spans two chunks.
  - In recall chunks the mask is 0 on the first 513 tokens, so every kept target's whole episode lies inside its chunk. This loses 2.5% of recall targets.

## Runs (wick, one GPU, run one after the other)

Same binary and the same argv as V11-F's 10k run (`v11f-runs/e-f10k.log`): `--mem-mode v11f --batch 6 --seq-len 2048 --eval-every 250`, with V11-F's flags. Only the data paths, `--steps`, `--stop-at-step` and `--v10-run` change.

| Arm | Data | `--steps` / `--stop-at-step` | Prose tokens | Time |
|---|---|---|---|---|
| M (mixed), first | `mixcur-90-10` | 22000 / 11000 | 121.65M | about 2 h 18 min |
| P (control) | `clean_direct` | 20000 / 10000 | 122.88M | about 2 h 06 min |

- Both stop halfway through their learning-rate schedule.
- M sees 1.0% fewer prose tokens than P. That makes bar 1 slightly harder for M.
- Times come from V11-F's 10k run, which measured 7,540 s at 32,594 tok/s on the same mode, shape and GPU.

## Gates before any training (each one can fail; a failure stops the plan)

- **C0 build.** Make a wick worktree at `486c059` and confirm `git diff 7681436 HEAD -- uor-r4-native` is empty. Build the trainer, recallprobe, kqprobe, recallgen and mixgen, and record the trainer's sha256.
- **C1 legacy smoke.** Apply the Stage 2A G0 rule, by script only, to the mode-10 smoke against `rotor-runs/g0ref`.
- **C2 mixgen self-checks.** mixgen exits nonzero unless all of these hold:
  - (a) the val tail is byte-equal to the last 2M tokens and mask of `clean_direct`;
  - (b) every prose chunk is byte-equal to its source range, apart from the zeroed first mask;
  - (c) the recall share is exactly 10.00%;
  - (d) every kept recall target is matched to a complete episode inside its chunk, so the verified count equals the kept count;
  - (e) the recall source is N − 2M tokens long.
  - Two planted defects must each be caught: `MIXGEN_PLANT=tail` flips one val token, which (a) must catch; `MIXGEN_PLANT=episode` keeps one masked-out target, which (d) must catch.
- **C3 browser contract dry run.** Run `node --test src/engine/uorlContract.test.ts src/engine/uorlV10E8.test.ts` with `UOR_CONTRACT_MODEL`, `UOR_CONTRACT_TOKENIZER` and `UOR_CONTRACT_GREEDY_LOG` set to V11-F's existing `e-f10k` checkpoint and log. It must pass.
  - The same test on a copy with one flipped byte must fail.
  - This shows the check works on a mode-10 file before 4 GPU hours depend on it.

## Measurements after training

- **Prose val NLL** for both arms, from the trainer's held-out split. It is the same 2M-token `clean_direct` tail for both.
- **recallprobe** for both arms (256 trials, L = 16, 64, 128, 256 and 512), giving hit rates M, M0 (no memory) and alt.
- **kqprobe** for both arms at the same five lengths, including the BETA per head and block.
- **Browser contract** (the C3 command) on both arms' exported `.uor-lut`.
- **Fuse counts**, dhmem and d_qk reported separately, for both arms.

## Pass bars (fixed now)

1. **Prose preserved.** M's prose val NLL ≤ P's prose val NLL + 0.015. For scale, the gap between two A0 runs in Stage 2A was 0.0033.
2. **Joint recall, on M's checkpoint:**
   - 2a. M−alt ≥ +85 at L = 16, 64 and 128, ≥ +70 at L = 256, and ≥ +35 at L = 512. These are the Stage 2A bar 3 values; V11-F pure recall scored +95.3, +94.5, +93.0, +78.9 and +44.5.
   - 2b. M's M−alt minus P's M−alt ≥ +30 at every L. P never trained on recall, so it is the no-recall-training control.
   - 2c. Head 7 opens on facts: at L = 512, the median BETA gap (fact minus filler) for head 7 is > 0 in at least 10 of the 12 blocks. V11-F had 12 of 12, from +5 to +37.
3. **Integrity and serving, on both arms:**
   - no NaN or infinite loss;
   - the GPU==CPU and disk-reload parity hashes are equal;
   - the probe self-checks report 0;
   - the browser contract test passes on the exported `.uor-lut`.

**Fuses: reported, not a pass/fail bar.** dhmem and d_qk totals for M, set beside P (same shape) and V11-F. V11-F's baselines are dhmem 0 and d_qk 6–7 on prose at 24 × 512, and 0 and 0 on recall at 6 × 2048.

## Outcomes, fixed now

| Result | Meaning and next step |
|---|---|
| Bars 1, 2 and 3 pass | Mixed V11-F becomes the base for Stage 2B. Go to 2B. |
| Bar 1 passes, 2a fails at L = 256 or 512 only | Report. The leading explanation is the low recall share (decision 4). No rerun without a ruling. |
| Bar 1 fails | Mixing costs prose. Report. |
| Any bar 3 item fails, or a crash, or a probe self-check fails | Stop at once and send the logs. Nothing in Rust or CUDA is patched. |

## Total wall time on wick: about 5 h

| Step | Time |
|---|---|
| C0 to C3 and the data build | about 20 min |
| Arm M | about 2 h 18 min |
| Arm P | about 2 h 06 min |
| Probes and contract runs for both arms | about 10 min |

- The two runs go one after the other, because two 6 × 2048 runs at about 13 GB each do not fit in 24 GB together.
- If Studio drops arm P (and so bar 1 as written and bar 2b), the total is about 2 h 50 min.
