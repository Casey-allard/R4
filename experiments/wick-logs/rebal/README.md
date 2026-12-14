# Rebalanced memory gain and the L = 16 / 64 recall capability test

Studio asked for this on 14 Dec, after the PR 12 verdict: G = 1.20 and λ = 4 stay fixed. Both runs are training-only on frozen v10, and the export format is unchanged.

## What the code does

**`--wv-scale-mult M`** (1 = off; 1..=8; refused with `--resume`). At fresh init, every block's `w_attn_v` row scale is multiplied by M, and its f32 shadow follows, since the shadow is built from the scale. The v commit cap `max_scale_v` becomes 512·M.

The commit kernel does not keep the scale as a free parameter. Every step it sets it to clamp(round(mean|shadow|·512), 16, cap), and it clamps the shadow to ±min(4, cap/256). So the 4× gain lives in a 4× shadow:

| | Init shadow | Smoke mean row scale |
|---|---|---|
| Default | ±0.5 | 128 |
| M = 4 | ±2.0 | about 512 |

- **Why it's paired with `--w-sh-out-init-q10 1024`:** v·4 makes hmem and acc 4×, and w_sh_out/4 brings mix_out back. Apart from integer rounding, the forward pass is the same as Q10 4096 at init.
- **Effect on the backward pass:** `d_acc = dcm · wout · 0.25` (in `hopf_sh_seq_bwd_exact_kernel`), so dhmem shrinks 4×.
- **Not invariant: training dynamics.** Adam's step does not depend on parameter magnitude, so a 4× shadow moves 4× more slowly relative to its size.
- **Saturation headroom:** in the combined run, b11 max|hmem| stayed between 570 and 1,654 (XRAY lines) against the ±16,384 clamp, so a 4× hmem still fits.

**`recallgen`** builds the capability corpus as `[k, v] + filler(L−3) + [k, v]` episodes, with L ∈ {16, 64}. The loss mask is 1 only on the final v. Fillers are corpus spans; k and v are corpus tokens that are not in the filler, with k ≠ v. This is the same shape `recallprobe` scores. Episodes make up 75% of tokens; prose spans with their own mask make up the rest. Inputs are read-only. The output goes to `data/recall-synth-16-64/` on wick and is never committed.

**`recallprobe`** now also prints the mean `w_attn_v` row scale, and reads it from v8 smoke exports for the flag gate.

## Gates (`rr.sh`; any failure stops before a GPU run)

- **G1:** plain smoke sha = `8a470c28c5e1a58b`, the PR 12 table value, so the default is unchanged.
- **G2:** `--wv-scale-mult 1` smoke is identical to plain.
- **G3:** `--wv-scale-mult 4` smoke differs from plain.
- **G4:** the M = 4 smoke's mean v row scale is ≥ 3.5× plain.
- **Planted defect:** skipping the init multiply must fail G4. After restore, a rebuild must reproduce the M = 4 smoke byte for byte.

Raising the cap alone can't be shown in a smoke run: 128·4 lands at the old 512 cap. The cap only matters once mean|w| grows past 1.0.

## Pre-registered bars

**Step 1, 2k screen.** Flags: `--mid-norm-penalty 4 --conv-gain-max 1.20 --w-sh-out-init-q10 1024 --wv-scale-mult 4`, on clean_direct. These are Studio's bars:
- val at 2k = 2.897 ± 0.01 (the combined run had 2.8967);
- mix RMS ≥ 10 in every block;
- dhmem = 0 over all 20 diag steps.

**Step 2, recall capability.** Same flags on `recall-synth-16-64`, 2,000 steps. It is scored by `recallprobe` with 128 trials at L = 16, 64 and 512, against two controls: M0 (w_sh_out zeroed, the L-010 no-memory control) and alt (v never shown). These are my bars, set before the run:

| Outcome | Condition |
|---|---|
| **PASS** | At L = 16 *and* L = 64: M hit ≥ 50%, M0 hit ≤ 5%, alt hit ≤ 5%. |
| **FAIL** | M hit < 10% at both L = 16 and L = 64. |
| **PARTIAL** | Anything between PASS and FAIL; reported as numbers. |

- **L = 512:** expected near 0, because (254/256)^512 ≈ 0.018. It is reported, not gated.
- **Why L = 64 is the clean test:** the 4-tap conv across 12 blocks reaches about 36 tokens back. So at L = 16 a recall could travel through the conv chain instead of memory, and M0 is the control that separates the two. At L = 64 the conv can't reach.
- **Reference probes at L = 16 and 64:** the screen-2k export (same flags, prose only) and combo-7k.

## Results (14 Dec, head `f79fa80`; the script fix in `c2bed6d` only changes how the restore check runs)

**Gates.** G1–G4 pass; the planted defect fails G4 and reproduces plain byte for byte. One finding from the restore check: the M = 4 smoke is not bit-stable from run to run. The same binary gives `e1508598…` or `f4fbb14d…`, which differ in 1 byte of 8,932,224, with identical train and val losses. Plain stays `8a470c28…` on every run. So the restore check now compares source (`git diff` = 0 at the tested head) instead of the smoke hash. Logs: `logs/runs.log`, `logs/smoke-wv4-rep{a,b}.log`.

**Step 1, 2k screen: fails the val bar.**

| | Screen (rebalanced) | Combined run at 2k | Bar | Result |
|---|---|---|---|---|
| val at 2k | **2.9320** (3.2697 at 1k) | 2.8967 (3.2414 at 1k) | 2.897 ± 0.01 | **miss, +0.035** |
| mix RMS, b0–b11 | 11.1–31.1 | 17.5–39.9 | ≥ 10 | pass |
| fuse hits over 20 diag steps | dhmem 0, d_v 0, d_qk 0, d_carrier 0 | dhmem 0 by 2k | dhmem 0 | pass |
| peak/b11 | 1.19 | 1.20 | — | — |
| b11 v scale, max\|hmem\| | about 510; 763–2,305; 0% saturated | 145; 607–1,128 | — | — |

The read comes out quieter than in the combined run, and val is worse. This fits the non-invariance noted above: Adam moves a 4× shadow 4× more slowly relative to its size. Under Studio's rule, no 7k run.

**Step 2, recall capability: FAIL on the pre-registered bar** (M hit < 10% at both L = 16 and L = 64). The run (`logs/recall-2k.log`) had 0 fuse hits of any kind, and parity matched (`0xdc7cc788ca8f1305`).

| Export | L | M hit% | M0 hit% | alt hit% | median rank shown / alt / nomem | P(shown<alt) |
|---|---|---|---|---|---|---|
| recall-2k | 16 | 2.3 | 1.6 | 2.3 | 186 / 203 / 178 | 0.60 |
| recall-2k | 64 | 0.8 | 0.8 | 0.8 | 192 / 188 / 204 | 0.42 |
| recall-2k | 512 | 0.0 | 0.0 | 0.0 | 396 / 381 / 393 | 0.48 |
| screen-2k (prose) | 16 / 64 | 0.8 / 0.0 | 0.8 / 0.0 | 0.0 / 0.0 | 269 / 307 / 225; 365 / 375 / 370 | 0.62 / 0.48 |
| combo-7k (prose) | 16 / 64 | 0.8 / 0.0 | 0.8 / 0.0 | 0.0 / 0.0 | 259 / 279 / 274; 473 / 535 / 348 | 0.73 / 0.51 |

Every probe's self-check reports 0 mismatches. The speaker phase matches training: every episode input up to and including the query k carries mask 0, which is the User phase in both training and the probe.

**Why this is not yet a mechanism negative** (L-007). Two confounds come from my setup, not from the memory update:

1. **Diluted loss.** Episodes supervise only their final v, 1 token in about 41. So the 548k recall targets are about 10% of the corpus's 5.48M supervised targets (`logs/recallgen-manifest.txt`), and prose dominates the loss. Over 2k steps the model saw about 450k recall targets.
2. **Slower v learning.** The run used the rebalanced scale, which the screen shows learns the v path more slowly.

The clean version puts 100% of the loss on recall (`recallgen … 100`, which masks out prose). One arm runs with the rebalanced scale and one with plain Q10 4096 at M = 1. Each is about 20 minutes at 2k steps.

## Second round (14 Dec, head `54c95ab`): Adam-invariant M = 4, 100%-recall arms, prose re-screen

**The fix.** With `--wv-scale-mult M`, the v commit now takes lr·M and wd/M:
- the step is magnitude-free, so a shadow M× larger needs lr·M to keep Δw/|w|;
- wd/M keeps the decoupled decay rate lr·wd unchanged.

It is host-side only: two launch arguments in `gate1.rs`, no CUDA change.

Three parts of the kernel are still not invariant:
- the shadow clamp `min(4, cap/256)` gives 2× headroom at M = 4, against 4× at the default;
- each gradient is clamped to ±2 before Adam;
- ε is 1e-6.

**Gates** (`logs2/runs.log`):
- the plain and M = 1 smokes are `8a470c28…`, so the default is unchanged;
- the fixed M = 4 smoke is `0bc8fd77…`, a new hash, and a rebuild from restored source repeats it;
- planted defect: putting back the shared lr and wd reproduces the pre-fix `e1508598…`.

The `[GAIN]` line prints the config, not the values passed to the kernel, so only the hash gate shows whether the fix is active.

**Recall corpus.** `recallgen … 100`: 367,014 L = 16 and 365,551 L = 64 episodes, no prose, 732,565 recall targets.

**Arm C, prose re-screen (M = 4 with the fix, Q10 1024)** (`logs2/screenC-wv4.log`):

| Bar (Studio) | Arm C | Before the fix | Combined run at 2k | Result |
|---|---|---|---|---|
| val at 2k: 2.897 ± 0.01 | **2.8921** (3.2387 at 1k) | 2.9320 | 2.8967 | **pass** |
| mix RMS ≥ 10, b0–b11 | 9.6–42.2 (**b3 = 9.6**) | 11.1–31.1 | 17.5–39.9 | **miss by 0.4 at b3** |
| fuse hits over 20 diag steps | dhmem 0, d_v 0, d_qk 0, d_carrier 0 | 0 | 0 | pass |
| peak/b11 | 1.21 | 1.19 | 1.20 | — |

- b11's v scale is 561–570, max|hmem| 2,130–4,779, 0% saturated.
- Parity: `0x0c1024560bb4dc81`.
- Probe at L = 16 / 64: M hit 0.8% / 0.0%.

**Arms A and B, 100%-recall, 2,000 steps.** At `--eval-every 500`, the trainer's early-stop gate (val ≥ unigram − 1.0 at step 500, calibrated for prose) stopped both at step 500 (`logs2/recall*.log`). Studio and Casey approved a rerun with `--eval-every 250`, where the gate never arms (`logs3/`).

Val NLL on the recalled v (unigram is 6.393):

| step | 250 | 500 | 750 | 1000 | 1250 | 1500 | 1750 | 2000 |
|---|---|---|---|---|---|---|---|---|
| A: plain, Q10 4096 | 6.3151 | 6.2990 | 6.3173 | 6.2932 | 6.2774 | 6.2824 | 6.2680 | **6.2585** |
| B: M = 4 with the fix, Q10 1024 | 6.3162 | 6.2998 | 6.3150 | 6.2923 | 6.2770 | 6.2725 | 6.2566 | **6.2493** |

Neither arm breaks away: both end about 0.1 nat under unigram, with serve top-1 around 5%. Both runs had 0 fuse hits of every kind and 0% saturation. b11 max|hmem| was 234–272 in A and 992–1,051 in B.

Probes on the 2k exports (128 trials; M = memory on, M0 = w_sh_out zeroed, alt = v never shown):

| Export | L | M | M0 | alt | median rank shown / alt / nomem | P(shown<alt) | log2-rank gain vs alt |
|---|---|---|---|---|---|---|---|
| A | 16 | 10.2 | 3.9 | 10.2 | 92 / 89 / 88 | 0.41 | −0.00 |
| A | 64 | 1.6 | 2.3 | 1.6 | 123 / 130 / 130 | 0.44 | +0.01 |
| A | 512 | 1.6 | 1.6 | 0.8 | 205 / 201 / 202 | 0.48 | +0.02 |
| B | 16 | 8.6 | 3.1 | 7.0 | 87 / 86 / 89 | 0.54 | +0.04 |
| B | 64 | 0.8 | 0.8 | 1.6 | 126 / 129 / 124 | 0.38 | −0.01 |
| B | 512 | 1.6 | 1.6 | 1.6 | 211 / 204 / 208 | 0.38 | −0.02 |

By the letter of the pre-registered bars, **B is FAIL** (M < 10% at L = 16 and 64). **A is PARTIAL**, because its L = 16 M is 10.2% (≥ 10), but alt is also 10.2%, so that is not recall. Neither arm comes near PASS. Probe self-checks report 0 mismatches.

At L = 16, M (10.2%) beats M0 (3.9%), but alt matches M. So the memory path carries a prior that does not depend on the shown v, and nothing of the specific v that was shown.

**What this does and does not isolate:**
- **v scale is ruled out as the bottleneck at 2k.** A 4× v gain with matched Adam dynamics changes neither the curve nor the probe.
- **Still open: addressing vs the gated update.** This test cannot tell k/q addressing apart from the scalar-slot gated-EMA write; both remain open.
- **Steps are a limit.** 2,000 steps is about 600k supervised recall targets, so a later transition is not excluded.
