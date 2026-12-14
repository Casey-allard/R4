# Rung-1 recall probe of the w_sh_out memory path (14 Dec 2026)

This answers Studio's question: does the −0.076 nats that `w_sh_out` init Q10 4096 gained at 2k come with real key→value recall? It is a read-only CPU probe on wick, run while the GPU trained. It changes no model, format or trainer code.

## Answer

**No.** No export recalls a told pair at 64, 512 or 4,096 tokens. That includes Q10 1024, 4096 and 8192, the init-16 control, the 7k G=1.20 run, and the combined 7k run (G=1.20, λ=4, Q10 4096; val 2.5117).

- **Hits:** exact hits are 0–1.6% (0 or 1 of 64) in every arm. A single hit shows up as often in the no-memory and v-never-shown runs.
- **Rank:** at L ≥ 64, showing v does not raise v's rank at the query. P(shown < alt) is 0.39–0.62 in every arm, including init 16, where the read is below the integer floor. That is chance for 64 trials, whose standard error is about 0.06.

So the 2k val gain is not associative recall of a told pair. It is some other use of the read, such as general context. The rung-1 bar (100% emitted recall) fails for every arm.

## Why not `run_rung1_recall_suite`

The repo's suite (`uor-r4-core/src/model.rs`) cannot answer this:

- It takes only the v8 model type, and these exports are UORL v10.
- Its OFF/ON control toggles the external exact Clifford store, which adds +2048 to one logit. It does not toggle `w_sh_out`. `ENGINEERING_RULES.md` records that this store alone made the old "100% rung 1".

## Method

`recallprobe` (this folder) runs the exact integer v10 forward (`UorlV10Model::forward_step`), in User phase with the Clifford store **off** everywhere. For each length L ∈ {8, 64, 512, 4096} it runs 64 seeded trials:

| Run | Model | Sequence | Measures |
|---|---|---|---|
| shown | M (the export) | `[k, v] + filler + [k]` | recall of v |
| alt | M | `[k, v'] + filler + [k]` | v never shown: the chance level for v |
| nomem | M0 (same export, every `w_sh_out` = 0, so `mix_out` ≡ 0) | `[k, v] + filler + [k]` | the L-010 no-memory control |

- **Filler:** L−3 real tokens from `clean_direct/train.tokens.u16` at a random offset.
- **k, v, v':** corpus tokens that do not occur in the filler.
- **Rank of v:** the number of rows that score above v, plus rows tied with v at a lower index, which is the forward's own argmax tie rule.
- **Paired signal:** shown vs alt, in the same model and with the same filler. M0 changes the whole output distribution of a model trained with the read on, so shown vs nomem moves v's rank for reasons other than recall.

**Self-check.** On every run, the argmax recomputed from the readout planes must equal the token the forward returned. All 5 files show 0 mismatches.

**Planted defect.** Comparing against `pred + 1` instead of `pred` gave mismatches on 12 of 12 runs, so the check can fail.

## Results (64 trials per cell)

P(shown < alt) is the share of trials where v ranks better when it was shown than when it was not.

| Export | mean \|w_sh_out\| (Q10) | L=8 | L=64 | L=512 | L=4096 | hits M / M0 / alt at 4096 |
|---|---|---|---|---|---|---|
| p2diag2000 (init 16, 2k) | 21 | 0.67 | 0.47 | 0.39 | 0.56 | 0 / 0 / 0 |
| wsh1024 (2k) | 1015 | 0.69 | 0.48 | 0.44 | 0.62 | 0 / 0 / 0 |
| wsh4096 (2k) | 3867 | 0.77 | 0.47 | 0.50 | 0.56 | 1 / 0 / 0 |
| wsh8192 (2k) | 7681 | 0.64 | 0.62 | 0.50 | 0.44 | 0 / 0 / 0 |
| g120l4-7k (init 16, 7k) | 55 | 0.70 | 0.48 | 0.47 | 0.58 | 1 / 1 / 1 |
| combo-7k (G=1.20, λ=4, Q10 4096, 7k) | 3407 | 0.72 | 0.55 | 0.48 | 0.45 | 1 / 0 / 1 |

Full lines, including median ranks and mean log2-rank gains, are in `logs/recall-*.log`. Each log starts with the file's sha256.

- **L=8:** about 0.64–0.77 in every arm, including both init-16 controls. A short-range effect that does not depend on the memory read; the conv and carrier can see 6 tokens back.
- **Zeroing `w_sh_out` in the wsh arms:** it *improves* v's rank at L=64 and 512 (log2 gain vs nomem −0.26 to −0.42). Removing a read the model was trained with shifts the whole distribution. That is not recall.

## Reproduce

`logs/recall2k.sh`, on wick: `recallprobe MODEL.uor-lut train.tokens.u16 64 16 8,64,512,4096`, with 16 threads at nice 10. Each export takes about 4 minutes. The GPU run's tok/s did not change.
