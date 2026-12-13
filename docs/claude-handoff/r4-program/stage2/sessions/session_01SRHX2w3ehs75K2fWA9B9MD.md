# UOR-R4 Step 8 continuation (1) — session_01SRHX2w3ehs75K2fWA9B9MD
- Dates: 2026-10-06 14:36Z → 10-09 12:55Z. Origin: claude_code_cli on Casey's Mac (~/uor-r4), model claude-opus-5-5 high, repo UOR-Foundation/uor-r4 @ main (head 34b2dfe0 on 8 Oct, dirty). Context 220k/1M at end.
- Coverage: PARTLY READ — the newest page of user/tool events (8 Oct 02:28Z → 9 Oct 12:55Z); earlier pages not read (budget).
## Casey's asks
- 8 Oct 06:21Z: "are all of your tasks done?" (Claude then stopped two stale pod watchers, fr-bench2 g6 and "win").
- 9 Oct 12:55Z (turning point): "take a look at every branch you have created locally and on github ... that has not been automatically merged into origin/main? we are low on diskspace ... The new paradigm needs to be that all work MUST be merged into origin/main before proceeding - then the local workspace must be cleared out.... i don't care if the rules say you need a different branch anymore, please change those... we need to unify our work in github and get it back to a coherent research path where all participants know that origin/main is the source of truth".
## What was done (seen)
1. "Plan A" base pretrain on a Runpod RTX PRO 6000 pod finished 8 Oct 04:09Z: final NLL 2.0732 nats over 196,608 targets (bits_per_byte null), checkpoints to step 144,000; model sha 2b425ccd… saved and uploaded to HF dataset caseyallard/uor-r4-store.
2. "AF" fine-tune: B8 recipe dialogue-train from the Plan A base (pointer=32, protocol=2, context=384, policy=full_prefix), 8,000 steps, 1,308 s. Step 0 dev response NLL 2.279 → step 8,000 dev response NLL 0.0920; train response NLL 0.682; dev first-four NLL 0.2315; pointer hit rate 0.024 → 0.266, reachable 0.547, mean gate 0.012. Outputs tarred (2.57 GB) and uploaded (HF commits 31c27574, 85deec1d).
3. Sample replies (smol-rewrite/summarize, self-oss-instruct, metamathqa, smol-constraints): fluent template-shaped prose, but wrong content — e.g. "3 x 9 = 128 plants", non-working Python (`os.listdir(f)` on a file handle). 
4. Pod wp23upwpazsjes deleted via `uor-pod` (#820 comment 6052432386).
## Results
| metric | value | baseline | artifact |
|---|---|---|---|
| Plan A pretrain NLL | 2.0732 nats/token | — | model 2b425ccd (HF uor-r4-store) |
| AF dev response NLL | 0.0920 | 2.279 at step 0 | AF-report.json, ft sha 11b84ba7 |
| AF train response NLL | 0.682 | — | same |
| AF pointer hit rate | 0.266 | 0.024 at step 0 | same |
- Evidence: VERIFIED-LOG (tool output in transcript).
## Failed / why
- Dev response NLL 0.09 vs train 0.68 with semantically broken replies: inferred the dev panel is near-duplicate/template-memorised, so the NLL metric did not measure capability (INFERRED).
## Decisions
- 9 Oct origin/main-as-truth paradigm (above). Repo follow-through the same day: #2019–#2027 archive six DeepSeek branches, #2024 archive 64 stale branches, #2048/#2052 retire codex/lab-state ("no standing branches"). Link INFERRED from timing.
## Mechanisms: pointer copy head in dialogue fine-tune (R4 B-line, "B8 recipe"); uor-pod compute tool (#820). Strategic: frustration with branch sprawl and disk pressure.
