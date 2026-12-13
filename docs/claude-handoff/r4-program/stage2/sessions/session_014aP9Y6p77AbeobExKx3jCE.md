# D92 rescope and Gate 0 sequence — session_014aP9Y6p77AbeobExKx3jCE

- Dates: 2026-11-30 04:08Z – 2026-12-05 00:00Z. Model claude-opus-5-5, effort medium. The claude "top session" (local_e28ec342…, per the side sessions that reference it) on Casey's Mac. Repo R4-Laboratories/uor-r4 until 1 Dec 20:00Z, when commit 516f3777 "Point the harness and the loop issues back at UOR-Foundation/uor-r4" (#4378) moved the work back to UOR-Foundation/uor-r4 (PR numbers jump from #269 to #4375+).
- Coverage: PARTIAL. Session pages read: the newest 3 (4 Dec 20:11Z – 5 Dec 00:00Z) and the 4 Dec 20:12Z compaction summary (covers only the claude-485 segment; its only user message: "is this still running?"). The 30 Nov – 4 Dec arc below is reconstructed from the merged units on UOR-Foundation/uor-r4 main (git log 29 Nov – 5 Dec) and their REPORT headlines; evidence class VERIFIED-LOG (commit/REPORT) rather than transcript.

## Casey's asks / owner words (sources named)
- 30 Nov ≈04:10Z written directive "OWNER DIRECTIVE — RESCOPE (D92), UORBFY04 IN-CONTEXT READ, AND GATE 0" → recorded as D94 (DECISIONS.md row D94; owner answers "Record as D94 (Recommended)", "Let it finish (Recommended)" for the live claude-454 pod). Terms: §3.3 amended to permit "Bounded integer dot products … in routing, dynamic in-context associative/KV reads, and hierarchical output heads"; §3.2/§3.6/§3.7 unchanged; stop-work freeze on the D11/P4 512-byte writer line, on Studio work on the standalone `m2-question-reader.d11`, on full-corpus runs and rented pods "until Gate 0 passes"; Gate 0 = 10-pair overfit + fact-switch on Wick with no-KV ablation and exchanged-answer control, bar 20/20 exact replies through natural EOS in the ordinary client; "A Gate 0 fail stops the line with no further variation of the test".
- 30 Nov 18:22Z "Yes, run it" (claude-461, per its REPORT).
- 4 Dec 14:37Z owner directive for Path A Stage 1 (quoted in claude-485 ORDER per the summary): multi-layer integer sparsemax attention inside the UORBFY04 trunk at layers 2/4/6/8, 4×64 heads, integer QK-Norm, g=0 at init; keep kv-ptr-adv exit head; 0-diff GPU↔CPU↔M1 replay; 1,000-step D87 smoke; 0 PTX float/divide/MMA; M1 ≥200 tok/s at 512 context; "Stop after Stage 1 … Stage 2 needs separate approval."
- 4 Dec 20:58Z "Not yet" (Stage 2 held).

## What was done (units, from git; dates are merge times UTC)
| date | unit / PR | result headline |
|---|---|---|
| 30 Nov 04:35 | claude-456 #247 | D94 recorded |
| 30 Nov 06:46 | claude-457 #249 | in-context KV read for UORBFY04 (integer score, top-k, sparsemax, combine, residual; CUDA 0-diff on 28 runs). **Gate 0 FAILED**: `nokv` also 20/20 + 20/20, "So the test cannot show that the read was needed"; `kv` 20/20, `swap` 0/20 |
| 30 Nov 09:58 | claude-458 #250 | **Gate 0b FAILED** (novel facts): kv 0/64, nokv 0/64 |
| 30 Nov 15:08 | claude-454 #241 | look-back read, two arms (c0, lb) on one GPU run |
| 30 Nov 16:19 | claude-460 #252 | c0 in the Studio, 15/15 reply parity (session_014aP9Y6UsDKhYz5sS8HmYcf) |
| 30 Nov 17:52 | claude-459 #251 | **Gate 0c PASSED**: integer copy pointer `g = clamp(2b + rs(w·n,24),0,32768)`, `s' = rs((32768−g)s + g·copy, 15)` into the 64×64 head; but "The gate is not selective" (mean g 24,784 at fact steps vs 20,921 at frame steps) |
| 30 Nov 19:06 | claude-461 #254 | held-out multi-token/prose facts 0: "the pointer copies one token, then the trained frame takes over" |
| 30 Nov 22:32 | claude-462 #255 | Gate 0d FAIL: M 0→17/64, W 2/64, P 4/64, Q 1/64; "training spans are reproduced without the read, held-out spans are not continued" |
| 30 Nov–1 Dec | claude-463–467 | advancing copy read (CPU, then CUDA mirror, Gate 0e), uor-chat per-turn histories, query/key gradient reaches trunk |
| 1 Dec 20:11 / 23:47 | claude-468 #4375/#4382 | wording-balanced data + 5,000 steps: m2-fresh256 pairs 22 → 105/128 on a **development** panel |
| 2 Dec 00:09 | claude-469 #4384 | blind read on sealed panel: 51/128 vs 52 bar (not a pass) |
| 2–4 Dec | claude-470–484 | mix v3/v4 data fixes, frozen lower trunk, four-head KvRead (56/128 dev), English replay arm 0/128, blind reads 15/128, 22/128, 7/128 (all "not a pass"), trunk-geometry and key-norm diagnostics |
| 4 Dec 15:14 | claude-486 #4476 | restore main's build (redo #4139's lossy merge) |
| 4 Dec 20:46 | claude-485 #4477 | Path A Stage 1 merged (below) |

## claude-485 results (transcript 4 Dec 20:51Z)
- Architecture: integer sparsemax attention at layers 2/4/6/8, 4 heads × 64, each head scores ≤512 tokens since latest BOS, keeps top 8; g starts 0; 22,016 params/layer (88,064 total).
- Parity: forward replay exact on Wick GPU, Wick CPU, M1; CUDA backward 0 diffs.
- Smoke 1,000 steps on D87: mean loss with attention 1,367,636 (steps 1–100) → 288,455 (901–1,000); without attention 1,371,417 → 293,377 (i.e. attention ≈1.7% lower at step 1,000).
- M1 speed 1,111 tok/s at 512 context (bar 200); but attention roughly halves decode (903 vs 1,878 tok/s back to back).
- Stage 2 held ("Not yet"). Afterwards (git): claude-488 Stage 2 (owner approval 5 Dec 01:14Z) — "gate not met (s300 h_last 624 permille vs 800)".

## What failed and why
- Gate 0 as designed could not fail the null: the no-read ablation memorised 10 pairs (20/20) — the gate tested overfitting, not reading (stated in REPORT). Gate 0b: neither arm generalises to novel facts. The pointer (0c) passes but copies one token then reverts to the trained frame (0d/461).
- M2 development-panel gains (105/128) did not survive blind sealed panels (51, 15, 22, 7 of 128). Inferred: repeated dev-panel tuning overfit the panel; this is the same pattern the D92 note names ("each mend was another key … judged by another fresh draw").
- A lossy merge (#4139) broke main's build for days (claude-486), blocking parity runs (see session_014aP9Y6M5evq9C7tkRc7wn1).

## Mechanisms touched
UORBFY04 in-context KV read (sparsemax top-k), integer copy pointer (kv-ptr / kv-ptr-adv), advancing copy, look-back read, in-trunk integer sparsemax attention (Path A), Gate 0/0b/0c/0d/0e, blind sealed M2 panels.

## Turning points
- D94 (30 Nov): charter §3.3 relaxed for bounded integer dot products; freeze until Gate 0.
- 4 Dec: Path A — integer sparsemax attention in the trunk — an explicit move toward attention after the copy/pointer reads failed to generalise.
