# Stage 1 — r4labs-fork: R4-Laboratories/uor-r4 (non-fork copy, 28 Nov–1 Dec 2026), with Casey-allard/uor-r4 and R4-Laboratories/uor-r4-fork-20261128

## 1. Scope and method

- **Repos.** R4-Laboratories/uor-r4 (bare `/home/user/src/full/R4-Laboratories__uor-r4.git`, main `a291c6873`, 26 branches, 166 issues, 109 PRs); compared against UOR-Foundation/uor-r4 (bare, main `55cbc3b24`, 12 Dec, 4,901 commits on all refs). Casey-allard/uor-r4 and R4-Laboratories/uor-r4-fork-20261128 checked only for what differs.
- **Lineage test (scripted, `/home/user/scripts/r4labs-fork/landed.sh`).** For each branch: `git rev-list main..branch`, merge-base, author dates; (a) commit hash present in UOR (`rev-list --all`), (b) subject present in UOR, (c) **content landed**: for every path changed between merge-base and branch tip, is the same blob at the same path on UOR main? Then the UOR commit that first added a sample file (`git log --diff-filter=A`). Commit hashes and subjects never match (0/713) because UOR's merge queue squashes; content does.
- **Issues/PRs.** GitHub API blocked; read through Firecrawl's GitHub provider (`repositories/issues`, state=all, PRs included, 275 records) and one scrape of the PR list page. Merged/unmerged derived from `(#N)` suffixes on R4L main (89 merged PRs).
- **Docs.** All 18 docs-index rows for this repo (branch-only docs) read in full. For the two large landed branches, the commit log (298 + 368 subjects) read and ~25 key commit bodies opened; their docs are covered by the uor-r4 group because they landed upstream.
- No project code run. Citations: `R4L@<sha> <branch>:<path>`, `UOR@<sha>`.

## 2. Narrative summary

On **28 Nov 2026 GitHub hid the UOR-Foundation organization** (anonymous 404, Actions created no runs, `workflow_dispatch` HTTP 500; "No PR could merge on the old repo" — R4L PR #1). Claude copied uor-r4 into R4-Laboratories as a plain (non-fork) repository: same commits (main `67b224ffe5ab`, 13 branches, 11 tags), settings, labels, milestones and merge-queue rulesets; the tracker (UOR #2028 → R4L #24), M1–M8 (#25–#32) and 156 roadmap-item issues were re-created with their comment histories imported (R4L PRs #34, #193). For four days (28 Nov–1 Dec) R4L was the project's working home. On **1 Dec** the 89 R4L merges were published back to UOR as a fast-forward (squash `1b853ac1a` #4374 plus a merge bringing the granular tip `a291c6873` in as an ancestor; `UOR@f148a8b01 docs/loop/PUBLISH-2026-12-01.md`) and the repo was repointed to UOR (#4387). R4L main is a strict subset of UOR main.

Those four days were dense and decisive. In them the project (i) **dropped the M2 reader line** (D92, D93: "Drop the reader line" / "Yes, all labs", 30 Nov), (ii) **rescoped the charter** (D94: bounded integer dot products admitted in routing, in-context KV reads and hierarchical output heads; MMA still banned; freeze for all labs until Gate 0), (iii) ran **Gate 0 → Gate 0h** on the UORBFY04 Butterfly V4 model (in-context associative KV read, integer pointer/copy readout, advancing copy) — Gate 0c reached 59/64 exact on templated facts but 0/64 on novel prose/values, and later gates traded one for the other, and (iv) ran a dense series of codex native-V4 studies (#194–#244) that mostly ended in certified negatives.

What exists **only** on R4L: 13 single-commit `ncq/*` branches (open, unmerged PRs #258–#275) containing the **NCQ-001C…001N + SC-006B.6 native-credit diagnosis**, a 12-step causal dissection of why the frozen Gate0c model truncates five replies and copies no novel values; a **ChatGPT-authored D85 joint-capacity witness** (PR #245, unmerged); and the **withdrawn codex-4421 joint recurrence/writer training sheet** (PR #236). The ncq line continued upstream from NCQ-001O, which cites 001N, but the 001C–001N reports themselves were never merged anywhere. All other branches landed upstream as squash commits (`codex/read-binding-hinge` → UOR #4381, `codex/orderfree-client-state-21` → UOR #4139, `claude/468` → #4375, filemap → #4379, 4410 → via #223/#4374, long-opening → #4348, docs/* → #4242/#4138), whose commit bodies keep the granular messages; R4L keeps the granular SHAs that loop records cite.

The most important findings for the thesis sit in this slice: the **native trunk is the interference source** (embeddings + geometric trunk layers, non-additively), while the writer is safe but inert under updates; a hierarchical squared-loss calibration conflict exists but masking it does not help; the model **finds the start of a novel source value 64/64 but never completes it** (source-read mass falls to zero by the divergence point); and on `read-binding-hinge` the **no-matmul stack versus a matched transformer** was measured repeatedly (2.80 bits at 6.3M; closed to 0.29–0.35 bits after removing an 8-rival kernel cap and fixing the objective). The owner archived the transformer/hybrid product path ("kill it … return to r4", 22 Nov) and withdrew a measurement-based stop rule ("if we cannot accomplish it then the project fails", 23 Nov).

Casey-allard/uor-r4 differs only by 9 gh-pages builds and a `copilot/codebase-explanation` branch whose 5 unique merge commits are the **9 June 2026 origin**: a 10-file Rust/WASM "R4 prime router" dashboard (`src/zeta_zeros.rs`, `uor-addr`, WebLLM Gemma-2B fallback). uor-r4-fork-20261128 differs only by 7 gh-pages builds.

### Branch ledger (all 26 branches)

| Branch | Commits not in R4L main | Dates | Landed upstream? (paths / identical blobs on UOR main) | UOR landing | R4L PR | Result |
|---|---:|---|---|---|---|---|
| ncq/sc-006b6-credit-census | 1 | 30 Nov | no (0/1) | — | #258 open | late-rounded adjoint changes gradients, no behaviour claim |
| ncq/first-divergence-001c | 1 | 30 Nov | no | — | #259 open | 3 coarse + 2 fine election failures |
| ncq/001d … 001n (11 branches) | 1 each | 30 Nov–1 Dec | no | — (series continues upstream at 001O) | #260,262,264–268,270,271,274,275 open | see MECH-07…14 |
| chatgpt/d85-joint-capacity | 10 | 29 Nov | no (0/4) | — | #245 closed unmerged | finite witness tests 5/5 pass; archive test NOT_RUN |
| codex/4421-joint-native-fit | 3 | 29 Nov | no (0/3) | — | #236 closed unmerged | withdrawn before training |
| codex/4410-recurrent-fact-credit | 5 | 29 Nov | yes 37/37, 33 identical | via R4L #223 → UOR #4374 | #222 closed (superseded by #223) | — |
| codex/long-opening-admission | 7 | 28 Nov | yes 13/13, 12 identical | UOR #4348 (28 Nov) | — | granular pre-squash branch |
| codex/orderfree-client-state-21 | 368 | 20–25 Nov | yes 7531/7531, 7510 identical | UOR #4139 (2 Dec) | #7 closed unmerged | selector 8/128 vs 2/128 |
| codex/read-binding-hinge | 298 | 16 Nov–1 Dec | yes 214/216, 194 identical | UOR #4381 (1 Dec) | — | LM-track numbers, MECH-18…23 |
| claude/468-wording-balance | 3 | 1 Dec | yes 6/6, 4 identical | UOR #4375 | #273 closed draft | Gate 0h FIT only on branch |
| codex/filemap-existing-dirs | 2 | 1 Dec | yes 2/2 | UOR #4379 | #272 closed | docs |
| docs/maintainers-evidence-20261124 | 1 | 24 Nov | path yes, blob differs | UOR #4242 | — | governance doc (author Kevin Knapp) |
| docs/readme-original-banner-20261121 | 1 | 20 Nov | path yes, blob differs | UOR #4138 | — | README banner |
| archive | 454 | 13 Oct–17 Nov | all 454 hashes in UOR | — | — | none unique |
| gh-pages | 38 | to 29 Nov | 36 in UOR; 2 Studio builds unique (28, 29 Nov) | — | — | — |

The two absent paths on `read-binding-hinge` (`crates/uor-r4-discrete/tests/e_means_assignment_probe.rs`, `docs/labs/one-model-end-to-end/instrument/src/bin/phase-ring-probe.rs`) landed in #4381 and were moved to archive by UOR #4505 (5 Dec, "Make main green").

### PR ledger (109 PRs; 89 merged into R4L main and published by UOR #4374)

Unmerged (20): #7 (order-free D11 recovery; content later landed as UOR #4139), #222, #236, #245, #253 (duplicate number), #272/#273 (landed upstream instead), and the 13 ncq PRs. Issues: 165 of 166 are copies of UOR issues (bodies quote "Copied from UOR-Foundation/uor-r4 issue N on 28 Nov 2026"); the only R4L-native issue is #246 (claude-454 review findings, open).

## 3. Mechanism entries

Common NCQ fixture (MECH-04…14): retained Gate0c pointer checkpoint (UORBFY04 Butterfly V4, sha256 `672d5f37…8e1e`), tokenizer `a9fb13f7…e377`, Pool B 64 two-turn dialogues `e294e630…5e5d`; frozen replay digest `00ba33ce…34d6` = 59/64 exact first-turn facts, 64/64 partner replies, 128/128 natural EOS. Five failures (docs 16 hair, 17 safely, 48 leave = spelling template, target ` c`; 32 decide, 33 agreed = notebook template, target ` in`); controls docs 0, 1, 49. Host: owner ARM64 Mac via Desktop Commander, isolated checkout `~/uor-r4-ncq-006b` at native source `e6b4cab2c`; evidence private in `~/uor-r4-ncq-inputs/`; diagnostic source never committed. Gate: D84 CPU development, not D94 GPU qualification.

### MECH-r4labs-01: R4-Laboratories working-home copy and publish-back
- Aliases: "move the project's GitHub home", "publish: fast-forward main to R4-Laboratories/uor-r4 (89 commits)".
- What it is: plain repository copy (not a GitHub fork) of uor-r4 with commits, branches, tags, labels, milestones, rulesets and Pages; issues re-created with imported comments (≤1 MB per issue; tracker comments 601–1238 grouped); Cargo git deps, xtask, Studio host repointed. Return path: one squash landing plus one admin-bypass merge carrying the granular tip as ancestor so every cited SHA stays reachable.
- Problem it targets: GitHub hid the UOR-Foundation org on 28 Nov; "No PR could merge on the old repo".
- Where: R4L PR #1, #18, #34, #193, #197 (receipt validators accept both homes); UOR@1b853ac1a, UOR@f148a8b01 `docs/loop/PUBLISH-2026-12-01.md`, UOR #4387.
- Evidence: VERIFIED-LOG (git: R4L main ⊂ UOR main; 89 merged PR numbers on R4L main).
- Baseline: none. Status: superseded (UOR canonical again from 1 Dec; NCQ-001O states "Canonical repository is UOR-Foundation/uor-r4, not the R4-Laboratories mirror").
- Dates: 28 Nov → 1 Dec 2026.
- Why dropped: org restored; "This repository is again the one place the work lives" (PUBLISH record).
- What went wrong: records keep UOR links that 404'd during the outage; validators hard-coded the org; merge-queue SQUASH policy erases per-commit history on import, hence the two-commit workaround (owner decision left open whether to change queue method).
- Open: are the 13 open ncq PRs and #245 to be ported?

### MECH-r4labs-02: Loop-unit governance as practised on R4L (ORDER → SHEET/FIT → REPORT, owner-quote approvals, negatives first)
- What it is: every unit has an ORDER, a pre-registered SHEET with a non-author FIT, a REPORT that opens with "What did not work"; owner approvals quoted with UTC times in ORDERs (e.g. "Yes, run Gate 0d" 2026-11-30T19:27:56Z); decision index append-only (D92 kept although wrong within the hour; D93 amends).
- Where: R4L PRs #240, #242, #247, #254, #255, #261, #263.
- Evidence: VERIFIED-LOG (PR bodies). Status: live (continues upstream).
- What went wrong: governance overhead is large relative to experiments; ChatGPT contributor could not be "registered", so its PR's CI loop job skipped tests (R4L chatgpt/d85 REPORT).

### MECH-r4labs-03: Reader line (conjunction question reader A/C; codex-4422 span reader) — dropped
- What it is: a reader standing apart from the speaking model that looks up the answer for the M2 grounded-reply bar. Reader A is M2's saved model at 512/512 on `m2-reply512`; reader C (keys read from the seed-1 trunk's tables, one D11 artifact) gave 120/128 pairs on fresh draw `m2-fresh256d` but 400/512 on `m2-reply512` and cut answers ("Your job is az"; trunk frame rule sees tokens through 287 codes).
- Where: R4L PR #238 (claude-451), #239 (codex-4422), #240 (D92), #242 (D93).
- Evidence: DOC-CLAIM (PR bodies). Baseline: reader A 512/512.
- Status: abandoned (owner, 30 Nov 03:03Z "Drop the reader line"; 03:41Z "Yes, all labs").
- Why dropped: owner directive; the lab's reading: a separate reader is not the model speaking. Inferred: the reader solved the benchmark without the model learning grounding, so it could not count toward a native model.
- Open: M2 headline still names reader A (owner left it open).

### MECH-r4labs-04: D94 rescope — bounded integer dot products
- What it is: CHARTER §3.3 amended to admit bounded integer dot products in routing, in-context KV reads and hierarchical output heads; §3.2/§3.6/§3.7 unchanged; MMA banned; freeze of codex-4414–4420, reader packaging, full-corpus runs and rented pods until Gate 0.
- Where: R4L PR #247 (claude-456), ORDER/REPORT `docs/loop/tasks/end-to-end-integration/claude-456/`.
- Evidence: DOC-CLAIM. Status: live (upstream). Date: 30 Nov ~04:10Z.
- Why: precondition for the in-context associative read (claude-457) — the Butterfly model had no lawful attention-like read.
- Inferred significance: first explicit relaxation of "no matmul" toward integer dot products; every Gate 0 result below depends on it.

### MECH-r4labs-05: Gate 0 series — in-context KV read, integer pointer/copy readout, advancing copy (claude-457…468)
- What it is: UORBFY04 model with a 64-dim geometric KV query, sparsemax Q15 source picks, a learned copy gate mixing a pointer distribution into the hierarchical 64×64 coarse/fine head (`kv_mix`); claude-463 adds `kv_advance_cursor`, which advances prior copy votes along the passage when the fed token matches.
- Where: R4L PRs #249–#257, #261, #263, #269, #273 (content in UOR).
- Evidence (DOC-CLAIM, PR bodies): Gate 0c kv-ptr 59/64 exact on Pool B; Gate 0d (claude-462) S 41/64 (vs 59), M multi-token words 17/64 (vs 0), W two-word 2/64, P new prose copied 4/64, Q 1/64, `nokv`/ablated 0 — FAIL rules 2–6; Gate 0e (claude-464, advancing copy) FAIL rule 3 (W), M 33/64, W 8/64; claude-465 "The copy does not lose its place; it loses the vote"; claude-466 m2-fresh256 85/256 complete, 0/128 pairs (bar 52), "85 copy the asked fact, 82 the other fact, 89 neither"; claude-468 → upstream #4382 dev panel 22 → 105/128 pairs; claude-469 sealed panel 51/128 vs 52 bar; claude-473 new sealed panel 15/128 (UOR log, 2 Dec).
- Baseline: `nokv`, ablated gate (g=0), no-memory = 0 everywhere.
- Status: superseded/continuing upstream (not passed).
- What went wrong: copy works but the question does not select which fact (55/128 pairs give both questions the same value); retention trades against novel values; development-panel gains do not survive sealed panels (105/128 dev vs 51 and 15/128 sealed). See MECH-14 for the causal diagnosis.

### MECH-r4labs-06: NCQ frozen-replay parity gate
- What it is: every diagnostic arm must reproduce the historical replay digest `00ba33ce…34d6` and byte-identical serialized conversations before any intervention is read; disposable in-memory clones only; native unit suite (120→125 tests) and `git diff --check`.
- Where: all 13 ncq REPORTs (`ncq/*:docs/loop/tasks/end-to-end-integration/ncq-*/REPORT.md`).
- Evidence: VERIFIED-LOG as reported (evidence hashes listed; files private). Status: live (used by 001O upstream).
- Why kept: separates instrument effects from model effects; the earlier all-position mask variant was "correctly rejected as confounded" (001J).

### MECH-r4labs-07: Late-rounded i128 query adjoint (NCQ-SC-006B.6)
- What it is: in `kv_backward_step`, score credit is a sum of individually rounded Q18 terms; the diagnostic accumulates exact products in i128 and rounds once, replacing only the query adjoint.
- Problem: suspected loss of learning signal to fixed-point rounding.
- Evidence (DOC-CLAIM, R4L@ncq/sc-006b6 REPORT): 4,932 backward steps, 740 with changed query-credit coordinates (15,869 coords); 203 zero→nonzero recovered; query-projection gradient sha differs 64/64 docs; one cold AdamW step: 10,363 vs 10,362 changed params. Failure docs show no preferential recovery.
- Status: abandoned ("Do not promote the late-rounded adjoint").
- Why dropped: changes gradients causally but no link to the failures; superseded by 001G (rounding is not the cause).

### MECH-r4labs-08: First-divergence four-arm election probe and failure taxonomy (NCQ-001C, 001N)
- What it is: at the frozen state before the first wrong token, re-elect with (A) native, (B) copy disabled for one election, (C) forced correct coarse cell, (D) forced correct token, then continue natively. Hierarchical head: 64 coarse cells × 64 fine tokens.
- Evidence (DOC-CLAIM, R4L ncq-001c, 001n): docs 16/17/48 = coarse-cell failures (forcing cell recovers full reply); 32/33 = fine failures in correct cell 0 (forced token recovers full reply); disabling copy recovers 0/5 and breaks control 49. 001N census: Gate0d P 0/64 (56 coarse, 8 fine; 48/64 fail at the first generated token — response-frame failure), M 0/64 (44 coarse/20 fine), W 0/64 (44/20).
- Status: live as an instrument. Conclusion: "The original model has enough conditional continuation behavior to complete all five replies once the first incorrect token is corrected"; global copy suppression contraindicated.

### MECH-r4labs-09: Native margin census and oracle-guided integer coordinate moves (NCQ-001D, 001E)
- What it is: signed target-vs-winner margins in Q15 score units, split into raw writer margin and copy contribution (mixed − raw); then single-coordinate i16 edits of the target coarse-centroid or fine-readout row (±{1,16,256,4096,32767}, 81,920 candidates), then joint 1–4 coordinate moves.
- Evidence: raw margins −78,124/−59,641/−13,386/−15,111/−57,818, copy +66,631/+59,093/+8,399/+9,687/+51,085, mixed −11,493/−548/−4,987/−5,424/−6,733 (docs 16/17/32/33/48). Best single move fixes none except a tie at doc 17; coordinate 675 recurs. Joint 4-coordinate moves reach target on 3/5 first tokens (17, 32, 33); 16 and 48 stay negative (−3,987, −777).
- Baseline: frozen margins. Status: diagnostic only (oracle knows the target; "must never be deployed").
- Finding: copy helps every failure but leaves it losing; parameter feasibility exists for 3/5 per-state, not shown for a shared update.

### MECH-r4labs-10: Shared cold one-step native AdamW update with writer/non-writer ablation (NCQ-001F)
- What it is: one `apply_adamw_step` (integer AdamW, zero moments, Q8 LR ∈ {256, 2048, 8192}, WD shift 20, eps 16, sparse skip, PKM key learning) from the summed gradient of 16 Pool A training dialogues (292 supervised positions, loss accumulator 621,662); writer-only keeps only `coarse_centroids` + `readout_emb` updates; non-writer is the complement.
- Evidence: full update 59/64 (LR 256), 58/64 (2048), 50/64 facts & 46/64 partners (8192, 9 lost); writer-only 59/64 at all LRs; non-writer 8192 51/47. 0/5 failures repaired in any arm.
- Status: negative ("FAIL_SHARED_ACQUISITION; NONWRITER_INTERFERENCE_LOCALIZED").
- Caveat stated: cold moments do not reproduce the historical optimizer trajectory; gradient not normalised by token count.

### MECH-r4labs-11: Continuation-obligation gradient reachability and shared-row sign census (NCQ-001G, 001H)
- What it is: (G) native `loss_and_grad_64` target/winner score gradients and direct head-coefficient products after the fixed-point shift; (H) with `KvCopyGrad::mix_backward` copy-gate scaling, sum success-group vs failure-group gradients on the same persistent row and count sign agreement per coordinate.
- Loss (from 001H): Hui–Belkin rescaled-square loss on 64-way scores with fixed Q15 target 32,768 and `pos_weight_k = 64`, gradient on the target score `64·(s − 32768)`.
- Evidence: all five failures have winner_grad − target_grad > 0 (correct descent sign); 1024/1024 coordinates nonzero; 5,117/5,120 reachable after copy scaling. Notebook coarse row 0: success docs want scores up (32,060 → −45,312; 32,174 → −38,016), failure docs want them down (35,407 → +168,896; 35,691 → +187,072) although all four already elect cell 0; aggregates oppose on 809/1,024 coordinates (79.0%). Fine row 36 opposes on 210/1,024; spelling rows 221 and 211.
- Status: finding retained; "absence of native score gradient … is NOT the explanation".
- Significance: the squared-target loss spends credit on calibration inside an already-correct coarse cell, creating shared-row conflict.

### MECH-r4labs-12: Hierarchy-aware coarse-credit mask (NCQ-001I, 001J, 001K) — rejected
- What it is: if the admissible greedy coarse winner ĉ equals the teacher-forced target c*, set the whole 64-entry coarse score gradient to 0 (fine gradient untouched), before `mix_backward`, so it propagates through copy gate, hidden state, carry, embeddings, PKM and BPTT. A stopped-gradient surrogate, not the derivative of any stated loss; integrability not proved; discontinuous at election boundaries.
- Evidence: 001I finite: 5/8 states masked (coarse L1 934,677 removed), 3/8 wrong-coarse preserved; 001J position-scoped full backward: wrong-coarse docs 16/17/48 byte-identical updates (negative controls hold); 001K all-position shared update: masked 59/64 (LR 256), 57/64 (2048, lost docs 0, 49), 44/64 facts & 42/64 partners (8192, 15 lost) vs native 50/46; 0/5 repaired; masked arm moved 0 coarse coefficients.
- Status: abandoned ("rejected as an acquisition fix … Do not repeat global mask sweeps without a new mathematical mechanism").
- Why dropped: removing the calibration conflict erased useful coarse support and worsened retention.

### MECH-r4labs-13: Parameter-family graft ablation of a single native update (NCQ-001L, 001M)
- What it is: build a model from the frozen checkpoint plus only the named arrays from the one-step-updated clone (read, copy gate, embeddings, trunk layers, final norm, lookback, head projections and combinations; then within trunk: 8-tap causal shift-mix, attention projection/rotor, quaternion rotor, K/Q, V, sparse multihead PKM, ReGLU FFN and its four parts, norms + S³ gate biases; then per-attention-layer and leave-one-layer-out).
- Evidence (LR 8192): KV read+copy, read without gate, gate only, final norm, lookback, head projections all 59/64 & 64/64; embeddings 57/64; trunk layers 57/61; embeddings+trunk 53/48; +read 51/47 (non-additive). Within trunk every family 59/64 alone except full FFN 58/64; full attention 59/64 but gains doc 17 and loses doc 0. Leaving attention layer 0 out of the update: **60/64, 64/64** (gains doc 17 "Milo spelled safely correctly.", loses none); leaving layer 5 out: 58/64. LR 2048/256: no change (59/64). Gate0d transfer of the 60/64 candidate: P/M/W 0/64 → 0/64. Model/serving parity on docs 0, 17, 49: 444 steps, scores identical.
- Status: candidate rejected ("FAIL_INDEPENDENT_TRANSFER; post-selection retained-panel observation").
- Finding: harmful interference comes from shared representations (embeddings + geometric trunk), not the KV read; single-family updates are safe; combinations are not.

### MECH-r4labs-14: Source-value onset census and advancing-copy cursor diagnosis (NCQ-001N)
- What it is: teacher-force to the first token overlapping the expected source value and read token, source provenance and Q15 source mass; trace `kv_advance_cursor` state.
- Evidence: first value token correct M 64/64, W 64/64 (Q15 full mass 61/64, 64/64), entire value copied M 0/64, W 0/64; at divergence the source mass is zero in 50 M and 46 W cases (full at onset, zero at divergence in 48 M, 46 W). Advancing copy on a clone: B 57/64 facts, 43/64 partners; M 5/64 facts, 42/64 partners; W 0/64, 43/64 — FAIL retained controls. Cursor takeover observed: query picks the right source at mass 32,768 but the cursor holds a non-source frame position (prompt position 9) and outputs " one" (4/64 in B, M, W; notebook docs 0, 1, 32, 33).
- Status: diagnosis closed; led to NCQ-001O upstream (provenance-gated cursor: strict gate retains 59/64 B but acquires 0 novel values).
- Finding (stated): "the frozen model can locate and emit the start of novel source values"; failure is "source-value continuation/provenance loss"; Gate0d P is a response-frame failure, not a lookup failure.

### MECH-r4labs-15: D85-Joint shared signed-bank capacity witness (ChatGPT)
- What it is: build sparse integer inequalities requiring one shared 256-word signed i16 bank to make each target win against all original IDs 1–4095 (EOS included, BOS excluded) under the served Q48 scorer (`Carry::addresses`, `Weights::score_q48`); return a checkable witness, an exact contradiction certificate (box or opposed inequalities), or INCONCLUSIVE (bounded constructor, not complete). ≤141 × 4094 = 577,254 comparisons, ≤8 sparse terms each.
- Problem: distinguish "fixed state/weights cannot express the required elections" from other causes (indistinguishable states, wrong source, weak prior, train/serve mismatch) after codex-4420 proved some fixed-prior opening elections unreachable for all 65,536 carries and codex-4422 found nine reciprocal pair conflicts.
- Where: `R4L@6b2a9c014 chatgpt/d85-joint-capacity:crates/uor-r4-integer/tests/d85_joint_capacity.rs`; ORDER/REPORT `docs/loop/tasks/end-to-end-integration/chatgpt-d85-joint-1/`; temporary workflow `.github/workflows/d85-joint-host.yml`.
- Evidence: VERIFIED-LOG as reported: Actions run 46353405704, 5 passed, 0 failed, 3 ignored (compile 53.48 s); earlier run E0425 failure fixed. Hand arithmetic: distinct carries 0/1 realise [EOS, continue] with word0 = 1; same carry with opposed requirements is impossible by summation; equal-prior tie impossible for higher ID.
- Status: never-run on the real archive (ignored tests need private Wick prior/teacher bytes); PR #245 closed unmerged.
- What went wrong: author had no compiler, no Wick access, and was not a registered lab; CI skipped the loop job for an outsider PR. Inferred: abandoned because the decision context changed the same day (D92–D94 freeze; Gate 0 pivot).

### MECH-r4labs-16: codex-4421 joint native recurrence + writer training (withdrawn)
- What it is: train the D11 ordered recurrence (64 legal u8 ordinals in 0..15, two-bank proposals, 16 per epoch × 8 epochs) jointly with 256 signed i16 writer words, against writer-only and exchanged-supervision controls, on 8 conversations / 141 supervised IDs, two seeds; persisted as an authenticated V2 attachment.
- Where: `codex/4421-joint-native-fit:docs/loop/tasks/m2-train-grounded-replies/codex-4421/{ORDER,SHEET,DECISION}.md`; PR #236.
- Evidence (DOC-CLAIM): retained-decision recheck of the preceding 4418 writer fit, 670 decisions, frozen P4 346 correct: seeds 441600/441601 exposed/masked kept 257/300/273/298, gained 5/9/7/7, lost 89/46/73/48.
- Status: abandoned before training (withdrawn 29 Nov 19:18).
- Why dropped (quote): "The eight-conversation test starts with zero correct complete articles. Its retention clause can pass even if the model loses every correct prediction outside those eight conversations … This registration cannot justify promoting a checkpoint." Rule adopted: evaluate a candidate "after all its updates, against a named incumbent … with retained, gained and lost cases visible."
- Significance: a writer fit loses 46–89 previously correct decisions for 5–9 gained, the same interference signature NCQ-001F/K/L found.

Entries 17–24 come from the granular commit messages of `codex/read-binding-hinge` (298 commits, 16 Nov–1 Dec) and `codex/orderfree-client-state-21`. Their content landed upstream (UOR #4381, #4139, whose squash bodies keep the messages), so the uor-r4 group owns the full docs; numbers here are DOC-CLAIM from commit messages, cited by R4L SHA.

### MECH-r4labs-17: No-matmul geometric LM versus a matched transformer comparator
- What it is: plain geometric trunk (FBS/Hamming writer, hinge over k rivals) versus a parameter-matched transformer on the same corpus, split, windows and response-masked targets; dev bits per token.
- Evidence: 22 Nov one-day probe (R4L@8ce5f5f70): geometric 6.2050 vs transformer 3.4038 bits (gap 2.80) at 6.3M vs 7.08M params, 100.7M tokens, wall 3,509 s vs 113.6 s (~31×); fails the pre-registered 0.5-bit gate. 23 Nov undertraining test (R4L@7d190ec72): 16,384 steps → 6.138 (> 6.10 rule) "the method is the limit". 27 Nov matched comparator at equal params: transformer 4.4285 vs 6.2706 (R4L@587a28f94); LR sweep 6.1346 (a6940e8f7); **8-rival cap was a kernel limit (`top8_positions`) — "the tail was untrainable by construction"** (bc3369cfd); 64 rivals 5.0697, 256 rivals 4.7451 (ad895cdca, 4d68b182c); two-term (tail + w·head, w=1/8) 4.7026 / 18.1% top-1 (26e7b915e); final two-seed 4.7577 ± 0.055 vs 4.4106 ± 0.018 (0.347 bits, 1.26× top-1; 0eb2a66b7); cosine pair 4.7028 ± 0.026, 0.292 bits behind (b59f1f65e); equal-budget recheck 4.6768 vs 4.4285 (0.248; ca41c9796); "the budget lever is closed: gap is flat (0.255 at 4k, 0.271 at 12k)" (e3f68a4d3); width 384 −0.234 bits replicated (d4c8d1772, 3ab4d845e); 8 layers worse than 6 (5fd1f47fc); width 512 a wash (38a88cd02).
- Baseline: matched transformer (archived outside the product tree). Status: live research line; gap ≈ 0.25–0.35 bits at small scale.
- What went wrong: (stated) two instrument defects — the 8-rival kernel cap and an inverted two-term composition (`03003d2ec`: sub-unit numbers void) — cost a 1.07-bit illusion of method failure; a DEV leak caught (6da16c88a); the 22 Nov conclusion "not a candidate at this scale" was later shown to be mostly objective, not architecture.

### MECH-r4labs-18: Token-mixing operators screened inside the geometric stack (arms D/E: FNet, causal box, Walsh, dyadic spherical-harmonic, Cayley–Dickson)
- What it is: O(n log n) or causal mixing layers inserted after each block: FNet (global Fourier), banded Hyena-shape transform, causal 8-tap box, causal Walsh–Hadamard butterfly (all-+1 smoothing), dyadic spherical-harmonic (SH) mix "causal by construction", Cayley–Dickson transport `(q·conj(k))·v` over dyadic lags.
- Evidence: FNet 9.233/8.213 and normalised 6.633/6.614 vs 6.011 (negative; ff3d83d9a, c96b721a3); banded D3 −1.02 was leakage (global, not causal; 33845aa17); causal box −0.455 at 2,048 steps, +0.04 at endpoint (f157cb0fa, 9f9930f36); SH ties box at n=512 (76caec2fb); Walsh 6.3230/6.3710 vs control 6.4931 (−0.170, −0.122; recall 24.5→46.4%; 67c1b4975, 62d669161); **dyadic SH 6.2706 beats Walsh 6.3230 at 1.14× vs 1.7× cost — "the class effect is real, the butterfly is not the keeper"** (05a81c985); Cayley–Dickson 8.8487 vs Walsh 8.1735 and SH 8.4660 at 3.3× cost — negative (2424aa548).
- Status: SH mix kept as best mixer; FNet, box, Walsh, CD dropped.
- Link: Hopf/SH-as-data-structure thesis (stage 4) — this is the one measured place where an SH operator beat alternatives head-to-head.

### MECH-r4labs-19: Prime/zeta routed read and ring routing probes (codex-29, codex-31; prime read 25 Nov)
- What it is: tokens/entities addressed by primes; zeta-zero phase codes θ_k = γ_k·ln p mod 2π (ZETA_ZEROS[512] in `uor-r4-core`, Odlyzko zeros6 pinned: 2,001,052 zeros); read = least circular energy over a routed union; e-means nearest-centroid shortlist for content assignment; `prime_read.rs` exact multiset algebra over prime-addressed tokens (p_4096 = 38873).
- Evidence (R4L@a4a62b7e3, 2c0060fec, a2efced53, 961f123b4, e85bab152): ring routing 0.988/0.923/0.725 at K=500/2000/8000 vs bijection control 0.042/0.013/0.004; gcd read exact only with unique primes (0.62 / 0.25 with shared pools); routed-zero read 1.000 vs permuted 0.000, value-swap 0.000 (routing planted); "zeros buy resolution, not meaning" — 2,000 channels give 1.000 distinct codes for 2,000 primes but nearness is magnitude proximity; e-means routed 0.997/0.601/0.062 at paraphrase noise 100/400/1200. Arm B (flock read) stopped: host-side, unevaluable at scale (d54452311).
- Status: probes passed with planted routing; content assignment and the prime read in the LM never measured in this slice (unknown upstream).
- Significance: direct evidence for "R4 as prime router": primes give exact, collision-free addressing and gcd composition when uniquely assigned; zeta phases give capacity (fingerprinting ln p), not semantics.

### MECH-r4labs-20: Exact-address slot memory (Cl(0,6) Clifford address, sign-code shortlist, typed abstention) and the hybrid/transformer detour
- What it is: a tagger forms an address from a statement; slots are bound with the Cl(0,6) product (15 orthogonal role axes, exact unbinding); a 64-bit sign code shortlists and the algebra verifies; abstains when unwritten; latest-wins overwrite. Hybrid: a 14B (later 35B) LLM plus the exact store, calendar and recurrence tools.
- Evidence: formed address answers unseen recombinations 40/40 vs pair table 0/40; learned vocabulary fails held-out wording 0/40 (78129b8c4); frozen v5 panel 31/64 → 45/64 with a ninth attribute (paired 21-0, p = 9.5e-07; 5a1c6f8cd); hybrid 12/12 at 2,000 facts and 100 turns (4bed89277); 35B same accuracy at 2.3× time.
- Status: hybrid/transformer path archived 22 Nov (R4L@c33f27796: owner "kill it - no new product, archive and return to r4"; quotes CHARTER line 1 "a fast language model that is not a transformer"); the exact store remains as the memory mechanism.
- What went wrong: the parse (tagger) does the work the model cannot learn ("the parse is doing the work the model cannot yet learn", 16871b8fa).

### MECH-r4labs-21: Probe addressing — O(1) served readout
- What it is: readout cells addressed by probes so serving reads a small partition instead of the full vocabulary; eval detach fixed (graph was rebuilt through the table 32×).
- Evidence: recall 24.1% → 93.6%, served top-1 7.5% → 16.1% at ~3× less than dense (d339ad644); full budget served 17.2% at 93.3% recall; served and dense agree (40e05ac53, b59f1f65e). Earlier: centroid address raised admission 2.3% → 12.0% (348b1dcb6).
- Status: live (upstream).

### MECH-r4labs-22: Ternary and int8 dense cores and integer readouts (nanoquantization)
- What it is: 't' blocks of two 4×-expanding ternary matrices at width 768 (37.7–37.9M params) with popcount forward and both gradients; popcount L1 readout over ternary planes; int8 per-row-scale dp4a readout; int8 dense core; TWN threshold.
- Evidence (88c5e8c99, 0b768e86b, a3af42eac, 8930c8ee6): readout A/B at 2,000 steps: fp32 L1 5.9155 bits / 303 top-1 / 96% served↔dense recall; **ternary popcount readout 8.6591 / 103 / 6% (disagrees with its own dense path on 94% of rows, while train loss was lower)**; int8 shared-scale: every row tied; int8 per-row dot 5.8358 / 313 (better than fp32). Ternary core + int8 readout 5.8358; int8 core 8.3782, 0/2033 (does not train; default off). Dense core 5.4984 beats sheet core 5.6238 at 256 rivals, "but bits rise after 4096 steps under both cores". Ternary core reaches the client (50a91522d).
- Status: ternary core live; ternary readout and int8 core abandoned.
- Significance: a measured QAT failure mode — a quantised readout optimised only on 64 selected candidates can lower train loss while destroying served/dense agreement.

### MECH-r4labs-23: Order-free D11 client and trunk-state form selection (orderfree-client-state-21)
- What it is: serving the order-free D11 integer artifact through `uor-chat`, with lexical vs native-state selectors for answer form.
- Evidence (R4L PR #7 body, DOC-CLAIM): selector study 8/128 exact through EOS (lexical) vs 2/128 (native; 0 new, both after abstention); source-binding study both readers 0/128 opposed pairs; refit raised visible exact EOS 112 → 148/256 while paired correct explicit actions fell 40 → 16/128.
- Status: landed upstream (UOR #4139, 2 Dec) as a record; capability negative.

### MECH-r4labs-24: Antigravity Gate 1 (UORBFY04 ReGLU, 8-head PKM, untied dual head, carry-512) and the exact V4 fast path
- Evidence (R4L PR #23, #196): both arms (D=512 L=10; D=1024 L=6, 21.73 MB) > 2.00 BPB vs pass ≤ 1.60, loop on 176–178/200 unwrapped prompts, E3 0/256, E4 0/100; GPU $12.34 vs $4.50–6.50 estimate. Fast path: 1,887 and 2,322 tok/s on one M1 core (bar 1,000), 0 diffs vs RTX 5090 fixture; fixed a ReGLU 32-bit narrowing sign-flip; X-ray corrected: zeroing only the carry costs 1.14/1.23 BPB (not 3.2); reading the right prompt worth ≈0.005 BPB.
- Status: Gate 1 failed; fast path live.
- What went wrong: the S³ carry barely conditions on the prompt (carries for different prompts differ 7 and 5 per mille after 12 shared tokens).

### MECH-r4labs-25: 9 June 2026 origin snapshot — R4 prime-router WASM dashboard (Casey-allard/uor-r4 `copilot/codebase-explanation`)
- What it is: 10-file Rust/WASM page (`src/lib.rs`, `src/main.rs`, `src/zeta_zeros.rs`, `index.html`), "R4 prime router dual-engine chat and visualizer", "holographic dashboard", uor-addr integration, WebLLM Gemma-2B / Ollama synthesis fallback; 5 merge commits (PRs #1–#5 from `r4-prime-router`, `feature/r4-router`) unique to this repo.
- Evidence: VERIFIED-CODE (tree listing; not read in depth). Status: superseded. Dates: 9 Jun 2026.
- Link: shows the prime-router/zeta idea predates the language-model programme in this repo; the June chat used an external LLM for synthesis, the opposite of the later charter.

## 4. Results table

| Metric | Value | Baseline | Model/line | Date | Source | Evidence |
|---|---|---|---|---|---|---|
| Gate0c Pool B exact facts / partners / EOS | 59/64, 64/64, 128/128 | — | UORBFY04 kv-ptr (claude-459) | 30 Nov | all ncq REPORTs | VERIFIED-LOG (digest) |
| Late-rounded adjoint: steps with changed query credit | 740 / 4,932 | native rounding | SC-006B.6 | 30 Nov | ncq-sc-006b6 REPORT | DOC-CLAIM |
| Mixed margins docs 16/17/32/33/48 | −11,493 / −548 / −4,987 / −5,424 / −6,733 | target wins at ≥0 | Gate0c | 30 Nov | ncq-001d | DOC-CLAIM |
| Joint 4-coordinate oracle moves fixing first token | 3/5 | 0/5 single | Gate0c | 30 Nov | ncq-001e | DOC-CLAIM |
| One shared AdamW step, LR 256/2048/8192, facts | 59 / 58 / 50 (partners 64/64/46) | 59/64 | Gate0c | 30 Nov | ncq-001f | DOC-CLAIM |
| Writer-only update facts (all LRs) | 59/64 | 59/64 | Gate0c | 30 Nov | ncq-001f | DOC-CLAIM |
| Notebook coarse row 0 opposed coordinates | 809/1,024 (79.0%) | — | Gate0c | 30 Nov | ncq-001h | DOC-CLAIM |
| Coarse-mask shared update LR 2048/8192 facts | 57 / 44 (partners 64/42) | native 58 / 50 | Gate0c | 1 Dec | ncq-001k | DOC-CLAIM |
| Embeddings+trunk graft (LR 8192) facts/partners | 53/48 | 57/64 emb; 57/61 trunk | Gate0c | 1 Dec | ncq-001l | DOC-CLAIM |
| Layer-0-frozen attention graft | 60/64, 64/64 (post-selection) | 59/64 | Gate0c | 1 Dec | ncq-001m | DOC-CLAIM |
| Same candidate on Gate0d P/M/W | 0/0/0 of 64 | 0/0/0 | Gate0c | 1 Dec | ncq-001m | DOC-CLAIM |
| First novel value token correct (M, W) | 64/64, 64/64 | — | Gate0c | 1 Dec | ncq-001n | DOC-CLAIM |
| Whole novel value copied (M, W) | 0/64, 0/64 | — | Gate0c | 1 Dec | ncq-001n | DOC-CLAIM |
| Advancing copy B facts/partners; M facts | 57/43; 5/64 | 59/64; 0/64 | claude-463 cursor | 1 Dec | ncq-001n | DOC-CLAIM |
| Gate 0d S/M/W/P/Q | 41/17/2/4/1 of 64 | 59/0/0/3/— | kv-ptr (claude-462) | 30 Nov | R4L PR #255 | DOC-CLAIM |
| Gate 0e M / W exact | 33/64, 8/64 (FAIL rule 3) | 17, 2 | kv-ptr-adv (claude-464) | 1 Dec | R4L PR #257, #261 | DOC-CLAIM |
| m2-fresh256 complete / pairs | 85/256, 0/128 (bar 52 pairs) | 0/256 | claude-466 | 1 Dec | R4L PR #263 | DOC-CLAIM |
| Look-back read told-fact replies | 0/256 both arms | c0 0/256 | claude-454 | 30 Nov | R4L PR #241 | DOC-CLAIM |
| Reader C pairs / reply512 | 120/128 / 400/512 | reader A 512/512 | claude-451 | 30 Nov | R4L PR #238 | DOC-CLAIM |
| D85 finite host tests | 5 pass, 0 fail, 3 ignored | — | chatgpt D85-Joint | 30 Nov | chatgpt-d85 REPORT; Actions 46353405704 | VERIFIED-LOG (reported) |
| 4418 writer fit decisions kept/gained/lost (4 arms) | 257–300 / 5–9 / 46–89 of 346 | frozen P4 346/670 | codex-4421 | 29 Nov | codex-4421 DECISION | DOC-CLAIM |
| Gate 1 BPB | > 2.00 both arms (pass ≤ 1.60) | — | antigravity-7 UORBFY04 | 28 Nov | R4L PR #23 | DOC-CLAIM |
| V4 fast path tok/s, M1 1 core | 1,887 (D1024 L6), 2,322 (D512 L10) | bar 1,000; 947/1,163 before | antigravity-8/claude | 29 Nov | R4L PR #196 | DOC-CLAIM |
| Geometric vs transformer dev bits (6.3M) | 6.2050 vs 3.4038; 31× slower | — | LM track | 22 Nov | R4L@8ce5f5f70 | DOC-CLAIM |
| Undertraining rerun | 6.138 at 16,384 steps (> 6.10 = fail) | 6.20 | LM track | 23 Nov | R4L@7d190ec72 | DOC-CLAIM |
| Rivals 8 → 64 → 256 | 6.1346 → 5.0697 → 4.7451 bits | transformer 4.4285 | LM track | 27 Nov | R4L@ad895cdca, 4d68b182c | DOC-CLAIM |
| Final two-seed | 4.7577 ± 0.055 (cosine 4.7028 ± 0.026) | 4.4106 ± 0.018 | LM track | 28 Nov | R4L@0eb2a66b7, b59f1f65e | DOC-CLAIM |
| Dyadic SH mix vs Walsh | 6.2706 vs 6.3230 (1.14× vs 1.7× cost) | control 6.4931 | LM track | 27 Nov | R4L@05a81c985 | DOC-CLAIM |
| Cayley–Dickson transport | 8.8487 (3.3× cost) | Walsh 8.1735, SH 8.4660 | LM track | 27 Nov | R4L@2424aa548 | DOC-CLAIM |
| Probe addressing recall / served top-1 | 93.6% / 16.1% | 24.1% / 7.5% | LM track | 28 Nov | R4L@d339ad644 | DOC-CLAIM |
| Ternary popcount readout | 8.6591 bits, 6% served↔dense recall | fp32 5.9155, 96% | LM track | 30 Nov | R4L@88c5e8c99 | DOC-CLAIM |
| int8 per-row readout | 5.8358 bits, 313/2033 top-1 | fp32 5.9155, 303 | LM track | 30 Nov | R4L@0b768e86b | DOC-CLAIM |
| int8 dense core | 8.3782, 0/2033 | ternary core 5.8358 | LM track | 30 Nov | R4L@a3af42eac | DOC-CLAIM |
| Exact-address memory v5 panel | 45/64 (paired 21-0) | 31/64 | slot memory | 22 Nov | R4L@5a1c6f8cd | DOC-CLAIM |
| Ring routing at K=8000, Δ=1 | 0.725 | bijection 0.004 | prime/ring probe | 16 Nov | R4L@a4a62b7e3 | DOC-CLAIM |
| Order-free selector exact through EOS | 8/128 lexical, 2/128 native | — | orderfree-21 | 25 Nov | R4L PR #7 | DOC-CLAIM |

## 5. Decisions and pivots

| ID / date | Decision | Quote / reason | Source |
|---|---|---|---|
| 22 Nov | Transformer/hybrid product path archived | "kill it - no new product, archive and return to r4"; CHARTER line 1 "a fast language model that is not a transformer" | R4L@c33f27796 |
| 23 Nov | LM-track stop rule (after 6.138) withdrawn | "we are not giving up on the geometric language model track no matter what … if we cannot accomplish it then the project fails." | R4L@54330ff73 |
| 28 Nov | Move home to R4-Laboratories | GitHub hid UOR-Foundation; no PR could merge | R4L PR #1 |
| 29 Nov | codex-4421 withdrawn | empty retention gate; zero correct complete articles at start | codex-4421 DECISION |
| D92, 30 Nov 03:03Z | Drop the M2 reader line | "Drop the reader line" | R4L PR #240 |
| D93, 30 Nov 03:41Z | Applies to all labs | "Yes, all labs"; "D92 was wrong within the hour" | R4L PR #242 |
| D94, 30 Nov ~04:10Z | Bounded integer dot products admitted (routing, KV reads, hierarchical heads); MMA banned; freeze until Gate 0 | owner directive | R4L PR #247 |
| 30 Nov–1 Dec | Gate 0b/0c/0d/0e/0f/0h each owner-approved by quoted words | e.g. "Yes, run Gate 0d", "Yes, mirror + Gate 0e", "Yes, log the cursor" | R4L PRs #250–#273 |
| 1 Dec | NCQ: reject late-rounded adjoint, global copy suppression, global advancing copy, global coarse mask; no promotion of layer-0 candidate | see MECH-07, 08, 12, 13, 14 | ncq REPORTs |
| 1 Dec | Publish back to UOR, two-commit form; queue SQUASH kept | "that is a decision for the owner, not a side effect of a publish" | UOR@f148a8b01 |

## 6. What went wrong

1. **Interference lives in the shared trunk, not the writer or the KV read** (NCQ-001F/L/M). One native update damages correct replies through input embeddings plus geometric trunk layers (non-additive: 53/48 together vs 57/64 and 57/61 apart); writer-only updates are harmless and useless; no tested update repairs any failure. codex-4421's recheck shows the same signature on the D11 line (lose 46–89, gain 5–9). Inferred root cause: a small shared representation with no protection of retained behaviour; credit assignment is not the bottleneck (001G).
2. **The hierarchical squared-target loss misallocates credit** (001H): inside an already-correct coarse cell it pushes success scores up and failure scores down on the same row (79% opposed). Masking it (001K) made retention worse — the loss's calibration term is load-bearing.
3. **Copying starts but does not continue** (001N): novel values are located 64/64 and abandoned after the first piece; the advancing cursor fixes 5 and breaks 21 partner replies by taking over from a correct read with a frame position. The copy "loses the vote" to the writer prior (claude-465).
4. **Generalisation gap is categorical**: 59/64 on templated Gate0c vs 0/64 on new prose/values for every candidate; Gate0d P fails at response-frame selection before any lookup. Development-panel wins fail sealed panels (105/128 dev → 51/128 and 15/128 sealed, upstream 1–2 Dec).
5. **Instrument defects masqueraded as method failure** on the LM track: the 8-rival kernel cap (1.07 of the 1.71-bit gap), an inverted two-term objective, a DEV leak, a stale mixer label, global-not-causal leakage (−1.02 bits), served-artifact = worst checkpoint (57/256 vs 25/256). The 22 Nov "not a candidate at this scale" verdict was overstated.
6. **Quantised readouts can optimise the wrong thing**: ternary readout lowered train loss while disagreeing with its dense path on 94% of rows (objective saw only 64 selected rivals).
7. **Prompt conditioning is weak**: the S³ carry is worth ≈0.005 BPB for reading the right prompt (#196); Gate 1 loops on ~88% of prompts.
8. **Separate readers solved benchmarks the model could not** (reader A 512/512; tagger-driven exact memory) and were dropped or archived as out of charter.
9. **Infrastructure**: the org outage forced a four-day fork; ncq diagnostic code was never committed (only reports), so 001C–001N cannot be re-run from git; the ChatGPT contribution could not compile, reach Wick, or pass registered-lab CI.

## 7. Links to other groups

- uor-r4 (UOR-Foundation) group: owns all landed content (#4139, #4374, #4375, #4381, #4382, NCQ-001O onward, Gate 0 docs, D92–D94 records, CHARTER, PLAN). MECH-05, 17–24 are theirs in full.
- R4 / lexlean-r4 / webstudio: Studio builds published from R4L gh-pages (28, 29 Nov) and claude-450/452/460 Studio units; uor-r4-wasm-chat.
- SpiralCore / FBS group: FBS e_w payload rescaling, FBS stream reads in codex-18…25 commits.
- History/research (Zenodo, prime-distribution, spectral-bloom): MECH-19 (zeta-zero phase codes, Odlyzko table, prime addressing) and MECH-25 (June prime-router origin).
- Stage 4 concepts: MECH-18 (SH mixing beats Walsh/FNet/CD), MECH-22 (ternary/int8 QAT failure modes), MECH-19 (R4 as prime router).

## 8. Glossary additions

- **NCQ** — native credit/qualification research series (prefix of PRs and branches; "ncq" lab tag), 30 Nov–2 Dec; first R4L appearance `ncq/sc-006b6`.
- **Gate0c / Gate0d P, M, W, Q** — Gate 0c Pool A (train, 1,652 dialogues) / Pool B (64 held-out templated facts); Gate 0d splits: P new prose templates, M novel single-word (multi-token) values, W multiword values, Q multi-token in new prose (claude-458…462).
- **kv-ptr / kv-ptr-adv** — UORBFY04 model with integer pointer/copy readout / with advancing copy cursor (claude-459 / claude-463).
- **Coarse/fine election** — two-level hierarchical output: 64 coarse cells then 64 tokens within a cell.
- **Q15/Q18/Q48** — fixed-point scales (score mass out of 32,768; credit; served prior score).
- **Writer arrays** — `coarse_centroids` and `readout_emb`.
- **Replay digest** — sha256 over a full self-fed panel replay; the parity gate.
- **D84 / D94** — CPU research authority / bounded-dot-product rescope with freeze.
- **Reader line** — separate M2 answer readers (conjunction reader A/C, span reader codex-4422), dropped by D92/D93.
- **Two-term objective** — tail hinge over k rivals plus w × head-margin term.
- **Probe addressing** — readout partition addressed by probes for O(1) serving.
- **Publish (2026-12-01)** — the squash + ancestor-merge return of R4L work to UOR.

## 9. Coverage

| Folder / set | Items | Read fully | Skimmed | Not read | Notes |
|---|---:|---:|---:|---:|---|
| docs-index slice (branch-only docs) | 18 | 18 | 0 | 0 | 13 ncq REPORTs, chatgpt ORDER+REPORT, codex-4421 ORDER/SHEET/DECISION |
| Branches | 26 | 26 (ledger) | — | — | log + landed test for all; docs of landed branches left to uor-r4 group |
| read-binding-hinge commit messages | 298 | ~20 bodies | 298 subjects | — | content in UOR #4381 |
| orderfree-client-state-21 commit messages | 368 | 0 bodies | 368 subjects (sampled) | — | content in UOR #4139; summarised from PR #7 |
| PRs | 109 | ~22 bodies (excerpts) | 109 titles/states | — | via Firecrawl GitHub provider |
| Issues | 166 | 1 (#24 header) | 166 titles | 165 bodies | copies of UOR issues; owned by uor-r4 group |
| Casey-allard/uor-r4, uor-r4-fork-20261128 | 2 repos | diff only | — | — | only gh-pages builds + June copilot branch differ |

## 10. Open questions for Casey

1. The 13 ncq PRs (#258–#275) and their uncommitted diagnostic source on the Mac: port the reports into uor-r4 before the R4/Lexlean merge, and is the `~/uor-r4-ncq-006b` diff preserved anywhere?
2. Was the ChatGPT D85-Joint witness ever run on the real 4420 archive (ignored tests)? If not, is the shared-bank capacity question still open?
3. NCQ-001L/M put the interference in embeddings + trunk layers. Did later work (R4 repo, new agent type) adopt any retention protection (frozen layers, replay, per-family LR) because of this?
4. The 22 Nov decision archived the hybrid exact-memory + LLM product; is the exact Clifford slot memory still intended as R4's memory layer in the canonical model?
5. The prime/zeta routed read passed planted-routing probes; was content assignment or the prime read ever measured inside the LM (MECH-19)?
6. Should the June 9 prime-router origin (Casey-allard `copilot/codebase-explanation`) be kept as the starting exhibit of the thesis?
