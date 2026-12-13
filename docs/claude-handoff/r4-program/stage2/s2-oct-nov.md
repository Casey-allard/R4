# Stage 2 period summary: s2-oct-nov (2026-10-19 to 2026-11-17)

Sources: 26 R4 Claude Code sessions (per-session files in `stage2/sessions/`), uor-r4 main first-parent log for the period (1,126 commits; `/home/user/scripts/stage2/s2-oct-nov/mainlog.txt`), `docs/integration/DECISIONS.md` (D72-D89), `PLAN.md` owner-directions table (Casey quotes, dated), and unit REPORT/DESIGN files on main. Evidence classes: SESSION (transcript read), LOG (repo record/commit), DOC (decision/plan text).

## Dated events
| Date | Event | Source | Evidence |
|---|---|---|---|
| 19 Oct | Charter adopted (D42): client serving allowed; M1 bar (d) integer top-1 via D11 beats unigram 1,226 and T2 6,300 of 14,287 on DEV; legacy crates to be repaired; D41 donor exception (gpt-oss-120b, hard targets only) | DECISIONS.md | DOC |
| 20 Oct | Q8 legacy crate port: CBOR/BLAKE3 address subset for r4g1, #2800 | session_01YPnTFq64LQ7t19wkuoggzm | SESSION |
| 20 Oct | uor-hygiene ported to Rust (#2815); Python harness mirror retired (#2817) | session_01U93GLkRuPVonhWG1oqrq75, session_01NisMFyAX8ksbU5YutxXqMS | SESSION |
| 20-22 Oct | The loop (D43-D59, from Ron Brazil's Loop Kit): one unit per fresh session, cross-vendor exact-head review | DECISIONS.md | DOC |
| 23-24 Oct | 70 PRs merged, no issue closed, every lab stalled on unanswered asks -> D65 single-lab rule, D66-D71 "nothing waits on my decision" | DECISIONS.md; session_011oDuEzrrzr4yfYxhx4ZY4H | DOC/SESSION |
| 24 Oct | D72 (D11 READY until a lawful model is exported; Hopf split: kept-fibre READY, sector routing PARKED), D73 (float-trained counts once exported), D74 (spin-native and ternary/XOR READY) | DECISIONS.md | DOC |
| 24-25 Oct | Casey: "please reign in the project sprawl..." -> D77 PLAN.md is the one plan; "please dont let us get locked down in CI hell" -> D76; D78 exact solve closed ("16 sessions went into closing the last 0.03%"); D79 M1 closes without the trunk | DECISIONS.md, PLAN.md | DOC |
| 25 Oct | W2 code-utilization diagnostic: trained 16-bit address key loses to fixed lists; code+previous-token table 7,262 vs 6,300 | session_01GE6dZ5gqdpGcGLWQgYZUiM (#3186) | SESSION |
| 27 Oct | Casey: "we may have to pause ... refocus on exactly what mechanisms we need ... from first trained token to last emitted word" -> pipeline map (#3334): five gaps incl. served decoder 345 vs evaluated 7,813; five identical runs 745-3,845 | session_014aP9Y7qk6c2DATkyGHEvbj | SESSION |
| 28 Oct | Pivot to diagnosed roadmap; "I don't care what we serve at long as it is cheap"; Hopf/golden-ratio router to be re-read; D80 integer multiply, D81 integer divide in serving (six exact units had made serving 11.3x faster; later 270 -> 4,829 tok/s per Stage 1) | PLAN.md, DECISIONS.md | DOC |
| 29 Oct | Casey: "normalize the mechanisms so they ALL LINE UP ... token -> vector -> vector -> integer -> token ... we got lost fixing tests and bookkeeping" -> one-model-end-to-end order; D82 held-out-phrasing bar (f) | PLAN.md | DOC |
| 30 Oct | D83 M1 complete: antigravity-110 UORLUT01 artifacts pass six bars (DEV 7,002/7,001 vs T2 6,300; p-f 7,850/7,872; Apple M1 11,026/10,573 tok/s); limitation 0.625 of p-f references are verbatim TRAIN replies | DECISIONS.md | DOC |
| 1 Nov | D84 CPU training program ("dude I am the owner and I am giving you approval...") | DECISIONS.md | DOC |
| 3 Nov | Train-as-served 10x fault: QAT stand-in omitted PRODUCT_EXP=-32 (gradient wrong, 8.6x); 35.4M tiny GPU jobs per gate; step cost 6.9x -> 1.85x (#3587) | session_014aP9Y6SaJN9XcyhcrQ4k8K | SESSION |
| 6 Nov | Model beats T2 on human held-out text at seed 1 by ~16,000 rows (claude-297/301) | session_01CxjRmmTBDXC1PXN2QbwkXs; claude-375 | SESSION/LOG |
| 7 Nov | Pipeline-first decision (checkpoint -> integer artifact -> scored reply; I-xc byte-exact export, I-c scorer parity) | Stop-hook text in Loopkit session | SESSION (indirect) |
| 9 Nov | Scorer plumbing units (claude-340 #3896, claude-341 #3901) | sessions _8YjC7..., _9Y9FPr... | SESSION |
| 9 Nov 23:54Z | Casey: "testing for the tests again ... horribly off track ... ARE WE ON THE RIGHT TRACK OR NOT???"; served model 0/256 complete replies; "the project never chose what plays the role of attention"; 449 PRs since 29 Oct, ~100 touched training/serving | session_01CxjRmmTBDXC1PXN2QbwkXs | SESSION |
| 10 Nov 00:02Z | Casey stops everything; handoff to Fable 5.2 (`HANDOFF-fable-5.2.md`, laptop only); pods deleted | same | SESSION |
| 10 Nov | claude-345 (Fable): "The engine is on track. The model is not." 1,112,576 learned values, 94% token table; one design (E8 address memory, state-keyed margin read); Casey "Yes, start" | session_014aP9Y81q5jHxWpDo6dsL6U; claude-345 DESIGN.md | LOG |
| 10-14 Nov | claude-346-374: E8 address memory, place read, copy rules, serve-again, pair experts, pair rows (+4.60 pts exact) | main log | LOG |
| 13 Nov | D85 native default; Casey: "I thought we were training directly to vector space, carrying the same space, and serving the same space with identical attention mechanisms" | DECISIONS.md | DOC |
| 14 Nov | Mechanism audit -> #3969: 12 core modules off the trained/served path (incl. a softmax oracle); pair experts replace replies; one-vector roadmap V0-V5 | sessions _8rex9..., _7yuVH... | SESSION |
| 14 Nov | V0: vector state alone gives ~half of exact replies; facts come from exact turn-memory table | claude-376 REPORT | LOG |
| 14 Nov | Docs freshness (#3975, #3976) | sessions _7vdns..., _6fGne... | SESSION |
| 15 Nov | V2(a) reads behind flags (#3978); V2(b) selection: Flock-g picks the asked fact 504/512 but R_ask <=0.023 vs 0.90 ("learned but not used"); payload |p|/|x| 0.026, diluted by 4-pick mean | sessions _8q3UB..., _7552F...; REPORTs 386/387 | SESSION/LOG |
| 15 Nov | V1 carry across windows: Floor | claude-380 REPORT | LOG |
| 15 Nov | D86 donor release (gpt-oss-20b on wick); pilot 220.7 kept tok/s, ~10x slower than assumed | claude-390 REPORT | LOG |
| 15 Nov | Codex native-space-state-contract and Q31 state units (D85 line) | main log | LOG |
| 16 Nov | D87 DeepSeek V4.1 Flash donor, reasoning kept, 1B; D88 4 pods $43.41/h ("1270$ sped is ridiculous"); D89 stream from API; 1.0096B kept tokens sealed (#4028) | DECISIONS.md, prep sheet, claude-400 REPORT | DOC/LOG |
| 16 Nov | V3 pair rows served as integer rows: 423->524, 409->516 exact; artifact 116 MB vs 19 MB | claude-384 REPORT | LOG |
| 16 Nov | Casey: "do we have attention working in vectorspace yet? ... audit before we waste 3 days on the wrong mechanism?" -> "Make the discrete model's integer state the one base" ("Yes, that base"); 16 Nov goal: 1B-param-equivalent model on wick, served on the M1; written-state count model track (claude-409) | PLAN.md | DOC |
| 16-17 Nov | D87 dedup/contamination audit: shared spans 964 per mille copied (claude-411-420) | main log | LOG |

## Narrative (period)
The period opens with governance: a charter (D42), a multi-lab "loop" with cross-vendor exact-head review, and Rust-only tooling. Within four days the machinery itself became the problem: 70 PRs merged with no issue closed, labs stalled on unanswered asks, CI gates failed mostly on bookkeeping. Casey cut it back (D65-D71, D76, D77: "reign in the project sprawl"). On 27-29 Oct he asked twice to "refocus on exactly what mechanisms we need ... from first trained token to last emitted word" and named the line token -> vector -> vector -> integer -> token; the pipeline map found that the served decoder was not the evaluated one (345 vs 7,813) and that training did not repeat. Serving was unblocked by allowing integer multiply and divide (D80/D81), and M1 closed on 30 Oct (D83) on a next-token bar whose own limitation note says it reads new phrasings into known reply kinds.

From 29 Oct to 9 Nov the autonomous Opus loop ran ~450 PRs under the one-model-end-to-end order; about 100 touched model code. On 9 Nov Casey read the served replies (0 of 256 complete; "Your friend's name is basalt lo.") and called it "testing for the tests again". The diagnosis that followed is the period's central finding: the architecture had no mechanism that chooses what to read by meaning; every working read was keyed by token identity, and 94% of learned values were the token table. Casey stopped all compute and handed the project to Fable 5.2.

Fable's design (claude-345) kept the integer engine and rules and proposed an E8-addressed memory and a state-keyed margin read. Its first four days nevertheless produced mostly narrow serving rules and exact tables (pair experts, serve-again, pair rows). On 13 Nov Casey's "I thought we were training directly to vector space ... identical attention mechanisms in training and serving" became D85 (one native integer state, bit-identical train and serve). The 14 Nov audit and the one-vector roadmap then tested the attention gap directly: V0 showed facts came from the exact turn table; V2(b) showed a state-keyed Flock read can learn where to look (97% correct pick) while its payload, injected after the last layer and averaged over four picks, does not change the prediction. On 15-16 Nov the programme pivoted to data: a gpt-oss-20b pilot and then a 1B-token DeepSeek V4.1 Flash reasoning corpus, and on 16 Nov Casey set the next goal (a 1B-parameter-equivalent model on wick, served on the M1) and the written-state count-model track.

## Where it went wrong (period findings)
1. Proxy metrics and gate machinery displaced the goal: slot-recall panels, EOS stop rates, sheet FIT reviews and CI bookkeeping were optimised while no served reply was read (Casey 29 Oct, 9 Nov; claude-345).
2. No meaning-keyed attention existed; reads were keyed on token identity / previous token, so "My job is X. I live in Y." is undecidable for the read (Loopkit session, claude-345).
3. Capacity sat in the token table (1,048,576 of 1,112,576 values); W2 showed the learned 16-bit address code was a bottleneck below the previous-token table.
4. Two model paths (float FBS trunk vs discrete M1) never joined; served vs evaluated decoders diverged; the QAT stand-in had a missing exponent that destroyed learning until 3 Nov.
5. When reads did learn to select (V2(b)), the payload path (placement after layer 6, mean pooling, pre-final_norm scale 0.026) nullified them; fixes were deferred to later units.
6. Gains in exact replies came from lookup tables (turn memory, pair rows, pair experts), inflating panels without learned recall; much of the geometric library (12 core modules) was off the served path.

## Coverage
- Read (newest transcript page incl. final report or compaction summary): 20 sessions — Loopkit (2 pages), handoff (2 pages, thin), end-to-end gaps, docs audit, 93 pages, docs site, V2(a), V2(b), W2, bench feed, pipeline map, 10x fix, scorer timer, red panel, reorg 1, reorg 2, retire Python, hygiene, Q8.
- Reconstructed from repo records only (transcript not read, context budget): V3, D41 pilot, DeepSeek corpus, throughput probe; most of the handoff session (units claude-345-374).
- Skipped per brief: Free local disk (title only), two storage-cleanup sessions (noted).
- Failed/limits: no call errors; the limit was size. Pages hold ~100 events (2-5 minutes of activity) with very sparse human text, `result` events carry empty text, and traversal is sequential, so multi-day sessions (Loopkit 24 Oct-10 Nov; handoff 10-14 Nov; reorganization 19-24 Oct) could not be read from the start. Their initial prompts and mid-session Casey messages were not seen except as quoted in PLAN.md/DECISIONS.md and compaction summaries.

## Open questions for Casey
1. Can you share `local/claude/HANDOFF-fable-5.2.md` and `local/claude/one-vector-roadmap-2026-11-14.md` (laptop-only, never committed)? They are the period's two key planning documents.
2. What exactly was "copying and pasting" on 10 Nov 00:02Z (the trigger for the handoff)?
3. Was the 7 Nov pipeline-first decision yours or the lab's? It appears only in a Stop-hook goal text.
4. Did V2(b)'s named payload fixes (first pick only, after final_norm, earlier depth) ever run, or did the 16 Nov pivot to the discrete integer base and count model supersede them?
5. The 28 Oct note asks to re-read "the archived hopf golden ratio complex - riemannian bridge we used for the original prime router or angular router": what did that bridge do, and which repo holds it?
