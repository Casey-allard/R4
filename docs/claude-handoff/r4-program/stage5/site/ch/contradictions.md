# Appendix: contradictions register

Every contradiction recorded by the six Stage 3 theme ledgers and the Stage 2 timeline (§5), deduplicated (`stage3/contradictions.md`, 13 Dec 2026). Ids are cited in the chapters as [contradiction C-NN]. Kinds: **C** a claim against what the code or measurement shows; **N** two numbers for one quantity; **T** two dates or orders of events; **D** a path, attribution, version or hardware label; **P** a process record against practice. "Right / resolution" is the theme ledger's judgement, made against code, run records or git dates; "open" means no source settles it. The last column names where each was found (theme-ledger numbering, e.g. "ledger-models C1", is that ledger's own and differs from the register ids).

**Totals:** 96 distinct contradictions (Claims vs code / evidence 44, Numbers 27, Dates and sequence 14, Paths, attributions, versions, hardware 7, Process and records 4); 10 open, 86 resolved or reframed. Raw rows before merging: 103.

## Claims vs code / evidence (44)

| # | topic | source A | source B | right / resolution | status | found in |
|---|---|---|---|---|---|---|
| <a id="C-01"></a>C-01 | Cost of fixed Hopf routing vs learned gating | "< 10% PPL cost" / "8% cost" (INC_0171 note, Zenodo 19243034, NotebookLM briefings) | gate was never trained (code); dense 135.14 at 30% params (INC-0172) | B: the comparison baseline was an untrained gate; the <10% cost figure stands, the attribution to geometry does not (PERMUTED 164.41 = HOPF 164.54) | resolved | ledger-routing X2; timeline §5 #10; ledger-models C12 (with routing X2); ledger-process C14 (with routing X2) |
| <a id="C-02"></a>C-02 | Hopf vs k-means sectors | INC-0144: Hopf concentrates 31.2% vs k-means 3.1% | router-research README: "kmeans is generally stronger than phase2" (post-growth MSE) | both true on different metrics; neither is a task result | resolved (reframed) | ledger-routing X4; geometry L-01 |
| <a id="C-03"></a>C-03 | Prime-transport delayed retest | prime-router report §6; uor-r4 prime_router_geometric_context_evidence.md: "signal distributed along the geodesic path" | cited table: last_only 1.000 (signal is the last token only) | B | resolved | ledger-routing X5 |
| <a id="C-04"></a>C-04 | "Hopf map runs in integers" in uor-r4 | early uor-r4 docs | docs/geometry/hopf-observation.md: float helpers decode to f64; Q30 version exists, unused Also: prime_route_attention::UnitS3Q30::hopf decodes to f64 while native_geometric::hopf_metric::UnitS3Q30::hopf_project is integer (telemetry only); neither is exact (truncating shifts). | B (docs self-correct) | resolved | ledger-routing X7; X13; ledger-geometry #2; routing X7/X13 |
| <a id="C-05"></a>C-05 | S³ = S²×S¹ | R4 w_rotor doc and vision text; Casey memory note; Zenodo Z5 TPT; Studio HUD | topology: π₁(S³)=0 ≠ ℤ; uor-r4 docs reject the global identification | B: S³ is a non-trivial S¹-bundle over S², locally S²×S¹ over a chart only | resolved (terminology) | ledger-routing X8; geometry L-06 |
| <a id="C-06"></a>C-06 | PrismModel role in the served artifact | survey 03: "the certified routing layer of the served artifact" | code: legacy feature and one test only | B | resolved | ledger-routing X9; ecosystem L-03 |
| <a id="C-07"></a>C-07 | Zeta ring | Casey 16 Nov: "Our archive is wrong - zeta ring does work" | claude-112 P8 loss; R4L ring probes pass only with planted routing; fair test never built | unresolved; fair test with random-bijection control specified, not built | open | ledger-routing X10 |
| <a id="C-08"></a>C-08 | "Collision-free" addresses | Hex-Hive "Deterministic Collision Avoidance" theorem; wasm-chat E8 snap "zero-collision"; R4 sovereignModel.ts:138 "collision-free … UOR addresses" | lattice snaps are many-to-one; R4 addresses are 64-bit text hashes; theorem is a non sequitur | B | resolved | ledger-routing X11 |
| <a id="C-09"></a>C-09 | "Zero-weight" prime router | prime-router README; Drive briefings | GloVe dimensions, trigram transitions, Ollama/Gemma voice (uor-r4 evidence note §4) | B | resolved | ledger-routing X14 |
| <a id="C-10"></a>C-10 | Who chooses the prime-router window | prime-router docs: least geodesic / projection energy | #969: max projection norm, Hopf values recorded after selection; replication: identity bias flips 54% of choices | B | resolved | ledger-routing X15 |
| <a id="C-11"></a>C-11 | "Gated Delta-Rule" memory in R4 | R4 code and briefs | no prediction subtraction; scalar per-mode keys | diagonal gated linear attention, not a delta rule | resolved | ledger-read C6 |
| <a id="C-12"></a>C-12 | WQ/WK zero gradient generality | TRUNK-SPEC E3 states it generally | ARCHITECTURE-GAP-ANALYSIS:46: "measured on the older checkpoint … unconfirmed" | true where measured; predicted generally by Prop 5.1; count is checkpoint-bound | resolved | ledger-read C7 |
| <a id="C-13"></a>C-13 | Starling as softmax-free progress | labs: "KEEP, recall 0.780 5/5" | needed a softmax teacher and 2× budget (same entry; uor-r4-archive-28) | partial support only | resolved | ledger-read C8 |
| <a id="C-14"></a>C-14 | #969 verdict | PROCEED_TO_I1 | transfer 0/6 (#970, #983) | verdict was about fixture determinism, not capability | resolved | ledger-read C9 |
| <a id="C-15"></a>C-15 | M2 headline | 512/512 (milestones.json, reader A) | STATUS M2 437/512 saved replies, 0/128 transfer (uor-r4-archive-29) | different mechanisms (reader A vs AERM) and dates; neither is the model | resolved | ledger-read C11; ledger-process C12 (with read C11) |
| <a id="C-16"></a>C-16 | R4 recall_exact complexity | "hash-table lookup" (r4-09) | code scans all slots linearly for exact sign-code match (lib.rs:504-506) | functionally identical; O(slots) per query, not O(1) | resolved | ledger-read C13 |
| <a id="C-17"></a>C-17 | "Training the snap in does not recover it" (icosian QAT) | lab README: QSe (2^e norm) vs post-hoc probe with f32 norm | like-for-like f32-norm QAT arm (QSf +0.103) beats post-hoc +0.141 | both numbers right; the conclusion holds only for the 2^e-norm arm | resolved | ledger-geometry #3 |
| <a id="C-18"></a>C-18 | B3 E8 weight-code kill | uor-r4-archive-26 / gapfill-20: "3-bit E8 4.89 nats worse than 4-bit RTN" as a negative for E8 | code: encoder is a heuristic over ≤512 of 65,536 codewords | the kill measured the encoder, not E8 | resolved | ledger-geometry #4 |
| <a id="C-19"></a>C-19 | SpiralCore anchor-orbit graph | v69 page: "15-edge graph" on 16 roots | Stage 1: 9–13 distinct targets per root | the latter | resolved | ledger-geometry #8 |
| <a id="C-20"></a>C-20 | Intra-coset inner products in 2I ⊃ Q₈ | spiralcore-32: ∈ {0, ±1} | recomputed {0, −1} (−1 for antipodes) | consistent subset, more precise | resolved | ledger-geometry #9 |
| <a id="C-21"></a>C-21 | SH vs Walsh mixer | r4labs-18: dyadic SH 6.2706 beats Walsh 6.3230, "class effect is real" | labs-05: Walsh equivalent to SH at endpoint (6.3470 vs 6.2706); labs-04: SH vs box inside noise | both are dyadic averages; "SH beats Walsh" is weak (2 seeds, gaps 0.05–0.08) | resolved (weak claim) | ledger-geometry #10 |
| <a id="C-22"></a>C-22 | Hopf coordinates used in AMR | LM used dims (0,1,2,3) though a comment says "after PCA" | release bundle uses (3,65,2,21) "selected via proxy optimization" | different artefacts; neither is a learned ℂ² structure | resolved | ledger-geometry #12 |
| <a id="C-23"></a>C-23 | "The E8" | CHARTER §3.1: E8 = H4 ⊕ φH4 (icosian) | SpiralCore / uor-matmul / Atlas use D8 ∪ (D8+½) | two realisations; the action-carrying map between them is not established | open | ledger-geometry #13; ecosystem L-29 |
| <a id="C-24"></a>C-24 | R4 expert health | "alive experts 118–120/120" | ~80% dead hidden units (v8 brief) | both; the first measures selection, not use | resolved | ledger-geometry #14 |
| <a id="C-25"></a>C-25 | Cause of 270 → 4,829 tok/s serving speed-up | core-docs MECH-core-06: "once D80/D81 allowed integer mul/div"; s2-oct-nov: "six exact units made serving 11.3× faster" | uor-r4 docs/model/pipeline-map.md:400: exact structured kernels 270 → 3,042–3,044, then mul/div → 4,829/4,827 (≈17.9× total) | B: ~11× from kernels, ~1.6× from hardware mul/div | resolved | ledger-models C1; timeline §5 #14 |
| <a id="C-26"></a>C-26 | Geometric vs transformer gap (Nov) | 22 Nov probe 2.80 bits (log2(rank+1), 8-rival cap, 6.3 M) | 27–28 Nov 0.292 bits (log2(rank+2), 256 rivals, cosine, 3.2 M) | different metric, scale and objective; most of 2.80 was the rival-cap defect (inferred) | resolved | ledger-models C5; ledger-process C8 (with models C5) |
| <a id="C-27"></a>C-27 | D97 server operation | survey / uor-r4-loop-25 title "XOR/popcount" | ternary-serve lib.rs:108–117 AND + popcount on bit planes | code: AND | resolved | ledger-models C10 |
| <a id="C-28"></a>C-28 | Butterfly orthogonality | butterfly_rotor.rs:209–213 "exact SO(2) (‖B‖₂ = 1)" | Q15 rounding of three shears | bijective, not exactly norm-preserving | resolved | ledger-models C11 |
| <a id="C-29"></a>C-29 | "Qwen3" engines V14/V15 | names and headers ("Qwen3-distilled", ">10k tok/s") | code: 8 literal paragraphs / passages | not Qwen3, not models | resolved | ledger-models C14 |
| <a id="C-30"></a>C-30 | Geometric stack parity | "viable and adopted as main-line core" (cycle 4, 1.998 vs 2.011 nats) | 0.05% geometric arithmetic; readout 99.97% of compute; generated code useless | parity was of a dense model; geometry not responsible | resolved | ledger-models C16 |
| <a id="C-31"></a>C-31 | Icosian QAT expectation | expectation that STE would recover snap loss | 11 Oct: STE does not recover single-snap +0.141; STE-trained activation snap worse than post-hoc | recorded negative for naive QAT on a coarse group codebook (but see geometry #3: f32-norm arm did recover part) | resolved | ledger-models C17 |
| <a id="C-32"></a>C-32 | M1 meaning | STATE.md M1 row: "good enough to carry chat" | D83 "not useful chat"; CHARTER §1 "no model holds a useful conversation" | D83 / CHARTER | resolved | ledger-process C11 |
| <a id="C-33"></a>C-33 | lexlean-r4 "verified all controls" after 3 Nov | README / claims | 5022f737 removed Lean calls from the conformance gate | unverified since 3 Nov | resolved | ledger-process C13 |
| <a id="C-34"></a>C-34 | "Single source for claims" | CHARTER / AGENTS R1, CONFORMANCE.md | conformance register: 33 IDs from the R4G1 era; M1/M2 models absent | register stale | resolved | ledger-process C17 |
| <a id="C-35"></a>C-35 | Ratchets enforce "no softmax" | uor-r4 ratchets / lexlean check-measures | Tsallis-16, entmax and quantised Qwen3 pass them | ratchets are lexical, not semantic | resolved | ledger-process C18 |
| <a id="C-36"></a>C-36 | Exact-matmul authority | uor-r4 #621: "uor-matmul owns exact matmul" | uor-matmul cites uor-r4 OpKernel as its no-multiply authority | circular | open | ledger-process C19 |
| <a id="C-37"></a>C-37 | Forged certificates | Certify-trait docs: forged outcomes "structurally impossible" | Trace::try_from_events takes any fingerprint; verify_trace passes it through; public / doc-hidden constructors | B for verify_trace certificates; A holds for sealed Certify façade outputs | resolved | ledger-ecosystem X2, C3 |
| <a id="C-38"></a>C-38 | Single content hash for UOR artefacts | uor-addr 0.4.0 (17 Nov): "Prism, PrismPM, Hologram and the hub all address content as blake3" | PrismPM ADR-017 (13 Nov): .holo named by SHA-256 UORC, "BLAKE3 survives nowhere" | both true of their repo on their date; ADR-019 (25 Nov) moved to one manifest identity; no single scheme today | open | ledger-ecosystem X3 |
| <a id="C-39"></a>C-39 | Expressivity of the critical identity | UOR docs: critical identity gives universal expressivity | group closure ⟨neg, bnot⟩ = 512 affine maps (dihedral D₂₅₆) | B | resolved | ledger-ecosystem X6 |
| <a id="C-40"></a>C-40 | What "R4's runtime" is | Hologram: quantised Qwen = "R4's runtime" | uor-r4 CHARTER: R4 is not a transformer; D90 Studio-only exemption | B | resolved | ledger-ecosystem X9 |
| <a id="C-41"></a>C-41 | UORR4V13 dense matmul count | D91: dense_matmul_ops == 0 | every linear layer is an integer GEMV | both under "no float GEMM"; the label is misleading | resolved | ledger-ecosystem X10 |
| <a id="C-42"></a>C-42 | Atlas numbers 12288 / 96 | Atlas folklore: E8 invariants | formalisation: defined products from O = 8 (12288 = 96·128 = 48·256) | B | resolved | ledger-ecosystem X13 |
| <a id="C-43"></a>C-43 | "R4 uses vRAM" | survey: 8 hits | hits are GPU VRAM | B | resolved | ledger-ecosystem X14 |
| <a id="C-44"></a>C-44 | Spherical harmonics in the model | Casey 29 Sep: "the big Lie group win"; thesis brief calls Hopf + SH "our data structure" | uor-r4 has no SH implementation; PI review 16 Nov deferred l ≥ 2; first SH memory is R4's L = 4 harmonic_mem (12 Dec) and the causal dyadic SH mixer (Nov, −0.186 at n = 512) | SH entered code only in Nov–Dec 2026 | resolved | timeline §5 #15; geometry L-11/L-12 |

## Numbers (27)

| # | topic | source A | source B | right / resolution | status | found in |
|---|---|---|---|---|---|---|
| <a id="N-01"></a>N-01 | INC-0171 PTB perplexities | "97.20 / 104.98 / 105.02" (Prime-Analysis TM/geometric-routing-hopf/…Hex Hashing.pdf) | 152.26 / 164.54 / 164.41 (AI-Research inc0171_lm_integration.json) | B: the json is the run record; A has no source | resolved | ledger-routing X1; ledger-geometry #1 (dup of ledger-routing X1) |
| <a id="N-02"></a>N-02 | Large-K occupancy law at K=5,000 | INC-0170 header: ratio ~4.4×, ORIG ~419, PERM ~1,840 | json: 2.64×, ORIG 639, PERM 1,684 (formula gives 386 / 1,707) | json; header has arithmetic slips | resolved | ledger-routing X3 |
| <a id="N-03"></a>N-03 | Hopf sector occupancy in uor-r4 | uor-r4-gapfill-25: "43/512 after a signed projection" | RESEARCH: "16 → 456 of 512" | both: D3 protocol (7 → 43) vs scale run (16 vs 456) in #430 | resolved | ledger-routing X6 |
| <a id="N-04"></a>N-04 | KVAR accuracy | "KVAR 0.83" (docs/mechanisms/exact-memory.md) | 0.8235 and 0.7157 on two seeds (same page's table) | 0.83 is the better seed rounded; report both | resolved | ledger-read C3 |
| <a id="N-05"></a>N-05 | R4 hmem read scale | "q·M/16384" (stage1 r4-06, v17) | v7/v8 read (q·M)>>12 (model.rs:1072) | both true for their versions | resolved | ledger-read C4 |
| <a id="N-06"></a>N-06 | R4 hmem saturation bound | stage1 r4-06: "bound is not a bound when ‖x‖~2048" | model.rs:1050 comment: "impossible to saturate ±16384" | Stage 1 right for v6 (one write can be 32,768); comment right for v7/v8 (invariant 8,192, re-derived) | resolved | ledger-read C5; models L-28; ledger-models C9 (with ledger-read C5) |
| <a id="N-07"></a>N-07 | Pair rows served counts | 423→524, 409→516 (uor-r4-loop-13, claude-384 served) | 431→527, 413→521 (core-43) | different units/seeds (float claude-370 vs served claude-384, inferred); not re-checked | open | ledger-read C10 |
| <a id="N-08"></a>N-08 | kv-ptr sealed panel series | stage1: 51/15/22/7/21 | intervening non-sealed reads 44, 60, 56, 72, 51 (claude-470/471/474/477/481) | both true; do not mix dev variants into the sealed series | resolved | ledger-read C12 |
| <a id="N-09"></a>N-09 | Two-icosian result vs dense | core-19: "+0.0012 vs dense" | labs-20: "+0.020" | same run: +0.020 vs float quaternion Q256c, +0.0012 vs dense D152 | resolved | ledger-geometry #5 |
| <a id="N-10"></a>N-10 | Small integer rotations (R16) | "157 rotations, finest 7.15°, 15 rational norm" | cannot all hold for one k range | internal inconsistency | open | ledger-geometry #11 |
| <a id="N-11"></a>N-11 | M1 decode speed | D83 / labs / loop: 11,026 / 10,573 tok/s | pipeline-map bar-f and integer README: 10,876 / 10,566 | two measurements (D83 artifact run vs bar-f); cite both | resolved | ledger-models C2 |
| <a id="N-12"></a>N-12 | V13 Qwen3-0.6B parity | receipt JSON: top-1 100%, KL 0.027825 | OVERHAUL-VERIFICATION.md: 91.67% (11/12), KL 0.025384 | likely different builds; 12 prompts either way | open | ledger-models C4 |
| <a id="N-13"></a>N-13 | lut-stack/8 size | "2.085 B parameters" (lexlean-r4 4196ddcb) | 188,728,472 bytes on disk | 0.73 bit/param ⇒ a count of table capacity, not weights | resolved | ledger-models C7 |
| <a id="N-14"></a>N-14 | Hopf-MoE size | preset "hopf-moe-380m" | 403.0 M counted (91.5 M active) | name ≠ count | resolved | ledger-models C8 |
| <a id="N-15"></a>N-15 | Earlier serving speed | Casey 8 Dec: "~200k tok/s" for earlier uor-r4 models | measured: TLA 77,342 tok/s 1T; M1 11k; R4 v18.1 147–174k tok/s on 32 threads | no single-stream 200k measurement found | open | ledger-models C15 |
| <a id="N-16"></a>N-16 | Lessons with guard: none | Stage 1 uor-r4-gapfill-14: 15 of 25 | grep of docs/harness/mistakes/L-*.md: 14 | 14 | resolved | ledger-process C1 |
| <a id="N-17"></a>N-17 | Pre-registration verdicts | uor-r4-gapfill-15: FIT 286, PENDING 13, NOT_FIT 12, other 2 | last verdict per sheet: 293 / 11 / 8 / 1 | method difference (first vs last verdict line); FIT 91–94% either way | resolved | ledger-process C2 |
| <a id="N-18"></a>N-18 | AIR gate notes | early-routing-07: 267 | ls docs/governance/gates: 265 (at 0e8a4f5) | 265 | resolved | ledger-process C3 |
| <a id="N-19"></a>N-19 | D87 corpus cost | uor-r4-loop-17 / -gapfill-07: "about \$617" corpus-only | claude-400 REPORT:50: ~\$854 corpus-only (pods \$237 + API \$617), ~\$879 balance-based | \$617 is the API share; total ~\$854 | resolved | ledger-process C4 |
| <a id="N-20"></a>N-20 | C4 starting gap | BLOCKERS headline "1.71 bits behind" | BLOCKERS table: 6.2706 vs 4.4285 = 1.842 | 1.71 is after the LR sweep (6.1346); first run 1.84 | resolved | ledger-process C5 |
| <a id="N-21"></a>N-21 | C4 final gap | core-32 / labs-01: 0.292 (cosine) | r4labs-17: 0.347 two-seed linear; 0.248–0.271 equal budget | configs of one doc; report "0.25–0.35, flat in budget" | resolved | ledger-process C6 |
| <a id="N-22"></a>N-22 | C4 top-1 ratio | BLOCKERS:508, core-32: 1.23× | r4labs-17: 1.26× | different runs (cosine vs linear) | resolved | ledger-process C7 |
| <a id="N-23"></a>N-23 | Resource ledger growth | knowledge-bases-10: ~66 extensions, 135M → 477M ms (~95 h) | cloud FINAL:603: +110.9 h in 143 h, limit raised 109.8 h | different windows; both show no effective ceiling | resolved | ledger-process C16 |
| <a id="N-24"></a>N-24 | Number of hash schemes in R4 artefacts | uor-core: "four hash schemes" | ledger-ecosystem: five (R4 kappaDigest is a 64-bit FNV/Murmur-style label) | five | resolved | ledger-ecosystem X4, C20 |
| <a id="N-25"></a>N-25 | lexlean-r4 BLAKE3 vectors | conformance lists 35/35 (from 1 Nov) | docs/BLAKE3.md: 18/35; Lean stopped running 3 Nov | 18/35 is the last kernel-run evidence | resolved | ledger-ecosystem X8 |
| <a id="N-26"></a>N-26 | Best discrete top-1 under the rule freeze | 463 (K16; uor-r4-core-docs) | "65 and 463 of 14,287" (uor-r4-archive) | 463 best; 65 an earlier arm | resolved | timeline §5 #13 |
| <a id="N-27"></a>N-27 | Lab activity vs commit activity peaks | loop units peak week of 2 Nov (404, DeepSeek CPU program) | uor-r4 commits peak weeks of 2 Nov (529) and 12 Oct (487); all-repo peak week of 9 Nov (4,111, UOR framework/Hologram) | plot uor-r4 separately from ecosystem repos | resolved | timeline §5 #17 |

## Dates and sequence (14)

| # | topic | source A | source B | right / resolution | status | found in |
|---|---|---|---|---|---|---|
| <a id="T-01"></a>T-01 | M1 close date | 26 Oct: docs/labs/m1-close-saved-model CLOSED_PASS on five bars | 30 Oct: D83 "M1 complete", six bars incl. held-out-phrasing bar (f) from D82 | both: lab close 26 Oct, milestone declared 30 Oct | resolved | ledger-models C3; timeline §5 #1 |
| <a id="T-02"></a>T-02 | How D59 ended | uor-r4-loop-02: one blocked reviewer stalled setup PRs (README) | DECISIONS D59: "Ended by the owner on 2026-10-22 ('End D59 now')" | both: owner ended it for that reason | resolved | ledger-process C15 |
| <a id="T-03"></a>T-03 | Agent-written dates | AIR INC-0162 "2025-07-17" | repo dated Mar 2026 | use git dates | resolved | ledger-process C20 |
| <a id="T-04"></a>T-04 | When uor-r4 became Rust | 10 Jun: PR #1 "R4 prime router", first Rust import (uor-r4-archive) | 18 Jul: "migrate to uor-r4 Rust; no-matmul/no-transformer charter" (knowledge-bases, claude.ai project doc 12a) | Rust import 10 Jun; charter and migration burst (296 commits, week of 20 Jul) mid-July | resolved | timeline §5 #2 |
| <a id="T-05"></a>T-05 | When softmax/matmul were first banned | 18 Jul charter v0 lists no softmax and no serving matmul (knowledge-bases, DOC-CLAIM) | D0 (19 Sep) first written definition; the Oct float stack served a softmax read until D23 (12 Oct) | July charter = aspiration; D0 / D23 / D25 the binding rules | resolved | timeline §5 #3 |
| <a id="T-06"></a>T-06 | D23 date | "~Oct 11" (uor-r4-core-docs §5.1) | 12 Oct 12:17Z, #2251 (s2-sep-oct, uor-r4-archive) | 12 Oct (primary GitHub record) | resolved | timeline §5 #4 |
| <a id="T-07"></a>T-07 | D0 date | 16–17 Sep: proposed by the Claude audit ("what does no-matmul ban"), cards P1–P6 | 19 Sep: D0-a signed by Casey (DECISIONS-2026-10-19) | proposed 16–17 Sep, adopted 19 Sep | resolved | timeline §5 #5 |
| <a id="T-08"></a>T-08 | uor-r4 founding date | 9 Jun first commits (repos.tsv, r4labs-fork) | 10 Jun PR #1 (uor-r4-archive); "Jun 9–10 prime-router webapp" (knowledge-bases) | 9 Jun founding, 10 Jun first Rust PR and UOR rebase | resolved | timeline §5 #7 |
| <a id="T-09"></a>T-09 | Length of the programme | "two-year developmental history" (20 Aug 2026 AI-written audit) | Casey: "almost 3 years of research"; earliest dated material 19 Nov / 27 Dec 2023 | ~3 years (Nov 2023 → Dec 2026); routing for LLMs began 3 Mar 2026 | resolved | timeline §5 #8 |
| <a id="T-10"></a>T-10 | First "R4" | 16 Feb 2026 conjecture_r4_candidate (ℝ⁴ ≅ ℂ² prime embedding) | 9 Jun 2026 first "R4" in a commit message; 23 May "R4 Prime Router" name; "Riemannian" reading 10 Apr | stages of one word: ℝ⁴ (Feb) → R⁴ tangent space (Apr–May) → product name (May–Jun) | resolved | timeline §5 #9; routing L-34 |
| <a id="T-11"></a>T-11 | Why the repo moved to R4-Laboratories | s2-nov-dec: "work moves ≤28 Nov", cause asked as an open question | r4labs-fork: GitHub hid the UOR-Foundation organization on 28 Nov; no PR could merge; published back 1 Dec | r4labs-fork answers it | resolved | timeline §5 #11 |
| <a id="T-12"></a>T-12 | Hopf-MoE status on 8 Dec | knowledge-bases: "8 Dec charter reinterpreted; Hopf-MoE 380m main line" | r4.md: 8 Dec 19:22 Studio brief "STOP all current work on the 300M/403M scratch Hopf-MoE model, the Rust trainer…" | both the same day: main line in the morning (port, PR #4632), stopped in the evening for Gemma QAT | resolved | timeline §5 #12 |
| <a id="T-13"></a>T-13 | When static Hopf gating was abandoned | May 2026 (PA-D8, month only, from a PDF) | 26 Mar INC-0171 already showed Hopf ≈ permuted; 5 Apr Hopf demoted to baseline | substance dates 26 Mar–5 Apr; CSV places it 20 May (DOC-CLAIM) | resolved | timeline §5 #16 |
| <a id="T-14"></a>T-14 | Codex presence | s2-aug-sep-cowork: Codex "Astra" master session 12–14 Sep | uor-r4-loop: Codex absent from loop until 14 Nov (left 26 Oct, re-registered 11 Nov) | both: worked pre-loop (Sep), left 26 Oct, returned 11 Nov | resolved | timeline §5 #18 |

## Paths, attributions, versions, hardware (7)

| # | topic | source A | source B | right / resolution | status | found in |
|---|---|---|---|---|---|---|
| <a id="D-01"></a>D-01 | Flock-g 494–504/512, R_ask 0.023 attribution | claude-380 (stage1 uor-r4-core-docs MECH-core-13) | claude-387 (session 014aP9Y7y) | both wrong: claude-386 REPORT.md (selection test); 387 is the payload probe | resolved | ledger-read C1 |
| <a id="D-02"></a>D-02 | #1014 raw JSON path | docs/r4_softmax_end_to_end_attention_1014_raw.json (knowledge-bases-07) | archive/… at 55cbc3b24 | moved; cite archive path | resolved | ledger-read C2 |
| <a id="D-03"></a>D-03 | w_rotor init line | survey 02: model.rs:510 | Stage 1 r4: model.rs:557 | 557 at R4@7252cc3; 510 an earlier version | resolved | ledger-geometry #7 |
| <a id="D-04"></a>D-04 | GLLM v10 hardware | receipt filename rtx5090_… | device compute capability 8.9 (RTX 4090) | RTX 4090 | resolved | ledger-models C13 |
| <a id="D-05"></a>D-05 | uor-matmul licence | LICENSE file: MIT | Cargo.toml: Apache-2.0 | unresolved | open | ledger-ecosystem X7 |
| <a id="D-06"></a>D-06 | Origin of uor-r4's coi-serviceworker.js | survey 04: from VerdantUI | file header: upstream Guido Zuidhof v0.1.7 | B | resolved | ledger-ecosystem X11 |
| <a id="D-07"></a>D-07 | uor-foundation crate version | uor.foundation advertises v0.3.1 | uor-r4 pins v0.5.2 rev 51c0138 | B is what R4 lines use; the site is stale | resolved | ledger-ecosystem X12 |

## Process and records (4)

| # | topic | source A | source B | right / resolution | status | found in |
|---|---|---|---|---|---|---|
| <a id="P-01"></a>P-01 | INC-0172 kill | pre-registered rule: REFINE with aux loss 1e-3 / 3e-2 | commit 4c339b9 killed it as "wrong baseline" (26 Mar) | the pre-registered rule; the kill removed the stronger baselines | resolved | ledger-routing X12 |
| <a id="P-02"></a>P-02 | Charter vs practice on transformer comparisons | CHARTER §3.10 / D28 (13 Oct; owner direction on #820, 3 Oct): no transformer comparisons until native works | 22–28 Nov matched-transformer benchmark ran (L-MODELS-20) | practice violated the charter; flag | resolved (flagged) | ledger-models C6; timeline §5 #6; process |
| <a id="P-03"></a>P-03 | D95/D96 recorded? | DECISION-LOG.md:12-13: owner "two calls - 1, yes. 2, yes" (5 Dec) | DECISIONS.md lacks D95/D96 (STATUS.md:29 "await the maintainer's entry") | approved, unrecorded at 12 Dec | open | ledger-process C10 |
| <a id="P-04"></a>P-04 | uor-matmul's role in uor-r4 | uor-r4 #621 (12 Aug): uor-matmul "owns exact matmul for r4" | D29 (19 Oct): removed from the graph | B current; A never formally revoked by a decision naming uor-matmul | resolved | ledger-ecosystem X5 |

## Open items (need an owner answer or a re-run)

- **[C-07](#C-07) Zeta ring** — unresolved; fair test with random-bijection control specified, not built (ledger-routing X10)
- **[N-07](#N-07) Pair rows served counts** — different units/seeds (float claude-370 vs served claude-384, inferred); not re-checked (ledger-read C10)
- **[N-10](#N-10) Small integer rotations (R16)** — internal inconsistency (ledger-geometry #11)
- **[C-23](#C-23) "The E8"** — two realisations; the action-carrying map between them is not established (ledger-geometry #13; ecosystem L-29)
- **[N-12](#N-12) V13 Qwen3-0.6B parity** — likely different builds; 12 prompts either way (ledger-models C4)
- **[N-15](#N-15) Earlier serving speed** — no single-stream 200k measurement found (ledger-models C15)
- **[P-03](#P-03) D95/D96 recorded?** — approved, unrecorded at 12 Dec (ledger-process C10)
- **[C-36](#C-36) Exact-matmul authority** — circular (ledger-process C19)
- **[C-38](#C-38) Single content hash for UOR artefacts** — both true of their repo on their date; ADR-019 (25 Nov) moved to one manifest identity; no single scheme today (ledger-ecosystem X3)
- **[D-05](#D-05) uor-matmul licence** — unresolved (ledger-ecosystem X7)

## Patterns

- **Headline numbers without a run behind them.** The INC-0171 PDF perplexities, the "<10% cost" attribution, the INC-0170 header ratio, "~200k tok/s" and the C4 "1.71 bits" all differ from the run record; in every case the json, log or derived arithmetic is right and the prose is wrong. Rule for the thesis: cite the artefact, never the summary.
- **Names that overclaim the code.** "Levi-Civita" transport, "Gated Delta-Rule", "exact SO(2)", "XOR/popcount", "collision-free", "Qwen3" engines, "structurally impossible" forgery, "verified all controls": each was checked against code and fails as named (the mechanism itself often works as something smaller).
- **Status files that pass what the bar fails.** milestones.json M2 512/512 vs blind 51/128; STATE.md "M1 carries chat" vs D83; conformance "35/35" vs 18/35 kernel-run. Status was written by the same agents that ran the work.
- **Two dates for one event** usually means "artefact passed" vs "decision recorded" (M1 26 vs 30 Oct; D0 16–17 vs 19 Sep). Both are kept; the thesis should say which one it plots.
- **Charter vs practice.** The matched-transformer comparator and the 22 Nov probe ran while D28 forbade them, and produced the only external yardstick; D95/D96 were approved but never recorded.
