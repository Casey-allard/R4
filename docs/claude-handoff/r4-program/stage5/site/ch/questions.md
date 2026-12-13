# Appendix: open questions for Casey


All open questions from Stage 1 (19 files, 142 questions), Stage 2 (`timeline.md` §7 and the period files, 34) and the six Stage 3 theme ledgers (50), **226 in all**, merged into **34 questions**. They are ranked by how much the thesis depends on the answer:

- **Tier 1 (Q1–Q10)** — the thesis's central claims are worded one way or the other depending on the answer. Without these the blueprint cannot say what R4 is, what the data structure is, or which result is the headline.
- **Tier 2 (Q11–Q29)** — the answer changes one chapter's verdict, a figure, or a name used throughout.
- **Tier 3 (Q30–Q34)** — provenance, missing artefacts and side lines; they change citations and appendices, not verdicts.

Source keys: `s1 <file>#n` = Stage 1 file, nth open question; `s2 <file>#n` = Stage 2; `s3 <theme>#n` = Stage 3 theme ledger "Open questions for Casey", item n. The default the thesis will use if there is no answer is given in *italics*.

## Tier 1 — central claims

<a id="Q-01"></a>
**Q1. What does "R4 is a prime router" mean?** (a) primes as exact identities, with gcd/divisibility composition for memory and objects; (b) routing compute or experts per token by geometry; (c) the Studio routing requests to engines and content across the UOR network; or the six-prime ↔ bivector chart, or OSPF-like advertised cells? The evidence supports (a) as mathematics and (c) as built; (b) was tested repeatedly and never beat a random partition.
*Default: define it as (a) + (c), and present (b) as the tested-and-failed hypothesis.*
Sources: s3 routing#1; s1 early-routing#7; s1 spiralcore#2; s1 uor-r4-core-docs#2; s1 infra#4; s1 prism-lexlean#5; s1 uor-r4-gapfill#8; s1 uor-r4-code#8.

<a id="Q-02"></a>
**Q2. Which "R4" is canonical, and is it structured?** ℝ⁴ ≅ ℂ² (first dated 16 Feb 2026), "Riemannian 4" / ℍ with Spin(4) ≅ SU(2)×SU(2) acting by q ↦ a q b⁻¹, the R⁴ tangent space (May), or the product name? And in the current stack, is R4 the Spin(4) quaternion space with a group action, or block-wise ℝ⁴ with none?
*Default: R4 = the programme name; the math object is "ℝ⁴ ≅ ℍ, used block-wise without a group action in code".*
Sources: s1 knowledge-bases#4; s1 prime-analysis#5; s2 s2-origin#3; glossary §1 (R4).

<a id="Q-03"></a>
**Q3. Which model and weights are "the R4 studio weights we go with", and what merges back?** R4 native UORL (v17/v18.1/v19), the Gemma-4 QAT upload, the Hopf-MoE UOR4 v2, Butterfly V4, D97, or none yet? Is Hopf-MoE still a candidate after the 8 Dec stop? Is the Gemma KL model or the Qwen2.5 `.uor-r4.bin` still a Studio fallback? Which lexlean-r4 parts carry over (M1 spec and controls, holo kernels, MVM, engine)?
*Default: R4 UORL native line is the candidate; everything else is history.*
Sources: s2 timeline#5, #6; s1 uor-r4-code#1; s1 r4#5; s1 lexlean-r4#4; s3 models#7 (D97 dropped or paused?).

<a id="Q-04"></a>
**Q4. Is R4's geometry meant to learn?** `w_rotor` has no gradient: the S³ state, the Hopf base point, the SH basis values and (until v8) the expert router are functions of a frozen random projection. Was that intended? Relatedly, the Hopf-MoE's S³ point is a golden-ratio hash of `token & 4095` (12 ids per hash on a 49,152 vocab) with no π: S³ → S²: was it meant as a positional feature or a stand-in for a learned Hopf state, and who wrote `train_uor_r4_gpu.py`? Was the AMR permutation null re-tested for it? Should it get one control run with the S³ bias shuffled or zeroed?
*Default: report the geometry as untrained and its contribution as unmeasured.*
Sources: s3 routing#2, #3; s3 geometry#1, #7; s3 models#1; s1 r4#1; s1 uor-r4-code#2; s1 knowledge-bases#2; s2 s2-nov-dec#1.

<a id="Q-05"></a>
**Q5. What exactly is "Hopf + spherical harmonics as our data structure"?** Harmonics on S² (what all code uses: the R4 L = 4 memory and the Fibonacci-lattice SH mixer) or on S³ = SU(2) (characters χ_ℓ, multiplicity (ℓ+1)², what a quaternion state naturally carries)? Is the Q30 kept-fibre Hopf projection (`hopf_metric.rs`, base point on S² + fibre phase) meant to return as the routing/memory key? Is there a formalisation (R4 `formal/`, lexlean-r4) that should be cited? Did any loop-era model use Hopf or SH in its forward pass (the record says no)?
*Default: thesis states SH entered code only in Nov–Dec 2026, on S², and that the kept-fibre map exists but is unused.*
Sources: s3 geometry#8; s1 uor-r4-code#3, #4, #5; s1 uor-r4-core-docs#1; s1 prism-lexlean#3; s1 uor-r4-loop#6; contradictions.md (SH in the model).

<a id="Q-06"></a>
**Q6. Will the held Hopf retained-fibre language test (#2825) be run?** It was pre-registered FIT on 25 Oct and held; it is the only untested form of the Hopf idea the vision depends on.
*Default: listed as "the one decisive experiment not run".*
Sources: s3 routing#4; s1 uor-r4-labs#5; s1 uor-r4-loop#5.

<a id="Q-07"></a>
**Q7. Is the 11 Oct icosian result the headline for nanoquantization?** The icosian-pair + 2-bit mantissa model reached dense quality (1.5148 vs 1.5136 BPB; ~19–20 bits per quaternion vs 128) and was stopped by the 12–13 Oct float-training bans. Present it as the strongest positive result for "Hopf/2I structure enables nanoquantization"? Re-run under current rules (ternary activations, integer serving)? Two arms found naive STE snapping worse than post-hoc: does the later R4 / Hopf-MoE QAT rely on a different method?
*Default: yes, headline positive result, with the QAT-vs-post-hoc caveat.*
Sources: s3 geometry#3; s3 models#5; s1 uor-r4-labs#2, #3; s1 uor-r4-archive#3.

<a id="Q-08"></a>
**Q8. Were the 12–13 Oct rules (D23 no softmax anywhere, D25 no matmul in training, D32 no float) a cost decision that overshot, or a purity rule?** Your 18 Oct reason was "ban expensive operations". Did D23 mean to cover training-time teachers and losses (every learned read that worked needed one)? What was the intended gradient path for hard selection under D23? Was D23 triggered by the geometry audit (#2186, 0.05%) or the starling result? Should 12 Oct → 7 Dec be presented as the main wrong turn?
*Default: "a cost rule that overshot into training", with D97's reversal quoted.*
Sources: s3 process#4; s3 read#1; s2 timeline#2; s2 s2-sep-oct#1, #5; s1 uor-r4-core-docs#3; s1 uor-r4-archive#2; s2 timeline#1 (was the July charter v0 a document?).

<a id="Q-09"></a>
**Q9. What is the reference yardstick?** The 27–28 Nov matched-transformer comparator (gap 0.25–0.35 bits, flat in budget) ran while D28/§3.10 forbade it: sanction it as the reference and add a standing "measuring stick only" exception? Should R4's Rung 2 bar be the uor-r4 KN count model (order ≥ 3) instead of a bigram? Which metric of record (BPB, panel + tok/s, rank-code bits log₂(rank+1) vs log₂(rank+2)) and which validation corpus (slice256m, full2b, clean_direct)?
*Default: C4 as the reference; KN count model as the native bar; BPB on clean_direct.*
Sources: s3 process#2; s3 models#2; s1 uor-r4-core-docs#4; s1 uor-r4-labs#1, #7; s1 r4#6.

<a id="Q-10"></a>
**Q10. Errata and withdrawals for published claims.** Zenodo 19243034 (AMR) rests on INC-0171 (untrained gate, permuted ≈ Hopf; the INC-0172 kill skipped its own REFINE rule; dense FFN 135.14): erratum? 20045543: annotate or withdraw? Prime-router Table 6 (450–1,280 Gbps, "PT-X1000…M1 Proxy") and Zenodo 20091456: any measurement? Mersenne preprint 20009490 (p = 182,589,953 = 7 × 26,084,279, so M_p is divisible by 127): record as falsified? Withdraw the "Deterministic Collision Avoidance" theorem? Does INC-0156 retract INC-0148's spectral claim? Mark Z4 (stranger's ORCID) superseded? Treat NotebookLM briefings and decks as communication artefacts, not evidence?
*Default: the thesis lists each as "claim not supported by its own record" and recommends errata.*
Sources: s3 routing#7; s1 early-routing#1, #2, #4; s1 early-routing-gapfill#4; s1 uor-r4-archive#1; s1 prime-analysis#3, #6; s1 knowledge-bases#5; s1 early-routing#9 (correct the uor-r4 evidence note).

## Tier 2 — chapter verdicts, figures and names

<a id="Q-11"></a>
**Q11. Zeta ring: "Our archive is wrong — zeta ring does work" (16 Nov).** What result is that based on? The fair ring test with a random-bijection control was specified, not built; was the prime/zeta read ever measured inside the LM? Is the zeta construction meant to carry semantics or only exact identity?
Sources: s3 routing#6; s1 uor-r4-labs#4; s1 r4labs-fork#5; s1 uor-r4-archive#6.

<a id="Q-12"></a>
**Q12. The 600-cell q/k codebook (Role 2, D8 Rung 0.5).** Was the snap of #1017's q/k blocks (600-cell vs k-means-120) or the P4 placement refits ever run (Drive, wick)? Dropped deliberately on 26 Sep or lost in the rule freeze?
Sources: s3 read#2; s3 geometry#6; s1 knowledge-bases#3.

<a id="Q-13"></a>
**Q13. Which E8 for R4?** Icosian E8 (2I ∪ φ2I, H4) or the D8-coset E8 (SpiralCore, Cl(0,6), uor-matmul, Atlas)? Was a bridge carrying the actions worked out (anchors.rs says not)? Accept that the B3 negative measured a heuristic encoder (≤512 of 65,536 codewords), not E8? Is an E8 (QuIP#-style) weight code still of interest, e.g. hologram-compute's 1-bit e8cb tier? Was using the 15-way frame index or all 240 roots considered? Does R4 use 96 / 48 / 12288 anywhere?
Sources: s3 geometry#4, #5; s1 uor-core#5; s1 hologram-research#4; s1 spiralcore#4; s1 prism-lexlean#2.

<a id="Q-14"></a>
**Q14. One canonical identity (hash) for R4 artefacts.** BLAKE3 over a uor-addr canonical form (upstream's answer, with safetensors/GGUF skeletons and Bao leaves) vs SHA-256 (ADR-017), BLAKE2b-96 (UOROBJ01), object-v1 SHA-256, R4 `kappaDigest`? Upgrade uor-r4 from uor-addr 0.2.0 to 0.4 before the merge? Make R4's `uor://r4/cl06/...` labels real κ-labels? Publish R4 weights on HoloHub as κ block lists?
Sources: s3 routing#5; s3 ecosystem#1, #2, #11; s1 uor-core#3; s1 spiralcore#6; s1 prism-lexlean#7; s1 hologram-research#5.

<a id="Q-15"></a>
**Q15. What "certified" means for R4.** `verify_trace` copies the fingerprint and recomputes nothing; `Trace::try_from_events` lets a caller certify any fingerprint. Should R4's certificate story rest on recomputation (re-hash + integer forward-pass replay)? Wrap any current line as a `PrismModel`, or retire the pipeline for R4? Should Alex Flom be told about the forgeable constructor?
Sources: s3 ecosystem#4; s1 uor-core#4.

<a id="Q-16"></a>
**Q16. The word "proved".** Relabel LexLean / lexlean-r4 "proved/verified" as "instance-checked"? Was the removal of `lexlean verify` from lexlean-r4's conformance gate on 3 Nov (5022f737) intended, and should it be restored? Are 35/35 BLAKE3 and 403/403 Object really verified (docs say 18/35, 331/403)? Do TF1 and UorMatMul.lean exist anywhere (21 uor-matmul "some-true" claims and uor-r4 #457–#464 cite them)?
Sources: s3 process#5, #7; s3 ecosystem#5; s1 lexlean-r4#2, #3; s1 uor-core#1.

<a id="Q-17"></a>
**Q17. R4's memory design.** Is the 88-token maximum half-life of the SH memory intended (short cache plus Clifford store for long range), or should a head approach λ = 255–256 with a true delta (projection) erase? Should Rung 1 stay a gate when it measures the Clifford hash table (+2048 logit) rather than the network? Is the exact Clifford slot memory / the uor-r4 object store (READY, 138 tests, unused) the intended durable memory? Should a hinge-trained sign-key read (READ-MATH H-C) with MQAR restored be R4's first read experiment? Is Tsallis-16 "native" for the thesis?
Sources: s3 read#3, #4, #5; s1 r4#2; s1 r4labs-fork#4; s1 uor-r4-code#8.

<a id="Q-18"></a>
**Q18. What D97 readmits.** Was the D97 MatMul-free LM (the only natively served model writing coherent text) dropped or paused on 8 Dec? Does D97 readmit uor-matmul (exact GEMM, table path, (max,+)) for training or teacher code? Is a ternary or E8 table path (table read + add) a lawful served kernel under §3.3 + D94? Is R4's served path bound by §3/§3.6 (its `f32x4.relaxed_madd` scaling)?
Sources: s3 models#7; s3 ecosystem#3; s1 uor-core#2; s1 infra#1, #5.

<a id="Q-19"></a>
**Q19. The decision record before the merge.** D95 (pods with notice) and D96 (quaternion / Cayley–Dickson block products) were approved 5 Dec and are not in DECISIONS.md: ratified? Rebuild the record from DECISION-LOG / owner-decisions.json? Who was the "coordinator" that approved units on 6 Dec, and should D65–D69 ("nothing waits on the owner") survive? Rebuild the conformance register (all 33 IDs are R4G1-era)? Should M2 be reported as unmet on the in-model path (best blind 51/128 vs bar 52) rather than reader A's 512/512? M1 close: 26 Oct (lab) or 30 Oct (D83)? Is wick the intended training machine for the final model, and is rented compute allowed by default while D95 is unrecorded?
Sources: s3 process#1, #3; s1 uor-r4-core-docs#7; s1 uor-r4-loop#1, #2, #4; s1 uor-r4-gapfill#6, #7; s2 s2-nov-dec#2; s2 timeline#4.

<a id="Q-20"></a>
**Q20. The R4 "H4 120-icosian" router.** Does it have an intended geometric definition (nearest 600-cell vertex) that the integer hash (dom·30 + sign ⊕ shell + frame mod 120) was meant to approximate?
Sources: s1 r4#3.

<a id="Q-21"></a>
**Q21. The gain channel.** Does R4's rotor keep a quantized radius (gain–shape), as the 25 Sep review recommended (dropping it cost 2–4 dB), or only direction?
Sources: s3 routing#9; s1 uor-r4-gapfill#2.

<a id="Q-22"></a>
**Q22. The "golden radial bridge" / "hopf golden ratio complex-Riemannian bridge" (28 Oct re-read request).** What did that bridge do in the original prime or angular router: a routing step, or a scale/gain step (the re-read places it as a level, matching the gain r)?
Sources: s3 routing#8; s2 s2-oct-nov#5.

<a id="Q-23"></a>
**Q23. "S³ → S²×S¹" wording.** Replace everywhere (R4 code comment, Studio HUD, Z5, V14 doc) by "S³ → S² with a kept fibre phase in a stated chart"?
Sources: s3 geometry#2.

<a id="Q-24"></a>
**Q24. Exact non-abelian state tracking.** 2I lanes tracked A5 exactly in the sandbox but hurt the LM (+0.121 nats). Is exact state tracking still part of what R4 must do (for prime routing or memory)?
Sources: s1 uor-r4-gapfill#3.

<a id="Q-25"></a>
**Q25. Is a count model with a small geometric core acceptable as "the model"?** TRUNK-SPEC rows are close to an n-gram model; the FBS projection collapsed to one signed gather per block. Success (weightless) or failure (no learned capacity)? Revisit prime-product pair rows (the only served gain on the one-model line) under D97?
Sources: s1 uor-r4-core-docs#6; s1 uor-r4-code#6; s1 uor-r4-loop#7.

<a id="Q-26"></a>
**Q26. Names before the merge.** May the thesis rename colliding objects ("RV64 sandbox" for `uor-r4-mvm`, "SpiralCore-geometry" vs "SpiralCore-transfer", "Prism route policy" for FA-87; is the uor-r4 FBS the same object as the FBS v3.0 spec)? Give the Studio-exempt Qwen3 V13 path its own public name and state D90 wherever it ships? Re-word D91's `dense_matmul_ops == 0`? Rename or remove V14/V15 (8 hard-coded paragraphs) and the lut-stack/8 reply-table chat? Should Hologram stop calling the quantised Qwen runtime "R4"?
Sources: s3 ecosystem#10, #11; s3 models#8; s1 hologram-research#1, #3; s1 lexlean-r4#5, #6; s1 infra#3; s1 uor-r4-core-docs#5; glossary §1.

<a id="Q-27"></a>
**Q27. Licences.** What licence will R4 carry? Who packages GPL/LGPL/BSD notices and sources for the v86 / SeaBIOS / Linux 6.18.7 binaries? Fix uor-matmul's MIT file vs Apache-2.0 manifest? License afflom/containers before any reuse?
Sources: s3 ecosystem#8; s1 infra#2, #9.

<a id="Q-28"></a>
**Q28. The Studio shell.** Does the R4 React Studio replace the Foundry fork, and which Foundry parts move (Forge kernel, FA-96/97 MCP grants, FA-87 route policy, `uor-hologram`)? Rebase onto Foundry ≥ b2fa950 for FA-96/97? Is a small signed companion binary acceptable for the local `/v1` API, or browser-only? Is the agentic-IDE Studio the product shell R4 ships in?
Sources: s3 ecosystem#7, #9; s1 prism-lexlean#6; s1 uor-r4-gapfill#5.

<a id="Q-29"></a>
**Q29. Hologram.** Was the 11 Dec trial agreed, and is it known that by 12 Dec 23:31Z Hologram replaced the runtime with its own LexLean Q8_0 engine? Is HOLOGRAMTECH Hologram Technologies' org, and is its BitNet/Ternary-Bonsai serving the comparison class for R4's nanoquantization?
Sources: s1 hologram-research#2, #6.

## Tier 3 — provenance, missing artefacts, side lines

<a id="Q-30"></a>
**Q30. Missing primary sources (can you share or point to them?).** ψ programme artefacts (`project_handoff_state.json`, A4 cache, `ARTIFACT_INDEX.csv`); `PrimeRiemannBridge*.lean`; the 2023–Apr 2026 chat-export archive; the Mersenne/MRS paper (Z3); `ACTIVE_STATE.md` / `KILL_LIST_TRACKER.md` after 26 Mar; a pre-5 Apr prime-transport working copy; the second angular-routing preprint DOI and the five ORCID papers; `HANDOFF-fable-5.2.md` and `one-vector-roadmap-2026-11-14.md`; `VERDANTUI-STUDY.md`; UOR-ATLAS-FORMAL-001 and its author; the NCQ diagnostics on the Mac (`~/uor-r4-ncq-006b`); Gate 2E logs; the July "charter v0"; what happened in uor-r4 17 Jun – 13 Jul; Gemini / NotebookLM takeout May–Jul; ChatGPT chats 4–13 Mar; "U^3 AP work" and "U^4 and C^4 manifold"; the 22 Feb "zeta zeros in higher dimensions" chat; authorship of the 16 Sep external review, the v4 Coupler and `Spiralcore_Runtime.py`.
Sources: s1 prime-analysis#1, #2; s1 knowledge-bases#1, #6; s1 early-routing-gapfill#5; s1 early-routing#6, #8; s2 s2-oct-nov#1; s1 infra#10; s1 prism-lexlean#1; s1 r4labs-fork#1; s1 r4#4; s2 timeline#1, #3; s2 s2-origin#1, #4, #5, #6; s1 uor-r4-archive#7; s1 spiralcore#5.

<a id="Q-31"></a>
**Q31. Total compute spend.** Is there a running total (Runpod, Vast, Hetzner, DeepSeek API, D87 pods, desktop sessions)? None exists in the repos; #2037's log is not committed.
Sources: s3 process#6; s1 uor-r4-gapfill#4.

<a id="Q-32"></a>
**Q32. Numbers with no measurement found.** "~200k tok/s" for earlier uor-r4 models (which model, hardware, single stream or batched?); wasm-chat WebGPU tok/s / TTFT literals; V13 parity (receipt 100% / KL 0.0278 vs OVERHAUL 91.67% / 0.0254); held-out BPB for lut-stack/8, GLLM or Native Q31; the A5 "rotor" lift (+0.054 AUC at h = 50) under a circular-shift null; any evaluation of `r4-prime-router-wasm`; SH-mix float-train runs; translated retrieval vs an ANN baseline cold; were AMR dims (3,65,2,21) re-selected on held-out data; cause of rising bits after ~4k steps on the 941 M corpus; the D85-Joint witness on the real archive; V2(b) payload fixes; #846 S4 certification / F0; Plan A dev-panel overlap; any result from the 25 Sep–2 Oct cloud sandbox independently re-run; hardware-counter energy for D5-a residency; was any pre-8 Dec Python Hopf-MoE run (bug B1) used for a decision?
Sources: s3 models#3, #4, #6; s1 early-routing#5; s1 lexlean-r4#7, #8; s1 prime-analysis#4, #8; s1 uor-r4-code#5; s1 early-routing-gapfill#2; s1 early-routing#3; s1 uor-r4-labs#6; s1 r4labs-fork#2; s2 s2-oct-nov#4; s2 s2-aug-sep-cowork#3; s2 s2-sep-oct#3; s1 uor-r4-archive#4, #5.

<a id="Q-33"></a>
**Q33. Process and people.** Why was the 25–28 Sep cloud lab track stopped, and were its §7–§11 read (multipliers ≤ 0.4% of energy; HQMQ prior art)? What did Antigravity's plan say, and the 12 Sep "binding review packet" and 10–11 Sep "permission issue" sessions? Why did Kimi and DeepSeek leave the loop (12 and 17 Nov)? Codex topic-slug units 21–24 Nov: inside the launcher? Was the 7 Nov pipeline-first decision yours? What was "copying and pasting" on 10 Nov? What drove the repo moves UOR-Foundation → R4-Laboratories → back? Require non-author review of trainer code in the merged repo? Did you set `R4_ENGINE=off` on 2 Dec? Keep the rule30 loop shape? Was D94 a retroactive ruling on claude-448? Did the D87 corpus's lack of told facts drive the move to curated SFT data? Is any M2 result in late Nov valid evidence of reading (dev 105 vs blind 7–51)? When and how did you meet Alex Flom and the UOR group? Should authorship of the UOR slice repos (Flom, Ari, Knapp; agent-written) be stated?
Sources: s3 process#8, #9; s1 uor-r4-gapfill#1; s2 s2-aug-sep-cowork#4, #5; s2 s2-sep-oct#4; s1 uor-r4-loop#3, #8; s2 s2-oct-nov#2, #3; s2 s2-nov-dec#3, #4, #5, #6; s1 lexlean-r4#1; s1 hologram-research#7; s2 s2-origin#2; s1 uor-core#6.

<a id="Q-34"></a>
**Q34. Side lines: in or out of the thesis?** MUDBench (planned R4 testbed or archived with Skymetrix?); Iso-Symmetry closure σ as an R4 metric?; f1 vs your topological-RH thread; shannon (`lake build` clean? d = 340 bound submitted?); the v4 coupler's N = 2 Kuramoto premise; "Hologram / R⁴ Formal Monograph" (24 Jul) and the name's lineage; OpenTelemetry operator (hosted K8s tier?); vTensor as a GGML oracle under D97; paging (vRAM / OPFS) as a memory-footprint source; the Foundry semantic router as R4 lineage; the UOR Atlas's role in R4; running UORust over uor-r4; topological-RH and "modular prime rattling" drafts as history; the MVM networking contribution and SpiralCore as "R4's networking protocol"; the SpiralCore capacity test and deterministic backward; retention protection after NCQ-001L/M; the 9 Jun prime-router origin as the opening exhibit; the INC-0055/0059/0064 "user clarification" lines; describing the March router as S³-angular rather than hyperbolic H⁴; `question-causal-state` scripted policies; reopening the starling read under D97; D0's meaning ("ban the linear map or the multiplier?") and whether it was written down; T1/R4G1 formally retired after #840/#842?; uor-matmul fork GEMV upstreamed?; `w_conv`/`w_sh_out` 0.5 clamp; the `/8 → /7` anchor fix upstreamed; tracking upstream LexLean v0.4.x; LexLean gap A/B/C proposals for lexlean-r4?; orphan `uor-r4-model-source` and `cayley_dickson.rs` abandoned?; is uor-matmul's coded / zero-decode tier related to UORLUT01 or R4's ternary format?
Sources: s1 early-routing-gapfill#1, #3, #6; s1 prime-analysis#7, #9; s1 uor-core#7, #8; s1 spiralcore#1, #3, #7, #8, #9; s1 hologram-research#8; s1 infra#6, #7, #8; s1 prism-lexlean#4, #8; s3 ecosystem#6; s1 r4labs-fork#3, #6; s1 uor-r4-labs#8; s2 s2-sep-oct#2; s2 s2-aug-sep-cowork#1, #2, #6; s1 r4#7; s1 lexlean-r4#9, #10; s1 uor-r4-code#7; s1 infra#5.

## Coverage check

Every question in the inputs is assigned to one of Q1–Q34 above (226 → 34). Largest merges: Q4 (9 sources on the untrained geometry), Q1 (8 on "prime router"), Q30 (24 missing-source requests), Q32 (22 unmeasured numbers). The four questions asked independently by the most groups — what "prime router" means, whether `w_rotor` should learn, the kept-fibre test, and D95/D96 — are Q1, Q4, Q6 and Q19.
