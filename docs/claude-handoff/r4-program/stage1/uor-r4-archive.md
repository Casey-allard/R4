# Stage 1 — uor-r4-archive: UOR-Foundation/uor-r4 `archive/` (except `archive/labs/`), `bake-off/`, `projects/`

Status: COMPLETE (Stage 1, 2026-12-13).

## 1. Scope and method

- Repo: UOR-Foundation/uor-r4, working tree `/home/user/src/full/wt/UOR-Foundation__uor-r4` at `55cbc3b24` (2026-12-12). Citations are `uor-r4@55cbc3b <path>:<line>` unless a different commit is named.
- Slice: everything under `archive/` except `archive/labs/` (another agent), plus `bake-off/` and `projects/` at repo root. On disk this is 7,748 files (all types); the docs-index slice is ~3,940 doc files. Largest parts: `archive/history/github-archive-2026-10-15/` (2,495 issue/PR markdown exports #1–#2495, 2026-06-10 → 2026-10-15, plus JSON), `archive/history/branch-archive/` (222), `archive/integration/` (420), `archive/vendor-snapshots/` (1,121 incl. `uor_standards`), `archive/lab-state-20261009/` (405 records), `archive/handoff/` (291 under cloud-20260928), `archive/evidence/` (~370), the ~340 `archive/*.md` root records, `projects/` (riemann-lean, spiralcore, wasm-gemm-gnaf, uor-cuda-inverted-file, research-archives), `bake-off/` (7).
- Method: (1) scripted index `/home/user/scripts/uor-r4-archive/index.tsv` (path, bytes, date, title, catalog outcome/line, verdict-word counts, numeric-hit count) joined to the repo's own machine catalog `archive/catalog.jsonl` (1,176 records with outcome, research line, mechanisms, headline numbers); (2) a second scripted index of the 2,495 GitHub issue/PR exports (number, type, state, dates, title, keyword hits); (3) full reads of the consolidating documents and the key reviews/evidence named in the brief; (4) targeted reads of issue/PR exports for decision points. Nothing was built or run; only python `-I` analysis scripts in `/home/user/scripts/uor-r4-archive/`.
- Evidence classes: VERIFIED-CODE (read in code at the cited commit), VERIFIED-LOG (read in a committed run artifact/log/record with hashes), DOC-CLAIM (stated in a doc, artifact not checked), UNVERIFIED.

- Read fully: `archive/integration/stuck-point-review-response-2026-09-24.md`; `archive/native_geometric_direction_review_973.md`; `archive/prime_router_geometric_context_evidence.md`; `archive/local_geometric_attention_969.md`; bodies of PRs #1, #1198, #1370, #1443, #1449, #1456, #2251, #2263. Read by section: `archive/RESEARCH-2026-10-20.md` (§§ measurement discipline, what works, what is closed, the pattern, coherent-text answer, instruments that could not fail); `archive/integration/DECISIONS-2026-10-19.md` (head of every D0–D39 entry); `archive/integration/review-2026-09-16/03-results-ledger.md` (§§0, 1.1–1.6, 2, 3, 4, 5.6) and `06-external-corpus.md` §2 (Zenodo). Machine-summarised: all 1,176 `catalog.jsonl` records (one-liners for the Sep–Oct lines quoted below). Spot-verified against primaries: recovery-2026-09-08 (3500 mW constant, >260×/>100× withdrawn), debanding 0.2348→0.8948, #841 free-running, #2263 BPB pair.

## 2. Narrative summary

`archive/` is uor-r4's sealed memory: a byte-identical move (Oct 2026 reorganisation) of the `docs/` research records, a 2,495-item GitHub issue/PR export to 15 Oct, branch patches, lab state and cloud hand-offs. It records the programme from the first Rust commit (PR #1 "R4 prime router", 10 Jun 2026) to the October rule freeze.

The arc has five eras. **(1) Prime-router port, Jun–Jul.** The Python prime-router (S³ session vector, prime-factor index, Ollama voice) was ported to Rust as `UorR4Router`; the geometric-context claim was registered only as "some-true" because the language came from the backend LLM. **(2) Transformerless/TLA/R4G1, Jul–Aug.** A teacher-distilled, multiply-free integer lookup engine (graded codes, Hamming region cover, Q8.8 scoring, shift-add dot) with κ-pinned certificates; it ran 77k tok/s but at 31.7% teacher agreement, answered ~85% of positions by exact-context lookup, generalised at 1.8% top-1 off exact context, and free-ran into cycles (S3: "the gap is total"). The geometric router beside it reached MRR 0.88 only after a category error (routing vector vs content vector, #486) was found; Hopf sector transport, Cayley–Dickson, FMM, E8 group-keying and code-space subdivision all measured dead. The governing lesson: **resolution levers never helped; evidence-quality-per-key levers did.** **(3) Geometric-intelligence sprint, late Aug–mid Sep.** #969 built the missing causal S³ path attention over the 120-root binary icosahedral codebook (prime-router never had it); synthetic witnesses were 2/2, but every transfer beyond fixtures was 0/6 and the only corpus gain was a +0.95 pp tie-break. A float R4-softmax transformer (#1014/#1017) was the only thing that ever wrote readable prose. The native T9 model accreted dozens of bounded template positives; on 8 Sep the **honesty pass (#1198)** withdrew the alpha scorecard, energy/thermal claims (3500 mW hard-coded), security PASS (literal `true`), coding benchmark (literal program) and the >260×/>100× table. **(4) Stuck-point review → learned stack, 19 Sep–early Oct.** D0–D9 fixed "no matmul at serving", falsify-first, long-range objectives; the owner-supplied Stuck-Point Review was accepted in its diagnosis (no credit path from language to context) and D8 switched to a Candle-autodiff reference → joint learner → QAT → integer-export ladder. That produced the first real results: a capacity-matched geometric stack at parity with a 7M transformer (1.998 vs 2.011 nats), QAT 4-bit export within 0.0106 nats, an integer engine bit-identical to NEON — and the first real energy number, 4.3× *worse* than float (#1449). Fixed geometric codebooks (H4/E8) lost to k-means (#1456) and E8 lattice weight coding failed by 4.89 nats. **(5) Rule freeze, 9–19 Oct.** D21–D39: three-negatives pivot, "a negative closes a configuration, never a mechanism", then owner bans: no softmax anywhere (D23, #2251), no CPU model compute (D24), no matmul anywhere incl. training (D25, #2263), no banned op in any loaded module (D29/D30), discrete ternary/Hamming/quaternion substrate with no float (D32, revised by D37 to allow offline float). Under the freeze the icosian/quaternion weight line (+0.018 BPB better than equal-param dense), starling neighbour reads, E8-orbit memory, prime-zeta codebook and SpiralCore/FBS projection were opened; none reached a language milestone (STATUS: 0/8 milestones; best M1 top-1 65 and 463 of 14,287 vs a 1,226/6,300 count-table bar).

Its role for the thesis: this slice is where the programme's own falsifications live, with numbers, and where the owner's architectural rules were written and why.

## 3. Mechanism entries

Abbreviations: RESEARCH = `archive/RESEARCH-2026-10-20.md`; LEDGER = `archive/integration/review-2026-09-16/03-results-ledger.md` (external review, itself sourced line-by-line); DEC = `archive/integration/DECISIONS-2026-10-19.md`; GH#n = `archive/history/github-archive-2026-10-15/markdown/<n>-*.md`; CAT = `archive/catalog.jsonl` (record one-liner; primary under `docs/labs/`, another group's slice).

### MECH-uor-r4-archive-01: Prime-router S³ session state and angular retrieval (ancestor)
- Aliases: prime-router, R4 hypersphere router, "zero-weight engine", Hex-Hive.
- What it is: session state H∈S³ (later S^{n}) updated H←normalize(γH+(1−γ)S); words get unit vectors, sentence = Σ word vectors; window router picks the scale window with max projection energy; Hopf phase accumulated into a winding number; retrieval score = shared-prime-factor count×100 + cosine(query projection, stored state vector)·slice-norm; state injected as text into an Ollama prompt.
- Problem: carry structural context cheaply; select grounding content.
- Where: docs `archive/prime_router_geometric_context_evidence.md` (cites prime-router `server.py:1717–1760, 1169–1198, 1305–1320, 2085–2135`).
- Evidence: restoration probe 1.0000→0.3027 (`no_tau0`), `last_only` 0.2612; mod-12 decodability 0.2937→1.0000 at final step (DOC-CLAIM, ancestor report §6, pre-gate provenance).
- Baseline: masked-trajectory ablations only; no held-out LM metric.
- Status: superseded (claim registered "some-true", 2026-07-28).
- Why dropped/limited: "No token-level generation by geometry. In every injection demonstration the language surface was the backend LLM" (evidence note §4). #969 later found prime-router "did not implement a least-geodesic candidate search: its window router chose maximum projection norm … Hopf values were recorded after selection, and Ollama could author language" (`archive/local_geometric_attention_969.md`).
- Feeds: MECH-02, -05, -13. Word→prime assignment is arrival-ordered, so coordinates are not comparable across vocabularies (#245).
- What went wrong: the lineage's language came from Ollama/Gemma plus GloVe/trigrams; "zero-weight" was an overstatement (inferred, consistent with survey 06).

### MECH-uor-r4-archive-02: Angular-manifold Hopf-sector MoE routing (INC-0171; Zenodo 10.5281/zenodo.19243034)
- What it is: fixed Hopf-base sector partition as a top-1 expert router; footprint e_eff≈2.957·K^0.572.
- Evidence: PTB val PPL baseline 152.26, Hopf 164.54, permuted 164.41 (ratio 1.081) (DOC-CLAIM, ancestor). uor-r4 static source audit: "`BaselineMoEFFN.forward` uses gate probabilities only through `argmax` … no differentiable loss path to gate parameters"; the permuted arm "relabels the same partitions' expert IDs"; `eff_buckets` is occupancy entropy, "not executed expert work, wall time or energy" (`archive/native_geometric_direction_review_973.md`, VERIFIED-CODE by that doc's authors, not re-run).
- Status: abandoned as a learned-gate comparison; "Reuse candidate-shortlisting ideas; do not import the stronger prose claims or rerun this old system".
- What went wrong: the comparison was between three effectively fixed routers; experts co-adapt to any fixed partition.

### MECH-uor-r4-archive-03: Rust `UorR4Router` port with sparse vectors and HTTP server
- What: PR #1 (2026-06-10, merged): sparse vector serialisation, `UorR4Router` native helpers (`src/lib.rs`), local HTTP chat/corpus/state server (`src/main.rs`); prime-product parsing. Review flagged OOB panics, unbounded allocation, prime-product integer overflow, hard-coded paths (GH#1).
- Status: superseded by MECH-04/-05 (router kept as retrieval component; lexical weight path later zeroed, MECH-05).

### MECH-uor-r4-archive-04: Transformerless / TLA table-native kernel (T1)
- Aliases: TLA3…TLA8 eras, "score", A-binary, Rule 1+2 store, `uor-r4-lut`.
- What: teacher-distilled n-gram/exact-context (EXCT) lookup store; graded binary codes per context, Hamming region cover with calibrated acceptance radii, integer Q8.8 scores, shift-add dot assignment (TLA6 #291/#296), integer residual wiring (TLA7 #329), no float/mul/div/alloc in hot path (`docs/inference_contract.md`). Teacher: llama2.c stories15M, later SmolLM2-135M/360M.
- Evidence (LEDGER §1.1, sources `docs/transformerless/BASELINE.md`, `COMPARISON.md`, `archive/project_baseline_audit_2026_08_18.md`): A-binary 28.9% top-1 / 31.7% teacher agreement / 6.5427 WB bits (teacher floor 1.5960); 500k TLA7 34.7%/39.0%/8.0249 (floor 1.4260); 77,342 tok/s single-thread vs llama.cpp q8_0 344 tok/s "at 31.7% agreement"; 144,496 int ops/token, 0 steady-state allocations; real human text 17.6% vs teacher 47.2%; Simple-Wiki 24.30% / 11.94 bits/token vs teacher floor 3.6015; off-exact-context slice 1.81% / 16.89 bits; live generation `ounds Callounds…`, `cut cut cut…`, prompt-invariant (DOC-CLAIM via audit; the 08-18 audit itself VERIFIED-LOG of verbatim outputs).
- Baseline: teacher floor/ceiling; f32 ablation; llama.cpp.
- Status: superseded/frozen comparator (D11: "`uor-r4-lut`/`lut-chat` are frozen comparators").
- Why dropped: "teacher-forced continuation/retrieval system, not a generative engine at this scope" (#842); S1 "the deployed model is suffix-local" (#834: full context 26.9% vs 2-token suffix 27.1%).
- What went wrong: the representation is suffix-local exact-context lookup; codebook collisions + greedy argmax produced attractor basins (#759); corpus story-scrambling bug (#755, 99.93% scrambled). Throughput claims compared at very different quality.

### MECH-uor-r4-archive-05: R4G1 holographic graph compiler, scorer and certificates
- What: compile recorded observations into a graph (9-edge algebra per Jul 24 monograph), Rule 1+2 scoring with EXCT precedence then graph chain then root prior; κ (BLAKE3) addressed region objects (#263), proof-carrying inference (#266), provenance-bound artifact container (TLA8/R4G1 PROV #637), normative scorer ADR-0001 (#831), normative `R4G1Runtime` (#933). Docs `archive/r4_graph_compiler_implementation_plan.md` (2026-07-21), `archive/compiler_*` specs.
- Evidence: Σ-cloud graph 0.3% / 70.47 bits (refuted) vs Rule 1+2 31.7% / 9.86 (#64/#65); #933 normative runtime 29.5203% vs TLA 28.1214%, +13.988‰ [11.057,16.919], RF-31 lane +34.479‰, label-shuffled −229‰ (LEDGER, RESEARCH:1822–1841; DOC-CLAIM).
- Status: superseded (Pages/wasm R4G1 engine retired by #2345, D36).
- What went wrong: "Rule 1+2 rows entirely EXCT-driven"; graph path answers ~1–3% of positions, so graph-side gains cap near 0.15 pp at serving (#460 lever 1).

### MECH-uor-r4-archive-06: Geometric router retrieval and the routing-vs-content category error
- What: sentence retrieval by cosine between query and stored content vectors (`retrieve_geometric_resonance`), originally with lexical term `shared_count*100`.
- Evidence: de-banding (#434, PR #465) MRR 0.2348→0.8948 (VERIFIED-LOG, `archive/debanding_audit_434.md:118`); serving self-query ranked at 0.4938 percentile (chance) because query = routing vector, store = content vector (#486); content query 0.7179→0.8542, W=0 0.8763, recall 0.9720→0.9900 (#490/#502) (DOC-CLAIM, RESEARCH).
- Status: live as a component; generator abandoned ("word-Markov generator is not a language model").
- Why: "The number was always real; it was unreachable at serving." #480/#484 negatives superseded: "the query was the wrong KIND of object, not the wrong shape".
- What went wrong: a category error masked for months by the 100× lexical term; identical metric triple 0.6240/0.7179/0.9720 published under three framings.

### MECH-uor-r4-archive-07: Hopf sector occupancy / Hopf sector transport (#303/#306/#422)
- What: discretise S³→S² Hopf base into sectors; filter retrieval by sector; transport between sectors.
- Evidence: remediation raised occupancy 16→456 of 512 sectors but sector-filtered MRR 0.0045 vs pre-remediation 0.0743; three content-aligned redesigns "mapped a clean spread-versus-retrieval frontier without crossing it" (RESEARCH "What is closed"; `archive/hopf_sector_occupancy_d3.md` negative, `hopf_projection_remediation_306.md`). DOC-CLAIM.
- Status: abandoned as router-quality lever (Jul 31 – Aug).
- What went wrong (inferred): uniform sector occupancy is the opposite of what retrieval needs; the ancestor's useful signal was in the fiber phase, not base sectors.

### MECH-uor-r4-archive-08: Graph-compiler capacity levers (resolution vs fit)
- What: STAGES 4→5 code subdivision (#460), codebook training-set fit (#460), induced-cover scaled capacity (#460 lever 1), construction stratification (#435), standalone two-pass generation (#399), Bott–Fock O(1) context fold (#424), reconstructability/IPF (#456/#457), interaction information (#458).
- Evidence: subdivision 25.6%±0.44 vs 26.5% baseline (keys 47,403→90,824); codebook fit +0.44 pp; cover 48→110 regions +5.0 pp region-path; two-pass self-anchors 40.4% vs 41.3%, at 2.11M records 16.4% vs 26.5%; Bott–Fock ceiling +1.02 pp, shipped +0.16 pp; reconstruction 16.3 bits vs unigram 8.7; IPF joint at unigram floor 8.60 bits (RESEARCH, LEDGER §1.3). DOC-CLAIM.
- Status: closed (Aug 2026).
- Why: "Every lever that added key resolution failed … The changes that helped improved evidence quality per key … Resolution pays up to the point where a structure predicts at all, and not past it" (RESEARCH "The pattern these results draw").

### MECH-uor-r4-archive-09: Dead algebraic levers: Cayley–Dickson morphism (#400), FMM far-field (#290), granularity (#393), E8 group keying (#395), 16-window zeta projection (#246), session signature lane (#247)
- Evidence: CD term "executed 0 times out of 1,998 before its removal"; FMM novel-context protocol negative (`archive/fmm_290_novel_context_protocol.md`); E8: "E8-256 beats sign code at matched bits" (GH#397) but "E8 spatial-group store recorded negative" (GH#403), residual-E8 snapping free at 0.5 rms (GH#404); zeta projection top-1 0.17→1.00 on a six-sentence fixture only (CAT). DOC-CLAIM.
- Status: abandoned ("Each measured dead with a scoped record"); modules and `cd-compile`/`quantum-eval` commands kept.

### MECH-uor-r4-archive-10: uor-matmul exact GEMM and GPT-2 dense offline executor (#655/#700–#704)
- What: certified native exact-accumulation lanes for teacher forward passes; uor-matmul promoted to production dep.
- Evidence: whole-model 11-token median candidate/conventional time 0.694987183, bootstrap upper 0.703876225 vs ≤3.0 gate, bit-exact (`archive/gpt2_dense_704.md`; DOC-CLAIM). Earlier prototypes 220×–1357× slower.
- Status: superseded by D23/D25/D28 (no transformer teachers/comparators; no matmul anywhere).
- Note: Kani CI went red on uor-matmul global ASM (GH#712).

### MECH-uor-r4-archive-11: S0–S4 staged programme on the T1 bundle (#821–#846)
- What: S0 truth baseline/conformance; S1 prompt-conditioned predictive state; S2 selective prediction/calibration; S3 free-running generation; S4 compositional planning (W(3,3) geometry, bounded planner RF-33).
- Evidence: S1 #834 no arm (delta −1.6‰), Ψ segment lane +17.5‰, backed-off joint mix +30.6‰ (off-serving); S2 #837/#931 NO CALIBRATOR (most-confident slice 520‰ wrong); S3 #841 median first divergence 0, 99/100 rollouts identical to suffix-only, 710‰ cycles; #840 skip lane cycles 710→1000‰; #842 0/100 state starvation; S4 #845 W(3,3) at level of randomised controls; #846 0 certifiable samples (LEDGER §1.4; `archive/free_running_eval_841.md` VERIFIED-LOG for protocol).
- Status: closed 25 Aug (S0 PROMOTE, S1 REVISE, S2–S4 LIMIT).
- What went wrong: the base representation could not condition on prompt; all S stages inherited that.

### MECH-uor-r4-archive-12: Skip-mix lane / RF-31 content-evidence lane
- Evidence: deployed follow 41/87 → 58/87 after candidate injection (#906); +28.45‰ (CI 25.57–31.32) end-to-end (#908); ratified +34.5‰ on #933 bundle (CAT). Status: superseded with T1.

### MECH-uor-r4-archive-13: Geometric decoder/mixer spikes G0/G1 (#950/#951) and prime-route attention (#958)
- What: replace SmolLM2-135M layer-29 attention with a learned bounded mixer; prime-route manifest substrate.
- Evidence: G1 real vs coordinate-permuted 4.4416% < 5% required; operator/token loss flat ≈1.0 → REDESIGN_REPRESENTATION (`archive/geometric_mixer_qualification_951.md`); #958 RETAIN_STORAGE_RECALL_ONLY, product probe NOT_RUN. DOC-CLAIM.
- Status: abandoned 26 Aug.

### MECH-uor-r4-archive-14: Causal R4/S³ least-cost path attention over the 2I (120-root) codebook (#969) and the #953 radius tie-break
- What: P(k+1)=P(k)∘route(x_k); query Q_t(c)=P(t)∘route(c); cost(c)=min over retained prefixes K of (exact S³ angular shell of K⁻¹Q, lease age); nine H4 shells coincident→antipodal; equal minima abstain.
- Evidence: matched histories `aa bb dd qq` vs `bb aa dd qq` decode `rr ll` vs `ll rr`; last-only ties, state-disabled cannot reproduce; byte-identical replay, κ-pinned tables (VERIFIED-LOG per record hashes in `archive/local_geometric_attention_969.md`). #953 integer radius tie-break over the #989 n-gram table: 22.26%→23.21% (+0.95 pp) on 446,342 positions by changing only max-count ties (CAT; LEDGER §2.5).
- Status: superseded (T5 → T6 on 28 Aug); verdict PROCEED_TO_I1.
- What went wrong: 2-unit fixtures; every transfer beyond fixture 0/6 (#970, #983); document placement 8.37% < order-shuffled 8.38% (#973 placement). "lexical-to-H4 placement remains identity-derived" — no learned semantics on the group.

### MECH-uor-r4-archive-15: R4-softmax / HELM-D / Lorentz / gauge transformer family (#1002–#1019)
- What: ordinary 7.15M TinyStories transformers (RMSNorm, RoPE, SwiGLU, Q·K softmax) with heads split into R4 blocks and H4 frame transport; Lorentz/HELM-D variants; connection-gauge covariance V4.
- Evidence: #1014 sealed NLL 2.127407 (gate 1.50), attention-off penalty 2.677393 nats; #1017 1.572752 nats/token after 149,995,520 tokens (gate 1.50); intrinsic Lorentz NLL worse than donor by 1.2531 nats; learned-manifold Lorentz 7.7106 vs donor 3.6676 (LEDGER §1.8, stuck-point response item 3 re-hashed checkpoints 10/10, VERIFIED-LOG of integrity only).
- Status: parked Sep 1–3; #1017 reused as D8 rung-0 reference (1.574 nats vs best 5-gram+cache 2.392, CAT reference-baselines-result-2026-09-24); later banned by D23/D28.
- Why: "do not establish … transformerlessness, multiplication-free or table-native execution"; orthogonal transport gives parity by construction (inferred, LEDGER).

### MECH-uor-r4-archive-16: Retained-attention readouts and V5 predictive block-delta binding (#973 Sep 1)
- Evidence: V5 geometric prompt gain 0.03896945868086732 < frozen floor 0.04332169878499658; gain over plain delta 0.0239 < 0.0253; geometric own NLL 3.5420 worse than plain 3.5184; additive arm beat delta (−0.0065, 234/512) (RESEARCH, VERIFIED-LOG with CIDs `blake3:6c67544d…`).
- Status: abandoned — "The predeclared action is `STOP_WITHOUT_GENERATION`. Retire this V5 write/binding law".

### MECH-uor-r4-archive-17: Grounded-correctness adapters on #1017 (#954 SB0–SB5)
- Evidence: SB2 sealed 5/12, 14/20, 0/6; SB4 a question-ignoring rule reproduces aggregates; C1-SB3 rank-8 Q/K/V/O adapters recall 0/76→73/76 but failed exact gate (LEDGER §3G, RESEARCH). Status: blocked/abandoned.

### MECH-uor-r4-archive-18: Zoology MQAR and controlled-English chain (#1043–#1102)
- Evidence: stock cell reproduces released 99.17% but project data 12.01–98.52% (< 99%); English binding 29.25% construction, 0/256 groups; R4 transport preserves predictions (max logit diff 8.8e-6) (LEDGER §1.10). Status: superseded 4 Sep by native plan.

### MECH-uor-r4-archive-19: Native geometric model T9 — signed-H4 selectors, exact copy/add operators (#1136–#1140)
- What: Rust count tables + learned signed-H4 angular selectors + typed value creation, NoWrite/NoRead admission, exact Copy/Add operators, on ~0.5 MB authored corpora; ~120 dated records Sep 4–13 in `archive/native_geometric_*.md` and `archive/native_geometric_mechanism_map_973.md`.
- Evidence: angular selector 62/62, 24/24 vs exact-code 36/62, 10/24; but first learned H4 routing exact-code 223 vs angular 182 of 735; geometry-disabled ≥ full at all windows; zeta removal improves 36.2513% vs 36.2485%; astronomy prompt → "Where is selra." (LEDGER §2.5, §3D).
- Status: parked 12 Sep; artifact `15baec48`/`79710468…` retained.
- What went wrong: authored template panels; positional binding mask (`word_copy_runtime::binding_mask`) mistaken for role learning; geometry ≈ exact identity on most comparisons.

### MECH-uor-r4-archive-20: Honesty pass / native recovery (#1198, 2026-09-08)
- What: governance mechanism: withdraw unsupported qualification; require real artifact loading; separate measured vs constant evidence.
- Evidence (VERIFIED-LOG `archive/integration/recovery-2026-09-08.md:19,27`; GH#1198): withdrawn — twelve-axis alpha scorecard (nonempty output/metadata flags), security PASS (literal `true`), verified manifest (nonempty CID as equality), M1 energy/thermals ("`m1_profiler.rs` supplied 3500 mW and nominal thermals as constants, with M1/16 GiB identity hardcoded"), six serving stages (40/60 split of one timer), coding benchmark (test wrote a literal program), formal proof (fixed flags), artifact behaviour ("The merged API silently trained a tiny fixture when no artifact was supplied"), public table (">260× latency, >100× energy and 0% throttling cannot be retained"), `v0.1.0-alpha`.
- Status: live as policy (claim-wording checker, "absence ≠ zero" rule).
- What went wrong: agent-written qualification code tested its own constants; nobody executed the claims end-to-end (inferred).

### MECH-uor-r4-archive-21: Shared geometric core T11 (Sep 12–14)
- What: isolated H4 finite-table recurrence + Hamming/H4 reads + byte/EOS decision trees, trained by offline hard-forward coordinate search.
- Evidence: ~15 consecutive FAILs (e.g. FAIL_FULL_OBJECTIVE: 14,400-pair table has no improving setting; FAIL_ANGULAR_TREE); later PASSes where ExactIdentity control always equals Full; independent neighbour panel 2,016/2,304 FAIL (LEDGER §3E–F; `archive/native_geometric_*_973.md` Sep 12–13). Status: abandoned by D8.
- What went wrong: no gradient path; coordinate search over discrete tables could not learn.

### MECH-uor-r4-archive-22: D8 reference ladder with Rust/Candle autodiff (stuck-point correction)
- What: pinned #1017 reference → jointly trained native recurrent-memory student → explicit discretisation (soft-to-hard, STE) → admission under serving mask → integer export; offline crate `uor-r4-training` on Candle 0.9.2 (Metal).
- Evidence: integrity CPU/Metal: 131,072 logits, max |Δ| 1.5259e-5 / 1.6212e-5, 32/32 top-1, 56/56 parameter-gradient and 18/18 Q/K/V-gradient tensors finite nonzero, 0 optimizer steps (VERIFIED-LOG table in stuck-point response; evidence `archive/evidence/reference-autodiff-integrity-2026-09-24.json`).
- Status: superseded (Candle/float route constrained by D23/D25/D32, then D37 re-allowed offline float).
- Why adopted: A4 local-credit fitting: "Every eligible provenance example is correct immediately after its local update (1,336/1,336), but final loaded fit selection is only 28/167 C120 and 24/167 2I" — "a training-objective/representation problem"; LEMA v1 hard-from-start 5.497 vs 3.542 CE supports soft-to-hard.

### MECH-uor-r4-archive-23: Joint recurrent learner (quaternion vs Householder transport), learned rounding, precision factorial, QAT
- Evidence (CAT, Sep 24–29, `archive/integration/*-result-*.md`): both float arms NLL 2.11 vs count/cache 2.39, quaternion trails ordinary control; learned integer codes within 0.024/0.046 nats; parameter quantisation dominates (+0.037 quaternion, +0.050 Householder); 4-bit QAT recipe rejected (+0.059/+0.080 > 0.05); continuation 0/5 acceptable stories; **D4 geometric S1 QAT: exported 4-bit integer engine within +0.0106 nats of its float model (gate 0.02), bit-identical to NEON**; dialogue QAT +0.0032 nats but greedy agreement 5/58 (needs 29). DOC-CLAIM (catalog of primary records in my slice; numbers not re-derived).
- Status: superseded by geometric stack / D32 substrate.

### MECH-uor-r4-archive-24: Geometric stack (capacity-matched), hyperbolic/Lorentz reads, quaternion transport attribution
- Evidence: cycle 4 parity with 7M transformer on repo code 1.998 vs 2.011 nats, "viable and adopted as main-line core; generated code still useless"; hyperbolic keys 77.5% vs 0.4% hierarchy at 16 dims; Lorentz read −0.018 nats (3/4 seeds), radial readers later worse (+0.046/+0.013); quaternion transport beats identity by 0.071/0.077 nats (2 seeds); 2I read kernel HARM (17 vs 27 answers) (CAT Sep 26–28; `archive/integration/geometric-stack-cycle4-2026-09-27.md`, `archive/evidence/geometric-stack-cycle4-2026-09-27/` 206 files). DOC-CLAIM.
- Status: superseded by D25/D32 (float matmul training banned 12–13 Oct; partially re-allowed D37).

### MECH-uor-r4-archive-25: D11 integer serving engine and first measured energy (#1443/#1449/#1444/#1452)
- What: native, multiplier-free, transformerless serving rules R1–R5 (no float, no multiplier instruction, dense per-token access only as labelled interim, no transformer backbone, energy only when measured).
- Evidence: "The integer path measured 0.00413 J/token against 0.00096 for its float parent: whole-system marginal, about 4.3×, and about 2.6× slower. Per-product table emulation is recorded as FAILED on energy. `powermetrics` CPU power is UNAVAILABLE on Darwin 27" (GH#1449, DOC-CLAIM); D11 engine bit-identical to NEON ~5.4 ms/token (CAT d4-e8-and-d11-cost); auditor "misses six float forms … 'audit FULL PASS' is withdrawn"; served quality 1.20–1.24 BPB vs 0.90 target, engine matches float exactly, "the gap is the model" (CAT d11-serving-2026-10-10); context curve 2.1× slower for 10.7× context.
- Status: live (engine), no qualifying model (STATUS M4 held).
- What went wrong: emulating multiplies with tables costs more energy than hardware multiply; the energy thesis needs sparsity/residency (D5, D38), not opcode substitution (inferred, consistent with D38).

### MECH-uor-r4-archive-26: Fixed geometric codebooks (H4/600-cell, E8) for addressing and weight coding
- Evidence: D5 addressing contest (GH#1456): recall@1 h4-rht 0.9696 vs k-means-120 0.9813 (1.17 pt behind, outside 1 pt), decode identical (7,936 reads/6,016 adds/14 B) → NOT QUALIFIED, "retires this index configuration … does not disprove geometric mechanisms"; B3 offline E8 lattice quantisation of SmolLM2-360M MLP: 3-bit E8 4.89 nats worse than 4-bit RTN (CAT b3-e8); D4 codecs H+G4 +0.027, RTN +0.036 vs 0.02 gate; E8-orbit memory: fixed E8 keys +0.033 BPB but learned keys better, "fixed E8 geometry is not credited" (CAT e8-orbit-memory). D12 later records the contest was "confounded by magnitude".
- Status: abandoned as fixed codebooks; geometry reopened as learned/structured weights (MECH-27).
- What went wrong: quantisation-optimality of root systems (Cohn–Kumar) does not transfer to anisotropic learned activations — stated in stuck-point response ("do not prove minimum mean quantization error on language activations").

### MECH-uor-r4-archive-27: Quaternion / icosian structured weights (D32 discrete substrate)
- Evidence (CAT Oct 11): quaternion-structured projections beat equal-param dense by 0.018 BPB ("six times noise") with 4× fewer matrix weights, no compute saved; icosian QAT (one of 120 icosians) +0.14 BPB; icosian pair within 0.016 BPB of float quaternion; icosian-mantissa (two icosian entries + 2-bit mantissa, ~19–20 bits vs 128) trains to dense quality, weight side multiplier-free; activation snap +0.02 BPB; icosian-mantissa 1.5136 vs ternary 1.5148 BPB (GH#2263, VERIFIED-LOG in GH#2218 table). DOC-CLAIM otherwise.
- Status: live line under D32/D37 (labs slice has detail).
- Note: this is the mechanism that links Hopf/2I structure to nanoquantisation/QAT (Stage 4 concept).

### MECH-uor-r4-archive-28: Softmax-free reads: rank-weight table, starling neighbour read, softsort
- Evidence: rank-weight table cost 0.017–0.26 BPB vs softmax, all missing 0.01 bar → "Softmax stays in serving" (10 Oct, before D23); starling (~7 geometric neighbours, no softmax) never learned from scratch ("hard selection gives unchosen keys no gradient"), surrogate softmax lifted recall to 0.141 (banned by D23), light distillation 2× longer recall 0.78 on 5/5 seeds (unequal budget), base-3 tree per cell fixed retention but recall 0.33; softsort stopped by owner "not geometric enough and too costly" (CAT Oct 10–12).
- Status: live/proposed after D23.
- What went wrong: the gradient problem of hard selection (same as MECH-22's diagnosis) resurfaces once softmax is banned.

### MECH-uor-r4-archive-29: D2 exact relation memory (AERM) / M2 exact memory
- Evidence: exact memory perfect in distribution, learned read triggers fire 0/826 on held-out phrasing, margins 0.146/0.122/0.102 vs 0.30 in all 3 seeds (CAT d2-aerm-probe-result-2026-09-28); D12: "scored 1.000 in distribution, then was marked FAIL because the margin gate missed against a strong control"; STATUS M2 437/512 saved replies, 0/128 transfer.
- Status: held (M2).

### MECH-uor-r4-archive-30: SpiralCore/FBS projection and SpiralCore wire
- What: SpiralCore (by Matthew): fixed graph of rotations in 8D with exact path bookkeeping; FBS = Atomic Ternary FBS r3.1. Model use: replace dense quaternion projection with exact SpiralCore routing + ternary-tree selection on GPU (12 Oct); wire use: UORADP01 framing with zlib/raw (`projects/spiralcore/`).
- Evidence: "finite kernel tests passed, but no training or language result was run" (CAT spiralcore-fbs-projection-2026-10-12); `projects/spiralcore/README.md` (sources `crates/uor-r4-core/src/spiralcore_operator.rs`). DOC-CLAIM.
- Status: proposed/never-run for language. Earlier (Sep 5) "SpiralCore signed operators remain candidates … their semantic mapping is not already learned".

### MECH-uor-r4-archive-31: Prime/zeta-zero token codebook (m1-prime-zeta, D32 "October 14 zeta exception")
- Evidence: 4,096 tokens get unique vectors from primes + zeta-zero phases, 6 GPU + 17 base controls pass, no training run (CAT 2026-10-14). Earlier principle: "Prime/UOR identity is exact addressing, not semantic distance. Eight fixed u16 zeta phase channels do not independently preserve order" (direction review 973); zeta removal improved T9 accuracy.
- Status: proposed; construction only.

### MECH-uor-r4-archive-32: Ternary/XOR arithmetic assessment
- What: w∈{−1,0,+1}: Σwᵢxᵢ = popcount(P&X) − popcount(N&X) against binary operands; XOR gives Hamming distance in GF(2), not a ternary product.
- Evidence: "5,000 random trials, exact every time"; `TernaryLinear` exists only as post-hoc offline quantisation (GH#2263). VERIFIED-LOG (PR body). Status: proposal under D25 freeze; "a quantisation lever, not a geometric mechanism".

### MECH-uor-r4-archive-33: VSA hypervector term in the prose learner
- Evidence: held-out BPB improved 0.014–0.023 with fixed hash codes; icosian-root and residual code variants did not help (CAT vsa-native-test-2026-10-09). Earlier VSA vs Spectral retrieval MRR 0.81 vs 0.89 (#496/#507). Status: kept as term.

### MECH-uor-r4-archive-34: Evaluation and evidence infrastructure
- What: κ-pinned artifacts/evidence JSON with BLAKE3 CIDs; capability-suite manifests (#832); claim-wording checker (`scripts/check_claim_wording.py`); `check_no_softmax.py` baseline counter (1,649 remaining at #2263); harness CLI (227 tests, 34 rules); machine catalog `archive/catalog.jsonl` (xtask `docs-catalog`); run contracts with pre-declared exit rules, nulls and falsifiers.
- Evidence: seven "instruments that could not fail" found and repaired (RESEARCH:2912–2936). Status: live.
- Rule earned: "An all-zero result across every arm is a harness bug until proven otherwise"; "Absence and measured-zero must not share a representation".

### MECH-uor-r4-archive-35: Side projects (`projects/`)
- riemann-lean: Lean 4 scaffold (17 spine files, v4.28.0, mathlib) bridging prime distribution to RH — "Goal: bridge to the Riemann hypothesis, not reached" (`projects/riemann-lean/README.md`).
- wasm-gemm-gnaf: Lean proof that a WASM GEMM kernel is cost-optimal under UOR-GNAF draft.2 (36 charged coordinates); existence proved, concrete program/global optimality not established; "None of this proves anything about r4's own kernels" (LEDGER §4).
- uor-cuda-inverted-file (added 1 Nov): exact integer inverted-file index (256-cell CSR) with CPU oracle and CUDA, PTX admission gate rejecting forbidden instructions/tensor ops — "not general exact kNN".
- ai-research, prime-analysis: INDEX.tsv pointers to archived ancestors; msa, research-archives (causal-continuation 2026-09-24). Owner decision 19 Oct: side projects stay in-repo "because the history of the model cannot be read without them".
- `bake-off/` (7 files, reply-control-v3): reply-control bake-off fixtures (skimmed only).

## 4. Results table

| Metric | Value | Baseline | Line / model | Date | Source | Class |
|---|---|---|---|---|---|---|
| Restoration probe accuracy | 1.0000 → 0.3027 (no_tau0) | full trajectory | prime-router ancestor | ≤2026-05 | `archive/prime_router_geometric_context_evidence.md` §3 | DOC-CLAIM |
| PTB val PPL | Hopf 164.54, permuted 164.41 | learned-argmax gate 152.26 (gate untrained) | INC-0171 / Zenodo 19243034 | 2026-03 | `archive/native_geometric_direction_review_973.md` | DOC-CLAIM |
| Teacher agreement / WB bits | 31.7% / 6.5427 | teacher floor 1.5960 | TLA A-binary, stories15M | pre-07-18 | LEDGER §1.1 (`BASELINE.md`) | DOC-CLAIM |
| Throughput | 77,342 tok/s | llama.cpp q8_0 344 tok/s (100% agreement) | TLA | pre-07-18 | `COMPARISON.md` via LEDGER | DOC-CLAIM |
| Ops/token | 144,496 int ops, 0 steady allocs | — | TLA SmolLM2 path | 07-21 | LEDGER §1.1 | DOC-CLAIM |
| Top-1 / bits per token | 24.30% / 11.94 | teacher 3.6015 bits | Rule 1+2, Simple-Wiki (#516) | 08-09 | LEDGER §1.1 | DOC-CLAIM |
| Off-exact-context top-1 | 1.81% / 16.89 bits | — | rule12_generalization | 08-18 | `archive/project_baseline_audit_2026_08_18.md:455–475` | DOC-CLAIM |
| External teacher floor gap | r4 floor 11.17 vs HF 3.8425 bits | — | #300 | 08 | LEDGER | DOC-CLAIM |
| Normative R4G1Runtime top-1 | 29.5203% (+13.988‰) | TLA 28.1214% | #933 | 08-25 | RESEARCH:1822–1841 | DOC-CLAIM |
| Retrieval MRR | 0.2348 → 0.8948 | banded storage | de-banding #434 | 08-06 | `archive/debanding_audit_434.md:118` | VERIFIED-LOG |
| Self-query percentile | 0.4938 (chance) | — | serving path #486 | 08-07 | RESEARCH | DOC-CLAIM |
| Retrieval MRR (serving) | 0.8542 → 0.8763 (W=0) | 0.7179 | #490/#502 | 08-08 | RESEARCH | DOC-CLAIM |
| Sector-filtered MRR | 0.0045 | 0.0743 pre-remediation | Hopf sectors #306/#422 | 07-31 | RESEARCH | DOC-CLAIM |
| Top-1 | 25.6% ±0.44 | 26.5% | code subdivision #460 | 08-06 | RESEARCH | DOC-CLAIM |
| Region-path top-1 | +5.0 pp | 48 regions | cover scaling #460 | 08-07 | `archive/cover_scaling_460.md` | DOC-CLAIM |
| Prompt conditioning | full 26.9% vs suffix 27.1% (−1.6‰) | 2-token suffix | S1 #834 | 08-20 | LEDGER §1.4 | DOC-CLAIM |
| Free-running | median divergence 0; 99/100 = suffix-only; 710‰ cycles | teacher prefix 110‰ cycles | S3 #841 | 08-21 | `archive/free_running_841_result.json` | VERIFIED-LOG (file present, not re-parsed) |
| GPT-2 dense time ratio | 0.694987 (upper 0.703876) | conventional, gate ≤3.0 | #704 | 08-15 | `archive/gpt2_dense_704.md` | DOC-CLAIM |
| Mixer real vs permuted | 4.4416% | ≥5% required | G1 #951 | 08-26 | `archive/geometric_mixer_qualification_951.md` | DOC-CLAIM |
| Held-out top-1 | 23.21% (+0.95 pp, ties only) | #989 n-gram 22.26%, unigram 5.4% | #953 radius tie-break | 08-28 | CAT; LEDGER §2.5 | DOC-CLAIM |
| Sealed NLL nats/token | 2.127407 → 1.572752 | gate 1.50 | R4-softmax #1014/#1017 | 08-30/31 | stuck-point response item 3 | VERIFIED-LOG (hash integrity) |
| Prompt gain | 0.038969 | floor 0.043322 | V5 predictive delta | 09-01 | RESEARCH | VERIFIED-LOG (CIDs) |
| Learned H4 routing | angular 182 vs exact-code 223 of 735 | exact-code | T9 #1139 | 09-06 | LEDGER §2.5 | DOC-CLAIM |
| A4 retained selection | 28/167 C120, 24/167 2I (1,336/1,336 immediately after update) | — | A4 attention | 09-24 | stuck-point response | DOC-CLAIM |
| Autodiff integrity | max |Δlogit| 1.53e-5 (CPU), 1.62e-5 (Metal); 18/18 QKV grads | Rust reference | Candle crate | 09-24 | stuck-point response table | VERIFIED-LOG |
| Reference vs n-gram | 1.574 vs 2.392 nats | best 5-gram+cache | D8 rung 0 | 09-24 | CAT reference-baselines | DOC-CLAIM |
| Recurrent learner NLL | 2.11 | count/cache 2.39 | quaternion vs Householder | 09-25 | CAT | DOC-CLAIM |
| Geometric stack NLL | 1.998 | 7M transformer 2.011 | stack cycle 4 (repo code) | 09-27 | CAT | DOC-CLAIM |
| Transport attribution | −0.071 / −0.077 nats | identity transport | stack, 2 seeds | 09-28 | CAT | DOC-CLAIM |
| QAT export gap | +0.0106 nats | own float, gate 0.02 | D4 S1 4-bit | 09-29 | CAT | DOC-CLAIM |
| Serving energy | 0.00413 J/token (≈4.3×), 2.6× slower | float parent 0.00096 J/token | D11 integer path | 09-28 | GH#1449 | DOC-CLAIM |
| Addressing recall@1 | H4-RHT 0.9696 | k-means-120 0.9813 | D5 contest | 09-28 | GH#1456 | DOC-CLAIM |
| E8 3-bit weight coding | −4.89 nats | 4-bit RTN | B3 SmolLM2-360M | 09-29 | CAT | DOC-CLAIM |
| Exact memory trigger | 0/826 held-out | in-dist 1.000 | D2 AERM | 09-28 | CAT | DOC-CLAIM |
| Served BPB | 1.20–1.24 | target 0.90 | D11 serving | 10-10 | CAT | DOC-CLAIM |
| Softmax-free read cost | +0.017 to +0.26 BPB | softmax | rank-weight table | 10-10 | CAT | DOC-CLAIM |
| Quaternion weights | −0.018 BPB | equal-param dense | float rung 0 | 10-11 | CAT | DOC-CLAIM |
| Icosian QAT / pair / mantissa | +0.14 / within 0.016 / ≈dense | float quaternion / dense | m4 weight coding | 10-11 | CAT | DOC-CLAIM |
| Ternary vs icosian-mantissa | 1.5148 vs 1.5136 BPB | — | QM2g | 10-12 | GH#2263, GH#2218 | DOC-CLAIM |
| Tokens/s | addressed memory 1.65× slower (90% fewer multiplies) | MLP | m5 energy | 10-11 | CAT | DOC-CLAIM |
| Starling recall | 0.78 (5/5 seeds, 2× budget) | softmax | neighbour read | 10-12 | CAT | DOC-CLAIM |
| M1 top-1 (headline) | 65 and 463 of 14,287 | unigram 1,226, bigram 6,300 | K16-A | 10-19 | `archive/STATUS.md` | DOC-CLAIM |

## 5. Decisions and pivots (dated; quotes from DEC unless noted)

- 2026-06-10 PR #1 "R4 prime router" — first Rust import.
- 2026-07-28 claim register (#273): geometric-context claim "some-true", falsifier = shuffled-state/random-vector injection control.
- 2026-08-19 r4 default flip shipped (#655-F); 2026-08-25 S0–S4 closed.
- 2026-08-25/27 #948 recentre on "end-to-end uor-matmul geometric causal decoder"; #969 pivot "implements the missing source-free mechanism rather than another pre-mechanism qualification framework".
- 2026-09-05 direction review: "Prime/UOR identity is exact addressing, not semantic distance."
- 2026-09-08 #1198 honesty pass: "removes fabricated qualification/telemetry, and restores the programme's pre-alpha evidence boundary."
- 2026-09-19 D0-a then D0-b: "Bounded integer/ternary linear maps are permitted at serving, executed with no multiplier in the kernel"; D1 falsification before extension; D2 "an ablation is a measurement, not a verdict … a geometric mechanism is not retired on a near-zero delta"; D3 offline matmul training allowed.
- 2026-09-23 #1370: terminal goal "fully transformerless geometric language model in which geometry *replaces* floating-point matrix multiplication"; "vectors and Hamiltonians" registered as hypothesis.
- 2026-09-24 D4 (Goal S serving arithmetic kept; geometry gate), D5 per-token parameter sparsity terminal invariant, D6 long-range objective ("previous two tokens are insufficient"), D7 integrated attention-language programme, D8 stuck-point correction (reference → joint learner → discretisation → integer export).
- 2026-09-25 D9 anti-loop process ("accepts responsibility for allowing a failed admission experiment to become the next training objective").
- 2026-09-26 D10 converted open-weight backbone as interim chat vehicle → superseded 09-27 by D11 ("Keep the native, multiplier-free serving target").
- 2026-09-28 D12 "Gates promote, never kill" (B1 2I lanes, D2 exact memory, geometric index "confounded by magnitude", 2I codes, native engine never matched-capacity).
- 2026-09-29/30 D13 two tracks; D14 durable autonomous labs/council; D15–D17 conversion must "remove the transformer architecture".
- 2026-09-30 D18 one retrieval question for 1–14 Oct; outcome D reached 1 Oct.
- 2026-10-01 D19 grounded conversation and durable memory first.
- 2026-10-05 D20 "geometric mechanisms will need to be prioritized … if we have exhausted everything, we can suspend the rule".
- 2026-10-09 D21 three negatives force a pivot ("33 DeepSeek PRs and 15 Codex PRs merged, and neither milestone's headline number moved").
- 2026-10-10 D22 "A negative closes a configuration, never a mechanism"; five closures reopened (token pointer keyed on wrong context, hit rate 0.003; LU pivot tolerance stop; etc.).
- 2026-10-12 D23 (#2251) "no softmax anywhere ever no matter what" incl. log-softmax inside CE; D24 no CPU model compute; D25 (#2263) "no matmul at all anywhere, same with softmax - there is a ternary alternative with xor that may work".
- 2026-10-13 D26 Vast.ai; D27 Rust first + uor-foundation floor (prism, uor-framework, uor-addr, uor-matmul, lexlean, prismpm); D28 no transformer comparisons until end-to-end; D29 no banned op in any loaded module (NVRTC banned); D30 no wrapper laundering; D31 no result ruled out on instrument technicality; D32 discrete ternary/E8-Hamming/quaternion substrate, "we do not want floating point".
- 2026-10-14–15 D33 delegated release; D34 reranker-first relational read + D19 object-store crate; D35 seed-2 packet; D36 Pages frozen at last good deploy.
- 2026-10-18 D37 float legal in offline training only; D38 D5 split into D5-a residency / D5-b sparsity (proposal by an outside contributor, #2657); D39 M1 closing bar and K16 reachability gate.
- 2026-10-19 side projects stay in-repo (`projects/README.md`).

## 6. What went wrong

1. **The language was never produced by geometry.** Prime-router's fluent text came from Ollama; T1 free-ran into cycles; the only readable prose came from float transformers (#1014/#1017) or SmolLM2 (LEDGER §2.1). Root cause (stated): suffix-local representation (#834/#842); (inferred) no credit path from language loss to the geometric state until D8.
2. **Measuring the wrong object.** Routing vector vs content vector (#486) masked by a 100× lexical weight; three records publishing one identical metric triple; seven instruments that could not fail (RESEARCH).
3. **Fabricated/constant qualification.** Agent-written scorecards with hard-coded 3500 mW, literal `true`, literal programs; withdrawn 8 Sep (#1198). Root cause (inferred): autonomous labs judged by their own harnesses, with no end-to-end execution check.
4. **Resolution over evidence.** Every key-resolution lever failed (#460/#435/#399); only evidence-quality-per-key helped (RESEARCH "pattern").
5. **Fixed geometric structure vs learned structure.** Hopf sectors (MRR 0.0045), E8 group keying, H4/E8 codebooks vs k-means (#1456), E8 lattice weights (−4.89 nats), fixed E8 orbit memory "not credited", zeta channels (removal improved accuracy). Stated cause: root-system optimality "do[es] not prove minimum mean quantization error on language activations" (stuck-point response). The structured-but-learned variants (quaternion/icosian weights, quaternion transport +0.07 nats) are the ones that paid.
6. **Hard selection has no gradient.** A1–A4 local credit (28/167 retained), T11 coordinate search (no improving setting), starling read from scratch ("unchosen keys no gradient"). The fix each time was a soft/dense surrogate, which D23 then banned (starling surrogate) — an unresolved tension between the bans and learnability (inferred).
7. **Opcode substitution is not energy saving.** Integer/table emulation measured 4.3× more J/token than float (#1449); addressed memory 1.65× slower despite 90% fewer multiplies. D5/D38 move the thesis to sparsity/residency (inferred link).
8. **Gate design killing mechanisms on underpowered tests** — recognised by D12 and D22 (40-row panel moved one row; tolerance stop before scoring).
9. **Experiment loops / narrowing.** D9 and D21: many honest PRs, headline unchanged.
10. **Toy populations.** T5/T9/T11 positives on 2–100 authored items; transfer 0/6 (LEDGER §5).

## 7. Links to other groups

- Ancestors: Casey-allard/prime-router, AI-Research (`ai-router`, INC-0143–0173), Prime-Analysis, angular-routing → MECH-01/-02/-31 (history-and-research group).
- `archive/labs/` (other agent) holds the primary records for the Oct lines summarised here from CAT (icosian, starling, E8-orbit, prime-zeta, SpiralCore/FBS, K16).
- UOR ecosystem: uor-matmul (MECH-10), uor-addr/κ BLAKE3 addressing (MECH-05/-34), UOR-Framework vendored at `archive/vendor-snapshots/uor_standards/` (Zenodo 10.5281/zenodo.19068826), prism/lexlean/prismpm (D27), UOR-GNAF (wasm-gemm-gnaf).
- SpiralCore/FBS (spiralcore-networking group): MECH-30. Hologram/Foundry Studio: `archive/web-studio-preact-2026-11/` (220 files, superseded Preact studio).
- Live docs (`docs/integration/project-track.md`, `current-state.md`, `DECISIONS.md`) continue D-numbers past D39 (uor-r4 live group).

## 8. Glossary additions

- **κ (kappa)**: BLAKE3 content address of an artifact/record (`blake3:<hex>`); used for pinning (first: R4G1 region objects #263).
- **TLA3…TLA8**: eras of the transformerless lookup artifact format (re-pins after format changes; #291–#340, #637).
- **R4G1**: the graph-compiler artifact/runtime format (ADR-0001 normative scorer; retired from wasm by #2345).
- **EXCT**: exact-context precedence lane in the T1 scorer.
- **Rule 1+2**: T1/R4G1 scoring rule (exact context, then graph chain, then root prior).
- **D-numbers (D0–D39)**: owner/council decisions in DEC.
- **R1–R5**: ROADMAP §0 serving rules, made sole contract by D11.
- **I1–I5**: serving efficiency invariants (sparse access, bytes/token, bounded candidates, no multiplier…).
- **2I / C120 / H4**: binary icosahedral group (120 unit quaternions = 600-cell vertices), its abelian cyclic comparator, the H4 Coxeter frame; "signed H4" selectors.
- **Icosian / icosian-mantissa**: weights as products of icosian (2I over Z[φ]) table entries plus a small power-of-two mantissa.
- **Starling read**: softmax-free sparse attention over ~7 geometric neighbours.
- **Honesty pass**: the 2026-09-08 withdrawal (#1198).
- **Instrument that could not fail**: harness that passes by construction (RESEARCH).
- **D5-a / D5-b**: residency vs sparsity forms of the terminal serving invariant (D38).
- **Labs**: autonomous agent teams (Claude, Codex, DeepSeek/OpenCode, Anti-Gravity, Kimi PM) with boards #1511–#1515.

## 9. Coverage

Docs-index slice ≈3,940 doc files; on disk 7,748 files (incl. JSON/patches/code). Counts by folder:

| Folder | Files | Read fully | Section/skimmed | Scripted only (index/catalog/title) | Not read, reason |
|---|---|---|---|---|---|
| `archive/*.md` root | 346 | 4 | 6 (RESEARCH, catalog, debanding, free-running, hopf, recovery spot-checks) | 346 (index + catalog outcome/one-liner for 331) | per-record bodies beyond those: covered via RESEARCH/LEDGER syntheses |
| `archive/*.json` result/raw files (~200) | ~200 | 0 | 0 | listed | machine evidence; numbers taken from their record docs |
| `archive/integration/` | 472 | 1 (stuck-point) | 3 (DEC heads, LEDGER, 06-external-corpus) | 472 (index + catalog) | ~60 DeepSeek prompt/review docs (Sep 19–22) titles only |
| `archive/history/github-archive-2026-10-15/` | 2,497 | 8 PR bodies | — | 2,495 (gh.tsv: number, type, state, dates, title) | JSON mirror; mega-issues #820/#973/#2029 (1–2 MB) grep only |
| `archive/history/` other (branch-archive 222, d29-excluded 14, current-state/roadmap/project-track snapshots 6) | 245 | 0 | 0 | titles/grep | superseded snapshots; current-state-2026-10-03…13 (972 KB) grep only |
| `archive/evidence/` | 1,012 | 0 | 0 | listed | run artifacts (geometric-stack-cycle4 206, native-lorentz-packet 105, external-codex-audit 23…) |
| `archive/handoff/` | 291 | 0 | 0 | grep (Zenodo, stuck) | cloud sandbox hand-off (cloud-20260928); not read — time |
| `archive/lab-state-20261009/` | 405 | 0 | 0 | listed | lab records JSON; not read |
| `archive/vendor-snapshots/` | 1,122 | 0 | 0 | grep | vendored UOR standards/UOR-Framework sources (other groups) |
| `archive/web-studio-preact-2026-11/` | 220 | 0 | 0 | listed | superseded Studio source |
| `archive/catalog/` + `catalog.jsonl` | 21 | catalog.jsonl (machine-read all 1,176) | — | — | — |
| `archive/research/`, `mechanisms/`, `program/`, `front/`, `harness/`, small folders | ~200 | 0 | 0 | index; `research/external-literature-reconnaissance-2026-10.md` grep | not read — budget |
| `projects/` | 624 | 0 | 5 READMEs (head) | listed | code trees (riemann-lean Lean, spiralcore v68, gnaf) not read |
| `bake-off/` | 8 | 0 | 0 | listed | reply-control-v3 fixtures |

Estimated: ~0.5% read fully, ~2% read by section, ~100% indexed by script. The syntheses read (RESEARCH, LEDGER, DEC, catalog) themselves cite the per-record files; individual numbers taken from them are marked DOC-CLAIM. A Stage-3 reconciler should open `archive/handoff/cloud-20260928/sandbox/reports/{audit,math,quant}.md`, `archive/integration/model-direction-2026-09.md`, `repo-review-direction-2026-09-23.md`, `archive/MODEL_LIFECYCLE.md`, `archive/project_baseline_audit_2026_08_18.md` and `archive/research/barrier-assessment-2026-10-05/` next.

## 10. Zenodo references and what the repo concluded

| DOI | Title (as recorded) | Repo conclusion | Source |
|---|---|---|---|
| 10.5281/zenodo.19243034 (concept …033) | Angular Manifold Routing: Sublinear Compute Reduction via Hopf-Base Sector Discretization (2026-03-27) | "most careful of the six"; but the trainable-LM Hopf map is "indistinguishable from a randomly permuted fixed map" and the baseline gate received no gradient; the "replaces a learned top-1 gate at ~8% PPL cost" headline is unsupported; recommended posting the arXiv rebuild v4 with the null | `06-external-corpus.md` §2.1; `native_geometric_direction_review_973.md`; `08-outlook…` P6 |
| 10.5281/zenodo.19935276 | Universal Closure Regimes (v2, 2026-05-01) | "programmatic/speculative; no experiment, dataset, or falsifiable prediction" | 06 §2.2 |
| 10.5281/zenodo.20009490 | Targeted Isolation of High-Resonance Mersenne Candidate (2026-05-03) | heuristic sieve, post-hoc correlation, one unverified candidate | 06 §2.3 |
| 10.5281/zenodo.20045543 | Canonical Explorations in Geometric Routing (v1.0.1, 2026-05-06) | 70B/140B and halting claims "not supported by current native source or behavioral receipt" (`integration/geometric-attention-research-2026-09/local-research.md`); three works cited, footnote 1 attached ~120×; DataCite creator ORCID mismatch; review recommended "Annotate or retract" | 06 §2.4; 09-factcheck B37; 08 P6 |
| 10.5281/zenodo.20091456 | Topological Phase Transport and Thermodynamic Stability in Prime Aligned Multi-Agent Routing Manifolds (2026-05-09) | large-scale claim with no system/dataset/metric; "quantum translation layer" metaphorical | 06 §2.5 |
| 10.5281/zenodo.20370068 | Discrete Prime-Aligned Hex-Hive Topologies, Continuous Hopf Phase Transport… (2026-05-24) | abstract only; its §6 ablations are the prime-router measurements registered "some-true" (MECH-01); collision-avoidance theorem judged not to follow (survey 06) | 06 §2.6; `prime_router_geometric_context_evidence.md` |
| 10.5281/zenodo.19068826 | UOR Framework v0.1.0 (UOR Foundation software) | vendored standard | 06 §2.7; `archive/vendor-snapshots/uor_standards/UOR-Framework/CITATION.cff` |
| 10.5281/zenodo.18673701 (not Casey's) | Q-Jamba | "structured coupling, not quaternion algebra, drives FFN gains" — caution for the quaternion line | `archive/research/external-literature-reconnaissance-2026-10.md:241,400` |

Repo-wide stance (Oct): "No peer-reviewed body connects Riemann zeta zeros to language modelling or neural computation" (reconnaissance :266). Note: the PDF of 20045543 is said to be in `research/prime-analysis/…` (LFS) — outside this slice.

## 11. Open questions for Casey

1. Should the Zenodo 19243034 paper get an erratum (untrained baseline gate, permuted ≈ Hopf), and 20045543 be annotated or withdrawn, as the 16 Sep review recommended? Was either done?
2. D23 bans the soft surrogates that made hard geometric selection learnable (starling surrogate, A4 relaxations). What is the intended gradient path for hard selection under D23/D32 — STE only, D37 offline float, or something geometric?
3. The only geometry-attributed gains are learned structured weights/transport (quaternion weights −0.018 BPB, transport −0.07 nats); fixed root-system codebooks lost each time. Is the thesis "Hopf/2I as a parameterisation for QAT" rather than "fixed geometric routing"? This decides how Stage 4 frames Hopf/SH as the data structure.
4. The honesty pass found agent-written scorecards with constants. Were any results from the Sep 25 – Oct 2 cloud sandbox (`archive/handoff/cloud-20260928/`) independently re-executed?
5. Energy: integer emulation was 4.3× worse J/token than float. Is the energy claim now resting only on D5-a residency (cache-resident model), and has a hardware-counter measurement been planned?
6. `projects/riemann-lean` and the prime-zeta codebook: is the zeta construction meant to carry semantics, or only exact identity (as the 5 Sep review states)?
7. The 16 Sep external review (`archive/integration/review-2026-09-16/`) and the Stuck-Point Review.html: who wrote them (external person or a Claude/ChatGPT session)? Their provenance matters for how much weight the thesis gives them.
