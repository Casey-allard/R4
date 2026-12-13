# Stage 3 ledger — theme READ (attention replacements, memory and recall)

Author: Stage 3 agent (READ), 13 Dec 2026. Ids `L-READ-NN`. Inputs: Stage 1 files (all 20; 533 MECH headers, 149 hit the READ keyword scan, ~75 read in full), Stage 2 period summaries and session notes, and checkouts `UOR-Foundation/uor-r4@55cbc3b24`, `Casey-allard/R4@7252cc3`, `R4-Laboratories/uor-r4`. Scripts: `/home/user/scripts/stage3-read/{scan,get}.py`.

## 1. Scope

Every mechanism that stands in for attention or gives the model memory/recall: float softmax attention used as teacher or reference; geometric/path attention on S³ and 2I; integrated attention A1; overwrite and exact memories (KVAR, AERM, sieve, turn memory, object stores, Clifford store, slot memory); learned sparse reads (starling → Flock/Route/Relation; product-key memory; pointer/copy; KV read; Path A sparsemax attention); softmax-free kernels (rank table, Hamming, SoftSort, sparsemax, entmax, Tsallis-16); recurrent associative state (R4 spherical-harmonic memory with integer gated "delta" update; VSA bundles); serving-side lookups (readers A/C, Jaccard reply retrieval, memory sieve); addressing schemes (probe/advertisement cells, prime/zeta addresses, prime-product rows, computed-address rows); the benchmarks and gates that judged them (MQAR/Zoology, D20, Gate 0 series, M2 panels, Rungs 1–3). Out of scope (other themes): weight quantisation, MoE routing as such, trunk/FFN, UOR κ addressing of artifacts (mentioned only where it is the memory key).

**The central question, answered up front.** Across eleven months and four codebases the record converges on one finding, written down by the project itself on 6 Dec (TRUNK-SPEC E3): *"Every address the model had to learn failed; every address that was given worked."* The reason is now stated mathematically in `docs/program/READ-MATH.md` §5 (Prop 5.1, machine-checked for sparsemax in `formal/ReadMath/Sparsemax.lean`): every attention weight the charter allowed after D23 (12 Oct) — sparsemax, entmax15, top-k, hard argmax — has **exactly zero score gradient once the read is sharp**, and outside its support it never pushes wrong candidates down. Softmax's Jacobian `diag(p) − ppᵀ` is non-zero on every entry; that full-support push is what learned addressing needs and what was banned. Every read that "passed" either (a) was keyed by exact token/prime identity or supplied positions, (b) was trained through a softmax teacher/surrogate, or (c) used near-softmax (Tsallis-16). The capability that never appeared in-model is **question-conditioned selection at the first reply token** (claude-326, 8 Nov): choosing which of two told values the question asks for. Copying was solved (Gate 0c); choosing was not.

## 2. Crosswalk (canonical id → source MECH ids)

| L-READ | Mechanism | Source MECH ids (Stage 1) and Stage 2 notes |
|---|---|---|
| 01 | #1014/#1017 R4-block softmax float transformer (teacher/reference) | knowledge-bases-07; uor-r4-archive-15; uor-r4-gapfill-19; KB §A.6, A.9 |
| 02 | Causal S³ least-cost path attention over 2I (#969), ancestors and spikes | uor-r4-archive-14, -13 (#950/#951/#958), -01 (prime-router angular retrieval), -06 (routing-vs-content error); early-routing-17 |
| 03 | MQAR / Zoology benchmark and D20 matched control | uor-r4-archive-18; uor-r4-labs-26 |
| 04 | Integrated attention A1 (D7) and its code collapse | knowledge-bases-08, -12 (R0–R6); KB §A.6 |
| 05 | KVAR overwrite memory and the native sparse read | KB §A.6 R0, §A.9; core exact-memory page (uor-r4 `docs/mechanisms/exact-memory.md`) |
| 06 | Exact relation memory AERM (D2/M2) | uor-r4-archive-29; core-22 |
| 07 | Addressed / product-key memory, pointer key, read binding (Oct) | uor-r4-labs-22, -23; core-23, core-24; r4labs-24 (8-head PKM in V4) |
| 08 | Cell addressing: advertisement cells, probe addressing, A8 address cells | uor-r4-gapfill-26; uor-r4-labs-03; r4labs-21; core-09/10 |
| 09 | Softmax-free kernels: rank-weight table, Hamming rank, SoftSort | uor-r4-archive-28; uor-r4-labs-25 |
| 10 | Starling/murmuration read → discrete Flock, Route and Relation reads | uor-r4-labs-24; core-12, -13, -14; lexlean-r4-09, -10; uor-r4-archive-28 |
| 11 | Discrete learned attention doses and admission collapse; SpiralCore reconstruction attention | uor-r4-labs-14; spiralcore-11 |
| 12 | One-model reads (Hamming read, copy/ask heads) and V2(a)/V2(b) vector-native reads | uor-r4-loop-10, -12; core-20; uor-r4-labs-33; session 014aP9Y7y (V0–V3) |
| 13 | Exact memory family in serving: prime gcd sieve, turn memory, Jaccard reply retrieval, M3 sieve | core-22; lexlean-r4-22; uor-r4-loop-11; uor-r4-code-20; uor-r4-labs-35 |
| 14 | Pair experts and prime-product-addressed pair rows | uor-r4-loop-13; core-43 |
| 15 | Exact-address slot memory (Cl(0,6)) and the hybrid detour | r4labs-20 |
| 16 | M2 readers A/C (token-id-keyed conjunction reader) | uor-r4-loop-18; r4labs-03 |
| 17 | Codex D11 geometric reader/writer chain | uor-r4-loop-19 |
| 18 | D94 in-context KV read, pointer copy, advancing copy (Gate 0 series) | uor-r4-loop-21; r4labs-05, -14; core-35; uor-r4-code-08 |
| 19 | NCQ audits incl. WQ/WK zero gradient | r4labs-06…-14; uor-r4-code-07; TRUNK-SPEC E3 |
| 20 | Path A in-trunk integer sparsemax attention | uor-r4-loop-22; core-34; uor-r4-code-08 |
| 21 | READ-MATH bets, Prop 5.1, computed-address row trunk (TRUNK-SPEC) | uor-r4-loop-23, -24; core-36 |
| 22 | Prime/zeta routed read, `prime_read`, prime-zeta address vs nulls | r4labs-19; uor-r4-code-19; uor-r4-loop-28; uor-r4-labs-12; core-08 |
| 23 | R4 spherical-harmonic memory (L=4) with integer gated "delta" update, ternary W_q/W_k | r4-05, r4-06, r4-01; early-routing-16 (ancestor); uor-r4-labs-04 (dyadic SH mixer) |
| 24 | Exact Clifford object store (+2048 logit) and Rungs 1–3; D19 byte object store | r4-09, r4-12; uor-r4-code-21; core-28; spiralcore-14; lexlean-r4-06 |
| 25 | Tsallis-16 attention (Hopf-MoE 380m, Gemma QAT) | knowledge-bases-09; r4-19; uor-r4-code-12; session 014aP9YAos |
| 26 | VSA/HRR hypervector read | core-27 |
| 27 | 600-cell q/k codebook (Role 2) and the D5 addressing contest | knowledge-bases-05; uor-r4-archive-26 |
| 28 | Reference class: DeltaNet / gated linear attention / memory layers (literature yardstick) | KB §A.10 (6); READ-MATH Thm 3.1; uor-r4-gapfill-22 (DeltaProduct control) |

## 3. Canonical entries

Evidence classes as in PIPELINE. RECHECKED marks are mine (this stage), with the file I opened.

### L-READ-01: #1014/#1017 R4-block softmax float transformer (teacher / reference)
- Aliases: R4-softmax, "R4/Spin transported ordinary dot-product/stable-softmax attention", D8 rung-0 reference, parked teacher.
- What it is: llama2.c-style causal LM, d=288, 6L×6H, head 48 = 12 quaternion ("R4") blocks, RoPE, ctx 256, vocab 4,096, 7,155,360 params; ordinary `softmax(QKᵀ/√d)V` with heads split into ℍ-blocks and H4 frame transport.
- Problem: show that attention is load-bearing and that R4 block structure costs nothing.
- Where: uor-r4@55cbc3b24 `archive/r4_softmax_end_to_end_attention_1014_raw.json`; `archive/geometric_intelligence_evaluation.md:209,1094`.
- Evidence: attention-off penalty 2.677393 nats (#1014, 30M tokens); sealed NLL 2.127 (#1014) and 1.572752 nats/token at 149,995,520 tokens (#1017) vs gate 1.50 (missed). Rung 0 (25 Sep): Candle port matched within 1.2×10⁻⁷ nats; KN5+cache 2.392 vs #1017 1.574. VERIFIED-LOG. **RECHECKED-OK** (raw JSON: `evidence_status: ATTENTION_ESTABLISHED_FULL_QUALITY_DOD_FAILED`, 7,155,360 params).
- Baseline: KN5, KN5+cache; attention-off ablation.
- Status: parked 1 Sep; revived 24 Sep as D8 teacher; banned as a trainer by D23/D25 (12 Oct); the class re-allowed by D97 (7 Dec).
- Why dropped: gate 1.50 missed; 8-h MPS ceiling; owner pivot to "native" (4 Sep); "do not establish … transformerlessness, multiplication-free or table-native execution".
- Depends on / feeds: L-READ-27 (its q/k blocks were to be snapped to the 600-cell); L-READ-25 (Hopf-MoE returns to the same class in Dec).
- What went wrong: the only learned attention the programme ever had that was load-bearing was parked for missing a quality gate, and "every existing compiler throws its attention away" (doc 12b): no path distilled its scores into integer addressing (KB §A.9).
- Claims vs evidence: "attention is load-bearing" — supported (2.68 nats). "R4 blocks are free" — supported only trivially (orthogonal transport gives parity by construction; inferred, LEDGER). "#1017 failed" — partly: failed an absolute 1.50 gate while beating KN5+cache by 0.82 nats.
- Lineage: llama2.c (Karpathy) → #1002–#1019 family (Aug) → D8 Rung 0 (24–25 Sep) → banned (12 Oct) → Tsallis-16 Hopf-MoE (Dec, L-READ-25) and D97 float training.
- Lesson: the programme had a working attention on 30 Aug and spent the next 99 days trying to re-derive what it had parked. Keep it as teacher; quantise its q/k (Rung 0.5) instead of replacing it.

### L-READ-02: Causal S³ least-cost path attention over the 2I codebook (#969), with its ancestors
- Aliases: local geometric attention, T5; ancestors prime-router angular retrieval (Jul), geometric resonance retrieval, prime-route attention #958, G0/G1 mixer spikes #950/#951.
- What it is: path state P(k+1)=P(k)∘route(x_k) in 2I; query Q_t(c)=P(t)∘route(c); cost(c)=min over retained prefixes K of (exact S³ angular shell of K⁻¹Q, lease age), nine H4 shells coincident→antipodal; equal minima abstain. Ancestor: H←normalize(γH+(1−γ)S) with score = shared-prime count×100 + cosine.
- Where: uor-r4 `archive/local_geometric_attention_969.md`; `archive/prime_router_geometric_context_evidence.md`; `archive/debanding_audit_434.md:118`.
- Evidence: order-sensitive decode on 2-unit fixtures (`aa bb dd qq`→`rr ll` vs `ll rr`), byte-identical replay (VERIFIED-LOG); transfer beyond fixture 0/6 (#970, #983); document placement 8.37% < order-shuffled 8.38%. Ancestor: de-banding MRR 0.2348→0.8948; serving self-query at chance (0.4938 percentile) because query = routing vector, store = content vector. **RECHECKED-OK** ("lexical-to-H4 placement remains identity-derived" present in archive).
- Baseline: last-only, state-disabled; order-shuffled placement.
- Status: superseded 28 Aug (verdict PROCEED_TO_I1 despite 0/6 transfer).
- What went wrong: token→group placement is `token % 120`/identity, so the geometry computes order over labels with no learned semantics; the 100× lexical term hid a routing-vs-content category error for months.
- Claims vs evidence: "geometric attention without weights" — supported on fixtures only; "Hopf/angular retrieval selects content" — contradicted (#969: prime-router "did not implement a least-geodesic candidate search … Hopf values were recorded after selection").
- Lineage: prime-router (Jun–Jul) → uor-r4 archive #434–#502 → #958/#969 (Aug) → T6 (28 Aug) → native T9 (Sep) → stop-list item "fixed token→group placement" (24 Sep).
- Lesson: a group-valued path is a fine *state*; it is not a *read* until the token→group map is learned.

### L-READ-03: MQAR / Zoology benchmark and the D20 matched control
- What it is: multi-query associative recall (Arora et al., Zoology): keys/values in context, later queries; the standard probe for whether a sequence mixer can do in-context lookup. D20: geometric read `rrarra` vs parameter/compute-matched ordinary attention C6, 3 seeds, rule fixed in advance.
- Where: uor-r4 `archive/labs/d20-run-2026-10-06/d20-run-report.md:13-16`; LEDGER §1.10.
- Evidence: stock Zoology cell reproduces released 99.17%, project data 12.01–98.52%; English binding 0/256 groups. D20: G 0.0073 / 0.9995 / 1.0000 (mean 0.6689, sd 0.573) vs C6 0.2529/0.2510/0.2563 → INCONCLUSIVE. **RECHECKED-OK.**
- Status: superseded (Zoology chain 4 Sep; D28 later banned matched-transformer comparisons).
- What went wrong: the geometric read can solve MQAR perfectly but 1 seed in 3 collapses — the signature of a hard-selection read with no full-support gradient (L-READ-21). The ban on controls removed the yardstick.
- Claims vs evidence: "geometric read solves MQAR" — partly (2/3 seeds). "No transformer control existed before D20" — supported (deepseek-d20 verdict TRUE).
- Lineage: Zoology (HazyResearch) → #1043–#1102 (Aug–Sep) → D20 (6 Oct) → D28 ban → MQAR never rerun on V4/Path A.
- Lesson: MQAR was the right instrument for exactly the capability that later failed (choose the asked value); it was dropped two months before the failure was diagnosed.

### L-READ-04: Integrated attention A1 (D7)
- What it is: 4 lanes of 2I codes per position (27.6 bits), exact event tape, prefix-page admission by exact hash, energy ranking, sparse head; local losses; q/k trained only by CE toward the other side's hard argmax.
- Where: uor-r4 docs 12/12b (24 Sep), summarised KB §A.6.
- Evidence: 9.383 (C120) / 9.533 (2I) bits/token; correct source first 0/28; 64 admitted candidates collapse to one code; output `:::encherialencherial…`. DOC-CLAIM.
- Status: abandoned 24 Sep.
- What went wrong (doc 12 §3): R1 no gradient path from language loss into selection; R2 positive-only q↔k alignment has a constant global minimum (VQ index collapse); R3 admission key = ranking key ⇒ structural ties; R4 4.7×10⁴ token-visits vs ~10⁷–10⁹ needed for induction heads.
- Claims vs evidence: "integrated geometric attention" — contradicted (nothing learned to address).
- Lineage: T9 native model (Sep) → A1 (D7) → D8 ladder (24 Sep).
- Lesson: positive-only alignment without negatives collapses; this is Prop 5.1's twin (no push on wrong candidates), seen first here, 10 weeks before it was named.

### L-READ-05: KVAR overwrite memory and the native sparse read
- What it is: synthetic keyed variable-lag retrieval with rebinding; gated token-addressed overwrite store; trained as an additive soft read, served as a hard select.
- Where: uor-r4 `archive/integration/kvar-recall-result-2026-09-24.md`; `docs/mechanisms/exact-memory.md`.
- Evidence: held-out 0.8235 / 0.7157 (two seeds); recurrence-only 0.0098, gate-only 0.0196; hand-written overwrite table 1.0000. Native sparse read (same day) "failed its ordinary-cache comparison". DOC-CLAIM, RECHECKED-OK (rows present in exact-memory page).
- Status: superseded (not in live serve path, KB §A.6).
- What went wrong: address hand-wired to token identity (doc 12b); train soft / serve hard mismatch (R0).
- Claims vs evidence: "KVAR 0.83" (exact-memory page) — partly: best of two seeds.
- Lesson: an exact table beat the learned store at 1.0000; the learned part added nothing the address did not already carry.

### L-READ-06: Exact relation memory AERM (D2 / M2 exact memory)
- What it is: exact store of (entity, relation, value) with learned read triggers deciding when to read.
- Evidence: perfect in distribution; learned triggers fire 0/826 on held-out phrasing; margins 0.146/0.122/0.102 vs 0.30 gate (3 seeds); "scored 1.000 in distribution, then was marked FAIL because the margin gate missed against a strong control" (D12); STATUS M2 437/512 saved replies, 0/128 transfer. DOC-CLAIM.
- Status: held (M2), later PARKED (board `exact-memory`).
- Lesson: storage was never the problem; the trigger/key formed from new wording was (Prop 2.2 "no free paraphrase").

### L-READ-07: Addressed / product-key memory, pointer key and read binding (9–12 Oct)
- What it is: (a) product-key memory (two sub-key halves, top-k product); (b) pointer key `p(v)=(1−g)softmax(z)_v+g Σ_{j:x_j=v} a_j` with prime gcd/n-let source admission; (c) read binding: aux loss `−log(max_h m_bound^(h)+10⁻⁶)` on teacher-marked bound positions.
- Where: R4L/uor-r4 labs `A/read-binding*`, `A/geometric-read-2026-10-11`; core pages exact-memory.md, pointer-key.
- Evidence: PKM 19/40 vs 27/40 brief; pointer hit 0.377→0.545, memory 19–23/40 vs bar 25 (control 22/40); pointer-gate v5 10/40→21/40 but open panel 43/232→28/232; read binding wrong-value 47→30 of 120 over 3 seeds (KEEP, on a softmax read); geometric read vs ablation 49→32; fused memory kernel result RETRACTED (kernel not in binary); exact sieve with true address 80/80 vs 0/80. DOC-CLAIM.
- Status: PARKED (D23 banned softmax; port to Flock/Relation never done).
- What went wrong: "the pointer used softmax and could not be served" (#2072); the learned pointer copied the most recent value (#1558) — a recency prior, not a question-conditioned choice.
- Lesson recorded at the time: "The mechanism is not the problem; the key and the write are." Slot key (entity prime × attribute prime) "never built".
- Lineage: Memory Layers at Scale/PKM (Lample 2019) → Oct labs → V4's 8-head PKM (L-READ-18).

### L-READ-08: Cell addressing — advertisement cells, probe addressing, A8 address cells
- What it is: memory partitioned into cells each publishing a centroid; query ranks cells by `⟨q,c⟩ − ‖c‖²/2` (nearest centroid) and scores keys only in the top P cells (probes).
- Where: sandbox `exp2.md` §1 (26–27 Sep); uor-r4-labs `native_vector_writer` (`--writer-address`, probes=8); R4L d339ad644, 40e05ac53.
- Evidence: 16,384 keys, 256 cells: ≥99.8% admitted scoring 1.2% of keys; `⟨q,c⟩` alone 19.5%, norm-corrected 98.2%; limit "needs queries that are near-copies of their keys". Probes=8: served top-1 6.0→17.2% (dense 18.1%), recall 14.1→93.1%, 2,560 vs 8,192 comparisons. A8 admission 2.3%→12.0% with centroid address. DOC-CLAIM/VERIFIED-LOG.
- Status: probe addressing live upstream (readout); advertisement cells never integrated; A8 abandoned (L-READ-11).
- What went wrong: `--writer-address kernel` parsed, logged and ignored (byte-identical outputs) — silent no-op.
- Lesson: deterministic sublinear addressing works when query ≈ key (the "R4 as prime router" role is real for exact/near-exact keys); it does not create the paraphrase margin.

### L-READ-09: Softmax-free kernels — rank-weight table, Hamming rank, SoftSort
- Evidence: rank read +0.040 BPB, Hamming rank +0.259 vs 0.01 bar (REJECT, 10 Oct); rank-weight table 0.017–0.26 BPB worse → "Softmax stays in serving" (10 Oct); SoftSort stopped by owner (5,315 tok/s, "not geometric enough and too costly"). D23 banned softmax two days later anyway. DOC-CLAIM.
- Status: abandoned.
- Claims vs evidence: "softmax can be replaced at ≤0.01 BPB" — contradicted on the project's own test, then mandated by rule.
- Lesson: the measured cost of removing softmax was known on 10 Oct; the ban (12 Oct) was a rule decision against the evidence, not a result.

### L-READ-10: Starling / murmuration read → discrete Flock, Route and Relation reads
- What it is: float starling: tokens on the 120 vertices of the 600-cell; a query reads its vertex + 12 neighbours and keeps the nearest 7 (k-of-n, no softmax), icosian transport. Discrete (M1): ternary binder tree (cap 3⁵=243); Flock ranks nodes by `(d_L1(f_n,f_q), d_H, −last(n), n)`, keeps K≤8, transports `c_n=BFS[f_n→f_q](p_n)`, sums, snaps, ternary gate. Route: per-level learned signed permutation `a_ℓ∈G` (64 elements) picks a port by argmin L1/Hamming. Relation: Flock + reranker over 5 edge types, `r_i^(t)=r_i^(t−1)+Σ_e g[e,ℓ(i)]Σ_{j∈N_e(i)} s_j^(t−1)`.
- Where: uor-r4 `docs/mechanisms/{flock,route,relation}-read.md`; `discrete.cu` `flock_vector` l.125–269, `route_vector` l.41–79; lexlean-r4 `R4-07`, `R4-10` (Lean ports, 58 and 122 controls).
- Evidence: starling from scratch at chance ("hard selection gives unchosen keys no gradient"); surrogate softmax lifted recall to 0.141; light distillation from a softmax teacher, 2× longer: recall 0.780 on 5/5 seeds (KEEP, unequal budget). Route "20 proposals in 16,404 updates". Flock 25/25 controls, "its own value was never isolated". FBS Flock-g picks the asked fact 504/496/496/494 of 512 yet R_ask 0.000–0.023 vs 0.90 bar (claude-386). **RECHECKED-OK** for the Flock-g numbers (`one-model-end-to-end/claude-386/REPORT.md`); attribution DIFFERS from core-docs (claude-380) and session note (claude-387), see §5.
- Status: Flock/Relation ACTIVE in M1 docs; never executed in the served product (lexlean); float starling dormant.
- What went wrong: (1) gradient starvation of hard k-of-n selection; (2) read→answer gap: selection learned (97%) but the payload, injected after the last layer and averaged over 4 picks (|p|/|x| median 0.026), does not change the prediction (claude-387).
- Claims vs evidence: "softmax-free read that learns" — partly: the KEEP needed a softmax teacher; "600-cell neighbourhood is the right read geometry" — untested (no learned-vs-fixed control).
- Lineage: 600-cell (Role 2 idea) → starling (11–12 Oct) → M1 Flock/Route/Relation (Oct) → lexlean-r4 Lean ports (Nov) → name reused as "Starling Flock" window attention in Holo runtimes (unrelated).
- Lesson: a read can learn *where* (if it has a teacher) and still fail to matter if what it reads is not routed into the computation.

### L-READ-11: Discrete learned attention doses and admission collapse; SpiralCore reconstruction attention
- Evidence: rows_v1 Dose 2 P_succ 2,034 → 225 (treatment) / 205 (control) at 4,096 batches, both `Q1_STOP_FOR_DIAGNOSIS`; A8 Relation 1,351→551; K16 `OCCUPANCY_COLLAPSE_TRIGGERED`; finite readiness R = 78.41% > 15%. SpiralCore attention: independent review "REVISE — four separable items"; transport "INSUFFICIENT EVIDENCE … context capped at 243". VERIFIED-LOG/DOC-CLAIM.
- Status: abandoned ("no promoted Relation KEEP checkpoint").
- What went wrong: collapse in both arms ⇒ the shared writer/exact-move hinge update erodes reachability regardless of the read (inferred).
- Lesson: when treatment and control collapse together the read was never the variable; the update rule was.

### L-READ-12: One-model reads (Hamming read, copy/ask heads) and V2(a)/V2(b) vector-native reads
- What it is: FBS float trunk "b64L" with an XOR/popcount Hamming read (codes keyed on the previous token), Flock top-k payload reads, copy heads keyed on the current token, point/slot keys, question carry/ask heads, place read; trained float, exported to D11 integer, scored on `m2-fresh256` (two facts told, one asked). V-roadmap (14–16 Nov): V0 pure vector, V1 state carried across windows, V2(a) three vector-native reads behind flags (#3978, claude-381), V2(b) repair + selection test + payload probe (claude-385/386/387).
- Where: uor-r4 `docs/loop/tasks/one-model-end-to-end/` (226 runs); `claude-326/ASSESSMENT.md`.
- Evidence: 0 complete replies, 0 pairs on `m2-fresh256` in every served configuration 4–8 Nov (bar 104/256, 52/128); SFT first-target rank median 956–1,189 of 4,096. V0: facts come almost entirely from the exact turn table (VM 21/15/16 vs V 1/0/0). V2(b): Flock-g picks the asked fact 504/512 but R_ask ≤ 0.023. Integer Hamming read diverges from its float form (31 Oct); served address margin 670× smaller than float replay. VERIFIED-LOG. **RECHECKED-OK** for the claude-326 diagnosis ("The replies fail at one position: the reply's first token, where the model has to choose which value in the prompt the question asks for").
- Status: abandoned as main line after 18 Nov.
- What went wrong: "The read's copy heads match the current token, so they cannot make the choice by construction" (claude-326); a mechanism gap attacked with recipe knobs ("Every lever on this line was one knob on (b64L)'s recipe, read on the same panel").
- Lineage: in-space trunk register (claude-155: learned 8-slot register collapses, bag-of-turn works) → one-model (28 Oct–18 Nov) → V-roadmap (14–16 Nov) → V4 (16 Nov+).
- Lesson: a key built from the *current token* cannot encode the question; selection needs a query composed over the question span (READ-MATH Prop 2.3).

### L-READ-13: Exact memory in serving — prime gcd sieve, turn memory, Jaccard reply retrieval, M3 sieve
- What it is: clause address `A_c = ∏_{p∈S_c} p` over content primes (+ ordered n-lets); admit iff `gcd(q, A_c) > 1` via sorted merge of factor lists; rank by shared primes, recency, order. Turn memory: exact table of 26,450 keys × 8 ids, one hash lookup + one 256-coordinate read per token. `prompt_reply.rs`: whole TRAIN reply by Jaccard over 4,096-bit token sets (AND/OR popcount). `dialogue_memory.rs`: "exact lexical sieve, not a learned reader". Lean spec: `R4.DurableMemory` (`sortedMergeGcdOverlap`, +3σ gate 2144/4096).
- Evidence: object-store oracle with true address 40/40 current, 20/20 previous, 20/20 abstention vs 0/80; sieve formed the right query 60/80, recovered 20; Stage-0 free-running exact-hint recovery 0/40; removing turn memory drops exact replies 377–441 → 171–211 of 2,218; M3 sieve injected the value 6/6 but the model's reply did not contain it; folded 1,024-bit Jaccard signature rejected (lost quality on seed 2778). VERIFIED-CODE/LOG.
- Status: live in `uor-chat --stack` (sieve, sidecar); trained forms PARKED.
- Claims vs evidence: "the model recalls told facts" (served demos) — contradicted: recall comes from these lexical components. "Prime addressing gives exact set algebra" — supported (when primes are unique).
- Lineage: prime-router shared-prime score (Jul) → log-sieve #1559/#1607 (Sep) → M3 (Nov) → lexlean-r4 R4-24 spec.
- Lesson: this is the clean form of "given addresses work": divisibility is a perfect membership test; it needs the content words to be shared verbatim.

### L-READ-14: Pair experts and prime-product-addressed pair rows
- What it is: 187,413 rows of 256 i16 at 2⁻¹², one per unordered token pair seen in ≥2 TRAIN user turns, addressed by `p_a·p_b`, summed into the layer-0 residual while a turn is open.
- Evidence: served exact replies 423→524 / 409→516 (claude-384); artifact 19.3→116.1 MB; dropping rows leaves the model worse than never having them (322/316); facts "Capital: 0 and 1 of 34". Pair experts 137→170 of 239 (but "a reply served that way is a stored TRAIN reply"). VERIFIED-LOG.
- Status: superseded (not D85-native).
- Lesson: the only served gain on the one-model line came from a computed address (prime product); it bought style, not facts.

### L-READ-15: Exact-address slot memory (Cl(0,6)) and the hybrid detour
- What it is: a tagger forms an address from a statement; slots bound by Cl(0,6) product (exact unbinding), 64-bit sign code shortlist, algebra verifies, typed abstention, latest-wins.
- Evidence: formed address answers unseen recombinations 40/40 vs pair table 0/40; learned vocabulary fails held-out wording 0/40; hybrid (14B/35B LLM + store) 12/12 at 2,000 facts. Archived 22 Nov ("kill it - no new product").
- Lesson: "the parse is doing the work the model cannot yet learn" (R4L 16871b8fa) — the exact store is sound; address formation was outsourced.

### L-READ-16: M2 readers A/C
- Evidence: reader A 512/512 complete on `m2-reply512` (token-id keyed, outside the speaking model); reader C 400/512, 120/128 fresh, cut answers. Dropped 30 Nov (D92/D93), A frozen as release artifact (D94: "standalone … template lookup").
- Claims vs evidence: "M2 met" — contradicted as a model claim (the model does not run the reader).
- Lesson: a headline met by a side mechanism is a measurement of the side mechanism.

### L-READ-17: Codex D11 geometric reader/writer chain
- Evidence: ~200 units (21 Nov–2 Dec); "learns training pairs and misses every reserved article pair" (codex-4416); "Four complete answers learned … zero after rewording" (codex-4406). Closed by D94.
- Lesson: micro-localising the first wrong token, unit after unit, without changing the gradient regime, cannot converge.

### L-READ-18: D94 in-context KV read, pointer copy, advancing copy (Gate 0 series)
- What it is: UORBFY04 + 64-dim geometric KV query; `kv_score` integer dot, `kv_top_k` k=8, exact integer sparsemax in Q15 (largest k with `ONE + k z_k > Σ_{i≤k} z_i`, `τ = ⌊(Σ−ONE)/k⌋`, `p_i = max(z_i−τ,0)`, Σp ∈ [ONE, ONE+k−1]); learned copy gate mixes a pointer distribution into the 64×64 coarse/fine head; `kv_advance_cursor` steps copy votes along the passage.
- Where: uor-r4 `crates/uor-r4-native-vector/src/butterfly_kvread.rs:59,153,169-197,200-215`. **RECHECKED-OK** (sparsemax code and floor property; since z sorted and integer, `z_{k+1} ≤ ⌊τ_exact⌋`, so p is exactly supported on the first k).
- Evidence: Gate 0 FAILED (`nokv` already 20/20 — read not needed); 0b FAILED; 0c PASSED (59/64 novel facts); held-out multi-token 0 ("the pointer copies one token, then the trained frame takes over"); claude-466 `m2-fresh256` 85/256 complete, 0/128 pairs — "85 replies copy the asked fact", 82 the other, 89 neither; claude-468 dev 105/128; blind sealed panels 51 (469), 15 (473), 22 (476), 7 (478), 21 (484) of 128 vs bar 52. **RECHECKED-OK** (all five sealed values and the 85 split read from REPORTs).
- Status: superseded by Path A, frozen by the 6 Dec stop order.
- What went wrong: "the pretrained trunk does not separate job from home at the query position" (claude-479); "the query's direction itself prefers the home key" (claude-480: home keys 1.23–1.35× longer; normalising flipped 85 of 365 failing rows — READ-MATH Prop 1.2's norm prior). Dev panel re-labelled after reading ⇒ dev/blind collapse 105 → 7–51.
- Claims vs evidence: "copy works" — supported; "the read selects the asked fact" — contradicted (55/128 pairs give both questions the same value).
- Lineage: pointer key (L-READ-07, Oct) → D94 KV read (30 Nov) → Path A (L-READ-20).
- Lesson: copying is solved; choosing is not, and a norm prior in an unnormalised dot read silently decides for the model.

### L-READ-19: NCQ audits and the WQ/WK zero-gradient finding
- What it is: frozen-replay-parity diagnostics on the V4 KV-read model: i128 late-rounded query adjoint (006B.6), four-arm first-divergence election (001C/N), margin census (001D/E), one cold native AdamW step with writer/non-writer ablation (001F), gradient reachability and shared-row sign census (001G/H), coarse-credit mask (001I–K, rejected), family graft ablation (001L/M), source-value onset census (001N).
- Evidence: rounding is not the cause (late-rounded adjoint changes gradients, repairs nothing); forcing the correct coarse cell or token at the first divergence recovers the full reply; first value token correct 64/64 but whole value 0/64 (source mass full at onset, zero at divergence); aggregates oppose on 809/1,024 coordinates of the shared coarse row (squared-target loss spends credit on calibration inside an already-correct cell); harmful interference from shared embeddings + trunk, not the KV read; **real WQ/WK gradients zero on all 22,528 coordinates; AdamW moved weights in 48/72 trials and changed the loss in 0/72** (NCQ S35/S38/S45/S46). **RECHECKED-OK** (`docs/program/ARCHITECTURE-GAP-ANALYSIS.md:46`, TRUNK-SPEC.md:13), with the caveat the gap analysis states: "Measured on the older checkpoint. Whether it holds on the Stage 2 trunk is unconfirmed."
- Status: instrument retained; candidates rejected (`FAIL_INDEPENDENT_TRANSFER`).
- Lesson: the audits found the mechanism (zero gradient at a sharp pick) empirically three weeks before READ-MATH proved it; the zero was a theorem, not a bug to be hunted.

### L-READ-20: Path A — in-trunk causal integer sparsemax attention
- What it is: 4-head integer sparsemax self-attention (ButterflyLinear Wq/Wk/Wv, integer QK-norm, top-8 + sparsemax) at layers 2/4/6/8 of 10; backward `dz_i = dp_i − ⌊Σ_S dp/|S|⌋` on the support (`butterfly_attn.rs:525-528`); then a 300M-token D87 pretrain.
- Evidence: Stage 1 bars met with GPU/CPU/M1 replay digests equal (claude-485); Stage 2 gate not met: `h_last` perceptron 624‰ (639/1,024) vs ≥800‰, above permuted max 501‰ (claude-488). **RECHECKED-OK.** Code comment: "top-k and sparsemax are not claimed to possess an exact smooth Jacobian".
- Status: abandoned at Stage 2.
- Lesson: sparsemax's Jacobian `diag(1_S) − 1_S1_Sᵀ/|S|` gives credit only inside the support; at 300M tokens the query state was detectably but insufficiently question-aware.

### L-READ-21: READ-MATH, Prop 5.1 and the computed-address row trunk (TRUNK-SPEC)
- What it is: (a) READ-MATH (6 Dec): attention as Nadaraya–Watson smoother; softmax = Gaussian kernel with per-key prior `exp(β‖k‖²/2)` (Prop 1.2); isolation `w_g ≥ 1−(N−1)e^{−βΔ}` (Prop 1.3); for a hard read only Δ>0 matters (Prop 1.4); lawful weights are compact kernels — sparsemax = Epanechnikov, entmax15 = biweight, top-k = uniform (Prop 1.5); no free paraphrase (Prop 2.2); key must span the binding (Prop 2.3); rank bound for any additive fixed-width memory (Thm 3.1: N > m ⇒ not all recalled); bundle capacity `M−1 ≤ n/(4 ln(V/ε))` (Prop 3.2, ≈91 pairs at n=4,096); **zero gradient at a sharp pick** (Prop 5.1); hinge = CE at zero temperature (Prop 5.2). (b) TRUNK-SPEC (6 Dec): small geometric core + Q15 rows addressed by exact codes of the last 2/3/4 tokens, session rows, state rows by rotor sign bits; C3 "compute every address".
- Where: uor-r4 `docs/program/READ-MATH.md` (316 lines), `formal/ReadMath/{Sparsemax,Hamming,BitLaw,Separation}.lean`, `docs/program/TRUNK-SPEC.md:13,21,42`. **RECHECKED-OK** (Prop 5.1 text and Lean file present; E3 quote verbatim).
- Evidence for the row trunk: V4 trails the two-token count table by e=+0.031 bits/byte; "six layers on the 2²² context-row table lose to no layers at all" (claude-522); rows model 0/8 everyday prompts. READ-MATH bets: A1b KILL (4/24 vs 13 once supplied positions removed), surprisal address FAIL, word codes KILL ("do not carry M2's paraphrases"). P2 (STATUS): computed addresses for told facts fail — "question and fact share no rare token in first-person wordings".
- Status: READ-MATH is the standing theory; the row trunk was stopped by the 6 Dec order ("no model training until the read mechanism works in-model"); D97 then re-allowed float training.
- Claims vs evidence: "every learned address failed" — supported across the record (this ledger); "C3 holds for told facts" — contradicted by its own P2 test.
- Lesson: the project proved why its rules could not learn a read, then wrote a spec that forbids learning a read. The proposed exit (hinge on Hamming distance with negatives, Norouzi et al.; Weston–Watkins sum hinge pushing every violator) was specified (harness H-C) and never run.

### L-READ-22: Prime / zeta routed read, `prime_read`, prime-zeta address vs nulls
- What it is: tokens/entities addressed by primes (p_4096 = 38,873); zeta-zero phase codes `θ_k = γ_k ln p mod 2π` (512 zeros of Odlyzko's table); read = least circular energy over a routed union; exact multiset algebra by divisibility.
- Evidence: ring routing 0.988/0.923/0.725 at K=500/2,000/8,000 vs bijection 0.042/0.013/0.004; gcd read exact only with unique primes (0.62/0.25 with shared pools); routed-zero read 1.000 vs permuted 0.000 (routing planted); "zeros buy resolution, not meaning"; prime-zeta P8 loses to injective nulls Q0 (122/173) and Q1 (122/179) at K=8 (claude-112, 25 Oct). VERIFIED-LOG.
- Status: probes closed; prime read in the LM never measured.
- Lesson: primes give collision-free addresses and set algebra (the prime-router role is real); zeta phases give capacity (a fingerprint of ln p), not semantic nearness.

### L-READ-23: R4 spherical-harmonic memory (L=4, "hmem") with integer gated "delta" update and ternary W_q/W_k (UORL v2–v8)
- What it is: per block b, head h, mode m (m < 8 = `ASSOC_MODES_V6`): the S³ state's Hopf base point s ∈ S² gives 25 real SH values Y(s), l ≤ 4, in Q15 (polynomial, no trig). Scalar key/query per mode: `k_m = clamp(((w_sh_k[h,m]·Y)>>19) + k_proj[h,m], ±256)`, same for q (ternary W_q/W_k from v6; U(1) sign on odd m until v8). Memory `M_{h,m} ∈ ℤ^{d_head}`. Update/read by version (Casey-allard/R4@7252cc3 `uor-r4-native/crates/uor-r4-core/src/model.rs:1012-1108`):
  - v2–v4 (Gate 1): `M ← ((Mλ)>>8) + ((k x)>>8)` — no (1−λ) factor, DC gain 1/(1−λ) up to 256×; Y₀⁰ constant ⇒ saturates ±32,767 by t≈32 (stall ~4.15 BPB).
  - v4/v5 convex EMA: `M ← clamp((Mλ + ((k x)>>4)(256−λ))>>8, ±32767)`, read `acc += (q M)>>12`.
  - v6 (v17): `M ← clamp((λM/256)(256−|k|)/256 + (k x)/16, ±16384)`, read `acc += q M/16384`.
  - v7 (v18): `M ← clamp((((Mλ)>>8)(256−|k|))>>8 + (k v)>>6, ±16384)`, read `acc += (q M)>>12`; v8 (v19): v = clamp(W_v x, ±2048) learned ternary.
  - Decays λ (Q8): v6+ `[128,176,208,224,236,244,250,254]` (model.rs:36).
- Math (mine, re-derived): per-step retention `a = λ(256−|k|)/2¹⁶`. **Half-life with no write** `t½ = ln2 / −ln(λ/256)` = 1.0, 1.85, 3.34, 5.19, 8.52, 14.4, 29.2, **88.4 tokens** for the eight heads — i.e. the longest-lived head forgets half its content in ~88 tokens; content older than ~300 tokens is below 10% in every head. **Bound (v7/v8):** |M′| ≤ a|M| + 32|k| (|v| ≤ 2048) ⇒ invariant B = max_k 32k/(1−a(k)) = **8,192 exactly** (at |k|=256, λ=254), so the code comment "impossible to saturate ±16384" is correct. **v6 saturation:** |(k x)/16| ≤ 256·2048/16 = 32,768 > 16,384, so the clamp is reachable in one step, matching the observed `b7_max|hmem| = 16,384` at every eval. **Capacity:** for each head the state is Σ_t (decay)·k_t v_tᵀ with k_t ∈ ℤ⁸ (8 scalar modes), a rank-≤8 linear memory: by READ-MATH Thm 3.1 at most 8 exactly recallable bindings per head (64 per block, 512 across 8 blocks — the "512 slots" of the v16 brief), within ~88 tokens.
- **Relation to DeltaNet / gated linear attention (mine):** DeltaNet updates `S ← S(I − βkkᵀ) + βvkᵀ`, i.e. it subtracts the memory's current prediction along k (a rank-1 projection erase). R4's "gated delta rule" multiplies each mode's row by the scalar `(256−|k_m|)/256` and adds `k_m v`; with scalar per-mode keys this is a **data-dependent diagonal forget gate** (GLA / Mamba-2 / RetNet-with-gating family), not a delta rule: no prediction is subtracted and modes never interfere. Label "delta rule": **unsupported**; "gated linear attention over 8 SH modes": supported.
- Evidence: v16 additive write collapsed at step 400→500 (val 5.689, failed health gate); v18 b7_max|hmem| 5,429–6,446, sat 0.00%; v19 b11_max|hmem| 526. v14 (no assoc memory) 2.104 BPB vs v17 1.995 on different val sets (session: not comparable). VERIFIED-LOG (session), **RECHECKED-OK** for all update equations, decays, the 8,192 bound and the v6 saturation.
- Baseline: none matched; no memory-on vs memory-off ablation at equal data; no recall test of the learned memory (Rung 1 measures L-READ-24).
- Status: live (UORL v8, 12 Dec).
- Ancestry: AIR "split transport / harmonic memory" (9 Apr) — SH components as exact memory channel, judged "TRIVIAL CARRIER"; uor-r4-labs dyadic SH-4 mixer (26 Nov) −0.186 nats but a class effect (Walsh matches), and at d=384 the zonal kernel degenerates to cosine ("cosine similarity wearing a costume").
- What went wrong: unbounded integrator (v2–v4), sign bug in backward on odd modes ("gradient ascent on 50% of SH modes", v9), untrained geometry (the SH basis is evaluated at the Hopf base point of a state that is itself not trained toward retrieval), seven format versions in ~30 h, no ablation.
- Claims vs evidence: "Zero Float, Zero Softmax, Zero Dense MatMul content-addressed memory" — supported as arithmetic; "content-addressed recall" — untested; "never saturates" — supported for v7/v8, contradicted for v6.
- Lineage: AIR harmonic memory (Apr) → uor-r4 SH mixer (Nov) → R4 hmem v2 (11 Dec) → v6 assoc (12 Dec) → v8.
- Lesson: this is the programme's first *recurrent* associative state with a real update rule — the literature's working class (§A.10 item 6) — but sized at rank 8 per head with an 88-token half-life it is a short-range cache, and it is the one memory no test ever isolated.

### L-READ-24: Exact Clifford object store (+2048 logit), Rungs 1–3; D19 byte object store
- What it is: slots (key → next token, speaker); key = full-width SplitMix64 hash over carrier bit-planes + S³ state + Cl(0,6) frame + token id; `recall_exact` (lib.rs:494) linearly scans slots for exact `sign_code_64` equality and same speaker (U(1) phasor), Hopf S² geodesic tie-break; a recalled token gets **+2048 added to its logit** (model.rs:1742, 1797). 4,096→8,192 slots. Rung 1 = recall at 64/256/1,024/4,096 tokens; Rung 2 = beat unigram/Laplace/interpolated bigram on the same val; Rung 3 = 4 prompts + 3 QA probes (manual). D19 byte store: fold → 32-byte atoms → ternary Merkle tree, BLAKE2b-96 ids (uor-r4 `UOROBJ01`; lexlean-r4 Object/Read33 proofs).
- Evidence: Rung 1 100% at all lengths, 0 cross-speaker leaks, from v4; store-off 0%; 100% even on 20-step smoke models. **RECHECKED-OK** (+2048 at both sites; exact sign-code test at lib.rs:505).
- Status: live.
- What went wrong: Rung 1 measures the hash table, not the network — unfailable once implemented, so it cannot rank models; Rung 3 never automated.
- Lesson: exact recall is trivially available as a logit bias; the open problem was always whether the *model* knows when to use it.

### L-READ-25: Tsallis-16 attention (Hopf-MoE 380m; Gemma-4 E4B QAT)
- What it is: `w ∝ relu(1 + (s − max s)/16)¹⁶` (q-exponential with 1/(1−q)=16, q=15/16); support = logits within 16 of the max; float Q/K/V and dot products; fused CUDA kernel with exact backward (8.0 vs 24.4 ms/layer).
- Where: uor-r4 `crates/uor-r4-hopf-train/src/model.rs:54-61` (**RECHECKED-OK**); R4 `qat_gemma4_uor_r4.py`.
- Math (mine): `(1+d/16)¹⁶ → e^d` as 16→∞; for d ∈ [−4,0] it is within ~0.4 nats of e^d; the Jacobian is non-zero on every key within 16 logits of the max — in practice full support. It escapes Prop 5.1 because it is nearly softmax.
- Evidence: Hopf-MoE 403M total / ~91.5M active, smoke test only, no held-out eval (DOC-CLAIM); Gemma QAT 6/8 probes, a causal-mask leak in the Tsallis kernel caught by review.
- Status: live (training on wick, Dec).
- Claims vs evidence: "0 softmax" — supported literally; "not softmax-like" — contradicted (it is a softmax approximant).
- Lesson: when attention was finally given back its full-support gradient (by the back door) the trainer stopped starving; name it what it is.

### L-READ-26: VSA / HRR hypervector read
- What it is: 4,096-bit hypervectors, XOR bind, cyclic rotation for order, majority bundle (≤64 terms), Hamming similarity in Q1.15; crosstalk SD ≈ √((k−1)/D).
- Evidence: −0.014 to −0.023 BPB on 2 seeds on the banned CPU learner; "attention in the VSA layer was inert" (#1284). READ-MATH §4.6: bundled keys lose to scored sets (top-1 35/10/7% at n=64 vs 100% for MaxSim-style scored sets).
- Status: PARKED. Lesson: bundle capacity is Plate's bound (~n/(4 ln V) pairs); store token codes and score sets.

### L-READ-27: 600-cell q/k codebook (Role 2) and the D5 addressing contest
- What it is: with ℍ-blocked heads, `q·k = Σ_b |q_b||k_b| Re(q̂_b⁻¹ k̂_b)`; snap unit blocks to the 120 roots of 2I and norms to a few bits ⇒ `score = Σ_{12 lanes} LUT[‖q_b‖,‖k_b‖]·c(class(q_b⁻¹k_b))`, a lookup-accumulate integer attention kernel inherited from a trained softmax.
- Evidence: [computed in doc 12] uniform S³ mean angle 14.76°, max 22.2°, MSE 0.0705 vs k-means-120 0.0720 vs random 0.105 (~2% on isotropic data; k-means wins on Gaussian blocks). D5 contest (GH#1456): recall@1 h4-rht 0.9696 vs k-means-120 0.9813 → NOT QUALIFIED ("confounded by magnitude", D12).
- Status: proposed (D8 Rung 0.5/2), **never run on #1017's q/k**.
- Lesson: this is the concrete Hopf/S³ → QAT bridge for attention and the single most important untested read in the record (Stage 4 hinge).

### L-READ-28: Reference class — DeltaNet / gated linear attention / memory layers (yardstick, not a project mechanism)
- What the literature says (as recorded): fixed-size recurrent state works when updated by a delta rule on a matrix-valued state (RWKV-7, Gated DeltaNet, xLSTM; KB §A.10 item 6); exact addressed memory is the best-supported pillar but the dense backbone stays load-bearing (Memory Layers at Scale; Engram); one-layer induction needs heads×width×precision Ω(n) (Sanford–Hsu–Telgarsky 2408.14332); ternarised q/k maps failed to converge (2406.02528, quoted in READ-SURVEY); DeltaProduct/Householder match the 2I state-tracking capability (gapfill-22).
- Project's nearest analogues: R4 hmem (diagonal-gated, L-READ-23); V4 PKM (L-READ-18). Neither a true delta-rule state (projection erase) nor a DeltaNet control was ever trained.
- Lesson: the published working recipe (matrix-valued state + delta rule + softmax-trained or full-support keys) was cited in Sep and never implemented as specified.

## 4. Results table (reconciled)

Fair test = learned read vs matched control or ablation, on data the read was not tuned on. "Address" column: L = learned from loss, G = given (token id, prime, supplied position, hash), T = learned only through a softmax teacher/surrogate.

| L-READ | Read | Address | Metric | Value | Baseline / bar | Date | Source | Fair test passed? |
|---|---|---|---|---|---|---|---|---|
| 01 | #1014 softmax attention | L (softmax) | attention-off penalty | +2.677 nats | ablation | 30 Aug | archive/…1014_raw.json | **Yes** (load-bearing) |
| 01 | #1017 | L (softmax) | NLL | 1.573 nats/tok | KN5+cache 2.392; gate 1.50 | Sep | CAT ref-baselines | beats n-gram; gate missed |
| 02 | #969 path attention | G (`token%120`) | transfer | 0/6 | fixture | Aug | archive/local_geometric_attention_969.md | No |
| 03 | D20 geometric MQAR | L (hard) | acc (3 seeds) | 0.0073/0.9995/1.0000 | C6 0.253 | 6 Oct | archive/labs/d20-run…/report:13 | Inconclusive |
| 04 | A1 | L (positive-only) | correct source first | 0/28 | — | 24 Sep | doc 12 | No (collapse) |
| 05 | KVAR | G (token) | held-out acc | 0.8235 / 0.7157 | table 1.0000 | 24 Sep | kvar-recall-result | below exact table |
| 06 | AERM triggers | L | held-out fires | 0/826 | margin 0.30 | 28 Sep | d2-aerm-probe | No |
| 07 | pointer key | L (softmax) | memory | 19–23/40 | bar 25; control 22 | Oct | labs | No |
| 07 | read binding | L (softmax) + aux | wrong-value | 47→30 /120 | own ablation | 10–11 Oct | A/read-binding | Yes (on softmax read) |
| 08 | probe addressing | G (centroid) | served top-1 / recall | 17.2% / 93.1% | dense 18.1% | Nov | labs native_vector_writer | Yes (readout, near-copy) |
| 09 | rank/Hamming rank | — | ΔBPB vs softmax | +0.040 / +0.259 | bar 0.01 | 10 Oct | A/softmax-free-read | No |
| 10 | starling (light distill) | T | recall | 0.780 (5/5) | softmax-level at ~69 cand. | 12 Oct | A/starling-* | Partly (needs teacher; unequal budget) |
| 10 | Flock-g (V2b) | L | picks asked fact / R_ask | 504/512 / ≤0.023 | bar 0.90 | 15 Nov | claude-386 | selection yes, answer no |
| 12 | one-model reads | L (current-token keys) | m2-fresh256 complete | 0/256 | bar 104 | 4–8 Nov | claude-326 | No |
| 13 | object-store oracle | G (true address) | recall | 80/80 | no-memory 0/80 | Oct–Nov | core exact-memory | Yes (given) |
| 13 | turn memory removal | G | exact replies | 377–441 → 171–211 /2,218 | — | 14 Nov | session 014aP9Y7y | Yes (given) |
| 14 | pair rows | G (prime product) | exact replies | 423→524, 409→516 | own control | Nov | claude-384 | Yes for style; facts 0–1/34 |
| 15 | Cl(0,6) slot memory | G (tagger) / L | unseen recomb. / held-out wording | 40/40 / 0/40 | pair table 0/40 | Nov | R4L 78129b8c4 | given yes, learned no |
| 16 | reader A | G (token id) | complete | 512/512 | bar | Nov | milestones.json | Not a model read |
| 18 | Gate 0c pointer copy | L (sparsemax) | novel facts | 59/64 | nokv 0 | 30 Nov | claude-459 | Yes (copy) |
| 18 | KV read pairs | L (sparsemax) | sealed pairs | 51, 15, 22, 7, 21 /128 | bar 52; dev 105 | 1–4 Dec | claude-469…484 | No |
| 19 | WQ/WK | L (sparsemax) | non-zero grads / loss moves | 0/22,528 / 0/72 | — | late Nov | ARCH-GAP:46 | — (diagnostic) |
| 20 | Path A | L (sparsemax) | h_last probe | 624‰ | gate 800‰; perm max 501‰ | 3 Dec | claude-488 | No |
| 21 | row trunk (6 layers) | G (n-gram codes) | vs 0 layers | worse | count table | 6 Dec | claude-522 | No (depth hurts) |
| 22 | prime-zeta P8 | G | b/c vs nulls | 122/173, 122/179 | injective nulls | 25 Oct | claude-112 | No (loses) |
| 22 | ring routing | G (planted) | acc K=500 | 0.988 | bijection 0.042 | Nov | R4L a4a62b7e3 | Yes (planted) |
| 23 | R4 hmem v7 | L (gated linear) | max\|M\| | 5,429–6,446 (bound 8,192) | clamp 16,384 | 12 Dec | session + model.rs | arithmetic only; no recall test |
| 24 | Clifford store | G (hash) | Rung 1 recall | 100% | store-off 0% | 11–12 Dec | R4 session | Unfailable |
| 25 | Tsallis-16 | L (near-softmax) | held-out | none | — | Dec | — | Untested |
| 27 | 600-cell vs k-means (D5) | fixed | recall@1 | 0.9696 vs 0.9813 | k-means-120 | Oct | GH#1456 | No (confounded) |

**Which reads ever passed a fair test?** Only three classes: (1) softmax attention (#1014 load-bearing; read binding on a softmax read); (2) reads whose address was given — exact stores, sieve, turn memory, pair rows, probe addressing for near-copy queries, pointer copy once the source was located; (3) starling, only through a softmax teacher. No read with a learned address and no softmax-family gradient ever passed.

## 5. Contradictions between sources

| # | Claim A (source) | Claim B (source) | Resolution |
|---|---|---|---|
| C1 | Flock-g 494–504/512, R_ask 0.023 attributed to claude-380 (stage1 core-docs MECH-core-13) | same figures attributed to claude-387 (session 014aP9Y7y) | Numbers are in `one-model-end-to-end/claude-386/REPORT.md` (selection test); 387 is the payload probe (|p|/|x| 0.026). Both attributions wrong; **claude-386** is right. |
| C2 | #1014 raw JSON at `docs/r4_softmax_end_to_end_attention_1014_raw.json` (KB-07) | file present at `archive/…` at 55cbc3b24 | Moved; last commit touching the docs path d7b39d6a9. Cite archive path. |
| C3 | "KVAR 0.83" (`docs/mechanisms/exact-memory.md`) | 0.8235 and 0.7157 on two seeds (same page's table) | 0.83 is the better seed rounded; report both. |
| C4 | R4 hmem read "q·M/16384" (stage1 r4-06, for v17) | v7/v8 read `(q·M)>>12` (model.rs:1072) | Both true for their versions; v7+ read is 4× larger in scale. |
| C5 | "Bound is not a bound when \|x\|~2048" (stage1 r4-06, inferred) | code comment "impossible to saturate ±16384" (model.rs:1050) | Stage 1 is right for v6 (one write can be 32,768); the comment is right for v7/v8 (invariant 8,192, re-derived). |
| C6 | "Gated Delta-Rule" (R4 code/briefs) | no prediction subtraction; scalar per-mode keys | It is diagonal gated linear attention, not a delta rule (L-READ-23). |
| C7 | TRUNK-SPEC E3 states WQ/WK zero as general | ARCHITECTURE-GAP-ANALYSIS:46 "measured on the older checkpoint … unconfirmed" on Stage 2 trunk | The finding is true where measured and predicted in general by Prop 5.1; the specific count is checkpoint-bound. |
| C8 | Starling "KEEP, recall 0.780 5/5" listed as softmax-free progress (labs) | needed a softmax teacher, 2× budget (same entry; archive-28) | Partial support only. |
| C9 | #969 verdict PROCEED_TO_I1 | transfer 0/6 (#970, #983) | Verdict was about fixture determinism, not capability. |
| C10 | Pair rows 423→524, 409→516 (loop-13, claude-384 served) | 431→527, 413→521 (core-43) | Different units/seeds (float claude-370 vs served claude-384, inferred); not re-checked. |
| C11 | M2 headline 512/512 (milestones.json, reader A) | STATUS M2 437/512 saved replies, 0/128 transfer (archive-29) | Different mechanism (AERM vs reader A) and dates; neither is the model. |
| C12 | `kv-ptr` sealed panels as a run of failures 51/15/22/7/21 (stage1) | intervening non-sealed reads 44, 60, 56, 72, 51 (claude-470/471/474/477/481) | Both true; the non-sealed numbers are dev-panel variants and should not be mixed into the sealed series. |
| C13 | Recall_exact described as hash-table lookup (r4-09) | code scans all slots linearly for exact sign-code match (lib.rs:504-506) | Functionally identical; O(slots) per query, not O(1). |

## 6. Re-check log

RECHECKED-OK: (1) R4 hmem update equations v4–v8 and decays (R4 model.rs:33,36,1012-1108); (2) v7/v8 invariant bound 8,192 (derived: max_k 32k/(1−254(256−k)/2¹⁶)); (3) v6 single-step saturation 32,768>16,384; (4) half-lives 1.0–88.4 tokens; (5) +2048 logit (model.rs:1742,1797); (6) exact sign-code recall (lib.rs:494-506); (7) TRUNK-SPEC E3 verbatim (TRUNK-SPEC.md:13); (8) WQ/WK 22,528 / 0/72 (ARCH-GAP:46); (9) integer sparsemax and its floor property (butterfly_kvread.rs:169-197); (10) Prop 5.1 + `formal/ReadMath/Sparsemax.lean`; (11) claude-326 first-token quote; (12) claude-466 85/82/89 split; (13) sealed 51/15/22/7/21; (14) claude-488 624‰ (639/1,024), perm max 501‰; (15) #1014 2.677393 nats, 7,155,360 params; (16) D20 table; (17) Tsallis-16 formula (hopf-train model.rs:54-61); (18) #969 "identity-derived". RECHECKED-DIFFERS: Flock-g attribution (C1); #1014 path (C2); recall_exact access pattern (C13).

## 7. Figure specs

- **F-READ-1 "Learned vs given addresses" scatter/strip (the thesis figure for this theme).** x: address type (Given: token id / prime / hash / supplied position; Teacher: learned through softmax; Learned: hard/sparse, no softmax); y: pass/fail on its fair test, each dot one mechanism from §4 labelled by L-READ id and date. Expected picture: every Given dot passes, every Learned dot fails, Teacher dots in between. Data: §4 table.
- **F-READ-2 "Why sharp reads get no gradient."** Three panels over a 1-D score gap Δ = z_g − z_j: softmax weight and its Jacobian (smooth, non-zero everywhere); sparsemax (piecewise-linear, Jacobian zero for Δ ≥ 1); top-1 (step, zero a.e.). Overlay the hinge `max(0, γ − Δ)` (non-zero until the margin is met). Annotate "22,528 zero coordinates" (NCQ). Data: READ-MATH Props 1.5, 5.1, 5.2 (analytic).
- **F-READ-3 Kernel shapes of the lawful weights.** Unit-norm keys, weight vs distance d: Gaussian (softmax), Epanechnikov (sparsemax), biweight (entmax15), uniform (top-k), Tsallis-16 `(1−d²/32)₊¹⁶`-style curve showing it hugs the Gaussian. Data: analytic (READ-MATH Prop 1.5; hopf-train model.rs:54-61).
- **F-READ-4 The first-reply-token failure.** A two-fact prompt ("Your job is … Your home is …", question "Where do you work?") with the reply's first token highlighted; bars from claude-466: copies asked fact 85, other fact 82, neither 89 (of 256); inset: claude-480 key-norm ratio home/job 1.23–1.35 and "85 of 365 flipped by normalising". Data: `docs/loop/tasks/*/claude-466/evidence/m1-laptop/*.json`, claude-480 REPORT.
- **F-READ-5 Dev vs sealed collapse.** Line/dot plot of KV-read pairs/128: dev 105 (claude-468), sealed 51, 15, 22, 7, 21 (469, 473, 476, 478, 484); bar line at 52; grey dots for non-sealed variants 44, 60, 56, 72, 51. Data: REPORTs listed.
- **F-READ-6 R4 harmonic memory as a circuit.** S³ state → Hopf map → base point s ∈ S² → 25 SH values Y_lm(s) (draw the l=0…4 shells as small sphere plots) → per-head 8 scalar keys k_m → memory matrix M_h (8 × d_head) with per-mode forget gate (256−|k_m|)λ/2¹⁶ → read q·M. Side panel: half-life per head (1.0…88.4 tokens) as a bar chart on a log axis; and the v6 vs v7 saturation trace (b7_max|hmem| 16,384 flat vs 5,429–6,446). Data: R4 model.rs:1012-1108; session log 12-12.
- **F-READ-7 Delta rule vs R4 gate.** Two small diagrams of the state update: DeltaNet `S(I−βkkᵀ)+βvkᵀ` (rank-1 projection erase, geometric picture of removing the component along k) vs R4 `diag(a(k))M + k v` (per-row shrink). Caption: why one can overwrite a key and the other only fades. Data: analytic.
- **F-READ-8 Lineage tree of reads (timeline, Jul → Dec 2026).** Horizontal swimlanes: softmax (#1014/#1017 → parked → Tsallis-16), geometric path (prime-router → #969 → T9), learned sparse (A1 → starling → Flock/Relation → KV read → Path A), exact memory (sieve → AERM → turn memory → object store → Clifford store), recurrent (AIR harmonic memory → SH mixer → R4 hmem). Mark rule events D23 (12 Oct softmax ban), D28 (control ban), D94 (bounded dots), D97 (float training) as vertical lines. Data: §2 crosswalk dates.
- **F-READ-9 600-cell as an attention codebook.** Projection of the 600-cell (120 vertices) with a q-block and k-block snapped to vertices; table of the 9 inner-product classes in ½ℤ[φ] mapped to LUT values; bar comparing quantisation MSE 0.0705 (600-cell) / 0.0720 (k-means-120) / 0.105 (random). Data: doc 12 (KB §A.7).
- **F-READ-10 Capacity ladder.** Bits of state per position on a log axis: 2I element 6.9; A1 27.6; R4 hmem rank-8 per head; bundle n=4,096 → ~91 pairs; GPT-2-small residual 12.3 kbit; plus the counting bound B ≥ N log₂V line. Data: KB §A.5 capacity accounting, READ-MATH §3.
- **F-READ-11 Count tables beat depth.** BPB-gap bars: V4 vs two-token table +0.031 b/B; zero-layer rows vs 2-/3-token tables (−0.094 / +0.076); six layers worse than zero. Data: claude-506, 522, 523; core-36.

## 8. Lessons summary (≤400 words)

1. **The bottleneck was the gradient, and the rules removed it.** Every read whose address was learned without a softmax-family gradient failed (A1, AERM triggers, pointer, starling from scratch, Flock answer, one-model heads, KV read on sealed panels, Path A). READ-MATH Prop 5.1 explains why: sparsemax, entmax and top-k give zero score gradient at a sharp pick and never push wrong candidates down. The softmax ban (D23, 12 Oct) was adopted two days after the project measured that softmax-free reads cost 0.04–0.26 BPB. The exit — a margin/hinge loss with negatives on the scores (Weston–Watkins, Norouzi hashing), or a softmax teacher distilled into an integer read — was written down (harness H-C; D8 Rung 0.5) and never run.
2. **Given addresses always worked.** Prime gcd sieve, turn memory, pair rows, object stores, Clifford store, probe cells, reader A. They are honest, cheap, and are the real "prime router" contribution: divisibility as exact membership, prime products as collision-free keys. They cannot supply paraphrase (Prop 2.2) and they let headline metrics pass while the model learned nothing (Rung 1, M2 512/512).
3. **The missing capability was named early and attacked late.** MQAR (Aug–Oct) was the instrument for choosing a value by query; it was dropped (D28) before claude-326 (8 Nov) diagnosed the first-reply-token choice. Then six weeks of recipe knobs and micro-diagnostics hit the same wall.
4. **Keys must be normalised and composed over the question.** Copy heads keyed on the current token cannot choose; unnormalised dot keys carry a norm prior that chose "home" for the model (claude-480).
5. **The one recurrent memory with a real update rule (R4 hmem) is a short gated linear cache, mislabelled a delta rule**: rank ≤8 per head, half-life ≤88 tokens, never ablated or recall-tested.
6. **Keep:** #1017 as teacher; the 600-cell q/k snap (untested bridge from S³ to integer attention); exact prime-addressed stores as tools; READ-MATH as theory; Tsallis-16 named honestly as a softmax approximant.

## 9. Coverage

- Stage 1: all 20 files scanned by script (533 MECH headers; 149 keyword hits). Read in full: ~75 entries listed in §2, plus KB §A.5–A.11 and uor-r4-loop §§2,6. Hits judged out of theme (κ addressing of artifacts, MoE routing, FBS spec text, process): not merged.
- Stage 2: s2-oct-nov.md (V0–V2 summary), sessions 014aP9Y7y (V-roadmap), 014aP9Y7ax, 014aP9YAos (Tsallis kernel) — read the relevant lines only; other period files not read for this theme.
- Checkouts opened: R4 model.rs (1000–1110, 1730–1800), lib.rs (494–506); uor-r4 butterfly_kvread.rs (160–200), hopf-train model.rs (50–62), READ-MATH.md (§§0–3, 5 in full), TRUNK-SPEC.md, ARCHITECTURE-GAP-ANALYSIS.md:46, exact-memory.md (grep), 13 loop REPORTs (326, 386, 466, 469–484, 488), d20-run-report.md, #1014 raw JSON. Not opened: doc 12/12b originals (relied on KB summary), labs `A/starling-*`, `A/read-binding*`, R4L NCQ REPORTs, lexlean-r4 Lean sources.

## 10. Open questions for Casey

1. Was the softmax ban (D23) meant to cover training-time teachers and losses, or only serving? Every learned read that worked needed one.
2. Was the 600-cell snap of #1017's q/k (D8 Rung 0.5) ever run anywhere (Drive, wick)? It is the cleanest test of Hopf/S³ as an attention data structure.
3. For R4 hmem: is an 88-token half-life intended (short cache, with the Clifford store for long range), or should the longest head approach λ=255–256 with a true delta (projection) erase?
4. Should the hinge-trained sign-key harness (READ-MATH H-C) be the first R4 read experiment, with MQAR restored as the gate?
5. Is the Tsallis-16 Hopf-MoE attention considered "native" for the thesis, given it is a float softmax approximant at train time?
