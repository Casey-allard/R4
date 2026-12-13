# Stage 1 — uor-r4-core-docs

Group: uor-r4-core-docs. Repo: UOR-Foundation/uor-r4, working tree at commit 55cbc3b24 (13 Dec 2026, "studio: faster Butterfly V4 prompts…", #4642).
Status: complete for the stated emphasis; breadth gaps listed in §9.

## 1. Scope and method
- Slice: UOR-Foundation/uor-r4 root markdown, docs/ except docs/loop and docs/labs, plus rules/, formal/, formal-mathlib/, conformance/. Working tree at 55cbc3b24 (13 Dec 2026); history from the bare clone (`git log -p` on CHARTER.md, 18 commits 20 Oct → 7 Dec; log of formal/).
- Method: context-limited, so extraction rather than linear reading. Decision record read in full from the D-index and the D43+ table, with the original D0, D5, D11, D25, D29, D32, D37 and D41 text pulled from `archive/integration/DECISIONS-2026-10-19.md`. CHARTER §1–§4 read in full; every charter commit's +/− lines inspected. history.md, the mechanism board, POSTMORTEM-M2, TRUNK-SPEC §1–3, the JOURNAL summary sections, the geometry README, and the Hopf and E8/H4 chapters read nearly in full. Each full mechanism page: the "How it works" / "What has been tried" / "never tested" / "Code" sections extracted by script (/home/user/scripts/uor-r4-core-docs/sect.py). Lean counted by a comment-stripping script (lean_count.py).
- Everything not marked VERIFIED-CODE is a DOC-CLAIM quoted from these docs; the run records they cite live under docs/loop and docs/labs (other groups).

## 2. Narrative summary
uor-r4 is the fifth-generation repo of the programme and its documentation is unusually self-critical. The core docs record a June–December 2026 arc in eight phases (docs/research/history.md):
- **A (Jun–Aug), compile a teacher into tables.** R4G1 tables and certificates; the prime router was the first code. It ended because teacher-forced gains never became self-written text.
- **B (Aug–Sep), a learned geometric decoder.** Softmax attention was reproduced exactly in R4/Spin frames "but carried no meaning of its own".
- **C (Sep), a native Rust learner with exact prime-addressed memory.** Prose stayed at 0/5.
- **D (late Sep–Oct 11), a GPU-trained geometric stack served multiplier-free.** Its geometric arithmetic was 0.05% of the total. Table-replaced multiplies cost 4.3× the float parent's energy. The M2 reply score of 437/512 fell to 0/128 on fresh rows.
- **E (12–19 Oct), lawful operators.** Softmax, matmul and GEMM were banned in *training* as well as serving (D25/D29/D30/D32). Five discrete training efforts produced no KEEP. K16's best top-1 was 463 against a unigram's 1,226.
- **F–G (late Oct), M1 closes.** Training in the model's own space, exact memory, and D80/D81 integer multiply/divide (serving went from 270 to 4,829 tok/s) led to a discrete integer model passing all six bars on 30 Oct (D83). It is a next-token result: 62.5% of the held-out reference replies are verbatim TRAIN replies.
- **H (Nov), conversation recall and one native state.** Recall of told facts came from an exact table, not the vectors. D85 then mandated one integer train/serve state. Meanwhile a matched-transformer benchmark showed the geometric stack 0.292 bits behind, and a dense ternary backend reached 5.4984 bits but was "not usable".
- **Late Nov–Dec, M2 stalls.** Butterfly V4 recalled 0/256 told facts, Gate 0 failed, the reader line was dropped (D92/D93) and the D94 freeze followed. The Studio shipped an integer-quantized Qwen3 under a temporary exemption (D90/D91).
- **6–7 Dec, the turn.** TRUNK-SPEC concluded "every address the model had to learn failed; every address that was given worked" and re-specified the trunk as a small geometric core plus computed-address row memory, which is in effect count tables. On 7 Dec D97 let training use float, GEMM and softmax cross-entropy again (BitNet / MatMul-free LM style), keeping integer ternary serving. The owner's words: "I feel like this is giving up, but sure yes lets do it."

The charter (adopted 19 Oct, D42) is the normative spine. Its mission names prime addresses, zeta phases, E8/H4/icosian rotations and SpiralCore/FBS routing, and sets tokens/s as the lead metric. In the shipped M1 model, though, the geometry is narrow:
- a 16-root orbit of E8 under a 64-element signed-permutation group;
- quaternion/Hamilton gates;
- a prime-zeta *constructor* for starting addresses that lost to random nulls.

Hopf observation is float-backed telemetry, never tested on language. Spherical harmonics have no implementation; the owner called them "the big Lie group win" (29 Sep) and the 16 Nov PI review deferred l≥2. The formal proofs (26 + 8 Lean theorems, 0 sorry) cover Hamming/sparsemax/Chernoff read mathematics only, nothing geometric. R4's role as a "prime router" survives in these docs as prime-product addresses with gcd admission and as the content-addressed object store, not as a routing substrate for compute.

## 3. Mechanism entries

Convention: "docs" paths are uor-r4@55cbc3b24. Code paths are as cited by the docs (not opened by this agent unless marked VERIFIED-CODE). Evidence is DOC-CLAIM unless stated: the docs quote recorded runs (`docs/loop/tasks/*/REPORT.md`, `docs/labs/*`, `archive/labs/*`) that other Stage 1 groups own. Status words are the board's (ACTIVE / READY / PARKED; board snapshot 31 Oct with 14 Nov additions, `docs/mechanisms/README.md`).

### MECH-core-01: R4G1 graph compiler (teacher-compiled tables)
- Aliases: Hologram / R⁴ Holographic Graph Compiler; Phase A; eras 01–10; `uor-r4-graph-*` crates.
- What it is: offline, a teacher transformer (SmolLM2/GPT-2) is run over a corpus; its next-token preferences are packed into a content-addressed R4G1 file: records keyed by hashed n-gram/prefix context codes, an entropy-gain region cover, pre-rounded integer score tables per region (Q8.8 `i16` internally, Q16.16 `i32` on the wire), region predicates as 64-bit XOR+POPCOUNT bitmasks, certificates vs the teacher. Online: hash context → exact record → integer argmax with adds/compares only. Monograph adds a 9-edge typed graph algebra, IB objective $J=I(Z;X)-\beta I(Z;Y_{fut})$, counterfactual probes, bounded planner.
- Problem: run an LM with no float/multiply on CPU.
- Where: docs/mechanisms/r4g1-graph.md; docs/hologram_r4_formal_monograph.md (v1.0.0, 2026-07-24); docs/transformerless/R4G1.md; ADR 0001 (Accepted).
- Evidence: 16-fix plan began at 0.3% vs 31.7% baseline (#65); truth baseline 29.52% vs 28.12% (#821); 26–27% broad-text ceiling "came from the teacher, not the store" (#437); abstention, coherent free text and planning "all ended as LIMIT" (history.md Phase A).
- Baseline: SmolLM2-360M teacher (#509).
- Status: PARKED (crates repaired by D42, mechanism parked).
- Dates: Jun 10 → Aug 26 2026.
- Why dropped: "Gains measured with the teacher's text supplied never became coherent text the model wrote itself" (history.md); needs a banned transformer teacher (board).
- Feeds: MECH-core-06 (integer serving lineage), Furey-algebra code "never wired into inference" (#103/#249).
- What went wrong: teacher-forced metrics ≠ free generation; a metric reading zero hid a real loss (#102); tokenizer indexing bug (#201); corpus-ordering bug caused garbage output (#755).
- Open: the monograph's "Guarantees" are Rust executable checks (`uor-r4-proof-model`), not formal proofs; none are in formal/ (see §3.x formal note).

### MECH-core-02: Prime router (sparse prime vectors)
- What: router over sparse 512-dimension prime vectors plus hypervector algebra (#1, #9), folded into the graph-compiler plan (#10).
- Where: history.md era 01; archive/prime_router_geometric_context_evidence.md (cited).
- Evidence: angular routing and decodability only, "not reproduced under today's gates" (hopf-observation.md, 28 Jul row).
- Status: superseded (by MECH-core-01), ancestor of MECH-core-08/22. Dates: to 21 Jul 2026.
- Note: this is the only place in this slice where "prime router" is the model's name; later "prime routing" survives as prime addresses (codebook, gcd sieve), not as a router of compute.

### MECH-core-03: Integer store and E8 codebooks (Phase A substrate)
- What: shift-and-add assignment of integer score stores; E8 lattice codebooks vs sign codes at equal bits; phase-clock addressing; zeta-grid storage.
- Evidence: shift-and-add gave "smaller, more accurate stores with zero multiplies" (#243); phase-clock addressing negative (#392); E8 codebooks beat sign codes at equal bits (#395); "a zeta-grid headline was a storage artifact" (#440). Later (26 Sep) E8 block codes recalled 100% at 512 pairs and 25.8% vs 21.9% sign bits at 8 bits but "in a language model, E8 trained worse than sign bits"; fixed E8/H4 codebooks lost to k-means (#1456).
- Status: superseded. Dates: 27 Jul–6 Aug (+ Sept rechecks).
- What went wrong: geometric codebooks win on retrieval/storage at equal bits but lose to learned (k-means/learned keys) codebooks once trained in an LM — a recurring pattern (see MECH-core-21).

### MECH-core-04: Native geometric engine (Rust native learner, version memory)
- Aliases: model v0, "native-geometric", held native learner (M2 older learner).
- What: from-scratch Rust model; every token a full prime address, ordered two-prime keys, 8 fixed zeta-zero phase channels (16-bit turns), window folded into exact H4 coordinates in ℤ[φ] ($(a+b\varphi)(c+d\varphi)=(ac+bd)+(ad+bc+bd)\varphi$), typed Stop/Copy/Add selection, conditional score tables + 7 gated feature groups, version chains (first/latest value).
- Where: docs/mechanisms/native-geometric.md; ADR 0006 (four-fact workbench service).
- Evidence: 663-answer regression set (#1140); fabricated scorecards withdrawn (#1198); recurrent learner 2.110 NLL vs 2.085 ordinary model vs 1.574 transformer (#1389); prose 0/5 (#1398); M2 replies 8→437/512 on dev then **0/128 on a fresh draw** (#2162/#2164).
- Status: PARKED. Dates: 3 Sep → 10 Oct 2026.
- Why dropped: "No prose. 437/512 fell to 0/128 on fresh rows" (board); later bans made its losses non-compliant.
- What went wrong: development-panel fitting (dev panel = TRAIN generator); answered "authored questions only".

### MECH-core-05: Geometric stack (layered quaternion-recurrence LM)
- What: 7M–214M-parameter residual stack, pattern e.g. `rrarra` (r = quaternion recurrence, a = read/attention), RMS norm, FF block; recurrence $h_t=\lambda_t(u_t\otimes h_{t-1})+\sqrt{1-\lambda_t^2}\,c_t$, $u_t$ unit quaternion from input, $\lambda_t$ gated decay (timescales 2–~1,000), $c_t$ width-4 causal conv.
- Where: docs/mechanisms/geometric-stack.md; crates/uor-r4-training/src/geometric_stack.rs.
- Evidence: parity with a transformer control (#1437); rotation-frame softmax attention matched donor logits to 1.05e-5 "but carried no meaning of its own" (#1002); multiplier-free bit-exact chat serving 0.93277 BPB @64 windows vs float 0.877 @512 (not comparable) (#1893/#1899); trained form "served 1.20 to 1.24 BPB against a 0.90 bar"; geometric ops were **0.05%** of the stack's arithmetic (#2186); integer serving of a dense model with table-replaced multiplies cost **4.3× more energy** than its float parent (#1449); readout took 99.97% of per-token compute (#1287).
- Status: PARKED ("Rebuild from lawful parts (D37)"). Dates: late Sep → mid Oct 2026.
- What went wrong: it was a transformer-like dense model with geometric decoration (0.05% geometric arithmetic) and used softmax + matmul, so the 12–13 Oct bans made it unlawful; table-replacing multiplies made serving slower and costlier, the opposite of the goal (inferred from #1449 + D80 reversal).

### MECH-core-06: D11 integer serving (UORLUT01 / lut-stack)
- What: exported container `UORLUT01`; dense/FBS schemas store 4-bit codes in groups of 32 with a 1-byte scale (4-bit mantissa, 4-bit exponent); each projection $y_i=\sum_j s_g q_{ij}x_j$ evaluated by building per-activation 16-entry tables $T_j[q]=q x_j$ (additions only) and reading $T_j[q_{ij}]$; runtime×runtime products by quarter-square/digit tables until D80 (then hardware multiply), restoring long division for RMS norm until D81; integer sqrt; M1's `lut-discrete-trunk/1` has zero 4-bit matrix sections (named integer tables only). Zero-float/zero-multiply audits.
- Where: docs/mechanisms/lut-serving.md; docs/geometry/README.md "Serving without multiplication" (worked example $37\times43$ via digit table); crates/uor-r4-integer/src/stack/kernels.rs.
- Evidence: served token **270 → 4,829 tok/s** once D80/D81 allowed integer mul/div (claude-177); M1 artifacts Apple M1 decode 11,026/10,573 tok/s (D83); Stage T export gap 0 (antigravity-96, 26 Oct); FBS float trunk export gap inside the bar at DEV under `lut-stack/5` (claude-182).
- Status: ACTIVE (D72 READY→ACTIVE again once a lawful model was exported).
- Why kept/changed: D80 "the integer serving for determinism that gets us out of matmul is a worthy goal"; the multiplier-free variant of D11 was reversed because table products were slow.
- What went wrong: R2 (no multiply instruction) cost ~18× decode speed for no compliance benefit (integer products are exact) — a rule optimizing a proxy (opcode) instead of the goal (tokens/s) (inferred from the 270→4,829 figure and the owner's goal statement).

### MECH-core-07: Discrete geometric learning (counterfactual exact-move optimizer)
- What: shared integer codebook: $V=4096$ tokens × $B=4$ blocks of 8 integers, each block one of 16 roots of a single E8 orbit (signed perms of $(2,2,0^6)$); per routing stage one of 64 signed-axis rotations (SpiralCore group, Cl(0,6)); ternary gates. Loss = integer rank-margin hinge $\ell=(8T+wA)/(8w)$, $w=8B=32$. Learning step: for a coordinate $\theta$, evaluate every legal replacement (16-lane counterfactual) on a fixed batch, accept only if integer loss strictly drops. No gradients, no float.
- Where: docs/mechanisms/discrete-learning.md; crates/uor-r4-discrete/src/discrete.cu, device.rs, training.rs.
- Evidence: pilot top-8 hits 173 → 1,169 while aggregate loss rose (#2449/#2454); K16 runs: best top-1 65 and 463 of 14,287 rows vs unigram 1,226 (no KEEP); five discrete training efforts after 13 Oct (A2 pilot, Dose 1, rows Dose 2, K16, A8) produced no KEEP; then Stage T + the 19-table trunk produced the M1 model passing all six bars (D83).
- Baseline: unigram 1,226/14,287, T2 successor table 6,300/14,287.
- Status: ACTIVE (M1 complete 30 Oct 2026).
- Depends: MECH-core-08…15. Feeds M1.
- What went wrong: route-frame/gate learning never moved in the pilot ("only vector blocks 0 to 1,639 moved"); admission bottleneck (MECH-core-10); M1 itself is a next-token result with 62.5% of p-f reference replies verbatim TRAIN replies (D83 limitation).

### MECH-core-08: Prime-zeta codebook (fixed starting addresses)
- What: token id $i$ → prime $p_{i+1}$ ($p_{4096}=38873$); 512 zeta-zero ordinates $\gamma_k$; phases $\theta_k(p)=\gamma_k\ln p \bmod 2\pi$, phasor $z_k=e^{i\theta_k}$; 4 channels per 8-D block → $\mathbb C^4$ → two $\mathbb C^2\to\mathbb R^4$ spinor pairs (`PhaseQ29`, `UnitS3Q30`) → embedded in 4 orthogonal root planes of the 16-root E8 orbit; pick the root with largest exact integer inner product; writer cell = (root of block 0, root of last block), 16×16=256 cells; quota pass 16 tokens/cell; uniqueness pass so all 4,096 vectors differ. Float allowed by the §3.8 zeta exception.
- Where: docs/mechanisms/prime-zeta-codebook.md; docs/geometry/primes-and-zeta.md; crates/uor-r4-discrete/src/prime_zeta.rs; ADR 0003.
- Evidence: construction qualified (#2473); 25 Oct zero-update comparison a **configuration loss**: P8 lost to Q0, Q1, R0, R1, tied Q2, won only R2; P8 admitted 127/3,847 vs 178–188 for the strongest nulls.
- Status: ACTIVE (as constructor). 
- What went wrong: "Primes are assigned by token id, which is arbitrary, so the phases encode identity and not meaning. No test checks whether phase-near words behave alike" (page's own never-tested list). Random/null codebooks did as well or better.

### MECH-core-09: Address cells (A8 placement)
- What: host-side greedy placement of each token in a cell $c$ minimizing $\sum_{s\ \mathrm{placed}}\mathrm{count}(s\to t)\,L_1(\mathrm{cell}(s),c)$ under a 16-per-cell quota, from TRAIN bigrams; shuffled-predecessor control S8.
- Where: docs/mechanisms/address-cells.md; crates/uor-r4-discrete/src/address_cells.rs.
- Evidence: starting admission 127 → 1,351; A8 full dose reached Q1 4,292/14,287, 1,106/3,847, 871/14,287 before a diagnostic stop; Stage T reached 5,009.
- Status: ACTIVE. What went wrong: no isolated ablation inside M1 ("M1 is a whole-model result, not an A8 ablation"). Note: placement by bigram co-occurrence is a count-table statistic injected into the geometry — the geometry's role is a quota'd grid.

### MECH-core-10: Admission (shared writer, product-address output head)
- What: cell $c(t)=(\rho_{first}(t),\rho_{last}(t))$; address distance from read vector $q$ = L1 of first block to cell's first root + last block to last root; admit $K$ nearest occupied cells ($K=8$, ≤16); rank tokens inside by total L1; ties to lowest id. Proof: top-1 ≤ top-8 ≤ $N_{adm}$.
- Where: docs/mechanisms/admission.md; discrete.cu `address_distance` etc.
- Evidence: rung 0's top-1 bar 1,941 was "arithmetically unreachable" because only 1,920 targets were admitted; one run fell 5,680 → 1,920 admitted rows; FBS native-writer admission failed (board).
- Status: ACTIVE. What went wrong: the softmax-replacement head structurally caps recall; learning reshuffled cells and lost admission. "No run has had admission intact and then succeeded or failed at ranking."

### MECH-core-11: Rank-margin hinge (cross-entropy replacement)
- What: float form $L=\frac1k\sum_{j\in\mathcal R_k}\max(0,1-z_t+z_j)$ (never trained); integer form $T=\max(0,w+d(\text{target})-d(\text{best rival}))$, $A=\max(0,8+\mathrm{addr}(\text{target})-\mathrm{addr}(\text{best rival cell}))$, numerator $8T+wA$ (objective A); objective R $=\max(0,r-K)$ with $r$ the cell rank.
- Where: docs/mechanisms/rank-margin.md; crates/uor-r4-discrete/src/objective.rs.
- Evidence: K16-R collapsed cell occupancy (K16 outcome). Status: ACTIVE. Superseded in training by softmax CE as allowed by D97 (inferred: D97 explicitly permits "softmax cross-entropy included").
- What went wrong: no likelihood → no BPB; "BPB returns later" (D42 Q6); M4's 0.90 BPB bar has no lawful likelihood to measure (m4-lawful-likelihood-bpb item).

### MECH-core-12: Route read
- What: per 8-D block, query $q\in\mathbb Z^8$; ternary BinderPlan tree over context (cap 243 = 3⁵); at level ℓ a learned $a_\ell\in G$ (64 signed perms) picks port $c_\ell=\arg\min_p(\lVert a_\ell q-r_p\rVert_1,\mathrm{Ham}(a_\ell q,r_p),p)$; transport composes BFS-precomputed root-to-root actions $T_\ell=\mathrm{BFS}[\rho_{\ell-1}\to\rho_\ell]\circ T_{\ell-1}$.
- Where: docs/mechanisms/route-read.md; discrete.cu `route_vector` (l.41–79).
- Evidence: 20 proposals in 16,404 updates (attention-state 2026-10-18); M1 uses Flock + orbit-root pointer instead. Status: ACTIVE. Never tested: read-off ablation.

### MECH-core-13: Flock read (600-cell origin)
- What: float era: tokens on the 120 vertices of the 600-cell, query reads its vertex + 12 neighbours, keeps nearest 7, icosian transport. Integer form: same ternary tree; rank eligible nodes by $(d_{L1}(f_n,f_q),d_H,-\mathrm{last}(n),n)$, keep $K\le8$, transport $c_n=\mathrm{BFS}[f_n\to f_q](p_n)$, sum, snap, ternary per-level gate.
- Where: docs/mechanisms/flock-read.md; discrete.cu `flock_vector` (l.125–269).
- Evidence: 6 controls, 25/25 combined; "its own value was never isolated"; FBS Flock-g selects the right fact 494–504/512 but answer accuracy 0.023 vs 0.90 bar (claude-380). Status: ACTIVE.
- What went wrong: selection works, emission does not (read→answer gap; recurs as TRUNK-SPEC E4).

### MECH-core-14: Relation read (graph reranker)
- What: Flock + reranker over 5 link types (parent-child, sibling, sequential successor, same token, same frame); $r_i^{(t)}=r_i^{(t-1)}+\sum_e g[e,\ell(i)]\sum_{j\in N_e(i)}s_j^{(t-1)}$, $m_i=8-d_{L1}\in\{0,4,8\}$, 25 trit dials.
- Evidence: 9/9 controls; Stage T `T16_rel` 4,096 batches and 425 relation moves; `relation_off` dropped admission/top-1. Status: ACTIVE. Never tested: full-dose paired arm with admission intact.

### MECH-core-15: SpiralCore / FBS routes and projection
- What: FBS = Fractal Block Structure tree: 8-D integer atoms in ordered base-3 binders (≤6,560 atoms, 16 frontier roots, 8 stages). SpiralCore (external exact-geometry source, v69 reviewed 9 Oct, 1,025,707 bytes): octonion left actions give 15 generators $B$, signed coordinate permutations of $\mathbb R^8$ with $B^2=-I$ (so $B^3=B^{-1}$, exact inverse = reversed history with each step cubed), acting on the 16 roots of one E8 anchor orbit through 64 signed operator states; BFS gives root-to-root histories. Each output block picks one stored block and moves it along exact E8 steps; transport also carries position (no RoPE).
- Where: docs/mechanisms/spiralcore-fbs.md; docs/geometry/spiralcore.md; D32 ("spiralcore preserves the e8 geometry through transport").
- Evidence: 26 Oct trained-query arms "moved by up to 2,212 top-1 rows between two byte-identical builds" (nondeterminism). Status: ACTIVE (moved from READY 29 Oct as FBS trunk backbone).
- Geometry chain (docs/geometry/README.md): six-prime registry {5,7,11,13,17,19} → 15 semiprimes → 15 edges of K6 → 15 half-turn axes of the icosahedral group (labelling **chosen**: 720 labellings, 12 inequivalent) → Cl(0,6) bivectors → octonions → quaternions → 2I → E8 (2I ∪ φ·2I) → Hopf S²; 29 finite checks in verify_connections.py. Caution recorded: "Half-turns do not compose like bivectors" — the prime↔half-turn match is a correspondence of sets, not products.

### MECH-core-16: Hamilton gate (G2)
- What: blocks of 4: $r=\sqrt{|g|^2+10^{-12}}$, $q=g/r$, out $=q\otimes u$ (Hamilton product); $|out|=|u|$ (gate sets direction only); exact backward $\partial u=\bar q\otimes d$, $\partial q=d\otimes\bar u$, $\partial g=(\partial q-q(q\cdot\partial q))/r$. Replaces sigmoid/SwiGLU gating. Discrete form `DiscreteHamiltonGateV1` in M1.
- Status: ACTIVE (FBS trunk FF block, export gap inside bar under lut-stack/5). Open: identity-initialized icosian start never tested at length.

### MECH-core-17: Recurrence gates (squash-free recurrence)
- What: $h_t=\lambda_t u_t\otimes h_{t-1}+\kappa_t b_t$; opening $s_t=\mathrm{clamp}(g_t+d,0,1)$; index $i=\min(\lfloor16s_t\rfloor,15)$; $\lambda=2^{-(i+1)}$, $\kappa=\sqrt{1-\lambda^2}$ from 16-entry tables (on the unit circle to 6e-8).
- Evidence: table error ≤5.5e-8, 18 CUDA controls; 1,024-step six-recurrence fit on RTX 5090 with mixed transport/export-gap outcomes; earlier: distant context worth +1.02 top-1 points over 21.62% base, shipped fold kept 16% of it (#424). Status: READY. Never tested: hard-forward discrete snapping (QAT) during training.

### MECH-core-18: Hopf observation (kept fibre / sector routing)
- What: $h(q)=(2(ac+bd),2(bc-ad),a^2+b^2-c^2-d^2)=(2\mathrm{Re}(z_1\bar z_2),2\mathrm{Im}(z_1\bar z_2),|z_1|^2-|z_2|^2)$; common phase invariance ⇒ fibre lost; kept fibre = accumulate wrapped fibre phase + Fubini–Study distance (`SpinTorsionState{s3,fiber,torsion}`); sector routing bins three coordinates 8×8×8=512. The 120 icosians map to one 30-point orbit of S², fibres of size 4.
- Where: docs/mechanisms/hopf-observation.md, docs/geometry/hopf-observation.md; crates/uor-r4-core/src/prime_route_attention.rs, native_geometric/hopf_metric.rs.
- Evidence: sector routing used **7 of 512 sectors** (1.4%), ≤64 reachable with non-negative inputs (31 Jul, #303); Lorentz/hyperbolic keys 77.5% vs 0.4% dot on code hierarchies (positive), 0.018 nats (below 0.03 bar), −0.0001 in the 7M stack.
- Status: kept-fibre READY (telemetry only, "Its language test was never run"); sector routing PARKED (D72).
- Critical: "The Hopf map runs in integers — no: the float-backed helpers decode to f64" (geometry/hopf-observation.md); "Hopf fibre tracking is not wired into the current discrete M1 read." The archived programme (archive/geometric_intelligence_programme-2026-10-20.md §6) made R4/S³ compute + Hopf S² observation + retained S¹ fibre an architecture invariant ("Projection is not deletion").
- What went wrong: the flagship geometric idea of the vision was never tested as a language feature in its fibre-kept form; the only test was a degenerate binning.

### MECH-core-19: Spin-native weights / icosian snap (QAT-like weight quantization)
- What: each 4×4 weight block = one quaternion acting as $L(a,b,c,d)$ (4× fewer weights, same 16 MACs per block — "saves weights, not arithmetic"; width 256: 5,537,792 MACs/token, same as dense); snap $m\cdot2^e(g_1+\tfrac14g_2)$ with $g_1,g_2\in 2I$ (120 icosians), 2-bit mantissa → ~19–20 bits/block vs 128.
- Evidence: single-icosian snap post-training +0.141 BPB, trained-in (QAT) +0.103 to +0.140 (negative); two-icosian + 2-bit scale matched dense (+0.0012); 1.5148 BPB level with dense "but only through matmul"; surrounding model used softmax.
- Status: READY (D74). Never built: table-lookup product kernel; no tok/s or energy measured.
- Relevance to QAT thesis: this is the only icosian QAT in this slice; single-element S³ snapping lost 0.10–0.14 BPB; a 2-term icosian expansion recovered dense quality at ~5× compression.

### MECH-core-20: Ternary/XOR and the Hamming read
- What: $w\in\{-1,0,1\}^n$ as bit planes $P,N$ ($P\wedge N=0$); exact $\sum_iw_ix_i=\mathrm{popcount}(P\wedge x)-\mathrm{popcount}(N\wedge x)$ for binary $x$ (bit-plane shifts for multi-bit); "XOR is not the ternary dot product" (Hamming $=|a|+|b|-2|a\wedge b|$). Hamming read on the FBS trunk: popcount codes keyed on previous token with copy-latest/ask/place/copy-longest heads.
- Evidence: export lost 7.416 vs 7.171 bits; Hamming read recall 0.98–0.99 in its probe (claude-150); "No kernel and no code exists" for bit-sliced popcount contraction; every ternary use was a post-hoc snap, never trained from step 0 (page, written before D97).
- Status: READY (D74); after D97 a served ternary layer run as XOR/popcount "is not a matmul" — the backend ternary core (MECH-core-33) is the live descendant.

### MECH-core-21: E8 orbit memory (MLP replacement)
- What: query split into two 8-D halves, each decoded to nearest E8 root in O(8) (checked vs full scan on 20,000 queries); Cl(0,6) splits 240 roots into 15 orbits of 16; two halves address 240×240 = 57,600 slots; top-$k$ ($k=8$) read weighted $w_r=R[h][r]\sigma(\beta s+\gamma)$.
- Evidence: half-MLP form +0.033 BPB (within bar), learned keys beat E8 by 0.023; gate is a sigmoid. E8 address memory on FBS trunk (Nov): 188→218, 225→254 exact replies of 1,108, "half a reply under its bar".
- Status: PARKED. What went wrong: learned keys beat fixed E8 keys again (cf. MECH-core-03).

### MECH-core-22: Exact memory (prime sieve, gcd admission, turn memory)
- What: clause address $A_c=\prod_{p\in S_c}p$ over content primes (+ ordered n-lets); admit iff $\gcd(q,A_c)>1$ via sorted merge of factor lists; rank by shared primes, recency, ordered-pair match; versioned values. FBS form: exact turn memory keyed on exact first token ids (`--turn-memory 8`).
- Evidence: exact log + prime sieve did the retrieval (#1559/#1607); trained forms 19/40 vs 27/40 bar or used softmax; object-store oracle true address 40/40 current, 20/20 previous, 20/20 abstention vs no-memory 0/80, sieve 20/80 (sieve formed the right query on 60/80 but recovered 20); Stage-0 free-running exact-hint recovery **0/40**; V0: turn memory supplies the facts (377–441 vs 171–211 of 2,218 without).
- Status: PARKED (trained forms); oracle positive. What went wrong: "learned address formation is not built" — exact memory works only when the address is given (the same finding as TRUNK-SPEC E3).

### MECH-core-23: Pointer key — softmax copy mixture $p(v)=(1-g)\mathrm{softmax}(z)_v+g\sum_{j:x_j=v}a_j$ with prime gcd/n-let source admission. Evidence: hit 0.377→0.545, memory missed bar; learned pointer copied the most recent value (#1558); "pointer used softmax and could not be served" (#2072). PARKED.

### MECH-core-24: Read binding — auxiliary loss $-\log(\max_h m^{(h)}_{bound}+10^{-6})$ on teacher-marked bound vs competing positions. Evidence: wrong-value errors 47→30 of 120 over 3 seeds, on a softmax read; KEEP (#2190). PARKED (port to Flock/Relation never done).

### MECH-core-25: Carrier credit — cost-to-go REINFORCE-style credit $\hat g_t^{(i)}=(G_t^{(i)}-\bar G_t^{(-i)})s_t^{(i)}$ over 4 sampled hard trajectories (Sept); unified geometric credit (Oct). Evidence: three fixed arms fell 437/512 → 0/512; sampled step uses softmax. PARKED.

### MECH-core-26: Legal construction (protected integer-lattice updates)
- What: 1,920 coefficients served as $q/4$, $q\in\{-7..7\}$ (15 legal values); a change $\delta$ commits only if pooled loss strictly drops, 17 reference cases + 380 winners still win, and $J\delta\ge-10^{-10}\lVert\delta\rVert$.
- Evidence: exact solve satisfies all 380 guards within 0.00685092 (0.03259%) of optimal (D78); 16 sessions on the last 0.03%. PARKED.
- What went wrong: gradient came from a banned pooled-ranking loss; effort sunk into certifying optimality of one step of an obsolete learner (D78 reason).

### MECH-core-27: VSA (4,096-bit hypervectors) — XOR bind, cyclic-rotation order, majority bundle (≤64 terms), Hamming similarity in Q1.15; crosstalk SD ≈ $\sqrt{(k-1)/D}$. Evidence: −0.014 to −0.023 BPB on 2 seeds but on the banned CPU learner; attention in the VSA layer was inert (#1284). PARKED.

### MECH-core-28: Object store (D19 durable memory)
- What: `fold(bytes)` → 32-byte atoms → canonical ternary Merkle tree; record = scale byte + BLAKE2b-96 id; 45-byte leaf, 49-byte internal; dedup by hash; manifests and versions.
- Evidence: 384-item panel passes host controls; 77 tests + 5 session-codec tests. Status: READY (on-model M3 run needs a selected model). Links to UOR content addressing (MECH-core-01 "kappa", archived programme §1 "Data is location").

### MECH-core-29: Tokenizer — byte-level BPE, ids 0–2 specials, 3–258 bytes, 3,837 merges = 4,096; deterministic tie-break; 16,384 trainer exists as tooling only. ACTIVE. Never tested: matched 4,096 vs 16,384.

### MECH-core-30: FBS float trunk with export gap (in-space trunk, Phase F) and point key
- What: float-trained trunk in its own space: shared 4,096×256 table, SpiralCore/FBS routes + Hamilton gate + quaternion recurrence, retention rates, four Hamming reads, exact turn memory, whole-table nearest readout trained by the cell objective; exported via deterministic backward + unsnapped `lut-stack/5`.
- Evidence: ~60% next word held-out, reply openings 220/1,226 (27 Oct); diagnosis "storage missing" → pivot to route + exact memory: 598.7/598.3 of 1,226 openings (claude-161); human text 331,698/342,250 vs T2 256,660 of 1,460,697 (claude-301); told-value recall 314/320/325 of 578 (claude-358); point key +41/+40/+42 templates "while recalling TRAIN replies rather than generalizing" (claude-220).
- Status: one path of two (board); superseded as default by D85.
- What went wrong: "its facts come from an exact table" (history Phase H); the vectors alone carry little (V0).

### MECH-core-31: Native Q31 state contract (D85 one-state)
- What: one declared integer/fixed-point state (Q31 vectors) for addresses, carry, routes, memory, gradients, optimizer; same typed operators train/serve; bit-identical CPU/CUDA replay.
- Evidence: 64 trained CUDA steps, CPU and CUDA equal after every step, replays in the integer crate (codex-5). "BUILT; no language claim" (JOURNAL). Status: allowed default; D97 adds a second path.
- What went wrong (inferred): imposed an integer optimizer before any lawful model learned language; NCQ later found integer AdamW "moves weights, 0/72 loss changes" (POSTMORTEM-M2 §1.6).

### MECH-core-32: Matched geometric stack vs matched transformer (Nov benchmark line)
- What: geometric stack isolated against a transformer at equal core size/tokens/steps: causal dyadic (Walsh) mixing, Cayley–Dickson transport, aligned (Voronoi) objective, two-term objective, probe addressing (served readout), cosine LR.
- Evidence (JOURNAL top list, BLOCKERS-2026-11-27): Walsh −0.170 bits, recall ×1.9, top-1 +56% at 1.7× step; Cayley–Dickson +0.2 bits (negative); probe addressing served top-1 6.0→17.2% vs dense 18.1%; cosine 4.7028±0.026 vs linear 4.7577±0.055; **matched transformer 4.4106±0.018 vs geometric 4.7028: 0.292 bits, 1.23× top-1 behind**; arc "1.71 bits behind → 0.292".
- Status: MEASURED, stopped at 12,288 steps. Contradiction: CHARTER §3.10/D28 forbids transformer comparisons until the native system works end to end; this line ran one anyway (flag for Casey).

### MECH-core-33: Backend ternary core (current product line, late Nov)
- What: 44.2M-parameter dense ternary MLP core (37.9M ternary; width 768, FF 4,096; popcount forward), 256 rivals, int8 dot readout with per-row scales, on a 941M-token reasoning corpus (433,402 rows, D87 DeepSeek donor).
- Evidence: 5.4984 bits vs sheet core 5.6238 at 12,288 steps; top-1 349/2,033 vs 330; bits rise after ~4,096 steps under both cores while top-1 improves ("head sharpens while the tail spreads").
- Status: CURRENT, "not usable"; no integer serving path for the ternary core yet. Note: a dense ternary MLP was against D25/D74's caveat until D97 (7 Dec) — inferred contradiction in timing.

### MECH-core-34: Butterfly V4 trunk (UORBFY04) + Path A attention + NCQ-001S audits
- What: V4 layer = lifting-Givens butterflies, 8-tap shift-mix, selective S³ rotor carry, bilinear ReGLU, integer RMSNorm (TRUNK-SPEC §2.1); Path A adds integer sparsemax attention (claude-485, Stage 1 #4477; Stage 2 D87 pretrain #4486). NCQ-001S (Codex) audits one frozen checkpoint `672d5f37…`.
- Evidence: Studio parity 128/128 with uor-chat; **0/256 told facts** (card butterfly-v4); attention halves decode 903 vs 1,878 tok/s; serve ~74% butterflies, 4.6% KV read; NCQ: info present at actor-end frames, absent at read position (S28); WQ/WK gradients starved by sparsemax support barrier, zero on 22,528 coordinates (S35/38/45/46); first-fact copy bias (S55/58/59); credit that moves 11,473 coordinates leaves language unchanged (AR-014); ~33 stacked unmerged PRs.
- Status: V4 core kept as TRUNK-SPEC compute core; all-position sparsemax attention excluded.

### MECH-core-35: D94 in-context associative (KV) read and Gate 0
- What: dynamic in-context read added to UORBFY04, bounded integer dot products allowed by D94; Gate 0 = 10-pair overfit + fact-switch on Wick, no-KV ablation, exchanged-answer control, bar 20/20 through natural EOS.
- Evidence: "Gate 0 and 0b failed" (TRUNK-SPEC §2, claude-457/458); exact look-back read lifts fed-answer top-1 367→451 ‰ but answers 0/256 (claude-454). Status: line stopped by its own rule.

### MECH-core-36: Computed-address row memory trunk (TRUNK-SPEC, 6 Dec)
- What: small geometric core (V4) + Q15 rows addressed by exact codes of the last 2/3/4 token ids (corpus rows), session rows (longest earlier match of 4/3/2 tokens + pointer, voting in the head through one gate), state rows addressed by sign bits of the rotor state; credit by rank-margin hinge on "pointed token = next token".
- Evidence: zero-layer model 0.031 behind the one-token table; six layers capture the second token (990‰ at 735M) and none of the third; zero-layer rows model 2,298,257 µBPB (0.094 below two-token, 0.076 behind three-token table); rows + copy votes 1,763,600 vs three-token table 2,222,007 (census, not a model); rows model answers 0/8 everyday prompts.
- Status: proposed/active (rung 1 not passed by its bar; coordinator opened rung 2 anyway "one minute after claude-528's KILL"). This is in effect an n-gram/count-table model with geometric core — the design concedes "every address the model had to learn failed; every address that was given worked".

### MECH-core-37: Studio Qwen3 integer runtime exemption (D90/D91)
- What: SHA-locked external `UORR4V13` pure-integer quantized Qwen3-0.6B, then 1.7B (`compute_float_ops == 0`, `dense_matmul_ops == 0`), `holo_geometric_runtime.rs` in `Casey-allard/lexlean-r4`, LoRA fine-tune over Foundry toolset, Studio-only (`web/studio/`).
- Evidence: 0.6B ledger $2.7427/$3.00. Status: live Studio product "until native UOR-R4 M4+ takes its place". Feeds: Lexlean-r4 group. Note the irony: the shipped chat model is a converted transformer (what D10/D11 forbade), integer-quantized.

### MECH-core-38: Donor corpus (distill-d1 / D87) — hard-target text distillation from gpt-oss-120b (D41) → gpt-oss-20b on Wick (D86) → DeepSeek V4.1 Flash with reasoning text, 1B kept tokens, API streaming (D87–D89). Data-tokenizer notebook: final-channel pre-fill 418.3 vs 241.9 kept tok/s (1.73×). Feeds MECH-core-33.

### MECH-core-39: The loop / harness governance (infrastructure)
- What: Loop-Kit-derived one-unit-per-session labs (Claude, Kimi PM, Codex, DeepSeek, Antigravity), PICKUP/ORDER/REPORT, cross-vendor or fresh-context adversarial review, merge queue, ratchets `uor-harness ratchet d23|d25`, rendered STATE/HANDOFF, roadmap items (156: 114 done, 11 held, 31 ready).
- Evidence: results share of weekly records 78% (wk of 5 Oct) → 11% (wk of 12 Oct); 12–18 Oct: 34 results vs 157 governance records; 70 PRs merged 23–24 Oct closing no issue (D65); POSTMORTEM-M2: "roughly half" of recent merges docs/harness. Status: live.

### MECH-core-40: Evaluation gates (M1 bars, count tables, rung ladder, panels)
- M1 bars (a)–(f) (CHARTER §4.8, D39/D42/D82): integer top-1 via D11 export beats unigram 1,226/14,287 and T2 6,300/14,287 on DEV, two seeds, target 6,324 = T2+24; Fresh V2 (band 82); held-out-phrasing p-f (band 81); exact 14,287-row export; tokens/s.
- Milestones M1–M8 (STATE.md): M1 complete; M2 in progress (headline "0 of target 256 (out of 512)"); M3 in progress; M4, M5, M6, M8 not started; M7 in progress. POSTMORTEM-M2: milestones.json headline (dev 512/512 "passed") vs BRIEF's blind 52/128 — "the machine-readable one is satisfied and means nothing".
- Rung ladder (OPERATING-MODEL v2, 6 Dec): 1 synthetic mechanism tests (copy, induction, MQAR, paraphrased-key recall at 64/512/4,096; ≥95%, ≤64 reads/token) — not passed; 2 beat count tables on text — opened by coordinator ruling, not passed; 3 coherent answers — 0/8; 4 told-fact recall, blind 52/128 — last 21/128; 5 scale.
- Count-model benchmark: order-10 reference 1.418136 bits/byte overall, 1.743746 novel on sealed D87; pass = ≤80% (1.134508 / 1.394996), never run.

### MECH-core-41: Position holonomy / icosian holonomy lanes — lane state $h_t=u_th_{t-1}$ in 2I via one 120×120 table read; rank earlier position by shell index (0–8) of $h_j^{-1}h_t$ (pre-registered E1, off path). Discrete counterpart `PositionHolonomyV1` (#2843): $F_{p,b}=\mathrm{COMPOSE}[u_{p,b}\cdot64+F_{p-1,b}]$ in the 64-element Cl(0,6) group, relative holonomy $H_{t\leftarrow s,b}=F_{t,b}\circ F_{s,b}^{-1}$ by two table reads. In M1. (docs/geometry/e8-h4-and-the-600-cell.md)

### MECH-core-42: Golden integers / golden radial shells — exact $\mathbb Z[\varphi]$ pairs, $(a,b)\varphi\to(b,a+b)$, $(a,b)\varphi^{-1}\to(b-a,a)$ (Fibonacci across shells); E8 as $2I\cup\varphi\,2I$ under the rational-part metric $\langle x,y\rangle=2a$ (rank 8, norm 2, inner-product counts 1/56/126/56/1). "A map between the two E8 realizations that carries the actions: not established" (anchors.rs header). Used in retained research code only; shell routing deferred by PI review (16 Nov).

### MECH-core-43: Pair experts / pair rows (FBS trunk, Nov) — pair experts are counts of TRAIN replies per token pair in the user turn (137→170 good replies of 239, but "a reply served that way is a stored TRAIN reply"); pair rows are trained rows addressed by token pairs (431→527, 413→521 exact of 2,218, "mostly the turn's own words; the export refuses them"). MIXED. Precursor of MECH-core-36's corpus rows.

### Formal verification (formal/, formal-mathlib/) — VERIFIED-CODE (this agent's comment-stripping count, script /home/user/scripts/uor-r4-core-docs/lean_count.py)
- formal/ (Lean 4.28.0, no deps): 26 `theorem`s (BitLaw 10, Hamming 4, Separation 6, Sparsemax 6), **0 `sorry`, 0 `admit`, 0 `axiom`** outside comments; `check.sh` builds with warnings-as-errors and fails on any axiom beyond propext/Classical.choice/Quot.sound; planted-defect table (6 Dec). formal-mathlib/ (mathlib v4.36.0): 8 theorems (weighted_margin_tail, paraphrase_info_{weighted,optimal,cauchy_schwarz,union}, bit_law_{pairwise,union,union_le_eps}), 0 sorry/axiom. All added 6 Dec 2026 (commits 35d6cbf29, e7e3b927e, f6074a6cc).
- What is proved: sign-code identity $\langle a,b\rangle=n-2\,\mathrm{Ham}(a,b)$; gold key within Hamming radius beats keys outside; integer sparsemax plateau (margin ≥ one ⇒ one-hot, constant output = zero finite differences); Chernoff/Hoeffding bit law $P(\sum X_i\le0)\le e^{-n\delta^2/2}$ with union over $N-1$ distractors and code length $n\ge2\log(N/\varepsilon)/\delta^2$; paraphrase-information bound $e^{-J/2}$ with optimal weights $w\propto\delta$. These are READ-MATH Thm 4.1/4.2/6.1 and Prop 1.4/5.1 (docs/program/READ-MATH.md).
- What is not: nothing about E8, H4, Hopf, icosians, primes/zeta, SpiralCore, FBS, R4G1 or any kernel. The monograph's "Guarantees 1–7" and its "Proof Status: Verified" rows refer to Rust tests in `uor-r4-proof-model`, not to formal proofs; the archived Geometric Intelligence Programme's invariants are labelled "Architecture Assumption"/design requirements. The geometry chapter's 29 identity checks are Python finite enumerations (verify_connections.py), not Lean. Not machine-checked from READ-MATH: Thm 3.1 rank bound, Prop 3.2, 1.3, 5.2, entmax15/top-k cases.

## 4. Results table
| Metric | Value | Baseline | Line | Date | Source | Class |
|---|---|---|---|---|---|---|
| Quality-chain accuracy | 0.3% start | 31.7% | R4G1 | 23 Jul | history.md (#65) | DOC-CLAIM |
| Truth baseline | 29.52% | 28.12% | R4G1 S0–S7 | Aug | history.md (#821) | DOC-CLAIM |
| One-layer R4 mixer gain | 4.44% | 5% bar | decoder reset | 25–29 Aug | history.md (#951) | DOC-CLAIM |
| Softmax attention in R4/Spin frames, logit match | 1.05e-5 | donor | stack prep | 30 Aug | geometric-stack.md | DOC-CLAIM |
| Trained vs shipped artifact gap | 0.57 BPB | — | native learner | 19–20 Sep | history.md (#1284) | DOC-CLAIM |
| Readout share of per-token compute | 99.97% | — | native learner | Sep | (#1287) | DOC-CLAIM |
| NLL | 2.110 | 2.085 ordinary / 1.574 transformer | recurrent learner | 23–25 Sep | (#1389) | DOC-CLAIM |
| Prose | 0/5 | — | integer serving | 25 Sep | (#1398) | DOC-CLAIM |
| Integer-served energy | 4.3× float parent | float parent | geometric stack | 26–29 Sep | (#1449) | DOC-CLAIM |
| Served BPB | 0.93277 @64 windows | float 0.877 @512 (not comparable) | chat stack | 6–9 Oct | (#1893/#1899) | DOC-CLAIM |
| Trained stack served BPB | 1.20–1.24 | bar 0.90 | geometric stack | ~10 Oct | geometric-stack.md | DOC-CLAIM |
| Geometric share of arithmetic | 0.05% | — | geometric stack | 9–10 Oct | (#2186) | DOC-CLAIM |
| M2 replies dev → fresh | 437/512 → 0/128 | — | native engine | 10 Oct | (#2162/#2164) | DOC-CLAIM |
| Hopf sector occupancy | 7/512 (≤64 reachable) | — | Hopf routing | 31 Jul | hopf-observation.md | DOC-CLAIM |
| Icosian snap, post-training / QAT | +0.141 / +0.103–0.140 BPB | dense | spin weights | Oct 11 | e8-h4 chapter | DOC-CLAIM |
| Two-icosian + 2-bit scale | +0.0012 BPB | dense, equal params | spin weights | Oct | same | DOC-CLAIM |
| E8 orbit memory | +0.033 BPB; learned keys −0.023 better | dense / learned keys | E8 memory | Oct 11 | board | DOC-CLAIM |
| Discrete pilot top-8 | 173 → 1,169 (loss rose) | — | discrete | 13–15 Oct | (#2449) | DOC-CLAIM |
| K16 best top-1 | 65, 463 /14,287 | unigram 1,226 | discrete | 19 Oct | history.md | DOC-CLAIM |
| Prime-zeta admitted | 127/3,847 | nulls 178–188 | codebook | 25 Oct | board | DOC-CLAIM |
| A8 admission | 127 → 1,351; Stage T 5,009 | — | address cells | Oct | board | DOC-CLAIM |
| In-space trunk next word | ~60%; openings 220/1,226 | — | FBS trunk | 27 Oct | history.md | DOC-CLAIM |
| Route+memory openings | 598.7 / 598.3 of 1,226 | — | FBS + memory | 28 Oct | claude-161 | DOC-CLAIM |
| Serving speed | 270 → 4,829 tok/s | multiplier-free D11 | D80/D81 | 28 Oct | claude-177 | DOC-CLAIM |
| M1 DEV top-1 | 7,002 / 7,001 | T2 6,300; unigram 1,226; target 6,324 | M1 discrete | 30 Oct | D83 | DOC-CLAIM |
| M1 Fresh V2 | 7,215 / 7,228 | T2 6,582 | M1 | 30 Oct | D83/history | DOC-CLAIM |
| M1 p-f | 7,850 / 7,872 | T2 7,375, band 81 | M1 | 30 Oct | D83 | DOC-CLAIM |
| M1 Apple M1 decode | 11,026 / 10,573 tok/s (re-measure 10,876 / 10,566) | — | M1 | 30 Oct | D83 | DOC-CLAIM |
| Legal construction gap | 0.00685092 (0.03259%) of optimum | optimum | legal construction | 25 Oct | D78 | DOC-CLAIM |
| Held-out human text | 331,698 / 342,250 of 1,460,697 | T2 256,660 | FBS | 6 Nov | claude-301 | DOC-CLAIM |
| Told-value recall | 314/320/325 of 578 | — | FBS | 13 Nov | claude-358 | DOC-CLAIM |
| Exact replies with / without turn memory | 377–441 vs 171–211 of 2,218 | — | V0 | 14 Nov | claude-376 | DOC-CLAIM |
| Flock-g fact selection / answer accuracy | 494–504/512 / 0.023 | bar 0.90 | FBS reply | Nov | claude-380 | DOC-CLAIM |
| Geometric vs matched transformer | 4.7028±0.026 vs 4.4106±0.018 bits (0.292) | transformer | matched stack | ~27 Nov | JOURNAL | DOC-CLAIM |
| Walsh mixing | −0.170 bits, recall ×1.9, top-1 +56%, 1.7× step | control | matched stack | Nov | JOURNAL | DOC-CLAIM |
| Probe addressing served top-1 | 6.0 → 17.2% | dense 18.1% | matched stack | Nov | JOURNAL | DOC-CLAIM |
| Backend ternary core | 5.4984 bits, top-1 349/2,033 | sheet core 5.6238, 330 | product line | late Nov | JOURNAL | DOC-CLAIM |
| Count-model reference (D87) | 1.418136 / 1.743746 bits/byte | pass ≤1.134508 / 1.394996 | benchmark | Nov | JOURNAL | DOC-CLAIM (never run) |
| Butterfly V4 told facts | 0/256 | — | UORBFY04 | late Nov | cards/butterfly-v4.md | DOC-CLAIM |
| M2 blind reads | 105 dev; 51, 22, 7, 21 blind /128 | bar 52/128 | M2 | Nov–Dec | POSTMORTEM-M2 | DOC-CLAIM |
| Attention decode cost | 903 vs 1,878 tok/s | no attention | Path A | Dec | TRUNK-SPEC E5 | DOC-CLAIM |
| Zero-layer rows model | 2,298,257 µBPB | 2-token table −0.094; 3-token table +0.076 | rows trunk | 6 Dec | OPERATING-MODEL | DOC-CLAIM |
| Rows + copy votes (census) | 1,763,600 | 3-token table 2,222,007 | rows trunk | 6 Dec | claude-529 | DOC-CLAIM |
| Everyday prompts answered | 0/8 | — | rows model | 6 Dec | claude-521 | DOC-CLAIM |
| Serve speed (Wick, one core) | 1,498 tok/s | ≥1,000 target | V4 | Dec | TRUNK-SPEC C12 | DOC-CLAIM |
| Lean theorems | 26 core + 8 mathlib, 0 sorry/axiom | — | formal | 6 Dec | formal/, formal-mathlib/ | VERIFIED-CODE |

## 5. Decisions and pivots

Sources: the D-index `docs/integration/DECISIONS.md` (one-line disposition per D0–D42 plus an append-only D43+ table), the byte-identical original text `archive/integration/DECISIONS-2026-10-19.md` (141 KB, D0–D41 in full), `docs/rules/changes.md` (owner words per charter change), `docs/decisions/owner-decisions.json` (D83→Dec 5 owner rulings, proposes D95/D96), `docs/program/DECISION-LOG.md` (program decisions from 5 Dec). All cites are uor-r4@55cbc3b24 unless stated.

### 5.1 The serving/arithmetic line (the spine of the whole programme)

| Id | Date | Decision (short) | Reason as recorded | Fate |
|---|---|---|---|---|
| D0 (D0-a) | 2026-09-19, signed Casey | "No matmul at serving" = multiplier-free kernel reading: serving executes no multiplier, no float, no dense contraction touching every parameter per token. Permitted: add/sub/shift/xor/popcount, Q1.15/Q1.30 add+shift fixed point, **table reads of learned values**, T-MAC-class bit-serial LUT accumulation of ternary/≤4-bit weights. Offline training unrestricted. | "The project's objective is to eliminate *wasted compute*." (archive DECISIONS-2026-10-19.md:11ff) | superseded same day by D0-b; sparsity test survives as D5 |
| D0-b | 2026-09-19 | Additive ≤4-bit linear maps adopted as serving stepping stone | — | retired by D11 (serving), D25/D30 (dense maps) |
| I1–I5 | Sept | Efficiency invariants: sparse access, bounded candidates, bytes/token, multiplier-free kernels, exact memory | — | → CHARTER §3.9 |
| D5 | 2026-09-24 | Per-token parameter sparsity is the terminal serving invariant: "if serving touches all entries of a learned weight store per token, it is a matrix product regardless of the opcode used" | "dense streaming of a 4-bit matrix is a bandwidth-bound GEMM in disguise; 'geometry replaces matmul' retains technical content only if geometry replaces the dense access — routing that selects which learned rows are read." Proposed contest geometric routers (prime/zeta/H4/VSA) vs LSH/learned-kNN at matched access budget "has never been run". Then-current artifact: D0-b-compliant, D5-non-compliant, 611,814 inspections/step. | split by D38 (2026-10-18) into D5-a residency (DRAM bytes/token→0 after warm-up) and D5-b sparsity |
| D6 | 2026-09-24 | Target objective = long-range probe (K=32…512 induction/copy/agreement) where an order-2 count prior is at chance by construction; order-2 table kept as standing control | beating "a servable memoryless table on the project's own docs is not a language milestone" | merged into §4.4 |
| D10 | Sept | Converted open-weight backbone (SmolLM2) as interim chat vehicle; hardware multiplier exception | — | superseded by D11 |
| D11 | 2026-09-27 ("Supersede D10") | One native, multiplier-free, transformerless integer serving contract, R1–R5: R1 no float/libm; R2 no integer multiply/divide instruction (product or quarter-square tables, signed permutations, ℤ[φ] shift-add); R3 dense per-token access not the end state; R4 no transformer backbone ("mostly dense all-pairs reads counts as a transformer"); R5 energy only when measured. `uor-r4-lut`, `lut-chat` frozen as comparators. | owner brief: "no transformer, no matrix multiplication and no floating point in the runtime" | → §3.6; amended by D80/D81 |
| D23 | ~Oct 11 | No softmax anywhere (objectives, gradients, sampling, teachers, equivalent forms) | — | → §3.2 |
| D24 | Oct | No CPU model compute; no GPU on non-decisive work | host runs gave wrong timing/evidence | → §3.5, scoped by D42 to research; relaxed by D84 |
| **D25** | 2026-10-12 | "Geometric operator phase": D23 extended to softplus/sigmoid/tanh (SwiGLU exception closed); **"No dense matrix multiplication/GEMM in training or serving. Replacing a library call with a handwritten dense matrix contraction is not a geometric replacement. Native Hamilton transport, geometric rank/margin selection, exact addressing and icosian/E8 operators are the intended substrate."** Scalar float geometric arithmetic stays legal in offline GPU learning; D24 GPU-only extends to parity runs. | owner decisions on #2029 + late clarification | retired as a D-entry (superseded by D32/D37) but its bans live in §3.2/§3.3 — this is the no-GEMM-in-training rule that D97 finally lifts for training-only code |
| D29 | 2026-10-13 | **Presence counts**: banned mechanisms (softmax family, matmul/dense GEMM incl. tensor-core `mma`/`wmma`) must not exist in any compiled or loaded module, vendor call path (cuBLAS/cuDNN) or host fallback; amended same day: **NVRTC banned project-wide**, all CUDA AOT via nvcc/build.rs, hash-bound; historical `CUDA_STACK_SOURCE` kernels (softmax read, cross-entropy, fused sigmoid/exp/GELU recurrence, pointer mixture) excluded from compiled modules "preserved as source evidence. Nothing is deleted." | "it is not sufficient that a banned kernel is never launched" | → §3.4 |
| D30 | Oct 13 | No matmul/softmax anywhere, no wrapper laundering, Rust only, GPU-only heavy compute, pod kernel builds | — | merged §3.2–3.5, §3.11 |
| D32 | 2026-10-13 | Discrete substrate: "ternary and e8 hamming distances or discrete hamming distances, or quaternions — we do not want floating point"; "spiralcore preserves the e8 geometry through transport". No float forward/optimizer/gradient anywhere in model path; backbone is SpiralCore transport with FBS; zeta-phase exception (complex plane allowed for zeta zeros, prime log-phases, C4→R4/C8→R8). | owner asked "why the learning path uses gradients instead of the project's own vector/spinor/flock/FBS geometry" | item 1 revised by D37; rest → §3.7/§3.8/§3.12 |
| D37 | 2026-10-18 | Float legal in offline training only; integer boundary at export; every float candidate reports its export gap; still no softmax/GEMM in training | Owner's "why the bans exist": "my goal with all of these bans is to ban expensive operations … fast local ai that can train fast and run fast and reach almost frontier level capability … we just need to stitch the right ones together" | → §3.7; default meaning replaced by D85 |
| D38 | 2026-10-18 | D5 → D5-a residency + D5-b sparsity | — | §3.9 |
| D72 | 2026-10-24 | D11 integer serving (UORLUT01) ACTIVE→READY until a lawful trained model is exported; Hopf split: kept-fibre map READY, sector routing PARKED | engine and zero-multiply audits green but no rule-compliant model exported | — |
| D73 | 2026-10-24 | Float-offline (D37) model counts toward M1/M2/product once exported to D11 and scored there, gap reported; discrete-trained also counts | owner choice #2875 | historical after D85 |
| D74 | 2026-10-24 | Spin-native weights and ternary/XOR arithmetic PARKED→READY | caveats: spin-native reached 1.5148 BPB "only through a banned dense Hamilton-block multiply", "a dense ternary sum is still dense (D25)" | caveat lifted for training by D97 |
| **D80** | 2026-10-28 | Served integer code may use the hardware integer **multiply** instruction; dense-matmul ban unchanged; §3.9 "multiplier-free kernels" → "integer kernels" | Casey: "ok I think the integer serving for determinism that gets us out of matmul is a worthy goal, unless the other mechanism is just ridiculously faster…", "sounds like reverse d11 is the answer" | §3.6 |
| **D81** | 2026-10-28 | Also the hardware integer **divide**; floats stay banned; fix the FBS exporter so the integer artifact computes what was trained (`d11-exporter-float-trunk`) | Casey: "allow divide, hold on floats for now as you have recommended and fix the exporter". Only dividing serving piece was the RMS norm's restoring long division | §3.6 |
| **D85** | 2026-11-13 | **Native default**: one persistent native geometric state in one declared integer/fixed-point representation for token addresses, coordinates, carry, routes, memory keys/reads, learned state, gradients and optimizer updates; same typed operators in training and serving; bit-identical routes/carry/reads/token ids; artifact losslessly serializes that state "instead of an F32 master model or an export gap"; float only reference/diagnostic | Casey: "see here I thought we were training directly to vector space, carrying the same space, and serving the same space with identical attention mechanisms in training and serving". Alternatives turned down: keep D37's float-master/export-gap default | §1, §2.1, §3.6, §3.7 |
| D90 | 2026-11-22 | Temporary **Studio-only** exemption from §3.2/3.3/3.4/3.7/3.10: SHA-locked external `UORR4V13` pure-integer quantized `Qwen/Qwen3-0.6B` runtime (`Casey-allard/lexlean-r4`, `holo_geometric_runtime.rs`) plus a $3 Vast.ai LoRA fine-tune over Foundry's toolset, "until native UOR-R4 M4+ takes its place" | owner Q1–Q3 answers 21:39Z | Studio product line; native M1–M8 unchanged |
| D91 | 2026-11-24 | Extends D90 to `Qwen/Qwen3-1.7B` (UORR4V13, `compute_float_ops == 0`, `dense_matmul_ops == 0`), +$3 cap | owner then chose "return to core native UOR-R4 M2+ milestones" | — |
| D92/D93 | 2026-11-30 | "Drop the reader line": no unit on the M2 question reader (`conjunction` reader, `UORRDR05`, claude-443…451) or gate G1; D93 "Yes, all labs" | owner, earlier: "If both outcomes lead you to recommend another variation of the same test, stop and explain what you still don't understand." | refined 5 Dec: a read built inside the one model is allowed |
| **D94** | 2026-11-30 | Rescope Option B: §3.3 amended — "Bounded integer dot products are permitted in routing, dynamic in-context associative/KV reads, and hierarchical output heads (incl. `block_head_dots_64`, `block_pkm_head_route`…)"; softmax ban, integer serving and D85 unchanged ("use exact integer `sparsemax`, `entmax15`, or top-k routing"); tensor-core/MMA ban kept; **stop-work freeze**: D11/P4 512-byte additive writer line closed, m2-question-reader.d11 Studio packaging frozen, all full-corpus runs and rented pods held until **Gate 0** (10-pair overfit + fact-switch on Wick with no-KV ablation and exchanged-answer control; bar 20/20 exact through natural EOS; a fail stops the line) | owner directive "RESCOPE (D92), UORBFY04 IN-CONTEXT READ, AND GATE 0". Alternative turned down: replace both dense loops of the V4 head before any fit | §3.3 |
| D95 (proposed) | 2026-12-05 | Pods allowed for exploration (Vast first, RunPod allowed) with notice before spend in the hundreds; Wick GPU/CPU first | "operation efficiency is what ultimately will get us to the model we want" | no DECISIONS.md row yet |
| D96 (proposed) | 2026-12-05 | Per-block quaternion / Cayley–Dickson products are allowed geometry under §3.3 (not GEMM) | owner "two calls - 1, yes. 2, yes" | no row yet |
| **D97** | 2026-12-07 | **Training may use float; the served model may not**: new §3.14 — training-only code may use float, float matmul (vendor GEMM/tensor cores allowed on GPU in training-only code), straight-through ternary/integer quantization, standard losses incl. softmax cross-entropy; served model keeps every serving rule; a served ternary {-1,0,1} layer run as XOR/popcount or integer add/sub "is not a matmul"; second path beside D85 | Casey: **"I feel like this is giving up, but sure yes lets do it"**, answering: "Every published ternary, matmul-free model that works (MatMul-free LM arXiv 2406.02528, BitNet) trains in float and rounds to ternary, then runs with no matmul". Cost to undo: "High: training code may now hold every form §3 bans". | §3.14 + "Since D97" in §1, 3.1–3.4, 3.7 |

Reading of the spine (inferred): the arithmetic rules moved in a full circle. D0 (19 Sep) left offline training unrestricted and only constrained serving; D25 (12 Oct) and D32 (13 Oct) extended the no-GEMM/no-float bans into *training*; D37 (18 Oct) re-allowed float but not GEMM or softmax in training; D85 (13 Nov) went further than D32 by demanding a single integer state through training; D94 (30 Nov) conceded bounded integer dot products; D97 (7 Dec) returned training to the D0 position (anything goes offline) and kept only the serving rules. Roughly seven weeks (12 Oct → 7 Dec) of training work ran under training-side bans that every working published matmul-free model (BitNet b1.58, MatMul-free LM) does not observe — the owner's own words call the reversal "giving up".

### 5.2 Programme / milestone decisions
| Id | Date | Decision | Reason |
|---|---|---|---|
| D12 | late Sept | Gates promote, never kill; reopen geometric candidates; keep a geometric toolbox | → §4.1 ACTIVE/READY/PARKED, no terminal status |
| D17 | Sept/Oct | Transformer-free conversion; deterministic parity decisions with paired seeds and measured tolerance | → §4.3 |
| D19 | ~Oct 1 | Grounded conversation and durable memory first | → §1, §5.5 |
| D20 | Oct | Geometry stays first; no-loss rule suspended only after exhaustion | merged §3.1/§4.1 |
| D21 | 2026-10-09 | Three non-moving results on one line force a pivot | → §4.4 pivot note |
| D22 | Oct | "A negative closes a configuration, never a mechanism"; five closures reopened | → §4.1, §4.3 |
| D27 | Oct | Rust first; uor-foundation ecosystem as shared floor | → §3.11 |
| D28 | Oct | No transformer/neural comparisons until native system works end to end | → §3.10 |
| D31 | Oct | No result ruled out on an instrument technicality | → §4.2 |
| D34 | Oct | Reranker-first relational read plus separate D19 object-store crate | → §5.8 |
| D39 | 2026-10-18 | M1 closing bar, K16 reachability gate, post-qualification sequence | → §4.8 |
| D41 | 2026-10-19 | One-time offline donor corpus `distill-d1` from `openai/gpt-oss-120b`: exempt from D23/D25/D28/D27 only while generating; hard targets only ("'Distillation' transfers behaviour, not a distribution"); receipt+Merkle root; donor never in training/eval/serving | → §3.10 sole exception |
| D42 | 2026-10-19 | Charter adopted (8 owner answers: client serving allowed; pre-registration only before GPU spend; M1 bar (d) = integer top-1 via D11 export beats unigram 1,226/14,287 and T2 6,300/14,287 on DEV, 2 seeds; owner+one PM seat (Kimi); legacy crates repaired) | renormalization checkpoint 1 |
| D43–D59 | 2026-10-20/21 | The loop (adapted from Ron Brazil's Loop Kit): one unit per fresh session, continuous labs, cross-vendor exact-head review (D46), no PR line cap, no agent-usage budget, subagents inherit orders | "records drifting" = lesson L-001 |
| D60–D64 | 2026-10-23/24 | Finite premise probes closed (D11 3/3, position 10/10, normalization 13/13, exact-memory 4/4, reasoning instrument 3/3) — none is a language claim | "repetition adds no information" |
| D65 | 2026-10-24 | Single-lab rule: no step posts a question and waits | 23 Oct 14:10Z–24 Oct 13:43Z: 70 PRs merged, no issue closed, then every lab stopped behind unanswered asks |
| D66–D71 | 2026-10-24 | Review in-unit; GPU runs go on own pre-run review; lab decides bars by adversarial decision card; owner queue is a log not a gate; finishing PR closes its item; headless supervisor | owner: "there should not be a point where anything is waiting on my decision" |
| D76 | 2026-10-25 | Merge gates keep only what guards the project; bookkeeping rules → advisory | "please dont let us get locked down in CI hell" |
| D77 | 2026-10-25 | PLAN.md is the one plan | "Five files each called themselves the plan" |
| D78 | 2026-10-25 | `legal-construction-exact-solve` closes on result: legal step satisfying all 380 guards within 0.00685092 (0.03259%) of optimal; optimality unproven | "16 sessions went into closing the last 0.03%" and its gradient came from a banned pooled-ranking loss |
| D79 | 2026-10-25 | M1 closes on saved-model path; trunk assembly moves to M2 | — |
| D82 | 2026-10-29 | M1 bar (f): held-out-phrasing panel | bar (e) Fresh V2 comes from TRAIN's generator |
| **D83** | 2026-10-30 | **M1 complete**: antigravity-110's two `UORLUT01` artifacts pass all six bars at both seeds: DEV 7,002/7,001 (vs T2 6,300, unigram 1,226; target 6,324); Fresh V2 7,215/7,228; p-f 7,850/7,872 (T2 7,375, band 81); exact 14,287-row export; Apple M1 decode 11,026/10,573 tok/s | limitation: "0.625 of p-f's reference replies are verbatim TRAIN replies, so this is reading new phrasings into known reply kinds" |
| D84 | 2026-11-01 | Named CPU training program as development research; GPU stays qualification authority | owner request to repair all CPU training methods |
| D86–D89 | 2026-11-15/16 | Donor pass released: gpt-oss-20b on Wick (RTX 4090) → DeepSeek V4.1 Flash, reasoning text kept, first sealed corpus 1B kept tokens; caps 4 pods $35→$43.41/h per pod; then stream from DeepSeek API | cost/speed |
| (program) | 2026-12-05/06 | After four negative M2 gates (lesson L-008): pivot to write-time slots (bet 4) and count-model gate (bet 3); read-side slot addressing closed; "a table addressed by exact token identity counts as project geometry"; TRUNK-SPEC/TRUNK-PLAN adopted (small geometric core, memory in rows with computed addresses at three time scales) | `docs/program/DECISION-LOG.md` |

## 6. What went wrong
1. **Bans on training that the goal did not need** (stated + inferred). D0 (19 Sep) allowed anything offline. D25/D32 (12–13 Oct) extended the no-GEMM/no-float/no-softmax bans into training. The result was a rebuild: the results share of records fell from 78% to 11% in a week (history.md), and five discrete runs produced no KEEP. D97 (7 Dec) reverted to float/GEMM/CE training after noting that every working ternary model trains in float. Root cause: bans were written against operations rather than against the stated goal (fast local serving). The owner's own D37 quote says "ban expensive operations" — and training cost was never the bottleneck.
2. **Proxy-opcode rules in serving.** D11's R2 (no multiply instruction) forced table products. Lifting it gave 270 → 4,829 tok/s (D80/D81), and table-replaced dense serving cost 4.3× energy (#1449).
3. **Learned addressing never worked; given addresses always did** (TRUNK-SPEC E3; NCQ S35–S46: WQ/WK gradients zero or starved under the sparsemax support barrier, integer AdamW moved weights with 0/72 loss changes). Facts reached replies only through exact tables (V0, claude-376), so each "memory" success was a lookup.
4. **Read ≠ emit.** Selection succeeds (Flock-g 494–504/512; hand read 20/21 coarse cell) while answers fail (0.023; 0/21 token; 0/256). A read entering at the input does not become an answer, and a read entering the head is out-voted (TRUNK-SPEC E4).
5. **Geometry was decoration or a constructor, not the computation.**
   - Geometric arithmetic was 0.05% of the stack.
   - The prime-zeta codebook lost to random nulls (phases encode arbitrary token ids, not meaning).
   - E8 codes lost to k-means or learned keys three times (#1456; E8 memory −0.023; E8 in an LM worse than sign bits).
   - Hopf sector routing occupied 7/512 sectors, and the kept fibre was never tested.
   - Spherical harmonics were never implemented.
   - M1 uses one 16-root orbit, "not full E8 coverage".
6. **Dev-panel overfitting and headline drift.** 437/512 → 0/128 (Oct). The M2 headline JSON reports 512/512 "passed" while blind reads are 7–51/128 (POSTMORTEM-M2). M1 recognition: 62.5% of p-f reference replies are verbatim TRAIN replies.
7. **Process overtook science.**
   - 70 PRs in a day closing no issue (D65).
   - About half of recent merges are harness/docs.
   - The NCQ line ran ~60 PRs for about 5 negative findings.
   - 16 sessions went on the last 0.03% of a legal-construction optimum (D78).
   - The rule of three negatives existed but did not stop repeats (L-008 cited).
8. **Rules contradicted in practice.**
   - The matched-transformer comparison (Nov) despite D28/§3.10.
   - A dense ternary MLP backend before D97 lifted D74's "dense ternary sum is still dense" caveat.
   - The coordinator opened rung 2 "one minute after" rung 1's KILL (OPERATING-MODEL).
   - The shipped Studio model is a converted Qwen3 (D90/D91), the very thing D10/D11 excluded.
9. **Nondeterminism and instrument issues.** Byte-identical builds moved trained-query arms by up to 2,212 top-1 rows (spiralcore-fbs.md). The rung-0 bar was arithmetically unreachable under admission (admission.md).
10. **No likelihood.** The rank-margin hinge gives no BPB, so the M4 bar (0.90 BPB) has no lawful measurement until a likelihood exists (inferred from D42 Q6 and the m4-lawful-likelihood item).

## 7. Links to other groups
- docs/loop/tasks/** and docs/labs/** (other agents): every run record cited here (claude-150…529, antigravity-96/110, codex-5, NCQ S-series, K16, A8, BLOCKERS-2026-11-27, HANDOFF-BACKEND).
- archive/ (uor-r4 archive group): original D-text, the geometric_intelligence_programme (2026-10-20), operator/icosian/E8-memory lab records, catalog.jsonl behind history.md.
- Casey-allard/lexlean-r4 / Lexlean-r4 group: `UORR4V13` Qwen3 integer runtime, `holo_geometric_runtime.rs` (D90/D91), "lexlean v10/v11, holo v13" listed as "not used" by PI DECISION.md.
- SpiralCore (external hosted source, v69) → MECH-core-15; FBS v3.0 spec (memory notes a separate FBS thread) → check that the FBS here (Fractal Block Structure ternary binder tree) is the same object.
- uor-foundation crates (D27 "shared floor") and UOR content addressing (kappa, CIDs, archived programme §1 "Data is location") → MECH-core-28/01.
- R4-Laboratories/uor-r4: main was fast-forwarded from it on 1 Dec (charter commit 1b853ac1a, 89 commits).
- Donor corpus D87 (DeepSeek) → data/tokenizer group; Wick (owner RTX 4090) compute.

## 8. Glossary additions
- **ACTIVE / READY / PARKED**: mechanism statuses with no terminal state (CHARTER §4.1, D22).
- **Admission**: the K-nearest-cell filter of the shared writer; top-1 ≤ N_adm (admission.md).
- **BinderPlan / FBS**: the ordered base-3 (ternary) tree of 8-D integer atoms built by SpiralCore; FBS = the project's name for it (spiralcore-fbs.md).
- **Cell**: (root of first block, root of last block) over the 16-root E8 orbit, 256 cells.
- **D11 / UORLUT01 / lut-stack/5**: the integer serving contract, its container, and the unsnapped export schema.
- **Export gap**: served-integer minus float score (D37/D73).
- **Gate 0**: the D94 10-pair overfit and fact-switch test, bar 20/20.
- **Kept fibre**: retaining the S¹ phase lost by the Hopf map (hopf-observation.md).
- **M1–M8**: milestones (STATE.md): language base; grounded reply; durable memory; one served model; laptop cost; reasoning and coding; distribution; alpha.
- **p-f, Fresh V2, DEV**: held-out-phrasing panel, fresh-values panel, development panel (14,287 rows).
- **Rung 1–5**: the OPERATING-MODEL v2 ladder (6 Dec).
- **T2**: the bigram successor count table control (6,300/14,287 on DEV).
- **Stage T**: the discrete trunk training stage that produced the M1 lineage.
- **UORBFY04 / Butterfly V4**: lifting-Givens butterfly + S³ rotor trunk checkpoint format.
- **UORR4V13**: pure-integer quantized Qwen3 runtime format (Studio).
- **Wick**: the owner's RTX 4090 workstation.
- **Zeta exception**: §3.8 float allowance for zeta-zero phases.
- **Presence counts**: D29's rule that banned code may not be compiled or loaded even if never run.

## 9. Coverage
Counts are files on disk in the slice (find, 13 Dec). "Read" = full or nearly full; "skimmed" = section extraction or table scrape; "sampled" = grep or head only.
| Folder | Files | Read | Skimmed | Sampled | Not read | Reason |
|---|---|---|---|---|---|---|
| root *.md + CITATION.cff | 14 | CHARTER (§1–4, + full git log -p of +/− lines), STATUS | STATE, HANDOFF | PLAN (grep) | README, ROADMAP, AGENTS, CONFORMANCE, CONTRIBUTING, CONTRIBUTORS, MAINTAINERS, SECURITY, CITATION | context budget; milestone ladder taken from STATE (rendered from milestones.json) |
| docs/ top | 19 | geometric_intelligence_programme (stub), monograph (to §13) | — | — | MEMORY, formal_vocabulary (61 KB), CONFIGURATION, scaling_law, others | budget |
| docs/decisions | 2 | owner-decisions.json | — | — | README | — |
| docs/integration | 5 | DECISIONS.md (index + D43–D97 table) | — | — | current-state.md (641 KB, retired running log), project-track, NOW, vtensor | current-state superseded by notebooks (D42 Q4) |
| docs/rules | 3 | — | — | changes.md (grep D95–D97) | README, decision-map | budget |
| docs/program | 11 | POSTMORTEM-M2, TRUNK-SPEC §1–3 | OPERATING-MODEL (rung table), DECISION-LOG | — | READ-MATH, READ-SURVEY, ARCHITECTURE-GAP-ANALYSIS, TRUNK-PLAN, panels, STATUS, README | READ-MATH covered via formal/ README mapping |
| docs/mechanisms | 43 | README (board) | 28 full pages | — | 15 redirect stubs (~0.7 KB, no headings) | stubs |
| docs/geometry | 8 | README, hopf-observation, e8-h4-600-cell | — | — | golden-integers, primes-and-zeta, quaternions, spiralcore, vsa-and-hamming | covered via mechanism pages |
| docs/research | 57 | history.md | JOURNAL (top list, 3 sections) | PI-review PI-SYNTHESIS/DECISION (grep SH) | findings, open-questions, cpu-training-program, lines/* (19), notebooks/* (13, ~1.2 MB), Cursor reports/notes (8, ~570 KB, Studio UX), other reviews, roadmaps | budget; notebooks are run logs owned with docs/loop |
| docs/reference | 12 | — | — | ADR 0001–0007 status lines; ADR 0005 SH grep | specs, storage, ADR bodies | budget |
| docs/cards | 6 | butterfly-v4, path-a, ncq-001s | — | — | README, m2, m4 | — |
| docs/plans | 4 | — | — | path-to-chat (grep) | 3 | — |
| docs/model, compute, products, superpowers, transformerless, start, telemetry, wasm-serving, contributing, ops, reviews, harness (398), roadmap (159), figures (93) | ~770 | — | — | — | all | budget; harness/roadmap are generated task and item records; figures are SVG/PNG; superpowers are Studio plans |
| formal/, formal-mathlib/ | 21 | READMEs, all .lean scripted (VERIFIED-CODE) | — | — | lake files | — |
| rules/ | 2 | both (git hooks) | — | — | — | — |
| conformance/ | 52 | — | — | — | all | budget |
Net: about 25 documents read substantially, 35 by section extraction and ~10 sampled, against about 1,200 files in the slice. The decision, charter, mechanism, history, formal and post-mortem material — the stated emphasis — is covered. The breadth (notebooks, harness, roadmap, products, model docs, conformance) is not. A second pass should prioritise docs/model/pipeline-map.md and STACK-CONTRACT.md, READ-MATH, ARCHITECTURE-GAP-ANALYSIS, docs/research/findings.md and the notebooks.

## 10. Open questions for Casey
1. The Hopf/S³→S² and spherical-harmonic data-structure vision. In uor-r4 core docs it appears only as an archived design invariant (geometric_intelligence_programme §2 and §6), float-backed telemetry, and a deferral of l≥2 harmonics (PI review, 16 Nov). Where does the realised version live? Lexlean-r4 / holo_geometric_runtime, or another repo?
2. Is "R4 as prime router" meant as compute routing (selecting which parameters or experts run per token, the D5-b contest "never run" since 24 Sep), or as UOR object addressing (prime-product addresses, gcd admission, object store)? These docs support only the second.
3. D97 reverts training to the D0 position. Should the thesis present D25/D32/D85 (12 Oct–7 Dec) as the main wrong turn, or do you see the integer-native training work as still required for the final model?
4. Was the matched-transformer benchmark (0.292 bits, Nov) sanctioned despite D28/§3.10? Should it be treated as the reference comparison?
5. Is the FBS in uor-r4 (Fractal Block Structure, a ternary binder tree from SpiralCore) the same object as the FBS v3.0 "centered bilateral extension" spec?
6. The TRUNK-SPEC rows design is close to an n-gram/count model with a small geometric core. Is that acceptable as "the model", or is the goal still geometry that learns its own addresses?
7. D95/D96 (5 Dec) have no DECISIONS.md rows. Are they ratified?
