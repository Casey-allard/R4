# Stage 1 — group `spiralcore`: SpiralCore (three things), shannon, uploads, SpiralCore sites

Status: COMPLETE (13 Dec 2026).

## 1. Scope and method

Slice:
- `R4-Laboratories/SpiralCore` at `eae2160e` (2026-11-25, "Record watcher-owned shutdown under signed audit contention (#337)"); 1,186 commits in the full bare clone (first commit `98cb34ff` 2026-10-25). docs-index slice: 8,887 docs, of which `docs/network` = 8,608.
- `Casey-allard/shannon` at `5f7bb755a7` (2026-12-12); docs-index slice 1,926 docs.
- Uploads in `/mnt/user-data/uploads/` (SpiralCore v4 Coupler blueprint PDF, Lean monolith, three HTML blueprints, 3D visualiser, spectral-property PDF).
- Sites: spiralcore.netlify.app, spiralcore-v7.netlify.app, spiralcore-cpu.netlify.app, spiralcore-coupler-osi-stack.netlify.app.

Method: read-only. Repos read from `/home/user/src/full/wt/<OWNER>__<REPO>` working trees and bare clones. Code was read, not built or run. Analysis scripts in `/home/user/scripts/spiralcore/` (python -I) were used to (a) census `docs/network`, (b) independently recompute the E8 / Cl(0,6) signed-permutation facts the R4 FBS projection relies on, (c) port the Lean monolith's checks. The survey note `05-spiralcore-networking.md` (12 Dec) was used as leads and re-verified where cited.

Evidence classes: VERIFIED-CODE = I read the code path (and, for the geometry, independently recomputed the claim in `/home/user/scripts/spiralcore/e8_cl06.py`); VERIFIED-LOG = number matches a committed result/receipt file (not re-run); DOC-CLAIM = stated in a doc only; UNVERIFIED = asserted without artifact.

## 2. Narrative summary

"SpiralCore" names three different things, and the programme's materials blur them:

1. **SpiralCore-the-geometry (Matthew Wood's HTML instrument, v63→v69, v8.0).** Single-file browser apps (spiralcore.netlify.app = v69 build CC69-001; spiralcore-v7.netlify.app actually serves v8.0 "Deterministic Edge OS", Zenodo 10.5281/zenodo.24395044). Their durable mathematical core is exact: octonion left multiplications give six anticommuting signed 8×8 matrices (a Cl(0,6) representation), whose 15 products B_ij are signed coordinate permutations with B²=−I; they preserve the 240 E8 roots and split them into **15 orbits of 16**, each orbit being an orthogonal frame (8 mutually orthogonal antipodal pairs). R4 imported exactly this (v63 convention, `uor-r4-core/spiralcore_operator.rs`) on 9–12 Oct 2026 and made it the projection of the trunk (PR #2279): each output block gathers one 8-D atom chosen by a ternary FBS tree and applies a composed signed permutation, y_j = A_j x_σ(j) — gather + sign flip, no matmul, no softmax. Its integer/CUDA form (`uor-r4-discrete`) is the ACTIVE M1 model path; its float form is READY but lost to frozen random routing in the 26 Oct full-rung sheet, and the integer K16 runs (19 Oct) gave no KEEP. The open question SpiralCore leaves R4 is capacity: one transported atom per output block has never been compared with an all-input mix.

2. **SpiralCore-the-transfer-library (R4-Laboratories/SpiralCore, Rust, MIT).** Exported on 26 Oct 2026 from uor-r4@b1b1ef6f (344 files: the uor-r4 "spiralcore-wire" side exploration, FBS records, model-source reference copies), then grown by Codex agents into a ~157 k-line Rust (+CUDA refs) lossless object-transfer stack in one month (1,186 commits, 25 Oct–25 Nov; peak week 9–15 Nov). Tagline: "Move fewer bytes. Reconstruct every byte. Measure the compute cost." One object core (object-v1, `SCMOBJ01` frames, SHA-256 object identity, 10-codec registry: raw, zstd, ternary DAG, SparseV1 COPY/LITERAL, zstd-prefix, RuntimeV1 ternary/Kuramoto/CA replay + exact residual, schema, dictionary, schema-zstd, whole-zstd) carried over authenticated QUIC, a Linux TUN paired L3 tunnel, and the MVM (tinylabscom/mvm, Firecracker + Apple HVF) mailbox (vsock 5257) and FlowMux (vsock 5253). Measured, source-pinned, both-direction-metered results are real on single hosts and shaped links (e.g. 33.9 MB vs 58.1 MB captured IP bytes, 31.0 s vs 49.9 s, vs prepared zstd; 2,049 durable mailbox transfers in one session; warm repeat 4,658 B → 190 B). WAN qualification on current source, concurrency, release and FIPS are explicitly open. The repo also holds `uor-r4-object-store`, a buildable extraction of R4's UOROBJ01 ternary 32-byte content-addressed store (BLAKE2b-96 ids) — the most directly reusable piece for R4's weight/shard handling.

3. **SpiralCore v4 "Coupler" uploads (Dec 2026).** A Lean monolith, blueprint PDF and HTML blueprints describing a five-demarc, 17-fault fail-closed edge contract (ternary dual rail, Bell 2-of-6, CA 184/110/30, GA144 seam, H4 15×8 fibres, an N=2 Kuramoto clock credited to Carolina Johnson (2025), PIFSO optics, 8 MiB card, Talos Linux). The Lean file has 4 theorems, no imports, no escapes; it proves small true finite facts and a kernel-`decide` regression ladder, nothing about dynamics, geometry or networks. No C source or logs back the PDF's binary/timing/ratio claims.

**shannon** (Casey-allard/shannon) is unrelated to networking: an agent-run Lean 4 / Mathlib project on Θ(C₇). Its Tier I result — Θ(C₇) ≥ 3258840066218353/10¹⁵ from an explicit independent set in C₇^⊠340 built by heterogeneous recursive products (the Gao / Buys–Polak–Zuiddam / Tandon line) — is stated as a pure-kernel theorem; my comment-aware scan of all 59 `ShannonC7/*.lean` files finds no `sorry`/`native_decide`/`axiom`/`extern`. It exceeds Tandon's arXiv:2608.30273 bound 3.25883262 (verified on arXiv). Not built here. Its relevance to R4 is methodological: Tier I/II separation and axiom whitelisting.

**Role in the programme.** SpiralCore supplied R4's current projection algebra and its byte-exact storage/transfer ideas; it did not supply a routing mechanism for packets (its own README: E8/routing "not automatically enabled routing mechanisms in the packet gateway") nor any language-quality evidence.

## 3. Mechanism entries

Repo abbreviations: **SC** = R4-Laboratories/SpiralCore@eae2160e; **SH** = Casey-allard/shannon@5f7bb755. Paths under SC `crates/uor-r4-*` are byte-identical copies of uor-r4@b1b1ef6f (`PROVENANCE.md`, `source-manifest.tsv`); cite the uor-r4 originals in Stage 3.

### Part A — SpiralCore geometry as used by R4

### MECH-spiralcore-01: v63 octonion convention and signed left-action matrices
- Aliases / version names: "SpiralCore v63 octonion/Cl(0,6) operator convention"; `OCTONION_FANO_CYCLES`; schema `uor-r4.spiralcore-v63-cl06-operator/1`.
- What it is: octonion basis e₀…e₇ with oriented Fano lines (124)(235)(346)(457)(561)(672)(713); e_a e_b = +e_c along a cyclic triple, −e_c reversed, e_a² = −1. L_a ∈ {0,±1}^{8×8} is left multiplication by e_a (column c holds ±1 at row index(e_a e_c)). Recomputed: the algebra is norm-multiplicative (200 random pairs), L_a² = −I for a=1..7, L_aL_b + L_bL_a = 0 for a≠b (so L_1..L_7 give Cl(0,7) on R⁸; L_1..L_6 give Cl(0,6) ≅ M₈(R)). R4 code also carries right-action generators and a reference SHA `3f8e6a98…` of the v63 source.
- Problem it targets: a source of exact, invertible, integer 8-D moves with no learned coefficients (D23 no softmax, D25/D30 no dense matmul, D11 integer serving).
- Where: SC `crates/uor-r4-core/src/spiralcore_operator.rs:1-16,39-47,97-139,301-345`; docs `docs/geometry/spiralcore.md`.
- Evidence: VERIFIED-CODE (read) + independently recomputed (`/home/user/scripts/spiralcore/e8_cl06.py`). uor-r4 doc cites `verify_connections.py`, 29 finite checks (DOC-CLAIM here).
- Baseline / control used: none (algebraic). The 9 Oct review of Mark (N3mesis)'s draft found its orientation (123)(145)(167)(246)(257)(347)(356) fails alternativity: (e₁+e₂)(e₄+e₇)=0; only 16 of 128 orientations of those lines are valid (SC `docs/geometry/spiralcore.md`, "The 9 October substrate review").
- Status: live (inside R4 core).
- Dates: imported to uor-r4 Sept–Oct 2026 (owner supplied v68 on 13 Sep; v63 convention implemented; v69 reviewed 9 Oct).
- Why kept: "KEEP the exact finite-action machinery … as consolidation inputs" (SC `archive/labs/spiralcore-live-review-2026-10-09/README.md`).
- Depends on / feeds: MECH-spiralcore-02.
- What went wrong: alternative Fano orientations supplied by collaborators were inconsistent (above); "incidence alone does not define coherent octonion signs."
- Open questions: none mathematical.

### MECH-spiralcore-02: Cl(0,6) bivectors as signed permutations; 64-element group; 15 E8 orbits of 16
- Aliases: `cl06_bivectors`, `cl06_finite_group`, `Cl06FiniteCompositionTable` (64×64 table, kappa `blake3:f2986c8e…`); "15 subnets"; "anchor orbit".
- What it is (stated precisely; every line recomputed):
  - B_ij = L_iL_j for 1≤i<j≤6: 15 matrices, each a **signed permutation matrix**, B_ij² = −I, B_ijᵀ = −B_ij (so ⟨r, B r⟩ = 0: every step is a 90° rotation; no B has a real eigenvector, so B r ≠ ±r). B_ijB_jk = −B_ik.
  - The group generated by the 15 bivectors has **order 64**: {±e_S : S ⊆ {1..6}, |S| even} (32 even subsets × ±1). Element orders: 1×1, 31×2, 32×4; g⁴ = I for all g (so g⁻¹ = g³ universally, not only for generators). Non-abelian, centre of order 4 ({±I, ±ω}, ω = L₁…L₆ with ω² = −I). It maps onto the 32 even-cardinality subsets ("32 square-free even prime products" in R4's prime labelling) with kernel {±I}.
  - E8 roots in standard coordinates (112 of type (±1,±1,0⁶), 128 of type (±½)⁸ with an even number of minus signs) are preserved by all 64 elements. Under the group they fall into **15 orbits of exactly 16 roots**: 7 orbits of integer type (each a perfect matching of the 8 coordinates into 4 pairs, ×4 sign patterns; each matching contains exactly one pair {0,k}, so the 7 integer orbits are labelled by the imaginary units e₁…e₇) and 8 orbits of half-integer type. Stabiliser of a root has order 4 (64/16).
  - **Each orbit is an orthogonal frame**: within an orbit the only inner products are 0 (224 ordered pairs) and −2 (antipodes, 16), i.e. 16 = ±√2·(orthonormal basis), a copy of the 8A₁ root system. So E8 = disjoint union of 15 orthogonal frames, and nearest-root selection within one orbit is a 16-way cross-polytope (4-bit) quantiser in a rotated basis.
  - 240 roots × 15 bivectors = 3,600 labelled records; 2,580 distinct directed (r, Br) pairs (the v69 page and the 9 Oct review give the same numbers).
  - R4's anchor orbit is the orbit of (1,1,0,…,0) (`build.rs` stores it doubled as [2,2,0,0,0,0,0,0]): {±e₀±e₁, ±e₂±e₄, ±e₃±e₇, ±e₅±e₆}. From the anchor the 15 bivectors reach 9 distinct roots (6 with multiplicity 2); BFS depth ≤ 2 covers all 16; −anchor is at depth 2 (B² = −I).
- Problem it targets: a finite, exactly invertible, integer transport group on 8-D blocks.
- Where: SC `crates/uor-r4-core/src/spiralcore_operator.rs:351-430` (bivectors, group BFS), `:1236` (test: transport preserves E8 catalogue); `crates/uor-r4-discrete/build.rs:144-192,232-341` (anchor orbit, 16-root reachability, generated `ROOTS`/`AXIS`/`COMPOSE`/`BFS` tables).
- Evidence: VERIFIED-CODE + recomputed (script output: "group order: 64", "orbits under 64-group: 15 [16×15]", "stabiliser order 4", "records 3600 distinct directed pairs 2580", orbit inner products {−8:16, 0:224} in doubled coordinates).
- Baseline: none.
- Status: live.
- Dates: in uor-r4 by 9 Oct 2026; direct signed-axis permutation (no generic 8×8 multiply) 12 Oct (SC `archive/labs/native-vector-transport-2026-10-12/README.md`).
- Why kept: exactness and inverse by table lookup; "Matrix multiplication is used only while compiling and validating this table" (`spiralcore_operator.rs:425-429`).
- Depends on / feeds: MECH-spiralcore-03/04/05/10; UOR: none directly.
- What went wrong: R4 docs describe the orbit graph as "a 15-edge graph" on 16 roots; the 15 labelled out-edges per root have only 9–13 distinct targets (v69 page: "unique-target out-degree is 9–13"), so the transport alphabet is smaller than 15 per step (inferred consequence for routing capacity). Only one of the 15 frames is used (SC `docs/mechanisms/spiralcore-fbs.md`, "Coverage of all 240 E8 roots" never tested).
- Open questions: why the anchor frame and not a learned choice among the 15 frames? The 15-frame decomposition is a natural 15-way "fibre" index that R4 does not use.

### MECH-spiralcore-03: BFS operator routes and exact inverse
- Aliases: `e8OperatorRoute`, `e8InverseOperatorSequence` (v69 HTML); `bfs_actions`, `bfs_edges` (R4); "edge history".
- What it is: BFS over the labelled bivector graph inside one orbit returns an ordered history (b₁,…,b_k) between roots r, s; the composed action A = b_k⋯b₁ (left composition) satisfies A r = s; inverse history is (b_k³,…,b₁³) reversed. Cross-orbit routes are rejected (the subgroup cannot leave an orbit). Signed permutations are isometries, so ‖Ax−Ay‖=‖x−y‖; BFS minimises hop count, not Euclidean length.
- Problem: deterministic "path" between root labels, used as the per-block transport A_j.
- Where: SC `crates/uor-r4-training/src/spiralcore_fbs.rs:45-60` (Geometry: `bfs_actions`, `bfs_edges`, `branch_targets`); `crates/uor-r4-discrete/build.rs:260-300` (checks BFS action reproduces root transport). v69 HTML lines 2947, 2981 per SC `archive/labs/spiralcore-live-review-2026-10-09/README.md`.
- Evidence: VERIFIED-CODE. Browser witness (9 Oct): route 0→86→1, two hops, labels B45 then B46; 0→4 "ROUTE REJECTED" (cross-orbit) — VERIFIED-LOG (review record).
- Baseline: none.
- Status: live.
- Dates: v68 already had it (13 Sep reference); R4 adoption 12 Oct (#2279).
- Why kept: "exact inverse (proof): B²=−I ⇒ B⁴=I ⇒ B³=B⁻¹" (SC `docs/mechanisms/spiralcore-fbs.md`).
- Depends on / feeds: MECH-02 → MECH-04/05/10.
- What went wrong: nothing mathematical; the meaning of "route" was over-read in non-R4 materials as network routing (see MECH-29).
- Open questions: within the anchor orbit max depth is 2, so "histories" are at most two bivectors; the route carries ≤ ~log₂(16·64) bits of structure per stage (inferred).

### MECH-spiralcore-04: SpiralCore/FBS projection, float form
- Aliases: `projection=spiralcore_fbs`; `quaternion_weights=spiralcore_fbs`; "OP2 native projection" (PR #2279); "SpiralCore BFS plus Atomic Ternary FBS"; schema `spiralcore-fbs-projection/1`.
- What it is: stored query points z ∈ R^{[out blocks, stages, 8]}; at each stage the query snaps to the nearest anchor-orbit root; the BFS histories between successive roots compose a signed action A_j; output block j selects one atom σ(j) from a ternary FBS binder tree (≤ 6,560 atoms = 3⁸−1, ≤ 16 frontier roots, ≤ 8 levels) and outputs y_j = A_j x_σ(j). Input adjoint is A_j⁻¹ δ_j scattered to σ(j). Query credit is a declared secant surrogate on root edges (MECH-07), "not the derivative of hard selection". GPU only; CPU refused.
- Problem: replace the dense quaternion (Hamilton) contraction projection; satisfy D23/D25/D30.
- Where: SC `crates/uor-r4-training/src/spiralcore_fbs.rs:1-60`, `spiralcore_fbs.cu:91,124` (`spiralcore_fbs_fwd`, `spiralcore_fbs_bwd`); `crates/uor-r4-float-train/src/spiralcore_fbs*.rs/.cu` (arms); docs `docs/mechanisms/spiralcore-fbs.md`.
- Evidence (DOC-CLAIM / VERIFIED-LOG in SC copies of uor-r4 lab records): 12 Oct finite CUDA kernel checks pass, zero absolute error on exact fixtures, ~$0.17; 13 Oct 18/18 finite controls, peak 9,274 MiB; 25 Oct secant descent PASS (MECH-07); **26 Oct full-rung sheet (#2891): float DEV loss 2.65–2.85 → 1.80–1.93 on every arm, but learned routing lost to frozen random routing on paired top-1 in 8/8 comparisons by 1,851–5,098 rows; identity transport had the lowest loss in all 4 seed×build cells; G-Fbs-Sheet-Fit FAIL both seeds/builds; G-Fbs-ExportGap FAIL on top-1; trained-query top-1 moved by up to 2,212 rows between byte-identical builds vs ≤ 280 for the frozen null.** Training 20,643–23,929 tok/s, eval 127,123–134,225 tok/s, greedy decode 109–140 tok/s, one RTX 5090 (SC `docs/labs/spiralcore-fbs-offline-float-sheet/README.md`).
- Baseline / control: dense projection retired (no-matmul counter 95→93); 26 Oct arms = one atom, two-atom mix, identity transport, frozen queries.
- Status: READY (float); superseded in production by MECH-05 (integer). Frozen by D32; may return only via D37 re-registration.
- Dates: #2279 ~12 Oct 2026; 26 Oct negative; last touched 26 Oct.
- Why kept / dropped: kept READY; "a negative for this configuration only: 6 layers, 1,024 steps, StackAdamW" (SC `docs/loop/tasks/spiralcore-fbs-offline-float-sheet/claude-119/REPORT.md`).
- Depends on / feeds: MECH-02/03/06/07; feeds `native_vector_writer.rs` (shared writer), geometric product head.
- What went wrong: (a) identity transport beat the SpiralCore transport on loss — i.e. the E8 moves did not help the float model at that scale (stated); (b) learned routes are non-reproducible across identical builds; stated hypothesis: "atomically accumulated adjoints flip hard root choices, so a stable comparison of trained routes needs a deterministic backward first"; (c) capacity never tested: "each output block reads exactly one input atom … whether one transported atom per block is enough … has not been compared" (SC `docs/mechanisms/spiralcore-fbs.md`).
- Open questions: all-input mix vs one atom; deterministic backward; use of the other 14 frames.

### MECH-spiralcore-05: Integer SpiralCore/FBS discrete learning (ACTIVE M1 path)
- Aliases: `uor-r4-discrete`; "discrete geometric learning"; "A1/A2"; K16-A (`NearestAddressMarginV1`) / K16-R (`OccupiedCellRankHingeV1`); route read / flock read.
- What it is: the same transport on integer atoms in {−2,0,2}⁸-scale storage; CUDA kernels use only gather, sign, add/subtract, compare and table lookup (`action()`: low 3 bits pick an axis, bit 3 negates); nearest-root by L1 displacement with coordinate-Hamming tie-break; learning by proposals: `discrete_counterfactual` evaluates moves over the 15 generators, `discrete_choose`/`discrete_apply` accept exact integer updates — no gradients, no float.
- Problem: D32 owner direction (13 Oct): "no floating-point model computation, including learning"; integer serving end-to-end.
- Where: SC `crates/uor-r4-discrete/src/discrete.cu:1-40,421-667` (13 kernels), `build.rs` (tables, PTX allow-list); records SC `archive/labs/discrete-geometric-learning-2026-10-13/`, `discrete-driver-cost-2026-10-13/`, `a2-pilot-2026-10-14/`, `docs/labs/k16-outcome-call-2026-10-19/`.
- Evidence: 13 Oct 11/11 CUDA construction controls (after first attempt 1 pass / 1 launch-resource stop / 9 NOT_RUN); 14 Oct 25 controls, forward 37.84 ms (route) / 40.58 ms (flock), one counterfactual proposal 3.9 s, ~17.8 h per coordinate sweep (UNVERIFIED estimate); 14 Oct pilot (1,640 batches, 236 accepted updates): top-8 173→1,169, top-1 17→82 but loss numerator rose 13,816,032→13,884,032, traced to an initializer producing only 16 distinct vectors (155 of 4,096 identities after training). **K16 (19 Oct, 16,404 batches, 2 seeds): no KEEP.** A: top-1 65 / 463, top-8 547 / 1,295, target admission 2,237 / 3,167 (< G-Adm 4,894); R: collapse to 19–20 occupied cells, admits ~3,400/4,096 tokens per row; bars top-1 ≥ 1,941 and top-8 ≥ 4,775 FAIL on all four roles; DEV = 14,287 targets. (VERIFIED-LOG: the outcome record pins SHA-256s of the four evaluation files.)
- Baseline: registered bars; seeded codebook alias ceiling 1,986 top-1 rows at init.
- Status: live (ACTIVE) per SC copies dated ≤ 26 Oct; later uor-r4 status is for other groups.
- Dates: 13 Oct (#2379, #2395, #2400) → 19 Oct K16 call.
- Why kept: "These are configuration negatives at this exact scope (D22), and no mechanism family is closed" (K16 record).
- Depends on / feeds: MECH-02/03/06; PrimeZeta injective codebook (D39) in uor-r4.
- What went wrong: initializer degeneracy (16 distinct vectors); occupancy collapse under rank-hinge objective; A's ranking failure not explained by aliasing ("Ranking capacity, read and schedule remain open causes"). Independent review (14 Oct) found read parameters are only proposed in the last blocks×stages = 20 of 16,404 batches per pass — a schedule that could not test the read (SC `archive/labs/spiralcore-attention-independent-review-2026-10-14/README.md` §0).
- Open questions: does the 9-target transport alphabet per step bound learnable routing (inferred)? Capacity as in MECH-04.

### MECH-spiralcore-06: Ternary FBS binder tree (retention / atom store)
- Aliases: "Atomic Ternary FBS" (r3.1 PDF, SHA `917cb942…`); "HoloBox/FBS base-3 tree"; "starling tree"; `Binder`.
- What it is: ordered base-3 tree of atoms: each binder has ≤3 children, atom identity, level, support length, parent link; frontier = base-3 digits of the atom count (same frontier rule as UOROBJ01, MECH-14). Context cap 3⁵ = 243 positions in the route read.
- Problem: bounded, structured retention and an index σ(j) for projection/reads.
- Where: SC `crates/uor-r4-training/src/spiralcore_fbs.rs:23-46`; records `archive/labs/starling-tree-2026-10-12/README.md`.
- Evidence: 12 Oct starling tree (float, softmax teacher pre-ban, 3 seeds, context 1,536): hit rate 0.99 / 0.68 / 0.90 (bar 0.85 on 2 of 3 met); recall 0.031 / 0.615 / 0.340, mean 0.329 vs bar 0.54 (softmax 0.999, ring-only 0.241). DOC-CLAIM/VERIFIED-LOG in record.
- Baseline: softmax and ring-only reads.
- Status: live as component.
- Dates: 12 Oct 2026.
- Why kept: "the tree's own mechanism target … is met, so under D22 the tree is kept as a component"; "the readout, not the tree, now limits".
- Depends on / feeds: MECH-04/05; UOROBJ01 (same base-3 frontier).
- What went wrong: readout failed to use retained sources (recall 0.03 at hit rate 0.99 on seed 1).
- Open questions: none new.

### MECH-spiralcore-07: Root-edge secant surrogate credit
- Aliases: `spiralcore_fbs_bwd`; `G-Fbs-Descent`; `r-secant-surrogate-descent` (#2886).
- What it is: credit for hard root selection: force each lawful sibling root, reroute descendants, pair output credit with displacement of the carried block, resolve along the edge.
- Problem: hard selection has zero gradient.
- Where: SC `crates/uor-r4-training/src/spiralcore_fbs.cu:124`; record `docs/labs/r-secant-surrogate-descent/README.md`.
- Evidence: 25 Oct, 256 steps, seeds 1 and 2, RTX 5090, ~8,790 tok/s, bit-identical across two builds: ΔL = +0.067059 / +0.104003 vs zero-credit 0 and random-refit +0.023534 / −0.019526; margin over best null 1.011× and 2.415× the noise band 0.043060; root crossings 5.59% / 5.37%, output route flips 9.79% / 9.60%. PASS. (DOC-CLAIM/VERIFIED-LOG in record.)
- Baseline: zero-credit and norm-matched Rademacher random-refit nulls.
- Status: live (float research only, D37).
- Dates: 25 Oct 2026.
- Why kept: G-Fbs-Descent PASS.
- What went wrong: seed-1 margin is 1.011× noise — marginal; full-rung run (MECH-04) failed.
- Open questions: compare with discrete counterfactual-and-choose on the same carrier (stated).

### MECH-spiralcore-08: Six-prime chart (semiprime ↔ bivector labelling)
- Aliases: `SixPrimeOperatorChart`, `CANONICAL_SIX_PRIME_VALUES = [5,7,11,13,17,19]`; "prime router" labelling of the Clifford generators.
- What it is: generator i ↔ prime p_i; bivector B_ij ↔ semiprime p_ip_j (15 = C(6,2) = edges of K₆); B_ijB_jk = −B_ik "mirrors" p_ip_j · p_jp_k → p_ip_k (mod squares); group of 64 ↔ even square-free products ×{±1}.
- Problem: tie R4's prime-routing vocabulary to the geometric operators.
- Where: SC `crates/uor-r4-core/src/spiralcore_operator.rs:30-38,882-1131`; `CHART_TRANSPORT_STATUS = "NOT_ESTABLISHED"`, `OPERATOR_SEMANTIC_STATUS = "OPTIONAL_CONTROL_PENDING"` (`:32-33`).
- Evidence: VERIFIED-CODE (labels only). The correspondence is a group isomorphism (Z/2)^5 ≅ even subsets mod ±1, true by construction; "the optional operator chart is metadata until a causal control establishes semantic value" (`:15-16`).
- Status: proposed / metadata.
- Why: no control ever showed semantic value.
- Depends on / feeds: uor-r4 `prime_route_attention` (PrimeRegistry, SemiprimeExpert).
- What went wrong: the arithmetic analogy is exact but carries no information beyond the labelling (inferred).
- Open questions: is this the intended meaning of "R4 is a prime router" for the geometry? (Casey.)

### MECH-spiralcore-09: Half-integer E8 roots: Hamming distance = squared Euclidean distance
- What it is: for the 128 roots in (±½)⁸, ‖x−y‖² = Hamming(signbits(x), signbits(y)); a common signed permutation acts as bit permutation + fixed XOR mask, preserving Hamming. Fails for the 112 integer roots (zeros). Recomputed: true for all 128² pairs.
- Problem: XOR/popcount as an exact metric for one root family (Nemesis XOR/Hamming advisory, 9 Oct).
- Where: SC `archive/labs/spiralcore-live-review-2026-10-09/README.md` ("Where Hamming is exact"); `nemesis-xor-review-2026-10-09/README.md`.
- Evidence: VERIFIED (recomputed).
- Status: live as an encoding contract; not a mechanism in the model.
- What went wrong: XOR of arbitrary root IDs was proposed as geometry; reviews rejected it.

### MECH-spiralcore-10: M6 exact arithmetic on the anchor orbit
- What it is: digits d ∈ {0..B−1}, B ≤ 16, encoded as anchor-orbit roots ROOTS[d]; per place a ternary carry/borrow trit c ∈ {−1,0,1} and transport g_k = BFS[r_a·16 + r_out] maps ROOTS[r_a] → ROOTS[r_out]; inverse g_k³ verified per place; multiplication by shift-and-add; operands addressed by two-prime keys (role prime × place prime) in `IntegerAddressedMemory`. Note: the arithmetic is decided by the integer u_k = r_a + s·r_b + c_in; the geometric step only relabels the root, so the geometry is a carrier, not the computation (inferred).
- Problem: exact multi-digit arithmetic for reasoning/coding (M6).
- Where: SC `crates/uor-r4-integer/src/m6_exact_arithmetic.rs`; `docs/labs/m6-exact-arithmetic-mechanism/README.md`.
- Evidence: built and verified on finite CPU controls (DOC-CLAIM); GPU qualification HELD; claim "every Cl(0,6) state satisfies g⁴ = I" — recomputed TRUE.
- Status: proposed/held.
- Dates: Oct 2026 (#2864).

### MECH-spiralcore-11: SpiralCore reconstruction-native attention (proposal)
- Aliases: "SpiralCore attention head", "Cantor–Abraxas", "native descriptors", C6/G64 energy controller, 16-frame top-K index.
- What it is: attend over compact exact reconstruction descriptors (Showcase DAG nodes, scores) rather than expanded bytes; a relational head over geometric annotations.
- Where: SC `archive/labs/spiralcore-attention-assessment-2026-10-14/`, `spiralcore-native-attention-review-2026-10-14/` (5 specialist memos), `spiralcore-attention-independent-review-2026-10-14/`; uor-r4 PRs #2478, #2480, #2482 (snapshots in `archive/history/github-archive-2026-10-15/`).
- Evidence: byte/data-structure reproductions only (e.g. 813 ranges, 2,374 checks PASS; 65,536 prefix round trips). No model run.
- Status: abandoned as posed (NOT YET PROMOTED); one sub-item spun out to storage (MECH-14).
- Why: independent review (Claude, 14 Oct) "REVISE — it is four separable items": exact compressed reads → PROCEED as a Rust content-addressed store; geometric transport changes → INSUFFICIENT EVIDENCE ("at the registered shape they buy nothing measurable and the context is capped at 243"); relational attention → REVISE to a smaller exact-relation reranker (copy-successor reads, 3,847 of 14,287 DEV targets); shared writer → no change (admission ceiling 2,201 of 14,287 at Q1). Earlier assessment found "several advertised guarantees incorrect" (#2478).
- What went wrong: conflation of storage, transport and attention; small frontier ≠ bounded history.

### MECH-spiralcore-12: Octonion-signed binding (design) and rejected substrates
- What it is: bind with e_a·e_b = ±e_{a⊕b} (signed XOR; anticommutative, non-associative for 168/210 ordered triples) instead of plain XOR.
- Where: SC `docs/geometry/spiralcore.md` ("Octonion-signed binding, a design"); `archive/labs/octonion-substrate-review-2026-10-09/README.md`.
- Evidence: none run. Status: proposed / never-run ("not on the current path … needs its own pre-registration and a TEST FITNESS: FIT review"; "has not been tested against plain XOR").
- What went wrong (substrate draft): invalid sign convention; store route discards a coordinate; packing returns empty bytes; Z/2²⁵⁶ coefficients not a normed division algebra.

### Part B — SpiralCore-the-transfer-library (R4-Laboratories/SpiralCore)

### MECH-spiralcore-13: object-v1 protocol and endpoint contract
- Aliases: "SpiralCore v1", `SCMOBJ01`, SC-PROTO-001.
- What it is: one application-layer object protocol shared by every carrier. ObjectId = SHA-256("spiralcore.object.bytes.v1\0" ‖ len:u64 ‖ bytes) (length is part of identity, independent of DAG shape, cache, carrier, codec). Frame: magic `SCMOBJ01`, kind, 3 reserved, 32-byte transfer id, u64 request sequence, u32 body length, body; total ≤ 65,536; strict decode. Offer carries mode, length, ObjectId, ≤ 1 KiB manifest, optional base id. Stable codec registry: 0 Raw, 1 chunked zstd, 2 ternary SHA-256 DAG, 3 SparseV1, 4 ZstdPrefixV1, 5 RuntimeV1, 6 SchemaV1, 7 ZstdDictionaryV1, 8 SchemaZstdV1, 9 ZstdWholeV1; outputs ≤ 16 MiB for modes 4–9. Recipes/artifacts select built-in transitions; "received source code or executables MUST NOT run"; "No mechanism removes independent information."
- Problem: move fewer bytes with byte-exact reconstruction and explicit cost accounting.
- Where: SC `docs/specs/spiralcore-v1.md:74-210`; code `crates/spiralcore-transfer/`.
- Evidence: 24 native Linux legacy/v1 sessions, 240 exact publications, 120 keyless reboot readbacks; small-object sender CPU +~13% (regression retained) (SC `docs/network/optimization-ledger.md` SC-PROTO-001; VERIFIED-LOG).
- Baseline: legacy endpoint mapping.
- Status: live.
- Dates: Nov 2 2026 (`f45c6c2`).
- Depends on / feeds: MECH-14–18 codecs; carriers MECH-20–23.
- What went wrong: identity schemes now differ across the ecosystem (object-v1 SHA-256 vs UOROBJ01 BLAKE2b-96 vs HoloHub blake3); "Legacy UOROBJ01 96-bit record identities are not object-v1 cache acknowledgments."

### MECH-spiralcore-14: UOROBJ01 ternary content-addressed object store (`uor-r4-object-store`)
- Aliases: UOROBJ01, "Showcase DAG", D19 durable memory, `objpeer`.
- What it is: object split into 32-byte atoms (last zero-padded) folded into a ternary tree: leaf (scale 0, 32-byte payload), parent (scale s ≥ 1, three child ids, covers ≤ 3^s atoms). Frontier = base-3 digits of the atom count (e.g. 32 = 1012₃ → roots [scale 3 ×1, scale 1 ×1, scale 0 ×2]). Node id = BLAKE2b with 12-byte digest over [scale] ‖ payload (standard BLAKE2b-96; a Python hashlib port reproduces vectors). Records 45 B (leaf) / 49 B (parent), self-certifying. Manifest `UOROBJ01`: length, SHA-256 of bytes, ≤128 roots (49 + 13n bytes). Peer protocol over any reliable stream: MANIFEST_REQUEST/MANIFEST/FETCH/NODES/DONE/ERROR (kinds 20–25), 64 MiB frame cap; pull stages records, recomputes missing frontier, rebuilds and checks length, canonical padding and whole-object SHA-256 before an atomic commit. Repeated content shares records; unique content expands (45/32 leaf overhead plus parents).
- Problem: exact, verifiable, structurally shared artifact replication (weights, layers, images) with range reads.
- Where: SC `crates/uor-r4-object-store/{PROTOCOL.md,src/*.rs}` (only dependency `sha2`; tests `controls.rs`, `hardening.rs`, `protocol_vectors.rs`, `peer.rs`); import record `docs/provenance/object-store-import.json`; extracted from uor-r4@b1b1ef6f crate tree `d1392e09…` on 28 Oct 2026.
- Evidence: PROTOCOL.md: cross-machine 20-check verify_series 4,425 B in ~0.6 s; 200-check local audit 44,205 B in 0.225 s (DOC-CLAIM). Non-Rust conformance (Python `port_agent.py`) 18 Oct (SC `docs/labs/uorobj01-conformance-2026-10-18/README.md`). Independent review: exact range reads "byte/data-structure evidence is sound and reproduced", recommended "PROCEED TO PROTOTYPE as a Rust content-addressed store" (14 Oct). Not built here.
- Baseline: none recorded for size.
- Status: live (buildable standalone crate).
- Why kept: the one SpiralCore-attention sub-item with sound evidence; storage not attention.
- Depends on / feeds: R4 D19 durable memory; candidate for the studio weight/shard cache (survey §7); shares base-3 frontier with MECH-06.
- What went wrong: "It does not authenticate peers"; BLAKE2b-96 ids are integrity, not authorization; no wasm32/OPFS backend.
- Open questions: canonical hash for R4 artifacts (UOROBJ01 vs object-v1 vs blake3/uor-addr).

### MECH-spiralcore-15: SparseV1 COPY/LITERAL warm deltas
- What it is: exact edit script against an acknowledged, verified base object: COPY(offset,len) from base and LITERAL bytes; handles insertion, deletion, append, truncation; ≤ 8,192 operations; literal fallback.
- Where: SC `docs/network/sparse-v1.md`; `crates/spiralcore-transfer/`.
- Evidence (broad WAN v4, 29 Oct, GitHub Actions Linux runner → Cloudflare Quick Tunnel → Mac, 30 paired trials × 12 cases, 2,640 exact operations; VERIFIED-LOG `docs/network/broad-wan-results-2026-10-29.md`): 16 MiB object, 32-byte edit → 600 HTTP-body bytes vs raw (99.99643% fewer), elapsed 1,594.6 → 237.1 ms; 1 MiB XOR overwrite → 1,051,558 B (93.75% fewer); sparse cold fallback loses to ordinary compression on structured data; chunked zstd used less CPU on warm structured case. Large WAN: localized edit 16,814,026 → 600 bytes, elapsed 8.73×, CPU 3.17×, 30/30 wins.
- Baseline: raw, zstd, zstd-prefix, all with the same verified-publication policy.
- Status: live.
- What went wrong: candidate SC-OPT-007 (sparse pruning) failed CPU gates and was reverted; SC-OPT-002 receiver change reverted (1.0797× vs 1.10× gate).

### MECH-spiralcore-16: RuntimeV1 — ternary/Kuramoto/CA replay with exact residual
- Aliases: "shared runtime", "coupled runtime", SC-OPT-008, `SCRUN001`/`SCRCP001`/`SCTRAC01`.
- What it is: a Rust port of the finite transition slice of Casey's `spiralcore.py` kernel (SHA `2e11825b…`): per tick, N += 1; root appended with payload and first four oscillator phases; if 3 | N fold the last min(root_count, 3^{v₃(N)}) roots (unweighted average — "a lossy summary"); Kuramoto update of 16 oscillators (K = 1.75, fixed dt 0.35, clamp [0.005, 0.25]); memory-field torque; six periodic CA rows (rules 184, 110, 30 and counterfactual complements) advanced in lockstep. binary64 with soft-float `libm` for determinism. Transfer: receiver holds a verified checkpoint; sender sends a recipe (steps, payload) and the expected prediction digest; receiver replays, verifies prediction identity, then applies SparseV1 residual to reach the exact target.
- Problem: owner request (30 Oct) that the ternary/Kuramoto/CA runtime "be central to the working transfer implementation."
- Where: SC `docs/specs/2026-10-30-shared-runtime-design.md`; `crates/spiralcore-transfer/src/shared_runtime.rs`; evidence `docs/network/evidence/2026-10-30-shared-runtime/`.
- Evidence (VERIFIED-LOG, ledger SC-OPT-008): 480 local + 72 real WAN operations exact; 14,851,384-byte generated/edited workloads → 747/766 HTTP-body bytes (4,630/4,649 with seeding); WAN paired elapsed gain over raw 1.349×/1.325× but **zstd is faster, runtime CPU higher, unrelated content loses**. SC-OPT-010 cut large prepared sender CPU 81.552 → 1.640 ms with bytes unchanged.
- Baseline: raw, zstd.
- Status: live (one codec among ten; selected only when strictly smallest).
- What went wrong: the savings exist only for data the runtime itself generated ("Generated-data savings demonstrate shared deterministic-state reuse; they do not establish universal compression"); on unrelated data it loses on bytes and CPU (stated). Logical clock ≠ physical clock synchronisation.

### MECH-spiralcore-17: Schema codecs (SchemaV1, SchemaZstdV1, dictionary)
- What it is: share an exact JSON template family; transmit values and unmatched literals exactly (`SCSCH001`, `SCVAL001`, `SCZDICT1`); compressed schema = one checksummed zstd frame over the value stream.
- Where: SC `docs/specs/2026-10-30-schema-*.md`; results `docs/network/schema-*-results-2026-10-30.md`.
- Evidence: SC-OPT-011..014 (VERIFIED-LOG in ledger); schema CPU/time losses retained in SC-MVM-004.
- Status: live.

### MECH-spiralcore-18: Combined byte-first selector (Exhaustive default, CPU-conscious opt-in)
- What it is: before Begin, prepare every eligible candidate (runtime, sparse, schema, zstd variants, raw) and send the smallest complete bidirectional protocol-body cost; all preparation CPU charged; deterministic ties; CPU-conscious mode skips candidates by an eligibility policy.
- Where: SC `docs/specs/2026-11-02-combined-gateway-design.md`, `2026-11-02-cpu-conscious-design.md`.
- Evidence (VERIFIED-LOG; SC `docs/network/cpu-conscious-results-2026-11-02.md`, analysis.json contains 33,946,691): object gateway, calibrated 80 ms RTT / 10 Mbit/s, 3 paired trials, 288 exact deliveries: Exhaustive Combined 33,946,691 captured IP bytes, 1.955 s CPU, 31.038 s; CPU-conscious 33,943,850, 1.924 s, 31.061 s; prepared whole zstd 58,149,609, 2.471 s, 49.862 s. SC-NET-003: vs prepared zstd −58.26% IP bytes, −38.08% CPU, −52.65% elapsed; unshaped elapsed 4.78% worse than Warm; large generated sender CPU 4.28× Runtime. Exhaustive selection raised 16 MiB median CPU 51.455 → 86.402 ms (SC-OPT-006).
- Baseline: prepared whole-object zstd; raw.
- Status: live (Exhaustive default).
- What went wrong: unrelated/opaque content costs CPU (unrelated sender CPU 25–27% worse than zstd in SC-NET-004/005); savings depend on warm state.

### MECH-spiralcore-19: Measured-optimization ledger and its reverted candidates
- What it is: every optimization registered with baseline, candidate, fixture/executable identities, gates; negatives retained. Includes opt-in hardware SHA-256 (SC-OPT-003: CPU ratios 2.104×, 3.669×, 1.413×, 8/8 wins each) and reverted candidates SC-OPT-002, -007; SC-NET-006 reuse prototypes not promoted (0.37%/0.53% gains).
- Where: SC `docs/network/optimization-ledger.md`.
- Evidence: VERIFIED-LOG (sampled).
- Status: live (process).

### MECH-spiralcore-20: Authenticated QUIC object gateway
- What it is: reliable object streams over pinned mutual-TLS QUIC with enrolled scope authority; `ObjectChannel::from_authenticated`; MAX_BLOCK 16 KiB; verified publication acknowledgement (not proof of application processing).
- Where: SC `crates/spiralcore-gateway/`, `docs/network/runtime-object-gateway.md`, `docs/specs/2026-11-01-gateway-transport.md`.
- Evidence: SC-NET-002 (runtime/warm vs prepared zstd, shaped: −17.11% IP bytes, −8.04% CPU, −15.05% elapsed); MECH-18 numbers. VERIFIED-LOG.
- Status: live; current-source two-host Internet WAN qualification open.

### MECH-spiralcore-21: Linux TUN paired L3 packet tunnel
- What it is: operator routes send inner IPv4/IPv6 packets to TUN; paired gateways encode each packet independently (raw/zstd/fast-zstd, no cross-packet warm base, no CA) into authenticated QUIC datagrams; bounded fragmentation/reassembly; address allowlists.
- Where: SC `crates/spiralcore-gateway/README.md`, `docs/specs/2026-11-01-packet-selection.md`.
- Evidence (VERIFIED-LOG): SC-NET-001 (1 Nov): zstd cut mixed-session captured IP bytes 41.76%/41.84% but gateway CPU +15.13%/+16.41% and client completion +16.07%/+17.04% (local loss). 80 ms/10 Mbit/s trials: raw 62,681,599 B / 46.953 s vs zstd 28,472,420 B / 20.540 s vs fast zstd 28,034,434 B / 20.653 s; 32 sessions, 256 exact receipts, 3,027 congestion drops retained; fast zstd slower on fast link (0.904 vs 0.773 s).
- Status: live (Linux only).
- What went wrong: compression helps only on constrained links; already-encrypted payloads have little redundancy (stated).

### MECH-spiralcore-22: MVM canonical mailbox adapter and keyless relay (vsock 5257)
- Aliases: "Ari / MVM networking contribution", `spiralcore-mvm-adapter`, `-mvm-live`, `-mvm-guest`, `-mvm-journal-host`; SC-MVM-001..004; issue #42 (delivery authority), #43, #49.
- What it is: guests run the shared object core before canonical MVM mailbox encryption; the host relay forwards sealed envelopes without message keys; receiver decrypts, applies frames, publishes only after object verification; trusted-host durable tier: destination helper journals the sealed envelope before signing a V2 receipt; retry reuses the original Call identity and deadline. MVM = tinylabscom/mvm (Firecracker on Linux, Apple HVF), Casey's fork Casey-allard/mvm (pins `081901d02`, `31f8a562`); upstream PRs #5336 → Ari's #5474, #5377.
- Problem: deliver the networking contribution to MVM (plan "Complete the networking contribution for Ari / MVM", 3 Nov).
- Where: SC `crates/spiralcore-mvm-*`, `docs/contracts/spiralcore-object-mailbox-v1.md`, `docs/plans/2026-11-03-ari-delivery.md`, `docs/network/mvm-upstream-2026-11-13.md`.
- Evidence (VERIFIED-LOG): installed MVM, 8 × 14,851,384-byte targets: Linux/Firecracker Combined 62,491,548 vs whole-zstd 107,301,660 canonical bytes, lifecycle 6.39 vs 8.81 s; HVF 62,546,739 vs 107,276,257, 16.37 vs 30.04 s. Durable mailbox: 2,049 transfers in one session (checkpoint JSON: `completed_rows` 2049), 526,593 payload bytes read back, median 1.764 s, p95 1.878 s, 3,588.550 s total; first trial stopped at 1,480. Warm repeat (4 KiB): Object-v1 4,658 → 190 B; vsock 481,989 → 124,813 B (−74.1%); sealed sockets 63,610 → 14,170 B (−77.7%). SC-MVM-004: 336 exact publications, −41.92% bytes, −29.21% elapsed vs Whole. Lost-receipt retry passed on Firecracker and HVF.
- Baseline: whole-object zstd and raw through the same canonical envelopes.
- Status: live (component); full installed release, concurrency, cross-host durable delivery, WAN and FIPS open.
- What went wrong: canonical envelopes inflate small messages ("Historical 600-byte warm HTTP exchange becomes about 22.6 KB in canonical envelopes"); first sustained trial failed at 1,480; an earlier pilot overflowed a guest port at 64 exchanges; upstream historical FlowMux short-flow latency regression (12/32 checks, 14.5× max ratio) remains unresolved upstream.

### MECH-spiralcore-23: FlowMux paired stream (vsock 5253)
- What it is: the sole admitted MVM egress path; `TlsCarrier`, `ObjectChannel`, `Duplex::split`, `MappedStream` (Read/Write facade), separate admission/rate/audit from mailbox.
- Where: SC `crates/spiralcore-mvm-flowmux/`, `docs/api/mvm-flowmux-v1.md`.
- Evidence (VERIFIED-LOG): installed Linux Firecracker run, one refused destination, 5,804-byte exact echo each way, 15.090 s lifecycle, 160 controller tests; Windows (single process, local TLS) 64 MiB each way: 187.972 s (Server 2022), 153.280 s (Server 2025), 144.730 s (Win 11 ARM64); two earlier deadline failures retained.
- Status: live (component).

### MECH-spiralcore-24: Installed custody infrastructure (supervisor, owner, budgets, owned stores)
- What it is: the bulk of November's work: installed host owner/supervisor epochs, worker grants, resource reservations, journal handoff, owned Unix/Windows stores, fsync custody, signed audit; each checkpoint "boots no guest" and adds "no transfer-performance claim".
- Where: SC `docs/api/installed-*.md`, `docs/specs/2026-11-0{3,10,13}-*.md`, `docs/network/evidence/2026-11-1{1..7}-*`, `2026-11-25-*`.
- Evidence: per-checkpoint test counts (e.g. 152 library entries, 2 ignored; 62 native custody controls). VERIFIED-LOG sampled.
- Status: live / in progress at last commit (25 Nov).
- What went wrong (inferred): delivery scope moved from transfer efficiency (Oct 28–Nov 3) to process-lifecycle custody for an upstream VM project; no new performance evidence after ~12 Nov.

### MECH-spiralcore-25: uor-r4 "spiralcore-wire" side exploration (UORADP01)
- What it is: paired compression endpoints for arbitrary TCP: UORADP01 handshake, u32 frames with a raw-flag bit, hybrid zlib/raw per direction; four shapes (proxy pair, socket library, LD_PRELOAD/DYLD interposer, UORADM01 multiplexing); Rust binding `wire-rs`. **Used no SpiralCore geometry**: "the code that exists uses plain zlib framing with no SpiralCore routing."
- Where: SC `projects/spiralcore/wire/` (82 files, from review repo `032d903`), `docs/labs/spiralcore-wire-*-2026-10-18/`.
- Evidence: interop matrix 18/18 PASS (18 Oct); loopback slower than plain TCP (explained: TCP loopback is kernel memcpy); Rust adapter 1.6× faster than Python (DOC-CLAIM).
- Status: superseded by MECH-13/20.
- Dates: 17–18 Oct 2026.

### MECH-spiralcore-26: Warm-cache network prototype and "Kuramoto Time"
- What it is: DeepSeek lab prototype (#2808): page-group manifest, bounded replay, versioned wire frame; Kuramoto order parameter R e^{iψ} defines a logical clock (level, epoch, phase bin, coherence) for cache commitments and Merkle roots, replacing an earlier pacing heuristic.
- Where: SC `projects/spiralcore/warm-cache/{DESIGN,KURAMOTO_TIME,PROTOTYPE_RESULTS}.md`, `docs/labs/spiralcore-warm-cache-network-2026-10-20/`.
- Evidence (DOC-CLAIM, loopback): warm identity 138 B for 4 KiB–4 MiB seeds (cold 4,100 → 4,194,308 B); emulated 120 ms RTT QUIC: 1 MiB cold 159.5 ms vs warm 122.1 ms, warm 134 B; direct QUIC WAN blocked by pod port policy.
- Status: superseded (ideas folded into MECH-15/16); Kuramoto-time design never-run as a clock.
- Dates: 19–20 Oct 2026.

### MECH-spiralcore-27: WAN measurement harness and evidence discipline
- What it is: GitHub Actions Linux sender → Cloudflare Quick Tunnel → Mac loopback origin; pinned IPv4, TSO/GSO/GRO disabled, tcpdump header capture, capture-completeness rules; AGENTS.md: "Zero fidelity loss is mandatory … Retain losses and failed gates; do not infer energy or send-only time from CPU."
- Where: SC `docs/network/wan.md`, `AGENTS.md`, `docs/network/public-artifacts.md`; evidence release `evidence-2026-11-02`.
- Evidence: broad WAN 59/60 captures complete; one shard tuple-reuse ambiguity retained. VERIFIED-LOG.
- Status: live (process). Current-source WAN on QUIC/MVM never run.
- What went wrong: the WAN leg is HTTPS through Cloudflare (which sees payloads); results "do not qualify the current QUIC or canonical MVM path."

### Part C — SpiralCore-the-instrument lineage (Wood) and the v4 Coupler

### MECH-spiralcore-28: SpiralCore v63–v69 "Geometric Instrument and Scores" (HTML)
- Aliases: v68 "Dodecahedron IP Schema" (SC `projects/spiralcore/v68/`, SHA `2a45c2e5…`), v69 build CC69-001 (SC `index.html`, 1,026,033 B, SHA `770142b4…`).
- What it is: single-file browser app (no external dependencies) that builds D4 (24), F4 (48), E8 (240 = 112 + 128), H4 (120 icosians, "a shadow, not a faithful E8 copy"), H3 (30 directions); 15 Cl(0,6) bivectors on E8 with 3,600 records / 2,580 directed pairs / 15 orbits of 16 / stabiliser 4 (identical to MECH-02); BFS routing over a 507-node core multigraph; IPv4-shaped labels `O0.O1.O2.O3` with RFC 3849 IPv6 mirrors; Bell MF / R1 2-of-6 PCM with Goertzel decode; a file "score" codec (4096-byte blocks, 32-byte cells, 63 lawful routes, six-note routes) whose output "is larger than the source file". Self-tests reported in page: E8 reflection closure 57,600 checks; H4 commutation 4,284,000; F4 2,304/2,304; "256/256 fixture families" (badge, 9 Oct).
- Problem: an exact geometric instrument; the networking vocabulary is symbolic ("not DNS, not IP routing, not packet transmission").
- Where: https://spiralcore.netlify.app/ (fetched 13 Dec 2026); SC `index.html`; review SC `archive/labs/spiralcore-live-review-2026-10-09/README.md`.
- Evidence: geometry VERIFIED by recomputation (MECH-02); page self-tests DOC-CLAIM.
- Status: external source; its E8/Cl(0,6) core is live inside R4 (MECH-01..03); score codec, Bell MF, addressing not used by R4.
- Why kept / dropped: "KEEP the exact finite-action machinery … NOT YET PROMOTED as a native model integration" (9 Oct).
- What went wrong: page mixes exact mathematics with symbolic networking and audio, inviting the misreading that E8 "routes" are network routes.

### MECH-spiralcore-29: Spiral°∆•Core v8.0 "Deterministic Edge OS"
- What it is: browser app citing Wood, M. (2026), Zenodo 10.5281/zenodo.24395044: H3 disdyakis triacontahedron (62 V, 180 E, 120 F), H4 "Grand Antiprism" (100 vertices), N=2 Kuramoto circle credited to Carolina Johnson (2025), GA144 8×18 = 144 F18A node display, 240.0.0.0/4 and fc00:0240::/32 sandbox addressing, "SELF-TEST 9/9 GREEN".
- Where: https://spiralcore-v7.netlify.app/ (URL says v7; serves v8.0).
- Evidence: polyhedron counts are standard facts; everything else DOC-CLAIM / UNVERIFIED (no test detail).
- Status: external; not used by R4.

### MECH-spiralcore-30: Python SpiralCore runtime v6.3 / v3 and SystemLawCodec
- What it is: `Spiralcore_Runtime.py` (v6.3, "Pydroid 3 & Desktop", 2,291 lines): continuous loop phase-locking Kuramoto time to `time.time()`, 3-adic carry/fold, complex phase "coupler", CA 184/110/30 with counterfactual complements, "physics greybox" image features, `SystemLawCodec` (256-bit block dedup + RLE with CA184 particle-conservation check), 8 MB memory card, 240.x.x.x/4 E8 router. `spiralcore.py` kernel is the reference for MECH-16.
- Where: SC `references/Spiralcore_Runtime.py`, `Spiralcore_v3_in_progress.py`, `references/spiralcore/spiralcore.py` (SHA `77076e19…`), `Spiralcore_Test6.pdf` ("Carry and the Coupler Mathematics … vector prediction for CA 184").
- Evidence: not executed (PROVENANCE: py_compile only).
- Status: superseded by the Rust port (MECH-16) for the transition slice; rest unused.
- Open: authorship of v6.3 (header does not name an author).

### MECH-spiralcore-31: SpiralCore v4 Coupler fail-closed edge contract (Lean monolith + blueprints)
- Aliases: "five demarcs, 17 faults", SPC7 codec, "8 MiB card", v3 = 14 faults (Talos blueprint).
- What it is: an edge contract: SNTP/NTS/PTP → Talos host → container → N=2 Kuramoto coupler (wrapped arc Δ = ((θ₂−θ₁+π) mod 2π) − π, dΔ/dt = Δω − 2K sin(Δ/2)); 1,024 × 8,192-byte card blocks; RAW bypass caps expansion at +56 B; decode ratio ≤ 32:1; TTL ≤ 7; Bell 2-of-6 symbols; ternary dual rail; CA 184/110/30; GA144 18-bit seam; H4 15×8 fibres.
- Where: uploads `f12bf0aa-SpiralCoreUnified_v4.lean.txt` (469 lines), `8b95ab9f-SpiralCore_v4_Coupler_Engineering_Blueprint.pdf` (8 pp.), `3d031d28-…Talos_Linux_Demarc_Blueprint.html`, `b326c297-spiralcore_v4_3d_visualizer.html`.
- Evidence: Lean — VERIFIED-CODE by reading: no imports, 4 theorems (`raw_bypass_caps_expansion`, `admit_implies_bounded_decode`, `superblock_never_hits_carryover` by `omega`; `spiralcore_v4_monolith_sound : wholeMonolithLadder = true` by `decide`), comment-aware scan finds no `sorry`/`axiom`/`native_decide`. Not compiled (no toolchain). Survey's Python port of the ladder evaluated true (CA110 t=7: 245 vs 0; envelope ratio 54272/4096 = 13.25). PDF claims (25 KB zero-malloc C11 binary, JSON telemetry 0.135× in 422.8 µs, source 0.979×, random 1.001×) — UNVERIFIED (no C source or logs supplied). The PDF itself labels Kuramoto/PIFSO rows "DISCRETE GATE".
- Baseline: v8 Python (asserted 1.135× on random hashes).
- Status: proposed (hardware not built; "silicon not fabricated").
- What went wrong: "17 faults halt fail-closed" holds by construction (each fault injects the exact value its guard rejects; `evalCrossConnect` takes no data input) — a wiring regression test, not a robustness theorem; `admitEnvelope` trusts the declared size, so zip-bomb protection depends on a decoder that is not defined in Lean (survey §6; confirmed by reading). The cited N=2 premise ("Kuramoto fails at N=2", Johnson 2025, SC `references/Field-based Correction To The Kuramoto Model At N 2.pdf`) is questionable: standard N=2 Kuramoto has the textbook locking condition |Δω| ≤ K (inferred, mathematical).
- Open: authorship of the v4 uploads; existence of `spiralcore_v4_edge.c`.

### MECH-spiralcore-32: Pin-83 workbench, 600-cell "switch fabric" and Coupling Joint
- What it is: 120 H4 icosians as a 600-cell graph computed in Z[√5] (720 edges, degree 12, diameter 5); 15 Q₈-cosets × 8 (2I ⊃ Q₈, a Sylow-2 subgroup; 120/8 = 15); all 1,440 directed edges cross between cosets; declared bijection of 118 elements onto icosians (seed 83 mod 120, 83/84 controls, "DECLARED_ASSIGNMENT_NO_CHEMICAL_EQUIVALENCE_CLAIM"); Fm-255 spectroscopy reference; symbolic IP overlay; Coupling Joint load tester.
- Where: https://spiralcore-cpu.netlify.app/ = upload `e4e9f11a-…Pin-83_Unified_Workbench.html`; https://spiralcore-coupler-osi-stack.netlify.app/ = upload `4fe18476-…Heterogeneous_Coupling_Joint_Blueprint.html`.
- Evidence: 600-cell counts are standard facts; the inter-coset-edge claim is consistent (intra-coset inner products ∈ {0, ±1}, edges need φ/2) — DOC-CLAIM, plausible. Coupling Joint gate count inconsistent on the live page: nav "20", banner "15 / 15", suite "18 / 18"; "Fault 2" listed twice (WebFetch 13 Dec).
- Status: proposed concept visuals; not relevant to R4 except the 15 × 8 coset structure (an H4 analogue of MECH-02's 15 × 16 frames on E8).
- Open: whether the 15-fibre coincidence between E8 frames (MECH-02) and H4 Q₈-cosets is intended as one structure (both give "15" but different groups; anti-numerology section on the joint page warns against such echoes).

### Part D — shannon

### MECH-spiralcore-33: Lean-certified recursive-product lower bound Θ(C₇) ≥ 3.258840066218353
- Aliases: "Wave 26", `shannon_capacity_c7_lower_w26`, `m340Card_w26`; Tier I.
- What it is: an explicit independent set of size m₃₄₀ (175 decimal digits) in C₇^⊠340, built by heterogeneous Gao-style recursive products of weighted "(Σ₇, sep)-realisations" — base realisations `baseR5` (5-D), `R10A` (10-D), `R15_JJ_w2b` (15-D) — combined with a 4-state `Vec4` signature monoid, `C21` three-factor blocks and `hetGao` products, slots of dimension 40 + 75 + 55 (…) summing to 340. Then Θ ≥ α(C₇^⊠340)^{1/340} ≥ m^{1/340} ≥ 3258840066218353/10¹⁵, the last step by kernel evaluation of 3258840066218353³⁴⁰ ≤ 10^{15·340}·m (`nat_pow_le_of_ble rfl`); sharpness lemma shows the next numerator fails. Definitions are textbook (`strongPowPi` on `Fin d → V`, `shannonCapacity` = sup, Fekete limit proved).
- Problem: improve the lower bound on Shannon's 1956 open problem (smallest unresolved graph).
- Where: SH `ShannonC7/Wave26Lower.lean:1-24,2095-2170`, `ShannonC7/Defs.lean:106-122,277`, `ShannonC7/Main.lean:110`; paper `arxiv_paper_c7_lower_v2/main.tex:53-62`; commit `0e83896` (2026-12-05).
- Evidence: VERIFIED-CODE by reading (statement and final steps); comment-aware scan of 59 `ShannonC7/*.lean` files (118,956 lines; 19,954 theorem/lemma declarations at line start vs README "20,010") finds 0 `sorry`/`native_decide`/`admit`/`axiom`/`extern`/`partial`. **Not compiled here** (`lake build` + `scripts/verify_axioms.sh` not run). Prior record checked: Tandon, arXiv:2608.30273 (31 Aug 2026), Θ(C₇) ≥ 3.25883262 from C₇^⊠500 — VERIFIED (arXiv page). Other cited records (Itty et al. 2607.21517; Gao 2607.27869; Buys–Polak–Zuiddam 2607.29681) not checked.
- Baseline: Polak–Schrijver 367^{1/5} ≈ 3.2578 (2018); Tandon 3.25883262 (2026).
- Status: live (Tier I). Tier II: a 700-coordinate construction 3.258840754746…, replayed with external Ahmed/Sparks certificates, not merged into `ShannonC7/` (SH `RESULTS.md` §1 note).
- Dates: started 26 Nov 2026 from an agent request ("What is the Shannon capacity of a 7-cycle? Discover the exact proof in lean4", SH `notes/ORIGINAL_REQUEST.md`); Wave 26 on 5 Dec; last commit 12 Dec (271 commits).
- Why kept: strict improvement over the published record with a kernel-checkable certificate.
- What went wrong: the improvement technique is the same recursive family as the cited AI-assisted literature (incremental, not a new method; inferred); README register ("HISTORIC FIRST-EVER", "shatters", "100% CERTIFIED!") undermines credibility; 730 MB repo with 22 MB Lean files; the forensic audit (11 Dec) itself records "five systemic methodological corruptions" in earlier agent campaigns (premature kill-switches, arbitrary compute caps, over-broad bans).
- Open: clean `lake build`/axiom audit on HEAD; arXiv submission plan.

### MECH-spiralcore-34: Certified upper bound and obstruction theorems for Θ(C₇)
- What it is: Θ(C₇) ≤ ϑ(C₇) = 7cos(π/7)/(1+cos(π/7)) via a rank-4 Fourier sum-of-squares Lovász certificate closed under Kronecker products; minimal cubic t³+7t²−49t+49 = 0, rational enclosure < 3317667207395/10¹²; ϑ(C₇)^d ∉ Q ⇒ α^{1/d} < ϑ strictly; Θ(C₅) = √5; α(C₇^⊠d) exact for d ≤ 3 (3, 10, 33) and sandwiches for d = 4, 5; Θ(C₇) equals L∞ unit-cube packing capacity on (R/3.5Z)^d; many "collapse" theorems showing classes of submultiplicative bounds cannot beat ϑ.
- Where: SH `ShannonC7/LovaszC7.lean`, `CubicBounds.lean`, `Haemers.lean`, `StructuralBounds.lean`, `ContinuousTorusAndCatalytic.lean`, `Stage23C2.lean` (research prototype).
- Evidence: DOC-CLAIM + hygiene scan (as MECH-33). Not compiled.
- Status: live. The gap [3.25884, 3.31767] remains open; no claim of equality either way.

### MECH-spiralcore-35: Agent-run research process with tiered verification
- What it is: autonomous multi-model campaigns ("Chairs": Gemini, Claude Opus 5.5; ~33 research campaign dirs, ~150 stages), with Tier I (pure Lean kernel, axiom whitelist {propext, Classical.choice, Quot.sound}, parser-based fail-closed command whitelist in `scripts/verify_axioms.sh`), Tier II (exact-integer witnesses replayed independently), Tier III/IV heuristics; `verify/` E2E suite; cross-family adversarial audits per stage (e.g. Stage 32: 22 claims, 16 PASS, 5 PASS WITH REPAIR, 1 FAIL→HEURISTIC).
- Where: SH `scripts/verify_axioms.sh`, `verify/`, `research/stage*/`, `docs/archive/`.
- Evidence: process artifacts present; outcomes DOC-CLAIM.
- Status: live.
- Relevance to R4: the Tier I/II separation and axiom whitelist are a reusable template for R4's own claims (survey §3).

## 4. Results table

| # | Metric | Value | Baseline | Line / mechanism | Date | Source | Class |
|---|---|---|---|---|---|---|---|
| R1 | Cl(0,6) bivector group order; E8 orbits | 64; 15 orbits × 16; stabiliser 4 | — | MECH-02 | recomputed 13 Dec | `/home/user/scripts/spiralcore/e8_cl06.py`; SC `spiralcore_operator.rs` | VERIFIED-CODE |
| R2 | Labelled records / distinct directed pairs | 3,600 / 2,580 | — | MECH-02/28 | recomputed | same; v69 page | VERIFIED |
| R3 | Orbit inner products | {0 ×224, −2 ×16}: orthogonal frame | — | MECH-02 | recomputed | script | VERIFIED |
| R4 | Starling tree hit rate / recall | 0.99, 0.68, 0.90 / 0.031, 0.615, 0.340 (mean 0.329) | bar 0.85 / 0.54; softmax recall 0.999; ring 0.241 | MECH-06 | 12 Oct 2026 | SC `archive/labs/starling-tree-2026-10-12/README.md` | DOC-CLAIM |
| R5 | Finite CUDA controls, float FBS | 18/18; peak 9,274 MiB | — | MECH-04 | 13 Oct | SC `archive/labs/rung0-complete-path-2026-10-13/README.md` | DOC-CLAIM |
| R6 | Integer driver forward time | 37.84 ms route / 40.58 ms flock; proposal 3.9 s; ~17.8 h/sweep (est.) | — | MECH-05 | 14 Oct | SC `archive/labs/discrete-driver-cost-2026-10-13/README.md` | DOC-CLAIM / UNVERIFIED (est.) |
| R7 | A2 pilot top-8 / top-1 / loss numerator | 173→1,169 / 17→82 / 13,816,032→13,884,032 (rose) | ckpt 0 | MECH-05 | 14 Oct | SC `archive/labs/a2-pilot-2026-10-14/README.md` | DOC-CLAIM |
| R8 | K16 top-1 / top-8 / admitted (A s1, A s2) | 65, 463 / 547, 1,295 / 2,237, 3,167 | bars 1,941 / 4,775 / 4,894; DEV 14,287 | MECH-05 | 19 Oct | SC `docs/labs/k16-outcome-call-2026-10-19/README.md` | VERIFIED-LOG (hash-pinned) |
| R9 | K16 R occupancy | 20, 19 cells; ~3,400/4,096 tokens admitted per row | A 209, 192 | MECH-05 | 19 Oct | same | VERIFIED-LOG |
| R10 | Secant descent ΔL (seed 1, 2) | +0.067059, +0.104003 | zero-credit 0; random-refit +0.023534, −0.019526; noise 0.043060 | MECH-07 | 25 Oct | SC `docs/labs/r-secant-surrogate-descent/README.md` | DOC-CLAIM |
| R11 | Full-rung float sheet | learned routing lost to frozen random on top-1 8/8 (by 1,851–5,098 rows); identity transport lowest loss 4/4; DEV loss 2.65–2.85→1.80–1.93 | frozen queries, identity, 2-atom | MECH-04 | 26 Oct | SC `docs/labs/spiralcore-fbs-offline-float-sheet/README.md` | DOC-CLAIM |
| R12 | Float FBS throughput | train 20,643–23,929 tok/s; eval 127,123–134,225 tok/s; decode 109–140 tok/s (RTX 5090) | — | MECH-04 | 26 Oct | same | DOC-CLAIM |
| R13 | Object gateway captured IP bytes / CPU / completion | 33,946,691 B / 1.955 s / 31.038 s | prepared whole zstd 58,149,609 B / 2.471 s / 49.862 s | MECH-18/20 | 2 Nov (`30792f17`) | SC `docs/network/cpu-conscious-results-2026-11-02.md`, `evidence/2026-11-02-cpu-conscious/analysis.json` | VERIFIED-LOG |
| R14 | Combined vs prepared zstd (shaped mixed) | −58.26% IP bytes, −38.08% CPU, −52.65% elapsed | prepared zstd | MECH-18 | 2 Nov | ledger SC-NET-003 | VERIFIED-LOG (ledger) |
| R15 | TUN tunnel 80 ms/10 Mbit/s | raw 62,681,599 B / 46.953 s; zstd 28,472,420 / 20.540 s; fast zstd 28,034,434 / 20.653 s | raw | MECH-21 | 1 Nov (`9dd283ca`) | SC `docs/network/packet-selection-results-2026-11-01.md` | VERIFIED-LOG (README) |
| R16 | TUN local zstd | bytes −41.76/−41.84%; CPU +15.13/+16.41%; completion +16.07/+17.04% | raw | MECH-21 | 1 Nov | ledger SC-NET-001 | VERIFIED-LOG (ledger) |
| R17 | Broad WAN warm 32-byte edit (16 MiB) | 600 body B (−99.99643%); 1,594.6→237.1 ms | raw | MECH-15 | 29 Oct (`9dce4c57`) | SC `docs/network/broad-wan-results-2026-10-29.md` | VERIFIED-LOG |
| R18 | Large WAN localized edit | 16,814,026→600 B; elapsed 8.73×; CPU 3.17×; 30/30 wins | raw | MECH-15 | 29 Oct | ledger SC-WAN-002 | VERIFIED-LOG (ledger) |
| R19 | RuntimeV1 generated workloads | 747 / 766 body B (4,630 / 4,649 seeded) for 14,851,384 B; WAN elapsed 1.349× / 1.325× vs raw; zstd faster | raw, zstd | MECH-16 | 30 Oct | ledger SC-OPT-008 | VERIFIED-LOG (ledger) |
| R20 | Installed MVM canonical bytes / lifecycle (Firecracker) | Combined 62,491,548 B / 6.39 s | whole-zstd 107,301,660 B / 8.81 s | MECH-22 | 3 Nov | SC `docs/network/installed-supervisor-results-2026-11-03.md` (via README) | VERIFIED-LOG (README) |
| R21 | Installed MVM (HVF) | 62,546,739 B / 16.37 s | 107,276,257 B / 30.04 s | MECH-22 | 3 Nov | same | VERIFIED-LOG (README) |
| R22 | Durable mailbox sustained | 2,049 transfers; 526,593 B read back; median 1.764 s, p95 1.878 s; 3,588.550 s | first trial stopped at 1,480 | MECH-22 | 12 Nov | SC `docs/network/evidence/2026-11-12-paired-mailbox/sender-ordinal/native-2049-checkpoint.json` | VERIFIED-LOG |
| R23 | Warm repeat 4 KiB, two installed guests | Object-v1 4,658→190 B; vsock 481,989→124,813 B (−74.1%); sealed 63,610→14,170 B (−77.7%) | cold | MECH-22 | 12 Nov | SC `.../paired-durable-native/native-object/README.md` | VERIFIED-LOG (README) |
| R24 | Windows FlowMux 64 MiB each way | 187.972 / 153.280 / 144.730 s (Server 2022 / 2025 / Win11 ARM64) | — | MECH-23 | 12 Nov | SC `docs/network/evidence/2026-11-12-windows-ordered-stream/README.md` | VERIFIED-LOG (README) |
| R25 | Hardware SHA-256 CPU ratio | 2.104×, 3.669×, 1.413× (8/8 wins each) | software SHA | MECH-19 | 29 Oct | ledger SC-OPT-003 | VERIFIED-LOG (ledger) |
| R26 | UOROBJ01 verify_series | 20 checks 4,425 B ~0.6 s (cross-machine); 200 checks 44,205 B 0.225 s | — | MECH-14 | Oct 2026 | SC `crates/uor-r4-object-store/PROTOCOL.md` §7 | DOC-CLAIM |
| R27 | Warm-cache prototype warm identity | 138 B (4 KiB–4 MiB seeds); emulated 120 ms RTT 1 MiB cold 159.5 ms / warm 122.1 ms | cold | MECH-26 | 19 Oct | SC `projects/spiralcore/warm-cache/PROTOTYPE_RESULTS.md` | DOC-CLAIM (loopback) |
| R28 | v4 Coupler payload ratios | JSON 0.135× in 422.8 µs; source 0.979×; random 1.001× | v8 Python 1.135× random | MECH-31 | 11 Dec | upload PDF | UNVERIFIED |
| R29 | v4 Lean monolith | 4 theorems, 0 escapes, 469 lines | — | MECH-31 | Dec | upload `.lean.txt` | VERIFIED-CODE (not compiled) |
| R30 | Θ(C₇) lower bound (Tier I) | ≥ 3.258840066218353 (d = 340) | Tandon 3.25883262 (d = 500) | MECH-33 | 5 Dec | SH `ShannonC7/Wave26Lower.lean:2147`; arXiv:2608.30273 | VERIFIED-CODE (read, not built) |
| R31 | Θ(C₇) lower bound (Tier II) | ≥ 3.258840754746108… (700 coords) | Tier I | MECH-33 | 12 Dec | SH `README.md` | DOC-CLAIM |
| R32 | Θ(C₇) upper bound | ≤ ϑ(C₇) < 3.317667207395 | — | MECH-34 | Dec | SH `ShannonC7/LovaszC7.lean`, `CubicBounds.lean` | DOC-CLAIM |
| R33 | α(C₇^⊠d) | 3, 10, 33 exact (d=1–3); 108–114, 367–399 (d=4,5); ≥ 18,184,849,857 (d=20) | — | MECH-34 | Dec | SH `README.md` dashboard | DOC-CLAIM |
| R34 | Θ(C̄₇) lower bound | ≥ 2.056599295491104 (d = 6144) | Bohman–Holzman 17^{1/4} ≈ 2.0305 | MECH-34 | Dec | SH `ShannonC7/Stage20Records.lean` | DOC-CLAIM |
| R35 | shannon Lean hygiene | 59 files, 118,956 lines, 19,954 decls, 0 escapes in code | README 74 files / 20,010 | MECH-33 | 13 Dec | `/home/user/scripts/spiralcore/leanhyg.py` | VERIFIED (scan) |

## 5. Decisions and pivots

| Date | Decision | Reason (quoted) | Source |
|---|---|---|---|
| 13 Sep 2026 | Owner supplies SpiralCore v68 HTML and Atomic Ternary FBS r3.1 PDF to uor-r4 | references, "consulted … not active model components" | SC `projects/spiralcore/v68/README.md` |
| 9 Oct | KEEP SpiralCore finite E8 action machinery; NOT YET PROMOTED as model integration | exact, but "does not establish that replacing H4 transport solves the emission failure" | SC `archive/labs/spiralcore-live-review-2026-10-09/README.md` |
| 9 Oct | Reject Mark (N3mesis) octonion substrate orientation | fails alternativity, (e₁+e₂)(e₄+e₇)=0 | SC `archive/labs/octonion-substrate-review-2026-10-09/README.md` |
| ~12 Oct | PR #2279: replace dense quaternion contraction with SpiralCore BFS + FBS ("owner request: remove the dense quaternion contraction too, use both supplied mechanisms together") | D25/D30 no dense matmul | SC `archive/labs/spiralcore-fbs-projection-2026-10-12/README.md` |
| 13 Oct | D32: no floating-point model computation incl. learning; S1/S2 float preserved inactive; integer successor (#2379) | "Casey's architectural contract is geometry-preserving E8 transport through SpiralCore; FBS supplies binding/routing structure" | SC `archive/labs/s1-s2-float-preservation-2026-10-13/README.md` |
| 13 Oct | D29: compiled module split, no NVRTC | "no banned mechanism in any compiled or loaded module" | SC `archive/labs/d29-module-split-2026-10-13/README.md` |
| 14 Oct | SpiralCore attention: NOT YET PROMOTED; independent review REVISE into four items | "There is no migration to decide" | SC `archive/labs/spiralcore-attention-independent-review-2026-10-14/README.md` |
| 17–18 Oct | Merge standalone wire transport into uor-r4 as side exploration | owner request | SC `docs/labs/spiralcore-wire-side-2026-10-18/README.md` |
| 19 Oct | K16 call: OCCUPANCY_COLLAPSE_TRIGGERED, no KEEP; next = injective attention test (D39) | configuration negatives (D22) | SC `docs/labs/k16-outcome-call-2026-10-19/README.md` |
| 25–26 Oct | D37 allows float in offline training only; FBS float sheet run; float stays READY, integer ACTIVE | "A negative for this configuration only" | SC `docs/loop/tasks/spiralcore-fbs-offline-float-sheet/claude-119/REPORT.md` |
| 26 Oct | Export SpiralCore material from uor-r4@b1b1ef6f into R4-Laboratories/SpiralCore; made public at owner request | curated snapshot, 344 files | SC `PROVENANCE.md` |
| 28 Oct | Import model-independent object store as standalone crate | owner authorised | SC `PROVENANCE.md` |
| 30 Oct | Make the ternary/Kuramoto/CA runtime central to transfer (RuntimeV1) | "The owner requested that the existing … runtime be central" | SC `PROVENANCE.md`; `docs/specs/2026-10-30-shared-runtime-design.md` |
| 2 Nov | Exhaustive Combined stays default; CPU-conscious opt-in | CPU-conscious can miss smaller encodings | ledger SC-NET-007 |
| 3 Nov | Delivery goal = complete MVM networking contribution for Ari (#42 authority) | "user-confirmed delivery goal … supersedes a next-milestone-only interpretation" | SC `docs/plans/2026-11-03-ari-delivery.md` |
| 13 Nov | Follow MVM maintainers: no new upstream PR during queue drain; FlowMux sole egress; Ari owns replacement PR #5474 | maintainer feedback | SC `docs/network/mvm-upstream-2026-11-13.md` |
| 26 Nov | shannon started from agent request | "Discover the exact proof in lean4" | SH `notes/ORIGINAL_REQUEST.md` |
| 11 Dec | shannon forensic reset: kill-switches and micro-caps abolished; Class A/B/C obstruction labels | earlier bans "disproved by physical results" | SH `README.md` |
| 12 Dec | shannon Stage 28 refocus: prune side graphs, quantum, 700-D patching | concentrate on C₇^⊠n directly | SH `README.md` |

## 6. What went wrong

1. **Transport without measured benefit (stated).** In the only full-rung learning comparison, identity transport had lower loss than the SpiralCore E8 transport and frozen random routes beat learned ones on top-1 8/8 (R11). The geometry is exact but unshown to carry useful information for language.
2. **Capacity never tested (stated).** One gathered atom per output block vs an all-input mix was never compared (SC `docs/mechanisms/spiralcore-fbs.md`). Inferred addition: within the anchor orbit the 15 bivectors reach only 9 distinct roots from a root and every root within 2 hops; the per-stage routing alphabet is small (16 roots × 64 states), and only 1 of 15 frames is used.
3. **Non-reproducible training (stated).** Trained routes changed by up to 2,212 top-1 rows between byte-identical builds; hypothesis: atomic adjoint accumulation flips hard choices — a deterministic backward is a prerequisite.
4. **Integer path failure modes (stated).** Initializer with 16 distinct vectors (A2 pilot); occupancy collapse under rank hinge (K16-R); admission collapse under nearest-address margin (K16-A); read parameters proposed only in 20 of 16,404 batches per pass.
5. **Name conflation (inferred, supported by sources).** "SpiralCore" = Wood's instrument, the Rust transfer library, and the v4 coupler; their networking vocabulary (E8 "routes", "subnets", IPv4-shaped labels, 600-cell "switch fabric") is symbolic. The Rust library's README states the E8/routing work is "not automatically enabled routing mechanisms in the packet gateway", and the uor-r4 wire exploration used plain zlib.
6. **Compression wins are conditional (stated).** Savings come from receiver-held state (warm objects, checkpoints, schemas). RuntimeV1 wins only on data it generated; unrelated content loses bytes and CPU; TUN zstd slowed local links; canonical MVM envelopes inflate small messages (600 B → ~22.6 KB).
7. **Scope drift in the transfer repo (inferred).** After ~12 Nov work is almost entirely lifecycle/custody for an upstream VM project; WAN, concurrency, release and FIPS stayed open at the last commit (25 Nov).
8. **Over-claiming in the v4 Coupler and shannon prose (inferred).** "17 faults proved fail-closed" holds by construction; Kuramoto/H4/GA144 appear only as constants; shannon's README register contradicts its own sober Tier I/II discipline. The N=2 Kuramoto "failure" premise is mathematically doubtful.
9. **Identity fragmentation (stated + inferred).** Three hash identities (object-v1 SHA-256, UOROBJ01 BLAKE2b-96, HoloHub blake3) with no reconciliation.

## 7. Links to other groups

- **uor-r4 (UOR-Foundation/uor-r4)**: source of every `crates/uor-r4-*` file here (b1b1ef6f), D-decisions (D11, D18, D19, D22, D23, D25/D30, D29, D32, D33, D37, D39, D67/D68), mechanism board, prime_route_attention / PrimeRegistry (MECH-08), PrimeZeta codebook, H4/icosian transport (contrast with MECH-02), Hamilton gates. MECH-01..07, 10, 14 feed it.
- **R4 studio / Lexlean-r4 / browser runtime**: MECH-14 (UOROBJ01) is the candidate weight/shard store; MECH-13/15 warm deltas for model updates; no browser carrier exists (QUIC/TUN/vsock only).
- **MVM (tinylabscom/mvm, Casey-allard/mvm fork)**: MECH-22/23/24; Ari as upstream owner.
- **HoloHub / Hologram Technologies**: possible verified weight distribution (survey; not in this slice's repos).
- **UOR addressing (uor-addr)**: identity reconciliation question (§6.9).
- **History / Zenodo group**: Wood's Zenodo 10.5281/zenodo.24395044; Casey's Zenodo papers are elsewhere (not in this slice).
- **UORC v0.3.0**: compared in SC `docs/research/2026-11-10-uorc-v0.3.0-comparison.md` (context model, frame dedup); no codec replaced.
- **shannon**: methodological link only (Tier I/II, axiom whitelist); thematic link via Lovász ϑ (orthonormal representations on spheres).

## 8. Glossary additions

| Term | Definition | First-use source |
|---|---|---|
| SpiralCore (geometry) | Wood's exact octonion/Cl(0,6)/E8 instrument; v63 convention in R4 | SC `docs/geometry/spiralcore.md` |
| SpiralCore (transfer) | R4-Laboratories Rust lossless object-transfer library | SC `README.md` |
| SpiralCore v4 Coupler | Dec 2026 five-demarc fail-closed edge contract | uploads |
| Fano cycles (v63) | (124)(235)(346)(457)(561)(672)(713) | `spiralcore_operator.rs:39` |
| Bivector B_ij | L_iL_j, signed permutation, B² = −I | `spiralcore_operator.rs:351` |
| Anchor orbit | 16-root orbit of (1,1,0⁶) under the 64-group; an orthogonal frame | `uor-r4-discrete/build.rs:232` |
| Frame (E8) | orbit of 16 roots = 8 orthogonal antipodal pairs; E8 = 15 frames | this report (MECH-02) |
| History / BFS action | ordered bivector sequence between roots; composed action | `spiralcore_fbs.rs` |
| FBS | the project's ternary binder tree ("Atomic Ternary FBS") | SC `docs/mechanisms/spiralcore-fbs.md` |
| Secant surrogate | root-edge credit for hard selection | same |
| Route read / flock read | integer reads walking the ternary tree / transporting kept payloads | SC `docs/geometry/spiralcore.md` |
| UOROBJ01 | ternary 32-byte content-addressed object manifest/store | SC `crates/uor-r4-object-store/PROTOCOL.md` |
| object-v1 / SCMOBJ01 | SpiralCore transfer frame and object identity | SC `docs/specs/spiralcore-v1.md` |
| Combined | exhaustive byte-first codec selection | SC `docs/network/optimization-ledger.md` |
| RuntimeV1 | ternary/Kuramoto/CA replay codec with exact residual | SC `docs/specs/2026-10-30-shared-runtime-design.md` |
| Warm object | object the scoped receiver has verified and acknowledged | SC `README.md` |
| Keyless relay | host forwards sealed MVM envelopes without message keys | SC `README.md` |
| Mailbox / FlowMux | MVM vsock services on ports 5257 / 5253 | SC `README.md` |
| Kuramoto Time | logical clock (level, epoch, phase bin, coherence) from an oscillator order parameter | SC `projects/spiralcore/warm-cache/KURAMOTO_TIME.md` |
| Demarc | boundary in the v4 coupler contract (five of them) | upload PDF |
| Tier I / Tier II (shannon) | pure-kernel Lean proof / independently replayed exact witness | SH `README.md` |
| (Σ₇, sep)-realisation | weighted structure used in recursive C₇ independent-set products | SH `arxiv_paper_c7_lower_v2/main.tex` |

## 9. Coverage

docs-index slice: SpiralCore 8,887; shannon 1,926.

| Folder | Count | Read fully | Skimmed (title + opening + status lines, scripted `heads.py`) | Sampled | Not read | Notes |
|---|---:|---:|---:|---:|---:|---|
| SC root (README, PROVENANCE, AGENTS, LICENSING, CONTRIBUTING) | 5 | 3 | 2 | — | 0 | |
| SC docs/network | 8,608 | 3 (`optimization-ledger.md` head + table, `broad-wan` head, `cpu-conscious` via evidence) | ~60 top-level result/decision docs by title | ~8 evidence READMEs/JSON spot-checked (2049 checkpoint, cpu-conscious analysis) | ~8,540 raw evidence files | Scripted census (`net.tsv`): 7,519 txt (receipts: tcpdump stats, build/rustc identities, plans, run ids), 601 md, 408 json; 126 evidence dirs dated 28 Oct–25 Nov; per-folder counts/bytes computed. Raw logs not read individually: near-identical receipts; headline numbers cross-checked in 3 places. |
| SC docs (non-network: specs 44, plans 58, api 18, labs 13, loop 13, harness 3, research 3, mechanisms 2, geometry 1, other 5) | 160 | 8 (geometry, both mechanisms, spiralcore-v1 parts, shared-runtime spec, K16, M6 head, ari plan) | 152 | — | 0 | |
| SC archive (labs 50, history 8, catalog, mechanisms) | 60 | 3 (live review, independent review §0, attention record headers) | 57 | — | 0 | |
| SC projects/spiralcore | 23 | 2 (README, PROTOTYPE_RESULTS parts) | 21 | — | 0 | |
| SC crates docs | 13 | 2 (object-store README, PROTOCOL) | 11 | — | 0 | Code read: `spiralcore_operator.rs` (key ranges), `discrete.cu` header/kernel list, `build.rs` ranges, `spiralcore_fbs.rs` header |
| SC tools | 8 | 0 | 8 | — | 0 | |
| SC references (PDFs) | 10 | 0 | 2 (first page: Johnson 2025, Test6) | — | 8 | PySR, Maxwell-demon, Dedekind, WOOT PDFs: external background, not mechanisms |
| shannon README, RESULTS, notes | 7 | 3 (README dashboard, RESULTS head, ORIGINAL_REQUEST) | 4 | — | 0 | |
| shannon papers (paper, arxiv_paper_c7_lower{,_v2}) | 9 | 1 (v2 abstract + refs) | — | — | 8 | |
| shannon docs, search, external | 20 | 0 | 2 (BREAKTHROUGHS, LEAN_VERIFICATION by grep) | — | 18 | |
| shannon research/ | 1,890 | 0 | 0 | 0 | 1,890 | Out of scope per brief (mechanism level); campaign logs/reports of agent stages |
| shannon Lean (not in docs-index) | 59 files | 1 (Wave26Lower key ranges) + Defs ranges | — | all 59 scanned for escapes | — | |
| Uploads | 7 | Lean (read), PDF v4 (pdftotext + grep) | 4 HTML via survey + live pages | — | spectral PDF (survey only) | |
| Sites | 4 | 4 (WebFetch, 13 Dec) | — | — | 0 | |

The spectral-property upload (Phys.org on Aponte et al., *Mathematics* 2026, DOI 10.3390/math14040593) is not a mechanism; the survey's assessment stands (property (ωπ) is vacuous in finite dimensions; relevant only to an infinite-dimensional formulation on L²(S³)/monopole harmonics).

## 10. Open questions for Casey

1. Which SpiralCore do you mean when you call it R4's networking protocol: the Rust object-transfer library, or the E8 "routing" vocabulary of the HTML instrument? The repo says the latter is not a packet-routing mechanism.
2. Does "R4 is a prime router" refer to the six-prime ↔ bivector chart (MECH-08), which R4's own code marks `NOT_ESTABLISHED` / metadata, or to something else (PrimeZeta, prime_route_attention)?
3. The capacity test (one transported atom per block vs all-input mix) and a deterministic backward: are these on the plan? They decide whether the SpiralCore projection is a model mechanism or only an exact parameterisation.
4. R4 uses one of the 15 E8 frames. Was using the frame index (15-way) or all 240 roots ever considered?
5. Authorship and source: who wrote the v4 Coupler uploads and `Spiralcore_Runtime.py` v6.3; does `spiralcore_v4_edge.c` exist?
6. Canonical artifact identity for R4 (UOROBJ01 BLAKE2b-96, object-v1 SHA-256, blake3/HoloHub, uor-addr)?
7. Is the MVM networking contribution (installed custody work, Nov) still a goal, and is the studio's in-browser runtime related to tinylabscom/mvm?
8. shannon: has `lake build` + `verify_axioms.sh` run clean on HEAD, and is the d = 340 bound being submitted? Its README register will hurt review.
9. Do you endorse the Johnson (2025) N=2 Kuramoto "failure" premise used by the v4 coupler? Standard N=2 Kuramoto locks for |Δω| ≤ K.
