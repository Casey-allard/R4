# Stage 3 ledger: ROUTING (ids L-ROUTING-NN)

Written 13 Dec 2026 by the Stage 3 routing agent. Read-only audit; nothing was run except my own analysis scripts in `/home/user/scripts/stage3-routing/` (`extract.py`, `window_sim.py`, `icosian.py`), which reimplement formulas and never import project code.

## 1. Scope

Everything that routes or addresses: the prime router in every form, Hopf-base angular sector routing and its K^0.572 law, the fibre phase α and the "Levi-Civita" term, the INC-0171/0173 Hopf expert gate, primorial-wheel prime transport and the base_gap router, zeta-phase prime vectors, product-of-primes keys and gcd composition, the prime-zeta codebook, uor-r4's geometric retrieval router (and its routing-vs-content bug), routed nearest-neighbour retrieval, the R4 H4 120-icosian router (hash, then learned ternary in UORL v8), the Hopf-MoE golden-ratio S³ router bias, tropical (max,+) routing, advertised content cells, SpiralCore BFS routes and FBS one-gather-per-block, address cells and admission, pair rows, exact memories addressed by keys, κ-labels / UOR-ADDR content addressing, and the object stores as "routing to memory".

Not in scope (other themes), except where they act as an address: attention reads (sparsemax, KV), spherical-harmonic memory as a learned store, weight quantization codebooks (only the gain–shape bridge is here), tokenizers, serving formats.

Inputs: 132 Stage 1 entries across 17 Stage 1 files (crosswalk below), Stage 2 `s2-origin.md`, `s2-oct-nov.md`, `s2-nov-dec.md`, session note `session_01AiFsqu5C3yHFA2K6SZSQfT.md`, survey notes 00/01/06, Casey's memory note on the R4 prime router (used only for his own framing; quoted as such). Checkouts used for re-verification (commit, date): AI-Research@0e8a4f5 (8 May), prime-router@c99589b (28 May), Prime-Analysis (r4-prime-router-wasm), UOR-Foundation/uor-r4@55cbc3b24 (12 Dec), Casey-allard/R4@7252cc3 (12 Dec).

Evidence classes as in PIPELINE.md. Re-checks: RECHECKED-OK / RECHECKED-DIFFERS. "INF" marks my inference.

## 2. Crosswalk (canonical id → source MECH ids)

| Canonical | Name | Source MECH ids |
|---|---|---|
| L-ROUTING-01 | Hyperbolic shell/sector router and its proxy harness | early-routing-01; early-routing-gapfill-06, -07, -08; prime-analysis-32 |
| L-ROUTING-02 | Hopf-base angular sector law (AMR / HAR) | early-routing-02; prime-analysis-24; knowledge-bases-01; early-routing-23 (thesis sentence) |
| L-ROUTING-03 | Fibre phase α and the "Levi-Civita" transport term | early-routing-03; prime-analysis-25 |
| L-ROUTING-04 | Occupancy law eff_buckets ≈ 2.957·K^0.572, COL_PERM control, purity, hardware proxy | early-routing-05, -08, -10; prime-analysis-26 |
| L-ROUTING-05 | Shells / radial routing | early-routing-06; early-routing-gapfill-05, -11 |
| L-ROUTING-06 | H⁴×H⁴ product field, complex route keys, tangent flow | early-routing-04; early-routing-gapfill-04; prime-analysis-34 |
| L-ROUTING-07 | Translated routed retrieval (routed kNN vs dense), recall repair, event translation, spectral route operator | early-routing-gapfill-01, -02, -03; early-routing-09 |
| L-ROUTING-08 | Fixed Hopf routing as an MoE gate in a trainable LM (INC-0171/0172/0173) and the paper's claim narrowing | early-routing-11, -12; uor-r4-archive-02; prime-analysis-24 (LM part), -38; knowledge-bases-01 (LM part) |
| L-ROUTING-09 | MUDBench geometric routed prompt engine | early-routing-gapfill-12; prime-analysis-37 |
| L-ROUTING-10 | Primorial-wheel prime transport, operator algebra, carrier test, toy tasks | early-routing-13, -15, -16; prime-analysis-29 |
| L-ROUTING-11 | base_gap + fallback router for agent memory | early-routing-14 |
| L-ROUTING-12 | Zeta-phase prime word vectors v_k = sin(γ_k ln p) | early-routing-17 (vector half); prime-analysis-30; knowledge-bases-02; core-02; uor-r4-archive-03; r4labs-25 |
| L-ROUTING-13 | Product-of-primes keys and gcd composition | early-routing-17 (key half); prime-analysis-31; uor-r4-code-19 (`prime_read`); lexlean-r4-22 (PrimeAddress); r4labs-19 (gcd read); core-22 (address form) |
| L-ROUTING-14 | Session hypersphere state and window ("expert") routing | early-routing-18; uor-r4-archive-01; prime-analysis-30 (routing half) |
| L-ROUTING-15 | 6k±1 Hex-Hive addressing and the "Deterministic Collision Avoidance" theorem | early-routing-20; prime-analysis-27; knowledge-bases-12 |
| L-ROUTING-16 | Identity-scoped routing, UOR attestation in the prime router, wasm-chat geometric core | early-routing-21, -22; prime-analysis-30 (control plane), -39 |
| L-ROUTING-17 | uor-r4 geometric router retrieval and the routing-vs-content category error | uor-r4-archive-06, -03 |
| L-ROUTING-18 | Hopf sector routing / transport in uor-r4 and the kept-fibre Hopf map | uor-r4-archive-07; core-18; uor-r4-code-15; uor-r4-loop-27; uor-r4-labs-28 (Hopf parts) |
| L-ROUTING-19 | Tropical (max,+) route composition | uor-core-13 |
| L-ROUTING-20 | Causal S³ least-cost path attention over 2I, prime-route attention (ADR-0003, #958), golden radial bridge | uor-r4-archive-13, -14; uor-r4-gapfill-25; knowledge-bases-03 |
| L-ROUTING-21 | Prime-zeta codebook (P8) and zeta-ring / routed-zero probes | core-08; uor-r4-labs-12, -13; uor-r4-loop-28; lexlean-r4-18; uor-r4-archive-31; uor-r4-gapfill-28; r4labs-19 (zeta part); uor-r4-labs-28 (zeta ring) |
| L-ROUTING-22 | Address cells (A8) and the admission head (product address) | core-09, -10; uor-r4-labs-14 |
| L-ROUTING-23 | Advertised content cells, probe addressing, routed nearest-neighbour readout | uor-r4-gapfill-26; uor-r4-labs-03; r4labs-21; r4-10; uor-r4-archive-26 (D5 addressing contest) |
| L-ROUTING-24 | SpiralCore BFS routes, route read, six-prime chart, FBS one gather per block, learned FBS routing | spiralcore-03, -08; core-12, -15; lexlean-r4-09; uor-r4-labs-16 |
| L-ROUTING-25 | Pair experts and pair rows addressed by prime products | uor-r4-loop-13; core-43 |
| L-ROUTING-26 | Exact memories reached by a key: gcd sieve, turn memory, pointer key, Cl(0,6) slot address, computed-address rows | core-22, -23, -36; uor-r4-loop-11, -23, -24; uor-r4-labs-22; uor-r4-code-20; r4labs-20; lexlean-r4-22 (runtime half) |
| L-ROUTING-27 | R4 H4 "120-icosian" Top-2 router (hash, then learned ternary in v8) and the frozen rotor | r4-07, r4-04 |
| L-ROUTING-28 | R4 exact Clifford object store recall and R4's `uor://` labels | r4-09; r4-06 (related) |
| L-ROUTING-29 | Hopf-MoE golden-ratio S³ router bias | uor-r4-code-12, -13, -14; uor-r4-labs-10; knowledge-bases-09 |
| L-ROUTING-30 | κ-labels / UOR-ADDR content addressing (incl. composition, hash split) | uor-core-07, -08, -10; infra-16, -29, -37; prism-lexlean-17 |
| L-ROUTING-31 | Object stores and κ-addressed state and weights ("routing to memory") | spiralcore-13, -14, -20; uor-r4-code-21; core-28; lexlean-r4-06; hologram-research-06, -08, -18 |
| L-ROUTING-32 | PrismModel / `run_route` certified routes and uor-r4's router axis | uor-core-03; uor-r4-code-23 |
| L-ROUTING-33 | Product-level routers (Prism R4 route policy, semantic router, intent router, provider routing) | prism-lexlean-26, -28; infra-05; hologram-research-13 |
| L-ROUTING-34 | Riemannian-complex tangent transport and the naming of "R4" | prime-analysis-36, -17, -13 |
| L-ROUTING-35 | Gain–shape factorisation x = r·u: one object as quantizer, address and key | uor-r4-gapfill-20; early-routing-23 |

132 distinct source entries (a few split across two canonical entries) map to 35 canonical entries. Entries read and judged out of theme (kept out of the crosswalk): r4-05 (SH memory, attention theme), knowledge-bases-04/05/06 (quaternion transport and codebooks), uor-r4-gapfill-22/23/24 (2I lanes, golden-gate rotations), core-41/42 (holonomy lanes, golden shells), early-routing-19 (trigram generator).

## 3. Canonical entries

Common fields per entry: PIPELINE schema, then **Claims vs evidence**, **Lineage**, **Lesson**. Re-check marks refer to §3 rows and are collected in §5.

### Era A — geometric routing on a proxy (AI-Research, 5 Mar – 8 May 2026)

### L-ROUTING-01: Hyperbolic shell/sector router and its proxy harness
- Aliases: R0 (spherical k-means sectors), R5/R5A/R5B (`phase4d`), `hyperbolic_router_so8.py`, router-research harness, final-static route reuse, chart isometry.
- What it is: x ∈ Poincaré ball Bᵈ; v = log₀(x); z = R·diag(e^s)·v with R ∈ SO(d) (Cayley of a skew matrix) and optional per-radial-bin scales; shell = ⌊‖z‖/Δr⌋; sector = argmax_k ⟨z/‖z‖, C_k⟩ (k-means) or a polar/phase rule; one EMA memory per (shell, sector) bucket with loss-driven growth. Scored by a PTB/WikiText window-regression MSE, later retrieval candidate fraction and top-1.
- Problem: sublinear addressing (send a query to one small bucket instead of scanning memory), as an MoE/kNN substitute.
- Where: AI-Research `ai-router/router-research/hyperbolic_router_so8.py` (5,639 lines); `docs/PROJECT_CONTEXT.md`, `DECISIONS.md`; Prime-Analysis copy `research/routing-infrastructure/ai-router/router-research/`.
- Evidence: INC-0001…0008 phase4d vs k-means MSE 0.8246 vs 0.8356 at screen, reversed at finalize 0.8374 vs 0.8294 (DOC-CLAIM). Final-static training-route reuse (INC-0043) cut total 31.8 s → 15.9 s (DOC-CLAIM). Chart isometry runs all failed the runtime gate (chart optimisation 40 of 45 s, CTRL-0003). INC-0155: proxy MSE "insensitive to K and routing quality" (DOC-CLAIM).
- Baseline: R0 k-means sectors.
- Status: superseded by L-ROUTING-02 (10–14 Mar).
- Dates: 3–4 Mar (ChatGPT session, MacBook runs) → 5 Mar INC-0001 → 10 Mar.
- Why dropped: "Static shell and sector laws were too separable" (LEARNED_KNOWLEDGE); shells later shown inaccessible (L-ROUTING-05).
- Depends on / feeds: L-ROUTING-02, -05, -06, -07.
- What went wrong: ~150 increments were steered by an observable (proxy MSE) that INC-0155 later found blind to the router (INF from INC-0155). The final-static "2× runtime win" is a caching change any router can use (INF).
- Claims vs evidence: "phase4d beats k-means" — contradicted at finalize; the router-research README itself says "`sector_mode=kmeans` is generally stronger than `phase2`" (prime-analysis-32). Verdict: **contradicted**.
- Lineage: born in the 3 Mar 2026 ChatGPT session ("geometry as architecture routing structure itself") and the 4 Mar "hyperbolic route" (s2-origin); replaced by the Hopf coordinates on 10 Mar.
- Lesson: a routing experiment needs a metric that changes when the router changes; check that first (a shuffled-router run must move the metric).

### L-ROUTING-02: Hopf-base angular sector law (AMR / HAR)
- Aliases: `phase4d_hopf_base`, `phase4d_hopf_transport`, Angular Manifold Routing (AMR), Hopf Angular Routing (HAR), Geometric Routing Hypothesis, "INC-0169 algorithm".
- What it is: from the L2-normalised vector take four coordinates (a,b,c,d), z₁ = a+ib, z₂ = c+id. ρ₁ = |z₁|, ρ₂ = |z₂|, χ = arcsin(ρ₂/√(ρ₁²+ρ₂²)), θ₁ = atan2(b,a), θ₂ = atan2(d,c), base longitude δ = wrap(θ₁−θ₂), fibre phase α = wrap((θ₁+θ₂)/2). The Hopf base point h = (sin 2χ cos δ, sin 2χ sin δ, cos 2χ) ∈ S² does not depend on α. Sectors: (k_χ, k_δ, k_α) from `_allocate_bins(K)` (max product ≤ K, min spread; K = 64 → 4×4×4); χ binned in χ_u = sin²χ, which is equal-area on S² because the base height cos 2χ = 1 − 2 sin²χ is uniform under the area measure (Archimedes). Sector id = b_χ·k_δk_α + b_δ·k_α + b_α. No learned parameters; O(1) per token.
- Problem: a parameter-free router.
- Where: AI-Research `ai-router/router-research/_inc0171_analysis.py:126-189` (RECHECKED-OK); paper `ANGULAR_MANIFOLD_ROUTING_PAPER.md`, angular-routing `release_bundle/main.tex`; ports: uor-r4-wasm-chat `src/hopf_angular_routing.rs:279-375` (Q16 CORDIC), prime-router `server.py:248-323`, r4-prime-router-wasm (display only).
- Evidence: INC-0144 Hopf rel_diff 31.2% vs 100-D k-means 3.1% (DOC-CLAIM). Proxy dims (3,65,2,21) (INC-0170 json `phase4_dims`, RECHECKED-OK); LM dims (0,1,2,3) (`_inc0171_analysis.py:78`, RECHECKED-OK).
- Baseline: column-shuffled embeddings (L-ROUTING-04), k-means.
- Status: abandoned as an LM gate (L-ROUTING-08) and as a retrieval filter (L-ROUTING-18); survives as an idea for candidate shortlists.
- Dates: 10 Mar (RR-060/062) → frozen 14 Mar (INC-0169); Zenodo 19243034 on 27 Mar.
- Why kept: "Pure Hopf-aware routing repeatedly carries the cleanest routed-quality signal" (LEARNED_KNOWLEDGE).
- Depends on / feeds: L-ROUTING-03, -04, -08, -18; Casey's memory note calls this the core claim ("sublinear routing that exploits angular embedding non-uniformity via Hopf-base sector discretization").
- What went wrong: (1) the Hopf structure is put on an arbitrary coordinate 4-tuple, not on a canonical or learned ℂ² structure, so the choice of dims carries the effect; (2) the LM comment says "after PCA" but no PCA exists in the file (`grep -i pca` hits only that comment, RECHECKED-OK); (3) "Hopf beats k-means" is partly built into the metric, since k-means equalises occupancy by design (INF, INC-0144 notes it). New (INF, my derivation): α = (θ₁+θ₂)/2 is defined only mod π, because θ₁, θ₂ are angles mod 2π; binning α over (−π, π] therefore depends on the atan2 branch cut, so the "fibre phase" bin is not a function of the geometric fibre coordinate. This is the coordinate shadow of the fact that the Hopf bundle has no global section.
- Claims vs evidence: "fixed geometric routing replaces learned gating with < 10% PPL cost" (INC-0171) — **unsupported** (L-ROUTING-08); "sublinear compute" — **unsupported** (L-ROUTING-04 measures occupancy, not work); "embeddings are angularly non-uniform and a fixed map can expose it" — **supported** (the narrowed paper's thesis).
- Lineage: L-ROUTING-01 → this (10 Mar) → INC-0171 LM (26 Mar) → prime-router display (May) → uor-r4 sector routing #303 (31 Jul) → PARKED by D72 (24 Oct) → only a hashed S³ bias survives (L-ROUTING-29).
- Lesson: a fixed geometric partition is a hash unless the coordinates it bins carry structure the downstream computation needs; test it against a random partition with matched cell sizes.

### L-ROUTING-03: Fibre phase α and the "Levi-Civita" transport term
- Aliases: HOPF_TRANS, λ-transport, `transport_phase_shift`.
- What it is: α̃ = wrap(α + ½λ cos 2χ · δ), binned as the third sector axis; λ = 1 by default (`_inc0171_analysis.py:79,180`, RECHECKED-OK). In the wasm router λ = 0.70 + 0.60·(identity-digest byte)/255.
- Problem: a cheap intra-sector coordinate; a "geometry-induced" phase.
- Evidence: INC-0147 (K=75, seed 0) rel_diff base 46.0%, raw α 66.7%, λ=0.5 71.8%, λ=1 68.7%; λ1−λ0 = +2.0 pp inside the 5 pp noise rule (DOC-CLAIM). Verdict of the kill list: "raw fiber alpha … is the source of improvement, not the Levi-Civita correction".
- Status: correction term abandoned (13 Mar) but kept in the frozen law and the LM (λ = 1).
- What went wrong: α̃ − α = ½λ cos 2χ · δ is a deterministic shear of (α, δ); it relabels bin boundaries and adds no information, and no connection is integrated along any path, so "Levi-Civita" names a term, not a transport (INF). The +20 pp from adding α is mostly a third binning axis (finer partition, more concentration headroom) (INF).
- Claims vs evidence: "phase transport amplifies the hardware advantage by 1.5–2.4×" (INC-0165 restated in Prime-Analysis briefings) — **unsupported** (the measured effect of the transport term is +2 pp of an occupancy statistic, within noise); "the fibre phase is the live coordinate" (06-history "what carried over") — **partly** (it raises concentration; never shown to help a task).
- Lineage: INC-0063 (10–11 Mar) → INC-0147 (13 Mar) → frozen law → wasm router (identity-derived λ) → uor-r4 kept-fibre map (L-ROUTING-18).
- Lesson: name a geometric operation only when the code performs it (here: no path, no holonomy).

### L-ROUTING-04: Occupancy law eff_buckets ≈ 2.957·K^0.572, the COL_PERM control, purity, hardware proxy
- Aliases: "canonical routing law", "√K scaling", "sublinear compute", footprint law, LRU-16 hardware proxy.
- What it is: eff_buckets(K) = exp H(p), p the empirical occupancy of N tokens over K sectors. Fit (static PPMI-SVD proxy, L2, K = 25…400): ORIG 2.957·K^0.572 (R² 0.963), COL_PERM 1.664·K^0.814 (R² 0.993) (`_inc0170_analysis.py:12-13`, RECHECKED-OK). COL_PERM permutes each column independently across rows: marginals kept, correlations destroyed (`_inc0170_analysis.py:82-86`, RECHECKED-OK). Hardware proxy: simulated LRU-16 over bucket ids.
- Problem: show that routing cost grows sublinearly in K.
- Evidence: INC-0170 json (RECHECKED-DIFFERS from the "law"): N = 5,000 tokens; fit over K = 25…5,000 gives α = 0.657 (c = 2.07, R² 0.991) for ORIG and 0.816 for PERM; PERM/ORIG ratio 1.18 (K=25) → 2.80 (K=2,000) → 2.64 (K=5,000); measured eff_orig at K = 5,000 is 639 against the law's 386; the INC-0170 header predicted a 4.4× ratio at K = 5,000 (and misquotes its own formula as ~419 / ~1,840; the formula gives 386 / 1,707). At K ≥ 1,000 the measurement is sample-limited (5,000 tokens in up to 5,000 bins; a uniform distribution would fill only ~3,161 of 5,000 bins), so the large-K exponents are not a property of the router. Verdict recorded as KEEP because α moved < 0.10.
- Baseline: COL_PERM, Gaussian.
- Status: live as a descriptive fact about inputs; abandoned as a compute claim.
- Why kept (Casey, KILL_LIST_TRACKER §7): "The √K scaling is a direct consequence of Hopf-base angular sector discretization."
- What went wrong: (1) eff_buckets is occupancy entropy; each token still visits exactly one bucket, so it is not FLOPs, latency or energy (also uor-r4 #973); (2) dims (3,65,2,21) were chosen to maximise within-pair |corr| (0.915, 0.867) on x_train, then tested against a control that destroys correlation: concentrated ORIG angles and spread PERM angles follow from the selection, with nothing Hopf-specific (INF); (3) the paper calls PERM "randomly permuted sectors", which is the LM control, not this one: two controls share a name.
- Claims vs evidence: "routing compute scales K^0.50/K^0.572" — **contradicted** as compute, **supported** as occupancy on correlated dims only; "3.0–4.9× lower effective cost, 2.5–2.9× fewer LRU misses" — **untested on hardware** (simulation); "PT-X1000 … 1 Tbps M1 proxy" table (Prime R4 Router Research Report §7) — **unsupported**, no artefact (prime-analysis-26).
- Lineage: INC-0160…0170 (12–14 Mar) → Zenodo AMR §3 → prime-router report → Casey's memory note ("engineering sublinear compute").
- Lesson: an occupancy statistic is a property of the data and the partition, not a cost; select dims on one split and test on another, against a random rotation.

### L-ROUTING-05: Shells / radial routing
- Aliases: adaptive shell growth, φ³ shells, equal-H⁴-mass shells, fibre-balance multiplier, geodesic shell substitution.
- What it is: radial buckets by (chart or geodesic) radius, with Fibonacci/φ ladders; the multiplier that actually produced shells: r_eff = r·exp(g·div·(1 + b|β|) − c), β = (ρ₁−ρ₂)/(ρ₁+ρ₂) (a Hopf fibre-energy balance), shell = ⌊log1p(r_eff/Δr)/ln φ⌋.
- Evidence: INC-0011 g = 1.2 → 4.5 shells, MSE tied with R0 (0.0039451 vs 0.0039450); INC-0167 shells inaccessible (r_eff = 1.0 on L2-normalised input); INC-0168 forcing shells drops the Gini ratio 1.836 → 1.486; INC-0136/0137 geodesic variants KILL (DOC-CLAIM).
- Status: abandoned ("structural dead end", 13 Mar; excluded at INC-0169).
- What went wrong: on unit vectors every radius is equal, so a radial coordinate carries nothing; the week of "shell" work tuned an angular statistic (β) under a radial name (stated INC-0138).
- Claims vs evidence: "the shell-divergence idea is correct" (INC-0011) — **contradicted** (INC-0138, INC-0167).
- Lineage: φ-ladders (5–13 Mar) → dead → the radius returns in uor-r4 as the golden radial bridge (L-ROUTING-20) and in the review as the gain r of L-ROUTING-35, the one place where keeping the radius is measured to matter.
- Lesson: normalisation decides which coordinates exist; check invariants (‖x‖ = 1) before building on a coordinate.

### L-ROUTING-06: H⁴×H⁴ product field, complex route keys, tangent flow
- Aliases: `H4XH4_FIELD_A100/A150`, CPX8 complex key, `TXH4`, "Geometry Router" coupled field.
- What it is: a second hyperbolic factor F(x) ∈ H⁴ on another four dims (4,66,5,22), discretised into complex buckets K = K_base ⊕ K_field; a tangent-flow variant adds u ∈ TₓH⁴ from context change.
- Evidence: INC-0055 cand_frac 0.334 → 0.267; INC-0056 translated 0.351 → 0.210 at top-1 0.0468 → 0.0459 (dense 0.0487); INC-0050 TXH4 top-1 0.0320 vs H4XH4 0.0377 vs static 0.0276 (4 seeds) (DOC-CLAIM). INC-0110: every sparse arm "still carries a robust top-1 regression versus dense exact".
- Status: abandoned (deferred INC-0135, 12–13 Mar).
- What went wrong: decisions on top-1 differences of ~0.01 at 2–4 seeds on a metric whose ceiling is ~0.049 (INF).
- Claims vs evidence: "geometry pre-structures, a small operator does the fuzzy part" (prime-analysis-34) — **untested** as stated; the retrieval gains were "retrieval-search pruning, not route overhead" (INC-0110) — **supported**.
- Lineage: 6–13 Mar; conceptual parent of R4's split between exact addressing and a learned residual (INF).
- Lesson: candidate pruning bought by giving up top-1 is not a router win until it beats an ANN index at matched recall.

### L-ROUTING-07: Translated routed retrieval (routed kNN vs dense), recall repair, event translation, spectral route operator
- Aliases: `HOPF_RET_*`, bank/repeat ladders (Q, T), BF/SB backfill, R025–R075 rerank, `EVT_T070`, SBI score bias, Stage 5 Laplacian.
- What it is: route the query and the bank by the sector law, score only the query's bucket (plus complex keys), and compare offline/online/amortised cost and top-1 with dense exact retrieval; then patch recall (backfill, rerank), translate error-driven event gates into score biases, and measure label smoothness on a geometry-native graph Laplacian.
- Evidence (DOC-CLAIM): cold start always lost (INC-0048 15.9 s vs dense 0.94 s; INC-0049 offline build 9.69 s); crossovers only with warm caches or amortisation (INC-0076…0096, first "single-query crossover" Q01@T2500 with a persistent cache); route-only residency negative (T40000 34.7 s); every recall repair inert (±0.0002 top-1); SBI080 top-1 0.0524 vs dense +0.0004 at +0.0158 s; Laplacian low-frequency energy +40–77% but "structural rather than task-useful".
- Baseline: dense exact over all T items. No ANN (FAISS/HNSW) baseline exists (none found).
- Status: frozen 12 Mar as reference.
- What went wrong: ~85 increments optimised operating points (TAU, SBI, Q, T) of a fixed law; every arm, dense included, sits at top-1 ≈ 0.046–0.049, so quality comparisons could not discriminate (INF).
- Claims vs evidence: "geometric addressing beats brute force" — **contradicted** from cold, **partly** with warm caches (a cache, not geometry).
- Lineage: ancestor of uor-r4's bucket shortlists and of the sector filter in L-ROUTING-18.
- Lesson: compare a router with the best index you can buy, cold and warm, at matched recall.

### L-ROUTING-08: Fixed Hopf routing as an MoE gate in a trainable LM (INC-0171/0172/0173) and the claim narrowing
- What it is: 2-layer transformer (d = 128, 4 heads, vocab 5,000, seq 32, batch 64, 4,000 steps); FFN → 64 experts (128→128→128, GELU). Arms: BASELINE = softmax(W_g x) then argmax, expert output not multiplied by the gate, no auxiliary loss; HOPF = `hopf_sectors(normalize(x), 64)` on dims (0,1,2,3); PERMUTED = HOPF with a fixed permutation of the 64 sector ids. INC-0172 adds DENSE (Linear 128→512→128) and LEARNED_SPARSE (top-1 + Switch aux loss 1e-2·K·Σfᵢpᵢ).
- Where: `_inc0171_analysis.py:212-298` (RECHECKED-OK); `results/analysis/inc0171_lm_integration.json`, `inc0172_moe_substitution.json`, `inc0173_wt2_confirm.json` (RECHECKED-OK).
- Evidence (VERIFIED-LOG, re-read): PTB mean val PPL BASELINE 152.26 (seeds 154.09/150.43), HOPF 164.54 (165.20/163.88), PERMUTED 164.41 (164.96/163.86); eff_b 43.19/45.96/45.81; params 5,660,672 / 5,644,288 / 5,644,288 (difference 16,384 = 2 layers × 128 × 64 gate weights). WT2: 105.85 / 114.45 / 114.48, ratio 1.0813. INC-0172 (1 seed): DENSE 135.14 at 1,680,640 params; BASELINE 154.55; LEARNED_SPARSE 154.78 (eff_b 62.77); HOPF 165.59; PERMUTED 165.25.
- Baseline: as above.
- Status: claim withdrawn in effect (uor-r4 `archive/native_geometric_direction_review_973.md`); narrowed paper text puts the null first.
- Why kept at the time: "The primary publication claim — that fixed geometric routing replaces learned gating with < 10% PPL cost — is confirmed" (INC_0171).
- What went wrong (RECHECKED-OK in code): (1) the BASELINE gate never gets a gradient — `top1 = weights.argmax(-1)`, `out[mask] = experts[k](xf[mask])`, no gate weighting, no aux loss — so it is a frozen random linear partition that moves only because x moves; (2) PERMUTED relabels sector ids with i.i.d.-initialised experts, which is the same partition up to a symmetry of the model, so HOPF ≈ PERMUTED is guaranteed by construction; (3) all three arms are fixed partitions; (4) DENSE beat every routed arm by 12–18% at 30% of their parameters; (5) "1.4× more efficient than dense" is K/eff_buckets, not work; (6) INC-0172's pre-registered REFINE (retry aux 1e-3 / 3e-2) was skipped and the study killed on 26 Mar as "wrong baseline" (commit 4c339b9).
- Claims vs evidence: "< 10% PPL cost vs learned gating" — **unsupported** (the learned gate was untrained); "Hopf co-adapts better than random" — **unsupported** (permutation is a symmetry); "Hopf routing is not measurably better than a randomly permuted fixed routing map" (narrowed paper) — **supported**; PTB "97.20 / 104.98 / 105.02" (Prime-Analysis PDF "Geometric Routing, Hopf, and Hex Hashing") — **contradicted** (no source; INC-0171 json is 152.26/164.54/164.41).
- Lineage: INC-0171 (26 Mar) → Zenodo 19243034 (27 Mar) → angular-routing preprints (29 Mar, 30 Apr) with the narrowing trail of 13 PDF builds → prime-router report Table 8 → uor-r4 #973 audit (Sep) → revived as a learned router with a hashed S³ bias in Hopf-MoE (L-ROUTING-29).
- Lesson: in a trainable model, downstream weights adapt to any fixed partition; the only meaningful control is a matched random partition plus a properly trained gate plus the dense model at matched parameters.

### L-ROUTING-09: MUDBench geometric routed prompt engine
- What it is: prompt layers (affordances, objectives, tick pressure, resources, multi-agent, persistence) assigned to Hopf sectors; top layer kept whole, next summarised, rest dropped.
- Where: AI-Research `MUDBench/`, `src/router_core/{canonical_angular_router.py, prompt_router.py}`, `docs/PROMPT_ENGINE_EVALUATION_NOTE.md`.
- Evidence (DOC-CLAIM, 20 Mar): gpt-4.1-mini baseline 0.60/0.65/0.80 across artifacts, hopf-base 0.65, hopf-trans 0.675–0.775; on gpt-4.1 "strong separation … did not hold up … ties in 2/3 replicates".
- Status: abandoned; MUDBench dormant since May.
- What went wrong: baseline spread (0.60–0.80) exceeds every routed difference (INF).
- Claims vs evidence: "geometric routing improves LLM performance under layered prompting" — **unsupported**.
- Lineage: Casey, 16 Mar: "my exact mindset … is what led me to this router idea"; Skymetrix org inactive.
- Lesson: measure run-to-run variance of the baseline before reading a routed difference.

### Era B — prime transport (AI-Research, Apr 2026)

### L-ROUTING-10: Primorial-wheel prime transport, operator algebra, carrier test, toy tasks
- What it is: wheel W_r = 2·3·5·7·∏q, orbit n(j) = 5 + 6j mod W_r; admissibility w_r(j) = 1 iff gcd(n(j)+a, W_r) = 1 for all tuplet offsets a; exact state j ↦ (base phase b mod 35, CRT fibre phase φ, depth r); finite-horizon spin σ_H = (b, w(j)…w(j+H−1)). Then six state operators on a torus/σ state chosen by a REINFORCE MLP for delayed recall, and a multi-harmonic "split transport" in which harmonics h ≥ 2 are preserved (ε = 1) as an exact memory.
- Where: AI-Research `prime_research_summary.md`, `docs/research/prime_transport_*.md`, `tools/`.
- Evidence (DOC-CLAIM): CRT/lift statements are standard number theory (sound). Reintegration v1 0.267/0.249/0.260/0.242 at D = 2/4/8/16 vs chance 0.25; "R⁴ restoration" with the τ₀ shortcut removed 0.2695 (chance); delayed retest full 1.000, last_only 1.000, no_last 0.258; carrier test: commit ecd7dc6 "FULLY TRAIN-FREE EXECUTION WORKS" then f91a21a "TRIVIAL CARRIER — all cases confirmed" (9 Apr).
- Status: abandoned (Apr 2026); vocabulary (base/fibre, carry, deficit angle) survives.
- What went wrong: every success found the answer in a shortcut (first or last position); the harmonic memory stores what was put in and computes nothing (stated by the carrier test).
- Claims vs evidence: "signal distributed along the geodesic path" (prime-router report §6; uor-r4 `archive/prime_router_geometric_context_evidence.md`) — **contradicted** by the cited table (last position alone gives 1.000).
- Lineage: Casey's 2024–Feb 2026 prime/wheel work → this (5–9 Apr) → L-ROUTING-11 → "prime router" name (23 May). The wheel's base/fibre is a CRT decomposition, not a fibration; sharing the vocabulary let wheel results be cited for S³ routing (INF).
- Lesson: the earliest instance of "harmonic components as an exact memory channel" and of its failure mode: an exact carrier is not a computation.

### L-ROUTING-11: base_gap + fallback router for agent memory
- What it is: stored state R_min = (b, φ, r, next_return_gap); key base_gap = (b, r, gap); fallback (b, spin_H); used as a MUDBench agent-memory router.
- Evidence (DOC-CLAIM): on exact prime-trace rows angular_hopf 7.8 keys, resolved 0.168; base_gap 153 keys, resolved 0.990; gap_only 0.999.
- Status: frozen 5 Apr as an "internal architecture demo".
- What went wrong: the benchmark routes prime traces with a key built from those traces' own state; uor-r4 #973: "a supplied next-return-gap field is not a free causal feature for a language model".
- Claims vs evidence: "prime transport beats angular Hopf routing" — **unsupported** (circular).
- Lineage: bridge from L-ROUTING-10 to the "prime router" framing (s2-origin: "the prime-transport routing decision of 5 Apr is the bridge").
- Lesson: a key that contains the answer is not a router.

### Era C — the prime router product (prime-router, r4-prime-router-wasm, uor-r4 Phase A; May – Jul 2026)

### L-ROUTING-12: Zeta-phase prime word vectors v_k = sin(γ_k ln p)
- Aliases: "zero-weight world model", "512-d prime vectors" ("sparse prime vectors" in uor-r4 history), R⁴ Tangent Space Router, `get_word_vector`, ancestor of `CodebookMode::PrimeZeta`.
- What it is: the vocabulary is sorted alphabetically and word w gets the rank-th prime p_w (prime-router `server.py:877-889`, RECHECKED-OK); in the wasm router each new word gets the next prime by arrival (`lib.rs:874-897`). v_k = sin(γ_k ln p), k = 1…512, γ_k the k-th zeta ordinate, normalised and scaled by 0.1 (`server.py:889-895`, RECHECKED-OK). Vectors are dense. With GloVe present, dims 0–49 are replaced by GloVe.
- Problem: training-free, deterministic codes for words.
- Evidence: no quantitative evaluation in prime-router or the wasm router. Later measurements: as token codes zeta phases "collide far more than a hash does"; as RoPE frequencies "no better than random sets, and they alias worse than 99% of random sets at N = 128" (cloud review 25 Sep, uor-r4-gapfill-28); zeta ablation without retraining full 86/96, zeta disabled 91/96 (same source); T9 zeta removal 36.2513% vs 36.2485% with (knowledge-bases-02).
- Baseline: none in the product; random frequency sets and hashes in the review.
- Status: superseded by the prime-zeta codebook (L-ROUTING-21).
- What went wrong: the prime is a fixed function of an arbitrary rank (alphabetical or arrival), so the phases encode identity, not meaning (uor-r4's own wording: "Primes are assigned by token id … the phases encode identity and not meaning"); sin(γ_k ln p) behaves as a pseudo-random code; adding a word re-numbers every later word in the alphabetical scheme (INF from `sorted(...)`).
- Claims vs evidence: "replaces the transformer MoE gating using sparse orthogonal projections" (prime-router DEFAULT_CORPUS) — **unsupported**; "zero-weight" — **contradicted** (GloVe, trigram transitions and an Ollama/Gemma voice supply the language; uor-r4 evidence note §4: "No token-level generation by geometry").
- Lineage: Feb 2026 ψ/zeta programme (zeta zeros as "referee") → prime-router (23 May) → Rust/WASM ports (9–10 Jun, uor-r4 PR #1, R4L origin snapshot) → uor-r4 core-02 "prime router (sparse prime vectors)" until 21 Jul → prime-zeta codebook (Oct) → R4's TS `codebook.ts` port (Dec).
- Lesson: an exact identity (a prime per token) is useful; a "spectral" vector built from it carries no more than the identity; prove it with a random-code control before giving it a semantic role.

### L-ROUTING-13: Product-of-primes keys and gcd composition
- Aliases: sentence prime product, Arithmetic Invariant Mapping (AIM), uor-addr-1 "Layer-2 Genesis", `prime_read`, PrimeAddress GCD sieve, n-let keys, semiprime experts.
- What it is: a set (or multiset) of tokens S is addressed by A(S) = ∏_{v∈S} p_v^{c_v}. By unique factorisation gcd(A, B) = ∏ p_v^{min(c_v, c'_v)} is exactly the shared multiset and A | B is set inclusion; lcm is union. Forms: prime-router sentence key with score 100·#{query primes dividing the key} + cos (`server.py:729-760`, RECHECKED-OK); wasm `u128` key with `saturating_mul` (`lib.rs:908`, RECHECKED-OK); AIM: shared meaning = gcd(W_A, W_B), MAC → prime identity, OTel trace ids as carriers (PDF, never built); uor-r4 `prime_read.rs` sorted sparse count tables with the equivalence pinned by tests (RECHECKED-OK; no non-test caller anywhere in the tree); lexlean-r4 `resolvePrimeAddress` by sorted-merge gcd; R4L `prime_read` gcd read.
- Problem: exact, training-free composition: share, contain, combine.
- Evidence: R4L gcd read exact only with unique primes (0.62 / 0.25 with shared pools) (r4labs-19, DOC-CLAIM); no LM result for any form.
- Status: mathematical core sound and live as code; never wired into a served model except as the pair-row address (L-ROUTING-25) and the sieve (L-ROUTING-26).
- What went wrong: (1) exact products do not fit fixed width: 128 bits hold ~8 primes near p_4096 = 38,873 (15.2 bits each) or ~9.6 four-digit primes, after which `saturating_mul` sticks at u128::MAX and long sentences collide (my arithmetic, RECHECKED-OK); AIM's fix (project through zeta frequencies into a fixed block) destroys the gcd property (INF); (2) the divisibility score is an inverted index over word ids with an integer encoding; the ×100 weight let it dominate retrieval for months (L-ROUTING-17).
- Claims vs evidence: "factorisation = composition, gcd = shared sub-object, primes = atoms" — **supported** (it is the fundamental theorem of arithmetic); "geometric resonance retrieval" — **partly** (the measured signal was lexical overlap).
- Lineage: AIM (May–Jul) → prime-router → uor-r4 `prime_route_attention.rs` (3,530 lines, semiprime experts e_t = p_{t−1}p_t, gcd(e_t, e_{t+1}) = p_t) → `prime_read.rs` → pair rows (Nov) → lexlean-r4 PrimeAddress → R4L prime read (25 Nov). This is the one place where "prime router" has an exact, defensible meaning.
- Lesson: primes give exact set algebra for free; the open engineering problem is width (use the factor list, not the product), and the open research problem is how a model forms the right key.

### L-ROUTING-14: Session hypersphere state and window ("expert") routing
- What it is: S = Σ v_w over query words; H ← normalise(γH + (1−γ)S), γ = 0.5, on S⁵¹¹ (the README says "Hopf S³"; the "4-D projection" is the norms of four 128-blocks). 16 log-spaced scale windows x ∈ [10⁴, 10⁶], each with an orthonormal basis Q of a design matrix e^{i γ_k ln x} over a band of ~152 zeta ordinates; the query goes to argmax_w ‖Qᵀy‖·(1 + bias_w), bias_w = (digest byte/255 − 0.5)·0.04 from the caller's identity hash (`server.py:450-462, 1717-1783`, RECHECKED-OK). The wasm router does the same over 16 windows of 32 coordinates and prints constant "eigenvalues" [0.05, 0.03, 0.01, 0.005, 0.002, 0, 0, 0] (`lib.rs:1084`, RECHECKED-OK).
- Problem: pick one of 16 "experts" and the grounding memory.
- Evidence: none in the repos. My replication (`window_sim.py`, re-implementing the formulas with the same constants and Odlyzko zeros): all 16 windows use only ordinates 265–512 (bands [265,417] … [436,512]); over 300 random 3–11-word queries the relative gap between the best and second window has median 0.45%, and is < 4% (the identity bias's full swing) in 100% of queries; for random identities the bias changes the routed window in 54% of (query, identity) pairs. REPLICATED-ANALYSIS (not a project run).
- Status: superseded (uor-r4 claim "some-true", 28 Jul).
- What went wrong: the windows are number-theoretic bases unrelated to text, their scores are nearly tied, and the caller's identity hash picks the window about half the time; uor-r4 #969 also found "its window router chose maximum projection norm … Hopf values were recorded after selection" (not the least-geodesic search the docs described).
- Claims vs evidence: "replaces MoE gating" — **contradicted**; "16 experts" — **unsupported** (no expert computes anything different; the window only sets metrics shown in the dashboard).
- Lineage: prime-router (May) → wasm router (Jun–Jul) → R4's `z256Popcount.ts` keeps the metric names (σ_Q, Λ, deficit angle) as telemetry over sparsemax weights.
- Lesson: when a router's scores are nearly tied, any small bias becomes the router; report the score margin distribution.

### L-ROUTING-15: 6k±1 Hex-Hive addressing and the "Deterministic Collision Avoidance" theorem
- What it is: node/MAC addresses restricted to primes p > 3 split into bands p ≡ ±1 (mod 6) ("orthogonal channels"); Theorem 2.2 (Zenodo 20091456; prime-router report §2): same-class primes differ by a multiple of 6, "guaranteeing non-intersecting orthogonal channels"; a "Macroscopic Stability Shelf" Λ = −log(1 − σ_Q) from a ψ-residual covariance.
- Evidence: none numeric (DOC-CLAIM); Z6 tables internally inconsistent (knowledge-bases-12).
- Status: never-run as networking; should be withdrawn or restated (06-history Q6; 00-plan item 10).
- What went wrong: the only proved statement is the definition of a residue class; "channel", "intersect" and "orthogonal" are never defined; distinct integers never collide as addresses anyway; Λ is a definition relabelled as a guarantee. The same paper writes the Hopf map as S³ → S²×S¹, false globally (π₁(S³) = 0, π₁(S²×S¹) = ℤ).
- Claims vs evidence: collision avoidance — **unsupported** (non sequitur); stability shelf — **unsupported**.
- Lineage: Casey's 2024 "6k±1 sieve" → Zenodo Z5 (9 May), Z6 (24 May) → prime-router report. Its sound residue (distinct primes are distinct, multiplicatively independent identities) is what κ-labels provide (L-ROUTING-30).
- Lesson: a theorem about addresses needs a model of traffic or paths; without one, it proves only arithmetic.

### L-ROUTING-16: Identity-scoped routing, UOR attestation in the prime router, wasm-chat geometric core
- What it is: identities normalised and hashed (sha256, sha3-256, blake3, keccak256, sha512, JCS canonical JSON) into UOR digests; `/api/uor/attest`, `/verify`; per-identity brain states and corpus shards; identity → "QIMC prime" and the window bias of L-ROUTING-14 (prime-router `server.py:65-140, 343-548`, PR #1 from afflom merged 23 May). The wasm router derives λ, χ-bin count and window biases from the SHA-256 uor-addr digest (`derive_uor_control_plane`, `lib.rs:2000-2015`, RECHECKED-OK) and mints a `Grounded` witness and uor-addr address per route. uor-r4-wasm-chat wraps a transformer with VSA binding, an 8-D E8 snap and CORDIC Hopf angles; its WebGPU tok/s are literals in `benchmark_geometric_core.rs:138-151`; `score_candidates_json` has no caller.
- Status: superseded; the UOR join point is live lineage (L-ROUTING-30/32).
- What went wrong: identity controls routing parameters, so two users get different routes for the same text by design; the attested witness certifies the computation of a hash-biased route, not its quality (INF). Wasm-chat claims E8 snapping "guarantees … zero-collision topological quantization" — false (a lattice quantiser is many-to-one).
- Claims vs evidence: "UOR-attested routing" — **supported** as attestation of the computation; "zero-collision" — **contradicted**; wasm-chat benchmarks — **unsupported** (hard-coded).
- Lineage: first place R4 and UOR meet in code (23 May): the router routes identity-addressed state. → uor-r4 founded 9–10 Jun "rebased under the official UOR framework".
- Lesson: attestation and identity are orthogonal to routing quality; keep them out of the routing decision unless the task is per-user.

### Era D — uor-r4 (Jul – Dec 2026)

### L-ROUTING-17: uor-r4 geometric router retrieval and the routing-vs-content category error
- What it is: sentence retrieval by cosine between a query vector and stored vectors (`retrieve_geometric_resonance`), originally plus the lexical term shared_count·100.
- Evidence (RECHECKED-OK, `archive/geometry_selfmatch_486.md`, `RESEARCH-2026-10-20.md:2008-2018`): querying with the exact stored sentence, its own vector ranked at the 0.4938 percentile of 46,342 candidates (chance) because the query came from the routing path and the store held content vectors; a content-built query gives self percentile 1.0000 and +9.42 sd separation; MRR 0.7179 → 0.8542 (weight unchanged), 0.8763 with the lexical term dropped; recall 0.9720 → 0.9900 (#490, #502). De-banding (#434) MRR 0.2348 → 0.8948 (VERIFIED-LOG per archive).
- Status: content-query path adopted (#490); lexical weight zero (#502); generator abandoned.
- What went wrong: a category error hidden for months by the ×100 lexical term; "the query was the wrong KIND of object, not the wrong shape".
- Claims vs evidence: earlier negatives #480/#484 — **superseded**; "geometric resonance retrieval works" — **supported** once query and store are the same kind of vector (then it is ordinary dense retrieval).
- Lineage: prime-router `find_most_resonant_sentence` → uor-r4 Phase A router (Jun–Aug) → retired with the core API change (#2345).
- Lesson: "routing" (which bucket) and "content" (what matches) are different vectors; a self-match test catches the confusion in one run.

### L-ROUTING-18: Hopf sector routing / transport in uor-r4 and the kept-fibre Hopf map
- What it is: block norms (later signed, Blake3-probed projections) → S³ → Hopf base sectors (8×8×8 = 512), used to filter retrieval; plus `hopf_metric.rs` (f64 and Q30 Hopf map, fibre phase, exact inverse, Fubini–Study distance) and the "kept fibre" invariant of the archived Geometric Intelligence Programme ("Projection is not deletion").
- Evidence (RECHECKED-OK in archive): #303: 7 of 512 sectors observed (1.4%); with non-negative inputs u_δ ∈ [0.25, 0.75] and u_α ∈ [0.5, 0.75] reach 4 and 2 of 8 bins, so ≤ 8·4·2 = 64 sectors are reachable (my derivation agrees). #306 signed projection: 7 → 43 of 512 under the D3 protocol. #430 at scale: A (signed) 456/512 vs B (magnitude shim) 16/512, sector-filtered MRR A 0.0045 vs B 0.0743, shuffled 0.0007; "sector agreement under A correlates with WORSE base MRR (0.0918 agree vs 0.2380 disagree)". The 16 Nov OMEE audit: both arms sit near chance for their occupancy (A 1/456 ≈ 0.0022, B 1/16 = 0.0625). The 2I check (`icosian.py`): the 120 icosians map to 30 points of S² with exactly 4 per fibre, and pairwise inner products take 9 values {0, ±½, ±(√5±1)/4, ±1} (RECHECKED-OK).
- Status: sector routing PARKED (D72, 24 Oct); kept-fibre map READY but its language test (#2825, 5-arm equal-byte design) held and never run; in uor-r4 `hopf_metric.rs` is referenced only by the historical `native_geometric` code and the core facade; the integer crate has its own `UnitS3Q30::hopf_project` used only for state marked "TELEMETRY-ONLY STATE (does NOT affect model outputs…)" (`uor-r4-integer/src/model.rs:4023`, RECHECKED-OK).
- What went wrong: uniform occupancy is the opposite of what retrieval needs; the flagship idea (keep the fibre) was never tested in the form the vision states.
- Claims vs evidence: "#306 improved the router" — **contradicted** (#430); "the Hopf map runs in integers" — **partly** (a Q30 version exists, unused by model lines; the docs correct their own claim); "S³ → S²×S¹" (R4 naming, vision text, Casey's memory note) — **contradicted** as a global statement (S³ is not S²×S¹; the fibre phase is only locally defined), uor-r4 docs say so correctly.
- Lineage: L-ROUTING-02 → uor-r4 T2 router (#303–#502, Jul–Aug) → D72 split (24 Oct) → R4 `w_rotor` S³ state (L-ROUTING-27) and Hopf-MoE hash (L-ROUTING-29).
- Lesson: the Hopf fibration has been used as a binning, a telemetry and a hash, never as a tested computation; the cheapest decisive experiment (#2825) is still on the shelf.

### L-ROUTING-19: Tropical (max,+) route composition
- What it is: uor-matmul `Trop<E>`: ⊗ = widening add, ⊕ = max, −∞ as pad and mask, argmax witness beside each value (`gemm_selected`, smallest-index ties); no depth growth in the accumulator. In R4 (#626): multi-hop route composition over the compiled forward-transition graph.
- Evidence (RECHECKED-OK, `archive/history/github-archive-2026-10-15/markdown/0626-*.md:89-95`): 5,000 held-out: NULL (root) 8.5701 bits/token, top-1 0.0620 (reproduces #457 floor); 1-hop 14.5113 / 0.0044; 2-hop 14.5171 / 0.0044; deranged 16.9093 / 0.0044; gate (+0.02 top-1) failed; "both tropical arms fall ~5.9 bits BELOW the unigram floor".
- Status: dormant in R4 (12 Aug); live in uor-matmul.
- What went wrong: the semiring worked; the transition graph it composed carried no token signal (its offset was token-independent and argmax-neutral, stated in `tropical_2hop_626.rs`).
- Claims vs evidence: "where a transformer's selection lives once the softmax is gone" (README) — **supported** as mathematics (max = β→∞ limit of log-sum-exp), **contradicted** as a routing result on this graph.
- Lineage: uor-matmul (Jul) → R4 #621/#622 adoption (11–12 Aug) → #626 negative; related to f1's ℝ_max Kleene-star "characteristic-1 content address" (uor-core-18).
- Lesson: a correct operator applied to a graph with no signal returns no signal; qualify the graph before the operator.

### L-ROUTING-20: Causal S³ least-cost path attention over 2I, prime-route attention (ADR-0003, #958), golden radial bridge
- What it is: P(k+1) = P(k)∘route(x_k) in 2I; query Q_t(c) = P(t)∘route(c); cost(c) = min over retained prefixes K of (exact S³ angular shell of K⁻¹Q, lease age); nine H4 shells; equal minima abstain (#969). ADR-0003: fixed zeta prime routes, semiprime experts, n-let keys, gcd admission, S³ state with Hopf observation, least-integer-energy choice. Golden bridge R_φ(z) = φ·E(z): direction (angle, prime direction, Hopf sector) unchanged, only the radial shell moves; in ℤ[φ], (a,b)·φ = (b, a+b), one add.
- Evidence (DOC-CLAIM / VERIFIED-LOG per archive records): #969 matched histories `aa bb dd qq` vs `bb aa dd qq` decode differently, byte-identical replay; every transfer beyond fixture 0/6 (#970, #983); placement 8.37% < order-shuffled 8.38%; #958 RETAIN_STORAGE_RECALL_ONLY; #951 mixer 4.44% real-vs-permuted vs a 5% gate; golden bridge "no language result"; per-token costs: zeta step 2J table reads, gcd admission ≤ ~244 shift-subtract steps for an 8-prime 122-bit key, Hopf observation 8 products + ~5 adds, shell step 1 add.
- Status: superseded (28 Aug, 28 Oct re-read): "Measured as a router, it is negative."
- What went wrong: no compiler from prompt to address and no decoder from address to token, so the stack could not be evaluated generatively; placement on 2I was identity-derived (byte leaf `prime % 120`).
- Claims vs evidence: "R4/S³ causal attention" — **supported** on 2-unit fixtures, **contradicted** for transfer; golden bridge as route — **unsupported** (pipeline-map: "a level or scale, not a route").
- Lineage: prime-router's (unimplemented) least-geodesic search → #969 (Aug) → ADR-0003 → re-read 28 Oct at Casey's request ("the archived hopf golden ratio complex - riemannian bridge") → R4's 2I/H4 experts (L-ROUTING-27).
- Lesson: an exact geometric address is only half of a router; without a learned or compiled map from input to address, it routes fixtures.

### L-ROUTING-21: Prime-zeta codebook (P8) and zeta-ring / routed-zero probes
- What it is: token i → p_{i+1} (p_4096 = 38,873, RECHECKED-OK by my own sieve); θ_k(p) = γ_k ln p mod 2π over 512 ordinates; 4 phasors per 8-D block → ℂ⁴ → two ℝ⁴ spinors (`PhaseQ29`, `UnitS3Q30`) → nearest of 16 roots of one E8 orbit; writer cell = (root of block 0, root of last block), 16×16 = 256 cells, 16-per-cell quota, uniqueness pass (4,096 distinct). Float allowed by the D32 "zeta exception". R4L probes: ring routing by least circular energy, routed-zero reads, e-means shortlists.
- Where: uor-r4 `crates/uor-r4-discrete/src/prime_zeta.rs`, `docs/mechanisms/prime-zeta-codebook.md`, `docs/labs/r-prime-zeta-vs-nulls/README.md`; R4 `src/engine/codebook.ts` (TS port used by R4's browser D11/D85 engines); lexlean-r4 spec only.
- Evidence (RECHECKED-OK, lab README §5): zero-update admission at K = 8 (14,287-row DEV, 3,847 P_succ rows): P8 127 (427 full), Q0–Q2 178/184/126, R0–R2 183/188/96; paired b/c vs Q0 122/173 loss, Q1 122/179 loss, Q2 122/121 tie, R0 119/175 loss, R1 125/186 loss, R2 125/94 win; "P8 sits near chance" (chance ≈ 120); overlap of admitted rows at the level expected under independence. R4L: ring routing 0.988/0.923/0.725 at K = 500/2,000/8,000 vs bijection control 0.042/0.013/0.004, routed-zero read 1.000 vs permuted 0.000 — with the routing planted; "zeros buy resolution, not meaning" (r4labs-19, DOC-CLAIM).
- Status: constructor ACTIVE in uor-r4; configuration negative (D22); Casey 16 Nov: "Our archive is wrong - zeta ring does work"; the fair ring-adjacency test (random-bijection control) is specified (OMEE `ZETA-RING-REEVALUATION-2026-11-16.md`), not built. `PhaseQ29` "round-trips through f64 and does not close modularly … a real defect".
- What went wrong: the review had measured zeta codes negative on 25 Sep; the codebook was re-tested at cost in Oct (INF from dates); P8 is near chance because the phases are identity codes.
- Claims vs evidence: "prime addresses, zeta phases" as a semantic substrate (charter line) — **contradicted** at zero updates; "zeta ring does work" — **untested** fairly; "primes give exact, collision-free addressing when uniquely assigned" — **supported** (R4L).
- Lineage: L-ROUTING-12 → m1-prime-zeta construction (14 Oct) → claude-112 (25 Oct) → R4 `codebook.ts` (Dec).
- Lesson: injectivity is the only property the codebook provably needs; a quota-matched random injective code is the null every "meaningful code" must beat.

### L-ROUTING-22: Address cells (A8) and the admission head (product address)
- What it is: cell c(t) = (ρ_first(t), ρ_last(t)) ∈ 16×16; the read vector q is scored by L1 distance of its first and last blocks to the cell's roots; admit the K = 8 nearest occupied cells, rank tokens inside by L1, ties to lowest id. A8: host-side greedy placement minimising Σ count(s→t)·L1(cell(s), c) under a 16-per-cell quota, from TRAIN bigrams. Proof in the doc: top-1 ≤ top-8 ≤ N_admitted.
- Evidence (DOC-CLAIM): rung 0's top-1 bar 1,941 was "arithmetically unreachable" because only 1,920 targets were admitted; A8 raised starting admission 127 → 1,351; Relation dose 1,351 → 551 at Q1; both October attention runs ended `Q1_STOP_FOR_DIAGNOSIS` with admission collapse in treatment and control alike.
- Status: ACTIVE in uor-r4 (M1); R4's `codebook.ts` ports the 16×16 CSR admission writer.
- What went wrong: the softmax-replacement head caps recall structurally; learning reshuffled cells and lost admission; "No run has had admission intact and then succeeded or failed at ranking". A8's geometry is a quota'd grid filled by a bigram statistic (INF).
- Claims vs evidence: "admission is a cheap exact replacement for a full softmax" — **partly** (exact and cheap, but it bounded every M1 metric); "geometric placement" — **unsupported** (placement is count-driven).
- Lineage: prime-zeta cells (Oct) → A8 (19 Oct) → M1 close (D11 `UORLUT01`) → R4 TS port.
- Lesson: a routed output head must be audited for reachability (can the target be admitted at all?) before its ranking is judged.

### L-ROUTING-23: Advertised content cells, probe addressing, routed nearest-neighbour readout
- What it is: memory in cells that publish an advertisement (centroid); a query ranks cells by ⟨q,c⟩ − ‖c‖²/2 (≡ nearest centroid, since ‖q−c‖² = ‖q‖² − 2(⟨q,c⟩ − ‖c‖²/2), RECHECKED-OK) and scores only keys in the top cells (sandbox exp2, Casey's "OSPF-like routing where locations advertise their data"). Probe addressing in the served reader: 8,192 rows in 256 cells, visit the 8 best cells (≤ 512 candidates). R4 v2/v3 "E8 CSR cell readout": Top-2 of 256 cells with cell = tok/16.
- Evidence: exp2 at 16,384 keys: 256-cell index admits ≥ 99.8% of targets while scoring 1.2% of keys; ⟨q,c⟩ alone finds the right cell 19.5%, with the norm term 98.2%; storage-order chunks ≤ 55%; limit "needs queries that are near-copies of their keys" (DOC-CLAIM). Probes = 8 at full budget: served top-1 6.0 → 17.2% (dense 18.1%), recall 14.1 → 93.1%, 2,560 vs 8,192 comparisons (uor-r4-labs-03; r4labs-21 93.6%/16.1%). R4 v3 E8 cell hit 15.7% ("17% E8 cell-routing bottleneck"), replaced in UORL v4 by exact argmax over 4,096 rows (VERIFIED-LOG per Stage 1). D5 addressing contest: h4-rht recall@1 0.9696 vs k-means-120 0.9813, NOT QUALIFIED, "confounded by magnitude" (no gain channel).
- Status: probe addressing live in R4L/uor-r4 reader; advertisements never integrated; R4's cell readout abandoned.
- What went wrong: the probe line hid three silent no-ops (eval built its own spec from a constant; `--writer-address kernel` parsed, logged and ignored); R4's fixed tok/16 cells were not content cells at all (INF).
- Claims vs evidence: "sublinear content access without a learned MoE" — **supported** for near-copy queries (sandbox) and for probe readout (≈3× fewer comparisons at ~1 pt top-1 loss); "fixed H4 codes address as well as k-means" — **contradicted** narrowly (and confounded).
- Lineage: L-ROUTING-07 → sandbox exp2 (26–27 Sep) → probe addressing (Nov) → R4 full-vocab readout.
- Lesson: this is the routing result that worked: content-derived cells plus the norm term plus several probes. It is k-means/IVF retrieval, and that is fine.

### L-ROUTING-24: SpiralCore BFS routes, route read, six-prime chart, FBS one gather per block, learned FBS routing
- What it is: 15 bivector generators B (signed permutations of ℝ⁸, B² = −I, so B³ = B⁻¹) act on the 16 roots of one E8 orbit through 64 signed operator states; BFS gives the shortest generator history between two roots, inverse = reversed history with each step cubed; cross-orbit routes are rejected. Route read: per 8-D block, a learned a_ℓ ∈ G picks port c_ℓ = argmin_p (‖a_ℓq − r_p‖₁, Ham, p) down a ternary binder tree, composing BFS root-to-root actions. FBS: each output block gathers one stored block and moves it along exact E8 steps. Six-prime chart: generators ↔ primes {5,7,11,13,17,19}, bivectors ↔ the 15 semiprimes (edges of K₆).
- Evidence: route 0→86→1 two hops, 0→4 "ROUTE REJECTED" (browser witness, 9 Oct); route read "20 proposals in 16,404 updates"; learned routing "loses to frozen random routing on paired float top-1 in all 8 comparisons" and `G-Fbs-ExportGap` FAIL (26 Oct); trained arms moved by up to 2,212 top-1 rows between two byte-identical builds (nondeterminism); `CHART_TRANSPORT_STATUS = "NOT_ESTABLISHED"` (spiralcore_operator.rs:32).
- Status: BFS routes live as transport in the FBS trunk; route read spec'd in LexLean, never executed in the served product; six-prime chart metadata.
- What went wrong: within the anchor orbit max BFS depth is 2, so a route carries ≤ ~log₂(16·64) = 10 bits per stage (INF); one gathered atom per output block versus an all-input mix was never compared (SC `docs/mechanisms/spiralcore-fbs.md`); hard routing turns a last-bit float difference into a different trajectory. The prime↔bivector match is a set correspondence ("Half-turns do not compose like bivectors").
- Claims vs evidence: "spiralcore preserves the e8 geometry through transport" (D32) — **supported** (isometries); "learned geometric routing helps" — **contradicted** (8/8 losses to random); "R4 is a prime router" via the six-prime chart — **unsupported** (labels only).
- Lineage: SpiralCore v63–v69 (external, Sep) → R4 adoption 12 Oct (#2279) → FBS trunk backbone (29 Oct) → LexLean R4-07.
- Lesson: an exact group action is a fine transport; it is not a router until something chooses the path from content, and here random choice did as well.

### L-ROUTING-25: Pair experts and pair rows addressed by prime products
- What it is: pair rows: 187,413 rows of 256 i16 at 2⁻¹², one per unordered token pair seen in ≥ 2 TRAIN user turns, addressed by p_a·p_b; summed into the layer-0 residual while a turn is open. The address must fit 31 bits: p_4096·p_4095 = 38,873·38,867 = 1,510,876,891 < 2³¹ (RECHECKED-OK, `uor-r4-integer/src/fbs_pair_rows.rs:67-80`). Pair experts: TRAIN counts check a served reply and answer in its place.
- Evidence (VERIFIED-LOG per Stage 1): pair experts 137 → 170 good replies of 239 (+35, bar +15); pair rows served exact 423 → 524 (seed 2), 409 → 516 (seed 3), served picks equal the trainer's at 253,277 / 253,277; artefact 19.3 → 116.1 MB; dropping the rows makes the model worse than one trained without them (322/316); "Capital: 0 and 1 of 34".
- Status: superseded (not carried into D85/V4); precursor of TRUNK-SPEC corpus rows.
- What went wrong: the gain is memorisation of TRAIN pairs ("a reply served that way is a stored TRAIN reply"; "mostly the turn's own words"); facts did not transfer.
- Claims vs evidence: "prime-product addressing inside the model" — **supported** (the clearest in-repo use); "it generalises" — **contradicted**.
- Lineage: L-ROUTING-13 → pair rows (Nov) → computed-address rows (L-ROUTING-26).
- Lesson: p_a·p_b is an order-free injective pair hash (any pairing function would do); its value here is exactness and order-invariance, not number theory.

### L-ROUTING-26: Exact memories reached by a key (gcd sieve, turn memory, pointer key, Cl(0,6) slot address, computed-address rows)
- What it is: clause address A_c = ∏_{p∈S_c} p, admit iff gcd(q, A_c) > 1 by sorted merge, rank by shared primes, recency, ordered pairs; exact turn memory (26,450 keys of 8 ids, one hash lookup per token); pointer key (softmax copy mixture with gcd/n-let admission); Cl(0,6) slot address (15 role axes, exact unbinding, 64-bit sign-code shortlist, typed abstention); TRUNK-SPEC rows addressed by exact codes of the last 2/3/4 token ids, session rows by longest earlier match, state rows by sign bits of the rotor state.
- Evidence (DOC-CLAIM / VERIFIED-LOG per Stage 1): object-store oracle with the true address 40/40, 20/20, 20/20 abstention vs no-memory 0/80; sieve formed the right query on 60/80 but recovered 20; Stage-0 free-running exact-hint recovery 0/40; turn memory supplies the facts (377–441 vs 171–211 of 2,218 without); formed slot address answers unseen recombinations 40/40 vs pair table 0/40 but learned vocabulary 0/40 on held-out wording; rows model 0/8 everyday prompts; "six layers on the 2²² context-row table lose to no layers at all".
- Status: trained forms PARKED; exact stores live in serving (`dialogue_memory.rs`: "exact lexical sieve, not a learned reader"); 6 Dec stop order "no model training until the read mechanism works in-model".
- What went wrong: "every address the model had to learn failed; every address that was given worked" (TRUNK-SPEC); "the parse is doing the work the model cannot yet learn".
- Claims vs evidence: "exact memory solves recall" — **supported** given the address; "the model forms addresses" — **contradicted** in every test.
- Lineage: prime-router sentence keys → #1559/#1607 sieve → object store (D19) → turn memory → R4L slot memory (Nov) → TRUNK-SPEC (6 Dec).
- Lesson: the bottleneck of the whole routing programme, stated by its own authors: address formation, not address lookup.

### Era E — R4 and the Hopf-MoE (Dec 2026)

### L-ROUTING-27: R4 H4 "120-icosian" Top-2 router (hash, then learned ternary in v8) and the frozen rotor
- What it is: 120 two-bit ternary experts plus a shared expert, top-2 with Q15 weights w₀ ∈ [16384, 28672]. Router v2–v7 (`route_h4_icosian_top2`, `uor-r4-native/crates/uor-r4-core/src/lib.rs`, RECHECKED-OK): dom = argmax_i |q_i| of the block's S³ state, sign_bits = signs of q, idx₀ = (30·dom + (sign_bits ⊕ (shell & 15)) + frame) mod 120, idx₁ = idx₀ + 1 + ((7·frame + shell) mod 119). The comment says "Project onto the 24 Hurwitz units + 96 golden-ratio icosians"; no icosian is computed. Without the frame term only 64 of 120 primary experts are reachable (4 axes × 16 sign patterns; my count). v8 (`route_h4_learned`, `model.rs:453-486`, RECHECKED-OK): score_e = (W_gate,e · x_INT4)·s_e >> 8 + bias_e, top-2, w₀ = 16384 + 14336·min(Δ,1024)/1024, "eliminating position-scrambled routing". The S³ state comes from w_rotor: initialised `next_i16(64)` (`model.rs:557`), read in the forward kernel, with no shadow, moments or AdamW update anywhere (gate1.rs has `w_conv_shadow/_m/_v`, nothing for w_rotor; 0 hits for rotor gradients) (RECHECKED-OK).
- Evidence: "H4 alive experts/120" 118.2–120 throughout (VERIFIED-LOG per Stage 1) measures use, not usefulness.
- Status: hash router superseded by the learned router in UORL v8 (R4@7252cc3); rotor still untrained.
- What went wrong: routing by an untrained geometric hash of the token history (the frame counter increments every token), admitted by the v8 comment.
- Claims vs evidence: "H4 icosian routing" — **contradicted** (an octant/axis hash); "Hopf-geometric state drives routing" — **partly** (v2–v7 only, and the geometry is a frozen random projection).
- Lineage: uor-r4 2I codebooks and lanes (Sep–Nov) → R4 v2–v7 (Dec) → v8 learned ternary gate: the programme's first learned gate since INC-0171's untrained one.
- Lesson: the R4 line ended where the March line should have started: a trained gate. The geometric part (rotor) is still untrained and unablated.

### L-ROUTING-28: R4 exact Clifford object store recall and R4's `uor://` labels
- What it is: a hash table (key → next token, speaker); key = SplitMix64 over carrier bit-planes + S³ state + Cl(0,6) frame + token id; exact same-speaker match adds +2048 to the recalled token's logit. R4's TS fact store mints "canonical UOR addresses" `uor://r4/cl06/f{frame}/e8/r{root}/cell/0x{cell}/{digest}` where frame = h₁ & 63, root = (h₁ >> 6) & 15, cell = (h₂ >> 8) & 255 from two 32-bit FNV/Murmur-style mixes of the text (`src/engine/reads.ts:380-399`, RECHECKED-OK); `kappaDigest` is a label string (`kappa:live{idx}`).
- Evidence: Rung 1 recall 100% at 64…4,096 tokens, 0 cross-speaker leaks, store-off 0% (VERIFIED-LOG per Stage 1).
- Status: live.
- What went wrong: Rung 1 measures the hash table, not the network (100% even for 20-step smoke models); the "collision-free" UOR address (`sovereignModel.ts:138`) is a 64-bit non-cryptographic hash of text, not a uor-addr κ.
- Claims vs evidence: "collision-free canonical UOR addresses" — **contradicted**; "exact long-context recall" — **supported** as a lookup.
- Lineage: uor-r4 object store and slot memory → R4 Rung 1 (Dec).
- Lesson: name a UOR address only when it is a κ-label over a canonical form; otherwise call it a hash.

### L-ROUTING-29: Hopf-MoE golden-ratio S³ router bias
- What it is: `hopf_quat` (`uor-r4-hopf-train/src/model.rs:29-50`, RECHECKED-OK): tok = id & 4095; η = (π/2)·frac(0.618…·tok + pos/32), ξ₁ = 2π·frac(0.382…·tok + 0.078125·pos), ξ₂ = 2π·frac(0.236…·tok + pos/8); q = (cos η cos ξ₁, cos η sin ξ₁, sin η cos ξ₂, sin η sin ξ₂) (Hopf-torus coordinates of S³; 0.382 = φ⁻², 0.236 = φ⁻³). Router logits = x·W_routerᵀ + q·W_hopfᵀ, W_hopf ∈ ℝ^{E×4} learned; Tsallis-16 over all experts and over the top-k (`:153-163`). 16L×768, 24 experts top-2, ternary experts, vocab 49,152.
- Evidence: parity gates G1–G3 pass (8 Dec) with planted defects; 403.0 M params; probe ce 10.89 vs ln 49,152 = 10.80; reference bugs B1 (trained on prompts only)…B6; no held-out result (DOC-CLAIM).
- Status: live (training on wick, Dec 2026); serving consumer is in Casey-allard/R4, not in uor-r4.
- What went wrong: q is a fixed function of (id mod 4096, pos): 12 token ids share each hash (49,152/4,096); the only learned geometric parameter is a 4-column linear map; the Hopf map π: S³ → S² is never applied (INF from code).
- Claims vs evidence: "Hopf routing" — **partly** (a fixed positional/token feature on S³ added to a learned router); "Hopf vs permuted router" — **untested** (the control INC-0171 lacked is still missing).
- Lineage: INC-0171 (Mar) → R4 v8 learned router (Dec) → this. Casey (8 Dec): earlier pure-geometric attempts lacked parameter capacity.
- Lesson: the learned router does the routing; to credit the S³ term, train once with q shuffled across tokens.

### Era F — UOR addressing: routing to memory

### L-ROUTING-30: κ-labels / UOR-ADDR content addressing
- What it is: κ(x) = H(canon_F(x)), canon_F a published canonical form (JCS+NFC JSON, deterministic CBOR, S-expressions, XML-C14N subset, ASN.1 DER, UOR ring elements, code-module AST, safetensors/GGUF/ONNX Merkle skeletons), H one of blake3 / sha256 / sha3-256 / keccak256 / sha512; label `<alg>:<hex>`; each `address()` runs a PrismModel and returns a replayable witness. Composition (ADR-061): G2 = lex-min concatenation, F4 = complement lex-min, E6 = first byte mod 9 tag, E7 = S₄-orbit lex-min, E8 = identity (byte-level normal forms; the Lie names are labels).
- Evidence: 361 tests, 19,074 NFC vectors × 5 identities (DOC-CLAIM); Lean package builds nothing in CI and `lake build UorAddr` fails (VERIFICATION.md:253-256); BLAKE3 canonical since 0.4.0 (17 Nov).
- Status: live (v0.4.0 on crates.io/npm/PyPI). uor-r4 uses v0.2.0 (`address_blake3` for R4G1/TLA artefacts, `json::address` = SHA-256 in 0.2.0); Casey-allard/R4 uses none.
- What went wrong: four hash identities for one artefact family (BLAKE3 κ, SHA-256 manifest κ in uor-matmul and Prism id, BLAKE2b-96 UOROBJ01 ids, FNV-1a unit address), plus two canonical-JSON orderings in stitch; a weight file cannot be checked end to end without re-hashing (INF).
- Claims vs evidence: "the same 71-byte κ-label byte-for-byte across all bindings" — **supported** (DOC-CLAIM, tests); "Lean-verified" — **unsupported** today; E8/F4/G2 composition as Lie structure — **unsupported** (naming only).
- Lineage: uor-addr (12 May) → prime-router attestation (23 May) → uor-r4 κ pins → stitch/containers/mvm/Prism id (Aug–Nov) → BLAKE3 unification (Nov).
- Lesson: this is the addressing layer that is real, tested and shared. "Prime" identities duplicate it; R4 should use it rather than re-invent it.

### L-ROUTING-31: Object stores and κ-addressed state and weights ("routing to memory")
- What it is: UOROBJ01 (32-byte atoms in a ternary Merkle tree, BLAKE2b-96 node ids, base-3 frontier, manifest with whole-object SHA-256, range reads, peer protocol); SpiralCore object-v1 (ObjectId = SHA-256 of tag ‖ len ‖ bytes, ten codecs, ≤ 64 KiB frames); UOR Containers (DAG-CBOR blocks, 262,144-byte payloads, CID chains); κ-prefix KV reuse (save the KV cache of a prompt prefix keyed by κ(model ‖ prefix ids), load the longest saved prefix); κ-addressed weight streaming (16 blocks at a time into a 128-block ring); κ-memo (skip a node whose input labels are held).
- Evidence: κ-prefix restore first token 59.3 s → 1.29 s Chromium (46×), 720.6 s → 24.6 s Firefox on a ~1,500-token prefix (Hologram `docs/Q-COMPUTE.md:125-140`, VERIFIED-LOG per Stage 1); κ-memo 8-op chain 584 µs → 150 ns (DOC-CLAIM); UOROBJ01 138 tests, independent review "PROCEED TO PROTOTYPE"; object-v1 240 exact publications, 120 reboot readbacks (VERIFIED-LOG per Stage 1). UOROBJ01 is wired into no model (README: "No model integration … follows"; #2873 open).
- Status: live (stores and protocols); not in any model's computation path.
- What went wrong: identity schemes differ (object-v1 SHA-256, UOROBJ01 BLAKE2b-96, Containers BLAKE3); UOROBJ01 "does not authenticate peers".
- Claims vs evidence: "Data is location" (archived programme §1) — **supported** for artefacts and state; **untested** as model memory; the κ-prefix win — **supported** (largest measured latency win in the ecosystem).
- Lineage: uor-r4 D19 (Oct) → extracted to SpiralCore (28 Oct) → Hologram/Containers (Dec).
- Lesson: content addressing pays off at the system level (cache, dedup, verified transport) long before it pays off inside a model.

### L-ROUTING-32: PrismModel / `run_route` certified routes and uor-r4's router axis
- What it is: a `Route` is a const term arena; `PrismModel::forward` = `run_route` (6 preflight checks, 7 reduction stages) returning a sealed `Grounded<Output>` and a trace that `verify_trace` replays. uor-r4: `uor-r4-router` `R4Axis` PrismModel (640-byte input, 28-byte output) behind the non-default `legacy-engine` feature; `uor-r4-wasm-router/src/tless_uor.rs` `UorTlessModel: PrismModel` with an op census that has no multiply field.
- Evidence: `verify_trace` is called only in the test `grounded_mints_and_replays` (`tless_uor.rs:1869-1882`, RECHECKED-OK); default workspace members are the historical line (`Cargo.toml:41-48`, RECHECKED-OK); no current model line (M1, stack, V4, D97, Hopf-MoE) mints certificates.
- Status: historical in uor-r4; live in uor-framework.
- Claims vs evidence: "the certified routing layer of the served artifact" (survey 03) — **contradicted** (legacy and test only).
- Lineage: uor-framework ADR-018/060 → uor-r4 #618 (one type identity) → retired with #2345.
- Lesson: a certificate certifies that a declared route ran, which is valuable for provenance and says nothing about prediction quality.

### L-ROUTING-33: Product-level routers (Prism R4 route policy, semantic router, intent router, provider routing)
- What it is: Foundry `PrismR4.lex.tex` (FA-87): R4Request {mode, engine, weights, route, boundary} → {answer, receipt, ask, refuse} by 11 first-match rules, 7 invariants proved; `forge:route` semantic router with integer activations (exact concept 1,000; direct intent 32,001) and confidence fixed at zero, "an explicit-relation, R4-compatible adaptation, not an imported learned R4 implementation"; verdant `coded_gemm` intent router; Hologram's provider routing (local wllama vs Featherless).
- Evidence: VERIFIED-CODE (policies); intent router UNVERIFIED (no quality numbers).
- Status: live.
- Claims vs evidence: these route requests between engines, not tokens inside a model — **supported** as policy; they are the only adoptions of "R4 routing" outside the R4 repos, and they adopt the word, not the mechanism.
- Lesson: in the shipped ecosystem "R4 router" already means "the policy that decides which engine and which weights answer"; the thesis should name that meaning explicitly.

### Cross-cutting theory

### L-ROUTING-34: Riemannian-complex tangent transport and the naming of "R4"
- What it is: states in TₓM ⊗ ℂ, 𝒰(z) = W_r z + i W_i z anchored at "2i", x_{t+1} = exp_{x_t}(Re 𝒰(z_t)), proposed (May 2026) after the static-Hopf null: "This falsification of static Hopf routing necessitated the formulation of a completely different routing paradigm". "R4" first means ℝ⁴ ≅ ℂ² in the 16 Feb 2026 "spinning-top" prime embedding (`conjecture_r4_candidate.py`); the "Riemannian" reading is retrospective (10 Apr: "What if we promoted them to riemannian through the 2i complex plane? That's the idea my router is based on").
- Evidence: none (proposal); 31 Jul audit found an unstructured `R4Vector` in the router and the structured ℍ ≅ ℝ⁴ with Spin(4) unused in `cd_space.rs`.
- Status: proposed; never built.
- What went wrong: with learned W_r, W_i this is a complex linear layer plus an exponential map, i.e. it reintroduces the matmul the charter later bans (INF); names arrived before structures (s2-origin §6.4).
- Claims vs evidence: "R4 = Riemannian 4" — **unsupported** historically (it is ℝ⁴); the tangent-transport router — **untested**.
- Lesson: keep the name ℝ⁴ ≅ ℍ ≅ ℂ² (exact and useful) and drop the metaphors that no code implements.

### L-ROUTING-35: Gain–shape factorisation x = r·u ∈ ℝ₊ × S³ — one object as quantizer, address and key
- What it is: every nonzero x ∈ ℝ⁴ ≅ ℍ is r·u with u ∈ S³ ≅ SU(2); quantize r and u separately (u on the 600-cell = 2I, 24-cell, or E8 = H4 ⊕ φH4). For a 4-block, PolarQuant's angles are Hopf coordinates. The 25 Sep review's synthesis: the same (r, u) played four roles: compression (keep r, quantize u), address ((shell, sector) = (quantized r, quantized u)), key, and the missing one, dynamics (r = decay, u = rotation, the quaternion analogue of λ = r·e^{iθ}).
- Evidence (DOC-CLAIM, sandbox measured): 4-D gain–shape with H4 codes vs TurboQuant-MSE +0.19…+0.93 dB at 1.5–4 bits/dim; D4 +0.6–0.7 dB; E8 +0.85–1.22 dB; dropping the radius inside a 4-block costs 2–4 dB; integer ℤ[φ] LUT scorer matched float (recall@10 0.483 vs 0.482); quantizing the query costs ~0.12 recall@10. Premise correction: TurboQuant/PolarQuant/QJL do not discard the radius; prior art HQMQ (arXiv 2605.27646).
- Status: never integrated as designed; later contests dropped the gain channel (D5 "confounded by magnitude"; B3 E8P kill by 4.89 nats).
- Claims vs evidence: "Hopf/SH is the data structure that enables nanoquantization" — **partly**: the factorisation is sound with ~1 dB over scalar, low novelty, and 4-D is a weak block size; the address role (sector = quantized u) is the same object as L-ROUTING-02 and inherits its null; "angular non-uniformity can be exploited" (AMR's surviving thesis, early-routing-23) — **supported** as the link between routing and quantization.
- Lineage: Casey's founding phrase "like TurboQuant, but preserve the radial direction, in 4-D" → AMR (Mar) → review (25 Sep) → contests without gain (28–29 Sep) → R4 S³ rotor without gain (Dec; open question below).
- Lesson: the routing and quantization stories are one story: a sector is a quantized direction. Keep the gain, quantize the shape, and judge the address by what a quantizer would judge it by (distortion at a bit budget), not by occupancy.

## 4. What R4 routes (reconciling "R4 is a prime router" with the code)

**Casey's framing.** In his own words (memory note and timeline): R4 is "a prime router"; "uor-r4 is specifically the R4 prime router merged with UOR"; its core claim is "engineering sublinear compute through geometric prime alignment, moving from prime-gap geometry to Hopf manifold routing", "sublinear routing that exploits angular embedding non-uniformity via Hopf-base sector discretization", "semi-prime expert routing"; ecosystem roles: R4 is the product, MVM runs in the studio, SpiralCore and Stitch are the networking; and the R4 studio "serves a local API other harnesses can consume". The 13 Dec brief asks what R4 does "for the system … other than serving language".

**What the word has meant, in order.**
1. *ℝ⁴* (16 Feb 2026): a 4-real-dimensional embedding of integers (L-ROUTING-34).
2. *A compute router* (Mar 2026): send each token to one expert/bucket by a fixed Hopf sector (L-ROUTING-02, -08). Evidence: occupancy concentrates on correlated dims; in a trainable LM Hopf = a random fixed partition; the claimed learned-gate comparison used an untrained gate. Verdict: not supported.
3. *A prime-keyed retrieval and window router* (May–Jul 2026, prime-router and the wasm router): words get primes, sentences get prime products, a query is routed to one of 16 zeta windows and to a grounding sentence (L-ROUTING-12/13/14). Evidence: retrieval worked through lexical overlap (the gcd test) and later through ordinary dense content vectors (L-ROUTING-17); the window choice is nearly tied and decided by the caller's identity hash about half the time (my replication); language came from GloVe, trigrams and Ollama/Gemma. Verdict: the router routed *grounding text and per-identity state*, and the only part that worked is an inverted index.
4. *Prime addresses inside the model* (Oct–Nov 2026, uor-r4): prime-zeta codebook (near chance vs injective nulls), pair rows addressed by p_a·p_b (the only served gains, memorised), gcd sieve and turn memory (work only when the address is given) (L-ROUTING-21/25/26). Verdict: primes are a correct exact address; the model never learned to form one.
5. *R4 (Casey-allard/R4, Dec 2026)*: a learned ternary top-2 router over 120 experts (v8), after a v2–v7 octant hash of a frozen random S³ rotor (L-ROUTING-27); the Hopf-MoE adds a fixed golden-ratio S³ feature to a learned router (L-ROUTING-29). R4's TypeScript engines carry a port of the prime-zeta codebook and the 16×16 CSR admission writer (`src/engine/codebook.ts`), prime-router metric names as telemetry (`z256Popcount.ts`), and `uor://r4/cl06/...` labels that are 64-bit text hashes, not κ-labels (L-ROUTING-28). No prime products, no gcd composition and no uor-addr call exist in R4 (grep, RECHECKED-OK).
6. *Routing between engines and to memory* (ecosystem, Nov–Dec 2026): Foundry's Prism R4 route policy decides which engine and weights may answer (L-ROUTING-33); κ-labels and object stores route requests to verified content (L-ROUTING-30/31); the studio's loopback server (`uor-chat --serve`, R4 local API) routes other harnesses' requests to the local model.

**What R4 actually routes today (code at R4@7252cc3, uor-r4@55cbc3b24).**
- *Tokens to experts*: yes, by a learned ternary gate (R4 v8) or a learned router plus a hashed S³ bias (Hopf-MoE). This is standard MoE routing. Nothing prime-based or Hopf-geometric decides it.
- *Tokens to output candidates*: in uor-r4 M1 and R4's TS engines, a product-address admission head (16×16 cells from the prime-zeta codebook). This is the one live place where prime-derived addresses route anything, and it is measured at chance as an initialiser (L-ROUTING-21) and as a recall cap (L-ROUTING-22).
- *Keys to exact memory*: hash and exact-key stores (R4 Clifford store, uor-r4 turn memory, gcd sieve). They work when the key is supplied.
- *Requests to engines, and names to content*: route policies, κ-labels, object stores, κ-prefix KV reuse. These are the routing functions that are measured and working, and they are system functions, not language.

**Reconciliation.** "Prime router" is best read as two separable claims. (a) *Primes as exact identities with algebra*: a token, fact or object gets an atom; composites are products; gcd, divisibility and lcm give exact share, contain and union (L-ROUTING-13). That claim is true and implemented (`prime_read.rs`, pair rows, PrimeAddress), limited only by width, and it is functionally the same service κ-labels give for objects (an exact, collision-bounded identity), plus composition. (b) *Primes or Hopf sectors as a router of compute or meaning*: every test (INC-0171, window routing, prime-zeta P8, tropical, sector filtering, learned FBS routes) found it no better than a random or hash partition. The evidence therefore supports R4 as a router *of addresses*, i.e. a system that names, finds and verifies things exactly (memory, objects, weights, engines), with a learned model doing the language, and does not support R4 as a router *of computation by geometry*.

**What that implies for the system role (INF, for Casey to confirm).** The defensible "beyond language" job for R4 is: (1) the studio's local API endpoint that routes harness requests to a local engine under a verified-identity policy (already built: loopback server, Prism R4 policy); (2) an exact addressed memory for facts and objects (prime-product or κ keys, gcd/containment queries), which needs a model that forms the key, the unsolved problem of L-ROUTING-26; (3) content routing in the UOR network (κ-addressed objects over SpiralCore/Stitch), where content addressing has its measured wins. A Hopf/S³ role remains open only as the quantizer-shaped address of L-ROUTING-35 and the never-run kept-fibre test of L-ROUTING-18.

## 5. Re-verification log (load-bearing claims re-checked by me)

| # | Claim | Source checked | Result |
|---|---|---|---|
| R1 | INC-0171 BASELINE gate gets no gradient (argmax, no gate weighting, no aux loss) | AI-Research@0e8a4f5 `_inc0171_analysis.py:212-243` | RECHECKED-OK |
| R2 | INC-0171/0172/0173 PPL, eff_b, params | `results/analysis/inc017{1,2,3}*.json` | RECHECKED-OK (means and per-seed values; param gap 16,384 = 2×128×64) |
| R3 | LM Hopf dims are (0,1,2,3) "after PCA" with no PCA | `_inc0171_analysis.py:78`; grep | RECHECKED-OK |
| R4 | Law 2.957·K^0.572 / 1.664·K^0.814 | `_inc0170_analysis.py:12-13`; `inc0170_large_k.json` | RECHECKED-DIFFERS: constants as stated, but over K=25…5,000 α = 0.657, eff_orig(5,000) = 639 vs law 386, ratio 2.64 vs predicted 4.4; large K sample-limited (N = 5,000) |
| R5 | COL_PERM = per-column independent permutation | `_inc0170_analysis.py:82-86` | RECHECKED-OK |
| R6 | Hopf sector code and equal-area χ binning | `_inc0171_analysis.py:126-189`; Archimedes | RECHECKED-OK; new: α defined only mod π (branch-cut dependence) |
| R7 | prime-router: rank prime per sorted word, v = 0.1·sin(ln p·γ)/‖·‖, score 100·shared + cos | prime-router@c99589b `server.py:729-760, 877-895` | RECHECKED-OK |
| R8 | Window router = max ‖Qᵀy‖·(1+identity bias) | `server.py:450-462, 1717-1783` | RECHECKED-OK; replication: top-2 gap median 0.45%, bias flips window in 54% |
| R9 | wasm router `saturating_mul` u128 keys, constant eigenvalues, λ from digest | Prime-Analysis `r4-prime-router-wasm/src/lib.rs:908, 1084, 2000-2004` | RECHECKED-OK; u128 holds ~8.4 primes of 15.2 bits |
| R10 | `prime_read` gcd = elementwise min; p_4096 = 38,873; no non-test caller | uor-r4@55cbc3b24 `crates/uor-r4-core/src/prime_read.rs`; grep; own sieve | RECHECKED-OK |
| R11 | Pair rows addressed by p_a·p_b in 31 bits | `uor-r4-integer/src/fbs_pair_rows.rs:67-80` | RECHECKED-OK (38,873·38,867 = 1,510,876,891 < 2³¹) |
| R12 | Prime-zeta P8 vs injective nulls: configuration loss, near chance | `docs/labs/r-prime-zeta-vs-nulls/README.md:80-132` | RECHECKED-OK |
| R13 | R4 v2–v7 router is an octant hash, not an icosian projection; v8 learned | R4@7252cc3 `uor-r4-native/crates/uor-r4-core/src/lib.rs` (`route_h4_icosian_top2`), `model.rs:453-486` | RECHECKED-OK; 64 of 120 primary experts reachable without the frame term |
| R14 | R4 w_rotor never trained | `model.rs:557`; `gate1.rs` (shadow/m/v exist for w_conv only); 0 gradient hits | RECHECKED-OK |
| R15 | Hopf-MoE S³ bias = golden-ratio hash of (id & 4095, pos) | uor-r4 `crates/uor-r4-hopf-train/src/model.rs:29-50, 153-163`; PARITY-SPEC vocab 49,152 | RECHECKED-OK |
| R16 | Routing-vs-content self-match 0.4938 percentile; MRR 0.7179 → 0.8542 → 0.8763 | uor-r4 `archive/geometry_selfmatch_486.md:27`; `RESEARCH-2026-10-20.md:2008-2018` | RECHECKED-OK |
| R17 | Tropical #626 numbers and verdict | `archive/history/github-archive-2026-10-15/markdown/0626-*.md:89-95` | RECHECKED-OK |
| R18 | Hopf sectors 7/512; ≤ 64 reachable; MRR 0.0045 vs 0.0743 | `0303-*.md:27-46`, `0306-*.md:44`, `0430-*.md:19`, `hopf_projection_remediation_306.md:36` | RECHECKED-OK; the 43/512 (D3) and 456/512 (scale) figures are two protocols |
| R19 | 120 icosians → 30 points of S², fibre size 4; 9 inner-product values | own enumeration `icosian.py` | RECHECKED-OK |
| R20 | Hopf is telemetry-only in the integer model | `uor-r4-integer/src/model.rs:4023`; `math.rs:405` | RECHECKED-OK (with nuance: the integer crate has its own Q30 Hopf projection; Stage 1 "no reference from integer" refers to `hopf_metric.rs`) |
| R21 | `verify_trace` test-only; default members historical | `tless_uor.rs:1869-1882`; `Cargo.toml:41-48` | RECHECKED-OK |
| R22 | R4 "UOR addresses" are text hashes; no prime algebra or uor-addr in R4 | R4 `src/engine/reads.ts:380-399`; grep | RECHECKED-OK (new finding) |

## 6. Results table (reconciled)

| Metric | Value | Baseline / control | Mechanism | Date | Source | Evidence |
|---|---|---|---|---|---|---|
| PTB val PPL (2 seeds) | Hopf 164.54, permuted 164.41 | "learned" gate 152.26 (untrained) | L-08 | 26 Mar 2026 | AI-Research `inc0171_lm_integration.json` | VERIFIED-LOG, re-read |
| WT2 val PPL (2 seeds) | Hopf 114.45, permuted 114.48 | 105.85 | L-08 | Mar 2026 | `inc0173_wt2_confirm.json` | VERIFIED-LOG, re-read |
| PTB val PPL (1 seed) | Hopf 165.59; learned sparse 154.78 | dense 135.14 at 30% params | L-08 | Mar 2026 | `inc0172_moe_substitution.json` | VERIFIED-LOG, re-read |
| eff_buckets exponent | 0.572 (K 25–400); 0.657 (K 25–5,000) | COL_PERM 0.814 / 0.816 | L-04 | 14 Mar 2026 | `inc0170_large_k.json` | VERIFIED-LOG, re-read |
| PERM/ORIG eff ratio | 1.18 (K=25) → 2.80 (K=2,000) → 2.64 (K=5,000) | predicted 4.4 at 5,000 | L-04 | Mar 2026 | same | VERIFIED-LOG, re-read |
| Hopf vs k-means concentration | rel_diff 31.2% vs 3.1% | k-means 100-D | L-02 | Mar 2026 | INC-0144 | DOC-CLAIM |
| Transport term effect | +2.0 pp rel_diff (noise rule 5 pp) | raw α | L-03 | 13 Mar 2026 | INC-0147 | DOC-CLAIM |
| Routed retrieval cold | 15.9 s vs 0.94 s dense | dense exact | L-07 | 6 Mar 2026 | INC-0048 | DOC-CLAIM |
| MUDBench routed prompts | hopf-trans 0.675–0.775 | baseline 0.60–0.80 | L-09 | 20 Mar 2026 | PROMPT_ENGINE_EVALUATION_NOTE | DOC-CLAIM |
| Prime-transport delayed retest | last_only 1.000, no_last 0.258 | chance 0.25 | L-10 | Apr 2026 | AI-Research notes | DOC-CLAIM |
| base_gap resolved | 0.990 (153 keys) | angular Hopf 0.168 (7.8 keys) | L-11 | 5 Apr 2026 | head-to-head note | DOC-CLAIM (circular) |
| Window choice decided by identity bias | 54% of (query, identity) pairs | — | L-14 | — | my replication `window_sim.py` | REPLICATED-ANALYSIS |
| Self-match percentile (routing query) | 0.4938 | content query 1.0000 | L-17 | Aug 2026 | uor-r4 `geometry_selfmatch_486.md` | VERIFIED-LOG, re-read |
| Retrieval MRR | 0.8542 → 0.8763 (lexical off) | 0.7179 routing query | L-17 | Aug 2026 | `RESEARCH-2026-10-20.md` | VERIFIED-LOG, re-read |
| Hopf sectors occupied | 7/512 → 43/512 (D3); 16 vs 456/512 (scale) | ≤ 64 reachable on orthant | L-18 | 31 Jul – Aug 2026 | #303/#306/#430 | VERIFIED-LOG, re-read |
| Sector-filtered MRR | 0.0045 (signed) vs 0.0743 (shim) | shuffled 0.0007; chance 0.0022 / 0.0625 | L-18 | Aug 2026 | #430; OMEE 16 Nov | VERIFIED-LOG |
| Tropical route composition | 14.51 bits, top-1 0.0044 | NULL 8.57 / 0.0620 | L-19 | 12 Aug 2026 | #626 | VERIFIED-LOG, re-read |
| #969 transfer | 0/6 beyond fixture; placement 8.37% vs shuffled 8.38% | order-shuffled | L-20 | Aug 2026 | `local_geometric_attention_969.md` | DOC-CLAIM |
| Prime-zeta P8 admission | 127 (chance ≈ 120) | quota nulls 178/184/126; random 183/188/96 | L-21 | 25 Oct 2026 | `r-prime-zeta-vs-nulls/README.md` | VERIFIED-LOG, re-read |
| Zeta ring routing (planted) | 0.988 / 0.923 / 0.725 at K 500/2,000/8,000 | bijection 0.042/0.013/0.004 | L-21 | Nov 2026 | R4L commits (r4labs-19) | DOC-CLAIM |
| Zeta ablation | zeta off 91/96 | full 86/96 | L-12 | 25 Sep 2026 | cloud review | DOC-CLAIM |
| Admission ceiling | 1,920 admitted < 1,941 bar | — | L-22 | Oct 2026 | `docs/mechanisms/admission.md` | DOC-CLAIM |
| Advertised cells | ≥ 99.8% targets at 1.2% keys scored; ⟨q,c⟩ alone 19.5%, with norm 98.2% | full scan; storage-order ≤ 55% | L-23 | 26–27 Sep 2026 | sandbox exp2 | DOC-CLAIM |
| Probe readout | served top-1 17.2%, recall 93.1%, 2,560 vs 8,192 comparisons | dense 18.1% | L-23 | Nov 2026 | uor-r4-labs-03, r4labs-21 | DOC-CLAIM |
| D5 addressing contest | h4-rht 0.9696 vs k-means-120 0.9813 | k-means | L-23 | 28 Sep 2026 | `addressing-contest-2026-09-28.json` | DOC-CLAIM |
| Learned FBS routing | loses to frozen random 8/8 | random routing | L-24 | 26 Oct 2026 | `spiralcore-fbs-offline-float-sheet` | DOC-CLAIM |
| Pair rows served | exact 423 → 524, 409 → 516 of 2,218 | without rows | L-25 | Nov 2026 | loop claude-370/384 | VERIFIED-LOG (Stage 1) |
| Exact memory with true address | 80/80 | no memory 0/80; sieve 20/80 | L-26 | Oct–Nov 2026 | OMEE GO-FORWARD | DOC-CLAIM |
| Slot address recombination | 40/40 formed; learned vocab 0/40 held-out | pair table 0/40 | L-26 | Nov 2026 | R4L 78129b8c4 | DOC-CLAIM |
| R4 experts alive | 118.2–120 of 120 | — | L-27 | Dec 2026 | R4 XRAY logs | VERIFIED-LOG (Stage 1); measures use only |
| R4 Rung 1 recall | 100% to 4,096 tokens | store off 0% | L-28 | Dec 2026 | R4 gate logs | VERIFIED-LOG (Stage 1); tests the hash table |
| Hopf-MoE probe | ce 10.89 at step 2 | ln 49,152 = 10.80 | L-29 | 8 Dec 2026 | PARITY-SPEC | DOC-CLAIM |
| κ-prefix restore | first token 46× (Chromium), 29× (Firefox) | cold prefill | L-31 | 5 Dec 2026 | Hologram `Q-COMPUTE.md` | VERIFIED-LOG (Stage 1) |
| Gain–shape vs TurboQuant-MSE | +0.19…+0.93 dB (1.5–4 bits/dim); radius drop −2…−4 dB | scalar, D4, E8 | L-35 | 25 Sep 2026 | cloud review quant.md | DOC-CLAIM |

## 7. Contradictions

| # | Topic | Source A | Source B | Which is right |
|---|---|---|---|---|
| X1 | INC-0171 PTB numbers | "97.20 / 104.98 / 105.02" (Prime-Analysis `TM/geometric-routing-hopf/Geometric Routing, Hopf, and Hex Hashing.pdf`) | 152.26 / 164.54 / 164.41 (`inc0171_lm_integration.json`) | B (json; A has no source) |
| X2 | Cost of fixed routing | "< 10% PPL cost vs learned gating" (INC_0171, Zenodo 19243034, briefings "8% cost") | gate never trained (code); dense 135.14 at 30% params (INC-0172) | B |
| X3 | Large-K law | INC-0170 header: ratio ~4.4× at K = 5,000, ORIG ~419, PERM ~1,840 | json: 2.64×, ORIG 639, PERM 1,684; formula itself gives 386 / 1,707 | json; the header also has arithmetic slips |
| X4 | Hopf vs k-means sectors | INC-0144: Hopf concentrates 31.2% vs k-means 3.1% | router-research README: "`kmeans` is generally stronger than `phase2`" (post-growth MSE) | both, on different metrics; neither is a task result |
| X5 | Prime-transport delayed retest | prime-router report §6; uor-r4 `prime_router_geometric_context_evidence.md`: "signal distributed along the geodesic path" | the cited table: last_only 1.000 | B |
| X6 | Hopf sector occupancy | gapfill-25: "43/512 after a signed projection" | RESEARCH: "16 → 456 of 512" | both; D3 protocol (7 → 43) vs scale run (16 vs 456) in #430 |
| X7 | "Hopf map runs in integers" | early uor-r4 docs | `docs/geometry/hopf-observation.md`: "no: the float-backed helpers decode to f64"; Q30 version exists, unused | B (docs self-correct) |
| X8 | S³ → S²×S¹ | R4 `w_rotor` doc and vision text; Casey's memory note; Zenodo Z5 | topology: π₁(S³) = 0 ≠ ℤ; uor-r4 docs reject the global identification | B (locally S²×S¹ over a chart only) |
| X9 | PrismModel role | survey 03: "the certified routing layer of the served artifact" | code: legacy feature + test only | B |
| X10 | Zeta ring | Casey 16 Nov: "Our archive is wrong - zeta ring does work" | claude-112 P8 loss; R4L ring probes pass only with planted routing; fair test not built | unresolved; no fair test exists |
| X11 | "collision-free" addresses | Hex-Hive theorem; wasm-chat E8 snap "zero-collision"; R4 `sovereignModel.ts:138` "collision-free … UOR addresses" | non sequitur; lattice snaps are many-to-one; R4 addresses are 64-bit text hashes | B |
| X12 | INC-0172 kill | pre-registered rule: REFINE with aux 1e-3 / 3e-2 | commit 4c339b9 killed it as "wrong baseline" (26 Mar) | the rule; the kill removed the stronger baselines |
| X13 | Stage 1 "hopf_metric unused by integer" | uor-r4-code-15 | integer crate has its own `UnitS3Q30::hopf_project` (telemetry only) | both (different modules; same conclusion: no model uses Hopf) |
| X14 | "zero-weight" prime router | prime-router README; Drive briefings | GloVe dims, trigram transitions, Ollama/Gemma voice; uor-r4 evidence note §4 | B |
| X15 | Who chooses the window | prime-router docs: least-geodesic / projection energy | #969: max projection norm, Hopf values recorded after selection; my replication: identity bias flips 54% | B |

## 8. Figure specs

1. **The Hopf sector map** (L-02). 3-panel: (a) S³ drawn as stereographic ℝ³ with three Hopf circles (Villarceau-style); (b) the base S² with the equal-area χ bands (cos 2χ uniform) and δ meridians for K = 64 (4×4×4), α as a colour wheel; (c) the formula chain (a,b,c,d) → (ρ₁,ρ₂,θ₁,θ₂) → (χ,δ,α) → sector id. Data: formulas only (`_inc0171_analysis.py:126-189`). Caption the branch-cut caveat for α.
2. **Occupancy is not compute** (L-04). Log-log plot of eff_buckets vs K for ORIG and COL_PERM, K = 25…5,000, with the K^0.572 fit over 25–400 extended as a dashed line, the measured points beyond 400, the y = K line, and the sample ceiling K(1 − e^{−N/K}) for N = 5,000. Data: `AI-Research/ai-router/router-research/results/analysis/inc0170_large_k.json` (`compression_by_K`).
3. **The INC-0171 control diagram** (L-08). Left: three boxes (untrained "learned" gate, Hopf, permuted Hopf) all drawn as fixed partitions of the same hidden space; right: bar chart of PTB and WT2 PPL per arm with seed dots, plus INC-0172 dense at 30% params. Data: the three json files.
4. **Prime router anatomy** (L-12/13/14). Pipeline: words → primes (alphabetical rank) → sin(γ_k ln p) vectors and prime product keys → (a) gcd/divisibility retrieval, (b) 16 zeta windows; annotate where the language actually comes from (GloVe, trigrams, Ollama). Inset: histogram of the top-1 vs top-2 window score gap (median 0.45%) against the ±2% identity-bias band. Data: `window_sim.py` output (re-run to export the histogram).
5. **gcd as exact set algebra** (L-13). Venn diagram of two token multisets with A = 2²·3·7, B = 2·3·11, gcd = 6, lcm, divisibility as containment; a second panel on width: bits of a product vs number of words for primes near 38,873, with the 128-bit and 31-bit lines. Data: computed.
6. **Routing vs content** (L-17). Two distributions of self-match percentile (routing query ≈ uniform, content query at 1.0) from `archive/geometry_selfmatch_486.md`, plus MRR bars 0.7179 / 0.8542 / 0.8763.
7. **Sector filtering frontier** (L-18). Scatter: sectors occupied (x, log) vs sector-filtered MRR (y), points for D3 7/43 and scale 16/456 arms, with the chance curve 1/occupied; reachable-region inset showing the positive orthant giving 8×4×2 = 64 of 512 bins. Data: #303, #306, #430.
8. **The 2I orbit on S²** (L-18/20/27). The 30 base points of the 120 icosians (icosidodecahedron vertices) with 4 fibre points each shown as small arrows; side table of the 9 inner products. Data: `icosian.py`.
9. **Prime-zeta vs nulls** (L-21). Dot plot of P_succ admission for P8, Q0–Q2, R0–R2 with the chance line ≈ 120 and paired b/c arrows. Data: `docs/labs/r-prime-zeta-vs-nulls/README.md` §5, `grade.json`.
10. **Advertised cells** (L-23). Geometry sketch: keys in cells with centroids; the norm-corrected score ⟨q,c⟩ − ‖c‖²/2 as the Voronoi rule; bar chart 19.5% vs 98.2% correct cell; probe curve recall vs probes (1 → 8). Data: sandbox exp2, uor-r4-labs-03.
11. **R4's router, then and now** (L-27/29). Flow diagram: frozen w_rotor → S³ state → (dom axis, sign octant, shell, frame) → expert index (v2–v7) beside learned ternary gate → top-2 (v8), and the Hopf-MoE golden-ratio S³ point feeding a 4-column bias. Mark untrained parameters in grey. Data: code paths in R13–R15.
12. **One object, four roles** (L-35). The gain–shape split x = r·u drawn once, with four arrows: quantizer (rate-distortion curve: scalar, polar, 600-cell, E8, Shannon at 2 bits/dim: 0.117, 0.119, 0.107, 0.089, 0.0625), address (shell × sector), key, dynamics. Data: cloud review `sandbox/reports/quant.md`, FINAL §8.1.
13. **Timeline of the word "router"** (§4). Swimlane Feb–Dec 2026: ℝ⁴ embedding, Hopf sectors, prime transport, prime router product, uor-r4 prime addresses, R4 learned MoE, ecosystem routing; each with a verdict colour. Data: §4 and s2-origin.

## 9. Lessons summary

Routing in this programme went wrong in one repeated way: a fixed structure (Hopf sectors, prime wheels, zeta windows, 2I placements, prime-zeta cells, SpiralCore routes, an octant hash of a frozen rotor) was asked to carry meaning, and each time a random or hash partition did as well. The structures were mathematically correct; they were inert because nothing tied the coordinates they binned to what the downstream computation needed. The controls that showed this were often weaker than the claims built on them: an untrained "learned" gate (INC-0171), a permutation that is a symmetry of the model, dims selected on the statistic they were tested on, occupancy entropy reported as compute, keys that contained the answer (base_gap), shortcut positions read as distributed signal. The programme's own discipline (kill lists, pre-registration, D22 configuration vs mechanism, fresh-context review) caught most of these, but usually months later and after the claims had reached Zenodo papers and briefings.

What worked is narrower and worth keeping. (1) Exact identity with algebra: primes as atoms, products as composites, gcd as shared content; and κ-labels as canonical, collision-bounded identities. Both are correct and implemented; κ-labels are already the ecosystem's shared layer. (2) Content-derived cells with the norm-corrected advertisement rule and a few probes: IVF-style retrieval at ~3× fewer comparisons for ~1 pt top-1 (L-23). (3) Exact memories, which answer perfectly when given the address (L-26). (4) A trained gate (R4 v8), which is where the March line should have begun. (5) The gain–shape view, which shows that a sector is a quantized direction, so routing and quantization should be judged by one criterion: distortion at a bit budget.

The central open problem is address formation: every address the model had to learn failed and every address that was given worked. A "prime router" in the strong sense needs a model that emits the key. Until then, R4's defensible routing role is as a router of addresses (requests to engines, keys to memory, names to verified objects), with the learned model doing language. Two cheap experiments would settle what remains of the geometric claim: the held kept-fibre Hopf test (#2825) and a Hopf-MoE run with the S³ bias shuffled across tokens.

## 10. Coverage

| Input | Items | Read fully | Skimmed | Not read |
|---|---|---|---|---|
| Stage 1 entries in theme (crosswalk) | 132 | 132 (extracted by `extract.py` and read in full) | — | — |
| Stage 1 entries judged out of theme | ~14 near-theme | headers and bodies scanned | — | the other ~410 entries by header only (`grep '^### MECH'`) |
| Stage 1 narrative / results / pivots sections | 17 files | — | grep for routing terms | full narratives not re-read (entries carry the content) |
| Stage 2 | s2-origin, s2-oct-nov, s2-nov-dec, s2-aug-sep (grep), 1 session note | s2-origin §5–6 | other periods by grep | 80 session notes (only 3 matched routing terms) |
| Survey notes | 00, 01, 06 | — | grep | 02–05 except grep hits |
| Checkouts | AI-Research, prime-router, Prime-Analysis (wasm router), UOR-Foundation/uor-r4, Casey-allard/R4 | the cited files at the cited lines (§5) | — | lexlean-r4, R4L, SpiralCore, Hologram, uor-addr, uor-matmul code not re-opened (their claims rest on Stage 1) |
| User memory | `r4-prime-router` note | read (framing only) | — | — |

Limits: R4L (R4-Laboratories/uor-r4) ring-routing numbers, the sandbox exp2 and cloud-review numbers, and INC-0144/0147 are DOC-CLAIM here; I did not re-open those files. The window-routing replication is my reimplementation, not a run of prime-router.

## 11. Open questions for Casey

1. When you say R4 "is a prime router", which of these do you mean: (a) primes as exact identities with gcd composition for memory and objects, (b) a router of compute/experts by geometry, or (c) the studio's role routing requests to engines and content in the UOR network? The evidence supports (a) as mathematics, (c) as built, and not (b).
2. Is R4's `w_rotor` meant to stay untrained? If the S³ state matters, it needs a gradient path or an ablation; today it is a frozen random projection.
3. Should the Hopf-MoE get one control run with the S³ bias shuffled across tokens (or zeroed), so the geometric term can be credited or dropped?
4. Will you run the held kept-fibre test (#2825)? It is the only untested form of the Hopf idea the vision depends on.
5. Should R4's `uor://r4/cl06/...` labels become real uor-addr κ-labels (BLAKE3 over a canonical form), and should R4 adopt one hash identity (the upstream answer is BLAKE3)?
6. "Our archive is wrong - zeta ring does work" (16 Nov): what result is that based on? The fair ring test with a random-bijection control is specified and not built.
7. Errata: INC-0171's comparison (untrained gate, symmetric permutation) underlies Zenodo 19243034 and the prime-router report; do you want an erratum, and should the "Deterministic Collision Avoidance" theorem be withdrawn?
8. Was the "golden radial bridge" you asked to re-read on 28 Oct meant as a routing step or as a scale/gain step? The re-read places it as "a level or scale, not a route", which matches the gain r of the gain–shape view.
9. Does R4's S³ rotor keep a quantized gain channel, as the 25 Sep review recommended (dropping the radius cost 2–4 dB)?
