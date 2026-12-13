# Stage 3 ledger: GEOMETRY (Hopf, spherical harmonics, quaternions, 2I/600-cell, ℤ[φ], H4/E8, codebooks, QAT)

Written 13 Dec 2026 by the Stage 3 GEOMETRY agent. Ids `L-GEOMETRY-NN`. Read-only audit; all scripts in `/home/user/scripts/geometry/` (run with `python3 -I`).

## Scope

Theme slice: the Hopf fibration S³→S² (and the "S³ = S²×S¹" phrasing), Hopf coordinates (χ, δ, α) and sector routing, the Q30 Hopf map and kept fibre, R4's S³ rotor, spherical harmonics (SH memory, SH mixer on the Fibonacci sphere, causal dyadic SH mixer vs Walsh), quaternions / Hamilton gate / quaternion weights / quaternion state transport (A5 lanes), Cayley–Dickson and octonions, the binary icosahedral group 2I and the 600-cell, icosian snap, ℤ[φ] arithmetic and its no-go, H4, E8 (= H4 ⊕ φH4; 240 roots; 15 Cl(0,6) orbits of 16), E8 lattice codebooks (uor-matmul, hologram-compute, uor-r4), gain–shape x = r·u and HQMQ prior art, and the quantization line (STE, ternary/bit-plane popcount, int4/int8, icosian + mantissa, TurboQuant, Gemma-4 1.58-bit QAT, D97 ternary training).

Inputs: 95 Stage 1 MECH entries selected by keyword density and reading (list in the crosswalk), Stage 2 period summaries (s2-origin, s2-sep-oct, s2-oct-nov, s2-nov-dec), survey notes 01 and 05, and the checkouts. Checkouts used for re-verification: `Casey-allard/R4@7252cc3` (UORL v8; later v9–v18 exist only in session logs), `UOR-Foundation/uor-r4@55cbc3b24` (and its bare repo for `claude-536` commits), `UOR-Foundation/uor-matmul@e295635`.

Method: crosswalk by grep + reading; merge into 36 canonical entries; 25 re-checks (geometry recomputed from scratch, code opened at cited lines, lab JSON/README re-read); contradictions; figure specs.

## Crosswalk (canonical id → source MECH ids)

| Canonical | Name | Source entries |
|---|---|---|
| L-GEOMETRY-01 | Hopf coordinates (χ,δ,α) and the Hopf-base sector law (AMR/HAR) | early-routing-02, prime-analysis-24, knowledge-bases-01, early-routing-gapfill-01/06 (harness) |
| L-GEOMETRY-02 | Fibre phase α and the "Levi-Civita" transport term | early-routing-03, prime-analysis-25 |
| L-GEOMETRY-03 | Fixed Hopf routing as an MoE gate (INC-0171/0173, Zenodo AMR) | early-routing-11/12, uor-r4-archive-02, prime-analysis-24 (LM rows), knowledge-bases-01 |
| L-GEOMETRY-04 | Hopf sector occupancy / transport in uor-r4 (#303/#306/#422/#430) | uor-r4-archive-07, core-18 (sector part), uor-r4-labs-28, uor-r4-gapfill-25 (rows) |
| L-GEOMETRY-05 | Angular non-uniformity ⇄ TurboQuant (exploit vs destroy) | early-routing-23, knowledge-bases-01 (feeds) |
| L-GEOMETRY-06 | "S³ = S²×S¹" vs bundle with local trivialisation | early-routing.md §"Category slips" item 14, knowledge-bases Z5 TPT, r4-04 title, lexlean-r4-29, survey 01 §6, survey 05 §5, R4 Studio HUD |
| L-GEOMETRY-07 | Exact/Q30 Hopf map with kept fibre (`hopf_metric.rs`) and the never-run retained-fibre test | uor-r4-code-15, core-18, uor-r4-loop-27, uor-r4-labs-28 |
| L-GEOMETRY-08 | R4 S³ rotor state `w_rotor` and Hopf projection | r4-04 |
| L-GEOMETRY-09 | Hashed S³ router bias ("Hopf phase bias") in Hopf-MoE, and Studio Hopf stacks | uor-r4-code-13, uor-r4-labs-10, knowledge-bases-09, r4-20, uor-r4-code-12/14 |
| L-GEOMETRY-10 | R4 "H4 120-icosian" top-2 expert router | r4-07 |
| L-GEOMETRY-11 | R4 multi-scale L=4 SH memory (hmem) | r4-05, r4-06 (substrate), r4-16 (BPTT) |
| L-GEOMETRY-12 | SH sequence mixing: global Fibonacci-sphere SH mix and causal dyadic SH mixer (vs Walsh, box, FNet, CD) | uor-r4-code-17, uor-r4-code-18, uor-r4-labs-04, uor-r4-labs-05, r4labs-18 |
| L-GEOMETRY-13 | Early SH: Golden Harmonics; split transport "harmonic memory" | prime-analysis-16, early-routing-16, s2-origin (2023-12-27, 2024-01-13) |
| L-GEOMETRY-14 | Hamilton (quaternion) gate | core-16, uor-r4-labs-17 |
| L-GEOMETRY-15 | Quaternion-valued (Hamilton-block) weight matrices | uor-r4-labs-19, uor-r4-archive-27 (first row), core-19 (first half) |
| L-GEOMETRY-16 | Quaternion / 2I state transport, A5 word problem lanes, holonomy lanes | knowledge-bases-04, uor-r4-gapfill-22, uor-r4-archive-23, uor-r4-archive-24 (attribution), core-41 |
| L-GEOMETRY-17 | ℤ[φ] arithmetic: exactness no-go, golden integers, golden radial bridge, 17-root snap | uor-r4-gapfill-23, core-42, uor-r4-gapfill-25, lexlean-r4-24 |
| L-GEOMETRY-18 | 2I / 600-cell as finite state and transport snap (icosian snap S1.4, flock read, least-cost path attention) | knowledge-bases-03, uor-r4-code-05, core-13, uor-r4-archive-14, uor-r4-archive-19, spiralcore-32 |
| L-GEOMETRY-19 | Icosian weight quantization (single / pair / mantissa / activation snap; QAT vs post-hoc) | uor-r4-labs-20, core-19, uor-r4-archive-27 |
| L-GEOMETRY-20 | 600-cell q/k codebook (Role 2) and equivariant quantized transport (Role 3) | knowledge-bases-05, knowledge-bases-06 |
| L-GEOMETRY-21 | Gain–shape x = r·u on S³, HQMQ prior art, and the claude-536 Hopf weight code | uor-r4-gapfill-20, r4-24, s2-nov-dec (claude-536) |
| L-GEOMETRY-22 | Golden-gate rotation codebooks | uor-r4-gapfill-24 |
| L-GEOMETRY-23 | Cayley–Dickson and octonions (scoring, binding, transport mixer) | uor-r4-code-16, spiralcore-01, spiralcore-12, uor-r4-archive-09 (#400), uor-r4-labs-37, r4labs-18 (CD arm) |
| L-GEOMETRY-24 | Cl(0,6) 64-element group, E8 as 15 orthogonal frames of 16, anchor orbit, 64 actions, Hamming on half-integer roots, M6 arithmetic | spiralcore-02, spiralcore-09, spiralcore-10, lexlean-r4-07, core-15 (routes) |
| L-GEOMETRY-25 | E8 = H4 ⊕ φH4 and the several E8 realisations (incl. Atlas, ADR-061 names) | core-42, uor-core-14 (note), prism-lexlean-12, uor-core-10 |
| L-GEOMETRY-26 | E8 lattice codebooks for weights/stores (uor-matmul `E8_I8` + tabulated path; hologram `e8cb`; uor-r4 E8-256 store, E8P B3) | uor-core-12, uor-core-14, hologram-research-16, core-03, uor-r4-code-06, uor-r4-archive-09 (#395/#403/#404), uor-r4-archive-26 (B3 row) |
| L-GEOMETRY-27 | Fixed H4/E8 addressing codebooks vs k-means (D5 contest) | uor-r4-archive-26 (contest row), core-03 (#1456) |
| L-GEOMETRY-28 | E8 orbit memory in place of the MLP | uor-r4-labs-21, core-21 |
| L-GEOMETRY-29 | R4 E8 CSR cell readout | r4-10 |
| L-GEOMETRY-30 | Ternary bit-plane popcount arithmetic (R4 int4 planes, uor-r4 popcount core, D97 `UORTRN01`, R4 WASM kernel) | r4-02, uor-r4-labs-08, core-20, core-33, uor-r4-code-11, infra-34, uor-r4-archive-32, r4labs-22, uor-r4-loop-25 |
| L-GEOMETRY-31 | STE / QAT training methods and their failures (R4 STE commit, D97 STE trainer, 4-bit QAT recipe, QAT stand-in exponent bug, quantized readout) | r4-16, uor-r4-code-10, uor-r4-loop-25, uor-r4-archive-23, r4labs-22, s2-oct-nov (3 Nov) |
| L-GEOMETRY-32 | Gemma-4 E4B 1.58-bit QAT detour with Tsallis-16 | r4-19, r4-20 |
| L-GEOMETRY-33 | Qwen3.6-35B ternary conversion and the "TurboQuant 4D" request | r4-24, s2-nov-dec (claude-536) |
| L-GEOMETRY-34 | Geometry-as-decoration engines (wasm-chat CORDIC Hopf + E8 snap; V14 Hopf–Poincaré–Zeta–Icosian) | early-routing-22, lexlean-r4-29 |
| L-GEOMETRY-35 | Exact Clifford object store with U(1) speaker isolation | r4-09 |
| L-GEOMETRY-36 | ℝ⁴/H⁴×H⁴ precursors (spinning-top embedding, H4×H4 field, product route keys) | prime-analysis-17, prime-analysis-34, early-routing-04 |

## Hopf/SH as the data structure (the central thesis question)

Casey's question: "how Hopf and spherical harmonics is essentially our data structure and how that enables nanoquantizations like QAT and our own architecture." Below: (A) the strongest *correct* mathematical statement, (B) what was built and measured for each piece, (C) what is untested. Every count in (A) was recomputed (`geom.py`, `geom2.py`, `geom3.py`, `geom7.py`).

### A. The strongest correct version

**A1. The object: a 4-block as a point of ℝ₊ × S³ ≅ ℝ₊ × SU(2).** Any activation, weight row, key or query is cut into 4-blocks x_b ∈ ℝ⁴ ≅ ℍ. Each nonzero block factors uniquely as x_b = r_b·u_b with r_b = |x_b| (gain) and u_b ∈ S³ (shape), a unit quaternion. This is the "data structure": a vector of d/4 (gain, unit-quaternion) pairs. It is exact, invertible, and independent of any chart.

**A2. Hopf coordinates are a chart on the shape, not a product decomposition.** Write u = (z₁, z₂) ∈ ℂ², |z₁|²+|z₂|² = 1. The Hopf map π(u) = (2Re z₁z̄₂, 2Im z₁z̄₂, |z₁|²−|z₂|²) ∈ S² forgets the common phase. Coordinates
 - height h = |z₁|²−|z₂|² = cos 2χ ∈ [−1,1], longitude δ = arg z₁ − arg z₂ (together: the base point on S²),
 - fibre phase ψ = (arg z₁ + arg z₂)/2 (α in the early code),
give a chart in which the round volume form is (1/8) dh dδ dψ, a constant. Hence for u uniform on S³, h, δ, ψ are independent and uniform: a uniform grid in (h, δ, ψ) is an equal-volume partition of S³ (this is what the claude-536 code uses; correct). But S³ is **not** S²×S¹: the pair (π(u), arg z₁) is a local trivialisation over S² minus the south pole (z₁ = 0), (π(u), arg z₂) over S² minus the north pole, and on the overlap the two fibre coordinates differ by arg(z₁z̄₂) = δ, a transition function of degree 1 (the Hopf invariant). Any code that stores "base + fibre phase" is using one or two charts and must say what it does at the singular fibre. R4 v8's `hopf_project_q30` uses the north chart only and returns the default phasor (1, 0) at z₁ = 0 (R4@7252cc3 `uor-r4-core/src/lib.rs:165-191`); uor-r4's `fiber_u1_q30` switches to the south chart when |z₁|² ≤ 2⁻⁴⁰ (Q60 threshold `1 << 20`; UOR-Foundation/uor-r4@55cbc3b24 `hopf_metric.rs:727-760`), which makes ψ jump by δ at the switch.

**A3. Inner products decompose blockwise into gains × a class function.** For q, k ∈ ℝ^{4B},
 q·k = Σ_b |q_b||k_b| Re(q̂_b⁻¹ k̂_b),
(numerically verified for B = 12, d = 48). Re(g) is a class function on SU(2): it depends only on the conjugacy class of g = q̂_b⁻¹k̂_b (the rotation angle).

**A4. Snap the shapes to a finite subgroup and the class function becomes a 9-entry table.** Let G = 2I, the binary icosahedral group = the 120 vertices of the 600-cell (24 Hurwitz units ∪ 96 even permutations of ½(±φ, ±1, ±φ⁻¹, 0)). It is closed under products (verified), so for q̂_b, k̂_b ∈ G, g = q̂_b⁻¹k̂_b ∈ G, and Re(g) ∈ {±1, ±φ/2, ±½, ±1/(2φ), 0}: exactly 9 values, one per conjugacy class of 2I (verified: 9 distinct Re values = 9 classes). With gains quantized to a few levels, a block score is LUT[gain_q, gain_k]·c[class(index(q̂)⁻¹·index(k̂))], where the class of a product is one 120×120 Cayley-table read followed by a 120→9 class read. No multiply on the shape side; the 9 values lie in ½ℤ[φ] so the accumulation can be exact in ℤ[φ] (pairs of integers). This is the precise sense in which the 600-cell turns attention/readout scores into table lookup.

**A5. What the snap costs, as a quantizer.** For u uniform on S³ the nearest-2I angle has mean 14.76° and maximum 22.24° (the exact covering radius, at a cell centre; Monte Carlo max 22.16°); mean squared chordal error 0.0705. As a gain–shape code on Gaussian data at ≈2 bits/dim (120 shapes × 2 gains = 240 points per 4-block): MSE/dim **0.107**, against scalar Lloyd–Max 0.1175 and Shannon 0.0625. A *uniform Hopf-coordinate grid* with the same 8 bits/block (best allocation 1 gain bit + h 1 + δ 2 + ψ 4) gives **0.132**, worse than scalar: the chart's cells are equal-volume but are slivers near the poles of the base, while the 600-cell's Voronoi cells are round. So the right "Hopf data structure" for quantization is the **group orbit (2I code), not a grid in Hopf coordinates**.

**A6. Exact transport and the Hopf picture of 2I.** Left multiplication by g ∈ 2I permutes the code (Q(gx) = g·Q(x) for the 2I code; equivariance). π maps the 120 icosians onto 30 points of S² with fibres of size 4 (verified), so "keep the fibre" for an icosian = keep 2 bits on top of a ~4.9-bit base index. Under the "rational-part" metric ⟨x,y⟩ = 2·a where Re(xȳ) = a + bφ, the 240-element set 2I ∪ φ·2I has every norm 2 and inner-product profile 1/56/126/56/1 from any element (verified): this is the E8 root system written as H4 ⊕ φH4. The standard-coordinate E8 used in SpiralCore splits under the 64-element Cl(0,6) bivector group into 15 orbits of 16, each an orthogonal frame (verified); nearest-root search within one frame is a 4-bit cross-polytope quantizer.

**A7. Spherical harmonics enter only through zonal kernels.** On any sphere a rotation-invariant kernel is K(x·y) = Σ_l g_l·(dim term)·C_l^{(d−2)/2}(x·y) (addition theorem; for S² it is Σ_l g_l (2l+1)/4π P_l). For shapes on S³ the harmonic degrees are ℓ with Laplacian eigenvalue ℓ(ℓ+2) and multiplicity (ℓ+1)²; a class function on SU(2) expands in characters χ_ℓ(θ) = sin((ℓ+1)θ)/sin θ. So the honest SH statement is: **a score that depends only on the relative rotation q̂⁻¹k̂ is a function on the 9 conjugacy classes of 2I, i.e. a band-limited character series; choosing the 9 table entries c[·] *is* choosing the SH (character) gains.** This is what would make "Hopf + SH" one data structure: 2I indices for shapes, gains for radii, and a 9-entry learned class table as the harmonic filter. Nothing in the repos builds this combination.

**A8. Why it enables nanoquantization and QAT.** (i) Bits: a 4-block costs log₂120 ≈ 6.9 bits of shape + 1–3 bits of gain ≈ 2–2.5 bits/weight; a two-icosian direction + 2-bit mantissa ≈ 19–20 bits per quaternion ≈ 5 bits/weight, measured at dense quality (L-GEOMETRY-19). (ii) Arithmetic: products of codewords are table reads (Cayley table, class table, gain LUT); ℤ[φ] products are adds and shifts. (iii) Training: the codebook is a fixed finite set, so QAT is "train continuous, snap with STE"; equivariance means a rotated input moves to a permuted code rather than off the grid. Limits, also derived: 4-D is a weak block size for compression (8-D E8 or 24-D codes win by ~1 dB, L-GEOMETRY-21); any decay factor in ℤ[φ] is unstable (no-go, L-GEOMETRY-17), so only pure group lanes are exact; fixed root-system codes lose to learned codebooks on anisotropic data unless a gain channel and an incoherence rotation are kept (L-GEOMETRY-05/27).

### B. What was built and measured, piece by piece

| Piece of A | Built? | Measured result | Entry |
|---|---|---|---|
| A1 gain–shape on S³ | Reviewed 25 Sep (sandbox); built as a weight code 8 Dec (claude-536 `hopf.rs`, Hopf-coordinate grid) | Synthetic: 600-cell gain–shape +0.19–0.93 dB over TurboQuant-MSE (review); Hopf-grid code relative MSE 0.135/0.039/0.011 vs rotated scalar 0.115/0.034/0.0095 at 2/3/4 b/w (worse); repo contests dropped the gain channel (confounded) | L-21, L-27 |
| A2 Hopf chart | Built many times (AIR Python, CORDIC Rust, Q30 Rust, CUDA, TS) | Only as a *router/binning*: footprint law and LM Hopf ≈ permuted; 7/512 then 43/512 sectors; never as a kept-fibre language feature | L-01…L-04, L-07 |
| A3/A4 block score as class-table lookup | Specified (Role 2, Sept knowledge base) | Sandbox: S³ snap stats only (14.76°, MSE 0.0705 vs k-means-120 0.0720); ℤ[φ] LUT scorer matched float recall@10 0.483 vs 0.482 (review). Never built in a model | L-20, L-21 |
| A5 snap as weight quantizer | Built (11 Oct, float-train quaternion maps) | Single icosian +0.141 BPB post-hoc, +0.103 (f32 norm) / +0.140 (2^e norm) trained in; icosian pair + 2-bit mantissa 1.5148 vs dense-equal-params 1.5136; activation snap +0.0196 post-hoc, +0.0231 STE | L-19 |
| A6 exact 2I transport | Built: icosian snap in the FBS stack, 2I group lanes (B1), holonomy lanes, Cl(0,6) BFS on one E8 frame | A5 tracking exact to L = 4,096 on synthetic tasks; in the LM: FAIL (A5 0.039, text +0.121 nats); quaternion transport beat identity by 0.071/0.077 nats (2 seeds) in the Sept stack | L-16, L-18, L-24 |
| A7 SH filters | Built: R4 SH memory on a frozen-rotor S² point; global SH mix; causal dyadic SH time mixer | Dyadic SH −0.186 bits vs control at n = 512; ties an 8-tap box (−0.031, inside noise) and is matched by an all-+1 Walsh dyadic average; its taps are ≈ equal weights on lags 1–16 (recomputed) | L-11, L-12 |
| A8 integer serving of quantized weights | Built for *ternary* (popcount) and for exact Hamilton products in the FBS stack; not for icosian codes | Ternary popcount server 1,014–1,094 tok/s (one Ryzen thread); FBS serve 272 → 4,829 tok/s after shift products and hardware multiply; icosian "table-lookup product kernel" never built | L-30, L-14 |

### C. Untested (the gap list)

1. The kept-fibre Hopf feature at equal bytes (`hopf-retained-fibre-test`, pre-registered FIT 25 Oct, never run).
2. Any model whose scores are computed by the 2I class table of A4 (Role 2), with or without a learned 9-entry class filter (A7).
3. Icosian-pair weights served by a table kernel (the "next rung" of 11 Oct), and any tok/s or energy for them.
4. A gain–shape contest with the gain channel kept (the 28 Sep contest record itself names the confound).
5. E8 weight coding with a correct encoder (the B3 E8P encoder searches ≤512 of 65,536 codewords; see L-26).
6. A Hopf router compared against a *matched random partition* and a gate-weighted learned router (never run; INC-0171's baseline gate had no gradient).
7. Whether R4's S³ rotor should be trained (`w_rotor` has no gradient) and renormalised (it is not).
8. The S³ (SU(2)) harmonic analysis itself: no code uses characters χ_ℓ or harmonics on S³; all "SH" code uses S² harmonics, and the causal mixer uses them only through P_l on a circle of positions.

## Canonical entries

Schema: PIPELINE fields plus Claims vs evidence, Lineage, Lesson. File:line citations are Stage 1's unless marked "rechecked" (then they are mine at the stated commit).

### L-GEOMETRY-01: Hopf coordinates (χ,δ,α) and the Hopf-base sector law (AMR / HAR)
- Aliases: `phase4d_hopf(_base)`, INC-0169 algorithm, Angular Manifold Routing (AMR), Geometric Routing Hypothesis, Hopf Angular Routing (HAR).
- What it is: take 4 coordinates (a,b,c,d) of the L2-normalised vector, z₁ = a+ib, z₂ = c+id; χ = arcsin(ρ₂/√(ρ₁²+ρ₂²)), δ = wrap(θ₁−θ₂), α = wrap((θ₁+θ₂)/2); bins k_χ·k_δ·k_α ≤ K with χ binned equal-area in sin²χ (K = 64 → 4×4×4). Coordinate choice: dims (0,1,2,3) in the LM, (3,65,2,21) in the release bundle ("selected via proxy optimization").
- Problem: a parameter-free O(1) router (no gate matrix).
- Where: AIR `_inc0171_analysis.py:148-195`; AR `release_bundle/hopf_routing_demo.py:92-148`; Rust Q16 CORDIC port WC `src/hopf_angular_routing.rs:279-375`; prime-router `server.py:248-323`.
- Evidence: footprint ê ≈ 2.957·K^0.572 (K 25–400) vs permuted-columns K^0.814, dense K^1 (DOC-CLAIM in Prime-Analysis; VERIFIED-LOG in AIR per early-routing); Hopf vs 100-D k-means rel_diff 31.2% vs 3.1% (INC-0144).
- Baseline: column-shuffled embeddings; k-means.
- Status: superseded as a router; survives as "sector shortlist" idea.
- Dates: INC-0026 6 Mar 2026 → INC-0062 10–11 Mar → frozen INC-0169 14 Mar; first commit "RR-062 Hopf-base angular law" 10 Mar (AIR b42133d).
- Why kept/dropped: "Pure Hopf-aware routing repeatedly carries the cleanest routed-quality signal" (LEARNED_KNOWLEDGE) → dropped after the LM null (L-03).
- Depends/feeds: L-02, L-03, L-04; R4 sector ideas (L-10); uor-r4 `hopf_metric.rs` (L-07).
- What went wrong: the C² structure is imposed on an arbitrary coordinate 4-tuple, tuned on the proxy (selection on the evaluation set, inferred); concentration of a fixed partition on anisotropic data is what any coordinate-aligned partition shows; k-means equalises occupancy by design, so "Hopf beats k-means" on a concentration metric is partly definitional (inferred in early-routing).
- Open: the control that isolates "Hopf" (same dims, non-Hopf angular binning; or a random 4-D rotation first) was never run.
- Claims vs evidence: "geometry carries routing" (Casey, 13 Mar chat) — **partly** (descriptive occupancy law, no task gain); "Hopf beats k-means" — **partly / metric artefact**; "zero-collision" — n/a here.
- Lineage: Golden Harmonics angles (2023–24) → ℝ⁴ prime embedding (16 Feb 2026, L-36) → H⁴×H⁴ contract with Hopf (η,δ,α) (10 Mar) → AMR preprint (27 Mar) → prime-router S³ state (May–Jun) → uor-r4 T2 Hopf sectors (Jul–Aug) → retired 16 Sep → Hopf-MoE hashed bias (Dec, L-09).
- Lesson: a chart on S³ is not a feature; without a learned map into ℂ² the "Hopf" router is a hash of four arbitrary coordinates.

### L-GEOMETRY-02: Fibre phase α and the "Levi-Civita" transport term
- Aliases: `phase4d_hopf_transport`, HOPF_TRANS, λ-transport.
- What: α̃ = wrap(α + (λ/2)·cos 2χ·δ), λ = 1 default, binned as third sector coordinate.
- Where: AIR `_inc0171_analysis.py:183` (λ default line 79).
- Evidence (DOC-CLAIM, INC-0147 K = 75): routing Gini base 46.0%, +raw α 66.7%, λ = 0.5 71.8%, λ = 1 68.7%; λ1 − λ0 = +2.0 pp inside the 5 pp noise threshold.
- Baseline: λ = 0; base-only.
- Status: correction abandoned ("raw fiber alpha … is the source of improvement, not the Levi-Civita correction", KILL_LIST_TRACKER §4); λ = 1 nonetheless kept in the frozen law and LM.
- Dates: INC-0063 10 Mar → INC-0147 13 Mar.
- What went wrong: α̃ is a fixed shear of (α, δ); no connection is integrated along any path, so nothing is "transported" (inferred, prime-analysis). The +20 pp from α is a third binning axis.
- Claims vs evidence: "phase transport amplifies the hardware advantage 1.5–2.4×" (INC-0165 restatement) — **unsupported**; "stabilizing mechanism / prevents geometric collapse" (briefings) — **unsupported**.
- Lineage: INC-0063 → frozen law → LM INC-0171 → rhetoric in NotebookLM briefings (Jul).
- Lesson: naming a connection does not compute one; holonomy needs a path.

### L-GEOMETRY-03: Fixed Hopf routing as an MoE gate (INC-0171/0173; Zenodo 10.5281/zenodo.19243034)
- What: 2-layer transformer, d = 128, FFN → 64 experts; arms BASELINE (softmax gate → argmax, expert output **not** gate-weighted, no aux loss), HOPF (sectors on dims 0–3), PERMUTED (fixed relabel of sector ids).
- Where: AIR `_inc0171_analysis.py:212-298`; results `results/analysis/inc0171_lm_integration.json`, `inc0173_wt2_confirm.json` (VERIFIED-LOG).
- Evidence: PTB 152.26 / 164.54 / 164.41 PPL; WT2 105.85 / 114.45 / 114.48; dense FFN 135.14 PPL with 1.68M params (INC-0172).
- Status: claim withdrawn in effect (uor-r4 #973 review: "no differentiable loss path to gate parameters").
- What went wrong (VERIFIED-CODE in early-routing): baseline gate untrained; PERMUTED is the same partition up to a model symmetry, so Hopf ≈ permuted is guaranteed; all three arms are fixed partitions; dense beat all.
- Claims vs evidence: "fixed geometric routing replaces learned gating with <10% PPL cost" (INC_0171, Zenodo) — **unsupported** (no learned gate was ever trained); "Hopf not better than permuted" (v4 abstract) — **supported** (and true by construction).
- Lineage: AMR (L-01) → preprint 27 Mar → v4 rebuild (12 Aug) → uor-r4 #973 (Sep) → Hopf-MoE revives a hashed S³ term (L-09) without the control.
- Lesson: a permutation of labels on i.i.d.-initialised experts is not a null; the null is a matched random partition plus a working learned gate.

### L-GEOMETRY-04: Hopf sector occupancy / transport in uor-r4 (#303/#306/#422/#430)
- What: S³→S² sectors (8×8×8 = 512) as a retrieval filter and sector-to-sector transport.
- Evidence (DOC-CLAIM): 7/512 sectors used, ≤64 reachable with non-negative inputs (#303, 31 Jul); signed projection 43/512 (#306); remediation 16 → 456 sectors but sector-filtered MRR 0.0045 vs 0.0743 before; 16 Nov audit: control "confounded by occupancy" (arm A 1/456 sectors, chance 0.0022; arm B 1/16, chance 0.0625).
- Status: PARKED (D72, 24 Oct: "kept-fibre READY, sector routing PARKED").
- What went wrong: spread and retrieval traded off on a frontier none of three redesigns crossed; uniform occupancy is the opposite of what retrieval needs (inferred).
- Claims vs evidence: "Hopf is refuted" — never claimed; docs say the only tests were degenerate binnings — **supported**.
- Lineage: prime-router S³ state (L-36/archive-01) → T2 router Jul–Aug → parked 16 Sep → D72 split 24 Oct.
- Lesson: an occupancy fix is not a quality fix; filter recall must be measured at matched chance.

### L-GEOMETRY-05: Angular non-uniformity ⇄ TurboQuant
- What: L2-normalised embeddings are angularly non-uniform; TurboQuant/PolarQuant randomly rotate to *destroy* it before scalar quantization; AMR used a fixed map to *exploit* it.
- Where: AR `release_bundle/main.tex:65-98`.
- Status: live as the one durable observation of the March–April phase.
- Claims vs evidence: "TurboQuant discards the radius" (owner premise, Sept) — **contradicted** by the 25 Sep review (TurboQuant/PolarQuant/QJL keep it; arXiv 2504.19874, 2502.02617, 2406.03482).
- Lineage: AMR paper → 25 Sep "TurboQuant in 4-D, keep the radius" review (L-21) → 8 Dec "what happened to the turboquant 4d idea?" (L-33) → claude-536 Hopf code (L-21).
- Lesson: the same anisotropy is a quantizer's enemy and a router's signal; a codebook must either rotate it away (incoherence) or be learned to fit it — a fixed root system does neither.

### L-GEOMETRY-06: "S³ = S²×S¹" versus a bundle with local trivialisations
- What: recurring statement that S³ "is" or projects to S²×S¹ (R4 code comment "Exact radial-preserving Hopf projection S^3 -> S^2 x S^1", rechecked R4@7252cc3 `lib.rs:163`; R4 Studio HUD "4D Hopf · S³ → S² × S¹"; Z5 TPT preprint "Hopf (S³→S²×S¹) quantum translation layer"; V14 "Hopf spinor cells S³→S²×S¹"; owner 8 Dec "s3 = s2 * s1 that … hopf").
- Correct statement: S¹ → S³ → S² is a principal U(1) bundle with Hopf invariant 1; it is locally trivial (π⁻¹(S²∖{S}) ≅ (S²∖{S})×S¹ via (π(u), arg z₁), likewise at the other pole via arg z₂) with transition e^{iδ}; globally non-trivial (S³ is simply connected; S²×S¹ has π₁ = ℤ). L²(S³) decomposes into charge-k sections (monopole harmonics), not L²(S²)⊗L²(S¹) (survey 05).
- Evidence: uor-r4 docs state "there is no global identification S³ = S²×S¹" (rechecked `docs/geometry/hopf-observation.md`); R4 v8 code implements exactly one chart and a default value at its singular fibre (rechecked `lib.rs:172-178`: `(fx,fy) = (Q30_ONE,0)` when a²+b² = 0); uor-r4 `fiber_phase` uses a two-chart atlas with a threshold switch (rechecked `hopf_metric.rs:150-157, 727-760`).
- Status: terminology defect; harmless in finite code except at the singular fibre (ψ undefined / jumps by δ).
- Claims vs evidence: "S³ = S²×S¹" — **contradicted** (topology); "S³→S² with a kept fibre in a separate slot" — **supported** as a chart-dependent representation.
- Lineage: Z5 TPT (May) → archived programme invariant "Projection is not deletion" (20 Oct) → R4 (Dec).
- Lesson: write "S³ → S² with fibre coordinate in a chart"; store which chart, and handle the pole.

### L-GEOMETRY-07: Exact/Q30 Hopf map with kept fibre (`hopf_metric.rs`) and the never-run retained-fibre test
- What: f64 `UnitS3::hopf_map`, `fiber_phase`, `rotate_fiber`, `from_hopf_fiber`, Fubini–Study distance; integer `UnitS3Q30::hopf_project` (shifts, no floats), `fiber_u1_q30` (isqrt), `hopf_fiber_project`, `mul_q30`, `normalize`.
- Where (rechecked UOR-Foundation/uor-r4@55cbc3b24): `crates/uor-r4-core/src/native_geometric/hopf_metric.rs:135` (map), `:150` (phase), `:710` (Q30 project), `:727` (fibre), `:767`, `:780`. A *different* float-backed `UnitS3Q30` with `hopf()` and `rotate_common_fiber` lives in `prime_route_attention.rs:547-557`.
- Evidence: 15 tests; used only by the held native learner and `native_capability_api`; no reference from current model crates (grep, uor-r4-code); `hopf_state` TELEMETRY-ONLY in `uor-r4-integer/src/model.rs:4023-4041` (loop-27).
- Retained-fibre test: 5 equal-byte arms over the icosian Hopf map (30 base points × 4 fibre twists: `H_base_fibre` 6b+2b, `C_base_only` 8b, `C_bank_tag`, `C_fibre_perm`, `C_no_hopf`) — pre-registered FIT, held 25 Oct, never run.
- Status: kept-fibre READY (D72), dormant for language.
- What went wrong: the flagship geometric idea of the vision was never in a model's computation path in the loop era (loop-27: 0 Hopf references in `uor-r4-discrete`).
- Claims vs evidence: archived programme "R4/S³ compute + Hopf S² observation + retained S¹ fibre is an architecture invariant" — **untested**; docs "the Hopf map runs in integers — no" — **partly**: true of `prime_route_attention.rs`, false of `hopf_metric.rs` (integer path exists).
- Lineage: AIR Python (Mar) → CORDIC Q16 (wasm-chat) → `hopf_metric.rs` (Jul–Aug) → telemetry in integer runtime → test held (Oct) → R4 v1–v8 rotor (Dec, L-08).
- Lesson: the one geometric hypothesis that was never falsified is the one that was never run.

### L-GEOMETRY-08: R4 S³ rotor state (`w_rotor`) and Hopf projection
- What: per block, q_b ∈ S³ in Q30; dq_raw_c = (Σ_i normed_i·w_rotor[c,i])>>10, dq_raw_0 += 4096, dq = dq_raw/‖dq_raw‖, q_b ← q_b ⊗ dq; base point and north-chart phasor drive the SH basis (L-11), the 2-bit "radial shell" (quadrant of arg z₁) and the Cl(0,6) frame counter (+1 + 2 bits of the base x per token) used by the v2–v7 router (L-10).
- Where (rechecked R4@7252cc3): `uor-r4-core/src/model.rs:557` (init `next_i16(64)`), `:982-1010` (update), `lib.rs:148-191` (product, projection); CUDA `uor_r4_gate1.cu:215,263-293`.
- Evidence: **no gradient or optimizer state for `w_rotor`** anywhere (rechecked grep: only init, save/load, reads) — RECHECKED-OK. New: **q_b is never renormalised** (only `mul_s3_q30` with `>>30` truncation and clamps, `model.rs:1005`); in a simulation of the exact v8 arithmetic (Rust `>>` floor, truncating division) |q| drifted to 1.002–1.008 after 64 tokens, 1.01–1.04 after 1,024, and 1.04–1.40 after 16,384 (`geom5.py`); since π scales as |q|², the "S²" point leaves the sphere by the square of that.
- Baseline: none (no rotor-off or trained-rotor arm in any brief).
- Status: live in every UORL version, untrained.
- Dates: R4 Gate 1 (Dec 2026).
- What went wrong: the only "Hopf geometry" in R4 is a frozen random linear map of the carrier followed by an unnormalised product walk; the learnable part is the SH weights over its output (inferred, r4).
- Claims vs evidence: "Exact radial-preserving Hopf projection … zero floats" — **partly** (zero floats yes; not exact, no radius); "Hopf geometry routes/organises memory" — **unsupported** (frozen hash).
- Lineage: prime-router S³ session state (Jun) → uor-r4 `HopfStateTrajectoryQ30` (Jul) → R4 rotor (Dec).
- Lesson: if the geometry is meant to carry information, its parameters must receive gradient and its state must be renormalised (L-17's no-go says rounding each step is unavoidable; renormalisation is the fix).

### L-GEOMETRY-09: Hashed S³ router bias ("Hopf phase bias") in the Hopf-MoE, and Studio Hopf stacks
- What: q(tok,pos) = (cos η cos ξ₁, cos η sin ξ₁, sin η cos ξ₂, sin η sin ξ₂) with η = (π/2)frac(0.618·tok + pos/32), ξ₁ = 2π·frac(0.382·tok + 0.078125·pos), ξ₂ = 2π·frac(0.236·tok + pos/8), tok = id & 4095; router logits = xW_routerᵀ + q·W_hopfᵀ (learned E×4), Tsallis-16 normalisation. Studio TS: `HopfRadialStack.tokenDeltaQ30` hashes (token, position) into a Q30 S³ walk (rechecked R4@7252cc3 `src/engine/hopf.ts:304-330`).
- Where (rechecked): UOR-Foundation/uor-r4 `crates/uor-r4-hopf-train/src/model.rs:30-50`; Python reference `train_uor_r4_gpu.py` (R4 8d15a8f).
- Evidence: parity gates G1–G3 pass (DOC-CLAIM); 403.0 M params; no trained result; reference bugs B1 (prompts only, 0 assistant turns) … B6.
- Status: live (training on wick, Dec).
- What went wrong: q is a fixed toroidal-coordinate hash of (id mod 4096, pos) — 12 of 49,152 vocab ids share each value; π is never applied; the learned geometric part is a 4-column linear map (RECHECKED-OK).
- Claims vs evidence: "4D kept-fibre Hopf fibration synchronized with Q/K rotary" (`convertedUorR4Model.ts:7`) — **unsupported** (a hashed positional feature); "Hopf-routed MoE" — **partly** (S³ coordinates used, no fibration computed). No Hopf-vs-permuted control.
- Lineage: AMR (L-03) → Casey's PyTorch trainer (Dec) → Rust/CUDA port 8 Dec → R4 UOR4 v2 import.
- Lesson: re-introducing "Hopf" without the INC-0171 control repeats its error.

### L-GEOMETRY-10: R4 "H4 120-icosian" top-2 expert router
- What (rechecked R4@7252cc3 `lib.rs:254-299`): idx0 = (dom·30 + (sign_bits ⊕ shell) + frame) mod 120 with dom = argmax|q_i|, sign_bits = signs of q; idx1 = idx0+1+((7·frame+shell) mod 119); weights from max|q_i|/Σ|q_i|. The doc comment says "Project onto the 24 Hurwitz units + 96 golden-ratio icosians"; no icosian is ever computed. v8 replaced it with a learned gate (`route_h4_learned`, comment "eliminating position-scrambled routing").
- Evidence: "alive experts 118.2–120/120" (VERIFIED-LOG) measures use, not usefulness; ~80% dead hidden units from a >>8 shift until v8 (DOC-CLAIM).
- Status: superseded in v8 (7252cc3).
- Claims vs evidence: "deterministic H4 120-icosian Hopf router" — **contradicted** (an index hash; the 600-cell is not consulted). RECHECKED-OK.
- Lineage: 2I hash placement (uor-r4 Aug, L-18) → R4 v2–v7 → learned router v8.
- Lesson: a nearest-vertex search on the 600-cell costs ~5 dot products with sign pruning (uor-r4 `stack_snap_select`); naming it without doing it produces a position hash.

### L-GEOMETRY-11: R4 multi-scale L = 4 spherical-harmonic memory (hmem)
- What: 25 real Y_l^m (l ≤ 4) in Q15 by polynomials of the base point (rechecked `lib.rs:193-251`, coefficients e.g. Y₀⁰ = 9244/32768 = 0.2821); per head/mode keys k_m = (w_sh_k·Y)·phase, memory M_{h,m} updated as EMA (v9: M ← (Mλ + (k x)(256−λ))>>8, λ per head) then delta rule (v6+ associative store).
- Evidence: v2–v8 update lacked the (1−λ) factor → DC gain up to 256×, Y₀⁰ constant saturates M by t ≈ 32, stall ≈ 4.15 BPB (v9 brief, VERIFIED-LOG); v9 backward omitted the U(1) sign on odd modes ("gradient ascent on 50% of SH modes", DOC-CLAIM).
- Status: live as the substrate of the associative store.
- What went wrong: unbounded integrator, sign bug, and the S² input is a frozen hash (L-08), so the SH basis is a fixed nonlinear feature of a random projection.
- Claims vs evidence: "SH memory organised by Hopf geometry" — **unsupported** (geometry untrained); the store itself works in unit tests only.
- Lineage: split-transport harmonic memory (Apr, L-13) → R4 (Dec).
- Lesson: Y_l^m evaluated at a point that carries no learned information is a polynomial feature map, nothing more.

### L-GEOMETRY-12: SH sequence mixing — global Fibonacci-sphere SH mix and causal dyadic SH mixer
- What: (a) `sh_mix.rs` places positions on S² by the Fibonacci lattice, c_lm = Σ_t x_t Y_lm(t), scale per degree, reconstruct; header: the operator "is global … leakage unless the operator is causalised" (rechecked UOR-Foundation/uor-r4@55cbc3b24 `sh_mix.rs:1-28`). (b) Causal form `dyadic_taps`: lags 1,2,4,… < n, weight K(2π·lag/n)·decay^lag with K(γ) = Σ_l (1/(l+1))(2l+1)/4π P_l(cos γ), normalised Σ|w| = 1 (`sh_mix.rs:260-289`); y_t = x_t + α·scale·unit(Σ_k w_k unit(x)_{t−2^k}).
- Evidence (DOC-CLAIM, OMEE): n = 512, 2 seeds: control 6.103, 8-tap box 5.948, **SH-4 5.917** (SH vs box −0.031, inside noise); later panel control 6.5309, Walsh all-+1 6.3470, SH 6.2706 at 1.14× vs 1.7× step cost; Cayley–Dickson 8.8487 (3.3× cost); FNet worse (6.624 vs 6.011); banded −1.02 was label leakage. **Recheck (new):** the taps at n = 512 are 0.166, 0.166, 0.165, 0.162, 0.152, 0.115, 0.031, 0.018, 0.026 for lags 1…256 (`geom6.py`) — a near-uniform average of x_{t−1..t−16} on dyadic lags; the SH content only shapes the tail. This explains why an all-+1 Walsh dyadic average matches it: same filter class.
- Status: kept as best mixer (late Nov); not in any served engine.
- What went wrong: the Fibonacci sphere is unused in the causal form; positions are put on a circle (γ = 2π·lag/n) and P_l is evaluated there; at d = 384 the readout analogue C_l^{(d−2)/2}(x)/C_l(1) → x^l collapses to cosine ("cosine similarity wearing a costume", OMEE).
- Claims vs evidence: "the one measured place where an SH operator beat alternatives" (r4labs-18) — **partly**: beats FNet and CD; ties box; Walsh-equivalent class; "advantage widens with n" — **untested/contradicted** (−0.186 at 512, −0.143 at 1,024, one seed).
- Lineage: FFT/FNet harmonic mix (uor-r4-code-18) → SH mix (1 Dec backend) → OMEE arms D/E (25–26 Nov).
- Lesson: a fixed zonal filter at dyadic lags is a smoothing prior; its win is "causal multiscale averaging", not spherical geometry.

### L-GEOMETRY-13: Early spherical harmonics — Golden Harmonics and split-transport harmonic memory
- What: (a) Golden Harmonics (19 Nov 2023 – 22 Jan 2024): Y_lm, l = 0…5 as cosmological epochs; `sh.py` sets "θ = π/4 if isprime(n) else π/2 # Example assignment". (b) Apr 2026 split transport: harmonic h = 1 replaced each step, h ≥ 2 blended; ε = 1 preserves higher harmonics exactly; readout of k mod 4 / mod 12.
- Evidence: (a) none quantitative; (b) "FULLY TRAIN-FREE EXECUTION WORKS" (ecd7dc6) then "TRIVIAL CARRIER — all cases confirmed" (f91a21a), case B 0.256, C.h3 0.329.
- Status: abandoned.
- Claims vs evidence: train-free geometric computation — **contradicted** (trivial carrier).
- Lineage: 27 Dec 2023 SH visualisation chat → 13 Jan 2024 "use spherical harmonics to describe the prime transformations" → Golden Harmonics → split transport (9 Apr 2026) → R4 hmem (L-11).
- Lesson: an exact harmonic channel stores what was put in and computes nothing; storage ≠ computation (the earliest instance of a recurring failure).

### L-GEOMETRY-14: Hamilton (quaternion) gate
- What: per 4-block, q = g/√(|g|²+10⁻¹²), out = q ⊗ u; |out| = |u|; exact backward ∂u = q̄⊗d, ∂q = d⊗ū, ∂g = (∂q − q(q·∂q))/r; discrete `DiscreteHamiltonGateV1` in M1.
- Evidence: proof (22 Oct, `L/r-hamilton-gate-suppression`): a norm-preserving gate cannot suppress amplitude outside its 10⁻¹² guard, and inside it attenuation forces a ~10⁶ Jacobian blow-up; offline sheet negative vs identity (3,908/14,287 identity reach); export gap 262–312 rows, float–integer top-1 agreement 17–20%.
- Status: kept in M1 as directional modulation; "the gate cannot gate".
- Claims vs evidence: "replaces sigmoid/SwiGLU gating" — **contradicted** by the proof.
- Lineage: D25 bans rectified-square G1 → G2 Hamilton gate (Oct) → FBS FF block.
- Lesson: unit quaternions rotate; gating needs a radial (gain) channel — the gain–shape split again.

### L-GEOMETRY-15: Quaternion-valued (Hamilton-block) weight matrices
- What: projection matrices whose 4×4 blocks are L(a,b,c,d) (left multiplication): 4× fewer weights at equal width, same 16 MACs per block.
- Evidence (rechecked `archive/labs/quaternion-weights-2026-10-11/README.md`): Q256 1.4959 BPB beats dense of equal total params D152 1.513594 by 0.018 (noise 0.002929); vs dense of equal width +0.088; weight bytes/token 8.55 MB vs 8.62 MB. RECHECKED-OK.
- Status: KEEP 11 Oct; dormant after D25/D32 bans on float dense contraction; "spin-native weights" READY (D74).
- Claims vs evidence: "saves weights, not arithmetic" (core docs) — **supported**.
- Lineage: Hamilton-block maps → icosian snaps (L-19).
- Lesson: structure buys quality per byte at bandwidth-bound sizes; it is the right host for an S³ codebook.

### L-GEOMETRY-16: Quaternion / 2I state transport, A5 lanes, holonomy lanes
- What: state lane h_t = q_t ⊗ h_{t−1}, q_t ∈ 2I chosen by the input; 2I/{±1} ≅ A5 non-solvable, so one lane tracks the A5 word problem (NC¹-complete, Barrington), beyond diagonal SSMs (TC⁰, arXiv 2404.08819); served as state = T[state, token] (one byte, two reads). Holonomy lanes: F_{p,b} = COMPOSE[u·64 + F_{p−1,b}] in the Cl(0,6) group, relative holonomy by two reads (`PositionHolonomyV1`, #2843, in M1).
- Evidence: sandbox (DOC-CLAIM): free parameterisation exact at L = 512 in 3/5 seeds; near-identity init q = normalize(e0 + 0.1·raw) 0/4 ("rotations near the identity commute to first order"); Householder pair 0.71 ± 0.20; snapped to 2I 4/5 runs exact to 4,096 while float drifted to 0.62–0.74; WikiText-2 bytes: diagonal 1.869 bpb, quaternion 1.881, STE-snapped 1.984. Repo B1 (rechecked `archive/evidence/b1-finite-group-lanes-2026-09-27.json`): Stage B "FAIL (per-seed gates: seed 3 A5 0.039 at position 128, text dNLL +0.121)"; quaternion mean Δ vs none +0.027 nats, phase +0.079, reflection pair −0.0017; replication `pass = False` (`b1-closure`). RECHECKED-OK. Sept stack: quaternion transport beats identity 0.071/0.077 nats (2 seeds), 2I read kernel HARM.
- Status: abandoned for serving (B1 kill 28 Sep: "retire the geometric (2I) claim from the serving path; keep geometry as codebook and addressing infrastructure"); holonomy lane pre-registered, off path.
- Claims vs evidence: "exact non-abelian state tracking" — **supported** on synthetic tasks; "helps language modelling" — **contradicted** at the tested scale; "unique power" — **contradicted** (two reflections match it).
- Lineage: knowledge-base Role 1 (Sept) → 25 Sep review → B1 (27–28 Sep) → geometric stack quaternion scan (9 Oct) → holonomy lanes (Nov).
- Lesson: the theorem-backed role of 2I is exact cheap serving of group state; next-token loss on text does not reward it.

### L-GEOMETRY-17: ℤ[φ] arithmetic — exactness no-go, golden integers, golden radial bridge, 17-root snap
- What: (i) no-go: any 0 < |λ| < 1 in ℤ[φ] is expanding in the Galois conjugate (λ = φ⁻¹ ↦ −φ), so coefficients grow ~log₂φ = 0.694 bits/step (rechecked: after 40 steps of ×φ⁻¹ the coefficients are Fibonacci numbers ~2^26.6, 0.665 bits/step → 0.694 asymptotically); dyadic 2^−k fails by denominators; so decay must round each step and exactness exists only for pure group lanes. (ii) Golden integers: (a,b)φ → (b, a+b), φ⁻¹: (b−a, a) (one add) — "golden radial shells". (iii) Golden radial bridge R_φ(z) = φE(z): direction-preserving, moves only the shell. (iv) LexLean 17-root icosian snap with exact √5 comparisons (`belowDSqrt5`: 5a² < d).
- Evidence: no-go Derived (DOC-CLAIM, review §2.4) and RECHECKED-OK numerically; golden bridge `IMPLEMENTED_SUBSTRATE`, "no language result"; shell routing deferred (16 Nov).
- Status: theory live; golden shells retained research code; bridge "a level or scale, not a route".
- Claims vs evidence: "exact Z[φ] arithmetic can carry the model state" — **contradicted** for any decaying state.
- Lineage: owner's "hopf golden ratio complex-riemannian bridge" (28 Oct) → ADR-0003 → pipeline-map re-read; LexLean R4-20/27.
- Lesson: exactness and forgetting are incompatible in a ring with a unit of norm −1; choose group lanes (exact) or rounded lanes (decaying), never both in one register.

### L-GEOMETRY-18: 2I / 600-cell as finite state, placement and transport snap
- What: 120 unit icosians, coordinates (a + bφ)/2, a,b ∈ {−2..2}; exact product/inverse tables; uses: byte leaf `prime % 120` placement (Aug), Hamming signatures over 120 hemispheres, causal least-cost path attention over 2I (#969), signed-H4 angular selectors (T9), flock read (vertex + 12 neighbours), icosian snap of the FBS rotation logits (S1.4: score A + Bφ by shifts, sign pruning to 3–5 of 17 candidates, `stack/kernels.rs:1095-1135,1462-1475`).
- Evidence: 600-cell facts RECHECKED-OK (120 = 24 + 96, closed, degree 12, 720 edges, 9 classes; 15 Q₈-cosets × 8 with intra-coset inner products {0, −1}, so no 600-cell edge inside a coset). #969: matched-history fixtures decode correctly but every transfer beyond the fixture 0/6; placement 8.37% < shuffled 8.38%; T9: geometry-disabled ≥ full; paired-H4 capacity FAIL 282/512 vs 308; flock selects the right fact 494–504/512 but answer accuracy 0.023 vs 0.90 bar; FBS serving 272 → 3,042 → 4,829 tok/s after shift Hamilton products and D80/D81 integer multiply (VERIFIED-LOG, Apple M1).
- Status: icosian snap live in the FBS stack engine (refused by the LUT facade); placement superseded.
- Claims vs evidence: "2I placement gives semantics" — **contradicted** ("lexical-to-H4 placement remains identity-derived"); "multiplier-free exact transport" — **supported** (but serving later allowed hardware multiply because table products were slower).
- Lineage: Aug placement → #969 (Aug) → T9 (Sep) → D32 discrete substrate (13 Oct: "spiralcore preserves the e8 geometry through transport") → FBS stack (Oct–Nov) → R4 120 experts (L-10).
- Lesson: 2I is an excellent exact *codebook*; as a hash-based placement of tokens it carries no meaning.

### L-GEOMETRY-19: Icosian weight quantization (single / pair / mantissa / activation snap; QAT vs post-hoc) — the measured nanoquantization line
- What: each quaternion weight (L-15) → scale × unit icosian; variants: single icosian; residual **pair** of icosians; norm as 2^e, f32, or 2^e·{1,1.25,1.5,1.75} (2-bit mantissa); activations snapped to the same set. A block product becomes a Cayley-table read plus a shift.
- Where (rechecked UOR-Foundation/uor-r4@55cbc3b24): `archive/labs/icosian-qat-2026-10-11`, `icosian-pair-…`, `icosian-mantissa-…`, `activation-snap-…` (README + result.json + score.py).
- Evidence (RECHECKED-OK): post-hoc single icosian +0.141 BPB (mean cosine 0.965), + activation scale +0.265, + full activation snap +0.475; trained in (STE): QSe (2^e norm) +0.140, QSf (f32 norm) +0.103 vs Q256c 1.4944; pair + f32 norm +0.016; pair + 2^e +0.071; **pair + 2-bit mantissa (QM2) 1.5148 vs dense-equal-params D152 1.5136 (+0.0012)**; activation snap on QM2: post-hoc +0.0196, STE +0.0231; stored exponents span 2^−9…2^−2 (3 bits) → single snapped quaternion 10 bits vs 128; QM2 ≈ 19–20 bits per quaternion (~5 bits/weight). Snap kernel moved on-device: 122,000 vs 15,600 tok/s.
- Baseline: float quaternion Q256c; dense D152 at equal params; noise 0.0041 (QAT), 0.0029 (quaternion study).
- Status: dormant after D25/D32 (float dense contraction banned 12–13 Oct); single-icosian archived negative; next rungs (soft-to-hard schedule; table kernel for exact × exact block products) never run.
- Claims vs evidence: "QM2 is level with dense at equal parameters" — **supported**; "training the snap in does not recover it" — **partly**: true for the 2^e-norm arm (QSe 0.0025 better than post-hoc, < 2×noise), but the lab compared QSe with a post-hoc probe that kept an f32 norm; the like-for-like f32-norm arm recovered 0.038 of 0.141 (QSf +0.103) — RECHECKED-DIFFERS (interpretation); "multiplier-free weights" — **partly**: weight side only, activations float, served kernel never built; "~5× compression" (core-19) — **supported** (≈19–20 vs 128 bits per quaternion; ≈6.4×).
- Lineage: spin-native weights idea (Oct) → 11 Oct lab chain (quaternion → QAT → pair → mantissa → activation) → D74 READY (24 Oct) → never served; descendant: ternary core (L-30) took over as "nanoquantization".
- Lesson: on S³, a one-element snap (15° cells) is too coarse; a two-term expansion plus a short exact gain set reaches dense quality. The data structure works as a weight codebook; it was abandoned for rule reasons (float bans), not for quality.

### L-GEOMETRY-20: 600-cell q/k codebook (Role 2) and equivariant quantized transport (Role 3)
- What: q·k = Σ_b |q_b||k_b| Re(q̂_b⁻¹k̂_b) over 12 ℍ-blocks; snap q̂_b, k̂_b to 2I, norms to a few bits; score = Σ LUT[‖q_b‖,‖k_b‖]·c(class(q̂_b⁻¹k̂_b)). Role 3: keys as 2I indices transported by 2I via Cayley-table permutation (Q(gx) = gQ(x) holds only for group-closed codes).
- Evidence: identity RECHECKED-OK (numeric, B = 12); S³ snap stats mean 14.76°, max 22.2°, MSE 0.0705 vs k-means-120 0.0720, random 0.105 — RECHECKED-OK for 2I (exact covering radius 22.24°); review: ℤ[φ] LUT scorer recall@10 0.483 vs float 0.482; quantizing the query costs ~0.12 recall@10 for every codebook ("keep the query full precision").
- Status: proposed (Rung 0.5/2/3); never built in a model.
- Claims vs evidence: "the concrete mechanism by which S³ geometry serves as a quantization data structure" (knowledge-bases) — **supported mathematically, untested in a model**.
- Lineage: #1014/#1017 R4-block float transformer (Aug) → D8 roles (Sept) → not carried after 26 Sep direction change.
- Lesson: this is the cleanest statement of "Hopf/SH as data structure" and the most important untested item (C2 above).

### L-GEOMETRY-21: Gain–shape x = r·u on S³, HQMQ prior art, and the claude-536 Hopf weight code
- What: quantize r and u separately; u on a finite S³ code (2I/600-cell, 24-cell, E8 = H4 ⊕ φH4) or on a grid in Hopf coordinates. Same (r,u) object served four roles in the lineage: compression, address ((shell, sector)), key, and (missing) dynamics r·e^{iθ}-style decay + rotation (review §8.1).
- Where: uor-r4 `archive/handoff/cloud-20260928/sandbox/draft/FINAL_committed.md` §2.1, §6.1, §8.1; `sandbox/reports/quant.md`; claude-536 commit c5a643d8f `crates/uor-r4-moe-convert/src/hopf.rs` (8 Dec; rechecked header: Walsh–Hadamard rotation per 128-group, blocks of 4, (h, Δ, ψ) uniform grids, r/s on Lloyd levels, bits (rb+hb+db+fb)/4 + 16/128).
- Evidence: review (DOC-CLAIM, sandbox): MSE/dim at 2 b/dim on Gaussian: scalar 0.117, 600-cell gain–shape 0.107, unconstrained 4-D VQ 0.098, E8P 0.089, Shannon 0.0625 — RECHECKED-OK (my 0.1071 / 0.1175); vs TurboQuant-MSE +0.19/+0.30/+0.24/+0.64/+0.93 dB at 1.5–4 b/dim; D4 +0.6–0.7, E8 +0.85–1.22 dB; dropping the radius costs 2–4 dB. claude-536 commit message: Hopf-grid relative MSE 0.135/0.039/0.011 vs rotated scalar Lloyd–Max 0.115/0.034/0.0095 at 2/3/4 b/w — RECHECKED-OK (my grid 0.132 at 2 b/w). HQMQ (arXiv 2605.27646, MIT/IBM, May 2026) — RECHECKED-OK via paper: 24-cell (2T) primary × random secondary unit quaternions, multiplicative codebook q_p·q_s, separate 3–6-bit radius, KV cache, ~5 bits within 0.02–0.03 ppl on Mistral-7B/Qwen3-8B, calibration-free.
- Status: never integrated as designed; the 600-cell code (the better one) was never built for weights; the Hopf-grid code was built and lost to scalar.
- Claims vs evidence: "TurboQuant in 4-D, keep the radius" as a novel idea — **contradicted** (HQMQ, IsoQuant, PolarQuant prior art); "about 1 dB of headroom over scalar" — **supported** (600-cell); "Hopf coordinates are the natural quantization chart" — **contradicted** by claude-536's own measurement (grid cells are slivers; see A5).
- Lineage: AMR/TurboQuant observation (Mar) → owner's "keep the radial direction" (Sept) → 25 Sep review → contests 28–29 Sep (gain dropped) → 8 Dec "what happened to the turboquant 4d idea?" → claude-536 Hopf code → Gemma QAT instead.
- Lesson: keep the gain; code the shape with a group orbit, not a coordinate grid; 4-D is a weak block — use E8 (8-D) or trellis codes if compression is the goal.

### L-GEOMETRY-22: Golden-gate rotation codebooks
- What: words c₀Tc₁…Tc_t over the icosahedral group, T = (2+φ)i + j + k (norm 7+5φ), Parzanchevski–Sarnak (arXiv 1704.02106); exact in ½ℤ[φ] after scaling.
- Evidence (DOC-CLAIM): level 1 = 3,600 rotations; covering mean 9.32° vs 8.83° random, max 30.5° vs 22.8°; near identity mean 13.4° vs 10.0° random.
- Status: abandoned 25 Sep ("exact algebra and navigability, not better compression … hole near the identity").
- Claims vs evidence: primes give geometric codes — **partly** (navigability yes, compression no).
- Lesson: the one rigorous role for primes in this geometry is a navigable rotation hierarchy, and it loses to random codebooks for small rotations.

### L-GEOMETRY-23: Cayley–Dickson and octonions
- What: R→C→H→O doubling (`cayley_dickson.rs`, not compiled); `octonion.rs` (Dec 1, 9 tests): Re(a·b̄) = ⟨a,b⟩, |a·b̄| = |a||b|, structure constants ±1/0; SpiralCore v63 Fano orientation (124)(235)(346)(457)(561)(672)(713) giving L_a with L_a² = −I, anticommuting (Cl(0,7)); octonion-signed binding e_a e_b = ±e_{a⊕b} (design); CD transport mixer (q·k̄)·v at dyadic lags.
- Evidence: CD morphism term "executed 0 times out of 1,998 before its removal" (#400); collaborator orientation (123)(145)(167)(246)(257)(347)(356) fails alternativity, (e₁+e₂)(e₄+e₇) = 0 (9 Oct review); CD mixer 8.8487 vs SH 8.4660 at 3.3× cost, "Recorded as closed"; signed binding never run.
- Status: octonion research option; CD abandoned.
- Claims vs evidence: "octonion packing on Z/2²⁵⁶" — **contradicted** (not a normed division algebra); octonion binding beats XOR — **untested**.
- Lesson: non-associative algebras break the composition laws that make table serving exact; transport(q,k,k) = |k|²q makes CD attention degenerate when value = key.

### L-GEOMETRY-24: Cl(0,6) 64-element group, E8 as 15 orthogonal frames of 16, anchor orbit, 64 actions
- What: B_ij = L_iL_j (1 ≤ i < j ≤ 6) are signed permutation matrices, B² = −I; they generate a group of order 64 = {±e_S: |S| even}; it preserves the 240 E8 roots and splits them into 15 orbits of 16, each an orthogonal frame (±√2 × orthonormal basis), stabiliser order 4. R4/uor-r4 M1 uses one frame (anchor orbit of (1,1,0,…), doubled [2,2,0,…]) with BFS tables; LexLean formalises 64 actions and the 16-root orbit ("not the complete E8 root system"), 774 controls. M6 multi-digit arithmetic encodes digits as anchor roots with ternary carry. Half-integer roots: ‖x−y‖² = Hamming(signbits).
- Evidence: RECHECKED-OK (order 64; 15 × 16; frames: doubled inner products {0, −8}; Hamming identity on all 128² pairs) with my own script (`geom2.py`), independent of SpiralCore's.
- Status: live (M1 routing atlas).
- What went wrong: "15-edge graph" — only 9–13 distinct targets per root; only one of the 15 frames used ("coverage of all 240 roots never tested"); in M6 the integer u_k = r_a + s·r_b + c_in decides the arithmetic, the root only relabels it (geometry as carrier, inferred).
- Claims vs evidence: "spiralcore preserves the e8 geometry through transport" (owner, 13 Oct) — **supported** for this group (it preserves E8); "E8 transport computes" — **unsupported**.
- Lineage: SpiralCore v63–v69 (owner, Sep–Oct) → uor-r4 `spiralcore_operator.rs` (9–12 Oct) → M1 discrete trunk → LexLean R4-02 (Nov).
- Lesson: the 15-frame decomposition is a natural 4-bit-per-frame quantizer and a 15-way index that was never used; the one frame used is a 16-symbol alphabet, which is small.

### L-GEOMETRY-25: E8 = H4 ⊕ φH4 and the several E8 realisations
- What: (a) icosian E8: 2I ∪ φ·2I with ⟨x,y⟩ = 2·(rational part of Re(xȳ)) (core-42, CHARTER §3.1); (b) standard D8 ∪ (D8 + ½·1) coordinates (SpiralCore, uor-matmul, LexLean Atlas); (c) "Atlas inside E8" naming in uor-addr ADR-061 (CS-G2…CS-E8 are byte normal forms: lex-min, complement, mod-9 tag, S₄ orbit, identity).
- Evidence: (a) RECHECKED-OK (240 elements, norm 2, profile 1/56/126/56/1 from every element); (b) standard; Atlas proofs: |R| = 240, |K| = 120, srg(120,56,28,24), |Aut| = 348,364,800 = |W(E8)|/2, 3,150 D4 subsystems (prism-lexlean, VERIFIED-CODE); Atlas has no Hopf/sphere/quaternion content (grep). "A map between the two E8 realizations that carries the actions: not established" (uor-r4 anchors.rs header).
- Status: definitions live; no bridge.
- Claims vs evidence: ADR-061 "five categorical operations on the Atlas image inside E₈" — **unsupported as Lie theory** (names only); "12288 belt" — definitional product, not an E8 invariant.
- Lesson: state which E8 a component uses; the icosian E8 carries 2I actions, the D8 coset E8 carries Cl(0,6) and Weyl actions, and nothing in the repos maps one onto the other with the actions intact.

### L-GEOMETRY-26: E8 lattice codebooks for weights and stores
- What: (a) uor-matmul `E8_I8: [[i8;8];256]` = E8 × 32 sorted by norm, truncated to 256; tabulated path T[i][p][c] = Σ_t A[i,pBk+t]·decode(c,t) so the column loop is one read + one add per codeword. (b) hologram-compute `e8cb`: one u8 index per 8 weights through a widened LUT into exact i32 W8A8. (c) uor-r4: E8-256 store vs sign code (#395), E8 spatial-group store (#403), residual E8 snap (#404), E8 block codes (26 Sep), B3 RHT + E8P weight codecs on SmolLM2-360M (29 Sep).
- Evidence: (a) shell census RECHECKED-OK: 1 origin + 240 roots + 15 of the 2,160 norm-4 vectors; entries {0, ±16, ±32} (so the table build is shifts for E8 codes); tabulated path 2.6–7.2× its own AVX2 path on pre-decoded weights (DOC-CLAIM, `open`). (b) e8cb 2.16× i8 native when DRAM-bound, i8 wins cache-warm; cross-lane hash identical; no model ever quantized (DOC-CLAIM). (c) E8-256 recall@10 0.634 vs sign 0.541 at 288 bits; E8 group store negative; "in a language model, E8 trained worse than sign bits"; B3 (rechecked `archive/evidence/b3-e8-smollm2-360m-2026-09-29.json`): ΔNLL RTN-4 +0.071, RHT-RTN-4 +0.116, RHT-RTN-3 +0.728, **RHT-E8P-2 +11.60, E8P-3 +4.96, E8P-4 +3.69**; kill triggered (excess 4.89 nats). **The B3 encoder is a heuristic that "evaluates at most 512 candidate codewords out of 65,536 … NOT guaranteed to find the true nearest codeword"** (rechecked `crates/uor-r4-training/src/b3_e8_codecs.rs:209-219`), row scale fixed at rms·0.7071, and E8P at 4 bits being 5× worse than scalar at 3 bits is a sanity failure — RECHECKED-DIFFERS: B3 measured a defective encoder, not E8.
- Status: (a)(b) live kernels, not used by R4; (c) abandoned.
- Claims vs evidence: "E8 snapping guarantees zero-collision quantization" (wasm-chat docs) — **contradicted**; "E8 lattice quantization is 4.89 nats worse than RTN" (archive-26) — **unsupported** (implementation defect); "E8 codes win at equal bits on storage, lose in an LM" — **supported** for the store tests.
- Lineage: #395 (Aug) → uor-matmul E8 (Jul–Aug; #622 standing decision: any future static E8-256 store adopts `uor_matmul_codec::e8`) → hologram e8cb (9 Jul) → B3 (29 Sep) → 8 Dec E8/TurboQuant proposal (L-33).
- Lesson: E8 is the right block size for compression (literature: QuIP#), but the one weight test used a broken encoder; the valid evidence is store-level only.

### L-GEOMETRY-27: Fixed H4/E8 addressing codebooks vs k-means (D5 contest, 28 Sep)
- Evidence (RECHECKED-OK `archive/evidence/addressing-contest-2026-09-28.json`): recall@1 oracle 0.993, k-means-120 0.9813, **h4-rht 0.9696** (−1.17 pt, outside the 1-pt bar on the full tail, inside on the ≥32-token slice 0.6 pt), e8-rht 0.945, sign4 0.8977; "H4/E8 decode to unit-norm roots and k-means to raw centroids; no gain channel in any arm; the geometric-versus-ordinary contrast is confounded by magnitude".
- Status: NOT QUALIFIED ("retires this index configuration … does not disprove geometric mechanisms").
- Lesson: compare codebooks with the same gain channel; otherwise the test measures magnitude.

### L-GEOMETRY-28: E8 orbit memory in place of the MLP
- What: two 8-D query halves → nearest E8 root in O(8); candidates = the 16-root Cl(0,6) orbit; 240² slots; top-8 read weighted by rank table × σ(βs+γ).
- Evidence (RECHECKED-OK `archive/labs/e8-orbit-memory-2026-10-11`): D256 dense 1.4078 BPB; learned product keys +0.010; **E8h (half the layers) +0.033**; E8a +0.116; orbit entropy 3.85–3.87/3.91 bits. Nov FBS E8 address memory 188→218, 225→254 exact replies of 1,108.
- Status: PARKED.
- Claims vs evidence: "fixed E8 geometry is credited" — **contradicted** ("P beats E8h by 0.023, about 4× the noise").
- Lesson: fixed lattice keys address well (healthy entropy) but learned keys store better.

### L-GEOMETRY-29: R4 E8 CSR cell readout
- What: v2/v3 readout: pick top-2 of 256 "E8 cells" (cell = token/16), then score 16 candidates each.
- Evidence: top-2 cell hit 15.7% (VERIFIED-LOG); "17% E8 cell-routing bottleneck" (v4 brief); replaced by exact argmax over 4,096 rows (UORL v4, d6fc671).
- Claims vs evidence: "E8 cells" — **contradicted** (cells are token-id buckets; no lattice involved).
- Lesson: a name is not a structure (s2-origin "name before structure").

### L-GEOMETRY-30: Ternary bit-plane popcount arithmetic
- What: w ∈ {−1,0,1} as planes P, N (P∧N = 0); for binary x, Σw_ix_i = popcnt(P∧x) − popcnt(N∧x); multi-bit x by planes Σ_b 2^b(…). Instances: R4 3-plane signed INT4 activations with 4 popcounts per plane (`TernaryBitPlaneMatrix`, rechecked doc comment `lib.rs:298-300`); uor-r4 exact popcount layer with both gradients (44.2M-param dense ternary core); D97 `UORTRN01` server (8 unsigned planes, AND+popcount, not XOR); R4 WASM `i8x16.popcnt` Horner kernel with relaxed-SIMD float FMA scaling.
- Evidence: popcount identity "5,000 random trials, exact every time" (GH#2263); core forward/grad_w error 0, grad_x 1.3e-5, 0.134 ms (13.6 GMAC/s); ternary core 5.4984 bits vs sheet 5.6238, bits rise after ~4k steps; D97 server 1,014–1,094 tok/s (Ryzen 9 9950X, one thread, target-cpu=native), integer vs float next token 254/256, 220/225, 217/220, greedy text identical 2/10, 3/16; chat 0/8 (VERIFIED-LOG); R4 init bug E[w] = +0.25 on every matrix v1–v9 (VERIFIED-LOG), LCG bit-0 alternation then SplitMix64 fix.
- Status: live (R4, D97, ternary core).
- Claims vs evidence: "XOR/popcount" (survey wording) — **partly** (AND+popcount for ternary × binary; XOR gives Hamming, not the dot); "served layer in {−1,0,1} is not a matmul" (D97 reading of CHARTER §3.3) — a definitional ruling, not a result.
- Lineage: N3mesis XOR review (9 Oct) → D74 READY (24 Oct) → ternary core (late Nov) → D97 (7 Dec) → R4 (Dec).
- Lesson: ternary is the quantization that actually shipped; it has no geometric content, and every line that used it trained in float and served in integers with a per-token seam.

### L-GEOMETRY-31: STE / QAT training methods and their failures
- What: (a) R4: AdamW on float shadow weights, CUDA "Q15 bit-plane commit" STE each step, row-scale caps (v12/v14), BPTT through SH memory. (b) D97 `uor-r4-ste-train`: candle port of the MatMul-free LM (arXiv 2406.02528), BitLinear modes Ste/Capture/Frozen (Frozen allows finite-difference checking of the STE gradient, Gate G), 1.5-entmax Fenchel–Young loss, gates z²/(1+z²). (c) Sept: 4-bit QAT recipe; D4 geometric S1 QAT. (d) 3 Nov: "QAT stand-in omitted PRODUCT_EXP = −32 (gradient wrong, 8.6×)". (e) Nov: quantized readouts trained on 64 selected candidates.
- Evidence: (c) 4-bit QAT rejected (+0.059/+0.080 > 0.05); **D4 S1 QAT: exported 4-bit integer engine within +0.0106 nats of its float model (gate 0.02), bit-identical to NEON**; dialogue QAT +0.0032 nats but greedy agreement 5/58 (needs 29) (DOC-CLAIM). (d) SESSION. (e) ternary popcount readout 8.6591 bits / top-1 103 / 6% served↔dense recall vs fp32 5.9155 / 303 / 96% ("disagrees with its own dense path on 94% of rows while train loss was lower"); int8 per-row readout 5.8358 (better than fp32); int8 core 0/2033 (does not train). (b) TinyStories 61.27% next-token; chat 0/8.
- Status: R4 STE live; D97 live; others superseded.
- Claims vs evidence: "train = serve bit-identical" (D85) — **partly** (per token yes; greedy text diverges after one pick difference: 2/10, 3/16); "QAT recovers quantization loss" — **mixed**: yes for 4-bit S1 (+0.0106), no for single icosian and activation snaps (L-19), harmful for candidate-only readouts.
- Lesson: STE works when the quantization grid is fine relative to the weight distribution (4-bit, two-term icosian) and fails when it is coarse (one icosian, ternary readout); and QAT measured by loss on a subset can destroy agreement on the full output.

### L-GEOMETRY-32: Gemma-4 E4B 1.58-bit QAT detour (Tsallis-16)
- What: every linear → `TernaryLinearQAT` (per-32 block scale mean|w| or max|w|/7, STE blend α ramped to 1), 6-bit activation STE, Tsallis-16 attention u = clamp(1+(z−z_max)/16, 0, 1), w = u¹⁶/Σu¹⁶; PagedAdamW8bit; KL recovery to a cached FP16 teacher; export UOR4 v3 + D11 draft table.
- Evidence (VERIFIED-LOG, r4): zero-shot ternary = gibberish; Tsallis path received attention_mask = None → no causal mask, loss "collapsed to 0.005" by copying the future; after fix leak 0.0, loss 4.07 → ~1.7; 871–893 tok/s training, 17.36 GB; step 8,000 loss 2.15, export 2,818,639,612 B, SNR 5.59 dB, sparsity 30.8%, probes 4/6; KL pass 6/8.
- Status: abandoned 11 Dec 16:19 ("switching from the Gemma-4 dense QAT detour to our 100% native UOR-R4 architecture").
- Claims vs evidence: 1.58-bit QAT of a pretrained dense model recovers it — **partly** (6/8 probes, no held-out metric).
- Lesson: a custom attention kernel must be tested for causal leakage before any loss is believed; QAT of a float backbone contradicts the no-matmul charter and was dropped for that reason (inferred).

### L-GEOMETRY-33: Qwen3.6-35B-A3B ternary conversion and the "TurboQuant 4D" request (8 Dec)
- What: stage-0 gate ‖Δconv − Δref‖/‖Δref‖ ≤ 0.05 per block with entmax-1.5 routing; then claude-536's Hopf weight code (L-21).
- Evidence: G0 0.517 / 0.544 vs 0.05 FAIL; arm 2 stopped at step 800 (val 0.42 vs 0.05): "ternary rounding of trained weights is the failure" (commits 82fb0e5a4, 068244da1); Hopf code worse than rotated scalar (c5a643d8f).
- Status: abandoned 8 Dec 18:06 for the Gemma plan.
- Lesson: ternary post-training rounding of a large MoE fails by an order of magnitude; the geometric code tried as a rescue was the weaker (grid) variant.

### L-GEOMETRY-34: Geometry-as-decoration engines
- What: (a) uor-r4-wasm-chat: 512-d VSA, projection to 8-D, E8 nearest-point snap, CORDIC Q16 Hopf angles, around Qwen-2.5-0.5B-class transformer weights. (b) LexLean UORR4V14 "Hopf–Poincaré–Zeta–Icosian engine": Hopf spinor cells over 16 orthants, Poincaré shell, 120-vertex icosian snap, 64 zeta phases, over bigram counts of 8 hard-coded self-descriptive paragraphs.
- Evidence: (a) WebGPU tok/s figures are hard-coded literals (`benchmark_geometric_core.rs:138-151`), `score_candidates_json` has no caller (VERIFIED-CODE); (b) VERIFIED-CODE; "10,000+ tok/s" is emission of counted continuations.
- Status: superseded.
- Claims vs evidence: "zero-collision topological quantization" — **contradicted**; "recompiled Qwen3" (V14 name) — **contradicted**.
- Lesson: geometry wrapped around a model that does the work is decoration; the audit test is "remove the geometry and see what changes".

### L-GEOMETRY-35: Exact Clifford object store with U(1) speaker isolation
- What: hash table keyed by SplitMix64 over carrier planes + S³ state + Cl(0,6) frame + token; `recall_exact` requires same speaker (U(1) phasor test) with Hopf S² geodesic tie-break; recalled token +2048 logit.
- Evidence: Rung 1 recall 100% at 64…4,096 tokens, 0 cross-speaker leaks, store-off 0% (VERIFIED-LOG) — at every stage incl. 20-step smoke models.
- Status: live.
- Claims vs evidence: "network recall" — **unsupported** (the test measures the hash table).
- Lesson: a deterministic lookup bolted to the logits cannot rank models; geometry in the key adds nothing a hash lacks.

### L-GEOMETRY-36: ℝ⁴ / H⁴×H⁴ precursors
- What: (a) "R4 spinning-top": n ↦ n^ρ(c₁,c₂) ∈ ℂ² ≅ ℝ⁴ with c_j = mean of e^{2πin/m} over moduli, precession/nutation along primes, permutation-tested against zeta frequencies (16 Feb 2026) — the first mathematical "R4". (b) H4×H4 coupled field / Geometry Router (Mar). (c) Product H⁴×H⁴ field with discrete complex route keys.
- Evidence: (a) p = 0.111 = 1/9 with 8 permutations; IID-shuffle null destroys autocorrelation (z saturates at 25) — invalid test (prime-analysis, inferred from code). (b) one number: set_num_threads(1) 1.87× (DOC-CLAIM).
- Status: abandoned.
- Lesson: "R4" began as ℝ⁴ = ℂ², which is exactly the space where the Hopf map lives; the later quaternion work is the coherent form of that intuition.

## Results table (reconciled)

| Metric | Value | Baseline / control | Line | Date | Source | Class |
|---|---|---|---|---|---|---|
| Sector footprint exponent | K^0.572 (K 25–400) | permuted cols K^0.814; dense K^1 | AMR proxy | Mar 2026 | AIR INC-0144…; Z1 | VERIFIED-LOG (AIR) |
| LM PPL PTB | Hopf 164.54, permuted 164.41 | "learned" gate 152.26 (untrained); dense 135.14 | INC-0171/0172 | 26–27 Mar | AIR results json | VERIFIED-LOG; baseline invalid |
| LM PPL WT2 | Hopf 114.45, permuted 114.48 | 105.85 | INC-0173 | Mar | AIR | VERIFIED-LOG |
| Transport term | Gini 68.7% (λ=1) vs 66.7% (λ=0) | base 46.0% | INC-0147 | 13 Mar | KILL_LIST | DOC-CLAIM |
| Sector occupancy | 7/512 → 43/512 → 456/512 | — | uor-r4 #303/#306 | 31 Jul–Aug | archive | DOC-CLAIM |
| Sector-filter MRR | 0.0045 | 0.0743 pre-remediation | #430 | Aug | archive | DOC-CLAIM (occupancy-confounded) |
| 2I snap of uniform S³ | mean 14.76°, max 22.24°, MSE 0.0705 | k-means-120 0.0720, random 0.105 | Role 2 | Sep | kb doc 12; recomputed | RECHECKED |
| Gain–shape MSE/dim @2 b/dim | 600-cell 0.107; Hopf grid 0.132–0.135 | scalar 0.115–0.1175; E8P 0.089; Shannon 0.0625 | review; claude-536 | 25 Sep; 8 Dec | FINAL §6.1; c5a643d8f | RECHECKED |
| vs TurboQuant-MSE | +0.19…+0.93 dB (H4), +0.85–1.22 (E8) | TurboQuant-MSE | review | 25 Sep | quant.md | DOC-CLAIM |
| ℤ[φ] LUT scorer | recall@10 0.483 | float 0.482 | review | 25 Sep | FINAL | DOC-CLAIM |
| A5 tracking, 2I snapped | 4/5 runs exact to L=4,096 | float 0.62–0.74 | review sandbox | 25 Sep | statetrack.md | DOC-CLAIM |
| A5 lanes in the LM | A5 0.039 @128; text +0.121 nats; quaternion mean Δ +0.027 | lane-free (none) | B1 Stage B | 27–28 Sep | b1-finite-group-lanes json | RECHECKED |
| Quaternion transport | −0.071/−0.077 nats vs identity | identity transport | geometric stack | 26–28 Sep | archive/integration | DOC-CLAIM |
| Addressing recall@1 | h4-rht 0.9696, e8-rht 0.945 | k-means-120 0.9813 | D5 contest | 28 Sep | addressing-contest json | RECHECKED |
| E8P weight codec ΔNLL | 2-bit +11.60, 3-bit +4.96, 4-bit +3.69 | RTN-4 +0.071, RHT-RTN-3 +0.728 | B3 SmolLM2-360M | 29 Sep | b3 json | RECHECKED; encoder defective |
| S1 4-bit QAT | +0.0106 nats vs float | gate 0.02 | D4 geometric S1 | Sep | archive/integration | DOC-CLAIM |
| Quaternion weights | Q256 1.4959 BPB | D152 1.5136 (equal params); D256 +0.088 better | 11 Oct | lab README | RECHECKED |
| Icosian single snap | +0.141 post-hoc; +0.103 (f32 norm) / +0.140 (2^e) trained | Q256c 1.4944 | 11 Oct | icosian-qat | RECHECKED |
| Icosian pair + 2-bit mantissa | 1.5148 BPB | D152 1.5136 | 11 Oct | icosian-mantissa | RECHECKED |
| Activation snap | +0.0196 post-hoc, +0.0231 STE | QM2g 1.5148 | 11 Oct | activation-snap | RECHECKED |
| E8 orbit memory | E8h +0.033, E8a +0.116 BPB | D256 1.4078; product keys +0.010 | 11 Oct | e8-orbit-memory | RECHECKED |
| E8-256 store recall@10 | 0.634 | sign 0.541 @288 bits | #395 | Aug | #622 quote | DOC-CLAIM |
| e8cb kernel | 2.16× i8 (DRAM-bound native), 1.39× wasm | i8 | hologram-compute | 9 Jul | commit b3bd4394 | DOC-CLAIM |
| Tabulated E8/codebook GEMV | 8.4 vs 1.1 Gmac/s (m=1) | own AVX2 on decoded weights | uor-matmul | 2026 | benchmark-reports | DOC-CLAIM |
| Hamilton gate | top-1 float/int agreement 17–20% | identity gate | FBS | 22 Oct | lab sheet | DOC-CLAIM |
| FBS serve speed | 272 → 3,042 → 4,829 tok/s | — | Apple M1 | Oct | claude-163/169/177 | VERIFIED-LOG |
| Causal dyadic SH mixer | 5.917 bits (−0.186) | control 6.103; box 5.948 | OMEE | 25–26 Nov | ARM-E | DOC-CLAIM |
| SH vs Walsh | 6.2706 vs 6.3470 / 6.3230 | control 6.5309 | OMEE | Nov | r4labs-18 | DOC-CLAIM |
| Ternary core | 5.4984 bits, top-1 349/2,033 | sheet core 5.6238 / 330 | backend | late Nov | OMEE | DOC-CLAIM |
| Ternary popcount readout | 8.6591 bits, 6% served↔dense | fp32 5.9155, 96% | R4L | Nov | 88c5e8c99… | DOC-CLAIM |
| D97 integer server | 1,014–1,094 tok/s; greedy match 2/10, 3/16; chat 0/8 | float trainer | claude-534 | 7 Dec | loop | VERIFIED-LOG |
| Qwen3.6 ternary G0 | 0.517 / 0.544 | bar 0.05 | claude-536 | 8 Dec | 82fb0e5a4 | VERIFIED-LOG |
| Gemma-4 ternary QAT | step 8k loss 2.15, SNR 5.59 dB; probes 4/6; KL 6/8 | zero-shot gibberish | R4 | 9–11 Dec | r4 session | VERIFIED-LOG |
| R4 rotor norm drift (simulated) | |q| 1.01–1.04 @1,024; up to 1.40 @16,384 | unit | R4 v8 arithmetic | — | geom5.py | RECHECKED (sim) |

## Re-verification log (25 checks)

| # | Claim | Result | Note |
|---|---|---|---|
| R1 | `w_rotor` never trained (r4-04) | RECHECKED-OK | R4@7252cc3: only init `model.rs:557`, IO, kernel reads `gate1.cu:215,265`; no grad buffer |
| R2 | R4 S³ state is a unit quaternion | RECHECKED-DIFFERS | never renormalised (`model.rs:1005`); simulated drift above |
| R3 | "Exact radial-preserving Hopf projection S³→S²×S¹" (R4 `lib.rs:163`) | RECHECKED-DIFFERS | one-chart local trivialisation, default (1,0) at z₁ = 0; no radius |
| R4 | R4 v2–v7 router is a hash, not a 600-cell search | RECHECKED-OK | `lib.rs:254-299` |
| R5 | `hopf_metric.rs` has an integer Q30 Hopf map | RECHECKED-OK | `:710`; docs' "decodes to f64" refers to `prime_route_attention.rs:547` (different type) |
| R6 | 2I = 24 + 96, closed, 9 classes, 600-cell 720 edges degree 12 | RECHECKED-OK | geom.py |
| R7 | π(2I) = 30 points × fibre 4 | RECHECKED-OK | geom.py |
| R8 | 2I ⊃ Q₈: 15 cosets × 8, no intra-coset edges | RECHECKED-OK | intra inner products {0,−1} (Stage 1 said {0,±1}) |
| R9 | E8 = 2I ∪ φ2I (rational-part metric), profile 1/56/126/56/1 | RECHECKED-OK | geom.py |
| R10 | Cl(0,6) group order 64; 15 orbits of 16; frames; half-integer Hamming = ‖·‖² | RECHECKED-OK | geom2.py |
| R11 | 2I snap mean 14.76°, max 22.2°, MSE 0.0705 | RECHECKED-OK | exact covering radius 22.2388° |
| R12 | q·k = Σ|q_b||k_b|Re(q̂_b⁻¹k̂_b) | RECHECKED-OK | numeric |
| R13 | 600-cell gain–shape 0.107 vs scalar 0.117 @2 b/dim | RECHECKED-OK | 0.1071 vs 0.1175 |
| R14 | claude-536 Hopf grid 0.135 vs scalar 0.115 @2 b/w | RECHECKED-OK | my grid 0.132 (1,1,2,4 bits) |
| R15 | ℤ[φ] decay grows log₂φ ≈ 0.694 bits/step | RECHECKED-OK | geom4.py |
| R16 | integer small rotations: 157, finest 7.15°, 15 rational | RECHECKED-DIFFERS | 157 ⇔ k = 0…5 (finest then 3.58°); 7.15° ⇔ k ≤ 4 (131 rotations); rational count depends on counting tuples vs rotations |
| R17 | uor-matmul `E8_I8` = 1 + 240 + 15 | RECHECKED-OK | entries {0,±16,±32} |
| R18 | dyadic SH mixer is an SH operator | RECHECKED-DIFFERS | taps ≈ uniform on lags 1–16 (geom6.py) |
| R19 | icosian lab numbers | RECHECKED-OK | interpretation of "STE does not recover" differs (L-19) |
| R20 | B1 Stage B FAIL | RECHECKED-OK | json |
| R21 | D5 contest numbers and magnitude confound | RECHECKED-OK | json |
| R22 | B3 "E8 4.89 nats worse" | RECHECKED-DIFFERS | encoder heuristic ≤512/65,536; 4-bit E8P worse than 3-bit scalar |
| R23 | HQMQ prior art | RECHECKED-OK | arXiv 2605.27646 read |
| R24 | Hopf-MoE q is a hash, π never applied | RECHECKED-OK | `uor-r4-hopf-train/src/model.rs:30-50` |
| R25 | global SH mix leaks; header says so | RECHECKED-OK | `sh_mix.rs:11-12` |

## Contradictions

1. **PTB numbers for INC-0171.** `Geometric Routing, Hopf, and Hex Hashing.pdf` (Prime-Analysis) gives 97.20 / 104.98 / 105.02; AIR `inc0171_lm_integration.json` gives 152.26 / 164.54 / 164.41. The JSON is sourced; the PDF figures appear nowhere in AIR (prime-analysis grep). Right: the JSON.
2. **Integer vs float Hopf map in uor-r4.** Docs ("does not mean the Hopf map runs in integers") vs Stage 1 code ("exact integer Q30 version"). Both are right about different types: `prime_route_attention::UnitS3Q30::hopf` decodes to f64; `native_geometric::hopf_metric::UnitS3Q30::hopf_project` is integer (rechecked). Neither is "exact" (truncating shifts).
3. **"Training the snap in does not recover it" (icosian QAT).** Lab README compares QSe (2^e norm) with a post-hoc probe that kept an f32 norm; the like-for-like f32-norm QAT arm (QSf +0.103) beats the post-hoc +0.141. Core docs say "trained-in +0.103 to +0.140 (negative)". Both numbers right; the conclusion holds only for the 2^e-norm arm.
4. **B3 E8 kill vs the encoder's own limitation note.** archive-26 / gapfill-20 report "3-bit E8 4.89 nats worse than 4-bit RTN" as a negative for E8; the code says the encoder is a heuristic over ≤512 of 65,536 codewords. The kill measured the encoder.
5. **Two-icosian result vs dense.** core-19 "+0.0012 vs dense"; labs-20 "+0.020". Same run: +0.020 vs float quaternion Q256c, +0.0012 vs dense D152. Both right.
6. **"S³ → S² × S¹".** R4 code comment, Studio HUD, Z5 preprint, V14 doc, owner chat vs uor-r4 docs and survey 05. Topologically the docs are right (L-06).
7. **`w_rotor` init line.** Survey 02 `model.rs:510`; Stage 1 r4 `model.rs:557`. At R4@7252cc3 it is 557; 510 is presumably an earlier version. Not material.
8. **Spiralcore "15-edge graph" on 16 roots vs 9–13 distinct targets per root** (v69 page; Stage 1 spiralcore). The latter is right.
9. **Intra-coset inner products in 2I ⊃ Q₈.** spiralcore-32 "∈ {0, ±1}"; recomputed {0, −1} (−1 for antipodes). Consistent (subset), more precise.
10. **SH vs Walsh.** r4labs-18 "dyadic SH 6.2706 beats Walsh 6.3230 … the class effect is real, the butterfly is not the keeper"; labs-05 "Walsh … equivalent to SH at endpoint" (6.3470 vs 6.2706). Two panels, 2 seeds each, gaps 0.05–0.08; labs-04 itself says SH vs box is inside noise. Recomputed taps show both are dyadic averages; "SH beats Walsh" is a weak claim.
11. **Small integer rotations (R16).** "157 rotations, finest 7.15°, 15 rational norm" cannot all hold for one k range.
12. **Hopf coordinates used in AMR.** early-routing: LM used dims (0,1,2,3) though a comment says "after PCA"; release bundle (3,65,2,21). Different artefacts; neither is a learned ℂ² structure.
13. **E8 realisations.** CHARTER §3.1 E8 = H4 ⊕ φH4; SpiralCore/uor-matmul/Atlas use D8 ∪ (D8+½). Not a contradiction of fact, but documents speak of "the E8" as one object; the action-carrying map between them is "not established".
14. **"Alive experts 118–120/120" as health** vs ~80% dead hidden units (v8 brief). Both true; the first measures selection, not use.

## Figure specs

1. **The data structure (hero figure).** A 48-dim vector split into 12 coloured 4-blocks; each block shown as an arrow in ℝ⁴ factoring into a gain bar r_b and a point u_b on a stylised S³ (drawn as a 3-ball with antipodal identification legend). Right panel: q·k = Σ |q_b||k_b| Re(q̂_b⁻¹k̂_b) with the 9-entry class table (values ±1, ±φ/2, ±½, ±1/(2φ), 0) as a coloured strip. Data: A3/A4; values from `geom.py`.
2. **Hopf fibration with charts.** Stereographic projection of S³ to ℝ³ showing nested tori of fibres (Villarceau circles); the base S² beside it with the two charts (north: arg z₁, south: arg z₂) and the transition δ on the overlap; the singular fibre over the south pole highlighted, annotated "R4 v8 returns (1,0) here". Caption: "S³ is not S²×S¹". Code refs L-06.
3. **2I under the Hopf map.** The 120 icosians projected to S²: 30 points (vertices of an icosidodecahedron-type two-fold orbit), each with 4 fibre ticks. Data: `geom.py` (Hopf image), retained-fibre test arms as a side legend (6b + 2b vs 8b).
4. **Quantizer comparison bar chart.** MSE/dim at ≈2 b/dim on Gaussian: Shannon 0.0625, E8P 0.089, unconstrained 4-D 0.098, 600-cell gain–shape 0.107, scalar Lloyd–Max 0.1175, Hopf-coordinate grid 0.132; second panel Voronoi-cell shape illustration (round 600-cell cell vs sliver grid cell near the pole). Data: FINAL §6.1, `geom3.py`, `geom7.py`, claude-536 commit.
5. **Icosian QAT ladder.** Horizontal waterfall from float quaternion 1.4944 BPB: single icosian post-hoc +0.141, trained f32 +0.103, trained 2^e +0.140, pair f32 +0.016, pair 2^e +0.071, pair + 2-bit mantissa +0.020 (= dense D152), + activation snap +0.040; bits per quaternion on a secondary axis (128 → 10 → ~19–20). Data: four lab READMEs.
6. **Hopf routing null.** Grouped bars PTB/WT2: learned(untrained) / Hopf / permuted / dense; annotate "baseline gate has no gradient", "permuted = same partition". Data: AIR JSON.
7. **Dyadic SH mixer taps.** Stem plot of taps vs lag (1…256) for n = 512 and 1024 next to the Walsh all-+1 taps; caption "both are dyadic averages". Data: `geom6.py`.
8. **E8 as 15 orthogonal frames.** 15 small cross-polytope glyphs (16 roots each) arranged 7 integer-type (labelled e₁…e₇) + 8 half-integer; the anchor frame highlighted as the only one used by M1; BFS depth ≤2 graph of the anchor orbit with 9–13 distinct targets per node. Data: `geom2.py`, `build.rs`.
9. **Two E8s.** Side-by-side: icosian E8 (2I ∪ φ2I, H4 symmetry, 1/56/126/56/1) and D8-coset E8 (Cl(0,6) / Weyl symmetry); a dashed arrow "map carrying the actions: not established".
10. **Codebook ladder E8 shells.** Shell census of `E8_I8`: origin, 240 roots, 15 of 2,160 norm-4 points, annotated "not Weyl-invariant"; beside it B3 ΔNLL bars with the encoder-limitation callout. Data: `e8.rs`, b3 json.
11. **Lineage river (Mar 2026 → Dec 2026).** Swimlanes: Hopf routing (AMR → prime-router → uor-r4 sectors → parked → Hopf-MoE hash), 2I/icosian (placement → transport snap → icosian weights → R4 120 experts), E8 (stores → B3 → orbit memory → M1 frame), SH (Golden Harmonics → harmonic memory → R4 hmem → dyadic mixer), quantization (S1 QAT → icosian QAT → ternary core → D97 → Gemma QAT). Mark kills with ✕ and dates. Data: Lineage fields.
12. **The ℤ[φ] no-go.** Plot of log₂|coefficients| vs steps for repeated ×φ⁻¹ (Fibonacci growth) vs ×φ⁻¹ with rounding each step; inset: "exact lanes = group lanes only". Data: `geom4.py`.
13. **R4 rotor drift.** |q| vs token index (log x) for three spreads from `geom5.py`; secondary curve |π(q)| = |q|². Caption: "no renormalisation".
14. **A5 lanes: capability vs LM.** Left: accuracy vs sequence length for snapped 2I lanes vs float vs diagonal SSM (review numbers); right: Stage B text ΔNLL per seed for Quaternion/Phase/Reflection lanes (B1 json). Caption: "exact state tracking, no text benefit".

## Lessons summary (≤400 words)

The geometry was right more often than the experiments that used it. The mathematics recomputed here holds: 2I is a closed 120-element group with 9 conjugacy classes; blockwise scores reduce exactly to gains times a class function, so a 600-cell snap turns attention or readout into table lookup; E8 is 2I ∪ φ2I and also 15 orthogonal Cl(0,6) frames; a 600-cell gain–shape code beats scalar quantization by about 1 dB. Where it went wrong is in four repeated patterns.

**Name before structure.** "Hopf routing" binned four arbitrary coordinates; R4's "H4 120-icosian router" hashed signs and a counter; "E8 cells" were token-id buckets; "Hopf phase bias" is a golden-ratio hash of (id mod 4096, position); "S³ → S²×S¹" is a single chart. In none of these did the model compute the structure on its own state.

**Untrained or unnormalised geometry.** R4's rotor has no gradient and its state is never renormalised, so the S² point that feeds the SH memory is a fixed random feature drifting off the sphere.

**Wrong controls.** INC-0171's learned gate had no gradient and its permuted arm was the same partition; the D5 contest dropped the gain channel; B3's E8 encoder searched under 1% of the codebook. Three of the most-cited negatives against geometry do not test what they name.

**The decisive tests were never run.** The kept-fibre Hopf feature (held 25 Oct), the 600-cell q/k class-table score (Role 2), and a served icosian-pair weight kernel (the next rung after the 11 Oct dense-level result) were each specified and never executed. The one geometric quantizer measured at dense quality (icosian pair + 2-bit mantissa, 1.5148 vs 1.5136 BPB) was dropped because float dense training was banned two days later, not because it failed. What shipped instead, ternary popcount, has no geometry.

**What to keep.** (1) Gain–shape blocks with the gain kept; shapes coded by a group orbit (2I, or E8 for compression), never by a grid in Hopf coordinates (claude-536: grid 0.135 vs scalar 0.115). (2) Exactness only where the ℤ[φ] no-go allows it: group lanes and table products; rounded, renormalised state elsewhere. (3) SH as zonal/class filters: on S³ a score depending on q̂⁻¹k̂ is a character series on 9 classes, so learning 9 numbers *is* learning the harmonic filter. (4) Every geometric claim needs a matched random-partition or random-codebook control at equal bytes, with the gain channel identical.

## Coverage

| Source set | Items | Read fully | Skimmed | Not read |
|---|---|---|---|---|
| Stage 1 MECH entries with ≥3 theme keywords | 126 | 95 (selected, full text) | 31 (headings + keyword lines; outside theme on reading: harness, tokenizer, roadmap, MUDBench, Atlas-unrelated) | 0 |
| Stage 1 other theme references (search for S²×S¹, Hopf, icosian, TurboQuant, HQMQ, QAT) | all 18 files grepped | hits read | — | — |
| Stage 2 period summaries | 5 | s2-origin, s2-oct-nov, s2-nov-dec theme rows | s2-sep-oct, s2-aug-sep | session files (81) not read individually; relied on period summaries |
| Survey notes | 01, 05 relevant sections | read | 02, 06 | 03, 04 |
| Checkouts | R4, UOR-Foundation/uor-r4, uor-matmul | cited files opened (≈20 files) | — | hologram-compute, AIR, prime-router code (relied on Stage 1 VERIFIED-CODE) |
| External | HQMQ paper | read (AI report) | — | TurboQuant, PolarQuant, QuIP#, Parzanchevski–Sarnak (cited by sources; not opened) |

Not re-verified (left at Stage 1 class): AMR footprint law, INC-0171 code-level gate bug (AIR checkout not opened by me), Hopf-MoE parity gates, D97 server speeds, Gemma QAT logs, golden-gate counts, review sandbox numbers other than those recomputed.

## Open questions for Casey

1. Was `w_rotor` meant to be learned? If yes, the R4 "Hopf geometry" has never trained; if no, should it be removed or replaced by a renormalised trained rotor?
2. Do you want the "S³ → S² × S¹" phrasing replaced everywhere by "S³ → S² with a kept fibre phase in a stated chart"? (The R4 code comment and Studio HUD use the product form.)
3. The 11 Oct icosian-pair + 2-bit mantissa model reached dense quality and was then stopped by the float-training bans. Should the thesis present it as the strongest positive result for "Hopf/2I as the quantization data structure", and should it be rerun under current rules (ternary activations, integer serving)?
4. The B3 E8 negative used a heuristic encoder covering ≤512 of 65,536 codewords. Do you accept that it is not evidence against E8, and is an E8 (QuIP#-style) weight code still of interest for R4?
5. Which E8 do you mean when you say "E8" for R4: the icosian E8 (2I ∪ φ2I, H4 symmetry) or the D8-coset E8 used by SpiralCore/Cl(0,6)? Was a bridge between them ever worked out (anchors.rs says not)?
6. The Role 2 design (600-cell q/k class-table attention) is the cleanest form of your thesis and was never built. Was it dropped deliberately on 26 Sep, or lost in the rule freeze?
7. Who wrote `train_uor_r4_gpu.py` and its `compute_token_hopf_s3`? Was the hashed S³ point intended as a positional feature, or as a stand-in for a learned Hopf state?
8. Is the SH you have in mind harmonics on S² (what all code uses) or on S³ = SU(2) (characters χ_ℓ, multiplicity (ℓ+1)²)? The latter is what a quaternion state would naturally carry.
