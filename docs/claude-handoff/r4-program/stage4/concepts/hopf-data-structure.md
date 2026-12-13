# Chapter: Hopf, spherical harmonics and the S³ data structure

*Stage 4 concept chapter, written 13 Dec 2026. Sources are cited in brackets: Stage 3 ledger ids (L-GEOMETRY-NN, L-READ-NN, L-MODELS-NN), Stage 1 mechanism ids (MECH-…), or repository paths at a stated commit. "Ledger A1–A8" and "ledger C1–C8" are the sections "A. The strongest correct version" and "C. Untested" of `stage3/ledger-geometry.md`. Every count marked "recomputed" was re-derived for this chapter with `python3 -I /home/user/scripts/hopf-chapter/verify.py` and `figdata.py`; figure data are in `/mnt/project-files/r4-program/stage4/data/hopf-data-structure-fig*.csv`.*

## 0. The claim, and how this chapter tests it

Casey's thesis for the programme is: *"Hopf and spherical harmonics is essentially our data structure, and that enables nanoquantizations like QAT and our own architecture."* This chapter does three things with that sentence.

1. It states the strongest version of the thesis that is mathematically correct. That version is more precise than the slogan. It is not "S³ = S² × S¹", which is false, and it is not "route tokens by Hopf sectors", which was measured and failed. It is this: **cut every vector into 4-blocks; store each block as a gain times a unit quaternion; code the unit quaternion as an element of the binary icosahedral group 2I (the 600-cell); then every inner product becomes gains times a 9-entry class table, and learning that table is learning a harmonic filter on S³ = SU(2).** The Hopf fibration is the right picture of that space and a useful chart on it. It is not the quantizer itself.
2. It goes through what was built and measured, piece by piece, with numbers and baselines.
3. It marks what was never tested. Three of the decisive experiments were specified and never run, and the strongest positive result, an icosian weight code at dense quality, was stopped by a rule change rather than by a failure.

Section 1 is the mathematics, Section 2 the record, Section 3 the audit, Section 4 the figures.

---

## 1. The mathematics, in its strongest correct form

### 1.1 The object: a 4-block as gain times a point of S³

Identify ℝ⁴ with the quaternions ℍ, x = a + b**i** + c**j** + d**k**. The unit quaternions form the 3-sphere S³, which is also the Lie group SU(2): the map u ↦ (rotation v ↦ u v ū of the pure quaternions) is the double cover SU(2) → SO(3), and ±u give the same rotation.

Cut any activation, weight row, query or key x ∈ ℝ^d into B = d/4 blocks x_b ∈ ℍ. Each nonzero block factors uniquely as

  x_b = r_b · u_b,  r_b = |x_b| > 0 (the **gain**), u_b ∈ S³ (the **shape**).

This is the data structure in its exact form: a vector of B pairs (gain, unit quaternion). It is invertible, uses no chart, and costs nothing to compute beyond a norm [L-GEOMETRY-21, ledger A1]. Everything else in this chapter is about how to code the shape u_b and what that buys.

### 1.2 The Hopf fibration: a twisted bundle, not a product

Write u = (z₁, z₂) ∈ ℂ² with z₁ = a + ib, z₂ = c + id and |z₁|² + |z₂|² = 1. The Hopf map is

  π(u) = (2 Re z₁z̄₂, 2 Im z₁z̄₂, |z₁|² − |z₂|²) ∈ S².

It forgets exactly one thing: a common phase. π(e^{it}z₁, e^{it}z₂) = π(z₁, z₂), and π(u) = π(u′) only if u′ = e^{it}u. So each fibre π⁻¹(p) is a great circle S¹, and S³ is a disjoint union of circles, one over each point of S². Under stereographic projection from (0,0,0,1) to ℝ³, the fibre over the north pole is the unit circle in the xy-plane, the fibre over the south pole is the z-axis (closed through the point at infinity), and the fibres over each latitude of S² fill a torus; any two fibres are linked exactly once (recomputed: Gauss linking integral = 1.000 for three pairs of fibres, `figdata.py`). The R4 code computes the same base point: `bx = 2(ac+bd)`, `by = 2(bc−ad)`, `bz = a²+b²−c²−d²` (rechecked, Casey-allard/R4@7252cc3 `uor-r4-native/crates/uor-r4-core/src/lib.rs:163-191`).

**Coordinates.** With |z₁| = cos χ, |z₂| = sin χ, χ ∈ [0, π/2], use

- height h = |z₁|² − |z₂|² = cos 2χ ∈ [−1, 1] and longitude δ = arg z₁ − arg z₂: together the base point on S²;
- fibre phase ψ = (arg z₁ + arg z₂)/2 (called α in the March code).

This is the (χ, δ, α) chart of the early routing work [L-GEOMETRY-01]. In it the round volume form of S³ is a constant multiple of dh dδ dψ. (With ψ the half-sum, the constant is 1/4: the standard form sin χ cos χ dχ dθ₁ dθ₂ and dh = −4 sin χ cos χ dχ give (1/4) dh dθ₁ dθ₂ = (1/4) dh dδ dψ, total volume 2π². The ledger's 1/8 corresponds to ψ defined without the ½; the conclusion is the same.) Consequence: for u uniform on S³, h, δ and ψ are independent and uniform (recomputed on 400,000 samples: h quartiles −0.502 / −0.001 / 0.501, pairwise correlations below 0.003). A uniform grid in (h, δ, ψ) is therefore an equal-volume partition of S³ [ledger A2].

**Why S³ is not S² × S¹.** The phase ψ is not a global coordinate. The pair (π(u), arg z₁) identifies π⁻¹(S² ∖ {south pole}) with (S² ∖ {south}) × S¹; at the south pole z₁ = 0 and arg z₁ is undefined. The pair (π(u), arg z₂) works away from the north pole. On the overlap the two fibre coordinates differ by arg z₁ − arg z₂ = δ, a transition function e^{iδ} that winds once around the equator. That winding number is the Hopf invariant, 1. Globally the bundle is twisted: S³ is simply connected, while S² × S¹ has fundamental group ℤ, so they are not even homotopy equivalent [L-GEOMETRY-06]. The correct sentence is "S¹ → S³ → S² is a principal U(1) bundle; in a chosen chart a point of S³ is stored as a base point on S² plus a fibre phase, and the chart must say what happens at its singular fibre."

This matters in code only at the singular fibre, but there it matters. R4 v8's `hopf_project_q30` uses the north chart only: when a² + b² = 0 it returns the default phasor (1, 0) (rechecked `lib.rs:172-178`). uor-r4's `fiber_u1_q30` switches to the south chart when |z₁|² ≤ 2⁻⁴⁰, so its phase jumps by δ at the switch (rechecked UOR-Foundation/uor-r4@55cbc3b24 `crates/uor-r4-core/src/native_geometric/hopf_metric.rs:727-760`). Both are legitimate choices; neither is "S³ → S² × S¹", which is what the R4 code comment, the R4 Studio HUD ("4D Hopf · S³ → S² × S¹") and several preprints say [L-GEOMETRY-06]. The uor-r4 documentation gets it right: "there is no global identification S³ = S²×S¹" (`docs/geometry/hopf-observation.md`, rechecked in [L-GEOMETRY-06]).

### 1.3 Spherical harmonics on S² and on S³

Spherical harmonics are the Fourier basis of a sphere: eigenfunctions of the Laplacian, grouped by degree, each degree an irreducible representation of the rotation group.

- **On S²:** Y_l^m, l ≥ 0, |m| ≤ l, eigenvalue −l(l+1), multiplicity 2l+1. Degrees l ≤ 4 give 1+3+5+7+9 = **25** functions (recomputed), which is exactly R4's 25-value basis [L-GEOMETRY-11].
- **On S³:** hyperspherical harmonics of degree ℓ, eigenvalue −ℓ(ℓ+2), multiplicity **(ℓ+1)²**; degrees ℓ ≤ 4 give 55 functions (recomputed). Because S³ = SU(2), Peter–Weyl gives the same space a group-theoretic form: L²(SU(2)) = ⊕_j V_j ⊗ V_j*, j = 0, ½, 1, …, and the degree-ℓ harmonics are spanned by the matrix entries of the Wigner D-matrices D^j_{mm′}(u) with j = ℓ/2 [ledger A7].
- **Class functions.** A function on SU(2) that depends only on the rotation angle (equivalently on Re u = cos θ, where u = cos θ + sin θ n̂) is a class function. It expands in the characters χ_ℓ(θ) = sin((ℓ+1)θ)/sin θ, ℓ = 0, 1, 2, … .
- **Zonal kernels.** A rotation-invariant kernel K(x·y) on a sphere expands in Gegenbauer polynomials; choosing its coefficients is choosing a filter on harmonic degrees.
- **Hopf and harmonics.** Under the Hopf circle action, L²(S³) splits into sections of charge k (monopole harmonics on S²), not into L²(S²) ⊗ L²(S¹). This is the harmonic-analysis form of "not a product" [L-GEOMETRY-06].

Every piece of "spherical harmonics" code in the repositories uses S² harmonics or Legendre polynomials on a circle of positions. None uses characters χ_ℓ, Wigner D-matrices or harmonics on S³ [ledger C8]. Section 1.5 shows why S³ is the one that matters for this data structure.

### 1.4 The block score is gains times a class function, and on 2I a 9-entry table

For q, k ∈ ℝ^{4B} split into blocks,

  **q·k = Σ_b |q_b| |k_b| · Re(q̂_b⁻¹ k̂_b),**

because for unit quaternions q̂⁻¹ = q̄ and Re(q̄ k) is the Euclidean inner product of the 4-vectors (recomputed for B = 12, d = 48) [L-GEOMETRY-20, L-READ-27]. The second factor depends only on g = q̂_b⁻¹ k̂_b, and only through Re g = cos θ: it is a class function on SU(2).

Now restrict shapes to a finite subgroup. The binary icosahedral group **2I** has 120 elements: the 8 units ±1, ±**i**, ±**j**, ±**k**; the 16 elements ½(±1, ±1, ±1, ±1); and the 96 even permutations of ½(±φ, ±1, ±φ⁻¹, 0), where φ = (1+√5)/2. As points of S³ they are the 120 vertices of the regular 600-cell; the first 24 form the Hurwitz units (the binary tetrahedral group 2T, the 24-cell). Recomputed facts (`verify.py`): 120 elements, all of norm 1; closed under multiplication; each vertex has 12 nearest neighbours at inner product φ/2, giving 720 edges; and **exactly 9 conjugacy classes**:

| class | Re g = cos θ | ℤ[φ] form | size | θ (on S³) | rotation angle in SO(3) | element order |
|---|---|---|---:|---:|---:|---:|
| 0 | 1 | 1 | 1 | 0° | 0° | 1 |
| 1 | φ/2 ≈ 0.809 | φ/2 | 12 | 36° | 72° | 10 |
| 2 | ½ | ½ | 20 | 60° | 120° | 6 |
| 3 | 1/(2φ) ≈ 0.309 | −½ + φ/2 | 12 | 72° | 144° | 5 |
| 4 | 0 | 0 | 30 | 90° | 180° | 4 |
| 5 | −1/(2φ) | ½ − φ/2 | 12 | 108° | 216° | 10 |
| 6 | −½ | −½ | 20 | 120° | 240° | 3 |
| 7 | −φ/2 | −φ/2 | 12 | 144° | 288° | 5 |
| 8 | −1 | −1 | 1 | 180° | 360° | 2 |

(Class sizes sum to 120; data in `data/hopf-data-structure-fig3-classes.csv`.)

If q̂_b and k̂_b are both in 2I, so is g, and Re g takes one of these 9 values. With gains quantized to a few levels, a block score becomes

  score_b = LUT[gain_q, gain_k] · c[ class( index(q̂_b)⁻¹ · index(k̂_b) ) ],

where the class of the product is one read of a 120 × 120 Cayley table followed by a 120 → 9 class read, and c[·] is the 9-entry table above. I checked that this lookup returns exactly the snapped dot product on 1,000 random block pairs (`verify.py`). There is no multiply on the shape side, and the 9 values lie in ½ℤ[φ], so the sum over blocks can be carried exactly as pairs of integers (a + bφ) [ledger A4; L-GEOMETRY-20]. This is the precise sense in which the 600-cell turns an attention or readout score into table lookup.

### 1.5 Learning the class table is learning a harmonic filter on S³

The plain dot product uses c[class] = Re g = cos θ. But cos θ = χ₁(θ)/2: **the ordinary dot product is a single S³ harmonic, the ℓ = 1 character** (recomputed). Replace the fixed table by a learned one and the score becomes

  s(q, k) = Σ_b |q_b||k_b| · f(q̂_b⁻¹ k̂_b),  f a learned class function on 2I.

The restrictions of χ₀, …, χ₈ to the 9 classes form a 9 × 9 matrix of full rank (recomputed; matrix in `data/hopf-data-structure-fig7-characters.csv`). So every 9-entry table c[·] is a unique combination f = Σ_{ℓ=0}^{8} g_ℓ χ_ℓ: **choosing the 9 numbers c is choosing 9 harmonic gains g₀…g₈ on SU(2)**, a band-limited zonal filter on the relative rotation between query and key [ledger A7]. Two qualifications. First, on a finite group the filter is band-limited by construction: harmonics of degree ≥ 9 alias onto these 9. Second, a finite group has as many irreducible representations as conjugacy classes; for 2I these 9 have dimensions 1, 2, 3, 4, 5, 6, 4, 2, 3 (recomputed by decomposing the restricted characters; squares sum to 120). By the McKay correspondence these 9 representations are the nodes of the affine E8 Dynkin diagram. This is a standard fact (McKay, 1980) and a second link between 2I and E8; nothing in the repositories uses it.

This is the version of "Hopf and spherical harmonics are one data structure" that is literally true: 2I indices for shapes, a few bits of gain for radii, and a learned 9-entry class table as the harmonic filter. Nothing in the repositories builds this combination [ledger A7, C2].

### 1.6 What the snap costs, and why a group orbit beats a Hopf grid

Snapping a uniform point of S³ to the nearest element of 2I moves it by a mean of **14.75°** and at most **22.24°**, the exact covering radius, attained at the centre of a tetrahedral cell (recomputed: Monte Carlo maximum 22.17°; chordal mean squared error 0.0705) [L-GEOMETRY-20]. These are angles on S³; the corresponding SO(3) rotation errors are twice as large.

As a gain–shape quantizer for Gaussian data at about 2 bits per dimension (120 shapes × 2 gain levels = 240 points per 4-block, 1.977 bits/dim), the 600-cell code reaches MSE/dim **0.1071**, against 0.1175 for a 2-bit scalar Lloyd–Max quantizer and the Shannon bound 0.0625 (recomputed; review sandbox: E8P 0.089, unconstrained 4-D VQ 0.098) [L-GEOMETRY-21]. Dropping the gain and keeping only the shape gives 0.1772 (recomputed), which is the 2–4 dB loss the September review warned about [L-GEOMETRY-21].

The uniform Hopf-coordinate grid does worse than scalar. The best split of 8 bits per block (1 gain bit, then 1 bit for h, 2 for δ, 4 for ψ) gives **0.1319** (recomputed with the ledger's `geom7.py`; the claude-536 commit message reports 0.135 at 2 bits/weight, 0.039 at 3 and 0.011 at 4, against rotated scalar Lloyd–Max 0.115, 0.034 and 0.0095) [L-GEOMETRY-21]. The reason is geometric. The chart's cells have equal volume but are slivers near the poles of the base, where δ collapses, while the 600-cell's Voronoi cells are nearly round. **For quantization, the right "Hopf data structure" is the group orbit, not a grid in Hopf coordinates.** The Hopf picture remains useful for seeing the orbit: π maps the 120 icosians onto 30 points of S², the vertices of an icosidodecahedron, with exactly 4 icosians in each fibre, spaced 90° apart in phase (recomputed; `data/hopf-data-structure-fig3-2I-hopf-image.csv`). So "keeping the fibre" for an icosian costs exactly 2 bits on top of a log₂30 ≈ 4.9-bit base index.

### 1.7 Equivariance, exact transport and E8

Left multiplication by g ∈ 2I permutes the code: Q(gx) = g·Q(x). A rotated input moves to a permuted codeword instead of falling off the grid, and products of codewords are Cayley-table reads. This holds only for group-closed codes [L-GEOMETRY-20].

The same group builds E8. Under the "rational-part" metric ⟨x, y⟩ = 2a, where Re(xȳ) = a + bφ, the 240-element set 2I ∪ φ·2I has every norm equal to 2 and the inner-product profile 1 / 56 / 126 / 56 / 1 from every element (recomputed). That is the E8 root system written as **E8 = H4 ⊕ φH4** [L-GEOMETRY-25]. The other E8 used in the programme, the standard D8 ∪ (D8 + ½·**1**) coordinates of SpiralCore, uor-matmul and the LexLean Atlas, splits under a 64-element Cl(0,6) bivector group into 15 orbits of 16 roots, each an orthogonal frame, so nearest-root search inside one frame is a 4-bit cross-polytope quantizer [L-GEOMETRY-24]. The two realisations carry different symmetry actions, and "a map between the two E8 realizations that carries the actions" is recorded as not established (uor-r4 `anchors.rs` header, cited in [L-GEOMETRY-25]).

### 1.8 Why this enables nanoquantization and QAT, and its limits

1. **Bits.** A 4-block costs log₂120 ≈ 6.9 bits of shape plus 1–3 bits of gain, about 2–2.5 bits per weight. A residual pair of icosians plus a 2-bit mantissa and a 3–4-bit exponent costs about 19–20 bits per quaternion, about 5 bits per weight, and was measured at dense quality (Section 2.3) [L-GEOMETRY-19].
2. **Arithmetic.** Products of codewords are table reads (Cayley table, class table, gain LUT), and ℤ[φ] products reduce to adds and shifts: multiplying a + bφ by φ gives b + (a+b)φ [L-GEOMETRY-17].
3. **Training.** The codebook is a fixed finite set, so quantization-aware training (QAT) is "train in float, snap in the forward pass, pass gradients straight through" (the straight-through estimator, STE). Equivariance means the snap commutes with the group action.

The limits are also derived, not guessed [ledger A8]:

- **Four dimensions is a weak block for compression.** 8-D (E8) and 24-D codes beat 4-D ones by about 1 dB on Gaussian sources [L-GEOMETRY-21].
- **Exactness and forgetting are incompatible in ℤ[φ].** Any decay factor 0 < |λ| < 1 in ℤ[φ] is expanding under the Galois conjugate (φ⁻¹ ↦ −φ), so exact coefficients grow by about log₂φ ≈ 0.694 bits per step. Only pure group lanes (products of units) stay exact; any decaying state must be rounded every step [L-GEOMETRY-17].
- **Fixed root-system codes lose to learned codebooks on anisotropic data**, unless the gain channel is kept and an incoherence rotation is applied first [L-GEOMETRY-05, L-GEOMETRY-27].

---

## 2. What was built and measured

The programme touched every piece of Section 1 at some point between March and December 2026, but almost never in the combination that Section 1 describes. This section goes piece by piece. Figure 8 summarises it as a matrix.

### 2.1 Hopf coordinates as a router (March–September): measured, null

The first use of the Hopf map was as a parameter-free router: Angular Manifold Routing (AMR) read four coordinates of a normalised embedding as (z₁, z₂) and binned (χ, δ, α) into K sectors [L-GEOMETRY-01]. It found a descriptive regularity (sector footprint ≈ 2.957·K^0.572 against K^0.814 for permuted columns) but no task gain. In a 2-layer LM with 64 experts, Hopf routing gave PTB perplexity 164.54, a fixed relabelling of its sectors 164.41, an (untrained) softmax gate 152.26 and a dense FFN 135.14 [L-GEOMETRY-03]. Hopf ≈ permuted holds by construction, since relabelling independently initialised experts gives the same partition, and the baseline gate had no gradient path. The "Levi-Civita transport" term was a fixed shear of (α, δ), not a connection along a path, and its effect sat inside noise [L-GEOMETRY-02]. In uor-r4, an 8 × 8 × 8 sector filter used 7, then 43, then 456 of 512 sectors, and at 456 its MRR fell from 0.0743 to 0.0045; it was parked on 24 Oct (D72) [L-GEOMETRY-04]. These experiments tested a chart used as a hash of four arbitrary coordinates, never a learned map into ℂ², a kept fibre, or a matched random partition against a trained gate [ledger C6]. The routing chapter covers the line; the lesson here is that **a chart is not a feature**.

### 2.2 The exact Hopf map with a kept fibre: built, never run in a model

uor-r4 contains a careful implementation: f64 `UnitS3::hopf_map`, `fiber_phase`, `rotate_fiber`, `from_hopf_fiber` and the Fubini–Study distance, plus an integer `UnitS3Q30::hopf_project` (shifts, no floats), `fiber_u1_q30` (integer square root, two-chart switch), 15 tests (rechecked `hopf_metric.rs:135, 150, 710, 727`) [L-GEOMETRY-07]. It was used only by a held learner and a capability API; in the integer runtime the Hopf state is telemetry only (`uor-r4-integer/src/model.rs:4023-4041`) [L-GEOMETRY-07].

The experiment that would have tested Casey's "projection is not deletion" invariant was designed and pre-registered: five equal-byte arms over the icosian Hopf map (30 base points × 4 fibre twists): `H_base_fibre` (6 + 2 bits), `C_base_only` (8 bits), `C_bank_tag`, `C_fibre_perm`, `C_no_hopf`. It was judged FIT on 25 Oct and **never run** (`L/hopf-retained-fibre-test`, #2825) [L-GEOMETRY-07, MECH-uor-r4-labs-28]. The fibre arithmetic in that design matches Section 1.6 exactly: 30 base points, 4 icosians per fibre, 2 fibre bits.

### 2.3 Quaternion weights and the icosian ladder (11 Oct): built and measured, the strongest positive result

On 11 Oct 2026 a chain of five pre-registered laptop/GPU labs tested the data structure as a **weight code** (UOR-Foundation/uor-r4@55cbc3b24 `archive/labs/{quaternion-weights,icosian-qat,icosian-pair,icosian-mantissa,activation-snap}-2026-10-11/README.md`, all re-read for this chapter) [L-GEOMETRY-15, L-GEOMETRY-19, MECH-uor-r4-labs-19/20]. All arms are the same `geometric-stack` model (width 256, pattern `rrarrarr`, context 256, 2,000 steps, chat-v0 corpus), scored on the same 256 held-out blocks (65,536 targets), 2–3 seeds per arm. Two caveats belong next to every number below: the models are small (about 2.1 M parameters for the quaternion arms) and still use softmax attention at runtime ("headline 'softmax at runtime: yes'").

**Step 1, structure.** Make every 4 × 4 block of every projection matrix the Hamilton left-multiplication matrix L(a,b,c,d) of one learned quaternion. Q256 reaches 1.4959 BPB, beating dense at equal total parameters (D152, 1.5136) by 0.018, six times the noise of 0.0029, at almost the same weight bytes per token (8.55 vs 8.62 MB); it is 0.088 worse than dense at equal width (D256, 1.4078) [L-GEOMETRY-15]. No arithmetic is saved yet: a Hamilton block is still 16 multiply-adds.

**Step 2, one icosian.** Replace each weight by norm × nearest unit icosian. Post-hoc: +0.141 BPB (mean cosine 0.965). Trained in with STE: +0.140 with a power-of-two norm (QSe), +0.103 with an f32 norm (QSf), against the float quaternion base Q256c at 1.4944 [L-GEOMETRY-19]. The lab's headline, "training the snap in does not recover it", holds for the power-of-two arm; like for like, the f32-norm arm recovered 0.038 of the 0.141 [L-GEOMETRY-19]. Either way one icosian (cells about 15° across) is too coarse. A snapped quaternion is 7 + 3 = 10 bits against 128 in f32.

**Step 3, residual pairs.** Code each weight as 2^e·(g₁ + g₂/4), g₁ the nearest icosian and g₂ the icosian nearest the residual. This cut the mean angle to the codebook on 20,000 trained quaternions from 14.75° to 4.73°. With an f32 norm the pair (QPf) costs +0.016 BPB; with a power-of-two norm (QP), +0.071. The direction problem was solved; the norm became the cost.

**Step 4, a 2-bit mantissa.** Code each weight as m·2^e·(g₁ + g₂/4) with m ∈ {1, 1.25, 1.5, 1.75} (QM2). Result: **1.5148 BPB, against 1.5136 for dense at equal parameters** (+0.0012, about one noise unit of 0.0012) and +0.020 against float quaternion weights. Storage: two 7-bit icosian indices, 2 mantissa bits and 3–4 exponent bits, **about 19–20 bits per quaternion against 128 for f32**, about 5 bits per weight and a 6.4× reduction [L-GEOMETRY-19]. On the weight side a block product is two table reads, shifts and at most two adds. Moving the snap onto the GPU raised training throughput from 15,600 to 122,000 tok/s.

**Step 5, activations.** Snap the map inputs onto the same exact set. Post-hoc: +0.0196 BPB. Trained in with STE: +0.0231, slightly worse (about 2× noise). The lab's conclusion: "fully exact quaternion maps at +0.021 against dense at equal parameters" [L-GEOMETRY-19].

Figure 5 charts this ladder. It is the only measured evidence in the record that an S³ group codebook works as a weight quantizer, at about 5 bits per weight. And the line stopped there. Float dense contraction was banned on 12–13 Oct (D25/D32), and the next rungs, a soft-to-hard activation schedule and "a table kernel for exact-set × exact-set block products", were never run [L-GEOMETRY-19, L-MODELS-11]. The line ended for a rule reason, not a quality reason.

### 2.4 Gain–shape and the "TurboQuant in 4-D" idea: reviewed, contested without the gain, built once in the weaker form

The September research review worked out the gain–shape code: on Gaussian data at 1.5–4 bits/dim the 600-cell code beat TurboQuant-MSE by 0.19–0.93 dB (D4 and E8 codes did better still, by 0.6–1.2 dB), and dropping the radius cost 2–4 dB [L-GEOMETRY-21]. The review also corrected an owner premise: TurboQuant, PolarQuant and QJL do keep the radius [L-GEOMETRY-05]. The idea itself has published prior art. HQMQ (arXiv 2605.27646, May 2026) uses a 24-cell (2T) primary times a random secondary unit-quaternion codebook with a separate 3–6-bit radius for KV caches, reaching about 5 bits within 0.02–0.03 perplexity on Mistral-7B and Qwen3-8B [L-GEOMETRY-21].

Two attempts followed, and both missed the design. The 28 Sep addressing contest compared fixed H4/E8 codebooks with k-means: recall@1 0.9696 for H4 against 0.9813 for k-means-120, NOT QUALIFIED. The record itself names the confound: "no gain channel in any arm; the geometric-versus-ordinary contrast is confounded by magnitude" (rechecked `archive/evidence/addressing-contest-2026-09-28.json`) [L-GEOMETRY-27]. On 8 Dec, asked "what happened to the turboquant 4d idea?", an agent built a Hopf weight code for the Qwen3.6-35B conversion: Walsh–Hadamard rotation per 128-group, 4-blocks, uniform grids in (h, Δ, ψ), Lloyd levels for the gain (claude-536 commit c5a643d8f, `crates/uor-r4-moe-convert/src/hopf.rs`). It lost to rotated scalar quantization at every rate (0.135 vs 0.115 relative MSE at 2 bits/weight) [L-GEOMETRY-21, L-GEOMETRY-33]. Section 1.6 explains why: it was the grid, not the orbit.

### 2.5 The 600-cell q/k codebook ("Role 2"): specified, never built

The September knowledge base specified Section 1.4 as "Role 2": take the trained R4-block softmax teacher (#1017), snap its 12 ℍ-blocks of q and k to 2I and the norms to a few bits, and score with Σ LUT[‖q_b‖, ‖k_b‖]·c(class(q̂_b⁻¹k̂_b)) [L-GEOMETRY-20, L-READ-27]. What exists is sandbox evidence: the S³ snap statistics (mean 14.76°, MSE 0.0705 against 0.0720 for k-means with 120 centres and 0.105 for random), a ℤ[φ] LUT scorer matching float recall@10 (0.483 vs 0.482), and the observation that quantizing the query costs about 0.12 recall@10 for every codebook, so "keep the query full precision" [L-GEOMETRY-20]. It was never run on #1017's q/k, and it was not carried forward after the 26 Sep direction change [L-GEOMETRY-20]. The learned 9-entry harmonic filter of Section 1.5 was never proposed at all. This is the most important untested item in the chapter [ledger C2].

### 2.6 E8 codebooks: kernels built, one weight test with a broken encoder

The E8 work produced good kernels and no valid weight result [L-GEOMETRY-26]. uor-matmul's `E8_I8` table (origin, 240 roots and 15 of the 2,160 norm-4 vectors) drives a tabulated GEMV measured at 2.6–7.2× its own AVX2 path, and hologram-compute's `e8cb` (one byte per 8 weights) ran 2.16× an i8 kernel when DRAM-bound; neither was ever used to quantize a model (DOC-CLAIM). An E8-256 store beat a sign code on recall@10 (0.634 vs 0.541 at 288 bits). The one weight-codec test (B3, SmolLM2-360M, 29 Sep) reported ΔNLL of +3.69 to +11.60 nats for E8P against +0.071 for 4-bit round-to-nearest and triggered a kill, but its encoder "evaluates at most 512 candidate codewords out of 65,536 … NOT guaranteed to find the true nearest codeword" (rechecked `crates/uor-r4-training/src/b3_e8_codecs.rs:209-219`), and 4-bit E8P five times worse than 3-bit scalar is a sanity failure. **B3 measured a defective encoder, not E8.** E8 orbit memory in place of the MLP addressed well (orbit entropy 3.85–3.87 of 3.91 bits) but stored worse than learned product keys (+0.033 vs +0.010 BPB on a 1.4078 base) [L-GEOMETRY-28].

### 2.7 Ternary, bit-planes, int4 and STE: the quantization that shipped, with no geometry

R4 and its neighbours serve ternary weights w ∈ {−1, 0, 1} as two bit-planes P, N, with Σ w_i x_i = popcnt(P ∧ x) − popcnt(N ∧ x) for binary x and a sum over activation bit-planes otherwise: AND + popcount, not XOR, which gives Hamming distance [L-GEOMETRY-30]. It is exact and fast (D97 server 1,014–1,094 tok/s on one Ryzen thread; R4's 1.5m tier 10.4–10.7k tok/s on one core) [L-GEOMETRY-30, L-MODELS-28], and it has no geometric content.

The QAT record matches the geometry results [L-GEOMETRY-31]. STE worked when the grid was fine relative to the weights: a 4-bit S1 model exported to an integer engine within +0.0106 nats of its float model; the icosian pair + mantissa reached dense quality. It failed when the grid was coarse or the signal partial: one icosian, activation snaps (STE worse than post-hoc twice), and a ternary readout trained on 64 candidates that disagreed with its own dense path on 94% of rows. The Gemma-4 1.58-bit QAT detour recovered 6/8 KL probes after a causal-mask leak was fixed and was dropped on 11 Dec as a quantized transformer [L-GEOMETRY-32]; the Qwen3.6-35B ternary conversion missed its stage-0 gate tenfold (0.517 against 0.05) [L-GEOMETRY-33]. The "nanoquantization" that shipped is not the one the thesis describes.

### 2.8 What R4 does with Hopf and harmonics today (UORL v8, 12 Dec)

R4 is the current native line: an integer LM with ternary popcount GEMVs, 120 ternary experts, an S³ rotor per block, a 25-value SH memory and an exact object store, bit-exact across CUDA, x86 and M1; v18.1 reached 2.160 BPB and 42.35% top-1 against a bigram's 3.117 BPB and 21.0% [L-MODELS-28]. Its geometry, read at Casey-allard/R4@7252cc3:

1. **The rotor is untrained.** Per block, dq_raw_c = (Σ_i normed_i · w_rotor[c,i]) >> 10, dq_raw₀ += 4096, dq = dq_raw/‖dq_raw‖, q_b ← q_b ⊗ dq (rechecked `uor-r4-native/crates/uor-r4-core/src/model.rs:982-1010`). `w_rotor` is initialised as small random integers (`next_i16(64)`, `model.rs:557`), saved, loaded and read by the kernels, and has **no gradient buffer and no optimizer update** in the CUDA trainer (rechecked: only `gate1.rs:296, 384, 573, 863, 1265, 1565`, all copies or kernel parameters) [L-GEOMETRY-08, L-MODELS-28]. The S³ trajectory is a fixed random linear function of the carrier.
2. **The state drifts off S³.** q_b is never renormalised; `mul_s3_q30` truncates with >>30 and clamps (`lib.rs:148-161`). Simulating the exact v8 integer arithmetic, |q| reached 1.001–1.008 after 64 tokens, 1.01–1.04 after 1,024 and 1.04–1.40 after 16,384 (rerun of the ledger's `geom5.py` for this chapter) [L-GEOMETRY-08]. The base point π(q) scales as |q|², so the "S²" point leaves the sphere by the square of that.
3. **One chart, one default.** `hopf_project_q30` returns the base point and the north-chart phasor (a, b)/|(a, b)| = arg z₁, defaulting to (1, 0) at z₁ = 0; the comment calls this "Exact radial-preserving Hopf projection S^3 -> S^2 x S^1" (`lib.rs:163`). It is not exact (truncating shifts), not radial (no radius is kept), and not a product (Section 1.2) [L-GEOMETRY-06].
4. **SH memory is gated linear attention over 8 modes.** The base point feeds 25 real Y_l^m (l ≤ 4) as Q15 polynomials (`lib.rs:193-251`); per head and mode a scalar key k_m = w_sh_k·Y + k_proj, and in v7/v8 M ← ((Mλ ≫ 8)(256 − |k_m|) ≫ 8) + (k_m v ≫ 6). With scalar per-mode keys this is a data-dependent diagonal forget gate (GLA / Mamba-2 family), not a delta rule: nothing is subtracted along k. Rank ≤ 8 per head; half-lives 1.0 to 88.4 tokens [L-READ-23]. Earlier versions had no (1 − λ) factor and a backward sign bug on odd modes [L-GEOMETRY-11]. No memory-on vs memory-off ablation exists [L-READ-23].
5. **The "icosian" routers were hashes.** The v2–v7 "H4 120-icosian" router computed idx0 = (dom·30 + (sign_bits ⊕ shell) + frame) mod 120 from the rotor state and a per-token frame counter; no icosian is computed and the 600-cell is not consulted (rechecked `lib.rs:254-299`). v8 replaced it with a learned ternary gate, "eliminating position-scrambled routing" [L-GEOMETRY-10]. The separate Hopf-MoE (403 M parameters, training on wick in December) adds q(tok, pos)·W_hopfᵀ to its router logits, where q is a golden-ratio toroidal hash of (token id mod 4096, position) and π is never applied (rechecked `crates/uor-r4-hopf-train/src/model.rs:30-50`) [L-GEOMETRY-09]. Neither has a Hopf-versus-random-partition control.
6. **The object store is a hash table.** Its key includes the S³ state and the Cl(0,6) frame, and an exact hit adds +2048 to a token's logit; its 100% recall measures the table, not the network [L-GEOMETRY-35, L-READ-24].

In short: R4 computes S³ products, a Hopf projection and S² harmonics, all in integers, but the only learnable path through that geometry is the SH weights over a basis evaluated at a frozen, drifting random point [L-GEOMETRY-08, L-GEOMETRY-11]. None of Section 1.4–1.5 (2I codes, class tables, S³ harmonics) is in R4.

---

## 3. Audit: the thesis, claim by claim

| Claim | Verdict | Evidence |
|---|---|---|
| "S³ = S² × S¹" / "S³ → S² × S¹" | **False as stated.** Correct form: a principal U(1) bundle with Hopf invariant 1, stored as base + fibre phase in a chart with a singular fibre. | §1.2; [L-GEOMETRY-06] |
| Hopf coordinates are the natural quantization chart | **Contradicted.** Equal-volume but sliver cells; grid 0.132–0.135 vs scalar 0.115–0.1175 vs 600-cell orbit 0.107. | §1.6; [L-GEOMETRY-21] |
| Gain–shape on S³ is the data structure | **Supported** mathematically and as a weight code; the gain must be kept (shape-only 0.177). | §1.1, §1.6, §2.3 |
| The 600-cell turns scores into table lookup | **Supported mathematically** (verified identity and 9-class table); **untested in any model**. | §1.4, §2.5; [L-GEOMETRY-20] |
| Spherical harmonics are part of the same structure | **Supported in a precise form**: a learned 9-entry class table is a band-limited S³ character filter. **No code uses S³ harmonics**; R4 uses S² harmonics at a frozen point. | §1.3, §1.5, §2.8 |
| The structure enables nanoquantization | **Supported for weights** at ~5 bits/weight and dense quality (one configuration, ~2 M params, softmax still present); **not served**: the table kernel was never built. | §2.3; [L-GEOMETRY-19] |
| The structure enables QAT | **Partly.** STE recovered loss when the code was fine (icosian pair, 4-bit S1), not when coarse (one icosian) or for activations. | §2.3, §2.7; [L-GEOMETRY-31] |
| The structure enables "our own architecture" (R4) | **Not yet.** R4's geometry is untrained, unnormalised and hashed; its quantization is ternary with no geometry. | §2.8; [L-GEOMETRY-08, L-GEOMETRY-30] |
| Hopf routing carries information | **Not shown.** Every test used a fixed partition and a defective or missing control. | §2.1; [L-GEOMETRY-03, L-GEOMETRY-04] |
| E8 lattice weight coding fails | **Not shown.** The one test used an encoder searching ≤ 512 of 65,536 codewords. | §2.6; [L-GEOMETRY-26] |
| "Exact" ℤ[φ] arithmetic can carry the model state | **Only for group lanes**; any decaying state must round (no-go). | §1.8; [L-GEOMETRY-17] |

**Where it went wrong.** Four patterns account for almost every failure in this slice [stage3/ledger-geometry.md, lessons summary].

1. **Chart instead of orbit.** The Hopf coordinates were used to bin and to quantize; the group orbit, which is what makes the mathematics work, was used for one week of weight labs and never for scores.
2. **Geometry that does not learn.** Fixed sector maps, a frozen rotor, a hashed S³ point. When a geometric component receives no gradient, the model cannot use it, and an ablation equals the full model.
3. **Controls that test something else.** An untrained baseline gate and a label permutation (INC-0171); codebooks compared without a gain channel (D5); an E8 encoder that searched under 1% of its codebook (B3). Three of the most-cited negatives against geometry do not test what they name.
4. **The decisive tests not run.** The kept-fibre test (FIT, 25 Oct), the class-table score (Role 2) and the served icosian kernel were each specified and never executed.

**What untested means here.** Untested is not refuted. The kept-fibre Hopf feature, the 2I class-table score and the learned harmonic filter have no evidence for or against them; the icosian weight code has evidence for it, in one configuration.

---

## 4. Figures

Eight figures. Colour convention for all: **teal** = measured positive, **amber** = measured mixed or weak, **red** = measured negative or invalid, **grey outline** = built but untested, **dashed outline** = specified or proposed only. All data files are in `/mnt/project-files/r4-program/stage4/data/`.

### Figure 1. The Hopf fibration: linked circles over a sphere, and why it is not a product

- **Purpose:** show what the Hopf map does, that fibres are linked great circles, and where a chart breaks.
- **Type:** two-panel diagram (3-D projection drawn as 2-D SVG with depth shading).
- **Left panel (≈60% width): S³ stereographically projected to ℝ³.** Data: `hopf-data-structure-fig1-fibres.csv` (columns `fibre_id, family, base_h, base_lon_deg, base_x, base_y, base_z, t, R3_x, R3_y, R3_z`; 26 fibres, 181 samples each, points with |coordinate| > 50 dropped). Draw each fibre as a closed polyline in ℝ³ projected with an oblique camera (azimuth 30°, elevation 20°). Families: fibre 0 (`north pole`, base_h = 1) is the unit circle in the xy-plane, draw black; three latitude families (base_h = 0.6, 0.0, −0.6; 8 fibres each at base_lon_deg 0, 45, …, 315) each lie on a torus, colour by base_lon_deg on a cyclic palette (8 hues) and vary lightness by family (light for h = 0.6, mid for 0, dark for −0.6); fibre 25 (`near south pole`, base_h = −0.999) is a very large circle close to the z-axis: draw the z-axis as a black line labelled "fibre over the south pole (closes through ∞)". Label: "each fibre is a great circle of S³; any two are linked once (Gauss linking number = 1, computed)".
- **Right panel (≈40%): the base S².** A sphere with the same 26 base points as dots in the same colours (from `base_x, base_y, base_z`); thin arrows from three representative fibres on the left to their dots, labelled "π". Mark the north pole "N: z₂ = 0" and south pole "S: z₁ = 0". Shade the northern cap blue and label "north chart: fibre coordinate arg z₁ (undefined at S)"; shade the southern cap orange, "south chart: fibre coordinate arg z₂ (undefined at N)"; on the equatorial overlap write "transition: arg z₁ − arg z₂ = δ (winds once: Hopf invariant 1)". Callout at S: "R4 v8 returns phasor (1, 0) here (lib.rs:172-178)". Callout at a point near S: "uor-r4 switches chart at |z₁|² ≤ 2⁻⁴⁰; phase jumps by δ".
- **Bottom strip:** formula π(z₁, z₂) = (2 Re z₁z̄₂, 2 Im z₁z̄₂, |z₁|² − |z₂|²) and "π₁(S³) = 0 ≠ π₁(S² × S¹) = ℤ".
- **Caption:** "The Hopf fibration S¹ → S³ → S². Every point of S² has a circle of S³ above it, and the circles are pairwise linked. A base point plus a fibre phase is a valid description only inside a chart; at the chart's pole the phase is undefined. S³ is a twisted bundle, not S² × S¹."

### Figure 2. The data structure: gain–shape blocks

- **Purpose:** show the object the chapter argues for, on a concrete 48-dimensional vector.
- **Type:** diagram with small bar charts.
- **Data:** `hopf-data-structure-fig2-gainshape-example.csv` (12 blocks; columns `block, x0..x3, gain_r, u0..u3, icosian_index, snap_angle_deg, hopf_h, hopf_delta_deg, fibre_psi_deg`).
- **Row 1:** the vector x ∈ ℝ⁴⁸ as 48 thin vertical bars (values `x0..x3` of each block in order), grouped into 12 coloured blocks with a gap between blocks; label "x ∈ ℝ⁴⁸ = 12 blocks in ℍ".
- **Row 2 (gain):** 12 bars of height `gain_r` (range 0.49–3.50 in this example), same block colours; label "r_b = |x_b| (gain): 1–3 bits".
- **Row 3 (shape):** 12 small circles, each a stylised S³ glyph (a sphere icon with a dot); under each, the integer `icosian_index` (e.g. 42, 48, 86, …) and the snap error `snap_angle_deg` (8.3–20.0° in this example; note blocks 6 and 1 share index 48, and blocks 8 and 10 share index 8) in small type; label "u_b = x_b / r_b ∈ S³ → nearest of 120 icosians: log₂120 ≈ 6.9 bits".
- **Row 4 (optional chart view):** for 3 chosen blocks (0, 1, 2), show (h, δ, ψ) from the CSV in a small table, labelled "the Hopf chart is a way to look at u_b, not the code".
- **Right side:** a box: "x_b = r_b · u_b, exact and chart-free. Bits per weight ≈ (6.9 + gain bits)/4 ≈ 2–2.5. Two icosians + 2-bit mantissa + 3–4-bit exponent ≈ 19–20 bits per block ≈ 5 bits/weight (measured at dense quality, §2.3)."
- **Caption:** "Every vector is cut into 4-blocks; each block is a gain times a unit quaternion. The gain is a scalar; the shape is coded as an element of the 600-cell."

### Figure 3. The 600-cell's nine classes and the score as a lookup

- **Purpose:** make §1.4 visible: why a block score becomes three table reads.
- **Type:** two panels: a table-strip (top) and a pipeline diagram (bottom).
- **Top panel:** a horizontal strip of 9 cells, one per conjugacy class, data `hopf-data-structure-fig3-classes.csv`. Each cell shows: Re g (exact: 1, φ/2, ½, 1/(2φ), 0, −1/(2φ), −½, −φ/2, −1), class size (1, 12, 20, 12, 30, 12, 20, 12, 1), half-angle θ (0°, 36°, 60°, 72°, 90°, 108°, 120°, 144°, 180°) and element order (1, 10, 6, 5, 4, 10, 3, 5, 2). Cell width proportional to class size (total 120 units). Fill on a diverging scale by Re g (deep teal at +1, white at 0, deep red at −1). Above the strip: "2I = 120 unit icosians = vertices of the 600-cell; closed under product; 12 neighbours each; 720 edges; 9 conjugacy classes (all recomputed)". Inset at left: a small 600-cell wireframe icon (or the 30-point icosidodecahedron of `hopf-data-structure-fig3-2I-hopf-image.csv`, with "×4 per fibre" annotation) to anchor the reader.
- **Bottom panel (pipeline, left to right):**
  1. Box "q_b, k_b ∈ ℝ⁴" → split arrow into "|q_b|, |k_b|" (top lane) and "q̂_b, k̂_b ∈ S³" (bottom lane).
  2. Top lane: "quantize gains (2–3 bits)" → "gain LUT[g_q, g_k]".
  3. Bottom lane: "snap to 2I: i = idx(q̂_b), j = idx(k̂_b) (7 bits each)" → "Cayley table read: m = T[inv(i), j] (120 × 120)" → "class read: c = class[m] (120 → 9)" → "class table c[·] (9 entries, ½ℤ[φ])".
  4. Merge: "score_b = LUT · c" → "Σ_b over 12 blocks, exact in ℤ[φ] as integer pairs (a, b)".
  Under the pipeline: the identity q·k = Σ_b |q_b||k_b| Re(q̂_b⁻¹k̂_b) and "no multiply on the shape side".
  Mark the whole bottom panel with a dashed outline and the tag "specified Sept 2026 (Role 2); never built in a model".
- **Caption:** "With shapes on the 600-cell, the shape part of every inner product takes one of nine values. A score is a gain lookup times a class lookup, with the class found by two table reads."

### Figure 4. Quantizers compared: the orbit beats the grid

- **Purpose:** show that the 600-cell orbit, not a Hopf-coordinate grid, is the good S³ code.
- **Type:** horizontal bar chart (left, 65%) plus a schematic of cell shapes (right, 35%).
- **Left, data:** `hopf-data-structure-fig6-quantizers.csv` (columns `code, MSE_per_dim_gaussian, bits_per_dim, source`). Bars in this order, top to bottom: Shannon bound 0.0625 (thin black reference line, not a bar), E8P lattice 0.089, unconstrained 4-D VQ 0.098, **600-cell gain–shape 0.1071 (teal)**, scalar Lloyd–Max 2-bit 0.1175 (grey), **uniform Hopf (h, δ, ψ) grid 0.1319 (red)**, 600-cell shape only, gain dropped 0.1772 (red, hatched). x-axis "MSE per dimension, Gaussian source, ≈ 2 bits/dim" from 0 to 0.20. Mark E8P and 4-D VQ as "review sandbox (DOC-CLAIM)", the others "recomputed".
- **Right schematic:** two cells drawn on a sphere patch near a pole: (a) a near-round hexagon-like cell labelled "600-cell Voronoi cell (round)", (b) a long thin wedge labelled "Hopf-grid cell near the pole (equal volume, sliver)". Below: "equal volume ≠ good shape".
- **Caption:** "At about 2 bits per dimension the 600-cell gain–shape code beats scalar quantization; a uniform grid in Hopf coordinates loses to it. Dropping the gain costs more than either."

### Figure 5. The icosian ladder: from 128 bits to ~20 bits per quaternion at dense quality

- **Purpose:** the strongest positive result for the thesis, with its cost at each rung.
- **Type:** dot-and-range chart (one row per arm) with a secondary bit axis.
- **Data:** `hopf-data-structure-fig4-icosian-ladder.csv` (columns `arm, description, heldout_BPB_mean, delta_vs_Q256c, bits_per_quaternion_weight, seeds, source`).
- **Layout:** y-axis = arms in this order (top to bottom): Q256c float quaternion; QSe; Q256-W (post-hoc); QSf; QP; QPf; QM1; **QM2**; QM2g-post; QA. x-axis = held-out BPB from 1.40 to 1.66. Plot each arm's mean as a dot (teal if within 0.005 of D152, amber if within 0.05, red otherwise). Vertical reference lines: D256 dense equal width 1.4078 (dashed grey, "dense, equal width, 4× map weights"), Q256c 1.4944 (solid grey, "float quaternion"), **D152 dense equal parameters 1.5136 (solid black, "dense, equal parameters")**. Right margin column: bits per quaternion from the CSV (128; 10; 7+32; 7+32; 17–18; 14+32; 18–19; **19–20**; 19–20 w and a; 19–20 w and a). Annotate QM2: "1.5148 vs 1.5136: level with dense at ≈ 5 bits/weight". Annotate the QSe→QP→QM2 path with arrows labelled "+ second icosian (14.75° → 4.73°)" and "+ 2-bit mantissa (norm error 0.203 → 0.053)".
- **Footer note (inside the figure):** "11 Oct 2026, width 256, 2,000 steps, ~2.1 M params, softmax still at runtime, 2–3 seeds, noise 0.0012–0.0041. No scalar-quantized weight arm at equal bits was run; the scalar comparison exists only on synthetic data (Fig. 4). Line stopped by the float-training bans of 12–13 Oct; the served table kernel was never built."
- **Caption:** "Coding each quaternion weight as two icosians and a short exact scale reaches the quality of a dense model with the same parameter count at about 19–20 bits per quaternion."

### Figure 6. Learning the class table is learning a harmonic filter on S³

- **Purpose:** connect "spherical harmonics" to the class table precisely.
- **Type:** heatmap plus a worked example.
- **Data:** `hopf-data-structure-fig7-characters.csv` (rows ℓ = 0…8, columns the 9 classes in the order of Figure 3; entries χ_ℓ(θ) = sin((ℓ+1)θ)/sin θ, from +9 at θ = 0 for ℓ = 8 to −9 at θ = π).
- **Left panel:** 9 × 9 heatmap, rows ℓ = 0…8 (label "S³ harmonic degree ℓ (Wigner D^{ℓ/2}, multiplicity (ℓ+1)²)"), columns the 9 classes labelled by θ; diverging colour scale symmetric around 0, clipped at ±9; print values to 2 decimals in each cell. Highlight row ℓ = 1 with a box: "χ₁ = 2 cos θ: the plain dot product is this single harmonic". Text under the heatmap: "rank 9 (computed): every 9-entry class table c = Σ_{ℓ≤8} g_ℓ χ_ℓ for unique g".
- **Right panel:** two small bar charts over the 9 classes: (a) c = Re g (the dot product), (b) an illustrative learned table (e.g. a sharpened kernel c = max(0, cos θ)², drawn with dashed outline and labelled "illustrative, not measured"). Under each, its harmonic gains g₀…g₈ as a 9-bar spectrum. Data: `hopf-data-structure-fig6b-filter-examples.csv` (rows `class_values` and `harmonic_gains_g0..g8`; for the dot product g = (0, 0.5, 0, …, 0); for the illustrative table g ≈ (0.125, 0.170, 0.125, 0.048, 0, −0.008, 0, 0.002, 0)).
- **Inset (small):** affine E8 Dynkin diagram with node labels 1, 2, 3, 4, 5, 6, 4, 2, 3 (dimensions of the 9 irreducible representations of 2I) and the note "McKay correspondence: standard mathematics, unused in the repositories".
- **Caption:** "A score that depends only on the relative rotation of query and key is a function of nine conjugacy classes. Choosing those nine numbers is choosing nine harmonic gains on SU(2). No code in the programme does this."

### Figure 7. What R4's geometry does today (UORL v8)

- **Purpose:** show, honestly, which parts of R4's Hopf/SH path learn.
- **Type:** data-flow diagram with defect callouts and an inset line chart.
- **Flow (left to right), boxes:** "carrier x (INT4)" → "w_rotor · x ≫ 10, + 4096 on e₀" (**grey box, lock icon: "no gradient, no optimizer state; random init next_i16(64)"**) → "normalise dq" → "q_b ← q_b ⊗ dq (Q30, ≫ 30 truncation)" (callout: "never renormalised") → "hopf_project_q30: base on S², phasor arg z₁" (callout: "north chart only; (1,0) at z₁ = 0; comment says S² × S¹") → "25 real Y_l^m, l ≤ 4 (Q15 polynomials)" → "k_m = w_sh_k · Y + k_proj (8 scalar modes)" (**teal: learned**) → "M ← (Mλ ≫ 8)(256 − |k|) ≫ 8 + k v ≫ 6" (label: "gated linear attention, rank ≤ 8 per head, half-life 1–88 tokens; not a delta rule") → "read: Σ q_m M_m". Side branch from the rotor state: "v2–v7 router: (dom·30 + signs ⊕ shell + frame) mod 120 — a hash; replaced by learned gate in v8" (red outline). Second side branch: "object store key includes S³ state; exact hit adds +2048 to a logit".
- **Inset (bottom right), line chart:** |q| vs token index (log x-axis, 64 to 65,536), three series (rotor input spread 50, 300, 2000), data from the rerun of `geom5.py`:

  | tokens | spread 50 | spread 300 | spread 2000 |
  |---:|---:|---:|---:|
  | 64 | 1.0011 | 1.0044 | 1.0075 |
  | 1,024 | 1.0236 | 1.0440 | 1.0108 |
  | 4,096 | 1.0492 | 1.0139 | 1.0230 |
  | 16,384 | 1.4003 | 1.0628 | 1.0355 |
  | 65,536 | 1.2335 | 1.1190 | 1.0372 |

  Horizontal reference line at 1.0 "unit S³". y-axis 0.95–1.45. Note: "simulation of the exact v8 integer arithmetic; |π(q)| = |q|²".
- **Caption:** "In R4 the S³ rotor and the Hopf projection are computed exactly in integers but are not trained, and the state is not renormalised. The learnable part is the harmonic weights over a basis evaluated at a frozen, drifting point."

### Figure 8. Built / measured / untested, every piece

- **Purpose:** one-page status of the thesis.
- **Type:** matrix (table-graphic).
- **Data:** `hopf-data-structure-fig8-matrix.csv` (22 rows; columns `piece, section, built, measured, headline_result, baseline, untested_gap, status_colour, sources`).
- **Layout:** one row per piece in CSV order, grouped by bands: "Hopf" (rows 2–4), "Gain–shape and 2I" (1, 5–8), "Harmonics" (9–10), "Weight codes" (11–15), "E8" (16–18), "Quantization that shipped" (19–20), "R4 today" (21–22). Columns: Built (●/◐/○), Measured (●/◐/○), Headline result (short text), Gap (short text). Row fill from `status_colour`: measured-positive teal; measured-mixed/measured-weak amber; measured-negative/measured-null/measured-invalid red (with "invalid control" or "defective encoder" tag where the CSV says so); built-untested and built-defective/built-hashed grey; specified-untested and untested dashed outline; verified-math light blue; shipped (no geometry) dark grey.
- **Caption:** "Status of each piece of the Hopf/harmonic data structure at 13 Dec 2026. The cleanest form of the thesis (class-table scores, learned S³ harmonic filter, served icosian kernel, kept-fibre feature) sits in the untested rows."

---

## Key takeaways

- **The strongest correct thesis is a group code, not a fibration slogan.** Cut vectors into 4-blocks, store gain × unit quaternion, code the quaternion in 2I (the 600-cell). The Hopf fibration is the right picture of S³ and a usable chart; it is not S² × S¹ and not the quantizer.
- **The mathematics holds and was recomputed.** 2I has 120 elements and 9 conjugacy classes; q·k = Σ|q_b||k_b|Re(q̂_b⁻¹k̂_b); on 2I the shape factor is a 9-entry table in ½ℤ[φ]; E8 = 2I ∪ φ·2I; the 600-cell gain–shape code (0.107) beats scalar (0.1175) while a Hopf-coordinate grid (0.132) loses to it.
- **Spherical harmonics enter as a filter on S³ = SU(2).** The dot product is the ℓ = 1 character; a learned 9-entry class table is exactly a band-limited harmonic filter g₀…g₈. All existing "SH" code uses S² harmonics instead.
- **The data structure works as a weight quantizer.** Two icosians plus a 2-bit mantissa reached 1.5148 BPB against 1.5136 for dense at equal parameters, at about 19–20 bits per quaternion (11 Oct, small model, softmax still present). The line stopped because of the float-training bans, not because it failed.
- **The decisive experiments were never run:** the class-table score (Role 2), the learned harmonic filter, a served icosian table kernel, and the kept-fibre test (FIT, 25 Oct).
- **Three cited negatives do not test what they name:** INC-0171 (untrained baseline gate, permuted = same partition), the D5 contest (no gain channel), B3 (E8 encoder searching ≤ 512 of 65,536 codewords).
- **R4 does not yet use the data structure.** Its rotor is untrained and drifts off S³, its Hopf projection is a single chart, its SH memory is gated linear attention at a frozen point, its routers were hashes, and its quantization is ternary with no geometry.

## Open questions for Casey

1. Was `w_rotor` meant to learn? If yes, R4's Hopf geometry has never trained; if no, should the rotor be removed, or replaced by a trained and renormalised one (with a rotor-off arm)?
2. Do you accept "S¹ → S³ → S², stored as base + fibre phase in a stated chart" as the replacement for "S³ = S² × S¹" in the R4 code comment, Studio HUD and preprints?
3. When you say "spherical harmonics", do you mean S² harmonics (what all code uses) or harmonics on S³ = SU(2) (characters, Wigner D)? The data structure argued here needs the second.
4. Should the thesis present the 11 Oct icosian pair + mantissa result as the main positive evidence for "Hopf/2I enables nanoquantization", and should it be rerun under current rules (no softmax, integer serving, with the table kernel and a scalar 5-bit arm at equal bits)?
5. Was Role 2 (600-cell q/k class-table scoring) dropped on purpose on 26 Sep, or lost in the rule freeze? Would you want it built on R4 with a learned 9-entry class table per head?
6. For R4's planned merge into uor-r4: should the integer Hopf code (`hopf_metric.rs`, two-chart) or R4's single-chart `hopf_project_q30` be canonical, and should the retained-fibre test be run before the merge?
7. Which E8 is "the" E8 for R4: the icosian E8 (2I ∪ φ·2I, carries 2I actions) or the D8-coset E8 of SpiralCore (carries Cl(0,6) and Weyl actions)? Is an E8 weight code with a correct encoder (QuIP#-style) still wanted?
8. Is the McKay link (9 irreps of 2I ↔ affine E8) part of your intuition for why 2I and E8 belong together, or new to the project?
