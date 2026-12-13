# Chapter: "R4 is a prime router" — what the router routes

Stage 4 concept chapter, written 13 Dec 2026. Sources are cited in brackets: Stage 3 ledger ids ([L-ROUTING-NN], [L-GEOMETRY-NN], [L-ECOSYSTEM-NN]), Stage 1 mechanism ids ([MECH-…]), Stage 2 files ([s2-origin §n], [timeline]), or repository paths with commit. "INF" marks an inference of this chapter's author; everything else is a cited claim or a re-checked number. Figure data are in `/mnt/project-files/r4-program/stage4/data/prime-router-fig*.csv` (JSON extraction: `/home/user/scripts/stage4-prime-router/extract.py`).

## Thesis in brief

"Prime router" has named six different things since February 2026, and they split cleanly into two claims. The first claim is that primes give **exact identities with an algebra**: a token, fact or object is an atom, a set of them is a product, and gcd, divisibility and lcm compute shared content, containment and union exactly. That claim is the fundamental theorem of arithmetic; it was implemented several times and it works whenever the address is supplied. The second claim is that a fixed structure (Hopf sectors, prime wheels, zeta-zero windows, prime-zeta cells, 2I placements) can **route computation or meaning**; every controlled test found it no better than a random or hash partition of matched size. The reconciled answer is that R4 is a router of *addresses* (requests to engines, keys to exact memory, names to verified objects in the UOR network), with a learned model doing the language; the unsolved problem that stands between the two halves is **address formation**, a model that emits the right key [L-ROUTING-26].

---

## 1. The question

Casey's own framing is that R4 "is a prime router", that uor-r4 is "the R4 prime router merged with UOR", and that its core claim is "engineering sublinear compute through geometric prime alignment, moving from prime-gap geometry to Hopf manifold routing", applied to transformers "as sublinear routing that exploits angular embedding non-uniformity via Hopf-base sector discretization", with "semi-prime expert routing" [L-ROUTING §4, quoting Casey's memory note]. This chapter asks what each form of the router computes, what was measured against what, and what R4 does for the system beyond serving language.

A router, in the sense used throughout, is a map r: X → {1, …, K} from inputs to destinations (buckets, experts, memory rows, engines) chosen so that only the destination does work. Two things can make a router valuable. It can be *cheap and exact* (a hash table routes a key to its row in O(1) and is never wrong about where the row is), or it can be *informative* (a learned gate sends a token to the expert that will predict it best). The history below is a long attempt to get the second property from structures that only have the first.

## 2. Origin: from harmonics to a router (Dec 2023 → Jun 2026)

**Spherical harmonics came first, as physics.** On 27 Dec 2023 Casey asked how to visualise "the evolution of spherical harmonics from l=0 to l=10"; a week later this became the Golden Harmonics cosmology, in which each degree l = 0…5 of Y_lm is an so(10) symmetry-breaking epoch with φ setting the schedule [s2-origin §4; MECH-prime-analysis-16; L-GEOMETRY-13]. There is no data structure here: the surviving script assigns "θ = π/4 if isprime(n) else π/2" by hand [MECH-prime-analysis-16]. What persists is a motif, *structure appears at discrete phase shifts where a group grows*.

**Primes entered through the same lens.** On 13 Jan 2024 Casey proposed "the prime numbers are dimensional/angular elements … use spherical harmonics to describe the prime transformations" [s2-origin §4, chat 2024-01-13]. 2024 was an empirical search with ChatGPT as calculator and co-author: complex polar "pulsar" spirals (Mar), "Prime Patterns in 4D" (May), SUSY/so(10) spin models (Jul), the 6k±1 "Casey sieve" (Aug–Oct), a twin-prime proof attempt (Dec) [s2-origin §4–5]. INF, following Stage 1: much of the visual structure was the plotting rule [MECH-prime-analysis-13].

**Zeta zeros entered as the referee.** From July 2024 every model was judged by whether it reproduced the zeros [s2-origin §4]. The rigorous end of that thread is the February 2026 Chebyshev-ψ programme: ψ(x) − x on a uniform log grid, causal detrending, Hilbert phase, forward prediction of a prime-window residual, run under a written leader/worker protocol with SHA1-locked data [MECH-prime-analysis-01, -11; PA-D2]. It closed in nulls. Residual spectral peaks beat phase-randomised surrogates (p ≈ 0.039) but aligned with the zeta ordinates no better than density-matched random γ (p ≈ 0.62) [MECH-prime-analysis-04]; Hilbert-phase transport added ΔAUC ≈ +0.0012 over AR(40) (0.7601 → 0.7613), indistinguishable from an autocorrelation-preserving circular-shift null [MECH-prime-analysis-06; PA-D4]. On 21 Mar 2026 Casey drew the conclusion himself: "nothing short of every single previous prime less than the root of n must be considered … There is no cheat. Divisor landscape is wheel effects too" [s2-origin §4]. It is the first instance of this chapter's pattern: a fixed structure indistinguishable from a matched random one.

**"R4" began as ℝ⁴.** On 7 Feb 2026 Casey asked to "consider all the way up to R^4"; on 16 Feb `conjecture_r4_candidate.py` embedded n ↦ n^ρ(c₁, c₂) ∈ ℂ² ≅ ℝ⁴ with c_j an average of e^{2πin/m} over a split of moduli, and tracked "precession" and "nutation" of a spinning top [MECH-prime-analysis-17]. Its significance test was an IID shuffle with ≤ 10 permutations, the null the ψ programme rejected a week later [MECH-prime-analysis-17, -06]. The Riemannian reading of the name is retrospective (10 Apr: "What if we promoted them to riemannian through the 2i complex plane? That's the idea my router is based on") [L-ROUTING-34; s2-origin §5].

**The router was born on 3 Mar 2026** in one ChatGPT session that began as AI history: "a weighted 4d matrix … reduced or increased in attention like a fractal", then "E8 as quantization", and by 23:34 "geometry as architecture routing structure itself" [s2-origin §4]. On 4 Mar Casey chose "the hyperbolic route" and ran `hyperbolic_router_so8.py`; on 5–6 Mar the AI-Research repository began [s2-origin §4; L-ROUTING-01]. **Hopf entered on 10 Mar** (commits c8ff882 "RR-060 H4/Hopf measure diagnostics" and b42133d "RR-062 Hopf-base angular law") [s2-origin §2; L-ROUTING-02].

**Primes returned as transport, then as addresses.** After the 26 Mar language-model null (§3.2), April's prime-transport line recast routing around primorial wheels and on 9 Apr was itself classified a "trivial carrier" [L-ROUTING-10]. The 5 Apr base_gap router is the bridge to the name [L-ROUTING-11; s2-origin §5]. **"Prime router" first appears on 23 May 2026**: the prime-router repository's README opens "# R4 Prime Router — Evolving Hypersphere Brain World Model", and the next day's Zenodo "Prime R4 Router Research Report" (Hex-Hive) uses the name [s2-origin §2, §4; L-ROUTING-15].

**UOR joined the same week.** Casey organised the "UOR Biweekly Community Call" from 15 May; Alex Flom's PR #1 to prime-router (V&V tests, CI) merged on 23 May, the first UOR touch in git; uor-addr (first commit 12 May) supplied identity digests that prime-router used for `/api/uor/attest` [s2-origin §4; L-ROUTING-16, -30]. On 9–10 Jun the router was "rebased under the official UOR framework and Prism model standards" as uor-r4 [s2-origin §2]. The first point where R4 and UOR meet in code is therefore telling: the router routes *identity-addressed state* [L-ROUTING-16].

Figure 1 places these events on one timeline with the meaning of "router" at each date.

## 3. The concrete forms, one at a time

Each subsection gives the mechanism, what was built and measured, and the verdict.

### 3.1 Hopf-base angular sectors and the K^0.572 law (Mar 2026)

**Mathematics.** Take four coordinates (a, b, c, d) of an L2-normalised embedding and read them as (z₁, z₂) = (a + ib, c + id) ∈ ℂ². Write ρ₁ = |z₁|, ρ₂ = |z₂|, θ₁ = arg z₁, θ₂ = arg z₂ and

- χ = arcsin(ρ₂ / √(ρ₁² + ρ₂²)) ∈ [0, π/2],
- δ = wrap(θ₁ − θ₂) (base longitude),
- α = wrap((θ₁ + θ₂)/2) (fibre phase).

The Hopf map π(z₁, z₂) = (2 z₁ z̄₂, |z₁|² − |z₂|²), after scaling to the unit sphere, sends the point to h = (sin 2χ cos δ, sin 2χ sin δ, cos 2χ) ∈ S². The U(1) action e^{it}(z₁, z₂) shifts θ₁ and θ₂ together, so it changes α and leaves (χ, δ) fixed: (χ, δ) are coordinates on the base S² and α is a coordinate along the fibre circle [L-ROUTING-02; L-GEOMETRY-01]. The router bins all three: K sectors = k_χ · k_δ · k_α, chosen by `_allocate_bins(K)` (largest product ≤ K, smallest spread; K = 64 gives 4 × 4 × 4); χ is binned in u = sin²χ, which is equal-area on S² because the base height cos 2χ = 1 − 2u is uniformly distributed under the area measure (Archimedes' hat-box theorem). With four u-bins the band edges are χ = 0°, 30°, 45°, 60°, 90°, i.e. heights 1, ½, 0, −½, −1. Sector id = b_χ k_δ k_α + b_δ k_α + b_α (Figure 3). There are no learned parameters and the cost is O(1) per token [AI-Research@0e8a4f5 `ai-router/router-research/_inc0171_analysis.py:126-189`, re-read for this chapter; L-ROUTING-02 R6]. In the code the binned α is the "transported" α̃ = wrap(α + ½λ cos 2χ · δ) with λ = 1 [same file, `:79`, `:180-186`; L-ROUTING-03].

Two caveats belong in the definition. First, α = (θ₁ + θ₂)/2 is defined only modulo π, because θ₁ and θ₂ are each defined modulo 2π; binning α over (−π, π] therefore depends on the atan2 branch cut. This is the coordinate shadow of the fact that the Hopf bundle has no global section: S³ is not S² × S¹ (π₁(S³) = 0, π₁(S² × S¹) = ℤ), only locally so over a chart [L-ROUTING-02; L-GEOMETRY-06]. Second, the term ½λ cos 2χ · δ is a deterministic shear of the (α, δ) coordinates; no connection is integrated along any path, so the "Levi-Civita transport" names a term, not a transport [L-ROUTING-03].

**What it was for.** A parameter-free sublinear router: send each query to one small bucket instead of scanning memory or running every expert [L-ROUTING-01, -02].

**What was measured.** On a static PPMI-SVD proxy (100-D, N = 5,000 tokens), sector occupancy was summarised by eff_buckets(K) = exp H(p), the exponential of the occupancy entropy. Over K = 25…400 the fits were ORIG 2.957 · K^0.572 (R² 0.963) and COL_PERM 1.664 · K^0.814 (R² 0.993), where COL_PERM permutes each embedding column independently across rows, keeping marginals and destroying correlations [L-ROUTING-04, `_inc0170_analysis.py:12-13, 82-86`, RECHECKED-OK]. Over the full range K = 25…5,000 the same run gives exponent 0.657 for ORIG and 0.816 for PERM, and the measured eff_orig at K = 5,000 is 638.7 against the law's 386 [`results/analysis/inc0170_large_k.json`, re-read; Figure 5]. At K ≥ 1,000 the measurement is sample-limited: 5,000 tokens spread uniformly over 5,000 bins would occupy only ≈ 3,161 of them [L-ROUTING-04]. Against 100-D k-means, Hopf sectors concentrated far more (rel_diff 31.2% vs 3.1%) [INC-0144, DOC-CLAIM, L-ROUTING-02].

**Verdict.** The supported statement is narrow and real: *embeddings are angularly non-uniform, and a fixed angular map can expose it* [L-ROUTING-02; MECH-early-routing-23]. Three things stop it being a compute result. (1) eff_buckets is an occupancy statistic; each token still visits exactly one bucket, so it measures neither FLOPs, latency nor energy [L-ROUTING-04]. (2) The four proxy dimensions (3, 65, 2, 21) were selected to maximise within-pair correlation (|corr| 0.915 and 0.867) on the training split and then tested against a control that destroys correlation, so concentrated ORIG angles versus spread PERM angles follow from the selection with nothing Hopf-specific [L-ROUTING-04]. (3) k-means equalises occupancy by design, which is exactly what the concentration metric penalises [L-ROUTING-02]. The control that would isolate Hopf structure (same dims, non-Hopf binning, or a random 4-D rotation) was never run [MECH-early-routing-02]. Radial shells died for a simpler reason: on unit vectors every radius is equal [L-ROUTING-05].

### 3.2 The Hopf expert gate, INC-0171 (26 Mar 2026)

**Design.** A 2-layer transformer (d = 128, 4 heads, vocabulary 5,000, sequence 32, batch 64, 4,000 steps) with its FFN replaced by 64 experts (128 → 128 → 128, GELU). Three arms [L-ROUTING-08; `_inc0171_analysis.py:212-298`, re-read]:

- BASELINE: w = softmax(W_g x), k* = argmax w, output = E_{k*}(x). The expert output is *not* multiplied by w and there is no auxiliary loss.
- HOPF: k* = `hopf_sectors(normalize(x), 64)` on hidden dimensions (0, 1, 2, 3). The code comment says "after PCA"; no PCA exists in the file [L-ROUTING-02, R3].
- PERMUTED: k* = σ(HOPF sector) for a fixed permutation σ of the 64 ids.

**Results** (val perplexity, mean of 2 seeds) [`results/analysis/inc0171_lm_integration.json`, `inc0173_wt2_confirm.json`, `inc0172_moe_substitution.json`, re-read; Figure 4 data]:

| Arm | PTB | WikiText-2 | Parameters |
|---|---|---|---|
| BASELINE ("learned" gate) | 152.26 (154.09 / 150.43) | 105.85 (106.96 / 104.74) | 5,660,672 |
| HOPF | 164.54 (165.20 / 163.88) | 114.45 (113.65 / 115.25) | 5,644,288 |
| PERMUTED | 164.41 (164.96 / 163.86) | 114.48 (113.86 / 115.09) | 5,644,288 |
| DENSE FFN (INC-0172, 1 seed) | 135.14 | — | 1,680,640 |
| LEARNED_SPARSE, Switch aux 1e-2 (INC-0172, 1 seed) | 154.78 | — | 5,660,672 |

The parameter gap of 16,384 is the gate matrix, 2 layers × 128 × 64.

**Why PERMUTED ≈ HOPF is guaranteed.** Let s: ℝ¹²⁸ → {1..64} be the sector map and θ = (θ₁, …, θ₆₄) the expert weights, drawn i.i.d. at initialisation. The PERMUTED model computes f(x; σ∘s, θ) = f(x; s, θ′) with θ′_j = θ_{σ⁻¹(j)}: it is the *same partition of hidden space* with the experts relabelled. Because the experts are exchangeable at initialisation and SGD is equivariant under relabelling, θ′ has the same distribution as θ before and after training, so the two arms have identical distributions of outcomes; the observed 0.13 / 0.03 PPL differences are seed noise [L-ROUTING-08; INF for the formal statement]. A permutation of labels is a symmetry of the model, not a null. The null that tests whether *Hopf geometry* matters is a different random partition with matched cell sizes, which was not run [MECH-early-routing-11].

**Why BASELINE is not a learned gate.** argmax has zero derivative and w never multiplies the output, so ∂L/∂W_g = 0: W_g stays at its random initialisation [`_inc0171_analysis.py:226-233`, re-read]. BASELINE is a frozen random linear cone partition of the full 128-D space (cell k = {x : w_k·x ≥ w_j·x ∀j}) that moves only because x moves. So the experiment compared three fixed partitions: a random linear one over 128 dimensions, which won by 8%, and the Hopf binning of four raw dimensions under two labellings. INF: if anything, the result says that a partition using all dimensions beats one using four.

**What followed.** The headline "fixed geometric routing replaces learned gating with < 10% PPL cost" reached the Zenodo AMR preprint (10.5281/zenodo.19243034, 27 Mar) and the prime-router report [L-ROUTING-08]. INC-0172's pre-registered REFINE step (retry the aux coefficient at 1e-3 / 3e-2) was skipped and the study killed the same day as "wrong baseline", removing the dense and learned-sparse arms from the paper (commit 4c339b9) [L-ROUTING-08; MECH-early-routing-12]. The paper's later builds narrowed the claim to "Hopf routing is not measurably better than a randomly permuted fixed routing map", which is supported [L-ROUTING-08; MECH-prime-analysis-38].

### 3.3 Primorial-wheel prime transport (Apr 2026)

**Mathematics.** Wheel W_r = 2·3·5·7·∏q (a primorial), orbit n(j) = 5 + 6j mod W_r, admissibility w_r(j) = 1 iff gcd(n(j) + a, W_r) = 1 for every tuplet offset a. By the Chinese remainder theorem ℤ/W_r ≅ ∏ ℤ/p, so each state j decomposes exactly into a "base phase" b mod 35, a CRT "fibre phase" φ and a depth r; a finite-horizon "spin" σ_H = (b, w(j), …, w(j+H−1)) summarises the next H admissibility bits [L-ROUTING-10]. The number theory is standard and sound. INF: the base/fibre split is a product decomposition, not a fibration, and sharing the vocabulary later let wheel results be cited for S³ routing [L-ROUTING-10].

**Evidence.** Operator models on this state reached 0.267 / 0.249 / 0.260 / 0.242 at delays 2/4/8/16 against chance 0.25; with the shortcut removed, 0.2695; in the delayed retest the full input gives 1.000, the last position alone 1.000, and everything except the last position 0.258 (chance 0.25) [L-ROUTING-10]. The carrier test of 9 Apr concluded "TRIVIAL CARRIER — all cases confirmed" (commit f91a21a) [L-ROUTING-10]. The base_gap router built from the same state resolved 0.990 of prime-trace queries against angular Hopf's 0.168, but its key (b, r, next_return_gap) contains the answer the benchmark asks for [L-ROUTING-11].

**Verdict.** Abandoned. This is the programme's earliest record of the failure mode "an exact carrier is not a computation": the harmonic channel stores what was put in and computes nothing. The later claim that the signal is "distributed along the geodesic path" is contradicted by the cited table itself [L-ROUTING-10, §7 X5].

### 3.4 Prime vectors v_k(p) = sin(γ_k ln p) and the zeta-window router (May–Jul 2026)

**Mathematics.** In prime-router the vocabulary is sorted alphabetically and word w receives the rank-th prime p_w; in the Rust/WASM port each new word receives the next prime by arrival [L-ROUTING-12; prime-router@c99589b `server.py:877-889`; Prime-Analysis `r4-prime-router-wasm/src/lib.rs:874-897`]. Its vector is v(w)_k = sin(γ_k ln p_w), k = 1…512, with γ_k the k-th zeta ordinate, normalised and scaled by 0.1 [`server.py:889-895`, RECHECKED-OK]. Since sin(γ ln p) = Im p^{iγ}, v(w) samples the oscillatory terms of the explicit formula at x = p_w. INF, a short derivation: ⟨v(p), v(q)⟩ = ½ Σ_k [cos(γ_k ln(p/q)) − cos(γ_k ln(pq))], so the similarity of two words depends on the ratio of their primes, which under alphabetical assignment is a function of alphabetical rank. The vectors are dense pseudo-random codes whose geometry is number-theoretic, not semantic.

A session state accumulates H ← normalise(γH + (1 − γ)S) with S = Σ v_w over query words and γ = 0.5, on S⁵¹¹ (the README calls it "Hopf S³"; the "4-D projection" is the norms of four 128-blocks). The query is sent to one of 16 log-spaced "windows" (each an orthonormal basis Q_w of explicit-formula oscillators over ≈ 152 zeta ordinates) by argmax_w ‖Q_wᵀ y‖ · (1 + bias_w), where bias_w = (digest byte / 255 − 0.5) · 0.04 comes from a hash of the caller's identity [L-ROUTING-14; `server.py:450-462, 1717-1783`, RECHECKED-OK].

**Evidence.** Neither repository contains a quantitative evaluation [L-ROUTING-12, -14]. The Stage 3 replication of the window formulas (same constants, Odlyzko zeros) found the relative gap between the best and second-best window has median 0.45% and is below the identity bias's 4% swing in 100% of 300 random queries; across random identities the hash changes the routed window in 54% of (query, identity) pairs [L-ROUTING-14, REPLICATED-ANALYSIS, `/home/user/scripts/stage3-routing/window_sim.py`]. A uor-r4 audit found the window router chose maximum projection norm, with the Hopf values "recorded after selection" [L-ROUTING-14, #969]. Later measurements of the zeta codes themselves: as token codes they "collide far more than a hash does"; as RoPE frequencies they are "no better than random sets"; disabling them scored 91/96 against 86/96 with them [L-ROUTING-12, cloud review 25 Sep, DOC-CLAIM]. The language in the product came from GloVe (dims 0–49 replaced when present), a trigram generator and an Ollama/Gemma voice; uor-r4's own evidence note says "No token-level generation by geometry" [L-ROUTING-12; MECH-early-routing-17, -19].

**Verdict.** The prime is a fixed function of an arbitrary rank, so the phases encode identity, not meaning, which uor-r4 later wrote down in those words [L-ROUTING-12]. The window router was decided by the caller's hash about half the time. "Replaces the transformer MoE gating" is contradicted; "zero-weight" is contradicted [L-ROUTING-12, -14].

### 3.5 Product-of-primes keys and gcd composition (May → Nov 2026)

**Mathematics.** Address a multiset S of tokens by A(S) = ∏_{v∈S} p_v^{c_v}. By unique factorisation the map S ↦ A(S) is a lattice isomorphism between finitely supported multisets over the vocabulary and (ℕ_{>0}, |):

- gcd(A, B) = ∏ p_v^{min(c_v, c′_v)} is the shared multiset;
- A | B iff S_A ⊆ S_B (containment);
- lcm(A, B) = ∏ p_v^{max(c_v, c′_v)} is the union;
- A · B is the multiset sum [L-ROUTING-13].

A worked example (Figure 2) with the prime-router assignment on a five-word vocabulary sorted alphabetically, cat → 2, dog → 3, mat → 5, ran → 7, sat → 11: "cat sat mat" ↦ 2·11·5 = 110 and "dog sat mat" ↦ 3·11·5 = 165; gcd(110, 165) = 55 = 5·11 = {mat, sat}; lcm = 330 = {cat, dog, mat, sat}; the query "sat" (11) divides both. With repetition, "cat cat sat" ↦ 2²·11 = 44 and gcd(44, 110) = 22 = {cat, sat} (one cat, by the min rule). Adding "bat" to the vocabulary shifts every alphabetical rank (bat → 2, cat → 3, …) and so changes every stored key, which is why the arrival-order assignment of the Rust port, and later token-id order, replaced it (INF from `sorted(...)`, [L-ROUTING-12]).

**Forms built.** prime-router's sentence key with score 100 · #{query primes dividing the key} + cos(query, stored) [`server.py:729-760`, RECHECKED-OK]; the WASM port's `u128` key with `saturating_mul` [`lib.rs:908`, RECHECKED-OK]; the AIM proposal ("shared meaning = gcd(W_A, W_B)", never built); uor-r4's `prime_route_attention.rs` with semiprime experts e_t = p_{t−1} p_t, for which gcd(e_t, e_{t+1}) = p_t whenever the primes of tokens t−1 and t+1 differ; uor-r4's `prime_read.rs` (sorted sparse count tables, equivalence to elementwise min pinned by tests, no non-test caller); lexlean-r4's `resolvePrimeAddress` by sorted-merge gcd; and R4-Laboratories' gcd read [L-ROUTING-13, R10].

**Width.** Exact products do not fit fixed words. With 4,096 token primes (p₄₀₉₆ = 38,873, 15.25 bits) a 128-bit key holds 8 primes (122.0 bits) and overflows at 9 (137.2 bits); `saturating_mul` then sticks at u128::MAX and every longer sentence collides [L-ROUTING-13; Figure 2 data, computed]. AIM's fix, projecting prime indices through zeta frequencies into a fixed block, destroys the gcd property [MECH-prime-analysis-31; L-ROUTING-13]. INF: the right engineering form keeps the sorted factor list (a sparse multiset) and computes gcd by merge, as `prime_read.rs` and `resolvePrimeAddress` already do; the product is then a canonical name, not a stored integer.

**Evidence and verdict.** The gcd read is exact with unique primes and degrades with shared prime pools (0.62 / 0.25) [L-ROUTING-13, r4labs-19, DOC-CLAIM]. In prime-router the ×100 divisibility term was an inverted index over word ids in integer encoding, and it dominated retrieval for months until uor-r4 found its "geometric" query was the wrong kind of vector: querying with the exact stored sentence ranked its own vector at the 0.4938 percentile of 46,342 candidates; a content-built query ranked it at 1.0000, and MRR rose 0.7179 → 0.8542, then 0.8763 with the lexical term removed [L-ROUTING-17, `archive/geometry_selfmatch_486.md:27`, RECHECKED-OK]. "Factorisation = composition, gcd = shared sub-object, primes = atoms" is supported; it is the one place where "prime router" has an exact, defensible meaning [L-ROUTING-13].

### 3.6 The prime-zeta codebook and the admission head (Oct 2026)

**Mathematics.** Token i ↦ p_{i+1}; θ_k(p) = γ_k ln p mod 2π over 512 ordinates; four phasors per 8-D block give a point of ℂ⁴, split into two ℝ⁴ spinors and snapped to the nearest of 16 roots of one E8 orbit; the writer cell is (root of block 0, root of last block), 16 × 16 = 256 cells with a 16-per-cell quota and a uniqueness pass making all 4,096 codes distinct [L-ROUTING-21; uor-r4@55cbc3b24 `crates/uor-r4-discrete/src/prime_zeta.rs`]. The admission head scores a read vector against cell roots by L1 distance, admits the K = 8 nearest occupied cells and ranks tokens inside them; the doc proves top-1 ≤ top-8 ≤ N_admitted [L-ROUTING-22].

**Evidence.** At zero updates on a 14,287-row DEV set with 3,847 P_succ rows, P8 admitted 127 target rows; quota-matched nulls Q0–Q2 admitted 178 / 184 / 126 and random injective nulls R0–R2 183 / 188 / 96; chance is ≈ 120; paired comparisons lost to four of the six nulls and the authors write "P8 sits near chance" [`docs/labs/r-prime-zeta-vs-nulls/README.md:80-132`, RECHECKED-OK; L-ROUTING-21]. The admission head capped recall structurally (rung 0's bar of 1,941 was unreachable with 1,920 targets admitted), and both October attention runs ended with admission collapse in treatment and control alike [L-ROUTING-22]. R4-Laboratories' zeta-ring probes route correctly (0.988 / 0.923 / 0.725 at K = 500 / 2,000 / 8,000 against a random-bijection control at 0.042 / 0.013 / 0.004), but with the routing planted; their own summary is "zeros buy resolution, not meaning" [L-ROUTING-21, DOC-CLAIM]. Casey's 16 Nov "Our archive is wrong — zeta ring does work" is untested by a fair design; the random-bijection ring-adjacency test is specified, not built [L-ROUTING-21, §7 X10].

**Verdict.** The constructor is a sound injective code; injectivity is the only property it provably needs, and a quota-matched random injective code does as well or better [L-ROUTING-21]. This is the one live place where prime-derived addresses route anything inside a model, and the TypeScript port of it ships in R4's browser engines (`src/engine/codebook.ts`) [L-ROUTING §4].

### 3.7 Pair rows and exact memories addressed by keys (Nov–Dec 2026)

**Pair rows.** 187,413 rows of 256 int16 values, one per unordered token pair seen in ≥ 2 training turns, addressed by p_a · p_b, which by unique factorisation is an order-free injective pair code; it fits 31 bits because p₄₀₉₆ · p₄₀₉₅ = 38,873 · 38,867 = 1,510,876,891 < 2³¹ [L-ROUTING-25; `uor-r4-integer/src/fbs_pair_rows.rs:67-80`, RECHECKED-OK]. Served exact replies rose 423 → 524 (seed 2) and 409 → 516 (seed 3) of 2,218; the gain is memorisation of training pairs ("a reply served that way is a stored TRAIN reply"), and facts did not transfer ("Capital: 0 and 1 of 34") [L-ROUTING-25, VERIFIED-LOG per Stage 1]. INF: any pairing function would do; the value is exactness and order-invariance, not number theory.

**Exact memories.** Clause addresses A_c = ∏ p with admission iff gcd(q, A_c) > 1; an exact turn memory; a Cl(0,6) slot address; TRUNK-SPEC rows addressed by exact codes of the last 2–4 token ids [L-ROUTING-26]. With the true address the object store answered 80/80 against 0/80 without memory, but the sieve, forming its own query, recovered 20/80; a formed slot address answered 40/40 unseen recombinations against 0/40 for a pair table, while the learned vocabulary scored 0/40 on held-out wording [L-ROUTING-26, DOC-CLAIM]. TRUNK-SPEC's summary is the sentence this chapter is organised around: "every address the model had to learn failed; every address that was given worked" [L-ROUTING-26; timeline E15]. R4's own Clifford object store recalls 100% up to 4,096 tokens with the store on and 0% off, a test of the hash table, not the network [L-ROUTING-28].

### 3.8 R4's "H4 120-icosian" router (Dec 2026)

**Mathematics.** 120 two-bit ternary experts plus a shared expert, top-2 with Q15 weights. In v2–v7 the index is idx₀ = (30·dom + (sign_bits ⊕ (shell & 15)) + frame) mod 120 and idx₁ = idx₀ + 1 + ((7·frame + shell) mod 119), where dom = argmax_i |q_i| of the block's S³ state and sign_bits are its four signs; the comment says "Project onto the 24 Hurwitz units + 96 golden-ratio icosians", but no icosian is computed, and without the per-token frame counter only 4 × 16 = 64 of the 120 primary experts are reachable [L-ROUTING-27, R13]. The S³ state comes from `w_rotor`, initialised randomly and never updated: no gradient, shadow or optimiser state exists for it, and the state is never renormalised, so |q| drifts to 1.04–1.40 after 16,384 tokens in a simulation of the exact arithmetic [L-ROUTING-27, R14; L-GEOMETRY-08]. UORL v8 replaces the hash with a learned ternary gate: score_e = (W_gate,e · x_INT4) · s_e >> 8 + bias_e, top-2 [R4@7252cc3 `model.rs:453-486`, RECHECKED-OK].

**Verdict.** v2–v7 routed tokens by an octant hash of a frozen random projection plus a position counter; "experts alive 118.2–120 of 120" measures use, not usefulness [L-ROUTING-27]. v8 is the programme's first trained gate since March [L-ROUTING-27].

### 3.9 The Hopf-MoE golden-ratio S³ bias (Dec 2026)

**Mathematics.** For tok = id & 4095 and position pos: η = (π/2)·frac(0.618…·tok + pos/32), ξ₁ = 2π·frac(0.382…·tok + 0.078125·pos), ξ₂ = 2π·frac(0.236…·tok + pos/8), q = (cos η cos ξ₁, cos η sin ξ₁, sin η cos ξ₂, sin η sin ξ₂) ∈ S³ (Hopf-torus coordinates; 0.382 = φ⁻², 0.236 = φ⁻³). Router logits = x W_routerᵀ + q W_hopfᵀ with W_hopf ∈ ℝ^{E×4} learned, Tsallis-16 normalisation, 24 experts top-2 in a 16-layer, 768-wide, 403 M-parameter model with vocabulary 49,152 [L-ROUTING-29; uor-r4 `crates/uor-r4-hopf-train/src/model.rs:29-50, 153-163`, RECHECKED-OK].

**Verdict.** q is a fixed function of (id mod 4096, pos), so 12 token ids share each value; the only learned geometric parameter is a 4-column linear map, and π: S³ → S² is never applied [L-ROUTING-29]. The learned router does the routing. The control INC-0171 lacked, the same run with q shuffled across tokens or zeroed, is still missing; no held-out result exists [L-ROUTING-29].

### 3.10 κ-labels, object stores and routing between engines (May → Dec 2026)

**Mathematics.** κ(x) = H(canon_F(x)) for a published canonical form canon_F (JCS + NFC JSON, deterministic CBOR, ASN.1 DER, weight-file Merkle skeletons and others) and H one of BLAKE3, SHA-256, SHA3-256, Keccak-256, SHA-512; the label is `<alg>:<hex>` and every `address()` returns a replayable witness [L-ROUTING-30; L-ECOSYSTEM-05]. κ is an exact identity up to hash collision, without algebra: equal canonical forms get equal labels, and nothing else is computed from the label.

**Evidence.** uor-addr ships 361 tests and 19,074 NFC vectors across five identities (DOC-CLAIM); its Lean package does not build in CI [L-ROUTING-30]. κ-prefix KV reuse (load the longest saved prompt prefix keyed by κ(model ‖ prefix ids)) cut first-token latency on a ≈ 1,500-token prefix from 59.3 s to 1.29 s in Chromium and 720.6 s to 24.6 s in Firefox, the largest measured latency win in the ecosystem [L-ROUTING-31; Hologram `docs/Q-COMPUTE.md:125-140`, VERIFIED-LOG per Stage 1]. Foundry's "Prism R4" policy routes requests to engines and weights by eleven first-match rules with seven proved invariants [L-ROUTING-33; L-ECOSYSTEM-16]; uor-r4's `loopback.rs` serves `/v1/chat/completions` on 127.0.0.1 and R4 serves `/api/v1/*` from Node [L-ECOSYSTEM-27]. R4 itself uses no uor-addr call: its `uor://r4/cl06/…` labels are 64-bit non-cryptographic hashes of text, not κ-labels [L-ROUTING-28, R22].

**Verdict.** This is the routing that is real, tested and shared, and it routes requests and names, not tokens [L-ROUTING-30, -31, -33].

## 4. The evidence assembled: address versus meaning

Figure 6 puts every controlled routing result on one chart, grouped by what the router was asked to do. The split is complete in the record available to this audit.

**Routing meaning or compute by a fixed structure: no result beats its control.** Hopf gate = permuted labels (164.54 vs 164.41 PPL), and both lose to an untrained linear partition and to a dense FFN at 30% of the parameters [L-ROUTING-08]. Zeta windows are decided by the caller's hash in 54% of cases [L-ROUTING-14]. Hopf-filtered retrieval sits at chance for its occupancy (MRR 0.0045 with 456 sectors, chance 0.0022; 0.0743 with 16, chance 0.0625) [L-ROUTING-18]. Prime-zeta P8 admits 127 rows against chance ≈ 120 and loses to four of six injective nulls [L-ROUTING-21]. Learned SpiralCore routing loses to frozen random routing 8 of 8 [L-ROUTING-24]. Tropical route composition lands below the unigram floor (top-1 0.0044 vs 0.0620) [L-ROUTING-19]. 2I placement equals its order-shuffled control (8.37% vs 8.38%) [L-ROUTING-20]. Routed prompt layers fall inside the baseline's own spread [L-ROUTING-09]. Prime transport's signal lives in the last position [L-ROUTING-10].

**Routing to an address that is given: every result works.** True address 80/80 vs 0/80; formed slot address 40/40 vs 0/40; pair rows +101 and +107 served replies; Clifford store 100% vs 0%; a planted zeta ring 0.988 vs 0.042 [L-ROUTING-21, -25, -26, -28]. The one *content-derived* router that worked is ordinary inverted-file retrieval: advertised cells scored by ⟨q, c⟩ − ‖c‖²/2, which equals nearest-centroid assignment since ‖q − c‖² = ‖q‖² − 2(⟨q, c⟩ − ‖c‖²/2), found the right cell 98.2% of the time against 19.5% without the norm term while scoring 1.2% of keys; eight probes served top-1 17.2% against dense 18.1% with 2,560 instead of 8,192 comparisons [L-ROUTING-23]. The uor-r4 retrieval fix is the same lesson: retrieval worked once query and store were the same kind of vector, i.e. dense content retrieval [L-ROUTING-17].

**Why the split is so clean.** INF, stated as a general principle the record supports: a fixed partition r of input space is informative only if the coordinates it bins carry information the downstream computation needs. In a trainable model, downstream weights adapt to *any* fixed partition, so a geometric partition is a hash unless it beats a random partition of matched cell sizes [L-ROUTING-02, -08 Lessons]. Primes, zeta zeros, Hopf sectors and E8 roots are all exact and all data-independent; their exactness is exactly what makes them good addresses and why they cannot, by themselves, carry meaning. Figure 7 draws this as two pipelines that share the address layer and differ in where the key comes from.

**Where the controls were weaker than the claims.** An untrained "learned" gate, a permutation that is a model symmetry, dimensions selected on the statistic they were tested on, occupancy entropy reported as compute, keys that contained the answer, IID-shuffle nulls on autocorrelated series [L-ROUTING §9; MECH-prime-analysis-17]. The programme's own kill lists and reviews caught most of these, usually months after the claims reached preprints [L-ROUTING §9].

## 5. The reconciled answer: what R4 routes

At R4@7252cc3 and uor-r4@55cbc3b24 [L-ROUTING §4]:

1. **Tokens to experts**: by a learned ternary top-2 gate (R4 v8) or a learned router with a hashed S³ bias (Hopf-MoE). Standard MoE routing; nothing prime-based or Hopf-geometric decides it.
2. **Tokens to output candidates**: in uor-r4 M1 and R4's TypeScript engines, the prime-zeta 16 × 16 admission head; measured at chance as an initialiser and as a recall cap.
3. **Keys to exact memory**: Clifford store, turn memory, gcd sieve, pair rows; perfect when the key is supplied, failing when the model must form it.
4. **Requests to engines and names to content**: the local `/v1` endpoint, the Prism R4 route policy, κ-labels, object stores, κ-prefix KV reuse; built, measured where measured, and system functions rather than language.

"Prime router" is therefore two separable claims. **(a) Primes as exact identities with algebra** is true, implemented and limited only by width; it gives the same exact, collision-free identity κ-labels give objects, plus composition (share, contain, union) that hashes cannot give. **(b) Primes or Hopf sectors as a router of compute or meaning** is unsupported by every test. The defensible beyond-language role for R4, offered for Casey's confirmation (INF): (i) the studio's local API, routing other harnesses' requests to a local engine under a verified-identity policy; (ii) an exact addressed memory for facts and objects, keyed by prime products (where composition is needed) or κ-labels (where identity suffices), queried by gcd and containment; (iii) content routing of κ-addressed objects over SpiralCore and Stitch, where content addressing already has its measured wins [L-ROUTING §4; L-ROUTING-31]. The Hopf/S³ structure keeps one open, coherent role: as the *quantizer-shaped address* of the gain–shape split x = r·u, where a sector is a quantized direction u and the address should be judged by distortion at a bit budget, not by occupancy [L-ROUTING-35; L-GEOMETRY-21]. That role belongs to the data-structure chapter; here it explains why "angular non-uniformity", the one durable observation of March, links routing to quantization [MECH-early-routing-23].

## 6. What is untested

Four experiments would settle what remains, each cheap relative to the work already spent:

1. **The kept-fibre test (#2825)**: five equal-byte arms over the icosian Hopf map (base + fibre, base only, bank tag, permuted fibre, no Hopf), pre-registered and held since 25 Oct. It is the only form of the Hopf idea the vision depends on that has never run [L-ROUTING-18; L-GEOMETRY-07].
2. **Hopf-MoE with the S³ bias shuffled across tokens** (or zeroed), to credit or drop the geometric term [L-ROUTING-29].
3. **A fair INC-0171 rerun**: a gate-weighted, trained top-k router; an independent random partition with matched cell sizes; the dense FFN at matched parameters [MECH-early-routing-11].
4. **The fair zeta-ring test** with a random-bijection control, as specified on 16 Nov [L-ROUTING-21].

Beyond these sits the research problem itself: a model that forms addresses. Every exact-memory result says the lookup is solved; none says the key can be learned [L-ROUTING-26].

## Key takeaways

- "Prime router" has meant ℝ⁴ embedding, a compute router, a prime-keyed retrieval and window router, prime addresses inside a model, a learned MoE gate, and routing between engines and to memory; only the last is a working system function today [L-ROUTING §4].
- Products of primes give exact multiset algebra (gcd = shared, divisibility = containment, lcm = union). It is correct, implemented in `prime_read.rs` and PrimeAddress, and limited by width: 8 primes of 15 bits fill a u128 [L-ROUTING-13].
- Every fixed structure asked to route meaning (Hopf sectors, zeta windows, prime-zeta cells, 2I placement, SpiralCore routes, an octant hash) tied a random or hash control [L-ROUTING-08, -14, -18, -21, -24].
- Every address that was supplied worked; every address the model had to learn failed. Address formation is the central open problem [L-ROUTING-26].
- INC-0171's Hopf ≈ permuted result is a model symmetry, and its "learned" baseline was untrained; the narrowed preprint claim is the supported one [L-ROUTING-08].
- The K^0.572 law describes occupancy on correlation-selected dimensions; it is not compute and it bends to 0.657 over the full K range [L-ROUTING-04].
- R4's live routers are a learned ternary gate and exact hash stores; its `w_rotor` is untrained and its `uor://` labels are text hashes, not κ-labels [L-ROUTING-27, -28].
- The coherent future role is a router of addresses in the UOR system, with Hopf/S³ kept only as a quantizer-shaped address to be judged by distortion [L-ROUTING §4, -35].

## Open questions for Casey

1. When you say R4 "is a prime router", do you mean (a) exact prime identities with gcd composition for memory and objects, (b) routing of compute by geometry, or (c) the studio's role routing requests and content in the UOR network? The evidence supports (a) as mathematics and (c) as built.
2. Should R4's addressed memory use prime products (composition needed) and κ-labels (identity only) side by side, and should the `uor://r4/…` labels become real uor-addr BLAKE3 κ-labels?
3. Is `w_rotor` meant to stay frozen? If the S³ state is meant to carry information it needs a gradient path, renormalisation and a rotor-off ablation.
4. Will you run #2825 and the shuffled-bias Hopf-MoE control before the S³ machinery goes further into the shipping line?
5. What result supports "zeta ring does work" (16 Nov)? Would you accept the random-bijection design as the deciding test?
6. Do you want errata for Zenodo 19243034 (untrained gate, symmetric permutation) and the Hex-Hive "Deterministic Collision Avoidance" theorem?
7. Which meaning of "R4" should the thesis treat as canonical: ℝ⁴ ≅ ℂ² ≅ ℍ (its origin), the R⁴ tangent space, or "Riemannian 4"?

---

## Figure specifications

All figures: SVG, sans-serif labels, one accent colour for "treatment / the router under test", grey for controls, a dashed line for chance or a theoretical ceiling. Verdict colours where used: green = supported / works, amber = partly / descriptive only, red = contradicted or null, grey = untested. Data files are in `/mnt/project-files/r4-program/stage4/data/`.

### Figure 1 — Six meanings of "router", Dec 2023 → Dec 2026 (timeline)

- **Purpose:** show that the word changed meaning repeatedly and where each meaning was tested.
- **Type:** swimlane timeline.
- **Data:** `prime-router-fig1-timeline.csv` (columns: date, lane, event, meaning_of_router, verdict, source).
- **Layout:** x = time. Use a broken axis: Dec 2023 – Jan 2026 compressed to 20% of the width (origin lane only), Feb – Dec 2026 on the remaining 80% at uniform scale. Six horizontal lanes top to bottom: `origin` (harmonics, primes, zeta, ℝ⁴), `compute` (geometry routes compute), `prime` (prime transport and the prime-router product), `uor` (UOR join events), `address` (prime/zeta addresses inside uor-r4), `system` (routing between engines and to memory). One dot per CSV row on its lane, labelled with a ≤ 8-word short form of `event`; dot fill by `verdict` (null / contradicted / circular / abandoned → red; occupancy only / not compute / memorised / inverted index → amber; built / live / fixed → green; idea / context / speculative / untested → grey).
- **Callouts (max 6):** 13 Jan 2024 "primes as angular elements"; 23 Feb 2026 "zeros no better than random γ (p≈0.62)"; 10 Mar "Hopf enters"; 26 Mar "Hopf 164.54 ≈ permuted 164.41"; 23 May "'R4 Prime Router' named; Flom PR #1"; 6 Dec "every learned address failed; every given address worked".
- **Caption:** "The word 'router' named six different things. Tests of geometry routing compute or meaning (red) all returned nulls; exact addresses and system routing (green) are what works. Sources: s2-origin, ledger-routing."

### Figure 2 — Prime keys as exact multiset algebra, and the width limit

- **Purpose:** make the one defensible meaning of "prime router" concrete.
- **Type:** two panels: (a) worked-example diagram, (b) line chart.
- **Panel (a), geometry and labels:** a five-row vocabulary table on the left: cat → 2, dog → 3, mat → 5, ran → 7, sat → 11 (caption under it: "rank in alphabetical order → rank-th prime, as in prime-router `server.py:877-889`"). To the right, two overlapping circles (Venn). Left circle labelled "A = cat·sat·mat = 2·11·5 = 110", right circle "B = dog·sat·mat = 3·11·5 = 165". Left-only region: "cat (2)"; right-only: "dog (3)"; intersection: "mat (5), sat (11)". Below the Venn, four equation chips, each with an arrow to the region it denotes: "gcd(110, 165) = 55 = mat·sat → shared", "lcm(110, 165) = 330 → union", "11 | 110 and 11 | 165 → query 'sat' contained in both", "110 · 165 = 18,150 → multiset sum". A small inset box: "with repetition: cat·cat·sat = 2²·11 = 44; gcd(44, 110) = 22 = cat·sat (min of exponents)". A second inset in red text: "add 'bat' → bat = 2, cat = 3, … every key changes (alphabetical assignment)". A third inset: "semiprime experts e_t = p_{t−1}·p_t; gcd(e_t, e_{t+1}) = p_t when tokens t−1 and t+1 differ".
- **Panel (b), data:** `prime-router-fig2-key-width.csv` (columns: words, log2_product_primes_near_p4096, log2_product_primes_near_p512, …). x = number of distinct words in a key (1–12); y = bits of the product (0–190). Two lines: "primes near p₄₀₉₆ = 38,873 (4,096-token vocabulary)" and "primes near p₅₁₂ = 3,671". Horizontal reference lines at 31 bits ("int32 pair-row address: p₄₀₉₆·p₄₀₉₅ = 1,510,876,891 < 2³¹") and 128 bits ("u128 key; `saturating_mul` sticks at u128::MAX beyond this"). Mark the crossing at 9 words (137.2 bits) for the large vocabulary.
- **Caption:** "Unique factorisation makes products of primes an exact set algebra: gcd is the shared content, divisibility is containment, lcm is union. The limit is width: eight 15-bit primes fill 128 bits. Keep the sorted factor list and compute gcd by merge (`prime_read.rs`, `resolvePrimeAddress`) rather than storing the product. Sources: L-ROUTING-13, -25."

### Figure 3 — The Hopf chart (χ, δ, α) and sector binning

- **Purpose:** show exactly what the Hopf-base router computes, with the equal-area χ bins and the fibre caveat.
- **Type:** three-panel diagram with a formula strip.
- **Panel (a), "S³ and its fibres":** stereographic projection of S³ to ℝ³ drawn as three linked Hopf circles (Villarceau circles on one torus, plus the vertical axis line and the unit circle in the xy-plane as the two degenerate fibres χ = 90° and χ = 0°). Label: "each circle = one fibre = one point of S²; moving along a circle changes α only".
- **Panel (b), "base S² and the K = 64 grid":** an orthographic sphere with five horizontal circles at heights z = cos 2χ = 1, ½, 0, −½, −1, labelled χ = 0°, 30°, 45°, 60°, 90° and annotated "u = sin²χ bins of width ¼ → equal-area bands (Archimedes)". Four meridians at δ = −180°, −90°, 0°, 90° dividing each band. To the side, a colour wheel split into four quadrants labelled "α̃ bin 0–3 (fibre)". Text: "k_χ × k_δ × k_α = 4 × 4 × 4 = 64 = `_allocate_bins(64)`".
- **Panel (c), worked example (draw as a pipeline of boxes):** "(a, b, c, d) = (0.6, 0.2, 0.3, −0.4)" → "z₁ = 0.6 + 0.2i, z₂ = 0.3 − 0.4i; ρ₁ = 0.6325, ρ₂ = 0.5000" → "u = sin²χ = 0.3846, χ = 38.33°; θ₁ = 18.43°, θ₂ = −53.13°" → "δ = θ₁ − θ₂ = 71.57°; α = (θ₁ + θ₂)/2 = −17.35°; α̃ = α + ½ cos 2χ · δ = −9.09°" → "bins (b_χ, b_δ, b_α̃) = (1, 2, 1)" → "sector = 1·16 + 2·4 + 1 = 25". Plot the example's base point h = (0.3077, 0.9231, 0.2308) on panel (b) as a dot in the second band, third longitude cell.
- **Caveat strip (bottom, amber):** "α is defined only mod π (θ₁, θ₂ are mod 2π), so the α bin depends on the atan2 branch cut — no global section; S³ ≠ S² × S¹. The ½λ cos 2χ · δ term is a fixed shear of (α, δ), not a parallel transport. In the LM test the four coordinates were raw hidden dims (0, 1, 2, 3); in the proxy, dims (3, 65, 2, 21) chosen for high within-pair correlation."
- **Data:** formulas only (`AI-Research@0e8a4f5 ai-router/router-research/_inc0171_analysis.py:126-189`); example computed for this chapter.
- **Caption:** "The Hopf-base router: four coordinates become a point of ℂ², the base angles (χ, δ) and fibre angle α are binned on an equal-area grid, and the sector id is a mixed-radix number. No parameters, O(1) per token. Sources: L-ROUTING-02, -03; L-GEOMETRY-01, -06."

### Figure 4 — INC-0171: why "permuted ≈ Hopf" is guaranteed

- **Purpose:** show the design flaw and the numbers together.
- **Type:** left: schematic; right: dot-and-bar chart.
- **Left schematic:** three columns, one per arm, each showing the same pipeline "hidden x ∈ ℝ¹²⁸ → partition → 64 experts → output". Draw the partition as a disc divided into coloured cells.
  - Column 1 "BASELINE (labelled 'learned')": cells are random linear cones over all 128 dims; annotate "softmax(W_g x) → argmax; output not × gate; no aux loss ⇒ ∂L/∂W_g = 0 ⇒ W_g frozen at init". Draw W_g with a padlock.
  - Column 2 "HOPF": cells from `hopf_sectors` on dims (0, 1, 2, 3); cells numbered 1–64 with experts E₁…E₆₄ attached by arrows in order.
  - Column 3 "PERMUTED": identical cell geometry to column 2 (same disc, same boundaries), but the arrows from cells to experts are crossed according to σ. Overlay the equation: "f(x; σ∘s, θ) = f(x; s, θ∘σ⁻¹); θ i.i.d. ⇒ same distribution ⇒ same expected PPL".
  - Beneath the three columns, a fourth grey dashed box labelled "MISSING NULL: an independent random partition with matched cell sizes + a trained gate + dense FFN at matched parameters".
- **Right chart data:** `prime-router-fig4-inc0171.csv` (columns: increment, corpus, arm, seed, n_params, final_val_ppl, final_eff_buckets). Two groups on the x-axis, "PTB (INC-0171)" and "WikiText-2 (INC-0173)"; within each, bars for BASELINE, HOPF, PERMUTED at the mean, with the two seed values as dots. y = validation perplexity, axis 100–170. Add, in the PTB group only, two hollow bars from INC-0172 (single seed): DENSE 135.14 (label "1.68 M params, 30%") and LEARNED_SPARSE 154.78. Label HOPF and PERMUTED means (164.54 / 164.41; 114.45 / 114.48) and the gap "Δ = 0.13" / "Δ = 0.03".
- **Caption:** "INC-0171 compared three fixed partitions. Relabelling Hopf sectors with a permutation is a symmetry of a model with exchangeable experts, so Hopf ≈ permuted is guaranteed; the 'learned' gate never received a gradient. A dense FFN with 30% of the parameters beat every routed arm. Sources: L-ROUTING-08; AI-Research@0e8a4f5 `_inc0171_analysis.py:212-298`, results JSON."

### Figure 5 — Occupancy is not compute: the K^0.572 law against its data

- **Purpose:** show what the "sublinear routing law" measured and where it stops holding.
- **Type:** log–log line/scatter chart.
- **Data:** `prime-router-fig5-occupancy.csv` (columns: K, eff_orig, eff_perm, ratio_perm_over_orig, law_orig_2.957K^0.572, law_perm_1.664K^0.814, uniform_occupied_ceiling_K(1-exp(-N/K)), in_fit_range_25_400). N = 5,000 tokens.
- **Elements:** x = K (sectors), 20–6,000, log; y = effective buckets exp H(p), 10–6,000, log. Filled accent dots: eff_orig; hollow grey dots: eff_perm (COL_PERM). Solid accent line: 2.957·K^0.572 drawn over K = 25–400, dashed beyond to 5,000; solid grey line: 1.664·K^0.814 likewise. Thin black diagonal y = K ("every sector equally used"). Dotted black curve: K(1 − e^{−N/K}) labelled "occupied-bin ceiling for 5,000 uniform tokens". Shade K ≥ 1,000 light grey, label "sample-limited". Annotate at K = 5,000: "measured 639 vs law 386"; annotate the full-range fit "exponent 0.657 over K = 25–5,000".
- **Side note box:** "eff_buckets is occupancy entropy. Each token still visits exactly one sector: compute per token is constant in K for every curve on this chart. Dims (3, 65, 2, 21) were selected for within-pair correlation 0.915 / 0.867; COL_PERM destroys correlation."
- **Caption:** "The 'canonical routing law' fits occupancy on correlation-selected dimensions over K = 25–400; over the full range the exponent is 0.657 and large K is sample-limited. It describes the input distribution, not the cost of routing. Sources: L-ROUTING-04; AI-Research@0e8a4f5 `results/analysis/inc0170_large_k.json`."

### Figure 6 — Routing results against their controls

- **Purpose:** the chapter's evidence in one view.
- **Type:** small-multiple dot strips (one row per experiment, each with its own native-unit axis), in two blocks.
- **Data:** `prime-router-fig6-results-vs-controls.csv` (columns: row, group, experiment, ledger_id, metric, unit, better, treatment_label, treatment_value, control_label, control_value, control2_label, control2_value, reference_label, reference_value, verdict, evidence, source). 19 rows.
- **Layout:** block A header "Fixed structure asked to route meaning or compute" (rows with group = meaning, 1–10); block B header "Routing to an address that is given, or to content cells" (group = address, 11–19). Each row: left label = experiment (and ledger id in small grey); a horizontal axis spanning the min–max of that row's values with 10% padding, unit at the right end; an arrow glyph "→ better" or "← better" from the `better` column; filled accent circle = treatment_value; hollow grey circle = control_value; hollow grey square = control2_value; dashed vertical tick = reference_value (chance, ideal or ceiling; for row 4 draw two ticks 0.0022 and 0.0625 labelled with their arm). Label every marker with its value. Right margin: the `verdict` text in ≤ 8 words, coloured red for block A rows and green for block B rows, except row 13 (pair rows) and row 14 (Clifford store) in amber with "memorises / tests the hash table".
- **Row-specific notes:** row 3 has no treatment/control in the usual sense; draw a single bar from 0 to 54% labelled "routes flipped by identity hash", with small text "top-2 score gap median 0.45% < 4% bias swing". Row 6 is a count: draw 0 and 8 on a 0–8 axis. Row 9 shows ranges: draw two horizontal intervals (hopf-trans 0.675–0.775 accent; baseline 0.60–0.80 grey). Row 19 uses a log axis (1–100 s).
- **Caption:** "Every test of a fixed structure routing meaning (top) ties a random, permuted or hash control or lands at chance; every router given its address, or using content-derived cells, works (bottom). Values with DOC-CLAIM evidence come from project reports not re-run here. Source: ledger-routing §6."

### Figure 7 — Address versus meaning: what R4 routes

- **Purpose:** the reconciled architecture in one diagram.
- **Type:** block diagram with two lanes sharing a middle layer.
- **Elements, left to right:**
  1. Inputs (left column, three boxes): "token / prompt", "fact or object", "request from another harness".
  2. Key formation (second column): top box, accent outline, "LEARNED: model forms the key (unsolved — 'every address the model had to learn failed')"; bottom box, green outline, "GIVEN: parser, canonical form, exact ids ('every address that was given worked')".
  3. Address layer (centre, wide box, green): three stacked chips: "prime product A = ∏ p^c (gcd / divides / lcm: composition)", "κ = H(canon(x)) (identity: uor-addr BLAKE3)", "prime-zeta / pair-row codes (injective codes)". Footnote: "exact, data-independent, collision-bounded".
  4. Destinations (right column, four boxes): "experts (learned ternary gate, R4 v8)", "exact memory rows / object store", "engines and weights (Prism R4 policy, local /v1 API)", "κ-addressed objects over SpiralCore / Stitch".
  5. A separate upper band, red hatched, spanning above columns 2–4: "Fixed geometry as router of meaning (Hopf sectors, zeta windows, prime-zeta cells, 2I placement, octant hash): ties random controls". Draw a red ✕ on its arrow to "experts".
  6. A grey dashed box attached to the address layer: "Open: Hopf/S³ as quantizer-shaped address (gain–shape x = r·u), judge by distortion at a bit budget; kept-fibre test #2825 never run".
- **Arrows:** inputs → key formation → address layer → destinations. Arrow from "token / prompt" to "experts" drawn in accent with label "learned gate (standard MoE)". Arrows from "GIVEN" through the address layer to memory, engines and objects in green.
- **Caption:** "R4 as a router of addresses. Primes and κ-labels give exact names (primes also give composition); the learned model does language and must learn to form keys. Fixed geometry routing meaning has not beaten a random control. Sources: L-ROUTING §4, -13, -26, -30, -31, -33, -35."

