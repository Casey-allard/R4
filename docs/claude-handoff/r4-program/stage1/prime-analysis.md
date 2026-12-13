# Stage 1: prime-analysis (Casey-allard/Prime-Analysis)

Group: prime-analysis. Author: Stage 1 agent, 13 Dec 2026. Status: COMPLETE (Stage 1).

## 1. Scope and method

- Repo: `Casey-allard/Prime-Analysis`, default branch `master`, head `8a37b28` (2026-07-13), 31 commits 2026-07-02 → 2026-07-13. Working tree `/home/user/src/full/wt/Casey-allard__Prime-Analysis`. Citations: `Prime-Analysis@8a37b28 <path>`.
- Slice: every row of `stage0/docs-index.tsv` with repo = Casey-allard/Prime-Analysis (3,944 doc files: 3,239 md, 342 pdf, 363 tex) plus the code that produced the results (py under `formal-math-lean/`, `prime-number-theory/`, `geometric-routing-hopf/`, `golden-harmonics/`).
- Method:
  1. Scripted index `/home/user/scripts/prime-analysis/index.tsv` (path, first-commit date, bytes, kind, duplicate class, title, verdict-word count, extracted p/AUC/ΔAUC/PPL numbers).
  2. Duplicate classification by MD5 against AI-Research, prime-router, angular-routing, uor-framework, uor-addr checkouts (`other_hashes.tsv`): **2,273 of 3,944 docs are byte-identical copies of files in those repos** (1,145 of 1,153 under `routing-infrastructure/ai-router`, 874 of 903 under `prime-number-theory/ai-router`, 86 of 109 under `r4-prime-router-wasm`, all 51 MUDBench core docs). Those are owned by the AI-Research / prime-router / uor-framework groups; here they were classified, not re-read. 131 further docs are intra-repo duplicates; 1,540 are unique to this repo, 1,320 of them under `formal-math-lean/` (1,112 generated run reports in `output/`).
  3. Read in full: the 9 top-level briefings that state routing or pipeline results (all 31 were scanned by scripted claim extraction; the rest are overlapping NotebookLM study guides), both CSV tables, the 37 slide pages, the agent-world-models leader/worker handoff (Protocol, Chronicle, Hypothesis Tree, two HISTORY savestates), the routing READMEs and the unique router-research docs, the r4-prime-router-wasm README and `src/lib.rs`, the key unique published-manuscript texts (see §9), `topological rh.md`, the formal-math-lean summary / packet / audit reports and code headers. Sampled the 1,182 `formal-math-lean/output` reports (incl. `output/archive`) by family (see §9). PDFs: text-extracted where they state routing or prime results; personal/third-party PDFs listed, not read.
- Git history matters: the repo was assembled in July 2026 from local folders; first-commit dates (2026-07-02) are upload dates, not research dates. Research dates come from file contents (e.g. ψ program savestates dated 2026-02-22/23; formal-math-lean reports 2026-02-17 … ).
- Sampling: duplicates by hash; `formal-math-lean/output` (1,112 reports) by report family (top families: proof_step 187, k1_source 94, a3_offdiag 45, a3_channel 28, hx_bridge 27, k1_w* ~300) — read the freeze/audit/blocker reports in full, tallied every `gate=`/`Stability gate pass` line by script, read one exemplar per probe family; `formal-math-lean/external/riemann` (215 files, a vendored third-party RH manuscript set by J. Washburn) — README and roadmap only. Slides (37 pages) are image wrappers; the 5 "UOR-R4 Verified Routing" slides and "Mathematical Autopsy" slide 2 were viewed as images.
- Own verification: I re-checked one arithmetic claim (the Mersenne candidate exponent, §3 MECH-21) by direct trial division (`python3 -I`), and read the code behind three mechanisms (r4-prime-router-wasm `src/lib.rs`, `formal-math-lean/conjecture_r4_candidate.py`, `prime_geometry_loop.py`). Nothing else was run.

## 2. Narrative summary

Prime-Analysis is not a research workspace but an **archive assembled 2–13 July 2026** from local folders, Drive exports, ChatGPT/NotebookLM outputs and copies of the router repos. Its README calls it "the concluding elements of the R4 Prime Router studies" and gives the lineage angular-routing → AI-Research → prime-router (Python) → uor-r4 (Rust), plus F1 (Lean RH attempt with Alex Flom). 58 % of its docs are byte copies of AI-Research / prime-router / UOR-Framework / uor-addr files.

What is unique falls into five strata, oldest first:

1. **Numerology era (Nov 2023 – Jul 2025).** "Golden Harmonics" (φ, low-order spherical harmonics Y_lm as cosmological epochs; ChatGPT-4 transcripts, Jan 2024), twin-prime "proof" (Dec 2024), modular prime rattling / resonance-energy fields / Resonance Interference Index with ChatGPT as co-author (Jul 2025), the M-CPPV polar map (r = 1/gap, θ = 2πp/φ) with "Fibonacci dimensionality splits", and ML gap regressors. No controls beyond a random baseline. This is where spherical harmonics first enter the programme (`golden-harmonics/sh.py`, with θ assigned by hand).
2. **The Chebyshev-ψ spectral-phase programme (to 22–23 Feb 2026).** A leader/stateless-worker LLM workflow with a written protocol: ψ(x)−x on a uniform log grid, causal detrending, train-only standardisation, rFFT bandpass, Hilbert phase, forward prediction of a prime-window residual R. It is the most rigorous thing in the repo and it ends in **nulls**: peaks beat phase-randomised surrogates (p≈0.039) but do not align with zeta zeros better than density-matched random γ (p≈0.62); Hilbert-phase transport adds ΔAUC +0.0012 over AR(40) at h=25 (0.7601→0.7613), not significant under an autocorrelation-preserving circular-shift null, negative at h=100; τ and 125 "constants" are artefacts. The program closes with SHA1-fingerprint-locked substrate and the verdict "phase information marginal relative to AR structure".
3. **Lean RH bridge (16–25 Feb 2026).** An agent-run "O1–O5 / K1" formalisation chain plus numeric probes (≈1,100 reports). It ends honestly: "scaffold-clean but boundary-conditional… providers constructed from RH… not 100 % closed". The `.lean` files themselves are not in the repo. A side-line "R4 spinning-top" conjecture embedded primes in ℝ⁴ ≅ ℂ² via residues and tested spectral coupling to zeta zeros with IID-shuffle nulls — a null model the ψ programme had already learned to distrust.
4. **Routing papers and syntheses (Mar – May 2026).** NotebookLM briefings and Gemini-style "research reports" repackage AI-Research's Hopf Angular Routing results (ê = 2.957 K^0.572 vs permuted K^0.814; PTB/WT2 ≈8 % PPL cost; Hopf ≈ permuted after training) inside a metaphorical stack (W(3,3), 𝔽₁, Gödel CTCs, stress-energy tensors). The genuine thread here is the **retreat after the LM null**: from "Hopf sectors" to tangent-space/Riemannian-complex transport, the Iso-Symmetry closure metric σ, and finally the owner's own "Epistemic Limitations" slide (SPH circularity, proxy-to-LM disconnect, "zeta zero mirage").
5. **Prime router meets UOR (May – Jul 2026).** The Mersenne "Multiplicative Resonant Sieve" preprint (Zenodo 20009490) and the Rust/WASM `r4-prime-router-wasm`: every word gets the next prime p and a 512-dim vector sin(γ_k ln p); sentences are prime products; identities are uor-addr SHA-256 addresses; routing is a 16-window norm argmax. This is the direct ancestor of uor-r4's prime-zeta codebook (θ_k(p) = γ_k ln p mod 2π) and of the principle uor-r4 later wrote down: prime/UOR identity is **exact addressing**, not semantic geometry.

Role in the programme: Prime-Analysis is where the number-theory hope that prime structure would *carry meaning or predictive signal* was tested and failed, and where what survived was reduced to *addressing*: primes as collision-free identities (UOR/uor-addr), zeta-zero phases as fixed, data-independent angles. Every downstream use of primes in R4 should be read through that reduction.

## 3. Mechanism entries

Path prefix `PA` = `Prime-Analysis@8a37b28`. `R/` = `research/`, `TM/` = `research/theoretical-mathematics/`, `FML/` = `TM/formal-math-lean/`, `AWM/` = `research/ai-benchmarking/agent-world-models/workerrepo/`. Numbers marked DOC-CLAIM come from prose (many from NotebookLM syntheses that cite their own numbered sources, not run files); the run JSONs named in the handoff (`project_handoff_state.json`, `A4_CANONICAL_CACHE…npz`, `ARTIFACT_INDEX.csv`) are **not in the repo**.

### A. The Chebyshev-ψ spectral-phase programme (number-theory core)

### MECH-prime-analysis-01: Canonical ψ residual log-grid pipeline ("fingerprint-locked substrate")
- Aliases / version names: A4 canonical pipeline; "Locked" pipeline; `A4_CANONICAL_CACHE_L131072_x1e5_9e6_W2000_bp002_001_D001_seed12345.npz`.
- What it is: f(x)=ψ(x)−x (ψ incl. prime powers, primes ≤ 10⁷, grid step 100) → t=log x, linear interpolation onto a uniform t-grid of L=131,072 over [min t, max t] → keep x∈[10⁵, 9·10⁶] (N_kept = 36,592, dt = 1.2297217e−4, train_end = 25,614) → causal detrend u_i = u_raw,i − mean(u_raw,[i−W+1..i]), W=2000 (past-only incl. current) → z-score with TRAIN-only μ,σ (first 70 %) → bandpass by rFFT/irFFT with a non-negative-frequency mask, 0.002–0.01 cycles/sample → analytic signal `scipy.signal.hilbert(u_bp)`, θ_mod = arg mod 2π. Frequencies map to γ = 2πf/dt. Integrity: SHA1 of x_kept, u_bp, θ_mod, R must equal c455fede…, b16b32cb…, 8b33c57d…, 5753ee7d…; on mismatch the worker must stop and emit no metric.
- Problem it targets: reproducibility across stateless LLM workers. "Several seemingly equivalent signal-processing choices (FFT masking conventions, Hilbert implementations) produce *different* `theta_mod`" (`AWM/savestate/HISTORY_2026-02-22_A4_cache_and_fingerprint_lock.md`).
- Where: docs `AWM/savestate/HISTORY_2026-02-22_A4_cache_and_fingerprint_lock.md`; `R/Implementation Specification_ Standardized Prime-Residual Spectral Research Pipeline.md` §2–4; `AWM/Protocol.md` §1–3, §6. No pipeline code in repo.
- Evidence: parameters and hashes DOC-CLAIM (consistent across 4 docs); no cache or code to re-verify.
- Baseline / control used: n/a (substrate).
- Status: live at handoff (23 Feb 2026); programme then dormant.
- Dates: locked 2026-02-22/23 (UTC 2026-02-23 01:25Z); archived to repo 2026-07-02.
- Why kept: "The big practical win: we nailed down the exact implementation needed to reproduce `theta_mod`."
- Depends on / feeds: MECH-02…09; methodology ancestor of MECH-11 and of uor-r4's sealed receipts / hash discipline (inferred).
- What went wrong: the locked bandpass [0.002, 0.01] was itself chosen during exploratory work; the protocol forbids tuning on TEST but the band predates the protocol (inferred; no record of how it was picked). Linear interpolation of a step-like ψ onto a log grid at x≈10⁵ with step 100 oversamples (inferred, minor).
- Open questions: where are `project_handoff_state.json` and the cache? (Casey: Drive?)

### MECH-prime-analysis-02: Prime-window residual target R and "de-stickied" targets
- What it is: R_i = (P_i − E_i)/√E_i, P_i = #primes in [x_i, x_i e^Δ), E_i = x_i(e^Δ−1)/log x_i, Δ = 0.01. Primary label y_i = 1(R_i > median(R_train)); preferred secondary y_i = sign(R_{i+h} − R_i); rare-event y = 1(R_{i+h} in TRAIN top decile).
- Problem it targets: "label stickiness" — consecutive windows overlap heavily (Δ=0.01 vs dt≈1.2e−4 ⇒ ~81 grid steps per window), so R is strongly autocorrelated and any persistent feature looks predictive.
- Where: `AWM/Protocol.md` §4; `AWM/PROJECT_HANDOFF.md` "Recommended next step"; spec §5.
- Evidence: DOC-CLAIM. The de-stickied target was mandated *after* the A-series results; no result on it is recorded except "Innovation-sign" rows in the CSV (ΔAUC +0.0016, AUC ≈0.598).
- Baseline / control used: persistence, AR(1), lagged-R logistic required (Protocol §5).
- Status: live (recommended, essentially untested).
- What went wrong: early phase "wins" (AUC 0.79–0.85) were measured on the sticky target before AR baselines were mandatory (inferred from the CSV's "Phase-only … Δ 0.2952" rows whose baseline is 0.5).

### MECH-prime-analysis-03: Hilbert-phase / phase-modulated Cox-process predictor
- Aliases: Phase-only logistic; Fourier logistic (K=3 harmonics of θ); 12-bin phase; "Hilbert robust"; MLE phase shift q*≈+30 samples.
- What it is: prime intensity λ(x) = (1/log x)(1+α g(θ(x))) with θ the Hilbert phase; operationally logistic regression of y on (cos kθ, sin kθ)_{k≤3}, optionally lagged by q samples.
- Problem: forward-predict where primes are denser than PNT expects.
- Where: CSV `R/Prime Phase Spectral Analysis and Prediction Metrics - Table 1.csv`; `R/The Harmonic Pulse of Primes_….md` (Takeaway 2); `R/Prime Phase _ Chebyshev Psi Spectral Program_ Research Synthesis and Briefing.md`.
- Evidence (DOC-CLAIM): phase-only AUC 0.7435–0.7952; Fourier K=3 0.85; "AUC scores peaking at 0.85 (W=1000, Δ=0.01)"; REAL q=30 phase-only AUC 0.8155 (h=100), 0.7164 (h=25). Against chance (0.5), not AR.
- Baseline / control: chance; later AR(40)/AR(80) (see MECH-06/07).
- Status: superseded by MECH-06/07 framing (phase as an auxiliary to AR). Protocol §9.4 required a Cox-null simulation; no result recorded.
- Why dropped: "the 'Hilbert-Phase' signal remains marginal relative to existing autoregressive structures" (Synthesis §6).
- What went wrong: large AUCs came from label persistence and a smooth phase variable tracking a smooth target; once AR terms entered, lift collapsed to ~10⁻³ (stated). The q*=+30 "optimal shift" was an MLE-fitted lead (inferred: a tuned hyperparameter, i.e. a degree of freedom, not a constant).

### MECH-prime-analysis-04: Zeta-zero alignment test of residual spectral peaks
- Aliases: "Zeta-uniqueness"; `gamma_permutation_control.json`; peaks_u / peaks_w.
- What it is: extract spectral peaks of f(t)=ψ(eᵗ)−eᵗ on the log grid, convert to γ̂ = 2πf/dt, score spacing-normalised nearest-zero distance nd_mean against the true γ (Odlyzko table); compare with (a) phase-randomised surrogates of the signal (same |FFT|), (b) uniform random γ sets of matched density in the same range.
- Problem: is the residual's spectrum specifically the zeta spectrum (Hilbert–Pólya direction)?
- Where: `AWM/PROJECT_HANDOFF.md` ("Latest key diagnosis"); Synthesis §2; `R/Prime Phase and Chebyshev Psi Spectral Research_ Comprehensive Briefing.md` (peak table).
- Evidence (DOC-CLAIM): nd_mean ≈ 0.281; REAL beats phase-randomised surrogates p ≈ 0.039; REAL **not better than uniform random γ, p ≈ 0.62**. Example peaks: 14.033 vs γ₁ = 14.134, 21.050 vs 21.022, 24.948 vs 25.010.
- Baseline / control: the two nulls above (good design).
- Status: **NULL — closed.** Owner's slide "The Zeta Zero Mirage" (`images/UOR-R4_Verified_Routing_-_Slide_5.jpg`, rendered from `R/slides/u-o-r-r4-verified-routing.md`).
- What went wrong: nothing methodologically; the hypothesis failed. Inferred reading: with zeros of density (1/2π)log(γ/2π), any peak list in [10, 300] lands within a fraction of a mean spacing of *some* zero; nearest-zero distance cannot discriminate. The explicit formula already guarantees the residual's spectrum *is* the zeros, so the test was confounded by resolution: what it can detect is resolution, not uniqueness. The right next test, stated in the docs, is spacing statistics (GUE vs Poisson) — never run.
- Feeds: uor-r4 README for `projects/prime-analysis` (cites the p≈0.62 row and warns the codebook "should not be sold as" a zeta link).

### MECH-prime-analysis-05: Γ≈300 truncated-zero reconstruction ("Real vs Zero" convergence)
- What it is: reconstruct the phase signal from the explicit formula truncated at the first Γ zeros and compare its predictive phase with the REAL signal's.
- Evidence (DOC-CLAIM): "Geometry restored at Γ ≈ 300"; "Earlier claims of 'Zero-based' prediction superiority were eliminated under proper MLE; Real and Zero data converge under sufficient Γ (~300)"; H0.2 "Low-gamma truncation" rejected.
- Status: closed. Inferred: this is a consistency check of the explicit formula, not a discovery; useful only as a sanity gate.

### MECH-prime-analysis-06: Phase transport feature T(i) vs AR(p), with circular-shift null
- What it is: T(i) = wrap_to_π(θ_{i+h} − θ_i)/2π added to a logistic AR(p) on R; significance by an autocorrelation-preserving circular shift of the feature (n=200) instead of IID shuffling.
- Where: `AWM/savestate/HISTORY_2026-02-22_A4_transport_AR_conclusion_and_leadership_handoff.md`.
- Evidence (DOC-CLAIM, session log): h=25, AR(3): ΔAUC ≈ +0.0012, weak vs IID shuffle, n.s. vs circular shift; robust sign across p∈{3,5,10,20,40} at h=25; h=100 consistently negative; **AR(40): AUC_AR ≈ 0.7601, AUC_FULL ≈ 0.7613, ΔAUC ≈ +0.00118, "statistically indistinguishable from null" (circular shift, n=200)**; gated low-|R| variant degraded.
- Baseline / control: AR(3…40); IID and circular-shift nulls.
- Status: **NULL — deprioritised** ("Transport is likely a weak secondary signal, not a structural phase-lock phenomenon").
- Why dropped: quote above; spec: "All p-value calculations must utilize autocorrelation-preserving circular-shift nulls rather than IID shuffles."
- What went wrong: the IID-shuffle null had made the effect look "weakly significant" — the lesson the programme records and that MECH-17 (written a week earlier) did not apply.

### MECH-prime-analysis-07: Mean-reversion (MR) model with phase interactions; stratified lift
- What it is: regress/classify dR on R_i (mean reversion) plus θ-harmonic interactions; variants: two-curve sign(R) gating (A4.07), ω=Δθ features, rotation scans of phase bins (A4.06b), rotor (θ_s, θ_f, φ) features (A5), MAD gate.
- Evidence (DOC-CLAIM, CSV): A4.02 h=100: AR+phase 0.8817 vs MR 0.8785 vs AR 0.8783 (**ΔAUC +0.0034**; phase-only 0.7726); A4.09 h=25 0.7130 vs 0.7118 (+0.0012); h=50 stratified: low-|R| 0.7669 vs AR(80) 0.7118 (+0.055), high-|R| 0.9195 vs 0.9081 (+0.0115); A5 rotor h=50 0.8844 vs AR40 0.8309 (+0.0536); A4.06b q-shift rotation 0.7820 VAL peaks "mostly vanished" on TEST; A4.07 two-curve 0.5201 vs 0.5210; volatility target: AR40+phase 0.4578 vs AR40 0.5199 (worse).
- Status: closed as "niche auxiliary".
- What went wrong: (stated) rotation-scan wins overfit ("geometry compensation"); "Rotating phase features doesn't change the linear subspace when using full sin/cos harmonics" — i.e. some sweeps searched a space that was invariant by construction. The A5 rotor +0.054 at h=50 is the largest lift on record and was never re-tested under the circular-shift null (open).

### MECH-prime-analysis-08: Commensurability-constant search (τ = 2π, 125)
- What it is: test whether the instantaneous rotation rate concentrates near rational multiples of τ or 125 samples, vs shuffle nulls.
- Evidence: "No support yet for τ or 125 as privileged commensurability constants" (HISTORY cache-lock §6); spec "classified as artifacts of previous pipeline drifts".
- Status: **falsified**; recorded in the checklist "Mathematical Numerology: Rejected".

### MECH-prime-analysis-09: Stable log-frequency mode and non-Markovian phase dynamics
- What it is: a spectral peak at ≈0.007996 cycles/sample persisting for grid N = 32,768 … 131,072; harmonic regression of phase acceleration α(θ) up to K=8; test of forward simulation in (θ) and (θ, ω).
- Evidence (DOC-CLAIM): mode stable; "θ dynamics are not forward-simulatable in 1D or 2D (θ, ω) phase space".
- Status: open frontier ("multi-band phase state models"), never pursued.
- Inferred: 0.008 cycles/sample on this grid is γ = 2π·0.008/1.23e−4 ≈ 409, i.e. inside the zero range, not a new constant; with a bandpass of [0.002, 0.01] a dominant peak near its upper edge is partly a filter artefact (inferred; untested).

### MECH-prime-analysis-10: Smooth arithmetic potential U(n) and residue harmonic operator basis
- What it is: H1 "primes are extrema of a smooth potential U(n)"; H1b U(θ₀, P) with transport-corrected phase θ₀ and arithmetic "pressure" P; H1c adds a winding phase ψ(n)=2π frac(W(n)); H2 a sparse harmonic operator basis on residue manifolds mod 2310 → 30030.
- Where: `AWM/leader/HYPOTHESIS_TREE.md`; `AWM/leader/PROJECT_CHRONICLE.md`.
- Evidence: statuses only (H1a rejected; H1b "supported (stable enrichment)"; H1c live; H2 "supported as representation; predictive sufficiency still under test"; H3 torus/helix deprioritised). The A2/A3/A3_99 JSON artefacts are not in the repo. DOC-CLAIM.
- Status: abandoned with the programme. Inferred: residue-class structure mod primorials is the sieve (wheel) itself; "enrichment near minima" of a field built from residues is expected and needs a wheel-matched null (the Synthesis lists "H0.1 Wheel Dominance: rejected", contradicting the Chronicle's "residue-context matters" — see §7/§5).

### MECH-prime-analysis-11: Leader / stateless-worker research protocol
- What it is: one "leader" chat holds trajectory state (chronicle, hypothesis tree, savestate HISTORY files); "workers" get full pipeline steps each prompt, seed 12345, print one JSON, verify fingerprints. Acceptance for a real effect: beats persistence, survives leakage audit, stable across N∈{10⁶, 3·10⁶, 10⁷}, robust to noise, not reproduced by a Cox null.
- Where: `AWM/Protocol.md` §10–11; `AWM/leader/PROJECT_CHRONICLE.md` "Important meta-lesson".
- Evidence: the programme's own conduct (VERIFIED-LOG in the sense that the savestates exist).
- Status: superseded by uor-r4's harness (tasks, receipts, mistakes ledger) — same ideas, scaled (inferred lineage).
- Why kept (quote): "Without this, new sessions regress to safe anchors (ψ-spectrum, basic phase extraction) and burn hours."
- What went wrong: criteria 3–5 (cross-N, noise, Cox null) were never reported as run for any claim; only criterion 1 was systematically applied.

### MECH-prime-analysis-12: Prime-square neighbourhood "flip"
- What it is: hypothesis that local prime-density metrics reverse near p² (interval [p², (p+6)²] also appears in `TM/geometric-routing-hopf/analysis*.py`).
- Evidence: "falsified… Benjamini-Hochberg… q-value of 0.23" (`R/The Harmonic Pulse of Primes_….md` Takeaway 4). DOC-CLAIM.
- Status: falsified. Note the same "square-local wobble" channel survives inside MECH-17's code (`square_local_wobble`, Gaussian gate on distance to ⌊√n⌋²).

### B. Pre-2026 prime geometry and numerology

### MECH-prime-analysis-13: M-CPPV polar gap map and "Fibonacci dimensionality split"
- What it is: point for prime p at r = 1/(p − p_prev), θ = 2πp/φ mod 2π; claimed base/dimension switches at Fibonacci primes (p=2: 1D/base 2; 3: 2D/base 3; 5: 3D/base 6; 13: 4D/base 12) that "force the 2D map to fold into 3D and 4D".
- Where: `R/Technical Specification_ Multi-Dimensional Complex Polar Prime Visualization M-CPPV Framework.md`, `R/Reference Sheet_…M-CPPV.md`; CSV `R/Prime Number Mathematical and Statistical Analysis Data - Table 1.csv` (per-prime "dimensionality (inferred)").
- Evidence: gap stats mean ≈ 5.96, median 6, sd ≈ 3.55 (on an unstated range). DOC-CLAIM.
- Status: abandoned as science; persists as the *rhetoric* of the routing briefings ("Dimensional Pivot" → 4D Hopf).
- What went wrong (inferred): θ = 2πp/φ is an irrational rotation of p, so it is equidistributed for any increasing integer sequence; r = 1/gap takes only the values 1/2, 1/4, 1/6… The picture contains the gap histogram and nothing else. The "dimension" column of the CSV is NotebookLM inference over sources. Its one durable descendant is the **4D** framing (ℝ⁴ ≅ ℂ²) that MECH-17 and the HAR router adopt.

### MECH-prime-analysis-14: ML prime-gap regressors and distribution fits
- Evidence (DOC-CLAIM, `R/Research Methodology_ Ensemble Learning….md`, `R/Analysis of Prime Number Distribution in the Complex Polar Plane.md`): decision tree MSE ≈ 16.99, random forest 16.01, GBM 11.35 (tuned); adding residue features mod 2,3,5,7 → 16.41, zeta-zero features → 16.4–16.46, divisor counts of p−1 → 17.43, consecutive non-primes → 21.14; SVM 95.52 % "constellation" accuracy; KS: Poisson 0.164, geometric 0.305 (p≈0).
- Baseline: none stated (no naive "predict mean gap" or log p baseline; inferred variance of gaps ≈ 12.6 at that range, so MSE 11.35 is a small gain over predicting the mean).
- Status: abandoned. What went wrong: no baseline; SVM accuracy on an imbalanced label without a majority-class reference (inferred).

### MECH-prime-analysis-15: Modular prime rattling, resonance energy fields, RII (2025)
- What it is: integers placed in a 2D modular matrix; local "entropy" of prime scarcity; biased random walkers ("rattling agents") follow entropy gradients and φ-aligned harmonic nodes; resonance energy over residue interactions; Resonance Interference Index from its discrete curvature; spacing statistics compared with zeta zeros / GUE.
- Where: `TM/prime-number-theory/Structured_Rattling…pdf` (9 Jul 2025, "Casey Allard, ChatGPT (co-author)"), `…Unified_Modular_Harmonic_Theory_FINAL.pdf`, `TM/geometric-routing-hopf/Unified_Modular_Harmonic_Theory*.tex`, `R/published-manuscripts/Download README.md`, `R/published-manuscripts/research-history-exports/…refocused_prime_rh_paper.md` ("Towards a Proof of the Riemann Hypothesis via Modular Prime Rattling", 2025).
- Evidence: "predictive uplift over random baseline", "remarkable alignment" with GUE — DOC-CLAIM, no numbers with nulls in the texts read.
- Status: abandoned; ancestor of MECH-10 (energy field / minima) and of the "prime router" name.
- What went wrong (inferred): residue-built fields encode the sieve, so minima align with primes by construction; the random baseline is the wrong null (wheel-matched null needed).

### MECH-prime-analysis-16: Golden Harmonics (φ + spherical harmonics), 2023–24
- What it is: a cosmology of epochs governed by Y_lm, l = 0…5, φ-scaled Higgs potential, pole swaps; `TM/golden-harmonics/sh.py` evaluates `Ylm(l=fib_prime, m, θ, φ)` with "θ = π/4 if isprime(n) else π/2 # Example assignment", φ = π/n.
- Where: `TM/golden-harmonics/*` (PDF creation dates 19 Nov 2023 – 22 Jan 2024; "According to CHATGPT4"), `R/published-manuscripts/authored-papers/golden_harmonics_summary.tex`.
- Evidence: none quantitative. Status: abandoned (speculative).
- Relevance: earliest appearance of spherical harmonics in the programme; there is no data structure here, only an assignment of angles by primality (inferred). The later Hopf/SH data structure (uor-r4) shares the vocabulary, not the mathematics.

### MECH-prime-analysis-17: "R4 spinning-top" conjecture — residue embedding in ℝ⁴ and zeta spectral coupling
- What it is (VERIFIED-CODE, `FML/conjecture_r4_candidate.py`, `FML/prime_geometry_loop.py:115-124`): embed n ↦ n^ρ·(c₁, c₂) ∈ ℂ² ≅ ℝ⁴, c_j = mean over a split of moduli (default 5,7,11,13,19) of e^{2πi n/m}; ρ = 1.1. Along consecutive primes: φ₁ = arg c₁, φ₂ = arg c₂, precession = ½(Δφ₁+Δφ₂), nutation = ½(Δφ₁−Δφ₂), wobble = Δnutation, radial drift/curvature, square-local wobble, phase–radius coupling. Each series gets a "zeta spectral score" (power at zero frequencies in a band) and a permutation p-value.
- Problem: show "stable non-random spectral coupling to zeta-zero frequencies across growing N" in a "zeta-optimized R4 prime embedding".
- Evidence: `FML/output/conjecture_r4_candidate.md` (16 Feb 2026): many p = 0.111 = 1/9 (8 permutations), z clipped at 25; "Stability gate pass: True"; wheel-base variants `conjecture_wheelbase_*` fail (e.g. strict-210: gate False, good-p fraction 0.333). Tally over all reports: 9 "Stability gate pass: True", 9 False; 284 `gate=True` vs 130 `gate=False` lines in probe reports.
- Baseline / control used: `zeta_permutation_control` = **IID shuffle of the series** (`prime_geometry_loop.py:317-338`), `--zeta-perm-trials 20` default (8–10 in the logged runs).
- Status: abandoned (absorbed as the "spinning-top frontier" label inside the Lean chain, MECH-18).
- What went wrong (inferred, from code): (i) c_j depends only on n mod m, so the series are deterministic functions of residues of consecutive primes — periodic structure from the wheel, not ζ; (ii) an IID-shuffle null destroys all autocorrelation, so any smooth/periodic series "beats" it (hence z = 25 saturation); (iii) with ≤ 10 permutations the minimum p is ~0.1, so "good-p ≤ 0.2" is reachable by chance at a high rate across 8 channels × 6 N. This is the exact failure the ψ programme corrected a week later (MECH-06).
- Glossary note: here **R4 means ℝ⁴ = ℂ²**, the 4-real-dimensional embedding — the earliest dated use of "R4" in this repo in a mathematical sense (16 Feb 2026).

### MECH-prime-analysis-18: Lean RH bridge chain (O1–O5, K1 source provider) and numeric constant packs
- Aliases: PrimeRiemannBridge*.lean; "spinning-top frontier"; `R6DualBandTailRepresentationCandidateShape`; K1 W16–W73; A1–A4, HX, O3, lemma_c/d/e families.
- What it is: an implication chain from project "closure predicates" (numerically fitted envelope bounds on E(x)/√x against a reference process H_W^{(M_ref)} built over wheels 30, 210, 2310, 30030; tail majorants; uplift theorems) to an endpoint criterion `VonKochPrimeErrorCriterion` and then to an abstract RH statement *under an explicit equivalence input*; the open node is a concrete non-circular term for `K1SourceNonCircularProvider.theorem_term`.
- Where: `FML/formal/lean/README.md`; `FML/output/final_rh_proof_attempt_2026-02-17.md`; `FML/output/full_repo_closure_audit_2026-02-25_postw73_recheck.md`; `FML/output/k1_w37_remaining_blocker_math_status_2026-02-24.md`; `FML/output/a1_reference_residual_note.md`; 185 `.py` probes. **No `.lean` file is in the repo** (`find -name '*.lean'` = 0; only `.lake/packages` READMEs), so the "compiles with zero axioms" claim cannot be checked here.
- Evidence (DOC-CLAIM, reports): "Project status: strong formal proof attempt framework complete. RH status: not fully proved" (17 Feb); "Active Lean build is passing… no `sorry`… scaffold-clean but still boundary-conditional… Several provider constructions exist from RH (`…of_rh`, `False.elim`-style)… Not 100 % closed" (25 Feb). Numeric: required β > ½ + η = 0.51 for η = 0.01; β observations n = 2,455, q05 0.52, median 0.62; 94/112 probe files all β > 0.51; finite-head residual tail ratio 0.2788 at N = 256 zeros vs 0.0728 at N = 8,192 (M = 100,000 zeros, x ∈ [10⁷, 10²⁴]) ⇒ "exact finite-256 closure is not supported". A1 reference fit: C₀(x) ≈ C (log x)^α, α ≈ 0.4.
- Baseline / control: none in the statistical sense; the controls are kernel checks.
- Status: abandoned at the boundary (Feb 2026); later continued in F1 / riemann-lean (other groups).
- Why stopped (quote): "The remaining gap is not a scripting or pipeline issue; it is the unresolved deep mathematics needed for a full RH proof."
- What went wrong (inferred): the chain was built backward from RH-equivalent endpoints, so every provider that could be instantiated was instantiated from RH; numerical "constants" fitted on x ≤ 5·10⁶ (or 10⁷–5·10⁷) were treated as theorem inputs ("freeze one canonical (a_ref, b_ref)…" note). An exponent bound β > 0.51 for the ψ error is itself RH-strength-adjacent (any β < 1 uniform is a zero-free-strip statement), so the "single remaining blocker" is the problem itself.
- Feeds: `uor-r4/projects/riemann-lean` (byte-identical 185 py, per uor-r4's own measurement).

### MECH-prime-analysis-19: Explicit-formula reconstruction probe
- What it is: ψ(x) − x ≈ −Σ_{|γ|≤T} x^ρ/ρ − log 2π − ½log(1−x⁻²), with 64/128/256 zeros.
- Evidence (`FML/output/explicit_formula_probe*.md`, 16–18 Feb 2026): RMSE 23.30 / 17.13 / 15.00 (MAE 17.83 / 12.97 / 11.03), corr = 1.000, std(residual/√x) 0.093 / 0.078 / 0.062. Correlations of the residual with "invariants" (wobble, entropy) swing in sign between runs (e.g. ent +0.899 in one, +0.069 in another).
- Status: sanity check (classical); the residual–invariant correlations are unstable and were not pursued (inferred).

### MECH-prime-analysis-20: "Topological proof of RH under invariant tangent regularization"
- What it is: defines phase field Φ = arg ξ, "torque" τ = ∂Φ/∂σ, uses ξ(s) = ξ(1−s) and reflection to get τ(σ+it) = τ(1−σ+it), and argues an off-line zero pair induces non-zero torque contradicting a regularised pole phase θ_pole = π/2.
- Where: `R/topological rh.md` (author "L. Charles Allard"; last commit "Update author name in topological rh.md").
- Evidence: none; DOC-CLAIM.
- Status: unrefereed claim. Inferred assessment: the reflection identity holds for every s and is satisfied equally by symmetric off-line pairs (1−σ₀+it₀, σ₀+it₀), so no contradiction follows; the "regularisation" of the pole is a change of variables with no bearing on zeros. The owner's own slide ("Geometry without a theorem is just expensive fanfiction", `images/Mathematical_Autopsy_-_Slide_2.jpg`) is the correct verdict. Not to be cited as a result.

### MECH-prime-analysis-21: Multiplicative Resonant Sieve (MRS) Mersenne candidate M_182,589,953
- What it is: heuristic filter for Mersenne exponents: an iterated parity-reduction operator T(n) whose orbits on known record exponents end at 3 ("3-Attractor"), exclusion of p ≡ 0 mod q for q ∈ {3, 7, 31, 127, …} ("sub-field multiplicative order constraints"), and "spectral alignment" z(p) = p·e^{i(φ⁸)p} against γ₁; applied to 1.4·10⁸ < p < 2·10⁸ it isolates p = 182,589,953 (54,961,811 digits), claimed to pass trial division to 2⁶⁴ and BPSW on the exponent.
- Where: `TM/prime-number-theory/Prime Candidate Preprint (m182589953).pdf` (page 2 rendered); Zenodo 10.5281/zenodo.20009490 (2026-05-03, per `stage0/sources.md`).
- Evidence: **VERIFIED-CODE (this audit): 182,589,953 = 7 × 26,084,279.** The exponent is composite, so 2⁷−1 = 127 divides M_p; M_p is composite. The candidate also violates the paper's own constraint "p ≢ 0 (mod q)" for q = 7, and the claims "BPSW confirms the exponent is a strong probable prime" and "resists all divisors up to 2⁶⁴" are false.
- Status: **falsified by arithmetic.** A public preprint (88 views / 70 downloads per sources.md) carries it.
- What went wrong: no executable check accompanies the claim; the numbers in the PDF are images (formulas typeset as pictures), consistent with an LLM-drafted document that was not run (inferred). The QIMC framing ("In the event of a non-zero residue…") pre-commits to reinterpretation rather than falsification.
- Open: Casey should withdraw or version the Zenodo record (see §10).

### MECH-prime-analysis-22: Mersenne "K = (M_p + Q)/2" search script
- What it is (VERIFIED-CODE, `TM/prime-number-theory/scripts/primes.py`): for P = 2^82,589,933 − 1 (a known Mersenne prime, M51) and primes Q just above 2²⁰, test `sympy.isprime((P+Q)//2)` for up to 10⁶ Q.
- Status: abandoned / infeasible (each test is on a ~24.9-million-digit integer; sympy's BPSW at that size is days–weeks per candidate, inferred). No output recorded.

### MECH-prime-analysis-23: Ad-hoc digit/π/mod-9 and twin-prime scripts
- What it is: `TM/geometric-routing-hopf/analysis*.py` (20 scripts): digit sums of primes mod 9 vs positions of a digit in π, FFT/cross-correlation; intervals [p², (p+6)²]; `TM/prime-number-theory/attempts/attempt-53…55.py` segmented sieves; `Proof of Twin Prime Conjecture.pdf` (Dec 2024, abstract empty).
- Status: abandoned; no controls. Listed for completeness (the "where everything went wrong" baseline of the programme: pattern search without nulls).

### C. Routing infrastructure: from prime structure to addressing

### MECH-prime-analysis-24: Hopf Angular Routing (HAR) sector map (as documented here)
- Aliases: `phase4d_hopf_transport`; "winning algorithm"; Angular Manifold Routing (AMR); Hopf-base sector discretization.
- What it is: L2-normalise x; take (a,b,c,d) = (x₃, x₆₅, x₂, x₂₁) ("canonical indices… selected via proxy optimization"); ρ₁ = √(a²+b²), ρ₂ = √(c²+d²), χ_u = ρ₂²/(ρ₁²+ρ₂²), δ = atan2(b,a) − atan2(d,c) (base longitude), α = ½(atan2(b,a)+atan2(d,c)) (fibre phase); χ = arcsin(ρ₂/√(ρ₁²+ρ₂²)); transported phase α_t = α + ½λ cos(2χ) δ, λ = 1; bins (k_χ, k_δ, k_α) with k_χ k_δ k_α ≤ K; sector = b_χ·k_δk_α + b_δ·k_α + b_{α_t}. Note (χ, δ) are coordinates on the base S² and α on the S¹ fibre of S³ → S².
- Where: originals in AI-Research (`ai-router/router-research/docs/research/ANGULAR_MANIFOLD_ROUTING_PAPER.md`, INC-0144/0147/0165/0168/0171/0173). Here: 1,145 byte copies under `R/routing-infrastructure/ai-router/` and 874 under `TM/prime-number-theory/ai-router/`, plus restatements in `R/Sublinear Routing in Transformer Architectures_….md`, `R/The R4 Prime Router_….md`, `R/The Mathematical Architecture of the R4 Prime Router_….md`, `TM/geometric-routing-hopf/Prime R4 Router Research Report.md` §4, §8, and 13 paper PDFs in `R/published-manuscripts/research-history-exports/`.
- Evidence (DOC-CLAIM here; the AI-Research group should mark VERIFIED-LOG): footprint ê = 2.957 K^0.572 (K = 25–400), K^0.657 (25–5000), permuted control K^0.814, dense K^1; 2.6–2.8× at K = 5000; Hopf vs 100D adaptive K-means rel_diff 31.2 % (INC-0144); norm invariance Δα < 0.015 L1–L4 (INC-0168); 2-layer LM, 64 experts, 4,000 steps: PTB val PPL baseline 152.26 / Hopf 164.54 / permuted 164.41; WT2 105.85 / 114.45 / 114.48; eff_b 43.19, 45.96, 45.81 / 35.37, 40.94, 42.28 (of 64).
- Baseline / control: learned top-1 gate; permuted fixed routing (same map, sector labels permuted); column-permuted embeddings (proxy).
- Status: superseded. In LM training **Hopf ≈ permuted** (null). Survey lead (UNVERIFIED here): uor-r4 later found the learned baseline gate was effectively untrained, so even the "8 % cost vs learned gating" headline is unsupported.
- Why dropped (quote, `research-history-exports/file_0000000083a0722f…-main.pdf`): "after end-to-end training, Hopf routing is not measurably better than a randomly permuted fixed routing map. The supported claim is therefore narrow."
- What went wrong: the proxy "footprint" (sectors touched) measures concentration of a fixed partition on anisotropic data — any fixed partition aligned with high-variance coordinates concentrates; the meaningful comparison is to a *matched random partition with the same marginal occupancy*, and in a trainable model downstream weights co-adapt to any fixed partition (stated: "expert weight matrices… co-adapt to whatever fixed routing scheme is enforced", `TM/geometric-routing-hopf/Geometric Routing, Hopf, and Hex Hashing.pdf`). Index choice (3, 65, 2, 21) was tuned on the proxy (stated) — selection on the evaluation set (inferred).
- Contradiction: `Geometric Routing, Hopf, and Hex Hashing.pdf` reports PTB "97.20 / 104.98 / 105.02"; no AI-Research md contains 97.20 or 104.98 (grep); the 152.26/164.54/164.41 row (INC-0171) is the sourced one.

### MECH-prime-analysis-25: Raw fibre phase and Levi-Civita transport term (mechanism isolation)
- What it is: ablation of the HAR coordinates: (χ, δ) only vs + raw α vs + α_t.
- Evidence (DOC-CLAIM here, INC-0147 in AI-Research): routing Gini 46.0 % → 66.7 % with raw α (+20.7 pp) → 68.7 % with transport (+2 pp); "Phase transport amplifies the hardware advantage by 1.5–2.4×" (INC-0165 restatement).
- Status: transport term inert in the LM setting (survey lead: AI-Research INC-0147 "Levi-Civita term inert"); live only as rhetoric ("stabilizing mechanism", "prevents geometric collapse") in the briefings.
- What went wrong (inferred): α_t − α = ½λ cos 2χ · δ is a deterministic shear of (α, δ); binning α_t vs α changes which points share a bin but adds no information — a +2 pp Gini change is within what any reparametrisation of bin boundaries gives. "Levi-Civita" names a connection, but no connection is computed (no path, no holonomy).

### MECH-prime-analysis-26: Hardware proxy for routing cost (LRU-16 misses, effective cost)
- Evidence (DOC-CLAIM, INC-0165 restated): 3.0–4.9× lower effective cost, 2.5–2.9× fewer LRU-16 misses vs dense, "80 experimental runs", targets Apple M1 and Banana Pi BPI-R4.
- Status: proxy only; no on-device measurement in this repo. The "Hardware Performance Evaluation" table in `Prime R4 Router Research Report.md` §7 (PT-X1000/2000/3000, "M1 Proxy 1,280 Gbps", "1 Tbps") has no source artefact and is physically implausible for an M1 (inferred); it should be treated as fabricated by the report generator, together with §8 "Enterprise implications" (3× compute, near-zero 1 PB egress, GPT-3 compression).

### MECH-prime-analysis-27: Prime-aligned Hex-Hive (6k±1) addressing and "thermodynamic stability shelf"
- What it is: assign node/MAC addresses only to primes p > 3, split into residue bands p ≡ ±1 (mod 6) ("orthogonal channels"); "Theorem: Deterministic Collision Avoidance" (two coordinates in the same class differ by a multiple of 6, hence "structurally orthogonal"); stability measured by projecting the windowed PNT error ψ(x)−x onto a design matrix of zeta-zero oscillations (QR), taking the eigenvalues λ_i of the Hermitian channel covariance, quadratic purity Σλ_i², and a "Macroscopic Stability Shelf".
- Where: `TM/geometric-routing-hopf/Prime R4 Router Research Report.md` §2 (formulas are images, lost in md); Zenodo 20091456 "Topological Phase Transport… (6k±1 manifold)" data paper and 20370068 (per sources.md).
- Evidence: none numeric in the md; DOC-CLAIM.
- Status: proposed / never-run as networking.
- What went wrong (inferred): the "theorem" proves only that same-class primes differ by multiples of 6; that implies nothing about collisions or orthogonality (distinct integers never collide as addresses anyway; band separation is a 1-bit partition). This is the moment the ψ machinery (MECH-01) was re-labelled as a networking stability metric without a test. Its sound residue — *distinct primes are distinct, multiplicatively independent identities* — is exactly what UOR content addressing already provides.

### MECH-prime-analysis-28: 2i sync-handshake, W3 SHA1 seal, 7-node agentic engine, phase-based buffering
- What it is: a "zero-knowledge" handshake exporting a 2D "tangent shadow" of the agent's ℝ⁴ state, salted with a "W3 SHA1" root and checked for "geodesic alignment"; a 7-node recurrent cluster in a complex phase space; memory buffering via a supercritical Hopf bifurcation limit cycle.
- Where: `Prime R4 Router Research Report.md` §4, §7.
- Evidence: none. Status: never-run (speculative). Not a zero-knowledge protocol in the cryptographic sense (hash comparison of an exported vector), inferred.

### MECH-prime-analysis-29: Prime-transport router toy tasks (restoration probe, mod-12 signal preservation)
- What it is: AI-Research `tools/` sequence models where a token's route is a trajectory τ₀…τ_D on a prime-transport geometry; ablations mask the first/last step.
- Evidence (DOC-CLAIM, report §6 tables): baseline accuracy 1.0; no_τ₀ 0.3027, last_only 0.2612, late_half 0.2812; restored/dynamic regime 0.2695; delayed-trainable: τ₀-direct 0.2588, no_τ₀ 1.0; mod-12 linear decodability 0.29 (initial) → 1.0 (final) in reduced_k1.
- Baseline: chance ≈ 0.25–0.28 (inferred from the collapsed rows).
- Status: superseded (toy). What it shows: the final step carries the answer in a trained model — a property of any trained recurrent readout, not of prime geometry (inferred).

### MECH-prime-analysis-30: Zeta-phase prime word vectors and prime-product sentences (r4-prime-router-wasm)
- Aliases: "R⁴ Tangent Space Router (UOR Framework Standard)"; "3/8 Resonance Hashing Law"; `UorR4Router`; ancestor of uor-r4 `CodebookMode::PrimeZeta`.
- What it is (VERIFIED-CODE, `R/routing-infrastructure/r4-prime-router-wasm/src/lib.rs`): each new word gets the next prime p (`add_word_to_vocabulary`, l. 874–897); its vector v ∈ ℝ⁵¹² is v_k = sin(γ_k ln p) normalised and scaled by 0.1, γ_k the first 512 zeta ordinates (`get_word_vector`, l. 2138–2155; `src/zeta_zeros.rs`); a sentence's identity is the product of its non-stopword primes as `u128` with `saturating_mul` (l. 900–912); a session "brain state" h ← normalise(γ h + (1−γ) s̄) (l. 953–1001); routing = argmax over 16 windows of 32 coordinates of ‖h_window‖·(1 + bias_w) (l. 1029–1049); the Hopf sector of MECH-24 is computed for display; Levi-Civita λ = 0.70 + 0.60·(digest[0]/255), χ-bins and window biases are derived from the SHA-256 uor-addr digest of the caller's identity (`derive_uor_control_plane`, l. 2000–2015); "eigenvalues" are the constant vector [0.05, 0.03, 0.01, 0.005, 0.002, 0, 0, 0] (l. 1084); each route mints a UOR `Grounded` witness and a `uor-addr` content address. Optional synthesis via a local Ollama model (gemma).
- Problem: replace learned MoE gating by a fixed, verifiable coordinate pipeline; give every thought a content address.
- Evidence: code only; no evaluation in repo. `Cargo.toml` not committed (cannot build from this tree); `target/` partially committed.
- Baseline / control: none.
- Status: superseded by uor-r4's prime-zeta codebook (integer, quota/uniqueness passes, matched TangentNull/NormalNull controls) — which then **lost** to injective nulls at zero updates (uor-r4 `docs/mechanisms/prime-zeta-codebook.md`, 25 Oct 2026).
- What went wrong (inferred from code): (i) prime-by-arrival order makes the prime arbitrary, so the zeta angles encode identity only (uor-r4 later states this: "Primes are assigned by token id… the phases encode identity and not meaning"); (ii) `u128` saturates after ~9–10 words with 4–5-digit primes, so long sentences collide at u128::MAX — the integer-explosion problem MECH-31 tries to solve by projection; (iii) routing by slice norm of an averaged sin-vector is near-uniform noise over windows plus a hash bias (inferred); (iv) the displayed metrics (eigenvalues, σ, d_Δ) include constants and are not measurements.
- Feeds: uor-r4 prime-zeta codebook (θ_k(p) = γ_k ln p mod 2π, 512 zeros, 16×16 cells); uor-r4 CHARTER D32 "Zeta exception" (float allowed for zeta phases and prime log-phases).

### MECH-prime-analysis-31: Arithmetic Invariant Mapping (AIM) and uor-addr-1 "Layer-2 Genesis"
- What it is: a semantic unit W = Π (concept primes); shared meaning between nodes = gcd(W_A, W_B); to bound integer growth, record a "modular resonance" by projecting prime indices through zeta-zero frequencies into a fixed-size block; the node's MAC address is hashed into prime space as an initial identity, then "elevated" to a content identity; OpenTelemetry trace/span IDs carry the boundary-mapped coordinates and the extracted GCD ("Fair Witness").
- Where: `TM/theoretical-physics-uor/UOR at Layer2.pdf` (3 pp., "UOR Foundation"); `…/UOR-ADDR-1 vs. The 256D Voudons (A_8)..pdf`; the r4-prime-router-wasm README ("Unified Hash Standardization": OTel IDs, MACs, tx hashes → 32-byte content addresses).
- Evidence: none; DOC-CLAIM.
- Status: proposed. The exact-arithmetic half (prime products, gcd as shared factor) is sound and is what UOR addressing formalises; the zeta "projection" that bounds size is lossy and destroys the gcd property (inferred: once projected, gcd can no longer be computed).
- Why it matters: this is the clearest statement in the corpus of **how prime structure was meant to become an addressing scheme**: factorisation = composition, gcd = shared sub-object, primes = atoms. It also shows the unresolved tension: exact prime products do not fit in fixed width; any fixed-width projection gives up exactness.

### MECH-prime-analysis-32: Hyperbolic + 4D polar routing harness (router-research)
- What it is: Poincaré-ball latent x → v = log₀(x) → optional chart z = R·diag(e^s)·v (R ∈ SO(d), or radial-bin scalings) → shell = ⌊‖z‖/Δr⌋, sector = argmax ⟨ẑ, C_k⟩ (spherical k-means) or a phase/polar mode; per-bucket EMA memory; loss-based growth splitting.
- Where: `R/routing-infrastructure/ai-router/router-research/README.md`, `docs/PROJECT_CONTEXT.md`, `docs/PLAN.md`, `docs/DECISIONS.md` (2026-03-05 import snapshot).
- Evidence (DOC-CLAIM): "Radial scaling + growth budget helps"; "`sector_mode=kmeans` is generally stronger than `sector_mode=phase2` on post-growth test MSE"; time-pressure λ ∈ [0.25, 1.2] hurts pre-growth MSE.
- Baseline: k-means, λ = 0 ("the yardstick").
- Status: superseded by AI-Research HAR increments.
- Note: here the *learned* k-means sectors beat the phase sectors — the opposite sign from the HAR proxy result, on a different task (inferred contradiction worth recording).

### MECH-prime-analysis-33: W(3,3)–R4 integration, 𝔽₁ "de-additivation", Single Prime Hypothesis (SPH)
- What it is: W(3,3) (symplectic generalised quadrangle over 𝔽₃: 40 points, 40 lines, 4 per line) as the "topological component" holding invariant task identities, HAR as the "metric component"; 𝔽₁ to "collapse linear algebra into symmetric-group combinatorics"; SPH: "primality is an emergent property of the type declaration" within UOR.
- Where: `R/Theoretical Synthesis… The W(3,3)-R4 Integration.md`; `R/Strategic Implementation Roadmap_….md`; `R/Geometric Prime Routing and Topological Synthesis_ A Briefing Document.md`; W(3,3) work credited to Wil Dahn (external).
- Evidence: none. Status: proposed / never-run.
- What went wrong: the owner's slide names it: "The SPH Circularity Trap — the displacement map formula fundamentally requires pre-calculated primes. It is a tautology… strictly limiting its generative capability" (`images/UOR-R4_Verified_Routing_-_Slide_5.jpg`).

### MECH-prime-analysis-34: H4×H4 coupled field and the "Geometry Router" pre-structuring
- What it is: three objects — routing manifold, transport/state field, retrieval/key field ("stored memory as physical bias") — wrapping a transformer: encode inputs as "harmonic identity codes", enforce invariants (6k±1 filter), hand off to "a minimal, non-degenerate operator layer".
- Where: `R/H4 x H4 Coupled Field System and Geometry Router_ Technical Specification.md` (cf. AI-Research `MATH_CONTRACT_H4XH4_PHASE_SPECTRAL_20260310.md`).
- Evidence: one engineering number, `torch.set_num_threads(1)` "1.87× speedup while preserving 100 % of route entropy and accuracy" (DOC-CLAIM).
- Status: proposed. Its idea "geometry pre-structures, a small operator does the fuzzy part" is the conceptual parent of R4's split between exact addressing and a learned residual (inferred).

### MECH-prime-analysis-35: Iso-Symmetry closure metric σ, symmetry invariant τ, hyperbolic depth Λ
- What it is: for a positive vector X, p_i = x_i/Σx, **σ_Q(X) = 1 − Σ(p_i − 1/n)²/(1 − 1/n)** (1 = isotropic); τ(X) = (Δ_v − 2Δ_h)/(Δ_v + 2Δ_h) (cubic ≈ 0, square-base ≈ 1, elongated ≈ −1/3); Λ = −ln(1 − σ); "regime ladder" k_m ≈ 0.90148·e^{2m} for prime k-tuple gap vectors (5, 50, 364, 2688); "Space Invariant Signal" Δ_sep = 1.333 identical in ℝ¹⁶, ℝ⁴, ℝ¹².
- Where: `R/published-manuscripts/authored-papers/iso_symmetry_preprint.md` (Apr 2026); `R/published-manuscripts/universal-closure-preprint/document.tex` (Zenodo 19935276, v2, 2026-05-01); `authored-papers/TOE/TOE.tex`.
- Evidence: DOC-CLAIM only.
- Status: proposed (the memory's "Iso-Symmetry / closure metric" thread; not used by any router code here).
- What went wrong (inferred): (i) σ_Q is 1 − (normalised Gini–Simpson deviation), i.e. a standard concentration index; it measures the same thing as the routing "Gini" (MECH-25) under another name; (ii) Δ_sep = 1.333 = 1 − (−1/3) is the matched-minus-mismatched cosine of a regular tetrahedron of four prototypes (cos = −1/(n−1), n = 4); it is the same in any ambient dimension ≥ 3 by construction, so it cannot evidence anything; (iii) with R(k) = ⌊Λ/π⌋ the regime ratio would be e^π ≈ 23.1, but the listed markers grow by ≈ e² ≈ 7.39 — the paper's own definitions are inconsistent.

### MECH-prime-analysis-36: Riemannian-complex tangent transport (the post-null pivot)
- What it is: states in T_xM ⊗ ℂ, z = v^(r) + i v^(i); update 𝒰(z) = W_r z + i W_i z anchored at "2i"; x_{t+1} = exp_{x_t}(Re 𝒰(z_t)); a "Global Manifold" (hyperbolic, geodesic-aware) plus a "Local Tangent Space" where the geodesic energy is minimised by the tangent vector at the origin.
- Where: `R/published-manuscripts/authored-papers/Riemannian-Complex-Paper/riemannian_complex_euclidean.tex`, `…/main.tex` ("Angular Manifold Routing: Fixed Geometric Routing from Embedding Angular Structure"); `TM/geometric-routing-hopf/Geometric Routing, Hopf, and Hex Hashing.pdf` ("Resolving the Geometric Gating Null Result…"); `…/Canonical Explorations in Geometric Routing.pdf` (05/05/2026; Zenodo 20045543).
- Evidence: none. Status: proposed; it is the written reason the programme moved from fixed Hopf sectors to "continuous tangent space operations in R4" — quote: "This falsification of static Hopf routing necessitated the formulation of a completely different routing paradigm".
- Note: with W_r, W_i learned this is a complex linear layer plus an exponential map — it reintroduces matmul (inferred), which R4's charter later bans.

### MECH-prime-analysis-37: Geometric routed prompt engine for MUDBench
- What it is: treat context as layered loops (affordance, objective, world tick, resources, multi-agent, persistence) and let a router weight/order/compress them per turn.
- Where: `TM/geometric-routing-hopf/MUDBench/docs/GEOMETRIC_ROUTED_PROMPT_ENGINE.md` (unique; the rest of MUDBench is a copy of AI-Research).
- Status: proposal, optional path; never-run here.

### MECH-prime-analysis-38: Claim-narrowing revision trail of the routing paper
- What it is: 13 PDF builds in `research-history-exports/` show the title and claim moving from "Angular Manifold Routing: Sublinear Compute Reduction… An Extension of TurboQuant to Transformer Routing" (Mar 2026, double-blind draft) to "Fixed Geometric Routing from Angular Structure: Sublinear Proxy Scaling, Explicit Controls, and Limited Transfer to a Toy Language Model" and "Fixed Angular Routing for Normalized Language Representations", whose abstract puts the permuted-routing null first.
- Evidence: VERIFIED (text extraction of the PDFs).
- Status: the narrowed paper text is the honest one; the Zenodo record 19243034 carries the earlier framing (per survey; the paper body itself admits Hopf ≈ permuted).
- Why it matters: it is the template for how R4 claims should be scoped; the NotebookLM briefings in `R/` (MECH-24 restatements) preserve the *pre-narrowing* headlines ("8 % cost", "sovereign path"), so they must not be used as sources.

### D. Infrastructure and communication layer

### MECH-prime-analysis-39: "UOR-R4 coordinate reduction" (Lean invariants → zero-allocation routing), as presented in slides
- What it is: the 5-slide deck `R/slides/u-o-r-r4-verified-routing.md` (images): (1) "Math-to-metal": 512 zeta zeros as a fixed coordinate space, Lean 4 invariants → Rust routing; (2) Dirichlet-η term-pair binding to get absolute convergence for `riemann-geometry-rs` / "uor-r4 kernel"; (3) "Hurwitz gate / Connes–Hurwitz bridge" (`HurwitzGate.lean`): locally uniform limits of zero-free functions stay zero-free; (4) 640-byte stack-allocated `R4RoutingInput`, `partition_product!` shape validation, UOR witness per route; (5) "Epistemic limitations" (SPH circularity, proxy-to-LM disconnect, zeta zero mirage: AR40 0.7601 → 0.7613, p = 0.62).
- Where: slides here; code in F1 / lexlean / uor-r4 groups. Evidence: slide 5 is the owner's own null summary (VERIFIED as an image); the rest DOC-CLAIM.
- Status: slides 1–4 describe the July 2026 wasm router (MECH-30) plus Lean work elsewhere; slide 5 is the programme's correct self-assessment.

### MECH-prime-analysis-40: AI-generated synthesis layer (NotebookLM briefings, slide decks, videos, "research reports")
- What it is: ~31 top-level briefings/study guides, 37 slide decks (≈700 JPGs), two NotebookLM CSV "tables" whose `Source` column indexes NotebookLM sources, a 180 KB Gemini-style report (`Prime R4 Router Research Report.md`, formulas as lost images) and 6 HTML simulations.
- Problem it targets: communication / "AI ingestion" (README "AI Ingestion & Context Guide").
- Evidence: the CSVs mix sourced numbers (A4.12 AR40 0.7601 / 0.7613) with unsourced ones and misfiled columns (e.g. `Horizon (h) = 0.01` is Δ; INC-0171 PPL put in the Log-Loss column).
- Status: live as presentation material; **not evidence**.
- What went wrong: the synthesis layer re-amplifies superseded headlines (8 % PPL cost, "sovereign path", Gödel CTCs, "M1 proxy 1,280 Gbps") and drops caveats; it also fuses distinct "R4" meanings (ℝ⁴ embedding, Banana Pi BPI-R4 board, the router product). Every number taken from `R/*.md` needs a trace to a run log in AI-Research or the savestates before entering the ledger.

## 4. Results table

| # | Metric | Value | Baseline / null | Line / mechanism | Date | Source path (PA@8a37b28) | Evidence |
|---|---|---|---|---|---|---|---|
| 1 | Peak γ̂ alignment vs uniform random γ | p ≈ 0.62 (n.s.) | density-matched uniform γ | MECH-04 | ≤2026-02-22 | `AWM/PROJECT_HANDOFF.md` | DOC-CLAIM (log summary) |
| 2 | Peak γ̂ alignment vs phase-randomised surrogates | p ≈ 0.039 | same-|FFT| surrogates | MECH-04 | ≤2026-02-22 | same | DOC-CLAIM |
| 3 | Spacing-normalised nearest-zero distance | nd_mean ≈ 0.281 | — | MECH-04 | — | `R/Spectral-Phase Dynamics….md` §2 | DOC-CLAIM |
| 4 | Extracted peaks vs γ₁…γ₃ | 14.033/21.050/24.948 vs 14.134/21.022/25.010 | true zeros | MECH-04 | — | `R/Prime Phase and Chebyshev Psi…Comprehensive Briefing.md` | DOC-CLAIM |
| 5 | Zeros needed to restore phase geometry | Γ ≈ 300 | REAL signal | MECH-05 | — | Synthesis §2 | DOC-CLAIM |
| 6 | Transport lift, AR(3), h=25 | ΔAUC ≈ +0.0012; n.s. under circular shift | AR(3); IID & circular-shift | MECH-06 | 2026-02-23 | `AWM/savestate/HISTORY_…transport_AR_conclusion….md` | DOC-CLAIM (session log) |
| 7 | Transport lift, AR(40), h=25 | AUC 0.7601 → 0.7613 (Δ +0.00118), indistinguishable from null (n=200) | AR(40); circular shift | MECH-06 | 2026-02-23 | same; spec §6 | DOC-CLAIM |
| 8 | Transport, h=100 | ΔAUC < 0 for all p | AR(p) | MECH-06 | 2026-02-23 | same | DOC-CLAIM |
| 9 | AR+phase interaction, h=100 (A4.02) | 0.8817 vs AR 0.8783 / MR 0.8785 (ΔAUC +0.0034); phase-only 0.7726 | AR, MR | MECH-07 | Feb 2026 | CSV `R/Prime Phase Spectral…Table 1.csv` | DOC-CLAIM |
| 10 | Stratified h=50 (A4.09 verif.) | low-|R| 0.7669 vs AR80 0.7118 (+0.055); high-|R| 0.9195 vs 0.9081 (+0.0115) | AR(80) | MECH-07 | Feb 2026 | CSV; spec §5 | DOC-CLAIM |
| 11 | Rotor features (A5), h=50 | 0.8844 vs AR40 0.8309 (+0.0536) | AR(40), no circular-shift test | MECH-07 | Feb 2026 | CSV | DOC-CLAIM (largest lift; untested null) |
| 12 | Volatility target, h=25 | AR40+phase 0.4578 vs AR40 0.5199 | AR(40) | MECH-07 | Feb 2026 | CSV | DOC-CLAIM |
| 13 | Two-curve sign(R) gating (A4.07) | 0.5201 vs 0.5210 | single curve | MECH-07 | 2026-02-22 | CSV; HISTORY cache-lock | DOC-CLAIM |
| 14 | Phase-only / Fourier K=3 | AUC 0.7435–0.85 | chance 0.5 (no AR) | MECH-03 | ≤Feb 2026 | CSV; `R/The Harmonic Pulse….md` | DOC-CLAIM (sticky target) |
| 15 | Stable log-frequency mode | 0.007996 cycles/sample | across N=32k–131k | MECH-09 | — | Synthesis §5 | DOC-CLAIM |
| 16 | Prime-square flip | BH q = 0.23 (falsified) | BH multiple testing | MECH-12 | — | `R/The Harmonic Pulse….md` | DOC-CLAIM |
| 17 | Gap regression MSE | DT 16.99, RF 16.01, GBM 11.35; +zeta feats 16.4–16.46; +mod feats 16.41 | none stated | MECH-14 | pre-2026 | `R/Research Methodology_ Ensemble….md` | DOC-CLAIM |
| 18 | Gap distribution KS | Poisson 0.164, geometric 0.305 | — | MECH-14 | pre-2026 | same | DOC-CLAIM |
| 19 | Constellation SVM accuracy | 95.52 % | none stated | MECH-14 | pre-2026 | Comprehensive Briefing | DOC-CLAIM |
| 20 | R4 spinning-top stability gate | 9 pass / 9 fail across reports; p floors 0.111/0.091; z clipped 25 | IID shuffle, 8–10 trials | MECH-17 | 2026-02-16/17 | `FML/output/conjecture_*.md` | VERIFIED-LOG (reports) + VERIFIED-CODE (null is IID) |
| 21 | Probe gate lines | 284 `gate=True`, 130 `gate=False` | various | MECH-18 | 2026-02-16…25 | `FML/output/*.md` (scripted tally) | VERIFIED-LOG |
| 22 | Explicit formula RMSE (64/128/256 zeros) | 23.30 / 17.13 / 15.00 | exact ψ | MECH-19 | 2026-02-16/18 | `FML/output/explicit_formula_probe*.md` | VERIFIED-LOG |
| 23 | Finite-zero tail residual sup ratio (x ≥ 10²¹) | 0.2788 (N=256), 0.0728 (N=8192) | exact finite closure | MECH-18 | 2026-02-24 | `FML/output/k1_w37_remaining_blocker_math_status_2026-02-24.md` | VERIFIED-LOG (report) |
| 24 | β observations | n=2,455, q05 0.52, median 0.62; 94/112 files β > 0.51 | threshold 0.51 | MECH-18 | 2026-02-24 | same | VERIFIED-LOG (report) |
| 25 | A1 residual envelope | C₀(x) ≈ 0.213 (log x)^0.4, cv 0.018; C0_max 0.6335 | — | MECH-18 | 2026-02-17 | `FML/output/a1_reference_residual_note.md` | VERIFIED-LOG |
| 26 | RH formal status | "not fully proved"; "Not 100 % closed"; providers from RH | — | MECH-18 | 2026-02-17/25 | `FML/output/final_rh_proof_attempt_2026-02-17.md`, `…closure_audit_2026-02-25_postw73_recheck.md` | VERIFIED-LOG (reports; Lean files absent) |
| 27 | Mersenne candidate exponent | 182,589,953 = 7 × 26,084,279 (composite ⇒ 127 | M_p) | the paper's own p ≢ 0 mod 7 rule | MECH-21 | 2026-05-03 | `TM/prime-number-theory/Prime Candidate Preprint (m182589953).pdf` | VERIFIED-CODE (this audit) |
| 28 | HAR footprint law | ê = 2.957 K^0.572 (K 25–400); K^0.657 (25–5000); permuted K^0.814 | dense K^1, permuted | MECH-24 | Mar 2026 | copies of AI-Research; `R/Sublinear Routing….md` | DOC-CLAIM here (VERIFIED-LOG in AI-Research) |
| 29 | Hopf LM, PTB val PPL | 164.54 (Hopf) vs 164.41 (permuted) vs 152.26 (learned gate) | permuted fixed; learned top-1 | MECH-24 | Mar 2026 | `TM/geometric-routing-hopf/Prime R4 Router Research Report.md` §8 (INC-0171) | DOC-CLAIM here |
| 30 | Hopf LM, WT2 val PPL | 114.45 vs 114.48 vs 105.85 | same | MECH-24 | Mar 2026 | same | DOC-CLAIM here |
| 31 | Contradicting PTB row | 97.20 / 104.98 / 105.02 | — | MECH-24 | May 2026 | `…/Geometric Routing, Hopf, and Hex Hashing.pdf` | UNVERIFIED (no source found) |
| 32 | Routing Gini ablation | 46.0 → 66.7 → 68.7 % | no-phase | MECH-25 | Mar 2026 | `R/Sublinear Routing….md` (INC-0147) | DOC-CLAIM here |
| 33 | Hopf vs 100D K-means | rel_diff 31.2 % | adaptive K-means | MECH-24 | Mar 2026 | same (INC-0144) | DOC-CLAIM here |
| 34 | Hardware proxy | 3.0–4.9× cost, 2.5–2.9× LRU-16 misses | dense | MECH-26 | Mar 2026 | same (INC-0165) | DOC-CLAIM here |
| 35 | Hardware generation table | M1 proxy 1,280 Gbps, 1 Tbps load | — | MECH-26 | 2026 | `Prime R4 Router Research Report.md` §7 | UNVERIFIED (implausible) |
| 36 | Toy prime-transport router | full 1.0; no_τ₀ 0.3027; last_only 0.2612 | chance ≈ 0.26 | MECH-29 | 2026 | report §6 | DOC-CLAIM |
| 37 | Space Invariant Signal | Δ_sep 1.333 in ℝ¹⁶/ℝ⁴/ℝ¹² | — | MECH-35 | Apr 2026 | `authored-papers/iso_symmetry_preprint.md` §4 | DOC-CLAIM (tautological) |
| 38 | Regime ladder | k ≈ 5, 50, 364, 2688; k_m ≈ 0.90148 e^{2m} | — | MECH-35 | May 2026 | `universal-closure-preprint/document.tex` §6 | DOC-CLAIM (inconsistent with ⌊Λ/π⌋) |
| 39 | Thread pinning | 1.87× speed-up | default threads | MECH-34 | Mar 2026 | `R/H4 x H4….md` §6 | DOC-CLAIM |
| 40 | Gap statistics | mean ≈ 5.96, median 6, sd ≈ 3.55, var ≈ 12.58 | — | MECH-13 | pre-2026 | M-CPPV docs | DOC-CLAIM (range unstated) |

## 5. Decisions and pivots

| ID | Date | Decision | Reason (quoted) | Source |
|---|---|---|---|---|
| PA-D1 | 2026-02-17 | Freeze the Lean RH bridge as "strong formal proof attempt framework complete; RH not fully proved" | "The remaining gap is not a scripting or pipeline issue; it is the unresolved deep mathematics" | `FML/output/final_rh_proof_attempt_2026-02-17.md` |
| PA-D2 | 2026-02-22/23 | Lock the canonical ψ pipeline; SHA1 of x_kept, u_bp, θ_mod, R; worker must stop on mismatch | "We hit repeated 'SUSPECT' moments… So we moved from 'trust me bro' to cryptographic fingerprints" | `AWM/savestate/HISTORY_2026-02-22_A4_cache_and_fingerprint_lock.md` |
| PA-D3 | 2026-02-22 | Redesign target to reduce label stickiness (sign(R_{t+h}−R_t), top-decile) | "REAL peak-gammas are not better than uniform random gammas… peak extraction is real, but 'zeta-uniqueness' is not isolated" | `AWM/PROJECT_HANDOFF.md` |
| PA-D4 | 2026-02-23 | Deprioritise transport; AR(40) is the baseline to beat; only autocorrelation-preserving nulls; no constant-hunting | "Transport lift does NOT exceed autocorrelation-preserving null variation… Avoid numerology and non-fingerprint experiments" | `AWM/savestate/HISTORY_…transport_AR_conclusion_and_leadership_handoff.md` |
| PA-D5 | 2026-02-25 | Closure audit: chain "Not 100 % closed"; single blocker = non-circular K1 provider | "Several provider constructions exist from RH… which are not non-circular closures" | `FML/output/full_repo_closure_audit_2026-02-25_postw73_recheck.md` |
| PA-D6 | 2026-03-05 | Router harness: speed/automation first; k-means λ=0 is the yardstick; time-pressure deferred | "Baseline (kmeans, lambda=0) is the yardstick" | `R/routing-infrastructure/ai-router/router-research/docs/DECISIONS.md` |
| PA-D7 | Mar 2026 | Narrow the routing paper to proxy concentration + limited LM transfer; Hopf ≈ permuted stated as the main null | "the present evidence does not establish a geometry-specific advantage in trained language-model quality" | `research-history-exports/file_0000000083a0722f…-main.pdf` |
| PA-D8 | May 2026 | Abandon static Hopf gating; move to tangent-space / Riemannian-complex transport | "This falsification of static Hopf routing necessitated the formulation of a completely different routing paradigm" | `TM/geometric-routing-hopf/Geometric Routing, Hopf, and Hex Hashing.pdf` |
| PA-D9 | Jul 2026 | Rebase the prime router on UOR-Framework, uor-addr and prism (Rust + WASM fallback) | "converting the routing mechanism into a formally verifiable, type-safe coordinate reduction pipeline" | `R/routing-infrastructure/r4-prime-router-wasm/README.md` |
| PA-D10 | 2026-07-02…13 | Publish the archive; remove personal documents and two unrelated directories (linear-a-decipherment, metatron-engine) and a conversation export folder | commit messages only (`3a5afbb`…`bdf30fa`, `c014a89`, `16b834b`, `efc2d41`, `12dc9c0`) | git log |
| (uor-r4) | 2026-10-12 | Owner overrules removal of `research/prime-analysis` from uor-r4: keep all evidence | "do not delete anything because this whole repository is a research project and we need to keep all evidence" | `uor-r4 docs/harness/mistakes/L-015.md` |
| (uor-r4) | 2026-10-14 | Zeta exception: float allowed for zeta-zero parts and prime log-phases (host-side only) | "zeta phases are complex numbers by nature, and the bans target expensive operations, not geometry" [D32] | `uor-r4 CHARTER.md:36` |
| (uor-r4) | 2026-10-20 | Prime-Analysis code stays in the HF store (`caseyallard/uor-r4-store`), INDEX.tsv committed | "too large to commit: about 46 MB of Python and TeX in 3,034 files" | `uor-r4 projects/prime-analysis/README.md` |

## 6. What went wrong

Stated by the sources (S) or inferred by this audit (I).

1. **Wrong null models.** IID shuffles of autocorrelated series manufacture significance. The ψ programme found this (S, MECH-06: transport "weakly significant" under IID, null under circular shift). The R4 spinning-top probes (MECH-17) used IID shuffles with 8–10 permutations and z-scores clipped at 25 (I, from code); their "stability gate" passes are uninformative.
2. **Sticky targets inflate AUC.** Overlapping windows (Δ = 0.01 ≈ 81 grid steps) make R persistent; phase-only AUCs of 0.79–0.85 against chance collapsed to ΔAUC ≈ 10⁻³ against AR(40) (S, MECH-02/03/06).
3. **Resolution, not uniqueness.** The explicit formula guarantees the residual's spectrum is the zeros; a nearest-zero distance test over a dense zero set cannot separate true γ from density-matched random γ (I; outcome S: p ≈ 0.62). The discriminating test (spacing statistics, GUE vs Poisson) was named and never run (S).
4. **The sieve hides inside "structure".** Fields built from residues mod 6, 30, 210, 2310, 30030 encode the wheel; "primes sit at minima" or "spectral coupling" then follow by construction. The Chronicle says "residue-context matters" while the Synthesis lists "H0.1 Wheel dominance: rejected" (S, contradictory); no wheel-matched null is recorded (I). Applies to MECH-10, 15, 17, 27.
5. **Tuned degrees of freedom presented as constants.** q* = +30 phase lead, bandpass [0.002, 0.01], canonical indices (3, 65, 2, 21) "selected via proxy optimization", λ = 1, φ angles, τ/125 (S for τ/125 falsified; I for the rest).
6. **Fixed partitions do not survive trainable downstream weights.** Hopf ≈ permuted in a 2-layer MoE LM (S); the lesson for R4: geometry must be tested where parameters cannot route around it, against a matched random partition (S in the survey; I here).
7. **Generated documents asserting unrun results.** The Mersenne preprint's exponent is divisible by 7 (VERIFIED here); the research report's hardware table and enterprise numbers have no artefact; a PTB row (97.20/104.98) contradicts the logged one; RH "proofs" (topological rh.md, 2025 rattling paper) are not proofs (I). The owner's own slides already name the problem ("Geometry without a theorem is just expensive fanfiction"; "Epistemic Limitations").
8. **Circular formalisation.** The Lean chain could only instantiate providers from RH; numeric fits on x ≤ 10⁷ were promoted to theorem constants (S for circularity, I for constants).
9. **Exact addressing vs fixed width.** Prime products are exact and compositional but unbounded; the wasm router's `u128::saturating_mul` collides long sentences at u128::MAX, and the AIM "zeta projection" that bounds size discards gcd structure (I, from code and text). R4 inherits this tension: exact UOR addresses for identity, separate bounded geometry for similarity.
10. **Lost artefacts.** Run JSONs, the canonical cache and all `.lean` files named by the reports are absent; the CSV tables are NotebookLM extractions, not run outputs (S/I). Several results can therefore only be DOC-CLAIM.
11. **Acceptance criteria not exercised.** Protocol §11 requires cross-N stability, noise robustness and a Cox null; none is reported for any claim (I).
12. **Name collisions.** "R4" = ℝ⁴ ≅ ℂ² (spinning-top, "R⁴ tangent space"), = Banana Pi BPI-R4 board, = the router product; "Hopf" = the fibration and = a Hopf bifurcation buffer; "transport" = ψ-phase drift and = Levi-Civita term (I). The thesis should disambiguate.

## 7. Links to other groups

- **AI-Research group** (owner of): HAR / AMR increments INC-0144…0173, LEARNED_KNOWLEDGE, router-research harness, MUDBench, ramsey divisor study, prime-transport tools. 2,019 docs here are byte copies of AI-Research / prime-router files (`routing-infrastructure/ai-router`, `prime-number-theory/ai-router`); they should be audited there once. Unique to this repo: 7 router-research harness docs (MECH-32), `GEOMETRIC_ROUTED_PROMPT_ENGINE.md` (MECH-37), 13 paper PDF builds (MECH-38).
- **prime-router group**: `Prime R4 Router Research Report.md` §5 describes `prime_router_package.py`, `server.py`, `/api/uor/attest|verify`, CI V&V vectors; uor-r4's `projects/research-archives/code/gemini-dev/prime-router/` carries the Python 512-zero router, sibling of MECH-30.
- **uor-r4 group**: MECH-30 → `docs/mechanisms/prime-zeta-codebook.md` (θ_k(p) = γ_k ln p, 512 zeros; lost to injective nulls 25 Oct 2026); MECH-04 nulls cited in `projects/prime-analysis/README.md`; CHARTER D32; mistakes L-003, L-015; `projects/riemann-lean` (= MECH-18 py, byte-identical per uor-r4).
- **F1 / lexlean / riemann-lean groups**: Lean RH bridge (MECH-18), Hurwitz gate and Dirichlet-η slides (MECH-39); vendored Gomes–Kontorovich `Lean-RH` README and Washburn manuscripts under `FML/external/`.
- **uor-framework / uor-addr / prism group**: `r4-prime-router-wasm/uor_standards/` holds mid-2026 snapshots (22 unique doc versions: UOR-Framework `CLAUDE.md`, prism `AGENTS.md`, uor-addr ARCHITECTURE/CONFORMANCE/VERIFICATION) — useful for dating the UOR specs the router was rebased on. AIM / uor-addr-1 / "Layer-2 genesis" (MECH-31) are Casey's proposals for UOR addressing.
- **angular-routing**: named in README as the earliest conceptual repo (not in this slice).
- **Hopf / spherical-harmonics concept group (Stage 4)**: earliest SH use is MECH-16 (angles assigned by primality, no data structure); Hopf enters via HAR (MECH-24, S³→S² base (χ, δ) and fibre α). Neither here is a data structure for quantisation; that link must be sourced from uor-r4 / lexlean.
- **SpiralCore / networking group**: Hex-Hive 6k±1 addressing, OTel trace IDs as coordinates, MAC genesis seal (MECH-27, 31) are the networking face of the prime router idea.
- **QIMC thread** (memory area): appears as framing in MECH-21 and MECH-30 (QIMC panel) and `published-manuscripts/README_1.md` (observer-decoherence simulation; code not in slice).
- External refs worth adding to references.tsv: TurboQuant (Google Research 2026, cited as the "angular non-uniformity" fact); W(3,3) work credited to Wil Dahn; arXiv 1912.00853, 2111.10001 (explicit truncated-formula constants used in MECH-18), 2204.02588, 2405.12545, 2411.13791, 2508.02041, 2409.12990 (hyperbolic brain-inspired AI); Odlyzko zero tables.

## 8. Glossary additions

| Term | Definition | First use (this repo) |
|---|---|---|
| Chebyshev residual | f(x) = ψ(x) − x, ψ incl. prime powers | `AWM/Protocol.md` |
| R (prime-window residual) | (P − E)/√E over [x, x e^Δ), Δ = 0.01 | `AWM/Protocol.md` §4 |
| Label stickiness | Persistence of R across overlapping windows that lets trivial predictors score | `AWM/PROJECT_HANDOFF.md` |
| De-stickied target | sign(R_{t+h} − R_t) or TRAIN top-decile exceedance | `AWM/Protocol.md` §4 |
| Fingerprint lock | SHA1 of x_kept, u_bp, θ_mod, R that every worker must match before reporting | HISTORY 2026-02-22 |
| Leader / stateless worker | One chat holds trajectory state; workers recompute from scratch and print JSON | `AWM/Protocol.md` §10 |
| Transport T(i) | wrap_to_π(θ_{i+h} − θ_i)/2π | HISTORY 2026-02-23 |
| Circular-shift null | Rotate the feature series against the target to keep autocorrelation | HISTORY 2026-02-23 |
| Γ (truncation) | Number of zeta zeros kept in an explicit-formula reconstruction | Synthesis §2 |
| Zeta-uniqueness | Hypothesis that residual peaks align specifically with ζ zeros | Synthesis §2 |
| M-CPPV | Multi-Dimensional Complex Polar Prime Visualization: r = 1/gap, θ = 2πp/φ | `R/Technical Specification_ M-CPPV….md` |
| Fibonacci dimensionality split | Claimed base/dimension resets at Fibonacci primes 2, 3, 5, 13 | M-CPPV docs |
| Rattling agents / RII | Entropy-biased walkers on modular grids; Resonance Interference Index | `Structured_Rattling….pdf` (Jul 2025) |
| R4 (ℝ⁴ sense) | ℂ² ≅ ℝ⁴ embedding of n via residue phases (spinning top); later "R⁴ tangent space" | `FML/output/conjecture_r4_candidate.md` (2026-02-16) |
| Spinning-top observables | precession ½(Δφ₁+Δφ₂), nutation ½(Δφ₁−Δφ₂), wobble Δnutation | `FML/conjecture_r4_candidate.py` |
| K1 source provider | The open Lean term that would close the RH bridge non-circularly | `FML/output/full_repo_closure_audit_2026-02-25_postw73_recheck.md` |
| HAR | Hopf Angular Routing: sector from Hopf base (χ, δ) and fibre phase α of a 4-coordinate chart | `R/The Mathematical Architecture of the R4 Prime Router….md` |
| Levi-Civita phase transport | α_t = α + ½λ cos(2χ) δ | same |
| Hex-Hive topology | Addresses on primes p ≡ ±1 (mod 6) as two "orthogonal" bands | `Prime R4 Router Research Report.md` §2 |
| SPH | Single Prime Hypothesis: "primality is an emergent property of the type declaration" (UOR) | `R/The R4 Prime Router_….md` §3 |
| W(3,3) | Symplectic generalised quadrangle over 𝔽₃ (40 points/40 lines) used as "topological component" | W(3,3)-R4 briefing |
| AIM | Arithmetic Invariant Mapping: W = Π concept primes, shared meaning = gcd | `UOR at Layer2.pdf` |
| Genesis Seal / Fair Witness | MAC-derived initial identity elevated to content identity; OTel-broadcast merge record | same |
| Isotropic closure σ_Q | 1 − Σ(p_i − 1/n)²/(1 − 1/n) | `iso_symmetry_preprint.md` §2.1 |
| Symmetry invariant τ | (Δ_v − 2Δ_h)/(Δ_v + 2Δ_h) | same §2.2 |
| Λ, regime ladder | Λ = −ln(1 − σ); thresholds k_m ≈ 0.90148 e^{2m} | `universal-closure-preprint/document.tex` |
| MRS / 3-Attractor | Multiplicative Resonant Sieve; parity-reduction orbit ending at 3 used to rank Mersenne exponents | Mersenne preprint |
| 3/8 Resonance Hashing Law | Name in `r4-prime-router-wasm` for its constant pair α₄ = 1/2π, α₅ = 2π | `src/lib.rs:11` |
| QIMC | Quantum Information Merge Conflict (Casey's framework), used as framing | Mersenne preprint; `README_1.md` |

## 9. Coverage table (docs-index slice: 3,944 files)

"Other-repo copy" = byte-identical to a file in AI-Research, prime-router, angular-routing, uor-framework or uor-addr checkouts (classified by hash, not re-read; owned by those groups).

| Folder | Total | Other-repo copy | Intra dup | Unique | Read fully | Skimmed / extracted | Sampled | Not read (reason) |
|---|---|---|---|---|---|---|---|---|
| `research/*.md` top + README | 32 | 0 | 0 | 32 | 9 (routing ×3, H4×H4, W(3,3), spec, roadmap, synthesis, topological rh) | 23 (all, scripted claim extraction; mostly overlapping NotebookLM guides) | — | 0 |
| `research/*.csv` (not in index) | 2 | — | — | 2 | 2 | — | — | — |
| `research/slides` | 37 | 0 | 0 | 37 | 37 (image wrappers; 6 slide images viewed) | — | — | remaining ~690 slide JPGs (not docs) |
| `ai-benchmarking/agent-world-models` | 10 | 0 | 0 | 10 | 7 (handoff, protocol, tree, chronicle, 2 histories, README) | 1 (FOUR_SUBAGENT_PAPER) | — | 2 (UAR review PDF, cloud-architect doc: unrelated to primes) |
| `ai-benchmarking/mudbench-*` | 55 | 54 | 1 | 0 | — | — | — | 55 (AI-Research copies) |
| `published-manuscripts/authored-papers` | 45 | 31 | 3 | 11 | 2 (iso_symmetry_preprint, Riemannian md) | 4 (TOE.tex, golden_harmonics_summary.tex, main.tex, riemannian_complex_euclidean.tex) | — | 31 copies; Twin-prime PDF and figure PDFs (first page only) |
| `published-manuscripts/research-history-exports` | 23 | 10 | 0 | 13 | 1 (refocused RH paper, intro) | 13 PDFs (title/abstract extraction; 2 abstracts read in full), dependancys.md header, deep-research-report outline | — | 2409.12990 (third-party) |
| `published-manuscripts/universal-closure-preprint` | 3 | 1 | 0 | 2 | 1 (document.tex abstract + §6) | — | — | PDF build |
| `published-manuscripts` top | 4 | 0 | 2 | 2 | 4 | — | — | — |
| `routing-infrastructure/ai-router` | 1,153 | 1,145 | 1 | 7 | 7 (README, router-research README/AGENTS/DECISIONS/PLAN/PROJECT_CONTEXT/IMPLEMENT) | — | — | 1,145 copies (AI-Research group) |
| `routing-infrastructure/r4-prime-router-wasm` | 109 | 86 | 0 | 23 | 1 (README) + `src/lib.rs` code read | 22 UOR standards snapshots (titles only) | — | 86 copies of UOR-Framework/uor-addr (uor-framework group) |
| `TM/prime-number-theory` | 903 | 874 | 3 | 26 | 2 (README, Mersenne preprint) | 6 PDFs (first pages), `scripts/primes.py`, `attempts/*` headers | — | 874 AI-Research copies; duplicate Prime_Emergence (1)…(5) PDFs |
| `TM/formal-math-lean/output` | 1,182 | 0 | 18 | 1,164 | 8 (final attempt, closure audit, blocker status, a1 note, conjecture_r4, channel ablation, explicit-formula ×5) | all, scripted gate tally | ~1 per family across 60 families | rest of the 1,182 (near-identical generated reports; family exemplars read) |
| `TM/formal-math-lean/external` | 227 | 0 | 85 | 142 | 3 (Lean-RH README, riemann README, RH_PROOF_ROADMAP head) | — | — | ~220 third-party manuscript/backup copies (Washburn) |
| `TM/formal-math-lean` data/formal/vendor | 14 | 0 | 0 | 14 | 1 (formal/lean/README) | 12 arXiv-scan notes (titles) | — | vendor README |
| `TM/geometric-routing-hopf` | 82 | 64 | 1 | 17 | 3 (Prime R4 Router Research Report §1–8, Hex Hashing PDF, prompt engine) | 6 PDFs (first page + dates), 3 UMHT tex abstracts | — | 64 MUDBench/AI-Research copies; 5 personal/unrelated PDFs (yoga nidra, CIA RDP, bivacuum, TPCP2024, IMG scan) |
| `TM/golden-harmonics` | 29 | 0 | 6 | 23 | — | 3 PDFs (first page + dates), `sh.py` | — | ~20 PDFs (ChatGPT transcripts, third-party papers: no routing or prime result) |
| `TM/theoretical-physics-uor` | 24 | 0 | 11 | 13 | 1 (UOR at Layer2) | 1 (UOR-ADDR-1 vs Voudons, first page) | — | 22 (physics speculation, duplicates, a provisional-patent PDF and concept notes not needed for the number-theory slice; flagged for the UOR-ecosystem group) |
| `TM/ramsey-divisor-study` | 9 | 8 | 0 | 1 | 1 (README) | — | — | 8 AI-Research copies |
| `TM` top | 1 | 0 | 0 | 1 | 1 | — | — | — |

Totals: 3,944 docs; 2,273 other-repo copies (classified, not re-read); 131 intra duplicates; 1,540 unique, of which ≈ 95 read fully, ≈ 70 skimmed/extracted, the 1,182 formal-math-lean reports scripted + family-sampled, and ≈ 190 unique files not read (third-party papers, personal documents, golden-harmonics/physics PDFs, Washburn backups), each with the reason above.

## 10. Open questions for Casey

1. Where are the ψ programme's run artefacts (`project_handoff_state.json`, the A4 canonical cache, `ARTIFACT_INDEX.csv`, A2/A3/A3_99 JSONs, `PROJECT_STATE_SNAPSHOT_v2.txt`)? Without them every ψ number stays DOC-CLAIM.
2. Where are the `PrimeRiemannBridge*.lean` files (reports point to a local "New project/research/formal/lean")? Are they the F1 / riemann-lean Lean sources?
3. The Mersenne preprint (Zenodo 20009490): p = 182,589,953 = 7 × 26,084,279, so M_p is divisible by 127. Do you want the thesis to record it as a falsified claim, and will the record be versioned or withdrawn?
4. Was the A5 "rotor" lift (+0.054 AUC at h = 50 over AR40) ever run under the circular-shift null? It is the largest unexplained number in the programme.
5. Which "R4" is canonical for the thesis: ℝ⁴ ≅ ℂ² (first dated use here, 16 Feb 2026), the BPI-R4 board, or the router product name? When did the router take the name?
6. Should the NotebookLM briefings, slide decks and the Gemini-style research report be presented only as communication artefacts (not evidence)? Several of their numbers have no source (hardware table, PTB 97.20 row).
7. Is the Iso-Symmetry closure σ meant to feed R4 (e.g. as an expert-balance or "admission" metric) or is it a separate line?
8. Was the July 2026 `r4-prime-router-wasm` ever evaluated (retrieval or routing quality), or was it a demo that led straight to uor-r4's integer codebook?
9. `topological rh.md` and the 2025 "Towards a proof of RH via modular prime rattling": treat as historical drafts (not claims) in the thesis?
