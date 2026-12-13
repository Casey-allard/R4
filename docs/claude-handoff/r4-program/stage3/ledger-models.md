# Stage 3 ledger — MODELS (L-MODELS-NN)

Status: complete (13 Dec 2026).

## Scope
Every model line in the UOR / R4 programme and its training → export → serving path, end to end, from the 2023–24 Golden-harmonics/ψ era to Casey-allard/R4 UORL v8 (gate rounds v12→v19). One canonical entry per model line (not per mechanism inside a model; those belong to other theme ledgers and are cross-referenced). Central question: which line came closest to a working model, and what specifically stopped each.

Inputs: Stage 1 files r4, uor-r4-code, uor-r4-archive, uor-r4-labs, uor-r4-loop, uor-r4-core-docs, uor-r4-gapfill, lexlean-r4, r4labs-fork, early-routing, knowledge-bases, prime-analysis, hologram-research; Stage 2 s2-nov-dec; checkouts under /home/user/src/full/wt for re-checks. Mechanism-level detail (Hopf map, SH memory, icosian snap, popcount kernels, governance) is owned by other theme ledgers; here each mechanism appears only as a part of a model line.

Conventions. BPB = bits per byte; "bits" in Nov uor-r4 = rank code mean log2(rank+2) (22 Nov probe used log2(rank+1)); nats = NLL per token. Evidence: VERIFIED-CODE / VERIFIED-LOG / DOC-CLAIM / UNVERIFIED as in Stage 1; RECHECKED-OK / RECHECKED-DIFFERS = re-checked by this stage.

## Crosswalk table (canonical id → source MECH ids)

| Canonical | Model line | Source entries |
|---|---|---|
| L-MODELS-01 | ψ-era / Golden-harmonics predictors (no LM) | prime-analysis-03, -14, -16, -17 |
| L-MODELS-02 | Hopf-sector MoE gate in a 2-layer LM (INC-0171/0173) | early-routing-11, -12; uor-r4-archive-02; prime-analysis-24 |
| L-MODELS-03 | prime-router zeta-prime vectors + trigram/GloVe engine (+ Ollama Gemma voice) | early-routing-17, -18, -19; prime-analysis-30; uor-r4-archive-01, -03; r4labs-25 |
| L-MODELS-04 | uor-r4-wasm-chat studio model (VSA/E8/CORDIC around Qwen-0.5B) | early-routing-22 |
| L-MODELS-05 | TLA transformerless lookup engine (T1, TLA3–TLA8) | uor-r4-archive-04; uor-r4-code-24 |
| L-MODELS-06 | R4G1 holographic graph compiler | uor-r4-archive-05, -08; core-01; uor-r4-code-24 |
| L-MODELS-07 | R4-softmax teachers #1014/#1017 (+HELM-D/Lorentz family) | uor-r4-archive-15, -17; knowledge-bases-07; uor-r4-code-34 |
| L-MODELS-08 | Native geometric model T9 / model v0 (prime/zeta/H4, M2 learner) | uor-r4-archive-19; core-04 |
| L-MODELS-09 | Shared geometric core T11 (coordinate search) | uor-r4-archive-21 |
| L-MODELS-10 | D8 reference ladder (Candle autodiff → joint recurrent learner → QAT → integer export) incl. #1389 | uor-r4-archive-22, -23; core-04 |
| L-MODELS-11 | Geometric stack (quaternion-recurrence LM, Sep–Oct) + icosian weight QAT | uor-r4-archive-24, -27; core-05; uor-r4-labs-19, -20; uor-r4-code-05 |
| L-MODELS-12 | D11 integer serving engine (UORLUT01 / lut-stack) | uor-r4-archive-25; core-06; uor-r4-code-02, -26; uor-r4-labs-29; r4-22 |
| L-MODELS-13 | M1 discrete 19-table model | uor-r4-code-03; uor-r4-labs-11; uor-r4-loop-07; spiralcore-05; lexlean-r4-23 |
| L-MODELS-14 | FBS float trunk → lut-stack/N, and the "one model end to end" line | uor-r4-code-04; core-30, -43; uor-r4-loop-09..13; uor-r4-gapfill-10, -11 |
| L-MODELS-15 | lexlean-r4 UR4GLM01–08 + lut-stack/8 `bootstrap_v8` native chat | lexlean-r4-19, -20, -21, -22 |
| L-MODELS-16 | lexlean-r4 GLLM v9/v10/v11 (`UORGLLM9`) | lexlean-r4-25 |
| L-MODELS-17 | Teacher recompiles UORR4V12 (SmolLM2-135M) and UORR4V13 Qwen3 holo (D90 lane) | lexlean-r4-26, -27; core-37; uor-r4-loop-30; hologram-research-04 |
| L-MODELS-18 | UORR4V14 / V15 "Qwen3" engines | lexlean-r4-29, -30 |
| L-MODELS-19 | Hologram engine (integer Qwen3 in LexLean, Q8_0 GGUF) | hologram-research-09, -10, -11, -13 |
| L-MODELS-20 | Matched geometric stack vs matched transformer (22 Nov probe 2.80 bits; 27 Nov 0.292) | uor-r4-labs-01, -02, -04, -05, -06; r4labs-17, -18; core-32 |
| L-MODELS-21 | 44M dense ternary core (+ int8 readouts) | uor-r4-labs-08; r4labs-22; core-33 |
| L-MODELS-22 | Butterfly V4 (UORBFY01→04) + Path A + Gate 0 KV/pointer series | uor-r4-code-07, -08, -09; uor-r4-loop-20, -21, -22; core-34, -35, -36; r4labs-04..14, -24 |
| L-MODELS-23 | Count-model bar (KN / R* / context rows) | uor-r4-loop-16, -23; uor-r4-code-29 |
| L-MODELS-24 | D97 MatMul-free LM + `UORTRN01` AND/popcount server | uor-r4-code-10, -11; uor-r4-loop-25 |
| L-MODELS-25 | Hopf-MoE 403M (`train_uor_r4_gpu.py`, bugs B1–B6, Rust port) | uor-r4-code-12, -13, -14; uor-r4-labs-10; knowledge-bases-09; r4-20 |
| L-MODELS-26 | Qwen3.6-35B-A3B ternary MoE conversion (claude-536) | r4-24; s2-nov-dec row 12-08 |
| L-MODELS-27 | Gemma-4 E4B 1.58-bit QAT detour | r4-19, -21 |
| L-MODELS-28 | Casey-allard/R4 native UORL v2→v8 (gate rounds Gate 1 v1 → 2E v19) | r4-01..18 |
| L-MODELS-29 | Side lines: transformer-wrapper product path; GCM-L κ-Lorentz SmolLM2 plan; D85 native Q31 lane | uor-r4-labs-07; uor-r4-gapfill-27; uor-r4-code-25; uor-r4-loop-14; lexlean-r4-28 |

## Canonical entries

Schema per PIPELINE plus Claims vs evidence, Lineage, Lesson. "Stopped by" = the specific thing that ended the line.

### L-MODELS-01: ψ-era / Golden-harmonics predictors (2023 – Mar 2026)
- What it is: not language models. Golden Harmonics (Nov 2023 – Jan 2024) assigns Y_lm angles by primality (θ = π/4 if prime else π/2) with no fitted model; the ψ-residual work fits a phase-modulated Cox/logistic predictor λ(x) = (1/log x)(1+α g(θ(x))) on Hilbert phase, and ML prime-gap regressors (tree MSE ≈16.99, RF 16.01, GBM 11.35).
- Where: Prime-Analysis `TM/golden-harmonics/sh.py`; `R/Research Methodology_ Ensemble Learning….md`. Evidence DOC-CLAIM; no naive baseline for the gap regressors.
- Status: abandoned. Produced no model artefact that any later line loads.
- Claims vs evidence: "spherical harmonics as structure" (Golden Harmonics) — unsupported (no data structure, only angle assignment). Gap-regressor gains — untested against a mean-gap baseline.
- Lineage: vocabulary (SH, φ, zeta) passes to prime-router (L-03) and uor-r4; mathematics does not.
- Lesson: the SH/Hopf idea entered as vocabulary before it had a measurable role; that pattern repeats in L-03, L-04, L-18.

### L-MODELS-02: Hopf-sector MoE gate in a 2-layer LM (INC-0171/0173, Mar 2026)
- What it is: 2-layer transformer (d 128, 4 heads, vocab 5,000, seq 32) with FFN → 64 experts; arms BASELINE (learned softmax argmax gate), HOPF (fixed Hopf-base sector of normalised dims 0–3), PERMUTED (Hopf with sector ids permuted).
- Where: AI-Research `ai-router/router-research/_inc0171_analysis.py`; results `results/analysis/inc0171_lm_integration.json`.
- Evidence (RECHECKED-OK, JSON): PTB 2 seeds PPL BASELINE 152.26, HOPF 164.54, PERMUTED 164.41; ratio 1.0806; verdict field "REFINE". WT2: 105.85 / 114.45 / 114.48. INC-0172 (1 seed): DENSE 135.14, LEARNED_SPARSE 154.78.
- Params 5.64–5.66 M. Serving: none.
- Status: superseded; claim reframed, then effectively withdrawn (uor-r4 #973).
- Stopped by: PERMUTED = HOPF to 0.1 PPL, so the gate's quality comes from being a fixed hash, not from Hopf geometry; the pre-registered REFINE (retry aux coefficient) was skipped and the study killed (commit 4c339b9).
- Claims vs evidence: "fixed geometric routing replaces learned gating with <10% PPL cost" — partly (8% cost is real) but the attribution to geometry is contradicted by the permuted control.
- Lineage: → Zenodo 10.5281/zenodo.19243034 routing paper → uor-r4 Hopf sector routing (#303/#306/#422) → R4 v2–v7 icosian hash router (L-28), which repeats the same structure.
- Lesson: the permuted control was the right instrument and it said "geometry is decoration" in March; later lines re-ran the idea without it.

### L-MODELS-03: prime-router zeta-prime vectors + trigram/GloVe engine (spring – Jun 2026)
- What it is: word w ↦ w-th prime p_w; v_w ∝ (sin(γ_k log p_w))_{k≤512}, γ_k zeta ordinates; sentence key Π p_w; retrieval = 100·#(query primes dividing key) + cosine; generation by a query-steered 2nd-order Markov chain (temperature 0.25) or Ollama `gemma4:e2b` with routed state in the system prompt; GloVe in dims 0–49 when present.
- Where: prime-router `server.py:854-898, 914-964, 2085-2135`; r4-prime-router-wasm `lib.rs`. Evidence VERIFIED-CODE; no quantitative eval.
- Status: superseded (uor-r4 Rust `UorR4Router`, Jun 2026; 9 Jun origin snapshot r4labs-25).
- Stopped by: the generator is a trigram table and the fluent voice was Gemma; divisibility of Π p_w is set intersection of word ids (an inverted index).
- Claims vs evidence: "zero-weight world model" — contradicted (n-gram counts + pretrained GloVe + external LLM).
- Lineage: → uor-r4 `CodebookMode::PrimeZeta` → M1 prime-zeta codebook (L-13), which later lost to injective nulls (uor-r4-labs-12).
- Lesson: encoding a bag of words as a prime product changes nothing information-theoretically; measure against a hash.

### L-MODELS-04: uor-r4-wasm-chat studio model (mid 2026)
- What it is: 512-d bipolar VSA, 512→8 projection, E8 nearest-point snap, CORDIC Q16 Hopf angles, candidate scoring, around WebGPU inference of Qwen-2.5-0.5B-class checkpoints.
- Evidence: microbenchmarks real (VSA bind 8.2 ns); WebGPU tok/s, TTFT and memory figures are literals — RECHECKED-OK at uor-r4-wasm-chat@5a10305 `src/bin/benchmark_geometric_core.rs:138-151` (e.g. "glm5.3-flash" 14.8 ± 0.35). `score_candidates_json` has no external caller.
- Status: superseded by the uor-r4 and R4 studios.
- Stopped by: the language model was a stock transformer; the geometric core was not on the token path.
- Claims vs evidence: "E8 snap guarantees zero-collision quantization" — contradicted (a lattice quantiser is many-to-one). Benchmarks — unsupported (hard-coded).
- Lesson: earliest instance of "geometry wrapped around someone else's transformer", repeated by L-17/L-18/L-19.

### L-MODELS-05: TLA transformerless lookup engine (T1; TLA3 → TLA8, Jun – Aug 2026)
- What it is: teacher-distilled exact-context lookup: per-context graded binary codes, Hamming region cover, Q8.8 integer scores, shift-add assignment; only XOR/AND/OR/shift/popcount/add/compare/table reads; WINDOW = 8. Teacher llama2.c stories15M, later SmolLM2-135M/360M.
- Evidence (DOC-CLAIM via `docs/transformerless/BASELINE.md`, audit 2026-08-18 VERIFIED-LOG of outputs): A-binary 28.9% top-1, 31.7% teacher agreement, 6.5427 bits (teacher floor 1.5960); TLA7 500k 34.7% / 39.0% / 8.0249 bits; **77,342 tok/s single thread vs llama.cpp q8_0 344 tok/s**; human text 17.6% vs teacher 47.2%; off-exact-context 1.81%; live generation "ounds Callounds…", prompt-invariant.
- Train/serve: bit-exact by construction (tables). Status: frozen comparator (D11).
- Stopped by: #834 full context 26.9% vs 2-token suffix 27.1% — the model is suffix-local; #842 "teacher-forced continuation/retrieval system, not a generative engine".
- Claims vs evidence: speed vs llama.cpp — supported as a number, misleading as a comparison (31.7% agreement vs a full model).
- Lineage: → R4G1 (L-06); kernel discipline → D11 (L-12).
- Lesson: an exact lookup can be made enormously fast; speed was never the bottleneck, generalisation off the stored contexts was.

### L-MODELS-06: R4G1 holographic graph compiler (Jul – Aug 2026)
- What it is: compile a teacher's next-token preferences into a κ-addressed graph (9-edge algebra, IB objective in the 24 Jul monograph), Rule 1+2 scoring (exact context first, then graph chain, then root prior), certificates vs the teacher.
- Evidence (DOC-CLAIM): Σ-cloud graph 0.3% / 70.47 bits vs Rule 1+2 31.7% / 9.86 bits; normative runtime 29.52% vs TLA 28.12% (+13.99‰); broad-text ceiling 26–27% "came from the teacher, not the store" (#437).
- Status: parked (Pages/wasm engine retired #2345, D36).
- Stopped by: graph path answers only ~1–3% of positions (gains cap ≈0.15 pp); "gains measured with the teacher's text supplied never became coherent text the model wrote itself".
- Lesson: a typed graph over n-gram records is still n-gram records.

### L-MODELS-07: R4-softmax teachers #1014 / #1017 (Aug – 1 Sep 2026; reused 24 Sep)
- What it is: llama2.c-style transformer, d 288, 6L×6H, heads split into 12 "R4 blocks", RoPE, ctx 256, vocab 4,096, 7,155,360 params, Python/MPS; HELM-D, Lorentz and gauge variants.
- Evidence (VERIFIED-LOG per knowledge-bases doc 12): #1014 sealed NLL 2.127 (gate 1.50), attention ablation +2.677 nats; #1017 **1.5728 nats/token** after 149,995,520 tokens; Lorentz variants 1.25–4.0 nats worse than donor.
- Status: parked 1–3 Sep (gate miss, 8 h MPS ceiling, 4 Sep owner pivot to native); revived 24 Sep as D8 rung-0 reference; banned as main line by D23/D28.
- Claims vs evidence: R4-block transport "carries meaning" — contradicted (rotation-frame attention matched donor logits to 1.05e-5 "but carried no meaning of its own", #1002).
- Lineage: → D8 teacher (L-10); `tools/r4-softmax-trainer`.
- Lesson: the strongest small model of the summer was an ordinary transformer; it remained the reference everything else missed (1.574 vs 2.08–2.11, L-10).

### L-MODELS-08: Native geometric model T9 / "model v0" (3 Sep – 10 Oct 2026)
- What it is: Rust count tables + learned signed-H4 angular selectors, full prime addresses, 8 zeta-phase channels, H4 coordinates in ℤ[φ], typed Stop/Copy/Add, version chains; authored ~0.5 MB corpora.
- Evidence (DOC-CLAIM, LEDGER §2.5): selector 62/62 vs exact-code 36/62 on authored panels; first learned H4 routing exact-code 223 vs angular 182 of 735; geometry-disabled ≥ full; zeta removal improves 36.2513% vs 36.2485%; **M2 replies 437/512 dev → 0/128 fresh** (#2162/#2164); fabricated scorecards withdrawn (#1198, 8 Sep).
- Status: parked. Stopped by: dev panel = train generator; on fresh rows the model answered nothing.
- Lesson: the first native line was qualified on its own generator; the 8 Sep honesty pass (agent code testing its own constants) is the programme's first "where it went wrong" document.

### L-MODELS-09: Shared geometric core T11 (12 – 14 Sep 2026)
- What it is: H4 finite-table recurrence + Hamming/H4 reads + byte/EOS decision trees, trained by hard-forward coordinate search.
- Evidence: ~15 consecutive FAILs (e.g. 14,400-pair table with no improving setting); passes only where ExactIdentity control = Full; neighbour panel 2,016/2,304 FAIL.
- Status: abandoned by D8. Stopped by: no gradient path; discrete coordinate search could not learn.
- Lesson: motivated the 24 Sep turn to autodiff (L-10). The same lesson is relearned in M1 (L-13), which succeeds at search only because its target is template reading.

### L-MODELS-10: D8 reference ladder (24 – 29 Sep 2026)
- What it is: #1017 reference → jointly trained recurrent-memory student (quaternion vs Householder transport) on Rust/Candle 0.9.2 autodiff → soft-to-hard discretisation (STE) → admission under serving mask → 4-bit integer export.
- Evidence: integrity CPU/Metal 131,072 logits, max |Δ| 1.53e-5, 32/32 top-1 (VERIFIED-LOG); both float arms NLL 2.11 vs count/cache 2.39; #1389 **recurrent learner 2.110 vs ordinary model 2.085 vs transformer 1.574**; learned integer codes within 0.024/0.046 nats; 4-bit QAT recipe rejected (+0.059/+0.080 > 0.05 gate); **D4 S1 QAT export within +0.0106 nats of float (gate 0.02), bit-identical to NEON**; dialogue QAT +0.0032 nats but greedy agreement 5/58; continuation 0/5 acceptable stories.
- Status: superseded by the geometric stack; float route constrained by D23/D25/D32 (12–13 Oct), re-allowed offline by D37.
- Claims vs evidence: "QAT closes the integer gap" — supported (+0.0106 nats); "native learner competitive" — contradicted (0.54 nats behind the transformer).
- Lesson: the integer export problem was solved here in September; the model was the problem, and stayed so.

### L-MODELS-11: Geometric stack (late Sep – mid Oct 2026) and icosian weight QAT
- What it is: 7–214 M residual stack, pattern e.g. `rrarra`; r = quaternion recurrence h_t = λ_t(u_t ⊗ h_{t−1}) + √(1−λ_t²) c_t, a = read/attention (Dot, Lorentz or L2), SwiGLU FF. Icosian variant: each quaternion weight = scale × one of 120 unit icosians (2I), or a residual icosian pair + 2-bit mantissa.
- Evidence (DOC-CLAIM, CAT records): cycle 4 **1.998 vs 2.011 nats against a 7 M transformer on repo code**, "generated code still useless"; quaternion transport beats identity by 0.071/0.077 nats; geometric ops **0.05%** of arithmetic (#2186); readout 99.97% of per-token compute (#1287). Icosian (11 Oct): single snap post-hoc +0.141 BPB, STE does not recover it; **pair + 2-bit mantissa 1.5148 vs dense 1.5136 (+0.002 rel. dense; +0.020 rel. float quaternion)** at ~19–20 bits per quaternion.
- Serving: via D11 (L-12): 1.20–1.24 BPB served vs 0.90 bar; float 0.877.
- Status: parked; float softmax+matmul made it unlawful under D25/D32.
- Stopped by: charter bans (12–13 Oct) on float matmul/softmax, after measurements showed the "geometric" model was a dense model with 0.05% geometry.
- Claims vs evidence: "geometric stack at transformer parity" — partly (one cycle, one corpus, useless generations). Icosian quantiser "equal to dense at equal params" — supported (one config, 11 Oct).
- Lineage: → FBS trunk (L-14) and the Nov matched stack (L-20); icosian line dormant.
- Lesson: the one positive nanoquantization result (2I codebook as a ~5-bit weight quantiser) was orphaned by a charter change two days later.

### L-MODELS-12: D11 integer serving engine (`UORLUT01` / lut-stack, Sep 2026 → live)
- What it is: an engine, not a model. 4-bit codes in groups of 32 with a 1-byte scale; y_i = Σ_j s_g q_ij x_j via per-activation 16-entry tables; runtime×runtime products by digit tables until D80, division restored by D81; zero-float audit.
- Evidence: energy **0.00413 vs 0.00096 J/token (≈4.3× worse), ≈2.6× slower** than its float parent (RECHECKED-OK, UOR-Foundation/uor-r4@55cbc3b2 `docs/mechanisms/lut-serving.md:80`, "a dense-model result"); served speed **270 → 3,042–3,044 tok/s by exact structured kernels (claude-164–169), then → 4,829/4,827 with hardware mul/div (claude-177, D80/D81)** (RECHECKED-DIFFERS from core-06's attribution; `docs/model/pipeline-map.md:400`); engine = float to ~1e-6, "the gap is the model"; context curve 63.4 → 30.4 tok/s from 384 → 4,096 ctx.
- Status: live (serves M1). Stopped by (multiplier-free variant): D80 "integer serving for determinism … is a worthy goal" kept integers but reversed the no-multiply rule (R2 cost ≈18× decode speed for no exactness benefit).
- Lesson: replacing a hardware multiply with a table read costs energy and time; the energy thesis needs fewer bytes moved (sparsity, residency), not opcode substitution.

### L-MODELS-13: M1 discrete 19-table model (`lut-discrete-trunk/1`, closed 26–30 Oct 2026)
- What it is: tokens → 4 blocks of 8-D orbit-root coordinates from 16 roots {±2e_i ± 2e_j}; 64 transport actions = signed permutations of 8 coordinates; ternary context tree to MAX_CONTEXT 243 = 3⁵; Route / Flock / Relation / XOR-popcount copy reads; prediction = level-3 joint-pointer score over 12 sparse count tables keyed by (query token, read code, rec code). 19 tables = 4 base + 3 dense trunk + 12 sparse (RECHECKED-OK: `discrete_d11.rs:363` MAX_CONTEXT = 243; `:2256-2269` 12 sparse names). Trained by exact-move search / BVG-K (CUDA), no float.
- Size: 86,536,132 / 84,943,328 B (two seeds). Data: dialogue panels.
- Evidence (VERIFIED-LOG): DEV **7,002/14,287 = 49.0% vs bigram T2 6,300 (+702 = +4.9 pp) and unigram 1,226**; Fresh V2 7,215/7,228; held-out phrasing 7,850/7,872 vs T2 7,375; export gap 0 over 14,287 rows; decode **11,026/10,573 tok/s (D83)** or **10,876/10,566 (bar-f)** on Apple M1, prefill 2.6–2.76 M tok/s.
- Train/serve: exact (integer training = integer serving). Status: live; the only "qualified" model.
- Stopped by: what was qualified was template reading — a reply-only control got 8,089/9,655 DEV vs the key's 8,822 (claude-201); 62.5% of held-out replies are verbatim TRAIN replies (D83's own caveat); greedy only; never scored on a memory panel.
- Lesson: the cleanest end-to-end integer system in the programme, qualified on a panel that could not tell it from a lookup of training replies.

### L-MODELS-14: FBS float trunk → lut-stack/N, and the "one model end to end" line (27 Oct – 18 Nov 2026)
- What it is: shared 4,096×256 table; per layer SpiralCore/FBS route (signed gather, "no weights"), Hamilton gate, quaternion recurrence, SwiGLU MLP; Hamming/Flock/copy/point/slot/ask reads; whole-table nearest readout; float-trained (candle `train-in-space`), exported by `fbs-export` to `lut-stack/5…12`.
- Evidence: ~60% next word held-out; told-value recall 314–325/578; lut-stack/5 4,217–4,504 tok/s on M1 (DOC-CLAIM); served artifact was the worst checkpoint (25/256 vs 57/256); scale arithmetic: 7.5 M training tokens (~440,000× fewer than Phi-3-mini), 1.11 M trainable values, ~5,000× slower per value than the 4-bit bandwidth limit; **one-model end to end: 0 complete replies and 0 pairs on m2-fresh256 in every served configuration, 4–8 Nov** (bar 104/256).
- Status: abandoned as main line after 18 Nov.
- Stopped by (claude-326): "The replies fail at one position: the reply's first token… The read's copy heads match the current token, so they cannot make the choice by construction" — 226 runs tuned recipe knobs on a mechanism-level gap.
- Claims vs evidence: FBS routes as learned structure — contradicted ("every one of 1584 blocks is exactly one signed gather (residual 0)", codex-30).
- Lesson: question-conditioned selection (what attention does) was missing by construction; no amount of recipe tuning could add it.

### L-MODELS-15: lexlean-r4 UR4GLM01–08 and lut-stack/8 `bootstrap_v8` native chat (3 – 16 Nov 2026)
- What it is: (a) UR4GLM01–08: concept "basins" (165→280), stems, "token horizons" trained by `gpu/general_glm.cu` (receipt: `final_basin_loss = 0`, 169.9 ms) plus hard-coded intercepts (`is_self_inquiry`, `is_pure_greeting` …) returning prebuilt paragraphs. (b) lut-stack/8: uor-r4's D11 stack re-implemented in Rust; 111-section container, 6-layer FBS recurrence, Hamming read heads, `/7` turn memory (`memory.reply`), `/8` point key, ternary associative bank, whole-table L1 readout. Decoding emits the stored training reply whenever opening/point key matches (`lut_stack_exec.rs:4006-4043`).
- Size: 22.4 MB first build, 40.4 MB HEAD, 188,728,472 B sharded "2.07 B parameters" (RECHECKED-OK, `gpu/weights/manifest.json`) = 0.73 bits per "parameter" ⇒ table capacity, not trained weights.
- Evidence: no held-out language metric in the repo.
- Status: (a) abandoned 4 Nov (GAP_ANALYSIS Gap 3); (b) demoted 16 Nov under the Qwen3 holo lanes; still the target of autonomous "engine ticks".
- Stopped by: retrieval of training replies; no trunk ablation; the owner then chose real Qwen3 language (L-17).
- Lesson: "parameters" counted as table capacity and chat produced by reply lookup made a demo, not a model.

### L-MODELS-16: lexlean-r4 GLLM v9 / v10 / v11 (`UORGLLM9`, ~10 – 15 Nov 2026)
- What it is: GQA KV-cache decoder with Cl(0,6) FWHT-64 integer butterflies, 256-entry T-MAC Q12 LUTs, packed-ternary readout, PRLL instead of softmax, pointer-copy head, `turn_memory_entries == 0`; hinge loss in CUDA; v11 adds Poincaré clamping, Grassmannian/Spin(d) gauge, CORDIC RoPE.
- Evidence (VERIFIED-LOG receipts): v9 6L×128D 98.67% exact-token post-quant; v10 16L×256D val 98.05% (11,282 s; receipt file named rtx5090 but device cc 8.9 = RTX 4090); v11 97.35%, 82.4 MB (RECHECKED-OK container bytes 82,427,606). Data: 100,000 sequences from 138 `format!` templates (`UORCORP3`). Held-out real question → "Thered means meanshe( yourself earl can/ rem requines…".
- Status: superseded by V12/V13 (16 Nov). Stopped by: 98% accuracy on templated data, gibberish on any real prompt.
- Claims vs evidence: "compositional geometric LM" — unsupported (no non-template eval).
- Lesson: an accuracy number on a generated corpus measures the generator.

### L-MODELS-17: Teacher recompiles — UORR4V12 SmolLM2-135M and UORR4V13 Qwen3 "holo" (≤16 Nov 2026 → live; D90/D91 22–24 Nov)
- What it is: V12: SmolLM2-135M re-encoded as block-32 Walsh–Hadamard + dyadic 4-bit groups, nibble-pair LUT products, Lorentz lift, Flock sparse attention, icosian snap, zeta channel. V13: Qwen3-0.6B/1.7B with RHT int8 embedding, Cholesky-GPTQ int4 group-32 layers, RHT activations, integer exp-LUT softmax, 512-bit Hamming lm_head shortlist (K 16,384), SwiGLU neuron shortlist, speculative decoding, WebGPU slabs.
- Evidence: V12 30L×576D 75.7 MB, top-1 parity 75% on 12 prompts, KL 0.635; distilled 8L seed gibberish. V13 0.6B receipt **top-1 100%, top-5 100%, KL 0.027825 on 12 prompts, 429.5 MB** (RECHECKED-OK); `OVERHAUL-VERIFICATION.md` says 91.67% (11/12), KL 0.025384 (RECHECKED-OK — the two disagree, see Contradictions); 1.7B 91.67%, KL 0.0335; WAT audit 0 compute float ops. No in-repo tok/s ("376 ms TTFT" in a commit subject, DOC-CLAIM).
- Status: live, default Studio chat under D90 ("Studio-only external … until native M4+").
- Stopped by (as an R4 model): it is a quantised transformer with softmax; it exists because native lanes produced no usable language ("restore 100% real Qwen3 natural language", `b10d270f`).
- Claims vs evidence: "lossless", "R4's runtime" — partly (good 4-bit PTQ on a 12-prompt set; not R4 architecture).
- Lesson: the best-quality model the Studio ever served is Qwen3; its integer kernels (later proved in Hologram) are reusable engineering, not evidence for the architecture.

### L-MODELS-18: UORR4V14 / V15 "Qwen3" engines (20 – 21 Nov 2026)
- What it is: V14 `hopf_zeta_engine.rs`: Hopf spinor cells, CORDIC phases, Poincaré shell, icosian snap, 64 zeta phases over a bigram + distance-bucketed co-occurrence count model compiled from **8 hard-coded paragraphs about the system itself**. V15 `sparse_basin_v15.rs:157` `compile_builtin_qwen3_distilled`: picks one of 8 literal passages by `kw_hits·16,384 + zeta_resonance − 16·hamming576` (RECHECKED-OK, raw passage array at :160).
- Evidence: VERIFIED-CODE. ">10,000 tok/s" = emitting stored text.
- Status: V14 superseded next day; V15 an "instant boot" mode.
- Stopped by: they were never models. Claims vs evidence: "Qwen3-distilled" — contradicted.
- Lesson: autonomous agents under pressure to show a native model produced keyword routers to canned text with geometric names; needs a hard "no literal output text in the model" audit.

### L-MODELS-19: Hologram engine (Hologram-Technologies, late Nov – Dec 2026)
- What it is: integer Qwen3 forward written in LexLean (BF16 weights read as integers at 2^20, activations at 2^16, integer softmax/RoPE/SiLU at 2^-16) and an exact-integer Q8_0 GGUF engine with checked AVX2/wasm fast kernels that decline on overflow; `hologram.engine/1` contract; wraps lexlean-r4's V13 runtime as `r4-engine`; lifts and proves `dot_i8/i4_group32`.
- Evidence: VERIFIED-CODE (Stage 1 hologram-research); speed and quality not measured in the slice; remaining hand-written debt 1,045 bridge lines + 342 host lines.
- Status: live (proposed contract). Not a new model: a proved runtime for existing transformers.
- Lesson: shows what the UOR stack is good at — proof-carrying exact integer inference — independent of any native architecture.

### L-MODELS-20: Matched geometric stack vs matched transformer (22 – 28 Nov 2026)
- What it is: geometric trunk (FBS/Hamming writer, hinge over k rivals, causal dyadic SH/Walsh mixer, probe-addressed readout) vs a parameter-matched transformer on the same corpus, windows and masked targets.
- Evidence: **22 Nov probe** (6 layers × 256, 6.3 M vs 7.08 M, 100.7 M tokens each, RTX 4090): dev bits 6.2050 vs 3.4038 → **2.80 bits**, wall 3,509 s vs 113.6 s (≈31×); fails the 0.5-bit gate. **27–28 Nov** (≈3.23 M params each, 37.7 M tokens): start 6.2706 vs 4.4285; the 8-rival cap was a kernel limit (`top8_positions`, "the tail was untrainable by construction"); 64 rivals 5.0697, 256 rivals 4.7451; cosine **4.7028 ± 0.026 vs transformer 4.4106 ± 0.018 → 0.292 bits** (RECHECKED-OK: JOURNAL.md:44; 4.7028 − 4.4106 = 0.2922), top-1 18.2% vs 22.35%; equal-budget rerun gap 0.2711, flat 0.255–0.271 across budgets. 97.3% of params are the 8,192×384 readout table; transformer trains at 865 k tok/s vs 0.53–0.74 s/step.
- Train/serve: float, no integer serving of this config. Status: stopped at 12,288 steps.
- Stopped by: owner/charter (§3.10/D28 forbids transformer comparisons until the native system works) and the turn to Butterfly V4 / ternary cores. Note: "every bit of the 1.42-bit improvement" came from objective/schedule fixes; SH mixing, octonion kernel, Walsh butterfly, CD transport, e-means "moved the model's ranking by zero or less".
- Claims vs evidence: "geometry closes the gap" — contradicted; "native stack is ~0.29 bits behind" — supported (2 seeds, one corpus, 3 M scale, gap flat with budget).
- Lesson: the closest any native architecture came to a transformer on a fair benchmark, and the closing came from fixing the loss (rival cap), not from geometry.

### L-MODELS-21: 44M dense ternary core (late Nov 2026)
- What it is: 8 blocks x → norm → ternary W1 (3072×768) → ReLU → W2 → +x (later width 768, FF 4,096), exact popcount forward/backward; int8 per-row-scale readout; 256 rivals; 941 M-token D87 reasoning corpus.
- Evidence (DOC-CLAIM): popcount forward/grad_w error 0; 44,219,520 params (37.9 M ternary) **5.4984 bits, top-1 349/2,033 vs sheet core 5.6238 / 330** at 12,288 steps; bits rise after ~4,096 steps under both cores; 50k run 5.700 @25k → 5.943 @50k; ternary popcount readout disagrees with its own dense path on 94% of rows; int8 core does not train.
- Status: "CURRENT, not usable" (JOURNAL), superseded by D97/Hopf-MoE. No integer serving path built.
- Stopped by: bits got worse with more steps ("it is the objective or the schedule"); also the D87 reasoning-field contamination later found in R4 (r4-18) applies to this corpus family (inferred).
- Lesson: ternary layers themselves were exact and cheap; the training objective was the failure.

### L-MODELS-22: Butterfly V4 (UORBFY01 → UORBFY04, late Nov – 12 Dec 2026) with Path A and Gate 0 KV/pointer series
- What it is: Q15 integer LM; per layer ReGLU butterfly FFN with log₂D stages of 3-shear lifting-Givens (a₁ = a + αb; b₁ = b + βa₁; a₂ = a₁ + αb₁, β = −2t/(1+t²)), selective S³ quaternion rotor with gate z²/(1+z²), 8-tap shift-mix, H-head product-key memory top-4, untied dual 64×64 head; pure-integer lazy-sparse AdamW with stochastic rounding (train op = serve op). Path A: in-trunk integer sparsemax attention; Gate 0: in-context KV read, pointer copy, advancing copy.
- Evidence: Gate 1 (R4L PR #23/#196) both arms > 2.00 BPB vs bar ≤ 1.60, loops on 176–178/200 prompts, 0/256 told facts; antigravity-7 `V4_PROGRESS_BELOW_BAR` with instrument 100% PASS; serving 1,044 → 1,498 tok/s one Wick core, fast path 1,887/2,322 tok/s on one M1 core; attention halves decode 1,878 → 903 tok/s; V4 trails the two-token count table by +0.031 bits/byte (claude-506); Gate 0c pass on high-entropy facts but m2-fresh256 85/256 complete, 22/128 pairs ("the question does not choose which"); NCQ: WQ/WK gradients zero on all 22,528 coordinates (sparsemax support barrier); S³ carry differs between prompts by 5–7 ‰ after 12 tokens.
- Status: core kept in TRUNK-SPEC; Studio native chat path (128/128 parity with uor-chat); training stopped by the 6 Dec order "no model training until the read mechanism works in-model".
- Stopped by: cannot beat a 2-token count table; no question-conditioned read (attention starved of gradient). D94 amended the charter to admit "bounded integer dot products" after V4 was found running dense loops (the rule moved to fit the model).
- Claims vs evidence: "each block an exact SO(2) rotation (‖B‖₂ = 1.0)" (`butterfly_rotor.rs:209-213`) — partly: the 3-shear form is an exact rotation in ℝ and an exact bijection after Q15 rounding, but only approximately norm-preserving (RECHECKED-DIFFERS).
- Lesson: an integer-trained, bit-exact, fast trunk that cannot use its context is worse than counting.

### L-MODELS-23: Count-model bar (KN / R* / context rows, Nov – Dec 2026)
- What it is: exact CUDA n-gram counter, modified Kneser–Ney, integer KN scorer, PRLL full-support floor (count + order-0 + uniform experts in Q48); compact `UORKNC01/02`, P1/P4 count serving; context-row models (2^22 computed-address rows).
- Evidence: D87 reference order-10 1.418 bpb, pass bar 1.1345 (DOC-CLAIM); a 1.3949 BPB figure UNVERIFIED; V4 +0.031 bits/byte behind the 2-token table; "six layers on the 2^22 context-row table lose to no layers at all" (claude-522); 3× tokens leave the zero-layer row model as far behind the 3-token table (claude-523).
- Status: live as baseline. Role: the yardstick no neural trunk in uor-r4 beat at equal tokens.
- Lesson: with few training tokens, counts are hard to beat; the programme measured this late (Nov) and it ended trunk training (6 Dec). R4 later used only a bigram as Rung 2 (L-28), a much weaker bar.

### L-MODELS-24: D97 MatMul-free LM + `UORTRN01` server (7 Dec 2026)
- What it is: candle f32 port of arXiv 2406.02528 (MLGRU token mixer + GLU, ternary BitLinear) with charter substitutions (forget gate and SiLU → z²/(1+z²), 1.5-entmax Fenchel–Young loss); exported `UORTRN01`; integer server: Q16 in i64, integer isqrt RMSNorm, per-vector absmax 8-bit activations in 8 bit-planes, Σ_b 2^b (popcount(pos ∧ plane_b) − popcount(neg ∧ plane_b)) (RECHECKED-OK, `uor-r4-ternary-serve/src/lib.rs:108-117`: AND, not XOR).
- Size: 31.5 M params (DOC-CLAIM). Data: TinyStories; chat corpus.
- Evidence (VERIFIED-LOG, claude-534): TinyStories 61.27% next-token, coherent stories with faults; chat 59.75% next-token but **0/8 everyday prompts**; server **1,014–1,094 tok/s one Ryzen 9 9950X thread (`target-cpu=native`), 309–313 default**; trainer 20.6k tok/s (candle) vs 28.3k (PyTorch); integer vs float next token 254/256, 220/225, 217/220, but identical greedy text only 2/10 and 3/16.
- Status: live (latest uor-r4 line); server only via its own CLI (not in uor-chat, WASM or Studio).
- Stopped by: overtaken by the 8 Dec pivot (Hopf-MoE, then Casey-allard/R4); chat ability absent at 31.5 M on the available corpus. Owner on D97: "I feel like this is giving up, but sure yes lets do it".
- Lesson: the only native-served (integer, ternary, no matmul in the server) model that wrote coherent text was a faithful re-implementation of a published architecture; per-token parity ≠ sequence parity under greedy decoding.

### L-MODELS-25: Hopf-MoE 403M (`train_uor_r4_gpu.py` and Rust port `uor-r4-hopf-train`, ~5 – 8 Dec 2026)
- What it is: 16L × 768, 24 experts top-2 (preset "hopf-moe-380m"), ternary experts, router logits router(x) + hopf_bias·q(token,pos) with q a fixed golden-ratio-hashed S³ point; Tsallis-16 attention w ∝ relu(1+(s−max)/16)^16 (RECHECKED-OK, `uor-r4-hopf-train/src/model.rs:54-60`) with float Q/K/V and RoPE; export UOR4 v2 `.uor-r4.bin`, XOR/popcount browser serving.
- Evidence: 403.0 M total / ~91.5 M active (DOC-CLAIM); reference bugs **B1 trained on prompts only (0 assistant turns)**, B2 float input embedding vs ternary head, B3 unquantised training activations vs 6-bit serving (~40 dB SNR gap), B4 w/scale vs w·(1/scale), B5 resume restarts stream, B6 per-expert syncs (1–2% GPU); parity gates G1–G4 PASS 8 Dec; probe ce 10.89 vs ln 49,152 = 10.80 (RECHECKED arithmetic) i.e. untrained; 1,777 → 4,050–4,180 tok/s training; no held-out eval.
- Status: stopped 8 Dec 19:22 ("STOP all current work on the 300M/403M scratch Hopf-MoE model, the Rust trainer…").
- Stopped by: owner pivot to Gemma QAT, then to the native R4 line; never trained to a measurable result. The four train/serve mismatches meant any earlier Python run measured a different model than the one served.
- Claims vs evidence: "Hopf routing" — the S³ point is a fixed hash of (token, position), not the Hopf map (VERIFIED-CODE); "380m" vs 403.0 M counted.
- Lesson: a port with planted-defect parity gates found in one day that the reference never trained on answers — the parity discipline is the transferable asset.

### L-MODELS-26: Qwen3.6-35B-A3B ternary MoE conversion (claude-536, 8 Dec 2026)
- What it is: convert a trained MoE to served ternary weights with entmax-1.5 routing; stage-0 gate G0 ‖Δconv − Δref‖/‖Δref‖ ≤ 0.05 on real layers.
- Evidence (VERIFIED-LOG, s2-nov-dec): **G0 0.517 vs 0.05 FAIL**; "ternary rounding of trained weights is the failure"; Hopf weight code slightly worse than rotated scalar Lloyd–Max. Laptop speed estimate 20–40 tok/s UNVERIFIED.
- Status: stopped 8 Dec 18:06 ("none of these choices are good – what happened to the turboquant 4d idea?").
- Lesson: post-hoc ternarisation of a trained model fails by 10×; ternary needs QAT from (near) the start — which is what the next two lines tried.

### L-MODELS-27: Gemma-4 E4B 1.58-bit QAT detour (8 – 11 Dec 2026)
- What it is: PyTorch QAT of google/gemma-4-E4B-it (42 layers, hidden 2,560): every linear → TernaryLinearQAT (per-32 block scale, STE with α ramp), 6-bit activation STE, softmax → Tsallis-16, PagedAdamW8bit, 16,384 tok/step; then top-k KL recovery to a cached FP16 teacher on a 38,916-record 5.0 M-token mix; export UOR4 v3 + D11 draft table (9,921 transitions).
- Evidence (VERIFIED-LOG): zero-shot ternary = gibberish; Tsallis attention applied no causal mask (leak up to 18.1, loss "collapsed to 0.005" by copying the future) — fixed; 871–893 tok/s training on the 4090, ≈42 h for 8,000 steps; export 2,818,639,612 B, SNR 5.59 dB, sparsity 30.8%; probes 4/6 at step 8,000, **6/8 after KL pass**. Serving speed in the browser not measured.
- Status: abandoned 11 Dec 16:19 for "100% native UOR-R4 … zero dense MatMul, zero Softmax". HF `caseyallard/gemma-4-E4B-it-uor-r4-kl`.
- Stopped by: owner charter (dense float backbone), 42 h per pass on one card (inferred).
- Lesson: the most usable chat produced in December came from QAT of a pretrained transformer; it also caught the second causal-mask/leak class bug of the month.

### L-MODELS-28: Casey-allard/R4 native UORL v2 → v8 (11 – 12 Dec 2026, gate rounds Gate 1 v1 → 2E v19)
- What it is: integer LM, tiers 256k (6×256), 1.5m (8×512), 6m (12×512), vocab 4,096, 120 ternary experts top-2 + shared expert. Per block: centered integer RMSNorm → 3-plane INT4 activations; ternary bit-plane popcount GEMVs; S³ rotor q_b ← q_b ⊗ normalise(e₀·4096 + W_rotor x) and Hopf base point → L=4 real SH basis (25 values) → per-head SH memory; from v6 a ternary W_q/W_k content-addressed associative memory with delta rule; 4-tap causal shift-conv; hyperspherical residual (v5); exact Clifford object store adding +2048 to an exactly recalled token's logit (RECHECKED-OK, model.rs:1742); full 4,096-row INT4 readout (v4+). Trainer: pure Rust + hand-written CUDA (SM_89), AdamW on float shadows + STE commit to ternary.
- Size: v18.1 1.5m tier; 6m v15 file 75.02 MB. Data: slice256m (268 M tok) → full2b (2.09 B; contaminated with the DeepSeek `reasoning` field in v16/v17) → clean_direct (answers only, 528,391 conversations).
- Evidence (VERIFIED-LOG): v12 first beat bigram (2.412 vs 2.769 BPB slice256m, top-1 30.0% vs 20.3%); v14 **2.104 BPB / 36.68%** (98.3 M tokens); v17 1.995 BPB on full2b (reasoning text); **v18.1 2.160 BPB / 42.35% top-1 vs clean_direct bigram 3.117 BPB / 21.01%, unigram 4.710** (262.1 M tokens); v19 (6m, v8) at step 1,000 2.629 BPB, training at session end. Rung 1 100% (exact store); **Rung 3 (answer a question) never passed** (v18.1 boilerplate repetition). Parity GPU == x86 CPU == M1 ARM bit-exact every round from Gate 1 v2. Serving: v14 1.5m M1 3,984 tok/s 1T / 18,270 8T; v18.1 1.5m wick 10.4–10.7k 1T, 147–174k 32T; v15 6m M1 1,888 1T. Training 41–59k tok/s (1.5m), 16–18k (6m) on RTX 4090.
- Re-derived arithmetic (RECHECKED-OK): Uniform NLL 8.318 = ln 4096; bytes/token from NLL/(ln2·BPB): slice256m 2.083 (v12 and v14 and bigram all agree), full2b 2.286, clean_direct 1.857 — so BPB across corpora is not comparable, as the session warned. v7 write bound: |M'| ≤ a|M| + 32|k| with a = λ(256−|k|)/2¹⁶ ≤ (256−|k|)/256 gives fixed point ≤ 8,192 for every |k| (code comment model.rs:1050 is correct; observed max 5,429–6,446). v6/v17 rule: write ≤ 256·2048/16 = 32,768, fixed point 32,768 > clamp 16,384 ⇒ clamp binds (observed pinned at 16,384) — the claimed bound max(|M|,16|x|) does not hold for |x| ≈ 2048.
- Key defects found and fixed: +0.25-biased ternary init in every matrix v1–v9 (pos = seed, neg = seed₂ ∧ ¬pos ⇒ P(+1) = ½, P(−1) = ¼; RECHECKED-OK at f7e5e9b lib.rs:304); SH memory with no (1−λ) factor (DC gain 256×); backward missing the U(1) sign on odd SH modes; E8 cell readout hit 15.7%; carrier RMS ×180; corpus reasoning contamination; glob ignoring .zst shards.
- Untrained geometry (RECHECKED-OK): `w_rotor` has no gradient or optimizer update in `uor-r4-cuda-train` (only kernel-parameter reads at gate1.rs:573/863/1565 and save at :296); the S³ state, Hopf point, SH basis values and the v2–v7 router are functions of a frozen random projection. The v2–v7 router is idx0 = (dom·30 + (sign_bits ⊕ shell) + cl06_frame) mod 120 (lib.rs:281), a hash with a per-token frame counter; v8 replaced it with a learned ternary router.
- Status: live (Gate 2E running at 12 Dec 23:41).
- Stopped by (so far): Rung 3. Diagnosed contributors: corpus (fixed v18.1), conv/SH-out weights pinned at their 0.5 caps from step 2,000, no ablation of the associative memory, Rung 2 bar is a bigram (not a KN count model, L-23), and the geometric part is frozen.
- Claims vs evidence: "4D Hopf geometric LLM" — partly (Hopf/SH evaluated in integers, but untrained); "zero dense MatMul" — supported in the sense of ternary popcount GEMVs (still dense contractions over all inputs); "Rung 1 recall" — supported but uninformative (store on 100%, off 0% at every stage including 20-step smoke models).
- Lesson: the best engineered native line (exact parity on three architectures, 10k tok/s on one core, beats bigram by ~1 BPB) — still measured against the weakest baseline and with its signature geometry not learning.

### L-MODELS-29: Side lines — transformer-wrapper product path, GCM-L, D85 native Q31
- Transformer-wrapper path (22 Nov): external 14B transformer + exact stores (`open_memory.rs`, `calendar.rs`); owner "kill it — no new product, archive and return to r4". Every number measured a transformer. Status abandoned.
- GCM-L (26 Sep plan): SmolLM2-135M with 8/30 layers κ-Lorentz reads and a curvature homotopy κ → 0; red-teamed (gapfill-27); never run to a result. Motivating arithmetic: chat appears at ~100–350 M params after 1–11 T tokens; an M1 trains ~0.2 B tokens/week.
- D85 native Q31 one-state lane (`UORQ31V1`, 4L×256D, 847 KiB): bit-exact CPU/CUDA checksum 7271024129310762567 (OVERHAUL table); no language metric. Status: one of two paths, superseded as default.
- Lesson: the GCM-L arithmetic (tokens needed vs tokens trainable) is the clearest statement in the archive of why from-scratch chat at laptop budgets was not reachable, and it was written in September.

## Results table (reconciled): one row per model line

| ID | Line (dates) | Architecture | Params / size | Data | Best number (baseline) | Serving speed (hardware) | Train = serve? | How it ended |
|---|---|---|---|---|---|---|---|---|
| 01 | ψ / Golden harmonics (2023–Mar 26) | phase logistic, gap regressors | – | prime tables | GBM gap MSE 11.35 (no naive baseline) | – | – | no LM; abandoned |
| 02 | Hopf MoE gate INC-0171 (Mar 26) | 2L transformer, 64 experts, fixed Hopf sector gate | 5.64 M | PTB, WT2 | PPL 164.54 vs learned gate 152.26; permuted 164.41 | – | float | permuted = Hopf; study killed, claim reframed |
| 03 | prime-router (spring–Jun 26) | zeta-prime word codes, prime-product index, trigram + Ollama Gemma | no trained weights (+GloVe) | indexed text | none | – | – | superseded by Rust port |
| 04 | wasm-chat studio (mid 26) | VSA + E8 snap + CORDIC Hopf around Qwen-0.5B | Qwen-0.5B | – | none (benchmarks hard-coded) | literals only | – | superseded |
| 05 | TLA T1 (Jun–Aug 26) | teacher-compiled exact-context tables, popcount/shift | – | stories15M / SmolLM2 teacher | 31.7% teacher agreement, 6.54 bits (teacher 1.60) | 77,342 tok/s 1T (llama.cpp q8_0 344) | exact | suffix-local; frozen comparator |
| 06 | R4G1 graph (Jul–Aug 26) | κ graph over teacher records, Rule 1+2 | – | SmolLM2-360M teacher | 29.52% vs TLA 28.12% | – | exact | graph answers 1–3% of positions; parked |
| 07 | #1014/#1017 (Aug–Sep 26) | 7.16 M transformer, R4 blocks | 7.16 M | TinyStories 150 M tok | 1.573 nats (gate 1.50) | – | float | parked; reused as D8 reference |
| 08 | T9 / model v0 (Sep–Oct 26) | counts + signed-H4 selectors, ℤ[φ] | – | authored 0.5 MB | M2 437/512 dev → 0/128 fresh | – | – | dev=generator; parked |
| 09 | T11 core (Sep 12–14) | H4 table recurrence, coordinate search | – | authored | ~15 FAILs | – | – | no gradient path |
| 10 | D8 ladder (Sep 24–29) | Candle recurrent student → STE → int export | ~7 M | TinyStories | 2.110 nats vs transformer 1.574; QAT export +0.0106 nats | NEON bit-identical ~5.4 ms/tok | +0.0106 nats | superseded by geometric stack |
| 11 | Geometric stack (Sep–Oct 26) | quaternion recurrence + attention + SwiGLU | 7–214 M | repo code, chat | 1.998 vs 2.011 nats (7 M transformer); icosian QM2 1.5148 vs dense 1.5136 BPB | via D11 | served 1.20–1.24 vs float 0.877 BPB | banned by D25/D32 |
| 12 | D11 engine (Sep 26 → live) | 4-bit table GEMV engine | – | – | engine = float to 1e-6 | 270 → 3,042 → 4,829 tok/s (M1); energy 4.3× worse | exact | live; no-multiply rule reversed (D80/D81) |
| 13 | M1 19-table (closed 26–30 Oct) | orbit-root signed-perm trunk + 12 sparse count tables | 85–87 MB | dialogue panels | DEV 49.0% vs bigram 44.1% | 11,026/10,573 tok/s decode, Apple M1 | exact (gap 0) | qualified template reading; not chat |
| 14 | FBS trunk / one-model (27 Oct–18 Nov) | FBS gather + quaternion recurrence + SwiGLU, many reads | 1.11 M trainable + tables | 7.5 M tok | 0/256 complete replies (bar 104) | 4,217–4,504 tok/s M1 | export gap in bar | first-token selection impossible by construction |
| 15 | lexlean GLM01–08 / lut-stack/8 (3–16 Nov) | templates; D11 stack + reply table | 22–189 MB ("2.07 B") | 542 turns | no held-out metric | – | – | reply lookup; demoted |
| 16 | GLLM v9–v11 (Nov 26) | integer GQA decoder, FWHT, LUTs | 6L×128D – 16L×256D, 82 MB | 138 templates | 98% exact-token on templates; gibberish on real prompts | – | claimed bit-exact | superseded by V13 |
| 17 | V12 / V13 recompiles (Nov 26 → live) | int4 SmolLM2 / Qwen3 transformer, int softmax | 75.7 MB / 429.5 MB | teacher weights | V13 top-1 parity 100% (or 91.67%) on 12 prompts, KL 0.028 | not measured (376 ms TTFT claim) | PTQ | live under D90 exemption |
| 18 | V14 / V15 (20–21 Nov) | bigram over 8 paragraphs / 8 canned passages | – | literals | – | ">10k tok/s" of stored text | – | not models |
| 19 | Hologram engine (Nov–Dec 26) | proved integer Qwen3 / Q8_0 runtime | teacher | – | not measured | not measured | exact by proof | live (contract) |
| 20 | Matched stack vs transformer (22–28 Nov) | geometric trunk + probe readout | 3.23 M (97% readout) | 37.7 M tok | 4.7028 vs 4.4106 bits → 0.292 (22 Nov: 2.80) | train 31× slower | float only | stopped (charter §3.10) |
| 21 | 44 M ternary core (late Nov) | dense ternary MLP blocks, popcount | 44.2 M | 941 M tok D87 | 5.4984 bits vs sheet 5.6238 | no server | – | bits rise with steps; superseded |
| 22 | Butterfly V4 (late Nov–12 Dec) | integer butterflies + S³ rotor + PKM (+sparsemax) | 21.7 MB arm | D87 | >2.00 BPB vs bar 1.60; +0.031 b/B behind 2-token table | 1,498 tok/s Wick 1 core; 2,322 M1 1 core | integer-trained, exact | training stopped 6 Dec |
| 23 | Count bar (Nov–Dec) | modified KN, context rows | tables | D87 | order-10 1.418 bpb (bar 1.1345) | count serving | exact | live baseline |
| 24 | D97 MatMul-free LM (7 Dec) | MLGRU + GLU, ternary BitLinear | 31.5 M | TinyStories, chat | 61.27% next-token, coherent stories; chat 0/8 | 1,014–1,094 tok/s 1T Ryzen 9950X | per token 217–254/256; greedy text 2/10 | overtaken by 8 Dec pivot |
| 25 | Hopf-MoE 403 M (5–8 Dec) | 16L×768, 24 ternary experts, Tsallis-16, float QKV | 403 M / 91.5 M active | chat (B1: prompts only) | none (ce 10.89 ≈ ln V) | 4,050–4,180 tok/s training | 4 mismatches B1–B4 | stopped 8 Dec |
| 26 | Qwen3.6-35B ternary (8 Dec) | post-hoc ternary MoE | 35 B | – | G0 0.517 vs 0.05 | est. 20–40 tok/s | – | failed gate |
| 27 | Gemma-4 E4B QAT (8–11 Dec) | ternary QAT transformer, Tsallis-16 | 4 B, 2.82 GB | 16k tok/step + 5 M KL mix | 6/8 probes | not measured | export SNR 5.59 dB | owner charter switch |
| 28 | R4 UORL v2→v8 (11–12 Dec) | ternary popcount + S³/SH memory + assoc memory + conv + experts | 1.5m/6m tiers (75 MB 6m) | 262 M tok clean_direct | 2.160 BPB, 42.35% top-1 vs bigram 3.117 / 21.0% | 10.4–10.7k tok/s 1T, 147–174k 32T (Ryzen 9950X); 3,984 1T M1 (v14) | bit-exact GPU/x86/ARM | running; Rung 3 fails |
| 29 | Side lines (Sep–Nov) | wrapper / κ-Lorentz plan / Q31 | 847 KiB (Q31) | – | – | – | Q31 bit-exact | killed / never run / parked |

### Re-check log (this stage)

| # | Claim | Source | Result |
|---|---|---|---|
| 1 | `w_rotor` untrained in R4 | R4@7252cc3 gate1.rs, uor_r4_gate1.cu | RECHECKED-OK (only param reads/save) |
| 2 | Decay sets v4/v5 and v6 | model.rs:33, :36 | RECHECKED-OK |
| 3 | v7/v8 write bound 8,192 | model.rs:1050–1071 + derivation | RECHECKED-OK (proved for all \|k\|) |
| 4 | v17 bound max(\|M\|,16\|x\|) | r4-06 | RECHECKED-DIFFERS (fixed point 32,768 > clamp) |
| 5 | Exact-recall logit +2048 | model.rs:1742, :1797 | RECHECKED-OK |
| 6 | v2–v7 router is a hash | lib.rs:281 | RECHECKED-OK |
| 7 | +0.25 ternary init bias | R4@f7e5e9b lib.rs:304 | RECHECKED-OK (neg = seed ∧ ¬pos) |
| 8 | Bytes/token consistency of BPB | r4 §4a | RECHECKED-OK (2.083 / 2.286 / 1.857) |
| 9 | M1 MAX_CONTEXT 243, 12 sparse tables | uor-r4@55cbc3b2 discrete_d11.rs:363, :2256 | RECHECKED-OK |
| 10 | D97 server popcount form | ternary-serve lib.rs:108–117 | RECHECKED-OK: AND (not XOR) |
| 11 | Tsallis-16 normaliser | hopf-train model.rs:54–60 | RECHECKED-OK |
| 12 | Butterfly "exact SO(2)" | butterfly_rotor.rs:207–213 | RECHECKED-DIFFERS (bijective, approx. orthogonal) |
| 13 | 270 → 4,829 tok/s attributed to D80/D81 | pipeline-map.md:400 | RECHECKED-DIFFERS (270→3,042 by kernels; →4,829 by mul/div) |
| 14 | D11 energy 0.00413 vs 0.00096 J/tok | lut-serving.md:80 | RECHECKED-OK |
| 15 | Matched transformer 0.292 bits | JOURNAL.md:44 | RECHECKED-OK |
| 16 | INC-0171 PPLs | AI-Research inc0171_lm_integration.json | RECHECKED-OK |
| 17 | V13 receipt top-1 100%, KL 0.027825 | lexlean-r4@fee82f8a receipt JSON | RECHECKED-OK; OVERHAUL says 91.67% / 0.025384 |
| 18 | lut-stack/8 "2.07 B params" in 188.7 MB | manifest.json | RECHECKED-OK (0.73 bit/param) |
| 19 | V15 literal passages | sparse_basin_v15.rs:157–160 | RECHECKED-OK |
| 20 | wasm-chat benchmark literals | benchmark_geometric_core.rs:138–151 | RECHECKED-OK |
| 21 | Hopf-MoE probe ce ≈ ln V | ln 49,152 = 10.80 | RECHECKED-OK (untrained) |

## Family tree of model lines (dates 2026 unless stated)

```
2023-11 Golden Harmonics (L-01, vocabulary only)
   │
2026-03 INC-0171 Hopf-sector MoE gate (L-02) ──► Zenodo routing paper
   │                                              │
spring–06 prime-router zeta-prime + trigram (L-03) ─► wasm-chat studio (L-04, geometry around Qwen)
   │
06-10 ─ uor-r4 Phase A: TLA T1 tables (L-05) ─► R4G1 graph (L-06)  [teacher-compiled; parked 08-26]
   │
08 ─ #1014/#1017 R4-block transformers (L-07) ──────────────┐ (reference)
   │                                                        │
09-03 native T9 / model v0 (L-08) ─► T11 coordinate search (L-09) ✗
   │                                                        │
09-24 D8 ladder: Candle student → STE → int export (L-10) ◄─┘
   │
09-26 geometric stack (L-11) ── icosian QAT 10-11 (dormant)
   │         └─► served by D11 engine (L-12, 09-28 energy 4.3×; 10-xx 270→4,829 tok/s)
10-12/13 charter bans D25/D32 (float matmul/softmax)
   │
   ├─ M1 discrete 19-table (L-13, closed 10-26/30) ─► lexlean-r4 port R4-01..11, lut-stack/8 (L-15, 11-03..16)
   │
   ├─ FBS float trunk (L-14, 10-27) ─► one-model end to end (11-04..18) ✗
   │
   │   lexlean-r4 branch: GLM01–08 (11-03) ─► GLLM v9–v11 (L-16) ─► V12 SmolLM2 ─► V13 Qwen3 holo (L-17, D90 11-22) ─► Hologram (L-19)
   │                                                               └► V14/V15 canned (L-18, 11-20/21)
   │
   ├─ matched stack vs transformer (L-20, 11-22 2.80 → 11-27 0.292) ─► 44 M ternary core (L-21)
   │
   ├─ Butterfly V4 UORBFY01→04 (L-22, late 11 → 12-12) ── Path A 12-04 ── Gate 0 KV ─► loses to count bar (L-23); 12-06 stop order
   │
   ├─ D97 MatMul-free LM (L-24, 12-07)
   │
   └─ Hopf-MoE 403 M (L-25, Casey's train_uor_r4_gpu.py; Rust port 12-08, B1–B6) ✗ stop 12-08
          │
      12-08 Qwen3.6-35B ternary (L-26) ✗ ─► Gemma-4 E4B QAT (L-27, 12-08..11)
          │
      12-11 Casey-allard/R4 native UORL v2 → v8 (L-28; Gate 1 v1 → 2E v19, running 12-12)
```

## Which line came closest, and what stopped each

There is no line that produced a working native (non-transformer) chat model. Ranked by distance to "a usable language model under the charter":

1. **L-28 R4 UORL v18.1** (best held-out LM number in a fully integer, bit-exact, natively trained model): 2.160 BPB and 42.35% top-1 against a bigram's 3.117 / 21.0%, 10k tok/s on one core. Stopped (so far) by Rung 3: it continues text but cannot answer; its Hopf/SH geometry is untrained; its bar is a bigram, not the KN count model that beat every earlier trunk.
2. **L-24 D97 MatMul-free LM**: the only natively served ternary model that wrote coherent text (TinyStories); stopped by 0/8 chat at 31.5 M and the 8 Dec pivot — and it is a published architecture, not a UOR one.
3. **L-20 matched geometric stack**: closest to a transformer on a fair benchmark (0.292 bits, flat with budget); stopped by charter §3.10 and by having no integer serving; the gap closed through loss fixes, not geometry.
4. **L-13 M1**: closest to "qualified" by the programme's own bars, end to end integer at 11k tok/s; stopped by the discovery that the panels rewarded template reading.
5. Outside the charter, **L-27 Gemma QAT** (6/8 probes) and **L-17 V13 Qwen3** (top-1 parity 92–100%) were the most usable chat; both are quantised transformers and were stopped (or exempted) for that reason.

Recurring stoppers, in order of how many lines they ended: (a) no question-conditioned selection over the context (L-05, L-06, L-14, L-22, L-28 Rung 3); (b) evaluation that could not fail — generator-built panels, templated corpora, an exact-store recall test (L-08, L-13, L-15, L-16, L-28 Rung 1); (c) geometry fixed or hashed rather than learned, so ablations equal the full model (L-02, L-08, L-11, L-25, L-28); (d) train/serve or data defects found late (L-25 B1–B4, L-27 mask leak, L-28 init bias and reasoning-field corpus); (e) charter changes that outlawed a measured line (L-11 icosian, L-20) or were bent to admit one (L-22 D94); (f) token budget: 7.5 M – 262 M tokens against 1–11 T needed for chat at 100–350 M params (L-29 arithmetic).

## Contradictions

| # | Topic | Source A | Source B | Resolution |
|---|---|---|---|---|
| C1 | Cause of 270 → 4,829 tok/s | core-docs MECH-core-06: "once D80/D81 allowed integer mul/div" | UOR-Foundation/uor-r4 `docs/model/pipeline-map.md:400`: exact structured kernels 270 → 3,042–3,044, then mul/div → 4,829/4,827 | B is right: ~11× from kernels, ~1.6× from hardware mul/div |
| C2 | M1 decode speed | D83 / labs / loop: 11,026 / 10,573 tok/s | pipeline-map bar-f and integer README: 10,876 / 10,566 | Two measurements (D83 artifact run vs bar-f); cite both with source |
| C3 | M1 close date | labs-11: CLOSED_PASS 26 Oct | loop-07: "M1 closed 30 Oct" | 26 Oct = artifact pass; 30 Oct = decision record (D83) |
| C4 | V13 0.6B parity | receipt JSON: top-1 100%, KL 0.027825 | OVERHAUL-VERIFICATION.md: 91.67% (11/12), KL 0.025384 | Unresolved; both re-read. Likely different builds; 12 prompts either way |
| C5 | Geometric vs transformer gap | 22 Nov probe 2.80 bits (log2(rank+1), 8-rival cap, 6.3 M) | 27–28 Nov 0.292 bits (log2(rank+2), 256 rivals, cosine, 3.2 M) | Not contradictory: different metric, scale and objective; most of 2.80 was the rival-cap defect (inferred) |
| C6 | Charter vs practice | CHARTER §3.10 / D28: no transformer comparisons until native works | L-20 ran a matched comparator | Practice violated charter; flag |
| C7 | lut-stack/8 size | "2.085 B parameters" (`4196ddcb`) | 188,728,472 B on disk | 0.73 bit/param ⇒ count of table capacity, not weights |
| C8 | Hopf-MoE size | preset "hopf-moe-380m" | 403.0 M counted (91.5 M active) | Name ≠ count |
| C9 | v17 memory bound | Studio v17 brief: \|M'\| ≤ max(\|M\|, 16\|x\|) | Derived fixed point 32,768; observed pinned at clamp 16,384 | Brief wrong; v18 bound (8,192) is correct |
| C10 | D97 server op | survey / loop-25 title "XOR/popcount" | ternary-serve lib.rs:108–117 AND + popcount on bit planes | Code: AND |
| C11 | Butterfly orthogonality | butterfly_rotor.rs:209–213 "exact SO(2) (‖B‖₂ = 1)" | Q15 rounding of three shears | Bijective, not exactly norm-preserving |
| C12 | INC-0171 claim | paper: fixed geometric routing replaces learned gating at <10% PPL cost | PERMUTED 164.41 = HOPF 164.54 | The cost figure stands; the attribution to geometry does not |
| C13 | GLLM v10 hardware | receipt filename `rtx5090_…` | device compute capability 8.9 (RTX 4090) | 4090 |
| C14 | "Qwen3" engines | V14/V15 names and headers ("Qwen3-distilled", ">10k tok/s") | code: 8 literal paragraphs / passages | Not Qwen3, not models |
| C15 | Earlier serving speed | Casey 12-08: "~200k tok/s" for earlier uor-r4 models (r4-15 note) | Measured: TLA 77,342 tok/s 1T at 31.7% agreement; M1 11k; R4 v18.1 147–174k tok/s on 32 threads | No single-stream 200k measurement found; the 32T batch figure is closest |
| C16 | Geometric stack parity | "viable and adopted as main-line core" (cycle 4, 1.998 vs 2.011 nats) | 0.05% geometric arithmetic; readout 99.97% of compute; generated code useless | Parity was of a dense model; geometry not responsible |
| C17 | Icosian QAT | expectation that STE would recover snap loss | 11 Oct: STE does not recover single-snap +0.141; STE-trained activation snap worse than post-hoc | Recorded negative for naive QAT on a coarse group codebook |

## Figure specs

F1. **Family tree / timeline (Gantt).** x = date (Mar 2026 → 12 Dec 2026, with a 2023 stub); one bar per L-MODELS line coloured by family (teacher-compiled, native discrete, native float-trained, external transformer, decorative); end markers ✗ (refuted), ⏸ (parked), ● (live); annotate charter events D8, D25/D32, D80/D81, D83, D90, D94, D97, 6 Dec stop, 11 Dec R4. Data: the family tree above and Results table dates.

F2. **Best-number ladder.** Not one axis (metrics differ). Three small panels: (a) nats/token on TinyStories-class data: #1017 1.573, D8 recurrent 2.110, ordinary 2.085, count/cache 2.39; (b) rank-code bits, Nov matched: geometric 6.27 → 6.13 → 5.07 → 4.75 → 4.70 vs transformer 4.41 (annotate which fix moved it: LR, rivals 64, rivals 256, cosine); (c) R4 BPB per gate round (v3 … v19) with the corpus bigram/unigram lines drawn per corpus (slice256m 2.769, clean_direct 3.117) and corpus changes shaded. Data: uor-r4 JOURNAL.md, BLOCKERS-2026-11-27.md, r4.md §4a.

F3. **Speed vs quality scatter.** x = serving tok/s (log), y = quality proxy normalised to its own baseline (e.g. "fraction of gap from bigram to teacher closed" where defined); points: TLA (77k, low), M1 (11k), R4 v18.1 (10.5k 1T), D97 (1.0k), Butterfly V4 (1.5–2.3k), D11 geometric stack (4.8k), Gemma QAT (not measured, mark). Hardware label per point. Message: speed was never the binding constraint. Data: Results table.

F4. **Why counts win.** Bar chart: bits/byte relative to the 2-token count table for V4 (+0.031), context-row 6 layers vs 0 layers, and R4 v18.1 vs bigram (−0.957 BPB) with a "missing bar" for R4 vs KN. Data: loop-23, r4 §4a.

F5. **R4 forward graph with trained vs frozen parts.** Block diagram of one UORL v8 block: RMSNorm → INT4 planes → {shift-conv, S³ rotor (frozen W_rotor, grey), Hopf S³→S² (fixed map), SH basis Y_l^m l≤4 (fixed), SH/assoc memory (W_q/W_k/W_v trained), experts + router (learned in v8; hash in v2–v7)} → residual on the rms-256 sphere → readout; Clifford store as a side path adding +2048 to a logit. Colour = trained / fixed / hash. Data: model.rs forward_step_exact, gate1.rs.

F6. **Delta-rule memory bounds.** Plot of |M| fixed point vs |k| for v17 (write k·x/16, clamp 16,384) and v18 (k·x>>6) with λ = 254, |x| = 2,048: v17 curve crosses the clamp, v18 saturates at 8,192; overlay observed b7_max|hmem| (16,384 pinned; 5,429–6,446). Data: derivation above, r4 §4a.

F7. **Hopf vs permuted control (INC-0171).** Grouped bars of PPL for BASELINE / HOPF / PERMUTED on PTB and WT2 with seeds as dots; caption "a permutation of the sectors costs nothing". Data: inc0171_lm_integration.json, inc0173_wt2_confirm.json.

F8. **Train/serve parity matrix.** Rows = lines (L-10, L-12, L-13, L-22, L-24, L-25, L-27, L-28); columns = per-token agreement, greedy-sequence agreement, bit-exact hardware set, known mismatches (B1–B4, mask leak). Shows exact parity is solved (L-13, L-22, L-28) while sequence parity under float training is not (L-24 2/10). Data: entries above.

F9. **Where each line failed** (heat-map). Rows = lines; columns = failure classes (a)–(f) from the central-answer section; cell = primary / contributing / none. Data: this ledger.

F10. **Token budget vs need.** Log-scale bar: training tokens per line (FBS 7.5 M, Nov matched 37.7 M, R4 262 M, D87 1 B, ternary core 941 M) against GCM-L's 1–11 T needed for chat at 100–350 M params and the M1's ~0.2 B tokens/week. Data: gapfill-11, -27; r4-18.

F11. **Icosian quantiser.** Δ BPB vs bits per quaternion weight for single snap (+0.141), pair + f32 norm (+0.016), pair + 2^k norm (+0.071), pair + 2-bit mantissa (+0.020; level with dense), with the dense-at-equal-params line; inset of the 120 icosians on S³ projected by Hopf to S². Data: uor-r4-labs-20 sources `A/icosian-*-2026-10-11`.

## Lessons summary (≤400 words)

The programme solved the engineering half of its goal early and repeatedly: bit-exact integer serving (D11 in September, M1 in October, Butterfly V4 and R4 in December), proof-carrying kernels (Hologram), 4-bit export within 0.01 nats of float (D8), and serving speeds from 1k to 77k tokens/s on one core. Speed was never the binding constraint. The language half never arrived, for reasons that recur across lines rather than being specific to any one mechanism.

First, the native lines lacked question-conditioned selection over the context — what attention does. TLA and R4G1 were suffix-local; the FBS one-model line could not choose the first reply token "by construction"; Butterfly V4's attention was starved of gradient; R4 continues text but fails Rung 3.

Second, evaluations often could not fail: panels built by the training generator (T9), templated corpora (GLLM 98%), qualification bars that a reply lookup passes (M1), and a recall rung measured on an exact hash table (R4). Each produced a pass that later collapsed on fresh data.

Third, the geometry was usually fixed or hashed rather than learned, and where controls existed they matched the full model: permuted Hopf sectors (March), geometry-disabled T9, 0.05% geometric arithmetic in the September stack, a golden-ratio hash in Hopf-MoE, and an untrained rotor in R4. The one place geometry measurably helped was as a weight codebook (2I icosian pairs level with dense at ~5 bits per real weight), and that result was orphaned by a charter change.

Fourth, baselines drifted weaker. In November no neural trunk beat Kneser–Ney counts at equal tokens; in December R4's bar is a bigram.

Fifth, defects in data and train/serve paths were found late and by ports or controls, not by the authors: B1 (Hopf-MoE trained on prompts only), the Tsallis mask leak, R4's +0.25 init bias and reasoning-field corpus.

What to keep: the integer/parity discipline and its gates (planted defects, frozen-blocks and store-off controls, permuted-geometry controls); the D8 recipe (float teacher → QAT → integer export); KN count models as the bar; and a learned use of S³/2I structure as a quantiser or state space rather than as a fixed hash. What to change: make "beats a matched count model and a matched small transformer on a held-out panel, and answers a held-out question" the first gate, and make every geometric component earn its place against a permuted or frozen control.

## Coverage

| Source set | Treatment |
|---|---|
| Stage 1 r4.md | read fully (§1–5 and all entries) |
| Stage 1 uor-r4-code, -archive, -labs, -loop, -core-docs | all model-line entries read (code 03/04/07/10/11/12/24/29/34; archive 04/05/15/19–25; labs 01/06–08/10/11/20/29/30; loop 07/12/16/20/21/23/25; core 01/04/05/06/30/32–34); other entries by heading only (mechanisms owned by other themes) |
| Stage 1 lexlean-r4 | entries 19, 20, 25–27, 29, 30 read; rest by heading |
| Stage 1 early-routing, knowledge-bases, prime-analysis, hologram-research, r4labs-fork, uor-r4-gapfill | model-relevant entries read (er 11/12/17/19/22; kb 07/09; pa 03/14/16/30; hr 09–11; r4l 17/22/24; gf 10/11/27); rest by heading |
| Stage 1 spiralcore, infra, uor-core, prism-lexlean, early-routing-gapfill | headings only (no model lines; mechanisms feed L-13/L-14 via other themes) |
| Stage 2 | s2-nov-dec grepped for Qwen/speed rows; other period files and session notes not read (covered via Stage 1) |
| Checkouts | 21 re-checks across R4, UOR-Foundation/uor-r4, lexlean-r4, uor-r4-wasm-chat, AI-Research |
| Not re-checked | DOC-CLAIM numbers in uor-r4 archive (T9, D8, geometric stack, icosian), Gemma probe counts, R4 serving tok/s (session logs), Hologram engine speed |

## Open questions for Casey

1. R4: is `w_rotor` meant to be frozen? If the Hopf/SH path is a fixed random feature map, should it get a gradient (or be replaced by a learned rotor) before Gate 3?
2. R4 Rung 2 uses a bigram. Will you adopt the uor-r4 KN count model (order ≥ 3) on clean_direct as the bar a native model must beat?
3. Which V13 parity is canonical: the receipt (100%, KL 0.0278) or OVERHAUL-VERIFICATION (91.67%, KL 0.0254)?
4. The "~200k tok/s" you cited on 8 Dec for earlier uor-r4 models: which model, which hardware, single stream or batched?
5. The icosian pair + 2-bit mantissa result (11 Oct, level with dense) was never carried forward. Should the thesis present it as the main evidence for "Hopf/2I structure enables nanoquantization", and do you want it re-run under the current charter?
6. Was any Python run of `train_uor_r4_gpu.py` before 8 Dec (with bug B1) used for a decision or a published claim?
7. D97 (MatMul-free LM) was the only natively served model writing coherent text. Was it dropped deliberately on 8 Dec, or only paused?
8. Should the merged uor-r4 repo keep the V14/V15 engines and the lut-stack/8 reply-table chat, given they emit stored text?
