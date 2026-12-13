# Stage 0 — External references manifest

Generated 2026-12-13 by a Stage 0 agent. Read-only extraction over the cloned corpus; companion data: `references.tsv` (one row per unique reference, 5179 rows).

Every reference below is data found in the repositories. A citation here means a string matched in a file, not that the paper was used correctly or at all; Stage 1 must check each one where it matters.

## 1. Totals

Files scanned: 115595 (status: ok 114809, minified 456, skip-big 320, binary 3, pdf-fail 7). Raw matches: 188479.

| type | unique | mentions | what |
|---|---:|---:|---|
| url-domain | 1625 | 97466 | other http(s) URLs, grouped by domain |
| arxiv | 1114 | 3515 | arXiv ids (new and old style; versions folded) |
| github-internal | 620 | 63592 | GitHub repos of the ecosystem (UOR-Foundation, Casey-allard, R4-Laboratories, afflom, tinylabscom, Hologram-Technologies, …) |
| doi | 545 | 1410 | DOIs (non-arXiv, non-Zenodo) |
| github | 488 | 2072 | external GitHub repos |
| scholarly-url | 320 | 656 | URLs on scholarly/reference domains (OpenReview, ACL, PMLR, NeurIPS, OEIS, Wikipedia, LMFDB, …) |
| author-year | 230 | 700 | "Author et al. (YEAR)" style citations |
| model-name | 43 | 15546 | named model families in prose (GPT-2, BitNet, Mamba, …) |
| hf-model | 43 | 116 | Hugging Face models (external) |
| dataset-name | 41 | 2622 | named datasets/benchmarks in prose |
| bibtex | 38 | 176 | BibTeX entries without arXiv/DOI (keyed by title) |
| doi-suspect | 26 | 113 | DOI-shaped strings that are probably numbers |
| hf-dataset | 17 | 48 | HF datasets (external) |
| zenodo | 14 | 133 | Zenodo record ids / 10.5281 DOIs |
| hf-model-internal | 7 | 36 | Hugging Face models under caseyallard |
| placeholder | 5 | 16 | example ids in tests/docs (acme/model, a/b, …) |
| hf-dataset-internal | 3 | 262 | HF datasets under caseyallard |

Title resolution (arXiv, DOI, Zenodo): arxiv-api 1107, local-rule 240, openalex 189, openalex(parent book) 120, unresolved 29, zenodo-api 14.

### By topic (papers and scholarly links only: arXiv, DOI, Zenodo, BibTeX, author-year, scholarly URLs)

| topic | unique | mentions | cited from code or decision docs |
|---|---:|---:|---:|
| game/creative-studio (verdant-studio) | 257 | 1187 | 49 |
| number-theory/primes/zeta/RH | 293 | 1029 | 51 |
| other/unclassified | 360 | 567 | 79 |
| standards/protocols/security | 218 | 423 | 3 |
| memory/retrieval/long-context | 105 | 312 | 19 |
| Shannon-capacity/graph-theory/combinatorics | 122 | 296 | 25 |
| ML/AI-other | 157 | 295 | 19 |
| linear-attention/SSM/recurrent | 78 | 287 | 26 |
| geometric/equivariant/Hopf/SH/hyperbolic | 88 | 281 | 28 |
| matmul-free/ternary/low-bit | 49 | 250 | 15 |
| quantization/QAT/compression | 63 | 237 | 33 |
| MoE/routing/sparsity | 17 | 201 | 4 |
| datasets/benchmarks/eval | 18 | 200 | 4 |
| LLM-training/scaling/optimization | 88 | 192 | 26 |
| analysis/spectral/math-physics | 99 | 175 | 18 |
| attention/transformer-core | 51 | 157 | 8 |
| CS-systems/PL/logic-other | 73 | 148 | 7 |
| ecosystem-internal | 12 | 128 | 6 |
| embeddings/representation-geometry | 34 | 125 | 7 |
| math-other | 37 | 69 | 12 |
| VSA/HDC/holographic | 18 | 47 | 1 |
| interpretability | 11 | 33 | 2 |
| systems/kernels/inference | 14 | 30 | 3 |
| Lean/formal-methods | 14 | 19 | 2 |
| E8/lattices/H4/sphere-packing/coding | 11 | 15 | 2 |

Topics come from keyword rules on title + id (arXiv primary category for math.NT / math.CO), with manual corrections for the most-cited 150 (`topic_source=manual` in the TSV). References found only in verdant-studio's game-design authority files are grouped as `game/creative-studio (verdant-studio)`.

## 2. Top 100 most-cited research references

Excludes the verdant-studio game-design authorities and IETF/NIST/IEEE standards (counted above). "code/dec" = mentions in code files / decision-type docs (plans, specs, findings, reports, ledgers, CLAUDE.md, papers); "bib" = bibliography files, "pdf" = text extracted from PDFs in the repos, "arch" = archived GitHub issue/PR JSON and evidence dumps.

| # | ref | title | year | topic | mentions | repos | code/dec | bib/pdf/arch |
|---:|---|---|---|---|---:|---|---|---|
| 1 | arXiv:1609.07843 | Pointer Sentinel Mixture Models | 2016 | datasets/benchmarks/eval | 74 | Prime-Analysis (34), AI-Research (28), uor-r4 (12) | 9/14 | 14/21/0 |
| 2 | Fedus et al. 2022 | (ctx) machinery (Shazeer et al., 2017; Fedus et al., 2022). That recipe works, but it also… |  | MoE/routing/sparsity | 72 | Prime-Analysis (52), AI-Research (20) | 0/0 | 0/72/0 |
| 3 | Shazeer et al. 2017 | (ctx) machinery (Shazeer et al., 2017; Fedus et al., 2022). That recipe works, but it also… |  | other/unclassified | 66 | Prime-Analysis (48), AI-Research (18) | 0/0 | 0/66/0 |
| 4 | arXiv:2406.02528 | Scalable MatMul-free Language Modeling | 2024 | matmul-free/ternary/low-bit | 58 | uor-r4 (52), lexlean-r4 (6) | 9/13 | 5/0/1 |
| 5 | doi:10.1134/s0081543817010163 | Distribution of zeta zeros and the oscillation of the error term of the prime number theor… | 2017 | number-theory/primes/zeta/RH | 57 | uor-r4 (45), Prime-Analysis (12) | 45/0 | 2/0/0 |
| 6 | zenodo:19243034 | Angular Manifold Routing: Sublinear Compute Reduction via Hopf-Base Sector Discretization | 2026 | ecosystem-internal | 57 | Prime-Analysis (38), AI-Research (11), uor-r4 (6), +1 | 0/18 | 0/27/1 |
| 7 | Merity et al. 2016 | (ctx) - PPMI co-occurrence matrix built from WikiText-2 (Merity et al. 2016) |  | datasets/benchmarks/eval | 53 | Prime-Analysis (38), AI-Research (15) | 18/3 | 0/32/0 |
| 8 | arXiv:2504.19874 | TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate | 2025 | quantization/QAT/compression | 37 | Prime-Analysis (18), AI-Research (11), uor-r4 (8) | 0/15 | 5/15/0 |
| 9 | arXiv:2107.06506 | Counting zeros of the Riemann zeta function | 2021 | number-theory/primes/zeta/RH | 36 | Prime-Analysis (26), uor-r4 (10) | 17/1 | 0/0/0 |
| 10 | arXiv:1706.03762 | Attention Is All You Need | 2017 | attention/transformer-core | 35 | AI-Research (18), uor-r4 (9), Prime-Analysis (8) | 0/1 | 14/6/2 |
| 11 | arXiv:2407.00088 | T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge | 2024 | matmul-free/ternary/low-bit | 35 | uor-r4 (35) | 0/7 | 14/0/0 |
| 12 | Marcus et al. 1993 | (ctx) on Penn Treebank (Marcus et al., 1993) and WikiText-2. That setting is not intended … |  | datasets/benchmarks/eval | 35 | Prime-Analysis (26), AI-Research (9) | 0/0 | 0/35/0 |
| 13 | arXiv:2312.04927 | Zoology: Measuring and Improving Recall in Efficient Language Models | 2023 | memory/retrieval/long-context | 33 | uor-r4 (33) | 0/4 | 7/0/3 |
| 14 | arXiv:2607.18450 | Standard Model Symmetries and the Nested Embeddings of $\mathbb{R}\subset\mathbb{C}\subset… | 2026 | geometric/equivariant/Hopf/SH/hyperbolic | 27 | uor-r4 (27) | 4/2 | 0/0/13 |
| 15 | zenodo:19068826 | UOR Framework | 2026 | ecosystem-internal | 25 | uor-framework (10), uor-r4 (9), Prime-Analysis (6) | 13/0 | 4/0/0 |
| 16 | Nickel & Kiela 2017 | (ctx) \bibitem[Nickel and Kiela(2017)]{nickel2017poincare} |  | geometric/equivariant/Hopf/SH/hyperbolic | 24 | Prime-Analysis (18), AI-Research (6) | 0/9 | 0/15/0 |
| 17 | arXiv:2412.06464 | Gated Delta Networks: Improving Mamba2 with Delta Rule | 2024 | linear-attention/SSM/recurrent | 22 | uor-r4 (22) | 0/3 | 4/0/1 |
| 18 | Levy & Goldberg 2014 | (ctx) \bibitem[Levy and Goldberg(2014)]{levy2014neural} |  | embeddings/representation-geometry | 22 | Prime-Analysis (16), AI-Research (6) | 0/9 | 0/13/0 |
| 19 | Baumert et al. 1971 | (ctx) # Known Baumert et al. (1971) size-33 IS in C7^3, or construct cleanly via CP-SAT! |  | Shannon-capacity/graph-theory/combinatorics | 21 | shannon (21) | 15/4 | 0/0/0 |
| 20 | zenodo:24383968 | afflom/verdant-engine: Verdant Engine v1.1.0 (Self-Hosted Stitch .holo + Rust Crates) | 2026 | ecosystem-internal | 21 | verdant-engine (17), verdant-studio (4) | 6/0 | 0/0/0 |
| 21 | arXiv:2602.04022 | The Riemann Hypothesis: Past, Present and a Letter Through Time | 2026 | number-theory/primes/zeta/RH | 20 | Prime-Analysis (12), uor-r4 (8) | 0/3 | 2/0/0 |
| 22 | arXiv:1912.00853 | Oscillations of the error term in the prime number theorem | 2019 | number-theory/primes/zeta/RH | 19 | Prime-Analysis (16), uor-r4 (3) | 2/3 | 0/1/0 |
| 23 | arXiv:2608.30273 | Strengthening Recursive Constructions for Zero-Error Shannon Capacity | 2026 | Shannon-capacity/graph-theory/combinatorics | 19 | shannon (19) | 2/4 | 3/3/0 |
| 24 | Lepikhin et al. 2021 | (ctx) gate during training [Shazeer et al., 2017, Lepikhin et al., 2021, Fedus et al., 202… |  | MoE/routing/sparsity | 19 | Prime-Analysis (14), AI-Research (5) | 0/0 | 0/19/0 |
| 25 | Lewis et al. 2021 | (ctx) ring training [Shazeer et al., 2017, Lepikhin et al., 2021, Fedus et al., 2022, Lewi… |  | MoE/routing/sparsity | 19 | Prime-Analysis (14), AI-Research (5) | 0/0 | 0/19/0 |
| 26 | arXiv:1709.00084 | Behavior Trees in Robotics and AI: An Introduction | 2017 | CS-systems/PL/logic-other | 17 | verdant-studio (17) | 0/0 | 0/0/0 |
| 27 | arXiv:1907.05242 | Large Memory Layers with Product Keys | 2019 | memory/retrieval/long-context | 17 | uor-r4 (17) | 1/3 | 5/0/2 |
| 28 | arXiv:2410.16144 | 1-bit AI Infra: Part 1.1, Fast and Lossless BitNet b1.58 Inference on CPUs | 2024 | matmul-free/ternary/low-bit | 17 | uor-r4 (17) | 0/4 | 4/0/0 |
| 29 | arXiv:2402.18668 | Simple linear attention language models balance the recall-throughput tradeoff | 2024 | linear-attention/SSM/recurrent | 16 | uor-r4 (16) | 0/1 | 3/0/0 |
| 30 | arXiv:2404.08819 | The Illusion of State in State-Space Models | 2024 | linear-attention/SSM/recurrent | 16 | uor-r4 (16) | 0/6 | 6/0/0 |
| 31 | arXiv:2602.14340 | Minimal zero-free regions for results on primes between consecutive perfect $k$th powers | 2026 | number-theory/primes/zeta/RH | 16 | uor-r4 (8), Prime-Analysis (8) | 0/0 | 1/0/0 |
| 32 | Vaswani et al. 2017 | (ctx) state is mixed by attention and then processed by a dense feed-forward network [Vasw… |  | attention/transformer-core | 16 | Prime-Analysis (12), AI-Research (4) | 0/0 | 0/16/0 |
| 33 | Zandieh et al. 2025 | (ctx) by destroying angular structure with rotation before quantization [Zandieh et al., 2… |  | quantization/QAT/compression | 16 | Prime-Analysis (12), AI-Research (4) | 0/0 | 0/16/0 |
| 34 | arXiv:2402.17764 | The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits | 2024 | matmul-free/ternary/low-bit | 15 | uor-r4 (15) | 0/1 | 4/0/0 |
| 35 | arXiv:2601.16193 | Density-based structural frameworks for prime numbers, prime gaps, and Euler products | 2026 | number-theory/primes/zeta/RH | 15 | Prime-Analysis (8), uor-r4 (7) | 0/0 | 2/0/0 |
| 36 | arXiv:2607.27869 | A Recursive Construction Improving the Lower Bound on the Shannon Capacity of $C_7$ | 2026 | Shannon-capacity/graph-theory/combinatorics | 15 | shannon (15) | 0/3 | 3/3/0 |
| 37 | arXiv:2607.29681 | Lean-verified lower bounds for the Shannon capacity of odd cycles | 2026 | Shannon-capacity/graph-theory/combinatorics | 15 | shannon (15) | 0/1 | 3/3/0 |
| 38 | doi:10.1038/s41567-026-03442-w | The extraction of work from hidden degrees of freedom | 2026 | analysis/spectral/math-physics | 15 | SpiralCore (15) | 0/0 | 0/15/0 |
| 39 | arXiv:2512.23064 | Bounding the integral of the argument of the Riemann Zeta function | 2025 | number-theory/primes/zeta/RH | 14 | uor-r4 (7), Prime-Analysis (7) | 0/0 | 1/0/0 |
| 40 | arXiv:2512.24230 | Explicit bounds for the graphicality of the prime gap sequence | 2025 | number-theory/primes/zeta/RH | 14 | uor-r4 (7), Prime-Analysis (7) | 0/0 | 1/0/0 |
| 41 | arXiv:2601.06292 | The discrete second moment of mixed derivatives of the Riemann zeta function | 2026 | number-theory/primes/zeta/RH | 14 | uor-r4 (7), Prime-Analysis (7) | 0/0 | 1/0/0 |
| 42 | arXiv:2602.06199 | Explicit conditional bounds for $ζ(s)$ at the edge of the critical strip | 2026 | number-theory/primes/zeta/RH | 14 | uor-r4 (7), Prime-Analysis (7) | 0/0 | 1/0/0 |
| 43 | bib:algebraic topology | Algebraic Topology | 2002 | analysis/spectral/math-physics | 14 | AI-Research (14) | 0/0 | 14/0/0 |
| 44 | bib:building a large annotated corpus of e n… | Building a Large Annotated Corpus of E nglish: The Penn | 1993 | datasets/benchmarks/eval | 14 | AI-Research (14) | 0/0 | 14/0/0 |
| 45 | bib:distributed representations of words and… | Distributed Representations of Words and Phrases and their Compositionality | 2013 | embeddings/representation-geometry | 14 | AI-Research (14) | 0/0 | 14/0/0 |
| 46 | bib:glove : global vectors for word represen… | GloVe : Global Vectors for Word Representation | 2014 | embeddings/representation-geometry | 14 | AI-Research (14) | 0/0 | 14/0/0 |
| 47 | bib:outrageously large neural networks: the … | Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer | 2017 | MoE/routing/sparsity | 14 | AI-Research (14) | 0/0 | 14/0/0 |
| 48 | bib:switch transformers: scaling to trillion… | Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsi… | 2022 | MoE/routing/sparsity | 14 | AI-Research (14) | 0/0 | 14/0/0 |
| 49 | arXiv:2209.11895 | In-context Learning and Induction Heads | 2022 | memory/retrieval/long-context | 13 | uor-r4 (13) | 0/0 | 3/0/0 |
| 50 | arXiv:2504.12285 | BitNet b1.58 2B4T Technical Report | 2025 | matmul-free/ternary/low-bit | 13 | uor-r4 (13) | 0/2 | 4/0/0 |
| 51 | arXiv:2505.16381 | PaTH Attention: Position Encoding via Accumulating Householder Transformations | 2025 | attention/transformer-core | 13 | uor-r4 (13) | 0/2 | 0/0/0 |
| 52 | arXiv:2601.07372 | Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models | 2026 | memory/retrieval/long-context | 13 | uor-r4 (13) | 0/1 | 3/0/0 |
| 53 | arXiv:2602.05614 | A new improved explicit estimate for $ζ\left( 1/2+it\right)$ | 2026 | number-theory/primes/zeta/RH | 13 | uor-r4 (7), Prime-Analysis (6) | 0/0 | 0/0/0 |
| 54 | arXiv:2607.21517 | Improved lower bounds for the Shannon capacity of odd cycles | 2026 | Shannon-capacity/graph-theory/combinatorics | 13 | shannon (13) | 0/2 | 3/3/0 |
| 55 | Ganea et al. 2018 | (ctx) [Nickel and Kiela, 2017, Ganea et al., 2018]. We use a Hopf-style parameterization b… |  | geometric/equivariant/Hopf/SH/hyperbolic | 13 | Prime-Analysis (10), AI-Research (3) | 0/0 | 0/13/0 |
| 56 | arXiv:1903.05662 | Understanding Straight-Through Estimator in Training Activation Quantized Neural Nets | 2019 | quantization/QAT/compression | 12 | uor-r4 (12) | 0/3 | 0/0/0 |
| 57 | arXiv:2112.04426 | Improving language models by retrieving from trillions of tokens | 2021 | memory/retrieval/long-context | 12 | uor-r4 (12) | 0/2 | 8/0/0 |
| 58 | arXiv:2202.01837 | Oscillation of the remainder term in the prime number theorem of Beurling, "caused by a gi… | 2022 | number-theory/primes/zeta/RH | 12 | Prime-Analysis (10), uor-r4 (2) | 0/3 | 0/0/0 |
| 59 | arXiv:2204.10140 | Murmurations of elliptic curves | 2022 | number-theory/primes/zeta/RH | 12 | uor-r4 (8), SpiralCore (4) | 0/4 | 0/0/0 |
| 60 | arXiv:2511.20059 | Zeta Zeros on the Critical Line | 2025 | number-theory/primes/zeta/RH | 12 | uor-r4 (6), Prime-Analysis (6) | 0/0 | 1/0/0 |
| 61 | arXiv:2607.07386 | Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity | 2026 | memory/retrieval/long-context | 12 | uor-r4 (12) | 0/2 | 0/0/0 |
| 62 | arXiv:1002.0442 | Estimates of Some Functions Over Primes without R.H. | 2010 | number-theory/primes/zeta/RH | 11 | Prime-Analysis (11) | 0/0 | 0/3/0 |
| 63 | arXiv:1705.08039 | Poincaré Embeddings for Learning Hierarchical Representations | 2017 | geometric/equivariant/Hopf/SH/hyperbolic | 11 | uor-r4 (4), Prime-Analysis (4), AI-Research (3) | 0/1 | 2/5/0 |
| 64 | arXiv:2008.02217 | Hopfield Networks is All You Need | 2020 | memory/retrieval/long-context | 11 | uor-r4 (11) | 0/2 | 4/0/1 |
| 65 | arXiv:2501.00663 | Titans: Learning to Memorize at Test Time | 2024 | linear-attention/SSM/recurrent | 11 | uor-r4 (11) | 0/3 | 4/0/2 |
| 66 | arXiv:2602.03408 | In Search of Approximate Polynomial Dependencies Among the Derivatives of the Alternating … | 2026 | number-theory/primes/zeta/RH | 11 | uor-r4 (6), Prime-Analysis (5) | 0/0 | 0/0/0 |
| 67 | arXiv:2602.06304 | Mean values and upper bounds for the Hurwitz and Barnes multiple zeta functions | 2026 | number-theory/primes/zeta/RH | 11 | uor-r4 (6), Prime-Analysis (5) | 0/0 | 0/0/0 |
| 68 | arXiv:1308.3432 | Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation | 2013 | quantization/QAT/compression | 10 | Prime-Analysis (4), uor-r4 (3), AI-Research (3) | 0/2 | 0/5/0 |
| 69 | arXiv:1802.00476 | On a fractional version of Haemers' bound | 2018 | Shannon-capacity/graph-theory/combinatorics | 10 | shannon (10) | 0/3 | 1/1/0 |
| 70 | arXiv:1808.07438 | New lower bound on the Shannon capacity of C7 from circular graphs | 2018 | Shannon-capacity/graph-theory/combinatorics | 10 | shannon (10) | 0/3 | 2/2/0 |
| 71 | arXiv:2003.05997 | Efficient Content-Based Sparse Attention with Routing Transformers | 2020 | MoE/routing/sparsity | 10 | Prime-Analysis (4), uor-r4 (3), AI-Research (3) | 0/1 | 0/5/0 |
| 72 | arXiv:2111.05498 | Attention Approximates Sparse Distributed Memory | 2021 | memory/retrieval/long-context | 10 | uor-r4 (10) | 0/0 | 3/0/1 |
| 73 | arXiv:2212.14052 | Hungry Hungry Hippos: Towards Language Modeling with State Space Models | 2022 | linear-attention/SSM/recurrent | 10 | uor-r4 (10) | 0/0 | 1/0/0 |
| 74 | arXiv:2305.18415 | Geometric Algebra Transformer | 2023 | geometric/equivariant/Hopf/SH/hyperbolic | 10 | uor-r4 (10) | 0/1 | 5/0/1 |
| 75 | arXiv:2402.01032 | Repeat After Me: Transformers are Better than State Space Models at Copying | 2024 | linear-attention/SSM/recurrent | 10 | uor-r4 (10) | 0/2 | 1/0/0 |
| 76 | arXiv:2402.04396 | QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks | 2024 | quantization/QAT/compression | 10 | uor-r4 (10) | 0/4 | 6/0/0 |
| 77 | arXiv:2403.05530 | Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context | 2024 | memory/retrieval/long-context | 10 | lexlean-r4 (10) | 9/0 | 1/0/0 |
| 78 | arXiv:2405.21060 | Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured Stat… | 2024 | linear-attention/SSM/recurrent | 10 | uor-r4 (10) | 0/1 | 6/0/0 |
| 79 | arXiv:2502.10297 | DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products | 2025 | linear-attention/SSM/recurrent | 10 | uor-r4 (10) | 0/2 | 1/0/0 |
| 80 | arXiv:2505.24722 | HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts | 2025 | geometric/equivariant/Hopf/SH/hyperbolic | 10 | uor-r4 (10) | 0/2 | 2/0/1 |
| 81 | arXiv:2509.18963 | Note on the positivity of the real part of the log-derivative of the Riemann $ξ$-function … | 2025 | number-theory/primes/zeta/RH | 10 | uor-r4 (5), Prime-Analysis (5) | 0/0 | 1/0/0 |
| 82 | arXiv:2602.03655 | Sequential Group Composition: A Window into the Mechanics of Deep Learning | 2026 | interpretability | 10 | uor-r4 (10) | 0/0 | 0/0/0 |
| 83 | arXiv:2603.15569 | Mamba-3: Improved Sequence Modeling using State Space Principles | 2026 | linear-attention/SSM/recurrent | 10 | uor-r4 (10) | 0/1 | 9/0/0 |
| 84 | arXiv:2606.02993 | Neural Networks Provably Learn Spectral Representations for Group Composition | 2026 | interpretability | 10 | uor-r4 (10) | 0/0 | 0/0/0 |
| 85 | arXiv:1911.00172 | Generalization through Memorization: Nearest Neighbor Language Models | 2019 | memory/retrieval/long-context | 9 | uor-r4 (9) | 0/1 | 5/0/0 |
| 86 | arXiv:2203.15556 | Training Compute-Optimal Large Language Models | 2022 | LLM-training/scaling/optimization | 9 | uor-r4 (9) | 0/2 | 4/0/0 |
| 87 | arXiv:2305.07759 | TinyStories: How Small Can Language Models Be and Still Speak Coherent English? | 2023 | LLM-training/scaling/optimization | 9 | uor-r4 (9) | 0/7 | 0/0/1 |
| 88 | arXiv:2305.13048 | RWKV: Reinventing RNNs for the Transformer Era | 2023 | linear-attention/SSM/recurrent | 9 | uor-r4 (9) | 1/2 | 2/0/0 |
| 89 | arXiv:2312.00752 | Mamba: Linear-Time Sequence Modeling with Selective State Spaces | 2023 | linear-attention/SSM/recurrent | 9 | uor-r4 (9) | 0/2 | 3/0/1 |
| 90 | arXiv:2407.04620 | Learning to (Learn at Test Time): RNNs with Expressive Hidden States | 2024 | linear-attention/SSM/recurrent | 9 | uor-r4 (5), lexlean-r4 (4) | 4/1 | 3/0/0 |
| 91 | arXiv:2506.14654 | A group-theoretic approach to Shannon capacity of graphs and a limit theorem from lattice … | 2025 | Shannon-capacity/graph-theory/combinatorics | 9 | shannon (9) | 0/0 | 2/2/0 |
| 92 | arXiv:2506.22634 | A Rigorous Error Bound for the TG Kernel in Prime Counting | 2025 | number-theory/primes/zeta/RH | 9 | uor-r4 (5), Prime-Analysis (4) | 0/0 | 0/0/0 |
| 93 | arXiv:2601.18025 | Generalisations of the Landau--Gonek Theorem and applications to mean values of zeta | 2026 | number-theory/primes/zeta/RH | 9 | Prime-Analysis (5), uor-r4 (4) | 0/0 | 1/0/0 |
| 94 | arXiv:2601.19429 | On Dirichlet Series Involving $ζ(s)$ and Extensions of the Euler-Mascheroni Constant | 2026 | number-theory/primes/zeta/RH | 9 | uor-r4 (5), Prime-Analysis (4) | 0/0 | 0/0/0 |
| 95 | arXiv:2601.23158 | Some series representing the zeta function for $\Re(s)>1$ | 2026 | number-theory/primes/zeta/RH | 9 | uor-r4 (5), Prime-Analysis (4) | 0/0 | 0/0/0 |
| 96 | arXiv:2605.07755 | Rethinking State Tracking in Recurrent Models Through Error Control Dynamics | 2026 | linear-attention/SSM/recurrent | 9 | uor-r4 (9) | 0/0 | 7/0/0 |
| 97 | bib:turboquant : extreme kv -cache compressi… | TurboQuant : Extreme KV -Cache Compression via Angular Rotation-Invariant Quantization | 2026 | quantization/QAT/compression | 9 | AI-Research (9) | 0/0 | 9/0/0 |
| 98 | zenodo:20045543 | Canonical Explorations in Geometric Routing | 2026 | ecosystem-internal | 9 | uor-r4 (4), Prime-Analysis (3), prime-router (2) | 0/4 | 0/3/0 |
| 99 | arXiv:1602.02830 | Binarized Neural Networks: Training Deep Neural Networks with Weights and Activations Cons… | 2016 | matmul-free/ternary/low-bit | 8 | uor-r4 (8) | 0/2 | 0/0/2 |
| 100 | arXiv:1902.08153 | Learned Step Size Quantization | 2019 | quantization/QAT/compression | 8 | uor-r4 (8) | 0/3 | 0/0/1 |

Note: author-year rows often duplicate an arXiv/BibTeX row for the same paper (e.g. Fedus et al. 2022 = Switch Transformers, arXiv:2101.03961). They are kept separate because the matching is textual; Stage 3 should merge them.

## 3. Most-cited references per topic (top 6 each)

**number-theory/primes/zeta/RH** — doi:10.1134/s0081543817010163 *Distribution of zeta zeros and the oscillation of the error term of th…* (57); arXiv:2107.06506 *Counting zeros of the Riemann zeta function* (36); arXiv:2602.04022 *The Riemann Hypothesis: Past, Present and a Letter Through Time* (20); arXiv:1912.00853 *Oscillations of the error term in the prime number theorem* (19); arXiv:2602.14340 *Minimal zero-free regions for results on primes between consecutive pe…* (16); arXiv:2601.16193 *Density-based structural frameworks for prime numbers, prime gaps, and…* (15)

**other/unclassified** — Shazeer et al. 2017 *machinery (Shazeer et al., 2017; Fedus et al., 2022). That recipe work…* (66); doi:10.3389/fncel.2019.00036 *A Space-Variant Visual Pathway Model for Data Efficient Deep Learning* (6); https://pubmed.ncbi.nlm.nih.gov/6772241/ *- [Schwartz 1980 PubMed abstract](https://pubmed.ncbi.nlm.nih.gov/6772…* (6); Gao et al. 2019 *DST-Reader (Gao et al. 2019) decomposes slot tracking into three seque…* (5); Greengard & Rokhlin 1987 *FMM (Greengard & Rokhlin, 1987) computes all-pairs interactions among …* (5); https://aclanthology.org/2023.emnlp-main.194/ *- [SLOG: A Structural Generalization Benchmark for Semantic Parsing](h…* (5)

**memory/retrieval/long-context** — arXiv:2312.04927 *Zoology: Measuring and Improving Recall in Efficient Language Models* (33); arXiv:1907.05242 *Large Memory Layers with Product Keys* (17); arXiv:2209.11895 *In-context Learning and Induction Heads* (13); arXiv:2601.07372 *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Lar…* (13); arXiv:2112.04426 *Improving language models by retrieving from trillions of tokens* (12); arXiv:2607.07386 *Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity* (12)

**ML/AI-other** — arXiv:2411.04732 *Convolutional Differentiable Logic Gate Networks* (5); arXiv:2609.15545 *The Token Before the Value Is the Key* (5); arXiv:2611.33748 *REFORGE: LLM-Assisted RTL Bug Repair with Structured Context and Verif…* (5); arXiv:1410.5401 *Neural Turing Machines* (4); arXiv:1810.00184 *Stakeholders in Explainable AI* (4); arXiv:1901.10002 *A Framework for Understanding Sources of Harm throughout the Machine L…* (4)

**Shannon-capacity/graph-theory/combinatorics** — Baumert et al. 1971 *# Known Baumert et al. (1971) size-33 IS in C7^3, or construct cleanly…* (21); arXiv:2608.30273 *Strengthening Recursive Constructions for Zero-Error Shannon Capacity* (19); arXiv:2607.27869 *A Recursive Construction Improving the Lower Bound on the Shannon Capa…* (15); arXiv:2607.29681 *Lean-verified lower bounds for the Shannon capacity of odd cycles* (15); arXiv:2607.21517 *Improved lower bounds for the Shannon capacity of odd cycles* (13); arXiv:1802.00476 *On a fractional version of Haemers' bound* (10)

**linear-attention/SSM/recurrent** — arXiv:2412.06464 *Gated Delta Networks: Improving Mamba2 with Delta Rule* (22); arXiv:2402.18668 *Simple linear attention language models balance the recall-throughput …* (16); arXiv:2404.08819 *The Illusion of State in State-Space Models* (16); arXiv:2501.00663 *Titans: Learning to Memorize at Test Time* (11); arXiv:2212.14052 *Hungry Hungry Hippos: Towards Language Modeling with State Space Model…* (10); arXiv:2402.01032 *Repeat After Me: Transformers are Better than State Space Models at Co…* (10)

**geometric/equivariant/Hopf/SH/hyperbolic** — arXiv:2607.18450 *Standard Model Symmetries and the Nested Embeddings of $\mathbb{R}\sub…* (27); Nickel & Kiela 2017 *\bibitem[Nickel and Kiela(2017)]{nickel2017poincare}* (24); Ganea et al. 2018 *[Nickel and Kiela, 2017, Ganea et al., 2018]. We use a Hopf-style para…* (13); arXiv:1705.08039 *Poincaré Embeddings for Learning Hierarchical Representations* (11); arXiv:2305.18415 *Geometric Algebra Transformer* (10); arXiv:2505.24722 *HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Expert…* (10)

**matmul-free/ternary/low-bit** — arXiv:2406.02528 *Scalable MatMul-free Language Modeling* (58); arXiv:2407.00088 *T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on …* (35); arXiv:2410.16144 *1-bit AI Infra: Part 1.1, Fast and Lossless BitNet b1.58 Inference on …* (17); arXiv:2402.17764 *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits* (15); arXiv:2504.12285 *BitNet b1.58 2B4T Technical Report* (13); arXiv:1602.02830 *Binarized Neural Networks: Training Deep Neural Networks with Weights …* (8)

**quantization/QAT/compression** — arXiv:2504.19874 *TurboQuant: Online Vector Quantization with Near-optimal Distortion Ra…* (37); Zandieh et al. 2025 *by destroying angular structure with rotation before quantization [Zan…* (16); arXiv:1903.05662 *Understanding Straight-Through Estimator in Training Activation Quanti…* (12); arXiv:1308.3432 *Estimating or Propagating Gradients Through Stochastic Neurons for Con…* (10); arXiv:2402.04396 *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Latt…* (10); bib:turboquant : extreme kv -cache compressi… *TurboQuant : Extreme KV -Cache Compression via Angular Rotation-Invari…* (9)

**MoE/routing/sparsity** — Fedus et al. 2022 *machinery (Shazeer et al., 2017; Fedus et al., 2022). That recipe work…* (72); Lepikhin et al. 2021 *gate during training [Shazeer et al., 2017, Lepikhin et al., 2021, Fed…* (19); Lewis et al. 2021 *ring training [Shazeer et al., 2017, Lepikhin et al., 2021, Fedus et a…* (19); bib:outrageously large neural networks: the … *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Expe…* (14); bib:switch transformers: scaling to trillion… *Switch Transformers: Scaling to Trillion Parameter Models with Simple …* (14); arXiv:2003.05997 *Efficient Content-Based Sparse Attention with Routing Transformers* (10)

**datasets/benchmarks/eval** — arXiv:1609.07843 *Pointer Sentinel Mixture Models* (74); Merity et al. 2016 *- PPMI co-occurrence matrix built from WikiText-2 (Merity et al. 2016)* (53); Marcus et al. 1993 *on Penn Treebank (Marcus et al., 1993) and WikiText-2. That setting is…* (35); bib:building a large annotated corpus of e n… *Building a Large Annotated Corpus of E nglish: The Penn* (14); arXiv:2603.26611 *Benchmarking Tabular Foundation Models for Conditional Density Estimat…* (3); arXiv:2611.34920 *$μ$-Bench: Benchmarking Multi-User Task Completion in Shared Interacti…* (3)

**LLM-training/scaling/optimization** — arXiv:2203.15556 *Training Compute-Optimal Large Language Models* (9); arXiv:2305.07759 *TinyStories: How Small Can Language Models Be and Still Speak Coherent…* (9); arXiv:2512.17351 *Physics of Language Models: Part 4.1, Architecture Design and the Magi…* (8); arXiv:2505.24832 *How much do language models memorize?* (7); arXiv:2307.08621 *Retentive Network: A Successor to Transformer for Large Language Model…* (6); arXiv:2406.19146 *Resolving Discrepancies in Compute-Optimal Scaling of Language Models* (6)

**analysis/spectral/math-physics** — doi:10.1038/s41567-026-03442-w *The extraction of work from hidden degrees of freedom* (15); bib:algebraic topology *Algebraic Topology* (14); arXiv:2509.21672 *An $L$-function Approach to Two-Dimensional Conformal Field Theory* (5); arXiv:2601.22471 *On the undecidability of quantum channel capacities* (5); arXiv:2607.10677 *From Self-Attention to Connection Laplacian: A Unified Operator View o…* (5); arXiv:1611.01144 *Categorical Reparameterization with Gumbel-Softmax* (4)

**attention/transformer-core** — arXiv:1706.03762 *Attention Is All You Need* (35); Vaswani et al. 2017 *state is mixed by attention and then processed by a dense feed-forward…* (16); arXiv:2505.16381 *PaTH Attention: Position Encoding via Accumulating Householder Transfo…* (13); arXiv:2001.04451 *Reformer: The Efficient Transformer* (6); arXiv:2606.12059 *Attention by Synchronization in Coupled Oscillator Networks* (6); arXiv:2203.08913 *Memorizing Transformers* (5)

**CS-systems/PL/logic-other** — arXiv:1709.00084 *Behavior Trees in Robotics and AI: An Introduction* (17); arXiv:2011.13416 *Overcoming Failures of Imagination in AI Infused System Development an…* (7); arXiv:2011.08512 *Preventing Repeated Real World AI Failures by Cataloging Incidents: Th…* (4); arXiv:2611.33741 *FlashProve-Next: Verifiable Inference for Production LLM APIs* (4); arXiv:2611.34835 *Full Structure Recovery of Linearized Reed-Solomon Codes* (4); arXiv:1011.5200 *The Power of Simple Tabulation Hashing* (3)

**ecosystem-internal** — zenodo:19243034 *Angular Manifold Routing: Sublinear Compute Reduction via Hopf-Base Se…* (57); zenodo:19068826 *UOR Framework* (25); zenodo:24383968 *afflom/verdant-engine: Verdant Engine v1.1.0 (Self-Hosted Stitch .holo…* (21); zenodo:20045543 *Canonical Explorations in Geometric Routing* (9); zenodo:20091456 *Topological Phase Transport and Thermodynamic Stability in Prime Align…* (6); bib:angular manifold routing: sublinear comp… *Angular Manifold Routing: Sublinear Compute Reduction via Hopf-Base Se…* (3)

**embeddings/representation-geometry** — Levy & Goldberg 2014 *\bibitem[Levy and Goldberg(2014)]{levy2014neural}* (22); bib:distributed representations of words and… *Distributed Representations of Words and Phrases and their Composition…* (14); bib:glove : global vectors for word represen… *GloVe : Global Vectors for Word Representation* (14); arXiv:2311.10217 *A Language and Its Dimensions: Intrinsic Dimensions of Language Fracta…* (8); arXiv:2508.01010 *v-PuNNs: van der Put Neural Networks for Transparent Ultrametric Repre…* (7); Mikolov et al. 2013 *n PPMI-SVD embeddings derived from standard distributional semantics p…* (6)

**math-other** — arXiv:1111.4452 *Dimension reduction by random hyperplane tessellations* (3); arXiv:2508.08494 *Pascal's Matrix, Point Counting on Elliptic Curves and Prolate Spheroi…* (3); arXiv:2611.34419 *Decision-Focused Learning for Multistage Stochastic Programs, with App…* (3); arXiv:2611.34452 *Global Convergence of Second-Order Methods for Physics-Informed Neural…* (3); arXiv:2611.34495 *Efficient Data Fusion in Distributionally Robust Optimization* (3); arXiv:2611.34679 *Boundary Observability for a Class of Degenerate Kolmogorov-Type Equat…* (3)

**VSA/HDC/holographic** — arXiv:2106.05268 *Vector Symbolic Architectures as a Computing Framework for Emerging Ha…* (6); arXiv:2109.02157 *Learning with Holographic Reduced Representations* (6); arXiv:2512.14709 *Attention as Binding: A Vector-Symbolic Perspective on Transformer Rea…* (6); arXiv:2301.10352 *Capacity Analysis of Vector Symbolic Architectures* (4); arXiv:2509.25045 *Hyperdimensional Probe: Decoding LLM Representations via Vector Symbol…* (4); arXiv:2003.11458 *Commentaries on "Learning Sensorimotor Control with Neuromorphic Senso…* (3)

**interpretability** — arXiv:2602.03655 *Sequential Group Composition: A Window into the Mechanics of Deep Lear…* (10); arXiv:2606.02993 *Neural Networks Provably Learn Spectral Representations for Group Comp…* (10); arXiv:2611.34494 *The Monge Optimal Transport Barycenter Problem with Adaptive Features* (3); arXiv:2004.03021 *LogicNets: Co-Designed Neural Networks and Circuits for Extreme-Throug…* (2); https://aclanthology.org/W02-1001/ *- [Collins2002 structured perceptron](https://aclanthology.org/W02-100…* (2); arXiv:2006.08381 *DreamCoder: Growing generalizable, interpretable knowledge with wake-s…* (1)

**systems/kernels/inference** — arXiv:2603.29129 *Computing FFTs at Target Precision Using Lower-Precision FFTs* (6); arXiv:2611.34597 *$μ$MPC: Microsecond-Scale Nonlinear and World Model Control from Edge …* (3); https://papers.nips.cc/paper_files/paper/2004/hash/eb06b9db0… *not evidence of geometric necessity. Primary-source [semi-Markov segme…* (3); arXiv:1904.00938 *LUTNet: Rethinking Inference in FPGA Soft Logic* (2); arXiv:2304.03039 *A computation of D(9) using FPGA Supercomputing* (2); arXiv:2511.12340 *LILogic Net: Compact Logic Gate Networks with Learnable Connectivity f…* (2)

**Lean/formal-methods** — Itty et al. 2026 *0$), [Gao (2026)](https://arxiv.org/pdf/2607.27869) (`3.2587891539`, $…* (4); bib:the lean mathematical library *The Lean mathematical library* (2); bib:the lean~4 theorem prover and programmin… *The Lean~4 theorem prover and programming language* (2); arXiv:1910.09336 *The Lean mathematical library* (1); arXiv:2205.08354 *Constructive Analysis in the Agda Proof Assistant* (1); Chen & Manning 2019 *ons. [CoQA dataset and licenses](https://stanfordnlp.github.io/coqa/) …* (1)

**E8/lattices/H4/sphere-packing/coding** — arXiv:2611.18541 *No free lattice contains an infinite ascending chain of copies of FL(3…* (2); bib:a group-theoretic approach to shannon ca… *A group-theoretic approach to Shannon capacity of graphs and a limit t…* (2); https://en.wikipedia.org/wiki/Periodic_table_(crystal_struct… *oupIUPAC":11,"Period":6,"CrystalLatticeStructure":"FCC","CrystalLattic…* (2); https://pmc.ncbi.nlm.nih.gov/articles/PMC4786034/ *[primary construction paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC…* (2); arXiv:2611.21608 *Latent Lattice Language Models* (1); arXiv:cond-mat/0004037 *Vortex lattices in a stirred Bose-Einstein condensate* (1)

## 4. Casey's own publications

Search: Zenodo API `creators.name` in {"Allard, L. Charles", "ALLARD, CASEY", "Allard, Casey", "Casey Allard", …} returned 23 records (7 publications, 16 software snapshots). arXiv author search (`au:Allard_C`, `au:Allard_L`, `au:Allard_Casey`) found no paper by Casey (only unrelated C. Allard / E. L. Allard). Six publications carry the creator name **Allard, L. Charles** and one **ALLARD, CASEY**; the software snapshots carry **Casey Allard**. The L. Charles Allard records are attributed to Casey here because their titles and topics match work in Casey's repositories (geometric routing, Hopf phase transport, Shannon C7 in `shannon`); this is an inference to confirm with Casey.

### Publications

| Zenodo id (concept) | date | title | DOI | id cited in repos (mentions) | title string found in (files) |
|---|---|---|---|---|---|
| 24722103 (24722101) | 2026-12-01 | Pure-Kernel Lean-Verified Lower Bounds on the Shannon Capacity of C7 and Its Complement | 10.5281/zenodo.24722103 | — | shannon 5 |
| 20370068 (20370067) | 2026-05-24 | Discrete Prime-Aligned Hex-Hive Topologies, Continuous Hopf Phase Transport, and Thermodynamic Stability in Recurrent Dynamical Systems | 10.5281/zenodo.20370068 | uor-r4 (1) | Prime-Analysis 3, prime-router 1, uor-r4 3 |
| 20091456 (20091455) | 2026-05-09 | Topological Phase Transport and Thermodynamic Stability in Prime Aligned Multi-Agent Routing Manifolds | 10.5281/zenodo.20091456 | Prime-Analysis (3), prime-router (2), uor-r4 (1) | Prime-Analysis 2, prime-router 1, uor-r4 4 |
| 20045543 (20045542) | 2026-05-06 | Canonical Explorations in Geometric Routing | 10.5281/zenodo.20045543 | uor-r4 (4), Prime-Analysis (3), prime-router (2) | Prime-Analysis 2, prime-router 1, uor-r4 6 |
| 20009490 (20009489) | 2026-05-03 | Targeted Isolation of High-Resonance Mersenne Candidate via Iterative Symmetry Reduction and Spectral Alignment | 10.5281/zenodo.20009490 | uor-r4 (1) | uor-r4 1 |
| 19935276 (19935275) | 2026-05-01 | Universal Closure Regimes: A Geometric Taxonomy of Architectural and Additive Manifolds | 10.5281/zenodo.19935276 | uor-r4 (1) | Prime-Analysis 2, uor-r4 1 |
| 19243034 (19243033) | 2026-03-27 | Angular Manifold Routing: Sublinear Compute Reduction via Hopf-Base Sector Discretization | 10.5281/zenodo.19243034 | Prime-Analysis (38), AI-Research (11), uor-r4 (6), prime-router (2) | AI-Research 27, Prime-Analysis 55, prime-router 1, uor-r4 2 |

### Software records (archives of the repos)

| Zenodo id | date | title | creators |
|---|---|---|---|
| 24793521 | 2026-12-03 | R4-Laboratories/MUDBenchmark: v0.91.110 | Casey Allard; Yassine Amraoui |
| 24636816 | 2026-11-28 | R4-Laboratories/UOR-RoadRash: Source snapshot 2026-11-28 (archive only) | Casey Allard |
| 24636810 | 2026-11-28 | R4-Laboratories/SpiralCore: Source snapshot 2026-11-28 (archive only) | Casey Allard |
| 24636814 | 2026-11-28 | R4-Laboratories/uor-cs1.618: Source snapshot 2026-11-28 (archive only) | Casey Allard |
| 24636806 | 2026-11-28 | R4-Laboratories/Prime-Analysis: Source snapshot 2026-11-28 (archive only) | Casey Allard |
| 24636804 | 2026-11-28 | R4-Laboratories/AI-Research: Source snapshot 2026-11-28 (archive only) | Casey Allard |
| 24636808 | 2026-11-28 | R4-Laboratories/r4-laboratories: Source snapshot 2026-11-28 (archive only) | Casey Allard |
| 24636801 | 2026-11-28 | R4-Laboratories/angular-routing: Source snapshot 2026-11-28 (archive only) | Casey Allard |
| 24636791 | 2026-11-28 | Casey-allard/lexlean-r4: Source snapshot 2026-11-28 (archive only) | Casey Allard |
| 24636799 | 2026-11-28 | R4-Laboratories/prime-router: Source snapshot 2026-11-28 (archive only) | Casey Allard; Alex Flom |
| 24636795 | 2026-11-28 | Casey-allard/shannon: Source snapshot 2026-11-28 (archive only) | Casey Allard; GitHub Web Flow |
| 24636793 | 2026-11-28 | Casey-allard/prime-router: Source snapshot 2026-11-28 (archive only) | Casey Allard; Alex Flom |
| 24636780 | 2026-11-28 | Casey-allard/AI-Research: Source snapshot 2026-11-28 (archive only) | Casey Allard |
| 24636787 | 2026-11-28 | Casey-allard/EchoBraid: Source snapshot 2026-11-28 (archive only) | Casey Allard |
| 24636785 | 2026-11-28 | Casey-allard/angular-routing: Source snapshot 2026-11-28 (archive only) | Casey Allard |
| 24636489 | 2026-11-28 | UOR-R4 Geometric Language Model | Allard, Casey; UOR Foundation |

Record 24636489 is cited by id nowhere; title "UOR-R4 Geometric Language Model" appears in uor-r4 179, lexlean-r4 9, SpiralCore 2 files (it is the project name).

### Other Zenodo records cited in the repos

| record | title | creators | year | mentions | repos |
|---|---|---|---|---:|---|
| 19068826 | UOR Framework | The UOR Foundation | 2026 | 25 | uor-framework (10), uor-r4 (9), Prime-Analysis (6) |
| 24383968 | afflom/verdant-engine: Verdant Engine v1.1.0 (Self-Hosted Stitch .holo + Rust Crates) | Alex Flom | 2026 | 21 | verdant-engine (17), verdant-studio (4) |
| 18673701 | Q-Jamba: Quaternion-Native Hybrid State-Space Language Models with 3.4× Parameter Compression | Aleksej Dzigirej | 2026 | 4 | uor-r4 (4) |
| 19881972 | The extraction of work from hidden degrees of freedom | CHINNAKANNA MURUGA, Lokesh | 2026 | 3 | SpiralCore (3) |
| 18729608 | HELM 100M Checkpoints | He, Neil | 2026 | 2 | uor-r4 (2) |
| 23584719 | Spiral°∆•Core: A Deterministic Edge OS for Stateful Computation. | Wood, Matthew | 2026 | 1 | rule30 (1) |
| 24837393 | A 700-coordinate code for the Shannon capacity of the seven-cycle | Ahmed, Mustafa | 2026 | 1 | shannon (1) |

Zenodo 19068826 "UOR Framework" (The UOR Foundation) and 24383968 "Verdant Engine" (Alex Flom) are ecosystem records by collaborators; 18673701 Q-Jamba, 18729608 HELM checkpoints, 19881972 (same paper as doi:10.1038/s41567-026-03442-w) and 24837393 are third-party. 23584719 "Spiral°∆•Core" lists Matthew Wood as creator; its relation to R4-Laboratories/SpiralCore is not known from the corpus (cited once, in rule30).

## 5. References that look central to mechanisms

Rule: cited at least once from a code file (rs, ts, tsx, js, py, lean, sh, ipynb) or a decision-type doc (path contains plan, spec, design, decision, findings, report, ledger, result, experiment, ablation, status, handoff, architecture, roadmap, paper, CLAUDE.md, AGENTS.md), and not only from bibliography files, PDFs or archived JSON. Sorted by code+decision mentions. First location shown is the highest-ranked (code first).

438 references meet the rule; the top 120 follow (all are flagged `central=Y` in the TSV).

| ref | title | topic | code | dec | total | first location |
|---|---|---|---:|---:|---:|---|
| doi:10.1134/s0081543817010163 | Distribution of zeta zeros and the oscillation of the error term of th… | number-theory/primes/zeta/RH | 45 | 0 | 57 | uor-r4:projects/riemann-lean/code/formal/lean/PrimeRiemannBridgeAsymptoticImportedBoundary… |
| arXiv:1609.07843 | Pointer Sentinel Mixture Models | datasets/benchmarks/eval | 9 | 14 | 74 | AI-Research:ai-router/router-research/hopf_routing_demo.py:73 |
| arXiv:2406.02528 | Scalable MatMul-free Language Modeling | matmul-free/ternary/low-bit | 9 | 13 | 58 | lexlean-r4:crates/wasm/js/app/01_studio_chat_preview.js:4672 |
| Merity et al. 2016 | - PPMI co-occurrence matrix built from WikiText-2 (Merity et al. 2016) | datasets/benchmarks/eval | 18 | 3 | 53 | AI-Research:ai-router/router-research/hopf_routing_demo.py:61 |
| Baumert et al. 1971 | # Known Baumert et al. (1971) size-33 IS in C7^3, or construct cleanly… | Shannon-capacity/graph-theory/combinatorics | 15 | 4 | 21 | shannon:research/c7_frontier_v2/stage6/exp6a1_minrk/audit_exp6a1.py:446 |
| zenodo:19243034 | Angular Manifold Routing: Sublinear Compute Reduction via Hopf-Base Se… | ecosystem-internal | 0 | 18 | 57 | AI-Research:ai-router/router-research/papers/SUBMISSION_CHECKLIST.md:64 |
| arXiv:2107.06506 | Counting zeros of the Riemann zeta function | number-theory/primes/zeta/RH | 17 | 1 | 36 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/a2_infinite_tail_lemma_sk… |
| arXiv:2504.19874 | TurboQuant: Online Vector Quantization with Near-optimal Distortion Ra… | quantization/QAT/compression | 0 | 15 | 37 | AI-Research:ai-router/paper1_arxiv_rebuild_v4/main.tex:331 |
| zenodo:19068826 | UOR Framework | ecosystem-internal | 13 | 0 | 25 | Prime-Analysis:research/routing-infrastructure/r4-prime-router-wasm/uor_standards/UOR-Fram… |
| Nickel & Kiela 2017 | \bibitem[Nickel and Kiela(2017)]{nickel2017poincare} | geometric/equivariant/Hopf/SH/hyperbolic | 0 | 9 | 24 | AI-Research:ai-router/paper1_arxiv_rebuild_v4/main.tex:313 |
| Levy & Goldberg 2014 | \bibitem[Levy and Goldberg(2014)]{levy2014neural} | embeddings/representation-geometry | 0 | 9 | 22 | AI-Research:ai-router/paper1_arxiv_rebuild_v4/main.tex:293 |
| arXiv:2403.05530 | Gemini 1.5: Unlocking multimodal understanding across millions of toke… | memory/retrieval/long-context | 9 | 0 | 10 | lexlean-r4:crates/wasm/js/app/01_studio_chat_preview.js:5416 |
| Salesforce/wikitext | https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikit… | datasets/benchmarks/eval | 9 | 0 | 9 | AI-Research:ai-router/router-research/papers/release_bundle/generate_ppmi_proxy.py:24 |
| karpathy/tinyllamas | wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15… | models (HF) | 0 | 9 | 9 | uor-r4:archive/handoff/cloud-20260928/sandbox/lab/exp/train2/llama2c_README.md:34 |
| openai-community/gpt2 | { name: "https://huggingface.co/openai-community/gpt2/resolve/main/con… | models (HF) | 2 | 7 | 9 | Hologram:shell/test/names.test.mjs:463 |
| arXiv:2407.00088 | T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on … | matmul-free/ternary/low-bit | 0 | 7 | 35 | uor-r4:archive/evidence/external-codex-audit-2026-09-28/packet/RESEARCH_DECISION.md:78 |
| arXiv:2305.07759 | TinyStories: How Small Can Language Models Be and Still Speak Coherent… | LLM-training/scaling/optimization | 0 | 7 | 9 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/arch.md:104 |
| arXiv:2405.04434 | DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts La… | MoE/routing/sparsity | 7 | 0 | 7 | lexlean-r4:crates/wasm/js/app/01_studio_chat_preview.js:4195 |
| arXiv:2607.18450 | Standard Model Symmetries and the Nested Embeddings of $\mathbb{R}\sub… | geometric/equivariant/Hopf/SH/hyperbolic | 4 | 2 | 27 | uor-r4:crates/uor-r4-core/src/cayley_dickson.rs:2 |
| zenodo:24383968 | afflom/verdant-engine: Verdant Engine v1.1.0 (Self-Hosted Stitch .holo… | ecosystem-internal | 6 | 0 | 21 | verdant-engine:crates/conformance/tests/engine/governance.rs:1336 |
| arXiv:2608.30273 | Strengthening Recursive Constructions for Zero-Error Shannon Capacity | Shannon-capacity/graph-theory/combinatorics | 2 | 4 | 19 | shannon:ShannonC7/LayeredSubstLower.lean:10 |
| arXiv:2404.08819 | The Illusion of State in State-Space Models | linear-attention/SSM/recurrent | 0 | 6 | 16 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/arch.md:119 |
| arXiv:2605.27646 | Hurwitz Quaternion Multiplicative Quantization for KV Cache Compressio… | quantization/QAT/compression | 0 | 6 | 7 | uor-r4:archive/handoff/cloud-20260928/sandbox/draft/FINAL_committed.md:114 |
| arXiv:1912.00853 | Oscillations of the error term in the prime number theorem | number-theory/primes/zeta/RH | 2 | 3 | 19 | uor-r4:projects/riemann-lean/code/formal/lean/PrimeRiemannBridgeConcretePackInstantiation.… |
| arXiv:2407.04620 | Learning to (Learn at Test Time): RNNs with Expressive Hidden States | linear-attention/SSM/recurrent | 4 | 1 | 9 | lexlean-r4:crates/wasm/js/app/01_studio_chat_preview.js:4673 |
| arXiv:2401.04088 | Mixtral of Experts | MoE/routing/sparsity | 5 | 0 | 6 | lexlean-r4:crates/wasm/js/app/01_studio_chat_preview.js:5446 |
| arXiv:2411.12537 | Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues | linear-attention/SSM/recurrent | 0 | 5 | 6 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/arch.md:158 |
| arXiv:2312.04927 | Zoology: Measuring and Improving Recall in Efficient Language Models | memory/retrieval/long-context | 0 | 4 | 33 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/arch.md:144 |
| arXiv:1907.05242 | Large Memory Layers with Product Keys | memory/retrieval/long-context | 1 | 3 | 17 | uor-r4:crates/uor-r4-training/src/stack_memory.rs:2 |
| arXiv:2410.16144 | 1-bit AI Infra: Part 1.1, Fast and Lossless BitNet b1.58 Inference on … | matmul-free/ternary/low-bit | 0 | 4 | 17 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/arch.md:183 |
| arXiv:2204.10140 | Murmurations of elliptic curves | number-theory/primes/zeta/RH | 0 | 4 | 12 | SpiralCore:archive/labs/d23-learning-law-design-2026-10-12/README.md:49 |
| arXiv:2402.04396 | QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Latt… | quantization/QAT/compression | 0 | 4 | 10 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/arch.md:148 |
| zenodo:20045543 | Canonical Explorations in Geometric Routing | ecosystem-internal | 0 | 4 | 9 | Prime-Analysis:research/theoretical-mathematics/geometric-routing-hopf/Prime R4 Router Res… |
| roneneldan/TinyStories | "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/" | datasets/benchmarks/eval | 1 | 3 | 7 | uor-r4:tools/r4-softmax-trainer/src/r4_softmax_trainer/constants.py:29 |
| arXiv:2406.11235 | QTIP: Quantization with Trellises and Incoherence Processing | quantization/QAT/compression | 0 | 4 | 6 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:25 |
| arXiv:2502.02617 | PolarQuant: Quantizing KV Caches with Polar Transformation | quantization/QAT/compression | 0 | 4 | 4 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:53 |
| arXiv:math-ph/0505052 | Toward verification of the Riemann hypothesis: Application of the Li c… | number-theory/primes/zeta/RH | 4 | 0 | 4 | f1:F1Square/Analysis/ArchTrend.lean:7 |
| unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF | on:`Q4_K / Q6_K`,sizeLabel:`18.56 GB`,approximateBytes:18556689568,url… | models (HF) | 4 | 0 | 4 | VerdantUI:docs/assets/cognitiveObserver-B3tkERjc.js:1 |
| https://en.wikipedia.org/wiki/RISC-V | AbstractURL: "https://en.wikipedia.org/wiki/RISC-V", | other/unclassified | 4 | 0 | 4 | lexlean-r4:relay/relay.test.mjs:291 |
| https://en.wikipedia.org/wiki/Tide_pool | art: [{ name: "Wikipedia", itemListElement: [{ item: { name: "Tide poo… | other/unclassified | 4 | 0 | 4 | Hologram:shell/test/agent-web-tools.test.mjs:83 |
| arXiv:2412.06464 | Gated Delta Networks: Improving Mamba2 with Delta Rule | linear-attention/SSM/recurrent | 0 | 3 | 22 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/arch.md:77 |
| arXiv:2602.04022 | The Riemann Hypothesis: Past, Present and a Letter Through Time | number-theory/primes/zeta/RH | 0 | 3 | 20 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/output/k1_blocker_externa… |
| arXiv:2607.27869 | A Recursive Construction Improving the Lower Bound on the Shannon Capa… | Shannon-capacity/graph-theory/combinatorics | 0 | 3 | 15 | shannon:external/c7_proof_bundle/THEOREM_LEDGER.md:7 |
| arXiv:1903.05662 | Understanding Straight-Through Estimator in Training Activation Quanti… | quantization/QAT/compression | 0 | 3 | 12 | uor-r4:archive/history/github-archive-2026-10-15/markdown/0820-roadmap-uor-r4-grounded-mem… |
| arXiv:2202.01837 | Oscillation of the remainder term in the prime number theorem of Beurl… | number-theory/primes/zeta/RH | 0 | 3 | 12 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/output/k1_blocker_externa… |
| arXiv:2501.00663 | Titans: Learning to Memorize at Test Time | linear-attention/SSM/recurrent | 0 | 3 | 11 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:210 |
| arXiv:1802.00476 | On a fractional version of Haemers' bound | Shannon-capacity/graph-theory/combinatorics | 0 | 3 | 10 | shannon:research/c7_frontier_v2/stage6/exp6a1_minrk/algebra_stage6_report.md:13 |
| arXiv:1808.07438 | New lower bound on the Shannon capacity of C7 from circular graphs | Shannon-capacity/graph-theory/combinatorics | 0 | 3 | 10 | shannon:external/c7_proof_bundle/THEOREM_LEDGER.md:7 |
| arXiv:2305.13048 | RWKV: Reinventing RNNs for the Transformer Era | linear-attention/SSM/recurrent | 1 | 2 | 9 | uor-r4:crates/uor-r4-core/src/native_geometric/learner/lowbit_attention.rs:20 |
| arXiv:1902.08153 | Learned Step Size Quantization | quantization/QAT/compression | 0 | 3 | 8 | uor-r4:archive/integration/projected-recurrent-plan-2026-09-25.md:32 |
| arXiv:1905.07085 | An Introduction to Modern Enumerative Geometry with Applications to th… | geometric/equivariant/Hopf/SH/hyperbolic | 3 | 0 | 5 | f1:F1Square/Square/Lattice.lean:25 |
| Polak & Schrijver 2019 | tty et al. (2026)](https://arxiv.org/abs/2607.21517) (`3.2580207373`, … | other/unclassified | 0 | 3 | 4 | shannon:external/c7_proof_bundle/THEOREM_LEDGER.md:7 |
| arXiv:2404.07904 | HGRN2: Gated Linear RNNs with State Expansion | linear-attention/SSM/recurrent | 1 | 2 | 3 | uor-r4:crates/uor-r4-core/src/native_geometric/learner/lowbit_attention.rs:20 |
| arXiv:2511.07885 | Intelligence per Watt: Measuring Intelligence Efficiency of Local AI | CS-systems/PL/logic-other | 0 | 3 | 3 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:39 |
| arXiv:2603.26339 | Curvature-aware Expected Free Energy as an Acquisition Function for Ba… | ML/AI-other | 0 | 3 | 3 | AI-Research:ai-router/paper1_genre_notes.md:11 |
| arXiv:2603.26482 | SPECTRA: An Efficient Spectral-Informed Neural Network for Sensor-Base… | analysis/spectral/math-physics | 0 | 3 | 3 | AI-Research:ai-router/paper1_genre_notes.md:10 |
| arXiv:2603.26611 | Benchmarking Tabular Foundation Models for Conditional Density Estimat… | datasets/benchmarks/eval | 0 | 3 | 3 | AI-Research:ai-router/paper1_genre_notes.md:9 |
| arXiv:math/9810169 | The Explicit Formula in simple terms | number-theory/primes/zeta/RH | 3 | 0 | 3 | f1:F1Square/Analysis/Weil.lean:44 |
| bib:angular manifold routing: sublinear comp… | Angular Manifold Routing: Sublinear Compute Reduction via Hopf-Base Se… | ecosystem-internal | 0 | 3 | 3 | AI-Research:ai-router/router-research/papers/release_bundle/README.md:90 |
| doi:10.1109/tassp.1984.1164346 | Product code vector quantizers for waveform and voice coding | quantization/QAT/compression | 0 | 3 | 3 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:75 |
| doi:10.3755/jcrs.20.61 | Coral Reef Research and Conservation: Perspectives of the Japanese Cor… | other/unclassified | 3 | 0 | 3 | Hologram:shell/test/sources.test.mjs:179 |
| Qwen/Qwen2-0.5B-Instruct-GGUF | url: "https://huggingface.co/Qwen/Qwen2-0.5B-Instruct-GGUF/resolve/mai… | models (HF) | 3 | 0 | 3 | Prime-Analysis:research/routing-infrastructure/r4-prime-router-wasm/uor_standards/uor-addr… |
| Xenova/all-MiniLM-L6-v2 | url: "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx… | models (HF) | 3 | 0 | 3 | Prime-Analysis:research/routing-infrastructure/r4-prime-router-wasm/uor_standards/uor-addr… |
| stanfordnlp/glove | GLOVE_URL = "https://huggingface.co/stanfordnlp/glove/resolve/main/glo… | models (HF) | 3 | 0 | 3 | prime-router:glove_loader.py:19 |
| https://en.wikipedia.org/w/api.php?action=query&list=search&… | url: `https://en.wikipedia.org/w/api.php?action=query&list=search&srse… | other/unclassified | 3 | 0 | 3 | lexlean-r4:crates/wasm/js/bridge/02_rpc_studio_worker.js:1362 |
| https://en.wikipedia.org/wiki/${encodeURIComponent(String(hi… | url: `https://en.wikipedia.org/wiki/${encodeURIComponent(String(hit.ti… | other/unclassified | 3 | 0 | 3 | lexlean-r4:crates/wasm/js/bridge/02_rpc_studio_worker.js:1441 |
| https://en.wikipedia.org/wiki/Function_(mathematics | show('[wiki](https://en.wikipedia.org/wiki/Function_(mathematics))'); | other/unclassified | 2 | 1 | 3 | uor-r4:archive/web-studio-preact-2026-11/src/components/RichMessage.test.tsx:54 |
| https://en.wikipedia.org/wiki/Tide | .p-block a")].map((a) => a.href)), ["https://en.wikipedia.org/wiki/Tid… | Shannon-capacity/graph-theory/combinatorics | 3 | 0 | 3 | Hologram:shell/test/names.browser.test.mjs:487 |
| ggml-org/SmolVLM2-256M-Video-Instruct-GGUF | url: 'https://huggingface.co/ggml-org/SmolVLM2-256M-Video-Instruct-GGU… | models (HF) | 2 | 0 | 14 | VerdantUI:src/engine/modelCatalog.ts:498 |
| arXiv:2504.12285 | BitNet b1.58 2B4T Technical Report | matmul-free/ternary/low-bit | 0 | 2 | 13 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/arch.md:181 |
| arXiv:2505.16381 | PaTH Attention: Position Encoding via Accumulating Householder Transfo… | attention/transformer-core | 0 | 2 | 13 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:153 |
| arXiv:2607.21517 | Improved lower bounds for the Shannon capacity of odd cycles | Shannon-capacity/graph-theory/combinatorics | 0 | 2 | 13 | shannon:external/c7_proof_bundle/THEOREM_LEDGER.md:7 |
| arXiv:2112.04426 | Improving language models by retrieving from trillions of tokens | memory/retrieval/long-context | 0 | 2 | 12 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:207 |
| arXiv:2607.07386 | Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity | memory/retrieval/long-context | 0 | 2 | 12 | uor-r4:archive/evidence/external-codex-audit-2026-09-28/packet/RESEARCH_DECISION.md:75 |
| arXiv:2008.02217 | Hopfield Networks is All You Need | memory/retrieval/long-context | 0 | 2 | 11 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:208 |
| arXiv:1308.3432 | Estimating or Propagating Gradients Through Stochastic Neurons for Con… | quantization/QAT/compression | 0 | 2 | 10 | uor-r4:archive/history/github-archive-2026-10-15/markdown/0820-roadmap-uor-r4-grounded-mem… |
| arXiv:2402.01032 | Repeat After Me: Transformers are Better than State Space Models at Co… | linear-attention/SSM/recurrent | 0 | 2 | 10 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/arch.md:144 |
| arXiv:2502.10297 | DeltaProduct: Improving State-Tracking in Linear RNNs via Householder … | linear-attention/SSM/recurrent | 0 | 2 | 10 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:153 |
| arXiv:2505.24722 | HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Expert… | geometric/equivariant/Hopf/SH/hyperbolic | 0 | 2 | 10 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:222 |
| arXiv:2203.15556 | Training Compute-Optimal Large Language Models | LLM-training/scaling/optimization | 0 | 2 | 9 | uor-r4:archive/handoff/cloud-20260928/sandbox/lab/exp/train2/llama2c_README.md:174 |
| arXiv:2312.00752 | Mamba: Linear-Time Sequence Modeling with Selective State Spaces | linear-attention/SSM/recurrent | 0 | 2 | 9 | uor-r4:archive/corpus_induced_signed_transport_attention_plan_986.md:363 |
| arXiv:1602.02830 | Binarized Neural Networks: Training Deep Neural Networks with Weights … | matmul-free/ternary/low-bit | 0 | 2 | 8 | uor-r4:archive/integration/projected-recurrent-plan-2026-09-25.md:31 |
| arXiv:2311.10217 | A Language and Its Dimensions: Intrinsic Dimensions of Language Fracta… | embeddings/representation-geometry | 0 | 2 | 8 | uor-r4:docs/loop/tasks/end-to-end-integration/ncq-001s/ar017/REPORT.md:56 |
| arXiv:2309.16354 | Transformer-VQ: Linear-Time Transformers via Vector Quantization | quantization/QAT/compression | 0 | 2 | 7 | uor-r4:archive/evidence/external-codex-audit-2026-09-28/packet/RESEARCH_DECISION.md:73 |
| arXiv:2607.12789 | AVQ-Attention: Adaptive Vector-Quantized Attention | quantization/QAT/compression | 0 | 2 | 7 | uor-r4:archive/evidence/external-codex-audit-2026-09-28/packet/RESEARCH_DECISION.md:77 |
| Lample et al. 2019 | - **`crates/uor-r4-training/src/stack_memory.rs`: a product-key memory… | memory/retrieval/long-context | 0 | 2 | 7 | uor-r4:archive/handoff/cloud-20260928/sandbox/pr1437-body.md:28 |
| arXiv:2210.17323 | GPTQ: Accurate Post-Training Quantization for Generative Pre-trained T… | quantization/QAT/compression | 1 | 1 | 6 | uor-r4:crates/uor-r4-training/src/lut_export.rs:11 |
| arXiv:2307.08621 | Retentive Network: A Successor to Transformer for Large Language Model… | LLM-training/scaling/optimization | 0 | 2 | 6 | uor-r4:archive/corpus_induced_signed_transport_attention_plan_986.md:362 |
| arXiv:2511.22755 | Zeta Spectral Triples | number-theory/primes/zeta/RH | 0 | 2 | 6 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/output/k1_w16_external_st… |
| arXiv:2512.05357 | Universality of asymptotic graph homomorphism | Shannon-capacity/graph-theory/combinatorics | 0 | 2 | 6 | shannon:external/c7_proof_bundle/THEOREM_LEDGER.md:29 |
| https://www.lmfdb.org/L/download_zeros/1-1-1.1-r0-0-0 | "lmfdb": "https://www.lmfdb.org/L/download_zeros/1-1-1.1-r0-0-0", | number-theory/primes/zeta/RH | 2 | 0 | 6 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/fetch_zeta_zeros.py:22 |
| zenodo:20091456 | Topological Phase Transport and Thermodynamic Stability in Prime Align… | ecosystem-internal | 0 | 2 | 6 | Prime-Analysis:research/theoretical-mathematics/geometric-routing-hopf/Prime R4 Router Res… |
| arXiv:1703.10521 | An arithmetic site of Connes-Consani type for imaginary quadratic fiel… | number-theory/primes/zeta/RH | 1 | 1 | 5 | f1:F1Square.lean:9 |
| arXiv:1806.04418 | Quaternion Recurrent Neural Networks | linear-attention/SSM/recurrent | 0 | 2 | 5 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:127 |
| arXiv:2006.16236 | Transformers are RNNs: Fast Autoregressive Transformers with Linear At… | linear-attention/SSM/recurrent | 0 | 2 | 5 | uor-r4:archive/integration/geometric-core-architecture-2026-09-19.md:226 |
| arXiv:2310.11453 | BitNet: Scaling 1-bit Transformers for Large Language Models | matmul-free/ternary/low-bit | 0 | 2 | 5 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/physics.md:37 |
| arXiv:2602.03922 | Online Vector Quantized Attention | quantization/QAT/compression | 0 | 2 | 5 | uor-r4:archive/evidence/external-codex-audit-2026-09-28/packet/RESEARCH_DECISION.md:74 |
| arXiv:2607.10677 | From Self-Attention to Connection Laplacian: A Unified Operator View o… | analysis/spectral/math-physics | 0 | 2 | 5 | uor-r4:archive/corpus_induced_signed_transport_attention_plan_986.md:352 |
| arXiv:2611.33748 | REFORGE: LLM-Assisted RTL Bug Repair with Structured Context and Verif… | ML/AI-other | 2 | 0 | 5 | lexlean-r4:crates/wasm/tests/next_token_arch/empirical_challenge_m4_iter2_chal2.rs:581 |
| arXiv:1511.06464 | Unitary Evolution Recurrent Neural Networks | linear-attention/SSM/recurrent | 0 | 2 | 4 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:153 |
| arXiv:2001.08361 | Scaling Laws for Neural Language Models | LLM-training/scaling/optimization | 0 | 2 | 4 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/arch.md:105 |
| Itty et al. 2026 | 0$), [Gao (2026)](https://arxiv.org/pdf/2607.27869) (`3.2587891539`, $… | Lean/formal-methods | 0 | 2 | 4 | shannon:external/c7_proof_bundle/THEOREM_LEDGER.md:7 |
| styfeng/TinyDialogues | nyDialogues Dataset** is hosted on HuggingFace: [styfeng/TinyDialogues… | datasets/benchmarks/eval | 0 | 2 | 4 | uor-r4:archive/handoff/cloud-20260928/sandbox/lab/exp/train2/td_readme.md:15 |
| arXiv:2206.10708 | FlashSyn: Flash Loan Attack Synthesis via Counter Example Driven Appro… | CS-systems/PL/logic-other | 2 | 0 | 3 | lexlean-r4:crates/wasm/js/app/01_studio_chat_preview.js:5491 |
| arXiv:2310.06825 | Mistral 7B | ML/AI-other | 2 | 0 | 3 | lexlean-r4:crates/wasm/js/app/01_studio_chat_preview.js:5461 |
| arXiv:2402.10172 | OptiMUS: Scalable Optimization Modeling with (MI)LP Solvers and Large … | LLM-training/scaling/optimization | 2 | 0 | 3 | lexlean-r4:crates/wasm/js/app/01_studio_chat_preview.js:5431 |
| arXiv:2609.18966 | The Automaton Underneath: The Additive Input Pathway Is a Parasitic At… | ML/AI-other | 0 | 2 | 3 | uor-r4:archive/handoff/cloud-20260928/sandbox/reports/lit.md:154 |
| arXiv:2611.09501 | e-means: outperforming k-means (in one-tenth the epochs) | ML/AI-other | 0 | 2 | 3 | uor-r4:docs/loop/tasks/one-model-end-to-end/codex-31/REPORT.md:9 |
| arXiv:math/0101068 | Sur les Formules Explicites I: analyse invariante | number-theory/primes/zeta/RH | 2 | 0 | 3 | f1:F1Square/Analysis/BurnolAlpha.lean:6 |
| https://www.researchgate.net/publication/220115712_Improved_… | ://arxiv.org/abs/1808.07438) (`3.2578659668`, $d=5$), [Vesel & Žerovni… | Shannon-capacity/graph-theory/combinatorics | 0 | 2 | 3 | shannon:external/c7_proof_bundle/THEOREM_LEDGER.md:7 |
| arXiv:0805.1980 | The dbar steepest descent method for orthogonal polynomials on the rea… | analysis/spectral/math-physics | 0 | 2 | 2 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/external/riemann/Notes/Pa… |
| arXiv:0806.1974 | On the question of ergodicity for minimal group actions on the circle | math-other | 0 | 2 | 2 | shannon:research/stage19/probes/refs_c/The-Euclidean-plane-is.txt:3185 |
| arXiv:0911.3850 | Convergent Interpolation to Cauchy Integrals over Analytic Arcs with J… | math-other | 0 | 2 | 2 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/external/riemann/Notes/Pa… |
| arXiv:1401.2506 | Matrix Riemann-Hilbert problems with jumps across Carleson contours | number-theory/primes/zeta/RH | 0 | 2 | 2 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/external/riemann/Notes/Pa… |
| arXiv:1408.6022 | Canonical systems and de Branges spaces | number-theory/primes/zeta/RH | 0 | 2 | 2 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/external/riemann/Notes/Pa… |
| arXiv:1409.2068 | Quasi-Symmetries of Determinantal Point Processes | math-other | 0 | 2 | 2 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/external/riemann/Notes/Pa… |
| arXiv:1609.00027 | The Riemann zeta function and Gaussian multiplicative chaos: statistic… | number-theory/primes/zeta/RH | 0 | 2 | 2 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/external/riemann/Notes/Pa… |
| arXiv:1711.01590 | Asymptotics of Polynomials Orthogonal with respect to a Logarithmic We… | analysis/spectral/math-physics | 0 | 2 | 2 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/external/riemann/Notes/Pa… |
| arXiv:1809.03134 | The error term in the prime number theorem | number-theory/primes/zeta/RH | 0 | 2 | 2 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/output/proof_step_update_… |
| arXiv:1812.11729 | Universality and distribution of zeros and poles of some zeta function… | number-theory/primes/zeta/RH | 0 | 2 | 2 | Prime-Analysis:research/theoretical-mathematics/formal-math-lean/external/riemann/Notes/Pa… |

## 6. Models and datasets

**Casey's Hugging Face models** (7): `caseyallard/uor-r4-m1-model` (14, uor-r4 (14)); `caseyallard/uor-r4-geometric-214m` (5, uor-r4 (5)); `caseyallard/uor-r4-m2-question-reader` (5, uor-r4 (5)); `caseyallard/gemma-4-E4B-it-uor-r4-kl` (4, R4 (4)); `caseyallard/uor-r4-fbs-dual-c131` (3, uor-r4 (3)); `caseyallard/uor-r4-m1-discrete` (3, uor-r4 (3)); `caseyallard/Qwen2.5-1.5B-Instruct-uor-r4` (2, R4 (2))

**Casey's Hugging Face datasets** (3): `caseyallard/uor-r4-store` (234, uor-r4 (233), SpiralCore (1)); `caseyallard/spiralcore-experiment-artifacts` (16, SpiralCore (16)); `caseyallard/uor-r4-data` (12, uor-r4 (12))

**External HF models** (43): `ggml-org/SmolVLM2-256M-Video-Instruct-GGUF` (14, verdant-studio (12), VerdantUI (2)); `HuggingFaceH4/starchat-alpha` (13, uor-r4 (13)); `karpathy/tinyllamas` (9, uor-r4 (9)); `openai-community/gpt2` (9, Hologram (9)); `concedo/sdxs-512-tinySDdistilled-GGUF` (7, verdant-studio (6), VerdantUI (1)); `ggerganov/whisper.cpp` (7, verdant-studio (6), VerdantUI (1)); `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` (4, VerdantUI (4)); `HuggingFaceTB/SmolLM2-135M-Instruct` (3, lexlean-r4 (2), uor-r4 (1)); `Qwen/Qwen2-0.5B-Instruct-GGUF` (3, uor-r4 (1), uor-addr (1), +1); `Qwen/Qwen3-0.6B` (3, lexlean-r4 (3)); `Xenova/all-MiniLM-L6-v2` (3, uor-r4 (1), uor-addr (1), +1); `stanfordnlp/glove` (3, uor-r4 (2), prime-router (1)); `HF1BitLLM/Llama3-8B-1.58-100B-tokens` (2, uor-r4 (2)); `bartowski/Qwen2.5-Coder-14B-Instruct-GGUF` (2, VerdantUI (2)); `bartowski/Qwen2.5-Coder-32B-Instruct-GGUF` (2, VerdantUI (2)); `bartowski/Qwen2.5-Coder-7B-Instruct-GGUF` (2, VerdantUI (2)); `google/gemma-4-E4B-it` (2, R4 (2)); `microsoft/bitnet-b1.58-2B-4T` (2, uor-r4 (2)); `openai/clip-vit-large-patch14` (2, VerdantUI (2)); `HuggingFaceTB/SmolLM2-360M-Instruct` (1, lexlean-r4 (1)); `KevinAHM/pocket-tts-onnx` (1, Hologram (1)); `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (1, VerdantUI (1)); `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (1, VerdantUI (1)); `Qwen/Qwen3-1.7B` (1, lexlean-r4 (1)); `UsefulSensors/moonshine-base` (1, Hologram (1)); `Xenova/bge-small-en-v1.5` (1, Hologram (1)); `bartowski/Llama-3.2-3B-Instruct-GGUF` (1, VerdantUI (1)); `bartowski/Qwen2.5-Coder-0.5B-GGUF` (1, Hologram (1)); `bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF` (1, Hologram (1)); `example/model.gguf` (1, VerdantUI (1)); `hexgrad/Kokoro-82M` (1, Hologram (1)); `istupakov/parakeet-tdt-0.6b-v3-onnx` (1, Hologram (1)); `kyutai/pocket-tts` (1, Hologram (1)); `kyutai/tts-voices` (1, Hologram (1)); `nvidia/parakeet-tdt-0.6b-v3` (1, Hologram (1)); `openai/gpt-oss-120b` (1, uor-r4 (1)); `pipecat-ai/smart-turn-v3` (1, Hologram (1)); `rajpurkarlab/CTLink` (1, lexlean-r4 (1)); `some-org/some-model` (1, mvm (1)); `tensorblock/tiny-random-gpt2-GGUF` (1, vTensor (1))

**External HF datasets** (17): `Salesforce/wikitext` (9, Prime-Analysis (6), AI-Research (3)); `roneneldan/TinyStories` (7, uor-r4 (7)); `OpenAssistant/oasst2` (4, uor-r4 (4)); `styfeng/TinyDialogues` (4, uor-r4 (4)); `wikimedia/wikipedia` (4, uor-r4 (4)); `HuggingFaceTB/smoltalk` (3, uor-r4 (2), lexlean-r4 (1)); `HuggingFaceH4/ultrachat_200k` (2, uor-r4 (2)); `HuggingFaceTB/smollm-corpus` (2, uor-r4 (2)); `databricks/databricks-dolly-15k` (2, lexlean-r4 (2)); `sahil2801/CodeAlpaca-20k` (2, lexlean-r4 (2)); `uw-math-ai/theorem-matching` (2, shannon (2)); `yahma/alpaca-cleaned` (2, lexlean-r4 (2)); `embed2scale/S1-single-ship-downstream` (1, lexlean-r4 (1)); `rajpurkarlab/ReXGroundingCT` (1, lexlean-r4 (1)); `sarahcen/ai-supply-chain` (1, lexlean-r4 (1)); `stanfordnlp/coqa` (1, uor-r4 (1)); `teknium/OpenHermes-2.5` (1, lexlean-r4 (1))

**Named model families in prose/docs (code excluded)**: Claude (7180), DeepSeek (3096), Kimi (2444), GPT-2 (618), T5 (570), SmolLM2 (514), Gemini (223), BitNet (127), MatMul-free (99), Qwen3 (88), Mamba (57), BERT (48), Qwen2 (45), DeltaNet (38), Mamba-2 (36), Gated DeltaNet (33), Llama-3 (32), RWKV (32), Gemma (30), Llama-2 (30), Titans (23), GPT-4 (21), Qwen2.5 (20), RetNet (19), GLA (18), xLSTM (18), Hyena (17), Griffin (16), CLIP (14), Whisper (10), SmolLM (7), HGRN2 (4), RoBERTa (4), Falcon (2), Hawk (2), Phi-3 (2), Phi-4 (2), TinyLlama (2), DeepSeek-V3 (1), MiniCPM (1), Mistral (1), Pythia (1), nanoGPT (1)

**Named datasets/benchmarks in prose/docs**: WikiText-2 (748), Mathlib (552), TinyStories (393), C4 (392), SQuAD (132), MMLU (44), MNIST (38), WikiText (37), WikiText-103 (34), SmolTalk (30), UltraChat (29), OEIS (24), RULER (17), GSM8K (16), ImageNet (16), enwik9 (15), LMFDB (11), LongBench (11), GLUE (10), Magpie (9), HumanEval (8), CIFAR-10 (7), FineWeb-Edu (6), The Pile (6), tinyshakespeare (6), Cosmopedia (5), FineWeb (5), enwik8 (5), NIAH (3), Dolly (2), BabyLM (1), Common Crawl (1), Fashion-MNIST (1), OpenHermes (1), OpenWebMath (1), OpenWebText (1), PIQA (1), ProofNet (1), RedPajama (1), SlimPajama (1), WinoGrande (1)

"Claude", "Kimi", "DeepSeek", "Gemini" counts are mostly agent/tooling mentions (which AI wrote or reviewed the work), not model architectures; "T5" and "C4" include false positives.

## 7. GitHub repositories

**Ecosystem repos** (620 unique; top 30 by mentions): `uor-foundation/uor-r4` (53440); `r4-laboratories/spiralcore` (2056); `uor-foundation/prismpm` (1371); `casey-allard/mvm` (1319); `tinylabscom/mvm` (1179); `uor-foundation/uorust` (918); `uor-foundation/uor-framework` (603); `afflom/verdant-engine` (288); `uor-foundation/template` (245); `casey-allard/lexlean-r4` (148); `uor-foundation/lexlean` (142); `auser/lean4-prod` (139); `uor-foundation/uor-addr` (131); `uor-foundation/foundry` (89); `afflom/vtensor` (65); `afflom/stitch` (57); `tinylabscom/mvm-images` (55); `uor-foundation/uor-matmul` (54); `hologram-technologies/holospace` (52); `hologram-technologies/hologram` (48); `tinylabscom/mvm-packs` (45); `uor-foundation/.github` (39); `uor-foundation/prism` (37); `r4-laboratories/uor-r4` (36); `afflom/prism-devrel` (32); `afflom/uorust` (28); `uor-foundation/compression` (27); `afflom/wasm-gemm-gnaf` (24); `uor-foundation/kappa-registry` (19); `uor-foundation/atlas-12288` (18)

**External repos** (488 unique; top 50 by mentions, * = cited from code/decision docs): `rust-lang/crates.io-index`* (124); `ggml-org/llama.cpp`* (61); `interactiveadvertisingbureau/adcom` (59); `w3c/webref` (54); `wilcompute/w33-theory` (54); `cveproject/cve-schema` (48); `hazyresearch/zoology`* (46); `ucb-bar/berkeley-softfloat-3`* (43); `markrnd87-cmd/nemesis-theory` (29); `leanprover/lean4`* (28); `grpc/grpc` (27); `leanprover/elan`* (26); `webassembly/spec`* (24); `ggml-org/ggml`* (21); `mythologiq-labs-llc/qortara-logic-plugin`* (21); `onnx/onnx`* (21); `unicornd47-afk/goldsnnail`* (21); `o/r`* (19); `openai/openai-go` (19); `in-toto/attestation`* (18); `graph-and-geometric-learning/helm`* (17); `markrnd87-cmd/skrit-bit-0.1` (15); `pixaranimationstudios/openusd` (15); `karpathy/llama2.c`* (14); `rust-lang/cargo` (14); `zpsparks2026/falsifai-c7-shannon-capacity` (14); `blake3-team/blake3`* (13); `bytecodealliance/jco` (12); `cyclonedx/cyclonedx-property-taxonomy` (12); `kubernetes-sigs/windows-gmsa` (12); `modelcontextprotocol/modelcontextprotocol`* (12); `allar/ue5-style-guide` (11); `blake3-team/blake3-specs`* (11); `git/git` (11); `w3c/imsc` (11); `interactiveadvertisingbureau/openrtb2.x` (10); `leanprover-community/mathlib4` (10); `microsoft/bitnet`* (10); `arm-software/optimized-routines` (9); `leanprover/lean4export`* (9); `open-telemetry/semantic-conventions`* (9); `openvinotoolkit/openvino` (9); `wojzaremba/lstm`* (9); `drakestapleton/omega-helix` (8); `mustafa-sec/shannon-capacity-c7` (8); `omnibus-type/archivo` (8); `owner/repo`* (8); `rustsec/advisory-db`* (8); `the-tcpdump-group/libpcap`* (8); `casey/uor-r4`* (7)

## 8. Other URL domains (top 40)

uor.foundation (73748), uor-foundation.github.io (4269), registry.npmjs.org (2322), cursor.com (1541), claude.com (1208), rfc-editor.org (625), kubernetes.io (422), rust-lang.github.io (384), gnu.org (375), api.openai.com (373), chatgpt.com (361), schema.org (349), claude.ai (282), opencollective.com (225), iso.org (221), in-toto.io (219), afflom.github.io (218), datatracker.ietf.org (197), example.test (189), unicode.org (188), esm.sh (157), issues.oasis-open.org (140), infra.spec.whatwg.org (139), docs.grok.com (138), docs.oasis-open.org (138), unsplash.com (136), example.invalid (130), cdn.standards.iteh.ai (123), slsa.dev (123), cdn.jsdelivr.net (120), crates.io (119), html.spec.whatwg.org (112), webidl.spec.whatwg.org (109), images.unsplash.com (106), universal-coordinate-foundation.lovable.app (102), gethologram.ai (95), ctfe.sigstage.dev (90), code.visualstudio.com (82), hologram.foundation (80), docs.rs (72)

Scholarly URLs (OEIS, LMFDB, Wikipedia, OpenReview, NeurIPS, PMLR, …): 320 unique. Top 25 outside the studio set: https://papers.neurips.cc/paper/7780-hyperbolic-neural-networks.pdf (6); https://papers.nips.cc/paper/7213-poincare-embeddings-for-learning-hierarchical-representa… (6); https://pubmed.ncbi.nlm.nih.gov/6772241/ (6); https://www.lmfdb.org/L/download_zeros/1-1-1.1-r0-0-0 (6); https://aclanthology.org/2023.emnlp-main.194/ (5); https://aclanthology.org/P16-1154/ (5); https://en.wikipedia.org/wiki/ISO_3166-1 (5); https://proceedings.mlr.press/v97/cohen19d.html (5); https://aclanthology.org/2022.findings-emnlp.218/ (4); https://aclanthology.org/2023.emnlp-main.502/ (4); https://aclanthology.org/2023.emnlp-main.929/ (4); https://aclanthology.org/P17-1099/ (4); https://dlmf.nist.gov/14.30 (4); https://en.wikipedia.org/wiki/RISC-V (4); https://en.wikipedia.org/wiki/Tide_pool (4); https://proceedings.mlr.press/v162/dan22a.html (4); http://en.wikipedia.org/ (3); http://www.lmfdb.org (3); https://aclanthology.org/2020.findings-emnlp.394/ (3); https://aclanthology.org/P19-1145/ (3); https://aclanthology.org/P19-1334/ (3); https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(… (3); https://en.wikipedia.org/wiki/${encodeURIComponent(String(hit.title (3); https://en.wikipedia.org/wiki/Function_(mathematics (3); https://en.wikipedia.org/wiki/Tide (3)

## 9. Unresolved identifiers

29 arXiv/DOI/Zenodo ids could not be resolved. Most are truncated DOIs (the regex stopped at a parenthesis, e.g. `10.1016/0097-3165(…)`), DOI-shaped numbers, placeholders (`2401.99999`, `2611.9000x`, `2403.9990x`) or book DOIs OpenAlex does not index.

| ref | mentions | first context |
|---|---:|---|
| doi:10.1145/2967934.2968082 | 13 | tribution of the 24-item Hexad scale, citing Tondello et al. CHI PLAY 2016 (DOI 10.1145/2967934.2968082) and t… |
| doi:10.1201/9781003371519 | 9 | itecture","issuer":"Jason Gregory","edition":"4th edition, CRC Press, 2026, DOI 10.1201/9781003371519","canoni… |
| doi:10.7664/10.1510 | 4 | ly `log2(4096) = 12` bits/token. Widening to 128/256-token windows only reaches 10.7664/10.1510. The first eig… |
| doi:10.1017/cbo9780511811678 | 3 | "href": "https://doi.org/10.1017/CBO9780511811678" |
| arXiv:2403.99901 | 2 | <id>http://arxiv.org/abs/2403.99901v1</id> |
| arXiv:2403.99902 | 2 | <id>http://arxiv.org/abs/2403.99902v2</id> |
| doi:10.1007/s00039- | 2 | isoperimetry, Geometric and Functional Analysis 20 (2010), no. 2, 416–526. doi:10.1007/s00039- |
| doi:10.00709008/10 | 2 | 10.00709008/10 = 1.000709008 i.e within 0.1% |
| doi:10.00709008/9.869604397 | 2 | 10.00709008/9.869604397 = 1.013930212 i.e within 1% |
| arXiv:2401.99999 | 1 | <id>http://arxiv.org/abs/2401.99999</id> |
| arXiv:2611.90001 | 1 | arxiv_id: "2611.90001".to_string(), |
| arXiv:2611.90002 | 1 | arxiv_id: "2611.90002".to_string(), |
| arXiv:2611.90003 | 1 | arxiv_id: "2611.90003".to_string(), |
| arXiv:2611.90004 | 1 | arxiv_id: "2611.90004".to_string(), |
| doi:10.1002/(sici)1097-0312(199911)52:11&lt | 1 | \href{https://doi.org/10.1002/(SICI)1097-0312(199911)52:11&lt;1335::AID-CPA1&gt;3.0.CO;2-1}{\textit{Comm. Pure… |
| doi:10.1002/(sici)1097-0312(199912)52:12&lt | 1 | \href{https://doi.org/10.1002/(SICI)1097-0312(199912)52:12&lt;1491::AID-CPA2&gt;3.3.CO;2-R}{\textit{Comm. Pure… |
| doi:10.1007/3540-44669-9_48 | 1 | putation Theory, Lecture Notes in Computer Science, vol. 2138, pp. 424–427, doi:10.1007/3540-44669-9_48 (https… |
| doi:10.1017/cbo9781107295591.006 | 1 | - [Cambridge chapter listing (Tenenbaum)](https://doi.org/10.1017/CBO9781107295591.006) |
| doi:10.1126/sciadv | 1 | ic geometry of the olfactory space. Science Advances, 4(8):eaaq1458, 2018. doi: 10.1126/sciadv. |
| doi:10.1162/tacl_a_00623/118855/recogs-how-incidental-details-of-a-logical-form | 1 | - [ReCOGS](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00623/118855/ReCOGS-How-Incidental-Details-o… |
| doi:10.13140/rg.2.2.13865.47200 | 1 | DOI: 10.13140/RG.2.2.13865.47200 |
| doi:10.13140/rg.2.2.29973.91367 | 1 | DOI: 10.13140/RG.2.2.29973.91367 |
| doi:10.20775/th7 | 1 | Rand-H reaches (10.20775/TH7)^n = 3.07679^n > 3^n yet signed Rand-H fails |
| doi:10.22541/au.177091638.86025257 | 1 | https://www.authorea.com/doi/10.22541/au.177091638.86025257 9. Introduction to Cartan |
| doi:10.2307/1998052 | 1 | doi:10.2307/1998052 (https://doi.org/10.2307%2F1998052), JSTOR 1998052 (https://www.jstor.o |
| doi:10.4230/lipics | 1 | mension or degree, in APPROX/RANDOM 2024, LIPIcs 317, 62:1–62:24. doi:10.4230/LIPIcs. |
| doi:10.5220/00133824 | 1 | ; (ii) per-task numbers from "When Are 1.58 Bits Enough?" (SciTePress 2025, DOI 10.5220/00133824); (iii) wheth… |
| doi:10.1980/9.8995 | 1 | `-critical thresholds (`R=20` on `37`: `frob=10.6771/10.4403`; `R=21` on `41`: `10.1980/9.8995`; `R=24` on `53… |
| doi:10.6771/10.4403 | 1 | pha) = {20, 40, 36, 44}`, while `G4`-critical thresholds (`R=20` on `37`: `frob=10.6771/10.4403`; `R=21` on `4… |

Also flagged: arXiv:2401.12345 resolves to a real paper but is used as a placeholder id in examples; check context before relying on it.

## 10. Method notes

- Scripts (outside every clone): `/home/user/scripts/refs_extract.py` (walk + regex extraction, 4 processes), `refs_aggregate.py` (normalise, dedupe, title join, topics, centrality), `refs_render.py` (this file and the TSV), `parse_arxiv.py`, `refs_topic_overrides.json`. Raw matches: `/home/user/scripts/out/mentions.jsonl`; resolved metadata under `/home/user/scripts/out/resolved/`. All run with `python3 -I`.
- Corpus: R4, uor-r4 (depth-200 working tree), lexlean-r4, the b/c/d/e repos (incl. e/sigmatics) and `/mnt/user-data/uploads`. `.vendor` directories (e.g. vendored numpy in Prime-Analysis formal-math-lean) were skipped. `/home/user/src/full` (added by another agent) and the bare `uor-r4-commits.git` were not scanned, so references that exist only in older commits are missing.
- File types: md, mdx, tex, rst, txt, rs, ts, tsx, js, mjs, cjs, jsx, py, lean, toml, json, yaml, yml, html, ipynb, bib, cff, sh, org, adoc, plus PDFs via `pdftotext` (462 PDFs converted, 7 failed). Skipped directories: .git, node_modules, target, .lake, site-packages, .venv*, vendor, third_party, __pycache__, .next, .cache, prismpm `standards/oracles` and `standards/corpora` (vendored third-party specs). Skipped files: JS/TS/JSON/HTML over 1 MB, other text over 4 MB (8 MB for notebooks), minified bundles (avg line > 600 chars), binaries (320 big, 456 minified, 3 binary).
- Extraction: arXiv ids only when the line contains arxiv/alphaxiv/ar5iv/huggingface.co/papers (bare `NNNN.NNNNN` numbers are not taken); new-style ids validated (YYMM month 01–12, year 07–26, 4 digits before 2015, 5 after); old-style `archive/NNNNNNN` with subject class folded (`math.AP/0206222` → `math/0206222`); `10.48550/arXiv.*` DOIs folded into arXiv; `10.5281/zenodo.*` into Zenodo. DOIs lower-cased, trailing punctuation and `?query` stripped. GitHub owner/repo lower-cased; API hosts (api.github.com) excluded. HF ids from huggingface.co / hf.co / hf:// URLs and from `from_pretrained`, `load_dataset`, `hf_hub_download`, `repo_id=` in code. Author-year citations only of the form "X et al. (YEAR)", "X and Y (YEAR)" outside non-Python code. BibTeX entries anywhere (.bib, .tex, md, PDFs); an entry with an arXiv eprint or DOI is counted under that id.
- File kinds for centrality: code (by extension), decision-doc (by path keywords), biblio (.bib, references/bibliography/related-work files), pdf, archive-data (JSON/YAML under `/archive/` or `/evidence/`, e.g. uor-r4 `archive/history/github-archive-2026-10-15`), data, doc.
- Title resolution: direct HTTPS to export.arxiv.org, api.crossref.org and zenodo.org is blocked by this session's proxy, so titles were fetched through the Firecrawl scrape tool: arXiv API `id_list` in 12 batches of ≤100 (1,107 of 1,114 ids resolved; the 7 left are placeholders such as 2401.99999 and 2611.9000x), OpenAlex `filter=doi:` in 5 batches for about 240 DOIs (book chapters resolved through the parent book DOI; RFC and NIST DOIs labelled locally), Zenodo `/api/records` for the 14 cited records and the author search.
- "Code" is by file extension, so some code hits are data embedded in code: e.g. lexlean-r4 `crates/wasm/js/app/01_studio_chat_preview.js` carries a paper catalogue for the studio chat, and Lean files cite papers in comments. Treat `central=Y` as a lead for Stage 1, not a verdict.
- Counts are mentions (line-level matches), so a reference repeated in a generated file or a 50-entry archive dump counts many times. Use `n_repos`, `n_code`, `n_decision_doc` for weight, not raw `n_mentions`.
- Known gaps: references written only as plain titles ("as in the Mamba paper") are not caught except through the named-model list; Lean `--` comments and docstrings are scanned but Mathlib names are not treated as references; citations inside images, Office files and the HTML/PDF uploads' figures are not read; Google Drive / claude.ai project files are not part of this corpus (see `sources.md`).

