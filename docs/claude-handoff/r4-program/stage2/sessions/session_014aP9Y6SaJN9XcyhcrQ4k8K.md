# Fix why trained-as-served learns 10x less per step (session_014aP9Y6SaJN9XcyhcrQ4k8K)
- Dates: 2026-11-03. Origin claude_code_cli, uor-r4. Coverage: newest page (final report).
## Done / results
- PR #3587 merged `fac0131bc`. Two faults in `hamilton_sheet.rs`, each with a CUDA test:
  - Learning fault (`67075512e`): the float stand-in for the integer activation rounding omitted the exponent `PRODUCT_EXP = -32`, so every small activation rounded to a whole number and the gradient was wrong (8.6x plain's).
  - Cost fault (`4465685531`): snapping gate values to the nearest of 120 fixed rotations scored candidates with a GPU sum that launched 35.4 million tiny jobs per gate; reordered sum, values byte-identical.
- Step cost with `--train-as-served 1`: 1.85x plain (was 6.83-6.96x); served runs 1.79x and 1.84x plain wall time (ceiling 2x).
- Rerun of deepseek-5's four-job comparison on one RTX 5090, seeds 1/2: decode 93.5/88/86 tok/s at contexts 16/64/192 vs 49/41/29; export check passed (byte-identical after `fbs-snapshot --round-as-exported`); quality inconclusive: top-1 53/67 vs plain 40/43, DEV nearest 305/357 vs 239/248, reply openings 9/17 vs 27/35 (served lower). HF seal d04505ac...00e3; pod ~$0.54.
## Open: 1.85x near ceiling (#3586); integer parity I-3 to check Q16 residual rounding and Q12 query (f32 floor(x+0.5) vs integer half-up shift).
## Failures (process): PR marked ready before review; merge watcher queried a nonexistent gh field and sat idle ~30 min; disk 18 GiB free (<30 floor).
## Mechanisms: train-as-served (QAT-style straight-through integer rounding stand-in), Hamilton gate snapped to 120 fixed rotations (binary icosahedral group 2I has 120 elements; inferred match), FBS export. Stage 1: uor-r4-code.md (hamilton sheet, train-as-served). Inferred lesson: the QAT stand-in carried a units bug (missing exponent) that silently destroyed learning; parity between float stand-in and integer step was never test-pinned before this.
