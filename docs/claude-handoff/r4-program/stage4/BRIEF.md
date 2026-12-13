# Stage 4 brief (concept chapters)

Same programme and rules as /mnt/project-files/r4-program/stage1/BRIEF.md (read it first). Inputs: Stage 3 ledgers in /mnt/project-files/r4-program/stage3/ (ledger-routing, -read, -geometry, -models, -process, -ecosystem), the Stage 2 timeline (/mnt/project-files/r4-program/stage2/timeline.md) and Stage 1 files as needed. Verify anything load-bearing against the ledgers' RECHECKED entries or the checkouts in /home/user/src/full/wt/.

You write ONE chapter of the final thesis, as finished prose for a reader who is a mathematician and engineer (Casey) and for outside readers who know ML but not this project. Requirements:
- Precise and fair: state what the idea is in its strongest correct form, then what was built, what was measured (with numbers, baselines and sources), and what is untested. Separate evidence from claims. No hype, no scolding.
- Every factual claim cites its source in brackets: ledger id (e.g. [L-GEOMETRY-07]) or repo path.
- Figures are essential: specify 4–8 figures for your chapter. For each, give a complete build spec a designer can implement as SVG without further research: purpose, type (diagram, chart, map), exact elements and labels, geometry or data (inline the data table or name the CSV/TSV and columns), and the caption. Where a figure needs data, extract it into /mnt/project-files/r4-program/stage4/data/<chapter>-<fig>.csv yourself.
- Length: 3,000–6,000 words of chapter text plus the figure specs.
- End with "Key takeaways" (5–8 bullets) and "Open questions for Casey".

Output: /mnt/project-files/r4-program/stage4/concepts/<chapter>.md. Write incrementally. Return ≤250 words: the chapter's thesis in 3 sentences, figures specified, and the path.
