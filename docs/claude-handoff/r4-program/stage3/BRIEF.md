# Stage 3 brief (mechanism ledger and reconciliation)

Same programme and rules as /mnt/project-files/r4-program/stage1/BRIEF.md (read it first). Inputs: every Stage 1 file in /mnt/project-files/r4-program/stage1/ (≈18 files, ≈550 MECH entries; use `grep -n '^### MECH' stage1/*.md` to enumerate), Stage 2 period summaries and session notes in /mnt/project-files/r4-program/stage2/, Stage 0 manifests, and the checkouts under /home/user/src/full/wt/ for verification.

Your theme is one slice of the mechanism universe. For it:
1. Enumerate every Stage 1/2 entry that belongs to your theme (by grep and reading), including those in other groups' files. Build a crosswalk: canonical id → source MECH ids.
2. Merge duplicates into one canonical entry per mechanism, id `L-<THEME>-NN`, in the PIPELINE schema plus three fields:
   - **Claims vs evidence:** each claim made about it (by whom, where) against what the code and measured results show; verdict: supported / partly / unsupported / contradicted / untested.
   - **Lineage:** what it descends from and what replaced it, across repos and eras (dates).
   - **Lesson:** one or two sentences on what this mechanism teaches about "where it went wrong" or what to keep.
3. Re-verify the load-bearing claims yourself (at least the top ~15 in your theme): open the cited file:line in the checkout, re-derive small math, re-count. Mark each re-check RECHECKED-OK / RECHECKED-DIFFERS with a note.
4. List contradictions between sources (numbers, dates, claims) with both sources and which is right if you can tell.
5. Produce figure specs for the thesis: for each important mechanism or comparison, a short spec of a diagram or chart that would explain it (what to draw, the data or geometry, labels), and where the data lives. Graphics matter to Casey.

Output: /mnt/project-files/r4-program/stage3/ledger-<theme>.md with sections: Scope; Crosswalk table; Canonical entries; Results table (reconciled); Contradictions; Figure specs; Lessons summary (≤400 words); Coverage; Open questions for Casey. Write incrementally.

Return ≤300 words: count of canonical entries, the 5 most important reconciled verdicts, contradictions found, and the path.
