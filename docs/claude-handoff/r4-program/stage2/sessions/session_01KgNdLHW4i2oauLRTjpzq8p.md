# Softmax runtime optimization (M4) — session_01KgNdLHW4i2oauLRTjpzq8p
- Dates: 2026-10-10 → 10-12. Origin: claude_code_cli, uor-r4 main (M4 #2032). Coverage: NOT READ in transcript; content from PRs in the window (DOC/VERIFIED-LOG in PR bodies); attribution of individual PRs to this window vs session_01Rqap8bh6DjKdXudv9gnkUP is INFERRED (both were Claude M4 windows on the same line).
## The softmax-free read line (10–12 Oct)
| date | PR | result | baseline |
|---|---|---|---|
| 10 Oct | #2150 | rank read REJECT +0.040 BPB; Hamming-rank REJECT +0.259 BPB | softmax read, served 0.886838 BPB |
| 10 Oct | #2160 | learned rank tables REJECT +0.0185 BPB → "the softmax-free read line stops" | same |
| 10 Oct | #2163 | M1 line served by bit-exact D11 engine at 1.20–1.24 BPB | bar ≤0.90 |
| 10 Oct | #2165 D22 | rank table reopened ("closed 54 % of its gap") | — |
| 11 Oct | #2184 | Arm S (wide learned flock read, SoftSort) stopped by owner | A1536 softmax control 1.4917 NLL |
| 11 Oct | #2186 | geometry audit: geometric ops = 0.05 % of the trained stack's arithmetic; 0 % exact addressed store | — |
| 11 Oct | #2195/#2201/#2208 | starling read (600-cell neighbour read, no softmax): rung 1 at chance; rung 2 addresses learn (hit 10 %→73 %), readout does not; content gate no lift | — |
| 11 Oct | #2215 / #2032 c6114147704 | selection works (source kept 36–81 %), value path works (recall 1.000 at fixed slot), q·k ranks source first only 0.03–0.29 (≈2× chance); cause given: hard selection gives no competitive gradient | — |
| 12 Oct | #2233 | light-distillation starling, 3,600 steps: mqar recall 0.780 on 5/5 seeds, no softmax at runtime | softmax |
| 12 Oct | #2239 | behind softmax at 512, fails at 1536 (eviction) | — |
| 12 Oct | #2240/#2241 | persistent base-3 tree (HoloBox/FBS): retention fixed; one seed 0.964 recall at ~69 candidates/query | softmax-level |
| 12 Oct | #2249 | dense bootstrap: 3/5 seeds match softmax at ctx 1536 | — |
## Casey's stated reasons
- Arm S stop (11 Oct, #2184): "A SoftSort/rank substitute for softmax that still scores by L2 distance is not a geometric read, and runs must answer stated questions."
- Geometry audit was answering Casey's question (10 Oct, #2186): "why the project keeps becoming matrix wrappers with 1–2 % gains".
- 11 Oct directions on #2032: "pursue your ideas above" (starling model of attention); "adopt the spiralcore mechanism mechanics into our geometric structures through all paths" (the SpiralCore adoption order → spin-native design); "stopping the mechanism needs the owner".
## What failed and why
- Every softmax-free read lost to softmax by 0.0185–0.259 BPB; the starling read learned only with a training-time softmax surrogate or distillation — which D23 (12 Oct 12:17Z) then banned, making #2222–#2249 inactive evidence. Stated cause: hard selection has no gradient for unchosen keys. (MECH-uor-r4-archive-28; spiralcore.md MECH-06 starling tree.)
