# Figure specs: chapter `models` ("Every model line, end to end")

Seven figures, `site/figs/models-01.svg` … `models-07.svg`. All follow `stage5/FIGURE-STYLE.md`: one `<figure id="fig-models-NN">` fragment, inline SVG only, ids prefixed `models-NN-`, colour only through `style="fill:var(--…)"` / `stroke:var(--…)`, text `fill="currentColor"`, `font-family="inherit"`, 12–14 units, sentence-case labels of one to four words. Data CSVs are in `site/data/models-*.csv`; every drawn number must match them. Colour roles used throughout this chapter:

| Role | Variable | Used for |
|---|---|---|
| Finding | `--accent` | R4 (L-28) where it is the subject; a model that loses to its baseline; the frozen rotor |
| Native integer-trained | `--c1` | L-13, L-21, L-22, L-28 bars; "trained" components |
| Native float-trained | `--c2` | L-08…L-11, L-14, L-16, L-20, L-24, L-25 |
| Tables / counts | `--c3` | teacher-compiled tables (L-05, L-06), count bar (L-23), "hash" components |
| Not native / decorative | `--muted` | external transformers, wrappers, canned text, vocabulary-only lines; all baselines and controls |
| Panels, hairlines | `--panel`, `--line` | backgrounds, gridlines, connectors |

Charts: one axis per chart (no dual axes), baselines drawn as muted marks beside the result, direct labels instead of legends wherever possible, 2-unit lines, markers ≥ 8 units, recessive gridlines (`stroke:var(--line)`, 1 unit).

---

## models-01 — Family tree with dates (Gantt)

**Purpose.** Show all 29 lines on one timeline, coloured by family, with how each ended and the charter events that cut across them.

**Type.** Horizontal Gantt / timeline. viewBox `0 0 960 720`.

**Data.** `models-01-family-tree.csv` (ledger_id, label, start, end, approx_dates, family, end_marker, note) and `models-01-events.csv` (date, label, note).

**Geometry.**
- Label column x = 10…262: one text per row, right-aligned at x = 258, `"L-NN " + label` (e.g. "L-28 Casey-allard/R4 UORL v2-v8"), 12 units. R4's label in `--accent`, bold.
- Time axis: x = 280 (2026-03-01) to x = 940 (2026-12-15); x(date) = 280 + days_since_2026-03-01 × 660/289. Month ticks at the 1st of each month Mar…Dec, labels "Mar" … "Dec" at y = 52; vertical gridlines `--line` from y = 60 to y = 660.
- Rows: 29 rows in ledger order (L-01 top), row i centre y = 72 + 20·(i−1); bar height 12, rx 2. Minimum bar width 4 (L-26 and other one-day lines).
- L-01 starts in 2023: draw its bar from x = 264 to x = 280 with a zig-zag axis-break mark (two short slanted lines) at x = 270–276, and the 11-unit muted text "from Nov 2023" at x = 284, baseline at row centre + 4.
- Bar fill by `family`: "native integer-trained" → `--c1`; "native float-trained" and "native float-trained, integer-served" → `--c2`; "native, counts + H4 selectors" → `--c2` at opacity 0.6 (use `style="fill:var(--c2);fill-opacity:0.6"`); "teacher-compiled tables" and "count baseline" → `--c3`; "engine" → `--panel` fill with `--c1` stroke 1.5; "quantised external transformer", "reply lookup or canned text", "geometry around n-grams or a transformer", "fixed geometry in float LM", "float transformer reference", "vocabulary only" → `--muted`. L-28's bar → `--accent`.
- End markers, drawn 6 units right of the bar end, centred on the row: refuted = an "×" (two 8-unit lines, currentColor, 1.5); parked = two vertical 7-unit lines 3 units apart; superseded = a small right-pointing open chevron; live = filled circle r = 4 and the bar extended to the "now" line at x(2026-12-12) with no gap.
- Events: for each row in `models-01-events.csv`, a dashed vertical line (`stroke:var(--line)`, dasharray 3 3) from y = 60 to y = 660 at x(date); label at the top in 11-unit text, staggered alternately at y = 18 and y = 34 to avoid collisions (order by date: owner pivot to native, D8, D25/D32, D80/D81, D83, D90, training stop, D97, native R4). The last four (22 Nov – 11 Dec) are dense: place their labels with leader lines fanning left.
- Footer row at y = 690: four direct-label swatches only for the family colours (no legend box): "native integer-trained" (c1), "native float-trained" (c2), "tables and counts" (c3), "not native" (muted); and the end-marker key "× refuted · ‖ parked · › superseded · ● live" in 12-unit text.

**Caption.** "**Figure models 01.** The 29 model lines of the programme by date, coloured by family and marked by how they ended; dashed lines are charter and owner decisions. Most native lines lived days to weeks, and every live line except R4 and the M1 table model is an engine, a baseline or a quantised transformer. Source: [ledger-models §Family tree, §Results table]; dates marked approximate in the CSV are to the nearest fortnight."

---

## models-02 — Scoreboard: best number vs baseline, per line

**Purpose.** For every line that has a comparable number, show its best result next to the baseline it was measured against, without forcing different metrics onto one axis.

**Type.** Small multiples of dumbbell (dot-pair) rows: five stacked panels, each with its own x-axis, plus a text strip for lines with no comparable number. viewBox `0 0 900 860`.

**Data.** `models-02-scoreboard.csv` (panel, ledger_id, row_label, metric, unit, value, baseline_name, baseline_value, lower_is_better, beats_baseline, evidence, source); `models-02-no-number.csv`.

**Geometry.**
- Common layout: row label column x = 10…300 ("L-NN row_label", 12 units; below it in 11-unit muted text the metric, e.g. "val NLL TinyStories"); plot area x = 320…820; value labels to the right of the model dot; row pitch 30.
- Panel headers (14 units, bold) with the unit and a direction cue: "A. Nats per token (lower is better ←)", "B. Bits per token (←)", "C. Bits per byte (←)", "D. Percent (higher is better →)", "E. Perplexity (←)".
- Panel x-ranges and ticks: A 1.4–2.5 (ticks 1.5, 2.0, 2.5); B 1.0–7.0 (1, 3, 5, 7); C 0.8–3.3 (1.0, 2.0, 3.0); D 0–100 (0, 25, 50, 75, 100); E 145–170 (150, 160, 170). Dot plots, so the axis need not start at zero; say so in the caption.
- Each row: baseline = hollow circle r 5, `stroke:var(--muted)` 1.5, labelled in 11-unit muted text just left or right (whichever side is away from the model dot) with `baseline_name` and value, e.g. "bigram 3.117"; model = filled circle r 5; a 2-unit connector `stroke:var(--line)` between them. Model fill: `beats_baseline` = yes → `--c1`; no → `--accent`; tie or n/a → `--c3`. Rows with an empty baseline_value draw the model dot only and put the baseline text ("none (templated corpus)") in muted italic at the right.
- Special rows: L-22 "Butterfly V4" value 2.00 is a lower bound: draw a small right-pointing arrow (→ worse) from the dot and label "> 2.00". L-17 row: label "100% (OVERHAUL: 91.67%)". L-08 row: model 0 vs dev 85.4 labelled "0/128 fresh vs 437/512 dev". L-14: "0/256 vs bar 104/256". L-24: "0/8 chat".
- Panel E: three marks on two rows: Hopf gate 164.54 vs learned 152.26; permuted 164.41 vs Hopf 164.54. Add a 12-unit note to the right of the panel: "permuted = Hopf to 0.1 PPL".
- R4 rows (L-28, panels C and D): row label in `--accent` bold; the model dot stays `--c1` (it beats its bigram) but draw a 1.5-unit accent ring r 8 around it, with a note "bar is a bigram" in 11-unit muted text.
- Strip at the bottom (y ≈ 770…850): heading "No comparable number" and the 12 entries of `models-02-no-number.csv` as "L-NN label: reason" in two columns of six, 11 units.

**Caption.** "**Figure models 02.** Each line's best reported number (filled) against its own baseline (hollow), grouped by metric; vermilion marks a result that loses to its baseline and ochre a tie or a number with no baseline. Panels use different axes and do not start at zero. Evidence classes are in the CSV (most VERIFIED-LOG; geometric stack, icosian and 44 M core are DOC-CLAIM). Source: [ledger-models §Results table; results.csv R-016…R-173]."

---

## models-03 — R4 version ladder: BPB per gate round

**Purpose.** Show the R4 gate rounds as a sequence of fixes: long stretch below the unigram, the v12 bigram beat, v14's residual fix, the corpus changes, and v18.1 as the headline, with each corpus's baselines drawn in its own band.

**Type.** Categorical-x dot/line chart with corpus bands, plus a small top-1 strip below (separate axis, same x). viewBox `0 0 960 620`.

**Data.** `models-03-r4-ladder.csv` (seq, round, date_utc, uorl, tier, corpus, arm, val_bpb, top1_pct, status, note); `models-03-r4-baselines.csv`.

**Geometry.**
- x: 14 categorical slots for seq 1…14, centres x = 110 + 58·(seq−1) (slot 14 at x = 864). Tick labels under the main plot at y = 452: round name ("G1 v3", "G1 v4", "G1 v7", "G1 v8", "G1 v9", "G1 v11", "G1 v12", "G2A v13", "G2A.2 v14", "G2B v15", "G2C v16", "G2C.2 v17", "G2D.1 v18.1", "G2E v19"), 11 units, rotated −35°; a second line with the UORL version ("v2" … "v8"), muted.
- Main y: val BPB 1.8 (y = 420) to 5.2 (y = 60), linear; ticks 2.0, 3.0, 4.0, 5.0 with gridlines; axis title "Validation bits per byte (lower is better)".
- Corpus bands behind the data: slice256m for seq 1–9 (x from 81 to 603) `--panel` fill; full2b seq 10–12 (603…777) no fill with a 1-unit `--line` border; clean_direct seq 13–14 (777…893) `--panel` fill. Band labels at the top inside each band: "slice256m", "full2b (reasoning field)", "clean_direct (answers only)", 12 units.
- Baselines as muted horizontal segments spanning only their band: slice256m bigram 2.769 (dashed, label "bigram 2.769" at band's left), unigram 4.184 (dotted, "unigram 4.184"); clean_direct bigram 3.117 (dashed), unigram 4.710 (dotted); full2b band: text "no baseline reported" in muted italic at y(2.4).
- Points by tier (marker shape carries tier; label it directly on the first occurrence instead of a legend): 1.5m circle r 5; 256k square 9×9; 6m diamond 10×10; all model points `--c1`. Controls (arm = control or "control fail") as muted triangles, labelled "0-block" / "frozen blocks" on first occurrence. v13: two points (best at step 3k = 2.280, final at 12k = 3.055) joined by a 2-unit vertical `--c1` line with "turnover" beside it. v16 point (3.590) hollow `--accent` circle (health gate fail). v19 point (2.629) hollow `--c1` diamond with "running, step 1k". v18.1 (2.160): filled `--accent` circle r 7 with label "2.160 BPB, 42.35% top-1".
- Connect the 1.5m model points across rounds where the tier is 1.5m with a 1.5-unit `--c1` polyline at opacity 0.5 (seq 1,2,3,4,7,8final,9,11,12,13); do not connect across the corpus band boundaries (break the line at seq 9→11 and 12→13), because BPB across corpora is not comparable.
- Bug annotations above the points in 11-unit text with short leader lines (stagger heights to avoid overlap): seq1 "E8 cell hit 15.7%"; seq2 "step-0 NLL 23.6"; seq3 "blocks worse than 0-block"; seq5 "+0.25 init bias found"; seq6 "carrier ×180"; seq7 "first bigram beat"; seq9 "hyperspherical residual"; seq11 "memory collapse"; seq12 "reasoning-field corpus"; seq13 "Rung 3 fails".
- Lower strip y = 480…590: "Top-1 %" axis 0–50 (ticks 0, 25, 50), bars (width 18, rx 2, from zero) at the same x for rows with top1_pct, coloured `--c1` (v18.1 `--accent`), value labels above when ≥ 20%. Bigram top-1 as muted horizontal ticks: 20.31 across slice256m slots, 21.01 across clean_direct slots.

**Caption.** "**Figure models 03.** R4 validation bits per byte at each gate round, 11–12 Dec 2026. Blocks were worse than a 0-block bigram readout until five day-one bugs were fixed; v12 first beat the bigram and v18.1 reached 2.160 BPB on the clean answers-only corpus. BPB is not comparable across the three corpora (2.083, 2.286 and 1.857 bytes per token), so lines break at band edges; v15's 2.173 is a Studio-brief claim, the rest are trainer logs (VERIFIED-LOG). Source: [stage1 r4 §4a; L-MODELS-28]."

---

## models-04 — Speed vs quality

**Purpose.** Show that serving speed was never the binding constraint: the fastest systems are the weakest models, and R4's 10k tok/s does not buy answers.

**Type.** Two side-by-side scatter panels sharing a logarithmic x-axis (tok/s, one thread); separate y-axes. viewBox `0 0 960 460`.

**Data.** `models-04-speed-quality.csv` (panel, point, ledger_id, tok_s_1t, tok_s_low, tok_s_high, hardware, quality, quality_unit, quality_is_bound, dataset, evidence, source).

**Geometry.**
- Panel a at x = 70…450, panel b at x = 540…920; both y from 60 to 380.
- Shared x scale, log10, 1,000 → 100,000 tok/s; ticks 1k, 3k, 10k, 30k, 100k; axis title under each panel "Decode tokens/s, one thread (log)".
- Panel a: y = bits per byte, 1.9 (bottom) to 2.25 (top), ticks 1.9, 2.0, 2.1, 2.2; title "a. Bits per byte (lower is better)". Points (panel = a): R4 v14 (3,984, 2.104), R4 v15 (1,888, 2.173), R4 v17 (2,248, 1.995), R4 v18.1 (10,550 with a horizontal range bar 10,400–10,700, 2.160), Butterfly V4 (1,498, 2.00 with an upward arrow to show "> 2.00"). Label each point "R4 v14 · slice256m", "R4 v15 · full2b", "R4 v17 · full2b", "R4 v18.1 · clean_direct", "Butterfly V4 · D87". Marker shape = hardware: circle = Ryzen 9950X, square = Apple M1 (label shapes directly once: "○ Ryzen 9950X  □ Apple M1" under the panel title). Fill `--c1` for R4, `--c1` at 0.6 for V4, R4 v18.1 `--accent`.
- Panel b: y = percent 0–70, ticks 0, 20, 40, 60; title "b. Next-token agreement or top-1, %". Points: TLA T1 (77,342, 31.7, label "TLA · teacher agreement", `--c3`), M1 19-table (11,026 with range 10,573–11,026, 49.0, "M1 · DEV dialogue", `--c1`), R4 v18.1 (10,550, 42.35, "R4 v18.1 · clean_direct", `--accent`), R4 v14 (3,984, 36.68, "R4 v14 · slice256m", `--c1`), D97 (1,094 with range 1,014–1,094, 61.27, "D97 · TinyStories", `--c2`). Muted tick at y = 21.01 near R4 v18.1 labelled "bigram 21.0".
- No trend lines (the datasets differ). A 12-unit note under panel b: "Datasets differ; points are not a frontier."

**Caption.** "**Figure models 04.** Serving speed against quality where both were measured for the same artifact. Single-thread speeds span 1k–77k tok/s, and the fastest system (TLA tables) is the weakest model; R4 v18.1's wick figure used different generation settings from earlier rounds. All VERIFIED-LOG except v15's BPB (DOC-CLAIM). Source: [results.csv R-020…R-176; stage1 r4 MECH-r4-15]."

---

## models-05 — The D11 integer serving pipeline

**Purpose.** Depict how a trained model becomes a `UORLUT01` artifact and how one projection is evaluated per token with tables instead of multiplies, with the measured speed and energy history alongside.

**Type.** Mechanism diagram with one inset bar chart. viewBox `0 0 960 560`.

**Elements (boxes rx 4, `--panel` fill, currentColor 1-unit stroke, 13-unit labels; arrows 1.5-unit with a marker `models-05-arrow`, verb labels in 11-unit italic).**
- Lane 1, "Offline" (y = 40…140), left to right:
  1. "Float or QAT training" (sub-line "D8 recipe: STE")
  2. arrow "quantise" → "4-bit groups of 32" (sub-lines "q in [−8, 7]" and "scale (16+m)·2^(e−4)")
  3. arrow "pack" → "UORLUT01 container" (sub-lines "magic + JSON header", "64-byte aligned sections", "hashed on read").
- Lane 2, "Per token, per layer" (y = 200…400): a loop.
  4. "Integer activations x" (sub-line "x = 256·x_h + x_l")
  5. arrow "tabulate" → "Build tables" (sub-line "T_j[u] = u·x_j, 16 entries", second sub-line "additions only")
  6. arrow "look up" → "Gather T_j[q_ij]" (sub-line "vpshufb / tbl")
  7. arrow "sum, shift" → "Scale and accumulate" (sub-line "y_i = Σ s_g T_j[q_ij]")
  8. arrow "normalise" → "Integer RMSNorm" (sub-line "isqrt; division restored D81")
  9. a return arrow from box 8 back to box 4 labelled "next layer" (curved path under the lane)
  10. arrow from box 8 rightward "after last layer" → "Readout argmax" → "token".
  A dashed arrow from box 3 down into box 6 labelled "load codes".
- Formula strip under lane 2 (y = 420), centred, 13 units: "y_i = Σ_j s_g · q_ij · x_j  evaluated as  Σ_j s_g · T_j[q_ij]".
- Callouts (12 units, right column x = 700…950):
  - "Engine = float to ~1e-6" / "the gap is the model" (plain text box, `--panel`).
  - Energy box with `--accent` 1.5 stroke: "0.00413 vs 0.00096 J/token" / "4.3× more energy, 2.6× slower than float" (this is the chart's finding).
- Inset bar chart (x = 700…940, y = 300…520), title "Served tok/s, Apple M1": three horizontal bars from a zero baseline, scale 0–5,000 (ticks 0, 2,500, 5,000), data `models-05-d11-speed.csv`: "table products" 270 (`--muted`), "exact kernels" 3,043 (`--c1`), "hardware mul/div" 4,828 (`--c1`); values at bar ends ("270", "3,042–3,044", "4,827–4,829"); a bracket from bar 1 to bar 2 labelled "×11 kernels" and from bar 2 to bar 3 "×1.6 mul/div (D80/D81)".

**Caption.** "**Figure models 05.** The D11 serving path: 4-bit group-coded weights in a hashed `UORLUT01` container, and per-activation 16-entry tables that replace multiplies in each projection. The engine reproduces float to about 1e-6, but table emulation cost 4.3× the energy of the float parent; speed rose about 11× through exact kernels and a further 1.6× once D80/D81 allowed hardware multiply and divide. Source: [L-MODELS-12; MECH-core-06; MECH-uor-r4-code-02, -26; uor-r4 lut-serving.md:80 and pipeline-map.md:400, RECHECKED]."

---

## models-06 — One R4 block: what is trained, fixed, frozen or hashed

**Purpose.** Show the UORL v8 forward graph of one block and make visible that the Hopf/SH path is driven by an untrained rotor and that, through v7, the router was a hash.

**Type.** Block diagram, top-to-bottom. viewBox `0 0 900 760`.

**Data.** `models-06-r4-block.csv` (order, component, status, versions, note).

**Elements.** Boxes rx 4, 13-unit component name on line 1 and an 11-unit status word on line 2 (so no legend is needed). Status → style: trained → fill `--c1` at 0.25 opacity with `--c1` stroke 1.5; fixed op → `--panel` fill, currentColor 1 stroke; frozen random → `--accent` fill at 0.25 with `--accent` stroke 2 (only W_rotor); hash → `--c3` fill at 0.25, `--c3` stroke; state → `--c2` fill at 0.25, `--c2` stroke; exact table → `--muted` fill at 0.25, `--muted` stroke.
- Top (y = 30): "Carrier x (rms 256)".
- y = 90: "Centered RMSNorm" (fixed op) → y = 150: "3-plane INT4" (fixed op). Arrow labels "normalise", "quantise".
- Three columns from y = 210:
  - Left (x ≈ 60…260): "Shift-conv, 4 taps" (trained; sub-note "pinned at cap" in 11-unit muted).
  - Centre (x ≈ 300…600), vertical chain: "W_rotor" (frozen random) → arrow "rotate" → "S³ state q ← q⊗dq" (fixed op) → arrow "project" → "Hopf map S³→S²" (fixed op) → arrow "evaluate" → "SH basis, l ≤ 4" (fixed op, sub "25 values") → arrow "weight" → "w_sh_k, w_sh_q" (trained) → arrow "key" → "Memory M, delta rule" (state; sub "bound 8,192") → arrow "read" → "w_sh_out" (trained; sub "pinned at cap"). Feeding into "Memory M" from the right side: a small box "W_q, W_k, W_v" (trained; sub "v6+, W_v v8") with arrow "address".
  - Right (x ≈ 640…860): "Router" drawn as two stacked half-boxes: upper "hash, v2–v7" (hash) with sub "(dom·30 + sign⊕shell + frame) mod 120", lower "learned, v8" (trained); arrow "route" → "120 ternary experts + shared" (trained). A dashed connector from "S³ state" to the hash router labelled "signs, shell".
- Merge (y ≈ 600): the three column outputs join with "add" into "Hyperspherical residual" (fixed op, sub "clamp ±512").
- Below (y ≈ 660): "INT4 readout, 4,096 rows" (trained) → "logits". To the right, "Clifford object store" (exact table) with an arrow "+2048 if recalled" into "logits".
- Every box from the ternary GEMVs carries a tiny "popcount" tag (11 units, muted) under its status word: shift-conv excluded; W_q/W_k/W_v, experts, router v8, readout included.

**Caption.** "**Figure models 06.** One block of R4's UORL v8 integer model. The S³ rotor projection has no gradient or optimiser update, so the quaternion state, the Hopf point and all 25 harmonic values are fixed functions of a frozen random map; the only learned path over the geometry is the SH weight pair, and the expert router was a hash of that state until v8. Source: [MECH-r4-01…-10; L-MODELS-28; R4@7252cc3 model.rs, gate1.rs, RECHECKED-OK]."

---

## models-07 — What stopped each line

**Purpose.** Show that a few stoppers account for most of the 29 endings.

**Type.** Matrix (heat-map of categorical marks). viewBox `0 0 900 820`.

**Data.** `models-07-stoppers.csv` (ledger_id, label, then nine columns a…i with "P" primary, "C" contributing, blank none, and a note). Column totals (P, C): a 5, 0; b 4, 1; c 1, 5; d 0, 4; e 4, 2; f 0, 4; g 7, 3; h 4, 1; i 3, 2.

**Geometry.**
- Row labels x = 10…250, "L-NN label" 12 units, 29 rows at pitch 22 starting y = 120. L-28 row label in `--accent` bold, and a 1-unit `--accent` outline around its whole row of cells.
- Columns: nine cells of 56×18 at x = 270 + 62·k (k = 0…8). Column headers rotated −40° at y = 110, labels: "a. no selection", "b. eval can't fail", "c. fixed geometry", "d. late defect", "e. charter", "f. token budget", "g. not native", "h. pivot first", "i. could not learn".
- Cells: blank → hairline `--line` rectangle only; P → filled `--c1` rect rx 2 with "P" in 11-unit text in `--panel` colour (`style="fill:var(--panel)"`); C → `--c1` stroke 1.5, no fill, "C" in currentColor. L-23 (count bar) row: write "live baseline" in muted italic across the cells instead of marks.
- Totals row under the matrix (y ≈ 770, so set viewBox height to 820): for each column a small horizontal stacked bar from a zero baseline, P segment `--c1` filled, C segment `--c1` outlined, 6 units per count, with "5P", "4P+1C" … labels. Highlight column a's header and total in `--accent` (the most common stopper among native lines).
- The CSV's note column is not drawn.

**Caption.** "**Figure models 07.** Primary (P) and contributing (C) stoppers per line. Among native lines the commonest primary cause is missing question-conditioned selection (a); across all lines the largest group is lines that were never native models (g). Classes a–f follow the ledger's recurring stoppers; g–i are this chapter's additions, and the token-budget marks for L-14, L-20, L-24 and L-28 are inferred. Source: [ledger-models §Which line came closest; per-line 'Stopped by' entries]."
