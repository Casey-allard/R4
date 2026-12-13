# Figure specs — chapter `origins` ("Origins and the arc of the programme")

Seven figures, `site/figs/origins-01.svg` … `origins-07.svg`. Follow `stage5/FIGURE-STYLE.md` exactly: one `<figure id="fig-origins-NN">` fragment per file; inline SVG only; ids prefixed `origins-NN-`; colours only through `style="fill:var(--…)"` / `stroke:var(--…)`; text `fill="currentColor"`, `font-family="inherit"`, 12–14 units; labels in sentence case. The figure short name in captions is **Origins**.

Shared colour roles in this chapter:
- `--c1` deep teal: main structure / primary series / "passed own bar" / "banned" in the rules strip
- `--c2` sea glass: secondary series / "partial" / "allowed" in the rules strip
- `--c3` ochre: "running", "untested" or "limited"
- `--muted` grey: falsified / dropped lines, controls, the faint ecosystem series
- `--accent` vermilion: the single finding per figure (named in each spec)
- `--panel` box fills, `--line` hairlines and gridlines

Data files (all in `site/data/`): `origins-eras.csv`, `origins-lines.csv`, `origins-commits-week.csv`, `origins-genealogy.csv`, `origins-people.csv`, `origins-family.csv`, `origins-r4-word.csv`, `origins-rules.csv`. Event dots in Figure 01 come from `stage2/timeline.csv`. The coordinates below were computed by `/home/user/scripts/stage5/origins/coords.py` (run `python3 -I coords.py site/data`); use them and don't re-derive by eye.

---

## origins-01 — Swimlane timeline of eras and model lines

**Purpose.** Show the whole arc on one page: 18 eras, where the effort went, which model lines ran when and how each ended.

**Type.** Swimlane timeline with a broken time axis.

**Canvas.** `viewBox="0 0 960 660"`. Label column x 10–140; plot x 150–940.

**Time axis.** Piecewise linear, four segments, each linear inside:

| segment | dates | x range |
|---|---|---|
| A | 2023-11-15 → 2026-03-01 | 150–300 |
| B | 2026-03-01 → 2026-09-01 | 306–540 |
| C | 2026-09-01 → 2026-11-28 | 546–840 |
| D | 2026-11-28 → 2026-12-13 | 846–940 |

Draw a small zig-zag on the axis line in each 6-unit gap (x 300–306, 540–546, 840–846), and add the label "scale changes" (12, muted) under the first gap only.

Ticks along the bottom axis at y 630 (labels 12): Jan 2024 158.4; Jan 2025 224.0; Jan 2026 289.4; Mar 300.0; Apr 345.4; May 383.6; Jun 423.0; Jul 461.2; Aug 500.6; Sep 540.0; Oct 646.2; Nov 749.8; Dec 864.8. Use year labels in segment A ("2024", "2025", "2026") and month initials elsewhere ("Mar", "Apr" …). Add a light vertical gridline (`stroke:var(--line)`) at each tick.

**Era bands.** Draw full-height background rects (y 60–615), alternating `fill:var(--panel)` and no fill. Era labels sit at y 52 (12, centred). Where a band is narrower than 28 units, use the number only ("15", "16", "17") and stagger it to y 40. x ranges come from `origins-eras.csv`:

| era | x0 | x1 |
|---|---|---|
| E0 | 150.7 | 160.6 |
| E1 | 160.6 | 292.7 |
| E2 | 292.7 | 307.3 |
| E3 | 307.3 | 350.5 |
| E4 | 350.5 | 397.6 |
| E5 | 397.6 | 434.4 |
| E6 | 434.4 | 531.1 |
| E7 | 531.1 | 569.4 |
| E8 | 569.4 | 606.1 |
| E9 | 606.1 | 683.0 |
| E10 | 683.0 | 706.4 |
| E11 | 706.4 | 743.1 |
| E12 | 743.1 | 799.9 |
| E13 | 799.9 | 840.0 |
| E14 | 840.0 | 889.9 |
| E15 | 889.9 | 908.7 |
| E16 | 908.7 | 927.5 |
| E17 | 927.5 | 940.0 |

Above the era labels at y 22, add the part labels "I before the router" (centred over x 150–307), "II router" (307–434), "III uor-r4" (434–927) and "IV R4" (927–940, right-aligned to 940). Put a thin bracket line under each at y 28.

**Lanes.** Each lane has a label at x 140, right-aligned, size 12. Lane group headings sit at x 10 in 12 bold. Leave a hairline between groups.

| group | lane | y centre | content |
|---|---|---|---|
| Foundations | math | 85 | dots: timeline.csv lane=math |
| | formal | 105 | dots: lane=formal |
| Routing | route | 135 | dots: lane=route |
| | prime | 155 | dots: lane=prime |
| Model lines | table | 190 | bars from origins-lines.csv family=table |
| | read | 215 | family=read |
| | stack | 240 | family=stack |
| | discrete | 265 | family=discrete and family=formal (lexlean-r4 bar, drawn lighter at 50 % opacity) |
| | serving | 290 | family=serving |
| | butterfly | 315 | family=butterfly |
| | ternary | 340 | family=ternary |
| | R4 native | 365 | family=r4native |
| Early lines | math/route/prime lines | 395 | family=math, route, prime bars on one row |
| Product | studio | 430 | dots: lane=studio |
| Ecosystem | uor / people | 460 | dots: lane=uor and lane=people |
| Rules | gov | 495 | ticks: lane=gov |

Event dots are circles r=3.5, `fill:var(--c1)`, with a 1-unit surface ring (`stroke:var(--bg, transparent)`; if `--bg` doesn't exist, omit the ring). Map x from each event's date with the piecewise scale. Where dots are under 4 units apart, nudge them ±3 in y within the lane.

Model-line bars are rect height 10 centred on the lane, rx 2, from x(start) to x(end). Give same-day lines a minimum width of 4. Fill by outcome:

| outcome | fill |
|---|---|
| passed own bar | `--c1` |
| partial | `--c2` |
| falsified | `--muted` |
| running | `--c3` |
| stopped / no test | `--panel` with `stroke:currentColor` 1 |

Bar x values (computed):

| line | x0 | x1 |
|---|---|---|
| Golden Harmonics predictor | 150.7 | 160.6 |
| ψ predictor | 298.4 | 302.4 (min width) |
| Hopf MoE gate | 317.4 | 337.8 |
| Prime transport | 350.5 | 355.6 |
| Prime-router engine | 411.6 | 495.5 |
| TLA/R4G1 tables | 434.4 | 531.1 |
| R4-softmax #1017 | 531.1 | 540.0 |
| Native T9/T11 | 552.7 | 606.1 |
| Geometric stack + QAT | 622.8 | 679.6 |
| D11 serving | 632.9 | 933.7 |
| K16/A8 learner | 683.0 | 706.4 |
| M1 trunk | 706.4 | 743.1 |
| One-model trunk | 733.1 | 806.6 |
| lexlean-r4 | 713.0 | 871.1 |
| M2 readers | 816.6 | 858.5 |
| Count model / rows | 799.9 | 896.1 |
| Matched vs transformer | 820.0 | 840.0 |
| Butterfly V4 | 796.6 | 902.4 |
| D97 MatMul-free | 900.4 | 904.4 |
| Hopf-MoE | 889.9 | 908.7 |
| Qwen ternary | 906.7 | 910.7 |
| Gemma QAT | 908.7 | 927.5 |
| R4 native | 927.5 | 933.7 |

Where two bars overlap on one lane (stack: geometric stack, one-model, matched; table: TLA and count; ternary: Hopf-MoE, D97, Qwen, Gemma), split the lane into two sub-rows 6 units apart. Put short labels (12) directly left of or above wide bars: "TLA tables", "prime-router engine", "D11 serving", "M1", "one model", "Butterfly V4". Leave narrow bars unlabelled; the caption and Figure 05 carry those.

Gov ticks are vertical lines 14 units tall, `stroke:currentColor` 1. Label nine of them (12, above the tick, angled −40° if needed): D0 (19 Sep, 606.1), D11 (27 Sep, 632.9), D23/D25 (12 Oct, 683.0), D32 (13 Oct, 686.3), D37 (18 Oct, 703.0), D80 (28 Oct, 736.4), D85 (13 Nov, 789.9), D94 (30 Nov, 858.5), D97 (7 Dec, 902.4).

**Callouts** (≤8). Each callout is a thin leader line from the event to a text label in the free band y 520–600; labels are 12, at most 4 words, staggered over two rows (y 540 / 580):

| date | x | label |
|---|---|---|
| 3 Mar | 308.5 | "router idea" |
| 26 Mar | 337.8 | "Hopf = permuted" |
| 9 Apr | 355.6 | "trivial carrier" |
| 22 Aug | 527.3 | "limiter is the representation" |
| 12 Oct | 683.0 | "rule freeze" |
| 30 Oct | 743.1 | "M1 closes" |
| 9 Nov | 776.5 | "0/256 replies; stop" |
| 7 Dec | 902.4 | "D97" |

**Accent.** Make the R4-native bar plus a ring around its end point (x 933.7, y 365) `--accent`: it is the line still running. Everything else follows the outcome fills.

**Caption.** "**Figure Origins 01.** The programme's eighteen eras (E0–E17) from Golden Harmonics (Nov 2023) to the native R4 line (Dec 2026), with dated events by lane, model-line spans coloured by outcome, and decision ticks. The time axis is broken: 2023–Feb 2026 is compressed, and the final fortnight is expanded. Sources: stage2/timeline.csv (145 events), site/data/origins-eras.csv and origins-lines.csv (verified logs except PA-D8, a doc claim)."

**aria-label.** "Timeline of 18 eras from Dec 2023 to Dec 2026; nearly every model line ends falsified or partial, and the native R4 line is still running."

---

## origins-02 — Commits per week, March–December 2026

**Purpose.** Show where effort went in time and the separate rhythms of Casey's lineage repos and the UOR ecosystem.

**Type.** Two vertically stacked panels with a shared x axis. Each panel has its own y axis (small multiples, not a dual axis). Read the dataviz anti-patterns before building.

**Data.** `origins-commits-week.csv`, 41 ISO weeks from 2026-03-02 to 2026-12-07. Columns: `uor_r4`, `uor_r4_mirrors`, `early_lineage`, `wasm_chat`, `lexlean_r4`, `r4`, `spiralcore_shannon`, `ecosystem`, `mvm`, `lineage_total`. Commits are `commits_unique`: mirror repos count only commits absent from UOR-Foundation/uor-r4 (stage2/timeline.md §6 F-T2). The last week (7 Dec) is partial, running to 12 Dec. Hatch or outline that bar column and note "partial week".

**Canvas.** `viewBox="0 0 960 560"`. x for week i (0-based) = 80 + 20.5·i. Bars are 17 wide, centred on x + 8.5, with a 2-unit gap between stacked segments and rx 2 on the top segment only.

**Panel A** (y 40–300, top title "Casey's lineage repos", 13 bold): stacked bars from baseline y 300. y scale 0–1,500 commits mapped to 300 → 40, gridlines at 0, 500, 1,000 and 1,500 (`--line`). Stack order bottom→top, five series:

| series | columns | fill |
|---|---|---|
| uor-r4 | `uor_r4` | `--c1` |
| R4-Laboratories mirror + lexlean-r4 | `uor_r4_mirrors + lexlean_r4` | `--c2` |
| AI-Research, angular-routing, prime-router, Prime-Analysis | `early_lineage` | `--c3` |
| side repos (wasm-chat, SpiralCore, shannon) | `wasm_chat + spiralcore_shannon` | `--muted` |
| Casey-allard/R4 | `r4` | `--accent` |

Only the 7 Dec week has R4 commits (35). Give a legend row above the panel and direct labels on the three largest peaks: "296" at the week of 20 Jul (x 490); "1,409" at the week of 2 Nov (x 797.5), the all-lineage total; and "uor-r4 507" at the week of 30 Nov (x 879.5). Annotate the gap with a bracket over weeks 15 Jun–6 Jul (x 367–449) at y 280: "uor-r4 silent 17 Jun–12 Jul".

**Panel B** (y 340–500, title "UOR ecosystem repos"): a 2-unit line of `ecosystem` (`stroke:var(--c1)`), points r 3 only at the peak (week of 9 Nov, 3,084) and at the max (week of 7 Dec, 3,120, partial). Add a 1.5-unit dashed line of `mvm` (`stroke:var(--muted)`), labelled at its right end "tinylabscom/mvm". y scale 0–3,500 mapped to 500 → 340, gridlines at 0, 1,000, 2,000 and 3,000. Label the line's right end "ecosystem total".

**Shared overlays** (both panels): vertical hairlines `--line` with labels at the top of panel A (12, rotated −90 if crowded):

| date | x | label |
|---|---|---|
| 12 Oct | 736.0 | "D23/D25" |
| 19 Oct | 756.5 | "D42 charter" |
| 9 Nov | 818.0 | "stop" |
| 30 Nov | 879.5 | "D94" |
| 7 Dec | 900.0 | "D97" |

Era initials go at the very top (y 30) as tiny text centred on the era midpoints that fall in range (E3 … E17, using the same dates as Figure 01).

**x axis** (y 520): month labels at Mar 80.0, Apr 182.5 (6 Apr week), May 264.5, Jun 346.5, Jul 449.0, Aug 531.0, Sep 633.5, Oct 715.5, Nov 797.5, Dec 900.0. Axis title: "ISO week (Monday)". y axis titles: "commits per week".

**Accent.** Only the R4 segment (the clean-repo start).

**Caption.** "**Figure Origins 02.** Commits per ISO week, March–December 2026. Top: Casey's lineage repos, with mirrors counted only for unique commits. Bottom: the UOR ecosystem total and MVM, on their own scale. uor-r4 bursts in the week of 20 July (296) after a month's silence and peaks on 2 November; the ecosystem peaks in November–December. The 7 December week is partial. Source: stage2/activity.csv via site/data/origins-commits-week.csv (verified from git logs of 38 repos)."

**aria-label.** "Weekly commits: lineage repos peak at 1,409 in early November; ecosystem repos peak above 3,000 in November and December."

---

## origins-03 — Ideas genealogy

**Purpose.** Show how the core ideas begat one another from Dec 2023 to Dec 2026, which survived into R4, and which were dropped.

**Type.** Node-link diagram on a left-to-right time grid.

**Data.** `origins-genealogy.csv` (18 nodes, 21 edges with verbs).

**Canvas.** `viewBox="0 0 960 540"`. Column headers at y 30 (12, muted): "2023" (x 70), "2024–25" (200), "Feb 2026" (330), "Mar 2026" (460), "Apr–May 2026" (590), "Jun–Sep 2026" (720), "Dec 2026" (870).

**Nodes.** Rounded rects 120×40 (rx 6), centred at the coordinates below. Text 12, up to two lines; the date (12, muted) goes under the box.

| id | label in box | centre |
|---|---|---|
| SH | spherical harmonics | (70, 90) |
| GH | Golden Harmonics | (70, 210) |
| PRIME | primes as angles | (200, 150) |
| ZETA | zeta zeros as referee | (200, 270) |
| SIEVE | 6k±1 sieve | (200, 390) |
| RFOUR | R4 = ℝ⁴ ≅ ℂ² | (330, 150) |
| PSI | ψ phase programme | (330, 270) |
| ROUTER | geometric router idea | (460, 150) |
| HOPF | Hopf base + fibre α | (460, 250) |
| AMR | AMR: K^0.572; Hopf = permuted | (460, 350) |
| RIEM | "Riemannian" reading | (590, 80) |
| PR | prime router | (590, 260) |
| PT | prime transport | (590, 390) |
| UOR | UOR framework | (590, 480) |
| QAT | integer serving + QAT | (720, 220) |
| UORR4 | uor-r4 | (720, 330) |
| BANS | no-attention goal, bans | (720, 430) |
| R4 | R4 native line | (870, 250) |

Node style by `status`:

| status | fill | stroke |
|---|---|---|
| kept | `--c1`, white-on-teal text via `fill:var(--bg)` (if no `--bg`, use `--panel` fill with a `--c1` 2-unit stroke) | — |
| transformed | `--panel` | `--c1` 1.5 |
| dropped | `--panel` | `--muted` 1.5 dashed `4 3`, text muted |

**Edges.** Arrows with a marker id `origins-03-arrow`, 1.2 units, `stroke:currentColor`. Each edge carries its verb from the CSV as a 12-unit label at the midpoint, with a background knock-out rect `fill:var(--panel)`. Route edges as straight lines or simple cubic curves. Draw the long edge SH → R4 as an arc over the top (control points y 20), labelled "returns as L = 4 SH memory (12 Dec)".

**Accent.** The three edges into R4 (SH → R4, HOPF → R4, QAT → R4) and the R4 node stroke are `--accent`: what survived.

Add a small key at the bottom-left (x 20, y 515): three sample boxes, "kept", "transformed", "dropped".

**Caption.** "**Figure Origins 03.** Genealogy of the programme's ideas. Spherical harmonics (Dec 2023) lent their lens to primes (Jan 2024), which were judged against zeta zeros until the February 2026 nulls. ℝ⁴ ≅ ℂ² and the 3 March router idea led to Hopf routing (10 Mar), then prime identities and UOR. Three threads reach the R4 native line: the S³ rotor with Hopf projection, the SH memory and integer serving. Sources: stage2/timeline.md events #2–#143; L-READ-23, L-GEOMETRY-08 (verified logs; the PA-D8 date is a doc claim)."

**aria-label.** "Idea genealogy from spherical harmonics in 2023 to the R4 native line in 2026; Hopf, SH memory and integer serving survive, while zeta, ψ and prime transport were dropped."

---

## origins-04 — People and agents over time

**Purpose.** Show who did the work when: one owner, a growing human ecosystem, and successive AI agents.

**Type.** Gantt chart (horizontal bars) with a broken time axis.

**Data.** `origins-people.csv` (24 rows: actor, kind person|agent, start, end, role). Names and roles only.

**Canvas.** `viewBox="0 0 960 620"`. Label column x 10–220 (actor names, 12, right-aligned at 220). Plot x 230–940.

**Time axis.** Three segments: A 2023-11-15 → 2026-03-01 at x 230–330; B 2026-03-01 → 2026-09-01 at x 336–560; C 2026-09-01 → 2026-12-13 at x 566–940. Zig-zags go in the gaps. Ticks at the bottom (y 595): 2024 235.6; 2025 279.3; 2026 323.0; Mar 330.0; May 410.3; Jul 484.5; Sep 560.0; Oct 674.9; Nov 787.5; Dec 896.4.

**Rows.** Two groups with headings at x 10 ("People" at y 46, "AI agents" at y 300), 12 bold. Order within each group is by start date. Row height 20; the people rows start at y 60 and the agent rows at y 314. Bars are height 10, rx 2; people `--c1`, agents `--c2`. One-day presences (start = end) are diamonds of side 8 in the same colour. Computed x (start, end):

| actor | x0 | x1 |
|---|---|---|
| **People** | | |
| Casey Allard | 230.5 | 936.4 |
| Alex Flom | 328.4 | 936.4 |
| Ari | 340.9 | 936.4 |
| Maura Clark | ◆ 423.7 | |
| Adam (0DX) | ◆ 485.7 | |
| Wil Dahn | 489.4 | 547.8 |
| SpiralCore / FBS authors | ◆ 609.6 | |
| Mark (N3mesis) | ◆ 704.0 | |
| Ron Brazil | ◆ 743.9 | |
| Oliver Beavers | ◆ 820.2 | |
| humuhumu33 | 838.3 | 936.4 |
| **AI agents** | | |
| ChatGPT | 232.4 | 411.5 |
| Claude Opus 4.6 (IDE) | 340.9 | 418.8 |
| Gemini / NotebookLM | 489.4 | 517.4 |
| Claude (claude.ai audits) | 517.4 | 627.7 |
| Claude Cowork tasks | 544.2 | 547.8 (min width 4) |
| Codex "Astra" / Codex | 605.9 | 765.7 |
| Antigravity (Gemini) | 624.1 | 889.2 |
| DeepSeek lab | 627.7 | 845.6 |
| Kimi | 627.7 | 827.4 |
| Claude Code (labs / loop) | 674.9 | 936.4 |
| Codex (returned) | 823.8 | 900.1 |
| Fable 5.2 | 820.2 | 834.7 |
| Google AI Studio / Gemini | 921.8 | 936.4 |

Put Codex "Astra" and Codex (returned) on the same row, with a dotted connector between 765.7 and 823.8 labelled "away (lexlean-r4)".

**Annotations.** A shaded `--panel` vertical band over x 605–720 (12 Sep–19 Oct), labelled at the top "agents multiply; evaluator unprotected (25 Sep)". A hairline at 28 Nov (x 885) labelled "repo hidden → R4-Labs". A hairline at 8 Dec (x 921.8) labelled "AI Studio designs R4". Show the role text in a `<title>` tooltip on each bar, not on the canvas.

**Accent.** None needed. If one is used, make it the Google AI Studio bar (the current designer).

**Caption.** "**Figure Origins 04.** People (teal) and AI agents (sea glass) in the record, names and roles only. ChatGPT carried the solo period to May 2026. The UOR community joined from May. Five vendors' agents ran in parallel from September, and Google AI Studio has written all R4 code since 8 December. Source: stage2/timeline.md §4 via site/data/origins-people.csv (dates are first and last appearance in the record, verified logs)."

**aria-label.** "Gantt chart of people and AI agents: one owner throughout, collaborators from May 2026, many agents in parallel from September 2026."

---

## origins-05 — Model lines as a family tree

**Purpose.** Show descent among model lines (what reused code or ideas from what), each terminal result, and the convergence on R4.

**Type.** Swimlane-aligned phylogeny: tracks as rows, eras as columns. This is distinct from the Models chapter's Gantt (`models-01`): here the edges are the content.

**Data.** `origins-family.csv` (33 nodes, 35 edges; `link` = code | idea).

**Canvas.** `viewBox="0 0 960 640"`. Era column x(i) = 70 + 49·i for era index i (E0 = 70, E1 = 119, E2 = 168, E3 = 217, E4 = 266, E5 = 315, E6 = 364, E7 = 413, E8 = 462, E9 = 511, E10 = 560, E11 = 609, E12 = 658, E13 = 707, E14 = 756, E15 = 805, E16 = 854, E17 = 903). Era labels go at the top (y 36, 12, muted); add faint `--line` column gridlines.

**Tracks.** Labels at x 10 (12): 1 math y 80; 2 Hopf route y 140; 3 prime y 200; 4 table y 260; 5 read y 320; 6 stack y 380; 7 discrete y 440; 8 serving y 500; 9 ternary y 560.

**Nodes.** Circles r = 7 at (x(era), track y). Where two nodes share a track and era (PATH and SMX, both read/E7), offset the second by +22 in x. Fill by outcome:

| outcome | fill / stroke |
|---|---|
| passed own bar | `--c1` |
| partial | `--c2` |
| falsified | `--muted` |
| running | `--c3` with a `currentColor` 1.5 ring |
| no test / stopped | no fill, `stroke:var(--muted)` 1.5 |

Each node has its label (12) above and its decisive number (12, muted) below, both from the CSV. Alternate the label above/below for neighbours closer than 60 units on one track.

**Edges.** Cubic curves from the source node's right edge to the target's left edge. `code` edges are solid 1.5; `idea` edges are dashed `4 3` 1.2; both `stroke:currentColor` at 70 % opacity, arrow marker id `origins-05-arrow`. Edges that cross tracks bend at the midpoint column.

**Accent.** The R4N node (track 9, E17), ringed at r 10, and the four edges into it (CONV → R4N, D11 → R4N, ROTOR → R4N, HMEM → R4N) are `--accent`: every family converges on R4. Also accent the label "running: Rung 3 not passed".

**Key** at the bottom-left (y 615): fill swatches for the five outcomes, plus solid "code reused" and dashed "idea only".

**Caption.** "**Figure Origins 05.** Model lines as a family tree. Each track is a mechanism family, each node a line placed in its era and labelled with its decisive number, each edge code reuse (solid) or idea only (dashed). Only the engineering lines (D11 serving, M1) passed their own bars. Every family converges on the native R4 line, which is still running. Sources: site/data/origins-family.csv from stage2/timeline.md §6 F-T4 and ledger entries L-MODELS-01…28, L-ROUTING-08/10/18/21/25/29, L-READ-02/10/16/18/21/23 (verified logs)."

**aria-label.** "Family tree of model lines from Golden Harmonics to R4; most nodes are falsified or partial, and all families feed the running R4 native line."

---

## origins-06 — What "R4" meant, over time

**Purpose.** Show that one word carried several meanings and that the code didn't unify them; this supports the chapter's "name before structure" finding.

**Type.** Annotated horizontal timeline (dates linear), plus a side box.

**Data.** `origins-r4-word.csv`.

**Canvas.** `viewBox="0 0 960 360"`. Time axis line at y 180, x 60–900, linear 2026-02-01 → 2026-12-13 (315 days). Month ticks (12): Feb 60.0, Mar 134.7, Apr 217.3, May 297.3, Jun 380.0, Jul 460.0, Aug 542.7, Sep 625.3, Oct 705.3, Nov 788.0, Dec 868.0.

**Markers.** Circles r = 6 on the axis, with a leader line to a label card. Cards are rects about 150×46 with `--panel` fill and text 12, two lines. They alternate above (card top y 60) and below (card top y 230). Meanings are grouped by kind with these fills: mathematics `--c1` (7 Feb, 16 Feb); interpretation `--c3` (10 Apr, 20 May); name `--c2` (23 May, 9 Jun, 8 Dec).

| date | x | card text | side |
|---|---|---|---|
| 7 Feb | 76.0 | "ℝ⁴: 'all the way up to R^4'" | above |
| 16 Feb | 100.0 | "ℂ² ≅ ℝ⁴ spinning top" | below |
| 10 Apr | 241.3 | "'Riemannian' via 2i" | above |
| 20 May | 348.0 | "R⁴ tangent-space router (month only)" | below |
| 23 May | 356.0 | "product: R4 Prime Router" | above, card shifted right to x 380 |
| 9 Jun | 401.3 | "repo: uor-r4" | below, shifted right to x 430 |
| 31 Jul | 540.0 | "audit: R4Vector ≠ Spin(4) module" | above |
| 8 Dec | 886.7 | "repo: Casey-allard/R4" | below, right-aligned to 900 |

**Side box** (x 700–900, y 60–140, dashed `--line` stroke): "In the UOR ecosystem: 'Prism R4' route policy chooses which engine and weights answer" (12), with "[L-ROUTING-33]" in muted 12.

**Accent.** The 31 Jul audit marker and card stroke: the moment the record shows the meanings were never connected in code.

**Caption.** "**Figure Origins 06.** Meanings of 'R4' in 2026. It began as the space ℝ⁴ ≅ ℂ² in prime work (7–16 Feb). It was reinterpreted as 'Riemannian' (10 Apr) and as a tangent-space router (May), then became a product and repo name. A 31 July audit found the router's `R4Vector` unstructured, while a Spin(4) quaternion module sat unused. Sources: stage2/timeline.md #15, #16, #34, #38 (doc claim, month only), #39, #42, #51, #137; L-ROUTING-34, L-ROUTING-33."

**aria-label.** "Timeline of the word R4 in 2026: mathematics in February, interpretations in April and May, names from May; a July audit found them unconnected in code."

---

## origins-07 — The rule chain in brief

**Purpose.** A compact view of how the main bans arrived and were reversed. The Process/rules chapter carries the full matrix; this is the chapter-level summary.

**Type.** State strips (one horizontal band per rule) over time.

**Data.** `origins-rules.csv` (rule, start, end, state, change_decision, note).

**Canvas.** `viewBox="0 0 960 330"`. Rule labels at x 220, right-aligned (12). Time x 230–940 linear 2026-07-01 → 2026-12-13 (165 days). Month ticks (12) at y 300: Jul 230.0, Aug 363.4, Sep 496.8, Oct 625.9, Nov 759.3, Dec 888.4.

**Rows.** Band height 26, 10-unit gaps:

| row | rule | y top |
|---|---|---|
| 1 | softmax (training) | 50 |
| 2 | matmul/GEMM (training) | 86 |
| 3 | float (training) | 122 |
| 4 | dense matmul (serving) | 168 |
| 5 | float (serving) | 204 |
| 6 | integer multiply/divide (serving) | 240 |

Add a group label "training" at x 10 beside rows 1–3 and "serving" beside rows 4–6, with a hairline between the groups.

**Segments.** rects with a 2-unit surface gap between adjacent segments. Fill by state:

| state | fill |
|---|---|
| banned | `--c1` |
| allowed | `--c2` |
| limited | `--c3` |
| none (no rule yet) | `--panel` with `stroke:var(--line)` |

Computed x (start → end):

| rule | segments |
|---|---|
| softmax T | allowed 230.0→673.2; banned 673.2→914.2 (D23); allowed 914.2→940.0 (D97) |
| matmul T | allowed 230.0→673.2; banned 673.2→914.2 (D25); allowed 914.2→940.0 (D97) |
| float T | allowed 230.0→673.2; limited 673.2→677.5 (D25); banned 677.5→699.0 (D32); limited 699.0→810.9 (D37); banned 810.9→914.2 (D85); allowed 914.2→940.0 (D97) |
| dense matmul S | allowed 230.0→303.2; banned 303.2→574.2 (charter v0, doc claim: draw this one segment with 50 % opacity and a dashed outline); limited 574.2→673.2 (D0-b/D5); banned 673.2→884.1 (D25); limited 884.1→940.0 (D94) |
| float S | none 230.0→608.7; banned 608.7→849.6 (D11); limited 849.6→940.0 (D90 Studio exemption) |
| int mul/div S | none 230.0→574.2; banned 574.2→742.1 (D0-a); allowed 742.1→940.0 (D80/D81) |

Put the decision id (12) at each change point, just above the band, where space allows (skip D25's float T sliver, and label D32 with a leader line).

**Accent.** One rect with no fill, `stroke:var(--accent)` 2, spanning x 673.2–914.2 and y 46–152 (rows 1–3): the training-side ban window. Label it above, in accent-coloured stroke-free text: "training bans 12 Oct → 7 Dec: 56 days, reversed by D97". Put text in `currentColor` and only the frame in accent if the style forbids accent text.

**Key** at the right top (x 760, y 20): swatches for banned / limited / allowed / no rule.

**Caption.** "**Figure Origins 07.** The main rules, July–December 2026. Training-side bans on softmax, GEMM and float (12 Oct → 7 Dec, outlined) were reversed by D97. Serving rules held: no dense matmul and no float, apart from the D90 Studio exemption for an external model. Integer multiply/divide came back with D80/D81 after 39 days. The July charter row is a doc claim. Sources: stage2/timeline.md §3.1 via site/data/origins-rules.csv; L-PROCESS-02, L-PROCESS-03."

**aria-label.** "State strips for six rules; training bans span 12 October to 7 December and are reversed on 7 December, while serving bans persist."
