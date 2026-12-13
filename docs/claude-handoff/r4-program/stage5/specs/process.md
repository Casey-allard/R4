# Figure specs: chapter `process` ("How the research was run")

Seven figures, `site/figs/process-01.svg` … `process-07.svg`. Follow `stage5/FIGURE-STYLE.md` exactly: one `<figure id="fig-process-NN">` fragment per file, hand-written inline SVG, colours only through `style="fill:var(--…)"` / `stroke:var(--…)`, text `fill="currentColor"`, `font-family="inherit"`, labels 12–14 units, ids prefixed `process-NN-`. Every number drawn must match the named CSV in `site/data/`. Charts: one axis, bars from zero, thin marks, values on bars when few, control/baseline in `--muted`, the one finding in `--accent`. No legends where labels can sit on marks; where ≥ 2 series need a key, put a compact inline key above the plot.

Palette roles used throughout: `--c1` deep teal = allowed / primary series; `--c2` sea glass = secondary; `--c3` ochre = limited / conditional / untested; `--muted` grey = controls, baselines, "not a rule"; `--accent` vermilion = banned state or the failing result that carries the finding; `--panel` box fill; `--line` gridlines and hairlines.

---

## process-01 — Rules over time (legality matrix with reversal durations)

- **Purpose.** Show when each operation was allowed, limited or banned, and that three training-side purity bans were reversed after 5, 39 and 56 days.
- **Type.** Time × rule matrix of horizontal state bars (Gantt-style), with decision ticks and three duration brackets.
- **viewBox.** `0 0 960 560`.
- **Data.** `site/data/process-01-rules.csv` (columns `rule,row_order,start,end,state,days,decision_at_start,note`; 45 segments, 11 rules), `process-01-events.csv` (11 decision ticks with quotes), `process-01-durations.csv` (3 brackets).
- **Geometry.**
  - Plot area x 200–940, y 60–470. Time axis linear from 2026-07-01 (x = 200) to 2026-12-12 (x = 940): 164 days → 4.512 units/day. Month ticks at 1 Jul, 1 Aug, 1 Sep, 1 Oct, 1 Nov, 1 Dec on a top axis at y = 50 (labels "Jul" … "Dec"), vertical gridlines `stroke:var(--line)`.
  - 11 rows in `row_order` (1 at top), row pitch 36, bar height 20, row label right-aligned at x = 192 (sentence case, e.g. "softmax in serving", "matmul/GEMM in training", "int multiply/divide in serving", "bounded int dots in serving", "transformer comparisons", "CPU model compute", "Python").
  - Segment fill by `state`: A → `var(--c1)`; B → `var(--accent)`; L → `var(--c3)`; none → no fill, hairline outline `stroke:var(--line)`. 2-unit gap between adjacent segments. Put the decision code (`decision_at_start`, shortened: "D23", "D32", "D37", "D80/81", "D85", "D94", "D97", "D28") inside a segment when it is ≥ 28 units wide, white-on-fill not allowed → use `fill="currentColor"` text placed just above the bar instead if contrast is doubtful.
  - Cluster marker: a thin vertical band x for 12–13 Oct (`fill:var(--panel)`) behind all rows, labelled at the bottom "12–13 Oct: D23–D32".
  - Decision ticks along a strip at y = 485: one short tick per row of `process-01-events.csv` at its date, label = `decision` (12 px), staggered on two lines to avoid collisions (D23/D25 and D28/D32 share dates: write "D23 D25" and "D28 D32").
  - Duration brackets (from `process-01-durations.csv`) drawn above the relevant rows as thin `stroke:var(--accent)` brackets with end caps: "5 days" over float in training 13→18 Oct; "39 days" over int multiply/divide in serving 19 Sep→28 Oct; "56 days" over softmax in training and matmul/GEMM in training 12 Oct→7 Dec (one bracket spanning both rows, at the right edge).
  - Three quotes in small italic text at the bottom (y 515–550), each tied by a hairline to its tick: D23 "no softmax anywhere ever no matter what"; D37 "ban expensive operations"; D97 "I feel like this is giving up, but sure yes lets do it".
  - Inline key above the plot (y = 30): three swatches "allowed", "limited", "banned".
- **Caption.** "**Figure process 01.** Which operations were legal, by date. Serving-side cost rules mostly held; training-side purity bans were reversed after 5 days (float, D32→D37), 39 days (integer multiply, D11→D80/D81) and 56 days (softmax and GEMM in training, D23/D25→D97). Decision record: uor-r4 `docs/integration/DECISIONS.md` and archived D0–D41 [L-PROCESS-03; timeline §3]."

---

## process-02 — Failure taxonomy by category and era

- **Purpose.** Show that instrument (I) and process (P) failures dominate, and that they concentrate in October to mid-November.
- **Type.** Category × era matrix of proportional squares (heat-table), with row and column totals as thin bars.
- **viewBox.** `0 0 900 460`.
- **Data.** `site/data/process-02-taxonomy.csv` (`category_code,category,era,primary_count,secondary_count,failure_ids`); per-failure list `process-02-failures.csv` (64 rows) for tooltips/titles.
- **Geometry.**
  - Rows (top → bottom, by total primary count): P process / metric gaming (17), I instrument defect (16), F fixed vs learned structure (10), R rule-imposed (6), D data / objective (6), T train/serve mismatch (6), S scale (3). Row labels right-aligned at x = 230, "P · process / metric gaming" style.
  - Columns (left → right): "Origin to May 2026", "Jul to Sep", "Oct to mid-Nov", "Nov", "Dec and cross-cutting". Column centres at x = 300, 410, 520, 630, 740; header labels at y = 40, two lines if needed.
  - Cell: a square centred in a 100 × 50 cell, side = 9 × sqrt(primary_count) units (count 7 → 23.8). P and I squares `fill:var(--accent)`; all other categories `fill:var(--c1)`. Count printed to the right of the square (12 px). Empty cells: a 2-unit dot `fill:var(--muted)`. Secondary mentions: a small hollow ring `stroke:var(--muted)` to the upper right if `secondary_count` > 0, with the number beside it in 11 px muted text.
  - Row totals: a horizontal bar starting x = 800, length = 5 × total (P 85, I 80, F 50, R 30, D 30, T 30, S 15), value at bar end. Column totals beneath the matrix at y = 420: Origin 7, Jul–Sep 7, Oct–mid-Nov 20, Nov 15, Dec 15 (thin vertical bars height = 4 × total, values above).
  - Bracket on the right of rows P and I: "33 of 64".
  - Each cell carries a `<title>` with `failure_ids` (e.g. "F16 F20 F26 F27 F31 F32 F34").
- **Caption.** "**Figure process 02.** The 64 catalogued failures by primary category and era. Process and instrument failures (vermilion) are 33 of 64 and peak in October to mid-November, when the operation bans and the agent loop arrived together; data failures appear only once a model got far enough for data to limit it. Classification: Stage 3 failure taxonomy [ledger-process, failure taxonomy]."

---

## process-03 — Agent units over time

- **Purpose.** Show who did the work in the loop era and when, and place it against the wider roster.
- **Type.** Two panels stacked: (a) stacked weekly bar chart of loop units by lab; (b) roster Gantt of agents and bots, Dec 2023 → Dec 2026, with a zoomed time scale.
- **viewBox.** `0 0 940 620`.
- **Data.** (a) `site/data/process-03-units-weekly.csv` (8 weeks × 6 labs); totals `process-03-lab-totals.csv`. (b) `process-03-roster.csv` (14 rows; `start,end` ISO dates; OpenCode dates are month-level, draw its bar with a dashed outline).
- **Panel (a), y 30–330.** x axis: 8 week columns (Monday 19 Oct … 7 Dec), bar width 60, pitch 90, starting x = 140. y axis: 0–450 units, 0.6 units per unit (450 → 270 tall), gridlines every 100, axis label "loop units per week". Stack order bottom→top and fill: claude `var(--c1)`, codex `var(--c2)`, deepseek `var(--c3)`, kimi `var(--muted)`, antigravity `var(--panel)` with `stroke:currentColor` 1-unit outline, ncq tiny `currentColor` cap. 2-unit gaps between segments. Week total above each bar (343, 222, 404, 160, 203, 241, 114, 1). Direct labels: to the right of the last full bar, a label column naming each lab with its total units ("Claude 540", "DeepSeek 409", "Codex 363", "Antigravity 209", "Kimi 162", "NCQ 5"), each next to a swatch. Annotations (12 px, hairline leaders): week of 2 Nov "DeepSeek CPU programme (274)"; week of 26 Oct "M1 closed 30 Oct"; week of 9 Nov "owner stops compute 10 Nov"; week of 30 Nov "Gate 0, blind panels"; week of 7 Dec "training stopped 6 Dec". Panel title (left, 13 px): "Loop units by lab, 1,688 in total".
- **Panel (b), y 370–600.** Piecewise time axis: Dec 2023–Jun 2026 compressed into x 140–360 (one tick per half-year: "Dec 2023", "Jul 2024", "Jan 2025", "Jul 2025", "Jan 2026"), Jul–Dec 2026 expanded into x 370–920 (monthly ticks). Draw a visible axis break (two short slashes) at x 365. One row per roster entry (pitch 16, bar height 10), label at x 132 right-aligned (short: "ChatGPT", "Claude IDE", "Claude Cowork", "Codex Astra", "Antigravity", "DeepSeek/OpenCode/Kimi join", "Claude cloud review", "5 loop labs", "OpenCode", "Fable 5.2", "Claude PM", "AI Studio (R4 author)", "r4-engine bot", "r30-engine bot"). Fill: humans' tools `var(--c1)`; review/handoff roles `var(--c2)`; bots `var(--muted)`; "AI Studio (R4 author)" `var(--accent)` with a note at its right "authors code, no review record". Bars shorter than 4 units drawn as 4-unit ticks.
- **Caption.** "**Figure process 03.** Who did the work. Top: 1,688 loop units by lab and week, 19 Oct – 7 Dec 2026; DeepSeek's November peak is the CPU programme, which produced no model result. Bottom: the wider roster from the ChatGPT era to the Gemini-authored R4 repo. Sources: uor-r4 `docs/loop/tasks/` counts [stage1 uor-r4-loop, loop statistics; L-PROCESS-17]."

---

## process-04 — The loop unit and where failures leaked through

- **Purpose.** Depict the Loop Kit cycle and mark, at each step, what it did well and the measured leak.
- **Type.** Mechanism diagram: a horizontal pipeline of 9 step boxes wrapping into a cycle, with callouts above (what worked, `--c1`) and below (leak, `--accent`).
- **viewBox.** `0 0 960 520`.
- **Data.** `site/data/process-04-loop.csv` (9 rows: `step_order,step,what_happens,what_worked,leak_point,leak_number`).
- **Geometry.**
  - Two rows of boxes, left→right on the top row, right→left on the bottom row, forming a loop. Top row (y 170–230): 1 ORDER, 2 cancel probe, 3 SHEET + FIT, 4 work, 5 gates — box width 150, height 60, x starts 20, pitch 186. Bottom row (y 330–390), right→left: 6 REPORT (under box 5), 7 review, 8 queue, 9 verify + render (under box 2). A return arrow from box 9 back up to box 1 on the left side labelled "next unit". Boxes `fill:var(--panel)`, `stroke:currentColor`; step name 14 px bold-ish (use `font-weight="600"`), one-line `what_happens` paraphrase beneath in 11 px (≤ 5 words: "scope, done-when, stop rules"; "instrument or mechanism?"; "pre-register, review fitness"; "code or run"; "planted-fault gates"; "negatives first"; "fresh-context review"; "next or repair unit"; "render STATE from main").
  - Arrows between boxes `stroke:currentColor` with a marker `id="process-04-arrow"`; label each arrow with a verb (12 px): "copies to", "classes", "releases", "produces", "passes", "records", "approves", "schedules", "renders".
  - Callouts above the top row / below the bottom row: small text blocks joined by hairlines. "Worked" callouts in `--c1` dot + text: ORDER "stop rules written first"; cancel probe "D31: tool vs mechanism"; gates "proven failable"; REPORT "negatives recorded"; review "caught trainer/server mismatch (claude-384)"; queue "records stopped drifting". "Leak" callouts with an `--accent` dot and the number in bold: probe "36 instrument / 7 mechanism"; FIT "293 FIT / 8 NOT_FIT of 313"; work "Gate 0 → 0n: 10 variants"; gates "12 of 12 guard tooling, 0 capability"; REPORT "results 78 % → 11 % of records"; review "dense loops missed (claude-448)"; queue "up to 7 review rounds"; verify "status file M2 512/512 vs blind 51/128".
  - A dashed `--accent` box enclosing nothing, placed between box 4 and box 5 below the row, labelled "missing step: read a served reply" with a hairline to box 4.
  - Top-left title (13 px): "One unit = one fresh headless session".
- **Caption.** "**Figure process 04.** The Loop Kit unit (adopted 20 Oct 2026, D43–D59) and where it leaked. It kept records consistent across five vendors; it had no step that read the served model's output, and its gates and reviews rarely blocked. Sources: [L-PROCESS-12; L-PROCESS-13; L-PROCESS-14; L-PROCESS-16; L-PROCESS-19]."

---

## process-05 — Development panel vs sealed blind panel

- **Purpose.** Show the collapse from development to blind scores on M2 told-fact recall, with the bar and the controls.
- **Type.** Dumbbell chart, one row per model, plus a small column of `role_swapped` bars.
- **viewBox.** `0 0 900 340`.
- **Data.** `site/data/process-05-devblind.csv` (5 rows).
- **Geometry.**
  - x axis "complete pairs out of 128", linear 0–128 over x 180–720 (4.219 units per pair), ticks every 16, gridlines `--line`.
  - Rows y = 80, 130, 180, 230, 280; labels at x 172 right-aligned: "claude-468 s5000", "claude-471 s5000", "claude-474 s2000", "claude-477 s5000", "claude-483 s100".
  - Dev dot (radius 6, `fill:var(--muted)`) at dev value; blind dot (radius 6, `fill:var(--accent)`) at blind value; connecting line 2 units `stroke:var(--muted)`. Values printed beside each dot (dev 105, 60, 56, 72; blind 51, 15, 22, 7, 21). claude-483 has no dev value: blind dot only, with "dev n/a" in muted text.
  - Vertical dashed line at 52 (x = 399.4), `stroke:var(--c1)`, labelled at top "bar 52".
  - Right column x 760–880: `role_swapped` complete as thin horizontal bars from x 760, scale 1 unit per pair (28, 98, 86, 94, 62), `fill:var(--c3)`, values at ends; column header "role-swapped".
  - Footer line (12 px, muted): "nokv, no-memory and ablated arms scored 0 in every blind read".
  - Inline key above plot: grey dot "development panel (read before tuning)", vermilion dot "sealed blind panel".
- **Caption.** "**Figure process 05.** Told-fact recall (M2) on the development panel and on newly drawn sealed blind panels, 1–4 Dec 2026. Every model fell below the bar of 52 once the panel was one nobody had read; meanwhile `milestones.json` recorded M2 as 512/512. Measured; REPORTs claude-469, -473, -476, -478, -484 [L-PROCESS-10]."

---

## process-06 — The evidence ladder

- **Purpose.** Show the rungs a claim must climb (claim → test → control → sealed/independent → recheck) and where each of the programme's headline claims stopped.
- **Type.** Diagram + matrix: a ladder header of five rungs across the top; one row per claim with a marker per rung; final status at the right.
- **viewBox.** `0 0 960 600`.
- **Data.** `site/data/process-06-evidence-ladder.csv` (11 claims; columns `claim_test,control,sealed_or_independent,recheck` each ∈ {pass, fail, invalid, absent, confirms control}; `final_status`).
- **Geometry.**
  - Header (y 30–90): five rung boxes across x 360–820 (width 80, pitch 92), joined by arrows labelled "beats?" / "survives?" / "holds blind?" / "reproduced?" over the four gaps; rung labels "claim tested", "against a control", "sealed or independent", "rechecked". (Five steps: the claim itself is the row label on the left; the four columns are the rungs.) Draw the header as an actual ladder: two vertical rails at x 350 and 830, rungs as the boxes.
  - Rows (y from 120, pitch 40): claim label left-aligned at x 20 (≤ 40 chars; use the `claim` column shortened, e.g. "Fixed Hopf routing beats learned gating", "v0.1.0-alpha qualification", "Skip-mix lane PROMOTE", "M1: stack carries chat", "M2: 512/512 told facts", "Gate 0: KV read needed", "Method is the limit (2.80 bits)", "LexLean controls verified", "R4 Rung 1 recall 100 %", "Multiplier-free saves energy", "R4 train = serve bit-exact"), date in muted 11 px under it.
  - Markers in each rung column (centre x 400, 492, 584, 676; use the four rung columns): pass = filled circle r 7 `fill:var(--c1)`; fail = filled circle `fill:var(--accent)`; invalid = `--accent` ring with a diagonal slash; absent = hollow circle `stroke:var(--muted)`; "confirms control" (the recheck agreed with a failed control) = small `--c1` ring. Draw a thin `--line` connector from the first marker to the last non-absent marker so the eye sees how high each claim climbed.
  - Final status at x 720–940: text in 12 px, `fill="currentColor"`, preceded by a 10 × 10 swatch: "supported" `--c1`; "narrowed" `--c3`; "withdrawn", "contradicted", "not met", "gate invalid", "vacuous", "unverified since 3 Nov" `--accent`. Hover `<title>` on each row with the `note` column.
  - Bottom note (12 px): "Most claims that failed stopped at the control rung; the one claim with every rung passed is R4's bit-exact parity."
- **Caption.** "**Figure process 06.** The evidence ladder applied to eleven headline claims, Mar–Dec 2026. A claim is tested, then run against a control it should beat, then against a panel nobody has read, then rechecked by someone else. Sources per row in `process-06-evidence-ladder.csv` [L-PROCESS-01; L-PROCESS-05; L-PROCESS-06; L-PROCESS-07; L-PROCESS-10; L-PROCESS-11; L-PROCESS-20; L-PROCESS-23; L-PROCESS-28]."

---

## process-07 — Verification depth: what "proved" and "verified" actually check

- **Purpose.** Order the ecosystem's verification artefacts from "stated, not built" to "bit-exact recomputation" and show the volume at each depth, so the reader sees that the largest volume sits at a shallow rung.
- **Type.** Vertical ladder (depth axis) with a horizontal log-scale volume bar per artefact.
- **viewBox.** `0 0 900 480`.
- **Data.** `site/data/process-07-verification.csv` (8 rows; `rung,level,artefact,claimed_language,what_is_checked,volume,volume_unit,ci_status`).
- **Geometry.**
  - Left: a depth ladder, rails at x 40 and 90, rungs at y = 420 (rung 1, shallowest) up to y = 70 (rung 7, deepest), pitch 58; rung labels at x 100: 1 "stated, not built", 2 "cited, source absent", 3 "closed instance checks", 4 "structural replay", 5 "quantified lemmas", 6 "constructive claim register", 7 "bit-exact recomputation". Arrow up the ladder labelled "deeper check".
  - Bars start at x 360; log10 scale: x = 360 + 120 × log10(volume) (volume 1 → 360, 10 → 480, 100 → 600, 1,000 → 720, 15,432 → 862.6). Gridlines at 1, 10, 100, 1,000, 10,000; axis label "claims or statements (log scale)". Rung 3 holds two bars (LexLean controls 15,432; frontier 378), stacked 14 units apart.
  - Artefact label in 12 px at x 230–350 left of each bar (e.g. "uor-addr Lean", "uor-matmul ledger", "LexLean controls", "lexlean-r4 frontier", "verify_trace", "uor-r4 formal/", "rule30 register", "R4 parity gates"). Value and unit at bar end ("70 statements", "21 claims", "15,432 theorems", "378 claims", "1 use (a test)", "9 files, 725 lines", "115 claims", "3 machines per gate").
  - Colour by `ci_status`: "not built", "source missing", "Lean not run since 3 Nov", "passes forged fingerprints" → `fill:var(--accent)`; "builds; no sorry", "kernel-checked", "passes every gate" → `fill:var(--c1)`.
  - Under each bar, the `claimed_language` in muted 11 px quotes ("theorems", "some-true upstream", "proved / verified", "certificate replay", …).
- **Caption.** "**Figure process 07.** Verification depth across the ecosystem. The largest volume ('proved', 15,432 LexLean controls) is closed instance checks by `rfl`/`decide`, not re-verified since the conformance gate stopped calling Lean on 3 Nov 2026; the deepest checks (rule30's register, uor-r4 `formal/`, R4's bit-exact parity) are small and honestly scoped. Counts re-checked in Stage 3 [L-PROCESS-22; L-PROCESS-23; L-PROCESS-24; L-PROCESS-25; L-PROCESS-26; L-PROCESS-07]."

---

## Data files written for this chapter

| File | Rows | Derived from |
|---|---|---|
| `site/data/process-01-rules.csv` | 45 segments | `stage4/data/diagnosis-fig4-rules.csv` (11 of its rules) + computed `days`; timeline §3.1 |
| `site/data/process-01-events.csv` | 11 | DECISIONS index and archive (quotes as in L-PROCESS-03, timeline §3.2) |
| `site/data/process-01-durations.csv` | 3 | timeline §3.2 (5 / 39 / 56 days) |
| `site/data/process-02-taxonomy.csv` | 35 | `stage4/data/diagnosis-fig1-matrix.csv` relabelled |
| `site/data/process-02-failures.csv` | 64 | copy of `stage4/data/diagnosis-fig1-failures.csv` (ledger-process taxonomy F01–F64) |
| `site/data/process-03-units-weekly.csv` | 8 | stage1 uor-r4-loop.md "Units per lab per week" |
| `site/data/process-03-lab-totals.csv` | 6 | stage1 uor-r4-loop.md "Lab presence" |
| `site/data/process-03-roster.csv` | 14 | L-PROCESS-17, timeline §4.2 |
| `site/data/process-04-loop.csv` | 9 | L-PROCESS-12/13/14/16/19, L-PROCESS-05/10 |
| `site/data/process-05-devblind.csv` | 5 | L-PROCESS-10 (= stage4 diagnosis-fig3-devblind.csv) |
| `site/data/process-06-evidence-ladder.csv` | 11 | L-PROCESS-01/05/06/07/08/10/11/20/21/23/28 |
| `site/data/process-07-verification.csv` | 8 | L-PROCESS-07/22/23/24/25/26 |
