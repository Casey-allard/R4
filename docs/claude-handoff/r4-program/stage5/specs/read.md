# Figure specs: chapter `read` ("The read problem: attention, memory and addressing without softmax")

Seven figures. Each becomes `stage5/site/figs/read-NN.svg` as one `<figure id="fig-read-NN">` fragment following `stage5/FIGURE-STYLE.md`: hand-authored inline SVG, `font-family="inherit"`, colours only through `style="fill:var(--…)"` / `stroke:var(--…)`, ids prefixed `read-NN-`, text 12–14 units, labels in sentence case. Data files are in `stage5/site/data/` and were computed by `/home/user/scripts/stage5/read/figdata.py` and `cell600.py` (python -I) or transcribed from the cited reports. Every number drawn must come from the named CSV. Colour roles: `--accent` = the finding; `--c1` deep teal = primary series / main structure; `--c2` sea glass = secondary; `--c3` ochre = third series or "untested"; `--muted` = controls, baselines; `--panel` box fill; `--line` gridlines.

Chart rules applied throughout (dataviz method within the site palette): one y-axis per panel, never dual; bar axes start at zero; 2-unit lines; markers ≥ 8 units; direct labels on marks instead of legends where ≤ 4 series; baselines/controls drawn muted beside the result; values printed on bars when few; recessive gridlines (`--line`, 1 unit).

---

## read-01 — Copy versus choose

- **Purpose.** Show the distinction the chapter turns on: the model copies a told value when only one is present, but does not choose between two by the question.
- **Type.** Two-panel diagram with small bar insets. viewBox `0 0 900 460`.
- **Left panel (x 20–430), title "Copy (Gate 0c)".** A rounded `--panel` box holding a passage line: "The password for the shed is clay." with the word "clay" in a rounded highlight (`--c1` fill at low opacity is not allowed—use a `--c1` stroke rectangle around the word). Below it, the reply line "The password for the shed is clay." An arrow (`--c1`, marker `read-01-arrow`) from the passage word to the reply word, labelled "pointer copies". Under the panel, a three-bar inset (vertical bars, axis 0–64, label "exact replies of 64"): "trained" 59 (`--c1`), "no KV" 0 (`--muted`, drawn as a 1-unit stub with value label), "gate off" 0 (`--muted`). Value labels on bars. Small note under the inset: "one candidate value per passage".
- **Right panel (x 470–880), title "Choose (m2-fresh256)".** Passage box with two lines: "My job is in Leeds." and "My home is in York.", then question "Where do I work?". Draw two arrows from "Leeds" and "York" converging to a reply slot labelled "first reply token" (the slot outlined in `--accent`). Label on the slot: "must pick by the question". Under the panel, a horizontal stacked bar of 256 replies split into three segments with 2-unit surface gaps: "asked fact 85" (`--c1`), "other fact 82" (`--c2`), "neither 89" (`--muted`); direct labels above each segment. Beneath it, a single text line: "pairs complete 0 of 128".
- **Inset (right panel, bottom right, small).** Two short horizontal bars on a 0–365 scale, label "failing job rows where job key wins": "raw keys 21" (`--muted`), "length-equalised keys 85" (`--c2`); a text note "280 still pick home".
- **Data.** `read-01-copy-choose.csv` (all rows; sources claude-459, claude-466, claude-480 REPORT.md lines given in the CSV).
- **Caption.** **Figure read 01.** Copying is solved, choosing is not: the integer pointer copies a novel word 59/64 times when it is the only value in the passage (controls 0/64), but with two told facts the first reply token copies the asked fact 85, the other 82 and neither 89 times of 256, with 0/128 pairs; equalising key lengths flips only 85 of 365 failing rows. Measured, VERIFIED-LOG [L-READ-18; claude-459, claude-466, claude-480 REPORT.md].

---

## read-02 — The lawful weights are compact kernels; Tsallis-16 hugs the Gaussian

- **Purpose.** Show READ-MATH Prop 1.5: on unit-norm keys, softmax, sparsemax, entmax15 and top-k are the Gaussian, Epanechnikov, biweight and uniform kernels; Tsallis-16 is nearly the Gaussian.
- **Type.** Line chart, one panel. viewBox `0 0 860 420`. Plot area x 80–800, y 40–350.
- **Axes.** x: "distance between query and key, d = ‖q − k‖" from 0 to 2.0, ticks at 0, 0.5, 1.0, 1.5, 2.0. y: "weight before normalisation" from 0 to 1.0, ticks every 0.25. Gridlines `--line`.
- **Series** (columns of `read-02-kernels.csv`, x = `distance_d`, 201 points each; draw as polylines):
  - `softmax_gaussian_beta4` — `--muted`, 2-unit line, label at d≈1.3 "softmax (Gaussian)".
  - `tsallis16_beta4` — `--accent`, 2-unit dashed (`stroke-dasharray 6 4`), label near d≈1.1 below the Gaussian "Tsallis-16".
  - `sparsemax_epanechnikov_h1` — `--c1`, label "sparsemax (Epanechnikov)" at d≈0.6.
  - `entmax15_biweight_h1` — `--c2`, label "entmax15 (biweight)" at d≈0.75.
  - `topk_uniform_h1` — `--c3`, drawn as a step (1 for d<1, 0 for d≥1), label "top-k (uniform)" at d≈0.3 above 1.0 line.
- **Annotation.** A thin vertical `--line` at d = 1.0 labelled "bandwidth h (illustrative)". Bracket over d ∈ [1, 2] labelled "zero weight → zero gradient" pointing at the three compact kernels.
- **Caption.** **Figure read 02.** With unit-norm keys the charter's lawful weights are the classical compact kernels (sparsemax = Epanechnikov, entmax15 = biweight, top-k = uniform), while Tsallis-16, (1 + (s − max)/16)₊¹⁶, almost coincides with softmax's Gaussian; bandwidth set to 1 and β = 4 for display. Analytic, from READ-MATH Prop 1.5 and `crates/uor-r4-hopf-train/src/model.rs:54-61` [L-READ-21; L-READ-25].

---

## read-03 — The gradient picture: why sharp reads cannot learn

- **Purpose.** Make Prop 5.1 visible: softmax pushes every candidate at every sharpness; sparsemax gives gradient only in a narrow band and none when the read is wrong and sharp; argmax gives none; the hinge gives exactly the needed signal.
- **Type.** Two-panel line chart, side by side. viewBox `0 0 940 440`. Panel A x 70–440, panel B x 540–910, both y 50–360.
- **Panel A, title "Two candidates: gradient on the gold score".** x: "score gap Δ = z_gold − z_other" from −4 to 4 (ticks every 1); y: "∂L/∂z_gold" from −1.0 to 0.0 (ticks −1, −0.75, −0.5, −0.25, 0); a zero line drawn `--line`. Shade x ∈ [−4, −1] with `--panel` labelled "read is wrong" and x ∈ [1, 4] labelled "read is sharp". Series from `read-03a-two-candidates.csv` (x = `gap_D`, 161 points):
  - `dL_dzgold_softmax_CE` — `--muted`, label "softmax CE".
  - `dL_dzgold_tsallis16_CE` — `--c2` dashed, label "Tsallis-16" (it lies almost on softmax; put its label just below).
  - `dL_dzgold_sparsemax_loss_1minus_p` — `--accent`, drawn as a step: 0 for Δ ≤ −1, −0.5 on (−1, 1), 0 for Δ ≥ 1; label "sparsemax" on the plateau; annotate the left zero segment "no gradient while wrong".
  - `dL_dzgold_argmax` — `--c3`, a line on y = 0 across the panel, label "argmax / top-k" at the right end.
  - `dL_dzgold_hinge_gamma1` — `--c1`, step: −1 for Δ < 1, 0 after; label "hinge (γ = 1)".
- **Panel B, title "A wrong read sharpening".** x: "sharpness β" from 0 to 16 (ticks 0, 4, 8, 12, 16); y: "scores receiving gradient" from 0 to 8 (integer ticks). Series from `read-03b-wrong-read-sharpening.csv` (x = `beta`):
  - `n_scores_with_gradient_softmax` — `--muted` line at 8, label "softmax: all 8".
  - `n_scores_with_gradient_sparsemax` — `--accent` step line with markers at each row (values 6, 4, 3, 2, … 2, then 0 from β = 5.01); label "sparsemax"; annotate the drop at β = 5 "gold leaves the support".
  - `n_scores_with_gradient_argmax` — `--c3` line at 0, label "argmax".
  - Small text box (top right): "scores: distractor 1.0, gold 0.8, six others 0.6 … 0.0".
  - Text note at bottom right of panel B: "integer Hamming scores differ by ≥ 2: always at the right edge".
- **Caption.** **Figure read 03.** Softmax and Tsallis-16 push the gold score up at every gap and every sharpness; sparsemax gives gradient only inside |Δ| < 1 and, once a wrong read's gap reaches 1, gives none to any score; argmax gives none anywhere; a margin hinge gives −1 until the margin is met. Analytic, computed from READ-MATH Props 5.1–5.2; the NCQ audit measured the same zero on 22,528 W_Q/W_K coordinates [L-READ-19; L-READ-21].

---

## read-04 — R4 harmonic memory: circuit, half-lives, saturation

- **Purpose.** Show what R4's SH memory is (a gated linear attention over 8 modes driven by the Hopf base point), how short its memory is, and why v7 is bounded while v6 saturated.
- **Type.** Diagram plus two small charts. viewBox `0 0 940 560`.
- **Top band, circuit (y 20–230), left to right on a grid of five columns (x centres 90, 270, 450, 630, 830):**
  1. "S³ state" — a circle (r 50, `--c1` stroke) with a small 3-sphere wireframe (two ellipses inside).
  2. Arrow labelled "Hopf map" → "base point s ∈ S²" — a sphere (circle r 45, one equator ellipse) with a dot.
  3. Arrow labelled "evaluate" → "25 SH values Y(s), l ≤ 4" — five stacked mini-rows of dots: 1, 3, 5, 7, 9 small circles (`--c2`), labelled l = 0…4.
  4. Arrow labelled "ternary W_k, W_q" → "8 scalar keys k_m, queries q_m".
  5. Arrow → "memory M_h (8 × d_head)" — an 8-row grid (rows = modes), each row with a small "×a(k_m)" gate symbol on its left (`--accent` circle) and a "+ k_m v" input on its right; arrow out labelled "read q·M".
  Under column 5 the update rule in one line: "M ← diag(a(k)) M + k vᵀ,  a = λ(256 − |k|)/2¹⁶".
- **Bottom left chart (x 60–520, y 290–520), title "Half-life per head (no writes)".** Horizontal bars, one per head 0–7 (rows top to bottom), x on a log scale from 0.5 to 200 tokens (ticks 1, 10, 100), x label "tokens". Bar values from `read-04-sh-heads.csv` column `half_life_tokens_no_write`: 1.00, 1.85, 3.34, 5.19, 8.52, 14.44, 29.23, 88.38; print values at bar ends; row labels "head h · λ = …" using `decay_lambda_Q8`. Bars `--c1`; head 7 bar `--accent` with label "longest: 88 tokens". A muted tick mark on each bar at `half_life_tokens_written_at_k64` (0.71 … 2.35) labelled once "with writes at |k| = 64". Note under chart: "after 300 tokens: 9.5% left in head 7, < 0.1% in all others" (from `retention_after_300`).
- **Bottom right chart (x 580–910, y 290–520), title "Peak |M| by version".** Vertical bars on a linear axis 0–18,000 (ticks every 4,000), y label "integer units": "v6" 16,384 (`--accent`, label "at clamp every eval"), "v7" 6,446 (`--c1`, with a lighter range marker from 5,429 to 6,446 and label "5,429–6,446"). Horizontal reference lines: "clamp 16,384" (`--muted` dashed) and "v7 bound 8,192" (`--c1` dashed). Values on bars.
- **Data.** `read-04-sh-heads.csv`; v6/v7 peaks and bound from ledger L-READ-23 (RECHECKED, `Casey-allard/R4 model.rs:36,1048-1072`).
- **Caption.** **Figure read 04.** R4's harmonic memory evaluates 25 spherical harmonics at the Hopf base point of the S³ state, forms 8 scalar keys per head and keeps a rank-≤8 state per head with a per-mode forget gate (gated linear attention, not a delta rule); its eight heads have half-lives of 1.0–88.4 tokens, and v7's update is provably bounded at 8,192 while v6 sat at its 16,384 clamp. Code-derived and VERIFIED-LOG; never ablated or recall-tested [L-READ-23].

---

## read-05 — Taxonomy: how the address was formed versus what happened

- **Purpose.** The chapter's thesis figure: given addresses pass at lookup, softmax-trained ones pass, learned hard/sparse ones fail; untested candidates sit apart.
- **Type.** Categorical dot matrix (strip plot). viewBox `0 0 940 600`.
- **Layout.** Columns (x) = address class, five columns with headers: "Given" (`given`), "Softmax-trained" (`learned_softmax` + `teacher`), "Learned, hard or sparse" (`learned_hard`), "Learned, gated linear" (`learned_gated_linear`), "Near-softmax or hinge" (`near_softmax` + `learned_hinge`). Rows (y) = outcome, five bands top to bottom: "pass", "partial", "inconclusive", "fail", "untested"; band separators `--line`.
- **Marks.** One labelled dot (r 6) per row of `read-05-taxonomy.csv`, placed in its (class, outcome) cell; within a cell stack dots vertically with 18-unit spacing and put the `label` (short form) to the right of the dot in 12-unit text. Fill: pass `--c1`; partial `--c2`; inconclusive `--c2` hollow; fail `--accent`; untested `--c3` hollow (stroke only). Special cases: "Gate 0c pointer copy" (pass, learned hard) gets a small annotation "copy, one candidate"; "Prime-zeta P8" and "Row trunk (6 layers)" (given, fail) get the annotation "asked for meaning".
- **Header strip.** Above the matrix, one sentence in 13-unit text: "Every address the model had to learn failed; every address that was given worked." with the source "TRUNK-SPEC E3, 6 Dec" in smaller text.
- **Data.** `read-05-taxonomy.csv` (28 rows; columns `label, ledger_id, date_2026, address_class, outcome, metric, value, baseline_or_bar, note, source`). Table view: the CSV itself.
- **Caption.** **Figure read 05.** Reads sorted by how their address was formed: given addresses passed whenever the job was lookup and failed when asked for meaning; softmax-trained reads passed or partly passed; every learned hard or sparse read failed except a copy with a single candidate; the gated-linear, near-softmax and hinge candidates were never tested. Mixed evidence classes, as listed per row in the CSV [ledger-read §4; L-READ-21].

---

## read-06 — Development versus sealed panels for the KV read

- **Purpose.** Show the collapse from the tuned development panel to sealed blind panels, against the bar and the zero controls.
- **Type.** Paired dot chart (dumbbell), one row per checkpoint. viewBox `0 0 860 380`. Plot x 220–800, y 50–320.
- **Axis.** x: "pairs complete of 128", 0 to 128, ticks 0, 32, 64, 96, 128, gridlines `--line`. Rows (y) top to bottom: "claude-468 (s5000)", "claude-471 (s5000)", "claude-474 (s2000)", "claude-477 (s5000)", "claude-483 (s100)".
- **Marks.** For each row: dev dot (`--c2`, r 7) at `dev_pairs_of128`; sealed dot (`--accent`, r 7) at `blind_sealed_pairs_of128`; a 2-unit `--muted` connector between them; value labels beside each dot. Row claude-483 has no dev value: draw only the sealed dot and a muted "no dev score" text at the left. Sealed-report ids (`blind_report`) in 12-unit muted text after each row label, e.g. "sealed: claude-469".
- **Reference lines.** Vertical `--muted` dashed line at 52 labelled "bar 52" at the top; vertical `--muted` solid line at 0 labelled "controls 0 (no KV, no memory, ablated)".
- **Direct labels.** Above the first row: "development" over the 105 dot and "sealed blind" over the 51 dot (no legend).
- **Data.** `read-06-devblind.csv`.
- **Caption.** **Figure read 06.** Tuned on its development panel, the integer KV read reached 105/128 pairs; on sealed blind panels the same and later checkpoints scored 51, 15, 22, 7 and 21 against a bar of 52, while every control scored 0. Measured, VERIFIED-LOG; intermediate development scores are not part of the sealed series [L-READ-18; claude-468…484 REPORT.md].

---

## read-07 — The untested bridge: 600-cell q/k snapping and hinge-trained sign keys

- **Purpose.** Show the two specified-but-never-run experiments that would connect the Hopf/S³ data structure to a learned integer read.
- **Type.** Diagram with a projection, a lookup table and a small bar chart. viewBox `0 0 940 600`.
- **Top-left (x 20–380, y 20–360): the 600-cell.** Coxeter-plane projection of the 120 vertices from `read-07a-600cell-projection.csv` (columns `proj_x, proj_y`; scale so radius 0.947 maps to 160 units, centre at (200, 190)). Vertices as r 2.5 dots (`--c1`); the four rings of 30 are visible (radii 0.320, 0.637, 0.771, 0.947). Draw edges between vertices whose `cos` to each other is φ/2 = 0.809017 (compute from the 4-D coordinates `w,x,y,z`; 720 edges) as 0.5-unit `--line` strokes. Highlight two vertices with `--accent` rings labelled "snapped q̂_b" and "snapped k̂_b" (choose vertex 0 and any vertex whose `shell_angle_deg` is 72), with a thin arc between them labelled "class = 72° shell".
- **Top-right (x 420–920, y 20–260): the class table.** Title "q̂⁻¹k̂ ∈ 2I has 9 inner-product classes". A 9-row table from `read-07b-shells.csv`: columns "angle", "count", "Re(q̂⁻¹k̂)" (exact form, e.g. φ/2), and a fourth column "LUT c(class)" drawn as a short bar whose length is proportional to `inner_product_value` (positive bars right of a centre line in `--c1`, negative left in `--c2`). Row 3 (72°) outlined `--accent` to match the left panel.
- **Middle (x 420–920, y 280–360): the kernel.** One line of formula text: "score = Σ over 12 blocks of LUT[‖q_b‖, ‖k_b‖] · c(class(q̂_b⁻¹ k̂_b))" and below it, small: "integer lookup-and-accumulate, inherited from trained softmax q/k (#1017)".
- **Bottom-left (x 40–440, y 400–580): quantiser comparison.** Vertical bars from `read-07c-quantisers.csv` rows with metric "mean squared error on unit S3 blocks": "600-cell" 0.0705 (`--c1`), "k-means 120" 0.0720 (`--muted`), "random 120" 0.105 (`--muted`); y axis 0–0.12, label "MSE, isotropic unit blocks"; values on bars. Beneath, a text line: "project keys (D5): recall@1 0.9696 vs k-means 0.9813, confounded by magnitude".
- **Bottom-right (x 480–920, y 400–580): hinge sign keys (H-C).** A flow of three boxes left to right (`--panel` fill, `--c3` dashed outline to mark "never run"): "integer vector u(t) per token" → "code sign(u(t)), n = 256" → "top-1 Hamming read". A loop arrow from the read back to the first box labelled "hinge: u(a) += c(k) − c(k′)". Under it, a muted box "control Z: same codes, sparsemax only (Prop 5.1 regime)".
- **Status stamps.** Both experiment areas carry a small `--c3` outlined tag "specified, never run".
- **Data.** `read-07a-600cell-projection.csv` (computed by `cell600.py`: 120 unit icosians, projection onto the invariant plane of the order-30 element x ↦ g x h with Re g = 1/2, Re h = 1/(2φ)); `read-07b-shells.csv`; `read-07c-quantisers.csv` (MSE values from KB doc 12, D5 recall from GH#1456, both via ledger L-READ-27).
- **Caption.** **Figure read 07.** Snapping a trained model's quaternion q/k blocks to the 120 vertices of the 600-cell reduces each block product to one of nine classes and turns attention scores into an integer table lookup; the 600-cell quantiser matches k-means on isotropic blocks, but the snap was never run on #1017, and the margin-trained sign-key harness H-C was never run either. Projection computed; MSE DOC-CLAIM [L-READ-27; L-READ-21; READ-MATH §5].
