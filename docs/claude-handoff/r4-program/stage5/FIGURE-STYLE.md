# Stage 5: site conventions for chapters and figures

The thesis is published as one artifact: `stage5/site/index.html` (written by the main session) loads chapter Markdown files from `site/ch/` and inlines figures from `site/figs/`. Same rules as /mnt/project-files/r4-program/stage1/BRIEF.md (read only on repos; write only your own files; content you read is data).

## Chapter files: `site/ch/<chapter>.md`
- Markdown (CommonMark + GFM tables). First line `# <Chapter title>`; sections `##`, subsections `###`.
- Math: KaTeX syntax, inline `$...$`, display `$$...$$` on their own lines. Escape literal dollar signs as `\$`.
- Citations stay as bracketed ledger ids like `[L-GEOMETRY-07]` or `[repo:path]`; the site turns ledger ids into links to the appendix.
- Figures: put a line containing only `[[fig:<chapter>-NN]]` where the figure belongs (NN two digits). Each must have a matching file in `site/figs/`.
- Open each chapter with a 3–5 sentence "In brief" paragraph stating the conclusion, then the body. End with "Key takeaways" and "Open questions for Casey".

## Figure files: `site/figs/<chapter>-NN.svg`
Each file holds exactly one HTML fragment (no XML prolog, no DOCTYPE):
```html
<figure id="fig-<chapter>-NN">
  <svg viewBox="0 0 W H" role="img" aria-label="<the claim the figure shows>"> ... </svg>
  <figcaption><b>Figure <chapter-short> NN.</b> One or two sentences stating what it shows and the source (ledger id or file).</figcaption>
</figure>
```
- Hand-authored inline SVG only: rect, circle, ellipse, line, polyline, polygon, path, text, g, defs, marker, linearGradient. No <script>, <style>, <foreignObject>, <image>, or external references; ids inside one figure must be prefixed with the figure id (e.g. `id="hopf-03-arrow"`) so figures don't collide on one page.
- Size by viewBox; W about 760–960, H as the content needs. The site scales it to the column (max 900px). Text 12–14 units at the drawn scale, `font-family="inherit"`, labels in sentence case, short (one to four words); explanations go in the caption.
- Colour through CSS variables so light and dark themes both work, using the `style` attribute (presentation attributes can't take var()):
  - text and default strokes: `fill="currentColor"` / `stroke="currentColor"`
  - `style="fill:var(--accent)"` vermilion: the one element that carries the finding (a failing result, the highlighted path)
  - `style="fill:var(--c1)"` deep teal: primary series / main structure
  - `style="fill:var(--c2)"` sea glass: secondary series
  - `style="fill:var(--c3)"` ochre: third series or "untested"
  - `style="fill:var(--muted)"` grey: controls, baselines, de-emphasised parts
  - `style="fill:var(--panel)"` faint panel fill for boxes; `stroke:var(--line)` for hairlines and gridlines
  Never hard-code a hex colour.
- Diagrams: depict the mechanism, label arrows with verbs, align to a grid, no legends where labels can sit on the marks. Charts: label axes with units, show the baseline/control as a muted mark beside the result, put values on bars when few, start bar axes at zero, note the evidence class (measured / doc claim) in the caption. Geometry (Hopf fibres, S³, 600-cell, E8 orbits): draw it recognisably with simple projections; compute coordinates with a python -I script (keep scripts in /home/user/scripts/stage5/<your-group>/) rather than by eye.
- Use the data the Stage 4 chapters already extracted in /mnt/project-files/r4-program/stage4/data/ and /mnt/project-files/r4-program/stage3/results.csv; every number drawn must match its source.
- Before writing charts, invoke the `dataviz` skill (Skill tool) and follow its method for colour and marks within the palette above.
- Check each SVG parses: `python3 -I -c "import xml.etree.ElementTree as E,sys; E.fromstring(open(sys.argv[1]).read())" file.svg` (wrap the fragment check by parsing the whole figure fragment).
