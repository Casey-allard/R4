# Stage 0 repository manifest (13 Dec 2026)

Coverage checklist for the thesis audit. Every later stage closes against `repos.tsv` and `docs-index.tsv`. Numbers come from blobless full-history bare clones in `/home/user/src/full/<OWNER>__<REPO>.git` with HEAD worktrees in `/home/user/src/full/wt/<OWNER>__<REPO>` (made 13 Dec ~01:00 UTC), plus GitHub listings read through Firecrawl (repo search, issue search, the pulls page).

## Method and caveats

- Commit counts: `git rev-list --count HEAD` (default branch, all parents), also first-parent and all-refs counts in the TSV. Dates are author dates (`%as`). Commits per month in the TSV.
- Authors: distinct author names and distinct emails over all refs; `authors_bot_or_agent_names` counts names/emails matching bot, claude, codex, copilot, devin, cursor, github-actions (agent commits under a human name are not caught).
- File counts and bytes: `git ls-tree -r -l HEAD`. Vendored trees (node_modules, vendor, .venv*, site-packages, .lake, target, dist) are counted in `excluded_vendored_files` and left out of the docs index and of the Lean/Cargo/package counts.
- Lean: `.lean` files outside vendored dirs; `sorry`/`axiom`/`admit` are raw whole-word counts including comments and docstrings, so they over-count real holes. Stage 1 must re-grep per declaration.
- LFS: uor-r4 (and its copies) declares 31 LFS patterns under research/**, but no LFS pointer file exists at HEAD. Clones used GIT_LFS_SKIP_SMUDGE=1.
- Docs index rule: *.md, *.mdx, *.rst, *.adoc, *.org, *.tex (incl. *.lex.tex), *.pdf, *.ipynb anywhere; *.txt inside docs-like folders (docs, notes, papers, reports, research, specs, wiki, ...); JSON under reports/ (`report-json`); files named REPORT*/NOTES*/ROADMAP*/DECISION*/CHARTER*/ADR*/CHANGELOG*/HANDOFF*/STATUS*/PLAN*/FINDINGS*/SUMMARY* with no or json/yaml/html/txt extension (`result-json`, `html`, `special`). `first_commit_date` = earliest add along first-parent history of the default branch (rows from other branches: earliest add on any ref).
- Rows whose path looks like `branch:path` are doc files that exist only on a non-default branch (uor-r4 and R4-Laboratories/uor-r4).
- Issues: GitHub issue search counts (PRs excluded). PRs: Open/Closed counts on the repo's /pulls page. `?` = not obtained.

## Totals

- Repos in Casey's list: 32 (31 indexed, opentelemetry-operator metadata only). Lineage-adjacent repos added: 7 (see below). Rows in repos.tsv: 39.
- Commits on default branches, all indexed repos excl. otel: 40,017; excluding the three uor-r4 copies (whose default branches are subsets of UOR-Foundation/uor-r4): 28,726. opentelemetry-operator: 3453.
- Docs index: 37,234 files, 1.34 GB (272 MB of it PDF, 599 MB generated .lex.tex).
- By kind: md 20,275, txt 10,165, lex.tex 4,682, tex 780, result-json 659, pdf 477, report-json 96, mdx 35, special 26, adoc 22, html 15, rst 1, ipynb 1

## Summary table

| Repo | Group | Default@head | Commits | First–last | Branches/tags | Files | Docs | Lean (sorry/axiom/admit) | Cargo / package.json | CI | Issues o/c | PRs o/c |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Casey-allard/R4 | product | main@7252cc38 | 35 | 2026-12-08–2026-12-12 | 1/0 | 140 | 1 | 0 | 4 / 1 | 0 | 0/0 | 0/0 |
| UOR-Foundation/uor-r4 | product | main@55cbc3b2 | 4123 | 2026-06-09–2026-12-12 | 43/11 | 45157 | 13130 | 182 (14/54/8) | 687 / 3 | 15 | 38/607 | 4/523 |
| Casey-allard/lexlean-r4 | product | main@fee82f8a | 1162 | 2026-10-21–2026-12-02 | 9/4 | 7370 | 1358 | 64 (0/0/0) | 5 / 0 | 7 | 1/7 | 2/611 |
| R4-Laboratories/SpiralCore | related | main@eae2160e | 1186 | 2026-10-25–2026-11-25 | 358/2 | 27054 | 8887 | 0 | 40 / 0 | 25 | 18/2 | 1/316 |
| Casey-allard/shannon | related | main@5f7bb755 | 271 | 2026-11-27–2026-12-12 | 1/1 | 7113 | 1926 | 119 (313/5/8) | 0 / 0 | 0 | 0/0 | 0/3 |
| Casey-allard/prime-router | historical | main@c99589b2 | 22 | 2026-05-23–2026-05-28 | 1/1 | 18 | 3 | 0 | 0 / 0 | 1 | 0/0 | 0/1 |
| Casey-allard/AI-Research | historical | main@0e8a4f5a | 107 | 2026-03-06–2026-05-08 | 1/1 | 3630 | 1253 | 0 | 0 / 0 | 0 | 0/0 | 0/0 |
| Casey-allard/Prime-Analysis | historical | master@8a37b28e | 31 | 2026-07-02–2026-07-13 | 2/0 | 11559 | 3944 | 0 | 0 / 0 | 0 | 0/0 | 0/1 |
| UOR-Foundation/uor-matmul | framework | main@e2956358 | 196 | 2026-07-24–2026-12-11 | 32/1 | 712 | 23 | 0 | 12 / 0 | 5 | 4/3 | 0/2 |
| UOR-Foundation/uor-framework | framework | main@c513e31d | 205 | 2026-02-16–2026-12-11 | 19/51 | 804 | 101 | 28 (3/1/2) | 15 / 0 | 2 | 6/4 | 0/2 |
| UOR-Foundation/uor-addr | framework | main@4ce8ebb0 | 71 | 2026-05-12–2026-12-10 | 29/5 | 287 | 24 | 22 (0/1/0) | 4 / 1 | 3 | 6/4 | 2/11 |
| UOR-Foundation/UORust | framework | main@ce49d41f | 1539 | 2026-11-11–2026-12-09 | 133/5 | 5970 | 155 | 0 | 15 / 3 | 23 | 8/34 | 4/32 |
| UOR-Foundation/prismpm | framework | main@df429151 | 2489 | 2026-08-29–2026-12-11 | 632/45 | 15236 | 1454 | 60 (0/0/0) | 59 / 30 | 42 | 98/125 | 33/425 |
| UOR-Foundation/lexlean | framework | main@8d3ab0a5 | 2343 | 2026-08-15–2026-11-26 | 623/8 | 12044 | 1480 | 593 (1/43/2) | 343 / 338 | 8 | 115/146 | 46/221 |
| UOR-Foundation/prism-devrel | framework | main@dbd4e76d | 193 | 2026-11-11–2026-12-11 | 24/0 | 473 | 54 | 0 | 7 / 1 | 9 | 4/1 | 1/2 |
| afflom/containers | infra | main@b8593244 | 72 | 2026-12-08–2026-12-09 | 2/1 | 373 | 13 | 0 | 0 / 0 | 1 | 0/0 | 0/0 |
| afflom/VerdantUI | infra | main@b1bd7ff1 | 335 | 2026-11-24–2026-12-06 | 6/20 | 488 | 28 | 0 | 0 / 1 | 1 | 0/0 | 0/0 |
| afflom/verdant-engine | infra | main@8b0e70a7 | 290 | 2026-11-14–2026-11-29 | 67/32 | 2195 | 455 | 0 | 131 / 121 | 7 | 0/0 | 0/0 |
| afflom/stitch | infra | main@1607d53d | 61 | 2026-11-09–2026-11-14 | 12/0 | 347 | 80 | 0 | 1 / 1 | 5 | 0/0 | 2/4 |
| tinylabscom/mvm | infra | main@22a97f58 | 5730 | 2026-05-07–2026-12-08 | 213/1200 | 4662 | 397 | 0 | 41 / 4 | 39 | 71/1122 | 27/5128 |
| afflom/verdant-studio | infra | main@9feafc20 | 581 | 2026-11-23–2026-12-08 | 92/0 | 3002 | 612 | 0 | 4 / 4 | 4 | 0/0 | 5/572 |
| afflom/vTensor | infra | main@280a1a43 | 899 | 2026-07-28–2026-11-25 | 38/0 | 1206 | 162 | 0 | 39 / 35 | 7 | 0/0 | 2/2 |
| afflom/vRAM | infra | main@f3a121d0 | 53 | 2026-11-23–2026-11-24 | 3/0 | 772 | 106 | 5 (0/0/0) | 16 / 16 | 2 | 0/0 | 0/0 |
| open-telemetry/opentelemetry-operator | infra-metadata | main@316b75c4 | 3453 | 2019-08-28–2026-12-12 | 23/174 | 1851 | 0 | – | – / – | – | 250/1537 | 55/4202 |
| afflom/rule30 | research | main@cf8b9926 | 176 | 2026-10-27–2026-11-16 | 20/2 | 3435 | 196 | 331 (9/13/0) | 0 / 0 | 5 | 1/0 | 2/15 |
| Hologram-Technologies/Hologram | research | main@4a2a3656 | 2275 | 2026-11-20–2026-12-13 | 369/232 | 4030 | 702 | 1 (0/0/0) | 18 / 13 | 18 | 5/0 | 9/317 |
| UOR-Foundation/foundry | research | main@a2fb25db | 897 | 2026-09-10–2026-12-07 | 285/0 | 3814 | 314 | 9 (3/4/0) | 6 / 3 | 14 | 3/1 | 13/128 |
| UOR-Foundation/mnist | research | main@515f75f9 | 28 | 2026-10-13–2026-10-14 | 12/0 | 94 | 20 | 0 | 4 / 0 | 4 | 15/0 | 3/0 |
| UOR-Foundation/f1 | research | main@f0585362 | 1644 | 2026-06-06–2026-12-11 | 5/25 | 801 | 17 | 773 (753/62/1) | 0 / 0 | 1 | 3/2 | 0/2 |
| markrnd87-cmd/UOR-ASD-STE100 | research | main@4fb58e3b | 2 | 2026-12-11–2026-12-11 | 1/0 | 25 | 2 | 0 | 0 / 1 | 0 | 0/0 | 0/0 |
| MythologIQ-Labs-LLC/qortara-logic-plugin | research | main@dff5191e | 78 | 2026-11-10–2026-12-08 | 26/0 | 101 | 60 | 0 | 0 / 0 | 2 | 0/0 | 2/22 |
| helixprojectai-code/sigmatics | research | main@2a17c22c | 29 | 2025-10-21–2025-11-07 | 1/0 | 83 | 11 | 0 | 0 / 6 | 2 | 0/0 | 0/0 |
| R4-Laboratories/uor-r4 | lineage-adjacent | main@a291c687 | 3823 | 2026-06-09–2026-12-01 | 26/12 | 33317 | 18 | 173 (10/54/8) | 463 / 3 | 10 | 35/131 | 13/96 |
| R4-Laboratories/uor-r4-fork-20261128 | lineage-adjacent | main@67b224ff | 3734 | 2026-06-09–2026-11-28 | 3/0 | 30164 | 0 | 173 (10/54/8) | 334 / 3 | 9 | ?/? | 0/0 |
| Casey-allard/uor-r4 | lineage-adjacent | main@67b224ff | 3734 | 2026-06-09–2026-11-28 | 4/0 | 30164 | 0 | 173 (10/54/8) | 334 / 3 | 9 | ?/? | 0/0 |
| Casey-allard/uor-r4-wasm-chat | lineage-adjacent | main@5a103051 | 250 | 2026-08-30–2026-09-02 | 4/5 | 106 | 15 | 1 (0/0/0) | 2 / 2 | 2 | ?/? | 0/4 |
| Casey-allard/angular-routing | lineage-adjacent | main@f1e7834a | 7 | 2026-03-29–2026-05-09 | 1/1 | 15 | 7 | 0 | 0 / 0 | 0 | ?/? | 0/0 |
| afflom/WASM-GEMM-GNAF | lineage-adjacent | main@917306fd | 17 | 2026-08-11–2026-08-16 | 1/0 | 732 | 10 | 299 (2/57/11) | 2 / 0 | 3 | ?/? | 0/0 |
| Hologram-Technologies/hologram-compute | lineage-adjacent | main@ce754f7a | 1329 | 2026-03-05–2026-12-12 | 164/21 | 1291 | 216 | 2 (0/0/0) | 29 / 11 | 25 | 59/15 | 19/155 |

## Per-repo blocks

### Casey-allard/R4  (product)
R4 Prime Router: clean TypeScript/React+Vite studio repo with a uor-r4-native Rust dir; the latest R4 attempt (new agent type).  
https://github.com/Casey-allard/R4 · default `main` @ `7252cc3840` · 35 commits (35 on all refs) · 2026-12-08 to 2026-12-12 · authors 1 names / 1 emails (0 bot/agent-named)  
Commits/month: 2026-12:35  
Files 140 (17.7 MB at HEAD; bare clone 11.9 MB); top extensions .ts:75, .tsx:21, .rs:8, .sh:6, .toml:4, .json:3, .png:3, .bin:3, .ico:2, .js:2, .wasm:2, .py:2, .cu:2, .example:1, (none):1; vendored excluded 0; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 4 · package.json 1 · pyproject/setup.py 0 · CI workflows 0  
Branches 1 · tags 0  
Pages: none  
Issues open/closed 0/0 · PRs open/closed 0/0 · docs indexed 1 (0.0 MB)

Note: Default-branch only repo, 35 commits; README is the only doc. Shallow working copy in /home/user/src/r4.

### UOR-Foundation/uor-r4  (product)
Main research monorepo: 'Open research project exploring Geometric Intelligence and language models' (Rust workspace, studio web app, training/eval loop, docs/loop task evidence, archive).  
https://github.com/UOR-Foundation/uor-r4 · default `main` @ `55cbc3b24c` · 4123 commits (4901 on all refs) · 2026-06-09 to 2026-12-12 · authors 14 names / 14 emails (5 bot/agent-named)  
Commits/month: 2026-06:36 · 2026-07:368 · 2026-08:460 · 2026-09:442 · 2026-10:1675 · 2026-11:839 · 2026-12:303  
Files 45157 (1684.9 MB at HEAD; bare clone 309.4 MB); top extensions .md:11195, .json:10483, .rs:5470, .sh:2328, .txt:1945, .sha256:1835, .jq:1692, .ts:1402, .py:1116, .log:948, .toml:784, .tsx:690, .lock:611, .jsonl:553, .check:448; vendored excluded 2069; LFS yes(31 patterns)  
Lean 182 files (sorry 14, axiom 54, admit 8) · Cargo.toml 687 · package.json 3 · pyproject/setup.py 4 · CI workflows 15 (adopt-fork-pr.yml, branch-cleanup.yml, ci.yml, deploy.yml, discrete.yml, docs-site.yml, docs.yml, formal-lean.yml, formal-mathlib.yml, formal_verification.yml, gate.yml, harness.yml, release.yml, serving.yml, training-tests.yml)  
Branches 43 (e.g. archive, claude/bet3-q1-run, claude/bet4-step3-pair-read-179650557432595, claude/claude-519-ffn-bwd-counters, claude/context-rows-cpu, claude/context-rows-state-arm, claude/project-thread-5m7j4o, claude/project-thread-7w24go, claude/project-thread-dxfql4, claude/project-thread-rswyzx, docs/undefined) · tags 11 (latest: archive/deepseek-image-studio-canvas-862329b5, archive/lab-runner-4d0defa0, cuda-inverted-file-v0.1.0, d3-corpus-simple-wiki-20231101, evidence/codex-4344-registration-before-intake, otel-artifact-v0.)  
Pages: P https://uor-foundation.github.io/uor-r4/ · URLs in README/config: https://uor-foundation.github.io/uor-r4/, https://uor-foundation.github.io/uor-r4/studio/  
Issues open/closed 38/607 · PRs open/closed 4/523 · docs indexed 13130 (150.9 MB)

Note: Highest issue/PR number seen ~#4641 but issue search counts 645 issues and the PR list 527 PRs; numbering gap unexplained (check transfers/deletions). PR counts from a Firecrawl copy of the pulls page cached 12 Dec 23:24 UTC. 27 doc files exist only on non-default branches (rows prefixed branch: in docs-index).

### Casey-allard/lexlean-r4  (product)
Pure LexLean implementation of UOR-R4, modeled with PrismPM.  
https://github.com/Casey-allard/lexlean-r4 · default `main` @ `fee82f8a21` · 1162 commits (1174 on all refs) · 2026-10-21 to 2026-12-02 · authors 4 names / 5 emails (1 bot/agent-named)  
Commits/month: 2026-10:275 · 2026-11:879 · 2026-12:8  
Files 7370 (524.5 MB at HEAD; bare clone 266.4 MB); top extensions .json:2814, .gz:1908, .tex:785, .txt:338, .md:245, .rs:219, .toml:116, .bin:112, .feature:88, .mjs:85, .lock:77, .lean:64, .py:35, .stdout:14, .c:13; vendored excluded 0; LFS no  
Lean 64 files (sorry 0, axiom 0, admit 0) · Cargo.toml 5 · package.json 0 · pyproject/setup.py 0 · CI workflows 7 (automerge.yml, bootstrap.yml, deploy-watch.yml, engine.yml, pages.yml, prismpm.yml, template-update.yml)  
Branches 9 (e.g. dependabot/cargo/build-policy-869c947fd3, dependabot/github_actions/pinned-actions-ae13329134, feat/foundry-unified-studio, wasm-v13-foundry, weights-v12-360m, weights-v13-qwen3-0.6b, weights-v13-qwen3-0.6b-foundry, weights-v13-qwen3-1.7b) · tags 4 (latest: snapshot-2026-11-28, v0.12.0, v0.13.0, v0.14.0)  
Pages: P https://casey-allard.github.io/lexlean-r4/ · URLs in README/config: https://casey-allard.github.io/lexlean-r4/  
Issues open/closed 1/7 · PRs open/closed 2/611 · docs indexed 1358 (73.4 MB)

### R4-Laboratories/SpiralCore  (related)
SpiralCore networking, exact geometric transport and lossless object transfer research (Rust).  
https://github.com/R4-Laboratories/SpiralCore · default `main` @ `eae2160e5a` · 1186 commits (1475 on all refs) · 2026-10-25 to 2026-11-25 · authors 2 names / 2 emails (0 bot/agent-named)  
Commits/month: 2026-10:182 · 2026-11:1004  
Files 27054 (417.5 MB at HEAD; bare clone 181.1 MB); top extensions .json:8479, .txt:7564, .stderr:1863, .exit:1587, .jsonl:1236, .stdout:1201, .md:942, .sha256:937, .rs:560, .zip:514, .log:318, .utc:297, .sh:220, (none):186, .tsv:182; vendored excluded 0; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 40 · package.json 0 · pyproject/setup.py 0 · CI workflows 25 (mvm-106-hvf-control.yml, mvm-canonical-release-control.yml, mvm-mailbox-portable.yml, mvm-object-reader.yml, spiralcore-bounded-selection.yml, spiralcore-candidate-cpu.yml, spiralcore-combined-objects.yml, spiralcore-flowmux-timing.yml, spiralcore-flowmux.yml, spiralcore-gateway.yml, spiralcore-installed-mvm-helpers.yml, spiralcore-installed-owner.yml, spiralcore-installed-supervisor.yml, spiralcore-linux-mvm.yml, spiralcore-packet-selection.yml, spiralcore-persistent-session.yml, spiralcore-runtime-objects.yml, spiralcore-schema-selection.yml, spiralcore-schema-wan.yml, spiralcore-selector-setup.yml, spiralcore-shared-runtime.yml, spiralcore-unrelated-cpu.yml, spiralcore-wan.yml, spiralcore-warm-object.yml, spiralcore-warm-selection.yml)  
Branches 358 (e.g. codex/5328-5377-reconciliation, codex/active-window-native-195, codex/addressed-native-custody, codex/addressed-private-trace, codex/addressed-sdk-name-clock, codex/admitted-cast-endpoint-components, codex/admitted-cast-source, codex/ari-durable-guest-bindings, codex/ari-host-journal-accept, codex/a) · tags 2 (latest: evidence-2026-11-02, snapshot-2026-11-28)  
Pages: none (README points to spiralcore.netlify.app) · URLs in README/config: https://spiralcore.netlify.app/  
Issues open/closed 18/2 · PRs open/closed 1/316 · docs indexed 8887 (67.0 MB)

Note: docs/network/evidence holds ~8,500 run-evidence files (txt/json/md); 358 branches.

### Casey-allard/shannon  (related)
Lean formalization of a proof for the Shannon 7-cycle problem.  
https://github.com/Casey-allard/shannon · default `main` @ `5f7bb755a7` · 271 commits (271 on all refs) · 2026-11-27 to 2026-12-12 · authors 3 names / 3 emails (0 bot/agent-named)  
Commits/month: 2026-11:28 · 2026-12:243  
Files 7113 (730.4 MB at HEAD; bare clone 180.0 MB); top extensions .py:2222, .json:1861, .md:1237, .txt:682, .log:279, .cpp:178, .gens:143, .reps:125, .lean:119, .qgraph:76, .p:52, .cu:43, .bin:26, .npz:16, (none):11; vendored excluded 0; LFS no  
Lean 119 files (sorry 313, axiom 5, admit 8) · Cargo.toml 0 · package.json 0 · pyproject/setup.py 0 · CI workflows 0  
Branches 1 · tags 1 (latest: snapshot-2026-11-28)  
Pages: P https://casey-allard.github.io/shannon/  
Issues open/closed 0/0 · PRs open/closed 0/3 · docs indexed 1926 (155.1 MB)

### Casey-allard/prime-router  (historical)
Applied Geometric Intelligence (AGI): early prime-router papers and Python code (May 2026).  
https://github.com/Casey-allard/prime-router · default `main` @ `c99589b2ef` · 22 commits (22 on all refs) · 2026-05-23 to 2026-05-28 · authors 3 names / 3 emails (0 bot/agent-named)  
Commits/month: 2026-05:22  
Files 18 (4.4 MB at HEAD; bare clone 1.8 MB); top extensions .py:8, (none):2, .md:2, .txt:2, .yml:1, .pdf:1, .html:1, .json:1; vendored excluded 0; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 0 · package.json 0 · pyproject/setup.py 0 · CI workflows 1 (ci.yml)  
Branches 1 · tags 1 (latest: snapshot-2026-11-28)  
Pages: none  
Issues open/closed 0/0 · PRs open/closed 0/1 · docs indexed 3 (0.8 MB)

### Casey-allard/AI-Research  (historical)
Root research workspace (Mar-May 2026): ai-router research, preprints, MUDBench.  
https://github.com/Casey-allard/AI-Research · default `main` @ `0e8a4f5a29` · 107 commits (107 on all refs) · 2026-03-06 to 2026-05-08 · authors 1 names / 1 emails (0 bot/agent-named)  
Commits/month: 2026-03:77 · 2026-04:29 · 2026-05:1  
Files 3630 (370.4 MB at HEAD; bare clone 169.3 MB); top extensions .md:1037, .json:689, .py:669, .csv:388, .pyc:274, .png:178, .tex:123, (none):105, .pdf:93, .npz:17, .txt:14, .bib:14, .sh:8, .jpg:4, .yaml:3; vendored excluded 0; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 0 · package.json 0 · pyproject/setup.py 1 · CI workflows 0  
Branches 1 · tags 1 (latest: snapshot-2026-11-28)  
Pages: none  
Issues open/closed 0/0 · PRs open/closed 0/0 · docs indexed 1253 (98.8 MB)

Note: 731 docs (MUDBench/ etc.) entered through a merge commit; first-commit dates taken along first-parent history.

### Casey-allard/Prime-Analysis  (historical)
Prime Phase / Chebyshev psi spectral program; geometric prime router simulations; formal-math Lean; r4-prime-router-wasm.  
https://github.com/Casey-allard/Prime-Analysis · default `master` @ `8a37b28e5f` · 31 commits (31 on all refs) · 2026-07-02 to 2026-07-13 · authors 3 names / 3 emails (1 bot/agent-named)  
Commits/month: 2026-07:31  
Files 11559 (502.8 MB at HEAD; bare clone 317.1 MB); top extensions .py:5846, .md:3304, .rs:873, .jpg:761, .pdf:364, .tex:363, .png:20, .docx:17, .html:6, (none):3, .csv:2; vendored excluded 3308; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 0 · package.json 0 · pyproject/setup.py 3 · CI workflows 0  
Branches 2 (e.g. copilot/fix-failing-github-actions-job) · tags 0  
Pages: P (no homepage set) · URLs in README/config: https://casey-allard.github.io/Prime-Analysis/simulations/geometric_prime_router_webapp.html, https://casey-allard.github.io/Prime-Analysis/simulations/prime_r4_dissertation_simulator.html, https://casey-allard.github.io/Prime-Analysis/simulations/r4_prime_geometry_transmutation_flow.html, https://casey-allard.github.io/Prime-Analysis/simulations/r4_prime_router_visualizer.html, https://casey-allard.github.io/Prime-Analysis/simulations/research_report_the_unity_framework.html, https://casey-allard.github.io/Prime-Analysis/simulations/riemann_hypothesis_3d_explorer.html, https://casey-allard.github.io/uor-r4/  
Issues open/closed 0/0 · PRs open/closed 0/1 · docs indexed 3944 (149.2 MB)

Note: Contains two committed Python venvs (.venv-paper1, 3,242 files) and a .lake dir; excluded from docs counts.

### UOR-Foundation/uor-matmul  (framework)
Rust matmul library separating coded operands from exact accumulation.  
https://github.com/UOR-Foundation/uor-matmul · default `main` @ `e295635885` · 196 commits (215 on all refs) · 2026-07-24 to 2026-12-11 · authors 4 names / 5 emails (1 bot/agent-named)  
Commits/month: 2026-07:133 · 2026-08:55 · 2026-11:6 · 2026-12:2  
Files 712 (15.3 MB at HEAD; bare clone 7.7 MB); top extensions (none):359, .rs:119, .json:80, .bin:77, .toml:25, .md:21, .feature:11, .yml:5, .py:3, .lock:2, .png:2, .html:2, .webp:1, .pdf:1, .log:1; vendored excluded 0; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 12 · package.json 0 · pyproject/setup.py 0 · CI workflows 5 (ci.yml, fuzz.yml, miri.yml, release.yml, scaling.yml)  
Branches 32 (e.g. agent/benchmark-report-pdf, agent/commit-benchmark-report, agent/consolidate-github-actions, agent/float-scaling-report, agent/pinned-toolchain-tests, agent/portable-benchmark-reports, agent/pure-uor-float-fractal, breakeven-rows, chore/39-repository-standards, codex/release-auto, cortex-m-executor,) · tags 1 (latest: v0.1.0)  
Pages: none  
Issues open/closed 4/3 · PRs open/closed 0/2 · docs indexed 23 (1.3 MB)

### UOR-Foundation/uor-framework  (framework)
Formalization of the UOR Framework as the uor.foundation model (Rust + Lean).  
https://github.com/UOR-Foundation/uor-framework · default `main` @ `c513e31de4` · 205 commits (242 on all refs) · 2026-02-16 to 2026-12-11 · authors 3 names / 3 emails (1 bot/agent-named)  
Commits/month: 2026-02:15 · 2026-03:43 · 2026-04:64 · 2026-05:67 · 2026-11:14 · 2026-12:2  
Files 804 (17.1 MB at HEAD; bare clone 5.5 MB); top extensions .rs:635, .md:101, .lean:28, .toml:19, (none):5, .json:3, .yml:2, .png:2, .cff:1, .lock:1, .svg:1, .webp:1, .ttl:1, .snapshot:1, .nostd:1; vendored excluded 0; LFS no  
Lean 28 files (sorry 3, axiom 1, admit 2) · Cargo.toml 15 · package.json 0 · pyproject/setup.py 0 · CI workflows 2 (ci.yml, release.yml)  
Branches 19 (e.g. chore/10-repository-standards, chore/rebase-codeowners-20261122, ci/maintainers-doc-classification-20261124, ci/stable-verdict-governance-20261124, docs/12-generator-backed-readme-uplift, docs/19-neutral-governance-alignment, docs/29-readme-architect, docs/link-maintainer-evidence-20261124, docs/mai) · tags 51 (latest: v5.1.0, v5.1.1, v5.2.0, v5.2.1, v5.5.0, v5.6.0, v6.0.0, v6.3.0, v6.3.1, v7.0.0)  
Pages: P http://uor-foundation.github.io/uor-framework/  
Issues open/closed 6/4 · PRs open/closed 0/2 · docs indexed 101 (0.6 MB)

### UOR-Foundation/uor-addr  (framework)
Reference implementation of UOR-ADDR: chain-agnostic canonical content addressing.  
https://github.com/UOR-Foundation/uor-addr · default `main` @ `4ce8ebb0c1` · 71 commits (122 on all refs) · 2026-05-12 to 2026-12-10 · authors 9 names / 9 emails (3 bot/agent-named)  
Commits/month: 2026-05:44 · 2026-06:5 · 2026-10:2 · 2026-11:18 · 2026-12:2  
Files 287 (9.8 MB at HEAD; bare clone 3.8 MB); top extensions .rs:178, .md:24, .lean:22, .py:11, .kappa-label:9, (none):8, .toml:7, .txt:4, .json:3, .yml:3, .gguf:3, .onnx:3, .safetensors:3, .png:2, .mjs:2; vendored excluded 0; LFS no  
Lean 22 files (sorry 0, axiom 1, admit 0) · Cargo.toml 4 · package.json 1 · pyproject/setup.py 2 · CI workflows 3 (ci.yml, docs.yml, release.yml)  
Branches 29 (e.g. chore/23-repository-standards, chore/bump-webpki-advisories, ci/github-actions, copilot/onnx-empty-name-tiebreak, docs-salted-address-reports, docs/19-neutral-governance-alignment, docs/codeowners-main-security-recheck-20261123, docs/maintainers-evidence-20261123, docs/maintainers-evidence-20261124,) · tags 5 (latest: v0.1.0, v0.1.1, v0.2.0, v0.3.0, v0.4.0)  
Pages: P https://uor-foundation.github.io/uor-addr/  
Issues open/closed 6/4 · PRs open/closed 2/11 · docs indexed 24 (0.2 MB)

### UOR-Foundation/UORust  (framework)
Rust to Prism: lift Rust into a source-linked Prism model.  
https://github.com/UOR-Foundation/UORust · default `main` @ `ce49d41ff6` · 1539 commits (2050 on all refs) · 2026-11-11 to 2026-12-09 · authors 9 names / 10 emails (3 bot/agent-named)  
Commits/month: 2026-11:889 · 2026-12:650  
Files 5970 (129.5 MB at HEAD; bare clone 46.2 MB); top extensions .toml:5019, .rs:351, .mjs:136, .md:90, .py:72, .tex:64, .sh:37, .json:33, .yml:24, (none):23, .lock:18, .jpg:18, .css:14, .mir:14, .txt:8; vendored excluded 116; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 15 · package.json 3 · pyproject/setup.py 0 · CI workflows 23 (bootstrap.yml, build.yml, certified.yml, core.yml, crates.yml, gated.yml, generate.yml, install.yml, model-export.yml, package-smoke.yml, pages.yml, prismpm.yml, release-bump.yml, release-formula.yml, release-tag.yml, release.yml, sdk-patch.yml, std.yml, template-update.yml, translator-pin.yml, try-codespace.yml, try-page.yml, upstream.yml)  
Branches 133 (e.g. automation/template-contract-update, c9/pr-translator-ratchet, ccr-63283a4c-dkaqrh, ci-guard/28-candidate, ci-guard/28-closure, ci/windows-native-85, claude/project-thread-hboh76, claude/project-thread-q9lqlj, claude/serene-johnson-vm7vym, codex/verdant-frontier-ratchet, dependabot/cargo/build-polic) · tags 5 (latest: v0.1.0, v0.1.1, v0.2.0, v0.3.0, v0.4.0)  
Pages: P https://uor-foundation.github.io/UORust/  
Issues open/closed 8/34 · PRs open/closed 4/32 · docs indexed 155 (8.1 MB)

### UOR-Foundation/prismpm  (framework)
PrismPM: build, run and ship self-verifying applications (LexLean/Prism toolchain and standards).  
https://github.com/UOR-Foundation/prismpm · default `main` @ `df42915163` · 2489 commits (4105 on all refs) · 2026-08-29 to 2026-12-11 · authors 14 names / 16 emails (3 bot/agent-named)  
Commits/month: 2026-08:8 · 2026-09:390 · 2026-10:1074 · 2026-11:1004 · 2026-12:13  
Files 15236 (335.4 MB at HEAD; bare clone 72.8 MB); top extensions .java:4897, .toml:2964, .json:1518, .mjs:1198, .md:781, .tex:686, .rs:593, .go:465, .svg:454, (none):303, .js:247, .yml:130, .lock:113, .html:103, .sh:76; vendored excluded 1702; LFS no  
Lean 60 files (sorry 0, axiom 0, admit 0) · Cargo.toml 59 · package.json 30 · pyproject/setup.py 0 · CI workflows 42 (agent-skill.yml, bootstrap.yml, browser-environment.yml, browser-input-interop.yml, browser-input-qualification.yml, browser-standalone.yml, conformance-gate.yml, conventional-commits.yml, dev-e2e.yml, docs-generate.yml, factory.yml, feature-intake.yml, feature-shipped.yml, golden-refresh.yml, ide-audit-pages.yml, ide-kernels-model.yml, init-e2e.yml, lean-prover.yml, lexlean-sync.yml, m0-lexlean-reconcile.yml, native-golden.yml, npm-conformance.yml, npm-prism-code.yml, npm-spec.yml, npm-testing.yml, npm-verify.yml, oci-interop.yml, osv-input-qualification.yml, portable-interop.yml, prism-delegation.yml, release-cut.yml, release-please.yml, release-qualify.yml, release-repro-diagnostic.yml, release.yml, reproducibility.yml, rule-app-model.yml, rule-judge-model.yml, rust-oracle-tools.yml, sdk-candidate.yml, sdk-registry-qualification.yml, sdk.yml)  
Branches 632 (e.g. adr/016-holo-canonical-bytes, backport/request-hooks-on-706fb746, build/foundry-codec-compiler, build/merged-native-compiler, build/shared-byte-compiler, build/shared-byte-native-records, build/typed-byte-stdlib, chore/668-repository-standards, chore/lexlean-matmul-sdk-osv-2026-10-16, chore/osv-inpu) · tags 45 (latest: prism-code-v0.9.1, prism-code-v0.9.2, prism-code-v0.9.3, prism-code-v0.9.4, prism-code-v0.9.5, sdk-oci-354038b14c26913b475c8a2cf0294051cb4fd632-42967825486-1, sdk-oci-b48ee2ffa4d2097685054dc350b57aa20)  
Pages: P https://uor.foundation/PrismPM  
Issues open/closed 98/125 · PRs open/closed 33/425 · docs indexed 1454 (46.8 MB)

Note: Vendored vendor/ and an OpenID conformance suite under standards/oracles (third-party).

### UOR-Foundation/lexlean  (framework)
LexLean: a formally verified compiler (language specs, bootstrap, examples incl. uor-atlas).  
https://github.com/UOR-Foundation/lexlean · default `main` @ `8d3ab0a55a` · 2343 commits (4672 on all refs) · 2026-08-15 to 2026-11-26 · authors 20 names / 22 emails (5 bot/agent-named)  
Commits/month: 2026-08:172 · 2026-09:26 · 2026-10:1494 · 2026-11:651  
Files 12044 (565.2 MB at HEAD; bare clone 113.7 MB); top extensions .json:5437, .toml:2785, .tex:1416, .rs:881, .lean:593, (none):388, .lock:339, .md:54, .txt:43, .feature:33, .bin:24, .error:20, .sh:9, .yml:8, .py:5; vendored excluded 0; LFS no  
Lean 593 files (sorry 1, axiom 43, admit 2) · Cargo.toml 343 · package.json 338 · pyproject/setup.py 0 · CI workflows 8 (ci.yml, crate.yml, cut.yml, forward.yml, regenerate.yml, release.yml, reproducibility.yml, tag.yml)  
Branches 623 (e.g. archive/603-pr-628-1de925f0, archive/603-pr-632-fa33cb95, archive/603-research-evidence-20261129, backup/c-core-code-gated, backup/c-core-gated, backup/c-core-on-core-phase1, backup/c-core-on-fast-path, backup/c-core-phase1a, backup/c-core-pr, backup/c-core-slice1, backup/c-core-slice1-24dd28fb, bac) · tags 8 (latest: v0.1.0, v0.4.0, v0.4.1, v0.4.3, v0.4.4, v0.4.5, v0.4.6, wasm-snapshot-9ba600d)  
Pages: none  
Issues open/closed 115/146 · PRs open/closed 46/221 · docs indexed 1480 (326.3 MB)

### UOR-Foundation/prism-devrel  (framework)
Prism developer-relations material and examples.  
https://github.com/UOR-Foundation/prism-devrel · default `main` @ `dbd4e76d13` · 193 commits (226 on all refs) · 2026-11-11 to 2026-12-11 · authors 6 names / 6 emails (3 bot/agent-named)  
Commits/month: 2026-11:190 · 2026-12:3  
Files 473 (12.9 MB at HEAD; bare clone 6.2 MB); top extensions .toml:157, .mjs:69, .json:51, .tex:37, .rs:29, .md:19, .jpg:18, .css:13, (none):11, .yml:10, .lock:10, .sh:8, .woff2:8, .png:7, .py:6; vendored excluded 25; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 7 · package.json 1 · pyproject/setup.py 0 · CI workflows 9 (bootstrap.yml, build.yml, generate.yml, pages.yml, prismpm.yml, template-update.yml, try-codespace.yml, try-page.yml, upstream.yml)  
Branches 24 (e.g. automation/template-contract-update, claude/chain-length, claude/constructive-judge, claude/deep-tables, claude/product-ui, claude/project-thread-2kup8a, claude/project-thread-3qbcxu, claude/project-thread-54i4ck, claude/project-thread-d27980, claude/project-thread-dpa8hq, claude/project-thread-fc77) · tags 0  
Pages: P https://uor-foundation.github.io/prism-devrel/ · URLs in README/config: https://afflom.github.io/prism-devrel/, https://afflom.github.io/prism-devrel/case-studies/, https://afflom.github.io/prism-devrel/examples/, https://afflom.github.io/prism-devrel/llms.txt, https://afflom.github.io/prism-devrel/start/, https://afflom.github.io/prism-devrel/start/explanation/, https://afflom.github.io/prism-devrel/start/reference/, https://afflom.github.io/prism-devrel/start/source/  
Issues open/closed 4/1 · PRs open/closed 1/2 · docs indexed 54 (2.3 MB)

### afflom/containers  (infra)
UOR Containers (spec site).  
https://github.com/afflom/containers · default `main` @ `b859324443` · 72 commits (73 on all refs) · 2026-12-08 to 2026-12-09 · authors 1 names / 1 emails (0 bot/agent-named)  
Commits/month: 2026-12:72  
Files 373 (78.3 MB at HEAD; bare clone 54.8 MB); top extensions (none):179, .mjs:69, .puml:31, .json:26, .md:13, .html:11, .js:9, .py:8, .cjs:6, .c:4, .h:4, .txt:3, .sql:2, .yml:1, .elf:1; vendored excluded 27; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 0 · package.json 0 · pyproject/setup.py 0 · CI workflows 1 (attest-namespace-proposal.yml)  
Branches 2 (e.g. prism/f037f49e2aef0c646a437fc16836442b684b1d29c3c25b8f74f837ca2c308a3e) · tags 1 (latest: v0.1.0)  
Pages: P https://afflom.github.io/containers/  
Issues open/closed 0/0 · PRs open/closed 0/0 · docs indexed 13 (0.3 MB)

### afflom/VerdantUI  (infra)
Verdant UI (exp01.01).  
https://github.com/afflom/VerdantUI · default `main` @ `b1bd7ff148` · 335 commits (340 on all refs) · 2026-11-24 to 2026-12-06 · authors 6 names / 5 emails (3 bot/agent-named)  
Commits/month: 2026-11:293 · 2026-12:42  
Files 488 (44.5 MB at HEAD; bare clone 31.4 MB); top extensions .ts:233, .js:44, .json:35, .stch:32, .mjs:29, .toml:28, .tsx:22, .tex:19, .md:9, (none):8, .html:6, .css:4, .lock:3, .feature:3, .svg:2; vendored excluded 3; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 0 · package.json 1 · pyproject/setup.py 0 · CI workflows 1 (track.yml)  
Branches 6 (e.g. automation/track-upstream-202611271226, automation/track-upstream-202611271821, automation/track-upstream-202611280037, automation/track-upstream-202611280627, automation/track-upstream-202611281223) · tags 20 (latest: v0.15.2, v0.15.3, v0.2.0, v0.3.0, v0.4.0, v0.5.0, v0.6.0, v0.7.0, v0.8.0, v0.9.0)  
Pages: P https://afflom.github.io/VerdantUI/  
Issues open/closed 0/0 · PRs open/closed 0/0 · docs indexed 28 (0.2 MB)

### afflom/verdant-engine  (infra)
Standalone 3D browser/WebAssembly game engine modeled and verified with Prism; generated tensor-execution artifacts.  
https://github.com/afflom/verdant-engine · default `main` @ `8b0e70a799` · 290 commits (331 on all refs) · 2026-11-14 to 2026-11-29 · authors 5 names / 5 emails (3 bot/agent-named)  
Commits/month: 2026-11:290  
Files 2195 (227.4 MB at HEAD; bare clone 43.6 MB); top extensions .rs:494, .json:444, .tex:432, .mjs:326, .toml:236, .hex:61, .md:27, .html:21, .jpg:18, (none):16, .css:14, .lock:12, .uorc:12, .bin:10, .yml:8; vendored excluded 362; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 131 · package.json 121 · pyproject/setup.py 0 · CI workflows 7 (bootstrap.yml, pages.yml, release-stitch.yml, release-tag.yml, template-update.yml, try-codespace.yml, try-page.yml)  
Branches 67 (e.g. claude/project-thread-2ykr0f, dependabot/cargo/build-policy-8df69446f4, dependabot/github_actions/pinned-actions-321546ba53, engine/shape-boundaries, feat/delta-rule-projection, feat/eight-lane-importance-encoding, feat/error-function-binary32, feat/exponential-increment-binary32, feat/grouped-parit) · tags 32 (latest: v2.21.6, v2.21.7, v2.22.0, v2.22.1, v2.22.2, v2.22.3, v2.22.4, v2.3.0, v2.4.0, v2.5.0)  
Pages: P  
Issues open/closed 0/0 · PRs open/closed 0/0 · docs indexed 455 (56.2 MB)

### afflom/stitch  (infra)
Fork: routing-layer persistence fabric (DNS/BGP/WebRTC memory hierarchy).  
https://github.com/afflom/stitch · default `main` @ `1607d53dfc` · 61 commits (65 on all refs) · 2026-11-09 to 2026-11-14 · authors 4 names / 4 emails (1 bot/agent-named)  
Commits/month: 2026-11:61  
Files 347 (17.1 MB at HEAD; bare clone 11.6 MB); top extensions .js:69, .toml:66, .tex:39, .json:36, .md:34, .mjs:21, (none):16, .txt:14, .log:10, .sh:6, .yml:5, .lock:4, .bin:3, .svg:2, .html:2; vendored excluded 32; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 1 · package.json 1 · pyproject/setup.py 0 · CI workflows 5 (guest-browser-qualification.yml, guest-candidate.yml, prism.yml, ratchet.yml, source-authoring.yml)  
Branches 12 (e.g. claude/project-thread-54i4ck, claude/project-thread-i4vn2z, claude/project-thread-nkgrlb, diagnostic/465-native-fixture-writer, diagnostic/stitch-candidate-browser, diagnostic/stitch-guest-evidence, feat/complete-stitch-prism, feat/prism-stitch-model, source/guest-linux6.18.7-313a6b545290, staging/s) · tags 0  
Pages: none (fork) · URLs in README/config: https://syntra-labs.github.io/stitch/  
Issues open/closed 0/0 · PRs open/closed 2/4 · docs indexed 80 (0.9 MB)

### tinylabscom/mvm  (infra)
Third-party: manage secure microVMs.  
https://github.com/tinylabscom/mvm · default `main` @ `22a97f5861` · 5730 commits (7034 on all refs) · 2026-05-07 to 2026-12-08 · authors 9 names / 6 emails (4 bot/agent-named)  
Commits/month: 2026-05:949 · 2026-06:1194 · 2026-07:544 · 2026-08:719 · 2026-09:544 · 2026-10:766 · 2026-11:843 · 2026-12:171  
Files 4662 (69.4 MB at HEAD; bare clone 39.9 MB); top extensions .rs:2844, .md:368, (none):353, .py:171, .json:155, .feature:120, .toml:108, .sh:98, .ts:64, .yml:53, .nix:51, .mjs:38, .tsx:35, .svg:26, .mdx:25; vendored excluded 0; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 41 · package.json 4 · pyproject/setup.py 2 · CI workflows 39 (bdd.yml, cache-warm.yml, ci-main.yml, ci.yml, claim-witness-freshness.yml, composable-python-layer-smoke.yml, coverage.yml, distro-packages.yml, e2e-docs-evidence.yml, e2e-docs.yml, fips-watch.yml, guest-bins.yml, homebrew-smoke.yml, installer-compat.yml, kernel-cve-watch.yml, merge-queue-watch.yml, mission-node-image.yml, pack-signing-smoke.yml, prepared-cold-m1-diagnostic.yml, publish-crates.yml, publish-npm.yml, publish-pypi.yml, publish-sdk.yml, release-prepublish-parity.yml, release-smoke.yml, release.yml, revocations.yml, sdk-macos-hostlib.yml, sdk-registry-smoke.yml, security-lane-watch.yml, security.yml, sign-instructions.yml, source-host-helpers.yml, supply-chain.yml, update-homebrew-tap.yml, update-image-pin.yml, website.yml, workers.yml, workspace-shard.yml)  
Branches 213 (e.g. agent/hvf-stop-timing, bench/hvf-m1-warm, blog/auto-2026-11-17-cve-2026-125926-mcp-gateway-registry, blog/auto-2026-11-18-cve-2026-127214-flowise, blog/auto-2026-11-19-cve-2026-40217-litellm, blog/auto-2026-11-20-cve-2026-40217-litellm, blog/auto-2026-11-21-agent-framework-pypi-pth-stealer, blog/aut) · tags 1200 (latest: v0.4.1, v0.5.0, v0.6.0, v0.7.0, v0.7.1, v0.8.0, v0.9.0, v0.9.1, v0.9.2, v1-final)  
Pages: unknown · URLs in README/config: CNAME:runmvm.com  
Issues open/closed 71/1122 · PRs open/closed 27/5128 · docs indexed 397 (5.3 MB)

Note: Third-party microVM manager (fork exists under Casey-allard and R4-Laboratories); 1,200 tags.

### afflom/verdant-studio  (infra)
Verdant Studio: video-game lifecycle management model built only in Prism.  
https://github.com/afflom/verdant-studio · default `main` @ `9feafc209c` · 581 commits (665 on all refs) · 2026-11-23 to 2026-12-08 · authors 4 names / 5 emails (2 bot/agent-named)  
Commits/month: 2026-11:576 · 2026-12:5  
Files 3002 (255.2 MB at HEAD; bare clone 50.8 MB); top extensions .json:2085, .tex:572, .jsonl:63, .feature:44, .md:33, .toml:26, (none):25, .txt:22, .html:19, .rs:13, .idl:12, .lock:9, .xml:9, .mjs:9, .yml:6; vendored excluded 0; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 4 · package.json 4 · pyproject/setup.py 0 · CI workflows 4 (operate.yml, pages.yml, refresh.yml, track.yml)  
Branches 92 (e.g. agent-identity, claude/project-thread-2ykr0f, claude/project-thread-eps03c, claude/project-thread-i3v6yg, fix-gate, seal, seed, studio/45260342385, studio/45267085913, studio/45273476785, studio/45282786690, studio/45284829647, studio/45294271777, studio/45300157419, studio/45310891115, …(+76)) · tags 0  
Pages: P  
Issues open/closed 0/0 · PRs open/closed 5/572 · docs indexed 612 (95.9 MB)

### afflom/vTensor  (infra)
Prism-modeled GGML device backend whose only compute substrate is Verdant Tensor.  
https://github.com/afflom/vTensor · default `main` @ `280a1a43a8` · 899 commits (908 on all refs) · 2026-07-28 to 2026-11-25 · authors 8 names / 11 emails (2 bot/agent-named)  
Commits/month: 2026-07:1 · 2026-09:15 · 2026-10:25 · 2026-11:858  
Files 1206 (193.1 MB at HEAD; bare clone 43.0 MB); top extensions .json:548, .tex:148, .toml:91, .gz:86, .rs:84, .mjs:46, .lock:44, .feature:36, .tsv:29, .jpg:18, .md:16, (none):11, .yml:8, .css:7, .woff2:5; vendored excluded 34; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 39 · package.json 35 · pyproject/setup.py 0 · CI workflows 7 (bootstrap.yml, build.yml, pages.yml, prismpm.yml, template-update.yml, try-codespace.yml, try-page.yml)  
Branches 38 (e.g. codex/vtensor-implementation, dependabot/cargo/build-policy-e3bd3a8ddd, dependabot/github_actions/pinned-actions-321546ba53, vtensor/affine-byte-oracle, vtensor/attention, vtensor/attention-softcap, vtensor/bf16-attention, vtensor/bf16-row-back, vtensor/bitpacked-row-products, vtensor/clamped-swiglu) · tags 0  
Pages: P  
Issues open/closed 0/0 · PRs open/closed 2/2 · docs indexed 162 (61.9 MB)

### afflom/vRAM  (infra)
vRAM product/model (Prism facets, executable model).  
https://github.com/afflom/vRAM · default `main` @ `f3a121d091` · 53 commits (53 on all refs) · 2026-11-23 to 2026-11-24 · authors 2 names / 2 emails (0 bot/agent-named)  
Commits/month: 2026-11:53  
Files 772 (16.0 MB at HEAD; bare clone 4.8 MB); top extensions .json:182, (none):133, .crate:109, .tex:85, .toml:62, .rs:39, .py:36, .c:29, .md:21, .lock:12, .mjs:10, .h:8, .txt:7, .lean:5, .svg:5; vendored excluded 0; LFS no  
Lean 5 files (sorry 0, axiom 0, admit 0) · Cargo.toml 16 · package.json 16 · pyproject/setup.py 0 · CI workflows 2 (check.yml, device.yml)  
Branches 3 (e.g. perf/concurrent-guest-053, perf/prepared-fit-054) · tags 0  
Pages: P · URLs in README/config: https://afflom.github.io/vRAM/, https://afflom.github.io/vRAM/downloads/SHA256SUMS, https://afflom.github.io/vRAM/downloads/completion-affinity.json, https://afflom.github.io/vRAM/downloads/kernel-fill.json, https://afflom.github.io/vRAM/downloads/mixed-file-range.json, https://afflom.github.io/vRAM/downloads/swap-latency.json, https://afflom.github.io/vRAM/downloads/swap-path.json, https://afflom.github.io/vRAM/downloads/vram-host_0.6.9_amd64.deb, https://afflom.github.io/vRAM/downloads/vram-kernel-dkms_0.1.5_amd64.deb, https://afflom.github.io/vRAM/facets.html, https://afflom.github.io/vRAM/runtime/#facet-heading  
Issues open/closed 0/0 · PRs open/closed 0/0 · docs indexed 106 (1.5 MB)

### open-telemetry/opentelemetry-operator  (infra-metadata)
Third-party Kubernetes operator for OpenTelemetry (metadata only).  
https://github.com/open-telemetry/opentelemetry-operator · default `main` @ `316b75c4a0` · 3453 commits (3487 on all refs) · 2019-08-28 to 2026-12-12 · authors 326 names / 351 emails (8 bot/agent-named)  
Commits/month: 2019-08:4 · 2019-09:15 · 2019-10:5 · 2019-12:18 · 2020-02:1 · 2020-03:2 · 2020-04:3 · 2020-06:4 · 2020-08:9 · 2020-09:14 · 2020-10:24 · 2020-11:12 · 2020-12:21 · 2021-01:17 · 2021-02:12 · 2021-03:12 · 2021-04:12 · 2021-05:26 · 2021-06:17 · 2021-07:13 · 2021-08:24 · 2021-09:12 · 2021-10:23 · 2021-11:62 · 2021-12:24 · 2022-01:12 · 2022-02:40 · 2022-03:30 · 2022-04:32 · 2022-05:16 · 2022-06:19 · 2022-07:18 · 2022-08:22 · 2022-09:22 · 2022-10:48 · 2022-11:31 · 2022-12:17 · 2023-01:24 · 2023-02:54 · 2023-03:38 · 2023-04:29 · 2023-05:37 · 2023-06:37 · 2023-07:30 · 2023-08:50 · 2023-09:62 · 2023-10:62 · 2023-11:62 · 2023-12:36 · 2024-01:66 · 2024-02:49 · 2024-03:52 · 2024-04:64 · 2024-05:49 · 2024-06:42 · 2024-07:47 · 2024-08:38 · 2024-09:37 · 2024-10:57 · 2024-11:39 · 2024-12:39 · 2025-01:47 · 2025-02:46 · 2025-03:55 · 2025-04:61 · 2025-05:55 · 2025-06:70 · 2025-07:51 · 2025-08:48 · 2025-09:41 · 2025-10:46 · 2025-11:39 · 2025-12:37 · 2026-01:54 · 2026-02:81 · 2026-03:111 · 2026-04:63 · 2026-05:99 · 2026-06:90 · 2026-07:98 · 2026-08:126 · 2026-09:97 · 2026-10:123 · 2026-11:98 · 2026-12:24  
Files at HEAD 1851; branches 23, tags 174; issues open/closed 250/1537; PRs open/closed 55/4202

Note: Metadata only (tree:0 clone, no checkout) as instructed; third-party upstream.

### afflom/rule30  (research)
LexLean and Lean 4 formalization of Wolfram Rule 30 (Prize Problem 1).  
https://github.com/afflom/rule30 · default `main` @ `cf8b9926c9` · 176 commits (187 on all refs) · 2026-10-27 to 2026-11-16 · authors 3 names / 4 emails (0 bot/agent-named)  
Commits/month: 2026-10:117 · 2026-11:59  
Files 3435 (41.2 MB at HEAD; bare clone 8.9 MB); top extensions .toml:2700, .lean:331, .tex:169, .json:67, .py:65, (none):26, .md:17, .js:9, .pdf:9, .sh:8, .yml:6, .tmpl:6, .lock:5, .olean:5, .feature:4; vendored excluded 0; LFS no  
Lean 331 files (sorry 9, axiom 13, admit 0) · Cargo.toml 0 · package.json 0 · pyproject/setup.py 0 · CI workflows 5 (download-check.yml, engine.yml, main-ci.yml, release.yml, view.yml)  
Branches 20 (e.g. codex/autonomous-research, codex/autonomous-workflows, codex/deterministic-environment-intake, codex/draft-environment-memory-fixed-kernel, codex/environment-plan, codex/environment-research, codex/factory-production-profile, codex/lexlean-research-controller-28ccc3c, codex/native-autonomy, codex/ow) · tags 2 (latest: native-cli-v0.1.0, v0.1)  
Pages: P https://afflom.github.io/rule30/ · URLs in README/config: https://afflom.github.io/rule30/  
Issues open/closed 1/0 · PRs open/closed 2/15 · docs indexed 196 (11.8 MB)

### Hologram-Technologies/Hologram  (research)
Holospace: serverless browser container with embedded IDE for Prism apps.  
https://github.com/Hologram-Technologies/Hologram · default `main` @ `4a2a365697` · 2275 commits (3177 on all refs) · 2026-11-20 to 2026-12-13 · authors 3 names / 3 emails (2 bot/agent-named)  
Commits/month: 2026-11:362 · 2026-12:1913  
Files 4030 (161.1 MB at HEAD; bare clone 58.4 MB); top extensions .mjs:1050, .json:795, .toml:505, .tex:341, .md:318, .png:240, (none):171, .js:86, .html:66, .rs:49, .lock:42, .ts:35, .holo:33, .py:29, .css:26; vendored excluded 124; LFS no  
Lean 1 files (sorry 0, axiom 0, admit 0) · Cargo.toml 18 · package.json 13 · pyproject/setup.py 0 · CI workflows 18 (debian.yml, derive.yml, desktop-bench.yml, desktop-tauri.yml, hub-hosts.yml, hub-model.yml, kappa-storage-rules.yml, mcp-core.yml, mcp-server.yml, messenger-carried.yml, mobile.yml, pages.yml, projections.yml, r4-kernel-lift.yml, shell-pin.yml, shell-test.yml, ubuntu-storj.yml, ubuntu.yml)  
Branches 369 (e.g. agent/lexlean-only, brand/favicon-title, bridge/machine-tools, ci/android-emulator-probe, ci/derive-retry, ci/k-addressed, ci/kappa-scoped-skips, ci/kernel-kappa-cache, ci/pages-sign-retry, ci/phone-testlab, ci/plan-once, ci/release-gate-unbundled, ci/retry-fix, ci/retry-held-fallback, ci/retry-test) · tags 232 (latest: shell/library-ca3ca9fb63e34c5c06a9fe8ed89cac07f9a50332, shell/library-cd0d3308b7919e4762effe016cb7a8d7ff4f3858, shell/library-ce9986be5c97725edd215fa7b0681a617887aa40, shell/library-d92bc5908c872ea249)  
Pages: P https://gethologram.ai · URLs in README/config: https://hologram-technologies.github.io/holospace/  
Issues open/closed 5/0 · PRs open/closed 9/317 · docs indexed 702 (17.4 MB)

### UOR-Foundation/foundry  (research)
Foundry: self-verifying AI applications, edge to cloud (studio, try/).  
https://github.com/UOR-Foundation/foundry · default `main` @ `a2fb25db4d` · 897 commits (1111 on all refs) · 2026-09-10 to 2026-12-07 · authors 8 names / 9 emails (3 bot/agent-named)  
Commits/month: 2026-09:43 · 2026-11:848 · 2026-12:6  
Files 3814 (57.3 MB at HEAD; bare clone 22.8 MB); top extensions .ts:1248, .tsx:602, .mjs:444, .toml:324, .json:301, .tex:173, .md:157, .rs:112, .feature:92, (none):48, .sh:32, .py:28, .js:27, .txt:24, .woff2:23; vendored excluded 2031; LFS no  
Lean 9 files (sorry 3, axiom 4, admit 0) · Cargo.toml 6 · package.json 3 · pyproject/setup.py 0 · CI workflows 14 (bootstrap.yml, build.yml, forge-perf.yml, in-tab-proof.yml, kernel-pin.yml, pages.yml, prism-page.yml, prismpm.yml, studio.yml, telemetry.yml, template-update.yml, try-codespace.yml, try-page.yml, upstream.yml)  
Branches 285 (e.g. account-footer, app-covers, app-notation, approval-dialogs, automation/release-ownership, automation/template-contract-update, brand-kit-current, build-composer-enclosed, build-dark-default, chore/prism-code-0-9-2, ci-streamline, ci/foundry-browser-qualification-20261112, claude/app-lean-4-32-2, cla) · tags 0  
Pages: P https://uor-foundation.github.io/foundry/ · URLs in README/config: https://uor-foundation.github.io/foundry/, https://uor-foundation.github.io/foundry/app/, https://uor-foundation.github.io/foundry/holo.html  
Issues open/closed 3/1 · PRs open/closed 13/128 · docs indexed 314 (4.5 MB)

### UOR-Foundation/mnist  (research)
ONNX Model Zoo int8 MNIST as one LexLean model (content-addressed parameters).  
https://github.com/UOR-Foundation/mnist · default `main` @ `515f75f9f0` · 28 commits (44 on all refs) · 2026-10-13 to 2026-10-14 · authors 5 names / 5 emails (2 bot/agent-named)  
Commits/month: 2026-10:28  
Files 94 (24.9 MB at HEAD; bare clone 2.6 MB); top extensions .toml:16, .rs:13, .json:11, .tex:11, .bin:10, .md:9, .yml:5, (none):5, .mjs:3, .lean:3, .lock:2, .txt:2, .gz:2, .sh:1, .feature:1; vendored excluded 13; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 4 · package.json 0 · pyproject/setup.py 0 · CI workflows 4 (bootstrap.yml, model.yml, prismpm.yml, template-update.yml)  
Branches 12 (e.g. chore/22-repository-standards, chore/deps-build-policy, dependabot/cargo/build-policy-60af5808ed, dependabot/github_actions/pinned-actions-1eac261b84, docs/benchmark-plan, docs/maintainers-evidence-20261124, docs/portfolio-readme-architect, docs/readme-architect-uplift-20261121, feat/model-facts-sta) · tags 0  
Pages: none  
Issues open/closed 15/0 · PRs open/closed 3/0 · docs indexed 20 (1.6 MB)

### UOR-Foundation/f1  (research)
Lean 4 research base: the F1 square Spec Z x_F1 Spec Z (Hodge-index positivity = RH; RH open).  
https://github.com/UOR-Foundation/f1 · default `main` @ `f05853629d` · 1644 commits (1648 on all refs) · 2026-06-06 to 2026-12-11 · authors 2 names / 2 emails (0 bot/agent-named)  
Commits/month: 2026-06:1093 · 2026-07:289 · 2026-08:258 · 2026-11:2 · 2026-12:2  
Files 801 (14.5 MB at HEAD; bare clone 7.8 MB); top extensions .lean:773, .md:17, (none):3, .json:2, .png:2, .yml:1, .cff:1, .webp:1, .sh:1; vendored excluded 0; LFS no  
Lean 773 files (sorry 753, axiom 62, admit 1) · Cargo.toml 0 · package.json 0 · pyproject/setup.py 0 · CI workflows 1 (ci.yml)  
Branches 5 (e.g. docs/10-readme-architect, docs/19-neutral-governance-alignment, docs/governance-maintainers-evidence-20261124, docs/readme-architect-uplift-20261121) · tags 25 (latest: v0.2.0, v0.20.0, v0.21.0, v0.3.0, v0.4.0, v0.5.0, v0.6.0, v0.7.0, v0.8.0, v0.9.0)  
Pages: none  
Issues open/closed 3/2 · PRs open/closed 0/2 · docs indexed 17 (0.9 MB)

### markrnd87-cmd/UOR-ASD-STE100  (research)
UOR ASD-STE100 auditor: controlled-language governance and prose verification.  
https://github.com/markrnd87-cmd/UOR-ASD-STE100 · default `main` @ `4fb58e3b15` · 2 commits (2 on all refs) · 2026-12-11 to 2026-12-11 · authors 1 names / 1 emails (0 bot/agent-named)  
Commits/month: 2026-12:2  
Files 25 (0.2 MB at HEAD; bare clone 0.1 MB); top extensions .tsx:9, .ts:7, .json:3, .example:1, (none):1, .md:1, .html:1, .css:1, .ipynb:1; vendored excluded 0; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 0 · package.json 1 · pyproject/setup.py 0 · CI workflows 0  
Branches 1 · tags 0  
Pages: unknown  
Issues open/closed 0/0 · PRs open/closed 0/0 · docs indexed 2 (0.0 MB)

### MythologIQ-Labs-LLC/qortara-logic-plugin  (research)
Qortara Logic: govern AI-assisted software development from plan to verified results.  
https://github.com/MythologIQ-Labs-LLC/qortara-logic-plugin · default `main` @ `dff5191ea3` · 78 commits (118 on all refs) · 2026-11-10 to 2026-12-08 · authors 2 names / 2 emails (1 bot/agent-named)  
Commits/month: 2026-11:19 · 2026-12:59  
Files 101 (0.9 MB at HEAD; bare clone 0.5 MB); top extensions .md:60, .mjs:26, .json:7, .yml:2, (none):2, .jsonl:2, .png:2; vendored excluded 0; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 0 · package.json 0 · pyproject/setup.py 0 · CI workflows 2 (antigravity-plugin.yml, public-skill-kit.yml)  
Branches 26 (e.g. docs/antigravity-live-tool-count, docs/customer-installation-readme-20261119, docs/direct-mcp-install-no-marketplace-20261119, docs/live-tool-count, docs/security-policy-multi-host-amendment, feat/512-adaptive-agent-routing, feat/512-claude-native, feat/512-delivery-objectives, feat/512-release-qual) · tags 0  
Pages: unknown  
Issues open/closed 0/0 · PRs open/closed 2/22 · docs indexed 60 (0.2 MB)

### helixprojectai-code/sigmatics  (research)
Sigmatics: TypeScript reference implementation of the Atlas Sigil Algebra (7 generators, 96 classes).  
https://github.com/helixprojectai-code/sigmatics · default `main` @ `2a17c22c72` · 29 commits (29 on all refs) · 2025-10-21 to 2025-11-07 · authors 3 names / 3 emails (2 bot/agent-named)  
Commits/month: 2025-10:12 · 2025-11:17  
Files 83 (1.1 MB at HEAD; bare clone 0.4 MB); top extensions .ts:35, .json:17, .md:11, .svg:5, (none):4, .js:3, .yml:2, .tsx:2, .cjs:1, .html:1, .png:1, .csv:1; vendored excluded 0; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 0 · package.json 6 · pyproject/setup.py 0 · CI workflows 2 (deploy-pages.yml, publish-npm.yml)  
Branches 1 · tags 0  
Pages: unknown  
Issues open/closed 0/0 · PRs open/closed 0/0 · docs indexed 11 (0.1 MB)

### R4-Laboratories/uor-r4  (lineage-adjacent)
R4-Laboratories copy of uor-r4 (created 28 Nov) with 713 branch-only commits and its own issues/PRs.  
https://github.com/R4-Laboratories/uor-r4 · default `main` @ `a291c68736` · 3823 commits (5044 on all refs) · 2026-06-09 to 2026-12-01 · authors 12 names / 11 emails (4 bot/agent-named)  
Commits/month: 2026-06:36 · 2026-07:368 · 2026-08:460 · 2026-09:442 · 2026-10:1675 · 2026-11:838 · 2026-12:4  
Files 33317 (1300.4 MB at HEAD; bare clone 261.0 MB); top extensions .md:9764, .json:7948, .rs:4713, .ts:1402, .txt:1211, .sh:1164, .py:956, .tsx:690, .log:641, .sha256:641, .toml:557, .jq:522, .mjs:413, .lock:383, (none):312; vendored excluded 2069; LFS yes(31 patterns)  
Lean 173 files (sorry 10, axiom 54, admit 8) · Cargo.toml 463 · package.json 3 · pyproject/setup.py 4 · CI workflows 10 (branch-cleanup.yml, ci.yml, deploy.yml, discrete.yml, docs-site.yml, docs.yml, formal_verification.yml, gate.yml, harness.yml, release.yml)  
Branches 26 (e.g. archive, chatgpt/d85-joint-capacity, claude/468-wording-balance, codex/4410-recurrent-fact-credit, codex/4421-joint-native-fit, codex/filemap-existing-dirs, codex/long-opening-admission, codex/orderfree-client-state-21, codex/read-binding-hinge, docs/maintainers-evidence-20261124, docs/readme-origin) · tags 12 (latest: archive/lab-runner-4d0defa0, cuda-inverted-file-v0.1.0, d3-corpus-simple-wiki-20231101, evidence/codex-4344-registration-before-intake, otel-artifact-v0.1.0, pre-renorm-2026-10-19, snapshot-2026-11-28)  
Pages: P https://r4-laboratories.github.io/uor-r4/ · URLs in README/config: https://casey-allard.github.io/lexlean-r4/, https://r4-laboratories.github.io/uor-r4/, https://r4-laboratories.github.io/uor-r4/studio/  
Issues open/closed 35/131 · PRs open/closed 13/96 · docs indexed 18 (0.1 MB)

Note: Separate (non-fork) copy created 28 Nov; default branch is a strict subset of UOR uor-r4 (head a291c68, 1 Dec); 713 commits on its 26 branches are not in UOR uor-r4 (ncq/*, codex/*, chatgpt/*, claude/* work 25 Nov-1 Dec); own issues (166) and PRs (109). docs-index lists only the 18 doc files absent from UOR uor-r4.

### R4-Laboratories/uor-r4-fork-20261128  (lineage-adjacent)
Fork snapshot of uor-r4, 28 Nov.  
https://github.com/R4-Laboratories/uor-r4-fork-20261128 · default `main` @ `67b224ffe5` · 3734 commits (3755 on all refs) · 2026-06-09 to 2026-11-28 · authors 10 names / 9 emails (4 bot/agent-named)  
Commits/month: 2026-06:36 · 2026-07:368 · 2026-08:460 · 2026-09:442 · 2026-10:1675 · 2026-11:753  
Files 30164 (1255.1 MB at HEAD; bare clone 251.0 MB); top extensions .md:9136, .json:6951, .rs:4320, .ts:1402, .txt:1149, .py:956, .sh:844, .tsx:690, .log:577, .sha256:519, .toml:426, .mjs:406, .jq:377, (none):304, .lock:255; vendored excluded 2069; LFS yes(31 patterns)  
Lean 173 files (sorry 10, axiom 54, admit 8) · Cargo.toml 334 · package.json 3 · pyproject/setup.py 4 · CI workflows 9 (branch-cleanup.yml, ci.yml, deploy.yml, docs-site.yml, docs.yml, formal_verification.yml, gate.yml, harness.yml, release.yml)  
Branches 3 (e.g. gh-pages, gh-pages-preview) · tags 0  
Pages: P https://r4-laboratories.github.io/uor-r4-fork-20261128/ · URLs in README/config: https://casey-allard.github.io/lexlean-r4/, https://uor-foundation.github.io/uor-r4/, https://uor-foundation.github.io/uor-r4/studio/  
Issues open/closed ?/? · PRs open/closed 0/0 · docs indexed 0 (0.0 MB)

Note: Fork snapshot of uor-r4 at 67b224f (28 Nov); only unique commits are 7 gh-pages builds; docs not indexed (duplicate of UOR uor-r4).

### Casey-allard/uor-r4  (lineage-adjacent)
Casey's fork of uor-r4, snapshot 28 Nov.  
https://github.com/Casey-allard/uor-r4 · default `main` @ `67b224ffe5` · 3734 commits (3762 on all refs) · 2026-06-09 to 2026-11-28 · authors 10 names / 9 emails (4 bot/agent-named)  
Commits/month: 2026-06:36 · 2026-07:368 · 2026-08:460 · 2026-09:442 · 2026-10:1675 · 2026-11:753  
Files 30164 (1255.1 MB at HEAD; bare clone 251.0 MB); top extensions .md:9136, .json:6951, .rs:4320, .ts:1402, .txt:1149, .py:956, .sh:844, .tsx:690, .log:577, .sha256:519, .toml:426, .mjs:406, .jq:377, (none):304, .lock:255; vendored excluded 2069; LFS yes(31 patterns)  
Lean 173 files (sorry 10, axiom 54, admit 8) · Cargo.toml 334 · package.json 3 · pyproject/setup.py 4 · CI workflows 9 (branch-cleanup.yml, ci.yml, deploy.yml, docs-site.yml, docs.yml, formal_verification.yml, gate.yml, harness.yml, release.yml)  
Branches 4 (e.g. copilot/codebase-explanation, gh-pages, gh-pages-preview) · tags 0  
Pages: P (homepage points to uor-foundation.github.io/uor-r4/) · URLs in README/config: https://casey-allard.github.io/lexlean-r4/, https://uor-foundation.github.io/uor-r4/, https://uor-foundation.github.io/uor-r4/studio/  
Issues open/closed ?/? · PRs open/closed 0/0 · docs indexed 0 (0.0 MB)

Note: Fork snapshot of uor-r4 at 67b224f (28 Nov); only unique commits are 14 gh-pages builds; docs not indexed (duplicate of UOR uor-r4).

### Casey-allard/uor-r4-wasm-chat  (lineage-adjacent)
Aug-Sep 2026 in-browser 'sovereign AI studio' (WebGPU, geometric cognitive core): an earlier browser-studio attempt.  
https://github.com/Casey-allard/uor-r4-wasm-chat · default `main` @ `5a10305126` · 250 commits (259 on all refs) · 2026-08-30 to 2026-09-02 · authors 3 names / 3 emails (2 bot/agent-named)  
Commits/month: 2026-08:172 · 2026-09:78  
Files 106 (14.6 MB at HEAD; bare clone 10.9 MB); top extensions .rs:24, .png:14, .md:10, .json:8, .py:7, (none):6, .txt:6, .js:5, .pdf:4, .yml:2, .lock:2, .toml:2, .jpg:2, .ts:2, .html:1; vendored excluded 0; LFS no  
Lean 1 files (sorry 0, axiom 0, admit 0) · Cargo.toml 2 · package.json 2 · pyproject/setup.py 0 · CI workflows 2 (deploy.yml, package_and_cache_models.yml)  
Branches 4 (e.g. copilot/fix-github-actions-job-build-test-wasm-module, copilot/fix-uor-terminal-dashboard-syntax-errors, copilot/fix-wasm-module-build-test-job) · tags 5 (latest: v1.0.0, v2.0.0, v3.0.0, v3.1.0, v3.3.7)  
Pages: P https://casey-allard.github.io/uor-r4-wasm-chat/ · URLs in README/config: https://casey-allard.github.io/uor-r4-wasm-chat/, https://casey-allard.github.io/uor-r4-wasm-chat/](https://casey-allard.github.io/uor-r4-wasm-chat/, https://rustwasm.github.io/wasm-pack/installer/  
Issues open/closed ?/? · PRs open/closed 0/4 · docs indexed 15 (0.3 MB)

### Casey-allard/angular-routing  (lineage-adjacent)
Research into angular-manifold routing (TeX; README cites 5 papers via ORCID), Mar-May 2026.  
https://github.com/Casey-allard/angular-routing · default `main` @ `f1e7834aaa` · 7 commits (7 on all refs) · 2026-03-29 to 2026-05-09 · authors 1 names / 1 emails (0 bot/agent-named)  
Commits/month: 2026-03:4 · 2026-04:2 · 2026-05:1  
Files 15 (0.7 MB at HEAD; bare clone 0.5 MB); top extensions .pdf:4, (none):3, .py:3, .md:2, .zip:1, .tex:1, .bib:1; vendored excluded 0; LFS no  
Lean 0 files (sorry 0, axiom 0, admit 0) · Cargo.toml 0 · package.json 0 · pyproject/setup.py 0 · CI workflows 0  
Branches 1 · tags 1 (latest: snapshot-2026-11-28)  
Pages: none  
Issues open/closed ?/? · PRs open/closed 0/0 · docs indexed 7 (0.5 MB)

### afflom/WASM-GEMM-GNAF  (lineage-adjacent)
Lean 4 mechanization of a global-optimality theorem for a WebAssembly GEMM binary (UOR-GNAF); uor-r4 has projects/wasm-gemm-gnaf.  
https://github.com/afflom/WASM-GEMM-GNAF · default `main` @ `917306fd2b` · 17 commits (17 on all refs) · 2026-08-11 to 2026-08-16 · authors 1 names / 2 emails (0 bot/agent-named)  
Commits/month: 2026-08:17  
Files 732 (23.3 MB at HEAD; bare clone 3.3 MB); top extensions .lean:299, .wast:258, .py:39, .rst:36, .spectec:35, .rs:23, .md:12, .json:11, (none):11, .yml:3, .toml:2, .sha256:2, .lock:1; vendored excluded 376; LFS no  
Lean 299 files (sorry 2, axiom 57, admit 11) · Cargo.toml 2 · package.json 0 · pyproject/setup.py 0 · CI workflows 3 (mutation.yml, reproducible.yml, verify.yml)  
Branches 1 · tags 0  
Pages: none  
Issues open/closed ?/? · PRs open/closed 0/0 · docs indexed 10 (0.9 MB)

### Hologram-Technologies/hologram-compute  (lineage-adjacent)
O(1) neural-network inference via precomputed lookup tables and KV-dispatch, built on UOR (LUT inference; relevant to nanoquantization).  
https://github.com/Hologram-Technologies/hologram-compute · default `main` @ `ce754f7af3` · 1329 commits (2066 on all refs) · 2026-03-05 to 2026-12-12 · authors 6 names / 9 emails (1 bot/agent-named)  
Commits/month: 2026-03:213 · 2026-04:149 · 2026-05:103 · 2026-06:21 · 2026-07:319 · 2026-08:3 · 2026-09:13 · 2026-11:84 · 2026-12:424  
Files 1291 (19.1 MB at HEAD; bare clone 9.6 MB); top extensions .rs:491, .md:171, .sh:100, .py:64, .feature:63, .txt:56, .toml:51, .mjs:50, .json:42, (none):26, .yml:25, .adoc:21, .svg:14, .js:13, .ts:12; vendored excluded 8; LFS no  
Lean 2 files (sorry 0, axiom 0, admit 0) · Cargo.toml 29 · package.json 11 · pyproject/setup.py 2 · CI workflows 25 (api-gate.yml, benchmarks.yml, ci.yml, deploy-site.yml, gpu3d-off.yml, hv-gpu.yml, kernel-census.yml, kernel-lift.yml, kernel-modelled.yml, kernel-oracle-arm64.yml, kernel-oracle.yml, kernel-part.yml, kernel-smallest.yml, kernel-unit.yml, kernel-units.yml, kernel-wasm.yml, publish-crates.yml, publish-npm.yml, publish-pypi.yml, publish.yml, release.yml, semver-gate.yml, slack-notify.yml, version-bump.yml, x64-browser-speed.yml)  
Branches 164 (e.g. arm64/kernel-oracle, blake3-hazmat, chore/npm-bundled-native, chore/npm-scope-tryhologram, chore/npm-scope-uor-foundation, chore/pypi-native-wheels, chore/pypi-oidc, chore/repo-name-hologram-compute, chore/sprint-ledger-triage, ci/perf-regression-gate, ci/quality-gates, ci/rz-gate-crate-names, claud) · tags 21 (latest: v0.6.0, v0.6.1, v0.7.0, v0.7.1, v0.7.2, v0.8.0, v0.8.1, v0.8.2, v0.9.0, working-v0.3.0)  
Pages: P https://hologram-technologies.github.io/hologram-compute/ · URLs in README/config: https://uor-foundation.github.io  
Issues open/closed 59/15 · PRs open/closed 19/155 · docs indexed 216 (3.3 MB)
## UOR-Foundation/uor-r4 docs by top-level folder

| Folder | Files | MB | Kinds | Earliest add |
|---|---|---|---|---|
| docs | 8615 | 101.9 | md 6830, txt 1589, result-json 186, special 9, report-json 1 | 2026-07-18 |
| archive | 4296 | 46.5 | md 4191, report-json 56, result-json 39, txt 7, pdf 2, html 1 | 2026-10-09 |
| projects | 67 | 1.2 | md 60, special 7 | 2026-10-20 |
| [non-default branches] | 37 | 0.3 | md 23, txt 7, lex.tex 4, html 3 | 2026-10-20 |
| crates | 25 | 0.2 | md 25 | 2026-07-22 |
| web | 24 | 0.3 | lex.tex 16, md 7, special 1 | 2026-10-20 |
| .kimi-code | 14 | 0.0 | md 14 | 2026-09-23 |
| third_party | 14 | 0.0 | md 14 | 2026-08-20 |
| (root files) | 13 | 0.2 | md 13 | 2026-06-10 |
| bake-off | 7 | 0.0 | md 7 | 2026-11-11 |
| tools | 6 | 0.1 | md 6 | 2026-08-30 |
| .agents | 2 | 0.0 | md 2 | 2026-09-08 |
| .github | 2 | 0.0 | md 2 | 2026-07-26 |
| conformance | 2 | 0.0 | md 2 | 2026-10-20 |
| .codex-lab | 1 | 0.0 | md 1 | 2026-09-27 |
| data | 1 | 0.0 | md 1 | 2026-10-05 |
| formal-mathlib | 1 | 0.0 | md 1 | 2026-12-06 |
| formal | 1 | 0.0 | md 1 | 2026-12-06 |
| scripts | 1 | 0.0 | md 1 | 2026-12-01 |
| tests | 1 | 0.0 | report-json 1 | 2026-09-27 |

Second level under docs/ and archive/:

| Folder | Files | MB |
|---|---|---|
| docs/loop | 7111 | 43.8 |
| archive/history | 2511 | 24.6 |
| docs/labs | 729 | 46.4 |
| archive/labs | 486 | 4.2 |
| archive/integration | 420 | 7.3 |
| docs/harness | 358 | 5.1 |
| docs/roadmap | 158 | 1.1 |
| archive/lab-state-20261009 | 124 | 0.7 |
| archive/vendor-snapshots | 109 | 0.8 |
| archive/evidence | 92 | 0.9 |
| docs/research | 57 | 2.2 |
| archive/handoff | 55 | 0.9 |
| docs/mechanisms | 43 | 0.5 |
| docs/superpowers | 34 | 0.5 |
| archive/harness | 29 | 0.0 |
| archive/mechanisms | 28 | 0.2 |
| archive/research | 28 | 0.7 |
| archive/catalog | 20 | 0.4 |
| archive/program | 16 | 0.1 |
| docs/transformerless | 14 | 0.2 |
| docs/compute | 12 | 0.1 |
| docs/reference | 12 | 0.2 |
| docs/program | 11 | 0.2 |
| docs/start | 10 | 0.1 |
| docs/geometry | 8 | 0.1 |
| docs/model | 8 | 0.2 |
| archive/transformerless | 7 | 0.0 |
| docs/cards | 6 | 0.0 |
| docs/products | 6 | 0.1 |
| archive/adr | 5 | 0.0 |
| docs/integration | 5 | 0.7 |
| archive/front | 4 | 0.2 |
| docs/plans | 4 | 0.0 |
| archive/tools | 3 | 0.0 |
| docs/rules | 3 | 0.1 |
| docs/telemetry | 3 | 0.0 |
| archive/compute | 2 | 0.0 |
| archive/explainers | 2 | 0.0 |
| archive/governance | 2 | 0.1 |
| archive/ops | 2 | 0.0 |
| archive/storage | 2 | 0.0 |
| docs/contributing | 2 | 0.0 |
| archive/CATALOG.md | 1 | 0.0 |
| archive/MODEL_LIFECYCLE.md | 1 | 0.1 |
| archive/PROJECT_MAP-2026-10-20.md | 1 | 0.1 |
| archive/PROJECT_MAP.md | 1 | 0.0 |
| archive/README.md | 1 | 0.0 |
| archive/RESEARCH-2026-10-20.md | 1 | 0.2 |
| archive/RESEARCH.md | 1 | 0.0 |
| archive/SERVING_MODEL_DISCOVERY.md | 1 | 0.0 |
| archive/STATUS.md | 1 | 0.0 |
| archive/addr_prism_correspondence.md | 1 | 0.0 |
| archive/architecture-2026-10-20.md | 1 | 0.0 |
| archive/assets | 1 | 0.0 |
| archive/associative_ordered_route_summaries_a1r_967.md | 1 | 0.0 |
| archive/attested_broad_baseline_833.md | 1 | 0.0 |
| archive/bookkeeping.md | 1 | 0.0 |
| archive/bounded_global_exact_spin_attention_973.md | 1 | 0.0 |
| archive/bounded_semantic_transitions_843.md | 1 | 0.0 |
| archive/bounded_semantic_transitions_spec_843.md | 1 | 0.0 |
| archive/candidate_relative_identifiability_a1p_970.md | 1 | 0.0 |
| archive/canonical_quality_baseline_934.md | 1 | 0.0 |
| archive/capability_suites_832.md | 1 | 0.0 |
| archive/capacity_scaling_432.md | 1 | 0.0 |
| archive/codebook_fit_460.md | 1 | 0.0 |
| archive/compiler_concurrency_config.md | 1 | 0.0 |
| archive/compiler_dependency_audit.md | 1 | 0.0 |
| archive/compiler_memory_budget.md | 1 | 0.0 |
| archive/compiler_scaling_certificate.md | 1 | 0.0 |
| archive/compiler_stage_dag.md | 1 | 0.0 |
| archive/compositional_planning_certification_846.md | 1 | 0.0 |
| archive/compositional_planning_certification_spec_846.md | 1 | 0.0 |
| archive/compositional_planning_spec_844.md | 1 | 0.0 |
| archive/conformance_execution_scope_830.md | 1 | 0.0 |
| archive/connection_gauge_covariance_v4_973.md | 1 | 0.0 |
| archive/construction_causal_return_attention_983.md | 1 | 0.0 |
| archive/content_evidence_calibrator_931.md | 1 | 0.0 |
| archive/context_horizon_424.md | 1 | 0.0 |
| archive/conversation_entity_spin_path_attention_973.md | 1 | 0.0 |
| archive/corpus_induced_document_spin_placement_973.md | 1 | 0.0 |
| archive/corpus_induced_signed_transport_attention_plan_986.md | 1 | 0.0 |
| archive/corpus_signed_transport_attention_986.md | 1 | 0.0 |
| archive/cover_scaling_460.md | 1 | 0.0 |
| archive/d2_canonical_compile.md | 1 | 0.0 |
| archive/debanding_audit_434.md | 1 | 0.0 |
| archive/deferral_record_2026_08_05.md | 1 | 0.0 |
| archive/direct_causal_geometric_attention_973.md | 1 | 0.0 |
| archive/dormant_reassessment_786.md | 1 | 0.0 |
| archive/dot_layout_330.md | 1 | 0.0 |
| archive/dot_residual_phase_b_design.md | 1 | 0.0 |
| archive/fmm_290_novel_context_protocol.md | 1 | 0.0 |
| archive/formal_vocabulary.md | 1 | 0.0 |
| archive/free_running_eval_841.md | 1 | 0.0 |
| archive/free_running_reachability_840.md | 1 | 0.0 |
| archive/gate_c_arm_skip_471.md | 1 | 0.0 |
| archive/geometric_causal_decoder_plan.md | 1 | 0.0 |
| archive/geometric_decoder_spike_950.md | 1 | 0.0 |
| archive/geometric_gated_delta_retention_973.md | 1 | 0.0 |
| archive/geometric_intelligence_evaluation.md | 1 | 0.1 |
| archive/geometric_intelligence_programme-2026-10-20.md | 1 | 0.1 |
| archive/geometric_intelligence_programme.md | 1 | 0.0 |
| archive/geometric_mixer_qualification_951.md | 1 | 0.0 |
| archive/geometry-2026-10-20.md | 1 | 0.0 |
| archive/geometry.md | 1 | 0.0 |
| archive/geometry_ablation_434.md | 1 | 0.0 |
| archive/geometry_selfmatch_486.md | 1 | 0.0 |
| archive/gnaf_import_provenance.md | 1 | 0.0 |
| archive/gnaf_integration_653.md | 1 | 0.0 |
| archive/gpt2_dense_704.md | 1 | 0.0 |
| archive/graded_signature_address_design.md | 1 | 0.0 |
| archive/helm_d_learned_manifold_r4_construction_973.md | 1 | 0.0 |
| archive/helm_d_r4_softmax_decoder_973.md | 1 | 0.0 |
| archive/helm_d_score_centroid_localization_973.md | 1 | 0.0 |
| archive/helm_d_score_radius_preflight_973.md | 1 | 0.0 |
| archive/hologram_formal_analysis_direction.md | 1 | 0.0 |
| archive/hologram_formal_analysis_direction.pdf | 1 | 0.1 |
| archive/hopf_projection_remediation_306.md | 1 | 0.0 |
| archive/hopf_sector_occupancy_d3.md | 1 | 0.0 |
| archive/intrinsic_lorentz_r4_attention_973.md | 1 | 0.0 |
| archive/learned_signature_weighting_design.md | 1 | 0.0 |
| archive/lexical_weight_484.md | 1 | 0.0 |
| archive/local_geometric_attention_969.md | 1 | 0.0 |
| archive/local_geometric_generation_953.md | 1 | 0.0 |
| archive/matrix_operation_census.md | 1 | 0.0 |
| archive/multi_resonance_attention_sieve_audit_973.md | 1 | 0.0 |
| archive/native_geometric_action_emission_1140.md | 1 | 0.0 |
| archive/native_geometric_active_sensitivity_973.md | 1 | 0.0 |
| archive/native_geometric_adaptive_attention_973.md | 1 | 0.0 |
| archive/native_geometric_addressed_attention_causal_credit_973.md | 1 | 0.0 |
| archive/native_geometric_addressed_attention_causal_pilot_973.md | 1 | 0.0 |
| archive/native_geometric_addressed_attention_forward_973.md | 1 | 0.0 |
| archive/native_geometric_addressed_attention_pilot_973.md | 1 | 0.0 |
| archive/native_geometric_addressed_attention_primitives_973.md | 1 | 0.0 |
| archive/native_geometric_addressed_attention_spec_973.md | 1 | 0.0 |
| archive/native_geometric_addressed_attention_stability_973.md | 1 | 0.0 |
| archive/native_geometric_angular_tree_973.md | 1 | 0.0 |
| archive/native_geometric_attention_reassessment_973.md | 1 | 0.0 |
| archive/native_geometric_block_learning_973.md | 1 | 0.0 |
| archive/native_geometric_calibrated_emission_973.md | 1 | 0.0 |
| archive/native_geometric_composed_output_1140.md | 1 | 0.0 |
| archive/native_geometric_context_augmentation_973.md | 1 | 0.0 |
| archive/native_geometric_context_decoder_refit_973.md | 1 | 0.0 |
| archive/native_geometric_contextual_start_1139.md | 1 | 0.0 |
| archive/native_geometric_copy_add_1140.md | 1 | 0.0 |
| archive/native_geometric_correspondence_973.md | 1 | 0.0 |
| archive/native_geometric_coupled_profile_973.md | 1 | 0.0 |
| archive/native_geometric_credit_assignment_973.md | 1 | 0.0 |
| archive/native_geometric_current_form_repair_973.md | 1 | 0.0 |
| archive/native_geometric_current_query_1140.md | 1 | 0.0 |
| archive/native_geometric_current_query_handoff_973.md | 1 | 0.0 |
| archive/native_geometric_current_source_integration_973.md | 1 | 0.0 |
| archive/native_geometric_current_version_read_973.md | 1 | 0.0 |
| archive/native_geometric_decoder_validation_973.md | 1 | 0.0 |
| archive/native_geometric_dependent_attention_973.md | 1 | 0.0 |
| archive/native_geometric_dependent_language_973.md | 1 | 0.0 |
| archive/native_geometric_dependent_source_1139.md | 1 | 0.0 |
| archive/native_geometric_direction_review_973.md | 1 | 0.0 |
| archive/native_geometric_field_composition_973.md | 1 | 0.0 |
| archive/native_geometric_final_emission_973.md | 1 | 0.0 |
| archive/native_geometric_full_objective_973.md | 1 | 0.0 |
| archive/native_geometric_hamming_policy_973.md | 1 | 0.0 |
| archive/native_geometric_hamming_refinement_973.md | 1 | 0.0 |
| archive/native_geometric_head_reassertion_973.md | 1 | 0.0 |
| archive/native_geometric_historical_field_973.md | 1 | 0.0 |
| archive/native_geometric_historical_query_context_973.md | 1 | 0.0 |
| archive/native_geometric_historical_selection_973.md | 1 | 0.0 |
| archive/native_geometric_historical_version_973.md | 1 | 0.0 |
| archive/native_geometric_independent_neighbor_973.md | 1 | 0.0 |
| archive/native_geometric_instruction_binding_1140.md | 1 | 0.0 |
| archive/native_geometric_jepa_research_973.md | 1 | 0.0 |
| archive/native_geometric_joint_admission_1139.md | 1 | 0.0 |
| archive/native_geometric_language_completion_973.md | 1 | 0.0 |
| archive/native_geometric_language_credit_973.md | 1 | 0.0 |
| archive/native_geometric_language_depth_973.md | 1 | 0.0 |
| archive/native_geometric_language_relation_973.md | 1 | 0.0 |
| archive/native_geometric_language_scheduling_973.md | 1 | 0.0 |
| archive/native_geometric_language_span_973.md | 1 | 0.0 |
| archive/native_geometric_learned_routing_1139.md | 1 | 0.0 |
| archive/native_geometric_lexical_emission_1140.md | 1 | 0.0 |
| archive/native_geometric_lexical_role_973.md | 1 | 0.0 |
| archive/native_geometric_literal_admission_1139.md | 1 | 0.0 |
| archive/native_geometric_literal_binding_1139.md | 1 | 0.0 |
| archive/native_geometric_literal_selection_1139.md | 1 | 0.0 |
| archive/native_geometric_mechanism_map_973.md | 1 | 0.0 |
| archive/native_geometric_minimal_head_973.md | 1 | 0.0 |
| archive/native_geometric_mixed_operators_1140.md | 1 | 0.0 |
| archive/native_geometric_neighbor_transfer_973.md | 1 | 0.0 |
| archive/native_geometric_no_read_completion_1139.md | 1 | 0.0 |
| archive/native_geometric_occurrence_973.md | 1 | 0.0 |
| archive/native_geometric_occurrence_role_973.md | 1 | 0.0 |
| archive/native_geometric_occurrence_selection_973.md | 1 | 0.0 |
| archive/native_geometric_operand_provenance_1139.md | 1 | 0.0 |
| archive/native_geometric_operation_transition_1140.md | 1 | 0.0 |
| archive/native_geometric_ordered_state_973.md | 1 | 0.0 |
| archive/native_geometric_owner_revision_973.md | 1 | 0.0 |
| archive/native_geometric_phrase_order_973.md | 1 | 0.0 |
| archive/native_geometric_phrase_update_973.md | 1 | 0.0 |
| archive/native_geometric_query_context_973.md | 1 | 0.0 |
| archive/native_geometric_query_owner_selection_973.md | 1 | 0.0 |
| archive/native_geometric_query_participation_973.md | 1 | 0.0 |
| archive/native_geometric_reader_scope_repair_973.md | 1 | 0.0 |
| archive/native_geometric_reassertion_chain_repair_973.md | 1 | 0.0 |
| archive/native_geometric_recovery_973.md | 1 | 0.0 |
| archive/native_geometric_recurrent_text_973.md | 1 | 0.0 |
| archive/native_geometric_relation_admission_1139.md | 1 | 0.0 |
| archive/native_geometric_relation_memory_1138.md | 1 | 0.0 |
| archive/native_geometric_relation_role_path_1138.md | 1 | 0.0 |
| archive/native_geometric_relation_start_1140.md | 1 | 0.0 |
| archive/native_geometric_relational_attention_973.md | 1 | 0.0 |
| archive/native_geometric_relative_language_973.md | 1 | 0.0 |
| archive/native_geometric_response_entry_973.md | 1 | 0.0 |
| archive/native_geometric_response_state_973.md | 1 | 0.0 |
| archive/native_geometric_resumable_memory_973.md | 1 | 0.0 |
| archive/native_geometric_retained_spans_1140.md | 1 | 0.0 |
| archive/native_geometric_reverse_spans_1140.md | 1 | 0.0 |
| archive/native_geometric_reverse_start_transfer_973.md | 1 | 0.0 |
| archive/native_geometric_role_read_1137.md | 1 | 0.0 |
| archive/native_geometric_role_transfer_973.md | 1 | 0.0 |
| archive/native_geometric_shared_core_diagnostic_973.md | 1 | 0.0 |
| archive/native_geometric_source_context_1139.md | 1 | 0.0 |
| archive/native_geometric_source_noread_1139.md | 1 | 0.0 |
| archive/native_geometric_source_roles_973.md | 1 | 0.0 |
| archive/native_geometric_source_routing_1139.md | 1 | 0.0 |
| archive/native_geometric_source_span_1139.md | 1 | 0.0 |
| archive/native_geometric_span_context_1139.md | 1 | 0.0 |
| archive/native_geometric_styled_role_973.md | 1 | 0.0 |
| archive/native_geometric_text_attention_973.md | 1 | 0.0 |
| archive/native_geometric_tied_learning_973.md | 1 | 0.0 |
| archive/native_geometric_tree_state_pair_973.md | 1 | 0.0 |
| archive/native_geometric_truncated_history_abstention_973.md | 1 | 0.0 |
| archive/native_geometric_typed_admission_1139.md | 1 | 0.0 |
| archive/native_geometric_typed_roles_1139.md | 1 | 0.0 |
| archive/native_geometric_typed_routing_1139.md | 1 | 0.0 |
| archive/native_geometric_typed_value_973.md | 1 | 0.0 |
| archive/native_geometric_unknown_neighbor_973.md | 1 | 0.0 |
| archive/native_geometric_value_completion_973.md | 1 | 0.0 |
| archive/native_geometric_word_copy_973.md | 1 | 0.0 |
| archive/native_geometric_word_emission_973.md | 1 | 0.0 |
| archive/native_geometric_workflow.md | 1 | 0.0 |
| archive/native_geometric_writer_admission_1139.md | 1 | 0.0 |
| archive/native_geometric_writer_binding_1139.md | 1 | 0.0 |
| archive/native_geometric_writer_lexical_973.md | 1 | 0.0 |
| archive/native_geometric_writer_refinement_1139.md | 1 | 0.0 |
| archive/native_geometric_writer_role_transfer_973.md | 1 | 0.0 |
| archive/normative_r4g1_quality_933.md | 1 | 0.0 |
| archive/normative_scorer_831.md | 1 | 0.0 |
| archive/octeract_attention_661.md | 1 | 0.0 |
| archive/open_weight_recompilation_plan.md | 1 | 0.0 |
| archive/paragraph_entity_spin_path_attention_973.md | 1 | 0.0 |
| archive/parallel_observation_shards.md | 1 | 0.0 |
| archive/pdf_traceability_matrix.md | 1 | 0.0 |
| archive/phase_clock_address_design.md | 1 | 0.0 |
| archive/plans | 1 | 0.0 |
| archive/prime_route_attention_qualification_958.md | 1 | 0.0 |
| archive/prime_route_worker_canary_958.md | 1 | 0.0 |
| archive/prime_router_geometric_context_evidence.md | 1 | 0.0 |
| archive/prior_sentence_count_radius_attention_973.md | 1 | 0.0 |
| archive/probability_metadata_127.md | 1 | 0.0 |
| archive/probes | 1 | 0.0 |
| archive/production_prefix_memory_canary_944.md | 1 | 0.0 |
| archive/project_baseline_audit_2026_08_18.md | 1 | 0.1 |
| archive/prompt_arms_bakeoff_834.md | 1 | 0.0 |
| archive/prompt_state_spec_835.md | 1 | 0.0 |
| archive/proof_carrying_inference_266.md | 1 | 0.0 |
| archive/prototypes | 1 | 0.0 |
| archive/provenance_259.md | 1 | 0.0 |
| archive/query_projection_480.md | 1 | 0.0 |
| archive/r4_direct_retained_readout_prompt_capacity_973.md | 1 | 0.0 |
| archive/r4_furey_quantum_geometric_plan.md | 1 | 0.0 |
| archive/r4_graph_compiler_implementation_plan.md | 1 | 0.1 |
| archive/r4_grounded_correctness_954.md | 1 | 0.0 |
| archive/r4_group_addressed_retention_973.md | 1 | 0.0 |
| archive/r4_group_addressed_retention_decoder_973.md | 1 | 0.0 |
| archive/r4_group_addressed_retention_decoder_cpu_recovery_973.md | 1 | 0.0 |
| archive/r4_holographic_graph_compiler_implementation_plan.pdf | 1 | 0.2 |
| archive/r4_intelligence_completion_plan.md | 1 | 0.1 |
| archive/r4_isolated_runtime_readiness_1096.md | 1 | 0.0 |
| archive/r4_isolated_runtime_readiness_1096_delivery_review.md | 1 | 0.0 |
| archive/r4_isolated_runtime_readiness_1096_preexecution_review.md | 1 | 0.0 |
| archive/r4_isolated_runtime_readiness_1096_result_review.md | 1 | 0.0 |
| archive/r4_isolated_runtime_readiness_1096_sources.md | 1 | 0.0 |
| archive/r4_layerwise_normalized_retained_readout_prompt_capacity_973.md | 1 | 0.0 |
| archive/r4_learned_associative_readout_prompt_capacity_973.md | 1 | 0.0 |
| archive/r4_native_architecture.md | 1 | 0.0 |
| archive/r4_native_bridge_1102.md | 1 | 0.0 |
| archive/r4_native_bridge_1102_code_review.md | 1 | 0.0 |
| archive/r4_native_bridge_1102_execution.md | 1 | 0.0 |
| archive/r4_native_bridge_1102_harness_review.md | 1 | 0.0 |
| archive/r4_native_bridge_1102_input_audit.md | 1 | 0.0 |
| archive/r4_native_bridge_1102_result_review.md | 1 | 0.0 |
| archive/r4_native_reference_1086.md | 1 | 0.0 |
| archive/r4_native_reference_1086_operator_audit.md | 1 | 0.0 |
| archive/r4_native_reference_1086_review.md | 1 | 0.0 |
| archive/r4_native_reference_1086_sources.md | 1 | 0.0 |
| archive/r4_paired_h4_prompt_capacity_973.md | 1 | 0.0 |
| archive/r4_position_kv_binding_1043.md | 1 | 0.0 |
| archive/r4_predictive_block_delta_binding_prompt_capacity_973.md | 1 | 0.0 |
| archive/r4_quaternion_cube_fit_973.md | 1 | 0.0 |
| archive/r4_quaternion_cube_nonlinear_973.md | 1 | 0.0 |
| archive/r4_retained_assembly_1094.md | 1 | 0.0 |
| archive/r4_retained_assembly_1094_delivery_review.md | 1 | 0.0 |
| archive/r4_retained_assembly_1094_review.md | 1 | 0.0 |
| archive/r4_retained_assembly_1094_source_audit.md | 1 | 0.0 |
| archive/r4_retained_comparison_1094.md | 1 | 0.0 |
| archive/r4_retained_comparison_1094_delivery_review.md | 1 | 0.0 |
| archive/r4_retained_comparison_1094_review.md | 1 | 0.0 |
| archive/r4_retained_comparison_1094_sources.md | 1 | 0.0 |
| archive/r4_retained_language_path_v1_973.md | 1 | 0.0 |
| archive/r4_role_tagged_associative_curriculum_1045.md | 1 | 0.0 |
| archive/r4_service_contract_1105_review.md | 1 | 0.0 |
| archive/r4_service_contract_1105_service_audit.md | 1 | 0.0 |
| archive/r4_service_contract_1105_sources.md | 1 | 0.0 |
| archive/r4_softmax_end_to_end_attention_1014.md | 1 | 0.0 |
| archive/r4_softmax_local_normal_use_1041.md | 1 | 0.0 |
| archive/r4_softmax_local_reference_surface_1039.md | 1 | 0.0 |
| archive/r4_softmax_parameter_capacity_1019.md | 1 | 0.0 |
| archive/r4_softmax_quality_capacity_continuation_1017.md | 1 | 0.0 |
| archive/r4_softmax_reference_generation_973.md | 1 | 0.0 |
| archive/r4_softmax_reference_http_bridge_973.md | 1 | 0.0 |
| archive/r4_softmax_trace_observability_1012.md | 1 | 0.0 |
| archive/r4_softmax_trace_state_student_1011.md | 1 | 0.0 |
| archive/r4_softmax_trace_student_973.md | 1 | 0.0 |
| archive/r4_sparse_geometric_attention_973.md | 1 | 0.0 |
| archive/r4_text_clause_adapter_1094.md | 1 | 0.0 |
| archive/r4_text_clause_adapter_1094_delivery_review.md | 1 | 0.0 |
| archive/r4_text_clause_adapter_1094_review.md | 1 | 0.0 |
| archive/r4_text_clause_preparation_1094.md | 1 | 0.0 |
| archive/r4_text_clause_preparation_1094_budget_audit.md | 1 | 0.0 |
| archive/r4_text_clause_preparation_1094_review.md | 1 | 0.0 |
| archive/r4_text_clause_preparation_1094_source_audit.md | 1 | 0.0 |
| archive/r4_token_exposure_1082.md | 1 | 0.0 |
| archive/r4_token_exposure_1082_review.md | 1 | 0.0 |
| archive/r4_workbench_candidate_1107.md | 1 | 0.0 |
| archive/r4_workbench_candidate_1107_review.md | 1 | 0.0 |
| archive/r4_zoology_checkpoint_continuation_1057.md | 1 | 0.0 |
| archive/r4_zoology_coherent_inference_1059.md | 1 | 0.0 |
| archive/r4_zoology_compound_binding_1073.md | 1 | 0.0 |
| archive/r4_zoology_compound_r4_1075.md | 1 | 0.0 |
| archive/r4_zoology_cyclic_facts_1071.md | 1 | 0.0 |
| archive/r4_zoology_english_binding_1063.md | 1 | 0.0 |
| archive/r4_zoology_english_diagnostic_1065.md | 1 | 0.0 |
| archive/r4_zoology_exact_coherent_inference_1061.md | 1 | 0.0 |
| archive/r4_zoology_exact_transfer_1053.md | 1 | 0.0 |
| archive/r4_zoology_joint_query_1069.md | 1 | 0.0 |
| archive/r4_zoology_language_interface_1077.md | 1 | 0.0 |
| archive/r4_zoology_language_r4_1079.md | 1 | 0.0 |
| archive/r4_zoology_mqar_control_1047.md | 1 | 0.0 |
| archive/r4_zoology_mqar_measured_wall_1049.md | 1 | 0.0 |
| archive/r4_zoology_optimizer_clock_1055.md | 1 | 0.0 |
| archive/r4_zoology_query_readout_1067.md | 1 | 0.0 |
| archive/r4_zoology_release_reproduction_1050.md | 1 | 0.0 |
| archive/r4g1_realization_264.md | 1 | 0.0 |
| archive/reconstruction_null_456.md | 1 | 0.0 |
| archive/recursive_geometric_attention_a1_952.md | 1 | 0.0 |
| archive/region_objects_263.md | 1 | 0.0 |
| archive/research-root-README.md | 1 | 0.0 |
| archive/retrieval_reassessment_500.md | 1 | 0.0 |
| archive/runtime_only_compile_327.md | 1 | 0.0 |
| archive/s1_redesign_instruments_822.md | 1 | 0.0 |
| archive/s1_redesign_rfc_822.md | 1 | 0.0 |
| archive/scoring_semantics.md | 1 | 0.0 |
| archive/segment_lane_836_verdict.md | 1 | 0.0 |
| archive/segment_lane_886_spotcheck.md | 1 | 0.0 |
| archive/segment_lane_887_governance.md | 1 | 0.0 |
| archive/selective_calibration_837.md | 1 | 0.0 |
| archive/selective_prediction_spec_838.md | 1 | 0.0 |
| archive/serving_default_flip_655_f.md | 1 | 0.0 |
| archive/serving_engine_profiles_655_e.md | 1 | 0.0 |
| archive/serving_release_packaging_655_d.md | 1 | 0.0 |
| archive/serving_rename_inventory_655_f.md | 1 | 0.0 |
| archive/serving_shared_loader_655_c1.md | 1 | 0.0 |
| archive/session_signature_247.md | 1 | 0.0 |
| archive/simd_dot_scan_design.md | 1 | 0.0 |
| archive/skipmix_candidate_injection_906.md | 1 | 0.0 |
| archive/skipmix_endtoend_causal_908.md | 1 | 0.0 |
| archive/skipmix_gap_diagnostic_904.md | 1 | 0.0 |
| archive/skipmix_lane_897_spotcheck.md | 1 | 0.0 |
| archive/smollm2_teacher_baseline_320.md | 1 | 0.0 |
| archive/source_free_table_baseline_989.md | 1 | 0.0 |
| archive/source_free_table_geometric_intervention_953.md | 1 | 0.0 |
| archive/state_trajectory_gate_842.md | 1 | 0.0 |
| archive/superpowers | 1 | 0.0 |
| archive/t2 | 1 | 0.0 |
| archive/teacher_parity_parallelism_932.md | 1 | 0.0 |
| archive/trajectory_routing_946.md | 1 | 0.0 |
| archive/uor_productization_integration_plan.md | 1 | 0.0 |
| archive/vp_tree_277.md | 1 | 0.0 |
| archive/w33_geometry_qualification_845.md | 1 | 0.0 |
| archive/w33_geometry_qualification_spec_845.md | 1 | 0.0 |
| archive/web-studio-preact-2026-11 | 1 | 0.0 |
| archive/zeta_projection_246.md | 1 | 0.0 |
| docs/BRIEF.md | 1 | 0.0 |
| docs/CONFIGURATION.md | 1 | 0.0 |
| docs/MEMORY.md | 1 | 0.0 |
| docs/PROJECT_MAP.md | 1 | 0.0 |
| docs/README.md | 1 | 0.0 |
| docs/RELEASE_PIPELINE.md | 1 | 0.0 |
| docs/RESEARCH.md | 1 | 0.0 |
| docs/STYLE.md | 1 | 0.0 |
| docs/SUMMARY.md | 1 | 0.0 |
| docs/architecture.md | 1 | 0.0 |
| docs/decisions | 1 | 0.0 |
| docs/formal_vocabulary.md | 1 | 0.1 |
| docs/geometric_intelligence_programme.md | 1 | 0.0 |
| docs/geometry.md | 1 | 0.0 |
| docs/hologram_r4_formal_monograph.md | 1 | 0.0 |
| docs/inference_contract.md | 1 | 0.0 |
| docs/minimal_client.md | 1 | 0.0 |
| docs/ops | 1 | 0.0 |
| docs/reproducibility.md | 1 | 0.0 |
| docs/reviews | 1 | 0.0 |
| docs/scaling_law.md | 1 | 0.0 |

## Largest doc corpora (repo + first two path levels)

By file count:

| # | Repo | Folder | Files | MB |
|---|---|---|---|---|
| 1 | R4-Laboratories/SpiralCore | docs/network | 8608 | 30.5 |
| 2 | UOR-Foundation/uor-r4 | docs/loop | 7124 | 43.8 |
| 3 | UOR-Foundation/uor-r4 | archive/history | 2511 | 24.6 |
| 4 | Casey-allard/Prime-Analysis | research/theoretical-mathematics | 2471 | 114.9 |
| 5 | Casey-allard/Prime-Analysis | research/routing-infrastructure | 1263 | 24.9 |
| 6 | Casey-allard/AI-Research | ai-router/router-research | 920 | 5.6 |
| 7 | UOR-Foundation/uor-r4 | docs/labs | 729 | 46.4 |
| 8 | afflom/verdant-studio | app/src | 530 | 1.8 |
| 9 | Casey-allard/shannon | research/c7_frontier_v2 | 490 | 129.4 |
| 10 | UOR-Foundation/uor-r4 | archive/labs | 486 | 4.2 |
| 11 | UOR-Foundation/prismpm | standards/oracles | 463 | 2.3 |
| 12 | UOR-Foundation/uor-r4 | archive/integration | 420 | 7.3 |
| 13 | Casey-allard/lexlean-r4 | docs/continuation | 385 | 3.1 |
| 14 | Casey-allard/lexlean-r4 | tests/fixtures | 375 | 8.5 |
| 15 | UOR-Foundation/uor-r4 | docs/harness | 358 | 5.1 |

By bytes:

| # | Repo | Folder | Files | MB |
|---|---|---|---|---|
| 1 | UOR-Foundation/lexlean | bootstrap/expected | 236 | 155.7 |
| 2 | Casey-allard/shannon | research/c7_frontier_v2 | 490 | 129.4 |
| 3 | Casey-allard/Prime-Analysis | research/theoretical-mathematics | 2471 | 114.9 |
| 4 | Casey-allard/AI-Research | ai-router/preprints | 29 | 85.4 |
| 5 | UOR-Foundation/lexlean | examples/uor-atlas | 174 | 76.3 |
| 6 | Casey-allard/lexlean-r4 | tests/lexlean | 332 | 51.6 |
| 7 | UOR-Foundation/uor-r4 | docs/labs | 729 | 46.4 |
| 8 | UOR-Foundation/uor-r4 | docs/loop | 7124 | 43.8 |
| 9 | afflom/verdant-engine | generated/tensor-execution | 240 | 37.4 |
| 10 | R4-Laboratories/SpiralCore | references/ | 10 | 34.1 |
| 11 | UOR-Foundation/lexlean | language/preservation-1.2 | 13 | 32.2 |
| 12 | R4-Laboratories/SpiralCore | docs/network | 8608 | 30.5 |
| 13 | afflom/vTensor | generated/pointwise | 6 | 26.6 |
| 14 | Casey-allard/Prime-Analysis | research/routing-infrastructure | 1263 | 24.9 |
| 15 | UOR-Foundation/uor-r4 | archive/history | 2511 | 24.6 |

## Docs per repo

| Repo | Docs | MB | md | txt | tex/lex.tex | pdf | json | Earliest | Latest add |
|---|---|---|---|---|---|---|---|---|---|
| UOR-Foundation/uor-r4 | 13130 | 150.9 | 11201 | 1603 | 20 | 2 | 283 | 2026-06-10 | 2026-12-08 |
| R4-Laboratories/SpiralCore | 8887 | 67.0 | 942 | 7519 | 0 | 10 | 409 | 2026-10-25 | 2026-11-25 |
| Casey-allard/Prime-Analysis | 3944 | 149.2 | 3239 | 0 | 363 | 342 | 0 | 2026-07-02 | 2026-07-11 |
| Casey-allard/shannon | 1926 | 155.1 | 1237 | 681 | 3 | 3 | 2 | 2026-11-27 | 2026-12-12 |
| UOR-Foundation/lexlean | 1480 | 326.3 | 54 | 0 | 1416 | 0 | 10 | 2026-08-15 | 2026-11-24 |
| UOR-Foundation/prismpm | 1454 | 46.8 | 775 | 6 | 658 | 2 | 2 | 2026-08-29 | 2026-12-11 |
| Casey-allard/lexlean-r4 | 1358 | 73.4 | 245 | 326 | 785 | 0 | 2 | 2026-10-21 | 2026-12-02 |
| Casey-allard/AI-Research | 1253 | 98.8 | 1037 | 0 | 123 | 93 | 0 | 2026-03-18 | 2026-05-08 |
| Hologram-Technologies/Hologram | 702 | 17.4 | 315 | 4 | 341 | 0 | 42 | 2026-11-20 | 2026-12-12 |
| afflom/verdant-studio | 612 | 95.9 | 33 | 0 | 572 | 5 | 0 | 2026-11-23 | 2026-11-29 |
| afflom/verdant-engine | 455 | 56.2 | 22 | 0 | 432 | 0 | 1 | 2026-11-14 | 2026-11-28 |
| tinylabscom/mvm | 397 | 5.3 | 393 | 0 | 0 | 1 | 3 | 2026-05-07 | 2026-12-07 |
| UOR-Foundation/foundry | 314 | 4.5 | 140 | 0 | 173 | 0 | 0 | 2026-09-10 | 2026-12-01 |
| Hologram-Technologies/hologram-compute | 216 | 3.3 | 181 | 12 | 2 | 0 | 0 | 2026-03-05 | 2026-12-09 |
| afflom/rule30 | 196 | 11.8 | 17 | 0 | 169 | 9 | 1 | 2026-10-27 | 2026-11-16 |
| afflom/vTensor | 162 | 61.9 | 14 | 0 | 148 | 0 | 0 | 2026-07-28 | 2026-11-25 |
| UOR-Foundation/UORust | 155 | 8.1 | 89 | 2 | 64 | 0 | 0 | 2026-11-11 | 2026-12-07 |
| afflom/vRAM | 106 | 1.5 | 21 | 0 | 85 | 0 | 0 | 2026-11-23 | 2026-11-24 |
| UOR-Foundation/uor-framework | 101 | 0.6 | 101 | 0 | 0 | 0 | 0 | 2026-02-16 | 2026-12-10 |
| afflom/stitch | 80 | 0.9 | 29 | 12 | 39 | 0 | 0 | 2026-11-09 | 2026-11-13 |
| MythologIQ-Labs-LLC/qortara-logic-plugin | 60 | 0.2 | 60 | 0 | 0 | 0 | 0 | 2026-11-10 | 2026-12-04 |
| UOR-Foundation/prism-devrel | 54 | 2.3 | 17 | 0 | 37 | 0 | 0 | 2026-11-11 | 2026-11-25 |
| afflom/VerdantUI | 28 | 0.2 | 9 | 0 | 19 | 0 | 0 | 2026-11-26 | 2026-12-04 |
| UOR-Foundation/uor-addr | 24 | 0.2 | 24 | 0 | 0 | 0 | 0 | 2026-05-12 | 2026-12-10 |
| UOR-Foundation/uor-matmul | 23 | 1.3 | 21 | 0 | 0 | 1 | 0 | 2026-07-24 | 2026-12-10 |
| UOR-Foundation/mnist | 20 | 1.6 | 9 | 0 | 11 | 0 | 0 | 2026-10-13 | 2026-10-14 |
| R4-Laboratories/uor-r4 | 18 | 0.1 | 18 | 0 | 0 | 0 | 0 | 2026-11-29 | 2026-12-01 |
| UOR-Foundation/f1 | 17 | 0.9 | 17 | 0 | 0 | 0 | 0 | 2026-06-06 | 2026-12-10 |
| Casey-allard/uor-r4-wasm-chat | 15 | 0.3 | 10 | 0 | 1 | 4 | 0 | 2026-08-30 | 2026-09-02 |
| afflom/containers | 13 | 0.3 | 13 | 0 | 0 | 0 | 0 | 2026-12-08 | 2026-12-09 |
| helixprojectai-code/sigmatics | 11 | 0.1 | 11 | 0 | 0 | 0 | 0 | 2025-10-21 | 2025-11-06 |
| afflom/WASM-GEMM-GNAF | 10 | 0.9 | 10 | 0 | 0 | 0 | 0 | 2026-08-11 | 2026-08-12 |
| Casey-allard/angular-routing | 7 | 0.5 | 2 | 0 | 1 | 4 | 0 | 2026-03-29 | 2026-04-30 |
| Casey-allard/prime-router | 3 | 0.8 | 2 | 0 | 0 | 1 | 0 | 2026-05-23 | 2026-05-24 |
| markrnd87-cmd/UOR-ASD-STE100 | 2 | 0.0 | 1 | 0 | 0 | 0 | 0 | 2026-12-11 | 2026-12-11 |
| Casey-allard/R4 | 1 | 0.0 | 1 | 0 | 0 | 0 | 0 | 2026-12-11 | 2026-12-11 |

## Lineage-adjacent repos added (deep-indexed above, group `lineage-adjacent`)

| Repo | Why included |
|---|---|
| R4-Laboratories/uor-r4 | Non-fork copy of uor-r4 made 28 Nov; 26 branches carry 713 commits (25 Nov–1 Dec: ncq/001c–001n native-trunk/credit diagnoses, codex/*, chatgpt/d85-joint-capacity, claude-468 Gate 0h) that are not in UOR-Foundation/uor-r4, plus 166 issues and 109 PRs of its own. Part of the uor-r4 history; Stage 1 must read its branches. |
| R4-Laboratories/uor-r4-fork-20261128 | Snapshot of uor-r4 at 67b224f; only unique commits are gh-pages builds. Recorded so it is closed, docs not re-indexed. |
| Casey-allard/uor-r4 | Same snapshot (67b224f) plus 14 gh-pages builds. Recorded and closed; docs not re-indexed. |
| Casey-allard/uor-r4-wasm-chat | Aug–Sep 2026 in-browser studio (WebGPU, "geometric cognitive core"); an earlier R4 browser-studio attempt that precedes Casey-allard/R4. |
| Casey-allard/angular-routing | Mar–May 2026 research into angular-manifold routing (TeX, 5 papers per README); sits between AI-Research and prime-router in the routing lineage. |
| afflom/WASM-GEMM-GNAF | Lean mechanization for a WebAssembly GEMM kernel; uor-r4 carries `projects/wasm-gemm-gnaf/`. |
| Hologram-Technologies/hologram-compute | O(1) inference by precomputed lookup tables and KV-dispatch on UOR: directly relevant to the LUT / nanoquantization question. |

## Adjacent, not in Casey's list (not deep-indexed)

From GitHub repository search (forks included) for Casey-allard (29 repos), UOR-Foundation (49), R4-Laboratories (76), afflom (107), Hologram-Technologies (22), read 13 Dec. Flagged = plausibly related to R4/UOR/prime routing/Hopf/geometric models/Lean/LUT inference. "Fork" = GitHub fork; R4-Laboratories "(copy …, 28 Nov)" repos are plain copies of UOR-Foundation repos made 28 Nov 2026 and are listed only once below.

| Repo | Kind | Created → last push | One line | Why flagged |
|---|---|---|---|---|
| Casey-allard/F1 | fork of UOR-Foundation/f1 | Jun 30 → Jul 12 | Lean 4 F1 square / RH research base | Lean; RH thread; upstream f1 is in scope |
| Casey-allard/prism-app | own, Pages | Nov 14 → Dec 12 | Prism app (JS) | Prism/UOR app by Casey, active this week |
| Casey-allard/template | fork of UOR-Foundation/template | Nov 5 → Dec 11 | UOR Prism project template | template the Prism repos are built from |
| Casey-allard/rv-features | own | Sep 5 | research-vault features, MCP server | Casey's research-vault tooling (may hold research index) |
| Casey-allard/math, NavierStokesAndEuler | forks of openai/* | Sep–Oct | Lean certificates | Lean reference material |
| Casey-allard/kimi-k3-in-c | fork | Aug | 2.78T-param model on one CPU in 8 GB, portable C | CPU/low-memory inference reference |
| Casey-allard/EchoBraid | own | Nov 17 → Dec 8 | (no description) | Casey says unrelated; listed for closure only |
| UOR-Foundation/compression | own, Pages | Oct 3 → Dec 12 | UORC compression in LexLean via PrismPM | content-addressed compression; 10 open |
| UOR-Foundation/prism | own, Pages | Feb 13 → Dec 11 | universal coordinate system for information | core UOR concept repo |
| UOR-Foundation/research | own | Feb 13 → Feb 15 | (no description) | earliest UOR research repo of 2026 |
| UOR-Foundation/atlas-12288 | own, Pages | 2025-08-23 → 2025-10-03 | Atlas 12288 (C) | Atlas object; predates R4 (2025) |
| UOR-Foundation/atlas-core | own | Nov 28 → Dec 11 | one kernel-checked Atlas object (byte classes, …) | Atlas formalization, Lean |
| UOR-Foundation/kappa-registry, kappa-distribution | own | Jul 22 → Dec 11 | κ (kappa) addressing registry / distribution | κ-addressed tensors used by Hologram hub |
| UOR-Foundation/ooo, 5-levels-of-uor | own, Pages | 2025-02/03 | Prime Framework explained in 5 levels | earliest UOR/Prime Framework explainer (2025) |
| UOR-Foundation/lexlean-mcp, mcp | own | Oct 21 → Dec 12 | LexLean / UOR MCP servers | agent tooling for LexLean |
| UOR-Foundation/uor-foundry, The-Foundry | own / fork | Sep 10 → Dec 11 | PrismPM organisational model of the Foundation | org model; 56 open on uor-foundry |
| UOR-Foundation/UORC, UOPython, UORJ, UOThree | own | Nov 26 → Dec 13 | lift C/Python/JS/Three.js into Prism models | UORust siblings |
| UOR-Foundation/containers | own | Dec 9 → Dec 11 | UOR Container Specification and reference implementation | spec behind afflom/containers |
| UOR-Foundation/website, community, .github | own | 2025 → Dec 12 | uor.foundation site, community | published claims about UOR |
| UOR-Foundation/q | own, Pages | Nov 24 → Dec 11 | Discord agent, decisions proved in LexLean | |
| UOR-Foundation/calculator-example, foundry-web, holo-search, prism-app-store, prism-registry, prism-webview, prism-code, uor-comms | own | Sep–Dec | Prism example apps and Prism infrastructure | Prism ecosystem |
| UOR-Foundation/uor-jcs-nfc, nest-uor | own | Aug–Sep | RFC 8785 JCS + NFC canonical content addressing | UOR addressing standard |
| UOR-Foundation/malachite-usdc, Governance, grimoirelab-discord, PrismZED, talos | own / forks | | consensus engine; governance policy; Discord analytics; Zed fork; Talos fork | not R4-related (closure only) |
| R4-Laboratories/MUDBenchmark | own | Nov 14 → Dec 3 | persistent text world for people and LLMs (play.r4labs.org) | MUDBench benchmark (also in AI-Research/MUDBench) |
| R4-Laboratories/uor-cs1.618, Verdant-UO, UOR-RoadRash | own, Pages | Nov 16 → Dec 10 | games built on verdant-engine / Verdant studio | Verdant demos |
| R4-Laboratories/zenodo-archive | own | Nov 28 | monthly archive of R4-Laboratories repos to Zenodo | archival source for Zenodo records |
| R4-Laboratories/r4-laboratories | own, Pages | Oct 7 → Nov 28 | r4labs.org website | published claims |
| R4-Laboratories/compression-fork-20261128, lexlean-r4, prime-router, AI-Research, Prime-Analysis, angular-routing | forks | | snapshots of repos already listed | closure only |
| R4-Laboratories/ (≈45 "(copy of UOR-Foundation/…, 28 Nov 2026)" repos) | copies | Nov 28 | copies of UOR-Foundation repos | closure only; use the UOR-Foundation originals |
| R4-Laboratories/MuOxi, evennia, idirt, bevy, Rholang, desktop, ttyd, dads-mmo-lab, math, opentelemetry-collector, CorvusWing, flowmux, mvm, holowhat, uor-addr-1, prism-fork-20261128, UOR-Framework-fork-20261128, uor-r4-wasm-chat | forks | | MUD engines, game engine, misc tools; old forks of UOR repos | unrelated or duplicates |
| afflom/uor-x | own, Pages | Dec 7 → Dec 12 | (no description; LexLean/TeX) | newest afflom UOR repo; "atomic with uor-x" export exists |
| afflom/verdant-x, verdant-aqm, verdant-resonance | own, Pages | Nov–Dec | Verdant assistant + container runtime; Verdant Abstract Quantum Machine; sound gardening | Verdant stack siblings of in-scope infra |
| afflom/me, prism-kat, prism-ciris, prism-legal, prism-serpent, frontiers-and-foundations, karst-zero, atlas-explorer | own | Oct–Dec | Prism/Verdant apps and games; Atlas explorer | Prism ecosystem |
| afflom/lexlean-matmul, matmul | own | Jul–Oct | matmul in LexLean; "understand UOR through matrix multiplication" | uor-matmul lineage |
| afflom/UOR-Atlas-UTQC | own, Pages | Jun 25 → Jul 19 | parametric, BDD-driven, V&V-gated realization of the Holospaces Universal To… (description truncated in listing) | Atlas/UOR geometry |
| afflom/emporous, lean4-prod, cluster, improved-fortnight | own / fork | Aug | Lean; Lean→production Rust generator; devcluster | Lean tooling |
| afflom/prism-btc, holowhat, uor, uor-learning-app, UOR-Explained, Lusk, apps | own | 2025 → Jun 2026 | early UOR apps and explainers | 2025 UOR history |
| afflom/ai-model-registry, model-registry, uor-framework*, uor-community-github, samples, examples, kine, bundle, client, distribution, oci-registry-js, ucd, ohp | own / forks | 2022–2023 | UOR v1 era: OCI/container-based Universal Object Reference, model registry | pre-2024 UOR origins (OCI artifacts) |
| afflom/ (≈50 others) | | 2018–2025 | OpenShift, OSCAL/compliance, Kubernetes, personal | unrelated (closure only) |
| Hologram-Technologies/hub | own, Pages | Nov 12 → Dec 12 | decentralised drop-in Hugging Face Hub: signed manifests, κ-addressed tensors | model weights distribution on UOR |
| Hologram-Technologies/hologram-ai, prism-hologram-ai | own | Dec 2025 → Dec 3 | Hologram AI runtime / as a Prism app | browser AI runtime |
| Hologram-Technologies/holospaces, hologram-os, hologram-live, holospace-shell, holospace-prism, holo-linux, holo-messenger, holo-git, holo-play, hologram-apps, hologram-storage, hologram-website, hologram-technologies.github.io, hologram-brand-kit, prism, kappa-registry, socials | own / forks | 2026 | browser-substrate OS, shells, apps | Hologram runtime family (relevant to browser deployment of R4) |

## Not obtained / limits

- GitHub REST API is blocked from this session (403); every GitHub count comes from Firecrawl: repo search listings, issue search (`issue_counts`), and the /pulls page. The uor-r4 /pulls page was served from a Firecrawl cache of 12 Dec 23:24 UTC; others were live.
- Issue counts for forks with issues disabled read 0 (Casey-allard/uor-r4, R4-Laboratories/uor-r4-fork-20261128).
- uor-r4 numbering gap: issue/PR numbers reach ~#4641 while counts are 645 issues + 527 PRs. Not explained here.
- GitHub Pages status for tinylabscom/mvm, open-telemetry/opentelemetry-operator, markrnd87-cmd/UOR-ASD-STE100, MythologIQ-Labs-LLC/qortara-logic-plugin, helixprojectai-code/sigmatics: not read (not in the searched accounts); README/config URLs only.
- Published sites were not fetched (github.io hosts are blocked from this machine); later stages need another route.
- LFS objects: not fetched (GIT_LFS_SKIP_SMUDGE=1); no LFS pointers exist at HEAD in any repo, so nothing is missing at HEAD, but older commits under uor-r4 research/** may reference LFS objects.
- Doc files that existed only in history (added then deleted) are not in the docs index; it lists HEAD plus branch-only files for uor-r4 and R4-Laboratories/uor-r4. Other repos' non-default branches (SpiralCore 358, prismpm 632, lexlean 623, Hologram 369, …) were not scanned for branch-only docs.
- Lean sorry/axiom/admit are raw word counts (comments included).
- Git history of the indexed repos starts 2025-10 (sigmatics), 2026-02 (uor-framework) and 2026-03 (Casey's AI-Research); the earlier part of the ~3-year programme is not in these repos (afflom 2022–2023 UOR-era repos and 2025 UOR explainers are listed above but not indexed). Non-repo sources go to `sources.md`.
- opentelemetry-operator: metadata only (tree:0 clone; no file sizes, no docs index), as instructed.

## Where things are

- Bare clones: `/home/user/src/full/<OWNER>__<REPO>.git` (blobless; HEAD blobs present). Worktrees at HEAD: `/home/user/src/full/wt/<OWNER>__<REPO>` (git worktrees of the bare clones; do not edit). opentelemetry-operator has no worktree.
- Scripts used: `/home/user/stage0work/` (stats.py, fc.py, build.py, mkmd.py).
