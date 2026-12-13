# Appendix: sources and coverage

What the audit read, how, and how much. This is a read-only audit as of 12–13 Dec 2026: repositories were cloned with full history and read at a fixed head commit; nothing was pushed, posted or run except the auditors' own analysis scripts, which re-implement formulas and never import project code.

## At a glance

| source | count | how it was covered |
|---|---|---|
| Git repositories | 39 (infra 8, research 8, framework 7, lineage-adjacent 7, product 3, historical 3, related 2, infra-metadata 1) | full-history checkouts; per-repo metadata in `stage0/repos.tsv`; split into Stage 1 slices (18 files including gap-fill passes) |
| Documentation files indexed | 37,234 | `stage0/docs-index.tsv` is the coverage checklist; each Stage 1 file reports read fully / skimmed / sampled / not read for its slice (below) |
| External references | 5,179 | `stage0/references.tsv` (papers, URLs, repos, by mention count); central references followed where a mechanism depended on them |
| Agent sessions | 87 (claude_code_cli 52, cowork (MacBook Pro) 27, desktop_app (cloud) 6, channel thread (Uor R4 project; found via search_sessions only) 1, channel session (Uor R4 project; found via search_sessions only) 1) | listed in `stage0/sessions.tsv` (R4-relevant: R4 64, R4 (central) 7, no 4, R4 (likely) 3, infra 2, unknown 2, R4 (tooling) 2, adjacent (math) 1, R4 (infra) 1, unclear 1); 81 per-session notes in `stage2/sessions/` |
| ChatGPT archive (2023–26) | 452 chat titles catalogued on Google Drive | Stage 2 `s2-origin.md`: 30 chats read by user-turn extraction plus keyword grep; about one a month sampled for 2024–25; dense reading for Jan–Apr 2026; several large chats not read (listed in its coverage section below) |
| Older claude.ai project `uor-r4` | 25 knowledge files, 3 chats | Stage 1 `knowledge-bases`: verdict-bearing docs read fully or by section, 12 docs not read (covered via doc 12 or out of scope), all 3 chats read in part (docs `claude/00`–`13e`, 16–25 Sep 2026) |
| Hugging Face, Zenodo, published pages, Drive, Calendar | see the Stage 0 manifest below | titles, ids and gists listed in Stage 0; papers and preprints read by the groups whose mechanisms they describe |

## Repositories

| repository | group | head | commits (all refs) | first → last commit | docs indexed |
|---|---|---|---|---|---|
| Casey-allard/R4 | product | `7252cc3840` | 35 | 2026-12-08 → 2026-12-12 | 1 |
| UOR-Foundation/uor-r4 | product | `55cbc3b24c` | 4901 | 2026-06-09 → 2026-12-12 | 13,130 |
| Casey-allard/lexlean-r4 | product | `fee82f8a21` | 1174 | 2026-10-21 → 2026-12-02 | 1,358 |
| R4-Laboratories/SpiralCore | related | `eae2160e5a` | 1475 | 2026-10-25 → 2026-11-25 | 8,887 |
| Casey-allard/shannon | related | `5f7bb755a7` | 271 | 2026-11-27 → 2026-12-12 | 1,926 |
| Casey-allard/prime-router | historical | `c99589b2ef` | 22 | 2026-05-23 → 2026-05-28 | 3 |
| Casey-allard/AI-Research | historical | `0e8a4f5a29` | 107 | 2026-03-06 → 2026-05-08 | 1,253 |
| Casey-allard/Prime-Analysis | historical | `8a37b28e5f` | 31 | 2026-07-02 → 2026-07-13 | 3,944 |
| UOR-Foundation/uor-matmul | framework | `e295635885` | 215 | 2026-07-24 → 2026-12-11 | 23 |
| UOR-Foundation/uor-framework | framework | `c513e31de4` | 242 | 2026-02-16 → 2026-12-11 | 101 |
| UOR-Foundation/uor-addr | framework | `4ce8ebb0c1` | 122 | 2026-05-12 → 2026-12-10 | 24 |
| UOR-Foundation/UORust | framework | `ce49d41ff6` | 2050 | 2026-11-11 → 2026-12-09 | 155 |
| UOR-Foundation/prismpm | framework | `df42915163` | 4105 | 2026-08-29 → 2026-12-11 | 1,454 |
| UOR-Foundation/lexlean | framework | `8d3ab0a55a` | 4672 | 2026-08-15 → 2026-11-26 | 1,480 |
| UOR-Foundation/prism-devrel | framework | `dbd4e76d13` | 226 | 2026-11-11 → 2026-12-11 | 54 |
| afflom/containers | infra | `b859324443` | 73 | 2026-12-08 → 2026-12-09 | 13 |
| afflom/VerdantUI | infra | `b1bd7ff148` | 340 | 2026-11-24 → 2026-12-06 | 28 |
| afflom/verdant-engine | infra | `8b0e70a799` | 331 | 2026-11-14 → 2026-11-29 | 455 |
| afflom/stitch | infra | `1607d53dfc` | 65 | 2026-11-09 → 2026-11-14 | 80 |
| tinylabscom/mvm | infra | `22a97f5861` | 7034 | 2026-05-07 → 2026-12-08 | 397 |
| afflom/verdant-studio | infra | `9feafc209c` | 665 | 2026-11-23 → 2026-12-08 | 612 |
| afflom/vTensor | infra | `280a1a43a8` | 908 | 2026-07-28 → 2026-11-25 | 162 |
| afflom/vRAM | infra | `f3a121d091` | 53 | 2026-11-23 → 2026-11-24 | 106 |
| open-telemetry/opentelemetry-operator | infra-metadata | `316b75c4a0` | 3487 | 2019-08-28 → 2026-12-12 | 0 |
| afflom/rule30 | research | `cf8b9926c9` | 187 | 2026-10-27 → 2026-11-16 | 196 |
| Hologram-Technologies/Hologram | research | `4a2a365697` | 3177 | 2026-11-20 → 2026-12-13 | 702 |
| UOR-Foundation/foundry | research | `a2fb25db4d` | 1111 | 2026-09-10 → 2026-12-07 | 314 |
| UOR-Foundation/mnist | research | `515f75f9f0` | 44 | 2026-10-13 → 2026-10-14 | 20 |
| UOR-Foundation/f1 | research | `f05853629d` | 1648 | 2026-06-06 → 2026-12-11 | 17 |
| markrnd87-cmd/UOR-ASD-STE100 | research | `4fb58e3b15` | 2 | 2026-12-11 → 2026-12-11 | 2 |
| MythologIQ-Labs-LLC/qortara-logic-plugin | research | `dff5191ea3` | 118 | 2026-11-10 → 2026-12-08 | 60 |
| helixprojectai-code/sigmatics | research | `2a17c22c72` | 29 | 2025-10-21 → 2025-11-07 | 11 |
| R4-Laboratories/uor-r4 | lineage-adjacent | `a291c68736` | 5044 | 2026-06-09 → 2026-12-01 | 18 |
| R4-Laboratories/uor-r4-fork-20261128 | lineage-adjacent | `67b224ffe5` | 3755 | 2026-06-09 → 2026-11-28 | 0 |
| Casey-allard/uor-r4 | lineage-adjacent | `67b224ffe5` | 3762 | 2026-06-09 → 2026-11-28 | 0 |
| Casey-allard/uor-r4-wasm-chat | lineage-adjacent | `5a10305126` | 259 | 2026-08-30 → 2026-09-02 | 15 |
| Casey-allard/angular-routing | lineage-adjacent | `f1e7834aaa` | 7 | 2026-03-29 → 2026-05-09 | 7 |
| afflom/WASM-GEMM-GNAF | lineage-adjacent | `917306fd2b` | 17 | 2026-08-11 → 2026-08-16 | 10 |
| Hologram-Technologies/hologram-compute | lineage-adjacent | `ce754f7af3` | 2066 | 2026-03-05 → 2026-12-12 | 216 |

Documentation files by kind: md 20,275, txt 10,165, lex.tex 4,682, tex 780, result-json 659, pdf 477, report-json 96, mdx 35, special 26, adoc 22, html 15, rst 1.

## Non-repository sources (Stage 0 manifest)

| Source | Items listed | R4/UOR-relevant | Notes |
|---|---|---|---|
| Claude Code sessions (CLI + desktop) | 58 | 49 | 9 Sep → 12 Dec 2026; no older page returned |
| Cowork tasks | 27 | 26 | 19 Aug → 25 Sep 2026 (MacBook Pro bound) |
| Channel sessions (Uor R4 project) | 2 | 2 | not in list_sessions; found only via search_sessions |
| claude.ai project `uor-r4` (claude_proj_011CexBAK6CnhNUZ3fUNdDBD) | 25 files, 3 chats | all | knowledge docs `claude/00`–`13e` (16–25 Sep) |
| Other claude.ai projects | 1 (How to use Claude) | 0 | ignore |
| claude.ai chats (recent_chats) | 13 | 9 | 22 Feb → 2 Dec 2026; list looks incomplete (see failures) |
| Hugging Face (caseyallard) | 9 models, 5 datasets, 0 spaces | all | no org memberships; HOLOGRAMTECH org noted separately |
| Zenodo (Casey's records) | 23 | ~20 | 7 preprints/papers, 15 GitHub source snapshots, 1 software deposit; + SpiralCore (Matthew Wood) |
| Published pages | 20 checked | — | 16 live, 3 x 404, 1 not reachable as page (R4 GitHub Pages) |
| Google Drive | ~160 docs/media + ≥99 chat-export files + 200+ slide JPEGs | most | searches paginated and not exhausted (see failures) |
| Google Calendar | 2 recurring series, 6 one-offs | all | titles/cadence only |

---

### Failures and gaps in source listing

1. **Zenodo**: `curl` to zenodo.org refused by the agent proxy (host not allowed); WebFetch of the API refused (robots disallow); the Zenodo search page scrape returned a validation error. Worked through Firecrawl Alexandria provider `zenodo-org` (search_records, record). Name query total 23, fully listed.
2. **Published pages**: `curl` to every github.io / netlify / ai.studio host refused by the proxy; WebFetch and Firecrawl used instead. `uor-r4.ai.studio` and `/uor-r4/studio/` are JS shells, so only metadata titles were read. 404s: casey-allard.github.io/R4/, hologram-technologies.github.io/holospace/, afflom.github.io/prism-devrel/.
3. **Drive**: every query hit the 100-result page limit with further pages; build-artifact clutter dominates. Listing the chat-export folder by `parentId` returned only 5 rows per page even with pageSize 1000, so its full count was not taken. The slide-JPEG query (200 rows) also has more pages. A later stage should page these out (or ask Casey for the folder names).
4. **Claude Code sessions**: CLI list starts 9 Sep 2026; sessions from Jul–Aug 2026 (seen referenced in chats) are not listed. Channel/thread sessions of the "Uor R4" project are not in `list_sessions`; only 2 surfaced via search. `list_events` gives newest-first, so session opening requests were not captured; `get_session` metadata substituted for 5 central sessions (the 6th, Loopkit, not fetched).
5. **claude.ai chats**: `recent_chats` returned 13 chats and nothing before 22 Feb 2026; chats inside the older `uor-r4` project (3) are not in that list, so the list is not complete.
6. **Hugging Face**: private store subprefixes were listed one level only (sizes not summed). HOLOGRAMTECH ownership not confirmed.
7. **Not attempted**: Gmail, Slack, Notion, Wispr Flow meeting notes (not in the brief).

## Coverage by stage file

Each stage file closes its own slice with a coverage section. They are reproduced here unchanged so a reader can see, for any folder, what was read fully, skimmed, sampled or not read, and why.

### stage1/early-routing-gapfill.md

*Section: 9. Coverage table*

| item | read fully | key sections / scripted | not read | reason |
|---|---|---|---|---|
| DECISIONS.md (209 entries) | ~70 entries (governance, INC-0001…0012, controls, deep math review, 0035–0039 decisions, 0054–0058, course correction, state hardening, all of 0139–0173) | all 209 parsed into Appendix A | INC-0013…0034 and 0040…0134 bodies beyond Decision/Key-read blocks | budget; these are config/artifact listings and operating-point numbers captured in the table |
| CURRENT_DIRECTION.md | first revision, RR-060 diff, final head/Queue Reset/Routes/Mechanistic Reading/Resume Rule | numstat of all 16 revisions | ~950 lines of the final "Latest Update" log (lines ~60–1160) and Canonical Artifacts list | duplicates DECISIONS.md entries in reverse order |
| 25 assigned increments | 25 | — | 0 | — |
| MUDBench (51 indexed docs) | 3 (charter head, README head, GEOMETRIC_ROUTED_PROMPT_ENGINE head) | 2 (PROMPT_ENGINE_EVALUATION_NOTE head, PRIME_TRANSPORT_BACKBONE_NOTE) | ~46 product specs | briefed to purpose/status only |

### stage1/early-routing.md

*Section: 9. Coverage table (docs-index slice: AIR 1,253; AR 7; PR 3; WC 15)*

| folder | docs | read fully | key sections | scripted / sampled | not read | reason / method |
|---|---|---|---|---|---|---|
| AIR `router-research/docs/research/increments/` | 172 (INC-0053 has no file) | 7 (0001, 0060, 0142, 0171, 0172, 0173, 0110 main body) | 10 (0140, 0141, 0144, 0147, 0160, 0162, 0163, 0165, 0168, 0169 via tracker) | all 172 parsed by `inc_table.py` (Appendix A) | 0 | direction changers 0011, 0026, 0050, 0054–0059, 0063–0065, 0097, 0099, 0135–0139, 0145–0146, 0148, 0155–0156, 0166–0167, 0170 known only via KILL_LIST_TRACKER/LEARNED_KNOWLEDGE summaries and the script extract — not read in full (budget) |
| AIR `docs/research/prime_transport_*` + `router_native*` | 271 | 3 (canonical_framework, vs_angular_hopf_head_to_head, routing_decision) | 7 (router_native demo, design_synthesis_v1, reintegration_v1, r4_restoration, r4_retest, carrier_vs_computation, train_free) | all 271 tabulated by `pt_table.py` (Appendix B) | ~260 beyond the excerpt | versioned series (v1…v33) of near-identical structure |
| AIR other `docs/research/*.md` | 37 | 3 (KILL_LIST_TRACKER, LEARNED_KNOWLEDGE, MATH_CONTRACT) | 0 | — | 34 (CURRENT_DIRECTION 92 KB, OPEN_QUESTIONS, ACTIVE_STATE, PAPER_SKELETON, PUBLICATION_*, MATH_REVIEW_*, CTRL_0001–0003 …) | budget; content summarised in tracker/LEARNED_KNOWLEDGE |
| AIR `docs/governance/` | 267 | 0 | 0 | 0 | 267 | auto-generated gate notes per run |
| AIR `docs/reports/` | 94 | 0 | 0 | 0 | 94 | per-increment reports that duplicate INC files |
| AIR `docs/DECISIONS.md` | 1 (245 KB) | 0 | 0 | 0 | 1 | budget; decisions taken from INC files and commits instead |
| AIR other `docs/*` (agents, context, contracts, pipelines, program, routes, PROJECT_CONTEXT …) | 44 | 0 | 1 (PROJECT_CONTEXT) | 0 | 43 | agent/process scaffolding |
| AIR `router-research/*.md` (theory corpus, EVIDENCE_SUMMARY …) | 25 | 0 | 0 | 0 | 25 | equations consolidated in MATH_CONTRACT (read) |
| AIR `router-research/papers`, `results` | 13 | 0 | 0 | 3 results JSONs read (not in index) | 13 | |
| AIR `ai-router/paper1_*` (9 rebuild folders) | ~180 tex/md | 1 equivalent (AR `release_bundle/main.tex`, final) | 0 | 0 | ~179 | successive rebuilds of the same paper |
| AIR `ai-router/preprints` | 29 (incl. jpg/png/docx) | 0 | 9 PDFs (title/abstract/claims) | all PDFs converted with pdftotext; explainers sampled (v3, Document1) | images, docx | explainers are restatements |
| AIR `ai-router/submit`, root notes (`claims_to_evidence_table.md`, `paper1_*.md`, AGENTS, CLAUDE) | 23 | 0 | 0 | 0 | 23 | duplicates / agent instructions |
| AIR `deepermath` | 5 | 0 | 2 PDFs (Zenodo 20045543, 20091456) | 2 PDFs titles only | 1 md (7.md) | |
| AIR root (`prime_research_summary.md`, notes, prompt_contract_v1–4, PROJECT_MAP, README, dependancys, main.pdf, 1608.04200v2.pdf) | ~35 | 1 (prime_research_summary) | 0 | 0 | ~34 | short CSV notes / external paper |
| AIR `MUDBench` | 51 | 0 | 0 | listing only | 51 | outside emphasis; MUDBench is its own thread |
| AIR `SkyNetwork-MUDBench Proposal` | 3 | 0 | 0 | listing | 3 | business proposal |
| AIR `ramsey` | 8 | 0 | 0 | 0 | 8 | unrelated (Ramsey numbers) |
| AR (angular-routing) | 7 | 2 (README, bundle README) | 3 (main.pdf/tex, final.pdf) | — | 1 (zip) | |
| PR (prime-router) | 3 | 1 (README) | 2 (report .md/.pdf: theorem, Table 6, Table 8, §6) | code read at cited lines | 0 | |
| WC (uor-r4-wasm-chat) | 15 | 1 (GEOMETRIC_MATHEMATICS) | 2 (README, RESEARCH_PAPER) | benchmark JSON + producer read | 12 (ARCHITECTURE, API_REFERENCE, harness, server, pkg README dup, figures, paper tex/pdf, skill file) | product docs |

Approximate totals over 1,278 indexed docs: read fully ≈ 19; key sections ≈ 40; scripted/tabulated ≈ 445 (both appendices); not read ≈ 770 (mostly generated gate notes, per-increment reports, paper rebuilds, MUDBench).

### stage1/hologram-research.md

*Section: 9. Coverage*

Slice size 1,187 indexed docs (Hologram 702, hologram-compute 216, rule30 196, qortara 60, sigmatics 11, STE100 2). The R4-relevant content of Hologram is mostly *code and commit messages*, not indexed docs; the 91 trial commit bodies were read in full and the trial code read at both main and branch head.

| Repo / folder | Indexed | Read fully | Skimmed / grep-sampled | Not read | Reason for not read |
| --- | --- | --- | --- | --- | --- |
| Hologram (root) | 13 | 1 (README) | 2 (AGENTS, cursor prompts by grep) | 10 | template/governance boilerplate |
| Hologram kernels-trial (+ branch-only `engine/`, bridge, tools, workflow) | 25 (+~120 unindexed) | 8 (DotI4, Proofs.DotI4, Softmax, SoftmaxProofs head, lexlean.toml, r4-kernels, r4-kernels-wasm, differential.mjs) + r4-engine lib/config/state, transformers.mjs, engine/README, bridge compute/exact, workflow (849 lines, scanned) | 17 (rest via 91 commit bodies) | 0 | — |
| Hologram docs/ | 67 | 1 (Q-COMPUTE §1–2, §5.1) | 4 (HOLOHUB-WORDS, STRUCTURAL-ADDRESS, AGENTS-INSIDE, CURSOR-PARITY by grep) | 62 | IDE/product docs (Cursor parity, Kubernetes, speech, Tauri, GitHub apps); grep for qwen/bitnet/R4/holohub/engine found no other model content |
| Hologram feature apps (agent, app, hub, runtime, names, net, ui, voice, way, words, work, fleet, home, skill, shell, plugins, dashboard, deploy, mcp, payments, bench, desktop-tauri, features, tools) | 524 | 0 | ~12 by grep (agent/BRIEF, agent/model/ids.toml, hub dashboard Page.lex.tex, ui AiSettings) | ~512 | Prism app models and READMEs of IDE features; grepped for model/R4/holohub terms only |
| Hologram */.agents, */.claude | 100 | 0 | 100 checked by md5: 10 unique files × 10 identical copies | — | Prism skill references, duplicated |
| hologram-compute root | 5 | 0 | README (LUT, matmul, quant sections fully) | 4 | CONFORMANCE/VERIFICATION/CHANGELOG/BENCHMARKS (numbers taken via Q-COMPUTE's citations) |
| hologram-compute specs/plans | 41 | 1 (077 §5 item 6) | 2 (008, 006) + titles of all | 38 | engine-internal sprint plans |
| hologram-compute specs/adrs, docs, specs/docs | 41 | 1 (docs/numerics/w8a8.md relevant §) | 4 (ADR-043, hologram-ai-handoff, transformer-benchmark-spec, lut-ring.mdx) | 36 | architecture ADRs unrelated to quantization |
| hologram-compute specs/holospaces, refactor, archived-sprints, prompts, SPRINT | 77 | 0 | titles only | 77 | arc42 substrate/container specs; no ML content (Nov–Dec work is LexLean Linux units) |
| hologram-compute crates, sdk, site, spaces, vv, api, features, .github | 52 | 0 | vv/kernel README head; code read for quant_tier.rs, dtype_id.rs | ~50 | per-crate READMEs |
| rule30 | 196 | 1 (README head) | frontier.toml (scripted counts + head), STRATEGY.md (outline, §§Pipeline–UOR invariants), engine.py docstring, Engine.lex.tex learn rules, engine.toml (scripted) | ~190 | 162 `rule30-api/src/*.lex.tex` (LexLean API modules) and paper/kit TeX mirrors: mathematics of Rule 30, outside the model programme |
| sigmatics | 11 | 1 (formal spec §1–4) | README, CSV (scripted) | 9 | field guide, posters, parser test vectors |
| qortara-logic-plugin | 60 | 0 | README, skill/reference names | 59 | closed-engine product docs |
| UOR-ASD-STE100 | 2 | 0 | README §1–2, `prismRepoFiles.ts` grep | 1 | — |
| holohub.io | — | home + /app (scrape) | — | — | — |
| HF HOLOGRAMTECH | 17 models, 4 spaces | 2 cards (q-ternary-bonsai-1.7b, q-bitnet-2b) | 4 repo details; full listing | 13 cards | names/tags show base models; no R4/UOR content expected |

Not reached: CI run logs of `r4-kernel-lift.yml` (GitHub API 403 for this session), so every trial result is a commit-message claim except where code makes the claim true by construction.

### stage1/infra.md

*Section: 9. Coverage table (docs-index slice: 1,853 files)*

"Read" = read in full or all sections relevant to mechanisms; "skimmed" = headings and key passages; "sampled" = a few files opened, the rest characterized by name/script; "not read" with reason.

| Repo | Folder (files) | Read | Skimmed | Sampled | Not read / reason |
|---|---|---|---|---|---|
| verdant-studio (612) | root docs (10) | README | AGENTS/CLAUDE/CONFORMANCE (names) | — | 7 governance boilerplate (template policy files shared across repos) |
| | docs/ (6) | owner-decisions.md, verdant-studio-plan.md (first sections) | — | — | catalog.md, matrix.md, model.md, README: generated views of registers |
| | app/src (530; 463 Catalog `.lex.tex`) | — | — | names listed; Catalog characterized by script | standard encodings (Apple HIG, ACES…) irrelevant to R4 |
| | authorities, studio, stdlib, certified-*, readers, skills, forge, features (66) | — | certified lib.rs size/hash | — | 66: pinned third-party standards, generated code, agent skills |
| verdant-engine (455) | root docs (9) | README | — | — | CONFORMANCE/ENGINE-VERIFICATION/AGENTS: generated or policy |
| | model/charter.md (1) | — | headings | — | body: product governance, not mechanisms |
| | app/src (72) | F64Quotient (head), Tensor (kernel/LOD specs) | — | file list | 70 other models: names only |
| | generated/tensor-execution (240), tensor-quotient (81), tensor-encoding (39) | result.json ×3, quotient-kernel.lock | 1 certificate (R4.lex.tex) | package list scripted | ~355 near-identical certificate `.lex.tex`; characterized by script (roots, statuses, axioms) |
| | site/docs, identity, frame, templates, tests, features (13) | identity/PROTOCOL.md (first sections) | — | — | site docs: DevRel pages |
| VerdantUI (28) | root (4) | CHANGELOG (head) | CONFORMANCE (grep) | — | AGENTS, VERIFICATION: policy |
| | docs (3), features (2) | owner-decisions.md; github-removal-checklist.md (head) | — | — | product-lifecycle.md, paired-chat-push.md: messaging product |
| | app/src (19 `.lex.tex`) | — | — | — | Prism models of the messaging product |
| vTensor (162) | root (9) | README (first ~300 lines), BURNDOWN (head) | — | — | VERIFICATION/CONFORMANCE/TEMPLATE-*: policy and generated |
| | app/src (46) | — | — | names | GGML op models; behaviour covered via README evidence table |
| | generated/* (106) | — | — | — | certificate trees like VE's; not opened |
| | identity, crates, frame, features (5) | — | — | — | same Prism-id/frame boilerplate as VE |
| vRAM (106) | root (10) | README | — | — | policy files |
| | device/*.md (4), docs (5) | DESIGN, CAPACITY (first 60 lines), OPTIMIZER (first 50) | device-verification.md (sections list + VR-28…31), README | — | brand.md, product-presentation.md, model-facets.md |
| | device/proof (48) | runtime/Laws.lean | — | proof tree listed | certificate bundles |
| | app/src (37) | — | — | names | policy models |
| containers (13) | root (2), media (10), platform (1) | README; media/uor-containers.md (head); otel.md | object-space-resolver.md (grep) | SPECIFICATION.md (grep) | access-control, client, distribution, guest-network, namespace, release-authority, run (spec sections duplicated in SPECIFICATION.md) |
| stitch (80) | root, docs (27), product (1) | README; uor-primitives (first 60 lines); vendor-provenance (first 80); legacy-benchmarks (tables); prism-id; THIRD_PARTY_NOTICES | channel-flow, relay-framing, prism-id-threat-model, guest-browser-qualification, native-build-diagnosis (heads) | — | 15 docs: operator/reader experience, dns-client, recovery, lifecycle, standards, browser-authority, etc. |
| | app/src (39) | — | Fragments.lex.tex | names | Stitch/Product models |
| | docs/evidence (14 txt), tests/browser (1) | — | — | — | run logs |
| tinylabscom/mvm (397) | root (6) | README (first 80 lines) | CHANGELOG (grep UOR) | — | AGENTS/CLAUDE/GEMINI/SECURITY |
| | specs/adrs (18) | — | 049, 057 (heads), 062 §8 | list | 15 ADRs: security posture, builders, mailbox internals |
| | specs/contracts (33) | — | studio-telemetry, host-interface (heads) | list | 31 contracts |
| | .trail/learnings (43) | — | — | names; 1 opened | session notes (ops) |
| | public/src (175), crates/*, examples, nix, xtask, tests, web (122) | — | workload_address.rs (code) | — | product website and per-crate READMEs: native VMM internals irrelevant to R4 |
| opentelemetry-operator | (metadata only) | — | — | — | grep of R4 and U4 for references (none) |

Totals (approx.): read ≈ 40; skimmed ≈ 30; sampled/characterized by script ≈ 1,280 (certificate trees, catalogs, model files by name); not read ≈ 500 (mostly mvm website/crates, policy boilerplate, product-model `.lex.tex`).

### stage1/knowledge-bases.md

*Section: 9. Coverage*

| Item | Count | Read fully | Skimmed / targeted | Not read | Notes |
|---|---|---|---|---|---|
| claude.ai `uor-r4` docs | 25 | 00, 12 (most), 04 §1–6 | 01 (headings), 02 (headings), 03 §0, §2, §3; 05 lessons; 06 §2, §5, §8; 08 §1–4, §6; 12a §1; 12b §0, §4; 12e bottom line, tables; 13 §0–1 | 07, 09, 10, 11, 12c, 12d (covered via 12 §4), 12f, 13a–13e | fetched whole to disk; budget limited deep reads to the verdict-bearing sections; unread ones are source/red-team/tooling docs whose conclusions 12/13 incorporate |
| claude.ai project chats | 3 | 99f21db4 (2 msgs) | b325bc6e (last 4 of 13), dff0ff6e (3 of 4) | — | |
| Zenodo papers | 7 | Z5, Z7 abstract | Z1 (abstract, key numbers), Z2, Z4 (via doc 06), Z6 (§2, §6) | Z3 (no local copy; doc 06 + metadata only) | |
| Google Drive | ~4 targeted items | — | — | Research Diagnosis docx (10 Nov), Flom Atlas/LexLean docs (21 & 23 Oct), Aug audit/roadmap, chat-export archive | ran out of budget; titles/ids recorded below for a follow-up pass; earliest-history (2023–2026) timeline therefore NOT built from primary chat exports |
| Recent chats | 1 excerpt | — | "Understanding NANDA" excerpt, "JEPA and matrix multiplication" summary | others in sources.md | |

Drive ids for follow-up: `1quNN9Q-vzACcbTeUiklhjbEW179ZK50J` (UOR_R4_Research_Diagnosis_and_Lawful_Experiments.docx, 10 Nov), `1emYMyRFbu72PZdupxTZg7tS9MbGboySfg_gtEvkZSDU` (Transport-Optimal Inference with LexLean and the UOR Atlas, Flom, 21 Oct), `1fWoTxmJ4uOtqy7U8stLpVs9LjweL5nWQ` (Meaning Over the UOR Atlas and Intent in PrismPM, Flom, 23 Oct); slide set "The_High_Dimensional_Atlas" (21 JPEGs, Jul). A query for chat files created before Jun 2025 returned nothing; the chat-export folder must be located by folder id.

### stage1/lexlean-r4.md

*Section: 9. Coverage table (stage0 `docs-index.tsv` slice: 1,358 entries)*

| Folder (kind) | Items | Read fully | Skimmed | Scripted / sampled | Not read | Notes |
|---|---|---|---|---|---|---|
| top-level `*.md` | 9 | 3 (README, GAP_ANALYSIS, AGENTS) | 2 (OVERHAUL-VERIFICATION, TEST_READY) | 0 | 4 (CONFORMANCE, VERIFICATION, TEMPLATE-CONTRACT, TEMPLATE-VERIFICATION) | CONFORMANCE is generated from `model/ids.toml`, which was parsed; the TEMPLATE-* and VERIFICATION files are byte-locked template policy |
| `docs/*.md` | 31 | 1 (GEOMETRY) | 12 (OBJECTIVE, BINDER, ADMISSION, ROUTE, LEARNING, FLOCK, PREDICTION, EVIDENCE, UPSTREAM, BLAKE3 by grep, CONTINUATION lines 1–260 plus outline, ARCHITECTURE_OVERHAUL headings) | 0 | 18 (HASH, HASH-WIRE, HASH-NAT, OBJECT, WORDS, TOKENIZER, TOKENIZER-KERNEL, JSON, JSON-NUMBER, SNAPSHOT-JSON, SNAPSHOT_PARAMETERS, CODEBOOK-WORDS, CONFIGURATION, ENGINE, GEOMETRY-VERIFICATION, ATTESTATION, LANGUAGE-MIGRATION, VERIFICATION) | Unread docs cover infrastructure slices whose control counts were scripted; time budget |
| `docs/specs` | 26 | 0 | 3 (lexlean-r4-design first 80 lines, evidence-design, codebook-design by grep) | 0 | 23 | Specs of slices; the slices themselves were scripted |
| `docs/plans` | 5 | 0 | 2 (2026-11-10 head; 2026-11-14 headings) | 0 | 3 (2026-10-21 plan 84 KB, 2026-10-26 memory observation, 2026-11-13) | — |
| `docs/superpowers` | 5 | 0 | 1 (2026-11-20 roadmap head) | 0 | 4 | Wave plans; content duplicated in commit history |
| `docs/audit` | 2 | 0 | 1 (2026-11-14 architecture audit, first 120 lines) | 0 | 1 (v12 verification) | v12 numbers taken from the receipt JSON instead |
| `docs/reports` | 1 | 0 | 1 (headings) | 0 | 0 | 500B report |
| `docs/continuation` txt | 326 | 0 | 0 | 326 classified by `inventory.json` (311 json receipts/proposals, 6 mjs, 3 md, 2 txt, 1 lean, 1 toml; purposes: 307 raw text/receipt, 11 plan, 6 inert source) | 326 contents | Hash-named, gzip/inert historical archives of the Oct proof campaign; READMEs say "inert historical provenance" |
| `docs/continuation` md | 38 | 4 (product-, earlier-, large-history READMEs; 2026-10-26 draft-disposition) | 0 | 0 | 34 | Per-run RESULTS pages; their headline numbers are summarised in CONTINUATION, which was read |
| `docs/continuation` lex.tex | 19 | 0 | 0 | 19 parsed (462 theorems) | 0 | — |
| `docs/continuation` json | 2 | 0 | 0 | 0 | 2 | — |
| `src/R4` lex.tex | 183 | 2 (Configuration head, RatchetGen87) | 8 (definition lists) | 183 parsed | 0 | — |
| `tests/lexlean` lex.tex | 332 | 1 (RatchetGen87Controls) | 2 (Admission sample, FrontierTheorems F378) | 332 parsed | 0 | — |
| `tests/fixtures` lex.tex | 251 | 0 | 0 | 251 parsed (826 theorems; quantified listed) | 0 | — |
| `tests/fixtures` md | 124 | 0 | 0 | 0 | 124 | Per-fixture RESULTS/README of the Object/BLAKE3 campaign. Fixture types (53 dirs): object 25, blake3 10, object257 7, hash 3, snapshot 2, language 2, tokenizer/prediction/evidence/codebook 1 each. Files: 1,918 json, 583 tex, 125 md, 82 toml, 70 mjs, 65 gz, 63 lock, 58 lean, 35 py (`derive-expected.py` per BLAKE3 round), 8 rs |
| `tests/e2e`, `relay`, `gpu`, `features` README | 4 | 0 | 1 (gpu README §1–3) | 0 | 3 | e2e harness names listed (42 files) |

Non-doc items covered beyond the index: 8 GPU receipts (all fields dumped), `gpu/served-s1.header.json`, `gpu/weights/manifest.json`, `model/ids.toml`, `model/ratchet.toml`, `frontier.toml` (claim counts, tail), `.github/workflows/engine.yml`, key Rust modules (headers and targeted ranges), branches `wasm-v13-foundry` and `weights-*` (ls-tree). **Not covered:** `CONFORMANCE.md` body; most `xtask/src/*.rs` (only engine.rs and dual_surface_ratchet.rs ranges read); `crates/wasm/src/assistant.rs`, `api.rs`, `wasm_ast_eval.rs`, `otel.rs` bodies; `public/app.js` beyond defaults; the GitHub Actions run history (API refused).

### stage1/prime-analysis.md

*Section: 9. Coverage table (docs-index slice: 3,944 files)*

"Other-repo copy" = byte-identical to a file in AI-Research, prime-router, angular-routing, uor-framework or uor-addr checkouts (classified by hash, not re-read; owned by those groups).

| Folder | Total | Other-repo copy | Intra dup | Unique | Read fully | Skimmed / extracted | Sampled | Not read (reason) |
|---|---|---|---|---|---|---|---|---|
| `research/*.md` top + README | 32 | 0 | 0 | 32 | 9 (routing ×3, H4×H4, W(3,3), spec, roadmap, synthesis, topological rh) | 23 (all, scripted claim extraction; mostly overlapping NotebookLM guides) | — | 0 |
| `research/*.csv` (not in index) | 2 | — | — | 2 | 2 | — | — | — |
| `research/slides` | 37 | 0 | 0 | 37 | 37 (image wrappers; 6 slide images viewed) | — | — | remaining ~690 slide JPGs (not docs) |
| `ai-benchmarking/agent-world-models` | 10 | 0 | 0 | 10 | 7 (handoff, protocol, tree, chronicle, 2 histories, README) | 1 (FOUR_SUBAGENT_PAPER) | — | 2 (UAR review PDF, cloud-architect doc: unrelated to primes) |
| `ai-benchmarking/mudbench-*` | 55 | 54 | 1 | 0 | — | — | — | 55 (AI-Research copies) |
| `published-manuscripts/authored-papers` | 45 | 31 | 3 | 11 | 2 (iso_symmetry_preprint, Riemannian md) | 4 (TOE.tex, golden_harmonics_summary.tex, main.tex, riemannian_complex_euclidean.tex) | — | 31 copies; Twin-prime PDF and figure PDFs (first page only) |
| `published-manuscripts/research-history-exports` | 23 | 10 | 0 | 13 | 1 (refocused RH paper, intro) | 13 PDFs (title/abstract extraction; 2 abstracts read in full), dependancys.md header, deep-research-report outline | — | 2409.12990 (third-party) |
| `published-manuscripts/universal-closure-preprint` | 3 | 1 | 0 | 2 | 1 (document.tex abstract + §6) | — | — | PDF build |
| `published-manuscripts` top | 4 | 0 | 2 | 2 | 4 | — | — | — |
| `routing-infrastructure/ai-router` | 1,153 | 1,145 | 1 | 7 | 7 (README, router-research README/AGENTS/DECISIONS/PLAN/PROJECT_CONTEXT/IMPLEMENT) | — | — | 1,145 copies (AI-Research group) |
| `routing-infrastructure/r4-prime-router-wasm` | 109 | 86 | 0 | 23 | 1 (README) + `src/lib.rs` code read | 22 UOR standards snapshots (titles only) | — | 86 copies of UOR-Framework/uor-addr (uor-framework group) |
| `TM/prime-number-theory` | 903 | 874 | 3 | 26 | 2 (README, Mersenne preprint) | 6 PDFs (first pages), `scripts/primes.py`, `attempts/*` headers | — | 874 AI-Research copies; duplicate Prime_Emergence (1)…(5) PDFs |
| `TM/formal-math-lean/output` | 1,182 | 0 | 18 | 1,164 | 8 (final attempt, closure audit, blocker status, a1 note, conjecture_r4, channel ablation, explicit-formula ×5) | all, scripted gate tally | ~1 per family across 60 families | rest of the 1,182 (near-identical generated reports; family exemplars read) |
| `TM/formal-math-lean/external` | 227 | 0 | 85 | 142 | 3 (Lean-RH README, riemann README, RH_PROOF_ROADMAP head) | — | — | ~220 third-party manuscript/backup copies (Washburn) |
| `TM/formal-math-lean` data/formal/vendor | 14 | 0 | 0 | 14 | 1 (formal/lean/README) | 12 arXiv-scan notes (titles) | — | vendor README |
| `TM/geometric-routing-hopf` | 82 | 64 | 1 | 17 | 3 (Prime R4 Router Research Report §1–8, Hex Hashing PDF, prompt engine) | 6 PDFs (first page + dates), 3 UMHT tex abstracts | — | 64 MUDBench/AI-Research copies; 5 personal/unrelated PDFs (yoga nidra, CIA RDP, bivacuum, TPCP2024, IMG scan) |
| `TM/golden-harmonics` | 29 | 0 | 6 | 23 | — | 3 PDFs (first page + dates), `sh.py` | — | ~20 PDFs (ChatGPT transcripts, third-party papers: no routing or prime result) |
| `TM/theoretical-physics-uor` | 24 | 0 | 11 | 13 | 1 (UOR at Layer2) | 1 (UOR-ADDR-1 vs Voudons, first page) | — | 22 (physics speculation, duplicates, a provisional-patent PDF and concept notes not needed for the number-theory slice; flagged for the UOR-ecosystem group) |
| `TM/ramsey-divisor-study` | 9 | 8 | 0 | 1 | 1 (README) | — | — | 8 AI-Research copies |
| `TM` top | 1 | 0 | 0 | 1 | 1 | — | — | — |

Totals: 3,944 docs; 2,273 other-repo copies (classified, not re-read); 131 intra duplicates; 1,540 unique, of which ≈ 95 read fully, ≈ 70 skimmed/extracted, the 1,182 formal-math-lean reports scripted + family-sampled, and ≈ 190 unique files not read (third-party papers, personal documents, golden-harmonics/physics PDFs, Washburn backups), each with the reason above.

### stage1/prism-lexlean.md

*Section: 9. Coverage table (against stage0 `docs-index.tsv`)*

Legend: R = read fully, S = skimmed (headers, summaries, measurement tables), C = characterised by script/listing (counts, declaration names, proof-form classification), N = not read.

**UOR-Foundation/lexlean — 1,480 docs (1,192 `.lex.tex`, 224 `.tex`, 54 `.md`, 10 result JSON)**

| Folder | Docs | R | S | C | N | Notes |
|---|---:|---:|---:|---:|---:|---|
| top-level (README, SPEC, VERIFICATION, CONFORMANCE, CHANGELOG, ERRORS, AGENTS…) | ~10 | 1 (README) | 2 (SPEC §17.17 + section index, CHANGELOG headings) | — | ~7 | SPEC 1.03 MB, VERIFICATION 0.99 MB, CONFORMANCE 0.26 MB: generated/normative registers, sampled only via README capability table |
| tests/negative | 345 | 0 | 0 | 345 | 0 | one-diagnostic refusal fixtures; characterised by directory names (e.g. `native-decide`, `raw-lean-declaration`, `atlas-level-conflation`) |
| bootstrap/expected | 236 | 0 | 0 | 236 | 0 | generated (155.7 MB): modules, maps, coverage, 65 preservation certificates R0–R64, `compiler-input.json`, `process.json`; sizes listed by script |
| examples/uor-atlas (src 86 + expected 86 + 2 md) | 174 | 2 (README, MIGRATION) | 3 rendered modules sampled (Scales.tex S37/S38/S43, CensusComplete.tex T22) | 172 | 0 | all 86 sources parsed by `atlas_decls.py`; handwritten predecessor (67 Lean files at 599ec9552, not in docs-index) read via module headers and targeted sections |
| examples/production-coverage | 157 | 0 | 0 | 157 | 0 | generated production probes; included in theorem classification |
| stdlib/expected | 136 | 0 | 0 | 136 | 0 | generated; classified |
| examples/models | 46 | 2 (README, Recognizer.lex.tex) | 0 | 44 | 0 | |
| examples/reasoning, helpdesk, production, semantic-1.1, small examples | ~170 | 0 | README table | all | 0 | classified via expected Lean |
| compiler/src, compiler/expected, compiler/proofs | 73 | 0 | 1 (library.toml) | 73 | 0 | proof library declaration counts by regex |
| bootstrap/src + bootstrap/*.md | 36 | 1 (README head) | 1 (PERFORMANCE.md tables) | 34 | 0 | |
| language/preservation-1.2, runtime-1.2, rust-runtime-1.2 | 26 | 0 | 0 | 26 | 0 | declaration/policy counts |
| docs/proposals | 5 | 0 | 5 (summary, decision table, measurement sections) | 0 | 0 | |
| tests/* other (fixtures, tooling, packages, preservation-certificates…) | ~40 | 0 | 0 | 0 | ~40 | conformance fixtures; not needed for mechanisms |
| stdlib/src | 10 | 0 | 0 | 10 | 0 | |

**UOR-Foundation/prismpm — 1,454 docs (775 `.md`, 598 `.lex.tex`, 60 `.tex`)**

| Folder | Docs | R | S | C | N | Notes |
|---|---:|---:|---:|---:|---:|---|
| standards/oracles | 463 | 0 | 0 | 463 | 0 | third-party standards (SPDX 289, OpenID suite 88, in-toto 28, CloudEvents 20, OCI 19, AsyncAPI 16, …); characterised via `standards.lock` (47 authorities) |
| tests/golden | 175 | 0 | 0 | 175 | 0 | generated stdlib build goldens; Lean classified |
| stdlib/src | 151 | 0 | 0 | 151 | 0 | proof-form counts |
| tests/fixtures, tests/negative, tests/browser-* | ~280 | 0 | 0 | listing | ~280 | fixture corpora; not read |
| sdk/npm | 116 | 1 (prism-code README head) | 0 | 0 | 115 | package docs/changelogs not needed beyond README |
| docs/proposals | 64 | 0 | 9 (632 + RESULTS, canonical-serverless-build, fast-verified-builds, 266, 269, lovable study, …) | 0 | 55 | titles listed in report; remaining are product/packaging designs |
| docs/adr | 20 | 0 | 3 (007, 017, list) | 17 titles | 0 | |
| docs/site, docs/release | ~40 | 0 | 0 | 0 | ~40 | generated site pages |
| prism-factory | ~20 | 1 (README head) | 0 | 0 | ~19 | |
| top-level (README, RELEASE-STATUS, SPEC, AGENTS, …) | ~20 | 1 (README) | 1 (RELEASE-STATUS first 60 lines) | 0 | ~18 | SPEC 379 KB not read |
| examples, skills, bindings, factory, scripts, others | ~100 | 0 | 0 | 0 | ~100 | not needed for R4-relevant mechanisms |

**UOR-Foundation/foundry — 314 docs (173 `.lex.tex`, 140 `.md`)**

| Folder | Docs | R | S | C | N | Notes |
|---|---:|---:|---:|---:|---:|---|
| verification | 95 | 1 (mcp-agent-bridge head) | 1 (semantic-routing-model) | 95 names listed | ~93 | per-feature evidence notes; titles listed |
| v2/serverless-prove | 59 | 0 | 1 (REPORT) | 0 | 58 | |
| app/src | 49 | 0 | 3 (PrismR4, PrismR4Proofs, ToolGrant/Proofs) | 49 (proof forms) | 0 | |
| v2/hosted-check, reuse, probe-payment, in-tab-*, build-speed, loop, probe | ~70 | 0 | 3 (v2 README, in-tab-kernel REPORT, ELABORATOR head, build-speed head) | 0 | ~67 | |
| studio (README, src, tools, telemetry, shell, experience) | ~30 | 0 | 1 (README) | src listed | ~29 | |
| top-level (README, CONFORMANCE, TEMPLATE-*, AGENTS…) | ~10 | 1 (README) | 0 | 0 | ~9 | |

Approximate totals: of 3,248 slice docs, ~10 read fully, ~35 skimmed, ~2,500 characterised by script, ~700 not read (fixtures, third-party/generated site pages, product proposals unrelated to R4). Generated expected outputs were never read line by line, per the brief.

### stage1/r4.md

*Section: 9. Coverage*

| Item | Count | Read fully | Skimmed / grepped | Not read | Notes |
|---|---|---|---|---|---|
| docs-index slice (uor-r4-native/README.md) | 1 | 0 | 0 | 1 | Only doc in repo; claims superseded by session logs (budget). |
| Commits | 35 | 35 messages + stats | 8 model commits via `git show`/grep | – | |
| uor-r4-core lib.rs, model.rs | 2 | forward path, versions, Hopf/SH/router/readout sections | rest | – | |
| uor-r4-cuda-train (gate1.rs, .cu, driver, main) | 5 | – | grepped (rotor, params) | bodies | |
| uor-r4-cpu-serve | 2 | – | via session logs | code | |
| run_gate*.sh | 6 | – | via session (steps relayed) | – | |
| scripts/*.py | 2 | headers, quantizer | function list | bodies | |
| src/engine/*.ts (≈70 files) | – | – | headers of d11Runtime, convertedUorR4Model, ternaryCore; names | most | Studio engines out of native-line focus |
| src/components, server.ts, server/, public/ | – | – | file list, commit messages | code | UI/infra |
| Session pages | 38 (≈2.1 MB text) | all human turns; 90 assistant reports by script digest | tool results by grep | events before 12-08 16:14 (summaries only) | raw saved in /home/user/scripts/r4/session |

### stage1/r4labs-fork.md

*Section: 9. Coverage*

| Folder / set | Items | Read fully | Skimmed | Not read | Notes |
|---|---:|---:|---:|---:|---|
| docs-index slice (branch-only docs) | 18 | 18 | 0 | 0 | 13 ncq REPORTs, chatgpt ORDER+REPORT, codex-4421 ORDER/SHEET/DECISION |
| Branches | 26 | 26 (ledger) | — | — | log + landed test for all; docs of landed branches left to uor-r4 group |
| read-binding-hinge commit messages | 298 | ~20 bodies | 298 subjects | — | content in UOR #4381 |
| orderfree-client-state-21 commit messages | 368 | 0 bodies | 368 subjects (sampled) | — | content in UOR #4139; summarised from PR #7 |
| PRs | 109 | ~22 bodies (excerpts) | 109 titles/states | — | via Firecrawl GitHub provider |
| Issues | 166 | 1 (#24 header) | 166 titles | 165 bodies | copies of UOR issues; owned by uor-r4 group |
| Casey-allard/uor-r4, uor-r4-fork-20261128 | 2 repos | diff only | — | — | only gh-pages builds + June copilot branch differ |

### stage1/spiralcore.md

*Section: 9. Coverage*

docs-index slice: SpiralCore 8,887; shannon 1,926.

| Folder | Count | Read fully | Skimmed (title + opening + status lines, scripted `heads.py`) | Sampled | Not read | Notes |
|---|---:|---:|---:|---:|---:|---|
| SC root (README, PROVENANCE, AGENTS, LICENSING, CONTRIBUTING) | 5 | 3 | 2 | — | 0 | |
| SC docs/network | 8,608 | 3 (`optimization-ledger.md` head + table, `broad-wan` head, `cpu-conscious` via evidence) | ~60 top-level result/decision docs by title | ~8 evidence READMEs/JSON spot-checked (2049 checkpoint, cpu-conscious analysis) | ~8,540 raw evidence files | Scripted census (`net.tsv`): 7,519 txt (receipts: tcpdump stats, build/rustc identities, plans, run ids), 601 md, 408 json; 126 evidence dirs dated 28 Oct–25 Nov; per-folder counts/bytes computed. Raw logs not read individually: near-identical receipts; headline numbers cross-checked in 3 places. |
| SC docs (non-network: specs 44, plans 58, api 18, labs 13, loop 13, harness 3, research 3, mechanisms 2, geometry 1, other 5) | 160 | 8 (geometry, both mechanisms, spiralcore-v1 parts, shared-runtime spec, K16, M6 head, ari plan) | 152 | — | 0 | |
| SC archive (labs 50, history 8, catalog, mechanisms) | 60 | 3 (live review, independent review §0, attention record headers) | 57 | — | 0 | |
| SC projects/spiralcore | 23 | 2 (README, PROTOTYPE_RESULTS parts) | 21 | — | 0 | |
| SC crates docs | 13 | 2 (object-store README, PROTOCOL) | 11 | — | 0 | Code read: `spiralcore_operator.rs` (key ranges), `discrete.cu` header/kernel list, `build.rs` ranges, `spiralcore_fbs.rs` header |
| SC tools | 8 | 0 | 8 | — | 0 | |
| SC references (PDFs) | 10 | 0 | 2 (first page: Johnson 2025, Test6) | — | 8 | PySR, Maxwell-demon, Dedekind, WOOT PDFs: external background, not mechanisms |
| shannon README, RESULTS, notes | 7 | 3 (README dashboard, RESULTS head, ORIGINAL_REQUEST) | 4 | — | 0 | |
| shannon papers (paper, arxiv_paper_c7_lower{,_v2}) | 9 | 1 (v2 abstract + refs) | — | — | 8 | |
| shannon docs, search, external | 20 | 0 | 2 (BREAKTHROUGHS, LEAN_VERIFICATION by grep) | — | 18 | |
| shannon research/ | 1,890 | 0 | 0 | 0 | 1,890 | Out of scope per brief (mechanism level); campaign logs/reports of agent stages |
| shannon Lean (not in docs-index) | 59 files | 1 (Wave26Lower key ranges) + Defs ranges | — | all 59 scanned for escapes | — | |
| Uploads | 7 | Lean (read), PDF v4 (pdftotext + grep) | 4 HTML via survey + live pages | — | spectral PDF (survey only) | |
| Sites | 4 | 4 (WebFetch, 13 Dec) | — | — | 0 | |

The spectral-property upload (Phys.org on Aponte et al., *Mathematics* 2026, DOI 10.3390/math14040593) is not a mechanism; the survey's assessment stands (property (ωπ) is vacuous in finite dimensions; relevant only to an infinite-dimensional formulation on L²(S³)/monopole harmonics).

### stage1/uor-core.md

*Section: 9. Coverage table (docs-index.tsv slice: 404 files)*

| Repo / folder | Indexed | Read fully | Skimmed | Sampled | Not read | Notes |
|---|---|---|---|---|---|---|
| uor-framework root (README, CHANGELOG, CLAUDE, AGENTS, governance) | 13 | 1 (README) | 3 (CHANGELOG headings + 0.5.2 entry; CLAUDE counts; theory_deferred) | — | 9 | governance/boilerplate files (CODE_OF_CONDUCT, SECURITY, MAINTAINERS…) not read: no mechanism content |
| uor-framework docs/content/concepts + guides | 44 | 12 (overview, content-addressing, addressing, canonical-form, grounded-wrapper, certify-trait, critical-identity, inhabitance, evaluation, cohomology, sheaf-semantics, implementing-prism, observables) | — | — | 31 | remaining concept pages are generated-vocabulary explanations of the same ontology; sampled set covers every layer named in the brief |
| uor-framework docs/orphan-closure, conformance/standards, website/content, crate READMEs | 43 | 2 (theory_deferred, website prism.md) | — | — | 41 | orphan-closure = codegen classification plans; standards = W3C/RDF conformance notes; website = duplicates of concepts |
| uor-addr | 24 | 2 (README, docs/realizations.md) | 2 (VERIFICATION.md §2.6/§Lean; module docs of hash/gguf/onnx/safetensors/cbor/composition — code docs) | — | 20 | ARCHITECTURE/CONFORMANCE/STANDARDS/ANALYSIS not read in full (time); binding READMEs not read |
| uor-matmul | 23 | 2 (README, model/authorities.toml) | 2 (ANALYSIS.md headings + adversarial-review section; MEASUREMENT-LOG headings) | — | 19 | ARCHITECTURE, CONFORMANCE (generated from ledger, counted instead), VERIFICATION, VALIDATION, REPORT.{md,html,pdf} not read (numbers taken from README, which cites them) |
| UORust | 155 | 0 | 2 (README to Architecture; frontier.toml header) | 1 (docs/plans listing) | 152 | 62 docs/plans are agent remediation plans/audits; 30 vendored crate docs under crates/uorust; 6 prism-factory/certified (5.3 MB generated); app/src .lex.tex model — not mechanism-bearing for R4 |
| prism-devrel | 54 | 0 | 1 (README head) | — | 53 | 26 app/src .lex.tex (2.2 MB model source); builder assets; low R4 relevance |
| mnist | 20 | 3 (README, head-to-head, rendering) | — | — | 17 | 11 .lex.tex model sources (Image0 1.3 MB is the decided forward pass); template contract files |
| f1 | 17 | 1 (README) | 1 (characteristic_1_constructions.md §0–§4) | 2 (outlines of f1_square_intersection_theory.md, missing_object_over_Q.md) | 13 | CHANGELOG 657 KB and ROADMAP 47 KB not read; governance files |
| WASM-GEMM-GNAF | 10 | 1 (README) | 1 (UOR-GNAF authority abstract + outline) | 1 (CONFORMANCE inventory line) | 7 | SPEC.md 190 KB, CERTIFICATION.md 22 KB not read in full |
| uor.foundation, /llms.txt | 2 pages | 2 | — | — | — | WebFetch 2026-12-13; /llms-full.txt not fetched |
| **Total** | **404 (+2 web)** | **≈26** | **≈15** | **≈5** | **≈358** | Lean corpora (uor-framework, uor-addr, mnist, f1, GNAF) were audited entirely by script; R4 usage claims were checked by grep over uor-r4 crates and manifests rather than via docs |

### stage1/uor-r4-archive.md

*Section: 9. Coverage*

Docs-index slice ≈3,940 doc files; on disk 7,748 files (incl. JSON/patches/code). Counts by folder:

| Folder | Files | Read fully | Section/skimmed | Scripted only (index/catalog/title) | Not read, reason |
|---|---|---|---|---|---|
| `archive/*.md` root | 346 | 4 | 6 (RESEARCH, catalog, debanding, free-running, hopf, recovery spot-checks) | 346 (index + catalog outcome/one-liner for 331) | per-record bodies beyond those: covered via RESEARCH/LEDGER syntheses |
| `archive/*.json` result/raw files (~200) | ~200 | 0 | 0 | listed | machine evidence; numbers taken from their record docs |
| `archive/integration/` | 472 | 1 (stuck-point) | 3 (DEC heads, LEDGER, 06-external-corpus) | 472 (index + catalog) | ~60 DeepSeek prompt/review docs (Sep 19–22) titles only |
| `archive/history/github-archive-2026-10-15/` | 2,497 | 8 PR bodies | — | 2,495 (gh.tsv: number, type, state, dates, title) | JSON mirror; mega-issues #820/#973/#2029 (1–2 MB) grep only |
| `archive/history/` other (branch-archive 222, d29-excluded 14, current-state/roadmap/project-track snapshots 6) | 245 | 0 | 0 | titles/grep | superseded snapshots; current-state-2026-10-03…13 (972 KB) grep only |
| `archive/evidence/` | 1,012 | 0 | 0 | listed | run artifacts (geometric-stack-cycle4 206, native-lorentz-packet 105, external-codex-audit 23…) |
| `archive/handoff/` | 291 | 0 | 0 | grep (Zenodo, stuck) | cloud sandbox hand-off (cloud-20260928); not read — time |
| `archive/lab-state-20261009/` | 405 | 0 | 0 | listed | lab records JSON; not read |
| `archive/vendor-snapshots/` | 1,122 | 0 | 0 | grep | vendored UOR standards/UOR-Framework sources (other groups) |
| `archive/web-studio-preact-2026-11/` | 220 | 0 | 0 | listed | superseded Studio source |
| `archive/catalog/` + `catalog.jsonl` | 21 | catalog.jsonl (machine-read all 1,176) | — | — | — |
| `archive/research/`, `mechanisms/`, `program/`, `front/`, `harness/`, small folders | ~200 | 0 | 0 | index; `research/external-literature-reconnaissance-2026-10.md` grep | not read — budget |
| `projects/` | 624 | 0 | 5 READMEs (head) | listed | code trees (riemann-lean Lean, spiralcore v68, gnaf) not read |
| `bake-off/` | 8 | 0 | 0 | listed | reply-control-v3 fixtures |

Estimated: ~0.5% read fully, ~2% read by section, ~100% indexed by script. The syntheses read (RESEARCH, LEDGER, DEC, catalog) themselves cite the per-record files; individual numbers taken from them are marked DOC-CLAIM. A Stage-3 reconciler should open `archive/handoff/cloud-20260928/sandbox/reports/{audit,math,quant}.md`, `archive/integration/model-direction-2026-09.md`, `repo-review-direction-2026-09-23.md`, `archive/MODEL_LIFECYCLE.md`, `archive/project_baseline_audit_2026_08_18.md` and `archive/research/barrier-assessment-2026-10-05/` next.

### stage1/uor-r4-code.md

*Section: 9. Coverage*

Docs-index slice for this group (72 files under crates/xtask/src-tauri/web/tools/scripts/tests/third_party/data):

| Folder | Files | Read fully | Skimmed | Not read | Reason |
|---|---:|---:|---:|---:|---|
| crates/*/README.md (+object-store PROTOCOL, fixtures README, lut UOR-PATCH) | 27 | 8 (core, integer, discrete, tokenizer, mvm, object-store, lut, native-vector) | 9 (router, cpu-train, wasm-router, + headers of others) | 10 (api, claim-wording, float-train, graph-compiler/format, harness, pod-provider, proof-model, training (43 KB), vision, object-store PROTOCOL/fixtures, wasm-router openai profile) | time; historical/peripheral lines; code read instead |
| third_party/* (README, UOR-PATCH, UPSTREAM) | 15 | 0 | 8 (all UOR-PATCH + UPSTREAM, first 8 lines) | 7 (upstream READMEs) | upstream boilerplate |
| tools/* | 7 | 0 | 3 (lab-runner, uor-knowledge, r4-softmax-trainer heads) | 4 (licenses/NOTICEs, 60 KB softmax-trainer README body) | historical |
| web/** (README, relay, Lex/TeX specs) | 23 | 0 | 2 (lock file lines, worker headers) | 21 (Foundry/Prism Lex specs, identity protocol, relay README) | Foundry/Prism group; brief says summarise |
| data/panels/README.md | 1 | 0 | 1 | 0 | |
| scripts/baselines/README.md | 1 | 0 | 1 | 0 | |
| tests/e2e/reports/e2e_results.json | 1 | summary fields | — | records | historical suite |

Code: per-crate LoC/test counts for all 36 crate dirs (script); Cargo.toml for all crates (script `/home/user/scripts/uor-r4-code/deps.py`); read at cited ranges: discrete_d11.rs, stack/{mod,kernels,session,dialogue_memory}.rs, butterfly_rotor{,_v4}.rs, butterfly_{kvread,attn}.rs, butterfly_v4_chat.rs, wasm_bindgen_exports.rs, uor-chat{,-entry}.rs, loopback.rs, ternary-serve lib, ste-train model/main, hopf-train model/export/config/ops/tests, hopf_metric.rs, octonion.rs, cayley_dickson.rs, sh_mix.rs, harmonic_mix.rs (core + float-train), prime_read.rs, zeta_zeros.rs, b3_e8_codecs.rs head, lattice_table.rs head, tokenizer lib/dialogue, router lib (UOR uses), wasm-router tless_uor.rs, harness ratchet.rs, xtask file list + kappa/stack_audit heads, simd lib head, src-tauri imports. NOT read: uor-r4-training (405k) and uor-r4-core historical tree (438k) beyond greps; graph-* crates; harness beyond ratchet; cpu-train/float-train bodies beyond cited lines; web/studio JS beyond worker headers; scripts/*.py bodies; CUDA kernels (`discrete.cu`, `hopf-train/*.cu`) not read.

### stage1/uor-r4-core-docs.md

*Section: 9. Coverage*

Counts are files on disk in the slice (find, 13 Dec). "Read" = full or nearly full; "skimmed" = section extraction or table scrape; "sampled" = grep or head only.
| Folder | Files | Read | Skimmed | Sampled | Not read | Reason |
|---|---|---|---|---|---|---|
| root *.md + CITATION.cff | 14 | CHARTER (§1–4, + full git log -p of +/− lines), STATUS | STATE, HANDOFF | PLAN (grep) | README, ROADMAP, AGENTS, CONFORMANCE, CONTRIBUTING, CONTRIBUTORS, MAINTAINERS, SECURITY, CITATION | context budget; milestone ladder taken from STATE (rendered from milestones.json) |
| docs/ top | 19 | geometric_intelligence_programme (stub), monograph (to §13) | — | — | MEMORY, formal_vocabulary (61 KB), CONFIGURATION, scaling_law, others | budget |
| docs/decisions | 2 | owner-decisions.json | — | — | README | — |
| docs/integration | 5 | DECISIONS.md (index + D43–D97 table) | — | — | current-state.md (641 KB, retired running log), project-track, NOW, vtensor | current-state superseded by notebooks (D42 Q4) |
| docs/rules | 3 | — | — | changes.md (grep D95–D97) | README, decision-map | budget |
| docs/program | 11 | POSTMORTEM-M2, TRUNK-SPEC §1–3 | OPERATING-MODEL (rung table), DECISION-LOG | — | READ-MATH, READ-SURVEY, ARCHITECTURE-GAP-ANALYSIS, TRUNK-PLAN, panels, STATUS, README | READ-MATH covered via formal/ README mapping |
| docs/mechanisms | 43 | README (board) | 28 full pages | — | 15 redirect stubs (~0.7 KB, no headings) | stubs |
| docs/geometry | 8 | README, hopf-observation, e8-h4-600-cell | — | — | golden-integers, primes-and-zeta, quaternions, spiralcore, vsa-and-hamming | covered via mechanism pages |
| docs/research | 57 | history.md | JOURNAL (top list, 3 sections) | PI-review PI-SYNTHESIS/DECISION (grep SH) | findings, open-questions, cpu-training-program, lines/* (19), notebooks/* (13, ~1.2 MB), Cursor reports/notes (8, ~570 KB, Studio UX), other reviews, roadmaps | budget; notebooks are run logs owned with docs/loop |
| docs/reference | 12 | — | — | ADR 0001–0007 status lines; ADR 0005 SH grep | specs, storage, ADR bodies | budget |
| docs/cards | 6 | butterfly-v4, path-a, ncq-001s | — | — | README, m2, m4 | — |
| docs/plans | 4 | — | — | path-to-chat (grep) | 3 | — |
| docs/model, compute, products, superpowers, transformerless, start, telemetry, wasm-serving, contributing, ops, reviews, harness (398), roadmap (159), figures (93) | ~770 | — | — | — | all | budget; harness/roadmap are generated task and item records; figures are SVG/PNG; superpowers are Studio plans |
| formal/, formal-mathlib/ | 21 | READMEs, all .lean scripted (VERIFIED-CODE) | — | — | lake files | — |
| rules/ | 2 | both (git hooks) | — | — | — | — |
| conformance/ | 52 | — | — | — | all | budget |
Net: about 25 documents read substantially, 35 by section extraction and ~10 sampled, against about 1,200 files in the slice. The decision, charter, mechanism, history, formal and post-mortem material — the stated emphasis — is covered. The breadth (notebooks, harness, roadmap, products, model docs, conformance) is not. A second pass should prioritise docs/model/pipeline-map.md and STACK-CONTRACT.md, READ-MATH, ARCHITECTURE-GAP-ANALYSIS, docs/research/findings.md and the notebooks.

### stage1/uor-r4-gapfill.md

*Section: 9. Coverage*

docs-index slice counts (UOR-Foundation/uor-r4 rows): docs/harness 358, docs/roadmap 158, archive/lab-state-20261009 124, archive/evidence 92, archive/handoff 55, docs/superpowers 34, docs/transformerless 14, docs/compute 12, docs/start 10, root 8, docs/model 8, docs/products 6, conformance 2.

| Folder | In slice (files on disk) | Read fully | Skimmed / sections | Scripted / sampled | Not read, reason |
|---|---|---|---|---|---|
| root (8 named files) | 8 | README, ROADMAP, AGENTS, HANDOFF, STATUS | STATE (milestones, notebook rows), PLAN (Goal, Premises, Owner directions), CONFORMANCE (head) | CONFORMANCE IDs (script) | PLAN "path to M1"/"Approved sequences" tables (covered by core-docs/loop) |
| docs/products | 8 | README, language-model | web-client (design, today, missing, privacy), desktop-client (goals → open questions), releases (pipeline → checksums), harness-parity | — | 2 SVGs (figures) |
| docs/compute | 12 | pods-quickstart, cuda-training | bf16 phase1, phase2b, step profile, energy v3, ladder runbook (heads) | — | bf16 parity-gate, phase2 design/handoff, phase2b gates (gate texts; outcomes in reports) |
| docs/model | 8 | — | pipeline-map (router, scale arithmetic, gaps, order), STACK-CONTRACT (head + contract list) | — | architecture, data-and-tokenizer (1 grep), gpu-and-cuda, native-space-state-contract, serving-and-export, training — overlap with code/core-docs groups; budget |
| docs/start | 10 | — | where-were-going (head) | — | FILEMAP, ONBOARDING, PROMPTS, faq, glossary (37 KB), repository-layout, transformer-vs-geometry, what-is, where-we-are — onboarding restatements of STATE/README |
| docs/transformerless | 15 | — | TRANSFORMERLESS (head) | — | rest: R4G1/TLA specs (BASELINE, R4G1, PROOF, GLOSSARY 73 KB, THREAT_MODEL…), mechanism covered by MECH-uor-r4-archive-04/05, MECH-core-01, MECH-uor-r4-code-24 |
| docs/superpowers | 34 | — | — | listed (titles, sizes, dates) | bodies: Studio implementation plans/specs; product trajectory taken from web-client.md and harness-parity.md |
| docs/harness root (20) | 20 | README (≈60%), LESSONS | pm-rules (R1–R13 headings, R9, R12), labs.json, roles.json, arena.json | gates.json, milestones.json keys, ledger census | ARENA.md, BOOTSTRAP, ONBOARD-PROMPT, STATE-FORMATS, owner-paths, rule-sources, research-data, native-space, d59, branches, claims (registry data; low research content) |
| docs/harness/mistakes | 26 | 7 "What happened" (L-001, 004, 008, 014, 017, 020, 025) | all 25 front matters | — | README |
| docs/harness/prep | 314 | 1 (m2-donor-corpus, cost lines) | d41-donor-throughput (grep) | all 313: month, verdict, topic (script) | 311 bodies (experiment details owned by loop/labs groups) |
| docs/harness/skills, panels, ledger, presence, onboarding | 38 | cost-and-compute-admission SKILL | skills README | ledger (script), panels (names) | 9 other SKILL bodies, panel JSON contents, onboarding |
| docs/roadmap | 159 | hopf-retained-fibre-test item | — | all 156 items front matter (script → `roadmap.tsv`) | item bodies (155); README/issues.json/records rendered from them |
| conformance | 52 | — | — | features list, ID census | 33 `.feature`, stack TOMLs (rendered into STACK-CONTRACT) |
| archive/handoff | 291 | HANDOFF.md, CONTEXT.md, FINAL_committed §§0–2,5–8,11,App A; LAB_BRIEF (head) | 7 lab reports (verdict sections) | file listing | wave-1 reports bodies (arch, audit, lit, math, physics, quant, redteam, verify, geoattn_lit, statetrack), REVIEW_DRAFT (near-duplicate of FINAL), draft sections, experiment code (pylib vendored) — key numbers are reproduced in FINAL |
| archive/lab-state-20261009 | 405 | — | — | listing by type/folder | all records (JSON lab state, handoffs, reviews); time budget |
| archive/evidence | 1,012 | energy-qualification-20260928.md | 4 JSON (b1 lanes, b1 closure, b3 E8P, addressing contest) | top-level listing | ~1,000 run artifacts (owned with their record docs by the archive group) |
| docs/labs/compute.md, COSTS.md (extra) | 2 | COSTS (to "M2 landed"), compute.md (cadence, policy, Vast, caps, validation) | — | — | compute.md identity/placement detail |

Net: ~25 documents read in full or near full, ~30 by section, ~700 files covered by script (prep, roadmap, ledger, conformance), ~1,500 files not opened (lab-state records, evidence artifacts, superpowers bodies, model/start/transformerless restatements). Stage-3 reconcilers should open next: `archive/handoff/cloud-20260928/sandbox/reports/{quant,math,physics,statetrack,audit}.md` (the primary numbers behind MECH-20…23), `docs/model/native-space-state-contract.md`, `docs/start/glossary.md`, and `archive/lab-state-20261009/records/handoffs/`.

### stage1/uor-r4-labs.md

*Section: 9. Coverage*

Docs-index slice: 1,215 doc files (`docs/labs` + `archive/labs`). Every lab unit (604) and every `.md` (817) passed through the inventory script (title/question/result/verdict/metrics extracted). Reading depth by class:

| Class | Units | Read fully | Skimmed (README head + result/verdict lines) | Sampled / scripted only | Reason |
|---|---:|---:|---:|---:|---|
| docs/labs: one-model-end-to-end top-level reports (34 md) | 1 | BLOCKERS, ARM-D, ARM-E, LEVERS, TERNARY-CORE-PLAN, PROBE-scaling, HANDOFF-BACKEND (7) | ZETA-RING §1-3, GO-FORWARD §1/§4 (2) | 25 other md by title + script extraction; 150+ json/evidence files not opened | time; result-bearing files prioritised |
| docs/labs: M1 chain + r-* research items (~45) | 45 | r-prime-zeta §5, m1-close verdict block, hopf-moe PARITY-SPEC | ~40 by headline/verdict lines | instrument code not read | pre-registration boilerplate repetitive |
| docs/labs: attention/K16/A8/admission custody, consumer verifiers, configs, runbooks (~45) | 45 | 0 | README verdict lines for ~12 | rest by title | custody/process records |
| docs/labs: cpu-training-pilot (30 folders, 1,000+ files) | 30 | 0 | README first lines for 10 | evidence JSON/ledgers not opened; 17 folders hold only resource-ledger.json | near-identical evidence |
| docs/labs: question-causal-state (373 files, 53 md) | 1 | 0 | 4 READMEs | 49 md by title | scripted serving patches |
| docs/labs: docs-sync/front-door/wording/spiralcore-wire/object-store/pod/hygiene one-pagers (~70) | 70 | 0 | 0 | title only | documentation maintenance, no measurements |
| docs/labs: course-correction (9 md) | 1 | README | mechanism-census timeline + sections C/D | other 4 audits by title | — |
| docs/labs: top-level protocol/process md (14) | 14 | 0 | README.md head | titles | process |
| archive/labs: model/mechanism experiments (144) | 144 | d20-run-report (verdict sections), e8-orbit-memory, icosian-pair, icosian-mantissa, activation-snap result sections, one-model-end-to-end-out-of-charter README | ~40 by Result/Decision lines (quaternion, icosian-qat, starling-*, read-binding-*, ptr-addr, softmax-free, vsa-*, spiralcore reviews, context-curve, tokens-per-second, d11-serving, chat-served-gap, lab-pivot, softsort) | ~100 by title (titles state results) | titles in this tree are result sentences |
| archive/labs: K16/attention/admission/counterfactual custody (54) | 54 | 0 | 0 | title only | custody; outcomes summarised in docs/labs records |
| archive/labs: harness/tooling/object-store/D30 port (176) | 176 | 0 | 0 | title only | infrastructure; no model measurements |

Scripted outputs (for Stage 2/3 reuse): `/home/user/scripts/uor-r4-labs/out/labs.tsv` (604 units, with folder date, verdict-word counts and metric snippets) and `md-files.tsv` (817 md).

### stage1/uor-r4-loop.md

*Section: 9. Coverage*

`docs-index.tsv` slice: 7,111 files under `UOR-Foundation/uor-r4 docs/loop/`. A further 16,769 non-doc files (json, sh, jq, rs, lock, sha256, log) are outside the index.

| Folder / kind | Count | Read fully | Large part | Lead and verdict by script | Parsed only | Not read |
|---|---|---|---|---|---|---|
| `README.md`, `PUBLISH-2026-12-01.md`, `templates/` | 5 | 3 (PUBLISH, REPORT template, ORDER sample) | README about 60% | | | PICKUP, ORDER templates |
| `tasks/*/*/REPORT.md` | 1,670 | about 6 (antigravity-63; claude-384 about 70%; claude-534, 468, 490, codex-home21 leads in depth) | about 15 | about 75 (reading list, 700-char leads) | all 1,670 (H1, refs, lead, did-not-work) | the body text of about 1,575 |
| `tasks/*/*/ORDER.md` | 1,662 | 1 (antigravity-63) | | | all (H1, goal, probe class) | the body text |
| ASSESSMENT / DECISION / other md (FIT, SHEET, RESTORE, REPLAY, PRE-RUN, …) | about 2,385 | 0 | 2 (claude-326, claude-201 assessments, heads) | | counted by name | the rest. Sheets and FITs are the harness agent's subject |
| txt (logs, evidence) | 1,232 | 0 | | | | all. Logs; the numbers are taken from the REPORTs that cite them |
| result-json | 166 | 0 | | | | all (same reason) |

**Heuristic check.** In a random sample of 10 from each class, the `negative` label fitted about 7/10 and `positive` about 3–4/10. `positive` often fires on instrument passes or verdict words in negative reports. Use the TSV's outcome column to find candidates, then read the REPORT.

**Not done.** I did not verify any number by re-running, and did not open the evidence files. I did not read the 13 SpiralCore `docs/loop` records (indexed under R4-Laboratories/SpiralCore) or `docs/harness`.

### stage2/s2-aug-sep-cowork.md

*Section: Coverage*

- Read fully: session_01YL491ouDiGHTMk1Z6LmRK1 (single page). Not achieved: 3–4 August tasks read fully — only the newest page of each was read (context budget).
- Partly (newest page, ~35–70 events, final report + Casey's messages on that page): the other 21 August tasks; 011b3GEB, 01PdcSiF, 018jzJYg.
- Not read: 01Rcdpt4tQ7mHXtnWjuJJM8S, 01HyHbCfcMkc4Xjnb1zUjnya (metadata from sessions.tsv only).
- No list_events failures; Cowork tasks were readable.

### stage2/s2-nov-dec.md

*Section: Coverage*

| session | pages read | method | status |
|---|---|---|---|
| session_014aP9Y949katcsLjewz4pUQ (RH review) | 1/1 | full | FULL |
| session_014aP9Y7ax7X4mA681MCxSA9 (M2 TRAIN) | 3 newest | + relay summary + PR #4136 commit body | PARTIAL |
| session_014aP9Y8746n94no1g8RUaGA (Fix main) | 3/3 | full | FULL |
| session_014aP9Y7BtXzvGr2gN4KoY7a (V2(b) 27 Nov) | 2/2 | full (incl. copied compaction summary) | FULL |
| session_014aP9Y7XQ3DitL62j72bhtp (xray) | 5 newest | + 2 compaction summaries (all user msgs) | PARTIAL, summary-complete |
| session_014aP9Y8uZa1nWShHEefxzxZ (xray fork) | 4 newest | + compaction summary (all user msgs) | PARTIAL, summary-complete |
| session_014aP9Y8gAAwVcFebM8ZbQ4p (xray cloud) | 2/2 | full | FULL |
| session_014aP9Y6MuGetVuzE1RYXKip (M2 reader) | 2 newest | + compaction summary (all user msgs) | PARTIAL, summary-complete |
| session_014aP9Y6UsDKhYz5sS8HmYcf (Run Butterfly V4) | 1 newest | + compaction summary | PARTIAL, summary-complete |
| session_014aP9Y6p77AbeobExKx3jCE (D92/Gate 0) | 3 newest | + one segment summary; arc from git REPORTs | PARTIAL |
| session_014aP9Y6M5evq9C7tkRc7wn1 (Butterfly browser) | 4 (first 26 min unread) | — | PARTIAL |
| session_014aP9YAosKnH6GsSoHw1MDj early part | 3 (15:33–16:14Z) | + compaction summary + PARITY-SPEC.md | PARTIAL, summary-complete |
- Failures: none of the list_events calls failed; long sessions (5–20 h, ≈5–20 min per 100-event page) were not paged to their start for budget reasons; compaction summaries and merged-commit evidence used instead. Raw pages: /home/user/scripts/stage2/s2-nov-dec/<session_id>/.

### stage2/s2-oct-nov.md

*Section: Coverage*

- Read (newest transcript page incl. final report or compaction summary): 20 sessions — Loopkit (2 pages), handoff (2 pages, thin), end-to-end gaps, docs audit, 93 pages, docs site, V2(a), V2(b), W2, bench feed, pipeline map, 10x fix, scorer timer, red panel, reorg 1, reorg 2, retire Python, hygiene, Q8.
- Reconstructed from repo records only (transcript not read, context budget): V3, D41 pilot, DeepSeek corpus, throughput probe; most of the handoff session (units claude-345-374).
- Skipped per brief: Free local disk (title only), two storage-cleanup sessions (noted).
- Failed/limits: no call errors; the limit was size. Pages hold ~100 events (2-5 minutes of activity) with very sparse human text, `result` events carry empty text, and traversal is sequential, so multi-day sessions (Loopkit 24 Oct-10 Nov; handoff 10-14 Nov; reorganization 19-24 Oct) could not be read from the start. Their initial prompts and mid-session Casey messages were not seen except as quoted in PLAN.md/DECISIONS.md and compaction summaries.

### stage2/s2-origin.md

*Section: 8. Coverage*

- Drive chat archive: 452 titles catalogued (incomplete, see §3); 30 chats read by user-turn extraction plus keyword grep; ~1 per month sampled for 2024–2025 where research chats exist (none relevant found Jan, Apr–Jun, Oct 2025 beyond titles); dense reading for Jan–Apr 2026. Not read: 2026-04-07 sigma-family-bottleneck-analysis (3.4 MB), 2026-02-12 prime-numbers-and-geometry (1.8 MB), most of the ~90 Feb 2026 ψ-programme chats (Stage 1 prime-analysis covers their repo records), 2024 Apr–Jul large chats beyond the samples.
- Drive documents: 8 read in part (§3); deck PDFs/videos and the 27 Jun Formalization Manual by title only.
- claude.ai chats: excerpts via search_sessions for "Understanding NANDA", "Gemini export takeout packages", "JEPA and matrix multiplication", "Anthropic fellowship application", "Is 2.06 a mathematical constant?"; the 22 Feb 2026 "Riemann zeta zeros and prime number structure in higher dimensions" chat returned no excerpt (**failed**). The three uor-r4 project chats are already summarised in stage1/knowledge-bases.md §A.12 and were not re-read.
- Git: first/last commits and keyword first-mentions for 8 repos; Casey's first commits in 6 UOR-Foundation repos (none found under his name).
- Failures: Drive parentId listing pages broken (same page returned); fullText search for "UOR"/"Flom" in the archive returned only false positives (verified locally); blobless clones prevent `git grep` on old blobs in AI-Research/Prime-Analysis.

### stage2/s2-sep-oct.md

*Section: Coverage*

- Read fully: 1 (session_01PsbnQ).
- Read partly: 1 (session_01SRHX — newest user/tool page, 8–9 Oct).
- Metadata + repo records only: 10 (019PH, 01KgNd, 01Rqap, 013aLw, 01DYuN, 01BBJ, 01W9kR, 01Fsrt, 013YBEj, 019K59).
- Not read: 4 (01Lo4DH, 014YDY8, 013xN1, 019XkA [personal, skipped by instruction]).
- Why: transcripts arrive inline, ~15k tokens per 100 events; the central sessions hold 0.68–0.94 M tokens of context each; result events carry no text. Owner words were recovered from the 15 Oct GitHub mirror and the decision record instead. Session↔decision attribution is by timestamp and "relayed from Claude's session" wording (INFERRED).
- Failures: none of the list_events calls failed; coverage was limited by size.

### stage2/timeline.md

*Section: 7. Coverage and open questions*

**Coverage.** Read fully: the five Stage 2 period summaries; the decision/pivot sections of all 14 Stage 1 files named in the brief; uor-r4-labs §2 and keyword-sampled §10 (360 rows; K16, icosian, starling, M1, BLOCKERS rows read); uor-r4-loop statistics and §5; r4 §4a/§5. Per-session notes in `stage2/sessions/` were used through the period summaries that cite them, not re-read individually. `uor-r4-loop-tasks.tsv` (847 KB) was used through the loop statistics computed in stage1/uor-r4-loop.md, not re-scripted. Git: all 38 bare clones scanned with `git log --all` (author dates; open-telemetry excluded as metadata-only). No tool failures.

**Limits.** Events Jan–May 2026 rest on one agent's sampling of the ChatGPT archive (catalogue incomplete); June–mid-July 2026 is thin (no sessions; uor-r4 nearly idle by commits); September sessions were read partially by Stage 2. Owner words after 9 Oct are often recovered from decision records because agents post as the shared `Casey-allard` login.

**Open questions for Casey.**
1. Was the 18 Jul "charter v0" a written document (where?), or is it the claude.ai project's summary of intentions? It decides whether no-softmax dates from July or from D23.
2. Do you see 12 Oct → 7 Dec as a cost decision that overshot or as a purity decision that was later rationalised? The thesis currently presents both purposes (§3 Reading).
3. What happened in uor-r4 between 17 Jun and 13 Jul (no commits)? Was work on Drive / NotebookLM decks, or elsewhere?
4. Should the thesis treat the M1 close as 26 Oct (lab) or 30 Oct (D83)?
5. Is Hopf-MoE (8 Dec) still a candidate line after the Studio brief that stopped it the same evening, or is it superseded by the R4 native line?
6. Which model line do you consider the "R4 studio weights we go with": R4 native v17/v19, the Gemma-4 QAT upload, or none yet?

### stage3/ledger-ecosystem.md

*Section: 9. Coverage*

- Stage 1 entries enumerated: 533; assigned to this theme: 112 (§2). Read in full: uor-core (all 22 entries, sections 1–8), infra (all 38), prism-lexlean entries 11–17 and 23–28 plus the narrative (others by heading and summary), spiralcore entries 13–27 plus narrative, hologram-research entries 04, 06–08, 17–21; single entries from uor-r4-code (21, 23, 30, 31), r4 (23), lexlean-r4 (05, 33, 34), uor-r4-gapfill (04), early-routing (21 + narrative), prime-analysis (31), r4labs-fork (25). Skimmed by heading: prism-lexlean 01–10, 18–22; hologram-research 01–03, 05, 09–16, 22–26.
- Stage 2: s2-origin, s2-sep-oct, s2-oct-nov, s2-nov-dec, s2-aug-sep-cowork grepped for ecosystem events (dates in §3.2). Session notes not read individually.
- Survey notes: 00-plan, 01, 02, 03, 04, 05 grepped for API, licence and ecosystem leads.
- Checkouts: rechecks in §5 (22). Reference census over R4, uor-r4 and lexlean-r4 by `depmatrix.sh` (all tracked files). LICENSE files and manifest licence fields read for all 38 checkouts.
- Not done: building or running any project code; GitHub API (UTQC, TF1 search beyond checkouts); per-file reading of the 8,608 SpiralCore network docs (relied on the spiralcore group's census).

### stage3/ledger-geometry.md

*Section: Coverage*

| Source set | Items | Read fully | Skimmed | Not read |
|---|---|---|---|---|
| Stage 1 MECH entries with ≥3 theme keywords | 126 | 95 (selected, full text) | 31 (headings + keyword lines; outside theme on reading: harness, tokenizer, roadmap, MUDBench, Atlas-unrelated) | 0 |
| Stage 1 other theme references (search for S²×S¹, Hopf, icosian, TurboQuant, HQMQ, QAT) | all 18 files grepped | hits read | — | — |
| Stage 2 period summaries | 5 | s2-origin, s2-oct-nov, s2-nov-dec theme rows | s2-sep-oct, s2-aug-sep | session files (81) not read individually; relied on period summaries |
| Survey notes | 01, 05 relevant sections | read | 02, 06 | 03, 04 |
| Checkouts | R4, UOR-Foundation/uor-r4, uor-matmul | cited files opened (≈20 files) | — | hologram-compute, AIR, prime-router code (relied on Stage 1 VERIFIED-CODE) |
| External | HQMQ paper | read (AI report) | — | TurboQuant, PolarQuant, QuIP#, Parzanchevski–Sarnak (cited by sources; not opened) |

Not re-verified (left at Stage 1 class): AMR footprint law, INC-0171 code-level gate bug (AIR checkout not opened by me), Hopf-MoE parity gates, D97 server speeds, Gemma QAT logs, golden-gate counts, review sandbox numbers other than those recomputed.

### stage3/ledger-models.md

*Section: Coverage*

| Source set | Treatment |
|---|---|
| Stage 1 r4.md | read fully (§1–5 and all entries) |
| Stage 1 uor-r4-code, -archive, -labs, -loop, -core-docs | all model-line entries read (code 03/04/07/10/11/12/24/29/34; archive 04/05/15/19–25; labs 01/06–08/10/11/20/29/30; loop 07/12/16/20/21/23/25; core 01/04/05/06/30/32–34); other entries by heading only (mechanisms owned by other themes) |
| Stage 1 lexlean-r4 | entries 19, 20, 25–27, 29, 30 read; rest by heading |
| Stage 1 early-routing, knowledge-bases, prime-analysis, hologram-research, r4labs-fork, uor-r4-gapfill | model-relevant entries read (er 11/12/17/19/22; kb 07/09; pa 03/14/16/30; hr 09–11; r4l 17/22/24; gf 10/11/27); rest by heading |
| Stage 1 spiralcore, infra, uor-core, prism-lexlean, early-routing-gapfill | headings only (no model lines; mechanisms feed L-13/L-14 via other themes) |
| Stage 2 | s2-nov-dec grepped for Qwen/speed rows; other period files and session notes not read (covered via Stage 1) |
| Checkouts | 21 re-checks across R4, UOR-Foundation/uor-r4, lexlean-r4, uor-r4-wasm-chat, AI-Research |
| Not re-checked | DOC-CLAIM numbers in uor-r4 archive (T9, D8, geometric stack, icosian), Gemma probe counts, R4 serving tok/s (session logs), Hologram engine speed |

### stage3/ledger-process.md

*Section: Coverage*

| Item | Count | Read fully | Skimmed | Not read | Notes |
|---|---|---|---|---|---|
| Stage 1 MECH entries in theme (crosswalk) | ≈70 | ≈70 (extracted by script, `/home/user/scripts/stage3-process/batch1-5.md`) | — | — | process entries from all 18 Stage 1 files enumerated by `grep '^### MECH'` and title |
| Stage 1 entries outside theme cited as evidence | ≈25 | sampled for numbers | — | — | model/read entries owned by ledger-models / ledger-read |
| Stage 2 period summaries | 5 | 5 | — | — | s2-origin read to §8; others full |
| Stage 2 session notes | 81 | 0 | — | 81 | period summaries used instead (context budget) |
| uor-r4 DECISIONS.md (index) and archive D21/D22/D23/D28/D37 | 1 + 5 | index rows D43–D97; 5 archive entries | D0–D42 summaries | other archive long-form entries | |
| CHARTER.md | 1 | 1 | — | — | |
| Checkout files opened for re-checks | 26 claims | — | — | — | see Re-check log |
| `docs/loop/tasks` REPORTs | 1,688 runs | 9 (claude-400, 457, 458, 459, 462, 469, 473, 476, 478, 484 headers) | — | rest | counts by script |
| `docs/harness/prep` sheets | 313 | 0 | verdict lines by script | — | |
| Lessons L-001…L-025 | 25 | 0 | guard lines by script | — | Stage 1 summaries used |
| AIR DECISIONS.md / increments | 4,344 lines / 172 | INC-0169…0173 region; INC-0171 file | — | rest | |

### stage3/ledger-read.md

*Section: 9. Coverage*

- Stage 1: all 20 files scanned by script (533 MECH headers; 149 keyword hits). Read in full: ~75 entries listed in §2, plus KB §A.5–A.11 and uor-r4-loop §§2,6. Hits judged out of theme (κ addressing of artifacts, MoE routing, FBS spec text, process): not merged.
- Stage 2: s2-oct-nov.md (V0–V2 summary), sessions 014aP9Y7y (V-roadmap), 014aP9Y7ax, 014aP9YAos (Tsallis kernel) — read the relevant lines only; other period files not read for this theme.
- Checkouts opened: R4 model.rs (1000–1110, 1730–1800), lib.rs (494–506); uor-r4 butterfly_kvread.rs (160–200), hopf-train model.rs (50–62), READ-MATH.md (§§0–3, 5 in full), TRUNK-SPEC.md, ARCHITECTURE-GAP-ANALYSIS.md:46, exact-memory.md (grep), 13 loop REPORTs (326, 386, 466, 469–484, 488), d20-run-report.md, #1014 raw JSON. Not opened: doc 12/12b originals (relied on KB summary), labs `A/starling-*`, `A/read-binding*`, R4L NCQ REPORTs, lexlean-r4 Lean sources.

### stage3/ledger-routing.md

*Section: 10. Coverage*

| Input | Items | Read fully | Skimmed | Not read |
|---|---|---|---|---|
| Stage 1 entries in theme (crosswalk) | 132 | 132 (extracted by `extract.py` and read in full) | — | — |
| Stage 1 entries judged out of theme | ~14 near-theme | headers and bodies scanned | — | the other ~410 entries by header only (`grep '^### MECH'`) |
| Stage 1 narrative / results / pivots sections | 17 files | — | grep for routing terms | full narratives not re-read (entries carry the content) |
| Stage 2 | s2-origin, s2-oct-nov, s2-nov-dec, s2-aug-sep (grep), 1 session note | s2-origin §5–6 | other periods by grep | 80 session notes (only 3 matched routing terms) |
| Survey notes | 00, 01, 06 | — | grep | 02–05 except grep hits |
| Checkouts | AI-Research, prime-router, Prime-Analysis (wasm router), UOR-Foundation/uor-r4, Casey-allard/R4 | the cited files at the cited lines (§5) | — | lexlean-r4, R4L, SpiralCore, Hologram, uor-addr, uor-matmul code not re-opened (their claims rest on Stage 1) |
| User memory | `r4-prime-router` note | read (framing only) | — | — |

Limits: R4L (R4-Laboratories/uor-r4) ring-routing numbers, the sandbox exp2 and cloud-review numbers, and INC-0144/0147 are DOC-CLAIM here; I did not re-open those files. The window-routing replication is my reimplementation, not a run of prime-router.

### stage3/questions.md

*Section: Coverage check*

Every question in the inputs is assigned to one of Q1–Q34 above (226 → 34). Largest merges: Q4 (9 sources on the untrained geometry), Q1 (8 on "prime router"), Q30 (24 missing-source requests), Q32 (22 unmeasured numbers). The four questions asked independently by the most groups — what "prime router" means, whether `w_rotor` should learn, the kept-fibre test, and D95/D96 — are Q1, Q4, Q6 and Q19.

## Stage files, for anyone continuing the work

All under `/mnt/project-files/r4-program/`. Read `PIPELINE.md` first (layout and the mechanism-entry schema).

| path | lines | what it holds |
|---|---|---|
| `00-index.md` | 19 | survey index (12 Dec) |
| `00-plan.md` | 162 | audit plan (12 Dec) |
| `01-uor-r4.md` | 779 | survey-level note (12 Dec; leads only) |
| `02-r4-lexlean-studio.md` | 267 | survey-level note (12 Dec; leads only) |
| `03-uor-frameworks.md` | 187 | survey-level note (12 Dec; leads only) |
| `04-infra.md` | 183 | survey-level note (12 Dec; leads only) |
| `05-spiralcore-networking.md` | 343 | survey-level note (12 Dec; leads only) |
| `06-history-and-research.md` | 239 | survey-level note (12 Dec; leads only) |
| `PIPELINE.md` | 37 | stage layout and the mechanism entry schema |
| `stage0/docs-index.tsv` | 37235 | every documentation file (coverage checklist) |
| `stage0/references.md` | 481 | external references, summarised |
| `stage0/references.tsv` | 5180 | external references |
| `stage0/repos.md` | 1078 | repository manifest and per-repo blocks |
| `stage0/repos.tsv` | 40 | per-repo metadata |
| `stage0/sessions.tsv` | 88 | agent sessions list |
| `stage0/sources.md` | 289 | non-repo sources manifest |
| `stage1/BRIEF.md` | 29 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/early-routing-gapfill.md` | 539 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/early-routing.md` | 905 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/hologram-research.md` | 415 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/infra.md` | 562 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/knowledge-bases.md` | 335 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/lexlean-r4.md` | 527 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/prime-analysis.md` | 488 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/prism-lexlean.md` | 421 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/r4.md` | 277 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/r4labs-fork.md` | 327 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/spiralcore.md` | 523 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/uor-core.md` | 377 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/uor-r4-archive.md` | 370 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/uor-r4-code.md` | 398 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/uor-r4-core-docs.md` | 462 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/uor-r4-gapfill.md` | 585 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/uor-r4-labs.md` | 744 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage1/uor-r4-loop-tasks.tsv` | 1689 |  |
| `stage1/uor-r4-loop.md` | 561 | Stage 1 deep read of one slice (mechanism entries, results, coverage) |
| `stage2/BRIEF.md` | 21 | brief given to that stage's agents |
| `stage2/activity.csv` | 334 | commits per ISO week per repo |
| `stage2/s2-aug-sep-cowork.md` | 62 | Stage 2 period summary |
| `stage2/s2-nov-dec.md` | 73 | Stage 2 period summary |
| `stage2/s2-oct-nov.md` | 68 | Stage 2 period summary |
| `stage2/s2-origin.md` | 144 | Stage 2 period summary |
| `stage2/s2-sep-oct.md` | 61 | Stage 2 period summary |
| `stage2/timeline.csv` | 146 | timeline events, one row each |
| `stage2/timeline.md` | 375 | master timeline (145 events) |
| `stage3/BRIEF.md` | 17 | brief given to that stage's agents |
| `stage3/contradictions.md` | 149 | contradictions register (96) |
| `stage3/figures.md` | 118 | figure register |
| `stage3/glossary.md` | 369 | merged glossary |
| `stage3/ledger-ecosystem.md` | 698 | Stage 3 theme ledger (full canonical entries) |
| `stage3/ledger-geometry.md` | 551 | Stage 3 theme ledger (full canonical entries) |
| `stage3/ledger-models.md` | 470 | Stage 3 theme ledger (full canonical entries) |
| `stage3/ledger-process.md` | 719 | Stage 3 theme ledger (full canonical entries) |
| `stage3/ledger-read.md` | 368 | Stage 3 theme ledger (full canonical entries) |
| `stage3/ledger-routing.md` | 576 | Stage 3 theme ledger (full canonical entries) |
| `stage3/ledger.md` | 280 | master mechanism index (192 → 166) |
| `stage3/questions.md` | 131 | the 34 ranked questions |
| `stage3/results.csv` | 180 | reconciled results |
| `stage4/BRIEF.md` | 12 | brief given to that stage's agents |
| `stage4/concepts/diagnosis.md` | 327 | Stage 4 concept chapter draft |
| `stage4/concepts/hopf-data-structure.md` | 333 | Stage 4 concept chapter draft |
| `stage4/concepts/prime-router.md` | 284 | Stage 4 concept chapter draft |
| `stage4/concepts/uor-ecosystem.md` | 316 | Stage 4 concept chapter draft |
| `stage4/data/diagnosis-fig1-failures.csv` | 65 | figure data extracted by Stage 4 |
| `stage4/data/diagnosis-fig1-matrix.csv` | 36 | figure data extracted by Stage 4 |
| `stage4/data/diagnosis-fig2-addresses.csv` | 25 | figure data extracted by Stage 4 |
| `stage4/data/diagnosis-fig3-devblind.csv` | 6 | figure data extracted by Stage 4 |
| `stage4/data/diagnosis-fig3-headline.csv` | 6 | figure data extracted by Stage 4 |
| `stage4/data/diagnosis-fig4-events.csv` | 9 | figure data extracted by Stage 4 |
| `stage4/data/diagnosis-fig4-rules.csv` | 52 | figure data extracted by Stage 4 |
| `stage4/data/diagnosis-fig5-scoreboard.csv` | 20 | figure data extracted by Stage 4 |
| `stage4/data/diagnosis-fig6-gaps.csv` | 11 | figure data extracted by Stage 4 |
| `stage4/data/diagnosis-fig7-budget.csv` | 3 | figure data extracted by Stage 4 |
| `stage4/data/diagnosis-fig7-c4.csv` | 9 | figure data extracted by Stage 4 |
| `stage4/data/hopf-data-structure-fig1-fibres.csv` | 4706 | figure data extracted by Stage 4 |
| `stage4/data/hopf-data-structure-fig2-gainshape-example.csv` | 13 | figure data extracted by Stage 4 |
| `stage4/data/hopf-data-structure-fig3-2I-hopf-image.csv` | 31 | figure data extracted by Stage 4 |
| `stage4/data/hopf-data-structure-fig3-classes.csv` | 10 | figure data extracted by Stage 4 |
| `stage4/data/hopf-data-structure-fig4-icosian-ladder.csv` | 13 | figure data extracted by Stage 4 |
| `stage4/data/hopf-data-structure-fig6-quantizers.csv` | 8 | figure data extracted by Stage 4 |
| `stage4/data/hopf-data-structure-fig6b-filter-examples.csv` | 5 | figure data extracted by Stage 4 |
| `stage4/data/hopf-data-structure-fig7-characters.csv` | 10 | figure data extracted by Stage 4 |
| `stage4/data/hopf-data-structure-fig8-matrix.csv` | 23 | figure data extracted by Stage 4 |
| `stage4/data/prime-router-fig1-timeline.csv` | 30 | figure data extracted by Stage 4 |
| `stage4/data/prime-router-fig2-key-width.csv` | 13 | figure data extracted by Stage 4 |
| `stage4/data/prime-router-fig4-inc0171.csv` | 18 | figure data extracted by Stage 4 |
| `stage4/data/prime-router-fig5-occupancy.csv` | 11 | figure data extracted by Stage 4 |
| `stage4/data/prime-router-fig6-results-vs-controls.csv` | 20 | figure data extracted by Stage 4 |
| `stage4/data/uor-ecosystem-f1f2-depmatrix.csv` | 29 | figure data extracted by Stage 4 |
| `stage4/data/uor-ecosystem-f3-request-flow.csv` | 23 | figure data extracted by Stage 4 |
| `stage4/data/uor-ecosystem-f5-hash-schemes.csv` | 8 | figure data extracted by Stage 4 |
| `stage4/data/uor-ecosystem-f7-timeline.csv` | 26 | figure data extracted by Stage 4 |
| `stage4/data/uor-ecosystem-f7b-tropical.csv` | 4 | figure data extracted by Stage 4 |
| `stage4/data/uor-ecosystem-f8-e8.csv` | 15 | figure data extracted by Stage 4 |
| `stage5/FIGURE-STYLE.md` | 34 | site and figure conventions |
| `stage5/specs/models.md` | 171 | Stage 5 figure specs |
| `stage5/specs/origins.md` | 423 | Stage 5 figure specs |
| `stage5/specs/process.md` | 138 | Stage 5 figure specs |
| `stage5/specs/read.md` | 111 | Stage 5 figure specs |
| `stage2/sessions/` | 81 files | per-session notes |
| `stage5/site/` | — | this thesis: `index.html`, chapters in `ch/`, figures in `figs/`, data in `data/` |
