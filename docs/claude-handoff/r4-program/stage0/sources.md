# Stage 0 · Non-repo sources manifest

Built 13 Dec 2026 by a read-only listing pass. Titles, ids, dates and one-line gists only; nothing here was read in depth. Every later stage must close these items (read / skimmed / not read, with reason). Raw session list: `stage0/sessions.tsv`.

## Totals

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

## 1. Claude Code sessions

Tool notes: `list_sessions` (limit 100) returned 58 CLI/desktop sessions in one page; paging with `after_id` returned nothing more. `tags:["cowork-remote"]` returned 27 Cowork tasks; paging returned nothing more. The CLI list starts 9 Sep 2026, so CLI sessions from Jul–Aug (referenced in claude.ai chats, e.g. worktrees `i421-b2`, `i422-hopf` on 5 Aug) are not listed. `search_sessions` works: query "Hopf" returned 2 sessions and 10 claude.ai chats; it also surfaced the 2 channel sessions that `list_sessions` omits. `list_events` returns newest events first, so opening requests were not retrieved cheaply; `get_session` metadata (repo, branch, model, context size) was taken for the 6 central sessions instead.

All R4 sessions with a recorded repo point at `UOR-Foundation/uor-r4` (main unless noted).

### Clusters by period

| Period | Sessions | What the cluster is |
|---|---|---|
| 19–22 Aug | 22 Cowork "UOR-R4 autonomous implementation" + "Roadmap issue implementation" | Roadmap-issue autopilot on the laptop; blocked asks on #846, #897 phase-0; 2 failed |
| 9–17 Sep | Math equation analysis; Permission issue; UOR R4 binding review packet (12 Sep); Cowork "Project assessment and research synthesis" (16–17 Sep) | First audit wave; produced `claude/00–10` docs (= claude.ai project files), repo handed to Antigravity |
| 18–28 Sep | Cowork: Adding models to harness, OpenCode multi-agent setup, UOR-R4 project evaluation (BLOCKED on 4 asks); desktop cloud "Geometric language model review" (25–28 Sep, ~$731, max effort) | Multi-agent lab design (Kimi/DeepSeek/OpenCode); `claude/12*`, `13*` docs; cloud-data handoff branch `transfer/cloud-data-20260928` |
| 6–19 Oct | Step 8 continuation x3 (6–10 Oct, Vast.ai pods); softmax runtime / M4 / lab softmax experiment (10–12 Oct); mqar-bench test; TEST FITNESS review; SpiralCore attention adversarial review; Project debugging; reentry & starling/murmuration mechanism (18–19 Oct, A8 dose record) | Lab-era experiments, tracker #2028/#2029, Kimi as co-agent; 9 Oct "everything must merge to origin/main" reset |
| 19 Oct – 10 Nov | Project reorganization x2; Rust-only harness; uor-hygiene port; legacy crates Q8 (PR #2800); Loopkit/Harness investigation (24 Oct–10 Nov); W2 code-utilization diagnostic; bench feed; End-to-end pipeline map (27 Oct); trained-as-served 10x fix (3 Nov) | Repo/harness consolidation, M1 served-model path |
| 9–17 Nov | served-reply-panel test; scorer timer; UOR-R4 geometric LM handoff (10–14 Nov, Fable xhigh); served model gaps; 14 Nov mechanism audit → docs; mdBook 0.5 + page checks; V2(a)/V2(b)/V3 vector-native reads; D41 donor pilot (gpt-oss-20b), throughput probe, DeepSeek V4.1 Flash 1B-token donor corpus | Mechanism audit, docs book, integer vector serving, distillation corpus |
| 21 Nov – 5 Dec | M2 TRAIN keeps told turns; M2 reader with no token-id key; v4-xray speedup x3; Butterfly V4 in Studio x2; D92 rescope & Gate 0 | M2 line, Butterfly V4 engine in the Studio, gate re-plan |
| 8–12 Dec | Train_uor_r4_gpu.py on wick (Gate 2E, MoE convert, still review_ready); channel sessions 12 Dec (R4 repo review; this programme) | Current training (Hopf-MoE on wick); first look at Casey-allard/R4 (UORL v5/v6) |

Not R4: screen recording, EchoBrain x2, Claude setup. Infra: two disk clean-ups (laptop worktrees). Adjacent: Riemann Hypothesis proof review (20 Nov). Unclear: "Wil Dahn and John Haines attributions" (12 Oct, personal; no technical content in summary), "Haiku medium account duration" (queues uor-r4 PR #2526, so probably R4).

### Central sessions (metadata via get_session)

| Session | Dates | Model / context | Repo state |
|---|---|---|---|
| session_01SRHX2w3ehs75K2fWA9B9MD Step 8 continuation | 6–9 Oct | opus-5-5 high, 220k/1M | main @34b2dfe0 |
| session_018jzJYgXbX8FmctqekthjLJ Geometric language model review | 25–28 Sep | opus-5-5 max, 582k/1M, cloud | branch claude/cloud-handoff-20260928 |
| session_013YBEjQ6ujLVeFYFRtVSsW7 reentry & starling/murmuration | 18–19 Oct | opus-5-5 high, 684k/1M | main @232b67a6 |
| session_01CxjRmmTBDXC1PXN2QbwkXs Loopkit and Harness investigation | 24 Oct–10 Nov | (not fetched) | — |
| session_014aP9Y81q5jHxWpDo6dsL6U geometric LM handoff | 10–14 Nov | fable-5-2 xhigh, 185k/400k | main @2f3b0b76 |
| session_014aP9YAosKnH6GsSoHw1MDj Train_uor_r4_gpu.py on wick | 8–12 Dec | opus-5-5 high, 255k/400k | worktree-claude-536-moe-convert @0922b69d |

---

## 2. claude.ai projects and chats

### Older project `uor-r4` (claude_proj_011CexBAK6CnhNUZ3fUNdDBD)
Topic: "a local frontier quality geometric language model that does not use traditional transformer architecture, moe, sparse-routing, or matrix multiplication in its primary live runtime."

Files (all kind=doc; chars; added):

| File | Chars | Added |
|---|---|---|
| claude/00-project-brain-index.md | 9,379 | 2026-09-25 |
| claude/01-current-state-record.md | 82,874 | 2026-09-16 |
| claude/02-architecture-as-implemented.md | 38,952 | 2026-09-16 |
| claude/03-results-ledger.md | 87,544 | 2026-09-16 |
| claude/04-mathematics-audit.md | 57,405 | 2026-09-16 |
| claude/05-literature-brief.md | 58,080 | 2026-09-16 |
| claude/06-external-corpus.md | 38,355 | 2026-09-16 |
| claude/07-github-live-state.md | 44,824 | 2026-09-17 |
| claude/08-outlook-and-roadmap-critique-2026-09-16.md | 25,195 | 2026-09-17 |
| claude/09-factcheck-of-outlook.md | 23,730 | 2026-09-17 |
| claude/10-execution-plan-agent-briefing.md | 12,717 | 2026-09-17 |
| claude/11-opencode-autonomous-setup.md | 2,944 | 2026-09-23 |
| claude/12-stuck-point-review-2026-09-24.md | 35,175 | 2026-09-24 |
| claude/12a-source-history-forensics.md | 24,568 | 2026-09-24 |
| claude/12b-source-mechanism-audit.md | 27,725 | 2026-09-24 |
| claude/12c-source-learned-discrete-attention-literature.md | 43,483 | 2026-09-24 |
| claude/12d-source-geometry-in-sequence-models.md | 33,428 | 2026-09-24 |
| claude/12e-source-scale-and-agent-process.md | 33,605 | 2026-09-24 |
| claude/12f-redteam-of-draft.md | 10,550 | 2026-09-24 |
| claude/13-lab-build-out-plan-2026-09-25.md | 19,338 | 2026-09-25 |
| claude/13a-source-google-stack.md | 20,018 | 2026-09-25 |
| claude/13b-source-codex-opencode-interop.md | 25,132 | 2026-09-25 |
| claude/13c-source-math-ml-tooling.md | 19,622 | 2026-09-25 |
| claude/13d-source-lab-design.md | 17,634 | 2026-09-25 |
| claude/13e-redteam-of-plan.md | 9,095 | 2026-09-25 |

Total ≈ 821k chars. These are the outputs of the Sep Cowork audit sessions; `03-results-ledger`, `04-mathematics-audit`, `12b-source-mechanism-audit` and `12a-source-history-forensics` are the most relevant prior audits for Stage 1/3.

Chats: `b325bc6e-0e67-4de3-9503-f4e1864d5265` "R4 LLM mechanisms and novelty" (9 Oct); `dff0ff6e-d894-4307-8c67-e220378b56e8` "UOR-R4 Hopf-MoE training on wick" (8 Dec); `99f21db4-cf39-436b-a554-234e5ac2b9c7` "Merging uor-r4 PRs" (8 Dec).

Current plain project: "Uor R4" (chan_01LAAJJqd9RHbe9cihjMZawD), topic "geometric language model … frontier quality … run in your browser on a laptop". No other claude.ai project relates (only "How to use Claude").

### claude.ai chats (search_sessions recent_chats; 13 returned)

| Chat id | Title | Updated | R4 relevance |
|---|---|---|---|
| 120abd8b-01b9-4a06-82c4-637a045b8ad7 | Riemann zeta zeros and prime number structure in higher dimensions | 2026-02-22 | yes (pre-R4 math) |
| f7636186-c9ea-41cb-b92d-50adc1adf96a | Gemini export takeout packages | 2026-07-28 | yes (memory filing: prime-router → uor-r4 rename, Hopf manifold routing, W(3,3)-R4) |
| bb1338f0-2179-4f35-afa6-1e05339be1ae | Burnout from juggling coding work and startup | 2026-07-29 | no (personal) |
| 8d459969-1202-43a8-8cc2-ef350e23b9bd | Rust coding reference gist | 2026-07-29 | context (Rust standards for R4) |
| e8b95cd1-3a75-4440-a5a8-d40e53a1814f | Understanding NANDA | 2026-07-31 | yes: R4 vs H4×H4 in prime-router, Spin(4) quaternion module unused by router, Hopf code in uor-r4-core, Lie-Jordan split issue |
| be1d2e75-f015-423c-adb4-634cb4c7f2dc | Uncle Ben's wisdom as rap verse | 2026-08-01 | no |
| f4066a43-62ab-4183-91ec-da7a7490db3a | Diagnosing Mac storage bloat and project cleanup | 2026-08-05 | infra (uor-r4 23 worktrees; #421 ARM B2 router anchors, #422 Hopf retrieval harness; reports/v80_eval) |
| 94096a0e-e1b6-415c-b4e7-e168dd8228b6 | Is 2.06 a mathematical constant? | 2026-08-07 | adjacent (8φ = 2πr construction) |
| 146f55fb-7760-4c96-bb53-0bd1c2dd4d58 | Executive resume refinement for DoD contractor | 2026-08-19 | no |
| b7c40b0e-3900-41b5-9ea2-7a9e99af3a7b | JEPA and matrix multiplication | 2026-09-18 | yes (objective vs substrate for non-matmul R4) |
| 650e276d-7b48-4bd4-9584-4c8ea05a467c | Autonomous research platform for geometric language models | 2026-09-23 | yes (OpenCode/Kimi/DeepSeek lab kit) |
| 1f8b1082-fa85-4da6-bce8-3cbaeb7df080 | Anthropic fellowship application | 2026-11-13 | context (external framing of R4 claims) |
| 2039c8d0-717e-4c6e-b9f3-40209acaecd6 | VerdantUI helper invite setup | 2026-12-02 | ecosystem (Verdant / afflom stack) |

---

## 3. Hugging Face (account `caseyallard`, no org memberships)

### Models
| Repo | Updated | Size / files | Gist |
|---|---|---|---|
| caseyallard/uor-r4-geometric-214m | 2026-10-09 | 4 x ~856 MB safetensors (base-tinystories, base-planA, chat-planA-b8, chat-smoltalk-b16) + report.json each + tokenizer | 214M geometric stack (vocab 4096, ctx 384, width 1536, 24 heads, layer pattern `rrarrarrarrarrar`); training-side float checkpoints, "no checkpoint holds a useful conversation" |
| caseyallard/uor-r4-fbs-dual-c131 | 2026-10-30 | 2 x 2.1 MB `.uorlut` + 2 tokenizers + SHA256SUMS | FBS dual c131 integer-serving LUTs, seeds 1–2 (wasm) |
| caseyallard/uor-r4-m1-discrete | 2026-10-30 | 2 x 542 KB `.lut` | M1 t16 frozen-zero discrete LUTs |
| caseyallard/uor-r4-m1-model | 2026-10-30 | 2 x ~85 MB `.d11` trunk | M1 t16 frozen-zero trunk artifacts (D11 integer serving) |
| caseyallard/uor-r4-store (model repo) | 2026-11-04 | `uor_r4_glm_v8.uorlut` 272 MB + weights/manifest.json | GLM v8 LUT |
| caseyallard/uor-r4-m2-question-reader | 2026-11-30 | `m2-question-reader.d11` 122 MB | M2 question reader |
| caseyallard/Qwen2.5-1.5B-Instruct-uor-r4 | 2026-12-10 | 970 MB `.uor-r4.bin` | converted donor/baseline for Studio |
| caseyallard/gemma-4-E4B-it-uor-r4-kl | 2026-12-11 | 2.82 GB `.uor-r4.bin` + D11 draft json | Gemma 4 E4B: 8k steps 1.58-bit Z/256Z QAT with Tsallis-16 attention + 800-step KL recovery; 6/8 hand probes; not tested live |
| caseyallard/uor-r4-native-gate1-v12 | 2026-12-12 | 8.7 MB + 37.5 MB `.uor-lut` (UORL v4) | Native Gate 1 v12 on wick (RTX 4090), 268M-token D87 slice, 4,096 BPE; held-out est. 2.412 / 2.340 BPB vs bigram 2.769; bit-exact GPU/CPU/M1 |

### Datasets
| Repo | Visibility | Updated | Size / content |
|---|---|---|---|
| caseyallard/uor-r4-store | private | 2026-12-08 | byte store of uor-r4 (prefixes bases/, bin/, data/, inputs/, models/, next02/, pod-setup/, results/{antigravity,claude,deepseek}/, runs/, toolchain/, w2-inputs/); index in repo `archive/storage/hf-store-index-2026-10-20.tsv` |
| caseyallard/uor-r4-data | public | 2026-10-20 | tinystories_train.u16 (1.1 GB), memory-dialogue mw-balp/mw-orcp, conversational panels, s1-4 parity snapshot (2026-09-29), dev split, tokenizer |
| caseyallard/uor-r4-corpus-8k | public, gated | 2026-11-29 | 385.3M tokens (272.1M response) / 452,523 rows / 8,192 vocab; tokens.u16 771 MB |
| caseyallard/uor-r4-corpus-8k-reasoning | private | 2026-11-30 | full distilled corpus incl. donor reasoning traces, 1.01B tokens (tokens.u16 1.88 GB); supersedes corpus-8k |
| caseyallard/spiralcore-experiment-artifacts | private | 2026-11-02 | R4-Laboratories/SpiralCore captures: wan-campaigns tarball 7.7 GB + 18 CI-run zips (29 Oct–2 Nov) |

Possibly related, not Casey's per whoami: org `HOLOGRAMTECH` (17 models, e.g. q-bitnet-2b, q-bonsai-8b/27b, q-ternary-bonsai-1.7b, q-qwen2.5-1.5b-instruct, holo-messenger-shell; 4 static spaces incl. `hologram`, `q`, `q-live`; Jul–Nov 2026). Matches the local repo Hologram-Technologies/Hologram; relation to Casey's "Hologram" startup to be confirmed.

---

## 4. Zenodo

Searched through the Firecrawl Alexandria `zenodo-org` provider (direct API blocked, see failures). Casey publishes as "Casey Allard", "ALLARD, CASEY" and "Allard, L. Charles" (ORCID 0009-0005-9758-5969; one record uses 0000-0003-0047-1884). Name query total = 23, all listed.

### Papers / preprints
| DOI | Date | Type | Title | Views / downloads |
|---|---|---|---|---|
| 10.5281/zenodo.19243034 | 2026-03-27 | preprint | Angular Manifold Routing: Sublinear Compute Reduction via Hopf-Base Sector Discretization | 1,206 / 119 |
| 10.5281/zenodo.19935276 | 2026-05-01 | preprint v2.0.0 | Universal Closure Regimes: A Geometric Taxonomy of Architectural and Additive Manifolds | 123 / 104 |
| 10.5281/zenodo.20009490 | 2026-05-03 | preprint | Targeted Isolation of High-Resonance Mersenne Candidate via Iterative Symmetry Reduction and Spectral Alignment (Multiplicative Resonant Sieve) | 88 / 70 |
| 10.5281/zenodo.20045543 | 2026-05-06 | preprint v1.0.1 | Canonical Explorations in Geometric Routing | 387 / 178 |
| 10.5281/zenodo.20091456 | 2026-05-09 | data paper | Topological Phase Transport and Thermodynamic Stability in Prime Aligned Multi-Agent Routing Manifolds (6k±1 manifold) | 267 / 59 |
| 10.5281/zenodo.20370068 | 2026-05-24 | working paper | Discrete Prime-Aligned Hex-Hive Topologies, Continuous Hopf Phase Transport, and Thermodynamic Stability in Recurrent Dynamical Systems | 1,223 / 95 |
| 10.5281/zenodo.24722103 | 2026-12-01 | preprint | Pure-Kernel Lean-Verified Lower Bounds on the Shannon Capacity of C7 and Its Complement | 33 / 23 (adjacent) |

### Software
| DOI | Date | Title |
|---|---|---|
| 10.5281/zenodo.24636489 | 2026-11-28 | UOR-R4 Geometric Language Model (snapshot, 417 MB; Allard + UOR Foundation) |
| 10.5281/zenodo.24636785 / .24636801 | 2026-11-28 | Casey-allard/angular-routing; R4-Laboratories/angular-routing (snapshots) |
| 10.5281/zenodo.24636793 / .24636799 | 2026-11-28 | Casey-allard/prime-router; R4-Laboratories/prime-router (with Alex Flom) |
| 10.5281/zenodo.24636791 | 2026-11-28 | Casey-allard/lexlean-r4 (268 MB) |
| 10.5281/zenodo.24636780 / .24636804 | 2026-11-28 | Casey-allard/AI-Research; R4-Laboratories/AI-Research (~212 MB) |
| 10.5281/zenodo.24636806 | 2026-11-28 | R4-Laboratories/Prime-Analysis (382 MB) |
| 10.5281/zenodo.24636810 | 2026-11-28 | R4-Laboratories/SpiralCore (214 MB) |
| 10.5281/zenodo.24636814 | 2026-11-28 | R4-Laboratories/uor-cs1.618 |
| 10.5281/zenodo.24636816 | 2026-11-28 | R4-Laboratories/UOR-RoadRash |
| 10.5281/zenodo.24636808 | 2026-11-28 | R4-Laboratories/r4-laboratories |
| 10.5281/zenodo.24636795 | 2026-11-28 | Casey-allard/shannon |
| 10.5281/zenodo.24636787 | 2026-11-28 | Casey-allard/EchoBraid (not R4) |
| 10.5281/zenodo.24793521 | 2026-12-03 | R4-Laboratories/MUDBenchmark v0.91.110 (with Yassine Amraoui) |

Repos only seen here (not in `/home/user/src`): R4-Laboratories/uor-cs1.618, UOR-RoadRash, r4-laboratories, angular-routing, MUDBenchmark. Stage 0 repo manifest should check them.

### Matthew Wood's SpiralCore
10.5281/zenodo.24395044 (version index 61 of concept 10.5281/zenodo.21854980; 2026-11-20; not the latest version): "Spiral°∆•Core: A Deterministic Edge OS for Stateful Computation." Files: spiralcore_v7.py (295 KB), spiralcore_v7_math_compendium .tex/.pdf/.md/.txt. Changelog mentions E8 Lie bracket and Killing form, Kuramoto N=2, H4/dodecahedron routing, gematria, Rust in browser. 515 views / 197 downloads. Self-described as "compiled using AI".

Excluded (other people named Allard): Azusa Allard, Antoine Allard, Allard Mees, Allard Jongman.

---

## 5. Published pages

| URL | Status | Title / gist |
|---|---|---|
| https://uor-r4.ai.studio/ | live | "UOR-R4 Studio — 4D Geometric Integer LLM Workspace" (AI Studio app; JS-only shell) |
| https://uor-foundation.github.io/uor-r4/ | live | mdBook "UOR-R4 documentation". toc.html: 104 page links (Start here 7, Products 5, The model 6, Geometry 8, Mechanisms 28, Research 30, Rules 3, Reference 7, Side projects 8, other 2) |
| https://casey-allard.github.io/uor-r4/ | live | same mdBook (mirror/older copy; landing says 27 mechanism pages) |
| https://uor-foundation.github.io/uor-r4/studio/ | live | "Own Your Ideas": describe-an-app, build-and-run-in-browser studio (Foundry-style), not an R4 chat |
| https://uor-foundation.github.io/foundry/ | live | "Own Your Ideas" (same product as /uor-r4/studio/) |
| https://casey-allard.github.io/lexlean-r4/ | live | "LexLean-R4 Universal Reference Engine": chat studio, editor, terminal (MVM), Observatory/Neural HUD, Prism ID, .holo compiler, Verdant |
| https://casey-allard.github.io/R4/ | 404 | GitHub Pages "Site not found" |
| https://spiralcore-v7.netlify.app/ | live | "Spiral°∆•Core v8.0 — Deterministic Edge OS" (single-file browser OS, GA144 display) |
| https://spiralcore.netlify.app/ | live | "SpiralCore v69 — Geometric Instrument and Scores" (dodecahedron network, Bell MF tones) |
| https://spiralcore-cpu.netlify.app/ | live | "SpiralCore Pin-83 Unified Workbench" (118 elements on 120 H4 icosian roots; symbolic) |
| https://spiralcore-coupler-osi-stack.netlify.app/ | live | "SpiralCore Heterogeneous Coupling Joint — 3D Electro-Optical Blueprint & Load Tester" |
| https://uor.foundation/ | live | "UOR Foundation · Your Verifiable Agentic Foundation" (Prism app; llms.txt, agents.md, Ask Q) |
| https://holohub.io/ | live | "HoloHub": Lean-verified model hub, alternative to HF Hub |
| https://casey-allard.github.io/Prime-Analysis/simulations/r4_prime_router_visualizer.html | live | "R4 Prime Router & Riemann Hyperbolic Engine" (one of 6 simulation pages linked from Prime-Analysis README) |
| https://afflom.github.io/vRAM/ | live | "vRAM · Linux host swap. QEMU guest RAM." |
| https://syntra-labs.github.io/stitch/ | live | "stitch — Live UOR Mesh Database, Distributed Compute & In-Browser Linux VM" |
| https://afflom.github.io/rule30/ | live | "Centerline" (Rule 30 Prize Problem 1 status) |
| https://hologram-technologies.github.io/holospace/ | 404 | linked from a README, not published |
| https://afflom.github.io/prism-devrel/ | 404 | linked from prism-devrel README, not published |

Other links found in READMEs and not checked: the remaining five Prime-Analysis simulation pages, `foundry/holo.html`, `foundry/app/`, vRAM download files, EchoBraid (not R4).

---

## 6. Google Drive (titles only; owners by name)

Queries: title contains UOR / R4 / Hopf / prime router / spherical harmonic / Riemannian / UORL / SpiralCore / lexlean / quaternion / Hologram / geometric / prime. Each query returned 100 per page with more pages; the clutter (Rust `target` fingerprint folders and macOS `._` files) was filtered and the docs below are what surfaced. Not exhaustive.

### Key documents
| Modified | Title | Type | Owner |
|---|---|---|---|
| 2026-11-10 | UOR_R4_Research_Diagnosis_and_Lawful_Experiments.docx | docx | Casey Allard |
| 2026-11-02 | UOR Foundry (folder) | folder | Ryan Van Gelder |
| 2026-10-23 | Meaning Over the UOR Atlas and Intent in PrismPM | md | Alex Flom |
| 2026-10-21 | Transport-Optimal Inference with LexLean and the UOR Atlas | Google Doc | Alex Flom |
| 2026-09-29 | Master_Operational_and_Financial_Proposal_UOR_Foundry_v1.0.docx | docx | Adam |
| 2026-09-03 | Hologram Research | Slides | Alex Flom |
| 2026-08-20 | UOR-R4 Research Audit and Roadmap | Google Doc (331 KB) | Casey Allard |
| 2026-08-11 | uor-r4 Comprehensive Repository Analysis Report | Google Doc | Casey Allard |
| 2026-08-11 | UOR-GNAF_Formal_Blueprint.pptx | pptx 12.6 MB | Alex Flom |
| 2026-08-07 | UOR-NAF_v1_Overview.pptx | pptx 27 MB | Alex Flom |
| 2026-07-19 | Replacing Transformer Attention with UOR Geometric Routing | Google Doc | (owner shown as "me") |
| 2026-07-09 | quaternion_lattice_constellation.html | html | Casey Allard |
| 2026-07-05 | R4 Prime Router Technical Roadmap and Spec | Google Doc | Casey Allard |
| 2026-07-05 | The R4 Prime Router: Engineering Sublinear Compute through Geometric Prime Alignment | Doc + md | Casey Allard |
| 2026-07-05 | The Mathematical Architecture of the R4 Prime Router: From Prime Gap Geometry to Hopf Manifold Routing | Doc + md | Casey Allard |
| 2026-07-05 | Sublinear Routing in Transformer Architectures: Exploiting Angular Embedding Non-Uniformity via Hopf-Base Sector Discretization | Doc + md | Casey Allard |
| 2026-07-05 | Theoretical Synthesis of Discrete Finite Geometry and Continuous Prime-Aligned Metric Routing: The W(3,3)-R4 Integration | Doc + md | Casey Allard |
| 2026-07-05 | Geometric Prime Routing and Topological Synthesis: A Briefing Document (2 Docs + md) | Doc + md | Casey Allard |
| 2026-07-05 | Strategic Implementation Roadmap: The R4 Prime Router & Topological Synthesis | Doc + md | Casey Allard |
| 2026-07-05/06 | Deck PDFs: R4_Prime_Router, R4_Prime_Geometry, R4_Prime_Geometric_Routing, Prime_Geometric_Routing, The_R4_Prime_Blueprint, R4_Geometric_Intelligence (3 versions + pptx), R4_Geometric_Routing, R4_Geometric_Routing_Architecture, UOR-R4_Verified_Routing, The_UOR_Blueprint, Geometric_Synthesis, Geometric_Emergence, Biomimetic_Geometric_Routing, Geometric_P=NP | pdf (3–16 MB each) | Casey Allard |
| 2026-07-05/06 | Videos: Deriving_the_R4_Prime_Router (Quantum Geometry of Information), The_Geometric_Architecture_of_Primes, The_Geometric_Bottleneck (Sublinear Routing), The_R4_Prime_Router (Folding the Geometric Internet), Hopf_Routing_Cuts_Costs | mp4 (41–88 MB) | Casey Allard |
| 2026-07-05 | R4_Prime_Router_Geometric_Symmetry.png; folders "R4-Prime-Router Slides", "R4 Prime Router Diagrams", "Web4 and UOR Research" (6/21) | image / folders | Casey Allard |
| 2026-06-30 | The_UOR_Atlas.pptx / .pdf | pptx/pdf | Alex Flom |
| 2026-06-30 | spinning_top_r4_* and conjecture_r4_candidate_* experiment outputs (~25 md/json/svg/py) | data | Casey Allard |
| 2026-06-30 | Lean: Quaternion.lean (x3), QuaternionBasis.lean, QuaternionExponential.lean, DualQuaternion.lean; folders Riemannian, PseudoRiemannian, HopfAlgCat, Riemannian-Complex-Paper | lean / folders | Casey Allard |
| 2026-06-27 | The R4 Prime Router & Lean Riemann Hypothesis Integration: A Formalization Manual of Alex Flom's F1 Terminology and Evolving Hypersphere Brain World Models | Google Doc 403 KB | Casey Allard |
| 2026-06-21 | 2026-04-14_euclidean-riemannian-unification-2018_69debb06.md | md | Casey Allard |

Slide JPEG exports (titles contain R4; 200 returned, more pages): R4_Geometric_Intelligence 56, R4_Geometric_Routing_Architecture 33, R4_Geometric_Routing 23, R4_Prime_Geometric_Routing 21, R4_Prime_Geometry 21, The_R4_Prime_Blueprint 20, R4_Prime_Router 16, UOR-R4_Verified_Routing 10. These duplicate the deck PDFs.

### Chat-export archive (pre-R4 history)
Folder id `1BvmW6jirC5g6f2P2m1AIj4pxfGQHS0VX` (uploaded 21–22 Jun 2026) holds dated chat transcripts named `YYYY-MM-DD_<slug>_<hash>.md`, from 2023-12-27 ("spherical-harmonics-visualization-code") through 2026-04-23. The prime/spherical/Riemann title search alone returned 99 of them (sizes 1 KB–3.7 MB), e.g. 2024-01-02 3d-visualization-of-spherical-harmonics, 2024-01-14 prime-number-influence-on-spherical-harmonic, 2024-05-31 prime-patterns-in-4d / in-11d, 2024-06-28 prime-gaps-analysis-framework, 2024-08-01 prime-sieving-and-geometry, 2026-01-30 prime-number-patterns (3.7 MB), 2026-02-12 prime-numbers-and-geometry, 2026-02-20/21 prime-density / prime-research-strategy / research-handoff, 2026-02-28 maynard-tao-prime-gaps. This is the earliest dated record of the programme (spherical harmonics → primes → Riemann, Dec 2023 onward) and supports the "~3 years" timeline. Total file count in the folder was not taken (see failures). Stage 2 timeline should list this folder in full.

Clutter seen and ignored: ~60 folders named like `uor-prism-*`, `uor-r4-wasm-router-*`, `uor-addr-*`, `uor-foundation-*` (Rust build fingerprint dirs synced 2026-06-21), and hundreds of `._*` AppleDouble files beside Lean build outputs.

---

## 7. Google Calendar (titles and cadence only)

| Title | Cadence | Since / dates | Organiser |
|---|---|---|---|
| UOR Biweekly Community Call | every 2 weeks, Thu 17:00–18:00 ET (Teams) | series created 15 May 2026; instances seen 10 Dec, 24 Dec, 7 Jan | Casey |
| Weekly standup (UOR team; "what you're working on / need / next") | weekly, Tue 17:30–18:00 ET (Meet) | series created 10 Aug 2026; instances seen 8, 15, 22 Dec | Ari |
| DTR <> PRISM BTC Deep Dive [W33, R4 Prime] | one-off | 2 Jul 2026 | Adam (0DX) |
| COP MVP Team "Agree a use case focus/sandbox proposal" | one-off | 2 Jul 2026 | external community org |
| 0DX : UOR : CIRIS.AI | one-off | 8 Oct 2026 | Adam (0DX) |
| Spiralcore : 0DX : OK8s | one-off | 13 Oct 2026 | Adam (0DX) |
| 0DX \|\| OKO Networking Discussion – SpiralCore | one-off (Casey's private entry) | 13 Oct 2026 | Casey; note says Matt Wood's work is already being folded into the R4 Prime Router architecture |
| Solomon 30 mins (Adam de Delva) | one-off | 15 Oct 2026 | external |

---

## Failures and gaps

1. **Zenodo**: `curl` to zenodo.org refused by the agent proxy (host not allowed); WebFetch of the API refused (robots disallow); the Zenodo search page scrape returned a validation error. Worked through Firecrawl Alexandria provider `zenodo-org` (search_records, record). Name query total 23, fully listed.
2. **Published pages**: `curl` to every github.io / netlify / ai.studio host refused by the proxy; WebFetch and Firecrawl used instead. `uor-r4.ai.studio` and `/uor-r4/studio/` are JS shells, so only metadata titles were read. 404s: casey-allard.github.io/R4/, hologram-technologies.github.io/holospace/, afflom.github.io/prism-devrel/.
3. **Drive**: every query hit the 100-result page limit with further pages; build-artifact clutter dominates. Listing the chat-export folder by `parentId` returned only 5 rows per page even with pageSize 1000, so its full count was not taken. The slide-JPEG query (200 rows) also has more pages. A later stage should page these out (or ask Casey for the folder names).
4. **Claude Code sessions**: CLI list starts 9 Sep 2026; sessions from Jul–Aug 2026 (seen referenced in chats) are not listed. Channel/thread sessions of the "Uor R4" project are not in `list_sessions`; only 2 surfaced via search. `list_events` gives newest-first, so session opening requests were not captured; `get_session` metadata substituted for 5 central sessions (the 6th, Loopkit, not fetched).
5. **claude.ai chats**: `recent_chats` returned 13 chats and nothing before 22 Feb 2026; chats inside the older `uor-r4` project (3) are not in that list, so the list is not complete.
6. **Hugging Face**: private store subprefixes were listed one level only (sizes not summed). HOLOGRAMTECH ownership not confirmed.
7. **Not attempted**: Gmail, Slack, Notion, Wispr Flow meeting notes (not in the brief).

## Open questions for Casey

- Which Drive folder(s) hold the full chat-export archive (and are there ChatGPT/Gemini exports beyond folder `1BvmW6…`)? Is the NotebookLM takeout (mentioned in the 28 Jul chat) also on Drive?
- Is HOLOGRAMTECH on Hugging Face your org ("You Are Hologram"), and does its ternary/1.58-bit work feed R4's QAT line?
- Where were the Jul–Aug 2026 Claude Code sessions run (another account or machine)? They are not visible here.
- R4-Laboratories repos seen only on Zenodo (uor-cs1.618, UOR-RoadRash, r4-laboratories, angular-routing, MUDBenchmark): should they be cloned for Stage 1?
