# Stage 1 — uor-r4-gapfill: the areas of UOR-Foundation/uor-r4 that Stage 1 left unread

Group: **uor-r4-gapfill**. Repo `UOR-Foundation/uor-r4`, working tree `/home/user/src/full/wt/UOR-Foundation__uor-r4` at `55cbc3b24` (main, 12 Dec 2026 17:03Z, #4642). Citations are `uor-r4@55cbc3b <path>:<line>`. Agent: Stage 1 gap-fill, 13 Dec 2026. Read only. Status: COMPLETE (Stage 1, 13 Dec 2026).

## 1. Scope and method

- **Slice (assigned):** the uor-r4 areas no other Stage 1 group read: root `README.md`, `ROADMAP.md`, `AGENTS.md`, `CONFORMANCE.md`, `PLAN.md`, `STATE.md`, `STATUS.md`, `HANDOFF.md`; `docs/harness/` (398 files; 358 in docs-index), `docs/roadmap/` (159; 158), `docs/products/` (8), `docs/model/` (8), `docs/compute/` (12), `docs/start/` (10), `docs/transformerless/` (15), `docs/superpowers/` (34), `conformance/` (52), `archive/handoff/` (291), `archive/lab-state-20261009/` (405), `archive/evidence/` (1,012; sampled). No `*.ipynb` exists in the repo (find, 13 Dec). I also read `docs/labs/compute.md` and `docs/labs/one-model-end-to-end/COSTS.md`, which the labs group did not open and which carry the compute story.
- **De-duplication:** before writing I listed every MECH name in `uor-r4-core-docs.md`, `uor-r4-archive.md`, `uor-r4-labs.md`, `uor-r4-code.md`, `uor-r4-loop.md`, plus `r4.md`, `r4labs-fork.md`, `infra.md`, `lexlean-r4.md`. Where a mechanism is already an entry there (M1 trunk, Butterfly V4, D87 donor corpus, D85 Q31 state, the loop unit, the 4.3× energy number, Hopf observation, icosian snap, E8 codebooks…), I do not repeat it; I add only what this slice contributes and cite the existing MECH id.
- **Method:** read in full: root README/ROADMAP/AGENTS/HANDOFF/STATE, `docs/products/{README,language-model}.md`, the design sections of `web-client.md` and `desktop-client.md`, `releases-and-artifacts.md` §§ pipeline–checksums, `harness-parity.md`, `docs/compute/{pods-quickstart,cuda-training}.md`, `docs/labs/compute.md` (cadence, GPU policy, Vast.ai, caps, validation), `COSTS.md`, `docs/harness/README.md`, `skills/cost-and-compute-admission/SKILL.md`, all 25 `mistakes/L-*.md` (front matter + "What happened" for 7), `archive/handoff/cloud-20260928/HANDOFF.md`, `sandbox/CONTEXT.md`, `sandbox/draft/FINAL_committed.md` §§0–2, 5–8, 11 and appendix A, `sandbox/lab/LAB_BRIEF.md` and the verdict sections of all seven `lab/reports/*.md`, `docs/model/pipeline-map.md` §§ archived router, scale arithmetic, gaps, order of work. Sections/heads: PLAN.md (Goal, Premises, Owner directions), STACK-CONTRACT head, bf16 reports, energy protocol v3, ladder runbook, where-were-going, TRANSFORMERLESS, CONFORMANCE.md. Scripted (python `-I`, `/home/user/scripts/uor-r4-gapfill/`): `roadmap.tsv` (all 156 items: id, status, milestone, title), prep-sheet census (313 sheets: month, TEST FITNESS verdict, topic), harness ledger census (receipt kinds per lab), roles/arena/gates/labs JSON, conformance ID census. Evidence JSON sampled: `b1-finite-group-lanes`, `b1-closure`, `b3-e8-smollm2-360m`, `addressing-contest`, `energy-qualification-20260928.md`.
- **Evidence classes** as in the brief: VERIFIED-CODE, VERIFIED-LOG (committed run record/evidence with hashes), DOC-CLAIM, UNVERIFIED. Nothing was built or run.

## 2. Narrative summary

This slice is the project's **operating system rather than its experiments**: what the product was supposed to be, how compute was bought and governed, how five vendor AI labs were instrumented, and one large outside review that most of the later programme never absorbed.

**Product vision.** The product is "one integer file, many hosts" (`docs/products/README.md`): a checksum-pinned `UORLUT01` model that runs in a browser tab (WASM worker) and in a native Tauri desktop app with durable object-store memory, local by default, lead metric tokens/s. Between 30 Oct and 22 Nov the owner's directions turned the **Studio** from a model explorer into an *agentic IDE*: "work exactly like the ones in LLMs do" (2 Nov), "copy what claude code desktop looks like" (4 Nov), the "Cursor hosted experience" (9 Nov), then the Foundry workbench with an RV64IMAC micro-Linux terminal and a `<tool_call>` loop (22 Nov). The engineering here is substantial (45 Playwright checks, MCP transports, PTY, OPFS caching) but the model inside it never progressed past a top-8 next-token predictor and a Qwen3 exemption (D90). M2–M8 remained open; no product ships.

**Compute.** Compute went from an M1 laptop and 4-core cloud sandboxes (Sep: "no paid compute") to a rented Runpod 2×4090 pod, then a uniform pod tool (`scripts/pod/uor-pod`) with leases, reapers and an append-only ledger, owner caps of ≤4 pods and ≤$8/h (5 Oct), Vast.ai as default (D26, 13 Oct; an RTX 5090 at $0.469/h vs $1.19/h), and later the owner's own RTX 4090 workstation **wick** as free compute (D86). The largest single spend was the D87 donor corpus (pods at $43.41–85/h, then the DeepSeek API at about $617). Measured cost structure is the striking finding: the geometric layer cost **~200× a dense layer of the same size** on GPU (gather/quantise-bound, `COSTS.md`), and integer serving ran **~5,000× slower per value read** than the M1's bandwidth limit (pipeline-map).

**Harness.** `uor-harness` (Rust, 94k LoC per the code group) turned policy into receipts, a 25-entry lessons register with machine guards, 313 pre-registration sheets (286 FIT), planted-fault gates, rendered views, and a five-lab registry with a PM lab. The instrument was used far less than built: 2,545 of 2,627 ledger receipts are heartbeats; 38 dispatches and 10 skill uses in total, all in Oct; the configuration arena holds 5 rows and stops on 12 Oct.

**The cloud handoff (25–28 Sep).** A Claude cloud lab ran eight specialist agents plus a red team and wrote a 86 KB first-principles review. It reframed the whole lineage around one object, the gain–shape factorisation x = r·u ∈ ℝ₊×S³, found the founding TurboQuant-in-4-D idea already published (HQMQ, May 2026), measured that the physics premise was wrong (multipliers ≤0.4% of the DRAM energy floor; software-emulated multiply made serving ~10³× above its floor), and identified the one theorem-backed geometric job: exact non-abelian state transport (2I lanes solve the NC¹-complete A5 word problem; a snapped 120-state automaton held 100% to length 4,096). Its recommended path (2I tracking lanes, LUT kernels, joule measurement, retire zeta/prime in predictive paths, hardware multiply for activations) was partly adopted much later (D80/D81 on 28 Oct; tokens/s metric), but the in-LM version of the 2I lanes failed its own pre-registered gate within days (B1, #1442/#1447) and the owner instead pushed hyperbolic geometry and SmolLM2 conversion (26 Sep), then the October rule freeze.

## 3. Mechanism entries

Grouped: A product vision (01–05), B compute (06–12), C research-process machinery (13–19), D the cloud lab track's mechanisms (20–26).

### A. Product vision

### MECH-uor-r4-gapfill-01: The three-product family — one `UORLUT01` file, web client, desktop client
- Aliases / version names: "one file, many hosts"; the language model, the web client, the desktop client.
- What it is: one checksum-pinned integer artifact (`UORLUT01`: 8-byte magic, JSON header, aligned integer sections, SHA-256 computed on load) served by the same `uor-r4-integer` engine natively (`uor-chat`), in a browser Web Worker (`serving-wasm`), and inside a Tauri v2 app; local computation by default; tokens/s is the lead metric; "A small quality gap is acceptable if the model is much cheaper" (`docs/products/language-model.md`).
- Problem it targets: the mission's "fast local AI": "A product that needs a data centre would defeat the point" (`docs/products/README.md`, "Why the products look like this"). D11 (no float/transcendentals, no dense matmul) plus D80/D81 (integer mul/div) is what lets one artifact run everywhere.
- Where: docs `uor-r4@55cbc3b docs/products/README.md`, `language-model.md` (mermaid D85 flow: train one native integer state → serialize losslessly → raw-word replay audit → serve CLI/WASM/desktop); code `crates/uor-r4-integer/src/stack/format.rs` (see MECH-uor-r4-code-02, -31, -32).
- Evidence: "None ships today" (README table). Exists: M1 discrete pair (DEV 7,002/7,001 of 14,287; Apple M1 10,876/10,566 tok/s); FBS `lut-stack/5` export; 44 M ternary core "exports and serves but is not trained to a usable state" (DOC-CLAIM; numbers owned by MECH-uor-r4-loop-07, MECH-core-33).
- Baseline / control used: none at product level.
- Status: proposed (M2–M8 open).
- Dates: product pages introduced 20 Oct 2026 (`6231ff7f3`); freshness stamps to Dec.
- Why kept / why dropped: kept as the charter's product; the products page concedes "Native being faster is a **hypothesis** until a same-file comparison exists".
- Depends on / feeds: MECH-uor-r4-gapfill-02, -03, -04; milestone ladder (MECH-uor-r4-gapfill-05); UOR object store (MECH-core-28).
- What went wrong: the product contract was fixed before any model could hold a conversation; two of the three products then received most of the engineering in Nov (inferred from the Studio record volume vs. model progress).
- Open questions: the docs ask how large the accepted file will be and whether a phone download is acceptable; never answered.

### MECH-uor-r4-gapfill-02: The Studio as an agentic IDE around a local model (web client trajectory)
- Aliases / version names: Studio; Preact Studio (to Nov, archived `archive/web-studio-preact-2026-11/`); typed lifecycle shell; "UOR Harness" neutral workbench; Cowork-parity target (8 Nov); Cursor hosted target (9 Nov, planning only); Foundry Studio + `uor-r4-mvm` (22 Nov).
- What it is: a browser workbench (Monaco editor, chat composer, model picker, OPFS/Cache-Storage model cache with SHA-256 verification, terminal, MCP connectors) whose model sources are the bundled synthetic seed-5 stack, the public M1 seed-1 predictor (86,536,132 B + 265,393-B tokenizer, explicit click), local `.uorlut/.lut/.d11` files, an optional user-configured OpenAI-compatible API, and (D90) the external Qwen3 `UORR4V13` runtime. Since 22 Nov an RV64IMAC micro-Linux (`WasmMvmSandbox`, Web Worker, OPFS CoW snapshots) executes `<tool_call>` turns.
- Problem it targets: owner directions 2 Nov ("make the AI webstudio to have a conversational window that works exactly like the ones in LLMs do… track the tokens/s and all of the other openai endpoints"), 4 Nov ("just go copy what claude code desktop looks like"), 9 Nov (Cursor hosted experience), 22 Nov (replace the "non-functional Preact" client with Foundry + MVM) — all quoted in `PLAN.md` "Owner directions".
- Where: docs `docs/products/web-client.md` (publication history 30 Oct → 22 Nov), `docs/products/harness-parity.md`, `docs/superpowers/{plans,specs}/2026-10-31…2026-11-11-*` (22 plans, 12 specs: studio shell upgrade, IDE harness, Claude-Cowork parity, interactive terminal, typed live publish, Cursor-hosted upgrade 79 KB plan + 78 KB design, LexLean MVM workbench, OTel/uor-telemetry, CUDA inverted-file package); code `web/studio/`, `crates/uor-r4-mvm` (MECH-uor-r4-code-30/31).
- Evidence: 9 Nov publish: 455/455 typed tests, 47/47 Playwright, 15/15 runtime contracts, 7/7 WASM checks, 14 public requests with zero external (DOC-CLAIM, `web-client.md`). Public Studio reproduced native top-8 ids `223, 952, 2359, 2471, 23, 263, 964, 1520` for "The capital of France is" offline (DOC-CLAIM; codex-1 REPORT). Harness-parity matrix (8 Nov): 2 rows PASS (visual shell only), 1 PARTIAL (dev native shell), ~20 NOT_RUN including "R4 model API integration", "Agent plan/tool trace", "Projects", "Schedules" (VERIFIED-LOG as a committed matrix). LexLean-R4's hosted model, inspected 5 Nov, "answered self-description with an unrelated Hunger Games review" and was judged unsuitable as default (DOC-CLAIM).
- Baseline / control used: Claude Desktop / Cowork / Cursor public docs as UX references.
- Status: live (web Studio); Cursor stage plan "Not started; implementation not authorized"; desktop paused.
- Dates: 30 Oct (fixed and published) → 22 Nov (Foundry); Pages auto-deploy disabled (`deploy.yml` `if: ${{ false }}`), manual publish only.
- Why kept / why dropped: Preact client dropped as "non-functional" (owner, 22 Nov). Cursor target displaced Cowork polish on 9 Nov.
- Depends on / feeds: MECH-uor-r4-gapfill-01; D90/D91 Qwen3 exemption (MECH-core-37, MECH-lexlean-r4-27); `uor-chat --serve` loopback (MECH-uor-r4-code-22).
- What went wrong: product scope (agent IDE parity with commercial tools) grew while the served model stayed a next-token predictor; the parity matrix itself records the core row "R4 model API integration — NOT_RUN". Inferred: Studio work absorbed Kimi, Codex, DeepSeek and Antigravity capacity in Nov (labs listed as authors in `web-client.md`).
- Open questions: is the agentic-IDE Studio still the intended product shell once R4/Lexlean are merged back (Casey's 13 Dec note says "R4 studio will be the webstudio")?

### MECH-uor-r4-gapfill-03: Desktop client design — Tauri shell, granted-folder sandbox, `UORMEM01`+`UR4SESS1` durable sessions
- Aliases / version names: `src-tauri/`, `uor-desktop-client`, `org.uor.r4.desktop.cowork`.
- What it is: Tauri v2 webview sharing the Studio page; Rust backend linking `uor-r4-integer` and `uor-r4-object-store`; a host-managed loopback `uor-chat` sidecar reached only through Tauri IPC; file access only inside user-granted roots with symlink refusal; model loading checks `UORLUT01` magic and SHA-256 against a `PinRegistry` before parsing; a session is saved as a `UR4SESS1` snapshot wrapped in a `UORMEM01` envelope and stored content-addressed; terminal disabled by default, one-shot native approval valid 60 s, command allowlist; `#![forbid(unsafe_code)]`.
- Problem it targets: D19 (grounded conversation and durable memory first); goals 1–5 in `desktop-client.md` (native under D11, one interface, project folders for coding help, durable memory, fully offline).
- Where: `docs/products/desktop-client.md`; `src-tauri/src/lib.rs`; record `docs/labs/infra-desktop-client-tauri/README.md`.
- Evidence: synthetic seed-5 stack only (469,252 B): 32-step session → `UR4SESS1` 9,782 B, 446 store records, resume `16 + 16 == 32` token-for-token; 25 GUI integration controls (21 in the default matrix) (DOC-CLAIM, cites test names). Object store: unique content expands ~2.17× (32,768 → 70,972 B); cold pull of a 2 MiB artifact through the store 5,725,408 B vs 39,920 B compressed download (DOC-CLAIM).
- Baseline / control used: none (synthetic stand-in).
- Status: paused ("keep `src-tauri/` desktop work on hold until the web Studio works", owner 22 Nov).
- Dates: #2826 (Oct); cowork workbench 8 Nov.
- Why kept / why dropped: paused behind the web Studio. An older plan (`archive/integration/frontend-port-plan.md`, 4 Sep) said Tauri should not be the main client; the owner's 19 Oct decision replaced it.
- Depends on / feeds: MECH-core-28 object store; M3/M4/M5/M7.
- What went wrong: no trained model ever read from the store ("Never tested: any trained model reading from the store", `desktop-client.md`).
- Open questions: none beyond the doc's own six.

### MECH-uor-r4-gapfill-04: Release and artifact chain — Hugging Face repos, checksum ladder, M8 package
- Aliases / version names: `release.yml` (paused), `RELEASE_PIPELINE.md` (R4G1-era, BLAKE3 bundles), HF `caseyallard/*`, private `caseyallard/uor-r4-store`, iCloud `cloud-store`.
- What it is: a chain of integrity checks: whole-file SHA-256 on `UORLUT01` load; SHA-256 of the rotation-snap root set checked against the engine constant ("the model was trained against the same exact geometry the engine uses"); `.sha256` beside release archives; `MD5SUMS` for pod inputs from the HF store; `SHA256SUMS` for project binaries with a recorded parity pass; MD5 round-trip on iCloud upload.
- Problem it targets: reproducibility across five labs and rented machines; preventing unpinned weights.
- Where: `docs/products/releases-and-artifacts.md`; `.github/workflows/release.yml`.
- Evidence: HF repos (DOC-CLAIM table): `uor-r4-m1-model` (two files 86,536,132 and 84,943,328 B); `uor-r4-m2-question-reader` (122,111,038 B, released 30 Nov "on the owner's word", reader line dropped the same day by D92); `uor-r4-m1-discrete`; `uor-r4-fbs-dual-c131`; `uor-r4-geometric-214m` (four 214M float checkpoints, pre-ban, "Historical"); dataset `uor-r4-data`; private store ~2.7 GB data plus binaries and results. GitHub releases: `v0.1` (19 Aug, bundle compiled from SmolLM2-360M-Instruct, a converted transformer) and `v0.1.0-alpha` (8 Sep, qualification withdrawn after the recovery audit).
- Baseline / control used: n/a.
- Status: live (research artifacts); M8 release machinery absent ("Missing today: a release workflow for `UORLUT01`…").
- Dates: HF historical repos published 9 Oct 2026; `release.yml` paused since #2793 (20 Oct).
- Why kept / why dropped: `release.yml` paused because the legacy root crate can no longer build the `r4` binary under the bans; owner chose to repair, not archive, legacy crates (CHARTER §2.4).
- Depends on / feeds: MECH-uor-r4-gapfill-01; MECH-infra-33 (Stitch parity packs).
- What went wrong: two inference contracts still coexist (`docs/inference_contract.md` for R4G1, D11 R1–R5 for the product) (DOC-CLAIM).
- Open questions: whether the 214M float checkpoints should be cited as the programme's best language output (they wrote the only readable prose, MECH-uor-r4-archive-15).

### MECH-uor-r4-gapfill-05: Roadmap-item system and rendered views (PLAN → items → STATE/HANDOFF)
- Aliases / version names: "the one plan" (D77); `docs/roadmap/items/*.md`; `uor-harness loop render`; HANDOFF.md, STATE.md (STATUS.md retired 22 Oct, loop PR 8).
- What it is: 156 work items with front matter (`id, title, milestone, area, status, open_to, needs_gpu, depends_on, scope`) and sections "Why it matters / What is missing / Done when / Cancel if"; STATE.md and HANDOFF.md are rendered from them at a stamped commit and checked with `--check`; PLAN.md holds goal, premises (each with probe and cancel line), owner directions verbatim with UTC time, approved sequences, not-doing list.
- Problem it targets: L-001, "Records that drifted out of date cost this project more than any other failure".
- Where: `docs/roadmap/items/`, `PLAN.md`, `STATE.md`, `HANDOFF.md` (stamp `dd96293762`), `crates/uor-r4-harness` (MECH-uor-r4-code-33).
- Evidence (VERIFIED-LOG, scripted `roadmap.tsv`): 156 items — done 114, held 11, ready 31. By milestone: research 67 (44 done, 15 held, 8 ready), M1 23 done, infra 25, M7 13, M2 9, M3 6, M6 5, M4 4, M8 2, M5 2. Held research items include `hopf-retained-fibre-test`, `e8-orbit-memory-sigmoid-free-iteration`, `r-vsa-hamming-binding`, `r-lawful-pointer-forced-copy-oracle`, `native-geometric-reregister-hinge`; ready: `d5b-coaccess-assignment` (the D5-b routing contest, "never run" since 24 Sep), `icosian-snap-parity`, `scale-probe`, `written-state-count-model`. M4–M8 items are all `ready` with dependency chains back to an accepted model that does not exist.
- Baseline / control used: n/a.
- Status: live; HANDOFF's "Not doing" reads "none recorded".
- Dates: loop PRs 2–9 Oct–Nov (`infra-loop-pr02…pr09`, all done).
- Why kept / why dropped: kept; render-and-check is the L-001 guard.
- Depends on / feeds: MECH-uor-r4-loop-01; milestone bars (MECH-core-40).
- What went wrong: STATE.md's milestone row for M1 still reads "a geometric stack language model good enough to carry chat" while the closing artifact is a next-token predictor with 62.5% verbatim reply overlap (wording drift, VERIFIED-LOG of `STATE.md`). The Hopf retained-fibre test stayed `held` from 25 Oct to the end "until a discrete consumer can use the fibre".
- Open questions: should held research items (Hopf fibre, E8 orbit memory) be revisited under D97's float-training path?

### B. Compute

### MECH-uor-r4-gapfill-06: `uor-pod` — shared GPU pod tool with leases, reaper, ledger and the owner's log (#2037)
- Aliases / version names: `scripts/pod/uor-pod`; compute board #2037; `uor-r4-pod-provider` (Vast adapter crate); `uor-cuda-check-remote`.
- What it is: one CLI for every lab session (identity = lab + session) to see, lease, create, run on, release and delete GPU pods. Leases are JSON files `{lab, session, pod, gpus, purpose, started, expires, renewed, hours}` on the shared laptop under one `flock`; renew ≤ every 30 min; only an *expired* lease may be taken over (re-probed first); one job per GPU under `flock /root/gpuK.lock`; anyone may `reap` pods with no live lease idle ≥20 min (≤2% util); a pod-side reaper destroys its own instance through the provider API; `down` archives `/workspace/uor-r4/{jobs,pods,runs,evals}` and verifies the HF-store upload (file count + SHA-256 manifest) before destroying; every mutation posts one line to #2037 ("a **log for the owner, not a communication channel**"). Bootstrap: pinned Rust 1.97.1, CUDA 12.8, build `uor-r4-training --features cuda`, run `cuda_stack_ops_parity`; the binary cache counts only with parity PASS.
- Problem it targets: idle billing (L-004), cross-lab collisions (L-005), irreproducible binaries (L-014), lost results on destroyed pods (cuda-training.md: "Executable digest UNAVAILABLE (pod destroyed before digests were recorded)").
- Where: `docs/labs/compute.md` (646 lines), `docs/compute/pods-quickstart.md`, `scripts/pod/`, `docs/harness/skills/cost-and-compute-admission/SKILL.md`.
- Evidence: validation 5 Oct on 1×RTX 5090: create→SSH 30–51 s; cold bootstrap 609 s (fetch 326, build 231, parity 42); warm 2 s; parity 31 passed/0 failed/1 ignored; reaper deleted its pod 61 s after lease release (VERIFIED-LOG table in `compute.md`). First validation pod: 30/31 parity tests failed with `CUDA_ERROR_NO_DEVICE` while `nvidia-smi` saw the GPU; cause never identified. #2037 reached 1,293 comments by 18 Oct (course-correction audit).
- Baseline / control used: n/a.
- Status: live.
- Dates: introduced 5 Oct 2026 (`e445ee946`); Vast path 13 Oct; HF-store verified download later.
- Why kept / why dropped: kept; Runpod demoted to emergency backup by D26.
- Depends on / feeds: MECH-uor-r4-gapfill-07 (caps), -08 (wick), MECH-uor-r4-code-33.
- What went wrong: 2-GPU creates failed 15 of 15 times on 6 Oct while 1-GPU succeeded (stock fragmentation); Vast volumes are per-machine, so every Vast pod bootstraps from the private HF store (token bug: HTTP 401 silently fell back to nothing before 13 Oct).
- Open questions: none.

### MECH-uor-r4-gapfill-07: Compute policy and spending regime (caps, GPU policy, providers, CPU bans) — and what was spent
- Aliases / version names: owner caps of 5 Oct ("≤4 running pods and ≤$8/h"); GPU policy table; D24 (no CPU model compute), D26 (Vast default), D84 (owner CPU training program), D86/D87/D88/D89 (donor corpus), D90/D91 ($3 caps), D94 (pods held until Gate 0), D95 (proposed: pods for exploration, wick first).
- What it is: a layered rule set. GPU policy (owner, 5 Oct): RTX 5090 default ("≈1.7–2× a 4090 and ≈25% cheaper per job"), 4090/L40S/6000 Ada explicit, A100/H100/H200/B200 **forbidden** without `--owner-approved` ("Measured A100 = 0.6–0.75× a 4090 for this trainer"). Default shape 2 GPUs per pod. Hard stops are only the caps, the 30 GiB disk floor, a failed run, an owner halt; "Never cancel a healthy run because a self-set budget ran out". Model compute GPU-only (D24) except the named D84 CPU program; never fall back to the laptop.
- Problem it targets: owner cost control while five labs run autonomously; D24's diagnosis that CPU fallbacks produced wrong arithmetic and step times (L-019).
- Where: `docs/labs/compute.md` §§ GPU policy, Vast.ai, Caps; `AGENTS.md` § Compute; `PLAN.md` owner directions 15–16 Nov; `docs/harness/prep/m2-donor-corpus-2026-11-15.md` (amendments 1–6).
- Evidence (DOC-CLAIM unless noted): Vast 13 Oct: verified datacenter RTX 5090 $0.469/h vs Runpod $1.19/h. D87 production: owner approved one 8×H200 measured hour at ≤$56.85/h ("approve the $56.85/h host"), then any ≤$58/h; none listed; 4×B200 at $43.41/h ("Yes, use 4×B200"); "approve 4 pods at $43.41/h for the full 1B … because 1270$ sped is ridiculous"; then one 8×B200 (~$85/h) + 4×B200 beside pod 3, ~$172/h, per-pod guard caps totalling ≤$1,900; projected ~29 h and ~$1,270 for 1B at ~9.5k kept tok/s on one pod. The run was then switched to the DeepSeek API at about $617 for 992.6M tokens, and two pods were "paid for and never used" (MECH-uor-r4-loop-17). D90: Qwen3-0.6B LoRA under a $3.00 cap, spent $2.7427. Sep 25 review: resource ledger "grew 110.9 h in 143 calendar hours. Its limit was raised 109.8 h" (owner's standing extension authority).
- Baseline / control used: n/a.
- Status: live; D94 held pods 30 Nov; D95 proposed 5 Dec (not in DECISIONS.md; see MECH-core decisions table).
- Dates: Sep "no paid compute" (review §11.4) → Runpod 2×4090 pod (Oct 3 runbooks) → caps 5 Oct → D24 12 Oct → D26 13 Oct → D84 1 Nov → D86/87 15–16 Nov → D90 22 Nov → D94 30 Nov → D95 5 Dec.
- Why kept / why dropped: A100+ forbidden on measured throughput of the FP32 trainer ("Revisit after the bf16 Phase 2 parity gate"); the H200/B200 tier was opened only for the donor corpus by explicit owner words.
- Depends on / feeds: MECH-uor-r4-gapfill-06, -08; MECH-uor-r4-loop-17 (D87), MECH-core-38.
- What went wrong: the cumulative ledger had no hard ceiling (limit raised as used); the costliest spend (D87) produced a corpus later found unable to teach the M2 statement read (claude-446, in MECH-uor-r4-loop-17). L-006: compute spent on transformer controls the owner had withdrawn.
- Open questions: total programme cloud spend is not recorded anywhere in this slice (no running total on #2037 is in the repo).

### MECH-uor-r4-gapfill-08: wick — the owner's workstation as free GPU, CPU and corpus store
- Aliases / version names: wick; Wick.
- What it is: Casey's Linux box: Ryzen 9 9950X (32 threads, AVX-512) + RTX 4090 24 GB; NVMe and a ZFS pool `plexpool` (corpus dataset `plexpool/uor-r4-corpus`, zstd) (hardware per `r4.md` MECH-r4 notes; ZFS path per `docs/model/data-and-tokenizer.md:108`). Claude ran in a container there (`local/claude/wick/`).
- Problem it targets: rental cost: "Wick is the owner's own GPU, so there is no rental cost (D86)" (`docs/harness/prep/d41-donor-throughput-2026-11-15.md:81`); owner: "if we are running it locally on wick, wouldn't it be free?" (PLAN, 15 Nov).
- Where: PLAN.md owner directions 15–16 Nov; `docs/harness/prep/d41-*`, `m2-donor-corpus-2026-11-15.md`; `docs/research/notebook/data-tokenizer.md`; `COSTS.md` ("local RTX 4090 (24.5 GiB, **shared with other labs**)").
- Evidence: gpt-oss-20b donor on wick: baseline 241.9 kept tok/s (repeat 233.9); final-channel pre-fill 418.3 (1.73×); "100M kept tokens = 116.8 h of wick keeping the plan, 66.4 h with the pre-fill" (VERIFIED-LOG notebook row in STATE.md). Butterfly V4 served at 1,044 → 1,498 tok/s on one wick core (MECH-uor-r4-loop-20). COSTS.md training figures were taken on wick's 4090 with 13 GiB held by another lab (not comparable).
- Baseline / control used: rented pods.
- Status: live (R4 repo trains on wick in Dec, MECH-r4-19).
- Dates: first in records ~15 Nov (D86).
- Why kept / why dropped: wick throughput (≈240 kept tok/s) made a 1B-token donor corpus a ~49-day job, so D87 moved the donor to rented pods the next day; wick remained for training and serving tests.
- Depends on / feeds: MECH-uor-r4-gapfill-07; MECH-core-38.
- What went wrong: one 24 GB card shared across labs made timing unreadable ("every measurement is time-sliced", COSTS.md); width 512 did not fit 32 GB 5090s either (pipeline-map gap 9). Owner storage warnings: "be conscious of wick's hard drive space and the hard drive space on this local laptop as well" (prep, 16 Nov).
- Open questions: is wick the intended training box for the final model (the R4 repo suggests yes)?

### MECH-uor-r4-gapfill-09: bf16 / tensor-core trainer rewrite and the flash-style fused geometric read (Oct 2026)
- Aliases / version names: Phase 1 (`precision=bf16`, PR #1743), Phase 2a chunked recurrence, Phase 2b flash read (PR #1809, default by #1827).
- What it is: bf16 activations and matmul operands via cuBLAS `GemmStridedBatchedEx` with f32 accumulation; f32 "islands" (parameters, Adam, loss log-sum-exp, eval, export); then a flash-style read replacing the materialised T×T geometric read.
- Problem it targets: training throughput, the binding constraint named by the Sep review (§3.3).
- Where: `docs/compute/bf16-*.md`, `bf16-step-profile-2026-10-05.md`; code `crates/uor-r4-training/src/cuda_stack_kernels.rs`.
- Evidence: Phase 1 gate passed both seeds: 1.217× at the 29M rung on a 4090, dev NLL within 0.0004 nats of f32 (DOC-CLAIM, report). 29M step profile on an RTX 5090: fused geometric read 34.5% of kernel time (backward 25.6%), GEMM 17.4%, RMSNorm 16.6%, elementwise/casts 11.5%, recurrence core 8.3%; ~17% launch gaps (VERIFIED-LOG nsys summary). Flash read adopted under Gate 2 on four 70,609-step runs (433.8M targets each).
- Baseline / control used: f32 trainer, same binary.
- Status: superseded — the trainer it accelerated used cuBLAS GEMM and softmax cross-entropy, which D23/D25 (12 Oct) banned in training; re-allowed only by D97 (7 Dec).
- Dates: 3–8 Oct 2026.
- Why kept / why dropped: dropped with the geometric-stack line (PARKED) under the rule freeze.
- Depends on / feeds: MECH-uor-r4-archive-24 (geometric stack), MECH-uor-r4-code-28 (vendored candle boundary).
- What went wrong: inferred — a week of performance engineering on a training path the owner's rules removed a week later; the rules, not the evidence, retired it.
- Open questions: does D97's float training revive this trainer or start fresh (`uor-r4-ste-train`, MECH-uor-r4-code-10)?

### MECH-uor-r4-gapfill-10: The measured cost audit (`COSTS.md`) — the geometric layer is ~200× a dense layer; L-025's "instrument before run" rule
- Aliases / version names: "Costs, measured (started 18 Nov 2026)"; lesson L-025.
- What it is: one row per stage at a named shape (8,192 vocab, width 512, 12 layers, context 512, batch 24×512) and a rule: "A planned run is refused when a fix above would cut its wall clock by more than **20 %**."
- Problem it targets: L-025: "One day of card time, ~8.5 hours, of which roughly one hour produced everything that was actually learned… **an expensive run started before the cheap thing that would have interpreted it, or refuted it, existed.**"
- Where: `docs/labs/one-model-end-to-end/COSTS.md`; `docs/harness/mistakes/L-025.md`.
- Evidence (VERIFIED-LOG, profile figures in COSTS.md): 1 layer 95.7 ms/step vs 12 layers 792.0 ms → ≈63 ms per layer; "a dense 512→512 matmul of that size is ~0.3 ms, so the geometric layer is **~200x a dense layer** — it is bound by per-element gather, quantise and gate work at low arithmetic intensity, not by FLOPs". Step 0.60 s = 20.5k tok/s at batch 24 (card free); served nearest scan 8,192×512 = 4.2M MAC/token. L-025: a 32,768-step (5.3 h) run trained with a readout already known defective (port address admitted target on 2.3% of rows vs 12.0% for the centroid address on the same weights, found in three minutes); top-1 parity (15.70% vs T2 15.99%) hid a 2.63-bit deficit; a hinge margin of 1.0 that "can never saturate" — a reachable margin was worth 0.94 bits and 30% nearest at equal cost.
- Baseline / control used: dense layer of equal shape (arithmetic), T2 bigram.
- Status: live as a rule; line paused under OPERATING-MODEL rung 1.
- Dates: 18–25 Nov 2026 (first commit on main in the 1 Dec publish, `f8c659072`).
- Why kept / why dropped: kept as practice ("the lab's PLAN carries it as a five-item pre-flight").
- Depends on / feeds: MECH-uor-r4-labs-01/06 (matched transformer and scaling probe), MECH-core-30.
- What went wrong: the cost is structural: per-element gather/quantise/gate geometry is memory- and launch-bound on GPUs, so "no matmul" made training ~200× more expensive per layer than the operation it replaced (stated in source).
- Open questions: is there a kernel formulation (e.g. batched table GEMV, D10-style) that removes the 200× factor, or is it intrinsic to the per-lane rotation/snap design?

### MECH-uor-r4-gapfill-11: Goal arithmetic and the serving-speed ledger (pipeline-map "scale arithmetic")
- Aliases / version names: `docs/model/pipeline-map.md` §§ "The scale arithmetic for the goal", "The gaps, ranked".
- What it is: a quantitative comparison of the FBS one-model line to the goal: tokens 7,512,797 vs Phi-3-mini 3.3T (~440,000×); trainable values 1,112,576 vs 3.8B (~3,400×); context 192; vocab 4,096. Serving per value read: ~64,000 trunk + ~33,000 writer values in 3.73 ms ≈ 2.6×10⁷ values/s against a bandwidth-bound 4-bit ceiling of ~1.4×10¹¹ (68.3 GB/s at ½ byte) ⇒ **~5,000× slower per value than the bandwidth limit**; 98.6% of time in scalar trunk kernels (~57 ns per learnable value, claude-158).
- Problem it targets: the owner's 28 Oct ask to locate the whole pipeline's gaps.
- Where: `docs/model/pipeline-map.md` (introduced 27 Oct, `2e8ef195c`).
- Evidence: exact structured kernels took a served token from 270 to 3,042–3,044 tok/s, hardware mul/div (D80/D81) to 4,829, sorted snap candidates to 6,480 tok/s (byte-identical replies) (DOC-CLAIM citing claude-158…241; overlaps MECH-uor-r4-loop-08). Training: 31,718–41,295 tok/s per RTX 5090 ⇒ 1T tokens ≈ 70–91 days and $3,800–4,900 on 4 GPUs at $0.56/GPU-h, *for a 1.1M-value model*, assuming perfect scaling (no multi-GPU run of one model recorded). Width 128→256 gains +124,850 top-1 rows of 1,460,697 per doubling on human text; width 512 OOM on 32 GB at micro-batch 8 and 4; cross-pod scorer drift up to 2,237 hits.
- Baseline / control used: Phi-3-mini, Llama 3.1, a dense 7B int4 model on the same M1 (19.5 tok/s ceiling).
- Status: live record (frozen 31 Oct ordering).
- Dates: 27 Oct – 14 Nov.
- Why kept / why dropped: n/a.
- Depends on / feeds: MECH-core-30 (FBS trunk), MECH-uor-r4-loop-08/09.
- What went wrong: the line's own arithmetic shows the training budget scaled with a 1.1M-value model; nothing measured the slope beyond width 256 because 512 did not fit.
- Open questions: none new.

### MECH-uor-r4-gapfill-12: Energy measurement methods (Sep T3 marginal method → M5 protocol v3, never registered)
- Aliases / version names: Track T3 (Antigravity, 27–28 Sep), `scripts/integer-m1-energy.sh`; ENERGY_MEASUREMENT_PROTOCOL_V2 (archived); protocol v3 (draft, M5).
- What it is: marginal energy ΔE/ΔN between two run lengths (E(32,768)−E(10,240) over 22,528 tokens) to cancel start-up, sampled by non-root `macmon` `sys_power` (whole-system rail), n=3 repeats, idle subtracted. Protocol v3 adds a four-phase decomposition of a served step (ingestion, routing, memory_lookup, emission), exact per-phase active-parameter accounting, peak-footprint via `vmmap`/`VmHWM`, Student-t CIs.
- Problem it targets: the charter's measured-energy claim; the Sep review's "No joule has ever been measured in this repository" (25 Sep) and the withdrawn hard-coded 3,500 mW (8 Sep).
- Where: `archive/evidence/energy-qualification-20260928.md`, `energy-summary-20260927-233447.json`; `docs/compute/energy-measurement-protocol-v3.md`.
- Evidence: integer bundle 0.004133 J/token (≈476.7→906.7 tok/s with grouped LUTs) vs float parent 0.000960 J/token (1,412 tok/s): integer ≈4.31× the energy (VERIFIED-LOG; number already recorded as MECH-uor-r4-archive-25). The record's own limits: different checkpoints (step 8,348 rounded vs 7,324 float), whole-system telemetry (idle 12.45 ± 1.52 W), one integer repeat with "zero net SoC power". v2's report had a 25.72% power/throughput inconsistency (40.5 W vs 0.003172 J/tok × 17,190 tok/s = 54.53 W) that v3 corrects (DOC-CLAIM).
- Baseline / control used: float parent (not quality-matched).
- Status: v3 "PROPOSED, NOT REGISTERED" for M5; M5 not started.
- Dates: 27–28 Sep (T3); v3 Oct–Nov.
- Why kept / why dropped: n/a.
- Depends on / feeds: M5; MECH-uor-r4-gapfill-21 (physics premise).
- What went wrong: the only energy measurement of the programme found the multiplier-free path 4.3× *worse*, consistent with the cloud review's physics (§5.2: software-emulated products 45–310× slower per product). After D80/D81 no new joule measurement was made in this slice.
- Open questions: whether an M5-protocol measurement of the M1 discrete pair or Butterfly V4 exists outside this repo.

### C. Research-process machinery (the harness as a mechanism of research)

### MECH-uor-r4-gapfill-13: `uor-harness` receipts, roles and skills — instrumenting autonomous labs
- Aliases / version names: `uor-harness` (crate `uor-r4-harness`; Python mirror retired 20 Oct, archived `archive/scripts/harness/`); `docs/harness/` registry.
- What it is: one Rust binary that reads the repo's authorities and emits receipts: `skill use` and `team dispatch` append JSON lines to `docs/harness/ledger/<lab>-<YYYY-MM>.jsonl`; `heartbeat -m <milestone>` every ≤5 min (pm-rules R3); `brief` assembles a context pack; `budget show|scan`; `ratchet d23|d25`; `lint` checks PR bodies; `git install-hooks` adds commit-msg (`Lab:`/`Order:` trailers) and pre-push hooks. Registry: `roles.json` (9 dispatchable roles: architecture-reviewer, experiment-designer, test-methodologist, systems-cost, evidence-auditor, source-falsifier, instrumenter, delivery-reviewer, history-curator; default routes to DeepSeek V4 Pro or Flash), 10 research skills (`research-plan-cycle`, `experiment-prereg`, `cost-and-compute-admission`, `evidence-record`, `panel-scoring`, `native-space-cycle`, `context-hydration`, `expert-dispatch`, `lesson-and-guard`, `uor-research-architect`), `arena.json` (lineage of evaluated configurations; "no transformer or dense comparator by design"), 10 frozen panels (`m2-reply512`, `m2-fresh256`, `m3-memory`, `m4-served`, `m5-cost`, `m6-reasoning`, `m7-parity`, `m7-distribution`, `m8-alpha`, `v5-reply`).
- Problem it targets: "The repo has strong *policy*… but almost nothing that **instruments** it. A session cannot tell from the repo which skill it used, which agents it dispatched, what the milestone headline is right now, what it cost, or which past failure applies" (`docs/harness/README.md`).
- Where: `docs/harness/README.md`, `roles.json`, `arena.json`, `ledger/*.jsonl`, `skills/*/SKILL.md`; code MECH-uor-r4-code-33.
- Evidence (VERIFIED-LOG, scripted): ledger shards hold 2,691 lines: codex-2026-10 987, antigravity-2026-10 779, kimi-2026-10 751, deepseek 115+20, unknown 25, claude-2026-10 13, antigravity-2026-11 1. Kinds: heartbeat 2,545, team 38, claim 36, prep 31, release 25, skill 10, receipt 3, pr 3. Dispatched roles: instrumenter 16, systems-cost 6, source-falsifier 4, history-curator 4, architecture-reviewer 3, others ≤2. `arena.json` has 5 candidates, all 10–12 Oct, all `confidence: provisional` (base-d10 KEEP, addressed-read KEEP, starling-tree KEEP, starling-readout-distill NOT_YET_PROMOTED, m2-whole-path NOT_RUN).
- Baseline / control used: n/a.
- Status: live as code; the receipt layer effectively unused after October (Nov shards: 21 lines).
- Dates: harness README 13 Oct (`0b9977323`); Rust port 13–20 Oct.
- Why kept / why dropped: superseded in practice by the loop (ORDER/REPORT units, MECH-uor-r4-loop-01) and its rendered views.
- Depends on / feeds: MECH-uor-r4-gapfill-14…17.
- What went wrong: the instrument measured presence (heartbeats) rather than the research decisions it was built to expose; the arena never recorded the M1, FBS or Butterfly lines, so "has this configuration already been tested" could not be answered from it (inferred from the 5-row arena).
- Open questions: none.

### MECH-uor-r4-gapfill-14: The lessons register (L-001…L-025) with machine guards
- Aliases / version names: `docs/harness/mistakes/L-NNN.md`; rendered `LESSONS.md`; AGENTS.md top-ten block; `uor-harness mistakes find`.
- What it is: each lesson has front matter (id, date, severity, class, trigger phrases, path globs, milestones, mechanism, guard, evidence, status) and a "What happened" narrative. `mistakes find` surfaces lessons by the files a session is about to touch; some lessons bind to PR-lint gates (`prlint.pivot_at_three`, `prlint.prereg_before_compute`, `prlint.no_cpu_model_compute`, `prlint.headline_vs_registry`, `prlint.org_rules`, `prep.no_prohibited_teacher`).
- Problem it targets: recurrence of process failures across five vendors' agents with no shared memory.
- Where: `docs/harness/mistakes/`, `LESSONS.md` (rendered at `dd96293762`).
- Evidence (VERIFIED-LOG, the register itself): 25 lessons, dated 7 Sep – 19 Nov. Classes: evidence (L-002, 003, 009, 014, 015), compute (004, 006, 012, 019), measurement (007, 010, 017, 020, 025), process (001, 008, 013), coordination (005, 016, 024), delivery (011, 018, 023), assumption (021, 022). 15 of 25 have `guard: none` with a stated reason (e.g. L-005 "the check is 'does this pid belong to me', which is a judgement at the call site"). Science-bearing lessons: L-007 "A failed measurement cloaked as a mechanism negative"; L-008 "48 merged PRs and no milestone moved" (9 Oct: DeepSeek 33 PRs, Codex 15, "each line kept producing a narrower next step whatever the result"); L-010 "A memory gain measured with no no-memory control" (22/40); L-014 a "12x" kernel speed-up retracted because the pod binary did not contain the change; L-017 "A geometric mechanism was fixed by distilling it from softmax, step by step" (owner: "over the course of the night you've abandoned the entire idea of geometry again" → D23); L-020 starling recall 0.964 "when a seed learned" — learning waits for "a heavy-tailed escape from the chance plateau"; L-025 (MECH-uor-r4-gapfill-10).
- Baseline / control used: n/a.
- Status: live; L-025 is the last (19 Nov), although the M2 gate failures of late Nov–Dec are recorded elsewhere (POSTMORTEM-M2).
- Dates: 7 Sep (L-002) → 19 Nov (L-025).
- Why kept / why dropped: kept as the cheapest durable memory across labs.
- Depends on / feeds: MECH-uor-r4-gapfill-13, -15.
- What went wrong: the register captures process failures thoroughly but contains no lesson for the largest scientific errors recorded elsewhere (e.g. the export-gap/teacher-forced-vs-free-running gap, the 62.5% verbatim overlap behind M1, "every address the model had to learn failed"), so it cannot steer mechanism choice (inferred).
- Open questions: none.

### MECH-uor-r4-gapfill-15: The pre-registration sheet corpus and its TEST FITNESS verdicts
- Aliases / version names: `docs/harness/prep/*.md`; `uor-harness prep new|fit`; D22 TEST FITNESS; pm-rules R4 ("No model compute without a FIT prep sheet"), R12 (no bar rules out a mechanism).
- What it is: a nine-field sheet (question, bar, split, seeds, stop rule, cost projection, controls, …) reviewed by a fresh-context non-author for `TEST FITNESS: FIT|NOT_FIT` before compute. R12's four questions before a check gets authority: what it measures; whether that quantity is computable at this stage; whether the instrument can beat the bar in principle; what a fail means.
- Problem it targets: L-012 (compute before pre-registration, bars written after numbers), L-013 (tooling failures recorded as negatives).
- Where: `docs/harness/prep/` (313 sheets); `docs/harness/pm-rules.md` R4/R12/R13; mechanism also in MECH-uor-r4-loop-04.
- Evidence (VERIFIED-LOG, scripted census): 313 sheets: Oct 126, Nov 181, undated 6. Verdict lines: FIT 286, PENDING 13, NOT_FIT 12, other 2. By topic prefix: `cpu-training-*` 85 (the D84 CPU pilot, 4–9 Nov), `one-model-*` 69, `d11-exporter-*` 14, `m2-train-*` 13, `in-space-*` 9, `m1-discrete-*` 7. The D87 donor sheet carries six amendments, each quoting the owner's words for a price change.
- Baseline / control used: n/a.
- Status: live.
- Dates: Oct–Nov 2026; the latest sheets 29 Nov (frame-reader gate).
- Why kept / why dropped: kept; note `pm-rules.md` contains R12 twice (lines 203 and 239), an unreconciled duplicate (VERIFIED-LOG).
- Depends on / feeds: MECH-uor-r4-gapfill-13; MECH-uor-r4-loop-04.
- What went wrong: FIT rate 91% means the review rarely blocked; 85 sheets went to one CPU pilot whose outcomes were stop/copy/termination gates (MECH-uor-r4-labs-30), i.e. the sheet machinery scaled with the number of micro-units, not with decisions (inferred).
- Open questions: none.

### MECH-uor-r4-gapfill-16: Planted-fault gates and render-and-check views (`loop gates`, `gates.json`)
- Aliases / version names: loop PR 4 (gates), loop PR 3 (render), PR 11 (progress window), `loop gates --break all`.
- What it is: a gate is evidence only after a planted defect turns it red. `gates.json` declares 12 gates (stack-contract, fmt-claim-wording, fmt-harness, claim-wording, loop-gates-watch, loop-drive, loop-next-sources, loop-next-wait, loop-next-owner-direction, git-hooks, loop-migrate, loop-review-changes-blocks), each with a declared break (appended text or one literal replacement). A break run is CAUGHT (green at HEAD, red with its text), REFUSED, or DEFECT (stayed green). Verdicts GREEN/RED/REFUSED/UNKNOWN/VOID.
- Problem it targets: gates that "could not fail" (the Sep honesty pass: a security audit that returned literal `true`, MECH-uor-r4-archive-20).
- Where: `docs/harness/README.md` § loop gates; `docs/harness/gates.json`; AGENTS.md "Gate quality".
- Evidence: 12 gates, all with breaks (VERIFIED-LOG, gates.json). All 12 guard tooling and records; none guards a model capability.
- Baseline / control used: n/a.
- Status: live.
- Dates: Oct 2026.
- Why kept / why dropped: kept.
- Depends on / feeds: MECH-uor-r4-gapfill-05, -18.
- What went wrong: n/a (well-founded); the scope is process-only.
- Open questions: none.

### MECH-uor-r4-gapfill-17: The five-lab registry and PM seat (multi-vendor autonomous research)
- Aliases / version names: `docs/harness/labs.json`; pm-rules R1–R13; presence/claims; "the coordinator".
- What it is: five registered labs — antigravity (Google, `agy -p`), claude (Anthropic, `claude -p`), codex (OpenAI, `codex exec`), deepseek (DeepSeek harness, `dsh`), kimi (Moonshot, `kimi -p`, `role: pm`) — each with an open-PR limit of 3; one owner per branch (R1); a heartbeat every 5 min (R3); a roster (R9: "Kimi (PM…); Claude (starling/murmuration read and pods); Codex = Sol… M2, head and writer; DeepSeek (harness plane and invariant-addressed router/memory); Antigravity (fifth lab, currently offline)"); the owner-authenticated `gh` CLI shared by all labs (R11), so every lab posts as one GitHub account (cause of L-024).
- Problem it targets: running several vendors' agents in one repo around the clock.
- Where: `docs/harness/labs.json`, `pm-rules.md`, `presence/`, `claims.json`, AGENTS.md "Seven things".
- Evidence: Sep review §7.3: 107 merged PRs in 7 days, median open-to-merge 1.8 min, 45% of titles corrective, "Autonomous agents ran around the clock, faster than one person can steer. Leadership passed between Codex, Antigravity, Zed/DeepSeek, 'Sisyphus', Kimi and RDC" (DOC-CLAIM, measured via GitHub API in the review).
- Baseline / control used: n/a.
- Status: live; AGENTS.md rule 6 "Never park; never wait" lets each lab run held work on its own pre-run review (D67).
- Dates: labs.json Oct 2026; roster evolves to Dec (relay "coordinator" approvals, MECH-uor-r4-loop open question).
- Why kept / why dropped: kept.
- Depends on / feeds: MECH-uor-r4-loop-01/02/06; MECH-r4labs-02.
- What went wrong: the Sep review named this as a root cause; the charter's answer was more gates, not slower cadence (inferred from D43–D67).
- Open questions: none.

### MECH-uor-r4-gapfill-18: The conformance register (R1–R6) — claim levels `some-true` / `build` / `open`
- Aliases / version names: `CONFORMANCE.md` (generated by `cargo xtask check-model`), `conformance/ids.toml`, `ledger.toml`, `authorities.toml`, `features/*.feature`; universal rules R1–R6 adapted 5 Dec from `uor/template-contract/2` (afflom/verdantUI).
- What it is: every capability is a registered ID with a behavioural scenario before code; test names end in their ID; three honesty levels (`some-true` reproduced from an authority, `build` constructed and validated here, `open` measured never asserted); each row carries an execution scope (reference-only … deployed-production) and serving reachability.
- Problem it targets: claims outrunning evidence (R1 "one source for claims").
- Where: `CONFORMANCE.md`; `conformance/`; `docs/model/STACK-CONTRACT.md` (generated from `conformance/stack/*.toml`).
- Evidence (VERIFIED-LOG, scripted): 33 IDs, all level `build`, all from the teacher-compiled R4G1/TLA era (`r4g1_runtime`, `quantum_cover`, `quantum_lie_jordan`, `teacher_parity_benchmarks`, `rate_distortion_compression`, `skipmix_serving_lane`, …); no ID for M1, FBS, Butterfly V4, D97 or any current model. STACK-CONTRACT has 5 named stack contracts (`fbs-arm-r` current, `fbs-arm-rk` historical, `fbs-arm-rt` candidate `lut-stack/9`, `fbs-b64l-baseline` historical, `fbs-deepseek-scenario-smoke` experimental `lut-stack/10`), each with model/artifact/inputs/mechanisms/evidence/readings/probes/non-claims.
- Baseline / control used: n/a.
- Status: live but stale relative to the model lines; AGENTS.md admits R1–R6 "are not yet byte-bound by a `template.lock`".
- Dates: register from the R4G1 era (Jul–Aug); R1–R6 adopted 5 Dec.
- Why kept / why dropped: kept as the LexLean/Prism template contract (MECH-infra-38).
- Depends on / feeds: MECH-infra-38, MECH-lexlean-r4-01.
- What went wrong: the "single source for claims" never registered the models that closed M1 or drove M2 (inferred from the census).
- Open questions: is the conformance register meant to be rebuilt when R4/Lexlean merge back into uor-r4?

### MECH-uor-r4-gapfill-19: The cloud lab track and the first-principles review (25–28 Sep 2026)
- Aliases / version names: `archive/handoff/cloud-20260928/`; "Wave 1" eight-specialist review + red team; "lab phase 2" (26 Sep); final doc "First-principles review of UOR-R4: can it reach a geometric language model on an M1?" (#820); D0 (`rrarra` stack chosen), D1 transport attribution (#1460), cycle 5 product-key memory (NOT_RUN), S1 D11 port (never started).
- What it is: a Claude cloud-sandbox lab (4 cores, 15 GB, no GPU, no Hugging Face access) that (a) ran parallel specialist agents (mathematics, physics/energy, CS/ML architecture, literature/novelty, programme audit, code verification, a quantization experiment, a state-tracking experiment) with labelled evidence (`Source`/`Measured`/`Literature`/`Derived`/`Hypothesis`), an adversarial red team that spot-checked 31 numbers (3 critical, 11 major, 14 minor defects, all corrected); (b) a second phase on the owner's 26 Sep decisions (weight transfer approved, "Push the hyperbolic direction", offline training in scope); (c) the cycle-4/D1 training runs. The owner then stopped the track ("Stand-down… No run was started after D1, and **S1 was not started**").
- Problem it targets: the owner's request (verbatim in CONTEXT.md): "stress test the computer science, the math, and the physics… diagnose whether or not we have fallen off course", with the founding idea stated as "much like Google's turboquant, but instead of ablating the radial direction, we preserve it, and we use 4 dimensions instead of 2. From that emerged prime least energy riemann manifold routing. Then I realized I could store and recall."
- Where: `archive/handoff/cloud-20260928/HANDOFF.md`, `sandbox/CONTEXT.md`, `sandbox/draft/FINAL_committed.md` (86,601 B), `sandbox/reports/{arch,audit,geoattn_lit,lit,math,physics,quant,redteam,statetrack,verify}.md`, `sandbox/lab/reports/{arch2,exp2,math2,redteam2_feas,redteam2_sci,sys2,train2}.md`.
- Evidence: verified facts table (FINAL §1): accepted D8 model 1,678,466 parameters, 1,048,576 (62.5%) embedding, 629,890 non-embedding; quaternion 2.117 vs ordinary (Householder) 2.092 nats on the 249,856-target dev population; #1014 transformer 2.127 at 30M tokens, #1017 ~1.57 at 150M; 1,362 tok/s per arm (~14 GFLOP/s); serving reads all 1,672,704 four-bit weights per token, 62.7% of reads the output head; active path 21,841 of 666,682 Rust lines (3.3%) (DOC-CLAIM with Source/Measured labels). D1: quaternion transport kept, +0.0711 and +0.0774 nats at MLP 749 over 2 seeds (DOC-CLAIM, #1460). Review verdicts in MECH-20…24.
- Baseline / control used: matched Householder control, 5-gram+cache, historical transformers.
- Status: abandoned (track stood down 28 Sep); conclusions partly adopted later.
- Dates: 25 Sep (CONTEXT) – 28 Sep (handoff).
- Why kept / why dropped: "The owner stopped this track" (HANDOFF); no reason stated in the file.
- Depends on / feeds: MECH-uor-r4-archive-22/23/24 (D8 ladder, joint learner, geometric stack); MECH-20…26 below.
- What went wrong: sandbox-only data (e.g. `c4/data/registry.u16`, 56 MB, "**No.** It was built from this sandbox's Cargo registry") was not rebuildable; the review's §9 path (2I lanes, joules, LUT kernels, retire zeta/prime) was overtaken by the owner's 26 Sep hyperbolic/conversion direction and the 9–19 Oct rule freeze.
- Open questions: why was the track stopped, and did Casey read §7–§11 of the review? Several later decisions (D80/D81 hardware multiply on 28 Oct; tokens/s as metric) match its recommendations a month later.

### D. Mechanisms analysed or measured by the cloud lab track (Sep 2026)

### MECH-uor-r4-gapfill-20: Gain–shape factorisation x = r·u ∈ ℝ₊ × S³ — the founding "TurboQuant in 4-D, keep the radius" quantizer, measured
- Aliases / version names: "like TurboQuant, but preserve the radial direction, in 4-D instead of 2-D" (owner); 4-D gain–shape VQ; 600-cell / 2I shape code; polar 600-cell key codebook.
- What it is: every nonzero x ∈ ℝ⁴ ≅ ℍ factors as x = r·u with r = |x| and u ∈ S³ ≅ SU(2). Quantize r (gain) and u (shape) separately, u on a finite S³ code (120-point 600-cell = 2I, 24-cell = Hurwitz units, E8 = H4 ⊕ φH4). For a 4-block, PolarQuant's angles are exactly Hopf coordinates (math report §2.7), so this is the Hopf data structure used as a quantizer. The review's synthesis (§8.1) shows the same (r,u) object played four roles across the lineage: compression (keep r, quantize u), address ((shell, sector) = (quantized r, quantized u)), key (store/recall), and the missing one, dynamics (r = retention/decay, u = non-commuting rotation; the quaternion analogue of LRU's λ = r·e^{iθ}).
- Problem it targets: low-bit storage of weights, KV and event memory (nanoquantization).
- Where: `archive/handoff/cloud-20260928/sandbox/draft/FINAL_committed.md` §2.1, §6.1, §8.1, Appendix A; `sandbox/reports/quant.md`, `lit.md`, `math.md`.
- Evidence (DOC-CLAIM; labelled Measured/Literature in source): premise correction — TurboQuant, PolarQuant and QJL do not discard the radius (arXiv 2504.19874, 2502.02617, 2406.03482). Prior art — HQMQ (MIT/IBM, arXiv 2605.27646, May 2026): quaternion 4-chunks, radius 3–6 bits, direction q_p·q_s with q_p from the 24-cell; ~5 bits within 0.02–0.03 ppl of fp16; ~3 bits on Llama-3-8B beats a TurboQuant-style baseline (+0.745 vs +1.118 ppl at 3.04 vs 3.15 bits); its E8 extension underperformed the 24-cell. Rate-distortion at 2 bits/dim on a Gaussian (MSE/dim): scalar Lloyd-Max 0.117, 2-D polar 0.119, 600-cell gain–shape 0.107, best learned 4-D 0.106, unconstrained 4-D VQ 0.098, E8P 0.089, 256-D trellis 0.069, Shannon 0.0625. At 3 bits/dim a fixed 120-point polytope (0.071) is worse than scalar (0.035). Quantization agent (d=64, 8-bit norm counted for all): 4-D gain–shape with H4 codes vs TurboQuant-MSE +0.19/+0.30/+0.24/+0.64/+0.93 dB at 1.5/2/2.5/3/4 bits/dim; D4 lattice +0.6–0.7 dB; E8 lattice +0.85–1.22 dB; spherical k-means codes match 600-cell codes (rel. MSE 0.1288 vs 0.1274 at 2 bits); random codes 0.8–1.3 dB worse; dropping the radius inside a 4-block costs 2–4 dB, but separate gain/shape costs 0.3–0.5 dB vs an unconstrained 4-D code. Serving: inner products between 2I codewords take exactly 9 values in ½ℤ[φ]; an integer ℤ[φ] LUT scorer matched float (recall@10 0.483 vs 0.482); quantizing the query costs ~0.12 recall@10 for every codebook — keep the query full precision. E8 (icosian lattice) codewords up to ~2.2 bits/dim are exactly signed-4 integers.
- Baseline / control used: scalar Lloyd-Max, TurboQuant-MSE, k-means, random codes, Shannon bound.
- Status: never integrated as designed (the repo's later E8/H4 codebook tests are MECH-uor-r4-archive-26, MECH-uor-r4-code-06; the addressing contest of 28 Sep found H4-RHT vs k-means-120 "NOT QUALIFIED", confounded by magnitude because "no gain channel in any arm" — `archive/evidence/addressing-contest-2026-09-28.json`; B3 E8P on SmolLM2-360M MLPs triggered its kill rule by 4.89 nats, `b3-e8-smollm2-360m-2026-09-29.json`).
- Dates: review 25 Sep; contests 28–29 Sep.
- Why kept / why dropped: review verdict: "A sound engineering component with about 1 dB of headroom over scalar quantization. It is not, by itself, a breakthrough, and its novelty is low"; "cite HQMQ and IsoQuant; do not claim the idea." "4-D is a weak block size for compression; 8-D, 24-D and trellis codes win."
- Depends on / feeds: Hopf/SH data-structure thesis (Stage 4); MECH-core-19 (icosian snap), MECH-uor-r4-labs-20 (icosian QAT), MECH-r4-04/07.
- What went wrong: the later repo contests dropped the gain channel the review said was essential, so geometric vs ordinary codebooks were compared without it (stated in the contest record: "the geometric-versus-ordinary contrast is confounded by magnitude").
- Open questions: does the current R4 Hopf projection S³→S²×S¹ (MECH-r4-04) keep a quantized gain, i.e. does it implement the review's recommended form?

### MECH-uor-r4-gapfill-21: The energy model of a token — bits moved and instructions retired, not multipliers
- Aliases / version names: physics report F2; lab phase-2 `sys2`.
- What it is: E_token ≈ (bits of parameters and state touched per token) × (pJ/bit) + (instructions × pJ/instruction). DRAM ~5–20 pJ/bit (M1 all-in ≥~9 pJ/bit); at 45 nm an instruction carries ~70 pJ overhead vs ~3 pJ for a 32-bit integer multiply (Horowitz, ISSCC 2014); at 7 nm an int8 multiply ~0.07 pJ; an M1 P-core ~340 pJ per retired instruction (sys2, Derived).
- Problem it targets: the founding premise that removing matmul/multipliers removes the energy ("all I want to do is stop wasting all of the energy on matmul", owner, quoted in LAB_BRIEF).
- Where: FINAL §5.1–5.5, §8.3; `sandbox/reports/physics.md`; `sandbox/lab/reports/sys2.md`; `sandbox/exp/physics/energy_tables.md`.
- Evidence (Derived/Literature, DOC-CLAIM): at 10 pJ/bit — 1B fp16 2.0 GB/token 160 mJ; 1B int4 45 mJ, removing all multiplies saves 0.02%; 1B ternary 16.7 mJ, 0.36%; ⇒ multipliers ≤~0.4% of the DRAM floor (≤3.4% for a cache-resident ternary model). T-MAC LUT kernels cut measured energy 21–61% at equal bit width by removing instructions (arXiv 2407.00088). The then-current integer session was ~10³× above its own floor: 3.695 ms/call ≈ 11–23 mJ/token for a 1.68M model resident in L2, ~79% of step time in software multiply/divide; software emulation 45–310× slower per product than the hardware instruction; 4.4× slower overall on x86 with bit-identical output. sys2 per ternary weight: DRAM fetch ≈18 pJ, P-core processing ≈90 pJ, E-cores at 2 GHz ≈23 pJ, at ~1 GHz ≈7 pJ.
- Baseline / control used: llama.cpp, bitnet.cpp, MLX (proposed, not run).
- Status: analysis; partly adopted (D80/D81 allowed hardware integer mul/div on 28 Oct; serving 3,043 → 4,829 tok/s byte-identical, MECH-uor-r4-loop-08).
- Dates: 25–26 Sep.
- Why kept / why dropped: n/a.
- Depends on / feeds: MECH-uor-r4-gapfill-12; M5.
- What went wrong: D11's "0 hardware multipliers" serving rule optimised a proxy; the review measured this a month before D80/D81 corrected it (stated, §7.2 item 4: "The serving rule optimises a proxy").
- Open questions: none.

### MECH-uor-r4-gapfill-22: 2I group-index lanes — exact non-abelian state tracking (A5 word problem), served as a 120-state integer automaton; and its in-LM failure (B1)
- Aliases / version names: "tracking lanes"; ROADMAP T1(b)/B1 (#1442, #1447); `tracking-lanes` example.
- What it is: a 4-D lane whose transition is an input-selected unit quaternion q_t ∈ 2I (binary icosahedral group, 120 elements, the 600-cell; 2I ≅ SL(2,5), quotient A5). Since A5 is non-solvable, one lane tracks the A5 word problem, which is NC¹-complete (Barrington), while diagonal SSMs, non-gated SSMs and log-precision constant-depth transformers sit in TC⁰ (arXiv 2404.08819). Train continuous, snap each lane to 2I, serve as state = T[state, token], class = C[state]: one byte of state and two table reads per token, no arithmetic. A ℤ[φ] kernel rotates a doubled-coordinate icosian vector with 24 add/sub + 8 shifts.
- Problem it targets: the review's "one theorem-backed job" for geometry: replace the state-transition matrix with exact, cheaply served non-abelian state.
- Where: FINAL §0 item 5, §6.2, §8.4; `sandbox/reports/statetrack.md`, `math.md` (E6); repo test `archive/evidence/b1-finite-group-lanes-2026-09-27.json`, `b1-closure-2026-09-28.json` (Apple M1, binary SHA-256 recorded).
- Evidence: review (Measured, toy scale): A5 with 3 generators to L=512 (chance 0.017): quaternion lanes free parameterisation 0.61 ± 0.48, exact at 512 in 3/5 seeds (5/7 incl. LR sweep), bimodal; the repo's parameterisation q = normalize(e0 + 0.1·raw) ≤0.017 (0/4: "Rotations near the identity commute to first order"); Householder pair 0.71 ± 0.20 (0/3 exact); GRU ≤0.017; diagonal/signed/unit-complex/LRU 0/12. Full 60-letter alphabet: 4 lanes + curriculum reached 1.00 at 16× training length, two seeds. Snapped to 2I: 4 of 5 successful runs 1.000 at every length to 4,096 (fifth 0.984) while float32 originals drifted to 0.74 and 0.62 at 2,048–4,096. WikiText-2 bytes (3-layer, ~0.56M params, 1 seed): diagonal real decay 1.869 bpb, quaternion rotation+decay 1.881, post-hoc snapped to 2I 2.060, STE-snapped in every lane 1.984 (§6.3). Repo B1 (VERIFIED-LOG): Stage A synthetic A5 rerun 36/36 reproduced exactly, 27 served, 17 exact at 4,096; **Stage B in the language model: "subject_verdict = FAIL (per-seed gates: seed 3 A5 0.039 at position 128, text dNLL +0.121)"**; kill rule "keep the better ordinary lanes; retire the geometric (2I) claim from the serving path; keep geometry as codebook and addressing infrastructure"; B1 replication (seeds 4–6, reflection-pair arm) `replication.pass = False`; an earlier record revision that called Stage B complete was withdrawn by independent review on 28 Sep.
- Baseline / control used: Householder pair, DeltaProduct-like, GRU, diagonal/complex SSMs, lane-free stack.
- Status: abandoned for serving (B1 kill, 28 Sep); 2I survives as the icosian snap of transport (MECH-uor-r4-code-05) and holonomy lanes (MECH-core-41).
- Dates: 25 Sep (review) → 27–28 Sep (B1).
- Why kept / why dropped: dropped by its pre-registered kill rule. Review's own limits: "Two learned reflections (DeltaProduct-style) match the capability, so the quaternion/2I edge is *exact, cheap serving*, not unique power"; "S5 is provably out of reach for rotation-only lanes"; "Natural-text perplexity barely moves."
- Depends on / feeds: MECH-uor-r4-gapfill-23; MECH-core-41; MECH-r4-07 (H4 120-icosian experts).
- What went wrong: the capability is real but orthogonal to next-token loss on natural text; integrated into the LM at 1,500 updates it neither tracked A5 in context (0.039) nor helped text (+0.121 nats). Inferred: the learning fragility the review measured (1–2 of 8 lanes converge, needs curriculum) carried into the LM.
- Open questions: was a separate-lane design (the review's "tracking lanes must be *separate* group-index lanes… no additive input") what B1 tested, or lanes inside the additive stack state?

### MECH-uor-r4-gapfill-23: Exactness limits in ℤ[φ] and the lane-mixture design (Krohn–Rhodes); quaternion-frame recurrence as "quaternionic RoPE"
- Aliases / version names: no-go result (math report §2.4); "lane mixture"; geometric primitive h_t = r_t·(q_t ⊗ h_{t−1}) + b_t.
- What it is: (i) **No-go:** any forgetting factor 0 < |λ| < 1 in ℤ[φ] is an expansion in the Galois-conjugate embedding (λ = φ⁻¹ ⇒ coefficients grow by log₂φ ≈ 0.694 bits/step); a dyadic 2^−k fails because denominators grow; so every decay/forget gate must round the state each step, and exactness exists only for pure group-index lanes (2I, cyclic phases). (ii) **Associativity:** (A,b) with A = r·q compose as (A₂,b₂)∘(A₁,b₁) = (A₂A₁, A₂b₁ + b₂), so the recurrence trains with an associative scan; in the frame U_t = q_t U_{t−1} it reduces to scalar-decay linear attention with a data-dependent non-commutative rotary ("quaternionic RoPE"); errors ≤3e-14 (f64), ≤9e-6 (f32), frame drift ≤6e-6 at T = 16,384. (iii) **Design principle** (Krohn–Rhodes): a state = mixture of lane types — exact 2I group-index lanes (A5 factor), cyclic phase lanes (counters), rounded gated reset/decay lanes (flip-flops, memory), optional reflection lanes (S_n). (iv) Integer small rotations q ∝ (2^k, a, b, c), a,b,c ∈ {−1,0,1}: 157 rotations, finest 7.15°, but only 15 have rational norm and only the 24 Hurwitz units have dyadic unit coordinates, so fine lanes need a constant multiply by r/|p| (~36 ops per lane-step vs 16 hardware multiplies); with 3 terms an isometric lane's norm drifted 827× by T = 4,096.
- Problem it targets: what geometry can replace in the four per-token roles (state transport, content access, feature computation/knowledge, readout); the answer is role 1 and relative transport in role 2; knowledge (~2 bits/parameter, Allen-Zhu & Li 2404.05405) stays in parameters.
- Where: FINAL §4.3, §8.2–8.5; `sandbox/reports/math.md`, `arch.md`.
- Evidence: Derived/Measured in the review (DOC-CLAIM here).
- Baseline / control used: LRU, Mamba-2 SSD, PaTH, DeltaProduct (literature).
- Status: never-run as a language model (the recommended Phase-1 "lane mixture" was not built; later uor-r4 quaternion recurrence gates and Hamilton gates are MECH-core-16/17).
- Dates: 25 Sep.
- Why kept / why dropped: superseded by the owner's 26 Sep direction (hyperbolic + conversion) and the D21–D39 rule freeze.
- Depends on / feeds: MECH-uor-r4-gapfill-20, -22; R4's S³ rotor state (MECH-r4-04) and integer RMSNorm/hyperspherical residual (MECH-r4-03).
- What went wrong: n/a (theory); it explains in advance why exact Z[φ] arithmetic cannot carry decaying memory, which later lines (golden integers, icosian holonomy, MECH-core-41/42) re-encountered.
- Open questions: does R4's Q30 rotor state round each step (it must, by this result)?

### MECH-uor-r4-gapfill-24: Golden-gate rotation codebooks (prime-norm icosian words, Parzanchevski–Sarnak)
- Aliases / version names: golden gates; T = (2+φ)i + j + k (prime norm 7+5φ).
- What it is: words c₀Tc₁…Tc_t over the icosahedral group give a prime-indexed hierarchy of SO(3) rotations with asymptotically optimal *almost*-covering (arXiv 1704.02106); after scaling by √(7+5φ) coordinates are exact in ½ℤ[φ]. This is the one rigorous geometric role the review found for primes.
- Problem it targets: a prime-structured, exactly representable rotation codebook for transport lanes.
- Where: FINAL §2.2, §6.4, §8.4.
- Evidence (Measured, DOC-CLAIM): level 1 has exactly 3,600 rotations; covering angle vs Haar-random: mean 9.32° vs 8.83° for a random codebook of equal size, max 30.5° vs 22.8°; level-2 sample of 51,657: mean 3.65° vs 3.65°; near identity (T-count ≤1, 3,660 rotations) mean 13.4° vs 10.0° random.
- Baseline / control used: random codebooks of equal size.
- Status: abandoned (never adopted).
- Dates: 25 Sep.
- Why kept / why dropped: "At practical sizes these codebooks bring exact algebra and navigability, not better compression. The measured hole near the identity makes them a poor fit for recurrences, whose useful transitions are mostly small rotations."
- Depends on / feeds: prime-router lineage (MECH-uor-r4-archive-01/02).
- What went wrong: n/a.
- Open questions: none.

### MECH-uor-r4-gapfill-25: The golden radial bridge (ADR-0003 §5) and the archived prime/angular router stack, re-read 28 Oct
- Aliases / version names: "hopf golden ratio complex - riemannian bridge" (owner, 28 Oct); ADR-0003 fixed-zeta prime routes; semiprime transition experts; n-let context key; prime-route pointer (#1587/#1589).
- What it is: R_φ(z) = φ·E(z) with E: ℂ² → ℝ⁴; it preserves direction exactly (angle, prime direction, Hopf sector unchanged), moving only the radial shell; in ℤ[φ] a shell step is the Fibonacci step (a,b)·φ → (b, a+b) (one add; one subtraction for φ⁻¹). Around it: zeta phases θ_j(p) = wrap(γ_j·log p) per prime atom; semiprime experts e_t = p_{t−1}p_t with gcd(e_t, e_{t+1}) = p_t; n-let key = product of the last k primes; gcd admission; an S³ compute state with Hopf observation h ∈ S² and the fibre phase kept as torsion; choice by least integer energy.
- Problem it targets: the owner's memory of the original prime/angular router's mathematics, re-examined for the FBS pipeline.
- Where: `docs/model/pipeline-map.md` § "The archived prime and angular router"; `docs/reference/adr/0003-fixed-zeta-prime-route-attention.md`; `archive/prime_route_attention_qualification_958.md`.
- Evidence (DOC-CLAIM): golden bridge `IMPLEMENTED_SUBSTRATE`, `PASS_SOURCE_FREE`, "no language result"; ADR-0003 as a whole `RETAIN_STORAGE_RECALL_ONLY` (no prompt-to-address compiler, no address-to-token decoder, no generation loop); learned four-coordinate mixer 4.44% real-vs-permuted vs a 5% gate (#951); prime-ranked pointer hit rate 0.377 → 0.545, memory answers 19/21/23 of 40 vs bar 25; Hopf sector routing 7/512 sectors (#303), 43/512 after a signed projection (#306), MRR 0.0045 vs 0.0743 as a retrieval filter (#430). Per-token cost table: zeta step 2J table reads (J ≤ 512), gcd admission ≤~244 shift-subtract steps for an 8-prime 122-bit key, Hopf observation 8 products + ~5 adds, golden shell step 1 add.
- Baseline / control used: permuted support, relabelled routing.
- Status: abandoned for language; the doc's fit: prime/n-let key → long memory (closest fit), golden bridge → "a level or scale, not a route" (memory tier or confidence shell).
- Dates: ADR-0003 (Aug–Sep); re-read 28 Oct.
- Why kept / why dropped: "Measured as a router, it is negative."
- Depends on / feeds: MECH-uor-r4-archive-01/02/07, MECH-core-02/18/22, MECH-uor-r4-code-15/19.
- What went wrong: the stack never had a decoder from address to token, so it could not be evaluated generatively.
- Open questions: none.

### MECH-uor-r4-gapfill-26: Advertisement-routed content cells (OSPF-like "locations advertise their data") for associative recall
- Aliases / version names: lab phase-2 `exp2`; owner idea "Hamming distances as OSPF-like routing where locations advertise their data" (LAB_BRIEF).
- What it is: memory organised in cells that each publish an advertisement (a centroid); a query ranks cells by their advertisement and scores only keys in the top cells. The rule must include the norm: rank by ⟨q,c⟩ − ‖c‖²/2 (equivalently nearest centroid); the Lorentzian score carries that term through its time coordinate.
- Problem it targets: sublinear content access for long memory without learned MoE routing — the "prime router" role recast as deterministic addressing.
- Where: `sandbox/lab/reports/exp2.md` §1.
- Evidence (Measured in the sandbox, DOC-CLAIM): at 16,384 keys a 256-cell index admitted ≥99.8% of targets while scoring 1.2% of keys exactly (452–456 comparisons per query incl. advertisements, 2.8% of N), for a fixed codebook or per-store k-means; dot and hyperbolic keys tie; storage-order chunks never exceeded 55% even scoring 10%; trained chunk advertisements ≤90% and cost 12.5% of N. Capacity law: a storage-order advertisement's cosine with a member is 1/√c (0.251 at c=16, 0.127 at c=64); content cells 0.44–0.65. ⟨q,c⟩ alone found the right cell 19.5% at one probe; ⟨q,c⟩ − ‖c‖²/2 98.2%. Limit: "The 1–3% result needs queries that are near-copies of their keys."
- Baseline / control used: storage-order chunks, full scan.
- Status: never integrated (cycle-5 product-key memory NOT_RUN; later "address cells" A8 and the writer's kept cells are related, MECH-core-09/10).
- Dates: 26–27 Sep.
- Why kept / why dropped: track stood down 28 Sep.
- Depends on / feeds: MECH-core-09/10 (address cells, admission), MECH-uor-r4-labs-03 (probe addressing), Stage 4 "R4 as prime router".
- What went wrong: n/a; the result's own limit (near-copy queries) is the same failure the later writer admission hit (target cell kept on 2.3% of rows, L-025).
- Open questions: does R4's E8 CSR cell readout (MECH-r4-10) use a norm-corrected advertisement rule?

### MECH-uor-r4-gapfill-27: GCM-L — converting SmolLM2-135M into a κ-Lorentz geometric hybrid (phase-2 plan), and its red-team verdict
- Aliases / version names: GCM-L; "curvature homotopy"; `kappa-conversion.rs`, `kappa_llama.rs` (sandbox).
- What it is: keep SmolLM2-135M-Instruct's embeddings and MLPs at 4 bits; give 8 of 30 layers exact hyperbolic (κ-Lorentz) reads and 22 layers a 64-token κ-Lorentz window plus a recurrent state transported by the teacher's own RoPE rotations; convert by per-layer attention transfer then logit distillation; a curvature homotopy κ → 0 makes the conversion exact at κ = 0.
- Problem it targets: the owner's 26 Sep decisions ("Weight transfer is approved", "Push the hyperbolic direction") and arch2's finding that chat appears at ~100–350M parameters only after 1–11T tokens, while an M1 trains ~0.2B tokens/week at 150M.
- Where: `sandbox/lab/reports/{arch2,train2,math2,redteam2_sci,redteam2_feas,sys2}.md`.
- Evidence (DOC-CLAIM): projected ~70 MB read per token at 2K context vs 316 MB for the bf16 teacher (arch2). Published conversions need 20–100M tokens of attention transfer plus 250–700M of KD (LoLCATs, RADLADS); MOHAWK fully recurrent 3B; total ~3×10¹⁷ FLOPs (train2). Ternary QAT from a pretrained model saturates at ~30B tokens (ParetoQ) — "Go 4-bit first". math2: at read width 64, hyperbolic keys reach 85.5% / 97.4% non-root retrieval on hierarchy tasks where dot keys learn nothing (0.4% / 0.7%); the Lorentz read beats Dot by 0.060–0.067 nats on copies from enclosing scopes, but those are 5.4% of targets; a copy oracle with exact scope gains 0.010–0.020 nats while widening the window gains 0.40 — "the long-context lever is *admission*". Red team: "The three 'exact conversions' are exact only in a limit, where they are dot attention… curvature stays near zero unless forced, and forcing it costs loss"; "Most components are prior art"; M1b as specified runs out of memory on an M1 (771 MB per layer at 4×256).
- Baseline / control used: dot attention, the teacher.
- Status: abandoned (track stood down 28 Sep). The repo's SmolLM2 lineage continued elsewhere: v0.1 bundle (Aug), UORR4V12 "recompiled" SmolLM2-135M in Lexlean (MECH-lexlean-r4-26).
- Dates: 26–27 Sep.
- Why kept / why dropped: red team found the geometric claim empty near κ = 0.
- Depends on / feeds: MECH-uor-r4-archive-15 (Lorentz/HELM-D family), MECH-uor-r4-archive-24 (hyperbolic/Lorentz reads in the geometric stack).
- What went wrong: the conversion route that the evidence supported (approved weight transfer) was reversed by the October bans (D25/D29: no matmul anywhere; later D90 allowed a quantized Qwen3 only as a Studio exemption); D97 (7 Dec) effectively returned to it.
- Open questions: is converting an open model (R4's Gemma-4 QAT detour, MECH-r4-19) now the accepted route?

### MECH-uor-r4-gapfill-28: Zeta-zero phases and prime identifiers measured as codes
- Aliases / version names: zeta token codes, zeta RoPE frequencies, prime ids.
- What it is: using the imaginary parts γ_j of Riemann zeta zeros as phase frequencies or token codes, and primes as token identities.
- Problem it targets: the charter's "prime addresses, zeta phases" mission line.
- Where: FINAL §2.2, §4.2, §5.4; `sandbox/reports/math.md` (e3/e3b).
- Evidence (Measured, DOC-CLAIM): as token codes zeta phases "collide far more than a hash does"; as RoPE frequencies "no better than random sets, and they alias worse than 99% of random sets at N=128"; at log-primes they encode primality. Repo zeta ablation (no retraining, overlapping Wilson intervals): full 86/96, zeta disabled 91/96, H4 disabled 82/96, geometry disabled 66/96. "The golden-ratio rotation is the provably optimal U(1) covering generator." Primes as identity duplicate content hashing; UOR's `uor-addr` κ-labels are "the right identity and deduplication layer".
- Baseline / control used: random frequency sets, hashes.
- Status: the review recommended retiring zeta/prime "in predictive paths"; uor-r4 later built the prime-zeta codebook (MECH-core-08), which lost to random injective nulls (MECH-uor-r4-labs-12).
- Dates: 25 Sep.
- Why kept / why dropped: kept by charter despite the review; later measured negative again.
- Depends on / feeds: MECH-uor-r4-archive-31, MECH-core-08.
- What went wrong: a measured negative (25 Sep) was re-tested at cost in Oct (inferred from the dates).
- Open questions: none.

## 4. Results table

Abbreviations: VL = VERIFIED-LOG, DC = DOC-CLAIM. Paths relative to `uor-r4@55cbc3b`.

| Metric | Value | Baseline | Model / line | Date | Source | Class |
|---|---|---|---|---|---|---|
| Verdict lines in prep sheets | FIT 286, PENDING 13, NOT_FIT 12 of 313 | — | harness | Oct–Nov | `docs/harness/prep/` (script) | VL |
| Ledger receipts | 2,545 heartbeats of 2,691 lines; 38 dispatches; 10 skill uses | — | harness | Oct–Nov | `docs/harness/ledger/` (script) | VL |
| Roadmap items | 156: done 114, held 11, ready 31 | — | roadmap | to 12 Dec | `docs/roadmap/items/` (script) | VL |
| Lessons | 25 (15 with `guard: none`) | — | harness | 7 Sep–19 Nov | `docs/harness/mistakes/` | VL |
| Conformance IDs | 33, all `build`, all R4G1-era | — | conformance | — | `CONFORMANCE.md` | VL |
| Pod cold bootstrap | 609 s (fetch 326, build 231, parity 42); warm 2 s | — | uor-pod, RTX 5090 | 5 Oct | `docs/labs/compute.md` | VL |
| Vast vs Runpod price | RTX 5090 $0.469/h vs $1.19/h | Runpod Secure | providers | 13 Oct | `docs/labs/compute.md` | DC |
| A100 throughput | 0.6–0.75× an RTX 4090 | 4090 | FP32 trainer | 5 Oct | `docs/labs/compute.md` | DC |
| bf16 speed-up | 1.217× at 29M rung, ΔNLL ≤0.0004 | f32 | geometric stack | Oct | `docs/compute/bf16-phase1-report.md` | DC |
| Step kernel shares | fused read 34.5%, GEMM 17.4%, RMSNorm 16.6%, recurrence 8.3% | — | 29M bf16, RTX 5090 | 5 Oct | `docs/compute/bf16-step-profile-2026-10-05.md` | VL |
| Geometric layer cost | ≈63 ms/layer ≈ 200× a dense 512→512 matmul (~0.3 ms) | dense layer | FBS trunk, wick 4090 | 18 Nov | `docs/labs/one-model-end-to-end/COSTS.md` | VL |
| Training step | 0.60 s = 20.5k tok/s (batch 24×512) | — | FBS w512 L12 | 18 Nov | COSTS.md | VL |
| Wasted card time | ~8.5 h used, ~1 h informative | — | one-model line | 18–19 Nov | `docs/harness/mistakes/L-025.md` | DC |
| Margin defect | reachable margin +0.94 bits, +30% nearest | margin 1.0 | FBS hinge | Nov | L-025 | DC |
| Serving per value | ~2.6×10⁷ values/s vs ~1.4×10¹¹ bandwidth bound (~5,000×) | M1 bandwidth | FBS 1.1M values | 27 Oct | `docs/model/pipeline-map.md` | DC |
| Serving speed ladder | 270 → 3,043 → 4,829 → 6,480 tok/s, byte-identical | previous binary | FBS lut-stack | Oct–Nov | pipeline-map | DC |
| 1T-token projection | 70–91 days, $3,800–4,900 on 4 GPUs | — | 1.1M-value FBS | Oct | pipeline-map | DC (derived) |
| Width slope | +124,850 top-1 rows / doubling (128→256) of 1,460,697 | w128 | FBS b64L | Nov | pipeline-map gap 9 | DC |
| Donor on wick | 241.9 kept tok/s; pre-fill 418.3 (1.73×); 100M kept = 116.8 h | A0 | gpt-oss-20b | 16 Nov | STATE.md notebook row | VL |
| D87 pod price | 4×B200 $43.41/h; 8×B200 ~$85/h; ~$172/h for 3 pods; guard ≤$1,900 | $35/h cap | D87 | 16 Nov | `docs/harness/prep/m2-donor-corpus-2026-11-15.md` | DC |
| D87 projection | ~29 h, ~$1,270 for 1B at ~9.5k kept tok/s | — | D87 | 16 Nov | same | DC |
| Studio LoRA | $2.7427 of $3.00 cap | — | Qwen3-0.6B UORR4V13 | 22 Nov | PLAN.md owner directions | DC |
| Studio publish | 455/455 typed, 47/47 Playwright, 7/7 WASM, 0 external requests | — | Studio | 9 Nov | `docs/products/web-client.md` | DC |
| Harness parity | 2 PASS, 1 PARTIAL, ~20 NOT_RUN | Claude Cowork | Studio | 8 Nov | `docs/products/harness-parity.md` | VL |
| Desktop durable resume | 16+16 = 32 tokens identical; 446 records; UR4SESS1 9,782 B | — | synthetic seed-5 | Oct | `docs/products/desktop-client.md` | DC |
| Store expansion | unique content 2.17×; 2 MiB cold pull 5,725,408 B vs 39,920 B | compressed download | object store | Oct | desktop-client.md | DC |
| Marginal energy | integer 4.133 mJ/tok vs float 0.960 mJ/tok (4.31×) | float parent (different checkpoint) | D8 quaternion w256 | 28 Sep | `archive/evidence/energy-qualification-20260928.md` | VL |
| D8 accepted model | 1,678,466 params (629,890 non-embedding); 2.117 vs 2.092 nats | Householder control | D8 learner | 25 Sep | `archive/handoff/.../FINAL_committed.md` §1 | DC |
| D1 transport | +0.0711 / +0.0774 nats for quaternion | no transport | cycle-4 stack, MLP 749 | 28 Sep | `archive/handoff/cloud-20260928/HANDOFF.md` | DC |
| Multiplier share of energy | ≤0.4% of DRAM floor (≤3.4% cache-resident ternary) | — | physics model | 25 Sep | FINAL §5.1 | DC (derived) |
| Software multiply cost | 45–310× per product; 4.4× slower overall | hardware mul | integer session | 25 Sep | FINAL §5.2 | DC (measured) |
| Gain–shape vs TurboQuant-MSE | +0.19 … +0.93 dB (1.5–4 bits/dim); E8 +0.85–1.22 dB | TurboQuant-MSE | quantization agent | 25 Sep | FINAL §6.1 | DC (measured) |
| 600-cell vs k-means code | rel. MSE 0.1274 vs 0.1288 at 2 bits | spherical k-means | quantization agent | 25 Sep | FINAL §6.1 | DC |
| ℤ[φ] LUT key scorer | recall@10 0.483 vs float 0.482 | float | 2I codewords | 25 Sep | FINAL §6.1 | DC |
| A5 tracking (snapped 2I) | 1.000 to L = 4,096 (4/5 runs); float 0.74/0.62 | float32 lanes; diagonal SSMs 0/12 | toy lanes | 25 Sep | FINAL §6.2 | DC (measured) |
| WikiText-2 bpb | diag 1.869; quaternion 1.881; snapped 2.060; STE-2I 1.984 | diagonal decay | 3-layer byte LM | 25 Sep | FINAL §6.3 | DC (1 seed) |
| B1 in-LM 2I lanes | A5 0.039 at pos 128; text ΔNLL +0.121 → FAIL | lane-free stack | stack + 2I lanes | 27 Sep | `archive/evidence/b1-finite-group-lanes-2026-09-27.json` | VL |
| B1 replication | pass = False (seeds 4–6) | lane-free | reflection-pair arm | 28 Sep | `b1-closure-2026-09-28.json` | VL |
| Golden-gate covering | mean 9.32° vs 8.83° random; near-identity 13.4° vs 10.0° | random codebook | Parzanchevski–Sarnak words | 25 Sep | FINAL §6.4 | DC |
| Advertised cell index | ≥99.8% admitted scoring 1.2% of 16,384 keys | storage-order chunks ≤55% | exp2 | 26 Sep | `sandbox/lab/reports/exp2.md` | DC |
| Norm-corrected advertisement | 98.2% vs 19.5% (⟨q,c⟩ alone) | dot rule | exp2 | 26 Sep | exp2 | DC |
| Hyperbolic hierarchy keys | 85.5% / 97.4% vs dot 0.4% / 0.7% non-root | dot keys | math2 | 26 Sep | `sandbox/lab/reports/math2.md` | DC |
| Addressing contest | h4-rht − kmeans120: +0.0021 nats, −1.17 pt recall → NOT QUALIFIED | k-means 120 | D8 quaternion parent | 28 Sep | `archive/evidence/addressing-contest-2026-09-28.json` | VL |
| B3 E8P weights | ΔNLL excess 4.89 nats over RTN-4bit (kill) | RTN 4-bit | SmolLM2-360M MLPs | 29 Sep | `archive/evidence/b3-e8-smollm2-360m-2026-09-29.json` | VL |
| Zeta ablation (no retrain) | full 86/96, zeta off 91/96, geometry off 66/96 | — | T9-era native model | Sep | FINAL §2.2 | DC |
| Sep process | 107 merged PRs/7 days; median open-to-merge 1.8 min; 11 owner decisions in 7 days | — | programme | 19–25 Sep | FINAL §7.3 | DC (measured) |

## 5. Decisions and pivots (as recorded in this slice)

| Date | Decision | Reason quoted | Source |
|---|---|---|---|
| 3 Oct | Transformer comparisons discontinued | owner direction, #820 comment 5971681179 (cited) | `docs/compute/ladder-runbook.md` §1 |
| 5 Oct | Caps ≤4 pods, ≤$8/h; GPU policy (5090 default, A100+ forbidden) | "The cap is the owner's spending rule" | `docs/labs/compute.md` |
| 13 Oct | D26: Vast.ai default, Runpod emergency | "40–60 % cheaper per GPU-hour" | compute.md |
| 25 Sep | (Review, not a decision) asks the owner to rule on D5 vs "no sparse routing", D0-b multiplier, weight use, compute scope, process | "Nothing changes until the owner rules" | FINAL §11 |
| 26 Sep | Weight transfer approved; "Push the hyperbolic direction"; offline training in scope; paid cloud needs explicit go-ahead | owner decisions (verbatim list) | `sandbox/lab/LAB_BRIEF.md` |
| 28 Sep | D0: `rrarra` stack is the main-line core; D1 quaternion transport kept | +0.0711/+0.0774 nats | cloud HANDOFF |
| 28 Sep | Cloud track stood down; S1 not started | "The owner stopped this track" | cloud HANDOFF |
| 28 Sep | B1 2I serving claim retired by kill rule | "retire the geometric (2I) claim from the serving path" | b1-finite-group-lanes JSON |
| 22 Oct | STATUS.md retired; STATE/HANDOFF rendered | loop PR 8 | STATUS.md |
| 28 Oct | D80/D81 integer multiply and divide allowed in serving (floats stay banned) | "allow divide, hold on floats for now…" | PLAN.md owner directions |
| 2–9 Nov | Studio: LLM-style chat window → Claude-desktop shell → Cursor hosted target | owner quotes | PLAN.md, harness-parity.md |
| 15–16 Nov | D86 gpt-oss-20b on wick; D87 DeepSeek V4.1 Flash, 1B kept tokens, $35/h then $43.41/h per pod | "100M is far too small to be useful… how much would it cost?"; "1270$ sped is ridiculous" | PLAN.md; m2-donor-corpus prep |
| 22 Nov | Replace Preact Studio with Foundry + MVM; desktop paused; D90 $3 cap | owner direction | PLAN.md |
| 30 Nov | D94: rented pods held until Gate 0 | owner directive | PLAN.md |
| 5 Dec | Universal rules R1–R6 adopted from `uor/template-contract/2` | — | AGENTS.md |
| 6 Dec | Goal lock and five-rung ladder; "stop white washing the progress and the goals" | owner quotes | PLAN.md Goal / Owner directions |
| 7 Dec | D97 float training allowed | "I feel like this is giving up, but sure yes lets do it" | PLAN.md |

## 6. What went wrong (this slice)

1. **The physics premise was wrong, and the evidence was available on 25 Sep.** Multipliers are ≤~0.4% of the DRAM energy floor; bytes moved and instructions retired dominate. D11's zero-multiplier rule made serving emulate products in software (45–310× per product), and the one energy measurement found the integer path 4.31× worse than float. D80/D81 corrected the rule a month later. (FINAL §5; energy-qualification; PLAN 28 Oct.)
2. **The founding quantizer idea was already published** (HQMQ, May 2026) and 4-D is a weak block size; the measured headroom was ~1 dB over scalar. The later repo contests dropped the gain channel and so could not test the idea as stated (addressing contest "confounded by magnitude"). (MECH-20.)
3. **The strongest geometric result did not transfer.** Exact 2I lanes solve A5 and serve as a 120-state automaton, but in the LM (B1) they failed both the tracking gate (0.039) and the text gate (+0.121 nats). The capability is orthogonal to next-token loss. (MECH-22.)
4. **Geometry on GPUs is gather-bound.** One geometric layer cost ~200× a dense layer of the same shape; serving ran ~5,000× below the bandwidth limit before exact kernels. "No matmul" bought a large constant-factor cost in both training and serving. (MECH-10, -11.)
5. **Compute bought before instruments.** L-025: ~1 of 8.5 card-hours informative; a defect measurable in 3 minutes ran for 5.3 hours. L-014: a 12× speed-up reported from a binary that lacked the change. L-004: six idle billed hours. The D87 corpus (~$617 plus unused pods) could not teach M2's statement read. (MECH-07, -10, -14.)
6. **Rules overrode evidence, then evidence overrode rules.** A week of bf16/tensor-core trainer work (Oct 3–8) was invalidated by D25 on 12 Oct; the approved SmolLM2 conversion route (26 Sep) was closed by the bans and effectively reopened by D97 (7 Dec). (MECH-09, -27.)
7. **Product scope outran the model.** The Studio targeted parity with Claude Cowork and Cursor while the model was a next-token predictor; the parity matrix's "R4 model API integration" row stayed NOT_RUN. (MECH-02.)
8. **Instrumentation measured presence, not decisions.** 95% of harness receipts are heartbeats; the arena stopped at 5 rows on 12 Oct; the conformance register never listed a current model. The lessons register is strong on process and silent on the largest scientific errors. (MECH-13, -14, -18.)
9. **The outside review was not absorbed.** Its §7 root causes ("The goal contract rewards proxies"; "Geometry has no falsifiable role"; "Breadth over depth"; "Autonomous agents ran around the clock, faster than one person can steer") describe the Oct–Dec failures recorded by other groups (POSTMORTEM-M2, TRUNK-SPEC). Inferred: had §9's Phase 0 (joules, missing commutative/no-transport controls, A5 probe) and §11 rulings been taken on 26 Sep, D80/D81 and D97 would have come ~1–2 months earlier.

## 7. Links to other groups

- Product and Studio code: MECH-uor-r4-code-22/30/31/32; LexLean Studio and Qwen3 runtime: MECH-lexlean-r4-27/34/35; Verdant/Stitch/MVM infrastructure: MECH-infra-25…33.
- M1 artifact, FBS trunk, Butterfly V4, D85 state, D87 corpus, D97: MECH-uor-r4-loop-07/13/14/17/20/25, MECH-core-30…38.
- Energy 4.3× and D8 ladder: MECH-uor-r4-archive-22…25; prime-router ancestry: MECH-uor-r4-archive-01/02/07; zeta codebook: MECH-uor-r4-labs-12, MECH-core-08.
- Loop governance (unit, review, sheets): MECH-uor-r4-loop-01…06; R4L fork practice: MECH-r4labs-02.
- Hopf/quaternion data structure: the gain–shape object (MECH-20) and lane theory (MECH-22/23) feed Stage 4 concepts together with R4's S³ rotor/Hopf projection (MECH-r4-04), H4 120-icosian experts (MECH-r4-07), icosian snap (MECH-uor-r4-code-05), Hopf retained fibre (MECH-uor-r4-code-15).
- wick and R4's training: MECH-r4-14/16/19.
- UOR addressing: the review's recommendation that `uor-addr` κ-labels are the identity layer (MECH-28) links to MECH-infra-37.

## 8. Glossary additions

| Term | Definition | First use (this slice) |
|---|---|---|
| `uor-pod` | the shared GPU pod CLI (lease, run, reap, ledger, #2037 log) | `docs/labs/compute.md` (5 Oct) |
| compute board #2037 | GitHub issue receiving one log line per pod event; "not a communication channel" | compute.md |
| lease / takeover / reap | GPU reservation by lab+session; reuse only after expiry; deletion of idle unleased pods | compute.md |
| wick | the owner's Ryzen 9 9950X + RTX 4090 workstation, ZFS `plexpool` | PLAN 15 Nov |
| receipt | one JSON ledger line proving a skill was used or a role dispatched | `docs/harness/README.md` |
| L-NNN lesson | a durable mistake record with trigger phrases, paths and a guard | `docs/harness/mistakes/` |
| planted fault / break | a declared edit that must turn a gate red for the gate to count | harness README |
| TEST FITNESS | non-author review verdict on a pre-registration (FIT/NOT_FIT) | prep sheets |
| arena | lineage registry of evaluated configurations (5 rows) | `docs/harness/arena.json` |
| some-true / build / open | conformance claim levels (authority / built here / measured) | CONFORMANCE.md |
| stack contract | generated record of one model composition (source, artifact, probes, non-claims) | `docs/model/STACK-CONTRACT.md` |
| UORMEM01 | durable memory envelope wrapping history and a UR4SESS1 snapshot in the object store | desktop-client.md |
| gain–shape | factorisation x = r·u, r = |x|, u ∈ S³; quantize separately | FINAL §2.1 |
| HQMQ | MIT/IBM 2026 quaternion KV quantizer (arXiv 2605.27646), prior art for the founding idea | FINAL §2.1 |
| 2I group-index lane | lane whose state is an element of the 120-element binary icosahedral group, updated by table | FINAL §8.4 |
| A5 word problem | tracking a product of A5 generators; NC¹-complete; separates 2I lanes from diagonal SSMs | FINAL §0 |
| golden gates | prime-norm icosian rotation words (Parzanchevski–Sarnak) | FINAL §6.4 |
| golden radial bridge | R_φ(z) = φ·E(z), direction-preserving radial shell map, Fibonacci step in ℤ[φ] | pipeline-map / ADR-0003 §5 |
| GCM-L | phase-2 plan: SmolLM2-135M converted to a κ-Lorentz hybrid | `lab/reports/arch2.md` |
| advertisement (cell) | a memory cell's published centroid used to route queries | `lab/reports/exp2.md` |

## 9. Coverage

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

## 10. Open questions for Casey

1. **The cloud review (25 Sep).** Did you read its §§7–11? It measured that multipliers are ≤0.4% of energy, that your 4-D keep-the-radius quantizer was published as HQMQ, and that exact 2I lanes are geometry's one theorem-backed job. Why was the cloud track stood down on 28 Sep, and should the thesis present that review as the turning point that was not taken?
2. **The gain channel.** Does the current R4 Hopf projection S³→S²×S¹ carry a quantized radius (gain–shape), as the review recommended, or only direction?
3. **2I tracking lanes.** B1 failed in the LM (A5 0.039, +0.121 nats). Do you consider exact non-abelian state tracking still part of what R4 must do (e.g. for prime routing or reasoning), or is it closed?
4. **Total compute spend.** Is there a running total (Runpod, Vast, Hetzner, DeepSeek API, D87 pods) outside the repo? #2037's log is not committed.
5. **The Studio.** Is the agentic-IDE Studio (Cowork/Cursor parity, MVM micro-Linux) the product shell you want R4 to ship in, or a side project?
6. **wick.** Is wick the intended training machine for the final model, and is rented compute now allowed by default (D95 is unratified in DECISIONS.md)?
7. **Conformance register.** Should it be rebuilt around the current model lines when R4 and Lexlean merge back into uor-r4, given that all 33 IDs are R4G1-era?
8. **OSPF-like advertised routing.** The 26 Sep experiment (99.8% admission at 1.2% of keys, norm-corrected rule) is the closest test in this slice of "R4 as a router". Is that the routing you mean by "prime router", or is prime routing about UOR object addresses?
