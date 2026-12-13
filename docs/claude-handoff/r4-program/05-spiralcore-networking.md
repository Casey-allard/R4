# 05 — SpiralCore, networking research and related material

Mapping date: 2026-12-12. Read-only review: two clones at depth 100 (`R4-Laboratories/SpiralCore`, `Casey-allard/shannon`), five web pages, seven uploaded files. Nothing was built, run, pushed or posted. The repositories' own Lean, Rust and Python code was not built or run. A Python port of the uploaded Lean checks was written and evaluated (see the Lean audit section).

Labels used below. **Demonstrated** means code, a proof or a recorded measurement exists and I read it. **Asserted** means it is stated but no artifact supports it. **Verified here** means I checked it myself in this session.

---

## 1. Summary

"SpiralCore" refers to three different things. Planning should keep them apart.

1. **SpiralCore v63–v69 / v8.0 (Matthew Wood's geometric instrument).** These are single-file HTML apps on Netlify (`spiralcore.netlify.app` is v69, `spiralcore-v7.netlify.app` is v8.0). They cite "Wood, M. (2026)", Zenodo DOI 10.5281/zenodo.24395044. The apps build exact E8, H4, D4 and F4 root systems, 15 Cl(0,6) bivector actions on E8 as signed coordinate permutations, BFS operator routes, Bell MF signalling, Kuramoto toys, cellular automata and a GA144 emulator display. The useful mathematics, finite signed-permutation actions with exact inverses, **is already inside R4.** It is the SpiralCore/FBS transport in `uor-r4-core/spiralcore_operator.rs`, and its integer form is the ACTIVE model path, according to the docs copied into the SpiralCore repo.
2. **R4-Laboratories/SpiralCore (Rust).** This is a lossless object-transfer and networking project: about 218k lines of Rust, MIT licence. It provides an exact-reconstruction object core (warm-object reuse, sparse deltas, schema codecs, bounded CA/Kuramoto replay, with zstd/raw controls). It runs over authenticated QUIC and TLS, through a Linux TUN packet tunnel, and as an **MVM guest-to-guest mailbox and FlowMux over vsock** (Firecracker and Apple HVF). Its evidence discipline is unusually good: source-pinned runs, both directions metered, failures retained. Single-host and shaped-link measurements are real. **WAN qualification, multi-tenant concurrency, an installed release and FIPS are all explicitly open.** There is no browser or WASM target.
3. **"SpiralCore v4 Coupler" uploads.** These are a Lean monolith, a blueprint PDF and three HTML blueprints. Together they describe a "five-demarc, 17-fault fail-closed" edge contract: ternary dual-rail, Bell 2-of-6, Margolus dipole, CA 184/110/30, a GA144 18-bit seam, H4 15×8 fibres, a Kuramoto clock, PIFSO optics, an 8 MiB card, and Talos Linux deployment. **The Lean file proves small true finite facts plus a computation-checked unit-test ladder.** It proves nothing about Kuramoto dynamics, H4 geometry, GA144, optics or networks; those appear only as named integer constants. The hardware layers are explicitly not built.

The other items:

- **shannon** is a separate mathematics project on the Shannon capacity Θ(C₇). It is not a networking protocol. It is a large Mathlib formalisation: 74 files, about 20k theorems. Its Lean hygiene is serious: no `sorry` or `native_decide` outside comments in a heuristic grep, and an axiom whitelist. Its GitHub Pages failures are most likely caused by the classic branch-based Jekyll build choking on a 730 MB repository and on Liquid-like `{{` in research Markdown (section 3).
- **holohub.io** is Hologram Technologies' content-addressed "drop-in Hugging Face Hub". It is built on UOR research and uses a Lean-proved hub kernel checked in the browser. **It is the most immediately relevant external item for the studio: it is a weight-distribution channel.**
- **The spectral-property upload** is a Phys.org news item about Aponte et al. (2026), *Mathematics* (MDPI), on property (ωπ) and tensor products. It has essentially no bearing on R4's finite-dimensional harmonic machinery (section 5.7).

**Bottom line for the studio.** The near-term value from this cluster lies in three pieces:

- `uor-r4-object-store`, the exact UOROBJ01 store, a candidate for WASM and OPFS;
- the object-v1 warm-delta idea, for model and shard updates;
- HoloHub, for verified weight hosting.

SpiralCore's carriers (QUIC, TUN, vsock) do not run in a browser. Using it as transport for the browser-served API, or for distributed inference, is later-phase work that needs a WebTransport or WebRTC mapping that does not exist yet.

---

## 2. R4-Laboratories/SpiralCore repository

**Identity.** <https://github.com/R4-Laboratories/SpiralCore>. The depth-100 clone shows 264 commits, the newest on 2026-11-25 (`eae2160e`, "Record watcher-owned shutdown under signed audit contention (#337)"). It has 27,054 files and is 631 MB on disk, mostly `references/` (PDFs, zips, the v68 cockpit JSON) and `archive/`. There are 29 GitHub workflows. The original code is MIT. Imported material keeps its own terms (`LICENSING.md`, `PROVENANCE.md`). `AGENTS.md` makes issue #42 the delivery authority and requires zero fidelity loss, metering in both directions, and keeping failed gates.

**Tagline.** "Move fewer bytes. Reconstruct every byte. Measure the compute cost."

### 2.1 Code layout (Rust lines per crate directory)

| Crate | LoC | Role |
|---|---:|---|
| `spiralcore-transfer` | 58,736 | Shared object core, demo CLI, verified storage |
| `spiralcore-mvm-live` | 37,449 | Native MVM witness (Firecracker / HVF guest and host roles) |
| `spiralcore-mvm-adapter` | 18,461 | Canonical MVM mailbox mapping |
| `spiralcore-mvm-flowmux` | 10,394 | Paired stream over vsock port 5253 |
| `spiralcore-gateway` (+`-core`) | 6,915 | Authenticated QUIC object service; Linux TUN paired L3 tunnel |
| `uor-r4-object-store` | 6,149 | **Buildable** extraction of UOR-R4's UOROBJ01 ordered 32-byte ternary DAG (BLAKE2b-12 ids, manifests, peer pull with budgets). Only dependency is `sha2`. |
| `uor-r4-float-train`, `-training`, `-core`, `-integer`, `-discrete` | ~13.6k | **Model-source reference copies** from uor-r4 (FBS projection, Hamilton sheet, CUDA kernels). They have no `Cargo.toml` and do not build; `PROVENANCE.md` calls them "integration context". |
| storage-windows, directory-macos, mvm-guest, journal-host | ~3.4k | Platform pieces |

The total is about 218k lines of Rust. Packages are standalone Cargo crates pinned to Rust 1.97.1, with no workspace. `references/` also holds the historical Python prototypes (`Spiralcore_Runtime.py` v6.3, 2,291 lines; `Spiralcore_v3_in_progress.py`) and the hosted v69 HTML as `index.html` (1.03 MB, title "SpiralCore v69 — Geometric Instrument and Scores").

### 2.2 What is demonstrated (README and evidence docs; I read the reports, I did not re-run them)

- **Object gateway, shaped 80 ms / 10 Mbit/s, three paired trials.** Exhaustive Combined used 33.9 MB of captured IP bytes and finished in 31.0 s. Prepared whole-object zstd used 58.1 MB and finished in 49.9 s. All 288 deliveries reopened exactly. Source is pinned to `30792f17`.
- **Packet tunnel (raw, zstd, fast zstd) over TUN and QUIC.** The campaign ran 32 sessions with 256 exact receipts. It recorded 3,027 congestion drops and kept honest losses: fast zstd was slower on the fast link.
- **Installed MVM, two real guests.** Linux/Firecracker Combined used 62.5 MB of canonical bytes against 107.3 MB for zstd, with lifecycle 6.39 s against 8.81 s. macOS/HVF showed similar ratios.
- **Durable mailbox on Firecracker and HVF.** Clean delivery and lost-receipt retry both passed. One installed pair completed **2,049 durable transfers** in one session: median 1.764 s stage-to-settlement, p95 1.878 s, all 526,593 payload bytes read back. The first larger trial stopped at 1,480 transfers, and that failure is recorded.
- **Warm repeat between installed guests (4 KiB object).** The cold transfer took four signed Calls and 4,658 object-v1 bytes. The exact repeat took one Call and 190 bytes, which is 74–78% fewer bytes at the vsock and socket observation points.
- **Windows FlowMux.** 64 MiB passed through each direction on three Windows SKUs in a single process. Two earlier deadline failures are recorded.

### 2.3 What is explicitly open (the repo's own words)

Still open:

- current-source two-host Internet WAN qualification;
- multi-tenant and concurrent capacity;
- cross-host durable delivery;
- the full installed package release;
- signed-runtime and audit-interface custody;
- a FIPS 140-3 profile (no validated profile exists today, issue #83);
- other packet-attachment platforms.

The README says energy savings are not inferred from CPU, and that "the wider geometry/E8/routing work … [is] not automatically enabled routing mechanisms in the packet gateway."

### 2.4 Assessment

This is solid systems engineering with careful scoping. Its novelty is application-layer exact-reconstruction transfer, related to SCHC (RFC 8724) and rsync/zsync-style delta transfer. It is **not a new routing or OSI protocol**, and the README says so. The 600-cell and E8 "routing" in the HTML lineage is explicitly symbolic and non-routable. The archived R4 lab reviews from 9–14 Oct (`archive/labs/spiralcore-*`) reached the same split. They KEEP the finite E8 action machinery and the byte transport. They treat the proposed SpiralCore attention head as "an unqualified proposal", with several advertised guarantees "incorrect".

### 2.5 Connections to R4

- **Model math (already integrated).** `docs/geometry/spiralcore.md` and `docs/mechanisms/spiralcore-fbs.md` describe the FBS projection: y_j = A_j x_σ(j), where A_j is a composed signed permutation from 15 Cl(0,6) bivectors (B² = −I, so B⁻¹ = B³) acting on 16 roots of one E8 orbit. This is a gather plus a sign flip, with no matmul or softmax. The float form is "READY". The integer form (`uor-r4-discrete`) is ACTIVE. The doc itself flags the open capacity question: one atom per output block against a dense mix has "not been compared".
- **Storage and weights (`uor-r4-object-store`).** This is the same UOROBJ01 format R4 uses, which makes it a natural studio component for weight and shard caching with exact verification. Its single dependency (`sha2`) suggests it could target `wasm32` with an IndexedDB or OPFS backend instead of files. That is not done or checked yet.
- **MVM.** SpiralCore's MVM is the *native* `tinylabscom/mvm`, plus Casey's fork, on Firecracker and HVF. The studio's MVM is described as running in the web studio. Whether these are the same codebase with a browser backend is an open question (section 8).

---

## 3. Casey-allard/shannon repository

**Identity.** <https://github.com/Casey-allard/shannon>. It started 2026-11-26 from an autonomous-agent request: "What is the Shannon capacity of a 7-cycle? Discover the exact proof in lean4" (`notes/ORIGINAL_REQUEST.md`). The depth-100 clone shows 126 commits; the newest is "Stage 32 Rev 79" on 2026-12-12. It has 7,095 tracked files totalling **≈730 MB**. It uses Lean `v4.32.2` and Mathlib `v4.32.2`.

**Contents.**

- `ShannonC7/` has 74 `.lean` files. I count about 20,031 `theorem`/`lemma` declarations, which is consistent with the README's 20,010.
- A heuristic grep finds `sorry` and `native_decide` only inside comments or docstrings.
- `scripts/verify_axioms.sh` whitelists `{propext, Classical.choice, Quot.sound}`.
- There are three arXiv-style manuscripts with `verify_paper.py`, an E2E verification suite, and about 33 research campaign directories.

**Claims.**

- The Tier I Lean-certified lower bound is Θ(C₇) ≥ 3.258840066218353, at d = 340 (`Wave26Lower.lean`). The README says this beats Gao, Buys–Polak–Zuiddam and Tandon (3.25883262). The upper bound is Lovász's ϑ(C₇) ≈ 3.3176672.
- A larger 700-coordinate construction claims 3.2588407547 (Tier II, independently replayed). The strongest full Lean proof for it is 3.2588407505.
- Other claimed results: Θ(C̄₇) ≥ 2.0565993; Θ_lin(C̄₇) = 7^{1/3}; finite powers α(C₇^d) through d = 20; many "obstruction" theorems.

**Assessment.**

- If the Tier I bound holds as stated and is new, it is a publishable improvement, and the Lean certification makes it checkable.
- I did not build it. A `lake build` plus `verify_axioms.sh` is the check to run before any external claim.
- The README's register ("HISTORIC FIRST-EVER", "shatters", "world records", dozens of model-run "Chairs") will hurt credibility with mathematical reviewers. The papers should lead with the certified statements alone.
- **Connection to SpiralCore or networking: none directly.** This is zero-error information theory. The thin thematic link is that ϑ uses orthonormal representations on spheres and circulant spectra.
- **Connection to R4: methodological.** The pure-kernel Lean discipline, axiom audits and Tier I/II separation are a good template for R4's own claims.

### 3.1 GitHub Pages failures: likely cause (from the files; not fixed)

Findings:

- There is **no `.github/` directory, no `.nojekyll`, no `_config.yml`** and no `index.html`. Pages must therefore be using the *classic "Deploy from a branch"* builder, the automatic `pages build and deployment` run, which runs **Jekyll over the whole published folder**.
- The GitHub API for Pages and builds was not reachable from this session (HTTP 403 via proxy), so I could not read the failing log. What follows is inference.

Likely causes, most probable first:

1. **Size and time limits.** If the source is the repository root, Jekyll must process 7,095 files and about 730 MB. That includes multi-MB `.lean` files (`AlphaC7Quad.lean` is 22 MB), a 29 MB JSON, `.qgraph`, `.npz`, PDFs and tarballs, plus 1,231 Markdown files, one of them 878 KB. GitHub Pages builds time out after about 10 minutes, and published sites are capped at 1 GB. A build that size, with kramdown converting heavy LaTeX-laden Markdown, can plausibly hit the timeout.
2. **Liquid parsing of research Markdown.** Jekyll runs Liquid on every Markdown file *before* Markdown conversion, so code spans give no protection.
   - `research/saturn_geometry_c7/saturn_dual/REPORT_SATURN_DUAL.md:14` contains `1_{{0,1}^d}`. That opens a Liquid output tag that does not close until a `}}` on line 21, swallowing seven lines of math.
   - `docs/archive/TEST_INFRA.md:171` contains `s!"{{ ... }}"`.
   - Depending on the Liquid error mode these produce syntax errors or garbled output.
   - `{%` occurs only in binaries, which Jekyll copies without processing.
3. **Build churn.** There were 64 commits on 12-10, 36 on 12-11 and 19 on 12-12. Each push triggers a build, and superseded or overlapping builds show up as cancelled or failed runs. This is cosmetic, but it can make "repeated failures" look worse than they are.

If the Pages source is `/docs` rather than root, cause 1 mostly disappears. Cause 2 still applies through `docs/archive/TEST_INFRA.md`, and the 878 KB archive Markdown is still slow.

**Suggested fix (Casey's call).**

- Publish a small site via an Actions workflow (`actions/upload-pages-artifact`) built from a curated `site/` folder.
- Alternatively, add `.nojekyll` to serve files raw.
- Or add `_config.yml` with `exclude: [research, ShannonC7, external, search, verify, paper, arxiv_*]` and wrap Liquid-like passages in `{% raw %}`.
- Confirm against the Actions log for the "pages build and deployment" run.

---

## 4. Sites

| Site | Fetched? | What it is | Evidence vs assertion |
|---|---|---|---|
| <https://spiralcore.netlify.app/> | Yes (WebFetch) | **SpiralCore v69**, build CC69-001, a single-page "Geometric Instrument and Scores". It builds D4, F4, E8 (240 roots, 15 orbits × 16) and H4 (120 icosians). Cl(0,6) operator actions on E8 give 3,600 labelled records over 2,580 directed pairs. It has BFS routes, IPv4-shaped and RFC 3849 symbolic addresses, Bell MF/R1 2-of-6 PCM with Goertzel decode, and a file "score" codec (4096-byte blocks → route choices → audio). It states that the score is **larger** than the source file. | Self-checks are reported in prose and the browser badges; no source is shown on the page, though the HTML is the source. R4's 9 Oct review read it and confirmed the E8 root, action and inverse machinery exactly. Disclaims being IP or controlling telecom gear. |
| <https://spiralcore-v7.netlify.app/> | Yes | Despite the URL, it serves **"Spiral°∆•Core v8.0 — Deterministic Edge OS / Programmable Browser OS"**. It shows an H3 disdyakis triacontahedron, an H4 "Grand Antiprism" (100 vertices), a Kuramoto circle (credited "Carolina Johnson (2025)"), a GA144 8×18 emulation display, 240.0.0.0/4 and fc00:0240::/32 sandbox addressing, a "vPC-3 web quorum", barcodes and Mandelbrot skins. Cites Wood, M. (2026), Zenodo 10.5281/zenodo.24395044. | Visualisations and labels ("SELF-TEST 9/9 GREEN") with no test detail. Polyhedron counts are standard facts. |
| <https://spiralcore-cpu.netlify.app/> | Yes | Serves the **"SpiralCore Pin-83 Unified Workbench"**, the same content as the uploaded HTML (§5.5). | Interactive; correct standard facts (600-cell has 720 edges, degree 12, diameter 5), plus declared mappings. |
| <https://spiralcore-coupler-osi-stack.netlify.app/> | Yes | Serves the **"Heterogeneous Coupling Joint — 3D Blueprint"**, the same content as the uploaded HTML (§5.4). | Assertions and visuals. Its own gate count is inconsistent (15, 18 and 20 in different places, with "Fault 2" listed twice). |
| <https://holohub.io/> | WebFetch got metadata only; **Firecrawl scrape succeeded** (home and `/app/`) | **HoloHub**, by Hologram Technologies: "The Open Platform for Sovereign AI … self-verifying models … Trust the file, not the host." Objects are addressed by hash, and the device checks any copy from any source. "Built on research by the UOR Foundation." It lists third-party models (Qwen, Gemma, Whisper and others; "Browse 3.2M models", a mirror index). `/app/` is the "Hub kernel" (`holo://hub-kernel`, source `Hologram-Technologies/hub`): a small decision function with 104-byte resolve facts in and a 3-byte answer out. It is "Proved in Lean when this app was built" and "109 of 109 examples give their proved answers in your browser", with a blake3 fingerprint shown. | The Lean proof itself was not inspected; the claim is linked to a GitHub Actions attestation. **Directly relevant**: a candidate registry and CDN for R4 weights, with in-browser verification. |

---

## 5. Uploaded files

### 5.1 `SpiralCoreUnified_v4.lean.txt` (17.6 KB)

See the full audit in §6. In one line: four theorems, no Mathlib, no escapes. It contains genuine small finite proofs plus a `decide`-checked regression ladder, and it does not model the physical or network concepts it names.

### 5.2 `SpiralCore_v4_Coupler_Engineering_Blueprint.pdf` (8 pages, Skia print from Chrome on Android, 2026-12-11)

**Claims.**

- Five demarcs and 17 faults "proved to halt fail-closed in Lean 4 v4 & C11".
- A "25 KB zero-malloc C11 edge binary", `spiralcore_v4_edge.c`.
- An outside-in clock hierarchy: SNTP/NTS or PTP → Talos host → container → "Carolina Johnson (2025) N=2 Kuramoto coupler", with wrapped-arc ODE dΔ/dt = Δω − 2K sin(Δ/2).
- An 8 MiB card of 1,024 × 8,192-byte blocks, with a RAW bypass that caps expansion at +56 bytes and a 32:1 decode cap.
- Measured payload ratios: JSON telemetry 0.135× in 422.8 µs ("≈20× faster than Python"); source code 0.979×; random hashes 1.001×, against 1.135× in old v8.
- A parity matrix across Lean v4, C11, v8 Python and v9 bare-metal ELF64.

**Demonstrated vs asserted.**

- The Lean parts match the uploaded file: the 17 faults, the constants, and the three `omega` theorems.
- The C11 binary, the timings and the compression ratios are **asserted**. No C source or logs were supplied.
- "Proved" for the Kuramoto/PIFSO rows means a *discrete integer comparison gate*. The PDF itself labels these "DISCRETE GATE", which is accurate.
- Its "standing non-claim" rules are a healthy practice: silicon not fabricated, ternary never on the IP wire, the 15 Bell layers not equal to the 15 fibres, CA orbits not equal to Kuramoto time, and "forced-red" testing.

**R4 relevance.** Low. The bounded-decode admission and RAW-bypass ideas are generic, sound codec hygiene: never expand by more than a header, and cap decompression ratio. The key caveat is that the cap only protects if the *decoder* enforces it while it decompresses (§6).

### 5.3 `SpiralCore_Talos_Linux_Demarc_Blueprint.html` (55 KB; no external scripts, no network calls)

This is the earlier **v3 / 14-fault** version of the same contract, mapped onto Talos Linux seams:

- apid mTLS, trustd, Cilium CNI;
- `time.SyncController` → container → Kuramoto coupler;
- "Card Slot 1" (8 MB storage) and "Card Slot 2" (SPAN mirror / Null0).

It records honest gaps:

- "v8.py currently fails-open (3-peer Web vPC failover) and v9.c currently paints red bar & loops".
- "Next Bridge: Port v3 14-Faults → v9.c".

It is architecture prose and an interactive diagram, with no measurements. Relevance to the studio: none now. Talos is a server OS choice, and the studio is browser-first.

### 5.4 `SpiralCore_Heterogeneous_Coupling_Joint_Blueprint.html` (127 KB; Tailwind and three.js r128 from CDNs)

This is a 3D "electro-optical" blueprint. It describes a transducer joint across Pin-83 quaternions ↔ Bell 2-of-6 ↔ CA 184 ↔ GA144 F18A words ↔ 2-mirror PIFSO optical hops. It is labelled "NOT FABRICATED SILICON" and "not a general-purpose CPU", and it uses a cybernetics frame (Ashby, Beer, Bateson).

One correct structural statement: **2I (order 120) ⊃ Q₈ (order 8) gives a 15 × 8 coset quotient.** Q₈ is the Sylow-2 subgroup of 2I ≅ SL(2,5). It also separates real structure from "coincidental echoes" of 8, which is good anti-numerology hygiene. The "Joint Under Load" tester is a JS simulation of the same guard ladder. Gate counts are inconsistent (15, 18 and 20). Proposed niches include chiplet control planes, SCADA bridges and SEU-tolerant links. Relevance to R4: none for the studio.

### 5.5 `SpiralCore_Pin-83_Unified_Workbench.html` (502 KB; same CDNs)

**Contents.**

- A declared bijection of the 118 elements onto the 120 H4 icosians: seed 83 (mod 120), with antipodes 83 and 84 as controls. The file labels this "DECLARED_ASSIGNMENT_NO_CHEMICAL_EQUIVALENCE_CLAIM".
- An Fm-255 laser-spectroscopy reference (PRL 136, 192501).
- A 15-field PubChem/IUPAC coverage audit.
- A **v69 symbolic IP overlay** (128.O1.O2.O3 ↔ RFC 3849 IPv6 mirror, 120/120 round-trip).
- A 600-cell L2 "switch fabric" computed in Z[√5]: 720 edges, degree 12, diameter 5, with BFS and ECMP counts.
- The observation that all 1,440 directed edges cross between the 15 Q₈ cosets. This is consistent: elements of one coset gQ₈ have inner products in {0, ±1}, never φ/2.
- A Bell MF simulator, and CA/GA144 labs.

**Assessment.** The geometry is correct and computed exactly. The periodic-table and nuclear-physics parts are unrelated to R4 and carry reputational risk if they are associated with the AI product. The network overlay is explicitly symbolic, "not public BGP/IPv4 routing".

### 5.6 `spiralcore_v4_3d_visualizer.html` (69 KB; self-contained)

This is a three.js-style visualiser of the v4 demarcs on an OSI column:

- L7 "LLM / A2A";
- L6 "SPC7 / MMU";
- L3 "IP / H4 / E8";
- L2 "5-VLAN / 600c".

It also shows an IP-underlay versus 5-VLAN overlay view, an "AI Tokens, Context MMU & 8 MiB Cards" tab, and forced-red fault buttons (SEU, TTL = 0, "E8 S0→S1 leak", 680:1 zip-bomb, Kuramoto slip). It states that security lives on the IP/WireGuard underlay (REG-056). This is the only SpiralCore-v4 artifact that mentions LLM tokens. It is a concept visual, with no model or token data behind it.

### 5.7 `mathematicians-spectral-property-survives-combinations.pdf` (5 pages)

**What the upload is.** A Phys.org news article dated 2026-12-07, "Mathematicians prove a spectral property survives certain combinations used in quantum mechanics", provided by ESPOL (Escuela Superior Politécnica del Litoral, Ecuador).

**The paper.** Elvis Aponte et al., *The Spectral Property (ωπ): Equivalent Operators in Functionals, Families of Operators, and Tensor Products*, **Mathematics** (MDPI), 2026, DOI 10.3390/math14040593. The DOI pattern implies vol. 14, issue 4, article 593.

**Content, as reported.** Property (ωπ) is a Weyl-type property for bounded operators on Banach spaces: σ(T) \ σ_usf(T) is exactly the isolated eigenvalues of finite multiplicity. The reported results are:

- it is preserved under nonzero scalar multiples;
- it holds for Toeplitz operators and for convolution operators on L¹(G), G a locally compact abelian group;
- if T and S are isoloid (polaroid) and satisfy (ωπ), then T ⊗ S does, and so does f(T) ⊗ g(S) for injective analytic f, g (Riesz calculus);
- every continuous family of (ωπ) operators is an upper semi-Fredholm static family, and the converse fails.

**Relation to R4's math (candid).**

- **In finite dimensions the property is vacuous.** Every operator on a finite-dimensional space is Fredholm, so σ_usf = ∅, and σ(T) is a finite set of eigenvalues, each isolated with finite multiplicity. (ωπ) therefore always holds. R4's computational objects are all finite: degree-truncated spherical-harmonic bases, the 120- or 240-element root sets, signed-permutation actions and integer tables. None of this is touched.
- **It becomes relevant only in an infinite-dimensional formulation.** For example: Laplace–Beltrami on L²(S³) or L²(S²), convolution or "attention" operators on L²(S¹) (S¹ = U(1) is abelian, so the convolution result applies), or tensor operators on L²(S²) ⊗ L²(S¹). Even there, the natural self-adjoint operators have compact resolvent and discrete spectrum. On S³ the Laplacian eigenvalues are ℓ(ℓ+2) with multiplicity (ℓ+1)², and Weyl-type theorems hold for them for standard reasons. The paper's added value is for non-normal operators.
- **The Hopf map S³ → S² is a non-trivial U(1) bundle, not a product S² × S¹.** Tensor-product results on L²(S²) ⊗ L²(S¹) describe the product, not the bundle. The bundle's L² space decomposes into charge-k sections, the monopole harmonics, rather than a plain tensor product. Any use of the paper for the "S³ → S² × S¹" framing should keep that distinction explicit.
- **Verdict.** It is background reading at most. It is not a design input, and it is not a citation that supports any R4 performance claim.

---

## 6. Lean proof audit: `SpiralCoreUnified_v4.lean.txt`

**Mechanics.**

- `namespace SpiralCore.UnifiedV4`, **no imports** (core Lean only; the "zero Mathlib" claim is true).
- 470 lines and **4 theorems**.
- Counts: `sorry` 0 (the one textual hit is the header comment saying "zero `sorry`"); `admit` 0; `axiom` 0; `native_decide` 0; `unsafe`, `implemented_by`, `extern`, `opaque` 0.
- Tactics used: `decide`, `omega`, `unfold`, `split`, `simp only`.
- No Lean toolchain is present here, so **the file was not compiled.** The blueprint says Lean 4 v4.37.0-rc2.
- **Verified here:** I ported every check in `wholeMonolithLadder` to Python (`/tmp/scripts/lean_port.py`). All conjuncts evaluate to `true`, so the `decide` target is a true Boolean. CA110 at t = 7 gives 245 against 0. The nominal envelope ratio is 54272/4096 = 13.25. Kernel `decide` on it is plausible, since Nat bit operations are GMP-accelerated in the kernel and the O(log N) `allPow2` keeps recursion shallow.

**Definitions.**

- `Trit`, balanced-ternary mod-3 addition (`tritAddMod3` is genuinely ℤ/3).
- Dual-rail `encodeTrit` / `decodeTrit`.
- The Bell 2-of-6 table (the 15 weight-2 six-bit words).
- `Block2x2` with `stepFwd`/`stepRev` (rotation composed with negation), plus layer "kicks".
- An 8-cell periodic elementary-CA step.
- The `EnvelopeHeader`, `selectMode` and `admitEnvelope` codec header arithmetic.
- `superblockSlot`.
- `BoundaryFlags`, which are Boolean constants.
- `FaultMode` (17 constructors) and `evalCrossConnect`.

**Theorems.**

| Theorem | Statement | Proof | Status |
|---|---|---|---|
| `raw_bypass_caps_expansion` | ∀ raw sp, stored size ≤ 56 + raw | `unfold; split <;> omega` | Real universal proof of a trivial `if` |
| `admit_implies_bounded_decode` | admitEnvelope e → raw ≤ 8192·maxRatio ∧ stored ≤ 8192 ∧ ttl ≤ 7 | `simp only … ; omega` | Real, but it restates conjuncts of the definition |
| `superblock_never_hits_carryover` | k < 31 → slot(k) ≠ 1 ∧ slot(k) < 32 | `split <;> omega` | Real, trivial (slot is 0 or k+1 ≥ 2) |
| `spiralcore_v4_monolith_sound` | `wholeMonolithLadder = true` | `decide` | Kernel evaluation of one closed Bool: a unit test checked by the kernel |

**What is genuinely established (true, small, finite).**

- The dual-rail ternary code round-trips, and any single-trit change in a codeword decodes to `none` (two modes × two bits).
- Every single-bit flip of a 2-of-6 word leaves the code. This holds for any constant-weight code, since one flip changes the weight by ±1.
- `stepRev ∘ stepFwd = id` on all 81 blocks, and the kicked version is invertible for 15 layers × 81 blocks (1,215 cases). This is immediate, because a permutation with negation and ℤ/3 translation are bijections.
- The dipole has a period-4, zero-sum orbit.
- CA 184 conserves popcount over 5 steps for all 256 states of an 8-cell ring. Rule 184 is number-conserving in general; a universal ∀n ∀t proof would be easy and stronger.
- Two concrete CA 110 trajectories differ at t = 7. This is one inequality and says nothing about "recovery" or universality.
- Block and card partition arithmetic (1,024 × 8,192 = 8 MiB, and so on).

**What is not established, despite the names.**

- **Kuramoto, hysteresis, PIFSO.** `deltaOmega`, `couplingK`, `hystMargin` and `pifsoUm100` are integer literals chosen inside `evalCrossConnect`. No ODE, phase or locking theorem exists.
- **GA144, H4.** `GA144_MASK` and `H4_NODE_COUNT = 120` are numbers. No quaternion, root system or chip model is defined. "120 H4 ⊔ 24 = 144" is the arithmetic fact 120 + 24 = 144.
- **"17 faults halt fail-closed."** Each fault is injected by setting the exact value that the matching guard rejects, so the result holds by construction. It is a regression test that each guard is wired, not a robustness theorem. It does not cover unlisted faults, combinations, or different payloads and nodes: `evalCrossConnect` takes no data input, and the nominal path is the single payload 21 at node 7.
- **Zip-bomb protection.** `admitEnvelope` trusts the *declared* `rawBytes`. A malicious header can understate it. Protection needs the decoder to enforce the cap while it decompresses, and the SPC7 codec is not defined in Lean at all.
- **"Universal Nat proofs for unbounded payload sizes."** These concern only the three header and slot lemmas, not the pipeline.
- **`BoundaryFlags`.** These are documentation encoded as constants. That is a nice discipline, but it proves nothing about the world.

**Verdict.** These are honest, kernel-checked proofs with no escape hatches, but the mathematical content is shallow. They are best described as "formally checked invariants of a small reference implementation plus a kernel-run regression ladder". Describing them as "proved hardware/network contract" would overstate them, and a mathematician reviewer would notice. If this line of work continues, the high-value upgrades are:

1. make `evalCrossConnect` take a payload and node, and prove ∀-statements;
2. prove CA 184 number conservation for all ring sizes and steps;
3. define the SPC7 decoder and prove output length ≤ cap for all inputs;
4. if H4 matters, define the icosians and prove the 15 × 8 coset partition and 0 intra-coset edges.

---

## 7. Relevance to R4 and the studio

### Now (next 1–3 months, browser-first studio)

| Item | Use | Gap |
|---|---|---|
| `uor-r4-object-store` (UOROBJ01) | Exact, content-addressed weight and shard cache in the studio; verified range reads; structural sharing across checkpoint versions | Needs a `wasm32` build and an OPFS or IndexedDB backend; a peer-pull API over `fetch` or WebTransport instead of TCP. Its BLAKE2b-12 ids are not authentication. |
| object-v1 warm and delta idea | Small updates when weights or tokenizer tables change (cold 4,658 B against repeat 190 B pattern) | The codec lives in the native `spiralcore-transfer`; no browser carrier |
| HoloHub (Hologram, UOR-based) | Host and distribute R4 weights with device-side hash verification; possibly list the studio's API as a model endpoint | Confirm licensing and whether it hosts custom non-HF formats. Identity schemes differ (HoloHub blake3, UOROBJ01 BLAKE2b-12, SpiralCore SHA-256). Reconcile via uor-addr. |
| SpiralCore/FBS E8 signed-permutation transport | Already the R4 integer model path (gather + sign, no matmul or softmax) | The capacity question (one atom per output block) is unmeasured, per R4's own docs. This is the important open *model* question, not a networking one. |

### Later (after studio v1)

- **Transport for the browser-served API.** "Page open ⇒ local API" for other harnesses is a localhost, Service Worker or native-helper concern. SpiralCore is not on that path. Peer-to-peer exposure would need a new SpiralCore carrier mapping (WebTransport or WebRTC data channels) that does not exist, plus the open WAN and security gates.
- **Distributed inference and shard exchange between browsers or VMs.** This could use the mailbox and FlowMux semantics: signed receipts, exact readback, separate admission per lane. It needs concurrency and capacity work (open) and cross-host WAN qualification (open).
- **Stitch.** This repo contains no Stitch integration. The only "stitching" hits are model-stitching references in archives. How SpiralCore and Stitch divide responsibilities is undefined.

### Not relevant to the studio

Kuramoto clocks, GA144, PIFSO optics, Talos demarcs, Bell MF audio, the periodic-table and Fm-255 mappings, and ternary-on-the-wire (TLS already provides integrity).

**Recommendation.** Keep these as a separate research track with its own naming, so that SpiralCore-the-transfer-library, SpiralCore-the-geometry-instrument and SpiralCore-v4-coupler are not conflated in R4 materials.

---

## 8. Open questions for Casey

1. **Authorship and lineage.** Who authored the v4 Coupler uploads (the Lean monolith, the C11 edge binary, the Talos and Pin-83 blueprints)? Matthew Wood (the v63–v69/v8 author, with `mattDipole` in the Lean file), you, or an agent? Does the `spiralcore_v4_edge.c` source exist anywhere, so its 25 KB, 422.8 µs and ratio claims can be checked?
2. **What does "SpiralCore is the networking protocol" mean for the studio?** Do you mean the R4-Laboratories Rust object-transfer library (application-layer exact delta transfer), or the H4/E8 symbolic routing overlay from the HTML lineage? The repo says the latter is not an enabled routing mechanism.
3. **MVM identity.** Is the studio's in-browser MVM the same `tinylabscom/mvm` codebase that SpiralCore drives natively on Firecracker and HVF (your fork `Casey-allard/mvm`), with a browser backend? Or is it a different VM?
4. **Browser carrier.** Do you want a WebTransport or WebRTC mapping of object-v1 or the mailbox, so studio instances can exchange shards and updates peer-to-peer? If so, what is the priority relative to studio v1?
5. **Weight distribution.** Should R4 weights be published through HoloHub? Is there a working relationship with Hologram Technologies, given that it is built on UOR research?
6. **Hash identities.** UOROBJ01 (BLAKE2b-12), SpiralCore (SHA-256), HoloHub (blake3) and UOR addressing (uor-addr): which one is canonical for R4 artifacts?
7. **shannon.** Has `lake build` plus `verify_axioms.sh` been run cleanly on the current head? Is the Θ(C₇) ≥ 3.258840066 bound intended for arXiv submission soon? It would benefit from a sober README before external review. Which Pages source (root or `/docs`) is configured, and do you want the site at all?
8. **The spectral-property paper.** What prompted saving it? Is there an intended infinite-dimensional formulation of R4's operators (on L²(S³) or monopole harmonics) where non-normal operator spectra matter? If not, it can be filed as background.
9. **The FBS capacity experiment.** The R4 docs say one transported atom per output block against a small routed set "has not been compared". Is that comparison on the near-term model plan? It matters more to the frontier-quality goal than anything in the networking cluster.
