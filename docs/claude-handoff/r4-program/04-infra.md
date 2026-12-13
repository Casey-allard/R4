# 04 — Infrastructure repos R4 uses or names

Read-only survey, 12 Dec 2026. Repos cloned shallow (`--depth 50`) under `/home/user/src/c/`. R4 means two codebases here:

- **R4** = `Casey-allard/R4` at `/home/user/src/r4`, HEAD `a6b44d5` (12 Dec 2026, "integrate unified browser VM router for Linux v86 and MVM engines"). A Vite + React 19 + Express app exported from AI Studio (`package.json` name `react-example`).
- **uor-r4** = `UOR-Foundation/uor-r4` at `/home/user/src/a1/uor-r4`, HEAD 12 Dec 2026. A Rust workspace plus the `web/studio/foundry` browser Studio and a Tauri desktop app (`src-tauri/`).

Both are covered, because most of the real integration with these repos is in uor-r4, not in R4.

GitHub API metadata (stars, creation dates) could not be read from this session. The dates below come from the clones.

## Summary table

| Repo | What it is | Main language | Size (clone / tracked files) | Last commit | Maturity | Runs in a browser? | What R4 / uor-r4 actually uses |
|---|---|---|---|---|---|---|---|
| **tinylabscom/mvm** | A **native** microVM manager (`mvmctl`): Firecracker on Linux/KVM, its own HVF backend on macOS 26+. Signed execution plans, vsock-only egress, secret placeholders. | Rust (+ Python/TS SDKs) | 101 MB / 4,662 | 2026-12-08 (author Ari, PR #6319) | High: release pipeline, ADR-001 security claims each backed by tests, conformance suites | **No** for real VMs. `web/` has a *simulated* WASI demo and a QEMU-Wasm "WebLinux" demo that needs COOP/COEP. | **Nothing in R4.** uor-r4 calls `mvmctl` in one SpiralCore smoke script (`projects/spiralcore/wire/tools/wire_interposer_linux_smoke_via_mvm.sh`). **The "MVM" in both Studios is a different thing**: `uor-r4-mvm`, an RV64IMAC interpreter taken from `Casey-allard/lexlean-r4`. |
| **afflom/stitch** (upstream `Syntra-Labs/stitch`) | Browser mesh. Content-addressed objects with 2-of-3 XOR parity, replayable deterministic jobs, Ed25519-signed WebRTC signaling over ntfy + BroadcastChannel, and a bundled v86 Linux 6.18.7 guest with Ethernet over WebRTC. | JS (+ Lean/LexLean model, small Rust conformance crate) | 34 MB / 347 | 2026-11-14 | Medium: 419 JS tests, 14 Chromium scenarios; "development checkpoint, not a qualified release"; native Prism artifact gate pending | **Yes** (pure browser; v86 does not need SharedArrayBuffer) | **R4: real vendored copy.** `public/vm/v86/*` and `public/vm/images/buildroot-bzimage.bin` are byte-identical (SHA-256) to stitch's. R4's "Stitch P2P" (`src/engine/vmNetworking.ts`) is its own BroadcastChannel code and does not use stitch's protocol. **uor-r4:** pins stitch commit `1607d53` assets in `foundry-assets.lock.json`, pins `68a9222` sources in `foundry/identity/stitch.lock`, and has a `stitch.signal/1`-aligned `stitch-network.mjs` with real `RTCPeerConnection`. |
| **afflom/VerdantUI** | A client-side local AI workbench: assistant-ui chat, a llama.cpp-style GGUF runtime written in TS with WASM SIMD128 / Relaxed-SIMD, OPFS weight and KV pagers, Prism Studio, MCP and stitch sync | TypeScript / React 19 / Vite | 77 MB / 488 | 2026-12-06 (v0.18.35) | Medium-high: large test list, Pages release mirror, Prism gates | **Yes** (needs COOP/COEP for threads; ships `coi-serviceworker.js`) | **R4:** `wasmSimdTernaryKernel.ts` is "inspired by" `verdantWasmSimd.ts`; no import. **uor-r4:** adopted its `uor/template-contract/2` rules in `AGENTS.md`. Owner decision 5 Dec 2026: "verdantUI is a source of pieces to borrow, not the delivery shell." |
| **afflom/verdant-engine** | A 3D game/UI engine (`verdant-tensor`, `verdant-core`, `verdant-wasm`, `verdant-cli`) over `uor-matmul` semirings, with a software tile rasterizer, WebGL2, glTF, physics and stitch custody | Rust → wasm + JS site | 278 MB / 2,195 | 2026-11-29 | Medium-high (heavy Prism ratchets) | **Yes** (`crates/verdant-wasm`, `site/engine-worker.mjs`) | **uor-r4:** `web/studio/foundry/studio/shell/verdant-3d-template.mjs`, an adapted sandboxed 3D template (MIT OR Apache-2.0). R4: none. |
| **afflom/verdant-studio** | **Not a web IDE.** A "video-game lifecycle management model" in Prism, changed only through a GitHub-App `operate` workflow (admit requirements, stage bindings, publish) | Lean/LexLean + JSON registers; generated Rust in `certified/` | 363 MB / 3,002 | 2026-12-08 (bot) | Process-mature; product scope narrow | Partly (`self-runtime/browser/gate.html` runs its gate in a worker) | **uor-r4:** vendored `certified/packages/rust-std/verdant_studio/src/lib.rs` into the Studio `core.wasm` as a "Lean-certified planning backend" (task antigravity-37). R4: none. |
| **afflom/vTensor** | A **native** GGML device backend plugin (`libvtensor_backend.so`) for llama.cpp. All tensor numerics are delegated to Verdant Tensor. Passes 27,755 GGML factory cases at llama.cpp `9a080f44`. | Rust (+ Lean model) | 332 MB / 1,206 | 2026-11-25 | High on correctness evidence; scope is GGML parity, not speed | **No** (no wasm32 target) | **Quarantined in uor-r4** (`docs/integration/vtensor-quarantine-and-wasm-simd.md`): float, softmax and matmul break CHARTER §3. It must never enter the workspace. R4: none. |
| **afflom/vRAM** | Linux kernel swap (DKMS) and QEMU guest-RAM backend. A userspace store picks exact representations per 4 KiB page (fills, sparse XOR deltas, shared dense bases, tensor programs, literal). | Rust + C + Python | 24 MB / 772 | 2026-11-24 | Medium: packaged `.deb`s and measurements | **No** | **uor-r4:** `web/studio/foundry/studio/shell/vram-store.mjs`, a "pure-integer 4 KiB geometric vRAM page store" adapted from vRAM over `core.wasm`. R4: none. |
| **afflom/containers** | "UOR Containers": a native Linux x86-64 bootstrap that serves an MCP (Streamable HTTP) workspace on `127.0.0.1:8765`. κ-addressed blocks, signed release channels, IPFS/IPNI publication, an OTel Prism. | JS (`.mjs`) + C launcher + WASM | 140 MB / 373 | 2026-12-09 | Draft ("Draft workspace revision ...") | **No** (native host plus WASM) | **None found** in R4 or uor-r4 code. **No LICENSE file** in the repo. |
| **open-telemetry/opentelemetry-operator** (not cloned) | A Kubernetes operator (Go) that manages OpenTelemetry Collectors and per-language auto-instrumentation. CRDs: OpenTelemetryCollector, Instrumentation, TargetAllocator, OpAMPBridge. | Go | n/a | n/a | CNCF standard | No (Kubernetes) | **Nothing.** R4 only *formats* OTLP-shaped JSON (`src/engine/telemetry.ts` `exportTraceToOtlpJson`, `/api/v1/traces`). It has no exporter, no collector and no Kubernetes deployment. |

## Per-repo sections

### tinylabscom/mvm: the native microVM manager (name collision)

- **What it is.** `mvmctl` runs workloads in microVMs. On Linux with `/dev/kvm` it uses Firecracker; on macOS 26+ Apple Silicon it uses its own HVF backend. Inputs can be OCI images, Nix flakes (`mkGuest`), or decorated Python/TS functions. Guests have **no network device**: all traffic goes over vsock to a per-VM host process, which enforces default-deny egress and swaps secret placeholders for real credentials. Every launch is a signed, audited execution plan. Warm standby pool with a <300 ms claim target. SDKs: `pip install mvm`, `npm install @runmvm/mvm`, Rust `mvm-client` (with a REST backend behind the `remote` feature). Apache-2.0.
- **Browser story.** `web/mvm-demo` is a wasm-bindgen demo of the policy, substitution and audit code; its guest (`web/mvm-demo-guest`) "simulates the visible boot and shell experience", and its own README says it is "not a Linux kernel or a security boundary". `web/weblinux-demo` boots QEMU-Wasm (Emscripten pthreads) in a worker with OPFS caching. Its `serve.py` sets `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` because it needs SharedArrayBuffer.
- **What R4 calls "MVM".** The Studio's `mvm-rv64` engine is **`uor-r4-mvm`** (uor-r4 `crates/uor-r4-mvm`), built to `public/vm/pkg-mvm/uor_r4_mvm_bg.wasm` (1.34 MB) and hosted by `public/vm/mvm-worker.mjs` (`WasmMvmSandbox`: `exec_json`, read/write/list files, `export_cow_snapshot`/`import_cow_snapshot`). Its README describes it as a deterministic zero-`unsafe` RV64IMAC userland MicroVM with a C99→RV64 compiler, a POSIX shell, a 64 KB copy-on-write filesystem and a SpiralCore `virtio-vsock` zero-NIC switch. Limits: 8 MiB guest RAM and 25 M retired instructions per process. It was vendored from `Casey-allard/lexlean-r4` `288e2677`. It shares a design idea with tinylabscom/mvm (vsock-only egress, secret placeholders `{{MVM_SECRET:...}}` resolved at the relay) but **no code**.
- **Use for R4.** As a *native* sandbox for the desktop/Tauri app or a companion process (agent tool calls, `cargo`/`npm` builds the browser VMs can't do), behind the `mvm-client` trait. It does not belong in the browser bundle.

### afflom/stitch: browser mesh, and the source of R4's Linux VM

- **What it is.** Five layers (identity/ops, scheduling, storage, compute, transport), with a LexLean model for the admission rules. Objects get a SHA-256 commitment and are split into halves plus an XOR parity fragment; any two fragments recover the object. Jobs carry program, input and state, and a checkpoint is replayed before it is accepted. **Signaling:** `stitch.signal/1` is canonical JSON signed with Ed25519 per connection session, carried over a public **ntfy** topic or a same-origin **BroadcastChannel**. These are "discovery transports, not trusted identity providers." **Data:** WebRTC DataChannels (`stitch.channel/1`, STC1 fragmentation, 512 KiB logical envelope). The v86 guest's NE2000 Ethernet is bridged over the mesh. DNS-over-HTTPS client; DuckDNS TXT writer.
- **Maturity.** 419 JS tests and 14 Chromium scenarios passed for one input revision, including authenticated WebRTC recovery and real guest lifecycle. The README states that "native Prism artifact acceptance remains pending" and that physical NAT/WebRTC trials are not qualified.
- **Vendored VM assets.** `docs/vendor-provenance.md` lists the exact hashes. R4's copies match:
  - `libv86.js` `b80fba71…`
  - `v86.wasm` `abd51298…`
  - `seabios.bin` `73e3f359…`
  - `vgabios.bin` `a4bc0d80…`
  - `buildroot-bzimage.bin` `313a6b54…` (8,053,248 B; `strings` shows Linux 6.18.7, Buildroot, i686)

  Stitch says these may be redistributed **only together with** its `vendor/v86/`, `vendor/seabios/` (complete source) and `vendor/guest/SOURCE-NOTICE.md` packages, for GPL/LGPL compliance. **R4 ships the binaries without those notices.**
- **How R4 runs v86** (`src/engine/linuxV86Host.ts`):
  - `memory_size` 64 MiB, `vga_memory_size` 2 MiB.
  - bzImage boots with `rdinit=/init`, serial console on `ttyS0`, bridged to xterm.js.
  - `/workspace` is synced through host9p ↔ IndexedDB.
  - Networking: v86's built-in fetch adapter (`relay_url: 'fetch'`, DoH DNS, static `192.168.86.100`), an optional `wss://`/`wisps://` relay, or `ne2k` with frames bridged by R4's BroadcastChannel code.
  - v86 needs no SharedArrayBuffer or COOP/COEP.
  - Practical limits: an i686 interpreter/JIT, a single core, slow, and 64 MiB RAM. The fetch adapter is limited by CORS and by what browser `fetch()` can do, so it only suits plain HTTP. Raw TCP or TLS from inside the guest needs a Wisp relay. (This is my reading of v86's design; check it against v86 upstream.)
- **R4's "Stitch P2P" is not stitch.** `StitchP2pBridge` in `vmNetworking.ts` uses only `BroadcastChannel('uor-stitch-p2p:<channel>')`: same browser profile, same origin. It has no signatures, and despite its comments it makes **no `RTCPeerConnection`** (none exists anywhere in R4 `src/`). It answers `stitch://<peer>/<path>` file reads from the workspace, capped at 32 KB. **uor-r4's `stitch-network.mjs` is the closer port**: Ed25519 identity, replay-protected signaling, `RTCPeerConnection({iceServers: []})`, NE2000 relay. With no STUN, that setup only connects peers on the same host or LAN.

### afflom/VerdantUI: the closest existing "in-browser AI workbench"

- **What it is.** "100% client-side local AI workbench powered by Verdant Tensor multi-threaded WASM SIMD and vTensor" (Apache-2.0, v0.18.35). Pieces worth knowing:
  - `llamaRuntime.ts` (6.3k lines): a TS llama.cpp-style host, Q8 VNNI via `i32x4.relaxed_dot_i8x16_i7x16_add_s`, 8–11 GGML quant formats.
  - `vtensorProvider.ts`: a TS *re-implementation* of the vTensor GGML provider contract. It is not the Rust crate.
  - `verdantWasmSimd.ts` (9.4k lines): builds a SIMD128 module at runtime.
  - `vramWeightPager.ts`: an OPFS "virtual DIMM" that pages layer frames, embeddings and LM-head tiles into the WASM arena, aimed at 1B–7B GGUF in wasm32.
  - `vramKvPager.ts`: a hot F32 / warm Q8 / cold Q4 paged KV cache.
  - `realtimeWeightStreamer.ts`: a live content-ingest pipeline.
  - Prism Studio agent, MCP surface, stitch kernel custody, and IPNS/ntfy messaging.
- **Host scripts are the interesting part for "serve an API":**
  - `scripts/verdant-host.ts` is a Node built-ins-only host. It serves `dist/` with COOP/COEP/CORP, exposes `/_verdant/health`, `/_verdant/mcp` and `/_verdant/sync`, and writes OTLP JSONL. It can bind `0.0.0.0` so phones on the LAN can pair.
  - `scripts/verdant-mcp-server.ts` is a stdio MCP server.
  - `scripts/verdant-webrtc-seeder.ts` runs **local `chrome-headless-shell` as a native WebRTC peer**, signaled over the stitch identity stream (ntfy). This is a working pattern for bridging a native process into a browser mesh without a native WebRTC library.
  - **None of these exposes an OpenAI-compatible `/v1/chat/completions`.**
- **Relation to R4.** Same stack (React 19, Vite 8, Tailwind 4, motion, lucide). The owner has ruled that it is a parts bin, not the shell. The OPFS pager, KV tiering, COOP/COEP host and Relaxed-SIMD probe are reusable. The GGUF/float transformer runtime conflicts with CHARTER §3 for the served geometric model, though it could serve as a labelled "baseline / any-model" lane (see open questions).

### afflom/verdant-engine

- Rust engine with `verdant-wasm` for the browser. "Pure tensor-logic substrate" over `uor-matmul` semirings (exact Laurent, tropical max/min-plus, Q15). It has:
  - a 16×16 tile software PBR rasterizer, WebGL2 presentation and a WebGPU renderer file;
  - glTF import/export, physics and navmesh;
  - an embedded `coded_gemm` small-LM intent router;
  - a 120 KiB mobile cold-boot budget for its site;
  - stitch 2-of-3 shard custody.
- vTensor pins its Verdant numerics at `eea54271d9b2` and runs `verdant-tensor` in float. That makes the engine a transitive float dependency for anything that takes vTensor.
- **Use for R4.** A "3D / game app" template in the Studio's scaffolder. uor-r4 already adapted one (`verdant-3d-template.mjs`). It is not part of the model path.

### afflom/verdant-studio

- A governance/planning model ("video-game lifecycle management"). The repo changes only through the `operate` workflow (`next`, `admit`, `stage-bindings`, `record-decision`, `agenda`, `publish`, …), run by the `afflom-verdant-studio[bot]` App, which opens PRs for owner approval. 43 of the last 50 commits are bot commits. It has no editor, preview or chat UI.
- **Overlap with R4's studio: almost none.** The name suggests a web IDE, but the repo is a requirements/admission ledger. uor-r4 vendored its certified planning backend (`verdant_studio.rs`, 852,859 B) into `core.wasm`. That suits an R4 "plan/agenda" panel; it does not compete with bolt.new-class features.

### afflom/vTensor

- What it claims: correctness parity with GGML. It passes all 27,755 factory cases; the stock scheduler assigns all 86,647 factory nodes to vTensor; and it matches CPU output byte for byte on GPT-2, Mamba and a six-layer Llama (`verification/llama-installed-provider.json`).
- **It makes no claim about less memory or less compute.** It is a backend with formal admission, and its compute is still float matmul and softmax through Verdant.
- Native `.so` only, loaded via `GGML_BACKEND_PATH`.
- **R4 fit:** quarantined, rightly. Possible use: an *oracle* in a lab harness (byte-exact GGML reference) when comparing R4 against a transformer baseline.

### afflom/vRAM

- What it claims: kernel-backed Linux swap and QEMU guest RAM. Each page is stored in whichever exact representation fits (uniform fill, a shared dense base plus sparse XOR coordinates, a tensor program, or literal bytes), and every read reconstructs the original bytes. Measured on 128 MiB workloads:

  | Workload | Store size |
  |---|---|
  | Repeated pages | 1.78 MiB |
  | Pages with four edits each | 6.02 MiB |
  | Independent random pages | **129.77 MiB** (no gain) |

  Its own text says gains "depend on the data", and both literal and modeled pages consume host RAM.
- **What this means for "no memory footprint".** vRAM is lossless page dedupe and compression, not removal of memory. It helps when weights or KV pages are redundant. It does not help with high-entropy quantized weights. The *ideas* carry over to an OPFS pager in the browser (content-addressed page store, sparse-delta pages, range coalescing). uor-r4's `vram-store.mjs` already ports the page store. The kernel and QEMU code does not carry over.

### afflom/containers

- A native workspace server. `./run --address 127.0.0.1 --port 8765` serves the spec at `/` and **MCP Streamable HTTP at `/mcp`**. A token is required for mutations and for any non-loopback listener. It has κ-addressed `put_block`/`read_block`, `execute_block_sequence`, federated block peers, a Python client, signed release channels, IPFS/IPNI publication, and OTel traces returned through MCP (`verify_with_trace`).
- **No code link to R4 or uor-r4 was found.** It is a candidate *companion process* (MCP plus a content-addressed store on localhost). It is draft quality and has no license file.

### open-telemetry/opentelemetry-operator

- A Kubernetes operator (Go) for Collectors and auto-instrumentation. R4's OTel use is cosmetic so far: trace objects shaped like OTLP JSON, a download button in `TracesView.tsx`, and in-memory `/api/v1/traces`.
- The operator is relevant only if R4 runs a hosted serving tier on Kubernetes. For the browser, the realistic path is the OTel JS SDK with an OTLP/HTTP exporter, sent to a user-chosen collector or to the companion process (VerdantUI's host already writes OTLP JSONL).

## Browser-local API mechanisms

**Goal:** while the Studio tab is open, other harnesses (Cursor, Continue, Claude Code, curl, LangChain…) can call `http://127.0.0.1:<port>/v1/chat/completions` and be served by the model running in the tab.

### What R4 does at HEAD

1. **The tab does not serve anything.** `server.ts` (Express, port 3000) exposes `/api/v1/{health,models,chat/completions,responses,traces}` with `Access-Control-Allow-Origin: *`. However, `executeExternalHarnessInference` runs the **server-side** `harnessModel.runSovereignTurn` (the deterministic D11 engine in Node) with shell execution disabled. It never reaches the model loaded in the browser worker.
2. `App.tsx:893` says: "Server-side API bridge (/api/v1/bridge/*) removed: browser-loaded .uor-r4 models run strictly locally inside the browser Web Worker." So the tab→API bridge existed and was removed.
3. When the page is hosted (AI Studio / GitHub Pages) there is no localhost server at all.
4. **Consuming** other endpoints works: `ApiHarnessView.tsx` has presets for Ollama `:11434`, LM Studio `:1234` and vLLM `:8000`, and `pluginMarketplace.ts` has MCP bridges on `127.0.0.1:8787–8790`.

### What uor-r4 has

- `crates/uor-r4-integer/src/loopback.rs`: a native OpenAI-compatible loopback server, default `127.0.0.1:8000`, launch token, optional origin pin.
- `crates/uor-r4-wasm-router` with an OpenAI profile and `openapi.yaml`.
- `src-tauri/src/sidecar.rs`: the Tauri desktop app runs that server as a sidecar and proxies to it.
- `web/studio/relay`: an *outbound* SpiralCore SPVS relay (Cloudflare Worker plus local `127.0.0.1:8787`) for DNS, https fetch, web search and git smart-HTTP from inside the VM. It does not expose the tab inbound.

### Options

| Mechanism | Can other harnesses reach the tab's model? | Install burden | Notes |
|---|---|---|---|
| Service worker | **No.** It only intercepts fetches from same-origin pages it controls, and it cannot listen on a port. | none | Useful for COOP/COEP (`coi-serviceworker.js`, already in uor-r4 and VerdantUI) and for an in-page `/v1` shim that other *tabs of the same origin* can call. |
| **Localhost companion + WebSocket back-channel** | **Yes.** A tiny native binary listens on `127.0.0.1:PORT/v1/*`. The tab opens `ws://127.0.0.1:PORT/tab` and registers as a worker. The companion forwards each HTTP request over the socket and streams SSE back. | one small binary (Rust or a Node SEA), or the existing Tauri app | The standard, robust pattern. `ws://127.0.0.1` from an https page is allowed as a potentially trustworthy origin, but **Chrome 142+ asks the user for "Local Network Access" permission** when a public site contacts loopback. Plan the UX and pairing-token handshake around that prompt. uor-r4's `loopback.rs` already handles serving, a launch token and origin pinning; it needs a "remote worker = browser tab" backend. |
| Tauri / desktop shell | Yes, natively. | app install | Already in uor-r4. Simplest for desktop users, but then the model runs native, not "in the tab". |
| Browser extension + native messaging | Yes, through the native host the extension spawns, which listens on localhost. | extension plus a native-host manifest | More moving parts than a companion. Store review needed. |
| Chrome **Direct Sockets** (`TCPServerSocket`) | **Yes, a real listen() in the browser**, but only inside an **Isolated Web App** (signed bundle, Chromium only; enterprise policy `DirectSocketsAllowedForUrls`). | install the IWA | The only pure-browser way to listen on a port. A good "no native binary" option for Chromium desktop users. Not Safari or Firefox. |
| WebRTC / stitch | **Tab↔tab and tab↔native-peer only.** A plain HTTP harness can't speak WebRTC. | A native peer needs a WebRTC stack, or headless Chrome as in VerdantUI's `verdant-webrtc-seeder.ts`. | Stitch's signed signaling and DataChannel framing (512 KiB envelopes, backpressure) can carry OpenAI request/response envelopes between browsers, or to a remote gateway. It is the right layer for **"serve my model to my other devices or friends"**, not for "localhost for Cursor". |
| WebTransport | No. Client-only in browsers. | — | Could be the back-channel to a remote relay, in place of WebSocket. |
| Public relay (Cloudflare Worker, like the SPVS relay) | Yes, at `https://relay/…/<tab-id>/v1`. | none for the user | Exposes the model to the internet; needs auth. It is the existing relay reversed. |

**Recommendation for planning:** ship the **localhost companion with a WebSocket back-channel** as the main path. Build it by extending uor-r4's `loopback.rs` with a "tab worker" backend, and also offer it as a Tauri feature. Treat **stitch DataChannels** as the transport for cross-device and peer serving. Treat the **Direct Sockets IWA** as an optional Chromium build with no binary. Whatever is chosen, R4's README or Studio should not say that "the page serves a localhost API" until one of these ships.

## Integration gaps

1. **Name collision, MVM vs mvm.** Casey's brief says "MVM is a full micro VM that runs in the webstudio". In code it is `uor-r4-mvm` (RV64IMAC interpreter, from lexlean-r4). tinylabscom/mvm is a native Firecracker/HVF manager with no real browser VM. Docs and roadmaps should name them separately, for example "uor-mvm (browser)" and "mvm/mvmctl (native)".
2. **GPL notice packaging.** R4 `public/vm/` redistributes v86, SeaBIOS/VGABIOS and the Buildroot Linux 6.18.7 image without the `vendor/{v86,seabios,guest}` notice and source packages that stitch's `vendor-provenance.md` makes a condition of distribution. uor-r4 pins raw URLs to stitch `1607d53`; check that its deployment carries the notices.
3. **No cross-origin isolation in R4.** Neither `server.ts` nor `vite.config.ts` sets COOP/COEP, and R4 has no `coi-serviceworker`. `nativeHopfGate0.ts` checks `crossOriginIsolated && SharedArrayBuffer`, so WASM threads are off in R4 wherever it is deployed. uor-r4 and VerdantUI both ship `coi-serviceworker.js`. This matters for the "10k tok/s single thread" goal only if threads are wanted, but it blocks QEMU-Wasm-class engines and multi-threaded SIMD.
4. **Browser-tab API is not implemented** (see above). R4's `/api/v1/chat/completions` runs a Node-side engine, not the tab's model.
5. **R4's "Stitch P2P" is BroadcastChannel only.** It has no Ed25519, no WebRTC and no cross-machine reach, though its comments and UI text say "BroadcastChannel + local WebRTC". Port uor-r4's `stitch-network.mjs` (or stitch's `src/layer5-transport`) and correct the labels.
6. **Two Studios diverge.** uor-r4 `web/studio/foundry` has the real stitch, vRAM, verdant-3d and verdant-studio integrations, the relay and the COI worker. R4 (AI Studio export) has the React UI, the VM router and the API harness. Decide which is the delivery shell, or define a merge plan.
7. **OTel is only a format.** There is no OTLP/HTTP exporter, no collector target and no use of the operator. Decide whether telemetry goes to a user-chosen collector, to the companion process (OTLP JSONL as in VerdantUI or containers), or nowhere.
8. **The OPFS pager and KV tiering ideas are not in R4.** VerdantUI's `vramWeightPager`/`vramKvPager` and vRAM's representation set are the practical route to "storage-heavy, RAM-light" serving in a browser. R4 has `uorLutLoader`/IndexedDB but no bounded-arena pager.
9. **No native sandbox for agent builds.** Neither in-browser VM can run `cargo`, `rustc` or real `npm install` at useful speed (v86: i686 with 64 MiB; uor-mvm: 8 MiB and 25 M instructions). A bolt.new-class studio needs either WebContainers-class in-browser Node, a remote sandbox, or the native `mvmctl` behind a companion. tinylabscom/mvm's SDK fits that last role.
10. **License hygiene.** afflom/containers has no LICENSE file. VerdantUI is Apache-2.0; verdant-engine, vTensor and vRAM are MIT OR Apache-2.0; stitch is MIT with GPL/LGPL vendored assets; mvm is Apache-2.0. Pieces borrowed by "inspired by" comments (R4 `wasmSimdTernaryKernel.ts`) should carry attribution where code was adapted.

## What R4 should pull in that it doesn't yet

- From **stitch**: the vendor notice packages, now. Next, the `stitch.signal/1` signaling and `stitch.channel/1` framing in place of the BroadcastChannel stub; this gives cross-device peer serving and VM Ethernet.
- From **VerdantUI**: the COOP/COEP host and `coi-serviceworker`, the OPFS weight pager and tiered KV pager, the Relaxed-SIMD capability probe, and the headless-Chrome WebRTC seeder pattern for native↔mesh.
- From **uor-r4**: `loopback.rs` plus the Tauri sidecar as the companion server, the SPVS relay for VM egress, and `stitch-network.mjs`.
- From **tinylabscom/mvm**: the `mvm-client` SDK, as an optional native "heavy sandbox" engine in the VM router for desktop/companion users.
- From **vRAM**: page-representation ideas for the pager. No code.
- **Not** vTensor or verdant-tensor in the served path (CHARTER §3 quarantine). At most a lab oracle.

## Open questions for Casey

1. When you say "MVM runs in the webstudio", do you mean `uor-r4-mvm` (the RV64 interpreter now in both Studios) or tinylabscom/mvm? Should tinylabscom/mvm become the native heavy-sandbox engine behind a companion?
2. Which Studio is the delivery shell: R4 (`Casey-allard/R4`, AI Studio React app) or uor-r4 `web/studio/foundry` (live at uor-foundation.github.io/uor-r4/studio)? Their integrations differ a lot.
3. For "the browser tab serves an API to other harnesses", is a small companion binary (or the Tauri app) acceptable, given Chrome's new Local Network Access prompt? Or must it be browser-only, which means the Chromium-only Isolated Web App with Direct Sockets?
4. Should peer serving (your tab serving your phone or a teammate) run over stitch WebRTC with public ntfy signaling? That leaks metadata to ntfy, and STUN/TURN choices affect reach.
5. Is a labelled "any-model" lane (VerdantUI-style GGUF in the browser) wanted beside the geometric model? Under the 5 Dec 2026 decision it would be borrowed pieces only, never the served R4 model.
6. Should R4 keep the Express server at all on hosted deployments? Its `/api/v1` runs a server-side engine, not the user's model, which may mislead external callers.
7. Telemetry: where should OTLP go, if anywhere? Is the OpenTelemetry Operator on the roadmap for a hosted tier, or can it be dropped from the infra list?
8. Licensing: can afflom/containers be given a license before any reuse, and who owns GPL notice compliance for the vendored v86 and Linux image in R4?
