# UOR-R4 End-to-End Architecture & Process Flow Reference

> **Status Key:** Every diagram and process table below distinguishes what is **Built Today** (merged on `main` / active on `wick`) from **Planned (Stages 2B–4, receipt-gated)** per [uor-r4-complete-roadmap.md](file:///Users/casey.allard/Library/Mobile%20Documents/com~apple~CloudDocs/R4/docs/uor-r4-complete-roadmap.md).

---

## 1. End-to-End Pipeline: Data → Training → Verification → Distribution

```mermaid
flowchart TD
    D1["1a. Clean Prose Stream<br/>(clean_direct: UORT/UORM, 2M held-out val tail)<br/>[BUILT]"] --> D3
    D2["1b. Interleaved Recall Stream<br/>(recallgen --interleave: L=16..512 from N-2M train slice)<br/>[BUILT]"] --> D3
    D3["2. Curriculum Mixer<br/>(mixgen: 90% prose / 10% recall + self-checks)<br/>[BUILT · PR #25]"]

    D3 --> T1["3. CUDA Integer Trainer on wick<br/>(uor-r4-cuda-train: V11-F mode 10, zero-softmax)<br/>[BUILT]"]
    T2["3b. Scale-Up Optimizations<br/>(Tensor Cores + chunkwise scan + 8x H100 DDP + Lie growth)<br/>[PLANNED · Stages 2B-4]"] -.-> T1

    T1 --> E1["4. UORL v10 .uor-lut Export<br/>(128B header w/ mem_mode flags 7..15 + E8 2.75 bpw experts)<br/>[BUILT]"]
    E2["4b. Hopf 2I (<=2.5 bpw) & Sub-1-Bit UOR-ADDR Tile Pack<br/>(Core <1 GB boot + 2-10 MB cold expert blobs)<br/>[PLANNED · Stages 2B-4]"] -.-> E1

    E1 --> V1["5. Gate Suite G0-G8 / C0-C3<br/>(Kernel diff, gradcheck, GPU==CPU==disk parity, recallprobe/kqprobe)<br/>[BUILT]"]
    V1 --> V2["6. Browser Contract Gate WO-04<br/>(uorlContract.test.ts: parity header + tokenizer + greedy token IDs)<br/>[BUILT]"]
    V2 --> S1["7. Distribution to UOR-R4 Studio<br/>(IndexedDB / HuggingFace / OPFS chunk cache)<br/>[BUILT · OPFS streaming PLANNED]"]
```

---

## 2. Inside One Native UOR-R4 Token Step (Train & Browser Serve)

```mermaid
flowchart LR
    IN["1. Token ID<br/>+ Prompt Context"] --> EMB["2. Integer Embedding<br/>(CPU / WASM Lookup)"]
    EMB --> L1

    subgraph BLK["12 Integer Geometric Blocks (Zero Softmax / Zero Exp)"]
        direction LR
        L1["3. V11-F Associative Memory (mode 10)<br/>(Tied Q=K d_k=16, Q10 decay, O(1) Q18 hmem)<br/>[BUILT]"] --> GATE["4. Cubic Rational Write Gate<br/>(beta = 0.5*(128/(128+|z+b|))^3)<br/>[BUILT]"]
        GATE --> MOE["5. H4 icosian Top-2 Router<br/>+ E8 Experts (2.75 bpw)<br/>[BUILT]"]
        S3A["5b. Spatial phi-Scale Gate<br/>(H4 fast -> +phi*H4 -> +phi^2*H4)<br/>[PLANNED · Stage 3A]"] -.-> MOE
        S3B["5c. Temporal R4-on-R4 Upper Planner<br/>(Runs every 8-16 tokens on chunk state)<br/>[PLANNED · Stage 3B]"] -.-> L1
    end

    MOE --> READ["6. Integer Readout & Greedy/Top-p Sample<br/>[BUILT]"]
    OPFS["Cold UOR-ADDR Experts + Exact Store<br/>(Lazy 2-10 MB SSD/OPFS fetch under 4 GB RAM)<br/>[PLANNED · Stages 3C-4A]"] -.-> MOE
```

---

## 3. UOR-R4 Studio Browser Runtime & Agent Execution Loop

```mermaid
flowchart TD
    UI["1. Composer UI<br/>(Agent / Plan / Ask modes + @file / @terminal / @diff / @trace / @artifact)"] --> ROUTE{"2. Active Model Lane<br/>[BUILT]"}

    ROUTE -->|"Native .uor-lut"| LN["3a. Native UORL v10 WASM SIMD128 Engine<br/>(Bit-exact CPU parity + 4-8 tok batch target)<br/>[BUILT · batch PLANNED]"]
    ROUTE -->|"Converted HF Model"| LC["3b. Open-Weights WebGPU / WASM Engine<br/>(Qwen2.5-1.5B, Qwen2.5-Coder-3B, Gemma-4 E4B)<br/>[BUILT]"]
    ROUTE -->|"Local OpenAI Endpoint"| LE["3c. Localhost / Custom /v1 Bridge<br/>(Ollama, vLLM, LM Studio, or Studio /v1 Server)<br/>[BUILT]"]

    LN & LC & LE --> HARN["4. Agent Tool Harness & Grammar<br/>(resolveRoundAllowedToolNames + Grounded Prefix + Alias Repair)<br/>[BUILT]"]

    HARN -->|"Read / Edit"| WS["5a. Dual Workspace VFS + Local Folder Bridge<br/>(workspace_read / workspace_replace + Auto-check TS/lint)<br/>[BUILT]"]
    HARN -->|"Compute"| VM["5b. In-Browser Linux + Pyodide Python 3.12<br/>(Wasm BusyBox/QuickJS + Matplotlib SVG plot sandbox)<br/>[BUILT]"]
    HARN -->|"Plan & Review"| REV["5c. Live Plan Sync + Inline Review Card + OTel<br/>(0/N -> N/N steps, ✓ 0 err pill, Undo / Rewind checkpoint)<br/>[BUILT]"]
    HARN -->|"Ship Code"| GH["5d. Deep GitHub PR Workflow<br/>(Per-file staging, diff summary, CI checks, 1-click Merge)<br/>[BUILT]"]

    WS & VM --> HARN
```

---

## 4. End-to-End Ordered Process Reference (What, Does, Why)

| Order | Process | What It Does | Why It Exists | Status |
|---|---|---|---|---|
| **1** | **Corpus & Recall Generation (`clean_direct`, `recallgen`, `mixgen`)** | Holds out a strict 2M-token validation tail, synthesizes interleaved multi-lag recall episodes (`L=16..512`), and mixes prose/recall streams with planted-defect self-checks. | Prevents validation leakage and ensures associative memory receives enough recall targets alongside natural prose. | **Built** (`PR #25`) |
| **2** | **Native CUDA Integer Training (`uor-r4-cuda-train`)** | Trains 12-block integer associative memory (`V11-F`), cubic rational write gates, and routed E8 MoE experts on `wick` with zero softmax/exp at serving. | Proves architectural gains per byte/FLOP (`$0/hr` on `wick`) before spending cloud compute. | **Built** (`V11-F`); Tensor Cores / DDP **Planned** |
| **3** | **Verification Gates (`G0–G8`, `C0–C3`, `WO-04`)** | Checks kernel diffs, paired finite-difference gradients, GPU==CPU==disk parity hashes, `recallprobe`/`kqprobe`, and Browser Contract greedy token IDs (`WO-04`). | Guarantees zero silent kernel bugs or train-serve skew between CUDA, Rust, and browser WASM. | **Built** (`12/12` on V11-F) |
| **4** | **Hopf `2I` & `UOR-ADDR` Compression** | Encodes projections as `2I` `S³ → S² × S¹` (`≤ 2.5 bpw`), then shared `8×8` integer tile codebooks (`~0.4–0.8 bpw`) + `uor-addr` external exact store. | Shrinks multi-billion-parameter capacity under `< 1 GB` initial boot and keeps active bytes/tok low for high serving speed. | **Planned** (Stages `2B–3C`) |
| **5** | **`R4-on-R4` Adaptive Execution** | Gates trivial tokens onto a fast `H4`/Lower-R4 path (`~150–300M` active) while running deeper `φ`-scales and an Upper-R4 chunk planner only on hard tokens/chunks. | Cuts average active compute per token without losing reasoning depth, targeting `500–2,000+ tok/s`. | **Planned** (Stage `3A–3B`) |
| **6** | **Browser Inference & SSD Expert Streaming** | Pins hot core + `O(1)` V11-F memory inside WebGPU / WASM SIMD128 (`< 4 GB` RAM) and streams `2–10 MB` cold `UOR-ADDR` expert chunks on demand from OPFS/SSD. | Bypasses the 4 GB browser RAM cap and avoids multi-GB KV cache blowup during long coding sessions. | WASM/WebGPU **Built**; OPFS streaming **Planned** |
| **7** | **Studio Agent Harness & Tool Execution** | Routes user prompts, `@`-context, and `Execute Plan` turns through grammar-constrained round narrowing onto workspace, Linux/Pyodide, and GitHub tools, updating checklists & auto-diagnostics live. | Makes even small browser models execute multi-step reads, edits, plots, and PR workflows cleanly with pre-turn file rollback. | **Built** (`src/engine/`) |
| **8** | **GitHub Sync & OTel Observability** | Stages selected changed files, generates diff-based PR summaries, tracks GitHub Actions check runs, merges PRs, and logs token-by-token traces/latency. | Closes the end-to-end loop from prompt → verified code edit → CI-checked PR merge inside one browser workspace. | **Built** (`src/components/`) |
