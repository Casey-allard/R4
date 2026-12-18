# UOR-R4 End-to-End Architecture & Process Flow Reference

> **Status Key:** Every diagram and process table below distinguishes what is **Built Today (`[BUILT]`)**, **Active / Next Build (`[ACTIVE / NEXT BUILD]`)**, and **Planned Receipt-Gated (`[PLANNED]`)** per [`AGENTS.md`](../AGENTS.md) and [`docs/uor-r4-complete-roadmap.md`](./uor-r4-complete-roadmap.md).
>
> **North Star Target:** Frontier / near-Neon reasoning & coding, **`500B–1T` effective parameters** in **`< 5 GB`** (`< 1 GB` hot boot), **`10,000+ tok/s`** browser-native serving (`< 4 GB` active RAM, bit-exact `GPU == CPU == Browser WASM SIMD128`), and **`≤ 1-day`** Phase-2 RTX 4090 training.

---

## 1. End-to-End Pipeline: Data → Training → Verification → Distribution

```mermaid
flowchart TD
    D1["1a. Clean Prose Stream<br/>(clean_direct: 2M held-out val tail)<br/>[BUILT]"] --> D3
    D2["1b. Interleaved Recall Stream<br/>(recallgen --interleave: L=16..512)<br/>[BUILT]"] --> D3
    D3["2. Curriculum + KD / RLVR<br/>(mixgen + Teacher Logit KD + RLVR / Self-Knowledge)<br/>[mixgen BUILT · UORD/RLVR ACTIVE]"]

    D3 --> T1["3a. CUDA Integer Trainer on wick<br/>(Z/256Z Bit-Planes: SM 8.9 bmma xor.popc/and.popc + INT8 dy)<br/>[V11-F+E8+INT8 BUILT · bmma/Chunkwise NEXT]"]
    T2["3b. Phase-2 1-Day 4090 Training Levers<br/>(Sparse Backprop + Lie Growth + Discrete Cayley Opt + One-Pass UOR-ADDR)<br/>[PLANNED · Stage 5]"] -.-> T1

    T1 --> E1["4. UORL v10 / .uort Container Export<br/>(Sub-1-Bit UOR-ADDR 8x8 Canonical Tiles + Shared Base + 2I Deltas)<br/>[UORL v10+E8 BUILT · tilebank.rs BUILT · QAT NEXT]"]
    E1 --> V1["5. Self-Healing Gates + Auditor<br/>(Core Unit + --grad-compare + Planted Defects + GPU==CPU==disk)<br/>[BUILT]"]
    V1 --> V2["6. Browser Contract Gate WO-04<br/>(uorlContract.test.ts: parity header + tokenizer + greedy IDs)<br/>[BUILT]"]
    V2 --> S1["7. Browser Distribution & Streaming<br/>(Under 1 GB Hot Boot + Under 5 GB OPFS SSD Chunks + Under 4 GB Active RAM)<br/>[OPFS Pager BUILT · 10k+ tok/s Stack NEXT]"]
```

---

## 2. Inside One Native UOR-R4 Token Step (Train & Browser Serve)

```mermaid
flowchart LR
    IN["1. Token ID (32k-50k Vocab)<br/>+ Tier-A Engram Prime N-Gram Lookup<br/>[4k BUILT · Tier-A/32k NEXT]"] --> EMB["2. Gain-Shape 4-Blocks x_b = r_b * u_b<br/>(E8 = 2I + phi*2I -> S7 -> S4 -> S3 -> S2xS1)<br/>[uor-r4-core S3 ACTIVE NEXT]"]

    subgraph LOW["Lower R4 — Token-Rate Integer Core (Z/256Z AND/XOR+POPCNT & Bit-Shifts, Zero Softmax)"]
        direction LR
        ROT["3. Trainable isqrt-Normalized Lie Rotor + S1 Kuramoto Clock<br/>(U(1)->SU(2)->Spin(4)->Spin(6)/Cl(0,6) + Cayley (1+u)(1-u)^-1)<br/>[ACTIVE NEXT]"] --> SH["4. True S3 2I 9-Class Spherical Harmonic Filter + V11-F O(1) Memory<br/>(14 KB L1 Cayley LUT, sum g_l chi_l, Wigner-D, Dynamic l=1..8, Cubic Gate)<br/>[V11-F BUILT · 9-Class SH ACTIVE NEXT]"]
        SH --> MOE["5. Nested S3-in-S3 Product-Key MoE (2I x 2I -> 2I^3)<br/>+ Sub-1-Bit UOR-ADDR Tiles & Z[phi] Lookup-GEMV<br/>[E8+S3B BUILT · 2I^2/UOR-ADDR NEXT]"]
        S3A["5b. Spatial phi-Scale Early Exit (Stage 3A)<br/>(70-85% Easy Tokens Exit at l=1 Fast Trunk)<br/>[ABLIATED · Unpadded Dispatch NEXT]"] -.-> MOE
    end

    EMB --> ROT
    UP["Upper R4 Chunk Planner (Stage 3B)<br/>(Steps once every S=8-16 tokens, causal c-1 shift)<br/>[BUILT on stage3-r4-on-r4]"] -.-> SH
    TIER_C["Prime Router Tier C Exact Store<br/>(Emits <addr> c1 c2 c3 </addr> -> BLAKE3 kappa / Prime GCD)<br/>[PLANNED · Stage 3C]"] -.-> MOE
    MOE --> READ["6. Two-Stage E8/2I CSR Readout + MTP / Drafter-Verifier<br/>(Bit-Exact Integer Argmax -> 10,000+ tok/s Browser Target)<br/>[4k Argmax BUILT · CSR+MTP NEXT]"]
```

---

## 3. UOR-R4 Studio Browser Runtime & Agent Execution Loop

```mermaid
flowchart TD
    UI["1. Studio Composer UI<br/>(Agent / Plan / Ask + File/Terminal/Diff/Trace/Artifact)"] --> ROUTE{"2. Active Model Lane<br/>[BUILT]"}

    ROUTE -->|"Native .uor-lut / .uort"| LN["3a. Native UORL WASM SIMD128 + WebGPU Z/256Z Worker<br/>(i8x16.popcnt / relaxed_swizzle / countOneBits + 4-8 tok batch + OPFS Pager)<br/>[BUILT · COOP/COEP + MTP NEXT]"]
    ROUTE -->|"Converted Open Weights"| LC["3b. Open-Weights WebGPU / WASM Engine<br/>(Qwen2.5-1.5B, Qwen2.5-Coder-3B, Gemma-4 E4B)<br/>[BUILT]"]
    ROUTE -->|"Local /v1 Bridge"| LE["3c. Localhost / Custom /v1 Endpoint<br/>[BUILT]"]

    LN & LC & LE --> HARN["4. Agent Tool Harness & Grammar<br/>(resolveRoundAllowedToolNames + Grounded Prefix + Alias Repair)<br/>[BUILT]"]

    HARN -->|"Read / Edit"| WS["5a. Dual Workspace VFS + Local Folder Bridge<br/>[BUILT]"]
    HARN -->|"Compute"| VM["5b. In-Browser Linux + Pyodide Python 3.12<br/>[BUILT]"]
    HARN -->|"Plan & Review"| REV["5c. Live Plan Sync + Inline Review + OTel + Rewind<br/>[BUILT]"]
    HARN -->|"Ship Code"| GH["5d. Deep GitHub PR Workflow<br/>[BUILT]"]

    WS & VM --> HARN
```

---

## 4. End-to-End Ordered Process Reference (What, Does, Why)

| Order | Process | What It Does | Why It Exists | Status |
|---|---|---|---|---|
| **1** | **UOR-Native `Z/256Z` Bit-Plane Arithmetic** | Executes ternary/discrete weights and `Z/256Z` activations via `AND`/`XOR + POPCNT` + power-of-2 bit-shifts (`SM 8.9 bmma`/`INT8` on 4090, `AVX-512`/`NEON`, `WASM SIMD128`, `WebGPU countOneBits`). | Replaces dense float MatMul & Softmax with hardware-native integer throughput (`1,320–2,640 TOPS` on 4090) while keeping `INT8` backward `dy` fidelity. | `INT8 wmma`/WASM/WebGPU **Built**; `bmma` & `relaxed_swizzle` **Active Next** |
| **2** | **Gain–Shape + Algebraic Tower + True `S³` `2I` Spherical Harmonics** | Factors 4-blocks into `x_b = r_b · u_b` along `E8 ≅ 2I ⊕ φ·2I → S⁷ → S⁴ → S³ → S² × S¹`; scores via learned `2I` 9-class `χ₀..χ₈` character LUT (`14 KB`) + dynamic `ℓ = 1..8` / Wigner-D + `isqrt`-renormalized Lie rotor & `S¹` Kuramoto clock. | Eliminates shape multiplies via L1 Cayley tables, prevents rotor norm drift, ties `E8` directly into spherical harmonics, and scales angular compute dynamically per token. | `hopf2i.rs` algebra **Built**; `s3_harmonics.rs` + CUDA **Active Next** |
| **3** | **`O(1)` Integer Memory (`V11-F`) & `R4-on-R4` Hierarchy** | Bounds sequence memory in fixed Q18 delta state + cubic surprise gate; stacks Spatial `φ`-scale early exit (`3A`) and chunk-rate Upper R4 (`3B`, `S=8–16`, causal `c-1`). | Eliminates multi-GB KV cache blowup and focuses deep compute only on hard tokens/chunks (`S3B-Chunk8` `-0.0302` NLL vs `F9`). | `V11-F` **Built**; `S3B` **Built on `stage3-r4-on-r4`**; Unpadded `3A` **Planned** |
| **4** | **Nested `2I×2I`/`2I³` MoE, Sub-1-Bit `UOR-ADDR` Tiles & Prime Router** | Routes `14,400–1.73M` micro-experts in `2×120` scores; packs weights as canonical `65,536 × 8×8` `UOR-ADDR` symmetry tiles + deltas (`~0.08–0.12` eff. bpw); offloads raw knowledge into Tier-A Engram + Tier-C `2I` semantic-ID BLAKE3 `κ` / prime `gcd` store. | Decouples `500B–1T` capacity from active ops/tok, packs under `< 5 GB` (`< 1 GB` boot), and removes factual memorization from neural weights. | `tilebank.rs` + OPFS **Built**; `2I×2I` QAT + Prime Router **Planned** |
| **5** | **Distillation, RLVR, Readout & Phase-2 1-Day 4090 Trainer** | Lifts vocab to `32k–50k` w/ 2-stage CSR readout, top-K teacher logit KD (`10×–30×` token efficiency), compiler-verified RLVR, then layers Phase-2 4090 levers (sparse backprop, Lie growth, Cayley optimizer, one-pass NVMe population). | Concentrates frontier coding/reasoning capability into the core and scales training/population to `≤ 1 day` on a single 24 GB RTX 4090. | `distill_and_rlvr.py` **Built**; CUDA KD/RLVR & Phase 2 **Planned** |
| **6** | **Verification Gates (`Lean R&D` / `Full Milestone` / `WO-04`)** | Enforces `--grad-compare`, planted-defect failure proof, `GPU == CPU == Browser WASM SIMD128` (`WO-04`), Anti-Proxy checks, and independent `r4-verifier-auditor` sign-off. | Guarantees bit-exact train = serve parity with zero silent regression or proxy-falsification drift. | **Built** (`AGENTS.md` + `r4-core`) |
| **7** | **Browser `< 4 GB` OPFS Streaming, `MTP`, `κ` Snapshots & Studio** | Boots `< 1 GB` hot core, streams `2–10 MB` `.uort`/expert chunks via OPFS `SyncAccessHandle`, uses `COOP/COEP` multi-thread WASM/WebGPU + `MTP`/`γ=4–8` + `κ` state restore inside R4 Studio. | Delivers `10,000+ tok/s` browser-native serving and an integrated workspace IDE (VFS, Linux/Pyodide, OTel, GitHub PRs). | Studio + OPFS Pager **Built**; `COOP/COEP` + `MTP` + `κ`-restore **Planned** |
