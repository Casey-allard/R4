# Lens: inference kernels, serving speed (CPU + browser), weight package

Reviewer lens 3 of 6. 13 Dec 2026. Labels: VERIFIED means seen in code, a log or a file, or measured by me here (path:line or command given). INFERRED means my reasoning. All my own measurements ran on this sandbox: Intel Xeon @ 2.1 GHz, 4 cores, 2 MB L2 per core, AVX-512 VPOPCNTDQ, Node 22 (V8). They used a copy of `uor-r4-core` in /tmp/r4bench. The clone was not touched.

## 1. Summary

1. The tier names understate model size. "1.5m" (vocab 4096) is **133 M ternary params, 38.3 MB, 7.1 M active weight-ops per token**. "6m" is **296 M params, 79.9 MB, 15.3 M active**. My size formula reproduces the logged file sizes to the byte (38,308,032 and 79,889,600). VERIFIED.
2. Serving is **compute-bound on popcount, not memory-bound**. Time per token scales linearly with active ternary weights: about 11–13 ps per weight on the 9950X, 1 thread, which is 77–92 G weight-ops/s. That is the same class as T-MAC/bitnet.cpp: BitNet-3B at 30 tok/s on one M2-Ultra core is about 90 G/s. VERIFIED (logs + my bench).
3. In 1.5m, about 70% of per-token work is the **dense hot path** (V projection d×d, shared expert, q/k, gate, readout), not the routed experts. The v8 V projection alone is about 30%. VERIFIED by arithmetic on the format.
4. The same Rust forward compiled to wasm32-simd128 runs **2.5× slower** than native on the same machine (804 vs 2,030 tok/s for 1.5m). The hand-written Gate 0 i8x16.popcnt kernel gets about 2× more per weight than compiled Rust. VERIFIED (my run; studio review).
5. The hard bound, stated once: to hit 10k tok/s on one browser thread, a token can cost at most about **3–5 M ternary weight-ops** with today's kernels. On a 9950X natively the ceiling is about 8–9 M. Bytes fetched from DRAM can be at most about **1–3 MB per token**. DeepSeek V4 Flash (284 B total / 13 B active) is about 2,600× over that active budget. A <1 GB package caps total size at about 4–5 B ternary params, which is 56× fewer than DS V4 Flash.
6. The route has three parts. First, a tiny hot core (≤ 2–4 MB, ≤ 3–5 M ops) that stays in cache. Second, **capacity moved into sparse, address-looked-up memory**: product-key / nested-S³ "2I×2I" expert memory plus the exact κ/prime object store, where per-token cost is a gather, not a matvec. Third, **adaptive depth and multi-token heads**, so average ops per token fall while hard tokens can still spend more. Speculative decoding does not raise throughput in a compute-bound regime. It helps only once routed weights live in DRAM.
7. The browser native path is far from the kernel. It is a BigInt JS forward that reads v2–v6 only. There is no `storage.estimate()`, `persist()`, range requests, chunk manifest or COOP/COEP, so no SharedArrayBuffer threads. The Gate 0 WASM memory is capped at 32 MB, which is smaller than the 38 MB 1.5m file. VERIFIED.
8. The fastest win: ship the existing `uor-r4-cpu-serve` cdylib as wasm32-simd128 for v7/v8, then swap in hand-SIMD kernels. My measurement suggests about 4k tok/s for 1.5m in Chrome on 9950X-class hardware, and about 1.5–2k on M1, before any kernel work. INFERRED from the measured ratios.
9. The weight package should be chunked, hot-core-first, BLAKE3-κ per chunk and range-fetched into OPFS, so serving starts after about 3–5 MB. 1 GB at 2 bits/weight is 4.0 B params; at 1.6 bits (5 trits per byte) it is 5.0 B; the icosian-pair code at ~5 bits is 1.6 B.
10. Measurement must change before any milestone means anything. Today's 1-thread figure is a 256-token greedy self-feeding loop. The "32T" figure is 32 copies of the same sequence, sharing the cache. VERIFIED (`uor-r4-cpu-serve/src/main.rs:103-170`).

## 2. What the evidence says

### 2.1 Status table for the serving elements of the goal

| Element | Status | Evidence |
|---|---|---|
| Integer-only native forward (popcount, no softmax/exp) | BUILT+MEASURED | `uor-r4-core/src/model.rs:927-1206` (forward), `:285-358` (3-plane INT4 × ternary AND+POPCNT), `:1519+` (integer argmax) |
| Train = serve bit-exact (GPU = CPU = disk) | BUILT+MEASURED | wick log: "GPU == CPU == Disk-Reloaded UORL v8 … BIT-EXACT" (sources/wick-latest-events.txt:52,85) |
| Native 1T speed, trained weights | BUILT+MEASURED (method weak) | v18.1 1.5m: 10,440–10,713 tok/s, but 7,484–9,093 when the box was loaded (events.txt l.~8-20); 6m: ~5,990 tok/s (brief) |
| Multi-thread speed | BUILT+MEASURED (inflated) | 32 threads all run the **same** token sequence and assert the same checksum (`main.rs:133-165`), so they share experts and cache. This is not independent-user throughput |
| Context-length-independent per-token cost (no KV cache) | BUILT, UNMEASURED as a claim | State is fixed: harmonic_mem `d*sh_modes` per block, conv_hist `3d`, 8,192-slot store (`model.rs:872-906`). For 6m that is about 0.6 MB per conversation whatever the context length (INFERRED from sizes) |
| Exact store recall at 64–4096 tokens | BUILT+MEASURED | Rung 1 PASS (events.txt:53-55). Cost: `recall_exact` is a linear scan over all slots (`lib.rs:494-528`), so O(8,192) per token when the store is on |
| Browser load of trained v7/v8 | ABSENT | `src/engine/uorLutLoader.ts:158-168` accepts only v2–v6 |
| Browser trained forward in WASM | ABSENT | `uorLutLoader.ts:650+` is JS with BigInt in the hot path (`:694,700,711,718-726`) |
| Browser WASM SIMD popcount kernel | BUILT+MEASURED (random weights) | `nativeHopfGate0.ts:247-300`, i8x16.popcnt; 256k 11.2k / 1.5m 2.0k tok/s 1T (REPORT.md:79). Memory `maximum: 512` pages = 32 MB (`:294`) |
| Rust core as wasm32-simd128 | BUILT, UNUSED by studio | `uor-r4-cpu-serve/src/lib.rs:11,31-82` (simd128 path, cdylib) |
| SharedArrayBuffer threads | ABSENT | No COOP/COEP headers in server.ts / vite.config.ts (grep). Gate 0 multi-core uses independent workers (`nativeHopfGate0.ts:769-800`) |
| WebGPU popcount engine | BUILT (converted-transformer line only) | `webGpuTernaryEngine.ts:1-25`: countOneBits, Tsallis-16, MAX_SPEC_BATCH 8, MAX_PREFILL_BATCH 32. Not wired to native R4 |
| Speculative decoding | BUILT for converted line (D11 draft JSON); ABSENT for native | `uorBinaryExport.ts:231` (gemma d11-draft.json); `webGpuTernaryEngine.ts:19` |
| Exact prefix/state restore (κ) | DESCRIBED-ONLY for R4 | Measured only in Hologram/wllama: 46× faster first token (stage1/hologram-research.md:105, R12) |
| Weight package: chunks, manifest, range, OPFS, quota check | ABSENT | No `storage.estimate`/`persist` in src (grep). OPFS is used only by mvmHost.ts. Hosted .bin downloads stall silently (REPORT.md) |
| Compression below 2 bits/weight | ABSENT in serve format | UORL stores separate u64 pos and neg planes, i.e. 2 bits/weight + i16 row scale (`model.rs:792-830`) |
| Icosian-pair ~5-bit code | MEASURED in training, never served | 1.5148 vs 1.5136 BPB dense (ledger-geometry L-GEOMETRY-19) |
| Two-stage E8 256-cell CSR readout | DESCRIBED in lib.rs cost model, not in v8 serve | `lib.rs:100-113` vs v8 full `vocab_rows` readout (`model.rs:524`) |

### 2.2 Exact sizes (VERIFIED; my formula reproduces the logged byte counts)

Format: 64-byte header, embed i16 [vocab×d], then per block the conv, rotor, sh_k, sh_q, sh_out, router_bias arrays (i16), then q, k, v and gate bit-planes, the shared up/down planes and 120 × (up, down) expert planes. After the blocks come ro_proj, vocab_rows and the bias. A bit-plane costs 16 bytes per 64 weights plus 2 bytes per row.

| Tier (as trained) | Shape | File | Total ternary params | Active weight-ops/token | Hot (every token) | Routed/token | Expert pool |
|---|---|---|---|---|---|---|---|
| "256k" (v4096) | 6×256 | 8.93 MB | – | – | – | – | – |
| "1.5m" (v4096) | 8×512, e=128, s=128, ro=192 | 38.31 MB | 133 M | 7.14 M | 1.43 MB | 0.55 MB | 32.7 MB |
| "6m" | 12×512, e=192, s=384, ro=256 | 79.89 MB | 296 M | 15.29 M | 2.89 MB | 1.21 MB | 72.8 MB |

Per-block work split for 1.5m: V d×d 262k + gate 61k + shared 131k + q/k 65k ≈ 520k dense, against 262k routed. Over 8 blocks plus the 1.18 M readout, the dense hot path is about 70% of compute. For 6m it is 9.4 M dense against 4.7 M routed. **The MoE is not where the time goes.** INFERRED from those sizes.

### 2.3 Speed model (VERIFIED measurements, INFERRED fit)

| Engine / machine | Model | tok/s | G weight-ops/s |
|---|---|---|---|
| Native, 9950X, 1T, trained (wick log) | 1.5m-v4096 | 10,440–10,713 | 75–77 |
| Native, 9950X, 1T, trained | 6m | ~5,990 | 92 |
| Native, this Xeon 2.1 GHz, 1T, random weights (`/tmp/r4bench bench`) | 1.5m / 6m / d1024×16 | 1,993–2,067 / 1,050–1,114 / 358–397 | 14 / 16–17 / 17–19 |
| Rust→wasm32-simd128 in V8, same Xeon (`wrun.mjs`) | 1.5m / 6m | 804–807 / 393–416 | 5.7 / 6.0–6.4 |
| Hand i8x16.popcnt Gate 0 kernel, cloud Chrome (REPORT.md:79) | TIER_1_5M (6.6 M active) / 256k | 2.0k / 11.2k | ~13 / ~10 |
| M1 native 1T (REPORT.md:71) | v14 1.5m / v15 6m | 4.1k / 2.0k | – (shapes not recorded) |
| T-MAC, BitNet-b1.58-3B, one M2-Ultra core ([arXiv 2407.00088](https://arxiv.org/abs/2407.00088)) | 3 B | 30 | ~90 |

The matvec kernels have no data-dependent skips (`model.rs:1270-1310`; the TS kernel's `if (both)` skip is JS-only). So random-weight speed stands in for trained-weight speed. Greedy vs random-stream input changed speed by less than 7% here. The 9950X runs about 5× this Xeon, which fits clock (≈5.5 vs 2.1 GHz) times Zen 5 IPC.

Measurement weaknesses (VERIFIED in code and logs):
- The 1T figure times a 256-token greedy self-feeding loop (~25 ms). The same file reads 7.5k–10.7k depending on host load (events.txt).
- "32T ALL-CORE" is 32 identical sequences (`main.rs:133-165`).
- Tokens are from a 4,096-entry vocabulary. That is about 3 bytes/token for English BPE (INFERRED), against about 4+ bytes for a 128k vocab. So 10k R4 tok/s is about 7k "DeepSeek tok/s" of text. Report bytes/s too.

## 3. Hard constraints, with arithmetic (stated once; design inputs, not stop signs)

**Two bounds per token, one thread.** For a target rate R:

- Compute: active_ops × t_op ≤ 1/R.
- Bandwidth: bytes_from_DRAM × R ≤ BW_1T.

**Compute bound at R = 10,000 tok/s (100 µs per token):**
- 9950X native at 77–92 G/s: ≤ **7.7–9.2 M ternary weight-ops/token**. 1.5m (7.1 M) sits just under it, which is why it reads ~10.6k. 6m (15.3 M) reads ~6k.
- Browser on a good laptop core: Rust→WASM is 2.5× under native, and hand SIMD is about 2× better than that. With an M1/M2-class core at roughly 40–60% of the 9950X native rate (INFERRED), the browser gets about 15–45 G/s, so ≤ **1.5–4.5 M ops/token**. A mid-range x86 laptop (Zen 3 / Raptor-U) is at the lower end.
- One activation plane fewer (3→2), or a LUT kernel (T-MAC/TL2 style using `i8x16.relaxed_swizzle`), might add 1.5–2× in WASM. That is unmeasured; it is in the milestones.

**Bandwidth bound.** Single-thread achievable DRAM bandwidth is roughly 15–30 GB/s on x86 desktops and laptops and higher on Apple M-series (INFERRED, typical). WASM overhead pushes the effective rate to about 10–30 GB/s. At 10k tok/s that allows ≤ **1–3 MB per token from beyond cache**, which is 4–12 M ternary weights at 2 bits. Any always-hot set larger than L2/L3 pays this on every token. The 9950X has 1 MB L2 per core and 32 MB L3 per CCD. M1 has 12 MB of L2 shared per P-cluster. Today's 1.5m hot set (1.43 MB) is L2/L3-resident, and its 32.7 MB expert pool is borderline.

**Package bound.** 1 GB = 8 Gbit. At 2.0 bits/weight (today's planes) that is 4.0 B params. At 1.6 bits (5 trits/byte; ternary entropy is ≤ log₂3 = 1.585) it is 5.0 B. With entropy coding of zero-heavy trits (H(¼,½,¼) = 1.5 bits for the init distribution) it is about 5.3 B. With the icosian-pair code (~5 bits) it is 1.6 B.

**Capability tension (one statement).** DeepSeek V4 Flash, released 31 Jul 2026 (`-0731`), is 284 B total / 13 B active, with 256 routed + 1 shared expert, 6 active, hash routing and 1 M context ([Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/), [The New Stack](https://thenewstack.io/deepseek-v4-flash-open-weights/)). Published scores include Terminal-Bench 2.1 82.7 (AA measured 79), DeepSWE 54.4, Toolathlon-Verified 70.3, and an AA Intelligence Index v4.3.2 total of 34.3. I found no model named "DeepSeek Flash 4.1" (question 1).

Against our budget: active compute is 13 B vs ≤ 5 M, which is 2,600×. Total parameters are 284 B vs ≤ 5 B, which is 56×. Measured knowledge capacity of LMs is about 2 bits/param ([Allen-Zhu & Li, Physics of LMs 3.3, arXiv 2404.05405](https://arxiv.org/abs/2404.05405), cited from prior knowledge). So 5 B params hold at most about 10 Gbit of facts. Knowledge-heavy parity (MMLU-Pro, SimpleQA) therefore cannot live in <1 GB of parametric weights. It needs the exact external store (UOR κ / prime-addressed objects, retrieval) with compute spent on reasoning. That shapes the route below; it is not a reason to stop.

## 4. Recommended work: phases with milestones (measures track progress and trigger path decisions; none blocks)

All tok/s must be measured on trained weights. Feed teacher-forced held-out clean_direct val tokens (not a greedy loop) for ≥ 20,000 tokens. State the thread count and context position, and report tok/s, bytes/s and µs/token at p50 and p99. Hardware: **wick Ryzen 9950X** (native), **MacBook Air M1 8 GB, Chrome stable** (browser and native), and a **mid-range laptop: Ryzen 5 7530U or Core i5-1335U, Chrome stable, on mains power** (browser).

### Phase S0: honest serving harness (2 engineer-days, 0 GPU)
- Add `--bench-stream <val.tokens>` to `uor-r4-cpu-serve`: teacher-forced, ≥ 20k tokens, warm-up, 5 repeats, median and IQR.
- Make `--streams N` use N different val offsets (independent users).
- Print the active-ops and bytes formula from the header, as in §2.2, so that every log carries "G ops/s".
- **Milestone S0:** 1.5m-v4096 v18.1 and 6m v19 re-measured on wick. Report the 1T median, the 32-stream independent figure and the store-on cost (linear `recall_exact`). Path decision: if store-on costs > 10% of a token, replace the linear scan with a hashed bucket (it is keyed by a 64-bit sign code already).

### Phase S1: one engine everywhere, the Rust core in the browser (4–6 engineer-days)
- Build `uor-r4-cpu-serve` (already a cdylib with a simd128 path) for wasm32-simd128 behind a Worker. Load v7/v8 from an ArrayBuffer and delete the BigInt JS forward from the hot path.
- WebAssembly.Memory sized from the header (up to 4 GB on wasm32: [v8.dev 4 GB](https://v8.dev/blog/4gb-wasm-memory); Memory64 status at [caniuse](https://caniuse.com/wf-wasm-memory64)).
- Ship tokenizer.json with every checkpoint.
- **Milestone S1:** bit-exact checksum, browser = native, on the v18.1 and v19 files over 4,096 val tokens. tok/s for 1.5m: ≥ 3.5k on the 9950X in Chrome, ≥ 1.5k on M1 Chrome, ≥ 1.0k on the mid laptop. These targets come from my measured 2.5× WASM ratio. Path decision: if WASM/native is worse than 3×, the hand-SIMD kernel in S2 becomes priority 1.

### Phase S2: kernels (6–10 engineer-days, 0 GPU)
1. **Hand WASM SIMD kernels.** Port the Gate 0 `i8x16.popcnt` kernel (2× more per weight than compiled Rust) to the v8 shapes: 3-plane INT4 act × 2-bit ternary, 4-row register blocking.
2. **Relaxed-SIMD LUT kernel** (T-MAC style: activation-side 16-entry tables, weight-index `i8x16.relaxed_swizzle`) as an alternative; [relaxed-simd](https://github.com/WebAssembly/relaxed-simd), [T-MAC](https://arxiv.org/abs/2407.00088), [bitnet.cpp TL1/TL2/I2_S](https://arxiv.org/abs/2502.11880).
3. **Native:** explicit AVX-512 VPOPCNTDQ (Zen 5, this Xeon) and NEON `vcnt` paths, so the native ceiling is known.
4. **Plane diet experiment:** 2-plane activations (INT3) and fused agree/disagree, using `popcnt(wp&ap) - popcnt(wp&an)` on pre-XORed planes, with BPB cost measured on val.
- **Milestone S2:** kernel microbench at ≥ 30 G ops/s per thread on M1 Chrome and ≥ 15 G on the mid laptop. 1.5m end-to-end ≥ 4k tok/s on M1 Chrome. Path decision: the winning kernel family (popcount vs LUT) fixes the weight layout in the package (S3), so pick before freezing the format.

### Phase S3: weight package v1, downloadable and serving immediately (5–7 engineer-days)
- **Container:** a JSON manifest (version, shapes, tokenizer κ, chunk list) plus fixed 1–4 MB chunks, each named by **BLAKE3 κ**. This is the ecosystem's canonical label (stage3 glossary κ). It retires R4's 64-bit `kappaDigest` for weights.
- **Chunk order:**
  - header, tokenizer, embed, readout and hot core of all blocks (≈ 2–5 MB);
  - then experts / memory pages in descending router-frequency order, from training-time router stats.
- **Transport:** HF `resolve/` URLs with HTTP Range, parallel fetch (4–6 connections), resume by κ, verify per chunk.
- **Storage:** OPFS (sync access handles in the Worker). Call `navigator.storage.estimate()` before downloading and `persist()` after the first successful load. Quotas: Chrome up to 60% of disk; Firefox best-effort min(10% disk, 10 GiB group); Safari about 60% for browser apps but evicts script data after 7 days without interaction ([MDN](https://developer.mozilla.org/en-US/docs/Web/API/Storage_API/Storage_quotas_and_eviction_criteria)). Show progress and errors (today the download stalls silently).
- **Progressive serving:** start decoding once the hot core is present. Experts or memory pages not yet loaded fall back to the shared path, with a visible "loading capacity N%". This needs training-side support: the shared-expert-only path must be a valid model. Coordinate with the training lens.
- **Wire compression:** 5 trits/byte (1.6 bits) on disk and network, decoded to pos/neg planes on load with a 243-entry table at ≥ 1 GB/s. Optionally rANS on top, measured.
- **Milestone S3:**
  - The first generated token appears ≤ 3 s after page load on a 50 Mbit/s link with an empty cache, and ≤ 300 ms with a warm OPFS cache.
  - A 1 GB package fully resident in ≤ 180 s at 50 Mbit/s and ≤ 45 s at 200 Mbit/s. That is just the link: 8 Gbit / 50 Mbit/s = 160 s.
  - Zero silent stalls: every failure is surfaced.

### Phase S4: cut the per-token cost of what exists (training coordination; ~2 × 6m-equivalent runs ≈ 30–40 GPU-h on the 4090, plus 6 engineer-days)
1. **Hierarchical readout:** the E8 256-cell two-stage CSR already described in `lib.rs:100-113`. That is 256 centroids + 2 cells × vocab/256 rows instead of a full vocab×ro scan. At vocab 4096 it saves little. It is essential for any vocabulary growth: 32k × 256 would be 8 M ops on its own.
2. **Shrink the dense hot path.** Make V low-rank or block-diagonal ternary (d×d → 2 × d×64), or route V through the experts. Size the shared expert down.
3. **Adaptive depth:** confidence-gated early exit ([CALM, arXiv 2207.07061](https://arxiv.org/abs/2207.07061); [LayerSkip, arXiv 2404.16710](https://arxiv.org/abs/2404.16710)), with exits trained by an auxiliary readout per 2–4 blocks. In a compute-bound regime this is the lever that lowers average ops. Speculation is not (see §5).
4. **Multi-token head:** one backbone pass emits t+1 and t+2, using a second readout conditioned on t+1's embedding (cf. the DeepSeek-V3 MTP head, [arXiv 2412.19437](https://arxiv.org/abs/2412.19437)). It costs one extra readout of about 1.2 M ops for a possible ~1.8× tokens per backbone pass.
- **Milestone S4:** at matched val BPB (≤ +0.02 vs the 6m best of 2.164), average active ops/token ≤ 6 M, giving ≥ 12k tok/s native 1T on the 9950X and ≥ 5k on M1 Chrome. Path decision: if early exit costs > 0.05 BPB at 50% exit rate, put the effort into the S5 memory route instead.

### Phase S5: capacity without per-token compute, the main route to "<1 GB, smart, 10k tok/s" (research; ~10–20 engineer-days + ~100–300 4090 GPU-h for ablations at 0.3–1 B scale)
- **Mechanism:** product-key / nested-S³ expert memory. Address = (icosian i ∈ 2I, icosian j ∈ 2I) from two half-query codes: 120 × 120 = 14,400 slots per layer, and a third level gives 1.7 M. This is Casey's "S³ group over the S³ group" made concrete as a product key. External precedent:
  - Product Key Memory ([Lample et al., arXiv 1907.05242](https://arxiv.org/abs/1907.05242));
  - PEER, a million single-neuron experts retrieved by product keys ([arXiv 2407.04153](https://arxiv.org/abs/2407.04153));
  - Memory Layers at Scale ([arXiv 2412.09764](https://arxiv.org/abs/2412.09764)).
  (All cited from prior knowledge, not re-fetched here.)
- **Per-token cost:**
  - addressing: two 120-way nearest-icosian picks, i.e. a ternary 120×(d/2) matvec each, about 61k ops;
  - a gather of k = 16–32 value rows (d=512, 2 bits → 128 B per row) = 2–4 KB per layer;
  - for 12 layers, about 25–50 KB/token of random DRAM reads.
  At 10k tok/s that is 0.25–0.5 GB/s, far under the bandwidth bound. Latency: 200–400 independent cache-line misses per token, prefetchable in batches, roughly 5–15 µs (INFERRED). **This decouples total params (up to ~4–5 B in 1 GB) from per-token ops (stays ≤ ~5 M).**
- **Prime router tie-in:** each memory page is a content-addressed UOR object (κ = BLAKE3; prime-indexed atoms per the ecosystem lens). The same addressing serves weights, the exact store, and knowledge that is retrieved rather than parametric.
- **Milestone S5a** (cheap, 0.3 B params, 1.5m hot core): val BPB below the 6m best (2.164) at ≤ 8 M active ops, measured 1T native ≥ 10k tok/s on the 9950X.
- **Milestone S5b:** a 0.9 GB package served at ≥ 10k tok/s native 1T on the 9950X and ≥ 4k on M1 Chrome 1T. Capability measured on the suite the measurement lens fixes (e.g. HellaSwag/ARC-e/GSM8K/MMLU-Pro subsets), against DS V4 Flash's published numbers.
- Path decision: if product-key memory gives < 0.05 BPB per 10× params at fixed compute, return to dense-active scaling and accept multi-thread serving (S6) to hold 10k.

### Phase S6: parallelism that keeps one conversation fast (5 engineer-days)
- **Threads:** COOP `same-origin` + COEP `credentialless` (keeps third-party HF fetches working; [Chrome COEP credentialless](https://developer.chrome.com/blog/coep-credentialless-origin-trial), from prior knowledge) → `crossOriginIsolated` → SharedArrayBuffer + wasm threads. Split a token's work across 2–4 workers: the two routed experts plus the shared expert in parallel, and the readout split by rows. Spin-wait on Atomics, because 100 µs tokens cannot afford postMessage latency.
- **WebGPU:** use it for prefill and batched verification only. One submit plus readback costs far more than a 100 µs token budget in practice (INFERRED; WebLLM reaches strong throughput only with fused, batched kernels: [arXiv 2412.15803](https://arxiv.org/abs/2412.15803)). A GPU-resident decode loop (argmax and feedback on the GPU, N tokens per submit) is the only WebGPU route to 10k.
- **Milestone S6:** 2 threads ≥ 1.7× and 4 threads ≥ 2.8× on one stream on M1 Chrome. Prefill of 2,000 tokens ≤ 150 ms with WebGPU or ≤ 400 ms with 4 threads on M1.

### Phase S7: zero-wait conversation (3–4 engineer-days)
- **Exact state snapshots instead of KV:** the R4 state is fixed size (~0.6 MB for 6m; VERIFIED fields in `model.rs:872-906`). κ = BLAKE3(model κ ‖ token prefix). Store snapshots in OPFS for system prompts, studio personas and documents. The R4 analogue of Hologram's 46× faster first token is near-total, because restore is a 0.6 MB copy.
- **Rollback ring for speculation:** k state snapshots. The undo cost is the harmonic memory plus conv history, about 270 KB per step at 6m (INFERRED), so prefer verify-in-copy over per-token undo.
- **Milestone S7:** a 1,500-token system prompt gives a first token ≤ 20 ms after a warm restore on M1 Chrome, and bit-exactly the same continuation as a cold prefill.

## 5. Decision points

1. **Compute-bound vs bandwidth-bound** (S0 + S5 data). While the hot set plus active experts fit in cache, speculative decoding (Medusa [arXiv 2401.10774](https://arxiv.org/abs/2401.10774), EAGLE-3 reporting up to ~6.5× [arXiv 2503.01840](https://arxiv.org/abs/2503.01840)) does **not** raise tokens/s. Verifying k tokens costs k× popcount work, because those speedups come from amortising weight reads. In that regime, invest in adaptive depth and multi-token heads. Once routed weights or memory pages live in DRAM (S5b at 0.9 GB), batched verification amortises page fetches, so speculation becomes worthwhile. The 7,772/9,921-transition D11 draft tables are then the cheap draft.
2. **Kernel family** (S2). Popcount vs LUT decides the on-disk layout (bit-planes vs index groups). Decide before S3 freezes the format.
3. **Memory route payoff** (S5a). Product-key memory works → the <1 GB, 10k tok/s, high-capability plan is plausible. It fails → a 10k single-thread target means ≤ ~8 M dense active ops, and capability has to come from the exact store and retrieval. Multi-thread browser serving (S6) then carries the speed goal.
4. **Vocabulary.** If the training lens grows vocab (4k → 32k+), the hierarchical readout (S4.1) becomes mandatory. Without it the readout alone costs 8 M ops.

## 6. Top risks and the cheapest early test

| Risk | Cheapest test |
|---|---|
| Browser speed falls short of native by more than assumed on real laptops | Run my `wrun.mjs`-style harness (Rust core → wasm32-simd128, 1.5m/6m random weights) in Chrome on M1 and on the mid laptop: half a day. Here it was 2.5× slower than native |
| Reported 1T speed overstated by greedy loops and a warm cache | S0 teacher-forced stream on wick; compare with the logged 10.4–10.7k. 1 day |
| Dense hot path (V d×d, shared) caps speed as models grow | Already shown arithmetically (§2.2). Test: 6m with low-rank V at equal steps, BPB delta. One 4090 run |
| Product-key / nested-S³ memory gives no BPB per param under integer QAT | 50M→300M-param memory on the 1.5m core, 100M tokens, BPB vs param curve. About 20 4090-h |
| Linear store scan (8,192 slots) dominates at 10k tok/s | S0 store-on vs store-off timing. 1 hour |
| Safari/iOS evicts the 1 GB OPFS cache, or tab memory kills the Worker | Load a dummy 1 GB package into OPFS on iPhone Safari and on Firefox best-effort, then re-check after 8 days. 1 day + wait |
| Progressive serving gives garbage until all experts load | Evaluate val BPB with experts masked to shared-only at 0/25/50/100% loaded. Uses existing checkpoints, 2 hours |
| COOP/COEP breaks studio features (OAuth popups, HF iframes, VM) | Turn on `credentialless` in a staging build and run the studio smoke test. 1 day |

## 7. Expected disagreements with other lenses

- **Architecture:** Casey's goal adds Cayley-Dickson/SpiralCore attention, a Kuramoto clock and larger nested SH. Each of these adds dense per-token ops. From this lens, any mechanism must state its per-token weight-ops and bytes. Above ~5 M ops in total, the browser 10k target is lost unless the extra goes into addressed memory (S5) or adaptive depth.
- **Training/data:** I am asking for early-exit losses, a multi-token head, router-frequency stats for chunk order, a valid shared-only fallback and product-key memory. All of these cost training complexity. The training lens may prefer scaling dense active params first, but the 1.5m → 6m result (4× params, no BPB gain at one third of the corpus) is about data and steps, not about serving.
- **Studio/product:** threads need COOP/COEP, which can break embeds. The product lens may want WebGPU as the main engine. I rank it below WASM for decode at 100 µs per token.
- **UOR/prime router:** I recommend BLAKE3 κ per chunk and per memory page as the one identity, which retires the 64-bit `kappaDigest` for weights. Prime-indexed addressing must compile down to O(1) address arithmetic or a hash on the hot path, not a factorisation per token.
- **Measurement:** tok/s with a 4,096 vocab is not comparable with 128k-vocab models. I propose bytes/s alongside tok/s, and teacher-forced held-out streams as the only accepted speed figure.

## 8. Open questions for Casey (max 5)

1. "DeepSeek Flash 4.1": did you mean **DeepSeek-V4-Flash (0731)**, 284 B total / 13 B active? That is the only Flash model I could find.
2. Does "10k tok/s single thread" apply to the browser product, or is that the long-term native goal, with the browser allowed 2–4 threads? It decides whether S6 is core or optional.
3. Can knowledge parity come partly from the exact UOR object store or retrieval, shipped in or alongside the 1 GB package, rather than only from parametric weights?
4. Is a staged download acceptable as "served immediately", with a usable core after a few MB and full capacity after the rest streams in?
5. Which laptop should be the named "mid-range" reference machine? I proposed a Ryzen 5 7530U / Core i5-1335U on Chrome stable.

Sources: [Raschka, DeepSeek V4-Flash](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/) · [The New Stack, V4 Flash open weights](https://thenewstack.io/deepseek-v4-flash-open-weights/) · [T-MAC](https://arxiv.org/abs/2407.00088) · [bitnet.cpp](https://arxiv.org/abs/2502.11880) · [WebLLM](https://arxiv.org/abs/2412.15803) · [EAGLE-3](https://arxiv.org/abs/2503.01840) · [V8 4 GB Wasm](https://v8.dev/blog/4gb-wasm-memory) · [Memory64 caniuse](https://caniuse.com/wf-wasm-memory64) · [MDN storage quotas](https://developer.mozilla.org/en-US/docs/Web/API/Storage_API/Storage_quotas_and_eviction_criteria) · prior-knowledge citations as marked: Medusa, PKM, PEER, Memory Layers at Scale, CALM, LayerSkip, DeepSeek-V3 MTP, Physics of LMs 3.3, relaxed-simd, COEP credentialless.
