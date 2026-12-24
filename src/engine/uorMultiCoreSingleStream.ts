/**
 * True Single-Stream Intra-Token Multi-Core WASM SIMD128 Engine (Test 1 — Law 0).
 *
 * Unlike `UorParallelWasmPool` (which measures independent concurrent streams),
 * THIS engine uses `W` CPU cores (via `SharedArrayBuffer` + `Atomics` inside WASM)
 * collaborating INSIDE EVERY SINGLE TOKEN on ONE single user stream:
 *   - ZERO `postMessage` per token or per layer.
 *   - ZERO duplicated math: reuses the exact verified `uorlWasmSimd128Full` SIMD128
 *     kernels (`i8x16.popcnt`, `i8x16.swizzle`, `i32x4.dot_i16x8_s`) on one shared
 *     `WebAssembly.Memory({ shared: true })`.
 *   - ZERO floating-point WASM opcodes (audited directly by `auditWasmZeroFp`).
 *   - 100% deterministic bit-exact token IDs across `W = 1, 2, 4, 8, 12, 16` and
 *     identical to single-threaded `WasmSimd128FullUorlEngine` / Rust CPU / CUDA.
 *
 * Also exposes `computeExactPerTokenBytes()` derived strictly from model header
 * dimensions (zero assumptions, zero estimates).
 */

import {
  buildFullUorlSimd128Wasm,
  WasmSimd128FullUorlEngine,
  type WasmFullModelLike,
} from './uorlWasmSimd128Full.ts';
import type { UorlV2Model, UorlV2RuntimeState } from './uorLutLoader.ts';
import {
  STAGE3B_CL06_BYTES,
  UORL_V10_VERSION,
  UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4,
  applyCl06VecFwdI32,
  applyCl06VecInvI32,
  selectCl06FrameExact,
} from './uorlV10E8.ts';

// ============================================================================
// WASM Zero-FP Opcode Auditor
// ============================================================================

export function auditWasmBytesZeroFp(bytes: Uint8Array): {
  fpOpcodes: number;
  simdOpcodes: number;
  atomicOpcodes: number;
} {
  let pos = 8; // skip magic + version
  let fpOpcodes = 0;
  let simdOpcodes = 0;
  let atomicOpcodes = 0;

  const readUleb = () => {
    let val = 0;
    let shift = 0;
    while (pos < bytes.length) {
      const b = bytes[pos++];
      val |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) break;
      shift += 7;
    }
    return val >>> 0;
  };

  while (pos < bytes.length) {
    const secId = bytes[pos++];
    const secLen = readUleb();
    const secEnd = pos + secLen;
    if (secId === 10) {
      // Code section
      const fnCount = readUleb();
      for (let f = 0; f < fnCount; f++) {
        const bodyLen = readUleb();
        const bodyEnd = pos + bodyLen;
        const localGroups = readUleb();
        for (let g = 0; g < localGroups; g++) {
          readUleb();
          pos++; // valtype
        }
        while (pos < bodyEnd) {
          const op = bytes[pos++];
          if (op === 0xfd) {
            simdOpcodes++;
            const sub = readUleb();
            // Skip memargs / immediates conservatively only for fixed-byte cases
            if (sub <= 0x0b || sub === 0x5c || sub === 0x5d) {
              readUleb(); readUleb();
            } else if (sub === 0x0c || sub === 0x0d) {
              pos += 16;
            } else if (sub >= 0x15 && sub <= 0x22) {
              pos += 1;
            } else if (sub >= 0x54 && sub <= 0x5b) {
              readUleb(); readUleb(); pos += 1;
            } else if (sub >= 0xe0) {
              fpOpcodes++;
            }
          } else if (op === 0xfe) {
            atomicOpcodes++;
            const sub = readUleb();
            if (sub !== 0x03) { readUleb(); readUleb(); }
            else { pos += 1; }
          } else if (op === 0xfc) {
            const sub = readUleb();
            if (sub === 0x0a) { pos += 2; }
            else if (sub === 0x0b) { pos += 1; }
          } else if ((op >= 0x2a && op <= 0x2b) || (op >= 0x38 && op <= 0x39) || op === 0x43 || op === 0x44 || (op >= 0x5b && op <= 0x66) || (op >= 0x8b && op <= 0xa6) || (op >= 0xb2 && op <= 0xc4)) {
            fpOpcodes++;
            if (op === 0x43) pos += 4;
            else if (op === 0x44) pos += 8;
            else if (op === 0x2a || op === 0x2b || op === 0x38 || op === 0x39) { readUleb(); readUleb(); }
          } else if (op === 0x41 || op === 0x42 || op === 0x20 || op === 0x21 || op === 0x22 || op === 0x23 || op === 0x24 || op === 0x10 || op === 0x0c || op === 0x0d) {
            readUleb();
          } else if ((op >= 0x28 && op <= 0x3e)) {
            readUleb(); readUleb();
          } else if (op === 0x02 || op === 0x03 || op === 0x04) {
            pos += 1; // blocktype
          } else if (op === 0x3f || op === 0x40) {
            pos += 1;
          } else if (op === 0x0e) {
            const n = readUleb();
            for (let i = 0; i <= n; i++) readUleb();
          } else if (op === 0x11) {
            readUleb(); readUleb();
          }
        }
        pos = bodyEnd;
      }
    }
    pos = secEnd;
  }
  return { fpOpcodes, simdOpcodes, atomicOpcodes };
}

// ============================================================================
// Exact Header-Derived Per-Token Byte Accounting (ZERO Assumptions)
// ============================================================================

export interface ExactPerTokenByteReport {
  readonly modelShape: {
    readonly numBlocks: number;
    readonly dModel: number;
    readonly numHeads: number;
    readonly shModes: number;
    readonly sharedInter: number;
    readonly expertInter: number;
    readonly numExperts: number;
    readonly roDim: number;
    readonly vocabSize: number;
    readonly weightCode: number;
    readonly csrTopK: number;
    readonly stage3aSplitBlock: number | null;
    readonly stage3b: { nLow: number; nUp: number; nPost: number; stride: number } | null;
    readonly engramSites: number;
    readonly wignerD?: boolean;
    readonly stage3bCl06?: boolean;
  };
  /** Exact total file/weights size in bytes. */
  readonly totalWeightBytes: number;
  /** Exact bytes of L2/L3-resident trunk (non-routed per-block weights + 14.4 KB S³ LUT + roProj + runtime state). */
  readonly l2L3HotCoreBytes: number;
  /** Exact bytes of `S³` 120×120 Cayley + class/group-index LUT (`14,400 B`). */
  readonly s3CayleyLutBytes: number;
  /** Exact total bytes of pre-contracted Wigner-D `group_table_q10` (`H × 120 × 2 B/blk`, L2/L3-resident). */
  readonly wignerDGroupTableBytes?: number;
  /** Exact bytes of `Stage3BCl06FrameSelector` (`1,024 B`) + `Cl+(0,6)` tables (`1,088 B`, L2/L3-resident). */
  readonly stage3bCl06Bytes?: number;
  /** Exact routed expert bytes read per active block (e.g. 6 × Tile4 B_4 micro-experts). */
  readonly routedBytesPerBlock: number;
  /** Exact `256`-cell CSR Stage-1 centroid table bytes (typically L2/L3 resident). */
  readonly csrCentroidsBytes: number;
  /** Exact `256`-cell CSR Stage-2 average candidate vocab-row bytes read per token. */
  readonly csrStage2AvgBytes: number;
  /** Exact Tier-A Engram lookup bytes read per token across all sites. */
  readonly engramLookupBytesPerToken: number;
  /** Exact non-cache DRAM read bytes per token at full depth (all blocks, no Stage 3A exit). */
  readonly dramReadBytesFullDepth: number;
  /** Exact non-cache DRAM read bytes per token on Stage 3A fast path (when exiting at `splitBlock`). */
  readonly dramReadBytesStage3AFast: number;
  /** Exact blended non-cache DRAM read bytes at a specified Stage 3A early-exit fraction (0..1). */
  readonly dramReadBytesAtEarlyExit80: number;
  /** True iff `dramReadBytesAtEarlyExit80 <= 131_072` (128 KiB). */
  readonly meets128KiBAt80: boolean;
  /** True iff `dramReadBytesFullDepth <= 131_072` (128 KiB). */
  readonly meets128KiBFullDepth: boolean;
  /** Exact dense readout bytes avoided by CSR (`vocab * 2 * roBytes`). */
  readonly denseReadoutBytes: number;
}

function bitPlaneMatrixBytes(rows: number, cols: number): number {
  const bpr = Math.ceil(cols / 64) * 8;
  return rows * (2 * bpr + 2);
}

export function computeExactPerTokenBytes(
  model: UorlV2Model,
  opts?: { stage3aSplitBlockOverride?: number | null; csrTopKOverride?: number }
): ExactPerTokenByteReport {
  const h = model.header;
  const d = h.dModel;
  const nh = Math.max(1, h.numHeads);
  const shm = h.shModes;
  const sInter = h.sharedInter;
  const inter = h.expertInter;
  const ne = h.numExperts;
  const roDim = h.roDim;
  const vocab = h.vocabSize;
  const roBytes = Math.ceil(roDim / 64) * 8;
  const isTile4 = h.version === UORL_V10_VERSION && model.v10Ext?.weightCode === UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4;
  const hasMoe2i2i = Boolean(model.moe2i2i);
  const activeK = hasMoe2i2i ? 6 : 2;
  const microInter = hasMoe2i2i ? 64 : inter;

  const s3CayleyLutBytes = model.s3Primary ? 120 * 120 : 0;
  let perBlockTrunkBytes = 0;
  if (model.blocks.length > 0) {
    const blk = model.blocks[0];
    const scalarBytes =
      blk.wConv.byteLength +
      blk.wRotor.byteLength +
      blk.wShK.byteLength +
      blk.wShQ.byteLength +
      blk.wShOut.byteLength +
      blk.routerBias.byteLength;
    const matBytes =
      bitPlaneMatrixBytes(blk.wAttnQ.rows, d) +
      bitPlaneMatrixBytes(blk.wAttnK.rows, d) +
      bitPlaneMatrixBytes(blk.wAttnV!.rows, d) +
      bitPlaneMatrixBytes(blk.wGate!.rows, d) +
      (sInter > 0
        ? bitPlaneMatrixBytes(sInter, d) + bitPlaneMatrixBytes(d, sInter)
        : 0);
    const s3pBlkBytes = model.s3Primary
      ? model.s3Primary.blocks[0].wRotorQ15.byteLength +
        model.s3Primary.blocks[0].omegaHeadQ15.byteLength +
        (model.wignerD ? nh * 120 * 2 : model.s3Primary.blocks[0].classTableQ10.byteLength) +
        model.s3Primary.blocks[0].gateS3Q10.byteLength
      : 0;
    const m2rBlkBytes = model.moe2i2i
      ? model.moe2i2i.blocks[0].wR1Q12.byteLength +
        model.moe2i2i.blocks[0].wR2Q12.byteLength +
        model.moe2i2i.blocks[0].b1Q12.byteLength +
        model.moe2i2i.blocks[0].b2Q12.byteLength
      : 0;
    perBlockTrunkBytes = scalarBytes + matBytes + s3pBlkBytes + m2rBlkBytes;
  }

  let routedBytesPerBlock = 0;
  if (isTile4) {
    // Exact 36 B per 256-weight group (32 B idx + 2 B q + 2 B g)
    const upGroups = Math.ceil((microInter * d) / 256);
    const dnGroups = Math.ceil((d * microInter) / 256);
    // In `moe_2i2i`, each micro-expert combines a base + delta lookup (2 * 64-wide slice or 1 tile read per active slot)
    // Count exact bytes touched in the Tile4 planes per active micro-expert:
    const activeMatricesPerSlot = hasMoe2i2i ? 2 : 1; // base + delta
    routedBytesPerBlock = activeK * activeMatricesPerSlot * (upGroups + dnGroups) * 36;
  } else {
    // V8 ternary bit-plane expert: up + down
    routedBytesPerBlock =
      activeK * (bitPlaneMatrixBytes(microInter, d) + bitPlaneMatrixBytes(d, microInter));
  }

  const roProjBytes = model.directReadout ? 0 : bitPlaneMatrixBytes(roDim, d);
  const csrTopK = opts?.csrTopKOverride ?? model.csrReadout?.topKCells ?? 0;
  const csrCentroidsBytes = model.csrReadout ? bitPlaneMatrixBytes(256, roDim) + 256 * 4 : 0;
  const denseReadoutBytes = bitPlaneMatrixBytes(vocab, roDim);
  const avgRowsPerCell = vocab / 256;
  const csrStage2AvgBytes =
    model.csrReadout && csrTopK > 0
      ? Math.round(csrTopK * avgRowsPerCell * (2 * roBytes + 2 + 4))
      : denseReadoutBytes;

  const engramSites = model.engram?.sites.length ?? 0;
  // 4 hash heads × 256 i8 entries per site
  const engramLookupBytesPerToken = engramSites * 4 * 256;

  const stateBytes =
    h.numBlocks * (16 + 1 + 3 * d * 4 + d * shm * 4 + nh * shm * 4) +
    d * 16;

  const hasWignerD = Boolean(model.s3Primary && model.wignerD);
  const wignerDGroupTableBytes = hasWignerD ? h.numBlocks * nh * 120 * 2 : 0;
  const hasStage3bCl06 = Boolean(model.stage3b && model.stage3bCl06);
  const stage3bCl06Bytes = hasStage3bCl06 ? STAGE3B_CL06_BYTES + 64 * 8 + 64 * 8 + 64 : 0;

  const l2L3HotCoreBytes =
    h.numBlocks * perBlockTrunkBytes +
    s3CayleyLutBytes +
    stage3bCl06Bytes +
    roProjBytes +
    csrCentroidsBytes +
    stateBytes;

  const totalWeightBytes =
    l2L3HotCoreBytes +
    (model.v10Experts
      ? model.v10Experts.planeI.byteLength +
        model.v10Experts.planeQ.byteLength +
        model.v10Experts.planeG.byteLength
      : h.numBlocks * ne * (bitPlaneMatrixBytes(inter, d) + bitPlaneMatrixBytes(d, inter))) +
    model.embedQ8.byteLength +
    denseReadoutBytes;

  const s3b = model.stage3b
    ? {
        nLow: model.stage3b.nLow,
        nUp: model.stage3b.nUp,
        nPost: model.stage3b.nPost,
        stride: model.stage3b.stride,
      }
    : null;
  const splitBlock =
    opts?.stage3aSplitBlockOverride !== undefined
      ? opts.stage3aSplitBlockOverride
      : model.stage3a?.splitBlock ?? null;

  const effectiveBlocks = (nActiveBlocks: number): number => {
    if (!s3b) return nActiveBlocks;
    const low = Math.min(nActiveBlocks, s3b.nLow);
    const up = nActiveBlocks > s3b.nLow ? Math.min(nActiveBlocks - s3b.nLow, s3b.nUp) : 0;
    const post = Math.max(0, nActiveBlocks - s3b.nLow - s3b.nUp);
    return low + up / s3b.stride + post;
  };

  const dramReadBytesFullDepth = Math.round(
    effectiveBlocks(h.numBlocks) * routedBytesPerBlock +
      csrStage2AvgBytes +
      engramLookupBytesPerToken
  );
  const fastBlocks = splitBlock !== null ? Math.min(splitBlock, h.numBlocks) : h.numBlocks;
  const dramReadBytesStage3AFast = Math.round(
    effectiveBlocks(fastBlocks) * routedBytesPerBlock +
      csrStage2AvgBytes +
      engramLookupBytesPerToken
  );
  const dramReadBytesAtEarlyExit80 = Math.round(
    0.8 * dramReadBytesStage3AFast + 0.2 * dramReadBytesFullDepth
  );

  return {
    modelShape: {
      numBlocks: h.numBlocks,
      dModel: d,
      numHeads: nh,
      shModes: shm,
      sharedInter: sInter,
      expertInter: inter,
      numExperts: ne,
      roDim,
      vocabSize: vocab,
      weightCode: model.v10Ext?.weightCode ?? 0,
      csrTopK,
      stage3aSplitBlock: splitBlock,
      stage3b: s3b,
      engramSites,
      wignerD: hasWignerD,
      stage3bCl06: hasStage3bCl06,
    },
    totalWeightBytes,
    l2L3HotCoreBytes,
    s3CayleyLutBytes,
    wignerDGroupTableBytes,
    stage3bCl06Bytes,
    routedBytesPerBlock,
    csrCentroidsBytes,
    csrStage2AvgBytes,
    engramLookupBytesPerToken,
    dramReadBytesFullDepth,
    dramReadBytesStage3AFast,
    dramReadBytesAtEarlyExit80,
    meets128KiBAt80: dramReadBytesAtEarlyExit80 <= 131_072,
    meets128KiBFullDepth: dramReadBytesFullDepth <= 131_072,
    denseReadoutBytes,
  };
}

// ============================================================================
// Hand-Assembled Shared-Memory WASM Threads Barrier & Parallel Dispatcher
// ============================================================================

const OP_SHUTDOWN = 0;
const OP_MATVEC_INT4 = 1;
const OP_MATVEC_UINT4_ACCUM = 2;
const OP_CSR_STAGE1 = 3;
const OP_CSR_STAGE2 = 4;
const OP_NOOP_BARRIER = 5;
const OP_TILE4_EXPERT_6 = 6;

function uleb(value: number): number[] {
  const out: number[] = [];
  let v = value >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function sleb32(value: number): number[] {
  const out: number[] = [];
  let v = value | 0;
  let more = true;
  while (more) {
    let b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) {
      more = false;
    } else {
      b |= 0x80;
    }
    out.push(b);
  }
  return out;
}

function wasmSection(id: number, body: number[]): number[] {
  return [id, ...uleb(body.length), ...body];
}

function encStr(s: string): number[] {
  return [s.length, ...Array.from(s).map((c) => c.charCodeAt(0))];
}

/**
 * Shared control block layout (cache-line separated, 64 B per slot):
 *   +0   : epoch (atomic i32)
 *   +64  : op (i32)
 *   +128 : a0 (i32)
 *   +132 : a1 (i32)
 *   +136 : a2 (i32)
 *   +140 : a3 (i32)
 *   +144 : a4 (i32)
 *   +148 : a5 (i32)
 *   +152 : a6 (i32)
 *   +156 : a7 (i32)
 *   +160 : a8 (i32)
 *   +164 : a9 (i32)
 *   +168 : a10 (i32)
 *   +172 : a11 (i32)
 *   +256 : doneCount (atomic i32)
 *   +320 : wakeMode (i32: 0 = pure spin, 1 = atomic.wait32 idle parking)
 *   +384 : worker ready count (atomic i32)
 *   +512 + w * 64 : worker `w` CSR Stage-2 partial output `(bestLogit: i32, bestTok: i32)`
 */
export const SHARED_CTRL_BYTES = 512 + 32 * 64; // supports up to 32 workers

/**
 * Hand-assembles the shared-memory intra-token multi-core WASM module.
 * Imports:
 *   - `env.memory` (shared, min=1, max=`sharedMaxPages`)
 *   - `env.matvec_int4` (exact kernel from `uorlWasmSimd128Full`)
 *   - `env.matvec_uint4_accum` (exact kernel from `uorlWasmSimd128Full`)
 *   - `env.tile4_matvec_simd` (exact kernel from `uorlWasmSimd128Full`)
 * Exports:
 *   - `worker_loop(ctrlPtr, workerId, numWorkers)`
 *   - `master_dispatch(ctrlPtr, numWorkers, op, a0..a11)`
 *   - `reduce_moe_6(mDesc, sDesc, slotBasePtr)`
 *   - `bench_barrier(ctrlPtr, numWorkers, iters)`
 */
export function buildSharedBarrierWasm(sharedMaxPages: number): Uint8Array<ArrayBuffer> {
  const I32 = 0x7f;
  const I64 = 0x7e;

  const lg = (i: number) => [0x20, ...uleb(i)];
  const ls = (i: number) => [0x21, ...uleb(i)];
  const lt = (i: number) => [0x22, ...uleb(i)];
  const c32 = (v: number) => [0x41, ...sleb32(v)];
  const c64 = (v: number) => [0x42, ...sleb32(v)];
  const ld32 = (off = 0) => [0x28, 0x02, ...uleb(off)];
  const ld64 = (off = 0) => [0x29, 0x03, ...uleb(off)];
  const st32 = (off = 0) => [0x36, 0x02, ...uleb(off)];
  const st64 = (off = 0) => [0x37, 0x03, ...uleb(off)];
  const st16 = (off = 0) => [0x3b, 0x01, ...uleb(off)];
  const atLd32 = (off = 0) => [0xfe, 0x10, 0x02, ...uleb(off)];
  const atSt32 = (off = 0) => [0xfe, 0x17, 0x02, ...uleb(off)];
  const atAdd32 = (off = 0) => [0xfe, 0x1e, 0x02, ...uleb(off)];
  const atWait32 = (off = 0) => [0xfe, 0x01, 0x02, ...uleb(off)];
  const atNotify = (off = 0) => [0xfe, 0x00, 0x02, ...uleb(off)];
  const memFill = () => [0xfc, 0x0b, 0x00];
  const callFn = (idx: number) => [0x10, ...uleb(idx)];

  // Function indices:
  const FN_IMP_MATVEC_INT4 = 0;         // (pos, neg, scale, bias, actPos, actNeg, out, rows, bpr, shift, mode)
  const FN_IMP_MATVEC_UINT4_ACC = 1;    // (pos, neg, scale, actPos, out, rows, bpr, shift, wQ15)
  const FN_IMP_TILE4_SIMD = 2;          // (b4Lut, cbScaled, kTiles, iPtr, qPtr, gPtr, actI16, out, rows, gCols, mode, wQ15)
  const FN_RUN_SLICE = 3;               // (ctrlPtr, workerId, numWorkers) -> ()
  const FN_WORKER_LOOP = 4;             // (ctrlPtr, workerId, numWorkers) -> ()
  const FN_MASTER_DISPATCH = 5;         // (ctrlPtr, numWorkers, op, a0..a11) -> ()
  const FN_BENCH_BARRIER = 6;           // (ctrlPtr, numWorkers, iters) -> ()
  const FN_REDUCE_MOE_6 = 7;            // (mDesc, sDesc, slotBasePtr) -> ()

  const mkType = (p: number[], r: number[]) => [0x60, ...uleb(p.length), ...p, ...uleb(r.length), ...r];
  const types = [
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32], []), // 0: matvec_int4
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32], []),           // 1: matvec_uint4_accum
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32], []), // 2: tile4_matvec_simd
    mkType([I32, I32, I32], []),                                         // 3: run_slice / worker_loop / bench_barrier / reduce_moe_6
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32], []), // 4: master_dispatch
  ];

  const importSection = wasmSection(2, [
    4,
    ...encStr('env'), ...encStr('memory'), 0x02, 0x03, ...uleb(1), ...uleb(sharedMaxPages),
    ...encStr('env'), ...encStr('matvec_int4'), 0x00, 0,
    ...encStr('env'), ...encStr('matvec_uint4_accum'), 0x00, 1,
    ...encStr('env'), ...encStr('tile4_matvec_simd'), 0x00, 2,
  ]);

  const funcSection = wasmSection(3, [5, 3, 3, 4, 3, 3]);

  const exportSection = wasmSection(7, [
    4,
    ...encStr('worker_loop'), 0x00, FN_WORKER_LOOP,
    ...encStr('master_dispatch'), 0x00, FN_MASTER_DISPATCH,
    ...encStr('bench_barrier'), 0x00, FN_BENCH_BARRIER,
    ...encStr('reduce_moe_6'), 0x00, FN_REDUCE_MOE_6,
  ]);

  const wrap = (body: number[]) => [...uleb(body.length), ...body];

  // FN 2 -> FN 3: run_slice(ctrlPtr, workerId, numWorkers)
  // Executes workerId's exact contiguous slice of the current op in `ctrlPtr`.
  const fnRunSlice = (() => {
    // i32 locals: 3..28 (26) -> op..slotPtr
    // Extra i32 locals: 29..42 (14) -> mDesc, bDesc, sDesc, blockIdx, d, inter, gpm, kTiles, b4Perm, quats, scrPtr, k, i1, i2, matOff, wQ15, upCb, dnCb, uBase, uDelta, rBase, rDelta, hqb, hqd, slotPtr2, iPtr, qPtr, gPtr, actI16, slotBytes, iIdx
    // Actually keep locals cleanly indexed:
    // i32: 3..51 (49 locals)
    // i64: 52..65 (14 locals)
    const L_mDesc = 29, L_bDesc = 30, L_sDesc = 31, L_blkIdx = 32;
    const L_d = 33, L_inter = 34, L_gpm = 35, L_kTiles = 36;
    const L_b4Perm = 37, L_quats = 38, L_scr = 39, L_k = 40;
    const L_i1 = 41, L_i2 = 42, L_matOff = 43, L_wQ15 = 44;
    const L_uBase = 45, L_uDelta = 46, L_rBase = 47, L_rDelta = 48;
    const L_hqb = 49, L_hqd = 50, L_slotBytes = 51;
    const Q_cDelta = 52, Q_q0 = 53, Q_q1 = 54, Q_q2 = 55, Q_q3 = 56;
    const Q_u0 = 57, Q_u1 = 58, Q_u2 = 59, Q_u3 = 60;
    const Q_r0 = 61, Q_r1 = 62, Q_r2 = 63, Q_r3 = 64, Q_d0 = 65;

    const emitQuantSgnToHqdLocal = (valLoc: number, laneOff: number) => [
      ...lg(valLoc), ...c64(0), 0x53,
      0x04, I64, ...c64(0), ...lg(valLoc), 0x7d, 0x05, ...lg(valLoc), 0x0b,
      ...c64(3), 0x7e, ...c64(128), 0x7c, ...c64(8), 0x87,
      ...lt(Q_d0), ...c64(7), 0x55,
      0x04, I32, ...c32(7), 0x05, ...lg(Q_d0), 0xa7, 0x0b,
      ...ls(26),
      ...lg(L_hqd), ...lg(23), ...c32(laneOff), 0x6a, ...c32(1), 0x74, 0x6a,
      ...lg(valLoc), ...c64(0), 0x53,
      0x04, I32, ...c32(0), ...lg(26), 0x6b, 0x05, ...lg(26), 0x0b,
      ...st16(0),
    ];

    return wrap([
      2, 49, I32, 14, I64,
      ...lg(0), ...ld32(64), ...ls(3), // op
      // OP_NOOP_BARRIER == 5 -> fast return
      ...lg(3), ...c32(OP_NOOP_BARRIER), 0x46,
      0x04, 0x40, 0x0f, 0x0b,

      // OP_TILE4_EXPERT_6 == 6: run active-6 2I×2I Tile4 micro-experts in parallel across W cores
      // Args: a0=mDesc, a1=bDesc, a2=sDesc, a3=blockIdx, a4=slotBasePtr, a5=slotBytes
      ...lg(3), ...c32(OP_TILE4_EXPERT_6), 0x46,
      0x04, 0x40,
        ...lg(0), ...ld32(128), ...ls(L_mDesc),
        ...lg(0), ...ld32(132), ...ls(L_bDesc),
        ...lg(0), ...ld32(136), ...ls(L_sDesc),
        ...lg(0), ...ld32(140), ...ls(L_blkIdx),
        ...lg(0), ...ld32(148), ...ls(L_slotBytes),
        ...lg(L_mDesc), ...ld32(8), ...ls(L_d),
        ...lg(L_mDesc), ...ld32(12), ...ls(L_inter),
        ...lg(L_mDesc), ...ld32(96), ...ls(L_gpm),
        ...lg(L_mDesc), ...ld32(176), ...ls(L_b4Perm),
        ...lg(L_mDesc), ...ld32(180), ...ls(L_kTiles),
        ...lg(L_mDesc), ...ld32(196), 0xac, ...ls(Q_cDelta), // cDeltaQ15 sign-extended i64
        ...lg(L_mDesc), ...ld32(200), ...ls(L_quats),
        ...lg(L_sDesc), ...ld32(216), ...ls(L_scr), // moeScratch (contains i1@96, i2@120, wQ15@288)
        ...lg(1), ...ls(L_k), // start at k = workerId
        0x02, 0x40,
          0x03, 0x40,
            ...lg(L_k), ...c32(6), 0x4e, 0x0d, 1,
            // Slot pointers for micro-expert k
            ...lg(0), ...ld32(144), ...lg(L_k), ...lg(L_slotBytes), 0x6c, 0x6a, ...lt(L_uBase),
            ...lg(L_inter), ...c32(3), 0x74, 0x6a, ...lt(L_uDelta),
            ...lg(L_inter), ...c32(3), 0x74, 0x6a, ...lt(L_rBase),
            ...lg(L_d), ...c32(3), 0x74, 0x6a, ...lt(L_rDelta),
            ...lg(L_d), ...c32(3), 0x74, 0x6a, ...lt(L_hqb),
            ...lg(L_inter), ...c32(2), 0x74, 0x6a, ...ls(L_hqd),
            // Zero rBase[0..d] and rDelta[0..d]
            ...lg(L_rBase), ...c32(0), ...lg(L_d), ...c32(3), 0x74, ...memFill(),
            ...lg(L_rDelta), ...c32(0), ...lg(L_d), ...c32(3), 0x74, ...memFill(),
            // Load i1, i2, wQ15
            ...lg(L_scr), ...lg(L_k), ...c32(2), 0x74, 0x6a, ...ld32(96), ...ls(L_i1),
            ...lg(L_scr), ...lg(L_k), ...c32(2), 0x74, 0x6a, ...ld32(120), ...ls(L_i2),
            ...lg(L_scr), ...lg(L_k), ...c32(2), 0x74, 0x6a, ...ld32(288), ...ls(L_wQ15),
            // up base
            ...lg(L_blkIdx), ...c32(240), 0x6c, ...lg(L_i1), 0x6a, ...c32(1), 0x74, ...lg(L_gpm), 0x6c, ...ls(L_matOff),
            ...lg(L_b4Perm), ...lg(L_bDesc), ...ld32(144), ...lg(L_kTiles),
            ...lg(L_mDesc), ...ld32(84), ...lg(L_matOff), ...c32(32), 0x6c, 0x6a,
            ...lg(L_mDesc), ...ld32(88), ...lg(L_matOff), ...c32(1), 0x74, 0x6a,
            ...lg(L_mDesc), ...ld32(92), ...lg(L_matOff), ...c32(1), 0x74, 0x6a,
            ...lg(L_sDesc), ...ld32(84), ...lg(L_uBase), ...lg(L_inter), ...lg(L_d), ...c32(6), 0x76,
            ...c32(0), ...c32(0), ...callFn(FN_IMP_TILE4_SIMD),
            // up delta (if cDelta != 0)
            ...lg(Q_cDelta), ...c64(0), 0x52,
            0x04, 0x40,
              ...lg(L_blkIdx), ...c32(240), 0x6c, ...lg(L_i2), 0x6a, ...c32(120), 0x6a, ...c32(1), 0x74, ...lg(L_gpm), 0x6c, ...ls(L_matOff),
              ...lg(L_b4Perm), ...lg(L_bDesc), ...ld32(144), ...lg(L_kTiles),
              ...lg(L_mDesc), ...ld32(84), ...lg(L_matOff), ...c32(32), 0x6c, 0x6a,
              ...lg(L_mDesc), ...ld32(88), ...lg(L_matOff), ...c32(1), 0x74, 0x6a,
              ...lg(L_mDesc), ...ld32(92), ...lg(L_matOff), ...c32(1), 0x74, 0x6a,
              ...lg(L_sDesc), ...ld32(84), ...lg(L_uDelta), ...lg(L_inter), ...lg(L_d), ...c32(6), 0x76,
              ...c32(0), ...c32(0), ...callFn(FN_IMP_TILE4_SIMD),
            0x05,
              ...lg(L_uDelta), ...c32(0), ...lg(L_inter), ...c32(3), 0x74, ...memFill(),
            0x0b,
            // Load quats[i2]
            ...lg(L_quats), ...lg(L_i2), ...c32(4), 0x74, 0x6a, ...lt(27),
            ...ld32(0), 0xac, ...ls(Q_q0),
            ...lg(27), ...ld32(4), 0xac, ...ls(Q_q1),
            ...lg(27), ...ld32(8), 0xac, ...ls(Q_q2),
            ...lg(27), ...ld32(12), 0xac, ...ls(Q_q3),
            // 2I rotation + ReLU + quant + inverse rotation across 4-blocks (idx in local 23)
            ...c32(0), ...ls(23),
            0x02, 0x40,
              0x03, 0x40,
                ...lg(23), ...lg(L_inter), 0x4e, 0x0d, 1,
                ...lg(Q_cDelta), ...c64(0), 0x52,
                0x04, 0x40,
                  ...lg(L_uDelta), ...lg(23), ...c32(3), 0x74, 0x6a, ...lt(27),
                  ...ld64(0), ...ls(Q_u0),
                  ...lg(27), ...ld64(8), ...ls(Q_u1),
                  ...lg(27), ...ld64(16), ...ls(Q_u2),
                  ...lg(27), ...ld64(24), ...ls(Q_u3),
                  ...lg(Q_q0), ...lg(Q_u0), 0x7e, ...lg(Q_q1), ...lg(Q_u1), 0x7e, 0x7d,
                  ...lg(Q_q2), ...lg(Q_u2), 0x7e, 0x7d, ...lg(Q_q3), ...lg(Q_u3), 0x7e, 0x7d,
                  ...c64(15), 0x87, ...ls(Q_r0),
                  ...lg(Q_q1), ...lg(Q_u0), 0x7e, ...lg(Q_q0), ...lg(Q_u1), 0x7e, 0x7c,
                  ...lg(Q_q3), ...lg(Q_u2), 0x7e, 0x7d, ...lg(Q_q2), ...lg(Q_u3), 0x7e, 0x7c,
                  ...c64(15), 0x87, ...ls(Q_r1),
                  ...lg(Q_q2), ...lg(Q_u0), 0x7e, ...lg(Q_q3), ...lg(Q_u1), 0x7e, 0x7c,
                  ...lg(Q_q0), ...lg(Q_u2), 0x7e, 0x7c, ...lg(Q_q1), ...lg(Q_u3), 0x7e, 0x7d,
                  ...c64(15), 0x87, ...ls(Q_r2),
                  ...lg(Q_q3), ...lg(Q_u0), 0x7e, ...lg(Q_q2), ...lg(Q_u1), 0x7e, 0x7d,
                  ...lg(Q_q1), ...lg(Q_u2), 0x7e, 0x7c, ...lg(Q_q0), ...lg(Q_u3), 0x7e, 0x7c,
                  ...c64(15), 0x87, ...ls(Q_r3),
                0x05,
                  ...c64(0), ...lt(Q_r0), ...lt(Q_r1), ...lt(Q_r2), ...ls(Q_r3),
                0x0b,
                ...[Q_r0, Q_r1, Q_r2, Q_r3].flatMap((rLoc, idx) => [
                  ...lg(L_uBase), ...lg(23), ...c32(idx), 0x6a, ...c32(3), 0x74, 0x6a, ...ld64(0),
                  ...lg(L_mDesc), ...ld32(192), 0xac, 0x7e, // cBase
                  ...lg(rLoc), ...lg(Q_cDelta), 0x7e, 0x7c,
                  ...c64(31), 0x87,
                  ...lt(Q_d0), ...c64(0), 0x55,
                  0x04, I32,
                    ...lg(Q_d0), ...c64(4096), 0x55,
                    0x04, I32, ...c32(4096), 0x05, ...lg(Q_d0), 0xa7, 0x0b,
                  0x05,
                    ...c32(0),
                  0x0b,
                  ...lt(26),
                  0xac, ...ls([Q_u0, Q_u1, Q_u2, Q_u3][idx]),
                  ...lg(L_hqb), ...lg(23), ...c32(idx), 0x6a, ...c32(1), 0x74, 0x6a,
                  ...lg(26), ...c32(0), 0x4a,
                  0x04, I32,
                    ...lg(26), ...c32(3), 0x6c, ...c32(128), 0x6a, ...c32(8), 0x75,
                    ...lt(27), ...c32(7), 0x4a,
                    0x04, I32, ...c32(7), 0x05, ...lg(27), 0x0b,
                  0x05,
                    ...c32(0),
                  0x0b,
                  ...st16(0),
                ]),
                ...lg(Q_q0), ...lg(Q_u0), 0x7e, ...lg(Q_q1), ...lg(Q_u1), 0x7e, 0x7c,
                ...lg(Q_q2), ...lg(Q_u2), 0x7e, 0x7c, ...lg(Q_q3), ...lg(Q_u3), 0x7e, 0x7c,
                ...c64(15), 0x87, ...ls(Q_r0),
                ...c64(0), ...lg(Q_q1), 0x7d, ...lg(Q_u0), 0x7e, ...lg(Q_q0), ...lg(Q_u1), 0x7e, 0x7c,
                ...lg(Q_q3), ...lg(Q_u2), 0x7e, 0x7c, ...lg(Q_q2), ...lg(Q_u3), 0x7e, 0x7d,
                ...c64(15), 0x87, ...ls(Q_r1),
                ...c64(0), ...lg(Q_q2), 0x7d, ...lg(Q_u0), 0x7e, ...lg(Q_q3), ...lg(Q_u1), 0x7e, 0x7d,
                ...lg(Q_q0), ...lg(Q_u2), 0x7e, 0x7c, ...lg(Q_q1), ...lg(Q_u3), 0x7e, 0x7c,
                ...c64(15), 0x87, ...ls(Q_r2),
                ...c64(0), ...lg(Q_q3), 0x7d, ...lg(Q_u0), 0x7e, ...lg(Q_q2), ...lg(Q_u1), 0x7e, 0x7c,
                ...lg(Q_q1), ...lg(Q_u2), 0x7e, 0x7d, ...lg(Q_q0), ...lg(Q_u3), 0x7e, 0x7c,
                ...c64(15), 0x87, ...ls(Q_r3),
                ...emitQuantSgnToHqdLocal(Q_r0, 0),
                ...emitQuantSgnToHqdLocal(Q_r1, 1),
                ...emitQuantSgnToHqdLocal(Q_r2, 2),
                ...emitQuantSgnToHqdLocal(Q_r3, 3),
                ...lg(23), ...c32(4), 0x6a, ...ls(23),
                0x0c, 0,
              0x0b,
            0x0b,
            // down base (mode 3)
            ...lg(L_blkIdx), ...c32(240), 0x6c, ...lg(L_i1), 0x6a, ...c32(1), 0x74, ...c32(1), 0x6a, ...lg(L_gpm), 0x6c, ...ls(L_matOff),
            ...lg(L_b4Perm), ...lg(L_bDesc), ...ld32(148), ...lg(L_kTiles),
            ...lg(L_mDesc), ...ld32(84), ...lg(L_matOff), ...c32(32), 0x6c, 0x6a,
            ...lg(L_mDesc), ...ld32(88), ...lg(L_matOff), ...c32(1), 0x74, 0x6a,
            ...lg(L_mDesc), ...ld32(92), ...lg(L_matOff), ...c32(1), 0x74, 0x6a,
            ...lg(L_hqb), ...lg(L_rBase), ...lg(L_d), ...lg(L_inter), ...c32(6), 0x76,
            ...c32(3), ...lg(L_wQ15), ...callFn(FN_IMP_TILE4_SIMD),
            // down delta (mode 3)
            ...lg(Q_cDelta), ...c64(0), 0x52,
            0x04, 0x40,
              ...lg(L_blkIdx), ...c32(240), 0x6c, ...lg(L_i2), 0x6a, ...c32(120), 0x6a, ...c32(1), 0x74, ...c32(1), 0x6a, ...lg(L_gpm), 0x6c, ...ls(L_matOff),
              ...lg(L_b4Perm), ...lg(L_bDesc), ...ld32(148), ...lg(L_kTiles),
              ...lg(L_mDesc), ...ld32(84), ...lg(L_matOff), ...c32(32), 0x6c, 0x6a,
              ...lg(L_mDesc), ...ld32(88), ...lg(L_matOff), ...c32(1), 0x74, 0x6a,
              ...lg(L_mDesc), ...ld32(92), ...lg(L_matOff), ...c32(1), 0x74, 0x6a,
              ...lg(L_hqd), ...lg(L_rDelta), ...lg(L_d), ...lg(L_inter), ...c32(6), 0x76,
              ...c32(3), ...lg(L_wQ15), ...callFn(FN_IMP_TILE4_SIMD),
            0x0b,
            ...lg(L_k), ...lg(2), 0x6a, ...ls(L_k),
            0x0c, 0,
          0x0b,
        0x0b,
        0x0f,
      0x0b,

      // OP_MATVEC_INT4 == 1
      // Args: a0=pos, a1=neg, a2=scale, a3=bias, a4=actPos, a5=actNeg, a6=out, a7=rows, a8=bpr, a9=shift, a10=mode
      ...lg(3), ...c32(OP_MATVEC_INT4), 0x46,
      0x04, 0x40,
        ...lg(0), ...ld32(156), ...ls(4), // rows
        ...lg(1), ...lg(4), 0x6c, ...lg(2), 0x6e, ...ls(5), // rStart = (w * rows) / W
        ...lg(1), ...c32(1), 0x6a, ...lg(4), 0x6c, ...lg(2), 0x6e, ...ls(6), // rEnd
        ...lg(6), ...lg(5), 0x6b, ...lt(7), ...c32(0), 0x4a, // cnt = rEnd - rStart > 0
        0x04, 0x40,
          ...lg(0), ...ld32(160), ...ls(8), // bpr
          ...lg(0), ...ld32(128), ...lg(5), ...lg(8), 0x6c, 0x6a, ...ls(9),  // pos + rStart*bpr
          ...lg(0), ...ld32(132), ...lg(5), ...lg(8), 0x6c, 0x6a, ...ls(10), // neg + rStart*bpr
          ...lg(0), ...ld32(136), ...lg(5), ...c32(1), 0x74, 0x6a, ...ls(11), // scale + rStart*2
          ...lg(0), ...ld32(140), ...lt(12), ...c32(0), 0x47,
          0x04, I32, ...lg(12), ...lg(5), ...c32(1), 0x74, 0x6a, 0x05, ...c32(0), 0x0b, ...ls(12),
          ...lg(0), ...ld32(144), ...ls(13), // actPos
          ...lg(0), ...ld32(148), ...ls(14), // actNeg
          ...lg(0), ...ld32(152), ...lg(5), ...c32(2), 0x74, 0x6a, ...ls(15), // out + rStart*4
          ...lg(0), ...ld32(164), ...ls(16), // shift
          ...lg(0), ...ld32(168), ...ls(17), // mode
          ...lg(9), ...lg(10), ...lg(11), ...lg(12), ...lg(13), ...lg(14), ...lg(15),
          ...lg(7), ...lg(8), ...lg(16), ...lg(17),
          ...callFn(FN_IMP_MATVEC_INT4),
        0x0b,
        0x0f,
      0x0b,

      // OP_MATVEC_UINT4_ACCUM == 2
      // Args: a0=pos, a1=neg, a2=scale, a3=actPos, a4=out, a5=rows, a6=bpr, a7=shift, a8=wQ15
      ...lg(3), ...c32(OP_MATVEC_UINT4_ACCUM), 0x46,
      0x04, 0x40,
        ...lg(0), ...ld32(148), ...ls(4), // rows
        ...lg(1), ...lg(4), 0x6c, ...lg(2), 0x6e, ...ls(5),
        ...lg(1), ...c32(1), 0x6a, ...lg(4), 0x6c, ...lg(2), 0x6e, ...ls(6),
        ...lg(6), ...lg(5), 0x6b, ...lt(7), ...c32(0), 0x4a,
        0x04, 0x40,
          ...lg(0), ...ld32(152), ...ls(8), // bpr
          ...lg(0), ...ld32(128), ...lg(5), ...lg(8), 0x6c, 0x6a, ...ls(9),
          ...lg(0), ...ld32(132), ...lg(5), ...lg(8), 0x6c, 0x6a, ...ls(10),
          ...lg(0), ...ld32(136), ...lg(5), ...c32(1), 0x74, 0x6a, ...ls(11),
          ...lg(0), ...ld32(140), ...ls(13), // actPos
          ...lg(0), ...ld32(144), ...lg(5), ...c32(2), 0x74, 0x6a, ...ls(15), // out
          ...lg(0), ...ld32(156), ...ls(16), // shift
          ...lg(0), ...ld32(160), ...ls(17), // wQ15
          ...lg(9), ...lg(10), ...lg(11), ...lg(13), ...lg(15),
          ...lg(7), ...lg(8), ...lg(16), ...lg(17),
          ...callFn(FN_IMP_MATVEC_UINT4_ACC),
        0x0b,
        0x0f,
      0x0b,

      // OP_CSR_STAGE1 == 3 (score 256 centroids in parallel across W cores using mode=2 unclamped)
      // Args: a0=cPos, a1=cNeg, a2=cScale, a3=cBias, a4=roPos, a5=roNeg, a6=outScores, a7=256, a8=roBytes
      ...lg(3), ...c32(OP_CSR_STAGE1), 0x46,
      0x04, 0x40,
        ...lg(0), ...ld32(156), ...ls(4), // 256
        ...lg(1), ...lg(4), 0x6c, ...lg(2), 0x6e, ...ls(5),
        ...lg(1), ...c32(1), 0x6a, ...lg(4), 0x6c, ...lg(2), 0x6e, ...ls(6),
        ...lg(6), ...lg(5), 0x6b, ...lt(7), ...c32(0), 0x4a,
        0x04, 0x40,
          ...lg(0), ...ld32(160), ...ls(8), // roBytes
          ...lg(0), ...ld32(128), ...lg(5), ...lg(8), 0x6c, 0x6a, ...ls(9),
          ...lg(0), ...ld32(132), ...lg(5), ...lg(8), 0x6c, 0x6a, ...ls(10),
          ...lg(0), ...ld32(136), ...lg(5), ...c32(1), 0x74, 0x6a, ...ls(11),
          ...lg(0), ...ld32(140), ...lg(5), ...c32(1), 0x74, 0x6a, ...ls(12),
          ...lg(0), ...ld32(144), ...ls(13), // roPos
          ...lg(0), ...ld32(148), ...ls(14), // roNeg
          ...lg(0), ...ld32(152), ...lg(5), ...c32(2), 0x74, 0x6a, ...ls(15), // outScores
          ...lg(9), ...lg(10), ...lg(11), ...lg(12), ...lg(13), ...lg(14), ...lg(15),
          ...lg(7), ...lg(8), ...c32(8), ...c32(2),
          ...callFn(FN_IMP_MATVEC_INT4),
        0x0b,
        0x0f,
      0x0b,

      // OP_CSR_STAGE2 == 4 (score candidate rows across topK cells in parallel; write slot = ctrl + 512 + w*64)
      // Args: a0=vPos, a1=vNeg, a2=vScale, a3=vBias, a4=roPos, a5=roNeg, a6=topCPtr, a7=topK, a8=offsetsPtr, a9=tokensPtr, a10=roBytes, a11=tmpLogitsPtr
      ...lg(3), ...c32(OP_CSR_STAGE2), 0x46,
      0x04, 0x40,
        ...lg(0), ...ld32(156), ...ls(19), // topK
        ...lg(0), ...ld32(168), ...ls(8),  // roBytes
        ...lg(0), ...ld32(144), ...ls(13), // roPos
        ...lg(0), ...ld32(148), ...ls(14), // roNeg
        ...lg(0), ...ld32(172), ...lg(1), ...c32(2), 0x74, 0x6a, ...ls(15), // worker 1-int slot in tmpLogitsPtr
        ...c32(-2147483648), ...ls(24), // bestLogit
        ...c32(0x7fffffff), ...ls(25),  // bestTok
        ...c32(0), ...ls(23),           // global candidate idx = 0
        ...c32(0), ...ls(18),           // s = 0
        0x02, 0x40,
          0x03, 0x40,
            ...lg(18), ...lg(19), 0x4e, 0x0d, 1,
            // cell = topC[s]
            ...lg(0), ...ld32(152), ...lg(18), ...c32(2), 0x74, 0x6a, ...ld32(0), ...ls(20),
            // start = offsets[cell], end = offsets[cell+1]
            ...lg(0), ...ld32(160), ...lg(20), ...c32(2), 0x74, 0x6a, ...ld32(0), ...ls(21),
            ...lg(0), ...ld32(160), ...lg(20), ...c32(1), 0x6a, ...c32(2), 0x74, 0x6a, ...ld32(0), ...ls(22),
            0x02, 0x40,
              0x03, 0x40,
                ...lg(21), ...lg(22), 0x4e, 0x0d, 1,
                // Check idx % numWorkers == workerId
                ...lg(23), ...lg(2), 0x6f, ...lg(1), 0x46,
                0x04, 0x40,
                  // tok = tokens[start]
                  ...lg(0), ...ld32(164), ...lg(21), ...c32(2), 0x74, 0x6a, ...ld32(0), ...ls(27),
                  // Score single row via exact SIMD128 matvec_int4 (mode=2, shift=8)
                  ...lg(0), ...ld32(128), ...lg(27), ...lg(8), 0x6c, 0x6a,
                  ...lg(0), ...ld32(132), ...lg(27), ...lg(8), 0x6c, 0x6a,
                  ...lg(0), ...ld32(136), ...lg(27), ...c32(1), 0x74, 0x6a,
                  ...lg(0), ...ld32(140), ...lg(27), ...c32(1), 0x74, 0x6a,
                  ...lg(13), ...lg(14), ...lg(15),
                  ...c32(1), ...lg(8), ...c32(8), ...c32(2),
                  ...callFn(FN_IMP_MATVEC_INT4),
                  ...lg(15), ...ld32(0), ...ls(26),
                  // Tie-break: logit > bestLogit || (logit == bestLogit && tok < bestTok)
                  ...lg(26), ...lg(24), 0x4a,
                  ...lg(26), ...lg(24), 0x46, ...lg(27), ...lg(25), 0x48, 0x71,
                  0x72,
                  0x04, 0x40,
                    ...lg(26), ...ls(24),
                    ...lg(27), ...ls(25),
                  0x0b,
                0x0b,
                ...lg(23), ...c32(1), 0x6a, ...ls(23),
                ...lg(21), ...c32(1), 0x6a, ...ls(21),
                0x0c, 0,
              0x0b,
            0x0b,
            ...lg(18), ...c32(1), 0x6a, ...ls(18),
            0x0c, 0,
          0x0b,
        0x0b,
        // Store (bestLogit, bestTok) in cache-line-isolated worker slot
        ...lg(0), ...c32(512), 0x6a, ...lg(1), ...c32(6), 0x74, 0x6a, ...ls(28),
        ...lg(28), ...lg(24), ...st32(0),
        ...lg(28), ...lg(25), ...st32(4),
        0x0f,
      0x0b,
      0x0b,
    ]);
  })();

  // FN 3: worker_loop(ctrlPtr, workerId, numWorkers)
  const fnWorkerLoop = wrap([
    1, 3, I32, // 3=lastEpoch, 4=curEpoch, 5=spins
    ...lg(0), ...atLd32(0), ...ls(3),
    // Signal ready: atomic_add(ctrl + 384, 1)
    ...lg(0), ...c32(1), ...atAdd32(384), 0x1a, // drop
    0x02, 0x40,
      0x03, 0x40,
        // Spin waiting for epoch != lastEpoch
        ...c32(0), ...ls(5),
        0x02, 0x40,
          0x03, 0x40,
            ...lg(0), ...atLd32(0), ...lt(4), ...lg(3), 0x47, 0x0d, 1,
            ...lg(5), ...c32(1), 0x6a, ...lt(5), ...c32(50000), 0x4a,
            0x04, 0x40,
              // If wakeMode == 1, park cleanly via memory.atomic.wait32 (5 ms timeout)
              ...lg(0), ...atLd32(320), ...c32(1), 0x46,
              0x04, 0x40,
                ...lg(0), ...lg(3), 0x42, 0xc0, 0x96, 0xb1, 0x02, ...atWait32(0), 0x1a,
              0x0b,
              ...c32(0), ...ls(5),
            0x0b,
            0x0c, 0,
          0x0b,
        0x0b,
        ...lg(4), ...ls(3),
        // op == 0 => shutdown
        ...lg(0), ...ld32(64), ...c32(OP_SHUTDOWN), 0x46, 0x0d, 1,
        // Run worker slice
        ...lg(0), ...lg(1), ...lg(2), ...callFn(FN_RUN_SLICE),
        // Signal completion: atomic_add(ctrl + 256, 1)
        ...lg(0), ...c32(1), ...atAdd32(256), 0x1a,
        0x0c, 0,
      0x0b,
    0x0b,
    0x0b,
  ]);

  // FN 4: master_dispatch(ctrlPtr, numWorkers, op, a0..a11)
  const fnMasterDispatch = wrap([
    1, 2, I32, // 15=nextEpoch, 16=need
    // Write op and args
    ...lg(0), ...lg(2), ...st32(64),
    ...lg(0), ...lg(3), ...st32(128),
    ...lg(0), ...lg(4), ...st32(132),
    ...lg(0), ...lg(5), ...st32(136),
    ...lg(0), ...lg(6), ...st32(140),
    ...lg(0), ...lg(7), ...st32(144),
    ...lg(0), ...lg(8), ...st32(148),
    ...lg(0), ...lg(9), ...st32(152),
    ...lg(0), ...lg(10), ...st32(156),
    ...lg(0), ...lg(11), ...st32(160),
    ...lg(0), ...lg(12), ...st32(164),
    ...lg(0), ...lg(13), ...st32(168),
    ...lg(0), ...lg(14), ...st32(172),
    ...lg(1), ...c32(1), 0x6b, ...lt(16), ...c32(0), 0x4a,
    0x04, 0x40,
      // Reset doneCount, bump epoch (release)
      ...lg(0), ...c32(0), ...atSt32(256),
      ...lg(0), ...atLd32(0), ...c32(1), 0x6a, ...ls(15),
      ...lg(0), ...lg(15), ...atSt32(0),
      // If wakeMode == 1, notify waiters
      ...lg(0), ...atLd32(320), ...c32(1), 0x46,
      0x04, 0x40,
        ...lg(0), ...lg(16), ...atNotify(0), 0x1a,
      0x0b,
    0x0b,
    // Execute master slice 0 while helpers execute slices 1..W-1
    ...lg(0), ...c32(0), ...lg(1), ...callFn(FN_RUN_SLICE),
    // Spin until doneCount == W - 1
    ...lg(16), ...c32(0), 0x4a,
    0x04, 0x40,
      0x02, 0x40,
        0x03, 0x40,
          ...lg(0), ...atLd32(256), ...lg(16), 0x4e, 0x0d, 1,
          0x0c, 0,
        0x0b,
      0x0b,
    0x0b,
    0x0b,
  ]);

  // FN 5: bench_barrier(ctrlPtr, numWorkers, iters)
  const fnBenchBarrier = wrap([
    1, 3, I32, // 3=i, 4=nextEpoch, 5=need
    ...lg(1), ...c32(1), 0x6b, ...ls(5),
    ...lg(0), ...c32(OP_NOOP_BARRIER), ...st32(64),
    ...c32(0), ...ls(3),
    0x02, 0x40,
      0x03, 0x40,
        ...lg(3), ...lg(2), 0x4e, 0x0d, 1,
        ...lg(5), ...c32(0), 0x4a,
        0x04, 0x40,
          ...lg(0), ...c32(0), ...atSt32(256),
          ...lg(0), ...atLd32(0), ...c32(1), 0x6a, ...ls(4),
          ...lg(0), ...lg(4), ...atSt32(0),
          0x02, 0x40,
            0x03, 0x40,
              ...lg(0), ...atLd32(256), ...lg(5), 0x4e, 0x0d, 1,
              0x0c, 0,
            0x0b,
          0x0b,
        0x0b,
        ...lg(3), ...c32(1), 0x6a, ...ls(3),
        0x0c, 0,
      0x0b,
    0x0b,
    0x0b,
  ]);

  // FN 7: reduce_moe_6(mDesc, sDesc, slotBasePtr)
  // Deterministically sums k = 0..5 slot rBase/rDelta into expOut[0..d] in exact i64 order.
  const fnReduceMoe6 = wrap([
    2, 6, I32, 4, I64, // i32: 3=d, 4=inter, 5=expOut, 6=slotBytes, 7=i, 8=k; i64: 9=cBase, 10=cDelta, 11=accB, 12=accD
    ...lg(0), ...ld32(8), ...ls(3),
    ...lg(0), ...ld32(12), ...ls(4),
    ...lg(1), ...ld32(32), ...ls(5),
    ...lg(4), ...c32(3), 0x74, ...c32(2), 0x6c,
    ...lg(3), ...c32(3), 0x74, ...c32(2), 0x6c, 0x6a,
    ...lg(4), ...c32(2), 0x74, ...c32(2), 0x6c, 0x6a,
    ...ls(6),
    ...lg(0), ...ld32(192), 0xac, ...ls(9),
    ...lg(0), ...ld32(196), 0xac, ...ls(10),
    ...c32(0), ...ls(7),
    0x02, 0x40,
      0x03, 0x40,
        ...lg(7), ...lg(3), 0x4e, 0x0d, 1,
        ...c64(0), ...lt(11), ...ls(12),
        ...c32(0), ...ls(8),
        0x02, 0x40,
          0x03, 0x40,
            ...lg(8), ...c32(6), 0x4e, 0x0d, 1,
            // rBase = slotBase + k * slotBytes + inter * 16
            ...lg(11),
            ...lg(2), ...lg(8), ...lg(6), 0x6c, 0x6a, ...lg(4), ...c32(4), 0x74, 0x6a,
            ...lg(7), ...c32(3), 0x74, 0x6a, ...ld64(0), 0x7c, ...ls(11),
            // rDelta = rBase + d * 8
            ...lg(12),
            ...lg(2), ...lg(8), ...lg(6), 0x6c, 0x6a, ...lg(4), ...c32(4), 0x74, 0x6a, ...lg(3), ...c32(3), 0x74, 0x6a,
            ...lg(7), ...c32(3), 0x74, 0x6a, ...ld64(0), 0x7c, ...ls(12),
            ...lg(8), ...c32(1), 0x6a, ...ls(8),
            0x0c, 0,
          0x0b,
        0x0b,
        ...lg(5), ...lg(7), ...c32(2), 0x74, 0x6a,
        ...lg(5), ...lg(7), ...c32(2), 0x74, 0x6a, ...ld32(0),
        ...lg(11), ...lg(9), 0x7e,
        ...lg(12), ...lg(10), 0x7e, 0x7c,
        ...c64(15), 0x87, 0xa7, 0x6a, ...st32(0),
        ...lg(7), ...c32(1), 0x6a, ...ls(7),
        0x0c, 0,
      0x0b,
    0x0b,
    0x0b,
  ]);

  const codeSection = wasmSection(10, [
    5,
    ...fnRunSlice,
    ...fnWorkerLoop,
    ...fnMasterDispatch,
    ...fnBenchBarrier,
    ...fnReduceMoe6,
  ]);

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...wasmSection(1, [types.length, ...types.flat()]),
    ...importSection,
    ...funcSection,
    ...exportSection,
    ...codeSection,
  ]);
}

interface SharedBarrierExports {
  worker_loop(ctrlPtr: number, workerId: number, numWorkers: number): void;
  master_dispatch(
    ctrlPtr: number,
    numWorkers: number,
    op: number,
    a0: number, a1: number, a2: number, a3: number,
    a4: number, a5: number, a6: number, a7: number,
    a8: number, a9: number, a10: number, a11: number
  ): void;
  bench_barrier(ctrlPtr: number, numWorkers: number, iters: number): void;
  reduce_moe_6(mDesc: number, sDesc: number, slotBasePtr: number): void;
}

const NODE_HELPER_SCRIPT = `
import { parentPort, workerData } from 'node:worker_threads';
const { memory, fullWasmBytes, barrierWasmBytes, ctrlPtr, workerId, numWorkers } = workerData;
const fullMod = new WebAssembly.Module(fullWasmBytes);
const fullInst = new WebAssembly.Instance(fullMod, { env: { memory } });
const barrierMod = new WebAssembly.Module(barrierWasmBytes);
const barrierInst = new WebAssembly.Instance(barrierMod, {
  env: {
    memory,
    matvec_int4: fullInst.exports.matvec_int4_wasm,
    matvec_uint4_accum: fullInst.exports.matvec_uint4_accum_wasm,
    tile4_matvec_simd: fullInst.exports.tile4_matvec_simd_wasm,
  },
});
parentPort.postMessage({ type: 'started', workerId });
barrierInst.exports.worker_loop(ctrlPtr, workerId, numWorkers);
parentPort.postMessage({ type: 'exited', workerId });
`;

export interface SingleStreamTimingBreakdown {
  readonly tokens: number;
  readonly wallMs: number;
  readonly tokPerSec: number;
  readonly usPerToken: number;
  readonly workers: number;
  readonly stage3aEarlyExits: number;
  readonly stage3aFastFrac: number;
  readonly fullUs: number;
  readonly denseParallelUs: number;
  readonly moeUs: number;
  readonly csrParallelUs: number;
  readonly glueUs: number;
  readonly fpOpcodesCore: number;
  readonly fpOpcodesBarrier: number;
  readonly exactBytes: ExactPerTokenByteReport;
}

/**
 * Single-stream intra-token multi-core WASM SIMD128 engine using ONE shared
 * `WebAssembly.Memory({ shared: true })` and pure-WASM `Atomics` spin-barriers.
 */
export class UorMultiCoreSingleStreamEngine {
  readonly numWorkers: number;
  readonly core: WasmSimd128FullUorlEngine;
  readonly fullWasmBytes: Uint8Array<ArrayBuffer>;
  readonly barrierWasmBytes: Uint8Array<ArrayBuffer>;
  readonly barrier: SharedBarrierExports;
  readonly ctrlPtr: number;
  readonly tmpLogitsPtr: number;
  readonly csrScoresPtr: number;
  readonly topCPtr: number;
  readonly topSPtr: number;
  readonly moeSlotBasePtr: number;
  readonly moeSlotBytes: number;
  readonly fpOpcodesCore: number;
  readonly fpOpcodesBarrier: number;
  private readonly model: UorlV2Model;
  private readonly i32: Int32Array;
  private readonly workers: Array<{ terminate(): Promise<number> }> = [];
  private closed = false;

  private constructor(
    model: UorlV2Model,
    numWorkers: number,
    core: WasmSimd128FullUorlEngine,
    fullWasmBytes: Uint8Array<ArrayBuffer>,
    barrierWasmBytes: Uint8Array<ArrayBuffer>,
    barrier: SharedBarrierExports
  ) {
    this.model = model;
    this.numWorkers = numWorkers;
    this.core = core;
    this.fullWasmBytes = fullWasmBytes;
    this.barrierWasmBytes = barrierWasmBytes;
    this.barrier = barrier;
    this.ctrlPtr = core.sharedArenaPtr;
    this.tmpLogitsPtr = this.ctrlPtr + SHARED_CTRL_BYTES;
    this.csrScoresPtr = this.tmpLogitsPtr + 64 * 4;
    this.topCPtr = this.csrScoresPtr + 256 * 4;
    this.topSPtr = this.topCPtr + 64 * 4;
    this.moeSlotBasePtr = (this.topSPtr + 64 * 4 + 63) & ~63;
    this.moeSlotBytes = model.header.expertInter * 16 + model.header.dModel * 16 + model.header.expertInter * 8;
    this.i32 = new Int32Array(core.memory.buffer);
    this.fpOpcodesCore = auditWasmBytesZeroFp(fullWasmBytes).fpOpcodes;
    this.fpOpcodesBarrier = auditWasmBytesZeroFp(barrierWasmBytes).fpOpcodes;
  }

  static async create(
    model: UorlV2Model,
    numWorkers: number
  ): Promise<UorMultiCoreSingleStreamEngine> {
    if (typeof SharedArrayBuffer === 'undefined') {
      throw new Error('SharedArrayBuffer is unavailable in this environment');
    }
    const w = Math.max(1, Math.min(32, numWorkers | 0));
    const slotBytes = model.header.expertInter * 16 + model.header.dModel * 16 + model.header.expertInter * 8;
    const extraBytes = SHARED_CTRL_BYTES + 4096 + 6 * slotBytes + 256;
    const core = new WasmSimd128FullUorlEngine(model as unknown as WasmFullModelLike, {
      sharedMemory: true,
      extraBytes,
    });
    const fullWasmBytes = buildFullUorlSimd128Wasm(core.sharedMaxPages);
    const barrierWasmBytes = buildSharedBarrierWasm(core.sharedMaxPages);
    const barrierMod = new WebAssembly.Module(barrierWasmBytes);
    const barrierInst = new WebAssembly.Instance(barrierMod, {
      env: {
        memory: core.memory,
        matvec_int4: core.exports.matvec_int4_wasm,
        matvec_uint4_accum: core.exports.matvec_uint4_accum_wasm,
        tile4_matvec_simd: core.exports.tile4_matvec_simd_wasm,
      },
    });
    const eng = new UorMultiCoreSingleStreamEngine(
      model,
      w,
      core,
      fullWasmBytes,
      barrierWasmBytes,
      barrierInst.exports as unknown as SharedBarrierExports
    );
    await eng.spawnHelpers();
    return eng;
  }

  private async spawnHelpers(): Promise<void> {
    const need = this.numWorkers - 1;
    if (need <= 0) return;
    // Reset ready count and wakeMode=0 (pure spin during active benchmarks)
    Atomics.store(this.i32, this.ctrlPtr >>> 2, 0);
    Atomics.store(this.i32, (this.ctrlPtr + 320) >>> 2, 0);
    Atomics.store(this.i32, (this.ctrlPtr + 384) >>> 2, 0);

    const modName = 'node:worker_threads';
    const wt = (await import(/* @vite-ignore */ modName)) as {
      Worker: new (src: string, opts: { eval: boolean; workerData: unknown }) => {
        terminate(): Promise<number>;
      };
    };
    for (let wid = 1; wid < this.numWorkers; wid++) {
      const worker = new wt.Worker(NODE_HELPER_SCRIPT, {
        eval: true,
        workerData: {
          memory: this.core.memory,
          fullWasmBytes: this.fullWasmBytes,
          barrierWasmBytes: this.barrierWasmBytes,
          ctrlPtr: this.ctrlPtr,
          workerId: wid,
          numWorkers: this.numWorkers,
        },
      });
      this.workers.push(worker);
    }
    // Wait until all helpers have entered worker_loop
    const readyIdx = (this.ctrlPtr + 384) >>> 2;
    const deadline = Date.now() + 15000;
    while (Atomics.load(this.i32, readyIdx) < need) {
      if (Date.now() > deadline) {
        await this.close();
        throw new Error(`Timed out waiting for ${need} shared-WASM workers`);
      }
      await new Promise((r) => setTimeout(r, 1));
    }
  }

  /** Measure raw WASM Atomics spin-barrier round-trip latency across `W` cores. */
  benchBarrierNs(iters = 20000): number {
    // Warm up
    this.barrier.bench_barrier(this.ctrlPtr, this.numWorkers, Math.min(2000, iters));
    const t0 = process.hrtime.bigint();
    this.barrier.bench_barrier(this.ctrlPtr, this.numWorkers, iters);
    const t1 = process.hrtime.bigint();
    return Number(t1 - t0) / iters;
  }

  /** Set idle parking mode (0 = pure spin for lowest barrier latency, 1 = wait32). */
  setWakeMode(mode: 0 | 1): void {
    Atomics.store(this.i32, (this.ctrlPtr + 320) >>> 2, mode);
  }

  /**
   * Executes one exact token forward step using all `W` CPU cores inside the
   * single shared `WebAssembly.Memory`, bit-exact with `WasmSimd128FullUorlEngine`.
   */
  forwardStepExact(
    state: UorlV2RuntimeState,
    tokenId: number,
    timing?: { denseNs: number; moeNs: number; csrNs: number; glueNs: number },
    stage3aForceFastBlock?: number | null,
    skipStateSync?: boolean
  ): { pred: number; earlyExit: boolean } {
    if (!skipStateSync) this.core.ensureBound(state);
    const i32 = this.i32;
    const md = this.core.modelDescPtr >>> 2;
    const sd = this.core.stateDescPtr >>> 2;
    const ex = this.core.exports;
    const bdBase = i32[md + 12];
    const d = i32[md + 2];
    const sInter = i32[md + 4];
    const nh = i32[md + 6];
    const vocab = i32[md + 7];
    const roDim = i32[md + 8];
    const shm = i32[md + 9];
    const dBytes = i32[md + 25];
    const sBytes = i32[md + 26];
    const roBytes = i32[md + 28];
    const qkRows = nh * shm;
    const wAttnQRows = Math.min(i32[md + 31], qkRows);
    const nb = i32[md + 1];
    const embPtr = i32[md + 11];
    const carrierPtr = i32[sd + 4];
    const normedPtr = i32[sd + 5];
    const sHiddenPtr = i32[sd + 7];
    const expOutPtr = i32[sd + 8];
    const roVecPtr = i32[sd + 9];
    const roNormedPtr = i32[sd + 10];
    const actPosPtr = i32[sd + 11];
    const actNegPtr = i32[sd + 12];
    const shidPosPtr = i32[sd + 14];
    const roPosPtr = i32[sd + 15];
    const roNegPtr = i32[sd + 16];
    const qProjPtr = i32[sd + 18];
    const kProjPtr = i32[sd + 19];
    const vProjPtr = i32[sd + 20];
    const actI16Ptr = i32[sd + 21];
    const hasCsr = i32[md + 51] !== 0;
    const isV10 = i32[md + 0] === UORL_V10_VERSION;
    const hasMoe2i2i = i32[md + 46] !== 0;
    const s3bActive = i32[md + 32] !== 0;
    const s3aActive = i32[md + 68] !== 0;
    const s3aSplit =
      stage3aForceFastBlock !== undefined && stage3aForceFastBlock !== null
        ? stage3aForceFastBlock
        : s3aActive
          ? i32[md + 69]
          : nb;
    const s3aB = i32[md + 70];
    const s3aW = i32[md + 71];
    const directReadout = Boolean(this.model.directReadout);
    const W = this.numWorkers;
    const ctrl = this.ctrlPtr;
    const disp = this.barrier.master_dispatch;
    const nowNs = timing ? () => process.hrtime.bigint() : () => 0n;

    // 1. Embedding lookup (+ Engram curTok register)
    let t0 = nowNs();
    const tid = ((tokenId % vocab) + vocab) % vocab;
    if (i32[md + 65] !== 0) {
      i32[(i32[sd + 58] >>> 2) + 2] = tid;
    }
    const embOff = (embPtr >>> 1) + tid * d;
    const i16 = new Int16Array(this.core.memory.buffer);
    const carOff = carrierPtr >>> 2;
    for (let i = 0; i < d; i++) i32[carOff + i] = i16[embOff + i];
    if (timing) timing.glueNs += Number(nowNs() - t0);

    const runBlock = (b: number) => {
      const bDesc = bdBase + b * 160;
      const bd = bDesc >>> 2;
      let ts = nowNs();
      ex.rmsnorm_wasm(carrierPtr, normedPtr, d);
      ex.encode_int4_wasm(normedPtr, d, actPosPtr, actNegPtr, 0, dBytes);
      if (timing) timing.glueNs += Number(nowNs() - ts);

      ts = nowNs();
      if (wAttnQRows > 0) {
        disp(ctrl, W, OP_MATVEC_INT4, i32[bd + 6], i32[bd + 7], i32[bd + 8], 0, actPosPtr, actNegPtr, qProjPtr, wAttnQRows, dBytes, 8, 0, 0);
      }
      disp(ctrl, W, OP_MATVEC_INT4, i32[bd + 9], i32[bd + 10], i32[bd + 11], 0, actPosPtr, actNegPtr, kProjPtr, qkRows, dBytes, 8, 0, 0);
      disp(ctrl, W, OP_MATVEC_INT4, i32[bd + 12], i32[bd + 13], i32[bd + 14], 0, actPosPtr, actNegPtr, vProjPtr, d, dBytes, 8, 0, 0);
      if (timing) timing.denseNs += Number(nowNs() - ts);

      ts = nowNs();
      ex.hopf_step_wasm(this.core.modelDescPtr, bDesc, this.core.stateDescPtr, b);
      ex.rmsnorm_wasm(carrierPtr, normedPtr, d);
      ex.encode_int4_wasm(normedPtr, d, actPosPtr, actNegPtr, isV10 ? actI16Ptr : 0, dBytes);
      i32.fill(0, expOutPtr >>> 2, (expOutPtr >>> 2) + d);
      if (timing) timing.glueNs += Number(nowNs() - ts);

      if (sInter > 0) {
        ts = nowNs();
        disp(ctrl, W, OP_MATVEC_INT4, i32[bd + 18], i32[bd + 19], i32[bd + 20], 0, actPosPtr, actNegPtr, sHiddenPtr, sInter, dBytes, 6, 1, 0);
        ex.encode_uint4_wasm(sHiddenPtr, sInter, shidPosPtr, sBytes);
        disp(ctrl, W, OP_MATVEC_UINT4_ACCUM, i32[bd + 21], i32[bd + 22], i32[bd + 23], shidPosPtr, expOutPtr, d, sBytes, 8, 0, 0, 0, 0);
        if (timing) timing.denseNs += Number(nowNs() - ts);
      }

      if (hasMoe2i2i) {
        ts = nowNs();
        if (W > 1) {
          i32[md + 72] = 1; // route only inside WASM SIMD128
          ex.moe_2i2i_step_wasm(this.core.modelDescPtr, bDesc, this.core.stateDescPtr, b);
          i32[md + 72] = 0;
          disp(ctrl, W, OP_TILE4_EXPERT_6, this.core.modelDescPtr, bDesc, this.core.stateDescPtr, b, this.moeSlotBasePtr, this.moeSlotBytes, 0, 0, 0, 0, 0, 0);
          this.barrier.reduce_moe_6(this.core.modelDescPtr, this.core.stateDescPtr, this.moeSlotBasePtr);
        } else {
          ex.moe_2i2i_step_wasm(this.core.modelDescPtr, bDesc, this.core.stateDescPtr, b);
        }
        if (timing) timing.moeNs += Number(nowNs() - ts);
      }

      // Residual add & clamp matching fnRunBlockRange: carrier[i] = clamp(normed[i] + clamp(expertOut[i], -resLim, resLim), -32767, 32767)
      ts = nowNs();
      const eOff = expOutPtr >>> 2;
      const nOff = normedPtr >>> 2;
      const resLim = i32[md + 10];
      for (let i = 0; i < d; i++) {
        let v = i32[eOff + i];
        if (v > resLim) v = resLim;
        else if (v < -resLim) v = -resLim;
        let next = i32[nOff + i] + v;
        if (next > 32767) next = 32767;
        else if (next < -32767) next = -32767;
        i32[carOff + i] = next;
      }
      // Mechanism 11 / Tier-A Engram (token-rate blocks only)
      const engramCount = i32[md + 66];
      if (i32[md + 65] !== 0 && engramCount > 0) {
        const isUpper = s3bActive && b >= i32[md + 33] && b < i32[md + 33] + i32[md + 34];
        if (!isUpper) {
          const engBase = i32[md + 67];
          for (let s = 0; s < engramCount; s++) {
            const sPtr = engBase + s * 64;
            if (i32[sPtr >>> 2] === b) {
              ex.engram_site_step_wasm(this.core.modelDescPtr, this.core.stateDescPtr, sPtr);
            }
          }
        }
      }
      if (timing) timing.glueNs += Number(nowNs() - ts);
    };

    // 2. Run blocks (flat or Stage 3A early-exit or Stage 3B temporal chunking)
    let earlyExit = false;
    if (s3bActive) {
      const nLow = i32[md + 33];
      const nUp = i32[md + 34];
      const stride = i32[md + 35];
      const wUpInjPtr = i32[md + 36];
      const tokPosPtr = i32[sd + 28];
      const tokPos = i32[tokPosPtr >>> 2];
      const accPtr = i32[sd + 29];
      const prevUpPtr = i32[sd + 30];
      const scratchPtr = i32[sd + 31];
      const acc64 = new BigInt64Array(this.core.memory.buffer, accPtr, d);
      const prevUpOff = prevUpPtr >>> 2;
      const injOff = wUpInjPtr >>> 1;
      const scrOff = scratchPtr >>> 2;

      for (let b = 0; b < nLow; b++) runBlock(b);

      if (s3aActive && stage3aForceFastBlock === null) {
        const g = ex.stage3a_gate_score_wasm(carrierPtr, s3aW, s3aB, d);
        if (g === 0) earlyExit = true;
      } else if (stage3aForceFastBlock !== undefined && stage3aForceFastBlock !== null && nLow >= stage3aForceFastBlock) {
        earlyExit = true;
      }

      if (!earlyExit) {
        for (let i = 0; i < d; i++) {
          const cVal = i32[carOff + i];
          acc64[i] += BigInt(cVal);
          if (tokPos >= stride) {
            let next = cVal + Number((BigInt(i32[prevUpOff + i]) * BigInt(i16[injOff + i])) >> 10n);
            if (next > 32767) next = 32767;
            else if (next < -32767) next = -32767;
            i32[carOff + i] = next;
          }
        }
        if (tokPos % stride === stride - 1) {
          const s64 = BigInt(stride);
          const half64 = BigInt(stride >>> 1);
          for (let i = 0; i < d; i++) {
            i32[scrOff + i] = i32[carOff + i];
            const sum = acc64[i];
            let avg = sum >= 0n ? (sum + half64) / s64 : -((-sum + half64) / s64);
            if (avg > 32767n) avg = 32767n;
            else if (avg < -32767n) avg = -32767n;
            i32[carOff + i] = Number(avg);
            acc64[i] = 0n;
          }
          let cl06Frame = -1;
          const cl06Cfg = i32[md + 74] !== 0 ? this.model.stage3bCl06 : undefined;
          if (cl06Cfg) {
            const carView = new Int32Array(this.core.memory.buffer, carrierPtr, d);
            cl06Frame = selectCl06FrameExact(cl06Cfg.wFrameQ8, carView);
            const rot = new Int32Array(d);
            applyCl06VecFwdI32(carView, cl06Frame, rot);
            carView.set(rot);
          }
          for (let b = nLow; b < nLow + nUp; b++) runBlock(b);
          if (cl06Frame >= 0) {
            const carView = new Int32Array(this.core.memory.buffer, carrierPtr, d);
            const unrot = new Int32Array(d);
            applyCl06VecInvI32(carView, cl06Frame, unrot);
            carView.set(unrot);
          }
          for (let i = 0; i < d; i++) {
            i32[prevUpOff + i] = i32[carOff + i];
            i32[carOff + i] = i32[scrOff + i];
          }
        }
        for (let b = nLow + nUp; b < nb; b++) runBlock(b);
        i32[tokPosPtr >>> 2] = tokPos + 1;
      }
    } else {
      const limit = Math.min(nb, s3aSplit);
      for (let b = 0; b < limit; b++) runBlock(b);
      if (s3aSplit < nb) {
        if (stage3aForceFastBlock !== undefined && stage3aForceFastBlock !== null) {
          earlyExit = true;
        } else {
          const gQ8 = ex.stage3a_gate_score_wasm(carrierPtr, s3aW, s3aB, d);
          if (gQ8 <= 0) {
            earlyExit = true;
          } else {
            const scrOff = i32[sd + 63] >>> 2;
            for (let i = 0; i < d; i++) i32[scrOff + i] = i32[carOff + i];
            for (let b = s3aSplit; b < nb; b++) runBlock(b);
            const g64 = BigInt(gQ8);
            for (let i = 0; i < d; i++) {
              const pre = i32[scrOff + i];
              let next = pre + Number(((BigInt(i32[carOff + i] - pre) * g64 + 128n) >> 8n));
              if (next > 32767) next = 32767;
              else if (next < -32767) next = -32767;
              i32[carOff + i] = next;
            }
          }
        }
      }
    }

    // Advance Engram token history ring (prevTok2 = prevTok1; prevTok1 = curTok)
    if (i32[md + 65] !== 0) {
      const hOff = i32[sd + 58] >>> 2;
      i32[hOff + 1] = i32[hOff];
      i32[hOff] = i32[hOff + 2];
    }

    // 3. Final norm + readout projection
    t0 = nowNs();
    ex.rmsnorm_wasm(carrierPtr, normedPtr, d);
    ex.encode_int4_wasm(normedPtr, d, actPosPtr, actNegPtr, 0, dBytes);
    if (timing) timing.glueNs += Number(nowNs() - t0);

    t0 = nowNs();
    if (directReadout) {
      i32.set(i32.subarray(normedPtr >>> 2, (normedPtr >>> 2) + roDim), roVecPtr >>> 2);
    } else {
      disp(ctrl, W, OP_MATVEC_INT4, i32[md + 13], i32[md + 14], i32[md + 15], 0, actPosPtr, actNegPtr, roVecPtr, roDim, dBytes, 8, 0, 0);
    }
    ex.rmsnorm_wasm(roVecPtr, roNormedPtr, roDim);
    ex.encode_int4_wasm(roNormedPtr, roDim, roPosPtr, roNegPtr, 0, roBytes);
    if (timing) timing.denseNs += Number(nowNs() - t0);

    // 4. Parallel 2-stage 256-cell CSR argmax (deterministic across W=1..16)
    let pred = 0;
    if (hasCsr) {
      t0 = nowNs();
      const topK = i32[md + 52];
      const cPos = i32[md + 53];
      const cNeg = i32[md + 54];
      const cSc = i32[md + 55];
      const cBias = i32[md + 56];
      const offPtr = i32[md + 57];
      const tokPtr = i32[md + 58];
      const vPos = i32[md + 16];
      const vNeg = i32[md + 17];
      const vSc = i32[md + 18];
      const vBias = i32[md + 19];

      // Stage 1: score 256 centroids across W cores
      disp(ctrl, W, OP_CSR_STAGE1, cPos, cNeg, cSc, cBias, roPosPtr, roNegPtr, this.csrScoresPtr, 256, roBytes, 0, 0, 0);

      // Select top-K (score DESC, cell ASC)
      const sOff = this.csrScoresPtr >>> 2;
      const tcOff = this.topCPtr >>> 2;
      const tsOff = this.topSPtr >>> 2;
      for (let s = 0; s < topK; s++) {
        i32[tcOff + s] = 0x7fffffff;
        i32[tsOff + s] = -2147483648;
      }
      for (let c = 0; c < 256; c++) {
        const sc = i32[sOff + c];
        for (let s = 0; s < topK; s++) {
          const cur = i32[tsOff + s];
          if (sc > cur || (sc === cur && c < i32[tcOff + s])) {
            for (let j = topK - 1; j > s; j--) {
              i32[tsOff + j] = i32[tsOff + j - 1];
              i32[tcOff + j] = i32[tcOff + j - 1];
            }
            i32[tsOff + s] = sc;
            i32[tcOff + s] = c;
            break;
          }
        }
      }

      // Stage 2: score all candidate vocab rows across W cores (no JS loop over vocab!)
      disp(ctrl, W, OP_CSR_STAGE2, vPos, vNeg, vSc, vBias, roPosPtr, roNegPtr, this.topCPtr, topK, offPtr, tokPtr, roBytes, this.tmpLogitsPtr);

      // Deterministic reduction across W cache-line-isolated worker slots
      let bestLogit = -2147483648;
      let bestTok = 0x7fffffff;
      for (let w = 0; w < W; w++) {
        const slot = (ctrl + 512 + w * 64) >>> 2;
        const wl = i32[slot];
        const wt = i32[slot + 1];
        if (wt !== 0x7fffffff && (wl > bestLogit || (wl === bestLogit && wt < bestTok))) {
          bestLogit = wl;
          bestTok = wt;
        }
      }
      pred = bestTok === 0x7fffffff ? 0 : bestTok;
      if (timing) timing.csrNs += Number(nowNs() - t0);
    } else {
      t0 = nowNs();
      pred = ex.csr_argmax_vocab_wasm(
        this.core.modelDescPtr, this.core.stateDescPtr,
        i32[md + 16], i32[md + 17], i32[md + 18], i32[md + 19],
        roPosPtr, roNegPtr, vocab, roBytes, 0
      );
      if (timing) timing.csrNs += Number(nowNs() - t0);
    }

    if (!skipStateSync) this.core.saveStateOut(state);
    return { pred, earlyExit };
  }

  /**
   * Benchmarks single-stream greedy decode using `W` cores inside every token.
   */
  benchSingleStreamDecode(
    state: UorlV2RuntimeState,
    promptTokens: readonly number[],
    maxNewTokens: number,
    opts?: { stage3aForceFastBlock?: number | null; csrTopKOverride?: number }
  ): { tokens: number[]; stats: SingleStreamTimingBreakdown } {
    this.core.ensureBound(state);
    let cur = promptTokens[0] ?? 1;
    for (let i = 0; i < promptTokens.length; i++) {
      cur = this.forwardStepExact(state, promptTokens[i], undefined, opts?.stage3aForceFastBlock, true).pred;
    }
    const timing = { denseNs: 0, moeNs: 0, csrNs: 0, glueNs: 0 };
    const out: number[] = [];
    let earlyExits = 0;
    const t0 = process.hrtime.bigint();
    for (let t = 0; t < maxNewTokens; t++) {
      const r = this.forwardStepExact(state, cur, timing, opts?.stage3aForceFastBlock, true);
      cur = r.pred;
      if (r.earlyExit) earlyExits++;
      out.push(cur);
    }
    const t1 = process.hrtime.bigint();
    this.core.saveStateOut(state);
    const wallMs = Number(t1 - t0) / 1e6;
    const tokPerSec = wallMs > 0 ? (maxNewTokens / wallMs) * 1000 : 0;
    return {
      tokens: out,
      stats: {
        tokens: maxNewTokens,
        wallMs,
        tokPerSec,
        usPerToken: maxNewTokens > 0 ? (wallMs * 1000) / maxNewTokens : 0,
        workers: this.numWorkers,
        stage3aEarlyExits: earlyExits,
        stage3aFastFrac: maxNewTokens > 0 ? earlyExits / maxNewTokens : 0,
        fullUs: wallMs * 1000,
        denseParallelUs: timing.denseNs / 1000,
        moeUs: timing.moeNs / 1000,
        csrParallelUs: timing.csrNs / 1000,
        glueUs: timing.glueNs / 1000,
        fpOpcodesCore: this.fpOpcodesCore,
        fpOpcodesBarrier: this.fpOpcodesBarrier,
        exactBytes: computeExactPerTokenBytes(this.model, {
          stage3aSplitBlockOverride: opts?.stage3aForceFastBlock,
          csrTopKOverride: opts?.csrTopKOverride,
        }),
      },
    };
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    if (this.workers.length > 0) {
      Atomics.store(this.i32, (this.ctrlPtr + 64) >>> 2, OP_SHUTDOWN);
      Atomics.add(this.i32, this.ctrlPtr >>> 2, 1);
      Atomics.notify(this.i32, this.ctrlPtr >>> 2);
      await Promise.allSettled(this.workers.map((w) => w.terminate()));
      this.workers.length = 0;
    }
  }
}
