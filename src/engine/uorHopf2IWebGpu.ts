/**
 * @fileoverview Bit-Exact WebGPU WGSL Compute Engine for Hopf 2I (Z[φ])
 *
 * Executes exact integer matrix-vector multiplication for 120-element binary
 * icosahedral (2I) golden-ratio `Z[φ]` weights on any WebGPU adapter (Apple Metal,
 * Vulkan, D3D12) using deterministic 32-bit `(lo, hi)` emulated 64-bit signed
 * arithmetic (`I64`) matching `WasmSimd128Hopf2IEngine` and `matvecHopf2IIntegerRef`
 * bit-for-bit, with clean automatic fallback when WebGPU is unavailable.
 */

import { quantizeMatrixHopf2I } from './geometricWeightCodes.ts';
import {
  HOPF2I_PHI_Q15,
  type Hopf2IPackedIntMatrix,
  WasmSimd128Hopf2IEngine,
  getHopf2ILut8,
  matvecHopf2IIntegerRef,
  packHopf2IMatrixForWasm,
} from './uorHopf2IWasm.ts';

// Minimal local WebGPU interfaces so TypeScript compiles without @webgpu/types
interface GpuBufferLike {
  readonly size: number;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

interface GpuComputePassEncoderLike {
  setPipeline(pipeline: unknown): void;
  setBindGroup(index: number, bindGroup: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

interface GpuCommandEncoderLike {
  beginComputePass(): GpuComputePassEncoderLike;
  copyBufferToBuffer(
    source: GpuBufferLike,
    sourceOffset: number,
    destination: GpuBufferLike,
    destinationOffset: number,
    size: number
  ): void;
  finish(): unknown;
}

interface GpuQueueLike {
  writeBuffer(buffer: GpuBufferLike, bufferOffset: number, data: ArrayBufferView): void;
  submit(commandBuffers: readonly unknown[]): void;
  onSubmittedWorkDone(): Promise<void>;
}

interface GpuDeviceLike {
  readonly queue: GpuQueueLike;
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: {
    layout: 'auto';
    compute: { module: unknown; entryPoint: string };
  }): { getBindGroupLayout(index: number): unknown };
  createBuffer(desc: { size: number; usage: number; mappedAtCreation?: boolean }): GpuBufferLike;
  createBindGroup(desc: {
    layout: unknown;
    entries: readonly { binding: number; resource: { buffer: GpuBufferLike } }[];
  }): unknown;
  createCommandEncoder(): GpuCommandEncoderLike;
  pushErrorScope(filter: 'validation' | 'out-of-memory' | 'internal'): void;
  popErrorScope(): Promise<{ message: string } | null>;
  destroy(): void;
}

interface GpuAdapterInfoLike {
  readonly vendor?: string;
  readonly architecture?: string;
  readonly device?: string;
  readonly description?: string;
}

interface GpuAdapterLike {
  readonly info?: GpuAdapterInfoLike;
  requestAdapterInfo?: () => Promise<GpuAdapterInfoLike>;
  requestDevice(): Promise<GpuDeviceLike | null>;
}

interface NavigatorGpuLike {
  requestAdapter(options?: {
    powerPreference?: 'high-performance' | 'low-power';
  }): Promise<GpuAdapterLike | null>;
}

const GPU_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;

const GPU_MAP_READ = 0x0001;

/**
 * Packs `(idx1[b], idx2[b], blockGainQ4[b])` into one `u32` per 4-weight block:
 * bits 0..7 = idx1, bits 8..15 = idx2, bits 16..23 = blockGainQ4.
 */
export function packHopf2IBlocksU32(m: Hopf2IPackedIntMatrix): Uint32Array {
  const n = m.idx1.length;
  const out = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] =
      (m.idx1[i] & 0xff) |
      ((m.idx2[i] & 0xff) << 8) |
      ((m.blockGainQ4[i] & 0xff) << 16);
  }
  return out;
}

export const HOPF2I_MATVEC_WGSL = /* wgsl */ `
struct Params {
  rows: u32,
  blocksPerRow: u32,
  groupBlocks: u32,
  levels: u32,
  shareHalf: u32,
  outShift: u32,
  groupsPerRow: u32,
  pad0: u32,
};

struct I64 {
  lo: u32,
  hi: i32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> lutBuf: array<i32>;
@group(0) @binding(2) var<storage, read> packedBlocks: array<u32>;
@group(0) @binding(3) var<storage, read> gScaleBuf: array<u32>;
@group(0) @binding(4) var<storage, read> actBuf: array<i32>;
@group(0) @binding(5) var<storage, read_write> outI32: array<i32>;
@group(0) @binding(6) var<storage, read_write> outI64: array<u32>;

fn i64_from_i32(x: i32) -> I64 {
  return I64(bitcast<u32>(x), select(0i, -1i, x < 0i));
}

fn i64_add(a: I64, b: I64) -> I64 {
  let lo: u32 = a.lo + b.lo;
  let carry: i32 = select(0i, 1i, lo < a.lo);
  let hi: i32 = a.hi + b.hi + carry;
  return I64(lo, hi);
}

fn i64_neg(a: I64) -> I64 {
  let lo: u32 = (~a.lo) + 1u;
  let carry: i32 = select(0i, 1i, lo == 0u);
  let hi: i32 = (~a.hi) + carry;
  return I64(lo, hi);
}

fn u64_mul_u32_pair(a_lo: u32, a_hi: u32, b: u32) -> I64 {
  let a0: u32 = a_lo & 0xffffu;
  let a1: u32 = a_lo >> 16u;
  let b0: u32 = b & 0xffffu;
  let b1: u32 = b >> 16u;

  let p00: u32 = a0 * b0;
  let p01: u32 = a0 * b1;
  let p10: u32 = a1 * b0;
  let p11: u32 = a1 * b1;

  let mid: u32 = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  let lo: u32 = (p00 & 0xffffu) | ((mid & 0xffffu) << 16u);
  let hi_u: u32 = (mid >> 16u) + (p01 >> 16u) + (p10 >> 16u) + p11 + a_hi * b;
  return I64(lo, bitcast<i32>(hi_u));
}

fn i64_mul_i32_u32(a: i32, b: u32) -> I64 {
  let neg: bool = a < 0i;
  let ua: u32 = select(bitcast<u32>(a), (~bitcast<u32>(a)) + 1u, neg);
  let prod: I64 = u64_mul_u32_pair(ua, 0u, b);
  return select(prod, i64_neg(prod), neg);
}

fn i64_mul_u32(a: I64, b: u32) -> I64 {
  let neg: bool = a.hi < 0i;
  let absA: I64 = select(a, i64_neg(a), neg);
  let prod: I64 = u64_mul_u32_pair(absA.lo, bitcast<u32>(absA.hi), b);
  return select(prod, i64_neg(prod), neg);
}

fn i64_shr_s(a: I64, s: u32) -> I64 {
  if (s == 0u) {
    return a;
  }
  if (s < 32u) {
    let lo: u32 = (a.lo >> s) | (bitcast<u32>(a.hi) << (32u - s));
    let hi: i32 = a.hi >> s;
    return I64(lo, hi);
  }
  if (s < 64u) {
    let s2: u32 = s - 32u;
    let lo: u32 = bitcast<u32>(a.hi >> s2);
    let hi: i32 = select(0i, -1i, a.hi < 0i);
    return I64(lo, hi);
  }
  let signHi: i32 = select(0i, -1i, a.hi < 0i);
  let signLo: u32 = select(0u, 0xffffffffu, a.hi < 0i);
  return I64(signLo, signHi);
}

@compute @workgroup_size(64)
fn hopf2i_matvec_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r: u32 = gid.x;
  if (r >= params.rows) {
    return;
  }

  var acc64: I64 = I64(0u, 0i);
  let rowBlockBase: u32 = r * params.blocksPerRow;
  let rowGroupBase: u32 = r * params.groupsPerRow;

  var grp: u32 = 0u;
  var br: u32 = 0u;
  loop {
    if (br >= params.blocksPerRow) {
      break;
    }
    let brEnd: u32 = min(br + params.groupBlocks, params.blocksPerRow);
    let gScale: u32 = gScaleBuf[rowGroupBase + grp];
    grp = grp + 1u;

    if (gScale == 0u) {
      br = brEnd;
      continue;
    }

    var grpA4x: i32 = 0i;
    var grpB4x: i32 = 0i;

    var bCursor: u32 = br;
    loop {
      if (bCursor >= brEnd) {
        break;
      }
      let blkIdx: u32 = rowBlockBase + bCursor;
      let word: u32 = packedBlocks[blkIdx];
      let xOff: u32 = bCursor * 4u;
      let x0: i32 = actBuf[xOff];
      let x1: i32 = actBuf[xOff + 1u];
      let x2: i32 = actBuf[xOff + 2u];
      let x3: i32 = actBuf[xOff + 3u];

      let packedGain: u32 = (word >> 16u) & 0xffu;
      let g1: u32 = packedGain & 0xfu;
      if (g1 != 0u) {
        let i1: u32 = word & 0xffu;
        let lOff1: u32 = i1 * 8u;
        let da1: i32 =
          lutBuf[lOff1] * x0 +
          lutBuf[lOff1 + 1u] * x1 +
          lutBuf[lOff1 + 2u] * x2 +
          lutBuf[lOff1 + 3u] * x3;
        let db1: i32 =
          lutBuf[lOff1 + 4u] * x0 +
          lutBuf[lOff1 + 5u] * x1 +
          lutBuf[lOff1 + 6u] * x2 +
          lutBuf[lOff1 + 7u] * x3;
        let mul1: i32 = i32(g1 << 1u);
        grpA4x = grpA4x + da1 * mul1;
        grpB4x = grpB4x + db1 * mul1;
      }

      if (params.levels == 2u) {
        let g2: u32 = (packedGain >> 4u) & 0xfu;
        if (g2 != 0u) {
          let scale2U: u32 = select(g2 << 1u, g1, params.shareHalf != 0u);
          if (scale2U != 0u) {
            let i2: u32 = (word >> 8u) & 0xffu;
            let lOff2: u32 = i2 * 8u;
            let da2: i32 =
              lutBuf[lOff2] * x0 +
              lutBuf[lOff2 + 1u] * x1 +
              lutBuf[lOff2 + 2u] * x2 +
              lutBuf[lOff2 + 3u] * x3;
            let db2: i32 =
              lutBuf[lOff2 + 4u] * x0 +
              lutBuf[lOff2 + 5u] * x1 +
              lutBuf[lOff2 + 6u] * x2 +
              lutBuf[lOff2 + 7u] * x3;
            let mul2: i32 = i32(scale2U);
            grpA4x = grpA4x + da2 * mul2;
            grpB4x = grpB4x + db2 * mul2;
          }
        }
      }

      bCursor = bCursor + 1u;
    }

    let bScaled: I64 = i64_shr_s(i64_mul_i32_u32(grpB4x, ${HOPF2I_PHI_Q15}u), 15u);
    let comb64: I64 = i64_add(i64_from_i32(grpA4x), bScaled);
    acc64 = i64_add(acc64, i64_mul_u32(comb64, gScale));
    br = brEnd;
  }

  let shifted: I64 = i64_shr_s(acc64, params.outShift);
  outI32[r] = bitcast<i32>(shifted.lo);
  outI64[r * 2u] = acc64.lo;
  outI64[r * 2u + 1u] = bitcast<u32>(acc64.hi);
}
`;

// ============================================================================
// Deterministic 32-bit JS Mirror of the WGSL I64 Kernel (for Node Verification)
// ============================================================================

interface I64Pair {
  lo: number; // uint32
  hi: number; // int32
}

function i64FromI32(x: number): I64Pair {
  const xi = x | 0;
  return { lo: xi >>> 0, hi: xi < 0 ? -1 : 0 };
}

function i64Add(a: I64Pair, b: I64Pair): I64Pair {
  const lo = (a.lo + b.lo) >>> 0;
  const carry = lo < a.lo ? 1 : 0;
  const hi = (a.hi + b.hi + carry) | 0;
  return { lo, hi };
}

function i64Neg(a: I64Pair): I64Pair {
  const lo = ((~a.lo >>> 0) + 1) >>> 0;
  const carry = lo === 0 ? 1 : 0;
  const hi = (~a.hi + carry) | 0;
  return { lo, hi };
}

function u64MulU32Pair(aLo: number, aHi: number, b: number): I64Pair {
  const a0 = aLo & 0xffff;
  const a1 = aLo >>> 16;
  const b0 = b & 0xffff;
  const b1 = b >>> 16;

  const p00 = Math.imul(a0, b0) >>> 0;
  const p01 = Math.imul(a0, b1) >>> 0;
  const p10 = Math.imul(a1, b0) >>> 0;
  const p11 = Math.imul(a1, b1) >>> 0;

  const mid = ((p00 >>> 16) + (p01 & 0xffff) + (p10 & 0xffff)) >>> 0;
  const lo = ((p00 & 0xffff) | ((mid & 0xffff) << 16)) >>> 0;
  const hiU =
    ((mid >>> 16) + (p01 >>> 16) + (p10 >>> 16) + p11 + Math.imul(aHi, b)) >>> 0;
  return { lo, hi: hiU | 0 };
}

function i64MulI32U32(a: number, b: number): I64Pair {
  const ai = a | 0;
  const neg = ai < 0;
  const ua = neg ? (((~ai >>> 0) + 1) >>> 0) : ai >>> 0;
  const prod = u64MulU32Pair(ua, 0, b >>> 0);
  return neg ? i64Neg(prod) : prod;
}

function i64MulU32(a: I64Pair, b: number): I64Pair {
  const neg = a.hi < 0;
  const absA = neg ? i64Neg(a) : a;
  const prod = u64MulU32Pair(absA.lo, absA.hi >>> 0, b >>> 0);
  return neg ? i64Neg(prod) : prod;
}

function i64ShrS(a: I64Pair, s: number): I64Pair {
  const shift = s >>> 0;
  if (shift === 0) return a;
  if (shift < 32) {
    const lo = ((a.lo >>> shift) | ((a.hi >>> 0) << (32 - shift))) >>> 0;
    const hi = a.hi >> shift;
    return { lo, hi };
  }
  if (shift < 64) {
    const s2 = shift - 32;
    const lo = (a.hi >> s2) >>> 0;
    const hi = a.hi < 0 ? -1 : 0;
    return { lo, hi };
  }
  return a.hi < 0 ? { lo: 0xffffffff, hi: -1 } : { lo: 0, hi: 0 };
}

/**
 * Simulates the exact WGSL `HOPF2I_MATVEC_WGSL` kernel (emulated 64-bit `I64(lo, hi)`
 * using 32-bit operations only) so unit tests verify bit-exact parity even without WebGPU.
 */
export function simulateHopf2IWgslBitExact(
  m: Hopf2IPackedIntMatrix,
  actI16: Int16Array,
  outShift = 15
): { outI32: Int32Array; outI64: BigInt64Array } {
  if (actI16.length < m.cols) {
    throw new Error(`Expected activation length >= ${m.cols}, got ${actI16.length}`);
  }
  const lut = getHopf2ILut8();
  const blocksPerRow = m.cols / 4;
  const groupsPerRow = Math.ceil(blocksPerRow / m.groupBlocks);
  const packedBlocks = packHopf2IBlocksU32(m);
  const outI32 = new Int32Array(m.rows);
  const outI64 = new BigInt64Array(m.rows);

  for (let r = 0; r < m.rows; r++) {
    let acc64: I64Pair = { lo: 0, hi: 0 };
    const rowBlockBase = r * blocksPerRow;
    const rowGroupBase = r * groupsPerRow;

    let grp = 0;
    let br = 0;
    while (br < blocksPerRow) {
      const brEnd = Math.min(br + m.groupBlocks, blocksPerRow);
      const gScale = m.gScaleU16[rowGroupBase + grp++] >>> 0;
      if (gScale === 0) {
        br = brEnd;
        continue;
      }

      let grpA4x = 0;
      let grpB4x = 0;
      for (let bCursor = br; bCursor < brEnd; bCursor++) {
        const word = packedBlocks[rowBlockBase + bCursor];
        const xOff = bCursor * 4;
        const x0 = actI16[xOff];
        const x1 = actI16[xOff + 1];
        const x2 = actI16[xOff + 2];
        const x3 = actI16[xOff + 3];

        const packedGain = (word >>> 16) & 0xff;
        const g1 = packedGain & 0x0f;
        if (g1 !== 0) {
          const i1 = word & 0xff;
          const lOff1 = i1 * 8;
          const da1 =
            (Math.imul(lut[lOff1], x0) +
              Math.imul(lut[lOff1 + 1], x1) +
              Math.imul(lut[lOff1 + 2], x2) +
              Math.imul(lut[lOff1 + 3], x3)) |
            0;
          const db1 =
            (Math.imul(lut[lOff1 + 4], x0) +
              Math.imul(lut[lOff1 + 5], x1) +
              Math.imul(lut[lOff1 + 6], x2) +
              Math.imul(lut[lOff1 + 7], x3)) |
            0;
          const mul1 = (g1 << 1) | 0;
          grpA4x = (grpA4x + Math.imul(da1, mul1)) | 0;
          grpB4x = (grpB4x + Math.imul(db1, mul1)) | 0;
        }

        if (m.levels === 2) {
          const g2 = (packedGain >>> 4) & 0x0f;
          if (g2 !== 0) {
            const scale2U = m.shareHalf ? g1 : (g2 << 1) >>> 0;
            if (scale2U !== 0) {
              const i2 = (word >>> 8) & 0xff;
              const lOff2 = i2 * 8;
              const da2 =
                (Math.imul(lut[lOff2], x0) +
                  Math.imul(lut[lOff2 + 1], x1) +
                  Math.imul(lut[lOff2 + 2], x2) +
                  Math.imul(lut[lOff2 + 3], x3)) |
                0;
              const db2 =
                (Math.imul(lut[lOff2 + 4], x0) +
                  Math.imul(lut[lOff2 + 5], x1) +
                  Math.imul(lut[lOff2 + 6], x2) +
                  Math.imul(lut[lOff2 + 7], x3)) |
                0;
              const mul2 = scale2U | 0;
              grpA4x = (grpA4x + Math.imul(da2, mul2)) | 0;
              grpB4x = (grpB4x + Math.imul(db2, mul2)) | 0;
            }
          }
        }
      }

      const bScaled = i64ShrS(i64MulI32U32(grpB4x, HOPF2I_PHI_Q15), 15);
      const comb64 = i64Add(i64FromI32(grpA4x), bScaled);
      acc64 = i64Add(acc64, i64MulU32(comb64, gScale));
      br = brEnd;
    }

    const shifted = i64ShrS(acc64, outShift);
    outI32[r] = shifted.lo | 0;
    outI64[r] = (BigInt(acc64.hi) << 32n) | BigInt(acc64.lo >>> 0);
  }

  return { outI32, outI64 };
}

// ============================================================================
// Live WebGPU Device Engine
// ============================================================================

export class WebGpuHopf2IEngine {
  readonly rows: number;
  readonly cols: number;
  readonly blocksPerRow: number;
  readonly groupsPerRow: number;
  readonly groupBlocks: number;
  readonly levels: 1 | 2;
  readonly shareHalf: boolean;
  readonly adapterLabel: string;

  private readonly device: GpuDeviceLike;
  private readonly pipeline: { getBindGroupLayout(index: number): unknown };
  private readonly bindGroup: unknown;
  private readonly paramsBuf: GpuBufferLike;
  private readonly lutBuf: GpuBufferLike;
  private readonly packedBuf: GpuBufferLike;
  private readonly gScaleBuf: GpuBufferLike;
  private readonly actBuf: GpuBufferLike;
  private readonly outI32Buf: GpuBufferLike;
  private readonly outI64Buf: GpuBufferLike;
  private readonly readI32Buf: GpuBufferLike;
  private readonly readI64Buf: GpuBufferLike;
  private readonly actScratch: Int32Array;
  private readonly paramsScratch: Uint32Array;
  private destroyed = false;

  private constructor(
    device: GpuDeviceLike,
    adapterLabel: string,
    m: Hopf2IPackedIntMatrix,
    pipeline: { getBindGroupLayout(index: number): unknown },
    buffers: {
      paramsBuf: GpuBufferLike;
      lutBuf: GpuBufferLike;
      packedBuf: GpuBufferLike;
      gScaleBuf: GpuBufferLike;
      actBuf: GpuBufferLike;
      outI32Buf: GpuBufferLike;
      outI64Buf: GpuBufferLike;
      readI32Buf: GpuBufferLike;
      readI64Buf: GpuBufferLike;
    }
  ) {
    this.device = device;
    this.adapterLabel = adapterLabel;
    this.rows = m.rows;
    this.cols = m.cols;
    this.blocksPerRow = m.cols / 4;
    this.groupBlocks = m.groupBlocks;
    this.groupsPerRow = Math.ceil(this.blocksPerRow / m.groupBlocks);
    this.levels = m.levels;
    this.shareHalf = m.shareHalf;
    this.pipeline = pipeline;
    this.paramsBuf = buffers.paramsBuf;
    this.lutBuf = buffers.lutBuf;
    this.packedBuf = buffers.packedBuf;
    this.gScaleBuf = buffers.gScaleBuf;
    this.actBuf = buffers.actBuf;
    this.outI32Buf = buffers.outI32Buf;
    this.outI64Buf = buffers.outI64Buf;
    this.readI32Buf = buffers.readI32Buf;
    this.readI64Buf = buffers.readI64Buf;
    this.actScratch = new Int32Array(this.cols);
    this.paramsScratch = new Uint32Array(8);

    this.bindGroup = device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.lutBuf } },
        { binding: 2, resource: { buffer: this.packedBuf } },
        { binding: 3, resource: { buffer: this.gScaleBuf } },
        { binding: 4, resource: { buffer: this.actBuf } },
        { binding: 5, resource: { buffer: this.outI32Buf } },
        { binding: 6, resource: { buffer: this.outI64Buf } },
      ],
    });
  }

  static async create(m: Hopf2IPackedIntMatrix): Promise<WebGpuHopf2IEngine | null> {
    const nav = (globalThis as { navigator?: { gpu?: NavigatorGpuLike } }).navigator;
    if (!nav?.gpu) return null;

    let adapter: GpuAdapterLike | null = null;
    try {
      adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' });
    } catch {
      return null;
    }
    if (!adapter) return null;

    let adapterLabel = 'WebGPU';
    try {
      const info = adapter.info ?? (await adapter.requestAdapterInfo?.());
      const parts = [info?.vendor, info?.architecture, info?.description].filter(Boolean);
      if (parts.length > 0) adapterLabel = parts.join(' ');
    } catch {
      // Ignore optional adapter metadata
    }

    const device = await adapter.requestDevice();
    if (!device) return null;

    device.pushErrorScope('validation');
    try {
      const module = device.createShaderModule({ code: HOPF2I_MATVEC_WGSL });
      const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module, entryPoint: 'hopf2i_matvec_main' },
      });

      const lut8 = getHopf2ILut8();
      const lutI32 = new Int32Array(lut8.length);
      for (let i = 0; i < lut8.length; i++) lutI32[i] = lut8[i];

      const packedBlocks = packHopf2IBlocksU32(m);
      const gScaleU32 = new Uint32Array(Math.max(1, m.gScaleU16.length));
      for (let i = 0; i < m.gScaleU16.length; i++) gScaleU32[i] = m.gScaleU16[i];

      const paramsBuf = device.createBuffer({
        size: 32,
        usage: GPU_USAGE.UNIFORM | GPU_USAGE.COPY_DST,
      });
      const lutBuf = device.createBuffer({
        size: lutI32.byteLength,
        usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST,
      });
      const packedBuf = device.createBuffer({
        size: Math.max(4, packedBlocks.byteLength),
        usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST,
      });
      const gScaleBuf = device.createBuffer({
        size: Math.max(4, gScaleU32.byteLength),
        usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST,
      });
      const actBuf = device.createBuffer({
        size: Math.max(4, m.cols * 4),
        usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST,
      });
      const outI32Buf = device.createBuffer({
        size: Math.max(4, m.rows * 4),
        usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC,
      });
      const outI64Buf = device.createBuffer({
        size: Math.max(8, m.rows * 8),
        usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC,
      });
      const readI32Buf = device.createBuffer({
        size: Math.max(4, m.rows * 4),
        usage: GPU_USAGE.MAP_READ | GPU_USAGE.COPY_DST,
      });
      const readI64Buf = device.createBuffer({
        size: Math.max(8, m.rows * 8),
        usage: GPU_USAGE.MAP_READ | GPU_USAGE.COPY_DST,
      });

      device.queue.writeBuffer(lutBuf, 0, lutI32);
      device.queue.writeBuffer(packedBuf, 0, packedBlocks);
      device.queue.writeBuffer(gScaleBuf, 0, gScaleU32);

      const err = await device.popErrorScope();
      if (err) {
        device.destroy();
        throw new Error(`WebGPU shader validation error: ${err.message}`);
      }

      return new WebGpuHopf2IEngine(device, adapterLabel, m, pipeline, {
        paramsBuf,
        lutBuf,
        packedBuf,
        gScaleBuf,
        actBuf,
        outI32Buf,
        outI64Buf,
        readI32Buf,
        readI64Buf,
      });
    } catch (err) {
      try {
        await device.popErrorScope();
      } catch {
        // Ignore cleanup pop failure
      }
      device.destroy();
      throw err;
    }
  }

  async matvecInt64(
    actI16: Int16Array,
    outShift = 15
  ): Promise<{ outI32: Int32Array; outI64: BigInt64Array }> {
    if (this.destroyed) throw new Error('WebGpuHopf2IEngine has been destroyed.');
    if (actI16.length < this.cols) {
      throw new Error(`Expected activation length >= ${this.cols}, got ${actI16.length}`);
    }

    for (let i = 0; i < this.cols; i++) {
      this.actScratch[i] = actI16[i];
    }
    this.paramsScratch[0] = this.rows >>> 0;
    this.paramsScratch[1] = this.blocksPerRow >>> 0;
    this.paramsScratch[2] = this.groupBlocks >>> 0;
    this.paramsScratch[3] = this.levels >>> 0;
    this.paramsScratch[4] = this.shareHalf ? 1 : 0;
    this.paramsScratch[5] = outShift >>> 0;
    this.paramsScratch[6] = this.groupsPerRow >>> 0;
    this.paramsScratch[7] = 0;

    this.device.queue.writeBuffer(this.paramsBuf, 0, this.paramsScratch);
    this.device.queue.writeBuffer(this.actBuf, 0, this.actScratch);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(this.rows / 64), 1, 1);
    pass.end();
    enc.copyBufferToBuffer(this.outI32Buf, 0, this.readI32Buf, 0, this.rows * 4);
    enc.copyBufferToBuffer(this.outI64Buf, 0, this.readI64Buf, 0, this.rows * 8);
    this.device.queue.submit([enc.finish()]);

    await Promise.all([
      this.readI32Buf.mapAsync(GPU_MAP_READ, 0, this.rows * 4),
      this.readI64Buf.mapAsync(GPU_MAP_READ, 0, this.rows * 8),
    ]);

    const outI32 = new Int32Array(this.readI32Buf.getMappedRange(0, this.rows * 4)).slice();
    const rawU32Pairs = new Uint32Array(this.readI64Buf.getMappedRange(0, this.rows * 8));
    const outI64 = new BigInt64Array(this.rows);
    for (let r = 0; r < this.rows; r++) {
      const lo = rawU32Pairs[r * 2];
      const hi = rawU32Pairs[r * 2 + 1] | 0;
      outI64[r] = (BigInt(hi) << 32n) | BigInt(lo >>> 0);
    }

    this.readI32Buf.unmap();
    this.readI64Buf.unmap();
    return { outI32, outI64 };
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.paramsBuf.destroy();
    this.lutBuf.destroy();
    this.packedBuf.destroy();
    this.gScaleBuf.destroy();
    this.actBuf.destroy();
    this.outI32Buf.destroy();
    this.outI64Buf.destroy();
    this.readI32Buf.destroy();
    this.readI64Buf.destroy();
    this.device.destroy();
  }
}

function mulberry32(seed: number): () => number {
  let t = seed >>> 0;
  return () => {
    t = (t + 0x6d2b79f5) | 0;
    let x = Math.imul(t ^ (t >>> 15), 1 | t);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

export interface Hopf2IWebGpuVsWasmReport {
  readonly rows: number;
  readonly cols: number;
  readonly wasmMs: number;
  readonly scalarBigIntMs: number;
  readonly wasmSpeedup: number;
  readonly wasmBitExact: boolean;
  readonly webgpuAvailable: boolean;
  readonly webgpuAdapterLabel: string | null;
  readonly webgpuMs: number | null;
  readonly webgpuSpeedupVsScalar: number | null;
  readonly webgpuBitExact: boolean | null;
  readonly webgpuError: string | null;
}

/**
 * Benchmarks Hopf 2I (`Z[φ]`) integer matvec across WebGPU WGSL (if available),
 * WASM SIMD128, and scalar BigInt reference on `(rows x cols)`, checking bit-exact parity.
 */
export async function benchmarkHopf2IWebGpuVsWasm(
  rows = 256,
  cols = 512,
  iters = 10
): Promise<Hopf2IWebGpuVsWasmReport> {
  const rng = mulberry32(0x48324902);
  const w = new Float32Array(rows * cols);
  for (let i = 0; i < w.length; i++) w[i] = (rng() * 2 - 1) * 0.5;
  const x = new Int16Array(cols);
  for (let i = 0; i < cols; i++) x[i] = ((rng() * 1024) | 0) - 512;

  const q = quantizeMatrixHopf2I(w, rows, cols, 2, { shareLevel2HalfScale: true });
  const packed = packHopf2IMatrixForWasm(q, true);
  const wasmEngine = WasmSimd128Hopf2IEngine.fromMatrix(packed);
  const wasmOut = new Int32Array(rows);

  wasmEngine.matvec(0, x, 15, wasmOut);
  const ref = matvecHopf2IIntegerRef(packed, x, 15);
  let wasmBitExact = true;
  for (let r = 0; r < rows; r++) {
    if (wasmOut[r] !== ref.outI32[r]) {
      wasmBitExact = false;
      break;
    }
  }

  const tW0 = performance.now();
  for (let i = 0; i < iters; i++) wasmEngine.matvec(0, x, 15, wasmOut);
  const wasmMs = Math.max(0.001, performance.now() - tW0);

  const tS0 = performance.now();
  for (let i = 0; i < iters; i++) matvecHopf2IIntegerRef(packed, x, 15);
  const scalarBigIntMs = Math.max(0.001, performance.now() - tS0);
  const wasmSpeedup = Number((scalarBigIntMs / wasmMs).toFixed(2));

  let webgpuAvailable = false;
  let webgpuAdapterLabel: string | null = null;
  let webgpuMs: number | null = null;
  let webgpuSpeedupVsScalar: number | null = null;
  let webgpuBitExact: boolean | null = null;
  let webgpuError: string | null = null;

  try {
    const gpuEngine = await WebGpuHopf2IEngine.create(packed);
    if (gpuEngine) {
      webgpuAvailable = true;
      webgpuAdapterLabel = gpuEngine.adapterLabel;
      try {
        const warm = await gpuEngine.matvecInt64(x, 15);
        let exact = true;
        for (let r = 0; r < rows; r++) {
          if (warm.outI32[r] !== ref.outI32[r] || warm.outI64[r] !== ref.outI64[r]) {
            exact = false;
            break;
          }
        }
        webgpuBitExact = exact;

        const tG0 = performance.now();
        for (let i = 0; i < iters; i++) {
          await gpuEngine.matvecInt64(x, 15);
        }
        webgpuMs = Number(Math.max(0.001, performance.now() - tG0).toFixed(3));
        webgpuSpeedupVsScalar = Number((scalarBigIntMs / webgpuMs).toFixed(2));
      } finally {
        gpuEngine.destroy();
      }
    }
  } catch (err) {
    webgpuError = err instanceof Error ? err.message : String(err);
  }

  return {
    rows,
    cols,
    wasmMs: Number(wasmMs.toFixed(3)),
    scalarBigIntMs: Number(scalarBigIntMs.toFixed(3)),
    wasmSpeedup,
    wasmBitExact,
    webgpuAvailable,
    webgpuAdapterLabel,
    webgpuMs,
    webgpuSpeedupVsScalar,
    webgpuBitExact,
    webgpuError,
  };
}
