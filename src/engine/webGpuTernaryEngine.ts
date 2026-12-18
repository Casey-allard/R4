/**
 * UOR-R4 Native WebGPU Compute Engine (Hardware `countOneBits()` Z/256Z + Tsallis-16 Attention)
 *
 * Executes the entire converted causal LM forward pass directly on the browser's GPU:
 *   - 0 Floating-Point MatMuls (100% hardware GPU `countOneBits()` over Z/256Z Ternary Bit-Planes)
 *   - 0 Softmax by default (Q15 Integer Compact-Support Tsallis-16 Sparse Attention on GPU)
 *   - Zero per-layer CPU<->GPU readbacks: all 24-30 layers + LM Head run in ONE `queue.submit()`!
 *   - Non-blocking pipelined prompt prefill (only reads back logits on the final token step)
 *   - Automatically falls back cleanly to `wasm-popcnt-4x` if WebGPU is unavailable or limits are exceeded.
 */

import type { ConvertedModelConfig, ConvertedUorR4Checkpoint } from './convertedUorR4Model';
import { packFloat32ScalesToFp16U32 } from './incrementalDecoder';
import { TernaryBitPlaneMatrix } from './ternaryBitPlaneKernel';

// WebGPU uses 4-bit signed Z/256Z activation planes ({-15..+15}, 5 u32s/block: sign + m0..m3)
// cutting popcount ALU ops 33% and activation memory traffic 29% with high quantization SNR.
export const GPU_ACT_PLANES_STRIDE = 5;

// Maximum tokens verified simultaneously with logits in ONE single-weight-load GPU pass (1 anchor + up to 7 D11 draft tokens)
export const MAX_SPEC_BATCH = 8;
// Maximum prompt tokens prefilled simultaneously in ONE single-weight-load GPU pass (no LM head)
export const MAX_PREFILL_BATCH = 64;
// Compact GPU-reduced Top-K candidate count per token (512 bytes readback instead of 1+ MB full logits!)
export const GPU_TOPK_K = 64;
const GPU_TOPK_CHUNKS = 64;
const GPU_TOPK_PER_CHUNK = 16;

export interface GpuTopKRow {
  readonly ids: Uint32Array;
  readonly logits: Float32Array;
}

// Minimal local WebGPU interfaces so TypeScript compiles cleanly without @webgpu/types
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
  readonly limits: {
    readonly maxStorageBufferBindingSize: number;
    readonly maxBufferSize: number;
    readonly maxComputeWorkgroupsPerDimension: number;
  };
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

interface GpuAdapterLike {
  readonly features?: { has(name: string): boolean };
  readonly info?: {
    readonly subgroupMinSize?: number;
    readonly subgroupMaxSize?: number;
  };
  readonly limits: {
    readonly maxStorageBufferBindingSize: number;
    readonly maxBufferSize: number;
    readonly minSubgroupSize?: number;
  };
  requestDevice(desc?: {
    requiredFeatures?: readonly string[];
    requiredLimits?: Record<string, number>;
  }): Promise<GpuDeviceLike | null>;
}

interface NavigatorGpuLike {
  requestAdapter(options?: { powerPreference?: 'high-performance' | 'low-power' }): Promise<GpuAdapterLike | null>;
}

const GPU_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;

const GPU_MAP_READ = 0x0001;

// ---------------------------------------------------------------------------
// WGSL Compute Shaders (0 MatMul, 0 Softmax by default)
// ---------------------------------------------------------------------------

const RMSNORM_WGSL = /* wgsl */ `
struct RmsParams {
  n: u32,
  eps: f32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> params: RmsParams;
@group(0) @binding(1) var<storage, read> xIn: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> outVec: array<f32>;

var<workgroup> partialSum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let n = params.n;
  var ss: f32 = 0.0;
  var i = tid;
  while (i < n) {
    let v = xIn[i];
    ss = ss + v * v;
    i = i + 64u;
  }
  partialSum[tid] = ss;
  workgroupBarrier();

  var stride: u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      partialSum[tid] = partialSum[tid] + partialSum[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let invRms = inverseSqrt(partialSum[0] / f32(n) + params.eps);
  i = tid;
  while (i < n) {
    outVec[i] = xIn[i] * invRms * weight[i];
    i = i + 64u;
  }
}
`;

const QUANTIZE_ACT_Z256_WGSL = /* wgsl */ `
struct QuantParams {
  cols: u32,
  blocks: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> params: QuantParams;
@group(0) @binding(1) var<storage, read> xVec: array<f32>;
@group(0) @binding(2) var<storage, read_write> xPlanes: array<u32>;
@group(0) @binding(3) var<storage, read_write> xScales: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.blocks) { return; }

  let colStart = b * 32u;
  let colEnd = min(colStart + 32u, params.cols);

  var maxAbs: f32 = 0.0;
  for (var c = colStart; c < colEnd; c = c + 1u) {
    let av = abs(xVec[c]);
    if (av > maxAbs) { maxAbs = av; }
  }

  let scale = maxAbs / 15.0;
  xScales[b] = scale;

  var signBits: u32 = 0u;
  var m0: u32 = 0u;
  var m1: u32 = 0u;
  var m2: u32 = 0u;
  var m3: u32 = 0u;

  if (scale > 1e-12) {
    let invScale = 1.0 / scale;
    for (var c = colStart; c < colEnd; c = c + 1u) {
      let v = xVec[c];
      let q = u32(min(15.0, round(abs(v) * invScale)));
      if (q > 0u) {
        let bit = 1u << (c - colStart);
        if (v < 0.0) { signBits = signBits | bit; }
        if ((q & 1u) != 0u) { m0 = m0 | bit; }
        if ((q & 2u) != 0u) { m1 = m1 | bit; }
        if ((q & 4u) != 0u) { m2 = m2 | bit; }
        if ((q & 8u) != 0u) { m3 = m3 | bit; }
      }
    }
  }

  let off = b * 5u;
  xPlanes[off] = signBits;
  xPlanes[off + 1u] = m0;
  xPlanes[off + 2u] = m1;
  xPlanes[off + 3u] = m2;
  xPlanes[off + 4u] = m3;
}
`;

export const RMSNORM_QUANTIZE_WGSL = /* wgsl */ `
struct RmsQuantParams {
  n: u32,
  eps: f32,
  blocks: u32,
  pad0: u32,
};

@group(0) @binding(0) var<uniform> params: RmsQuantParams;
@group(0) @binding(1) var<storage, read> xIn: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> xPlanes: array<u32>;
@group(0) @binding(4) var<storage, read_write> xScales: array<f32>;

var<workgroup> partialSum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let n = params.n;
  var ss: f32 = 0.0;
  var i = tid;
  while (i < n) {
    let v = xIn[i];
    ss = ss + v * v;
    i = i + 64u;
  }
  partialSum[tid] = ss;
  workgroupBarrier();

  var stride: u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      partialSum[tid] = partialSum[tid] + partialSum[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let invRms = inverseSqrt(partialSum[0] / f32(n) + params.eps);
  var b = tid;
  while (b < params.blocks) {
    let colStart = b * 32u;
    let colEnd = min(colStart + 32u, n);
    var vals: array<f32, 32>;
    var maxAbs: f32 = 0.0;
    for (var c = colStart; c < colEnd; c = c + 1u) {
      let nv = xIn[c] * invRms * weight[c];
      vals[c - colStart] = nv;
      let av = abs(nv);
      if (av > maxAbs) { maxAbs = av; }
    }

    let scale = maxAbs / 15.0;
    xScales[b] = scale;

    var signBits: u32 = 0u;
    var m0: u32 = 0u;
    var m1: u32 = 0u;
    var m2: u32 = 0u;
    var m3: u32 = 0u;

    if (scale > 1e-12) {
      let invScale = 1.0 / scale;
      let count = colEnd - colStart;
      for (var k = 0u; k < count; k = k + 1u) {
        let v = vals[k];
        let q = u32(min(15.0, round(abs(v) * invScale)));
        if (q > 0u) {
          let bit = 1u << k;
          if (v < 0.0) { signBits = signBits | bit; }
          if ((q & 1u) != 0u) { m0 = m0 | bit; }
          if ((q & 2u) != 0u) { m1 = m1 | bit; }
          if ((q & 4u) != 0u) { m2 = m2 | bit; }
          if ((q & 8u) != 0u) { m3 = m3 | bit; }
        }
      }
    }

    let off = b * 5u;
    xPlanes[off] = signBits;
    xPlanes[off + 1u] = m0;
    xPlanes[off + 2u] = m1;
    xPlanes[off + 3u] = m2;
    xPlanes[off + 4u] = m3;
    b = b + 64u;
  }
}
`;

/** Number of output rows computed per 128-thread coalesced matvec workgroup (8 rows x 16 lanes). */
export const MATVEC_ROWS_PER_WG = 8;

export const TERNARY_MATVEC_WGSL = /* wgsl */ `
struct MatVecParams {
  rows: u32,
  blocksPerRow: u32,
  numPlanes: u32,
  flags: u32, // bit0 = addResidual, bit1 = hasBias
};

@group(0) @binding(0) var<uniform> params: MatVecParams;
@group(0) @binding(1) var<storage, read> wBits: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> wScales: array<u32>; // FP16 packed pairs (2x bandwidth & VRAM savings)
@group(0) @binding(3) var<storage, read> xPlanes: array<u32>;
@group(0) @binding(4) var<storage, read> xScales: array<f32>;
@group(0) @binding(5) var<storage, read> biasVec: array<f32>;
@group(0) @binding(6) var<storage, read_write> outVec: array<f32>;

var<workgroup> partialAcc: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  // 8 output rows per workgroup x 16 contiguous block lanes per row:
  // Adjacent warp lanes issue coalesced 128-bit vec4<u32> weight loads
  // while sharing xPlanes/xScales across all 8 rows in L1 cache.
  let rowInWg = lid.x >> 4u;
  let lane = lid.x & 15u;
  let r = wid.x * 8u + rowInWg;

  var acc: f32 = 0.0;
  if (r < params.rows) {
    let blocks = params.blocksPerRow;
    let rowBlockBase = r * blocks;

    if (params.numPlanes == 3u) {
      for (var b: u32 = lane; b < blocks; b = b + 16u) {
        let blockIdx = rowBlockBase + b;
        let w4 = wBits[blockIdx];
        let xOff = b * 5u;
        let diffSign = w4.x ^ xPlanes[xOff];

        let x0 = xPlanes[xOff + 1u];
        let x1 = xPlanes[xOff + 2u];
        let x2 = xPlanes[xOff + 3u];
        let x3 = xPlanes[xOff + 4u];

        // Plane 0 (weight x1)
        let wm0 = w4.y;
        var both = wm0 & x0;
        var p0 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
        both = wm0 & x1;
        p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
        both = wm0 & x2;
        p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
        both = wm0 & x3;
        p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

        // Plane 1 (weight x2)
        let wm1 = w4.z;
        both = wm1 & x0;
        var p1 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
        both = wm1 & x1;
        p1 = p1 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
        both = wm1 & x2;
        p1 = p1 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
        both = wm1 & x3;
        p1 = p1 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

        // Plane 2 (weight x4)
        let wm2 = w4.w;
        both = wm2 & x0;
        var p2 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
        both = wm2 & x1;
        p2 = p2 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
        both = wm2 & x2;
        p2 = p2 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
        both = wm2 & x3;
        p2 = p2 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

        let blockDot = p0 + (p1 << 1u) + (p2 << 2u);
        let wsPair = unpack2x16float(wScales[blockIdx >> 1u]);
        let wScale = select(wsPair.x, wsPair.y, (blockIdx & 1u) != 0u);
        acc = acc + f32(blockDot) * (wScale * xScales[b]);
      }
    } else {
      for (var b: u32 = lane; b < blocks; b = b + 16u) {
        let blockIdx = rowBlockBase + b;
        let w4 = wBits[blockIdx >> 1u];
        let hi = (blockIdx & 1u) != 0u;
        let wSign = select(w4.x, w4.z, hi);
        let wm0 = select(w4.y, w4.w, hi);
        let xOff = b * 5u;
        let diffSign = wSign ^ xPlanes[xOff];

        var both = wm0 & xPlanes[xOff + 1u];
        var p0 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
        both = wm0 & xPlanes[xOff + 2u];
        p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
        both = wm0 & xPlanes[xOff + 3u];
        p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
        both = wm0 & xPlanes[xOff + 4u];
        p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

        let wsPair = unpack2x16float(wScales[blockIdx >> 1u]);
        let wScale = select(wsPair.x, wsPair.y, (blockIdx & 1u) != 0u);
        acc = acc + f32(p0) * (wScale * xScales[b]);
      }
    }
  }

  // Uniform 16-lane workgroup reduction per row (no early return before barriers)
  partialAcc[lid.x] = acc;
  workgroupBarrier();
  if (lane < 8u) { partialAcc[lid.x] = partialAcc[lid.x] + partialAcc[lid.x + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { partialAcc[lid.x] = partialAcc[lid.x] + partialAcc[lid.x + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { partialAcc[lid.x] = partialAcc[lid.x] + partialAcc[lid.x + 2u]; }
  workgroupBarrier();

  if (lane == 0u && r < params.rows) {
    var total = partialAcc[lid.x] + partialAcc[lid.x + 1u];
    if ((params.flags & 2u) != 0u) {
      total = total + biasVec[r];
    }
    if ((params.flags & 1u) != 0u) {
      outVec[r] = outVec[r] + total;
    } else {
      outVec[r] = total;
    }
  }
}
`;

export const TERNARY_MATVEC_SUBGROUP_WGSL = /* wgsl */ `
enable subgroups;

struct MatVecParams {
  rows: u32,
  blocksPerRow: u32,
  numPlanes: u32,
  flags: u32, // bit0 = addResidual, bit1 = hasBias
};

@group(0) @binding(0) var<uniform> params: MatVecParams;
@group(0) @binding(1) var<storage, read> wBits: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> wScales: array<u32>; // FP16 packed pairs
@group(0) @binding(3) var<storage, read> xPlanes: array<u32>;
@group(0) @binding(4) var<storage, read> xScales: array<f32>;
@group(0) @binding(5) var<storage, read> biasVec: array<f32>;
@group(0) @binding(6) var<storage, read_write> outVec: array<f32>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let rowInWg = lid.x >> 4u;
  let lane = lid.x & 15u;
  let r = wid.x * 8u + rowInWg;

  var acc: f32 = 0.0;
  if (r < params.rows) {
    let blocks = params.blocksPerRow;
    let rowBlockBase = r * blocks;

    if (params.numPlanes == 3u) {
      for (var b: u32 = lane; b < blocks; b = b + 16u) {
        let blockIdx = rowBlockBase + b;
        let w4 = wBits[blockIdx];
        let xOff = b * 5u;
        let diffSign = w4.x ^ xPlanes[xOff];

        let x0 = xPlanes[xOff + 1u];
        let x1 = xPlanes[xOff + 2u];
        let x2 = xPlanes[xOff + 3u];
        let x3 = xPlanes[xOff + 4u];

        let wm0 = w4.y;
        var both = wm0 & x0;
        var p0 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
        both = wm0 & x1;
        p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
        both = wm0 & x2;
        p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
        both = wm0 & x3;
        p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

        let wm1 = w4.z;
        both = wm1 & x0;
        var p1 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
        both = wm1 & x1;
        p1 = p1 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
        both = wm1 & x2;
        p1 = p1 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
        both = wm1 & x3;
        p1 = p1 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

        let wm2 = w4.w;
        both = wm2 & x0;
        var p2 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
        both = wm2 & x1;
        p2 = p2 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
        both = wm2 & x2;
        p2 = p2 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
        both = wm2 & x3;
        p2 = p2 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

        let blockDot = p0 + (p1 << 1u) + (p2 << 2u);
        let wsPair = unpack2x16float(wScales[blockIdx >> 1u]);
        let wScale = select(wsPair.x, wsPair.y, (blockIdx & 1u) != 0u);
        acc = acc + f32(blockDot) * (wScale * xScales[b]);
      }
    } else {
      for (var b: u32 = lane; b < blocks; b = b + 16u) {
        let blockIdx = rowBlockBase + b;
        let w4 = wBits[blockIdx >> 1u];
        let hi = (blockIdx & 1u) != 0u;
        let wSign = select(w4.x, w4.z, hi);
        let wm0 = select(w4.y, w4.w, hi);
        let xOff = b * 5u;
        let diffSign = wSign ^ xPlanes[xOff];

        var both = wm0 & xPlanes[xOff + 1u];
        var p0 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
        both = wm0 & xPlanes[xOff + 2u];
        p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
        both = wm0 & xPlanes[xOff + 3u];
        p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
        both = wm0 & xPlanes[xOff + 4u];
        p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

        let wsPair = unpack2x16float(wScales[blockIdx >> 1u]);
        let wScale = select(wsPair.x, wsPair.y, (blockIdx & 1u) != 0u);
        acc = acc + f32(p0) * (wScale * xScales[b]);
      }
    }
  }

  // Zero-barrier 16-lane hardware subgroup butterfly reduction (requires minSubgroupSize >= 16)
  acc = acc + subgroupShuffleXor(acc, 8u);
  acc = acc + subgroupShuffleXor(acc, 4u);
  acc = acc + subgroupShuffleXor(acc, 2u);
  acc = acc + subgroupShuffleXor(acc, 1u);

  if (lane == 0u && r < params.rows) {
    var total = acc;
    if ((params.flags & 2u) != 0u) {
      total = total + biasVec[r];
    }
    if ((params.flags & 1u) != 0u) {
      outVec[r] = outVec[r] + total;
    } else {
      outVec[r] = total;
    }
  }
}
`;

const PER_HEAD_RMSNORM_WGSL = /* wgsl */ `
struct HeadNormParams {
  numHeads: u32,
  headDim: u32,
  eps: f32,
  withScale: u32,
};

@group(0) @binding(0) var<uniform> params: HeadNormParams;
@group(0) @binding(1) var<storage, read_write> vecBuf: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;

var<workgroup> partialSum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let h = wid.x;
  if (h >= params.numHeads) { return; }
  let tid = lid.x;
  let hd = params.headDim;
  let off = h * hd;

  var ss: f32 = 0.0;
  var d = tid;
  while (d < hd) {
    let v = vecBuf[off + d];
    ss = ss + v * v;
    d = d + 64u;
  }
  partialSum[tid] = ss;
  workgroupBarrier();

  var stride: u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      partialSum[tid] = partialSum[tid] + partialSum[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let invRms = inverseSqrt(partialSum[0] / f32(hd) + params.eps);
  d = tid;
  if (params.withScale != 0u) {
    while (d < hd) {
      vecBuf[off + d] = vecBuf[off + d] * invRms * weight[d];
      d = d + 64u;
    }
  } else {
    while (d < hd) {
      vecBuf[off + d] = vecBuf[off + d] * invRms;
      d = d + 64u;
    }
  }
}
`;

const RESIDUAL_NORM_ADD_WGSL = /* wgsl */ `
struct ResNormParams {
  n: u32,
  eps: f32,
  scalar: f32,
  hasNorm: u32,
};

@group(0) @binding(0) var<uniform> params: ResNormParams;
@group(0) @binding(1) var<storage, read> branchVec: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> xVec: array<f32>;

var<workgroup> partialSum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let n = params.n;
  var invRms: f32 = 1.0;

  if (params.hasNorm != 0u) {
    var ss: f32 = 0.0;
    var i = tid;
    while (i < n) {
      let v = branchVec[i];
      ss = ss + v * v;
      i = i + 64u;
    }
    partialSum[tid] = ss;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
      if (tid < stride) {
        partialSum[tid] = partialSum[tid] + partialSum[tid + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }
    invRms = inverseSqrt(partialSum[0] / f32(n) + params.eps);
  }

  var i = tid;
  while (i < n) {
    let b = select(branchVec[i], branchVec[i] * invRms * weight[i], params.hasNorm != 0u);
    xVec[i] = (xVec[i] + b) * params.scalar;
    i = i + 64u;
  }
}
`;

const PLE_COMBINE_WGSL = /* wgsl */ `
struct PleCombineParams {
  pleDim: u32,
  eps: f32,
  projScale: f32,
  combScale: f32,
};

@group(0) @binding(0) var<uniform> params: PleCombineParams;
@group(0) @binding(1) var<storage, read_write> pleProj: array<f32>;
@group(0) @binding(2) var<storage, read> pleTok: array<f32>;
@group(0) @binding(3) var<storage, read> normW: array<f32>;

var<workgroup> partialSum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let l = wid.x;
  let tid = lid.x;
  let dim = params.pleDim;
  let off = l * dim;

  var ss: f32 = 0.0;
  var i = tid;
  while (i < dim) {
    let pv = pleProj[off + i] * params.projScale;
    pleProj[off + i] = pv;
    ss = ss + pv * pv;
    i = i + 64u;
  }
  partialSum[tid] = ss;
  workgroupBarrier();

  var stride: u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      partialSum[tid] = partialSum[tid] + partialSum[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let invRms = inverseSqrt(partialSum[0] / f32(dim) + params.eps);
  i = tid;
  while (i < dim) {
    let normed = pleProj[off + i] * invRms * normW[i];
    pleProj[off + i] = (normed + pleTok[off + i]) * params.combScale;
    i = i + 64u;
  }
}
`;

const PLE_GATE_WGSL = /* wgsl */ `
struct PleGateParams {
  pleDim: u32,
  layerOffset: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> params: PleGateParams;
@group(0) @binding(1) var<storage, read_write> gateBuf: array<f32>;
@group(0) @binding(2) var<storage, read> pleAll: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.pleDim) { return; }
  let g = gateBuf[i];
  let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -15.0, 15.0);
  let gelu = 0.5 * g * (1.0 + tanh(inner));
  gateBuf[i] = gelu * pleAll[params.layerOffset + i];
}
`;

const ROPE_AND_KV_WRITE_WGSL = /* wgsl */ `
struct RopeStatic {
  numHeads: u32,
  numKvHeads: u32,
  headDim: u32,
  flags: u32, // bit0 = skipKvWrite (KV-shared layer)
};

struct StepParams {
  pos: u32,
  seqLen: u32,
  useSparsemax: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> cfg: RopeStatic;
@group(0) @binding(1) var<uniform> step: StepParams;
@group(0) @binding(2) var<storage, read> ropeCos: array<f32>;
@group(0) @binding(3) var<storage, read> ropeSin: array<f32>;
@group(0) @binding(4) var<storage, read_write> qBuf: array<f32>;
@group(0) @binding(5) var<storage, read_write> kBuf: array<f32>;
@group(0) @binding(6) var<storage, read> vBuf: array<f32>;
@group(0) @binding(7) var<storage, read_write> kCache: array<u32>;
@group(0) @binding(8) var<storage, read_write> vCache: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let headDim = cfg.headDim;
  let halfDim = headDim >> 1u;
  let totalQPairs = cfg.numHeads * halfDim;
  let totalKvPairs = cfg.numKvHeads * halfDim;

  if (idx < totalQPairs) {
    let h = idx / halfDim;
    let i = idx - h * halfDim;
    let c = ropeCos[step.pos * halfDim + i];
    let s = ropeSin[step.pos * halfDim + i];
    let off = h * headDim + i;
    let x0 = qBuf[off];
    let x1 = qBuf[off + halfDim];
    qBuf[off] = x0 * c - x1 * s;
    qBuf[off + halfDim] = x0 * s + x1 * c;
  }

  if ((cfg.flags & 1u) == 0u && idx < totalKvPairs) {
    let kh = idx / halfDim;
    let i = idx - kh * halfDim;
    let c = ropeCos[step.pos * halfDim + i];
    let s = ropeSin[step.pos * halfDim + i];
    let off = kh * headDim + i;
    let k0 = kBuf[off];
    let k1 = kBuf[off + halfDim];
    let rk0 = k0 * c - k1 * s;
    let rk1 = k0 * s + k1 * c;
    kBuf[off] = rk0;
    kBuf[off + halfDim] = rk1;

    // Core-WGSL FP16 paired KV packing: halves VRAM & doubles attention bandwidth with zero extensions
    let cachePairOff = step.pos * totalKvPairs + kh * halfDim + i;
    kCache[cachePairOff] = pack2x16float(vec2<f32>(rk0, rk1));
    vCache[cachePairOff] = pack2x16float(vec2<f32>(vBuf[off], vBuf[off + halfDim]));
  }
}
`;

const TSALLIS16_GQA_ATTN_WGSL = /* wgsl */ `
struct AttnStatic {
  numHeads: u32,
  numKvHeads: u32,
  headDim: u32,
  slidingWindow: u32,
  attnScale: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

struct StepParams {
  pos: u32,
  seqLen: u32,
  useSparsemax: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> cfg: AttnStatic;
@group(0) @binding(1) var<uniform> step: StepParams;
@group(0) @binding(2) var<storage, read> qBuf: array<f32>;
@group(0) @binding(3) var<storage, read> kCache: array<u32>;
@group(0) @binding(4) var<storage, read> vCache: array<u32>;
@group(0) @binding(5) var<storage, read_write> attnOut: array<f32>;

// 2-Pass Tiled Online Tsallis-256 FlashDecoding (only 512 bytes shared memory -> unlimited context length!)
var<workgroup> tileWeights: array<f32, 64>;
var<workgroup> reduceBuf: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let h = wid.x;
  let tid = lid.x;
  let seqLen = step.seqLen;
  let win = cfg.slidingWindow;
  let startPos = select(0u, seqLen - win, win > 0u && seqLen > win);
  let spanLen = seqLen - startPos;
  let headDim = cfg.headDim;
  let halfDim = headDim >> 1u;
  let halfKvDim = cfg.numKvHeads * halfDim;
  let kvGroup = max(1u, cfg.numHeads / cfg.numKvHeads);
  let kvHead = h / kvGroup;
  let qOff = h * headDim;
  let kvHeadPairOff = kvHead * halfDim;

  // Pass 1: Streaming max Q . K across full active window (0 scores[] shared-memory wall)
  var localMax: f32 = -1e30;
  var t = tid;
  while (t < spanLen) {
    let kPairOff = (startPos + t) * halfKvDim + kvHeadPairOff;
    var dot: f32 = 0.0;
    for (var i: u32 = 0u; i < halfDim; i = i + 1u) {
      let kp = unpack2x16float(kCache[kPairOff + i]);
      dot = dot + qBuf[qOff + i] * kp.x + qBuf[qOff + i + halfDim] * kp.y;
    }
    let sc = dot * cfg.attnScale;
    if (sc > localMax) { localMax = sc; }
    t = t + 64u;
  }
  reduceBuf[tid] = localMax;
  workgroupBarrier();

  var stride: u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      reduceBuf[tid] = max(reduceBuf[tid], reduceBuf[tid + stride]);
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let maxScore = reduceBuf[0];

  // Pass 2: 64-position Tiled Compact-Support Tsallis-256 Weight + Sparse FP16 V Aggregation
  // Register accumulators cover up to headDim = 512 (halfDim <= 256) with zero shared-memory spill
  let i0 = tid;
  let i1 = tid + 64u;
  let i2 = tid + 128u;
  let i3 = tid + 192u;
  var acc0_0: f32 = 0.0; var acc1_0: f32 = 0.0;
  var acc0_1: f32 = 0.0; var acc1_1: f32 = 0.0;
  var acc0_2: f32 = 0.0; var acc1_2: f32 = 0.0;
  var acc0_3: f32 = 0.0; var acc1_3: f32 = 0.0;
  var localSum: f32 = 0.0;

  var tileBase: u32 = 0u;
  while (tileBase < spanLen) {
    let posInSpan = tileBase + tid;
    var w: f32 = 0.0;
    if (posInSpan < spanLen) {
      let kPairOff = (startPos + posInSpan) * halfKvDim + kvHeadPairOff;
      var dot: f32 = 0.0;
      for (var i: u32 = 0u; i < halfDim; i = i + 1u) {
        let kp = unpack2x16float(kCache[kPairOff + i]);
        dot = dot + qBuf[qOff + i] * kp.x + qBuf[qOff + i + halfDim] * kp.y;
      }
      let d = dot * cfg.attnScale - maxScore;
      if (step.useSparsemax != 0u) {
        if (d > -16.0) {
          // Exact Tsallis-16: u = clamp(1 + d / 16, 0, 1), w = u^16 (matches qat_gemma4_uor_r4.py)
          var u = clamp(1.0 + d * 0.0625, 0.0, 1.0);
          u = u * u;
          u = u * u;
          u = u * u;
          u = u * u;
          w = u;
        }
      } else {
        w = exp(d);
      }
      localSum = localSum + w;
    }
    tileWeights[tid] = w;
    workgroupBarrier();

    let tileLen = min(64u, spanLen - tileBase);
    for (var s: u32 = 0u; s < tileLen; s = s + 1u) {
      let wt = tileWeights[s];
      if (wt > 0.0) {
        let vBase = (startPos + tileBase + s) * halfKvDim + kvHeadPairOff;
        if (i0 < halfDim) {
          let vp = unpack2x16float(vCache[vBase + i0]);
          acc0_0 = acc0_0 + wt * vp.x;
          acc1_0 = acc1_0 + wt * vp.y;
        }
        if (i1 < halfDim) {
          let vp = unpack2x16float(vCache[vBase + i1]);
          acc0_1 = acc0_1 + wt * vp.x;
          acc1_1 = acc1_1 + wt * vp.y;
        }
        if (i2 < halfDim) {
          let vp = unpack2x16float(vCache[vBase + i2]);
          acc0_2 = acc0_2 + wt * vp.x;
          acc1_2 = acc1_2 + wt * vp.y;
        }
        if (i3 < halfDim) {
          let vp = unpack2x16float(vCache[vBase + i3]);
          acc0_3 = acc0_3 + wt * vp.x;
          acc1_3 = acc1_3 + wt * vp.y;
        }
      }
    }
    workgroupBarrier();
    tileBase = tileBase + 64u;
  }

  reduceBuf[tid] = localSum;
  workgroupBarrier();
  stride = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      reduceBuf[tid] = reduceBuf[tid] + reduceBuf[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let sumW = reduceBuf[0];
  let invSum = select(0.0, 1.0 / sumW, sumW > 0.0);

  if (i0 < halfDim) {
    attnOut[qOff + i0] = acc0_0 * invSum;
    attnOut[qOff + i0 + halfDim] = acc1_0 * invSum;
  }
  if (i1 < halfDim) {
    attnOut[qOff + i1] = acc0_1 * invSum;
    attnOut[qOff + i1 + halfDim] = acc1_1 * invSum;
  }
  if (i2 < halfDim) {
    attnOut[qOff + i2] = acc0_2 * invSum;
    attnOut[qOff + i2 + halfDim] = acc1_2 * invSum;
  }
  if (i3 < halfDim) {
    attnOut[qOff + i3] = acc0_3 * invSum;
    attnOut[qOff + i3 + halfDim] = acc1_3 * invSum;
  }
}
`;

const SWIGLU_WGSL = /* wgsl */ `
struct SwiParams {
  n: u32,
  actType: u32, // 0 = SiLU (SwiGLU), 1 = gelu_pytorch_tanh (Gemma-4 GeGLU)
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> params: SwiParams;
@group(0) @binding(1) var<storage, read_write> gateBuf: array<f32>;
@group(0) @binding(2) var<storage, read> upBuf: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  let g = gateBuf[i];
  var act: f32 = 0.0;
  if (params.actType == 1u) {
    let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -15.0, 15.0);
    act = 0.5 * g * (1.0 + tanh(inner));
  } else {
    act = g / (1.0 + exp(-g));
  }
  gateBuf[i] = act * upBuf[i];
}
`;

export const SWIGLU_QUANTIZE_WGSL = /* wgsl */ `
struct SwiQuantParams {
  n: u32,
  actType: u32, // 0 = SiLU (SwiGLU), 1 = gelu_pytorch_tanh (Gemma-4 GeGLU)
  blocks: u32,
  pad0: u32,
};

@group(0) @binding(0) var<uniform> params: SwiQuantParams;
@group(0) @binding(1) var<storage, read> gateBuf: array<f32>;
@group(0) @binding(2) var<storage, read> upBuf: array<f32>;
@group(0) @binding(3) var<storage, read_write> xPlanes: array<u32>;
@group(0) @binding(4) var<storage, read_write> xScales: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.blocks) { return; }

  let colStart = b * 32u;
  let colEnd = min(colStart + 32u, params.n);
  var vals: array<f32, 32>;
  var maxAbs: f32 = 0.0;

  for (var c = colStart; c < colEnd; c = c + 1u) {
    let g = gateBuf[c];
    var act: f32 = 0.0;
    if (params.actType == 1u) {
      let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -15.0, 15.0);
      act = 0.5 * g * (1.0 + tanh(inner));
    } else {
      act = g / (1.0 + exp(-g));
    }
    let v = act * upBuf[c];
    vals[c - colStart] = v;
    let av = abs(v);
    if (av > maxAbs) { maxAbs = av; }
  }

  let scale = maxAbs / 15.0;
  xScales[b] = scale;

  var signBits: u32 = 0u;
  var m0: u32 = 0u;
  var m1: u32 = 0u;
  var m2: u32 = 0u;
  var m3: u32 = 0u;

  if (scale > 1e-12) {
    let invScale = 1.0 / scale;
    let count = colEnd - colStart;
    for (var k = 0u; k < count; k = k + 1u) {
      let v = vals[k];
      let q = u32(min(15.0, round(abs(v) * invScale)));
      if (q > 0u) {
        let bit = 1u << k;
        if (v < 0.0) { signBits = signBits | bit; }
        if ((q & 1u) != 0u) { m0 = m0 | bit; }
        if ((q & 2u) != 0u) { m1 = m1 | bit; }
        if ((q & 4u) != 0u) { m2 = m2 | bit; }
        if ((q & 8u) != 0u) { m3 = m3 | bit; }
      }
    }
  }

  let off = b * 5u;
  xPlanes[off] = signBits;
  xPlanes[off + 1u] = m0;
  xPlanes[off + 2u] = m1;
  xPlanes[off + 3u] = m2;
  xPlanes[off + 4u] = m3;
}
`;

const HOPF_MOE_ROUTER_WGSL = /* wgsl */ `
struct RouterParams {
  hiddenSize: u32,
  numExperts: u32,
  topK: u32,
  pad: u32,
};

struct HopfQuat {
  qa: f32,
  qb: f32,
  qc: f32,
  qd: f32,
};

@group(0) @binding(0) var<uniform> params: RouterParams;
@group(0) @binding(1) var<uniform> hopfQ: HopfQuat;
@group(0) @binding(2) var<storage, read> xb: array<f32>;
@group(0) @binding(3) var<storage, read> routerW: array<f32>;
@group(0) @binding(4) var<storage, read> hopfBias: array<f32>;
@group(0) @binding(5) var<storage, read_write> topKIdx: array<u32>;
@group(0) @binding(6) var<storage, read_write> topKWeights: array<f32>;

var<workgroup> expertScores: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let e = lid.x;
  let numExperts = min(params.numExperts, 64u);
  if (e < numExperts) {
    let h = params.hiddenSize;
    let base = e * h;
    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < h; i = i + 1u) {
      acc = acc + routerW[base + i] * xb[i];
    }
    let hb = e * 4u;
    acc = acc
      + hopfBias[hb] * hopfQ.qa
      + hopfBias[hb + 1u] * hopfQ.qb
      + hopfBias[hb + 2u] * hopfQ.qc
      + hopfBias[hb + 3u] * hopfQ.qd;
    expertScores[e] = acc;
  }
  workgroupBarrier();

  if (e == 0u) {
    let k = min(params.topK, min(numExperts, 8u));
    var chosenIdx: array<u32, 8>;
    var chosenVal: array<f32, 8>;

    for (var s: u32 = 0u; s < k; s = s + 1u) {
      var bestI: u32 = 0u;
      var bestV: f32 = -1e30;
      for (var cand: u32 = 0u; cand < numExperts; cand = cand + 1u) {
        var used = false;
        for (var p: u32 = 0u; p < s; p = p + 1u) {
          if (chosenIdx[p] == cand) { used = true; }
        }
        if (!used) {
          let sc = expertScores[cand];
          if (sc > bestV) {
            bestV = sc;
            bestI = cand;
          }
        }
      }
      chosenIdx[s] = bestI;
      chosenVal[s] = bestV;
    }

    // Softmax-free Tsallis-16 simplex weights over selected Top-K experts (0 exp()!)
    let maxV = chosenVal[0];
    var sumW: f32 = 0.0;
    var wArr: array<f32, 8>;
    for (var s: u32 = 0u; s < k; s = s + 1u) {
      let d = chosenVal[s] - maxV;
      var w: f32 = 0.0;
      if (d > -16.0) {
        var u = clamp(1.0 + d / 16.0, 0.0, 1.0);
        u = u * u;
        u = u * u;
        u = u * u;
        u = u * u;
        w = u;
      }
      wArr[s] = w;
      sumW = sumW + w;
    }
    let invSum = select(1.0 / f32(max(1u, k)), 1.0 / sumW, sumW > 1e-9);
    for (var s: u32 = 0u; s < k; s = s + 1u) {
      topKIdx[s] = chosenIdx[s];
      topKWeights[s] = select(1.0 / f32(max(1u, k)), wArr[s] * invSum, sumW > 1e-9);
    }
  }
}
`;

const MOE_TERNARY_MATVEC_WGSL = /* wgsl */ `
struct MoeMatVecParams {
  rows: u32,
  blocksPerRow: u32,
  numPlanes: u32,
  flags: u32, // bit0 = addWeightedResidual, bits 8..15 = active slot k in [0..7]
};

@group(0) @binding(0) var<uniform> params: MoeMatVecParams;
@group(0) @binding(1) var<storage, read> wBits: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> wScales: array<u32>; // FP16 packed pairs
@group(0) @binding(3) var<storage, read> xPlanes: array<u32>;
@group(0) @binding(4) var<storage, read> xScales: array<f32>;
@group(0) @binding(5) var<storage, read> topKIdx: array<u32>;
@group(0) @binding(6) var<storage, read> topKWeights: array<f32>;
@group(0) @binding(7) var<storage, read_write> outVec: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  if (r >= params.rows) { return; }

  let slot = (params.flags >> 8u) & 255u;
  let expertIdx = topKIdx[slot];
  let blocks = params.blocksPerRow;
  let rowBlockBase = (expertIdx * params.rows + r) * blocks;
  var acc: f32 = 0.0;

  if (params.numPlanes == 3u) {
    for (var b: u32 = 0u; b < blocks; b = b + 1u) {
      let blockIdx = rowBlockBase + b;
      let w4 = wBits[blockIdx];
      let xOff = b * 5u;
      let diffSign = w4.x ^ xPlanes[xOff];

      let x0 = xPlanes[xOff + 1u];
      let x1 = xPlanes[xOff + 2u];
      let x2 = xPlanes[xOff + 3u];
      let x3 = xPlanes[xOff + 4u];

      let wm0 = w4.y;
      var both = wm0 & x0;
      var p0 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
      both = wm0 & x1;
      p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
      both = wm0 & x2;
      p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
      both = wm0 & x3;
      p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

      let wm1 = w4.z;
      both = wm1 & x0;
      var p1 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
      both = wm1 & x1;
      p1 = p1 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
      both = wm1 & x2;
      p1 = p1 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
      both = wm1 & x3;
      p1 = p1 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

      let wm2 = w4.w;
      both = wm2 & x0;
      var p2 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
      both = wm2 & x1;
      p2 = p2 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
      both = wm2 & x2;
      p2 = p2 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
      both = wm2 & x3;
      p2 = p2 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

      let blockDot = p0 + (p1 << 1u) + (p2 << 2u);
      let wsPair = unpack2x16float(wScales[blockIdx >> 1u]);
      let wScale = select(wsPair.x, wsPair.y, (blockIdx & 1u) != 0u);
      acc = acc + f32(blockDot) * (wScale * xScales[b]);
    }
  } else {
    for (var b: u32 = 0u; b < blocks; b = b + 1u) {
      let blockIdx = rowBlockBase + b;
      let w4 = wBits[blockIdx >> 1u];
      let hi = (blockIdx & 1u) != 0u;
      let wSign = select(w4.x, w4.z, hi);
      let wm0 = select(w4.y, w4.w, hi);
      let xOff = b * 5u;
      let diffSign = wSign ^ xPlanes[xOff];

      var both = wm0 & xPlanes[xOff + 1u];
      var p0 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
      both = wm0 & xPlanes[xOff + 2u];
      p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
      both = wm0 & xPlanes[xOff + 3u];
      p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
      both = wm0 & xPlanes[xOff + 4u];
      p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

      let wsPair = unpack2x16float(wScales[blockIdx >> 1u]);
      let wScale = select(wsPair.x, wsPair.y, (blockIdx & 1u) != 0u);
      acc = acc + f32(p0) * (wScale * xScales[b]);
    }
  }

  if ((params.flags & 1u) != 0u) {
    outVec[r] = outVec[r] + acc * topKWeights[slot];
  } else {
    outVec[r] = acc;
  }
}
`;

// ---------------------------------------------------------------------------
// Batched K-Token Speculative Verification WGSL Shaders (Single-Weight-Load!)
// Loads every 1.58-bit weight block ONCE from VRAM across all B <= 8 tokens.
// ---------------------------------------------------------------------------

const RMSNORM_BATCH_WGSL = /* wgsl */ `
struct RmsParams {
  n: u32,
  eps: f32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> params: RmsParams;
@group(0) @binding(1) var<storage, read> xIn: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> outVec: array<f32>;

var<workgroup> partialSum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tok = wid.y;
  let tid = lid.x;
  let n = params.n;
  let base = tok * n;
  var ss: f32 = 0.0;
  var i = tid;
  while (i < n) {
    let v = xIn[base + i];
    ss = ss + v * v;
    i = i + 64u;
  }
  partialSum[tid] = ss;
  workgroupBarrier();

  var stride: u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      partialSum[tid] = partialSum[tid] + partialSum[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let invRms = inverseSqrt(partialSum[0] / f32(n) + params.eps);
  i = tid;
  while (i < n) {
    outVec[base + i] = xIn[base + i] * invRms * weight[i];
    i = i + 64u;
  }
}
`;

const QUANTIZE_ACT_Z256_BATCH_WGSL = /* wgsl */ `
struct QuantParams {
  cols: u32,
  blocks: u32,
  pad0: u32,
  pad1: u32,
};

struct BatchStepParams {
  startPos: u32,
  batchSize: u32,
  useSparsemax: u32,
  actScaleStride: u32,
};

@group(0) @binding(0) var<uniform> params: QuantParams;
@group(0) @binding(1) var<uniform> step: BatchStepParams;
@group(0) @binding(2) var<storage, read> xVec: array<f32>;
@group(0) @binding(3) var<storage, read_write> xPlanes: array<u32>;
@group(0) @binding(4) var<storage, read_write> xScales: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  let tok = gid.y;
  if (b >= params.blocks || tok >= step.batchSize) { return; }

  let colStart = b * 32u;
  let colEnd = min(colStart + 32u, params.cols);
  let xBase = tok * params.cols;

  var maxAbs: f32 = 0.0;
  for (var c = colStart; c < colEnd; c = c + 1u) {
    let av = abs(xVec[xBase + c]);
    if (av > maxAbs) { maxAbs = av; }
  }

  let scale = maxAbs / 15.0;
  let sIdx = tok * step.actScaleStride + b;
  xScales[sIdx] = scale;

  var signBits: u32 = 0u;
  var m0: u32 = 0u;
  var m1: u32 = 0u;
  var m2: u32 = 0u;
  var m3: u32 = 0u;

  if (scale > 1e-12) {
    let invScale = 1.0 / scale;
    for (var c = colStart; c < colEnd; c = c + 1u) {
      let v = xVec[xBase + c];
      let q = u32(min(15.0, round(abs(v) * invScale)));
      if (q > 0u) {
        let bit = 1u << (c - colStart);
        if (v < 0.0) { signBits = signBits | bit; }
        if ((q & 1u) != 0u) { m0 = m0 | bit; }
        if ((q & 2u) != 0u) { m1 = m1 | bit; }
        if ((q & 4u) != 0u) { m2 = m2 | bit; }
        if ((q & 8u) != 0u) { m3 = m3 | bit; }
      }
    }
  }

  let off = sIdx * 5u;
  xPlanes[off] = signBits;
  xPlanes[off + 1u] = m0;
  xPlanes[off + 2u] = m1;
  xPlanes[off + 3u] = m2;
  xPlanes[off + 4u] = m3;
}
`;

export const RMSNORM_QUANTIZE_BATCH_WGSL = /* wgsl */ `
struct RmsNormQuantParams {
  n: u32,
  eps: f32,
  blocks: u32,
  pad0: u32,
};

struct BatchStepParams {
  startPos: u32,
  batchSize: u32,
  useSparsemax: u32,
  actScaleStride: u32,
};

@group(0) @binding(0) var<uniform> params: RmsNormQuantParams;
@group(0) @binding(1) var<uniform> step: BatchStepParams;
@group(0) @binding(2) var<storage, read> xVec: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> xPlanes: array<u32>;
@group(0) @binding(5) var<storage, read_write> xScales: array<f32>;

var<workgroup> sharedSum: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tok = wid.y;
  let tid = lid.x;
  let inBounds = tok < step.batchSize;
  let xBase = tok * params.n;

  var ss: f32 = 0.0;
  if (inBounds) {
    for (var i = tid; i < params.n; i = i + 128u) {
      let v = xVec[xBase + i];
      ss = ss + v * v;
    }
  }
  sharedSum[tid] = ss;
  workgroupBarrier();

  if (tid < 64u) { sharedSum[tid] = sharedSum[tid] + sharedSum[tid + 64u]; }
  workgroupBarrier();
  if (tid < 32u) { sharedSum[tid] = sharedSum[tid] + sharedSum[tid + 32u]; }
  workgroupBarrier();
  if (tid < 16u) { sharedSum[tid] = sharedSum[tid] + sharedSum[tid + 16u]; }
  workgroupBarrier();
  if (tid < 8u) { sharedSum[tid] = sharedSum[tid] + sharedSum[tid + 8u]; }
  workgroupBarrier();
  if (tid < 4u) { sharedSum[tid] = sharedSum[tid] + sharedSum[tid + 4u]; }
  workgroupBarrier();
  if (tid < 2u) { sharedSum[tid] = sharedSum[tid] + sharedSum[tid + 2u]; }
  workgroupBarrier();

  if (tid == 0u) {
    let meanSq = (sharedSum[0] + sharedSum[1]) / f32(max(params.n, 1u));
    sharedSum[0] = inverseSqrt(meanSq + params.eps);
  }
  workgroupBarrier();

  if (inBounds) {
    let invRms = sharedSum[0];
    for (var b = tid; b < params.blocks; b = b + 128u) {
      let colStart = b * 32u;
      let colEnd = min(colStart + 32u, params.n);

      var maxAbs: f32 = 0.0;
      for (var c = colStart; c < colEnd; c = c + 1u) {
        let nv = xVec[xBase + c] * invRms * weight[c];
        let av = abs(nv);
        if (av > maxAbs) { maxAbs = av; }
      }

      let scale = maxAbs / 15.0;
      let sIdx = tok * step.actScaleStride + b;
      xScales[sIdx] = scale;

      var signBits: u32 = 0u;
      var m0: u32 = 0u;
      var m1: u32 = 0u;
      var m2: u32 = 0u;
      var m3: u32 = 0u;

      if (scale > 1e-12) {
        let invScale = 1.0 / scale;
        for (var c = colStart; c < colEnd; c = c + 1u) {
          let v = xVec[xBase + c] * invRms * weight[c];
          let q = u32(min(15.0, round(abs(v) * invScale)));
          if (q > 0u) {
            let bit = 1u << (c - colStart);
            if (v < 0.0) { signBits = signBits | bit; }
            if ((q & 1u) != 0u) { m0 = m0 | bit; }
            if ((q & 2u) != 0u) { m1 = m1 | bit; }
            if ((q & 4u) != 0u) { m2 = m2 | bit; }
            if ((q & 8u) != 0u) { m3 = m3 | bit; }
          }
        }
      }

      let off = sIdx * 5u;
      xPlanes[off] = signBits;
      xPlanes[off + 1u] = m0;
      xPlanes[off + 2u] = m1;
      xPlanes[off + 3u] = m2;
      xPlanes[off + 4u] = m3;
    }
  }
}
`;

export const SWIGLU_QUANTIZE_BATCH_WGSL = /* wgsl */ `
struct SwigluQuantParams {
  n: u32,
  actType: u32,
  blocks: u32,
  pad0: u32,
};

struct BatchStepParams {
  startPos: u32,
  batchSize: u32,
  useSparsemax: u32,
  actScaleStride: u32,
};

@group(0) @binding(0) var<uniform> params: SwigluQuantParams;
@group(0) @binding(1) var<uniform> step: BatchStepParams;
@group(0) @binding(2) var<storage, read> gateVec: array<f32>;
@group(0) @binding(3) var<storage, read> upVec: array<f32>;
@group(0) @binding(4) var<storage, read_write> xPlanes: array<u32>;
@group(0) @binding(5) var<storage, read_write> xScales: array<f32>;

fn evalGatedAct(g: f32, u: f32, actType: u32) -> f32 {
  if (actType == 1u) {
    let k = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -15.0, 15.0);
    return (0.5 * g * (1.0 + tanh(k))) * u;
  }
  return (g / (1.0 + exp(-g))) * u;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  let tok = gid.y;
  if (b >= params.blocks || tok >= step.batchSize) { return; }

  let colStart = b * 32u;
  let colEnd = min(colStart + 32u, params.n);
  let xBase = tok * params.n;

  var maxAbs: f32 = 0.0;
  for (var c = colStart; c < colEnd; c = c + 1u) {
    let v = evalGatedAct(gateVec[xBase + c], upVec[xBase + c], params.actType);
    let av = abs(v);
    if (av > maxAbs) { maxAbs = av; }
  }

  let scale = maxAbs / 15.0;
  let sIdx = tok * step.actScaleStride + b;
  xScales[sIdx] = scale;

  var signBits: u32 = 0u;
  var m0: u32 = 0u;
  var m1: u32 = 0u;
  var m2: u32 = 0u;
  var m3: u32 = 0u;

  if (scale > 1e-12) {
    let invScale = 1.0 / scale;
    for (var c = colStart; c < colEnd; c = c + 1u) {
      let v = evalGatedAct(gateVec[xBase + c], upVec[xBase + c], params.actType);
      let q = u32(min(15.0, round(abs(v) * invScale)));
      if (q > 0u) {
        let bit = 1u << (c - colStart);
        if (v < 0.0) { signBits = signBits | bit; }
        if ((q & 1u) != 0u) { m0 = m0 | bit; }
        if ((q & 2u) != 0u) { m1 = m1 | bit; }
        if ((q & 4u) != 0u) { m2 = m2 | bit; }
        if ((q & 8u) != 0u) { m3 = m3 | bit; }
      }
    }
  }

  let off = sIdx * 5u;
  xPlanes[off] = signBits;
  xPlanes[off + 1u] = m0;
  xPlanes[off + 2u] = m1;
  xPlanes[off + 3u] = m2;
  xPlanes[off + 4u] = m3;
}
`;

export const TERNARY_MATVEC_BATCH_WGSL = /* wgsl */ `
struct MatVecParams {
  rows: u32,
  blocksPerRow: u32,
  numPlanes: u32,
  flags: u32, // bit0 = addResidual, bit1 = hasBias
};

struct BatchStepParams {
  startPos: u32,
  batchSize: u32,
  useSparsemax: u32,
  actScaleStride: u32,
};

@group(0) @binding(0) var<uniform> params: MatVecParams;
@group(0) @binding(1) var<storage, read> wBits: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> wScales: array<u32>; // FP16 packed pairs
@group(0) @binding(3) var<storage, read> xPlanes: array<u32>;
@group(0) @binding(4) var<storage, read> xScales: array<f32>;
@group(0) @binding(5) var<storage, read> biasVec: array<f32>;
@group(0) @binding(6) var<storage, read_write> outVec: array<f32>;
@group(0) @binding(7) var<uniform> step: BatchStepParams;

// Shared staging tile for 8 tokens x 16 blocks (5 u32 planes + 1 scale per block) + 4-way vec4 reduction
var<workgroup> xTilePlanes: array<u32, 640>;
var<workgroup> xTileScales: array<f32, 128>;
var<workgroup> partialAcc4: array<vec4<f32>, 128>;

fn dot3Tile(
  wSign: u32,
  wm0: u32,
  wm1: u32,
  wm2: u32,
  wScale: f32,
  tileSlot: u32
) -> f32 {
  let xOff = tileSlot * 5u;
  let diffSign = wSign ^ xTilePlanes[xOff];

  let x0 = xTilePlanes[xOff + 1u];
  let x1 = xTilePlanes[xOff + 2u];
  let x2 = xTilePlanes[xOff + 3u];
  let x3 = xTilePlanes[xOff + 4u];

  var both = wm0 & x0;
  var p0 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
  both = wm0 & x1;
  p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
  both = wm0 & x2;
  p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
  both = wm0 & x3;
  p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

  both = wm1 & x0;
  var p1 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
  both = wm1 & x1;
  p1 = p1 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
  both = wm1 & x2;
  p1 = p1 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
  both = wm1 & x3;
  p1 = p1 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

  both = wm2 & x0;
  var p2 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
  both = wm2 & x1;
  p2 = p2 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
  both = wm2 & x2;
  p2 = p2 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
  both = wm2 & x3;
  p2 = p2 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

  let blockDot = p0 + (p1 << 1u) + (p2 << 2u);
  return f32(blockDot) * (wScale * xTileScales[tileSlot]);
}

fn dot1Tile(
  wSign: u32,
  wm0: u32,
  wScale: f32,
  tileSlot: u32
) -> f32 {
  let xOff = tileSlot * 5u;
  let diffSign = wSign ^ xTilePlanes[xOff];

  var both = wm0 & xTilePlanes[xOff + 1u];
  var p0 = i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u);
  both = wm0 & xTilePlanes[xOff + 2u];
  p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
  both = wm0 & xTilePlanes[xOff + 3u];
  p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
  both = wm0 & xTilePlanes[xOff + 4u];
  p0 = p0 + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

  return f32(p0) * (wScale * xTileScales[tileSlot]);
}

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  // 8 rows x 16 coalesced lanes per workgroup, up to 8 tokens per wid.y tile
  let rowInWg = lid.x >> 4u;
  let lane = lid.x & 15u;
  let r = wid.x * 8u + rowInWg;

  let totalB = min(step.batchSize, 64u);
  let kBase = wid.y * 8u;
  let localB = select(0u, min(8u, totalB - kBase), kBase < totalB);
  let scaleStride = step.actScaleStride;

  var a0: f32 = 0.0;
  var a1: f32 = 0.0;
  var a2: f32 = 0.0;
  var a3: f32 = 0.0;
  var a4: f32 = 0.0;
  var a5: f32 = 0.0;
  var a6: f32 = 0.0;
  var a7: f32 = 0.0;

  let blocks = params.blocksPerRow;
  let rowBlockBase = r * blocks;
  let tileTok = lid.x >> 4u;
  let tileLane = lid.x & 15u;

  for (var bBase: u32 = 0u; bBase < blocks; bBase = bBase + 16u) {
    let tBlk = bBase + tileLane;
    if (tileTok < localB && tBlk < blocks) {
      let sIdx = (kBase + tileTok) * scaleStride + tBlk;
      xTileScales[lid.x] = xScales[sIdx];
      let srcOff = sIdx * 5u;
      let dstOff = lid.x * 5u;
      xTilePlanes[dstOff] = xPlanes[srcOff];
      xTilePlanes[dstOff + 1u] = xPlanes[srcOff + 1u];
      xTilePlanes[dstOff + 2u] = xPlanes[srcOff + 2u];
      xTilePlanes[dstOff + 3u] = xPlanes[srcOff + 3u];
      xTilePlanes[dstOff + 4u] = xPlanes[srcOff + 4u];
    }
    workgroupBarrier();

    let b = bBase + lane;
    if (r < params.rows && b < blocks && localB > 0u) {
      let wsIdx = rowBlockBase + b;
      let wsPair = unpack2x16float(wScales[wsIdx >> 1u]);
      let wScale = select(wsPair.x, wsPair.y, (wsIdx & 1u) != 0u);

      if (params.numPlanes == 3u) {
        let w4 = wBits[wsIdx];
        let wSign = w4.x;
        let wm0 = w4.y;
        let wm1 = w4.z;
        let wm2 = w4.w;

        if (localB > 0u) { a0 = a0 + dot3Tile(wSign, wm0, wm1, wm2, wScale, lane); }
        if (localB > 1u) { a1 = a1 + dot3Tile(wSign, wm0, wm1, wm2, wScale, 16u + lane); }
        if (localB > 2u) { a2 = a2 + dot3Tile(wSign, wm0, wm1, wm2, wScale, 32u + lane); }
        if (localB > 3u) { a3 = a3 + dot3Tile(wSign, wm0, wm1, wm2, wScale, 48u + lane); }
        if (localB > 4u) { a4 = a4 + dot3Tile(wSign, wm0, wm1, wm2, wScale, 64u + lane); }
        if (localB > 5u) { a5 = a5 + dot3Tile(wSign, wm0, wm1, wm2, wScale, 80u + lane); }
        if (localB > 6u) { a6 = a6 + dot3Tile(wSign, wm0, wm1, wm2, wScale, 96u + lane); }
        if (localB > 7u) { a7 = a7 + dot3Tile(wSign, wm0, wm1, wm2, wScale, 112u + lane); }
      } else {
        let w4 = wBits[wsIdx >> 1u];
        let odd = (wsIdx & 1u) != 0u;
        let wSign = select(w4.x, w4.z, odd);
        let wm0 = select(w4.y, w4.w, odd);

        if (localB > 0u) { a0 = a0 + dot1Tile(wSign, wm0, wScale, lane); }
        if (localB > 1u) { a1 = a1 + dot1Tile(wSign, wm0, wScale, 16u + lane); }
        if (localB > 2u) { a2 = a2 + dot1Tile(wSign, wm0, wScale, 32u + lane); }
        if (localB > 3u) { a3 = a3 + dot1Tile(wSign, wm0, wScale, 48u + lane); }
        if (localB > 4u) { a4 = a4 + dot1Tile(wSign, wm0, wScale, 64u + lane); }
        if (localB > 5u) { a5 = a5 + dot1Tile(wSign, wm0, wScale, 80u + lane); }
        if (localB > 6u) { a6 = a6 + dot1Tile(wSign, wm0, wScale, 96u + lane); }
        if (localB > 7u) { a7 = a7 + dot1Tile(wSign, wm0, wScale, 112u + lane); }
      }
    }
    workgroupBarrier();
  }

  let hasBias = (params.flags & 2u) != 0u;
  let addRes = (params.flags & 1u) != 0u;

  // 2-pass vec4<f32> reduction (8 total barriers vs 40 for 8 scalar passes)
  if (localB > 0u) {
    partialAcc4[lid.x] = vec4<f32>(a0, a1, a2, a3);
    workgroupBarrier();
    if (lane < 8u) { partialAcc4[lid.x] = partialAcc4[lid.x] + partialAcc4[lid.x + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { partialAcc4[lid.x] = partialAcc4[lid.x] + partialAcc4[lid.x + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { partialAcc4[lid.x] = partialAcc4[lid.x] + partialAcc4[lid.x + 2u]; }
    workgroupBarrier();

    if (lane == 0u && r < params.rows) {
      let v4 = partialAcc4[lid.x] + partialAcc4[lid.x + 1u];
      let bias = select(0.0, biasVec[r], hasBias);
      let v0 = v4.x + bias;
      let o0 = kBase * params.rows + r;
      outVec[o0] = select(v0, outVec[o0] + v0, addRes);
      if (localB > 1u) {
        let v1 = v4.y + bias;
        let o1 = (kBase + 1u) * params.rows + r;
        outVec[o1] = select(v1, outVec[o1] + v1, addRes);
      }
      if (localB > 2u) {
        let v2 = v4.z + bias;
        let o2 = (kBase + 2u) * params.rows + r;
        outVec[o2] = select(v2, outVec[o2] + v2, addRes);
      }
      if (localB > 3u) {
        let v3 = v4.w + bias;
        let o3 = (kBase + 3u) * params.rows + r;
        outVec[o3] = select(v3, outVec[o3] + v3, addRes);
      }
    }
    workgroupBarrier();
  }

  if (localB > 4u) {
    partialAcc4[lid.x] = vec4<f32>(a4, a5, a6, a7);
    workgroupBarrier();
    if (lane < 8u) { partialAcc4[lid.x] = partialAcc4[lid.x] + partialAcc4[lid.x + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { partialAcc4[lid.x] = partialAcc4[lid.x] + partialAcc4[lid.x + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { partialAcc4[lid.x] = partialAcc4[lid.x] + partialAcc4[lid.x + 2u]; }
    workgroupBarrier();

    if (lane == 0u && r < params.rows) {
      let v4 = partialAcc4[lid.x] + partialAcc4[lid.x + 1u];
      let bias = select(0.0, biasVec[r], hasBias);
      let v4_0 = v4.x + bias;
      let o4 = (kBase + 4u) * params.rows + r;
      outVec[o4] = select(v4_0, outVec[o4] + v4_0, addRes);
      if (localB > 5u) {
        let v4_1 = v4.y + bias;
        let o5 = (kBase + 5u) * params.rows + r;
        outVec[o5] = select(v4_1, outVec[o5] + v4_1, addRes);
      }
      if (localB > 6u) {
        let v4_2 = v4.z + bias;
        let o6 = (kBase + 6u) * params.rows + r;
        outVec[o6] = select(v4_2, outVec[o6] + v4_2, addRes);
      }
      if (localB > 7u) {
        let v4_3 = v4.w + bias;
        let o7 = (kBase + 7u) * params.rows + r;
        outVec[o7] = select(v4_3, outVec[o7] + v4_3, addRes);
      }
    }
    workgroupBarrier();
  }
}
`;

const PER_HEAD_RMSNORM_BATCH_WGSL = /* wgsl */ `
struct HeadNormParams {
  numHeads: u32,
  headDim: u32,
  eps: f32,
  withScale: u32,
};

@group(0) @binding(0) var<uniform> params: HeadNormParams;
@group(0) @binding(1) var<storage, read_write> vecBuf: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;

var<workgroup> partialSum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let h = wid.x;
  let tok = wid.y;
  if (h >= params.numHeads) { return; }
  let tid = lid.x;
  let hd = params.headDim;
  let off = (tok * params.numHeads + h) * hd;

  var ss: f32 = 0.0;
  var d = tid;
  while (d < hd) {
    let v = vecBuf[off + d];
    ss = ss + v * v;
    d = d + 64u;
  }
  partialSum[tid] = ss;
  workgroupBarrier();

  var stride: u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      partialSum[tid] = partialSum[tid] + partialSum[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let invRms = inverseSqrt(partialSum[0] / f32(hd) + params.eps);
  d = tid;
  if (params.withScale != 0u) {
    while (d < hd) {
      vecBuf[off + d] = vecBuf[off + d] * invRms * weight[d];
      d = d + 64u;
    }
  } else {
    while (d < hd) {
      vecBuf[off + d] = vecBuf[off + d] * invRms;
      d = d + 64u;
    }
  }
}
`;

const RESIDUAL_NORM_ADD_BATCH_WGSL = /* wgsl */ `
struct ResNormParams {
  n: u32,
  eps: f32,
  scalar: f32,
  hasNorm: u32,
};

@group(0) @binding(0) var<uniform> params: ResNormParams;
@group(0) @binding(1) var<storage, read> branchVec: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> xVec: array<f32>;

var<workgroup> partialSum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tok = wid.y;
  let tid = lid.x;
  let n = params.n;
  let base = tok * n;
  var invRms: f32 = 1.0;

  if (params.hasNorm != 0u) {
    var ss: f32 = 0.0;
    var i = tid;
    while (i < n) {
      let v = branchVec[base + i];
      ss = ss + v * v;
      i = i + 64u;
    }
    partialSum[tid] = ss;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
      if (tid < stride) {
        partialSum[tid] = partialSum[tid] + partialSum[tid + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }
    invRms = inverseSqrt(partialSum[0] / f32(n) + params.eps);
  }

  var i = tid;
  while (i < n) {
    let b = select(branchVec[base + i], branchVec[base + i] * invRms * weight[i], params.hasNorm != 0u);
    xVec[base + i] = (xVec[base + i] + b) * params.scalar;
    i = i + 64u;
  }
}
`;

const PLE_COMBINE_BATCH_WGSL = /* wgsl */ `
struct PleCombineBatchParams {
  pleDim: u32,
  numLayers: u32,
  eps: f32,
  projScale: f32,
  combScale: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> params: PleCombineBatchParams;
@group(0) @binding(1) var<storage, read_write> pleProj: array<f32>;
@group(0) @binding(2) var<storage, read> pleTok: array<f32>;
@group(0) @binding(3) var<storage, read> normW: array<f32>;

var<workgroup> partialSum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let l = wid.x;
  let tok = wid.y;
  let tid = lid.x;
  let dim = params.pleDim;
  let off = (tok * params.numLayers + l) * dim;

  var ss: f32 = 0.0;
  var i = tid;
  while (i < dim) {
    let pv = pleProj[off + i] * params.projScale;
    pleProj[off + i] = pv;
    ss = ss + pv * pv;
    i = i + 64u;
  }
  partialSum[tid] = ss;
  workgroupBarrier();

  var stride: u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      partialSum[tid] = partialSum[tid] + partialSum[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let invRms = inverseSqrt(partialSum[0] / f32(dim) + params.eps);
  i = tid;
  while (i < dim) {
    let normed = pleProj[off + i] * invRms * normW[i];
    pleProj[off + i] = (normed + pleTok[off + i]) * params.combScale;
    i = i + 64u;
  }
}
`;

const PLE_GATE_BATCH_WGSL = /* wgsl */ `
struct PleGateBatchParams {
  pleDim: u32,
  layerIdx: u32,
  numLayers: u32,
  pad0: u32,
};

@group(0) @binding(0) var<uniform> params: PleGateBatchParams;
@group(0) @binding(1) var<storage, read_write> gateBuf: array<f32>;
@group(0) @binding(2) var<storage, read> pleAll: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let tok = gid.y;
  if (i >= params.pleDim) { return; }
  let gIdx = tok * params.pleDim + i;
  let pIdx = (tok * params.numLayers + params.layerIdx) * params.pleDim + i;
  let g = gateBuf[gIdx];
  let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -15.0, 15.0);
  let gelu = 0.5 * g * (1.0 + tanh(inner));
  gateBuf[gIdx] = gelu * pleAll[pIdx];
}
`;

const ROPE_AND_KV_WRITE_BATCH_WGSL = /* wgsl */ `
struct RopeStatic {
  numHeads: u32,
  numKvHeads: u32,
  headDim: u32,
  flags: u32,
};

struct BatchStepParams {
  startPos: u32,
  batchSize: u32,
  useSparsemax: u32,
  actScaleStride: u32,
};

@group(0) @binding(0) var<uniform> cfg: RopeStatic;
@group(0) @binding(1) var<uniform> step: BatchStepParams;
@group(0) @binding(2) var<storage, read> ropeCos: array<f32>;
@group(0) @binding(3) var<storage, read> ropeSin: array<f32>;
@group(0) @binding(4) var<storage, read_write> qBuf: array<f32>;
@group(0) @binding(5) var<storage, read_write> kBuf: array<f32>;
@group(0) @binding(6) var<storage, read> vBuf: array<f32>;
@group(0) @binding(7) var<storage, read_write> kCache: array<u32>;
@group(0) @binding(8) var<storage, read_write> vCache: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let tok = gid.y;
  if (tok >= step.batchSize) { return; }
  let pos = step.startPos + tok;
  let headDim = cfg.headDim;
  let halfDim = headDim >> 1u;
  let totalQPairs = cfg.numHeads * halfDim;
  let totalKvPairs = cfg.numKvHeads * halfDim;
  let qDim = cfg.numHeads * headDim;
  let kvDim = cfg.numKvHeads * headDim;

  if (idx < totalQPairs) {
    let h = idx / halfDim;
    let i = idx - h * halfDim;
    let c = ropeCos[pos * halfDim + i];
    let s = ropeSin[pos * halfDim + i];
    let off = tok * qDim + h * headDim + i;
    let x0 = qBuf[off];
    let x1 = qBuf[off + halfDim];
    qBuf[off] = x0 * c - x1 * s;
    qBuf[off + halfDim] = x0 * s + x1 * c;
  }

  if ((cfg.flags & 1u) == 0u && idx < totalKvPairs) {
    let kh = idx / halfDim;
    let i = idx - kh * halfDim;
    let c = ropeCos[pos * halfDim + i];
    let s = ropeSin[pos * halfDim + i];
    let localOff = kh * headDim + i;
    let off = tok * kvDim + localOff;
    let k0 = kBuf[off];
    let k1 = kBuf[off + halfDim];
    let rk0 = k0 * c - k1 * s;
    let rk1 = k0 * s + k1 * c;
    kBuf[off] = rk0;
    kBuf[off + halfDim] = rk1;

    let cachePairOff = pos * totalKvPairs + kh * halfDim + i;
    kCache[cachePairOff] = pack2x16float(vec2<f32>(rk0, rk1));
    vCache[cachePairOff] = pack2x16float(vec2<f32>(vBuf[off], vBuf[off + halfDim]));
  }
}
`;

const TSALLIS16_GQA_ATTN_BATCH_WGSL = /* wgsl */ `
struct AttnStatic {
  numHeads: u32,
  numKvHeads: u32,
  headDim: u32,
  slidingWindow: u32,
  attnScale: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

struct BatchStepParams {
  startPos: u32,
  batchSize: u32,
  useSparsemax: u32,
  actScaleStride: u32,
};

@group(0) @binding(0) var<uniform> cfg: AttnStatic;
@group(0) @binding(1) var<uniform> step: BatchStepParams;
@group(0) @binding(2) var<storage, read> qBuf: array<f32>;
@group(0) @binding(3) var<storage, read> kCache: array<u32>;
@group(0) @binding(4) var<storage, read> vCache: array<u32>;
@group(0) @binding(5) var<storage, read_write> attnOut: array<f32>;

var<workgroup> tileWeights: array<f32, 64>;
var<workgroup> reduceBuf: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let h = wid.x;
  let tok = wid.y;
  let tid = lid.x;
  let seqLen = step.startPos + tok + 1u;
  let win = cfg.slidingWindow;
  let startPos = select(0u, seqLen - win, win > 0u && seqLen > win);
  let spanLen = seqLen - startPos;
  let headDim = cfg.headDim;
  let halfDim = headDim >> 1u;
  let qDim = cfg.numHeads * headDim;
  let halfKvDim = cfg.numKvHeads * halfDim;
  let kvGroup = max(1u, cfg.numHeads / cfg.numKvHeads);
  let kvHead = h / kvGroup;
  let qOff = tok * qDim + h * headDim;
  let kvHeadPairOff = kvHead * halfDim;

  // Pass 1: Streaming max Q . K across full causal span (no 3072 workgroup memory cap!)
  var localMax: f32 = -1e30;
  var t = tid;
  while (t < spanLen) {
    let kPairOff = (startPos + t) * halfKvDim + kvHeadPairOff;
    var dot: f32 = 0.0;
    for (var i: u32 = 0u; i < halfDim; i = i + 1u) {
      let kp = unpack2x16float(kCache[kPairOff + i]);
      dot = dot + qBuf[qOff + i] * kp.x + qBuf[qOff + i + halfDim] * kp.y;
    }
    let sc = dot * cfg.attnScale;
    if (sc > localMax) { localMax = sc; }
    t = t + 64u;
  }
  reduceBuf[tid] = localMax;
  workgroupBarrier();

  var stride: u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      reduceBuf[tid] = max(reduceBuf[tid], reduceBuf[tid + stride]);
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let maxScore = reduceBuf[0];

  // Pass 2: 64-position Tiled Tsallis-256 Weight + Sparse FP16 V Aggregation
  let i0 = tid;
  let i1 = tid + 64u;
  let i2 = tid + 128u;
  let i3 = tid + 192u;
  var acc0_0: f32 = 0.0; var acc1_0: f32 = 0.0;
  var acc0_1: f32 = 0.0; var acc1_1: f32 = 0.0;
  var acc0_2: f32 = 0.0; var acc1_2: f32 = 0.0;
  var acc0_3: f32 = 0.0; var acc1_3: f32 = 0.0;
  var localSum: f32 = 0.0;

  var tileBase: u32 = 0u;
  while (tileBase < spanLen) {
    let posInSpan = tileBase + tid;
    var w: f32 = 0.0;
    if (posInSpan < spanLen) {
      let kPairOff = (startPos + posInSpan) * halfKvDim + kvHeadPairOff;
      var dot: f32 = 0.0;
      for (var i: u32 = 0u; i < halfDim; i = i + 1u) {
        let kp = unpack2x16float(kCache[kPairOff + i]);
        dot = dot + qBuf[qOff + i] * kp.x + qBuf[qOff + i + halfDim] * kp.y;
      }
      let d = dot * cfg.attnScale - maxScore;
      if (step.useSparsemax != 0u) {
        if (d > -16.0) {
          // Exact Tsallis-16: u = clamp(1 + d / 16, 0, 1), w = u^16 (matches qat_gemma4_uor_r4.py)
          var u = clamp(1.0 + d * 0.0625, 0.0, 1.0);
          u = u * u;
          u = u * u;
          u = u * u;
          u = u * u;
          w = u;
        }
      } else {
        w = exp(d);
      }
      localSum = localSum + w;
    }
    tileWeights[tid] = w;
    workgroupBarrier();

    let tileLen = min(64u, spanLen - tileBase);
    for (var s: u32 = 0u; s < tileLen; s = s + 1u) {
      let wt = tileWeights[s];
      if (wt > 0.0) {
        let vBase = (startPos + tileBase + s) * halfKvDim + kvHeadPairOff;
        if (i0 < halfDim) {
          let vp = unpack2x16float(vCache[vBase + i0]);
          acc0_0 = acc0_0 + wt * vp.x;
          acc1_0 = acc1_0 + wt * vp.y;
        }
        if (i1 < halfDim) {
          let vp = unpack2x16float(vCache[vBase + i1]);
          acc0_1 = acc0_1 + wt * vp.x;
          acc1_1 = acc1_1 + wt * vp.y;
        }
        if (i2 < halfDim) {
          let vp = unpack2x16float(vCache[vBase + i2]);
          acc0_2 = acc0_2 + wt * vp.x;
          acc1_2 = acc1_2 + wt * vp.y;
        }
        if (i3 < halfDim) {
          let vp = unpack2x16float(vCache[vBase + i3]);
          acc0_3 = acc0_3 + wt * vp.x;
          acc1_3 = acc1_3 + wt * vp.y;
        }
      }
    }
    workgroupBarrier();
    tileBase = tileBase + 64u;
  }

  reduceBuf[tid] = localSum;
  workgroupBarrier();
  stride = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      reduceBuf[tid] = reduceBuf[tid] + reduceBuf[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let sumW = reduceBuf[0];
  let invSum = select(0.0, 1.0 / sumW, sumW > 0.0);

  if (i0 < halfDim) {
    attnOut[qOff + i0] = acc0_0 * invSum;
    attnOut[qOff + i0 + halfDim] = acc1_0 * invSum;
  }
  if (i1 < halfDim) {
    attnOut[qOff + i1] = acc0_1 * invSum;
    attnOut[qOff + i1 + halfDim] = acc1_1 * invSum;
  }
  if (i2 < halfDim) {
    attnOut[qOff + i2] = acc0_2 * invSum;
    attnOut[qOff + i2 + halfDim] = acc1_2 * invSum;
  }
  if (i3 < halfDim) {
    attnOut[qOff + i3] = acc0_3 * invSum;
    attnOut[qOff + i3 + halfDim] = acc1_3 * invSum;
  }
}
`;

// 2-Stage GPU Top-64 Reduction (shrinks Gemma-4 262k logits readback from 1.05 MB -> 512 bytes!)
const TOPK_STAGE1_WGSL = /* wgsl */ `
struct TopKParams {
  vocabSize: u32,
  softcap: f32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> params: TopKParams;
@group(0) @binding(1) var<storage, read> logitsIn: array<f32>;
@group(0) @binding(2) var<storage, read_write> stage1Ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> stage1Vals: array<f32>;

var<workgroup> shIds: array<u32, 128>;
var<workgroup> shVals: array<f32, 128>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let chunk = wid.x;
  let tok = wid.y;
  let tid = lid.x;
  let vocab = params.vocabSize;
  let rowBase = tok * vocab;
  let cap = params.softcap;

  var v0: f32 = -1e30;
  var i0: u32 = 0u;
  var v1: f32 = -1e30;
  var i1: u32 = 0u;

  var idx = chunk * 64u + tid;
  while (idx < vocab) {
    var val = logitsIn[rowBase + idx];
    if (cap > 0.0) {
      val = cap * tanh(val / cap);
    }
    if (val > v0) {
      v1 = v0;
      i1 = i0;
      v0 = val;
      i0 = idx;
    } else if (val > v1) {
      v1 = val;
      i1 = idx;
    }
    idx = idx + 4096u;
  }

  shIds[tid * 2u] = i0;
  shVals[tid * 2u] = v0;
  shIds[tid * 2u + 1u] = i1;
  shVals[tid * 2u + 1u] = v1;
  workgroupBarrier();

  if (tid == 0u) {
    let outBase = (tok * 64u + chunk) * 16u;
    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
      var bestV: f32 = -1e30;
      var bestPos: u32 = 0u;
      for (var j: u32 = 0u; j < 128u; j = j + 1u) {
        let cv = shVals[j];
        if (cv > bestV) {
          bestV = cv;
          bestPos = j;
        }
      }
      stage1Ids[outBase + k] = shIds[bestPos];
      stage1Vals[outBase + k] = bestV;
      shVals[bestPos] = -1e30;
    }
  }
}
`;

const TOPK_STAGE2_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> stage1Ids: array<u32>;
@group(0) @binding(1) var<storage, read> stage1Vals: array<f32>;
@group(0) @binding(2) var<storage, read_write> outPacked: array<u32>;

var<workgroup> shIds: array<u32, 1024>;
var<workgroup> shVals: array<f32, 1024>;
var<workgroup> redVal: array<f32, 64>;
var<workgroup> redPos: array<u32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tok = wid.y;
  let tid = lid.x;
  let inBase = tok * 1024u;

  var i = tid;
  while (i < 1024u) {
    shIds[i] = stage1Ids[inBase + i];
    shVals[i] = stage1Vals[inBase + i];
    i = i + 64u;
  }
  workgroupBarrier();

  let outBase = tok * 128u;
  for (var k: u32 = 0u; k < 64u; k = k + 1u) {
    var localMax: f32 = -1e30;
    var localPos: u32 = 0u;
    var j = tid;
    while (j < 1024u) {
      let v = shVals[j];
      if (v > localMax) {
        localMax = v;
        localPos = j;
      }
      j = j + 64u;
    }
    redVal[tid] = localMax;
    redPos[tid] = localPos;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
      if (tid < stride) {
        if (redVal[tid + stride] > redVal[tid]) {
          redVal[tid] = redVal[tid + stride];
          redPos[tid] = redPos[tid + stride];
        }
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }

    if (tid == 0u) {
      let bp = redPos[0];
      outPacked[outBase + k * 2u] = shIds[bp];
      outPacked[outBase + k * 2u + 1u] = bitcast<u32>(redVal[0]);
      shVals[bp] = -1e30;
    }
    workgroupBarrier();
  }
}
`;

const SWIGLU_BATCH_WGSL = /* wgsl */ `
struct SwiParams {
  n: u32,
  actType: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> params: SwiParams;
@group(0) @binding(1) var<storage, read_write> gateBuf: array<f32>;
@group(0) @binding(2) var<storage, read> upBuf: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let tok = gid.y;
  if (i >= params.n) { return; }
  let idx = tok * params.n + i;
  let g = gateBuf[idx];
  var act: f32 = 0.0;
  if (params.actType == 1u) {
    let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -15.0, 15.0);
    act = 0.5 * g * (1.0 + tanh(inner));
  } else {
    act = g / (1.0 + exp(-g));
  }
  gateBuf[idx] = act * upBuf[idx];
}
`;

interface LayerGpuBindGroups {
  inNormBg: unknown;
  inNormQuantBg: unknown;
  qBg: unknown;
  kBg?: unknown;
  vBg?: unknown;
  qNormBg?: unknown;
  kNormBg?: unknown;
  vNormBg?: unknown;
  isKvShared: boolean;
  isGlobalLayer: boolean;
  isFourNorm: boolean;
  ropeDispatchGroups: number;
  quantAttnOutBg: unknown;
  quantAttnOutGroups: number;
  ropeKvBg: unknown;
  attnBg: unknown;
  oBg: unknown;
  postAttnResBg?: unknown;
  postNormBg: unknown; // Pre-FFN norm (postAttnNorm for v1/v2; preFeedforwardNorm for v3 Gemma-4)
  postNormQuantBg?: unknown;
  postFfnResBg?: unknown;
  pleGateBg?: unknown;
  pleGateActBg?: unknown;
  pleProjBg?: unknown;
  postPleResBg?: unknown;
  isMoe: boolean;
  gateBg?: unknown;
  upBg?: unknown;
  downBg?: unknown;
  moeRouterBg?: unknown;
  moeGateBgs?: unknown[];
  moeUpBgs?: unknown[];
  moeDownBgs?: unknown[];
  moeTopK?: number;
  qRows: number;
  kRows: number;
  vRows: number;
  oRows: number;
  gateRows: number;
  upRows: number;
  downRows: number;
  pleGateRows: number;
  pleProjRows: number;
  // Batched K-token single-weight-load speculative verification bind groups (dense v1 & Gemma-4 v3)
  batch?: {
    inNormBg: unknown;
    inNormQuantBg: unknown;
    qBg: unknown;
    kBg?: unknown;
    vBg?: unknown;
    qNormBg?: unknown;
    kNormBg?: unknown;
    vNormBg?: unknown;
    ropeKvBg: unknown;
    attnBg: unknown;
    quantAttnOutBg: unknown;
    oBg: unknown;
    postAttnResBg?: unknown;
    postNormBg: unknown;
    postNormQuantBg: unknown;
    gateBg: unknown;
    upBg: unknown;
    downBg: unknown;
    postFfnResBg?: unknown;
    pleGateBg?: unknown;
    pleGateActBg?: unknown;
    pleProjBg?: unknown;
    postPleResBg?: unknown;
  };
}

export class WebGpuTernaryEngine {
  readonly config: ConvertedModelConfig;
  readonly maxCacheLen: number;

  private readonly device: GpuDeviceLike;
  private readonly buffers: GpuBufferLike[] = [];

  // Pipelines
  private readonly rmsNormPipeline: unknown;
  private readonly rmsNormQuantizePipeline: unknown;
  private readonly headNormPipeline: unknown;
  private readonly residualNormAddPipeline: unknown;
  private readonly pleCombinePipeline: unknown;
  private readonly pleGatePipeline: unknown;
  private readonly quantizePipeline: unknown;
  private readonly matvecPipeline: unknown;
  private readonly ropeKvPipeline: unknown;
  private readonly attnPipeline: unknown;
  private readonly swigluPipeline: unknown;
  private readonly swigluQuantizePipeline: unknown;
  private readonly moeRouterPipeline: unknown;
  private readonly moeMatvecPipeline: unknown;

  // Shared activation & step buffers
  private readonly xBuf: GpuBufferLike;
  private readonly pleTokBuf: GpuBufferLike | null;
  private readonly stepUniformBuf: GpuBufferLike;
  private readonly hopfQuatBuf: GpuBufferLike;
  private readonly logitsBuf: GpuBufferLike;
  private readonly logitsReadbackBuf: GpuBufferLike;

  // Pre-built BindGroups (0 allocations per token!)
  private readonly quantHiddenBg: unknown;
  private readonly quantXBg: unknown;
  private readonly quantInterBg: unknown;
  private readonly quantPleBg: unknown | null;
  private readonly pleModelProjBg: unknown | null;
  private readonly pleCombineBg: unknown | null;
  private readonly swigluBg: unknown;
  private readonly swigluQuantizeBg: unknown;
  private readonly finalNormBg: unknown;
  private readonly finalNormQuantBg: unknown;
  private readonly lmHeadBg: unknown;
  private readonly layers: LayerGpuBindGroups[] = [];

  private readonly hiddenBlocks: number;
  private readonly interBlocks: number;
  private readonly pleBlocks: number;
  private readonly pleModelProjRows: number;
  private readonly pleDim: number;
  private readonly swigluDispatchGroups: number;
  private readonly lmHeadDispatchGroups: number;
  private readonly perTokenPopcountOps: number;
  private readonly lmHeadPopcountOps: number;

  // Batched K-token verification pipelines & buffers (active for dense v1 & Gemma-4 v3)
  private readonly hasBatchSupport: boolean;
  private readonly maxBlocks: number;
  private readonly rmsNormBatchPipeline: unknown | null = null;
  private readonly rmsNormQuantizeBatchPipeline: unknown | null = null;
  private readonly headNormBatchPipeline: unknown | null = null;
  private readonly residualNormAddBatchPipeline: unknown | null = null;
  private readonly pleCombineBatchPipeline: unknown | null = null;
  private readonly pleGateBatchPipeline: unknown | null = null;
  private readonly quantizeBatchPipeline: unknown | null = null;
  private readonly matvecBatchPipeline: unknown | null = null;
  private readonly ropeKvBatchPipeline: unknown | null = null;
  private readonly attnBatchPipeline: unknown | null = null;
  private readonly swigluBatchPipeline: unknown | null = null;
  private readonly swigluQuantizeBatchPipeline: unknown | null = null;

  private readonly xBatchBuf: GpuBufferLike | null = null;
  private readonly pleTokBatchBuf: GpuBufferLike | null = null;
  private readonly batchStepUniformBuf: GpuBufferLike | null = null;
  private readonly logitsBatchBuf: GpuBufferLike | null = null;
  private readonly logitsBatchReadbackBuf: GpuBufferLike | null = null;
  private readonly quantHiddenBatchBg: unknown | null = null;
  private readonly quantXBatchBg: unknown | null = null;
  private readonly quantInterBatchBg: unknown | null = null;
  private readonly quantPleBatchBg: unknown | null = null;
  private readonly pleModelProjBatchBg: unknown | null = null;
  private readonly pleCombineBatchBg: unknown | null = null;
  private readonly swigluBatchBg: unknown | null = null;
  private readonly swigluQuantizeBatchBg: unknown | null = null;
  private readonly finalNormBatchBg: unknown | null = null;
  private readonly finalNormQuantBatchBg: unknown | null = null;
  private readonly lmHeadBatchBg: unknown | null = null;

  // GPU-side Top-64 reduction pipelines & tiny 512B/token readback buffers
  private readonly topKStage1Pipeline: unknown;
  private readonly topKStage2Pipeline: unknown;
  private readonly topKSingleStage1Bg: unknown;
  private readonly topKSingleStage2Bg: unknown;
  private readonly topKBatchStage1Bg: unknown | null = null;
  private readonly topKBatchStage2Bg: unknown | null = null;
  private readonly topKOutBuf: GpuBufferLike;
  private readonly topKReadbackBuf: GpuBufferLike;

  // Non-shared FP16 KV-cache buffers & instant GPU-to-GPU system-prompt prefix snapshots
  private readonly kvLayerMeta: Array<{
    kBuf: GpuBufferLike;
    vBuf: GpuBufferLike;
    bytesPerPos: number;
  }> = [];
  private kvSnapshotMeta: Array<{
    kSnap: GpuBufferLike;
    vSnap: GpuBufferLike;
    capPos: number;
  }> = [];
  private snapshotPrefixLen = 0;

  private readonly stepUniformStaging = new Uint32Array(4);
  private readonly batchStepUniformStaging = new Uint32Array(4);
  private readonly hopfQuatStaging = new Float32Array([1, 0, 0, 0]);
  private disposed = false;

  private constructor(
    device: GpuDeviceLike,
    checkpoint: ConvertedUorR4Checkpoint,
    maxCacheLen: number,
    useSubgroups = false
  ) {
    this.device = device;
    this.config = checkpoint.config;
    // Packed FP16 KV + in-place attention scores cleanly support up to 3,072 cached tokens in 16 KB workgroup RAM!
    this.maxCacheLen = Math.min(maxCacheLen, 8192);

    const {
      hiddenSize,
      intermediateSize,
      expertIntermediateSize,
      numLayers,
      numAttentionHeads,
      numKeyValueHeads,
      headDim,
      globalHeadDim,
      vocabSize,
      rmsNormEps,
      ropeTheta,
      architecture,
      hiddenSizePerLayerInput,
    } = this.config;
    const isGemma4 = architecture === 'gemma4';
    const useGelu =
      this.config.hiddenActivation === 'gelu_pytorch_tanh' ||
      (this.config.hiddenActivation === undefined && isGemma4);
    const mlpInterSize = Math.max(intermediateSize, expertIntermediateSize ?? 0);
    const maxHeadDim = Math.max(headDim, globalHeadDim ?? headDim);
    const maxKvDim = numKeyValueHeads * maxHeadDim;
    const maxQDim = numAttentionHeads * maxHeadDim;
    const pleDim = hiddenSizePerLayerInput ?? 0;
    this.pleDim = pleDim;

    this.hiddenBlocks = Math.ceil(hiddenSize / 32);
    const slideQDim = numAttentionHeads * headDim;
    const slideQDimBlocks = Math.ceil(slideQDim / 32);
    const globalQDim = numAttentionHeads * (globalHeadDim ?? headDim);
    const globalQDimBlocks = Math.ceil(globalQDim / 32);
    this.interBlocks = Math.ceil(mlpInterSize / 32);
    this.pleBlocks = pleDim > 0 ? Math.ceil(pleDim / 32) : 0;
    this.swigluDispatchGroups = Math.ceil(mlpInterSize / 64);
    this.lmHeadDispatchGroups = Math.ceil(vocabSize / MATVEC_ROWS_PER_WG);

    // Compile all WGSL pipelines (dense + Sparse 4D Hopf-MoE + Gemma-4 E4B)
    const rmsMod = device.createShaderModule({ code: RMSNORM_WGSL });
    const rmsQuantMod = device.createShaderModule({ code: RMSNORM_QUANTIZE_WGSL });
    const headNormMod = device.createShaderModule({ code: PER_HEAD_RMSNORM_WGSL });
    const resNormMod = device.createShaderModule({ code: RESIDUAL_NORM_ADD_WGSL });
    const pleCombMod = device.createShaderModule({ code: PLE_COMBINE_WGSL });
    const pleGateMod = device.createShaderModule({ code: PLE_GATE_WGSL });
    const quantMod = device.createShaderModule({ code: QUANTIZE_ACT_Z256_WGSL });
    const matvecMod = device.createShaderModule({
      code: useSubgroups ? TERNARY_MATVEC_SUBGROUP_WGSL : TERNARY_MATVEC_WGSL,
    });
    const ropeMod = device.createShaderModule({ code: ROPE_AND_KV_WRITE_WGSL });
    const attnMod = device.createShaderModule({ code: TSALLIS16_GQA_ATTN_WGSL });
    const swigluMod = device.createShaderModule({ code: SWIGLU_WGSL });
    const swigluQuantMod = device.createShaderModule({ code: SWIGLU_QUANTIZE_WGSL });
    const moeRouterMod = device.createShaderModule({ code: HOPF_MOE_ROUTER_WGSL });
    const moeMatvecMod = device.createShaderModule({ code: MOE_TERNARY_MATVEC_WGSL });
    const topK1Mod = device.createShaderModule({ code: TOPK_STAGE1_WGSL });
    const topK2Mod = device.createShaderModule({ code: TOPK_STAGE2_WGSL });

    const mkPipe = (mod: unknown) =>
      device.createComputePipeline({
        layout: 'auto',
        compute: { module: mod, entryPoint: 'main' },
      });

    const rmsPipe = mkPipe(rmsMod);
    const rmsQuantPipe = mkPipe(rmsQuantMod);
    const headNormPipe = mkPipe(headNormMod);
    const resNormPipe = mkPipe(resNormMod);
    const pleCombPipe = mkPipe(pleCombMod);
    const pleGatePipe = mkPipe(pleGateMod);
    const quantPipe = mkPipe(quantMod);
    const matvecPipe = mkPipe(matvecMod);
    const ropePipe = mkPipe(ropeMod);
    const attnPipe = mkPipe(attnMod);
    const swigluPipe = mkPipe(swigluMod);
    const swigluQuantPipe = mkPipe(swigluQuantMod);
    const moeRouterPipe = mkPipe(moeRouterMod);
    const moeMatvecPipe = mkPipe(moeMatvecMod);
    const topK1Pipe = mkPipe(topK1Mod);
    const topK2Pipe = mkPipe(topK2Mod);

    this.rmsNormPipeline = rmsPipe;
    this.rmsNormQuantizePipeline = rmsQuantPipe;
    this.headNormPipeline = headNormPipe;
    this.residualNormAddPipeline = resNormPipe;
    this.pleCombinePipeline = pleCombPipe;
    this.pleGatePipeline = pleGatePipe;
    this.quantizePipeline = quantPipe;
    this.matvecPipeline = matvecPipe;
    this.ropeKvPipeline = ropePipe;
    this.attnPipeline = attnPipe;
    this.swigluPipeline = swigluPipe;
    this.swigluQuantizePipeline = swigluQuantPipe;
    this.moeRouterPipeline = moeRouterPipe;
    this.moeMatvecPipeline = moeMatvecPipe;
    this.topKStage1Pipeline = topK1Pipe;
    this.topKStage2Pipeline = topK2Pipe;

    // Helpers to allocate & track GPU buffers
    const allocStorage = (byteSize: number, extraUsage = 0): GpuBufferLike => {
      const aligned = Math.max(16, (byteSize + 15) & ~15);
      const buf = device.createBuffer({
        size: aligned,
        usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST | extraUsage,
      });
      this.buffers.push(buf);
      return buf;
    };

    const uploadStorage = (data: ArrayBufferView): GpuBufferLike => {
      const buf = allocStorage(data.byteLength);
      device.queue.writeBuffer(buf, 0, data);
      return buf;
    };

    const uploadUniform = (data: ArrayBufferView): GpuBufferLike => {
      const aligned = Math.max(16, (data.byteLength + 15) & ~15);
      const buf = device.createBuffer({
        size: aligned,
        usage: GPU_USAGE.UNIFORM | GPU_USAGE.COPY_DST,
      });
      this.buffers.push(buf);
      device.queue.writeBuffer(buf, 0, data);
      return buf;
    };

    // Working activation buffers
    this.xBuf = allocStorage(hiddenSize * 4);
    const xbBuf = allocStorage(hiddenSize * 4);
    const xb2Buf = allocStorage(hiddenSize * 4);
    const qBuf = allocStorage(maxQDim * 4);
    const kBuf = allocStorage(maxKvDim * 4);
    const vBuf = allocStorage(maxKvDim * 4);
    const attnOutBuf = allocStorage(maxQDim * 4);
    const gateBuf = allocStorage(mlpInterSize * 4);
    const upBuf = allocStorage(mlpInterSize * 4);
    const pleProjBuf = pleDim > 0 ? allocStorage(numLayers * pleDim * 4) : null;
    this.pleTokBuf = pleDim > 0 ? allocStorage(numLayers * pleDim * 4) : null;
    const pleGateBuf = pleDim > 0 ? allocStorage(pleDim * 4) : null;
    this.logitsBuf = allocStorage(vocabSize * 4, GPU_USAGE.COPY_SRC);
    this.logitsReadbackBuf = device.createBuffer({
      size: Math.max(16, (vocabSize * 4 + 15) & ~15),
      usage: GPU_USAGE.COPY_DST | GPU_USAGE.MAP_READ,
    });
    this.buffers.push(this.logitsReadbackBuf);

    const maxBlocks = Math.max(
      this.hiddenBlocks,
      slideQDimBlocks,
      globalQDimBlocks,
      this.interBlocks,
      this.pleBlocks
    );
    this.maxBlocks = maxBlocks;
    const actPlanesBuf = allocStorage(maxBlocks * GPU_ACT_PLANES_STRIDE * 4);
    const actScalesBuf = allocStorage(maxBlocks * 4);
    const dummyBiasBuf = uploadStorage(new Float32Array(4));

    // Batched K-token single-weight-load speculative verification pipelines & scratch buffers (dense v1 & Gemma-4 v3)
    const hasMoeLayers = checkpoint.layers.some((l) => Boolean(l.experts && l.experts.length > 0));
    this.hasBatchSupport = !hasMoeLayers;

    const rmsBatchPipe = this.hasBatchSupport
      ? mkPipe(device.createShaderModule({ code: RMSNORM_BATCH_WGSL }))
      : null;
    const rmsQuantBatchPipe = this.hasBatchSupport
      ? mkPipe(device.createShaderModule({ code: RMSNORM_QUANTIZE_BATCH_WGSL }))
      : null;
    const headNormBatchPipe = this.hasBatchSupport
      ? mkPipe(device.createShaderModule({ code: PER_HEAD_RMSNORM_BATCH_WGSL }))
      : null;
    const resNormBatchPipe = this.hasBatchSupport
      ? mkPipe(device.createShaderModule({ code: RESIDUAL_NORM_ADD_BATCH_WGSL }))
      : null;
    const pleCombBatchPipe = this.hasBatchSupport
      ? mkPipe(device.createShaderModule({ code: PLE_COMBINE_BATCH_WGSL }))
      : null;
    const pleGateBatchPipe = this.hasBatchSupport
      ? mkPipe(device.createShaderModule({ code: PLE_GATE_BATCH_WGSL }))
      : null;
    const quantBatchPipe = this.hasBatchSupport
      ? mkPipe(device.createShaderModule({ code: QUANTIZE_ACT_Z256_BATCH_WGSL }))
      : null;
    const matvecBatchPipe = this.hasBatchSupport
      ? mkPipe(device.createShaderModule({ code: TERNARY_MATVEC_BATCH_WGSL }))
      : null;
    const ropeBatchPipe = this.hasBatchSupport
      ? mkPipe(device.createShaderModule({ code: ROPE_AND_KV_WRITE_BATCH_WGSL }))
      : null;
    const attnBatchPipe = this.hasBatchSupport
      ? mkPipe(device.createShaderModule({ code: TSALLIS16_GQA_ATTN_BATCH_WGSL }))
      : null;
    const swigluBatchPipe = this.hasBatchSupport
      ? mkPipe(device.createShaderModule({ code: SWIGLU_BATCH_WGSL }))
      : null;
    const swigluQuantBatchPipe = this.hasBatchSupport
      ? mkPipe(device.createShaderModule({ code: SWIGLU_QUANTIZE_BATCH_WGSL }))
      : null;

    this.rmsNormBatchPipeline = rmsBatchPipe;
    this.rmsNormQuantizeBatchPipeline = rmsQuantBatchPipe;
    this.headNormBatchPipeline = headNormBatchPipe;
    this.residualNormAddBatchPipeline = resNormBatchPipe;
    this.pleCombineBatchPipeline = pleCombBatchPipe;
    this.pleGateBatchPipeline = pleGateBatchPipe;
    this.quantizeBatchPipeline = quantBatchPipe;
    this.matvecBatchPipeline = matvecBatchPipe;
    this.ropeKvBatchPipeline = ropeBatchPipe;
    this.attnBatchPipeline = attnBatchPipe;
    this.swigluBatchPipeline = swigluBatchPipe;
    this.swigluQuantizeBatchPipeline = swigluQuantBatchPipe;

    const xBatchBuf = this.hasBatchSupport ? allocStorage(MAX_PREFILL_BATCH * hiddenSize * 4) : null;
    const xbBatchBuf = this.hasBatchSupport ? allocStorage(MAX_PREFILL_BATCH * hiddenSize * 4) : null;
    const xb2BatchBuf = this.hasBatchSupport ? allocStorage(MAX_PREFILL_BATCH * hiddenSize * 4) : null;
    const qBatchBuf = this.hasBatchSupport ? allocStorage(MAX_PREFILL_BATCH * maxQDim * 4) : null;
    const kBatchBuf = this.hasBatchSupport ? allocStorage(MAX_PREFILL_BATCH * maxKvDim * 4) : null;
    const vBatchBuf = this.hasBatchSupport ? allocStorage(MAX_PREFILL_BATCH * maxKvDim * 4) : null;
    const attnOutBatchBuf = this.hasBatchSupport ? allocStorage(MAX_PREFILL_BATCH * maxQDim * 4) : null;
    const gateBatchBuf = this.hasBatchSupport ? allocStorage(MAX_PREFILL_BATCH * mlpInterSize * 4) : null;
    const upBatchBuf = this.hasBatchSupport ? allocStorage(MAX_PREFILL_BATCH * mlpInterSize * 4) : null;
    const pleProjBatchBuf =
      this.hasBatchSupport && pleDim > 0 ? allocStorage(MAX_PREFILL_BATCH * numLayers * pleDim * 4) : null;
    const pleTokBatchBuf =
      this.hasBatchSupport && pleDim > 0 ? allocStorage(MAX_PREFILL_BATCH * numLayers * pleDim * 4) : null;
    const pleGateBatchBuf =
      this.hasBatchSupport && pleDim > 0 ? allocStorage(MAX_PREFILL_BATCH * pleDim * 4) : null;
    const actPlanesBatchBuf = this.hasBatchSupport
      ? allocStorage(MAX_PREFILL_BATCH * maxBlocks * GPU_ACT_PLANES_STRIDE * 4)
      : null;
    const actScalesBatchBuf = this.hasBatchSupport
      ? allocStorage(MAX_PREFILL_BATCH * maxBlocks * 4)
      : null;
    const logitsBatchBuf = this.hasBatchSupport
      ? allocStorage(MAX_SPEC_BATCH * vocabSize * 4, GPU_USAGE.COPY_SRC)
      : null;
    const logitsBatchReadbackBuf = this.hasBatchSupport
      ? device.createBuffer({
          size: Math.max(16, (MAX_SPEC_BATCH * vocabSize * 4 + 15) & ~15),
          usage: GPU_USAGE.COPY_DST | GPU_USAGE.MAP_READ,
        })
      : null;
    if (logitsBatchReadbackBuf) this.buffers.push(logitsBatchReadbackBuf);
    const batchStepUniformBuf = this.hasBatchSupport
      ? uploadUniform(new Uint32Array([0, 1, 1, maxBlocks]))
      : null;

    // Tiny GPU Top-64 reduction scratch & readback buffers (512 bytes/token = 4 KB max!)
    const topKStage1IdsBuf = allocStorage(MAX_SPEC_BATCH * GPU_TOPK_CHUNKS * GPU_TOPK_PER_CHUNK * 4);
    const topKStage1ValsBuf = allocStorage(MAX_SPEC_BATCH * GPU_TOPK_CHUNKS * GPU_TOPK_PER_CHUNK * 4);
    this.topKOutBuf = allocStorage(MAX_SPEC_BATCH * GPU_TOPK_K * 8, GPU_USAGE.COPY_SRC);
    this.topKReadbackBuf = device.createBuffer({
      size: MAX_SPEC_BATCH * GPU_TOPK_K * 8,
      usage: GPU_USAGE.COPY_DST | GPU_USAGE.MAP_READ,
    });
    this.buffers.push(this.topKReadbackBuf);

    const topKSoftcap = this.config.finalLogitSoftcapping ?? (isGemma4 ? 30.0 : 0.0);
    const topKParamsAb = new ArrayBuffer(16);
    new Uint32Array(topKParamsAb)[0] = vocabSize;
    new Float32Array(topKParamsAb)[1] = topKSoftcap;
    const topKParamsBuf = uploadUniform(new Uint32Array(topKParamsAb));

    this.topKSingleStage1Bg = device.createBindGroup({
      layout: topK1Pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: topKParamsBuf } },
        { binding: 1, resource: { buffer: this.logitsBuf } },
        { binding: 2, resource: { buffer: topKStage1IdsBuf } },
        { binding: 3, resource: { buffer: topKStage1ValsBuf } },
      ],
    });
    this.topKSingleStage2Bg = device.createBindGroup({
      layout: topK2Pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: topKStage1IdsBuf } },
        { binding: 1, resource: { buffer: topKStage1ValsBuf } },
        { binding: 2, resource: { buffer: this.topKOutBuf } },
      ],
    });
    this.topKBatchStage1Bg = logitsBatchBuf
      ? device.createBindGroup({
          layout: topK1Pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: topKParamsBuf } },
            { binding: 1, resource: { buffer: logitsBatchBuf } },
            { binding: 2, resource: { buffer: topKStage1IdsBuf } },
            { binding: 3, resource: { buffer: topKStage1ValsBuf } },
          ],
        })
      : null;
    this.topKBatchStage2Bg = logitsBatchBuf ? this.topKSingleStage2Bg : null;

    this.xBatchBuf = xBatchBuf;
    this.pleTokBatchBuf = pleTokBatchBuf;
    this.logitsBatchBuf = logitsBatchBuf;
    this.logitsBatchReadbackBuf = logitsBatchReadbackBuf;
    this.batchStepUniformBuf = batchStepUniformBuf;

    // Shared step uniform [pos, seqLen, useSparsemax, 0] + live 4D Hopf quaternion uniform [qa, qb, qc, qd]
    this.stepUniformBuf = uploadUniform(new Uint32Array([0, 1, 1, 0]));
    this.hopfQuatBuf = uploadUniform(new Float32Array([1, 0, 0, 0]));
    const moeTopKIdxBuf = allocStorage(8 * 4);
    const moeTopKWeightsBuf = allocStorage(8 * 4);

    // Precompute & upload sliding/standard RoPE cos/sin tables
    const halfDim = headDim >> 1;
    const ropeCosArr = new Float32Array(this.maxCacheLen * halfDim);
    const ropeSinArr = new Float32Array(this.maxCacheLen * halfDim);
    for (let pos = 0; pos < this.maxCacheLen; pos++) {
      for (let i = 0; i < halfDim; i++) {
        const freq = 1 / Math.pow(ropeTheta, (2 * i) / headDim);
        const angle = pos * freq;
        ropeCosArr[pos * halfDim + i] = Math.cos(angle);
        ropeSinArr[pos * halfDim + i] = Math.sin(angle);
      }
    }
    const ropeCosBuf = uploadStorage(ropeCosArr);
    const ropeSinBuf = uploadStorage(ropeSinArr);

    // Optional Gemma-4 Global Proportional RoPE table
    const hasGlobalLayers = checkpoint.layers.some((l) => l.isGlobalLayer);
    let globalRopeCosBuf = ropeCosBuf;
    let globalRopeSinBuf = ropeSinBuf;
    if (hasGlobalLayers || globalHeadDim !== undefined || this.config.globalRopeTheta !== undefined) {
      const gHeadDim = globalHeadDim ?? headDim;
      const gHalfDim = gHeadDim >> 1;
      const gTheta = this.config.globalRopeTheta ?? ropeTheta;
      const partialFactor = this.config.globalPartialRotaryFactor ?? 1.0;
      const ropeAngles = Math.max(1, Math.min(gHalfDim, Math.floor((partialFactor * gHeadDim) / 2)));
      const gCos = new Float32Array(this.maxCacheLen * gHalfDim);
      const gSin = new Float32Array(this.maxCacheLen * gHalfDim);
      for (let pos = 0; pos < this.maxCacheLen; pos++) {
        for (let i = 0; i < gHalfDim; i++) {
          if (i < ropeAngles) {
            const freq = 1 / Math.pow(gTheta, (2 * i) / gHeadDim);
            const angle = pos * freq;
            gCos[pos * gHalfDim + i] = Math.cos(angle);
            gSin[pos * gHalfDim + i] = Math.sin(angle);
          } else {
            gCos[pos * gHalfDim + i] = 1;
            gSin[pos * gHalfDim + i] = 0;
          }
        }
      }
      globalRopeCosBuf = uploadStorage(gCos);
      globalRopeSinBuf = uploadStorage(gSin);
    }

    // Static uniforms
    const rmsParamData = new ArrayBuffer(16);
    new Uint32Array(rmsParamData, 0, 1)[0] = hiddenSize;
    new Float32Array(rmsParamData, 4, 1)[0] = rmsNormEps;
    const rmsParamsBuf = uploadUniform(new Uint32Array(rmsParamData));

    const rmsQuantParamData = new ArrayBuffer(16);
    new Uint32Array(rmsQuantParamData, 0, 1)[0] = hiddenSize;
    new Float32Array(rmsQuantParamData, 4, 1)[0] = rmsNormEps;
    new Uint32Array(rmsQuantParamData, 8, 1)[0] = this.hiddenBlocks;
    const rmsQuantParamsBuf = uploadUniform(new Uint32Array(rmsQuantParamData));

    const swigluParamsBuf = uploadUniform(
      new Uint32Array([mlpInterSize, useGelu ? 1 : 0, 0, 0])
    );
    const swigluQuantParamsBuf = uploadUniform(
      new Uint32Array([mlpInterSize, useGelu ? 1 : 0, this.interBlocks, 0])
    );

    const makeRmsQuantBg = (weightBuf: GpuBufferLike) => {
      const bg = device.createBindGroup({
        layout: rmsQuantPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rmsQuantParamsBuf } },
          { binding: 1, resource: { buffer: this.xBuf } },
          { binding: 2, resource: { buffer: weightBuf } },
          { binding: 3, resource: { buffer: actPlanesBuf } },
          { binding: 4, resource: { buffer: actScalesBuf } },
        ],
      });
      const batchBg =
        rmsQuantBatchPipe && batchStepUniformBuf && xBatchBuf && actPlanesBatchBuf && actScalesBatchBuf
          ? device.createBindGroup({
              layout: rmsQuantBatchPipe.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: rmsQuantParamsBuf } },
                { binding: 1, resource: { buffer: batchStepUniformBuf } },
                { binding: 2, resource: { buffer: xBatchBuf } },
                { binding: 3, resource: { buffer: weightBuf } },
                { binding: 4, resource: { buffer: actPlanesBatchBuf } },
                { binding: 5, resource: { buffer: actScalesBatchBuf } },
              ],
            })
          : null;
      return { bg, batchBg };
    };

    // Quantization bind groups for xbBuf, xBuf, attnOutBuf (sliding & global), gateBuf, pleGateBuf
    const makeQuantBg = (cols: number, blocks: number, srcBuf: GpuBufferLike) => {
      const pBuf = uploadUniform(new Uint32Array([cols, blocks, 0, 0]));
      return {
        pBuf,
        bg: device.createBindGroup({
          layout: quantPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: pBuf } },
            { binding: 1, resource: { buffer: srcBuf } },
            { binding: 2, resource: { buffer: actPlanesBuf } },
            { binding: 3, resource: { buffer: actScalesBuf } },
          ],
        }),
      };
    };

    const makeQuantBatchBg = (pBuf: GpuBufferLike, srcBatchBuf: GpuBufferLike | null) => {
      if (!quantBatchPipe || !batchStepUniformBuf || !srcBatchBuf || !actPlanesBatchBuf || !actScalesBatchBuf) {
        return null;
      }
      return device.createBindGroup({
        layout: quantBatchPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: pBuf } },
          { binding: 1, resource: { buffer: batchStepUniformBuf } },
          { binding: 2, resource: { buffer: srcBatchBuf } },
          { binding: 3, resource: { buffer: actPlanesBatchBuf } },
          { binding: 4, resource: { buffer: actScalesBatchBuf } },
        ],
      });
    };

    const quantHiddenRes = makeQuantBg(hiddenSize, this.hiddenBlocks, xbBuf);
    const quantXRes = makeQuantBg(hiddenSize, this.hiddenBlocks, this.xBuf);
    const quantSlideQRes = makeQuantBg(slideQDim, slideQDimBlocks, attnOutBuf);
    const quantGlobalQRes =
      globalQDim !== slideQDim ? makeQuantBg(globalQDim, globalQDimBlocks, attnOutBuf) : quantSlideQRes;
    const quantInterRes = makeQuantBg(mlpInterSize, this.interBlocks, gateBuf);
    const quantPleRes =
      pleDim > 0 && pleGateBuf ? makeQuantBg(pleDim, this.pleBlocks, pleGateBuf) : null;

    this.quantHiddenBg = quantHiddenRes.bg;
    this.quantXBg = quantXRes.bg;
    const quantSlideQDimBg = quantSlideQRes.bg;
    const quantGlobalQDimBg = quantGlobalQRes.bg;
    this.quantInterBg = quantInterRes.bg;
    this.quantPleBg = quantPleRes?.bg ?? null;

    this.quantHiddenBatchBg = makeQuantBatchBg(quantHiddenRes.pBuf, xbBatchBuf);
    this.quantXBatchBg = makeQuantBatchBg(quantXRes.pBuf, xBatchBuf);
    const quantSlideQDimBatchBg = makeQuantBatchBg(quantSlideQRes.pBuf, attnOutBatchBuf);
    const quantGlobalQDimBatchBg =
      globalQDim !== slideQDim
        ? makeQuantBatchBg(quantGlobalQRes.pBuf, attnOutBatchBuf)
        : quantSlideQDimBatchBg;
    this.quantInterBatchBg = makeQuantBatchBg(quantInterRes.pBuf, gateBatchBuf);
    this.quantPleBatchBg = quantPleRes ? makeQuantBatchBg(quantPleRes.pBuf, pleGateBatchBuf) : null;

    this.swigluBg = device.createBindGroup({
      layout: swigluPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: swigluParamsBuf } },
        { binding: 1, resource: { buffer: gateBuf } },
        { binding: 2, resource: { buffer: upBuf } },
      ],
    });
    this.swigluBatchBg =
      swigluBatchPipe && gateBatchBuf && upBatchBuf
        ? device.createBindGroup({
            layout: swigluBatchPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: swigluParamsBuf } },
              { binding: 1, resource: { buffer: gateBatchBuf } },
              { binding: 2, resource: { buffer: upBatchBuf } },
            ],
          })
        : null;

    this.swigluQuantizeBg = device.createBindGroup({
      layout: swigluQuantPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: swigluQuantParamsBuf } },
        { binding: 1, resource: { buffer: gateBuf } },
        { binding: 2, resource: { buffer: upBuf } },
        { binding: 3, resource: { buffer: actPlanesBuf } },
        { binding: 4, resource: { buffer: actScalesBuf } },
      ],
    });
    this.swigluQuantizeBatchBg =
      swigluQuantBatchPipe &&
      batchStepUniformBuf &&
      gateBatchBuf &&
      upBatchBuf &&
      actPlanesBatchBuf &&
      actScalesBatchBuf
        ? device.createBindGroup({
            layout: swigluQuantBatchPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: swigluQuantParamsBuf } },
              { binding: 1, resource: { buffer: batchStepUniformBuf } },
              { binding: 2, resource: { buffer: gateBatchBuf } },
              { binding: 3, resource: { buffer: upBatchBuf } },
              { binding: 4, resource: { buffer: actPlanesBatchBuf } },
              { binding: 5, resource: { buffer: actScalesBatchBuf } },
            ],
          })
        : null;

    // Helper to upload a TernaryBitPlaneMatrix and build its single-token + batched BindGroups (ZERO weight duplication!)
    const makeMatVecBg = (
      mat: TernaryBitPlaneMatrix,
      outBuf: GpuBufferLike,
      outBatchBuf: GpuBufferLike | null,
      addResidual: boolean,
      bias?: Float32Array
    ) => {
      const bitsBuf = uploadStorage(mat.packedBits);
      const scalesBuf = uploadStorage(packFloat32ScalesToFp16U32(mat.blockScales));
      const biasBuf = bias ? uploadStorage(bias) : dummyBiasBuf;
      const flags = (addResidual ? 1 : 0) | (bias ? 2 : 0);
      const pBuf = uploadUniform(new Uint32Array([mat.rows, mat.blocksPerRow, mat.numPlanes, flags]));
      const bg = device.createBindGroup({
        layout: matvecPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: pBuf } },
          { binding: 1, resource: { buffer: bitsBuf } },
          { binding: 2, resource: { buffer: scalesBuf } },
          { binding: 3, resource: { buffer: actPlanesBuf } },
          { binding: 4, resource: { buffer: actScalesBuf } },
          { binding: 5, resource: { buffer: biasBuf } },
          { binding: 6, resource: { buffer: outBuf } },
        ],
      });
      const batchBg =
        matvecBatchPipe && outBatchBuf && actPlanesBatchBuf && actScalesBatchBuf && batchStepUniformBuf
          ? device.createBindGroup({
              layout: matvecBatchPipe.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: pBuf } },
                { binding: 1, resource: { buffer: bitsBuf } },
                { binding: 2, resource: { buffer: scalesBuf } },
                { binding: 3, resource: { buffer: actPlanesBatchBuf } },
                { binding: 4, resource: { buffer: actScalesBatchBuf } },
                { binding: 5, resource: { buffer: biasBuf } },
                { binding: 6, resource: { buffer: outBatchBuf } },
                { binding: 7, resource: { buffer: batchStepUniformBuf } },
              ],
            })
          : undefined;
      return { bitsBuf, scalesBuf, pBuf, bg, batchBg };
    };

    const makeHeadNormBg = (
      numH: number,
      hDim: number,
      vecBuf: GpuBufferLike,
      vecBatchBuf: GpuBufferLike | null,
      weight?: Float32Array
    ) => {
      const ab = new ArrayBuffer(16);
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      u32[0] = numH;
      u32[1] = hDim;
      f32[2] = rmsNormEps;
      u32[3] = weight ? 1 : 0;
      const pBuf = uploadUniform(u32);
      const wBuf = weight ? uploadStorage(weight) : dummyBiasBuf;
      const bg = device.createBindGroup({
        layout: headNormPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: pBuf } },
          { binding: 1, resource: { buffer: vecBuf } },
          { binding: 2, resource: { buffer: wBuf } },
        ],
      });
      const batchBg =
        headNormBatchPipe && vecBatchBuf
          ? device.createBindGroup({
              layout: headNormBatchPipe.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: pBuf } },
                { binding: 1, resource: { buffer: vecBatchBuf } },
                { binding: 2, resource: { buffer: wBuf } },
              ],
            })
          : undefined;
      return { bg, batchBg };
    };

    const makeResNormAddBg = (weight: Float32Array | undefined, scalar: number) => {
      const ab = new ArrayBuffer(16);
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      u32[0] = hiddenSize;
      f32[1] = rmsNormEps;
      f32[2] = scalar;
      u32[3] = weight ? 1 : 0;
      const pBuf = uploadUniform(u32);
      const wBuf = weight ? uploadStorage(weight) : dummyBiasBuf;
      const bg = device.createBindGroup({
        layout: resNormPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: pBuf } },
          { binding: 1, resource: { buffer: xb2Buf } },
          { binding: 2, resource: { buffer: wBuf } },
          { binding: 3, resource: { buffer: this.xBuf } },
        ],
      });
      const batchBg =
        resNormBatchPipe && xb2BatchBuf && xBatchBuf
          ? device.createBindGroup({
              layout: resNormBatchPipe.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: pBuf } },
                { binding: 1, resource: { buffer: xb2BatchBuf } },
                { binding: 2, resource: { buffer: wBuf } },
                { binding: 3, resource: { buffer: xBatchBuf } },
              ],
            })
          : undefined;
      return { bg, batchBg };
    };

    let layerOps = 0;
    const countOps = (m: TernaryBitPlaneMatrix) => m.rows * m.blocksPerRow * m.numPlanes * 8;

    // Gemma-4 PLE global model projection + combine pipeline
    if (
      pleDim > 0 &&
      pleProjBuf &&
      this.pleTokBuf &&
      checkpoint.perLayerModelProjection &&
      checkpoint.perLayerProjectionNorm
    ) {
      const pleProjRes = makeMatVecBg(
        checkpoint.perLayerModelProjection,
        pleProjBuf,
        pleProjBatchBuf,
        false
      );
      this.pleModelProjBg = pleProjRes.bg;
      this.pleModelProjBatchBg = pleProjRes.batchBg ?? null;
      this.pleModelProjRows = checkpoint.perLayerModelProjection.rows;
      layerOps += countOps(checkpoint.perLayerModelProjection);

      const projScale = this.config.perLayerProjectionScale ?? 1 / Math.sqrt(hiddenSize);
      const combScale = this.config.perLayerCombScale ?? Math.SQRT1_2;
      const ab = new ArrayBuffer(16);
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      u32[0] = pleDim;
      f32[1] = rmsNormEps;
      f32[2] = projScale;
      f32[3] = combScale;
      const pBuf = uploadUniform(u32);
      const normWBuf = uploadStorage(checkpoint.perLayerProjectionNorm);
      this.pleCombineBg = device.createBindGroup({
        layout: pleCombPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: pBuf } },
          { binding: 1, resource: { buffer: pleProjBuf } },
          { binding: 2, resource: { buffer: this.pleTokBuf } },
          { binding: 3, resource: { buffer: normWBuf } },
        ],
      });

      if (pleCombBatchPipe && pleProjBatchBuf && pleTokBatchBuf) {
        const bab = new ArrayBuffer(32);
        const bu32 = new Uint32Array(bab);
        const bf32 = new Float32Array(bab);
        bu32[0] = pleDim;
        bu32[1] = numLayers;
        bf32[2] = rmsNormEps;
        bf32[3] = projScale;
        bf32[4] = combScale;
        const bpBuf = uploadUniform(bu32);
        this.pleCombineBatchBg = device.createBindGroup({
          layout: pleCombBatchPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: bpBuf } },
            { binding: 1, resource: { buffer: pleProjBatchBuf } },
            { binding: 2, resource: { buffer: pleTokBatchBuf } },
            { binding: 3, resource: { buffer: normWBuf } },
          ],
        });
      }
    } else {
      this.pleModelProjBg = null;
      this.pleCombineBg = null;
      this.pleModelProjRows = 0;
    }

    // Track per-layer KV cache buffers for zero-copy Gemma-4 KV sharing
    const kCacheBufs: GpuBufferLike[] = [];
    const vCacheBufs: GpuBufferLike[] = [];

    for (let l = 0; l < numLayers; l++) {
      const layer = checkpoint.layers[l];
      const isGlobal = Boolean(layer.isGlobalLayer);
      const lHeadDim = layer.layerHeadDim ?? (isGlobal ? (globalHeadDim ?? headDim) : headDim);
      const lKvDim = numKeyValueHeads * lHeadDim;
      const isKvShared =
        layer.kvSourceLayer !== undefined && layer.kvSourceLayer >= 0 && layer.kvSourceLayer < l;
      const isFourNorm = isGemma4 || Boolean(layer.preFeedforwardNorm || layer.postFeedforwardNorm);
      const hasPle = Boolean(
        pleDim > 0 && pleGateBuf && pleProjBuf && layer.perLayerInputGate && layer.perLayerProjection
      );
      const layerScalar = layer.layerScalar ?? 1.0;

      // Core-WGSL FP16 packed KV buffers: half the VRAM (lKvDim / 2 u32s per pos) + COPY_SRC for instant prefix snapshots
      const bytesPerPos = (lKvDim >> 1) * 4;
      const kCacheBuf = isKvShared
        ? kCacheBufs[layer.kvSourceLayer!]
        : allocStorage(this.maxCacheLen * bytesPerPos, GPU_USAGE.COPY_SRC);
      const vCacheBuf = isKvShared
        ? vCacheBufs[layer.kvSourceLayer!]
        : allocStorage(this.maxCacheLen * bytesPerPos, GPU_USAGE.COPY_SRC);
      if (!isKvShared) {
        this.kvLayerMeta.push({ kBuf: kCacheBuf, vBuf: vCacheBuf, bytesPerPos });
      }
      kCacheBufs.push(kCacheBuf);
      vCacheBufs.push(vCacheBuf);

      const inNormW = uploadStorage(layer.inputNorm);
      const inNormQuant = makeRmsQuantBg(inNormW);
      const inNormBg = device.createBindGroup({
        layout: rmsPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rmsParamsBuf } },
          { binding: 1, resource: { buffer: this.xBuf } },
          { binding: 2, resource: { buffer: inNormW } },
          { binding: 3, resource: { buffer: xbBuf } },
        ],
      });
      const inNormBatchBg =
        rmsBatchPipe && xBatchBuf && xbBatchBuf
          ? device.createBindGroup({
              layout: rmsBatchPipe.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: rmsParamsBuf } },
                { binding: 1, resource: { buffer: xBatchBuf } },
                { binding: 2, resource: { buffer: inNormW } },
                { binding: 3, resource: { buffer: xbBatchBuf } },
              ],
            })
          : undefined;

      const preFfnNormW = uploadStorage(
        isFourNorm ? (layer.preFeedforwardNorm ?? layer.postAttnNorm) : layer.postAttnNorm
      );
      const isMoeLayer = Boolean(layer.experts && layer.experts.length > 0);
      const postNormQuant = !isMoeLayer ? makeRmsQuantBg(preFfnNormW) : null;
      const postNormBg = device.createBindGroup({
        layout: rmsPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rmsParamsBuf } },
          { binding: 1, resource: { buffer: this.xBuf } },
          { binding: 2, resource: { buffer: preFfnNormW } },
          { binding: 3, resource: { buffer: xbBuf } },
        ],
      });
      const postNormBatchBg =
        rmsBatchPipe && xBatchBuf && xbBatchBuf
          ? device.createBindGroup({
              layout: rmsBatchPipe.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: rmsParamsBuf } },
                { binding: 1, resource: { buffer: xBatchBuf } },
                { binding: 2, resource: { buffer: preFfnNormW } },
                { binding: 3, resource: { buffer: xbBatchBuf } },
              ],
            })
          : undefined;

      const ropeStaticBuf = uploadUniform(
        new Uint32Array([numAttentionHeads, numKeyValueHeads, lHeadDim, isKvShared ? 1 : 0])
      );
      const ropeCosUse = isGlobal ? globalRopeCosBuf : ropeCosBuf;
      const ropeSinUse = isGlobal ? globalRopeSinBuf : ropeSinBuf;
      const ropeKvBg = device.createBindGroup({
        layout: ropePipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: ropeStaticBuf } },
          { binding: 1, resource: { buffer: this.stepUniformBuf } },
          { binding: 2, resource: { buffer: ropeCosUse } },
          { binding: 3, resource: { buffer: ropeSinUse } },
          { binding: 4, resource: { buffer: qBuf } },
          { binding: 5, resource: { buffer: kBuf } },
          { binding: 6, resource: { buffer: vBuf } },
          { binding: 7, resource: { buffer: kCacheBuf } },
          { binding: 8, resource: { buffer: vCacheBuf } },
        ],
      });
      const ropeKvBatchBg =
        ropeBatchPipe && batchStepUniformBuf && qBatchBuf && kBatchBuf && vBatchBuf
          ? device.createBindGroup({
              layout: ropeBatchPipe.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: ropeStaticBuf } },
                { binding: 1, resource: { buffer: batchStepUniformBuf } },
                { binding: 2, resource: { buffer: ropeCosUse } },
                { binding: 3, resource: { buffer: ropeSinUse } },
                { binding: 4, resource: { buffer: qBatchBuf } },
                { binding: 5, resource: { buffer: kBatchBuf } },
                { binding: 6, resource: { buffer: vBatchBuf } },
                { binding: 7, resource: { buffer: kCacheBuf } },
                { binding: 8, resource: { buffer: vCacheBuf } },
              ],
            })
          : undefined;

      const win =
        !isGlobal && this.config.slidingWindow && this.config.slidingWindow > 0
          ? this.config.slidingWindow
          : 0;
      const attnScale = this.config.attentionScaling ?? (isGemma4 ? 1.0 : 1 / Math.sqrt(lHeadDim));
      const attnStaticAb = new ArrayBuffer(32);
      const attnU32 = new Uint32Array(attnStaticAb);
      const attnF32 = new Float32Array(attnStaticAb);
      attnU32[0] = numAttentionHeads;
      attnU32[1] = numKeyValueHeads;
      attnU32[2] = lHeadDim;
      attnU32[3] = win;
      attnF32[4] = attnScale;
      const attnStaticBuf = uploadUniform(attnU32);

      const attnBg = device.createBindGroup({
        layout: attnPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: attnStaticBuf } },
          { binding: 1, resource: { buffer: this.stepUniformBuf } },
          { binding: 2, resource: { buffer: qBuf } },
          { binding: 3, resource: { buffer: kCacheBuf } },
          { binding: 4, resource: { buffer: vCacheBuf } },
          { binding: 5, resource: { buffer: attnOutBuf } },
        ],
      });
      const attnBatchBg =
        attnBatchPipe && batchStepUniformBuf && qBatchBuf && attnOutBatchBuf
          ? device.createBindGroup({
              layout: attnBatchPipe.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: attnStaticBuf } },
                { binding: 1, resource: { buffer: batchStepUniformBuf } },
                { binding: 2, resource: { buffer: qBatchBuf } },
                { binding: 3, resource: { buffer: kCacheBuf } },
                { binding: 4, resource: { buffer: vCacheBuf } },
                { binding: 5, resource: { buffer: attnOutBatchBuf } },
              ],
            })
          : undefined;

      const qRes = makeMatVecBg(layer.qProj, qBuf, qBatchBuf, false, layer.qBias);
      layerOps += countOps(layer.qProj);

      let kBg: unknown | undefined;
      let kBatchBg: unknown | undefined;
      let vBg: unknown | undefined;
      let vBatchBg: unknown | undefined;
      let kRows = 0;
      let vRows = 0;
      if (!isKvShared) {
        const kRes = makeMatVecBg(layer.kProj!, kBuf, kBatchBuf, false, layer.kBias);
        kBg = kRes.bg;
        kBatchBg = kRes.batchBg;
        kRows = layer.kProj!.rows;
        layerOps += countOps(layer.kProj!);

        if (layer.kEqV || !layer.vProj) {
          // Reuse kProj GPU buffers directly to populate vBuf with 0 extra VRAM
          const pBuf = uploadUniform(
            new Uint32Array([layer.kProj!.rows, layer.kProj!.blocksPerRow, layer.kProj!.numPlanes, 0])
          );
          vBg = device.createBindGroup({
            layout: matvecPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: pBuf } },
              { binding: 1, resource: { buffer: kRes.bitsBuf } },
              { binding: 2, resource: { buffer: kRes.scalesBuf } },
              { binding: 3, resource: { buffer: actPlanesBuf } },
              { binding: 4, resource: { buffer: actScalesBuf } },
              { binding: 5, resource: { buffer: dummyBiasBuf } },
              { binding: 6, resource: { buffer: vBuf } },
            ],
          });
          if (matvecBatchPipe && vBatchBuf && actPlanesBatchBuf && actScalesBatchBuf && batchStepUniformBuf) {
            vBatchBg = device.createBindGroup({
              layout: matvecBatchPipe.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: pBuf } },
                { binding: 1, resource: { buffer: kRes.bitsBuf } },
                { binding: 2, resource: { buffer: kRes.scalesBuf } },
                { binding: 3, resource: { buffer: actPlanesBatchBuf } },
                { binding: 4, resource: { buffer: actScalesBatchBuf } },
                { binding: 5, resource: { buffer: dummyBiasBuf } },
                { binding: 6, resource: { buffer: vBatchBuf } },
                { binding: 7, resource: { buffer: batchStepUniformBuf } },
              ],
            });
          }
          vRows = layer.kProj!.rows;
          layerOps += countOps(layer.kProj!);
        } else {
          const vRes = makeMatVecBg(layer.vProj, vBuf, vBatchBuf, false, layer.vBias);
          vBg = vRes.bg;
          vBatchBg = vRes.batchBg;
          vRows = layer.vProj.rows;
          layerOps += countOps(layer.vProj);
        }
      }

      const qNormRes = layer.qNorm
        ? makeHeadNormBg(numAttentionHeads, lHeadDim, qBuf, qBatchBuf, layer.qNorm)
        : undefined;
      const kNormRes =
        !isKvShared && layer.kNorm
          ? makeHeadNormBg(numKeyValueHeads, lHeadDim, kBuf, kBatchBuf, layer.kNorm)
          : undefined;
      const vNormRes =
        !isKvShared && layer.vNormUnscaled
          ? makeHeadNormBg(numKeyValueHeads, lHeadDim, vBuf, vBatchBuf, undefined)
          : undefined;

      const oRes = makeMatVecBg(
        layer.oProj,
        isFourNorm ? xb2Buf : this.xBuf,
        isFourNorm ? xb2BatchBuf : xBatchBuf,
        !isFourNorm
      );
      layerOps += countOps(layer.oProj);
      const postAttnResObj = isFourNorm ? makeResNormAddBg(layer.postAttnNorm, 1.0) : undefined;

      let pleGateBg: unknown | undefined;
      let pleGateBatchBg: unknown | undefined;
      let pleGateActBg: unknown | undefined;
      let pleGateActBatchBg: unknown | undefined;
      let pleProjBg: unknown | undefined;
      let pleProjBatchBg: unknown | undefined;
      let postPleResObj: { bg: unknown; batchBg: unknown | undefined } | undefined;
      let pleGateRows = 0;
      let pleProjRows = 0;
      if (hasPle) {
        const pgRes = makeMatVecBg(layer.perLayerInputGate!, pleGateBuf!, pleGateBatchBuf, false);
        pleGateBg = pgRes.bg;
        pleGateBatchBg = pgRes.batchBg;
        pleGateRows = layer.perLayerInputGate!.rows;
        layerOps += countOps(layer.perLayerInputGate!);

        const pgActParams = uploadUniform(new Uint32Array([pleDim, l * pleDim, 0, 0]));
        pleGateActBg = device.createBindGroup({
          layout: pleGatePipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: pgActParams } },
            { binding: 1, resource: { buffer: pleGateBuf! } },
            { binding: 2, resource: { buffer: pleProjBuf! } },
          ],
        });
        if (pleGateBatchPipe && pleGateBatchBuf && pleProjBatchBuf) {
          const pgBatchActParams = uploadUniform(new Uint32Array([pleDim, l, numLayers, 0]));
          pleGateActBatchBg = device.createBindGroup({
            layout: pleGateBatchPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: pgBatchActParams } },
              { binding: 1, resource: { buffer: pleGateBatchBuf } },
              { binding: 2, resource: { buffer: pleProjBatchBuf } },
            ],
          });
        }

        const ppRes = makeMatVecBg(layer.perLayerProjection!, xb2Buf, xb2BatchBuf, false);
        pleProjBg = ppRes.bg;
        pleProjBatchBg = ppRes.batchBg;
        pleProjRows = layer.perLayerProjection!.rows;
        layerOps += countOps(layer.perLayerProjection!);

        postPleResObj = makeResNormAddBg(layer.postPerLayerInputNorm, layerScalar);
      }

      const ropeDispatchGroups = Math.ceil((numAttentionHeads * (lHeadDim >> 1)) / 64);
      const quantAttnOutBg = isGlobal ? quantGlobalQDimBg : quantSlideQDimBg;
      const quantAttnOutBatchBg = isGlobal ? quantGlobalQDimBatchBg : quantSlideQDimBatchBg;
      const quantAttnOutGroups = Math.ceil((isGlobal ? globalQDimBlocks : slideQDimBlocks) / 64);

      if (layer.experts && layer.experts.length > 0 && layer.routerWeight) {
        // UOR4 v2 Sparse 4D Hopf-Routed Ternary MoE: stack all E experts into 3 contiguous GPU buffers
        const numE = layer.experts.length;
        const topK = Math.min(this.config.numExpertsPerToken ?? 2, numE, 8);
        const firstE = layer.experts[0];

        const stackExperts = (
          mats: readonly TernaryBitPlaneMatrix[],
          outBuf: GpuBufferLike,
          addWeightedResidual: boolean
        ): unknown[] => {
          const perBits = mats[0].packedBits.length;
          const perScales = mats[0].blockScales.length;
          const allBits = new Uint32Array(numE * perBits);
          const allScales = new Float32Array(numE * perScales);
          for (let e = 0; e < numE; e++) {
            allBits.set(mats[e].packedBits, e * perBits);
            allScales.set(mats[e].blockScales, e * perScales);
          }
          const bitsBuf = uploadStorage(allBits);
          const scalesBuf = uploadStorage(packFloat32ScalesToFp16U32(allScales));
          const bgs: unknown[] = [];
          for (let slot = 0; slot < topK; slot++) {
            const flags = (addWeightedResidual ? 1 : 0) | ((slot & 255) << 8);
            const pBuf = uploadUniform(
              new Uint32Array([mats[0].rows, mats[0].blocksPerRow, mats[0].numPlanes, flags])
            );
            bgs.push(
              device.createBindGroup({
                layout: moeMatvecPipe.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: pBuf } },
                  { binding: 1, resource: { buffer: bitsBuf } },
                  { binding: 2, resource: { buffer: scalesBuf } },
                  { binding: 3, resource: { buffer: actPlanesBuf } },
                  { binding: 4, resource: { buffer: actScalesBuf } },
                  { binding: 5, resource: { buffer: moeTopKIdxBuf } },
                  { binding: 6, resource: { buffer: moeTopKWeightsBuf } },
                  { binding: 7, resource: { buffer: outBuf } },
                ],
              })
            );
          }
          return bgs;
        };

        const routerParamsBuf = uploadUniform(new Uint32Array([hiddenSize, numE, topK, 0]));
        const routerWBuf = uploadStorage(layer.routerWeight);
        const hopfBiasBuf = uploadStorage(layer.hopfPhaseBias ?? new Float32Array(numE * 4));
        const moeRouterBg = device.createBindGroup({
          layout: moeRouterPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: routerParamsBuf } },
            { binding: 1, resource: { buffer: this.hopfQuatBuf } },
            { binding: 2, resource: { buffer: xbBuf } },
            { binding: 3, resource: { buffer: routerWBuf } },
            { binding: 4, resource: { buffer: hopfBiasBuf } },
            { binding: 5, resource: { buffer: moeTopKIdxBuf } },
            { binding: 6, resource: { buffer: moeTopKWeightsBuf } },
          ],
        });

        const moeGateBgs = stackExperts(
          layer.experts.map((ex) => ex.gateProj),
          gateBuf,
          false
        );
        const moeUpBgs = stackExperts(
          layer.experts.map((ex) => ex.upProj),
          upBuf,
          false
        );
        const moeDownBgs = stackExperts(
          layer.experts.map((ex) => ex.downProj),
          this.xBuf,
          true
        );

        layerOps +=
          topK *
          (countOps(firstE.gateProj) + countOps(firstE.upProj) + countOps(firstE.downProj));

        this.layers.push({
          inNormBg,
          inNormQuantBg: inNormQuant.bg,
          qBg: qRes.bg,
          kBg,
          vBg,
          qNormBg: qNormRes?.bg,
          kNormBg: kNormRes?.bg,
          vNormBg: vNormRes?.bg,
          isKvShared,
          isGlobalLayer: isGlobal,
          isFourNorm,
          ropeDispatchGroups,
          quantAttnOutBg,
          quantAttnOutGroups,
          ropeKvBg,
          attnBg,
          oBg: oRes.bg,
          postAttnResBg: postAttnResObj?.bg,
          postNormBg,
          pleGateBg,
          pleGateActBg,
          pleProjBg,
          postPleResBg: postPleResObj?.bg,
          isMoe: true,
          moeRouterBg,
          moeGateBgs,
          moeUpBgs,
          moeDownBgs,
          moeTopK: topK,
          qRows: layer.qProj.rows,
          kRows,
          vRows,
          oRows: layer.oProj.rows,
          gateRows: firstE.gateProj.rows,
          upRows: firstE.upProj.rows,
          downRows: firstE.downProj.rows,
          pleGateRows,
          pleProjRows,
        });
      } else {
        const gateProj = layer.gateProj!;
        const upProj = layer.upProj!;
        const downProj = layer.downProj!;
        const usePostFfnRes = Boolean(
          layer.postFeedforwardNorm || (!hasPle && layerScalar !== 1.0)
        );
        const gateRes = makeMatVecBg(gateProj, gateBuf, gateBatchBuf, false);
        const upRes = makeMatVecBg(upProj, upBuf, upBatchBuf, false);
        const downRes = makeMatVecBg(
          downProj,
          usePostFfnRes ? xb2Buf : this.xBuf,
          usePostFfnRes ? xb2BatchBuf : xBatchBuf,
          !usePostFfnRes
        );
        const postFfnResObj = usePostFfnRes
          ? makeResNormAddBg(layer.postFeedforwardNorm, hasPle ? 1.0 : layerScalar)
          : undefined;

        layerOps += countOps(gateProj) + countOps(upProj) + countOps(downProj);

        this.layers.push({
          inNormBg,
          inNormQuantBg: inNormQuant.bg,
          qBg: qRes.bg,
          kBg,
          vBg,
          qNormBg: qNormRes?.bg,
          kNormBg: kNormRes?.bg,
          vNormBg: vNormRes?.bg,
          isKvShared,
          isGlobalLayer: isGlobal,
          isFourNorm,
          ropeDispatchGroups,
          quantAttnOutBg,
          quantAttnOutGroups,
          ropeKvBg,
          attnBg,
          oBg: oRes.bg,
          postAttnResBg: postAttnResObj?.bg,
          postNormBg,
          postNormQuantBg: postNormQuant?.bg,
          postFfnResBg: postFfnResObj?.bg,
          pleGateBg,
          pleGateActBg,
          pleProjBg,
          postPleResBg: postPleResObj?.bg,
          isMoe: false,
          gateBg: gateRes.bg,
          upBg: upRes.bg,
          downBg: downRes.bg,
          qRows: layer.qProj.rows,
          kRows,
          vRows,
          oRows: layer.oProj.rows,
          gateRows: gateProj.rows,
          upRows: upProj.rows,
          downRows: downProj.rows,
          pleGateRows,
          pleProjRows,
          batch:
            this.hasBatchSupport &&
            inNormBatchBg &&
            inNormQuant.batchBg &&
            qRes.batchBg &&
            ropeKvBatchBg &&
            attnBatchBg &&
            quantAttnOutBatchBg &&
            oRes.batchBg &&
            postNormBatchBg &&
            postNormQuant?.batchBg &&
            gateRes.batchBg &&
            upRes.batchBg &&
            downRes.batchBg
              ? {
                  inNormBg: inNormBatchBg,
                  inNormQuantBg: inNormQuant.batchBg,
                  qBg: qRes.batchBg,
                  kBg: kBatchBg,
                  vBg: vBatchBg,
                  qNormBg: qNormRes?.batchBg,
                  kNormBg: kNormRes?.batchBg,
                  vNormBg: vNormRes?.batchBg,
                  ropeKvBg: ropeKvBatchBg,
                  attnBg: attnBatchBg,
                  quantAttnOutBg: quantAttnOutBatchBg,
                  oBg: oRes.batchBg,
                  postAttnResBg: postAttnResObj?.batchBg,
                  postNormBg: postNormBatchBg,
                  postNormQuantBg: postNormQuant.batchBg,
                  gateBg: gateRes.batchBg,
                  upBg: upRes.batchBg,
                  downBg: downRes.batchBg,
                  postFfnResBg: postFfnResObj?.batchBg,
                  pleGateBg: pleGateBatchBg,
                  pleGateActBg: pleGateActBatchBg,
                  pleProjBg: pleProjBatchBg,
                  postPleResBg: postPleResObj?.batchBg,
                }
              : undefined,
        });
      }
    }

    // Final Norm + LM Head
    const finalNormW = uploadStorage(checkpoint.finalNorm);
    const finalNormQuant = makeRmsQuantBg(finalNormW);
    this.finalNormQuantBg = finalNormQuant.bg;
    this.finalNormQuantBatchBg = finalNormQuant.batchBg;
    this.finalNormBg = device.createBindGroup({
      layout: rmsPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: rmsParamsBuf } },
        { binding: 1, resource: { buffer: this.xBuf } },
        { binding: 2, resource: { buffer: finalNormW } },
        { binding: 3, resource: { buffer: xbBuf } },
      ],
    });
    this.finalNormBatchBg =
      rmsBatchPipe && xBatchBuf && xbBatchBuf
        ? device.createBindGroup({
            layout: rmsBatchPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: rmsParamsBuf } },
              { binding: 1, resource: { buffer: xBatchBuf } },
              { binding: 2, resource: { buffer: finalNormW } },
              { binding: 3, resource: { buffer: xbBatchBuf } },
            ],
          })
        : null;

    const headMat = checkpoint.lmHead ?? checkpoint.embedTokens;
    const lmHeadRes = makeMatVecBg(headMat, this.logitsBuf, logitsBatchBuf, false);
    this.lmHeadBg = lmHeadRes.bg;
    this.lmHeadBatchBg = lmHeadRes.batchBg ?? null;
    this.perTokenPopcountOps = layerOps;
    this.lmHeadPopcountOps = countOps(headMat);
  }

  /**
   * Attempt to initialize the WebGPU Z/256Z compute engine.
   * Returns `null` cleanly if WebGPU is unavailable, device limits are too small, or validation fails.
   */
  static async create(
    checkpoint: ConvertedUorR4Checkpoint,
    maxCacheLen = 1024
  ): Promise<WebGpuTernaryEngine | null> {
    if (typeof navigator === 'undefined') return null;
    const gpu = (navigator as unknown as { gpu?: NavigatorGpuLike }).gpu;
    if (!gpu) return null;

    try {
      const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return null;

      const headMat = checkpoint.lmHead ?? checkpoint.embedTokens;
      const largestBufNeeded = Math.max(
        headMat.packedBits.byteLength,
        Math.ceil(headMat.blockScales.length / 2) * 4,
        checkpoint.config.vocabSize * 4 * MAX_SPEC_BATCH
      );
      if (largestBufNeeded > adapter.limits.maxStorageBufferBindingSize) {
        return null;
      }

      const maxStorage = Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 * 1024 * 1024);
      const maxBuf = Math.min(adapter.limits.maxBufferSize, 2048 * 1024 * 1024);
      const wantsSubgroups = Boolean(
        adapter.features?.has('subgroups') &&
          Number(adapter.info?.subgroupMinSize ?? adapter.limits.minSubgroupSize ?? 0) >= 16
      );
      const subgroupAttempts = wantsSubgroups ? [true, false] : [false];

      for (const trySubgroups of subgroupAttempts) {
        let device: GpuDeviceLike | null = null;
        try {
          device = await adapter.requestDevice({
            ...(trySubgroups ? { requiredFeatures: ['subgroups'] } : {}),
            requiredLimits: {
              maxStorageBufferBindingSize: maxStorage,
              maxBufferSize: maxBuf,
            },
          });
        } catch {
          device = null;
        }
        if (!device) continue;

        if (
          Math.ceil(checkpoint.config.vocabSize / MATVEC_ROWS_PER_WG) >
          device.limits.maxComputeWorkgroupsPerDimension
        ) {
          device.destroy();
          return null;
        }

        device.pushErrorScope('validation');
        device.pushErrorScope('out-of-memory');

        const engine = new WebGpuTernaryEngine(device, checkpoint, maxCacheLen, trySubgroups);

        await device.queue.onSubmittedWorkDone();
        const oomErr = await device.popErrorScope();
        const valErr = await device.popErrorScope();
        if (!oomErr && !valErr) {
          return engine;
        }
        console.warn('[WebGpuTernaryEngine] validation/OOM error:', {
          trySubgroups,
          valErr: valErr?.message,
          oomErr: oomErr?.message,
        });
        engine.dispose();
        if (oomErr && !trySubgroups) {
          return null;
        }
      }

      return null;
    } catch {
      return null;
    }
  }

  /**
   * Flush and await currently submitted GPU compute commands so long prompt prefills
   * yield periodically to the browser's GPU compositor (preventing multi-second UI freezes).
   */
  async syncQueue(): Promise<void> {
    if (this.disposed) return;
    await this.device.queue.onSubmittedWorkDone();
  }

  /**
   * Snapshot the first `prefixLen` KV-cache positions of every non-shared layer in VRAM via a single
   * GPU-to-GPU copy command (<0.2 ms) so new chats & regenerations restore the prewarmed system prompt
   * with 0 ms prefill!
   */
  savePrefixSnapshot(prefixLen: number): void {
    if (this.disposed || prefixLen <= 0 || this.kvLayerMeta.length === 0) return;
    const safeLen = Math.min(prefixLen, this.maxCacheLen);

    // Reallocate snapshot buffers only if we don't have them or need more capacity
    if (
      this.kvSnapshotMeta.length !== this.kvLayerMeta.length ||
      this.kvSnapshotMeta[0].capPos < safeLen
    ) {
      for (const snap of this.kvSnapshotMeta) {
        try {
          snap.kSnap.destroy();
          snap.vSnap.destroy();
        } catch {
          // ignore
        }
      }
      this.kvSnapshotMeta = this.kvLayerMeta.map((meta) => {
        const byteSize = Math.max(16, (safeLen * meta.bytesPerPos + 15) & ~15);
        const kSnap = this.device.createBuffer({
          size: byteSize,
          usage: GPU_USAGE.COPY_DST | GPU_USAGE.COPY_SRC,
        });
        const vSnap = this.device.createBuffer({
          size: byteSize,
          usage: GPU_USAGE.COPY_DST | GPU_USAGE.COPY_SRC,
        });
        return { kSnap, vSnap, capPos: safeLen };
      });
    }

    const encoder = this.device.createCommandEncoder();
    for (let i = 0; i < this.kvLayerMeta.length; i++) {
      const meta = this.kvLayerMeta[i];
      const snap = this.kvSnapshotMeta[i];
      const copyBytes = safeLen * meta.bytesPerPos;
      encoder.copyBufferToBuffer(meta.kBuf, 0, snap.kSnap, 0, copyBytes);
      encoder.copyBufferToBuffer(meta.vBuf, 0, snap.vSnap, 0, copyBytes);
    }
    this.device.queue.submit([encoder.finish()]);
    this.snapshotPrefixLen = safeLen;
  }

  /**
   * Restore the snapshotted system-prompt KV cache directly in VRAM via GPU-to-GPU copy (<0.2 ms).
   * Returns the number of restored prefix tokens, or 0 if no snapshot exists.
   */
  restorePrefixSnapshot(): number {
    if (
      this.disposed ||
      this.snapshotPrefixLen <= 0 ||
      this.kvSnapshotMeta.length !== this.kvLayerMeta.length
    ) {
      return 0;
    }
    const encoder = this.device.createCommandEncoder();
    for (let i = 0; i < this.kvLayerMeta.length; i++) {
      const meta = this.kvLayerMeta[i];
      const snap = this.kvSnapshotMeta[i];
      const copyBytes = this.snapshotPrefixLen * meta.bytesPerPos;
      encoder.copyBufferToBuffer(snap.kSnap, 0, meta.kBuf, 0, copyBytes);
      encoder.copyBufferToBuffer(snap.vSnap, 0, meta.vBuf, 0, copyBytes);
    }
    this.device.queue.submit([encoder.finish()]);
    return this.snapshotPrefixLen;
  }

  /**
   * Run a full single-token forward pass across all layers on GPU in ONE `queue.submit()`.
   * When `computeLogits` is false (prompt prefill tokens), submits asynchronously with zero GPU stall!
   */
  async forwardToken(
    embeddingVec: Float32Array,
    pos: number,
    computeLogits: boolean,
    useSparsemax: boolean,
    outLogits?: Float32Array,
    hopfQuat?: readonly [number, number, number, number],
    pleTokVec?: Float32Array
  ): Promise<number> {
    if (this.disposed) throw new Error('WebGpuTernaryEngine has been disposed');

    const safePos = Math.min(pos, this.maxCacheLen - 1);
    this.device.queue.writeBuffer(this.xBuf, 0, embeddingVec);

    if (pleTokVec && this.pleTokBuf) {
      this.device.queue.writeBuffer(this.pleTokBuf, 0, pleTokVec);
    }

    this.stepUniformStaging[0] = safePos;
    this.stepUniformStaging[1] = safePos + 1;
    this.stepUniformStaging[2] = useSparsemax ? 1 : 0;
    this.stepUniformStaging[3] = 0;
    this.device.queue.writeBuffer(this.stepUniformBuf, 0, this.stepUniformStaging);

    if (hopfQuat) {
      this.hopfQuatStaging[0] = hopfQuat[0];
      this.hopfQuatStaging[1] = hopfQuat[1];
      this.hopfQuatStaging[2] = hopfQuat[2];
      this.hopfQuatStaging[3] = hopfQuat[3];
      this.device.queue.writeBuffer(this.hopfQuatBuf, 0, this.hopfQuatStaging);
    }

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();

    const qHiddenGroups = Math.ceil(this.hiddenBlocks / 64);
    const qInterGroups = Math.ceil(this.interBlocks / 64);
    const qPleGroups = Math.max(1, Math.ceil(this.pleBlocks / 64));
    const pleActGroups = Math.max(1, Math.ceil(this.pleDim / 64));
    const numHeads = this.config.numAttentionHeads;
    const numKvHeads = this.config.numKeyValueHeads;

    // 0. Gemma-4 Per-Layer Embeddings (PLE): project xBuf -> pleProjBuf & combine with 1-row pleTokBuf
    if (this.pleModelProjBg && this.pleCombineBg && pleTokVec) {
      pass.setPipeline(this.quantizePipeline);
      pass.setBindGroup(0, this.quantXBg);
      pass.dispatchWorkgroups(qHiddenGroups);

      pass.setPipeline(this.matvecPipeline);
      pass.setBindGroup(0, this.pleModelProjBg);
      pass.dispatchWorkgroups(Math.ceil(this.pleModelProjRows / MATVEC_ROWS_PER_WG));

      pass.setPipeline(this.pleCombinePipeline);
      pass.setBindGroup(0, this.pleCombineBg);
      pass.dispatchWorkgroups(this.layers.length);
    }

    for (let l = 0; l < this.layers.length; l++) {
      const layer = this.layers[l];

      // 1. Pre-attention RMSNorm + Quantize xb -> Z/256Z 4-bit planes (fused)
      pass.setPipeline(this.rmsNormQuantizePipeline);
      pass.setBindGroup(0, layer.inNormQuantBg);
      pass.dispatchWorkgroups(1);

      // 2. Q, (and K, V on non-KV-shared layers) via hardware GPU `countOneBits()`
      pass.setPipeline(this.matvecPipeline);
      pass.setBindGroup(0, layer.qBg);
      pass.dispatchWorkgroups(Math.ceil(layer.qRows / MATVEC_ROWS_PER_WG));

      if (!layer.isKvShared && layer.kBg && layer.vBg) {
        pass.setBindGroup(0, layer.kBg);
        pass.dispatchWorkgroups(Math.ceil(layer.kRows / MATVEC_ROWS_PER_WG));

        pass.setBindGroup(0, layer.vBg);
        pass.dispatchWorkgroups(Math.ceil(layer.vRows / MATVEC_ROWS_PER_WG));
      }

      // 2b. Optional Gemma-4 per-head Q/K/V RMSNorm
      if (layer.qNormBg || layer.kNormBg || layer.vNormBg) {
        pass.setPipeline(this.headNormPipeline);
        if (layer.qNormBg) {
          pass.setBindGroup(0, layer.qNormBg);
          pass.dispatchWorkgroups(numHeads);
        }
        if (layer.kNormBg) {
          pass.setBindGroup(0, layer.kNormBg);
          pass.dispatchWorkgroups(numKvHeads);
        }
        if (layer.vNormBg) {
          pass.setBindGroup(0, layer.vNormBg);
          pass.dispatchWorkgroups(numKvHeads);
        }
      }

      // 3. Half-split RoPE (sliding or global proportional) + KV Cache write
      pass.setPipeline(this.ropeKvPipeline);
      pass.setBindGroup(0, layer.ropeKvBg);
      pass.dispatchWorkgroups(layer.ropeDispatchGroups);

      // 4. Q15 Tsallis-16 Sparse GQA Attention (0 Softmax) + Sliding Window
      pass.setPipeline(this.attnPipeline);
      pass.setBindGroup(0, layer.attnBg);
      pass.dispatchWorkgroups(numHeads);

      // 5. Quantize attnOut -> Z/256Z planes + O-proj (+ Gemma-4 post-attn norm residual add)
      pass.setPipeline(this.quantizePipeline);
      pass.setBindGroup(0, layer.quantAttnOutBg);
      pass.dispatchWorkgroups(layer.quantAttnOutGroups);

      pass.setPipeline(this.matvecPipeline);
      pass.setBindGroup(0, layer.oBg);
      pass.dispatchWorkgroups(Math.ceil(layer.oRows / MATVEC_ROWS_PER_WG));

      if (layer.postAttnResBg) {
        pass.setPipeline(this.residualNormAddPipeline);
        pass.setBindGroup(0, layer.postAttnResBg);
        pass.dispatchWorkgroups(1);
      }

      if (layer.isMoe && layer.moeRouterBg && layer.moeGateBgs && layer.moeUpBgs && layer.moeDownBgs) {
        // 6-MoE. Pre-FFN RMSNorm to xbBuf for Hopf router + Sparse Ternary MoE
        pass.setPipeline(this.rmsNormPipeline);
        pass.setBindGroup(0, layer.postNormBg);
        pass.dispatchWorkgroups(1);

        pass.setPipeline(this.moeRouterPipeline);
        pass.setBindGroup(0, layer.moeRouterBg);
        pass.dispatchWorkgroups(1);

        const topK = layer.moeTopK ?? 2;
        for (let k = 0; k < topK; k++) {
          pass.setPipeline(this.quantizePipeline);
          pass.setBindGroup(0, this.quantHiddenBg);
          pass.dispatchWorkgroups(qHiddenGroups);

          pass.setPipeline(this.moeMatvecPipeline);
          pass.setBindGroup(0, layer.moeGateBgs[k]);
          pass.dispatchWorkgroups(Math.ceil(layer.gateRows / 64));

          pass.setBindGroup(0, layer.moeUpBgs[k]);
          pass.dispatchWorkgroups(Math.ceil(layer.upRows / 64));

          pass.setPipeline(this.swigluPipeline);
          pass.setBindGroup(0, this.swigluBg);
          pass.dispatchWorkgroups(this.swigluDispatchGroups);

          pass.setPipeline(this.quantizePipeline);
          pass.setBindGroup(0, this.quantInterBg);
          pass.dispatchWorkgroups(qInterGroups);

          pass.setPipeline(this.moeMatvecPipeline);
          pass.setBindGroup(0, layer.moeDownBgs[k]);
          pass.dispatchWorkgroups(Math.ceil(layer.downRows / 64));
        }
      } else {
        // 6-Dense & 7-Dense. Fused Pre-FFN RMSNorm+Quantize -> Gate + Up -> Fused SwiGLU/GeGLU+Quantize -> Down
        pass.setPipeline(this.rmsNormQuantizePipeline);
        pass.setBindGroup(0, layer.postNormQuantBg!);
        pass.dispatchWorkgroups(1);

        pass.setPipeline(this.matvecPipeline);
        pass.setBindGroup(0, layer.gateBg);
        pass.dispatchWorkgroups(Math.ceil(layer.gateRows / MATVEC_ROWS_PER_WG));

        pass.setBindGroup(0, layer.upBg);
        pass.dispatchWorkgroups(Math.ceil(layer.upRows / MATVEC_ROWS_PER_WG));

        pass.setPipeline(this.swigluQuantizePipeline);
        pass.setBindGroup(0, this.swigluQuantizeBg);
        pass.dispatchWorkgroups(qInterGroups);

        pass.setPipeline(this.matvecPipeline);
        pass.setBindGroup(0, layer.downBg);
        pass.dispatchWorkgroups(Math.ceil(layer.downRows / MATVEC_ROWS_PER_WG));

        if (layer.postFfnResBg) {
          pass.setPipeline(this.residualNormAddPipeline);
          pass.setBindGroup(0, layer.postFfnResBg);
          pass.dispatchWorkgroups(1);
        }
      }

      // 8. Gemma-4 Per-Layer Embedding (PLE) residual gate + projection + layerScalar
      if (layer.pleGateBg && layer.pleGateActBg && layer.pleProjBg && layer.postPleResBg && this.quantPleBg) {
        pass.setPipeline(this.quantizePipeline);
        pass.setBindGroup(0, this.quantXBg);
        pass.dispatchWorkgroups(qHiddenGroups);

        pass.setPipeline(this.matvecPipeline);
        pass.setBindGroup(0, layer.pleGateBg);
        pass.dispatchWorkgroups(Math.ceil(layer.pleGateRows / MATVEC_ROWS_PER_WG));

        pass.setPipeline(this.pleGatePipeline);
        pass.setBindGroup(0, layer.pleGateActBg);
        pass.dispatchWorkgroups(pleActGroups);

        pass.setPipeline(this.quantizePipeline);
        pass.setBindGroup(0, this.quantPleBg);
        pass.dispatchWorkgroups(qPleGroups);

        pass.setPipeline(this.matvecPipeline);
        pass.setBindGroup(0, layer.pleProjBg);
        pass.dispatchWorkgroups(Math.ceil(layer.pleProjRows / MATVEC_ROWS_PER_WG));

        pass.setPipeline(this.residualNormAddPipeline);
        pass.setBindGroup(0, layer.postPleResBg);
        pass.dispatchWorkgroups(1);
      }
    }

    if (computeLogits) {
      // Fused Final RMSNorm+Quantize + LM Head via hardware GPU `countOneBits()`
      pass.setPipeline(this.rmsNormQuantizePipeline);
      pass.setBindGroup(0, this.finalNormQuantBg);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.matvecPipeline);
      pass.setBindGroup(0, this.lmHeadBg);
      pass.dispatchWorkgroups(this.lmHeadDispatchGroups);

      if (!outLogits) {
        // Skip copying full logits if caller didn't request them
      }
    }

    pass.end();

    if (computeLogits && outLogits) {
      encoder.copyBufferToBuffer(
        this.logitsBuf,
        0,
        this.logitsReadbackBuf,
        0,
        this.config.vocabSize * 4
      );
    }

    this.device.queue.submit([encoder.finish()]);

    if (computeLogits && outLogits) {
      await this.logitsReadbackBuf.mapAsync(GPU_MAP_READ, 0, this.config.vocabSize * 4);
      const mapped = new Float32Array(
        this.logitsReadbackBuf.getMappedRange(0, this.config.vocabSize * 4)
      );
      outLogits.set(mapped);
      this.logitsReadbackBuf.unmap();
    }

    return this.perTokenPopcountOps + (computeLogits ? this.lmHeadPopcountOps : 0);
  }

  /**
   * Single-token forward pass with GPU-side Top-64 reduction:
   * Reads back ONLY 512 bytes instead of 600 KB - 1.05 MB of full vocabulary logits (~2,000x smaller!),
   * with Gemma-4 finalLogitSoftcapping applied directly on the GPU.
   */
  async forwardTokenTopK(
    embeddingVec: Float32Array,
    pos: number,
    useSparsemax: boolean,
    hopfQuat?: readonly [number, number, number, number],
    pleTokVec?: Float32Array
  ): Promise<{ topK: GpuTopKRow; popcountOps: number }> {
    if (this.disposed) throw new Error('WebGpuTernaryEngine has been disposed');

    const safePos = Math.min(pos, this.maxCacheLen - 1);
    this.device.queue.writeBuffer(this.xBuf, 0, embeddingVec);
    if (pleTokVec && this.pleTokBuf) {
      this.device.queue.writeBuffer(this.pleTokBuf, 0, pleTokVec);
    }
    this.stepUniformStaging[0] = safePos;
    this.stepUniformStaging[1] = safePos + 1;
    this.stepUniformStaging[2] = useSparsemax ? 1 : 0;
    this.stepUniformStaging[3] = 0;
    this.device.queue.writeBuffer(this.stepUniformBuf, 0, this.stepUniformStaging);
    if (hopfQuat) {
      this.hopfQuatStaging[0] = hopfQuat[0];
      this.hopfQuatStaging[1] = hopfQuat[1];
      this.hopfQuatStaging[2] = hopfQuat[2];
      this.hopfQuatStaging[3] = hopfQuat[3];
      this.device.queue.writeBuffer(this.hopfQuatBuf, 0, this.hopfQuatStaging);
    }

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    const qHiddenGroups = Math.ceil(this.hiddenBlocks / 64);
    const qInterGroups = Math.ceil(this.interBlocks / 64);
    const qPleGroups = Math.max(1, Math.ceil(this.pleBlocks / 64));
    const pleActGroups = Math.max(1, Math.ceil(this.pleDim / 64));

    if (this.pleModelProjBg && this.pleCombineBg && pleTokVec) {
      pass.setPipeline(this.quantizePipeline);
      pass.setBindGroup(0, this.quantXBg);
      pass.dispatchWorkgroups(qHiddenGroups);

      pass.setPipeline(this.matvecPipeline);
      pass.setBindGroup(0, this.pleModelProjBg);
      pass.dispatchWorkgroups(Math.ceil(this.pleModelProjRows / MATVEC_ROWS_PER_WG));

      pass.setPipeline(this.pleCombinePipeline);
      pass.setBindGroup(0, this.pleCombineBg);
      pass.dispatchWorkgroups(this.layers.length);
    }

    for (let l = 0; l < this.layers.length; l++) {
      const layer = this.layers[l];
      pass.setPipeline(this.rmsNormQuantizePipeline);
      pass.setBindGroup(0, layer.inNormQuantBg);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.matvecPipeline);
      pass.setBindGroup(0, layer.qBg);
      pass.dispatchWorkgroups(Math.ceil(layer.qRows / MATVEC_ROWS_PER_WG));
      if (!layer.isKvShared && layer.kBg && layer.vBg) {
        pass.setBindGroup(0, layer.kBg);
        pass.dispatchWorkgroups(Math.ceil(layer.kRows / MATVEC_ROWS_PER_WG));
        pass.setBindGroup(0, layer.vBg);
        pass.dispatchWorkgroups(Math.ceil(layer.vRows / MATVEC_ROWS_PER_WG));
      }

      if (layer.qNormBg || layer.kNormBg || layer.vNormBg) {
        pass.setPipeline(this.headNormPipeline);
        if (layer.qNormBg) {
          pass.setBindGroup(0, layer.qNormBg);
          pass.dispatchWorkgroups(this.config.numAttentionHeads);
        }
        if (layer.kNormBg) {
          pass.setBindGroup(0, layer.kNormBg);
          pass.dispatchWorkgroups(this.config.numKeyValueHeads);
        }
        if (layer.vNormBg) {
          pass.setBindGroup(0, layer.vNormBg);
          pass.dispatchWorkgroups(this.config.numKeyValueHeads);
        }
      }

      pass.setPipeline(this.ropeKvPipeline);
      pass.setBindGroup(0, layer.ropeKvBg);
      pass.dispatchWorkgroups(layer.ropeDispatchGroups);

      pass.setPipeline(this.attnPipeline);
      pass.setBindGroup(0, layer.attnBg);
      pass.dispatchWorkgroups(this.config.numAttentionHeads);

      pass.setPipeline(this.quantizePipeline);
      pass.setBindGroup(0, layer.quantAttnOutBg);
      pass.dispatchWorkgroups(layer.quantAttnOutGroups);

      pass.setPipeline(this.matvecPipeline);
      pass.setBindGroup(0, layer.oBg);
      pass.dispatchWorkgroups(Math.ceil(layer.oRows / MATVEC_ROWS_PER_WG));

      if (layer.postAttnResBg) {
        pass.setPipeline(this.residualNormAddPipeline);
        pass.setBindGroup(0, layer.postAttnResBg);
        pass.dispatchWorkgroups(1);
      }

      if (layer.isMoe && layer.moeRouterBg && layer.moeGateBgs && layer.moeUpBgs && layer.moeDownBgs) {
        pass.setPipeline(this.rmsNormPipeline);
        pass.setBindGroup(0, layer.postNormBg);
        pass.dispatchWorkgroups(1);

        pass.setPipeline(this.moeRouterPipeline);
        pass.setBindGroup(0, layer.moeRouterBg);
        pass.dispatchWorkgroups(1);
        const topK = layer.moeTopK ?? 2;
        for (let slot = 0; slot < topK; slot++) {
          pass.setPipeline(this.quantizePipeline);
          pass.setBindGroup(0, this.quantHiddenBg);
          pass.dispatchWorkgroups(qHiddenGroups);
          pass.setPipeline(this.moeMatvecPipeline);
          pass.setBindGroup(0, layer.moeGateBgs[slot]);
          pass.dispatchWorkgroups(Math.ceil(layer.gateRows / 64));
          pass.setBindGroup(0, layer.moeUpBgs[slot]);
          pass.dispatchWorkgroups(Math.ceil(layer.upRows / 64));
          pass.setPipeline(this.swigluPipeline);
          pass.setBindGroup(0, this.swigluBg);
          pass.dispatchWorkgroups(this.swigluDispatchGroups);
          pass.setPipeline(this.quantizePipeline);
          pass.setBindGroup(0, this.quantInterBg);
          pass.dispatchWorkgroups(qInterGroups);
          pass.setPipeline(this.moeMatvecPipeline);
          pass.setBindGroup(0, layer.moeDownBgs[slot]);
          pass.dispatchWorkgroups(Math.ceil(layer.downRows / 64));
        }
      } else {
        pass.setPipeline(this.rmsNormQuantizePipeline);
        pass.setBindGroup(0, layer.postNormQuantBg!);
        pass.dispatchWorkgroups(1);
        pass.setPipeline(this.matvecPipeline);
        pass.setBindGroup(0, layer.gateBg!);
        pass.dispatchWorkgroups(Math.ceil(layer.gateRows / MATVEC_ROWS_PER_WG));
        pass.setBindGroup(0, layer.upBg!);
        pass.dispatchWorkgroups(Math.ceil(layer.upRows / MATVEC_ROWS_PER_WG));
        pass.setPipeline(this.swigluQuantizePipeline);
        pass.setBindGroup(0, this.swigluQuantizeBg);
        pass.dispatchWorkgroups(qInterGroups);
        pass.setPipeline(this.matvecPipeline);
        pass.setBindGroup(0, layer.downBg!);
        pass.dispatchWorkgroups(Math.ceil(layer.downRows / MATVEC_ROWS_PER_WG));
      }

      if (layer.postFfnResBg) {
        pass.setPipeline(this.residualNormAddPipeline);
        pass.setBindGroup(0, layer.postFfnResBg);
        pass.dispatchWorkgroups(1);
      }

      if (layer.pleGateBg && layer.pleGateActBg && layer.pleProjBg && layer.postPleResBg && this.quantPleBg) {
        pass.setPipeline(this.quantizePipeline);
        pass.setBindGroup(0, this.quantXBg);
        pass.dispatchWorkgroups(qHiddenGroups);
        pass.setPipeline(this.matvecPipeline);
        pass.setBindGroup(0, layer.pleGateBg);
        pass.dispatchWorkgroups(Math.ceil(layer.pleGateRows / MATVEC_ROWS_PER_WG));
        pass.setPipeline(this.pleGatePipeline);
        pass.setBindGroup(0, layer.pleGateActBg);
        pass.dispatchWorkgroups(pleActGroups);
        pass.setPipeline(this.quantizePipeline);
        pass.setBindGroup(0, this.quantPleBg);
        pass.dispatchWorkgroups(qPleGroups);
        pass.setPipeline(this.matvecPipeline);
        pass.setBindGroup(0, layer.pleProjBg);
        pass.dispatchWorkgroups(Math.ceil(layer.pleProjRows / MATVEC_ROWS_PER_WG));
        pass.setPipeline(this.residualNormAddPipeline);
        pass.setBindGroup(0, layer.postPleResBg);
        pass.dispatchWorkgroups(1);
      }
    }

    // Fused Final RMSNorm+Quantize + LM Head + 2-stage GPU Top-64 reduction
    pass.setPipeline(this.rmsNormQuantizePipeline);
    pass.setBindGroup(0, this.finalNormQuantBg);
    pass.dispatchWorkgroups(1);

    pass.setPipeline(this.matvecPipeline);
    pass.setBindGroup(0, this.lmHeadBg);
    pass.dispatchWorkgroups(this.lmHeadDispatchGroups);

    pass.setPipeline(this.topKStage1Pipeline);
    pass.setBindGroup(0, this.topKSingleStage1Bg);
    pass.dispatchWorkgroups(GPU_TOPK_CHUNKS, 1);

    pass.setPipeline(this.topKStage2Pipeline);
    pass.setBindGroup(0, this.topKSingleStage2Bg);
    pass.dispatchWorkgroups(1, 1);

    pass.end();

    const copyBytes = GPU_TOPK_K * 8;
    encoder.copyBufferToBuffer(this.topKOutBuf, 0, this.topKReadbackBuf, 0, copyBytes);
    this.device.queue.submit([encoder.finish()]);

    await this.topKReadbackBuf.mapAsync(GPU_MAP_READ, 0, copyBytes);
    const mappedAb = this.topKReadbackBuf.getMappedRange(0, copyBytes);
    const u32View = new Uint32Array(mappedAb);
    const f32View = new Float32Array(mappedAb);
    const ids = new Uint32Array(GPU_TOPK_K);
    const logits = new Float32Array(GPU_TOPK_K);
    for (let k = 0; k < GPU_TOPK_K; k++) {
      ids[k] = u32View[k * 2];
      logits[k] = f32View[k * 2 + 1];
    }
    this.topKReadbackBuf.unmap();

    return {
      topK: { ids, logits },
      popcountOps: this.perTokenPopcountOps + this.lmHeadPopcountOps,
    };
  }

  /**
   * Parallel K-Token forward pass (`batchSize <= MAX_PREFILL_BATCH = 16` when `computeLogits=false`,
   * or `batchSize <= MAX_SPEC_BATCH = 8` when returning logits / Top-64):
   * Reads every 1.58-bit weight block ONCE from VRAM across all `batchSize` tokens simultaneously
   * in ONE `queue.submit()`, writing causal FP16 KV-cache entries at `[startPos .. startPos + batchSize - 1]`.
   */
  async forwardBatch(
    embeddingsBatch: Float32Array,
    batchSize: number,
    startPos: number,
    useSparsemax: boolean,
    outLogitsBatch?: Float32Array,
    pleTokBatch?: Float32Array,
    hopfQuatsBatch?: readonly (readonly [number, number, number, number])[],
    computeLogits = true,
    outTopKRows?: GpuTopKRow[]
  ): Promise<number> {
    if (this.disposed) throw new Error('WebGpuTernaryEngine has been disposed');
    const wantTopK = computeLogits && Boolean(outTopKRows);
    const wantFullLogits = computeLogits && Boolean(outLogitsBatch) && !wantTopK;
    const wantAnyLogits = wantTopK || wantFullLogits;
    if (wantTopK && outTopKRows) {
      // CRITICAL: always reset output array before pushing fresh GPU Top-K rows
      // so callers can never read stale or pre-filled zero-ID rows at index 0.
      outTopKRows.length = 0;
    }
    const maxB = wantAnyLogits ? MAX_SPEC_BATCH : MAX_PREFILL_BATCH;
    const B = Math.max(1, Math.min(batchSize, maxB));
    const hiddenSize = this.config.hiddenSize;
    const vocabSize = this.config.vocabSize;
    const wantLogits = wantFullLogits;

    // Fallback to sequential GPU calls for single-token or MoE layers
    if (
      B === 1 ||
      !this.hasBatchSupport ||
      !this.xBatchBuf ||
      !this.batchStepUniformBuf ||
      !this.logitsBatchBuf ||
      !this.logitsBatchReadbackBuf ||
      !this.rmsNormBatchPipeline ||
      !this.quantizeBatchPipeline ||
      !this.matvecBatchPipeline ||
      !this.ropeKvBatchPipeline ||
      !this.attnBatchPipeline ||
      !this.swigluBatchPipeline ||
      !this.quantHiddenBatchBg ||
      !this.quantInterBatchBg ||
      !this.swigluBatchBg ||
      !this.finalNormBatchBg ||
      !this.lmHeadBatchBg
    ) {
      let totalOps = 0;
      const pleRowLen = this.layers.length * this.pleDim;
      for (let k = 0; k < B; k++) {
        const embSlice = embeddingsBatch.subarray(k * hiddenSize, (k + 1) * hiddenSize);
        const pleSlice =
          pleTokBatch && pleRowLen > 0
            ? pleTokBatch.subarray(k * pleRowLen, (k + 1) * pleRowLen)
            : undefined;
        if (wantTopK && outTopKRows) {
          const res = await this.forwardTokenTopK(
            embSlice,
            startPos + k,
            useSparsemax,
            hopfQuatsBatch?.[k],
            pleSlice
          );
          outTopKRows.push(res.topK);
          totalOps += res.popcountOps;
        } else {
          const outSlice =
            wantLogits && outLogitsBatch
              ? outLogitsBatch.subarray(k * vocabSize, (k + 1) * vocabSize)
              : undefined;
          totalOps += await this.forwardToken(
            embSlice,
            startPos + k,
            wantLogits,
            useSparsemax,
            outSlice,
            hopfQuatsBatch?.[k],
            pleSlice
          );
        }
      }
      return totalOps;
    }

    const safeStartPos = Math.min(startPos, Math.max(0, this.maxCacheLen - B));
    this.device.queue.writeBuffer(
      this.xBatchBuf,
      0,
      embeddingsBatch.subarray(0, B * hiddenSize)
    );
    if (pleTokBatch && this.pleTokBatchBuf) {
      const pleRowLen = this.layers.length * this.pleDim;
      this.device.queue.writeBuffer(
        this.pleTokBatchBuf,
        0,
        pleTokBatch.subarray(0, B * pleRowLen)
      );
    }

    this.batchStepUniformStaging[0] = safeStartPos;
    this.batchStepUniformStaging[1] = B;
    this.batchStepUniformStaging[2] = useSparsemax ? 1 : 0;
    this.batchStepUniformStaging[3] = this.maxBlocks;
    this.device.queue.writeBuffer(this.batchStepUniformBuf, 0, this.batchStepUniformStaging);

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();

    const qHiddenGroups = Math.ceil(this.hiddenBlocks / 64);
    const qInterGroups = Math.ceil(this.interBlocks / 64);
    const qPleGroups = Math.max(1, Math.ceil(this.pleBlocks / 64));
    const pleActGroups = Math.max(1, Math.ceil(this.pleDim / 64));
    const numHeads = this.config.numAttentionHeads;
    const numKvHeads = this.config.numKeyValueHeads;
    const matvecBatchY = Math.ceil(B / 8);

    // 0. Batched Gemma-4 Per-Layer Embeddings (PLE)
    if (
      this.pleModelProjBatchBg &&
      this.pleCombineBatchBg &&
      this.pleCombineBatchPipeline &&
      this.quantXBatchBg &&
      pleTokBatch
    ) {
      pass.setPipeline(this.quantizeBatchPipeline);
      pass.setBindGroup(0, this.quantXBatchBg);
      pass.dispatchWorkgroups(qHiddenGroups, B);

      pass.setPipeline(this.matvecBatchPipeline);
      pass.setBindGroup(0, this.pleModelProjBatchBg);
      pass.dispatchWorkgroups(Math.ceil(this.pleModelProjRows / MATVEC_ROWS_PER_WG), matvecBatchY);

      pass.setPipeline(this.pleCombineBatchPipeline);
      pass.setBindGroup(0, this.pleCombineBatchBg);
      pass.dispatchWorkgroups(this.layers.length, B);
    }

    for (let l = 0; l < this.layers.length; l++) {
      const layer = this.layers[l];
      const b = layer.batch!;

      // 1. Fused Pre-attention RMSNorm + Quantize all B tokens
      pass.setPipeline(this.rmsNormQuantizeBatchPipeline ?? this.rmsNormBatchPipeline);
      pass.setBindGroup(0, b.inNormQuantBg);
      pass.dispatchWorkgroups(1, B);

      // 2. Single-weight-load Q, (K, V) across all B tokens!
      pass.setPipeline(this.matvecBatchPipeline);
      pass.setBindGroup(0, b.qBg);
      pass.dispatchWorkgroups(Math.ceil(layer.qRows / MATVEC_ROWS_PER_WG), matvecBatchY);

      if (!layer.isKvShared && b.kBg && b.vBg) {
        pass.setBindGroup(0, b.kBg);
        pass.dispatchWorkgroups(Math.ceil(layer.kRows / MATVEC_ROWS_PER_WG), matvecBatchY);

        pass.setBindGroup(0, b.vBg);
        pass.dispatchWorkgroups(Math.ceil(layer.vRows / MATVEC_ROWS_PER_WG), matvecBatchY);
      }

      // 2b. Optional Gemma-4 per-head Q/K/V RMSNorm
      if (this.headNormBatchPipeline && (b.qNormBg || b.kNormBg || b.vNormBg)) {
        pass.setPipeline(this.headNormBatchPipeline);
        if (b.qNormBg) {
          pass.setBindGroup(0, b.qNormBg);
          pass.dispatchWorkgroups(numHeads, B);
        }
        if (b.kNormBg) {
          pass.setBindGroup(0, b.kNormBg);
          pass.dispatchWorkgroups(numKvHeads, B);
        }
        if (b.vNormBg) {
          pass.setBindGroup(0, b.vNormBg);
          pass.dispatchWorkgroups(numKvHeads, B);
        }
      }

      // 3. Half-split RoPE + parallel KV-cache write at [startPos .. startPos + B - 1]
      pass.setPipeline(this.ropeKvBatchPipeline);
      pass.setBindGroup(0, b.ropeKvBg);
      pass.dispatchWorkgroups(layer.ropeDispatchGroups, B);

      // 4. Causal Q15 Tsallis-16 Sparse GQA Attention across all B tokens
      pass.setPipeline(this.attnBatchPipeline);
      pass.setBindGroup(0, b.attnBg);
      pass.dispatchWorkgroups(numHeads, B);

      // 5. Quantize attnOut + single-weight-load O-proj (+ Gemma-4 post-attn norm residual add)
      pass.setPipeline(this.quantizeBatchPipeline);
      pass.setBindGroup(0, b.quantAttnOutBg);
      pass.dispatchWorkgroups(layer.quantAttnOutGroups, B);

      pass.setPipeline(this.matvecBatchPipeline);
      pass.setBindGroup(0, b.oBg);
      pass.dispatchWorkgroups(Math.ceil(layer.oRows / MATVEC_ROWS_PER_WG), matvecBatchY);

      if (b.postAttnResBg && this.residualNormAddBatchPipeline) {
        pass.setPipeline(this.residualNormAddBatchPipeline);
        pass.setBindGroup(0, b.postAttnResBg);
        pass.dispatchWorkgroups(1, B);
      }

      // 6. Fused Pre-FFN RMSNorm+Quantize + single-weight-load Gate/Up -> Fused SwiGLU/GeGLU+Quantize -> Down
      pass.setPipeline(this.rmsNormQuantizeBatchPipeline ?? this.rmsNormBatchPipeline);
      pass.setBindGroup(0, b.postNormQuantBg);
      pass.dispatchWorkgroups(1, B);

      pass.setPipeline(this.matvecBatchPipeline);
      pass.setBindGroup(0, b.gateBg);
      pass.dispatchWorkgroups(Math.ceil(layer.gateRows / MATVEC_ROWS_PER_WG), matvecBatchY);

      pass.setBindGroup(0, b.upBg);
      pass.dispatchWorkgroups(Math.ceil(layer.upRows / MATVEC_ROWS_PER_WG), matvecBatchY);

      pass.setPipeline(this.swigluQuantizeBatchPipeline ?? this.swigluBatchPipeline);
      pass.setBindGroup(0, this.swigluQuantizeBatchBg);
      pass.dispatchWorkgroups(qInterGroups, B);

      pass.setPipeline(this.matvecBatchPipeline);
      pass.setBindGroup(0, b.downBg);
      pass.dispatchWorkgroups(Math.ceil(layer.downRows / MATVEC_ROWS_PER_WG), matvecBatchY);

      if (b.postFfnResBg && this.residualNormAddBatchPipeline) {
        pass.setPipeline(this.residualNormAddBatchPipeline);
        pass.setBindGroup(0, b.postFfnResBg);
        pass.dispatchWorkgroups(1, B);
      }

      // 7. Batched Gemma-4 Per-Layer Embedding (PLE) gate + projection + layerScalar
      if (
        b.pleGateBg &&
        b.pleGateActBg &&
        b.pleProjBg &&
        b.postPleResBg &&
        this.quantXBatchBg &&
        this.quantPleBatchBg &&
        this.pleGateBatchPipeline &&
        this.residualNormAddBatchPipeline
      ) {
        pass.setPipeline(this.quantizeBatchPipeline);
        pass.setBindGroup(0, this.quantXBatchBg);
        pass.dispatchWorkgroups(qHiddenGroups, B);

        pass.setPipeline(this.matvecBatchPipeline);
        pass.setBindGroup(0, b.pleGateBg);
        pass.dispatchWorkgroups(Math.ceil(layer.pleGateRows / MATVEC_ROWS_PER_WG), matvecBatchY);

        pass.setPipeline(this.pleGateBatchPipeline);
        pass.setBindGroup(0, b.pleGateActBg);
        pass.dispatchWorkgroups(pleActGroups, B);

        pass.setPipeline(this.quantizeBatchPipeline);
        pass.setBindGroup(0, this.quantPleBatchBg);
        pass.dispatchWorkgroups(qPleGroups, B);

        pass.setPipeline(this.matvecBatchPipeline);
        pass.setBindGroup(0, b.pleProjBg);
        pass.dispatchWorkgroups(Math.ceil(layer.pleProjRows / MATVEC_ROWS_PER_WG), matvecBatchY);

        pass.setPipeline(this.residualNormAddBatchPipeline);
        pass.setBindGroup(0, b.postPleResBg);
        pass.dispatchWorkgroups(1, B);
      }
    }

    if (wantTopK && outTopKRows && this.topKBatchStage1Bg && this.topKBatchStage2Bg) {
      // Fused Final RMSNorm+Quantize + Single-weight-load Batched LM Head + 2-Stage GPU Top-64 Reduction (only B * 512 bytes readback!)
      pass.setPipeline(this.rmsNormQuantizeBatchPipeline ?? this.rmsNormBatchPipeline);
      pass.setBindGroup(0, this.finalNormQuantBatchBg);
      pass.dispatchWorkgroups(1, B);

      pass.setPipeline(this.matvecBatchPipeline);
      pass.setBindGroup(0, this.lmHeadBatchBg);
      pass.dispatchWorkgroups(this.lmHeadDispatchGroups, matvecBatchY);

      pass.setPipeline(this.topKStage1Pipeline);
      pass.setBindGroup(0, this.topKBatchStage1Bg);
      pass.dispatchWorkgroups(GPU_TOPK_CHUNKS, B);

      pass.setPipeline(this.topKStage2Pipeline);
      pass.setBindGroup(0, this.topKBatchStage2Bg);
      pass.dispatchWorkgroups(1, B);

      pass.end();

      const copyBytes = B * GPU_TOPK_K * 8;
      encoder.copyBufferToBuffer(this.topKOutBuf, 0, this.topKReadbackBuf, 0, copyBytes);
      this.device.queue.submit([encoder.finish()]);

      await this.topKReadbackBuf.mapAsync(GPU_MAP_READ, 0, copyBytes);
      const mappedAb = this.topKReadbackBuf.getMappedRange(0, copyBytes);
      const u32View = new Uint32Array(mappedAb);
      const f32View = new Float32Array(mappedAb);
      for (let tok = 0; tok < B; tok++) {
        const ids = new Uint32Array(GPU_TOPK_K);
        const logits = new Float32Array(GPU_TOPK_K);
        const base = tok * GPU_TOPK_K * 2;
        for (let k = 0; k < GPU_TOPK_K; k++) {
          ids[k] = u32View[base + k * 2];
          logits[k] = f32View[base + k * 2 + 1];
        }
        outTopKRows.push({ ids, logits });
      }
      this.topKReadbackBuf.unmap();

      return B * (this.perTokenPopcountOps + this.lmHeadPopcountOps);
    }

    if (wantLogits && outLogitsBatch) {
      // Fused Final RMSNorm+Quantize + Single-Weight-Load Batched LM Head across all B tokens!
      pass.setPipeline(this.rmsNormQuantizeBatchPipeline ?? this.rmsNormBatchPipeline);
      pass.setBindGroup(0, this.finalNormQuantBatchBg);
      pass.dispatchWorkgroups(1, B);

      pass.setPipeline(this.matvecBatchPipeline);
      pass.setBindGroup(0, this.lmHeadBatchBg);
      pass.dispatchWorkgroups(this.lmHeadDispatchGroups, matvecBatchY);

      pass.end();

      const copyBytes = B * vocabSize * 4;
      encoder.copyBufferToBuffer(this.logitsBatchBuf, 0, this.logitsBatchReadbackBuf, 0, copyBytes);
      this.device.queue.submit([encoder.finish()]);

      await this.logitsBatchReadbackBuf.mapAsync(GPU_MAP_READ, 0, copyBytes);
      const mapped = new Float32Array(this.logitsBatchReadbackBuf.getMappedRange(0, copyBytes));
      outLogitsBatch.subarray(0, B * vocabSize).set(mapped);
      this.logitsBatchReadbackBuf.unmap();

      return B * (this.perTokenPopcountOps + this.lmHeadPopcountOps);
    }

    // Prefill / Prewarm path: KV-cache populated in one weight read — zero LM head & zero CPU stall!
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    return B * this.perTokenPopcountOps;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const snap of this.kvSnapshotMeta) {
      try {
        snap.kSnap.destroy();
        snap.vSnap.destroy();
      } catch {
        // ignore
      }
    }
    this.kvSnapshotMeta = [];
    for (const buf of this.buffers) {
      try {
        buf.destroy();
      } catch {
        // ignore
      }
    }
    this.buffers.length = 0;
    try {
      this.device.destroy();
    } catch {
      // ignore
    }
  }
}
