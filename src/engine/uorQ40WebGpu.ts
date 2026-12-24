/**
 * Pure-Integer WebGPU (`WGSL` `countOneBits`) 40-Layer `UORQ40` Serving Engine.
 *
 * ZERO floating-point opcodes (`f16`/`f32`/`exp`/`log`/`sqrt`/`sin`/`cos`/`pow`),
 * ZERO softmax, ZERO dense float matmul. Bit-exact parity with:
 * - Rust CPU (`uor-r4-core/src/q40/{int_ops,forward}.rs`)
 * - CUDA SM 8.9 (`uor-r4-q40-serve/cuda/q40_serve.cu`)
 * - Browser WASM SIMD128 (`uor-r4-q40-wasm` / `src/engine/uorQ40Wasm.ts`)
 *
 * Hot core (`938.7 MB`) and vocab (`186.5 MB`) stream from OPFS into `<= 128 MiB`
 * 4-byte-aligned `GPUBuffer` slabs. MoE shards (`3.50 GB`, 40 layers) stay on OPFS
 * disk behind a `512 MiB` LRU cache; only the 8 active experts per layer are uploaded
 * per token. PLE (`366.7 MB`, `KIND_PLE_HYBRID_SIGN1 = 19`) reads only 16 rows/token.
 */

import {
  dotE8240G512Row,
  dotBw164096G512Row,
  dotInt4BpG256Row,
  fwhtBigIntInplace,
  makeBw16Tables,
  makeE8256I8,
  makeRademacherSigns,
  Q16_ONE,
  Q40_LUT_DECAY_EXP,
  Q40_LUT_SIGMOID,
  Q40_LUT_SOFTPLUS,
  Q40_PHI_Q30,
  quantizeNearest2iQ16,
  qsaRatPoly16Q16,
  s3ClassScoreQ16,
  isqrtBigInt,
  UORQ40_FWHT_SEED,
  decodePleRow18BQ16,
  decodePleVq1bRowQ16,
} from './uorQ40Wasm.ts';
import {
  Q40_2I_COSET,
  Q40_2I_ZPHI_A,
  Q40_2I_ZPHI_B,
  Q40_S3_REL_CLASS_B64,
} from './uorQ40S3Tables.ts';

// ---------------------------------------------------------------------------
// Minimal local WebGPU interfaces (zero @webgpu/types dependency)
// ---------------------------------------------------------------------------

interface GpuBufferLike {
  readonly size: number;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

interface GpuComputePassLike {
  setPipeline(pipeline: unknown): void;
  setBindGroup(index: number, bindGroup: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

interface GpuCommandEncoderLike {
  beginComputePass(): GpuComputePassLike;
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

interface GpuPipelineLike {
  getBindGroupLayout(index: number): unknown;
}

interface GpuDeviceLike {
  readonly queue: GpuQueueLike;
  readonly limits?: {
    readonly maxStorageBufferBindingSize?: number;
    readonly maxBufferSize?: number;
    readonly maxStorageBuffersPerShaderStage?: number;
  };
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: {
    layout: 'auto';
    compute: { module: unknown; entryPoint: string };
  }): GpuPipelineLike;
  createBuffer(desc: { size: number; usage: number; mappedAtCreation?: boolean }): GpuBufferLike;
  createBindGroup(desc: {
    layout: unknown;
    entries: readonly { binding: number; resource: { buffer: GpuBufferLike; offset?: number; size?: number } }[];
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
  readonly limits?: {
    readonly maxStorageBufferBindingSize?: number;
    readonly maxBufferSize?: number;
    readonly maxStorageBuffersPerShaderStage?: number;
  };
  requestAdapterInfo?: () => Promise<GpuAdapterInfoLike>;
  requestDevice(desc?: {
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

export const MAX_SLAB_BYTES = 128 * 1024 * 1024; // 128 MiB max per GPUBuffer slab
export const DEFAULT_MOE_LRU_BYTES = 512 * 1024 * 1024; // 512 MiB hot expert cache

export interface SyncFileReader {
  read(buffer: ArrayBufferView, options?: { at?: number }): number;
}

// ---------------------------------------------------------------------------
// Static Zero-Float WGSL Auditor (catches any float type or transcendental)
// ---------------------------------------------------------------------------

const FORBIDDEN_WGSL_PATTERNS: readonly { name: string; re: RegExp }[] = [
  { name: 'f16', re: /\bf16\b/ },
  { name: 'f32', re: /\bf32\b/ },
  { name: 'exp()', re: /\bexp\s*\(/ },
  { name: 'log()', re: /\blog\s*\(/ },
  { name: 'sqrt()', re: /\bsqrt\s*\(/ },
  { name: 'sin()', re: /\bsin\s*\(/ },
  { name: 'cos()', re: /\bcos\s*\(/ },
  { name: 'pow()', re: /\bpow\s*\(/ },
];

export function auditQ40WgslZeroFloat(wgsl: string): { ok: boolean; violations: string[] } {
  // Strip /* ... */ and // ... comments without changing semantics
  const stripped = wgsl
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/\/\/[^\n]*/g, ' ');
  const violations: string[] = [];
  for (const pat of FORBIDDEN_WGSL_PATTERNS) {
    if (pat.re.test(stripped)) violations.push(pat.name);
  }
  return { ok: violations.length === 0, violations };
}

// ---------------------------------------------------------------------------
// Slab Allocator & LRU Expert Cache (pure TS, unit-testable in Node)
// ---------------------------------------------------------------------------

export interface SlabEntry {
  readonly name: string;
  readonly kind: number;
  readonly fileOffset: number;
  readonly nbytes: number;
  readonly slabIndex: number;
  readonly slabOffset: number;
}

export interface SlabPlan {
  readonly slabSizes: readonly number[];
  readonly entries: readonly SlabEntry[];
}

export function planUorqSlabs(
  items: readonly { name: string; kind: number; fileOffset: number; nbytes: number }[],
  maxSlabBytes: number = MAX_SLAB_BYTES
): SlabPlan {
  const slabSizes: number[] = [];
  const entries: SlabEntry[] = [];
  let curSlab = 0;
  let curOff = 0;
  for (const it of items) {
    const alignedLen = (it.nbytes + 3) & ~3;
    if (alignedLen > maxSlabBytes) {
      throw new Error(`Tensor ${it.name} (${alignedLen} B) exceeds maxSlabBytes (${maxSlabBytes} B)`);
    }
    if (curOff > 0 && curOff + alignedLen > maxSlabBytes) {
      slabSizes.push(curOff);
      curSlab++;
      curOff = 0;
    }
    entries.push({
      name: it.name,
      kind: it.kind,
      fileOffset: it.fileOffset,
      nbytes: it.nbytes,
      slabIndex: curSlab,
      slabOffset: curOff,
    });
    curOff += alignedLen;
  }
  if (curOff > 0 || slabSizes.length === 0) {
    slabSizes.push(curOff);
  }
  return { slabSizes, entries };
}

export class LruByteCache {
  private readonly maxBytes: number;
  private curBytes = 0;
  private readonly map = new Map<number, Uint8Array>();

  constructor(maxBytes: number = DEFAULT_MOE_LRU_BYTES) {
    this.maxBytes = maxBytes;
  }

  get bytesUsed(): number {
    return this.curBytes;
  }

  get size(): number {
    return this.map.size;
  }

  get(key: number): Uint8Array | undefined {
    const val = this.map.get(key);
    if (!val) return undefined;
    // Refresh recency
    this.map.delete(key);
    this.map.set(key, val);
    return val;
  }

  set(key: number, val: Uint8Array): void {
    const prev = this.map.get(key);
    if (prev) {
      this.curBytes -= prev.byteLength;
      this.map.delete(key);
    }
    while (this.curBytes + val.byteLength > this.maxBytes && this.map.size > 0) {
      const oldestKey = this.map.keys().next().value as number;
      const oldestVal = this.map.get(oldestKey)!;
      this.map.delete(oldestKey);
      this.curBytes -= oldestVal.byteLength;
    }
    if (val.byteLength <= this.maxBytes) {
      this.map.set(key, val);
      this.curBytes += val.byteLength;
    }
  }

  clear(): void {
    this.map.clear();
    this.curBytes = 0;
  }
}

// ---------------------------------------------------------------------------
// Pure-Integer WGSL Preamble (`u32`/`i32` ONLY — exact i64/i128 + byte loads)
// ---------------------------------------------------------------------------

export const WGSL_I128_PREAMBLE = /* wgsl */ `
const Q16_ONE: i32 = 65536;
const I32_MAX: i32 = 2147483647;
const I32_MIN: i32 = -2147483648;
const PHI_Q30_HALF_LO: u32 = 868675391u; // 1737350783 >> 1

fn mul_u32_wide(a: u32, b: u32) -> vec2<u32> {
  let a0 = a & 0xffffu;
  let a1 = a >> 16u;
  let b0 = b & 0xffffu;
  let b1 = b >> 16u;
  let p00 = a0 * b0;
  let p01 = a0 * b1;
  let p10 = a1 * b0;
  let p11 = a1 * b1;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  let lo = (p00 & 0xffffu) | ((mid & 0xffffu) << 16u);
  let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
  return vec2<u32>(lo, hi);
}

// Signed 64-bit integer as vec2<u32>(lo, hi)
fn i64_from_i32(x: i32) -> vec2<u32> {
  let lo = bitcast<u32>(x);
  let hi = select(0u, 0xffffffffu, x < 0);
  return vec2<u32>(lo, hi);
}

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.x + b.x;
  let c = select(0u, 1u, lo < a.x);
  return vec2<u32>(lo, a.y + b.y + c);
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.x - b.x;
  let bw = select(0u, 1u, a.x < b.x);
  return vec2<u32>(lo, a.y - b.y - bw);
}

fn i64_neg(a: vec2<u32>) -> vec2<u32> {
  return u64_add(vec2<u32>(~a.x, ~a.y), vec2<u32>(1u, 0u));
}

fn i64_is_neg(a: vec2<u32>) -> bool {
  return (a.y & 0x80000000u) != 0u;
}

fn i64_abs(a: vec2<u32>) -> vec2<u32> {
  return select(a, i64_neg(a), i64_is_neg(a));
}

fn u64_shl(a: vec2<u32>, sh: u32) -> vec2<u32> {
  if (sh == 0u) { return a; }
  if (sh < 32u) { return vec2<u32>(a.x << sh, (a.y << sh) | (a.x >> (32u - sh))); }
  if (sh < 64u) { return vec2<u32>(0u, a.x << (sh - 32u)); }
  return vec2<u32>(0u, 0u);
}

fn u64_shr(a: vec2<u32>, sh: u32) -> vec2<u32> {
  if (sh == 0u) { return a; }
  if (sh < 32u) { return vec2<u32>((a.x >> sh) | (a.y << (32u - sh)), a.y >> sh); }
  if (sh < 64u) { return vec2<u32>(a.y >> (sh - 32u), 0u); }
  return vec2<u32>(0u, 0u);
}

fn i64_shr_s(a: vec2<u32>, sh: u32) -> vec2<u32> {
  let sign = select(0u, 0xffffffffu, i64_is_neg(a));
  if (sh == 0u) { return a; }
  if (sh < 32u) { return vec2<u32>((a.x >> sh) | (a.y << (32u - sh)), (a.y >> sh) | (sign << (32u - sh))); }
  if (sh < 64u) {
    let s = sh - 32u;
    if (s == 0u) { return vec2<u32>(a.y, sign); }
    return vec2<u32>((a.y >> s) | (sign << (32u - s)), sign);
  }
  return vec2<u32>(sign, sign);
}

fn i64_cmp_s(a: vec2<u32>, b: vec2<u32>) -> i32 {
  let sa = bitcast<i32>(a.y);
  let sb = bitcast<i32>(b.y);
  if (sa < sb) { return -1; }
  if (sa > sb) { return 1; }
  if (a.x < b.x) { return -1; }
  if (a.x > b.x) { return 1; }
  return 0;
}

fn u64_mul_u32(a: vec2<u32>, b: u32) -> vec2<u32> {
  let lo = mul_u32_wide(a.x, b);
  let hi = a.y * b + lo.y;
  return vec2<u32>(lo.x, hi);
}

fn i64_mul_i32(a: vec2<u32>, b: i32) -> vec2<u32> {
  let neg_a = i64_is_neg(a);
  let neg_b = b < 0;
  let ua = select(a, i64_neg(a), neg_a);
  let ub = select(bitcast<u32>(b), bitcast<u32>(0u - bitcast<u32>(b)), neg_b);
  let prod = u64_mul_u32(ua, ub);
  return select(prod, i64_neg(prod), neg_a != neg_b);
}

fn clamp_i32_from_i64(a: vec2<u32>) -> i32 {
  if (i64_is_neg(a)) {
    if (a.y != 0xffffffffu || (a.x & 0x80000000u) == 0u) { return I32_MIN; }
    return bitcast<i32>(a.x);
  }
  if (a.y != 0u || (a.x & 0x80000000u) != 0u) { return I32_MAX; }
  return bitcast<i32>(a.x);
}

fn sat_add_i32(a: i32, b: i32) -> i32 {
  return clamp_i32_from_i64(u64_add(i64_from_i32(a), i64_from_i32(b)));
}

// 128-bit integer as vec4<u32>(w0, w1, w2, w3) little-endian
fn i128_from_i64(a: vec2<u32>) -> vec4<u32> {
  let ext = select(0u, 0xffffffffu, i64_is_neg(a));
  return vec4<u32>(a.x, a.y, ext, ext);
}

fn u128_from_u64(a: vec2<u32>) -> vec4<u32> {
  return vec4<u32>(a.x, a.y, 0u, 0u);
}

fn i128_from_i32(x: i32) -> vec4<u32> {
  return i128_from_i64(i64_from_i32(x));
}

fn u128_add(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
  let w0 = a.x + b.x;
  let c0 = select(0u, 1u, w0 < a.x);
  let t1 = a.y + b.y;
  let c1a = select(0u, 1u, t1 < a.y);
  let w1 = t1 + c0;
  let c1 = c1a + select(0u, 1u, w1 < t1);
  let t2 = a.z + b.z;
  let c2a = select(0u, 1u, t2 < a.z);
  let w2 = t2 + c1;
  let c2 = c2a + select(0u, 1u, w2 < t2);
  let w3 = a.w + b.w + c2;
  return vec4<u32>(w0, w1, w2, w3);
}

fn u128_sub(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
  let w0 = a.x - b.x;
  let bw0 = select(0u, 1u, a.x < b.x);
  let t1 = a.y - b.y;
  let bw1a = select(0u, 1u, a.y < b.y);
  let w1 = t1 - bw0;
  let bw1 = bw1a + select(0u, 1u, t1 < bw0);
  let t2 = a.z - b.z;
  let bw2a = select(0u, 1u, a.z < b.z);
  let w2 = t2 - bw1;
  let bw2 = bw2a + select(0u, 1u, t2 < bw1);
  let w3 = a.w - b.w - bw2;
  return vec4<u32>(w0, w1, w2, w3);
}

fn i128_neg(a: vec4<u32>) -> vec4<u32> {
  return u128_add(vec4<u32>(~a.x, ~a.y, ~a.z, ~a.w), vec4<u32>(1u, 0u, 0u, 0u));
}

fn i128_is_neg(a: vec4<u32>) -> bool {
  return (a.w & 0x80000000u) != 0u;
}

fn u128_ge(a: vec4<u32>, b: vec4<u32>) -> bool {
  if (a.w != b.w) { return a.w > b.w; }
  if (a.z != b.z) { return a.z > b.z; }
  if (a.y != b.y) { return a.y > b.y; }
  return a.x >= b.x;
}

fn u128_shl(a: vec4<u32>, sh: u32) -> vec4<u32> {
  if (sh == 0u) { return a; }
  if (sh < 32u) {
    let rs = 32u - sh;
    return vec4<u32>(a.x << sh, (a.y << sh) | (a.x >> rs), (a.z << sh) | (a.y >> rs), (a.w << sh) | (a.z >> rs));
  }
  if (sh < 64u) {
    let s = sh - 32u;
    if (s == 0u) { return vec4<u32>(0u, a.x, a.y, a.z); }
    let rs = 32u - s;
    return vec4<u32>(0u, a.x << s, (a.y << s) | (a.x >> rs), (a.z << s) | (a.y >> rs));
  }
  if (sh < 96u) {
    let s = sh - 64u;
    if (s == 0u) { return vec4<u32>(0u, 0u, a.x, a.y); }
    let rs = 32u - s;
    return vec4<u32>(0u, 0u, a.x << s, (a.y << s) | (a.x >> rs));
  }
  if (sh < 128u) {
    let s = sh - 96u;
    return vec4<u32>(0u, 0u, 0u, a.x << s);
  }
  return vec4<u32>(0u, 0u, 0u, 0u);
}

fn u128_shr(a: vec4<u32>, sh: u32) -> vec4<u32> {
  if (sh == 0u) { return a; }
  if (sh < 32u) {
    let ls = 32u - sh;
    return vec4<u32>((a.x >> sh) | (a.y << ls), (a.y >> sh) | (a.z << ls), (a.z >> sh) | (a.w << ls), a.w >> sh);
  }
  if (sh < 64u) {
    let s = sh - 32u;
    if (s == 0u) { return vec4<u32>(a.y, a.z, a.w, 0u); }
    let ls = 32u - s;
    return vec4<u32>((a.y >> s) | (a.z << ls), (a.z >> s) | (a.w << ls), a.w >> s, 0u);
  }
  if (sh < 96u) {
    let s = sh - 64u;
    if (s == 0u) { return vec4<u32>(a.z, a.w, 0u, 0u); }
    let ls = 32u - s;
    return vec4<u32>((a.z >> s) | (a.w << ls), a.w >> s, 0u, 0u);
  }
  if (sh < 128u) {
    let s = sh - 96u;
    return vec4<u32>(a.w >> s, 0u, 0u, 0u);
  }
  return vec4<u32>(0u, 0u, 0u, 0u);
}

fn i128_shr_s(a: vec4<u32>, sh: u32) -> vec4<u32> {
  if (!i128_is_neg(a)) { return u128_shr(a, sh); }
  if (sh == 0u) { return a; }
  if (sh >= 128u) { return vec4<u32>(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu); }
  let u = u128_shr(a, sh);
  let mask = u128_shl(vec4<u32>(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu), 128u - sh);
  return u | mask;
}

fn u128_mul_u64_u64(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
  let p00 = mul_u32_wide(a.x, b.x);
  let p01 = mul_u32_wide(a.x, b.y);
  let p10 = mul_u32_wide(a.y, b.x);
  let p11 = mul_u32_wide(a.y, b.y);
  var r = vec4<u32>(p00.x, p00.y, 0u, 0u);
  r = u128_add(r, vec4<u32>(0u, p01.x, p01.y, 0u));
  r = u128_add(r, vec4<u32>(0u, p10.x, p10.y, 0u));
  r = u128_add(r, vec4<u32>(0u, 0u, p11.x, p11.y));
  return r;
}

fn i128_mul_i64_i64(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
  let na = i64_is_neg(a);
  let nb = i64_is_neg(b);
  let ua = select(a, i64_neg(a), na);
  let ub = select(b, i64_neg(b), nb);
  let p = u128_mul_u64_u64(ua, ub);
  return select(p, i128_neg(p), na != nb);
}

fn u128_mul_u128_u64_lo(a: vec4<u32>, b: vec2<u32>) -> vec4<u32> {
  let lo = u128_mul_u64_u64(vec2<u32>(a.x, a.y), b);
  let hi = u128_mul_u64_u64(vec2<u32>(a.z, a.w), b);
  return u128_add(lo, vec4<u32>(0u, 0u, hi.x, hi.y));
}

fn i128_mul_i128_i64(a: vec4<u32>, b: vec2<u32>) -> vec4<u32> {
  let na = i128_is_neg(a);
  let nb = i64_is_neg(b);
  let ua = select(a, i128_neg(a), na);
  let ub = select(b, i64_neg(b), nb);
  let p = u128_mul_u128_u64_lo(ua, ub);
  return select(p, i128_neg(p), na != nb);
}

fn u128_clz(a: vec4<u32>) -> u32 {
  if (a.w != 0u) { return countLeadingZeros(a.w); }
  if (a.z != 0u) { return 32u + countLeadingZeros(a.z); }
  if (a.y != 0u) { return 64u + countLeadingZeros(a.y); }
  if (a.x != 0u) { return 96u + countLeadingZeros(a.x); }
  return 128u;
}

fn u128_div(num_in: vec4<u32>, den: vec4<u32>) -> vec4<u32> {
  if ((den.x | den.y | den.z | den.w) == 0u || !u128_ge(num_in, den)) {
    return vec4<u32>(0u, 0u, 0u, 0u);
  }
  let ln = u128_clz(num_in);
  let ld = u128_clz(den);
  let shift = i32(ld) - i32(ln);
  var num = num_in;
  var q = vec4<u32>(0u, 0u, 0u, 0u);
  var sd = u128_shl(den, u32(shift));
  for (var i: i32 = shift; i >= 0; i = i - 1) {
    if (u128_ge(num, sd)) {
      num = u128_sub(num, sd);
      q = q | u128_shl(vec4<u32>(1u, 0u, 0u, 0u), u32(i));
    }
    sd = u128_shr(sd, 1u);
  }
  return q;
}

fn sdiv_i128_u64(num: vec4<u32>, den: vec2<u32>) -> vec4<u32> {
  let neg = i128_is_neg(num);
  let a = select(num, i128_neg(num), neg);
  let q = u128_div(a, u128_from_u64(den));
  return select(q, i128_neg(q), neg);
}

fn sdiv127_i128(x: vec4<u32>) -> vec4<u32> {
  let neg = i128_is_neg(x);
  var a = select(x, i128_neg(x), neg);
  var q = vec4<u32>(0u, 0u, 0u, 0u);
  let c127 = vec4<u32>(127u, 0u, 0u, 0u);
  while (u128_ge(a, c127)) {
    var t = u128_shr(a, 7u);
    if ((t.x | t.y | t.z | t.w) == 0u) { t = vec4<u32>(1u, 0u, 0u, 0u); }
    q = u128_add(q, t);
    a = u128_sub(a, u128_sub(u128_shl(t, 7u), t));
  }
  return select(q, i128_neg(q), neg);
}

fn isqrt_u128(n_in: vec4<u32>) -> vec2<u32> {
  var n = n_in;
  var res = vec4<u32>(0u, 0u, 0u, 0u);
  var bit = vec4<u32>(0u, 0u, 0u, 0x40000000u); // 1 << 126
  while (!u128_ge(n, bit) && (bit.x | bit.y | bit.z | bit.w) != 0u) {
    bit = u128_shr(bit, 2u);
  }
  while ((bit.x | bit.y | bit.z | bit.w) != 0u) {
    let rb = u128_add(res, bit);
    if (u128_ge(n, rb)) {
      n = u128_sub(n, rb);
      res = u128_add(u128_shr(res, 1u), bit);
    } else {
      res = u128_shr(res, 1u);
    }
    bit = u128_shr(bit, 2u);
  }
  return vec2<u32>(res.x, res.y);
}

fn clamp_i32_from_i128(a: vec4<u32>) -> i32 {
  if (i128_is_neg(a)) {
    if (a.w != 0xffffffffu || a.z != 0xffffffffu || a.y != 0xffffffffu || (a.x & 0x80000000u) == 0u) {
      return I32_MIN;
    }
    return bitcast<i32>(a.x);
  }
  if (a.w != 0u || a.z != 0u || a.y != 0u || (a.x & 0x80000000u) != 0u) {
    return I32_MAX;
  }
  return bitcast<i32>(a.x);
}

fn decode_f16_to_mant_shift(bits: u32) -> vec2<i32> {
  let exp = i32((bits >> 10u) & 0x1fu);
  let mant = i32(bits & 0x03ffu);
  if (exp == 0 && mant == 0) { return vec2<i32>(0, 0); }
  if (exp == 0) { return vec2<i32>(mant, -24); }
  if (exp == 31) { return vec2<i32>(2047, 5); }
  return vec2<i32>(1024 + mant, exp - 25);
}

// Byte helpers over little-endian array<u32>
fn u32_ld_u8(w: u32, sh: u32) -> u32 {
  return (w >> (sh * 8u)) & 0xffu;
}
`;

export const WGSL_LUT_HELPERS = /* wgsl */ `
// lut_buf layout: [sigmoid: 257, softplus: 257, decay_exp: 257] in i32 Q16
fn lut_sigmoid_q16(x: i32, lut_base: u32) -> i32 {
  let lo = -8 * Q16_ONE;
  let hi = 8 * Q16_ONE;
  if (x <= lo) { return 0; }
  if (x >= hi) { return Q16_ONE; }
  let u = u32(x - lo);
  let idx = u >> 12u;
  let frac = i32(u & 4095u);
  let a = lut_buf[lut_base + idx];
  let b = lut_buf[lut_base + idx + 1u];
  let d = i64_mul_i32(i64_from_i32(b - a), frac);
  return a + clamp_i32_from_i64(i64_shr_s(d, 12u));
}

fn lut_silu_q16(x: i32, lut_base: u32) -> i32 {
  let s = lut_sigmoid_q16(x, lut_base);
  return clamp_i32_from_i64(i64_shr_s(i64_mul_i32(i64_from_i32(x), s), 16u));
}

fn lut_softplus_q16(x: i32, lut_base: u32) -> i32 {
  let lo = -8 * Q16_ONE;
  let hi = 8 * Q16_ONE;
  if (x <= lo) { return 0; }
  if (x >= hi) { return x; }
  let u = u32(x - lo);
  let idx = u >> 12u;
  let frac = i32(u & 4095u);
  let a = lut_buf[lut_base + 257u + idx];
  let b = lut_buf[lut_base + 257u + idx + 1u];
  let d = i64_mul_i32(i64_from_i32(b - a), frac);
  return a + clamp_i32_from_i64(i64_shr_s(d, 12u));
}

fn lut_decay_exp_q16(x: i32, lut_base: u32) -> i32 {
  // Exact match to int_ops.rs: domain [-12, 0], step = 12*65536/256 = 3072 Q16.
  if (x >= 0) { return Q16_ONE; }
  let lo = -12 * Q16_ONE;
  if (x <= lo) { return 0; }
  let u = u32(x - lo);
  let idx = u / 3072u;
  let frac = i32(u % 3072u);
  let a = lut_buf[lut_base + 514u + idx];
  let b = lut_buf[lut_base + 514u + idx + 1u];
  let d = i64_mul_i32(i64_from_i32(b - a), frac);
  // signed division by 3072 truncating toward zero (matches Rust i64 / 3072)
  let neg = i64_is_neg(d);
  let abs_d = select(d, i64_neg(d), neg);
  // abs_d <= 65536 * 3072 < 2^31 -> fits in u32!
  let q = i32(abs_d.x / 3072u);
  return a + select(q, -q, neg);
}
`;

// ---------------------------------------------------------------------------
// Core Compute Shaders (exact WGSL, zero float, native countOneBits)
// ---------------------------------------------------------------------------

/** 1. FWHT + Symmetric INT7 7-Plane Bit-Plane Quantizer (supports k <= 8192 via storage scratch). */
export const WGSL_FWHT_QUANT_BP64 = /* wgsl */ `
${WGSL_I128_PREAMBLE}

struct FwhtParams {
  k: u32,
  use_signs: u32,
  write_i8: u32,
  x_off: u32,
  pos_off: u32,
  neg_off: u32,
  i8_off: u32,
  max_off: u32,
};

@group(0) @binding(0) var<uniform> params: FwhtParams;
@group(0) @binding(1) var<storage, read> x_q16: array<i32>;
@group(0) @binding(2) var<storage, read> signs: array<i32>;
@group(0) @binding(3) var<storage, read_write> act_pos: array<u32>;
@group(0) @binding(4) var<storage, read_write> act_neg: array<u32>;
@group(0) @binding(5) var<storage, read_write> act_i8: array<u32>;
@group(0) @binding(6) var<storage, read_write> act_max: array<u32>; // vec2<u32> per slot
@group(0) @binding(7) var<storage, read_write> fwht_tmp: array<vec2<u32>>; // [n_slots * k] i64 scratch

var<workgroup> smax: array<vec2<u32>, 256>; // only 2 KiB workgroup memory!

fn quant127(av: vec2<u32>, max_abs: vec2<u32>) -> u32 {
  let half_m = u64_shr(max_abs, 1u);
  let num = u128_add(u128_mul_u64_u64(av, vec2<u32>(127u, 0u)), u128_from_u64(half_m));
  let q = u128_div(num, u128_from_u64(max_abs));
  if (q.y != 0u || q.x > 127u) { return 127u; }
  return q.x;
}

@compute @workgroup_size(256)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wgid: vec3<u32>
) {
  let tid = lid.x;
  let slot = wgid.x;
  let k = params.k;
  let x_base = params.x_off + slot * k;
  let tmp_base = slot * k;
  for (var i = tid; i < k; i = i + 256u) {
    var v = i64_from_i32(x_q16[x_base + i]);
    if (params.use_signs != 0u && signs[i] < 0) { v = i64_neg(v); }
    fwht_tmp[tmp_base + i] = v;
  }
  storageBarrier();

  if (params.use_signs != 0u) {
    var stage = 0u;
    var hlen = 1u;
    while (hlen < k) {
      let half_k = k >> 1u;
      for (var p = tid; p < half_k; p = p + 256u) {
        let blk = p / hlen;
        let j = p - blk * hlen;
        let i0 = tmp_base + blk * (hlen << 1u) + j;
        let i1 = i0 + hlen;
        let a = fwht_tmp[i0];
        let b = fwht_tmp[i1];
        fwht_tmp[i0] = u64_add(a, b);
        fwht_tmp[i1] = u64_sub(a, b);
      }
      storageBarrier();
      stage = stage + 1u;
      if ((stage & 1u) == 0u) {
        for (var i = tid; i < k; i = i + 256u) {
          fwht_tmp[tmp_base + i] = i64_shr_s(fwht_tmp[tmp_base + i], 1u);
        }
        storageBarrier();
      }
      hlen = hlen << 1u;
    }
    if ((stage & 1u) == 1u) {
      for (var i = tid; i < k; i = i + 256u) {
        fwht_tmp[tmp_base + i] = i64_shr_s(i64_mul_i32(fwht_tmp[tmp_base + i], 23170), 15u);
      }
      storageBarrier();
    }
  }

  var lm = vec2<u32>(0u, 0u);
  for (var i = tid; i < k; i = i + 256u) {
    let av = i64_abs(fwht_tmp[tmp_base + i]);
    if (av.y > lm.y || (av.y == lm.y && av.x > lm.x)) { lm = av; }
  }
  smax[tid] = lm;
  workgroupBarrier();
  var s = 128u;
  while (s > 0u) {
    if (tid < s) {
      let o = smax[tid + s];
      let c = smax[tid];
      if (o.y > c.y || (o.y == c.y && o.x > c.x)) { smax[tid] = o; }
    }
    workgroupBarrier();
    s = s >> 1u;
  }
  let max_abs = smax[0];
  let m_base = params.max_off + slot * 2u;
  if (tid == 0u) {
    act_max[m_base] = max_abs.x;
    act_max[m_base + 1u] = max_abs.y;
  }

  let n_lanes32 = k >> 5u;
  let bp_words = (k >> 6u) * 14u;
  let bp_base_p = params.pos_off + slot * bp_words;
  let bp_base_n = params.neg_off + slot * bp_words;
  let has_nz = (max_abs.x | max_abs.y) != 0u;

  for (var hl = tid; hl < n_lanes32; hl = hl + 256u) {
    var lp = array<u32, 7>(0u, 0u, 0u, 0u, 0u, 0u, 0u);
    var ln = array<u32, 7>(0u, 0u, 0u, 0u, 0u, 0u, 0u);
    let base = tmp_base + (hl << 5u);
    if (has_nz) {
      for (var bi = 0u; bi < 32u; bi = bi + 1u) {
        let v = fwht_tmp[base + bi];
        let neg = i64_is_neg(v);
        let q = quant127(select(v, i64_neg(v), neg), max_abs);
        let m = 1u << bi;
        if (!neg) {
          for (var b = 0u; b < 7u; b = b + 1u) {
            if ((q & (1u << b)) != 0u) { lp[b] = lp[b] | m; }
          }
        } else {
          for (var b = 0u; b < 7u; b = b + 1u) {
            if ((q & (1u << b)) != 0u) { ln[b] = ln[b] | m; }
          }
        }
      }
    }
    let lane64 = hl >> 1u;
    let hi = hl & 1u;
    for (var b = 0u; b < 7u; b = b + 1u) {
      let idx = (lane64 * 7u + b) * 2u + hi;
      act_pos[bp_base_p + idx] = lp[b];
      act_neg[bp_base_n + idx] = ln[b];
    }
  }

  if (params.write_i8 != 0u) {
    let i8_words = k >> 2u;
    let i8_base = params.i8_off + slot * i8_words;
    for (var wi = tid; wi < i8_words; wi = wi + 256u) {
      var packed = 0u;
      if (has_nz) {
        for (var bi = 0u; bi < 4u; bi = bi + 1u) {
          let v = fwht_tmp[tmp_base + (wi << 2u) + bi];
          let neg = i64_is_neg(v);
          let q = i32(quant127(select(v, i64_neg(v), neg), max_abs));
          let s8 = select(q, -q, neg);
          packed = packed | ((bitcast<u32>(s8) & 0xffu) << (bi * 8u));
        }
      }
      act_i8[i8_base + wi] = packed;
    }
  }
}
`;

/** 2. Pillar 1: Coalesced 8-threads/row `INT4_BP_G256` MatVec (native WGSL `countOneBits`, `same/opp` identity). */
export const WGSL_INT4_BP_G256_MATVEC = /* wgsl */ `
${WGSL_I128_PREAMBLE}

struct MatvecParams {
  k: u32,
  n_out: u32,
  w_word_off: u32,
  pos_off: u32,
  neg_off: u32,
  max_off: u32,
  out_off: u32,
  row_start: u32,
};

@group(0) @binding(0) var<uniform> params: MatvecParams;
@group(0) @binding(1) var<storage, read> act_pos: array<u32>;
@group(0) @binding(2) var<storage, read> act_neg: array<u32>;
@group(0) @binding(3) var<storage, read> act_max: array<u32>;
@group(0) @binding(4) var<storage, read> w_slab: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_q16: array<i32>;

var<workgroup> sh_dot: array<i32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wgid: vec3<u32>
) {
  let row_in_wg = lid.x >> 3u;
  let hl = lid.x & 7u;
  let row = wgid.x * 8u + row_in_wg;
  let is_active = row < params.n_out;
  let max_abs = vec2<u32>(act_max[params.max_off], act_max[params.max_off + 1u]);
  if ((max_abs.x | max_abs.y) == 0u) {
    if (is_active && hl == 0u) {
      out_q16[params.out_off + params.row_start + row] = 0;
    }
    return;
  }
  let n_groups = params.k >> 8u;
  let row_words = n_groups * 33u;
  let row_base = params.w_word_off + row * row_words;
  var acc = vec4<u32>(0u, 0u, 0u, 0u);

  for (var g = 0u; g < n_groups; g = g + 1u) {
    var sq = 0u;
    var mant = 0u;
    var lane_dot: i32 = 0;
    if (is_active) {
      let gp = row_base + g * 33u;
      sq = w_slab[gp + 32u];
      mant = sq & 0xffffu;
      if (mant != 0u) {
        let lane64 = (g << 2u) + (hl >> 1u);
        let hi = hl & 1u;
        let ws = w_slab[gp + hl];
        let wb0 = w_slab[gp + 8u + hl];
        let wb1 = w_slab[gp + 16u + hl];
        let wb2 = w_slab[gp + 24u + hl];
        let xp_base = params.pos_off + lane64 * 14u + hi;
        let xn_base = params.neg_off + lane64 * 14u + hi;
        for (var b = 0u; b < 7u; b = b + 1u) {
          let xp = act_pos[xp_base + b * 2u];
          let xn = act_neg[xn_base + b * 2u];
          let same = (xp & ~ws) | (xn & ws);
          let opp  = (xp & ws) | (xn & ~ws);
          let c0 = i32(countOneBits(same & wb0)) - i32(countOneBits(opp & wb0));
          let c1 = i32(countOneBits(same & wb1)) - i32(countOneBits(opp & wb1));
          let c2 = i32(countOneBits(same & wb2)) - i32(countOneBits(opp & wb2));
          let c = c0 + (c1 << 1u) + (c2 << 2u);
          lane_dot = lane_dot + (c << b);
        }
      }
    }
    sh_dot[lid.x] = lane_dot;
    workgroupBarrier();
    if (is_active && hl == 0u && mant != 0u) {
      let bl = row_in_wg << 3u;
      let g_dot = sh_dot[bl] + sh_dot[bl + 1u] + sh_dot[bl + 2u] + sh_dot[bl + 3u]
                + sh_dot[bl + 4u] + sh_dot[bl + 5u] + sh_dot[bl + 6u] + sh_dot[bl + 7u];
      let shift_raw = (sq >> 16u) & 0xffu;
      let shift = i32(shift_raw) - select(0, 256, (shift_raw & 0x80u) != 0u);
      let prod = i128_mul_i64_i64(i64_from_i32(g_dot), vec2<u32>(mant, 0u));
      let sh = shift + 28;
      if (sh >= 0) {
        acc = u128_add(acc, u128_shl(prod, u32(min(sh, 60))));
      } else {
        acc = u128_add(acc, i128_shr_s(prod, u32(min(-sh, 120))));
      }
    }
    workgroupBarrier();
  }
  if (is_active && hl == 0u) {
    let q28 = sdiv127_i128(i128_mul_i128_i64(acc, max_abs));
    out_q16[params.out_off + params.row_start + row] = clamp_i32_from_i128(i128_shr_s(q28, 28u));
  }
}
`;

/** 3. Coalesced 8-threads/row `E8_240_G256` MatVec (34 B/256 w — `output.weight` tail rows). */
export const WGSL_E8_240_G256_MATVEC = /* wgsl */ `
${WGSL_I128_PREAMBLE}

struct E8Params {
  k: u32,
  n_out: u32,
  w_byte_off: u32,
  i8_off: u32,
  max_off: u32,
  out_off: u32,
  row_start: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> params: E8Params;
@group(0) @binding(1) var<storage, read> act_i8: array<u32>;
@group(0) @binding(2) var<storage, read> act_max: array<u32>;
@group(0) @binding(3) var<storage, read> e8_tab: array<i32>; // 256 * 8 entries
@group(0) @binding(4) var<storage, read> w_slab: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_q16: array<i32>;

var<workgroup> sh_dot: array<i32, 64>;

fn rd_u8(byte_off: u32) -> u32 {
  return (w_slab[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(64)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wgid: vec3<u32>
) {
  let row_in_wg = lid.x >> 3u;
  let lane = lid.x & 7u;
  let r_local = wgid.x * 8u + row_in_wg;
  let is_active = r_local < params.n_out;
  let max_abs = vec2<u32>(act_max[params.max_off], act_max[params.max_off + 1u]);
  if ((max_abs.x | max_abs.y) == 0u) {
    if (is_active && lane == 0u) { out_q16[params.out_off + params.row_start + r_local] = 0; }
    return;
  }
  let n_groups = params.k >> 8u;
  let row_bytes = n_groups * 34u;
  let row_base = params.w_byte_off + r_local * row_bytes;
  var acc = vec4<u32>(0u, 0u, 0u, 0u);

  for (var g = 0u; g < n_groups; g = g + 1u) {
    var ms = vec2<i32>(0, 0);
    var lane_dot: i32 = 0;
    if (is_active) {
      let gp = row_base + g * 34u;
      let f16_bits = rd_u8(gp + 32u) | (rd_u8(gp + 33u) << 8u);
      ms = decode_f16_to_mant_shift(f16_bits);
      if (ms.x != 0) {
        // 32 blocks / 8 lanes = 4 contiguous blocks (1 u32 word!) per lane
        let b0 = lane * 4u;
        let p_off = gp + b0;
        let w4 = select(
          rd_u8(p_off) | (rd_u8(p_off + 1u) << 8u) | (rd_u8(p_off + 2u) << 16u) | (rd_u8(p_off + 3u) << 24u),
          w_slab[p_off >> 2u],
          (p_off & 3u) == 0u
        );
        for (var k = 0u; k < 4u; k = k + 1u) {
          let code = (w4 >> (k * 8u)) & 0xffu;
          let c_off = code << 3u;
          let x_off = (g << 8u) + ((b0 + k) << 3u);
          let w_act0 = act_i8[params.i8_off + (x_off >> 2u)];
          let w_act1 = act_i8[params.i8_off + (x_off >> 2u) + 1u];
          for (var j = 0u; j < 4u; j = j + 1u) {
            let b_lo = (w_act0 >> (j * 8u)) & 0xffu;
            let b_hi = (w_act1 >> (j * 8u)) & 0xffu;
            let x_lo = i32(b_lo) - select(0, 256, (b_lo & 0x80u) != 0u);
            let x_hi = i32(b_hi) - select(0, 256, (b_hi & 0x80u) != 0u);
            lane_dot = lane_dot + x_lo * e8_tab[c_off + j] + x_hi * e8_tab[c_off + 4u + j];
          }
        }
      }
    }
    sh_dot[lid.x] = lane_dot;
    workgroupBarrier();
    if (is_active && lane == 0u && ms.x != 0) {
      let bl = row_in_wg << 3u;
      let g_dot = sh_dot[bl] + sh_dot[bl + 1u] + sh_dot[bl + 2u] + sh_dot[bl + 3u]
                + sh_dot[bl + 4u] + sh_dot[bl + 5u] + sh_dot[bl + 6u] + sh_dot[bl + 7u];
      let prod = i128_mul_i64_i64(i64_from_i32(g_dot), vec2<u32>(u32(ms.x), 0u));
      let sh = ms.y + 28;
      if (sh >= 0) {
        acc = u128_add(acc, u128_shl(prod, u32(min(sh, 60))));
      } else {
        acc = u128_add(acc, i128_shr_s(prod, u32(min(-sh, 120))));
      }
    }
    workgroupBarrier();
  }
  if (is_active && lane == 0u) {
    let q28 = sdiv127_i128(i128_mul_i128_i64(acc, max_abs));
    out_q16[params.out_off + params.row_start + r_local] = clamp_i32_from_i128(i128_shr_s(q28, 28u));
  }
}
`;

/** 4. Coalesced 8-threads/row `E8_240_G512` Batched-8 MoE MatVec (14 layers). */
export const WGSL_E8_240_G512_BATCH = /* wgsl */ `
${WGSL_I128_PREAMBLE}

struct MoeParams {
  k: u32,
  n_out: u32,
  field_byte_off: u32,
  exp_byte_stride: u32,
  act_batched: u32,
  i8_off: u32,
  max_off: u32,
  out_off: u32,
};

@group(0) @binding(0) var<uniform> params: MoeParams;
@group(0) @binding(1) var<storage, read> act_i8: array<u32>;
@group(0) @binding(2) var<storage, read> act_max: array<u32>;
@group(0) @binding(3) var<storage, read> e8_tab: array<i32>; // 256 * 8
@group(0) @binding(4) var<storage, read> moe_active: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_q16: array<i32>;

var<workgroup> sh_dot: array<i32, 64>;

fn rd_u8_m(byte_off: u32) -> u32 {
  return (moe_active[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(64)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wgid: vec3<u32>
) {
  let row_in_wg = lid.x >> 3u;
  let lane = lid.x & 7u;
  let row = wgid.x * 8u + row_in_wg;
  let slot = wgid.z;
  let is_active = row < params.n_out;
  let k = params.k;
  let m_off = params.max_off + select(0u, slot * 2u, params.act_batched != 0u);
  let max_abs = vec2<u32>(act_max[m_off], act_max[m_off + 1u]);
  let out_idx = params.out_off + slot * params.n_out + row;
  if ((max_abs.x | max_abs.y) == 0u) {
    if (is_active && lane == 0u) { out_q16[out_idx] = 0; }
    return;
  }
  let a_words = params.i8_off + select(0u, slot * (k >> 2u), params.act_batched != 0u);
  let n_groups = k >> 9u;
  let row_bytes = n_groups * 66u;
  let row_base = slot * params.exp_byte_stride + params.field_byte_off + row * row_bytes;
  var acc = vec4<u32>(0u, 0u, 0u, 0u);

  for (var g = 0u; g < n_groups; g = g + 1u) {
    var ms = vec2<i32>(0, 0);
    var lane_dot: i32 = 0;
    if (is_active) {
      let gp = row_base + g * 66u;
      let f16_bits = rd_u8_m(gp + 64u) | (rd_u8_m(gp + 65u) << 8u);
      ms = decode_f16_to_mant_shift(f16_bits);
      if (ms.x != 0) {
        let b_start = lane * 8u;
        for (var k2 = 0u; k2 < 8u; k2 = k2 + 1u) {
          let b = b_start + k2;
          let code = rd_u8_m(gp + b);
          let c_off = code << 3u;
          let x_off = (g << 9u) + (b << 3u);
          let w_act0 = act_i8[a_words + (x_off >> 2u)];
          let w_act1 = act_i8[a_words + (x_off >> 2u) + 1u];
          for (var j = 0u; j < 4u; j = j + 1u) {
            let b_lo = (w_act0 >> (j * 8u)) & 0xffu;
            let b_hi = (w_act1 >> (j * 8u)) & 0xffu;
            let x_lo = i32(b_lo) - select(0, 256, (b_lo & 0x80u) != 0u);
            let x_hi = i32(b_hi) - select(0, 256, (b_hi & 0x80u) != 0u);
            lane_dot = lane_dot + x_lo * e8_tab[c_off + j] + x_hi * e8_tab[c_off + 4u + j];
          }
        }
      }
    }
    sh_dot[lid.x] = lane_dot;
    workgroupBarrier();
    if (is_active && lane == 0u && ms.x != 0) {
      let bl = row_in_wg << 3u;
      let g_dot = sh_dot[bl] + sh_dot[bl + 1u] + sh_dot[bl + 2u] + sh_dot[bl + 3u]
                + sh_dot[bl + 4u] + sh_dot[bl + 5u] + sh_dot[bl + 6u] + sh_dot[bl + 7u];
      let prod = i128_mul_i64_i64(i64_from_i32(g_dot), vec2<u32>(u32(ms.x), 0u));
      let sh = ms.y + 28;
      if (sh >= 0) {
        acc = u128_add(acc, u128_shl(prod, u32(min(sh, 60))));
      } else {
        acc = u128_add(acc, i128_shr_s(prod, u32(min(-sh, 120))));
      }
    }
    workgroupBarrier();
  }
  if (is_active && lane == 0u) {
    let q28 = sdiv127_i128(i128_mul_i128_i64(acc, max_abs));
    out_q16[out_idx] = clamp_i32_from_i128(i128_shr_s(q28, 28u));
  }
}
`;

/** 5. Coalesced 8-threads/row Zero-Multiply `BW16_4096_G512` Batched-8 MoE MatVec (26 layers). */
export const WGSL_BW16_4096_G512_BATCH = /* wgsl */ `
${WGSL_I128_PREAMBLE}

struct MoeParams {
  k: u32,
  n_out: u32,
  field_byte_off: u32,
  exp_byte_stride: u32,
  act_batched: u32,
  i8_off: u32,
  max_off: u32,
  out_off: u32,
};

@group(0) @binding(0) var<uniform> params: MoeParams;
@group(0) @binding(1) var<storage, read> act_i8: array<u32>;
@group(0) @binding(2) var<storage, read> act_max: array<u32>;
@group(0) @binding(3) var<storage, read> bw_tab: array<i32>; // [rm8_pos: 30*8, t1: 256*4]
@group(0) @binding(4) var<storage, read> moe_active: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_q16: array<i32>;

var<workgroup> sh_dot: array<i32, 64>;

fn rd_u8_m(byte_off: u32) -> u32 {
  return (moe_active[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xffu;
}
fn rd_i8_a(base_words: u32, idx: u32) -> i32 {
  let b = (act_i8[base_words + (idx >> 2u)] >> ((idx & 3u) * 8u)) & 0xffu;
  return i32(b) - select(0, 256, (b & 0x80u) != 0u);
}

@compute @workgroup_size(64)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wgid: vec3<u32>
) {
  let row_in_wg = lid.x >> 3u;
  let lane = lid.x & 7u;
  let row = wgid.x * 8u + row_in_wg;
  let slot = wgid.z;
  let is_active = row < params.n_out;
  let k = params.k;
  let m_off = params.max_off + select(0u, slot * 2u, params.act_batched != 0u);
  let max_abs = vec2<u32>(act_max[m_off], act_max[m_off + 1u]);
  let out_idx = params.out_off + slot * params.n_out + row;
  if ((max_abs.x | max_abs.y) == 0u) {
    if (is_active && lane == 0u) { out_q16[out_idx] = 0; }
    return;
  }
  let a_words = params.i8_off + select(0u, slot * (k >> 2u), params.act_batched != 0u);
  let n_groups = k >> 9u;
  let row_bytes = n_groups * 50u;
  let row_base = slot * params.exp_byte_stride + params.field_byte_off + row * row_bytes;
  var acc = vec4<u32>(0u, 0u, 0u, 0u);

  for (var g = 0u; g < n_groups; g = g + 1u) {
    var ms = vec2<i32>(0, 0);
    var lane_dot: i32 = 0;
    if (is_active) {
      let gp = row_base + g * 50u;
      let f16_bits = rd_u8_m(gp + 48u) | (rd_u8_m(gp + 49u) << 8u);
      ms = decode_f16_to_mant_shift(f16_bits);
      if (ms.x != 0) {
        // 16 pairs / 8 lanes = 2 pairs per lane
        for (var pk = 0u; pk < 2u; pk = pk + 1u) {
          let p = lane + pk * 8u;
          let bp = gp + p * 3u;
          let b0 = rd_u8_m(bp);
          let b1 = rd_u8_m(bp + 1u);
          let b2 = rd_u8_m(bp + 2u);
          let codes = array<u32, 2>(b0 | ((b1 & 0x0fu) << 8u), ((b1 >> 4u) & 0x0fu) | (b2 << 4u));
          for (var ti = 0u; ti < 2u; ti = ti + 1u) {
            let code = codes[ti];
            let x_off = (g << 9u) + ((p * 2u + ti) << 4u);
            if (code < 3840u) {
              let r = code >> 7u;
              let m7 = code & 127u;
              let m8 = m7 | ((countOneBits(m7) & 1u) << 7u);
              let pos_off = r * 8u;
              for (var t = 0u; t < 8u; t = t + 1u) {
                let xv = rd_i8_a(a_words, x_off + u32(bw_tab[pos_off + t]));
                lane_dot = lane_dot + select(xv, -xv, ((m8 >> t) & 1u) != 0u);
              }
            } else {
              let q_off = 240u + (code - 3840u) * 4u;
              let i0 = u32(bw_tab[q_off]);
              let i1 = u32(bw_tab[q_off + 1u]);
              let s0 = bw_tab[q_off + 2u];
              let s1 = bw_tab[q_off + 3u];
              lane_dot = lane_dot + s0 * rd_i8_a(a_words, x_off + i0) + s1 * rd_i8_a(a_words, x_off + i1);
            }
          }
        }
      }
    }
    sh_dot[lid.x] = lane_dot;
    workgroupBarrier();
    if (is_active && lane == 0u && ms.x != 0) {
      let bl = row_in_wg << 3u;
      let g_dot = sh_dot[bl] + sh_dot[bl + 1u] + sh_dot[bl + 2u] + sh_dot[bl + 3u]
                + sh_dot[bl + 4u] + sh_dot[bl + 5u] + sh_dot[bl + 6u] + sh_dot[bl + 7u];
      let prod = i128_mul_i64_i64(i64_from_i32(g_dot), vec2<u32>(u32(ms.x), 0u));
      let sh = ms.y + 28;
      if (sh >= 0) {
        acc = u128_add(acc, u128_shl(prod, u32(min(sh, 60))));
      } else {
        acc = u128_add(acc, i128_shr_s(prod, u32(min(-sh, 120))));
      }
    }
    workgroupBarrier();
  }
  if (is_active && lane == 0u) {
    let q28 = sdiv127_i128(i128_mul_i128_i64(acc, max_abs));
    out_q16[out_idx] = clamp_i32_from_i128(i128_shr_s(q28, 28u));
  }
}
`;

/** 6. Pillar 3: Exact `2I` Quantizer + `S³` 9-Class `RatPoly16` Attention (zero softmax). */
export const WGSL_QSA_QUANT_2I = /* wgsl */ `
${WGSL_I128_PREAMBLE}

struct Q2iParams {
  n_q_blk: u32,
  n_k_blk: u32,
  q_off: u32,
  k_off: u32,
  q_idx_off: u32,
  q_gain_off: u32,
  k_idx_off: u32,
  k_gain_off: u32,
};

@group(0) @binding(0) var<uniform> params: Q2iParams;
@group(0) @binding(1) var<storage, read> qk_buf: array<i32>;
@group(0) @binding(2) var<storage, read> tab_2i: array<i32>; // [zphi_a:480, zphi_b:480, coset:120]
@group(0) @binding(3) var<storage, read_write> idx_gain_out: array<u32>; // [idx..., gain...]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let total = params.n_q_blk + params.n_k_blk;
  if (i >= total) { return; }
  let is_q = i < params.n_q_blk;
  let bi = select(i - params.n_q_blk, i, is_q);
  let x_base = select(params.k_off, params.q_off, is_q) + bi * 4u;
  let x = array<i32, 4>(qk_buf[x_base], qk_buf[x_base + 1u], qk_buf[x_base + 2u], qk_buf[x_base + 3u]);

  var norm_sq = vec4<u32>(0u, 0u, 0u, 0u);
  for (var k = 0u; k < 4u; k = k + 1u) {
    let av = i64_abs(i64_from_i32(x[k]));
    norm_sq = u128_add(norm_sq, u128_mul_u64_u64(av, av));
  }
  let idx_dst = select(params.k_idx_off, params.q_idx_off, is_q) + bi;
  let g_dst = select(params.k_gain_off, params.q_gain_off, is_q) + bi;
  if ((norm_sq.x | norm_sq.y | norm_sq.z | norm_sq.w) == 0u) {
    idx_gain_out[idx_dst] = 0u;
    idx_gain_out[g_dst] = 0u;
    return;
  }
  let g64 = isqrt_u128(norm_sq);
  idx_gain_out[g_dst] = select(g64.x, 0xffffffffu, g64.y != 0u);

  var best_idx = 0u;
  var best_dot = vec4<u32>(0u, 0u, 0u, 0u);
  var have_best = false;
  let phi_half = vec2<u32>(PHI_Q30_HALF_LO, 0u);
  for (var b = 0u; b < 30u; b = b + 1u) {
    for (var ph = 0u; ph < 2u; ph = ph + 1u) {
      let id = u32(tab_2i[960u + b * 4u + ph]);
      var a2 = vec2<u32>(0u, 0u);
      var b2 = vec2<u32>(0u, 0u);
      let c_base = id * 4u;
      for (var k = 0u; k < 4u; k = k + 1u) {
        let xv = i64_from_i32(x[k]);
        a2 = u64_add(a2, i64_mul_i32(xv, tab_2i[c_base + k]));
        b2 = u64_add(b2, i64_mul_i32(xv, tab_2i[480u + c_base + k]));
      }
      let dot_q30 = u128_add(u128_shl(i128_from_i64(a2), 29u), i128_mul_i64_i64(b2, phi_half));
      let neg_d = i128_is_neg(dot_q30);
      let abs_d = select(dot_q30, i128_neg(dot_q30), neg_d);
      let is_gt = u128_ge(abs_d, best_dot) && ((abs_d.x != best_dot.x) || (abs_d.y != best_dot.y) || (abs_d.z != best_dot.z) || (abs_d.w != best_dot.w));
      if (!have_best || is_gt) {
        have_best = true;
        best_dot = abs_d;
        best_idx = select(u32(tab_2i[960u + b * 4u + ph + 2u]), id, !neg_d);
      }
    }
  }
  idx_gain_out[idx_dst] = best_idx;
}
`;

export const WGSL_QSA_ATTEND_RATPOLY16 = /* wgsl */ `
${WGSL_I128_PREAMBLE}
${WGSL_LUT_HELPERS}

struct QsaParams {
  nh: u32,
  nhkv: u32,
  hd: u32,
  seq_len: u32,
  use_s3_and_mode: u32, // bit0=use_s3, bits[1..2]=qsa_mode (0=cubic, 1=ratpoly8, 2=ratpoly16)
  lut_base_or_bias: i32, // cubic bias_q16 (lut_base is always 0!)
  kv_k_off: u32,
  kv_v_off: u32,
};

struct QsaExtra {
  q_off: u32,
  gate_off: u32,
  s3_off: u32,
  out_off: u32,
  k_gain_base_off: u32,
  k_idx_base_off: u32,
  kv_stride_override: u32, // 0 => nhkv * hd
  pad: u32,
};

@group(0) @binding(0) var<uniform> params: QsaParams;
@group(0) @binding(1) var<storage, read> qn: array<i32>;
@group(0) @binding(2) var<storage, read> gate: array<i32>;
@group(0) @binding(3) var<storage, read> kv_buf: array<i32>;
@group(0) @binding(4) var<storage, read> q_idx_g: array<u32>; // [q_idx: nh*n_blk, q_gain: nh*n_blk]
@group(0) @binding(5) var<storage, read> k_idx_g: array<u32>; // [k_idx: max_ctx*k_blk_stride, k_gain: ...]
@group(0) @binding(6) var<storage, read> rel_class_lut: array<u32>; // 14400 entries (0..8)
@group(0) @binding(7) var<storage, read> s3_class: array<i32>; // [nh * 9] at extra.s3_off
@group(0) @binding(8) var<storage, read> lut_buf: array<i32>;
@group(0) @binding(9) var<storage, read_write> out_gated: array<i32>;
@group(0) @binding(10) var<uniform> extra: QsaExtra;

var<workgroup> scores: array<i32, 2048>;
var<workgroup> wts: array<i32, 2048>;

@compute @workgroup_size(64)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wgid: vec3<u32>
) {
  let h = wgid.x;
  let tid = lid.x;
  if (h >= params.nh) { return; }
  let hd = params.hd;
  let nhkv = params.nhkv;
  let kvh = h / (params.nh / nhkv);
  let kv_stride = select(params.kv_k_off * 0u + nhkv * hd, extra.kv_stride_override, extra.kv_stride_override != 0u);
  let n_blk = hd >> 2u;
  let k_blk_stride = nhkv * n_blk;
  let inv_sqrt_hd = isqrt_u128(u128_div(u128_shl(vec4<u32>(1u, 0u, 0u, 0u), 64u), vec4<u32>(hd, 0u, 0u, 0u)));
  let q_blk_cnt = params.nh * n_blk;
  let use_s3 = (params.use_s3_and_mode & 1u) != 0u;
  let qsa_mode = (params.use_s3_and_mode >> 1u) & 3u;

  for (var t = tid; t < params.seq_len; t = t + 64u) {
    let kt_base = params.kv_k_off + t * kv_stride + kvh * hd;
    var dot = vec4<u32>(0u, 0u, 0u, 0u);
    for (var i = 0u; i < hd; i = i + 1u) {
      dot = u128_add(dot, i128_mul_i64_i64(i64_from_i32(qn[extra.q_off + h * hd + i]), i64_from_i32(kv_buf[kt_base + i])));
    }
    var s_val = clamp_i32_from_i128(i128_shr_s(i128_mul_i128_i64(i128_shr_s(dot, 16u), inv_sqrt_hd), 32u));
    if (use_s3) {
      var s3_q32 = vec4<u32>(0u, 0u, 0u, 0u);
      let k_base = t * k_blk_stride + kvh * n_blk;
      for (var b = 0u; b < n_blk; b = b + 1u) {
        let qi = q_idx_g[h * n_blk + b];
        let ki = k_idx_g[extra.k_idx_base_off + k_base + b];
        let qg = q_idx_g[q_blk_cnt + h * n_blk + b];
        let kg = k_idx_g[extra.k_gain_base_off + k_base + b];
        let cls = rel_class_lut[qi * 120u + ki];
        let gp_q16 = u128_shr(u128_mul_u64_u64(vec2<u32>(qg, 0u), vec2<u32>(kg, 0u)), 16u);
        let term = i128_mul_i128_i64(gp_q16, i64_from_i32(s3_class[extra.s3_off + h * 9u + cls]));
        s3_q32 = u128_add(s3_q32, term);
      }
      let s3_q16 = clamp_i32_from_i128(i128_shr_s(i128_mul_i128_i64(i128_shr_s(s3_q32, 16u), inv_sqrt_hd), 32u));
      s_val = sat_add_i32(s_val, s3_q16);
    }
    scores[t] = s_val;
  }
  workgroupBarrier();

  if (tid == 0u) {
    if (qsa_mode == 0u) {
      // CubicRational: u = clamp(s + bias, 0, 16*Q16_ONE), w = u^3 / (sum(u^3) + 7)
      let bias = params.lut_base_or_bias;
      let cap = u32(16 * Q16_ONE);
      var sum_u3 = vec4<u32>(0u, 0u, 0u, 0u);
      for (var t = 0u; t < params.seq_len; t = t + 1u) {
        let sb = sat_add_i32(scores[t], bias);
        var uv = 0u;
        if (sb > 0) { uv = min(u32(sb), cap); }
        let u = vec4<u32>(uv, 0u, 0u, 0u);
        let u2 = u128_shr(u128_mul_u64_u64(vec2<u32>(u.x, u.y), vec2<u32>(u.x, u.y)), 16u);
        let u3 = u128_shr(u128_mul_u64_u64(vec2<u32>(u2.x, u2.y), vec2<u32>(u.x, u.y)), 16u);
        wts[t] = i32(u3.x);
        sum_u3 = u128_add(sum_u3, u3);
      }
      let den = u128_add(sum_u3, vec4<u32>(7u, 0u, 0u, 0u));
      for (var t = 0u; t < params.seq_len; t = t + 1u) {
        let wn = u128_shl(vec4<u32>(bitcast<u32>(wts[t]), 0u, 0u, 0u), 16u);
        let w = u128_div(wn, den);
        wts[t] = select(Q16_ONE, i32(w.x), w.y == 0u && w.x <= u32(Q16_ONE));
      }
    } else if (qsa_mode == 1u) {
      // RatPoly8: max-centered (1 + (s - m) / 8)^8 in Q16
      var mx = scores[0];
      for (var t = 1u; t < params.seq_len; t = t + 1u) { if (scores[t] > mx) { mx = scores[t]; } }
      var sum = vec4<u32>(0u, 0u, 0u, 0u);
      for (var t = 0u; t < params.seq_len; t = t + 1u) {
        let d = u64_sub(i64_from_i32(scores[t]), i64_from_i32(mx));
        let ur = u64_add(i64_from_i32(Q16_ONE), i64_shr_s(d, 3u));
        var u_val = 0u;
        if (!i64_is_neg(ur)) { u_val = select(u32(Q16_ONE), ur.x, ur.y == 0u && ur.x <= u32(Q16_ONE)); }
        var u = vec4<u32>(u_val, 0u, 0u, 0u);
        u = u128_shr(u128_mul_u64_u64(vec2<u32>(u.x, u.y), vec2<u32>(u.x, u.y)), 16u);
        u = u128_shr(u128_mul_u64_u64(vec2<u32>(u.x, u.y), vec2<u32>(u.x, u.y)), 16u);
        u = u128_shr(u128_mul_u64_u64(vec2<u32>(u.x, u.y), vec2<u32>(u.x, u.y)), 16u);
        wts[t] = i32(u.x);
        sum = u128_add(sum, u);
      }
      let den = u128_add(sum, vec4<u32>(1u, 0u, 0u, 0u));
      for (var t = 0u; t < params.seq_len; t = t + 1u) {
        let wn = u128_shl(vec4<u32>(bitcast<u32>(wts[t]), 0u, 0u, 0u), 16u);
        let w = u128_div(wn, den);
        wts[t] = select(Q16_ONE, i32(w.x), w.y == 0u && w.x <= u32(Q16_ONE));
      }
    } else {
      // RatPoly16: max-centered (1 + (s - m) / 16)^16 in Q20
      var mx = scores[0];
      for (var t = 1u; t < params.seq_len; t = t + 1u) { if (scores[t] > mx) { mx = scores[t]; } }
      let q20_one = 1048576;
      var sum = vec4<u32>(0u, 0u, 0u, 0u);
      for (var t = 0u; t < params.seq_len; t = t + 1u) {
        let d = u64_sub(i64_from_i32(scores[t]), i64_from_i32(mx));
        let ur = u64_add(i64_from_i32(q20_one), d);
        var u_val = 0u;
        if (!i64_is_neg(ur)) { u_val = select(u32(q20_one), ur.x, ur.y == 0u && ur.x <= u32(q20_one)); }
        var u = vec4<u32>(u_val, 0u, 0u, 0u);
        u = u128_shr(u128_mul_u64_u64(vec2<u32>(u.x, u.y), vec2<u32>(u.x, u.y)), 20u);
        u = u128_shr(u128_mul_u64_u64(vec2<u32>(u.x, u.y), vec2<u32>(u.x, u.y)), 20u);
        u = u128_shr(u128_mul_u64_u64(vec2<u32>(u.x, u.y), vec2<u32>(u.x, u.y)), 20u);
        u = u128_shr(u128_mul_u64_u64(vec2<u32>(u.x, u.y), vec2<u32>(u.x, u.y)), 20u);
        wts[t] = i32(u.x);
        sum = u128_add(sum, u);
      }
      let den = u128_add(sum, vec4<u32>(1u, 0u, 0u, 0u));
      for (var t = 0u; t < params.seq_len; t = t + 1u) {
        let wn = u128_shl(vec4<u32>(bitcast<u32>(wts[t]), 0u, 0u, 0u), 16u);
        let w = u128_div(wn, den);
        wts[t] = select(Q16_ONE, i32(w.x), w.y == 0u && w.x <= u32(Q16_ONE));
      }
    }
  }
  workgroupBarrier();

  for (var i = tid; i < hd; i = i + 64u) {
    var acc = vec4<u32>(0u, 0u, 0u, 0u);
    for (var t = 0u; t < params.seq_len; t = t + 1u) {
      let vt = kv_buf[params.kv_v_off + t * kv_stride + kvh * hd + i];
      acc = u128_add(acc, i128_mul_i64_i64(i64_from_i32(wts[t]), i64_from_i32(vt)));
    }
    let o_q16 = clamp_i32_from_i128(i128_shr_s(acc, 16u));
    let g_q16 = lut_sigmoid_q16(gate[extra.gate_off + h * hd + i], 0u);
    out_gated[extra.out_off + h * hd + i] = clamp_i32_from_i64(i64_shr_s(i64_mul_i32(i64_from_i32(o_q16), g_q16), 16u));
  }
}
`;

// ---------------------------------------------------------------------------
// Remaining Pure-Integer Serving Kernels (1:1 port of q40_serve.cu, ZERO FP)
// ---------------------------------------------------------------------------

/** 7. Exact `INT4_BP_G64` MatVec (36 B/64 w — used by micro fixture). */
export const WGSL_INT4_BP_G64_MATVEC = /* wgsl */ `
${WGSL_I128_PREAMBLE}

struct MatvecParams {
  k: u32, n_out: u32, w_word_off: u32, pos_off: u32, neg_off: u32, max_off: u32, out_off: u32, row_start: u32,
};
@group(0) @binding(0) var<uniform> params: MatvecParams;
@group(0) @binding(1) var<storage, read> act_pos: array<u32>;
@group(0) @binding(2) var<storage, read> act_neg: array<u32>;
@group(0) @binding(3) var<storage, read> act_max: array<u32>;
@group(0) @binding(4) var<storage, read> w_slab: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_q16: array<i32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= params.n_out) { return; }
  let max_abs = vec2<u32>(act_max[params.max_off], act_max[params.max_off + 1u]);
  if ((max_abs.x | max_abs.y) == 0u) { out_q16[params.out_off + params.row_start + row] = 0; return; }
  let n_groups = params.k >> 6u;
  let row_base = params.w_word_off + row * (n_groups * 9u);
  var acc = vec4<u32>(0u, 0u, 0u, 0u);
  for (var g = 0u; g < n_groups; g = g + 1u) {
    let gp = row_base + g * 9u;
    let sq = w_slab[gp + 8u];
    let mant = sq & 0xffffu;
    if (mant == 0u) { continue; }
    let shift_raw = (sq >> 16u) & 0xffu;
    let shift = i32(shift_raw) - select(0, 256, (shift_raw & 0x80u) != 0u);
    var g_dot: i32 = 0;
    for (var hi = 0u; hi < 2u; hi = hi + 1u) {
      let ws = w_slab[gp + hi];
      let wb0 = w_slab[gp + 2u + hi];
      let wb1 = w_slab[gp + 4u + hi];
      let wb2 = w_slab[gp + 6u + hi];
      let xp_base = params.pos_off + g * 14u + hi;
      let xn_base = params.neg_off + g * 14u + hi;
      for (var b = 0u; b < 7u; b = b + 1u) {
        let xp = act_pos[xp_base + b * 2u];
        let xn = act_neg[xn_base + b * 2u];
        let same = (xp & ~ws) | (xn & ws);
        let opp  = (xp & ws) | (xn & ~ws);
        let c = (i32(countOneBits(same & wb0)) - i32(countOneBits(opp & wb0)))
              + ((i32(countOneBits(same & wb1)) - i32(countOneBits(opp & wb1))) << 1u)
              + ((i32(countOneBits(same & wb2)) - i32(countOneBits(opp & wb2))) << 2u);
        g_dot = g_dot + (c << b);
      }
    }
    let prod = i128_mul_i64_i64(i64_from_i32(g_dot), vec2<u32>(mant, 0u));
    let sh = shift + 28;
    if (sh >= 0) { acc = u128_add(acc, u128_shl(prod, u32(min(sh, 60)))); }
    else { acc = u128_add(acc, i128_shr_s(prod, u32(min(-sh, 120)))); }
  }
  let q28 = sdiv127_i128(i128_mul_i128_i64(acc, max_abs));
  out_q16[params.out_off + params.row_start + row] = clamp_i32_from_i128(i128_shr_s(q28, 28u));
}
`;

/** 8. Exact `TERNARY_BP_G256` Batched MoE MatVec (68 B/256 w — used by micro fixture). */
export const WGSL_TERNARY_BP_G256_BATCH = /* wgsl */ `
${WGSL_I128_PREAMBLE}

struct MoeBpParams {
  k: u32, n_out: u32, field_word_off: u32, exp_word_stride: u32,
  act_batched: u32, pos_off: u32, neg_off: u32, max_off: u32,
};
@group(0) @binding(0) var<uniform> params: MoeBpParams;
@group(0) @binding(1) var<storage, read> act_pos: array<u32>;
@group(0) @binding(2) var<storage, read> act_neg: array<u32>;
@group(0) @binding(3) var<storage, read> act_max: array<u32>;
@group(0) @binding(4) var<storage, read> moe_active: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_q16: array<i32>;
@group(0) @binding(6) var<uniform> out_info: vec4<u32>; // x=out_off

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  let slot = gid.z;
  if (row >= params.n_out) { return; }
  let k = params.k;
  let m_off = params.max_off + select(0u, slot * 2u, params.act_batched != 0u);
  let max_abs = vec2<u32>(act_max[m_off], act_max[m_off + 1u]);
  let out_idx = out_info.x + slot * params.n_out + row;
  if ((max_abs.x | max_abs.y) == 0u) { out_q16[out_idx] = 0; return; }
  let bp_words = (k >> 6u) * 14u;
  let p_base = params.pos_off + select(0u, slot * bp_words, params.act_batched != 0u);
  let n_base = params.neg_off + select(0u, slot * bp_words, params.act_batched != 0u);
  let n_groups = k >> 8u;
  let row_base = slot * params.exp_word_stride + params.field_word_off + row * (n_groups * 17u);
  var acc = vec4<u32>(0u, 0u, 0u, 0u);
  for (var g = 0u; g < n_groups; g = g + 1u) {
    let gp = row_base + g * 17u;
    let sq = moe_active[gp + 16u];
    let mant = sq & 0xffffu;
    if (mant == 0u) { continue; }
    let shift_raw = (sq >> 16u) & 0xffu;
    let shift = i32(shift_raw) - select(0, 256, (shift_raw & 0x80u) != 0u);
    var g_dot: i32 = 0;
    for (var hl = 0u; hl < 8u; hl = hl + 1u) {
      let lane64 = (g << 2u) + (hl >> 1u);
      let hi = hl & 1u;
      let wp = moe_active[gp + hl];
      let wn = moe_active[gp + 8u + hl];
      let xp_base = p_base + lane64 * 14u + hi;
      let xn_base = n_base + lane64 * 14u + hi;
      for (var b = 0u; b < 7u; b = b + 1u) {
        let xp = act_pos[xp_base + b * 2u];
        let xn = act_neg[xn_base + b * 2u];
        let c = i32(countOneBits(xp & wp)) - i32(countOneBits(xp & wn))
              - i32(countOneBits(xn & wp)) + i32(countOneBits(xn & wn));
        g_dot = g_dot + (c << b);
      }
    }
    let prod = i128_mul_i64_i64(i64_from_i32(g_dot), vec2<u32>(mant, 0u));
    let sh = shift + 28;
    if (sh >= 0) { acc = u128_add(acc, u128_shl(prod, u32(min(sh, 60)))); }
    else { acc = u128_add(acc, i128_shr_s(prod, u32(min(-sh, 120)))); }
  }
  let q28 = sdiv127_i128(i128_mul_i128_i64(acc, max_abs));
  out_q16[out_idx] = clamp_i32_from_i128(i128_shr_s(q28, 28u));
}
`;

/** 9. Exact Grouped RMSNorm (Q16, eps_q32 = 4295). */
export const WGSL_GROUPED_RMSNORM = /* wgsl */ `
${WGSL_I128_PREAMBLE}

struct RmsParams {
  n_groups: u32, group_len: u32, eps_lo: u32, eps_hi: u32,
  x_off: u32, w_off: u32, out_off: u32, w_stride_mode: u32, // 0: w[g*gl+i], 1: w[i] (shared across groups)
};
@group(0) @binding(0) var<uniform> params: RmsParams;
@group(0) @binding(1) var<storage, read> x_buf: array<i32>;
@group(0) @binding(2) var<storage, read> w_buf: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<i32>;

var<workgroup> ssum: array<vec4<u32>, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
  let g = wgid.x;
  let tid = lid.x;
  if (g >= params.n_groups) { return; }
  let gl = params.group_len;
  let xg = params.x_off + g * gl;
  let wg = params.w_off + select(g * gl, 0u, params.w_stride_mode != 0u);
  let og = params.out_off + g * gl;
  var sum = vec4<u32>(0u, 0u, 0u, 0u);
  for (var i = tid; i < gl; i = i + 256u) {
    let av = i64_abs(i64_from_i32(x_buf[xg + i]));
    sum = u128_add(sum, u128_mul_u64_u64(av, av));
  }
  ssum[tid] = sum;
  workgroupBarrier();
  var s = 128u;
  while (s > 0u) {
    if (tid < s) { ssum[tid] = u128_add(ssum[tid], ssum[tid + s]); }
    workgroupBarrier();
    s = s >> 1u;
  }
  let mean_q32 = u128_add(u128_div(ssum[0], vec4<u32>(gl, 0u, 0u, 0u)), vec4<u32>(params.eps_lo, params.eps_hi, 0u, 0u));
  var rms = isqrt_u128(mean_q32);
  if ((rms.x | rms.y) == 0u) { rms = vec2<u32>(1u, 0u); }
  for (var i = tid; i < gl; i = i + 256u) {
    let xn = sdiv_i128_u64(u128_shl(i128_from_i32(x_buf[xg + i]), 16u), rms);
    out_buf[og + i] = clamp_i32_from_i128(i128_shr_s(i128_mul_i128_i64(xn, i64_from_i32(w_buf[wg + i])), 16u));
  }
}
`;

/** 10. SiLU(x[i] / div_hc) in place. */
export const WGSL_SILU_DIV_HC = /* wgsl */ `
${WGSL_I128_PREAMBLE}
${WGSL_LUT_HELPERS}
struct P { n: u32, div_hc: i32, off: u32, pad: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> lut_buf: array<i32>;
@group(0) @binding(2) var<storage, read_write> x_buf: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.n) { return; }
  let idx = params.off + gid.x;
  x_buf[idx] = lut_silu_q16(x_buf[idx] / params.div_hc, 0u);
}
`;

/** 11. HC Gate Mean: mixed[i] = sum_c ((xn[c*d+i] * sigmoid(gate[c*d+i])) >> 16) / hc. */
export const WGSL_HC_GATE_MEAN = /* wgsl */ `
${WGSL_I128_PREAMBLE}
${WGSL_LUT_HELPERS}
struct P { d: u32, hc: u32, xn_off: u32, gate_off: u32, out_off: u32, pad0: u32, pad1: u32, pad2: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> xn: array<i32>;
@group(0) @binding(2) var<storage, read> gate: array<i32>;
@group(0) @binding(3) var<storage, read> lut_buf: array<i32>;
@group(0) @binding(4) var<storage, read_write> mixed: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.d) { return; }
  var acc: i32 = 0;
  for (var c = 0u; c < params.hc; c = c + 1u) {
    let g = lut_sigmoid_q16(gate[params.gate_off + c * params.d + i], 0u);
    let gv = i32(i64_shr_s(i64_mul_i32(i64_from_i32(xn[params.xn_off + c * params.d + i]), g), 16u).x);
    acc = acc + gv;
  }
  mixed[params.out_off + i] = acc / i32(params.hc);
}
`;

/** 12. HC Combine: res_hc[c*d+i] += (block_out[i] * 2*sigmoid(inject_raw[c]/hc)) >> 16. */
export const WGSL_HC_COMBINE = /* wgsl */ `
${WGSL_I128_PREAMBLE}
${WGSL_LUT_HELPERS}
struct P { d: u32, hc: u32, res_off: u32, bo_off: u32, inj_off: u32, pad0: u32, pad1: u32, pad2: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> block_out: array<i32>;
@group(0) @binding(2) var<storage, read> inject_raw: array<i32>;
@group(0) @binding(3) var<storage, read> lut_buf: array<i32>;
@group(0) @binding(4) var<storage, read_write> res_hc: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let total = params.d * params.hc;
  if (idx >= total) { return; }
  let c = idx / params.d;
  let i = idx - c * params.d;
  let inj = inject_raw[params.inj_off + c] / i32(params.hc);
  let w = 2 * lut_sigmoid_q16(inj, 0u);
  let add = clamp_i32_from_i64(i64_shr_s(i64_mul_i32(i64_from_i32(block_out[params.bo_off + i]), w), 16u));
  res_hc[params.res_off + idx] = sat_add_i32(res_hc[params.res_off + idx], add);
}
`;

/** 13. PLE Signed-Sqrt Gate Apply (exact match to q40_serve.cu:1413). */
export const WGSL_PLE_GATE_APPLY = /* wgsl */ `
${WGSL_I128_PREAMBLE}
${WGSL_LUT_HELPERS}
struct P { d: u32, kn_off: u32, qn_off: u32, val_off: u32, out_off: u32, pad0: u32, pad1: u32, pad2: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> kn: array<i32>;
@group(0) @binding(2) var<storage, read> qn: array<i32>;
@group(0) @binding(3) var<storage, read> val: array<i32>;
@group(0) @binding(4) var<storage, read> lut_buf: array<i32>;
@group(0) @binding(5) var<storage, read_write> gated: array<i32>;
var<workgroup> sdot: array<vec4<u32>, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
  let c = wgid.x;
  let tid = lid.x;
  let d = params.d;
  let kc = params.kn_off + c * d;
  let qc = params.qn_off + c * d;
  var dot = vec4<u32>(0u, 0u, 0u, 0u);
  for (var i = tid; i < d; i = i + 256u) {
    dot = u128_add(dot, i128_mul_i64_i64(i64_from_i32(kn[kc + i]), i64_from_i32(qn[qc + i])));
  }
  sdot[tid] = dot;
  workgroupBarrier();
  var s = 128u;
  while (s > 0u) {
    if (tid < s) { sdot[tid] = u128_add(sdot[tid], sdot[tid + s]); }
    workgroupBarrier();
    s = s >> 1u;
  }
  let inv_sqrt_d = isqrt_u128(u128_div(u128_shl(vec4<u32>(1u, 0u, 0u, 0u), 64u), vec4<u32>(d, 0u, 0u, 0u)));
  let s_q16_128 = i128_shr_s(i128_mul_i128_i64(i128_shr_s(sdot[0], 16u), inv_sqrt_d), 32u);
  let s_q16 = vec2<u32>(s_q16_128.x, s_q16_128.y);
  let neg = i64_is_neg(s_q16);
  let abs_s = i64_abs(s_q16);
  var abs_q32 = u128_shl(vec4<u32>(abs_s.x, abs_s.y, 0u, 0u), 16u);
  if (!u128_ge(abs_q32, vec4<u32>(4295u, 0u, 0u, 0u))) { abs_q32 = vec4<u32>(4295u, 0u, 0u, 0u); }
  let mag = i32(isqrt_u128(abs_q32).x);
  let sg = select(mag, -mag, neg);
  let g = lut_sigmoid_q16(sg, 0u);
  let oc = params.out_off + c * d;
  for (var i = tid; i < d; i = i + 256u) {
    gated[oc + i] = clamp_i32_from_i64(i64_shr_s(i64_mul_i32(i64_from_i32(val[params.val_off + i]), g), 16u));
  }
}
`;

/** 14. PLE Dilated Causal Conv1d Update + Residual Add. */
export const WGSL_PLE_CONV_UPDATE_ADD = /* wgsl */ `
${WGSL_I128_PREAMBLE}
${WGSL_LUT_HELPERS}
struct P { hc_dim: u32, kern: u32, dil: u32, norm_off: u32, gated_off: u32, cw_off: u32, res_off: u32, hist_off: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> norm_g: array<i32>;
@group(0) @binding(2) var<storage, read> gated: array<i32>;
@group(0) @binding(3) var<storage, read> conv_w: array<i32>;
@group(0) @binding(4) var<storage, read> lut_buf: array<i32>;
@group(0) @binding(5) var<storage, read_write> ple_hist: array<i32>;
@group(0) @binding(6) var<storage, read_write> res_hc: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= params.hc_dim) { return; }
  let hist = (params.kern - 1u) * params.dil;
  var acc = vec2<u32>(0u, 0u);
  for (var k = 0u; k < params.kern; k = k + 1u) {
    let lag = (params.kern - 1u - k) * params.dil;
    var x: i32 = 0;
    if (lag == 0u) {
      x = norm_g[params.norm_off + c];
    } else {
      x = ple_hist[params.hist_off + (hist - lag) * params.hc_dim + c];
    }
    let w = conv_w[params.cw_off + c * params.kern + k];
    acc = u64_add(acc, i64_shr_s(i64_mul_i32(i64_from_i32(x), w), 16u));
  }
  let co = lut_silu_q16(clamp_i32_from_i64(acc), 0u);
  for (var h = 0u; h + 1u < hist; h = h + 1u) {
    ple_hist[params.hist_off + h * params.hc_dim + c] = ple_hist[params.hist_off + (h + 1u) * params.hc_dim + c];
  }
  ple_hist[params.hist_off + (hist - 1u) * params.hc_dim + c] = norm_g[params.norm_off + c];
  let r0 = sat_add_i32(res_hc[params.res_off + c], gated[params.gated_off + c]);
  res_hc[params.res_off + c] = sat_add_i32(r0, co);
}
`;

/** 15. SSM Causal Conv1d + SiLU (exact match to q40_serve.cu:1478). */
export const WGSL_SSM_CONV_SILU = /* wgsl */ `
${WGSL_I128_PREAMBLE}
${WGSL_LUT_HELPERS}
struct P { qkv_c: u32, conv_k: u32, qkv_off: u32, cw_off: u32, hist_off: u32, out_off: u32, pad0: u32, pad1: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> qkv: array<i32>;
@group(0) @binding(2) var<storage, read> conv_w: array<i32>;
@group(0) @binding(3) var<storage, read> lut_buf: array<i32>;
@group(0) @binding(4) var<storage, read_write> conv_hist: array<i32>;
@group(0) @binding(5) var<storage, read_write> qkv_s: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= params.qkv_c) { return; }
  let hist = params.conv_k - 1u;
  var acc = vec2<u32>(0u, 0u);
  for (var k = 0u; k < hist; k = k + 1u) {
    let x = conv_hist[params.hist_off + k * params.qkv_c + c];
    let w = conv_w[params.cw_off + c * params.conv_k + k];
    acc = u64_add(acc, i64_shr_s(i64_mul_i32(i64_from_i32(x), w), 16u));
  }
  let cur_x = qkv[params.qkv_off + c];
  acc = u64_add(acc, i64_shr_s(i64_mul_i32(i64_from_i32(cur_x), conv_w[params.cw_off + c * params.conv_k + hist]), 16u));
  qkv_s[params.out_off + c] = lut_silu_q16(clamp_i32_from_i64(acc), 0u);
  for (var k = 0u; k + 1u < hist; k = k + 1u) {
    conv_hist[params.hist_off + k * params.qkv_c + c] = conv_hist[params.hist_off + (k + 1u) * params.qkv_c + c];
  }
  conv_hist[params.hist_off + (hist - 1u) * params.qkv_c + c] = cur_x;
}
`;

/** 16. Per-Head L2 Norm (exact match to q40_serve.cu:1501). */
export const WGSL_L2_NORM_HEADS = /* wgsl */ `
${WGSL_I128_PREAMBLE}
struct P { n_heads: u32, head_dim: u32, eps_lo: u32, eps_hi: u32, src_off: u32, dst_off: u32, pad0: u32, pad1: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> src: array<i32>;
@group(0) @binding(2) var<storage, read_write> dst: array<i32>;
var<workgroup> ssum: array<vec4<u32>, 128>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
  let h = wgid.x;
  let tid = lid.x;
  if (h >= params.n_heads) { return; }
  let hd = params.head_dim;
  let xb = params.src_off + h * hd;
  let yb = params.dst_off + h * hd;
  var sum = vec4<u32>(0u, 0u, 0u, 0u);
  for (var i = tid; i < hd; i = i + 128u) {
    let av = i64_abs(i64_from_i32(src[xb + i]));
    sum = u128_add(sum, u128_mul_u64_u64(av, av));
  }
  ssum[tid] = sum;
  workgroupBarrier();
  var s = 64u;
  while (s > 0u) {
    if (tid < s) { ssum[tid] = u128_add(ssum[tid], ssum[tid + s]); }
    workgroupBarrier();
    s = s >> 1u;
  }
  var nrm = isqrt_u128(u128_add(ssum[0], vec4<u32>(params.eps_lo, params.eps_hi, 0u, 0u)));
  if ((nrm.x | nrm.y) == 0u) { nrm = vec2<u32>(1u, 0u); }
  for (var i = tid; i < hd; i = i + 128u) {
    dst[yb + i] = clamp_i32_from_i128(sdiv_i128_u64(u128_shl(i128_from_i32(src[xb + i]), 16u), nrm));
  }
}
`;

/** 17. Exact Q18 Gated DeltaNet Recurrence (1 CTA per v-head, uniform barriers for s_dim <= 128). */
export const WGSL_DELTANET_Q18_STEP = /* wgsl */ `
${WGSL_I128_PREAMBLE}
${WGSL_LUT_HELPERS}
struct P {
  nk: u32, nv: u32, s_dim: u32, eps_lo: u32,
  qn_off: u32, kn_off: u32, v_off: u32, ba_off: u32,
};
struct P2 {
  z_off: u32, a_off: u32, dt_off: u32, norm_off: u32,
  state_off: u32, out_off: u32, eps_hi: u32, pad: u32,
};
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> p2: P2;
@group(0) @binding(2) var<storage, read> qn: array<i32>;
@group(0) @binding(3) var<storage, read> kn: array<i32>;
@group(0) @binding(4) var<storage, read> qkv_s: array<i32>; // v at p.v_off
@group(0) @binding(5) var<storage, read> ba: array<i32>;
@group(0) @binding(6) var<storage, read> z_buf: array<i32>;
@group(0) @binding(7) var<storage, read> q16_w: array<i32>; // ssm_a, ssm_dt, ssm_norm
@group(0) @binding(8) var<storage, read> lut_buf: array<i32>;
@group(0) @binding(9) var<storage, read_write> state_q18: array<i32>;
@group(0) @binding(10) var<storage, read_write> attn_o: array<i32>;

var<workgroup> ssq: array<vec4<u32>, 128>;
var<workgroup> sraw: array<i32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
  let hv = wgid.x;
  let j = lid.x;
  let sd = p.s_dim;
  let is_active = (hv < p.nv) && (j < sd);
  let hk = hv % p.nk;
  var oh_raw: i32 = 0;
  var sq_j = vec4<u32>(0u, 0u, 0u, 0u);
  if (is_active) {
    let beta_q16 = lut_sigmoid_q16(ba[p.ba_off + hv], 0u);
    let sp_q16 = lut_softplus_q16(sat_add_i32(ba[p.ba_off + p.nv + hv], q16_w[p2.dt_off + hv]), 0u);
    let g_q16 = i32(i64_shr_s(i64_mul_i32(i64_from_i32(sp_q16), q16_w[p2.a_off + hv]), 16u).x);
    let dec_q16 = lut_decay_exp_q16(g_q16, 0u);

    let qh = p.qn_off + hk * sd;
    let kh = p.kn_off + hk * sd;
    let vh = p.v_off + hv * sd;
    let row_base = p2.state_off + (hv * sd + j) * sd;

    var sum_k = vec4<u32>(0u, 0u, 0u, 0u);
    for (var i = 0u; i < sd; i = i + 1u) {
      let sv = i32(i64_shr_s(i64_mul_i32(i64_from_i32(state_q18[row_base + i]), dec_q16), 16u).x);
      state_q18[row_base + i] = sv;
      sum_k = u128_add(sum_k, i128_mul_i64_i64(i64_from_i32(sv), i64_from_i32(kn[kh + i])));
    }
    let pred128 = i128_shr_s(sum_k, 18u);
    let pred_q16 = vec2<u32>(pred128.x, pred128.y);
    let err_q16 = u64_sub(i64_from_i32(qkv_s[vh + j]), pred_q16);
    let dj = clamp_i32_from_i64(i64_shr_s(i64_mul_i32(err_q16, beta_q16), 16u));

    var sum_q = vec4<u32>(0u, 0u, 0u, 0u);
    for (var i = 0u; i < sd; i = i + 1u) {
      let upd = i64_shr_s(i64_mul_i32(i64_from_i32(dj), kn[kh + i]), 14u);
      let sv = clamp_i32_from_i64(u64_add(i64_from_i32(state_q18[row_base + i]), upd));
      state_q18[row_base + i] = sv;
      sum_q = u128_add(sum_q, i128_mul_i64_i64(i64_from_i32(sv), i64_from_i32(qn[qh + i])));
    }
    let inv_sqrt_s = isqrt_u128(u128_div(u128_shl(vec4<u32>(1u, 0u, 0u, 0u), 64u), vec4<u32>(sd, 0u, 0u, 0u)));
    oh_raw = clamp_i32_from_i128(i128_shr_s(i128_mul_i128_i64(i128_shr_s(sum_q, 18u), inv_sqrt_s), 32u));
    let av = i64_abs(i64_from_i32(oh_raw));
    sq_j = u128_mul_u64_u64(av, av);
  }
  sraw[j] = oh_raw;
  ssq[j] = sq_j;
  workgroupBarrier();
  var s = 64u;
  while (s > 0u) {
    if (j < s) { ssq[j] = u128_add(ssq[j], ssq[j + s]); }
    workgroupBarrier();
    s = s >> 1u;
  }
  if (is_active) {
    let mean_q32 = u128_add(u128_div(ssq[0], vec4<u32>(sd, 0u, 0u, 0u)), vec4<u32>(p.eps_lo, p2.eps_hi, 0u, 0u));
    var rms = isqrt_u128(mean_q32);
    if ((rms.x | rms.y) == 0u) { rms = vec2<u32>(1u, 0u); }
    let xn = sdiv_i128_u64(u128_shl(i128_from_i32(sraw[j]), 16u), rms);
    let oh_norm = clamp_i32_from_i128(i128_shr_s(i128_mul_i128_i64(xn, i64_from_i32(q16_w[p2.norm_off + j])), 16u));
    let zg = lut_sigmoid_q16(z_buf[p2.z_off + hv * sd + j], 0u);
    attn_o[p2.out_off + hv * sd + j] = clamp_i32_from_i64(i64_shr_s(i64_mul_i32(i64_from_i32(oh_norm), zg), 16u));
  }
}
`;

/** 18. QSA Per-Head RMSNorm + Exact Q15 NeoX RoPE. */
export const WGSL_QSA_NORM_ROPE = /* wgsl */ `
${WGSL_I128_PREAMBLE}
struct P {
  nh: u32, nhkv: u32, hd: u32, rdim: u32,
  pos: u32, eps_lo: u32, eps_hi: u32, wqn_off: u32,
};
struct P2 {
  wkn_off: u32, qfull_off: u32, kcur_off: u32, qn_off: u32,
  gate_off: u32, kn_dst_off: u32, pad0: u32, pad1: u32,
};
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> p2: P2;
@group(0) @binding(2) var<storage, read> qfull: array<i32>;
@group(0) @binding(3) var<storage, read> kcur: array<i32>;
@group(0) @binding(4) var<storage, read> q16_w: array<i32>; // wqn, wkn
@group(0) @binding(5) var<storage, read> rope_cos: array<i32>; // i16 sign-extended to i32
@group(0) @binding(6) var<storage, read> rope_sin: array<i32>;
@group(0) @binding(7) var<storage, read_write> qn_buf: array<i32>;
@group(0) @binding(8) var<storage, read_write> gate_buf: array<i32>;
@group(0) @binding(9) var<storage, read_write> kn_buf: array<i32>;

var<workgroup> ssum: array<vec4<u32>, 256>;
var<workgroup> sh_dst: array<i32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>) {
  let h = wgid.x;
  let tid = lid.x;
  let hd = p.hd;
  let is_q = h < p.nh;
  let idx = select(h - p.nh, h, is_q);
  let src_base = select(p2.kcur_off + idx * hd, p2.qfull_off + idx * hd * 2u, is_q);
  let wn_base = select(p2.wkn_off, p.wqn_off, is_q);
  if (is_q) {
    for (var i = tid; i < hd; i = i + 256u) {
      gate_buf[p2.gate_off + idx * hd + i] = qfull[src_base + hd + i];
    }
  }
  var sum = vec4<u32>(0u, 0u, 0u, 0u);
  for (var i = tid; i < hd; i = i + 256u) {
    var v: i32 = 0;
    if (is_q) { v = qfull[src_base + i]; } else { v = kcur[src_base + i]; }
    let av = i64_abs(i64_from_i32(v));
    sum = u128_add(sum, u128_mul_u64_u64(av, av));
  }
  ssum[tid] = sum;
  workgroupBarrier();
  var s = 128u;
  while (s > 0u) {
    if (tid < s) { ssum[tid] = u128_add(ssum[tid], ssum[tid + s]); }
    workgroupBarrier();
    s = s >> 1u;
  }
  let mean_q32 = u128_add(u128_div(ssum[0], vec4<u32>(hd, 0u, 0u, 0u)), vec4<u32>(p.eps_lo, p.eps_hi, 0u, 0u));
  var rms = isqrt_u128(mean_q32);
  if ((rms.x | rms.y) == 0u) { rms = vec2<u32>(1u, 0u); }
  for (var i = tid; i < hd; i = i + 256u) {
    var v: i32 = 0;
    if (is_q) { v = qfull[src_base + i]; } else { v = kcur[src_base + i]; }
    let xn = sdiv_i128_u64(u128_shl(i128_from_i32(v), 16u), rms);
    sh_dst[i] = clamp_i32_from_i128(i128_shr_s(i128_mul_i128_i64(xn, i64_from_i32(q16_w[wn_base + i])), 16u));
  }
  workgroupBarrier();
  let half_rdim = p.rdim >> 1u;
  if (tid < half_rdim) {
    let x0 = i64_from_i32(sh_dst[tid]);
    let x1 = i64_from_i32(sh_dst[tid + half_rdim]);
    let c = rope_cos[p.pos * half_rdim + tid];
    let sn = rope_sin[p.pos * half_rdim + tid];
    sh_dst[tid] = i32(i64_shr_s(u64_sub(i64_mul_i32(x0, c), i64_mul_i32(x1, sn)), 15u).x);
    sh_dst[tid + half_rdim] = i32(i64_shr_s(u64_add(i64_mul_i32(x0, sn), i64_mul_i32(x1, c)), 15u).x);
  }
  workgroupBarrier();
  for (var i = tid; i < hd; i = i + 256u) {
    if (is_q) { qn_buf[p2.qn_off + idx * hd + i] = sh_dst[i]; }
    else { kn_buf[p2.kn_dst_off + idx * hd + i] = sh_dst[i]; }
  }
}
`;

/** 19. SwiGLU Q16: out[i] = (silu(g[i]) * u[i]) >> 16. */
export const WGSL_SWIGLU_Q16 = /* wgsl */ `
${WGSL_I128_PREAMBLE}
${WGSL_LUT_HELPERS}
struct P { n: u32, g_off: u32, u_off: u32, out_off: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> g_buf: array<i32>;
@group(0) @binding(2) var<storage, read> u_buf: array<i32>;
@group(0) @binding(3) var<storage, read> lut_buf: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  let s = lut_silu_q16(g_buf[params.g_off + i], 0u);
  out_buf[params.out_off + i] = clamp_i32_from_i64(i64_shr_s(i64_mul_i32(i64_from_i32(s), u_buf[params.u_off + i]), 16u));
}
`;

/** 20. Weighted Accumulate Q16 Batch (MoE combine). */
export const WGSL_WEIGHTED_ACCUM_BATCH = /* wgsl */ `
${WGSL_I128_PREAMBLE}
struct P { n: u32, n_used: u32, alpha_q16: i32, src_off: u32, w_off: u32, dst_off: u32, pad0: u32, pad1: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> src_batch: array<i32>;
@group(0) @binding(2) var<storage, read> rw: array<i32>;
@group(0) @binding(3) var<storage, read_write> dst: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  var acc: i32 = 0;
  for (var k = 0u; k < params.n_used; k = k + 1u) {
    let raw_w = rw[params.w_off + k];
    let wk = select(
      i32(i64_shr_s(i64_mul_i32(i64_from_i32(raw_w), params.alpha_q16), 16u).x),
      raw_w,
      params.alpha_q16 == 65536
    );
    let add = i32(i64_shr_s(i64_mul_i32(i64_from_i32(src_batch[params.src_off + k * params.n + i]), wk), 16u).x);
    acc = sat_add_i32(acc, add);
  }
  dst[params.dst_off + i] = acc;
}
`;

/** 21. Shared Expert Gate + Accumulate. */
export const WGSL_SHARED_GATE_ACCUM = /* wgsl */ `
${WGSL_I128_PREAMBLE}
${WGSL_LUT_HELPERS}
struct P { d: u32, moe_off: u32, sd_off: u32, sw_off: u32, cur_off: u32, pad0: u32, pad1: u32, pad2: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> sd: array<i32>;
@group(0) @binding(2) var<storage, read> sw: array<i32>;
@group(0) @binding(3) var<storage, read> cur: array<i32>;
@group(0) @binding(4) var<storage, read> lut_buf: array<i32>;
@group(0) @binding(5) var<storage, read_write> moe_out: array<i32>;
var<workgroup> sdot: array<vec4<u32>, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var dot = vec4<u32>(0u, 0u, 0u, 0u);
  for (var i = tid; i < params.d; i = i + 256u) {
    dot = u128_add(dot, i128_mul_i64_i64(i64_from_i32(sw[params.sw_off + i]), i64_from_i32(cur[params.cur_off + i])));
  }
  sdot[tid] = dot;
  workgroupBarrier();
  var s = 128u;
  while (s > 0u) {
    if (tid < s) { sdot[tid] = u128_add(sdot[tid], sdot[tid + s]); }
    workgroupBarrier();
    s = s >> 1u;
  }
  let sg_in = i32(i128_shr_s(sdot[0], 16u).x);
  let sg = lut_sigmoid_q16(sg_in, 0u);
  for (var i = tid; i < params.d; i = i + 256u) {
    let add = i32(i64_shr_s(i64_mul_i32(i64_from_i32(sd[params.sd_off + i]), sg), 16u).x);
    moe_out[params.moe_off + i] = sat_add_i32(moe_out[params.moe_off + i], add);
  }
}
`;

/** 22. Exact Parallel Router Top-K (exact tie-break + fixed decay_exp LUT domain -12/3072). */
export const WGSL_ROUTER_TOPK = /* wgsl */ `
${WGSL_I128_PREAMBLE}
${WGSL_LUT_HELPERS}
struct P { n_exp: u32, top_k: u32, logits_off: u32, ids_off: u32, w_off: u32, pad0: u32, pad1: u32, pad2: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> logits: array<i32>;
@group(0) @binding(2) var<storage, read> lut_buf: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_ids: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_w: array<i32>;

var<workgroup> s_log: array<i32, 256>;
var<workgroup> s_used: array<u32, 256>;
var<workgroup> s_val: array<i32, 256>;
var<workgroup> s_idx: array<u32, 256>;
var<workgroup> zvals: array<i32, 16>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  if (tid < params.n_exp) {
    s_log[tid] = logits[params.logits_off + tid];
    s_used[tid] = 0u;
  } else {
    s_log[tid] = I32_MIN;
    s_used[tid] = 1u;
  }
  workgroupBarrier();

  for (var k = 0u; k < params.top_k; k = k + 1u) {
    var bv = I32_MIN;
    var bi = 0x7fffffffu;
    if (tid < params.n_exp && s_used[tid] == 0u) {
      bv = s_log[tid];
      bi = tid;
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    workgroupBarrier();
    var s = 128u;
    while (s > 0u) {
      if (tid < s) {
        let ov = s_val[tid + s];
        let oi = s_idx[tid + s];
        if (oi != 0x7fffffffu && (s_idx[tid] == 0x7fffffffu || ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid]))) {
          s_val[tid] = ov;
          s_idx[tid] = oi;
        }
      }
      workgroupBarrier();
      s = s >> 1u;
    }
    if (tid == 0u) {
      let best_i = s_idx[0];
      zvals[k] = s_val[0];
      out_ids[params.ids_off + k] = i32(best_i);
      s_used[best_i] = 1u;
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let zmax = zvals[0];
    var sum = vec2<u32>(0u, 0u);
    for (var k = 0u; k < params.top_k; k = k + 1u) {
      let diff = clamp_i32_from_i64(u64_sub(i64_from_i32(zvals[k]), i64_from_i32(zmax)));
      let w = lut_decay_exp_q16(diff, 0u);
      out_w[params.w_off + k] = w;
      sum = u64_add(sum, vec2<u32>(bitcast<u32>(w), 0u));
    }
    let den = select(sum, vec2<u32>(4u, 0u), sum.y == 0u && sum.x < 4u);
    for (var k = 0u; k < params.top_k; k = k + 1u) {
      let num = u128_shl(vec4<u32>(bitcast<u32>(out_w[params.w_off + k]), 0u, 0u, 0u), 16u);
      out_w[params.w_off + k] = i32(u128_div(num, u128_from_u64(den)).x);
    }
  }
}
`;

/** 23. Exact Argmax i32 (tie-break: smallest index wins). */
export const WGSL_ARGMAX_I32 = /* wgsl */ `
${WGSL_I128_PREAMBLE}
struct P { n: u32, off: u32, pad0: u32, pad1: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> logits: array<i32>;
@group(0) @binding(2) var<storage, read_write> out_idx: array<i32>;
var<workgroup> sval: array<i32, 256>;
var<workgroup> sidx: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var bv = I32_MIN;
  var bi = 0x7fffffffu;
  for (var i = tid; i < params.n; i = i + 256u) {
    let v = logits[params.off + i];
    if (bi == 0x7fffffffu || v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  sval[tid] = bv; sidx[tid] = bi;
  workgroupBarrier();
  var s = 128u;
  while (s > 0u) {
    if (tid < s) {
      let ov = sval[tid + s]; let oi = sidx[tid + s];
      if (oi != 0x7fffffffu && (sidx[tid] == 0x7fffffffu || ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid]))) {
        sval[tid] = ov; sidx[tid] = oi;
      }
    }
    workgroupBarrier();
    s = s >> 1u;
  }
  if (tid == 0u) { out_idx[0] = i32(sidx[0]); }
}
`;

/** 24. Exact FNV-1a 64-bit hash over i32 logits (for 0-copy parity verification on GPU). */
export const WGSL_FNV1A64_I32 = /* wgsl */ `
${WGSL_I128_PREAMBLE}
struct P { n: u32, off: u32, pad0: u32, pad1: u32, };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read> data: array<i32>;
@group(0) @binding(2) var<storage, read_write> out_h: array<u32>; // [lo, hi]
@compute @workgroup_size(1)
fn main() {
  var h = vec2<u32>(0x84222325u, 0xcbf29ce4u);
  let prime = vec2<u32>(0x000001b3u, 0x00000100u);
  for (var i = 0u; i < params.n; i = i + 1u) {
    let w = bitcast<u32>(data[params.off + i]);
    for (var b = 0u; b < 4u; b = b + 1u) {
      h.x = h.x ^ ((w >> (b * 8u)) & 0xffu);
      let prod = u128_mul_u64_u64(h, prime);
      h = vec2<u32>(prod.x, prod.y);
    }
  }
  out_h[0] = h.x;
  out_h[1] = h.y;
}
`;

export const ALL_Q40_WGSL_SHADERS: readonly { name: string; code: string }[] = [
  { name: 'k_fwht_quant_bp64', code: WGSL_FWHT_QUANT_BP64 },
  { name: 'k_int4_bp_g256_matvec', code: WGSL_INT4_BP_G256_MATVEC },
  { name: 'k_e8_240_g256_matvec', code: WGSL_E8_240_G256_MATVEC },
  { name: 'k_e8_240_g512_matvec_batch', code: WGSL_E8_240_G512_BATCH },
  { name: 'k_bw16_4096_g512_matvec_batch', code: WGSL_BW16_4096_G512_BATCH },
  { name: 'k_qsa_quant_2i', code: WGSL_QSA_QUANT_2I },
  { name: 'k_qsa_attend_ratpoly16', code: WGSL_QSA_ATTEND_RATPOLY16 },
  { name: 'k_int4_bp_g64_matvec', code: WGSL_INT4_BP_G64_MATVEC },
  { name: 'k_ternary_bp_g256_matvec_batch', code: WGSL_TERNARY_BP_G256_BATCH },
  { name: 'k_grouped_rmsnorm', code: WGSL_GROUPED_RMSNORM },
  { name: 'k_silu_div_hc', code: WGSL_SILU_DIV_HC },
  { name: 'k_hc_gate_mean', code: WGSL_HC_GATE_MEAN },
  { name: 'k_hc_combine', code: WGSL_HC_COMBINE },
  { name: 'k_ple_gate_apply', code: WGSL_PLE_GATE_APPLY },
  { name: 'k_ple_conv_update_add', code: WGSL_PLE_CONV_UPDATE_ADD },
  { name: 'k_ssm_conv_silu', code: WGSL_SSM_CONV_SILU },
  { name: 'k_l2_norm_heads', code: WGSL_L2_NORM_HEADS },
  { name: 'k_deltanet_q18_step', code: WGSL_DELTANET_Q18_STEP },
  { name: 'k_qsa_norm_rope', code: WGSL_QSA_NORM_ROPE },
  { name: 'k_swiglu_q16', code: WGSL_SWIGLU_Q16 },
  { name: 'k_weighted_accum_q16_batch', code: WGSL_WEIGHTED_ACCUM_BATCH },
  { name: 'k_shared_gate_accum', code: WGSL_SHARED_GATE_ACCUM },
  { name: 'k_router_topk', code: WGSL_ROUTER_TOPK },
  { name: 'k_argmax_i32', code: WGSL_ARGMAX_I32 },
  { name: 'k_fnv1a64_i32', code: WGSL_FNV1A64_I32 },
];

// ---------------------------------------------------------------------------
// Table Builders (pure integer, shared with exact reference tests)
// ---------------------------------------------------------------------------

function buildE8FlatI32(): Int32Array {
  const e8 = makeE8256I8();
  const out = new Int32Array(e8.length);
  for (let i = 0; i < e8.length; i++) out[i] = e8[i];
  return out;
}

function buildBw16FlatI32(): Int32Array {
  const tab = makeBw16Tables();
  const out = new Int32Array(240 + 1024);
  for (let i = 0; i < 240; i++) out[i] = tab.rm8Pos[i];
  for (let i = 0; i < 1024; i++) out[240 + i] = tab.t1[i];
  return out;
}

function build2iTabFlatI32(): Int32Array {
  const out = new Int32Array(480 + 480 + 120);
  for (let i = 0; i < 480; i++) out[i] = Q40_2I_ZPHI_A[i];
  for (let i = 0; i < 480; i++) out[480 + i] = Q40_2I_ZPHI_B[i];
  for (let i = 0; i < 120; i++) out[960 + i] = Q40_2I_COSET[i];
  return out;
}

function decodeRelClassLutU32(): Uint32Array {
  const alpha = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  const rev = new Int16Array(128).fill(-1);
  for (let i = 0; i < alpha.length; i++) rev[alpha.charCodeAt(i)] = i;
  const bytes: number[] = [];
  for (let i = 0; i < Q40_S3_REL_CLASS_B64.length; i += 4) {
    const c0 = rev[Q40_S3_REL_CLASS_B64.charCodeAt(i)];
    const c1 = rev[Q40_S3_REL_CLASS_B64.charCodeAt(i + 1)];
    const c2 = Q40_S3_REL_CLASS_B64[i + 2] === '=' ? -1 : rev[Q40_S3_REL_CLASS_B64.charCodeAt(i + 2)];
    const c3 = Q40_S3_REL_CLASS_B64[i + 3] === '=' ? -1 : rev[Q40_S3_REL_CLASS_B64.charCodeAt(i + 3)];
    bytes.push((c0 << 2) | (c1 >>> 4));
    if (c2 >= 0) bytes.push(((c1 & 15) << 4) | (c2 >>> 2));
    if (c3 >= 0) bytes.push(((c2 & 3) << 6) | c3);
  }
  const out = new Uint32Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) out[i] = bytes[i];
  return out;
}

function buildLutBufI32(): Int32Array {
  const out = new Int32Array(257 * 3);
  for (let i = 0; i < 257; i++) {
    out[i] = Q40_LUT_SIGMOID[i];
    out[257 + i] = Q40_LUT_SOFTPLUS[i];
    out[514 + i] = Q40_LUT_DECAY_EXP[i];
  }
  return out;
}

// ---------------------------------------------------------------------------
// Complete 40-Layer Pure-Integer WebGPU Engine (`UorQ40WebGpuEngine`)
// ---------------------------------------------------------------------------

export const UORQ_KIND = {
  Q16_VEC: 1,
  INT4_BP_G64: 2,
  INT4_BP_G64_RAW: 3,
  TERNARY_BP_G256: 4,
  INT4_BP_G256: 6,
  E8_240_G256: 8,
  E8_240_G256_RAW: 12,
  BW16_4096_G512: 13,
  HYBRID_INT4_E8_RAW: 14,
  HYBRID_INT4_E8: 15,
  E8_240_G512: 17,
  PLE_HYBRID_SIGN1: 19,
} as const;

export interface UorQ40WebGpuConfig {
  readonly nLayer: number;
  readonly dModel: number;
  readonly hcMult: number;
  readonly hcLowRank: number;
  readonly vocabSize: number;
  readonly rmsEpsQ32: bigint;
  readonly nHead: number;
  readonly nHeadKv: number;
  readonly headDim: number;
  readonly ropeDim: number;
  readonly ropeFreqBase: number;
  readonly ssmDConv: number;
  readonly ssmDInner: number;
  readonly ssmDState: number;
  readonly ssmDtRank: number;
  readonly ssmNGroup: number;
  readonly nExpert: number;
  readonly nExpertUsed: number;
  readonly nFfExp: number;
  readonly nFfShexp: number;
  readonly isRecr: readonly boolean[];
  readonly pleLayer: number | null;
  readonly pleNgramSize: number;
  readonly pleHeadsPerNgram: number;
  readonly pleNHeads: number;
  readonly pleHeadDim: number;
  readonly pleConvKernel: number;
  readonly pleEosTokenId: bigint;
  readonly pleLayerMultipliers: readonly bigint[];
  readonly pleHeadOffsets: readonly bigint[];
  readonly pleHeadVocabSizes: readonly bigint[];
  readonly qsaCubicBiasQ16: number;
}

export function qwen4Config35B(): UorQ40WebGpuConfig {
  const isRecr: boolean[] = [];
  for (let i = 0; i < 40; i++) isRecr.push((i + 1) % 4 !== 0);
  return {
    nLayer: 40,
    dModel: 2048,
    hcMult: 4,
    hcLowRank: 256,
    vocabSize: 248320,
    rmsEpsQ32: 4295n,
    nHead: 16,
    nHeadKv: 2,
    headDim: 256,
    ropeDim: 64,
    ropeFreqBase: 10000000.0,
    ssmDConv: 4,
    ssmDInner: 4096,
    ssmDState: 128,
    ssmDtRank: 32,
    ssmNGroup: 16,
    nExpert: 256,
    nExpertUsed: 8,
    nFfExp: 512,
    nFfShexp: 512,
    isRecr,
    pleLayer: 1,
    pleNgramSize: 3,
    pleHeadsPerNgram: 8,
    pleNHeads: 16,
    pleHeadDim: 128,
    pleConvKernel: 4,
    pleEosTokenId: 248044n,
    pleLayerMultipliers: [23703573157769n, 20109073645365n, 8052911324071n],
    pleHeadOffsets: [
      0n, 10000019n, 20000098n, 30000201n, 40000322n, 50000461n, 60000602n, 70000771n,
      80000960n, 90001183n, 100001412n, 110001659n, 120001912n, 130002173n, 140002444n, 150002747n,
    ],
    pleHeadVocabSizes: [
      10000019n, 10000079n, 10000103n, 10000121n, 10000139n, 10000141n, 10000169n, 10000189n,
      10000223n, 10000229n, 10000247n, 10000253n, 10000261n, 10000271n, 10000303n, 10000339n,
    ],
    qsaCubicBiasQ16: 32768,
  };
}

export function micro4LayerConfig(): UorQ40WebGpuConfig {
  return {
    nLayer: 4,
    dModel: 256,
    hcMult: 4,
    hcLowRank: 64,
    vocabSize: 256,
    rmsEpsQ32: 4295n,
    nHead: 4,
    nHeadKv: 2,
    headDim: 64,
    ropeDim: 16,
    ropeFreqBase: 10000.0,
    ssmDConv: 4,
    ssmDInner: 64,
    ssmDState: 16,
    ssmDtRank: 4,
    ssmNGroup: 4,
    nExpert: 4,
    nExpertUsed: 2,
    nFfExp: 256,
    nFfShexp: 64,
    isRecr: [true, true, true, false],
    pleLayer: 1,
    pleNgramSize: 3,
    pleHeadsPerNgram: 2,
    pleNHeads: 4,
    pleHeadDim: 64,
    pleConvKernel: 4,
    pleEosTokenId: 2n,
    pleLayerMultipliers: [179424673n, 15485863n, 32452843n],
    pleHeadOffsets: [0n, 64n, 128n, 192n],
    pleHeadVocabSizes: [64n, 64n, 64n, 64n],
    qsaCubicBiasQ16: 32768,
  };
}

export interface UorqTensorHeader {
  readonly name: string;
  readonly rank: number;
  readonly dims: readonly [number, number, number, number];
  readonly kind: number;
  readonly fileOffset: number;
  readonly nbytes: number;
}

export interface UorqFileHeader {
  readonly version: number;
  readonly flags: number;
  readonly dataBase: number;
  readonly tensors: Map<string, UorqTensorHeader>;
}

/** Parse ONLY the header table of a `UORQ` binary file without loading tensor data into JS RAM. */
export function parseUorqFileHeader(reader: SyncFileReader, totalBytes: number): UorqFileHeader {
  const fixed = new Uint8Array(24);
  reader.read(fixed, { at: 0 });
  if (fixed[0] !== 0x55 || fixed[1] !== 0x4f || fixed[2] !== 0x52 || fixed[3] !== 0x51) {
    throw new Error('Bad UORQ magic');
  }
  const fdv = new DataView(fixed.buffer);
  const version = fdv.getUint32(4, true);
  const nTensors = fdv.getUint32(8, true);
  const flags = fdv.getUint32(12, true);
  const dataBase = Number(fdv.getBigUint64(16, true));
  const hdrLen = Math.min(totalBytes, dataBase);
  const hdr = new Uint8Array(hdrLen);
  reader.read(hdr, { at: 0 });
  const dv = new DataView(hdr.buffer);
  const td = new TextDecoder();
  const tensors = new Map<string, UorqTensorHeader>();
  let p = 24;
  for (let i = 0; i < nTensors; i++) {
    const nl = dv.getUint32(p, true);
    p += 4;
    const name = td.decode(hdr.subarray(p, p + nl));
    p += nl;
    const rank = dv.getUint32(p, true);
    p += 4;
    const d0 = Number(dv.getBigUint64(p, true));
    const d1 = Number(dv.getBigUint64(p + 8, true));
    const d2 = Number(dv.getBigUint64(p + 16, true));
    const d3 = Number(dv.getBigUint64(p + 24, true));
    p += 32;
    const kind = dv.getUint32(p, true);
    p += 8; // skip reserved u32
    const relOff = Number(dv.getBigUint64(p, true));
    const nbytes = Number(dv.getBigUint64(p + 8, true));
    p += 16;
    tensors.set(name, {
      name,
      rank,
      dims: [d0, d1, d2, d3],
      kind,
      fileOffset: dataBase + relOff,
      nbytes,
    });
  }
  return { version, flags, dataBase, tensors };
}

export interface UormShardHeader {
  readonly version: number;
  readonly kind: number;
  readonly layer: number;
  readonly nExperts: number;
  readonly dModel: number;
  readonly ffnInter: number;
  readonly dataOffset: number;
  readonly expBytes: number;
  readonly gateBytes: number;
  readonly upBytes: number;
  readonly downBytes: number;
}

export function parseUormHeader(reader: SyncFileReader): UormShardHeader {
  const hdr = new Uint8Array(64);
  reader.read(hdr, { at: 0 });
  if (hdr[0] !== 0x55 || hdr[1] !== 0x4f || hdr[2] !== 0x52 || hdr[3] !== 0x4d) {
    throw new Error('Bad UORM magic');
  }
  const dv = new DataView(hdr.buffer);
  const version = dv.getUint32(4, true);
  const layer = dv.getUint32(8, true);
  const nExperts = dv.getUint32(12, true);
  const dModel = dv.getUint32(16, true);
  const ffnInter = dv.getUint32(20, true);
  const expBytes = Number(dv.getBigUint64(24, true));
  const kind = version >= 2 ? dv.getUint32(32, true) : UORQ_KIND.TERNARY_BP_G256;
  const [gBytes, wGrp, dataOffset] =
    kind === UORQ_KIND.BW16_4096_G512 ? [50, 512, 64] :
    kind === UORQ_KIND.E8_240_G512 ? [66, 512, 64] :
    [68, 256, 64];
  const gateBytes = ffnInter * (dModel / wGrp) * gBytes;
  const upBytes = gateBytes;
  const downBytes = dModel * (ffnInter / wGrp) * gBytes;
  return { version, kind, layer, nExperts, dModel, ffnInter, dataOffset, expBytes, gateBytes, upBytes, downBytes };
}

function decodeF16MantShift(bits: number): [number, number] {
  const exp = (bits >>> 10) & 0x1f;
  const mant = bits & 0x03ff;
  if (exp === 0 && mant === 0) return [0, 0];
  if (exp === 0) return [mant, -24];
  if (exp === 31) return [2047, 5];
  return [1024 + mant, exp - 25];
}

function scaleI64F16ToQ16(val: number, bits: number): number {
  const [mant, shift] = decodeF16MantShift(bits);
  if (mant === 0) return 0;
  const prod = BigInt(val) * BigInt(mant);
  const sh = shift + 16;
  const q16 = sh >= 0 ? prod << BigInt(Math.min(sh, 60)) : prod >> BigInt(Math.min(-sh, 120));
  if (q16 < -2147483648n) return -2147483648;
  if (q16 > 2147483647n) return 2147483647;
  return Number(q16);
}

function decodeEmbRowTs(
  reader: SyncFileReader,
  meta: UorqTensorHeader,
  dModel: number,
  tokId: number,
  e8Tab: Int8Array,
  hotRows: number,
  outQ16: Int32Array
): void {
  const tIdx = Math.max(0, tokId);
  if (meta.kind === UORQ_KIND.HYBRID_INT4_E8_RAW) {
    const hotRb = (dModel / 256) * 132;
    const tailRb = (dModel / 256) * 34;
    if (tIdx < hotRows) {
      const row = new Uint8Array(hotRb);
      reader.read(row, { at: meta.fileOffset + 8 + tIdx * hotRb });
      const dv = new DataView(row.buffer);
      for (let g = 0; g < dModel / 256; g++) {
        const off = g * 132;
        const mant = dv.getUint16(off + 128, true);
        const sh = dv.getInt8(off + 130) + 16;
        for (let c4 = 0; c4 < 4; c4++) {
          const ws = dv.getBigUint64(off + c4 * 8, true);
          const b0 = dv.getBigUint64(off + 32 + c4 * 8, true);
          const b1 = dv.getBigUint64(off + 64 + c4 * 8, true);
          const b2 = dv.getBigUint64(off + 96 + c4 * 8, true);
          const base = g * 256 + c4 * 64;
          for (let i = 0; i < 64; i++) {
            const bi = BigInt(i);
            const mag = Number(((b0 >> bi) & 1n) | (((b1 >> bi) & 1n) << 1n) | (((b2 >> bi) & 1n) << 2n));
            const q = ((ws >> bi) & 1n) !== 0n ? -mag : mag;
            const prod = BigInt(q) * BigInt(mant);
            const v = sh >= 0 ? prod << BigInt(Math.min(sh, 60)) : prod >> BigInt(Math.min(-sh, 120));
            outQ16[base + i] = v < -2147483648n ? -2147483648 : v > 2147483647n ? 2147483647 : Number(v);
          }
        }
      }
    } else {
      const row = new Uint8Array(tailRb);
      reader.read(row, { at: meta.fileOffset + 8 + hotRows * hotRb + (tIdx - hotRows) * tailRb });
      const dv = new DataView(row.buffer);
      for (let g = 0; g < dModel / 256; g++) {
        const off = g * 34;
        const f16 = dv.getUint16(off + 32, true);
        for (let b = 0; b < 32; b++) {
          const cOff = row[off + b] * 8;
          const dst = g * 256 + b * 8;
          for (let j = 0; j < 8; j++) outQ16[dst + j] = scaleI64F16ToQ16(e8Tab[cOff + j], f16);
        }
      }
    }
  } else if (meta.kind === UORQ_KIND.INT4_BP_G64_RAW) {
    const rb = (dModel / 64) * 36;
    const row = new Uint8Array(rb);
    reader.read(row, { at: meta.fileOffset + tIdx * rb });
    const dv = new DataView(row.buffer);
    for (let g = 0; g < dModel / 64; g++) {
      const off = g * 36;
      const ws = dv.getBigUint64(off, true);
      const b0 = dv.getBigUint64(off + 8, true);
      const b1 = dv.getBigUint64(off + 16, true);
      const b2 = dv.getBigUint64(off + 24, true);
      const mant = dv.getUint16(off + 32, true);
      const sh = dv.getInt8(off + 34) + 16;
      const base = g * 64;
      for (let i = 0; i < 64; i++) {
        const bi = BigInt(i);
        const mag = Number(((b0 >> bi) & 1n) | (((b1 >> bi) & 1n) << 1n) | (((b2 >> bi) & 1n) << 2n));
        const q = ((ws >> bi) & 1n) !== 0n ? -mag : mag;
        const prod = BigInt(q) * BigInt(mant);
        const v = sh >= 0 ? prod << BigInt(Math.min(sh, 60)) : prod >> BigInt(Math.min(-sh, 120));
        outQ16[base + i] = v < -2147483648n ? -2147483648 : v > 2147483647n ? 2147483647 : Number(v);
      }
    }
  } else {
    throw new Error(`Unsupported embedding tensor kind: ${meta.kind}`);
  }
}

interface SlabLoc {
  readonly slabIdx: number;
  readonly byteOffset: number;
  readonly nbytes: number;
  readonly kind: number;
}

export interface UorQ40WebGpuStats {
  readonly backend: 'webgpu';
  readonly adapterLabel: string;
  readonly gpuSlabBytes: number;
  readonly moeCacheHits: number;
  readonly moeCacheMisses: number;
  readonly moeCacheHitRate: number;
}

export interface UorQ40WebGpuOpfsReaders {
  readonly hotCore: SyncFileReader;
  readonly hotCoreBytes: number;
  readonly vocab: SyncFileReader;
  readonly vocabBytes: number;
  readonly ple: SyncFileReader;
  readonly moe: readonly SyncFileReader[];
}

export type Q40QsaModeName = 'cubic' | 'ratpoly8' | 'ratpoly16';

const SCRATCH_SLOTS_PER_SUBMIT = 128;
const UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment safe value

export class UorQ40WebGpuEngine {
  readonly cfg: UorQ40WebGpuConfig;
  readonly adapterLabel: string;
  readonly maxCtx: number;
  readonly gpuSlabBytes: number;

  private readonly device: GpuDeviceLike;
  private readonly pipes: Map<string, GpuPipelineLike>;
  private readonly slabs: GpuBufferLike[];
  private readonly matLoc = new Map<string, SlabLoc>();
  private readonly q16Loc = new Map<string, number>(); // i32 word offset into q16WeightsBuf
  private readonly q16WeightsBuf: GpuBufferLike;
  private readonly outputSlab: GpuBufferLike;
  private readonly outputMeta: UorqTensorHeader;
  private readonly outputHotRows: number;
  private readonly embReader: SyncFileReader;
  private readonly embMeta: UorqTensorHeader;
  private readonly embHotRows: number;
  private readonly e8TabI8: Int8Array;

  // Constant LUT / table buffers
  private readonly e8Buf: GpuBufferLike;
  private readonly bwBuf: GpuBufferLike;
  private readonly tab2iBuf: GpuBufferLike;
  private readonly relClsBuf: GpuBufferLike;
  private readonly lutBuf: GpuBufferLike;
  private readonly signsBuf: GpuBufferLike;
  private readonly signOffs = new Map<number, number>();
  private readonly ropeCosBuf: GpuBufferLike;
  private readonly ropeSinBuf: GpuBufferLike;

  // OPFS streaming sources (never loaded fully into JS/GPU RAM!)
  private readonly pleHybrid: PleHybridOpfsReader | null;
  private readonly pleRawBytes: Uint8Array | null;
  private readonly moeReaders: readonly SyncFileReader[];
  private readonly moeHeaders: readonly UormShardHeader[];
  private readonly moeMicroBuf: Uint8Array | null;
  private readonly moeMicroLoc: readonly { gateOff: number; upOff: number; downOff: number; expBytes: number; gateBytes: number; upBytes: number; downBytes: number; kind: number }[];
  private readonly moeLru: LruByteCache;
  private readonly moeActiveHost: Uint8Array;
  private readonly moeActiveBuf: GpuBufferLike;
  private moeHits = 0;
  private moeMisses = 0;

  // Pre-allocated state & scratch buffers (ZERO per-token alloc!)
  private readonly resHcBuf: GpuBufferLike;
  private readonly pleHistBuf: GpuBufferLike;
  private readonly ssmHistBuf: GpuBufferLike;
  private readonly ssmStateBuf: GpuBufferLike;
  private readonly kvBuf: GpuBufferLike; // unified [K: nQsa*totalKvLayerStride, V: nQsa*totalKvLayerStride]
  private readonly kvVBase: number;
  private readonly kvKIdxGainBuf: GpuBufferLike;
  private readonly qIdxGainBuf: GpuBufferLike;
  private readonly ssmHistOffs: number[] = [];
  private readonly ssmStateOffs: number[] = [];
  private readonly kvOffs: number[] = [];
  private readonly kvIdxOffs: number[] = [];

  // Distinct activation buffers (ZERO storage read/read_write aliasing in WebGPU!)
  private readonly xnBuf: GpuBufferLike;
  private readonly liBuf: GpuBufferLike;
  private readonly gateBuf: GpuBufferLike;
  private readonly curBuf: GpuBufferLike;
  private readonly qkvzBuf: GpuBufferLike;
  private readonly qkvSBuf: GpuBufferLike;
  private readonly baBuf: GpuBufferLike;
  private readonly qnBuf: GpuBufferLike;
  private readonly knBuf: GpuBufferLike;
  private readonly attnOBuf: GpuBufferLike;
  private readonly blockOutBuf: GpuBufferLike;
  private readonly rLogitsBuf: GpuBufferLike;
  private readonly egBuf: GpuBufferLike;
  private readonly euBuf: GpuBufferLike;
  private readonly ehBuf: GpuBufferLike;
  private readonly edBuf: GpuBufferLike;
  private readonly moeOutBuf: GpuBufferLike;
  private readonly sgBuf: GpuBufferLike;
  private readonly suBuf: GpuBufferLike;
  private readonly shBuf: GpuBufferLike;
  private readonly sdBuf: GpuBufferLike;
  private readonly pleEmbBuf: GpuBufferLike;
  private readonly pleKeyBuf: GpuBufferLike;
  private readonly pleValBuf: GpuBufferLike;
  private readonly pleKnBuf: GpuBufferLike;
  private readonly pleQnBuf: GpuBufferLike;
  private readonly pleGatedBuf: GpuBufferLike;
  private readonly pleNormGBuf: GpuBufferLike;

  private readonly actPosBuf: GpuBufferLike;
  private readonly actNegBuf: GpuBufferLike;
  private readonly actI8Buf: GpuBufferLike;
  private readonly actMaxBuf: GpuBufferLike;
  private readonly fwhtTmpBuf: GpuBufferLike;
  private readonly routerIdsBuf: GpuBufferLike;
  private readonly routerWBuf: GpuBufferLike;
  private readonly routerReadbackBuf: GpuBufferLike;
  private readonly logitsBuf: GpuBufferLike;
  private readonly argmaxBuf: GpuBufferLike;
  private readonly hashBuf: GpuBufferLike;
  private readonly scalarReadbackBuf: GpuBufferLike;

  // Uniform ring buffer
  private readonly uniformBuf: GpuBufferLike;
  private uCursor = 0;
  private readonly uStaging = new Uint32Array(SCRATCH_SLOTS_PER_SUBMIT * (UNIFORM_STRIDE / 4));

  private readonly embHost: Int32Array;
  private readonly pleEmbHost: Int32Array;
  private readonly qsaLayerIdx: number[] = [];
  private readonly ssmLayerIdx: number[] = [];
  private readonly totalKvLayerStride: number;
  private readonly totalKvBlkStride: number;
  private readonly maxUsedK: number;
  private readonly maxUsedSlots: number;

  private pos = 0;
  private prevTokens: bigint[] = [];
  private curEnc: GpuCommandEncoderLike | null = null;

  private constructor(init: {
    device: GpuDeviceLike;
    adapterLabel: string;
    cfg: UorQ40WebGpuConfig;
    maxCtx: number;
    pipes: Map<string, GpuPipelineLike>;
    slabs: GpuBufferLike[];
    gpuSlabBytes: number;
    matLoc: Map<string, SlabLoc>;
    q16Loc: Map<string, number>;
    q16WeightsBuf: GpuBufferLike;
    outputSlab: GpuBufferLike;
    outputMeta: UorqTensorHeader;
    outputHotRows: number;
    embReader: SyncFileReader;
    embMeta: UorqTensorHeader;
    embHotRows: number;
    pleHybrid: PleHybridOpfsReader | null;
    pleRawBytes: Uint8Array | null;
    moeReaders: readonly SyncFileReader[];
    moeHeaders: readonly UormShardHeader[];
    moeMicroBuf: Uint8Array | null;
    moeMicroLoc: readonly { gateOff: number; upOff: number; downOff: number; expBytes: number; gateBytes: number; upBytes: number; downBytes: number; kind: number }[];
    moeLruBytes: number;
  }) {
    this.device = init.device;
    this.adapterLabel = init.adapterLabel;
    this.cfg = init.cfg;
    this.maxCtx = init.maxCtx;
    this.pipes = init.pipes;
    this.slabs = init.slabs;
    this.gpuSlabBytes = init.gpuSlabBytes;
    this.matLoc = init.matLoc;
    this.q16Loc = init.q16Loc;
    this.q16WeightsBuf = init.q16WeightsBuf;
    this.outputSlab = init.outputSlab;
    this.outputMeta = init.outputMeta;
    this.outputHotRows = init.outputHotRows;
    this.embReader = init.embReader;
    this.embMeta = init.embMeta;
    this.embHotRows = init.embHotRows;
    this.e8TabI8 = makeE8256I8();
    this.pleHybrid = init.pleHybrid;
    this.pleRawBytes = init.pleRawBytes;
    this.moeReaders = init.moeReaders;
    this.moeHeaders = init.moeHeaders;
    this.moeMicroBuf = init.moeMicroBuf;
    this.moeMicroLoc = init.moeMicroLoc;
    this.moeLru = new LruByteCache(init.moeLruBytes);

    const cfg = this.cfg;
    const d = cfg.dModel;
    const hc = cfg.hcMult;
    const hcDim = d * hc;
    const lr = cfg.hcLowRank;
    const qkvC = cfg.ssmDState * cfg.ssmNGroup * 2 + cfg.ssmDInner;
    const dIn = cfg.ssmDInner;
    const nk = cfg.ssmNGroup;
    const nv = cfg.ssmDtRank;
    const sDim = cfg.ssmDState;
    const nh = cfg.nHead;
    const nhkv = cfg.nHeadKv;
    const hd = cfg.headDim;
    const topK = cfg.nExpertUsed;
    const ff = cfg.nFfExp;
    const sff = cfg.nFfShexp;

    this.maxUsedSlots = Math.max(1, topK);
    this.maxUsedK = Math.max(hcDim, d, dIn, ff, sff, cfg.pleNHeads * cfg.pleHeadDim, lr);

    let maxExpBytes = 256;
    for (const h of init.moeHeaders) maxExpBytes = Math.max(maxExpBytes, h.expBytes);
    for (const m of init.moeMicroLoc) maxExpBytes = Math.max(maxExpBytes, m.expBytes);
    this.moeActiveHost = new Uint8Array(Math.ceil((topK * maxExpBytes) / 4) * 4);
    this.moeActiveBuf = makeBuf(this.device, null, this.moeActiveHost.byteLength, GPU_USAGE.STORAGE);

    // Constant tables
    this.e8Buf = makeBuf(this.device, buildE8FlatI32(), 256 * 8 * 4, GPU_USAGE.STORAGE);
    this.bwBuf = makeBuf(this.device, buildBw16FlatI32(), (240 + 1024) * 4, GPU_USAGE.STORAGE);
    this.tab2iBuf = makeBuf(this.device, build2iTabFlatI32(), (480 + 480 + 120) * 4, GPU_USAGE.STORAGE);
    this.relClsBuf = makeBuf(this.device, decodeRelClassLutU32(), 14400 * 4, GPU_USAGE.STORAGE);
    this.lutBuf = makeBuf(this.device, buildLutBufI32(), 257 * 3 * 4, GPU_USAGE.STORAGE);

    // Rademacher FWHT sign bank (64..8192)
    const signWidths = [64, 128, 256, 512, 1024, 2048, 4096, 8192];
    const totalSigns = signWidths.reduce((a, b) => a + b, 0);
    const signsAll = new Int32Array(totalSigns);
    let sOff = 0;
    for (const w of signWidths) {
      const s = makeRademacherSigns(w, UORQ40_FWHT_SEED);
      this.signOffs.set(w, sOff);
      for (let i = 0; i < w; i++) signsAll[sOff + i] = s[i];
      sOff += w;
    }
    this.signsBuf = makeBuf(this.device, signsAll, signsAll.byteLength, GPU_USAGE.STORAGE);

    // Exact Q15 RoPE tables
    const halfRope = cfg.ropeDim / 2;
    const rCos = new Int32Array(this.maxCtx * halfRope);
    const rSin = new Int32Array(this.maxCtx * halfRope);
    for (let pos = 0; pos < this.maxCtx; pos++) {
      for (let i = 0; i < halfRope; i++) {
        const freq = Math.pow(cfg.ropeFreqBase, (-2.0 * i) / cfg.ropeDim);
        const ang = pos * freq;
        rCos[pos * halfRope + i] = Math.round(Math.cos(ang) * 32767.0);
        rSin[pos * halfRope + i] = Math.round(Math.sin(ang) * 32767.0);
      }
    }
    this.ropeCosBuf = makeBuf(this.device, rCos, rCos.byteLength, GPU_USAGE.STORAGE);
    this.ropeSinBuf = makeBuf(this.device, rSin, rSin.byteLength, GPU_USAGE.STORAGE);

    // Layer state layouts
    let nSsm = 0;
    let nQsa = 0;
    for (let il = 0; il < cfg.nLayer; il++) {
      if (cfg.isRecr[il]) {
        this.ssmLayerIdx.push(nSsm);
        this.qsaLayerIdx.push(-1);
        this.ssmHistOffs.push(nSsm * (cfg.ssmDConv - 1) * qkvC);
        this.ssmStateOffs.push(nSsm * nv * sDim * sDim);
        nSsm++;
      } else {
        this.ssmLayerIdx.push(-1);
        this.qsaLayerIdx.push(nQsa);
        this.ssmHistOffs.push(0);
        this.ssmStateOffs.push(0);
        nQsa++;
      }
    }
    const kvStride = nhkv * hd;
    const nBlk = hd >> 2;
    const kBlkStride = nhkv * nBlk;
    this.totalKvLayerStride = this.maxCtx * kvStride;
    this.totalKvBlkStride = this.maxCtx * kBlkStride;
    for (let il = 0; il < cfg.nLayer; il++) {
      this.kvOffs.push(this.qsaLayerIdx[il] >= 0 ? this.qsaLayerIdx[il] * this.totalKvLayerStride : 0);
      this.kvIdxOffs.push(this.qsaLayerIdx[il] >= 0 ? this.qsaLayerIdx[il] * (this.totalKvBlkStride * 2) : 0);
    }

    const pleHistElems = Math.max(1, (cfg.pleConvKernel - 1) * cfg.pleNgramSize * hcDim);
    this.resHcBuf = makeBuf(this.device, null, hcDim * 4, GPU_USAGE.STORAGE);
    this.pleHistBuf = makeBuf(this.device, null, pleHistElems * 4, GPU_USAGE.STORAGE);
    this.ssmHistBuf = makeBuf(this.device, null, Math.max(1, nSsm * (cfg.ssmDConv - 1) * qkvC) * 4, GPU_USAGE.STORAGE);
    this.ssmStateBuf = makeBuf(this.device, null, Math.max(1, nSsm * nv * sDim * sDim) * 4, GPU_USAGE.STORAGE);
    this.kvVBase = Math.max(1, nQsa * this.totalKvLayerStride);
    this.kvBuf = makeBuf(this.device, null, this.kvVBase * 2 * 4, GPU_USAGE.STORAGE);
    this.kvKIdxGainBuf = makeBuf(this.device, null, Math.max(1, nQsa * this.totalKvBlkStride * 2) * 4, GPU_USAGE.STORAGE);
    this.qIdxGainBuf = makeBuf(this.device, null, Math.max(1, nh * nBlk * 2) * 4, GPU_USAGE.STORAGE);

    // Distinct pre-allocated activation buffers (ZERO read/read_write aliasing!)
    const mk = (elems: number) =>
      makeBuf(this.device, null, Math.max(16, elems * 4), GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC);
    this.xnBuf = mk(hcDim);
    this.liBuf = mk(lr + hc);
    this.gateBuf = mk(Math.max(hcDim, nh * hd));
    this.curBuf = mk(d);
    this.qkvzBuf = mk(Math.max(qkvC + dIn, nh * hd * 2));
    this.qkvSBuf = mk(qkvC);
    this.baBuf = mk(nv * 2);
    this.qnBuf = mk(Math.max(nk * sDim, nh * hd));
    this.knBuf = mk(Math.max(nk * sDim, nhkv * hd));
    this.attnOBuf = mk(Math.max(dIn, nh * hd));
    this.blockOutBuf = mk(d);
    this.rLogitsBuf = mk(cfg.nExpert);
    this.egBuf = mk(topK * ff);
    this.euBuf = mk(topK * ff);
    this.ehBuf = mk(topK * ff);
    this.edBuf = mk(topK * d);
    this.moeOutBuf = mk(d);
    this.sgBuf = mk(sff);
    this.suBuf = mk(sff);
    this.shBuf = mk(sff);
    this.sdBuf = mk(d);
    this.pleEmbBuf = mk(cfg.pleNHeads * cfg.pleHeadDim);
    this.pleKeyBuf = mk(hcDim);
    this.pleValBuf = mk(d);
    this.pleKnBuf = mk(hcDim);
    this.pleQnBuf = mk(hcDim);
    this.pleGatedBuf = mk(hcDim);
    this.pleNormGBuf = mk(hcDim);
    const bpWords = (this.maxUsedK >> 6) * 14 * this.maxUsedSlots;
    this.actPosBuf = makeBuf(this.device, null, Math.max(16, bpWords * 4), GPU_USAGE.STORAGE);
    this.actNegBuf = makeBuf(this.device, null, Math.max(16, bpWords * 4), GPU_USAGE.STORAGE);
    this.actI8Buf = makeBuf(this.device, null, Math.max(16, this.maxUsedK * this.maxUsedSlots), GPU_USAGE.STORAGE);
    this.actMaxBuf = makeBuf(this.device, null, Math.max(16, this.maxUsedSlots * 8), GPU_USAGE.STORAGE);
    this.fwhtTmpBuf = makeBuf(this.device, null, Math.max(16, this.maxUsedK * this.maxUsedSlots * 8), GPU_USAGE.STORAGE);

    this.routerIdsBuf = makeBuf(this.device, null, Math.max(16, topK * 4), GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC);
    this.routerWBuf = makeBuf(this.device, null, Math.max(16, topK * 4), GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC);
    this.routerReadbackBuf = this.device.createBuffer({
      size: 128,
      usage: GPU_USAGE.MAP_READ | GPU_USAGE.COPY_DST,
    });
    this.logitsBuf = makeBuf(this.device, null, cfg.vocabSize * 4, GPU_USAGE.STORAGE);
    this.argmaxBuf = makeBuf(this.device, null, 16, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC);
    this.hashBuf = makeBuf(this.device, null, 16, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC);
    this.scalarReadbackBuf = this.device.createBuffer({
      size: 16,
      usage: GPU_USAGE.MAP_READ | GPU_USAGE.COPY_DST,
    });
    this.uniformBuf = this.device.createBuffer({
      size: SCRATCH_SLOTS_PER_SUBMIT * UNIFORM_STRIDE,
      usage: GPU_USAGE.UNIFORM | GPU_USAGE.COPY_DST,
    });

    this.embHost = new Int32Array(d);
    this.pleEmbHost = new Int32Array(cfg.pleNHeads * cfg.pleHeadDim);
  }

  private static async createDevice(): Promise<{ device: GpuDeviceLike; adapterLabel: string; maxSlabBytes: number }> {
    const nav = typeof navigator !== 'undefined' ? (navigator as unknown as { gpu?: NavigatorGpuLike }) : undefined;
    if (!nav?.gpu) throw new Error('WebGPU is not available in this browser.');
    const adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No compatible WebGPU adapter found.');
    const info: GpuAdapterInfoLike =
      adapter.info ?? (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo().catch(() => ({})) : {});
    const adapterLabel =
      [info.vendor, info.architecture, info.description || info.device].filter(Boolean).join(' · ') || 'WebGPU Adapter';

    const maxBind = adapter.limits?.maxStorageBufferBindingSize ?? MAX_SLAB_BYTES;
    const maxBuf = adapter.limits?.maxBufferSize ?? MAX_SLAB_BYTES;
    const maxSb = adapter.limits?.maxStorageBuffersPerShaderStage ?? 8;
    const wantLimit = Math.min(256 * 1024 * 1024, maxBind, maxBuf);
    const reqLimits: Record<string, number> = {};
    if (wantLimit >= MAX_SLAB_BYTES) {
      reqLimits.maxStorageBufferBindingSize = wantLimit;
      reqLimits.maxBufferSize = wantLimit;
    }
    if (maxSb >= 10) {
      reqLimits.maxStorageBuffersPerShaderStage = 10;
    } else if (maxSb > 8) {
      reqLimits.maxStorageBuffersPerShaderStage = maxSb;
    }
    const device = await adapter.requestDevice(
      Object.keys(reqLimits).length > 0 ? { requiredLimits: reqLimits } : undefined
    );
    if (!device) throw new Error('Failed to request WebGPU device.');
    const devMaxBind = device.limits?.maxStorageBufferBindingSize ?? MAX_SLAB_BYTES;
    const maxSlabBytes = Math.min(MAX_SLAB_BYTES, Math.max(16 * 1024 * 1024, devMaxBind & ~3));
    return { device, adapterLabel, maxSlabBytes };
  }

  private static compileAllPipes(device: GpuDeviceLike): Map<string, GpuPipelineLike> {
    const pipes = new Map<string, GpuPipelineLike>();
    for (const s of ALL_Q40_WGSL_SHADERS) {
      const audit = auditQ40WgslZeroFloat(s.code);
      if (!audit.ok) throw new Error(`WGSL zero-float violation in ${s.name}: ${audit.violations.join(',')}`);
      const mod = device.createShaderModule({ code: s.code });
      pipes.set(s.name, device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } }));
    }
    return pipes;
  }

  /** Open the 40-layer `UORQ40` flagship directly from OPFS `SyncFileReader` handles (`< 1.8 GB` GPU/JS RAM). */
  static async openOpfs(
    readers: UorQ40WebGpuOpfsReaders,
    cfg: UorQ40WebGpuConfig = qwen4Config35B(),
    maxCtx = 2048,
    moeLruBytes = DEFAULT_MOE_LRU_BYTES
  ): Promise<UorQ40WebGpuEngine> {
    const { device, adapterLabel, maxSlabBytes } = await UorQ40WebGpuEngine.createDevice();
    const pipes = UorQ40WebGpuEngine.compileAllPipes(device);
    const hotHdr = parseUorqFileHeader(readers.hotCore, readers.hotCoreBytes);
    const vocabHdr = parseUorqFileHeader(readers.vocab, readers.vocabBytes);

    // Split hot_core Q16 vectors (tiny ~5 MB) vs matrices (~934 MB -> <= maxSlabBytes slabs)
    const q16Entries: UorqTensorHeader[] = [];
    const matEntries: UorqTensorHeader[] = [];
    for (const t of hotHdr.tensors.values()) {
      if (t.kind === UORQ_KIND.Q16_VEC) q16Entries.push(t);
      else matEntries.push(t);
    }
    const q16Loc = new Map<string, number>();
    let q16TotalBytes = 0;
    for (const t of q16Entries) { q16Loc.set(t.name, q16TotalBytes >>> 2); q16TotalBytes += t.nbytes; }
    const q16Host = new Uint8Array(Math.max(16, (q16TotalBytes + 3) & ~3));
    let qOff = 0;
    for (const t of q16Entries) {
      readers.hotCore.read(q16Host.subarray(qOff, qOff + t.nbytes), { at: t.fileOffset });
      qOff += t.nbytes;
    }
    const q16WeightsBuf = makeBuf(device, q16Host, q16Host.byteLength, GPU_USAGE.STORAGE);

    const slabPlan = planUorqSlabs(
      matEntries.map((t) => ({ name: t.name, nbytes: t.nbytes, kind: t.kind, fileOffset: t.fileOffset })),
      maxSlabBytes
    );
    const slabs: GpuBufferLike[] = [];
    const matLoc = new Map<string, SlabLoc>();
    let gpuSlabBytes = q16Host.byteLength;
    for (let si = 0; si < slabPlan.slabSizes.length; si++) {
      const byteSize = slabPlan.slabSizes[si];
      const host = new Uint8Array(byteSize);
      for (const e of slabPlan.entries) {
        if (e.slabIndex !== si) continue;
        readers.hotCore.read(host.subarray(e.slabOffset, e.slabOffset + e.nbytes), { at: e.fileOffset });
        matLoc.set(e.name, { slabIdx: si, byteOffset: e.slabOffset, nbytes: e.nbytes, kind: e.kind });
      }
      slabs.push(makeBuf(device, host, byteSize, GPU_USAGE.STORAGE));
      gpuSlabBytes += byteSize;
    }

    // Upload ONLY output.weight (keep token_embd.weight strictly on OPFS — saves 93 MB VRAM!)
    const outputMeta = vocabHdr.tensors.get('output.weight');
    const embMeta = vocabHdr.tensors.get('token_embd.weight');
    if (!outputMeta || !embMeta) throw new Error('uorq40_vocab.bin missing token_embd.weight or output.weight');
    const outHost = new Uint8Array((outputMeta.nbytes + 3) & ~3);
    readers.vocab.read(outHost.subarray(0, outputMeta.nbytes), { at: outputMeta.fileOffset });
    const outDv = new DataView(outHost.buffer);
    const outputHotRows = outputMeta.kind === UORQ_KIND.HYBRID_INT4_E8 ? outDv.getUint32(0, true) : 0;
    const outputSlab = makeBuf(device, outHost, outHost.byteLength, GPU_USAGE.STORAGE);
    gpuSlabBytes += outHost.byteLength;

    const embHdr = new Uint8Array(8);
    readers.vocab.read(embHdr, { at: embMeta.fileOffset });
    const embHotRows = embMeta.kind === UORQ_KIND.HYBRID_INT4_E8_RAW ? new DataView(embHdr.buffer).getUint32(0, true) : 0;

    const pleHybrid = new PleHybridOpfsReader(readers.ple);
    const moeHeaders = readers.moe.map((r) => parseUormHeader(r));

    return new UorQ40WebGpuEngine({
      device,
      adapterLabel,
      cfg,
      maxCtx,
      pipes,
      slabs,
      gpuSlabBytes,
      matLoc,
      q16Loc,
      q16WeightsBuf,
      outputSlab,
      outputMeta,
      outputHotRows,
      embReader: readers.vocab,
      embMeta,
      embHotRows,
      pleHybrid,
      pleRawBytes: null,
      moeReaders: readers.moe,
      moeHeaders,
      moeMicroBuf: null,
      moeMicroLoc: [],
      moeLruBytes,
    });
  }

  /** Open the 4-layer `uorq40_micro_v3.bin` parity fixture directly in memory (real GPU test with zero HF download!). */
  static async openMicroInMemory(bytes: Uint8Array, maxCtx = 64): Promise<UorQ40WebGpuEngine> {
    const { device, adapterLabel, maxSlabBytes } = await UorQ40WebGpuEngine.createDevice();
    const pipes = UorQ40WebGpuEngine.compileAllPipes(device);
    const cfg = micro4LayerConfig();
    const reader = {
      read(buf: ArrayBufferView, opts?: { at?: number }) {
        const at = opts?.at ?? 0;
        const dst = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
        dst.set(bytes.subarray(at, at + dst.byteLength));
        return dst.byteLength;
      },
    };
    const hdr = parseUorqFileHeader(reader, bytes.byteLength);
    const q16Entries: UorqTensorHeader[] = [];
    const matEntries: UorqTensorHeader[] = [];
    for (const t of hdr.tensors.values()) {
      if (t.name.includes('exps.weight') || t.name === 'blk.1.ple_table_sign1' || t.name === 'token_embd.weight') continue;
      if (t.kind === UORQ_KIND.Q16_VEC) q16Entries.push(t);
      else matEntries.push(t);
    }
    const q16Loc = new Map<string, number>();
    let q16TotalBytes = 0;
    for (const t of q16Entries) { q16Loc.set(t.name, q16TotalBytes >>> 2); q16TotalBytes += t.nbytes; }
    const q16Host = new Uint8Array(Math.max(16, (q16TotalBytes + 3) & ~3));
    let qOff = 0;
    for (const t of q16Entries) {
      q16Host.set(bytes.subarray(t.fileOffset, t.fileOffset + t.nbytes), qOff);
      qOff += t.nbytes;
    }
    const q16WeightsBuf = makeBuf(device, q16Host, q16Host.byteLength, GPU_USAGE.STORAGE);

    const slabPlan = planUorqSlabs(
      matEntries.map((t) => ({ name: t.name, nbytes: t.nbytes, kind: t.kind, fileOffset: t.fileOffset })),
      maxSlabBytes
    );
    const slabs: GpuBufferLike[] = [];
    const matLoc = new Map<string, SlabLoc>();
    let gpuSlabBytes = q16Host.byteLength;
    for (let si = 0; si < slabPlan.slabSizes.length; si++) {
      const byteSize = slabPlan.slabSizes[si];
      const host = new Uint8Array(byteSize);
      for (const e of slabPlan.entries) {
        if (e.slabIndex !== si) continue;
        host.set(bytes.subarray(e.fileOffset, e.fileOffset + e.nbytes), e.slabOffset);
        matLoc.set(e.name, { slabIdx: si, byteOffset: e.slabOffset, nbytes: e.nbytes, kind: e.kind });
      }
      slabs.push(makeBuf(device, host, byteSize, GPU_USAGE.STORAGE));
      gpuSlabBytes += byteSize;
    }

    const outputMeta = hdr.tensors.get('output.weight')!;
    const embMeta = hdr.tensors.get('token_embd.weight')!;
    const outHost = new Uint8Array((outputMeta.nbytes + 3) & ~3);
    outHost.set(bytes.subarray(outputMeta.fileOffset, outputMeta.fileOffset + outputMeta.nbytes), 0);
    const outputSlab = makeBuf(device, outHost, outHost.byteLength, GPU_USAGE.STORAGE);
    const pleMeta = hdr.tensors.get('blk.1.ple_table_sign1');
    const pleRawBytes = pleMeta ? bytes.slice(pleMeta.fileOffset, pleMeta.fileOffset + pleMeta.nbytes) : new Uint8Array(0);
    const moeMicroLoc = [];
    for (let il = 0; il < cfg.nLayer; il++) {
      const gm = hdr.tensors.get(`blk.${il}.ffn_gate_exps.weight`)!;
      const um = hdr.tensors.get(`blk.${il}.ffn_up_exps.weight`)!;
      const dm = hdr.tensors.get(`blk.${il}.ffn_down_exps.weight`)!;
      const gateBytes = cfg.nFfExp * (cfg.dModel / 256) * 68;
      const downBytes = cfg.dModel * (cfg.nFfExp / 256) * 68;
      moeMicroLoc.push({
        gateOff: gm.fileOffset, upOff: um.fileOffset, downOff: dm.fileOffset,
        expBytes: gateBytes * 2 + downBytes, gateBytes, upBytes: gateBytes, downBytes,
        kind: UORQ_KIND.TERNARY_BP_G256,
      });
    }

    return new UorQ40WebGpuEngine({
      device,
      adapterLabel,
      cfg,
      maxCtx,
      pipes,
      slabs,
      gpuSlabBytes,
      matLoc,
      q16Loc,
      q16WeightsBuf,
      outputSlab,
      outputMeta,
      outputHotRows: 0,
      embReader: reader,
      embMeta,
      embHotRows: 0,
      pleHybrid: null,
      pleRawBytes,
      moeReaders: [],
      moeHeaders: [],
      moeMicroBuf: bytes,
      moeMicroLoc,
      moeLruBytes: 16 * 1024 * 1024,
    });
  }

  getStats(): UorQ40WebGpuStats {
    const total = this.moeHits + this.moeMisses;
    return {
      backend: 'webgpu',
      adapterLabel: this.adapterLabel,
      gpuSlabBytes: this.gpuSlabBytes,
      moeCacheHits: this.moeHits,
      moeCacheMisses: this.moeMisses,
      moeCacheHitRate: total > 0 ? this.moeHits / total : 0,
    };
  }

  reset(): void {
    this.pos = 0;
    this.prevTokens = [];
    const zPle = new Int32Array(Math.max(1, (this.cfg.pleConvKernel - 1) * this.cfg.pleNgramSize * this.cfg.hcMult * this.cfg.dModel));
    this.device.queue.writeBuffer(this.pleHistBuf, 0, zPle);
    const nSsm = this.ssmLayerIdx.filter((x) => x >= 0).length;
    const qkvC = this.cfg.ssmDState * this.cfg.ssmNGroup * 2 + this.cfg.ssmDInner;
    if (nSsm > 0) {
      this.device.queue.writeBuffer(this.ssmHistBuf, 0, new Int32Array(nSsm * (this.cfg.ssmDConv - 1) * qkvC));
      this.device.queue.writeBuffer(this.ssmStateBuf, 0, new Int32Array(nSsm * this.cfg.ssmDtRank * this.cfg.ssmDState * this.cfg.ssmDState));
    }
  }

  private allocUniform(vals: readonly number[]): { buffer: GpuBufferLike; offset: number; size: number } {
    if (this.uCursor >= SCRATCH_SLOTS_PER_SUBMIT) {
      this.flushEncoder();
    }
    const slot = this.uCursor++;
    const base = slot * (UNIFORM_STRIDE / 4);
    for (let i = 0; i < vals.length; i++) this.uStaging[base + i] = vals[i] >>> 0;
    return { buffer: this.uniformBuf, offset: slot * UNIFORM_STRIDE, size: Math.max(16, vals.length * 4) };
  }

  private beginEnc(): GpuCommandEncoderLike {
    if (!this.curEnc) this.curEnc = this.device.createCommandEncoder();
    return this.curEnc;
  }

  private flushEncoder(copyAfter?: (enc: GpuCommandEncoderLike) => void): void {
    if (this.uCursor > 0) {
      this.device.queue.writeBuffer(
        this.uniformBuf,
        0,
        this.uStaging.subarray(0, this.uCursor * (UNIFORM_STRIDE / 4))
      );
    }
    const enc = this.beginEnc();
    if (copyAfter) copyAfter(enc);
    this.device.queue.submit([enc.finish()]);
    this.curEnc = null;
    this.uCursor = 0;
  }

  private dispatch(
    name: string,
    entries: readonly { binding: number; resource: { buffer: GpuBufferLike; offset?: number; size?: number } }[],
    wx: number,
    wy = 1,
    wz = 1
  ): void {
    const p = this.pipes.get(name)!;
    const bg = this.device.createBindGroup({ layout: p.getBindGroupLayout(0), entries });
    const pass = this.beginEnc().beginComputePass();
    pass.setPipeline(p);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(wx, wy, wz);
    pass.end();
  }

  private qFwht(k: number, xBuf: GpuBufferLike, slots = 1, writeI8 = 0, posOff = 0, negOff = 0, i8Off = 0, maxOff = 0): void {
    const sOff = this.signOffs.get(k)!;
    const u = this.allocUniform([k, 1, writeI8, 0, posOff, negOff, i8Off, maxOff]);
    this.dispatch('k_fwht_quant_bp64', [
      { binding: 0, resource: u },
      { binding: 1, resource: { buffer: xBuf } },
      { binding: 2, resource: { buffer: this.signsBuf, offset: sOff * 4, size: k * 4 } },
      { binding: 3, resource: { buffer: this.actPosBuf } },
      { binding: 4, resource: { buffer: this.actNegBuf } },
      { binding: 5, resource: { buffer: this.actI8Buf } },
      { binding: 6, resource: { buffer: this.actMaxBuf } },
      { binding: 7, resource: { buffer: this.fwhtTmpBuf } },
    ], slots);
  }

  private matvecHot(name: string, k: number, nOut: number, outBuf: GpuBufferLike): void {
    const loc = this.matLoc.get(name);
    if (!loc) throw new Error(`Missing hot tensor: ${name}`);
    const slab = this.slabs[loc.slabIdx];
    if (loc.kind === UORQ_KIND.INT4_BP_G256) {
      const u = this.allocUniform([k, nOut, loc.byteOffset >>> 2, 0, 0, 0, 0, 0]);
      this.dispatch('k_int4_bp_g256_matvec', [
        { binding: 0, resource: u },
        { binding: 1, resource: { buffer: this.actPosBuf } },
        { binding: 2, resource: { buffer: this.actNegBuf } },
        { binding: 3, resource: { buffer: this.actMaxBuf } },
        { binding: 4, resource: { buffer: slab } },
        { binding: 5, resource: { buffer: outBuf } },
      ], Math.ceil(nOut / 8));
    } else if (loc.kind === UORQ_KIND.INT4_BP_G64) {
      const u = this.allocUniform([k, nOut, loc.byteOffset >>> 2, 0, 0, 0, 0, 0]);
      this.dispatch('k_int4_bp_g64_matvec', [
        { binding: 0, resource: u },
        { binding: 1, resource: { buffer: this.actPosBuf } },
        { binding: 2, resource: { buffer: this.actNegBuf } },
        { binding: 3, resource: { buffer: this.actMaxBuf } },
        { binding: 4, resource: { buffer: slab } },
        { binding: 5, resource: { buffer: outBuf } },
      ], Math.ceil(nOut / 64));
    } else if (loc.kind === UORQ_KIND.E8_240_G256) {
      const u = this.allocUniform([k, nOut, loc.byteOffset, 0, 0, 0, 0, 0]);
      this.dispatch('k_e8_240_g256_matvec', [
        { binding: 0, resource: u },
        { binding: 1, resource: { buffer: this.actI8Buf } },
        { binding: 2, resource: { buffer: this.actMaxBuf } },
        { binding: 3, resource: { buffer: this.e8Buf } },
        { binding: 4, resource: { buffer: slab } },
        { binding: 5, resource: { buffer: outBuf } },
      ], Math.ceil(nOut / 8));
    } else {
      throw new Error(`Unsupported hot matvec kind ${loc.kind} for ${name}`);
    }
  }

  private hcMix(normName: string, downInjectName: string | null, downName: string | null, upName: string): void {
    const { dModel: d, hcMult: hc, hcLowRank: lr, rmsEpsQ32 } = this.cfg;
    const hcDim = d * hc;
    const epsLo = Number(rmsEpsQ32 & 0xffffffffn);
    const epsHi = Number(rmsEpsQ32 >> 32n);
    this.dispatch('k_grouped_rmsnorm', [
      { binding: 0, resource: this.allocUniform([hc, d, epsLo, epsHi, 0, this.q16Loc.get(normName)!, 0, 0]) },
      { binding: 1, resource: { buffer: this.resHcBuf } },
      { binding: 2, resource: { buffer: this.q16WeightsBuf } },
      { binding: 3, resource: { buffer: this.xnBuf } },
    ], hc);
    this.qFwht(hcDim, this.xnBuf);
    if (downName) {
      this.matvecHot(downName, hcDim, lr, this.liBuf);
    } else {
      this.matvecHot(downInjectName!, hcDim, lr + hc, this.liBuf);
    }
    this.dispatch('k_silu_div_hc', [
      { binding: 0, resource: this.allocUniform([lr, hc, 0, 0]) },
      { binding: 1, resource: { buffer: this.lutBuf } },
      { binding: 2, resource: { buffer: this.liBuf } },
    ], Math.ceil(lr / 64));
    this.qFwht(lr, this.liBuf);
    this.matvecHot(upName, lr, hcDim, this.gateBuf);
    this.dispatch('k_hc_gate_mean', [
      { binding: 0, resource: this.allocUniform([d, hc, 0, 0, 0, 0, 0, 0]) },
      { binding: 1, resource: { buffer: this.xnBuf } },
      { binding: 2, resource: { buffer: this.gateBuf } },
      { binding: 3, resource: { buffer: this.lutBuf } },
      { binding: 4, resource: { buffer: this.curBuf } },
    ], Math.ceil(d / 64));
  }

  private hcCombine(blockOutBuf: GpuBufferLike, injOff: number): void {
    const { dModel: d, hcMult: hc } = this.cfg;
    this.dispatch('k_hc_combine', [
      { binding: 0, resource: this.allocUniform([d, hc, 0, 0, injOff, 0, 0, 0]) },
      { binding: 1, resource: { buffer: blockOutBuf } },
      { binding: 2, resource: { buffer: this.liBuf } },
      { binding: 3, resource: { buffer: this.lutBuf } },
      { binding: 4, resource: { buffer: this.resHcBuf } },
    ], Math.ceil((d * hc) / 64));
  }

  private loadActiveExperts(il: number, topIds: readonly number[]): { expStride: number; gateBytes: number; upBytes: number; downBytes: number; kind: number } {
    const topK = topIds.length;
    if (this.moeMicroBuf) {
      const m = this.moeMicroLoc[il];
      for (let k = 0; k < topK; k++) {
        const eid = topIds[k];
        const dstBase = k * m.expBytes;
        this.moeActiveHost.set(this.moeMicroBuf.subarray(m.gateOff + eid * m.gateBytes, m.gateOff + (eid + 1) * m.gateBytes), dstBase);
        this.moeActiveHost.set(this.moeMicroBuf.subarray(m.upOff + eid * m.upBytes, m.upOff + (eid + 1) * m.upBytes), dstBase + m.gateBytes);
        this.moeActiveHost.set(this.moeMicroBuf.subarray(m.downOff + eid * m.downBytes, m.downOff + (eid + 1) * m.downBytes), dstBase + m.gateBytes + m.upBytes);
      }
      this.device.queue.writeBuffer(this.moeActiveBuf, 0, this.moeActiveHost.subarray(0, Math.ceil((topK * m.expBytes) / 4) * 4));
      return { expStride: m.expBytes, gateBytes: m.gateBytes, upBytes: m.upBytes, downBytes: m.downBytes, kind: m.kind };
    }
    const hdr = this.moeHeaders[il];
    const rd = this.moeReaders[il];
    for (let k = 0; k < topK; k++) {
      const eid = topIds[k];
      const key = (il << 16) | eid;
      let blob = this.moeLru.get(key);
      if (blob) {
        this.moeHits++;
      } else {
        this.moeMisses++;
        blob = new Uint8Array(hdr.expBytes);
        rd.read(blob, { at: hdr.dataOffset + eid * hdr.expBytes });
        this.moeLru.set(key, blob);
      }
      this.moeActiveHost.set(blob, k * hdr.expBytes);
    }
    this.device.queue.writeBuffer(this.moeActiveBuf, 0, this.moeActiveHost.subarray(0, Math.ceil((topK * hdr.expBytes) / 4) * 4));
    return { expStride: hdr.expBytes, gateBytes: hdr.gateBytes, upBytes: hdr.upBytes, downBytes: hdr.downBytes, kind: hdr.kind };
  }

  private async runToken(tokId: number, qsaMode: Q40QsaModeName, computeNext: boolean, wantHash: boolean): Promise<{ argmax: number; hash: bigint }> {
    const cfg = this.cfg;
    const { dModel: d, hcMult: hc, hcLowRank: lr, rmsEpsQ32, nHead: nh, nHeadKv: nhkv, headDim: hd, ropeDim: rdim, ssmDConv: convK, ssmDInner: dIn, ssmDState: sDim, ssmDtRank: nv, ssmNGroup: nk, nExpert: nExp, nExpertUsed: topK, nFfExp: ff, nFfShexp: sff } = cfg;
    const hcDim = d * hc;
    const qkvC = sDim * nk * 2 + dIn;
    const epsLo = Number(rmsEpsQ32 & 0xffffffffn);
    const epsHi = Number(rmsEpsQ32 >> 32n);
    const qsaModeCode = qsaMode === 'cubic' ? 0 : qsaMode === 'ratpoly8' ? 1 : 2;
    const pos = Math.min(this.pos, this.maxCtx - 1);

    // 1. Decode token_embd row on CPU from OPFS (0 VRAM for 93 MB embedding table!)
    decodeEmbRowTs(this.embReader, this.embMeta, d, tokId, this.e8TabI8, this.embHotRows, this.embHost);
    const resInit = new Int32Array(hcDim);
    for (let c = 0; c < hc; c++) resInit.set(this.embHost, c * d);
    this.device.queue.writeBuffer(this.resHcBuf, 0, resInit);

    // 2. All layers (1 GPU sync per layer for MoE router top-k!)
    for (let il = 0; il < cfg.nLayer; il++) {
      const p = `blk.${il}.`;
      if (cfg.pleLayer === il) {
        const nGram = cfg.pleNgramSize;
        const perGram = cfg.pleHeadsPerNgram;
        const ctx: bigint[] = [BigInt(tokId)];
        let cut = false;
        for (let s = 1; s < nGram; s++) {
          const t = cut ? -1n : s <= this.prevTokens.length ? this.prevTokens[this.prevTokens.length - s] : -1n;
          if (t < 0n || t === cfg.pleEosTokenId) cut = true;
          ctx.push(cut ? cfg.pleEosTokenId : t);
        }
        const phd = cfg.pleHeadDim;
        const tmpRow = new Int32Array(phd);
        for (let n = 2; n <= nGram; n++) {
          let mixed = BigInt.asUintN(64, ctx[0] * cfg.pleLayerMultipliers[0]);
          for (let j = 1; j < n; j++) mixed = BigInt.asUintN(64, mixed ^ BigInt.asUintN(64, ctx[j] * cfg.pleLayerMultipliers[j]));
          const base = (n - 2) * perGram;
          for (let g = 0; g < perGram; g++) {
            const hi = base + g;
            const row = Number((mixed % cfg.pleHeadVocabSizes[hi]) + cfg.pleHeadOffsets[hi]);
            if (this.pleHybrid) {
              this.pleHybrid.readRowQ16(row, tmpRow);
            } else if (this.pleRawBytes) {
              decodePleRow18BQ16(this.pleRawBytes.subarray(row * 18, row * 18 + 18), tmpRow);
            }
            this.pleEmbHost.set(tmpRow, hi * phd);
          }
        }
        this.device.queue.writeBuffer(this.pleEmbBuf, 0, this.pleEmbHost);
        this.qFwht(cfg.pleNHeads * phd, this.pleEmbBuf);
        this.matvecHot(`${p}ple_key.weight`, cfg.pleNHeads * phd, hcDim, this.pleKeyBuf);
        this.matvecHot(`${p}ple_value.weight`, cfg.pleNHeads * phd, d, this.pleValBuf);
        this.dispatch('k_grouped_rmsnorm', [
          { binding: 0, resource: this.allocUniform([hc, d, epsLo, epsHi, 0, this.q16Loc.get(`${p}ple_norm_key.weight`)!, 0, 0]) },
          { binding: 1, resource: { buffer: this.pleKeyBuf } },
          { binding: 2, resource: { buffer: this.q16WeightsBuf } },
          { binding: 3, resource: { buffer: this.pleKnBuf } },
        ], hc);
        this.dispatch('k_grouped_rmsnorm', [
          { binding: 0, resource: this.allocUniform([hc, d, epsLo, epsHi, 0, this.q16Loc.get(`${p}ple_norm_query.weight`)!, 0, 0]) },
          { binding: 1, resource: { buffer: this.resHcBuf } },
          { binding: 2, resource: { buffer: this.q16WeightsBuf } },
          { binding: 3, resource: { buffer: this.pleQnBuf } },
        ], hc);
        this.dispatch('k_ple_gate_apply', [
          { binding: 0, resource: this.allocUniform([d, 0, 0, 0, 0, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.pleKnBuf } },
          { binding: 2, resource: { buffer: this.pleQnBuf } },
          { binding: 3, resource: { buffer: this.pleValBuf } },
          { binding: 4, resource: { buffer: this.lutBuf } },
          { binding: 5, resource: { buffer: this.pleGatedBuf } },
        ], hc);
        this.dispatch('k_grouped_rmsnorm', [
          { binding: 0, resource: this.allocUniform([hc, d, epsLo, epsHi, 0, this.q16Loc.get(`${p}ple_norm_conv.weight`)!, 0, 0]) },
          { binding: 1, resource: { buffer: this.pleGatedBuf } },
          { binding: 2, resource: { buffer: this.q16WeightsBuf } },
          { binding: 3, resource: { buffer: this.pleNormGBuf } },
        ], hc);
        this.dispatch('k_ple_conv_update_add', [
          { binding: 0, resource: this.allocUniform([hcDim, cfg.pleConvKernel, cfg.pleNgramSize, 0, 0, this.q16Loc.get(`${p}ple_conv1d.weight`)!, 0, 0]) },
          { binding: 1, resource: { buffer: this.pleNormGBuf } },
          { binding: 2, resource: { buffer: this.pleGatedBuf } },
          { binding: 3, resource: { buffer: this.q16WeightsBuf } },
          { binding: 4, resource: { buffer: this.lutBuf } },
          { binding: 5, resource: { buffer: this.pleHistBuf } },
          { binding: 6, resource: { buffer: this.resHcBuf } },
        ], Math.ceil(hcDim / 64));
      }

      this.hcMix(`${p}hc_attn_norm.weight`, `${p}hc_attn_down_inject.weight`, null, `${p}hc_attn_up.weight`);
      if (cfg.isRecr[il]) {
        this.qFwht(d, this.curBuf);
        this.matvecHot(`${p}attn_qkv_gate.weight`, d, qkvC + dIn, this.qkvzBuf);
        this.matvecHot(`${p}ssm_beta_alpha.weight`, d, nv * 2, this.baBuf);
        this.dispatch('k_ssm_conv_silu', [
          { binding: 0, resource: this.allocUniform([qkvC, convK, 0, this.q16Loc.get(`${p}ssm_conv1d.weight`)!, this.ssmHistOffs[il], 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.qkvzBuf } },
          { binding: 2, resource: { buffer: this.q16WeightsBuf } },
          { binding: 3, resource: { buffer: this.lutBuf } },
          { binding: 4, resource: { buffer: this.ssmHistBuf } },
          { binding: 5, resource: { buffer: this.qkvSBuf } },
        ], Math.ceil(qkvC / 64));
        this.dispatch('k_l2_norm_heads', [
          { binding: 0, resource: this.allocUniform([nk, sDim, epsLo, epsHi, 0, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.qkvSBuf } },
          { binding: 2, resource: { buffer: this.qnBuf } },
        ], nk);
        this.dispatch('k_l2_norm_heads', [
          { binding: 0, resource: this.allocUniform([nk, sDim, epsLo, epsHi, nk * sDim, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.qkvSBuf } },
          { binding: 2, resource: { buffer: this.knBuf } },
        ], nk);
        this.dispatch('k_deltanet_q18_step', [
          { binding: 0, resource: this.allocUniform([nk, nv, sDim, epsLo, 0, 0, nk * sDim * 2, 0]) },
          { binding: 1, resource: this.allocUniform([qkvC, this.q16Loc.get(`${p}ssm_a`)!, this.q16Loc.get(`${p}ssm_dt.bias`)!, this.q16Loc.get(`${p}ssm_norm.weight`)!, this.ssmStateOffs[il], 0, epsHi, 0]) },
          { binding: 2, resource: { buffer: this.qnBuf } },
          { binding: 3, resource: { buffer: this.knBuf } },
          { binding: 4, resource: { buffer: this.qkvSBuf } },
          { binding: 5, resource: { buffer: this.baBuf } },
          { binding: 6, resource: { buffer: this.qkvzBuf } },
          { binding: 7, resource: { buffer: this.q16WeightsBuf } },
          { binding: 8, resource: { buffer: this.lutBuf } },
          { binding: 9, resource: { buffer: this.ssmStateBuf } },
          { binding: 10, resource: { buffer: this.attnOBuf } },
        ], nv);
        this.qFwht(dIn, this.attnOBuf);
        this.matvecHot(`${p}ssm_out.weight`, dIn, d, this.blockOutBuf);
      } else {
        this.qFwht(d, this.curBuf);
        this.matvecHot(`${p}attn_q.weight`, d, nh * hd * 2, this.qkvzBuf);
        this.matvecHot(`${p}attn_k.weight`, d, nhkv * hd, this.knBuf);
        this.matvecHot(`${p}attn_v.weight`, d, nhkv * hd, this.attnOBuf); // temp V -> copy to kvBuf
        const kvOff = this.kvOffs[il];
        const kvKPosOff = kvOff + pos * nhkv * hd;
        const kvVPosOff = this.kvVBase + kvOff + pos * nhkv * hd;
        this.beginEnc().copyBufferToBuffer(this.attnOBuf, 0, this.kvBuf, kvVPosOff * 4, nhkv * hd * 4);
        this.dispatch('k_qsa_norm_rope', [
          { binding: 0, resource: this.allocUniform([nh, nhkv, hd, rdim, pos, epsLo, epsHi, this.q16Loc.get(`${p}attn_q_norm.weight`)!]) },
          { binding: 1, resource: this.allocUniform([this.q16Loc.get(`${p}attn_k_norm.weight`)!, 0, 0, 0, 0, kvKPosOff, 0, 0]) },
          { binding: 2, resource: { buffer: this.qkvzBuf } },
          { binding: 3, resource: { buffer: this.knBuf } },
          { binding: 4, resource: { buffer: this.q16WeightsBuf } },
          { binding: 5, resource: { buffer: this.ropeCosBuf } },
          { binding: 6, resource: { buffer: this.ropeSinBuf } },
          { binding: 7, resource: { buffer: this.qnBuf } },
          { binding: 8, resource: { buffer: this.gateBuf } },
          { binding: 9, resource: { buffer: this.kvBuf } },
        ], nh + nhkv);
        const s3Off = this.q16Loc.get(`${p}attn_s3_class.weight`);
        const hasS3 = s3Off !== undefined;
        const nBlk = hd >> 2;
        const kBlkStride = nhkv * nBlk;
        const kvIdxBase = this.kvIdxOffs[il];
        const kvGainBase = kvIdxBase + this.totalKvBlkStride;
        if (hasS3) {
          this.dispatch('k_qsa_quant_2i', [
            { binding: 0, resource: this.allocUniform([nh * nBlk, 0, 0, 0, 0, nh * nBlk, 0, 0]) },
            { binding: 1, resource: { buffer: this.qnBuf } },
            { binding: 2, resource: { buffer: this.tab2iBuf } },
            { binding: 3, resource: { buffer: this.qIdxGainBuf } },
          ], Math.ceil((nh * nBlk) / 64));
          this.dispatch('k_qsa_quant_2i', [
            { binding: 0, resource: this.allocUniform([0, nhkv * nBlk, 0, kvKPosOff, 0, 0, kvIdxBase + pos * kBlkStride, kvGainBase + pos * kBlkStride]) },
            { binding: 1, resource: { buffer: this.kvBuf } },
            { binding: 2, resource: { buffer: this.tab2iBuf } },
            { binding: 3, resource: { buffer: this.kvKIdxGainBuf } },
          ], Math.ceil((nhkv * nBlk) / 64));
        }
        const useS3Mode = (hasS3 ? 1 : 0) | (qsaModeCode << 1);
        this.dispatch('k_qsa_attend_ratpoly16', [
          { binding: 0, resource: this.allocUniform([nh, nhkv, hd, pos + 1, useS3Mode, cfg.qsaCubicBiasQ16, kvOff, this.kvVBase + kvOff]) },
          { binding: 1, resource: { buffer: this.qnBuf } },
          { binding: 2, resource: { buffer: this.gateBuf } },
          { binding: 3, resource: { buffer: this.kvBuf } },
          { binding: 4, resource: { buffer: this.qIdxGainBuf } },
          { binding: 5, resource: { buffer: this.kvKIdxGainBuf } },
          { binding: 6, resource: { buffer: this.relClsBuf } },
          { binding: 7, resource: { buffer: this.q16WeightsBuf } },
          { binding: 8, resource: { buffer: this.lutBuf } },
          { binding: 9, resource: { buffer: this.attnOBuf } },
          { binding: 10, resource: this.allocUniform([0, 0, s3Off ?? 0, 0, kvGainBase, kvIdxBase, 0, 0]) },
        ], nh);
        this.qFwht(d, this.attnOBuf);
        this.matvecHot(`${p}attn_output.weight`, d, d, this.blockOutBuf);
      }
      this.hcCombine(this.blockOutBuf, lr);

      // FFN HC Mix + Router Top-K
      this.hcMix(`${p}hc_ffn_norm.weight`, `${p}hc_ffn_down_inject.weight`, null, `${p}hc_ffn_up.weight`);
      this.qFwht(d, this.curBuf, 1, 1);
      this.matvecHot(`${p}ffn_gate_inp.weight`, d, nExp, this.rLogitsBuf);
      this.dispatch('k_router_topk', [
        { binding: 0, resource: this.allocUniform([nExp, topK, 0, 0, 0, 0, 0, 0]) },
        { binding: 1, resource: { buffer: this.rLogitsBuf } },
        { binding: 2, resource: { buffer: this.lutBuf } },
        { binding: 3, resource: { buffer: this.routerIdsBuf } },
        { binding: 4, resource: { buffer: this.routerWBuf } },
      ], 1);
      this.flushEncoder((enc) => {
        enc.copyBufferToBuffer(this.routerIdsBuf, 0, this.routerReadbackBuf, 0, topK * 4);
        enc.copyBufferToBuffer(this.routerWBuf, 0, this.routerReadbackBuf, 64, topK * 4);
      });
      await this.routerReadbackBuf.mapAsync(GPU_MAP_READ, 0, 128);
      const rIds = Array.from(new Int32Array(this.routerReadbackBuf.getMappedRange(0, topK * 4).slice(0)));
      this.routerReadbackBuf.unmap();

      const moeInfo = this.loadActiveExperts(il, rIds);
      if (moeInfo.kind === UORQ_KIND.E8_240_G512) {
        this.dispatch('k_e8_240_g512_matvec_batch', [
          { binding: 0, resource: this.allocUniform([d, ff, 0, moeInfo.expStride, 0, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.actI8Buf } }, { binding: 2, resource: { buffer: this.actMaxBuf } },
          { binding: 3, resource: { buffer: this.e8Buf } }, { binding: 4, resource: { buffer: this.moeActiveBuf } },
          { binding: 5, resource: { buffer: this.egBuf } },
        ], Math.ceil(ff / 8), 1, topK);
        this.dispatch('k_e8_240_g512_matvec_batch', [
          { binding: 0, resource: this.allocUniform([d, ff, moeInfo.gateBytes, moeInfo.expStride, 0, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.actI8Buf } }, { binding: 2, resource: { buffer: this.actMaxBuf } },
          { binding: 3, resource: { buffer: this.e8Buf } }, { binding: 4, resource: { buffer: this.moeActiveBuf } },
          { binding: 5, resource: { buffer: this.euBuf } },
        ], Math.ceil(ff / 8), 1, topK);
      } else if (moeInfo.kind === UORQ_KIND.BW16_4096_G512) {
        this.dispatch('k_bw16_4096_g512_matvec_batch', [
          { binding: 0, resource: this.allocUniform([d, ff, 0, moeInfo.expStride, 0, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.actI8Buf } }, { binding: 2, resource: { buffer: this.actMaxBuf } },
          { binding: 3, resource: { buffer: this.bwBuf } }, { binding: 4, resource: { buffer: this.moeActiveBuf } },
          { binding: 5, resource: { buffer: this.egBuf } },
        ], Math.ceil(ff / 8), 1, topK);
        this.dispatch('k_bw16_4096_g512_matvec_batch', [
          { binding: 0, resource: this.allocUniform([d, ff, moeInfo.gateBytes, moeInfo.expStride, 0, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.actI8Buf } }, { binding: 2, resource: { buffer: this.actMaxBuf } },
          { binding: 3, resource: { buffer: this.bwBuf } }, { binding: 4, resource: { buffer: this.moeActiveBuf } },
          { binding: 5, resource: { buffer: this.euBuf } },
        ], Math.ceil(ff / 8), 1, topK);
      } else {
        this.dispatch('k_ternary_bp_g256_matvec_batch', [
          { binding: 0, resource: this.allocUniform([d, ff, 0, moeInfo.expStride >>> 2, 0, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.actPosBuf } }, { binding: 2, resource: { buffer: this.actNegBuf } },
          { binding: 3, resource: { buffer: this.actMaxBuf } }, { binding: 4, resource: { buffer: this.moeActiveBuf } },
          { binding: 5, resource: { buffer: this.egBuf } }, { binding: 6, resource: this.allocUniform([0, 0, 0, 0]) },
        ], Math.ceil(ff / 64), 1, topK);
        this.dispatch('k_ternary_bp_g256_matvec_batch', [
          { binding: 0, resource: this.allocUniform([d, ff, moeInfo.gateBytes >>> 2, moeInfo.expStride >>> 2, 0, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.actPosBuf } }, { binding: 2, resource: { buffer: this.actNegBuf } },
          { binding: 3, resource: { buffer: this.actMaxBuf } }, { binding: 4, resource: { buffer: this.moeActiveBuf } },
          { binding: 5, resource: { buffer: this.euBuf } }, { binding: 6, resource: this.allocUniform([0, 0, 0, 0]) },
        ], Math.ceil(ff / 64), 1, topK);
      }
      this.dispatch('k_swiglu_q16', [
        { binding: 0, resource: this.allocUniform([topK * ff, 0, 0, 0]) },
        { binding: 1, resource: { buffer: this.egBuf } },
        { binding: 2, resource: { buffer: this.euBuf } },
        { binding: 3, resource: { buffer: this.lutBuf } },
        { binding: 4, resource: { buffer: this.ehBuf } },
      ], Math.ceil((topK * ff) / 64));
      this.qFwht(ff, this.ehBuf, topK, 1, 0, 0, 0, 0);
      if (moeInfo.kind === UORQ_KIND.E8_240_G512) {
        this.dispatch('k_e8_240_g512_matvec_batch', [
          { binding: 0, resource: this.allocUniform([ff, d, moeInfo.gateBytes + moeInfo.upBytes, moeInfo.expStride, 1, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.actI8Buf } }, { binding: 2, resource: { buffer: this.actMaxBuf } },
          { binding: 3, resource: { buffer: this.e8Buf } }, { binding: 4, resource: { buffer: this.moeActiveBuf } },
          { binding: 5, resource: { buffer: this.edBuf } },
        ], Math.ceil(d / 8), 1, topK);
      } else if (moeInfo.kind === UORQ_KIND.BW16_4096_G512) {
        this.dispatch('k_bw16_4096_g512_matvec_batch', [
          { binding: 0, resource: this.allocUniform([ff, d, moeInfo.gateBytes + moeInfo.upBytes, moeInfo.expStride, 1, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.actI8Buf } }, { binding: 2, resource: { buffer: this.actMaxBuf } },
          { binding: 3, resource: { buffer: this.bwBuf } }, { binding: 4, resource: { buffer: this.moeActiveBuf } },
          { binding: 5, resource: { buffer: this.edBuf } },
        ], Math.ceil(d / 8), 1, topK);
      } else {
        this.dispatch('k_ternary_bp_g256_matvec_batch', [
          { binding: 0, resource: this.allocUniform([ff, d, (moeInfo.gateBytes + moeInfo.upBytes) >>> 2, moeInfo.expStride >>> 2, 1, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.actPosBuf } }, { binding: 2, resource: { buffer: this.actNegBuf } },
          { binding: 3, resource: { buffer: this.actMaxBuf } }, { binding: 4, resource: { buffer: this.moeActiveBuf } },
          { binding: 5, resource: { buffer: this.edBuf } }, { binding: 6, resource: this.allocUniform([0, 0, 0, 0]) },
        ], Math.ceil(d / 64), 1, topK);
      }
      this.dispatch('k_weighted_accum_q16_batch', [
        { binding: 0, resource: this.allocUniform([d, topK, 65536, 0, 0, 0, 0, 0]) },
        { binding: 1, resource: { buffer: this.edBuf } },
        { binding: 2, resource: { buffer: this.routerWBuf } },
        { binding: 3, resource: { buffer: this.moeOutBuf } },
      ], Math.ceil(d / 64));

      // Shared expert
      this.qFwht(d, this.curBuf);
      this.matvecHot(`${p}ffn_gate_shexp.weight`, d, sff, this.sgBuf);
      this.matvecHot(`${p}ffn_up_shexp.weight`, d, sff, this.suBuf);
      this.dispatch('k_swiglu_q16', [
        { binding: 0, resource: this.allocUniform([sff, 0, 0, 0]) },
        { binding: 1, resource: { buffer: this.sgBuf } },
        { binding: 2, resource: { buffer: this.suBuf } },
        { binding: 3, resource: { buffer: this.lutBuf } },
        { binding: 4, resource: { buffer: this.shBuf } },
      ], Math.ceil(sff / 64));
      this.qFwht(sff, this.shBuf);
      this.matvecHot(`${p}ffn_down_shexp.weight`, sff, d, this.sdBuf);
      this.dispatch('k_shared_gate_accum', [
        { binding: 0, resource: this.allocUniform([d, 0, 0, this.q16Loc.get(`${p}ffn_gate_inp_shexp.weight`)!, 0, 0, 0, 0]) },
        { binding: 1, resource: { buffer: this.sdBuf } },
        { binding: 2, resource: { buffer: this.q16WeightsBuf } },
        { binding: 3, resource: { buffer: this.curBuf } },
        { binding: 4, resource: { buffer: this.lutBuf } },
        { binding: 5, resource: { buffer: this.moeOutBuf } },
      ], 1);
      this.hcCombine(this.moeOutBuf, lr);
    }

    let argmax = 0;
    let hash = 0n;
    if (computeNext || wantHash) {
      this.hcMix('output_hc_norm.weight', null, 'output_hc_down.weight', 'output_hc_up.weight');
      this.qFwht(d, this.curBuf, 1, 1);
      if (this.outputMeta.kind === UORQ_KIND.HYBRID_INT4_E8) {
        const hotRows = Math.min(cfg.vocabSize, this.outputHotRows);
        const tailRows = cfg.vocabSize - hotRows;
        if (hotRows > 0) {
          this.dispatch('k_int4_bp_g256_matvec', [
            { binding: 0, resource: this.allocUniform([d, hotRows, 2, 0, 0, 0, 0, 0]) },
            { binding: 1, resource: { buffer: this.actPosBuf } },
            { binding: 2, resource: { buffer: this.actNegBuf } },
            { binding: 3, resource: { buffer: this.actMaxBuf } },
            { binding: 4, resource: { buffer: this.outputSlab } },
            { binding: 5, resource: { buffer: this.logitsBuf } },
          ], Math.ceil(hotRows / 8));
        }
        if (tailRows > 0) {
          const tailByteOff = 8 + hotRows * (d / 256) * 132;
          this.dispatch('k_e8_240_g256_matvec', [
            { binding: 0, resource: this.allocUniform([d, tailRows, tailByteOff, 0, 0, 0, hotRows, 0]) },
            { binding: 1, resource: { buffer: this.actI8Buf } },
            { binding: 2, resource: { buffer: this.actMaxBuf } },
            { binding: 3, resource: { buffer: this.e8Buf } },
            { binding: 4, resource: { buffer: this.outputSlab } },
            { binding: 5, resource: { buffer: this.logitsBuf } },
          ], Math.ceil(tailRows / 8));
        }
      } else {
        this.dispatch('k_int4_bp_g64_matvec', [
          { binding: 0, resource: this.allocUniform([d, cfg.vocabSize, 0, 0, 0, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.actPosBuf } },
          { binding: 2, resource: { buffer: this.actNegBuf } },
          { binding: 3, resource: { buffer: this.actMaxBuf } },
          { binding: 4, resource: { buffer: this.outputSlab } },
          { binding: 5, resource: { buffer: this.logitsBuf } },
        ], Math.ceil(cfg.vocabSize / 64));
      }
      if (wantHash) {
        this.dispatch('k_fnv1a64_i32', [
          { binding: 0, resource: this.allocUniform([cfg.vocabSize, 0, 0, 0]) },
          { binding: 1, resource: { buffer: this.logitsBuf } },
          { binding: 2, resource: { buffer: this.hashBuf } },
        ], 1);
      }
      this.dispatch('k_argmax_i32', [
        { binding: 0, resource: this.allocUniform([cfg.vocabSize, 0, 0, 0]) },
        { binding: 1, resource: { buffer: this.logitsBuf } },
        { binding: 2, resource: { buffer: this.argmaxBuf } },
      ], 1);
      this.flushEncoder((enc) => {
        enc.copyBufferToBuffer(this.argmaxBuf, 0, this.scalarReadbackBuf, 0, 4);
        if (wantHash) enc.copyBufferToBuffer(this.hashBuf, 0, this.scalarReadbackBuf, 8, 8);
      });
      await this.scalarReadbackBuf.mapAsync(GPU_MAP_READ, 0, 16);
      const dv = new DataView(this.scalarReadbackBuf.getMappedRange(0, 16).slice(0));
      this.scalarReadbackBuf.unmap();
      argmax = dv.getInt32(0, true);
      if (wantHash) hash = dv.getBigUint64(8, true);
    } else {
      this.flushEncoder();
    }

    this.prevTokens.push(BigInt(tokId));
    if (this.prevTokens.length > cfg.pleNgramSize - 1) this.prevTokens.shift();
    this.pos++;
    return { argmax, hash };
  }

  async step(tokId: number, computeNext: boolean, qsaMode: Q40QsaModeName): Promise<number> {
    const r = await this.runToken(tokId, qsaMode, computeNext, false);
    return r.argmax;
  }

  async stepFnv1a64(tokId: number, qsaMode: Q40QsaModeName): Promise<bigint> {
    const r = await this.runToken(tokId, qsaMode, true, true);
    return r.hash;
  }

  pushValidationScope(): void {
    this.device.pushErrorScope('validation');
  }

  async popValidationScope(): Promise<string | null> {
    const e = await this.device.popErrorScope();
    return e ? e.message : null;
  }

  dispose(): void {
    for (const s of this.slabs) s.destroy();
    const all = [
      this.q16WeightsBuf, this.outputSlab, this.e8Buf, this.bwBuf, this.tab2iBuf, this.relClsBuf,
      this.lutBuf, this.signsBuf, this.ropeCosBuf, this.ropeSinBuf, this.moeActiveBuf, this.resHcBuf,
      this.pleHistBuf, this.ssmHistBuf, this.ssmStateBuf, this.kvBuf, this.kvKIdxGainBuf,
      this.qIdxGainBuf, this.xnBuf, this.liBuf, this.gateBuf, this.curBuf, this.qkvzBuf,
      this.qkvSBuf, this.baBuf, this.qnBuf, this.knBuf, this.attnOBuf, this.blockOutBuf,
      this.rLogitsBuf, this.egBuf, this.euBuf, this.ehBuf, this.edBuf, this.moeOutBuf,
      this.sgBuf, this.suBuf, this.shBuf, this.sdBuf, this.pleEmbBuf, this.pleKeyBuf,
      this.pleValBuf, this.pleKnBuf, this.pleQnBuf, this.pleGatedBuf, this.pleNormGBuf,
      this.actPosBuf, this.actNegBuf, this.actI8Buf, this.actMaxBuf,
      this.fwhtTmpBuf, this.routerIdsBuf, this.routerWBuf, this.routerReadbackBuf, this.logitsBuf,
      this.argmaxBuf, this.hashBuf, this.scalarReadbackBuf, this.uniformBuf,
    ];
    for (const b of all) b.destroy();
    this.device.destroy();
  }
}

// ---------------------------------------------------------------------------
// PLE Hybrid OPFS Reader (`KIND_PLE_HYBRID_SIGN1 = 19`)
// ---------------------------------------------------------------------------

export class PleHybridOpfsReader {
  private readonly h: SyncFileReader;
  readonly nRows: number;
  readonly nHot: number;
  readonly hasVq1b: boolean;
  readonly scaleF16: number;
  private readonly cbI8: Int8Array;
  private readonly bitmap: Uint32Array;
  private readonly rankPrefix: Uint32Array;
  private readonly hotOffset: number;
  private readonly vq1bOffset: number;

  constructor(handle: SyncFileReader) {
    this.h = handle;
    const hdr = new Uint8Array(64);
    handle.read(hdr, { at: 0 });
    const dv = new DataView(hdr.buffer);
    if (hdr[0] !== 0x55 || hdr[1] !== 0x4f || hdr[2] !== 0x52 || hdr[3] !== 0x50) {
      throw new Error('Bad UORP magic');
    }
    this.nRows = Number(dv.getBigUint64(16, true));
    const kind = dv.getUint32(24, true);
    if (kind !== 19) throw new Error(`Expected KIND_PLE_HYBRID_SIGN1 (19), got ${kind}`);
    this.scaleF16 = dv.getUint32(28, true) & 0xffff;
    const cbLen = dv.getUint32(32, true);
    this.nHot = Number(dv.getBigUint64(36, true));
    this.hasVq1b = dv.getBigUint64(44, true) !== 0n;

    const cbRaw = new Uint8Array(cbLen);
    if (cbLen > 0) handle.read(cbRaw, { at: 64 });
    this.cbI8 = new Int8Array(cbRaw.buffer, cbRaw.byteOffset, cbRaw.byteLength);

    const nWords64 = Math.ceil(this.nRows / 64);
    const nBlocks = Math.ceil(nWords64 / 8);
    const bmBytes = new Uint8Array(nWords64 * 8);
    const bmOff = 64 + cbLen;
    handle.read(bmBytes, { at: bmOff });
    this.bitmap = new Uint32Array(bmBytes.buffer, bmBytes.byteOffset, nWords64 * 2);

    const rpBytes = new Uint8Array(nBlocks * 4);
    const rpOff = bmOff + nWords64 * 8;
    handle.read(rpBytes, { at: rpOff });
    this.rankPrefix = new Uint32Array(rpBytes.buffer, rpBytes.byteOffset, nBlocks);

    this.hotOffset = rpOff + nBlocks * 4;
    this.vq1bOffset = this.hotOffset + this.nHot * 18;
  }

  private popcnt32(v: number): number {
    let x = v >>> 0;
    x = x - ((x >>> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
    return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
  }

  readRowQ16(rowIdx: number, outQ16: Int32Array): void {
    const w32 = rowIdx >>> 5;
    const bit = rowIdx & 31;
    if (((this.bitmap[w32] >>> bit) & 1) !== 0) {
      const blk = w32 >>> 4;
      let rank = this.rankPrefix[blk] >>> 0;
      const startW = blk << 4;
      for (let i = startW; i < w32; i++) rank += this.popcnt32(this.bitmap[i]);
      const mask = bit === 0 ? 0 : ((1 << bit) - 1) >>> 0;
      rank += this.popcnt32(this.bitmap[w32] & mask);
      const raw = new Uint8Array(18);
      this.h.read(raw, { at: this.hotOffset + rank * 18 });
      decodePleRow18BQ16(raw, outQ16);
    } else if (this.hasVq1b) {
      const raw = new Uint8Array(1);
      this.h.read(raw, { at: this.vq1bOffset + rowIdx });
      decodePleVq1bRowQ16(raw, this.cbI8, this.scaleF16, outQ16);
    } else {
      outQ16.fill(0);
    }
  }
}

// ---------------------------------------------------------------------------
// Live WebGPU Parity Self-Test (6/6 Pure-Integer Kernels vs Exact BigInt Ref)
// ---------------------------------------------------------------------------

export interface UorQ40WebGpuSelfTestResult {
  readonly ok: boolean;
  readonly adapterLabel: string;
  readonly zeroFloatWgsl: boolean;
  readonly wgslViolations: readonly string[];
  readonly maxAbsDiff: number;
  readonly kernelsVerified: readonly string[];
  readonly elapsedMs: number;
  readonly error?: string;
}

function makeBuf(device: GpuDeviceLike, data: ArrayBufferView | null, byteSize: number, usage: number): GpuBufferLike {
  const size = Math.max(16, (byteSize + 3) & ~3);
  const buf = device.createBuffer({ size, usage: usage | GPU_USAGE.COPY_DST });
  if (data) {
    device.queue.writeBuffer(buf, 0, data);
  }
  return buf;
}

async function readBackU32(device: GpuDeviceLike, src: GpuBufferLike, byteLen: number): Promise<Uint32Array> {
  const aligned = Math.max(16, (byteLen + 3) & ~3);
  const staging = device.createBuffer({ size: aligned, usage: GPU_USAGE.MAP_READ | GPU_USAGE.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, 0, staging, 0, aligned);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPU_MAP_READ, 0, aligned);
  const copy = new Uint32Array(staging.getMappedRange(0, aligned).slice(0, byteLen));
  staging.unmap();
  staging.destroy();
  return copy;
}

function packU32Uniform(vals: readonly number[]): Uint32Array {
  return Uint32Array.from(vals);
}

/**
 * Audit every WGSL shader for zero floating-point opcodes, compile all 7 pure-integer
 * compute pipelines on the live WebGPU adapter, and verify bit-exact `max_abs_diff === 0`
 * parity against exact BigInt references across all 6 core kernel families.
 */
export async function runUorQ40WebGpuSelfTest(): Promise<UorQ40WebGpuSelfTestResult> {
  const t0 = performance.now();
  const wgslViolations: string[] = [];
  for (const s of ALL_Q40_WGSL_SHADERS) {
    const a = auditQ40WgslZeroFloat(s.code);
    if (!a.ok) wgslViolations.push(`${s.name}:${a.violations.join(',')}`);
  }
  if (wgslViolations.length > 0) {
    return {
      ok: false,
      adapterLabel: 'none',
      zeroFloatWgsl: false,
      wgslViolations,
      maxAbsDiff: -1,
      kernelsVerified: [],
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
      error: `WGSL zero-float violation: ${wgslViolations.join('; ')}`,
    };
  }

  const nav = typeof navigator !== 'undefined' ? (navigator as unknown as { gpu?: NavigatorGpuLike }) : undefined;
  if (!nav?.gpu) {
    return {
      ok: false,
      adapterLabel: 'unavailable',
      zeroFloatWgsl: true,
      wgslViolations: [],
      maxAbsDiff: -1,
      kernelsVerified: [],
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
      error: 'WebGPU is not available in this browser.',
    };
  }

  const adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    return {
      ok: false,
      adapterLabel: 'no-adapter',
      zeroFloatWgsl: true,
      wgslViolations: [],
      maxAbsDiff: -1,
      kernelsVerified: [],
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
      error: 'No compatible WebGPU adapter found.',
    };
  }

  const info: GpuAdapterInfoLike =
    adapter.info ?? (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo().catch(() => ({})) : {});
  const adapterLabel =
    [info.vendor, info.architecture, info.description || info.device].filter(Boolean).join(' · ') ||
    'WebGPU Adapter';

  const maxSb = adapter.limits?.maxStorageBuffersPerShaderStage ?? 8;
  const device = await adapter.requestDevice(
    maxSb > 8 ? { requiredLimits: { maxStorageBuffersPerShaderStage: Math.min(10, maxSb) } } : undefined
  );
  if (!device) {
    return {
      ok: false,
      adapterLabel,
      zeroFloatWgsl: true,
      wgslViolations: [],
      maxAbsDiff: -1,
      kernelsVerified: [],
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
      error: 'Failed to request WebGPU device.',
    };
  }

  const buffers: GpuBufferLike[] = [];
  const track = (b: GpuBufferLike) => { buffers.push(b); return b; };
  const verified: string[] = [];
  const diffs: string[] = [];
  let maxDiff = 0;

  try {
    device.pushErrorScope('validation');

    // Compile ALL 25 pipelines (verifies valid WGSL on real GPU driver)
    const pipes = new Map<string, GpuPipelineLike>();
    for (const s of ALL_Q40_WGSL_SHADERS) {
      const mod = device.createShaderModule({ code: s.code });
      pipes.set(s.name, device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } }));
    }

    const e8Buf = track(makeBuf(device, buildE8FlatI32(), 256 * 8 * 4, GPU_USAGE.STORAGE));
    const bwBuf = track(makeBuf(device, buildBw16FlatI32(), (240 + 1024) * 4, GPU_USAGE.STORAGE));
    const tab2iBuf = track(makeBuf(device, build2iTabFlatI32(), (480 + 480 + 120) * 4, GPU_USAGE.STORAGE));
    const relClsBuf = track(makeBuf(device, decodeRelClassLutU32(), 14400 * 4, GPU_USAGE.STORAGE));
    const lutBuf = track(makeBuf(device, buildLutBufI32(), 257 * 3 * 4, GPU_USAGE.STORAGE));

    // Shared deterministic test vector x (k=512)
    const k = 512;
    const xArr = new Int32Array(k);
    for (let i = 0; i < k; i++) xArr[i] = ((i * 73 + 19) % 251 - 125) * 384;
    const signsArr = makeRademacherSigns(k, UORQ40_FWHT_SEED);
    const signsI32 = new Int32Array(k);
    for (let i = 0; i < k; i++) signsI32[i] = signsArr[i];

    // Exact BigInt FWHT + quant reference
    const fbuf = Array.from(xArr, (v) => BigInt(v));
    fwhtBigIntInplace(fbuf, signsArr);
    let maxAbsBig = 0n;
    for (const v of fbuf) { const av = v < 0n ? -v : v; if (av > maxAbsBig) maxAbsBig = av; }
    const qI8Ref = new Int8Array(k);
    const nLanes64 = k / 64;
    const posRef = new BigUint64Array(nLanes64 * 7);
    const negRef = new BigUint64Array(nLanes64 * 7);
    const halfM = maxAbsBig >> 1n;
    for (let i = 0; i < k; i++) {
      const v = fbuf[i];
      const av = v < 0n ? -v : v;
      let q = Number((av * 127n + halfM) / maxAbsBig);
      if (q > 127) q = 127;
      qI8Ref[i] = v >= 0n ? q : -q;
      const lane = i >>> 6;
      const m = 1n << BigInt(i & 63);
      for (let b = 0; b < 7; b++) {
        if (q & (1 << b)) {
          if (v >= 0n) posRef[lane * 7 + b] |= m;
          else negRef[lane * 7 + b] |= m;
        }
      }
    }

    // 1. Verify k_fwht_quant_bp64
    const xBuf = track(makeBuf(device, xArr, xArr.byteLength, GPU_USAGE.STORAGE));
    const sBuf = track(makeBuf(device, signsI32, signsI32.byteLength, GPU_USAGE.STORAGE));
    const posBuf = track(makeBuf(device, null, nLanes64 * 14 * 4, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC));
    const negBuf = track(makeBuf(device, null, nLanes64 * 14 * 4, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC));
    const i8Buf = track(makeBuf(device, null, k, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC));
    const maxBuf = track(makeBuf(device, null, 8, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC));
    const fwhtTmp = track(makeBuf(device, null, k * 8, GPU_USAGE.STORAGE));
    const fwhtU = track(makeBuf(device, packU32Uniform([k, 1, 1, 0, 0, 0, 0, 0]), 32, GPU_USAGE.UNIFORM));
    {
      const p = pipes.get('k_fwht_quant_bp64')!;
      const bg = device.createBindGroup({
        layout: p.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: fwhtU } },
          { binding: 1, resource: { buffer: xBuf } },
          { binding: 2, resource: { buffer: sBuf } },
          { binding: 3, resource: { buffer: posBuf } },
          { binding: 4, resource: { buffer: negBuf } },
          { binding: 5, resource: { buffer: i8Buf } },
          { binding: 6, resource: { buffer: maxBuf } },
          { binding: 7, resource: { buffer: fwhtTmp } },
        ],
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
      device.queue.submit([enc.finish()]);
      const gotMax = await readBackU32(device, maxBuf, 8);
      const gotI8U32 = await readBackU32(device, i8Buf, k);
      const gotI8 = new Int8Array(gotI8U32.buffer, gotI8U32.byteOffset, k);
      const gotMaxBig = BigInt(gotMax[0]) | (BigInt(gotMax[1]) << 32n);
      let d0 = 0;
      if (gotMaxBig !== maxAbsBig) d0 = 1;
      for (let i = 0; i < k; i++) d0 = Math.max(d0, Math.abs(gotI8[i] - qI8Ref[i]));
      maxDiff = Math.max(maxDiff, d0);
      if (d0 > 0) diffs.push(`fwht=${d0}(m=${gotMaxBig}/${maxAbsBig})`);
      verified.push('k_fwht_quant_bp64');
    }

    // 2. Verify k_int4_bp_g256_matvec (native countOneBits!)
    const nOut = 8;
    const i4RowBytes = (k / 256) * 132;
    const i4W = new Uint8Array(nOut * i4RowBytes);
    for (let r = 0; r < nOut; r++) {
      for (let g = 0; g < k / 256; g++) {
        const off = r * i4RowBytes + g * 132;
        for (let i = 0; i < 128; i++) i4W[off + i] = (r * 37 + g * 13 + i * 7 + 5) & 0xff;
        // ScaleQ mant=1024, shift=-10 (exact 1.0)
        const dv = new DataView(i4W.buffer);
        dv.setUint16(off + 128, 1024, true);
        dv.setInt8(off + 130, -10);
      }
    }
    const i4WBuf = track(makeBuf(device, i4W, i4W.byteLength, GPU_USAGE.STORAGE));
    const i4Out = track(makeBuf(device, null, nOut * 4, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC));
    const i4U = track(makeBuf(device, packU32Uniform([k, nOut, 0, 0, 0, 0, 0, 0]), 32, GPU_USAGE.UNIFORM));
    {
      const p = pipes.get('k_int4_bp_g256_matvec')!;
      const bg = device.createBindGroup({
        layout: p.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: i4U } },
          { binding: 1, resource: { buffer: posBuf } },
          { binding: 2, resource: { buffer: negBuf } },
          { binding: 3, resource: { buffer: maxBuf } },
          { binding: 4, resource: { buffer: i4WBuf } },
          { binding: 5, resource: { buffer: i4Out } },
        ],
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
      device.queue.submit([enc.finish()]);
      const got = new Int32Array((await readBackU32(device, i4Out, nOut * 4)).buffer);
      let d1 = 0;
      for (let r = 0; r < nOut; r++) {
        const exp = dotInt4BpG256Row(posRef, negRef, maxAbsBig, k, i4W.subarray(r * i4RowBytes, (r + 1) * i4RowBytes));
        d1 = Math.max(d1, Math.abs(got[r] - exp));
      }
      maxDiff = Math.max(maxDiff, d1);
      if (d1 > 0) diffs.push(`i4=${d1}(${got[0]}/${dotInt4BpG256Row(posRef, negRef, maxAbsBig, k, i4W.subarray(0, i4RowBytes))})`);
      verified.push('k_int4_bp_g256_matvec');
    }

    // 3. Verify k_e8_240_g256_matvec (with output.weight tail offset)
    const e8TabRef = makeE8256I8();
    const e8256RowB = (k / 256) * 34;
    const e8256W = new Uint8Array(Math.ceil((nOut * e8256RowB) / 4) * 4);
    const e8256Dv = new DataView(e8256W.buffer);
    for (let r = 0; r < nOut; r++) {
      for (let g = 0; g < k / 256; g++) {
        const off = r * e8256RowB + g * 34;
        for (let b = 0; b < 32; b++) e8256W[off + b] = (r * 29 + g * 11 + b * 5 + 3) & 0xff;
        e8256Dv.setUint16(off + 32, 0x3c00, true); // 1.0 in f16
      }
    }
    const e8256WBuf = track(makeBuf(device, e8256W, e8256W.byteLength, GPU_USAGE.STORAGE));
    const e8256Out = track(makeBuf(device, null, nOut * 4, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC));
    const e8256U = track(makeBuf(device, packU32Uniform([k, nOut, 0, 0, 0, 0, 0, 0]), 32, GPU_USAGE.UNIFORM));
    {
      const p = pipes.get('k_e8_240_g256_matvec')!;
      const bg = device.createBindGroup({
        layout: p.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: e8256U } },
          { binding: 1, resource: { buffer: i8Buf } },
          { binding: 2, resource: { buffer: maxBuf } },
          { binding: 3, resource: { buffer: e8Buf } },
          { binding: 4, resource: { buffer: e8256WBuf } },
          { binding: 5, resource: { buffer: e8256Out } },
        ],
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
      device.queue.submit([enc.finish()]);
      const got = new Int32Array((await readBackU32(device, e8256Out, nOut * 4)).buffer);
      // Compare against exact 256-group reference
      let d2 = 0, e0 = 0;
      for (let r = 0; r < nOut; r++) {
        let acc = 0n;
        for (let g = 0; g < k / 256; g++) {
          const off = r * e8256RowB + g * 34;
          let gd = 0n;
          for (let b = 0; b < 32; b++) {
            const cOff = e8256W[off + b] * 8;
            for (let j = 0; j < 8; j++) gd += BigInt(qI8Ref[g * 256 + b * 8 + j]) * BigInt(e8TabRef[cOff + j]);
          }
          acc += (gd * 1024n) << 18n; // f16 1.0: mant=1024, shift=-10 -> +28-10 = 18
        }
        const exp = Number((((acc * maxAbsBig) / 127n) >> 28n));
        if (r === 0) e0 = exp;
        d2 = Math.max(d2, Math.abs(got[r] - exp));
      }
      maxDiff = Math.max(maxDiff, d2);
      if (d2 > 0) diffs.push(`e8_256=${d2}(${got[0]}/${e0})`);
      verified.push('k_e8_240_g256_matvec');
    }

    // 4. Verify k_e8_240_g512_matvec_batch
    const e8512RowB = 66;
    const e8512W = new Uint8Array(Math.ceil((nOut * e8512RowB) / 4) * 4);
    const e8512Dv = new DataView(e8512W.buffer);
    for (let r = 0; r < nOut; r++) {
      const off = r * e8512RowB;
      for (let b = 0; b < 64; b++) e8512W[off + b] = (r * 17 + b * 9 + 1) & 0xff;
      e8512Dv.setUint16(off + 64, 0x3c00, true);
    }
    const e8512WBuf = track(makeBuf(device, e8512W, e8512W.byteLength, GPU_USAGE.STORAGE));
    const e8512Out = track(makeBuf(device, null, nOut * 4, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC));
    const e8512U = track(makeBuf(device, packU32Uniform([k, nOut, 0, nOut * e8512RowB, 0, 0, 0, 0]), 32, GPU_USAGE.UNIFORM));
    {
      const p = pipes.get('k_e8_240_g512_matvec_batch')!;
      const bg = device.createBindGroup({
        layout: p.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: e8512U } },
          { binding: 1, resource: { buffer: i8Buf } },
          { binding: 2, resource: { buffer: maxBuf } },
          { binding: 3, resource: { buffer: e8Buf } },
          { binding: 4, resource: { buffer: e8512WBuf } },
          { binding: 5, resource: { buffer: e8512Out } },
        ],
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1, 1, 1); pass.end();
      device.queue.submit([enc.finish()]);
      const got = new Int32Array((await readBackU32(device, e8512Out, nOut * 4)).buffer);
      let d3 = 0;
      for (let r = 0; r < nOut; r++) {
        const exp = dotE8240G512Row(qI8Ref, maxAbsBig, e8512W.subarray(r * e8512RowB, (r + 1) * e8512RowB), e8TabRef);
        d3 = Math.max(d3, Math.abs(got[r] - exp));
      }
      maxDiff = Math.max(maxDiff, d3);
      if (d3 > 0) diffs.push(`e8_512=${d3}(${got[0]}/${dotE8240G512Row(qI8Ref, maxAbsBig, e8512W.subarray(0, e8512RowB), e8TabRef)})`);
      verified.push('k_e8_240_g512_matvec_batch');
    }

    // 5. Verify k_bw16_4096_g512_matvec_batch
    const bwTabRef = makeBw16Tables();
    const bwRowB = 50;
    const bwW = new Uint8Array(Math.ceil((nOut * bwRowB) / 4) * 4);
    const bwDv = new DataView(bwW.buffer);
    for (let r = 0; r < nOut; r++) {
      const off = r * bwRowB;
      for (let pIdx = 0; pIdx < 16; pIdx++) {
        const c0 = (r * 131 + pIdx * 211) % 4096;
        const c1 = (r * 97 + pIdx * 317 + 3840) % 4096; // exercises both Type-II & Type-I!
        bwW[off + pIdx * 3] = c0 & 0xff;
        bwW[off + pIdx * 3 + 1] = ((c0 >>> 8) & 0x0f) | ((c1 & 0x0f) << 4);
        bwW[off + pIdx * 3 + 2] = (c1 >>> 4) & 0xff;
      }
      bwDv.setUint16(off + 48, 0x3c00, true);
    }
    const bwWBuf = track(makeBuf(device, bwW, bwW.byteLength, GPU_USAGE.STORAGE));
    const bwOut = track(makeBuf(device, null, nOut * 4, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC));
    const bwU = track(makeBuf(device, packU32Uniform([k, nOut, 0, nOut * bwRowB, 0, 0, 0, 0]), 32, GPU_USAGE.UNIFORM));
    {
      const p = pipes.get('k_bw16_4096_g512_matvec_batch')!;
      const bg = device.createBindGroup({
        layout: p.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: bwU } },
          { binding: 1, resource: { buffer: i8Buf } },
          { binding: 2, resource: { buffer: maxBuf } },
          { binding: 3, resource: { buffer: bwBuf } },
          { binding: 4, resource: { buffer: bwWBuf } },
          { binding: 5, resource: { buffer: bwOut } },
        ],
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1, 1, 1); pass.end();
      device.queue.submit([enc.finish()]);
      const got = new Int32Array((await readBackU32(device, bwOut, nOut * 4)).buffer);
      let d4 = 0;
      for (let r = 0; r < nOut; r++) {
        const exp = dotBw164096G512Row(qI8Ref, maxAbsBig, bwW.subarray(r * bwRowB, (r + 1) * bwRowB), bwTabRef);
        d4 = Math.max(d4, Math.abs(got[r] - exp));
      }
      maxDiff = Math.max(maxDiff, d4);
      if (d4 > 0) diffs.push(`bw16=${d4}(${got[0]}/${dotBw164096G512Row(qI8Ref, maxAbsBig, bwW.subarray(0, bwRowB), bwTabRef)})`);
      verified.push('k_bw16_4096_g512_matvec_batch');
    }

    // 6. Verify k_qsa_quant_2i + k_qsa_attend_ratpoly16 (S³ 9-class + RatPoly16)
    const hd = 8, nBlk = 2, seqLen = 3;
    const qnArr = new Int32Array([42000, -19000, 31000, 8000, -12000, 55000, 14000, -27000]);
    const gArr = new Int32Array([10000, -20000, 30000, 40000, -15000, 25000, 35000, -5000]);
    const kvKArr = new Int32Array([
      -8000, 33000, -41000, 29000, 21000, -17000, 38000, 11000,
      15000, 12000, 9000, -6000, 20000, -30000, 10000, 40000,
      -5000, -22000, 18000, 7000, -10000, 8000, -15000, 32000,
    ]);
    const kvVArr = new Int32Array([
      10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000,
      -10000, 15000, -20000, 25000, -30000, 35000, -40000, 45000,
      5000, -5000, 12000, -12000, 22000, -22000, 32000, -32000,
    ]);
    const kvBoth = new Int32Array(kvKArr.length + kvVArr.length);
    kvBoth.set(kvKArr, 0); kvBoth.set(kvVArr, kvKArr.length);
    const s3Cls = new Int32Array([120000, -80000, 60000, -40000, 20000, -10000, 50000, -70000, 90000]);

    const qIdxRef = new Uint8Array(nBlk), qGainRef = new BigUint64Array(nBlk);
    for (let b = 0; b < nBlk; b++) {
      const [id, gn] = quantizeNearest2iQ16(qnArr[b * 4], qnArr[b * 4 + 1], qnArr[b * 4 + 2], qnArr[b * 4 + 3]);
      qIdxRef[b] = id; qGainRef[b] = gn;
    }
    const kIdxRef = new Uint8Array(seqLen * nBlk), kGainRef = new BigUint64Array(seqLen * nBlk);
    for (let t = 0; t < seqLen; t++) {
      for (let b = 0; b < nBlk; b++) {
        const o = t * hd + b * 4;
        const [id, gn] = quantizeNearest2iQ16(kvKArr[o], kvKArr[o + 1], kvKArr[o + 2], kvKArr[o + 3]);
        kIdxRef[t * nBlk + b] = id; kGainRef[t * nBlk + b] = gn;
      }
    }

    const qnBuf = track(makeBuf(device, qnArr, qnArr.byteLength, GPU_USAGE.STORAGE));
    const gBuf = track(makeBuf(device, gArr, gArr.byteLength, GPU_USAGE.STORAGE));
    const kvBuf = track(makeBuf(device, kvBoth, kvBoth.byteLength, GPU_USAGE.STORAGE));
    const s3Buf = track(makeBuf(device, s3Cls, s3Cls.byteLength, GPU_USAGE.STORAGE));
    const qigBuf = track(makeBuf(device, null, nBlk * 2 * 4, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC));
    const kigBuf = track(makeBuf(device, null, seqLen * nBlk * 2 * 4, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC));
    const qsaOut = track(makeBuf(device, null, hd * 4, GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC));
    // Run quant_2i on q and each k token
    const p2i = pipes.get('k_qsa_quant_2i')!;
    const pQsa = pipes.get('k_qsa_attend_ratpoly16')!;
    {
      const enc = device.createCommandEncoder();
      const qU = track(makeBuf(device, packU32Uniform([nBlk, 0, 0, 0, 0, nBlk, 0, 0]), 32, GPU_USAGE.UNIFORM));
      const bgQ = device.createBindGroup({
        layout: p2i.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: qU } },
          { binding: 1, resource: { buffer: qnBuf } },
          { binding: 2, resource: { buffer: tab2iBuf } },
          { binding: 3, resource: { buffer: qigBuf } },
        ],
      });
      const passQ = enc.beginComputePass();
      passQ.setPipeline(p2i); passQ.setBindGroup(0, bgQ); passQ.dispatchWorkgroups(1); passQ.end();
      device.queue.submit([enc.finish()]);
      const gotQig = await readBackU32(device, qigBuf, nBlk * 2 * 4);
      let dq = 0;
      for (let b = 0; b < nBlk; b++) {
        dq = Math.max(dq, Math.abs(gotQig[b] - qIdxRef[b]));
        dq = Math.max(dq, Math.abs(gotQig[nBlk + b] - Number(qGainRef[b])));
      }
      maxDiff = Math.max(maxDiff, dq);
      if (dq > 0) diffs.push(`q2i=${dq}(${gotQig[0]}/${qIdxRef[0]},${gotQig[nBlk]}/${qGainRef[0]})`);
      // Upload exact k_idx_g for attend parity check
      const kigArr = new Uint32Array(seqLen * nBlk * 2);
      for (let i = 0; i < seqLen * nBlk; i++) {
        kigArr[i] = kIdxRef[i];
        kigArr[seqLen * nBlk + i] = Number(kGainRef[i]);
      }
      device.queue.writeBuffer(kigBuf, 0, kigArr);

      // use_s3_and_mode: bit0=1 (use_s3), bits[1..2]=2 (ratpoly16) => 5
      const qsaU = track(makeBuf(device, packU32Uniform([1, 1, hd, seqLen, 5, 32768, 0, kvKArr.length]), 32, GPU_USAGE.UNIFORM));
      const qsaE = track(makeBuf(device, packU32Uniform([0, 0, 0, 0, seqLen * nBlk, 0, 0, 0]), 32, GPU_USAGE.UNIFORM));
      const bgA = device.createBindGroup({
        layout: pQsa.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: qsaU } },
          { binding: 1, resource: { buffer: qnBuf } },
          { binding: 2, resource: { buffer: gBuf } },
          { binding: 3, resource: { buffer: kvBuf } },
          { binding: 4, resource: { buffer: qigBuf } },
          { binding: 5, resource: { buffer: kigBuf } },
          { binding: 6, resource: { buffer: relClsBuf } },
          { binding: 7, resource: { buffer: s3Buf } },
          { binding: 8, resource: { buffer: lutBuf } },
          { binding: 9, resource: { buffer: qsaOut } },
          { binding: 10, resource: { buffer: qsaE } },
        ],
      });
      const encA = device.createCommandEncoder();
      const passA = encA.beginComputePass();
      passA.setPipeline(pQsa); passA.setBindGroup(0, bgA); passA.dispatchWorkgroups(1); passA.end();
      device.queue.submit([encA.finish()]);
      const gotO = new Int32Array((await readBackU32(device, qsaOut, hd * 4)).buffer);

      // Exact BigInt reference for RatPoly16 + S³ 9-class
      const invSqrtHd = isqrtBigInt((1n << 64n) / BigInt(hd));
      const scRef = new Int32Array(seqLen);
      for (let t = 0; t < seqLen; t++) {
        let dot = 0n;
        for (let i = 0; i < hd; i++) dot += BigInt(qnArr[i]) * BigInt(kvKArr[t * hd + i]);
        let sv = Number(((dot >> 16n) * invSqrtHd) >> 32n);
        const s3 = s3ClassScoreQ16(qIdxRef, qGainRef, kIdxRef, t * nBlk, kGainRef, s3Cls, 0, invSqrtHd);
        sv = Math.max(-2147483648, Math.min(2147483647, sv + s3));
        scRef[t] = sv;
      }
      const wRef = new Int32Array(seqLen);
      qsaRatPoly16Q16(scRef, wRef);
      const sig = (x: number) => {
        const lo = -8 * Q16_ONE, hi = 8 * Q16_ONE;
        if (x <= lo) return 0; if (x >= hi) return Q16_ONE;
        const u = x - lo; const idx = u >>> 12; const frac = u & 4095;
        return Q40_LUT_SIGMOID[idx] + Number((BigInt(Q40_LUT_SIGMOID[idx + 1] - Q40_LUT_SIGMOID[idx]) * BigInt(frac)) >> 12n);
      };
      let d5 = 0, o0e = 0;
      for (let i = 0; i < hd; i++) {
        let acc = 0n;
        for (let t = 0; t < seqLen; t++) acc += BigInt(wRef[t]) * BigInt(kvVArr[t * hd + i]);
        const oq = acc >> 16n;
        const exp = Number((oq * BigInt(sig(gArr[i]))) >> 16n);
        if (i === 0) o0e = exp;
        d5 = Math.max(d5, Math.abs(gotO[i] - exp));
      }
      maxDiff = Math.max(maxDiff, d5);
      if (d5 > 0) diffs.push(`qsa=${d5}(${gotO[0]}/${o0e})`);
      verified.push('k_qsa_quant_2i+k_qsa_attend_ratpoly16');
    }

    const gpuErr = await device.popErrorScope();
    if (gpuErr) {
      return {
        ok: false,
        adapterLabel,
        zeroFloatWgsl: true,
        wgslViolations: [],
        maxAbsDiff: maxDiff,
        kernelsVerified: verified,
        elapsedMs: Number((performance.now() - t0).toFixed(1)),
        error: `WebGPU validation error: ${gpuErr.message}`,
      };
    }

    return {
      ok: maxDiff === 0 && verified.length === 6,
      adapterLabel,
      zeroFloatWgsl: true,
      wgslViolations: [],
      maxAbsDiff: maxDiff,
      kernelsVerified: verified,
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
      ...(diffs.length > 0 ? { error: `maxAbsDiff=${maxDiff} [${diffs.join(', ')}]` } : {}),
    };
  } catch (err) {
    return {
      ok: false,
      adapterLabel,
      zeroFloatWgsl: true,
      wgslViolations: [],
      maxAbsDiff: maxDiff,
      kernelsVerified: verified,
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
      error: err instanceof Error ? err.message : String(err),
    };
  } finally {
    for (const b of buffers) b.destroy();
    device.destroy();
  }
}

export async function runUorQ40MicroWebGpuParity(
  microBytes: Uint8Array,
  tokens: readonly number[] = [10, 17, 24, 31, 38, 45, 52, 59],
  qsaMode: Q40QsaModeName = 'ratpoly16'
): Promise<{ ok: boolean; hashHex: string; adapterLabel: string; elapsedMs: number; validationError: string | null }> {
  const t0 = performance.now();
  const eng = await UorQ40WebGpuEngine.openMicroInMemory(microBytes, 64);
  try {
    eng.pushValidationScope();
    eng.reset();
    let lastHash = 0n;
    for (let i = 0; i < tokens.length; i++) {
      if (i + 1 === tokens.length) {
        lastHash = await eng.stepFnv1a64(tokens[i], qsaMode);
      } else {
        await eng.step(tokens[i], false, qsaMode);
      }
    }
    const validationError = await eng.popValidationScope();
    const stats = eng.getStats();
    return {
      ok: !validationError,
      hashHex: `0x${lastHash.toString(16).padStart(16, '0')}`,
      adapterLabel: stats.adapterLabel,
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
      validationError,
    };
  } finally {
    eng.dispose();
  }
}
