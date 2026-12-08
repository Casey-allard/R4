/**
 * UOR-R4 Native WebAssembly SIMD128 (`v128`) + Relaxed-SIMD FMA 1024-Bit Ternary Popcount Engine
 *
 * Inspired by `afflom/VerdantUI` (`verdantWasmSimd.ts` `FuncBuilder`, Relaxed-SIMD probe,
 * and 6-instruction `hsum4Rows` transpose) adapted directly for UOR-R4's zero-multiply
 * Z/256Z Ternary Bit-Plane format (`.uor-r4.bin` v1 / v2 / v3 — zero checkpoint changes!):
 *
 *   - Processes 4 consecutive 32-weight blocks (= 128 weights) per `v128` vector instruction
 *     across 4 output rows simultaneously -> 512 ternary weights (1,024 bit-plane bits for B=1,
 *     2,048 bit-plane bits for B=3) in flight per inner-loop iteration!
 *   - Exact overflow-free `i8x16.popcnt` Horner plane fusion:
 *       For any byte (8 weights) with 4-bit signed activations (max |x_j| = 15):
 *         d_a = popcnt(w & x_a) - 2 * popcnt(w & x_a & diffSign)   in [-8..+8]
 *         s   = (((d3 * 2 + d2) * 2 + d1) * 2 + d0)                in [-120..+120] subset of i8!
 *       Followed by ONE `i16x8.extadd_pairwise_i8x16_s` -> ONE `i32x4.extadd_pairwise_i16x8_s`
 *       to produce all 4 exact 32-weight block integer dot products in ONE `i32x4`!
 *   - Hardware FMA via WebAssembly Relaxed SIMD (`f32x4.relaxed_madd`) when supported,
 *     with automatic fallback to standard SIMD128 (`f32x4.mul` + `f32x4.add`) or scalar WASM.
 *   - Exact 6-op 4-row SIMD horizontal reduction (`hsum4RowsF32x4`) writing 4 outputs in one `v128.store`.
 */

import { ACT_PLANES_STRIDE, QuantizedActivationPlanes } from './ternaryBitPlaneKernel';

export type WasmSimdTier =
  | 'wasm-simd128-relaxed-1024'
  | 'wasm-simd128-1024'
  | 'wasm-scalar-4x';

// WASM value types
const I32 = 0x7f;
const F32 = 0x7d;
const V128 = 0x7b;
const VOID = 0x40;

function uleb(v: number): number[] {
  const out: number[] = [];
  let n = v >>> 0;
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
}

function sleb(v: number): number[] {
  const out: number[] = [];
  let more = true;
  let n = v | 0;
  while (more) {
    let b = n & 0x7f;
    n >>= 7;
    if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) {
      more = false;
    } else {
      b |= 0x80;
    }
    out.push(b);
  }
  return out;
}

function f32Bytes(v: number): number[] {
  const buf = new ArrayBuffer(4);
  new DataView(buf).setFloat32(0, v, true);
  return Array.from(new Uint8Array(buf));
}

function encodeStr(s: string): number[] {
  const bytes = Array.from(s, (c) => c.charCodeAt(0));
  return [...uleb(bytes.length), ...bytes];
}

function makeSection(id: number, payload: number[]): number[] {
  return [id, ...uleb(payload.length), ...payload];
}

/**
 * Compact, zero-dependency WebAssembly SIMD128 + Relaxed-SIMD bytecode builder.
 */
class SimdFuncBuilder {
  readonly params: number[];
  readonly results: number[];
  private readonly localTypes: number[] = [];
  readonly code: number[] = [];

  constructor(params: number[], results: number[] = []) {
    this.params = params;
    this.results = results;
  }

  local(type: number): number {
    const idx = this.params.length + this.localTypes.length;
    this.localTypes.push(type);
    return idx;
  }

  emit(...bytes: number[]): this {
    for (let i = 0; i < bytes.length; i++) this.code.push(bytes[i]);
    return this;
  }

  // Control flow
  block(type = VOID): this { return this.emit(0x02, type); }
  loop(type = VOID): this { return this.emit(0x03, type); }
  end(): this { return this.emit(0x0b); }
  br(depth: number): this { return this.emit(0x0c, ...uleb(depth)); }
  brIf(depth: number): this { return this.emit(0x0d, ...uleb(depth)); }

  // Locals
  get(idx: number): this { return this.emit(0x20, ...uleb(idx)); }
  set(idx: number): this { return this.emit(0x21, ...uleb(idx)); }
  tee(idx: number): this { return this.emit(0x22, ...uleb(idx)); }

  // Scalar memory
  i32Load(offset = 0, align = 2): this { return this.emit(0x28, align, ...uleb(offset)); }
  f32Load(offset = 0, align = 2): this { return this.emit(0x2a, align, ...uleb(offset)); }
  f32Store(offset = 0, align = 2): this { return this.emit(0x38, align, ...uleb(offset)); }

  // Constants
  i32Const(v: number): this { return this.emit(0x41, ...sleb(v)); }
  f32Const(v: number): this { return this.emit(0x43, ...f32Bytes(v)); }

  // Scalar i32 / f32 arithmetic
  i32GeS(): this { return this.emit(0x4e); }
  i32Popcnt(): this { return this.emit(0x69); }
  i32Add(): this { return this.emit(0x6a); }
  i32Sub(): this { return this.emit(0x6b); }
  i32Mul(): this { return this.emit(0x6c); }
  i32And(): this { return this.emit(0x71); }
  i32Xor(): this { return this.emit(0x73); }
  i32Shl(): this { return this.emit(0x74); }
  f32Add(): this { return this.emit(0x92); }
  f32Mul(): this { return this.emit(0x94); }
  f32ConvertI32S(): this { return this.emit(0xb2); }

  // SIMD128 (0xfd prefix)
  v128Load(offset = 0, align = 2): this { return this.emit(0xfd, 0x00, align, ...uleb(offset)); }
  v128Store(offset = 0, align = 2): this { return this.emit(0xfd, 0x0b, align, ...uleb(offset)); }
  i8x16Shuffle(lanes: readonly number[]): this { return this.emit(0xfd, 0x0d, ...lanes); }
  f32x4Splat(): this { return this.emit(0xfd, 0x13); }
  v128And(): this { return this.emit(0xfd, 0x4e); }
  v128Xor(): this { return this.emit(0xfd, 0x51); }
  i8x16Popcnt(): this { return this.emit(0xfd, 0x62); }
  i8x16Add(): this { return this.emit(0xfd, 0x6e); }
  i8x16Sub(): this { return this.emit(0xfd, 0x71); }
  i16x8ExtaddPairwiseI8x16S(): this { return this.emit(0xfd, 0x7c); }
  i32x4ExtaddPairwiseI16x8S(): this { return this.emit(0xfd, 0x7e); }
  i32x4Shl(): this { return this.emit(0xfd, 0xab, 0x01); }
  i32x4Add(): this { return this.emit(0xfd, 0xae, 0x01); }
  f32x4ExtractLane(lane: number): this { return this.emit(0xfd, 0x1f, lane); }
  f32x4Add(): this { return this.emit(0xfd, 0xe4, 0x01); }
  f32x4Mul(): this { return this.emit(0xfd, 0xe6, 0x01); }
  f32x4ConvertI32x4S(): this { return this.emit(0xfd, 0xfa, 0x01); }

  // Relaxed SIMD hardware FMA (gated by dynamic WebAssembly.validate probe)
  f32x4RelaxedMadd(): this { return this.emit(0xfd, 0x85, 0x02); }

  /**
   * 6-instruction 4-row horizontal f32x4 transpose-reduction:
   * Reduces [v0, v1, v2, v3] -> dst = [hsum(v0), hsum(v1), hsum(v2), hsum(v3)] with zero lane extracts!
   */
  hsum4RowsF32x4(
    v0: number,
    v1: number,
    v2: number,
    v3: number,
    t0: number,
    t1: number,
    dst: number
  ): this {
    const LO_PAIRS = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23];
    const HI_PAIRS = [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31];
    const EVEN_LANES = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];
    const ODD_LANES = [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31];
    this.get(v0).get(v1).i8x16Shuffle(LO_PAIRS)
      .get(v0).get(v1).i8x16Shuffle(HI_PAIRS)
      .f32x4Add().set(t0);
    this.get(v2).get(v3).i8x16Shuffle(LO_PAIRS)
      .get(v2).get(v3).i8x16Shuffle(HI_PAIRS)
      .f32x4Add().set(t1);
    this.get(t0).get(t1).i8x16Shuffle(EVEN_LANES)
      .get(t0).get(t1).i8x16Shuffle(ODD_LANES)
      .f32x4Add().set(dst);
    return this;
  }

  /**
   * Horizontal sum of a single `f32x4` vector -> scalar f32 pushed on stack.
   */
  hsum1RowF32x4(v: number, t: number): this {
    const SWAP_HALVES = [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7];
    const SWAP_ADJ = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11];
    this.get(v).get(v).get(v).i8x16Shuffle(SWAP_HALVES).f32x4Add().tee(t);
    this.get(t).get(t).i8x16Shuffle(SWAP_ADJ).f32x4Add().f32x4ExtractLane(0);
    return this;
  }

  /**
   * Computes `d_a = popcnt(wMag & x_a) - 2 * popcnt(wMag & x_a & diffSign)` in signed `i8x16` (in [-8..+8])
   * across all 128 weight bits simultaneously, pushing the resulting `v128` onto the stack.
   */
  pushSignedPopcntI8x16(wMag: number, xMag: number, diffSign: number, tmpBoth: number, tmpNeg: number): this {
    this.get(wMag).get(xMag).v128And().tee(tmpBoth).i8x16Popcnt();
    this.get(tmpBoth).get(diffSign).v128And().i8x16Popcnt().tee(tmpNeg).get(tmpNeg).i8x16Add();
    this.i8x16Sub();
    return this;
  }

  /**
   * Overflow-free `i8x16` Horner plane fusion across all 4 activation planes (x3, x2, x1, x0):
   *   s = (((d3 * 2 + d2) * 2 + d1) * 2 + d0) in [-120..+120] subset of signed i8!
   * Reduces to exact 4-block `i32x4` dot products ([-480..+480] per 32-weight block) on the stack!
   */
  pushPlaneDot4BlocksI32x4(
    wMag: number,
    diffSign: number,
    x0: number,
    x1: number,
    x2: number,
    x3: number,
    tmpBoth: number,
    tmpNeg: number,
    tmpSum: number
  ): this {
    // d3
    this.pushSignedPopcntI8x16(wMag, x3, diffSign, tmpBoth, tmpNeg).set(tmpSum);
    // s = s + s + d2
    this.get(tmpSum).get(tmpSum).i8x16Add();
    this.pushSignedPopcntI8x16(wMag, x2, diffSign, tmpBoth, tmpNeg);
    this.i8x16Add().set(tmpSum);
    // s = s + s + d1
    this.get(tmpSum).get(tmpSum).i8x16Add();
    this.pushSignedPopcntI8x16(wMag, x1, diffSign, tmpBoth, tmpNeg);
    this.i8x16Add().set(tmpSum);
    // s = s + s + d0
    this.get(tmpSum).get(tmpSum).i8x16Add();
    this.pushSignedPopcntI8x16(wMag, x0, diffSign, tmpBoth, tmpNeg);
    this.i8x16Add();
    // Exact 2-op reduction: 16 x i8 -> 8 x i16 -> 4 x i32!
    this.i16x8ExtaddPairwiseI8x16S().i32x4ExtaddPairwiseI16x8S();
    return this;
  }

  encodeBody(): number[] {
    // Group consecutive locals by type for compact WASM encoding
    const groups: Array<{ count: number; type: number }> = [];
    for (const t of this.localTypes) {
      if (groups.length > 0 && groups[groups.length - 1].type === t) {
        groups[groups.length - 1].count++;
      } else {
        groups.push({ count: 1, type: t });
      }
    }
    const body: number[] = [...uleb(groups.length)];
    for (const g of groups) {
      body.push(...uleb(g.count), g.type);
    }
    body.push(...this.code, 0x0b); // function END
    return [...uleb(body.length), ...body];
  }
}

let cachedTier: WasmSimdTier | null = null;

/**
 * Probes WebAssembly SIMD128 (`i8x16.popcnt` + `extadd_pairwise`) and Relaxed SIMD (`f32x4.relaxed_madd`).
 */
export function probeWasmSimdTier(): WasmSimdTier {
  if (cachedTier !== null) return cachedTier;
  if (typeof WebAssembly === 'undefined' || typeof WebAssembly.validate !== 'function') {
    cachedTier = 'wasm-scalar-4x';
    return cachedTier;
  }

  const buildProbe = (includeRelaxed: boolean): Uint8Array => {
    const f = new SimdFuncBuilder([V128, V128], [V128]);
    f.get(0).get(1).v128And().i8x16Popcnt()
      .i16x8ExtaddPairwiseI8x16S()
      .i32x4ExtaddPairwiseI16x8S()
      .f32x4ConvertI32x4S();
    if (includeRelaxed) {
      f.get(0).get(1).f32x4RelaxedMadd();
    }
    const typeSec = makeSection(1, [1, 0x60, 2, V128, V128, 1, V128]);
    const funcSec = makeSection(3, [1, 0]);
    const codeSec = makeSection(10, [1, ...f.encodeBody()]);
    return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...typeSec, ...funcSec, ...codeSec]);
  };

  try {
    if (WebAssembly.validate(buildProbe(true).buffer as ArrayBuffer)) {
      cachedTier = 'wasm-simd128-relaxed-1024';
      return cachedTier;
    }
  } catch {
    // Fall through to standard SIMD128 probe
  }

  try {
    if (WebAssembly.validate(buildProbe(false).buffer as ArrayBuffer)) {
      cachedTier = 'wasm-simd128-1024';
      return cachedTier;
    }
  } catch {
    // Fall through to scalar WASM
  }

  cachedTier = 'wasm-scalar-4x';
  return cachedTier;
}

// Shuffle masks for deinterleaving 4 blocks of packed ternary bit-planes into 128-bit SoA vectors
const DEINTERLEAVE_EVEN_U32 = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];
const DEINTERLEAVE_ODD_U32 = [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31];
// 4x4 u32 transpose shuffles for 3-plane [sign, m0, m1, m2] x 4 blocks
const ZIP_LO_U32 = [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23];
const ZIP_HI_U32 = [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31];
const ZIP_LO_U64 = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23];
const ZIP_HI_U64 = [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31];

/**
 * Pack activation bit-planes into 4-block `v128` SoA groups in WASM scratch memory:
 * Each group of 4 blocks (128 elements) = 20 u32s (80 bytes):
 *   [xSign_b0..b3, xMag0_b0..b3, xMag1_b0..b3, xMag2_b0..b3, xMag3_b0..b3]
 */
export function packActivationsToSoaV128(
  act: QuantizedActivationPlanes,
  dstU32: Uint32Array
): number {
  const numGroups = act.blocks >> 2;
  const src = act.planes;
  for (let g = 0; g < numGroups; g++) {
    const s0 = g * 4 * ACT_PLANES_STRIDE;
    const s1 = s0 + ACT_PLANES_STRIDE;
    const s2 = s1 + ACT_PLANES_STRIDE;
    const s3 = s2 + ACT_PLANES_STRIDE;
    const d = g * 20;
    // xSign[0..3]
    dstU32[d] = src[s0];
    dstU32[d + 1] = src[s1];
    dstU32[d + 2] = src[s2];
    dstU32[d + 3] = src[s3];
    // xMag0[0..3]
    dstU32[d + 4] = src[s0 + 1];
    dstU32[d + 5] = src[s1 + 1];
    dstU32[d + 6] = src[s2 + 1];
    dstU32[d + 7] = src[s3 + 1];
    // xMag1[0..3]
    dstU32[d + 8] = src[s0 + 2];
    dstU32[d + 9] = src[s1 + 2];
    dstU32[d + 10] = src[s2 + 2];
    dstU32[d + 11] = src[s3 + 2];
    // xMag2[0..3]
    dstU32[d + 12] = src[s0 + 3];
    dstU32[d + 13] = src[s1 + 3];
    dstU32[d + 14] = src[s2 + 3];
    dstU32[d + 15] = src[s3 + 3];
    // xMag3[0..3]
    dstU32[d + 16] = src[s0 + 4];
    dstU32[d + 17] = src[s1 + 4];
    dstU32[d + 18] = src[s2 + 4];
    dstU32[d + 19] = src[s3 + 4];
  }
  return numGroups;
}

/**
 * Builds the 4-row x 4-block (1024-bit B=1 / 2048-bit B=3) SIMD128 MatVec kernel.
 * Params (0..7):
 *   0: wBitsPtr, 1: wScalePtr, 2: xSoaPtr, 3: xPlanesPtr, 4: xScalePtr, 5: outPtr, 6: rows, 7: blocksPerRow
 */
function buildSimdMatvec4x4(numPlanes: 1 | 3, useRelaxed: boolean): SimdFuncBuilder {
  const f = new SimdFuncBuilder([I32, I32, I32, I32, I32, I32, I32, I32]);
  const blockBytes = (1 + numPlanes) * 4;
  const groupWBytes = blockBytes * 4; // 32 bytes for B=1, 64 bytes for B=3

  // Scalar loop indices & pointers
  const r = f.local(I32);
  const b = f.local(I32);
  const blocksVec = f.local(I32); // blocksPerRow & ~3
  const rowsVec = f.local(I32);   // rows & ~3
  const rowWStride = f.local(I32);
  const rowSStride = f.local(I32);
  const wPtr0 = f.local(I32);
  const sPtr0 = f.local(I32);
  const xSoa = f.local(I32);
  const xRaw = f.local(I32);
  const xSc = f.local(I32);
  const curW = f.local(I32);
  const curS = f.local(I32);

  // Scalar tail temps
  const sXSign = f.local(I32);
  const sX0 = f.local(I32);
  const sX1 = f.local(I32);
  const sX2 = f.local(I32);
  const sX3 = f.local(I32);
  const sDiff = f.local(I32);
  const sWMag = f.local(I32);
  const sBoth = f.local(I32);
  const sDot = f.local(I32);
  const sAcc0 = f.local(F32);
  const sAcc1 = f.local(F32);
  const sAcc2 = f.local(F32);
  const sAcc3 = f.local(F32);
  const sXScale = f.local(F32);

  // SIMD128 vector registers
  const acc0 = f.local(V128);
  const acc1 = f.local(V128);
  const acc2 = f.local(V128);
  const acc3 = f.local(V128);
  const zeroV = f.local(V128);
  const vxSign = f.local(V128);
  const vx0 = f.local(V128);
  const vx1 = f.local(V128);
  const vx2 = f.local(V128);
  const vx3 = f.local(V128);
  const vxScale = f.local(V128);

  const wv0 = f.local(V128);
  const wv1 = f.local(V128);
  const wv2 = f.local(V128);
  const wv3 = f.local(V128);
  const vDiff = f.local(V128);
  const vWMag0 = f.local(V128);
  const vWMag1 = f.local(V128);
  const vWMag2 = f.local(V128);
  const vDot = f.local(V128);
  const vTmpBoth = f.local(V128);
  const vTmpNeg = f.local(V128);
  const vTmpSum = f.local(V128);

  const emitSimdRow4Blocks = (rowOff: number, accReg: number) => {
    // Compute row wPtr and scalePtr
    if (rowOff === 0) {
      f.get(wPtr0).set(curW);
      f.get(sPtr0).set(curS);
    } else if (rowOff === 1) {
      f.get(wPtr0).get(rowWStride).i32Add().set(curW);
      f.get(sPtr0).get(rowSStride).i32Add().set(curS);
    } else {
      f.get(wPtr0).get(rowWStride).i32Const(rowOff).i32Mul().i32Add().set(curW);
      f.get(sPtr0).get(rowSStride).i32Const(rowOff).i32Mul().i32Add().set(curS);
    }

    if (numPlanes === 1) {
      // Load 4 blocks (32 bytes = 2 x v128) and deinterleave into [wSign4, wMag0_4]
      f.get(curW).v128Load(0).set(wv0);
      f.get(curW).v128Load(16).set(wv1);
      f.get(wv0).get(wv1).i8x16Shuffle(DEINTERLEAVE_EVEN_U32).get(vxSign).v128Xor().set(vDiff);
      f.get(wv0).get(wv1).i8x16Shuffle(DEINTERLEAVE_ODD_U32).set(vWMag0);

      // Exact 4-block x 4-act-plane integer dot product via i8x16.popcnt + Horner fusion!
      f.pushPlaneDot4BlocksI32x4(vWMag0, vDiff, vx0, vx1, vx2, vx3, vTmpBoth, vTmpNeg, vTmpSum);
      f.f32x4ConvertI32x4S();
    } else {
      // Load 4 blocks of 3-plane weights (64 bytes = 4 x v128) and 4x4 u32 transpose!
      f.get(curW).v128Load(0).set(wv0);
      f.get(curW).v128Load(16).set(wv1);
      f.get(curW).v128Load(32).set(wv2);
      f.get(curW).v128Load(48).set(wv3);

      // Pass 1: interleave pairs
      f.get(wv0).get(wv1).i8x16Shuffle(ZIP_LO_U32).set(vTmpBoth); // [s0, s1, m0_0, m0_1]
      f.get(wv0).get(wv1).i8x16Shuffle(ZIP_HI_U32).set(vTmpNeg);  // [m1_0, m1_1, m2_0, m2_1]
      f.get(wv2).get(wv3).i8x16Shuffle(ZIP_LO_U32).set(vTmpSum);  // [s2, s3, m0_2, m0_3]
      f.get(wv2).get(wv3).i8x16Shuffle(ZIP_HI_U32).set(wv0);      // [m1_2, m1_3, m2_2, m2_3]

      // Pass 2: complete 4x4 transpose into [wSign4, wMag0_4, wMag1_4, wMag2_4]
      f.get(vTmpBoth).get(vTmpSum).i8x16Shuffle(ZIP_LO_U64).get(vxSign).v128Xor().set(vDiff);
      f.get(vTmpBoth).get(vTmpSum).i8x16Shuffle(ZIP_HI_U64).set(vWMag0);
      f.get(vTmpNeg).get(wv0).i8x16Shuffle(ZIP_LO_U64).set(vWMag1);
      f.get(vTmpNeg).get(wv0).i8x16Shuffle(ZIP_HI_U64).set(vWMag2);

      // Accumulate plane 0 + (plane 1 << 1) + (plane 2 << 2) in exact i32x4!
      f.pushPlaneDot4BlocksI32x4(vWMag0, vDiff, vx0, vx1, vx2, vx3, vTmpBoth, vTmpNeg, vTmpSum).set(vDot);

      f.pushPlaneDot4BlocksI32x4(vWMag1, vDiff, vx0, vx1, vx2, vx3, vTmpBoth, vTmpNeg, vTmpSum);
      f.i32Const(1).i32x4Shl().get(vDot).i32x4Add().set(vDot);

      f.pushPlaneDot4BlocksI32x4(vWMag2, vDiff, vx0, vx1, vx2, vx3, vTmpBoth, vTmpNeg, vTmpSum);
      f.i32Const(2).i32x4Shl().get(vDot).i32x4Add();
      f.f32x4ConvertI32x4S();
    }

    // FMA: accReg += f32x4(dot4) * (wScale4 * xScale4)
    f.get(curS).v128Load(0).get(vxScale).f32x4Mul();
    if (useRelaxed) {
      f.get(accReg).f32x4RelaxedMadd().set(accReg);
    } else {
      f.f32x4Mul().get(accReg).f32x4Add().set(accReg);
    }
  };

  const emitScalarTailOneRow = (rowOff: number, accF32: number) => {
    if (rowOff === 0) {
      f.get(wPtr0).set(curW);
      f.get(sPtr0).set(curS);
    } else if (rowOff === 1) {
      f.get(wPtr0).get(rowWStride).i32Add().set(curW);
      f.get(sPtr0).get(rowSStride).i32Add().set(curS);
    } else {
      f.get(wPtr0).get(rowWStride).i32Const(rowOff).i32Mul().i32Add().set(curW);
      f.get(sPtr0).get(rowSStride).i32Const(rowOff).i32Mul().i32Add().set(curS);
    }
    f.get(curW).i32Load(0).get(sXSign).i32Xor().set(sDiff);
    f.i32Const(0).set(sDot);
    for (let p = 0; p < numPlanes; p++) {
      f.get(curW).i32Load((1 + p) * 4).set(sWMag);
      const xRegs = [sX0, sX1, sX2, sX3];
      for (let a = 0; a < 4; a++) {
        const sh = p + a;
        f.get(sWMag).get(xRegs[a]).i32And().tee(sBoth).i32Popcnt();
        f.get(sBoth).get(sDiff).i32And().i32Popcnt().i32Const(1).i32Shl().i32Sub();
        if (sh > 0) f.i32Const(sh).i32Shl();
        f.get(sDot).i32Add().set(sDot);
      }
    }
    f.get(accF32).get(sDot).f32ConvertI32S().get(curS).f32Load(0).get(sXScale).f32Mul().f32Mul().f32Add().set(accF32);
  };

  // Setup constants
  f.f32Const(0).f32x4Splat().set(zeroV);
  f.get(7).i32Const(blockBytes).i32Mul().set(rowWStride);
  f.get(7).i32Const(2).i32Shl().set(rowSStride);
  f.get(7).i32Const(-4).i32And().set(blocksVec);
  f.get(6).i32Const(-4).i32And().set(rowsVec);
  f.i32Const(0).set(r);

  // ==================== MAIN 4-ROW x 4-BLOCK SIMD128 LOOP ====================
  f.block().loop();
  f.get(r).get(rowsVec).i32GeS().brIf(1);

  f.get(zeroV).tee(acc0).tee(acc1).tee(acc2).set(acc3);
  f.get(0).get(r).get(rowWStride).i32Mul().i32Add().set(wPtr0);
  f.get(1).get(r).get(rowSStride).i32Mul().i32Add().set(sPtr0);
  f.get(2).set(xSoa);
  f.get(4).set(xSc);
  f.i32Const(0).set(b);

  // Inner 4-block SIMD loop (128 weights x 4 rows = 512 weights per iteration!)
  f.block().loop();
  f.get(b).get(blocksVec).i32GeS().brIf(1);

  f.get(xSoa).v128Load(0).set(vxSign);
  f.get(xSoa).v128Load(16).set(vx0);
  f.get(xSoa).v128Load(32).set(vx1);
  f.get(xSoa).v128Load(48).set(vx2);
  f.get(xSoa).v128Load(64).set(vx3);
  f.get(xSc).v128Load(0).set(vxScale);

  emitSimdRow4Blocks(0, acc0);
  emitSimdRow4Blocks(1, acc1);
  emitSimdRow4Blocks(2, acc2);
  emitSimdRow4Blocks(3, acc3);

  f.get(wPtr0).i32Const(groupWBytes).i32Add().set(wPtr0);
  f.get(sPtr0).i32Const(16).i32Add().set(sPtr0);
  f.get(xSoa).i32Const(80).i32Add().set(xSoa);
  f.get(xSc).i32Const(16).i32Add().set(xSc);
  f.get(b).i32Const(4).i32Add().set(b);
  f.br(0).end().end();

  // Horizontal 4-row SIMD transpose reduction -> [hsum0, hsum1, hsum2, hsum3]
  f.hsum4RowsF32x4(acc0, acc1, acc2, acc3, vTmpBoth, vTmpNeg, vDot);

  // Tail blocks (blocksPerRow % 4 != 0)
  f.block();
  f.get(b).get(7).i32GeS().brIf(0);

  f.get(vDot).f32x4ExtractLane(0).set(sAcc0);
  f.get(vDot).f32x4ExtractLane(1).set(sAcc1);
  f.get(vDot).f32x4ExtractLane(2).set(sAcc2);
  f.get(vDot).f32x4ExtractLane(3).set(sAcc3);
  f.get(3).get(b).i32Const(20).i32Mul().i32Add().set(xRaw);

  f.block().loop();
  f.get(b).get(7).i32GeS().brIf(1);
  f.get(xRaw).i32Load(0).set(sXSign);
  f.get(xRaw).i32Load(4).set(sX0);
  f.get(xRaw).i32Load(8).set(sX1);
  f.get(xRaw).i32Load(12).set(sX2);
  f.get(xRaw).i32Load(16).set(sX3);
  f.get(xSc).f32Load(0).set(sXScale);
  emitScalarTailOneRow(0, sAcc0);
  emitScalarTailOneRow(1, sAcc1);
  emitScalarTailOneRow(2, sAcc2);
  emitScalarTailOneRow(3, sAcc3);
  f.get(wPtr0).i32Const(blockBytes).i32Add().set(wPtr0);
  f.get(sPtr0).i32Const(4).i32Add().set(sPtr0);
  f.get(xRaw).i32Const(20).i32Add().set(xRaw);
  f.get(xSc).i32Const(4).i32Add().set(xSc);
  f.get(b).i32Const(1).i32Add().set(b);
  f.br(0).end().end();

  // Store 4 scalar tail results
  f.get(5).get(r).i32Const(2).i32Shl().i32Add().tee(curW).get(sAcc0).f32Store(0);
  f.get(curW).get(sAcc1).f32Store(4);
  f.get(curW).get(sAcc2).f32Store(8);
  f.get(curW).get(sAcc3).f32Store(12);
  // Skip SIMD store by advancing r and continuing
  f.get(r).i32Const(4).i32Add().set(r);
  f.br(1);
  f.end();

  // Fast-path single v128.store when blocksPerRow % 4 == 0!
  f.get(5).get(r).i32Const(2).i32Shl().i32Add().get(vDot).v128Store(0);
  f.get(r).i32Const(4).i32Add().set(r);
  f.br(0).end().end();

  // ==================== REMAINDER ROWS (rows % 4 != 0) ====================
  f.block().loop();
  f.get(r).get(6).i32GeS().brIf(1);

  f.get(zeroV).set(acc0);
  f.get(0).get(r).get(rowWStride).i32Mul().i32Add().set(wPtr0);
  f.get(1).get(r).get(rowSStride).i32Mul().i32Add().set(sPtr0);
  f.get(2).set(xSoa);
  f.get(4).set(xSc);
  f.i32Const(0).set(b);

  f.block().loop();
  f.get(b).get(blocksVec).i32GeS().brIf(1);
  f.get(xSoa).v128Load(0).set(vxSign);
  f.get(xSoa).v128Load(16).set(vx0);
  f.get(xSoa).v128Load(32).set(vx1);
  f.get(xSoa).v128Load(48).set(vx2);
  f.get(xSoa).v128Load(64).set(vx3);
  f.get(xSc).v128Load(0).set(vxScale);
  emitSimdRow4Blocks(0, acc0);
  f.get(wPtr0).i32Const(groupWBytes).i32Add().set(wPtr0);
  f.get(sPtr0).i32Const(16).i32Add().set(sPtr0);
  f.get(xSoa).i32Const(80).i32Add().set(xSoa);
  f.get(xSc).i32Const(16).i32Add().set(xSc);
  f.get(b).i32Const(4).i32Add().set(b);
  f.br(0).end().end();

  f.hsum1RowF32x4(acc0, vTmpBoth).set(sAcc0);
  f.get(3).get(b).i32Const(20).i32Mul().i32Add().set(xRaw);
  f.block().loop();
  f.get(b).get(7).i32GeS().brIf(1);
  f.get(xRaw).i32Load(0).set(sXSign);
  f.get(xRaw).i32Load(4).set(sX0);
  f.get(xRaw).i32Load(8).set(sX1);
  f.get(xRaw).i32Load(12).set(sX2);
  f.get(xRaw).i32Load(16).set(sX3);
  f.get(xSc).f32Load(0).set(sXScale);
  emitScalarTailOneRow(0, sAcc0);
  f.get(wPtr0).i32Const(blockBytes).i32Add().set(wPtr0);
  f.get(sPtr0).i32Const(4).i32Add().set(sPtr0);
  f.get(xRaw).i32Const(20).i32Add().set(xRaw);
  f.get(xSc).i32Const(4).i32Add().set(xSc);
  f.get(b).i32Const(1).i32Add().set(b);
  f.br(0).end().end();

  f.get(5).get(r).i32Const(2).i32Shl().i32Add().get(sAcc0).f32Store(0);
  f.get(r).i32Const(1).i32Add().set(r);
  f.br(0).end().end();

  return f;
}

/**
 * SIMD128 Coarse MSB-only Admission Pass (3-plane LM Head shortlist — 4 blocks at a time!).
 * Params (0..7): wBitsPtr, wScalePtr, xSoaPtr, xPlanesPtr, xScalePtr, outPtr, rows, blocksPerRow
 */
function buildSimdCoarseMsbP3(useRelaxed: boolean): SimdFuncBuilder {
  const f = new SimdFuncBuilder([I32, I32, I32, I32, I32, I32, I32, I32]);
  const r = f.local(I32);
  const b = f.local(I32);
  const blocksVec = f.local(I32);
  const wPtr = f.local(I32);
  const sPtr = f.local(I32);
  const xSoa = f.local(I32);
  const xRaw = f.local(I32);
  const xSc = f.local(I32);
  const sDiff = f.local(I32);
  const sWM2 = f.local(I32);
  const sBoth = f.local(I32);
  const sDot = f.local(I32);
  const sXM2 = f.local(I32);
  const sXM3 = f.local(I32);
  const sAcc = f.local(F32);

  const zeroV = f.local(V128);
  const acc = f.local(V128);
  const wv0 = f.local(V128);
  const wv1 = f.local(V128);
  const wv2 = f.local(V128);
  const wv3 = f.local(V128);
  const t0 = f.local(V128);
  const t1 = f.local(V128);
  const t2 = f.local(V128);
  const vDiff = f.local(V128);
  const vWM1 = f.local(V128);
  const vWM2 = f.local(V128);
  const vxM2 = f.local(V128);
  const vxM3 = f.local(V128);
  const vDot = f.local(V128);

  f.f32Const(0).f32x4Splat().set(zeroV);
  f.get(7).i32Const(-4).i32And().set(blocksVec);
  f.i32Const(0).set(r);
  f.get(0).set(wPtr);
  f.get(1).set(sPtr);

  f.block().loop();
  f.get(r).get(6).i32GeS().brIf(1);

  f.get(zeroV).set(acc);
  f.get(2).set(xSoa);
  f.get(4).set(xSc);
  f.i32Const(0).set(b);

  f.block().loop();
  f.get(b).get(blocksVec).i32GeS().brIf(1);
  f.get(wPtr).v128Load(0).set(wv0);
  f.get(wPtr).v128Load(16).set(wv1);
  f.get(wPtr).v128Load(32).set(wv2);
  f.get(wPtr).v128Load(48).set(wv3);

  f.get(wv0).get(wv1).i8x16Shuffle(ZIP_LO_U32).set(t0);
  f.get(wv0).get(wv1).i8x16Shuffle(ZIP_HI_U32).set(t1);
  f.get(wv2).get(wv3).i8x16Shuffle(ZIP_LO_U32).set(t2);
  f.get(wv2).get(wv3).i8x16Shuffle(ZIP_HI_U32).set(wv0);

  f.get(t0).get(t2).i8x16Shuffle(ZIP_LO_U64).get(xSoa).v128Load(0).v128Xor().set(vDiff);
  f.get(t1).get(wv0).i8x16Shuffle(ZIP_LO_U64).set(vWM1);
  f.get(t1).get(wv0).i8x16Shuffle(ZIP_HI_U64).set(vWM2);
  f.get(xSoa).v128Load(48).set(vxM2);
  f.get(xSoa).v128Load(64).set(vxM3);

  // Coarse 3-term MSB sum in i8x16 (max |val| = 8*(4+2+2) = 64 <= 127 — zero overflow!):
  // d = 4*pop(wM2 & xM3) + 2*pop(wM2 & xM2) + 2*pop(wM1 & xM3)
  f.pushSignedPopcntI8x16(vWM2, vxM3, vDiff, t0, t1).tee(t2).get(t2).i8x16Add(); // 2 * d(m2,x3)
  f.pushSignedPopcntI8x16(vWM2, vxM2, vDiff, t0, t1).i8x16Add();
  f.pushSignedPopcntI8x16(vWM1, vxM3, vDiff, t0, t1).i8x16Add().tee(t2);
  f.get(t2).i8x16Add(); // * 2 -> exact 4*d(m2,x3) + 2*d(m2,x2) + 2*d(m1,x3)!
  f.i16x8ExtaddPairwiseI8x16S().i32x4ExtaddPairwiseI16x8S().f32x4ConvertI32x4S();
  f.get(sPtr).v128Load(0).get(xSc).v128Load(0).f32x4Mul();
  if (useRelaxed) {
    f.get(acc).f32x4RelaxedMadd().set(acc);
  } else {
    f.f32x4Mul().get(acc).f32x4Add().set(acc);
  }

  f.get(wPtr).i32Const(64).i32Add().set(wPtr);
  f.get(sPtr).i32Const(16).i32Add().set(sPtr);
  f.get(xSoa).i32Const(80).i32Add().set(xSoa);
  f.get(xSc).i32Const(16).i32Add().set(xSc);
  f.get(b).i32Const(4).i32Add().set(b);
  f.br(0).end().end();

  f.hsum1RowF32x4(acc, vDot).set(sAcc);
  f.get(3).get(b).i32Const(20).i32Mul().i32Add().set(xRaw);
  f.block().loop();
  f.get(b).get(7).i32GeS().brIf(1);
  f.get(wPtr).i32Load(0).get(xRaw).i32Load(0).i32Xor().set(sDiff);
  f.get(wPtr).i32Load(12).set(sWM2);
  f.get(xRaw).i32Load(16).set(sXM3);
  f.get(xRaw).i32Load(12).set(sXM2);
  f.get(sWM2).get(sXM3).i32And().tee(sBoth).i32Popcnt();
  f.get(sBoth).get(sDiff).i32And().i32Popcnt().i32Const(1).i32Shl().i32Sub().i32Const(2).i32Shl().set(sDot);
  f.get(sWM2).get(sXM2).i32And().tee(sBoth).i32Popcnt();
  f.get(sBoth).get(sDiff).i32And().i32Popcnt().i32Const(1).i32Shl().i32Sub().i32Const(1).i32Shl().get(sDot).i32Add().set(sDot);
  f.get(wPtr).i32Load(8).get(sXM3).i32And().tee(sBoth).i32Popcnt();
  f.get(sBoth).get(sDiff).i32And().i32Popcnt().i32Const(1).i32Shl().i32Sub().i32Const(1).i32Shl().get(sDot).i32Add().set(sDot);
  f.get(sAcc).get(sDot).f32ConvertI32S().get(sPtr).f32Load(0).get(xSc).f32Load(0).f32Mul().f32Mul().f32Add().set(sAcc);
  f.get(wPtr).i32Const(16).i32Add().set(wPtr);
  f.get(sPtr).i32Const(4).i32Add().set(sPtr);
  f.get(xRaw).i32Const(20).i32Add().set(xRaw);
  f.get(xSc).i32Const(4).i32Add().set(xSc);
  f.get(b).i32Const(1).i32Add().set(b);
  f.br(0).end().end();

  f.get(5).get(r).i32Const(2).i32Shl().i32Add().get(sAcc).f32Store(0);
  f.get(r).i32Const(1).i32Add().set(r);
  f.br(0).end().end();

  return f;
}

/**
 * SIMD128 Exact 3-Plane Refinement ONLY on CSR-admitted candidate rows `rowIdxPtr[0..count-1]`.
 * Params (0..8): wBitsPtr, wScalePtr, xSoaPtr, xPlanesPtr, xScalePtr, rowIdxPtr, outPtr, count, blocksPerRow
 */
function buildSimdSubsetP3(useRelaxed: boolean): SimdFuncBuilder {
  const f = new SimdFuncBuilder([I32, I32, I32, I32, I32, I32, I32, I32, I32]);
  const i = f.local(I32);
  const row = f.local(I32);
  const b = f.local(I32);
  const blocksVec = f.local(I32);
  const rowWStride = f.local(I32);
  const rowSStride = f.local(I32);
  const wPtr = f.local(I32);
  const sPtr = f.local(I32);
  const xSoa = f.local(I32);
  const xRaw = f.local(I32);
  const xSc = f.local(I32);
  const sDiff = f.local(I32);
  const sWMag = f.local(I32);
  const sBoth = f.local(I32);
  const sDot = f.local(I32);
  const sAcc = f.local(F32);

  const zeroV = f.local(V128);
  const acc = f.local(V128);
  const vxSign = f.local(V128);
  const vx0 = f.local(V128);
  const vx1 = f.local(V128);
  const vx2 = f.local(V128);
  const vx3 = f.local(V128);
  const wv0 = f.local(V128);
  const wv1 = f.local(V128);
  const wv2 = f.local(V128);
  const wv3 = f.local(V128);
  const vDiff = f.local(V128);
  const vWM0 = f.local(V128);
  const vWM1 = f.local(V128);
  const vWM2 = f.local(V128);
  const vDot = f.local(V128);
  const t0 = f.local(V128);
  const t1 = f.local(V128);
  const t2 = f.local(V128);

  f.f32Const(0).f32x4Splat().set(zeroV);
  f.get(8).i32Const(16).i32Mul().set(rowWStride);
  f.get(8).i32Const(2).i32Shl().set(rowSStride);
  f.get(8).i32Const(-4).i32And().set(blocksVec);
  f.i32Const(0).set(i);

  f.block().loop();
  f.get(i).get(7).i32GeS().brIf(1);

  f.get(5).get(i).i32Const(2).i32Shl().i32Add().i32Load(0).set(row);
  f.get(zeroV).set(acc);
  f.get(0).get(row).get(rowWStride).i32Mul().i32Add().set(wPtr);
  f.get(1).get(row).get(rowSStride).i32Mul().i32Add().set(sPtr);
  f.get(2).set(xSoa);
  f.get(4).set(xSc);
  f.i32Const(0).set(b);

  f.block().loop();
  f.get(b).get(blocksVec).i32GeS().brIf(1);

  f.get(xSoa).v128Load(0).set(vxSign);
  f.get(xSoa).v128Load(16).set(vx0);
  f.get(xSoa).v128Load(32).set(vx1);
  f.get(xSoa).v128Load(48).set(vx2);
  f.get(xSoa).v128Load(64).set(vx3);

  f.get(wPtr).v128Load(0).set(wv0);
  f.get(wPtr).v128Load(16).set(wv1);
  f.get(wPtr).v128Load(32).set(wv2);
  f.get(wPtr).v128Load(48).set(wv3);

  f.get(wv0).get(wv1).i8x16Shuffle(ZIP_LO_U32).set(t0);
  f.get(wv0).get(wv1).i8x16Shuffle(ZIP_HI_U32).set(t1);
  f.get(wv2).get(wv3).i8x16Shuffle(ZIP_LO_U32).set(t2);
  f.get(wv2).get(wv3).i8x16Shuffle(ZIP_HI_U32).set(wv0);

  f.get(t0).get(t2).i8x16Shuffle(ZIP_LO_U64).get(vxSign).v128Xor().set(vDiff);
  f.get(t0).get(t2).i8x16Shuffle(ZIP_HI_U64).set(vWM0);
  f.get(t1).get(wv0).i8x16Shuffle(ZIP_LO_U64).set(vWM1);
  f.get(t1).get(wv0).i8x16Shuffle(ZIP_HI_U64).set(vWM2);

  f.pushPlaneDot4BlocksI32x4(vWM0, vDiff, vx0, vx1, vx2, vx3, t0, t1, t2).set(vDot);
  f.pushPlaneDot4BlocksI32x4(vWM1, vDiff, vx0, vx1, vx2, vx3, t0, t1, t2).i32Const(1).i32x4Shl().get(vDot).i32x4Add().set(vDot);
  f.pushPlaneDot4BlocksI32x4(vWM2, vDiff, vx0, vx1, vx2, vx3, t0, t1, t2).i32Const(2).i32x4Shl().get(vDot).i32x4Add();
  f.f32x4ConvertI32x4S();
  f.get(sPtr).v128Load(0).get(xSc).v128Load(0).f32x4Mul();
  if (useRelaxed) {
    f.get(acc).f32x4RelaxedMadd().set(acc);
  } else {
    f.f32x4Mul().get(acc).f32x4Add().set(acc);
  }

  f.get(wPtr).i32Const(64).i32Add().set(wPtr);
  f.get(sPtr).i32Const(16).i32Add().set(sPtr);
  f.get(xSoa).i32Const(80).i32Add().set(xSoa);
  f.get(xSc).i32Const(16).i32Add().set(xSc);
  f.get(b).i32Const(4).i32Add().set(b);
  f.br(0).end().end();

  f.hsum1RowF32x4(acc, t0).set(sAcc);
  f.get(3).get(b).i32Const(20).i32Mul().i32Add().set(xRaw);
  f.block().loop();
  f.get(b).get(8).i32GeS().brIf(1);
  f.get(wPtr).i32Load(0).get(xRaw).i32Load(0).i32Xor().set(sDiff);
  f.i32Const(0).set(sDot);
  for (let p = 0; p < 3; p++) {
    f.get(wPtr).i32Load((1 + p) * 4).set(sWMag);
    for (let a = 0; a < 4; a++) {
      const sh = p + a;
      f.get(sWMag).get(xRaw).i32Load((1 + a) * 4).i32And().tee(sBoth).i32Popcnt();
      f.get(sBoth).get(sDiff).i32And().i32Popcnt().i32Const(1).i32Shl().i32Sub();
      if (sh > 0) f.i32Const(sh).i32Shl();
      f.get(sDot).i32Add().set(sDot);
    }
  }
  f.get(sAcc).get(sDot).f32ConvertI32S().get(sPtr).f32Load(0).get(xSc).f32Load(0).f32Mul().f32Mul().f32Add().set(sAcc);
  f.get(wPtr).i32Const(16).i32Add().set(wPtr);
  f.get(sPtr).i32Const(4).i32Add().set(sPtr);
  f.get(xRaw).i32Const(20).i32Add().set(xRaw);
  f.get(xSc).i32Const(4).i32Add().set(xSc);
  f.get(b).i32Const(1).i32Add().set(b);
  f.br(0).end().end();

  f.get(6).get(i).i32Const(2).i32Shl().i32Add().get(sAcc).f32Store(0);
  f.get(i).i32Const(1).i32Add().set(i);
  f.br(0).end().end();

  return f;
}

export function buildSimd128TernaryWasmBytes(useRelaxedFma: boolean): Uint8Array {
  const fP3 = buildSimdMatvec4x4(3, useRelaxedFma);
  const fP1 = buildSimdMatvec4x4(1, useRelaxedFma);
  const fCoarse = buildSimdCoarseMsbP3(useRelaxedFma);
  const fSubset = buildSimdSubsetP3(useRelaxedFma);

  // Type 0: 8 i32 -> void, Type 1: 9 i32 -> void
  const typeSection = makeSection(1, [
    2,
    0x60, 8, I32, I32, I32, I32, I32, I32, I32, I32, 0,
    0x60, 9, I32, I32, I32, I32, I32, I32, I32, I32, I32, 0,
  ]);

  const importSection = makeSection(2, [
    1,
    ...encodeStr('env'),
    ...encodeStr('memory'),
    0x02,
    0x00,
    ...uleb(16),
  ]);

  const funcSection = makeSection(3, [4, 0, 0, 0, 1]);

  const exportSection = makeSection(7, [
    4,
    ...encodeStr('matvec_p3_simd'), 0x00, 0,
    ...encodeStr('matvec_p1_simd'), 0x00, 1,
    ...encodeStr('coarse_msb_p3_simd'), 0x00, 2,
    ...encodeStr('matvec_subset_p3_simd'), 0x00, 3,
  ]);

  const codeSection = makeSection(10, [
    4,
    ...fP3.encodeBody(),
    ...fP1.encodeBody(),
    ...fCoarse.encodeBody(),
    ...fSubset.encodeBody(),
  ]);

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d,
    0x01, 0x00, 0x00, 0x00,
    ...typeSection,
    ...importSection,
    ...funcSection,
    ...exportSection,
    ...codeSection,
  ]);
}
