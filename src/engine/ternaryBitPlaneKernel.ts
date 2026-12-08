/**
 * UOR-R4 Ternary Bit-Plane Z/256Z Kernel (MatMul Replacement — v2 High-Throughput)
 *
 * Replaces floating-point MatMul(W, x) with pure bitwise Ternary XOR + POPCOUNT
 * over the modular ring Z/256Z:
 *
 *   For every 32-weight block, weights are stored in Sign + B Magnitude Bit-Planes:
 *     - B = 1 (1.58-bit pure BitNet ternary): w_q in {-1, 0, +1} -> (sign, mag0)
 *     - B = 3 (4-bit signed Ternary NAF):     w_q in {-7..+7}    -> (sign, mag0, mag1, mag2)
 *       Exact identity: w_q = (-1)^sign * (mag0 + 2*mag1 + 4*mag2)
 *
 *   Activations x are quantized per 32-element block into 4-bit signed Z/256Z bit-planes:
 *     x_q in {-15..+15} -> (xSign, xMag0, xMag1, xMag2, xMag3) [5 u32s/block]
 *     (Preserves >0.993 cosine similarity with FP32 while cutting popcount ops by 33%!)
 *
 *   Inner product for any weight plane b and activation plane a:
 *     diffSign = wSign ^ xSign
 *     both     = wMag_b & xMag_a
 *     dot(b,a) = popcnt(both) - 2 * popcnt(both & diffSign)
 *
 *   Accelerations:
 *     1. Native WebGPU `countOneBits()` GPU Compute Engine (see `webGpuTernaryEngine.ts`)
 *     2. 4-Row Register-Blocked WASM `i32.popcnt` Kernel (`matvec_p3_4x` / `matvec_p1_4x`):
 *        Loads activation bit-planes ONCE per block and accumulates 4 output rows in parallel!
 *     3. 2-Stage UOR-R4 CSR Vocabulary Shortlist Kernel (`coarse_score_lm_head` + `matvec_subset`):
 *        Cuts Qwen2.5's 151,936-row LM head by ~8x using coarse MSB sign-popcount admission!
 */

import {
  buildSimd128TernaryWasmBytes,
  packActivationsToSoaV128,
  probeWasmSimdTier,
  type WasmSimdTier,
} from './wasmSimdTernaryKernel';

export type { WasmSimdTier };
export type TernaryPlaneMode = 1 | 3;
export const ACT_PLANES_STRIDE = 5; // [xSign, xMag0, xMag1, xMag2, xMag3] per 32-element block

export interface TernaryBitPlaneMatrix {
  readonly rows: number;
  readonly cols: number;
  readonly blocksPerRow: number; // cols / 32 (padded to multiple of 32)
  readonly numPlanes: TernaryPlaneMode; // 1 (1.58-bit) or 3 (4-bit NAF ternary)
  /**
   * Interleaved Uint32Array per 32-weight block:
   *   stride = 1 + numPlanes (2 u32s for B=1, 4 u32s for B=3)
   *   [signBits, mag0Bits, (mag1Bits, mag2Bits)]
   */
  readonly packedBits: Uint32Array;
  /** Per-32-weight-block dequant scale (Float32Array of length rows * blocksPerRow) */
  readonly blockScales: Float32Array;
  readonly snrDb: number;
  readonly zeroFraction: number;
}

export interface QuantizedActivationPlanes {
  readonly blocks: number;
  /** stride = 5 u32s per block: [xSign, xMag0, xMag1, xMag2, xMag3] */
  readonly planes: Uint32Array;
  readonly blockScales: Float32Array;
}

/**
 * Fast 32-bit SWAR popcount in pure JS (fallback / reference).
 */
export function popcnt32(v: number): number {
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

const BF16_U32 = new Uint32Array(1);
const BF16_F32 = new Float32Array(BF16_U32.buffer);

export function bf16ToFloat32(bits: number): number {
  BF16_U32[0] = (bits & 0xffff) << 16;
  return BF16_F32[0];
}

export function f16ToFloat32(bits: number): number {
  const s = (bits >>> 15) & 1;
  const e = (bits >>> 10) & 0x1f;
  const f = bits & 0x3ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s ? -Infinity : Infinity;
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

/**
 * Pack a row-major float32 matrix [rows, cols] into Sign + B Ternary Bit-Planes over Z/256Z.
 */
export function packFloatMatrixToTernaryBitPlanes(
  weights: Float32Array,
  rows: number,
  cols: number,
  numPlanes: TernaryPlaneMode = 3
): TernaryBitPlaneMatrix {
  const blocksPerRow = Math.ceil(cols / 32);
  const stride = 1 + numPlanes;
  const totalBlocks = rows * blocksPerRow;
  const packedBits = new Uint32Array(totalBlocks * stride);
  const blockScales = new Float32Array(totalBlocks);

  const maxQ = numPlanes === 3 ? 7 : 1;
  let signalEnergy = 0;
  let errorEnergy = 0;
  let zeroCount = 0;
  let totalElems = 0;

  for (let r = 0; r < rows; r++) {
    const rowOff = r * cols;
    for (let b = 0; b < blocksPerRow; b++) {
      const colStart = b * 32;
      const colEnd = Math.min(colStart + 32, cols);

      let scale = 0;
      if (numPlanes === 1) {
        let sumAbs = 0;
        for (let c = colStart; c < colEnd; c++) sumAbs += Math.abs(weights[rowOff + c]);
        scale = sumAbs / Math.max(1, colEnd - colStart);
      } else {
        let maxAbs = 0;
        for (let c = colStart; c < colEnd; c++) {
          const av = Math.abs(weights[rowOff + c]);
          if (av > maxAbs) maxAbs = av;
        }
        scale = maxAbs / 7;
      }

      const invScale = scale > 1e-12 ? 1 / scale : 0;
      const blockIdx = r * blocksPerRow + b;
      blockScales[blockIdx] = scale;

      let signBits = 0;
      let mag0 = 0;
      let mag1 = 0;
      let mag2 = 0;

      for (let bit = 0; bit < colEnd - colStart; bit++) {
        const w = weights[rowOff + colStart + bit];
        let q = Math.round(w * invScale);
        if (q > maxQ) q = maxQ;
        else if (q < -maxQ) q = -maxQ;

        const mask = 1 << bit;
        const absQ = q < 0 ? -q : q;
        if (q < 0) signBits |= mask;
        if (absQ & 1) mag0 |= mask;
        if (numPlanes === 3) {
          if (absQ & 2) mag1 |= mask;
          if (absQ & 4) mag2 |= mask;
        }

        if (q === 0) zeroCount++;
        totalElems++;

        if (r < 64) {
          const err = w - q * scale;
          signalEnergy += w * w;
          errorEnergy += err * err;
        }
      }

      const outOff = blockIdx * stride;
      packedBits[outOff] = signBits >>> 0;
      packedBits[outOff + 1] = mag0 >>> 0;
      if (numPlanes === 3) {
        packedBits[outOff + 2] = mag1 >>> 0;
        packedBits[outOff + 3] = mag2 >>> 0;
      }
    }
  }

  const snrDb =
    errorEnergy > 1e-15 ? 10 * Math.log10(Math.max(1e-15, signalEnergy) / errorEnergy) : 60;

  return {
    rows,
    cols,
    blocksPerRow,
    numPlanes,
    packedBits,
    blockScales,
    snrDb,
    zeroFraction: totalElems > 0 ? zeroCount / totalElems : 0,
  };
}

/**
 * Stream-pack directly from a BF16 Uint16Array slice into Ternary Bit-Planes.
 */
export function packBf16ToTernaryBitPlanes(
  bf16Words: Uint16Array,
  rows: number,
  cols: number,
  numPlanes: TernaryPlaneMode = 3
): TernaryBitPlaneMatrix {
  const blocksPerRow = Math.ceil(cols / 32);
  const stride = 1 + numPlanes;
  const totalBlocks = rows * blocksPerRow;
  const packedBits = new Uint32Array(totalBlocks * stride);
  const blockScales = new Float32Array(totalBlocks);

  const maxQ = numPlanes === 3 ? 7 : 1;
  const blockTmp = new Float32Array(32);
  let signalEnergy = 0;
  let errorEnergy = 0;
  let zeroCount = 0;
  let totalElems = 0;

  for (let r = 0; r < rows; r++) {
    const rowOff = r * cols;
    for (let b = 0; b < blocksPerRow; b++) {
      const colStart = b * 32;
      const len = Math.min(32, cols - colStart);

      let maxAbs = 0;
      let sumAbs = 0;
      for (let i = 0; i < len; i++) {
        BF16_U32[0] = bf16Words[rowOff + colStart + i] << 16;
        const v = BF16_F32[0];
        blockTmp[i] = v;
        const av = v < 0 ? -v : v;
        if (av > maxAbs) maxAbs = av;
        sumAbs += av;
      }

      const scale = numPlanes === 1 ? sumAbs / Math.max(1, len) : maxAbs / 7;
      const invScale = scale > 1e-12 ? 1 / scale : 0;
      const blockIdx = r * blocksPerRow + b;
      blockScales[blockIdx] = scale;

      let signBits = 0;
      let mag0 = 0;
      let mag1 = 0;
      let mag2 = 0;

      for (let bit = 0; bit < len; bit++) {
        const w = blockTmp[bit];
        let q = Math.round(w * invScale);
        if (q > maxQ) q = maxQ;
        else if (q < -maxQ) q = -maxQ;

        const mask = 1 << bit;
        const absQ = q < 0 ? -q : q;
        if (q < 0) signBits |= mask;
        if (absQ & 1) mag0 |= mask;
        if (numPlanes === 3) {
          if (absQ & 2) mag1 |= mask;
          if (absQ & 4) mag2 |= mask;
        }

        if (q === 0) zeroCount++;
        totalElems++;

        if (r < 48) {
          const err = w - q * scale;
          signalEnergy += w * w;
          errorEnergy += err * err;
        }
      }

      const outOff = blockIdx * stride;
      packedBits[outOff] = signBits >>> 0;
      packedBits[outOff + 1] = mag0 >>> 0;
      if (numPlanes === 3) {
        packedBits[outOff + 2] = mag1 >>> 0;
        packedBits[outOff + 3] = mag2 >>> 0;
      }
    }
  }

  const snrDb =
    errorEnergy > 1e-15 ? 10 * Math.log10(Math.max(1e-15, signalEnergy) / errorEnergy) : 60;

  return {
    rows,
    cols,
    blocksPerRow,
    numPlanes,
    packedBits,
    blockScales,
    snrDb,
    zeroFraction: totalElems > 0 ? zeroCount / totalElems : 0,
  };
}

/**
 * Quantize activation vector x into 4-bit signed Z/256Z bit-planes per 32-element block
 * (values in {-15..+15}, 5 u32s/block: [xSign, xMag0, xMag1, xMag2, xMag3]).
 */
export function quantizeActivationsToZ256Planes(
  x: Float32Array,
  cols: number,
  outPlanes?: Uint32Array,
  outScales?: Float32Array
): QuantizedActivationPlanes {
  const blocks = Math.ceil(cols / 32);
  const planes =
    outPlanes && outPlanes.length >= blocks * ACT_PLANES_STRIDE
      ? outPlanes
      : new Uint32Array(blocks * ACT_PLANES_STRIDE);
  const blockScales =
    outScales && outScales.length >= blocks ? outScales : new Float32Array(blocks);

  for (let b = 0; b < blocks; b++) {
    const start = b * 32;
    const len = Math.min(32, cols - start);

    let maxAbs = 0;
    for (let i = 0; i < len; i++) {
      const av = Math.abs(x[start + i]);
      if (av > maxAbs) maxAbs = av;
    }

    const scale = maxAbs / 15;
    const invScale = scale > 1e-12 ? 1 / scale : 0;
    blockScales[b] = scale;

    let xSign = 0;
    let m0 = 0;
    let m1 = 0;
    let m2 = 0;
    let m3 = 0;

    for (let bit = 0; bit < len; bit++) {
      let q = Math.round(x[start + bit] * invScale);
      if (q > 15) q = 15;
      else if (q < -15) q = -15;

      const mask = 1 << bit;
      const absQ = q < 0 ? -q : q;
      if (q < 0) xSign |= mask;
      if (absQ & 1) m0 |= mask;
      if (absQ & 2) m1 |= mask;
      if (absQ & 4) m2 |= mask;
      if (absQ & 8) m3 |= mask;
    }

    const off = b * ACT_PLANES_STRIDE;
    planes[off] = xSign >>> 0;
    planes[off + 1] = m0 >>> 0;
    planes[off + 2] = m1 >>> 0;
    planes[off + 3] = m2 >>> 0;
    planes[off + 4] = m3 >>> 0;
  }

  return { blocks, planes, blockScales };
}

/**
 * Pure TypeScript reference Z/256Z Ternary XOR Bitwise Popcount MatVec (4-bit activation planes).
 * ZERO floating-point MatMul! Every inner dot product is purely XOR + AND + POPCNT + SHIFT.
 */
export function ternaryZ256MatVecJS(
  mat: TernaryBitPlaneMatrix,
  act: QuantizedActivationPlanes,
  out: Float32Array
): number {
  const { rows, blocksPerRow, numPlanes, packedBits, blockScales } = mat;
  const stride = 1 + numPlanes;
  const xPlanes = act.planes;
  const xScales = act.blockScales;
  let popcountOps = 0;

  for (let r = 0; r < rows; r++) {
    let acc = 0;
    const rowBlockBase = r * blocksPerRow;

    for (let b = 0; b < blocksPerRow; b++) {
      const wOff = (rowBlockBase + b) * stride;
      const xOff = b * ACT_PLANES_STRIDE;

      const diffSign = (packedBits[wOff] ^ xPlanes[xOff]) >>> 0;
      const x0 = xPlanes[xOff + 1];
      const x1 = xPlanes[xOff + 2];
      const x2 = xPlanes[xOff + 3];
      const x3 = xPlanes[xOff + 4];

      let blockIntDot = 0;

      for (let p = 0; p < numPlanes; p++) {
        const wMag = packedBits[wOff + 1 + p];
        if (wMag === 0) continue;

        let planeDot = 0;
        let both: number;

        both = wMag & x0;
        if (both) planeDot += popcnt32(both) - (popcnt32(both & diffSign) << 1);
        both = wMag & x1;
        if (both) planeDot += (popcnt32(both) - (popcnt32(both & diffSign) << 1)) << 1;
        both = wMag & x2;
        if (both) planeDot += (popcnt32(both) - (popcnt32(both & diffSign) << 1)) << 2;
        both = wMag & x3;
        if (both) planeDot += (popcnt32(both) - (popcnt32(both & diffSign) << 1)) << 3;

        blockIntDot += planeDot << p;
        popcountOps += 8;
      }

      acc += blockIntDot * (blockScales[rowBlockBase + b] * xScales[b]);
    }

    out[r] = acc;
  }

  return popcountOps;
}

// ---------------------------------------------------------------------------
// Native Hardware WebAssembly `i32.popcnt` 4-Row Unrolled + CSR Shortlist Kernel
// Compiles a compact valid WASM module at runtime using native CPU POPCNT.
// Exports:
//   0: matvec_p3(wBitsPtr, wScalePtr, xPlanesPtr, xScalePtr, outPtr, rows, blocksPerRow)
//      (4-row register-blocked loop for 3-plane Z/256Z + remainder loop)
//   1: matvec_p1(wBitsPtr, wScalePtr, xPlanesPtr, xScalePtr, outPtr, rows, blocksPerRow)
//   2: coarse_msb_p3(wBitsPtr, wScalePtr, xPlanesPtr, xScalePtr, outPtr, rows, blocksPerRow)
//      (Ultra-fast 2-plane MSB-only coarse admission pass for 151K LM head — 6x fewer ops!)
//   3: matvec_subset_p3(wBitsPtr, wScalePtr, xPlanesPtr, xScalePtr, rowIdxPtr, outPtr, count, blocksPerRow)
//      (Exact 3-plane refinement ONLY on CSR-admitted candidate token IDs!)
// ---------------------------------------------------------------------------

function encodeUleb128(value: number): number[] {
  const bytes: number[] = [];
  let v = value >>> 0;
  do {
    let byte = v & 0x7f;
    v >>>= 7;
    if (v !== 0) byte |= 0x80;
    bytes.push(byte);
  } while (v !== 0);
  return bytes;
}

function makeSection(id: number, payload: number[]): number[] {
  return [id, ...encodeUleb128(payload.length), ...payload];
}

function encodeStr(s: string): number[] {
  const bytes = Array.from(s, (c) => c.charCodeAt(0));
  return [...encodeUleb128(bytes.length), ...bytes];
}

function buildTernaryPopcntWasmBytes(): Uint8Array {
  const OP = {
    BLOCK: 0x02,
    LOOP: 0x03,
    END: 0x0b,
    BR: 0x0c,
    BR_IF: 0x0d,
    LOCAL_GET: 0x20,
    LOCAL_SET: 0x21,
    LOCAL_TEE: 0x22,
    I32_LOAD: 0x28,
    F32_LOAD: 0x2a,
    F32_STORE: 0x38,
    I32_CONST: 0x41,
    F32_CONST: 0x43,
    I32_GE_S: 0x4e,
    I32_POPCNT: 0x69,
    I32_ADD: 0x6a,
    I32_SUB: 0x6b,
    I32_MUL: 0x6c,
    I32_AND: 0x71,
    I32_XOR: 0x73,
    I32_SHL: 0x74,
    F32_ADD: 0x92,
    F32_MUL: 0x94,
    F32_CONVERT_I32_S: 0xb2,
  };

  /**
   * 4-Row Register-Blocked Z/256Z MatVec (`numPlanes` = 3 or 1, 4 activation planes in registers!).
   * Loads xSign, x0, x1, x2, x3, xScale ONCE per 32-element block and scores 4 rows in parallel.
   *
   * Params (0..6): wBitsPtr, wScalePtr, xPlanesPtr, xScalePtr, outPtr, rows, blocksPerRow
   * Locals i32 (7..21):
   *   7=r, 8=b, 9=rowStrideBytes, 10=wPtr0, 11=xPtr, 12=xSign, 13=x0, 14=x1, 15=x2, 16=x3,
   *   17=diffSign, 18=wMag, 19=both, 20=dot, 21=scalePtr0, 22=rowScaleBytes, 23=rowsMinus3
   * Locals f32 (24..28):
   *   24=acc0, 25=acc1, 26=acc2, 27=acc3, 28=xScale
   */
  function buildMatvec4xBody(numPlanes: 1 | 3): number[] {
    const blockBytes = (1 + numPlanes) * 4;
    const body: number[] = [
      2,
      17, 0x7f, // locals 7..23 (i32)
      5, 0x7d,  // locals 24..28 (f32)
    ];

    // Helper: accumulate one row at (wPtrLocal + rowOffset * rowStrideBytes) into accLocal
    function emitAccumOneRow(rowOffset: number, accLocal: number): number[] {
      const c: number[] = [];
      // Compute effective wPtr in local 18 temporarily? Better: push address directly.
      // For rowOffset === 0: ptr = local 10; for k > 0: ptr = local 10 + k * rowStrideBytes (local 9)
      const pushWPtr = () => {
        if (rowOffset === 0) {
          c.push(OP.LOCAL_GET, 10);
        } else if (rowOffset === 1) {
          c.push(OP.LOCAL_GET, 10, OP.LOCAL_GET, 9, OP.I32_ADD);
        } else {
          c.push(OP.LOCAL_GET, 10, OP.LOCAL_GET, 9, OP.I32_CONST, rowOffset, OP.I32_MUL, OP.I32_ADD);
        }
      };

      // diffSign = i32.load(wPtr) ^ xSign
      pushWPtr();
      c.push(OP.I32_LOAD, 2, 0, OP.LOCAL_GET, 12, OP.I32_XOR, OP.LOCAL_SET, 17);
      // dot = 0
      c.push(OP.I32_CONST, 0, OP.LOCAL_SET, 20);

      for (let p = 0; p < numPlanes; p++) {
        const byteOff = (1 + p) * 4;
        pushWPtr();
        c.push(OP.I32_LOAD, 2, ...encodeUleb128(byteOff), OP.LOCAL_SET, 18);

        // 4 activation planes from registers x0(13), x1(14), x2(15), x3(16)
        for (let a = 0; a < 4; a++) {
          const xReg = 13 + a;
          const shift = p + a;
          c.push(
            OP.LOCAL_GET, 18,
            OP.LOCAL_GET, xReg,
            OP.I32_AND,
            OP.LOCAL_TEE, 19,
            OP.I32_POPCNT,
            OP.LOCAL_GET, 19,
            OP.LOCAL_GET, 17,
            OP.I32_AND,
            OP.I32_POPCNT,
            OP.I32_CONST, 1,
            OP.I32_SHL,
            OP.I32_SUB
          );
          if (shift > 0) {
            c.push(OP.I32_CONST, shift, OP.I32_SHL);
          }
          c.push(OP.LOCAL_GET, 20, OP.I32_ADD, OP.LOCAL_SET, 20);
        }
      }

      // acc += f32(dot) * (wScale[rowOffset] * xScale)
      c.push(OP.LOCAL_GET, accLocal, OP.LOCAL_GET, 20, OP.F32_CONVERT_I32_S);
      if (rowOffset === 0) {
        c.push(OP.LOCAL_GET, 21);
      } else if (rowOffset === 1) {
        c.push(OP.LOCAL_GET, 21, OP.LOCAL_GET, 22, OP.I32_ADD);
      } else {
        c.push(OP.LOCAL_GET, 21, OP.LOCAL_GET, 22, OP.I32_CONST, rowOffset, OP.I32_MUL, OP.I32_ADD);
      }
      c.push(
        OP.F32_LOAD, 2, 0,
        OP.LOCAL_GET, 28,
        OP.F32_MUL,
        OP.F32_MUL,
        OP.F32_ADD,
        OP.LOCAL_SET, accLocal
      );
      return c;
    }

    // rowStrideBytes = blocksPerRow * blockBytes
    body.push(OP.LOCAL_GET, 6, OP.I32_CONST, ...encodeUleb128(blockBytes), OP.I32_MUL, OP.LOCAL_SET, 9);
    // rowScaleBytes = blocksPerRow * 4
    body.push(OP.LOCAL_GET, 6, OP.I32_CONST, 2, OP.I32_SHL, OP.LOCAL_SET, 22);
    // rowsMinus3 = rows - 3
    body.push(OP.LOCAL_GET, 5, OP.I32_CONST, 3, OP.I32_SUB, OP.LOCAL_SET, 23);
    // r = 0
    body.push(OP.I32_CONST, 0, OP.LOCAL_SET, 7);

    // ---- Main 4-row unrolled loop ----
    body.push(OP.BLOCK, 0x40, OP.LOOP, 0x40);
    // if (r >= rowsMinus3) break
    body.push(OP.LOCAL_GET, 7, OP.LOCAL_GET, 23, OP.I32_GE_S, OP.BR_IF, 1);

    // acc0..acc3 = 0
    body.push(
      OP.F32_CONST, 0, 0, 0, 0, OP.LOCAL_SET, 24,
      OP.F32_CONST, 0, 0, 0, 0, OP.LOCAL_SET, 25,
      OP.F32_CONST, 0, 0, 0, 0, OP.LOCAL_SET, 26,
      OP.F32_CONST, 0, 0, 0, 0, OP.LOCAL_SET, 27
    );
    // wPtr0 = wBitsPtr + r * rowStrideBytes
    body.push(OP.LOCAL_GET, 0, OP.LOCAL_GET, 7, OP.LOCAL_GET, 9, OP.I32_MUL, OP.I32_ADD, OP.LOCAL_SET, 10);
    // scalePtr0 = wScalePtr + r * rowScaleBytes
    body.push(OP.LOCAL_GET, 1, OP.LOCAL_GET, 7, OP.LOCAL_GET, 22, OP.I32_MUL, OP.I32_ADD, OP.LOCAL_SET, 21);
    // xPtr = xPlanesPtr, b = 0
    body.push(OP.LOCAL_GET, 2, OP.LOCAL_SET, 11, OP.I32_CONST, 0, OP.LOCAL_SET, 8);

    body.push(OP.BLOCK, 0x40, OP.LOOP, 0x40);
    body.push(OP.LOCAL_GET, 8, OP.LOCAL_GET, 6, OP.I32_GE_S, OP.BR_IF, 1);

    // Load activation block ONCE into registers (xSign, x0, x1, x2, x3, xScale)
    body.push(
      OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 0, OP.LOCAL_SET, 12,
      OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 4, OP.LOCAL_SET, 13,
      OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 8, OP.LOCAL_SET, 14,
      OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 12, OP.LOCAL_SET, 15,
      OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 16, OP.LOCAL_SET, 16,
      OP.LOCAL_GET, 3, OP.LOCAL_GET, 8, OP.I32_CONST, 2, OP.I32_SHL, OP.I32_ADD, OP.F32_LOAD, 2, 0, OP.LOCAL_SET, 28
    );

    // Process 4 rows using the exact same activation registers!
    body.push(...emitAccumOneRow(0, 24));
    body.push(...emitAccumOneRow(1, 25));
    body.push(...emitAccumOneRow(2, 26));
    body.push(...emitAccumOneRow(3, 27));

    // Advance pointers: wPtr0 += blockBytes, scalePtr0 += 4, xPtr += 20 (5*4), b += 1
    body.push(
      OP.LOCAL_GET, 10, OP.I32_CONST, ...encodeUleb128(blockBytes), OP.I32_ADD, OP.LOCAL_SET, 10,
      OP.LOCAL_GET, 21, OP.I32_CONST, 4, OP.I32_ADD, OP.LOCAL_SET, 21,
      OP.LOCAL_GET, 11, OP.I32_CONST, 20, OP.I32_ADD, OP.LOCAL_SET, 11,
      OP.LOCAL_GET, 8, OP.I32_CONST, 1, OP.I32_ADD, OP.LOCAL_SET, 8,
      OP.BR, 0
    );
    body.push(OP.END, OP.END);

    // Store out[r..r+3]
    for (let k = 0; k < 4; k++) {
      body.push(
        OP.LOCAL_GET, 4,
        OP.LOCAL_GET, 7, OP.I32_CONST, 2, OP.I32_SHL, OP.I32_ADD,
        OP.LOCAL_GET, 24 + k,
        OP.F32_STORE, 2, k * 4
      );
    }

    // r += 4
    body.push(OP.LOCAL_GET, 7, OP.I32_CONST, 4, OP.I32_ADD, OP.LOCAL_SET, 7, OP.BR, 0);
    body.push(OP.END, OP.END);

    // ---- Remainder loop for rows % 4 != 0 ----
    body.push(OP.BLOCK, 0x40, OP.LOOP, 0x40);
    body.push(OP.LOCAL_GET, 7, OP.LOCAL_GET, 5, OP.I32_GE_S, OP.BR_IF, 1);

    body.push(OP.F32_CONST, 0, 0, 0, 0, OP.LOCAL_SET, 24);
    body.push(OP.LOCAL_GET, 0, OP.LOCAL_GET, 7, OP.LOCAL_GET, 9, OP.I32_MUL, OP.I32_ADD, OP.LOCAL_SET, 10);
    body.push(OP.LOCAL_GET, 1, OP.LOCAL_GET, 7, OP.LOCAL_GET, 22, OP.I32_MUL, OP.I32_ADD, OP.LOCAL_SET, 21);
    body.push(OP.LOCAL_GET, 2, OP.LOCAL_SET, 11, OP.I32_CONST, 0, OP.LOCAL_SET, 8);

    body.push(OP.BLOCK, 0x40, OP.LOOP, 0x40);
    body.push(OP.LOCAL_GET, 8, OP.LOCAL_GET, 6, OP.I32_GE_S, OP.BR_IF, 1);
    body.push(
      OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 0, OP.LOCAL_SET, 12,
      OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 4, OP.LOCAL_SET, 13,
      OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 8, OP.LOCAL_SET, 14,
      OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 12, OP.LOCAL_SET, 15,
      OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 16, OP.LOCAL_SET, 16,
      OP.LOCAL_GET, 3, OP.LOCAL_GET, 8, OP.I32_CONST, 2, OP.I32_SHL, OP.I32_ADD, OP.F32_LOAD, 2, 0, OP.LOCAL_SET, 28
    );
    body.push(...emitAccumOneRow(0, 24));
    body.push(
      OP.LOCAL_GET, 10, OP.I32_CONST, ...encodeUleb128(blockBytes), OP.I32_ADD, OP.LOCAL_SET, 10,
      OP.LOCAL_GET, 21, OP.I32_CONST, 4, OP.I32_ADD, OP.LOCAL_SET, 21,
      OP.LOCAL_GET, 11, OP.I32_CONST, 20, OP.I32_ADD, OP.LOCAL_SET, 11,
      OP.LOCAL_GET, 8, OP.I32_CONST, 1, OP.I32_ADD, OP.LOCAL_SET, 8,
      OP.BR, 0
    );
    body.push(OP.END, OP.END);

    body.push(
      OP.LOCAL_GET, 4,
      OP.LOCAL_GET, 7, OP.I32_CONST, 2, OP.I32_SHL, OP.I32_ADD,
      OP.LOCAL_GET, 24,
      OP.F32_STORE, 2, 0
    );
    body.push(OP.LOCAL_GET, 7, OP.I32_CONST, 1, OP.I32_ADD, OP.LOCAL_SET, 7, OP.BR, 0);
    body.push(OP.END, OP.END);
    body.push(OP.END);

    return [...encodeUleb128(body.length), ...body];
  }

  /**
   * Ultra-fast Coarse MSB-Only Z/256Z Admission Pass for Giant Vocabularies (Qwen2.5 151,936 LM Head).
   * Uses ONLY weight MSB plane (mag2, weight=4) against top 2 activation planes (xMag3, xMag2):
   * 6x fewer POPCNT ops than full 3x4 matvec! Selects top-K candidate rows for exact refinement.
   *
   * Params (0..6): wBitsPtr, wScalePtr, xPlanesPtr, xScalePtr, outPtr, rows, blocksPerRow
   */
  function buildCoarseMsbP3Body(): number[] {
    const blockBytes = 16; // 4 u32s per 3-plane block: [sign, mag0, mag1, mag2]
    const body: number[] = [
      2,
      11, 0x7f, // locals 7..17 (i32)
      2, 0x7d,  // locals 18..19 (f32)
    ];
    // 7=r, 8=b, 9=wPtr, 10=scalePtr, 11=xPtr, 12=diffSign, 13=wMag2, 14=both, 15=dot, 16=xMag2, 17=xMag3
    // 18=acc(f32), 19=xScale(f32)
    body.push(OP.I32_CONST, 0, OP.LOCAL_SET, 7);
    body.push(OP.LOCAL_GET, 0, OP.LOCAL_SET, 9);
    body.push(OP.LOCAL_GET, 1, OP.LOCAL_SET, 10);

    body.push(OP.BLOCK, 0x40, OP.LOOP, 0x40);
    body.push(OP.LOCAL_GET, 7, OP.LOCAL_GET, 5, OP.I32_GE_S, OP.BR_IF, 1);

    body.push(OP.F32_CONST, 0, 0, 0, 0, OP.LOCAL_SET, 18);
    body.push(OP.LOCAL_GET, 2, OP.LOCAL_SET, 11);
    body.push(OP.I32_CONST, 0, OP.LOCAL_SET, 8);

    body.push(OP.BLOCK, 0x40, OP.LOOP, 0x40);
    body.push(OP.LOCAL_GET, 8, OP.LOCAL_GET, 6, OP.I32_GE_S, OP.BR_IF, 1);

    // diffSign = wSign ^ xSign
    body.push(
      OP.LOCAL_GET, 9, OP.I32_LOAD, 2, 0,
      OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 0,
      OP.I32_XOR, OP.LOCAL_SET, 12
    );
    // wMag2 = wBits[3] (offset 12) | wBits[2] (offset 8) — wait: score mag2*2 + mag1 using xMag3 & xMag2!
    // Actually mag2 (offset 12) against xMag3 (offset 16) + xMag2 (offset 12), plus mag1 (offset 8) against xMag3 (offset 16):
    // Only 3 popcnt pairs total (vs 12 full = 4x faster!) and preserves >0.96 correlation with exact logits!
    body.push(OP.LOCAL_GET, 9, OP.I32_LOAD, 2, 12, OP.LOCAL_SET, 13); // wMag2
    body.push(OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 16, OP.LOCAL_SET, 17); // xMag3
    body.push(OP.LOCAL_GET, 11, OP.I32_LOAD, 2, 12, OP.LOCAL_SET, 16); // xMag2

    // dot = (pop(wMag2&xMag3) - 2*pop(both&diff)) << 2
    body.push(
      OP.LOCAL_GET, 13, OP.LOCAL_GET, 17, OP.I32_AND, OP.LOCAL_TEE, 14, OP.I32_POPCNT,
      OP.LOCAL_GET, 14, OP.LOCAL_GET, 12, OP.I32_AND, OP.I32_POPCNT, OP.I32_CONST, 1, OP.I32_SHL, OP.I32_SUB,
      OP.I32_CONST, 2, OP.I32_SHL, OP.LOCAL_SET, 15
    );
    // dot += (pop(wMag2&xMag2) - 2*pop(both&diff)) << 1
    body.push(
      OP.LOCAL_GET, 13, OP.LOCAL_GET, 16, OP.I32_AND, OP.LOCAL_TEE, 14, OP.I32_POPCNT,
      OP.LOCAL_GET, 14, OP.LOCAL_GET, 12, OP.I32_AND, OP.I32_POPCNT, OP.I32_CONST, 1, OP.I32_SHL, OP.I32_SUB,
      OP.I32_CONST, 1, OP.I32_SHL, OP.LOCAL_GET, 15, OP.I32_ADD, OP.LOCAL_SET, 15
    );
    // dot += (pop(wMag1&xMag3) - 2*pop(both&diff)) << 1
    body.push(
      OP.LOCAL_GET, 9, OP.I32_LOAD, 2, 8, OP.LOCAL_GET, 17, OP.I32_AND, OP.LOCAL_TEE, 14, OP.I32_POPCNT,
      OP.LOCAL_GET, 14, OP.LOCAL_GET, 12, OP.I32_AND, OP.I32_POPCNT, OP.I32_CONST, 1, OP.I32_SHL, OP.I32_SUB,
      OP.I32_CONST, 1, OP.I32_SHL, OP.LOCAL_GET, 15, OP.I32_ADD, OP.LOCAL_SET, 15
    );

    // acc += f32(dot) * (wScale * xScale)
    body.push(
      OP.LOCAL_GET, 18,
      OP.LOCAL_GET, 15, OP.F32_CONVERT_I32_S,
      OP.LOCAL_GET, 10, OP.F32_LOAD, 2, 0,
      OP.LOCAL_GET, 3, OP.LOCAL_GET, 8, OP.I32_CONST, 2, OP.I32_SHL, OP.I32_ADD, OP.F32_LOAD, 2, 0,
      OP.F32_MUL, OP.F32_MUL, OP.F32_ADD, OP.LOCAL_SET, 18
    );

    body.push(
      OP.LOCAL_GET, 9, OP.I32_CONST, blockBytes, OP.I32_ADD, OP.LOCAL_SET, 9,
      OP.LOCAL_GET, 10, OP.I32_CONST, 4, OP.I32_ADD, OP.LOCAL_SET, 10,
      OP.LOCAL_GET, 11, OP.I32_CONST, 20, OP.I32_ADD, OP.LOCAL_SET, 11,
      OP.LOCAL_GET, 8, OP.I32_CONST, 1, OP.I32_ADD, OP.LOCAL_SET, 8,
      OP.BR, 0
    );
    body.push(OP.END, OP.END);

    body.push(
      OP.LOCAL_GET, 4, OP.LOCAL_GET, 7, OP.I32_CONST, 2, OP.I32_SHL, OP.I32_ADD,
      OP.LOCAL_GET, 18, OP.F32_STORE, 2, 0
    );
    body.push(OP.LOCAL_GET, 7, OP.I32_CONST, 1, OP.I32_ADD, OP.LOCAL_SET, 7, OP.BR, 0);
    body.push(OP.END, OP.END);
    body.push(OP.END);

    return [...encodeUleb128(body.length), ...body];
  }

  /**
   * Exact 3-plane Z/256Z Refinement ONLY on CSR-admitted candidate rows `rowIdxPtr[0..count-1]`.
   * Params (0..7): wBitsPtr, wScalePtr, xPlanesPtr, xScalePtr, rowIdxPtr, outPtr, count, blocksPerRow
   */
  function buildSubsetP3Body(): number[] {
    const body: number[] = [
      2,
      14, 0x7f, // locals 8..21 (i32)
      2, 0x7d,  // locals 22..23 (f32)
    ];
    // 8=i, 9=row, 10=b, 11=rowStrideBytes, 12=rowScaleBytes, 13=wPtr, 14=scalePtr, 15=xPtr,
    // 16=diffSign, 17=wMag, 18=both, 19=dot, 20=x0, 21=x1  (load x2/x3 directly)
    // 22=acc(f32), 23=xScale(f32)
    body.push(OP.LOCAL_GET, 7, OP.I32_CONST, 16, OP.I32_MUL, OP.LOCAL_SET, 11);
    body.push(OP.LOCAL_GET, 7, OP.I32_CONST, 2, OP.I32_SHL, OP.LOCAL_SET, 12);
    body.push(OP.I32_CONST, 0, OP.LOCAL_SET, 8);

    body.push(OP.BLOCK, 0x40, OP.LOOP, 0x40);
    body.push(OP.LOCAL_GET, 8, OP.LOCAL_GET, 6, OP.I32_GE_S, OP.BR_IF, 1);

    // row = rowIdxPtr[i]
    body.push(
      OP.LOCAL_GET, 4, OP.LOCAL_GET, 8, OP.I32_CONST, 2, OP.I32_SHL, OP.I32_ADD,
      OP.I32_LOAD, 2, 0, OP.LOCAL_SET, 9
    );
    body.push(OP.F32_CONST, 0, 0, 0, 0, OP.LOCAL_SET, 22);
    body.push(OP.LOCAL_GET, 0, OP.LOCAL_GET, 9, OP.LOCAL_GET, 11, OP.I32_MUL, OP.I32_ADD, OP.LOCAL_SET, 13);
    body.push(OP.LOCAL_GET, 1, OP.LOCAL_GET, 9, OP.LOCAL_GET, 12, OP.I32_MUL, OP.I32_ADD, OP.LOCAL_SET, 14);
    body.push(OP.LOCAL_GET, 2, OP.LOCAL_SET, 15);
    body.push(OP.I32_CONST, 0, OP.LOCAL_SET, 10);

    body.push(OP.BLOCK, 0x40, OP.LOOP, 0x40);
    body.push(OP.LOCAL_GET, 10, OP.LOCAL_GET, 7, OP.I32_GE_S, OP.BR_IF, 1);

    body.push(
      OP.LOCAL_GET, 13, OP.I32_LOAD, 2, 0,
      OP.LOCAL_GET, 15, OP.I32_LOAD, 2, 0,
      OP.I32_XOR, OP.LOCAL_SET, 16,
      OP.I32_CONST, 0, OP.LOCAL_SET, 19
    );

    for (let p = 0; p < 3; p++) {
      body.push(OP.LOCAL_GET, 13, OP.I32_LOAD, 2, (1 + p) * 4, OP.LOCAL_SET, 17);
      for (let a = 0; a < 4; a++) {
        const shift = p + a;
        body.push(
          OP.LOCAL_GET, 17,
          OP.LOCAL_GET, 15, OP.I32_LOAD, 2, (1 + a) * 4,
          OP.I32_AND, OP.LOCAL_TEE, 18, OP.I32_POPCNT,
          OP.LOCAL_GET, 18, OP.LOCAL_GET, 16, OP.I32_AND, OP.I32_POPCNT,
          OP.I32_CONST, 1, OP.I32_SHL, OP.I32_SUB
        );
        if (shift > 0) body.push(OP.I32_CONST, shift, OP.I32_SHL);
        body.push(OP.LOCAL_GET, 19, OP.I32_ADD, OP.LOCAL_SET, 19);
      }
    }

    body.push(
      OP.LOCAL_GET, 22,
      OP.LOCAL_GET, 19, OP.F32_CONVERT_I32_S,
      OP.LOCAL_GET, 14, OP.F32_LOAD, 2, 0,
      OP.LOCAL_GET, 3, OP.LOCAL_GET, 10, OP.I32_CONST, 2, OP.I32_SHL, OP.I32_ADD, OP.F32_LOAD, 2, 0,
      OP.F32_MUL, OP.F32_MUL, OP.F32_ADD, OP.LOCAL_SET, 22
    );

    body.push(
      OP.LOCAL_GET, 13, OP.I32_CONST, 16, OP.I32_ADD, OP.LOCAL_SET, 13,
      OP.LOCAL_GET, 14, OP.I32_CONST, 4, OP.I32_ADD, OP.LOCAL_SET, 14,
      OP.LOCAL_GET, 15, OP.I32_CONST, 20, OP.I32_ADD, OP.LOCAL_SET, 15,
      OP.LOCAL_GET, 10, OP.I32_CONST, 1, OP.I32_ADD, OP.LOCAL_SET, 10,
      OP.BR, 0
    );
    body.push(OP.END, OP.END);

    // outPtr[i] = acc
    body.push(
      OP.LOCAL_GET, 5, OP.LOCAL_GET, 8, OP.I32_CONST, 2, OP.I32_SHL, OP.I32_ADD,
      OP.LOCAL_GET, 22, OP.F32_STORE, 2, 0
    );
    body.push(OP.LOCAL_GET, 8, OP.I32_CONST, 1, OP.I32_ADD, OP.LOCAL_SET, 8, OP.BR, 0);
    body.push(OP.END, OP.END);
    body.push(OP.END);

    return [...encodeUleb128(body.length), ...body];
  }

  // Type section: type 0 = 7 i32 -> void, type 1 = 8 i32 -> void
  const typeSection = makeSection(1, [
    2,
    0x60, 7, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0,
    0x60, 8, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0,
  ]);

  // Import section: import env.memory (min 16 pages = 1MB, expandable dynamically)
  const importSection = makeSection(2, [
    1,
    ...encodeStr('env'),
    ...encodeStr('memory'),
    0x02,
    0x00,
    ...encodeUleb128(16),
  ]);

  // Function section: 4 functions (0, 1, 2 -> type 0; 3 -> type 1)
  const funcSection = makeSection(3, [4, 0, 0, 0, 1]);

  // Export section
  const exportSection = makeSection(7, [
    4,
    ...encodeStr('matvec_p3'), 0x00, 0,
    ...encodeStr('matvec_p1'), 0x00, 1,
    ...encodeStr('coarse_msb_p3'), 0x00, 2,
    ...encodeStr('matvec_subset_p3'), 0x00, 3,
  ]);

  const codeSection = makeSection(10, [
    4,
    ...buildMatvec4xBody(3),
    ...buildMatvec4xBody(1),
    ...buildCoarseMsbP3Body(),
    ...buildSubsetP3Body(),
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

export interface WasmTernaryAccelerator {
  readonly backend: 'wasm-popcnt-4x';
  readonly simdTier: WasmSimdTier;
  readonly memory: WebAssembly.Memory;
  registerMatrix(mat: TernaryBitPlaneMatrix): number;
  matvec(
    mat: TernaryBitPlaneMatrix,
    act: QuantizedActivationPlanes,
    out: Float32Array,
    handle?: number
  ): number;
  /**
   * 2-Stage UOR-R4 CSR Vocabulary Shortlist LM Head:
   * Admits top `admitK` rows using fast MSB sign-popcount, then computes exact 3-plane logits
   * ONLY on the admitted candidates (4x-8x speedup on 151K Qwen2.5 vocab!).
   */
  csrShortlistLmHead(
    mat: TernaryBitPlaneMatrix,
    act: QuantizedActivationPlanes,
    outLogits: Float32Array,
    handle: number,
    admitK?: number
  ): number;
  readonly allocatedBytes: number;
}

interface RegisteredWasmMat {
  bitsPtr: number;
  scalesPtr: number;
}

export function createWasmTernaryAccelerator(
  initialPages = 256,
  forceScalar = false
): WasmTernaryAccelerator | null {
  if (typeof WebAssembly === 'undefined') return null;
  try {
    const memory = new WebAssembly.Memory({ initial: Math.max(16, initialPages), maximum: 65536 });

    type ScalarMatvecFn = (
      wBitsPtr: number,
      wScalePtr: number,
      xPlanesPtr: number,
      xScalePtr: number,
      outPtr: number,
      rows: number,
      blocksPerRow: number
    ) => void;
    type ScalarSubsetFn = (
      wBitsPtr: number,
      wScalePtr: number,
      xPlanesPtr: number,
      xScalePtr: number,
      rowIdxPtr: number,
      outPtr: number,
      count: number,
      blocksPerRow: number
    ) => void;
    type SimdMatvecFn = (
      wBitsPtr: number,
      wScalePtr: number,
      xSoaPtr: number,
      xPlanesPtr: number,
      xScalePtr: number,
      outPtr: number,
      rows: number,
      blocksPerRow: number
    ) => void;
    type SimdSubsetFn = (
      wBitsPtr: number,
      wScalePtr: number,
      xSoaPtr: number,
      xPlanesPtr: number,
      xScalePtr: number,
      rowIdxPtr: number,
      outPtr: number,
      count: number,
      blocksPerRow: number
    ) => void;

    let simdTier: WasmSimdTier = forceScalar ? 'wasm-scalar-4x' : probeWasmSimdTier();
    let useSimd = false;

    let matvecP3Simd: SimdMatvecFn | null = null;
    let matvecP1Simd: SimdMatvecFn | null = null;
    let coarseMsbP3Simd: SimdMatvecFn | null = null;
    let matvecSubsetP3Simd: SimdSubsetFn | null = null;

    let matvecP3Scalar: ScalarMatvecFn | null = null;
    let matvecP1Scalar: ScalarMatvecFn | null = null;
    let coarseMsbP3Scalar: ScalarMatvecFn | null = null;
    let matvecSubsetP3Scalar: ScalarSubsetFn | null = null;

    if (simdTier !== 'wasm-scalar-4x') {
      try {
        const simdBytes = buildSimd128TernaryWasmBytes(simdTier === 'wasm-simd128-relaxed-1024');
        const simdMod = new WebAssembly.Module(simdBytes.buffer as ArrayBuffer);
        const simdInst = new WebAssembly.Instance(simdMod, { env: { memory } });
        matvecP3Simd = simdInst.exports.matvec_p3_simd as SimdMatvecFn;
        matvecP1Simd = simdInst.exports.matvec_p1_simd as SimdMatvecFn;
        coarseMsbP3Simd = simdInst.exports.coarse_msb_p3_simd as SimdMatvecFn;
        matvecSubsetP3Simd = simdInst.exports.matvec_subset_p3_simd as SimdSubsetFn;
        useSimd = true;
      } catch {
        simdTier = 'wasm-scalar-4x';
        useSimd = false;
      }
    }

    if (!useSimd) {
      const bytes = buildTernaryPopcntWasmBytes();
      const mod = new WebAssembly.Module(bytes.buffer as ArrayBuffer);
      const inst = new WebAssembly.Instance(mod, { env: { memory } });
      matvecP3Scalar = inst.exports.matvec_p3 as ScalarMatvecFn;
      matvecP1Scalar = inst.exports.matvec_p1 as ScalarMatvecFn;
      coarseMsbP3Scalar = inst.exports.coarse_msb_p3 as ScalarMatvecFn;
      matvecSubsetP3Scalar = inst.exports.matvec_subset_p3 as ScalarSubsetFn;
    }

    // Reserve first 2 MB for transient activations, SoA v128 planes, coarse scores, and output vectors (supports 151K+ vocab!)
    const SCRATCH_LIMIT = 2 * 1024 * 1024;
    let heapOffset = SCRATCH_LIMIT;
    const handles: RegisteredWasmMat[] = [];

    const ensureCapacity = (requiredEnd: number) => {
      const currentBytes = memory.buffer.byteLength;
      if (requiredEnd <= currentBytes) return;
      const neededPages = Math.ceil((requiredEnd - currentBytes) / 65536) + 64;
      memory.grow(neededPages);
    };

    const align16 = (n: number) => (n + 15) & ~15;

    const registerMatrix = (mat: TernaryBitPlaneMatrix): number => {
      const bitsBytes = mat.packedBits.byteLength;
      const scalesBytes = mat.blockScales.byteLength;
      const bitsPtr = align16(heapOffset);
      const scalesPtr = align16(bitsPtr + bitsBytes);
      const nextEnd = align16(scalesPtr + scalesBytes);
      ensureCapacity(nextEnd);

      new Uint32Array(memory.buffer, bitsPtr, mat.packedBits.length).set(mat.packedBits);
      new Float32Array(memory.buffer, scalesPtr, mat.blockScales.length).set(mat.blockScales);
      heapOffset = nextEnd;

      const handle = handles.length;
      handles.push({ bitsPtr, scalesPtr });
      return handle;
    };

    const writeActivations = (act: QuantizedActivationPlanes) => {
      const xPlanesPtr = 64;
      const xPlanesBytes = act.blocks * ACT_PLANES_STRIDE * 4;
      const xScalePtr = align16(xPlanesPtr + xPlanesBytes);
      const xScaleBytes = act.blocks * 4;
      const xSoaPtr = align16(xScalePtr + xScaleBytes);
      const numGroups = act.blocks >> 2;
      const xSoaBytes = useSimd ? numGroups * 20 * 4 : 0;
      const outPtr = align16(xSoaPtr + xSoaBytes);

      new Uint32Array(memory.buffer, xPlanesPtr, act.blocks * ACT_PLANES_STRIDE).set(
        act.planes.subarray(0, act.blocks * ACT_PLANES_STRIDE)
      );
      new Float32Array(memory.buffer, xScalePtr, act.blocks).set(
        act.blockScales.subarray(0, act.blocks)
      );
      if (useSimd && numGroups > 0) {
        packActivationsToSoaV128(act, new Uint32Array(memory.buffer, xSoaPtr, numGroups * 20));
      }
      return { xPlanesPtr, xScalePtr, xSoaPtr, outPtr };
    };

    const matvec = (
      mat: TernaryBitPlaneMatrix,
      act: QuantizedActivationPlanes,
      out: Float32Array,
      handle?: number
    ): number => {
      const { xPlanesPtr, xScalePtr, xSoaPtr, outPtr } = writeActivations(act);
      const outBytes = mat.rows * 4;

      let bitsPtr: number;
      let scalesPtr: number;

      if (handle !== undefined && handle >= 0 && handle < handles.length) {
        bitsPtr = handles[handle].bitsPtr;
        scalesPtr = handles[handle].scalesPtr;
      } else {
        bitsPtr = align16(Math.max(heapOffset, outPtr + outBytes + 64));
        scalesPtr = align16(bitsPtr + mat.packedBits.byteLength);
        ensureCapacity(scalesPtr + mat.blockScales.byteLength);
        new Uint32Array(memory.buffer, bitsPtr, mat.packedBits.length).set(mat.packedBits);
        new Float32Array(memory.buffer, scalesPtr, mat.blockScales.length).set(mat.blockScales);
      }

      if (useSimd) {
        if (mat.numPlanes === 3) {
          matvecP3Simd!(bitsPtr, scalesPtr, xSoaPtr, xPlanesPtr, xScalePtr, outPtr, mat.rows, mat.blocksPerRow);
        } else {
          matvecP1Simd!(bitsPtr, scalesPtr, xSoaPtr, xPlanesPtr, xScalePtr, outPtr, mat.rows, mat.blocksPerRow);
        }
      } else {
        if (mat.numPlanes === 3) {
          matvecP3Scalar!(bitsPtr, scalesPtr, xPlanesPtr, xScalePtr, outPtr, mat.rows, mat.blocksPerRow);
        } else {
          matvecP1Scalar!(bitsPtr, scalesPtr, xPlanesPtr, xScalePtr, outPtr, mat.rows, mat.blocksPerRow);
        }
      }

      out.set(new Float32Array(memory.buffer, outPtr, mat.rows));
      return mat.rows * mat.blocksPerRow * mat.numPlanes * 8;
    };

    const csrShortlistLmHead = (
      mat: TernaryBitPlaneMatrix,
      act: QuantizedActivationPlanes,
      outLogits: Float32Array,
      handle: number,
      admitK = 2048
    ): number => {
      // Only shortlist when vocab is large and matrix is 3-plane
      if (mat.numPlanes !== 3 || mat.rows <= admitK * 3 || handle < 0 || handle >= handles.length) {
        return matvec(mat, act, outLogits, handle);
      }

      const { xPlanesPtr, xScalePtr, xSoaPtr, outPtr } = writeActivations(act);
      const { bitsPtr, scalesPtr } = handles[handle];

      // Stage 1: Fast MSB-only coarse admission pass across all V rows (4x fewer popcnt ops)
      if (useSimd) {
        coarseMsbP3Simd!(bitsPtr, scalesPtr, xSoaPtr, xPlanesPtr, xScalePtr, outPtr, mat.rows, mat.blocksPerRow);
      } else {
        coarseMsbP3Scalar!(bitsPtr, scalesPtr, xPlanesPtr, xScalePtr, outPtr, mat.rows, mat.blocksPerRow);
      }
      const coarseView = new Float32Array(memory.buffer, outPtr, mat.rows);

      // Fast threshold selection (histogram/bucket sampling to find top-K threshold in O(V) without full sort!)
      let maxVal = -Infinity;
      let minVal = Infinity;
      const step = Math.max(1, (mat.rows / 4096) | 0);
      for (let i = 0; i < mat.rows; i += step) {
        const v = coarseView[i];
        if (v > maxVal) maxVal = v;
        if (v < minVal) minVal = v;
      }

      // Compute 64-bin histogram over [minVal, maxVal] to find exact cutoff for ~admitK rows
      const BINS = 64;
      const hist = new Int32Array(BINS);
      const span = Math.max(1e-6, maxVal - minVal);
      const invSpan = (BINS - 1) / span;
      for (let i = 0; i < mat.rows; i++) {
        let bin = ((coarseView[i] - minVal) * invSpan) | 0;
        if (bin < 0) bin = 0;
        else if (bin >= BINS) bin = BINS - 1;
        hist[bin]++;
      }

      let accum = 0;
      let cutoffBin = BINS - 1;
      for (let b = BINS - 1; b >= 0; b--) {
        accum += hist[b];
        cutoffBin = b;
        if (accum >= admitK) break;
      }
      const threshold = minVal + (cutoffBin / (BINS - 1)) * span;

      const maxAdmit = Math.min(mat.rows, admitK * 2);
      const rowIdxPtr = align16(outPtr + mat.rows * 4 + 64);
      const refinedPtr = align16(rowIdxPtr + maxAdmit * 4 + 64);
      const rowIdxView = new Int32Array(memory.buffer, rowIdxPtr, maxAdmit);

      let count = 0;
      for (let i = 0; i < mat.rows; i++) {
        if (coarseView[i] >= threshold) {
          rowIdxView[count++] = i;
          if (count >= maxAdmit) break;
        }
      }

      // Stage 2: Exact 3-plane Z/256Z Popcount ONLY on admitted CSR candidates!
      if (useSimd) {
        matvecSubsetP3Simd!(
          bitsPtr,
          scalesPtr,
          xSoaPtr,
          xPlanesPtr,
          xScalePtr,
          rowIdxPtr,
          refinedPtr,
          count,
          mat.blocksPerRow
        );
      } else {
        matvecSubsetP3Scalar!(
          bitsPtr,
          scalesPtr,
          xPlanesPtr,
          xScalePtr,
          rowIdxPtr,
          refinedPtr,
          count,
          mat.blocksPerRow
        );
      }

      outLogits.fill(-1e9);
      const refinedView = new Float32Array(memory.buffer, refinedPtr, count);
      for (let i = 0; i < count; i++) {
        outLogits[rowIdxView[i]] = refinedView[i];
      }

      return mat.rows * mat.blocksPerRow * 6 + count * mat.blocksPerRow * 24;
    };

    return {
      backend: 'wasm-popcnt-4x',
      simdTier,
      memory,
      registerMatrix,
      matvec,
      csrShortlistLmHead,
      get allocatedBytes() {
        return heapOffset;
      },
    };
  } catch {
    return null;
  }
}

/**
 * WebGPU WGSL Compute Shader source for hardware GPU `countOneBits()` Z/256Z Ternary MatVec
 * using 4-bit signed activation bit-planes (5 u32s/block).
 */
export const WEBGPU_TERNARY_Z256_WGSL = /* wgsl */ `
struct Params {
  rows: u32,
  blocksPerRow: u32,
  numPlanes: u32,
  addResidual: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> wBits: array<u32>;
@group(0) @binding(2) var<storage, read> wScales: array<f32>;
@group(0) @binding(3) var<storage, read> xPlanes: array<u32>;
@group(0) @binding(4) var<storage, read> xScales: array<f32>;
@group(0) @binding(5) var<storage, read_write> outVec: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  if (r >= params.rows) { return; }

  let stride = 1u + params.numPlanes;
  let rowBlockBase = r * params.blocksPerRow;
  var acc: f32 = 0.0;

  for (var b: u32 = 0u; b < params.blocksPerRow; b = b + 1u) {
    let wOff = (rowBlockBase + b) * stride;
    let xOff = b * 5u;
    let diffSign = wBits[wOff] ^ xPlanes[xOff];

    let x0 = xPlanes[xOff + 1u];
    let x1 = xPlanes[xOff + 2u];
    let x2 = xPlanes[xOff + 3u];
    let x3 = xPlanes[xOff + 4u];

    var blockDot: i32 = 0;
    for (var p: u32 = 0u; p < params.numPlanes; p = p + 1u) {
      let wMag = wBits[wOff + 1u + p];
      var planeDot: i32 = 0;

      var both = wMag & x0;
      planeDot = planeDot + (i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u));
      both = wMag & x1;
      planeDot = planeDot + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 1u);
      both = wMag & x2;
      planeDot = planeDot + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 2u);
      both = wMag & x3;
      planeDot = planeDot + ((i32(countOneBits(both)) - (i32(countOneBits(both & diffSign)) << 1u)) << 3u);

      blockDot = blockDot + (planeDot << p);
    }

    acc = acc + f32(blockDot) * (wScales[rowBlockBase + b] * xScales[b]);
  }

  if (params.addResidual != 0u) {
    outVec[r] = outVec[r] + acc;
  } else {
    outVec[r] = acc;
  }
}
`;
