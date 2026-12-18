/**
 * @fileoverview Hand-assembled WebAssembly SIMD128 Integer Kernel for Hopf 2I (Z[φ])
 *
 * Implements bit-exact integer matrix-vector multiplication for 120-element binary
 * icosahedral (2I) golden-ratio Z[φ] weights packed by `quantizeMatrixHopf2I`:
 *   - Uses `v128.load8x8_s` + `i32x4.dot_i16x8_s` to evaluate BOTH `a` and `b`
 *     components of `2*q = a + b*φ` in a single SIMD dot instruction per 4-weight block.
 *   - Accumulates across blocks in `i32x4`, combines `a + ((b * PHI_Q15) >> 15)`
 *     once per group in `i64`, and scales/accumulates across groups in native `i64`.
 *   - Zero float in the WASM inner loop, zero BigInt in hot serving, bit-exact with
 *     `matvecHopf2IIntegerRef`.
 *   - Includes `computeHopf2IParityHash` (WO-04 Stage 2B readiness hook).
 */

import {
  HOPF_2I_COUNT,
  PHI_Q15,
  getHopf2ICodebook,
  quantizeMatrixHopf2I,
  type Hopf2IQuantizedMatrix,
} from './geometricWeightCodes.ts';
import { sha256HexSyncV10 } from './uorlV10E8.ts';

export const HOPF2I_PHI_Q15 = PHI_Q15; // 53020 ≈ round(PHI * 32768)

export interface Hopf2IPackedIntMatrix {
  readonly rows: number;
  readonly cols: number;
  readonly levels: 1 | 2;
  readonly groupBlocks: number;
  readonly shareHalf: boolean;
  readonly idx1: Uint8Array;
  readonly idx2: Uint8Array;
  readonly blockGainQ4: Uint8Array;
  readonly gScaleU16: Uint16Array;
  readonly scaleNorm: number;
  readonly groupScaleF32: Float32Array;
}

export interface Hopf2IWasmMatrixHandle {
  readonly blockOffset: number;
  readonly groupOffset: number;
  readonly rows: number;
  readonly cols: number;
  readonly blocksPerRow: number;
  readonly groupBlocks: number;
  readonly levels: 1 | 2;
  readonly shareHalf: boolean;
  readonly scaleNorm: number;
}

let cachedLut8: Int8Array | null = null;

/**
 * Builds the 128 x 8 int8 LUT `[a0, a1, a2, a3, b0, b1, b2, b3]` for all 120 2I
 * quaternions so one `v128.load8x8_s` loads `2*q = a + b*φ` into `i16x8`.
 */
export function getHopf2ILut8(): Int8Array {
  if (cachedLut8) return cachedLut8;
  const cb = getHopf2ICodebook();
  const lut = new Int8Array(128 * 8);
  for (let i = 0; i < HOPF_2I_COUNT; i++) {
    const srcOff = i * 4;
    const dstOff = i * 8;
    for (let k = 0; k < 4; k++) {
      lut[dstOff + k] = cb.zPhiA[srcOff + k];
      lut[dstOff + 4 + k] = cb.zPhiB[srcOff + k];
    }
  }
  cachedLut8 = lut;
  return lut;
}

/**
 * Packs a `Hopf2IQuantizedMatrix` into unsigned 15-bit integer group scales
 * plus flat typed planes suitable for WASM SIMD128 and deterministic parity hashing.
 */
export function packHopf2IMatrixForWasm(
  q: Hopf2IQuantizedMatrix,
  shareHalf = true
): Hopf2IPackedIntMatrix {
  let maxScale = 0;
  for (let i = 0; i < q.groupScaleF32.length; i++) {
    const s = q.groupScaleF32[i];
    if (s > maxScale) maxScale = s;
  }
  const scaleNorm = maxScale > 0 ? 32767 / maxScale : 1;
  const gScaleU16 = new Uint16Array(q.groupScaleF32.length);
  for (let i = 0; i < q.groupScaleF32.length; i++) {
    gScaleU16[i] = Math.max(0, Math.min(32767, Math.round(q.groupScaleF32[i] * scaleNorm)));
  }

  return {
    rows: q.rows,
    cols: q.cols,
    levels: q.levels,
    groupBlocks: q.groupBlocks,
    shareHalf,
    idx1: q.idx1,
    idx2: q.idx2 ?? new Uint8Array(q.idx1.length),
    blockGainQ4: q.blockGainQ4,
    gScaleU16,
    scaleNorm,
    groupScaleF32: q.groupScaleF32,
  };
}

/**
 * Scalar BigInt reference matching the exact WASM SIMD128 arithmetic bit-for-bit,
 * including `i64.shr_s(15)` Z[φ] recombination and native 64-bit group accumulation.
 */
export function matvecHopf2IIntegerRef(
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
  const outI32 = new Int32Array(m.rows);
  const outI64 = new BigInt64Array(m.rows);
  const phiBig = BigInt(HOPF2I_PHI_Q15);
  const shiftBig = BigInt(outShift);

  let grpIdx = 0;
  for (let r = 0; r < m.rows; r++) {
    let acc64 = 0n;
    const rowBlockBase = r * blocksPerRow;

    for (let g = 0; g < groupsPerRow; g++) {
      const gScale = m.gScaleU16[grpIdx++];
      if (gScale === 0) continue;

      const brStart = g * m.groupBlocks;
      const brEnd = Math.min(blocksPerRow, brStart + m.groupBlocks);
      let grpA4x = 0;
      let grpB4x = 0;

      for (let br = brStart; br < brEnd; br++) {
        const blkIdx = rowBlockBase + br;
        const xOff = br * 4;
        const x0 = actI16[xOff];
        const x1 = actI16[xOff + 1];
        const x2 = actI16[xOff + 2];
        const x3 = actI16[xOff + 3];

        const packed = m.blockGainQ4[blkIdx];
        const g1 = packed & 0x0f;
        if (g1 !== 0) {
          const lOff = m.idx1[blkIdx] * 8;
          const da = lut[lOff] * x0 + lut[lOff + 1] * x1 + lut[lOff + 2] * x2 + lut[lOff + 3] * x3;
          const db = lut[lOff + 4] * x0 + lut[lOff + 5] * x1 + lut[lOff + 6] * x2 + lut[lOff + 7] * x3;
          const mul1 = g1 << 1;
          grpA4x = (grpA4x + da * mul1) | 0;
          grpB4x = (grpB4x + db * mul1) | 0;
        }

        if (m.levels === 2) {
          const g2 = (packed >> 4) & 0x0f;
          if (g2 !== 0) {
            const scale2 = m.shareHalf ? g1 : g2 << 1;
            if (scale2 !== 0) {
              const lOff = m.idx2[blkIdx] * 8;
              const da = lut[lOff] * x0 + lut[lOff + 1] * x1 + lut[lOff + 2] * x2 + lut[lOff + 3] * x3;
              const db = lut[lOff + 4] * x0 + lut[lOff + 5] * x1 + lut[lOff + 6] * x2 + lut[lOff + 7] * x3;
              grpA4x = (grpA4x + da * scale2) | 0;
              grpB4x = (grpB4x + db * scale2) | 0;
            }
          }
        }
      }

      const comb64 = BigInt(grpA4x) + ((BigInt(grpB4x) * phiBig) >> 15n);
      acc64 += BigInt(gScale) * comb64;
    }

    outI64[r] = acc64;
    outI32[r] = Number(BigInt.asIntN(32, acc64 >> shiftBig));
  }

  return { outI32, outI64 };
}

/**
 * Deterministic WO-04 parity digest over a packed Hopf 2I matrix. Any 1-byte tamper
 * in `idx1`, `idx2`, `blockGainQ4`, `gScaleU16`, or shape metadata flips the SHA-256 hash.
 */
export function computeHopf2IParityHash(m: Hopf2IPackedIntMatrix): string {
  const gScaleBytes = new Uint8Array(
    m.gScaleU16.buffer,
    m.gScaleU16.byteOffset,
    m.gScaleU16.byteLength
  );
  const headerLen = 20;
  const totalLen =
    headerLen + m.idx1.byteLength + m.idx2.byteLength + m.blockGainQ4.byteLength + gScaleBytes.byteLength;
  const buf = new Uint8Array(totalLen);
  const view = new DataView(buf.buffer);
  buf[0] = 0x48; // 'H'
  buf[1] = 0x32; // '2'
  buf[2] = 0x49; // 'I'
  buf[3] = 0x31; // '1'
  view.setUint32(4, m.rows, true);
  view.setUint32(8, m.cols, true);
  view.setUint32(12, m.groupBlocks, true);
  buf[16] = m.levels;
  buf[17] = m.shareHalf ? 1 : 0;
  buf[18] = 0;
  buf[19] = 0;

  let off = headerLen;
  buf.set(m.idx1, off);
  off += m.idx1.byteLength;
  buf.set(m.idx2, off);
  off += m.idx2.byteLength;
  buf.set(m.blockGainQ4, off);
  off += m.blockGainQ4.byteLength;
  buf.set(gScaleBytes, off);
  return sha256HexSyncV10(buf);
}

// ============================================================================
// Hand-assembled WebAssembly SIMD128 Kernel
// ============================================================================

function uleb(n: number): number[] {
  const out: number[] = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function sleb(n: number): number[] {
  const out: number[] = [];
  let v = n | 0;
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

function simdOp(opcode: number): number[] {
  return [0xfd, ...uleb(opcode)];
}

function buildHopf2ISimd128Wasm(): Uint8Array<ArrayBuffer> {
  const encStr = (s: string) => [s.length, ...Array.from(s).map((c) => c.charCodeAt(0))];

  // (i32 x 14) -> ()
  const type0 = [
    0x60,
    14,
    0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f,
    0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f,
    0,
  ];
  const typeSection = wasmSection(1, [1, ...type0]);

  const importSection = wasmSection(2, [
    1,
    ...encStr('env'),
    ...encStr('memory'),
    0x02,
    0x00,
    ...uleb(1),
  ]);

  const funcSection = wasmSection(3, [1, 0]);
  const exportSection = wasmSection(7, [
    1,
    ...encStr('hopf2i_matvec_simd128'),
    0x00,
    0,
  ]);

  const localGet = (i: number) => [0x20, ...uleb(i)];
  const localSet = (i: number) => [0x21, ...uleb(i)];
  const localTee = (i: number) => [0x22, ...uleb(i)];
  const i32Const = (v: number) => [0x41, ...sleb(v)];
  const i64Const = (v: number) => [0x42, ...sleb(v)];
  const i32Load8U = (offset = 0) => [0x2d, 0x00, ...uleb(offset)];
  const i32Load16U = (offset = 0) => [0x2f, 0x01, ...uleb(offset)];
  const i32Store = (align = 2, offset = 0) => [0x36, ...uleb(align), ...uleb(offset)];
  const i64Store = (align = 3, offset = 0) => [0x37, ...uleb(align), ...uleb(offset)];

  const v128Load = (align = 4, offset = 0) => [...simdOp(0x00), ...uleb(align), ...uleb(offset)];
  const v128Load8x8S = (align = 3, offset = 0) => [...simdOp(0x01), ...uleb(align), ...uleb(offset)];
  const i32x4Splat = () => simdOp(0x11);
  const i32x4Extract = (lane: number) => [...simdOp(0x1b), lane];
  const i32x4Add = () => simdOp(0xae);
  const i32x4Mul = () => simdOp(0xb5);
  const i32x4DotI16x8S = () => simdOp(0xba);

  // Parameters:
  // 0: lutPtr, 1: idx1Ptr, 2: idx2Ptr, 3: gainPtr, 4: gScalePtr, 5: actDupPtr, 6: outPtr
  // 7: rows, 8: blocksPerRow, 9: groupBlocks, 10: levels, 11: shareHalf, 12: outShift, 13: out64Ptr
  const L_r = 14;
  const L_br = 15;
  const L_brEnd = 16;
  const L_blkIdx = 17;
  const L_grpIdx = 18;
  const L_gScale = 19;
  const L_packed = 20;
  const L_g1 = 21;
  const L_g2 = 22;
  const L_scale2 = 23;
  const L_grpA4x = 24;
  const L_grpB4x = 25;
  const L_tmp = 26;
  const L_acc64 = 27;
  const L_comb64 = 28;
  const L_grpAccV = 29;
  const L_actV = 30;

  const funcBody: number[] = [
    3,
    13, 0x7f, // locals 14..26 (i32)
    2, 0x7e,  // locals 27..28 (i64)
    2, 0x7b,  // locals 29..30 (v128)

    // r = 0; blkIdx = 0; grpIdx = 0
    ...i32Const(0), ...localSet(L_r),
    ...i32Const(0), ...localSet(L_blkIdx),
    ...i32Const(0), ...localSet(L_grpIdx),

    0x02, 0x40, // block row_exit
      0x03, 0x40, // loop row_loop
        // if (r >= rows) br 1
        ...localGet(L_r), ...localGet(7), 0x4e, 0x0d, 1,

        ...i64Const(0), ...localSet(L_acc64),
        ...i32Const(0), ...localSet(L_br),

        0x02, 0x40, // block grp_exit
          0x03, 0x40, // loop grp_loop
            // if (br >= blocksPerRow) br 1
            ...localGet(L_br), ...localGet(8), 0x4e, 0x0d, 1,

            // brEnd = min(br + groupBlocks, blocksPerRow)
            ...localGet(L_br), ...localGet(9), 0x6a, ...localTee(L_brEnd),
            ...localGet(8), 0x4a, // i32.gt_s
            0x04, 0x40,
              ...localGet(8), ...localSet(L_brEnd),
            0x0b,

            // gScale = i32.load16_u(gScalePtr + (grpIdx << 1)); grpIdx++
            ...localGet(4), ...localGet(L_grpIdx), ...i32Const(1), 0x74, 0x6a,
            ...i32Load16U(0), ...localTee(L_gScale),
            ...localGet(L_grpIdx), ...i32Const(1), 0x6a, ...localSet(L_grpIdx),

            // if (gScale == 0) { blkIdx += brEnd - br; br = brEnd; } else { ... }
            0x45, // i32.eqz
            0x04, 0x40,
              ...localGet(L_blkIdx), ...localGet(L_brEnd), ...localGet(L_br), 0x6b, 0x6a, ...localSet(L_blkIdx),
              ...localGet(L_brEnd), ...localSet(L_br),
            0x05, // else
              ...i32Const(0), ...i32x4Splat(), ...localSet(L_grpAccV),

              0x02, 0x40, // block blk_exit
                0x03, 0x40, // loop blk_loop
                  // if (br >= brEnd) br 1
                  ...localGet(L_br), ...localGet(L_brEnd), 0x4e, 0x0d, 1,

                  // actV = v128.load(actDupPtr + (br << 4))
                  ...localGet(5), ...localGet(L_br), ...i32Const(4), 0x74, 0x6a,
                  ...v128Load(4, 0), ...localSet(L_actV),

                  // packed = i32.load8_u(gainPtr + blkIdx)
                  ...localGet(3), ...localGet(L_blkIdx), 0x6a, ...i32Load8U(0), ...localTee(L_packed),
                  ...i32Const(15), 0x71, ...localTee(L_g1),

                  // if (g1 != 0)
                  0x04, 0x40,
                    // w1 = v128.load8x8_s(lutPtr + (idx1[blkIdx] << 3))
                    ...localGet(0),
                    ...localGet(1), ...localGet(L_blkIdx), 0x6a, ...i32Load8U(0),
                    ...i32Const(3), 0x74, 0x6a,
                    ...v128Load8x8S(3, 0),
                    ...localGet(L_actV),
                    ...i32x4DotI16x8S(),
                    ...localGet(L_g1), ...i32Const(1), 0x74, ...i32x4Splat(),
                    ...i32x4Mul(),
                    ...localGet(L_grpAccV), ...i32x4Add(), ...localSet(L_grpAccV),
                  0x0b,

                  // if (levels == 2)
                  ...localGet(10), ...i32Const(2), 0x46, // i32.eq
                  0x04, 0x40,
                    ...localGet(L_packed), ...i32Const(4), 0x76, ...i32Const(15), 0x71, ...localTee(L_g2),
                    // if (g2 != 0)
                    0x04, 0x40,
                      // scale2 = shareHalf ? g1 : (g2 << 1)
                      ...localGet(L_g1),
                      ...localGet(L_g2), ...i32Const(1), 0x74,
                      ...localGet(11),
                      0x1b, // select
                      ...localTee(L_scale2),
                      0x04, 0x40,
                        ...localGet(0),
                        ...localGet(2), ...localGet(L_blkIdx), 0x6a, ...i32Load8U(0),
                        ...i32Const(3), 0x74, 0x6a,
                        ...v128Load8x8S(3, 0),
                        ...localGet(L_actV),
                        ...i32x4DotI16x8S(),
                        ...localGet(L_scale2), ...i32x4Splat(),
                        ...i32x4Mul(),
                        ...localGet(L_grpAccV), ...i32x4Add(), ...localSet(L_grpAccV),
                      0x0b,
                    0x0b,
                  0x0b,

                  ...localGet(L_br), ...i32Const(1), 0x6a, ...localSet(L_br),
                  ...localGet(L_blkIdx), ...i32Const(1), 0x6a, ...localSet(L_blkIdx),
                  0x0c, 0, // continue blk_loop
                0x0b,
              0x0b,

              // grpA4x = lane0 + lane1; grpB4x = lane2 + lane3
              ...localGet(L_grpAccV), ...i32x4Extract(0),
              ...localGet(L_grpAccV), ...i32x4Extract(1), 0x6a,
              ...localSet(L_grpA4x),
              ...localGet(L_grpAccV), ...i32x4Extract(2),
              ...localGet(L_grpAccV), ...i32x4Extract(3), 0x6a,
              ...localSet(L_grpB4x),

              // comb64 = i64(grpA4x) + ((i64(grpB4x) * 53020i64) >> 15i64)
              ...localGet(L_grpA4x), 0xac,
              ...localGet(L_grpB4x), 0xac,
              ...i64Const(HOPF2I_PHI_Q15), 0x7e,
              ...i64Const(15), 0x87,
              0x7c,
              ...localSet(L_comb64),

              // acc64 += i64(gScale) * comb64
              ...localGet(L_acc64),
              ...localGet(L_gScale), 0xac,
              ...localGet(L_comb64),
              0x7e, 0x7c,
              ...localSet(L_acc64),
            0x0b,

            0x0c, 0, // continue grp_loop
          0x0b,
        0x0b,

        // outPtr[r] = i32.wrap_i64(acc64 >> i64(outShift))
        ...localGet(6), ...localGet(L_r), ...i32Const(2), 0x74, 0x6a,
        ...localGet(L_acc64), ...localGet(12), 0xad, 0x87, 0xa7,
        ...i32Store(2, 0),

        // if (out64Ptr != 0) out64Ptr[r] = acc64
        ...localGet(13),
        0x04, 0x40,
          ...localGet(13), ...localGet(L_r), ...i32Const(3), 0x74, 0x6a,
          ...localGet(L_acc64),
          ...i64Store(3, 0),
        0x0b,

        ...localGet(L_r), ...i32Const(1), 0x6a, ...localSet(L_r),
        0x0c, 0, // continue row_loop
      0x0b,
    0x0b,
    0x0b, // end func
  ];

  const codeSection = wasmSection(10, [1, ...uleb(funcBody.length), ...funcBody]);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSection,
    ...importSection,
    ...funcSection,
    ...exportSection,
    ...codeSection,
  ]);
}

let cachedHopf2IWasmModule: WebAssembly.Module | null = null;

function getCompiledHopf2IWasmModule(): WebAssembly.Module {
  if (!cachedHopf2IWasmModule) {
    cachedHopf2IWasmModule = new WebAssembly.Module(buildHopf2ISimd128Wasm());
  }
  return cachedHopf2IWasmModule;
}

interface Hopf2IWasmExports {
  hopf2i_matvec_simd128(
    lutPtr: number,
    idx1Ptr: number,
    idx2Ptr: number,
    gainPtr: number,
    gScalePtr: number,
    actDupPtr: number,
    outPtr: number,
    rows: number,
    blocksPerRow: number,
    groupBlocks: number,
    levels: number,
    shareHalf: number,
    outShift: number,
    out64Ptr: number
  ): void;
}

function align64(n: number): number {
  return (n + 63) & ~63;
}

/**
 * Page-aligned WASM SIMD128 arena for Hopf 2I (`Z[φ]`) linear layers.
 * Stores packed `idx1`, `idx2`, `blockGainQ4`, and `gScaleU16` directly and
 * executes exact add-only `Z[φ]` SIMD128 integer matvec with `i64` group totals.
 */
export class WasmSimd128Hopf2IEngine {
  readonly memory: WebAssembly.Memory;
  readonly exports: Hopf2IWasmExports;
  readonly lutPtr: number;
  readonly actDupPtr: number;
  readonly outPtr: number;
  readonly out64Ptr: number;
  readonly idx1BasePtr: number;
  readonly idx2BasePtr: number;
  readonly gainBasePtr: number;
  readonly gScaleBasePtr: number;
  readonly maxRows: number;
  readonly maxCols: number;
  private actDupView: Int16Array;
  private outView: Int32Array;
  private out64View: BigInt64Array;
  private handles: Hopf2IWasmMatrixHandle[] = [];

  constructor(matrices: Hopf2IPackedIntMatrix[], maxRows?: number, maxCols?: number) {
    let totalBlocks = 0;
    let totalGroups = 0;
    let inferredMaxRows = 64;
    let inferredMaxCols = 64;
    for (const m of matrices) {
      totalBlocks += m.idx1.length;
      totalGroups += m.gScaleU16.length;
      if (m.rows > inferredMaxRows) inferredMaxRows = m.rows;
      if (m.cols > inferredMaxCols) inferredMaxCols = m.cols;
    }
    this.maxRows = Math.max(maxRows ?? inferredMaxRows, inferredMaxRows);
    this.maxCols = Math.max(maxCols ?? inferredMaxCols, inferredMaxCols);

    const maxBlocksPerRow = Math.ceil(this.maxCols / 4);
    this.lutPtr = 0; // 1024 bytes (128 * 8)
    this.actDupPtr = 4096; // 16-byte aligned duplicated i16 activations
    this.outPtr = align64(this.actDupPtr + maxBlocksPerRow * 16);
    this.out64Ptr = align64(this.outPtr + this.maxRows * 4);
    this.idx1BasePtr = align64(this.out64Ptr + this.maxRows * 8);
    this.idx2BasePtr = align64(this.idx1BasePtr + totalBlocks);
    this.gainBasePtr = align64(this.idx2BasePtr + totalBlocks);
    this.gScaleBasePtr = align64(this.gainBasePtr + totalBlocks);

    const totalBytes = align64(this.gScaleBasePtr + totalGroups * 2 + 4096);
    const pages = Math.max(1, Math.ceil(totalBytes / 65536));
    this.memory = new WebAssembly.Memory({ initial: pages });
    const inst = new WebAssembly.Instance(getCompiledHopf2IWasmModule(), {
      env: { memory: this.memory },
    });
    this.exports = inst.exports as unknown as Hopf2IWasmExports;

    const i8 = new Int8Array(this.memory.buffer);
    const u8 = new Uint8Array(this.memory.buffer);
    const u16 = new Uint16Array(this.memory.buffer);
    i8.set(getHopf2ILut8(), this.lutPtr);

    let blkCursor = 0;
    let grpCursor = 0;
    for (const m of matrices) {
      u8.set(m.idx1, this.idx1BasePtr + blkCursor);
      u8.set(m.idx2, this.idx2BasePtr + blkCursor);
      u8.set(m.blockGainQ4, this.gainBasePtr + blkCursor);
      u16.set(m.gScaleU16, (this.gScaleBasePtr >>> 1) + grpCursor);
      this.handles.push({
        blockOffset: blkCursor,
        groupOffset: grpCursor,
        rows: m.rows,
        cols: m.cols,
        blocksPerRow: m.cols / 4,
        groupBlocks: m.groupBlocks,
        levels: m.levels,
        shareHalf: m.shareHalf,
        scaleNorm: m.scaleNorm,
      });
      blkCursor += m.idx1.length;
      grpCursor += m.gScaleU16.length;
    }

    this.actDupView = new Int16Array(this.memory.buffer, this.actDupPtr, maxBlocksPerRow * 8);
    this.outView = new Int32Array(this.memory.buffer, this.outPtr, this.maxRows);
    this.out64View = new BigInt64Array(this.memory.buffer, this.out64Ptr, this.maxRows);
  }

  static fromMatrix(m: Hopf2IPackedIntMatrix): WasmSimd128Hopf2IEngine {
    return new WasmSimd128Hopf2IEngine([m], m.rows, m.cols);
  }

  getHandle(matrixIndex = 0): Hopf2IWasmMatrixHandle {
    const h = this.handles[matrixIndex];
    if (!h) throw new Error(`Missing Hopf2I matrix handle at index ${matrixIndex}`);
    return h;
  }

  private stageDuplicatedActivation(actI16: Int16Array, blocksPerRow: number): void {
    const dst = this.actDupView;
    for (let br = 0; br < blocksPerRow; br++) {
      const s = br * 4;
      const d = br * 8;
      const x0 = actI16[s];
      const x1 = actI16[s + 1];
      const x2 = actI16[s + 2];
      const x3 = actI16[s + 3];
      dst[d] = x0;
      dst[d + 1] = x1;
      dst[d + 2] = x2;
      dst[d + 3] = x3;
      dst[d + 4] = x0;
      dst[d + 5] = x1;
      dst[d + 6] = x2;
      dst[d + 7] = x3;
    }
  }

  matvec(
    matrixIndex: number,
    actI16: Int16Array,
    outShift = 15,
    outI32?: Int32Array
  ): Int32Array {
    const h = this.getHandle(matrixIndex);
    if (actI16.length < h.cols) {
      throw new Error(`Expected activation length >= ${h.cols}, got ${actI16.length}`);
    }
    this.stageDuplicatedActivation(actI16, h.blocksPerRow);
    this.exports.hopf2i_matvec_simd128(
      this.lutPtr,
      this.idx1BasePtr + h.blockOffset,
      this.idx2BasePtr + h.blockOffset,
      this.gainBasePtr + h.blockOffset,
      this.gScaleBasePtr + h.groupOffset * 2,
      this.actDupPtr,
      this.outPtr,
      h.rows,
      h.blocksPerRow,
      h.groupBlocks,
      h.levels,
      h.shareHalf ? 1 : 0,
      outShift | 0,
      0
    );
    const target = outI32 ?? new Int32Array(h.rows);
    target.set(this.outView.subarray(0, h.rows), 0);
    return target;
  }

  matvecInt64(
    matrixIndex: number,
    actI16: Int16Array,
    outShift = 15
  ): { outI32: Int32Array; outI64: BigInt64Array } {
    const h = this.getHandle(matrixIndex);
    if (actI16.length < h.cols) {
      throw new Error(`Expected activation length >= ${h.cols}, got ${actI16.length}`);
    }
    this.stageDuplicatedActivation(actI16, h.blocksPerRow);
    this.exports.hopf2i_matvec_simd128(
      this.lutPtr,
      this.idx1BasePtr + h.blockOffset,
      this.idx2BasePtr + h.blockOffset,
      this.gainBasePtr + h.blockOffset,
      this.gScaleBasePtr + h.groupOffset * 2,
      this.actDupPtr,
      this.outPtr,
      h.rows,
      h.blocksPerRow,
      h.groupBlocks,
      h.levels,
      h.shareHalf ? 1 : 0,
      outShift | 0,
      this.out64Ptr
    );
    const outI32 = new Int32Array(h.rows);
    const outI64 = new BigInt64Array(h.rows);
    outI32.set(this.outView.subarray(0, h.rows), 0);
    outI64.set(this.out64View.subarray(0, h.rows), 0);
    return { outI32, outI64 };
  }

  matvecFloat64(matrixIndex: number, actI16: Int16Array): Float64Array {
    const h = this.getHandle(matrixIndex);
    const { outI64 } = this.matvecInt64(matrixIndex, actI16, 15);
    const out = new Float64Array(h.rows);
    const invNorm = 1 / (4 * h.scaleNorm);
    for (let r = 0; r < h.rows; r++) {
      out[r] = Number(outI64[r]) * invNorm;
    }
    return out;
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

/**
 * Benchmarks WASM SIMD128 Hopf 2I matvec against the JS BigInt integer reference
 * on a deterministic matrix of shape `(rows x cols)` and confirms bit-exact parity.
 */
export function benchmarkHopf2IWasmVsScalar(
  rows = 256,
  cols = 512,
  iters = 10
): {
  rows: number;
  cols: number;
  wasmMs: number;
  scalarBigIntMs: number;
  speedup: number;
  bitExact: boolean;
} {
  const rng = mulberry32(0x48324901);
  const w = new Float32Array(rows * cols);
  for (let i = 0; i < w.length; i++) w[i] = (rng() * 2 - 1) * 0.5;
  const x = new Int16Array(cols);
  for (let i = 0; i < cols; i++) x[i] = ((rng() * 1024) | 0) - 512;

  const q = quantizeMatrixHopf2I(w, rows, cols, 2, { shareLevel2HalfScale: true });
  const packed = packHopf2IMatrixForWasm(q, true);
  const engine = WasmSimd128Hopf2IEngine.fromMatrix(packed);
  const wasmOut = new Int32Array(rows);

  // Warmup
  engine.matvec(0, x, 15, wasmOut);
  const ref = matvecHopf2IIntegerRef(packed, x, 15);
  let bitExact = true;
  for (let r = 0; r < rows; r++) {
    if (wasmOut[r] !== ref.outI32[r]) {
      bitExact = false;
      break;
    }
  }

  const tW0 = performance.now();
  for (let i = 0; i < iters; i++) engine.matvec(0, x, 15, wasmOut);
  const wasmMs = Math.max(0.001, performance.now() - tW0);

  const tS0 = performance.now();
  for (let i = 0; i < iters; i++) matvecHopf2IIntegerRef(packed, x, 15);
  const scalarBigIntMs = Math.max(0.001, performance.now() - tS0);

  return {
    rows,
    cols,
    wasmMs: Number(wasmMs.toFixed(3)),
    scalarBigIntMs: Number(scalarBigIntMs.toFixed(3)),
    speedup: Number((scalarBigIntMs / wasmMs).toFixed(2)),
    bitExact,
  };
}
