/**
 * Unified Full-Model WebAssembly SIMD128 Engine for UORL v8 and UORL v10.
 *
 * Moves the ENTIRE token forward step (zero JS BigInt, zero JS matvec loops,
 * zero JS<->WASM per-layer copies) into one 4096-byte-aligned WebAssembly
 * SIMD128 linear memory arena:
 *  - Centered Reciprocal RMSNorm (exact i64 Newton-Raphson isqrt)
 *  - 3-plane signed INT4 & unsigned UINT4 bit-plane encoders
 *  - SIMD128 `i8x16.popcnt` + `i16x8.extadd_pairwise_i8x16_s` ternary bit-plane
 *    matvecs (wAttnQ, wAttnK, wAttnV, wGate, sharedUp, sharedDown, v8 experts,
 *    roProj, and fused vocabRows argmax with optional repetition penalty)
 *  - Native i32/i64 S^3 quaternion rotor, Hopf S^3 -> S^2 x S^1, L=4 Spherical
 *    Harmonics, 4-tap shift-conv, and 8-mode bounded Gated Delta-Rule memory
 *  - SIMD128 `v128.load8x8_s` + `i32x4.dot_i16x8_s` + native i64 E8 group-64
 *    two-level share-half routed expert matvecs (v10)
 *
 * All model weight TypedArrays are backed directly by views into the WASM
 * linear memory arena (single copy in RAM, zero duplication, live mutation-safe).
 * Output is 100% bit-identical to GPU, Rust CPU, and scalar JS BigInt reference.
 */

import {
  type E8WasmSimdLike,
  HOPF2I_ZPHI_PHI_Q15,
  S3_PRIMARY_Q30_ONE,
  UORL_V10_VERSION,
  UORL_V10_WEIGHT_CODE_E8,
  UORL_V10_WEIGHT_CODE_HOPF2I_HAM2,
  UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4,
  type UorlCsrReadoutConfig,
  type UorlMtpConfig,
  type UorlV10ExpertSection,
  B4_PERM_FLAT_U8,
  align4096,
  getE8DoubledRootTable241,
  getHopf2IZPhiTables,
  getS3PrimaryTables,
} from './uorlV10E8.ts';

// Minimal structural interfaces to avoid circular imports with uorLutLoader.ts
export interface WasmBitPlaneMatrixLike {
  readonly rows: number;
  readonly cols: number;
  readonly wordsPerRow: number;
  posU32: Uint32Array;
  negU32: Uint32Array;
  rowScaleQ15: Int16Array;
}

export interface WasmBlockLike {
  wConv: Int16Array;
  wRotor: Int16Array;
  wShK: Int16Array;
  wShQ: Int16Array;
  wShOut: Int16Array;
  routerBias: Int16Array;
  wAttnQ: WasmBitPlaneMatrixLike;
  wAttnK: WasmBitPlaneMatrixLike;
  wAttnV?: WasmBitPlaneMatrixLike;
  wGate?: WasmBitPlaneMatrixLike;
  sharedUp: WasmBitPlaneMatrixLike;
  sharedDown: WasmBitPlaneMatrixLike;
  expertsUp: WasmBitPlaneMatrixLike[];
  expertsDown: WasmBitPlaneMatrixLike[];
}

export interface WasmStage3BConfigLike {
  readonly nLow: number;
  readonly nUp: number;
  readonly nPost: number;
  readonly stride: number;
  wUpInjQ10: Int16Array;
}

export interface WasmS3PrimaryBlockConfigLike {
  wRotorQ15: Int16Array;
  omegaHeadQ15: Int16Array;
  classTableQ10: Int16Array;
  gateS3Q10: Int16Array;
}

export interface WasmS3PrimaryConfigLike {
  readonly version: number;
  readonly window: number;
  readonly lMax: number;
  readonly couplingKQ15: number;
  readonly blocks: WasmS3PrimaryBlockConfigLike[];
}

export interface WasmS3PrimaryBlockStateLike {
  readonly numHeads: number;
  readonly dHead: number;
  tokPos: number;
  chunkPrefix: Int32Array;
  qLocal: Int32Array;
  histKIdx: Uint8Array;
  histKGain: Int32Array;
  histVQ8: Int16Array;
}

export interface WasmTile4CodebooksLike {
  readonly version: number;
  readonly kTiles: number;
  upCbI8: Int8Array[];
  downCbI8: Int8Array[];
}

export interface WasmMoE2I2IBlockConfigLike {
  readonly roDim: number;
  wR1Q12: Int16Array;
  wR2Q12: Int16Array;
  b1Q12: Int32Array;
  b2Q12: Int32Array;
}

export interface WasmMoE2I2IConfigLike {
  readonly version: number;
  readonly roDim: number;
  readonly microInter: number;
  readonly cBaseQ15: number;
  readonly cDeltaQ15: number;
  readonly blocks: WasmMoE2I2IBlockConfigLike[];
}

export interface WasmFullModelLike {
  readonly header: {
    readonly version: number;
    readonly numBlocks: number;
    readonly dModel: number;
    readonly expertInter: number;
    readonly sharedInter: number;
    readonly numExperts: number;
    readonly numHeads: number;
    readonly vocabSize: number;
    readonly roDim: number;
    readonly shModes: number;
  };
  readonly memMode?: number;
  embedQ8: Int16Array;
  blocks: WasmBlockLike[];
  roProj: WasmBitPlaneMatrixLike;
  vocabRows: WasmBitPlaneMatrixLike;
  vocabBiasQ8: Int16Array;
  v10Experts?: UorlV10ExpertSection;
  stage3b?: WasmStage3BConfigLike;
  s3Primary?: WasmS3PrimaryConfigLike;
  tile4Codebooks?: WasmTile4CodebooksLike;
  moe2i2i?: WasmMoE2I2IConfigLike;
  csrReadout?: UorlCsrReadoutConfig;
  mtp?: UorlMtpConfig;
}

export interface WasmRuntimeStateLike {
  s3States: Int32Array[];
  cl06Frames: Uint8Array;
  convHist: Int32Array[];
  harmonicMem: Int32Array[];
  carrier: Int32Array;
  normed: Int32Array;
  prevKHat?: BigInt64Array[];
  lastHeadBetaQ8?: Int16Array;
  lastHeadMemRms?: Float32Array;
  s3bTokPos?: number;
  s3bChunkAccum?: BigInt64Array;
  s3bPrevUp?: Int32Array;
  s3PrimaryStates?: WasmS3PrimaryBlockStateLike[];
}

// ============================================================================
// 1. WASM BINARY ASSEMBLER HELPERS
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

function sleb32(n: number): number[] {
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

function sleb64(n: bigint): number[] {
  const out: number[] = [];
  let v = n;
  let more = true;
  while (more) {
    let b = Number(v & 0x7fn);
    v >>= 7n;
    if ((v === 0n && (b & 0x40) === 0) || (v === -1n && (b & 0x40) !== 0)) {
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

/** 736 B SIMD128 LUT for Tile4 B_4: [b4Perm(96 B), permMask16(384 B), signVecI16x8(256 B)]. */
const B4_SIMD_LUT_BYTES = 96 + 24 * 16 + 16 * 16;

function buildB4SimdLut(): Uint8Array {
  const out = new Uint8Array(B4_SIMD_LUT_BYTES);
  out.set(B4_PERM_FLAT_U8, 0);
  // permMask16[perm_id * 16 + r*4 + c] = r*4 + B4_PERM[perm_id][c]
  for (let p = 0; p < 24; p++) {
    const dst = 96 + p * 16;
    const p0 = B4_PERM_FLAT_U8[p * 4 + 0];
    const p1 = B4_PERM_FLAT_U8[p * 4 + 1];
    const p2 = B4_PERM_FLAT_U8[p * 4 + 2];
    const p3 = B4_PERM_FLAT_U8[p * 4 + 3];
    for (let r = 0; r < 4; r++) {
      const rb = r * 4;
      out[dst + rb + 0] = rb + p0;
      out[dst + rb + 1] = rb + p1;
      out[dst + rb + 2] = rb + p2;
      out[dst + rb + 3] = rb + p3;
    }
  }
  // signVecI16x8[sign_mask][0..8] = [s0,s1,s2,s3, s0,s1,s2,s3]
  const signI16 = new Int16Array(out.buffer, 480, 16 * 8);
  for (let sm = 0; sm < 16; sm++) {
    const dst = sm * 8;
    for (let c = 0; c < 4; c++) {
      const s = (sm & (1 << c)) !== 0 ? -1 : 1;
      signI16[dst + c] = s;
      signI16[dst + 4 + c] = s;
    }
  }
  return out;
}

const B4_SIMD_LUT = buildB4SimdLut();

/**
 * Precompute L1-resident cbScaled[q][tid][k] = trunc((q * clamp(cb[tid][k], -127, 127)) / 8).
 * Exactness: canonical cb ∈ [-127,127], q ∈ 0..7, s ∈ {+1,-1} => trunc(q*s*cb/8) === s*trunc(q*cb/8).
 */
function buildTile4CbScaled(cbI8: Int8Array, kTiles: number): Int8Array {
  const tileBytes = kTiles * 16;
  const out = new Int8Array(8 * tileBytes);
  for (let q = 1; q < 8; q++) {
    const qBase = q * tileBytes;
    for (let i = 0; i < tileBytes; i++) {
      let v = cbI8[i];
      if (v < -127) v = -127;
      else if (v > 127) v = 127;
      out[qBase + i] = Math.trunc((q * v) / 8);
    }
  }
  return out;
}

// ============================================================================
// 2. UNIFIED FULL-MODEL WASM SIMD128 MODULE BUILDER
// ============================================================================

function buildFullUorlSimd128Wasm(): Uint8Array<ArrayBuffer> {
  const encStr = (s: string) => [s.length, ...Array.from(s).map((c) => c.charCodeAt(0))];
  const I32 = 0x7f;
  const I64 = 0x7e;
  const V128 = 0x7b;

  const localGet = (i: number) => [0x20, ...uleb(i)];
  const localSet = (i: number) => [0x21, ...uleb(i)];
  const localTee = (i: number) => [0x22, ...uleb(i)];
  const i32Const = (v: number) => [0x41, ...sleb32(v)];
  const i64Const = (v: number | bigint) => [0x42, ...sleb64(typeof v === 'bigint' ? v : BigInt(v))];
  const callFn = (idx: number) => [0x10, ...uleb(idx)];

  const i32Load = (offset = 0) => [0x28, 0x02, ...uleb(offset)];
  const i64Load = (offset = 0) => [0x29, 0x03, ...uleb(offset)];
  const i32Load8S = (offset = 0) => [0x2c, 0x00, ...uleb(offset)];
  const i32Load8U = (offset = 0) => [0x2d, 0x00, ...uleb(offset)];
  const i32Load16S = (offset = 0) => [0x2e, 0x01, ...uleb(offset)];
  const i32Load16U = (offset = 0) => [0x2f, 0x01, ...uleb(offset)];
  const i32Store = (offset = 0) => [0x36, 0x02, ...uleb(offset)];
  const i64Store = (offset = 0) => [0x37, 0x03, ...uleb(offset)];
  const i32Store8 = (offset = 0) => [0x3a, 0x00, ...uleb(offset)];
  const i32Store16 = (offset = 0) => [0x3b, 0x01, ...uleb(offset)];

  const v128Load = (align = 2, offset = 0) => [...simdOp(0x00), ...uleb(align), ...uleb(offset)];
  const v128Load8x8S = (align = 3, offset = 0) => [...simdOp(0x01), ...uleb(align), ...uleb(offset)];
  const v128Load64Splat = (align = 3, offset = 0) => [...simdOp(0x0a), ...uleb(align), ...uleb(offset)];
  const v128ConstI32x4 = (a: number, b: number, c: number, d: number): number[] => {
    const buf = new ArrayBuffer(16);
    const dv = new DataView(buf);
    dv.setInt32(0, a, true);
    dv.setInt32(4, b, true);
    dv.setInt32(8, c, true);
    dv.setInt32(12, d, true);
    return [...simdOp(0x0c), ...new Uint8Array(buf)];
  };
  const i8x16ShuffleI32x4 = (l0: number, l1: number, l2: number, l3: number): number[] => [
    ...simdOp(0x0d),
    l0 * 4, l0 * 4 + 1, l0 * 4 + 2, l0 * 4 + 3,
    l1 * 4, l1 * 4 + 1, l1 * 4 + 2, l1 * 4 + 3,
    l2 * 4, l2 * 4 + 1, l2 * 4 + 2, l2 * 4 + 3,
    l3 * 4, l3 * 4 + 1, l3 * 4 + 2, l3 * 4 + 3,
  ];
  const i8x16Swizzle = () => simdOp(0x0e);
  const i16x8Splat = () => simdOp(0x10);
  const i32x4Splat = () => simdOp(0x11);
  const i32x4Extract = (lane: number) => [...simdOp(0x1b), lane];
  const v128And = () => simdOp(0x4e);
  const v128Load32Zero = (align = 2, offset = 0) => [...simdOp(0x5c), ...uleb(align), ...uleb(offset)];
  const i8x16Popcnt = () => simdOp(0x62);
  const i16x8ExtAddS = () => simdOp(0x7c); // i16x8.extadd_pairwise_i8x16_s
  const i32x4ExtAddS = () => simdOp(0x7e); // i32x4.extadd_pairwise_i16x8_s
  const i16x8ExtendLowI8x16S = () => simdOp(0x87);
  const i16x8ExtendHighI8x16S = () => simdOp(0x88);
  const i16x8Add = () => simdOp(0x8e);
  const i16x8Sub = () => simdOp(0x91);
  const i16x8Mul = () => simdOp(0x95);
  const i32x4ExtendLowI16x8S = () => simdOp(0xa7);
  const i32x4Add = () => simdOp(0xae);
  const i32x4Sub = () => simdOp(0xb1);
  const i32x4Mul = () => simdOp(0xb5);
  const i32x4DotI16x8S = () => simdOp(0xba);

  // Clamp i64 on stack to [lo, hi] and wrap to i32 (uses scratch i64 local)
  const clampI64ToI32 = (tmp64: number, lo: number, hi: number): number[] => [
    ...localTee(tmp64),
    ...i64Const(lo),
    0x53, // i64.lt_s
    0x04, I32,
      ...i32Const(lo),
    0x05,
      ...localGet(tmp64),
      ...i64Const(hi),
      0x55, // i64.gt_s
      0x04, I32,
        ...i32Const(hi),
      0x05,
        ...localGet(tmp64),
        0xa7, // i32.wrap_i64
      0x0b,
    0x0b,
  ];

  // Clamp i64 on stack to [lo, hi] as i64 (uses scratch i64 local)
  const clampI64 = (tmp64: number, lo: number, hi: number): number[] => [
    ...localTee(tmp64),
    ...i64Const(lo),
    0x53, // i64.lt_s
    0x04, I64,
      ...i64Const(lo),
    0x05,
      ...localGet(tmp64),
      ...i64Const(hi),
      0x55, // i64.gt_s
      0x04, I64,
        ...i64Const(hi),
      0x05,
        ...localGet(tmp64),
      0x0b,
    0x0b,
  ];

  // Function indices:
  const FN_ISQRT64 = 0;             // (i64) -> i64
  const FN_RMSNORM = 1;             // (xPtr, outPtr, n) -> ()
  const FN_ENCODE_INT4 = 2;         // (actPtr, len, posPtr, negPtr, actI16Ptr, bytesPerRow) -> ()
  const FN_ENCODE_UINT4 = 3;        // (actPtr, len, posPtr, bytesPerRow) -> ()
  const FN_MATVEC_INT4 = 4;         // (posPtr, negPtr, scalePtr, biasPtr, actPosPtr, actNegPtr, outPtr, rows, bytesPerRow, shift, mode) -> ()
  const FN_MATVEC_UINT4_ACCUM = 5;  // (posPtr, negPtr, scalePtr, actPosPtr, outPtr, rows, bytesPerRow, shift, wQ15) -> ()
  const FN_VOCAB_ARGMAX_INT4 = 6;   // (posPtr, negPtr, scalePtr, biasPtr, actPosPtr, actNegPtr, penaltyPtr, vocab, bytesPerRow) -> i32
  const FN_E8_UP = 7;               // (rootPtr, iPtr, qPtr, gPtr, actPtr, outPtr, rows, groupsPerRow) -> ()
  const FN_E8_DOWN_ACCUM = 8;       // (rootPtr, iPtr, qPtr, gPtr, actPtr, outPtr, rows, groupsPerRow, wQ15) -> ()
  const FN_EVAL_SH_L4 = 9;          // (bx, by, bz, outPtr) -> ()
  const FN_HOPF_STEP = 10;          // (modelDescPtr, blkDescPtr, stateDescPtr, blockIdx) -> ()
  const FN_RUN_BLOCK_RANGE = 11;    // (modelDescPtr, stateDescPtr, bStart, bEnd) -> ()
  const FN_FORWARD_STEP = 12;       // (modelDescPtr, stateDescPtr, tokenId, penaltyPtr) -> i32
  const FN_CAYLEY_S3_Q30 = 13;      // (v0, v1, v2, outPtr) -> ()
  const FN_ISQRT_NORM_S3_Q30 = 14;  // (p0, p1, p2, p3, outPtr) -> ()
  const FN_S3_PRIMARY_STEP = 15;    // (modelDescPtr, blkDescPtr, stateDescPtr, blockIdx) -> ()
  const FN_HAM2_UP = 16;            // (zaPtr, zbPtr, iPtr, qPtr, gPtr, actPtr, outPtr, rows, gCols) -> ()
  const FN_HAM2_DOWN_ACCUM = 17;    // (zaPtr, zbPtr, iPtr, qPtr, gPtr, actPtr, outPtr, rows, gCols, wQ15) -> ()
  const FN_TILE4_MATVEC_ACC = 18;   // (b4PermPtr, cbPtr, iPtr, qPtr, gPtr, actI32Ptr, outPtr, rows, gCols, mode, wQ15) -> ()
  const FN_MOE_2I2I_STEP = 19;      // (modelDescPtr, blkDescPtr, stateDescPtr, blockIdx) -> ()
  const FN_TILE4_MATVEC_SIMD = 20;  // (b4LutPtr, cbScaledPtr, kTiles, iPtr, qPtr, gPtr, actI16Ptr, outPtr, rows, gCols, mode, wQ15) -> ()
  const FN_CSR_ARGMAX_VOCAB = 21;   // (modelDescPtr, stateDescPtr, vPos, vNeg, vScale, vBias, roPos, roNeg, vocab, roBytes) -> i32
  const FN_MTP_DRAFT_STEP = 22;     // (modelDescPtr, stateDescPtr, outDraftPtr) -> i32

  const mkType = (params: number[], results: number[]) => [
    0x60,
    ...uleb(params.length),
    ...params,
    ...uleb(results.length),
    ...results,
  ];

  const types = [
    mkType([I64], [I64]),                                                            // 0: isqrt64
    mkType([I32, I32, I32], []),                                                     // 1: rmsnorm
    mkType([I32, I32, I32, I32, I32, I32], []),                                      // 2: encode_int4
    mkType([I32, I32, I32, I32], []),                                                // 3: encode_uint4
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32], []),             // 4: matvec_int4
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32], []),                       // 5: matvec_uint4_accum
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32], [I32]),                    // 6: vocab_argmax_int4
    mkType([I32, I32, I32, I32, I32, I32, I32, I32], []),                            // 7: e8_up
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32], []),                       // 8: e8_down_accum
    mkType([I32, I32, I32, I32], []),                                                // 9: eval_sh_l4
    mkType([I32, I32, I32, I32], []),                                                // 10: hopf_step
    mkType([I32, I32, I32, I32], []),                                                // 11: run_block_range
    mkType([I32, I32, I32, I32], [I32]),                                             // 12: forward_step
    mkType([I32, I32, I32, I32], []),                                                // 13: cayley_s3_q30
    mkType([I64, I64, I64, I64, I32], []),                                           // 14: isqrt_norm_s3_q30
    mkType([I32, I32, I32, I32], []),                                                // 15: s3_primary_step
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32], []),                       // 16: ham2_up
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32], []),                  // 17: ham2_down_accum
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32], []),             // 18: tile4_matvec_acc
    mkType([I32, I32, I32, I32], []),                                                // 19: moe_2i2i_step
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32], []),        // 20: tile4_matvec_simd
    mkType([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32], [I32]),               // 21: csr_argmax_vocab
    mkType([I32, I32, I32], [I32]),                                                  // 22: mtp_draft_step
  ];
  const typeSection = wasmSection(1, [types.length, ...types.flat()]);

  const importSection = wasmSection(2, [
    1,
    ...encStr('env'),
    ...encStr('memory'),
    0x02,
    0x00,
    ...uleb(1),
  ]);

  const funcSection = wasmSection(3, [
    23, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
  ]);

  const exportSection = wasmSection(7, [
    10,
    ...encStr('forward_step_full'),
    0x00,
    FN_FORWARD_STEP,
    ...encStr('e8_matvec_up_simd128'),
    0x00,
    FN_E8_UP,
    ...encStr('e8_matvec_down_accum_simd128'),
    0x00,
    FN_E8_DOWN_ACCUM,
    ...encStr('s3_primary_step_wasm'),
    0x00,
    FN_S3_PRIMARY_STEP,
    ...encStr('ham2_matvec_up_wasm'),
    0x00,
    FN_HAM2_UP,
    ...encStr('ham2_matvec_down_accum_wasm'),
    0x00,
    FN_HAM2_DOWN_ACCUM,
    ...encStr('tile4_matvec_acc_wasm'),
    0x00,
    FN_TILE4_MATVEC_ACC,
    ...encStr('moe_2i2i_step_wasm'),
    0x00,
    FN_MOE_2I2I_STEP,
    ...encStr('tile4_matvec_simd_wasm'),
    0x00,
    FN_TILE4_MATVEC_SIMD,
    ...encStr('mtp_draft_step_wasm'),
    0x00,
    FN_MTP_DRAFT_STEP,
  ]);

  const wrapBody = (code: number[]) => [...uleb(code.length), ...code];

  // --------------------------------------------------------------------------
  // FN 0: isqrt64(n: i64) -> i64
  // --------------------------------------------------------------------------
  const fnIsqrt64 = wrapBody([
    1, 2, I64, // L1=x, L2=next
    ...localGet(0), ...i64Const(2), 0x54, // i64.lt_u
    0x04, 0x40,
      ...localGet(0), 0x0f, // return n
    0x0b,
    // x = 1 << ((64 - clz(n) + 1) >> 1)
    ...i64Const(1),
    ...i64Const(65), ...localGet(0), 0x79, 0x7d, // 65 - clz(n)
    ...i64Const(1), 0x88, // i64.shr_u
    0x86, // i64.shl
    ...localSet(1),
    0x02, 0x40,
      0x03, 0x40,
        // next = (x + n / x) >> 1
        ...localGet(1), ...localGet(0), ...localGet(1), 0x80, 0x7c, // x + div_u(n, x)
        ...i64Const(1), 0x88,
        ...localTee(2),
        ...localGet(1),
        0x5a, // i64.ge_u
        0x0d, 1, // break
        ...localGet(2), ...localSet(1),
        0x0c, 0,
      0x0b,
    0x0b,
    ...localGet(1),
    0x0b,
  ]);

  // --------------------------------------------------------------------------
  // FN 1: rmsnorm(xPtr: i32, outPtr: i32, n: i32)
  // Exact centered reciprocal RMSNorm matching `rmsNormQ8(x, out, true, true)`.
  // --------------------------------------------------------------------------
  const fnRmsNorm = wrapBody([
    2,
    1, I32, // L3 = i
    6, I64, // L4=sum, L5=mean, L6=sumSq, L7=rms, L8=invRmsQ24, L9=tmp64
    // sum = 0
    ...i64Const(0), ...localSet(4),
    ...i32Const(0), ...localSet(3),
    0x02, 0x40,
      0x03, 0x40,
        ...localGet(3), ...localGet(2), 0x4e, 0x0d, 1,
        ...localGet(4),
        ...localGet(0), ...localGet(3), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
        0x7c, ...localSet(4),
        ...localGet(3), ...i32Const(1), 0x6a, ...localSet(3),
        0x0c, 0,
      0x0b,
    0x0b,
    // mean = sum / n (signed trunc div)
    ...localGet(4), ...localGet(2), 0xac, 0x7f, ...localSet(5),
    // sumSq = 0
    ...i64Const(0), ...localSet(6),
    ...i32Const(0), ...localSet(3),
    0x02, 0x40,
      0x03, 0x40,
        ...localGet(3), ...localGet(2), 0x4e, 0x0d, 1,
        ...localGet(0), ...localGet(3), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
        ...localGet(5), 0x7d, // v = x[i] - mean
        ...localTee(9), ...localGet(9), 0x7e, // v * v
        ...localGet(6), 0x7c, ...localSet(6),
        ...localGet(3), ...i32Const(1), 0x6a, ...localSet(3),
        0x0c, 0,
      0x0b,
    0x0b,
    // rms = max(1, isqrt(sumSq / n + 64))
    ...localGet(6), ...localGet(2), 0xac, 0x7f, ...i64Const(64), 0x7c,
    ...callFn(FN_ISQRT64),
    ...localTee(7), ...i64Const(1), 0x53,
    0x04, 0x40, ...i64Const(1), ...localSet(7), 0x0b,
    // invRmsQ24 = (256 << 16) / rms
    ...i64Const(256 * 65536), ...localGet(7), 0x7f, ...localSet(8),
    // out[i] = clamp(((x[i] - mean) * invRmsQ24) >> 16, -2048, 2047)
    ...i32Const(0), ...localSet(3),
    0x02, 0x40,
      0x03, 0x40,
        ...localGet(3), ...localGet(2), 0x4e, 0x0d, 1,
        ...localGet(1), ...localGet(3), ...i32Const(2), 0x74, 0x6a,
        ...localGet(0), ...localGet(3), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
        ...localGet(5), 0x7d,
        ...localGet(8), 0x7e,
        ...i64Const(16), 0x87,
        ...clampI64ToI32(9, -2048, 2047),
        ...i32Store(0),
        ...localGet(3), ...i32Const(1), 0x6a, ...localSet(3),
        0x0c, 0,
      0x0b,
    0x0b,
    0x0b,
  ]);

  // --------------------------------------------------------------------------
  // FN 2: encode_int4(actPtr, len, posPtr, negPtr, actI16Ptr, bytesPerRow)
  // --------------------------------------------------------------------------
  const fnEncodeInt4 = wrapBody([
    1, 7, I32, // L6=i, L7=totalBytes, L8=v, L9=mag, L10=wordByteOff, L11=bit, L12=planeBase
    // Zero 3 * bytesPerRow in posPtr and negPtr (bytesPerRow is multiple of 8 -> i32 stores)
    ...localGet(5), ...i32Const(3), 0x6c, ...localSet(7),
    ...i32Const(0), ...localSet(6),
    0x02, 0x40,
      0x03, 0x40,
        ...localGet(6), ...localGet(7), 0x4e, 0x0d, 1,
        ...localGet(2), ...localGet(6), 0x6a, ...i32Const(0), ...i32Store(0),
        ...localGet(3), ...localGet(6), 0x6a, ...i32Const(0), ...i32Store(0),
        ...localGet(6), ...i32Const(4), 0x6a, ...localSet(6),
        0x0c, 0,
      0x0b,
    0x0b,
    // Encode each element
    ...i32Const(0), ...localSet(6),
    0x02, 0x40,
      0x03, 0x40,
        ...localGet(6), ...localGet(1), 0x4e, 0x0d, 1,
        ...localGet(0), ...localGet(6), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
        ...localTee(8),
        // absV = v < 0 ? -v : v
        ...i32Const(0), 0x48,
        0x04, I32, ...i32Const(0), ...localGet(8), 0x6b, 0x05, ...localGet(8), 0x0b,
        // mag = min(7, (absV * 3 + 128) >> 8)
        ...i32Const(3), 0x6c, ...i32Const(128), 0x6a, ...i32Const(8), 0x75,
        ...localTee(9), ...i32Const(7), 0x4a,
        0x04, 0x40, ...i32Const(7), ...localSet(9), 0x0b,
        // If actI16Ptr != 0: store signed mag as i16
        ...localGet(4),
        0x04, 0x40,
          ...localGet(4), ...localGet(6), ...i32Const(1), 0x74, 0x6a,
          ...localGet(8), ...i32Const(0), 0x48,
          0x04, I32, ...i32Const(0), ...localGet(9), 0x6b, 0x05, ...localGet(9), 0x0b,
          ...i32Store16(0),
        0x0b,
        // If mag > 0: set bits in posPtr (v > 0) or negPtr (v < 0)
        ...localGet(9), ...i32Const(0), 0x4a,
        0x04, 0x40,
          // wordByteOff = (i >> 5) << 2
          ...localGet(6), ...i32Const(5), 0x76, ...i32Const(2), 0x74, ...localSet(10),
          // bit = 1 << (i & 31)
          ...i32Const(1), ...localGet(6), ...i32Const(31), 0x71, 0x74, ...localSet(11),
          // planeBase = (v > 0 ? posPtr : negPtr) + wordByteOff
          ...localGet(8), ...i32Const(0), 0x4a,
          0x04, I32, ...localGet(2), 0x05, ...localGet(3), 0x0b,
          ...localGet(10), 0x6a, ...localSet(12),
          // plane 0
          ...localGet(9), ...i32Const(1), 0x71,
          0x04, 0x40,
            ...localGet(12), ...localGet(12), ...i32Load(0), ...localGet(11), 0x72, ...i32Store(0),
          0x0b,
          // plane 1
          ...localGet(9), ...i32Const(2), 0x71,
          0x04, 0x40,
            ...localGet(12), ...localGet(5), 0x6a,
            ...localGet(12), ...localGet(5), 0x6a, ...i32Load(0), ...localGet(11), 0x72, ...i32Store(0),
          0x0b,
          // plane 2
          ...localGet(9), ...i32Const(4), 0x71,
          0x04, 0x40,
            ...localGet(12), ...localGet(5), ...i32Const(1), 0x74, 0x6a,
            ...localGet(12), ...localGet(5), ...i32Const(1), 0x74, 0x6a, ...i32Load(0), ...localGet(11), 0x72, ...i32Store(0),
          0x0b,
        0x0b,
        ...localGet(6), ...i32Const(1), 0x6a, ...localSet(6),
        0x0c, 0,
      0x0b,
    0x0b,
    0x0b,
  ]);

  // --------------------------------------------------------------------------
  // FN 3: encode_uint4(actPtr, len, posPtr, bytesPerRow)
  // --------------------------------------------------------------------------
  const fnEncodeUint4 = wrapBody([
    1, 7, I32, // L4=i, L5=totalBytes, L6=v, L7=mag, L8=wordByteOff, L9=bit, L10=planeBase
    ...localGet(3), ...i32Const(3), 0x6c, ...localSet(5),
    ...i32Const(0), ...localSet(4),
    0x02, 0x40,
      0x03, 0x40,
        ...localGet(4), ...localGet(5), 0x4e, 0x0d, 1,
        ...localGet(2), ...localGet(4), 0x6a, ...i32Const(0), ...i32Store(0),
        ...localGet(4), ...i32Const(4), 0x6a, ...localSet(4),
        0x0c, 0,
      0x0b,
    0x0b,
    ...i32Const(0), ...localSet(4),
    0x02, 0x40,
      0x03, 0x40,
        ...localGet(4), ...localGet(1), 0x4e, 0x0d, 1,
        ...localGet(0), ...localGet(4), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
        ...localTee(6), ...i32Const(0), 0x4a,
        0x04, 0x40,
          ...localGet(6), ...i32Const(3), 0x6c, ...i32Const(128), 0x6a, ...i32Const(8), 0x75,
          ...localTee(7), ...i32Const(7), 0x4a,
          0x04, 0x40, ...i32Const(7), ...localSet(7), 0x0b,
          ...localGet(7), ...i32Const(0), 0x4a,
          0x04, 0x40,
            ...localGet(4), ...i32Const(5), 0x76, ...i32Const(2), 0x74, ...localSet(8),
            ...i32Const(1), ...localGet(4), ...i32Const(31), 0x71, 0x74, ...localSet(9),
            ...localGet(2), ...localGet(8), 0x6a, ...localSet(10),
            ...localGet(7), ...i32Const(1), 0x71,
            0x04, 0x40,
              ...localGet(10), ...localGet(10), ...i32Load(0), ...localGet(9), 0x72, ...i32Store(0),
            0x0b,
            ...localGet(7), ...i32Const(2), 0x71,
            0x04, 0x40,
              ...localGet(10), ...localGet(3), 0x6a,
              ...localGet(10), ...localGet(3), 0x6a, ...i32Load(0), ...localGet(9), 0x72, ...i32Store(0),
            0x0b,
            ...localGet(7), ...i32Const(4), 0x71,
            0x04, 0x40,
              ...localGet(10), ...localGet(3), ...i32Const(1), 0x74, 0x6a,
              ...localGet(10), ...localGet(3), ...i32Const(1), 0x74, 0x6a, ...i32Load(0), ...localGet(9), 0x72, ...i32Store(0),
            0x0b,
          0x0b,
        0x0b,
        ...localGet(4), ...i32Const(1), 0x6a, ...localSet(4),
        0x0c, 0,
      0x0b,
    0x0b,
    0x0b,
  ]);

  // Shared helper to emit SIMD128 signed INT4 dot product of one row into `L_dot` (i32).
  // Processes 16 bytes/iter via i8x16.popcnt + i16x8.extadd_pairwise_i8x16_s,
  // plus an exact 8-byte i64.popcnt tail if bytesPerRow % 16 == 8.
  const emitSignedInt4RowDot = (opts: {
    rowPos: number;
    rowNeg: number;
    actPosParam: number;
    actNegParam: number;
    bytesPerRowParam: number;
    L_off: number;
    L_simdEnd: number;
    L_p1Off: number;
    L_p2Off: number;
    L_dot: number;
    L_wpV: number;
    L_wnV: number;
    L_acc0V: number;
    L_acc1V: number;
    L_acc2V: number;
    L_apV: number;
    L_anV: number;
    L_wp64: number;
    L_wn64: number;
    L_ap64: number;
    L_an64: number;
  }): number[] => {
    const pop16x8 = (aV: number, bV: number) => [
      ...localGet(aV), ...localGet(bV), ...v128And(), ...i8x16Popcnt(), ...i16x8ExtAddS(),
    ];
    const accumPlaneV = (accV: number, pOffLocal: number | null) => {
      const ldAct = (param: number) =>
        pOffLocal === null
          ? [...localGet(param), ...localGet(opts.L_off), 0x6a, ...v128Load(2, 0)]
          : [...localGet(param), ...localGet(pOffLocal), 0x6a, ...localGet(opts.L_off), 0x6a, ...v128Load(2, 0)];
      return [
        ...ldAct(opts.actPosParam), ...localSet(opts.L_apV),
        ...ldAct(opts.actNegParam), ...localSet(opts.L_anV),
        ...localGet(accV),
        ...pop16x8(opts.L_wpV, opts.L_apV),
        ...pop16x8(opts.L_wnV, opts.L_anV),
        ...i16x8Add(),
        ...i16x8Add(),
        ...pop16x8(opts.L_wpV, opts.L_anV),
        ...pop16x8(opts.L_wnV, opts.L_apV),
        ...i16x8Add(),
        ...i16x8Sub(),
        ...localSet(accV),
      ];
    };
    const hsumI16x8 = (accV: number) => [
      ...localGet(accV), ...i32x4ExtAddS(), ...localTee(opts.L_apV), ...i32x4Extract(0),
      ...localGet(opts.L_apV), ...i32x4Extract(1), 0x6a,
      ...localGet(opts.L_apV), ...i32x4Extract(2), 0x6a,
      ...localGet(opts.L_apV), ...i32x4Extract(3), 0x6a,
    ];
    const tailPlane64 = (pOffLocal: number | null, shiftBits: number) => {
      const ld64 = (param: number) =>
        pOffLocal === null
          ? [...localGet(param), ...localGet(opts.L_off), 0x6a, ...i64Load(0)]
          : [...localGet(param), ...localGet(pOffLocal), 0x6a, ...localGet(opts.L_off), 0x6a, ...i64Load(0)];
      return [
        ...ld64(opts.actPosParam), ...localSet(opts.L_ap64),
        ...ld64(opts.actNegParam), ...localSet(opts.L_an64),
        // (pop(wp&ap) + pop(wn&an) - pop(wp&an) - pop(wn&ap)) << shiftBits
        ...localGet(opts.L_wp64), ...localGet(opts.L_ap64), 0x83, 0x7b, // i64.and, i64.popcnt
        ...localGet(opts.L_wn64), ...localGet(opts.L_an64), 0x83, 0x7b,
        0x7c, // i64.add
        ...localGet(opts.L_wp64), ...localGet(opts.L_an64), 0x83, 0x7b,
        0x7d, // i64.sub
        ...localGet(opts.L_wn64), ...localGet(opts.L_ap64), 0x83, 0x7b,
        0x7d, // i64.sub
        0xa7, // i32.wrap_i64
        ...(shiftBits > 0 ? [...i32Const(shiftBits), 0x74] : []),
      ];
    };

    return [
      ...i32Const(0), ...i16x8Splat(), ...localTee(opts.L_acc0V), ...localTee(opts.L_acc1V), ...localSet(opts.L_acc2V),
      ...i32Const(0), ...localSet(opts.L_off),
      // SIMD128 16-byte loop
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(opts.L_off), ...localGet(opts.L_simdEnd), 0x4e, 0x0d, 1,
          ...localGet(opts.rowPos), ...localGet(opts.L_off), 0x6a, ...v128Load(2, 0), ...localSet(opts.L_wpV),
          ...localGet(opts.rowNeg), ...localGet(opts.L_off), 0x6a, ...v128Load(2, 0), ...localSet(opts.L_wnV),
          ...accumPlaneV(opts.L_acc0V, null),
          ...accumPlaneV(opts.L_acc1V, opts.L_p1Off),
          ...accumPlaneV(opts.L_acc2V, opts.L_p2Off),
          ...localGet(opts.L_off), ...i32Const(16), 0x6a, ...localSet(opts.L_off),
          0x0c, 0,
        0x0b,
      0x0b,
      // Horizontal sum across 3 planes
      ...hsumI16x8(opts.L_acc0V),
      ...hsumI16x8(opts.L_acc1V), ...i32Const(1), 0x74, 0x6a,
      ...hsumI16x8(opts.L_acc2V), ...i32Const(2), 0x74, 0x6a,
      ...localSet(opts.L_dot),
      // Optional 8-byte tail if wordsPerRow is odd
      ...localGet(opts.L_off), ...localGet(opts.bytesPerRowParam), 0x48, // off < bytesPerRow
      0x04, 0x40,
        ...localGet(opts.rowPos), ...localGet(opts.L_off), 0x6a, ...i64Load(0), ...localSet(opts.L_wp64),
        ...localGet(opts.rowNeg), ...localGet(opts.L_off), 0x6a, ...i64Load(0), ...localSet(opts.L_wn64),
        ...localGet(opts.L_dot),
        ...tailPlane64(null, 0), 0x6a,
        ...tailPlane64(opts.L_p1Off, 1), 0x6a,
        ...tailPlane64(opts.L_p2Off, 2), 0x6a,
        ...localSet(opts.L_dot),
      0x0b,
    ];
  };

  // --------------------------------------------------------------------------
  // FN 4: matvec_int4(posPtr, negPtr, scalePtr, biasPtr, actPosPtr, actNegPtr, outPtr, rows, bytesPerRow, shift, mode)
  //   mode 0: clamp((dot * scale) >> shift, -4096, 4096)          [wAttnQ/K/V, roProj]
  //   mode 1: dot > 0 ? clamp((dot * scale) >> shift, 0, 4096) : 0 [sharedUp, v8 expertsUp]
  //   mode 2: ((dot * scale) >> shift) + bias[r]                   [wGate]
  // --------------------------------------------------------------------------
  const fnMatvecInt4 = wrapBody([
    3,
    9, I32,  // L11=r, L12=off, L13=simdEnd, L14=p1Off, L15=p2Off, L16=rowPos, L17=rowNeg, L18=dot, L19=tmp
    5, I64,  // L20=wp64, L21=wn64, L22=ap64, L23=an64, L24=tmp64
    7, V128, // L25=wpV, L26=wnV, L27=acc0V, L28=acc1V, L29=acc2V, L30=apV, L31=anV
    ...localGet(8), ...i32Const(-16), 0x71, ...localSet(13), // simdEnd = bytesPerRow & ~15
    ...localGet(8), ...localTee(14), ...i32Const(1), 0x74, ...localSet(15),
    ...i32Const(0), ...localSet(11),
    0x02, 0x40,
      0x03, 0x40,
        ...localGet(11), ...localGet(7), 0x4e, 0x0d, 1,
        ...localGet(11), ...localGet(8), 0x6c, ...localTee(19),
        ...localGet(0), 0x6a, ...localSet(16),
        ...localGet(19), ...localGet(1), 0x6a, ...localSet(17),
        ...emitSignedInt4RowDot({
          rowPos: 16, rowNeg: 17, actPosParam: 4, actNegParam: 5, bytesPerRowParam: 8,
          L_off: 12, L_simdEnd: 13, L_p1Off: 14, L_p2Off: 15, L_dot: 18,
          L_wpV: 25, L_wnV: 26, L_acc0V: 27, L_acc1V: 28, L_acc2V: 29, L_apV: 30, L_anV: 31,
          L_wp64: 20, L_wn64: 21, L_ap64: 22, L_an64: 23,
        }),
        // scaled64 = (i64(dot) * i64(scale[r])) >> shift
        ...localGet(6), ...localGet(11), ...i32Const(2), 0x74, 0x6a, // out addr
        ...localGet(10), ...i32Const(1), 0x46, // mode == 1 (ReLU)
        0x04, I32,
          ...localGet(18), ...i32Const(0), 0x4a, // dot > 0
          0x04, I32,
            ...localGet(18), 0xac,
            ...localGet(2), ...localGet(11), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
            0x7e, ...localGet(9), 0xac, 0x87,
            ...clampI64ToI32(24, 0, 4096),
          0x05,
            ...i32Const(0),
          0x0b,
        0x05,
          ...localGet(18), 0xac,
          ...localGet(2), ...localGet(11), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
          0x7e, ...localGet(9), 0xac, 0x87,
          ...localSet(24),
          ...localGet(10), ...i32Const(2), 0x46, // mode == 2 (+ bias, no clamp)
          0x04, I32,
            ...localGet(24), 0xa7,
            ...localGet(3), ...localGet(11), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0),
            0x6a,
          0x05,
            // mode == 0 (clamp -4096..4096)
            ...localGet(24), ...clampI64ToI32(24, -4096, 4096),
          0x0b,
        0x0b,
        ...i32Store(0),
        ...localGet(11), ...i32Const(1), 0x6a, ...localSet(11),
        0x0c, 0,
      0x0b,
    0x0b,
    0x0b,
  ]);

  // --------------------------------------------------------------------------
  // FN 5: matvec_uint4_accum(posPtr, negPtr, scalePtr, actPosPtr, outPtr, rows, bytesPerRow, shift, wQ15)
  //   If wQ15 == 0: out[r] += (dot * scale) >> shift          [sharedDown]
  //   If wQ15 != 0: scaled = (dot * scale) >> shift; out[r] += (scaled * wQ15) >> 15  [v8 expertsDown]
  // --------------------------------------------------------------------------
  const fnMatvecUint4Accum = (() => {
    const pop16x8 = (aV: number, bV: number) => [
      ...localGet(aV), ...localGet(bV), ...v128And(), ...i8x16Popcnt(), ...i16x8ExtAddS(),
    ];
    const accumPlaneU = (accV: number, pOffLocal: number | null) => {
      const ldAct = pOffLocal === null
        ? [...localGet(3), ...localGet(10), 0x6a, ...v128Load(2, 0)]
        : [...localGet(3), ...localGet(pOffLocal), 0x6a, ...localGet(10), 0x6a, ...v128Load(2, 0)];
      return [
        ...ldAct, ...localSet(27),
        ...localGet(accV),
        ...pop16x8(22, 27), ...i16x8Add(),
        ...pop16x8(23, 27), ...i16x8Sub(),
        ...localSet(accV),
      ];
    };
    const hsumI16x8 = (accV: number) => [
      ...localGet(accV), ...i32x4ExtAddS(), ...localTee(27), ...i32x4Extract(0),
      ...localGet(27), ...i32x4Extract(1), 0x6a,
      ...localGet(27), ...i32x4Extract(2), 0x6a,
      ...localGet(27), ...i32x4Extract(3), 0x6a,
    ];
    const tailPlaneU64 = (pOffLocal: number | null, shiftBits: number) => {
      const ld64 = pOffLocal === null
        ? [...localGet(3), ...localGet(10), 0x6a, ...i64Load(0)]
        : [...localGet(3), ...localGet(pOffLocal), 0x6a, ...localGet(10), 0x6a, ...i64Load(0)];
      return [
        ...ld64, ...localSet(20),
        ...localGet(18), ...localGet(20), 0x83, 0x7b,
        ...localGet(19), ...localGet(20), 0x83, 0x7b,
        0x7d, 0xa7,
        ...(shiftBits > 0 ? [...i32Const(shiftBits), 0x74] : []),
      ];
    };
    return wrapBody([
      3,
      9, I32,  // L9=r, L10=off, L11=simdEnd, L12=p1Off, L13=p2Off, L14=rowPos, L15=rowNeg, L16=dot, L17=tmp
      4, I64,  // L18=wp64, L19=wn64, L20=ap64, L21=scaled64
      6, V128, // L22=wpV, L23=wnV, L24=acc0V, L25=acc1V, L26=acc2V, L27=apV
      ...localGet(6), ...i32Const(-16), 0x71, ...localSet(11),
      ...localGet(6), ...localTee(12), ...i32Const(1), 0x74, ...localSet(13),
      ...i32Const(0), ...localSet(9),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(9), ...localGet(5), 0x4e, 0x0d, 1,
          ...localGet(9), ...localGet(6), 0x6c, ...localTee(17),
          ...localGet(0), 0x6a, ...localSet(14),
          ...localGet(17), ...localGet(1), 0x6a, ...localSet(15),
          ...i32Const(0), ...i16x8Splat(), ...localTee(24), ...localTee(25), ...localSet(26),
          ...i32Const(0), ...localSet(10),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(10), ...localGet(11), 0x4e, 0x0d, 1,
              ...localGet(14), ...localGet(10), 0x6a, ...v128Load(2, 0), ...localSet(22),
              ...localGet(15), ...localGet(10), 0x6a, ...v128Load(2, 0), ...localSet(23),
              ...accumPlaneU(24, null),
              ...accumPlaneU(25, 12),
              ...accumPlaneU(26, 13),
              ...localGet(10), ...i32Const(16), 0x6a, ...localSet(10),
              0x0c, 0,
            0x0b,
          0x0b,
          ...hsumI16x8(24),
          ...hsumI16x8(25), ...i32Const(1), 0x74, 0x6a,
          ...hsumI16x8(26), ...i32Const(2), 0x74, 0x6a,
          ...localSet(16),
          ...localGet(10), ...localGet(6), 0x48,
          0x04, 0x40,
            ...localGet(14), ...localGet(10), 0x6a, ...i64Load(0), ...localSet(18),
            ...localGet(15), ...localGet(10), 0x6a, ...i64Load(0), ...localSet(19),
            ...localGet(16),
            ...tailPlaneU64(null, 0), 0x6a,
            ...tailPlaneU64(12, 1), 0x6a,
            ...tailPlaneU64(13, 2), 0x6a,
            ...localSet(16),
          0x0b,
          // scaled64 = (i64(dot) * i64(scale[r])) >> shift
          ...localGet(16), 0xac,
          ...localGet(2), ...localGet(9), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
          0x7e, ...localGet(7), 0xac, 0x87,
          ...localSet(21),
          // out[r] += wQ15 ? i32((scaled64 * wQ15) >> 15) : i32(scaled64)
          ...localGet(4), ...localGet(9), ...i32Const(2), 0x74, 0x6a, ...localTee(17),
          ...localGet(17), ...i32Load(0),
          ...localGet(8),
          0x04, I32,
            ...localGet(21), ...localGet(8), 0xac, 0x7e, ...i64Const(15), 0x87, 0xa7,
          0x05,
            ...localGet(21), 0xa7,
          0x0b,
          0x6a, ...i32Store(0),
          ...localGet(9), ...i32Const(1), 0x6a, ...localSet(9),
          0x0c, 0,
        0x0b,
      0x0b,
      0x0b,
    ]);
  })();

  // --------------------------------------------------------------------------
  // FN 6: vocab_argmax_int4(posPtr, negPtr, scalePtr, biasPtr, actPosPtr, actNegPtr, penaltyPtr, vocab, bytesPerRow) -> bestTok
  // --------------------------------------------------------------------------
  const fnVocabArgmax = wrapBody([
    3,
    12, I32, // L9=r, L10=off, L11=simdEnd, L12=p1Off, L13=p2Off, L14=rowPos, L15=rowNeg, L16=dot, L17=tmp, L18=bestTok, L19=bestLogit, L20=logit
    4, I64,  // L21=wp64, L22=wn64, L23=ap64, L24=an64
    7, V128, // L25=wpV, L26=wnV, L27=acc0V, L28=acc1V, L29=acc2V, L30=apV, L31=anV
    ...localGet(8), ...i32Const(-16), 0x71, ...localSet(11),
    ...localGet(8), ...localTee(12), ...i32Const(1), 0x74, ...localSet(13),
    ...i32Const(0), ...localSet(18),
    ...i32Const(-2147483648), ...localSet(19),
    ...i32Const(0), ...localSet(9),
    0x02, 0x40,
      0x03, 0x40,
        ...localGet(9), ...localGet(7), 0x4e, 0x0d, 1,
        ...localGet(9), ...localGet(8), 0x6c, ...localTee(17),
        ...localGet(0), 0x6a, ...localSet(14),
        ...localGet(17), ...localGet(1), 0x6a, ...localSet(15),
        ...emitSignedInt4RowDot({
          rowPos: 14, rowNeg: 15, actPosParam: 4, actNegParam: 5, bytesPerRowParam: 8,
          L_off: 10, L_simdEnd: 11, L_p1Off: 12, L_p2Off: 13, L_dot: 16,
          L_wpV: 25, L_wnV: 26, L_acc0V: 27, L_acc1V: 28, L_acc2V: 29, L_apV: 30, L_anV: 31,
          L_wp64: 21, L_wn64: 22, L_ap64: 23, L_an64: 24,
        }),
        // logit = i32((i64(dot) * i64(scale[r])) >> 8) + bias[r]
        ...localGet(16), 0xac,
        ...localGet(2), ...localGet(9), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
        0x7e, ...i64Const(8), 0x87, 0xa7,
        ...localGet(3), ...localGet(9), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0),
        0x6a, ...localSet(20),
        // If penaltyPtr != 0: logit -= penalty[r]
        ...localGet(6),
        0x04, 0x40,
          ...localGet(20),
          ...localGet(6), ...localGet(9), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
          0x6b, ...localSet(20),
        0x0b,
        // if logit > bestLogit
        ...localGet(20), ...localGet(19), 0x4a,
        0x04, 0x40,
          ...localGet(20), ...localSet(19),
          ...localGet(9), ...localSet(18),
        0x0b,
        ...localGet(9), ...i32Const(1), 0x6a, ...localSet(9),
        0x0c, 0,
      0x0b,
    0x0b,
    ...localGet(18),
    0x0b,
  ]);

  // --------------------------------------------------------------------------
  // FN 7 & 8: E8 SIMD128 matvec_up & matvec_down_accum (exact §5.3 + Gate V6)
  // --------------------------------------------------------------------------
  const buildE8FuncBody = (isDown: boolean): number[] => {
    const base = isDown ? 9 : 8;
    const L_r = base + 0;
    const L_g = base + 1;
    const L_k = base + 2;
    const L_grp = base + 3;
    const L_iTile = base + 4;
    const L_qTile = base + 5;
    const L_G = base + 6;
    const L_dg = base + 7;
    const L_tmp = base + 8;
    const L_acc64 = base + 9;
    const L_accV = base + 10;
    const L_r1V = base + 11;

    const epilogue: number[] = isDown
      ? [
          ...localGet(5), ...localGet(L_r), ...i32Const(2), 0x74, 0x6a,
          ...localTee(L_tmp),
          ...localGet(L_tmp), ...i32Load(0),
          ...localGet(L_acc64), ...i64Const(18), 0x87,
          ...localGet(8), 0xac,
          0x7e,
          ...i64Const(15), 0x87,
          0xa7,
          0x6a,
          ...i32Store(0),
        ]
      : [
          ...localGet(5), ...localGet(L_r), ...i32Const(2), 0x74, 0x6a,
          ...localGet(L_acc64), ...i64Const(0), 0x55,
          0x04, I32,
            ...localGet(L_acc64), ...i64Const(16), 0x87,
            ...localTee(L_acc64),
            ...i64Const(4096), 0x55,
            0x04, I32,
              ...i32Const(4096),
            0x05,
              ...localGet(L_acc64), 0xa7,
            0x0b,
          0x05,
            ...i32Const(0),
          0x0b,
          ...i32Store(0),
        ];

    return wrapBody([
      3,
      9, I32,
      1, I64,
      2, V128,
      ...i32Const(0), ...localSet(L_r),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_r), ...localGet(6), 0x4e, 0x0d, 1,
          ...i64Const(0), ...localSet(L_acc64),
          ...localGet(L_r), ...localGet(7), 0x6c, ...localSet(L_grp),
          ...i32Const(0), ...localSet(L_g),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_g), ...localGet(7), 0x4e, 0x0d, 1,
              ...localGet(3), ...localGet(L_grp), ...i32Const(1), 0x74, 0x6a, ...i32Load16U(0),
              ...localTee(L_G),
              0x04, 0x40,
                ...localGet(1), ...localGet(L_grp), ...i32Const(4), 0x74, 0x6a, ...localSet(L_iTile),
                ...localGet(2), ...localGet(L_grp), ...i32Const(2), 0x74, 0x6a, ...localSet(L_qTile),
                ...i32Const(0), ...i32x4Splat(), ...localSet(L_accV),
                ...i32Const(0), ...localSet(L_k),
                0x02, 0x40,
                  0x03, 0x40,
                    ...localGet(L_k), ...i32Const(8), 0x4e, 0x0d, 1,
                    ...localGet(L_qTile), ...localGet(L_k), ...i32Const(1), 0x76, 0x6a, ...i32Load8U(0),
                    ...localGet(L_k), ...i32Const(1), 0x71, ...i32Const(2), 0x74, 0x76,
                    ...i32Const(15), 0x71, ...localTee(L_tmp),
                    0x04, 0x40,
                      ...localGet(0),
                      ...localGet(L_iTile), ...localGet(L_k), 0x6a, ...i32Load8U(0),
                      ...i32Const(3), 0x74, 0x6a,
                      ...v128Load8x8S(3, 0),
                      ...localTee(L_r1V), ...localGet(L_r1V), ...i16x8Add(),
                      ...localGet(0),
                      ...localGet(L_iTile), ...localGet(L_k), 0x6a, ...i32Load8U(8),
                      ...i32Const(3), 0x74, 0x6a,
                      ...v128Load8x8S(3, 0),
                      ...i16x8Add(),
                      ...localGet(L_tmp), ...i16x8Splat(), ...i16x8Mul(),
                      ...localGet(4),
                      ...localGet(L_g), ...i32Const(7), 0x74, 0x6a,
                      ...localGet(L_k), ...i32Const(4), 0x74, 0x6a,
                      ...v128Load(2, 0),
                      ...i32x4DotI16x8S(),
                      ...localGet(L_accV), ...i32x4Add(), ...localSet(L_accV),
                    0x0b,
                    ...localGet(L_k), ...i32Const(1), 0x6a, ...localSet(L_k),
                    0x0c, 0,
                  0x0b,
                0x0b,
                ...localGet(L_accV), ...i32x4Extract(0),
                ...localGet(L_accV), ...i32x4Extract(1), 0x6a,
                ...localGet(L_accV), ...i32x4Extract(2), 0x6a,
                ...localGet(L_accV), ...i32x4Extract(3), 0x6a,
                ...localSet(L_dg),
                ...localGet(L_acc64),
                ...localGet(L_G), 0xac,
                ...localGet(L_dg), 0xac,
                0x7e, 0x7c, ...localSet(L_acc64),
              0x0b,
              ...localGet(L_g), ...i32Const(1), 0x6a, ...localSet(L_g),
              ...localGet(L_grp), ...i32Const(1), 0x6a, ...localSet(L_grp),
              0x0c, 0,
            0x0b,
          0x0b,
          ...epilogue,
          ...localGet(L_r), ...i32Const(1), 0x6a, ...localSet(L_r),
          0x0c, 0,
        0x0b,
      0x0b,
      0x0b,
    ]);
  };

  // --------------------------------------------------------------------------
  // FN 9: eval_sh_l4(bx: i32, by: i32, bz: i32, outPtr: i32)
  // Exact mirror of `evalSphericalHarmonicsL4Q15` in uorLutLoader.ts.
  // --------------------------------------------------------------------------
  const fnEvalShL4 = (() => {
    // Locals 4..18 (15 x i64):
    const L_x = 4, L_y = 5, L_z = 6, L_x2 = 7, L_y2 = 8, L_z2 = 9;
    const L_xy = 10, L_xz = 11, L_yz = 12, L_x2my2 = 13, L_z3 = 14;
    const L_x4 = 15, L_y4 = 16, L_z4 = 17, L_tmp = 18;
    const Q15 = 32768;
    const storeSh = (idx: number, expr64: number[]) => [
      ...localGet(3),
      ...expr64,
      ...clampI64ToI32(L_tmp, -32767, 32767),
      ...i32Store16(idx * 2),
    ];
    const mulQ15 = (a: number[], b: number[]) => [...a, ...b, 0x7e, ...i64Const(15), 0x87];
    const scaleQ15 = (k: number, expr: number[]) => [...i64Const(k), ...expr, 0x7e, ...i64Const(15), 0x87];

    return wrapBody([
      1, 15, I64,
      ...localGet(0), ...i32Const(15), 0x75, 0xac, ...localSet(L_x),
      ...localGet(1), ...i32Const(15), 0x75, 0xac, ...localSet(L_y),
      ...localGet(2), ...i32Const(15), 0x75, 0xac, ...localSet(L_z),
      ...mulQ15(localGet(L_x), localGet(L_x)), ...localSet(L_x2),
      ...mulQ15(localGet(L_y), localGet(L_y)), ...localSet(L_y2),
      ...mulQ15(localGet(L_z), localGet(L_z)), ...localSet(L_z2),
      ...mulQ15(localGet(L_x), localGet(L_y)), ...localSet(L_xy),
      ...mulQ15(localGet(L_x), localGet(L_z)), ...localSet(L_xz),
      ...mulQ15(localGet(L_y), localGet(L_z)), ...localSet(L_yz),
      ...localGet(L_x2), ...localGet(L_y2), 0x7d, ...localSet(L_x2my2),
      ...mulQ15(localGet(L_z2), localGet(L_z)), ...localSet(L_z3),
      ...mulQ15(localGet(L_x2), localGet(L_x2)), ...localSet(L_x4),
      ...mulQ15(localGet(L_y2), localGet(L_y2)), ...localSet(L_y4),
      ...mulQ15(localGet(L_z2), localGet(L_z2)), ...localSet(L_z4),

      // out[0] = 9244
      ...localGet(3), ...i32Const(9244), ...i32Store16(0),
      ...storeSh(1, scaleQ15(16010, localGet(L_y))),
      ...storeSh(2, scaleQ15(16010, localGet(L_z))),
      ...storeSh(3, scaleQ15(16010, localGet(L_x))),
      ...storeSh(4, scaleQ15(35800, localGet(L_xy))),
      ...storeSh(5, scaleQ15(35800, localGet(L_yz))),
      ...storeSh(6, scaleQ15(10334, [...i64Const(3), ...localGet(L_z2), 0x7e, ...i64Const(Q15), 0x7d])),
      ...storeSh(7, scaleQ15(35800, localGet(L_xz))),
      ...storeSh(8, scaleQ15(17900, localGet(L_x2my2))),
      ...storeSh(9, scaleQ15(19335, mulQ15([...i64Const(3), ...localGet(L_x2), 0x7e, ...localGet(L_y2), 0x7d], localGet(L_y)))),
      ...storeSh(10, scaleQ15(47362, mulQ15(localGet(L_xy), localGet(L_z)))),
      ...storeSh(11, scaleQ15(14977, mulQ15(localGet(L_y), [...i64Const(5), ...localGet(L_z2), 0x7e, ...i64Const(Q15), 0x7d]))),
      ...storeSh(12, scaleQ15(12229, [...i64Const(5), ...localGet(L_z3), 0x7e, ...i64Const(3), ...localGet(L_z), 0x7e, 0x7d])),
      ...storeSh(13, scaleQ15(14977, mulQ15(localGet(L_x), [...i64Const(5), ...localGet(L_z2), 0x7e, ...i64Const(Q15), 0x7d]))),
      ...storeSh(14, scaleQ15(23681, mulQ15(localGet(L_x2my2), localGet(L_z)))),
      ...storeSh(15, scaleQ15(19335, mulQ15(localGet(L_x), [...localGet(L_x2), ...i64Const(3), ...localGet(L_y2), 0x7e, 0x7d]))),
      ...storeSh(16, scaleQ15(20509, mulQ15(localGet(L_xy), localGet(L_x2my2)))),
      ...storeSh(17, scaleQ15(58009, mulQ15([...i64Const(3), ...localGet(L_x2), 0x7e, ...localGet(L_y2), 0x7d], localGet(L_yz)))),
      ...storeSh(18, scaleQ15(30972, mulQ15(localGet(L_xy), [...i64Const(7), ...localGet(L_z2), 0x7e, ...i64Const(Q15), 0x7d]))),
      ...storeSh(19, scaleQ15(21900, mulQ15(localGet(L_yz), [...i64Const(7), ...localGet(L_z2), 0x7e, ...i64Const(3 * Q15), 0x7d]))),
      ...storeSh(20, scaleQ15(3463, [...i64Const(35), ...localGet(L_z4), 0x7e, ...i64Const(30), ...localGet(L_z2), 0x7e, 0x7d, ...i64Const(3 * Q15), 0x7c])),
      ...storeSh(21, scaleQ15(21900, mulQ15(localGet(L_xz), [...i64Const(7), ...localGet(L_z2), 0x7e, ...i64Const(3 * Q15), 0x7d]))),
      ...storeSh(22, scaleQ15(15486, mulQ15(localGet(L_x2my2), [...i64Const(7), ...localGet(L_z2), 0x7e, ...i64Const(Q15), 0x7d]))),
      ...storeSh(23, scaleQ15(58009, mulQ15([...localGet(L_x2), ...i64Const(3), ...localGet(L_y2), 0x7e, 0x7d], localGet(L_xz)))),
      ...storeSh(24, scaleQ15(10254, [...localGet(L_x4), ...i64Const(6), ...localGet(L_x2), 0x7e, ...localGet(L_y2), 0x7e, ...i64Const(15), 0x87, 0x7d, ...localGet(L_y4), 0x7c])),
      0x0b,
    ]);
  })();

  // --------------------------------------------------------------------------
  // FN 10: hopf_step(modelDescPtr, blkDescPtr, stateDescPtr, blockIdx)
  // Full S^3 rotor + Hopf + L=4 SH + 4-tap conv + mem_mode 0 & 6..10 (V11-B..F).
  // --------------------------------------------------------------------------
  const fnHopfStep = (() => {
    const Q30 = 1 << 30;
    // Params: 0=mDesc, 1=bDesc, 2=sDesc, 3=blockIdx
    // i32 locals (4..35 -> 32 locals):
    const L_d = 4, L_nh = 5, L_shm = 6, L_resLim = 7, L_dHead = 8;
    const L_normedPtr = 9, L_carrierPtr = 10, L_vProjPtr = 11, L_qProjPtr = 12, L_kProjPtr = 13;
    const L_shBasisPtr = 14, L_hmemPtr = 15, L_chistPtr = 16, L_kShPtr = 17, L_qShPtr = 18;
    const L_wPtr = 19, L_h = 20, L_m = 21, L_c = 22, L_dim = 23;
    const L_decay = 24, L_v0 = 25, L_convOut = 26, L_mixOut = 27, L_acc32 = 28;
    const L_tmp = 29, L_tmp2 = 30, L_memBase = 31;
    const L_memMode = 32, L_wAttnQRows = 33, L_betaQ8 = 34, L_nb = 35;
    // i64 locals (36..57 -> 22 locals):
    const L_dq0 = 36, L_dq1 = 37, L_dq2 = 38, L_dq3 = 39;
    const L_a1 = 40, L_b1 = 41, L_c1 = 42, L_d1 = 43;
    const L_a2 = 44, L_b2 = 45, L_c2 = 46, L_d2 = 47;
    const L_r0 = 48, L_r1 = 49, L_r2 = 50, L_r3 = 51;
    const L_ks = 52, L_qs = 53;
    const L_err64 = 54, L_vold64 = 55, L_hmSq64 = 56, L_d64 = 57;

    const emitRotorRow = (rowIdx: number, dst64: number) => [
      ...i64Const(0), ...localSet(dst64),
      ...i32Const(0), ...localSet(L_c),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_c), ...localGet(L_d), 0x4e, 0x0d, 1,
          ...localGet(dst64),
          ...localGet(L_normedPtr), ...localGet(L_c), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
          ...localGet(L_wPtr), ...localGet(L_c), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
          0x7e, 0x7c, ...localSet(dst64),
          ...localGet(L_c), ...i32Const(1), 0x6a, ...localSet(L_c),
          0x0c, 0,
        0x0b,
      0x0b,
      ...localGet(dst64), ...i64Const(10), 0x87,
      ...(rowIdx === 0 ? [...i64Const(4096), 0x7c] : []),
      ...localSet(dst64),
      // advance wPtr by d * 2
      ...localGet(L_wPtr), ...localGet(L_d), ...i32Const(1), 0x74, 0x6a, ...localSet(L_wPtr),
    ];

    const emitShiftConv = () => [
      // 4-tap causal shift-conv (exact i64 accumulation)
      // val = normed[dim] (L_a1), h1 = chist[dim] (L_b1), h2 = chist[d+dim] (L_c1), h3 = chist[2*d+dim] (L_d1)
      ...localGet(L_normedPtr), ...localGet(L_dim), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac, ...localSet(L_a1),
      ...localGet(L_chistPtr), ...localGet(L_dim), ...i32Const(2), 0x74, 0x6a, ...localTee(L_tmp), ...i32Load(0), 0xac, ...localSet(L_b1),
      ...localGet(L_tmp), ...localGet(L_d), ...i32Const(2), 0x74, 0x6a, ...localTee(L_tmp2), ...i32Load(0), 0xac, ...localSet(L_c1),
      ...localGet(L_tmp2), ...localGet(L_d), ...i32Const(2), 0x74, 0x6a, ...localTee(L_memBase), ...i32Load(0), 0xac, ...localSet(L_d1),
      // wPtr = bDesc.wConv + dim*2
      ...localGet(1), ...i32Load(0), ...localGet(L_dim), ...i32Const(1), 0x74, 0x6a, ...localSet(L_wPtr),
      // convAcc = val*wc0 + h1*wc1 + h2*wc2 + h3*wc3
      ...localGet(L_a1), ...localGet(L_wPtr), ...i32Load16S(0), 0xac, 0x7e,
      ...localGet(L_b1), ...localGet(L_wPtr), ...localGet(L_d), ...i32Const(1), 0x74, 0x6a, ...localTee(L_wPtr), ...i32Load16S(0), 0xac, 0x7e, 0x7c,
      ...localGet(L_c1), ...localGet(L_wPtr), ...localGet(L_d), ...i32Const(1), 0x74, 0x6a, ...localTee(L_wPtr), ...i32Load16S(0), 0xac, 0x7e, 0x7c,
      ...localGet(L_d1), ...localGet(L_wPtr), ...localGet(L_d), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac, 0x7e, 0x7c,
      ...i64Const(10), 0x87,
      ...localSet(L_ks),
      ...i64Const(0), ...localGet(L_resLim), 0xac, 0x7d, ...localSet(L_a2), // -resLim
      // store clamp(L_ks, -resLim, resLim) into L_convOut
      ...localGet(L_ks), ...localGet(L_a2), 0x53,
      0x04, I32,
        ...i32Const(0), ...localGet(L_resLim), 0x6b,
      0x05,
        ...localGet(L_ks), ...localGet(L_resLim), 0xac, 0x55,
        0x04, I32, ...localGet(L_resLim), 0x05, ...localGet(L_ks), 0xa7, 0x0b,
      0x0b,
      ...localSet(L_convOut),
      // Shift convHist: chist[2*d+dim]=h2, chist[d+dim]=h1, chist[dim]=val
      ...localGet(L_memBase), ...localGet(L_c1), 0xa7, ...i32Store(0),
      ...localGet(L_tmp2), ...localGet(L_b1), 0xa7, ...i32Store(0),
      ...localGet(L_tmp), ...localGet(L_a1), 0xa7, ...i32Store(0),
    ];

    return wrapBody([
      2,
      32, I32,
      22, I64,
      // Load metadata & pointers
      ...localGet(0), ...i32Load(4), ...localSet(L_nb),
      ...localGet(0), ...i32Load(8), ...localSet(L_d),
      ...localGet(0), ...i32Load(24), ...localSet(L_nh),
      ...localGet(0), ...i32Load(36), ...localSet(L_shm),
      ...localGet(0), ...i32Load(40), ...localSet(L_resLim),
      ...localGet(0), ...i32Load(120), ...localSet(L_memMode),
      ...localGet(0), ...i32Load(124), ...localSet(L_wAttnQRows),
      ...localGet(L_d), ...localGet(L_nh), 0x6d, ...localSet(L_dHead), // d / nh
      ...localGet(2), ...i32Load(20), ...localSet(L_normedPtr),
      ...localGet(2), ...i32Load(16), ...localSet(L_carrierPtr),
      ...localGet(2), ...i32Load(80), ...localSet(L_vProjPtr),
      ...localGet(2), ...i32Load(72), ...localSet(L_qProjPtr),
      ...localGet(2), ...i32Load(76), ...localSet(L_kProjPtr),
      ...localGet(2), ...i32Load(68), ...localSet(L_shBasisPtr),
      // hmemPtr = state.harmonicMem + blockIdx * d * shm * 4
      ...localGet(2), ...i32Load(12),
      ...localGet(3), ...localGet(L_d), 0x6c, ...localGet(L_shm), 0x6c, ...i32Const(2), 0x74, 0x6a,
      ...localSet(L_hmemPtr),
      // chistPtr = state.convHist + blockIdx * 3 * d * 4
      ...localGet(2), ...i32Load(8),
      ...localGet(3), ...localGet(L_d), 0x6c, ...i32Const(12), 0x6c, 0x6a,
      ...localSet(L_chistPtr),
      // kShPtr = scratchPtr, qShPtr = scratchPtr + shm * 4
      ...localGet(2), ...i32Load(92), ...localTee(L_kShPtr),
      ...localGet(L_shm), ...i32Const(2), 0x74, 0x6a, ...localSet(L_qShPtr),

      // 1. S^3 Rotor projection: wPtr = bDesc.wRotor (offset 4)
      ...localGet(1), ...i32Load(4), ...localSet(L_wPtr),
      ...emitRotorRow(0, L_dq0),
      ...emitRotorRow(1, L_dq1),
      ...emitRotorRow(2, L_dq2),
      ...emitRotorRow(3, L_dq3),

      // nrm = isqrt(max(1, dq0^2 + dq1^2 + dq2^2 + dq3^2)) -> store in L_ks
      ...localGet(L_dq0), ...localGet(L_dq0), 0x7e,
      ...localGet(L_dq1), ...localGet(L_dq1), 0x7e, 0x7c,
      ...localGet(L_dq2), ...localGet(L_dq2), 0x7e, 0x7c,
      ...localGet(L_dq3), ...localGet(L_dq3), 0x7e, 0x7c,
      ...localTee(L_ks), ...i64Const(1), 0x53,
      0x04, 0x40, ...i64Const(1), ...localSet(L_ks), 0x0b,
      ...localGet(L_ks), ...callFn(FN_ISQRT64), ...localSet(L_ks),

      // a2..d2 = clamp((dq << 30) / nrm, -Q30, Q30)
      ...localGet(L_dq0), ...i64Const(30), 0x86, ...localGet(L_ks), 0x7f, ...clampI64(L_qs, -Q30, Q30), ...localSet(L_a2),
      ...localGet(L_dq1), ...i64Const(30), 0x86, ...localGet(L_ks), 0x7f, ...clampI64(L_qs, -Q30, Q30), ...localSet(L_b2),
      ...localGet(L_dq2), ...i64Const(30), 0x86, ...localGet(L_ks), 0x7f, ...clampI64(L_qs, -Q30, Q30), ...localSet(L_c2),
      ...localGet(L_dq3), ...i64Const(30), 0x86, ...localGet(L_ks), 0x7f, ...clampI64(L_qs, -Q30, Q30), ...localSet(L_d2),

      // Load s3State[blockIdx] into a1..d1
      ...localGet(2), ...i32Load(0), ...localGet(3), ...i32Const(4), 0x74, 0x6a, ...localSet(L_tmp),
      ...localGet(L_tmp), ...i32Load(0), 0xac, ...localSet(L_a1),
      ...localGet(L_tmp), ...i32Load(4), 0xac, ...localSet(L_b1),
      ...localGet(L_tmp), ...i32Load(8), 0xac, ...localSet(L_c1),
      ...localGet(L_tmp), ...i32Load(12), 0xac, ...localSet(L_d1),

      // Quaternion product q = q * dq (Q30)
      ...localGet(L_a1), ...localGet(L_a2), 0x7e,
      ...localGet(L_b1), ...localGet(L_b2), 0x7e, 0x7d,
      ...localGet(L_c1), ...localGet(L_c2), 0x7e, 0x7d,
      ...localGet(L_d1), ...localGet(L_d2), 0x7e, 0x7d,
      ...i64Const(30), 0x87, ...clampI64(L_qs, -Q30, Q30), ...localSet(L_r0),

      ...localGet(L_a1), ...localGet(L_b2), 0x7e,
      ...localGet(L_b1), ...localGet(L_a2), 0x7e, 0x7c,
      ...localGet(L_c1), ...localGet(L_d2), 0x7e, 0x7c,
      ...localGet(L_d1), ...localGet(L_c2), 0x7e, 0x7d,
      ...i64Const(30), 0x87, ...clampI64(L_qs, -Q30, Q30), ...localSet(L_r1),

      ...localGet(L_a1), ...localGet(L_c2), 0x7e,
      ...localGet(L_b1), ...localGet(L_d2), 0x7e, 0x7d,
      ...localGet(L_c1), ...localGet(L_a2), 0x7e, 0x7c,
      ...localGet(L_d1), ...localGet(L_b2), 0x7e, 0x7c,
      ...i64Const(30), 0x87, ...clampI64(L_qs, -Q30, Q30), ...localSet(L_r2),

      ...localGet(L_a1), ...localGet(L_d2), 0x7e,
      ...localGet(L_b1), ...localGet(L_c2), 0x7e, 0x7c,
      ...localGet(L_c1), ...localGet(L_b2), 0x7e, 0x7d,
      ...localGet(L_d1), ...localGet(L_a2), 0x7e, 0x7c,
      ...i64Const(30), 0x87, ...clampI64(L_qs, -Q30, Q30), ...localSet(L_r3),

      // Store updated s3State
      ...localGet(L_tmp), ...localGet(L_r0), 0xa7, ...i32Store(0),
      ...localGet(L_tmp), ...localGet(L_r1), 0xa7, ...i32Store(4),
      ...localGet(L_tmp), ...localGet(L_r2), 0xa7, ...i32Store(8),
      ...localGet(L_tmp), ...localGet(L_r3), 0xa7, ...i32Store(12),

      // 2. Hopf S^3 -> S^2: bx, by, bz (reuse L_tmp, L_tmp2, L_decay temporarily)
      ...localGet(L_r0), ...localGet(L_r2), 0x7e,
      ...localGet(L_r1), ...localGet(L_r3), 0x7e, 0x7c,
      ...i64Const(1), 0x86, ...i64Const(30), 0x87, ...clampI64ToI32(L_qs, -Q30, Q30), ...localSet(L_tmp), // bx

      ...localGet(L_r1), ...localGet(L_r2), 0x7e,
      ...localGet(L_r0), ...localGet(L_r3), 0x7e, 0x7d,
      ...i64Const(1), 0x86, ...i64Const(30), 0x87, ...clampI64ToI32(L_qs, -Q30, Q30), ...localSet(L_tmp2), // by

      ...localGet(L_r0), ...localGet(L_r0), 0x7e,
      ...localGet(L_r1), ...localGet(L_r1), 0x7e, 0x7c,
      ...localGet(L_r2), ...localGet(L_r2), 0x7e, 0x7d,
      ...localGet(L_r3), ...localGet(L_r3), 0x7e, 0x7d,
      ...i64Const(30), 0x87, ...clampI64ToI32(L_qs, -Q30, Q30), ...localSet(L_decay), // bz

      // cl06Frames[b] = (cl06Frames[b] + 1 + ((bx >> 27) & 3)) & 63
      ...localGet(2), ...i32Load(4), ...localGet(3), 0x6a, ...localTee(L_v0),
      ...localGet(L_v0), ...i32Load8U(0), ...i32Const(1), 0x6a,
      ...localGet(L_tmp), ...i32Const(27), 0x75, ...i32Const(3), 0x71, 0x6a,
      ...i32Const(63), 0x71, ...i32Store8(0),

      // 3. L=4 Spherical Harmonics
      ...localGet(L_tmp), ...localGet(L_tmp2), ...localGet(L_decay), ...localGet(L_shBasisPtr),
      ...callFn(FN_EVAL_SH_L4),

      // 4. Branch: memMode === 0 vs memMode >= 6 (V11-B..F)
      ...localGet(L_memMode), ...i32Const(0), 0x46,
      0x04, 0x40,
      // ---- memMode === 0: original SH-projected 8-mode Delta-Rule ----
      ...i32Const(0), ...localSet(L_h),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_h), ...localGet(L_nh), 0x4e, 0x0d, 1,
          // decayIdx = nh <= 4 ? ((h * 2 + 1) & 7) : (h & 7)
          ...localGet(0), ...i32Load(116), // headDecaysPtr
          ...localGet(L_nh), ...i32Const(4), 0x4c,
          0x04, I32,
            ...localGet(L_h), ...i32Const(1), 0x74, ...i32Const(1), 0x6a, ...i32Const(7), 0x71,
          0x05,
            ...localGet(L_h), ...i32Const(7), 0x71,
          0x0b,
          ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...localSet(L_decay),

          // Compute kSh[0..shm] and qSh[0..shm]
          ...i32Const(0), ...localSet(L_m),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_m), ...localGet(L_shm), 0x4e, 0x0d, 1,
              // wOffBytes = ((h * shm + m) * 25) << 1
              ...localGet(L_h), ...localGet(L_shm), 0x6c, ...localGet(L_m), 0x6a,
              ...localTee(L_tmp2), // h*shm + m
              ...i32Const(50), 0x6c, ...localSet(L_tmp), // byte offset in wShK / wShQ
              ...i64Const(0), ...localSet(L_ks),
              ...i64Const(0), ...localSet(L_qs),
              ...i32Const(0), ...localSet(L_c),
              0x02, 0x40,
                0x03, 0x40,
                  ...localGet(L_c), ...i32Const(25), 0x4e, 0x0d, 1,
                  ...localGet(L_shBasisPtr), ...localGet(L_c), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
                  ...localSet(L_a1), // shj
                  ...localGet(L_ks),
                  ...localGet(1), ...i32Load(8), ...localGet(L_tmp), 0x6a, ...localGet(L_c), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
                  ...localGet(L_a1), 0x7e, 0x7c, ...localSet(L_ks),
                  ...localGet(L_qs),
                  ...localGet(1), ...i32Load(12), ...localGet(L_tmp), 0x6a, ...localGet(L_c), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
                  ...localGet(L_a1), 0x7e, 0x7c, ...localSet(L_qs),
                  ...localGet(L_c), ...i32Const(1), 0x6a, ...localSet(L_c),
                  0x0c, 0,
                0x0b,
              0x0b,
              // kSh[m] = clamp((ks >> 19) + kProj[h*shm+m], -256, 256)
              ...localGet(L_kShPtr), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a,
              ...localGet(L_ks), ...i64Const(19), 0x87,
              ...localGet(L_kProjPtr), ...localGet(L_tmp2), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac, 0x7c,
              ...clampI64ToI32(L_a2, -256, 256), ...i32Store(0),
              // qSh[m] = clamp((qs >> 19) + qProj[h*shm+m], -256, 256)
              ...localGet(L_qShPtr), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a,
              ...localGet(L_qs), ...i64Const(19), 0x87,
              ...localGet(L_qProjPtr), ...localGet(L_tmp2), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac, 0x7c,
              ...clampI64ToI32(L_a2, -256, 256), ...i32Store(0),
              ...localGet(L_m), ...i32Const(1), 0x6a, ...localSet(L_m),
              0x0c, 0,
            0x0b,
          0x0b,

          // Channel loop c = 0..dHead-1
          ...i32Const(0), ...localSet(L_c),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_c), ...localGet(L_dHead), 0x4e, 0x0d, 1,
              // dim = h * dHead + c
              ...localGet(L_h), ...localGet(L_dHead), 0x6c, ...localGet(L_c), 0x6a, ...localSet(L_dim),
              // v0 = clamp(vProj[dim], -2048, 2048)
              ...localGet(L_vProjPtr), ...localGet(L_dim), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
              ...localTee(L_v0), ...i32Const(-2048), 0x48,
              0x04, 0x40, ...i32Const(-2048), ...localSet(L_v0), 0x0b,
              ...localGet(L_v0), ...i32Const(2048), 0x4a,
              0x04, 0x40, ...i32Const(2048), ...localSet(L_v0), 0x0b,

              ...emitShiftConv(),

              // 8-mode bounded shift-only Gated Delta-Rule (native i32, zero overflow!)
              ...localGet(L_hmemPtr), ...localGet(L_dim), ...localGet(L_shm), 0x6c, ...i32Const(2), 0x74, 0x6a,
              ...localSet(L_memBase),
              ...i32Const(0), ...localSet(L_acc32),
              ...i32Const(0), ...localSet(L_m),
              0x02, 0x40,
                0x03, 0x40,
                  ...localGet(L_m), ...localGet(L_shm), 0x4e, 0x0d, 1,
                  // kv = kSh[m] (L_tmp), keep = 256 - |kv| (L_tmp2)
                  ...localGet(L_kShPtr), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
                  ...localTee(L_tmp),
                  ...i32Const(0), 0x48,
                  0x04, I32, ...i32Const(256), ...localGet(L_tmp), 0x6a, // 256 - (-kv) = 256 + kv
                  0x05, ...i32Const(256), ...localGet(L_tmp), 0x6b,      // 256 - kv
                  0x0b, ...localSet(L_tmp2),
                  // next = clamp((((prev * decay) >> 8) * keep) >> 8 + ((kv * v0) >> 6), -16384, 16384)
                  ...localGet(L_memBase), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a, ...localTee(L_wPtr),
                  ...i32Load(0), ...localGet(L_decay), 0x6c, ...i32Const(8), 0x75, // decayed
                  ...localGet(L_tmp2), 0x6c, ...i32Const(8), 0x75,                 // (decayed * keep) >> 8
                  ...localGet(L_tmp), ...localGet(L_v0), 0x6c, ...i32Const(6), 0x75, // wr
                  0x6a, ...localTee(L_tmp2),
                  ...i32Const(-16384), 0x48,
                  0x04, 0x40, ...i32Const(-16384), ...localSet(L_tmp2), 0x0b,
                  ...localGet(L_tmp2), ...i32Const(16384), 0x4a,
                  0x04, 0x40, ...i32Const(16384), ...localSet(L_tmp2), 0x0b,
                  // hmem[memBase + m] = next
                  ...localGet(L_wPtr), ...localGet(L_tmp2), ...i32Store(0),
                  // acc32 += (qSh[m] * next) >> 12
                  ...localGet(L_acc32),
                  ...localGet(L_qShPtr), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
                  ...localGet(L_tmp2), 0x6c, ...i32Const(12), 0x75, 0x6a,
                  ...localSet(L_acc32),
                  ...localGet(L_m), ...i32Const(1), 0x6a, ...localSet(L_m),
                  0x0c, 0,
                0x0b,
              0x0b,

              // mixOut = clamp((i64(acc32) * i64(wShOut[dim])) >> 10, -resLim, resLim)
              ...localGet(L_acc32), 0xac,
              ...localGet(1), ...i32Load(16), ...localGet(L_dim), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
              0x7e, ...i64Const(10), 0x87,
              ...localTee(L_ks), ...localGet(L_a2), 0x53,
              0x04, I32,
                ...i32Const(0), ...localGet(L_resLim), 0x6b,
              0x05,
                ...localGet(L_ks), ...localGet(L_resLim), 0xac, 0x55,
                0x04, I32, ...localGet(L_resLim), 0x05, ...localGet(L_ks), 0xa7, 0x0b,
              0x0b,
              ...localSet(L_mixOut),

              // carrier[dim] = clamp(normed[dim] + convOut + mixOut, -32767, 32767)
              ...localGet(L_carrierPtr), ...localGet(L_dim), ...i32Const(2), 0x74, 0x6a,
              ...localGet(L_a1), ...localGet(L_convOut), 0xac, 0x7c, ...localGet(L_mixOut), 0xac, 0x7c,
              ...clampI64ToI32(L_qs, -32767, 32767), ...i32Store(0),

              ...localGet(L_c), ...i32Const(1), 0x6a, ...localSet(L_c),
              0x0c, 0,
            0x0b,
          0x0b,
          ...localGet(L_h), ...i32Const(1), 0x6a, ...localSet(L_h),
          0x0c, 0,
        0x0b,
      0x0b,
      0x05,
      // ---- memMode >= 6 (V11-B..F, Q18 + QK-Norm + Delayed Write + L1/L3/Bias Gate) ----
      ...i32Const(0), ...localSet(L_h),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_h), ...localGet(L_nh), 0x4e, 0x0d, 1,
          // decayIdx = nh <= 4 ? ((h * 2 + 1) & 7) : (h & 7)
          // For memMode >= 8 read from headDecaysPtr + 32 (Q10), else headDecaysPtr (Q8)
          ...localGet(0), ...i32Load(116),
          ...localGet(L_memMode), ...i32Const(8), 0x4e,
          0x04, I32, ...i32Const(32), 0x05, ...i32Const(0), 0x0b,
          0x6a,
          ...localGet(L_nh), ...i32Const(4), 0x4c,
          0x04, I32,
            ...localGet(L_h), ...i32Const(1), 0x74, ...i32Const(1), 0x6a, ...i32Const(7), 0x71,
          0x05,
            ...localGet(L_h), ...i32Const(7), 0x71,
          0x0b,
          ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...localSet(L_decay),

          // 4a. qkNormHeadQ8Into(kProj + h*shm) -> qSh[m] = curK, kSh[m] = prevKHat[...], prevKHat[...] = curK
          // L_ks = sum(kProj[h*shm+m]^2) as i64
          ...i64Const(0), ...localSet(L_ks),
          ...localGet(L_h), ...localGet(L_shm), 0x6c, ...localSet(L_tmp2), // headBase = h * shm
          ...i32Const(0), ...localSet(L_m),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_m), ...localGet(L_shm), 0x4e, 0x0d, 1,
              ...localGet(L_kProjPtr), ...localGet(L_tmp2), ...localGet(L_m), 0x6a, ...i32Const(2), 0x74, 0x6a,
              ...i32Load(0), 0xac, ...localTee(L_a1), ...localGet(L_a1), 0x7e,
              ...localGet(L_ks), 0x7c, ...localSet(L_ks),
              ...localGet(L_m), ...i32Const(1), 0x6a, ...localSet(L_m),
              0x0c, 0,
            0x0b,
          0x0b,
          ...localGet(L_ks), ...callFn(FN_ISQRT64), ...localSet(L_ks), // r = isqrt(s2)

          // prevBasePtr = prevKHatPtr + (blockIdx * nh * shm + h * shm) * 4
          ...localGet(2), ...i32Load(96),
          ...localGet(3), ...localGet(L_nh), 0x6c, ...localGet(L_shm), 0x6c,
          ...localGet(L_tmp2), 0x6a, ...i32Const(2), 0x74, 0x6a,
          ...localSet(L_wPtr),

          ...i32Const(0), ...localSet(L_m),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_m), ...localGet(L_shm), 0x4e, 0x0d, 1,
              // curK = r > 0 ? i32((i64(kProj[h*shm+m]) * 256) / r) : 0
              ...localGet(L_ks), ...i64Const(0), 0x55,
              0x04, I32,
                ...localGet(L_kProjPtr), ...localGet(L_tmp2), ...localGet(L_m), 0x6a, ...i32Const(2), 0x74, 0x6a,
                ...i32Load(0), 0xac, ...i64Const(256), 0x7e, ...localGet(L_ks), 0x7f, 0xa7,
              0x05,
                ...i32Const(0),
              0x0b,
              ...localSet(L_tmp), // curK
              // qSh[m] = curK
              ...localGet(L_qShPtr), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a, ...localGet(L_tmp), ...i32Store(0),
              // kSh[m] = prevKHat[m]
              ...localGet(L_kShPtr), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a,
              ...localGet(L_wPtr), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a, ...localTee(L_memBase),
              ...i32Load(0), ...i32Store(0),
              // prevKHat[m] = curK
              ...localGet(L_memBase), ...localGet(L_tmp), ...i32Store(0),
              ...localGet(L_m), ...i32Const(1), 0x6a, ...localSet(L_m),
              0x0c, 0,
            0x0b,
          0x0b,

          // 4b. Compute betaQ8 (mode 6: 128; mode 7..8: L1; mode 9: L3; mode 10: L3 + gateBias wShQ[h])
          // Gated when memMode >= 7 && (wAttnQRows == nh || (s3pActive != 0 && wAttnQRows == nh * shm))
          ...localGet(L_memMode), ...i32Const(7), 0x4e,
          ...localGet(L_wAttnQRows), ...localGet(L_nh), 0x46,
          ...localGet(0), ...i32Load(148), ...i32Const(0), 0x47,
          ...localGet(L_wAttnQRows), ...localGet(L_nh), ...localGet(L_shm), 0x6c, 0x46,
          0x71,
          0x72,
          0x71,
          0x04, I32,
            // z = qProj[h]
            ...localGet(L_qProjPtr), ...localGet(L_h), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...localSet(L_tmp),
            ...localGet(L_memMode), ...i32Const(10), 0x4e,
            0x04, 0x40,
              // z = clamp(z + wShQ[h], -4096, 4096)
              ...localGet(L_tmp),
              ...localGet(1), ...i32Load(12), ...localGet(L_h), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0),
              0x6a, 0xac, ...clampI64ToI32(L_qs, -4096, 4096), ...localSet(L_tmp),
            0x0b,
            ...localGet(L_memMode), ...i32Const(9), 0x4e,
            0x04, I32,
              // betaGateQ8L3(z)
              ...localGet(L_tmp), ...i32Const(0), 0x46,
              0x04, I32,
                ...i32Const(128),
              0x05,
                // az = min(|z|, 65535); d64 = 128 + az; d3 = d64^3; t = (268435456 + (d3 >> 1)) / d3; z < 0 ? i32(t) : 256 - i32(t)
                ...localGet(L_tmp), ...i32Const(0), 0x48,
                0x04, I32, ...i32Const(0), ...localGet(L_tmp), 0x6b, 0x05, ...localGet(L_tmp), 0x0b,
                ...localTee(L_tmp2), ...i32Const(65535), 0x4a,
                0x04, I32, ...i32Const(65535), 0x05, ...localGet(L_tmp2), 0x0b,
                0xac, ...i64Const(128), 0x7c, ...localSet(L_d64),
                ...localGet(L_d64), ...localGet(L_d64), 0x7e, ...localGet(L_d64), 0x7e, ...localSet(L_qs), // d3
                ...i64Const(268435456), ...localGet(L_qs), ...i64Const(1), 0x87, 0x7c, ...localGet(L_qs), 0x7f, 0xa7, // t
                ...localSet(L_tmp2),
                ...localGet(L_tmp), ...i32Const(0), 0x48,
                0x04, I32, ...localGet(L_tmp2), 0x05, ...i32Const(256), ...localGet(L_tmp2), 0x6b, 0x0b,
              0x0b,
            0x05,
              // betaGateQ8L1(z): num = z * 128; den = 64 + |z|; half = den >> 1; delta = (num + (num >= 0 ? half : -half)) / den; clamp(128 + delta, 0, 256)
              ...localGet(L_tmp), 0xac, ...i64Const(128), 0x7e, ...localSet(L_ks), // num
              ...localGet(L_tmp), ...i32Const(0), 0x48,
              0x04, I32, ...i32Const(0), ...localGet(L_tmp), 0x6b, 0x05, ...localGet(L_tmp), 0x0b,
              0xac, ...i64Const(64), 0x7c, ...localTee(L_d64), // den
              ...i64Const(1), 0x87, ...localSet(L_qs), // half = den / 2
              ...localGet(L_ks),
              ...localGet(L_ks), ...i64Const(0), 0x59,
              0x04, I64, ...localGet(L_qs), 0x05, ...i64Const(0), ...localGet(L_qs), 0x7d, 0x0b,
              0x7c, ...localGet(L_d64), 0x7f,
              ...i64Const(128), 0x7c, ...clampI64ToI32(L_qs, 0, 256),
            0x0b,
          0x05,
            ...i32Const(128),
          0x0b,
          ...localSet(L_betaQ8),

          // If last block, record lastHeadBeta[h] and clear headMemSq accumulator
          ...localGet(3), ...localGet(L_nb), ...i32Const(1), 0x6b, 0x46,
          0x04, 0x40,
            ...localGet(2), ...i32Load(100), ...localGet(L_h), ...i32Const(2), 0x74, 0x6a,
            ...localGet(L_betaQ8), ...i32Store(0),
          0x0b,
          ...i64Const(0), ...localSet(L_hmSq64),

          // 4c. Channel loop c = 0..dHead-1
          ...i32Const(0), ...localSet(L_c),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_c), ...localGet(L_dHead), 0x4e, 0x0d, 1,
              ...localGet(L_h), ...localGet(L_dHead), 0x6c, ...localGet(L_c), 0x6a, ...localSet(L_dim),
              // v0 = clamp(vProj[dim], -2048, 2048)
              ...localGet(L_vProjPtr), ...localGet(L_dim), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
              ...localTee(L_v0), ...i32Const(-2048), 0x48,
              0x04, 0x40, ...i32Const(-2048), ...localSet(L_v0), 0x0b,
              ...localGet(L_v0), ...i32Const(2048), 0x4a,
              0x04, 0x40, ...i32Const(2048), ...localSet(L_v0), 0x0b,

              ...emitShiftConv(),

              // hmemBase = hmemPtr + dim * shm * 4
              ...localGet(L_hmemPtr), ...localGet(L_dim), ...localGet(L_shm), 0x6c, ...i32Const(2), 0x74, 0x6a,
              ...localSet(L_memBase),

              // Pass 1 over modes: decayQ18 / decayQ18Q10 into dmArr[m] and accumulate vold64
              ...i64Const(0), ...localSet(L_vold64),
              ...i32Const(0), ...localSet(L_m),
              0x02, 0x40,
                0x03, 0x40,
                  ...localGet(L_m), ...localGet(L_shm), 0x4e, 0x0d, 1,
                  ...localGet(L_memBase), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
                  ...localTee(L_ks), // x (i64)
                  ...localGet(L_decay), 0xac, 0x7e, ...localSet(L_a2), // prod64 = x * decay
                  ...localGet(L_memMode), ...i32Const(8), 0x4e,
                  0x04, I64,
                    ...localGet(L_a2),
                    ...localGet(L_ks), ...i64Const(0), 0x59,
                    0x04, I64, ...i64Const(512), 0x05, ...i64Const(-512), 0x0b,
                    0x7c, ...i64Const(1024), 0x7f,
                  0x05,
                    ...localGet(L_a2),
                    ...localGet(L_ks), ...i64Const(0), 0x59,
                    0x04, I64, ...i64Const(128), 0x05, ...i64Const(-128), 0x0b,
                    0x7c, ...i64Const(256), 0x7f,
                  0x0b,
                  ...localTee(L_qs), // dm (i64)
                  // dmArr[m] = i32(dm)
                  ...localGet(2), ...i32Load(108), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a,
                  ...localGet(L_qs), 0xa7, ...i32Store(0),
                  // vold64 += i64(kSh[m]) * dm
                  ...localGet(L_vold64),
                  ...localGet(L_kShPtr), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
                  ...localGet(L_qs), 0x7e, 0x7c, ...localSet(L_vold64),
                  ...localGet(L_m), ...i32Const(1), 0x6a, ...localSet(L_m),
                  0x0c, 0,
                0x0b,
              0x0b,

              // err64 = clamp(i64(v0) - (vold64 >> 18), -2048, 2048)
              ...localGet(L_v0), 0xac, ...localGet(L_vold64), ...i64Const(18), 0x87, 0x7d,
              ...clampI64(L_qs, -2048, 2048), ...localSet(L_err64),

              // Pass 2 over modes: update hmem, accumulate acc64 = sum(qSh[m] * next) and hmSq64
              ...i64Const(0), ...localSet(L_d64), // acc64
              ...i32Const(0), ...localSet(L_m),
              0x02, 0x40,
                0x03, 0x40,
                  ...localGet(L_m), ...localGet(L_shm), 0x4e, 0x0d, 1,
                  // next = clamp(dmArr[m] + ((betaQ8 * kSh[m] * err) >> 6), -4194304, 4194304)
                  ...localGet(2), ...i32Load(108), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
                  ...localGet(L_betaQ8), 0xac,
                  ...localGet(L_kShPtr), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac, 0x7e,
                  ...localGet(L_err64), 0x7e, ...i64Const(6), 0x87, 0x7c,
                  ...clampI64(L_qs, -4_194_304, 4_194_304), ...localSet(L_ks), // next (i64)
                  // hmem[memBase + m] = i32(next)
                  ...localGet(L_memBase), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a,
                  ...localGet(L_ks), 0xa7, ...i32Store(0),
                  // if last block: hmSq64 += next * next
                  ...localGet(3), ...localGet(L_nb), ...i32Const(1), 0x6b, 0x46,
                  0x04, 0x40,
                    ...localGet(L_hmSq64), ...localGet(L_ks), ...localGet(L_ks), 0x7e, 0x7c, ...localSet(L_hmSq64),
                  0x0b,
                  // acc64 += i64(qSh[m]) * next
                  ...localGet(L_d64),
                  ...localGet(L_qShPtr), ...localGet(L_m), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
                  ...localGet(L_ks), 0x7e, 0x7c, ...localSet(L_d64),
                  ...localGet(L_m), ...i32Const(1), 0x6a, ...localSet(L_m),
                  0x0c, 0,
                0x0b,
              0x0b,

              // mixOut = clamp(((acc64 >> 18) * i64(wShOut[dim])) >> 10, -resLim, resLim)
              ...localGet(L_d64), ...i64Const(18), 0x87,
              ...localGet(1), ...i32Load(16), ...localGet(L_dim), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
              0x7e, ...i64Const(10), 0x87,
              ...localTee(L_ks),
              ...i64Const(0), ...localGet(L_resLim), 0xac, 0x7d, 0x53,
              0x04, I32,
                ...i32Const(0), ...localGet(L_resLim), 0x6b,
              0x05,
                ...localGet(L_ks), ...localGet(L_resLim), 0xac, 0x55,
                0x04, I32, ...localGet(L_resLim), 0x05, ...localGet(L_ks), 0xa7, 0x0b,
              0x0b,
              ...localSet(L_mixOut),

              // carrier[dim] = clamp(normed[dim] + convOut + mixOut, -32767, 32767)
              ...localGet(L_carrierPtr), ...localGet(L_dim), ...i32Const(2), 0x74, 0x6a,
              ...localGet(L_a1), ...localGet(L_convOut), 0xac, 0x7c, ...localGet(L_mixOut), 0xac, 0x7c,
              ...clampI64ToI32(L_qs, -32767, 32767), ...i32Store(0),

              ...localGet(L_c), ...i32Const(1), 0x6a, ...localSet(L_c),
              0x0c, 0,
            0x0b,
          0x0b,

          // If last block, store hmSq64 into lastHeadMemSqPtr + h*8
          ...localGet(3), ...localGet(L_nb), ...i32Const(1), 0x6b, 0x46,
          0x04, 0x40,
            ...localGet(2), ...i32Load(104), ...localGet(L_h), ...i32Const(3), 0x74, 0x6a,
            ...localGet(L_hmSq64), ...i64Store(0),
          0x0b,

          ...localGet(L_h), ...i32Const(1), 0x6a, ...localSet(L_h),
          0x0c, 0,
        0x0b,
      0x0b,
      0x0b,
      // 5. Optional Pillar 3 --s3-primary step (immediately after V11-F + conv, before router/experts)
      ...localGet(0), ...i32Load(148), ...i32Const(0), 0x47,
      0x04, 0x40,
        ...localGet(0), ...localGet(1), ...localGet(2), ...localGet(3), ...callFn(FN_S3_PRIMARY_STEP),
      0x0b,
      0x0b,
    ]);
  })();

  // --------------------------------------------------------------------------
  // FN 11: run_block_range(modelDescPtr, stateDescPtr, bStart, bEnd) -> ()
  // --------------------------------------------------------------------------
  const fnRunBlockRange = (() => {
    // Params: 0=mDesc, 1=sDesc, 2=bStart, 3=bEnd
    // i32 locals (4..33 -> 30 locals):
    const L_isV10 = 4, L_d = 5, L_inter = 6, L_sInter = 7, L_ne = 8;
    const L_qkRows = 9, L_resLim = 10, L_dBytes = 11;
    const L_b = 12, L_bDesc = 13, L_i = 14, L_k = 15;
    const L_carrier = 16, L_normed = 17, L_actPos = 18, L_actNeg = 19;
    const L_hidden = 20, L_expOut = 21, L_scoresPtr = 22;
    const L_best0 = 23, L_best1 = 24, L_s0 = 25, L_s1 = 26;
    const L_w0 = 27, L_w1 = 28, L_eid = 29, L_wQ15 = 30;
    const L_tmp = 31, L_tmp2 = 32, L_matOff = 33;
    // i64 locals (34..35 -> 2 locals):
    const L_tmp64 = 34, L_diff64 = 35;

    return wrapBody([
      2,
      30, I32,
      2, I64,
      ...localGet(0), ...i32Load(0), ...i32Const(UORL_V10_VERSION), 0x46, ...localSet(L_isV10),
      ...localGet(0), ...i32Load(8), ...localSet(L_d),
      ...localGet(0), ...i32Load(12), ...localSet(L_inter),
      ...localGet(0), ...i32Load(16), ...localSet(L_sInter),
      ...localGet(0), ...i32Load(20), ...localSet(L_ne),
      ...localGet(0), ...i32Load(24), ...localGet(0), ...i32Load(36), 0x6c, ...localSet(L_qkRows),
      ...localGet(0), ...i32Load(40), ...localSet(L_resLim),
      ...localGet(0), ...i32Load(100), ...localSet(L_dBytes),

      ...localGet(1), ...i32Load(16), ...localSet(L_carrier),
      ...localGet(1), ...i32Load(20), ...localSet(L_normed),
      ...localGet(1), ...i32Load(44), ...localSet(L_actPos),
      ...localGet(1), ...i32Load(48), ...localSet(L_actNeg),
      ...localGet(1), ...i32Load(24), ...localSet(L_hidden),
      ...localGet(1), ...i32Load(32), ...localSet(L_expOut),
      ...localGet(1), ...i32Load(92), ...localGet(0), ...i32Load(36), ...i32Const(3), 0x74, 0x6a,
      ...localSet(L_scoresPtr),

      ...localGet(2), ...localSet(L_b),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_b), ...localGet(3), 0x4e, 0x0d, 1,
          // bDesc = blockDescsPtr + b * 160
          ...localGet(0), ...i32Load(48), ...localGet(L_b), ...i32Const(160), 0x6c, 0x6a, ...localSet(L_bDesc),

          // Pre-norm + INT4 encode
          ...localGet(L_carrier), ...localGet(L_normed), ...localGet(L_d), ...callFn(FN_RMSNORM),
          ...localGet(L_normed), ...localGet(L_d), ...localGet(L_actPos), ...localGet(L_actNeg),
          ...i32Const(0), ...localGet(L_dBytes), ...callFn(FN_ENCODE_INT4),

          // wAttnQ (guard rows = min(modelDesc.wAttnQRows, qkRows) for memMode >= 6), wAttnK, wAttnV
          ...localGet(0), ...i32Load(124), ...localTee(L_tmp), ...localGet(L_qkRows), 0x4a,
          0x04, I32, ...localGet(L_qkRows), 0x05, ...localGet(L_tmp), 0x0b,
          ...localTee(L_tmp), ...i32Const(0), 0x4a,
          0x04, 0x40,
            ...localGet(L_bDesc), ...i32Load(24), ...localGet(L_bDesc), ...i32Load(28), ...localGet(L_bDesc), ...i32Load(32),
            ...i32Const(0), ...localGet(L_actPos), ...localGet(L_actNeg), ...localGet(1), ...i32Load(72),
            ...localGet(L_tmp), ...localGet(L_dBytes), ...i32Const(8), ...i32Const(0), ...callFn(FN_MATVEC_INT4),
          0x0b,

          ...localGet(L_bDesc), ...i32Load(36), ...localGet(L_bDesc), ...i32Load(40), ...localGet(L_bDesc), ...i32Load(44),
          ...i32Const(0), ...localGet(L_actPos), ...localGet(L_actNeg), ...localGet(1), ...i32Load(76),
          ...localGet(L_qkRows), ...localGet(L_dBytes), ...i32Const(8), ...i32Const(0), ...callFn(FN_MATVEC_INT4),

          ...localGet(L_bDesc), ...i32Load(48), ...localGet(L_bDesc), ...i32Load(52), ...localGet(L_bDesc), ...i32Load(56),
          ...i32Const(0), ...localGet(L_actPos), ...localGet(L_actNeg), ...localGet(1), ...i32Load(80),
          ...localGet(L_d), ...localGet(L_dBytes), ...i32Const(8), ...i32Const(0), ...callFn(FN_MATVEC_INT4),

          // Hopf + SH + Conv + Delta-Rule
          ...localGet(0), ...localGet(L_bDesc), ...localGet(1), ...localGet(L_b), ...callFn(FN_HOPF_STEP),

          // Mid-norm + INT4 encode (also populates actI16 for v10 E8/Ham2/Tile4!)
          ...localGet(L_carrier), ...localGet(L_normed), ...localGet(L_d), ...callFn(FN_RMSNORM),
          ...localGet(L_normed), ...localGet(L_d), ...localGet(L_actPos), ...localGet(L_actNeg),
          ...localGet(L_isV10), 0x04, I32, ...localGet(1), ...i32Load(84), 0x05, ...i32Const(0), 0x0b,
          ...localGet(L_dBytes), ...callFn(FN_ENCODE_INT4),

          // Zero expertOut[0..d]
          ...i32Const(0), ...localSet(L_i),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_i), ...localGet(L_d), 0x4e, 0x0d, 1,
              ...localGet(L_expOut), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Const(0), ...i32Store(0),
              ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
              0x0c, 0,
            0x0b,
          0x0b,

          // Shared Always-On Expert (if sharedInter > 0)
          ...localGet(L_sInter), ...i32Const(0), 0x4a,
          0x04, 0x40,
            ...localGet(L_bDesc), ...i32Load(72), ...localGet(L_bDesc), ...i32Load(76), ...localGet(L_bDesc), ...i32Load(80),
            ...i32Const(0), ...localGet(L_actPos), ...localGet(L_actNeg), ...localGet(1), ...i32Load(28),
            ...localGet(L_sInter), ...localGet(L_dBytes), ...i32Const(6), ...i32Const(1), ...callFn(FN_MATVEC_INT4),
            ...localGet(1), ...i32Load(28), ...localGet(L_sInter), ...localGet(1), ...i32Load(56),
            ...localGet(0), ...i32Load(104),
            ...callFn(FN_ENCODE_UINT4),
            ...localGet(L_bDesc), ...i32Load(84), ...localGet(L_bDesc), ...i32Load(88), ...localGet(L_bDesc), ...i32Load(92),
            ...localGet(1), ...i32Load(56), ...localGet(L_expOut),
            ...localGet(L_d), ...localGet(0), ...i32Load(104), ...i32Const(8), ...i32Const(0),
            ...callFn(FN_MATVEC_UINT4_ACCUM),
          0x0b,

          // Stage 3C MoE 2I x 2I path (skips wGate top-2 completely!) vs top-2 routed path
          ...localGet(0), ...i32Load(184),
          0x04, 0x40,
            ...localGet(0), ...localGet(L_bDesc), ...localGet(1), ...localGet(L_b), ...callFn(FN_MOE_2I2I_STEP),
          0x05,
            // wGate routing scores -> scoresPtr (mode 2, shift 8, bias=routerBias)
            ...localGet(L_bDesc), ...i32Load(60), ...localGet(L_bDesc), ...i32Load(64), ...localGet(L_bDesc), ...i32Load(68),
            ...localGet(L_bDesc), ...i32Load(20), ...localGet(L_actPos), ...localGet(L_actNeg), ...localGet(L_scoresPtr),
            ...localGet(L_ne), ...localGet(L_dBytes), ...i32Const(8), ...i32Const(2), ...callFn(FN_MATVEC_INT4),

            // Top-2 argmax over scoresPtr[0..ne]
            ...i32Const(0), ...localSet(L_best0),
            ...i32Const(1), ...localSet(L_best1),
            ...i32Const(-2147483648), ...localSet(L_s0),
            ...i32Const(-2147483648), ...localSet(L_s1),
            ...i32Const(0), ...localSet(L_i),
            0x02, 0x40,
              0x03, 0x40,
                ...localGet(L_i), ...localGet(L_ne), 0x4e, 0x0d, 1,
                ...localGet(L_scoresPtr), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...localTee(L_tmp),
                ...localGet(L_s0), 0x4a,
                0x04, 0x40,
                  ...localGet(L_s0), ...localSet(L_s1),
                  ...localGet(L_best0), ...localSet(L_best1),
                  ...localGet(L_tmp), ...localSet(L_s0),
                  ...localGet(L_i), ...localSet(L_best0),
                0x05,
                  ...localGet(L_tmp), ...localGet(L_s1), 0x4a,
                  ...localGet(L_i), ...localGet(L_best0), 0x47, 0x71,
                  0x04, 0x40,
                    ...localGet(L_tmp), ...localSet(L_s1),
                    ...localGet(L_i), ...localSet(L_best1),
                  0x0b,
                0x0b,
                ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
                0x0c, 0,
              0x0b,
            0x0b,
            ...localGet(L_best0), ...localGet(L_best1), 0x46,
            0x04, 0x40,
              ...localGet(L_best0), ...i32Const(1), 0x6a, ...localGet(L_ne), 0x6f, ...localSet(L_best1),
            0x0b,
            ...localGet(L_s0), 0xac, ...localGet(L_s1), 0xac, 0x7d,
            ...clampI64(L_tmp64, 0, 1024), ...localSet(L_diff64),
            ...i32Const(16384),
            ...localGet(L_diff64), ...i64Const(14336), 0x7e, ...i64Const(10), 0x87, 0xa7,
            0x6a, ...localTee(L_w0),
            ...i32Const(32768), ...localGet(L_w0), 0x6b, ...localSet(L_w1),
            0x1a,

            // Routed Top-2 Experts (k = 0, 1)
            ...i32Const(0), ...localSet(L_k),
            0x02, 0x40,
              0x03, 0x40,
                ...localGet(L_k), ...i32Const(2), 0x4e, 0x0d, 1,
                ...localGet(L_k),
                0x04, 0x40,
                  ...localGet(L_best1), ...localSet(L_eid),
                  ...localGet(L_w1), ...localSet(L_wQ15),
                0x05,
                  ...localGet(L_best0), ...localSet(L_eid),
                  ...localGet(L_w0), ...localSet(L_wQ15),
                0x0b,

                ...localGet(L_isV10),
                0x04, 0x40,
                  ...localGet(L_b), ...localGet(L_ne), 0x6c, ...localGet(L_eid), 0x6a,
                  ...i32Const(1), 0x74, ...localGet(0), ...i32Load(96), 0x6c, ...localSet(L_matOff),
                  // Dispatch Tile4 (4) vs Ham2 (3) vs E8 (1)
                  ...localGet(0), ...i32Load(164), ...i32Const(UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4), 0x46,
                  0x04, 0x40,
                    // Tile4 SIMD up (mode 1) directly on actI16
                    ...localGet(0), ...i32Load(176), // b4SimdLutPtr
                    ...localGet(L_bDesc), ...i32Load(144), // tile4UpCbScaledPtr
                    ...localGet(0), ...i32Load(180), // kTiles
                    ...localGet(0), ...i32Load(84), ...localGet(L_matOff), ...i32Const(32), 0x6c, 0x6a,
                    ...localGet(0), ...i32Load(88), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
                    ...localGet(0), ...i32Load(92), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
                    ...localGet(1), ...i32Load(84), // actI16Ptr
                    ...localGet(L_hidden),
                    ...localGet(L_inter),
                    ...localGet(L_d), ...i32Const(6), 0x76,
                    ...i32Const(1), ...i32Const(0),
                    ...callFn(FN_TILE4_MATVEC_SIMD),
                  0x05,
                    ...localGet(0), ...i32Load(164), ...i32Const(UORL_V10_WEIGHT_CODE_HOPF2I_HAM2), 0x46,
                    0x04, 0x40,
                      // Ham2 up: 48 B/grp Plane I, 16 B/grp Plane Q, 2 B/grp Plane G
                      ...localGet(0), ...i32Load(168), // zaPtr
                      ...localGet(0), ...i32Load(172), // zbPtr
                      ...localGet(0), ...i32Load(84), ...localGet(L_matOff), ...i32Const(48), 0x6c, 0x6a,
                      ...localGet(0), ...i32Load(88), ...localGet(L_matOff), ...i32Const(4), 0x74, 0x6a,
                      ...localGet(0), ...i32Load(92), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
                      ...localGet(1), ...i32Load(84),
                      ...localGet(L_hidden),
                      ...localGet(L_inter),
                      ...localGet(L_d), ...i32Const(6), 0x76,
                      ...callFn(FN_HAM2_UP),
                    0x05,
                      // E8 up: 16 B/grp Plane I, 4 B/grp Plane Q, 2 B/grp Plane G
                      ...localGet(0), ...i32Load(80),
                      ...localGet(0), ...i32Load(84), ...localGet(L_matOff), ...i32Const(4), 0x74, 0x6a,
                      ...localGet(0), ...i32Load(88), ...localGet(L_matOff), ...i32Const(2), 0x74, 0x6a,
                      ...localGet(0), ...i32Load(92), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
                      ...localGet(1), ...i32Load(84),
                      ...localGet(L_hidden),
                      ...localGet(L_inter),
                      ...localGet(L_d), ...i32Const(6), 0x76,
                      ...callFn(FN_E8_UP),
                    0x0b,
                  0x0b,
                  // Quantize hidden -> hidI16 (and moeHqbPtr i32 for Tile4)
                  ...localGet(1), ...i32Load(88), ...localSet(L_tmp2),
                  ...i32Const(0), ...localSet(L_i),
                  0x02, 0x40,
                    0x03, 0x40,
                      ...localGet(L_i), ...localGet(L_inter), 0x4e, 0x0d, 1,
                      ...localGet(L_hidden), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
                      ...localTee(L_tmp), ...i32Const(0), 0x4a,
                      0x04, I32,
                        ...localGet(L_tmp), ...i32Const(3), 0x6c, ...i32Const(128), 0x6a, ...i32Const(8), 0x75,
                        ...localTee(L_tmp), ...i32Const(7), 0x4a,
                        0x04, I32, ...i32Const(7), 0x05, ...localGet(L_tmp), 0x0b,
                      0x05,
                        ...i32Const(0),
                      0x0b,
                      ...localSet(L_tmp),
                      ...localGet(L_tmp2), ...localGet(L_i), ...i32Const(1), 0x74, 0x6a, ...localGet(L_tmp), ...i32Store16(0),
                      ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
                      0x0c, 0,
                    0x0b,
                  0x0b,
                  ...localGet(L_matOff), ...localGet(0), ...i32Load(96), 0x6a, ...localSet(L_matOff),
                  ...localGet(0), ...i32Load(164), ...i32Const(UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4), 0x46,
                  0x04, 0x40,
                    // Tile4 SIMD down accum i32 (mode 2) directly on hidI16
                    ...localGet(0), ...i32Load(176), // b4SimdLutPtr
                    ...localGet(L_bDesc), ...i32Load(148), // tile4DownCbScaledPtr
                    ...localGet(0), ...i32Load(180), // kTiles
                    ...localGet(0), ...i32Load(84), ...localGet(L_matOff), ...i32Const(32), 0x6c, 0x6a,
                    ...localGet(0), ...i32Load(88), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
                    ...localGet(0), ...i32Load(92), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
                    ...localGet(1), ...i32Load(88), // hidI16Ptr
                    ...localGet(L_expOut),
                    ...localGet(L_d),
                    ...localGet(L_inter), ...i32Const(6), 0x76,
                    ...i32Const(2), ...localGet(L_wQ15),
                    ...callFn(FN_TILE4_MATVEC_SIMD),
                  0x05,
                    ...localGet(0), ...i32Load(164), ...i32Const(UORL_V10_WEIGHT_CODE_HOPF2I_HAM2), 0x46,
                    0x04, 0x40,
                      // Ham2 down accum
                      ...localGet(0), ...i32Load(168),
                      ...localGet(0), ...i32Load(172),
                      ...localGet(0), ...i32Load(84), ...localGet(L_matOff), ...i32Const(48), 0x6c, 0x6a,
                      ...localGet(0), ...i32Load(88), ...localGet(L_matOff), ...i32Const(4), 0x74, 0x6a,
                      ...localGet(0), ...i32Load(92), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
                      ...localGet(1), ...i32Load(88),
                      ...localGet(L_expOut),
                      ...localGet(L_d),
                      ...localGet(L_inter), ...i32Const(6), 0x76,
                      ...localGet(L_wQ15),
                      ...callFn(FN_HAM2_DOWN_ACCUM),
                    0x05,
                      // E8 down accum
                      ...localGet(0), ...i32Load(80),
                      ...localGet(0), ...i32Load(84), ...localGet(L_matOff), ...i32Const(4), 0x74, 0x6a,
                      ...localGet(0), ...i32Load(88), ...localGet(L_matOff), ...i32Const(2), 0x74, 0x6a,
                      ...localGet(0), ...i32Load(92), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
                      ...localGet(1), ...i32Load(88),
                      ...localGet(L_expOut),
                      ...localGet(L_d),
                      ...localGet(L_inter), ...i32Const(6), 0x76,
                      ...localGet(L_wQ15),
                      ...callFn(FN_E8_DOWN_ACCUM),
                    0x0b,
                  0x0b,
                0x05,
                  ...localGet(L_bDesc), ...i32Load(96), ...localGet(L_eid), ...i32Const(12), 0x6c, 0x6a, ...localSet(L_tmp),
                  ...localGet(L_tmp), ...i32Load(0), ...localGet(L_tmp), ...i32Load(4), ...localGet(L_tmp), ...i32Load(8),
                  ...i32Const(0), ...localGet(L_actPos), ...localGet(L_actNeg), ...localGet(L_hidden),
                  ...localGet(L_inter), ...localGet(L_dBytes), ...i32Const(6), ...i32Const(1),
                  ...callFn(FN_MATVEC_INT4),
                  ...localGet(L_hidden), ...localGet(L_inter), ...localGet(1), ...i32Load(52),
                  ...localGet(0), ...i32Load(108),
                  ...callFn(FN_ENCODE_UINT4),
                  ...localGet(L_bDesc), ...i32Load(100), ...localGet(L_eid), ...i32Const(12), 0x6c, 0x6a, ...localSet(L_tmp),
                  ...localGet(L_tmp), ...i32Load(0), ...localGet(L_tmp), ...i32Load(4), ...localGet(L_tmp), ...i32Load(8),
                  ...localGet(1), ...i32Load(52), ...localGet(L_expOut),
                  ...localGet(L_d), ...localGet(0), ...i32Load(108), ...i32Const(8), ...localGet(L_wQ15),
                  ...callFn(FN_MATVEC_UINT4_ACCUM),
                0x0b,

                ...localGet(L_k), ...i32Const(1), 0x6a, ...localSet(L_k),
                0x0c, 0,
              0x0b,
            0x0b,
          0x0b,

          // Expert residual: carrier[i] = clamp(normed[i] + clamp(expertOut[i], -resLim, resLim), -32767, 32767)
          ...i32Const(0), ...localGet(L_resLim), 0x6b, ...localSet(L_tmp2),
          ...i32Const(0), ...localSet(L_i),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_i), ...localGet(L_d), 0x4e, 0x0d, 1,
              ...localGet(L_expOut), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
              ...localTee(L_tmp), ...localGet(L_tmp2), 0x48,
              0x04, 0x40, ...localGet(L_tmp2), ...localSet(L_tmp), 0x0b,
              ...localGet(L_tmp), ...localGet(L_resLim), 0x4a,
              0x04, 0x40, ...localGet(L_resLim), ...localSet(L_tmp), 0x0b,
              ...localGet(L_carrier), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a,
              ...localGet(L_normed), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
              ...localGet(L_tmp), 0xac, 0x7c,
              ...clampI64ToI32(L_tmp64, -32767, 32767), ...i32Store(0),
              ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
              0x0c, 0,
            0x0b,
          0x0b,

          ...localGet(L_b), ...i32Const(1), 0x6a, ...localSet(L_b),
          0x0c, 0,
        0x0b,
      0x0b,
      0x0b,
    ]);
  })();

  // --------------------------------------------------------------------------
  // FN 12: forward_step_full(modelDescPtr, stateDescPtr, tokenId, penaltyPtr) -> bestTok
  // --------------------------------------------------------------------------
  const fnForwardStep = (() => {
    // Params: 0=mDesc, 1=sDesc, 2=tokenId, 3=penaltyPtr
    // i32 locals (4..22 -> 19 locals):
    const L_nb = 4, L_d = 5, L_roDim = 6, L_dBytes = 7;
    const L_carrier = 8, L_normed = 9, L_actPos = 10, L_actNeg = 11;
    const L_i = 12, L_tmp = 13;
    const L_s3bActive = 14, L_nLow = 15, L_nUp = 16, L_stride = 17, L_wUpInjPtr = 18;
    const L_tokPos = 19, L_accPtr = 20, L_prevUpPtr = 21, L_scratchPtr = 22;
    // i64 locals (23..26 -> 4 locals):
    const L_sum64 = 23, L_half64 = 24, L_s64 = 25, L_tmp64 = 26;

    return wrapBody([
      2,
      19, I32,
      4, I64,
      // Load model header fields
      ...localGet(0), ...i32Load(4), ...localSet(L_nb),
      ...localGet(0), ...i32Load(8), ...localSet(L_d),
      ...localGet(0), ...i32Load(32), ...localSet(L_roDim),
      ...localGet(0), ...i32Load(100), ...localSet(L_dBytes),

      // Load frequently used state pointers
      ...localGet(1), ...i32Load(16), ...localSet(L_carrier),
      ...localGet(1), ...i32Load(20), ...localSet(L_normed),
      ...localGet(1), ...i32Load(44), ...localSet(L_actPos),
      ...localGet(1), ...i32Load(48), ...localSet(L_actNeg),

      // 1. Token embedding lookup: carrier[i] = embedQ8[tid * d + i]
      ...localGet(2), ...localGet(0), ...i32Load(28), 0x6f,
      ...localGet(0), ...i32Load(28), 0x6a,
      ...localGet(0), ...i32Load(28), 0x6f,
      ...localGet(L_d), 0x6c, ...i32Const(1), 0x74,
      ...localGet(0), ...i32Load(44), 0x6a, ...localSet(L_tmp),
      ...i32Const(0), ...localSet(L_i),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_i), ...localGet(L_d), 0x4e, 0x0d, 1,
          ...localGet(L_carrier), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a,
          ...localGet(L_tmp), ...localGet(L_i), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0),
          ...i32Store(0),
          ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
          0x0c, 0,
        0x0b,
      0x0b,

      // 2. Geometric blocks: flat 0..nb or Stage 3B temporal R4-on-R4 streaming schedule
      ...localGet(0), ...i32Load(128), ...localSet(L_s3bActive),
      ...localGet(L_s3bActive),
      0x04, 0x40,
        ...localGet(0), ...i32Load(132), ...localSet(L_nLow),
        ...localGet(0), ...i32Load(136), ...localSet(L_nUp),
        ...localGet(0), ...i32Load(140), ...localSet(L_stride),
        ...localGet(0), ...i32Load(144), ...localSet(L_wUpInjPtr),
        ...localGet(1), ...i32Load(112), ...i32Load(0), ...localSet(L_tokPos),
        ...localGet(1), ...i32Load(116), ...localSet(L_accPtr),
        ...localGet(1), ...i32Load(120), ...localSet(L_prevUpPtr),
        ...localGet(1), ...i32Load(124), ...localSet(L_scratchPtr),

        // 2a. Lower R4 blocks 0..nLow
        ...localGet(0), ...localGet(1), ...i32Const(0), ...localGet(L_nLow), ...callFn(FN_RUN_BLOCK_RANGE),

        // 2b. Accumulate lower_car into chunk_accum and inject causal c-1 Upper signal when tokPos >= stride
        ...i32Const(0), ...localSet(L_i),
        0x02, 0x40,
          0x03, 0x40,
            ...localGet(L_i), ...localGet(L_d), 0x4e, 0x0d, 1,
            ...localGet(L_carrier), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...localSet(L_tmp),
            // acc[i] += i64(carrier[i])
            ...localGet(L_accPtr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a,
            ...localGet(L_accPtr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...i64Load(0),
            ...localGet(L_tmp), 0xac, 0x7c,
            ...i64Store(0),
            // if tokPos >= stride: carrier[i] = clamp(carrier[i] + ((prevUp[i] * wUpInj[i]) >> 10), -32767, 32767)
            ...localGet(L_tokPos), ...localGet(L_stride), 0x4e,
            0x04, 0x40,
              ...localGet(L_carrier), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a,
              ...localGet(L_tmp), 0xac,
              ...localGet(L_prevUpPtr), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
              ...localGet(L_wUpInjPtr), ...localGet(L_i), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
              0x7e, ...i64Const(10), 0x87, 0x7c,
              ...clampI64ToI32(L_tmp64, -32767, 32767),
              ...i32Store(0),
            0x0b,
            ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
            0x0c, 0,
          0x0b,
        0x0b,

        // 2c. At chunk boundary ((tokPos % stride) == stride - 1), run Upper R4 over pooled chunk
        ...localGet(L_tokPos), ...localGet(L_stride), 0x6f, ...localGet(L_stride), ...i32Const(1), 0x6b, 0x46,
        0x04, 0x40,
          ...localGet(L_stride), 0xac, ...localSet(L_s64),
          ...localGet(L_stride), ...i32Const(1), 0x76, 0xac, ...localSet(L_half64),
          ...i32Const(0), ...localSet(L_i),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_i), ...localGet(L_d), 0x4e, 0x0d, 1,
              // scratch[i] = carrier[i]
              ...localGet(L_scratchPtr), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a,
              ...localGet(L_carrier), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
              ...i32Store(0),
              // carrier[i] = clamp(round_half_away(acc[i] / stride), -32767, 32767)
              ...localGet(L_accPtr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...i64Load(0), ...localSet(L_sum64),
              ...localGet(L_carrier), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a,
              ...localGet(L_sum64), ...i64Const(0), 0x59,
              0x04, I64,
                ...localGet(L_sum64), ...localGet(L_half64), 0x7c, ...localGet(L_s64), 0x7f,
              0x05,
                ...localGet(L_sum64), ...localGet(L_half64), 0x7d, ...localGet(L_s64), 0x7f,
              0x0b,
              ...clampI64ToI32(L_tmp64, -32767, 32767),
              ...i32Store(0),
              // acc[i] = 0
              ...localGet(L_accPtr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...i64Const(0), ...i64Store(0),
              ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
              0x0c, 0,
            0x0b,
          0x0b,

          // Upper R4 blocks nLow..nLow+nUp
          ...localGet(0), ...localGet(1), ...localGet(L_nLow), ...localGet(L_nLow), ...localGet(L_nUp), 0x6a,
          ...callFn(FN_RUN_BLOCK_RANGE),

          // Save prevUp = carrier, restore carrier = scratch
          ...i32Const(0), ...localSet(L_i),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_i), ...localGet(L_d), 0x4e, 0x0d, 1,
              ...localGet(L_prevUpPtr), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a,
              ...localGet(L_carrier), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
              ...i32Store(0),
              ...localGet(L_carrier), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a,
              ...localGet(L_scratchPtr), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
              ...i32Store(0),
              ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
              0x0c, 0,
            0x0b,
          0x0b,
        0x0b,

        // 2d. Post R4 blocks nLow+nUp..nb
        ...localGet(0), ...localGet(1), ...localGet(L_nLow), ...localGet(L_nUp), 0x6a, ...localGet(L_nb),
        ...callFn(FN_RUN_BLOCK_RANGE),

        // 2e. s3bTokPos += 1
        ...localGet(1), ...i32Load(112), ...localGet(L_tokPos), ...i32Const(1), 0x6a, ...i32Store(0),
      0x05,
        ...localGet(0), ...localGet(1), ...i32Const(0), ...localGet(L_nb), ...callFn(FN_RUN_BLOCK_RANGE),
      0x0b,

      // 3. Final RMSNorm + Readout Projection + Fused Vocab Argmax
      ...localGet(L_carrier), ...localGet(L_normed), ...localGet(L_d), ...callFn(FN_RMSNORM),
      ...localGet(L_normed), ...localGet(L_d), ...localGet(L_actPos), ...localGet(L_actNeg),
      ...i32Const(0), ...localGet(L_dBytes), ...callFn(FN_ENCODE_INT4),

      // roProj (mode 0, shift 8, clamp -4096..4096)
      ...localGet(0), ...i32Load(52), ...localGet(0), ...i32Load(56), ...localGet(0), ...i32Load(60),
      ...i32Const(0), ...localGet(L_actPos), ...localGet(L_actNeg), ...localGet(1), ...i32Load(36),
      ...localGet(L_roDim), ...localGet(L_dBytes), ...i32Const(8), ...i32Const(0),
      ...callFn(FN_MATVEC_INT4),

      // rmsNorm(roVec -> roNormed) + encode_int4(roNormed -> roPos/roNeg)
      ...localGet(1), ...i32Load(36), ...localGet(1), ...i32Load(40), ...localGet(L_roDim), ...callFn(FN_RMSNORM),
      ...localGet(1), ...i32Load(40), ...localGet(L_roDim),
      ...localGet(1), ...i32Load(60), ...localGet(1), ...i32Load(64),
      ...i32Const(0), ...localGet(0), ...i32Load(112),
      ...callFn(FN_ENCODE_INT4),

      // Fused SIMD128 two-stage 256-cell CSR readout (when csrActive==1 && penaltyPtr==0),
      // otherwise full-vocab SIMD128 argmax (with optional repetition penaltyPtr).
      ...localGet(0), ...i32Load(204), ...localGet(3), 0x45, 0x71,
      0x04, I32,
        ...localGet(0), ...localGet(1),
        ...localGet(0), ...i32Load(64), ...localGet(0), ...i32Load(68),
        ...localGet(0), ...i32Load(72), ...localGet(0), ...i32Load(76),
        ...localGet(1), ...i32Load(60), ...localGet(1), ...i32Load(64),
        ...localGet(0), ...i32Load(28),
        ...localGet(0), ...i32Load(112),
        ...callFn(FN_CSR_ARGMAX_VOCAB),
      0x05,
        ...localGet(0), ...i32Load(64), ...localGet(0), ...i32Load(68),
        ...localGet(0), ...i32Load(72), ...localGet(0), ...i32Load(76),
        ...localGet(1), ...i32Load(60), ...localGet(1), ...i32Load(64),
        ...localGet(3),
        ...localGet(0), ...i32Load(28),
        ...localGet(0), ...i32Load(112),
        ...callFn(FN_VOCAB_ARGMAX_INT4),
      0x0b,
      0x0b,
    ]);
  })();

  // --------------------------------------------------------------------------
  // FN 13: cayley_s3_q30(v0, v1, v2, outPtr) -> ()
  // Exact mirror of `uor_r4_core::s3_harmonics::cayley_s3_q30`.
  // --------------------------------------------------------------------------
  const fnCayleyS3Q30 = (() => {
    // Params: 0=v0(i32), 1=v1(i32), 2=v2(i32), 3=outPtr(i32)
    // i64 locals: 4=b1, 5=b2, 6=b3, 7=vSq, 8=denom
    const ONE_SQ = 1n << 30n;
    return wrapBody([
      1, 5, I64,
      ...localGet(0), 0xac, ...localSet(4),
      ...localGet(1), 0xac, ...localSet(5),
      ...localGet(2), 0xac, ...localSet(6),
      ...localGet(4), ...localGet(4), 0x7e,
      ...localGet(5), ...localGet(5), 0x7e, 0x7c,
      ...localGet(6), ...localGet(6), 0x7e, 0x7c,
      ...localTee(7),
      ...i64Const(ONE_SQ), 0x7c, ...localSet(8),
      // out[0] = ((one_sq - v_sq) * q30) / denom
      ...localGet(3),
      ...i64Const(ONE_SQ), ...localGet(7), 0x7d, ...i64Const(30), 0x86, ...localGet(8), 0x7f, 0xa7,
      ...i32Store(0),
      // out[1..3] = (2 * v_k * q15 * q30) / denom = (v_k << 46) / denom
      ...localGet(3), ...localGet(4), ...i64Const(46), 0x86, ...localGet(8), 0x7f, 0xa7, ...i32Store(4),
      ...localGet(3), ...localGet(5), ...i64Const(46), 0x86, ...localGet(8), 0x7f, 0xa7, ...i32Store(8),
      ...localGet(3), ...localGet(6), ...i64Const(46), 0x86, ...localGet(8), 0x7f, 0xa7, ...i32Store(12),
      0x0b,
    ]);
  })();

  // --------------------------------------------------------------------------
  // FN 14: isqrt_norm_s3_q30(p0, p1, p2, p3, outPtr) -> ()
  // Exact 128-bit square-sum + even-shift reduction matching Rust `isqrt_norm_s3_q30`.
  // --------------------------------------------------------------------------
  const fnIsqrtNormS3Q30 = (() => {
    // Params: 0=p0(i64), 1=p1(i64), 2=p2(i64), 3=p3(i64), 4=outPtr(i32)
    // i64 locals (5..17 -> 13 locals):
    const L_sumLo = 5, L_sumHi = 6, L_ap = 7, L_lo32 = 8, L_hi32 = 9;
    const L_pLo = 10, L_pHi = 11, L_mid = 12, L_tmp = 13, L_shiftPairs = 14;
    const L_s = 15, L_reduced = 16, L_n = 17;
    const Q30 = 1 << 30;
    const addSq = (pLocal: number) => [
      // ap = p < 0 ? -p : p
      ...localGet(pLocal), ...i64Const(0), 0x53,
      0x04, I64, ...i64Const(0), ...localGet(pLocal), 0x7d, 0x05, ...localGet(pLocal), 0x0b,
      ...localTee(L_ap),
      ...i64Const(0xffff_ffffn), 0x83, ...localSet(L_lo32),
      ...localGet(L_ap), ...i64Const(32), 0x88, ...localSet(L_hi32),
      ...localGet(L_lo32), ...localGet(L_lo32), 0x7e, ...localSet(L_pLo),
      ...localGet(L_lo32), ...localGet(L_hi32), 0x7e, ...localSet(L_mid),
      ...localGet(L_hi32), ...localGet(L_hi32), 0x7e, ...localSet(L_pHi),
      // tmp = mid << 33; pLo += tmp; if (pLo <u tmp) pHi += 1; pHi += mid >>u 31
      ...localGet(L_mid), ...i64Const(33), 0x86, ...localSet(L_tmp),
      ...localGet(L_pLo), ...localGet(L_tmp), 0x7c, ...localTee(L_pLo),
      ...localGet(L_tmp), 0x54,
      0x04, 0x40, ...localGet(L_pHi), ...i64Const(1), 0x7c, ...localSet(L_pHi), 0x0b,
      ...localGet(L_pHi), ...localGet(L_mid), ...i64Const(31), 0x88, 0x7c, ...localSet(L_pHi),
      // sumLo += pLo; if (sumLo <u pLo) sumHi += 1; sumHi += pHi
      ...localGet(L_sumLo), ...localGet(L_pLo), 0x7c, ...localTee(L_sumLo),
      ...localGet(L_pLo), 0x54,
      0x04, 0x40, ...localGet(L_sumHi), ...i64Const(1), 0x7c, ...localSet(L_sumHi), 0x0b,
      ...localGet(L_sumHi), ...localGet(L_pHi), 0x7c, ...localSet(L_sumHi),
    ];
    const storeUnit = (pLocal: number, off: number) => [
      ...localGet(4),
      ...localGet(pLocal), ...i64Const(30), 0x86, ...localGet(L_n), 0x7f,
      ...clampI64ToI32(L_tmp, -Q30, Q30),
      ...i32Store(off),
    ];
    return wrapBody([
      1, 13, I64,
      ...i64Const(0), ...localSet(L_sumLo),
      ...i64Const(0), ...localSet(L_sumHi),
      ...addSq(0), ...addSq(1), ...addSq(2), ...addSq(3),
      // if sumHi == 0 && sumLo == 0 -> [Q30_ONE, 0, 0, 0]
      ...localGet(L_sumHi), 0x50, ...localGet(L_sumLo), 0x50, 0x71,
      0x04, 0x40,
        ...localGet(4), ...i32Const(Q30), ...i32Store(0),
        ...localGet(4), ...i32Const(0), ...i32Store(4),
        ...localGet(4), ...i32Const(0), ...i32Store(8),
        ...localGet(4), ...i32Const(0), ...i32Store(12),
        0x0f,
      0x0b,
      // if sumHi != 0: scale down by even bit shift
      ...localGet(L_sumHi), ...i64Const(0), 0x52,
      0x04, 0x40,
        // extra = (128 - clz(sumHi)) - 63 = 65 - clz(sumHi)
        ...i64Const(65), ...localGet(L_sumHi), 0x79, 0x7d,
        // shiftPairs = (extra + 1) >> 1
        ...i64Const(1), 0x7c, ...i64Const(1), 0x88, ...localTee(L_shiftPairs),
        ...i64Const(1), 0x86, ...localSet(L_s),
        // reduced = s >= 64 ? (sumHi >>u (s - 64)) : ((sumLo >>u s) | (sumHi << (64 - s)))
        ...localGet(L_s), ...i64Const(64), 0x59,
        0x04, I64,
          ...localGet(L_sumHi), ...localGet(L_s), ...i64Const(64), 0x7d, 0x88,
        0x05,
          ...localGet(L_sumLo), ...localGet(L_s), 0x88,
          ...localGet(L_sumHi), ...i64Const(64), ...localGet(L_s), 0x7d, 0x86,
          0x84,
        0x0b,
        ...localSet(L_reduced),
        ...localGet(L_reduced), ...callFn(FN_ISQRT64), ...localGet(L_shiftPairs), 0x86, ...localSet(L_n),
      0x05,
        ...localGet(L_sumLo), ...callFn(FN_ISQRT64), ...localSet(L_n),
      0x0b,
      ...localGet(L_n), 0x50,
      0x04, 0x40,
        ...localGet(4), ...i32Const(Q30), ...i32Store(0),
        ...localGet(4), ...i32Const(0), ...i32Store(4),
        ...localGet(4), ...i32Const(0), ...i32Store(8),
        ...localGet(4), ...i32Const(0), ...i32Store(12),
        0x0f,
      0x0b,
      ...storeUnit(0, 0),
      ...storeUnit(1, 4),
      ...storeUnit(2, 8),
      ...storeUnit(3, 12),
      0x0b,
    ]);
  })();

  // --------------------------------------------------------------------------
  // FN 15: s3_primary_step(modelDescPtr, blkDescPtr, stateDescPtr, blockIdx) -> ()
  // Exact pure-integer mirror of `uor_r4_core::s3_harmonics::s3_primary_step_exact`.
  // --------------------------------------------------------------------------
  const fnS3PrimaryStep = (() => {
    const Q30 = 1 << 30;
    const I64_MIN = -(1n << 63n);
    // Params: 0=mDesc, 1=bDesc, 2=sDesc, 3=blockIdx
    // i32 locals (4..43 -> 40 locals):
    const L_d = 4, L_nh = 5, L_dHead = 6, L_couplingK = 7;
    const L_quatsPtr = 8, L_relLutPtr = 9;
    const L_wRotorPtr = 10, L_omegaHeadPtr = 11, L_classTblPtr = 12, L_gateS3Ptr = 13;
    const L_normedPtr = 14, L_carrierPtr = 15, L_qProjPtr = 16, L_vProjPtr = 17;
    const L_tokPosPtr = 18, L_tokPos = 19, L_pos = 20, L_winLen = 21;
    const L_chunkPrefixPtr = 22, L_qLocalPtr = 23;
    const L_histKIdxPtr = 24, L_histKGainPtr = 25, L_histVQ8Ptr = 26;
    const L_qRotorPtr = 27, L_dqPtr = 28, L_phasorsPtr = 29, L_aU64Ptr = 30, L_wQ14Ptr = 31;
    const L_h = 32, L_i = 33, L_c = 34, L_dt = 35;
    const L_tmp = 36, L_tmp2 = 37, L_tmp3 = 38, L_iq = 39, L_ik = 40, L_rqQ8 = 41, L_rkQ8 = 42, L_pastSlot = 43;
    // i64 locals (44..67 -> 24 locals):
    const L_a0 = 44, L_a1 = 45, L_a2 = 46, L_a3 = 47;
    const L_b0 = 48, L_b1 = 49, L_b2 = 50, L_b3 = 51;
    const L_p0 = 52, L_p1 = 53, L_p2 = 54, L_p3 = 55;
    const L_om0 = 56, L_om1 = 57, L_om2 = 58;
    const L_acc = 59, L_denom = 60, L_bestDot = 61, L_dot = 62, L_fxH = 63, L_fyH = 64, L_rSq = 65, L_kGain = 66, L_tmp64 = 67;

    // Emit normalized quaternion multiply: out = isqrt_norm_s3_q30(qmul_q30(ptrA, ptrB))
    const emitQmulNormPtrs = (ptrAExpr: number[], ptrBExpr: number[], outExpr: number[]) => [
      ...ptrAExpr, ...localSet(L_tmp),
      ...localGet(L_tmp), ...i32Load(0), 0xac, ...localSet(L_a0),
      ...localGet(L_tmp), ...i32Load(4), 0xac, ...localSet(L_a1),
      ...localGet(L_tmp), ...i32Load(8), 0xac, ...localSet(L_a2),
      ...localGet(L_tmp), ...i32Load(12), 0xac, ...localSet(L_a3),
      ...ptrBExpr, ...localSet(L_tmp2),
      ...localGet(L_tmp2), ...i32Load(0), 0xac, ...localSet(L_b0),
      ...localGet(L_tmp2), ...i32Load(4), 0xac, ...localSet(L_b1),
      ...localGet(L_tmp2), ...i32Load(8), 0xac, ...localSet(L_b2),
      ...localGet(L_tmp2), ...i32Load(12), 0xac, ...localSet(L_b3),
      // p0 = (a0*b0 - a1*b1 - a2*b2 - a3*b3) >> 30
      ...localGet(L_a0), ...localGet(L_b0), 0x7e,
      ...localGet(L_a1), ...localGet(L_b1), 0x7e, 0x7d,
      ...localGet(L_a2), ...localGet(L_b2), 0x7e, 0x7d,
      ...localGet(L_a3), ...localGet(L_b3), 0x7e, 0x7d,
      ...i64Const(30), 0x87,
      // p1 = (a0*b1 + a1*b0 + a2*b3 - a3*b2) >> 30
      ...localGet(L_a0), ...localGet(L_b1), 0x7e,
      ...localGet(L_a1), ...localGet(L_b0), 0x7e, 0x7c,
      ...localGet(L_a2), ...localGet(L_b3), 0x7e, 0x7c,
      ...localGet(L_a3), ...localGet(L_b2), 0x7e, 0x7d,
      ...i64Const(30), 0x87,
      // p2 = (a0*b2 - a1*b3 + a2*b0 + a3*b1) >> 30
      ...localGet(L_a0), ...localGet(L_b2), 0x7e,
      ...localGet(L_a1), ...localGet(L_b3), 0x7e, 0x7d,
      ...localGet(L_a2), ...localGet(L_b0), 0x7e, 0x7c,
      ...localGet(L_a3), ...localGet(L_b1), 0x7e, 0x7c,
      ...i64Const(30), 0x87,
      // p3 = (a0*b3 + a1*b2 - a2*b1 + a3*b0) >> 30
      ...localGet(L_a0), ...localGet(L_b3), 0x7e,
      ...localGet(L_a1), ...localGet(L_b2), 0x7e, 0x7c,
      ...localGet(L_a2), ...localGet(L_b1), 0x7e, 0x7d,
      ...localGet(L_a3), ...localGet(L_b0), 0x7e, 0x7c,
      ...i64Const(30), 0x87,
      ...outExpr,
      ...callFn(FN_ISQRT_NORM_S3_Q30),
    ];

    // Emit omega row dot (16 elements, >> 8, clamp [-8192, 8192]) into dst64
    const emitOmegaRow = (cIdx: number, dst64: number) => [
      ...i64Const(0), ...localSet(L_acc),
      // wBase = wRotorPtr + ((h * 3 + cIdx) * 16) * 2
      ...localGet(L_wRotorPtr),
      ...localGet(L_h), ...i32Const(3), 0x6c, ...i32Const(cIdx), 0x6a, ...i32Const(5), 0x74, 0x6a,
      ...localSet(L_tmp),
      // xBase = normedPtr + h * dHead * 4
      ...localGet(L_normedPtr),
      ...localGet(L_h), ...localGet(L_dHead), 0x6c, ...i32Const(2), 0x74, 0x6a,
      ...localSet(L_tmp2),
      ...i32Const(0), ...localSet(L_i),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_i), ...i32Const(16), 0x4e, 0x0d, 1,
          ...localGet(L_acc),
          ...localGet(L_tmp2), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
          ...localGet(L_tmp), ...localGet(L_i), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
          0x7e, 0x7c, ...localSet(L_acc),
          ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
          0x0c, 0,
        0x0b,
      0x0b,
      ...localGet(L_acc), ...i64Const(8), 0x87,
      ...clampI64(L_tmp64, -8192, 8192),
      ...localSet(dst64),
    ];

    // Rotate raw[4] by qRotor[h] into L_p0..L_p3 (clamped [-32767, 32767]), compute r_q8 -> dstR, argmax 2I -> dstIdx
    const emitRotNormAndQuant2I = (rawPtrExpr: number[], dstR: number, dstIdx: number) => [
      ...rawPtrExpr, ...localSet(L_tmp),
      ...localGet(L_tmp), ...i32Load(0), 0xac, ...localSet(L_b0),
      ...localGet(L_tmp), ...i32Load(4), 0xac, ...localSet(L_b1),
      ...localGet(L_tmp), ...i32Load(8), 0xac, ...localSet(L_b2),
      ...localGet(L_tmp), ...i32Load(12), 0xac, ...localSet(L_b3),
      // p0..p3 = clamp((rot * raw) >> 28, -32767, 32767)
      ...localGet(L_a0), ...localGet(L_b0), 0x7e,
      ...localGet(L_a1), ...localGet(L_b1), 0x7e, 0x7d,
      ...localGet(L_a2), ...localGet(L_b2), 0x7e, 0x7d,
      ...localGet(L_a3), ...localGet(L_b3), 0x7e, 0x7d,
      ...i64Const(28), 0x87, ...clampI64(L_tmp64, -32767, 32767), ...localSet(L_p0),
      ...localGet(L_a0), ...localGet(L_b1), 0x7e,
      ...localGet(L_a1), ...localGet(L_b0), 0x7e, 0x7c,
      ...localGet(L_a2), ...localGet(L_b3), 0x7e, 0x7c,
      ...localGet(L_a3), ...localGet(L_b2), 0x7e, 0x7d,
      ...i64Const(28), 0x87, ...clampI64(L_tmp64, -32767, 32767), ...localSet(L_p1),
      ...localGet(L_a0), ...localGet(L_b2), 0x7e,
      ...localGet(L_a1), ...localGet(L_b3), 0x7e, 0x7d,
      ...localGet(L_a2), ...localGet(L_b0), 0x7e, 0x7c,
      ...localGet(L_a3), ...localGet(L_b1), 0x7e, 0x7c,
      ...i64Const(28), 0x87, ...clampI64(L_tmp64, -32767, 32767), ...localSet(L_p2),
      ...localGet(L_a0), ...localGet(L_b3), 0x7e,
      ...localGet(L_a1), ...localGet(L_b2), 0x7e, 0x7c,
      ...localGet(L_a2), ...localGet(L_b1), 0x7e, 0x7d,
      ...localGet(L_a3), ...localGet(L_b0), 0x7e, 0x7c,
      ...i64Const(28), 0x87, ...clampI64(L_tmp64, -32767, 32767), ...localSet(L_p3),
      // r = clamp(isqrt(p0^2+p1^2+p2^2+p3^2), 0, 1024)
      ...localGet(L_p0), ...localGet(L_p0), 0x7e,
      ...localGet(L_p1), ...localGet(L_p1), 0x7e, 0x7c,
      ...localGet(L_p2), ...localGet(L_p2), 0x7e, 0x7c,
      ...localGet(L_p3), ...localGet(L_p3), 0x7e, 0x7c,
      ...callFn(FN_ISQRT64), ...clampI64ToI32(L_tmp64, 0, 1024), ...localSet(dstR),
      // argmax over 120 quats_q15
      ...i32Const(0), ...localSet(dstIdx),
      ...i64Const(I64_MIN), ...localSet(L_bestDot),
      ...i32Const(0), ...localSet(L_i),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_i), ...i32Const(120), 0x4e, 0x0d, 1,
          ...localGet(L_quatsPtr), ...localGet(L_i), ...i32Const(4), 0x74, 0x6a, ...localSet(L_tmp2),
          ...localGet(L_p0), ...localGet(L_tmp2), ...i32Load(0), 0xac, 0x7e,
          ...localGet(L_p1), ...localGet(L_tmp2), ...i32Load(4), 0xac, 0x7e, 0x7c,
          ...localGet(L_p2), ...localGet(L_tmp2), ...i32Load(8), 0xac, 0x7e, 0x7c,
          ...localGet(L_p3), ...localGet(L_tmp2), ...i32Load(12), 0xac, 0x7e, 0x7c,
          ...localTee(L_dot), ...localGet(L_bestDot), 0x55,
          0x04, 0x40,
            ...localGet(L_dot), ...localSet(L_bestDot),
            ...localGet(L_i), ...localSet(dstIdx),
          0x0b,
          ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
          0x0c, 0,
        0x0b,
      0x0b,
    ];

    return wrapBody([
      2,
      40, I32,
      24, I64,
      // Load metadata & pointers
      ...localGet(0), ...i32Load(8), ...localSet(L_d),
      ...localGet(0), ...i32Load(24), ...localSet(L_nh),
      ...localGet(L_d), ...localGet(L_nh), 0x6d, ...localSet(L_dHead),
      ...localGet(0), ...i32Load(152), ...localSet(L_couplingK),
      ...localGet(0), ...i32Load(156), ...localSet(L_quatsPtr),
      ...localGet(0), ...i32Load(160), ...localSet(L_relLutPtr),
      ...localGet(1), ...i32Load(104), ...localSet(L_wRotorPtr),
      ...localGet(1), ...i32Load(108), ...localSet(L_omegaHeadPtr),
      ...localGet(1), ...i32Load(112), ...localSet(L_classTblPtr),
      ...localGet(1), ...i32Load(116), ...localSet(L_gateS3Ptr),
      ...localGet(2), ...i32Load(20), ...localSet(L_normedPtr),
      ...localGet(2), ...i32Load(16), ...localSet(L_carrierPtr),
      ...localGet(2), ...i32Load(72), ...localSet(L_qProjPtr),
      ...localGet(2), ...i32Load(80), ...localSet(L_vProjPtr),
      // Per-block persistent state pointers
      ...localGet(2), ...i32Load(128), ...localGet(3), ...i32Const(2), 0x74, 0x6a, ...localTee(L_tokPosPtr),
      ...i32Load(0), ...localTee(L_tokPos),
      ...i32Const(63), 0x71, ...localSet(L_pos),
      ...localGet(L_tokPos), ...i32Const(64), 0x48,
      0x04, I32, ...localGet(L_tokPos), 0x05, ...i32Const(64), 0x0b,
      ...localSet(L_winLen),
      // chunkPrefixPtr = base + b * nh * 16
      ...localGet(2), ...i32Load(132), ...localGet(3), ...localGet(L_nh), 0x6c, ...i32Const(4), 0x74, 0x6a, ...localSet(L_chunkPrefixPtr),
      // qLocalPtr = base + b * nh * 16
      ...localGet(2), ...i32Load(136), ...localGet(3), ...localGet(L_nh), 0x6c, ...i32Const(4), 0x74, 0x6a, ...localSet(L_qLocalPtr),
      // histKIdxPtr = base + b * 64 * nh
      ...localGet(2), ...i32Load(140), ...localGet(3), ...localGet(L_nh), 0x6c, ...i32Const(6), 0x74, 0x6a, ...localSet(L_histKIdxPtr),
      // histKGainPtr = base + b * 64 * nh * 4
      ...localGet(2), ...i32Load(144), ...localGet(3), ...localGet(L_nh), 0x6c, ...i32Const(8), 0x74, 0x6a, ...localSet(L_histKGainPtr),
      // histVQ8Ptr = base + b * 64 * nh * dHead * 2 (= b * 64 * d * 2 = b * d * 128)
      ...localGet(2), ...i32Load(148), ...localGet(3), ...localGet(L_d), 0x6c, ...i32Const(7), 0x74, 0x6a, ...localSet(L_histVQ8Ptr),
      // Scratch pointers
      ...localGet(2), ...i32Load(152), ...localTee(L_qRotorPtr),
      ...localGet(L_nh), ...i32Const(4), 0x74, 0x6a, ...localSet(L_dqPtr),
      ...localGet(2), ...i32Load(156), ...localSet(L_phasorsPtr),
      ...localGet(2), ...i32Load(160), ...localSet(L_aU64Ptr),
      ...localGet(2), ...i32Load(164), ...localSet(L_wQ14Ptr),

      // ---- Steps 1 & 2: omega projection + chunked Q30 SU(2) + S^1 rotor ----
      ...i32Const(0), ...localSet(L_h),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_h), ...localGet(L_nh), 0x4e, 0x0d, 1,
          // if pos == 0: qLocal[h] = [Q30_ONE, 0, 0, 0]
          ...localGet(L_pos), 0x45,
          0x04, 0x40,
            ...localGet(L_qLocalPtr), ...localGet(L_h), ...i32Const(4), 0x74, 0x6a, ...localTee(L_tmp),
            ...i32Const(Q30), ...i32Store(0),
            ...localGet(L_tmp), ...i32Const(0), ...i32Store(4),
            ...localGet(L_tmp), ...i32Const(0), ...i32Store(8),
            ...localGet(L_tmp), ...i32Const(0), ...i32Store(12),
          0x0b,
          ...emitOmegaRow(0, L_om0),
          ...emitOmegaRow(1, L_om1),
          ...emitOmegaRow(2, L_om2),
          // v = [clamp(om0 + omegaHead[h], -32768, 32768), clamp(om1, ...), clamp(om2, ...)]
          ...localGet(L_om0),
          ...localGet(L_omegaHeadPtr), ...localGet(L_h), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac, 0x7c,
          ...clampI64ToI32(L_tmp64, -32768, 32768),
          ...localGet(L_om1), ...clampI64ToI32(L_tmp64, -32768, 32768),
          ...localGet(L_om2), ...clampI64ToI32(L_tmp64, -32768, 32768),
          ...localGet(L_dqPtr),
          ...callFn(FN_CAYLEY_S3_Q30),
          // qLocal[h] = isqrt_norm(qLocal[h] * dq)
          ...emitQmulNormPtrs(
            [...localGet(L_qLocalPtr), ...localGet(L_h), ...i32Const(4), 0x74, 0x6a],
            [...localGet(L_dqPtr)],
            [...localGet(L_qLocalPtr), ...localGet(L_h), ...i32Const(4), 0x74, 0x6a]
          ),
          // qRotor[h] = isqrt_norm(chunkPrefix[h] * qLocal[h])
          ...emitQmulNormPtrs(
            [...localGet(L_chunkPrefixPtr), ...localGet(L_h), ...i32Const(4), 0x74, 0x6a],
            [...localGet(L_qLocalPtr), ...localGet(L_h), ...i32Const(4), 0x74, 0x6a],
            [...localGet(L_qRotorPtr), ...localGet(L_h), ...i32Const(4), 0x74, 0x6a]
          ),
          ...localGet(L_h), ...i32Const(1), 0x6a, ...localSet(L_h),
          0x0c, 0,
        0x0b,
      0x0b,

      // ---- Chunk boundary Kuramoto cross-head coupling (pos == 63) ----
      ...localGet(L_pos), ...i32Const(63), 0x46,
      0x04, 0x40,
        ...localGet(L_couplingK), 0x45,
        0x04, 0x40,
          // coupling_k == 0: chunkPrefix = qRotor
          ...localGet(L_nh), ...i32Const(2), 0x74, ...localSet(L_tmp3), // total i32 words = nh * 4
          ...i32Const(0), ...localSet(L_i),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_i), ...localGet(L_tmp3), 0x4e, 0x0d, 1,
              ...localGet(L_chunkPrefixPtr), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a,
              ...localGet(L_qRotorPtr), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
              ...i32Store(0),
              ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
              0x0c, 0,
            0x0b,
          0x0b,
        0x05,
          // Compute Hopf fiber_u1 phasors for every head
          ...i32Const(0), ...localSet(L_h),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_h), ...localGet(L_nh), 0x4e, 0x0d, 1,
              ...localGet(L_qRotorPtr), ...localGet(L_h), ...i32Const(4), 0x74, 0x6a, ...localTee(L_tmp),
              ...i32Load(0), 0xac, ...localSet(L_a0),
              ...localGet(L_tmp), ...i32Load(4), 0xac, ...localSet(L_a1),
              ...localGet(L_a0), ...localGet(L_a0), 0x7e,
              ...localGet(L_a1), ...localGet(L_a1), 0x7e, 0x7c, ...localTee(L_rSq),
              ...i64Const(0), 0x55,
              0x04, 0x40,
                ...localGet(L_rSq), ...callFn(FN_ISQRT64), ...localSet(L_acc),
                ...localGet(L_phasorsPtr), ...localGet(L_h), ...i32Const(3), 0x74, 0x6a, ...localTee(L_tmp2),
                ...localGet(L_a0), ...i64Const(30), 0x86, ...localGet(L_acc), 0x7f, ...clampI64ToI32(L_tmp64, -Q30, Q30), ...i32Store(0),
                ...localGet(L_tmp2),
                ...localGet(L_a1), ...i64Const(30), 0x86, ...localGet(L_acc), 0x7f, ...clampI64ToI32(L_tmp64, -Q30, Q30), ...i32Store(4),
              0x05,
                ...localGet(L_phasorsPtr), ...localGet(L_h), ...i32Const(3), 0x74, 0x6a, ...localTee(L_tmp2),
                ...i32Const(Q30), ...i32Store(0),
                ...localGet(L_tmp2), ...i32Const(0), ...i32Store(4),
              0x0b,
              ...localGet(L_h), ...i32Const(1), 0x6a, ...localSet(L_h),
              0x0c, 0,
            0x0b,
          0x0b,
          // Apply Kuramoto coupling delta to chunkPrefix
          ...i32Const(0), ...localSet(L_h),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_h), ...localGet(L_nh), 0x4e, 0x0d, 1,
              ...localGet(L_phasorsPtr), ...localGet(L_h), ...i32Const(3), 0x74, 0x6a, ...localTee(L_tmp),
              ...i32Load(0), 0xac, ...localSet(L_fxH),
              ...localGet(L_tmp), ...i32Load(4), 0xac, ...localSet(L_fyH),
              ...i64Const(0), ...localSet(L_acc),
              ...i32Const(0), ...localSet(L_i),
              0x02, 0x40,
                0x03, 0x40,
                  ...localGet(L_i), ...localGet(L_nh), 0x4e, 0x0d, 1,
                  ...localGet(L_phasorsPtr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...localTee(L_tmp2),
                  ...i32Load(4), 0xac, ...localGet(L_fxH), 0x7e,
                  ...localGet(L_tmp2), ...i32Load(0), 0xac, ...localGet(L_fyH), 0x7e, 0x7d,
                  ...i64Const(30), 0x87,
                  ...localGet(L_acc), 0x7c, ...localSet(L_acc),
                  ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
                  0x0c, 0,
                0x0b,
              0x0b,
              // mean_q15 = (sin_sum_q30 / nh) >> 15; coup_h = i32((mean_q15 * k_q15) >> 15)
              ...localGet(L_acc), ...localGet(L_nh), 0xac, 0x7f, ...i64Const(15), 0x87,
              ...localGet(L_couplingK), 0xad, 0x7e, ...i64Const(15), 0x87,
              ...clampI64ToI32(L_tmp64, -32768, 32768),
              ...i32Const(0), ...i32Const(0), ...localGet(L_dqPtr),
              ...callFn(FN_CAYLEY_S3_Q30),
              ...emitQmulNormPtrs(
                [...localGet(L_qRotorPtr), ...localGet(L_h), ...i32Const(4), 0x74, 0x6a],
                [...localGet(L_dqPtr)],
                [...localGet(L_chunkPrefixPtr), ...localGet(L_h), ...i32Const(4), 0x74, 0x6a]
              ),
              ...localGet(L_h), ...i32Const(1), 0x6a, ...localSet(L_h),
              0x0c, 0,
            0x0b,
          0x0b,
        0x0b,
      0x0b,

      // ---- Steps 3 & 4: 2I quantize + W=64 cubic rational S^3 9-class attention + ring push ----
      ...i32Const(0), ...localSet(L_h),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_h), ...localGet(L_nh), 0x4e, 0x0d, 1,
          // Load qRotor[h] into L_a0..L_a3
          ...localGet(L_qRotorPtr), ...localGet(L_h), ...i32Const(4), 0x74, 0x6a, ...localSet(L_tmp3),
          ...localGet(L_tmp3), ...i32Load(0), 0xac, ...localSet(L_a0),
          ...localGet(L_tmp3), ...i32Load(4), 0xac, ...localSet(L_a1),
          ...localGet(L_tmp3), ...i32Load(8), 0xac, ...localSet(L_a2),
          ...localGet(L_tmp3), ...i32Load(12), 0xac, ...localSet(L_a3),
          // Q: q_proj[8 + h*4]
          ...emitRotNormAndQuant2I(
            [...localGet(L_qProjPtr), ...i32Const(8), ...localGet(L_h), ...i32Const(2), 0x74, 0x6a, ...i32Const(2), 0x74, 0x6a],
            L_rqQ8, L_iq
          ),
          // K: q_proj[8 + 4*nh + h*4]
          ...emitRotNormAndQuant2I(
            [...localGet(L_qProjPtr), ...i32Const(8), ...localGet(L_nh), ...i32Const(2), 0x74, 0x6a, ...localGet(L_h), ...i32Const(2), 0x74, 0x6a, ...i32Const(2), 0x74, 0x6a],
            L_rkQ8, L_ik
          ),
          // if winLen > 0: attend over dt = 1..=winLen
          ...localGet(L_winLen), ...i32Const(0), 0x4a,
          0x04, 0x40,
            ...i64Const(0), ...localSet(L_denom),
            // iqRowPtr = relLutPtr + iq * 120
            ...localGet(L_relLutPtr), ...localGet(L_iq), ...i32Const(120), 0x6c, 0x6a, ...localSet(L_tmp3),
            ...i32Const(1), ...localSet(L_dt),
            0x02, 0x40,
              0x03, 0x40,
                ...localGet(L_dt), ...localGet(L_winLen), 0x4a, 0x0d, 1,
                ...localGet(L_tokPos), ...localGet(L_dt), 0x6b, ...i32Const(63), 0x71, ...localSet(L_pastSlot),
                // pastOff = pastSlot * nh + h
                ...localGet(L_pastSlot), ...localGet(L_nh), 0x6c, ...localGet(L_h), 0x6a, ...localSet(L_tmp),
                // kGain = histKGain[pastOff]
                ...localGet(L_histKGainPtr), ...localGet(L_tmp), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac, ...localSet(L_kGain),
                // cls = relLut[iq * 120 + histKIdx[pastOff]]
                ...localGet(L_tmp3), ...localGet(L_histKIdxPtr), ...localGet(L_tmp), 0x6a, ...i32Load8U(0), 0x6a, ...i32Load8U(0), ...localSet(L_tmp2),
                // sQ8 = clamp((rq * kGain * cQ10) >> 18, 0, 1024)
                ...localGet(L_rqQ8), 0xac, ...localGet(L_kGain), 0x7e,
                ...localGet(L_classTblPtr), ...localGet(L_h), ...i32Const(9), 0x6c, ...localGet(L_tmp2), 0x6a, ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac, 0x7e,
                ...i64Const(18), 0x87,
                ...clampI64(L_tmp64, 0, 1024), ...localTee(L_acc),
                // a = p^3
                ...localGet(L_acc), 0x7e, ...localGet(L_acc), 0x7e, ...localSet(L_acc),
                ...localGet(L_aU64Ptr), ...localGet(L_dt), ...i32Const(1), 0x6b, ...i32Const(3), 0x74, 0x6a,
                ...localGet(L_acc), ...i64Store(0),
                ...localGet(L_denom), ...localGet(L_acc), 0x7c, ...localSet(L_denom),
                ...localGet(L_dt), ...i32Const(1), 0x6a, ...localSet(L_dt),
                0x0c, 0,
              0x0b,
            0x0b,
            // denom += (1 << 22)
            ...localGet(L_denom), ...i64Const(1 << 22), 0x7c, ...localSet(L_denom),
            // wQ14[dtIdx] = (aU64[dtIdx] << 14) / denom
            ...i32Const(0), ...localSet(L_i),
            0x02, 0x40,
              0x03, 0x40,
                ...localGet(L_i), ...localGet(L_winLen), 0x4e, 0x0d, 1,
                ...localGet(L_wQ14Ptr), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a,
                ...localGet(L_aU64Ptr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...i64Load(0),
                ...i64Const(14), 0x86, ...localGet(L_denom), 0x80, 0xa7,
                ...i32Store(0),
                ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
                0x0c, 0,
              0x0b,
            0x0b,
            // gateQ10 = i64(gateS3Q10[h])
            ...localGet(L_gateS3Ptr), ...localGet(L_h), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac, ...localSet(L_kGain),
            // Value accumulation & carrier update
            ...i32Const(0), ...localSet(L_c),
            0x02, 0x40,
              0x03, 0x40,
                ...localGet(L_c), ...localGet(L_dHead), 0x4e, 0x0d, 1,
                ...i64Const(0), ...localSet(L_acc),
                ...i32Const(1), ...localSet(L_dt),
                0x02, 0x40,
                  0x03, 0x40,
                    ...localGet(L_dt), ...localGet(L_winLen), 0x4a, 0x0d, 1,
                    ...localGet(L_tokPos), ...localGet(L_dt), 0x6b, ...i32Const(63), 0x71,
                    ...localGet(L_nh), 0x6c, ...localGet(L_h), 0x6a,
                    ...localGet(L_dHead), 0x6c, ...localGet(L_c), 0x6a, ...i32Const(1), 0x74,
                    ...localGet(L_histVQ8Ptr), 0x6a, ...i32Load16S(0), 0xac,
                    ...localGet(L_wQ14Ptr), ...localGet(L_dt), ...i32Const(1), 0x6b, ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
                    0x7e, ...localGet(L_acc), 0x7c, ...localSet(L_acc),
                    ...localGet(L_dt), ...i32Const(1), 0x6a, ...localSet(L_dt),
                    0x0c, 0,
                  0x0b,
                0x0b,
                // delta = clamp((vacc * gateQ10) >> 24, -512, 512)
                ...localGet(L_acc), ...localGet(L_kGain), 0x7e, ...i64Const(24), 0x87,
                ...clampI64(L_tmp64, -512, 512), ...localSet(L_dot),
                // carriers[h*dHead + c] = clamp(carriers[...] + delta, -32767, 32767)
                ...localGet(L_carrierPtr), ...localGet(L_h), ...localGet(L_dHead), 0x6c, ...localGet(L_c), 0x6a, ...i32Const(2), 0x74, 0x6a, ...localTee(L_tmp),
                ...localGet(L_tmp), ...i32Load(0), 0xac, ...localGet(L_dot), 0x7c,
                ...clampI64ToI32(L_tmp64, -32767, 32767), ...i32Store(0),
                ...localGet(L_c), ...i32Const(1), 0x6a, ...localSet(L_c),
                0x0c, 0,
              0x0b,
            0x0b,
          0x0b,

          // Ring buffer push for current token: ringOff = pos * nh + h
          ...localGet(L_pos), ...localGet(L_nh), 0x6c, ...localGet(L_h), 0x6a, ...localTee(L_tmp),
          ...localGet(L_histKIdxPtr), 0x6a, ...localGet(L_ik), ...i32Store8(0),
          ...localGet(L_histKGainPtr), ...localGet(L_tmp), ...i32Const(2), 0x74, 0x6a, ...localGet(L_rkQ8), ...i32Store(0),
          // histVQ8[ringOff * dHead + c] = clamp(vProj[h * dHead + c], -2048, 2048)
          ...localGet(L_histVQ8Ptr), ...localGet(L_tmp), ...localGet(L_dHead), 0x6c, ...i32Const(1), 0x74, 0x6a, ...localSet(L_tmp2),
          ...localGet(L_vProjPtr), ...localGet(L_h), ...localGet(L_dHead), 0x6c, ...i32Const(2), 0x74, 0x6a, ...localSet(L_tmp3),
          ...i32Const(0), ...localSet(L_c),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_c), ...localGet(L_dHead), 0x4e, 0x0d, 1,
              ...localGet(L_tmp2), ...localGet(L_c), ...i32Const(1), 0x74, 0x6a,
              ...localGet(L_tmp3), ...localGet(L_c), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac,
              ...clampI64ToI32(L_tmp64, -2048, 2048),
              ...i32Store16(0),
              ...localGet(L_c), ...i32Const(1), 0x6a, ...localSet(L_c),
              0x0c, 0,
            0x0b,
          0x0b,

          ...localGet(L_h), ...i32Const(1), 0x6a, ...localSet(L_h),
          0x0c, 0,
        0x0b,
      0x0b,

      // tokPos += 1
      ...localGet(L_tokPosPtr), ...localGet(L_tokPos), ...i32Const(1), 0x6a, ...i32Store(0),
      0x0b,
    ]);
  })();

  // --------------------------------------------------------------------------
  // FN 16 & 17: Stage 2B `HOPF2I_HAM2` (2.0625 bpw, `weight_code = 3`) Z[phi] matvec
  // Vectorized WASM SIMD128 `v128` (`i32x4`) with fused `p = q0 + q1, m = q0 - q1`.
  // Pure-integer exact mirror of `uor_r4_core::v10::ham2_matvec_{up,down_accum}`.
  // --------------------------------------------------------------------------
  const buildHam2FuncBody = (isDown: boolean): number[] => {
    // Params: 0=zaPtr, 1=zbPtr, 2=iPtr, 3=qPtr, 4=gPtr, 5=actPtr, 6=outPtr, 7=rows, 8=gCols, (9=wQ15)
    const base = isDown ? 10 : 9;
    // i32 locals (16):
    const L_gRows = base + 0, L_rg = base + 1, L_kc = base + 2, L_b = base + 3;
    const L_grp = base + 4, L_G = base + 5, L_iTile = base + 6, L_qTile = base + 7, L_xBase = base + 8;
    const L_q0 = base + 9, L_q1 = base + 10, L_o1 = base + 11, L_o2 = base + 12;
    const L_tmp = base + 13, L_tmp2 = base + 14, L_r0 = base + 15;
    // i64 locals (5):
    const L_acc0 = base + 16, L_acc1 = base + 17, L_acc2 = base + 18, L_acc3 = base + 19, L_tmp64 = base + 20;
    // v128 locals (16):
    const V_sa = base + 21, V_sb = base + 22;
    const V_q0a = base + 23, V_q0b = base + 24, V_q1a = base + 25, V_q1b = base + 26;
    const V_p = base + 27, V_m = base + 28;
    const V_x0 = base + 29, V_x1 = base + 30, V_x2 = base + 31, V_x3 = base + 32;
    const V_s1 = base + 33, V_s2 = base + 34, V_s3 = base + 35, V_zero = base + 36;

    // Load 4 signed i8 bytes at `basePtr + offLocal` and sign-extend to i32x4.
    const loadZPhiVec = (basePtrParam: number, offLocal: number) => [
      ...localGet(basePtrParam),
      ...localGet(offLocal),
      0x6a,
      ...v128Load32Zero(2, 0),
      ...i16x8ExtendLowI8x16S(),
      ...i32x4ExtendLowI16x8S(),
    ];

    const accumZPhiLane = (accLocal: number, lane: number) => [
      ...localGet(accLocal),
      ...localGet(V_sa), ...i32x4Extract(lane), 0xac, ...i64Const(15), 0x86,
      ...localGet(V_sb), ...i32x4Extract(lane), 0xac, ...i64Const(HOPF2I_ZPHI_PHI_Q15), 0x7e, 0x7c,
      ...localGet(L_G), 0xad, 0x7e,
      ...i64Const(15), 0x87,
      0x7c, ...localSet(accLocal),
    ];

    // Accumulate: accV += p*x0 + shuf[1,0,3,2](p)*x1 + shuf[2,3,0,1](m)*x2 + shuf[3,2,1,0](m)*x3
    // where x1, x2, x3 are pre-multiplied by s1=[-1,1,1,-1], s2=[-1,-1,1,1], s3=[-1,1,-1,1].
    const emitFusedHamAccum = (accVec: number, q0Vec: number, q1Vec: number) => [
      // p = q0 + q1
      ...localGet(q0Vec), ...localGet(q1Vec), ...i32x4Add(), ...localTee(V_p),
      ...localGet(V_x0), ...i32x4Mul(),
      ...localGet(V_p), ...localGet(V_p), ...i8x16ShuffleI32x4(1, 0, 3, 2), ...localGet(V_x1), ...i32x4Mul(), ...i32x4Add(),
      // m = q0 - q1
      ...localGet(q0Vec), ...localGet(q1Vec), ...i32x4Sub(), ...localSet(V_m),
      ...localGet(V_m), ...localGet(V_m), ...i8x16ShuffleI32x4(2, 3, 0, 1), ...localGet(V_x2), ...i32x4Mul(), ...i32x4Add(),
      ...localGet(V_m), ...localGet(V_m), ...i8x16ShuffleI32x4(3, 2, 1, 0), ...localGet(V_x3), ...i32x4Mul(), ...i32x4Add(),
      ...localGet(accVec), ...i32x4Add(), ...localSet(accVec),
    ];

    const epilogueRow = (accLocal: number, rowOffBytes: number): number[] =>
      isDown
        ? [
            ...localGet(6), ...localGet(L_r0), ...i32Const(2), 0x74, 0x6a, ...localTee(L_tmp),
            ...localGet(L_tmp), ...i32Load(rowOffBytes),
            ...localGet(accLocal), ...i64Const(18), 0x87,
            ...localGet(9), 0xac, 0x7e, ...i64Const(15), 0x87, 0xa7,
            0x6a, ...i32Store(rowOffBytes),
          ]
        : [
            ...localGet(6), ...localGet(L_r0), ...i32Const(2), 0x74, 0x6a,
            ...localGet(accLocal), ...i64Const(0), 0x55,
            0x04, I32,
              ...localGet(accLocal), ...i64Const(16), 0x87, ...localTee(L_tmp64),
              ...i64Const(4096), 0x55,
              0x04, I32, ...i32Const(4096), 0x05, ...localGet(L_tmp64), 0xa7, 0x0b,
            0x05,
              ...i32Const(0),
            0x0b,
            ...i32Store(rowOffBytes),
          ];

    return wrapBody([
      3,
      16, I32,
      5, I64,
      16, V128,
      // Pre-load constant sign vectors and zero vector once per call
      ...v128ConstI32x4(-1, 1, 1, -1), ...localSet(V_s1),
      ...v128ConstI32x4(-1, -1, 1, 1), ...localSet(V_s2),
      ...v128ConstI32x4(-1, 1, -1, 1), ...localSet(V_s3),
      ...v128ConstI32x4(0, 0, 0, 0), ...localSet(V_zero),
      // gRows = rows >> 2
      ...localGet(7), ...i32Const(2), 0x76, ...localSet(L_gRows),
      ...i32Const(0), ...localSet(L_rg),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_rg), ...localGet(L_gRows), 0x4e, 0x0d, 1,
          ...i64Const(0), ...localTee(L_acc0), ...localTee(L_acc1), ...localTee(L_acc2), ...localSet(L_acc3),
          ...localGet(L_rg), ...localGet(8), 0x6c, ...localSet(L_grp),
          ...i32Const(0), ...localSet(L_kc),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_kc), ...localGet(8), 0x4e, 0x0d, 1,
              // G = gPtr[grp] (u16)
              ...localGet(4), ...localGet(L_grp), ...i32Const(1), 0x74, 0x6a, ...i32Load16U(0),
              ...localTee(L_G),
              0x04, 0x40,
                // iTile = iPtr + grp * 48; qTile = qPtr + grp * 16; xBase = actPtr + kc * 128
                ...localGet(2), ...localGet(L_grp), ...i32Const(48), 0x6c, 0x6a, ...localSet(L_iTile),
                ...localGet(3), ...localGet(L_grp), ...i32Const(4), 0x74, 0x6a, ...localSet(L_qTile),
                ...localGet(5), ...localGet(L_kc), ...i32Const(7), 0x74, 0x6a, ...localSet(L_xBase),
                ...localGet(V_zero), ...localSet(V_sa),
                ...localGet(V_zero), ...localSet(V_sb),
                ...i32Const(0), ...localSet(L_b),
                0x02, 0x40,
                  0x03, 0x40,
                    ...localGet(L_b), ...i32Const(16), 0x4e, 0x0d, 1,
                    // qb = qTile[b]
                    ...localGet(L_qTile), ...localGet(L_b), 0x6a, ...i32Load8U(0), ...localTee(L_tmp),
                    ...i32Const(15), 0x71, ...localSet(L_q0),
                    ...localGet(L_tmp), ...i32Const(4), 0x76, ...i32Const(7), 0x71, ...localSet(L_q1),
                    // if q0 != 0 || q1 != 0
                    ...localGet(L_q0), ...localGet(L_q1), 0x72,
                    0x04, 0x40,
                      // Load x0..x3 from actPtr + kc*128 + b*8 (i16) and pre-apply column signs
                      ...localGet(L_xBase), ...localGet(L_b), ...i32Const(3), 0x74, 0x6a, ...localTee(L_tmp2),
                      ...i32Load16S(0), ...i32x4Splat(), ...localSet(V_x0),
                      ...localGet(L_tmp2), ...i32Load16S(2), ...i32x4Splat(), ...localGet(V_s1), ...i32x4Mul(), ...localSet(V_x1),
                      ...localGet(L_tmp2), ...i32Load16S(4), ...i32x4Splat(), ...localGet(V_s2), ...i32x4Mul(), ...localSet(V_x2),
                      ...localGet(L_tmp2), ...i32Load16S(6), ...i32x4Splat(), ...localGet(V_s3), ...i32x4Mul(), ...localSet(V_x3),
                      // Plane 0: q0_a = (2 * za[o1] + za[o2]) * q0, q0_b = (2 * zb[o1] + zb[o2]) * q0
                      ...localGet(L_q0),
                      0x04, 0x40,
                        ...localGet(L_iTile), ...localGet(L_b), 0x6a, ...localTee(L_tmp2),
                        ...i32Load8U(0), ...i32Const(2), 0x74, ...localSet(L_o1),
                        ...localGet(L_tmp2), ...i32Load8U(16), ...i32Const(2), 0x74, ...localSet(L_o2),
                        ...localGet(L_q0), ...i32x4Splat(), ...localSet(V_q0a), // temporarily hold splat(q0)
                        // V_p = za[o1]*2 + za[o2]; V_q0a = V_p * splat(q0)
                        ...loadZPhiVec(0, L_o1), ...localTee(V_p), ...localGet(V_p), ...i32x4Add(),
                        ...loadZPhiVec(0, L_o2), ...i32x4Add(),
                        ...localGet(V_q0a), ...i32x4Mul(),
                        // V_q0b = (zb[o1]*2 + zb[o2]) * splat(q0)
                        ...loadZPhiVec(1, L_o1), ...localTee(V_m), ...localGet(V_m), ...i32x4Add(),
                        ...loadZPhiVec(1, L_o2), ...i32x4Add(),
                        ...localGet(V_q0a), ...i32x4Mul(), ...localSet(V_q0b),
                        ...localSet(V_q0a),
                      0x05,
                        ...localGet(V_zero), ...localSet(V_q0a),
                        ...localGet(V_zero), ...localSet(V_q0b),
                      0x0b,
                      // Plane 1: q1_a = za[o1] * (q1 << 1), q1_b = zb[o1] * (q1 << 1)
                      ...localGet(L_q1),
                      0x04, 0x40,
                        ...localGet(L_iTile), ...localGet(L_b), 0x6a, ...i32Load8U(32), ...i32Const(2), 0x74, ...localSet(L_o1),
                        ...localGet(L_q1), ...i32Const(1), 0x74, ...i32x4Splat(), ...localTee(V_q1a),
                        ...loadZPhiVec(0, L_o1), ...i32x4Mul(),
                        ...loadZPhiVec(1, L_o1), ...localGet(V_q1a), ...i32x4Mul(), ...localSet(V_q1b),
                        ...localSet(V_q1a),
                      0x05,
                        ...localGet(V_zero), ...localSet(V_q1a),
                        ...localGet(V_zero), ...localSet(V_q1b),
                      0x0b,
                      // Fused dual-plane Hamilton accumulation for all 4 rows in parallel
                      ...emitFusedHamAccum(V_sa, V_q0a, V_q1a),
                      ...emitFusedHamAccum(V_sb, V_q0b, V_q1b),
                    0x0b,
                    ...localGet(L_b), ...i32Const(1), 0x6a, ...localSet(L_b),
                    0x0c, 0,
                  0x0b,
                0x0b,
                ...accumZPhiLane(L_acc0, 0),
                ...accumZPhiLane(L_acc1, 1),
                ...accumZPhiLane(L_acc2, 2),
                ...accumZPhiLane(L_acc3, 3),
              0x0b,
              ...localGet(L_kc), ...i32Const(1), 0x6a, ...localSet(L_kc),
              ...localGet(L_grp), ...i32Const(1), 0x6a, ...localSet(L_grp),
              0x0c, 0,
            0x0b,
          0x0b,
          ...localGet(L_rg), ...i32Const(2), 0x74, ...localSet(L_r0),
          ...epilogueRow(L_acc0, 0),
          ...epilogueRow(L_acc1, 4),
          ...epilogueRow(L_acc2, 8),
          ...epilogueRow(L_acc3, 12),
          ...localGet(L_rg), ...i32Const(1), 0x6a, ...localSet(L_rg),
          0x0c, 0,
        0x0b,
      0x0b,
      0x0b,
    ]);
  };

  // --------------------------------------------------------------------------
  // FN 18: tile4_matvec_acc(b4PermPtr, cbPtr, iPtr, qPtr, gPtr, actI32Ptr, outPtr, rows, gCols, mode, wQ15)
  // mode 0: i64 acc write; mode 1: i32 up relu+clamp; mode 2: i32 down accum; mode 3: i64 down accum.
  // ZERO floats; 100% bit-exact with `uor_r4_core::v10::tile4_rowtile_acc`.
  // --------------------------------------------------------------------------
  const fnTile4MatvecAcc = (() => {
    // Params: 0=b4Perm, 1=cb, 2=iPtr, 3=qPtr, 4=gPtr, 5=actI32, 6=outPtr, 7=rows, 8=gCols, 9=mode, 10=wQ15
    // i32 locals (11..30 -> 20 locals):
    const L_ty = 11, L_tilesY = 12, L_kc = 13, L_gi = 14, L_gVal = 15;
    const L_qMask = 16, L_s = 17, L_lo = 18, L_tid = 19, L_permOff = 20;
    const L_sign = 21, L_qTile = 22, L_tileOff = 23, L_xPtr = 24;
    const L_lr = 25, L_lc = 26, L_r0 = 27, L_dot = 28, L_val = 29, L_tmp = 30;
    // i64 locals (31..40 -> 10 locals):
    const L_a0 = 31, L_a1 = 32, L_a2 = 33, L_a3 = 34;
    const L_s0 = 35, L_s1 = 36, L_s2 = 37, L_s3 = 38;
    const L_gBig = 39, L_tmp64 = 40;

    const emitOutRow = (accL: number, dr: number) => [
      ...localGet(9), ...i32Const(0), 0x46,
      0x04, 0x40,
        // mode 0: outI64[r0 + dr] = acc
        ...localGet(6), ...localGet(L_r0), ...i32Const(dr), 0x6a, ...i32Const(3), 0x74, 0x6a,
        ...localGet(accL), ...i64Store(0),
      0x05,
        ...localGet(9), ...i32Const(1), 0x46,
        0x04, 0x40,
          // mode 1: outI32[r0 + dr] = acc > 0 ? min(acc >> 16, 4096) : 0
          ...localGet(6), ...localGet(L_r0), ...i32Const(dr), 0x6a, ...i32Const(2), 0x74, 0x6a,
          ...localGet(accL), ...i64Const(0), 0x55,
          0x04, I32,
            ...localGet(accL), ...i64Const(16), 0x87, ...localTee(L_tmp64),
            ...i64Const(4096), 0x55,
            0x04, I32, ...i32Const(4096), 0x05, ...localGet(L_tmp64), 0xa7, 0x0b,
          0x05,
            ...i32Const(0),
          0x0b,
          ...i32Store(0),
        0x05,
          ...localGet(9), ...i32Const(2), 0x46,
          0x04, 0x40,
            // mode 2: outI32[r0 + dr] += ((acc >> 18) * wQ15) >> 15
            ...localGet(6), ...localGet(L_r0), ...i32Const(dr), 0x6a, ...i32Const(2), 0x74, 0x6a, ...localTee(L_tmp),
            ...localGet(L_tmp), ...i32Load(0),
            ...localGet(accL), ...i64Const(18), 0x87,
            ...localGet(10), 0xac, 0x7e, ...i64Const(15), 0x87, 0xa7,
            0x6a, ...i32Store(0),
          0x05,
            // mode 3: outI64[r0 + dr] += ((acc >> 18) * wQ15) >> 15
            ...localGet(6), ...localGet(L_r0), ...i32Const(dr), 0x6a, ...i32Const(3), 0x74, 0x6a, ...localTee(L_tmp),
            ...localGet(L_tmp), ...i64Load(0),
            ...localGet(accL), ...i64Const(18), 0x87,
            ...localGet(10), 0xac, 0x7e, ...i64Const(15), 0x87,
            0x7c, ...i64Store(0),
          0x0b,
        0x0b,
      0x0b,
    ];

    return wrapBody([
      2, 20, I32, 10, I64,
      ...localGet(7), ...i32Const(2), 0x76, ...localSet(L_tilesY),
      ...i32Const(0), ...localSet(L_ty),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_ty), ...localGet(L_tilesY), 0x4e, 0x0d, 1,
          ...i64Const(0), ...localTee(L_a0), ...localTee(L_a1), ...localTee(L_a2), ...localSet(L_a3),
          ...i32Const(0), ...localSet(L_kc),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_kc), ...localGet(8), 0x4e, 0x0d, 1,
              ...localGet(L_ty), ...localGet(8), 0x6c, ...localGet(L_kc), 0x6a, ...localSet(L_gi),
              ...localGet(4), ...localGet(L_gi), ...i32Const(1), 0x74, 0x6a, ...i32Load16U(0), ...localTee(L_gVal),
              ...i32Const(0), 0x47,
              0x04, 0x40,
                ...localGet(L_gVal), 0xad, ...localSet(L_gBig),
                ...localGet(3), ...localGet(L_gi), ...i32Const(1), 0x74, 0x6a, ...i32Load16U(0), ...localSet(L_qMask),
                ...i64Const(0), ...localTee(L_s0), ...localTee(L_s1), ...localTee(L_s2), ...localSet(L_s3),
                ...i32Const(0), ...localSet(L_s),
                0x02, 0x40,
                  0x03, 0x40,
                    ...localGet(L_s), ...i32Const(16), 0x4e, 0x0d, 1,
                    // lo = iPtr[gi*32 + s*2] (u16)
                    ...localGet(2), ...localGet(L_gi), ...i32Const(5), 0x74, 0x6a, ...localGet(L_s), ...i32Const(1), 0x74, 0x6a, ...i32Load16U(0),
                    ...localTee(L_lo),
                    // qTile = ((lo >> 14) & 3) | (((qMask >> s) & 1) << 2)
                    ...i32Const(14), 0x76, ...i32Const(3), 0x71,
                    ...localGet(L_qMask), ...localGet(L_s), 0x76, ...i32Const(1), 0x71, ...i32Const(2), 0x74,
                    0x72, ...localTee(L_qTile),
                    ...i32Const(0), 0x47,
                    0x04, 0x40,
                      ...localGet(L_lo), ...i32Const(31), 0x71, ...localSet(L_tid),
                      ...localGet(L_lo), ...i32Const(5), 0x76, ...i32Const(31), 0x71, ...i32Const(2), 0x74, ...localGet(0), 0x6a, ...localSet(L_permOff),
                      ...localGet(L_lo), ...i32Const(10), 0x76, ...i32Const(15), 0x71, ...localSet(L_sign),
                      ...localGet(1), ...localGet(L_tid), ...i32Const(4), 0x74, 0x6a, ...localSet(L_tileOff),
                      // xPtr = actI32 + ((kc << 6) + (s << 2)) * 4
                      ...localGet(5), ...localGet(L_kc), ...i32Const(6), 0x74, ...localGet(L_s), ...i32Const(2), 0x74, 0x6a, ...i32Const(2), 0x74, 0x6a, ...localSet(L_xPtr),
                      ...i32Const(0), ...localSet(L_lr),
                      0x02, 0x40,
                        0x03, 0x40,
                          ...localGet(L_lr), ...i32Const(4), 0x4e, 0x0d, 1,
                          ...i32Const(0), ...localSet(L_dot),
                          ...i32Const(0), ...localSet(L_lc),
                          0x02, 0x40,
                            0x03, 0x40,
                              ...localGet(L_lc), ...i32Const(4), 0x4e, 0x0d, 1,
                              // val = cb[tid*16 + lr*4 + b4Perm[permOff + lc]] (i8)
                              ...localGet(L_tileOff), ...localGet(L_lr), ...i32Const(2), 0x74, 0x6a,
                              ...localGet(L_permOff), ...localGet(L_lc), 0x6a, ...i32Load8U(0), 0x6a, ...i32Load8S(0),
                              ...localSet(L_val),
                              // if (sign >> lc) & 1 != 0: val = -val
                              ...localGet(L_sign), ...localGet(L_lc), 0x76, ...i32Const(1), 0x71,
                              0x04, 0x40,
                                ...i32Const(0), ...localGet(L_val), 0x6b, ...localSet(L_val),
                              0x0b,
                              // clamp(-127, 127)
                              ...localGet(L_val), ...i32Const(-127), 0x48,
                              0x04, 0x40, ...i32Const(-127), ...localSet(L_val), 0x0b,
                              ...localGet(L_val), ...i32Const(127), 0x4a,
                              0x04, 0x40, ...i32Const(127), ...localSet(L_val), 0x0b,
                              // w8 = trunc((qTile * val) / 8); dot += w8 * act[lc]
                              ...localGet(L_dot),
                              ...localGet(L_qTile), ...localGet(L_val), 0x6c, ...i32Const(8), 0x6d,
                              ...localGet(L_xPtr), ...localGet(L_lc), ...i32Const(2), 0x74, 0x6a, ...i32Load(0),
                              0x6c, 0x6a, ...localSet(L_dot),
                              ...localGet(L_lc), ...i32Const(1), 0x6a, ...localSet(L_lc),
                              0x0c, 0,
                            0x0b,
                          0x0b,
                          ...localGet(L_lr), ...i32Const(0), 0x46,
                          0x04, 0x40, ...localGet(L_s0), ...localGet(L_dot), 0xac, 0x7c, ...localSet(L_s0),
                          0x05, ...localGet(L_lr), ...i32Const(1), 0x46,
                            0x04, 0x40, ...localGet(L_s1), ...localGet(L_dot), 0xac, 0x7c, ...localSet(L_s1),
                            0x05, ...localGet(L_lr), ...i32Const(2), 0x46,
                              0x04, 0x40, ...localGet(L_s2), ...localGet(L_dot), 0xac, 0x7c, ...localSet(L_s2),
                              0x05, ...localGet(L_s3), ...localGet(L_dot), 0xac, 0x7c, ...localSet(L_s3),
                              0x0b,
                            0x0b,
                          0x0b,
                          ...localGet(L_lr), ...i32Const(1), 0x6a, ...localSet(L_lr),
                          0x0c, 0,
                        0x0b,
                      0x0b,
                    0x0b,
                    ...localGet(L_s), ...i32Const(1), 0x6a, ...localSet(L_s),
                    0x0c, 0,
                  0x0b,
                0x0b,
                ...localGet(L_a0), ...localGet(L_s0), ...localGet(L_gBig), 0x7e, 0x7c, ...localSet(L_a0),
                ...localGet(L_a1), ...localGet(L_s1), ...localGet(L_gBig), 0x7e, 0x7c, ...localSet(L_a1),
                ...localGet(L_a2), ...localGet(L_s2), ...localGet(L_gBig), 0x7e, 0x7c, ...localSet(L_a2),
                ...localGet(L_a3), ...localGet(L_s3), ...localGet(L_gBig), 0x7e, 0x7c, ...localSet(L_a3),
              0x0b,
              ...localGet(L_kc), ...i32Const(1), 0x6a, ...localSet(L_kc),
              0x0c, 0,
            0x0b,
          0x0b,
          ...localGet(L_ty), ...i32Const(2), 0x74, ...localSet(L_r0),
          ...emitOutRow(L_a0, 0),
          ...emitOutRow(L_a1, 1),
          ...emitOutRow(L_a2, 2),
          ...emitOutRow(L_a3, 3),
          ...localGet(L_ty), ...i32Const(1), 0x6a, ...localSet(L_ty),
          0x0c, 0,
        0x0b,
      0x0b,
      0x0b,
    ]);
  })();

  // --------------------------------------------------------------------------
  // FN 19: moe_2i2i_step(modelDescPtr, blkDescPtr, stateDescPtr, blockIdx) -> ()
  // Exact pure-integer mirror of `moe_2i2i_route_q12` + `rot_up_q15_scaled` + `Tile4` combine.
  // ZERO floats; bit-exact with `uor_r4_core::v10::V10RoutedExperts::apply_moe_2i2i`.
  // --------------------------------------------------------------------------
  const fnMoE2I2IStep = (() => {
    const I64_MIN = -(1n << 63n);
    // Params: 0=mDesc, 1=bDesc, 2=sDesc, 3=blockIdx
    // i32 locals (4..44 -> 41 locals):
    const L_d = 4, L_inter = 5, L_roDim = 6, L_half = 7, L_gpm = 8;
    const L_b4PermPtr = 9, L_quatsPtr = 10, L_iPtr = 11, L_qPtr = 12, L_gPtr = 13;
    const L_upCbPtr = 14, L_dnCbPtr = 15, L_wR1Ptr = 16, L_wR2Ptr = 17, L_b1Ptr = 18, L_b2Ptr = 19;
    const L_actI16Ptr = 20, L_expOutPtr = 21, L_actI32Ptr = 22, L_hI8Ptr = 23;
    const L_uBasePtr = 24, L_uDeltaPtr = 25, L_rBasePtr = 26, L_rDeltaPtr = 27;
    const L_hqbPtr = 28, L_hqdPtr = 29, L_raw0Ptr = 30, L_raw1Ptr = 31;
    const L_sel0Ptr = 32, L_sel1Ptr = 33, L_scrPtr = 34, L_i = 35, L_j = 36;
    const L_slot = 37, L_k = 38, L_i1 = 39, L_i2 = 40, L_matOff = 41, L_wQ15 = 42, L_tmp = 43, L_tmp2 = 44;
    // i64 locals (45..67 -> 23 locals):
    const L_denom = 45, L_d0 = 46, L_d1 = 47, L_sc = 48, L_affSum = 49, L_mean = 50, L_z = 51, L_uk = 52, L_sumU = 53;
    const L_cBase = 54, L_cDelta = 55;
    const L_q0 = 56, L_q1 = 57, L_q2 = 58, L_q3 = 59;
    const L_u0 = 60, L_u1 = 61, L_u2 = 62, L_u3 = 63;
    const L_r0 = 64, L_r1 = 65, L_r2 = 66, L_r3 = 67;

    const emitSelectTop4 = (selPtrLocal: number, idxOff: number, valOff: number) => [
      ...i32Const(0), ...localSet(L_slot),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_slot), ...i32Const(4), 0x4e, 0x0d, 1,
          ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...i32Const(0x7fffffff), ...i32Store(idxOff),
          ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(3), 0x74, 0x6a, ...i64Const(I64_MIN), ...i64Store(valOff),
          ...localGet(L_slot), ...i32Const(1), 0x6a, ...localSet(L_slot),
          0x0c, 0,
        0x0b,
      0x0b,
      ...i32Const(0), ...localSet(L_i),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_i), ...i32Const(120), 0x4e, 0x0d, 1,
          ...localGet(selPtrLocal), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...i64Load(0), ...localSet(L_sc),
          ...i32Const(0), ...localSet(L_slot),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_slot), ...i32Const(4), 0x4e, 0x0d, 1,
              ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(3), 0x74, 0x6a, ...i64Load(valOff), ...localSet(L_d0),
              ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...i32Load(idxOff), ...localSet(L_tmp),
              ...localGet(L_sc), ...localGet(L_d0), 0x55,
              ...localGet(L_sc), ...localGet(L_d0), 0x51, ...localGet(L_i), ...localGet(L_tmp), 0x48, 0x71,
              0x72,
              0x04, 0x40,
                ...i32Const(3), ...localSet(L_j),
                0x02, 0x40,
                  0x03, 0x40,
                    ...localGet(L_j), ...localGet(L_slot), 0x4c, 0x0d, 1,
                    ...localGet(L_scrPtr), ...localGet(L_j), ...i32Const(2), 0x74, 0x6a,
                    ...localGet(L_scrPtr), ...localGet(L_j), ...i32Const(1), 0x6b, ...i32Const(2), 0x74, 0x6a, ...i32Load(idxOff), ...i32Store(idxOff),
                    ...localGet(L_scrPtr), ...localGet(L_j), ...i32Const(3), 0x74, 0x6a,
                    ...localGet(L_scrPtr), ...localGet(L_j), ...i32Const(1), 0x6b, ...i32Const(3), 0x74, 0x6a, ...i64Load(valOff), ...i64Store(valOff),
                    ...localGet(L_j), ...i32Const(1), 0x6b, ...localSet(L_j),
                    0x0c, 0,
                  0x0b,
                0x0b,
                ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...localGet(L_i), ...i32Store(idxOff),
                ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(3), 0x74, 0x6a, ...localGet(L_sc), ...i64Store(valOff),
                0x0c, 2,
              0x0b,
              ...localGet(L_slot), ...i32Const(1), 0x6a, ...localSet(L_slot),
              0x0c, 0,
            0x0b,
          0x0b,
          ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
          0x0c, 0,
        0x0b,
      0x0b,
    ];

    const emitQuantSgnToHqd = (valLocal: number, laneOff: number) => [
      ...localGet(valLocal), ...i64Const(0), 0x53,
      0x04, I64, ...i64Const(0), ...localGet(valLocal), 0x7d, 0x05, ...localGet(valLocal), 0x0b,
      ...i64Const(3), 0x7e, ...i64Const(128), 0x7c, ...i64Const(8), 0x87,
      ...localTee(L_d1), ...i64Const(7), 0x55,
      0x04, I32, ...i32Const(7), 0x05, ...localGet(L_d1), 0xa7, 0x0b,
      ...localSet(L_tmp2),
      ...localGet(L_hqdPtr), ...localGet(L_i), ...i32Const(laneOff), 0x6a, ...i32Const(1), 0x74, 0x6a,
      ...localGet(valLocal), ...i64Const(0), 0x53,
      0x04, I32, ...i32Const(0), ...localGet(L_tmp2), 0x6b, 0x05, ...localGet(L_tmp2), 0x0b,
      ...i32Store16(0),
    ];

    // Reuse L_actI32Ptr(22) as L_kTiles, L_hI8Ptr(23) as L_rowOff; add 2 v128 locals (68, 69) for router dot
    const L_kTiles = L_actI32Ptr;
    const L_rowOff = L_hI8Ptr;
    const V_acc0 = 68;
    const V_acc1 = 69;

    return wrapBody([
      3, 41, I32, 23, I64, 2, V128,
      ...localGet(0), ...i32Load(8), ...localSet(L_d),
      ...localGet(0), ...i32Load(12), ...localSet(L_inter),
      ...localGet(0), ...i32Load(188), ...localSet(L_roDim),
      ...localGet(L_roDim), ...i32Const(1), 0x76, ...localSet(L_half),
      ...localGet(0), ...i32Load(96), ...localSet(L_gpm),
      ...localGet(0), ...i32Load(176), ...localSet(L_b4PermPtr),
      ...localGet(0), ...i32Load(180), ...localSet(L_kTiles),
      ...localGet(0), ...i32Load(200), ...localSet(L_quatsPtr),
      ...localGet(0), ...i32Load(84), ...localSet(L_iPtr),
      ...localGet(0), ...i32Load(88), ...localSet(L_qPtr),
      ...localGet(0), ...i32Load(92), ...localSet(L_gPtr),
      ...localGet(0), ...i32Load(192), 0xad, ...localSet(L_cBase),
      ...localGet(0), ...i32Load(196), 0xad, ...localSet(L_cDelta),
      ...localGet(1), ...i32Load(144), ...localSet(L_upCbPtr), // tile4UpCbScaledPtr
      ...localGet(1), ...i32Load(148), ...localSet(L_dnCbPtr), // tile4DownCbScaledPtr
      ...localGet(1), ...i32Load(128), ...localSet(L_wR1Ptr),
      ...localGet(1), ...i32Load(132), ...localSet(L_wR2Ptr),
      ...localGet(1), ...i32Load(136), ...localSet(L_b1Ptr),
      ...localGet(1), ...i32Load(140), ...localSet(L_b2Ptr),
      ...localGet(2), ...i32Load(84), ...localSet(L_actI16Ptr),
      ...localGet(2), ...i32Load(32), ...localSet(L_expOutPtr),
      ...localGet(2), ...i32Load(176), ...localSet(L_uBasePtr),
      ...localGet(2), ...i32Load(180), ...localSet(L_uDeltaPtr),
      ...localGet(2), ...i32Load(184), ...localSet(L_rBasePtr),
      ...localGet(2), ...i32Load(188), ...localSet(L_rDeltaPtr),
      ...localGet(2), ...i32Load(192), ...localSet(L_hqbPtr),
      ...localGet(2), ...i32Load(196), ...localSet(L_hqdPtr),
      ...localGet(2), ...i32Load(200), ...localSet(L_raw0Ptr),
      ...localGet(2), ...i32Load(204), ...localSet(L_raw1Ptr),
      ...localGet(2), ...i32Load(208), ...localSet(L_sel0Ptr),
      ...localGet(2), ...i32Load(212), ...localSet(L_sel1Ptr),
      ...localGet(2), ...i32Load(216), ...localSet(L_scrPtr),

      // 1. Zero rBase/rDelta[0..d] (actI16 read directly by SIMD router & Tile4 SIMD!)
      ...i32Const(0), ...localSet(L_i),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_i), ...localGet(L_d), 0x4e, 0x0d, 1,
          ...localGet(L_rBasePtr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...i64Const(0), ...i64Store(0),
          ...localGet(L_rDeltaPtr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...i64Const(0), ...i64Store(0),
          ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
          0x0c, 0,
        0x0b,
      0x0b,

      // 2. Router scores (SIMD128 i32x4.dot_i16x8_s directly on actI16): denom = 3 * max(1, isqrt64(half << 16))
      ...localGet(L_half), 0xad, ...i64Const(16), 0x86, ...callFn(FN_ISQRT64), ...localTee(L_d0),
      ...i64Const(1), 0x55,
      0x04, I64, ...localGet(L_d0), 0x05, ...i64Const(1), 0x0b,
      ...i64Const(3), 0x7e, ...localSet(L_denom),
      ...i32Const(0), ...localSet(L_i),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_i), ...i32Const(120), 0x4e, 0x0d, 1,
          ...v128ConstI32x4(0, 0, 0, 0), ...localTee(V_acc0), ...localSet(V_acc1),
          ...localGet(L_i), ...localGet(L_half), 0x6c, ...localTee(L_tmp), ...i32Const(1), 0x74, ...localSet(L_rowOff),
          ...i32Const(0), ...localSet(L_j),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_j), ...i32Const(8), 0x6a, ...localGet(L_half), 0x4a, 0x0d, 1,
              ...localGet(V_acc0),
              ...localGet(L_wR1Ptr), ...localGet(L_rowOff), 0x6a, ...localGet(L_j), ...i32Const(1), 0x74, 0x6a, ...v128Load(1, 0),
              ...localGet(L_actI16Ptr), ...localGet(L_j), ...i32Const(1), 0x74, 0x6a, ...v128Load(1, 0),
              ...i32x4DotI16x8S(), ...i32x4Add(), ...localSet(V_acc0),
              ...localGet(V_acc1),
              ...localGet(L_wR2Ptr), ...localGet(L_rowOff), 0x6a, ...localGet(L_j), ...i32Const(1), 0x74, 0x6a, ...v128Load(1, 0),
              ...localGet(L_actI16Ptr), ...localGet(L_half), ...localGet(L_j), 0x6a, ...i32Const(1), 0x74, 0x6a, ...v128Load(1, 0),
              ...i32x4DotI16x8S(), ...i32x4Add(), ...localSet(V_acc1),
              ...localGet(L_j), ...i32Const(8), 0x6a, ...localSet(L_j),
              0x0c, 0,
            0x0b,
          0x0b,
          ...localGet(V_acc0), ...i32x4Extract(0), ...localGet(V_acc0), ...i32x4Extract(1), 0x6a,
          ...localGet(V_acc0), ...i32x4Extract(2), 0x6a, ...localGet(V_acc0), ...i32x4Extract(3), 0x6a,
          0xac, ...localSet(L_d0),
          ...localGet(V_acc1), ...i32x4Extract(0), ...localGet(V_acc1), ...i32x4Extract(1), 0x6a,
          ...localGet(V_acc1), ...i32x4Extract(2), 0x6a, ...localGet(V_acc1), ...i32x4Extract(3), 0x6a,
          0xac, ...localSet(L_d1),
          // Scalar tail for half % 8 != 0
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_j), ...localGet(L_half), 0x4e, 0x0d, 1,
              ...localGet(L_d0),
              ...localGet(L_wR1Ptr), ...localGet(L_rowOff), 0x6a, ...localGet(L_j), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
              ...localGet(L_actI16Ptr), ...localGet(L_j), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
              0x7e, 0x7c, ...localSet(L_d0),
              ...localGet(L_d1),
              ...localGet(L_wR2Ptr), ...localGet(L_rowOff), 0x6a, ...localGet(L_j), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
              ...localGet(L_actI16Ptr), ...localGet(L_half), ...localGet(L_j), 0x6a, ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
              0x7e, 0x7c, ...localSet(L_d1),
              ...localGet(L_j), ...i32Const(1), 0x6a, ...localSet(L_j),
              0x0c, 0,
            0x0b,
          0x0b,
          ...localGet(L_d0), ...i64Const(8), 0x86, ...localGet(L_denom), 0x7f, ...localSet(L_d0),
          ...localGet(L_raw0Ptr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...localGet(L_d0), ...i64Store(0),
          ...localGet(L_sel0Ptr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a,
          ...localGet(L_d0), ...localGet(L_b1Ptr), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac, 0x7c, ...i64Store(0),
          ...localGet(L_d1), ...i64Const(8), 0x86, ...localGet(L_denom), 0x7f, ...localSet(L_d1),
          ...localGet(L_raw1Ptr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...localGet(L_d1), ...i64Store(0),
          ...localGet(L_sel1Ptr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a,
          ...localGet(L_d1), ...localGet(L_b2Ptr), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0xac, 0x7c, ...i64Store(0),
          ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
          0x0c, 0,
        0x0b,
      0x0b,

      // 3. Top-4 on sel0 and sel1
      ...emitSelectTop4(L_sel0Ptr, 0, 16),
      ...emitSelectTop4(L_sel1Ptr, 48, 64),

      // 4. Top-6 pairs from 4x4 Cartesian product (strict > then lex (i1, i2))
      ...i32Const(0), ...localSet(L_slot),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_slot), ...i32Const(6), 0x4e, 0x0d, 1,
          ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...i32Const(0x7fffffff), ...i32Store(96),
          ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...i32Const(0x7fffffff), ...i32Store(120),
          ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(3), 0x74, 0x6a, ...i64Const(I64_MIN), ...i64Store(144),
          ...localGet(L_slot), ...i32Const(1), 0x6a, ...localSet(L_slot),
          0x0c, 0,
        0x0b,
      0x0b,
      ...i32Const(0), ...localSet(L_i),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_i), ...i32Const(4), 0x4e, 0x0d, 1,
          ...localGet(L_scrPtr), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...localSet(L_i1),
          ...localGet(L_scrPtr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...i64Load(16), ...localSet(L_d0),
          ...i32Const(0), ...localSet(L_j),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_j), ...i32Const(4), 0x4e, 0x0d, 1,
              ...localGet(L_scrPtr), ...localGet(L_j), ...i32Const(2), 0x74, 0x6a, ...i32Load(48), ...localSet(L_i2),
              ...localGet(L_d0), ...localGet(L_scrPtr), ...localGet(L_j), ...i32Const(3), 0x74, 0x6a, ...i64Load(64), 0x7c, ...localSet(L_sc),
              ...i32Const(0), ...localSet(L_slot),
              0x02, 0x40,
                0x03, 0x40,
                  ...localGet(L_slot), ...i32Const(6), 0x4e, 0x0d, 1,
                  ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(3), 0x74, 0x6a, ...i64Load(144), ...localSet(L_d1),
                  ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...i32Load(96), ...localSet(L_tmp),
                  ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...i32Load(120), ...localSet(L_tmp2),
                  ...localGet(L_sc), ...localGet(L_d1), 0x55,
                  ...localGet(L_sc), ...localGet(L_d1), 0x51,
                  ...localGet(L_i1), ...localGet(L_tmp), 0x48,
                  ...localGet(L_i1), ...localGet(L_tmp), 0x46, ...localGet(L_i2), ...localGet(L_tmp2), 0x48, 0x71,
                  0x72, 0x71, 0x72,
                  0x04, 0x40,
                    ...i32Const(5), ...localSet(L_k),
                    0x02, 0x40,
                      0x03, 0x40,
                        ...localGet(L_k), ...localGet(L_slot), 0x4c, 0x0d, 1,
                        ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(2), 0x74, 0x6a,
                        ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(1), 0x6b, ...i32Const(2), 0x74, 0x6a, ...i32Load(96), ...i32Store(96),
                        ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(2), 0x74, 0x6a,
                        ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(1), 0x6b, ...i32Const(2), 0x74, 0x6a, ...i32Load(120), ...i32Store(120),
                        ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(3), 0x74, 0x6a,
                        ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(1), 0x6b, ...i32Const(3), 0x74, 0x6a, ...i64Load(144), ...i64Store(144),
                        ...localGet(L_k), ...i32Const(1), 0x6b, ...localSet(L_k),
                        0x0c, 0,
                      0x0b,
                    0x0b,
                    ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...localGet(L_i1), ...i32Store(96),
                    ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...localGet(L_i2), ...i32Store(120),
                    ...localGet(L_scrPtr), ...localGet(L_slot), ...i32Const(3), 0x74, 0x6a, ...localGet(L_sc), ...i64Store(144),
                    0x0c, 2,
                  0x0b,
                  ...localGet(L_slot), ...i32Const(1), 0x6a, ...localSet(L_slot),
                  0x0c, 0,
                0x0b,
              0x0b,
              ...localGet(L_j), ...i32Const(1), 0x6a, ...localSet(L_j),
              0x0c, 0,
            0x0b,
          0x0b,
          ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
          0x0c, 0,
        0x0b,
      0x0b,

      // 5. Rational top-6 weights in Q15 (zero exp!)
      ...i64Const(0), ...localSet(L_affSum),
      ...i32Const(0), ...localSet(L_k),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_k), ...i32Const(6), 0x4e, 0x0d, 1,
          ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(2), 0x74, 0x6a, ...i32Load(96), ...localSet(L_i1),
          ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(2), 0x74, 0x6a, ...i32Load(120), ...localSet(L_i2),
          ...localGet(L_raw0Ptr), ...localGet(L_i1), ...i32Const(3), 0x74, 0x6a, ...i64Load(0),
          ...localGet(L_raw1Ptr), ...localGet(L_i2), ...i32Const(3), 0x74, 0x6a, ...i64Load(0),
          0x7c, ...localTee(L_d0),
          ...localGet(L_affSum), 0x7c, ...localSet(L_affSum),
          ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(3), 0x74, 0x6a, ...localGet(L_d0), ...i64Store(192),
          ...localGet(L_k), ...i32Const(1), 0x6a, ...localSet(L_k),
          0x0c, 0,
        0x0b,
      0x0b,
      ...localGet(L_affSum), ...i64Const(6), 0x7f, ...localSet(L_mean),
      ...i64Const(0), ...localSet(L_sumU),
      ...i32Const(0), ...localSet(L_k),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_k), ...i32Const(6), 0x4e, 0x0d, 1,
          ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(3), 0x74, 0x6a, ...i64Load(192),
          ...localGet(L_mean), 0x7d, ...i64Const(4), 0x87,
          ...clampI64(L_d0, -512, 512), ...localSet(L_z),
          ...i64Const(4 << 16),
          ...localGet(L_z), ...i64Const(9), 0x86, 0x7c,
          ...localGet(L_z), ...localGet(L_z), 0x7e, ...i64Const(1), 0x87, 0x7c,
          ...localTee(L_uk),
          ...localGet(L_sumU), 0x7c, ...localSet(L_sumU),
          ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(3), 0x74, 0x6a, ...localGet(L_uk), ...i64Store(240),
          ...localGet(L_k), ...i32Const(1), 0x6a, ...localSet(L_k),
          0x0c, 0,
        0x0b,
      0x0b,
      ...i32Const(0), ...localSet(L_k),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_k), ...i32Const(6), 0x4e, 0x0d, 1,
          ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(2), 0x74, 0x6a,
          ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(3), 0x74, 0x6a, ...i64Load(240),
          ...i64Const(32768), 0x7e, ...localGet(L_sumU), 0x7f, 0xa7,
          ...i32Store(288),
          ...localGet(L_k), ...i32Const(1), 0x6a, ...localSet(L_k),
          0x0c, 0,
        0x0b,
      0x0b,

      // 6. Active-6 experts: base (i1) + 2I-rotated delta (120 + i2)
      ...i32Const(0), ...localSet(L_k),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_k), ...i32Const(6), 0x4e, 0x0d, 1,
          ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(2), 0x74, 0x6a, ...i32Load(96), ...localSet(L_i1),
          ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(2), 0x74, 0x6a, ...i32Load(120), ...localSet(L_i2),
          ...localGet(L_scrPtr), ...localGet(L_k), ...i32Const(2), 0x74, 0x6a, ...i32Load(288), ...localSet(L_wQ15),

          // up base: matOff = ((b * 240 + i1) * 2) * gpm
          ...localGet(3), ...i32Const(240), 0x6c, ...localGet(L_i1), 0x6a, ...i32Const(1), 0x74, ...localGet(L_gpm), 0x6c, ...localSet(L_matOff),
          ...localGet(L_b4PermPtr), ...localGet(L_upCbPtr), ...localGet(L_kTiles),
          ...localGet(L_iPtr), ...localGet(L_matOff), ...i32Const(32), 0x6c, 0x6a,
          ...localGet(L_qPtr), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
          ...localGet(L_gPtr), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
          ...localGet(L_actI16Ptr), ...localGet(L_uBasePtr), ...localGet(L_inter), ...localGet(L_d), ...i32Const(6), 0x76,
          ...i32Const(0), ...i32Const(0), ...callFn(FN_TILE4_MATVEC_SIMD),

          // up delta (only if cDelta != 0)
          ...localGet(L_cDelta), ...i64Const(0), 0x52,
          0x04, 0x40,
            ...localGet(3), ...i32Const(240), 0x6c, ...localGet(L_i2), 0x6a, ...i32Const(120), 0x6a, ...i32Const(1), 0x74, ...localGet(L_gpm), 0x6c, ...localSet(L_matOff),
            ...localGet(L_b4PermPtr), ...localGet(L_upCbPtr), ...localGet(L_kTiles),
            ...localGet(L_iPtr), ...localGet(L_matOff), ...i32Const(32), 0x6c, 0x6a,
            ...localGet(L_qPtr), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
            ...localGet(L_gPtr), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
            ...localGet(L_actI16Ptr), ...localGet(L_uDeltaPtr), ...localGet(L_inter), ...localGet(L_d), ...i32Const(6), 0x76,
            ...i32Const(0), ...i32Const(0), ...callFn(FN_TILE4_MATVEC_SIMD),
          0x05,
            ...i32Const(0), ...localSet(L_i),
            0x02, 0x40,
              0x03, 0x40,
                ...localGet(L_i), ...localGet(L_inter), 0x4e, 0x0d, 1,
                ...localGet(L_uDeltaPtr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...i64Const(0), ...i64Store(0),
                ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
                0x0c, 0,
              0x0b,
            0x0b,
          0x0b,

          // Load quats[i2]
          ...localGet(L_quatsPtr), ...localGet(L_i2), ...i32Const(4), 0x74, 0x6a, ...localTee(L_tmp),
          ...i32Load(0), 0xac, ...localSet(L_q0),
          ...localGet(L_tmp), ...i32Load(4), 0xac, ...localSet(L_q1),
          ...localGet(L_tmp), ...i32Load(8), 0xac, ...localSet(L_q2),
          ...localGet(L_tmp), ...i32Load(12), 0xac, ...localSet(L_q3),

          // rot_up_q15_scaled across 4-blocks
          ...i32Const(0), ...localSet(L_i),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_i), ...localGet(L_inter), 0x4e, 0x0d, 1,
              ...localGet(L_cDelta), ...i64Const(0), 0x52,
              0x04, 0x40,
                ...localGet(L_uDeltaPtr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...localTee(L_tmp),
                ...i64Load(0), ...localSet(L_u0),
                ...localGet(L_tmp), ...i64Load(8), ...localSet(L_u1),
                ...localGet(L_tmp), ...i64Load(16), ...localSet(L_u2),
                ...localGet(L_tmp), ...i64Load(24), ...localSet(L_u3),
                ...localGet(L_q0), ...localGet(L_u0), 0x7e, ...localGet(L_q1), ...localGet(L_u1), 0x7e, 0x7d,
                ...localGet(L_q2), ...localGet(L_u2), 0x7e, 0x7d, ...localGet(L_q3), ...localGet(L_u3), 0x7e, 0x7d,
                ...i64Const(15), 0x87, ...localSet(L_r0),
                ...localGet(L_q1), ...localGet(L_u0), 0x7e, ...localGet(L_q0), ...localGet(L_u1), 0x7e, 0x7c,
                ...localGet(L_q3), ...localGet(L_u2), 0x7e, 0x7d, ...localGet(L_q2), ...localGet(L_u3), 0x7e, 0x7c,
                ...i64Const(15), 0x87, ...localSet(L_r1),
                ...localGet(L_q2), ...localGet(L_u0), 0x7e, ...localGet(L_q3), ...localGet(L_u1), 0x7e, 0x7c,
                ...localGet(L_q0), ...localGet(L_u2), 0x7e, 0x7c, ...localGet(L_q1), ...localGet(L_u3), 0x7e, 0x7d,
                ...i64Const(15), 0x87, ...localSet(L_r2),
                ...localGet(L_q3), ...localGet(L_u0), 0x7e, ...localGet(L_q2), ...localGet(L_u1), 0x7e, 0x7d,
                ...localGet(L_q1), ...localGet(L_u2), 0x7e, 0x7c, ...localGet(L_q0), ...localGet(L_u3), 0x7e, 0x7c,
                ...i64Const(15), 0x87, ...localSet(L_r3),
              0x05,
                ...i64Const(0), ...localTee(L_r0), ...localTee(L_r1), ...localTee(L_r2), ...localSet(L_r3),
              0x0b,
              ...[L_r0, L_r1, L_r2, L_r3].flatMap((rLoc, idx) => [
                ...localGet(L_uBasePtr), ...localGet(L_i), ...i32Const(idx), 0x6a, ...i32Const(3), 0x74, 0x6a, ...i64Load(0),
                ...localGet(L_cBase), 0x7e,
                ...localGet(rLoc), ...localGet(L_cDelta), 0x7e, 0x7c,
                ...i64Const(31), 0x87,
                ...localTee(L_d0), ...i64Const(0), 0x55,
                0x04, I32,
                  ...localGet(L_d0), ...i64Const(4096), 0x55,
                  0x04, I32, ...i32Const(4096), 0x05, ...localGet(L_d0), 0xa7, 0x0b,
                0x05,
                  ...i32Const(0),
                0x0b,
                ...localTee(L_tmp),
                0xac, ...localSet([L_u0, L_u1, L_u2, L_u3][idx]),
                ...localGet(L_hqbPtr), ...localGet(L_i), ...i32Const(idx), 0x6a, ...i32Const(1), 0x74, 0x6a,
                ...localGet(L_tmp), ...i32Const(0), 0x4a,
                0x04, I32,
                  ...localGet(L_tmp), ...i32Const(3), 0x6c, ...i32Const(128), 0x6a, ...i32Const(8), 0x75,
                  ...localTee(L_tmp2), ...i32Const(7), 0x4a,
                  0x04, I32, ...i32Const(7), 0x05, ...localGet(L_tmp2), 0x0b,
                0x05,
                  ...i32Const(0),
                0x0b,
                ...i32Store16(0),
              ]),
              ...localGet(L_q0), ...localGet(L_u0), 0x7e, ...localGet(L_q1), ...localGet(L_u1), 0x7e, 0x7c,
              ...localGet(L_q2), ...localGet(L_u2), 0x7e, 0x7c, ...localGet(L_q3), ...localGet(L_u3), 0x7e, 0x7c,
              ...i64Const(15), 0x87, ...localSet(L_r0),
              ...i64Const(0), ...localGet(L_q1), 0x7d, ...localGet(L_u0), 0x7e, ...localGet(L_q0), ...localGet(L_u1), 0x7e, 0x7c,
              ...localGet(L_q3), ...localGet(L_u2), 0x7e, 0x7c, ...localGet(L_q2), ...localGet(L_u3), 0x7e, 0x7d,
              ...i64Const(15), 0x87, ...localSet(L_r1),
              ...i64Const(0), ...localGet(L_q2), 0x7d, ...localGet(L_u0), 0x7e, ...localGet(L_q3), ...localGet(L_u1), 0x7e, 0x7d,
              ...localGet(L_q0), ...localGet(L_u2), 0x7e, 0x7c, ...localGet(L_q1), ...localGet(L_u3), 0x7e, 0x7c,
              ...i64Const(15), 0x87, ...localSet(L_r2),
              ...i64Const(0), ...localGet(L_q3), 0x7d, ...localGet(L_u0), 0x7e, ...localGet(L_q2), ...localGet(L_u1), 0x7e, 0x7c,
              ...localGet(L_q1), ...localGet(L_u2), 0x7e, 0x7d, ...localGet(L_q0), ...localGet(L_u3), 0x7e, 0x7c,
              ...i64Const(15), 0x87, ...localSet(L_r3),
              ...emitQuantSgnToHqd(L_r0, 0),
              ...emitQuantSgnToHqd(L_r1, 1),
              ...emitQuantSgnToHqd(L_r2, 2),
              ...emitQuantSgnToHqd(L_r3, 3),
              ...localGet(L_i), ...i32Const(4), 0x6a, ...localSet(L_i),
              0x0c, 0,
            0x0b,
          0x0b,

          // down base accum i64 (mode 3)
          ...localGet(3), ...i32Const(240), 0x6c, ...localGet(L_i1), 0x6a, ...i32Const(1), 0x74, ...i32Const(1), 0x6a, ...localGet(L_gpm), 0x6c, ...localSet(L_matOff),
          ...localGet(L_b4PermPtr), ...localGet(L_dnCbPtr), ...localGet(L_kTiles),
          ...localGet(L_iPtr), ...localGet(L_matOff), ...i32Const(32), 0x6c, 0x6a,
          ...localGet(L_qPtr), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
          ...localGet(L_gPtr), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
          ...localGet(L_hqbPtr), ...localGet(L_rBasePtr), ...localGet(L_d), ...localGet(L_inter), ...i32Const(6), 0x76,
          ...i32Const(3), ...localGet(L_wQ15), ...callFn(FN_TILE4_MATVEC_SIMD),

          // down delta accum i64 (only if cDelta != 0)
          ...localGet(L_cDelta), ...i64Const(0), 0x52,
          0x04, 0x40,
            ...localGet(3), ...i32Const(240), 0x6c, ...localGet(L_i2), 0x6a, ...i32Const(120), 0x6a, ...i32Const(1), 0x74, ...i32Const(1), 0x6a, ...localGet(L_gpm), 0x6c, ...localSet(L_matOff),
            ...localGet(L_b4PermPtr), ...localGet(L_dnCbPtr), ...localGet(L_kTiles),
            ...localGet(L_iPtr), ...localGet(L_matOff), ...i32Const(32), 0x6c, 0x6a,
            ...localGet(L_qPtr), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
            ...localGet(L_gPtr), ...localGet(L_matOff), ...i32Const(1), 0x74, 0x6a,
            ...localGet(L_hqdPtr), ...localGet(L_rDeltaPtr), ...localGet(L_d), ...localGet(L_inter), ...i32Const(6), 0x76,
            ...i32Const(3), ...localGet(L_wQ15), ...callFn(FN_TILE4_MATVEC_SIMD),
          0x0b,

          ...localGet(L_k), ...i32Const(1), 0x6a, ...localSet(L_k),
          0x0c, 0,
        0x0b,
      0x0b,

      // 7. expertOut[i] += ((rBase[i] * cBase + rDelta[i] * cDelta) >> 15)
      ...i32Const(0), ...localSet(L_i),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_i), ...localGet(L_d), 0x4e, 0x0d, 1,
          ...localGet(L_expOutPtr), ...localGet(L_i), ...i32Const(2), 0x74, 0x6a, ...localTee(L_tmp),
          ...localGet(L_tmp), ...i32Load(0),
          ...localGet(L_rBasePtr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...i64Load(0), ...localGet(L_cBase), 0x7e,
          ...localGet(L_rDeltaPtr), ...localGet(L_i), ...i32Const(3), 0x74, 0x6a, ...i64Load(0), ...localGet(L_cDelta), 0x7e, 0x7c,
          ...i64Const(15), 0x87, 0xa7, 0x6a, ...i32Store(0),
          ...localGet(L_i), ...i32Const(1), 0x6a, ...localSet(L_i),
          0x0c, 0,
        0x0b,
      0x0b,
      0x0b,
    ]);
  })();

  // --------------------------------------------------------------------------
  // FN 20: tile4_matvec_simd(b4LutPtr, cbScaledPtr, kTiles, iPtr, qPtr, gPtr, actI16Ptr, outPtr, rows, gCols, mode, wQ15)
  // Vectorized WASM SIMD128 `i8x16.swizzle` + `i32x4.dot_i16x8_s` mirror of `tile4_matvec_acc`.
  // Zero floats; 100% bit-exact with `uor_r4_core::v10::tile4_rowtile_acc` and `tile4MatvecAccBigInt`.
  // --------------------------------------------------------------------------
  const fnTile4MatvecSimd = (() => {
    // Params: 0=b4Lut, 1=cbScaled, 2=kTiles, 3=iPtr, 4=qPtr, 5=gPtr, 6=actI16, 7=outPtr, 8=rows, 9=gCols, 10=mode, 11=wQ15
    // i32 locals (12..30 -> 19 locals):
    const L_ty = 12, L_tilesY = 13, L_kc = 14, L_gi = 15, L_gVal = 16;
    const L_qMask = 17, L_s = 18, L_lo = 19, L_tid = 20, L_permId = 21;
    const L_sign = 22, L_qTile = 23, L_kTilesStride = 24, L_iGrpPtr = 25;
    const L_xGrpPtr = 26, L_permBase = 27, L_signBase = 28, L_r0 = 29, L_tmp = 30;
    // i64 locals (31..36 -> 6 locals):
    const L_a0 = 31, L_a1 = 32, L_a2 = 33, L_a3 = 34, L_gBig = 35, L_tmp64 = 36;
    // v128 locals (37..40 -> 4 locals):
    const V_acc01 = 37, V_acc23 = 38, V_perm = 39, V_x = 40;

    const emitOutRow = (accL: number, dr: number) => [
      ...localGet(10), ...i32Const(0), 0x46,
      0x04, 0x40,
        // mode 0: outI64[r0 + dr] = acc
        ...localGet(7), ...localGet(L_r0), ...i32Const(dr), 0x6a, ...i32Const(3), 0x74, 0x6a,
        ...localGet(accL), ...i64Store(0),
      0x05,
        ...localGet(10), ...i32Const(1), 0x46,
        0x04, 0x40,
          // mode 1: outI32[r0 + dr] = acc > 0 ? min(acc >> 16, 4096) : 0
          ...localGet(7), ...localGet(L_r0), ...i32Const(dr), 0x6a, ...i32Const(2), 0x74, 0x6a,
          ...localGet(accL), ...i64Const(0), 0x55,
          0x04, I32,
            ...localGet(accL), ...i64Const(16), 0x87, ...localTee(L_tmp64),
            ...i64Const(4096), 0x55,
            0x04, I32, ...i32Const(4096), 0x05, ...localGet(L_tmp64), 0xa7, 0x0b,
          0x05,
            ...i32Const(0),
          0x0b,
          ...i32Store(0),
        0x05,
          ...localGet(10), ...i32Const(2), 0x46,
          0x04, 0x40,
            // mode 2: outI32[r0 + dr] += ((acc >> 18) * wQ15) >> 15
            ...localGet(7), ...localGet(L_r0), ...i32Const(dr), 0x6a, ...i32Const(2), 0x74, 0x6a, ...localTee(L_tmp),
            ...localGet(L_tmp), ...i32Load(0),
            ...localGet(accL), ...i64Const(18), 0x87,
            ...localGet(11), 0xac, 0x7e, ...i64Const(15), 0x87, 0xa7,
            0x6a, ...i32Store(0),
          0x05,
            // mode 3: outI64[r0 + dr] += ((acc >> 18) * wQ15) >> 15
            ...localGet(7), ...localGet(L_r0), ...i32Const(dr), 0x6a, ...i32Const(3), 0x74, 0x6a, ...localTee(L_tmp),
            ...localGet(L_tmp), ...i64Load(0),
            ...localGet(accL), ...i64Const(18), 0x87,
            ...localGet(11), 0xac, 0x7e, ...i64Const(15), 0x87,
            0x7c, ...i64Store(0),
          0x0b,
        0x0b,
      0x0b,
    ];

    return wrapBody([
      3, 19, I32, 6, I64, 4, V128,
      ...localGet(8), ...i32Const(2), 0x76, ...localSet(L_tilesY),
      ...localGet(2), ...i32Const(4), 0x74, ...localSet(L_kTilesStride),
      ...localGet(0), ...i32Const(96), 0x6a, ...localSet(L_permBase),
      ...localGet(0), ...i32Const(480), 0x6a, ...localSet(L_signBase),
      ...i32Const(0), ...localSet(L_ty),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_ty), ...localGet(L_tilesY), 0x4e, 0x0d, 1,
          ...i64Const(0), ...localTee(L_a0), ...localTee(L_a1), ...localTee(L_a2), ...localSet(L_a3),
          ...i32Const(0), ...localSet(L_kc),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_kc), ...localGet(9), 0x4e, 0x0d, 1,
              ...localGet(L_ty), ...localGet(9), 0x6c, ...localGet(L_kc), 0x6a, ...localSet(L_gi),
              ...localGet(5), ...localGet(L_gi), ...i32Const(1), 0x74, 0x6a, ...i32Load16U(0), ...localTee(L_gVal),
              ...i32Const(0), 0x47,
              0x04, 0x40,
                ...localGet(L_gVal), 0xad, ...localSet(L_gBig),
                ...localGet(4), ...localGet(L_gi), ...i32Const(1), 0x74, 0x6a, ...i32Load16U(0), ...localSet(L_qMask),
                ...localGet(3), ...localGet(L_gi), ...i32Const(5), 0x74, 0x6a, ...localSet(L_iGrpPtr),
                ...localGet(6), ...localGet(L_kc), ...i32Const(7), 0x74, 0x6a, ...localSet(L_xGrpPtr),
                ...v128ConstI32x4(0, 0, 0, 0), ...localTee(V_acc01), ...localSet(V_acc23),
                ...i32Const(0), ...localSet(L_s),
                0x02, 0x40,
                  0x03, 0x40,
                    ...localGet(L_s), ...i32Const(16), 0x4e, 0x0d, 1,
                    ...localGet(L_iGrpPtr), ...localGet(L_s), ...i32Const(1), 0x74, 0x6a, ...i32Load16U(0),
                    ...localTee(L_lo),
                    ...i32Const(14), 0x76, ...i32Const(3), 0x71,
                    ...localGet(L_qMask), ...localGet(L_s), 0x76, ...i32Const(1), 0x71, ...i32Const(2), 0x74,
                    0x72, ...localTee(L_qTile),
                    ...i32Const(0), 0x47,
                    0x04, 0x40,
                      ...localGet(L_lo), ...i32Const(31), 0x71, ...localSet(L_tid),
                      ...localGet(L_lo), ...i32Const(5), 0x76, ...i32Const(31), 0x71, ...localSet(L_permId),
                      ...localGet(L_lo), ...i32Const(10), 0x76, ...i32Const(15), 0x71, ...localSet(L_sign),
                      // permTile = i8x16.swizzle(cbScaled[qTile][tid], permMask16[permId])
                      ...localGet(1),
                      ...localGet(L_qTile), ...localGet(L_kTilesStride), 0x6c,
                      ...localGet(L_tid), ...i32Const(4), 0x74, 0x6a, 0x6a,
                      ...v128Load(4, 0),
                      ...localGet(L_permBase), ...localGet(L_permId), ...i32Const(4), 0x74, 0x6a,
                      ...v128Load(4, 0),
                      ...i8x16Swizzle(), ...localSet(V_perm),
                      // xVec = [x0,x1,x2,x3, x0,x1,x2,x3] * signVecI16x8[sign]
                      ...localGet(L_xGrpPtr), ...localGet(L_s), ...i32Const(3), 0x74, 0x6a,
                      ...v128Load64Splat(3, 0),
                      ...localGet(L_signBase), ...localGet(L_sign), ...i32Const(4), 0x74, 0x6a,
                      ...v128Load(4, 0),
                      ...i16x8Mul(), ...localSet(V_x),
                      // acc01 += dot(extend_low(permTile), xVec); acc23 += dot(extend_high(permTile), xVec)
                      ...localGet(V_acc01),
                      ...localGet(V_perm), ...i16x8ExtendLowI8x16S(), ...localGet(V_x), ...i32x4DotI16x8S(),
                      ...i32x4Add(), ...localSet(V_acc01),
                      ...localGet(V_acc23),
                      ...localGet(V_perm), ...i16x8ExtendHighI8x16S(), ...localGet(V_x), ...i32x4DotI16x8S(),
                      ...i32x4Add(), ...localSet(V_acc23),
                    0x0b,
                    ...localGet(L_s), ...i32Const(1), 0x6a, ...localSet(L_s),
                    0x0c, 0,
                  0x0b,
                0x0b,
                // Horizontal pair-add once per 4x64 group, widen to i64, scale by gVal
                ...localGet(L_a0),
                ...localGet(V_acc01), ...i32x4Extract(0), ...localGet(V_acc01), ...i32x4Extract(1), 0x6a, 0xac,
                ...localGet(L_gBig), 0x7e, 0x7c, ...localSet(L_a0),
                ...localGet(L_a1),
                ...localGet(V_acc01), ...i32x4Extract(2), ...localGet(V_acc01), ...i32x4Extract(3), 0x6a, 0xac,
                ...localGet(L_gBig), 0x7e, 0x7c, ...localSet(L_a1),
                ...localGet(L_a2),
                ...localGet(V_acc23), ...i32x4Extract(0), ...localGet(V_acc23), ...i32x4Extract(1), 0x6a, 0xac,
                ...localGet(L_gBig), 0x7e, 0x7c, ...localSet(L_a2),
                ...localGet(L_a3),
                ...localGet(V_acc23), ...i32x4Extract(2), ...localGet(V_acc23), ...i32x4Extract(3), 0x6a, 0xac,
                ...localGet(L_gBig), 0x7e, 0x7c, ...localSet(L_a3),
              0x0b,
              ...localGet(L_kc), ...i32Const(1), 0x6a, ...localSet(L_kc),
              0x0c, 0,
            0x0b,
          0x0b,
          ...localGet(L_ty), ...i32Const(2), 0x74, ...localSet(L_r0),
          ...emitOutRow(L_a0, 0),
          ...emitOutRow(L_a1, 1),
          ...emitOutRow(L_a2, 2),
          ...emitOutRow(L_a3, 3),
          ...localGet(L_ty), ...i32Const(1), 0x6a, ...localSet(L_ty),
          0x0c, 0,
        0x0b,
      0x0b,
      0x0b,
    ]);
  })();

  // --------------------------------------------------------------------------
  // FN 21: csr_argmax_vocab(mDesc, sDesc, vPos, vNeg, vScale, vBias, roPos, roNeg, vocab, roBytes) -> i32
  // Pure-integer SIMD128 two-stage 256-cell CSR readout argmax (zero floats, zero softmax).
  // Bit-exact mirror of `uor_r4_core::p3_csr_distill::csr_argmax_vocab_rows_int4`.
  // --------------------------------------------------------------------------
  const fnCsrArgmaxVocab = (() => {
    // Params: 0=mDesc, 1=sDesc, 2=vPos, 3=vNeg, 4=vScale, 5=vBias, 6=roPos, 7=roNeg, 8=vocab, 9=roBytes
    const L_topK = 10, L_cPos = 11, L_cNeg = 12, L_cScale = 13, L_cBias = 14, L_offsets = 15, L_tokens = 16;
    const L_topCPtr = 17, L_topSPtr = 18, L_simdEnd = 19, L_p1Off = 20, L_p2Off = 21;
    const L_c = 22, L_slot = 23, L_j = 24, L_start = 25, L_end = 26, L_pos = 27, L_tok = 28;
    const L_rowPos = 29, L_rowNeg = 30, L_dot = 31, L_logit = 32, L_bestTok = 33, L_bestLogit = 34;
    const L_found = 35, L_tmp = 36, L_off = 37;
    const L_wp64 = 38, L_wn64 = 39, L_ap64 = 40, L_an64 = 41;
    const L_wpV = 42, L_wnV = 43, L_acc0V = 44, L_acc1V = 45, L_acc2V = 46, L_apV = 47, L_anV = 48;

    return wrapBody([
      3, 28, I32, 4, I64, 7, V128,
      ...localGet(0), ...i32Load(208), ...localSet(L_topK),
      ...localGet(0), ...i32Load(212), ...localSet(L_cPos),
      ...localGet(0), ...i32Load(216), ...localSet(L_cNeg),
      ...localGet(0), ...i32Load(220), ...localSet(L_cScale),
      ...localGet(0), ...i32Load(224), ...localSet(L_cBias),
      ...localGet(0), ...i32Load(228), ...localSet(L_offsets),
      ...localGet(0), ...i32Load(232), ...localSet(L_tokens),
      ...localGet(1), ...i32Load(220), ...localSet(L_topCPtr),
      ...localGet(1), ...i32Load(224), ...localSet(L_topSPtr),
      ...localGet(9), ...i32Const(-16), 0x71, ...localSet(L_simdEnd),
      ...localGet(9), ...localTee(L_p1Off), ...i32Const(1), 0x74, ...localSet(L_p2Off),

      // Init topC[0..topK] = 0x7fffffff, topS[0..topK] = -2147483648
      ...i32Const(0), ...localSet(L_slot),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_slot), ...localGet(L_topK), 0x4e, 0x0d, 1,
          ...localGet(L_topCPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...i32Const(0x7fffffff), ...i32Store(0),
          ...localGet(L_topSPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...i32Const(-2147483648), ...i32Store(0),
          ...localGet(L_slot), ...i32Const(1), 0x6a, ...localSet(L_slot),
          0x0c, 0,
        0x0b,
      0x0b,

      // Stage 1: score all 256 centroids via SIMD128 & select top-K (score DESC, cell ASC)
      ...i32Const(0), ...localSet(L_c),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_c), ...i32Const(256), 0x4e, 0x0d, 1,
          ...localGet(L_c), ...localGet(9), 0x6c, ...localTee(L_tmp),
          ...localGet(L_cPos), 0x6a, ...localSet(L_rowPos),
          ...localGet(L_tmp), ...localGet(L_cNeg), 0x6a, ...localSet(L_rowNeg),
          ...emitSignedInt4RowDot({
            rowPos: L_rowPos, rowNeg: L_rowNeg, actPosParam: 6, actNegParam: 7, bytesPerRowParam: 9,
            L_off, L_simdEnd, L_p1Off, L_p2Off, L_dot,
            L_wpV, L_wnV, L_acc0V, L_acc1V, L_acc2V, L_apV, L_anV,
            L_wp64, L_wn64, L_ap64, L_an64,
          }),
          ...localGet(L_dot), 0xac,
          ...localGet(L_cScale), ...localGet(L_c), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
          0x7e, ...i64Const(8), 0x87, 0xa7,
          ...localGet(L_cBias), ...localGet(L_c), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0),
          0x6a, ...localSet(L_logit),
          // Insert (c, logit) into sorted top-K
          ...i32Const(0), ...localSet(L_slot),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_slot), ...localGet(L_topK), 0x4e, 0x0d, 1,
              ...localGet(L_topSPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...localSet(L_tmp),
              ...localGet(L_logit), ...localGet(L_tmp), 0x4a,
              ...localGet(L_logit), ...localGet(L_tmp), 0x46,
              ...localGet(L_c), ...localGet(L_topCPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), 0x48,
              0x71, 0x72,
              0x04, 0x40,
                ...localGet(L_topK), ...i32Const(1), 0x6b, ...localSet(L_j),
                0x02, 0x40,
                  0x03, 0x40,
                    ...localGet(L_j), ...localGet(L_slot), 0x4c, 0x0d, 1,
                    ...localGet(L_topSPtr), ...localGet(L_j), ...i32Const(2), 0x74, 0x6a,
                    ...localGet(L_topSPtr), ...localGet(L_j), ...i32Const(1), 0x6b, ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...i32Store(0),
                    ...localGet(L_topCPtr), ...localGet(L_j), ...i32Const(2), 0x74, 0x6a,
                    ...localGet(L_topCPtr), ...localGet(L_j), ...i32Const(1), 0x6b, ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...i32Store(0),
                    ...localGet(L_j), ...i32Const(1), 0x6b, ...localSet(L_j),
                    0x0c, 0,
                  0x0b,
                0x0b,
                ...localGet(L_topSPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...localGet(L_logit), ...i32Store(0),
                ...localGet(L_topCPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...localGet(L_c), ...i32Store(0),
                0x0c, 2,
              0x0b,
              ...localGet(L_slot), ...i32Const(1), 0x6a, ...localSet(L_slot),
              0x0c, 0,
            0x0b,
          0x0b,
          ...localGet(L_c), ...i32Const(1), 0x6a, ...localSet(L_c),
          0x0c, 0,
        0x0b,
      0x0b,

      // Stage 2: score ONLY tokens in top-K CSR cells (logit DESC, tok ASC)
      ...i32Const(0), ...localSet(L_bestTok),
      ...i32Const(-2147483648), ...localSet(L_bestLogit),
      ...i32Const(0), ...localSet(L_found),
      ...i32Const(0), ...localSet(L_slot),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_slot), ...localGet(L_topK), 0x4e, 0x0d, 1,
          ...localGet(L_topCPtr), ...localGet(L_slot), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...localSet(L_c),
          ...localGet(L_offsets), ...localGet(L_c), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...localSet(L_start),
          ...localGet(L_offsets), ...localGet(L_c), ...i32Const(1), 0x6a, ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...localSet(L_end),
          ...localGet(L_start), ...localSet(L_pos),
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_pos), ...localGet(L_end), 0x4f, 0x0d, 1,
              ...localGet(L_tokens), ...localGet(L_pos), ...i32Const(2), 0x74, 0x6a, ...i32Load(0), ...localSet(L_tok),
              ...localGet(L_tok), ...localGet(9), 0x6c, ...localTee(L_tmp),
              ...localGet(2), 0x6a, ...localSet(L_rowPos),
              ...localGet(L_tmp), ...localGet(3), 0x6a, ...localSet(L_rowNeg),
              ...emitSignedInt4RowDot({
                rowPos: L_rowPos, rowNeg: L_rowNeg, actPosParam: 6, actNegParam: 7, bytesPerRowParam: 9,
                L_off, L_simdEnd, L_p1Off, L_p2Off, L_dot,
                L_wpV, L_wnV, L_acc0V, L_acc1V, L_acc2V, L_apV, L_anV,
                L_wp64, L_wn64, L_ap64, L_an64,
              }),
              ...localGet(L_dot), 0xac,
              ...localGet(4), ...localGet(L_tok), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
              0x7e, ...i64Const(8), 0x87, 0xa7,
              ...localGet(5), ...localGet(L_tok), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0),
              0x6a, ...localSet(L_logit),
              ...localGet(L_found), 0x45,
              ...localGet(L_logit), ...localGet(L_bestLogit), 0x4a, 0x72,
              ...localGet(L_logit), ...localGet(L_bestLogit), 0x46,
              ...localGet(L_tok), ...localGet(L_bestTok), 0x49, 0x71, 0x72,
              0x04, 0x40,
                ...localGet(L_logit), ...localSet(L_bestLogit),
                ...localGet(L_tok), ...localSet(L_bestTok),
                ...i32Const(1), ...localSet(L_found),
              0x0b,
              ...localGet(L_pos), ...i32Const(1), 0x6a, ...localSet(L_pos),
              0x0c, 0,
            0x0b,
          0x0b,
          ...localGet(L_slot), ...i32Const(1), 0x6a, ...localSet(L_slot),
          0x0c, 0,
        0x0b,
      0x0b,

      // Fallback if all selected cells were empty
      ...localGet(L_found), 0x45, ...localGet(8), ...i32Const(0), 0x4a, 0x71,
      0x04, 0x40,
        ...i32Const(0), ...localSet(L_tok),
        0x02, 0x40,
          0x03, 0x40,
            ...localGet(L_tok), ...localGet(8), 0x4e, 0x0d, 1,
            ...localGet(L_tok), ...localGet(9), 0x6c, ...localTee(L_tmp),
            ...localGet(2), 0x6a, ...localSet(L_rowPos),
            ...localGet(L_tmp), ...localGet(3), 0x6a, ...localSet(L_rowNeg),
            ...emitSignedInt4RowDot({
              rowPos: L_rowPos, rowNeg: L_rowNeg, actPosParam: 6, actNegParam: 7, bytesPerRowParam: 9,
              L_off, L_simdEnd, L_p1Off, L_p2Off, L_dot,
              L_wpV, L_wnV, L_acc0V, L_acc1V, L_acc2V, L_apV, L_anV,
              L_wp64, L_wn64, L_ap64, L_an64,
            }),
            ...localGet(L_dot), 0xac,
            ...localGet(4), ...localGet(L_tok), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0), 0xac,
            0x7e, ...i64Const(8), 0x87, 0xa7,
            ...localGet(5), ...localGet(L_tok), ...i32Const(1), 0x74, 0x6a, ...i32Load16S(0),
            0x6a, ...localSet(L_logit),
            ...localGet(L_found), 0x45,
            ...localGet(L_logit), ...localGet(L_bestLogit), 0x4a, 0x72,
            ...localGet(L_logit), ...localGet(L_bestLogit), 0x46,
            ...localGet(L_tok), ...localGet(L_bestTok), 0x49, 0x71, 0x72,
            0x04, 0x40,
              ...localGet(L_logit), ...localSet(L_bestLogit),
              ...localGet(L_tok), ...localSet(L_bestTok),
              ...i32Const(1), ...localSet(L_found),
            0x0b,
            ...localGet(L_tok), ...i32Const(1), 0x6a, ...localSet(L_tok),
            0x0c, 0,
          0x0b,
        0x0b,
      0x0b,

      ...localGet(L_bestTok),
      0x0b,
    ]);
  })();

  // --------------------------------------------------------------------------
  // FN 22: mtp_draft_step(mDesc, sDesc, outDraftPtr) -> numHeads
  // Pure-integer MTP draft projections from post-backbone state.actPos/actNeg.
  // Reuses FN_MATVEC_INT4, FN_RMSNORM, FN_ENCODE_INT4, and FN_CSR_ARGMAX_VOCAB / FN_VOCAB_ARGMAX_INT4.
  // --------------------------------------------------------------------------
  const fnMtpDraftStep = (() => {
    // Params: 0=mDesc, 1=sDesc, 2=outDraftPtr
    // i32 locals (3..15 -> 13 locals):
    const L_nh = 3, L_tbl = 4, L_k = 5, L_entry = 6;
    const L_roDim = 7, L_dBytes = 8, L_roBytes = 9, L_vocab = 10;
    const L_roVec = 11, L_roNormed = 12, L_actPos = 13, L_actNeg = 14, L_tok = 15;
    return wrapBody([
      1, 13, I32,
      // Return 0 immediately if mtpActive == 0
      ...localGet(0), ...i32Load(236), 0x45,
      0x04, 0x40,
        ...i32Const(0), 0x0f,
      0x0b,
      ...localGet(0), ...i32Load(240), ...localSet(L_nh),
      ...localGet(0), ...i32Load(244), ...localSet(L_tbl),
      ...localGet(0), ...i32Load(32), ...localSet(L_roDim),
      ...localGet(0), ...i32Load(100), ...localSet(L_dBytes),
      ...localGet(0), ...i32Load(112), ...localSet(L_roBytes),
      ...localGet(0), ...i32Load(28), ...localSet(L_vocab),
      ...localGet(1), ...i32Load(36), ...localSet(L_roVec),
      ...localGet(1), ...i32Load(40), ...localSet(L_roNormed),
      ...localGet(1), ...i32Load(44), ...localSet(L_actPos),
      ...localGet(1), ...i32Load(48), ...localSet(L_actNeg),
      ...i32Const(0), ...localSet(L_k),
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_k), ...localGet(L_nh), 0x4e, 0x0d, 1,
          ...localGet(L_tbl), ...localGet(L_k), ...i32Const(12), 0x6c, 0x6a, ...localSet(L_entry),
          // matvec_int4_q8_clamped(proj[k], actPos, actNeg -> roVec, shift=8, mode=0)
          ...localGet(L_entry), ...i32Load(0),
          ...localGet(L_entry), ...i32Load(4),
          ...localGet(L_entry), ...i32Load(8),
          ...i32Const(0),
          ...localGet(L_actPos), ...localGet(L_actNeg),
          ...localGet(L_roVec), ...localGet(L_roDim), ...localGet(L_dBytes),
          ...i32Const(8), ...i32Const(0),
          ...callFn(FN_MATVEC_INT4),
          // rmsNormQ8(roVec -> roNormed) + encodeInt4(roNormed -> roPos/roNeg)
          ...localGet(L_roVec), ...localGet(L_roNormed), ...localGet(L_roDim), ...callFn(FN_RMSNORM),
          ...localGet(L_roNormed), ...localGet(L_roDim),
          ...localGet(1), ...i32Load(60), ...localGet(1), ...i32Load(64),
          ...i32Const(0), ...localGet(L_roBytes),
          ...callFn(FN_ENCODE_INT4),
          // CSR argmax if csrActive==1, else full-vocab argmax
          ...localGet(0), ...i32Load(204),
          0x04, I32,
            ...localGet(0), ...localGet(1),
            ...localGet(0), ...i32Load(64), ...localGet(0), ...i32Load(68),
            ...localGet(0), ...i32Load(72), ...localGet(0), ...i32Load(76),
            ...localGet(1), ...i32Load(60), ...localGet(1), ...i32Load(64),
            ...localGet(L_vocab), ...localGet(L_roBytes),
            ...callFn(FN_CSR_ARGMAX_VOCAB),
          0x05,
            ...localGet(0), ...i32Load(64), ...localGet(0), ...i32Load(68),
            ...localGet(0), ...i32Load(72), ...localGet(0), ...i32Load(76),
            ...localGet(1), ...i32Load(60), ...localGet(1), ...i32Load(64),
            ...i32Const(0), ...localGet(L_vocab), ...localGet(L_roBytes),
            ...callFn(FN_VOCAB_ARGMAX_INT4),
          0x0b,
          ...localSet(L_tok),
          ...localGet(2), ...localGet(L_k), ...i32Const(2), 0x74, 0x6a, ...localGet(L_tok), ...i32Store(0),
          ...localGet(L_k), ...i32Const(1), 0x6a, ...localSet(L_k),
          0x0c, 0,
        0x0b,
      0x0b,
      ...localGet(L_nh),
      0x0b,
    ]);
  })();

  const codeSection = wasmSection(10, [
    23,
    ...fnIsqrt64,
    ...fnRmsNorm,
    ...fnEncodeInt4,
    ...fnEncodeUint4,
    ...fnMatvecInt4,
    ...fnMatvecUint4Accum,
    ...fnVocabArgmax,
    ...buildE8FuncBody(false),
    ...buildE8FuncBody(true),
    ...fnEvalShL4,
    ...fnHopfStep,
    ...fnRunBlockRange,
    ...fnForwardStep,
    ...fnCayleyS3Q30,
    ...fnIsqrtNormS3Q30,
    ...fnS3PrimaryStep,
    ...buildHam2FuncBody(false),
    ...buildHam2FuncBody(true),
    ...fnTile4MatvecAcc,
    ...fnMoE2I2IStep,
    ...fnTile4MatvecSimd,
    ...fnCsrArgmaxVocab,
    ...fnMtpDraftStep,
  ]);

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSection,
    ...importSection,
    ...funcSection,
    ...exportSection,
    ...codeSection,
  ]);
}

let cachedFullWasmModule: WebAssembly.Module | null = null;

function getCompiledFullWasmModule(): WebAssembly.Module {
  if (!cachedFullWasmModule) {
    cachedFullWasmModule = new WebAssembly.Module(buildFullUorlSimd128Wasm());
  }
  return cachedFullWasmModule;
}

interface FullUorlWasmExports {
  forward_step_full(
    modelDescPtr: number,
    stateDescPtr: number,
    tokenId: number,
    penaltyPtr: number
  ): number;
  e8_matvec_up_simd128(
    rootPtr: number,
    iPtr: number,
    qPtr: number,
    gPtr: number,
    actPtr: number,
    outPtr: number,
    rows: number,
    groupsPerRow: number
  ): void;
  e8_matvec_down_accum_simd128(
    rootPtr: number,
    iPtr: number,
    qPtr: number,
    gPtr: number,
    actPtr: number,
    outPtr: number,
    rows: number,
    groupsPerRow: number,
    wQ15: number
  ): void;
  s3_primary_step_wasm(
    modelDescPtr: number,
    blkDescPtr: number,
    stateDescPtr: number,
    blockIdx: number
  ): void;
  ham2_matvec_up_wasm(
    zaPtr: number,
    zbPtr: number,
    iPtr: number,
    qPtr: number,
    gPtr: number,
    actPtr: number,
    outPtr: number,
    rows: number,
    gCols: number
  ): void;
  ham2_matvec_down_accum_wasm(
    zaPtr: number,
    zbPtr: number,
    iPtr: number,
    qPtr: number,
    gPtr: number,
    actPtr: number,
    outPtr: number,
    rows: number,
    gCols: number,
    wQ15: number
  ): void;
  tile4_matvec_acc_wasm(
    b4PermPtr: number,
    cbPtr: number,
    iPtr: number,
    qPtr: number,
    gPtr: number,
    actI32Ptr: number,
    outPtr: number,
    rows: number,
    gCols: number,
    mode: number,
    wQ15: number
  ): void;
  moe_2i2i_step_wasm(
    modelDescPtr: number,
    blkDescPtr: number,
    stateDescPtr: number,
    blockIdx: number
  ): void;
  tile4_matvec_simd_wasm(
    b4LutPtr: number,
    cbScaledPtr: number,
    kTiles: number,
    iPtr: number,
    qPtr: number,
    gPtr: number,
    actI16Ptr: number,
    outPtr: number,
    rows: number,
    gCols: number,
    mode: number,
    wQ15: number
  ): void;
  mtp_draft_step_wasm(
    modelDescPtr: number,
    stateDescPtr: number,
    outDraftPtr: number
  ): number;
}

const HEAD_DECAY_Q8_V6 = [128, 176, 208, 224, 236, 244, 250, 254];
const HEAD_DECAY_Q10_V11D = [512, 704, 832, 928, 976, 1008, 1020, 1023];
const Q30_ONE = 1 << 30;

/**
 * Full-model WebAssembly SIMD128 runner for UORL v8 and UORL v10.
 *
 * Mounts ALL model weights directly inside ONE 4096-aligned `WebAssembly.Memory`
 * arena and rebinds the model's TypedArray references onto that memory so:
 *  - ZERO duplicate RAM (single copy in memory!)
 *  - Live in-place weight mutations (e.g., unit tests) stay coherent automatically!
 *  - Every token step is ONE single WASM call (`forward_step_full`).
 */
export class WasmSimd128FullUorlEngine {
  readonly memory: WebAssembly.Memory;
  readonly exports: FullUorlWasmExports;
  readonly modelDescPtr: number;
  readonly stateDescPtr: number;
  readonly penaltyBufPtr: number;
  readonly vocabSize: number;
  readonly numBlocks: number;
  readonly dModel: number;
  readonly numHeads: number;
  readonly dHead: number;
  readonly shModes: number;
  readonly memMode: number;

  // Persistent state views inside WASM memory
  private readonly s3View: Int32Array;
  private readonly cl06View: Uint8Array;
  private readonly convHistView: Int32Array;
  private readonly hmemView: Int32Array;
  private readonly prevKHatView: Int32Array;
  private readonly lastHeadBetaView: Int32Array;
  private readonly lastHeadMemSqView: BigInt64Array;
  private readonly carrierView: Int32Array;
  private readonly normedView: Int32Array;
  private readonly penaltyView: Int32Array;
  private readonly s3bTokPosView: Int32Array;
  private readonly s3bChunkAccumView: BigInt64Array;
  private readonly s3bPrevUpView: Int32Array;
  private readonly s3pActive: boolean;
  private readonly s3pTokPosView: Int32Array;
  private readonly s3pChunkPrefixView: Int32Array;
  private readonly s3pQLocalView: Int32Array;
  private readonly s3pHistKIdxView: Uint8Array;
  private readonly s3pHistKGainView: Int32Array;
  private readonly s3pHistVQ8View: Int16Array;
  private readonly mtpActive: boolean;
  private readonly mtpDraftOutPtr: number;
  private readonly mtpDraftOutView: Int32Array;

  private activeState: WasmRuntimeStateLike | null = null;

  constructor(model: WasmFullModelLike) {
    const h = model.header;
    const isV10 = h.version === UORL_V10_VERSION;
    if (h.version !== 8 && !isV10) {
      throw new Error(`WasmSimd128FullUorlEngine supports UORL v8 and v10 (got v${h.version})`);
    }
    this.vocabSize = h.vocabSize;
    this.numBlocks = h.numBlocks;
    this.dModel = h.dModel;
    this.numHeads = Math.max(1, h.numHeads);
    this.dHead = Math.trunc(h.dModel / this.numHeads);
    this.shModes = h.shModes;
    this.memMode = model.memMode ?? 0;

    const d = h.dModel;
    const inter = Math.max(1, h.expertInter);
    const sInter = Math.max(0, h.sharedInter);
    const ne = h.numExperts;
    const nh = h.numHeads;
    const shm = h.shModes;
    const roDim = Math.max(1, h.roDim || d);
    const dBytes = Math.ceil(d / 64) * 8;
    const sBytes = Math.ceil(Math.max(1, sInter) / 64) * 8;
    const interBytes = Math.ceil(inter / 64) * 8;
    const roBytes = Math.ceil(roDim / 64) * 8;

    // Pass 1: measure total arena size with clean 16-byte / 4096-byte alignment
    let cursor = 64;
    const alloc = (bytes: number, align = 16): number => {
      const rem = cursor % align;
      if (rem !== 0) cursor += align - rem;
      const ptr = cursor;
      cursor += bytes;
      return ptr;
    };

    const measureMat = (m: WasmBitPlaneMatrixLike) => {
      alloc(m.posU32.byteLength, 16);
      alloc(m.negU32.byteLength, 16);
      alloc(m.rowScaleQ15.byteLength, 16);
    };

    // Descriptors + constants
    alloc(288, 16); // modelDesc (extended to 288 bytes for Stage 3B + S3Primary + Ham2 + Tile4 + MoE 2I2I + CSR + MTP)
    alloc(256, 16); // stateDesc (extended to 256 bytes for mem_mode 6..10 + Stage 3B + S3Primary + Tile4/MoE + CSR + MTP)
    alloc(64, 16);  // headDecays ([0..31]=Q8, [32..63]=Q10)
    alloc(h.numBlocks * 160, 16); // blockDescs (extended to 160 bytes for S3P + Tile4 CB + MoE router)

    // Weights: embed + blocks + readout
    alloc(model.embedQ8.byteLength, 16);
    if (model.stage3b) {
      alloc(model.stage3b.wUpInjQ10.byteLength, 16);
    }
    const hasS3p = model.s3Primary !== undefined;
    const hasMoe2i2i = model.moe2i2i !== undefined;
    this.s3pActive = hasS3p;
    if (hasS3p || hasMoe2i2i) {
      alloc(120 * 4 * 4, 16); // quatsQ15 (shared between S3Primary & MoE 2I2I)
    }
    if (hasS3p) {
      alloc(120 * 120, 16);   // relClassLut
    }
    const expertWeightCode =
      isV10 && model.v10Experts
        ? (model.v10Experts.weightCode ?? UORL_V10_WEIGHT_CODE_E8)
        : UORL_V10_WEIGHT_CODE_E8;
    const isHam2V10 = isV10 && expertWeightCode === UORL_V10_WEIGHT_CODE_HOPF2I_HAM2;
    const isTile4V10 = isV10 && expertWeightCode === UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4;
    if (isTile4V10) {
      alloc(B4_SIMD_LUT.byteLength, 16); // b4Perm(96) + permMask16(384) + signVecI16x8(256) = 736 B
    }
    for (let b = 0; b < h.numBlocks; b++) {
      const blk = model.blocks[b];
      alloc(blk.wConv.byteLength, 16);
      alloc(blk.wRotor.byteLength, 16);
      alloc(blk.wShK.byteLength, 16);
      alloc(blk.wShQ.byteLength, 16);
      alloc(blk.wShOut.byteLength, 16);
      alloc(blk.routerBias.byteLength, 16);
      measureMat(blk.wAttnQ);
      measureMat(blk.wAttnK);
      measureMat(blk.wAttnV!);
      measureMat(blk.wGate!);
      if (sInter > 0) {
        measureMat(blk.sharedUp);
        measureMat(blk.sharedDown);
      }
      if (!isV10) {
        alloc(ne * 12, 16); // v8ExpUpTable
        alloc(ne * 12, 16); // v8ExpDownTable
        for (let e = 0; e < ne; e++) {
          measureMat(blk.expertsUp[e]);
          measureMat(blk.expertsDown[e]);
        }
      }
      if (hasS3p) {
        const s3pb = model.s3Primary!.blocks[b];
        alloc(s3pb.wRotorQ15.byteLength, 16);
        alloc(s3pb.omegaHeadQ15.byteLength, 16);
        alloc(s3pb.classTableQ10.byteLength, 16);
        alloc(s3pb.gateS3Q10.byteLength, 16);
      }
      if (isTile4V10 && model.tile4Codebooks) {
        const cbBytes = model.tile4Codebooks.upCbI8[b].byteLength;
        alloc(cbBytes, 16);
        alloc(model.tile4Codebooks.downCbI8[b].byteLength, 16);
        alloc(8 * cbBytes, 16); // upCbScaled[8][kTiles][16]
        alloc(8 * model.tile4Codebooks.downCbI8[b].byteLength, 16); // dnCbScaled[8][kTiles][16]
      }
      if (hasMoe2i2i) {
        const m2b = model.moe2i2i!.blocks[b];
        alloc(m2b.wR1Q12.byteLength, 16);
        alloc(m2b.wR2Q12.byteLength, 16);
        alloc(m2b.b1Q12.byteLength, 16);
        alloc(m2b.b2Q12.byteLength, 16);
      }
    }
    measureMat(model.roProj);
    measureMat(model.vocabRows);
    alloc(model.vocabBiasQ8.byteLength, 16);
    const hasCsr = model.csrReadout !== undefined;
    if (hasCsr && model.csrReadout) {
      measureMat(model.csrReadout.centroids);
      alloc(model.csrReadout.cellBiasQ8.byteLength, 16);
      alloc(model.csrReadout.cellOffsets.byteLength, 16);
      alloc(model.csrReadout.cellTokens.byteLength, 16);
    }
    const hasMtp = model.mtp !== undefined;
    this.mtpActive = hasMtp;
    if (hasMtp && model.mtp) {
      alloc(model.mtp.numHeads * 12, 16); // mtpProjTable
      for (let k = 0; k < model.mtp.numHeads; k++) {
        measureMat(model.mtp.proj[k]);
      }
    }

    // E8 root table or Ham2 Z[phi] tables & 4096-aligned packed planes (v10)
    if (isV10 && model.v10Experts) {
      if (isTile4V10) {
        // B4 perm table allocated above
      } else if (isHam2V10) {
        alloc(241 * 4, 4096); // zPhiA padded (964 B)
        alloc(241 * 4, 16);   // zPhiB padded (964 B)
      } else {
        alloc(241 * 8, 4096); // E8 root table (1928 B)
      }
      alloc(model.v10Experts.planeI.byteLength, 4096);
      alloc(model.v10Experts.planeQ.byteLength, 4096);
      alloc(model.v10Experts.planeG.byteLength, 4096);
    }

    // Runtime state buffers
    alloc(h.numBlocks * 4 * 4, 16);        // s3States
    alloc(Math.max(16, h.numBlocks), 16);  // cl06Frames
    alloc(h.numBlocks * 3 * d * 4, 16);    // convHist
    alloc(h.numBlocks * d * shm * 4, 16);  // harmonicMem
    alloc(d * 4, 16);                      // carrier
    alloc(d * 4, 16);                      // normed
    alloc(inter * 4, 16);                  // hidden
    alloc(Math.max(1, sInter) * 4, 16);    // sharedHidden
    alloc(d * 4, 16);                      // expertOut
    alloc(roDim * 4, 16);                  // roVec
    alloc(roDim * 4, 16);                  // roNormed
    alloc(3 * dBytes, 16);                 // actPos
    alloc(3 * dBytes, 16);                 // actNeg
    alloc(3 * interBytes, 16);             // hidPos
    alloc(3 * sBytes, 16);                 // shidPos
    alloc(3 * roBytes, 16);                // roPos
    alloc(3 * roBytes, 16);                // roNeg
    alloc(25 * 2, 16);                     // shBasis
    alloc(nh * shm * 4, 16);               // qProj
    alloc(nh * shm * 4, 16);               // kProj
    alloc(d * 4, 16);                      // vProj
    alloc(d * 2, 16);                      // actI16
    alloc(inter * 2, 16);                  // hidI16
    alloc((shm * 2 + ne) * 4, 16);         // scratch (kSh + qSh + gateScores)
    alloc(h.numBlocks * nh * shm * 4, 16); // prevKHat (mem_mode >= 6)
    alloc(Math.max(16, nh * 4), 16);       // lastHeadBeta
    alloc(Math.max(16, nh * 8), 16);       // lastHeadMemSq
    alloc(Math.max(16, shm * 4), 16);      // dmArr scratch
    alloc(h.vocabSize * 4, 16);            // penaltyBuf
    alloc(16, 16);                         // s3bTokPos
    alloc(d * 8, 16);                      // s3bChunkAccum
    alloc(d * 4, 16);                      // s3bPrevUp
    alloc(d * 4, 16);                      // s3bScratch
    if (hasS3p) {
      alloc(Math.max(16, h.numBlocks * 4), 16);          // s3pTokPos
      alloc(h.numBlocks * nh * 16, 16);                  // s3pChunkPrefix
      alloc(h.numBlocks * nh * 16, 16);                  // s3pQLocal
      alloc(Math.max(16, h.numBlocks * 64 * nh), 16);    // s3pHistKIdx
      alloc(h.numBlocks * 64 * nh * 4, 16);              // s3pHistKGain
      alloc(h.numBlocks * 64 * d * 2, 16);               // s3pHistVQ8
      alloc((nh + 1) * 16, 16);                          // s3pQRotor + dq scratch
      alloc(Math.max(16, nh * 8), 16);                   // s3pPhasors
      alloc(64 * 8, 16);                                 // s3pAU64
      alloc(64 * 4, 16);                                 // s3pWQ14
    }
    if (isTile4V10 || hasMoe2i2i) {
      alloc(d * 4, 16);                                  // moeActI32
      alloc(Math.max(16, roDim), 16);                    // moeHI8
      alloc(inter * 8, 16);                              // moeUBase
      alloc(inter * 8, 16);                              // moeUDelta
      alloc(d * 8, 16);                                  // moeRBase
      alloc(d * 8, 16);                                  // moeRDelta
      alloc(inter * 4, 16);                              // moeHqb
      alloc(inter * 4, 16);                              // moeHqd
      alloc(120 * 8, 16);                                // moeRaw0
      alloc(120 * 8, 16);                                // moeRaw1
      alloc(120 * 8, 16);                                // moeSel0
      alloc(120 * 8, 16);                                // moeSel1
      alloc(512, 16);                                    // moeScratch
    }
    if (hasCsr) {
      alloc(16 * 4, 16); // csrTopC
      alloc(16 * 4, 16); // csrTopS
    }
    if (hasMtp) {
      alloc(16, 16); // mtpDraftOut (up to 4 i32)
    }

    const totalBytes = align4096(cursor);
    const pages = Math.max(1, Math.ceil(totalBytes / 65536));
    this.memory = new WebAssembly.Memory({ initial: pages });
    const inst = new WebAssembly.Instance(getCompiledFullWasmModule(), {
      env: { memory: this.memory },
    });
    this.exports = inst.exports as unknown as FullUorlWasmExports;

    // Pass 2: place tensors directly into WASM memory and rebind model TypedArrays
    const buf = this.memory.buffer;
    const u8 = new Uint8Array(buf);
    const i32 = new Int32Array(buf);
    cursor = 64;

    const placeI16 = (src: Int16Array): { ptr: number; view: Int16Array } => {
      const ptr = alloc(src.byteLength, 16);
      const view = new Int16Array(buf, ptr, src.length);
      view.set(src);
      return { ptr, view };
    };
    const placeU32 = (src: Uint32Array): { ptr: number; view: Uint32Array } => {
      const ptr = alloc(src.byteLength, 16);
      const view = new Uint32Array(buf, ptr, src.length);
      view.set(src);
      return { ptr, view };
    };
    const placeMat = (mat: WasmBitPlaneMatrixLike): [number, number, number] => {
      const p = placeU32(mat.posU32);
      const n = placeU32(mat.negU32);
      const s = placeI16(mat.rowScaleQ15);
      mat.posU32 = p.view;
      mat.negU32 = n.view;
      mat.rowScaleQ15 = s.view;
      return [p.ptr, n.ptr, s.ptr];
    };

    this.modelDescPtr = alloc(288, 16);
    this.stateDescPtr = alloc(256, 16);
    const headDecaysPtr = alloc(64, 16);
    for (let i = 0; i < 8; i++) {
      i32[(headDecaysPtr >>> 2) + i] = HEAD_DECAY_Q8_V6[i];
      i32[(headDecaysPtr >>> 2) + 8 + i] = HEAD_DECAY_Q10_V11D[i];
    }
    const blockDescsPtr = alloc(h.numBlocks * 160, 16);

    const embPlaced = placeI16(model.embedQ8);
    model.embedQ8 = embPlaced.view;
    const s3bInjPlaced = model.stage3b ? placeI16(model.stage3b.wUpInjQ10) : null;
    if (model.stage3b && s3bInjPlaced) {
      model.stage3b.wUpInjQ10 = s3bInjPlaced.view;
    }
    let s3pQuatsPtr = 0;
    let s3pRelLutPtr = 0;
    if (hasS3p || hasMoe2i2i) {
      const tbl = getS3PrimaryTables();
      s3pQuatsPtr = alloc(tbl.quatsQ15.byteLength, 16);
      new Int32Array(buf, s3pQuatsPtr, tbl.quatsQ15.length).set(tbl.quatsQ15);
      if (hasS3p) {
        s3pRelLutPtr = alloc(tbl.relClassLut.byteLength, 16);
        u8.set(tbl.relClassLut, s3pRelLutPtr);
      }
    }
    let tile4B4PermPtr = 0;
    if (isTile4V10) {
      tile4B4PermPtr = alloc(B4_SIMD_LUT.byteLength, 16);
      u8.set(B4_SIMD_LUT, tile4B4PermPtr);
    }

    for (let b = 0; b < h.numBlocks; b++) {
      const blk = model.blocks[b];
      const bd = (blockDescsPtr + b * 160) >>> 2;

      const cP = placeI16(blk.wConv); blk.wConv = cP.view; i32[bd + 0] = cP.ptr;
      const rP = placeI16(blk.wRotor); blk.wRotor = rP.view; i32[bd + 1] = rP.ptr;
      const kP = placeI16(blk.wShK); blk.wShK = kP.view; i32[bd + 2] = kP.ptr;
      const qP = placeI16(blk.wShQ); blk.wShQ = qP.view; i32[bd + 3] = qP.ptr;
      const oP = placeI16(blk.wShOut); blk.wShOut = oP.view; i32[bd + 4] = oP.ptr;
      const rbP = placeI16(blk.routerBias); blk.routerBias = rbP.view; i32[bd + 5] = rbP.ptr;

      const [aqP, aqN, aqS] = placeMat(blk.wAttnQ);
      i32[bd + 6] = aqP; i32[bd + 7] = aqN; i32[bd + 8] = aqS;
      const [akP, akN, akS] = placeMat(blk.wAttnK);
      i32[bd + 9] = akP; i32[bd + 10] = akN; i32[bd + 11] = akS;
      const [avP, avN, avS] = placeMat(blk.wAttnV!);
      i32[bd + 12] = avP; i32[bd + 13] = avN; i32[bd + 14] = avS;
      const [gP, gN, gS] = placeMat(blk.wGate!);
      i32[bd + 15] = gP; i32[bd + 16] = gN; i32[bd + 17] = gS;

      if (sInter > 0) {
        const [suP, suN, suS] = placeMat(blk.sharedUp);
        i32[bd + 18] = suP; i32[bd + 19] = suN; i32[bd + 20] = suS;
        const [sdP, sdN, sdS] = placeMat(blk.sharedDown);
        i32[bd + 21] = sdP; i32[bd + 22] = sdN; i32[bd + 23] = sdS;
      }

      if (!isV10) {
        const upTblPtr = alloc(ne * 12, 16);
        const dnTblPtr = alloc(ne * 12, 16);
        i32[bd + 24] = upTblPtr;
        i32[bd + 25] = dnTblPtr;
        for (let e = 0; e < ne; e++) {
          const [uP, uN, uS] = placeMat(blk.expertsUp[e]);
          const uOff = (upTblPtr + e * 12) >>> 2;
          i32[uOff + 0] = uP; i32[uOff + 1] = uN; i32[uOff + 2] = uS;
          const [dP, dN, dS] = placeMat(blk.expertsDown[e]);
          const dOff = (dnTblPtr + e * 12) >>> 2;
          i32[dOff + 0] = dP; i32[dOff + 1] = dN; i32[dOff + 2] = dS;
        }
      }
      if (hasS3p) {
        const s3pb = model.s3Primary!.blocks[b];
        const wp = placeI16(s3pb.wRotorQ15); s3pb.wRotorQ15 = wp.view; i32[bd + 26] = wp.ptr;
        const op = placeI16(s3pb.omegaHeadQ15); s3pb.omegaHeadQ15 = op.view; i32[bd + 27] = op.ptr;
        const cp = placeI16(s3pb.classTableQ10); s3pb.classTableQ10 = cp.view; i32[bd + 28] = cp.ptr;
        const gp = placeI16(s3pb.gateS3Q10); s3pb.gateS3Q10 = gp.view; i32[bd + 29] = gp.ptr;
      }
      if (isTile4V10 && model.tile4Codebooks) {
        const kTiles = model.tile4Codebooks.kTiles;
        const ucb = model.tile4Codebooks.upCbI8[b];
        const ucbPtr = alloc(ucb.byteLength, 16);
        u8.set(new Uint8Array(ucb.buffer, ucb.byteOffset, ucb.byteLength), ucbPtr);
        model.tile4Codebooks.upCbI8[b] = new Int8Array(buf, ucbPtr, ucb.length);
        i32[bd + 30] = ucbPtr;

        const dcb = model.tile4Codebooks.downCbI8[b];
        const dcbPtr = alloc(dcb.byteLength, 16);
        u8.set(new Uint8Array(dcb.buffer, dcb.byteOffset, dcb.byteLength), dcbPtr);
        model.tile4Codebooks.downCbI8[b] = new Int8Array(buf, dcbPtr, dcb.length);
        i32[bd + 31] = dcbPtr;

        const ucbScaled = buildTile4CbScaled(ucb, kTiles);
        const ucbScaledPtr = alloc(ucbScaled.byteLength, 16);
        u8.set(new Uint8Array(ucbScaled.buffer, ucbScaled.byteOffset, ucbScaled.byteLength), ucbScaledPtr);
        i32[bd + 36] = ucbScaledPtr;

        const dcbScaled = buildTile4CbScaled(dcb, kTiles);
        const dcbScaledPtr = alloc(dcbScaled.byteLength, 16);
        u8.set(new Uint8Array(dcbScaled.buffer, dcbScaled.byteOffset, dcbScaled.byteLength), dcbScaledPtr);
        i32[bd + 37] = dcbScaledPtr;
      }
      if (hasMoe2i2i) {
        const m2b = model.moe2i2i!.blocks[b];
        const r1p = placeI16(m2b.wR1Q12); m2b.wR1Q12 = r1p.view; i32[bd + 32] = r1p.ptr;
        const r2p = placeI16(m2b.wR2Q12); m2b.wR2Q12 = r2p.view; i32[bd + 33] = r2p.ptr;
        const b1Ptr = alloc(m2b.b1Q12.byteLength, 16);
        const b1View = new Int32Array(buf, b1Ptr, m2b.b1Q12.length);
        b1View.set(m2b.b1Q12);
        m2b.b1Q12 = b1View;
        i32[bd + 34] = b1Ptr;
        const b2Ptr = alloc(m2b.b2Q12.byteLength, 16);
        const b2View = new Int32Array(buf, b2Ptr, m2b.b2Q12.length);
        b2View.set(m2b.b2Q12);
        m2b.b2Q12 = b2View;
        i32[bd + 35] = b2Ptr;
      }
    }

    const [roP, roN, roS] = placeMat(model.roProj);
    const [voP, voN, voS] = placeMat(model.vocabRows);
    const vbP = placeI16(model.vocabBiasQ8);
    model.vocabBiasQ8 = vbP.view;
    let csrCP = 0, csrCN = 0, csrCS = 0, csrBiasPtr = 0, csrOffPtr = 0, csrTokPtr = 0;
    if (hasCsr && model.csrReadout) {
      [csrCP, csrCN, csrCS] = placeMat(model.csrReadout.centroids);
      const cbP = placeI16(model.csrReadout.cellBiasQ8);
      model.csrReadout.cellBiasQ8 = cbP.view;
      csrBiasPtr = cbP.ptr;
      const offP = placeU32(model.csrReadout.cellOffsets);
      model.csrReadout.cellOffsets = offP.view;
      csrOffPtr = offP.ptr;
      const tokP = placeU32(model.csrReadout.cellTokens);
      model.csrReadout.cellTokens = tokP.view;
      csrTokPtr = tokP.ptr;
    }
    let mtpProjTblPtr = 0;
    if (hasMtp && model.mtp) {
      mtpProjTblPtr = alloc(model.mtp.numHeads * 12, 16);
      for (let k = 0; k < model.mtp.numHeads; k++) {
        const [mp, mn, ms] = placeMat(model.mtp.proj[k]);
        const mOff = (mtpProjTblPtr + k * 12) >>> 2;
        i32[mOff + 0] = mp;
        i32[mOff + 1] = mn;
        i32[mOff + 2] = ms;
      }
    }

    let e8RootPtr = 0;
    let ham2ZPhiAPtr = 0;
    let ham2ZPhiBPtr = 0;
    let e8IPtr = 0;
    let e8QPtr = 0;
    let e8GPtr = 0;
    let e8GroupsPerMatrix = 0;
    if (isV10 && model.v10Experts) {
      if (isTile4V10) {
        // B4 perm table placed above
      } else if (isHam2V10) {
        const zt = getHopf2IZPhiTables();
        ham2ZPhiAPtr = alloc(241 * 4, 4096);
        u8.set(
          new Uint8Array(zt.zPhiAPadded241.buffer, zt.zPhiAPadded241.byteOffset, zt.zPhiAPadded241.byteLength),
          ham2ZPhiAPtr
        );
        ham2ZPhiBPtr = alloc(241 * 4, 16);
        u8.set(
          new Uint8Array(zt.zPhiBPadded241.buffer, zt.zPhiBPadded241.byteOffset, zt.zPhiBPadded241.byteLength),
          ham2ZPhiBPtr
        );
      } else {
        e8RootPtr = alloc(241 * 8, 4096);
        const roots = getE8DoubledRootTable241();
        u8.set(new Uint8Array(roots.buffer, roots.byteOffset, roots.byteLength), e8RootPtr);
      }

      e8IPtr = alloc(model.v10Experts.planeI.byteLength, 4096);
      u8.set(model.v10Experts.planeI, e8IPtr);
      (model.v10Experts as { planeI: Uint8Array }).planeI = new Uint8Array(
        buf,
        e8IPtr,
        model.v10Experts.planeI.byteLength
      );

      e8QPtr = alloc(model.v10Experts.planeQ.byteLength, 4096);
      u8.set(model.v10Experts.planeQ, e8QPtr);
      (model.v10Experts as { planeQ: Uint8Array }).planeQ = new Uint8Array(
        buf,
        e8QPtr,
        model.v10Experts.planeQ.byteLength
      );

      e8GPtr = alloc(model.v10Experts.planeG.byteLength, 4096);
      const gView = new Uint16Array(buf, e8GPtr, model.v10Experts.planeG.length);
      gView.set(model.v10Experts.planeG);
      (model.v10Experts as { planeG: Uint16Array }).planeG = gView;

      e8GroupsPerMatrix = model.v10Experts.groupsPerMatrix;
    }

    // Write Model Descriptor
    const md = this.modelDescPtr >>> 2;
    i32[md + 0] = h.version;
    i32[md + 1] = h.numBlocks;
    i32[md + 2] = d;
    i32[md + 3] = inter;
    i32[md + 4] = sInter;
    i32[md + 5] = ne;
    i32[md + 6] = nh;
    i32[md + 7] = h.vocabSize;
    i32[md + 8] = roDim;
    i32[md + 9] = shm;
    i32[md + 10] = 512; // resLim for v8 & v10
    i32[md + 11] = embPlaced.ptr;
    i32[md + 12] = blockDescsPtr;
    i32[md + 13] = roP;
    i32[md + 14] = roN;
    i32[md + 15] = roS;
    i32[md + 16] = voP;
    i32[md + 17] = voN;
    i32[md + 18] = voS;
    i32[md + 19] = vbP.ptr;
    i32[md + 20] = e8RootPtr;
    i32[md + 21] = e8IPtr;
    i32[md + 22] = e8QPtr;
    i32[md + 23] = e8GPtr;
    i32[md + 24] = e8GroupsPerMatrix;
    i32[md + 25] = dBytes;
    i32[md + 26] = sBytes;
    i32[md + 27] = interBytes;
    i32[md + 28] = roBytes;
    i32[md + 29] = headDecaysPtr;
    i32[md + 30] = this.memMode;
    i32[md + 31] = model.blocks[0]?.wAttnQ.rows ?? 0;
    if (model.stage3b && s3bInjPlaced) {
      i32[md + 32] = 1;
      i32[md + 33] = model.stage3b.nLow;
      i32[md + 34] = model.stage3b.nUp;
      i32[md + 35] = model.stage3b.stride;
      i32[md + 36] = s3bInjPlaced.ptr;
    } else {
      i32[md + 32] = 0;
      i32[md + 33] = 0;
      i32[md + 34] = 0;
      i32[md + 35] = 0;
      i32[md + 36] = 0;
    }
    if (hasS3p) {
      i32[md + 37] = 1;
      i32[md + 38] = model.s3Primary!.couplingKQ15 >>> 0;
      i32[md + 39] = s3pQuatsPtr;
      i32[md + 40] = s3pRelLutPtr;
    } else {
      i32[md + 37] = 0;
      i32[md + 38] = 0;
      i32[md + 39] = 0;
      i32[md + 40] = 0;
    }
    i32[md + 41] = expertWeightCode;
    i32[md + 42] = ham2ZPhiAPtr;
    i32[md + 43] = ham2ZPhiBPtr;
    i32[md + 44] = tile4B4PermPtr;
    i32[md + 45] = isTile4V10 && model.tile4Codebooks ? model.tile4Codebooks.kTiles : 0;
    i32[md + 46] = hasMoe2i2i ? 1 : 0;
    i32[md + 47] = hasMoe2i2i ? model.moe2i2i!.roDim : 0;
    i32[md + 48] = hasMoe2i2i ? model.moe2i2i!.cBaseQ15 : 0;
    i32[md + 49] = hasMoe2i2i ? model.moe2i2i!.cDeltaQ15 : 0;
    i32[md + 50] = hasMoe2i2i ? s3pQuatsPtr : 0;
    if (hasCsr && model.csrReadout) {
      i32[md + 51] = 1;
      i32[md + 52] = model.csrReadout.topKCells;
      i32[md + 53] = csrCP;
      i32[md + 54] = csrCN;
      i32[md + 55] = csrCS;
      i32[md + 56] = csrBiasPtr;
      i32[md + 57] = csrOffPtr;
      i32[md + 58] = csrTokPtr;
    } else {
      i32[md + 51] = 0;
      i32[md + 52] = 0;
      i32[md + 53] = 0;
      i32[md + 54] = 0;
      i32[md + 55] = 0;
      i32[md + 56] = 0;
      i32[md + 57] = 0;
      i32[md + 58] = 0;
    }
    if (hasMtp && model.mtp) {
      i32[md + 59] = 1;
      i32[md + 60] = model.mtp.numHeads;
      i32[md + 61] = mtpProjTblPtr;
    } else {
      i32[md + 59] = 0;
      i32[md + 60] = 0;
      i32[md + 61] = 0;
    }

    // Allocate Runtime State Arena & write State Descriptor
    const s3Ptr = alloc(h.numBlocks * 4 * 4, 16);
    const cl06Ptr = alloc(Math.max(16, h.numBlocks), 16);
    const chistPtr = alloc(h.numBlocks * 3 * d * 4, 16);
    const hmemPtr = alloc(h.numBlocks * d * shm * 4, 16);
    const carrierPtr = alloc(d * 4, 16);
    const normedPtr = alloc(d * 4, 16);
    const hiddenPtr = alloc(inter * 4, 16);
    const sHiddenPtr = alloc(Math.max(1, sInter) * 4, 16);
    const expOutPtr = alloc(d * 4, 16);
    const roVecPtr = alloc(roDim * 4, 16);
    const roNormedPtr = alloc(roDim * 4, 16);
    const actPosPtr = alloc(3 * dBytes, 16);
    const actNegPtr = alloc(3 * dBytes, 16);
    const hidPosPtr = alloc(3 * interBytes, 16);
    const shidPosPtr = alloc(3 * sBytes, 16);
    const roPosPtr = alloc(3 * roBytes, 16);
    const roNegPtr = alloc(3 * roBytes, 16);
    const shBasisPtr = alloc(25 * 2, 16);
    const qProjPtr = alloc(nh * shm * 4, 16);
    const kProjPtr = alloc(nh * shm * 4, 16);
    const vProjPtr = alloc(d * 4, 16);
    const actI16Ptr = alloc(d * 2, 16);
    const hidI16Ptr = alloc(inter * 2, 16);
    const scratchPtr = alloc((shm * 2 + ne) * 4, 16);
    const prevKHatPtr = alloc(h.numBlocks * nh * shm * 4, 16);
    const lastHeadBetaPtr = alloc(Math.max(16, nh * 4), 16);
    const lastHeadMemSqPtr = alloc(Math.max(16, nh * 8), 16);
    const dmArrPtr = alloc(Math.max(16, shm * 4), 16);
    this.penaltyBufPtr = alloc(h.vocabSize * 4, 16);
    const s3bTokPosPtr = alloc(16, 16);
    const s3bChunkAccumPtr = alloc(d * 8, 16);
    const s3bPrevUpPtr = alloc(d * 4, 16);
    const s3bScratchPtr = alloc(d * 4, 16);
    let s3pTokPosPtr = 0;
    let s3pChunkPrefixPtr = 0;
    let s3pQLocalPtr = 0;
    let s3pHistKIdxPtr = 0;
    let s3pHistKGainPtr = 0;
    let s3pHistVQ8Ptr = 0;
    let s3pQRotorPtr = 0;
    let s3pPhasorsPtr = 0;
    let s3pAU64Ptr = 0;
    let s3pWQ14Ptr = 0;
    if (hasS3p) {
      s3pTokPosPtr = alloc(Math.max(16, h.numBlocks * 4), 16);
      s3pChunkPrefixPtr = alloc(h.numBlocks * nh * 16, 16);
      s3pQLocalPtr = alloc(h.numBlocks * nh * 16, 16);
      s3pHistKIdxPtr = alloc(Math.max(16, h.numBlocks * 64 * nh), 16);
      s3pHistKGainPtr = alloc(h.numBlocks * 64 * nh * 4, 16);
      s3pHistVQ8Ptr = alloc(h.numBlocks * 64 * d * 2, 16);
      s3pQRotorPtr = alloc((nh + 1) * 16, 16);
      s3pPhasorsPtr = alloc(Math.max(16, nh * 8), 16);
      s3pAU64Ptr = alloc(64 * 8, 16);
      s3pWQ14Ptr = alloc(64 * 4, 16);
    }

    const sd = this.stateDescPtr >>> 2;
    i32[sd + 0] = s3Ptr;
    i32[sd + 1] = cl06Ptr;
    i32[sd + 2] = chistPtr;
    i32[sd + 3] = hmemPtr;
    i32[sd + 4] = carrierPtr;
    i32[sd + 5] = normedPtr;
    i32[sd + 6] = hiddenPtr;
    i32[sd + 7] = sHiddenPtr;
    i32[sd + 8] = expOutPtr;
    i32[sd + 9] = roVecPtr;
    i32[sd + 10] = roNormedPtr;
    i32[sd + 11] = actPosPtr;
    i32[sd + 12] = actNegPtr;
    i32[sd + 13] = hidPosPtr;
    i32[sd + 14] = shidPosPtr;
    i32[sd + 15] = roPosPtr;
    i32[sd + 16] = roNegPtr;
    i32[sd + 17] = shBasisPtr;
    i32[sd + 18] = qProjPtr;
    i32[sd + 19] = kProjPtr;
    i32[sd + 20] = vProjPtr;
    i32[sd + 21] = actI16Ptr;
    i32[sd + 22] = hidI16Ptr;
    i32[sd + 23] = scratchPtr;
    i32[sd + 24] = prevKHatPtr;
    i32[sd + 25] = lastHeadBetaPtr;
    i32[sd + 26] = lastHeadMemSqPtr;
    i32[sd + 27] = dmArrPtr;
    i32[sd + 28] = s3bTokPosPtr;
    i32[sd + 29] = s3bChunkAccumPtr;
    i32[sd + 30] = s3bPrevUpPtr;
    i32[sd + 31] = s3bScratchPtr;
    i32[sd + 32] = s3pTokPosPtr;
    i32[sd + 33] = s3pChunkPrefixPtr;
    i32[sd + 34] = s3pQLocalPtr;
    i32[sd + 35] = s3pHistKIdxPtr;
    i32[sd + 36] = s3pHistKGainPtr;
    i32[sd + 37] = s3pHistVQ8Ptr;
    i32[sd + 38] = s3pQRotorPtr;
    i32[sd + 39] = s3pPhasorsPtr;
    i32[sd + 40] = s3pAU64Ptr;
    i32[sd + 41] = s3pWQ14Ptr;
    if (isTile4V10 || hasMoe2i2i) {
      i32[sd + 42] = alloc(d * 4, 16);                 // moeActI32
      i32[sd + 43] = alloc(Math.max(16, roDim), 16);   // moeHI8
      i32[sd + 44] = alloc(inter * 8, 16);             // moeUBase
      i32[sd + 45] = alloc(inter * 8, 16);             // moeUDelta
      i32[sd + 46] = alloc(d * 8, 16);                 // moeRBase
      i32[sd + 47] = alloc(d * 8, 16);                 // moeRDelta
      i32[sd + 48] = alloc(inter * 4, 16);             // moeHqb
      i32[sd + 49] = alloc(inter * 4, 16);             // moeHqd
      i32[sd + 50] = alloc(120 * 8, 16);               // moeRaw0
      i32[sd + 51] = alloc(120 * 8, 16);               // moeRaw1
      i32[sd + 52] = alloc(120 * 8, 16);               // moeSel0
      i32[sd + 53] = alloc(120 * 8, 16);               // moeSel1
      i32[sd + 54] = alloc(512, 16);                   // moeScratch
    }
    if (hasCsr) {
      i32[sd + 55] = alloc(16 * 4, 16);                // csrTopC
      i32[sd + 56] = alloc(16 * 4, 16);                // csrTopS
    }
    if (hasMtp) {
      this.mtpDraftOutPtr = alloc(16, 16);
      i32[sd + 57] = this.mtpDraftOutPtr;
      this.mtpDraftOutView = new Int32Array(buf, this.mtpDraftOutPtr, 4);
    } else {
      this.mtpDraftOutPtr = 0;
      this.mtpDraftOutView = new Int32Array(0);
    }

    this.s3View = new Int32Array(buf, s3Ptr, h.numBlocks * 4);
    this.cl06View = new Uint8Array(buf, cl06Ptr, h.numBlocks);
    this.convHistView = new Int32Array(buf, chistPtr, h.numBlocks * 3 * d);
    this.hmemView = new Int32Array(buf, hmemPtr, h.numBlocks * d * shm);
    this.prevKHatView = new Int32Array(buf, prevKHatPtr, h.numBlocks * nh * shm);
    this.lastHeadBetaView = new Int32Array(buf, lastHeadBetaPtr, nh);
    this.lastHeadBetaView.fill(128);
    this.lastHeadMemSqView = new BigInt64Array(buf, lastHeadMemSqPtr, nh);
    this.carrierView = new Int32Array(buf, carrierPtr, d);
    this.normedView = new Int32Array(buf, normedPtr, d);
    this.penaltyView = new Int32Array(buf, this.penaltyBufPtr, h.vocabSize);
    this.s3bTokPosView = new Int32Array(buf, s3bTokPosPtr, 1);
    this.s3bChunkAccumView = new BigInt64Array(buf, s3bChunkAccumPtr, d);
    this.s3bPrevUpView = new Int32Array(buf, s3bPrevUpPtr, d);

    if (hasS3p) {
      this.s3pTokPosView = new Int32Array(buf, s3pTokPosPtr, h.numBlocks);
      this.s3pChunkPrefixView = new Int32Array(buf, s3pChunkPrefixPtr, h.numBlocks * nh * 4);
      this.s3pQLocalView = new Int32Array(buf, s3pQLocalPtr, h.numBlocks * nh * 4);
      this.s3pHistKIdxView = new Uint8Array(buf, s3pHistKIdxPtr, h.numBlocks * 64 * nh);
      this.s3pHistKGainView = new Int32Array(buf, s3pHistKGainPtr, h.numBlocks * 64 * nh);
      this.s3pHistVQ8View = new Int16Array(buf, s3pHistVQ8Ptr, h.numBlocks * 64 * d);
      for (let i = 0; i < h.numBlocks * nh; i++) {
        this.s3pChunkPrefixView[i * 4] = S3_PRIMARY_Q30_ONE;
        this.s3pQLocalView[i * 4] = S3_PRIMARY_Q30_ONE;
      }
    } else {
      this.s3pTokPosView = new Int32Array(0);
      this.s3pChunkPrefixView = new Int32Array(0);
      this.s3pQLocalView = new Int32Array(0);
      this.s3pHistKIdxView = new Uint8Array(0);
      this.s3pHistKGainView = new Int32Array(0);
      this.s3pHistVQ8View = new Int16Array(0);
    }

    for (let b = 0; b < h.numBlocks; b++) {
      this.s3View[b * 4] = Q30_ONE;
    }
  }

  private saveStateOut(state: WasmRuntimeStateLike): void {
    const nb = this.numBlocks;
    const chLen = 3 * this.dModel;
    const hmLen = this.dModel * this.shModes;
    const pkLen = this.numHeads * this.shModes;
    for (let b = 0; b < nb; b++) {
      state.s3States[b].set(this.s3View.subarray(b * 4, b * 4 + 4));
      state.convHist[b].set(this.convHistView.subarray(b * chLen, (b + 1) * chLen));
      state.harmonicMem[b].set(this.hmemView.subarray(b * hmLen, (b + 1) * hmLen));
      if (state.prevKHat?.[b]) {
        const pkBase = b * pkLen;
        for (let i = 0; i < pkLen; i++) {
          state.prevKHat[b][i] = BigInt(this.prevKHatView[pkBase + i]);
        }
      }
    }
    state.cl06Frames.set(this.cl06View);
    state.carrier.set(this.carrierView);
    state.normed.set(this.normedView);
    state.s3bTokPos = this.s3bTokPosView[0];
    if (state.s3bChunkAccum) state.s3bChunkAccum.set(this.s3bChunkAccumView);
    if (state.s3bPrevUp) state.s3bPrevUp.set(this.s3bPrevUpView);
    if (this.s3pActive && state.s3PrimaryStates) {
      const nh = this.numHeads;
      const d = this.dModel;
      const qLen = nh * 4;
      const kLen = 64 * nh;
      const vLen = 64 * d;
      for (let b = 0; b < nb; b++) {
        const st = state.s3PrimaryStates[b];
        if (!st) continue;
        st.tokPos = this.s3pTokPosView[b];
        st.chunkPrefix.set(this.s3pChunkPrefixView.subarray(b * qLen, (b + 1) * qLen));
        st.qLocal.set(this.s3pQLocalView.subarray(b * qLen, (b + 1) * qLen));
        st.histKIdx.set(this.s3pHistKIdxView.subarray(b * kLen, (b + 1) * kLen));
        st.histKGain.set(this.s3pHistKGainView.subarray(b * kLen, (b + 1) * kLen));
        st.histVQ8.set(this.s3pHistVQ8View.subarray(b * vLen, (b + 1) * vLen));
      }
    }
    this.syncTelemetryOut(state);
  }

  private loadStateIn(state: WasmRuntimeStateLike): void {
    const nb = this.numBlocks;
    const chLen = 3 * this.dModel;
    const hmLen = this.dModel * this.shModes;
    const pkLen = this.numHeads * this.shModes;
    for (let b = 0; b < nb; b++) {
      this.s3View.set(state.s3States[b], b * 4);
      this.convHistView.set(state.convHist[b], b * chLen);
      this.hmemView.set(state.harmonicMem[b], b * hmLen);
      if (state.prevKHat?.[b]) {
        const pkBase = b * pkLen;
        for (let i = 0; i < pkLen; i++) {
          this.prevKHatView[pkBase + i] = Number(state.prevKHat[b][i]);
        }
      }
    }
    this.cl06View.set(state.cl06Frames);
    this.carrierView.set(state.carrier);
    this.normedView.set(state.normed);
    this.s3bTokPosView[0] = state.s3bTokPos ?? 0;
    if (state.s3bChunkAccum) {
      this.s3bChunkAccumView.set(state.s3bChunkAccum);
    } else {
      this.s3bChunkAccumView.fill(0n);
    }
    if (state.s3bPrevUp) {
      this.s3bPrevUpView.set(state.s3bPrevUp);
    } else {
      this.s3bPrevUpView.fill(0);
    }
    if (this.s3pActive) {
      const nh = this.numHeads;
      const d = this.dModel;
      const qLen = nh * 4;
      const kLen = 64 * nh;
      const vLen = 64 * d;
      for (let b = 0; b < nb; b++) {
        const st = state.s3PrimaryStates?.[b];
        if (st) {
          this.s3pTokPosView[b] = st.tokPos;
          this.s3pChunkPrefixView.set(st.chunkPrefix, b * qLen);
          this.s3pQLocalView.set(st.qLocal, b * qLen);
          this.s3pHistKIdxView.set(st.histKIdx, b * kLen);
          this.s3pHistKGainView.set(st.histKGain, b * kLen);
          this.s3pHistVQ8View.set(st.histVQ8, b * vLen);
        } else {
          this.s3pTokPosView[b] = 0;
          this.s3pChunkPrefixView.fill(0, b * qLen, (b + 1) * qLen);
          this.s3pQLocalView.fill(0, b * qLen, (b + 1) * qLen);
          for (let h = 0; h < nh; h++) {
            this.s3pChunkPrefixView[b * qLen + h * 4] = S3_PRIMARY_Q30_ONE;
            this.s3pQLocalView[b * qLen + h * 4] = S3_PRIMARY_Q30_ONE;
          }
          this.s3pHistKIdxView.fill(0, b * kLen, (b + 1) * kLen);
          this.s3pHistKGainView.fill(0, b * kLen, (b + 1) * kLen);
          this.s3pHistVQ8View.fill(0, b * vLen, (b + 1) * vLen);
        }
      }
    }
  }

  /** Resets all `--s3-primary` rotor & W=64 ring-buffer state inside WASM linear memory. */
  resetS3Primary(): void {
    if (!this.s3pActive) return;
    this.s3pTokPosView.fill(0);
    this.s3pChunkPrefixView.fill(0);
    this.s3pQLocalView.fill(0);
    for (let i = 0; i < this.numBlocks * this.numHeads; i++) {
      this.s3pChunkPrefixView[i * 4] = S3_PRIMARY_Q30_ONE;
      this.s3pQLocalView[i * 4] = S3_PRIMARY_Q30_ONE;
    }
    this.s3pHistKIdxView.fill(0);
    this.s3pHistKGainView.fill(0);
    this.s3pHistVQ8View.fill(0);
  }

  private syncTelemetryOut(state: WasmRuntimeStateLike): void {
    state.cl06Frames.set(this.cl06View);
    if (this.memMode >= 6 && state.lastHeadBetaQ8 && state.lastHeadMemRms) {
      const memEntries = Math.max(1, this.dHead * this.shModes);
      for (let h = 0; h < this.numHeads; h++) {
        state.lastHeadBetaQ8[h] = this.lastHeadBetaView[h];
        state.lastHeadMemRms[h] = Math.min(
          1,
          Math.sqrt(Number(this.lastHeadMemSqView[h]) / memEntries) / 65536
        );
      }
    }
  }

  private ensureBound(state: WasmRuntimeStateLike): void {
    if (this.activeState === state) return;
    if (this.activeState !== null) {
      this.saveStateOut(this.activeState);
    }
    this.loadStateIn(state);
    this.activeState = state;
  }

  /** Copies WASM arena state (`harmonicMem`, `convHist`, `s3States`, `prevKHat`) back into `state` for inspection. */
  flushState(state: WasmRuntimeStateLike): void {
    if (this.activeState === state) {
      this.saveStateOut(state);
    }
  }

  /**
   * Executes one exact full-model token step inside WebAssembly SIMD128.
   * Zero JS BigInt, zero per-layer JS<->WASM boundary crossings.
   */
  forwardStep(state: WasmRuntimeStateLike, tokenId: number): number {
    this.ensureBound(state);
    const pred = this.exports.forward_step_full(
      this.modelDescPtr,
      this.stateDescPtr,
      tokenId | 0,
      0
    );
    state.carrier.set(this.carrierView);
    this.syncTelemetryOut(state);
    return pred;
  }

  /**
   * Executes one exact full-model token step with frequency repetition penalty
   * fused directly inside the WASM SIMD128 vocab argmax kernel.
   */
  forwardStepWithRepPenalty(
    state: WasmRuntimeStateLike,
    tokenId: number,
    recentTokens: readonly number[],
    penaltyQ8: number
  ): number {
    this.ensureBound(state);
    if (penaltyQ8 <= 0 || recentTokens.length === 0) {
      const pred = this.exports.forward_step_full(
        this.modelDescPtr,
        this.stateDescPtr,
        tokenId | 0,
        0
      );
      state.carrier.set(this.carrierView);
      this.syncTelemetryOut(state);
      return pred;
    }
    // Only touch the recentTokens indices (zero full-vocab clear needed!)
    const pv = this.penaltyView;
    const vLen = this.vocabSize;
    for (let i = 0; i < recentTokens.length; i++) {
      const t = recentTokens[i];
      if (t >= 0 && t < vLen) {
        pv[t] += penaltyQ8;
      }
    }
    const pred = this.exports.forward_step_full(
      this.modelDescPtr,
      this.stateDescPtr,
      tokenId | 0,
      this.penaltyBufPtr
    );
    // Cleanly reset touched slots back to 0 in O(recentTokens.length)
    for (let i = 0; i < recentTokens.length; i++) {
      const t = recentTokens[i];
      if (t >= 0 && t < vLen) {
        pv[t] = 0;
      }
    }
    state.carrier.set(this.carrierView);
    this.syncTelemetryOut(state);
    return pred;
  }

  /**
   * Projects pure-integer MTP draft tokens from the current post-backbone
   * `actPos`/`actNeg` state (zero floats, zero softmax, bit-exact with Rust).
   */
  draftMtpFromCurrentState(): number[] {
    if (!this.mtpActive) return [];
    const n = this.exports.mtp_draft_step_wasm(
      this.modelDescPtr,
      this.stateDescPtr,
      this.mtpDraftOutPtr
    );
    const out: number[] = [];
    for (let k = 0; k < n; k++) out.push(this.mtpDraftOutView[k]);
    return out;
  }

  /**
   * Runs one exact forward step and returns both the exact greedy prediction
   * and up to `numHeads` pure-integer MTP draft tokens.
   */
  forwardStepWithMtpDraft(
    state: WasmRuntimeStateLike,
    tokenId: number
  ): { predToken: number; draftTokens: number[] } {
    const predToken = this.forwardStep(state, tokenId);
    const draftTokens = this.draftMtpFromCurrentState();
    return { predToken, draftTokens };
  }

  /**
   * Bit-exact speculative decoding loop using `forwardStepWithMtpDraft`.
   * Guaranteed 100% token-for-token identical to sequential `forwardStep`.
   */
  speculativeGenerateExact(
    state: WasmRuntimeStateLike,
    initialToken: number,
    maxNewTokens: number
  ): { tokens: number[]; accepted: number; totalDrafted: number } {
    const tokens: number[] = [];
    let curTok = initialToken;
    let accepted = 0;
    let totalDrafted = 0;
    while (tokens.length < maxNewTokens) {
      const { predToken, draftTokens } = this.forwardStepWithMtpDraft(state, curTok);
      tokens.push(predToken);
      curTok = predToken;
      if (tokens.length >= maxNewTokens || draftTokens.length === 0) continue;
      for (let i = 0; i < draftTokens.length && tokens.length < maxNewTokens; i++) {
        totalDrafted++;
        const nextPred = this.forwardStep(state, curTok);
        tokens.push(nextPred);
        curTok = nextPred;
        if (nextPred === draftTokens[i]) {
          accepted++;
        } else {
          break;
        }
      }
    }
    return { tokens, accepted, totalDrafted };
  }

  /**
   * Returns a zero-extra-RAM E8 SIMD128 adapter backed by this engine's already-mounted
   * WASM linear memory arena (preserves `model.v10Experts.wasmEngine` compatibility).
   */
  createE8Adapter(): E8WasmSimdLike {
    const i32 = new Int32Array(this.memory.buffer);
    const md = this.modelDescPtr >>> 2;
    const sd = this.stateDescPtr >>> 2;
    if (i32[md + 41] === UORL_V10_WEIGHT_CODE_HOPF2I_HAM2) {
      throw new Error('createE8Adapter() cannot be used with HOPF2I_HAM2 (weight_code=3) models');
    }
    const rootPtr = i32[md + 20];
    const iBasePtr = i32[md + 21];
    const qBasePtr = i32[md + 22];
    const gBasePtr = i32[md + 23];
    const actI16Ptr = i32[sd + 21];
    const hidI16Ptr = i32[sd + 22];
    const hiddenPtr = i32[sd + 6];
    const expOutPtr = i32[sd + 8];
    const d = i32[md + 2];
    const inter = i32[md + 3];
    const actI16View = new Int16Array(this.memory.buffer, actI16Ptr, d);
    const hidI16View = new Int16Array(this.memory.buffer, hidI16Ptr, inter);
    const hiddenView = new Int32Array(this.memory.buffer, hiddenPtr, inter);
    const expOutView = new Int32Array(this.memory.buffer, expOutPtr, d);
    const exports = this.exports;

    return {
      matvecUp(matrixGroupOffset, rows, cols, actI16, outHidden) {
        actI16View.set(actI16.subarray(0, cols), 0);
        exports.e8_matvec_up_simd128(
          rootPtr,
          iBasePtr + matrixGroupOffset * 16,
          qBasePtr + matrixGroupOffset * 4,
          gBasePtr + matrixGroupOffset * 2,
          actI16Ptr,
          hiddenPtr,
          rows,
          cols >>> 6
        );
        outHidden.set(hiddenView.subarray(0, rows), 0);
      },
      matvecDownAccum(matrixGroupOffset, rows, cols, hidI16, wQ15, outExpert) {
        hidI16View.set(hidI16.subarray(0, cols), 0);
        expOutView.set(outExpert.subarray(0, rows), 0);
        exports.e8_matvec_down_accum_simd128(
          rootPtr,
          iBasePtr + matrixGroupOffset * 16,
          qBasePtr + matrixGroupOffset * 4,
          gBasePtr + matrixGroupOffset * 2,
          hidI16Ptr,
          expOutPtr,
          rows,
          cols >>> 6,
          wQ15 | 0
        );
        outExpert.set(expOutView.subarray(0, rows), 0);
      },
    };
  }
}

/**
 * Standalone WASM harness exposing `s3_primary_step_wasm` directly for unit/parity tests
 * against `uor_r4_core::s3_harmonics::s3_primary_step_exact` traces.
 */
export class WasmS3PrimaryStandaloneRunner {
  readonly memory: WebAssembly.Memory;
  readonly exports: FullUorlWasmExports;
  readonly modelDescPtr: number;
  readonly blkDescPtr: number;
  readonly stateDescPtr: number;
  readonly numHeads: number;
  readonly dHead: number;
  readonly dModel: number;
  readonly qkDim: number;
  readonly normedView: Int32Array;
  readonly qProjView: Int32Array;
  readonly vProjView: Int32Array;
  readonly carrierView: Int32Array;
  readonly tokPosView: Int32Array;
  readonly chunkPrefixView: Int32Array;
  readonly qLocalView: Int32Array;
  readonly histKIdxView: Uint8Array;
  readonly histKGainView: Int32Array;
  readonly histVQ8View: Int16Array;

  constructor(cfg: WasmS3PrimaryConfigLike, blockIdx: number, numHeads: number, dHead: number) {
    this.numHeads = numHeads;
    this.dHead = dHead;
    this.dModel = numHeads * dHead;
    this.qkDim = Math.max(8 + 8 * numHeads, numHeads * 16);
    const tbl = getS3PrimaryTables();
    const blk = cfg.blocks[blockIdx];

    let cursor = 64;
    const alloc = (bytes: number): number => {
      const rem = cursor % 16;
      if (rem !== 0) cursor += 16 - rem;
      const ptr = cursor;
      cursor += bytes;
      return ptr;
    };

    this.modelDescPtr = alloc(176);
    this.blkDescPtr = alloc(128);
    this.stateDescPtr = alloc(176);
    const quatsPtr = alloc(tbl.quatsQ15.byteLength);
    const relLutPtr = alloc(tbl.relClassLut.byteLength);
    const wRotorPtr = alloc(blk.wRotorQ15.byteLength);
    const omegaHeadPtr = alloc(blk.omegaHeadQ15.byteLength);
    const classTblPtr = alloc(blk.classTableQ10.byteLength);
    const gateS3Ptr = alloc(blk.gateS3Q10.byteLength);
    const normedPtr = alloc(this.dModel * 4);
    const carrierPtr = alloc(this.dModel * 4);
    const qProjPtr = alloc(this.qkDim * 4);
    const vProjPtr = alloc(this.dModel * 4);
    const tokPosPtr = alloc(16);
    const chunkPrefixPtr = alloc(numHeads * 16);
    const qLocalPtr = alloc(numHeads * 16);
    const histKIdxPtr = alloc(Math.max(16, 64 * numHeads));
    const histKGainPtr = alloc(64 * numHeads * 4);
    const histVQ8Ptr = alloc(64 * this.dModel * 2);
    const qRotorPtr = alloc((numHeads + 1) * 16);
    const phasorsPtr = alloc(Math.max(16, numHeads * 8));
    const aU64Ptr = alloc(64 * 8);
    const wQ14Ptr = alloc(64 * 4);

    const pages = Math.max(1, Math.ceil(align4096(cursor) / 65536));
    this.memory = new WebAssembly.Memory({ initial: pages });
    const inst = new WebAssembly.Instance(getCompiledFullWasmModule(), {
      env: { memory: this.memory },
    });
    this.exports = inst.exports as unknown as FullUorlWasmExports;

    const buf = this.memory.buffer;
    const i32 = new Int32Array(buf);
    const u8 = new Uint8Array(buf);

    new Int32Array(buf, quatsPtr, tbl.quatsQ15.length).set(tbl.quatsQ15);
    u8.set(tbl.relClassLut, relLutPtr);
    new Int16Array(buf, wRotorPtr, blk.wRotorQ15.length).set(blk.wRotorQ15);
    new Int16Array(buf, omegaHeadPtr, blk.omegaHeadQ15.length).set(blk.omegaHeadQ15);
    new Int16Array(buf, classTblPtr, blk.classTableQ10.length).set(blk.classTableQ10);
    new Int16Array(buf, gateS3Ptr, blk.gateS3Q10.length).set(blk.gateS3Q10);

    const md = this.modelDescPtr >>> 2;
    i32[md + 2] = this.dModel;
    i32[md + 6] = numHeads;
    i32[md + 37] = 1;
    i32[md + 38] = cfg.couplingKQ15 >>> 0;
    i32[md + 39] = quatsPtr;
    i32[md + 40] = relLutPtr;

    const bd = this.blkDescPtr >>> 2;
    i32[bd + 26] = wRotorPtr;
    i32[bd + 27] = omegaHeadPtr;
    i32[bd + 28] = classTblPtr;
    i32[bd + 29] = gateS3Ptr;

    const sd = this.stateDescPtr >>> 2;
    i32[sd + 4] = carrierPtr;
    i32[sd + 5] = normedPtr;
    i32[sd + 18] = qProjPtr;
    i32[sd + 20] = vProjPtr;
    i32[sd + 32] = tokPosPtr;
    i32[sd + 33] = chunkPrefixPtr;
    i32[sd + 34] = qLocalPtr;
    i32[sd + 35] = histKIdxPtr;
    i32[sd + 36] = histKGainPtr;
    i32[sd + 37] = histVQ8Ptr;
    i32[sd + 38] = qRotorPtr;
    i32[sd + 39] = phasorsPtr;
    i32[sd + 40] = aU64Ptr;
    i32[sd + 41] = wQ14Ptr;

    this.normedView = new Int32Array(buf, normedPtr, this.dModel);
    this.qProjView = new Int32Array(buf, qProjPtr, this.qkDim);
    this.vProjView = new Int32Array(buf, vProjPtr, this.dModel);
    this.carrierView = new Int32Array(buf, carrierPtr, this.dModel);
    this.tokPosView = new Int32Array(buf, tokPosPtr, 1);
    this.chunkPrefixView = new Int32Array(buf, chunkPrefixPtr, numHeads * 4);
    this.qLocalView = new Int32Array(buf, qLocalPtr, numHeads * 4);
    this.histKIdxView = new Uint8Array(buf, histKIdxPtr, 64 * numHeads);
    this.histKGainView = new Int32Array(buf, histKGainPtr, 64 * numHeads);
    this.histVQ8View = new Int16Array(buf, histVQ8Ptr, 64 * this.dModel);
    this.reset();
  }

  reset(): void {
    this.tokPosView.fill(0);
    this.chunkPrefixView.fill(0);
    this.qLocalView.fill(0);
    for (let h = 0; h < this.numHeads; h++) {
      this.chunkPrefixView[h * 4] = S3_PRIMARY_Q30_ONE;
      this.qLocalView[h * 4] = S3_PRIMARY_Q30_ONE;
    }
    this.histKIdxView.fill(0);
    this.histKGainView.fill(0);
    this.histVQ8View.fill(0);
  }

  step(savedNormed: Int32Array, qProj: Int32Array, vProj: Int32Array, carriers: Int32Array): void {
    this.normedView.set(savedNormed.subarray(0, this.dModel));
    this.qProjView.set(qProj.subarray(0, this.qkDim));
    this.vProjView.set(vProj.subarray(0, this.dModel));
    this.carrierView.set(carriers.subarray(0, this.dModel));
    this.exports.s3_primary_step_wasm(this.modelDescPtr, this.blkDescPtr, this.stateDescPtr, 0);
    carriers.set(this.carrierView);
  }
}
