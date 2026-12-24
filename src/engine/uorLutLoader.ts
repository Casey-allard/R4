/**
 * Pure-Integer UORL v2/v3/v4 `.uor-lut` Binary Loader & Bit-Exact Browser CPU Evaluator (Zero WebGPU).
 *
 * Parses trained `.uor-lut` weights exported by `uor-r4-cuda-train --gate1` (RTX 4090)
 * and runs the exact integer forward graph directly on CPU:
 * - UORL v4 (Gate 1 v5): 4-tap causal integer shift-conv + Hopf S^3 -> S^2 x S^1 + L=4 Spherical Harmonics
 *   + 3-plane signed-magnitude INT4 bit-sliced activations ({-7..+7}) x 2-bit ternary weights ({-1,0,+1})
 *   + Always-On Shared Expert + H4 120-Icosian Top-2 Experts + Exact Full-4096 Readout (zero cell-miss).
 * - UORL v2/v3: Backwards-compatible legacy loader for earlier `.uor-lut` artifacts.
 */

import {
  type S3PrimaryBlockState,
  STAGE3B_CL06_BYTES,
  UORL_V10_FLAG_CSR_READOUT,
  UORL_V10_FLAG_DIRECT_READOUT,
  UORL_V10_FLAG_ENGRAM,
  UORL_V10_FLAG_MOE_2I2I,
  UORL_V10_FLAG_MTP,
  UORL_V10_FLAG_S3_PRIMARY,
  UORL_V10_FLAG_STAGE3A,
  UORL_V10_FLAG_STAGE3B,
  UORL_V10_FLAG_STAGE3B_CL06,
  UORL_V10_FLAG_WIGNER_D,
  UORL_V10_PARITY_SEED,
  UORL_V10_VERSION,
  UORL_V10_WEIGHT_CODE_E8,
  UORL_V10_WEIGHT_CODE_HOPF2I_HAM2,
  UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4,
  type UorlCsrReadoutConfig,
  type UorlEngramConfig,
  type UorlMoE2I2IConfig,
  type UorlMtpConfig,
  type UorlS3PrimaryConfig,
  type UorlStage3BCl06Config,
  type UorlStage3BConfig,
  type UorlTile4CodebooksConfig,
  type UorlV10ExpertSection,
  type UorlV10ExtHeader,
  type UorlV10Manifest,
  type UorlWignerDConfig,
  WasmSimd128E8Engine,
  applyCl06VecFwdI32,
  applyCl06VecInvI32,
  assembleUorlV10Bytes,
  contractBlockGroupTablesQ10,
  createS3PrimaryBlockState,
  csrArgmaxVocabRowsInt4Ref,
  csrTrailerBytes,
  engramSiteStepScalar,
  engramTrailerBytes,
  parseEngramTrailer,
  writeEngramTrailer,
  e8MatvecDownAccumScalarI64,
  e8MatvecUpScalarI64,
  getS3PrimaryTables,
  getV10MatrixGroupOffset,
  getWignerDTables,
  ham2MatvecDownAccumScalarI64,
  ham2MatvecUpScalarI64,
  moe2i2iStepRef,
  moe2i2iTrailerBytes,
  mtpDraftTokensRef,
  mtpTrailerBytes,
  parseCsrReadoutTrailer,
  parseMoE2I2ITrailer,
  parseMtpTrailer,
  parseS3PrimaryTrailer,
  parseStage3BCl06Trailer,
  parseTile4CodebooksTrailer,
  parseUorlV10Sections,
  parseWignerDTrailer,
  readRecordedMemMode,
  resetS3PrimaryBlockState,
  s3PrimaryStepExact,
  s3PrimaryTrailerBytes,
  selectCl06FrameExact,
  speculativeVerifyStepRef,
  tile4CodebooksTrailerBytes,
  tile4MatvecDownAccumScalarI64,
  tile4MatvecUpScalarI64,
  validateStage3BCl06Config,
  validateWignerDConfig,
  wignerDTrailerBytes,
  writeCsrReadoutTrailer,
  writeMtpTrailer,
  validateCanonicalTile4Planes,
  writeMoE2I2ITrailer,
  writeS3PrimaryTrailer,
  writeStage3BCl06Trailer,
  writeTile4CodebooksTrailer,
  writeWignerDTrailer,
} from './uorlV10E8.ts';
import { WasmSimd128FullUorlEngine } from './uorlWasmSimd128Full.ts';

export const UORL_V2_VERSION = 2;
export const UORL_V3_VERSION = 3;
export const UORL_V4_VERSION = 4;
export const UORL_V5_VERSION = 5;
export const UORL_V6_VERSION = 6;
export const UORL_V7_VERSION = 7;
export const UORL_V8_VERSION = 8;
export { UORL_V10_VERSION };
export const UORL_HEADER_BYTES_V2 = 64;
export const SH_MODES = 8;
export const SH_MODES_V4 = 4;
export const ASSOC_MODES_V6 = 8;
export const ASSOC_MODES_V11B = 16;
export const CONV_TAPS_V4 = 4;
export const ACT_PLANES_V4 = 3;
export const SH_L4_COUNT = 25;
export const E8_CELLS = 256;
export const Q30_ONE = 1 << 30;
export const Q15_ONE = 1 << 15;
export const HMEM_Q18_MAX = 4_194_304n;

const HEAD_DECAY_Q8_V2 = [192n, 224n, 240n, 248n, 252n, 254n, 255n, 255n];
const HEAD_DECAY_Q8_V4 = [128n, 160n, 192n, 208n, 224n, 236n, 244n, 250n];
const HEAD_DECAY_Q8_V6 = [128n, 176n, 208n, 224n, 236n, 244n, 250n, 254n];
export const HEAD_DECAY_Q10_V11D = [512n, 704n, 832n, 928n, 976n, 1008n, 1020n, 1023n] as const;
const MASK_U64 = (1n << 64n) - 1n;

/** V11-A..C decay of one Q18 hmem element by `decayQ8/256` (round half away from zero). */
export function decayQ18(x: bigint, decayQ8: bigint): bigint {
  return (x * decayQ8 + (x >= 0n ? 128n : -128n)) / 256n;
}

/** V11-D/E decay of one Q18 hmem element by `decayQ10/1024` (round half away from zero). */
export function decayQ18Q10(x: bigint, decayQ10: bigint): bigint {
  return (x * decayQ10 + (x >= 0n ? 512n : -512n)) / 1024n;
}

/** V11-C/D Charter-legal L1 rational write gate `0.5 * (1 + z/(64 + |z|))` in Q8. */
export function betaGateQ8L1(z: number): bigint {
  const zi = BigInt(Math.trunc(z));
  const num = zi * 128n;
  const az = zi < 0n ? -zi : zi;
  const den = 64n + az;
  const half = den / 2n;
  const delta = (num + (num >= 0n ? half : -half)) / den;
  return clampBig(128n + delta, 0n, 256n);
}

/** V11-E Charter-legal L3 cubic rational write gate `0.5 * 128^3/(128+|z|)^3` mirror in Q8. */
export function betaGateQ8L3(z: number): bigint {
  const zi = Math.trunc(z);
  if (zi === 0) return 128n;
  const az = BigInt(Math.min(Math.abs(zi), 65_535));
  const d = 128n + az;
  const d3 = d * d * d;
  const t = (268_435_456n + d3 / 2n) / d3; // 268_435_456 = 128^4
  return zi < 0 ? t : 256n - t;
}

/** V11-F (`mem_mode` 10) gate input: the projected z plus the head's learned Q8 bias, clamped to +-4096. */
export function gateZEff(z: number, biasQ8: number): number {
  return Math.max(-4096, Math.min(4096, z + biasQ8));
}

/** Integer L2 per-head QK-Norm matching Rust `qk_norm_head_q8_into`. */
export function qkNormHeadQ8Into(
  raw: Int32Array,
  offset: number,
  len: number,
  out: BigInt64Array
): void {
  let s2 = 0n;
  for (let m = 0; m < len; m++) {
    const v = BigInt(raw[offset + m]);
    s2 += v * v;
  }
  const r = isqrtBigInt(s2);
  for (let m = 0; m < len; m++) {
    out[m] = r > 0n ? (BigInt(raw[offset + m]) * 256n) / r : 0n;
  }
}

export interface UorlV2Header {
  version: number;
  numBlocks: number;
  dModel: number;
  expertInter: number;
  sharedInter: number;
  numExperts: number;
  topK: number;
  numHeads: number;
  vocabSize: number;
  csrTopCells: number;
  roDim: number;
  shModes: number;
  trainSteps: number;
  valBpb: number;
  valBpbX1000: number;
  parityChecksum: bigint;
  parityChecksumHex: string;
}

export interface TernaryBitPlaneMatrixU32 {
  rows: number;
  cols: number;
  wordsPerRow: number; // number of 64-bit words per row
  /** Interleaved [lo0, hi0, lo1, hi1, ...] for fast 32-bit SWAR popcnt */
  posU32: Uint32Array;
  negU32: Uint32Array;
  rowScaleQ15: Int16Array;
}

export interface LearnedBlockV2 {
  wConv: Int16Array;
  wRotor: Int16Array;
  wShK: Int16Array;
  wShQ: Int16Array;
  wShOut: Int16Array;
  routerBias: Int16Array;
  wAttnQ: TernaryBitPlaneMatrixU32;
  wAttnK: TernaryBitPlaneMatrixU32;
  wAttnV?: TernaryBitPlaneMatrixU32;
  wGate?: TernaryBitPlaneMatrixU32;
  sharedUp: TernaryBitPlaneMatrixU32;
  sharedDown: TernaryBitPlaneMatrixU32;
  expertsUp: TernaryBitPlaneMatrixU32[];
  expertsDown: TernaryBitPlaneMatrixU32[];
}

export interface UorlStage3AConfig {
  readonly splitBlock: number;
  readonly bS3aQ8: number;
  wS3aQ8: Int16Array;
}

export interface UorlV2Model {
  header: UorlV2Header;
  memMode?: number;
  fileBytes: number;
  embedQ8: Int16Array;
  blocks: LearnedBlockV2[];
  cellCentroids: TernaryBitPlaneMatrixU32;
  roProj: TernaryBitPlaneMatrixU32;
  vocabRows: TernaryBitPlaneMatrixU32;
  cellBiasQ8: Int16Array;
  vocabBiasQ8: Int16Array;
  v10Ext?: UorlV10ExtHeader;
  v10Manifest?: UorlV10Manifest;
  v10ManifestJson?: string;
  v10EmbeddedTokenizerJson?: string | null;
  v10Experts?: UorlV10ExpertSection;
  stage3a?: UorlStage3AConfig;
  stage3b?: UorlStage3BConfig;
  stage3bCl06?: UorlStage3BCl06Config;
  s3Primary?: UorlS3PrimaryConfig;
  wignerD?: UorlWignerDConfig;
  tile4Codebooks?: UorlTile4CodebooksConfig;
  moe2i2i?: UorlMoE2I2IConfig;
  csrReadout?: UorlCsrReadoutConfig;
  mtp?: UorlMtpConfig;
  directReadout?: boolean;
  engram?: UorlEngramConfig;
  fullWasmEngine?: WasmSimd128FullUorlEngine;
}

export interface UorlV2VerificationReport {
  fileName: string;
  fileMb: number;
  tierLabel: string;
  header: UorlV2Header;
  computedParityHex: string;
  parityMatchesGpuHeader: boolean;
  browserCpuTokensPerSec: number;
  latencyUsPerToken: number;
  sampleTokenIds: number[];
}

function emptyBitPlaneMatrix(rows: number, cols: number): TernaryBitPlaneMatrixU32 {
  return {
    rows,
    cols,
    wordsPerRow: Math.ceil(cols / 64),
    posU32: new Uint32Array(0),
    negU32: new Uint32Array(0),
    rowScaleQ15: new Int16Array(0),
  };
}

function popcnt32(x: number): number {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

function isqrtBigInt(n: bigint): bigint {
  if (n < 2n) return n;
  let bitLen = 0n;
  let tmp = n;
  while (tmp > 0n) {
    tmp >>= 1n;
    bitLen += 1n;
  }
  let x = 1n << ((bitLen + 1n) >> 1n);
  while (true) {
    const next = (x + n / x) >> 1n;
    if (next >= x) return x;
    x = next;
  }
}

function clampI32(v: bigint, lo: number, hi: number): number {
  const blo = BigInt(lo);
  const bhi = BigInt(hi);
  if (v < blo) return lo;
  if (v > bhi) return hi;
  return Number(v);
}

function clampBig(v: bigint, lo: bigint, hi: bigint): bigint {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

export function parseUorlV2Header(buffer: ArrayBuffer | Uint8Array): UorlV2Header {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.byteLength < UORL_HEADER_BYTES_V2) {
    throw new Error(`UORL buffer too small (${bytes.byteLength} bytes < 64)`);
  }
  if (bytes[0] !== 0x55 || bytes[1] !== 0x4f || bytes[2] !== 0x52 || bytes[3] !== 0x4c) {
    throw new Error('Invalid UORL magic bytes (expected "UORL")');
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint32(4, true);
  if (
    version !== UORL_V2_VERSION &&
    version !== UORL_V3_VERSION &&
    version !== UORL_V4_VERSION &&
    version !== UORL_V5_VERSION &&
    version !== UORL_V6_VERSION &&
    version !== UORL_V7_VERSION &&
    version !== UORL_V8_VERSION &&
    version !== UORL_V10_VERSION
  ) {
    throw new Error(
      `Unsupported UORL version ${version} (expected v${UORL_V2_VERSION}–v${UORL_V8_VERSION} or v${UORL_V10_VERSION}; use parseUorlV9Model for v9)`
    );
  }
  const valBpbX1000 = dv.getUint32(44, true);
  const lo = BigInt(dv.getUint32(48, true));
  const hi = BigInt(dv.getUint32(52, true));
  const parityChecksum = lo | (hi << 32n);
  const slot36 = dv.getUint32(36, true);
  const sharedInter = version >= UORL_V3_VERSION ? dv.getUint32(56, true) : 0;
  const roDim = version >= UORL_V4_VERSION ? slot36 : 0;
  const csrTopCells = version >= UORL_V4_VERSION ? 0 : slot36;
  const shModes =
    version >= UORL_V6_VERSION
      ? dv.getUint32(60, true) || ASSOC_MODES_V6
      : version >= UORL_V4_VERSION
        ? dv.getUint32(60, true) || SH_MODES_V4
        : SH_MODES;

  return {
    version,
    numBlocks: dv.getUint32(8, true),
    dModel: dv.getUint32(12, true),
    expertInter: dv.getUint32(16, true),
    sharedInter,
    numExperts: dv.getUint32(20, true),
    topK: dv.getUint32(24, true),
    numHeads: dv.getUint32(28, true),
    vocabSize: dv.getUint32(32, true),
    csrTopCells,
    roDim,
    shModes,
    trainSteps: dv.getUint32(40, true),
    valBpbX1000,
    valBpb: valBpbX1000 / 1000,
    parityChecksum,
    parityChecksumHex: `0x${parityChecksum.toString(16).padStart(16, '0')}`,
  };
}

function readI16Array(dv: DataView, cursor: { pos: number }, len: number): Int16Array {
  const need = len * 2;
  if (cursor.pos + need > dv.byteLength) {
    throw new Error(`Unexpected EOF reading Int16 tensor at offset ${cursor.pos}`);
  }
  const out = new Int16Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = dv.getInt16(cursor.pos + i * 2, true);
  }
  cursor.pos += need;
  return out;
}

function readBitPlaneMatrix(
  dv: DataView,
  cursor: { pos: number },
  rows: number,
  cols: number
): TernaryBitPlaneMatrixU32 {
  const wordsPerRow = Math.ceil(cols / 64);
  const totalWords64 = rows * wordsPerRow;
  const u32Count = totalWords64 * 2;
  const u64Bytes = totalWords64 * 8;
  if (cursor.pos + u64Bytes * 2 + rows * 2 > dv.byteLength) {
    throw new Error(`Unexpected EOF reading 2-bit bit-plane matrix at offset ${cursor.pos}`);
  }
  const posU32 = new Uint32Array(u32Count);
  for (let i = 0; i < u32Count; i++) {
    posU32[i] = dv.getUint32(cursor.pos + i * 4, true);
  }
  cursor.pos += u64Bytes;

  const negU32 = new Uint32Array(u32Count);
  for (let i = 0; i < u32Count; i++) {
    negU32[i] = dv.getUint32(cursor.pos + i * 4, true);
  }
  cursor.pos += u64Bytes;

  const rowScaleQ15 = readI16Array(dv, cursor, rows);
  return { rows, cols, wordsPerRow, posU32, negU32, rowScaleQ15 };
}

/** Only for v10 files from before flags bit 7: newer files record their `mem_mode`. */
function inferMemModeFromManifestRun(runName: string | undefined): number | undefined {
  if (!runName) return undefined;
  const lower = runName.toLowerCase();
  if (lower.includes('v11f')) return 10;
  if (lower.includes('v11e')) return 9;
  if (lower.includes('v11d')) return 8;
  if (lower.includes('v11c')) return 7;
  if (lower.includes('v11b')) return 6;
  if (lower.includes('v11a')) return 5;
  if (lower.includes('d2_kshift_tied') || /\bs2\b/.test(lower)) return 4;
  if (lower.includes('d2_kshift') || /\bs1\b/.test(lower)) return 3;
  return undefined;
}

export function parseUorlV2Model(
  buffer: ArrayBuffer | Uint8Array,
  opts?: { mountWasmSimd?: boolean; memMode?: number }
): UorlV2Model {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const header = parseUorlV2Header(bytes);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  const isV10 = header.version === UORL_V10_VERSION;
  const recordedMode = isV10 && bytes.byteLength >= 128 ? readRecordedMemMode(dv) : undefined;
  if (
    recordedMode !== undefined &&
    opts?.memMode !== undefined &&
    opts.memMode !== recordedMode
  ) {
    throw new Error(
      `UORL v10 file records mem_mode ${recordedMode}, but ${opts.memMode} was requested`
    );
  }
  const wantWasm = opts?.mountWasmSimd ?? true;
  const prelimMode = recordedMode ?? opts?.memMode ?? 0;
  const prelimFullWasm =
    wantWasm &&
    (header.version === UORL_V8_VERSION ||
      (header.version === UORL_V10_VERSION &&
        ((prelimMode === 0 && header.shModes !== ASSOC_MODES_V11B) ||
          (prelimMode >= 6 && prelimMode <= 10 && header.shModes === ASSOC_MODES_V11B))));
  const v10 = isV10 ? parseUorlV10Sections(bytes, header, wantWasm && !prelimFullWasm) : null;
  const manifestMemMode = inferMemModeFromManifestRun(v10?.manifest?.run);

  const {
    version,
    numBlocks,
    dModel,
    expertInter,
    sharedInter,
    numExperts,
    numHeads,
    vocabSize,
    roDim,
    shModes,
  } = header;
  const isV4 = version >= UORL_V4_VERSION;
  const qkRows = numHeads * shModes;

  const readBodyWithQRows = (wAttnQRows: number) => {
    const cursor = { pos: v10 ? v10.ext.bodyOffset : UORL_HEADER_BYTES_V2 };
    const embedQ8 = readI16Array(dv, cursor, vocabSize * dModel);

    const blocks: LearnedBlockV2[] = [];
    for (let b = 0; b < numBlocks; b++) {
      const wConv = isV4 ? readI16Array(dv, cursor, CONV_TAPS_V4 * dModel) : new Int16Array(0);
      const wRotor = readI16Array(dv, cursor, 4 * dModel);
      const wShK = readI16Array(dv, cursor, numHeads * shModes * SH_L4_COUNT);
      const wShQ = readI16Array(dv, cursor, numHeads * shModes * SH_L4_COUNT);
      const wShOut = readI16Array(dv, cursor, dModel);
      const routerBias = readI16Array(dv, cursor, numExperts);
      const wAttnQ =
        version >= UORL_V6_VERSION
          ? wAttnQRows > 0
            ? readBitPlaneMatrix(dv, cursor, wAttnQRows, dModel)
            : emptyBitPlaneMatrix(0, dModel)
          : emptyBitPlaneMatrix(0, dModel);
      const wAttnK =
        version >= UORL_V6_VERSION
          ? readBitPlaneMatrix(dv, cursor, qkRows, dModel)
          : emptyBitPlaneMatrix(0, dModel);
      const wAttnV =
        version >= UORL_V8_VERSION
          ? readBitPlaneMatrix(dv, cursor, dModel, dModel)
          : undefined;
      const wGate =
        version >= UORL_V8_VERSION
          ? readBitPlaneMatrix(dv, cursor, numExperts, dModel)
          : undefined;
      const sharedUp =
        version >= UORL_V3_VERSION && sharedInter > 0
          ? readBitPlaneMatrix(dv, cursor, sharedInter, dModel)
          : emptyBitPlaneMatrix(0, dModel);
      const sharedDown =
        version >= UORL_V3_VERSION && sharedInter > 0
          ? readBitPlaneMatrix(dv, cursor, dModel, sharedInter)
          : emptyBitPlaneMatrix(dModel, 0);
      const expertsUp: TernaryBitPlaneMatrixU32[] = [];
      const expertsDown: TernaryBitPlaneMatrixU32[] = [];
      if (!isV10) {
        for (let e = 0; e < numExperts; e++) {
          expertsUp.push(readBitPlaneMatrix(dv, cursor, expertInter, dModel));
          expertsDown.push(readBitPlaneMatrix(dv, cursor, dModel, expertInter));
        }
      }
      blocks.push({
        wConv,
        wRotor,
        wShK,
        wShQ,
        wShOut,
        routerBias,
        wAttnQ,
        wAttnK,
        wAttnV,
        wGate,
        sharedUp,
        sharedDown,
        expertsUp,
        expertsDown,
      });
    }

    let cellCentroids: TernaryBitPlaneMatrixU32;
    let roProj: TernaryBitPlaneMatrixU32;
    let vocabRows: TernaryBitPlaneMatrixU32;
    let cellBiasQ8: Int16Array;
    let vocabBiasQ8: Int16Array;

    if (isV4) {
      cellCentroids = emptyBitPlaneMatrix(0, dModel);
      roProj = hasDirectReadout
        ? emptyBitPlaneMatrix(0, dModel)
        : readBitPlaneMatrix(dv, cursor, roDim, dModel);
      vocabRows = readBitPlaneMatrix(dv, cursor, vocabSize, roDim);
      cellBiasQ8 = new Int16Array(0);
      vocabBiasQ8 = readI16Array(dv, cursor, vocabSize);
    } else {
      cellCentroids = readBitPlaneMatrix(dv, cursor, E8_CELLS, dModel);
      roProj = emptyBitPlaneMatrix(0, dModel);
      vocabRows = readBitPlaneMatrix(dv, cursor, vocabSize, dModel);
      cellBiasQ8 =
        version >= UORL_V3_VERSION ? readI16Array(dv, cursor, E8_CELLS) : new Int16Array(E8_CELLS);
      vocabBiasQ8 =
        version >= UORL_V3_VERSION ? readI16Array(dv, cursor, vocabSize) : new Int16Array(vocabSize);
    }

    const bodyReadBytes = v10 ? cursor.pos - v10.ext.bodyOffset : cursor.pos;
    return {
      embedQ8,
      blocks,
      cellCentroids,
      roProj,
      vocabRows,
      cellBiasQ8,
      vocabBiasQ8,
      bodyReadBytes,
    };
  };

  const s3bTrailerBytes = v10 && v10.ext.stage3b ? 16 + 2 * dModel : 0;
  const s3pTrailerBytes =
    v10 && v10.ext.s3Primary ? s3PrimaryTrailerBytes(numBlocks, numHeads) : 0;
  const fixedTrailerBytes = s3bTrailerBytes + s3pTrailerBytes;
  const hasTile4 = Boolean(v10 && v10.ext.weightCode === UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4);
  const hasMoe2i2i = Boolean(v10 && (v10.ext.flags & UORL_V10_FLAG_MOE_2I2I) !== 0);
  const hasCsr = Boolean(v10 && (v10.ext.flags & UORL_V10_FLAG_CSR_READOUT) !== 0);
  const hasMtp = Boolean(v10 && (v10.ext.flags & UORL_V10_FLAG_MTP) !== 0);
  const hasEngram = Boolean(v10 && (v10.ext.flags & UORL_V10_FLAG_ENGRAM) !== 0);
  const hasStage3a = Boolean(v10 && (v10.ext.flags & UORL_V10_FLAG_STAGE3A) !== 0);
  const hasWignerD = Boolean(v10 && (v10.ext.flags & UORL_V10_FLAG_WIGNER_D) !== 0);
  const hasStage3bCl06 = Boolean(v10 && (v10.ext.flags & UORL_V10_FLAG_STAGE3B_CL06) !== 0);
  if (hasWignerD && !(v10 && v10.ext.s3Primary)) {
    throw new Error('UORL v10 V10_FLAG_WIGNER_D requires V10_FLAG_S3_PRIMARY');
  }
  if (hasStage3bCl06 && !(v10 && v10.ext.stage3b)) {
    throw new Error('UORL v10 V10_FLAG_STAGE3B_CL06 requires V10_FLAG_STAGE3B');
  }
  const s3aTrailerBytes = hasStage3a ? 8 + 2 * dModel : 0;
  const wdTrailerLen = hasWignerD ? wignerDTrailerBytes(numBlocks, numHeads) : 0;
  const cl06TrailerLen = hasStage3bCl06 ? STAGE3B_CL06_BYTES : 0;
  const tailTrailerBytes = s3aTrailerBytes + wdTrailerLen + cl06TrailerLen;
  const hasDirectReadout = Boolean(v10 && (v10.ext.flags & UORL_V10_FLAG_DIRECT_READOUT) !== 0);
  if (hasDirectReadout && roDim !== dModel) {
    throw new Error(`direct_readout requires ro_dim == d_model, got ${roDim} != ${dModel}`);
  }
  if (hasCsr && (roDim === 0 || roDim % 64 !== 0)) {
    throw new Error(`csr_readout requires ro_dim % 64 == 0, got ${roDim}`);
  }
  if (hasMtp && (roDim === 0 || roDim % 64 !== 0 || dModel === 0 || dModel % 64 !== 0)) {
    throw new Error(`mtp requires ro_dim and d_model positive multiples of 64, got ${roDim}x${dModel}`);
  }
  const csrTrailerLen = hasCsr ? csrTrailerBytes(vocabSize, roDim) : 0;
  if (v10 && v10.ext.bodyBytes < fixedTrailerBytes + csrTrailerLen + tailTrailerBytes) {
    throw new Error(
      `UORL v10 trailer body_bytes too small: ${v10.ext.bodyBytes} < ${fixedTrailerBytes + csrTrailerLen + tailTrailerBytes}`
    );
  }
  if (v10 && v10.ext.s3Primary) {
    if (numHeads === 0 || Math.trunc(dModel / numHeads) < 16) {
      throw new Error(
        `UORL v10 s3_primary requires d_head >= 16 (d_model=${dModel}, num_heads=${numHeads})`
      );
    }
    if (qkRows < 8 + 8 * numHeads) {
      throw new Error(
        `UORL v10 s3_primary requires qk_dim >= ${8 + 8 * numHeads} (got ${qkRows})`
      );
    }
  }

  let parsedBody: ReturnType<typeof readBodyWithQRows> | null = null;
  const bodyEndFull = v10 ? v10.ext.bodyOffset + v10.ext.bodyBytes : 0;
  const cl06Start = bodyEndFull - cl06TrailerLen;
  const wdStart = cl06Start - wdTrailerLen;
  const bodyEndNoS3a = wdStart - s3aTrailerBytes;
  let bodyBeforeCsrEnd = v10 ? bodyEndNoS3a - csrTrailerLen : 0;
  let csrParsedInBranch: UorlCsrReadoutConfig | undefined;
  let mtpParsed: UorlMtpConfig | undefined;
  let engramParsed: UorlEngramConfig | undefined;
  let coreBodyBytes = v10 ? v10.ext.bodyBytes - fixedTrailerBytes - csrTrailerLen - tailTrailerBytes : 0;
  let tile4Codebooks: UorlTile4CodebooksConfig | undefined;
  let moe2i2i: UorlMoE2I2IConfig | undefined;

  if (v10 && (hasTile4 || hasMoe2i2i || hasMtp || hasEngram)) {
    const candidates =
      header.version < UORL_V6_VERSION || shModes !== ASSOC_MODES_V11B
        ? [qkRows]
        : v10.ext.s3Primary
          ? [qkRows]
          : recordedMode !== undefined
            ? [recordedMode === 6 ? 0 : numHeads]
            : [numHeads, 0];
    let lastErr: unknown = null;
    for (const qRows of candidates) {
      try {
        const attempt = readBodyWithQRows(qRows);
        let cur = v10.ext.bodyOffset + attempt.bodyReadBytes + fixedTrailerBytes;
        if (cur > bodyEndNoS3a) {
          throw new Error(`UORL v10 body_bytes too small: need >= ${cur - v10.ext.bodyOffset}, have ${v10.ext.bodyBytes}`);
        }
        let parsedT4: UorlTile4CodebooksConfig | undefined;
        if (hasTile4) {
          const r = parseTile4CodebooksTrailer(bytes, dv, cur, bodyEndNoS3a, numBlocks);
          parsedT4 = r.config;
          cur += r.byteLength;
        }
        let parsedM2: UorlMoE2I2IConfig | undefined;
        if (hasMoe2i2i) {
          const r = parseMoE2I2ITrailer(dv, cur, bodyEndNoS3a, numBlocks, expertInter, numExperts);
          parsedM2 = r.config;
          cur += r.byteLength;
        }
        let parsedCsr: UorlCsrReadoutConfig | undefined;
        const csrStartHere = cur;
        if (hasCsr) {
          if (cur + csrTrailerLen > bodyEndNoS3a) {
            throw new Error(`UORL v10 csr_readout truncated: need ${cur + csrTrailerLen - v10.ext.bodyOffset}, have ${v10.ext.bodyBytes}`);
          }
          const r = parseCsrReadoutTrailer(bytes, dv, cur, cur + csrTrailerLen, vocabSize, roDim);
          parsedCsr = r.config;
          cur += r.byteLength;
        }
        let parsedMtp: UorlMtpConfig | undefined;
        if (hasMtp) {
          const r = parseMtpTrailer(bytes, dv, cur, bodyEndNoS3a, roDim, dModel);
          parsedMtp = r.config;
          cur += r.byteLength;
        }
        let parsedEng: UorlEngramConfig | undefined;
        if (hasEngram) {
          const r = parseEngramTrailer(bytes, dv, cur, bodyEndNoS3a, dModel, numBlocks);
          parsedEng = r.config;
          cur += r.byteLength;
        }
        if (cur !== bodyEndNoS3a) {
          throw new Error(
            `UORL v10 body_bytes mismatch: header declares ${v10.ext.bodyBytes}, parsed ${cur - v10.ext.bodyOffset}`
          );
        }
        parsedBody = attempt;
        coreBodyBytes = attempt.bodyReadBytes;
        tile4Codebooks = parsedT4;
        moe2i2i = parsedM2;
        bodyBeforeCsrEnd = csrStartHere;
        csrParsedInBranch = parsedCsr;
        mtpParsed = parsedMtp;
        engramParsed = parsedEng;
        break;
      } catch (err) {
        lastErr = err;
      }
    }
    if (!parsedBody) {
      throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
    }
    if (tile4Codebooks && v10.experts) {
      validateCanonicalTile4Planes(
        v10.experts.planeI,
        v10.experts.planeQ,
        v10.experts.planeG,
        v10.experts.totalGroups,
        tile4Codebooks.kTiles
      );
    }
  } else if (v10 && shModes === ASSOC_MODES_V11B) {
    const requestedMode = recordedMode ?? opts?.memMode ?? manifestMemMode;
    const candidates = v10.ext.s3Primary
      ? [qkRows]
      : recordedMode !== undefined
        ? [recordedMode >= 7 ? numHeads : 0]
        : requestedMode === 6
          ? [0, numHeads, qkRows]
          : requestedMode !== undefined && requestedMode >= 7
            ? [numHeads, 0, qkRows]
            : [0, numHeads, qkRows];
    let lastRead = 0;
    for (const qRows of candidates) {
      try {
        const attempt = readBodyWithQRows(qRows);
        lastRead = attempt.bodyReadBytes;
        if (attempt.bodyReadBytes === coreBodyBytes) {
          parsedBody = attempt;
          break;
        }
      } catch {
        // Try next candidate shape
      }
    }
    if (!parsedBody) {
      throw new Error(
        `UORL v10 body_bytes mismatch: header declares ${v10.ext.bodyBytes}, parsed ${lastRead}`
      );
    }
  } else {
    parsedBody = readBodyWithQRows(qkRows);
    if (v10 && parsedBody.bodyReadBytes !== coreBodyBytes) {
      throw new Error(
        `UORL v10 body_bytes mismatch: header declares ${v10.ext.bodyBytes}, parsed ${parsedBody.bodyReadBytes}`
      );
    }
  }

  let stage3b: UorlStage3BConfig | undefined;
  if (v10 && v10.ext.stage3b) {
    const tPos = v10.ext.bodyOffset + coreBodyBytes;
    const nLow = dv.getUint32(tPos + 0, true);
    const nUp = dv.getUint32(tPos + 4, true);
    const nPost = dv.getUint32(tPos + 8, true);
    const stride = dv.getUint32(tPos + 12, true);
    if (nLow + nUp + nPost !== numBlocks || nUp === 0 || stride < 2) {
      throw new Error(
        `UORL v10 invalid Stage 3B config (${nLow},${nUp},${nPost})@${stride} for numBlocks=${numBlocks}`
      );
    }
    const wCursor = { pos: tPos + 16 };
    const wUpInjQ10 = readI16Array(dv, wCursor, dModel);
    stage3b = { nLow, nUp, nPost, stride, wUpInjQ10 };
  }
  if (engramParsed && stage3b) {
    for (const s of engramParsed.sites) {
      if (s.afterBlock >= stage3b.nLow && s.afterBlock < stage3b.nLow + stage3b.nUp) {
        throw new Error(
          `UORL v10 Engram site afterBlock=${s.afterBlock} cannot be placed inside Stage 3B upper blocks [${stage3b.nLow}, ${stage3b.nLow + stage3b.nUp})`
        );
      }
    }
  }

  let stage3a: UorlStage3AConfig | undefined;
  if (v10 && hasStage3a) {
    const tPos = bodyEndNoS3a;
    const splitBlock = dv.getUint32(tPos + 0, true);
    const bS3aQ8 = dv.getInt32(tPos + 4, true);
    if (splitBlock === 0 || splitBlock >= numBlocks) {
      throw new Error(
        `UORL v10 invalid Stage 3A splitBlock=${splitBlock} for numBlocks=${numBlocks}`
      );
    }
    if (stage3b && splitBlock !== stage3b.nLow + stage3b.nUp) {
      throw new Error(
        `UORL v10 Stage 3A splitBlock=${splitBlock} must equal Stage 3B nLow+nUp=${stage3b.nLow + stage3b.nUp}`
      );
    }
    const wCursor = { pos: tPos + 8 };
    const wS3aQ8 = readI16Array(dv, wCursor, dModel);
    stage3a = { splitBlock, bS3aQ8, wS3aQ8 };
  }

  let wignerD: UorlWignerDConfig | undefined;
  if (v10 && hasWignerD) {
    wignerD = parseWignerDTrailer(dv, wdStart, wdTrailerLen, numBlocks, numHeads);
  }

  let stage3bCl06: UorlStage3BCl06Config | undefined;
  if (v10 && hasStage3bCl06) {
    stage3bCl06 = parseStage3BCl06Trailer(bytes, cl06Start, cl06TrailerLen);
  }

  let s3Primary: UorlS3PrimaryConfig | undefined;
  if (v10 && v10.ext.s3Primary) {
    const tPos = v10.ext.bodyOffset + coreBodyBytes + s3bTrailerBytes;
    s3Primary = parseS3PrimaryTrailer(dv, tPos, s3pTrailerBytes, numBlocks, numHeads);
  }

  let csrReadout: UorlCsrReadoutConfig | undefined = csrParsedInBranch;
  if (v10 && hasCsr && !csrReadout) {
    const bodyEnd = v10.ext.bodyOffset + v10.ext.bodyBytes;
    const r = parseCsrReadoutTrailer(bytes, dv, bodyBeforeCsrEnd, bodyEnd, vocabSize, roDim);
    csrReadout = r.config;
  }
  const mtp: UorlMtpConfig | undefined = mtpParsed;

  const {
    embedQ8,
    blocks,
    cellCentroids,
    roProj,
    vocabRows,
    cellBiasQ8,
    vocabBiasQ8,
  } = parsedBody;

  if (s3Primary && blocks.some((blk) => blk.wAttnQ.rows !== qkRows)) {
    throw new Error(
      `UORL v10 s3_primary requires w_attn_q.rows == ${qkRows}, got ${blocks[0]?.wAttnQ.rows}`
    );
  }
  if (recordedMode !== undefined && (recordedMode >= 6) !== (shModes === ASSOC_MODES_V11B)) {
    throw new Error(`UORL v10 mem_mode ${recordedMode} does not fit sh_modes ${shModes}`);
  }
  if (recordedMode !== undefined && s3Primary) {
    const wantQRows = recordedMode === 6 ? 0 : recordedMode >= 7 ? qkRows : null;
    if (wantQRows !== null && blocks.some((blk) => blk.wAttnQ.rows !== wantQRows)) {
      throw new Error(
        `UORL v10 mem_mode ${recordedMode} with s3_primary does not fit w_attn_q.rows=${blocks[0]?.wAttnQ.rows} (expected ${wantQRows})`
      );
    }
  }
  const detectedMemMode =
    recordedMode ??
    opts?.memMode ??
    manifestMemMode ??
    (isV10 && shModes === ASSOC_MODES_V11B
      ? blocks[0]?.wAttnQ.rows === numHeads || (s3Primary && blocks[0]?.wAttnQ.rows === qkRows)
        ? 9
        : blocks[0]?.wAttnQ.rows === 0
          ? 6
          : 0
      : 0);
  const isV11ModeSupported =
    header.version === UORL_V10_VERSION &&
    detectedMemMode >= 6 &&
    detectedMemMode <= 10 &&
    shModes === ASSOC_MODES_V11B &&
    blocks.every((blk) => blk.wAttnK.rows === qkRows && blk.wAttnV?.rows === dModel);
  const expertWc = v10?.experts.weightCode ?? UORL_V10_WEIGHT_CODE_E8;
  const moeWasmCompatible = !moe2i2i || expertWc === UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4;
  const canFullWasm =
    wantWasm &&
    moeWasmCompatible &&
    ((detectedMemMode === 0 &&
      (header.version === UORL_V8_VERSION || header.version === UORL_V10_VERSION)) ||
      isV11ModeSupported);

  const model: UorlV2Model = {
    header,
    memMode: detectedMemMode,
    fileBytes: bytes.byteLength,
    embedQ8,
    blocks,
    cellCentroids,
    roProj,
    vocabRows,
    cellBiasQ8,
    vocabBiasQ8,
    ...(v10
      ? {
          v10Ext: v10.ext,
          v10Manifest: v10.manifest,
          v10ManifestJson: v10.manifestJson,
          v10EmbeddedTokenizerJson: v10.embeddedTokenizerJson,
          v10Experts: v10.experts,
        }
      : {}),
    ...(stage3a ? { stage3a } : {}),
    ...(stage3b ? { stage3b } : {}),
    ...(stage3bCl06 ? { stage3bCl06 } : {}),
    ...(s3Primary ? { s3Primary } : {}),
    ...(wignerD ? { wignerD } : {}),
    ...(tile4Codebooks ? { tile4Codebooks } : {}),
    ...(moe2i2i ? { moe2i2i } : {}),
    ...(csrReadout ? { csrReadout } : {}),
    ...(mtp ? { mtp } : {}),
    ...(engramParsed ? { engram: engramParsed } : {}),
    ...(hasDirectReadout ? { directReadout: true } : {}),
  };

  if (canFullWasm) {
    try {
      model.fullWasmEngine = new WasmSimd128FullUorlEngine(model);
      if (
        model.v10Experts &&
        (model.v10Experts.weightCode ?? UORL_V10_WEIGHT_CODE_E8) === UORL_V10_WEIGHT_CODE_E8
      ) {
        model.v10Experts.wasmEngine = model.fullWasmEngine.createE8Adapter();
      }
    } catch {
      if (
        model.v10Experts &&
        (model.v10Experts.weightCode ?? UORL_V10_WEIGHT_CODE_E8) === UORL_V10_WEIGHT_CODE_E8 &&
        model.v10Experts.totalGroups > 0
      ) {
        try {
          model.v10Experts.wasmEngine = new WasmSimd128E8Engine(
            model.v10Experts.planeI,
            model.v10Experts.planeQ,
            model.v10Experts.planeG,
            Math.max(header.dModel, header.expertInter)
          );
        } catch {
          // Pure scalar JS fallback
        }
      }
    }
  } else if (
    wantWasm &&
    model.v10Experts &&
    (model.v10Experts.weightCode ?? UORL_V10_WEIGHT_CODE_E8) === UORL_V10_WEIGHT_CODE_E8 &&
    model.v10Experts.totalGroups > 0 &&
    !model.v10Experts.wasmEngine
  ) {
    try {
      model.v10Experts.wasmEngine = new WasmSimd128E8Engine(
        model.v10Experts.planeI,
        model.v10Experts.planeQ,
        model.v10Experts.planeG,
        Math.max(header.dModel, header.expertInter)
      );
    } catch {
      // Pure scalar JS fallback
    }
  }

  return model;
}

function writeI16Array(out: Uint8Array, dv: DataView, cursor: { pos: number }, arr: Int16Array): void {
  for (let i = 0; i < arr.length; i++) {
    dv.setInt16(cursor.pos + i * 2, arr[i], true);
  }
  cursor.pos += arr.length * 2;
  void out;
}

function bitPlaneMatrixByteLength(mat: TernaryBitPlaneMatrixU32): number {
  const totalWords64 = mat.rows * mat.wordsPerRow;
  return totalWords64 * 16 + mat.rows * 2;
}

function writeBitPlaneMatrix(
  out: Uint8Array,
  dv: DataView,
  cursor: { pos: number },
  mat: TernaryBitPlaneMatrixU32
): void {
  const u32Count = mat.rows * mat.wordsPerRow * 2;
  for (let i = 0; i < u32Count; i++) {
    dv.setUint32(cursor.pos + i * 4, mat.posU32[i], true);
  }
  cursor.pos += u32Count * 4;
  for (let i = 0; i < u32Count; i++) {
    dv.setUint32(cursor.pos + i * 4, mat.negU32[i], true);
  }
  cursor.pos += u32Count * 4;
  writeI16Array(out, dv, cursor, mat.rowScaleQ15);
}

/**
 * Serializes a loaded or constructed UORL v10 model back into canonical normative bytes
 * (Gate V3: `serializeUorlV10Model(parseUorlV2Model(bytes))` is byte-identical to `bytes`).
 */
export function serializeUorlV10Model(model: UorlV2Model): Uint8Array {
  if (
    model.header.version !== UORL_V10_VERSION ||
    !model.v10Ext ||
    !model.v10Experts ||
    !model.v10ManifestJson
  ) {
    throw new Error('serializeUorlV10Model requires a valid UORL v10 model with extension metadata');
  }
  const h = model.header;
  const headerV8Bytes = new Uint8Array(UORL_HEADER_BYTES_V2);
  const hdv = new DataView(headerV8Bytes.buffer);
  headerV8Bytes[0] = 0x55; // 'U'
  headerV8Bytes[1] = 0x4f; // 'O'
  headerV8Bytes[2] = 0x52; // 'R'
  headerV8Bytes[3] = 0x4c; // 'L'
  hdv.setUint32(4, UORL_V10_VERSION, true);
  hdv.setUint32(8, h.numBlocks, true);
  hdv.setUint32(12, h.dModel, true);
  hdv.setUint32(16, h.expertInter, true);
  hdv.setUint32(20, h.numExperts, true);
  hdv.setUint32(24, h.topK, true);
  hdv.setUint32(28, h.numHeads, true);
  hdv.setUint32(32, h.vocabSize, true);
  hdv.setUint32(36, h.roDim, true);
  hdv.setUint32(40, h.trainSteps, true);
  hdv.setUint32(44, h.valBpbX1000, true);
  hdv.setUint32(48, Number(h.parityChecksum & 0xffffffffn), true);
  hdv.setUint32(52, Number((h.parityChecksum >> 32n) & 0xffffffffn), true);
  hdv.setUint32(56, h.sharedInter, true);
  hdv.setUint32(60, h.shModes, true);

  // Measure exact v8 body size (routed experts omitted)
  let bodyLen = model.embedQ8.length * 2;
  for (const blk of model.blocks) {
    bodyLen +=
      blk.wConv.length * 2 +
      blk.wRotor.length * 2 +
      blk.wShK.length * 2 +
      blk.wShQ.length * 2 +
      blk.wShOut.length * 2 +
      blk.routerBias.length * 2 +
      bitPlaneMatrixByteLength(blk.wAttnQ) +
      bitPlaneMatrixByteLength(blk.wAttnK) +
      bitPlaneMatrixByteLength(blk.wAttnV!) +
      bitPlaneMatrixByteLength(blk.wGate!);
    if (h.sharedInter > 0) {
      bodyLen += bitPlaneMatrixByteLength(blk.sharedUp) + bitPlaneMatrixByteLength(blk.sharedDown);
    }
  }
  bodyLen +=
    (model.directReadout ? 0 : bitPlaneMatrixByteLength(model.roProj)) +
    bitPlaneMatrixByteLength(model.vocabRows) +
    model.vocabBiasQ8.length * 2;
  if (model.stage3b) {
    if (
      model.stage3b.nLow + model.stage3b.nUp + model.stage3b.nPost !== h.numBlocks ||
      model.stage3b.nUp === 0 ||
      model.stage3b.stride < 2 ||
      model.stage3b.wUpInjQ10.length !== h.dModel
    ) {
      throw new Error('Invalid Stage 3B config in serializeUorlV10Model');
    }
    bodyLen += 16 + 2 * h.dModel;
  }
  if (model.s3Primary) {
    const qkDim = h.numHeads * h.shModes;
    if (h.numHeads === 0 || Math.trunc(h.dModel / h.numHeads) < 16) {
      throw new Error('Invalid s3_primary shape: requires d_head >= 16');
    }
    if (qkDim < 8 + 8 * h.numHeads) {
      throw new Error(`Invalid s3_primary shape: requires qk_dim >= ${8 + 8 * h.numHeads}`);
    }
    if (model.blocks.some((blk) => blk.wAttnQ.rows !== qkDim)) {
      throw new Error(`Invalid s3_primary shape: requires w_attn_q.rows == ${qkDim}`);
    }
    bodyLen += s3PrimaryTrailerBytes(h.numBlocks, h.numHeads);
  }
  const serWc = model.v10Experts.weightCode ?? UORL_V10_WEIGHT_CODE_E8;
  if (serWc === UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4) {
    if (!model.tile4Codebooks) {
      throw new Error('Tile4 v10 model requires tile4Codebooks trailer');
    }
    bodyLen += tile4CodebooksTrailerBytes(h.numBlocks, model.tile4Codebooks.kTiles);
  }
  if (model.moe2i2i) {
    bodyLen += moe2i2iTrailerBytes(h.numBlocks, model.moe2i2i.roDim);
  }
  if (model.csrReadout) {
    bodyLen += csrTrailerBytes(h.vocabSize, h.roDim);
  }
  if (model.mtp) {
    bodyLen += mtpTrailerBytes(model.mtp.numHeads, h.roDim, h.dModel);
  }
  if (model.engram) {
    bodyLen += engramTrailerBytes(model.engram);
  }
  if (model.stage3a) {
    if (
      model.stage3a.splitBlock === 0 ||
      model.stage3a.splitBlock >= h.numBlocks ||
      model.stage3a.wS3aQ8.length !== h.dModel
    ) {
      throw new Error('Invalid Stage 3A config in serializeUorlV10Model');
    }
    if (model.stage3b && model.stage3a.splitBlock !== model.stage3b.nLow + model.stage3b.nUp) {
      throw new Error('Stage 3A splitBlock must equal Stage 3B nLow+nUp in serializeUorlV10Model');
    }
    bodyLen += 8 + 2 * h.dModel;
  }
  if (model.wignerD) {
    if (!model.s3Primary) {
      throw new Error('UORL v10 V10_FLAG_WIGNER_D requires V10_FLAG_S3_PRIMARY');
    }
    validateWignerDConfig(model.wignerD, h.numBlocks, h.numHeads);
    bodyLen += wignerDTrailerBytes(h.numBlocks, h.numHeads);
  }
  if (model.stage3bCl06) {
    if (!model.stage3b) {
      throw new Error('UORL v10 V10_FLAG_STAGE3B_CL06 requires V10_FLAG_STAGE3B');
    }
    validateStage3BCl06Config(model.stage3bCl06);
    bodyLen += STAGE3B_CL06_BYTES;
  }

  const bodyBytes = new Uint8Array(bodyLen);
  const bdv = new DataView(bodyBytes.buffer);
  const cursor = { pos: 0 };
  writeI16Array(bodyBytes, bdv, cursor, model.embedQ8);
  for (const blk of model.blocks) {
    writeI16Array(bodyBytes, bdv, cursor, blk.wConv);
    writeI16Array(bodyBytes, bdv, cursor, blk.wRotor);
    writeI16Array(bodyBytes, bdv, cursor, blk.wShK);
    writeI16Array(bodyBytes, bdv, cursor, blk.wShQ);
    writeI16Array(bodyBytes, bdv, cursor, blk.wShOut);
    writeI16Array(bodyBytes, bdv, cursor, blk.routerBias);
    writeBitPlaneMatrix(bodyBytes, bdv, cursor, blk.wAttnQ);
    writeBitPlaneMatrix(bodyBytes, bdv, cursor, blk.wAttnK);
    writeBitPlaneMatrix(bodyBytes, bdv, cursor, blk.wAttnV!);
    writeBitPlaneMatrix(bodyBytes, bdv, cursor, blk.wGate!);
    if (h.sharedInter > 0) {
      writeBitPlaneMatrix(bodyBytes, bdv, cursor, blk.sharedUp);
      writeBitPlaneMatrix(bodyBytes, bdv, cursor, blk.sharedDown);
    }
  }
  if (!model.directReadout) {
    writeBitPlaneMatrix(bodyBytes, bdv, cursor, model.roProj);
  }
  writeBitPlaneMatrix(bodyBytes, bdv, cursor, model.vocabRows);
  writeI16Array(bodyBytes, bdv, cursor, model.vocabBiasQ8);
  let extFlags = model.v10Ext.flags;
  if (model.directReadout) {
    if (h.roDim !== h.dModel) {
      throw new Error(`direct_readout requires ro_dim == d_model, got ${h.roDim} != ${h.dModel}`);
    }
    extFlags = (extFlags | UORL_V10_FLAG_DIRECT_READOUT) >>> 0;
  }
  if (model.stage3b) {
    bdv.setUint32(cursor.pos + 0, model.stage3b.nLow >>> 0, true);
    bdv.setUint32(cursor.pos + 4, model.stage3b.nUp >>> 0, true);
    bdv.setUint32(cursor.pos + 8, model.stage3b.nPost >>> 0, true);
    bdv.setUint32(cursor.pos + 12, model.stage3b.stride >>> 0, true);
    cursor.pos += 16;
    writeI16Array(bodyBytes, bdv, cursor, model.stage3b.wUpInjQ10);
    extFlags = (extFlags | UORL_V10_FLAG_STAGE3B) >>> 0;
  }
  if (model.s3Primary) {
    cursor.pos += writeS3PrimaryTrailer(bdv, cursor.pos, model.s3Primary, h.numBlocks, h.numHeads);
    extFlags = (extFlags | UORL_V10_FLAG_S3_PRIMARY) >>> 0;
  }
  if (serWc === UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4 && model.tile4Codebooks) {
    cursor.pos += writeTile4CodebooksTrailer(
      bodyBytes,
      bdv,
      cursor.pos,
      model.tile4Codebooks,
      h.numBlocks
    );
  }
  if (model.moe2i2i) {
    cursor.pos += writeMoE2I2ITrailer(
      bdv,
      cursor.pos,
      model.moe2i2i,
      h.numBlocks,
      h.expertInter,
      h.numExperts
    );
    extFlags = (extFlags | UORL_V10_FLAG_MOE_2I2I) >>> 0;
  }
  if (model.csrReadout) {
    cursor.pos += writeCsrReadoutTrailer(
      bdv,
      cursor.pos,
      model.csrReadout,
      h.vocabSize,
      h.roDim
    );
    extFlags = (extFlags | UORL_V10_FLAG_CSR_READOUT) >>> 0;
  }
  if (model.mtp) {
    cursor.pos += writeMtpTrailer(
      bdv,
      cursor.pos,
      model.mtp,
      h.roDim,
      h.dModel
    );
    extFlags = (extFlags | UORL_V10_FLAG_MTP) >>> 0;
  }
  if (model.engram) {
    cursor.pos += writeEngramTrailer(bdv, cursor.pos, model.engram);
    extFlags = (extFlags | UORL_V10_FLAG_ENGRAM) >>> 0;
  }
  if (model.stage3a) {
    bdv.setUint32(cursor.pos + 0, model.stage3a.splitBlock >>> 0, true);
    bdv.setInt32(cursor.pos + 4, model.stage3a.bS3aQ8 | 0, true);
    cursor.pos += 8;
    writeI16Array(bodyBytes, bdv, cursor, model.stage3a.wS3aQ8);
    extFlags = (extFlags | UORL_V10_FLAG_STAGE3A) >>> 0;
  }
  if (model.wignerD) {
    cursor.pos += writeWignerDTrailer(bdv, cursor.pos, model.wignerD, h.numBlocks, h.numHeads);
    extFlags = (extFlags | UORL_V10_FLAG_WIGNER_D) >>> 0;
  }
  if (model.stage3bCl06) {
    cursor.pos += writeStage3BCl06Trailer(bodyBytes, cursor.pos, model.stage3bCl06);
    extFlags = (extFlags | UORL_V10_FLAG_STAGE3B_CL06) >>> 0;
  }

  return assembleUorlV10Bytes({
    headerV8Bytes,
    extFlags,
    valNllX10000: model.v10Ext.valNllX10000,
    manifestJson: model.v10ManifestJson,
    tokenizerJson: model.v10EmbeddedTokenizerJson ?? null,
    bodyBytes,
    experts: model.v10Experts,
  });
}

export function stage3aGateScoreRef(
  carrier: Int32Array,
  wS3aQ8: Int16Array,
  bS3aQ8: number
): number {
  const d = carrier.length;
  const denom = BigInt(Math.max(1, d));
  let sum = 0n;
  for (let i = 0; i < d; i++) sum += BigInt(carrier[i]);
  const mean = sum / denom;
  let sumSq = 0n;
  for (let i = 0; i < d; i++) {
    const xc = BigInt(carrier[i]) - mean;
    sumSq += xc * xc;
  }
  const meanSq = sumSq / denom + 64n;
  let rms = meanSq;
  if (meanSq >= 2n) {
    let x = meanSq;
    let y = (x + 1n) >> 1n;
    while (y < x) {
      x = y;
      y = (x + meanSq / x) >> 1n;
    }
    rms = x;
  }
  if (rms < 1n) rms = 1n;
  const invRmsQ24 = (256n << 16n) / rms;
  let acc = 0n;
  for (let i = 0; i < d; i++) {
    const xc = BigInt(carrier[i]) - mean;
    let xn = (xc * invRmsQ24) >> 16n;
    if (xn < -2048n) xn = -2048n;
    if (xn > 2047n) xn = 2047n;
    acc += xn * BigInt(wS3aQ8[i]);
  }
  let z = (acc >> 11n) + BigInt(bS3aQ8 | 0);
  if (z < -4096n) z = -4096n;
  if (z > 4096n) z = 4096n;
  if (z <= 0n) return 0;
  const dz = 128n + z;
  const d3 = dz * dz * dz;
  const t = (268_435_456n + (d3 >> 1n)) / d3;
  return Number(256n - t);
}

function stage3aScatterBlendRef(
  pre: Int32Array,
  carrier: Int32Array,
  gQ8: number
): void {
  const g = BigInt(gQ8);
  for (let i = 0; i < carrier.length; i++) {
    const pv = BigInt(pre[i]);
    const dv = BigInt(carrier[i]) - pv;
    const blended = pv + ((dv * g + 128n) >> 8n);
    carrier[i] = clampI32(blended, -32767, 32767);
  }
}

function rmsNormQ8(
  x: Int32Array,
  out: Int32Array,
  useReciprocal: boolean,
  centered = false
): void {
  const n = x.length;
  const denom = BigInt(Math.max(1, n));
  let mean = 0n;
  if (centered) {
    let sum = 0n;
    for (let i = 0; i < n; i++) {
      sum += BigInt(x[i]);
    }
    mean = sum / denom;
  }
  let sumSq = 0n;
  for (let i = 0; i < n; i++) {
    const v = BigInt(x[i]) - mean;
    sumSq += v * v;
  }
  const meanSq = sumSq / denom + 64n;
  let rms = isqrtBigInt(meanSq);
  if (rms < 1n) rms = 1n;
  if (useReciprocal) {
    const invRmsQ24 = (256n << 16n) / rms;
    for (let i = 0; i < n; i++) {
      const c = BigInt(x[i]) - mean;
      out[i] = clampI32((c * invRmsQ24) >> 16n, -2048, 2047);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const c = BigInt(x[i]) - mean;
      out[i] = clampI32((c * 256n) / rms, -2048, 2047);
    }
  }
}

function encodeBitPlaneU32(
  act: Int32Array,
  len: number,
  outPos: Uint32Array,
  outNeg: Uint32Array
): void {
  let absSum = 0;
  for (let i = 0; i < len; i++) {
    absSum += Math.abs(act[i]);
  }
  const thresh = Math.max(1, Math.trunc(absSum / Math.max(1, len)) >> 1);
  outPos.fill(0);
  outNeg.fill(0);
  for (let i = 0; i < len; i++) {
    const v = act[i];
    const wi = i >>> 5;
    const bit = 1 << (i & 31);
    if (v >= thresh) {
      outPos[wi] |= bit;
    } else if (v <= -thresh) {
      outNeg[wi] |= bit;
    }
  }
}

function dotBitPlaneRowU32(
  mat: TernaryBitPlaneMatrixU32,
  row: number,
  actPos: Uint32Array,
  actNeg: Uint32Array
): number {
  const u32PerRow = mat.wordsPerRow * 2;
  const base = row * u32PerRow;
  let agree = 0;
  let disagree = 0;
  for (let w = 0; w < u32PerRow; w++) {
    const wp = mat.posU32[base + w];
    const wn = mat.negU32[base + w];
    const ap = actPos[w];
    const an = actNeg[w];
    agree += popcnt32(wp & ap) + popcnt32(wn & an);
    disagree += popcnt32(wp & an) + popcnt32(wn & ap);
  }
  return agree - disagree;
}

/** UORL v4: 3-plane signed-magnitude INT4 {-7..+7} bit-plane encoder (zero float, zero div). */
function encodeInt4BitPlaneU32(
  act: Int32Array,
  len: number,
  outPos: Uint32Array,
  outNeg: Uint32Array
): void {
  const u32PerRow = Math.ceil(len / 64) * 2;
  outPos.fill(0);
  outNeg.fill(0);
  for (let i = 0; i < len; i++) {
    const v = act[i];
    const absV = v < 0 ? -v : v;
    const mag = Math.min(7, (absV * 3 + 128) >> 8);
    if (mag > 0) {
      const wi = i >>> 5;
      const bit = 1 << (i & 31);
      if (v > 0) {
        if ((mag & 1) !== 0) outPos[wi] |= bit;
        if ((mag & 2) !== 0) outPos[u32PerRow + wi] |= bit;
        if ((mag & 4) !== 0) outPos[2 * u32PerRow + wi] |= bit;
      } else {
        if ((mag & 1) !== 0) outNeg[wi] |= bit;
        if ((mag & 2) !== 0) outNeg[u32PerRow + wi] |= bit;
        if ((mag & 4) !== 0) outNeg[2 * u32PerRow + wi] |= bit;
      }
    }
  }
}

/** UORL v4: 3-plane unsigned UINT4 {0..7} bit-plane encoder for ReLU hidden states. */
function encodeUint4BitPlaneU32(act: Int32Array, len: number, outPos: Uint32Array): void {
  const u32PerRow = Math.ceil(len / 64) * 2;
  outPos.fill(0);
  for (let i = 0; i < len; i++) {
    const v = act[i];
    if (v > 0) {
      const mag = Math.min(7, (v * 3 + 128) >> 8);
      if (mag > 0) {
        const wi = i >>> 5;
        const bit = 1 << (i & 31);
        if ((mag & 1) !== 0) outPos[wi] |= bit;
        if ((mag & 2) !== 0) outPos[u32PerRow + wi] |= bit;
        if ((mag & 4) !== 0) outPos[2 * u32PerRow + wi] |= bit;
      }
    }
  }
}

/** UORL v4: Pure bitwise AND + POPCNT + shift dot product (ternary weight . 3-plane INT4). */
function dotBitPlaneInt4RowU32(
  mat: TernaryBitPlaneMatrixU32,
  row: number,
  actPos: Uint32Array,
  actNeg: Uint32Array
): number {
  const u32PerRow = mat.wordsPerRow * 2;
  const base = row * u32PerRow;
  const p1Off = u32PerRow;
  const p2Off = u32PerRow * 2;
  let r0 = 0;
  let r1 = 0;
  let r2 = 0;
  for (let w = 0; w < u32PerRow; w++) {
    const wp = mat.posU32[base + w];
    const wn = mat.negU32[base + w];

    const ap0 = actPos[w];
    const an0 = actNeg[w];
    r0 += popcnt32(wp & ap0) + popcnt32(wn & an0) - popcnt32(wp & an0) - popcnt32(wn & ap0);

    const ap1 = actPos[p1Off + w];
    const an1 = actNeg[p1Off + w];
    r1 += popcnt32(wp & ap1) + popcnt32(wn & an1) - popcnt32(wp & an1) - popcnt32(wn & ap1);

    const ap2 = actPos[p2Off + w];
    const an2 = actNeg[p2Off + w];
    r2 += popcnt32(wp & ap2) + popcnt32(wn & an2) - popcnt32(wp & an2) - popcnt32(wn & ap2);
  }
  return r0 + (r1 << 1) + (r2 << 2);
}

/** UORL v4: Pure bitwise AND + POPCNT + shift dot product for non-negative ReLU states. */
function dotBitPlaneUint4RowU32(
  mat: TernaryBitPlaneMatrixU32,
  row: number,
  actPos: Uint32Array
): number {
  const u32PerRow = mat.wordsPerRow * 2;
  const base = row * u32PerRow;
  const p1Off = u32PerRow;
  const p2Off = u32PerRow * 2;
  let r0 = 0;
  let r1 = 0;
  let r2 = 0;
  for (let w = 0; w < u32PerRow; w++) {
    const wp = mat.posU32[base + w];
    const wn = mat.negU32[base + w];
    const ap0 = actPos[w];
    const ap1 = actPos[p1Off + w];
    const ap2 = actPos[p2Off + w];
    r0 += popcnt32(wp & ap0) - popcnt32(wn & ap0);
    r1 += popcnt32(wp & ap1) - popcnt32(wn & ap1);
    r2 += popcnt32(wp & ap2) - popcnt32(wn & ap2);
  }
  return r0 + (r1 << 1) + (r2 << 2);
}

function evalSphericalHarmonicsL4Q15(bx: number, by: number, bz: number, out: Int16Array): void {
  const x = BigInt(bx >> 15);
  const y = BigInt(by >> 15);
  const z = BigInt(bz >> 15);
  const x2 = (x * x) >> 15n;
  const y2 = (y * y) >> 15n;
  const z2 = (z * z) >> 15n;
  const xy = (x * y) >> 15n;
  const xz = (x * z) >> 15n;
  const yz = (y * z) >> 15n;
  const x2my2 = x2 - y2;
  const z3 = (z2 * z) >> 15n;
  const x4 = (x2 * x2) >> 15n;
  const y4 = (y2 * y2) >> 15n;
  const z4 = (z2 * z2) >> 15n;
  const q15 = BigInt(Q15_ONE);

  out[0] = 9244;
  out[1] = clampI32((16010n * y) >> 15n, -32767, 32767);
  out[2] = clampI32((16010n * z) >> 15n, -32767, 32767);
  out[3] = clampI32((16010n * x) >> 15n, -32767, 32767);
  out[4] = clampI32((35800n * xy) >> 15n, -32767, 32767);
  out[5] = clampI32((35800n * yz) >> 15n, -32767, 32767);
  out[6] = clampI32((10334n * (3n * z2 - q15)) >> 15n, -32767, 32767);
  out[7] = clampI32((35800n * xz) >> 15n, -32767, 32767);
  out[8] = clampI32((17900n * x2my2) >> 15n, -32767, 32767);
  out[9] = clampI32((19335n * (((3n * x2 - y2) * y) >> 15n)) >> 15n, -32767, 32767);
  out[10] = clampI32((47362n * ((xy * z) >> 15n)) >> 15n, -32767, 32767);
  out[11] = clampI32((14977n * ((y * (5n * z2 - q15)) >> 15n)) >> 15n, -32767, 32767);
  out[12] = clampI32((12229n * (5n * z3 - 3n * z)) >> 15n, -32767, 32767);
  out[13] = clampI32((14977n * ((x * (5n * z2 - q15)) >> 15n)) >> 15n, -32767, 32767);
  out[14] = clampI32((23681n * ((x2my2 * z) >> 15n)) >> 15n, -32767, 32767);
  out[15] = clampI32((19335n * ((x * (x2 - 3n * y2)) >> 15n)) >> 15n, -32767, 32767);
  out[16] = clampI32((20509n * ((xy * x2my2) >> 15n)) >> 15n, -32767, 32767);
  out[17] = clampI32((58009n * (((3n * x2 - y2) * yz) >> 15n)) >> 15n, -32767, 32767);
  out[18] = clampI32((30972n * ((xy * (7n * z2 - q15)) >> 15n)) >> 15n, -32767, 32767);
  out[19] = clampI32((21900n * ((yz * (7n * z2 - 3n * q15)) >> 15n)) >> 15n, -32767, 32767);
  out[20] = clampI32((3463n * (35n * z4 - 30n * z2 + 3n * q15)) >> 15n, -32767, 32767);
  out[21] = clampI32((21900n * ((xz * (7n * z2 - 3n * q15)) >> 15n)) >> 15n, -32767, 32767);
  out[22] = clampI32((15486n * ((x2my2 * (7n * z2 - q15)) >> 15n)) >> 15n, -32767, 32767);
  out[23] = clampI32((58009n * (((x2 - 3n * y2) * xz) >> 15n)) >> 15n, -32767, 32767);
  out[24] = clampI32((10254n * (x4 - ((6n * x2 * y2) >> 15n) + y4)) >> 15n, -32767, 32767);
}

export class UorlV2RuntimeState {
  s3States: Int32Array[];
  cl06Frames: Uint8Array;
  convHist: Int32Array[];
  harmonicMem: Int32Array[];
  carrier: Int32Array;
  normed: Int32Array;
  hidden: Int32Array;
  sharedHidden: Int32Array;
  expertOut: Int32Array;
  roVec: Int32Array;
  roNormed: Int32Array;
  actPos: Uint32Array;
  actNeg: Uint32Array;
  hidPos: Uint32Array;
  hidNeg: Uint32Array;
  shidPos: Uint32Array;
  shidNeg: Uint32Array;
  roPos: Uint32Array;
  roNeg: Uint32Array;
  shBasis: Int16Array;
  qProj: Int32Array;
  kProj: Int32Array;
  vProj: Int32Array;
  prevKHat: BigInt64Array[];
  lastHeadBetaQ8: Int16Array;
  lastHeadMemRms: Float32Array;
  actI16: Int16Array;
  hidI16: Int16Array;
  s3bTokPos: number;
  s3bChunkAccum: BigInt64Array;
  s3bPrevUp: Int32Array;
  s3bScratch: Int32Array;
  s3PrimaryStates?: S3PrimaryBlockState[];
  engramPrevTok1: number;
  engramPrevTok2: number;
  engramEBuf: Int8Array;

  constructor(header: UorlV2Header) {
    const nb = header.numBlocks;
    const d = header.dModel;
    const inter = Math.max(1, header.expertInter);
    const sInter = Math.max(1, header.sharedInter);
    const roDim = Math.max(1, header.roDim || d);
    const shm = Math.max(1, header.shModes);
    const nh = Math.max(1, header.numHeads);
    const planes = header.version >= UORL_V4_VERSION ? ACT_PLANES_V4 : 1;

    this.s3States = Array.from({ length: nb }, () => new Int32Array([Q30_ONE, 0, 0, 0]));
    this.cl06Frames = new Uint8Array(nb);
    this.convHist = Array.from({ length: nb }, () => new Int32Array(3 * d));
    this.harmonicMem = Array.from({ length: nb }, () => new Int32Array(d * shm));
    this.carrier = new Int32Array(d);
    this.normed = new Int32Array(d);
    this.hidden = new Int32Array(inter);
    this.sharedHidden = new Int32Array(sInter);
    this.expertOut = new Int32Array(d);
    this.roVec = new Int32Array(roDim);
    this.roNormed = new Int32Array(roDim);
    this.actPos = new Uint32Array(planes * Math.ceil(d / 64) * 2);
    this.actNeg = new Uint32Array(planes * Math.ceil(d / 64) * 2);
    this.hidPos = new Uint32Array(planes * Math.ceil(inter / 64) * 2);
    this.hidNeg = new Uint32Array(planes * Math.ceil(inter / 64) * 2);
    this.shidPos = new Uint32Array(planes * Math.ceil(sInter / 64) * 2);
    this.shidNeg = new Uint32Array(planes * Math.ceil(sInter / 64) * 2);
    this.roPos = new Uint32Array(planes * Math.ceil(roDim / 64) * 2);
    this.roNeg = new Uint32Array(planes * Math.ceil(roDim / 64) * 2);
    this.shBasis = new Int16Array(SH_L4_COUNT);
    this.qProj = new Int32Array(nh * shm);
    this.kProj = new Int32Array(nh * shm);
    this.vProj = new Int32Array(d);
    this.prevKHat = Array.from({ length: nb }, () => new BigInt64Array(nh * shm));
    this.lastHeadBetaQ8 = new Int16Array(nh).fill(128);
    this.lastHeadMemRms = new Float32Array(nh);
    this.actI16 = new Int16Array(d);
    this.hidI16 = new Int16Array(inter);
    this.s3bTokPos = 0;
    this.s3bChunkAccum = new BigInt64Array(d);
    this.s3bPrevUp = new Int32Array(d);
    this.s3bScratch = new Int32Array(d);
    this.engramPrevTok1 = 0xffffffff;
    this.engramPrevTok2 = 0xffffffff;
    this.engramEBuf = new Int8Array(256);
  }

  resetS3Primary(): void {
    if (!this.s3PrimaryStates) return;
    for (const st of this.s3PrimaryStates) {
      resetS3PrimaryBlockState(st);
    }
  }
}

/**
 * Bit-identical integer forward step matching `uor_r4_core::model::forward_step_exact`
 * AND the RTX 4090 SM_89 CUDA forward kernels (supports UORL v2–v8 and v10 E8!).
 */
export function forwardStepExactUorlV2(
  model: UorlV2Model,
  state: UorlV2RuntimeState,
  tokenId: number,
  speakerIsAssistant: boolean,
  forceScalarE8 = false
): number {
  if (!forceScalarE8 && model.fullWasmEngine) {
    return model.fullWasmEngine.forwardStep(state, tokenId);
  }
  const {
    version,
    dModel: d,
    expertInter,
    numHeads: nh,
    vocabSize: vocab,
    numExperts: ne,
    shModes: shm,
    roDim,
  } = model.header;
  const isV4 = version >= UORL_V4_VERSION;
  const isV5 = version >= UORL_V5_VERSION;
  const isV6 = version >= UORL_V6_VERSION;
  const isV7 = version >= UORL_V7_VERSION;
  const isV8 = version >= UORL_V8_VERSION;
  const isV10 = version === UORL_V10_VERSION;
  const memMode = model.memMode ?? 0;
  const resLim = isV8 ? 512 : isV5 ? 192 : 512;
  const useReciprocalRms = version >= UORL_V3_VERSION;
  const headDecays = isV6 ? HEAD_DECAY_Q8_V6 : isV4 ? HEAD_DECAY_Q8_V4 : HEAD_DECAY_Q8_V2;
  const dHead = Math.trunc(d / Math.max(1, nh));
  const tid = ((tokenId % vocab) + vocab) % vocab;
  const u1Sign = speakerIsAssistant ? -1n : 1n;

  const embBase = tid * d;
  for (let i = 0; i < d; i++) {
    state.carrier[i] = model.embedQ8[embBase + i];
  }

  const kSh = new BigInt64Array(shm);
  const qSh = new BigInt64Array(shm);
  const curK = new BigInt64Array(shm);
  const dmArr = new BigInt64Array(shm);
  const dqRaw = [0n, 0n, 0n, 0n];
  const qkRows = nh * shm;

  const runBlock = (b: number): void => {
    const blk = model.blocks[b];
    rmsNormQ8(state.carrier, state.normed, useReciprocalRms, isV4);

    if (isV6 && blk.wAttnK.rows === qkRows) {
      encodeInt4BitPlaneU32(state.normed, d, state.actPos, state.actNeg);
      const qRows = Math.min(blk.wAttnQ.rows, qkRows);
      for (let r = 0; r < qRows; r++) {
        const rawQ = dotBitPlaneInt4RowU32(blk.wAttnQ, r, state.actPos, state.actNeg);
        state.qProj[r] = clampI32(
          (BigInt(rawQ) * BigInt(blk.wAttnQ.rowScaleQ15[r])) >> 8n,
          -4096,
          4096
        );
      }
      for (let r = 0; r < qkRows; r++) {
        const rawK = dotBitPlaneInt4RowU32(blk.wAttnK, r, state.actPos, state.actNeg);
        state.kProj[r] = clampI32(
          (BigInt(rawK) * BigInt(blk.wAttnK.rowScaleQ15[r])) >> 8n,
          -4096,
          4096
        );
      }
      if (isV8 && blk.wAttnV && blk.wAttnV.rows === d) {
        for (let r = 0; r < d; r++) {
          const rawV = dotBitPlaneInt4RowU32(blk.wAttnV, r, state.actPos, state.actNeg);
          state.vProj[r] = clampI32(
            (BigInt(rawV) * BigInt(blk.wAttnV.rowScaleQ15[r])) >> 8n,
            -4096,
            4096
          );
        }
      }
    }

    for (let c = 0; c < 4; c++) {
      const row = c * d;
      let acc = 0n;
      for (let i = 0; i < d; i++) {
        acc += BigInt(state.normed[i]) * BigInt(blk.wRotor[row + i]);
      }
      dqRaw[c] = acc >> 10n;
    }
    dqRaw[0] += 4096n;
    let nsq = dqRaw[0] * dqRaw[0] + dqRaw[1] * dqRaw[1] + dqRaw[2] * dqRaw[2] + dqRaw[3] * dqRaw[3];
    if (nsq < 1n) nsq = 1n;
    const nrm = isqrtBigInt(nsq);
    const a2 = clampBig((dqRaw[0] << 30n) / nrm, BigInt(-Q30_ONE), BigInt(Q30_ONE));
    const b2 = clampBig((dqRaw[1] << 30n) / nrm, BigInt(-Q30_ONE), BigInt(Q30_ONE));
    const c2 = clampBig((dqRaw[2] << 30n) / nrm, BigInt(-Q30_ONE), BigInt(Q30_ONE));
    const d2 = clampBig((dqRaw[3] << 30n) / nrm, BigInt(-Q30_ONE), BigInt(Q30_ONE));

    const q = state.s3States[b];
    const a1 = BigInt(q[0]);
    const b1 = BigInt(q[1]);
    const c1 = BigInt(q[2]);
    const d1 = BigInt(q[3]);
    const r0 = clampI32((a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30n, -Q30_ONE, Q30_ONE);
    const r1 = clampI32((a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30n, -Q30_ONE, Q30_ONE);
    const r2 = clampI32((a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30n, -Q30_ONE, Q30_ONE);
    const r3 = clampI32((a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30n, -Q30_ONE, Q30_ONE);
    q[0] = r0;
    q[1] = r1;
    q[2] = r2;
    q[3] = r3;

    const ra = BigInt(r0);
    const rb = BigInt(r1);
    const rc = BigInt(r2);
    const rd = BigInt(r3);
    const bx = clampI32((2n * (ra * rc + rb * rd)) >> 30n, -Q30_ONE, Q30_ONE);
    const by = clampI32((2n * (rb * rc - ra * rd)) >> 30n, -Q30_ONE, Q30_ONE);
    const bz = clampI32((ra * ra + rb * rb - rc * rc - rd * rd) >> 30n, -Q30_ONE, Q30_ONE);
    const rSq = ra * ra + rb * rb;
    let fx = Q30_ONE;
    let fy = 0;
    if (rSq > 0n) {
      const rr = isqrtBigInt(rSq);
      fx = clampI32((ra << 30n) / rr, -Q30_ONE, Q30_ONE);
      fy = clampI32((rb << 30n) / rr, -Q30_ONE, Q30_ONE);
    }
    const radialShell = (fx < 0 ? 1 : 0) | ((fy < 0 ? 1 : 0) << 1);
    state.cl06Frames[b] = (state.cl06Frames[b] + 1 + ((bx >> 27) & 3)) & 63;

    evalSphericalHarmonicsL4Q15(bx, by, bz, state.shBasis);
    const hmem = state.harmonicMem[b];
    const chist = state.convHist[b];
    const prevBlockK = state.prevKHat[b];
    const qknModes = memMode >= 6 ? ASSOC_MODES_V11B : ASSOC_MODES_V6;
    const isLastBlock = b === model.blocks.length - 1;
    for (let h = 0; h < nh; h++) {
      const decayIdx = isV6 ? (nh <= 4 ? ((h * 2 + 1) & 7) : (h & 7)) : (h & 7);
      const decay = headDecays[decayIdx];
      const decayQ10 = HEAD_DECAY_Q10_V11D[decayIdx];
      const qkn =
        memMode !== 0 &&
        isV8 &&
        blk.wAttnV !== undefined &&
        blk.wAttnV.rows === d &&
        shm === qknModes;

      if (qkn) {
        qkNormHeadQ8Into(state.kProj, h * shm, shm, kSh);
        if (memMode < 4 && blk.wAttnQ.rows >= (h + 1) * shm) {
          qkNormHeadQ8Into(state.qProj, h * shm, shm, qSh);
        }
        if (memMode >= 3) {
          if (memMode >= 4) {
            for (let m = 0; m < shm; m++) qSh[m] = kSh[m];
          }
          for (let m = 0; m < shm; m++) {
            curK[m] = kSh[m];
            kSh[m] = prevBlockK[h * shm + m];
            prevBlockK[h * shm + m] = curK[m];
          }
        }
      } else {
        for (let m = 0; m < shm; m++) {
          const wOff = (h * shm + m) * SH_L4_COUNT;
          let ks = 0n;
          let qs = 0n;
          for (let j = 0; j < SH_L4_COUNT; j++) {
            const shj = BigInt(state.shBasis[j]);
            ks += BigInt(blk.wShK[wOff + j]) * shj;
            qs += BigInt(blk.wShQ[wOff + j]) * shj;
          }
          const ps = isV8 ? 1n : (m & 1) === 1 ? u1Sign : 1n;
          const kRaw = (ks >> 19n) + (isV6 ? BigInt(state.kProj[h * shm + m]) : 0n);
          const qRaw = (qs >> 19n) + (isV6 ? BigInt(state.qProj[h * shm + m]) : 0n);
          kSh[m] = clampBig(kRaw * ps, -256n, 256n);
          qSh[m] = clampBig(qRaw * ps, -256n, 256n);
        }
      }

      const q18 = qkn && memMode >= 5;
      const q10Decay = qkn && memMode >= 8;
      const gated =
        qkn &&
        memMode >= 7 &&
        (blk.wAttnQ.rows === nh || (model.s3Primary !== undefined && blk.wAttnQ.rows === qkRows));
      const betaQ8 = gated
        ? memMode >= 9
          ? betaGateQ8L3(memMode >= 10 ? gateZEff(state.qProj[h], blk.wShQ[h]) : state.qProj[h])
          : betaGateQ8L1(state.qProj[h])
        : 128n;
      if (isLastBlock) {
        state.lastHeadBetaQ8[h] = Number(betaQ8);
      }
      const hmShift = q18 ? 18n : 10n;
      const useVProj = isV8 && blk.wAttnV !== undefined && blk.wAttnV.rows === d;
      const cStart = h * dHead;
      let headMemSq = 0;
      for (let c = 0; c < dHead; c++) {
        const dim = cStart + c;
        const val = BigInt(state.normed[dim]);
        const v0 = useVProj ? BigInt(Math.max(-2048, Math.min(2048, state.vProj[dim]))) : val;
        let convOut = 0;
        if (isV4) {
          const h1 = BigInt(chist[dim]);
          const h2 = BigInt(chist[d + dim]);
          const h3 = BigInt(chist[2 * d + dim]);
          const convAcc =
            val * BigInt(blk.wConv[dim]) +
            h1 * BigInt(blk.wConv[d + dim]) +
            h2 * BigInt(blk.wConv[2 * d + dim]) +
            h3 * BigInt(blk.wConv[3 * d + dim]);
          convOut = clampI32(convAcc >> 10n, -resLim, resLim);
          chist[2 * d + dim] = Number(h2);
          chist[d + dim] = Number(h1);
          chist[dim] = Number(val);
        }
        const memBase = dim * shm;
        let acc = 0n;
        if (qkn) {
          for (let m = 0; m < shm; m++) {
            const x = BigInt(hmem[memBase + m]);
            dmArr[m] = q10Decay
              ? decayQ18Q10(x, decayQ10)
              : q18
                ? decayQ18(x, decay)
                : (x * decay) >> 8n;
          }
          let err = v0;
          if (memMode >= 2) {
            let vold = 0n;
            for (let m = 0; m < shm; m++) {
              vold += kSh[m] * dmArr[m];
            }
            err = clampBig(v0 - (vold >> hmShift), -2048n, 2048n);
          }
          for (let m = 0; m < shm; m++) {
            const next = q18
              ? clampBig(
                  dmArr[m] + ((betaQ8 * kSh[m] * err) >> 6n),
                  -HMEM_Q18_MAX,
                  HMEM_Q18_MAX
                )
              : clampBig(dmArr[m] + ((128n * kSh[m] * err) >> 14n), -16384n, 16384n);
            const nv = Number(next);
            hmem[memBase + m] = nv;
            headMemSq += nv * nv;
            acc += qSh[m] * next;
          }
          const readVal = acc >> hmShift;
          const mixOut = clampI32((readVal * BigInt(blk.wShOut[dim])) >> 10n, -resLim, resLim);
          state.carrier[dim] = clampI32(BigInt(state.normed[dim] + convOut + mixOut), -32767, 32767);
        } else {
          for (let m = 0; m < shm; m++) {
            const prev = BigInt(hmem[memBase + m]);
            if (isV7) {
              // UORL v7/v8 Bounded Shift-Only Gated Delta-Rule (zero divisions, bit-identical to Rust & CUDA!)
              const kv = kSh[m];
              const qv = qSh[m];
              const keep = 256n - (kv < 0n ? -kv : kv);
              const decayed = (prev * decay) >> 8n;
              const wr = (kv * v0) >> 6n;
              const next = clampBig(((decayed * keep) >> 8n) + wr, -16384n, 16384n);
              const nv = Number(next);
              hmem[memBase + m] = nv;
              headMemSq += nv * nv;
              acc += (qv * next) >> 12n;
            } else if (isV6) {
              // Legacy UORL v6 Gated Delta-Rule (Erase-Before-Write): bit-identical to Rust model.rs & CUDA!
              const decayed = (prev * decay) / 256n;
              const beta = kSh[m] < 0n ? -kSh[m] : kSh[m];
              const wr = (kSh[m] * val) / 16n;
              const next = clampBig((decayed * (256n - beta)) / 256n + wr, -16384n, 16384n);
              const nv = Number(next);
              hmem[memBase + m] = nv;
              headMemSq += nv * nv;
              acc += (qSh[m] * next) / 16384n;
            } else if (isV4) {
              const alpha = 256n - decay;
              const inp = (kSh[m] * val) >> 4n;
              const next = clampBig((prev * decay + inp * alpha) >> 8n, -32767n, 32767n);
              const nv = Number(next);
              hmem[memBase + m] = nv;
              headMemSq += nv * nv;
              acc += (qSh[m] * next) >> 12n;
            } else {
              const next = clampBig(((prev * decay) >> 8n) + ((kSh[m] * val) >> 8n), -32767n, 32767n);
              const nv = Number(next);
              hmem[memBase + m] = nv;
              headMemSq += nv * nv;
              acc += (qSh[m] * next) >> 8n;
            }
          }
          const mixLim = isV4 ? resLim : 4096;
          const mixOut = clampI32((acc * BigInt(blk.wShOut[dim])) >> 10n, -mixLim, mixLim);
          const baseVal = isV5 ? state.normed[dim] : state.carrier[dim];
          state.carrier[dim] = clampI32(BigInt(baseVal + convOut + mixOut), -32767, 32767);
        }
      }
      if (isLastBlock) {
        const memEntries = Math.max(1, dHead * shm);
        const rmsScale = q18 ? 65536 : 4096;
        state.lastHeadMemRms[h] = Math.min(1, Math.sqrt(headMemSq / memEntries) / rmsScale);
      }
    }

    if (model.s3Primary) {
      if (!state.s3PrimaryStates || state.s3PrimaryStates.length !== model.blocks.length) {
        state.s3PrimaryStates = Array.from({ length: model.blocks.length }, () =>
          createS3PrimaryBlockState(nh, dHead)
        );
      }
      const s3Tbl = getS3PrimaryTables();
      let wignerArg: { readonly relIdxLut: Uint8Array; readonly groupTablesQ10: Int16Array } | undefined;
      if (model.wignerD) {
        const wdTbl = getWignerDTables();
        const grpTbls = contractBlockGroupTablesQ10(
          model.wignerD,
          b,
          model.s3Primary.blocks[b].classTableQ10,
          wdTbl,
          s3Tbl.classOf
        );
        wignerArg = { relIdxLut: wdTbl.relIdxLut, groupTablesQ10: grpTbls };
      }
      s3PrimaryStepExact(
        model.s3Primary,
        b,
        s3Tbl,
        state.s3PrimaryStates[b],
        state.normed,
        state.qProj,
        state.vProj,
        state.carrier,
        wignerArg
      );
    }

    // Shared Always-On Expert + H4 120-Icosian Top-2 Routing (UORL v8 learned wGate or v2-v7 geometric H4)
    rmsNormQ8(state.carrier, state.normed, useReciprocalRms, isV4);
    if (isV4) {
      encodeInt4BitPlaneU32(state.normed, d, state.actPos, state.actNeg);
    }

    let eIds: [number, number];
    let eW: [number, number];
    if (isV8 && blk.wGate && blk.wGate.rows === ne) {
      const n = Math.max(2, Math.min(blk.wGate.rows, blk.routerBias.length));
      let best0 = 0;
      let best1 = 1;
      let s0 = -2147483648;
      let s1 = -2147483648;
      for (let e = 0; e < n; e++) {
        const raw = dotBitPlaneInt4RowU32(blk.wGate, e, state.actPos, state.actNeg);
        const sc =
          Number((BigInt(raw) * BigInt(blk.wGate.rowScaleQ15[e])) >> 8n) + blk.routerBias[e];
        if (sc > s0) {
          s1 = s0;
          best1 = best0;
          s0 = sc;
          best0 = e;
        } else if (sc > s1) {
          s1 = sc;
          best1 = e;
        }
      }
      if (best0 === best1) best1 = (best0 + 1) % n;
      const diff = clampBig(BigInt(s0) - BigInt(s1), 0n, 1024n);
      const w0 = 16384 + Number((diff * 14336n) >> 10n);
      eIds = [best0, best1];
      eW = [w0, Q15_ONE - w0];
    } else {
      const abs0 = ra < 0n ? -ra : ra;
      const abs1 = rb < 0n ? -rb : rb;
      const abs2 = rc < 0n ? -rc : rc;
      const abs3 = rd < 0n ? -rd : rd;
      const signBits =
        (r0 < 0 ? 1 : 0) | ((r1 < 0 ? 1 : 0) << 1) | ((r2 < 0 ? 1 : 0) << 2) | ((r3 < 0 ? 1 : 0) << 3);
      let dom = 0;
      let maxA = abs0;
      if (abs1 > maxA) {
        maxA = abs1;
        dom = 1;
      }
      if (abs2 > maxA) {
        maxA = abs2;
        dom = 2;
      }
      if (abs3 > maxA) {
        maxA = abs3;
        dom = 3;
      }

      const cl06 = state.cl06Frames[b];
      const base0 = (dom * 30 + (signBits ^ (radialShell & 15)) + cl06) % ne;
      const base1 = (base0 + 1 + ((cl06 * 7 + radialShell) % (ne - 1))) % ne;
      let sumA = abs0 + abs1 + abs2 + abs3;
      if (sumA < 1n) sumA = 1n;
      const baseW0 = clampI32((maxA * 24576n) / sumA + 8192n, 16384, 28672);

      let best0 = base0;
      let best1 = base1;
      let s0 = -2147483648;
      let s1 = -2147483648;
      for (let off = 0; off < 8; off++) {
        const eid = (base0 + off * 15) % ne;
        const gbonus = off === 0 ? 1024 : off === 1 ? 512 : 256 - off * 32;
        const sc = gbonus + blk.routerBias[eid];
        if (sc > s0) {
          s1 = s0;
          best1 = best0;
          s0 = sc;
          best0 = eid;
        } else if (sc > s1 && eid !== best0) {
          s1 = sc;
          best1 = eid;
        }
      }
      if (best0 === best1) best1 = (best0 + 1) % ne;
      const diff = Math.max(0, Math.min(4096, s0 - s1));
      const w0 = Math.max(16384, Math.min(28672, Math.trunc((baseW0 + (diff << 1)) / 2) + 8192));
      eIds = [best0, best1];
      eW = [w0, Q15_ONE - w0];
    }

    state.expertOut.fill(0);

    if (isV4) {
      const sInter = blk.sharedUp.rows;
      if (sInter > 0) {
        for (let r = 0; r < sInter; r++) {
          const raw = dotBitPlaneInt4RowU32(blk.sharedUp, r, state.actPos, state.actNeg);
          state.sharedHidden[r] =
            raw > 0
              ? clampI32((BigInt(raw) * BigInt(blk.sharedUp.rowScaleQ15[r])) >> 6n, 0, 4096)
              : 0;
        }
        encodeUint4BitPlaneU32(state.sharedHidden, sInter, state.shidPos);
        for (let i = 0; i < d; i++) {
          const raw = dotBitPlaneUint4RowU32(blk.sharedDown, i, state.shidPos);
          state.expertOut[i] += Number((BigInt(raw) * BigInt(blk.sharedDown.rowScaleQ15[i])) >> 8n);
        }
      }
      if (isV10 && model.v10Experts) {
        const v10Exp = model.v10Experts;
        const wc = v10Exp.weightCode ?? UORL_V10_WEIGHT_CODE_E8;
        const isHam2 = wc === UORL_V10_WEIGHT_CODE_HOPF2I_HAM2;
        const isTile4 = wc === UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4;
        for (let i = 0; i < d; i++) {
          const v = state.normed[i];
          const absV = v < 0 ? -v : v;
          const mag = Math.min(7, (absV * 3 + 128) >> 8);
          state.actI16[i] = v < 0 ? -mag : mag;
        }
        if (model.moe2i2i) {
          const actI32 = new Int32Array(d);
          for (let i = 0; i < d; i++) actI32[i] = state.actI16[i];
          moe2i2iStepRef(model.moe2i2i, b, v10Exp, model.tile4Codebooks, actI32, state.expertOut);
        } else {
          const useWasm = !isHam2 && !isTile4 && !forceScalarE8 && v10Exp.wasmEngine !== undefined;
          for (let k = 0; k < 2; k++) {
            const eid = eIds[k];
            const upOff = getV10MatrixGroupOffset(v10Exp, b, eid, false);
            const downOff = getV10MatrixGroupOffset(v10Exp, b, eid, true);
            if (isTile4 && model.tile4Codebooks) {
              tile4MatvecUpScalarI64(
                model.tile4Codebooks.upCbI8[b],
                v10Exp,
                upOff,
                expertInter,
                d,
                state.actI16,
                state.hidden
              );
            } else if (isHam2) {
              ham2MatvecUpScalarI64(v10Exp, upOff, expertInter, d, state.actI16, state.hidden);
            } else if (useWasm) {
              v10Exp.wasmEngine!.matvecUp(upOff, expertInter, d, state.actI16, state.hidden);
            } else {
              e8MatvecUpScalarI64(v10Exp, upOff, expertInter, d, state.actI16, state.hidden);
            }
            for (let r = 0; r < expertInter; r++) {
              const hv = state.hidden[r];
              state.hidI16[r] = hv > 0 ? Math.min(7, (hv * 3 + 128) >> 8) : 0;
            }
            if (isTile4 && model.tile4Codebooks) {
              tile4MatvecDownAccumScalarI64(
                model.tile4Codebooks.downCbI8[b],
                v10Exp,
                downOff,
                d,
                expertInter,
                state.hidI16,
                eW[k],
                state.expertOut
              );
            } else if (isHam2) {
              ham2MatvecDownAccumScalarI64(
                v10Exp,
                downOff,
                d,
                expertInter,
                state.hidI16,
                eW[k],
                state.expertOut
              );
            } else if (useWasm) {
              v10Exp.wasmEngine!.matvecDownAccum(
                downOff,
                d,
                expertInter,
                state.hidI16,
                eW[k],
                state.expertOut
              );
            } else {
              e8MatvecDownAccumScalarI64(
                v10Exp,
                downOff,
                d,
                expertInter,
                state.hidI16,
                eW[k],
                state.expertOut
              );
            }
          }
        }
      } else {
        for (let k = 0; k < 2; k++) {
          const eid = eIds[k];
          const wQ15 = BigInt(eW[k]);
          const up = blk.expertsUp[eid];
          const down = blk.expertsDown[eid];
          for (let r = 0; r < up.rows; r++) {
            const raw = dotBitPlaneInt4RowU32(up, r, state.actPos, state.actNeg);
            state.hidden[r] =
              raw > 0 ? clampI32((BigInt(raw) * BigInt(up.rowScaleQ15[r])) >> 6n, 0, 4096) : 0;
          }
          encodeUint4BitPlaneU32(state.hidden, up.rows, state.hidPos);
          for (let i = 0; i < down.rows; i++) {
            const raw = dotBitPlaneUint4RowU32(down, i, state.hidPos);
            const scaled = (BigInt(raw) * BigInt(down.rowScaleQ15[i])) >> 8n;
            state.expertOut[i] += Number((scaled * wQ15) >> 15n);
          }
        }
      }
    } else {
      encodeBitPlaneU32(state.normed, d, state.actPos, state.actNeg);
      const sInter = blk.sharedUp.rows;
      if (sInter > 0) {
        for (let r = 0; r < sInter; r++) {
          const raw = dotBitPlaneRowU32(blk.sharedUp, r, state.actPos, state.actNeg);
          state.sharedHidden[r] =
            raw > 0
              ? clampI32((BigInt(raw) * BigInt(blk.sharedUp.rowScaleQ15[r])) >> 8n, 0, 4096)
              : 0;
        }
        encodeBitPlaneU32(state.sharedHidden, sInter, state.shidPos, state.shidNeg);
        for (let i = 0; i < d; i++) {
          const raw = dotBitPlaneRowU32(blk.sharedDown, i, state.shidPos, state.shidNeg);
          state.expertOut[i] += Number((BigInt(raw) * BigInt(blk.sharedDown.rowScaleQ15[i])) >> 8n);
        }
      }
      for (let k = 0; k < 2; k++) {
        const eid = eIds[k];
        const wQ15 = BigInt(eW[k]);
        const up = blk.expertsUp[eid];
        const down = blk.expertsDown[eid];
        for (let r = 0; r < up.rows; r++) {
          const raw = dotBitPlaneRowU32(up, r, state.actPos, state.actNeg);
          state.hidden[r] =
            raw > 0 ? clampI32((BigInt(raw) * BigInt(up.rowScaleQ15[r])) >> 8n, 0, 4096) : 0;
        }
        encodeBitPlaneU32(state.hidden, up.rows, state.hidPos, state.hidNeg);
        for (let i = 0; i < down.rows; i++) {
          const raw = dotBitPlaneRowU32(down, i, state.hidPos, state.hidNeg);
          const scaled = (BigInt(raw) * BigInt(down.rowScaleQ15[i])) >> 8n;
          state.expertOut[i] += Number((scaled * wQ15) >> 15n);
        }
      }
    }

    for (let i = 0; i < d; i++) {
      const expVal = isV4 ? Math.max(-resLim, Math.min(resLim, state.expertOut[i])) : state.expertOut[i];
      const baseExp = isV5 ? state.normed[i] : state.carrier[i];
      state.carrier[i] = clampI32(BigInt(baseExp + expVal), -32767, 32767);
    }
  };

  const engT1 = state.engramPrevTok1;
  const engT2 = state.engramPrevTok2;
  const runEngramAfter = (b: number): void => {
    if (!model.engram) return;
    for (const site of model.engram.sites) {
      if (site.afterBlock === b) {
        engramSiteStepScalar(
          site,
          state.carrier,
          state.normed,
          state.actPos,
          state.actNeg,
          state.engramEBuf,
          engT2,
          engT1,
          tid
        );
      }
    }
  };
  if (model.stage3b) {
    const s3b = model.stage3b;
    for (let b = 0; b < s3b.nLow; b++) {
      runBlock(b);
      runEngramAfter(b);
    }
    for (let i = 0; i < d; i++) {
      state.s3bChunkAccum[i] += BigInt(state.carrier[i]);
    }
    if (state.s3bTokPos >= s3b.stride) {
      for (let i = 0; i < d; i++) {
        const inj = (BigInt(state.s3bPrevUp[i]) * BigInt(s3b.wUpInjQ10[i])) >> 10n;
        state.carrier[i] = clampI32(BigInt(state.carrier[i]) + inj, -32767, 32767);
      }
    }
    if (state.s3bTokPos % s3b.stride === s3b.stride - 1) {
      state.s3bScratch.set(state.carrier);
      const half = BigInt(s3b.stride >> 1);
      const sI = BigInt(s3b.stride);
      for (let i = 0; i < d; i++) {
        const sum = state.s3bChunkAccum[i];
        const q = sum >= 0n ? (sum + half) / sI : (sum - half) / sI;
        state.carrier[i] = clampI32(q, -32767, 32767);
        state.s3bChunkAccum[i] = 0n;
      }
      let cl06Frame = -1;
      if (model.stage3bCl06) {
        cl06Frame = selectCl06FrameExact(model.stage3bCl06.wFrameQ8, state.carrier);
        const rot = new Int32Array(d);
        applyCl06VecFwdI32(state.carrier, cl06Frame, rot);
        state.carrier.set(rot);
      }
      for (let b = s3b.nLow; b < s3b.nLow + s3b.nUp; b++) {
        runBlock(b);
      }
      if (cl06Frame >= 0) {
        const unrot = new Int32Array(d);
        applyCl06VecInvI32(state.carrier, cl06Frame, unrot);
        state.carrier.set(unrot);
      }
      state.s3bPrevUp.set(state.carrier);
      state.carrier.set(state.s3bScratch);
    }
    const postStart = s3b.nLow + s3b.nUp;
    if (model.stage3a) {
      const gQ8 = stage3aGateScoreRef(state.carrier, model.stage3a.wS3aQ8, model.stage3a.bS3aQ8);
      if (gQ8 > 0) {
        const pre = state.carrier.slice();
        for (let b = postStart; b < model.blocks.length; b++) {
          runBlock(b);
          runEngramAfter(b);
        }
        stage3aScatterBlendRef(pre, state.carrier, gQ8);
      }
    } else {
      for (let b = postStart; b < model.blocks.length; b++) {
        runBlock(b);
        runEngramAfter(b);
      }
    }
    state.s3bTokPos += 1;
  } else if (model.stage3a) {
    const s3a = model.stage3a;
    for (let b = 0; b < s3a.splitBlock; b++) {
      runBlock(b);
      runEngramAfter(b);
    }
    const gQ8 = stage3aGateScoreRef(state.carrier, s3a.wS3aQ8, s3a.bS3aQ8);
    if (gQ8 > 0) {
      const pre = state.carrier.slice();
      for (let b = s3a.splitBlock; b < model.blocks.length; b++) {
        runBlock(b);
        runEngramAfter(b);
      }
      stage3aScatterBlendRef(pre, state.carrier, gQ8);
    }
  } else {
    for (let b = 0; b < model.blocks.length; b++) {
      runBlock(b);
      runEngramAfter(b);
    }
  }
  state.engramPrevTok2 = state.engramPrevTok1;
  state.engramPrevTok1 = tid >>> 0;

  // Final RMSNorm + Readout
  rmsNormQ8(state.carrier, state.normed, useReciprocalRms, isV4);

  if (isV4) {
    encodeInt4BitPlaneU32(state.normed, d, state.actPos, state.actNeg);
    if (model.directReadout) {
      const planes = 3 * Math.ceil(d / 64) * 2;
      state.roPos.set(state.actPos.subarray(0, planes));
      state.roNeg.set(state.actNeg.subarray(0, planes));
    } else {
      for (let r = 0; r < roDim; r++) {
        const raw = dotBitPlaneInt4RowU32(model.roProj, r, state.actPos, state.actNeg);
        state.roVec[r] = clampI32(
          (BigInt(raw) * BigInt(model.roProj.rowScaleQ15[r])) >> 8n,
          -4096,
          4096
        );
      }
      rmsNormQ8(state.roVec, state.roNormed, true, true);
      encodeInt4BitPlaneU32(state.roNormed, roDim, state.roPos, state.roNeg);
    }

    if (model.csrReadout) {
      return csrArgmaxVocabRowsInt4Ref(
        model.csrReadout,
        model.vocabRows,
        model.vocabBiasQ8,
        state.roPos,
        state.roNeg
      ).bestTok;
    }

    let bestTok = 0;
    let bestLogit = -2147483648;
    for (let row = 0; row < vocab; row++) {
      const raw = dotBitPlaneInt4RowU32(model.vocabRows, row, state.roPos, state.roNeg);
      const logit =
        Number((BigInt(raw) * BigInt(model.vocabRows.rowScaleQ15[row])) >> 8n) +
        model.vocabBiasQ8[row];
      if (logit > bestLogit) {
        bestLogit = logit;
        bestTok = row;
      }
    }
    return bestTok;
  }

  // Legacy UORL v2/v3 256-cell E8 CSR Two-Stage Readout
  encodeBitPlaneU32(state.normed, d, state.actPos, state.actNeg);

  let topC0 = 0;
  let topC1 = 1;
  let sc0 = -2147483648;
  let sc1 = -2147483648;
  for (let c = 0; c < E8_CELLS; c++) {
    const raw = dotBitPlaneRowU32(model.cellCentroids, c, state.actPos, state.actNeg);
    const sc =
      Number((BigInt(raw) * BigInt(model.cellCentroids.rowScaleQ15[c])) >> 8n) +
      model.cellBiasQ8[c];
    if (sc > sc0) {
      sc1 = sc0;
      topC1 = topC0;
      sc0 = sc;
      topC0 = c;
    } else if (sc > sc1) {
      sc1 = sc;
      topC1 = c;
    }
  }

  const tokensPerCell = Math.trunc(vocab / E8_CELLS);
  let bestTok = 0;
  let bestLogit = -2147483648;
  for (const cellIdx of [topC0, topC1]) {
    const rowBase = cellIdx * tokensPerCell;
    for (let local = 0; local < tokensPerCell; local++) {
      const row = rowBase + local;
      const raw = dotBitPlaneRowU32(model.vocabRows, row, state.actPos, state.actNeg);
      const logit =
        Number((BigInt(raw) * BigInt(model.vocabRows.rowScaleQ15[row])) >> 8n) +
        model.vocabBiasQ8[row];
      if (logit > bestLogit) {
        bestLogit = logit;
        bestTok = row;
      }
    }
  }
  return bestTok;
}

export function draftMtpTokensUorlV2(
  model: UorlV2Model,
  state: UorlV2RuntimeState,
  forceScalar = false
): number[] {
  if (!model.mtp) return [];
  if (!forceScalar && model.fullWasmEngine) {
    return model.fullWasmEngine.draftMtpFromCurrentState();
  }
  return mtpDraftTokensRef(
    model.mtp,
    state.actPos,
    state.actNeg,
    model.vocabRows,
    model.vocabBiasQ8,
    model.csrReadout
  );
}

/**
 * Bit-exact speculative drafter + verifier step using either WASM SIMD128 or scalar BigInt.
 * Guaranteed 100% token-for-token identical to sequential `forwardStepExactUorlV2`.
 */
export function speculativeVerifyStepUorlV2(
  model: UorlV2Model,
  state: UorlV2RuntimeState,
  inputTok: number,
  speakerIsAssistant = false,
  forceScalar = false
): { emitted: number[]; accepted: number } {
  return speculativeVerifyStepRef(
    (tok) => forwardStepExactUorlV2(model, state, tok, speakerIsAssistant, forceScalar),
    () => draftMtpTokensUorlV2(model, state, forceScalar),
    inputTok
  );
}

/**
 * Verifies a loaded `.uor-lut` file directly on browser CPU:
 * 1. Computes the exact 32-token parity probe and compares against `header.parityChecksum`
 * 2. Measures real browser CPU tok/s (zero WebGPU, zero server streaming)
 */
export function verifyLoadedUorlV2Model(
  model: UorlV2Model,
  fileName: string
): UorlV2VerificationReport {
  const { header } = model;
  const state = new UorlV2RuntimeState(header);
  const tLen = 32;
  const sampleTokenIds: number[] = [];

  let checksum =
    header.version === UORL_V10_VERSION
      ? UORL_V10_PARITY_SEED
      : header.version >= UORL_V8_VERSION
        ? 0x554f_524c_0008_0000n
        : header.version >= UORL_V7_VERSION
          ? 0x554f_524c_0007_0000n
          : header.version >= UORL_V6_VERSION
            ? 0x554f_524c_0006_0000n
            : header.version >= UORL_V5_VERSION
              ? 0x554f_524c_0005_0000n
              : header.version >= UORL_V4_VERSION
                ? 0x554f_524c_0004_0000n
                : 0x554f_524c_0002_0000n;
  const t0 = performance.now();
  for (let t = 0; t < tLen; t++) {
    const tok = (t * 173 + 29) % header.vocabSize;
    const pred = forwardStepExactUorlV2(model, state, tok, (t & 1) === 1);
    sampleTokenIds.push(pred);
    checksum = (checksum * 6364136223846793005n + BigInt(pred)) & MASK_U64;
  }
  const elapsedMs = Math.max(0.01, performance.now() - t0);
  const tps = Math.round((tLen * 1000) / elapsedMs);
  const usPerTok = Number(((elapsedMs * 1000) / tLen).toFixed(1));
  const computedParityHex = `0x${checksum.toString(16).padStart(16, '0')}`;

  return {
    fileName,
    fileMb: Number((model.fileBytes / (1024 * 1024)).toFixed(2)),
    tierLabel:
      header.numBlocks >= 12
        ? 'uor-hopf-6m'
        : header.dModel >= 512
          ? 'uor-hopf-1.5m'
          : 'uor-hopf-256k',
    header,
    computedParityHex,
    parityMatchesGpuHeader:
      header.parityChecksum === 0n || checksum === header.parityChecksum,
    browserCpuTokensPerSec: tps,
    latencyUsPerToken: usPerTok,
    sampleTokenIds: sampleTokenIds.slice(0, 12),
  };
}

/**
 * Pure-integer UORL v4 step with frequency repetition penalty (bit-exact with Rust
 * `forward_step_with_rep_penalty` so Studio's browser CPU runner produces clean non-looping text!).
 */
export function forwardStepWithRepPenaltyUorlV2(
  model: UorlV2Model,
  state: UorlV2RuntimeState,
  tokenId: number,
  speakerIsAssistant: boolean,
  recentTokens: number[],
  penaltyQ8 = 48,
  forceScalar = false
): number {
  if (!forceScalar && model.fullWasmEngine) {
    return model.fullWasmEngine.forwardStepWithRepPenalty(state, tokenId, recentTokens, penaltyQ8);
  }
  const { version, vocabSize: vocab } = model.header;
  // Run exact backbone + readout preparation by calling forwardStepExactUorlV2 when no penalty or legacy
  const greedyPred = forwardStepExactUorlV2(
    model,
    state,
    tokenId,
    speakerIsAssistant,
    forceScalar
  );
  if (version < UORL_V4_VERSION || penaltyQ8 <= 0 || recentTokens.length === 0) {
    return greedyPred;
  }

  // state.roPos / state.roNeg already hold the exact post-backbone INT4 readout planes!
  const occMap = new Map<number, number>();
  for (let i = 0; i < recentTokens.length; i++) {
    const t = recentTokens[i];
    occMap.set(t, (occMap.get(t) ?? 0) + 1);
  }

  if (model.csrReadout) {
    return csrArgmaxVocabRowsInt4Ref(
      model.csrReadout,
      model.vocabRows,
      model.vocabBiasQ8,
      state.roPos,
      state.roNeg,
      null,
      occMap,
      penaltyQ8
    ).bestTok;
  }

  let bestTok = 0;
  let bestLogit = -2147483648;
  for (let row = 0; row < vocab; row++) {
    const raw = dotBitPlaneInt4RowU32(model.vocabRows, row, state.roPos, state.roNeg);
    let logit =
      Number((BigInt(raw) * BigInt(model.vocabRows.rowScaleQ15[row])) >> 8n) +
      model.vocabBiasQ8[row];
    const occ = occMap.get(row) ?? 0;
    if (occ > 0) {
      logit -= occ * penaltyQ8;
    }
    if (logit > bestLogit) {
      bestLogit = logit;
      bestTok = row;
    }
  }
  return bestTok;
}

export interface SimpleHfBpeTokenizer {
  idToToken: string[];
  tokenToId: Map<string, number>;
  vocabSize: number;
}

function buildGpt2ByteMaps(): { byteToChar: string[]; charToByte: Map<string, number> } {
  const bs: number[] = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const byteToChar = new Array<string>(256).fill('');
  const charToByte = new Map<string, number>();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const GPT2_BYTE_MAPS = buildGpt2ByteMaps();

/** Parses a HuggingFace `tokenizer.json` (GPT-2 byte-level BPE) for local browser encode/decode. */
export function parseHfTokenizerJson(jsonText: string, vocabLimit?: number): SimpleHfBpeTokenizer {
  const parsed = JSON.parse(jsonText) as {
    model?: { vocab?: Record<string, number> };
    added_tokens?: Array<{ id?: number; content?: string }>;
  };
  const vocabObj = parsed?.model?.vocab ?? {};
  let maxId = 0;
  for (const id of Object.values(vocabObj)) {
    if (typeof id === 'number' && id > maxId) maxId = id;
  }
  const size = vocabLimit ? Math.max(vocabLimit, maxId + 1) : maxId + 1;
  const idToToken = new Array<string>(size).fill('');
  const tokenToId = new Map<string, number>();
  for (const [tok, id] of Object.entries(vocabObj)) {
    if (id >= 0 && id < size) {
      idToToken[id] = tok;
      tokenToId.set(tok, id);
    }
  }
  if (Array.isArray(parsed.added_tokens)) {
    for (const at of parsed.added_tokens) {
      if (typeof at.id === 'number' && typeof at.content === 'string' && at.id >= 0 && at.id < size) {
        idToToken[at.id] = at.content;
        tokenToId.set(at.content, at.id);
      }
    }
  }
  return { idToToken, tokenToId, vocabSize: size };
}

export function encodeTextGreedyHfBpe(tok: SimpleHfBpeTokenizer, text: string): number[] {
  const utf8 = new TextEncoder().encode(text);
  let mapped = '';
  for (let i = 0; i < utf8.length; i++) {
    mapped += GPT2_BYTE_MAPS.byteToChar[utf8[i]];
  }
  const ids: number[] = [];
  let pos = 0;
  while (pos < mapped.length) {
    let matchedId: number | undefined;
    let matchedLen = 0;
    const maxTry = Math.min(24, mapped.length - pos);
    for (let len = maxTry; len >= 1; len--) {
      const sub = mapped.slice(pos, pos + len);
      const id = tok.tokenToId.get(sub);
      if (id !== undefined) {
        matchedId = id;
        matchedLen = len;
        break;
      }
    }
    if (matchedId !== undefined) {
      ids.push(matchedId);
      pos += matchedLen;
    } else {
      ids.push(0);
      pos += 1;
    }
  }
  return ids;
}

export function decodeIdsHfBpe(tok: SimpleHfBpeTokenizer, ids: number[]): string {
  const bytes: number[] = [];
  for (let i = 0; i < ids.length; i++) {
    const piece = tok.idToToken[ids[i]] ?? '';
    for (const ch of piece) {
      const b = GPT2_BYTE_MAPS.charToByte.get(ch);
      if (b !== undefined) {
        bytes.push(b);
      } else {
        const enc = new TextEncoder().encode(ch);
        for (let k = 0; k < enc.length; k++) bytes.push(enc[k]);
      }
    }
  }
  return new TextDecoder('utf-8', { fatal: false }).decode(new Uint8Array(bytes));
}

export interface UorlLocalGenResult {
  tokenIds: number[];
  decodedText: string;
  tokensPerSec: number;
  elapsedMs: number;
}

export function generateWithUorlV2Model(
  model: UorlV2Model,
  promptTokenIds: number[],
  maxNewTokens: number,
  penaltyQ8 = 48,
  tokenizer: SimpleHfBpeTokenizer | null = null
): UorlLocalGenResult {
  const state = new UorlV2RuntimeState(model.header);
  const recent: number[] = [];
  const seeds = promptTokenIds.length > 0 ? promptTokenIds : [1 % model.header.vocabSize];
  let nextTok = seeds[0];
  for (let i = 0; i < seeds.length; i++) {
    nextTok = forwardStepExactUorlV2(model, state, seeds[i], false);
    recent.push(seeds[i]);
  }
  const outIds: number[] = [];
  const t0 = performance.now();
  for (let i = 0; i < maxNewTokens; i++) {
    outIds.push(nextTok);
    recent.push(nextTok);
    const win = recent.slice(Math.max(0, recent.length - 24));
    nextTok = forwardStepWithRepPenaltyUorlV2(model, state, nextTok, true, win, penaltyQ8);
  }
  const elapsedMs = Math.max(0.1, performance.now() - t0);
  const decodedText = tokenizer
    ? decodeIdsHfBpe(tokenizer, outIds)
    : outIds.join(' ');
  return {
    tokenIds: outIds,
    decodedText,
    tokensPerSec: Math.round((outIds.length * 1000) / elapsedMs),
    elapsedMs: Number(elapsedMs.toFixed(1)),
  };
}

