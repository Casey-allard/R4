/**
 * Browser- & Node-compatible Pure-Integer Zero-FP All-Core WASM SIMD128 Engine
 * for `UORL-H v2` (`.uorlh2`) multi-tiered spherical-harmonic models.
 *
 * Ported byte-for-byte from audited TG1-C (`scripts/lane2/tg1b_wasm_multicore.mjs`,
 * commit `57f433b12`, SHA-256 `4ec9c24e...`).
 *   - ZERO Node-only imports (runs cleanly in Browser Web Workers and Node).
 *   - ZERO floating-point WASM opcodes (`fp_opcodes === 0`, audited at init).
 *   - Exact bit-for-bit parity: CUDA GPU == Host C++ CPU == Browser WASM SIMD128.
 *   - Supports COOP/COEP `SharedArrayBuffer` multi-core slice workers with
 *     graceful single-core fallback when `crossOriginIsolated === false`.
 */

export interface Uorlh2Header {
  readonly actPlanes: number;
  readonly actRmsMult: number;
  readonly shEmb: number;
  readonly shPRo: number;
  readonly shWRo: number;
  readonly shPqCent: number;
  readonly shBlk: number[][];
  readonly shCl: number[];
  readonly shMoeP: number[];
  readonly shMoeK1: number[];
  readonly shMoeK2: number[];
  readonly shMoeU: number[];
  readonly shMoeV: number[];
  readonly shMoeAl: number[];
  readonly shMtpA: number[];
  readonly shMtpB: number[];
  readonly offTables: number;
  readonly offEmb2p: number;
  readonly offReadout: number;
  readonly offBlocks: number;
  readonly offClRtrs: number;
  readonly offMoes: number;
  readonly offMtps: number;
  readonly offMisc: number;
  readonly totalBytes: number;
  readonly fnv2i: bigint;
  readonly fnvCl06: bigint;
  readonly fnvSig: bigint;
  readonly bvShift: number;
  readonly nMtp: number;
  readonly mtpR: number;
}

interface Uorlh2BlkPtrs {
  wq: number; wk: number; wv: number; wo: number; wg: number; wu: number; wd: number;
  ln1: number; ln2: number; cEff: number; qs: number; kuraK: number; gamV11f: number;
}
interface Uorlh2ClPtrs { W: number; bias: number; }
interface Uorlh2MoePtrs {
  ln: number; P: number; K1: number; K2: number; U: number; V: number;
  alpha: number; gateSc: number; b1: number; b2: number;
}
interface Uorlh2MtpPtrs { A: number; B: number; sc: number; }
interface Uorlh2Pointers {
  za2i: number; zb2i: number; coset2i: number; rel2i: number;
  clPerm: number; clSign: number; clInv: number; sigLut: number;
  emb2p: number; pRo: number; wRo: number; pqCodes: number; pqCent: number; pqCentSc: number;
  hbar: number; bvocab: number; blk: Uorlh2BlkPtrs[]; clr: Uorlh2ClPtrs[];
  moe: Uorlh2MoePtrs[]; mtp: Uorlh2MtpPtrs[];
  wUpInj: number; lnOut: number; scOut: number; bOut: number;
}

export interface Uorlh2WasmExports {
  matvec_1p_batch: (...args: number[]) => void;
  matvec_2p_batch: (...args: number[]) => void;
  moe_v_apply_batch: (...args: number[]) => void;
  pq_scan_tiles_topm: (...args: number[]) => number;
  stage2_2p_batch: (...args: number[]) => void;
  rmsnorm_q12: (...args: number[]) => void;
  quant_act_planes: (...args: number[]) => number;
  blk_attn_fused: (...args: number[]) => void;
  rotor_step: (...args: number[]) => void;
  emb_gather_2p: (...args: number[]) => void;
  relu2_gate: (...args: number[]) => void;
  vec_add: (...args: number[]) => void;
  pool_inj: (...args: number[]) => void;
  final_center: (...args: number[]) => void;
  moe_h_sc: (...args: number[]) => void;
  pq_lut_build_i8: (...args: number[]) => number;
  cl_perm_apply: (...args: number[]) => void;
  cl_blend: (...args: number[]) => void;
  pool_fin: (...args: number[]) => void;
  merge_heaps: (...args: number[]) => void;
  matvec_1p_bN: (...args: number[]) => void;
  matvec_2p_bN: (...args: number[]) => void;
  pq_scan_tiles_bN: (...args: number[]) => void;
  relu2_q12: (...args: number[]) => void;
  mtp_res_hc: (...args: number[]) => void;
  pool_inj_nomut: (...args: number[]) => void;
}

export interface Uorlh2StepResult {
  readonly bestT: number;
  readonly bestL: number;
  readonly top128Fnv: bigint;
  readonly clTrace: number[] | null;
  readonly moeTrace: number[] | null;
}

export interface Uorlh2BenchResult {
  readonly tokPerSec: number;
  readonly usPerTok: number;
  readonly workers: number;
  readonly fpOpcodes: number;
  readonly dramBytesPerTok: number;
}

export const MAGIC_UORLH2 = 0x32484c55;
export const VER_UORLH2 = 1;
const D = 2048;
const V32 = 32768;
const TILES = V32 / 16; // 2048
const RO_DIM = 512;
const PQ_B = 128;
const PQ_K = 16;
const PQ_M = 128;
const PQ_SUB = 4;
const R_ATTN = 512;
const H_S3 = 16;
const HD = 32;
const S_INTER = 512;
const N_PHYS_BLK = 5;
const N_UP_M = 4;
const CHUNK_S = 16;
const S3_WIN = 64;
const N_CL = 64;
const N_MOE_B = 5;
const N_2I = 120;
const R_PK = 128;
const R_PK2 = 64;
const R_E = 32;
const K_MOE = 2;
const N_MTP = 3;
const MTP_R = 512;
const Q12 = 4096;
const Q15_UNIT = 32767;
const NE_2I2I = N_2I * N_2I;

const row1pB = (c: number): number => (c >> 2) + 2;
const mat1pB = (r: number, c: number): number => r * row1pB(c);
const row2pB = (c: number): number => (c >> 1) + 2;
const mat2pB = (r: number, c: number): number => r * row2pB(c);

// FNV-1a 64-bit helpers (only used for header check & parity verification, NEVER in decode hot loop)
const FNV_OFFSET = 14695981039346656037n;
const FNV_PRIME = 1099511628211n;
const MASK64 = 0xffffffffffffffffn;
function fnv1aBytes(u8: Uint8Array, off: number, len: number, h: bigint = FNV_OFFSET): bigint {
  for (let i = 0; i < len; i++) {
    h ^= BigInt(u8[off + i]);
    h = (h * FNV_PRIME) & MASK64;
  }
  return h;
}
function fnv1aU32Step(h: bigint, v: number): bigint {
  const u = v >>> 0;
  for (let k = 0; k < 4; k++) {
    h ^= BigInt((u >>> (k * 8)) & 0xff);
    h = (h * FNV_PRIME) & MASK64;
  }
  return h;
}
const hex64 = (v: bigint): string => '0x' + v.toString(16).padStart(16, '0');

// -----------------------------------------------------------------------------
// Minimal Zero-Dependency WASM SIMD128 Binary Assembler + FP Opcode Scanner
// -----------------------------------------------------------------------------
function uleb(n: number): number[] {
  const out = [];
  let v = n >>> 0;
  do { let b = v & 0x7f; v >>>= 7; if (v !== 0) b |= 0x80; out.push(b); } while (v !== 0);
  return out;
}
function sleb(n: number | bigint): number[] {
  const out = [];
  let v = BigInt(n), more = true;
  while (more) {
    let b = Number(v & 0x7fn); v >>= 7n;
    if ((v === 0n && (b & 0x40) === 0) || (v === -1n && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
  return out;
}
const vec = (items: (number | number[])[]): number[] => [...uleb(items.length), ...items.flat()];
const sec = (id: number, bytes: number[]): number[] => [id, ...uleb(bytes.length), ...bytes];
const encStr = (s: string): number[] => { const b = [...new TextEncoder().encode(s)]; return [...uleb(b.length), ...b]; };

const I32 = 0x7f, I64 = 0x7e, V128 = 0x7b, VOID = 0x40;
const lGet = (i: number): number[] => [0x20, ...uleb(i)], lSet = (i: number): number[] => [0x21, ...uleb(i)], lTee = (i: number): number[] => [0x22, ...uleb(i)];
const i32C = (v: number): number[] => [0x41, ...sleb(v)], i64C = (v: number | bigint): number[] => [0x42, ...sleb(v)];
const i32Load = (o = 0, a = 2) => [0x28, a, ...uleb(o)];
const i32Load8S = (o = 0) => [0x2c, 0, ...uleb(o)], i32Load8U = (o = 0) => [0x2d, 0, ...uleb(o)];
const i32Load16S = (o = 0) => [0x2e, 1, ...uleb(o)], i32Load16U = (o = 0) => [0x2f, 1, ...uleb(o)];
const i64Load = (o = 0, a = 3) => [0x29, a, ...uleb(o)];
const i64Load8S = (o = 0) => [0x30, 0, ...uleb(o)];
const i64Load16S = (o = 0) => [0x32, 1, ...uleb(o)], i64Load16U = (o = 0) => [0x33, 1, ...uleb(o)];
const i64Load32S = (o = 0) => [0x34, 2, ...uleb(o)];
const i32Store = (o = 0, a = 2) => [0x36, a, ...uleb(o)], i64Store = (o = 0, a = 3) => [0x37, a, ...uleb(o)];
const i32Store8 = (o = 0) => [0x3a, 0, ...uleb(o)];
const i32Eqz = () => [0x45], i32Eq = () => [0x46];
const i32LtS = () => [0x48], i32GtS = () => [0x4a], i32LeS = () => [0x4c], i32GeS = () => [0x4e];
const i64Eqz = () => [0x50], i64LtS = () => [0x53], i64GtS = () => [0x55], i64GtU = () => [0x56], i64GeU = () => [0x5a];
const i32Add = () => [0x6a], i32Sub = () => [0x6b], i32Mul = () => [0x6c];
const i32And = () => [0x71], i32Or = () => [0x72], i32Xor = () => [0x73];
const i32Shl = () => [0x74], i32ShrS = () => [0x75], i32ShrU = () => [0x76], i32Popcnt = () => [0x69];
const i64Clz = () => [0x79];
const i64Add = () => [0x7c], i64Sub = () => [0x7d], i64Mul = () => [0x7e];
const i64DivS = () => [0x7f], i64DivU = () => [0x80];
const i64Xor = () => [0x85];
const i64Shl = () => [0x86], i64ShrS = () => [0x87], i64ShrU = () => [0x88];
const i32WrapI64 = () => [0xa7], i64ExtI32S = () => [0xac], i64ExtI32U = () => [0xad];
const select = () => [0x1b];
const call = (idx: number): number[] => [0x10, ...uleb(idx)];
const br = (d: number): number[] => [0x0c, ...uleb(d)], brIf = (d: number): number[] => [0x0d, ...uleb(d)];
const ret = () => [0x0f], end = () => [0x0b];
const blk = (t = VOID) => [0x02, t], loop = (t = VOID) => [0x03, t];
const iff = (t = VOID) => [0x04, t], els = () => [0x05];

const simd = (op: number): number[] => [0xfd, ...uleb(op)];
const v128Load = (o = 0, a = 0) => [...simd(0x00), a, ...uleb(o)];
const v128Store = (o = 0, a = 0) => [...simd(0x0b), a, ...uleb(o)];
const i8x16Swizzle = () => simd(0x0e);
const i8x16Splat = () => simd(0x0f);
const i16x8Splat = () => simd(0x10);
const i32x4Extract = (l: number): number[] => [...simd(0x1b), l];
const i16x8GeS = () => simd(0x35);
const v128And = () => simd(0x4e), v128Or = () => simd(0x50);
const i8x16Popcnt = () => simd(0x62), i8x16ShrU = () => simd(0x6d);
const i8x16Add = () => simd(0x6e), i8x16Sub = () => simd(0x71);
const i16x8ExtAddS = () => simd(0x7c), i32x4ExtAddS = () => simd(0x7e);
const i16x8Bitmask = () => simd(0x84);
const i16x8ExtendLowS = () => simd(0x87), i16x8ExtendHighS = () => simd(0x88);
const i16x8Add = () => simd(0x8e), i32x4Add = () => simd(0xae);

export function countFpOpcodes(codeBytes: Uint8Array): number {
  let count = 0, i = 0;
  const rdUleb = () => {
    let r = 0, s = 0;
    while (i < codeBytes.length) { const b = codeBytes[i++]; r |= (b & 0x7f) << s; if (!(b & 0x80)) break; s += 7; }
    return r;
  };
  const nFuncs = rdUleb();
  for (let f = 0; f < nFuncs; f++) {
    const bodyLen = rdUleb(), fnEnd = i + bodyLen, nLoc = rdUleb();
    for (let l = 0; l < nLoc; l++) { rdUleb(); i++; }
    while (i < fnEnd) {
      const op = codeBytes[i++];
      if (op === 0xfd) {
        const sub = rdUleb();
        if (sub >= 0x41 && sub <= 0x4c) count++;
        if (sub >= 0xe0) count++;
        if (sub === 0x13 || sub === 0x14 || sub === 0x1f || sub === 0x20 || sub === 0x21 || sub === 0x22) count++;
        if (sub === 0x5e || sub === 0x5f || (sub >= 0x67 && sub <= 0x6a) || sub === 0x74 || sub === 0x75 || sub === 0x7a || sub === 0x94) count++;
        if (sub === 0x00 || sub === 0x0b || sub === 0x5c || sub === 0x5d) { rdUleb(); rdUleb(); }
        else if (sub === 0x0c || sub === 0x0d) { i += 16; }
        else if (sub >= 0x54 && sub <= 0x5b) { rdUleb(); rdUleb(); i++; }
        else if (sub === 0x1b || (sub >= 0x15 && sub <= 0x22)) { i++; }
      } else if (op === 0xfc) {
        const sub = rdUleb();
        if (sub <= 7) count++;
        if (sub === 8 || sub === 10 || sub === 12 || sub === 14) { rdUleb(); rdUleb(); }
        else if (sub === 9 || sub === 11 || sub === 13) { rdUleb(); }
      } else if (op === 0xfe) {
        const sub = rdUleb();
        if (sub === 0x03) { i++; }
        else if (sub !== 0x17) { rdUleb(); rdUleb(); }
      } else if (op === 0x43) { i += 4; count++; }
      else if (op === 0x44) { i += 8; count++; }
      else if ((op >= 0x2a && op <= 0x2b) || (op >= 0x38 && op <= 0x39)) { count++; rdUleb(); rdUleb(); }
      else if ((op >= 0x5b && op <= 0x66) || (op >= 0x8b && op <= 0xa6) || (op >= 0xa8 && op <= 0xab) || (op >= 0xae && op <= 0xbf)) count++;
      else if (op === 0x28 || op === 0x29 || (op >= 0x2c && op <= 0x37) || (op >= 0x3a && op <= 0x3e)) { rdUleb(); rdUleb(); }
      else if (op === 0x41 || op === 0x42) { while (i < fnEnd && (codeBytes[i++] & 0x80)) {} }
      else if (op === 0x20 || op === 0x21 || op === 0x22 || op === 0x23 || op === 0x24 || op === 0x0c || op === 0x0d || op === 0x10) { rdUleb(); }
      else if (op === 0x02 || op === 0x03 || op === 0x04) { i++; }
    }
    i = fnEnd;
  }
  return count;
}

// Fixed worker-safe scratch regions (never collide with OFF_STATE or OFF_MODEL)
const SCR_HEAD_BASE = 262144; // 16 heads * 1024 B = 16 KB (ends 278,528)
const SCR_ROTOR = 278528;     // 256 B (ends 278,784)
const SCR_TF_I64 = 279040;    // PQ_B*PQ_K*8 = 16 KB (ends 295,424)
const OFF_STATE = 327680;     // 320 KB (state size = 1,189,120 B -> ends 1,516,800 < 2 MiB)
const OFF_B4 = 2 * 1024 * 1024;
const OFF_MODEL = 4 * 1024 * 1024;

// -----------------------------------------------------------------------------
// Build Complete Zero-FP WASM SIMD128 Module (ALL math inside WASM, ZERO JS BigInt!)
// -----------------------------------------------------------------------------
export function buildUorlh2WasmModule(memPages: number, shared = true): { wasm: Uint8Array; fpCount: number } {
  const R_STRIDE_1P_D = row1pB(D);
  const types = vec([
    [0x60, ...vec([I64]), ...vec([I64])], // 0: isqrt64
    [0x60, ...vec([I64, I32]), ...vec([I64])], // 1: shl_or_asr
    [0x60, ...vec([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32]), ...vec([])], // 2: matvec_1p/2p
    [0x60, ...vec([I32, I32, I32, I32, I32, I32, I32, I32, I32]), ...vec([])], // 3: moe_v_apply_batch
    [0x60, ...vec([I32, I32, I32, I32, I32, I32, I32, I32, I32]), ...vec([I32])], // 4: pq_scan_tiles_topm
    [0x60, ...vec([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32]), ...vec([])], // 5: stage2_2p_batch
    [0x60, ...vec([I32, I32, I32, I32]), ...vec([])], // 6: rmsnorm_q12 / emb_gather / relu2_gate / rotor_step / vec_add / pool_fin
    [0x60, ...vec([I32, I32, I32, I32, I32, I32, I32]), ...vec([I32])], // 7: quant_act_planes
    [0x60, ...vec([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32]), ...vec([])], // 8: blk_attn_fused
    [0x60, ...vec([I32, I32, I32, I32, I32, I32]), ...vec([])], // 9: encode_2i_block / pool_inj / final_center
    [0x60, ...vec([I32, I32, I32, I32, I32, I32, I32]), ...vec([])], // 10: moe_h_sc
    [0x60, ...vec([I32, I32, I32, I32, I32, I32, I32, I32]), ...vec([I32])], // 11: pq_lut_build_i8
    [0x60, ...vec([I32, I32, I32, I32, I32, I32, I32, I32]), ...vec([])], // 12: cl_perm_apply
    [0x60, ...vec([I32, I32, I32, I32, I32]), ...vec([])], // 13: cl_blend
    [0x60, ...vec([I32, I32, I32]), ...vec([])], // 14: pool_fin / relu2_q12
    [0x60, ...vec([I32, I32, I32, I32, I32, I32]), ...vec([])], // 15: merge_heaps
    [0x60, ...vec([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32]), ...vec([])], // 16: matvec_1p/2p_bN
    [0x60, ...vec([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32]), ...vec([])], // 17: pq_scan_tiles_bN
  ]);
  const imports = vec([[...encStr('env'), ...encStr('mem'), 0x02, shared ? 0x03 : 0x01, ...uleb(memPages), ...uleb(memPages)]]);
  const funcs = vec([
    [0], [1], [2], [2], [3], [4], [5], [6], [7], [8], [9], [6],
    [6], [6], [6], [9], [9], [10], [11], [12], [13], [14], [15],
    [16], [16], [17], [14], [13], [13],
  ]);
  const exports = vec([
    [...encStr('matvec_1p_batch'), 0, 2],
    [...encStr('matvec_2p_batch'), 0, 3],
    [...encStr('moe_v_apply_batch'), 0, 4],
    [...encStr('pq_scan_tiles_topm'), 0, 5],
    [...encStr('stage2_2p_batch'), 0, 6],
    [...encStr('rmsnorm_q12'), 0, 7],
    [...encStr('quant_act_planes'), 0, 8],
    [...encStr('blk_attn_fused'), 0, 9],
    [...encStr('rotor_step'), 0, 11],
    [...encStr('emb_gather_2p'), 0, 12],
    [...encStr('relu2_gate'), 0, 13],
    [...encStr('vec_add'), 0, 14],
    [...encStr('pool_inj'), 0, 15],
    [...encStr('final_center'), 0, 16],
    [...encStr('moe_h_sc'), 0, 17],
    [...encStr('pq_lut_build_i8'), 0, 18],
    [...encStr('cl_perm_apply'), 0, 19],
    [...encStr('cl_blend'), 0, 20],
    [...encStr('pool_fin'), 0, 21],
    [...encStr('merge_heaps'), 0, 22],
    [...encStr('matvec_1p_bN'), 0, 23],
    [...encStr('matvec_2p_bN'), 0, 24],
    [...encStr('pq_scan_tiles_bN'), 0, 25],
    [...encStr('relu2_q12'), 0, 26],
    [...encStr('mtp_res_hc'), 0, 27],
    [...encStr('pool_inj_nomut'), 0, 28],
  ]);

  // f0: isqrt64
  const f0 = [
    ...vec([[2, I64]]),
    ...lGet(0), ...i64C(1), ...i64GtU(), ...iff(),
      ...i64C(1n << 62n), ...lSet(1),
      ...loop(), ...lGet(1), ...lGet(0), ...i64GtU(), ...iff(), ...lGet(1), ...i64C(2), ...i64ShrU(), ...lSet(1), ...br(1), ...end(), ...end(),
      ...loop(), ...lGet(1), ...i64Eqz(), ...iff(), ...lGet(2), ...ret(), ...end(),
        ...lGet(0), ...lGet(2), ...lGet(1), ...i64Add(), ...i64GeU(), ...iff(),
          ...lGet(0), ...lGet(2), ...lGet(1), ...i64Add(), ...i64Sub(), ...lSet(0),
          ...lGet(2), ...i64C(1), ...i64ShrU(), ...lGet(1), ...i64Add(), ...lSet(2),
        ...els(), ...lGet(2), ...i64C(1), ...i64ShrU(), ...lSet(2), ...end(),
        ...lGet(1), ...i64C(2), ...i64ShrU(), ...lSet(1), ...br(0),
      ...end(),
      ...lGet(2), ...ret(),
    ...end(),
    ...lGet(0), ...end(),
  ];

  // f1: shl_or_asr(v: i64, s: i32) -> i64
  const f1 = [
    ...vec([]),
    ...lGet(1), ...i32Eqz(), ...iff(), ...lGet(0), ...ret(), ...end(),
    ...lGet(1), ...i32C(0), ...i32GtS(), ...iff(),
      ...lGet(1), ...i32C(63), ...i32GeS(), ...iff(),
        ...lGet(0), ...i64C(0), ...i64LtS(), ...iff(I64), ...i64C(-1), ...els(), ...i64C(0), ...end(), ...ret(),
      ...end(),
      ...lGet(0), ...lGet(1), ...i64ExtI32S(), ...i64ShrS(), ...ret(),
    ...end(),
    ...i32C(0), ...lGet(1), ...i32Sub(), ...lSet(1),
    ...lGet(1), ...i32C(63), ...i32GeS(), ...iff(), ...i64C(0), ...ret(), ...end(),
    ...lGet(0), ...lGet(1), ...i64ExtI32S(), ...i64Shl(), ...end(),
  ];

  // f2: matvec_1p_batch (SIMD128 i8x16.popcnt! AP=4 plane-inverted fast path loads weights once)
  const hsumToI64 = (vLoc: number, tmpLoc: number): number[] => [
    ...lGet(vLoc), ...i32x4ExtAddS(), ...lSet(tmpLoc),
    ...lGet(tmpLoc), ...i32x4Extract(0), ...lGet(tmpLoc), ...i32x4Extract(1), ...i32Add(),
    ...lGet(tmpLoc), ...i32x4Extract(2), ...i32Add(), ...lGet(tmpLoc), ...i32x4Extract(3), ...i32Add(),
    ...i64ExtI32S(),
  ];
  const popDiffExtAdd = (wpL: number, wnL: number, xpL: number, xnL: number, accL: number): number[] => [
    ...lGet(wpL), ...lGet(xpL), ...v128And(), ...i8x16Popcnt(), ...lGet(wnL), ...lGet(xnL), ...v128And(), ...i8x16Popcnt(), ...i8x16Add(),
    ...lGet(wpL), ...lGet(xnL), ...v128And(), ...i8x16Popcnt(), ...lGet(wnL), ...lGet(xpL), ...v128And(), ...i8x16Popcnt(), ...i8x16Add(),
    ...i8x16Sub(), ...i16x8ExtAddS(), ...lGet(accL), ...i16x8Add(), ...lSet(accL),
  ];
  const f2 = [
    ...vec([[8, I32], [2, I64], [6, V128], [2, I32], [4, V128]]),
    // extra: 27=n2, 28=n3 (I32), 29=a0, 30=a1, 31=a2, 32=a3 (V128)
    ...lGet(7), ...i32C(3), ...i32ShrU(), ...lSet(11),
    ...lGet(11), ...i32C(1), ...i32Shl(), ...lTee(27), ...lGet(11), ...i32Add(), ...lSet(28),
    ...i32C(15), ...lGet(10), ...i32Sub(), ...lSet(18),
    ...lGet(5), ...lSet(12),
    ...lGet(5), ...lGet(6), ...i32GeS(), ...iff(), ...ret(), ...end(),
    ...loop(),
      ...lGet(0), ...lGet(12), ...lGet(1), ...i32Mul(), ...i32Add(), ...lSet(15),
      ...lGet(15), ...lGet(11), ...i32C(1), ...i32Shl(), ...i32Add(), ...i32Load16U(0), ...lSet(17),
      ...i64C(0), ...lSet(19),
      ...lGet(8), ...i32C(4), ...i32Eq(), ...lGet(11), ...i32C(15), ...i32And(), ...i32Eqz(), ...i32And(), ...iff(),
        // Plane-inverted AP=4 fast path: load wp/wn once per 16B chunk across all 4 activation planes
        ...i32C(0), ...i16x8Splat(), ...lTee(29), ...lTee(30), ...lTee(31), ...lSet(32),
        ...i32C(0), ...lSet(14),
        ...loop(),
          ...lGet(15), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(21),
          ...lGet(15), ...lGet(11), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(22),
          ...[0, 11, 27, 28].flatMap((pOffLoc, p) => [
            ...lGet(2), ...(pOffLoc ? [...lGet(pOffLoc), ...i32Add()] : []), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(23),
            ...lGet(3), ...(pOffLoc ? [...lGet(pOffLoc), ...i32Add()] : []), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(24),
            ...popDiffExtAdd(21, 22, 23, 24, 29 + p),
          ]),
          ...lGet(14), ...i32C(16), ...i32Add(), ...lTee(14), ...lGet(11), ...i32LtS(), ...brIf(0),
        ...end(),
        ...hsumToI64(29, 26),
        ...hsumToI64(30, 26), ...i64C(1), ...i64Shl(), ...i64Add(),
        ...hsumToI64(31, 26), ...i64C(2), ...i64Shl(), ...i64Add(),
        ...hsumToI64(32, 26), ...i64C(3), ...i64Shl(), ...i64Add(),
        ...lSet(19),
      ...els(),
      ...i32C(0), ...lSet(13),
      ...loop(),
        ...i32C(0), ...lSet(16),
        ...lGet(11), ...i32C(15), ...i32And(), ...i32Eqz(), ...iff(),
          ...i32C(0), ...i16x8Splat(), ...lSet(25), ...i32C(0), ...lSet(14),
          ...loop(),
            ...lGet(15), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(21),
            ...lGet(15), ...lGet(11), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(22),
            ...lGet(2), ...lGet(13), ...lGet(11), ...i32Mul(), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(23),
            ...lGet(3), ...lGet(13), ...lGet(11), ...i32Mul(), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(24),
            ...popDiffExtAdd(21, 22, 23, 24, 25),
            ...lGet(14), ...i32C(16), ...i32Add(), ...lTee(14), ...lGet(11), ...i32LtS(), ...brIf(0),
          ...end(),
          ...lGet(25), ...i32x4ExtAddS(), ...lSet(26),
          ...lGet(26), ...i32x4Extract(0), ...lGet(26), ...i32x4Extract(1), ...i32Add(),
          ...lGet(26), ...i32x4Extract(2), ...i32Add(), ...lGet(26), ...i32x4Extract(3), ...i32Add(), ...lSet(16),
        ...els(),
          ...i32C(0), ...lSet(14),
          ...loop(),
            ...lGet(15), ...lGet(14), ...i32Add(), ...i32Load8U(0), ...lGet(2), ...lGet(13), ...lGet(11), ...i32Mul(), ...i32Add(), ...lGet(14), ...i32Add(), ...i32Load8U(0), ...i32And(), ...i32Popcnt(),
            ...lGet(15), ...lGet(11), ...i32Add(), ...lGet(14), ...i32Add(), ...i32Load8U(0), ...lGet(3), ...lGet(13), ...lGet(11), ...i32Mul(), ...i32Add(), ...lGet(14), ...i32Add(), ...i32Load8U(0), ...i32And(), ...i32Popcnt(), ...i32Add(),
            ...lGet(15), ...lGet(14), ...i32Add(), ...i32Load8U(0), ...lGet(3), ...lGet(13), ...lGet(11), ...i32Mul(), ...i32Add(), ...lGet(14), ...i32Add(), ...i32Load8U(0), ...i32And(), ...i32Popcnt(), ...i32Sub(),
            ...lGet(15), ...lGet(11), ...i32Add(), ...lGet(14), ...i32Add(), ...i32Load8U(0), ...lGet(2), ...lGet(13), ...lGet(11), ...i32Mul(), ...i32Add(), ...lGet(14), ...i32Add(), ...i32Load8U(0), ...i32And(), ...i32Popcnt(), ...i32Sub(),
            ...lGet(16), ...i32Add(), ...lSet(16),
            ...lGet(14), ...i32C(1), ...i32Add(), ...lTee(14), ...lGet(11), ...i32LtS(), ...brIf(0),
          ...end(),
        ...end(),
        ...lGet(19), ...lGet(16), ...i64ExtI32S(), ...lGet(13), ...i64ExtI32U(), ...i64Shl(), ...i64Add(), ...lSet(19),
        ...lGet(13), ...i32C(1), ...i32Add(), ...lTee(13), ...lGet(8), ...i32LtS(), ...brIf(0),
      ...end(),
      ...end(),
      ...lGet(4), ...lGet(12), ...i32C(2), ...i32Shl(), ...i32Add(),
      ...lGet(19), ...lGet(17), ...i64ExtI32U(), ...i64Mul(), ...lGet(9), ...i64ExtI32S(), ...i64Mul(), ...lGet(18), ...call(1), ...i32WrapI64(), ...i32Store(0, 2),
      ...lGet(12), ...i32C(1), ...i32Add(), ...lTee(12), ...lGet(6), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f3: matvec_2p_batch (SIMD128 i8x16.popcnt! AP=4 plane-inverted fast path loads weights once)
  const f3 = [
    ...vec([[8, I32], [3, I64], [7, V128], [2, I32], [8, V128]]),
    // extra: 29=n2, 30=n3 (I32), 31..34=a1_0..a1_3, 35..38=a2_0..a2_3 (V128)
    ...lGet(7), ...i32C(3), ...i32ShrU(), ...lSet(11),
    ...lGet(11), ...i32C(1), ...i32Shl(), ...lTee(29), ...lGet(11), ...i32Add(), ...lSet(30),
    ...i32C(15), ...lGet(10), ...i32Sub(), ...lSet(18),
    ...lGet(5), ...lSet(12),
    ...lGet(5), ...lGet(6), ...i32GeS(), ...iff(), ...ret(), ...end(),
    ...loop(),
      ...lGet(0), ...lGet(12), ...lGet(1), ...i32Mul(), ...i32Add(), ...lSet(15),
      ...lGet(15), ...lGet(11), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load16U(0), ...lSet(17),
      ...i64C(0), ...lSet(19), ...i64C(0), ...lSet(20),
      ...lGet(8), ...i32C(4), ...i32Eq(), ...lGet(11), ...i32C(15), ...i32And(), ...i32Eqz(), ...i32And(), ...iff(),
        ...i32C(0), ...i16x8Splat(), ...lTee(31), ...lTee(32), ...lTee(33), ...lTee(34), ...lTee(35), ...lTee(36), ...lTee(37), ...lSet(38),
        ...i32C(0), ...lSet(14),
        ...loop(),
          ...lGet(15), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(22),
          ...lGet(15), ...lGet(11), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(23),
          ...[0, 11, 29, 30].flatMap((pOffLoc, p) => [
            ...lGet(2), ...(pOffLoc ? [...lGet(pOffLoc), ...i32Add()] : []), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(24),
            ...lGet(3), ...(pOffLoc ? [...lGet(pOffLoc), ...i32Add()] : []), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(25),
            ...popDiffExtAdd(22, 23, 24, 25, 31 + p),
          ]),
          ...lGet(15), ...lGet(29), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(22),
          ...lGet(15), ...lGet(30), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(23),
          ...[0, 11, 29, 30].flatMap((pOffLoc, p) => [
            ...lGet(2), ...(pOffLoc ? [...lGet(pOffLoc), ...i32Add()] : []), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(24),
            ...lGet(3), ...(pOffLoc ? [...lGet(pOffLoc), ...i32Add()] : []), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(25),
            ...popDiffExtAdd(22, 23, 24, 25, 35 + p),
          ]),
          ...lGet(14), ...i32C(16), ...i32Add(), ...lTee(14), ...lGet(11), ...i32LtS(), ...brIf(0),
        ...end(),
        ...hsumToI64(31, 28),
        ...hsumToI64(32, 28), ...i64C(1), ...i64Shl(), ...i64Add(),
        ...hsumToI64(33, 28), ...i64C(2), ...i64Shl(), ...i64Add(),
        ...hsumToI64(34, 28), ...i64C(3), ...i64Shl(), ...i64Add(),
        ...lSet(19),
        ...hsumToI64(35, 28),
        ...hsumToI64(36, 28), ...i64C(1), ...i64Shl(), ...i64Add(),
        ...hsumToI64(37, 28), ...i64C(2), ...i64Shl(), ...i64Add(),
        ...hsumToI64(38, 28), ...i64C(3), ...i64Shl(), ...i64Add(),
        ...lSet(20),
      ...els(),
      ...i32C(0), ...lSet(13),
      ...loop(),
        ...i32C(0), ...i16x8Splat(), ...lSet(26), ...i32C(0), ...i16x8Splat(), ...lSet(27), ...i32C(0), ...lSet(14),
        ...loop(),
          ...lGet(2), ...lGet(13), ...lGet(11), ...i32Mul(), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(24),
          ...lGet(3), ...lGet(13), ...lGet(11), ...i32Mul(), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(25),
          ...lGet(15), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(22),
          ...lGet(15), ...lGet(11), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(23),
          ...popDiffExtAdd(22, 23, 24, 25, 26),
          ...lGet(15), ...lGet(11), ...i32C(1), ...i32Shl(), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(22),
          ...lGet(15), ...lGet(11), ...i32C(3), ...i32Mul(), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(23),
          ...popDiffExtAdd(22, 23, 24, 25, 27),
          ...lGet(14), ...i32C(16), ...i32Add(), ...lTee(14), ...lGet(11), ...i32LtS(), ...brIf(0),
        ...end(),
        ...lGet(26), ...i32x4ExtAddS(), ...lSet(28),
        ...lGet(28), ...i32x4Extract(0), ...lGet(28), ...i32x4Extract(1), ...i32Add(), ...lGet(28), ...i32x4Extract(2), ...i32Add(), ...lGet(28), ...i32x4Extract(3), ...i32Add(),
        ...i64ExtI32S(), ...lGet(13), ...i64ExtI32U(), ...i64Shl(), ...lGet(19), ...i64Add(), ...lSet(19),
        ...lGet(27), ...i32x4ExtAddS(), ...lSet(28),
        ...lGet(28), ...i32x4Extract(0), ...lGet(28), ...i32x4Extract(1), ...i32Add(), ...lGet(28), ...i32x4Extract(2), ...i32Add(), ...lGet(28), ...i32x4Extract(3), ...i32Add(),
        ...i64ExtI32S(), ...lGet(13), ...i64ExtI32U(), ...i64Shl(), ...lGet(20), ...i64Add(), ...lSet(20),
        ...lGet(13), ...i32C(1), ...i32Add(), ...lTee(13), ...lGet(8), ...i32LtS(), ...brIf(0),
      ...end(),
      ...end(),
      ...lGet(19), ...i64C(1), ...i64Shl(), ...lGet(20), ...i64Add(), ...lSet(21),
      ...lGet(4), ...lGet(12), ...i32C(2), ...i32Shl(), ...i32Add(),
      ...lGet(21), ...lGet(17), ...i64ExtI32U(), ...i64Mul(), ...lGet(9), ...i64ExtI32S(), ...i64Mul(), ...lGet(18), ...call(1), ...i32WrapI64(), ...i32Store(0, 2),
      ...lGet(12), ...i32C(1), ...i32Add(), ...lTee(12), ...lGet(6), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f4: FAST byte-inverted moe_v_apply_batch (8 outputs in i64 registers a0..a7, skips zero hv & zero bytes!)
  const f4 = [
    ...vec([[10, I32], [18, I64]]),
    // i32: 9=by, 10=by_end, 11=k, 12=r, 13=bj, 14=vr, 15=wp, 16=wn, 17=d, 18=b
    // i64: 19=hv, 20=wk, 21..28=s0..s7, 29..36=y0..y7
    ...lGet(7), ...lGet(8), ...i32GeS(), ...iff(), ...ret(), ...end(),
    ...lGet(7), ...i32C(3), ...i32ShrU(), ...lSet(9),
    ...lGet(8), ...i32C(7), ...i32Add(), ...i32C(3), ...i32ShrU(), ...lSet(10),
    ...loop(), // by = by0 .. by_end-1 (each by = 8 outputs!)
      ...i64C(0), ...lSet(29), ...i64C(0), ...lSet(30), ...i64C(0), ...lSet(31), ...i64C(0), ...lSet(32),
      ...i64C(0), ...lSet(33), ...i64C(0), ...lSet(34), ...i64C(0), ...lSet(35), ...i64C(0), ...lSet(36),
      ...i32C(0), ...lSet(11),
      ...loop(), // k = 0,1
        ...i64C(0), ...lSet(21), ...i64C(0), ...lSet(22), ...i64C(0), ...lSet(23), ...i64C(0), ...lSet(24),
        ...i64C(0), ...lSet(25), ...i64C(0), ...lSet(26), ...i64C(0), ...lSet(27), ...i64C(0), ...lSet(28),
        ...lGet(3), ...lGet(11), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load16S(2), ...lSet(13), // bj
        ...lGet(1), ...lGet(13), ...i32C(R_E), ...i32Mul(), ...i32C(R_STRIDE_1P_D), ...i32Mul(), ...i32Add(), ...lGet(9), ...i32Add(), ...lSet(14),
        ...lGet(4), ...lGet(11), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...lSet(20),
        ...i32C(0), ...lSet(12),
        ...loop(), // r = 0..31
          ...lGet(2), ...lGet(11), ...i32C(R_E), ...i32Mul(), ...lGet(12), ...i32Add(), ...i32C(3), ...i32Shl(), ...i32Add(), ...i64Load(0, 3), ...lTee(19),
          ...i64Eqz(), ...iff(),
            // skip zero h_sc (ReLU^2 sparsity!)
          ...els(),
            ...lGet(14), ...i32Load8U(0), ...lSet(15), // wp
            ...lGet(14), ...i32Load8U(D >> 3), ...lGet(15), ...i32C(255), ...i32Xor(), ...i32And(), ...lSet(16), // wn & ~wp
            ...lGet(15), ...iff(),
              ...lGet(15), ...i32C(1), ...i32And(), ...iff(), ...lGet(21), ...lGet(19), ...i64Add(), ...lSet(21), ...end(),
              ...lGet(15), ...i32C(2), ...i32And(), ...iff(), ...lGet(22), ...lGet(19), ...i64Add(), ...lSet(22), ...end(),
              ...lGet(15), ...i32C(4), ...i32And(), ...iff(), ...lGet(23), ...lGet(19), ...i64Add(), ...lSet(23), ...end(),
              ...lGet(15), ...i32C(8), ...i32And(), ...iff(), ...lGet(24), ...lGet(19), ...i64Add(), ...lSet(24), ...end(),
              ...lGet(15), ...i32C(16), ...i32And(), ...iff(), ...lGet(25), ...lGet(19), ...i64Add(), ...lSet(25), ...end(),
              ...lGet(15), ...i32C(32), ...i32And(), ...iff(), ...lGet(26), ...lGet(19), ...i64Add(), ...lSet(26), ...end(),
              ...lGet(15), ...i32C(64), ...i32And(), ...iff(), ...lGet(27), ...lGet(19), ...i64Add(), ...lSet(27), ...end(),
              ...lGet(15), ...i32C(128), ...i32And(), ...iff(), ...lGet(28), ...lGet(19), ...i64Add(), ...lSet(28), ...end(),
            ...end(),
            ...lGet(16), ...iff(),
              ...lGet(16), ...i32C(1), ...i32And(), ...iff(), ...lGet(21), ...lGet(19), ...i64Sub(), ...lSet(21), ...end(),
              ...lGet(16), ...i32C(2), ...i32And(), ...iff(), ...lGet(22), ...lGet(19), ...i64Sub(), ...lSet(22), ...end(),
              ...lGet(16), ...i32C(4), ...i32And(), ...iff(), ...lGet(23), ...lGet(19), ...i64Sub(), ...lSet(23), ...end(),
              ...lGet(16), ...i32C(8), ...i32And(), ...iff(), ...lGet(24), ...lGet(19), ...i64Sub(), ...lSet(24), ...end(),
              ...lGet(16), ...i32C(16), ...i32And(), ...iff(), ...lGet(25), ...lGet(19), ...i64Sub(), ...lSet(25), ...end(),
              ...lGet(16), ...i32C(32), ...i32And(), ...iff(), ...lGet(26), ...lGet(19), ...i64Sub(), ...lSet(26), ...end(),
              ...lGet(16), ...i32C(64), ...i32And(), ...iff(), ...lGet(27), ...lGet(19), ...i64Sub(), ...lSet(27), ...end(),
              ...lGet(16), ...i32C(128), ...i32And(), ...iff(), ...lGet(28), ...lGet(19), ...i64Sub(), ...lSet(28), ...end(),
            ...end(),
          ...end(),
          ...lGet(14), ...i32C(R_STRIDE_1P_D), ...i32Add(), ...lSet(14),
          ...lGet(12), ...i32C(1), ...i32Add(), ...lTee(12), ...i32C(R_E), ...i32LtS(), ...brIf(0),
        ...end(),
        ...lGet(29), ...lGet(20), ...lGet(21), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i64Add(), ...lSet(29),
        ...lGet(30), ...lGet(20), ...lGet(22), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i64Add(), ...lSet(30),
        ...lGet(31), ...lGet(20), ...lGet(23), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i64Add(), ...lSet(31),
        ...lGet(32), ...lGet(20), ...lGet(24), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i64Add(), ...lSet(32),
        ...lGet(33), ...lGet(20), ...lGet(25), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i64Add(), ...lSet(33),
        ...lGet(34), ...lGet(20), ...lGet(26), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i64Add(), ...lSet(34),
        ...lGet(35), ...lGet(20), ...lGet(27), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i64Add(), ...lSet(35),
        ...lGet(36), ...lGet(20), ...lGet(28), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i64Add(), ...lSet(36),
        ...lGet(11), ...i32C(1), ...i32Add(), ...lTee(11), ...i32C(K_MOE), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(9), ...i32C(3), ...i32Shl(), ...lSet(17),
      ...[29,30,31,32,33,34,35,36].flatMap((yLoc, b) => [
        ...lGet(17), ...i32C(b), ...i32Add(), ...lTee(18), ...lGet(8), ...i32LtS(), ...iff(),
          ...lGet(6), ...lGet(18), ...i32C(2), ...i32Shl(), ...i32Add(),
          ...lGet(0), ...lGet(18), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
          ...lGet(5), ...lGet(18), ...i32C(1), ...i32Shl(), ...i32Add(), ...i64Load16S(0), ...lGet(yLoc), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i32WrapI64(), ...i32Add(),
          ...i32Store(0, 2),
        ...end(),
      ]),
      ...lGet(9), ...i32C(1), ...i32Add(), ...lTee(9), ...lGet(10), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f5: pq_scan_tiles_topm (SIMD128 i8x16.swizzle!)
  const f5 = [
    ...vec([[17, I32], [7, V128]]),
    ...i32C(0x0f), ...i8x16Splat(), ...lSet(26),
    ...i32C(0), ...lSet(17), ...i32C(-2147483648), ...lSet(18),
    ...i32C(-32768), ...i16x8Splat(), ...lSet(32),
    ...i32C(32767), ...lGet(3), ...i32Mul(), ...i32C(16), ...i32ShrS(), ...i32C(2), ...i32Add(), ...lSet(24),
    ...lGet(4), ...lSet(9),
    ...lGet(4), ...lGet(5), ...i32GeS(), ...iff(), ...i32C(0), ...ret(), ...end(),
    ...loop(),
      ...i32C(0), ...i16x8Splat(), ...lSet(27), ...i32C(0), ...i16x8Splat(), ...lSet(28),
      ...lGet(0), ...lGet(9), ...i32C(10), ...i32Shl(), ...i32Add(), ...lSet(11),
      ...lGet(1), ...lSet(12), ...i32C(0), ...lSet(10),
      ...loop(),
        ...lGet(11), ...v128Load(0, 0), ...lSet(29),
        ...lGet(12), ...v128Load(0, 0), ...lSet(30),
        ...lGet(30), ...lGet(29), ...lGet(26), ...v128And(), ...i8x16Swizzle(), ...lSet(31),
        ...lGet(27), ...lGet(31), ...i16x8ExtendLowS(), ...i16x8Add(), ...lSet(27),
        ...lGet(28), ...lGet(31), ...i16x8ExtendHighS(), ...i16x8Add(), ...lSet(28),
        ...lGet(12), ...v128Load(16, 0), ...lSet(30),
        ...lGet(30), ...lGet(29), ...i32C(4), ...i8x16ShrU(), ...i8x16Swizzle(), ...lSet(31),
        ...lGet(27), ...lGet(31), ...i16x8ExtendLowS(), ...i16x8Add(), ...lSet(27),
        ...lGet(28), ...lGet(31), ...i16x8ExtendHighS(), ...i16x8Add(), ...lSet(28),
        ...lGet(11), ...v128Load(16, 0), ...lSet(29),
        ...lGet(12), ...v128Load(32, 0), ...lSet(30),
        ...lGet(30), ...lGet(29), ...lGet(26), ...v128And(), ...i8x16Swizzle(), ...lSet(31),
        ...lGet(27), ...lGet(31), ...i16x8ExtendLowS(), ...i16x8Add(), ...lSet(27),
        ...lGet(28), ...lGet(31), ...i16x8ExtendHighS(), ...i16x8Add(), ...lSet(28),
        ...lGet(12), ...v128Load(48, 0), ...lSet(30),
        ...lGet(30), ...lGet(29), ...i32C(4), ...i8x16ShrU(), ...i8x16Swizzle(), ...lSet(31),
        ...lGet(27), ...lGet(31), ...i16x8ExtendLowS(), ...i16x8Add(), ...lSet(27),
        ...lGet(28), ...lGet(31), ...i16x8ExtendHighS(), ...i16x8Add(), ...lSet(28),
        ...lGet(11), ...i32C(32), ...i32Add(), ...lSet(11),
        ...lGet(12), ...i32C(64), ...i32Add(), ...lSet(12),
        ...lGet(10), ...i32C(1), ...i32Add(), ...lTee(10), ...i32C(32), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(27), ...lGet(32), ...i16x8GeS(), ...lGet(28), ...lGet(32), ...i16x8GeS(), ...v128Or(), ...i16x8Bitmask(), ...lTee(13),
      ...iff(),
        ...lGet(6), ...i32C(2048), ...i32Add(), ...lTee(19),
        ...lGet(27), ...v128Store(0, 1), ...lGet(19), ...lGet(28), ...v128Store(16, 1),
        ...i32C(0), ...lSet(14),
        ...loop(),
          ...lGet(13), ...i32C(1), ...lGet(14), ...i32C(7), ...i32And(), ...i32Shl(), ...i32And(), ...iff(),
            ...lGet(9), ...i32C(4), ...i32Shl(), ...lGet(14), ...i32Add(), ...lSet(16),
            ...lGet(19), ...lGet(14), ...i32C(1), ...i32Shl(), ...i32Add(), ...i32Load16S(0),
            ...lGet(2), ...lGet(16), ...i32C(1), ...i32Shl(), ...i32Add(), ...i32Load16S(0), ...lGet(3), ...i32Mul(), ...i32C(16), ...i32ShrS(),
            ...i32Add(), ...lSet(15),
            ...lGet(17), ...lGet(8), ...i32LtS(), ...iff(),
              ...lGet(6), ...lGet(17), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(15), ...i32Store(0, 2),
              ...lGet(7), ...lGet(17), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(16), ...i32Store(0, 2),
              ...lGet(17), ...lTee(20), ...i32C(1), ...i32Add(), ...lSet(17),
              ...blk(), ...loop(),
                ...lGet(20), ...i32Eqz(), ...brIf(1),
                ...lGet(20), ...i32C(1), ...i32Sub(), ...i32C(1), ...i32ShrS(), ...lSet(21),
                ...lGet(6), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32LtS(),
                ...lGet(6), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Eq(),
                ...lGet(7), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                ...lGet(7), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32GtS(), ...i32And(),
                ...i32Or(), ...iff(),
                  ...lGet(6), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(23),
                  ...lGet(6), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
                  ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(23), ...i32Store(0, 2),
                  ...lGet(7), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(23),
                  ...lGet(7), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(7), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
                  ...lGet(7), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(23), ...i32Store(0, 2),
                  ...lGet(21), ...lSet(20), ...br(1),
                ...end(),
              ...end(), ...end(),
              ...lGet(17), ...lGet(8), ...i32Eq(), ...iff(),
                ...lGet(6), ...i32Load(0, 2), ...lTee(18), ...lGet(24), ...i32Sub(), ...lTee(25),
                ...i32C(-32768), ...i32LtS(), ...iff(), ...i32C(-32768), ...lSet(25), ...end(),
                ...lGet(25), ...i16x8Splat(), ...lSet(32),
              ...end(),
            ...els(),
              ...lGet(15), ...lGet(18), ...i32GtS(),
              ...lGet(15), ...lGet(18), ...i32Eq(),
              ...lGet(16), ...lGet(7), ...i32Load(0, 2), ...i32LtS(), ...i32And(), ...i32Or(), ...iff(),
                ...lGet(6), ...lGet(15), ...i32Store(0, 2),
                ...lGet(7), ...lGet(16), ...i32Store(0, 2),
                ...i32C(0), ...lSet(20),
                ...blk(), ...loop(),
                  ...lGet(20), ...i32C(1), ...i32Shl(), ...i32C(1), ...i32Add(), ...lTee(21), ...lGet(8), ...i32GeS(), ...brIf(1),
                  ...lGet(21), ...lSet(22),
                  ...lGet(21), ...i32C(1), ...i32Add(), ...lTee(23), ...lGet(8), ...i32LtS(), ...iff(),
                    ...lGet(6), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                    ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32LtS(),
                    ...lGet(6), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                    ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Eq(),
                    ...lGet(7), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                    ...lGet(7), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32GtS(), ...i32And(),
                    ...i32Or(), ...iff(), ...lGet(23), ...lSet(22), ...end(),
                  ...end(),
                  ...lGet(6), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                  ...lGet(6), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32LtS(),
                  ...lGet(6), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                  ...lGet(6), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Eq(),
                  ...lGet(7), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                  ...lGet(7), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32GtS(), ...i32And(),
                  ...i32Or(), ...iff(),
                    ...lGet(6), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(23),
                    ...lGet(6), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(6), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
                    ...lGet(6), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(23), ...i32Store(0, 2),
                    ...lGet(7), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(23),
                    ...lGet(7), ...lGet(20), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(7), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
                    ...lGet(7), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(23), ...i32Store(0, 2),
                    ...lGet(22), ...lSet(20), ...br(1),
                  ...end(),
                ...end(), ...end(),
                ...lGet(6), ...i32Load(0, 2), ...lTee(18), ...lGet(24), ...i32Sub(), ...lTee(25),
                ...i32C(-32768), ...i32LtS(), ...iff(), ...i32C(-32768), ...lSet(25), ...end(),
                ...lGet(25), ...i16x8Splat(), ...lSet(32),
              ...end(),
            ...end(),
          ...end(),
          ...lGet(14), ...i32C(1), ...i32Add(), ...lTee(14), ...i32C(16), ...i32LtS(), ...brIf(0),
        ...end(),
      ...end(),
      ...lGet(9), ...i32C(1), ...i32Add(), ...lTee(9), ...lGet(5), ...i32LtS(), ...brIf(0),
    ...end(),
    ...lGet(17), ...end(),
  ];

  // f6: stage2_2p_batch (SIMD128 i8x16.popcnt! AP=4 plane-inverted fast path loads W_ro once)
  const f6 = [
    ...vec([[9, I32], [2, I64], [7, V128], [8, V128]]),
    // extra: 30..33=a1_0..a1_3, 34..37=a2_0..a2_3 (V128)
    ...i32C(-2147483648), ...lSet(18), ...i32C(0), ...lSet(19), ...lGet(8), ...lSet(12),
    ...lGet(8), ...lGet(9), ...i32GeS(), ...iff(), ...lGet(10), ...lGet(18), ...i32Store(0, 2), ...lGet(10), ...lGet(19), ...i32Store(4, 2), ...ret(), ...end(),
    ...loop(),
      ...lGet(7), ...lGet(12), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(13),
      ...lGet(0), ...lGet(13), ...i32C(row2pB(RO_DIM)), ...i32Mul(), ...i32Add(), ...lSet(16),
      ...lGet(16), ...i32Load16U(256), ...lSet(17),
      ...i64C(0), ...lSet(21), ...i64C(0), ...lSet(22),
      ...lGet(10), ...i32Load(8, 2), ...i32C(4), ...i32Eq(), ...iff(),
        ...i32C(0), ...i16x8Splat(), ...lTee(30), ...lTee(31), ...lTee(32), ...lTee(33), ...lTee(34), ...lTee(35), ...lTee(36), ...lSet(37),
        ...i32C(0), ...lSet(14),
        ...loop(),
          ...lGet(16), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(23),
          ...lGet(16), ...lGet(14), ...i32Add(), ...v128Load(64, 0), ...lSet(24),
          ...[0, 64, 128, 192].flatMap((pOff, p) => [
            ...lGet(3), ...lGet(14), ...i32Add(), ...v128Load(pOff, 0), ...lSet(25),
            ...lGet(4), ...lGet(14), ...i32Add(), ...v128Load(pOff, 0), ...lSet(26),
            ...popDiffExtAdd(23, 24, 25, 26, 30 + p),
          ]),
          ...lGet(16), ...lGet(14), ...i32Add(), ...v128Load(128, 0), ...lSet(23),
          ...lGet(16), ...lGet(14), ...i32Add(), ...v128Load(192, 0), ...lSet(24),
          ...[0, 64, 128, 192].flatMap((pOff, p) => [
            ...lGet(3), ...lGet(14), ...i32Add(), ...v128Load(pOff, 0), ...lSet(25),
            ...lGet(4), ...lGet(14), ...i32Add(), ...v128Load(pOff, 0), ...lSet(26),
            ...popDiffExtAdd(23, 24, 25, 26, 34 + p),
          ]),
          ...lGet(14), ...i32C(16), ...i32Add(), ...lTee(14), ...i32C(64), ...i32LtS(), ...brIf(0),
        ...end(),
        ...hsumToI64(30, 29),
        ...hsumToI64(31, 29), ...i64C(1), ...i64Shl(), ...i64Add(),
        ...hsumToI64(32, 29), ...i64C(2), ...i64Shl(), ...i64Add(),
        ...hsumToI64(33, 29), ...i64C(3), ...i64Shl(), ...i64Add(),
        ...lSet(21),
        ...hsumToI64(34, 29),
        ...hsumToI64(35, 29), ...i64C(1), ...i64Shl(), ...i64Add(),
        ...hsumToI64(36, 29), ...i64C(2), ...i64Shl(), ...i64Add(),
        ...hsumToI64(37, 29), ...i64C(3), ...i64Shl(), ...i64Add(),
        ...lSet(22),
      ...els(),
      ...i32C(0), ...lSet(15),
      ...loop(),
        ...i32C(0), ...i16x8Splat(), ...lSet(27), ...i32C(0), ...i16x8Splat(), ...lSet(28), ...i32C(0), ...lSet(14),
        ...loop(),
          ...lGet(3), ...lGet(15), ...i32C(6), ...i32Shl(), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(25),
          ...lGet(4), ...lGet(15), ...i32C(6), ...i32Shl(), ...i32Add(), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(26),
          ...lGet(16), ...lGet(14), ...i32Add(), ...v128Load(0, 0), ...lSet(23),
          ...lGet(16), ...lGet(14), ...i32Add(), ...v128Load(64, 0), ...lSet(24),
          ...popDiffExtAdd(23, 24, 25, 26, 27),
          ...lGet(16), ...lGet(14), ...i32Add(), ...v128Load(128, 0), ...lSet(23),
          ...lGet(16), ...lGet(14), ...i32Add(), ...v128Load(192, 0), ...lSet(24),
          ...popDiffExtAdd(23, 24, 25, 26, 28),
          ...lGet(14), ...i32C(16), ...i32Add(), ...lTee(14), ...i32C(64), ...i32LtS(), ...brIf(0),
        ...end(),
        ...lGet(27), ...i32x4ExtAddS(), ...lSet(29),
        ...lGet(29), ...i32x4Extract(0), ...lGet(29), ...i32x4Extract(1), ...i32Add(), ...lGet(29), ...i32x4Extract(2), ...i32Add(), ...lGet(29), ...i32x4Extract(3), ...i32Add(),
        ...i64ExtI32S(), ...lGet(15), ...i64ExtI32U(), ...i64Shl(), ...lGet(21), ...i64Add(), ...lSet(21),
        ...lGet(28), ...i32x4ExtAddS(), ...lSet(29),
        ...lGet(29), ...i32x4Extract(0), ...lGet(29), ...i32x4Extract(1), ...i32Add(), ...lGet(29), ...i32x4Extract(2), ...i32Add(), ...lGet(29), ...i32x4Extract(3), ...i32Add(),
        ...i64ExtI32S(), ...lGet(15), ...i64ExtI32U(), ...i64Shl(), ...lGet(22), ...i64Add(), ...lSet(22),
        ...lGet(15), ...i32C(1), ...i32Add(), ...lTee(15), ...lGet(10), ...i32Load(8, 2), ...i32LtS(), ...brIf(0),
      ...end(),
      ...end(),
      ...lGet(21), ...i64C(1), ...i64Shl(), ...lGet(22), ...i64Add(),
      ...lGet(17), ...i64ExtI32U(), ...i64Mul(), ...lGet(5), ...i64ExtI32S(), ...i64Mul(),
      ...i32C(15), ...lGet(6), ...i32Sub(), ...call(1),
      ...lGet(1), ...lGet(13), ...i32C(1), ...i32Shl(), ...i32Add(), ...i64Load16S(0),
      ...lGet(2), ...i32C(12), ...i32Sub(), ...call(1), ...i64Add(), ...i32WrapI64(), ...lSet(20),
      ...lGet(11), ...iff(), ...lGet(11), ...lGet(12), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(20), ...i32Store(0, 2), ...end(),
      ...lGet(20), ...lGet(18), ...i32GtS(), ...lGet(20), ...lGet(18), ...i32Eq(), ...lGet(13), ...lGet(19), ...i32LtS(), ...i32And(), ...i32Or(), ...iff(),
        ...lGet(20), ...lSet(18), ...lGet(13), ...lSet(19),
      ...end(),
      ...lGet(12), ...i32C(1), ...i32Add(), ...lTee(12), ...lGet(9), ...i32LtS(), ...brIf(0),
    ...end(),
    ...lGet(10), ...lGet(18), ...i32Store(0, 2), ...lGet(10), ...lGet(19), ...i32Store(4, 2), ...end(),
  ];

  // f7: rmsnorm_q12(0=x, 1=w_i16, 2=y, 3=dim) — exact 1-division clz64 reciprocal!
  const f7 = [
    ...vec([[2, I32], [4, I64]]),
    // i32: 4=i, 5=sh; i64: 6=ss, 7=rms, 8=inv, 9=t
    ...i64C(0), ...lSet(6), ...i32C(0), ...lSet(4),
    ...loop(),
      ...lGet(0), ...lGet(4), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...lTee(9), ...lGet(9), ...i64Mul(), ...lGet(6), ...i64Add(), ...lSet(6),
      ...lGet(4), ...i32C(1), ...i32Add(), ...lTee(4), ...lGet(3), ...i32LtS(), ...brIf(0),
    ...end(),
    ...lGet(6), ...lGet(3), ...i64ExtI32U(), ...i64DivU(), ...i64C(168), ...i64Add(), ...call(0), ...lSet(7),
    ...lGet(7), ...i64Eqz(), ...iff(), ...i64C(1), ...lSet(7), ...end(),
    // bits = 64 - clz64(rms); sh = bits + 19; inv = (1ULL << sh) / rms
    ...i32C(64), ...lGet(7), ...i64Clz(), ...i32WrapI64(), ...i32Sub(), ...i32C(19), ...i32Add(), ...lSet(5),
    ...i64C(1), ...lGet(5), ...i64ExtI32U(), ...i64Shl(), ...lGet(7), ...i64DivU(), ...lSet(8),
    ...i32C(0), ...lSet(4),
    ...loop(),
      ...lGet(0), ...lGet(4), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0),
      ...lGet(1), ...lGet(4), ...i32C(1), ...i32Shl(), ...i32Add(), ...i64Load16S(0), ...i64Mul(), ...lSet(9),
      ...i64C(1n << 42n), ...lGet(9), ...lGet(9), ...i64C(1n << 42n), ...i64GtS(), ...select(), ...lSet(9),
      ...i64C(-(1n << 42n)), ...lGet(9), ...lGet(9), ...i64C(-(1n << 42n)), ...i64LtS(), ...select(), ...lSet(9),
      ...lGet(2), ...lGet(4), ...i32C(2), ...i32Shl(), ...i32Add(),
      ...lGet(9), ...lGet(8), ...i64Mul(), ...lGet(5), ...i64ExtI32U(), ...i64ShrS(), ...i32WrapI64(), ...i32Store(0, 2),
      ...lGet(4), ...i32C(1), ...i32Add(), ...lTee(4), ...lGet(3), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f8: branchless register-packed quant_act_planes — exact 1-division clz64 reciprocal!
  const f8Body = [
    ...vec([[17, I32], [7, I64]]),
    // i32: 7=nBytes, 8=maxQ, 9=by, 10=j, 11=i, 12=q/pos, 13=neg/negMask, 14..17=p0..p3, 18..21=n0..n3, 22=negMax, 23=sh
    // i64: 24=ss, 25=rms, 26=prod, 27=step, 28=inv, 29=half, 30=sgn
    ...lGet(4), ...i32C(3), ...i32ShrU(), ...lSet(7),
    ...i32C(1), ...lGet(5), ...i32Shl(), ...i32C(1), ...i32Sub(), ...lSet(8),
    ...i32C(0), ...lGet(8), ...i32Sub(), ...lSet(22), // negMax = -maxQ
    ...i64C(0), ...lSet(24), ...i32C(0), ...lSet(11),
    ...loop(),
      ...lGet(0), ...lGet(11), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...lTee(26), ...lGet(26), ...i64Mul(), ...lGet(24), ...i64Add(), ...lSet(24),
      ...lGet(11), ...i32C(1), ...i32Add(), ...lTee(11), ...lGet(4), ...i32LtS(), ...brIf(0),
    ...end(),
    ...lGet(24), ...lGet(4), ...i64ExtI32U(), ...i64DivU(), ...call(0), ...lSet(25),
    ...i64C(1), ...lGet(25), ...lGet(25), ...i64C(1), ...i64LtS(), ...select(), ...lSet(25),
    ...lGet(25), ...lGet(6), ...i64ExtI32S(), ...i64DivS(), ...lSet(27),
    ...i64C(1), ...lGet(27), ...lGet(27), ...i64C(1), ...i64LtS(), ...select(), ...lSet(27),
    // bits = 64 - clz64(rms); sh = bits + 18; inv = (rms_mult << sh) / rms; half = 1 << (sh - 1)
    ...i32C(64), ...lGet(25), ...i64Clz(), ...i32WrapI64(), ...i32Sub(), ...i32C(18), ...i32Add(), ...lSet(23),
    ...lGet(6), ...i64ExtI32U(), ...lGet(23), ...i64ExtI32U(), ...i64Shl(), ...lGet(25), ...i64DivU(), ...lSet(28),
    ...i64C(1), ...lGet(23), ...i32C(1), ...i32Sub(), ...i64ExtI32U(), ...i64Shl(), ...lSet(29),
    ...i32C(0), ...lSet(9),
    ...loop(),
      ...i32C(0), ...lSet(14), ...i32C(0), ...lSet(15), ...i32C(0), ...lSet(16), ...i32C(0), ...lSet(17),
      ...i32C(0), ...lSet(18), ...i32C(0), ...lSet(19), ...i32C(0), ...lSet(20), ...i32C(0), ...lSet(21),
      ...i32C(0), ...lSet(10),
      ...loop(),
        ...lGet(9), ...i32C(3), ...i32Shl(), ...lGet(10), ...i32Add(), ...lSet(11),
        ...lGet(0), ...lGet(11), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...lGet(28), ...i64Mul(), ...lTee(26),
        ...i64C(63), ...i64ShrS(), ...lSet(30), // sgn = prod >> 63
        // abs_p = (prod ^ sgn) - sgn; q_abs = (abs_p + half) >> sh; q = (q_abs ^ sgn) - sgn
        ...lGet(26), ...lGet(30), ...i64Xor(), ...lGet(30), ...i64Sub(),
        ...lGet(29), ...i64Add(), ...lGet(23), ...i64ExtI32U(), ...i64ShrS(),
        ...lGet(30), ...i64Xor(), ...lGet(30), ...i64Sub(),
        ...i32WrapI64(), ...lSet(12),
        // branchless clamp to [-maxQ, +maxQ]
        ...lGet(8), ...lGet(12), ...lGet(12), ...lGet(8), ...i32GtS(), ...select(), ...lSet(12),
        ...lGet(22), ...lGet(12), ...lGet(12), ...lGet(22), ...i32LtS(), ...select(), ...lSet(12),
        ...lGet(3), ...iff(), ...lGet(3), ...lGet(11), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(12), ...i32Store(0, 2), ...end(),
        // branchless split: negMask = q >> 31; pos = q & ~negMask; neg = (0 - q) & negMask
        ...lGet(12), ...i32C(31), ...i32ShrS(), ...lSet(13), // 13 = negMask
        ...i32C(0), ...lGet(12), ...i32Sub(), ...lGet(13), ...i32And(), ...lSet(13), // 13 = neg (uses old 13=negMask)
        ...lGet(12), ...lGet(12), ...i32C(31), ...i32ShrS(), ...i32C(-1), ...i32Xor(), ...i32And(), ...lSet(12), // 12 = pos
        // branchless plane accumulation for bit j = lGet(10)
        ...lGet(14), ...lGet(12), ...i32C(1), ...i32And(), ...lGet(10), ...i32Shl(), ...i32Or(), ...lSet(14),
        ...lGet(15), ...lGet(12), ...i32C(1), ...i32ShrU(), ...i32C(1), ...i32And(), ...lGet(10), ...i32Shl(), ...i32Or(), ...lSet(15),
        ...lGet(16), ...lGet(12), ...i32C(2), ...i32ShrU(), ...i32C(1), ...i32And(), ...lGet(10), ...i32Shl(), ...i32Or(), ...lSet(16),
        ...lGet(17), ...lGet(12), ...i32C(3), ...i32ShrU(), ...i32C(1), ...i32And(), ...lGet(10), ...i32Shl(), ...i32Or(), ...lSet(17),
        ...lGet(18), ...lGet(13), ...i32C(1), ...i32And(), ...lGet(10), ...i32Shl(), ...i32Or(), ...lSet(18),
        ...lGet(19), ...lGet(13), ...i32C(1), ...i32ShrU(), ...i32C(1), ...i32And(), ...lGet(10), ...i32Shl(), ...i32Or(), ...lSet(19),
        ...lGet(20), ...lGet(13), ...i32C(2), ...i32ShrU(), ...i32C(1), ...i32And(), ...lGet(10), ...i32Shl(), ...i32Or(), ...lSet(20),
        ...lGet(21), ...lGet(13), ...i32C(3), ...i32ShrU(), ...i32C(1), ...i32And(), ...lGet(10), ...i32Shl(), ...i32Or(), ...lSet(21),
        ...lGet(10), ...i32C(1), ...i32Add(), ...lTee(10), ...i32C(8), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(1), ...lGet(9), ...i32Add(), ...lGet(14), ...i32Store8(0),
      ...lGet(2), ...lGet(9), ...i32Add(), ...lGet(18), ...i32Store8(0),
      ...lGet(1), ...lGet(7), ...i32Add(), ...lGet(9), ...i32Add(), ...lGet(15), ...i32Store8(0),
      ...lGet(2), ...lGet(7), ...i32Add(), ...lGet(9), ...i32Add(), ...lGet(19), ...i32Store8(0),
      ...lGet(1), ...lGet(7), ...i32C(1), ...i32Shl(), ...i32Add(), ...lGet(9), ...i32Add(), ...lGet(16), ...i32Store8(0),
      ...lGet(2), ...lGet(7), ...i32C(1), ...i32Shl(), ...i32Add(), ...lGet(9), ...i32Add(), ...lGet(20), ...i32Store8(0),
      ...lGet(5), ...i32C(3), ...i32GtS(), ...iff(),
        ...lGet(1), ...lGet(7), ...i32C(3), ...i32Mul(), ...i32Add(), ...lGet(9), ...i32Add(), ...lGet(17), ...i32Store8(0),
        ...lGet(2), ...lGet(7), ...i32C(3), ...i32Mul(), ...i32Add(), ...lGet(9), ...i32Add(), ...lGet(21), ...i32Store8(0),
      ...end(),
      ...lGet(9), ...i32C(1), ...i32Add(), ...lTee(9), ...lGet(7), ...i32LtS(), ...brIf(0),
    ...end(),
    ...lGet(27), ...i32WrapI64(), ...end(),
  ];

  // f10: helper encode_2i_block(0=x4, 1=za, 2=zb, 3=coset, 4=out_id, 5=out_g)
  const f10 = [
    ...vec([[4, I32], [9, I64]]),
    ...lGet(0), ...i64Load32S(0), ...lSet(10), ...lGet(0), ...i64Load32S(4), ...lSet(11),
    ...lGet(0), ...i64Load32S(8), ...lSet(12), ...lGet(0), ...i64Load32S(12), ...lSet(13),
    ...lGet(10), ...lGet(10), ...i64Mul(), ...lGet(11), ...lGet(11), ...i64Mul(), ...i64Add(),
    ...lGet(12), ...lGet(12), ...i64Mul(), ...i64Add(), ...lGet(13), ...lGet(13), ...i64Mul(), ...i64Add(),
    ...call(0), ...i32WrapI64(), ...lTee(6), ...lSet(9), ...lGet(5), ...lGet(6), ...i32Store(0, 2),
    ...lGet(6), ...i32Eqz(), ...iff(), ...lGet(4), ...i32C(0), ...i32Store8(0), ...ret(), ...end(),
    ...i64C(-1), ...lSet(14), ...i32C(0), ...lSet(9), ...i32C(0), ...lSet(6),
    ...loop(),
      ...i32C(0), ...lSet(7),
      ...loop(),
        ...lGet(3), ...lGet(6), ...i32C(2), ...i32Shl(), ...lGet(7), ...i32Add(), ...i32Add(), ...i32Load8U(0), ...lSet(8),
        ...lGet(1), ...lGet(8), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load8S(0), ...lGet(10), ...i64Mul(),
        ...lGet(1), ...lGet(8), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load8S(1), ...lGet(11), ...i64Mul(), ...i64Add(),
        ...lGet(1), ...lGet(8), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load8S(2), ...lGet(12), ...i64Mul(), ...i64Add(),
        ...lGet(1), ...lGet(8), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load8S(3), ...lGet(13), ...i64Mul(), ...i64Add(), ...lSet(15),
        ...lGet(2), ...lGet(8), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load8S(0), ...lGet(10), ...i64Mul(),
        ...lGet(2), ...lGet(8), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load8S(1), ...lGet(11), ...i64Mul(), ...i64Add(),
        ...lGet(2), ...lGet(8), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load8S(2), ...lGet(12), ...i64Mul(), ...i64Add(),
        ...lGet(2), ...lGet(8), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load8S(3), ...lGet(13), ...i64Mul(), ...i64Add(), ...lSet(16),
        ...i64C(8192), ...lGet(15), ...i64Mul(), ...i64C(13255), ...lGet(16), ...i64Mul(), ...i64Add(), ...lSet(17),
        ...lGet(17), ...i64C(0), ...i64LtS(), ...iff(I64), ...i64C(0), ...lGet(17), ...i64Sub(), ...els(), ...lGet(17), ...end(), ...lSet(18),
        ...lGet(18), ...lGet(14), ...i64GtS(), ...iff(),
          ...lGet(18), ...lSet(14),
          ...lGet(17), ...i64C(0), ...i64LtS(), ...iff(I32),
            ...lGet(3), ...lGet(6), ...i32C(2), ...i32Shl(), ...lGet(7), ...i32Add(), ...i32C(2), ...i32Add(), ...i32Add(), ...i32Load8U(0),
          ...els(), ...lGet(8), ...end(), ...lSet(9),
        ...end(),
        ...lGet(7), ...i32C(1), ...i32Add(), ...lTee(7), ...i32C(2), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(6), ...i32C(1), ...i32Add(), ...lTee(6), ...i32C(30), ...i32LtS(), ...brIf(0),
    ...end(),
    ...lGet(4), ...lGet(9), ...i32Store8(0), ...end(),
  ];

  // f9: FUSED PARALLEL blk_attn_fused (rotor_apply + encode_2i + V_hist copy + S^3 9-class + V11-F!)
  // Params: 0=c_eff, 1=rel_2i, 2=gam_v11f, 3=R_blk, 4=k2i_h, 5=kg_h, 6=V_h, 7=v11_S,
  //         8=Q, 9=K, 10=V, 11=Qr, 12=Kr, 13=qi, 14=qg, 15=comb, 16=za, 17=zb, 18=coset, 19=h0, 20=h1, 21=slot_pos
  const f9 = [
    ...vec([[12, I32], [20, I64]]),
    // i32: 22=h, 23=win_len, 24=j0, 25=i, 26=j, 27=b, 28=hb, 29=jr, 30=cls, 31=scr, 32=col, 33=ring
    // i64: 34=s_raw, 35=sp, 36=sum_a, 37=den, 38=kn2, 39=qn2, 40=krms, 41=qrms, 42=pred, 43=err, 44=u, 45=mi,
    //      46=rx, 47=ry, 48=rz, 49=rw, 50=bx, 51=by, 52=bz, 53=bw
    ...lGet(21), ...i32C(S3_WIN - 1), ...i32And(), ...lSet(33),
    ...lGet(21), ...i32C(1), ...i32Add(), ...lSet(23),
    ...lGet(23), ...i32C(S3_WIN), ...i32GtS(), ...iff(), ...i32C(S3_WIN), ...lSet(23), ...end(),
    ...lGet(21), ...lGet(23), ...i32Sub(), ...i32C(1), ...i32Add(), ...lSet(24),
    ...lGet(19), ...lSet(22),
    ...lGet(19), ...lGet(20), ...i32GeS(), ...iff(), ...ret(), ...end(),
    ...loop(), // h = h0..h1-1
      // 1. rotor_apply + encode_2i for all 8 4-blocks of head h
      ...lGet(3), ...lGet(22), ...i32C(4), ...i32Shl(), ...i32Add(), ...lTee(31), ...i64Load32S(0), ...lSet(46),
      ...lGet(31), ...i64Load32S(4), ...lSet(47), ...lGet(31), ...i64Load32S(8), ...lSet(48), ...lGet(31), ...i64Load32S(12), ...lSet(49),
      ...i32C(0), ...lSet(27),
      ...loop(),
        ...lGet(22), ...i32C(3), ...i32Shl(), ...lGet(27), ...i32Add(), ...lSet(28), // hb
        ...lGet(28), ...i32C(4), ...i32Shl(), ...lSet(32), // byte off in Q/K/V
        // Qr = R * Q
        ...lGet(8), ...lGet(32), ...i32Add(), ...i64Load32S(0), ...lSet(50), ...lGet(8), ...lGet(32), ...i32Add(), ...i64Load32S(4), ...lSet(51),
        ...lGet(8), ...lGet(32), ...i32Add(), ...i64Load32S(8), ...lSet(52), ...lGet(8), ...lGet(32), ...i32Add(), ...i64Load32S(12), ...lSet(53),
        ...lGet(11), ...lGet(32), ...i32Add(), ...lGet(46), ...lGet(50), ...i64Mul(), ...lGet(47), ...lGet(51), ...i64Mul(), ...i64Sub(), ...lGet(48), ...lGet(52), ...i64Mul(), ...i64Sub(), ...lGet(49), ...lGet(53), ...i64Mul(), ...i64Sub(), ...i64C(15), ...i64ShrS(), ...i32WrapI64(), ...i32Store(0, 2),
        ...lGet(11), ...lGet(32), ...i32Add(), ...lGet(46), ...lGet(51), ...i64Mul(), ...lGet(47), ...lGet(50), ...i64Mul(), ...i64Add(), ...lGet(48), ...lGet(53), ...i64Mul(), ...i64Add(), ...lGet(49), ...lGet(52), ...i64Mul(), ...i64Sub(), ...i64C(15), ...i64ShrS(), ...i32WrapI64(), ...i32Store(4, 2),
        ...lGet(11), ...lGet(32), ...i32Add(), ...lGet(46), ...lGet(52), ...i64Mul(), ...lGet(47), ...lGet(53), ...i64Mul(), ...i64Sub(), ...lGet(48), ...lGet(50), ...i64Mul(), ...i64Add(), ...lGet(49), ...lGet(51), ...i64Mul(), ...i64Add(), ...i64C(15), ...i64ShrS(), ...i32WrapI64(), ...i32Store(8, 2),
        ...lGet(11), ...lGet(32), ...i32Add(), ...lGet(46), ...lGet(53), ...i64Mul(), ...lGet(47), ...lGet(52), ...i64Mul(), ...i64Add(), ...lGet(48), ...lGet(51), ...i64Mul(), ...i64Sub(), ...lGet(49), ...lGet(50), ...i64Mul(), ...i64Add(), ...i64C(15), ...i64ShrS(), ...i32WrapI64(), ...i32Store(12, 2),
        // Kr = R * K
        ...lGet(9), ...lGet(32), ...i32Add(), ...i64Load32S(0), ...lSet(50), ...lGet(9), ...lGet(32), ...i32Add(), ...i64Load32S(4), ...lSet(51),
        ...lGet(9), ...lGet(32), ...i32Add(), ...i64Load32S(8), ...lSet(52), ...lGet(9), ...lGet(32), ...i32Add(), ...i64Load32S(12), ...lSet(53),
        ...lGet(12), ...lGet(32), ...i32Add(), ...lGet(46), ...lGet(50), ...i64Mul(), ...lGet(47), ...lGet(51), ...i64Mul(), ...i64Sub(), ...lGet(48), ...lGet(52), ...i64Mul(), ...i64Sub(), ...lGet(49), ...lGet(53), ...i64Mul(), ...i64Sub(), ...i64C(15), ...i64ShrS(), ...i32WrapI64(), ...i32Store(0, 2),
        ...lGet(12), ...lGet(32), ...i32Add(), ...lGet(46), ...lGet(51), ...i64Mul(), ...lGet(47), ...lGet(50), ...i64Mul(), ...i64Add(), ...lGet(48), ...lGet(53), ...i64Mul(), ...i64Add(), ...lGet(49), ...lGet(52), ...i64Mul(), ...i64Sub(), ...i64C(15), ...i64ShrS(), ...i32WrapI64(), ...i32Store(4, 2),
        ...lGet(12), ...lGet(32), ...i32Add(), ...lGet(46), ...lGet(52), ...i64Mul(), ...lGet(47), ...lGet(53), ...i64Mul(), ...i64Sub(), ...lGet(48), ...lGet(50), ...i64Mul(), ...i64Add(), ...lGet(49), ...lGet(51), ...i64Mul(), ...i64Add(), ...i64C(15), ...i64ShrS(), ...i32WrapI64(), ...i32Store(8, 2),
        ...lGet(12), ...lGet(32), ...i32Add(), ...lGet(46), ...lGet(53), ...i64Mul(), ...lGet(47), ...lGet(52), ...i64Mul(), ...i64Add(), ...lGet(48), ...lGet(51), ...i64Mul(), ...i64Sub(), ...lGet(49), ...lGet(50), ...i64Mul(), ...i64Add(), ...i64C(15), ...i64ShrS(), ...i32WrapI64(), ...i32Store(12, 2),
        // encode_2i Q & K
        ...lGet(11), ...lGet(32), ...i32Add(), ...lGet(16), ...lGet(17), ...lGet(18),
        ...lGet(13), ...lGet(28), ...i32Add(), ...lGet(14), ...lGet(28), ...i32C(2), ...i32Shl(), ...i32Add(), ...call(10),
        ...lGet(12), ...lGet(32), ...i32Add(), ...lGet(16), ...lGet(17), ...lGet(18),
        ...lGet(4), ...lGet(33), ...i32C(7), ...i32Shl(), ...i32Add(), ...lGet(28), ...i32Add(),
        ...lGet(5), ...lGet(33), ...i32C(7), ...i32Shl(), ...lGet(28), ...i32Add(), ...i32C(2), ...i32Shl(), ...i32Add(), ...call(10),
        // Copy V[hb*4 .. hb*4+4] into V_hist[ring]
        ...lGet(6), ...lGet(33), ...i32C(11), ...i32Shl(), ...i32Add(), ...lGet(32), ...i32Add(), ...lGet(10), ...lGet(32), ...i32Add(), ...v128Load(0, 2), ...v128Store(0, 2),
        ...lGet(27), ...i32C(1), ...i32Add(), ...lTee(27), ...i32C(8), ...i32LtS(), ...brIf(0),
      ...end(),
      // 2. S^3 9-class ReLU^2 rational attention
      ...i32C(SCR_HEAD_BASE), ...lGet(22), ...i32C(10), ...i32Shl(), ...i32Add(), ...lSet(31),
      ...i64C(0), ...lSet(36), ...i32C(0), ...lSet(25),
      ...loop(),
        ...lGet(24), ...lGet(25), ...i32Add(), ...i32C(S3_WIN - 1), ...i32And(), ...lSet(29),
        ...i64C(0), ...lSet(34), ...i32C(0), ...lSet(27),
        ...loop(),
          ...lGet(22), ...i32C(3), ...i32Shl(), ...lGet(27), ...i32Add(), ...lSet(28),
          ...lGet(1), ...lGet(13), ...lGet(28), ...i32Add(), ...i32Load8U(0), ...i32C(120), ...i32Mul(),
          ...lGet(4), ...lGet(29), ...i32C(7), ...i32Shl(), ...i32Add(), ...lGet(28), ...i32Add(), ...i32Load8U(0), ...i32Add(), ...i32Add(), ...i32Load8U(0), ...lSet(30),
          ...lGet(14), ...lGet(28), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0),
          ...lGet(5), ...lGet(29), ...i32C(7), ...i32Shl(), ...lGet(28), ...i32Add(), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...i64Mul(),
          ...lGet(0), ...lGet(22), ...i32C(9), ...i32Mul(), ...lGet(30), ...i32Add(), ...i32C(1), ...i32Shl(), ...i32Add(), ...i64Load16S(0), ...i64Mul(),
          ...lGet(34), ...i64Add(), ...lSet(34),
          ...lGet(27), ...i32C(1), ...i32Add(), ...lTee(27), ...i32C(8), ...i32LtS(), ...brIf(0),
        ...end(),
        ...lGet(34), ...i64C(24), ...i64ShrS(), ...lSet(35),
        ...lGet(35), ...i64C(0), ...i64LtS(), ...iff(), ...i64C(0), ...lSet(35), ...end(),
        ...lGet(35), ...i64C(524288), ...i64GtS(), ...iff(), ...i64C(524288), ...lSet(35), ...end(),
        ...lGet(35), ...lGet(35), ...i64Mul(), ...lTee(35),
        ...lGet(31), ...lGet(25), ...i32C(3), ...i32Shl(), ...i32Add(), ...lGet(35), ...i64Store(0, 3),
        ...lGet(36), ...i64Add(), ...lSet(36),
        ...lGet(25), ...i32C(1), ...i32Add(), ...lTee(25), ...lGet(23), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(36), ...i64C(167772), ...i64Add(), ...lSet(37),
      // 3. V11-F norms & kh/qh
      ...i64C(1678), ...lSet(38), ...i64C(1678), ...lSet(39), ...i32C(0), ...lSet(26),
      ...loop(),
        ...lGet(22), ...i32C(5), ...i32Shl(), ...lGet(26), ...i32Add(), ...i32C(2), ...i32Shl(), ...lSet(32),
        ...lGet(12), ...lGet(32), ...i32Add(), ...i64Load32S(0), ...lTee(34), ...lGet(34), ...i64Mul(), ...lGet(38), ...i64Add(), ...lSet(38),
        ...lGet(11), ...lGet(32), ...i32Add(), ...i64Load32S(0), ...lTee(34), ...lGet(34), ...i64Mul(), ...lGet(39), ...i64Add(), ...lSet(39),
        ...lGet(26), ...i32C(1), ...i32Add(), ...lTee(26), ...i32C(32), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(38), ...call(0), ...lSet(40), ...lGet(40), ...i64Eqz(), ...iff(), ...i64C(1), ...lSet(40), ...end(),
      ...lGet(39), ...call(0), ...lSet(41), ...lGet(41), ...i64Eqz(), ...iff(), ...i64C(1), ...lSet(41), ...end(),
      ...i32C(0), ...lSet(26),
      ...loop(),
        ...lGet(22), ...i32C(5), ...i32Shl(), ...lGet(26), ...i32Add(), ...i32C(2), ...i32Shl(), ...lSet(32),
        ...lGet(31), ...i32C(512), ...i32Add(), ...lGet(26), ...i32C(3), ...i32Shl(), ...i32Add(),
        ...lGet(12), ...lGet(32), ...i32Add(), ...i64Load32S(0), ...i64C(4096), ...i64Mul(), ...lGet(40), ...i64DivS(), ...i64Store(0, 3),
        ...lGet(31), ...i32C(768), ...i32Add(), ...lGet(26), ...i32C(3), ...i32Shl(), ...i32Add(),
        ...lGet(11), ...lGet(32), ...i32Add(), ...i64Load32S(0), ...i64C(4096), ...i64Mul(), ...lGet(41), ...i64DivS(), ...i64Store(0, 3),
        ...lGet(26), ...i32C(1), ...i32Add(), ...lTee(26), ...i32C(32), ...i32LtS(), ...brIf(0),
      ...end(),
      // 4. Per-channel S^3 weighted sum + V11-F update
      ...i32C(0), ...lSet(25),
      ...loop(),
        ...lGet(22), ...i32C(5), ...i32Shl(), ...lGet(25), ...i32Add(), ...lSet(32),
        ...i64C(0), ...lSet(34), ...i32C(0), ...lSet(26),
        ...loop(),
          ...lGet(31), ...lGet(26), ...i32C(3), ...i32Shl(), ...i32Add(), ...i64Load(0, 3), ...lTee(35),
          ...i64C(0), ...i64GtS(), ...iff(),
            ...lGet(24), ...lGet(26), ...i32Add(), ...i32C(S3_WIN - 1), ...i32And(), ...lSet(29),
            ...lGet(34), ...lGet(35), ...lGet(6), ...lGet(29), ...i32C(9), ...i32Shl(), ...lGet(32), ...i32Add(), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...i64Mul(), ...i64Add(), ...lSet(34),
          ...end(),
          ...lGet(26), ...i32C(1), ...i32Add(), ...lTee(26), ...lGet(23), ...i32LtS(), ...brIf(0),
        ...end(),
        ...lGet(34), ...lGet(37), ...i64DivS(), ...lSet(34),
        ...i64C(0), ...lSet(42), ...i32C(0), ...lSet(26),
        ...loop(),
          ...lGet(7), ...lGet(32), ...i32C(5), ...i32Shl(), ...lGet(26), ...i32Add(), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0),
          ...lGet(31), ...i32C(512), ...i32Add(), ...lGet(26), ...i32C(3), ...i32Shl(), ...i32Add(), ...i64Load(0, 3), ...i64Mul(),
          ...i64C(12), ...i64ShrS(), ...lGet(42), ...i64Add(), ...lSet(42),
          ...lGet(26), ...i32C(1), ...i32Add(), ...lTee(26), ...i32C(32), ...i32LtS(), ...brIf(0),
        ...end(),
        ...lGet(10), ...lGet(32), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...lGet(42), ...i64Sub(), ...lSet(43),
        ...lGet(43), ...i64C(0), ...i64LtS(), ...iff(I64), ...i64C(0), ...lGet(43), ...i64Sub(), ...els(), ...lGet(43), ...end(),
        ...i64C(4), ...i64ShrS(), ...lSet(44),
        ...lGet(44), ...i64C(16384), ...i64GtS(), ...iff(), ...i64C(16384), ...lSet(44), ...end(),
        ...lGet(44), ...lGet(44), ...i64Mul(), ...lGet(44), ...i64Mul(), ...lSet(44),
        ...lGet(44), ...i64C(16384), ...i64Mul(), ...i64C(16777216), ...lGet(44), ...i64Add(), ...i64DivS(), ...lGet(43), ...i64Mul(), ...i64C(15), ...i64ShrS(), ...lSet(45),
        ...i64C(0), ...lSet(42), ...i32C(0), ...lSet(26),
        ...loop(),
          ...lGet(7), ...lGet(32), ...i32C(5), ...i32Shl(), ...lGet(26), ...i32Add(), ...i32C(2), ...i32Shl(), ...i32Add(), ...lSet(30),
          ...lGet(2), ...lGet(22), ...i32C(1), ...i32Shl(), ...i32Add(), ...i64Load16S(0),
          ...lGet(30), ...i64Load32S(0), ...i64Mul(), ...i64C(15), ...i64ShrS(),
          ...lGet(45), ...lGet(31), ...i32C(512), ...i32Add(), ...lGet(26), ...i32C(3), ...i32Shl(), ...i32Add(), ...i64Load(0, 3), ...i64Mul(),
          ...i64C(12), ...i64ShrS(), ...i64Add(), ...lSet(44),
          ...lGet(44), ...i64C(-1048576), ...i64LtS(), ...iff(), ...i64C(-1048576), ...lSet(44), ...end(),
          ...lGet(44), ...i64C(1048576), ...i64GtS(), ...iff(), ...i64C(1048576), ...lSet(44), ...end(),
          ...lGet(30), ...lGet(44), ...i32WrapI64(), ...i32Store(0, 2),
          ...lGet(42), ...lGet(44), ...lGet(31), ...i32C(768), ...i32Add(), ...lGet(26), ...i32C(3), ...i32Shl(), ...i32Add(), ...i64Load(0, 3), ...i64Mul(),
          ...i64C(12), ...i64ShrS(), ...i64Add(), ...lSet(42),
          ...lGet(26), ...i32C(1), ...i32Add(), ...lTee(26), ...i32C(32), ...i32LtS(), ...brIf(0),
        ...end(),
        ...lGet(15), ...lGet(32), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(34), ...lGet(42), ...i64Add(), ...i32WrapI64(), ...i32Store(0, 2),
        ...lGet(25), ...i32C(1), ...i32Add(), ...lTee(25), ...i32C(32), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(22), ...i32C(1), ...i32Add(), ...lTee(22), ...lGet(20), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f11: rotor_step(0=R_blk, 1=qs_i16, 2=kk_i16, 3=slot_pos)
  const f11 = [
    ...vec([[1, I32], [18, I64]]),
    ...lGet(3), ...i32C(0), ...i32LeS(), ...iff(), ...ret(), ...end(),
    ...i64C(0), ...lSet(5), ...i64C(0), ...lSet(6), ...i32C(0), ...lSet(4),
    ...loop(),
      ...lGet(5), ...lGet(0), ...lGet(4), ...i32C(4), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...i64Add(), ...lSet(5),
      ...lGet(6), ...lGet(0), ...lGet(4), ...i32C(4), ...i32Shl(), ...i32Add(), ...i64Load32S(4), ...i64Add(), ...lSet(6),
      ...lGet(4), ...i32C(1), ...i32Add(), ...lTee(4), ...i32C(16), ...i32LtS(), ...brIf(0),
    ...end(),
    ...lGet(5), ...i64C(16), ...i64DivS(), ...lSet(5), ...lGet(6), ...i64C(16), ...i64DivS(), ...lSet(6), ...i32C(0), ...lSet(4),
    ...loop(),
      ...lGet(0), ...lGet(4), ...i32C(4), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...lSet(7),
      ...lGet(0), ...lGet(4), ...i32C(4), ...i32Shl(), ...i32Add(), ...i64Load32S(4), ...lSet(8),
      ...lGet(0), ...lGet(4), ...i32C(4), ...i32Shl(), ...i32Add(), ...i64Load32S(8), ...lSet(9),
      ...lGet(0), ...lGet(4), ...i32C(4), ...i32Shl(), ...i32Add(), ...i64Load32S(12), ...lSet(10),
      ...lGet(1), ...lGet(4), ...i32C(3), ...i32Shl(), ...i32Add(), ...i64Load16S(0), ...lSet(11),
      ...lGet(1), ...lGet(4), ...i32C(3), ...i32Shl(), ...i32Add(), ...i64Load16S(2), ...lSet(12),
      ...lGet(1), ...lGet(4), ...i32C(3), ...i32Shl(), ...i32Add(), ...i64Load16S(4), ...lSet(13),
      ...lGet(1), ...lGet(4), ...i32C(3), ...i32Shl(), ...i32Add(), ...i64Load16S(6), ...lSet(14),
      ...lGet(2), ...lGet(4), ...i32C(1), ...i32Shl(), ...i32Add(), ...i64Load16S(0),
      ...lGet(6), ...lGet(7), ...i64Mul(), ...lGet(5), ...lGet(8), ...i64Mul(), ...i64Sub(), ...i64Mul(), ...i64C(30), ...i64ShrS(), ...lSet(22),
      ...lGet(7), ...lGet(11), ...i64Mul(), ...lGet(8), ...lGet(12), ...i64Mul(), ...i64Sub(), ...lGet(9), ...lGet(13), ...i64Mul(), ...i64Sub(), ...lGet(10), ...lGet(14), ...i64Mul(), ...i64Sub(), ...i64C(15), ...i64ShrS(), ...lSet(15),
      ...lGet(7), ...lGet(12), ...i64Mul(), ...lGet(8), ...lGet(11), ...i64Mul(), ...i64Add(), ...lGet(9), ...lGet(14), ...i64Mul(), ...i64Add(), ...lGet(10), ...lGet(13), ...i64Mul(), ...i64Sub(), ...i64C(15), ...i64ShrS(), ...lSet(16),
      ...lGet(7), ...lGet(13), ...i64Mul(), ...lGet(8), ...lGet(14), ...i64Mul(), ...i64Sub(), ...lGet(9), ...lGet(11), ...i64Mul(), ...i64Add(), ...lGet(10), ...lGet(12), ...i64Mul(), ...i64Add(), ...i64C(15), ...i64ShrS(), ...lSet(17),
      ...lGet(7), ...lGet(14), ...i64Mul(), ...lGet(8), ...lGet(13), ...i64Mul(), ...i64Add(), ...lGet(9), ...lGet(12), ...i64Mul(), ...i64Sub(), ...lGet(10), ...lGet(11), ...i64Mul(), ...i64Add(), ...i64C(15), ...i64ShrS(), ...lSet(18),
      ...i64C(Q15_UNIT), ...lGet(15), ...i64Mul(), ...lGet(22), ...lGet(16), ...i64Mul(), ...i64Sub(), ...i64C(15), ...i64ShrS(), ...lSet(19),
      ...i64C(Q15_UNIT), ...lGet(16), ...i64Mul(), ...lGet(22), ...lGet(15), ...i64Mul(), ...i64Add(), ...i64C(15), ...i64ShrS(), ...lSet(20),
      ...i64C(Q15_UNIT), ...lGet(17), ...i64Mul(), ...lGet(22), ...lGet(18), ...i64Mul(), ...i64Sub(), ...i64C(15), ...i64ShrS(), ...lSet(21),
      ...i64C(Q15_UNIT), ...lGet(18), ...i64Mul(), ...lGet(22), ...lGet(17), ...i64Mul(), ...i64Add(), ...i64C(15), ...i64ShrS(), ...lSet(18),
      ...lGet(19), ...lGet(19), ...i64Mul(), ...lGet(20), ...lGet(20), ...i64Mul(), ...i64Add(),
      ...lGet(21), ...lGet(21), ...i64Mul(), ...i64Add(), ...lGet(18), ...lGet(18), ...i64Mul(), ...i64Add(),
      ...call(0), ...lSet(11), ...lGet(11), ...i64C(1), ...i64LtS(), ...iff(), ...i64C(1), ...lSet(11), ...end(),
      ...i32C(SCR_ROTOR), ...lGet(4), ...i32C(4), ...i32Shl(), ...i32Add(), ...lGet(19), ...i64C(Q15_UNIT), ...i64Mul(), ...lGet(11), ...i64DivS(), ...i32WrapI64(), ...i32Store(0, 2),
      ...i32C(SCR_ROTOR), ...lGet(4), ...i32C(4), ...i32Shl(), ...i32Add(), ...lGet(20), ...i64C(Q15_UNIT), ...i64Mul(), ...lGet(11), ...i64DivS(), ...i32WrapI64(), ...i32Store(4, 2),
      ...i32C(SCR_ROTOR), ...lGet(4), ...i32C(4), ...i32Shl(), ...i32Add(), ...lGet(21), ...i64C(Q15_UNIT), ...i64Mul(), ...lGet(11), ...i64DivS(), ...i32WrapI64(), ...i32Store(8, 2),
      ...i32C(SCR_ROTOR), ...lGet(4), ...i32C(4), ...i32Shl(), ...i32Add(), ...lGet(18), ...i64C(Q15_UNIT), ...i64Mul(), ...lGet(11), ...i64DivS(), ...i32WrapI64(), ...i32Store(12, 2),
      ...lGet(4), ...i32C(1), ...i32Add(), ...lTee(4), ...i32C(16), ...i32LtS(), ...brIf(0),
    ...end(),
    ...i32C(0), ...lSet(4),
    ...loop(),
      ...lGet(0), ...lGet(4), ...i32Add(), ...i32C(SCR_ROTOR), ...lGet(4), ...i32Add(), ...v128Load(0, 2), ...v128Store(0, 2),
      ...lGet(4), ...i32C(16), ...i32Add(), ...lTee(4), ...i32C(256), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f12: emb_gather_2p(0=emb_2p, 1=tok, 2=sh_emb, 3=out_ptr) — 7-entry precomputed LUT (zero calls in loop!)
  const f12 = [
    ...vec([[9, I32], [2, I64]]),
    // i32: 4=row, 5=by, 6=bit, 7=b1p, 8=b1n, 9=b2p, 10=b2n, 11=qidx, 12=lut
    // i64: 13=su_q12, 14=q
    ...lGet(0), ...lGet(1), ...i32C(row2pB(D)), ...i32Mul(), ...i32Add(), ...lSet(4),
    ...lGet(4), ...i32Load16U(4 * (D >> 3)), ...i64ExtI32U(), ...i64C(Q12), ...i64Mul(), ...lSet(13),
    ...i32C(15), ...lGet(2), ...i32Sub(), ...lSet(2),
    ...i32C(SCR_ROTOR + 256), ...lSet(12), // 7 * 4 = 28 bytes in safe scratch
    ...i32C(0), ...lSet(6),
    ...loop(),
      ...lGet(12), ...lGet(6), ...i32C(2), ...i32Shl(), ...i32Add(),
      ...lGet(6), ...i32C(3), ...i32Sub(), ...i64ExtI32S(), ...lGet(13), ...i64Mul(), ...lGet(2), ...call(1), ...i32WrapI64(), ...i32Store(0, 2),
      ...lGet(6), ...i32C(1), ...i32Add(), ...lTee(6), ...i32C(7), ...i32LtS(), ...brIf(0),
    ...end(),
    ...i32C(0), ...lSet(5),
    ...loop(),
      ...lGet(4), ...lGet(5), ...i32Add(), ...i32Load8U(0), ...lSet(7),
      ...lGet(4), ...lGet(5), ...i32Add(), ...i32Load8U(D >> 3), ...lSet(8),
      ...lGet(4), ...lGet(5), ...i32Add(), ...i32Load8U(2 * (D >> 3)), ...lSet(9),
      ...lGet(4), ...lGet(5), ...i32Add(), ...i32Load8U(3 * (D >> 3)), ...lSet(10),
      ...i32C(0), ...lSet(6),
      ...loop(),
        ...i32C(3),
        ...lGet(7), ...i32C(1), ...i32And(), ...i32C(1), ...i32Shl(), ...i32Add(),
        ...lGet(8), ...i32C(1), ...i32And(), ...i32C(1), ...i32Shl(), ...i32Sub(),
        ...lGet(9), ...i32C(1), ...i32And(), ...i32Add(),
        ...lGet(10), ...i32C(1), ...i32And(), ...i32Sub(),
        ...lSet(11),
        ...lGet(3), ...lGet(5), ...i32C(3), ...i32Shl(), ...lGet(6), ...i32Add(), ...i32C(2), ...i32Shl(), ...i32Add(),
        ...lGet(12), ...lGet(11), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
        ...lGet(7), ...i32C(1), ...i32ShrU(), ...lSet(7),
        ...lGet(8), ...i32C(1), ...i32ShrU(), ...lSet(8),
        ...lGet(9), ...i32C(1), ...i32ShrU(), ...lSet(9),
        ...lGet(10), ...i32C(1), ...i32ShrU(), ...lSet(10),
        ...lGet(6), ...i32C(1), ...i32Add(), ...lTee(6), ...i32C(8), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(5), ...i32C(1), ...i32Add(), ...lTee(5), ...i32C(D >> 3), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f13: relu2_gate(0=fg, 1=fu, 2=fh, 3=n)
  const f13 = [
    ...vec([[1, I32], [1, I64]]),
    ...i32C(0), ...lSet(4),
    ...loop(),
      ...lGet(0), ...lGet(4), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...lTee(5),
      ...i64C(0), ...i64GtS(), ...iff(),
        ...lGet(5), ...i64C(16777216), ...i64GtS(), ...iff(), ...i64C(16777216), ...lSet(5), ...end(),
        ...lGet(5), ...lGet(5), ...i64Mul(), ...i64C(12), ...i64ShrS(),
        ...lGet(1), ...lGet(4), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...lTee(5),
        ...i64C(67108864), ...i64GtS(), ...iff(), ...i64C(67108864), ...lSet(5), ...end(),
        ...lGet(5), ...i64C(-67108864), ...i64LtS(), ...iff(), ...i64C(-67108864), ...lSet(5), ...end(),
        ...lGet(5), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...lSet(5),
        ...lGet(5), ...i64C(2147483647), ...i64GtS(), ...iff(), ...i64C(2147483647), ...lSet(5), ...end(),
        ...lGet(5), ...i64C(-2147483647), ...i64LtS(), ...iff(), ...i64C(-2147483647), ...lSet(5), ...end(),
        ...lGet(2), ...lGet(4), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(5), ...i32WrapI64(), ...i32Store(0, 2),
      ...els(),
        ...lGet(2), ...lGet(4), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32C(0), ...i32Store(0, 2),
      ...end(),
      ...lGet(4), ...i32C(1), ...i32Add(), ...lTee(4), ...lGet(3), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f14: vec_add(0=a, 1=b, 2=out, 3=n) — SIMD128 i32x4.add fast path
  const f14 = [
    ...vec([[2, I32]]), // 4=i, 5=nb
    ...i32C(0), ...lSet(4),
    ...lGet(3), ...i32C(3), ...i32And(), ...i32Eqz(), ...lGet(3), ...i32C(0), ...i32GtS(), ...i32And(), ...iff(),
      ...lGet(3), ...i32C(2), ...i32Shl(), ...lSet(5),
      ...loop(),
        ...lGet(2), ...lGet(4), ...i32Add(),
        ...lGet(0), ...lGet(4), ...i32Add(), ...v128Load(0, 2),
        ...lGet(1), ...lGet(4), ...i32Add(), ...v128Load(0, 2), ...i32x4Add(), ...v128Store(0, 2),
        ...lGet(4), ...i32C(16), ...i32Add(), ...lTee(4), ...lGet(5), ...i32LtS(), ...brIf(0),
      ...end(),
    ...els(),
      ...loop(),
        ...lGet(2), ...lGet(4), ...i32C(2), ...i32Shl(), ...i32Add(),
        ...lGet(0), ...lGet(4), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
        ...lGet(1), ...lGet(4), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Add(), ...i32Store(0, 2),
        ...lGet(4), ...i32C(1), ...i32Add(), ...lTee(4), ...lGet(3), ...i32LtS(), ...brIf(0),
      ...end(),
    ...end(),
    ...end(),
  ];

  // f15: pool_inj(0=bot, 1=pool, 2=up_st, 3=w_up_i16, 4=has_up, 5=out) — D=2048
  const f15 = [
    ...vec([[2, I32]]), // 6=d, 7=bv
    ...i32C(0), ...lSet(6),
    ...loop(),
      ...lGet(0), ...lGet(6), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(7),
      ...lGet(1), ...lGet(6), ...i32C(2), ...i32Shl(), ...i32Add(),
      ...lGet(1), ...lGet(6), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lGet(7), ...i32Add(), ...i32Store(0, 2),
      ...lGet(4), ...iff(),
        ...lGet(5), ...lGet(6), ...i32C(2), ...i32Shl(), ...i32Add(),
        ...lGet(7), ...lGet(3), ...lGet(6), ...i32C(1), ...i32Shl(), ...i32Add(), ...i64Load16S(0),
        ...lGet(2), ...lGet(6), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i32WrapI64(), ...i32Add(), ...i32Store(0, 2),
      ...els(),
        ...lGet(5), ...lGet(6), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(7), ...i32Store(0, 2),
      ...end(),
      ...lGet(6), ...i32C(1), ...i32Add(), ...lTee(6), ...i32C(D), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f16: final_center(0=hn, 1=sc_i16, 2=b_i16, 3=hbar_i16, 4=hc, 5=n)
  const f16 = [
    ...vec([[1, I32]]), ...i32C(0), ...lSet(6),
    ...loop(),
      ...lGet(4), ...lGet(6), ...i32C(2), ...i32Shl(), ...i32Add(),
      ...lGet(0), ...lGet(6), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0),
      ...lGet(1), ...lGet(6), ...i32C(1), ...i32Shl(), ...i32Add(), ...i64Load16S(0), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i32WrapI64(),
      ...lGet(2), ...lGet(6), ...i32C(1), ...i32Shl(), ...i32Add(), ...i32Load16S(0), ...i32Add(),
      ...lGet(3), ...lGet(6), ...i32C(1), ...i32Shl(), ...i32Add(), ...i32Load16S(0), ...i32Sub(), ...i32Store(0, 2),
      ...lGet(6), ...i32C(1), ...i32Add(), ...lTee(6), ...lGet(5), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f17: moe_h_sc(0=hp_i32, 1=alpha, 2=V, 3=e_idx_i16, 4=sh_al, 5=sh_v, 6=hsc_i64)
  const f17 = [
    ...vec([[6, I32], [3, I64]]),
    // i32: 7=k, 8=r, 9=bi, 10=bj, 11=alR, 12=vr
    // i64: 13=hp, 14=h, 15=alSu
    ...i32C(0), ...lSet(7),
    ...loop(),
      ...lGet(3), ...lGet(7), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load16S(0), ...lSet(9),
      ...lGet(3), ...lGet(7), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load16S(2), ...lSet(10),
      ...lGet(1), ...lGet(9), ...i32C(N_2I), ...i32Mul(), ...lGet(10), ...i32Add(), ...i32C(R_E + 2), ...i32Mul(), ...i32Add(), ...lSet(11),
      ...lGet(11), ...i32Load16U(R_E), ...i64ExtI32U(), ...lSet(15),
      ...i32C(0), ...lSet(8),
      ...loop(),
        ...lGet(0), ...lGet(7), ...i32C(R_E), ...i32Mul(), ...lGet(8), ...i32Add(), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...lSet(13),
        ...i64C(0), ...lSet(14),
        ...lGet(13), ...i64C(0), ...i64GtS(), ...iff(),
          ...lGet(13), ...i64C(16777216), ...i64GtS(), ...iff(), ...i64C(16777216), ...lSet(13), ...end(),
          ...lGet(13), ...lGet(13), ...i64Mul(), ...i64C(12), ...i64ShrS(),
          ...lGet(11), ...lGet(8), ...i32Add(), ...i64Load8S(0), ...i64Mul(), ...lGet(15), ...i64Mul(),
          ...i32C(15), ...lGet(4), ...i32Sub(), ...call(1), ...lSet(14),
        ...end(),
        ...lGet(2), ...lGet(10), ...i32C(R_E), ...i32Mul(), ...lGet(8), ...i32Add(), ...i32C(R_STRIDE_1P_D), ...i32Mul(), ...i32Add(), ...lSet(12),
        ...lGet(6), ...lGet(7), ...i32C(R_E), ...i32Mul(), ...lGet(8), ...i32Add(), ...i32C(3), ...i32Shl(), ...i32Add(),
        ...lGet(14), ...lGet(12), ...i32Load16U(2 * (D >> 3)), ...i64ExtI32U(), ...i64Mul(),
        ...i32C(15), ...lGet(5), ...i32Sub(), ...call(1), ...i64Store(0, 3),
        ...lGet(8), ...i32C(1), ...i32Add(), ...lTee(8), ...i32C(R_E), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(7), ...i32C(1), ...i32Add(), ...lTee(7), ...i32C(K_MOE), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f18: pq_lut_build_i8(0=zq, 1=cent, 2=csc_u16, 3=ti8, 4=zsc, 5=sh_cent, 6=bv_shift, 7=unused) -> b_mul
  // Hoists zq[0..3] per block, uses i32 inner 4-MAC, branchless abs/max/round/clamp!
  const f18 = [
    ...vec([[9, I32], [6, I64]]),
    // i32: 8=b, 9=k, 10=i, 11=cb, 12=exp2, 13=z0, 14=z1, 15=z2, 16=z3
    // i64: 17=bsc, 18=mx, 19=v, 20=num, 21=den, 22=sgn
    ...i64C(0), ...lSet(18), ...i32C(0), ...lSet(8),
    ...loop(),
      ...lGet(2), ...lGet(8), ...i32C(1), ...i32Shl(), ...i32Add(), ...i64Load16U(0), ...lSet(17),
      ...lGet(0), ...lGet(8), ...i32C(4), ...i32Shl(), ...i32Add(), ...lTee(10),
      ...i32Load(0, 2), ...lSet(13),
      ...lGet(10), ...i32Load(4, 2), ...lSet(14),
      ...lGet(10), ...i32Load(8, 2), ...lSet(15),
      ...lGet(10), ...i32Load(12, 2), ...lSet(16),
      ...i32C(0), ...lSet(9),
      ...loop(),
        ...lGet(1), ...lGet(8), ...i32C(4), ...i32Shl(), ...lGet(9), ...i32Add(), ...i32C(2), ...i32Shl(), ...i32Add(), ...lSet(11),
        ...lGet(13), ...lGet(11), ...i32Load8S(0), ...i32Mul(),
        ...lGet(14), ...lGet(11), ...i32Load8S(1), ...i32Mul(), ...i32Add(),
        ...lGet(15), ...lGet(11), ...i32Load8S(2), ...i32Mul(), ...i32Add(),
        ...lGet(16), ...lGet(11), ...i32Load8S(3), ...i32Mul(), ...i32Add(),
        ...i64ExtI32S(), ...lGet(17), ...i64Mul(), ...lSet(19),
        ...i32C(SCR_TF_I64), ...lGet(8), ...i32C(4), ...i32Shl(), ...lGet(9), ...i32Add(), ...i32C(3), ...i32Shl(), ...i32Add(), ...lGet(19), ...i64Store(0, 3),
        // branchless abs & max
        ...lGet(19), ...i64C(63), ...i64ShrS(), ...lSet(22),
        ...lGet(19), ...lGet(22), ...i64Xor(), ...lGet(22), ...i64Sub(), ...lSet(19),
        ...lGet(19), ...lGet(18), ...lGet(19), ...lGet(18), ...i64GtS(), ...select(), ...lSet(18),
        ...lGet(9), ...i32C(1), ...i32Add(), ...lTee(9), ...i32C(16), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(8), ...i32C(1), ...i32Add(), ...lTee(8), ...i32C(PQ_B), ...i32LtS(), ...brIf(0),
    ...end(),
    ...i64C(1), ...lGet(18), ...lGet(18), ...i64Eqz(), ...select(), ...lSet(18),
    // Normalized 1-division reciprocal (exact match to uor_tg1_export_pack.cu!)
    ...i32C(64), ...lGet(18), ...i64Clz(), ...i32WrapI64(), ...i32Sub(), ...lTee(12),
    ...i32C(36), ...i32GtS(), ...iff(I32), ...lGet(12), ...i32C(36), ...i32Sub(), ...els(), ...i32C(0), ...end(), ...lSet(12),
    ...lGet(18), ...lGet(12), ...i64ExtI32U(), ...i64ShrU(), ...lSet(20),
    ...i64C(1), ...lGet(20), ...lGet(20), ...i64Eqz(), ...select(), ...lSet(20),
    ...i32C(64), ...lGet(20), ...i64Clz(), ...i32WrapI64(), ...i32Sub(), ...i32C(18), ...i32Add(), ...lSet(8),
    ...i64C(127), ...lGet(8), ...i64ExtI32U(), ...i64Shl(), ...lGet(20), ...i64DivU(), ...lSet(17), // inv
    ...i64C(1), ...lGet(8), ...i32C(1), ...i32Sub(), ...i64ExtI32U(), ...i64Shl(), ...lSet(21), // half
    ...i32C(0), ...lSet(10),
    ...loop(),
      ...i32C(SCR_TF_I64), ...lGet(10), ...i32C(3), ...i32Shl(), ...i32Add(), ...i64Load(0, 3),
      ...lGet(12), ...i64ExtI32U(), ...i64ShrS(), ...lGet(17), ...i64Mul(), ...lTee(19),
      ...i64C(63), ...i64ShrS(), ...lSet(22),
      ...lGet(19), ...lGet(22), ...i64Xor(), ...lGet(22), ...i64Sub(),
      ...lGet(21), ...i64Add(), ...lGet(8), ...i64ExtI32U(), ...i64ShrS(),
      ...lGet(22), ...i64Xor(), ...lGet(22), ...i64Sub(), ...lSet(19),
      ...i64C(127), ...lGet(19), ...lGet(19), ...i64C(127), ...i64GtS(), ...select(), ...lSet(19),
      ...i64C(-127), ...lGet(19), ...lGet(19), ...i64C(-127), ...i64LtS(), ...select(), ...lSet(19),
      ...lGet(3), ...lGet(10), ...i32Add(), ...lGet(19), ...i32WrapI64(), ...i32Store8(0),
      ...lGet(10), ...i32C(1), ...i32Add(), ...lTee(10), ...i32C(PQ_B * PQ_K), ...i32LtS(), ...brIf(0),
    ...end(),
    // b_mul
    ...i32C(15), ...lGet(5), ...i32Sub(), ...lGet(6), ...i32Sub(), ...lSet(12),
    ...lGet(18), ...lGet(4), ...i64ExtI32S(), ...i64Mul(), ...lSet(21),
    ...lGet(21), ...i64C(0), ...i64GtS(), ...iff(I32),
      ...i64C(127n * 4096n * 65536n), ...lSet(20),
      ...lGet(12), ...i32C(0), ...i32GeS(), ...iff(),
        ...lGet(12), ...i32C(28), ...i32GtS(), ...iff(),
          ...lGet(21), ...lGet(12), ...i32C(28), ...i32Sub(), ...i64ExtI32U(), ...i64ShrU(), ...lSet(21),
          ...i32C(28), ...lSet(12),
        ...end(),
        ...lGet(20), ...lGet(12), ...i64ExtI32U(), ...i64Shl(), ...lSet(20),
      ...els(),
        ...i32C(0), ...lGet(12), ...i32Sub(), ...lTee(12), ...i32C(63), ...i32GeS(), ...iff(), ...i64C(0), ...lSet(20),
        ...els(), ...lGet(20), ...lGet(12), ...i64ExtI32U(), ...i64ShrU(), ...lSet(20), ...end(),
      ...end(),
      ...lGet(21), ...i64Eqz(), ...iff(I32), ...i32C(32767),
      ...els(),
        ...lGet(20), ...lGet(21), ...i64DivU(), ...lTee(19), ...i64C(32767), ...i64GtU(), ...iff(I32), ...i32C(32767), ...els(), ...lGet(19), ...i32WrapI64(), ...end(),
      ...end(),
    ...els(), ...i32C(0), ...end(),
    ...end(),
  ];

  // f19: cl_perm_apply(0=x, 1=y, 2=perm, 3=sign, 4=inv, 5=f, 6=use_inv, 7=dim)
  const f19 = [
    ...vec([[3, I32]]), // 8=sl, 9=j, 10=v
    ...lGet(6), ...iff(), ...lGet(4), ...lGet(5), ...i32Add(), ...i32Load8U(0), ...lSet(5), ...end(),
    ...i32C(0), ...lSet(8),
    ...loop(),
      ...i32C(0), ...lSet(9),
      ...loop(),
        ...lGet(0), ...lGet(8), ...lGet(2), ...lGet(5), ...i32C(3), ...i32Shl(), ...lGet(9), ...i32Add(), ...i32Add(), ...i32Load8U(0), ...i32Add(), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(10),
        ...lGet(1), ...lGet(8), ...lGet(9), ...i32Add(), ...i32C(2), ...i32Shl(), ...i32Add(),
        ...lGet(3), ...lGet(5), ...i32C(3), ...i32Shl(), ...lGet(9), ...i32Add(), ...i32Add(), ...i32Load8S(0), ...i32C(0), ...i32GeS(), ...iff(I32), ...lGet(10), ...els(), ...i32C(0), ...lGet(10), ...i32Sub(), ...end(),
        ...i32Store(0, 2),
        ...lGet(9), ...i32C(1), ...i32Add(), ...lTee(9), ...i32C(8), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(8), ...i32C(8), ...i32Add(), ...lTee(8), ...lGet(7), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f20: cl_blend(0=hu, 1=u, 2=fg_q12, 3=out, 4=dim)
  const f20 = [
    ...vec([[1, I32], [1, I64]]),
    ...i32C(0), ...lSet(5),
    ...loop(),
      ...lGet(0), ...lGet(5), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...lSet(6),
      ...lGet(3), ...lGet(5), ...i32C(2), ...i32Shl(), ...i32Add(),
      ...lGet(6), ...lGet(2), ...i64ExtI32S(), ...lGet(1), ...lGet(5), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...lGet(6), ...i64Sub(), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i64Add(), ...i32WrapI64(), ...i32Store(0, 2),
      ...lGet(5), ...i32C(1), ...i32Add(), ...lTee(5), ...lGet(4), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f21: pool_fin(0=pool, 1=hu, 2=dim)
  const f21 = [
    ...vec([[1, I32]]), ...i32C(0), ...lSet(3),
    ...loop(),
      ...lGet(1), ...lGet(3), ...i32C(2), ...i32Shl(), ...i32Add(),
      ...lGet(0), ...lGet(3), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32C(4), ...i32ShrS(), ...i32Store(0, 2),
      ...lGet(0), ...lGet(3), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32C(0), ...i32Store(0, 2),
      ...lGet(3), ...i32C(1), ...i32Add(), ...lTee(3), ...lGet(2), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f22: merge_heaps(0=heapsBase, 1=wHszBase, 2=W, 3=outCands, 4=gHeapS, 5=gHeapT)
  const f22 = [
    ...vec([[12, I32]]),
    // 6=w, 7=i, 8=hsz, 9=hsOff, 10=sc, 11=tk, 12=hs, 13=c, 14=p, 15=sm, 16=r, 17=t
    ...i32C(0), ...lSet(12), ...i32C(0), ...lSet(6),
    ...lGet(2), ...i32C(0), ...i32GtS(), ...iff(),
    ...loop(),
      ...lGet(1), ...lGet(6), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(8),
      ...lGet(0), ...lGet(6), ...i32C(2112), ...i32Mul(), ...i32Add(), ...lSet(9),
      ...lGet(8), ...i32C(0), ...i32GtS(), ...iff(),
      ...i32C(0), ...lSet(7),
      ...loop(),
        ...lGet(9), ...lGet(7), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(10),
        ...lGet(9), ...lGet(7), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(1024, 2), ...lSet(11),
        ...lGet(12), ...i32C(PQ_M), ...i32LtS(), ...iff(),
          ...lGet(4), ...lGet(12), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(10), ...i32Store(0, 2),
          ...lGet(5), ...lGet(12), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(11), ...i32Store(0, 2),
          ...lGet(12), ...lTee(13), ...i32C(1), ...i32Add(), ...lSet(12),
          ...blk(), ...loop(),
            ...lGet(13), ...i32Eqz(), ...brIf(1),
            ...lGet(13), ...i32C(1), ...i32Sub(), ...i32C(1), ...i32ShrS(), ...lSet(14),
            ...lGet(4), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
            ...lGet(4), ...lGet(14), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32LtS(),
            ...lGet(4), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
            ...lGet(4), ...lGet(14), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Eq(),
            ...lGet(5), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
            ...lGet(5), ...lGet(14), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32GtS(), ...i32And(),
            ...i32Or(), ...iff(),
              ...lGet(4), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(17),
              ...lGet(4), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(4), ...lGet(14), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
              ...lGet(4), ...lGet(14), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(17), ...i32Store(0, 2),
              ...lGet(5), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(17),
              ...lGet(5), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(5), ...lGet(14), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
              ...lGet(5), ...lGet(14), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(17), ...i32Store(0, 2),
              ...lGet(14), ...lSet(13), ...br(1),
            ...end(),
          ...end(), ...end(),
        ...els(),
          ...lGet(10), ...lGet(4), ...i32Load(0, 2), ...i32GtS(),
          ...lGet(10), ...lGet(4), ...i32Load(0, 2), ...i32Eq(),
          ...lGet(11), ...lGet(5), ...i32Load(0, 2), ...i32LtS(), ...i32And(), ...i32Or(), ...iff(),
            ...lGet(4), ...lGet(10), ...i32Store(0, 2),
            ...lGet(5), ...lGet(11), ...i32Store(0, 2),
            ...i32C(0), ...lSet(13),
            ...blk(), ...loop(),
              ...lGet(13), ...i32C(1), ...i32Shl(), ...i32C(1), ...i32Add(), ...lTee(14), ...i32C(PQ_M), ...i32GeS(), ...brIf(1),
              ...lGet(14), ...lSet(15),
              ...lGet(14), ...i32C(1), ...i32Add(), ...lTee(16), ...i32C(PQ_M), ...i32LtS(), ...iff(),
                ...lGet(4), ...lGet(16), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                ...lGet(4), ...lGet(14), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32LtS(),
                ...lGet(4), ...lGet(16), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                ...lGet(4), ...lGet(14), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Eq(),
                ...lGet(5), ...lGet(16), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                ...lGet(5), ...lGet(14), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32GtS(), ...i32And(),
                ...i32Or(), ...iff(), ...lGet(16), ...lSet(15), ...end(),
              ...end(),
              ...lGet(4), ...lGet(15), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
              ...lGet(4), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32LtS(),
              ...lGet(4), ...lGet(15), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
              ...lGet(4), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Eq(),
              ...lGet(5), ...lGet(15), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
              ...lGet(5), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32GtS(), ...i32And(),
              ...i32Or(), ...iff(),
                ...lGet(4), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(17),
                ...lGet(4), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(4), ...lGet(15), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
                ...lGet(4), ...lGet(15), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(17), ...i32Store(0, 2),
                ...lGet(5), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(17),
                ...lGet(5), ...lGet(13), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(5), ...lGet(15), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
                ...lGet(5), ...lGet(15), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(17), ...i32Store(0, 2),
                ...lGet(15), ...lSet(13), ...br(1),
              ...end(),
            ...end(), ...end(),
          ...end(),
        ...end(),
        ...lGet(7), ...i32C(1), ...i32Add(), ...lTee(7), ...lGet(8), ...i32LtS(), ...brIf(0),
      ...end(),
      ...end(),
      ...lGet(6), ...i32C(1), ...i32Add(), ...lTee(6), ...lGet(2), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
    ...lGet(12), ...i32C(0), ...i32GtS(), ...iff(),
    ...i32C(0), ...lSet(7),
    ...loop(),
      ...lGet(3), ...lGet(7), ...i32C(2), ...i32Shl(), ...i32Add(),
      ...lGet(5), ...lGet(7), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
      ...lGet(7), ...i32C(1), ...i32Add(), ...lTee(7), ...lGet(12), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
    ...end(),
  ];

  // f23: matvec_1p_bN(0=W, 1=rowStride, 2=xpBase, 3=xnBase, 4=outBase, 5=r0, 6=r1, 7=cols, 8=ap, 9=ascBase, 10=sh, 11=B, 12=xStride, 13=outStride)
  const f23 = [
    ...vec([[13, I32], [2, I64], [10, V128]]),
    // I32: 14=nBytes, 15=r, 16=row, 17=wSc, 18=b, 19=xp, 20=xn, 21=asc, 22=p, 23=i, 24=n2, 25=n3, 26=shEff
    // I64: 27=dot, 28=acc
    // V128: 29=wp, 30=wn, 31=xpb, 32=xnb, 33=a0, 34=a1, 35=a2, 36=a3, 37=accV, 38=tmpV
    ...lGet(7), ...i32C(3), ...i32ShrU(), ...lSet(14),
    ...lGet(14), ...i32C(1), ...i32Shl(), ...lTee(24), ...lGet(14), ...i32Add(), ...lSet(25),
    ...i32C(15), ...lGet(10), ...i32Sub(), ...lSet(26),
    ...lGet(5), ...lSet(15),
    ...lGet(5), ...lGet(6), ...i32GeS(), ...lGet(11), ...i32C(0), ...i32LeS(), ...i32Or(), ...iff(), ...ret(), ...end(),
    ...loop(), // r = r0..r1-1
      ...lGet(0), ...lGet(15), ...lGet(1), ...i32Mul(), ...i32Add(), ...lSet(16),
      ...lGet(16), ...lGet(24), ...i32Add(), ...i32Load16U(0), ...lSet(17),
      ...i32C(0), ...lSet(18),
      ...loop(), // b = 0..B-1 (row stays L1D-hot across all B tokens!)
        ...lGet(2), ...lGet(18), ...lGet(12), ...i32Mul(), ...i32Add(), ...lSet(19),
        ...lGet(3), ...lGet(18), ...lGet(12), ...i32Mul(), ...i32Add(), ...lSet(20),
        ...lGet(9), ...lGet(18), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(21),
        ...i64C(0), ...lSet(27),
        ...lGet(8), ...i32C(4), ...i32Eq(), ...lGet(14), ...i32C(15), ...i32And(), ...i32Eqz(), ...i32And(), ...iff(),
          ...i32C(0), ...i16x8Splat(), ...lTee(33), ...lTee(34), ...lTee(35), ...lSet(36),
          ...i32C(0), ...lSet(23),
          ...loop(),
            ...lGet(16), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(29),
            ...lGet(16), ...lGet(14), ...i32Add(), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(30),
            ...[0, 14, 24, 25].flatMap((pOffLoc, p) => [
              ...lGet(19), ...(pOffLoc ? [...lGet(pOffLoc), ...i32Add()] : []), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(31),
              ...lGet(20), ...(pOffLoc ? [...lGet(pOffLoc), ...i32Add()] : []), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(32),
              ...popDiffExtAdd(29, 30, 31, 32, 33 + p),
            ]),
            ...lGet(23), ...i32C(16), ...i32Add(), ...lTee(23), ...lGet(14), ...i32LtS(), ...brIf(0),
          ...end(),
          ...hsumToI64(33, 38),
          ...hsumToI64(34, 38), ...i64C(1), ...i64Shl(), ...i64Add(),
          ...hsumToI64(35, 38), ...i64C(2), ...i64Shl(), ...i64Add(),
          ...hsumToI64(36, 38), ...i64C(3), ...i64Shl(), ...i64Add(),
          ...lSet(27),
        ...els(),
          ...i32C(0), ...lSet(22),
          ...loop(),
            ...i64C(0), ...lSet(28),
            ...lGet(14), ...i32C(15), ...i32And(), ...i32Eqz(), ...iff(),
              ...i32C(0), ...i16x8Splat(), ...lSet(37), ...i32C(0), ...lSet(23),
              ...loop(),
                ...lGet(16), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(29),
                ...lGet(16), ...lGet(14), ...i32Add(), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(30),
                ...lGet(19), ...lGet(22), ...lGet(14), ...i32Mul(), ...i32Add(), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(31),
                ...lGet(20), ...lGet(22), ...lGet(14), ...i32Mul(), ...i32Add(), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(32),
                ...popDiffExtAdd(29, 30, 31, 32, 37),
                ...lGet(23), ...i32C(16), ...i32Add(), ...lTee(23), ...lGet(14), ...i32LtS(), ...brIf(0),
              ...end(),
              ...hsumToI64(37, 38), ...lSet(28),
            ...els(),
              ...i32C(0), ...lSet(23),
              ...loop(),
                ...lGet(16), ...lGet(23), ...i32Add(), ...i32Load8U(0), ...lGet(19), ...lGet(22), ...lGet(14), ...i32Mul(), ...i32Add(), ...lGet(23), ...i32Add(), ...i32Load8U(0), ...i32And(), ...i32Popcnt(),
                ...lGet(16), ...lGet(14), ...i32Add(), ...lGet(23), ...i32Add(), ...i32Load8U(0), ...lGet(20), ...lGet(22), ...lGet(14), ...i32Mul(), ...i32Add(), ...lGet(23), ...i32Add(), ...i32Load8U(0), ...i32And(), ...i32Popcnt(), ...i32Add(),
                ...lGet(16), ...lGet(23), ...i32Add(), ...i32Load8U(0), ...lGet(20), ...lGet(22), ...lGet(14), ...i32Mul(), ...i32Add(), ...lGet(23), ...i32Add(), ...i32Load8U(0), ...i32And(), ...i32Popcnt(), ...i32Sub(),
                ...lGet(16), ...lGet(14), ...i32Add(), ...lGet(23), ...i32Add(), ...i32Load8U(0), ...lGet(19), ...lGet(22), ...lGet(14), ...i32Mul(), ...i32Add(), ...lGet(23), ...i32Add(), ...i32Load8U(0), ...i32And(), ...i32Popcnt(), ...i32Sub(),
                ...i64ExtI32S(), ...lGet(28), ...i64Add(), ...lSet(28),
                ...lGet(23), ...i32C(1), ...i32Add(), ...lTee(23), ...lGet(14), ...i32LtS(), ...brIf(0),
              ...end(),
            ...end(),
            ...lGet(27), ...lGet(28), ...lGet(22), ...i64ExtI32U(), ...i64Shl(), ...i64Add(), ...lSet(27),
            ...lGet(22), ...i32C(1), ...i32Add(), ...lTee(22), ...lGet(8), ...i32LtS(), ...brIf(0),
          ...end(),
        ...end(),
        ...lGet(4), ...lGet(18), ...lGet(13), ...i32Mul(), ...i32Add(), ...lGet(15), ...i32C(2), ...i32Shl(), ...i32Add(),
        ...lGet(27), ...lGet(17), ...i64ExtI32U(), ...i64Mul(), ...lGet(21), ...i64ExtI32S(), ...i64Mul(), ...lGet(26), ...call(1), ...i32WrapI64(), ...i32Store(0, 2),
        ...lGet(18), ...i32C(1), ...i32Add(), ...lTee(18), ...lGet(11), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(15), ...i32C(1), ...i32Add(), ...lTee(15), ...lGet(6), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f24: matvec_2p_bN(0=W, 1=rowStride, 2=xpBase, 3=xnBase, 4=outBase, 5=r0, 6=r1, 7=cols, 8=ap, 9=ascBase, 10=sh, 11=B, 12=xStride, 13=outStride)
  const f24 = [
    ...vec([[13, I32], [3, I64], [15, V128]]),
    // I32: 14=nBytes, 15=r, 16=row, 17=wSc, 18=b, 19=xp, 20=xn, 21=asc, 22=p, 23=i, 24=n2, 25=n3, 26=shEff
    // I64: 27=d1, 28=d2, 29=dt
    // V128: 30=wp, 31=wn, 32=xpb, 33=xnb, 34..37=a1_0..3, 38..41=a2_0..3, 42=ac1, 43=ac2, 44=tmpV
    ...lGet(7), ...i32C(3), ...i32ShrU(), ...lSet(14),
    ...lGet(14), ...i32C(1), ...i32Shl(), ...lTee(24), ...lGet(14), ...i32Add(), ...lSet(25),
    ...i32C(15), ...lGet(10), ...i32Sub(), ...lSet(26),
    ...lGet(5), ...lSet(15),
    ...lGet(5), ...lGet(6), ...i32GeS(), ...lGet(11), ...i32C(0), ...i32LeS(), ...i32Or(), ...iff(), ...ret(), ...end(),
    ...loop(),
      ...lGet(0), ...lGet(15), ...lGet(1), ...i32Mul(), ...i32Add(), ...lSet(16),
      ...lGet(16), ...lGet(14), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load16U(0), ...lSet(17),
      ...i32C(0), ...lSet(18),
      ...loop(),
        ...lGet(2), ...lGet(18), ...lGet(12), ...i32Mul(), ...i32Add(), ...lSet(19),
        ...lGet(3), ...lGet(18), ...lGet(12), ...i32Mul(), ...i32Add(), ...lSet(20),
        ...lGet(9), ...lGet(18), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(21),
        ...i64C(0), ...lSet(27), ...i64C(0), ...lSet(28),
        ...lGet(8), ...i32C(4), ...i32Eq(), ...lGet(14), ...i32C(15), ...i32And(), ...i32Eqz(), ...i32And(), ...iff(),
          ...i32C(0), ...i16x8Splat(), ...lTee(34), ...lTee(35), ...lTee(36), ...lTee(37), ...lTee(38), ...lTee(39), ...lTee(40), ...lSet(41),
          ...i32C(0), ...lSet(23),
          ...loop(),
            ...lGet(16), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(30),
            ...lGet(16), ...lGet(14), ...i32Add(), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(31),
            ...[0, 14, 24, 25].flatMap((pOffLoc, p) => [
              ...lGet(19), ...(pOffLoc ? [...lGet(pOffLoc), ...i32Add()] : []), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(32),
              ...lGet(20), ...(pOffLoc ? [...lGet(pOffLoc), ...i32Add()] : []), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(33),
              ...popDiffExtAdd(30, 31, 32, 33, 34 + p),
            ]),
            ...lGet(16), ...lGet(24), ...i32Add(), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(30),
            ...lGet(16), ...lGet(25), ...i32Add(), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(31),
            ...[0, 14, 24, 25].flatMap((pOffLoc, p) => [
              ...lGet(19), ...(pOffLoc ? [...lGet(pOffLoc), ...i32Add()] : []), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(32),
              ...lGet(20), ...(pOffLoc ? [...lGet(pOffLoc), ...i32Add()] : []), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(33),
              ...popDiffExtAdd(30, 31, 32, 33, 38 + p),
            ]),
            ...lGet(23), ...i32C(16), ...i32Add(), ...lTee(23), ...lGet(14), ...i32LtS(), ...brIf(0),
          ...end(),
          ...hsumToI64(34, 44),
          ...hsumToI64(35, 44), ...i64C(1), ...i64Shl(), ...i64Add(),
          ...hsumToI64(36, 44), ...i64C(2), ...i64Shl(), ...i64Add(),
          ...hsumToI64(37, 44), ...i64C(3), ...i64Shl(), ...i64Add(), ...lSet(27),
          ...hsumToI64(38, 44),
          ...hsumToI64(39, 44), ...i64C(1), ...i64Shl(), ...i64Add(),
          ...hsumToI64(40, 44), ...i64C(2), ...i64Shl(), ...i64Add(),
          ...hsumToI64(41, 44), ...i64C(3), ...i64Shl(), ...i64Add(), ...lSet(28),
        ...els(),
          ...i32C(0), ...lSet(22),
          ...loop(),
            ...i32C(0), ...i16x8Splat(), ...lSet(42), ...i32C(0), ...i16x8Splat(), ...lSet(43), ...i32C(0), ...lSet(23),
            ...loop(),
              ...lGet(19), ...lGet(22), ...lGet(14), ...i32Mul(), ...i32Add(), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(32),
              ...lGet(20), ...lGet(22), ...lGet(14), ...i32Mul(), ...i32Add(), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(33),
              ...lGet(16), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(30),
              ...lGet(16), ...lGet(14), ...i32Add(), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(31),
              ...popDiffExtAdd(30, 31, 32, 33, 42),
              ...lGet(16), ...lGet(24), ...i32Add(), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(30),
              ...lGet(16), ...lGet(25), ...i32Add(), ...lGet(23), ...i32Add(), ...v128Load(0, 0), ...lSet(31),
              ...popDiffExtAdd(30, 31, 32, 33, 43),
              ...lGet(23), ...i32C(16), ...i32Add(), ...lTee(23), ...lGet(14), ...i32LtS(), ...brIf(0),
            ...end(),
            ...hsumToI64(42, 44), ...lGet(22), ...i64ExtI32U(), ...i64Shl(), ...lGet(27), ...i64Add(), ...lSet(27),
            ...hsumToI64(43, 44), ...lGet(22), ...i64ExtI32U(), ...i64Shl(), ...lGet(28), ...i64Add(), ...lSet(28),
            ...lGet(22), ...i32C(1), ...i32Add(), ...lTee(22), ...lGet(8), ...i32LtS(), ...brIf(0),
          ...end(),
        ...end(),
        ...lGet(27), ...i64C(1), ...i64Shl(), ...lGet(28), ...i64Add(), ...lSet(29),
        ...lGet(4), ...lGet(18), ...lGet(13), ...i32Mul(), ...i32Add(), ...lGet(15), ...i32C(2), ...i32Shl(), ...i32Add(),
        ...lGet(29), ...lGet(17), ...i64ExtI32U(), ...i64Mul(), ...lGet(21), ...i64ExtI32S(), ...i64Mul(), ...lGet(26), ...call(1), ...i32WrapI64(), ...i32Store(0, 2),
        ...lGet(18), ...i32C(1), ...i32Add(), ...lTee(18), ...lGet(11), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(15), ...i32C(1), ...i32Add(), ...lTee(15), ...lGet(6), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f25: pq_scan_tiles_bN(0=pqCodes, 1=ti8Base, 2=bvocab, 3=bMulBase, 4=t0, 5=t1, 6=heapsBase, 7=hszOutBase, 8=B, 9=heapTokStride, 10=hszTokStride)
  // Streams 2 MiB pqCodes from L3 ONCE across all B tokens! Uses hp+2048..2079 for v128 temp and hp+2080..2095 for per-token (hs,minSc,thresh).
  const f25 = [
    ...vec([[19, I32], [7, V128]]),
    // I32: 11=tile, 12=b, 13=bp, 14=pqPtr, 15=tiPtr, 16=mask, 17=lane, 18=sc, 19=tk, 20=hp, 21=hs, 22=minSc, 23=c, 24=p, 25=sm, 26=t, 27=bMul, 28=bBias, 29=th
    // V128: 30=vMask0f, 31=vAccLo, 32=vAccHi, 33=vCode, 34=vLut, 35=vRes, 36=vThresh
    ...lGet(4), ...lGet(5), ...i32GeS(), ...lGet(8), ...i32C(0), ...i32LeS(), ...i32Or(), ...iff(), ...ret(), ...end(),
    ...i32C(0x0f), ...i8x16Splat(), ...lSet(30),
    // init per-token heap state (hs=0 @ +2080, minSc=INT_MIN @ +2084, thresh=-32768 @ +2088)
    ...i32C(0), ...lSet(12),
    ...loop(),
      ...lGet(6), ...lGet(12), ...lGet(9), ...i32Mul(), ...i32Add(), ...lTee(20),
      ...i32C(0), ...i32Store(2080, 2),
      ...lGet(20), ...i32C(-2147483648), ...i32Store(2084, 2),
      ...lGet(20), ...i32C(-32768), ...i32Store(2088, 2),
      ...lGet(12), ...i32C(1), ...i32Add(), ...lTee(12), ...lGet(8), ...i32LtS(), ...brIf(0),
    ...end(),
    ...lGet(4), ...lSet(11),
    ...loop(), // tile = t0..t1-1 (each 1 KB tile stays L1D-hot for all B tokens!)
      ...i32C(0), ...lSet(12),
      ...loop(), // b = 0..B-1
        ...lGet(6), ...lGet(12), ...lGet(9), ...i32Mul(), ...i32Add(), ...lSet(20),
        ...lGet(20), ...i32Load(2088, 2), ...i16x8Splat(), ...lSet(36),
        ...i32C(0), ...i16x8Splat(), ...lSet(31), ...i32C(0), ...i16x8Splat(), ...lSet(32),
        ...lGet(0), ...lGet(11), ...i32C(10), ...i32Shl(), ...i32Add(), ...lSet(14),
        ...lGet(1), ...lGet(12), ...i32C(11), ...i32Shl(), ...i32Add(), ...lSet(15),
        ...i32C(0), ...lSet(13),
        ...loop(),
          ...lGet(14), ...v128Load(0, 0), ...lSet(33),
          ...lGet(15), ...v128Load(0, 0), ...lSet(34),
          ...lGet(34), ...lGet(33), ...lGet(30), ...v128And(), ...i8x16Swizzle(), ...lSet(35),
          ...lGet(31), ...lGet(35), ...i16x8ExtendLowS(), ...i16x8Add(), ...lSet(31),
          ...lGet(32), ...lGet(35), ...i16x8ExtendHighS(), ...i16x8Add(), ...lSet(32),
          ...lGet(15), ...v128Load(16, 0), ...lSet(34),
          ...lGet(34), ...lGet(33), ...i32C(4), ...i8x16ShrU(), ...i8x16Swizzle(), ...lSet(35),
          ...lGet(31), ...lGet(35), ...i16x8ExtendLowS(), ...i16x8Add(), ...lSet(31),
          ...lGet(32), ...lGet(35), ...i16x8ExtendHighS(), ...i16x8Add(), ...lSet(32),
          ...lGet(14), ...v128Load(16, 0), ...lSet(33),
          ...lGet(15), ...v128Load(32, 0), ...lSet(34),
          ...lGet(34), ...lGet(33), ...lGet(30), ...v128And(), ...i8x16Swizzle(), ...lSet(35),
          ...lGet(31), ...lGet(35), ...i16x8ExtendLowS(), ...i16x8Add(), ...lSet(31),
          ...lGet(32), ...lGet(35), ...i16x8ExtendHighS(), ...i16x8Add(), ...lSet(32),
          ...lGet(15), ...v128Load(48, 0), ...lSet(34),
          ...lGet(34), ...lGet(33), ...i32C(4), ...i8x16ShrU(), ...i8x16Swizzle(), ...lSet(35),
          ...lGet(31), ...lGet(35), ...i16x8ExtendLowS(), ...i16x8Add(), ...lSet(31),
          ...lGet(32), ...lGet(35), ...i16x8ExtendHighS(), ...i16x8Add(), ...lSet(32),
          ...lGet(14), ...i32C(32), ...i32Add(), ...lSet(14),
          ...lGet(15), ...i32C(64), ...i32Add(), ...lSet(15),
          ...lGet(13), ...i32C(1), ...i32Add(), ...lTee(13), ...i32C(32), ...i32LtS(), ...brIf(0),
        ...end(),
        ...lGet(31), ...lGet(36), ...i16x8GeS(), ...lGet(32), ...lGet(36), ...i16x8GeS(), ...v128Or(), ...i16x8Bitmask(), ...lTee(16),
        ...iff(),
          ...lGet(3), ...lGet(12), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lTee(27),
          ...i32C(32767), ...i32Mul(), ...i32C(16), ...i32ShrS(), ...i32C(2), ...i32Add(), ...lSet(28),
          ...lGet(20), ...lGet(31), ...v128Store(2048, 1),
          ...lGet(20), ...lGet(32), ...v128Store(2064, 1),
          ...lGet(20), ...i32Load(2080, 2), ...lSet(21),
          ...lGet(20), ...i32Load(2084, 2), ...lSet(22),
          ...i32C(0), ...lSet(17),
          ...loop(),
            ...lGet(16), ...i32C(1), ...lGet(17), ...i32C(7), ...i32And(), ...i32Shl(), ...i32And(), ...iff(),
              ...lGet(11), ...i32C(4), ...i32Shl(), ...lGet(17), ...i32Add(), ...lSet(19),
              ...lGet(20), ...lGet(17), ...i32C(1), ...i32Shl(), ...i32Add(), ...i32Load16S(2048),
              ...lGet(2), ...lGet(19), ...i32C(1), ...i32Shl(), ...i32Add(), ...i32Load16S(0), ...lGet(27), ...i32Mul(), ...i32C(16), ...i32ShrS(),
              ...i32Add(), ...lSet(18),
              ...lGet(21), ...i32C(PQ_M), ...i32LtS(), ...iff(),
                ...lGet(20), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(18), ...i32Store(0, 2),
                ...lGet(20), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(19), ...i32Store(1024, 2),
                ...lGet(21), ...lTee(23), ...i32C(1), ...i32Add(), ...lSet(21),
                ...blk(), ...loop(),
                  ...lGet(23), ...i32Eqz(), ...brIf(1),
                  ...lGet(23), ...i32C(1), ...i32Sub(), ...i32C(1), ...i32ShrS(), ...lSet(24),
                  ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                  ...lGet(20), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32LtS(),
                  ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                  ...lGet(20), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Eq(),
                  ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(1024, 2),
                  ...lGet(20), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(1024, 2), ...i32GtS(), ...i32And(),
                  ...i32Or(), ...iff(),
                    ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(26),
                    ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(20), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
                    ...lGet(20), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(26), ...i32Store(0, 2),
                    ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(1024, 2), ...lSet(26),
                    ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(20), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(1024, 2), ...i32Store(1024, 2),
                    ...lGet(20), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(26), ...i32Store(1024, 2),
                    ...lGet(24), ...lSet(23), ...br(1),
                  ...end(),
                ...end(), ...end(),
                ...lGet(21), ...i32C(PQ_M), ...i32Eq(), ...iff(),
                  ...lGet(20), ...i32Load(0, 2), ...lTee(22), ...lGet(28), ...i32Sub(), ...lTee(29),
                  ...i32C(-32768), ...i32LtS(), ...iff(), ...i32C(-32768), ...lSet(29), ...end(),
                  ...lGet(20), ...lGet(29), ...i32Store(2088, 2),
                ...end(),
              ...els(),
                ...lGet(18), ...lGet(22), ...i32GtS(),
                ...lGet(18), ...lGet(22), ...i32Eq(),
                ...lGet(19), ...lGet(20), ...i32Load(1024, 2), ...i32LtS(), ...i32And(), ...i32Or(), ...iff(),
                  ...lGet(20), ...lGet(18), ...i32Store(0, 2),
                  ...lGet(20), ...lGet(19), ...i32Store(1024, 2),
                  ...i32C(0), ...lSet(23),
                  ...blk(), ...loop(),
                    ...lGet(23), ...i32C(1), ...i32Shl(), ...i32C(1), ...i32Add(), ...lTee(24), ...i32C(PQ_M), ...i32GeS(), ...brIf(1),
                    ...lGet(24), ...lSet(25),
                    ...lGet(24), ...i32C(1), ...i32Add(), ...lTee(26), ...i32C(PQ_M), ...i32LtS(), ...iff(),
                      ...lGet(20), ...lGet(26), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                      ...lGet(20), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32LtS(),
                      ...lGet(20), ...lGet(26), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                      ...lGet(20), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Eq(),
                      ...lGet(20), ...lGet(26), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(1024, 2),
                      ...lGet(20), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(1024, 2), ...i32GtS(), ...i32And(),
                      ...i32Or(), ...iff(), ...lGet(26), ...lSet(25), ...end(),
                    ...end(),
                    ...lGet(20), ...lGet(25), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                    ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32LtS(),
                    ...lGet(20), ...lGet(25), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                    ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Eq(),
                    ...lGet(20), ...lGet(25), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(1024, 2),
                    ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(1024, 2), ...i32GtS(), ...i32And(),
                    ...i32Or(), ...iff(),
                      ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(26),
                      ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(20), ...lGet(25), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
                      ...lGet(20), ...lGet(25), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(26), ...i32Store(0, 2),
                      ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(1024, 2), ...lSet(26),
                      ...lGet(20), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(20), ...lGet(25), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(1024, 2), ...i32Store(1024, 2),
                      ...lGet(20), ...lGet(25), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(26), ...i32Store(1024, 2),
                      ...lGet(25), ...lSet(23), ...br(1),
                    ...end(),
                  ...end(), ...end(),
                  ...lGet(20), ...i32Load(0, 2), ...lTee(22), ...lGet(28), ...i32Sub(), ...lTee(29),
                  ...i32C(-32768), ...i32LtS(), ...iff(), ...i32C(-32768), ...lSet(29), ...end(),
                  ...lGet(20), ...lGet(29), ...i32Store(2088, 2),
                ...end(),
              ...end(),
            ...end(),
            ...lGet(17), ...i32C(1), ...i32Add(), ...lTee(17), ...i32C(16), ...i32LtS(), ...brIf(0),
          ...end(),
          ...lGet(20), ...lGet(21), ...i32Store(2080, 2),
          ...lGet(20), ...lGet(22), ...i32Store(2084, 2),
        ...end(),
        ...lGet(12), ...i32C(1), ...i32Add(), ...lTee(12), ...lGet(8), ...i32LtS(), ...brIf(0),
      ...end(),
      ...lGet(11), ...i32C(1), ...i32Add(), ...lTee(11), ...lGet(5), ...i32LtS(), ...brIf(0),
    ...end(),
    // write out final hsz for each token
    ...i32C(0), ...lSet(12),
    ...loop(),
      ...lGet(7), ...lGet(12), ...lGet(10), ...i32Mul(), ...i32Add(),
      ...lGet(6), ...lGet(12), ...lGet(9), ...i32Mul(), ...i32Add(), ...i32Load(2080, 2), ...i32Store(0, 2),
      ...lGet(12), ...i32C(1), ...i32Add(), ...lTee(12), ...lGet(8), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f26: relu2_q12(0=pre, 1=h, 2=n)
  const f26 = [
    ...vec([[1, I32], [1, I64]]),
    ...i32C(0), ...lSet(3),
    ...loop(),
      ...lGet(0), ...lGet(3), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0), ...lTee(4),
      ...i64C(0), ...i64GtS(), ...iff(),
        ...i64C(16777216), ...lGet(4), ...lGet(4), ...i64C(16777216), ...i64GtS(), ...select(), ...lSet(4),
        ...lGet(4), ...lGet(4), ...i64Mul(), ...i64C(12), ...i64ShrS(), ...lSet(4),
        ...i64C(2147483647), ...lGet(4), ...lGet(4), ...i64C(2147483647), ...i64GtS(), ...select(), ...lSet(4),
        ...lGet(1), ...lGet(3), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(4), ...i32WrapI64(), ...i32Store(0, 2),
      ...els(),
        ...lGet(1), ...lGet(3), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32C(0), ...i32Store(0, 2),
      ...end(),
      ...lGet(3), ...i32C(1), ...i32Add(), ...lTee(3), ...lGet(2), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f27: mtp_res_hc(0=hc, 1=bout, 2=sc_i16, 3=out_hc, 4=n)
  const f27 = [
    ...vec([[1, I32]]),
    ...i32C(0), ...lSet(5),
    ...loop(),
      ...lGet(3), ...lGet(5), ...i32C(2), ...i32Shl(), ...i32Add(),
      ...lGet(0), ...lGet(5), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
      ...lGet(1), ...lGet(5), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0),
      ...lGet(2), ...lGet(5), ...i32C(1), ...i32Shl(), ...i32Add(), ...i64Load16S(0),
      ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i32WrapI64(), ...i32Add(), ...i32Store(0, 2),
      ...lGet(5), ...i32C(1), ...i32Add(), ...lTee(5), ...lGet(4), ...i32LtS(), ...brIf(0),
    ...end(),
    ...end(),
  ];

  // f28: pool_inj_nomut(0=bot, 1=up_st, 2=w_up_i16, 3=has_up, 4=out) — D=2048
  const f28 = [
    ...vec([[1, I32]]),
    ...i32C(0), ...lSet(5),
    ...lGet(3), ...iff(),
      ...loop(),
        ...lGet(4), ...lGet(5), ...i32C(2), ...i32Shl(), ...i32Add(),
        ...lGet(0), ...lGet(5), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
        ...lGet(2), ...lGet(5), ...i32C(1), ...i32Shl(), ...i32Add(), ...i64Load16S(0),
        ...lGet(1), ...lGet(5), ...i32C(2), ...i32Shl(), ...i32Add(), ...i64Load32S(0),
        ...i64Mul(), ...i64C(12), ...i64ShrS(), ...i32WrapI64(), ...i32Add(), ...i32Store(0, 2),
        ...lGet(5), ...i32C(1), ...i32Add(), ...lTee(5), ...i32C(D), ...i32LtS(), ...brIf(0),
      ...end(),
    ...els(),
      ...loop(),
        ...lGet(4), ...lGet(5), ...i32Add(),
        ...lGet(0), ...lGet(5), ...i32Add(), ...v128Load(0, 2), ...v128Store(0, 2),
        ...lGet(5), ...i32C(16), ...i32Add(), ...lTee(5), ...i32C(D * 4), ...i32LtS(), ...brIf(0),
      ...end(),
    ...end(),
    ...end(),
  ];

  const bodies = [f0, f1, f2, f3, f4, f5, f6, f7, f8Body, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28]
    .map((b) => [...uleb(b.length), ...b]);
  const codePayload = vec(bodies);
  const fpCount = countFpOpcodes(Uint8Array.from(codePayload));
  const wasm = Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...sec(1, types), ...sec(2, imports), ...sec(3, funcs), ...sec(7, exports), ...sec(10, codePayload),
  ]);
  return { wasm, fpCount };
}

// -----------------------------------------------------------------------------
// Shared Memory Layout
// -----------------------------------------------------------------------------
const OFF_GHEAP_S = 1540096, OFF_GHEAP_T = 1540608;
export const OFF_SYNC = 0, OFF_DONE = 256;
const OFF_X = 4096, OFF_BOT = 12288, OFF_TMP0 = 20480, OFF_TMP1 = 28672, OFF_XN = 36864;
const OFF_Q = 45056, OFF_K = 47104, OFF_V = 49152, OFF_QR = 51200, OFF_KR = 53248, OFF_COMB = 55296;
const OFF_AO = 57344, OFF_XMID = 65536, OFF_FG = 73728, OFF_FU = 75776, OFF_FH = 77824, OFF_FD = 79872;
const OFF_XP = 88064, OFF_XNG = 89088, OFF_ZP0 = 90112, OFF_ZN0 = 90240, OFF_ZP1 = 90368, OFF_ZN1 = 90496;
const OFF_ZPK = 90624, OFF_S1PK = 91136, OFF_S2PK = 91648, OFF_EIDX = 92160, OFF_WK = 92192, OFF_HSC = 92224;
const OFF_CLLOG = 92736, OFF_HU = 93184, OFF_HCL_IN = 101376, OFF_HCL_OUT = 109568, OFF_HBLEND = 117760;
const OFF_HN = 125952, OFF_HC = 134144, OFF_Z = 142336, OFF_ZQ = 144384, OFF_TI8 = 146432;
const OFF_QI = 148480, OFF_QG = 148608, OFF_POOL = 149248, OFF_UP_ST = 157440;
const OFF_CANDS = 165632, OFF_LOGITS = 166144, OFF_W_BEST = 166656; export const OFF_W_HSZ = 167168; const OFF_HEAPS = 167424;

// Batch-4 & Rollback Memory Layout inside [2 MiB .. 4 MiB)
let _b4p = OFF_B4;
const _alloc = (n: number): number => { const p = _b4p; _b4p += (n + 63) & ~63; return p; };
const B4_X = _alloc(4 * 8192);
const B4_BOT = _alloc(4 * 8192);
const B4_TMP0 = _alloc(4 * 8192);
const B4_TMP1 = _alloc(4 * 8192);
const B4_XN = _alloc(4 * 8192);
const B4_Q = _alloc(4 * 2048);
const B4_K = _alloc(4 * 2048);
const B4_V = _alloc(4 * 2048);
const B4_COMB = _alloc(4 * 2048);
const B4_AO = _alloc(4 * 8192);
const B4_XMID = _alloc(4 * 8192);
const B4_FG = _alloc(4 * 2048);
const B4_FU = _alloc(4 * 2048);
const B4_FH = _alloc(4 * 2048);
const B4_FD = _alloc(4 * 8192);
const B4_XP = _alloc(4 * 1024);
const B4_XNG = _alloc(4 * 1024);
const B4_HN = _alloc(4 * 8192);
const B4_HC = _alloc(4 * 8192);
const B4_Z = _alloc(4 * 2048);
const B4_ZQ = _alloc(4 * 2048);
const B4_TI8 = _alloc(4 * 2048);
const B4_CANDS = _alloc(4 * 512);
const B4_LOGITS = _alloc(4 * 512);
const B4_ASC = _alloc(64);
const B4_BMUL = _alloc(64);
const B4_ZPK = _alloc(4 * 512);
const B4_MTP_PRE = _alloc(N_MTP * 2048);
const B4_MTP_H = _alloc(N_MTP * 2048);
const B4_MTP_BOUT = _alloc(N_MTP * 8192);
const B4_MTP_ASC = _alloc(64);
const B4_HEAP_STRIDE = 32 * 2112; // 67584 B per token
const B4_W_HSZ_STRIDE = 32 * 4;   // 128 B per token
const B4_W_BEST_STRIDE = 32 * 16; // 512 B per token
const B4_HEAPS = _alloc(4 * B4_HEAP_STRIDE);
const B4_W_HSZ = _alloc(4 * B4_W_HSZ_STRIDE);
const B4_W_BEST = _alloc(4 * B4_W_BEST_STRIDE);
const SNAP_R = _alloc(3 * 4 * 256);
const SNAP_V11 = _alloc(3 * 4 * 65536);
const SNAP_RING_SLOT = 128 + 512 + 2048; // 2688 B (k2i + kg + vH)
const SNAP_RING = _alloc(3 * 4 * ((SNAP_RING_SLOT + 63) & ~63));
const SNAP_RING_STRIDE = (SNAP_RING_SLOT + 63) & ~63;
const B4_END = _b4p;
if (B4_END > OFF_MODEL) throw new Error(`B4 layout overflow: ${B4_END} > ${OFF_MODEL}`);

export const CMD_EXIT = 0, CMD_BAR = 1, CMD_MATVEC_1P = 2, CMD_MATVEC_2P = 3,
      CMD_QKV = 4, CMD_WGU = 5, CMD_ATTN = 6, CMD_MOE_V = 7,
      CMD_PQ_S1 = 8, CMD_PQ_S2 = 9, CMD_MOE_U = 10,
      CMD_MATVEC_1P_B4 = 11, CMD_MATVEC_2P_B4 = 12, CMD_QKV_B4 = 13, CMD_WGU_B4 = 14,
      CMD_ATTN_B4 = 15, CMD_PQ_S1_B4 = 16, CMD_PQ_S2_B4 = 17, CMD_MTP_A = 18, CMD_MTP_B = 19,
      CMD_SLEEP = 100, CMD_WAKE = 101;

/**
 * Selects optimal intra-token slice worker count avoiding E-core straggler stalls
 * on Apple Silicon (8c -> W=4 P-cores) while scaling up on desktop CPUs (16c -> W=12).
 */
export function computeOptimalUorlh2Workers(hardwareConcurrency: number): number {
  const hc = Math.max(1, Math.floor(hardwareConcurrency || 1));
  if (hc <= 1) return 1;
  if (hc <= 4) return hc;
  if (hc <= 8) return 4;
  if (hc <= 12) return 6;
  return Math.min(12, Math.floor(hc * 0.75));
}

// Shared slice dispatcher used by BOTH workers (wid=1..W-1) and main thread (wid=0)
function splitRange(wid: number, numWorkers: number, n: number): [number, number] {
  const base = Math.floor(n / numWorkers), rem = n % numWorkers;
  const s = wid * base + Math.min(wid, rem);
  return [s, s + base + (wid < rem ? 1 : 0)];
}
export function execUorlh2Slice(ex: Uorlh2WasmExports, wid: number, numWorkers: number, cmd: number, a: ArrayLike<number>, i32Mem: Int32Array, wHszMem: Int32Array): void {
  if (cmd === CMD_MATVEC_1P) {
    const [r0, r1] = splitRange(wid, numWorkers, a[5]);
    ex.matvec_1p_batch(a[0], a[1], a[2], a[3], a[4], r0, r1, a[6], a[7], a[8], a[9]);
  } else if (cmd === CMD_MATVEC_2P) {
    const [r0, r1] = splitRange(wid, numWorkers, a[5]);
    ex.matvec_2p_batch(a[0], a[1], a[2], a[3], a[4], r0, r1, a[6], a[7], a[8], a[9]);
  } else if (cmd === CMD_QKV) {
    const [r0, r1] = splitRange(wid, numWorkers, 3 * R_ATTN);
    const runS = (bw: number, out: number, sh: number, s0: number, s1: number) => {
      const s = Math.max(r0, s0) - s0, e = Math.min(r1, s1) - s0;
      if (s < e) ex.matvec_1p_batch(bw, a[3], OFF_XP, OFF_XNG, out, s, e, D, a[4], a[5], sh);
    };
    runS(a[0], OFF_Q, a[6], 0, R_ATTN);
    runS(a[1], OFF_K, a[7], R_ATTN, 2 * R_ATTN);
    runS(a[2], OFF_V, a[8], 2 * R_ATTN, 3 * R_ATTN);
  } else if (cmd === CMD_WGU) {
    const [r0, r1] = splitRange(wid, numWorkers, 2 * S_INTER);
    const ga = Math.max(r0, 0), gb = Math.min(r1, S_INTER);
    if (ga < gb) ex.matvec_1p_batch(a[0], a[2], OFF_XP, OFF_XNG, OFF_FG, ga, gb, D, a[3], a[4], a[5]);
    const ua = Math.max(r0, S_INTER) - S_INTER, ub = Math.min(r1, 2 * S_INTER) - S_INTER;
    if (ua < ub) ex.matvec_1p_batch(a[1], a[2], OFF_XP, OFF_XNG, OFF_FU, ua, ub, D, a[3], a[4], a[6]);
  } else if (cmd === CMD_ATTN) {
    const [h0, h1] = splitRange(wid, numWorkers, H_S3);
    ex.blk_attn_fused(
      a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
      OFF_Q, OFF_K, OFF_V, OFF_QR, OFF_KR, OFF_QI, OFF_QG, OFF_COMB,
      a[8], a[9], a[10], h0, h1, a[11]
    );
  } else if (cmd === CMD_MOE_V) {
    const [d0, d1] = splitRange(wid, numWorkers, D);
    ex.moe_v_apply_batch(a[0], a[1], OFF_HSC, OFF_EIDX, OFF_WK, a[2], a[3], d0, d1);
  } else if (cmd === CMD_PQ_S1) {
    const [t0, t1] = splitRange(wid, numWorkers, TILES);
    const hp = OFF_HEAPS + wid * 2112;
    const hsz = ex.pq_scan_tiles_topm(a[0], OFF_TI8, a[1], a[2], t0, t1, hp, hp + 1024, PQ_M);
    if (numWorkers === 1) wHszMem[wid] = hsz;
    else Atomics.store(wHszMem, wid, hsz);
  } else if (cmd === CMD_PQ_S2) {
    const [c0, c1] = splitRange(wid, numWorkers, PQ_M);
    const ob = OFF_W_BEST + wid * 16;
    i32Mem[(ob >> 2) + 2] = a[4];
    ex.stage2_2p_batch(a[0], a[1], a[2], OFF_XP, OFF_XNG, a[3], a[5], OFF_CANDS, c0, c1, ob, OFF_LOGITS);
  } else if (cmd === CMD_MOE_U) {
    const [r0, r1] = splitRange(wid, numWorkers, K_MOE * R_E);
    const a0 = Math.max(r0, 0), b0 = Math.min(r1, R_E);
    if (a0 < b0) ex.matvec_1p_batch(a[0] + a[6] * R_E * a[1], a[1], OFF_XP, OFF_XNG, a[2], a0, b0, D, a[3], a[4], a[5]);
    const a1 = Math.max(r0, R_E) - R_E, b1 = Math.min(r1, K_MOE * R_E) - R_E;
    if (a1 < b1) ex.matvec_1p_batch(a[0] + a[7] * R_E * a[1], a[1], OFF_XP, OFF_XNG, a[2] + R_E * 4, a1, b1, D, a[3], a[4], a[5]);
  } else if (cmd === CMD_MATVEC_1P_B4) {
    // a: [W, rowStride, xpBase, xnBase, outBase, rows, cols, ap, ascBase, sh, B, outStride]
    const [r0, r1] = splitRange(wid, numWorkers, a[5]);
    ex.matvec_1p_bN(a[0], a[1], a[2], a[3], a[4], r0, r1, a[6], a[7], a[8], a[9], a[10], 1024, a[11]);
  } else if (cmd === CMD_MATVEC_2P_B4) {
    const [r0, r1] = splitRange(wid, numWorkers, a[5]);
    ex.matvec_2p_bN(a[0], a[1], a[2], a[3], a[4], r0, r1, a[6], a[7], a[8], a[9], a[10], 1024, a[11]);
  } else if (cmd === CMD_QKV_B4) {
    // a: [wq, wk, wv, rsD, AP, sh0, sh1, sh2, B]
    const [r0, r1] = splitRange(wid, numWorkers, 3 * R_ATTN);
    const runS = (bw: number, out: number, sh: number, s0: number, s1: number) => {
      const s = Math.max(r0, s0) - s0, e = Math.min(r1, s1) - s0;
      if (s < e) ex.matvec_1p_bN(bw, a[3], B4_XP, B4_XNG, out, s, e, D, a[4], B4_ASC, sh, a[8], 1024, 2048);
    };
    runS(a[0], B4_Q, a[5], 0, R_ATTN);
    runS(a[1], B4_K, a[6], R_ATTN, 2 * R_ATTN);
    runS(a[2], B4_V, a[7], 2 * R_ATTN, 3 * R_ATTN);
  } else if (cmd === CMD_WGU_B4) {
    // a: [wg, wu, rsD, AP, sh4, sh5, B]
    const [r0, r1] = splitRange(wid, numWorkers, 2 * S_INTER);
    const ga = Math.max(r0, 0), gb = Math.min(r1, S_INTER);
    if (ga < gb) ex.matvec_1p_bN(a[0], a[2], B4_XP, B4_XNG, B4_FG, ga, gb, D, a[3], B4_ASC, a[4], a[6], 1024, 2048);
    const ua = Math.max(r0, S_INTER) - S_INTER, ub = Math.min(r1, 2 * S_INTER) - S_INTER;
    if (ua < ub) ex.matvec_1p_bN(a[1], a[2], B4_XP, B4_XNG, B4_FU, ua, ub, D, a[3], B4_ASC, a[5], a[6], 1024, 2048);
  } else if (cmd === CMD_ATTN_B4) {
    // a: [cEff, rel2i, gamV11f, snapRBase, k2iH, kgH, vH, v11S, za2i, zb2i, coset2i, pos0_and_B_and_si]
    const pos0 = a[11] & 0xfffff, B = (a[11] >>> 20) & 0xf, si = (a[11] >>> 24) & 0xf;
    const [h0, h1] = splitRange(wid, numWorkers, H_S3);
    if (h0 < h1) {
      const hByteOff = h0 * 4096, hByteLen = (h1 - h0) * 4096;
      const v11U32 = new Uint8Array(i32Mem.buffer);
      for (let b = 0; b < B; b++) {
        ex.blk_attn_fused(
          a[0], a[1], a[2], a[3] + b * 256, a[4], a[5], a[6], a[7],
          B4_Q + b * 2048, B4_K + b * 2048, B4_V + b * 2048,
          OFF_QR, OFF_KR, OFF_QI, OFF_QG, B4_COMB + b * 2048,
          a[8], a[9], a[10], h0, h1, pos0 + b
        );
        const dst = SNAP_V11 + (si * 4 + b) * 65536 + hByteOff;
        v11U32.copyWithin(dst, a[7] + hByteOff, a[7] + hByteOff + hByteLen);
      }
    }
  } else if (cmd === CMD_PQ_S1_B4) {
    // a: [pqCodes, bvocab, B]
    const [t0, t1] = splitRange(wid, numWorkers, TILES);
    ex.pq_scan_tiles_bN(
      a[0], B4_TI8, a[1], B4_BMUL, t0, t1,
      B4_HEAPS + wid * 2112, B4_W_HSZ + wid * 4, a[2], B4_HEAP_STRIDE, B4_W_HSZ_STRIDE
    );
  } else if (cmd === CMD_PQ_S2_B4) {
    // a: [wRo, bvocab, bvShift, AP, shWRo, B]
    const [c0, c1] = splitRange(wid, numWorkers, PQ_M);
    for (let b = 0; b < a[5]; b++) {
      const ob = B4_W_BEST + b * B4_W_BEST_STRIDE + wid * 16;
      i32Mem[(ob >> 2) + 2] = a[3];
      ex.stage2_2p_batch(
        a[0], a[1], a[2], B4_XP + b * 1024, B4_XNG + b * 1024,
        i32Mem[(B4_ASC >> 2) + b], a[4], B4_CANDS + b * 512, c0, c1, ob, B4_LOGITS + b * 512
      );
    }
  } else if (cmd === CMD_MTP_A) {
    // a: [A0, A1, A2, rsD, AP, asc, sh0, sh1, sh2]
    const [r0, r1] = splitRange(wid, numWorkers, N_MTP * MTP_R);
    for (let k = 0; k < N_MTP; k++) {
      const s = Math.max(r0, k * MTP_R) - k * MTP_R;
      const e = Math.min(r1, (k + 1) * MTP_R) - k * MTP_R;
      if (s < e) ex.matvec_1p_batch(a[k], a[3], OFF_XP, OFF_XNG, B4_MTP_PRE + k * 2048, s, e, D, a[4], a[5], a[6 + k]);
    }
  } else if (cmd === CMD_MTP_B) {
    // a: [B0, B1, B2, rsMtp, AP, sh0, sh1, sh2]
    const [r0, r1] = splitRange(wid, numWorkers, N_MTP * D);
    for (let k = 0; k < N_MTP; k++) {
      const s = Math.max(r0, k * D) - k * D;
      const e = Math.min(r1, (k + 1) * D) - k * D;
      if (s < e) ex.matvec_1p_batch(a[k], a[3], B4_XP + k * 1024, B4_XNG + k * 1024, B4_MTP_BOUT + k * 8192, s, e, MTP_R, a[4], i32Mem[(B4_MTP_ASC >> 2) + k], a[5 + k]);
    }
  }
}


export function isUorlh2Buffer(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 304) return false;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return dv.getUint32(0, true) === MAGIC_UORLH2 && dv.getUint32(4, true) === VER_UORLH2;
}

export function parseUorlh2Header(buf: Uint8Array): Uorlh2Header {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  if (dv.getUint32(0, true) !== MAGIC_UORLH2 || dv.getUint32(4, true) !== VER_UORLH2) throw new Error('Bad .uorlh2');
  const shBlk = [];
  for (let b = 0; b < N_PHYS_BLK; b++) {
    const row = []; for (let j = 0; j < 7; j++) row.push(dv.getInt8(116 + b * 7 + j));
    shBlk.push(row);
  }
  return {
    actPlanes: dv.getUint32(100, true), actRmsMult: dv.getUint32(104, true),
    shEmb: dv.getInt8(112), shPRo: dv.getInt8(113), shWRo: dv.getInt8(114), shPqCent: dv.getInt8(115),
    shBlk,
    shCl: Array.from({ length: N_UP_M }, (_, i) => dv.getInt8(151 + i)),
    shMoeP: Array.from({ length: N_MOE_B }, (_, i) => dv.getInt8(155 + i)),
    shMoeK1: Array.from({ length: N_MOE_B }, (_, i) => dv.getInt8(160 + i)),
    shMoeK2: Array.from({ length: N_MOE_B }, (_, i) => dv.getInt8(165 + i)),
    shMoeU: Array.from({ length: N_MOE_B }, (_, i) => dv.getInt8(170 + i)),
    shMoeV: Array.from({ length: N_MOE_B }, (_, i) => dv.getInt8(175 + i)),
    shMoeAl: Array.from({ length: N_MOE_B }, (_, i) => dv.getInt8(180 + i)),
    shMtpA: Array.from({ length: N_MTP }, (_, i) => dv.getInt8(185 + i)),
    shMtpB: Array.from({ length: N_MTP }, (_, i) => dv.getInt8(188 + i)),
    offTables: Number(dv.getBigUint64(200, true)), offEmb2p: Number(dv.getBigUint64(208, true)),
    offReadout: Number(dv.getBigUint64(216, true)), offBlocks: Number(dv.getBigUint64(224, true)),
    offClRtrs: Number(dv.getBigUint64(232, true)), offMoes: Number(dv.getBigUint64(240, true)),
    offMtps: Number(dv.getBigUint64(248, true)),
    offMisc: Number(dv.getBigUint64(256, true)), totalBytes: Number(dv.getBigUint64(264, true)),
    fnv2i: dv.getBigUint64(272, true), fnvCl06: dv.getBigUint64(280, true), fnvSig: dv.getBigUint64(288, true),
    bvShift: dv.getUint32(296, true),
    nMtp: dv.getUint32(88, true), mtpR: dv.getUint32(92, true),
  };
}
function mapPointers(base: number, hdr: Uorlh2Header): Uorlh2Pointers {
  let p = base + hdr.offTables;
  const za2i = p; p += 480; const zb2i = p; p += 480; const coset2i = p; p += 120; const rel2i = p; p += 14400;
  const clPerm = p; p += 512; const clSign = p; p += 512; const clInv = p; p += 64; const sigLut = p; p += 512;
  const emb2p = base + hdr.offEmb2p;
  p = base + hdr.offReadout;
  const pRo = p; p += mat2pB(RO_DIM, D); const wRo = p; p += mat2pB(V32, RO_DIM);
  const pqCodes = p; p += V32 * 64; const pqCent = p; p += PQ_B * PQ_K * PQ_SUB;
  const pqCentSc = p; p += PQ_B * 2; const hbar = p; p += D * 2; const bvocab = p; p += V32 * 2;
  const blk = []; p = base + hdr.offBlocks;
  for (let b = 0; b < N_PHYS_BLK; b++) {
    const wq = p; p += mat1pB(R_ATTN, D); const wk = p; p += mat1pB(R_ATTN, D); const wv = p; p += mat1pB(R_ATTN, D);
    const wo = p; p += mat1pB(D, R_ATTN); const wg = p; p += mat1pB(S_INTER, D); const wu = p; p += mat1pB(S_INTER, D);
    const wd = p; p += mat1pB(D, S_INTER); const ln1 = p; p += D * 2; const ln2 = p; p += D * 2;
    const cEff = p; p += H_S3 * 18; const qs = p; p += H_S3 * 8; const kuraK = p; p += H_S3 * 2; const gamV11f = p; p += H_S3 * 2;
    blk.push({ wq, wk, wv, wo, wg, wu, wd, ln1, ln2, cEff, qs, kuraK, gamV11f });
  }
  const clr = []; p = base + hdr.offClRtrs;
  for (let m = 0; m < N_UP_M; m++) { const W = p; p += mat1pB(N_CL, D); const bias = p; p += N_CL * 2; clr.push({ W, bias }); }
  const moe = []; p = base + hdr.offMoes;
  for (let b = 0; b < N_MOE_B; b++) {
    const ln = p; p += D * 2; const P = p; p += mat1pB(R_PK, D);
    const K1 = p; p += mat1pB(N_2I, R_PK2); const K2 = p; p += mat1pB(N_2I, R_PK2);
    const U = p; p += mat1pB(N_2I * R_E, D); const V = p; p += mat1pB(N_2I * R_E, D);
    const alpha = p; p += NE_2I2I * (R_E + 2); const gateSc = p; p += D * 2; const b1 = p; p += N_2I * 2; const b2 = p; p += N_2I * 2;
    moe.push({ ln, P, K1, K2, U, V, alpha, gateSc, b1, b2 });
  }
  const mtp = []; p = base + hdr.offMtps;
  if (hdr.nMtp !== N_MTP || hdr.mtpR !== MTP_R) throw new Error(`Unsupported MTP header: nMtp=${hdr.nMtp} mtpR=${hdr.mtpR}`);
  for (let k = 0; k < N_MTP; k++) {
    const A = p; p += mat1pB(MTP_R, D);
    const B = p; p += mat1pB(D, MTP_R);
    const sc = p; p += D * 2;
    mtp.push({ A, B, sc });
  }
  if (p !== base + hdr.offMisc) throw new Error(`MTP end mismatch: ${p} !== ${base + hdr.offMisc}`);
  p = base + hdr.offMisc;
  const wUpInj = p; p += D * 2; const lnOut = p; p += D * 2; const scOut = p; p += D * 2; const bOut = p; p += D * 2;
  return { za2i, zb2i, coset2i, rel2i, clPerm, clSign, clInv, sigLut, emb2p, pRo, wRo, pqCodes, pqCent, pqCentSc, hbar, bvocab, blk, clr, moe, mtp, wUpInj, lnOut, scOut, bOut };
}

const ST_R = OFF_STATE;
const ST_K2I = ST_R + 1280;
const ST_KG = ST_K2I + 40960;
const ST_VH = ST_KG + 163840;
const ST_V11 = ST_VH + 655360;
const ST_END = ST_V11 + 327680;
if (ST_END > OFF_GHEAP_S) {
  throw new Error(`UORL-H v2 state overflow: ${ST_END} > ${OFF_GHEAP_S}`);
}

export function computeExactUorlh2DramBytes(fastExitStage3A = false): number {
  const dramUp = Math.floor((N_UP_M * K_MOE * (2 * R_E * row1pB(D) + R_E + 2)) / CHUNK_S);
  const dramLo = K_MOE * (2 * R_E * row1pB(D) + R_E + 2);
  const dramRo = PQ_M * row2pB(RO_DIM);
  const dramEmb = row2pB(D);
  return fastExitStage3A ? dramRo + dramEmb : dramUp + dramLo + dramRo + dramEmb;
}

export class Uorlh2WasmEngine {
  readonly header: Uorlh2Header;
  readonly fpOpcodes: number;
  readonly wasmByteLength: number;
  readonly fileBytes: number;
  readonly sharedMemoryEnabled: boolean;
  readonly dModel = D;
  readonly vocabSize = V32;

  private readonly wasmBytes: Uint8Array;
  private readonly sharedMem: WebAssembly.Memory;
  private readonly sab: ArrayBufferLike;
  private readonly u8: Uint8Array;
  private readonly i16: Int16Array;
  private readonly i32: Int32Array;
  private readonly P: Uorlh2Pointers;
  private readonly ex: Uorlh2WasmExports;
  private readonly ctrl: Int32Array;
  private readonly done: Int32Array;
  private readonly wBest: Int32Array;
  private readonly wHsz: Int32Array;
  private readonly s1Pk = new Int32Array(N_2I);
  private readonly s2Pk = new Int32Array(N_2I);
  private readonly ordIdx = new Int32Array(PQ_M);
  private readonly genObj = { g: 0 };
  private workers: Worker[] = [];
  private numWorkers = 1;
  private workersAwake = false;
  private externalWorkers = false;
  private pos = 0;
  private hasUp = false;
  lastCl06Frame = 0;

  constructor(rawBytes: Uint8Array, opts: { allowShared?: boolean } = {}) {
    if (!isUorlh2Buffer(rawBytes)) {
      throw new Error('Buffer is not a valid UORL-H v2 (.uorlh2) binary.');
    }
    this.header = parseUorlh2Header(rawBytes);
    this.fileBytes = rawBytes.byteLength;
    if (rawBytes.byteLength < this.header.totalBytes) {
      throw new Error(
        `Truncated UORL-H v2 binary: got ${rawBytes.byteLength} B, header expects ${this.header.totalBytes} B.`
      );
    }
    const memPages = Math.ceil((OFF_MODEL + rawBytes.byteLength + 1024 * 1024) / 65536);

    const canShared =
      (opts.allowShared ?? true) &&
      typeof SharedArrayBuffer !== 'undefined' &&
      Boolean((globalThis as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated);

    const { wasm, fpCount } = buildUorlh2WasmModule(memPages, canShared);
    if (!WebAssembly.validate(wasm as BufferSource)) {
      throw new Error('Generated UORL-H v2 WASM module failed WebAssembly.validate.');
    }
    if (fpCount !== 0) {
      throw new Error(`Law 0 violation: UORL-H v2 WASM emitted ${fpCount} FP opcodes.`);
    }
    this.wasmBytes = wasm;
    this.wasmByteLength = wasm.byteLength;
    this.fpOpcodes = fpCount;
    this.sharedMemoryEnabled = canShared;

    this.sharedMem = new WebAssembly.Memory({
      initial: memPages,
      maximum: memPages,
      ...(canShared ? { shared: true } : {}),
    });
    this.sab = this.sharedMem.buffer;
    this.u8 = new Uint8Array(this.sab);
    this.i16 = new Int16Array(this.sab);
    this.i32 = new Int32Array(this.sab);
    this.u8.set(rawBytes, OFF_MODEL);
    this.P = mapPointers(OFF_MODEL, this.header);

    const chk2i = fnv1aBytes(this.u8, this.P.za2i, 120 * 4 + 120 * 4 + 30 * 4 + 120 * 120);
    const chkCl = fnv1aBytes(this.u8, this.P.clPerm, 64 * 8 + 64 * 8 + 64);
    const chkSig = fnv1aBytes(this.u8, this.P.sigLut, 256 * 2);
    if (chk2i !== this.header.fnv2i || chkCl !== this.header.fnvCl06 || chkSig !== this.header.fnvSig) {
      throw new Error(
        `UORL-H v2 table checksum mismatch: 2i=${hex64(chk2i)} cl06=${hex64(chkCl)} sig=${hex64(chkSig)}`
      );
    }

    this.ex = new WebAssembly.Instance(new WebAssembly.Module(wasm as BufferSource), {
      env: { mem: this.sharedMem },
    }).exports as unknown as Uorlh2WasmExports;
    this.ctrl = new Int32Array(this.sab, OFF_SYNC, 32);
    this.done = new Int32Array(this.sab, OFF_DONE, 32 * 16);
    this.wBest = new Int32Array(this.sab, OFF_W_BEST, 128);
    this.wHsz = new Int32Array(this.sab, OFF_W_HSZ, 32);
    this.reset();
  }

  get activeWorkers(): number {
    return this.numWorkers;
  }

  get currentPos(): number {
    return this.pos;
  }

  exactDramBytesPerTok(fastExitStage3A = false): number {
    return computeExactUorlh2DramBytes(fastExitStage3A);
  }

  async initWorkerPool(requestedWorkers?: number): Promise<number> {
    if (!this.sharedMemoryEnabled || typeof Worker === 'undefined') {
      this.numWorkers = 1;
      this.workersAwake = false;
      this.externalWorkers = false;
      return 1;
    }
    const hc =
      typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
        ? navigator.hardwareConcurrency
        : 1;
    const targetW = Math.max(
      1,
      Math.min(16, Math.round(requestedWorkers ?? computeOptimalUorlh2Workers(hc)))
    );
    if (targetW <= 1) {
      this.numWorkers = 1;
      this.workersAwake = false;
      this.externalWorkers = false;
      return 1;
    }
    if (this.workers.length > 0 || this.externalWorkers) {
      this.dispose();
    }
    const spawned: Worker[] = [];
    const initGen = Atomics.load(this.ctrl, 0);
    Atomics.store(this.ctrl, 1, 99);
    try {
      const readyPromises: Promise<void>[] = [];
      for (let wid = 1; wid < targetW; wid++) {
        const w = new Worker(new URL('./uorlh2SliceWorker.ts', import.meta.url), {
          type: 'module',
        });
        spawned.push(w);
        readyPromises.push(
          new Promise<void>((resolve, reject) => {
            const timer = setTimeout(() => {
              reject(new Error(`Slice worker ${wid} READY handshake timed out`));
            }, 5000);
            w.onmessage = (ev: MessageEvent<{ type?: string; error?: string }>) => {
              if (ev.data?.type === 'READY') {
                clearTimeout(timer);
                resolve();
              } else {
                clearTimeout(timer);
                reject(new Error(ev.data?.error || `Slice worker ${wid} init failed`));
              }
            };
            w.onerror = (err) => {
              clearTimeout(timer);
              reject(new Error(err?.message || `Slice worker ${wid} error`));
            };
            w.onmessageerror = () => {
              clearTimeout(timer);
              reject(new Error(`Slice worker ${wid} messageerror`));
            };
          })
        );
        w.postMessage({
          sab: this.sab,
          sharedMem: this.sharedMem,
          wasmBytes: this.wasmBytes,
          wid,
          numWorkers: targetW,
          initGen,
        });
      }
      await Promise.all(readyPromises);
      this.workers = spawned;
      this.numWorkers = targetW;
      this.genObj.g = initGen;
      this.workersAwake = false;
      this.externalWorkers = false;
      return this.numWorkers;
    } catch {
      for (const w of spawned) {
        try { w.terminate(); } catch { /* ignore */ }
      }
      this.workers = [];
      this.numWorkers = 1;
      this.workersAwake = false;
      this.externalWorkers = false;
      return 1;
    }
  }

  getExternalPoolInitSpec(requestedWorkers?: number): {
    sab: SharedArrayBuffer;
    sharedMem: WebAssembly.Memory;
    wasmBytes: Uint8Array;
    numWorkers: number;
    initGen: number;
  } | null {
    if (!this.sharedMemoryEnabled) return null;
    const hc =
      typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
        ? navigator.hardwareConcurrency
        : 1;
    const targetW = Math.max(
      1,
      Math.min(16, Math.round(requestedWorkers ?? computeOptimalUorlh2Workers(hc)))
    );
    if (targetW <= 1) return null;
    Atomics.store(this.ctrl, 1, 99);
    const initGen = Atomics.load(this.ctrl, 0);
    return {
      sab: this.sab as SharedArrayBuffer,
      sharedMem: this.sharedMem,
      wasmBytes: this.wasmBytes,
      numWorkers: targetW,
      initGen,
    };
  }

  attachExternalWorkerPool(numWorkers: number, initGen: number): void {
    const safeW = Math.max(1, Math.min(16, Math.round(numWorkers)));
    this.numWorkers = safeW;
    this.genObj.g = initGen;
    this.externalWorkers = safeW > 1;
    this.workersAwake = false;
  }

  wakeWorkers(): void {
    const W = this.numWorkers;
    if (W <= 1 || this.workersAwake) return;
    const gen = ++this.genObj.g;
    Atomics.store(this.ctrl, 1, CMD_WAKE);
    Atomics.store(this.ctrl, 0, gen);
    Atomics.notify(this.ctrl, 0, W);
    for (let wid = 1; wid < W; wid++) {
      while (Atomics.load(this.done, wid * 16) !== gen) {
        // wait for slice worker to enter active spin loop
      }
    }
    this.workersAwake = true;
  }

  parkWorkers(): void {
    const W = this.numWorkers;
    if (W <= 1 || !this.workersAwake) return;
    const gen = ++this.genObj.g;
    Atomics.store(this.ctrl, 1, CMD_SLEEP);
    Atomics.store(this.ctrl, 0, gen);
    Atomics.notify(this.ctrl, 0, W);
    for (let wid = 1; wid < W; wid++) {
      while (Atomics.load(this.done, wid * 16) !== gen) {
        // wait for slice worker to acknowledge sleep transition
      }
    }
    this.workersAwake = false;
  }

  dispose(): void {
    if (this.workers.length > 0 || this.externalWorkers) {
      try {
        const gen = ++this.genObj.g;
        Atomics.store(this.ctrl, 1, CMD_EXIT);
        Atomics.store(this.ctrl, 0, gen);
        Atomics.notify(this.ctrl, 0, Math.max(1, this.numWorkers));
      } catch {
        // ignore if SAB unavailable
      }
      for (const w of this.workers) {
        try { w.terminate(); } catch { /* ignore */ }
      }
      this.workers = [];
    }
    this.numWorkers = 1;
    this.workersAwake = false;
    this.externalWorkers = false;
  }

  reset(): void {
    this.u8.fill(0, ST_R, ST_END);
    this.i32.fill(0, OFF_POOL >> 2, (OFF_POOL >> 2) + D);
    this.i32.fill(0, OFF_UP_ST >> 2, (OFF_UP_ST >> 2) + D);
    for (let b = 0; b < N_PHYS_BLK; b++) {
      for (let h = 0; h < H_S3; h++) {
        this.i32[(ST_R >> 2) + (b * H_S3 + h) * 4] = Q15_UNIT;
      }
    }
    this.pos = 0;
    this.hasUp = false;
    this.lastCl06Frame = 0;
  }

  private runCmd(cmd: number, a: number[]): void {
    const W = this.numWorkers;
    if (W === 1) {
      execUorlh2Slice(this.ex, 0, 1, cmd, a, this.i32, this.wHsz);
      return;
    }
    if (!this.workersAwake) {
      this.wakeWorkers();
    }
    const gen = ++this.genObj.g;
    for (let i = 0; i < a.length; i++) Atomics.store(this.ctrl, 2 + i, a[i]);
    Atomics.store(this.ctrl, 1, cmd);
    Atomics.store(this.ctrl, 0, gen);
    if (cmd !== CMD_BAR) execUorlh2Slice(this.ex, 0, W, cmd, a, this.i32, this.wHsz);
    for (let wid = 1; wid < W; wid++) {
      while (Atomics.load(this.done, wid * 16) !== gen) {
        // spin wait
      }
    }
  }

  private sigLutQ12(x: number): number {
    const idx = (x + 32768) >> 8;
    const clamped = idx < 0 ? 0 : idx > 255 ? 255 : idx;
    return this.i16[(this.P.sigLut >> 1) + clamped];
  }

  stepToken(
    tok: number,
    opts: { fastExitStage3A?: boolean; recordTrace?: boolean } = {}
  ): Uorlh2StepResult {
    const fastExitStage3A = Boolean(opts.fastExitStage3A);
    const recordTrace = Boolean(opts.recordTrace);
    const AP = this.header.actPlanes;
    const RM = this.header.actRmsMult;
    const rsD = row1pB(D);
    const rsR = row1pB(R_ATTN);
    const rsS = row1pB(S_INTER);
    const rsPK2 = row1pB(R_PK2);
    const ex = this.ex;
    const P = this.P;
    const W = this.numWorkers;

    ex.emb_gather_2p(P.emb2p, ((tok % V32) + V32) % V32, this.header.shEmb, OFF_X);

    const runBlock = (bi: number, slotPos: number, inPtr: number, outPtr: number) => {
      const bp = P.blk[bi];
      const sh = this.header.shBlk[bi];
      const Rblk = ST_R + bi * H_S3 * 16;
      const k2iH = ST_K2I + bi * S3_WIN * 128;
      const kgH = ST_KG + bi * S3_WIN * 128 * 4;
      const vH = ST_VH + bi * S3_WIN * R_ATTN * 4;
      const v11S = ST_V11 + bi * H_S3 * HD * HD * 4;
      ex.rmsnorm_q12(inPtr, bp.ln1, OFF_XN, D);
      let asc = ex.quant_act_planes(OFF_XN, OFF_XP, OFF_XNG, 0, D, AP, RM);
      this.runCmd(CMD_QKV, [bp.wq, bp.wk, bp.wv, rsD, AP, asc, sh[0], sh[1], sh[2]]);
      ex.rotor_step(Rblk, bp.qs, bp.kuraK, slotPos);
      this.runCmd(CMD_ATTN, [bp.cEff, P.rel2i, bp.gamV11f, Rblk, k2iH, kgH, vH, v11S, P.za2i, P.zb2i, P.coset2i, slotPos]);
      asc = ex.quant_act_planes(OFF_COMB, OFF_XP, OFF_XNG, 0, R_ATTN, AP, RM);
      this.runCmd(CMD_MATVEC_1P, [bp.wo, rsR, OFF_XP, OFF_XNG, OFF_AO, D, R_ATTN, AP, asc, sh[3]]);
      ex.vec_add(inPtr, OFF_AO, OFF_XMID, D);
      ex.rmsnorm_q12(OFF_XMID, bp.ln2, OFF_XN, D);
      asc = ex.quant_act_planes(OFF_XN, OFF_XP, OFF_XNG, 0, D, AP, RM);
      this.runCmd(CMD_WGU, [bp.wg, bp.wu, rsD, AP, asc, sh[4], sh[5]]);
      ex.relu2_gate(OFF_FG, OFF_FU, OFF_FH, S_INTER);
      asc = ex.quant_act_planes(OFF_FH, OFF_XP, OFF_XNG, 0, S_INTER, AP, RM);
      this.runCmd(CMD_MATVEC_1P, [bp.wd, rsS, OFF_XP, OFF_XNG, OFF_FD, D, S_INTER, AP, asc, sh[6]]);
      ex.vec_add(OFF_XMID, OFF_FD, outPtr, D);
    };

    const runMoe = (mi: number, inPtr: number, outPtr: number, eTrace: number[] | null) => {
      const mp = P.moe[mi];
      ex.rmsnorm_q12(inPtr, mp.ln, OFF_XN, D);
      const asc = ex.quant_act_planes(OFF_XN, OFF_XP, OFF_XNG, 0, D, AP, RM);
      this.runCmd(CMD_MATVEC_1P, [mp.P, rsD, OFF_XP, OFF_XNG, OFF_ZPK, R_PK, D, AP, asc, this.header.shMoeP[mi]]);
      const zsc0 = ex.quant_act_planes(OFF_ZPK, OFF_ZP0, OFF_ZN0, 0, R_PK2, AP, RM);
      const zsc1 = ex.quant_act_planes(OFF_ZPK + R_PK2 * 4, OFF_ZP1, OFF_ZN1, 0, R_PK2, AP, RM);
      ex.matvec_1p_batch(mp.K1, rsPK2, OFF_ZP0, OFF_ZN0, OFF_S1PK, 0, N_2I, R_PK2, AP, zsc0, this.header.shMoeK1[mi]);
      ex.matvec_1p_batch(mp.K2, rsPK2, OFF_ZP1, OFF_ZN1, OFF_S2PK, 0, N_2I, R_PK2, AP, zsc1, this.header.shMoeK2[mi]);
      const s1O = OFF_S1PK >> 2, s2O = OFF_S2PK >> 2, b1O = mp.b1 >> 1, b2O = mp.b2 >> 1;
      const ti1 = [0, 0, 0, 0], ti2 = [0, 0, 0, 0];
      const tv1 = [-2147483648, -2147483648, -2147483648, -2147483648];
      const tv2 = [-2147483648, -2147483648, -2147483648, -2147483648];
      for (let i = 0; i < N_2I; i++) {
        const s1v = this.i32[s1O + i], s2v = this.i32[s2O + i];
        this.s1Pk[i] = s1v; this.s2Pk[i] = s2v;
        const sc1 = s1v + this.i16[b1O + i];
        if (sc1 > tv1[3]) { let p = 3; while (p > 0 && sc1 > tv1[p - 1]) { tv1[p] = tv1[p - 1]; ti1[p] = ti1[p - 1]; p--; } tv1[p] = sc1; ti1[p] = i; }
        const sc2 = s2v + this.i16[b2O + i];
        if (sc2 > tv2[3]) { let p = 3; while (p > 0 && sc2 > tv2[p - 1]) { tv2[p] = tv2[p - 1]; ti2[p] = ti2[p - 1]; p--; } tv2[p] = sc2; ti2[p] = i; }
      }
      let bi0 = ti1[0], bj0 = ti2[0], bi1 = ti1[0], bj1 = ti2[1], bs0 = -2147483648, bs1 = -2147483648;
      for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) {
        const sc = tv1[a] + tv2[b];
        if (sc > bs0) { bs1 = bs0; bi1 = bi0; bj1 = bj0; bs0 = sc; bi0 = ti1[a]; bj0 = ti2[b]; }
        else if (sc > bs1) { bs1 = sc; bi1 = ti1[a]; bj1 = ti2[b]; }
      }
      if (eTrace) { eTrace[mi * 4] = bi0; eTrace[mi * 4 + 1] = bj0; eTrace[mi * 4 + 2] = bi1; eTrace[mi * 4 + 3] = bj1; }
      const eO = OFF_EIDX >> 1;
      this.i16[eO] = bi0; this.i16[eO + 1] = bj0; this.i16[eO + 2] = bi1; this.i16[eO + 3] = bj1;
      this.i32[OFF_WK >> 2] = this.sigLutQ12(this.s1Pk[bi0] + this.s2Pk[bj0]);
      this.i32[(OFF_WK >> 2) + 1] = this.sigLutQ12(this.s1Pk[bi1] + this.s2Pk[bj1]);
      this.runCmd(CMD_MOE_U, [mp.U, rsD, OFF_FG, AP, asc, this.header.shMoeU[mi], bi0, bi1]);
      ex.moe_h_sc(OFF_FG, mp.alpha, mp.V, OFF_EIDX, this.header.shMoeAl[mi], this.header.shMoeV[mi], OFF_HSC);
      this.runCmd(CMD_MOE_V, [inPtr, mp.V, mp.gateSc, outPtr]);
    };

    runBlock(0, this.pos, OFF_X, OFF_BOT);
    const moeTrace = recordTrace ? new Array<number>(20).fill(-1) : null;
    let roInPtr = OFF_BOT;

    if (!fastExitStage3A) {
      ex.pool_inj(OFF_BOT, OFF_POOL, OFF_UP_ST, P.wUpInj, this.hasUp ? 1 : 0, OFF_TMP0);
      runBlock(3, this.pos, OFF_TMP0, OFF_TMP1);
      runMoe(N_UP_M, OFF_TMP1, OFF_TMP0, moeTrace);
      runBlock(4, this.pos, OFF_TMP0, OFF_TMP1);
      roInPtr = OFF_TMP1;
    }

    ex.rmsnorm_q12(roInPtr, P.lnOut, OFF_HN, D);
    ex.final_center(OFF_HN, P.scOut, P.bOut, P.hbar, OFF_HC, D);
    const hsc = ex.quant_act_planes(OFF_HC, OFF_XP, OFF_XNG, 0, D, AP, RM);
    this.runCmd(CMD_MATVEC_2P, [P.pRo, row2pB(D), OFF_XP, OFF_XNG, OFF_Z, RO_DIM, D, AP, hsc, this.header.shPRo]);
    const zsc = ex.quant_act_planes(OFF_Z, OFF_XP, OFF_XNG, OFF_ZQ, RO_DIM, AP, RM);
    const bMul = ex.pq_lut_build_i8(OFF_ZQ, P.pqCent, P.pqCentSc, OFF_TI8, zsc, this.header.shPqCent, this.header.bvShift, 0);
    this.runCmd(CMD_PQ_S1, [P.pqCodes, P.bvocab, bMul]);
    ex.merge_heaps(OFF_HEAPS, OFF_W_HSZ, W, OFF_CANDS, OFF_GHEAP_S, OFF_GHEAP_T);
    this.runCmd(CMD_PQ_S2, [P.wRo, P.bvocab, this.header.bvShift, zsc, AP, this.header.shWRo]);

    let bestL = -2147483648, bestT = 0;
    for (let w = 0; w < W; w++) {
      const wl = this.wBest[w * 4], wt = this.wBest[w * 4 + 1];
      if (wl > bestL || (wl === bestL && wt < bestT)) { bestL = wl; bestT = wt; }
    }

    let top128Fnv = 0n;
    if (recordTrace) {
      const cO = OFF_CANDS >> 2, lO = OFF_LOGITS >> 2;
      for (let i = 0; i < PQ_M; i++) this.ordIdx[i] = i;
      this.ordIdx.sort((a, b) => this.i32[cO + a] - this.i32[cO + b]);
      let h = FNV_OFFSET;
      for (let i = 0; i < PQ_M; i++) {
        h = fnv1aU32Step(h, this.i32[cO + this.ordIdx[i]]);
        h = fnv1aU32Step(h, this.i32[lO + this.ordIdx[i]]);
      }
      top128Fnv = h;
    }

    const clTrace = recordTrace ? [255, 255, 255, 255] : null;
    if (!fastExitStage3A && (this.pos & (CHUNK_S - 1)) === (CHUNK_S - 1)) {
      const cPos = this.pos >> 4;
      ex.pool_fin(OFF_POOL, OFF_HU, D);
      for (let m = 0; m < N_UP_M; m++) {
        const hscCl = ex.quant_act_planes(OFF_HU, OFF_XP, OFF_XNG, 0, D, AP, RM);
        this.runCmd(CMD_MATVEC_1P, [P.clr[m].W, rsD, OFF_XP, OFF_XNG, OFF_CLLOG, N_CL, D, AP, hscCl, this.header.shCl[m]]);
        let bf = 0, bs = -2147483648, bl = 0;
        const clO = OFF_CLLOG >> 2, cbO = P.clr[m].bias >> 1;
        for (let f = 0; f < N_CL; f++) {
          const lr = this.i32[clO + f];
          const sc = lr + this.i16[cbO + f];
          if (sc > bs) { bs = sc; bf = f; bl = lr; }
        }
        this.lastCl06Frame = bf;
        if (clTrace) clTrace[m] = bf;
        ex.cl_perm_apply(OFF_HU, OFF_HCL_IN, P.clPerm, P.clSign, P.clInv, bf, 0, D);
        runBlock(1 + (m & 1), cPos, OFF_HCL_IN, OFF_HCL_OUT);
        ex.cl_perm_apply(OFF_HCL_OUT, OFF_HCL_IN, P.clPerm, P.clSign, P.clInv, bf, 1, D);
        ex.cl_blend(OFF_HU, OFF_HCL_IN, this.sigLutQ12(bl), OFF_HBLEND, D);
        runMoe(m, OFF_HBLEND, OFF_HU, moeTrace);
      }
      this.i32.copyWithin(OFF_UP_ST >> 2, OFF_HU >> 2, (OFF_HU >> 2) + D);
      this.hasUp = true;
    }

    this.pos++;
    return { bestT, bestL, top128Fnv, clTrace, moeTrace };
  }

  benchmark(steps = 64, warmup = 16, fastExitStage3A = false): Uorlh2BenchResult {
    this.reset();
    let lt = 1;
    this.wakeWorkers();
    let usPerTok = 0;
    try {
      for (let i = 0; i < warmup; i++) {
        lt = this.stepToken(lt, { fastExitStage3A }).bestT;
      }
      const t0 = performance.now();
      for (let i = 0; i < steps; i++) {
        lt = this.stepToken(lt, { fastExitStage3A }).bestT;
      }
      usPerTok = ((performance.now() - t0) * 1000) / Math.max(1, steps);
    } finally {
      this.parkWorkers();
    }
    return {
      tokPerSec: Number((1e6 / Math.max(0.01, usPerTok)).toFixed(1)),
      usPerTok: Number(usPerTok.toFixed(1)),
      workers: this.numWorkers,
      fpOpcodes: this.fpOpcodes,
      dramBytesPerTok: this.exactDramBytesPerTok(fastExitStage3A),
    };
  }
}
