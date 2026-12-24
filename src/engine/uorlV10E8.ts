/**
 * UOR-R4 `.uor-lut` v10 (E8 Two-Level Share-Half Group-64 Routed Experts) Runtime.
 *
 * Implements the frozen normative specification in `docs/uorl-v10-e8-spec.md`:
 *  - §2–§3: 64-byte v8 header (`version = 10`) + 64-byte v10 extension header + 4096-aligned sections
 *  - §4:    3-plane packed E8 expert layout (I = 16 B/grp, Q = 4 B/grp, G = 2 B/grp -> 2.75 bpw)
 *           with strict canonical-form validation (Gate V7)
 *  - §5:    Canonical 241x8 doubled E8 root table (`R[i] = 2*root_i`, `R[240] = 0`) and exact
 *           `i32` group dot + `i64` cross-group sum (`>> 16` up, `>> 18` down)
 *  - §6:    Strict provenance manifest & SHA-256 tokenizer verification
 *  - §7:    Parity probe seed `0x554F_524C_000A_0000`
 *  - §8 R1: Exact integer-scale E8 group-64 quantizer (`quantizeE8Group64V10`) with round-half-to-even
 *  - §10:   Hand-assembled WebAssembly SIMD128 kernel (`v128.load8x8_s` + `i32x4.dot_i16x8_s` + native `i64`)
 *           bit-identical to the scalar `BigInt` reference on every expert row (Gate V6).
 */

export const UORL_V10_VERSION = 10;
export const UORL_V10_EXT_HEADER_BYTES = 64;
export const UORL_V10_WEIGHT_CODE_E8 = 1;
export const UORL_V10_WEIGHT_CODE_HOPF2I_HAM2 = 3;
export const UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4 = 4;
export const UORL_V10_WEIGHT_CODE_E8_NAME = 'e8-2level-sharehalf-g64';
export const UORL_V10_WEIGHT_CODE_HAM2_NAME = 'hopf2i-ham2-l21-g256';
export const UORL_V10_WEIGHT_CODE_TILE4_NAME = 'uor-addr-tile4-b4-g256';
export const UORL_V10_GROUP_SIZE = 64;
export const UORL_V10_HAM_GROUP_SIZE = 256;
export const UORL_V10_TILE4_GROUP_SIZE = 256;
export const UORL_V10_GSCALE_SHIFT = 17;
export const UORL_V10_PARITY_SEED = 0x554f_524c_000a_0000n;
export const HOPF2I_HAM_ZERO_SENTINEL = 240;
export const HOPF2I_HAM_GROUP_BLOCKS = 16;
export const HOPF2I_ZPHI_PHI_Q15 = 53_020n;
export const HOPF2I_ZPHI_TABLES_FNV1A64 = 0x4b21_d432_a518_a4bdn;
export const HOPF2I_ZPHI_TABLES_FNV1A32 = 0xfb58_7cdd;

export const UORL_V10_FLAG_TRAINED = 1 << 0;
export const UORL_V10_FLAG_TOKENIZER_EMBEDDED = 1 << 1;
/** Flags bit 2: the file appends a Phase 3 / P3-C MTP draft-head trailer after csr_readout (if present). */
export const UORL_V10_FLAG_MTP = 1 << 2;
/** Flags bit 3: the file appends a Phase 3 / P3-B 256-cell CSR readout trailer after moe_2i2i (if present). */
export const UORL_V10_FLAG_CSR_READOUT = 1 << 3;
/** Flags bit 4: the file appends a Stage 3C Product-Key `2I x 2I` router trailer (requiring `num_experts == 240`). */
export const UORL_V10_FLAG_MOE_2I2I = 1 << 4;
/** Flags bit 5: the file appends a Pillar 3 `--s3-primary` trailer (after Stage 3B if present) to the body. */
export const UORL_V10_FLAG_S3_PRIMARY = 1 << 5;
/** Flags bit 6: the file appends a Stage 3B temporal R4-on-R4 trailer to the body. */
export const UORL_V10_FLAG_STAGE3B = 1 << 6;
/** Flags bit 7: the file records its `mem_mode` in bits 8..15. Clear in files from before this bit (mode unknown). */
export const UORL_V10_FLAG_MEM_MODE = 1 << 7;
export const UORL_V10_MEM_MODE_SHIFT = 8;
export const UORL_V10_MEM_MODE_MASK = 0xff << UORL_V10_MEM_MODE_SHIFT;
/** The highest `mem_mode` this engine serves (10 = V11-F). */
export const UORL_V10_MEM_MODE_MAX = 10;
/** Flags bit 16: direct readout (omits `ro_proj`; requires `ro_dim == d_model`). */
export const UORL_V10_FLAG_DIRECT_READOUT = 1 << 16;
/** Flags bit 17: appends Mechanism 11 / Tier-A Engram prime-modulus N-gram trailer after `[MTP]`. */
export const UORL_V10_FLAG_ENGRAM = 1 << 17;
/** Flags bit 18: appends Stage 3A spatial `φ`-scale early-exit trailer at the very end of `body`. */
export const UORL_V10_FLAG_STAGE3A = 1 << 18;
/** Flags bit 19: appends Pillar 3 Non-Abelian Wigner-D (`D¹+D²` on `2I`) trailer after `[STAGE3A]`. */
export const UORL_V10_FLAG_WIGNER_D = 1 << 19;
/** Flags bit 20: appends Stage 3B `Cl(0,6)` 64-frame Upper-R4 selector (`1,024 B`) after `[WIGNER_D]`. */
export const UORL_V10_FLAG_STAGE3B_CL06 = 1 << 20;
export const UORL_V10_FLAGS_KNOWN_MASK =
  UORL_V10_FLAG_TRAINED |
  UORL_V10_FLAG_TOKENIZER_EMBEDDED |
  UORL_V10_FLAG_MTP |
  UORL_V10_FLAG_CSR_READOUT |
  UORL_V10_FLAG_MOE_2I2I |
  UORL_V10_FLAG_S3_PRIMARY |
  UORL_V10_FLAG_STAGE3B |
  UORL_V10_FLAG_MEM_MODE |
  UORL_V10_MEM_MODE_MASK |
  UORL_V10_FLAG_DIRECT_READOUT |
  UORL_V10_FLAG_ENGRAM |
  UORL_V10_FLAG_STAGE3A |
  UORL_V10_FLAG_WIGNER_D |
  UORL_V10_FLAG_STAGE3B_CL06;

/** Flags word of a v10 file that records `memMode`. */
export function withMemModeFlag(flags: number, memMode: number): number {
  return (
    (flags & ~UORL_V10_MEM_MODE_MASK) |
    UORL_V10_FLAG_MEM_MODE |
    (memMode << UORL_V10_MEM_MODE_SHIFT)
  );
}

export const E8_ZERO_SENTINEL = 240;
export const E8_MAX_GROUP_SCALE = 32767;
export const E8_GSCALE_MULT = 131072; // 2^17

export function align4096(x: number): number {
  const rem = x % 4096;
  return rem === 0 ? x : x + (4096 - rem);
}

// ============================================================================
// 1. PURE-JS SYNCHRONOUS SHA-256 (Browser + Node, zero crypto/async dependency)
// ============================================================================

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export function sha256HexSyncV10(data: Uint8Array): string {
  const bitLenHi = Math.floor((data.length * 8) / 0x100000000);
  const bitLenLo = (data.length * 8) >>> 0;
  const paddedLen = Math.ceil((data.length + 9) / 64) * 64;
  const buf = new Uint8Array(paddedLen);
  buf.set(data, 0);
  buf[data.length] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setUint32(paddedLen - 8, bitLenHi, false);
  dv.setUint32(paddedLen - 4, bitLenLo, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;
  const w = new Uint32Array(64);

  for (let off = 0; off < paddedLen; off += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getUint32(off + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >>> 3);
      const s1 = ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + temp1) >>> 0;
      d = c; c = b; b = a; a = (temp1 + temp2) >>> 0;
    }
    h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map((x) => x.toString(16).padStart(8, '0'))
    .join('');
}

// ============================================================================
// 2. CANONICAL 241 x 8 DOUBLED E8 ROOT TABLE (§5.1)
// ============================================================================

let cachedRootTable241: Int8Array | null = null;

/**
 * Returns the canonical 241 x 8 `i8` doubled E8 root table (`1,928` bytes):
 *   - 0..111:   Type A (±1, ±1, 0^6) stored as ±2
 *   - 112..239: Type B (±1/2)^8 with even minus count stored as ±1
 *   - 240:      Zero sentinel [0, 0, 0, 0, 0, 0, 0, 0]
 * Bit-identical to `weight_codes_ste.cuh` and `docs/uorl-v10-e8-spec.md` §5.1.
 */
export function getE8DoubledRootTable241(): Int8Array {
  if (cachedRootTable241) return cachedRootTable241;
  const table = new Int8Array(241 * 8);

  let idx = 0;
  for (let i = 0; i < 8; i++) {
    for (let j = i + 1; j < 8; j++) {
      for (let s = 0; s < 4; s++) {
        const base = idx * 8;
        table[base + i] = (s & 2) !== 0 ? -2 : 2;
        table[base + j] = (s & 1) !== 0 ? -2 : 2;
        idx++;
      }
    }
  }

  for (let m = 0; m < 128; m++) {
    const base = (112 + m) * 8;
    let negCount = 0;
    for (let k = 0; k < 7; k++) {
      const neg = ((m >>> k) & 1) === 1;
      if (neg) negCount++;
      table[base + k] = neg ? -1 : 1;
    }
    table[base + 7] = (negCount & 1) === 1 ? -1 : 1;
  }

  // Row 240 stays all zeros (sentinel).
  cachedRootTable241 = table;
  return table;
}

// ============================================================================
// 3. EXACT R1 QUANTIZER (`quantizeE8Group64V10`, §8 R1 + Gate V2/V8)
// ============================================================================

/** IEEE-754 round-half-to-even matching C `lrintf` under default rounding mode. */
export function roundHalfToEven(x: number): number {
  const f = Math.floor(x);
  const frac = x - f;
  if (frac > 0.5) return f + 1;
  if (frac < 0.5) return f;
  return (f & 1) === 0 ? f : f + 1;
}

function encodeTypeAIndex(i: number, j: number, si: number, sj: number): number {
  let pair = 0;
  for (let a = 0; a < i; a++) pair += 7 - a;
  pair += j - i - 1;
  const s = (si < 0 ? 2 : 0) | (sj < 0 ? 1 : 0);
  return pair * 4 + s;
}

function findNearestE8RootV10(
  w: ArrayLike<number>,
  offset: number
): { idx: number; dot: number; gain: number } {
  let i1 = 0;
  let i2 = 1;
  let abs1 = -1;
  let abs2 = -1;
  for (let k = 0; k < 8; k++) {
    const a = Math.abs(w[offset + k]);
    if (a > abs1) {
      abs2 = abs1;
      i2 = i1;
      abs1 = a;
      i1 = k;
    } else if (a > abs2) {
      abs2 = a;
      i2 = k;
    }
  }
  const dotA = abs1 + abs2;
  if (dotA <= 1e-12) {
    return { idx: E8_ZERO_SENTINEL, dot: 0, gain: 0 };
  }

  let sumAbs = 0;
  let negCount = 0;
  let minIdx = 0;
  let minAbs = Infinity;
  let mask8 = 0;
  for (let k = 0; k < 8; k++) {
    const wk = w[offset + k];
    const a = Math.abs(wk);
    sumAbs += a;
    if (wk < 0) {
      negCount++;
      mask8 |= 1 << k;
    }
    if (a < minAbs) {
      minAbs = a;
      minIdx = k;
    }
  }
  let dotB = 0.5 * sumAbs;
  if ((negCount & 1) !== 0) {
    dotB -= minAbs;
    mask8 ^= 1 << minIdx;
  }

  if (dotA >= dotB) {
    const lo = i1 < i2 ? i1 : i2;
    const hi = i1 < i2 ? i2 : i1;
    const si = w[offset + lo] < 0 ? -1 : 1;
    const sj = w[offset + hi] < 0 ? -1 : 1;
    return { idx: encodeTypeAIndex(lo, hi, si, sj), dot: dotA, gain: 0.5 * dotA };
  }
  return { idx: 112 + (mask8 & 0x7f), dot: dotB, gain: 0.5 * dotB };
}

export interface E8Group64V10Encoded {
  readonly idx1: Uint8Array;   // length 8, values 0..240
  readonly idx2: Uint8Array;   // length 8, values 0..240
  readonly q1: Uint8Array;     // length 8, values 0..15
  readonly G: number;          // u16, 0..32767
  readonly rawG: number;       // unclamped integer G (exporter fails if > 32767)
  readonly overflow: boolean;  // true iff rawG > 32767
  readonly deq: Float32Array;  // length 64, exact G * W_tilde * 2^-19
}

/**
 * Exact normative §8 R1 group-64 E8 two-level share-half quantizer.
 * Guarantees canonical §4.1 output (including `G = 0` iff all 8 blocks zero,
 * per-block `q1 == 0` -> `idx1 = idx2 = 240`, and safe zero-scale handling for Gate V8).
 */
export function quantizeE8Group64V10(
  w64: ArrayLike<number>,
  offset = 0
): E8Group64V10Encoded {
  const rootTable = getE8DoubledRootTable241();
  const idx1 = new Uint8Array(8);
  const idx2 = new Uint8Array(8);
  const q1 = new Uint8Array(8);
  const rawG1 = new Float32Array(8);
  const deq = new Float32Array(64);

  idx1.fill(E8_ZERO_SENTINEL);
  idx2.fill(E8_ZERO_SENTINEL);

  let maxG = 0;
  for (let b = 0; b < 8; b++) {
    const r = findNearestE8RootV10(w64, offset + b * 8);
    idx1[b] = r.idx;
    rawG1[b] = r.gain;
    if (r.gain > maxG) maxG = r.gain;
  }

  const gScale = maxG > 1e-12 ? maxG / 15.0 : 0.0;
  const rawG = roundHalfToEven(gScale * E8_GSCALE_MULT);
  const overflow = rawG > E8_MAX_GROUP_SCALE;
  let G = rawG <= 0 ? 0 : rawG > E8_MAX_GROUP_SCALE ? E8_MAX_GROUP_SCALE : rawG;

  if (G === 0) {
    idx1.fill(E8_ZERO_SENTINEL);
    idx2.fill(E8_ZERO_SENTINEL);
    q1.fill(0);
    return { idx1, idx2, q1, G: 0, rawG, overflow: false, deq };
  }

  const gScalePrime = G / E8_GSCALE_MULT;
  const res = new Float32Array(8);
  let anyNonZero = false;

  for (let b = 0; b < 8; b++) {
    if (idx1[b] >= E8_ZERO_SENTINEL) {
      idx1[b] = E8_ZERO_SENTINEL;
      idx2[b] = E8_ZERO_SENTINEL;
      q1[b] = 0;
      continue;
    }
    let q = roundHalfToEven(rawG1[b] / gScalePrime);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    if (q === 0) {
      idx1[b] = E8_ZERO_SENTINEL;
      idx2[b] = E8_ZERO_SENTINEL;
      q1[b] = 0;
      continue;
    }

    q1[b] = q;
    anyNonZero = true;
    const g1Quant = q * gScalePrime;
    const r1Base = idx1[b] * 8;
    for (let j = 0; j < 8; j++) {
      res[j] = w64[offset + b * 8 + j] - g1Quant * (rootTable[r1Base + j] * 0.5);
    }

    const r2 = findNearestE8RootV10(res, 0);
    const g2 = 0.5 * g1Quant;
    if (r2.idx < E8_ZERO_SENTINEL && r2.dot * g2 - g2 * g2 > 0) {
      idx2[b] = r2.idx;
    } else {
      idx2[b] = E8_ZERO_SENTINEL;
    }

    const r2Base = idx2[b] * 8;
    for (let j = 0; j < 8; j++) {
      const v = 2 * rootTable[r1Base + j] + rootTable[r2Base + j];
      const wTilde = q * v;
      deq[b * 8 + j] = (G * wTilde) / 524288; // exact G * W_tilde * 2^-19
    }
  }

  if (!anyNonZero) {
    G = 0;
    idx1.fill(E8_ZERO_SENTINEL);
    idx2.fill(E8_ZERO_SENTINEL);
    q1.fill(0);
    deq.fill(0);
  }

  return { idx1, idx2, q1, G, rawG, overflow, deq };
}

// ============================================================================
// 4. v10 EXTENSION HEADER, MANIFEST, PLANE LAYOUT & CANONICAL VALIDATOR (§2–§6)
// ============================================================================

/** The memory mode recorded in a v10 file's flags, or undefined when the file does not record one. */
export function readRecordedMemMode(dv: DataView): number | undefined {
  const flags = dv.getUint32(80, true);
  const mode = (flags & UORL_V10_MEM_MODE_MASK) >>> UORL_V10_MEM_MODE_SHIFT;
  const recorded = (flags & UORL_V10_FLAG_MEM_MODE) !== 0;
  if (mode > UORL_V10_MEM_MODE_MAX || (!recorded && mode !== 0)) {
    throw new Error(`UORL v10 unsupported mem_mode=${mode} (flags 0x${flags.toString(16)})`);
  }
  return recorded ? mode : undefined;
}

export interface UorlStage3BConfig {
  readonly nLow: number;
  readonly nUp: number;
  readonly nPost: number;
  readonly stride: number;
  wUpInjQ10: Int16Array;
}

export interface UorlS3PrimaryBlockConfig {
  /** `[numHeads * 3 * 16]` i16 LE in Q15. */
  wRotorQ15: Int16Array;
  /** `[numHeads]` i16 LE in Q15. */
  omegaHeadQ15: Int16Array;
  /** `[numHeads * 9]` i16 LE in Q10 (in `[-32767, 32767]`). */
  classTableQ10: Int16Array;
  /** `[numHeads]` i16 LE in Q10 (in `[-1024, 1024]`). */
  gateS3Q10: Int16Array;
}

export interface UorlS3PrimaryConfig {
  readonly version: number;
  readonly window: number;
  readonly lMax: number;
  readonly couplingKQ15: number;
  readonly blocks: UorlS3PrimaryBlockConfig[];
}

export interface UorlV10ExtHeader {
  readonly extBytes: number;
  readonly weightCode: number;
  readonly groupSize: number;
  readonly gscaleShift: number;
  readonly flags: number;
  readonly trained: boolean;
  readonly tokenizerEmbedded: boolean;
  readonly mtp?: boolean;
  readonly csrReadout?: boolean;
  readonly moe2i2i?: boolean;
  readonly s3Primary: boolean;
  readonly stage3b: boolean;
  readonly stage3a?: boolean;
  readonly wignerD?: boolean;
  readonly stage3bCl06?: boolean;
  readonly directReadout?: boolean;
  readonly engram?: boolean;
  /** The memory mode the file records, or undefined for files from before flags bit 7. */
  readonly memMode?: number;
  readonly valNllX10000: number;
  readonly manifestBytes: number;
  readonly tokenizerBytes: number;
  readonly bodyOffset: number;
  readonly bodyBytes: number;
  readonly expertOffset: number;
  readonly expertBytes: number;
}

export interface UorlV10Manifest {
  readonly format: 'uorl';
  readonly version: 10;
  readonly trained: boolean;
  readonly steps: number;
  readonly val_nll: number;
  readonly val_bpb: number;
  readonly weight_code:
    | 'e8-2level-sharehalf-g64'
    | 'hopf2i-ham2-l21-g256'
    | 'uor-addr-tile4-b4-g256';
  readonly expert_bpw: 2.75 | 2.0625 | 1.125;
  readonly other_tensors: 'uorl-v8-hopf-lut';
  readonly trainer: string;
  readonly trainer_commit: string;
  readonly run: string;
  readonly data: string;
  readonly tokenizer_sha256: string;
  readonly created_utc: string;
}

export interface E8WasmSimdLike {
  matvecUp(
    matrixGroupOffset: number,
    rows: number,
    cols: number,
    actI16: Int16Array,
    outHidden: Int32Array
  ): void;
  matvecDownAccum(
    matrixGroupOffset: number,
    rows: number,
    cols: number,
    hidI16: Int16Array,
    wQ15: number,
    outExpert: Int32Array
  ): void;
}

export interface UorlV10ExpertSection {
  readonly weightCode?: number;
  readonly numBlocks: number;
  readonly numExperts: number;
  readonly dModel: number;
  readonly expertInter: number;
  readonly groupsPerMatrix: number;
  readonly totalGroups: number;
  /** Packed Plane I: E8 `16 B/grp` or Ham2 `48 B/grp`. */
  readonly planeI: Uint8Array;
  /** Packed Plane Q: E8 `4 B/grp` or Ham2 `16 B/grp`. */
  readonly planeQ: Uint8Array;
  /** Packed Plane G: `totalGroups` u16 values (`0..32767`). */
  readonly planeG: Uint16Array;
  readonly padItoQ: number;
  readonly padQtoG: number;
  readonly expertBytes: number;
  wasmEngine?: E8WasmSimdLike;
}

export interface UorlV10ParsedMetadata {
  readonly ext: UorlV10ExtHeader;
  readonly manifest: UorlV10Manifest;
  readonly manifestJson: string;
  readonly embeddedTokenizerJson: string | null;
  readonly experts: UorlV10ExpertSection;
}

export function computeV10ExpertPlaneOffsets(
  expertOffset: number,
  totalGroups: number,
  weightCode = UORL_V10_WEIGHT_CODE_E8
): {
  iOffset: number;
  iBytes: number;
  qOffset: number;
  qBytes: number;
  gOffset: number;
  gBytes: number;
  padItoQ: number;
  padQtoG: number;
  expertBytes: number;
} {
  const isHam2 = weightCode === UORL_V10_WEIGHT_CODE_HOPF2I_HAM2;
  const isTile4 = weightCode === UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4;
  const iPer = isTile4 ? 32 : isHam2 ? 48 : 16;
  const qPer = isTile4 ? 2 : isHam2 ? 16 : 4;
  const iOffset = expertOffset;
  const iBytes = totalGroups * iPer;
  const qOffset = align4096(iOffset + iBytes);
  const padItoQ = qOffset - (iOffset + iBytes);
  const qBytes = totalGroups * qPer;
  const gOffset = align4096(qOffset + qBytes);
  const padQtoG = gOffset - (qOffset + qBytes);
  const gBytes = totalGroups * 2;
  const expertBytes = (gOffset - expertOffset) + gBytes;
  return { iOffset, iBytes, qOffset, qBytes, gOffset, gBytes, padItoQ, padQtoG, expertBytes };
}

function assertAllZeroBytes(bytes: Uint8Array, start: number, end: number, label: string): void {
  for (let i = start; i < end; i++) {
    if (bytes[i] !== 0) {
      throw new Error(`UORL v10 non-zero padding byte 0x${bytes[i].toString(16)} in ${label} at offset ${i}`);
    }
  }
}

function readU64Safe(dv: DataView, offset: number, field: string): number {
  const v = dv.getBigUint64(offset, true);
  if (v > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new Error(`UORL v10 u64 field ${field} exceeds JS safe integer range`);
  }
  return Number(v);
}

/**
 * Validates canonical form (§4.1 / Gate V7) across every packed E8 group:
 *  - every index byte <= 240
 *  - if q1[k] == 0 or idx1[k] == 240, then q1[k] == 0, idx1[k] == 240, idx2[k] == 240
 *  - G <= 32767
 *  - G == 0 if and only if all 8 blocks of the group are zero blocks
 */
export function validateCanonicalE8Planes(
  planeI: Uint8Array,
  planeQ: Uint8Array,
  planeG: Uint16Array,
  totalGroups: number
): void {
  if (planeI.byteLength !== totalGroups * 16) {
    throw new Error(`UORL v10 Plane I size mismatch: got ${planeI.byteLength}, expected ${totalGroups * 16}`);
  }
  if (planeQ.byteLength !== totalGroups * 4) {
    throw new Error(`UORL v10 Plane Q size mismatch: got ${planeQ.byteLength}, expected ${totalGroups * 4}`);
  }
  if (planeG.length !== totalGroups) {
    throw new Error(`UORL v10 Plane G length mismatch: got ${planeG.length}, expected ${totalGroups}`);
  }

  for (let g = 0; g < totalGroups; g++) {
    const G = planeG[g];
    if (G > E8_MAX_GROUP_SCALE) {
      throw new Error(`UORL v10 canonical violation at group ${g}: G=${G} exceeds ${E8_MAX_GROUP_SCALE}`);
    }
    const iBase = g * 16;
    const qBase = g * 4;
    let allZero = true;
    for (let k = 0; k < 8; k++) {
      const idx1 = planeI[iBase + k];
      const idx2 = planeI[iBase + 8 + k];
      const qByte = planeQ[qBase + (k >>> 1)];
      const q1 = (k & 1) === 0 ? (qByte & 0x0f) : (qByte >>> 4);

      if (idx1 > E8_ZERO_SENTINEL || idx2 > E8_ZERO_SENTINEL) {
        throw new Error(
          `UORL v10 canonical violation at group ${g} block ${k}: out-of-range root index (${idx1}, ${idx2})`
        );
      }
      if (q1 === 0 || idx1 === E8_ZERO_SENTINEL) {
        if (q1 !== 0 || idx1 !== E8_ZERO_SENTINEL || idx2 !== E8_ZERO_SENTINEL) {
          throw new Error(
            `UORL v10 canonical violation at group ${g} block ${k}: non-canonical zero block (idx1=${idx1}, q1=${q1}, idx2=${idx2})`
          );
        }
      } else {
        allZero = false;
      }
    }
    if (G === 0 && !allZero) {
      throw new Error(`UORL v10 canonical violation at group ${g}: G=0 with non-zero block`);
    }
    if (G > 0 && allZero) {
      throw new Error(`UORL v10 canonical violation at group ${g}: G=${G} on an all-zero group`);
    }
  }
}

export function verifyExternalTokenizerSha256V10(
  manifest: UorlV10Manifest,
  tokenizerBytes: Uint8Array | string
): void {
  const bytes = typeof tokenizerBytes === 'string' ? new TextEncoder().encode(tokenizerBytes) : tokenizerBytes;
  const actual = sha256HexSyncV10(bytes);
  if (manifest.tokenizer_sha256 && actual !== manifest.tokenizer_sha256.toLowerCase()) {
    throw new Error(
      `UORL v10 tokenizer SHA-256 mismatch: expected ${manifest.tokenizer_sha256}, got ${actual}`
    );
  }
}

export function parseUorlV10Sections(
  bytes: Uint8Array,
  header: {
    numBlocks: number;
    dModel: number;
    expertInter: number;
    numExperts: number;
    trainSteps: number;
    valBpbX1000: number;
  },
  mountWasmSimd = true
): UorlV10ParsedMetadata {
  if (bytes.byteLength < 128) {
    throw new Error(`UORL v10 file too small (${bytes.byteLength} bytes < 128)`);
  }
  if (header.dModel === 0 || header.dModel % 64 !== 0) {
    throw new Error(`UORL v10 requires d_model % 64 == 0, got ${header.dModel}`);
  }
  if (header.expertInter === 0 || header.expertInter % 64 !== 0) {
    throw new Error(`UORL v10 requires expert_inter % 64 == 0, got ${header.expertInter}`);
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const extBytes = dv.getUint32(64, true);
  const weightCode = dv.getUint32(68, true);
  const groupSize = dv.getUint32(72, true);
  const gscaleShift = dv.getUint32(76, true);
  const flags = dv.getUint32(80, true);
  const valNllX10000 = dv.getUint32(84, true);
  const manifestBytes = dv.getUint32(88, true);
  const tokenizerBytes = dv.getUint32(92, true);
  const bodyOffset = readU64Safe(dv, 96, 'body_offset');
  const bodyBytes = readU64Safe(dv, 104, 'body_bytes');
  const expertOffset = readU64Safe(dv, 112, 'expert_offset');
  const expertBytes = readU64Safe(dv, 120, 'expert_bytes');

  if (extBytes !== UORL_V10_EXT_HEADER_BYTES) {
    throw new Error(`UORL v10 invalid ext_bytes=${extBytes} (expected 64)`);
  }
  if (
    weightCode !== UORL_V10_WEIGHT_CODE_E8 &&
    weightCode !== UORL_V10_WEIGHT_CODE_HOPF2I_HAM2 &&
    weightCode !== UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4
  ) {
    throw new Error(`UORL v10 unsupported weight_code=${weightCode} (expected 1, 3, or 4)`);
  }
  const isHam2 = weightCode === UORL_V10_WEIGHT_CODE_HOPF2I_HAM2;
  const isTile4 = weightCode === UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4;
  const expectedGroupSize =
    isHam2 || isTile4 ? UORL_V10_TILE4_GROUP_SIZE : UORL_V10_GROUP_SIZE;
  if (groupSize !== expectedGroupSize) {
    throw new Error(
      `UORL v10 invalid group_size=${groupSize} (expected ${expectedGroupSize} for weight_code=${weightCode})`
    );
  }
  if (gscaleShift !== UORL_V10_GSCALE_SHIFT) {
    throw new Error(`UORL v10 invalid gscale_shift=${gscaleShift} (expected 17)`);
  }
  if ((flags & ~UORL_V10_FLAGS_KNOWN_MASK) !== 0) {
    throw new Error(`UORL v10 unknown flags bits set: 0x${flags.toString(16)}`);
  }
  const memMode = readRecordedMemMode(dv);

  const trained = (flags & UORL_V10_FLAG_TRAINED) !== 0;
  const tokenizerEmbedded = (flags & UORL_V10_FLAG_TOKENIZER_EMBEDDED) !== 0;
  if (tokenizerEmbedded && tokenizerBytes === 0) {
    throw new Error('UORL v10 flags.tokenizer_embedded is set but tokenizer_bytes is 0');
  }
  if (!tokenizerEmbedded && tokenizerBytes !== 0) {
    throw new Error(`UORL v10 flags.tokenizer_embedded is 0 but tokenizer_bytes=${tokenizerBytes}`);
  }
  if (manifestBytes === 0) {
    throw new Error('UORL v10 manifest_bytes must be > 0');
  }

  const metaEnd = 128 + manifestBytes + tokenizerBytes;
  const expectedBodyOffset = align4096(metaEnd);
  if (bodyOffset % 4096 !== 0 || bodyOffset !== expectedBodyOffset) {
    throw new Error(
      `UORL v10 invalid body_offset=${bodyOffset} (expected 4096-aligned ${expectedBodyOffset})`
    );
  }
  const bodyEnd = bodyOffset + bodyBytes;
  const expectedExpertOffset = align4096(bodyEnd);
  if (expertOffset % 4096 !== 0 || expertOffset !== expectedExpertOffset) {
    throw new Error(
      `UORL v10 invalid expert_offset=${expertOffset} (expected 4096-aligned ${expectedExpertOffset})`
    );
  }
  if (expertOffset + expertBytes !== bytes.byteLength) {
    throw new Error(
      `UORL v10 file length mismatch: expert_offset + expert_bytes = ${expertOffset + expertBytes}, file has ${bytes.byteLength} bytes`
    );
  }

  assertAllZeroBytes(bytes, metaEnd, bodyOffset, 'header-to-body pad');
  assertAllZeroBytes(bytes, bodyEnd, expertOffset, 'body-to-expert pad');

  // Parse and validate §6 manifest JSON
  const decoder = new TextDecoder('utf-8', { fatal: true });
  const manifestSlice = bytes.subarray(128, 128 + manifestBytes);
  const manifestJson = decoder.decode(manifestSlice);
  let manifest: UorlV10Manifest;
  try {
    manifest = JSON.parse(manifestJson) as UorlV10Manifest;
  } catch (err) {
    throw new Error(`UORL v10 invalid manifest JSON: ${err instanceof Error ? err.message : String(err)}`);
  }

  if (manifest.format !== 'uorl' || manifest.version !== 10) {
    throw new Error(`UORL v10 manifest format/version mismatch (${manifest.format}/${manifest.version})`);
  }
  const wantWcName = isTile4
    ? UORL_V10_WEIGHT_CODE_TILE4_NAME
    : isHam2
      ? UORL_V10_WEIGHT_CODE_HAM2_NAME
      : UORL_V10_WEIGHT_CODE_E8_NAME;
  const wantBpw = isTile4 ? 1.125 : isHam2 ? 2.0625 : 2.75;
  if (manifest.weight_code !== wantWcName || manifest.expert_bpw !== wantBpw) {
    throw new Error(`UORL v10 manifest weight_code/bpw mismatch (${manifest.weight_code}/${manifest.expert_bpw})`);
  }
  if (manifest.other_tensors !== 'uorl-v8-hopf-lut') {
    throw new Error(`UORL v10 manifest other_tensors mismatch (${manifest.other_tensors})`);
  }
  if (typeof manifest.trained !== 'boolean' || manifest.trained !== trained) {
    throw new Error(`UORL v10 manifest.trained (${manifest.trained}) != flags.trained (${trained})`);
  }
  if (manifest.steps !== header.trainSteps) {
    throw new Error(`UORL v10 manifest.steps (${manifest.steps}) != header.train_steps (${header.trainSteps})`);
  }
  if (Math.round(manifest.val_nll * 10000) !== valNllX10000) {
    throw new Error(
      `UORL v10 manifest.val_nll (${manifest.val_nll}) != ext.val_nll_x10000 (${valNllX10000})`
    );
  }
  if (Math.round(manifest.val_bpb * 1000) !== header.valBpbX1000) {
    throw new Error(
      `UORL v10 manifest.val_bpb (${manifest.val_bpb}) != header.val_bpb_x1000 (${header.valBpbX1000})`
    );
  }
  if (trained) {
    if (header.trainSteps <= 0 || valNllX10000 <= 0) {
      throw new Error('UORL v10 trained checkpoint requires train_steps > 0 and val_nll_x10000 > 0');
    }
    if (typeof manifest.tokenizer_sha256 !== 'string' || !/^[0-9a-f]{64}$/i.test(manifest.tokenizer_sha256)) {
      throw new Error('UORL v10 trained checkpoint requires a 64-hex tokenizer_sha256 in manifest');
    }
  }

  let embeddedTokenizerJson: string | null = null;
  if (tokenizerEmbedded) {
    const tokSlice = bytes.subarray(128 + manifestBytes, 128 + manifestBytes + tokenizerBytes);
    const actualSha = sha256HexSyncV10(tokSlice);
    if (actualSha !== manifest.tokenizer_sha256.toLowerCase()) {
      throw new Error(
        `UORL v10 embedded tokenizer SHA-256 mismatch: manifest=${manifest.tokenizer_sha256}, actual=${actualSha}`
      );
    }
    embeddedTokenizerJson = decoder.decode(tokSlice);
  }

  // Validate expert plane sizes, zero pads, and canonical form (E8 g64 or Ham2 g256)
  const groupsPerMatrix = (header.expertInter * header.dModel) / expectedGroupSize;
  const totalGroups = header.numBlocks * header.numExperts * 2 * groupsPerMatrix;
  const planes = computeV10ExpertPlaneOffsets(expertOffset, totalGroups, weightCode);
  if (expertBytes !== planes.expertBytes) {
    throw new Error(
      `UORL v10 expert_bytes mismatch: header=${expertBytes}, expected ${planes.expertBytes}`
    );
  }
  assertAllZeroBytes(bytes, planes.iOffset + planes.iBytes, planes.qOffset, 'Plane I-to-Q pad');
  assertAllZeroBytes(bytes, planes.qOffset + planes.qBytes, planes.gOffset, 'Plane Q-to-G pad');

  const planeI = bytes.slice(planes.iOffset, planes.iOffset + planes.iBytes);
  const planeQ = bytes.slice(planes.qOffset, planes.qOffset + planes.qBytes);
  const planeG = new Uint16Array(totalGroups);
  for (let g = 0; g < totalGroups; g++) {
    planeG[g] = dv.getUint16(planes.gOffset + g * 2, true);
  }

  if (isTile4) {
    validateCanonicalTile4Planes(planeI, planeQ, planeG, totalGroups, DEFAULT_TILE4_CODEBOOK_K);
  } else if (isHam2) {
    validateCanonicalHam2Planes(planeI, planeQ, planeG, totalGroups);
  } else {
    validateCanonicalE8Planes(planeI, planeQ, planeG, totalGroups);
  }

  const ext: UorlV10ExtHeader = {
    extBytes,
    weightCode,
    groupSize,
    gscaleShift,
    flags,
    trained,
    tokenizerEmbedded,
    mtp: (flags & UORL_V10_FLAG_MTP) !== 0,
    csrReadout: (flags & UORL_V10_FLAG_CSR_READOUT) !== 0,
    moe2i2i: (flags & UORL_V10_FLAG_MOE_2I2I) !== 0,
    s3Primary: (flags & UORL_V10_FLAG_S3_PRIMARY) !== 0,
    stage3b: (flags & UORL_V10_FLAG_STAGE3B) !== 0,
    stage3a: (flags & UORL_V10_FLAG_STAGE3A) !== 0,
    wignerD: (flags & UORL_V10_FLAG_WIGNER_D) !== 0,
    stage3bCl06: (flags & UORL_V10_FLAG_STAGE3B_CL06) !== 0,
    directReadout: (flags & UORL_V10_FLAG_DIRECT_READOUT) !== 0,
    engram: (flags & UORL_V10_FLAG_ENGRAM) !== 0,
    memMode,
    valNllX10000,
    manifestBytes,
    tokenizerBytes,
    bodyOffset,
    bodyBytes,
    expertOffset,
    expertBytes,
  };

  let wasmEngine: WasmSimd128E8Engine | undefined;
  if (mountWasmSimd && !isHam2 && !isTile4 && totalGroups > 0) {
    try {
      wasmEngine = new WasmSimd128E8Engine(planeI, planeQ, planeG, Math.max(header.dModel, header.expertInter));
    } catch {
      wasmEngine = undefined;
    }
  }

  return {
    ext,
    manifest,
    manifestJson,
    embeddedTokenizerJson,
    experts: {
      weightCode,
      numBlocks: header.numBlocks,
      numExperts: header.numExperts,
      dModel: header.dModel,
      expertInter: header.expertInter,
      groupsPerMatrix,
      totalGroups,
      planeI,
      planeQ,
      planeG,
      padItoQ: planes.padItoQ,
      padQtoG: planes.padQtoG,
      expertBytes: planes.expertBytes,
      wasmEngine,
    },
  };
}

// ============================================================================
// 5. EXACT SCALAR i64 (BigInt) REFERENCE FORWARD (§5.3)
// ============================================================================

export function getV10MatrixGroupOffset(
  experts: UorlV10ExpertSection,
  blockIdx: number,
  expertIdx: number,
  isDown: boolean
): number {
  return ((blockIdx * experts.numExperts + expertIdx) * 2 + (isDown ? 1 : 0)) * experts.groupsPerMatrix;
}

/**
 * Exact §5.3 scalar reference for routed expert `up` projection:
 *   D_g  = sum_{c in group g} a[c] * W_tilde[c]   (i32)
 *   acc  = sum_g G_g * D_g                        (i64)
 *   out[r] = acc > 0 ? min(acc >> 16, 4096) : 0
 */
export function e8MatvecUpScalarI64(
  experts: UorlV10ExpertSection,
  matrixGroupOffset: number,
  rows: number,
  cols: number,
  actI16: Int16Array,
  outHidden: Int32Array
): void {
  const rootTable = getE8DoubledRootTable241();
  const { planeI, planeQ, planeG } = experts;
  const groupsPerRow = cols >>> 6;

  for (let r = 0; r < rows; r++) {
    const rowGroupBase = matrixGroupOffset + r * groupsPerRow;
    let acc = 0n;
    for (let g = 0; g < groupsPerRow; g++) {
      const grp = rowGroupBase + g;
      const G = planeG[grp];
      if (G === 0) continue;
      const iBase = grp * 16;
      const qBase = grp * 4;
      const cGroup = g << 6;
      let dg = 0;
      for (let k = 0; k < 8; k++) {
        const qByte = planeQ[qBase + (k >>> 1)];
        const q1 = (k & 1) === 0 ? (qByte & 0x0f) : (qByte >>> 4);
        if (q1 === 0) continue;
        const r1Off = planeI[iBase + k] * 8;
        const r2Off = planeI[iBase + 8 + k] * 8;
        const cBase = cGroup + (k << 3);
        let blkDot = 0;
        for (let j = 0; j < 8; j++) {
          const v = (rootTable[r1Off + j] << 1) + rootTable[r2Off + j];
          blkDot += actI16[cBase + j] * v;
        }
        dg += blkDot * q1;
      }
      acc += BigInt(G) * BigInt(dg);
    }
    if (acc > 0n) {
      const shifted = acc >> 16n;
      outHidden[r] = shifted > 4096n ? 4096 : Number(shifted);
    } else {
      outHidden[r] = 0;
    }
  }
}

/**
 * Exact §5.3 scalar reference for routed expert `down` projection with Q15 routing weight:
 *   D_g    = sum_{c in group g} h[c] * W_tilde[c]   (i32)
 *   acc    = sum_g G_g * D_g                        (i64)
 *   scaled = acc >> 18
 *   out[r] += (scaled * w_q15) >> 15                (i64 product)
 */
export function e8MatvecDownAccumScalarI64(
  experts: UorlV10ExpertSection,
  matrixGroupOffset: number,
  rows: number,
  cols: number,
  hidI16: Int16Array,
  wQ15: number,
  outExpert: Int32Array
): void {
  const rootTable = getE8DoubledRootTable241();
  const { planeI, planeQ, planeG } = experts;
  const groupsPerRow = cols >>> 6;
  const wBig = BigInt(wQ15);

  for (let r = 0; r < rows; r++) {
    const rowGroupBase = matrixGroupOffset + r * groupsPerRow;
    let acc = 0n;
    for (let g = 0; g < groupsPerRow; g++) {
      const grp = rowGroupBase + g;
      const G = planeG[grp];
      if (G === 0) continue;
      const iBase = grp * 16;
      const qBase = grp * 4;
      const cGroup = g << 6;
      let dg = 0;
      for (let k = 0; k < 8; k++) {
        const qByte = planeQ[qBase + (k >>> 1)];
        const q1 = (k & 1) === 0 ? (qByte & 0x0f) : (qByte >>> 4);
        if (q1 === 0) continue;
        const r1Off = planeI[iBase + k] * 8;
        const r2Off = planeI[iBase + 8 + k] * 8;
        const cBase = cGroup + (k << 3);
        let blkDot = 0;
        for (let j = 0; j < 8; j++) {
          const v = (rootTable[r1Off + j] << 1) + rootTable[r2Off + j];
          blkDot += hidI16[cBase + j] * v;
        }
        dg += blkDot * q1;
      }
      acc += BigInt(G) * BigInt(dg);
    }
    const scaled = acc >> 18n;
    outExpert[r] += Number((scaled * wBig) >> 15n);
  }
}

// ============================================================================
// 6. HAND-ASSEMBLED WEBASSEMBLY SIMD128 E8 KERNEL (§5.3 + §10 + Gate V6)
//    Uses `v128.load8x8_s`, `i16x8.add`, `i16x8.mul`, `i32x4.dot_i16x8_s`,
//    and native 64-bit `i64` cross-group accumulation (ZERO float, ZERO BigInt).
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

function buildE8Simd128Wasm(): Uint8Array<ArrayBuffer> {
  const encStr = (s: string) => [s.length, ...Array.from(s).map((c) => c.charCodeAt(0))];

  // Type 0 (up):   (i32 x 8) -> ()
  // Type 1 (down): (i32 x 9) -> ()
  const type0 = [0x60, 8, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0];
  const type1 = [0x60, 9, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0];
  const typeSection = wasmSection(1, [2, ...type0, ...type1]);

  const importSection = wasmSection(2, [
    1,
    ...encStr('env'),
    ...encStr('memory'),
    0x02,
    0x00,
    ...uleb(1),
  ]);

  const funcSection = wasmSection(3, [2, 0, 1]);
  const exportSection = wasmSection(7, [
    2,
    ...encStr('e8_matvec_up_simd128'), 0x00, 0,
    ...encStr('e8_matvec_down_accum_simd128'), 0x00, 1,
  ]);

  const localGet = (i: number) => [0x20, ...uleb(i)];
  const localSet = (i: number) => [0x21, ...uleb(i)];
  const localTee = (i: number) => [0x22, ...uleb(i)];
  const i32Const = (v: number) => [0x41, ...sleb(v)];
  const i64Const = (v: number) => [0x42, ...sleb(v)];
  const i32Load = (align = 2, offset = 0) => [0x28, ...uleb(align), ...uleb(offset)];
  const i32Load8U = (offset = 0) => [0x2d, 0x00, ...uleb(offset)];
  const i32Load16U = (offset = 0) => [0x2f, 0x01, ...uleb(offset)];
  const i32Store = (align = 2, offset = 0) => [0x36, ...uleb(align), ...uleb(offset)];

  const v128Load = (align = 2, offset = 0) => [...simdOp(0x00), ...uleb(align), ...uleb(offset)];
  const v128Load8x8S = (align = 3, offset = 0) => [...simdOp(0x01), ...uleb(align), ...uleb(offset)];
  const i16x8Splat = () => simdOp(0x10);
  const i32x4Splat = () => simdOp(0x11);
  const i32x4Extract = (lane: number) => [...simdOp(0x1b), lane];
  const i16x8Add = () => simdOp(0x8e);
  const i16x8Mul = () => simdOp(0x95);
  const i32x4Add = () => simdOp(0xae);
  const i32x4DotI16x8S = () => simdOp(0xba);

  /**
   * Builds either the `up` or `down` matvec function body.
   * Shared params 0..7: rootPtr, iPtr, qPtr, gPtr, actPtr, outPtr, rows, groupsPerRow
   * Down extra param 8: wQ15
   */
  const buildFuncBody = (isDown: boolean): number[] => {
    const base = isDown ? 9 : 8;
    const L_r = base + 0;        // i32
    const L_g = base + 1;        // i32
    const L_k = base + 2;        // i32
    const L_grp = base + 3;      // i32 (linear group index)
    const L_iTile = base + 4;    // i32
    const L_qTile = base + 5;    // i32
    const L_G = base + 6;        // i32
    const L_dg = base + 7;       // i32
    const L_tmp = base + 8;      // i32
    const L_acc64 = base + 9;    // i64
    const L_accV = base + 10;    // v128 (i32x4)
    const L_r1V = base + 11;     // v128 (i16x8)

    const epilogue: number[] = isDown
      ? [
          // out[r] += i32.wrap_i64(((acc64 >> 18) * i64(wQ15)) >> 15)
          ...localGet(5), ...localGet(L_r), ...i32Const(2), 0x74, 0x6a, // addr = outPtr + (r << 2)
          ...localTee(L_tmp),
          ...localGet(L_tmp), ...i32Load(2, 0),
          ...localGet(L_acc64), ...i64Const(18), 0x87, // i64.shr_s
          ...localGet(8), 0xac,                        // i64.extend_i32_s(wQ15)
          0x7e,                                        // i64.mul
          ...i64Const(15), 0x87,                       // i64.shr_s
          0xa7,                                        // i32.wrap_i64
          0x6a,                                        // i32.add
          ...i32Store(2, 0),
        ]
      : [
          // out[r] = acc64 > 0 ? min(i32(acc64 >> 16), 4096) : 0
          ...localGet(5), ...localGet(L_r), ...i32Const(2), 0x74, 0x6a, // addr
          ...localGet(L_acc64), ...i64Const(0), 0x55, // i64.gt_s
          0x04, 0x7f, // if (result i32)
            ...localGet(L_acc64), ...i64Const(16), 0x87, // i64.shr_s
            ...localTee(L_acc64),
            ...i64Const(4096),
            0x55, // i64.gt_s
            0x04, 0x7f,
              ...i32Const(4096),
            0x05,
              ...localGet(L_acc64),
              0xa7, // i32.wrap_i64
            0x0b,
          0x05, // else
            ...i32Const(0),
          0x0b,
          ...i32Store(2, 0),
        ];

    const code: number[] = [
      // Locals: 9 x i32, 1 x i64, 2 x v128
      3,
      9, 0x7f,
      1, 0x7e,
      2, 0x7b,

      // r = 0
      ...i32Const(0), ...localSet(L_r),

      // Row loop
      0x02, 0x40,
        0x03, 0x40,
          ...localGet(L_r), ...localGet(6), 0x4e, 0x0d, 1, // if r >= rows break

          // acc64 = 0
          ...i64Const(0), ...localSet(L_acc64),
          // grp = r * groupsPerRow
          ...localGet(L_r), ...localGet(7), 0x6c, ...localSet(L_grp),
          // g = 0
          ...i32Const(0), ...localSet(L_g),

          // Group loop
          0x02, 0x40,
            0x03, 0x40,
              ...localGet(L_g), ...localGet(7), 0x4e, 0x0d, 1, // if g >= groupsPerRow break

              // G = gPtr[grp]
              ...localGet(3), ...localGet(L_grp), ...i32Const(1), 0x74, 0x6a, ...i32Load16U(0),
              ...localTee(L_G),
              0x04, 0x40, // if G != 0
                // iTile = iPtr + (grp << 4); qTile = qPtr + (grp << 2)
                ...localGet(1), ...localGet(L_grp), ...i32Const(4), 0x74, 0x6a, ...localSet(L_iTile),
                ...localGet(2), ...localGet(L_grp), ...i32Const(2), 0x74, 0x6a, ...localSet(L_qTile),
                // groupAccV = [0, 0, 0, 0]
                ...i32Const(0), ...i32x4Splat(), ...localSet(L_accV),

                // Block loop k = 0..7
                ...i32Const(0), ...localSet(L_k),
                0x02, 0x40,
                  0x03, 0x40,
                    ...localGet(L_k), ...i32Const(8), 0x4e, 0x0d, 1,

                    // q1 = (qTile[k >> 1] >>> ((k & 1) << 2)) & 15
                    ...localGet(L_qTile), ...localGet(L_k), ...i32Const(1), 0x76, 0x6a, ...i32Load8U(0),
                    ...localGet(L_k), ...i32Const(1), 0x71, ...i32Const(2), 0x74,
                    0x76, // i32.shr_u
                    ...i32Const(15), 0x71, // i32.and
                    ...localTee(L_tmp),
                    0x04, 0x40, // if q1 != 0
                      // r1V = v128.load8x8_s(rootPtr + (iTile[k] << 3))
                      ...localGet(0),
                      ...localGet(L_iTile), ...localGet(L_k), 0x6a, ...i32Load8U(0),
                      ...i32Const(3), 0x74, 0x6a,
                      ...v128Load8x8S(3, 0),
                      ...localTee(L_r1V),
                      ...localGet(L_r1V),
                      ...i16x8Add(), // 2 * r1

                      // r2V = v128.load8x8_s(rootPtr + (iTile[k + 8] << 3))
                      ...localGet(0),
                      ...localGet(L_iTile), ...localGet(L_k), 0x6a, ...i32Load8U(8),
                      ...i32Const(3), 0x74, 0x6a,
                      ...v128Load8x8S(3, 0),
                      ...i16x8Add(), // v = 2*r1 + r2

                      // w = v * splat(q1)
                      ...localGet(L_tmp), ...i16x8Splat(),
                      ...i16x8Mul(),

                      // x = v128.load(actPtr + (g << 7) + (k << 4))
                      ...localGet(4),
                      ...localGet(L_g), ...i32Const(7), 0x74, 0x6a,
                      ...localGet(L_k), ...i32Const(4), 0x74, 0x6a,
                      ...v128Load(2, 0),

                      // groupAccV += i32x4.dot_i16x8_s(w, x)
                      ...i32x4DotI16x8S(),
                      ...localGet(L_accV),
                      ...i32x4Add(),
                      ...localSet(L_accV),
                    0x0b,

                    ...localGet(L_k), ...i32Const(1), 0x6a, ...localSet(L_k),
                    0x0c, 0,
                  0x0b,
                0x0b,

                // dg = lane0 + lane1 + lane2 + lane3
                ...localGet(L_accV), ...i32x4Extract(0),
                ...localGet(L_accV), ...i32x4Extract(1), 0x6a,
                ...localGet(L_accV), ...i32x4Extract(2), 0x6a,
                ...localGet(L_accV), ...i32x4Extract(3), 0x6a,
                ...localSet(L_dg),

                // acc64 += i64(G) * i64(dg)
                ...localGet(L_acc64),
                ...localGet(L_G), 0xac,
                ...localGet(L_dg), 0xac,
                0x7e, // i64.mul
                0x7c, // i64.add
                ...localSet(L_acc64),
              0x0b,

              // g++, grp++
              ...localGet(L_g), ...i32Const(1), 0x6a, ...localSet(L_g),
              ...localGet(L_grp), ...i32Const(1), 0x6a, ...localSet(L_grp),
              0x0c, 0,
            0x0b,
          0x0b,

          ...epilogue,

          // r++
          ...localGet(L_r), ...i32Const(1), 0x6a, ...localSet(L_r),
          0x0c, 0,
        0x0b,
      0x0b,
      0x0b, // end func
    ];
    return [...uleb(code.length), ...code];
  };

  const codeSection = wasmSection(10, [2, ...buildFuncBody(false), ...buildFuncBody(true)]);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSection,
    ...importSection,
    ...funcSection,
    ...exportSection,
    ...codeSection,
  ]);
}

let cachedE8WasmModule: WebAssembly.Module | null = null;

function getCompiledE8WasmModule(): WebAssembly.Module {
  if (!cachedE8WasmModule) {
    cachedE8WasmModule = new WebAssembly.Module(buildE8Simd128Wasm());
  }
  return cachedE8WasmModule;
}

interface E8WasmExports {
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
}

/**
 * 4096-byte page-aligned WASM SIMD128 arena for packed v10 E8 routed experts.
 * Stores I, Q, and G planes directly (zero expansion to i8!) and executes exact
 * §5.3 integer forward math with `v128.load8x8_s` + `i32x4.dot_i16x8_s` + `i64`.
 */
export class WasmSimd128E8Engine {
  readonly memory: WebAssembly.Memory;
  readonly exports: E8WasmExports;
  readonly rootPtr: number;
  readonly actPtr: number;
  readonly outPtr: number;
  readonly iBasePtr: number;
  readonly qBasePtr: number;
  readonly gBasePtr: number;
  readonly maxDim: number;
  private actView: Int16Array;
  private outView: Int32Array;

  constructor(
    planeI: Uint8Array,
    planeQ: Uint8Array,
    planeG: Uint16Array,
    maxDim: number
  ) {
    this.maxDim = Math.max(64, maxDim);
    // Arena layout (all 4096-byte aligned for optimal SIMD/cacheline tiling):
    //   [0 .. 4096): root table (1,928 B)
    //   [4096 .. actEnd): scratch actI16 (maxDim * 2 B) + outI32 (maxDim * 4 B)
    //   iBasePtr (4096-aligned): planeI
    //   qBasePtr (4096-aligned): planeQ
    //   gBasePtr (4096-aligned): planeG
    this.rootPtr = 0;
    this.actPtr = 4096;
    const outStart = align4096(this.actPtr + this.maxDim * 2);
    this.outPtr = outStart;
    this.iBasePtr = align4096(outStart + this.maxDim * 4);
    this.qBasePtr = align4096(this.iBasePtr + planeI.byteLength);
    this.gBasePtr = align4096(this.qBasePtr + planeQ.byteLength);
    const totalBytes = align4096(this.gBasePtr + planeG.byteLength);
    const pages = Math.max(1, Math.ceil(totalBytes / 65536));

    this.memory = new WebAssembly.Memory({ initial: pages });
    const inst = new WebAssembly.Instance(getCompiledE8WasmModule(), {
      env: { memory: this.memory },
    });
    this.exports = inst.exports as unknown as E8WasmExports;

    const u8 = new Uint8Array(this.memory.buffer);
    const roots = getE8DoubledRootTable241();
    u8.set(new Uint8Array(roots.buffer, roots.byteOffset, roots.byteLength), this.rootPtr);
    u8.set(planeI, this.iBasePtr);
    u8.set(planeQ, this.qBasePtr);
    const gView = new Uint16Array(this.memory.buffer, this.gBasePtr, planeG.length);
    gView.set(planeG);

    this.actView = new Int16Array(this.memory.buffer, this.actPtr, this.maxDim);
    this.outView = new Int32Array(this.memory.buffer, this.outPtr, this.maxDim);
  }

  matvecUp(
    matrixGroupOffset: number,
    rows: number,
    cols: number,
    actI16: Int16Array,
    outHidden: Int32Array
  ): void {
    this.actView.set(actI16.subarray(0, cols), 0);
    this.exports.e8_matvec_up_simd128(
      this.rootPtr,
      this.iBasePtr + matrixGroupOffset * 16,
      this.qBasePtr + matrixGroupOffset * 4,
      this.gBasePtr + matrixGroupOffset * 2,
      this.actPtr,
      this.outPtr,
      rows,
      cols >>> 6
    );
    outHidden.set(this.outView.subarray(0, rows), 0);
  }

  matvecDownAccum(
    matrixGroupOffset: number,
    rows: number,
    cols: number,
    hidI16: Int16Array,
    wQ15: number,
    outExpert: Int32Array
  ): void {
    this.actView.set(hidI16.subarray(0, cols), 0);
    this.outView.set(outExpert.subarray(0, rows), 0);
    this.exports.e8_matvec_down_accum_simd128(
      this.rootPtr,
      this.iBasePtr + matrixGroupOffset * 16,
      this.qBasePtr + matrixGroupOffset * 4,
      this.gBasePtr + matrixGroupOffset * 2,
      this.actPtr,
      this.outPtr,
      rows,
      cols >>> 6,
      wQ15 | 0
    );
    outExpert.set(this.outView.subarray(0, rows), 0);
  }
}

// ============================================================================
// 7. CANONICAL MANIFEST FORMATTER & BINARY WRITER (Gate V3 / V5)
// ============================================================================

export function formatCanonicalV10ManifestJson(m: UorlV10Manifest): string {
  // Keys strictly in §6 normative order, exact decimal formatting, no trailing whitespace
  const wcName =
    m.weight_code === UORL_V10_WEIGHT_CODE_TILE4_NAME
      ? UORL_V10_WEIGHT_CODE_TILE4_NAME
      : m.weight_code === UORL_V10_WEIGHT_CODE_HAM2_NAME
        ? UORL_V10_WEIGHT_CODE_HAM2_NAME
        : UORL_V10_WEIGHT_CODE_E8_NAME;
  const bpwStr =
    wcName === UORL_V10_WEIGHT_CODE_TILE4_NAME
      ? '1.125'
      : wcName === UORL_V10_WEIGHT_CODE_HAM2_NAME
        ? '2.0625'
        : '2.75';
  return (
    `{"format":"uorl","version":10,"trained":${m.trained ? 'true' : 'false'},` +
    `"steps":${Math.trunc(m.steps)},"val_nll":${m.val_nll.toFixed(4)},` +
    `"val_bpb":${m.val_bpb.toFixed(4)},"weight_code":"${wcName}",` +
    `"expert_bpw":${bpwStr},"other_tensors":"uorl-v8-hopf-lut",` +
    `"trainer":${JSON.stringify(m.trainer)},"trainer_commit":${JSON.stringify(m.trainer_commit)},` +
    `"run":${JSON.stringify(m.run)},"data":${JSON.stringify(m.data)},` +
    `"tokenizer_sha256":${JSON.stringify(m.tokenizer_sha256)},"created_utc":${JSON.stringify(m.created_utc)}}`
  );
}

/**
 * Packs a pre-built v8 body buffer (with routed experts omitted) + canonical E8 or Ham2 planes
 * + manifest + optional tokenizer into an exact normative `.uor-lut` v10 byte buffer.
 */
export function assembleUorlV10Bytes(params: {
  headerV8Bytes: Uint8Array; // 64-byte v8 header with version=10
  extFlags: number;
  valNllX10000: number;
  manifestJson: string;
  tokenizerJson: string | null;
  bodyBytes: Uint8Array;
  experts: UorlV10ExpertSection;
}): Uint8Array {
  if (params.headerV8Bytes.byteLength !== 64) {
    throw new Error('assembleUorlV10Bytes requires a 64-byte base header');
  }
  const weightCode = params.experts.weightCode ?? UORL_V10_WEIGHT_CODE_E8;
  const isHam2 = weightCode === UORL_V10_WEIGHT_CODE_HOPF2I_HAM2;
  const isTile4 = weightCode === UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4;
  if (weightCode !== UORL_V10_WEIGHT_CODE_E8 && !isHam2 && !isTile4) {
    throw new Error(`assembleUorlV10Bytes unsupported weight_code=${weightCode}`);
  }
  if (isTile4) {
    validateCanonicalTile4Planes(
      params.experts.planeI,
      params.experts.planeQ,
      params.experts.planeG,
      params.experts.totalGroups,
      DEFAULT_TILE4_CODEBOOK_K
    );
  } else if (isHam2) {
    validateCanonicalHam2Planes(
      params.experts.planeI,
      params.experts.planeQ,
      params.experts.planeG,
      params.experts.totalGroups
    );
  } else {
    validateCanonicalE8Planes(
      params.experts.planeI,
      params.experts.planeQ,
      params.experts.planeG,
      params.experts.totalGroups
    );
  }

  const enc = new TextEncoder();
  const manifestBuf = enc.encode(params.manifestJson);
  const tokBuf = params.tokenizerJson !== null ? enc.encode(params.tokenizerJson) : new Uint8Array(0);

  const bodyOffset = align4096(128 + manifestBuf.byteLength + tokBuf.byteLength);
  const expertOffset = align4096(bodyOffset + params.bodyBytes.byteLength);
  const planes = computeV10ExpertPlaneOffsets(expertOffset, params.experts.totalGroups, weightCode);
  const totalBytes = expertOffset + planes.expertBytes;

  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);

  out.set(params.headerV8Bytes, 0);
  dv.setUint32(4, UORL_V10_VERSION, true);

  // 64-byte v10 extension header at offset 64
  dv.setUint32(64, UORL_V10_EXT_HEADER_BYTES, true);
  dv.setUint32(68, weightCode, true);
  dv.setUint32(72, isHam2 || isTile4 ? UORL_V10_TILE4_GROUP_SIZE : UORL_V10_GROUP_SIZE, true);
  dv.setUint32(76, UORL_V10_GSCALE_SHIFT, true);
  dv.setUint32(80, params.extFlags >>> 0, true);
  dv.setUint32(84, params.valNllX10000 >>> 0, true);
  dv.setUint32(88, manifestBuf.byteLength >>> 0, true);
  dv.setUint32(92, tokBuf.byteLength >>> 0, true);
  dv.setBigUint64(96, BigInt(bodyOffset), true);
  dv.setBigUint64(104, BigInt(params.bodyBytes.byteLength), true);
  dv.setBigUint64(112, BigInt(expertOffset), true);
  dv.setBigUint64(120, BigInt(planes.expertBytes), true);

  out.set(manifestBuf, 128);
  if (tokBuf.byteLength > 0) {
    out.set(tokBuf, 128 + manifestBuf.byteLength);
  }
  out.set(params.bodyBytes, bodyOffset);

  // Three 4096-aligned E8 planes (zero-initialized padding between planes)
  out.set(params.experts.planeI, planes.iOffset);
  out.set(params.experts.planeQ, planes.qOffset);
  for (let g = 0; g < params.experts.totalGroups; g++) {
    dv.setUint16(planes.gOffset + g * 2, params.experts.planeG[g], true);
  }

  return out;
}

// ============================================================================
// 8. PILLAR 3 `--s3-primary` CONSTANTS, TRAILER, 2I TABLES & EXACT STEP
// ============================================================================

export const S3_PRIMARY_VERSION = 1;
export const S3_PRIMARY_WINDOW = 64;
export const S3_ROT_CHUNK = 64;
export const S3_PRIMARY_DEFAULT_COUPLING_K_Q15 = 1024;
export const S3_PRIMARY_MAX_COUPLING_K_Q15 = 32_768;
export const S3_PRIMARY_NUM_2I_CLASSES = 9;
export const S3_PRIMARY_HOPF_2I_COUNT = 120;
export const S3_PRIMARY_Q30_ONE = 1 << 30;
export const S3_PRIMARY_Q15_ONE = 1 << 15;
export const S3_PRIMARY_PHI_Q30 = 1_737_350_783n;

export const S3_PRIMARY_FNV1A_64_OFFSET = 0xcbf2_9ce4_8422_2325n;
export const S3_PRIMARY_FNV1A_64_PRIME = 0x0000_0100_0000_01b3n;
export const S3_PRIMARY_FNV1A_32_OFFSET = 0x811c_9dc5;
export const S3_PRIMARY_FNV1A_32_PRIME = 0x0100_0193;

export const S3_PRIMARY_QUATS_Q15_FNV1A64 = 0xf56d_ad2e_2e14_d04dn;
export const S3_PRIMARY_QUATS_Q15_FNV1A32 = 0x3926_a7ed;
export const S3_PRIMARY_REL_CLASS_LUT_FNV1A64 = 0x6fa4_1acc_1cf2_c8a5n;
export const S3_PRIMARY_REL_CLASS_LUT_FNV1A32 = 0xaa50_8945;

const S3_MASK_U64 = (1n << 64n) - 1n;

/** Standard 64-bit FNV-1a over raw bytes (matches `uor_r4_core::s3_harmonics::fnv1a_64_bytes`). */
export function fnv1a64Bytes(bytes: Uint8Array): bigint {
  let h = S3_PRIMARY_FNV1A_64_OFFSET;
  for (let i = 0; i < bytes.byteLength; i++) {
    h = ((h ^ BigInt(bytes[i])) * S3_PRIMARY_FNV1A_64_PRIME) & S3_MASK_U64;
  }
  return h;
}

/** Standard 32-bit FNV-1a over raw bytes (matches `uor_r4_core::s3_harmonics::fnv1a_32_bytes`). */
export function fnv1a32Bytes(bytes: Uint8Array): number {
  let h = S3_PRIMARY_FNV1A_32_OFFSET >>> 0;
  for (let i = 0; i < bytes.byteLength; i++) {
    h = Math.imul((h ^ bytes[i]) >>> 0, S3_PRIMARY_FNV1A_32_PRIME) >>> 0;
  }
  return h >>> 0;
}

export function quatsQ15Fnv1a64(quatsQ15: Int32Array): bigint {
  const buf = new Uint8Array(quatsQ15.length * 4);
  const dv = new DataView(buf.buffer);
  for (let i = 0; i < quatsQ15.length; i++) {
    dv.setInt32(i * 4, quatsQ15[i], true);
  }
  return fnv1a64Bytes(buf);
}

export function quatsQ15Fnv1a32(quatsQ15: Int32Array): number {
  const buf = new Uint8Array(quatsQ15.length * 4);
  const dv = new DataView(buf.buffer);
  for (let i = 0; i < quatsQ15.length; i++) {
    dv.setInt32(i * 4, quatsQ15[i], true);
  }
  return fnv1a32Bytes(buf);
}

export function relClassLutFnv1a64(relClassLut: Uint8Array): bigint {
  return fnv1a64Bytes(relClassLut);
}

export function relClassLutFnv1a32(relClassLut: Uint8Array): number {
  return fnv1a32Bytes(relClassLut);
}

export interface S3PrimaryTables {
  /** Row-major `[120][4]` Q15 unit quaternions (`480` i32 = `1,920` B LE). */
  readonly quatsQ15: Int32Array;
  /** Row-major `[120][120]` relative conjugacy class LUT (`14,400` u8). */
  readonly relClassLut: Uint8Array;
  /** `[120]` class index `0..8` for each element of `2I`. */
  readonly classOf: Uint8Array;
}

const EVEN_PERMS_4_2I: readonly (readonly [number, number, number, number])[] = [
  [0, 1, 2, 3],
  [0, 2, 3, 1],
  [0, 3, 1, 2],
  [1, 0, 3, 2],
  [1, 2, 0, 3],
  [1, 3, 2, 0],
  [2, 0, 1, 3],
  [2, 1, 3, 0],
  [2, 3, 0, 1],
  [3, 0, 2, 1],
  [3, 1, 0, 2],
  [3, 2, 1, 0],
];

const CLASS_2RE_ZPHI_SPEC_2I: readonly (readonly [number, number])[] = [
  [2, 0],  // 0: Re = 1        (cos 0°),   size 1
  [0, 1],  // 1: Re = φ/2      (cos 36°),  size 12
  [1, 0],  // 2: Re = 1/2      (cos 60°),  size 20
  [-1, 1], // 3: Re = 1/(2φ)   (cos 72°),  size 12
  [0, 0],  // 4: Re = 0        (cos 90°),  size 30
  [1, -1], // 5: Re = -1/(2φ)  (cos 108°), size 12
  [-1, 0], // 6: Re = -1/2     (cos 120°), size 20
  [0, -1], // 7: Re = -φ/2     (cos 144°), size 12
  [-2, 0], // 8: Re = -1       (cos 180°), size 1
];

const CLASS_SIZES_2I_SPEC = [1, 12, 20, 12, 30, 12, 20, 12, 1];

function zphiToQ15Half(a: number, b: number): number {
  // Exact mirror of ZPhi::new(a, b).to_q15() >> 1
  const q30 = (BigInt(a) << 30n) + BigInt(b) * S3_PRIMARY_PHI_Q30;
  const twoQQ15 = (q30 + (1n << 14n)) >> 15n;
  return Number(twoQQ15 >> 1n);
}

function qmulI32(
  u: readonly [number, number, number, number],
  v: readonly [number, number, number, number]
): [number, number, number, number] {
  return [
    u[0] * v[0] - u[1] * v[1] - u[2] * v[2] - u[3] * v[3],
    u[0] * v[1] + u[1] * v[0] + u[2] * v[3] - u[3] * v[2],
    u[0] * v[2] - u[1] * v[3] + u[2] * v[0] + u[3] * v[1],
    u[0] * v[3] + u[1] * v[2] - u[2] * v[1] + u[3] * v[0],
  ];
}

function zphiQuatMul2x(
  a1: readonly [number, number, number, number],
  b1: readonly [number, number, number, number],
  a2: readonly [number, number, number, number],
  b2: readonly [number, number, number, number]
): [[number, number, number, number], [number, number, number, number]] {
  const a1a2 = qmulI32(a1, a2);
  const b1b2 = qmulI32(b1, b2);
  const a1b2 = qmulI32(a1, b2);
  const b1a2 = qmulI32(b1, a2);
  const aOut: [number, number, number, number] = [0, 0, 0, 0];
  const bOut: [number, number, number, number] = [0, 0, 0, 0];
  for (let k = 0; k < 4; k++) {
    const numA = a1a2[k] + b1b2[k];
    const numB = a1b2[k] + b1a2[k] + b1b2[k];
    if ((numA & 1) !== 0 || (numB & 1) !== 0) {
      throw new Error('2I Z[phi] multiplication parity error');
    }
    aOut[k] = numA >> 1;
    bOut[k] = numB >> 1;
  }
  return [aOut, bOut];
}

/**
 * Pure-integer builder for the canonical `2I` `quats_q15[120][4]` and `rel_class_lut[120][120]`
 * tables (zero floats), matching `uor_r4_core::s3_harmonics::S3PrimaryTables::build()` bit-for-bit.
 */
export function buildS3PrimaryTables(): S3PrimaryTables {
  const N = S3_PRIMARY_HOPF_2I_COUNT;
  const zPhiA: [number, number, number, number][] = [];
  const zPhiB: [number, number, number, number][] = [];
  const keyToIdx = new Map<string, number>();

  const push = (
    a: [number, number, number, number],
    b: [number, number, number, number]
  ): void => {
    const key = `${a[0]},${a[1]},${a[2]},${a[3]}|${b[0]},${b[1]},${b[2]},${b[3]}`;
    if (keyToIdx.has(key)) return;
    keyToIdx.set(key, zPhiA.length);
    zPhiA.push(a);
    zPhiB.push(b);
  };

  // 8 axis quaternions
  for (let axis = 0; axis < 4; axis++) {
    for (const s of [1, -1]) {
      const a: [number, number, number, number] = [0, 0, 0, 0];
      a[axis] = s * 2;
      push(a, [0, 0, 0, 0]);
    }
  }
  // 16 half-integer quaternions
  for (let mask = 0; mask < 16; mask++) {
    push(
      [
        (mask & 1) !== 0 ? -1 : 1,
        (mask & 2) !== 0 ? -1 : 1,
        (mask & 4) !== 0 ? -1 : 1,
        (mask & 8) !== 0 ? -1 : 1,
      ],
      [0, 0, 0, 0]
    );
  }
  // 96 golden quaternions
  for (const perm of EVEN_PERMS_4_2I) {
    for (let sm = 0; sm < 8; sm++) {
      const s0 = (sm & 1) !== 0 ? -1 : 1;
      const s1 = (sm & 2) !== 0 ? -1 : 1;
      const s2 = (sm & 4) !== 0 ? -1 : 1;
      const baseA = [0, s1, -s2, 0];
      const baseB = [s0, 0, s2, 0];
      const a: [number, number, number, number] = [0, 0, 0, 0];
      const b: [number, number, number, number] = [0, 0, 0, 0];
      for (let k = 0; k < 4; k++) {
        a[perm[k]] = baseA[k];
        b[perm[k]] = baseB[k];
      }
      push(a, b);
    }
  }
  if (zPhiA.length !== N) {
    throw new Error(`Expected ${N} 2I elements, built ${zPhiA.length}`);
  }

  // Exact quats_q15[120][4]
  const quatsQ15 = new Int32Array(N * 4);
  for (let i = 0; i < N; i++) {
    for (let c = 0; c < 4; c++) {
      quatsQ15[i * 4 + c] = zphiToQ15Half(zPhiA[i][c], zPhiB[i][c]);
    }
  }

  // Exact class_of[120]
  const classOf = new Uint8Array(N);
  const classSizes = new Array<number>(S3_PRIMARY_NUM_2I_CLASSES).fill(0);
  for (let i = 0; i < N; i++) {
    const a0 = zPhiA[i][0];
    const b0 = zPhiB[i][0];
    let cls = -1;
    for (let c = 0; c < CLASS_2RE_ZPHI_SPEC_2I.length; c++) {
      if (CLASS_2RE_ZPHI_SPEC_2I[c][0] === a0 && CLASS_2RE_ZPHI_SPEC_2I[c][1] === b0) {
        cls = c;
        break;
      }
    }
    if (cls < 0) {
      throw new Error(`2I element ${i} (${a0}, ${b0}) not in canonical conjugacy class`);
    }
    classOf[i] = cls;
    classSizes[cls] += 1;
  }
  for (let c = 0; c < S3_PRIMARY_NUM_2I_CLASSES; c++) {
    if (classSizes[c] !== CLASS_SIZES_2I_SPEC[c]) {
      throw new Error(`2I class ${c} size mismatch: ${classSizes[c]} != ${CLASS_SIZES_2I_SPEC[c]}`);
    }
  }

  // Inverse table & exact group multiplication -> rel_class_lut[q][k] = class(q^-1 * k)
  const invTable = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    const ca: [number, number, number, number] = [
      zPhiA[i][0], -zPhiA[i][1], -zPhiA[i][2], -zPhiA[i][3],
    ];
    const cb: [number, number, number, number] = [
      zPhiB[i][0], -zPhiB[i][1], -zPhiB[i][2], -zPhiB[i][3],
    ];
    const key = `${ca[0]},${ca[1]},${ca[2]},${ca[3]}|${cb[0]},${cb[1]},${cb[2]},${cb[3]}`;
    const inv = keyToIdx.get(key);
    if (inv === undefined) {
      throw new Error(`2I inverse missing for element ${i}`);
    }
    invTable[i] = inv;
  }

  const relClassLut = new Uint8Array(N * N);
  for (let q = 0; q < N; q++) {
    const qInv = invTable[q];
    const rowBase = q * N;
    for (let k = 0; k < N; k++) {
      const [ao, bo] = zphiQuatMul2x(zPhiA[qInv], zPhiB[qInv], zPhiA[k], zPhiB[k]);
      const key = `${ao[0]},${ao[1]},${ao[2]},${ao[3]}|${bo[0]},${bo[1]},${bo[2]},${bo[3]}`;
      const rel = keyToIdx.get(key);
      if (rel === undefined) {
        throw new Error(`2I product missing for (${qInv}, ${k})`);
      }
      relClassLut[rowBase + k] = classOf[rel];
    }
  }

  return { quatsQ15, relClassLut, classOf };
}

let cachedS3PrimaryTables: S3PrimaryTables | null = null;

/** Returns cached canonical `2I` `quats_q15` + `rel_class_lut` tables (verified against locked FNV-1a checksums). */
export function getS3PrimaryTables(): S3PrimaryTables {
  if (!cachedS3PrimaryTables) {
    const built = buildS3PrimaryTables();
    const q64 = quatsQ15Fnv1a64(built.quatsQ15);
    const l64 = relClassLutFnv1a64(built.relClassLut);
    if (q64 !== S3_PRIMARY_QUATS_Q15_FNV1A64 || l64 !== S3_PRIMARY_REL_CLASS_LUT_FNV1A64) {
      throw new Error(
        `S3Primary 2I table checksum mismatch: quats=0x${q64.toString(16)}, lut=0x${l64.toString(16)}`
      );
    }
    cachedS3PrimaryTables = built;
  }
  return cachedS3PrimaryTables;
}

export function s3PrimaryTrailerBytes(numBlocks: number, numHeads: number): number {
  return 16 + numBlocks * 2 * numHeads * 59;
}

export function validateS3PrimaryConfig(
  cfg: UorlS3PrimaryConfig,
  numBlocks: number,
  numHeads: number
): void {
  if (cfg.version !== S3_PRIMARY_VERSION) {
    throw new Error(
      `UORL v10 s3_primary unsupported version ${cfg.version} (expected ${S3_PRIMARY_VERSION})`
    );
  }
  if (cfg.window !== S3_PRIMARY_WINDOW) {
    throw new Error(
      `UORL v10 s3_primary unsupported window ${cfg.window} (expected ${S3_PRIMARY_WINDOW})`
    );
  }
  if (cfg.lMax !== 1 && cfg.lMax !== 2 && cfg.lMax !== 4 && cfg.lMax !== 8) {
    throw new Error(
      `UORL v10 s3_primary invalid l_max ${cfg.lMax} (expected one of 1, 2, 4, 8)`
    );
  }
  if (
    !Number.isInteger(cfg.couplingKQ15) ||
    cfg.couplingKQ15 < 0 ||
    cfg.couplingKQ15 > S3_PRIMARY_MAX_COUPLING_K_Q15
  ) {
    throw new Error(
      `UORL v10 s3_primary coupling_k_q15 ${cfg.couplingKQ15} out of [0, ${S3_PRIMARY_MAX_COUPLING_K_Q15}]`
    );
  }
  if (numHeads < 1) {
    throw new Error('UORL v10 s3_primary requires num_heads >= 1');
  }
  if (cfg.blocks.length !== numBlocks) {
    throw new Error(
      `UORL v10 s3_primary blocks len ${cfg.blocks.length} != num_blocks ${numBlocks}`
    );
  }
  const wantW = numHeads * 3 * 16;
  const wantC = numHeads * S3_PRIMARY_NUM_2I_CLASSES;
  for (let b = 0; b < numBlocks; b++) {
    const blk = cfg.blocks[b];
    if (blk.wRotorQ15.length !== wantW) {
      throw new Error(
        `UORL v10 s3_primary block ${b}: w_rotor_q15 len ${blk.wRotorQ15.length} != ${wantW}`
      );
    }
    if (blk.omegaHeadQ15.length !== numHeads) {
      throw new Error(
        `UORL v10 s3_primary block ${b}: omega_head_q15 len ${blk.omegaHeadQ15.length} != ${numHeads}`
      );
    }
    if (blk.classTableQ10.length !== wantC) {
      throw new Error(
        `UORL v10 s3_primary block ${b}: class_table_q10 len ${blk.classTableQ10.length} != ${wantC}`
      );
    }
    for (let i = 0; i < wantC; i++) {
      if (blk.classTableQ10[i] === -32768) {
        throw new Error(
          `UORL v10 s3_primary block ${b}: class_table_q10[${i}] = -32768 out of [-32767, 32767]`
        );
      }
    }
    if (blk.gateS3Q10.length !== numHeads) {
      throw new Error(
        `UORL v10 s3_primary block ${b}: gate_s3_q10 len ${blk.gateS3Q10.length} != ${numHeads}`
      );
    }
    for (let h = 0; h < numHeads; h++) {
      const g = blk.gateS3Q10[h];
      if (g < -1024 || g > 1024) {
        throw new Error(
          `UORL v10 s3_primary block ${b}: gate_s3_q10[${h}] = ${g} out of [-1024, 1024]`
        );
      }
    }
  }
}

export function parseS3PrimaryTrailer(
  dv: DataView,
  offset: number,
  byteLength: number,
  numBlocks: number,
  numHeads: number
): UorlS3PrimaryConfig {
  const expected = s3PrimaryTrailerBytes(numBlocks, numHeads);
  if (byteLength !== expected || offset + expected > dv.byteLength) {
    throw new Error(
      `UORL v10 s3_primary trailer truncated/size mismatch: got ${byteLength}, expected ${expected}`
    );
  }
  const version = dv.getUint32(offset + 0, true);
  const window = dv.getUint32(offset + 4, true);
  const lMax = dv.getUint32(offset + 8, true);
  const couplingKQ15 = dv.getUint32(offset + 12, true);
  let pos = offset + 16;
  const readI16 = (count: number): Int16Array => {
    const out = new Int16Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = dv.getInt16(pos + i * 2, true);
    }
    pos += count * 2;
    return out;
  };
  const blocks: UorlS3PrimaryBlockConfig[] = [];
  for (let b = 0; b < numBlocks; b++) {
    const wRotorQ15 = readI16(numHeads * 3 * 16);
    const omegaHeadQ15 = readI16(numHeads);
    const classTableQ10 = readI16(numHeads * S3_PRIMARY_NUM_2I_CLASSES);
    const gateS3Q10 = readI16(numHeads);
    blocks.push({ wRotorQ15, omegaHeadQ15, classTableQ10, gateS3Q10 });
  }
  const cfg: UorlS3PrimaryConfig = { version, window, lMax, couplingKQ15, blocks };
  validateS3PrimaryConfig(cfg, numBlocks, numHeads);
  return cfg;
}

export function writeS3PrimaryTrailer(
  dv: DataView,
  offset: number,
  cfg: UorlS3PrimaryConfig,
  numBlocks: number,
  numHeads: number
): number {
  validateS3PrimaryConfig(cfg, numBlocks, numHeads);
  dv.setUint32(offset + 0, cfg.version >>> 0, true);
  dv.setUint32(offset + 4, cfg.window >>> 0, true);
  dv.setUint32(offset + 8, cfg.lMax >>> 0, true);
  dv.setUint32(offset + 12, cfg.couplingKQ15 >>> 0, true);
  let pos = offset + 16;
  const writeI16 = (arr: Int16Array): void => {
    for (let i = 0; i < arr.length; i++) {
      dv.setInt16(pos + i * 2, arr[i], true);
    }
    pos += arr.length * 2;
  };
  for (let b = 0; b < numBlocks; b++) {
    const blk = cfg.blocks[b];
    writeI16(blk.wRotorQ15);
    writeI16(blk.omegaHeadQ15);
    writeI16(blk.classTableQ10);
    writeI16(blk.gateS3Q10);
  }
  return pos - offset;
}

/** Persistent `O(1)` streaming state for one `--s3-primary` geometric block (`W=64` ring buffer). */
export interface S3PrimaryBlockState {
  readonly numHeads: number;
  readonly dHead: number;
  tokPos: number;
  chunkPrefix: Int32Array; // [numHeads * 4] Q30
  qLocal: Int32Array;      // [numHeads * 4] Q30
  histKIdx: Uint8Array;    // [64 * numHeads]
  histKGain: Int32Array;   // [64 * numHeads]
  histVQ8: Int16Array;     // [64 * numHeads * dHead]
}

export function createS3PrimaryBlockState(numHeads: number, dHead: number): S3PrimaryBlockState {
  const chunkPrefix = new Int32Array(numHeads * 4);
  const qLocal = new Int32Array(numHeads * 4);
  for (let h = 0; h < numHeads; h++) {
    chunkPrefix[h * 4] = S3_PRIMARY_Q30_ONE;
    qLocal[h * 4] = S3_PRIMARY_Q30_ONE;
  }
  return {
    numHeads,
    dHead,
    tokPos: 0,
    chunkPrefix,
    qLocal,
    histKIdx: new Uint8Array(S3_PRIMARY_WINDOW * numHeads),
    histKGain: new Int32Array(S3_PRIMARY_WINDOW * numHeads),
    histVQ8: new Int16Array(S3_PRIMARY_WINDOW * numHeads * dHead),
  };
}

export function resetS3PrimaryBlockState(st: S3PrimaryBlockState): void {
  st.tokPos = 0;
  st.chunkPrefix.fill(0);
  st.qLocal.fill(0);
  for (let h = 0; h < st.numHeads; h++) {
    st.chunkPrefix[h * 4] = S3_PRIMARY_Q30_ONE;
    st.qLocal[h * 4] = S3_PRIMARY_Q30_ONE;
  }
  st.histKIdx.fill(0);
  st.histKGain.fill(0);
  st.histVQ8.fill(0);
}

function s3IsqrtBig(n: bigint): bigint {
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

function s3ClampBig(v: bigint, lo: bigint, hi: bigint): bigint {
  return v < lo ? lo : v > hi ? hi : v;
}

function s3ClampI32(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function s3CayleyQ30(v0: number, v1: number, v2: number): [number, number, number, number] {
  const b1 = BigInt(v0);
  const b2 = BigInt(v1);
  const b3 = BigInt(v2);
  const oneSq = 1n << 30n;
  const vSq = b1 * b1 + b2 * b2 + b3 * b3;
  const denom = oneSq + vSq;
  const q30 = 1n << 30n;
  const q15 = 1n << 15n;
  return [
    Number(((oneSq - vSq) * q30) / denom),
    Number((2n * b1 * q15 * q30) / denom),
    Number((2n * b2 * q15 * q30) / denom),
    Number((2n * b3 * q15 * q30) / denom),
  ];
}

function s3IsqrtNormQ30(
  p0: bigint,
  p1: bigint,
  p2: bigint,
  p3: bigint
): [number, number, number, number] {
  const normSq = p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3;
  if (normSq === 0n) {
    return [S3_PRIMARY_Q30_ONE, 0, 0, 0];
  }
  const u64Max = (1n << 64n) - 1n;
  let shiftPairs = 0n;
  if (normSq > u64Max) {
    let bitLen = 0n;
    let tmp = normSq;
    while (tmp > 0n) {
      tmp >>= 1n;
      bitLen += 1n;
    }
    const extra = bitLen > 63n ? bitLen - 63n : 0n;
    shiftPairs = (extra + 1n) / 2n;
  }
  const reduced = normSq >> (2n * shiftPairs);
  const n = s3IsqrtBig(reduced) << shiftPairs;
  if (n === 0n) {
    return [S3_PRIMARY_Q30_ONE, 0, 0, 0];
  }
  const q30 = 1n << 30n;
  const negQ30 = -q30;
  return [
    Number(s3ClampBig((p0 * q30) / n, negQ30, q30)),
    Number(s3ClampBig((p1 * q30) / n, negQ30, q30)),
    Number(s3ClampBig((p2 * q30) / n, negQ30, q30)),
    Number(s3ClampBig((p3 * q30) / n, negQ30, q30)),
  ];
}

function s3QmulQ30(
  a0: number, a1: number, a2: number, a3: number,
  b0: number, b1: number, b2: number, b3: number
): [bigint, bigint, bigint, bigint] {
  const A0 = BigInt(a0), A1 = BigInt(a1), A2 = BigInt(a2), A3 = BigInt(a3);
  const B0 = BigInt(b0), B1 = BigInt(b1), B2 = BigInt(b2), B3 = BigInt(b3);
  return [
    (A0 * B0 - A1 * B1 - A2 * B2 - A3 * B3) >> 30n,
    (A0 * B1 + A1 * B0 + A2 * B3 - A3 * B2) >> 30n,
    (A0 * B2 - A1 * B3 + A2 * B0 + A3 * B1) >> 30n,
    (A0 * B3 + A1 * B2 - A2 * B1 + A3 * B0) >> 30n,
  ];
}

function s3QmulRotToQ8(
  r0: number, r1: number, r2: number, r3: number,
  raw: Int32Array,
  rawOff: number
): [number, number, number, number] {
  const R0 = BigInt(r0), R1 = BigInt(r1), R2 = BigInt(r2), R3 = BigInt(r3);
  const X0 = BigInt(raw[rawOff + 0]);
  const X1 = BigInt(raw[rawOff + 1]);
  const X2 = BigInt(raw[rawOff + 2]);
  const X3 = BigInt(raw[rawOff + 3]);
  return [
    Number(s3ClampBig((R0 * X0 - R1 * X1 - R2 * X2 - R3 * X3) >> 28n, -32767n, 32767n)),
    Number(s3ClampBig((R0 * X1 + R1 * X0 + R2 * X3 - R3 * X2) >> 28n, -32767n, 32767n)),
    Number(s3ClampBig((R0 * X2 - R1 * X3 + R2 * X0 + R3 * X1) >> 28n, -32767n, 32767n)),
    Number(s3ClampBig((R0 * X3 + R1 * X2 - R2 * X1 + R3 * X0) >> 28n, -32767n, 32767n)),
  ];
}

function s3Quantize2IArgmax(
  quatsQ15: Int32Array,
  v0: number, v1: number, v2: number, v3: number
): number {
  const V0 = BigInt(v0), V1 = BigInt(v1), V2 = BigInt(v2), V3 = BigInt(v3);
  let bestIdx = 0;
  let bestDot = -(1n << 63n);
  for (let i = 0; i < S3_PRIMARY_HOPF_2I_COUNT; i++) {
    const off = i * 4;
    const dot =
      V0 * BigInt(quatsQ15[off + 0]) +
      V1 * BigInt(quatsQ15[off + 1]) +
      V2 * BigInt(quatsQ15[off + 2]) +
      V3 * BigInt(quatsQ15[off + 3]);
    if (dot > bestDot) {
      bestDot = dot;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Pure-integer `--s3-primary` forward step (zero floats, zero sqrt, zero trig).
 * Bit-identical mirror of `uor_r4_core::s3_harmonics::s3_primary_step_exact`.
 */
export function s3PrimaryStepExact(
  cfg: UorlS3PrimaryConfig,
  blockIdx: number,
  tables: S3PrimaryTables,
  blkState: S3PrimaryBlockState,
  savedNormed: Int32Array,
  qProj: Int32Array,
  vProj: Int32Array,
  carriers: Int32Array,
  wigner?: { readonly relIdxLut: Uint8Array; readonly groupTablesQ10: Int16Array }
): void {
  const nh = blkState.numHeads;
  const dHead = blkState.dHead;
  const bpar = cfg.blocks[blockIdx];
  const pos = blkState.tokPos & (S3_ROT_CHUNK - 1);
  const winLen = Math.min(blkState.tokPos, S3_PRIMARY_WINDOW);
  const qRotor = new Int32Array(nh * 4);

  // Steps 1 & 2: omega projection + chunked Q30 SU(2) + S^1 Kuramoto rotor
  for (let h = 0; h < nh; h++) {
    const hq = h * 4;
    if (pos === 0) {
      blkState.qLocal[hq + 0] = S3_PRIMARY_Q30_ONE;
      blkState.qLocal[hq + 1] = 0;
      blkState.qLocal[hq + 2] = 0;
      blkState.qLocal[hq + 3] = 0;
    }
    const xBase = h * dHead;
    const om0 = (() => {
      let acc = 0n;
      const wOff = (h * 3 + 0) * 16;
      for (let i = 0; i < 16; i++) acc += BigInt(savedNormed[xBase + i]) * BigInt(bpar.wRotorQ15[wOff + i]);
      return Number(s3ClampBig(acc >> 8n, -8192n, 8192n));
    })();
    const om1 = (() => {
      let acc = 0n;
      const wOff = (h * 3 + 1) * 16;
      for (let i = 0; i < 16; i++) acc += BigInt(savedNormed[xBase + i]) * BigInt(bpar.wRotorQ15[wOff + i]);
      return Number(s3ClampBig(acc >> 8n, -8192n, 8192n));
    })();
    const om2 = (() => {
      let acc = 0n;
      const wOff = (h * 3 + 2) * 16;
      for (let i = 0; i < 16; i++) acc += BigInt(savedNormed[xBase + i]) * BigInt(bpar.wRotorQ15[wOff + i]);
      return Number(s3ClampBig(acc >> 8n, -8192n, 8192n));
    })();

    const v0 = s3ClampI32(om0 + bpar.omegaHeadQ15[h], -32768, 32768);
    const v1 = s3ClampI32(om1, -32768, 32768);
    const v2 = s3ClampI32(om2, -32768, 32768);
    const dq = s3CayleyQ30(v0, v1, v2);
    const pl = s3QmulQ30(
      blkState.qLocal[hq + 0], blkState.qLocal[hq + 1], blkState.qLocal[hq + 2], blkState.qLocal[hq + 3],
      dq[0], dq[1], dq[2], dq[3]
    );
    const ql = s3IsqrtNormQ30(pl[0], pl[1], pl[2], pl[3]);
    blkState.qLocal[hq + 0] = ql[0];
    blkState.qLocal[hq + 1] = ql[1];
    blkState.qLocal[hq + 2] = ql[2];
    blkState.qLocal[hq + 3] = ql[3];

    const pr = s3QmulQ30(
      blkState.chunkPrefix[hq + 0], blkState.chunkPrefix[hq + 1], blkState.chunkPrefix[hq + 2], blkState.chunkPrefix[hq + 3],
      ql[0], ql[1], ql[2], ql[3]
    );
    const qr = s3IsqrtNormQ30(pr[0], pr[1], pr[2], pr[3]);
    qRotor[hq + 0] = qr[0];
    qRotor[hq + 1] = qr[1];
    qRotor[hq + 2] = qr[2];
    qRotor[hq + 3] = qr[3];
  }

  // Chunk boundary Kuramoto cross-head coupling
  if (pos === S3_ROT_CHUNK - 1) {
    if (cfg.couplingKQ15 === 0) {
      blkState.chunkPrefix.set(qRotor);
    } else {
      const fx = new Array<bigint>(nh);
      const fy = new Array<bigint>(nh);
      const q30 = 1n << 30n;
      for (let h = 0; h < nh; h++) {
        const a = BigInt(qRotor[h * 4 + 0]);
        const b = BigInt(qRotor[h * 4 + 1]);
        const rSq = a * a + b * b;
        if (rSq > 0n) {
          const r = s3IsqrtBig(rSq);
          fx[h] = s3ClampBig((a << 30n) / r, -q30, q30);
          fy[h] = s3ClampBig((b << 30n) / r, -q30, q30);
        } else {
          fx[h] = q30;
          fy[h] = 0n;
        }
      }
      const kQ15 = BigInt(cfg.couplingKQ15);
      const nhBig = BigInt(nh);
      for (let h = 0; h < nh; h++) {
        let sinSumQ30 = 0n;
        for (let p = 0; p < nh; p++) {
          sinSumQ30 += (fx[h] * fy[p] - fy[h] * fx[p]) >> 30n;
        }
        const meanQ15 = (sinSumQ30 / nhBig) >> 15n;
        const coupH = Number((meanQ15 * kQ15) >> 15n);
        const dqk = s3CayleyQ30(s3ClampI32(coupH, -32768, 32768), 0, 0);
        const hq = h * 4;
        const pk = s3QmulQ30(
          qRotor[hq + 0], qRotor[hq + 1], qRotor[hq + 2], qRotor[hq + 3],
          dqk[0], dqk[1], dqk[2], dqk[3]
        );
        const cp = s3IsqrtNormQ30(pk[0], pk[1], pk[2], pk[3]);
        blkState.chunkPrefix[hq + 0] = cp[0];
        blkState.chunkPrefix[hq + 1] = cp[1];
        blkState.chunkPrefix[hq + 2] = cp[2];
        blkState.chunkPrefix[hq + 3] = cp[3];
      }
    }
  }

  // Steps 3 & 4: integer 2I quantize + W=64 cubic rational S^3 9-class attention + ring push
  const aU64 = new BigInt64Array(S3_PRIMARY_WINDOW);
  const wQ14 = new Int32Array(S3_PRIMARY_WINDOW);

  for (let h = 0; h < nh; h++) {
    const hq = h * 4;
    const qr = s3QmulRotToQ8(
      qRotor[hq + 0], qRotor[hq + 1], qRotor[hq + 2], qRotor[hq + 3],
      qProj, 8 + h * 4
    );
    const kr = s3QmulRotToQ8(
      qRotor[hq + 0], qRotor[hq + 1], qRotor[hq + 2], qRotor[hq + 3],
      qProj, 8 + 4 * nh + h * 4
    );

    const qrSq =
      BigInt(qr[0]) * BigInt(qr[0]) +
      BigInt(qr[1]) * BigInt(qr[1]) +
      BigInt(qr[2]) * BigInt(qr[2]) +
      BigInt(qr[3]) * BigInt(qr[3]);
    const krSq =
      BigInt(kr[0]) * BigInt(kr[0]) +
      BigInt(kr[1]) * BigInt(kr[1]) +
      BigInt(kr[2]) * BigInt(kr[2]) +
      BigInt(kr[3]) * BigInt(kr[3]);

    const rqQ8 = Number(s3ClampBig(s3IsqrtBig(qrSq), 0n, 1024n));
    const rkQ8 = Number(s3ClampBig(s3IsqrtBig(krSq), 0n, 1024n));

    const iq = s3Quantize2IArgmax(tables.quatsQ15, qr[0], qr[1], qr[2], qr[3]);
    const ik = s3Quantize2IArgmax(tables.quatsQ15, kr[0], kr[1], kr[2], kr[3]);

    if (winLen > 0) {
      const cBase = h * S3_PRIMARY_NUM_2I_CLASSES;
      const iqRow = iq * S3_PRIMARY_HOPF_2I_COUNT;
      let denomU64 = 0n;
      const rqBig = BigInt(rqQ8);
      for (let dt = 1; dt <= winLen; dt++) {
        const pastSlot = (blkState.tokPos - dt) & (S3_PRIMARY_WINDOW - 1);
        const pastOff = pastSlot * nh + h;
        const kIdx = blkState.histKIdx[pastOff];
        const kGain = BigInt(blkState.histKGain[pastOff]);
        let cQ10: bigint;
        if (wigner) {
          const g = wigner.relIdxLut[iqRow + kIdx];
          cQ10 = BigInt(wigner.groupTablesQ10[h * S3_PRIMARY_HOPF_2I_COUNT + g]);
        } else {
          const cls = tables.relClassLut[iqRow + kIdx];
          cQ10 = BigInt(bpar.classTableQ10[cBase + cls]);
        }
        const sQ8 = Number((rqBig * kGain * cQ10) >> 18n);
        const pQ8 = BigInt(s3ClampI32(sQ8, 0, 1024));
        const a = pQ8 * pQ8 * pQ8;
        aU64[dt - 1] = a;
        denomU64 += a;
      }
      denomU64 += 1n << 22n;
      for (let dtIdx = 0; dtIdx < winLen; dtIdx++) {
        wQ14[dtIdx] = Number((aU64[dtIdx] << 14n) / denomU64);
      }

      const gateQ10 = BigInt(bpar.gateS3Q10[h]);
      const carOff = h * dHead;
      for (let c = 0; c < dHead; c++) {
        let vacc = 0n;
        for (let dt = 1; dt <= winLen; dt++) {
          const pastSlot = (blkState.tokPos - dt) & (S3_PRIMARY_WINDOW - 1);
          const vQ8 = BigInt(blkState.histVQ8[(pastSlot * nh + h) * dHead + c]);
          vacc += BigInt(wQ14[dt - 1]) * vQ8;
        }
        const delta = Number(s3ClampBig((vacc * gateQ10) >> 24n, -512n, 512n));
        carriers[carOff + c] = s3ClampI32(carriers[carOff + c] + delta, -32767, 32767);
      }
    }

    const ringOff = pos * nh + h;
    blkState.histKIdx[ringOff] = ik;
    blkState.histKGain[ringOff] = rkQ8;
    const vDstOff = ringOff * dHead;
    const vSrcOff = h * dHead;
    for (let c = 0; c < dHead; c++) {
      blkState.histVQ8[vDstOff + c] = s3ClampI32(vProj[vSrcOff + c], -2048, 2048);
    }
  }

  blkState.tokPos += 1;
}

// ============================================================================
// 9. STAGE 2B `HOPF2I_HAM2` (2.0625 bpw, `weight_code = 3`) TABLES, VALIDATOR & SCALAR
// ============================================================================

export interface Hopf2IZPhiTables {
  /** `[120][4]` row-major `i8` (`480` bytes). */
  readonly zPhiA: Int8Array;
  /** `[120][4]` row-major `i8` (`480` bytes). */
  readonly zPhiB: Int8Array;
  /** `[120]` `u8` C4 fiber index `0..3` (`120` bytes). */
  readonly fiberIdx: Uint8Array;
  /** Padded `[241][4]` row-major `i8` where rows `120..240` are all `0` (sentinel `240` branchless). */
  readonly zPhiAPadded241: Int8Array;
  /** Padded `[241][4]` row-major `i8` where rows `120..240` are all `0` (sentinel `240` branchless). */
  readonly zPhiBPadded241: Int8Array;
}

function rightMulC4I8(
  v: readonly [number, number, number, number],
  phase: number
): [number, number, number, number] {
  const [w, x, y, z] = v;
  switch (phase) {
    case 0: return [w, x, y, z];
    case 1: return [-x, w, z, -y];
    case 2: return [-w, -x, -y, -z];
    default: return [x, -w, -z, y];
  }
}

/**
 * Pure-integer builder for `Hopf2ICodebook` `z_phi_a[120][4]`, `z_phi_b[120][4]`, and
 * `fiber_idx[120]` matching `uor_r4_core::weight_codes::Hopf2ICodebook::build()` bit-for-bit.
 */
export function buildHopf2IZPhiTables(): Hopf2IZPhiTables {
  const N = S3_PRIMARY_HOPF_2I_COUNT;
  const rowsA: [number, number, number, number][] = [];
  const rowsB: [number, number, number, number][] = [];
  const keyToIdx = new Map<string, number>();

  const push = (
    a: [number, number, number, number],
    b: [number, number, number, number]
  ): void => {
    const key = `${a[0]},${a[1]},${a[2]},${a[3]}|${b[0]},${b[1]},${b[2]},${b[3]}`;
    if (keyToIdx.has(key)) return;
    keyToIdx.set(key, rowsA.length);
    rowsA.push(a);
    rowsB.push(b);
  };

  // 8 axis quaternions
  for (let axis = 0; axis < 4; axis++) {
    for (const s of [1, -1]) {
      const a: [number, number, number, number] = [0, 0, 0, 0];
      a[axis] = s * 2;
      push(a, [0, 0, 0, 0]);
    }
  }
  // 16 half-integer quaternions
  for (let mask = 0; mask < 16; mask++) {
    push(
      [
        (mask & 1) !== 0 ? -1 : 1,
        (mask & 2) !== 0 ? -1 : 1,
        (mask & 4) !== 0 ? -1 : 1,
        (mask & 8) !== 0 ? -1 : 1,
      ],
      [0, 0, 0, 0]
    );
  }
  // 96 golden quaternions
  for (const perm of EVEN_PERMS_4_2I) {
    for (let sm = 0; sm < 8; sm++) {
      const s0 = (sm & 1) !== 0 ? -1 : 1;
      const s1 = (sm & 2) !== 0 ? -1 : 1;
      const s2 = (sm & 4) !== 0 ? -1 : 1;
      const baseA = [0, s1, -s2, 0];
      const baseB = [s0, 0, s2, 0];
      const a: [number, number, number, number] = [0, 0, 0, 0];
      const b: [number, number, number, number] = [0, 0, 0, 0];
      for (let k = 0; k < 4; k++) {
        a[perm[k]] = baseA[k];
        b[perm[k]] = baseB[k];
      }
      push(a, b);
    }
  }
  if (rowsA.length !== N) {
    throw new Error(`Expected ${N} 2I elements, built ${rowsA.length}`);
  }

  const zPhiA = new Int8Array(N * 4);
  const zPhiB = new Int8Array(N * 4);
  const zPhiAPadded241 = new Int8Array(241 * 4);
  const zPhiBPadded241 = new Int8Array(241 * 4);
  for (let i = 0; i < N; i++) {
    for (let c = 0; c < 4; c++) {
      zPhiA[i * 4 + c] = rowsA[i][c];
      zPhiB[i * 4 + c] = rowsB[i][c];
      zPhiAPadded241[i * 4 + c] = rowsA[i][c];
      zPhiBPadded241[i * 4 + c] = rowsB[i][c];
    }
  }

  // Exact 30 x 4 C4 right-coset factorization
  const visited = new Uint8Array(N);
  const fiberIdx = new Uint8Array(N);
  let nextBase = 0;
  for (let i = 0; i < N; i++) {
    if (visited[i]) continue;
    nextBase += 1;
    for (let ph = 0; ph < 4; ph++) {
      const ar = rightMulC4I8(rowsA[i], ph);
      const br = rightMulC4I8(rowsB[i], ph);
      const key = `${ar[0]},${ar[1]},${ar[2]},${ar[3]}|${br[0]},${br[1]},${br[2]},${br[3]}`;
      const target = keyToIdx.get(key);
      if (target === undefined) {
        throw new Error(`2I C4 right coset missing for element ${i} phase ${ph}`);
      }
      visited[target] = 1;
      fiberIdx[target] = ph;
    }
  }
  if (nextBase !== 30) {
    throw new Error(`Expected 30 2I C4 cosets, got ${nextBase}`);
  }

  return { zPhiA, zPhiB, fiberIdx, zPhiAPadded241, zPhiBPadded241 };
}

/** Canonical `1,080`-byte serialization matching `uor_r4_core::hopf2i::hopf2i_zphi_tables_bytes`. */
export function hopf2iZPhiTablesBytes(t: Hopf2IZPhiTables): Uint8Array {
  const buf = new Uint8Array(1080);
  buf.set(new Uint8Array(t.zPhiA.buffer, t.zPhiA.byteOffset, 480), 0);
  buf.set(new Uint8Array(t.zPhiB.buffer, t.zPhiB.byteOffset, 480), 480);
  buf.set(t.fiberIdx, 960);
  return buf;
}

export function hopf2iZPhiTablesFnv1a64(t: Hopf2IZPhiTables): bigint {
  return fnv1a64Bytes(hopf2iZPhiTablesBytes(t));
}

export function hopf2iZPhiTablesFnv1a32(t: Hopf2IZPhiTables): number {
  return fnv1a32Bytes(hopf2iZPhiTablesBytes(t));
}

let cachedHopf2IZPhiTables: Hopf2IZPhiTables | null = null;

/** Returns cached `Hopf2ICodebook` `ℤ[φ]` tables verified against locked FNV-1a checksums. */
export function getHopf2IZPhiTables(): Hopf2IZPhiTables {
  if (!cachedHopf2IZPhiTables) {
    const built = buildHopf2IZPhiTables();
    const h64 = hopf2iZPhiTablesFnv1a64(built);
    const h32 = hopf2iZPhiTablesFnv1a32(built);
    if (h64 !== HOPF2I_ZPHI_TABLES_FNV1A64 || h32 !== HOPF2I_ZPHI_TABLES_FNV1A32) {
      throw new Error(
        `Hopf2I Z[phi] table checksum mismatch: fnv64=0x${h64.toString(16)}, fnv32=0x${h32.toString(16)}`
      );
    }
    cachedHopf2IZPhiTables = built;
  }
  return cachedHopf2IZPhiTables;
}

/**
 * Validates canonical Stage 2B `HOPF2I_HAM2` (`2.0625 bpw`, `4×64` group = `256` weights) planes:
 *  - Every index byte `< 120` or `== 240`.
 *  - Every `q[b]` has `(q[b] >>> 4) <= 7` (bit 7 == `0`).
 *  - `g <= 32767`.
 *  - Plane 0 zero iff `q0 == 0 || idx0_1 == 240` -> `q0 == 0 && idx0_1 == 240 && idx0_2 == 240`.
 *  - Plane 1 zero iff `q1 == 0 || idx1_1 == 240` -> `q1 == 0 && idx1_1 == 240`.
 *  - `g == 0` iff all 16 blocks have both Plane 0 and Plane 1 zero.
 */
export function validateCanonicalHam2Planes(
  planeI: Uint8Array,
  planeQ: Uint8Array,
  planeG: Uint16Array,
  totalGroups: number
): void {
  if (planeI.byteLength !== totalGroups * 48) {
    throw new Error(
      `UORL v10 Ham2 Plane I size mismatch: got ${planeI.byteLength}, expected ${totalGroups * 48}`
    );
  }
  if (planeQ.byteLength !== totalGroups * 16) {
    throw new Error(
      `UORL v10 Ham2 Plane Q size mismatch: got ${planeQ.byteLength}, expected ${totalGroups * 16}`
    );
  }
  if (planeG.length !== totalGroups) {
    throw new Error(
      `UORL v10 Ham2 Plane G length mismatch: got ${planeG.length}, expected ${totalGroups}`
    );
  }

  for (let g = 0; g < totalGroups; g++) {
    const iBase = g * 48;
    for (let pos = 0; pos < 48; pos++) {
      const v = planeI[iBase + pos];
      if (v >= S3_PRIMARY_HOPF_2I_COUNT && v !== HOPF2I_HAM_ZERO_SENTINEL) {
        throw new Error(
          `UORL v10 Ham2 canonical violation at group ${g} block ${pos & 15}: out-of-range index ${v}`
        );
      }
    }
    const qBase = g * 16;
    for (let b = 0; b < HOPF2I_HAM_GROUP_BLOCKS; b++) {
      const qv = planeQ[qBase + b];
      if ((qv >>> 4) > 7) {
        throw new Error(
          `UORL v10 Ham2 canonical violation at group ${g} block ${b}: q byte 0x${qv.toString(16)} has q1 > 7`
        );
      }
    }
    const G = planeG[g];
    if (G > E8_MAX_GROUP_SCALE) {
      throw new Error(
        `UORL v10 Ham2 canonical violation at group ${g}: G=${G} exceeds ${E8_MAX_GROUP_SCALE}`
      );
    }

    let allZero = true;
    for (let b = 0; b < HOPF2I_HAM_GROUP_BLOCKS; b++) {
      const qv = planeQ[qBase + b];
      const q0 = qv & 0x0f;
      const q1 = (qv >>> 4) & 0x07;
      const i01 = planeI[iBase + b];
      const i02 = planeI[iBase + 16 + b];
      const i11 = planeI[iBase + 32 + b];

      if (q0 === 0 || i01 === HOPF2I_HAM_ZERO_SENTINEL) {
        if (q0 !== 0 || i01 !== HOPF2I_HAM_ZERO_SENTINEL || i02 !== HOPF2I_HAM_ZERO_SENTINEL) {
          throw new Error(
            `UORL v10 Ham2 canonical violation at group ${g} block ${b}: non-canonical Plane 0 zero block (q0=${q0}, i0_1=${i01}, i0_2=${i02})`
          );
        }
      } else {
        allZero = false;
      }

      if (q1 === 0 || i11 === HOPF2I_HAM_ZERO_SENTINEL) {
        if (q1 !== 0 || i11 !== HOPF2I_HAM_ZERO_SENTINEL) {
          throw new Error(
            `UORL v10 Ham2 canonical violation at group ${g} block ${b}: non-canonical Plane 1 zero block (q1=${q1}, i1_1=${i11})`
          );
        }
      } else {
        allZero = false;
      }
    }

    if (G === 0 && !allZero) {
      throw new Error(`UORL v10 Ham2 canonical violation at group ${g}: G=0 with non-zero block`);
    }
    if (G > 0 && allZero) {
      throw new Error(`UORL v10 Ham2 canonical violation at group ${g}: G=${G} on an all-zero group`);
    }
  }
}

function ham2AccumGroupZPhi(
  tbl: Hopf2IZPhiTables,
  planeI: Uint8Array,
  planeQ: Uint8Array,
  groupIdx: number,
  G: bigint,
  actI16: Int16Array,
  c0: number,
  acc4: [bigint, bigint, bigint, bigint]
): void {
  const za = tbl.zPhiAPadded241;
  const zb = tbl.zPhiBPadded241;
  const iBase = groupIdx * 48;
  const qBase = groupIdx * 16;

  let sa0 = 0, sa1 = 0, sa2 = 0, sa3 = 0;
  let sb0 = 0, sb1 = 0, sb2 = 0, sb3 = 0;

  for (let b = 0; b < HOPF2I_HAM_GROUP_BLOCKS; b++) {
    const xBase = c0 + (b << 2);
    const x0 = actI16[xBase + 0];
    const x1 = actI16[xBase + 1];
    const x2 = actI16[xBase + 2];
    const x3 = actI16[xBase + 3];
    const qb = planeQ[qBase + b];
    const q0 = qb & 0x0f;
    const q1 = (qb >>> 4) & 0x07;

    if (q0 !== 0) {
      const i01 = planeI[iBase + b];
      if (i01 < S3_PRIMARY_HOPF_2I_COUNT) {
        const i02 = planeI[iBase + 16 + b];
        const o1 = i01 << 2;
        const o2 = i02 << 2;
        const a10 = za[o1], a11 = za[o1 + 1], a12 = za[o1 + 2], a13 = za[o1 + 3];
        const b10 = zb[o1], b11 = zb[o1 + 1], b12 = zb[o1 + 2], b13 = zb[o1 + 3];
        const a20 = za[o2], a21 = za[o2 + 1], a22 = za[o2 + 2], a23 = za[o2 + 3];
        const b20 = zb[o2], b21 = zb[o2 + 1], b22 = zb[o2 + 2], b23 = zb[o2 + 3];

        // Row 0: [x0, -x1, -x2, -x3]
        let p0 = x0, p1 = -x1, p2 = -x2, p3 = -x3;
        sa0 += ((a10 * p0 + a11 * p1 + a12 * p2 + a13 * p3) * 2 + (a20 * p0 + a21 * p1 + a22 * p2 + a23 * p3)) * q0;
        sb0 += ((b10 * p0 + b11 * p1 + b12 * p2 + b13 * p3) * 2 + (b20 * p0 + b21 * p1 + b22 * p2 + b23 * p3)) * q0;
        // Row 1: [x1, x0, x3, -x2]
        p0 = x1; p1 = x0; p2 = x3; p3 = -x2;
        sa1 += ((a10 * p0 + a11 * p1 + a12 * p2 + a13 * p3) * 2 + (a20 * p0 + a21 * p1 + a22 * p2 + a23 * p3)) * q0;
        sb1 += ((b10 * p0 + b11 * p1 + b12 * p2 + b13 * p3) * 2 + (b20 * p0 + b21 * p1 + b22 * p2 + b23 * p3)) * q0;
        // Row 2: [x2, -x3, x0, x1]
        p0 = x2; p1 = -x3; p2 = x0; p3 = x1;
        sa2 += ((a10 * p0 + a11 * p1 + a12 * p2 + a13 * p3) * 2 + (a20 * p0 + a21 * p1 + a22 * p2 + a23 * p3)) * q0;
        sb2 += ((b10 * p0 + b11 * p1 + b12 * p2 + b13 * p3) * 2 + (b20 * p0 + b21 * p1 + b22 * p2 + b23 * p3)) * q0;
        // Row 3: [x3, x2, -x1, x0]
        p0 = x3; p1 = x2; p2 = -x1; p3 = x0;
        sa3 += ((a10 * p0 + a11 * p1 + a12 * p2 + a13 * p3) * 2 + (a20 * p0 + a21 * p1 + a22 * p2 + a23 * p3)) * q0;
        sb3 += ((b10 * p0 + b11 * p1 + b12 * p2 + b13 * p3) * 2 + (b20 * p0 + b21 * p1 + b22 * p2 + b23 * p3)) * q0;
      }
    }

    if (q1 !== 0) {
      const i11 = planeI[iBase + 32 + b];
      if (i11 < S3_PRIMARY_HOPF_2I_COUNT) {
        const o1 = i11 << 2;
        const a10 = za[o1], a11 = za[o1 + 1], a12 = za[o1 + 2], a13 = za[o1 + 3];
        const b10 = zb[o1], b11 = zb[o1 + 1], b12 = zb[o1 + 2], b13 = zb[o1 + 3];
        // D_1 = [+1, +1, -1, -1]
        const dx0 = x0, dx1 = x1, dx2 = -x2, dx3 = -x3;
        const q1x2 = q1 << 1;

        let p0 = dx0, p1 = -dx1, p2 = -dx2, p3 = -dx3;
        sa0 += (a10 * p0 + a11 * p1 + a12 * p2 + a13 * p3) * q1x2;
        sb0 += (b10 * p0 + b11 * p1 + b12 * p2 + b13 * p3) * q1x2;

        p0 = dx1; p1 = dx0; p2 = dx3; p3 = -dx2;
        sa1 += (a10 * p0 + a11 * p1 + a12 * p2 + a13 * p3) * q1x2;
        sb1 += (b10 * p0 + b11 * p1 + b12 * p2 + b13 * p3) * q1x2;

        p0 = dx2; p1 = -dx3; p2 = dx0; p3 = dx1;
        sa2 += (a10 * p0 + a11 * p1 + a12 * p2 + a13 * p3) * q1x2;
        sb2 += (b10 * p0 + b11 * p1 + b12 * p2 + b13 * p3) * q1x2;

        p0 = dx3; p1 = dx2; p2 = -dx1; p3 = dx0;
        sa3 += (a10 * p0 + a11 * p1 + a12 * p2 + a13 * p3) * q1x2;
        sb3 += (b10 * p0 + b11 * p1 + b12 * p2 + b13 * p3) * q1x2;
      }
    }
  }

  acc4[0] += (((BigInt(sa0) << 15n) + BigInt(sb0) * HOPF2I_ZPHI_PHI_Q15) * G) >> 15n;
  acc4[1] += (((BigInt(sa1) << 15n) + BigInt(sb1) * HOPF2I_ZPHI_PHI_Q15) * G) >> 15n;
  acc4[2] += (((BigInt(sa2) << 15n) + BigInt(sb2) * HOPF2I_ZPHI_PHI_Q15) * G) >> 15n;
  acc4[3] += (((BigInt(sa3) << 15n) + BigInt(sb3) * HOPF2I_ZPHI_PHI_Q15) * G) >> 15n;
}

/**
 * Exact pure-integer `ℤ[φ]` scalar reference for Stage 2B `HOPF2I_HAM2` routed expert `up`:
 * `hidden[r] = tot[r] > 0 ? min(tot[r] >> 16, 4096) : 0`.
 */
export function ham2MatvecUpScalarI64(
  experts: UorlV10ExpertSection,
  matrixGroupOffset: number,
  rows: number,
  cols: number,
  actI16: Int16Array,
  outHidden: Int32Array
): void {
  const tbl = getHopf2IZPhiTables();
  const { planeI, planeQ, planeG } = experts;
  const gRows = rows >>> 2;
  const gCols = cols >>> 6;

  for (let rg = 0; rg < gRows; rg++) {
    const acc4: [bigint, bigint, bigint, bigint] = [0n, 0n, 0n, 0n];
    const rowGrpBase = matrixGroupOffset + rg * gCols;
    for (let kc = 0; kc < gCols; kc++) {
      const grp = rowGrpBase + kc;
      const gVal = planeG[grp];
      if (gVal === 0) continue;
      ham2AccumGroupZPhi(tbl, planeI, planeQ, grp, BigInt(gVal), actI16, kc << 6, acc4);
    }
    const r0 = rg << 2;
    for (let r = 0; r < 4; r++) {
      const v = acc4[r];
      if (v > 0n) {
        const shifted = v >> 16n;
        outHidden[r0 + r] = shifted > 4096n ? 4096 : Number(shifted);
      } else {
        outHidden[r0 + r] = 0;
      }
    }
  }
}

/**
 * Exact pure-integer `ℤ[φ]` scalar reference for Stage 2B `HOPF2I_HAM2` routed expert `down`:
 * `out[r] += ((tot[r] >> 18) * wQ15) >> 15`.
 */
export function ham2MatvecDownAccumScalarI64(
  experts: UorlV10ExpertSection,
  matrixGroupOffset: number,
  rows: number,
  cols: number,
  hidI16: Int16Array,
  wQ15: number,
  outExpert: Int32Array
): void {
  const tbl = getHopf2IZPhiTables();
  const { planeI, planeQ, planeG } = experts;
  const gRows = rows >>> 2;
  const gCols = cols >>> 6;
  const wBig = BigInt(wQ15);

  for (let rg = 0; rg < gRows; rg++) {
    const acc4: [bigint, bigint, bigint, bigint] = [0n, 0n, 0n, 0n];
    const rowGrpBase = matrixGroupOffset + rg * gCols;
    for (let kc = 0; kc < gCols; kc++) {
      const grp = rowGrpBase + kc;
      const gVal = planeG[grp];
      if (gVal === 0) continue;
      ham2AccumGroupZPhi(tbl, planeI, planeQ, grp, BigInt(gVal), hidI16, kc << 6, acc4);
    }
    const r0 = rg << 2;
    for (let r = 0; r < 4; r++) {
      const scaled = acc4[r] >> 18n;
      outExpert[r0 + r] += Number((scaled * wBig) >> 15n);
    }
  }
}

// ============================================================================
// 10. STAGE 3C `UOR-ADDR TILE4 B_4` (1.125 bpw, `weight_code = 4`) & `MoE 2I x 2I`
// ============================================================================

export const TILE4_SIDE = 4;
export const TILE4_ELEMS = TILE4_SIDE * TILE4_SIDE; // 16
export const B4_PERM_COUNT = 24;
export const B4_SIGN_COUNT = 16;
export const TILE4_GROUP_SLOTS = 16; // 4x64 = 256 weights per g_u16
export const TILE4_Q_MAX = 7;
export const TILE4_Q_DENOM = 8;
export const DEFAULT_TILE4_CODEBOOK_K = 32;
export const B4_TABLES_FNV1A64 = 0x2328_c735_4f4e_4285n;
export const B4_TABLES_FNV1A32 = 0x93c9_ad25;

export const MOE_2I_SIZE = 120;
export const MOE_2I2I_TOP_K1 = 4;
export const MOE_2I2I_TOP_K2 = 4;
export const MOE_2I2I_ACTIVE_K = 6;
export const MOE_INV_SQRT2_Q15 = 23_170;
export const MOE_QUATS_Q15_FNV1A32 = 0x3926_a7ed;

/** Exact lexicographic table of all 24 `S_4` column permutations (`tilebank.rs:1124`). */
export const B4_PERM: readonly (readonly [number, number, number, number])[] = [
  [0, 1, 2, 3],
  [0, 1, 3, 2],
  [0, 2, 1, 3],
  [0, 2, 3, 1],
  [0, 3, 1, 2],
  [0, 3, 2, 1],
  [1, 0, 2, 3],
  [1, 0, 3, 2],
  [1, 2, 0, 3],
  [1, 2, 3, 0],
  [1, 3, 0, 2],
  [1, 3, 2, 0],
  [2, 0, 1, 3],
  [2, 0, 3, 1],
  [2, 1, 0, 3],
  [2, 1, 3, 0],
  [2, 3, 0, 1],
  [2, 3, 1, 0],
  [3, 0, 1, 2],
  [3, 0, 2, 1],
  [3, 1, 0, 2],
  [3, 1, 2, 0],
  [3, 2, 0, 1],
  [3, 2, 1, 0],
];

export const B4_PERM_FLAT_U8 = new Uint8Array(
  B4_PERM.flatMap((p) => [p[0], p[1], p[2], p[3]])
);

export const B4_INV_PERM: readonly (readonly [number, number, number, number])[] = B4_PERM.map(
  (p) => {
    const inv: [number, number, number, number] = [0, 0, 0, 0];
    for (let c = 0; c < 4; c++) inv[p[c]] = c;
    return inv;
  }
);

/** Canonical 192-byte serialization: `B4_PERM[24][4]` followed by `B4_INV_PERM[24][4]`. */
export function b4TablesBytes(): Uint8Array {
  const out = new Uint8Array(192);
  for (let p = 0; p < B4_PERM_COUNT; p++) {
    for (let c = 0; c < 4; c++) {
      out[p * 4 + c] = B4_PERM[p][c];
      out[96 + p * 4 + c] = B4_INV_PERM[p][c];
    }
  }
  return out;
}

export function b4TablesFnv1a64(): bigint {
  return fnv1a64Bytes(b4TablesBytes());
}

export function b4TablesFnv1a32(): number {
  return fnv1a32Bytes(b4TablesBytes());
}

export function verifyB4Tables(): void {
  const h64 = b4TablesFnv1a64();
  const h32 = b4TablesFnv1a32();
  if (h64 !== B4_TABLES_FNV1A64 || h32 !== B4_TABLES_FNV1A32) {
    throw new Error(
      `B4 table checksum mismatch: fnv64=0x${h64.toString(16)} (want 0x${B4_TABLES_FNV1A64.toString(16)}), fnv32=0x${h32.toString(16)} (want 0x${B4_TABLES_FNV1A32.toString(16)})`
    );
  }
}

export function packSlot4x4(
  tileId: number,
  permId: number,
  signMask: number,
  qTile: number
): number {
  return (
    (tileId & 0x1f) |
    ((permId & 0x1f) << 5) |
    ((signMask & 0x0f) << 10) |
    ((qTile & 0x07) << 14)
  ) >>> 0;
}

export function unpackSlot4x4(packed: number): [number, number, number, number] {
  return [
    packed & 0x1f,
    (packed >>> 5) & 0x1f,
    (packed >>> 10) & 0x0f,
    (packed >>> 14) & 0x07,
  ];
}

export interface UorlTile4CodebooksConfig {
  version: number;
  kTiles: number;
  /** Per-block `[kTiles * 16]` signed `i8` tiles (`-128` forbidden). */
  upCbI8: Int8Array[];
  /** Per-block `[kTiles * 16]` signed `i8` tiles (`-128` forbidden). */
  downCbI8: Int8Array[];
}

export function tile4CodebooksTrailerBytes(numBlocks: number, kTiles: number): number {
  return 12 + numBlocks * 2 * kTiles * TILE4_ELEMS;
}

export function validateTile4Codebooks(
  cfg: UorlTile4CodebooksConfig,
  numBlocks: number
): void {
  if (cfg.version !== 1) {
    throw new Error(`UORL v10 tile4_codebooks unsupported version=${cfg.version}`);
  }
  if (cfg.kTiles < 1 || cfg.kTiles > DEFAULT_TILE4_CODEBOOK_K) {
    throw new Error(`UORL v10 tile4_codebooks k_tiles=${cfg.kTiles} must be in 1..=${DEFAULT_TILE4_CODEBOOK_K}`);
  }
  if (cfg.upCbI8.length !== numBlocks || cfg.downCbI8.length !== numBlocks) {
    throw new Error(
      `UORL v10 tile4_codebooks block count (${cfg.upCbI8.length}/${cfg.downCbI8.length}) != ${numBlocks}`
    );
  }
  const wantLen = cfg.kTiles * TILE4_ELEMS;
  for (let b = 0; b < numBlocks; b++) {
    const up = cfg.upCbI8[b];
    const dn = cfg.downCbI8[b];
    if (up.length !== wantLen || dn.length !== wantLen) {
      throw new Error(`UORL v10 tile4_codebooks block ${b}: tile byte count != ${wantLen}`);
    }
    for (let i = 0; i < wantLen; i++) {
      if (up[i] === -128 || dn[i] === -128) {
        throw new Error(`UORL v10 tile4_codebooks block ${b}: -128 forbidden in i8 codebook`);
      }
    }
  }
}

export function parseTile4CodebooksTrailer(
  bytes: Uint8Array,
  dv: DataView,
  offset: number,
  maxEnd: number,
  numBlocks: number
): { config: UorlTile4CodebooksConfig; byteLength: number } {
  if (offset + 12 > maxEnd) {
    throw new Error(`UORL v10 tile4_codebooks trailer truncated at header (offset ${offset})`);
  }
  const version = dv.getUint32(offset + 0, true);
  const kTiles = dv.getUint32(offset + 4, true);
  const b4Fnv = dv.getUint32(offset + 8, true);
  if (version !== 1) {
    throw new Error(`UORL v10 tile4_codebooks unsupported version=${version}`);
  }
  if (kTiles < 1 || kTiles > DEFAULT_TILE4_CODEBOOK_K) {
    throw new Error(`UORL v10 tile4_codebooks k_tiles=${kTiles} must be in 1..=${DEFAULT_TILE4_CODEBOOK_K}`);
  }
  if (b4Fnv !== B4_TABLES_FNV1A32) {
    throw new Error(
      `UORL v10 tile4_codebooks b4_fnv1a32 mismatch: got 0x${b4Fnv.toString(16)}, want 0x${B4_TABLES_FNV1A32.toString(16)}`
    );
  }
  const byteLength = tile4CodebooksTrailerBytes(numBlocks, kTiles);
  if (offset + byteLength > maxEnd) {
    throw new Error(`UORL v10 tile4_codebooks trailer truncated (need ${byteLength} bytes)`);
  }
  const tileBytes = kTiles * TILE4_ELEMS;
  const upCbI8: Int8Array[] = [];
  const downCbI8: Int8Array[] = [];
  let cur = offset + 12;
  for (let b = 0; b < numBlocks; b++) {
    const up = new Int8Array(bytes.slice(cur, cur + tileBytes).buffer);
    cur += tileBytes;
    const dn = new Int8Array(bytes.slice(cur, cur + tileBytes).buffer);
    cur += tileBytes;
    upCbI8.push(up);
    downCbI8.push(dn);
  }
  const config: UorlTile4CodebooksConfig = { version, kTiles, upCbI8, downCbI8 };
  validateTile4Codebooks(config, numBlocks);
  return { config, byteLength };
}

export function writeTile4CodebooksTrailer(
  out: Uint8Array,
  dv: DataView,
  offset: number,
  cfg: UorlTile4CodebooksConfig,
  numBlocks: number
): number {
  validateTile4Codebooks(cfg, numBlocks);
  dv.setUint32(offset + 0, cfg.version >>> 0, true);
  dv.setUint32(offset + 4, cfg.kTiles >>> 0, true);
  dv.setUint32(offset + 8, B4_TABLES_FNV1A32 >>> 0, true);
  let cur = offset + 12;
  const tileBytes = cfg.kTiles * TILE4_ELEMS;
  for (let b = 0; b < numBlocks; b++) {
    out.set(new Uint8Array(cfg.upCbI8[b].buffer, cfg.upCbI8[b].byteOffset, tileBytes), cur);
    cur += tileBytes;
    out.set(new Uint8Array(cfg.downCbI8[b].buffer, cfg.downCbI8[b].byteOffset, tileBytes), cur);
    cur += tileBytes;
  }
  return cur - offset;
}

/**
 * Validates canonical Stage 3C `UOR-ADDR Tile4 B_4` (`1.125 bpw`, `4x64` = `256` weights) planes:
 *  - `planeI`: `32 * totalGroups` bytes (`16 x u16 LE` low bits per group)
 *  - `planeQ`: `2 * totalGroups` bytes (`u16 LE` high-bit mask for `q_tile >> 2`)
 *  - `planeG`: `totalGroups` `u16` values (`<= 32767`)
 *  - Every slot: `tid < kTiles`, `permId < 24`, `qTile == 0` iff `lo == 0`
 *  - `g == 0` iff all 16 slots have `qTile == 0`.
 */
export function validateCanonicalTile4Planes(
  planeI: Uint8Array,
  planeQ: Uint8Array,
  planeG: Uint16Array,
  totalGroups: number,
  kTiles: number
): void {
  if (kTiles < 1 || kTiles > DEFAULT_TILE4_CODEBOOK_K) {
    throw new Error(`UORL v10 Tile4 invalid k_tiles=${kTiles}`);
  }
  if (planeI.byteLength !== totalGroups * 32) {
    throw new Error(
      `UORL v10 Tile4 Plane I size mismatch: got ${planeI.byteLength}, expected ${totalGroups * 32}`
    );
  }
  if (planeQ.byteLength !== totalGroups * 2) {
    throw new Error(
      `UORL v10 Tile4 Plane Q size mismatch: got ${planeQ.byteLength}, expected ${totalGroups * 2}`
    );
  }
  if (planeG.length !== totalGroups) {
    throw new Error(
      `UORL v10 Tile4 Plane G length mismatch: got ${planeG.length}, expected ${totalGroups}`
    );
  }

  for (let g = 0; g < totalGroups; g++) {
    const gVal = planeG[g];
    if (gVal > E8_MAX_GROUP_SCALE) {
      throw new Error(
        `UORL v10 Tile4 canonical violation at group ${g}: g=${gVal} exceeds ${E8_MAX_GROUP_SCALE}`
      );
    }
    const qBase = g * 2;
    const qMask = planeQ[qBase] | (planeQ[qBase + 1] << 8);
    const iBase = g * 32;
    let allZero = true;
    for (let s = 0; s < TILE4_GROUP_SLOTS; s++) {
      const io = iBase + s * 2;
      const lo = planeI[io] | (planeI[io + 1] << 8);
      const qHi = (qMask >>> s) & 1;
      const [tid, permId, signMask, qTile] = unpackSlot4x4(lo | (qHi << 16));
      if (tid >= kTiles || permId >= B4_PERM_COUNT) {
        throw new Error(
          `UORL v10 Tile4 canonical violation at group ${g} slot ${s}: out-of-range tid=${tid} (k=${kTiles}) or perm_id=${permId}`
        );
      }
      if (qTile === 0) {
        if (tid !== 0 || permId !== 0 || signMask !== 0) {
          throw new Error(
            `UORL v10 Tile4 canonical violation at group ${g} slot ${s}: non-canonical zero slot (lo=0x${lo.toString(16)})`
          );
        }
      } else {
        allZero = false;
      }
    }
    if (gVal === 0 && !allZero) {
      throw new Error(`UORL v10 Tile4 canonical violation at group ${g}: g=0 with non-zero slot`);
    }
    if (gVal > 0 && allZero) {
      throw new Error(`UORL v10 Tile4 canonical violation at group ${g}: g=${gVal} on all-zero group`);
    }
  }
}

export interface UorlMoE2I2IBlockConfig {
  roDim: number;
  /** `[120 * (roDim / 2)]` `i16`. */
  wR1Q12: Int16Array;
  /** `[120 * (roDim / 2)]` `i16`. */
  wR2Q12: Int16Array;
  /** `[120]` `i32`. */
  b1Q12: Int32Array;
  /** `[120]` `i32`. */
  b2Q12: Int32Array;
}

export interface UorlMoE2I2IConfig {
  version: number;
  roDim: number;
  microInter: number;
  cBaseQ15: number;
  cDeltaQ15: number;
  blocks: UorlMoE2I2IBlockConfig[];
}

export function moe2i2iTrailerBytes(numBlocks: number, roDim: number): number {
  return 24 + numBlocks * (240 * roDim + 960);
}

export function validateMoE2I2IConfig(
  cfg: UorlMoE2I2IConfig,
  numBlocks: number,
  expertInter: number,
  numExperts: number
): void {
  if (cfg.version !== 1) {
    throw new Error(`UORL v10 moe_2i2i unsupported version=${cfg.version}`);
  }
  if (cfg.roDim === 0 || cfg.roDim % 2 !== 0) {
    throw new Error(`UORL v10 moe_2i2i bad ro_dim=${cfg.roDim}`);
  }
  if (cfg.microInter !== expertInter || cfg.microInter === 0 || cfg.microInter % 4 !== 0) {
    throw new Error(`UORL v10 moe_2i2i micro_inter=${cfg.microInter} != expert_inter=${expertInter}`);
  }
  if (cfg.cBaseQ15 < 0 || cfg.cBaseQ15 > 32_768 || cfg.cDeltaQ15 < 0 || cfg.cDeltaQ15 > 32_768) {
    throw new Error(
      `UORL v10 moe_2i2i c_base_q15=${cfg.cBaseQ15} / c_delta_q15=${cfg.cDeltaQ15} out of 0..32768`
    );
  }
  if (numExperts !== 2 * MOE_2I_SIZE) {
    throw new Error(`UORL v10 moe_2i2i requires num_experts=240, got ${numExperts}`);
  }
  if (cfg.blocks.length !== numBlocks) {
    throw new Error(`UORL v10 moe_2i2i blocks=${cfg.blocks.length} != num_blocks=${numBlocks}`);
  }
  const half = cfg.roDim >>> 1;
  const wLen = MOE_2I_SIZE * half;
  for (let b = 0; b < numBlocks; b++) {
    const blk = cfg.blocks[b];
    if (blk.roDim !== cfg.roDim || blk.wR1Q12.length !== wLen || blk.wR2Q12.length !== wLen) {
      throw new Error(`UORL v10 moe_2i2i block ${b}: w_r1/w_r2 length mismatch`);
    }
    if (blk.b1Q12.length !== MOE_2I_SIZE || blk.b2Q12.length !== MOE_2I_SIZE) {
      throw new Error(`UORL v10 moe_2i2i block ${b}: b1/b2 length mismatch`);
    }
  }
}

export function parseMoE2I2ITrailer(
  dv: DataView,
  offset: number,
  maxEnd: number,
  numBlocks: number,
  expertInter: number,
  numExperts: number
): { config: UorlMoE2I2IConfig; byteLength: number } {
  if (offset + 24 > maxEnd) {
    throw new Error(`UORL v10 moe_2i2i trailer truncated at header (offset ${offset})`);
  }
  const version = dv.getUint32(offset + 0, true);
  const roDim = dv.getUint32(offset + 4, true);
  const microInter = dv.getUint32(offset + 8, true);
  const cBaseQ15 = dv.getUint32(offset + 12, true);
  const cDeltaQ15 = dv.getUint32(offset + 16, true);
  const quatsFnv = dv.getUint32(offset + 20, true);
  if (version !== 1) {
    throw new Error(`UORL v10 moe_2i2i unsupported version=${version}`);
  }
  if (roDim === 0 || roDim % 2 !== 0) {
    throw new Error(`UORL v10 moe_2i2i bad ro_dim=${roDim}`);
  }
  if (microInter !== expertInter || microInter % 4 !== 0) {
    throw new Error(`UORL v10 moe_2i2i micro_inter=${microInter} != expert_inter=${expertInter}`);
  }
  if (cBaseQ15 > 32_768 || cDeltaQ15 > 32_768) {
    throw new Error(`UORL v10 moe_2i2i c_q15 out of range (${cBaseQ15}, ${cDeltaQ15})`);
  }
  if (quatsFnv !== MOE_QUATS_Q15_FNV1A32) {
    throw new Error(
      `UORL v10 moe_2i2i quats_fnv1a32 mismatch: got 0x${quatsFnv.toString(16)}, want 0x${MOE_QUATS_Q15_FNV1A32.toString(16)}`
    );
  }
  if (numExperts !== 2 * MOE_2I_SIZE) {
    throw new Error(`UORL v10 moe_2i2i requires num_experts=240, got ${numExperts}`);
  }
  const byteLength = moe2i2iTrailerBytes(numBlocks, roDim);
  if (offset + byteLength > maxEnd) {
    throw new Error(`UORL v10 moe_2i2i trailer truncated (need ${byteLength} bytes)`);
  }
  const half = roDim >>> 1;
  const wLen = MOE_2I_SIZE * half;
  const blocks: UorlMoE2I2IBlockConfig[] = [];
  let cur = offset + 24;
  for (let b = 0; b < numBlocks; b++) {
    const wR1Q12 = new Int16Array(wLen);
    for (let i = 0; i < wLen; i++) { wR1Q12[i] = dv.getInt16(cur, true); cur += 2; }
    const wR2Q12 = new Int16Array(wLen);
    for (let i = 0; i < wLen; i++) { wR2Q12[i] = dv.getInt16(cur, true); cur += 2; }
    const b1Q12 = new Int32Array(MOE_2I_SIZE);
    for (let i = 0; i < MOE_2I_SIZE; i++) { b1Q12[i] = dv.getInt32(cur, true); cur += 4; }
    const b2Q12 = new Int32Array(MOE_2I_SIZE);
    for (let i = 0; i < MOE_2I_SIZE; i++) { b2Q12[i] = dv.getInt32(cur, true); cur += 4; }
    blocks.push({ roDim, wR1Q12, wR2Q12, b1Q12, b2Q12 });
  }
  const config: UorlMoE2I2IConfig = { version, roDim, microInter, cBaseQ15, cDeltaQ15, blocks };
  validateMoE2I2IConfig(config, numBlocks, expertInter, numExperts);
  return { config, byteLength };
}

export function writeMoE2I2ITrailer(
  dv: DataView,
  offset: number,
  cfg: UorlMoE2I2IConfig,
  numBlocks: number,
  expertInter: number,
  numExperts: number
): number {
  validateMoE2I2IConfig(cfg, numBlocks, expertInter, numExperts);
  dv.setUint32(offset + 0, cfg.version >>> 0, true);
  dv.setUint32(offset + 4, cfg.roDim >>> 0, true);
  dv.setUint32(offset + 8, cfg.microInter >>> 0, true);
  dv.setUint32(offset + 12, cfg.cBaseQ15 >>> 0, true);
  dv.setUint32(offset + 16, cfg.cDeltaQ15 >>> 0, true);
  dv.setUint32(offset + 20, MOE_QUATS_Q15_FNV1A32 >>> 0, true);
  let cur = offset + 24;
  for (let b = 0; b < numBlocks; b++) {
    const blk = cfg.blocks[b];
    for (let i = 0; i < blk.wR1Q12.length; i++) { dv.setInt16(cur, blk.wR1Q12[i], true); cur += 2; }
    for (let i = 0; i < blk.wR2Q12.length; i++) { dv.setInt16(cur, blk.wR2Q12[i], true); cur += 2; }
    for (let i = 0; i < MOE_2I_SIZE; i++) { dv.setInt32(cur, blk.b1Q12[i], true); cur += 4; }
    for (let i = 0; i < MOE_2I_SIZE; i++) { dv.setInt32(cur, blk.b2Q12[i], true); cur += 4; }
  }
  return cur - offset;
}

/**
 * Pure-integer `Tile4 B_4` row-tile accumulator (exact mirror of `uor_r4_core::v10::tile4_matvec_acc`).
 */
export function tile4MatvecAccBigInt(
  cbI8: Int8Array,
  planeI: Uint8Array,
  planeQ: Uint8Array,
  planeG: Uint16Array,
  matrixGroupOffset: number,
  rows: number,
  cols: number,
  actI32: Int32Array | Int16Array,
  outAcc: BigInt64Array
): void {
  const tilesY = rows >>> 2;
  const ngr = cols >>> 6;
  for (let ty = 0; ty < tilesY; ty++) {
    let a0 = 0n, a1 = 0n, a2 = 0n, a3 = 0n;
    const r0 = ty << 2;
    for (let kc = 0; kc < ngr; kc++) {
      const gi = matrixGroupOffset + ty * ngr + kc;
      const gVal = planeG[gi];
      if (gVal === 0) continue;
      const gBig = BigInt(gVal);
      const qBase = gi * 2;
      const qMask = planeQ[qBase] | (planeQ[qBase + 1] << 8);
      const iBase = gi * 32;
      let s0 = 0n, s1 = 0n, s2 = 0n, s3 = 0n;
      for (let s = 0; s < TILE4_GROUP_SLOTS; s++) {
        const io = iBase + s * 2;
        const lo = planeI[io] | (planeI[io + 1] << 8);
        const qHi = (qMask >>> s) & 1;
        const [tid, permId, signMask, qTile] = unpackSlot4x4(lo | (qHi << 16));
        if (qTile === 0) continue;
        const perm = B4_PERM[permId];
        const tileOff = tid * TILE4_ELEMS;
        const c0 = (kc << 6) + (s << 2);
        const x0 = actI32[c0 + 0];
        const x1 = actI32[c0 + 1];
        const x2 = actI32[c0 + 2];
        const x3 = actI32[c0 + 3];
        const sc0 = (signMask & 1) !== 0 ? -1 : 1;
        const sc1 = (signMask & 2) !== 0 ? -1 : 1;
        const sc2 = (signMask & 4) !== 0 ? -1 : 1;
        const sc3 = (signMask & 8) !== 0 ? -1 : 1;
        const p0 = perm[0], p1 = perm[1], p2 = perm[2], p3 = perm[3];
        for (let lr = 0; lr < 4; lr++) {
          const ro = tileOff + lr * 4;
          const d0 = Math.max(-127, Math.min(127, sc0 * cbI8[ro + p0]));
          const d1 = Math.max(-127, Math.min(127, sc1 * cbI8[ro + p1]));
          const d2 = Math.max(-127, Math.min(127, sc2 * cbI8[ro + p2]));
          const d3 = Math.max(-127, Math.min(127, sc3 * cbI8[ro + p3]));
          const w0 = Math.trunc((qTile * d0) / TILE4_Q_DENOM);
          const w1 = Math.trunc((qTile * d1) / TILE4_Q_DENOM);
          const w2 = Math.trunc((qTile * d2) / TILE4_Q_DENOM);
          const w3 = Math.trunc((qTile * d3) / TILE4_Q_DENOM);
          const dot = BigInt(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
          if (lr === 0) s0 += dot;
          else if (lr === 1) s1 += dot;
          else if (lr === 2) s2 += dot;
          else s3 += dot;
        }
      }
      a0 += s0 * gBig;
      a1 += s1 * gBig;
      a2 += s2 * gBig;
      a3 += s3 * gBig;
    }
    outAcc[r0 + 0] = a0;
    outAcc[r0 + 1] = a1;
    outAcc[r0 + 2] = a2;
    outAcc[r0 + 3] = a3;
  }
}

export function tile4MatvecUpScalarI64(
  cbI8: Int8Array,
  experts: UorlV10ExpertSection,
  matrixGroupOffset: number,
  rows: number,
  cols: number,
  actI32: Int32Array | Int16Array,
  outHidden: Int32Array
): void {
  const acc = new BigInt64Array(rows);
  tile4MatvecAccBigInt(cbI8, experts.planeI, experts.planeQ, experts.planeG, matrixGroupOffset, rows, cols, actI32, acc);
  for (let r = 0; r < rows; r++) {
    const v = acc[r];
    if (v > 0n) {
      const sh = v >> 16n;
      outHidden[r] = sh > 4096n ? 4096 : Number(sh);
    } else {
      outHidden[r] = 0;
    }
  }
}

export function tile4MatvecDownAccumScalarI64(
  cbI8: Int8Array,
  experts: UorlV10ExpertSection,
  matrixGroupOffset: number,
  rows: number,
  cols: number,
  hidI32: Int32Array | Int16Array,
  wQ15: number,
  outExpert: Int32Array
): void {
  const acc = new BigInt64Array(rows);
  tile4MatvecAccBigInt(cbI8, experts.planeI, experts.planeQ, experts.planeG, matrixGroupOffset, rows, cols, hidI32, acc);
  const wBig = BigInt(wQ15);
  for (let r = 0; r < rows; r++) {
    outExpert[r] += Number(((acc[r] >> 18n) * wBig) >> 15n);
  }
}

export function tile4MatvecDownAccumBigInt(
  cbI8: Int8Array,
  experts: UorlV10ExpertSection,
  matrixGroupOffset: number,
  rows: number,
  cols: number,
  hidI32: Int32Array | Int16Array,
  wQ15: number,
  outI64: BigInt64Array
): void {
  const acc = new BigInt64Array(rows);
  tile4MatvecAccBigInt(cbI8, experts.planeI, experts.planeQ, experts.planeG, matrixGroupOffset, rows, cols, hidI32, acc);
  const wBig = BigInt(wQ15);
  for (let r = 0; r < rows; r++) {
    outI64[r] += ((acc[r] >> 18n) * wBig) >> 15n;
  }
}

export interface MoE2I2IRouteQ12Result {
  readonly pairs: [number, number][];
  readonly selQ12: BigInt64Array;
  readonly affQ12: BigInt64Array;
  readonly weightsQ15: Int32Array;
}

/**
 * Pure-integer Product-Key `2I x 2I` router matching `uor_r4_core::stage3c::moe_2i2i_route_q12` bit-for-bit.
 */
export function moe2i2iRouteQ12Ref(
  blk: UorlMoE2I2IBlockConfig,
  hI8: Int8Array
): MoE2I2IRouteQ12Result {
  const roDim = blk.roDim;
  const half = roDim >>> 1;
  const sqrtHalfQ8 = s3IsqrtBig(BigInt(half) << 16n);
  const denom = 3n * (sqrtHalfQ8 > 1n ? sqrtHalfQ8 : 1n);

  const raw0 = new BigInt64Array(MOE_2I_SIZE);
  const raw1 = new BigInt64Array(MOE_2I_SIZE);
  const sel0 = new BigInt64Array(MOE_2I_SIZE);
  const sel1 = new BigInt64Array(MOE_2I_SIZE);

  for (let i = 0; i < MOE_2I_SIZE; i++) {
    const off = i * half;
    let d0 = 0n;
    let d1 = 0n;
    for (let j = 0; j < half; j++) {
      d0 += BigInt(blk.wR1Q12[off + j]) * BigInt(hI8[j]);
      d1 += BigInt(blk.wR2Q12[off + j]) * BigInt(hI8[half + j]);
    }
    raw0[i] = (d0 << 8n) / denom;
    raw1[i] = (d1 << 8n) / denom;
    sel0[i] = raw0[i] + BigInt(blk.b1Q12[i]);
    sel1[i] = raw1[i] + BigInt(blk.b2Q12[i]);
  }

  const I64_MIN = -(1n << 63n);
  const selectTop4 = (scores: BigInt64Array): Array<[number, bigint]> => {
    const best: Array<[number, bigint]> = [
      [0x7fffffff, I64_MIN],
      [0x7fffffff, I64_MIN],
      [0x7fffffff, I64_MIN],
      [0x7fffffff, I64_MIN],
    ];
    for (let idx = 0; idx < MOE_2I_SIZE; idx++) {
      const sc = scores[idx];
      for (let slot = 0; slot < MOE_2I2I_TOP_K1; slot++) {
        if (sc > best[slot][1] || (sc === best[slot][1] && idx < best[slot][0])) {
          for (let j = MOE_2I2I_TOP_K1 - 1; j > slot; j--) {
            best[j] = best[j - 1];
          }
          best[slot] = [idx, sc];
          break;
        }
      }
    }
    return best;
  };

  const top0 = selectTop4(sel0);
  const top1 = selectTop4(sel1);

  const bestPairs: Array<[number, number, bigint]> = Array.from(
    { length: MOE_2I2I_ACTIVE_K },
    () => [0x7fffffff, 0x7fffffff, I64_MIN]
  );
  for (const [i1, s1] of top0) {
    for (const [i2, s2] of top1) {
      const sc = s1 + s2;
      for (let slot = 0; slot < MOE_2I2I_ACTIVE_K; slot++) {
        const bp = bestPairs[slot];
        if (
          sc > bp[2] ||
          (sc === bp[2] && (i1 < bp[0] || (i1 === bp[0] && i2 < bp[1])))
        ) {
          for (let j = MOE_2I2I_ACTIVE_K - 1; j > slot; j--) {
            bestPairs[j] = bestPairs[j - 1];
          }
          bestPairs[slot] = [i1, i2, sc];
          break;
        }
      }
    }
  }

  const pairs: [number, number][] = [];
  const selQ12 = new BigInt64Array(MOE_2I2I_ACTIVE_K);
  const affQ12 = new BigInt64Array(MOE_2I2I_ACTIVE_K);
  let affSum = 0n;
  for (let k = 0; k < MOE_2I2I_ACTIVE_K; k++) {
    const [i1, i2, sc] = bestPairs[k];
    pairs.push([i1, i2]);
    selQ12[k] = sc;
    const aff = raw0[i1] + raw1[i2];
    affQ12[k] = aff;
    affSum += aff;
  }

  const meanQ12 = affSum / BigInt(MOE_2I2I_ACTIVE_K);
  const uQ16 = new BigInt64Array(MOE_2I2I_ACTIVE_K);
  let sumUQ16 = 0n;
  for (let k = 0; k < MOE_2I2I_ACTIVE_K; k++) {
    let zQ8 = (affQ12[k] - meanQ12) >> 4n;
    if (zQ8 < -512n) zQ8 = -512n;
    else if (zQ8 > 512n) zQ8 = 512n;
    const uk = (4n << 16n) + (zQ8 << 9n) + ((zQ8 * zQ8) >> 1n);
    uQ16[k] = uk;
    sumUQ16 += uk;
  }
  const weightsQ15 = new Int32Array(MOE_2I2I_ACTIVE_K);
  for (let k = 0; k < MOE_2I2I_ACTIVE_K; k++) {
    weightsQ15[k] = Number((uQ16[k] * 32768n) / sumUQ16);
  }
  return { pairs, selQ12, affQ12, weightsQ15 };
}

/**
 * Pure-integer `rot_up_q15_scaled` matching `uor_r4_core::stage3c::MoE2I2IExact::rot_up_q15_scaled`.
 */
export function rotUpQ15ScaledRef(
  q0: number, q1: number, q2: number, q3: number,
  uBase: BigInt64Array,
  uDelta: BigInt64Array,
  cBaseQ15: bigint,
  cDeltaQ15: bigint,
  outHqb: Int32Array,
  outHqd: Int32Array,
  outHidden?: Int32Array
): void {
  const len = uBase.length;
  const Q0 = BigInt(q0), Q1 = BigInt(q1), Q2 = BigInt(q2), Q3 = BigInt(q3);
  for (let b = 0; b < len; b += 4) {
    let r0 = 0n, r1 = 0n, r2 = 0n, r3 = 0n;
    if (cDeltaQ15 !== 0n) {
      const u0 = uDelta[b + 0];
      const u1 = uDelta[b + 1];
      const u2 = uDelta[b + 2];
      const u3 = uDelta[b + 3];
      r0 = (Q0 * u0 - Q1 * u1 - Q2 * u2 - Q3 * u3) >> 15n;
      r1 = (Q1 * u0 + Q0 * u1 - Q3 * u2 + Q2 * u3) >> 15n;
      r2 = (Q2 * u0 + Q3 * u1 + Q0 * u2 - Q1 * u3) >> 15n;
      r3 = (Q3 * u0 - Q2 * u1 + Q1 * u2 + Q0 * u3) >> 15n;
    }
    const rs = [r0, r1, r2, r3];
    let h0 = 0n, h1 = 0n, h2 = 0n, h3 = 0n;
    for (let j = 0; j < 4; j++) {
      const ps = (uBase[b + j] * cBaseQ15 + rs[j] * cDeltaQ15) >> 31n;
      const h = ps > 0n ? (ps > 4096n ? 4096 : Number(ps)) : 0;
      if (outHidden) outHidden[b + j] = h;
      outHqb[b + j] = h <= 0 ? 0 : Math.min(7, (h * 3 + 128) >> 8);
      if (j === 0) h0 = BigInt(h);
      else if (j === 1) h1 = BigInt(h);
      else if (j === 2) h2 = BigInt(h);
      else h3 = BigInt(h);
    }
    const ds = [
      (Q0 * h0 + Q1 * h1 + Q2 * h2 + Q3 * h3) >> 15n,
      (-Q1 * h0 + Q0 * h1 + Q3 * h2 - Q2 * h3) >> 15n,
      (-Q2 * h0 - Q3 * h1 + Q0 * h2 + Q1 * h3) >> 15n,
      (-Q3 * h0 + Q2 * h1 - Q1 * h2 + Q0 * h3) >> 15n,
    ];
    for (let j = 0; j < 4; j++) {
      const v = ds[j];
      const av = v < 0n ? -v : v;
      let m = (av * 3n + 128n) >> 8n;
      if (m > 7n) m = 7n;
      outHqd[b + j] = v < 0n ? -Number(m) : Number(m);
    }
  }
}

function e8RowAccBigInt(
  experts: UorlV10ExpertSection,
  matrixGroupOffset: number,
  row: number,
  cols: number,
  act: Int32Array | Int16Array
): bigint {
  const roots = getE8DoubledRootTable241();
  const ngr = cols >>> 6;
  let tot = 0n;
  for (let kc = 0; kc < ngr; kc++) {
    const grp = matrixGroupOffset + row * ngr + kc;
    const G = BigInt(experts.planeG[grp]);
    if (G === 0n) continue;
    const iBase = grp * 16;
    const qBase = grp * 4;
    const c0 = kc << 6;
    let sum = 0;
    for (let blk = 0; blk < 8; blk++) {
      const qByte = experts.planeQ[qBase + (blk >>> 1)];
      const q1 = (blk & 1) === 0 ? (qByte & 0x0f) : (qByte >>> 4);
      if (q1 === 0) continue;
      const idx1 = experts.planeI[iBase + blk];
      const idx2 = experts.planeI[iBase + 8 + blk];
      const r1 = idx1 * 8;
      const r2 = idx2 * 8;
      const a0 = c0 + blk * 8;
      let d1 = 0, d2 = 0;
      for (let t = 0; t < 8; t++) {
        const av = act[a0 + t];
        d1 += roots[r1 + t] * av;
        d2 += roots[r2 + t] * av;
      }
      sum += (d1 * 2 + d2) * q1;
    }
    tot += BigInt(sum) * G;
  }
  return tot;
}

/**
 * Exact pure-integer Stage 3C `MoE 2I x 2I` step matching `V10RoutedExperts::apply_moe_2i2i`
 * across `Tile4` (`weight_code = 4`), `Ham2` (`3`), and `E8` (`1`).
 */
export function moe2i2iStepRef(
  moe: UorlMoE2I2IConfig,
  blockIdx: number,
  experts: UorlV10ExpertSection,
  tile4Codebooks: UorlTile4CodebooksConfig | undefined,
  actI32: Int32Array,
  expertOut: Int32Array
): void {
  const d = expertOut.length;
  const inter = moe.microInter;
  const roDim = moe.roDim;
  const hI8 = new Int8Array(roDim);
  for (let i = 0; i < roDim; i++) hI8[i] = actI32[i];
  const route = moe2i2iRouteQ12Ref(moe.blocks[blockIdx], hI8);
  const quats = getS3PrimaryTables().quatsQ15;

  const cBase = BigInt(moe.cBaseQ15);
  const cDelta = BigInt(moe.cDeltaQ15);
  const uBase = new BigInt64Array(inter);
  const uDelta = new BigInt64Array(inter);
  const rBase = new BigInt64Array(d);
  const rDelta = new BigInt64Array(d);
  const hqb = new Int32Array(inter);
  const hqd = new Int32Array(inter);

  const wc = experts.weightCode ?? UORL_V10_WEIGHT_CODE_E8;
  const hamTbl = wc === UORL_V10_WEIGHT_CODE_HOPF2I_HAM2 ? getHopf2IZPhiTables() : null;

  for (let k = 0; k < MOE_2I2I_ACTIVE_K; k++) {
    const [i1, i2] = route.pairs[k];
    const wQ15 = route.weightsQ15[k];
    const wBig = BigInt(wQ15);
    const up1Off = getV10MatrixGroupOffset(experts, blockIdx, i1, false);
    const dn1Off = getV10MatrixGroupOffset(experts, blockIdx, i1, true);
    const up2Off = getV10MatrixGroupOffset(experts, blockIdx, 120 + i2, false);
    const dn2Off = getV10MatrixGroupOffset(experts, blockIdx, 120 + i2, true);
    const qOff = i2 * 4;

    if (wc === UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4 && tile4Codebooks) {
      tile4MatvecAccBigInt(
        tile4Codebooks.upCbI8[blockIdx], experts.planeI, experts.planeQ, experts.planeG,
        up1Off, inter, d, actI32, uBase
      );
      if (cDelta !== 0n) {
        tile4MatvecAccBigInt(
          tile4Codebooks.upCbI8[blockIdx], experts.planeI, experts.planeQ, experts.planeG,
          up2Off, inter, d, actI32, uDelta
        );
      } else {
        uDelta.fill(0n);
      }
      rotUpQ15ScaledRef(
        quats[qOff], quats[qOff + 1], quats[qOff + 2], quats[qOff + 3],
        uBase, uDelta, cBase, cDelta, hqb, hqd
      );
      tile4MatvecDownAccumBigInt(
        tile4Codebooks.downCbI8[blockIdx], experts, dn1Off, d, inter, hqb, wQ15, rBase
      );
      if (cDelta !== 0n) {
        tile4MatvecDownAccumBigInt(
          tile4Codebooks.downCbI8[blockIdx], experts, dn2Off, d, inter, hqd, wQ15, rDelta
        );
      }
    } else if (wc === UORL_V10_WEIGHT_CODE_HOPF2I_HAM2 && hamTbl) {
      const actI16 = new Int16Array(d);
      for (let i = 0; i < d; i++) actI16[i] = actI32[i];
      const gRowsUp = inter >>> 2;
      const gColsUp = d >>> 6;
      for (let rg = 0; rg < gRowsUp; rg++) {
        const ab: [bigint, bigint, bigint, bigint] = [0n, 0n, 0n, 0n];
        const ad: [bigint, bigint, bigint, bigint] = [0n, 0n, 0n, 0n];
        for (let kc = 0; kc < gColsUp; kc++) {
          const g1 = up1Off + rg * gColsUp + kc;
          if (experts.planeG[g1] !== 0) {
            ham2AccumGroupZPhi(hamTbl, experts.planeI, experts.planeQ, g1, BigInt(experts.planeG[g1]), actI16, kc << 6, ab);
          }
          if (cDelta !== 0n) {
            const g2 = up2Off + rg * gColsUp + kc;
            if (experts.planeG[g2] !== 0) {
              ham2AccumGroupZPhi(hamTbl, experts.planeI, experts.planeQ, g2, BigInt(experts.planeG[g2]), actI16, kc << 6, ad);
            }
          }
        }
        const r0 = rg << 2;
        for (let dr = 0; dr < 4; dr++) {
          uBase[r0 + dr] = ab[dr];
          uDelta[r0 + dr] = ad[dr];
        }
      }
      rotUpQ15ScaledRef(
        quats[qOff], quats[qOff + 1], quats[qOff + 2], quats[qOff + 3],
        uBase, uDelta, cBase, cDelta, hqb, hqd
      );
      const hqb16 = new Int16Array(inter);
      const hqd16 = new Int16Array(inter);
      for (let i = 0; i < inter; i++) { hqb16[i] = hqb[i]; hqd16[i] = hqd[i]; }
      const gRowsDn = d >>> 2;
      const gColsDn = inter >>> 6;
      for (let rg = 0; rg < gRowsDn; rg++) {
        const ab: [bigint, bigint, bigint, bigint] = [0n, 0n, 0n, 0n];
        const ad: [bigint, bigint, bigint, bigint] = [0n, 0n, 0n, 0n];
        for (let kc = 0; kc < gColsDn; kc++) {
          const g1 = dn1Off + rg * gColsDn + kc;
          if (experts.planeG[g1] !== 0) {
            ham2AccumGroupZPhi(hamTbl, experts.planeI, experts.planeQ, g1, BigInt(experts.planeG[g1]), hqb16, kc << 6, ab);
          }
          if (cDelta !== 0n) {
            const g2 = dn2Off + rg * gColsDn + kc;
            if (experts.planeG[g2] !== 0) {
              ham2AccumGroupZPhi(hamTbl, experts.planeI, experts.planeQ, g2, BigInt(experts.planeG[g2]), hqd16, kc << 6, ad);
            }
          }
        }
        const r0 = rg << 2;
        for (let dr = 0; dr < 4; dr++) {
          rBase[r0 + dr] += ((ab[dr] >> 18n) * wBig) >> 15n;
          if (cDelta !== 0n) rDelta[r0 + dr] += ((ad[dr] >> 18n) * wBig) >> 15n;
        }
      }
    } else {
      for (let r = 0; r < inter; r++) {
        uBase[r] = e8RowAccBigInt(experts, up1Off, r, d, actI32);
        uDelta[r] = cDelta !== 0n ? e8RowAccBigInt(experts, up2Off, r, d, actI32) : 0n;
      }
      rotUpQ15ScaledRef(
        quats[qOff], quats[qOff + 1], quats[qOff + 2], quats[qOff + 3],
        uBase, uDelta, cBase, cDelta, hqb, hqd
      );
      for (let i = 0; i < d; i++) {
        rBase[i] += ((e8RowAccBigInt(experts, dn1Off, i, inter, hqb) >> 18n) * wBig) >> 15n;
        if (cDelta !== 0n) {
          rDelta[i] += ((e8RowAccBigInt(experts, dn2Off, i, inter, hqd) >> 18n) * wBig) >> 15n;
        }
      }
    }
  }

  for (let i = 0; i < d; i++) {
    expertOut[i] += Number((rBase[i] * cBase + rDelta[i] * cDelta) >> 15n);
  }
}

// ============================================================================
// PHASE 3 / P3-B: TWO-STAGE 256-CELL CSR READOUT (UORL_V10_FLAG_CSR_READOUT)
// ============================================================================

export const CSR_NUM_CELLS = 256;
export const CSR_READOUT_VERSION = 1;
export const CSR_MIN_TOPK = 1;
export const CSR_MAX_TOPK = 16;

export interface UorlCsrBitPlaneMatrix {
  readonly rows: number;
  readonly cols: number;
  readonly wordsPerRow: number;
  posU32: Uint32Array;
  negU32: Uint32Array;
  rowScaleQ15: Int16Array;
}

export interface UorlCsrReadoutConfig {
  readonly version: number;
  readonly numCells: number;
  readonly topKCells: number;
  readonly roDim: number;
  centroids: UorlCsrBitPlaneMatrix;
  cellBiasQ8: Int16Array;
  cellOffsets: Uint32Array;
  cellTokens: Uint32Array;
}

/** Exact byte length of a serialized `CsrReadoutParams` trailer given `(vocabSize, roDim)`. */
export function csrTrailerBytes(vocabSize: number, roDim: number): number {
  const wpr = Math.ceil(roDim / 64);
  const bitplaneBytes = 2 * CSR_NUM_CELLS * wpr * 8 + CSR_NUM_CELLS * 2;
  return 16 + bitplaneBytes + CSR_NUM_CELLS * 2 + (CSR_NUM_CELLS + 1) * 4 + vocabSize * 4;
}

export function validateCsrReadoutConfig(
  cfg: UorlCsrReadoutConfig,
  vocabSize: number,
  roDim: number
): void {
  if (cfg.version !== CSR_READOUT_VERSION) {
    throw new Error(
      `csr_readout unsupported version ${cfg.version} (expected ${CSR_READOUT_VERSION})`
    );
  }
  if (cfg.numCells !== CSR_NUM_CELLS) {
    throw new Error(`csr_readout num_cells=${cfg.numCells} != ${CSR_NUM_CELLS}`);
  }
  if (!Number.isInteger(cfg.topKCells) || cfg.topKCells < CSR_MIN_TOPK || cfg.topKCells > CSR_MAX_TOPK) {
    throw new Error(
      `csr_readout top_k_cells=${cfg.topKCells} out of [${CSR_MIN_TOPK}..=${CSR_MAX_TOPK}]`
    );
  }
  if (roDim <= 0 || roDim % 64 !== 0) {
    throw new Error(`csr_readout ro_dim=${roDim} must be a positive multiple of 64`);
  }
  if (cfg.roDim !== roDim) {
    throw new Error(`csr_readout ro_dim=${cfg.roDim} != expected ${roDim}`);
  }
  const wpr = roDim / 64;
  const u32PerRow = wpr * 2;
  const expectedU32 = CSR_NUM_CELLS * u32PerRow;
  const c = cfg.centroids;
  if (
    c.rows !== CSR_NUM_CELLS ||
    c.cols !== roDim ||
    c.wordsPerRow !== wpr ||
    c.posU32.length !== expectedU32 ||
    c.negU32.length !== expectedU32 ||
    c.rowScaleQ15.length !== CSR_NUM_CELLS
  ) {
    throw new Error(
      `csr_readout centroids shape mismatch: ${c.rows}x${c.cols} (wpr=${c.wordsPerRow}) vs ${CSR_NUM_CELLS}x${roDim}`
    );
  }
  for (let i = 0; i < expectedU32; i++) {
    if ((c.posU32[i] & c.negU32[i]) !== 0) {
      throw new Error(
        `csr_readout centroids word ${i >>> 1} has overlapping pos/neg bitplane bits`
      );
    }
  }
  if (cfg.cellBiasQ8.length !== CSR_NUM_CELLS) {
    throw new Error(`csr_readout cell_bias_q8 len ${cfg.cellBiasQ8.length} != ${CSR_NUM_CELLS}`);
  }
  if (cfg.cellOffsets.length !== CSR_NUM_CELLS + 1) {
    throw new Error(
      `csr_readout cell_offsets len ${cfg.cellOffsets.length} != ${CSR_NUM_CELLS + 1}`
    );
  }
  if (cfg.cellOffsets[0] !== 0) {
    throw new Error(`csr_readout cell_offsets[0]=${cfg.cellOffsets[0]} != 0`);
  }
  for (let cell = 0; cell < CSR_NUM_CELLS; cell++) {
    if (cfg.cellOffsets[cell] > cfg.cellOffsets[cell + 1]) {
      throw new Error(
        `csr_readout cell_offsets not non-decreasing at ${cell}: ${cfg.cellOffsets[cell]} > ${cfg.cellOffsets[cell + 1]}`
      );
    }
  }
  if (cfg.cellOffsets[CSR_NUM_CELLS] !== vocabSize) {
    throw new Error(
      `csr_readout cell_offsets[${CSR_NUM_CELLS}]=${cfg.cellOffsets[CSR_NUM_CELLS]} != vocab_size ${vocabSize}`
    );
  }
  if (cfg.cellTokens.length !== vocabSize) {
    throw new Error(`csr_readout cell_tokens len ${cfg.cellTokens.length} != vocab_size ${vocabSize}`);
  }
  const seen = new Uint8Array(vocabSize);
  for (let pos = 0; pos < vocabSize; pos++) {
    const tok = cfg.cellTokens[pos];
    if (tok >= vocabSize) {
      throw new Error(`csr_readout cell_tokens[${pos}]=${tok} >= vocab_size ${vocabSize}`);
    }
    if (seen[tok] !== 0) {
      throw new Error(`csr_readout duplicate token ${tok} at cell_tokens[${pos}]`);
    }
    seen[tok] = 1;
  }
}

export function parseCsrReadoutTrailer(
  bytes: Uint8Array,
  dv: DataView,
  start: number,
  end: number,
  vocabSize: number,
  roDim: number
): { config: UorlCsrReadoutConfig; byteLength: number } {
  if (roDim <= 0 || roDim % 64 !== 0) {
    throw new Error(`csr_readout requires ro_dim % 64 == 0, got ${roDim}`);
  }
  const need = csrTrailerBytes(vocabSize, roDim);
  const avail = end - start;
  if (avail !== need) {
    throw new Error(`csr_readout trailer length mismatch: got ${avail}, expected ${need}`);
  }
  const version = dv.getUint32(start + 0, true);
  const numCells = dv.getUint32(start + 4, true);
  const topKCells = dv.getUint32(start + 8, true);
  const roDimHdr = dv.getUint32(start + 12, true);
  if (version !== CSR_READOUT_VERSION) {
    throw new Error(`csr_readout unsupported version ${version}`);
  }
  if (numCells !== CSR_NUM_CELLS) {
    throw new Error(`csr_readout num_cells=${numCells} != ${CSR_NUM_CELLS}`);
  }
  if (topKCells < CSR_MIN_TOPK || topKCells > CSR_MAX_TOPK) {
    throw new Error(
      `csr_readout top_k_cells=${topKCells} out of [${CSR_MIN_TOPK}..=${CSR_MAX_TOPK}]`
    );
  }
  if (roDimHdr !== roDim) {
    throw new Error(
      `csr_readout ro_dim=${roDimHdr} mismatch (expected positive multiple of 64 == ${roDim})`
    );
  }
  const wpr = roDim / 64;
  const u32PerRow = wpr * 2;
  const totalU32 = CSR_NUM_CELLS * u32PerRow;
  let pos = start + 16;

  const posU32 = new Uint32Array(totalU32);
  for (let i = 0; i < totalU32; i++) {
    posU32[i] = dv.getUint32(pos, true);
    pos += 4;
  }
  const negU32 = new Uint32Array(totalU32);
  for (let i = 0; i < totalU32; i++) {
    negU32[i] = dv.getUint32(pos, true);
    pos += 4;
  }
  const rowScaleQ15 = new Int16Array(CSR_NUM_CELLS);
  for (let i = 0; i < CSR_NUM_CELLS; i++) {
    rowScaleQ15[i] = dv.getInt16(pos, true);
    pos += 2;
  }
  const cellBiasQ8 = new Int16Array(CSR_NUM_CELLS);
  for (let i = 0; i < CSR_NUM_CELLS; i++) {
    cellBiasQ8[i] = dv.getInt16(pos, true);
    pos += 2;
  }
  const cellOffsets = new Uint32Array(CSR_NUM_CELLS + 1);
  for (let i = 0; i <= CSR_NUM_CELLS; i++) {
    cellOffsets[i] = dv.getUint32(pos, true);
    pos += 4;
  }
  const cellTokens = new Uint32Array(vocabSize);
  for (let i = 0; i < vocabSize; i++) {
    cellTokens[i] = dv.getUint32(pos, true);
    pos += 4;
  }
  if (pos !== start + need || pos > bytes.byteLength) {
    throw new Error(`csr_readout internal cursor mismatch: ${pos} != ${start + need}`);
  }
  const config: UorlCsrReadoutConfig = {
    version,
    numCells,
    topKCells,
    roDim: roDimHdr,
    centroids: { rows: CSR_NUM_CELLS, cols: roDim, wordsPerRow: wpr, posU32, negU32, rowScaleQ15 },
    cellBiasQ8,
    cellOffsets,
    cellTokens,
  };
  validateCsrReadoutConfig(config, vocabSize, roDim);
  return { config, byteLength: need };
}

export function writeCsrReadoutTrailer(
  dv: DataView,
  start: number,
  cfg: UorlCsrReadoutConfig,
  vocabSize: number,
  roDim: number
): number {
  validateCsrReadoutConfig(cfg, vocabSize, roDim);
  const need = csrTrailerBytes(vocabSize, roDim);
  let pos = start;
  dv.setUint32(pos + 0, cfg.version >>> 0, true);
  dv.setUint32(pos + 4, cfg.numCells >>> 0, true);
  dv.setUint32(pos + 8, cfg.topKCells >>> 0, true);
  dv.setUint32(pos + 12, cfg.roDim >>> 0, true);
  pos += 16;
  const c = cfg.centroids;
  for (let i = 0; i < c.posU32.length; i++) {
    dv.setUint32(pos, c.posU32[i] >>> 0, true);
    pos += 4;
  }
  for (let i = 0; i < c.negU32.length; i++) {
    dv.setUint32(pos, c.negU32[i] >>> 0, true);
    pos += 4;
  }
  for (let i = 0; i < CSR_NUM_CELLS; i++) {
    dv.setInt16(pos, c.rowScaleQ15[i], true);
    pos += 2;
  }
  for (let i = 0; i < CSR_NUM_CELLS; i++) {
    dv.setInt16(pos, cfg.cellBiasQ8[i], true);
    pos += 2;
  }
  for (let i = 0; i <= CSR_NUM_CELLS; i++) {
    dv.setUint32(pos, cfg.cellOffsets[i] >>> 0, true);
    pos += 4;
  }
  for (let i = 0; i < vocabSize; i++) {
    dv.setUint32(pos, cfg.cellTokens[i] >>> 0, true);
    pos += 4;
  }
  if (pos !== start + need) {
    throw new Error(`csr_readout write cursor mismatch: ${pos} != ${start + need}`);
  }
  return need;
}

function csrPopcnt32(x: number): number {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

function dotCsrInt4RowU32(
  mat: UorlCsrBitPlaneMatrix,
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
    r0 += csrPopcnt32(wp & ap0) + csrPopcnt32(wn & an0) - csrPopcnt32(wp & an0) - csrPopcnt32(wn & ap0);

    const ap1 = actPos[p1Off + w];
    const an1 = actNeg[p1Off + w];
    r1 += csrPopcnt32(wp & ap1) + csrPopcnt32(wn & an1) - csrPopcnt32(wp & an1) - csrPopcnt32(wn & ap1);

    const ap2 = actPos[p2Off + w];
    const an2 = actNeg[p2Off + w];
    r2 += csrPopcnt32(wp & ap2) + csrPopcnt32(wn & an2) - csrPopcnt32(wp & an2) - csrPopcnt32(wn & ap2);
  }
  return r0 + (r1 << 1) + (r2 << 2);
}

/**
 * Pure-integer two-stage 256-cell CSR readout argmax (zero floats, zero softmax).
 * Bit-exact mirror of `uor_r4_core::p3_csr_distill::csr_argmax_vocab_rows_int4_with_recall`.
 */
export function csrArgmaxVocabRowsInt4Ref(
  csr: UorlCsrReadoutConfig,
  vocabRows: UorlCsrBitPlaneMatrix,
  vocabBiasQ8: Int16Array,
  roPos: Uint32Array,
  roNeg: Uint32Array,
  recalledNext: number | null = null,
  penaltyOcc?: ReadonlyMap<number, number> | null,
  penaltyQ8 = 0
): { bestTok: number; bestLogit: number } {
  const vocab = vocabRows.rows;
  const k = Math.max(CSR_MIN_TOPK, Math.min(CSR_NUM_CELLS, csr.topKCells));

  // Maintain deterministic top-K cells: score DESC, cell index ASC.
  const topC = new Int32Array(k);
  const topS = new Int32Array(k);
  topC.fill(0x7fffffff);
  topS.fill(-2147483648);
  for (let c = 0; c < CSR_NUM_CELLS; c++) {
    const raw = dotCsrInt4RowU32(csr.centroids, c, roPos, roNeg);
    const sc =
      (Number((BigInt(raw) * BigInt(csr.centroids.rowScaleQ15[c])) >> 8n) +
        csr.cellBiasQ8[c]) |
      0;
    for (let slot = 0; slot < k; slot++) {
      if (sc > topS[slot] || (sc === topS[slot] && c < topC[slot])) {
        for (let j = k - 1; j > slot; j--) {
          topS[j] = topS[j - 1];
          topC[j] = topC[j - 1];
        }
        topS[slot] = sc;
        topC[slot] = c;
        break;
      }
    }
  }

  let bestTok = 0;
  let bestLogit = -2147483648;
  let found = false;
  for (let slot = 0; slot < k; slot++) {
    const c = topC[slot];
    const start = csr.cellOffsets[c];
    const end = csr.cellOffsets[c + 1];
    for (let pos = start; pos < end; pos++) {
      const tok = csr.cellTokens[pos];
      const raw = dotCsrInt4RowU32(vocabRows, tok, roPos, roNeg);
      let logit =
        (Number((BigInt(raw) * BigInt(vocabRows.rowScaleQ15[tok])) >> 8n) +
          vocabBiasQ8[tok]) |
        0;
      if (penaltyOcc && penaltyQ8 > 0) {
        const occ = penaltyOcc.get(tok) ?? 0;
        if (occ > 0) logit = (logit - occ * penaltyQ8) | 0;
      }
      if (!found || logit > bestLogit || (logit === bestLogit && tok < bestTok)) {
        bestLogit = logit;
        bestTok = tok;
        found = true;
      }
    }
  }

  if (!found && vocab > 0) {
    for (let row = 0; row < vocab; row++) {
      const raw = dotCsrInt4RowU32(vocabRows, row, roPos, roNeg);
      let logit =
        (Number((BigInt(raw) * BigInt(vocabRows.rowScaleQ15[row])) >> 8n) +
          vocabBiasQ8[row]) |
        0;
      if (penaltyOcc && penaltyQ8 > 0) {
        const occ = penaltyOcc.get(row) ?? 0;
        if (occ > 0) logit = (logit - occ * penaltyQ8) | 0;
      }
      if (!found || logit > bestLogit || (logit === bestLogit && row < bestTok)) {
        bestLogit = logit;
        bestTok = row;
        found = true;
      }
    }
  }

  if (recalledNext !== null && recalledNext >= 0 && recalledNext < vocab) {
    const rt = recalledNext;
    const raw = dotCsrInt4RowU32(vocabRows, rt, roPos, roNeg);
    const baseLogit =
      (Number((BigInt(raw) * BigInt(vocabRows.rowScaleQ15[rt])) >> 8n) + vocabBiasQ8[rt]) | 0;
    const boosted = baseLogit > 2147483647 - 2048 ? 2147483647 : baseLogit + 2048;
    if (rt === bestTok || boosted > bestLogit || (boosted === bestLogit && rt < bestTok)) {
      bestTok = rt;
      bestLogit = boosted;
    }
  }

  return { bestTok, bestLogit };
}

// ============================================================================
// PHASE 3 / P3-C: MULTI-TOKEN PREDICTION HEADS (UORL_V10_FLAG_MTP)
// ============================================================================

export const MTP_VERSION = 1;
export const MTP_MIN_HEADS = 1;
export const MTP_MAX_HEADS = 4;

export interface UorlMtpConfig {
  readonly version: number;
  readonly numHeads: number;
  readonly roDim: number;
  readonly dModel: number;
  proj: UorlCsrBitPlaneMatrix[];
}

/** Exact serialized byte length of an `MtpParams` trailer (`16`-byte header + `numHeads` bitplanes). */
export function mtpTrailerBytes(numHeads: number, roDim: number, dModel: number): number {
  const wpr = Math.ceil(dModel / 64);
  return 16 + numHeads * (2 * roDim * wpr * 8 + roDim * 2);
}

export function validateMtpConfig(
  cfg: UorlMtpConfig,
  roDim: number,
  dModel: number
): void {
  if (cfg.version !== MTP_VERSION) {
    throw new Error(`mtp unsupported version ${cfg.version} (expected ${MTP_VERSION})`);
  }
  if (!Number.isInteger(cfg.numHeads) || cfg.numHeads < MTP_MIN_HEADS || cfg.numHeads > MTP_MAX_HEADS) {
    throw new Error(`mtp num_heads=${cfg.numHeads} out of [${MTP_MIN_HEADS}..=${MTP_MAX_HEADS}]`);
  }
  if (roDim <= 0 || roDim % 64 !== 0) {
    throw new Error(`mtp ro_dim=${roDim} must be a positive multiple of 64`);
  }
  if (dModel <= 0 || dModel % 64 !== 0) {
    throw new Error(`mtp d_model=${dModel} must be a positive multiple of 64`);
  }
  if (cfg.roDim !== roDim) {
    throw new Error(`mtp ro_dim=${cfg.roDim} != expected ${roDim}`);
  }
  if (cfg.dModel !== dModel) {
    throw new Error(`mtp d_model=${cfg.dModel} != expected ${dModel}`);
  }
  if (cfg.proj.length !== cfg.numHeads) {
    throw new Error(`mtp proj len ${cfg.proj.length} != num_heads ${cfg.numHeads}`);
  }
  const wpr = dModel / 64;
  const expectedU32 = roDim * wpr * 2;
  for (let k = 0; k < cfg.numHeads; k++) {
    const m = cfg.proj[k];
    if (
      m.rows !== roDim ||
      m.cols !== dModel ||
      m.wordsPerRow !== wpr ||
      m.posU32.length !== expectedU32 ||
      m.negU32.length !== expectedU32 ||
      m.rowScaleQ15.length !== roDim
    ) {
      throw new Error(
        `mtp proj[${k}] shape mismatch: ${m.rows}x${m.cols} (wpr=${m.wordsPerRow}) vs ${roDim}x${dModel}`
      );
    }
    for (let i = 0; i < expectedU32; i++) {
      if ((m.posU32[i] & m.negU32[i]) !== 0) {
        throw new Error(`mtp proj[${k}] word ${i >>> 1} has overlapping pos/neg bitplane bits`);
      }
    }
  }
}

export function parseMtpTrailer(
  bytes: Uint8Array,
  dv: DataView,
  start: number,
  end: number,
  roDim: number,
  dModel: number
): { config: UorlMtpConfig; byteLength: number } {
  const avail = end - start;
  if (avail < 16) {
    throw new Error(`mtp header truncated: got ${avail} bytes, need >= 16`);
  }
  const version = dv.getUint32(start + 0, true);
  const numHeads = dv.getUint32(start + 4, true);
  const roDimHdr = dv.getUint32(start + 8, true);
  const dHdr = dv.getUint32(start + 12, true);
  if (version !== MTP_VERSION) {
    throw new Error(`mtp unsupported version ${version}`);
  }
  if (numHeads < MTP_MIN_HEADS || numHeads > MTP_MAX_HEADS) {
    throw new Error(`mtp num_heads=${numHeads} out of [${MTP_MIN_HEADS}..=${MTP_MAX_HEADS}]`);
  }
  if (roDim <= 0 || roDim % 64 !== 0 || roDimHdr !== roDim) {
    throw new Error(`mtp ro_dim=${roDimHdr} mismatch (expected positive multiple of 64 == ${roDim})`);
  }
  if (dModel <= 0 || dModel % 64 !== 0 || dHdr !== dModel) {
    throw new Error(`mtp d_model=${dHdr} mismatch (expected positive multiple of 64 == ${dModel})`);
  }
  const need = mtpTrailerBytes(numHeads, roDim, dModel);
  if (avail < need) {
    throw new Error(`mtp trailer length mismatch: got ${avail}, expected >= ${need}`);
  }
  const wpr = dModel / 64;
  const totalU32 = roDim * wpr * 2;
  let pos = start + 16;
  const proj: UorlCsrBitPlaneMatrix[] = [];
  for (let k = 0; k < numHeads; k++) {
    const posU32 = new Uint32Array(totalU32);
    for (let i = 0; i < totalU32; i++) {
      posU32[i] = dv.getUint32(pos, true);
      pos += 4;
    }
    const negU32 = new Uint32Array(totalU32);
    for (let i = 0; i < totalU32; i++) {
      negU32[i] = dv.getUint32(pos, true);
      pos += 4;
    }
    const rowScaleQ15 = new Int16Array(roDim);
    for (let i = 0; i < roDim; i++) {
      rowScaleQ15[i] = dv.getInt16(pos, true);
      pos += 2;
    }
    proj.push({ rows: roDim, cols: dModel, wordsPerRow: wpr, posU32, negU32, rowScaleQ15 });
  }
  if (pos !== start + need || pos > bytes.byteLength) {
    throw new Error(`mtp internal cursor mismatch: ${pos} != ${start + need}`);
  }
  const config: UorlMtpConfig = { version, numHeads, roDim: roDimHdr, dModel: dHdr, proj };
  validateMtpConfig(config, roDim, dModel);
  return { config, byteLength: need };
}

export function writeMtpTrailer(
  dv: DataView,
  start: number,
  cfg: UorlMtpConfig,
  roDim: number,
  dModel: number
): number {
  validateMtpConfig(cfg, roDim, dModel);
  const need = mtpTrailerBytes(cfg.numHeads, roDim, dModel);
  let pos = start;
  dv.setUint32(pos + 0, cfg.version >>> 0, true);
  dv.setUint32(pos + 4, cfg.numHeads >>> 0, true);
  dv.setUint32(pos + 8, cfg.roDim >>> 0, true);
  dv.setUint32(pos + 12, cfg.dModel >>> 0, true);
  pos += 16;
  for (let k = 0; k < cfg.numHeads; k++) {
    const m = cfg.proj[k];
    for (let i = 0; i < m.posU32.length; i++) {
      dv.setUint32(pos, m.posU32[i] >>> 0, true);
      pos += 4;
    }
    for (let i = 0; i < m.negU32.length; i++) {
      dv.setUint32(pos, m.negU32[i] >>> 0, true);
      pos += 4;
    }
    for (let i = 0; i < roDim; i++) {
      dv.setInt16(pos, m.rowScaleQ15[i], true);
      pos += 2;
    }
  }
  if (pos !== start + need) {
    throw new Error(`mtp write cursor mismatch: ${pos} != ${start + need}`);
  }
  return need;
}

function isqrtBigIntMtp(n: bigint): bigint {
  if (n <= 0n) return 0n;
  let x = 1n << BigInt((n.toString(2).length + 1) >>> 1);
  while (true) {
    const nx = (x + n / x) >> 1n;
    if (nx >= x) return x;
    x = nx;
  }
}

function rmsNormQ8Mtp(x: Int32Array, out: Int32Array): void {
  const n = x.length;
  const denomN = BigInt(Math.max(1, n));
  let sum = 0n;
  for (let i = 0; i < n; i++) sum += BigInt(x[i]);
  const mean = sum / denomN;
  let sumSq = 0n;
  for (let i = 0; i < n; i++) {
    const c = BigInt(x[i]) - mean;
    sumSq += c * c;
  }
  const meanSq = sumSq / denomN + 64n;
  let rms = isqrtBigIntMtp(meanSq);
  if (rms < 1n) rms = 1n;
  const invRmsQ24 = (256n << 16n) / rms;
  for (let i = 0; i < n; i++) {
    const c = BigInt(x[i]) - mean;
    let v = (c * invRmsQ24) >> 16n;
    if (v > 2047n) v = 2047n;
    else if (v < -2048n) v = -2048n;
    out[i] = Number(v);
  }
}

function encodeInt4BitPlaneMtp(x: Int32Array, posOut: Uint32Array, negOut: Uint32Array): void {
  posOut.fill(0);
  negOut.fill(0);
  const n = x.length;
  const u32PerRow = Math.ceil(n / 64) * 2;
  for (let i = 0; i < n; i++) {
    const v = x[i];
    if (v === 0) continue;
    const isNeg = v < 0;
    const mag = isNeg ? -v : v;
    let q = (mag * 3 + 128) >> 8;
    if (q > 7) q = 7;
    if (q === 0) continue;
    const w = i >>> 5;
    const bit = 1 << (i & 31);
    const dst = isNeg ? negOut : posOut;
    if ((q & 1) !== 0) dst[w] = (dst[w] | bit) >>> 0;
    if ((q & 2) !== 0) dst[u32PerRow + w] = (dst[u32PerRow + w] | bit) >>> 0;
    if ((q & 4) !== 0) dst[2 * u32PerRow + w] = (dst[2 * u32PerRow + w] | bit) >>> 0;
  }
}

/**
 * Pure-integer multi-token draft projections from final post-backbone `actPos`/`actNeg`
 * (zero floats, zero softmax). Bit-exact mirror of `uor_r4_core::p3c_mtp_rlvr::mtp_draft_tokens_exact`.
 */
export function mtpDraftTokensRef(
  mtp: UorlMtpConfig,
  actPos: Uint32Array,
  actNeg: Uint32Array,
  vocabRows: UorlCsrBitPlaneMatrix,
  vocabBiasQ8: Int16Array,
  csrReadout?: UorlCsrReadoutConfig | null
): number[] {
  const roDim = mtp.roDim;
  const vocab = vocabRows.rows;
  const u32PerRo = Math.ceil(roDim / 64) * 2;
  const tmpRoVec = new Int32Array(roDim);
  const tmpRoNormed = new Int32Array(roDim);
  const tmpRoPos = new Uint32Array(3 * u32PerRo);
  const tmpRoNeg = new Uint32Array(3 * u32PerRo);
  const drafts: number[] = [];
  for (let k = 0; k < mtp.numHeads; k++) {
    const mat = mtp.proj[k];
    for (let r = 0; r < roDim; r++) {
      const raw = dotCsrInt4RowU32(mat, r, actPos, actNeg);
      let v = (BigInt(raw) * BigInt(mat.rowScaleQ15[r])) >> 8n;
      if (v > 4096n) v = 4096n;
      else if (v < -4096n) v = -4096n;
      tmpRoVec[r] = Number(v);
    }
    rmsNormQ8Mtp(tmpRoVec, tmpRoNormed);
    encodeInt4BitPlaneMtp(tmpRoNormed, tmpRoPos, tmpRoNeg);
    if (csrReadout) {
      drafts.push(
        csrArgmaxVocabRowsInt4Ref(csrReadout, vocabRows, vocabBiasQ8, tmpRoPos, tmpRoNeg, null).bestTok
      );
    } else {
      let bestTok = 0;
      let bestLogit = -2147483648;
      for (let row = 0; row < vocab; row++) {
        const raw = dotCsrInt4RowU32(vocabRows, row, tmpRoPos, tmpRoNeg);
        const logit =
          (Number((BigInt(raw) * BigInt(vocabRows.rowScaleQ15[row])) >> 8n) + vocabBiasQ8[row]) | 0;
        if (logit > bestLogit) {
          bestLogit = logit;
          bestTok = row;
        }
      }
      drafts.push(bestTok);
    }
  }
  return drafts;
}

/**
 * Bit-exact pure-integer speculative drafter + verifier step.
 * Mirrors `uor_r4_core::p3c_mtp_rlvr::speculative_verify_step`: emits `pred0` plus verified
 * speculative continuation tokens up to the first draft mismatch (inclusive of the exact
 * replacement token), guaranteed identical to sequential autoregressive decode.
 */
export function speculativeVerifyStepRef(
  forwardOne: (tok: number) => number,
  draftFromCurrentState: () => number[],
  inputTok: number
): { emitted: number[]; accepted: number } {
  const pred0 = forwardOne(inputTok);
  const emitted = [pred0];
  const drafts = draftFromCurrentState();
  let curTok = pred0;
  let accepted = 0;
  for (let i = 0; i < drafts.length; i++) {
    const d = drafts[i];
    const nextPred = forwardOne(curTok);
    emitted.push(nextPred);
    if (nextPred === d) {
      accepted++;
      curTok = d;
    } else {
      break;
    }
  }
  return { emitted, accepted };
}

// ============================================================================
// MECHANISM 11 / TIER-A ENGRAM (UORL_V10_FLAG_ENGRAM = 1 << 17)
// ============================================================================

export const ENGRAM_VERSION = 1;
export const ENGRAM_HEADS = 4;
export const ENGRAM_HEAD_DIM = 64;
export const ENGRAM_DIM = 256;

const ENGRAM_PRIMES_MUL: ReadonlyArray<ReadonlyArray<bigint>> = [
  [1000000007n, 1000000009n, 0n],
  [1000000021n, 1000000033n, 0n],
  [1000000087n, 1000000093n, 1000000097n],
  [1000000103n, 1000000123n, 1000000181n],
];

const ENGRAM_SALTS: ReadonlyArray<bigint> = [
  0x517cc1b727220a95n,
  0x9e3779b97f4a7c15n,
  0xbf58476d1ce4e5b9n,
  0x94d049bb133111ebn,
];

const U64_MASK = 0xffffffffffffffffn;
const MURMUR_MUL = 0xff51afd7ed558ccdn;

function isPrimeU32Local(n: number): boolean {
  if (n < 2) return false;
  if (n === 2 || n === 3) return true;
  if ((n & 1) === 0 || n % 3 === 0) return false;
  for (let i = 5; i * i <= n; i += 6) {
    if (n % i === 0 || n % (i + 2) === 0) return false;
  }
  return true;
}

export interface UorlEngramSiteConfig {
  afterBlock: number;
  gateBiasQ8: number;
  primes: Uint32Array; // [4]
  wK: UorlCsrBitPlaneMatrix; // [256 x dModel]
  wV: UorlCsrBitPlaneMatrix; // [dModel x 256]
  tablesI8: Int8Array; // [sum(primes) * 64]
}

export interface UorlEngramConfig {
  version: number;
  dModel: number;
  sites: UorlEngramSiteConfig[];
}

export function engramHashRow(
  head: number,
  t2: number,
  t1: number,
  t0: number,
  primeM: number,
  nullSalt = 0n
): number | null {
  if (head < 0 || head >= ENGRAM_HEADS || primeM === 0) return null;
  let x: bigint;
  if (head < 2) {
    if (t1 === 0xffffffff || t1 < 0) return null;
    x =
      ((BigInt(t1 >>> 0) + 1n) * ENGRAM_PRIMES_MUL[head][0] & U64_MASK) ^
      ((BigInt(t0 >>> 0) + 1n) * ENGRAM_PRIMES_MUL[head][1] & U64_MASK) ^
      ENGRAM_SALTS[head] ^
      (nullSalt & U64_MASK);
  } else {
    if (t2 === 0xffffffff || t2 < 0 || t1 === 0xffffffff || t1 < 0) return null;
    x =
      ((BigInt(t2 >>> 0) + 1n) * ENGRAM_PRIMES_MUL[head][0] & U64_MASK) ^
      ((BigInt(t1 >>> 0) + 1n) * ENGRAM_PRIMES_MUL[head][1] & U64_MASK) ^
      ((BigInt(t0 >>> 0) + 1n) * ENGRAM_PRIMES_MUL[head][2] & U64_MASK) ^
      ENGRAM_SALTS[head] ^
      (nullSalt & U64_MASK);
  }
  x = (x ^ (x >> 33n)) & U64_MASK;
  x = (x * MURMUR_MUL) & U64_MASK;
  x = (x ^ (x >> 33n)) & U64_MASK;
  return Number(x % BigInt(primeM >>> 0));
}

export function engramSiteTotalRows(site: UorlEngramSiteConfig): number {
  return (site.primes[0] >>> 0) + (site.primes[1] >>> 0) + (site.primes[2] >>> 0) + (site.primes[3] >>> 0);
}

export function engramTrailerBytes(eng: UorlEngramConfig): number {
  const d = eng.dModel;
  const wprK = Math.ceil(d / 64);
  const wkBytes = ENGRAM_DIM * (2 * wprK * 8 + 2);
  const wvBytes = d * (2 * 4 * 8 + 2);
  let total = 12;
  for (const s of eng.sites) {
    total += 20 + wkBytes + wvBytes + engramSiteTotalRows(s) * ENGRAM_HEAD_DIM;
  }
  return total;
}

function readTernaryMatU32(
  bytes: Uint8Array,
  dv: DataView,
  off: number,
  rows: number,
  cols: number
): { mat: UorlCsrBitPlaneMatrix; next: number } {
  const wpr = Math.ceil(cols / 64);
  const nU32 = rows * wpr * 2;
  const need = 2 * nU32 * 4 + rows * 2;
  if (off + need > bytes.length) throw new Error('engram ternary matrix truncated');
  const posU32 = new Uint32Array(nU32);
  const negU32 = new Uint32Array(nU32);
  const rowScaleQ15 = new Int16Array(rows);
  for (let i = 0; i < nU32; i++) { posU32[i] = dv.getUint32(off, true); off += 4; }
  for (let i = 0; i < nU32; i++) { negU32[i] = dv.getUint32(off, true); off += 4; }
  for (let i = 0; i < rows; i++) { rowScaleQ15[i] = dv.getInt16(off, true); off += 2; }
  return { mat: { rows, cols, wordsPerRow: wpr, posU32, negU32, rowScaleQ15 }, next: off };
}

function writeTernaryMatU32(dv: DataView, off: number, mat: UorlCsrBitPlaneMatrix): number {
  for (let i = 0; i < mat.posU32.length; i++) { dv.setUint32(off, mat.posU32[i], true); off += 4; }
  for (let i = 0; i < mat.negU32.length; i++) { dv.setUint32(off, mat.negU32[i], true); off += 4; }
  for (let i = 0; i < mat.rowScaleQ15.length; i++) { dv.setInt16(off, mat.rowScaleQ15[i], true); off += 2; }
  return off;
}

export function parseEngramTrailer(
  bytes: Uint8Array,
  dv: DataView,
  start: number,
  end: number,
  dModel: number,
  numBlocks: number
): { config: UorlEngramConfig; byteLength: number } {
  if (start + 12 > end) throw new Error('engram trailer header truncated');
  const version = dv.getUint32(start, true);
  const dm = dv.getUint32(start + 4, true);
  const nSites = dv.getUint32(start + 8, true);
  if (version !== ENGRAM_VERSION) throw new Error(`engram bad version ${version}`);
  if (dm !== dModel) throw new Error(`engram d_model ${dm} != ${dModel}`);
  if (nSites === 0 || nSites > numBlocks) throw new Error(`engram bad num_sites ${nSites}`);
  let off = start + 12;
  const sites: UorlEngramSiteConfig[] = [];
  for (let si = 0; si < nSites; si++) {
    if (off + 20 > end) throw new Error('engram site header truncated');
    const afterBlock = dv.getUint16(off, true);
    const gateBiasQ8 = dv.getInt16(off + 2, true);
    off += 4;
    const primes = new Uint32Array(4);
    let totalRows = 0;
    for (let h = 0; h < 4; h++) {
      const p = dv.getUint32(off, true);
      off += 4;
      if (!isPrimeU32Local(p)) throw new Error(`engram head ${h} modulus ${p} is not prime`);
      primes[h] = p;
      totalRows += p;
    }
    if (afterBlock >= numBlocks) throw new Error(`engram afterBlock ${afterBlock} >= ${numBlocks}`);
    const rk = readTernaryMatU32(bytes, dv, off, ENGRAM_DIM, dModel);
    off = rk.next;
    const rv = readTernaryMatU32(bytes, dv, off, dModel, ENGRAM_DIM);
    off = rv.next;
    const tblBytes = totalRows * ENGRAM_HEAD_DIM;
    if (off + tblBytes > end) throw new Error('engram tables truncated');
    const tablesI8 = new Int8Array(tblBytes);
    for (let i = 0; i < tblBytes; i++) tablesI8[i] = (bytes[off + i] << 24) >> 24;
    off += tblBytes;
    sites.push({ afterBlock, gateBiasQ8, primes, wK: rk.mat, wV: rv.mat, tablesI8 });
  }
  return { config: { version, dModel: dm, sites }, byteLength: off - start };
}

export function writeEngramTrailer(
  dv: DataView,
  start: number,
  eng: UorlEngramConfig
): number {
  let off = start;
  dv.setUint32(off, eng.version >>> 0, true); off += 4;
  dv.setUint32(off, eng.dModel >>> 0, true); off += 4;
  dv.setUint32(off, eng.sites.length >>> 0, true); off += 4;
  for (const s of eng.sites) {
    dv.setUint16(off, s.afterBlock & 0xffff, true); off += 2;
    dv.setInt16(off, s.gateBiasQ8, true); off += 2;
    for (let h = 0; h < 4; h++) { dv.setUint32(off, s.primes[h] >>> 0, true); off += 4; }
    off = writeTernaryMatU32(dv, off, s.wK);
    off = writeTernaryMatU32(dv, off, s.wV);
    const dst = new Int8Array(dv.buffer, dv.byteOffset + off, s.tablesI8.length);
    dst.set(s.tablesI8);
    off += s.tablesI8.length;
  }
  return off - start;
}

function popcnt32Eng(x: number): number {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

export function engramSiteStepScalar(
  site: UorlEngramSiteConfig,
  carrier: Int32Array,
  normed: Int32Array,
  actPos: Uint32Array,
  actNeg: Uint32Array,
  eBuf: Int8Array,
  t2: number,
  t1: number,
  t0: number
): void {
  const d = carrier.length;
  let rowBase = 0;
  for (let h = 0; h < ENGRAM_HEADS; h++) {
    const pm = site.primes[h] >>> 0;
    const r = engramHashRow(h, t2, t1, t0, pm, 0n);
    const dst = h * ENGRAM_HEAD_DIM;
    if (r !== null) {
      const src = (rowBase + r) * ENGRAM_HEAD_DIM;
      eBuf.set(site.tablesI8.subarray(src, src + ENGRAM_HEAD_DIM), dst);
    } else {
      eBuf.fill(0, dst, dst + ENGRAM_HEAD_DIM);
    }
    rowBase += pm;
  }

  rmsNormQ8Mtp(carrier, normed);
  encodeInt4BitPlaneMtp(normed, actPos, actNeg);

  let dot = 0n;
  for (let j = 0; j < ENGRAM_DIM; j++) {
    const raw = dotCsrInt4RowU32(site.wK, j, actPos, actNeg);
    let q = (BigInt(raw) * BigInt(site.wK.rowScaleQ15[j])) >> 8n;
    if (q > 4096n) q = 4096n;
    else if (q < -4096n) q = -4096n;
    dot += q * BigInt(eBuf[j]);
  }
  let zQ8 = (dot >> 13n) + BigInt(site.gateBiasQ8);
  if (zQ8 > 2048n) zQ8 = 2048n;
  else if (zQ8 < -2048n) zQ8 = -2048n;
  const absZ = zQ8 < 0n ? -zQ8 : zQ8;
  let gateQ10 = 512n + (512n * zQ8) / (256n + absZ);
  if (gateQ10 < 0n) gateQ10 = 0n;
  else if (gateQ10 > 1024n) gateQ10 = 1024n;

  // Exact Z/256Z 8-plane sign-magnitude dot product matching Rust & CUDA
  const ePos = new Uint32Array(8 * 8);
  const eNeg = new Uint32Array(8 * 8);
  for (let j = 0; j < ENGRAM_DIM; j++) {
    const v = eBuf[j];
    if (v === 0) continue;
    const w = j >>> 5;
    const bit = (1 << (j & 31)) >>> 0;
    const mag = v < 0 ? -v : v;
    const arr = v > 0 ? ePos : eNeg;
    for (let p = 0; p < 8; p++) {
      if (((mag >>> p) & 1) !== 0) arr[p * 8 + w] = (arr[p * 8 + w] | bit) >>> 0;
    }
  }
  for (let c = 0; c < d; c++) {
    const off = c * 8;
    let rawV = 0;
    for (let p = 0; p < 8; p++) {
      const pb = p * 8;
      let rp = 0;
      for (let w = 0; w < 8; w++) {
        const wp = site.wV.posU32[off + w];
        const wn = site.wV.negU32[off + w];
        const ap = ePos[pb + w];
        const an = eNeg[pb + w];
        rp += popcnt32Eng(wp & ap) + popcnt32Eng(wn & an) - popcnt32Eng(wp & an) - popcnt32Eng(wn & ap);
      }
      rawV += rp << p;
    }
    const vQ8 = (BigInt(rawV) * BigInt(site.wV.rowScaleQ15[c])) >> 13n;
    const inj = (vQ8 * gateQ10) >> 10n;
    let nc = BigInt(carrier[c]) + inj;
    if (nc > 32767n) nc = 32767n;
    else if (nc < -32767n) nc = -32767n;
    carrier[c] = Number(nc);
  }
}

// ============================================================================
// 11. PILLAR 3 NON-ABELIAN WIGNER-D (`D¹+D²` ON `2I`, `V10_FLAG_WIGNER_D = 1<<19`)
//     AND STAGE 3B `Cl(0,6)` 64-FRAME SELECTOR (`V10_FLAG_STAGE3B_CL06 = 1<<20`)
// ============================================================================

export const WIGNER_D_VERSION = 1;
export const WIGNER_D_W1_ELEMS = 9;
export const WIGNER_D_W2_ELEMS = 25;
export const WIGNER_D_HEADER_BYTES = 16;
export const WIGNER_D_HEAD_BYTES = (WIGNER_D_W1_ELEMS + WIGNER_D_W2_ELEMS) * 2; // 68 B/head
export const WIGNER_D_REL_IDX_LUT_FNV1A64 = 0x0d61_170c_9c16_9f55n;
export const WIGNER_D_REL_IDX_LUT_FNV1A32 = 0x5e91_5ef5;
export const WIGNER_D_D1_Q15_FNV1A64 = 0xd3d6_9d77_a078_1a4dn;
export const WIGNER_D_D2_Q15_FNV1A64 = 0xd708_6c33_e2d5_960dn;

export const STAGE3B_CL06_FRAMES = 64;
export const STAGE3B_CL06_DIM = 16;
export const STAGE3B_CL06_BYTES = STAGE3B_CL06_FRAMES * STAGE3B_CL06_DIM; // 1024 B

export interface UorlWignerDHeadConfig {
  readonly w1Q12: Int16Array; // length 9 (3x3 row-major)
  readonly w2Q12: Int16Array; // length 25 (5x5 row-major)
}

export interface UorlWignerDConfig {
  readonly version: number;
  readonly numBlocks: number;
  readonly numHeads: number;
  readonly flags: number;
  readonly heads: UorlWignerDHeadConfig[]; // length numBlocks * numHeads (block-major, head-minor)
}

export interface UorlStage3BCl06Config {
  readonly wFrameQ8: Int8Array; // length 1024 (64 x 16 row-major)
}

export interface WignerDTables {
  /** `120 × 120` row-major LUT: `relIdxLut[iq * 120 + ik] = idx(q^-1 * k) ∈ 0..119`. */
  readonly relIdxLut: Uint8Array;
  /** `120`-entry inverse map `invTable[g] = idx(g^-1)`. */
  readonly invTable: Uint8Array;
  /** `120 × 3 × 3` row-major Q15 `D¹(g) ∈ SO(3)` (`1080` i32 = `4,320` B LE). */
  readonly d1Q15: Int32Array;
  /** `120 × 5 × 5` row-major Q15 `D²(g) ∈ SO(5)` (`3000` i32 = `12,000` B LE). */
  readonly d2Q15: Int32Array;
}

export function relIdxLutFnv1a64(relIdxLut: Uint8Array): bigint {
  return fnv1a64Bytes(relIdxLut);
}

export function relIdxLutFnv1a32(relIdxLut: Uint8Array): number {
  return fnv1a32Bytes(relIdxLut);
}

export function d1Q15Fnv1a64(d1Q15: Int32Array): bigint {
  const buf = new Uint8Array(d1Q15.length * 4);
  const dv = new DataView(buf.buffer);
  for (let i = 0; i < d1Q15.length; i++) dv.setInt32(i * 4, d1Q15[i], true);
  return fnv1a64Bytes(buf);
}

export function d2Q15Fnv1a64(d2Q15: Int32Array): bigint {
  const buf = new Uint8Array(d2Q15.length * 4);
  const dv = new DataView(buf.buffer);
  for (let i = 0; i < d2Q15.length; i++) dv.setInt32(i * 4, d2Q15[i], true);
  return fnv1a64Bytes(buf);
}

function f64RoundHalfAway(x: number): number {
  return x >= 0 ? Math.floor(x + 0.5) : -Math.floor(-x + 0.5);
}

function f64ToQ15I32(v: number): number {
  const r = f64RoundHalfAway(v * 32768.0);
  return r < -32768 ? -32768 : r > 32768 ? 32768 : r;
}

function roundShiftSymBig(val: bigint, shift: bigint): bigint {
  const half = 1n << (shift - 1n);
  return val >= 0n ? (val + half) >> shift : -((-val + half) >> shift);
}

function sym0Basis3x3(): number[][][] {
  const s2 = 1.0 / Math.sqrt(2.0);
  const s6 = 1.0 / Math.sqrt(6.0);
  return [
    [[0, s2, 0], [s2, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [0, 0, s2], [0, s2, 0]],
    [[-s6, 0, 0], [0, -s6, 0], [0, 0, 2.0 * s6]],
    [[0, 0, s2], [0, 0, 0], [s2, 0, 0]],
    [[s2, 0, 0], [0, -s2, 0], [0, 0, 0]],
  ];
}

function quatToSo3F64(w: number, x: number, y: number, z: number): number[][] {
  return [
    [
      1.0 - 2.0 * (y * y + z * z),
      2.0 * (x * y - w * z),
      2.0 * (x * z + w * y),
    ],
    [
      2.0 * (x * y + w * z),
      1.0 - 2.0 * (x * x + z * z),
      2.0 * (y * z - w * x),
    ],
    [
      2.0 * (x * z - w * y),
      2.0 * (y * z + w * x),
      1.0 - 2.0 * (x * x + y * y),
    ],
  ];
}

function so3ToD2F64(r: number[][], basis: number[][][]): number[][] {
  const d2: number[][] = Array.from({ length: 5 }, () => new Array<number>(5).fill(0));
  const tmp: number[][] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const conj: number[][] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let b = 0; b < 5; b++) {
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        let acc = 0.0;
        for (let k = 0; k < 3; k++) acc += r[i][k] * basis[b][k][j];
        tmp[i][j] = acc;
      }
    }
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        let acc = 0.0;
        for (let k = 0; k < 3; k++) acc += tmp[i][k] * r[j][k];
        conj[i][j] = acc;
      }
    }
    for (let a = 0; a < 5; a++) {
      let tr = 0.0;
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) tr += basis[a][i][j] * conj[i][j];
      }
      d2[a][b] = tr;
    }
  }
  return d2;
}

/**
 * Builds canonical `WignerDTables` aligned to `buildS3PrimaryTables()` / `uor_r4_core::wigner_d::WignerDTables`.
 * Serving contraction uses pure integer `BigInt` math over `d1Q15`/`d2Q15` (zero floats at serve time).
 */
export function buildWignerDTables(): WignerDTables {
  const N = S3_PRIMARY_HOPF_2I_COUNT;
  const zPhiA: [number, number, number, number][] = [];
  const zPhiB: [number, number, number, number][] = [];
  const keyToIdx = new Map<string, number>();

  const push = (
    a: [number, number, number, number],
    b: [number, number, number, number]
  ): void => {
    const key = `${a[0]},${a[1]},${a[2]},${a[3]}|${b[0]},${b[1]},${b[2]},${b[3]}`;
    if (keyToIdx.has(key)) return;
    keyToIdx.set(key, zPhiA.length);
    zPhiA.push(a);
    zPhiB.push(b);
  };

  for (let axis = 0; axis < 4; axis++) {
    for (const s of [1, -1]) {
      const a: [number, number, number, number] = [0, 0, 0, 0];
      a[axis] = s * 2;
      push(a, [0, 0, 0, 0]);
    }
  }
  for (let mask = 0; mask < 16; mask++) {
    push(
      [
        (mask & 1) !== 0 ? -1 : 1,
        (mask & 2) !== 0 ? -1 : 1,
        (mask & 4) !== 0 ? -1 : 1,
        (mask & 8) !== 0 ? -1 : 1,
      ],
      [0, 0, 0, 0]
    );
  }
  for (const perm of EVEN_PERMS_4_2I) {
    for (let sm = 0; sm < 8; sm++) {
      const s0 = (sm & 1) !== 0 ? -1 : 1;
      const s1 = (sm & 2) !== 0 ? -1 : 1;
      const s2 = (sm & 4) !== 0 ? -1 : 1;
      const baseA = [0, s1, -s2, 0];
      const baseB = [s0, 0, s2, 0];
      const a: [number, number, number, number] = [0, 0, 0, 0];
      const b: [number, number, number, number] = [0, 0, 0, 0];
      for (let k = 0; k < 4; k++) {
        a[perm[k]] = baseA[k];
        b[perm[k]] = baseB[k];
      }
      push(a, b);
    }
  }
  if (zPhiA.length !== N) {
    throw new Error(`Expected ${N} 2I elements in buildWignerDTables, got ${zPhiA.length}`);
  }

  const invTable = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    const ca: [number, number, number, number] = [
      zPhiA[i][0], -zPhiA[i][1], -zPhiA[i][2], -zPhiA[i][3],
    ];
    const cb: [number, number, number, number] = [
      zPhiB[i][0], -zPhiB[i][1], -zPhiB[i][2], -zPhiB[i][3],
    ];
    const key = `${ca[0]},${ca[1]},${ca[2]},${ca[3]}|${cb[0]},${cb[1]},${cb[2]},${cb[3]}`;
    const inv = keyToIdx.get(key);
    if (inv === undefined) throw new Error(`2I inverse missing for element ${i}`);
    invTable[i] = inv;
  }

  const relIdxLut = new Uint8Array(N * N);
  for (let q = 0; q < N; q++) {
    const qInv = invTable[q];
    const rowBase = q * N;
    for (let k = 0; k < N; k++) {
      const [ao, bo] = zphiQuatMul2x(zPhiA[qInv], zPhiB[qInv], zPhiA[k], zPhiB[k]);
      const key = `${ao[0]},${ao[1]},${ao[2]},${ao[3]}|${bo[0]},${bo[1]},${bo[2]},${bo[3]}`;
      const rel = keyToIdx.get(key);
      if (rel === undefined) throw new Error(`2I product missing for (${qInv}, ${k})`);
      relIdxLut[rowBase + k] = rel;
    }
  }

  const phiF64 = (1.0 + Math.sqrt(5.0)) * 0.5;
  const basis = sym0Basis3x3();
  const d1Q15 = new Int32Array(N * 9);
  const d2Q15 = new Int32Array(N * 25);
  for (let g = 0; g < N; g++) {
    const w = (zPhiA[g][0] + zPhiB[g][0] * phiF64) * 0.5;
    const x = (zPhiA[g][1] + zPhiB[g][1] * phiF64) * 0.5;
    const y = (zPhiA[g][2] + zPhiB[g][2] * phiF64) * 0.5;
    const z = (zPhiA[g][3] + zPhiB[g][3] * phiF64) * 0.5;
    const r = quatToSo3F64(w, x, y, z);
    const d2 = so3ToD2F64(r, basis);
    const off1 = g * 9;
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) {
        d1Q15[off1 + a * 3 + b] = f64ToQ15I32(r[a][b]);
      }
    }
    const off2 = g * 25;
    for (let a = 0; a < 5; a++) {
      for (let b = 0; b < 5; b++) {
        d2Q15[off2 + a * 5 + b] = f64ToQ15I32(d2[a][b]);
      }
    }
  }

  return { relIdxLut, invTable, d1Q15, d2Q15 };
}

/** Verifies all 4 locked FNV-1a checksums for `WignerDTables`. */
export function verifyWignerDTablesChecksums(tables: WignerDTables): void {
  const r64 = relIdxLutFnv1a64(tables.relIdxLut);
  const r32 = relIdxLutFnv1a32(tables.relIdxLut);
  const d1 = d1Q15Fnv1a64(tables.d1Q15);
  const d2 = d2Q15Fnv1a64(tables.d2Q15);
  if (r64 !== WIGNER_D_REL_IDX_LUT_FNV1A64) {
    throw new Error(
      `WignerD rel_idx_lut FNV-1a64 mismatch: got 0x${r64.toString(16)}, expected 0x${WIGNER_D_REL_IDX_LUT_FNV1A64.toString(16)}`
    );
  }
  if (r32 !== WIGNER_D_REL_IDX_LUT_FNV1A32) {
    throw new Error(
      `WignerD rel_idx_lut FNV-1a32 mismatch: got 0x${r32.toString(16)}, expected 0x${WIGNER_D_REL_IDX_LUT_FNV1A32.toString(16)}`
    );
  }
  if (d1 !== WIGNER_D_D1_Q15_FNV1A64) {
    throw new Error(
      `WignerD d1_q15 FNV-1a64 mismatch: got 0x${d1.toString(16)}, expected 0x${WIGNER_D_D1_Q15_FNV1A64.toString(16)}`
    );
  }
  if (d2 !== WIGNER_D_D2_Q15_FNV1A64) {
    throw new Error(
      `WignerD d2_q15 FNV-1a64 mismatch: got 0x${d2.toString(16)}, expected 0x${WIGNER_D_D2_Q15_FNV1A64.toString(16)}`
    );
  }
}

let cachedWignerDTables: WignerDTables | null = null;

/** Cached canonical `WignerDTables` verified against all 4 locked FNV-1a checksums. */
export function getWignerDTables(): WignerDTables {
  if (!cachedWignerDTables) {
    const built = buildWignerDTables();
    verifyWignerDTablesChecksums(built);
    cachedWignerDTables = built;
  }
  return cachedWignerDTables;
}

/**
 * Pure-integer pre-contraction matching `uor_r4_core::wigner_d::contract_head_table_from_class_q10`.
 * Exact 0-bit-diff invariant when `w1Q12 == 0` and `w2Q12 == 0`.
 */
export function contractHeadTableFromClassQ10(
  tables: WignerDTables,
  classOf: Uint8Array,
  classTableQ10: Int16Array,
  classOff: number,
  w1Q12: Int16Array,
  w2Q12: Int16Array,
  out: Int16Array,
  outOff: number
): void {
  const N = S3_PRIMARY_HOPF_2I_COUNT;
  for (let g = 0; g < N; g++) {
    const baseQ10 = BigInt(classTableQ10[classOff + classOf[g]]);
    let deltaQ27 = 0n;
    const off1 = g * 9;
    for (let i = 0; i < 9; i++) {
      deltaQ27 += BigInt(w1Q12[i]) * BigInt(tables.d1Q15[off1 + i]);
    }
    const off2 = g * 25;
    for (let i = 0; i < 25; i++) {
      deltaQ27 += BigInt(w2Q12[i]) * BigInt(tables.d2Q15[off2 + i]);
    }
    const deltaQ10 = roundShiftSymBig(deltaQ27, 17n);
    const v = baseQ10 + deltaQ10;
    out[outOff + g] = Number(v < -32767n ? -32767n : v > 32767n ? 32767n : v);
  }
}

/** Pre-contracts all `H × 120` Q10 group lookup tables for a single block (zero floats). */
export function contractBlockGroupTablesQ10(
  wd: UorlWignerDConfig,
  blockIdx: number,
  classTableQ10: Int16Array,
  tables: WignerDTables = getWignerDTables(),
  classOf: Uint8Array = getS3PrimaryTables().classOf
): Int16Array {
  const nh = wd.numHeads;
  const out = new Int16Array(nh * S3_PRIMARY_HOPF_2I_COUNT);
  for (let h = 0; h < nh; h++) {
    const hp = wd.heads[blockIdx * nh + h];
    contractHeadTableFromClassQ10(
      tables,
      classOf,
      classTableQ10,
      h * S3_PRIMARY_NUM_2I_CLASSES,
      hp.w1Q12,
      hp.w2Q12,
      out,
      h * S3_PRIMARY_HOPF_2I_COUNT
    );
  }
  return out;
}

export function wignerDTrailerBytes(numBlocks: number, numHeads: number): number {
  return WIGNER_D_HEADER_BYTES + numBlocks * numHeads * WIGNER_D_HEAD_BYTES;
}

export function validateWignerDConfig(
  cfg: UorlWignerDConfig,
  expectedBlocks: number,
  expectedHeads: number
): void {
  if (cfg.version !== WIGNER_D_VERSION) {
    throw new Error(
      `UORL v10 wigner_d unsupported version ${cfg.version} (expected ${WIGNER_D_VERSION})`
    );
  }
  if (cfg.flags !== 0) {
    throw new Error(`UORL v10 wigner_d unknown flags 0x${(cfg.flags >>> 0).toString(16)}`);
  }
  if (expectedBlocks < 1 || expectedHeads < 1) {
    throw new Error('UORL v10 wigner_d requires num_blocks >= 1 and num_heads >= 1');
  }
  if (cfg.numBlocks !== expectedBlocks) {
    throw new Error(
      `UORL v10 wigner_d num_blocks ${cfg.numBlocks} != expected ${expectedBlocks}`
    );
  }
  if (cfg.numHeads !== expectedHeads) {
    throw new Error(
      `UORL v10 wigner_d num_heads ${cfg.numHeads} != expected ${expectedHeads}`
    );
  }
  const wantHeads = expectedBlocks * expectedHeads;
  if (cfg.heads.length !== wantHeads) {
    throw new Error(
      `UORL v10 wigner_d heads len ${cfg.heads.length} != expected ${wantHeads}`
    );
  }
  for (let i = 0; i < wantHeads; i++) {
    const hp = cfg.heads[i];
    if (hp.w1Q12.length !== WIGNER_D_W1_ELEMS || hp.w2Q12.length !== WIGNER_D_W2_ELEMS) {
      throw new Error(`UORL v10 wigner_d head ${i}: invalid w1/w2 length`);
    }
    for (let j = 0; j < WIGNER_D_W1_ELEMS; j++) {
      if (hp.w1Q12[j] === -32768) {
        throw new Error(`UORL v10 wigner_d head ${i}: w1_q12[${j}] = -32768 out of [-32767, 32767]`);
      }
    }
    for (let j = 0; j < WIGNER_D_W2_ELEMS; j++) {
      if (hp.w2Q12[j] === -32768) {
        throw new Error(`UORL v10 wigner_d head ${i}: w2_q12[${j}] = -32768 out of [-32767, 32767]`);
      }
    }
  }
}

export function parseWignerDTrailer(
  dv: DataView,
  offset: number,
  byteLength: number,
  expectedBlocks: number,
  expectedHeads: number
): UorlWignerDConfig {
  const need = wignerDTrailerBytes(expectedBlocks, expectedHeads);
  if (byteLength !== need || offset + need > dv.byteLength) {
    throw new Error(
      `UORL v10 wigner_d trailer len ${byteLength} != expected ${need}`
    );
  }
  const version = dv.getUint32(offset + 0, true);
  const numBlocks = dv.getUint32(offset + 4, true);
  const numHeads = dv.getUint32(offset + 8, true);
  const flags = dv.getUint32(offset + 12, true);
  let pos = offset + WIGNER_D_HEADER_BYTES;
  const total = expectedBlocks * expectedHeads;
  const heads: UorlWignerDHeadConfig[] = [];
  for (let i = 0; i < total; i++) {
    const w1Q12 = new Int16Array(WIGNER_D_W1_ELEMS);
    for (let j = 0; j < WIGNER_D_W1_ELEMS; j++) {
      w1Q12[j] = dv.getInt16(pos, true);
      pos += 2;
    }
    const w2Q12 = new Int16Array(WIGNER_D_W2_ELEMS);
    for (let j = 0; j < WIGNER_D_W2_ELEMS; j++) {
      w2Q12[j] = dv.getInt16(pos, true);
      pos += 2;
    }
    heads.push({ w1Q12, w2Q12 });
  }
  const cfg: UorlWignerDConfig = { version, numBlocks, numHeads, flags, heads };
  validateWignerDConfig(cfg, expectedBlocks, expectedHeads);
  return cfg;
}

export function writeWignerDTrailer(
  dv: DataView,
  offset: number,
  cfg: UorlWignerDConfig,
  expectedBlocks: number,
  expectedHeads: number
): number {
  validateWignerDConfig(cfg, expectedBlocks, expectedHeads);
  dv.setUint32(offset + 0, cfg.version >>> 0, true);
  dv.setUint32(offset + 4, cfg.numBlocks >>> 0, true);
  dv.setUint32(offset + 8, cfg.numHeads >>> 0, true);
  dv.setUint32(offset + 12, cfg.flags >>> 0, true);
  let pos = offset + WIGNER_D_HEADER_BYTES;
  for (const hp of cfg.heads) {
    for (let j = 0; j < WIGNER_D_W1_ELEMS; j++) {
      dv.setInt16(pos, hp.w1Q12[j], true);
      pos += 2;
    }
    for (let j = 0; j < WIGNER_D_W2_ELEMS; j++) {
      dv.setInt16(pos, hp.w2Q12[j], true);
      pos += 2;
    }
  }
  return pos - offset;
}

export function validateStage3BCl06Config(cfg: UorlStage3BCl06Config): void {
  if (cfg.wFrameQ8.length !== STAGE3B_CL06_BYTES) {
    throw new Error(
      `Stage3BCl06FrameSelector len ${cfg.wFrameQ8.length} != expected ${STAGE3B_CL06_BYTES}`
    );
  }
}

export function parseStage3BCl06Trailer(
  bytes: Uint8Array,
  offset: number,
  byteLength: number
): UorlStage3BCl06Config {
  if (byteLength !== STAGE3B_CL06_BYTES || offset + STAGE3B_CL06_BYTES > bytes.byteLength) {
    throw new Error(
      `Stage3BCl06FrameSelector len ${byteLength} != expected ${STAGE3B_CL06_BYTES}`
    );
  }
  const wFrameQ8 = new Int8Array(STAGE3B_CL06_BYTES);
  for (let i = 0; i < STAGE3B_CL06_BYTES; i++) {
    wFrameQ8[i] = (bytes[offset + i] << 24) >> 24;
  }
  return { wFrameQ8 };
}

export function writeStage3BCl06Trailer(
  bytes: Uint8Array,
  offset: number,
  cfg: UorlStage3BCl06Config
): number {
  validateStage3BCl06Config(cfg);
  for (let i = 0; i < STAGE3B_CL06_BYTES; i++) {
    bytes[offset + i] = cfg.wFrameQ8[i] & 0xff;
  }
  return STAGE3B_CL06_BYTES;
}

// ============================================================================
// Cl+(0,6) 64-element signed-permutation group (exact mirror of v9.rs::Cl06Group)
// ============================================================================

export interface Cl06GroupTables {
  /** `[64][8]` row-major permutation table. */
  readonly perm: Uint8Array;
  /** `[64][8]` row-major sign table (`+1` or `-1`). */
  readonly sign: Int8Array;
  /** `[64][64]` row-major composition table. */
  readonly compose: Uint8Array;
  /** `[64]` exact inverse map (`compose[a*64 + inverse[a]] === 0`). */
  readonly inverse: Uint8Array;
}

const FANO_LINES_CL06: readonly (readonly [number, number, number])[] = [
  [1, 2, 3],
  [1, 4, 5],
  [1, 7, 6],
  [2, 4, 6],
  [2, 5, 7],
  [3, 4, 7],
  [3, 6, 5],
];

function octonionBasisProduct(i: number, j: number): [number, number] {
  if (i === 0) return [1, j];
  if (j === 0) return [1, i];
  if (i === j) return [-1, 0];
  for (const [a, b, c] of FANO_LINES_CL06) {
    if (i === a && j === b) return [1, c];
    if (i === b && j === c) return [1, a];
    if (i === c && j === a) return [1, b];
    if (i === b && j === a) return [-1, c];
    if (i === c && j === b) return [-1, a];
    if (i === a && j === c) return [-1, b];
  }
  return [1, 0];
}

function buildCl06GroupTables(): Cl06GroupTables {
  const perm = new Uint8Array(64 * 8);
  const sign = new Int8Array(64 * 8);
  const compose = new Uint8Array(64 * 64);
  const inverse = new Uint8Array(64);

  const composePS = (
    pa: number[], sa: number[], pb: number[], sb: number[]
  ): [number[], number[]] => {
    const po = new Array<number>(8);
    const so = new Array<number>(8);
    for (let j = 0; j < 8; j++) {
      const mid = pb[j];
      po[j] = pa[mid];
      so[j] = sa[mid] * sb[j];
    }
    return [po, so];
  };

  const leftP: number[][] = Array.from({ length: 7 }, () => new Array<number>(8).fill(0));
  const leftS: number[][] = Array.from({ length: 7 }, () => new Array<number>(8).fill(1));
  for (let k = 1; k <= 6; k++) {
    for (let j = 0; j < 8; j++) {
      const [s, idx] = octonionBasisProduct(k, j);
      leftP[k][j] = idx;
      leftS[k][j] = s;
    }
  }

  const genP: number[][] = [ [0, 1, 2, 3, 4, 5, 6, 7] ];
  const genS: number[][] = [ [1, 1, 1, 1, 1, 1, 1, 1] ];
  for (let i = 1; i <= 6; i++) {
    for (let j = i + 1; j <= 6; j++) {
      const [bp, bs] = composePS(leftP[i], leftS[i], leftP[j], leftS[j]);
      genP.push(bp);
      genS.push(bs);
    }
  }

  const findFrame = (p: number[], s: number[], n: number): number => {
    for (let idx = 0; idx < n; idx++) {
      const base = idx * 8;
      let match = true;
      for (let j = 0; j < 8; j++) {
        if (perm[base + j] !== p[j] || sign[base + j] !== s[j]) {
          match = false;
          break;
        }
      }
      if (match) return idx;
    }
    return -1;
  };

  let count = 0;
  for (let g = 0; g < 16; g++) {
    if (findFrame(genP[g], genS[g], count) >= 0) {
      throw new Error(`Duplicate Cl+(0,6) bivector generator at slot ${g}`);
    }
    for (let j = 0; j < 8; j++) {
      perm[count * 8 + j] = genP[g][j];
      sign[count * 8 + j] = genS[g][j];
    }
    count++;
  }

  let head = 0;
  while (head < count) {
    const bp: number[] = [];
    const bs: number[] = [];
    for (let j = 0; j < 8; j++) {
      bp.push(perm[head * 8 + j]);
      bs.push(sign[head * 8 + j]);
    }
    for (let g = 1; g < 16; g++) {
      const [np, ns] = composePS(genP[g], genS[g], bp, bs);
      if (findFrame(np, ns, count) < 0) {
        if (count >= 64) {
          throw new Error('Cl+(0,6) even subgroup closure exceeded 64 elements');
        }
        for (let j = 0; j < 8; j++) {
          perm[count * 8 + j] = np[j];
          sign[count * 8 + j] = ns[j];
        }
        count++;
      }
    }
    head++;
  }
  if (count !== 64) {
    throw new Error(`Cl+(0,6) even subgroup expected 64 frames, got ${count}`);
  }

  const getPS = (a: number): [number[], number[]] => {
    const p: number[] = [];
    const s: number[] = [];
    for (let j = 0; j < 8; j++) {
      p.push(perm[a * 8 + j]);
      s.push(sign[a * 8 + j]);
    }
    return [p, s];
  };

  for (let a = 0; a < 64; a++) {
    const [pa, sa] = getPS(a);
    for (let b = 0; b < 64; b++) {
      const [pb, sb] = getPS(b);
      const [cp, cs] = composePS(pa, sa, pb, sb);
      const found = findFrame(cp, cs, 64);
      if (found < 0) throw new Error(`Cl+(0,6) composition missing for (${a}, ${b})`);
      compose[a * 64 + b] = found;
    }
    const invP = new Array<number>(8);
    const invS = new Array<number>(8);
    for (let j = 0; j < 8; j++) {
      const dst = pa[j];
      invP[dst] = j;
      invS[dst] = sa[j];
    }
    const invFound = findFrame(invP, invS, 64);
    if (invFound < 0) throw new Error(`Cl+(0,6) inverse missing for ${a}`);
    inverse[a] = invFound;
  }

  return { perm, sign, compose, inverse };
}

let cachedCl06Group: Cl06GroupTables | null = null;

export function getCl06GroupTables(): Cl06GroupTables {
  if (!cachedCl06Group) {
    cachedCl06Group = buildCl06GroupTables();
  }
  return cachedCl06Group;
}

/** Exact pure-integer mirror of `uor_r4_core::stage3::apply_cl06_vec_fwd_i32`. */
export function applyCl06VecFwdI32(
  x: Int32Array,
  sym: number,
  out: Int32Array,
  grp: Cl06GroupTables = getCl06GroupTables()
): void {
  if (x.length !== out.length || x.length % 8 !== 0) {
    throw new Error(`Cl(0,6) fwd requires equal lengths divisible by 8 (got ${x.length}, ${out.length})`);
  }
  if (sym < 0 || sym >= STAGE3B_CL06_FRAMES) {
    throw new Error(`Cl(0,6) frame index ${sym} out of range 0..63`);
  }
  const base = sym * 8;
  const slices = x.length >>> 3;
  for (let sl = 0; sl < slices; sl++) {
    const off = sl << 3;
    for (let c = 0; c < 8; c++) {
      const v = x[off + grp.perm[base + c]];
      out[off + c] = grp.sign[base + c] >= 0 ? v : -v;
    }
  }
}

/** Exact pure-integer mirror of `uor_r4_core::stage3::apply_cl06_vec_inv_i32`. */
export function applyCl06VecInvI32(
  x: Int32Array,
  sym: number,
  out: Int32Array,
  grp: Cl06GroupTables = getCl06GroupTables()
): void {
  if (sym < 0 || sym >= STAGE3B_CL06_FRAMES) {
    throw new Error(`Cl(0,6) frame index ${sym} out of range 0..63`);
  }
  applyCl06VecFwdI32(x, grp.inverse[sym], out, grp);
}

/**
 * Exact pure-integer argmax frame selector matching `Stage3BCl06FrameSelector::select_cl06_frame_exact`.
 * Strict `>` tie-break guarantees `zeros()` selects identity frame `0`.
 */
export function selectCl06FrameExact(wFrameQ8: Int8Array, xChunk: Int32Array): number {
  if (xChunk.length < STAGE3B_CL06_DIM) {
    throw new Error(`xChunk len ${xChunk.length} < ${STAGE3B_CL06_DIM}`);
  }
  let bestF = 0;
  let bestDot = -(1n << 63n);
  for (let f = 0; f < STAGE3B_CL06_FRAMES; f++) {
    const base = f * STAGE3B_CL06_DIM;
    let acc = 0n;
    for (let i = 0; i < STAGE3B_CL06_DIM; i++) {
      acc += BigInt(wFrameQ8[base + i]) * BigInt(xChunk[i]);
    }
    if (acc > bestDot) {
      bestDot = acc;
      bestF = f;
    }
  }
  return bestF;
}
