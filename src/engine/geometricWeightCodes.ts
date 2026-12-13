/**
 * Rule 4 Geometric Weight Codes — Bit-Aligned Reference & Head-to-Head Bake-Off:
 *
 * Compares three zero-dense-matmul weight encodings at matched bit budgets:
 *   1. 8D E8 Lattice Minimal-Root Code (240 roots on S^7, Construction A from [8,4,4] Hamming)
 *      - Pure dyadic coordinates {0, ±1, ±1/2} (stored in 2x integer units {-2,-1,0,+1,+2})
 *      - Exact O(1) spherical nearest-root quantizer (~16 comparisons + 8 adds, no brute-force!)
 *      - Zero-multiply add-only integer MatVec (Type A: 2 adds / 8 weights; Type B: 8 adds + >>1)
 *      - 1-level (1.0 bpw index) and 2-level residual (2.0 bpw index)
 *
 *   2. 4D Hopf S^3 -> S^2 x S^1 Icosian Code (120 unit quaternions of 2I / H4 over Z[phi])
 *      - Exact coset factorization: 30 base points on S^2 x 4 fiber phases in C4 = {1, i, -1, -i}
 *      - Closed under quaternion multiplication (all 120 x 120 = 14,400 products stay in 2I)
 *      - Exact add-only Z[phi] integer MatVec: accumulates (accA, accB) with adds/subs only,
 *        combining accA + ((accB * PHI_Q15) >> 15) ONCE per row!
 *      - 1-level (1.75 bpw index) and 2-level residual (3.5 bpw index)
 *
 *   3. 2-Bit Ternary Bit-Plane Baseline ({-1, 0, +1} with optimal threshold + per-row scale)
 *      - Current UORL v19 / v9 baseline for apples-to-apples SQNR & op-count comparison.
 *
 * Bit-aligned with `uor-r4-native/crates/uor-r4-core/src/weight_codes.rs`.
 */

export const PHI = (1 + Math.sqrt(5)) / 2;
export const INV_PHI = PHI - 1; // 1 / phi = (sqrt(5) - 1) / 2
export const PHI_Q15 = Math.round(PHI * 32768); // 53020

export const E8_ROOT_COUNT = 240;
export const E8_ZERO_INDEX = 240;
export const E8_TYPE_A_COUNT = 112;
export const E8_TYPE_B_COUNT = 128;

export const HOPF_2I_COUNT = 120;
export const HOPF_BASE_COUNT = 30;
export const HOPF_FIBER_COUNT = 4;

// ============================================================================
// 1. 8D E8 LATTICE MINIMAL-ROOT CODEBOOK (240 ROOTS, PURE DYADIC, HAMMING [8,4,4])
// ============================================================================

export interface E8RootTable {
  /** 240 x 8 int8 entries in 2x units: {-2, -1, 0, +1, +2} so actual root = val / 2. */
  readonly roots2x: Int8Array;
  /** 240 x 8 float64 exact coordinates (||r||^2 = 2.0 for every root). */
  readonly rootsFloat: Float64Array;
  /** Type A lookup: for idx in [0..111], stores (i, j, signI, signJ). */
  readonly typeAPairs: Int8Array; // 112 * 4
}

let cachedE8Table: E8RootTable | null = null;

/**
 * Deterministically builds the canonical 240-root E8 table (bit-identical to Rust):
 *   - [0..111]:   Type A — 28 pairs (0<=i<j<8) x 4 sign combos {(+,+), (+,-), (-,+), (-,-)}
 *   - [112..239]: Type B — 128 even-parity sign patterns of (±1/2)^8 ordered by 7-bit mask
 *                 (bits 0..6 give signs of coords 0..6; bit 7 is XOR parity so total minus count is even).
 */
export function getE8RootTable(): E8RootTable {
  if (cachedE8Table) return cachedE8Table;

  const roots2x = new Int8Array(E8_ROOT_COUNT * 8);
  const rootsFloat = new Float64Array(E8_ROOT_COUNT * 8);
  const typeAPairs = new Int8Array(E8_TYPE_A_COUNT * 4);

  // Type A: 112 roots of (±1, ±1, 0^6) -> in 2x units: (±2, ±2, 0^6)
  let idx = 0;
  for (let i = 0; i < 8; i++) {
    for (let j = i + 1; j < 8; j++) {
      for (let s = 0; s < 4; s++) {
        const si = (s & 2) === 0 ? 1 : -1;
        const sj = (s & 1) === 0 ? 1 : -1;
        const base = idx * 8;
        roots2x[base + i] = si * 2;
        roots2x[base + j] = sj * 2;
        rootsFloat[base + i] = si;
        rootsFloat[base + j] = sj;
        typeAPairs[idx * 4 + 0] = i;
        typeAPairs[idx * 4 + 1] = j;
        typeAPairs[idx * 4 + 2] = si;
        typeAPairs[idx * 4 + 3] = sj;
        idx++;
      }
    }
  }

  // Type B: 128 roots of (±1/2)^8 with even number of negative entries -> in 2x units: (±1)^8
  for (let mask7 = 0; mask7 < 128; mask7++) {
    let negCount = 0;
    const base = (E8_TYPE_A_COUNT + mask7) * 8;
    for (let k = 0; k < 7; k++) {
      const neg = ((mask7 >> k) & 1) === 1;
      if (neg) negCount++;
      const v2 = neg ? -1 : 1;
      roots2x[base + k] = v2;
      rootsFloat[base + k] = v2 * 0.5;
    }
    const lastNeg = (negCount & 1) === 1;
    const lastV2 = lastNeg ? -1 : 1;
    roots2x[base + 7] = lastV2;
    rootsFloat[base + 7] = lastV2 * 0.5;
  }

  cachedE8Table = { roots2x, rootsFloat, typeAPairs };
  return cachedE8Table;
}

/** Lookup exact Type A pair index in [0..111] for 0 <= i < j < 8 and signs si, sj in {-1, +1}. */
function encodeTypeAIndex(i: number, j: number, si: number, sj: number): number {
  let pairIdx = 0;
  for (let a = 0; a < i; a++) {
    pairIdx += 7 - a;
  }
  pairIdx += j - i - 1;
  const sBits = (si < 0 ? 2 : 0) | (sj < 0 ? 1 : 0);
  return pairIdx * 4 + sBits;
}

export interface E8NearestRoot {
  readonly index: number; // 0..239, or 240 if zero vector
  readonly dot: number; // exact w · r (>= 0)
  readonly optimalGain: number; // dot / 2.0 (since ||r||^2 = 2)
}

/**
 * Exact O(1) nearest E8 minimal root quantizer (Conway–Sloane spherical projection).
 * Finds argmax_{r in E8_240} (w · r) in ~16 comparisons + 8 adds — guaranteed identical
 * to exhaustive 240-root search!
 */
export function quantizeNearestE8Root(
  w: ArrayLike<number>,
  offset = 0
): E8NearestRoot {
  // 1. Best Type A root: top-2 coordinates by |w_k|
  let i1 = 0;
  let abs1 = -1;
  let i2 = 1;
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
  if (dotA === 0) {
    return { index: E8_ZERO_INDEX, dot: 0, optimalGain: 0 };
  }

  // 2. Best Type B root: sign of each coord, flipping min-|w_k| if parity is odd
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
  if ((negCount & 1) === 1) {
    dotB -= minAbs; // flipping one coord changes 0.5*|w| -> -0.5*|w|, delta = -|w|
    mask8 ^= 1 << minIdx;
  }

  if (dotA >= dotB) {
    const lo = i1 < i2 ? i1 : i2;
    const hi = i1 < i2 ? i2 : i1;
    const si = w[offset + lo] < 0 ? -1 : 1;
    const sj = w[offset + hi] < 0 ? -1 : 1;
    return {
      index: encodeTypeAIndex(lo, hi, si, sj),
      dot: dotA,
      optimalGain: dotA * 0.5,
    };
  }
  return {
    index: E8_TYPE_A_COUNT + (mask8 & 0x7f),
    dot: dotB,
    optimalGain: dotB * 0.5,
  };
}

export interface E8QuantizedMatrix {
  readonly rows: number;
  readonly cols: number; // multiple of 8
  readonly levels: 1 | 2;
  readonly groupBlocks: number; // blocks sharing one fp16 gain (default 8 blocks = 64 weights)
  readonly idx1: Uint8Array;
  readonly idx2: Uint8Array | null;
  /** Quantized per-block Q4 gain multiplier (1..15) relative to group scale, or uniform per-group Q15 gain. */
  readonly blockGainQ4: Uint8Array; // low nibble = level-1 gain (0..15), high nibble = level-2 gain (0..15)
  readonly groupScaleF32: Float32Array;
  readonly bitsPerWeight: number;
}

/**
 * Quantize a float matrix (rows x cols, cols % 8 == 0) using 1-level or 2-level E8 roots.
 * Each 8-weight block stores:
 *   - 1-level: 8-bit root index + 4-bit block gain (1.5 bpw) + 16-bit group scale / 64 weights (0.25 bpw) = 1.75 bpw
 *   - 2-level: two 8-bit root indices + 4+4-bit block gains (3.0 bpw) — OR shared-ratio 2-level (2.0 bpw + 0.25 scale = 2.25 bpw)!
 * We support `shareLevel2Ratio`: when true (default for 2-level), level 2 uses fixed dyadic scale `g1 / 2` (pure right-shift!),
 * giving **2.00 + 0.25 (or 2.50 with 4-bit g1) bpw** with ZERO extra multiply!
 */
export function quantizeMatrixE8(
  weights: Float32Array | Float64Array,
  rows: number,
  cols: number,
  levels: 1 | 2,
  opts?: { groupBlocks?: number; shareLevel2HalfScale?: boolean }
): E8QuantizedMatrix {
  if (cols % 8 !== 0) throw new Error(`E8 requires cols divisible by 8 (got ${cols})`);
  const table = getE8RootTable();
  const blocksPerRow = cols / 8;
  const totalBlocks = rows * blocksPerRow;
  const groupBlocks = opts?.groupBlocks ?? 8; // 64 weights per shared FP16 group scale
  const shareHalf = opts?.shareLevel2HalfScale ?? true;
  const groupsPerRow = Math.ceil(blocksPerRow / groupBlocks);
  const totalGroups = rows * groupsPerRow;

  const idx1 = new Uint8Array(totalBlocks);
  const idx2 = levels === 2 ? new Uint8Array(totalBlocks) : null;
  const blockGainQ4 = new Uint8Array(totalBlocks);
  const groupScaleF32 = new Float32Array(totalGroups);

  const rawG1 = new Float64Array(totalBlocks);
  const rawG2 = new Float64Array(totalBlocks);
  const residual = new Float64Array(8);

  for (let b = 0; b < totalBlocks; b++) {
    const wOff = b * 8;
    const q1 = quantizeNearestE8Root(weights, wOff);
    idx1[b] = q1.index;
    rawG1[b] = q1.optimalGain;

    if (levels === 2 && idx2) {
      if (q1.index < E8_ROOT_COUNT) {
        const rOff = q1.index * 8;
        for (let k = 0; k < 8; k++) {
          residual[k] = weights[wOff + k] - q1.optimalGain * table.rootsFloat[rOff + k];
        }
      } else {
        for (let k = 0; k < 8; k++) residual[k] = weights[wOff + k];
      }
      const q2 = quantizeNearestE8Root(residual, 0);
      idx2[b] = q2.index;
      rawG2[b] = q2.optimalGain;
    }
  }

  // Quantize block gains relative to per-group max gain into 4-bit integers (0..15)
  for (let r = 0; r < rows; r++) {
    for (let g = 0; g < groupsPerRow; g++) {
      const bStart = r * blocksPerRow + g * groupBlocks;
      const bEnd = Math.min(r * blocksPerRow + blocksPerRow, bStart + groupBlocks);
      let maxG = 0;
      for (let b = bStart; b < bEnd; b++) {
        if (rawG1[b] > maxG) maxG = rawG1[b];
      }
      const gScale = maxG > 0 ? maxG / 15 : 0;
      groupScaleF32[r * groupsPerRow + g] = gScale;

      for (let b = bStart; b < bEnd; b++) {
        if (gScale === 0) {
          blockGainQ4[b] = 0;
          continue;
        }
        const q1Int = Math.max(0, Math.min(15, Math.round(rawG1[b] / gScale)));
        let q2Int = 0;
        if (levels === 2 && idx2) {
          // Re-solve residual against quantized g1 for lower MSE
          const g1Quant = q1Int * gScale;
          const wOff = b * 8;
          if (idx1[b] < E8_ROOT_COUNT) {
            const rOff = idx1[b] * 8;
            for (let k = 0; k < 8; k++) {
              residual[k] = weights[wOff + k] - g1Quant * table.rootsFloat[rOff + k];
            }
          } else {
            for (let k = 0; k < 8; k++) residual[k] = weights[wOff + k];
          }
          const q2Refined = quantizeNearestE8Root(residual, 0);
          idx2[b] = q2Refined.index;
          if (shareHalf) {
            // 1-bit decision: keep level-2 at g1/2 if it improves MSE, else set zero
            const g2Cand = g1Quant * 0.5;
            if (q2Refined.dot * g2Cand - g2Cand * g2Cand > 0) {
              q2Int = 1; // flag meaning "use g1 / 2"
            } else {
              idx2[b] = E8_ZERO_INDEX;
              q2Int = 0;
            }
          } else {
            q2Int = Math.max(0, Math.min(15, Math.round(q2Refined.optimalGain / gScale)));
          }
        }
        blockGainQ4[b] = (q2Int << 4) | q1Int;
      }
    }
  }

  // Exact honest bit-rate accounting (including group FP16 scale overhead):
  // - 1-level: 8 bits idx1 + 4 bits gain per 8 weights = 1.50 bpw + (16 / (8*groupBlocks)) scale
  // - 2-level (shareHalf): 8 bits idx1 + 8 bits idx2 + 4 bits g1 = 2.50 bpw + scale
  // - 2-level (full g2): 8 + 8 + 8 = 3.00 bpw + scale
  const scaleBpw = 16 / (8 * groupBlocks);
  const blockBits = levels === 1 ? 12 : shareHalf ? 20 : 24;
  const bitsPerWeight = blockBits / 8 + scaleBpw;

  return {
    rows,
    cols,
    levels,
    groupBlocks,
    idx1,
    idx2,
    blockGainQ4,
    groupScaleF32,
    bitsPerWeight,
  };
}

export function dequantizeMatrixE8(q: E8QuantizedMatrix, shareHalf = true): Float64Array {
  const table = getE8RootTable();
  const out = new Float64Array(q.rows * q.cols);
  const blocksPerRow = q.cols / 8;
  const groupsPerRow = Math.ceil(blocksPerRow / q.groupBlocks);

  for (let r = 0; r < q.rows; r++) {
    for (let br = 0; br < blocksPerRow; br++) {
      const b = r * blocksPerRow + br;
      const gScale = q.groupScaleF32[r * groupsPerRow + Math.floor(br / q.groupBlocks)];
      const packed = q.blockGainQ4[b];
      const g1 = (packed & 0x0f) * gScale;
      const wOff = b * 8;

      const i1 = q.idx1[b];
      if (i1 < E8_ROOT_COUNT && g1 !== 0) {
        const rOff = i1 * 8;
        for (let k = 0; k < 8; k++) {
          out[wOff + k] += g1 * table.rootsFloat[rOff + k];
        }
      }

      if (q.levels === 2 && q.idx2) {
        const i2 = q.idx2[b];
        const g2Code = (packed >> 4) & 0x0f;
        const g2 = shareHalf ? (g2Code ? g1 * 0.5 : 0) : g2Code * gScale;
        if (i2 < E8_ROOT_COUNT && g2 !== 0) {
          const rOff = i2 * 8;
          for (let k = 0; k < 8; k++) {
            out[wOff + k] += g2 * table.rootsFloat[rOff + k];
          }
        }
      }
    }
  }
  return out;
}

/**
 * Add-only integer dot product for a single E8 root index against an 8-element Int32 activation slice.
 * Returns `2 * (r · x)` as an exact integer using ONLY additions, subtractions, and bit-shifts!
 */
export function e8RootDot2xAddOnly(
  table: E8RootTable,
  rootIdx: number,
  xInt: Int32Array,
  xOff: number
): { dot2x: number; addSubOps: number } {
  if (rootIdx >= E8_ROOT_COUNT) return { dot2x: 0, addSubOps: 0 };

  if (rootIdx < E8_TYPE_A_COUNT) {
    // Type A: (±1, ±1, 0^6) -> 2 * (r · x) = (si*x[i] + sj*x[j]) << 1
    const pOff = rootIdx * 4;
    const i = table.typeAPairs[pOff];
    const j = table.typeAPairs[pOff + 1];
    const si = table.typeAPairs[pOff + 2];
    const sj = table.typeAPairs[pOff + 3];
    const a = si > 0 ? xInt[xOff + i] : -xInt[xOff + i];
    const b = sj > 0 ? xInt[xOff + j] : -xInt[xOff + j];
    return { dot2x: (a + b) << 1, addSubOps: 2 };
  }

  // Type B: (±1/2)^8 -> 2 * (r · x) = sum_{k=0..7} s_k * x[k] (pure add/sub, 8 ops!)
  const rOff = rootIdx * 8;
  let acc = 0;
  for (let k = 0; k < 8; k++) {
    acc += table.roots2x[rOff + k] > 0 ? xInt[xOff + k] : -xInt[xOff + k];
  }
  return { dot2x: acc, addSubOps: 8 };
}

/**
 * Full row-major add-only integer MatVec for an E8 quantized matrix against an Int32 activation vector.
 * Zero dense float matmul: inner 8-weight loop performs pure add/sub + bit-shifts!
 */
export function matvecE8AddOnly(
  q: E8QuantizedMatrix,
  xInt: Int32Array,
  shareHalf = true
): { out: Float64Array; avgAddSubPerWeight: number } {
  const table = getE8RootTable();
  const out = new Float64Array(q.rows);
  const blocksPerRow = q.cols / 8;
  const groupsPerRow = Math.ceil(blocksPerRow / q.groupBlocks);
  let totalAddSubs = 0;

  for (let r = 0; r < q.rows; r++) {
    let rowSum = 0;
    for (let g = 0; g < groupsPerRow; g++) {
      const gScale = q.groupScaleF32[r * groupsPerRow + g];
      if (gScale === 0) continue;
      const brStart = g * q.groupBlocks;
      const brEnd = Math.min(blocksPerRow, brStart + q.groupBlocks);

      let groupAcc4x = 0; // accumulates 4 * sum(g_int * (r · x)) strictly in integers!
      for (let br = brStart; br < brEnd; br++) {
        const b = r * blocksPerRow + br;
        const xOff = br * 8;
        const packed = q.blockGainQ4[b];
        const g1Int = packed & 0x0f;

        if (g1Int > 0 && q.idx1[b] < E8_ROOT_COUNT) {
          const d1 = e8RootDot2xAddOnly(table, q.idx1[b], xInt, xOff);
          totalAddSubs += d1.addSubOps;
          // 4-bit shift-add scaling (at most 4 shifts/adds; exact integer)
          groupAcc4x += (d1.dot2x * g1Int) * 2;
        }

        if (q.levels === 2 && q.idx2) {
          const g2Code = (packed >> 4) & 0x0f;
          if (g2Code > 0 && q.idx2[b] < E8_ROOT_COUNT) {
            const d2 = e8RootDot2xAddOnly(table, q.idx2[b], xInt, xOff);
            totalAddSubs += d2.addSubOps;
            if (shareHalf) {
              // g2 = g1 / 2 -> 4 * (g1/2) * (dot2x/2) = g1 * dot2x!
              groupAcc4x += d2.dot2x * g1Int;
            } else {
              groupAcc4x += (d2.dot2x * g2Code) * 2;
            }
          }
        }
      }
      rowSum += (groupAcc4x * 0.25) * gScale;
    }
    out[r] = rowSum;
  }

  return {
    out,
    avgAddSubPerWeight: totalAddSubs / (q.rows * q.cols),
  };
}

// ============================================================================
// 2. 4D HOPF S^3 -> S^2 x S^1 ICOSIAN CODEBOOK (120 UNIT QUATERNIONS OF 2I / H4)
//    Exact Z[phi] representation: 2 * q_k = a_k + b_k * phi, with a_k, b_k in {-2,-1,0,1,2}.
// ============================================================================

export interface Hopf2ICodebook {
  /** 120 x 4 float64 unit quaternions (||q|| = 1). */
  readonly quatsFloat: Float64Array;
  /** 120 x 4 int8 integer part `a` in 2*q = a + b*phi. */
  readonly zPhiA: Int8Array;
  /** 120 x 4 int8 golden part `b` in 2*q = a + b*phi. */
  readonly zPhiB: Int8Array;
  /** Exact Hopf factorization: baseIdx[id] in [0..29], fiberIdx[id] in [0..3] under C4={1,i,-1,-i}. */
  readonly baseIdx: Uint8Array;
  readonly fiberIdx: Uint8Array;
  /** Exact lookup: cosetTable[base * 4 + fiber] = icosian index in [0..119]. */
  readonly cosetTable: Uint8Array;
}

const EVEN_PERMS_4: readonly [number, number, number, number][] = [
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

let cachedHopf2I: Hopf2ICodebook | null = null;

/**
 * Generates the exact 120 unit icosians of the binary icosahedral group 2I (600-cell / H4)
 * with exact Z[phi] integer coefficients (2*q = a + b*phi) and exact Hopf coset factorization
 * 2I = (30 base points on S^2) x (4 fiber phases in C4 = {1, i, -1, -i}).
 */
export function getHopf2ICodebook(): Hopf2ICodebook {
  if (cachedHopf2I) return cachedHopf2I;

  interface RawIcosian {
    a: [number, number, number, number];
    b: [number, number, number, number];
    f: [number, number, number, number];
    key: string;
  }

  const list: RawIcosian[] = [];
  const seen = new Set<string>();

  const pushQuat = (
    a: [number, number, number, number],
    b: [number, number, number, number]
  ) => {
    const key = `${a.join(',')}|${b.join(',')}`;
    if (seen.has(key)) return;
    seen.add(key);
    const f: [number, number, number, number] = [
      (a[0] + b[0] * PHI) * 0.5,
      (a[1] + b[1] * PHI) * 0.5,
      (a[2] + b[2] * PHI) * 0.5,
      (a[3] + b[3] * PHI) * 0.5,
    ];
    list.push({ a, b, f, key });
  };

  // 1. 8 axis quaternions: (±1, 0, 0, 0) -> 2*q has a = ±2, b = 0
  for (let axis = 0; axis < 4; axis++) {
    for (const s of [1, -1]) {
      const a: [number, number, number, number] = [0, 0, 0, 0];
      a[axis] = s * 2;
      pushQuat(a, [0, 0, 0, 0]);
    }
  }

  // 2. 16 half-integer quaternions: (±1/2, ±1/2, ±1/2, ±1/2) -> 2*q has a = ±1, b = 0
  for (let mask = 0; mask < 16; mask++) {
    const a: [number, number, number, number] = [
      mask & 1 ? -1 : 1,
      mask & 2 ? -1 : 1,
      mask & 4 ? -1 : 1,
      mask & 8 ? -1 : 1,
    ];
    pushQuat(a, [0, 0, 0, 0]);
  }

  // 3. 96 golden quaternions: even permutations of (±phi/2, ±1/2, ±(1/(2*phi)), 0)
  //    Recall 1/phi = phi - 1 -> 2*(1/(2*phi)) = -1 + 1*phi!
  //    So in 2*q = a + b*phi:
  //      phi/2      -> (a=0,  b=1)
  //      1/2        -> (a=1,  b=0)
  //      1/(2*phi)  -> (a=-1, b=1)
  //      0          -> (a=0,  b=0)
  for (const perm of EVEN_PERMS_4) {
    for (let sm = 0; sm < 8; sm++) {
      const s0 = sm & 1 ? -1 : 1;
      const s1 = sm & 2 ? -1 : 1;
      const s2 = sm & 4 ? -1 : 1;
      const baseA = [0, s1 * 1, s2 * -1, 0];
      const baseB = [s0 * 1, 0, s2 * 1, 0];
      const a: [number, number, number, number] = [0, 0, 0, 0];
      const b: [number, number, number, number] = [0, 0, 0, 0];
      for (let k = 0; k < 4; k++) {
        a[perm[k]] = baseA[k];
        b[perm[k]] = baseB[k];
      }
      pushQuat(a, b);
    }
  }

  if (list.length !== HOPF_2I_COUNT) {
    throw new Error(`Expected 120 icosians in 2I, generated ${list.length}`);
  }

  // Factorize 2I into exactly 30 right-cosets of C4 = {1, i, -1, -i}
  // Right multiplication of q=(w,x,y,z) by:
  //   phase 0 (1):  ( w,  x,  y,  z)
  //   phase 1 (i):  (-x,  w,  z, -y)
  //   phase 2 (-1): (-w, -x, -y, -z)
  //   phase 3 (-i): ( x, -w, -z,  y)
  const keyToIdx = new Map<string, number>();
  list.forEach((item, i) => keyToIdx.set(item.key, i));

  const rightMulC4 = (
    v: [number, number, number, number],
    phase: number
  ): [number, number, number, number] => {
    const [w, x, y, z] = v;
    if (phase === 0) return [w, x, y, z];
    if (phase === 1) return [-x, w, z, -y];
    if (phase === 2) return [-w, -x, -y, -z];
    return [x, -w, -z, y];
  };

  const quatsFloat = new Float64Array(HOPF_2I_COUNT * 4);
  const zPhiA = new Int8Array(HOPF_2I_COUNT * 4);
  const zPhiB = new Int8Array(HOPF_2I_COUNT * 4);
  const baseIdx = new Uint8Array(HOPF_2I_COUNT);
  const fiberIdx = new Uint8Array(HOPF_2I_COUNT);
  const cosetTable = new Uint8Array(HOPF_2I_COUNT);

  const visited = new Uint8Array(HOPF_2I_COUNT);
  let nextBase = 0;

  for (let i = 0; i < HOPF_2I_COUNT; i++) {
    const item = list[i];
    for (let k = 0; k < 4; k++) {
      quatsFloat[i * 4 + k] = item.f[k];
      zPhiA[i * 4 + k] = item.a[k];
      zPhiB[i * 4 + k] = item.b[k];
    }
    if (visited[i]) continue;
    const bId = nextBase++;
    for (let ph = 0; ph < 4; ph++) {
      const aRot = rightMulC4(item.a, ph);
      const bRot = rightMulC4(item.b, ph);
      const targetIdx = keyToIdx.get(`${aRot.join(',')}|${bRot.join(',')}`);
      if (targetIdx === undefined) {
        throw new Error(`2I failed C4 right-coset closure at idx=${i}, phase=${ph}`);
      }
      visited[targetIdx] = 1;
      baseIdx[targetIdx] = bId;
      fiberIdx[targetIdx] = ph;
      cosetTable[bId * 4 + ph] = targetIdx;
    }
  }

  if (nextBase !== HOPF_BASE_COUNT) {
    throw new Error(`Expected 30 Hopf base cosets, got ${nextBase}`);
  }

  cachedHopf2I = { quatsFloat, zPhiA, zPhiB, baseIdx, fiberIdx, cosetTable };
  return cachedHopf2I;
}

/**
 * Nearest unit icosian in 2I (30 base points on S^2 x 4 fiber phases on S^1).
 * Uses antipodal symmetry (only tests 60 half-space directions, sign gives opposite fiber).
 */
export function quantizeNearestHopf2I(
  w: ArrayLike<number>,
  offset = 0
): { index: number; base: number; fiber: number; dot: number; optimalGain: number } {
  const cb = getHopf2ICodebook();
  const w0 = w[offset];
  const w1 = w[offset + 1];
  const w2 = w[offset + 2];
  const w3 = w[offset + 3];

  let bestIdx = 0;
  let bestDot = -1;
  // Test each of 30 bases x phases {0, 1}; sign of dot selects phase + 2 (antipode)
  for (let b = 0; b < HOPF_BASE_COUNT; b++) {
    for (let ph = 0; ph < 2; ph++) {
      const id = cb.cosetTable[b * 4 + ph];
      const qOff = id * 4;
      const d =
        w0 * cb.quatsFloat[qOff] +
        w1 * cb.quatsFloat[qOff + 1] +
        w2 * cb.quatsFloat[qOff + 2] +
        w3 * cb.quatsFloat[qOff + 3];
      const ad = Math.abs(d);
      if (ad > bestDot) {
        bestDot = ad;
        bestIdx = d >= 0 ? id : cb.cosetTable[b * 4 + ph + 2];
      }
    }
  }

  return {
    index: bestIdx,
    base: cb.baseIdx[bestIdx],
    fiber: cb.fiberIdx[bestIdx],
    dot: bestDot,
    optimalGain: bestDot, // ||q||^2 = 1.0
  };
}

export interface Hopf2IQuantizedMatrix {
  readonly rows: number;
  readonly cols: number; // multiple of 4
  readonly levels: 1 | 2;
  readonly groupBlocks: number; // 4-weight blocks per shared FP16 scale (default 16 = 64 weights)
  readonly idx1: Uint8Array; // 0..119 (7 bits per 4 weights = 1.75 bpw)
  readonly idx2: Uint8Array | null;
  readonly blockGainQ4: Uint8Array;
  readonly groupScaleF32: Float32Array;
  readonly bitsPerWeight: number;
}

export function quantizeMatrixHopf2I(
  weights: Float32Array | Float64Array,
  rows: number,
  cols: number,
  levels: 1 | 2,
  opts?: { groupBlocks?: number; shareLevel2HalfScale?: boolean }
): Hopf2IQuantizedMatrix {
  if (cols % 4 !== 0) throw new Error(`Hopf 2I requires cols divisible by 4 (got ${cols})`);
  const cb = getHopf2ICodebook();
  const blocksPerRow = cols / 4;
  const totalBlocks = rows * blocksPerRow;
  const groupBlocks = opts?.groupBlocks ?? 16; // 64 weights per FP16 group scale
  const shareHalf = opts?.shareLevel2HalfScale ?? true;
  const groupsPerRow = Math.ceil(blocksPerRow / groupBlocks);
  const totalGroups = rows * groupsPerRow;

  const idx1 = new Uint8Array(totalBlocks);
  const idx2 = levels === 2 ? new Uint8Array(totalBlocks) : null;
  const blockGainQ4 = new Uint8Array(totalBlocks);
  const groupScaleF32 = new Float32Array(totalGroups);

  const rawG1 = new Float64Array(totalBlocks);
  const residual = new Float64Array(4);

  for (let b = 0; b < totalBlocks; b++) {
    const q1 = quantizeNearestHopf2I(weights, b * 4);
    idx1[b] = q1.index;
    rawG1[b] = q1.optimalGain;
  }

  for (let r = 0; r < rows; r++) {
    for (let g = 0; g < groupsPerRow; g++) {
      const bStart = r * blocksPerRow + g * groupBlocks;
      const bEnd = Math.min(r * blocksPerRow + blocksPerRow, bStart + groupBlocks);
      let maxG = 0;
      for (let b = bStart; b < bEnd; b++) {
        if (rawG1[b] > maxG) maxG = rawG1[b];
      }
      const gScale = maxG > 0 ? maxG / 15 : 0;
      groupScaleF32[r * groupsPerRow + g] = gScale;

      for (let b = bStart; b < bEnd; b++) {
        if (gScale === 0) {
          blockGainQ4[b] = 0;
          continue;
        }
        const q1Int = Math.max(0, Math.min(15, Math.round(rawG1[b] / gScale)));
        let q2Int = 0;
        if (levels === 2 && idx2) {
          const g1Quant = q1Int * gScale;
          const wOff = b * 4;
          const qOff = idx1[b] * 4;
          for (let k = 0; k < 4; k++) {
            residual[k] = weights[wOff + k] - g1Quant * cb.quatsFloat[qOff + k];
          }
          const q2Refined = quantizeNearestHopf2I(residual, 0);
          idx2[b] = q2Refined.index;
          if (shareHalf) {
            const g2Cand = g1Quant * 0.5;
            if (2 * q2Refined.dot * g2Cand - g2Cand * g2Cand > 0) {
              q2Int = 1;
            } else {
              q2Int = 0;
            }
          } else {
            q2Int = Math.max(0, Math.min(15, Math.round(q2Refined.optimalGain / gScale)));
          }
        }
        blockGainQ4[b] = (q2Int << 4) | q1Int;
      }
    }
  }

  // Honest bit-rate accounting:
  // - 7 bits for 120-entry 2I index + 4 bits block gain per 4 weights = 2.75 bpw (+ 0.25 scale = 3.00 bpw)
  // - 2-level (shareHalf): 7 + 7 + 4 = 18 bits / 4 weights = 4.50 bpw (+ 0.25 scale = 4.75 bpw)
  const scaleBpw = 16 / (4 * groupBlocks);
  const blockBits = levels === 1 ? 11 : shareHalf ? 18 : 22;
  const bitsPerWeight = blockBits / 4 + scaleBpw;

  return {
    rows,
    cols,
    levels,
    groupBlocks,
    idx1,
    idx2,
    blockGainQ4,
    groupScaleF32,
    bitsPerWeight,
  };
}

export function dequantizeMatrixHopf2I(q: Hopf2IQuantizedMatrix, shareHalf = true): Float64Array {
  const cb = getHopf2ICodebook();
  const out = new Float64Array(q.rows * q.cols);
  const blocksPerRow = q.cols / 4;
  const groupsPerRow = Math.ceil(blocksPerRow / q.groupBlocks);

  for (let r = 0; r < q.rows; r++) {
    for (let br = 0; br < blocksPerRow; br++) {
      const b = r * blocksPerRow + br;
      const gScale = q.groupScaleF32[r * groupsPerRow + Math.floor(br / q.groupBlocks)];
      const packed = q.blockGainQ4[b];
      const g1 = (packed & 0x0f) * gScale;
      const wOff = b * 4;
      const qOff1 = q.idx1[b] * 4;
      for (let k = 0; k < 4; k++) {
        out[wOff + k] += g1 * cb.quatsFloat[qOff1 + k];
      }
      if (q.levels === 2 && q.idx2) {
        const g2Code = (packed >> 4) & 0x0f;
        const g2 = shareHalf ? (g2Code ? g1 * 0.5 : 0) : g2Code * gScale;
        if (g2 !== 0) {
          const qOff2 = q.idx2[b] * 4;
          for (let k = 0; k < 4; k++) {
            out[wOff + k] += g2 * cb.quatsFloat[qOff2 + k];
          }
        }
      }
    }
  }
  return out;
}

/**
 * Add-only Z[phi] integer MatVec for Hopf 2I matrix:
 * Accumulates integer `accA` and `accB` using ONLY adds/subs/shifts (`a,b in {-2,-1,0,1,2}`),
 * then combines `accA + accB * PHI` ONCE per group!
 */
export function matvecHopf2IAddOnly(
  q: Hopf2IQuantizedMatrix,
  xInt: Int32Array,
  shareHalf = true
): { out: Float64Array; avgAddSubPerWeight: number } {
  const cb = getHopf2ICodebook();
  const out = new Float64Array(q.rows);
  const blocksPerRow = q.cols / 4;
  const groupsPerRow = Math.ceil(blocksPerRow / q.groupBlocks);
  let totalAddSubs = 0;

  const dotZPhi = (idx: number, xOff: number): [number, number, number] => {
    const qOff = idx * 4;
    let aAcc = 0;
    let bAcc = 0;
    let ops = 0;
    for (let k = 0; k < 4; k++) {
      const xv = xInt[xOff + k];
      const av = cb.zPhiA[qOff + k];
      const bv = cb.zPhiB[qOff + k];
      if (av === 1) { aAcc += xv; ops++; }
      else if (av === -1) { aAcc -= xv; ops++; }
      else if (av === 2) { aAcc += xv << 1; ops++; }
      else if (av === -2) { aAcc -= xv << 1; ops++; }
      if (bv === 1) { bAcc += xv; ops++; }
      else if (bv === -1) { bAcc -= xv; ops++; }
    }
    return [aAcc, bAcc, ops];
  };

  for (let r = 0; r < q.rows; r++) {
    let rowSum = 0;
    for (let g = 0; g < groupsPerRow; g++) {
      const gScale = q.groupScaleF32[r * groupsPerRow + g];
      if (gScale === 0) continue;
      const brStart = g * q.groupBlocks;
      const brEnd = Math.min(blocksPerRow, brStart + q.groupBlocks);
      let grpA4x = 0;
      let grpB4x = 0;

      for (let br = brStart; br < brEnd; br++) {
        const b = r * blocksPerRow + br;
        const xOff = br * 4;
        const packed = q.blockGainQ4[b];
        const g1Int = packed & 0x0f;
        if (g1Int > 0) {
          const [a1, b1, ops1] = dotZPhi(q.idx1[b], xOff);
          totalAddSubs += ops1;
          grpA4x += a1 * g1Int * 2;
          grpB4x += b1 * g1Int * 2;
        }
        if (q.levels === 2 && q.idx2) {
          const g2Code = (packed >> 4) & 0x0f;
          if (g2Code > 0) {
            const [a2, b2, ops2] = dotZPhi(q.idx2[b], xOff);
            totalAddSubs += ops2;
            const scaleMul = shareHalf ? g1Int : g2Code * 2;
            grpA4x += a2 * scaleMul;
            grpB4x += b2 * scaleMul;
          }
        }
      }
      // Single Z[phi] recombination per 64-weight group (exact Q15 PHI integer combine)
      const combined4x = grpA4x + Math.round((grpB4x * PHI_Q15) / 32768);
      rowSum += (combined4x * 0.25) * gScale;
    }
    out[r] = rowSum;
  }

  return {
    out,
    avgAddSubPerWeight: totalAddSubs / (q.rows * q.cols),
  };
}

// ============================================================================
// 3. 2-BIT TERNARY BIT-PLANE BASELINE (UORL v19 / v9 comparison)
// ============================================================================

export function quantizeAndDequantizeTernary2Bit(
  weights: Float32Array | Float64Array,
  rows: number,
  cols: number,
  groupSize = 64
): { dequant: Float64Array; bitsPerWeight: number; avgAddSubPerWeight: number } {
  const dequant = new Float64Array(rows * cols);
  const groupsPerRow = Math.ceil(cols / groupSize);
  let nonZeroCount = 0;

  for (let r = 0; r < rows; r++) {
    for (let g = 0; g < groupsPerRow; g++) {
      const cStart = g * groupSize;
      const cEnd = Math.min(cols, cStart + groupSize);
      const base = r * cols;
      let sumAbs = 0;
      for (let c = cStart; c < cEnd; c++) sumAbs += Math.abs(weights[base + c]);
      const thresh = (0.7 * sumAbs) / (cEnd - cStart);
      let activeSum = 0;
      let activeN = 0;
      for (let c = cStart; c < cEnd; c++) {
        const a = Math.abs(weights[base + c]);
        if (a > thresh) {
          activeSum += a;
          activeN++;
        }
      }
      const scale = activeN > 0 ? activeSum / activeN : 0;
      for (let c = cStart; c < cEnd; c++) {
        const w = weights[base + c];
        if (w > thresh) {
          dequant[base + c] = scale;
          nonZeroCount++;
        } else if (w < -thresh) {
          dequant[base + c] = -scale;
          nonZeroCount++;
        }
      }
    }
  }

  return {
    dequant,
    bitsPerWeight: 2.0 + 16 / groupSize, // 2 bits ternary + FP16 group scale
    avgAddSubPerWeight: nonZeroCount / (rows * cols),
  };
}

// ============================================================================
// 4. HEAD-TO-HEAD BAKE-OFF RUNNER (GAUSSIAN + HEAVY-TAILED LLM WEIGHTS)
// ============================================================================

export interface WeightCodeBakeoffRow {
  readonly scheme: string;
  readonly distribution: 'gaussian' | 'heavy-tailed-t4';
  readonly bitsPerWeight: number;
  readonly sqnrDb: number;
  readonly relativeRmse: number;
  readonly matvecCosine: number;
  readonly addOnlyParityMaxRelErr: number;
  readonly avgAddSubPerWeight: number;
}

function makeSeededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleStandardNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function generateSyntheticWeights(
  rows: number,
  cols: number,
  distribution: 'gaussian' | 'heavy-tailed-t4',
  seed: number
): Float64Array {
  const rng = makeSeededRng(seed);
  const w = new Float64Array(rows * cols);
  for (let i = 0; i < w.length; i++) {
    const z = sampleStandardNormal(rng);
    if (distribution === 'gaussian') {
      w[i] = z;
    } else {
      // Student-t(df=4): realistic heavy-tailed trained LLM weights
      let chi2 = 0;
      for (let d = 0; d < 4; d++) {
        const g = sampleStandardNormal(rng);
        chi2 += g * g;
      }
      w[i] = z / Math.sqrt(chi2 / 4);
    }
  }
  return w;
}

function computeSqnrAndRmse(ref: Float64Array, approx: Float64Array): {
  sqnrDb: number;
  relativeRmse: number;
} {
  let sigPow = 0;
  let errPow = 0;
  for (let i = 0; i < ref.length; i++) {
    sigPow += ref[i] * ref[i];
    const e = ref[i] - approx[i];
    errPow += e * e;
  }
  const sqnrDb = 10 * Math.log10(sigPow / Math.max(1e-18, errPow));
  const relativeRmse = Math.sqrt(errPow / Math.max(1e-18, sigPow));
  return { sqnrDb, relativeRmse };
}

function floatMatvec(w: Float64Array, x: Int32Array, rows: number, cols: number): Float64Array {
  const out = new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    let s = 0;
    const base = r * cols;
    for (let c = 0; c < cols; c++) s += w[base + c] * x[c];
    out[r] = s;
  }
  return out;
}

function cosineSimilarity(a: Float64Array, b: Float64Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / Math.max(1e-18, Math.sqrt(na * nb));
}

function maxRelativeError(ref: Float64Array, test: Float64Array): number {
  let maxNorm = 0;
  for (let i = 0; i < ref.length; i++) maxNorm = Math.max(maxNorm, Math.abs(ref[i]));
  let maxDiff = 0;
  for (let i = 0; i < ref.length; i++) maxDiff = Math.max(maxDiff, Math.abs(ref[i] - test[i]));
  return maxDiff / Math.max(1e-12, maxNorm);
}

/**
 * Run a deterministic, apples-to-apples Rule 4 weight-code bake-off comparing:
 *   - 2-bit Ternary Bit-Plane (v19/v9 baseline, 2.25 bpw)
 *   - 8D E8 1-Level (1.75 bpw)
 *   - 8D E8 2-Level Shared-Half (2.75 bpw) & Full-Q4 (3.25 bpw)
 *   - 4D Hopf S^3 / 2I 1-Level (3.00 bpw) & 2-Level Shared-Half (4.75 bpw)
 */
export function runGeometricWeightCodeBakeoff(
  rows = 64,
  cols = 256,
  seed = 20261213
): WeightCodeBakeoffRow[] {
  const rng = makeSeededRng(seed ^ 0x5a5a5a5a);
  const xInt = new Int32Array(cols);
  for (let c = 0; c < cols; c++) {
    xInt[c] = Math.round(sampleStandardNormal(rng) * 128);
  }

  const results: WeightCodeBakeoffRow[] = [];
  for (const dist of ['gaussian', 'heavy-tailed-t4'] as const) {
    const w = generateSyntheticWeights(rows, cols, dist, seed + (dist === 'gaussian' ? 1 : 2));
    const yRef = floatMatvec(w, xInt, rows, cols);

    // 1. 2-bit Ternary Bit-Plane baseline
    const tern = quantizeAndDequantizeTernary2Bit(w, rows, cols, 64);
    const ternMetrics = computeSqnrAndRmse(w, tern.dequant);
    const yTern = floatMatvec(tern.dequant, xInt, rows, cols);
    results.push({
      scheme: 'Ternary 2-bit Bit-Plane (v19)',
      distribution: dist,
      bitsPerWeight: tern.bitsPerWeight,
      sqnrDb: ternMetrics.sqnrDb,
      relativeRmse: ternMetrics.relativeRmse,
      matvecCosine: cosineSimilarity(yRef, yTern),
      addOnlyParityMaxRelErr: 0,
      avgAddSubPerWeight: tern.avgAddSubPerWeight,
    });

    // 2. 8D E8 1-Level (1.75 bpw)
    const e8L1 = quantizeMatrixE8(w, rows, cols, 1, { groupBlocks: 8 });
    const e8L1Deq = dequantizeMatrixE8(e8L1);
    const e8L1M = computeSqnrAndRmse(w, e8L1Deq);
    const e8L1FloatY = floatMatvec(e8L1Deq, xInt, rows, cols);
    const e8L1AddOnly = matvecE8AddOnly(e8L1, xInt);
    results.push({
      scheme: '8D E8 Hamming-240 (1-level)',
      distribution: dist,
      bitsPerWeight: e8L1.bitsPerWeight,
      sqnrDb: e8L1M.sqnrDb,
      relativeRmse: e8L1M.relativeRmse,
      matvecCosine: cosineSimilarity(yRef, e8L1AddOnly.out),
      addOnlyParityMaxRelErr: maxRelativeError(e8L1FloatY, e8L1AddOnly.out),
      avgAddSubPerWeight: e8L1AddOnly.avgAddSubPerWeight,
    });

    // 3. 8D E8 2-Level Shared-Half (2.75 bpw)
    const e8L2Half = quantizeMatrixE8(w, rows, cols, 2, {
      groupBlocks: 8,
      shareLevel2HalfScale: true,
    });
    const e8L2HalfDeq = dequantizeMatrixE8(e8L2Half, true);
    const e8L2HalfM = computeSqnrAndRmse(w, e8L2HalfDeq);
    const e8L2HalfFloatY = floatMatvec(e8L2HalfDeq, xInt, rows, cols);
    const e8L2HalfAddOnly = matvecE8AddOnly(e8L2Half, xInt, true);
    results.push({
      scheme: '8D E8 Hamming-240 (2-lvl, g/2)',
      distribution: dist,
      bitsPerWeight: e8L2Half.bitsPerWeight,
      sqnrDb: e8L2HalfM.sqnrDb,
      relativeRmse: e8L2HalfM.relativeRmse,
      matvecCosine: cosineSimilarity(yRef, e8L2HalfAddOnly.out),
      addOnlyParityMaxRelErr: maxRelativeError(e8L2HalfFloatY, e8L2HalfAddOnly.out),
      avgAddSubPerWeight: e8L2HalfAddOnly.avgAddSubPerWeight,
    });

    // 4. 8D E8 2-Level Full Q4 (3.25 bpw)
    const e8L2Full = quantizeMatrixE8(w, rows, cols, 2, {
      groupBlocks: 8,
      shareLevel2HalfScale: false,
    });
    const e8L2FullDeq = dequantizeMatrixE8(e8L2Full, false);
    const e8L2FullM = computeSqnrAndRmse(w, e8L2FullDeq);
    const e8L2FullFloatY = floatMatvec(e8L2FullDeq, xInt, rows, cols);
    const e8L2FullAddOnly = matvecE8AddOnly(e8L2Full, xInt, false);
    results.push({
      scheme: '8D E8 Hamming-240 (2-lvl, Q4)',
      distribution: dist,
      bitsPerWeight: e8L2Full.bitsPerWeight,
      sqnrDb: e8L2FullM.sqnrDb,
      relativeRmse: e8L2FullM.relativeRmse,
      matvecCosine: cosineSimilarity(yRef, e8L2FullAddOnly.out),
      addOnlyParityMaxRelErr: maxRelativeError(e8L2FullFloatY, e8L2FullAddOnly.out),
      avgAddSubPerWeight: e8L2FullAddOnly.avgAddSubPerWeight,
    });

    // 5. 4D Hopf S^3 / 2I 1-Level (3.00 bpw)
    const hopfL1 = quantizeMatrixHopf2I(w, rows, cols, 1, { groupBlocks: 16 });
    const hopfL1Deq = dequantizeMatrixHopf2I(hopfL1);
    const hopfL1M = computeSqnrAndRmse(w, hopfL1Deq);
    const hopfL1FloatY = floatMatvec(hopfL1Deq, xInt, rows, cols);
    const hopfL1AddOnly = matvecHopf2IAddOnly(hopfL1, xInt);
    results.push({
      scheme: '4D Hopf S^3 2I (1-level, Z[phi])',
      distribution: dist,
      bitsPerWeight: hopfL1.bitsPerWeight,
      sqnrDb: hopfL1M.sqnrDb,
      relativeRmse: hopfL1M.relativeRmse,
      matvecCosine: cosineSimilarity(yRef, hopfL1AddOnly.out),
      addOnlyParityMaxRelErr: maxRelativeError(hopfL1FloatY, hopfL1AddOnly.out),
      avgAddSubPerWeight: hopfL1AddOnly.avgAddSubPerWeight,
    });

    // 6. 4D Hopf S^3 / 2I 2-Level Shared-Half (4.75 bpw)
    const hopfL2 = quantizeMatrixHopf2I(w, rows, cols, 2, {
      groupBlocks: 16,
      shareLevel2HalfScale: true,
    });
    const hopfL2Deq = dequantizeMatrixHopf2I(hopfL2, true);
    const hopfL2M = computeSqnrAndRmse(w, hopfL2Deq);
    const hopfL2FloatY = floatMatvec(hopfL2Deq, xInt, rows, cols);
    const hopfL2AddOnly = matvecHopf2IAddOnly(hopfL2, xInt, true);
    results.push({
      scheme: '4D Hopf S^3 2I (2-lvl, g/2)',
      distribution: dist,
      bitsPerWeight: hopfL2.bitsPerWeight,
      sqnrDb: hopfL2M.sqnrDb,
      relativeRmse: hopfL2M.relativeRmse,
      matvecCosine: cosineSimilarity(yRef, hopfL2AddOnly.out),
      addOnlyParityMaxRelErr: maxRelativeError(hopfL2FloatY, hopfL2AddOnly.out),
      avgAddSubPerWeight: hopfL2AddOnly.avgAddSubPerWeight,
    });
  }

  return results;
}
