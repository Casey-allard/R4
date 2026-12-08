/**
 * UOR-R4 Exact Integer Algebra:
 * - Fano-oriented Octonion multiplication (7 canonical cycles)
 * - Cl(0,6) 64-frame signed-axis permutation group (COMPOSE, INVERSE, 15 bivectors)
 * - 16-root E8 anchor orbit (L1=4, L2^2=8, support=2)
 * - OrbitRootSnapNormV1 (exact scale-matched snap_n normalization by repeated integer addition)
 * - 120-Icosian H4 binary icosahedral spin group in Q1.30 fixed-point integers
 *
 * Serving hot-path invariant: zero floating-point operations, zero dense matmul, zero softmax.
 */

export const ORBIT_ROOTS = 16;
export const GROUP_FRAMES = 64;
export const FRAME_CANDIDATES = 16;
export const H4_ICOSIAN_COUNT = 120;
export const Q30_SCALE = 1 << 30; // 1073741824

export const CANONICAL_SIX_PRIMES = [5, 7, 11, 13, 17, 19] as const;

export const OCTONION_FANO_CYCLES: readonly [number, number, number][] = [
  [1, 2, 4],
  [2, 3, 5],
  [3, 4, 6],
  [4, 5, 7],
  [5, 6, 1],
  [6, 7, 2],
  [7, 1, 3],
];

export interface SignedBasisUnit {
  readonly sign: 1 | -1;
  readonly index: number;
}

/**
 * Exact multiplication of two octonion basis units e_left * e_right
 * under the SpiralCore v63 Fano orientation.
 */
export function octonionBasisProduct(left: number, right: number): SignedBasisUnit {
  if (left < 0 || left > 7 || right < 0 || right > 7) {
    throw new RangeError(`Octonion basis index out of 0..7: (${left}, ${right})`);
  }
  if (left === 0) return { sign: 1, index: right };
  if (right === 0) return { sign: 1, index: left };
  if (left === right) return { sign: -1, index: 0 };

  for (const [a, b, c] of OCTONION_FANO_CYCLES) {
    if (left === a && right === b) return { sign: 1, index: c };
    if (left === b && right === c) return { sign: 1, index: a };
    if (left === c && right === a) return { sign: 1, index: b };
    if (left === b && right === a) return { sign: -1, index: c };
    if (left === c && right === b) return { sign: -1, index: a };
    if (left === a && right === c) return { sign: -1, index: b };
  }

  throw new Error(`Unreachable octonion pair (${left}, ${right})`);
}

/**
 * A signed 8x8 permutation matrix represented compactly:
 * row r gets sign[r] * input[perm[r]].
 */
export interface SignedPerm8 {
  readonly perm: readonly number[]; // length 8, values 0..7
  readonly sign: readonly (1 | -1)[]; // length 8, values +1 or -1
}

function makeLeftOctonionMatrix(basisUnit: number): SignedPerm8 {
  const perm = new Array<number>(8);
  const sign = new Array<1 | -1>(8);
  // Column j maps e_j -> e_basis * e_j = s * e_k, so row k reads from col j with sign s
  for (let j = 0; j < 8; j++) {
    const prod = octonionBasisProduct(basisUnit, j);
    perm[prod.index] = j;
    sign[prod.index] = prod.sign;
  }
  return { perm, sign };
}

export function composeSignedPerm8(a: SignedPerm8, b: SignedPerm8): SignedPerm8 {
  const perm = new Array<number>(8);
  const sign = new Array<1 | -1>(8);
  for (let r = 0; r < 8; r++) {
    const mid = a.perm[r];
    perm[r] = b.perm[mid];
    sign[r] = (a.sign[r] * b.sign[mid]) as 1 | -1;
  }
  return { perm, sign };
}

function signedPermKey(m: SignedPerm8): string {
  let key = '';
  for (let i = 0; i < 8; i++) {
    key += `${m.sign[i] > 0 ? '+' : '-'}${m.perm[i]}`;
  }
  return key;
}

export interface Cl06GeometryTables {
  readonly frames: readonly SignedPerm8[]; // 64 frames
  readonly identityFrame: number; // always 0
  readonly generators: Uint8Array; // 16 legal move candidates: 0=IDENTITY, 1..15=bivectors B_ij
  readonly compose: Uint8Array; // 64 * 64 -> frame index
  readonly inverse: Uint8Array; // 64 -> inverse frame index
  readonly roots: Int8Array; // 16 * 8 E8 anchor orbit roots (each coord in {-2, 0, 2})
  readonly rootAction: Uint8Array; // 64 * 16 -> orbit root index after frame action
  readonly permFlat: Uint8Array; // 64 * 8 flattened perm for zero-alloc hot path
  readonly signFlat: Int8Array; // 64 * 8 flattened sign for zero-alloc hot path
  readonly semiprimeLabels: readonly string[]; // 15 canonical semiprimes for bivectors
}

function buildCl06Tables(): Cl06GeometryTables {
  const identity: SignedPerm8 = {
    perm: [0, 1, 2, 3, 4, 5, 6, 7],
    sign: [1, 1, 1, 1, 1, 1, 1, 1],
  };

  // Left multiplication matrices L_1..L_6 for first 6 imaginary octonion basis units
  const leftMats: SignedPerm8[] = [];
  for (let i = 1; i <= 6; i++) {
    leftMats.push(makeLeftOctonionMatrix(i));
  }

  // 15 left bivectors B_ij = L_i L_j (1 <= i < j <= 6), paired with canonical 6-prime semiprimes
  const bivectors: SignedPerm8[] = [];
  const semiprimeLabels: string[] = [];
  for (let i = 0; i < 6; i++) {
    for (let j = i + 1; j < 6; j++) {
      bivectors.push(composeSignedPerm8(leftMats[i], leftMats[j]));
      semiprimeLabels.push(
        `${CANONICAL_SIX_PRIMES[i]}×${CANONICAL_SIX_PRIMES[j]}=${CANONICAL_SIX_PRIMES[i] * CANONICAL_SIX_PRIMES[j]}`
      );
    }
  }

  // BFS closure of the 15 bivectors -> exact 64-element finite even Clifford group Cl+(0,6)
  const frames: SignedPerm8[] = [identity];
  const indexByKey = new Map<string, number>();
  indexByKey.set(signedPermKey(identity), 0);

  const queue: number[] = [0];
  let qHead = 0;
  while (qHead < queue.length) {
    const curIdx = queue[qHead++];
    const cur = frames[curIdx];
    for (let g = 0; g < bivectors.length; g++) {
      const next = composeSignedPerm8(bivectors[g], cur);
      const key = signedPermKey(next);
      if (!indexByKey.has(key)) {
        const nextIdx = frames.length;
        indexByKey.set(key, nextIdx);
        frames.push(next);
        queue.push(nextIdx);
      }
    }
  }

  if (frames.length !== GROUP_FRAMES) {
    throw new Error(`Expected 64 Cl(0,6) frames, got ${frames.length}`);
  }

  const generators = new Uint8Array(FRAME_CANDIDATES);
  generators[0] = 0; // identity
  for (let g = 0; g < 15; g++) {
    const idx = indexByKey.get(signedPermKey(bivectors[g]));
    if (idx === undefined) throw new Error('Bivector missing from Cl(0,6) group');
    generators[g + 1] = idx;
  }

  const compose = new Uint8Array(GROUP_FRAMES * GROUP_FRAMES);
  const inverse = new Uint8Array(GROUP_FRAMES);
  const permFlat = new Uint8Array(GROUP_FRAMES * 8);
  const signFlat = new Int8Array(GROUP_FRAMES * 8);

  for (let a = 0; a < GROUP_FRAMES; a++) {
    for (let r = 0; r < 8; r++) {
      permFlat[a * 8 + r] = frames[a].perm[r];
      signFlat[a * 8 + r] = frames[a].sign[r];
    }
    for (let b = 0; b < GROUP_FRAMES; b++) {
      const prod = composeSignedPerm8(frames[a], frames[b]);
      const idx = indexByKey.get(signedPermKey(prod))!;
      compose[a * GROUP_FRAMES + b] = idx;
      if (idx === 0) {
        inverse[a] = b;
      }
    }
  }

  // Generate the 16-root E8 anchor orbit from canonical seed root [2, 2, 0, 0, 0, 0, 0, 0]
  const seedRoot = [2, 2, 0, 0, 0, 0, 0, 0];
  const rootList: number[][] = [];
  const rootByKey = new Map<string, number>();

  for (let f = 0; f < GROUP_FRAMES; f++) {
    const out = new Array<number>(8);
    const base = f * 8;
    for (let r = 0; r < 8; r++) {
      out[r] = signFlat[base + r] * seedRoot[permFlat[base + r]];
    }
    const key = out.join(',');
    if (!rootByKey.has(key)) {
      rootByKey.set(key, rootList.length);
      rootList.push(out);
    }
  }

  if (rootList.length !== ORBIT_ROOTS) {
    throw new Error(`Expected 16 E8 orbit roots, got ${rootList.length}`);
  }

  const roots = new Int8Array(ORBIT_ROOTS * 8);
  for (let i = 0; i < ORBIT_ROOTS; i++) {
    for (let j = 0; j < 8; j++) {
      roots[i * 8 + j] = rootList[i][j];
    }
  }

  // Precompute frame action on the 16-root orbit: rootAction[frame * 16 + rootIdx]
  const rootAction = new Uint8Array(GROUP_FRAMES * ORBIT_ROOTS);
  const tmp = new Array<number>(8);
  for (let f = 0; f < GROUP_FRAMES; f++) {
    const fBase = f * 8;
    for (let r = 0; r < ORBIT_ROOTS; r++) {
      const rBase = r * 8;
      for (let d = 0; d < 8; d++) {
        tmp[d] = signFlat[fBase + d] * roots[rBase + permFlat[fBase + d]];
      }
      rootAction[f * ORBIT_ROOTS + r] = rootByKey.get(tmp.join(','))!;
    }
  }

  return {
    frames,
    identityFrame: 0,
    generators,
    compose,
    inverse,
    roots,
    rootAction,
    permFlat,
    signFlat,
    semiprimeLabels,
  };
}

export const CL06 = buildCl06Tables();

/**
 * Apply a Cl(0,6) signed-axis permutation frame to an 8D integer vector.
 * Zero multiplications, zero floats.
 */
export function applyCl06Frame8D(
  frame: number,
  input: Int32Array | Int8Array | readonly number[],
  inputOffset: number,
  output: Int32Array,
  outputOffset: number
): void {
  const fBase = (frame & 63) * 8;
  for (let d = 0; d < 8; d++) {
    const v = input[inputOffset + CL06.permFlat[fBase + d]];
    output[outputOffset + d] = CL06.signFlat[fBase + d] > 0 ? v : -v;
  }
}

/**
 * OrbitRootSnapNormV1 (`snap_n`):
 * Exact scale-matched integer projection onto the 16-root E8 anchor orbit.
 * Minimizes lexicographically: (L1(x, n * root), Hamming(x, n * root), root_index).
 * Replaces LayerNorm / RMSNorm with pure integer add/compare (zero floats, zero divisions).
 */
export function orbitRootSnapN(
  vec: Int32Array | readonly number[],
  offset: number,
  multiplicity: number
): { rootIndex: number; l1Distance: number; hammingDistance: number } {
  const n = Math.max(1, Math.min(64, multiplicity | 0));
  let bestRoot = 0;
  let bestL1 = 0x7fffffff;
  let bestHamming = 9;

  for (let r = 0; r < ORBIT_ROOTS; r++) {
    const rBase = r * 8;
    let l1 = 0;
    let ham = 0;
    for (let d = 0; d < 8; d++) {
      // Scale root coord in {-2, 0, +2} by multiplicity n via shift + sign (zero general mult needed)
      const rc = CL06.roots[rBase + d];
      const target = rc === 0 ? 0 : rc > 0 ? n << 1 : -(n << 1);
      const diff = vec[offset + d] - target;
      if (diff !== 0) {
        ham++;
        l1 += diff < 0 ? -diff : diff;
      }
    }
    if (l1 < bestL1 || (l1 === bestL1 && ham < bestHamming)) {
      bestL1 = l1;
      bestHamming = ham;
      bestRoot = r;
    }
  }

  return { rootIndex: bestRoot, l1Distance: bestL1, hammingDistance: bestHamming };
}

/**
 * Build the canonical 120-element H4 binary icosahedral (icosian) group in Q1.30 fixed-point integers.
 * Index 0 is strictly the Identity quaternion (1, 0, 0, 0) for Identity-Preconditioned Hamilton_IcosianHard.
 *
 * The 120 unit icosians consist of:
 * - 8 axis units: (+/-1, 0, 0, 0) and permutations
 * - 16 half-integer units: (+/-1/2, +/-1/2, +/-1/2, +/-1/2)
 * - 96 golden-ratio even permutations of (0, +/-1/2, +/-phi/2, +/-1/(2*phi))
 */
function buildH4IcosiansQ30(): Int32Array {
  // Compile-time constant construction (runs once at module init; serving uses pure Int32Array lookups)
  const ONE = Q30_SCALE; // 1.0 in Q30
  const HALF = Q30_SCALE >> 1; // 0.5 in Q30
  // phi = (1 + sqrt(5)) / 2 = 1.6180339887498949
  // phi/2 in Q30 = round(0.8090169943749475 * 2^30) = 868675385
  // (1/(2*phi)) = (phi - 1)/2 = 0.30901699437494745 -> round * 2^30 = 331804473
  const PHI_HALF = 868675385;
  const INV_2PHI = 331804473;

  const list: [number, number, number, number][] = [];

  // 1. Identity strictly first, followed by the remaining 7 axis units
  list.push([ONE, 0, 0, 0]);
  list.push([-ONE, 0, 0, 0]);
  for (let axis = 1; axis < 4; axis++) {
    for (const s of [ONE, -ONE]) {
      const q: [number, number, number, number] = [0, 0, 0, 0];
      q[axis] = s;
      list.push(q);
    }
  }

  // 2. 16 half-integer vertices
  for (let mask = 0; mask < 16; mask++) {
    list.push([
      mask & 1 ? -HALF : HALF,
      mask & 2 ? -HALF : HALF,
      mask & 4 ? -HALF : HALF,
      mask & 8 ? -HALF : HALF,
    ]);
  }

  // 3. 12 even permutations of (0, 1, 2, 3) x 8 sign choices for non-zero entries = 96 vertices
  const evenPerms: [number, number, number, number][] = [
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

  for (const p of evenPerms) {
    for (let sMask = 0; sMask < 8; sMask++) {
      const vals = [
        0,
        sMask & 1 ? -HALF : HALF,
        sMask & 2 ? -PHI_HALF : PHI_HALF,
        sMask & 4 ? -INV_2PHI : INV_2PHI,
      ];
      const q: [number, number, number, number] = [0, 0, 0, 0];
      q[p[0]] = vals[0];
      q[p[1]] = vals[1];
      q[p[2]] = vals[2];
      q[p[3]] = vals[3];
      list.push(q);
    }
  }

  if (list.length !== H4_ICOSIAN_COUNT) {
    throw new Error(`Expected 120 H4 icosians, built ${list.length}`);
  }

  const flat = new Int32Array(H4_ICOSIAN_COUNT * 4);
  for (let i = 0; i < H4_ICOSIAN_COUNT; i++) {
    flat[i * 4] = list[i][0];
    flat[i * 4 + 1] = list[i][1];
    flat[i * 4 + 2] = list[i][2];
    flat[i * 4 + 3] = list[i][3];
  }
  return flat;
}

export const H4_ICOSIANS_Q30 = buildH4IcosiansQ30();

/**
 * Snap a Q30 quaternion (a, b, c, d) to the nearest of the 120 unit icosians
 * by maximizing exact integer dot product (using shifted Q15 products so 32-bit imul never overflows).
 */
export function snapToH4IcosianIndex(a: number, b: number, c: number, d: number): number {
  const qa = a >> 15;
  const qb = b >> 15;
  const qc = c >> 15;
  const qd = d >> 15;

  let bestIdx = 0;
  let bestDot = -0x7fffffff;

  for (let i = 0; i < H4_ICOSIAN_COUNT; i++) {
    const base = i * 4;
    const dot =
      Math.imul(qa, H4_ICOSIANS_Q30[base] >> 15) +
      Math.imul(qb, H4_ICOSIANS_Q30[base + 1] >> 15) +
      Math.imul(qc, H4_ICOSIANS_Q30[base + 2] >> 15) +
      Math.imul(qd, H4_ICOSIANS_Q30[base + 3] >> 15);
    if (dot > bestDot) {
      bestDot = dot;
      bestIdx = i;
    }
  }
  return bestIdx;
}
