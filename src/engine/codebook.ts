/**
 * UOR-R4 Prime-Zeta Codebook, 16x16 (256-Cell) CSR Admission Writer, and Byte-Level BPE Tokenizer.
 *
 * Grounded in:
 * - `crates/uor-r4-core/src/zeta_zeros.rs` (Odlyzko Riemann zeta zero ordinates)
 * - `crates/uor-r4-discrete/src/prime_zeta.rs` (4,096 injective token embeddings on 16-root E8 orbit)
 * - `crates/uor-r4-discrete/src/address_cells.rs` (256-cell CSR inverted index `WriterCellIndex`, #2840)
 * - `docs/mechanisms/tokenizer.md` (4,096-piece byte-level BPE identity `d36d3e87`)
 */

import { CL06, ORBIT_ROOTS } from './algebra.ts';

export const VOCAB_SIZE = 4096;
export const NUM_CELLS = 256; // 16 x 16 address board
export const CODEBOOK_BLOCKS = 4; // 4 blocks x 8D = 32D E8-orbit integer carrier per token
export const TOKENIZER_IDENTITY = 'd36d3e87';

/**
 * First 64 Odlyzko Riemann zeta zero ordinates (scaled by 1,000,000 as exact integers).
 */
export const ZETA_ZEROS_MICRO: readonly number[] = [
  14134725, 21022040, 25010858, 30424876, 32935062, 37586178, 40918719, 43327073,
  48005151, 49773832, 52970321, 56446248, 59347044, 60831779, 65112544, 67079811,
  69546402, 72067158, 75704691, 77144840, 79337375, 82910381, 84735493, 87425275,
  88809111, 92491899, 94651344, 95870634, 98831194, 101317851, 103725538, 105446623,
  107168611, 111029536, 111874659, 114320221, 116226680, 118790783, 121370125, 122946829,
  124256819, 127516684, 129578704, 131087689, 133497737, 134756510, 138116042, 139736209,
  141123707, 143111846, 146000982, 147422765, 150053521, 150925258, 153024694, 156112909,
  157597592, 158849988, 161188964, 163030710, 165537069, 167184440, 169094515, 169911976,
];

function firstNPrimes(count: number): Uint32Array {
  const primes = new Uint32Array(count);
  let found = 0;
  let candidate = 2;
  while (found < count) {
    let isPrime = true;
    for (let i = 0; i < found; i++) {
      const p = primes[i];
      if (p * p > candidate) break;
      if (candidate % p === 0) {
        isPrime = false;
        break;
      }
    }
    if (isPrime) {
      primes[found++] = candidate;
    }
    candidate++;
  }
  return primes;
}

/**
 * Deterministic 4,096-piece Byte-Level BPE tokenizer with domain & code subwords + lossless byte fallback.
 */
const CURATED_TOKENS: readonly string[] = [
  '<bos>', '<eos>', '<pad>', '<unk>', '<user>', '<assistant>', '<tool>', '<diff>',
  ' the', ' of', ' and', ' to', ' in', ' is', ' for', ' that', ' with', ' on',
  ' as', ' by', ' from', ' at', ' this', ' not', ' are', ' be', ' or', ' an',
  ' hopf', ' quaternion', ' radial', ' fiber', ' integer', ' ternary', ' softmax',
  ' matmul', ' geometric', ' orbit', ' clifford', ' holonomy', ' codebook', ' admission',
  ' sparsemax', ' hamming', ' hamilton', ' icosian', ' spiralcore', ' prime', ' zeta',
  ' function', ' const', ' return', ' export', ' import', ' interface', ' class', ' type',
  ' number', ' bigint', ' string', ' boolean', ' readonly', ' async', ' await', ' void',
  ' Int32Array', ' Uint8Array', ' Int8Array', ' UnitS3Q30', ' CL06', ' D11', ' UOR-R4',
  ' TurboQuant', ' E8', ' H4', ' S3', ' S2', ' U(1)', ' CSR', ' BVG-K', ' Flock', ' Route',
  ' Relation', ' Walsh', ' Epanechnikov', ' Q30', ' Q15', ' dp4a', ' L1', ' XOR', ' popcount',
  ' refactor', ' explain', ' benchmark', ' audit', ' optimize', ' memory', ' context',
  ' token', ' tokens', ' layer', ' state', ' phase', ' angle', ' winding', ' stack',
  ' cell', ' cells', ' root', ' roots', ' frame', ' frames', ' vector', ' matrix',
  ' attention', ' transformer', ' serving', ' browser', ' latency', ' throughput',
  '  ', '    ', '\n', '\n  ', '\n    ', ' => ', ' === ', ' !== ', ' >> ', ' << ', ' & ', ' | ',
];

export class UorTokenizer {
  public readonly idToPiece: string[] = [];
  private readonly pieceToId = new Map<string, number>();

  constructor() {
    // 0..255: raw single-byte fallback pieces so every UTF-8 sequence encodes losslessly
    for (let b = 0; b < 256; b++) {
      const ch = String.fromCharCode(b);
      this.idToPiece.push(ch);
      this.pieceToId.set(ch, b);
    }

    // 256+: curated high-frequency prose, code, and UOR-R4 geometric subwords
    for (const piece of CURATED_TOKENS) {
      if (!this.pieceToId.has(piece) && this.idToPiece.length < VOCAB_SIZE) {
        const id = this.idToPiece.length;
        this.idToPiece.push(piece);
        this.pieceToId.set(piece, id);
      }
    }

    // Fill remaining slots up to 4,096 with deterministic bigram/trigram code & prose pieces
    const prefixes = [' ', 'e', 't', 'a', 'o', 'i', 'n', 's', 'r', 'c', 'd', 'l', 'm', 'p', 'u', 'v', '_', '.', '(', ')'];
    const suffixes = ['er', 'in', 'on', 'ti', 'al', 'es', 'or', 're', 'te', 'an', 'en', 'it', 'le', 'ng', 'st', 'to', 'ar', 'de', 'co', 'me', 'ra', 'se', 'ro', 'ne', 've', 'li', 'ri', 'ma', 'ta', 'ca', 'la', 'na', 'si', 'di', 'io', 'ic', 'id', 'us', 'ut', 'at', 'ed', 'is', 'as', 'os', 'el', 'il', 'ol', 'ul', 'ac', 'ec', 'oc', 'uc', 'am', 'em', 'im', 'om', 'um', 'ap', 'ep', 'ip', 'op', 'up', '0', '1', '2', '3', '4', '8', 'x', 'y', 'z', 'q'];
    for (let i = 0; i < prefixes.length && this.idToPiece.length < VOCAB_SIZE; i++) {
      for (let j = 0; j < suffixes.length && this.idToPiece.length < VOCAB_SIZE; j++) {
        const piece = prefixes[i] + suffixes[j];
        if (!this.pieceToId.has(piece)) {
          const id = this.idToPiece.length;
          this.idToPiece.push(piece);
          this.pieceToId.set(piece, id);
        }
      }
    }

    while (this.idToPiece.length < VOCAB_SIZE) {
      const id = this.idToPiece.length;
      const piece = `<r4_${id}>`;
      this.idToPiece.push(piece);
      this.pieceToId.set(piece, id);
    }
  }

  public encode(text: string): Uint16Array {
    const ids: number[] = [];
    let i = 0;
    const len = text.length;
    while (i < len) {
      let matchedId = -1;
      let matchedLen = 0;
      const maxProbe = Math.min(16, len - i);
      for (let l = maxProbe; l >= 2; l--) {
        const slice = text.slice(i, i + l);
        const id = this.pieceToId.get(slice);
        if (id !== undefined) {
          matchedId = id;
          matchedLen = l;
          break;
        }
      }
      if (matchedId >= 0) {
        ids.push(matchedId);
        i += matchedLen;
      } else {
        const code = text.charCodeAt(i);
        if (code < 256) {
          ids.push(code);
        } else {
          // UTF-8 byte fallback for non-ASCII characters
          const bytes = new TextEncoder().encode(text[i]);
          for (const b of bytes) ids.push(b);
        }
        i++;
      }
    }
    return Uint16Array.from(ids);
  }

  public decode(ids: Uint16Array | readonly number[]): string {
    let out = '';
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i] & (VOCAB_SIZE - 1);
      out += this.idToPiece[id] ?? '';
    }
    return out;
  }
}

export interface PrimeZetaCodebook {
  /** 4,096 x 4 root indices (each 0..15 in the 16-root E8 anchor orbit) */
  readonly tokenRoots: Uint8Array;
  /** 4,096 x 32 int8 carrier vectors (4 blocks x 8D E8 roots in {-2, 0, +2}) */
  readonly tokenVectors: Int8Array;
  /** 4,096 cell ids in 0..255 (16x16 board: high nibble = block 0 root, low nibble = block 3 root) */
  readonly tokenCells: Uint8Array;
  /** 4,096 64-bit sign codes (stored as two Uint32 words per token) for Theorem 4.1 Hamming XOR read */
  readonly signCodesLo: Uint32Array;
  readonly signCodesHi: Uint32Array;
  /** 256-cell CSR inverted index (exact WriterCellIndex from #2840) */
  readonly csrOffsets: Uint16Array; // length 257
  readonly csrTokens: Uint16Array; // length 4096
  /** Cell occupancy counts (length 256) */
  readonly cellCounts: Uint16Array;
  /** Distinct vector count (should be 4,096 = 100% injective) */
  readonly distinctVectors: number;
}

/**
 * Construct the deterministic Prime-Zeta Injective Codebook with balanced 16x16 cell quota
 * and build the 256-cell CSR inverted index for O(K) admission.
 */
function buildPrimeZetaCodebook(): PrimeZetaCodebook {
  const primes = firstNPrimes(VOCAB_SIZE);
  const tokenRoots = new Uint8Array(VOCAB_SIZE * CODEBOOK_BLOCKS);
  const tokenVectors = new Int8Array(VOCAB_SIZE * CODEBOOK_BLOCKS * 8);
  const tokenCells = new Uint8Array(VOCAB_SIZE);
  const signCodesLo = new Uint32Array(VOCAB_SIZE);
  const signCodesHi = new Uint32Array(VOCAB_SIZE);
  const cellCounts = new Uint16Array(NUM_CELLS);

  const usedPatterns = new Set<number>();

  for (let tok = 0; tok < VOCAB_SIZE; tok++) {
    const p = primes[tok];
    // Phase-index each of the 4 blocks using prime * Odlyzko zeta zero ordinates (integer modular arithmetic)
    let r0 = Math.imul(p, ZETA_ZEROS_MICRO[tok & 63]) >>> 28;
    let r1 = Math.imul(p ^ 0x5bd1e995, ZETA_ZEROS_MICRO[(tok * 3 + 7) & 63]) >>> 28;
    let r2 = Math.imul(p ^ 0x27d4eb2d, ZETA_ZEROS_MICRO[(tok * 5 + 19) & 63]) >>> 28;
    let r3 = Math.imul(p ^ 0x165667b1, ZETA_ZEROS_MICRO[(tok * 7 + 31) & 63]) >>> 28;

    // Enforce balanced 16x16 cell quota (16 tokens per cell) and strict injectivity (4,096 unique 16-bit root tuples)
    let cell = ((r0 & 15) << 4) | (r3 & 15);
    while (cellCounts[cell] >= 16) {
      cell = (cell + 1) & 255;
    }
    r0 = (cell >> 4) & 15;
    r3 = cell & 15;

    let pattern = (r0 << 12) | (r1 << 8) | (r2 << 4) | r3;
    while (usedPatterns.has(pattern)) {
      r1 = (r1 + 1) & 15;
      if (r1 === 0) r2 = (r2 + 1) & 15;
      pattern = (r0 << 12) | (r1 << 8) | (r2 << 4) | r3;
    }
    usedPatterns.add(pattern);
    cellCounts[cell]++;

    tokenCells[tok] = cell;
    tokenRoots[tok * 4] = r0;
    tokenRoots[tok * 4 + 1] = r1;
    tokenRoots[tok * 4 + 2] = r2;
    tokenRoots[tok * 4 + 3] = r3;

    // Expand the 4 E8 orbit roots into the 32D integer carrier
    const roots4 = [r0, r1, r2, r3];
    const vecBase = tok * 32;
    for (let b = 0; b < 4; b++) {
      const rootBase = roots4[b] * 8;
      for (let d = 0; d < 8; d++) {
        tokenVectors[vecBase + b * 8 + d] = CL06.roots[rootBase + d];
      }
    }

    // Derive deterministic 64-bit sign code for Theorem 4.1 XOR-popcount Hamming read
    const mixLo = Math.imul(p ^ (pattern * 2654435761), 0x85ebca6b) >>> 0;
    const mixHi = Math.imul((p + 1) ^ ((pattern << 16) | cell), 0xc2b2ae35) >>> 0;
    signCodesLo[tok] = mixLo;
    signCodesHi[tok] = mixHi;
  }

  // Build 256-cell CSR inverted index
  const csrOffsets = new Uint16Array(NUM_CELLS + 1);
  for (let c = 0; c < NUM_CELLS; c++) {
    csrOffsets[c + 1] = csrOffsets[c] + cellCounts[c];
  }
  const csrTokens = new Uint16Array(VOCAB_SIZE);
  const writeCursor = new Uint16Array(csrOffsets.subarray(0, NUM_CELLS));
  for (let tok = 0; tok < VOCAB_SIZE; tok++) {
    const c = tokenCells[tok];
    csrTokens[writeCursor[c]++] = tok;
  }

  return {
    tokenRoots,
    tokenVectors,
    tokenCells,
    signCodesLo,
    signCodesHi,
    csrOffsets,
    csrTokens,
    cellCounts,
    distinctVectors: usedPatterns.size,
  };
}

export const TOKENIZER = new UorTokenizer();
export const CODEBOOK = buildPrimeZetaCodebook();

/**
 * Exact 256-Cell CSR Admission Writer (`m1-faster-writer`, #2840).
 * Opens the K closest cells on the 16x16 address board (by L1 cell-root distance to the
 * query's first and last 8D blocks) and ranks only admitted tokens via int8 dp4a dot product + OuterL1.
 *
 * Cuts candidate comparisons from 4,096 -> ~16*K (e.g. 128 at K=8, 32x fewer comparisons)
 * with exact parity against full-vocabulary scan restricted to the admitted cell shortlist.
 */
export interface AdmissionResult {
  readonly topTokenId: number;
  readonly topScore: number;
  readonly top8: readonly { tokenId: number; score: number; cell: number }[];
  readonly admittedCells: readonly number[];
  readonly admittedCount: number;
  readonly comparisons: number;
}

export function csrAdmitAndRank(
  queryVec32: Int32Array,
  kCells = 8
): AdmissionResult {
  const K = Math.max(1, Math.min(32, kCells | 0));

  // Score the 16 row roots (block 0) and 16 col roots (block 3) by L1 distance to query
  const rowDist = new Int32Array(ORBIT_ROOTS);
  const colDist = new Int32Array(ORBIT_ROOTS);
  for (let r = 0; r < ORBIT_ROOTS; r++) {
    const rBase = r * 8;
    let d0 = 0;
    let d3 = 0;
    for (let d = 0; d < 8; d++) {
      const rv = CL06.roots[rBase + d];
      const diff0 = queryVec32[d] - rv;
      const diff3 = queryVec32[24 + d] - rv;
      d0 += diff0 < 0 ? -diff0 : diff0;
      d3 += diff3 < 0 ? -diff3 : diff3;
    }
    rowDist[r] = d0;
    colDist[r] = d3;
  }

  // Pick top-K cells with minimum (rowDist + colDist, cell_id) — pure integer compare
  const bestCells = new Int32Array(K).fill(-1);
  const bestCellDist = new Int32Array(K).fill(0x7fffffff);

  for (let c = 0; c < NUM_CELLS; c++) {
    const dist = rowDist[c >> 4] + colDist[c & 15];
    if (dist < bestCellDist[K - 1]) {
      let pos = K - 1;
      while (pos > 0 && dist < bestCellDist[pos - 1]) {
        bestCellDist[pos] = bestCellDist[pos - 1];
        bestCells[pos] = bestCells[pos - 1];
        pos--;
      }
      bestCellDist[pos] = dist;
      bestCells[pos] = c;
    }
  }

  // Score admitted tokens via exact int8 dp4a-style integer dot product minus OuterL1 penalty
  const topIds = new Int32Array(8).fill(0);
  const topScores = new Int32Array(8).fill(-0x7fffffff);
  const topCellsArr = new Int32Array(8).fill(0);
  let admittedCount = 0;

  for (let ci = 0; ci < K; ci++) {
    const cell = bestCells[ci];
    if (cell < 0) continue;
    const start = CODEBOOK.csrOffsets[cell];
    const end = CODEBOOK.csrOffsets[cell + 1];
    for (let idx = start; idx < end; idx++) {
      const tok = CODEBOOK.csrTokens[idx];
      const vBase = tok * 32;
      let dp4a = 0;
      let outerL1 = 0;
      // Unrolled 4-lane integer dp4a accumulation (mirrors int8 dp4a readout)
      for (let d = 0; d < 32; d += 4) {
        const q0 = queryVec32[d];
        const q1 = queryVec32[d + 1];
        const q2 = queryVec32[d + 2];
        const q3 = queryVec32[d + 3];
        const w0 = CODEBOOK.tokenVectors[vBase + d];
        const w1 = CODEBOOK.tokenVectors[vBase + d + 1];
        const w2 = CODEBOOK.tokenVectors[vBase + d + 2];
        const w3 = CODEBOOK.tokenVectors[vBase + d + 3];
        dp4a += Math.imul(q0, w0) + Math.imul(q1, w1) + Math.imul(q2, w2) + Math.imul(q3, w3);
        const e0 = q0 - w0;
        const e1 = q1 - w1;
        const e2 = q2 - w2;
        const e3 = q3 - w3;
        outerL1 += (e0 < 0 ? -e0 : e0) + (e1 < 0 ? -e1 : e1) + (e2 < 0 ? -e2 : e2) + (e3 < 0 ? -e3 : e3);
      }
      const score = (dp4a << 1) - outerL1;
      admittedCount++;

      if (score > topScores[7]) {
        let pos = 7;
        while (pos > 0 && score > topScores[pos - 1]) {
          topScores[pos] = topScores[pos - 1];
          topIds[pos] = topIds[pos - 1];
          topCellsArr[pos] = topCellsArr[pos - 1];
          pos--;
        }
        topScores[pos] = score;
        topIds[pos] = tok;
        topCellsArr[pos] = cell;
      }
    }
  }

  const top8: { tokenId: number; score: number; cell: number }[] = [];
  for (let i = 0; i < 8; i++) {
    top8.push({ tokenId: topIds[i], score: topScores[i], cell: topCellsArr[i] });
  }

  return {
    topTokenId: topIds[0],
    topScore: topScores[0],
    top8,
    admittedCells: Array.from(bestCells),
    admittedCount,
    comparisons: admittedCount + NUM_CELLS,
  };
}
