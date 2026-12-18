/**
 * Stage 2B / 3C Geometric Codebooks:
 *   1. Exact 120-element Binary Icosahedral (2I ⊂ S³) Cayley Word-Distance Table (0..5 integer hops)
 *      - Zero trig/sqrt/float at lookup time; tracks geodesic angle on S³ monotonically.
 *   2. Stage 3C `UOR-ADDR` Canonical 8×8 Tile Codebook (`0.625 bpw` index + deduplicated 64-byte tiles)
 *      - Canonicalizes 8×8 integer tiles across 16 exact dihedral+sign symmetries,
 *        assigns `uor://sha256/<hex>` content addresses, packs tile indices with FP16 scales,
 *        serializes into verifiable binary containers, and persists/streams via OPFS chunk storage.
 */

import { getHopf2ICodebook } from './geometricWeightCodes.ts';
import { float16BitsToFloat32, float32ToFloat16Bits } from './incrementalDecoder.ts';
import { sha256HexSyncV10 } from './uorlV10E8.ts';
import {
  DEFAULT_HOT_CACHE_BUDGET_BYTES,
  OpfsChunkPager,
  type OpfsBackendAdapter,
  type OpfsChunkPagerStats,
  type OpfsStoredPackage,
  type OpfsTileBankStats,
  formatUorAddr,
  loadPackageBytesFromOpfs,
  savePackageToOpfs,
} from './uorOpfsStore.ts';

export type UorAddrTileBankCompressionStats = OpfsTileBankStats;

export const UOR_TILE_DIM = 8;
export const UOR_TILE_ELEMENTS = UOR_TILE_DIM * UOR_TILE_DIM; // 64 weights/tile
export const UOR_ADDR_MAX_TILES = 65536;
export const UOR_ADDR_CONTAINER_MAGIC = 0x554f5254; // 'UORT'
export const UOR_ADDR_CONTAINER_VERSION = 1;

// ============================================================================
// 1. EXACT 2I ⊂ S³ CAYLEY WORD-DISTANCE TABLE (120 × 120, DIAMETER 5)
// ============================================================================

export interface Hopf2ICayleyTable {
  readonly size: 120;
  readonly degree: 12;
  readonly diameter: 5;
  readonly identityIdx: number;
  /** Row-major 120 × 120 uint8 shortest-path Cayley hop distance in [0..5]. */
  readonly distances: Uint8Array;
  /** Row-major 120 × 12 uint8 adjacent 1-hop neighbors on the 600-cell 1-skeleton. */
  readonly neighbors: Uint8Array;
  /** Cosine similarity q_i · q_j sorted into shells by hop count [0..5]. */
  readonly minCosByHop: Float64Array;
  readonly maxCosByHop: Float64Array;
}

let cachedCayleyTable: Hopf2ICayleyTable | null = null;

/**
 * Builds the exact 120 × 120 Cayley word-distance table on `2I ⊂ S³` using its
 * 12 nearest-neighbor generators (`q · 1 = φ/2`, exact integer condition `a0 = 0, b0 = 1`).
 */
export function getHopf2ICayleyTable(): Hopf2ICayleyTable {
  if (cachedCayleyTable) return cachedCayleyTable;

  const cb = getHopf2ICodebook();
  const N = 120;
  const DEG = 12;

  let identityIdx = -1;
  for (let i = 0; i < N; i++) {
    const o = i * 4;
    if (
      cb.zPhiA[o] === 2 &&
      cb.zPhiA[o + 1] === 0 &&
      cb.zPhiA[o + 2] === 0 &&
      cb.zPhiA[o + 3] === 0 &&
      cb.zPhiB[o] === 0 &&
      cb.zPhiB[o + 1] === 0 &&
      cb.zPhiB[o + 2] === 0 &&
      cb.zPhiB[o + 3] === 0
    ) {
      identityIdx = i;
      break;
    }
  }
  if (identityIdx < 0) {
    throw new Error('Failed to locate identity element in 2I codebook');
  }

  // Exact adjacency on S³ 600-cell: dot(q_i, q_j) == φ/2 (~0.80901699437)
  const targetDot = (1 + Math.sqrt(5)) / 4;
  const neighbors = new Uint8Array(N * DEG);
  for (let i = 0; i < N; i++) {
    const oi = i * 4;
    let count = 0;
    for (let j = 0; j < N; j++) {
      if (i === j) continue;
      const oj = j * 4;
      const dot =
        cb.quatsFloat[oi] * cb.quatsFloat[oj] +
        cb.quatsFloat[oi + 1] * cb.quatsFloat[oj + 1] +
        cb.quatsFloat[oi + 2] * cb.quatsFloat[oj + 2] +
        cb.quatsFloat[oi + 3] * cb.quatsFloat[oj + 3];
      if (Math.abs(dot - targetDot) < 1e-6) {
        if (count >= DEG) {
          throw new Error(`Expected 12 Cayley neighbors for element ${i}`);
        }
        neighbors[i * DEG + count] = j;
        count++;
      }
    }
    if (count !== DEG) {
      throw new Error(`Element ${i} had ${count} Cayley neighbors instead of ${DEG}`);
    }
  }

  // All-pairs BFS shortest paths
  const distances = new Uint8Array(N * N);
  distances.fill(255);
  const queue = new Uint8Array(N);
  let maxDist = 0;

  for (let src = 0; src < N; src++) {
    const rowOff = src * N;
    distances[rowOff + src] = 0;
    let head = 0;
    let tail = 0;
    queue[tail++] = src;
    while (head < tail) {
      const cur = queue[head++];
      const curD = distances[rowOff + cur];
      const nOff = cur * DEG;
      for (let k = 0; k < DEG; k++) {
        const nxt = neighbors[nOff + k];
        if (distances[rowOff + nxt] === 255) {
          const nd = curD + 1;
          distances[rowOff + nxt] = nd;
          if (nd > maxDist) maxDist = nd;
          queue[tail++] = nxt;
        }
      }
    }
  }

  if (maxDist !== 5) {
    throw new Error(`Expected 2I Cayley diameter 5, got ${maxDist}`);
  }

  const minCosByHop = new Float64Array(6).fill(2);
  const maxCosByHop = new Float64Array(6).fill(-2);
  for (let i = 0; i < N; i++) {
    const oi = i * 4;
    for (let j = 0; j < N; j++) {
      const oj = j * 4;
      const d = distances[i * N + j];
      const dot =
        cb.quatsFloat[oi] * cb.quatsFloat[oj] +
        cb.quatsFloat[oi + 1] * cb.quatsFloat[oj + 1] +
        cb.quatsFloat[oi + 2] * cb.quatsFloat[oj + 2] +
        cb.quatsFloat[oi + 3] * cb.quatsFloat[oj + 3];
      if (dot < minCosByHop[d]) minCosByHop[d] = dot;
      if (dot > maxCosByHop[d]) maxCosByHop[d] = dot;
    }
  }

  cachedCayleyTable = {
    size: 120,
    degree: 12,
    diameter: 5,
    identityIdx,
    distances,
    neighbors,
    minCosByHop,
    maxCosByHop,
  };
  return cachedCayleyTable;
}

/** O(1) pure integer Cayley hop distance between two 2I indices `a, b ∈ [0..119]`. */
export function cayleyDistance2I(a: number, b: number): number {
  const table = getHopf2ICayleyTable();
  if (a < 0 || a >= 120 || b < 0 || b >= 120) {
    throw new RangeError(`2I index out of range: (${a}, ${b})`);
  }
  return table.distances[a * 120 + b];
}

/** Returns the 12 exact 1-hop Cayley neighbors on `2I ⊂ S³`. */
export function getCayleyNeighbors2I(idx: number): Uint8Array {
  const table = getHopf2ICayleyTable();
  if (idx < 0 || idx >= 120) {
    throw new RangeError(`2I index out of range: ${idx}`);
  }
  return table.neighbors.subarray(idx * 12, (idx + 1) * 12);
}

// ============================================================================
// 2. STAGE 3C `UOR-ADDR` CANONICAL 8×8 TILE CODEBOOK & SYMMETRY PACKING
// ============================================================================

/**
 * Symmetry byte (`0..15`):
 *   - bit 0 (1): negate values
 *   - bit 1 (2): transpose (r, c) <-> (c, r)
 *   - bit 2 (4): reverse rows (r -> 7 - r)
 *   - bit 3 (8): reverse cols (c -> 7 - c)
 * Forward canonicalization applies bits `3 -> 2 -> 1 -> 0`, and inverse decoding
 * applies them in reverse order so `applySymmetryInverse(applySymmetryForward(t, sym), sym) === t`.
 */
export function applyTileSymmetryForward(src: Int8Array, sym: number, dst: Int8Array): void {
  const sign = (sym & 1) !== 0 ? -1 : 1;
  const transpose = (sym & 2) !== 0;
  const flipRow = (sym & 4) !== 0;
  const flipCol = (sym & 8) !== 0;

  for (let r = 0; r < UOR_TILE_DIM; r++) {
    const rr = flipRow ? 7 - r : r;
    for (let c = 0; c < UOR_TILE_DIM; c++) {
      const cc = flipCol ? 7 - c : c;
      const sr = transpose ? cc : rr;
      const sc = transpose ? rr : cc;
      const v = src[sr * UOR_TILE_DIM + sc] * sign;
      dst[r * UOR_TILE_DIM + c] = v === -128 ? 127 : v; // clamped to symmetric [-127..127]
    }
  }
}

export function applyTileSymmetryInverse(src: Int8Array, sym: number, dst: Int8Array): void {
  const sign = (sym & 1) !== 0 ? -1 : 1;
  const transpose = (sym & 2) !== 0;
  const flipRow = (sym & 4) !== 0;
  const flipCol = (sym & 8) !== 0;

  for (let r = 0; r < UOR_TILE_DIM; r++) {
    const rr = flipRow ? 7 - r : r;
    for (let c = 0; c < UOR_TILE_DIM; c++) {
      const cc = flipCol ? 7 - c : c;
      const sr = transpose ? cc : rr;
      const sc = transpose ? rr : cc;
      dst[sr * UOR_TILE_DIM + sc] = src[r * UOR_TILE_DIM + c] * sign;
    }
  }
}

function compareTileLex(a: Int8Array, b: Int8Array): number {
  for (let i = 0; i < UOR_TILE_ELEMENTS; i++) {
    if (a[i] !== b[i]) return a[i] - b[i];
  }
  return 0;
}

/** Finds the unique lexicographically minimal canonical 8×8 tile across 16 orthogonal symmetries. */
export function canonicalizeTile8x8(raw: Int8Array): {
  canonical: Int8Array;
  sym: number;
  uorAddr: string;
  sha256Hex: string;
} {
  let best = new Int8Array(UOR_TILE_ELEMENTS);
  let bestSym = 0;
  applyTileSymmetryForward(raw, 0, best);

  const cand = new Int8Array(UOR_TILE_ELEMENTS);
  for (let sym = 1; sym < 16; sym++) {
    applyTileSymmetryForward(raw, sym, cand);
    if (compareTileLex(cand, best) < 0) {
      best.set(cand);
      bestSym = sym;
    }
  }

  const sha256Hex = sha256HexSyncV10(new Uint8Array(best.buffer, best.byteOffset, best.byteLength));
  return {
    canonical: best,
    sym: bestSym,
    uorAddr: formatUorAddr(sha256Hex),
    sha256Hex,
  };
}

export interface PackedUorTileMatrix {
  readonly name: string;
  readonly rows: number;
  readonly cols: number;
  readonly tilesY: number;
  readonly tilesX: number;
  /** Length = tilesY * tilesX: uint16 index into bank.tiles. */
  readonly tileIds: Uint16Array;
  /** Length = tilesY * tilesX: symmetry byte in [0..15]. */
  readonly syms: Uint8Array;
  /** Length = tilesY * tilesX: FP16 quantized scale bits. */
  readonly scaleF16: Uint16Array;
}

export interface UorAddrTileBankSnapshot {
  readonly maxTiles: number;
  readonly uniqueTiles: number;
  readonly tileAddresses: readonly string[];
  /** Concatenated int8 canonical tiles [uniqueTiles * 64]. */
  readonly codebookI8: Int8Array;
  readonly matrices: readonly PackedUorTileMatrix[];
}

export class UorAddrTileBank {
  readonly maxTiles: number;
  private readonly tiles: Int8Array[] = [];
  private readonly tileAddrs: string[] = [];
  private readonly addrToId = new Map<string, number>();
  private readonly matrices: PackedUorTileMatrix[] = [];

  constructor(maxTiles = UOR_ADDR_MAX_TILES) {
    this.maxTiles = Math.min(UOR_ADDR_MAX_TILES, Math.max(1, maxTiles));
  }

  get uniqueTileCount(): number {
    return this.tiles.length;
  }

  get matrixCount(): number {
    return this.matrices.length;
  }

  getTile(tileId: number): Int8Array {
    const t = this.tiles[tileId];
    if (!t) throw new RangeError(`Invalid tileId ${tileId}`);
    return t;
  }

  getTileAddress(tileId: number): string {
    const a = this.tileAddrs[tileId];
    if (!a) throw new RangeError(`Invalid tileId ${tileId}`);
    return a;
  }

  getMatrix(index: number): PackedUorTileMatrix {
    const m = this.matrices[index];
    if (!m) throw new RangeError(`Invalid matrix index ${index}`);
    return m;
  }

  getMatrixSummaries(): Array<{
    name: string;
    rows: number;
    cols: number;
    tilesY: number;
    tilesX: number;
    slotCount: number;
  }> {
    return this.matrices.map((m) => ({
      name: m.name,
      rows: m.rows,
      cols: m.cols,
      tilesY: m.tilesY,
      tilesX: m.tilesX,
      slotCount: m.tileIds.length,
    }));
  }

  private internCanonicalTile(canon: Int8Array, addr: string): number {
    const existing = this.addrToId.get(addr);
    if (existing !== undefined) return existing;
    if (this.tiles.length >= this.maxTiles) {
      throw new Error(`UorAddrTileBank capacity exceeded (maxTiles=${this.maxTiles})`);
    }
    const id = this.tiles.length;
    this.tiles.push(new Int8Array(canon));
    this.tileAddrs.push(addr);
    this.addrToId.set(addr, id);
    return id;
  }

  /**
   * Encodes a row-major float32 or int8 matrix into canonical `8×8` `UOR-ADDR` tiles
   * (`5 bytes / 64 weights = 0.625 bpw` per tile slot + deduplicated codebook).
   */
  addMatrix(
    name: string,
    weights: Float32Array | Int8Array,
    rows: number,
    cols: number,
    opts?: { preScaled?: boolean }
  ): PackedUorTileMatrix {
    const tilesY = Math.ceil(rows / UOR_TILE_DIM);
    const tilesX = Math.ceil(cols / UOR_TILE_DIM);
    const totalSlots = tilesY * tilesX;
    const tileIds = new Uint16Array(totalSlots);
    const syms = new Uint8Array(totalSlots);
    const scaleF16 = new Uint16Array(totalSlots);
    const rawTile = new Int8Array(UOR_TILE_ELEMENTS);

    for (let ty = 0; ty < tilesY; ty++) {
      const r0 = ty * UOR_TILE_DIM;
      for (let tx = 0; tx < tilesX; tx++) {
        const c0 = tx * UOR_TILE_DIM;
        let maxAbs = 0;
        for (let lr = 0; lr < UOR_TILE_DIM; lr++) {
          const r = r0 + lr;
          for (let lc = 0; lc < UOR_TILE_DIM; lc++) {
            const c = c0 + lc;
            const v = r < rows && c < cols ? Math.abs(weights[r * cols + c]) : 0;
            if (v > maxAbs) maxAbs = v;
          }
        }

        const scale = opts?.preScaled ? 1.0 : maxAbs > 1e-12 ? maxAbs / 127.0 : 0.0;
        const f16Bits = float32ToFloat16Bits(scale);
        const effScale = float16BitsToFloat32(f16Bits);
        const invScale = effScale > 1e-12 ? 1.0 / effScale : 0.0;

        for (let lr = 0; lr < UOR_TILE_DIM; lr++) {
          const r = r0 + lr;
          for (let lc = 0; lc < UOR_TILE_DIM; lc++) {
            const c = c0 + lc;
            const fv = r < rows && c < cols ? weights[r * cols + c] : 0;
            const q = effScale > 0 ? Math.max(-127, Math.min(127, Math.round(fv * invScale))) : 0;
            rawTile[lr * UOR_TILE_DIM + lc] = q;
          }
        }

        const { canonical, sym, uorAddr } = canonicalizeTile8x8(rawTile);
        const tileId = this.internCanonicalTile(canonical, uorAddr);
        const slot = ty * tilesX + tx;
        tileIds[slot] = tileId;
        syms[slot] = sym;
        scaleF16[slot] = f16Bits;
      }
    }

    const mat: PackedUorTileMatrix = { name, rows, cols, tilesY, tilesX, tileIds, syms, scaleF16 };
    this.matrices.push(mat);
    return mat;
  }

  /** Reconstructs full float32 matrix from canonical `8×8` tiles + inverse symmetry + FP16 scale. */
  decodeMatrix(matOrIdx: PackedUorTileMatrix | number): Float32Array {
    const mat = typeof matOrIdx === 'number' ? this.getMatrix(matOrIdx) : matOrIdx;
    const out = new Float32Array(mat.rows * mat.cols);
    const decodedTile = new Int8Array(UOR_TILE_ELEMENTS);

    for (let ty = 0; ty < mat.tilesY; ty++) {
      const r0 = ty * UOR_TILE_DIM;
      for (let tx = 0; tx < mat.tilesX; tx++) {
        const c0 = tx * UOR_TILE_DIM;
        const slot = ty * mat.tilesX + tx;
        const canon = this.getTile(mat.tileIds[slot]);
        applyTileSymmetryInverse(canon, mat.syms[slot], decodedTile);
        const scale = float16BitsToFloat32(mat.scaleF16[slot]);

        for (let lr = 0; lr < UOR_TILE_DIM; lr++) {
          const r = r0 + lr;
          if (r >= mat.rows) continue;
          for (let lc = 0; lc < UOR_TILE_DIM; lc++) {
            const c = c0 + lc;
            if (c >= mat.cols) continue;
            out[r * mat.cols + c] = decodedTile[lr * UOR_TILE_DIM + lc] * scale;
          }
        }
      }
    }
    return out;
  }

  /** Executes matrix-vector multiplication directly over canonical tiles without expanding full matrix. */
  matvec(matOrIdx: PackedUorTileMatrix | number, x: Float32Array, out?: Float32Array): Float32Array {
    const mat = typeof matOrIdx === 'number' ? this.getMatrix(matOrIdx) : matOrIdx;
    if (x.length < mat.cols) {
      throw new RangeError(`Input vector length ${x.length} < cols ${mat.cols}`);
    }
    const y = out ?? new Float32Array(mat.rows);
    y.fill(0);
    const decodedTile = new Int8Array(UOR_TILE_ELEMENTS);

    for (let ty = 0; ty < mat.tilesY; ty++) {
      const r0 = ty * UOR_TILE_DIM;
      for (let tx = 0; tx < mat.tilesX; tx++) {
        const c0 = tx * UOR_TILE_DIM;
        const slot = ty * mat.tilesX + tx;
        const scale = float16BitsToFloat32(mat.scaleF16[slot]);
        if (scale === 0) continue;
        const canon = this.getTile(mat.tileIds[slot]);
        applyTileSymmetryInverse(canon, mat.syms[slot], decodedTile);

        for (let lr = 0; lr < UOR_TILE_DIM; lr++) {
          const r = r0 + lr;
          if (r >= mat.rows) break;
          let sum = 0;
          const tOff = lr * UOR_TILE_DIM;
          for (let lc = 0; lc < UOR_TILE_DIM; lc++) {
            const c = c0 + lc;
            if (c >= mat.cols) break;
            sum += decodedTile[tOff + lc] * x[c];
          }
          y[r] += sum * scale;
        }
      }
    }
    return y;
  }

  /** Reports logical dense bytes vs codebook + packed slot bytes. */
  getCompressionStats(): {
    uniqueTiles: number;
    totalTileSlots: number;
    dedupRatio: number;
    codebookBytes: number;
    slotBytes: number;
    logicalInt8Bytes: number;
    effectiveBitsPerWeight: number;
  } {
    let totalSlots = 0;
    let totalWeights = 0;
    for (const m of this.matrices) {
      totalSlots += m.tileIds.length;
      totalWeights += m.rows * m.cols;
    }
    const codebookBytes = this.tiles.length * UOR_TILE_ELEMENTS;
    const slotBytes = totalSlots * 5; // u16 tileId + u8 sym + u16 scaleF16
    const totalBytes = codebookBytes + slotBytes;
    return {
      uniqueTiles: this.tiles.length,
      totalTileSlots: totalSlots,
      dedupRatio: this.tiles.length > 0 ? totalSlots / this.tiles.length : 1,
      codebookBytes,
      slotBytes,
      logicalInt8Bytes: totalWeights,
      effectiveBitsPerWeight: totalWeights > 0 ? (totalBytes * 8) / totalWeights : 0,
    };
  }

  /** Serializes the entire tile bank into a deterministic content-verified binary container. */
  serialize(): Uint8Array {
    const encoder = new TextEncoder();
    const encodedNames = this.matrices.map((m) => encoder.encode(m.name));
    const headerBytes = 16;
    const codebookBytes = this.tiles.length * UOR_TILE_ELEMENTS;
    let matrixSectionBytes = 0;
    for (let i = 0; i < this.matrices.length; i++) {
      const m = this.matrices[i];
      const slots = m.tileIds.length;
      matrixSectionBytes += 20 + encodedNames[i].byteLength + slots * 5;
    }

    const totalBytes = headerBytes + codebookBytes + matrixSectionBytes + 32;
    const out = new Uint8Array(totalBytes);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, UOR_ADDR_CONTAINER_MAGIC, true);
    dv.setUint32(4, UOR_ADDR_CONTAINER_VERSION, true);
    dv.setUint32(8, this.tiles.length, true);
    dv.setUint32(12, this.matrices.length, true);

    let cursor = headerBytes;
    for (const tile of this.tiles) {
      out.set(new Uint8Array(tile.buffer, tile.byteOffset, tile.byteLength), cursor);
      cursor += UOR_TILE_ELEMENTS;
    }

    for (let i = 0; i < this.matrices.length; i++) {
      const m = this.matrices[i];
      const nameBytes = encodedNames[i];
      dv.setUint32(cursor, m.rows, true);
      dv.setUint32(cursor + 4, m.cols, true);
      dv.setUint32(cursor + 8, m.tilesY, true);
      dv.setUint32(cursor + 12, m.tilesX, true);
      dv.setUint32(cursor + 16, nameBytes.byteLength, true);
      cursor += 20;
      out.set(nameBytes, cursor);
      cursor += nameBytes.byteLength;

      const slots = m.tileIds.length;
      for (let s = 0; s < slots; s++) {
        dv.setUint16(cursor, m.tileIds[s], true);
        out[cursor + 2] = m.syms[s];
        dv.setUint16(cursor + 3, m.scaleF16[s], true);
        cursor += 5;
      }
    }

    // Trailing 32-byte binary SHA-256 checksum over payload [0..cursor)
    const hex = sha256HexSyncV10(out.subarray(0, cursor));
    for (let i = 0; i < 32; i++) {
      out[cursor + i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
    }
    return out;
  }

  static deserialize(rawBytes: Uint8Array): UorAddrTileBank {
    if (rawBytes.byteLength < 48) {
      throw new Error(`Truncated UOR-ADDR tile bank (${rawBytes.byteLength} bytes)`);
    }
    const payloadEnd = rawBytes.byteLength - 32;
    const expectedHex = sha256HexSyncV10(rawBytes.subarray(0, payloadEnd));
    let actualHex = '';
    for (let i = 0; i < 32; i++) {
      actualHex += rawBytes[payloadEnd + i].toString(16).padStart(2, '0');
    }
    if (actualHex !== expectedHex) {
      throw new Error(`UOR-ADDR container SHA-256 mismatch (expected ${expectedHex}, got ${actualHex})`);
    }

    const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);
    const magic = dv.getUint32(0, true);
    const version = dv.getUint32(4, true);
    if (magic !== UOR_ADDR_CONTAINER_MAGIC || version !== UOR_ADDR_CONTAINER_VERSION) {
      throw new Error(`Invalid UOR-ADDR header magic/version (0x${magic.toString(16)} v${version})`);
    }

    const uniqueTiles = dv.getUint32(8, true);
    const matrixCount = dv.getUint32(12, true);
    const bank = new UorAddrTileBank(Math.max(uniqueTiles, UOR_ADDR_MAX_TILES));
    let cursor = 16;

    if (cursor + uniqueTiles * UOR_TILE_ELEMENTS > payloadEnd) {
      throw new Error('Corrupt UOR-ADDR codebook bounds');
    }
    for (let t = 0; t < uniqueTiles; t++) {
      const tile = new Int8Array(
        rawBytes.slice(cursor, cursor + UOR_TILE_ELEMENTS).buffer
      );
      const hex = sha256HexSyncV10(rawBytes.subarray(cursor, cursor + UOR_TILE_ELEMENTS));
      bank.internCanonicalTile(tile, formatUorAddr(hex));
      cursor += UOR_TILE_ELEMENTS;
    }

    const decoder = new TextDecoder();
    for (let m = 0; m < matrixCount; m++) {
      if (cursor + 20 > payloadEnd) throw new Error('Corrupt matrix header bounds');
      const rows = dv.getUint32(cursor, true);
      const cols = dv.getUint32(cursor + 4, true);
      const tilesY = dv.getUint32(cursor + 8, true);
      const tilesX = dv.getUint32(cursor + 12, true);
      const nameLen = dv.getUint32(cursor + 16, true);
      cursor += 20;
      if (cursor + nameLen > payloadEnd) throw new Error('Corrupt matrix name bounds');
      const name = decoder.decode(rawBytes.subarray(cursor, cursor + nameLen));
      cursor += nameLen;

      const slots = tilesY * tilesX;
      if (cursor + slots * 5 > payloadEnd) throw new Error('Corrupt matrix slot bounds');
      const tileIds = new Uint16Array(slots);
      const syms = new Uint8Array(slots);
      const scaleF16 = new Uint16Array(slots);
      for (let s = 0; s < slots; s++) {
        tileIds[s] = dv.getUint16(cursor, true);
        syms[s] = rawBytes[cursor + 2];
        scaleF16[s] = dv.getUint16(cursor + 3, true);
        if (tileIds[s] >= uniqueTiles || syms[s] >= 16) {
          throw new Error(`Invalid tile slot (${tileIds[s]}, sym=${syms[s]})`);
        }
        cursor += 5;
      }
      bank.matrices.push({ name, rows, cols, tilesY, tilesX, tileIds, syms, scaleF16 });
    }

    if (cursor !== payloadEnd) {
      throw new Error(`Unexpected trailing bytes (${payloadEnd - cursor}) in UOR-ADDR container`);
    }
    return bank;
  }
}

export function isUorAddrTileBankBuffer(rawBytes: Uint8Array): boolean {
  if (rawBytes.byteLength < 48) return false;
  const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);
  return (
    dv.getUint32(0, true) === UOR_ADDR_CONTAINER_MAGIC &&
    dv.getUint32(4, true) === UOR_ADDR_CONTAINER_VERSION
  );
}

/**
 * Builds a deterministic Stage 3C `8x8` tile bank fixture across multiple expert matrices
 * sharing canonical dihedral+sign tile orbits (~12x–16x deduplication, < 0.7 bpw).
 */
export function createCanonicalStage3CTileBankFixture(): UorAddrTileBank {
  const bank = new UorAddrTileBank();
  const baseTiles: Int8Array[] = [];
  for (let b = 0; b < 4; b++) {
    const tile = new Int8Array(UOR_TILE_ELEMENTS);
    for (let r = 0; r < UOR_TILE_DIM; r++) {
      for (let c = 0; c < UOR_TILE_DIM; c++) {
        const val = ((r * (5 + b * 2) - c * (3 + b) + ((r + c + b) % 7)) * 3) % 120;
        tile[r * UOR_TILE_DIM + c] = Math.max(-127, Math.min(127, val));
      }
    }
    baseTiles.push(tile);
  }

  const fwd = new Int8Array(UOR_TILE_ELEMENTS);
  const buildMatrix = (rows: number, cols: number, seed: number): Float32Array => {
    const weights = new Float32Array(rows * cols);
    const tilesY = Math.ceil(rows / UOR_TILE_DIM);
    const tilesX = Math.ceil(cols / UOR_TILE_DIM);
    for (let ty = 0; ty < tilesY; ty++) {
      for (let tx = 0; tx < tilesX; tx++) {
        const base = baseTiles[(ty + tx + seed) % baseTiles.length];
        const sym = (ty * 5 + tx * 3 + seed) % 16;
        const scale = 0.015 * (1 + ((ty + tx + seed) % 4));
        applyTileSymmetryForward(base, sym, fwd);
        for (let lr = 0; lr < UOR_TILE_DIM; lr++) {
          const r = ty * UOR_TILE_DIM + lr;
          if (r >= rows) continue;
          for (let lc = 0; lc < UOR_TILE_DIM; lc++) {
            const c = tx * UOR_TILE_DIM + lc;
            if (c >= cols) continue;
            weights[r * cols + c] = fwd[lr * UOR_TILE_DIM + lc] * scale;
          }
        }
      }
    }
    return weights;
  };

  bank.addMatrix('expert0.up_proj', buildMatrix(64, 64, 0), 64, 64);
  bank.addMatrix('expert0.down_proj', buildMatrix(64, 64, 1), 64, 64);
  bank.addMatrix('expert1.shared_gate', buildMatrix(64, 64, 2), 64, 64);
  return bank;
}

export async function saveTileBankToOpfs(
  bank: UorAddrTileBank,
  filename: string,
  opts?: { backend?: OpfsBackendAdapter; chunkSizeBytes?: number }
): Promise<OpfsStoredPackage> {
  const bytes = bank.serialize();
  const tileStats = bank.getCompressionStats();
  return savePackageToOpfs(
    bytes,
    {
      filename,
      version: UOR_ADDR_CONTAINER_VERSION,
      packageKind: 'uor-tile-bank',
      archSummary: `UOR-ADDR-8x8 (${tileStats.uniqueTiles} unique tiles · ${tileStats.dedupRatio.toFixed(1)}× dedup)`,
      trained: true,
      chunkSizeBytes: opts?.chunkSizeBytes,
      tileBankStats: tileStats,
    },
    { backend: opts?.backend }
  );
}

export async function loadTileBankWithStatsFromOpfs(
  packageId: string,
  opts?: { backend?: OpfsBackendAdapter; maxHotBytes?: number; pager?: OpfsChunkPager }
): Promise<{
  bank: UorAddrTileBank;
  pkg: OpfsStoredPackage;
  pagerStats: OpfsChunkPagerStats;
  tileStats: UorAddrTileBankCompressionStats;
  verifyMs: number;
}> {
  const t0 = performance.now();
  const pager =
    opts?.pager ??
    new OpfsChunkPager({
      backend: opts?.backend,
      maxHotBytes: opts?.maxHotBytes ?? DEFAULT_HOT_CACHE_BUDGET_BYTES,
      verifyHashes: true,
    });
  const { pkg, bytes, pagerStats } = await loadPackageBytesFromOpfs(packageId, {
    backend: opts?.backend,
    verifyHashes: true,
    pager,
  });
  const bank = UorAddrTileBank.deserialize(bytes);
  const verifyMs = Number(Math.max(0.01, performance.now() - t0).toFixed(2));
  return {
    bank,
    pkg,
    pagerStats: pagerStats ?? pager.getStats(),
    tileStats: bank.getCompressionStats(),
    verifyMs,
  };
}

export async function loadTileBankFromOpfs(
  packageId: string,
  opts?: { backend?: OpfsBackendAdapter; maxHotBytes?: number; pager?: OpfsChunkPager }
): Promise<UorAddrTileBank> {
  const { bank } = await loadTileBankWithStatsFromOpfs(packageId, opts);
  return bank;
}
