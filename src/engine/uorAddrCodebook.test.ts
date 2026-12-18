import assert from 'node:assert/strict';
import test from 'node:test';
import { getHopf2ICodebook } from './geometricWeightCodes.ts';
import {
  UorAddrTileBank,
  applyTileSymmetryForward,
  applyTileSymmetryInverse,
  cayleyDistance2I,
  createCanonicalStage3CTileBankFixture,
  getCayleyNeighbors2I,
  getHopf2ICayleyTable,
  isUorAddrTileBankBuffer,
  loadTileBankFromOpfs,
  loadTileBankWithStatsFromOpfs,
  saveTileBankToOpfs,
} from './uorAddrCodebook.ts';
import { OpfsChunkPager, createMemoryOpfsBackend } from './uorOpfsStore.ts';
import { sha256HexSyncV10 } from './uorlV10E8.ts';

const RUST_STAGE3C_CONTAINER_LEN = 1375;
const RUST_STAGE3C_UNIQUE_TILES = 4;
const RUST_STAGE3C_TOTAL_SLOTS = 192;
const RUST_STAGE3C_CONTAINER_SHA256 =
  'f20bd04e3cef213e94dc464e28cadea6f7fefa2950bc288bc6a26afc10fafe73';

test('2I Cayley word-distance table satisfies diameter 5, 12-regular symmetry, triangle inequality, and angle monotonicity', () => {
  const table = getHopf2ICayleyTable();
  const cb = getHopf2ICodebook();
  assert.equal(table.size, 120);
  assert.equal(table.degree, 12);
  assert.equal(table.diameter, 5);

  const hist = new Array<number>(6).fill(0);
  for (let j = 0; j < 120; j++) {
    const d = cayleyDistance2I(table.identityIdx, j);
    assert.ok(d >= 0 && d <= 5);
    hist[d]++;
  }
  // Exact 600-cell vertex layer shells from identity: [1, 12, 32, 42, 32, 1]
  assert.deepEqual(hist, [1, 12, 32, 42, 32, 1]);

  // Every element has 12 symmetric 1-hop neighbors and satisfies triangle inequality
  for (let i = 0; i < 120; i++) {
    assert.equal(cayleyDistance2I(i, i), 0);
    const nbrs = getCayleyNeighbors2I(i);
    assert.equal(nbrs.length, 12);
    for (const n of nbrs) {
      assert.equal(cayleyDistance2I(i, n), 1);
      assert.equal(cayleyDistance2I(n, i), 1);
    }
  }
  for (let i = 0; i < 120; i += 5) {
    for (let j = 0; j < 120; j += 7) {
      assert.equal(cayleyDistance2I(i, j), cayleyDistance2I(j, i));
      for (let k = 0; k < 120; k += 11) {
        assert.ok(cayleyDistance2I(i, k) <= cayleyDistance2I(i, j) + cayleyDistance2I(j, k));
      }
    }
  }

  // Monotonic shell separation: maxCos(hop h) > maxCos(hop h+1) strictly, matching pure integer geodesics
  assert.ok(table.minCosByHop[0] > table.maxCosByHop[1]);
  assert.ok(table.minCosByHop[1] > table.maxCosByHop[2]);
  assert.ok(table.minCosByHop[2] > table.maxCosByHop[3]);
  assert.ok(table.minCosByHop[3] > table.maxCosByHop[4]);
  assert.ok(table.minCosByHop[4] > table.maxCosByHop[5]);
  assert.equal(cb.quatsFloat.length, 480);
});

test('UorAddrTileBank canonicalizes rotated/transposed/negated 8x8 tiles and matches dense matvec exactly', () => {
  const bank = new UorAddrTileBank();
  const baseTile = new Int8Array(64);
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      baseTile[r * 8 + c] = (r * 7 - c * 3 + ((r + c) % 5)) * 2;
    }
  }

  // Verify forward/inverse symmetry round-trip across all 16 dihedral+sign transforms
  const fwd = new Int8Array(64);
  const inv = new Int8Array(64);
  for (let sym = 0; sym < 16; sym++) {
    applyTileSymmetryForward(baseTile, sym, fwd);
    applyTileSymmetryInverse(fwd, sym, inv);
    assert.deepEqual(inv, baseTile, `symmetry ${sym} must invert cleanly`);
  }

  // Construct a 32x32 matrix (16 8x8 tiles) where every tile is a different symmetry & scale of baseTile
  const rows = 32;
  const cols = 32;
  const weights = new Float32Array(rows * cols);
  for (let ty = 0; ty < 4; ty++) {
    for (let tx = 0; tx < 4; tx++) {
      const sym = (ty * 4 + tx) % 16;
      const scale = 0.02 * (1 + ((ty + tx) % 3));
      applyTileSymmetryForward(baseTile, sym, fwd);
      for (let lr = 0; lr < 8; lr++) {
        for (let lc = 0; lc < 8; lc++) {
          weights[(ty * 8 + lr) * cols + (tx * 8 + lc)] = fwd[lr * 8 + lc] * scale;
        }
      }
    }
  }

  bank.addMatrix('expert.up_proj', weights, rows, cols);
  const stats = bank.getCompressionStats();
  // All 16 tiles across all 16 symmetries collapse into 1 canonical 64-byte tile!
  assert.equal(stats.uniqueTiles, 1);
  assert.equal(stats.totalTileSlots, 16);
  assert.equal(stats.dedupRatio, 16);

  const decoded = bank.decodeMatrix(0);
  const x = new Float32Array(cols);
  for (let i = 0; i < cols; i++) x[i] = Math.sin(i * 0.37) * 1.5;

  const yTile = bank.matvec(0, x);
  const yDense = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let s = 0;
    for (let c = 0; c < cols; c++) s += decoded[r * cols + c] * x[c];
    yDense[r] = s;
  }

  for (let r = 0; r < rows; r++) {
    assert.ok(Math.abs(yTile[r] - yDense[r]) < 1e-4, `row ${r}: ${yTile[r]} vs ${yDense[r]}`);
  }
});

test('UorAddrTileBank OPFS persistence survives round-trip and catches planted 1-byte tamper', async () => {
  const bank = new UorAddrTileBank();
  const w = new Float32Array(16 * 16);
  for (let i = 0; i < w.length; i++) w[i] = ((i * 19) % 41) - 20;
  bank.addMatrix('layer0.hopf', w, 16, 16);

  const raw = bank.serialize();
  const restoredMem = UorAddrTileBank.deserialize(raw);
  assert.equal(restoredMem.uniqueTileCount, bank.uniqueTileCount);
  assert.deepEqual(restoredMem.decodeMatrix(0), bank.decodeMatrix(0));

  // Planted 1-byte corruption inside container payload must throw
  const tampered = raw.slice();
  tampered[24] ^= 0x01;
  assert.throws(() => UorAddrTileBank.deserialize(tampered), /SHA-256 mismatch/i);

  // OPFS chunk store round-trip & self-healing chunk corruption catch
  const opfs = createMemoryOpfsBackend();
  const pkg = await saveTileBankToOpfs(bank, 'stage3c-test.uort', {
    backend: opfs,
    chunkSizeBytes: 1024,
  });
  const loaded = await loadTileBankFromOpfs(pkg.id, { backend: opfs });
  assert.deepEqual(loaded.decodeMatrix(0), bank.decodeMatrix(0));

  const badChunk = (await opfs.readChunk(pkg.chunkHashes[0]))!.slice();
  badChunk[0] ^= 0x80;
  await opfs.writeChunk(pkg.chunkHashes[0], badChunk);
  await assert.rejects(() => loadTileBankFromOpfs(pkg.id, { backend: opfs }), /integrity mismatch|Corrupt|checksum/i);
});

test('Stage 3C tile bank fixture deduplicates cleanly, persists packageKind metadata, and warms OpfsChunkPager', async () => {
  const bank = createCanonicalStage3CTileBankFixture();
  const raw = bank.serialize();
  assert.equal(isUorAddrTileBankBuffer(raw), true);
  assert.equal(isUorAddrTileBankBuffer(new Uint8Array(64)), false);
  assert.equal(bank.matrixCount, 3);
  assert.equal(bank.getMatrixSummaries().length, 3);

  const stats = bank.getCompressionStats();
  assert.ok(stats.dedupRatio >= 8, `expected >= 8x dedup, got ${stats.dedupRatio}`);
  assert.ok(stats.effectiveBitsPerWeight < 1.5, `expected < 1.5 bpw, got ${stats.effectiveBitsPerWeight}`);
  assert.equal(raw.byteLength, RUST_STAGE3C_CONTAINER_LEN);
  assert.equal(stats.uniqueTiles, RUST_STAGE3C_UNIQUE_TILES);
  assert.equal(stats.totalTileSlots, RUST_STAGE3C_TOTAL_SLOTS);
  assert.equal(sha256HexSyncV10(raw), RUST_STAGE3C_CONTAINER_SHA256);

  const opfs = createMemoryOpfsBackend();
  const pkg = await saveTileBankToOpfs(bank, 'stage3c-fixture.uort', {
    backend: opfs,
    chunkSizeBytes: 1024,
  });
  assert.equal(pkg.packageKind, 'uor-tile-bank');
  assert.equal(pkg.tileBankStats?.uniqueTiles, stats.uniqueTiles);

  const pager = new OpfsChunkPager({ backend: opfs, maxHotBytes: 65536 });
  const cold = await loadTileBankWithStatsFromOpfs(pkg.id, { backend: opfs, pager });
  assert.equal(cold.pagerStats.misses, pkg.chunkHashes.length);
  assert.equal(cold.pagerStats.hits, 0);

  const warm = await loadTileBankWithStatsFromOpfs(pkg.id, { backend: opfs, pager });
  assert.equal(warm.pagerStats.hits, pkg.chunkHashes.length);
  assert.equal(warm.pagerStats.bytesReadFromCache, pkg.totalBytes);
});
