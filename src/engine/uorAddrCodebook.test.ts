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
  isUorAddrTileBankV2Buffer,
  loadTileBankFromOpfs,
  loadTileBankWithStatsFromOpfs,
  loadUorAddrV2ShardFromOpfs,
  parseAndVerifyUorAddrV2Buffer,
  saveTileBankToOpfs,
  UORT_V2_HEADER_BYTES,
  UORT_V2_VERSION,
  UOR_ADDR_CONTAINER_MAGIC,
} from './uorAddrCodebook.ts';
import { OpfsChunkPager, createMemoryOpfsBackend, savePackageToOpfs } from './uorOpfsStore.ts';
import { B4_TABLES_FNV1A32, packSlot4x4, sha256HexSyncV10 } from './uorlV10E8.ts';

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

function buildSyntheticUortV2Shard(): Uint8Array {
  const domainId = 7;
  const numBlocks = 2;
  const dModel = 64;
  const microInter = 64;
  const kTiles = 4;
  const nExperts = 2;
  const gpm = (microInter >>> 2) * (dModel >>> 6); // 16
  const totalMats = numBlocks * nExperts * 2;
  const cbTileBytes = kTiles * 16;
  const totalLen =
    UORT_V2_HEADER_BYTES +
    numBlocks * 2 * cbTileBytes +
    totalMats * gpm * 36 +
    32;
  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, UOR_ADDR_CONTAINER_MAGIC, true);
  dv.setUint32(4, UORT_V2_VERSION, true);
  dv.setUint32(8, domainId, true);
  dv.setUint32(12, numBlocks, true);
  dv.setUint32(16, dModel, true);
  dv.setUint32(20, microInter, true);
  dv.setUint32(24, kTiles, true);
  dv.setUint32(28, nExperts, true);
  dv.setUint32(32, B4_TABLES_FNV1A32, true);
  dv.setUint32(36, 0, true);
  let cur = UORT_V2_HEADER_BYTES;
  for (let i = 0; i < numBlocks * 2 * cbTileBytes; i++) {
    out[cur++] = ((i * 13) % 100) + 1;
  }
  for (let m = 0; m < totalMats; m++) {
    const idxOff = cur;
    const qOff = idxOff + 32 * gpm;
    const gOff = qOff + 2 * gpm;
    for (let gi = 0; gi < gpm; gi++) {
      if (gi === 0) {
        let qMask = 0;
        const packed = packSlot4x4(m % kTiles, gi % 24, 5, 6);
        dv.setUint16(idxOff + 32 * gi, packed & 0xffff, true);
        qMask |= 1;
        dv.setUint16(qOff + 2 * gi, qMask, true);
        dv.setUint16(gOff + 2 * gi, 2048, true);
      } else {
        dv.setUint16(qOff + 2 * gi, 0, true);
        dv.setUint16(gOff + 2 * gi, 0, true);
      }
    }
    cur = gOff + 2 * gpm;
  }
  const hex = sha256HexSyncV10(out.subarray(0, cur));
  for (let i = 0; i < 32; i++) out[cur + i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

test('UORT v2 (4x4 B_4): sniff, verify, OPFS pager round-trip, and tamper rejection', async () => {
  const raw = buildSyntheticUortV2Shard();
  assert.equal(isUorAddrTileBankV2Buffer(raw), true);
  assert.equal(isUorAddrTileBankBuffer(raw), false);

  const shard = parseAndVerifyUorAddrV2Buffer(raw);
  assert.equal(shard.header.domainId, 7);
  assert.equal(shard.header.kTiles, 4);
  assert.equal(shard.header.b4Fnv1a32, B4_TABLES_FNV1A32);
  assert.equal(shard.totalMatrices, 8);
  assert.equal(shard.nonzeroSlots, 8);
  assert.equal(shard.upCbI8.length, 2);

  // OPFS round-trip via OpfsChunkPager
  const opfs = createMemoryOpfsBackend();
  const pkg = await savePackageToOpfs(
    raw,
    {
      filename: 'domain_007.uort',
      version: UORT_V2_VERSION,
      packageKind: 'uor-tile-bank',
      archSummary: 'UORT-v2 4x4 B_4',
      trained: true,
      chunkSizeBytes: 1024,
    },
    { backend: opfs }
  );
  const loaded = await loadUorAddrV2ShardFromOpfs(pkg.id, { backend: opfs });
  assert.equal(loaded.shard.sha256Hex, shard.sha256Hex);
  assert.equal(loaded.shard.nonzeroSlots, 8);

  // Tamper rejections (re-sign SHA for semantic header/slot checks)
  const reSign = (buf: Uint8Array) => {
    const end = buf.byteLength - 32;
    const h = sha256HexSyncV10(buf.subarray(0, end));
    for (let i = 0; i < 32; i++) buf[end + i] = parseInt(h.slice(i * 2, i * 2 + 2), 16);
    return buf;
  };
  const badSha = new Uint8Array(raw);
  badSha[40] ^= 1;
  assert.throws(() => parseAndVerifyUorAddrV2Buffer(badSha), /SHA-256 mismatch/);

  const badFnv = new Uint8Array(raw);
  new DataView(badFnv.buffer).setUint32(32, 0x12345678, true);
  assert.throws(() => parseAndVerifyUorAddrV2Buffer(reSign(badFnv)), /b4_fnv1a32 mismatch/);

  const badFlags = new Uint8Array(raw);
  new DataView(badFlags.buffer).setUint32(36, 1, true);
  assert.throws(() => parseAndVerifyUorAddrV2Buffer(reSign(badFlags)), /unknown UORT v2 flags/i);

  const badCb = new Uint8Array(raw);
  badCb[UORT_V2_HEADER_BYTES] = 0x80;
  assert.throws(() => parseAndVerifyUorAddrV2Buffer(reSign(badCb)), /-128/);

  const cbBytes = 2 * 2 * 4 * 16;
  const badZeroSlot = new Uint8Array(raw);
  new DataView(badZeroSlot.buffer).setUint16(UORT_V2_HEADER_BYTES + cbBytes + 32 + 2, 1, true);
  assert.throws(() => parseAndVerifyUorAddrV2Buffer(reSign(badZeroSlot)), /non-canonical zero slot/);

  assert.throws(() => parseAndVerifyUorAddrV2Buffer(raw.subarray(0, raw.byteLength - 1)), /size/);
});
