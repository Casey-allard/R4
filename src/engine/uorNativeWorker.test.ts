import assert from 'node:assert/strict';
import test from 'node:test';
import {
  clampDecodeBatchSize,
  generateNativeUorlReply,
} from './nativeUorlChat.ts';
import type { NativeUorlWorkerResponse } from './nativeUorlWorkerProtocol.ts';
import { parseNativeUorlBinaryToSession } from './loadNativeUorlFile.ts';
import { createCanonicalStage3CTileBankFixture, UorAddrTileBank } from './uorAddrCodebook.ts';
import { createDeterministicUorlV9Package } from './uorLutWasmEngine.ts';
import { UorNativeWorkerCore } from './uorNativeWorkerCore.ts';
import { createMemoryOpfsBackend, savePackageToOpfs } from './uorOpfsStore.ts';

function toArrayBuffer(u8: Uint8Array): ArrayBuffer {
  const copy = new Uint8Array(u8.byteLength);
  copy.set(u8);
  return copy.buffer;
}

test('UorNativeWorkerCore wires UorAddrTileBank into OPFS OpfsChunkPager with warm cache hits and tamper detection', async () => {
  const opfs = createMemoryOpfsBackend();
  const responses: NativeUorlWorkerResponse[] = [];
  const core = new UorNativeWorkerCore({
    postMessage: (msg) => responses.push(msg),
    opfsBackend: opfs,
    maxHotBytes: 64 * 1024,
  });

  // 1. Direct bytes load of Stage 3C tile bank
  const bank = createCanonicalStage3CTileBankFixture();
  const rawBytes = bank.serialize();
  await core.handleRequest({
    type: 'LOAD_TILE_BANK_BYTES',
    reqId: 1,
    id: 'stage3c-bytes',
    filename: 'stage3c.uort',
    bytes: toArrayBuffer(rawBytes),
  });
  const r1 = responses.at(-1);
  assert.equal(r1?.type, 'TILE_BANK_LOADED');
  if (r1?.type === 'TILE_BANK_LOADED') {
    assert.equal(r1.tileBank.verified, true);
    assert.ok(r1.tileBank.compression.dedupRatio >= 8);
    assert.ok(r1.tileBank.compression.effectiveBitsPerWeight < 1.5);
    assert.equal(r1.tileBank.matrices.length, 3);
  }

  // 2. Save tile bank to OPFS + load cold then warm through persistent OpfsChunkPager
  await core.handleRequest({
    type: 'SAVE_TILE_BANK_OPFS',
    reqId: 2,
    filename: 'stage3c-persisted.uort',
    bytes: toArrayBuffer(rawBytes),
    chunkSizeBytes: 1024,
  });
  const r2 = responses.at(-1);
  assert.equal(r2?.type, 'TILE_BANK_LOADED');
  assert.ok(r2?.type === 'TILE_BANK_LOADED' && r2.tileBank.opfsPackageId);
  const pkgId = r2.type === 'TILE_BANK_LOADED' ? r2.tileBank.opfsPackageId! : '';
  const hitsAfterSave = r2.type === 'TILE_BANK_LOADED' ? r2.tileBank.pagerStats.hits : 0;

  await core.handleRequest({
    type: 'LOAD_TILE_BANK_OPFS',
    reqId: 3,
    packageId: pkgId,
  });
  const r3 = responses.at(-1);
  assert.equal(r3?.type, 'TILE_BANK_LOADED');
  if (r3?.type === 'TILE_BANK_LOADED') {
    assert.ok(r3.tileBank.pagerStats.hits > hitsAfterSave, 'warm OPFS reload must hit pager cache');
    assert.ok(r3.tileBank.pagerStats.bytesReadFromCache > 0);
  }

  // 3. Stage 3C self-test executes cold+warm pager verification & matvec parity
  await core.handleRequest({
    type: 'RUN_STAGE3C_SELFTEST',
    reqId: 4,
    chunkSizeBytes: 1024,
  });
  const r4 = responses.at(-1);
  assert.equal(r4?.type, 'TILE_BANK_LOADED');
  if (r4?.type === 'TILE_BANK_LOADED') {
    assert.equal(r4.tileBank.verified, true);
    assert.ok(r4.tileBank.pagerStats.hits > 0);
    assert.ok(r4.tileBank.pagerStats.bytesReadFromCache > 0);
  }

  // 4. Planted chunk tamper must fail verification cleanly when pager is cold
  const pkgs = await opfs.readIndex();
  const targetPkg = pkgs.packages.find((p) => p.id === pkgId)!;
  const corrupted = (await opfs.readChunk(targetPkg.chunkHashes[0]))!.slice();
  corrupted[0] ^= 0x55;
  await opfs.writeChunk(targetPkg.chunkHashes[0], corrupted);

  const coldCore = new UorNativeWorkerCore({
    postMessage: (msg) => responses.push(msg),
    opfsBackend: opfs,
  });
  await coldCore.handleRequest({
    type: 'LOAD_TILE_BANK_OPFS',
    reqId: 5,
    packageId: pkgId,
  });
  const r5 = responses.at(-1);
  assert.equal(r5?.type, 'ERROR');
  if (r5?.type === 'ERROR') {
    assert.match(r5.error, /integrity mismatch|Corrupt/i);
  }
});

test('UorNativeWorkerCore executes 4-8 token batched decode bit-exact with single-token decode and streams OPFS .uor-lut via OpfsChunkPager', async () => {
  const pkg = createDeterministicUorlV9Package();
  const opfs = createMemoryOpfsBackend();
  const saved = await savePackageToOpfs(
    pkg.bytes,
    { filename: 'v9-batched.uor-lut', version: 9, chunkSizeBytes: 4096 },
    { backend: opfs }
  );

  const responses: NativeUorlWorkerResponse[] = [];
  const core = new UorNativeWorkerCore({
    postMessage: (msg) => responses.push(msg),
    opfsBackend: opfs,
    maxHotBytes: 1024 * 1024,
  });

  // Cold load via OPFS + OpfsChunkPager
  await core.handleRequest({
    type: 'LOAD_OPFS',
    reqId: 10,
    packageId: saved.id,
  });
  const loadedCold = responses.at(-1);
  assert.equal(loadedCold?.type, 'LOADED');
  if (loadedCold?.type === 'LOADED') {
    assert.equal(loadedCold.meta.pagerStats?.misses, saved.chunkHashes.length);
    assert.equal(loadedCold.meta.pagerStats?.hits, 0);
  }

  // Warm reload hits OpfsChunkPager LRU hot RAM
  await core.handleRequest({
    type: 'LOAD_OPFS',
    reqId: 11,
    packageId: saved.id,
  });
  const loadedWarm = responses.at(-1);
  assert.equal(loadedWarm?.type, 'LOADED');
  if (loadedWarm?.type === 'LOADED') {
    assert.equal(loadedWarm.meta.pagerStats?.hits, saved.chunkHashes.length);
    assert.equal(loadedWarm.meta.pagerStats?.bytesReadFromCache, saved.totalBytes);
  }

  // Single-token reference reply
  const refSession = parseNativeUorlBinaryToSession(pkg.bytes, 'ref.uor-lut');
  const refReply = await generateNativeUorlReply(refSession, 'Hello batched decode', {
    maxNewTokens: 20,
    repPenaltyQ8: 64,
    repWindow: 24,
    rawPrompt: true,
  });

  // Test 4, 6, and 8 token batched decode sizes in worker core
  assert.equal(clampDecodeBatchSize(2), 4);
  assert.equal(clampDecodeBatchSize(12), 8);
  assert.equal(clampDecodeBatchSize(undefined), 6);

  for (const batchSize of [4, 6, 8]) {
    const startIdx = responses.length;
    await core.handleRequest({
      type: 'GENERATE',
      reqId: 20 + batchSize,
      prompt: 'Hello batched decode',
      maxNewTokens: 20,
      repPenaltyQ8: 64,
      repWindow: 24,
      rawPrompt: true,
      decodeBatchSize: batchSize,
    });
    const slice = responses.slice(startIdx);
    const batches = slice.filter(
      (m): m is Extract<NativeUorlWorkerResponse, { type: 'TOKEN_BATCH' }> =>
        m.type === 'TOKEN_BATCH'
    );
    const done = slice.find(
      (m): m is Extract<NativeUorlWorkerResponse, { type: 'GENERATE_DONE' }> =>
        m.type === 'GENERATE_DONE'
    );
    assert.ok(done, `expected GENERATE_DONE for batchSize=${batchSize}`);
    assert.equal(done.result.text, refReply.text, `text must match single-token decode for batchSize=${batchSize}`);
    assert.equal(done.result.completionTokens, refReply.completionTokens);
    assert.equal(done.result.decodeBatchSize, batchSize);

    const expectedBatches = Math.ceil(done.result.completionTokens / batchSize);
    assert.equal(batches.length, expectedBatches);
    for (let i = 0; i < batches.length - 1; i++) {
      assert.equal(batches[i].batch.batchTokenCount, batchSize);
    }
    const totalFromBatches = batches.reduce((acc, b) => acc + (b.batch.batchTokenCount ?? 0), 0);
    assert.equal(totalFromBatches, done.result.completionTokens);
  }

  // Telemetry reports cumulative batched decode counts
  await core.handleRequest({ type: 'GET_TELEMETRY', reqId: 99 });
  const tel = responses.at(-1);
  assert.equal(tel?.type, 'TELEMETRY');
  if (tel?.type === 'TELEMETRY') {
    assert.equal(tel.telemetry.lastDecodeBatchSize, 8);
    assert.equal(tel.telemetry.totalBatchedTokens, refReply.completionTokens * 3);
    assert.ok(tel.telemetry.totalDecodeBatches >= 3);
  }
});
