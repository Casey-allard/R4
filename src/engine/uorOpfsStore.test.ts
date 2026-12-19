import assert from 'node:assert/strict';
import test from 'node:test';
import {
  OpfsChunkPager,
  createMemoryOpfsBackend,
  deleteOpfsPackage,
  formatUorAddr,
  getLatestOpfsRuntimeTelemetry,
  getOpfsStorageStats,
  loadPackageBytesFromOpfs,
  publishOpfsRuntimeTelemetry,
  resetOpfsRuntimeTelemetryForTests,
  savePackageToOpfs,
  subscribeOpfsRuntimeTelemetry,
} from './uorOpfsStore.ts';

function makeDeterministicBytes(len: number, seed: number): Uint8Array {
  const out = new Uint8Array(len);
  let x = seed >>> 0;
  for (let i = 0; i < len; i++) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    out[i] = (x >>> 24) & 0xff;
  }
  return out;
}

test('UOR-ADDR OPFS store deduplicates identical chunks across checkpoints and verifies SHA-256 on load', async () => {
  const backend = createMemoryOpfsBackend();
  const chunkSizeBytes = 4096;

  // Package A: 12 KiB (3 distinct 4 KiB chunks)
  const chunk0 = makeDeterministicBytes(4096, 11);
  const chunk1 = makeDeterministicBytes(4096, 22);
  const chunk2 = makeDeterministicBytes(4096, 33);
  const pkgABytes = new Uint8Array(12288);
  pkgABytes.set(chunk0, 0);
  pkgABytes.set(chunk1, 4096);
  pkgABytes.set(chunk2, 8192);

  const savedA = await savePackageToOpfs(
    pkgABytes,
    { filename: 'v11f-step5k.uor-lut', version: 10, memMode: 10, trained: true, chunkSizeBytes },
    { backend }
  );
  assert.equal(savedA.chunkHashes.length, 3);
  assert.equal(savedA.uniqueChunkCount, 3);
  assert.ok(formatUorAddr(savedA.chunkHashes[0]).startsWith('uor://sha256/'));

  // Package B shares chunk0 & chunk1 (e.g. frozen embeddings/anchors) and mutates only chunk2
  const chunk2Alt = makeDeterministicBytes(4096, 44);
  const pkgBBytes = new Uint8Array(12288);
  pkgBBytes.set(chunk0, 0);
  pkgBBytes.set(chunk1, 4096);
  pkgBBytes.set(chunk2Alt, 8192);

  const savedB = await savePackageToOpfs(
    pkgBBytes,
    { filename: 'v11f-step10k.uor-lut', version: 10, memMode: 10, trained: true, chunkSizeBytes },
    { backend }
  );
  assert.equal(savedB.dedupSavedBytes, 8192);

  const stats = await getOpfsStorageStats(backend);
  assert.equal(stats.packageCount, 2);
  assert.equal(stats.uniqueChunkCount, 4); // chunk0, chunk1, chunk2, chunk2Alt
  assert.equal(stats.logicalBytes, 24576);
  assert.equal(stats.storedDiskBytes, 16384);
  assert.equal(stats.dedupSavedBytes, 8192);

  const loadedA = await loadPackageBytesFromOpfs(savedA.id, { backend });
  assert.deepEqual(loadedA.bytes, pkgABytes);

  // Deleting A reclaims ONLY chunk2; shared chunk0 & chunk1 stay intact for B
  const delA = await deleteOpfsPackage(savedA.id, backend);
  assert.equal(delA.deleted, true);
  assert.equal(delA.reclaimedChunks, 1);

  const loadedB = await loadPackageBytesFromOpfs(savedB.id, { backend });
  assert.deepEqual(loadedB.bytes, pkgBBytes);

  // Corrupting a stored chunk triggers strict UOR-ADDR verification failure
  await backend.writeChunk(savedB.chunkHashes[2], makeDeterministicBytes(4096, 999));
  await assert.rejects(
    loadPackageBytesFromOpfs(savedB.id, { backend }),
    /UOR-ADDR integrity mismatch/
  );
});

test('OpfsChunkPager stays strictly under maxHotBytes budget via LRU eviction', async () => {
  const backend = createMemoryOpfsBackend();
  const chunkSizeBytes = 2048;
  const raw = makeDeterministicBytes(8192, 777); // 4 chunks x 2 KiB
  const saved = await savePackageToOpfs(
    raw,
    { filename: 'sharded-test.uor-lut', version: 10, memMode: 10, chunkSizeBytes },
    { backend }
  );

  // Allow at most 2 chunks (4 KiB) in hot RAM at once
  const pager = new OpfsChunkPager({ maxHotBytes: 4096, backend });

  const slice0 = await pager.readPackageRange(saved, 100, 1500);
  assert.deepEqual(slice0, raw.subarray(100, 1600));

  // Cross-chunk range touching chunk 1 & chunk 2
  const slice12 = await pager.readPackageRange(saved, 3900, 500);
  assert.deepEqual(slice12, raw.subarray(3900, 4400));

  // Cold read on chunk 3 forces eviction so hotBytes never exceeds 4096 B
  const slice3 = await pager.readPackageRange(saved, 6200, 1000);
  assert.deepEqual(slice3, raw.subarray(6200, 7200));

  const pStats = pager.getStats();
  assert.ok(pStats.hotBytes <= 4096, `hotBytes ${pStats.hotBytes} exceeded budget`);
  assert.equal(pStats.cachedChunks, 2);
  assert.ok(pStats.evictions >= 2);
  assert.ok(pStats.bytesReadFromDisk > 0);
  assert.equal(pStats.totalRequests, pStats.hits + pStats.misses);

  // Re-reading chunk 2 + chunk 3 hits hot cache; chunk 0 misses and re-hydrates from SSD
  const hitBytes = await pager.readPackageRange(saved, 4500, 200);
  assert.deepEqual(hitBytes, raw.subarray(4500, 4700));
  const afterHit = pager.getStats();
  assert.ok(afterHit.hits >= 1);
  assert.ok(afterHit.bytesReadFromCache >= 2048);
  assert.ok(afterHit.hitRate > 0 && afterHit.hitRate <= 1);
});

test('loadPackageBytesFromOpfs streams through shared OpfsChunkPager and hits hot cache on warm reload', async () => {
  const backend = createMemoryOpfsBackend();
  const raw = makeDeterministicBytes(6144, 515);
  const saved = await savePackageToOpfs(
    raw,
    { filename: 'pager-warm.uor-lut', version: 10, memMode: 10, chunkSizeBytes: 2048 },
    { backend }
  );

  const pager = new OpfsChunkPager({ maxHotBytes: 65536, backend });
  const cold = await loadPackageBytesFromOpfs(saved.id, { backend, pager });
  assert.deepEqual(cold.bytes, raw);
  assert.equal(cold.pagerStats?.misses, 3);
  assert.equal(cold.pagerStats?.hits, 0);
  assert.equal(cold.pagerStats?.bytesReadFromDisk, 6144);
  assert.equal(cold.pagerStats?.bytesReadFromCache, 0);

  const warm = await loadPackageBytesFromOpfs(saved.id, { backend, pager });
  assert.deepEqual(warm.bytes, raw);
  assert.equal(warm.pagerStats?.misses, 3);
  assert.equal(warm.pagerStats?.hits, 3);
  assert.equal(warm.pagerStats?.bytesReadFromCache, 6144);
  assert.equal(warm.pagerStats?.hitRate, 0.5);
});

test('UORT v2 multi-domain package kinds and P4/pool telemetry publish/subscribe cleanly', async () => {
  const backend = createMemoryOpfsBackend();
  const raw = makeDeterministicBytes(4096, 2026);
  const savedV2 = await savePackageToOpfs(
    raw,
    {
      filename: 'math-domain.uort',
      version: 2,
      packageKind: 'uor-tile-bank-v2',
      v2DomainMeta: {
        domainName: 'math',
        domainIndex: 0,
        totalDomains: 45,
        effectiveParams: 509_600_000_000,
        hotCoreBytes: 812 * 1024 * 1024,
        effectiveBitsPerWeight: 0.11,
      },
    },
    { backend }
  );
  assert.equal(savedV2.packageKind, 'uor-tile-bank-v2');
  assert.equal(savedV2.v2DomainMeta?.domainName, 'math');
  assert.equal(savedV2.v2DomainMeta?.totalDomains, 45);

  const savedManifest = await savePackageToOpfs(
    new TextEncoder().encode('{"schema":"uort-v2","domains":45}'),
    {
      filename: 'manifest-v2.json',
      version: 2,
      packageKind: 'uor-manifest-v2',
    },
    { backend }
  );
  assert.equal(savedManifest.packageKind, 'uor-manifest-v2');

  resetOpfsRuntimeTelemetryForTests();
  const initial = getLatestOpfsRuntimeTelemetry();
  assert.equal(initial.uortV2Manifest, null);
  assert.equal(initial.p4ServingMeta, null);
  assert.equal(initial.parallelPool, null);

  const seen: number[] = [];
  const unsub = subscribeOpfsRuntimeTelemetry((snap) => {
    seen.push(snap.uortV2Manifest?.domainsLoaded ?? -1);
  });

  publishOpfsRuntimeTelemetry({
    uortV2Manifest: {
      totalDomains: 45,
      domainsLoaded: 3,
      addressableParams: 509_600_000_000,
      totalPackageBytes: 4_800_000_000,
      hotCoreBytes: 850_000_000,
      effectiveBitsPerWeight: 0.11,
      activeDomainNames: ['math', 'code', 'science'],
    },
    p4ServingMeta: {
      vocabSize: 32768,
      csrActive: true,
      csrTopK: 8,
      mtpHeads: 3,
      mtpAcceptRate: 0.72,
      mtpTokPerCycle: 2.88,
    },
    parallelPool: {
      workersUsed: 4,
      mode: 'shared-sab',
      aggregateTokensPerSec: 1840.5,
    },
  });

  unsub();
  assert.deepEqual(seen, [3]);
  const latest = getLatestOpfsRuntimeTelemetry();
  assert.equal(latest.uortV2Manifest?.totalDomains, 45);
  assert.equal(latest.p4ServingMeta?.vocabSize, 32768);
  assert.equal(latest.p4ServingMeta?.csrTopK, 8);
  assert.equal(latest.p4ServingMeta?.mtpHeads, 3);
  assert.equal(latest.parallelPool?.workersUsed, 4);
  assert.equal(latest.parallelPool?.mode, 'shared-sab');
  assert.equal(latest.parallelPool?.aggregateTokensPerSec, 1840.5);

  resetOpfsRuntimeTelemetryForTests();
  assert.equal(getLatestOpfsRuntimeTelemetry().uortV2Manifest, null);
});
