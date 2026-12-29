/**
 * OPFS Content-Addressed `UOR-ADDR` Chunk Store & Hot-RAM LRU Pager (`Package v1` / `WO-12`).
 *
 * Prepares UOR-R4 Studio for sub-1-bit / multi-gigabyte models under the browser's
 * ~4 GB active RAM limit by:
 *  1. Splitting `.uor-lut` (and future Stage 3C `Hopf 2I` / `R4-on-R4` shards) into
 *     deterministic 4 MiB chunks addressed by SHA-256 (`uor://sha256/<hex>`).
 *  2. Deduplicating identical chunks automatically across checkpoints in Origin
 *     Private File System (`uor-r4-packages/chunks/<hash>.bin`).
 *  3. Providing `OpfsChunkPager` for Worker-side LRU hot-RAM eviction under a strict
 *     byte ceiling, reading cold pages via `FileSystemSyncAccessHandle` (when inside
 *     a Web Worker) or async file handles on demand.
 */

import { sha256HexSyncV10 } from './uorlV10E8.ts';

export const UOR_OPFS_ROOT_DIR = 'uor-r4-packages';
export const UOR_OPFS_CHUNKS_DIR = 'chunks';
export const UOR_OPFS_MANIFEST_FILE = 'manifest.json';
export const DEFAULT_UOR_OPFS_CHUNK_BYTES = 4 * 1024 * 1024; // 4 MiB
export const DEFAULT_HOT_CACHE_BUDGET_BYTES = 512 * 1024 * 1024; // 512 MiB

export type OpfsPackageKind =
  | 'uor-lut'
  | 'uor-tile-bank'
  | 'uor-tile-bank-v2'
  | 'uor-manifest-v2';

export interface OpfsV2DomainMeta {
  readonly domainName: string;
  readonly domainIndex?: number;
  readonly totalDomains: number;
  readonly effectiveParams?: number;
  readonly hotCoreBytes?: number;
  readonly effectiveBitsPerWeight?: number;
}

export interface OpfsTileBankStats {
  readonly uniqueTiles: number;
  readonly totalTileSlots: number;
  readonly dedupRatio: number;
  readonly codebookBytes: number;
  readonly slotBytes: number;
  readonly logicalInt8Bytes: number;
  readonly effectiveBitsPerWeight: number;
}

export interface OpfsPackageMeta {
  readonly filename: string;
  readonly version: number;
  readonly packageKind?: OpfsPackageKind;
  readonly memMode?: number;
  readonly archSummary?: string;
  readonly trained?: boolean;
  readonly hotCoreBytes?: number;
  readonly chunkSizeBytes?: number;
  readonly tileBankStats?: OpfsTileBankStats;
  readonly v2DomainMeta?: OpfsV2DomainMeta;
}

export interface OpfsStoredPackage {
  readonly id: string;
  readonly filename: string;
  readonly version: number;
  readonly packageKind?: OpfsPackageKind;
  readonly memMode?: number;
  readonly archSummary?: string;
  readonly trained?: boolean;
  readonly totalBytes: number;
  readonly hotCoreBytes: number;
  readonly chunkSizeBytes: number;
  readonly chunkHashes: readonly string[];
  readonly uniqueChunkCount: number;
  readonly dedupSavedBytes: number;
  readonly packageSha256: string;
  readonly tileBankStats?: OpfsTileBankStats;
  readonly v2DomainMeta?: OpfsV2DomainMeta;
  readonly savedAtIso: string;
  readonly lastUsedIso: string;
}

export interface OpfsStorageStats {
  readonly supported: boolean;
  readonly packageCount: number;
  readonly uniqueChunkCount: number;
  readonly storedDiskBytes: number;
  readonly logicalBytes: number;
  readonly dedupSavedBytes: number;
  readonly browserUsageBytes: number | null;
  readonly browserQuotaBytes: number | null;
}

export interface OpfsChunkManifestIndex {
  readonly schemaVersion: 1;
  readonly packages: OpfsStoredPackage[];
}

export interface OpfsBackendAdapter {
  hasChunk(hash: string): Promise<boolean>;
  readChunk(hash: string): Promise<Uint8Array | null>;
  readChunkSync?(hash: string): Uint8Array | null;
  writeChunk(hash: string, bytes: Uint8Array): Promise<void>;
  deleteChunk(hash: string): Promise<void>;
  listChunkHashes(): Promise<string[]>;
  readIndex(): Promise<OpfsChunkManifestIndex>;
  writeIndex(index: OpfsChunkManifestIndex): Promise<void>;
  estimateQuota?(): Promise<{ usage: number | null; quota: number | null }>;
}

export interface OpfsSaveProgress {
  readonly chunkIndex: number;
  readonly totalChunks: number;
  readonly writtenBytes: number;
  readonly totalBytes: number;
}

export function formatUorAddr(sha256Hex: string): string {
  return `uor://sha256/${sha256Hex.toLowerCase()}`;
}

export function isOpfsSupported(): boolean {
  try {
    return (
      typeof navigator !== 'undefined' &&
      typeof navigator.storage !== 'undefined' &&
      typeof navigator.storage.getDirectory === 'function'
    );
  } catch {
    return false;
  }
}

function emptyIndex(): OpfsChunkManifestIndex {
  return { schemaVersion: 1, packages: [] };
}

function buildPackageId(filename: string, packageSha256: string): string {
  return `${filename.replace(/[^a-zA-Z0-9._-]+/g, '_')}@${packageSha256.slice(0, 12)}`;
}

/**
 * In-memory OPFS backend adapter used in Node tests and headless verification.
 */
export function createMemoryOpfsBackend(): OpfsBackendAdapter {
  const chunks = new Map<string, Uint8Array>();
  let index: OpfsChunkManifestIndex = emptyIndex();

  return {
    async hasChunk(hash) {
      return chunks.has(hash);
    },
    async readChunk(hash) {
      const hit = chunks.get(hash);
      return hit ? new Uint8Array(hit) : null;
    },
    readChunkSync(hash) {
      const hit = chunks.get(hash);
      return hit ? new Uint8Array(hit) : null;
    },
    async writeChunk(hash, bytes) {
      chunks.set(hash, new Uint8Array(bytes));
    },
    async deleteChunk(hash) {
      chunks.delete(hash);
    },
    async listChunkHashes() {
      return Array.from(chunks.keys());
    },
    async readIndex() {
      return JSON.parse(JSON.stringify(index)) as OpfsChunkManifestIndex;
    },
    async writeIndex(next) {
      index = JSON.parse(JSON.stringify(next)) as OpfsChunkManifestIndex;
    },
    async estimateQuota() {
      let used = 0;
      for (const c of chunks.values()) used += c.byteLength;
      return { usage: used, quota: 4 * 1024 * 1024 * 1024 };
    },
  };
}

interface SyncAccessHandleLike {
  getSize(): number;
  read(buffer: ArrayBufferView, options?: { at?: number }): number;
  write?(buffer: ArrayBufferView, options?: { at?: number }): number;
  truncate?(newSize: number): void;
  flush?(): void;
  close(): void;
}

type WorkerFileHandleLike = {
  createSyncAccessHandle?: () => Promise<SyncAccessHandleLike>;
  createWritable?: () => Promise<FileSystemWritableFileStream>;
};

async function writeFileHandleBytes(
  fh: FileSystemFileHandle,
  bytes: Uint8Array
): Promise<void> {
  const handleLike = fh as unknown as WorkerFileHandleLike;
  if (typeof handleLike.createWritable === 'function') {
    const writable = await handleLike.createWritable();
    try {
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      await writable.write(copy.buffer);
    } finally {
      await writable.close();
    }
    return;
  }
  if (typeof handleLike.createSyncAccessHandle === 'function') {
    const syncHandle = await handleLike.createSyncAccessHandle();
    try {
      syncHandle.truncate?.(0);
      syncHandle.write?.(bytes, { at: 0 });
      syncHandle.flush?.();
    } finally {
      syncHandle.close();
    }
    return;
  }
  throw new Error('OPFS FileSystemFileHandle supports neither createWritable nor createSyncAccessHandle.');
}

async function getBrowserOpfsDirs(): Promise<{
  pkgRoot: FileSystemDirectoryHandle;
  chunksDir: FileSystemDirectoryHandle;
}> {
  if (!isOpfsSupported()) {
    throw new Error('Origin Private File System (OPFS) is unavailable in this environment.');
  }
  const root = await navigator.storage.getDirectory();
  const pkgRoot = await root.getDirectoryHandle(UOR_OPFS_ROOT_DIR, { create: true });
  const chunksDir = await pkgRoot.getDirectoryHandle(UOR_OPFS_CHUNKS_DIR, { create: true });
  return { pkgRoot, chunksDir };
}

export function createBrowserOpfsBackend(): OpfsBackendAdapter {
  const chunkFileName = (hash: string) => `${hash}.bin`;

  return {
    async hasChunk(hash) {
      const { chunksDir } = await getBrowserOpfsDirs();
      try {
        await chunksDir.getFileHandle(chunkFileName(hash), { create: false });
        return true;
      } catch {
        return false;
      }
    },
    async readChunk(hash) {
      const { chunksDir } = await getBrowserOpfsDirs();
      try {
        const fh = await chunksDir.getFileHandle(chunkFileName(hash), {
          create: false,
        });
        // Inside Web Workers, prefer FileSystemSyncAccessHandle for fast synchronous SSD reads
        const workerHandle = fh as unknown as WorkerFileHandleLike;
        if (typeof workerHandle.createSyncAccessHandle === 'function') {
          const handle = await workerHandle.createSyncAccessHandle();
          try {
            const size = handle.getSize();
            const out = new Uint8Array(size);
            handle.read(out, { at: 0 });
            return out;
          } finally {
            handle.close();
          }
        }
        const file = await fh.getFile();
        return new Uint8Array(await file.arrayBuffer());
      } catch {
        return null;
      }
    },
    async writeChunk(hash, bytes) {
      const { chunksDir } = await getBrowserOpfsDirs();
      const fh = await chunksDir.getFileHandle(chunkFileName(hash), { create: true });
      await writeFileHandleBytes(fh, bytes);
    },
    async deleteChunk(hash) {
      const { chunksDir } = await getBrowserOpfsDirs();
      try {
        await chunksDir.removeEntry(chunkFileName(hash));
      } catch {
        // Ignore if already removed
      }
    },
    async listChunkHashes() {
      const { chunksDir } = await getBrowserOpfsDirs();
      const hashes: string[] = [];
      const iterable = chunksDir as FileSystemDirectoryHandle & {
        keys?: () => AsyncIterable<string>;
      };
      if (typeof iterable.keys === 'function') {
        for await (const key of iterable.keys()) {
          if (key.endsWith('.bin')) {
            hashes.push(key.slice(0, -4));
          }
        }
      }
      return hashes;
    },
    async readIndex() {
      const { pkgRoot } = await getBrowserOpfsDirs();
      try {
        const fh = await pkgRoot.getFileHandle(UOR_OPFS_MANIFEST_FILE, { create: false });
        const file = await fh.getFile();
        const text = await file.text();
        const parsed = JSON.parse(text) as OpfsChunkManifestIndex;
        if (parsed && parsed.schemaVersion === 1 && Array.isArray(parsed.packages)) {
          return parsed;
        }
      } catch {
        // Index not yet created
      }
      return emptyIndex();
    },
    async writeIndex(next) {
      const { pkgRoot } = await getBrowserOpfsDirs();
      const fh = await pkgRoot.getFileHandle(UOR_OPFS_MANIFEST_FILE, { create: true });
      const encoded = new TextEncoder().encode(JSON.stringify(next, null, 2));
      await writeFileHandleBytes(fh, encoded);
    },
    async estimateQuota() {
      try {
        if (typeof navigator !== 'undefined' && navigator.storage?.estimate) {
          const est = await navigator.storage.estimate();
          return {
            usage: typeof est.usage === 'number' ? est.usage : null,
            quota: typeof est.quota === 'number' ? est.quota : null,
          };
        }
      } catch {
        // Ignore storage estimate failure
      }
      return { usage: null, quota: null };
    },
  };
}

let defaultBackend: OpfsBackendAdapter | null = null;
function getBackend(backend?: OpfsBackendAdapter): OpfsBackendAdapter {
  if (backend) return backend;
  if (!defaultBackend) {
    defaultBackend = createBrowserOpfsBackend();
  }
  return defaultBackend;
}

function verifyChunkLayout(pkg: OpfsStoredPackage): void {
  const { totalBytes, chunkSizeBytes, chunkHashes } = pkg;
  if (
    !Number.isSafeInteger(totalBytes) || totalBytes < 0 ||
    !Number.isSafeInteger(chunkSizeBytes) || chunkSizeBytes <= 0 ||
    chunkHashes.length !== Math.max(1, Math.ceil(totalBytes / chunkSizeBytes))
  ) {
    throw new Error('Invalid chunk layout for ' + pkg.filename);
  }
}

// An address identifies bytes, but only the manifest supplies their position.
// A valid final chunk from another package can be too short for this slot.
function verifyChunkLength(pkg: OpfsStoredPackage, index: number, chunk: Uint8Array): void {
  const expected = Math.min(pkg.chunkSizeBytes, pkg.totalBytes - index * pkg.chunkSizeBytes);
  if (chunk.byteLength !== expected) {
    throw new Error(`Chunk ${index} has ${chunk.byteLength} bytes, expected ${expected} for ${pkg.filename}`);
  }
}

export async function savePackageToOpfs(
  rawBytes: ArrayBuffer | Uint8Array,
  meta: OpfsPackageMeta,
  opts?: {
    backend?: OpfsBackendAdapter;
    onProgress?: (progress: OpfsSaveProgress) => void;
  }
): Promise<OpfsStoredPackage> {
  const bytes = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
  const backend = getBackend(opts?.backend);
  if (meta.chunkSizeBytes !== undefined && !Number.isSafeInteger(meta.chunkSizeBytes)) {
    throw new Error('Invalid OPFS chunk size');
  }
  const chunkSizeBytes = Math.max(
    1024,
    Math.min(16 * 1024 * 1024, meta.chunkSizeBytes ?? DEFAULT_UOR_OPFS_CHUNK_BYTES)
  );
  const packageSha256 = sha256HexSyncV10(bytes);
  const totalChunks = Math.max(1, Math.ceil(bytes.byteLength / chunkSizeBytes));
  const chunkHashes: string[] = [];
  const uniqueLocal = new Set<string>();
  let dedupSavedBytes = 0;

  for (let i = 0; i < totalChunks; i++) {
    const start = i * chunkSizeBytes;
    const end = Math.min(bytes.byteLength, start + chunkSizeBytes);
    const slice = bytes.subarray(start, end);
    const hash = sha256HexSyncV10(slice);
    chunkHashes.push(hash);

    const alreadyStored = uniqueLocal.has(hash) || (await backend.hasChunk(hash));
    if (alreadyStored) {
      dedupSavedBytes += slice.byteLength;
    } else {
      await backend.writeChunk(hash, slice);
    }
    uniqueLocal.add(hash);

    opts?.onProgress?.({
      chunkIndex: i + 1,
      totalChunks,
      writtenBytes: end,
      totalBytes: bytes.byteLength,
    });
  }

  const nowIso = new Date().toISOString();
  const id = buildPackageId(meta.filename, packageSha256);
  const entry: OpfsStoredPackage = {
    id,
    filename: meta.filename,
    version: meta.version,
    ...(meta.packageKind ? { packageKind: meta.packageKind } : {}),
    ...(meta.memMode !== undefined ? { memMode: meta.memMode } : {}),
    ...(meta.archSummary ? { archSummary: meta.archSummary } : {}),
    ...(meta.trained !== undefined ? { trained: meta.trained } : {}),
    totalBytes: bytes.byteLength,
    hotCoreBytes: meta.hotCoreBytes ?? bytes.byteLength,
    chunkSizeBytes,
    chunkHashes,
    uniqueChunkCount: uniqueLocal.size,
    dedupSavedBytes,
    packageSha256,
    ...(meta.tileBankStats ? { tileBankStats: meta.tileBankStats } : {}),
    ...(meta.v2DomainMeta ? { v2DomainMeta: meta.v2DomainMeta } : {}),
    savedAtIso: nowIso,
    lastUsedIso: nowIso,
  };

  const index = await backend.readIndex();
  const nextPackages = [entry, ...index.packages.filter((p) => p.id !== id)];
  await backend.writeIndex({ schemaVersion: 1, packages: nextPackages });
  return entry;
}

export async function listOpfsPackages(
  backend?: OpfsBackendAdapter
): Promise<OpfsStoredPackage[]> {
  if (!backend && !isOpfsSupported()) return [];
  const adapter = getBackend(backend);
  const index = await adapter.readIndex();
  return [...index.packages];
}

export async function loadPackageBytesFromOpfs(
  id: string,
  opts?: {
    backend?: OpfsBackendAdapter;
    verifyHashes?: boolean;
    pager?: OpfsChunkPager;
  }
): Promise<{ pkg: OpfsStoredPackage; bytes: Uint8Array; pagerStats?: OpfsChunkPagerStats }> {
  const adapter = getBackend(opts?.backend);
  const index = await adapter.readIndex();
  const entry = index.packages.find((p) => p.id === id);
  if (!entry) {
    throw new Error('OPFS package not found: ' + id);
  }

  const pkg = { ...entry, chunkHashes: entry.chunkHashes.slice() };
  verifyChunkLayout(pkg);
  const verify = opts?.verifyHashes ?? true;
  let out: Uint8Array;
  let pagerStats: OpfsChunkPagerStats | undefined;

  if (opts?.pager) {
    out = await opts.pager.readFullPackage(pkg, { verifyFullSha256: verify });
    pagerStats = opts.pager.getStats();
  } else {
    out = new Uint8Array(pkg.totalBytes);
    let offset = 0;

    for (let i = 0; i < pkg.chunkHashes.length; i++) {
      const hash = pkg.chunkHashes[i];
      const chunk = await adapter.readChunk(hash);
      if (!chunk) {
        throw new Error(`Missing UOR-ADDR chunk ${formatUorAddr(hash)} for ${pkg.filename}`);
      }
      verifyChunkLength(pkg, i, chunk);
      if (verify) {
        const actualHash = sha256HexSyncV10(chunk);
        if (actualHash !== hash) {
          throw new Error(
            `UOR-ADDR integrity mismatch for chunk ${i}: expected ${hash.slice(0, 12)}, got ${actualHash.slice(0, 12)}`
          );
        }
      }
      if (offset + chunk.byteLength > out.byteLength) {
        throw new Error(`Chunk ${i} exceeds declared package byte size (${pkg.totalBytes}).`);
      }
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }

    if (offset !== pkg.totalBytes) {
      throw new Error(`Reassembled ${offset} bytes, expected ${pkg.totalBytes} bytes.`);
    }
    if (verify) {
      const fullHash = sha256HexSyncV10(out);
      if (fullHash !== pkg.packageSha256) {
        throw new Error(
          `Package SHA-256 mismatch for ${pkg.filename}: expected ${pkg.packageSha256.slice(0, 12)}, got ${fullHash.slice(0, 12)}`
        );
      }
    }
  }

  const updatedPkg: OpfsStoredPackage = { ...pkg, lastUsedIso: new Date().toISOString() };
  await adapter.writeIndex({
    schemaVersion: 1,
    packages: index.packages.map((p) => (p.id === id ? updatedPkg : p)),
  });

  return pagerStats
    ? { pkg: updatedPkg, bytes: out, pagerStats }
    : { pkg: updatedPkg, bytes: out };
}

export async function deleteOpfsPackage(
  id: string,
  backend?: OpfsBackendAdapter
): Promise<{ deleted: boolean; reclaimedChunks: number }> {
  const adapter = getBackend(backend);
  const index = await adapter.readIndex();
  const target = index.packages.find((p) => p.id === id);
  if (!target) {
    return { deleted: false, reclaimedChunks: 0 };
  }

  const remaining = index.packages.filter((p) => p.id !== id);
  const referencedElsewhere = new Set<string>();
  for (const pkg of remaining) {
    for (const h of pkg.chunkHashes) {
      referencedElsewhere.add(h);
    }
  }

  let reclaimedChunks = 0;
  const candidateDelete = new Set(target.chunkHashes);
  for (const h of candidateDelete) {
    if (!referencedElsewhere.has(h)) {
      await adapter.deleteChunk(h);
      reclaimedChunks++;
    }
  }

  await adapter.writeIndex({ schemaVersion: 1, packages: remaining });
  return { deleted: true, reclaimedChunks };
}

export async function getOpfsStorageStats(
  backend?: OpfsBackendAdapter
): Promise<OpfsStorageStats> {
  if (!backend && !isOpfsSupported()) {
    return {
      supported: false,
      packageCount: 0,
      uniqueChunkCount: 0,
      storedDiskBytes: 0,
      logicalBytes: 0,
      dedupSavedBytes: 0,
      browserUsageBytes: null,
      browserQuotaBytes: null,
    };
  }
  const adapter = getBackend(backend);
  const index = await adapter.readIndex();
  const chunkSizes = new Map<string, number>();
  let logicalBytes = 0;

  for (const pkg of index.packages) {
    logicalBytes += pkg.totalBytes;
    const n = pkg.chunkHashes.length;
    for (let i = 0; i < n; i++) {
      const h = pkg.chunkHashes[i];
      if (!chunkSizes.has(h)) {
        const expectedLen =
          i < n - 1
            ? pkg.chunkSizeBytes
            : Math.max(0, pkg.totalBytes - i * pkg.chunkSizeBytes);
        chunkSizes.set(h, expectedLen);
      }
    }
  }

  let storedDiskBytes = 0;
  for (const sz of chunkSizes.values()) storedDiskBytes += sz;
  const dedupSavedBytes = Math.max(0, logicalBytes - storedDiskBytes);
  const est = (await adapter.estimateQuota?.()) ?? { usage: null, quota: null };

  return {
    supported: true,
    packageCount: index.packages.length,
    uniqueChunkCount: chunkSizes.size,
    storedDiskBytes,
    logicalBytes,
    dedupSavedBytes,
    browserUsageBytes: est.usage,
    browserQuotaBytes: est.quota,
  };
}

export interface OpfsChunkPagerStats {
  readonly hotBytes: number;
  readonly maxHotBytes: number;
  readonly cachedChunks: number;
  readonly hits: number;
  readonly misses: number;
  readonly evictions: number;
  readonly bytesReadFromCache: number;
  readonly bytesReadFromDisk: number;
  readonly totalRequests: number;
  readonly hitRate: number;
}

/**
 * Worker-side LRU `UOR-ADDR` Chunk Pager (Stage 3C/4A SSD streaming primitive).
 * Keeps hot tiles/chunks strictly inside `maxHotBytes` RAM budget while fetching
 * cold chunks lazily from OPFS on demand.
 */
export class OpfsChunkPager {
  readonly maxHotBytes: number;
  private readonly backend: OpfsBackendAdapter;
  private readonly verifyHashes: boolean;
  private readonly cache = new Map<string, Uint8Array>();
  private hotBytes = 0;
  private hits = 0;
  private misses = 0;
  private evictions = 0;
  private bytesReadFromCache = 0;
  private bytesReadFromDisk = 0;

  constructor(opts?: {
    maxHotBytes?: number;
    backend?: OpfsBackendAdapter;
    verifyHashes?: boolean;
  }) {
    this.maxHotBytes = Math.max(1024, opts?.maxHotBytes ?? DEFAULT_HOT_CACHE_BUDGET_BYTES);
    this.backend = getBackend(opts?.backend);
    this.verifyHashes = opts?.verifyHashes ?? true;
  }

  private putHot(hash: string, chunk: Uint8Array): void {
    if (chunk.byteLength > this.maxHotBytes) {
      throw new Error(
        `Chunk ${hash.slice(0, 12)} (${chunk.byteLength} B) exceeds pager maxHotBytes (${this.maxHotBytes} B).`
      );
    }
    const existing = this.cache.get(hash);
    if (existing) {
      this.cache.delete(hash);
      this.hotBytes -= existing.byteLength;
    }
    while (this.hotBytes + chunk.byteLength > this.maxHotBytes && this.cache.size > 0) {
      const oldestKey = this.cache.keys().next().value;
      if (oldestKey === undefined) break;
      const oldestVal = this.cache.get(oldestKey)!;
      this.cache.delete(oldestKey);
      this.hotBytes -= oldestVal.byteLength;
      this.evictions++;
    }
    this.cache.set(hash, chunk);
    this.hotBytes += chunk.byteLength;
  }

  async getChunk(hash: string): Promise<Uint8Array> {
    // External callers own their result. Package readers only copy from the cache.
    return Uint8Array.from(await this.readCachedChunk(hash));
  }

  private async readCachedChunk(hash: string): Promise<Uint8Array> {
    const cached = this.cache.get(hash);
    if (cached) {
      // Refresh LRU position
      this.cache.delete(hash);
      this.cache.set(hash, cached);
      this.hits++;
      this.bytesReadFromCache += cached.byteLength;
      return cached;
    }
    this.misses++;
    const loaded = await this.backend.readChunk(hash);
    if (!loaded) {
      throw new Error(`Missing UOR-ADDR chunk ${formatUorAddr(hash)}`);
    }
    const owned = Uint8Array.from(loaded);
    if (this.verifyHashes && sha256HexSyncV10(owned) !== hash) {
      throw new Error(`UOR-ADDR integrity mismatch for chunk ${formatUorAddr(hash)}`);
    }
    this.bytesReadFromDisk += owned.byteLength;
    this.putHot(hash, owned);
    return owned;
  }

  /** Streams and verifies an entire chunked OPFS package through the LRU hot-RAM cache. */
  async readFullPackage(
    pkg: OpfsStoredPackage,
    opts?: { verifyFullSha256?: boolean }
  ): Promise<Uint8Array> {
    pkg = { ...pkg, chunkHashes: pkg.chunkHashes.slice() };
    verifyChunkLayout(pkg);
    const out = new Uint8Array(pkg.totalBytes);
    let offset = 0;
    for (let i = 0; i < pkg.chunkHashes.length; i++) {
      const chunk = await this.readCachedChunk(pkg.chunkHashes[i]);
      verifyChunkLength(pkg, i, chunk);
      if (offset + chunk.byteLength > out.byteLength) {
        throw new Error(`Chunk ${i} exceeds declared package byte size (${pkg.totalBytes}).`);
      }
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }
    if (offset !== pkg.totalBytes) {
      throw new Error(`Reassembled ${offset} bytes, expected ${pkg.totalBytes} bytes.`);
    }
    if (opts?.verifyFullSha256 ?? true) {
      const fullHash = sha256HexSyncV10(out);
      if (fullHash !== pkg.packageSha256) {
        throw new Error(
          `Package SHA-256 mismatch for ${pkg.filename}: expected ${pkg.packageSha256.slice(0, 12)}, got ${fullHash.slice(0, 12)}`
        );
      }
    }
    return out;
  }

  /** Reads an arbitrary byte range `[byteOffset, byteOffset + byteLength)` across chunked package storage. */
  async readPackageRange(
    pkg: OpfsStoredPackage,
    byteOffset: number,
    byteLength: number
  ): Promise<Uint8Array> {
    pkg = { ...pkg };
    verifyChunkLayout(pkg);
    if (
      !Number.isSafeInteger(byteOffset) || !Number.isSafeInteger(byteLength) ||
      byteOffset < 0 || byteLength < 0 || byteLength > pkg.totalBytes - byteOffset
    ) {
      throw new Error(
        `Range [${byteOffset}, ${byteOffset + byteLength}) out of bounds for ${pkg.totalBytes} B`
      );
    }
    // Pin only the requested addresses across awaits, even for a large bank.
    const first = Math.floor(byteOffset / pkg.chunkSizeBytes);
    const end = Math.ceil((byteOffset + byteLength) / pkg.chunkSizeBytes);
    const addresses = pkg.chunkHashes.slice(first, end);
    const out = new Uint8Array(byteLength);
    let remaining = byteLength;
    let cursor = byteOffset;
    let outPos = 0;

    while (remaining > 0) {
      const chunkIdx = Math.floor(cursor / pkg.chunkSizeBytes);
      const inChunkOffset = cursor - chunkIdx * pkg.chunkSizeBytes;
      const chunkHash = addresses[chunkIdx - first];
      if (!chunkHash) {
        throw new Error(`Invalid chunk index ${chunkIdx} for ${pkg.filename}`);
      }
      const chunk = await this.readCachedChunk(chunkHash);
      verifyChunkLength(pkg, chunkIdx, chunk);
      const take = Math.min(remaining, chunk.byteLength - inChunkOffset);
      out.set(chunk.subarray(inChunkOffset, inChunkOffset + take), outPos);
      outPos += take;
      cursor += take;
      remaining -= take;
    }
    return out;
  }

  getStats(): OpfsChunkPagerStats {
    const totalRequests = this.hits + this.misses;
    return {
      hotBytes: this.hotBytes,
      maxHotBytes: this.maxHotBytes,
      cachedChunks: this.cache.size,
      hits: this.hits,
      misses: this.misses,
      evictions: this.evictions,
      bytesReadFromCache: this.bytesReadFromCache,
      bytesReadFromDisk: this.bytesReadFromDisk,
      totalRequests,
      hitRate: totalRequests > 0 ? this.hits / totalRequests : 0,
    };
  }

  clear(): void {
    this.cache.clear();
    this.hotBytes = 0;
  }
}

export interface OpfsUortV2ManifestTelemetry {
  readonly totalDomains: number;
  readonly domainsLoaded: number;
  readonly addressableParams: number;
  readonly totalPackageBytes: number;
  readonly hotCoreBytes: number;
  readonly effectiveBitsPerWeight: number;
  readonly activeDomainNames?: readonly string[];
}

export interface OpfsP4ServingMeta {
  readonly vocabSize: number;
  readonly csrActive: boolean;
  readonly csrTopK: number;
  readonly mtpHeads: number;
  readonly mtpAcceptRate: number | null;
  readonly mtpTokPerCycle: number | null;
}

export interface OpfsParallelPoolTelemetry {
  readonly workersUsed: number;
  readonly mode: 'shared-sab' | 'worker-pool' | 'single-worker' | 'idle';
  readonly aggregateTokensPerSec: number | null;
}

export interface OpfsRuntimeTelemetrySnapshot {
  readonly pager: OpfsChunkPagerStats;
  readonly activeTileBank: {
    readonly filename: string;
    readonly opfsPackageId?: string;
    readonly fileBytes: number;
    readonly verified: boolean;
    readonly verifyMs: number;
    readonly matrixCount: number;
    readonly compression: OpfsTileBankStats;
  } | null;
  readonly uortV2Manifest?: OpfsUortV2ManifestTelemetry | null;
  readonly p4ServingMeta?: OpfsP4ServingMeta | null;
  readonly parallelPool?: OpfsParallelPoolTelemetry | null;
  readonly decodeBatchSize: number;
  readonly totalBatchedTokens: number;
  readonly totalDecodeBatches: number;
  readonly source: 'worker' | 'main' | 'idle';
  readonly updatedAtIso: string;
}

function createInitialOpfsRuntimeTelemetry(): OpfsRuntimeTelemetrySnapshot {
  return {
    pager: {
      hotBytes: 0,
      maxHotBytes: DEFAULT_HOT_CACHE_BUDGET_BYTES,
      cachedChunks: 0,
      hits: 0,
      misses: 0,
      evictions: 0,
      bytesReadFromCache: 0,
      bytesReadFromDisk: 0,
      totalRequests: 0,
      hitRate: 0,
    },
    activeTileBank: null,
    uortV2Manifest: null,
    p4ServingMeta: null,
    parallelPool: null,
    decodeBatchSize: 6,
    totalBatchedTokens: 0,
    totalDecodeBatches: 0,
    source: 'idle',
    updatedAtIso: new Date(0).toISOString(),
  };
}

let latestOpfsRuntimeTelemetry: OpfsRuntimeTelemetrySnapshot = createInitialOpfsRuntimeTelemetry();
const opfsTelemetryListeners = new Set<(snap: OpfsRuntimeTelemetrySnapshot) => void>();

export function getLatestOpfsRuntimeTelemetry(): OpfsRuntimeTelemetrySnapshot {
  return latestOpfsRuntimeTelemetry;
}

export function publishOpfsRuntimeTelemetry(
  next: Partial<OpfsRuntimeTelemetrySnapshot>
): OpfsRuntimeTelemetrySnapshot {
  latestOpfsRuntimeTelemetry = {
    ...latestOpfsRuntimeTelemetry,
    ...next,
    updatedAtIso: next.updatedAtIso ?? new Date().toISOString(),
  };
  for (const listener of opfsTelemetryListeners) {
    try {
      listener(latestOpfsRuntimeTelemetry);
    } catch {
      // Listener errors must never disrupt worker or pager updates
    }
  }
  return latestOpfsRuntimeTelemetry;
}

export function subscribeOpfsRuntimeTelemetry(
  listener: (snap: OpfsRuntimeTelemetrySnapshot) => void
): () => void {
  opfsTelemetryListeners.add(listener);
  return () => {
    opfsTelemetryListeners.delete(listener);
  };
}

export function resetOpfsRuntimeTelemetryForTests(): void {
  latestOpfsRuntimeTelemetry = createInitialOpfsRuntimeTelemetry();
}
