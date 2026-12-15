/**
 * Dedicated Browser Web Worker for Sovereign Weight-Converted UOR-R4 Inference & Conversion.
 *
 * Runs:
 *   1. HuggingFace / Local Safetensors -> Z/256Z Ternary Bit-Plane conversion off main thread
 *   2. Chunked IndexedDB offline binary checkpoint caching (`uor-r4-converted-models-db`)
 *   3. Live token-by-token WASM `i32.popcnt` generation with 0 UI freeze (60fps 4D canvas)
 */

import { ChatTurnMessage } from './bpeTokenizer';
import {
  BinarySliceReader,
  ConvertedModelConfig,
  ConvertedUorR4Checkpoint,
  ConvertedUorR4Model,
  createBlobSliceReader,
  deserializeUorR4Binary,
  deserializeUorR4BinaryStream,
  resolveEffectiveMaxCacheLen,
  serializeUorR4BinaryChunks,
} from './convertedUorR4Model';
import {
  ConversionProgressEvent,
  fetchAndConvertHfModelToUorR4,
} from './safetensorsConverter';
import {
  DistilledD11DraftTable,
  parseDistilledD11DraftJson,
} from './speculativeHopfDraft';
import { TernaryPlaneMode } from './ternaryBitPlaneKernel';
import {
  assembleVerifiedExportBlob,
  buildVerifiedExportBlobFromCheckpoint,
  getIndexedDbChunkKey,
  streamRemoteUorR4ToChunkSink,
} from './uorBinaryExport';

const DB_NAME = 'uor-r4-converted-models-db';
const DB_VERSION = 1;
const META_STORE = 'meta';
const CHUNK_STORE = 'chunks';
const CHUNK_SIZE = 16 * 1024 * 1024; // 16 MB IndexedDB chunks

interface StoredModelMeta {
  id: 'active';
  modelId: string;
  config: ConvertedModelConfig;
  totalBytes: number;
  chunkCount: number;
  savedAt: string;
}

interface StoredD11DraftMeta {
  id: 'd11-draft';
  filename: string;
  rawJson: string;
  entryCount: number;
  savedAt: string;
}

function openModelDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB unavailable'));
      return;
    }
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(META_STORE)) {
          db.createObjectStore(META_STORE, { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains(CHUNK_STORE)) {
          db.createObjectStore(CHUNK_STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error('IndexedDB open failed'));
    } catch (err) {
      reject(err instanceof Error ? err : new Error('IndexedDB open failed'));
    }
  });
}

async function saveCheckpointChunksToIndexedDb(
  checkpoint: ConvertedUorR4Checkpoint
): Promise<void> {
  const db = await openModelDb();
  try {
    const stream = serializeUorR4BinaryChunks(checkpoint, CHUNK_SIZE);
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction([META_STORE, CHUNK_STORE], 'readwrite');
      tx.objectStore(CHUNK_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });

    let i = 0;
    for (const chunk of stream.iterateChunks()) {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(CHUNK_STORE, 'readwrite');
        tx.objectStore(CHUNK_STORE).put(chunk.buffer, getIndexedDbChunkKey(i));
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      i++;
    }

    const meta: StoredModelMeta = {
      id: 'active',
      modelId: checkpoint.config.modelId,
      config: checkpoint.config,
      totalBytes: stream.totalBytes,
      chunkCount: i,
      savedAt: new Date().toISOString(),
    };
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(META_STORE, 'readwrite');
      tx.objectStore(META_STORE).put(meta);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

async function saveBinaryToIndexedDb(
  config: ConvertedModelConfig,
  binary: Uint8Array
): Promise<void> {
  const db = await openModelDb();
  try {
    const chunkCount = Math.ceil(binary.byteLength / CHUNK_SIZE);
    // Clear previous chunks first
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction([META_STORE, CHUNK_STORE], 'readwrite');
      tx.objectStore(CHUNK_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });

    for (let i = 0; i < chunkCount; i++) {
      const start = i * CHUNK_SIZE;
      const end = Math.min(binary.byteLength, start + CHUNK_SIZE);
      const slice = binary.slice(start, end);
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(CHUNK_STORE, 'readwrite');
        tx.objectStore(CHUNK_STORE).put(slice.buffer, getIndexedDbChunkKey(i));
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    }

    const meta: StoredModelMeta = {
      id: 'active',
      modelId: config.modelId,
      config,
      totalBytes: binary.byteLength,
      chunkCount,
      savedAt: new Date().toISOString(),
    };
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(META_STORE, 'readwrite');
      tx.objectStore(META_STORE).put(meta);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

async function saveBlobToIndexedDb(
  config: ConvertedModelConfig,
  blob: Blob,
  onProgress?: (percent: number, message: string) => void
): Promise<void> {
  const db = await openModelDb();
  try {
    const chunkCount = Math.ceil(blob.size / CHUNK_SIZE);
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction([META_STORE, CHUNK_STORE], 'readwrite');
      tx.objectStore(CHUNK_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });

    for (let i = 0; i < chunkCount; i++) {
      const start = i * CHUNK_SIZE;
      const end = Math.min(blob.size, start + CHUNK_SIZE);
      const buf = await blob.slice(start, end).arrayBuffer();
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(CHUNK_STORE, 'readwrite');
        tx.objectStore(CHUNK_STORE).put(buf, getIndexedDbChunkKey(i));
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      if (onProgress && (i === chunkCount - 1 || i % 8 === 0)) {
        const pct = 90 + Math.round(((i + 1) / Math.max(1, chunkCount)) * 9);
        onProgress(pct, `Caching offline (${i + 1}/${chunkCount} chunks)…`);
      }
    }

    const meta: StoredModelMeta = {
      id: 'active',
      modelId: config.modelId,
      config,
      totalBytes: blob.size,
      chunkCount,
      savedAt: new Date().toISOString(),
    };
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(META_STORE, 'readwrite');
      tx.objectStore(META_STORE).put(meta);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

async function loadCheckpointFromIndexedDb(
  onProgress?: (percent: number, message: string) => void
): Promise<{
  meta: StoredModelMeta;
  checkpoint: ConvertedUorR4Checkpoint;
} | null> {
  const db = await openModelDb();
  try {
    const meta = await new Promise<StoredModelMeta | undefined>((resolve, reject) => {
      const tx = db.transaction(META_STORE, 'readonly');
      const req = tx.objectStore(META_STORE).get('active');
      req.onsuccess = () => resolve(req.result as StoredModelMeta | undefined);
      req.onerror = () => reject(req.error);
    });
    if (!meta || meta.chunkCount <= 0 || meta.totalBytes <= 0) return null;

    // Stream individual tensors across 16 MB IndexedDB chunks so >2 GB checkpoints restore cleanly
    let cachedChunkIdx = -1;
    let cachedChunkBytes: Uint8Array | null = null;

    const getChunk = async (idx: number): Promise<Uint8Array> => {
      if (idx === cachedChunkIdx && cachedChunkBytes) return cachedChunkBytes;
      const buf = await new Promise<ArrayBuffer | undefined>((resolve, reject) => {
        const tx = db.transaction(CHUNK_STORE, 'readonly');
        const key = getIndexedDbChunkKey(idx);
        const req = tx.objectStore(CHUNK_STORE).get(key);
        req.onsuccess = () => resolve(req.result as ArrayBuffer | undefined);
        req.onerror = () => reject(req.error);
      });
      if (!buf) {
        throw new Error(`Missing IndexedDB checkpoint ${getIndexedDbChunkKey(idx)}`);
      }
      cachedChunkIdx = idx;
      cachedChunkBytes = new Uint8Array(buf);
      return cachedChunkBytes;
    };

    const reader: BinarySliceReader = {
      byteLength: meta.totalBytes,
      async readSlice(offset: number, length: number): Promise<ArrayBuffer> {
        const out = new Uint8Array(length);
        let written = 0;
        let cursor = offset;
        while (written < length) {
          const chunkIdx = Math.floor(cursor / CHUNK_SIZE);
          const chunkOffset = cursor - chunkIdx * CHUNK_SIZE;
          const chunk = await getChunk(chunkIdx);
          const take = Math.min(length - written, chunk.byteLength - chunkOffset);
          if (take <= 0) {
            throw new Error(`Unexpected EOF reading IndexedDB chunk-${chunkIdx}`);
          }
          out.set(chunk.subarray(chunkOffset, chunkOffset + take), written);
          written += take;
          cursor += take;
        }
        return out.buffer;
      },
    };

    const checkpoint = await deserializeUorR4BinaryStream(reader, onProgress);
    return { meta, checkpoint };
  } finally {
    db.close();
  }
}

async function clearIndexedDbModel(): Promise<void> {
  const db = await openModelDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction([META_STORE, CHUNK_STORE], 'readwrite');
      tx.objectStore(META_STORE).clear();
      tx.objectStore(CHUNK_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

async function saveDistilledDraftToIndexedDb(
  filename: string,
  rawJson: string,
  entryCount: number
): Promise<void> {
  const db = await openModelDb();
  try {
    const record: StoredD11DraftMeta = {
      id: 'd11-draft',
      filename,
      rawJson,
      entryCount,
      savedAt: new Date().toISOString(),
    };
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(META_STORE, 'readwrite');
      tx.objectStore(META_STORE).put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

async function loadDistilledDraftFromIndexedDb(): Promise<StoredD11DraftMeta | null> {
  const db = await openModelDb();
  try {
    const rec = await new Promise<StoredD11DraftMeta | undefined>((resolve, reject) => {
      const tx = db.transaction(META_STORE, 'readonly');
      const req = tx.objectStore(META_STORE).get('d11-draft');
      req.onsuccess = () => resolve(req.result as StoredD11DraftMeta | undefined);
      req.onerror = () => reject(req.error);
    });
    return rec && typeof rec.rawJson === 'string' ? rec : null;
  } finally {
    db.close();
  }
}

async function clearDistilledDraftFromIndexedDb(): Promise<void> {
  const db = await openModelDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(META_STORE, 'readwrite');
      tx.objectStore(META_STORE).delete('d11-draft');
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

// Worker state
let activeModel: ConvertedUorR4Model | null = null;
let activeCheckpoint: ConvertedUorR4Checkpoint | null = null;
let activeDistilledDraft: DistilledD11DraftTable | null = null;
let activeDistilledDraftName: string | null = null;
let activeSavedOffline = false;
let abortGeneration = false;
let abortPrewarm = false;
let prewarmPromise: Promise<void> | null = null;
let convertAbortController: AbortController | null = null;

function applyActiveDistilledDraftToModel(): void {
  if (!activeModel) return;
  if (activeDistilledDraft) {
    activeModel.setDistilledDraftTable(activeDistilledDraft);
  }
}

function resolveKvCacheLen(ckpt: ConvertedUorR4Checkpoint): number {
  // Tiled online FlashDecoding removes the old 3,072 workgroup shared-memory wall!
  // Unlocks Gemma-4 E4B (KV-shared across layers 24–41) to 4,096 tokens even when QAT exported maxSeqLen=1024.
  return resolveEffectiveMaxCacheLen(ckpt.config);
}

function post(msg: Record<string, unknown>, transfer?: Transferable[]) {
  if (transfer && transfer.length > 0) {
    (self as unknown as Worker).postMessage(msg, transfer);
  } else {
    (self as unknown as Worker).postMessage(msg);
  }
}

function sendStatus(savedOffline: boolean) {
  activeSavedOffline = savedOffline;
  post({
    type: 'status',
    loaded: Boolean(activeModel),
    config: activeModel?.config ?? null,
    backend: activeModel?.backend ?? null,
    savedOffline,
    distilledDraftEntries: activeDistilledDraft?.entries.size ?? 0,
    distilledDraftFilename: activeDistilledDraftName,
  });
}

self.onmessage = async (event: MessageEvent) => {
  const data = event.data as Record<string, unknown>;
  const reqId = data.reqId as number | undefined;

  try {
    if (data.type === 'restore-offline') {
      try {
        const storedDraft = await loadDistilledDraftFromIndexedDb();
        if (storedDraft) {
          const parsedDraft = parseDistilledD11DraftJson(storedDraft.rawJson);
          activeDistilledDraft = parsedDraft.table;
          activeDistilledDraftName = storedDraft.filename;
        }
      } catch {
        activeDistilledDraft = null;
        activeDistilledDraftName = null;
      }

      let stored: { meta: StoredModelMeta; checkpoint: ConvertedUorR4Checkpoint } | null = null;
      try {
        stored = await loadCheckpointFromIndexedDb((percent, message) => {
          post({
            type: 'progress',
            event: {
              phase: 'caching',
              message,
              percent,
            } satisfies ConversionProgressEvent,
          });
        });
      } catch {
        stored = null;
      }
      if (!stored) {
        sendStatus(false);
        post({ type: 'response', reqId, ok: true, restored: false });
        return;
      }
      post({
        type: 'progress',
        event: {
          phase: 'caching',
          message: `Initializing WebGPU/WASM for ${stored.meta.modelId} (${(stored.meta.totalBytes / 1048576).toFixed(0)} MB)…`,
          percent: 88,
        } satisfies ConversionProgressEvent,
      });
      activeModel?.dispose();
      const ckpt = stored.checkpoint;
      activeCheckpoint = ckpt;
      activeModel = new ConvertedUorR4Model(ckpt, resolveKvCacheLen(ckpt), { deferWasm: true });
      applyActiveDistilledDraftToModel();
      const hasGpu = await activeModel.initWebGpu();
      if (hasGpu) {
        activeModel.releaseGpuResidentCpuWeights();
      } else {
        activeModel.initWasmFallback();
      }
      sendStatus(true);
      post({
        type: 'response',
        reqId,
        ok: true,
        restored: true,
        config: ckpt.config,
        backend: activeModel.backend,
      });
      return;
    }

    if (data.type === 'convert-hf') {
      const repoId = String(data.repoId || 'HuggingFaceTB/SmolLM2-135M-Instruct');
      const numPlanes = (data.numPlanes === 1 ? 1 : 3) as TernaryPlaneMode;
      convertAbortController?.abort();
      convertAbortController = new AbortController();

      const ckpt = await fetchAndConvertHfModelToUorR4(
        repoId,
        numPlanes,
        (ev) => post({ type: 'progress', event: ev }),
        convertAbortController.signal
      );

      post({
        type: 'progress',
        event: {
          phase: 'caching',
          message: `Initializing WebGPU countOneBits / WASM 4× popcnt & caching ${(ckpt.config.convertedBytes / 1048576).toFixed(1)} MB offline...`,
          percent: 96,
          avgSnrDb: ckpt.config.avgSnrDb,
        } satisfies ConversionProgressEvent,
      });

      activeModel?.dispose();
      activeCheckpoint = ckpt;
      activeModel = new ConvertedUorR4Model(ckpt, resolveKvCacheLen(ckpt), { deferWasm: true });
      applyActiveDistilledDraftToModel();
      const hasGpu = await activeModel.initWebGpu();
      if (!hasGpu) activeModel.initWasmFallback();

      let savedOffline = false;
      try {
        await saveCheckpointChunksToIndexedDb(ckpt);
        savedOffline = true;
      } catch {
        savedOffline = false;
      }
      if (hasGpu && savedOffline) {
        activeModel.releaseGpuResidentCpuWeights();
      }

      post({
        type: 'progress',
        event: {
          phase: 'ready',
          message: `Ready offline · ${ckpt.config.modelId} (${(ckpt.config.convertedBytes / 1048576).toFixed(1)} MB · ${activeModel.backend})`,
          percent: 100,
          avgSnrDb: ckpt.config.avgSnrDb,
        } satisfies ConversionProgressEvent,
      });

      sendStatus(savedOffline);
      post({
        type: 'response',
        reqId,
        ok: true,
        config: ckpt.config,
        backend: activeModel.backend,
        savedOffline,
      });
      return;
    }

    if (data.type === 'import-file') {
      const file = data.file as Blob | undefined;
      if (!file) {
        throw new Error('Missing local .uor-r4 file handle.');
      }
      const totalMb = (file.size / 1048576).toFixed(0);
      post({
        type: 'progress',
        event: {
          phase: 'caching',
          message: `Opening .uor-r4 binary (${totalMb} MB) with streaming File.slice() reader…`,
          percent: 3,
        } satisfies ConversionProgressEvent,
      });
      abortPrewarm = true;
      if (prewarmPromise) await prewarmPromise.catch(() => {});
      activeModel?.dispose();
      activeModel = null;
      activeCheckpoint = null;

      const reader = createBlobSliceReader(file);
      const ckpt = await deserializeUorR4BinaryStream(reader, (percent, message) => {
        post({
          type: 'progress',
          event: {
            phase: 'caching',
            message,
            percent,
          } satisfies ConversionProgressEvent,
        });
      });

      post({
        type: 'progress',
        event: {
          phase: 'caching',
          message: `Uploading ${ckpt.config.modelId.split('/').pop()} to WebGPU / WASM SIMD128…`,
          percent: 84,
          avgSnrDb: ckpt.config.avgSnrDb,
        } satisfies ConversionProgressEvent,
      });

      activeCheckpoint = ckpt;
      activeModel = new ConvertedUorR4Model(ckpt, resolveKvCacheLen(ckpt), { deferWasm: true });
      applyActiveDistilledDraftToModel();
      const hasGpu = await activeModel.initWebGpu();
      if (!hasGpu) activeModel.initWasmFallback();

      let savedOffline = false;
      try {
        await saveBlobToIndexedDb(ckpt.config, file, (percent, message) => {
          post({
            type: 'progress',
            event: {
              phase: 'caching',
              message,
              percent,
              avgSnrDb: ckpt.config.avgSnrDb,
            } satisfies ConversionProgressEvent,
          });
        });
        savedOffline = true;
      } catch {
        // Large checkpoints (>2 GB) may exceed browser disk quota; keep loaded in RAM/GPU cleanly
        savedOffline = false;
      }
      if (hasGpu) {
        activeModel.releaseGpuResidentCpuWeights();
      }

      post({
        type: 'progress',
        event: {
          phase: 'ready',
          message: `Ready · ${ckpt.config.modelId.split('/').pop()} (${totalMb} MB · ${activeModel.backend}${savedOffline ? ' · cached offline' : ''})`,
          percent: 100,
          avgSnrDb: ckpt.config.avgSnrDb,
        } satisfies ConversionProgressEvent,
      });

      sendStatus(savedOffline);
      post({
        type: 'response',
        reqId,
        ok: true,
        config: ckpt.config,
        backend: activeModel.backend,
        savedOffline,
      });
      return;
    }

    if (data.type === 'import-url') {
      const url = String(data.url || '');
      abortPrewarm = true;
      if (prewarmPromise) await prewarmPromise.catch(() => {});
      activeModel?.dispose();
      activeModel = null;
      activeCheckpoint = null;

      convertAbortController?.abort();
      convertAbortController = new AbortController();

      let idbAvailable = true;
      let db: IDBDatabase | null = null;
      const memoryFallbackChunks: Uint8Array[] = [];

      try {
        db = await openModelDb();
        await new Promise<void>((resolve, reject) => {
          const tx = db!.transaction([META_STORE, CHUNK_STORE], 'readwrite');
          tx.objectStore(META_STORE).clear();
          tx.objectStore(CHUNK_STORE).clear();
          tx.oncomplete = () => resolve();
          tx.onerror = () => reject(tx.error);
        });
      } catch {
        idbAvailable = false;
        db?.close();
        db = null;
      }

      try {
        const downloaded = await streamRemoteUorR4ToChunkSink({
          url,
          chunkSize: CHUNK_SIZE,
          signal: convertAbortController.signal,
          onChunk: async (chunkIdx, chunkBytes) => {
            if (idbAvailable && db) {
              try {
                await new Promise<void>((resolve, reject) => {
                  const tx = db!.transaction(CHUNK_STORE, 'readwrite');
                  tx.objectStore(CHUNK_STORE).put(
                    chunkBytes.buffer,
                    getIndexedDbChunkKey(chunkIdx)
                  );
                  tx.oncomplete = () => resolve();
                  tx.onerror = () => reject(tx.error);
                });
                return;
              } catch {
                // Disk quota exceeded mid-stream — degrade cleanly to in-memory Blob fallback
                idbAvailable = false;
                for (let prevIdx = 0; prevIdx < chunkIdx; prevIdx++) {
                  const prevBuf = await new Promise<ArrayBuffer | undefined>((resolve, reject) => {
                    const tx = db!.transaction(CHUNK_STORE, 'readonly');
                    const req = tx.objectStore(CHUNK_STORE).get(getIndexedDbChunkKey(prevIdx));
                    req.onsuccess = () => resolve(req.result as ArrayBuffer | undefined);
                    req.onerror = () => reject(req.error);
                  });
                  if (prevBuf) memoryFallbackChunks.push(new Uint8Array(prevBuf));
                }
                db.close();
                db = null;
              }
            }
            memoryFallbackChunks.push(chunkBytes);
          },
          onProgress: (percent, message) => {
            post({
              type: 'progress',
              event: {
                phase: 'downloading',
                message,
                percent,
              } satisfies ConversionProgressEvent,
            });
          },
        });

        let reader: BinarySliceReader;
        if (idbAvailable && db) {
          let cachedIdx = -1;
          let cachedBytes: Uint8Array | null = null;
          const activeDb = db;
          const getIdbChunk = async (idx: number): Promise<Uint8Array> => {
            if (idx === cachedIdx && cachedBytes) return cachedBytes;
            const buf = await new Promise<ArrayBuffer | undefined>((resolve, reject) => {
              const tx = activeDb.transaction(CHUNK_STORE, 'readonly');
              const req = tx.objectStore(CHUNK_STORE).get(getIndexedDbChunkKey(idx));
              req.onsuccess = () => resolve(req.result as ArrayBuffer | undefined);
              req.onerror = () => reject(req.error);
            });
            if (!buf) {
              throw new Error(`Missing downloaded chunk ${getIndexedDbChunkKey(idx)}`);
            }
            cachedIdx = idx;
            cachedBytes = new Uint8Array(buf);
            return cachedBytes;
          };
          reader = {
            byteLength: downloaded.totalBytes,
            async readSlice(offset: number, length: number): Promise<ArrayBuffer> {
              const out = new Uint8Array(length);
              let written = 0;
              let cursor = offset;
              while (written < length) {
                const chunkIdx = Math.floor(cursor / CHUNK_SIZE);
                const chunkOffset = cursor - chunkIdx * CHUNK_SIZE;
                const chunk = await getIdbChunk(chunkIdx);
                const take = Math.min(length - written, chunk.byteLength - chunkOffset);
                if (take <= 0) {
                  throw new Error(`Unexpected EOF reading ${getIndexedDbChunkKey(chunkIdx)}`);
                }
                out.set(chunk.subarray(chunkOffset, chunkOffset + take), written);
                written += take;
                cursor += take;
              }
              return out.buffer;
            },
          };
        } else {
          const fallbackBlob = new Blob(memoryFallbackChunks as unknown as BlobPart[], {
            type: 'application/octet-stream',
          });
          reader = createBlobSliceReader(fallbackBlob);
        }

        const ckpt = await deserializeUorR4BinaryStream(reader, (pct, message) => {
          post({
            type: 'progress',
            event: {
              phase: 'caching',
              message,
              percent: 76 + Math.round((pct / 100) * 14),
            } satisfies ConversionProgressEvent,
          });
        });

        let savedOffline = false;
        if (idbAvailable && db) {
          try {
            const meta: StoredModelMeta = {
              id: 'active',
              modelId: ckpt.config.modelId,
              config: ckpt.config,
              totalBytes: downloaded.totalBytes,
              chunkCount: downloaded.chunkCount,
              savedAt: new Date().toISOString(),
            };
            await new Promise<void>((resolve, reject) => {
              const tx = db!.transaction(META_STORE, 'readwrite');
              tx.objectStore(META_STORE).put(meta);
              tx.oncomplete = () => resolve();
              tx.onerror = () => reject(tx.error);
            });
            savedOffline = true;
          } catch {
            savedOffline = false;
          }
        }

        post({
          type: 'progress',
          event: {
            phase: 'caching',
            message: `Uploading ${ckpt.config.modelId.split('/').pop()} to WebGPU / WASM SIMD128…`,
            percent: 93,
            avgSnrDb: ckpt.config.avgSnrDb,
          } satisfies ConversionProgressEvent,
        });

        activeCheckpoint = ckpt;
        activeModel = new ConvertedUorR4Model(ckpt, resolveKvCacheLen(ckpt), { deferWasm: true });
        applyActiveDistilledDraftToModel();
        const hasGpu = await activeModel.initWebGpu();
        if (!hasGpu) activeModel.initWasmFallback();
        if (hasGpu) {
          activeModel.releaseGpuResidentCpuWeights();
        }

        const totalMb = (downloaded.totalBytes / 1048576).toFixed(0);
        post({
          type: 'progress',
          event: {
            phase: 'ready',
            message: `Ready · ${ckpt.config.modelId.split('/').pop()} (${totalMb} MB · ${activeModel.backend}${savedOffline ? ' · cached offline' : ''})`,
            percent: 100,
            avgSnrDb: ckpt.config.avgSnrDb,
          } satisfies ConversionProgressEvent,
        });

        sendStatus(savedOffline);
        post({
          type: 'response',
          reqId,
          ok: true,
          config: ckpt.config,
          backend: activeModel.backend,
          savedOffline,
        });
        return;
      } finally {
        convertAbortController = null;
        db?.close();
      }
    }

    if (data.type === 'import-binary') {
      const buf = data.buffer as ArrayBuffer;
      const bytes = new Uint8Array(buf);
      post({
        type: 'progress',
        event: {
          phase: 'caching',
          message: `Loading local .uor-r4 binary (${(bytes.byteLength / 1048576).toFixed(1)} MB) & uploading to WebGPU/WASM...`,
          percent: 50,
        } satisfies ConversionProgressEvent,
      });
      activeModel?.dispose();
      const ckpt = deserializeUorR4Binary(bytes);
      activeCheckpoint = ckpt;
      activeModel = new ConvertedUorR4Model(ckpt, resolveKvCacheLen(ckpt), { deferWasm: true });
      applyActiveDistilledDraftToModel();
      const hasGpu = await activeModel.initWebGpu();
      if (!hasGpu) activeModel.initWasmFallback();

      let savedOffline = false;
      try {
        await saveBinaryToIndexedDb(ckpt.config, bytes);
        savedOffline = true;
      } catch {
        savedOffline = false;
      }
      if (hasGpu && savedOffline) {
        activeModel.releaseGpuResidentCpuWeights();
      }

      sendStatus(savedOffline);
      post({
        type: 'response',
        reqId,
        ok: true,
        config: ckpt.config,
        backend: activeModel.backend,
        savedOffline,
      });
      return;
    }

    if (data.type === 'export-binary') {
      if (!activeCheckpoint) {
        post({ type: 'response', reqId, ok: false, error: 'No converted UOR-R4 model loaded.' });
        return;
      }
      const filename = `${activeCheckpoint.config.modelId.replace(/[^a-zA-Z0-9._-]+/g, '_')}.uor-r4.bin`;
      const emitExportProgress = (percent: number, message: string) => {
        post({
          type: 'progress',
          event: {
            phase: 'caching',
            message,
            percent,
          } satisfies ConversionProgressEvent,
        });
      };

      if (activeModel?.hasReleasedCpuWeights) {
        // Reconstruct a verified multi-part Blob straight from IndexedDB offline cache
        // using the canonical `chunk-${i}` keys (no monolithic 1–3 GB ArrayBuffer spike).
        const db = await openModelDb();
        try {
          const meta = await new Promise<StoredModelMeta | undefined>((resolve, reject) => {
            const tx = db.transaction(META_STORE, 'readonly');
            const req = tx.objectStore(META_STORE).get('active');
            req.onsuccess = () => resolve(req.result as StoredModelMeta | undefined);
            req.onerror = () => reject(req.error);
          });
          if (!meta || meta.chunkCount <= 0 || meta.totalBytes <= 0) {
            post({
              type: 'response',
              reqId,
              ok: false,
              error: 'Model weights are GPU-only in VRAM without an offline cache copy to export.',
            });
            return;
          }
          if (meta.modelId !== activeCheckpoint.config.modelId) {
            post({
              type: 'response',
              reqId,
              ok: false,
              error: `Offline cache holds "${meta.modelId}" instead of active model "${activeCheckpoint.config.modelId}". Re-convert or reload the model before exporting.`,
            });
            return;
          }

          const exported = await assembleVerifiedExportBlob({
            chunkCount: meta.chunkCount,
            expectedTotalBytes: meta.totalBytes,
            readChunk: (_idx, key) =>
              new Promise<ArrayBuffer | undefined>((resolve, reject) => {
                const tx = db.transaction(CHUNK_STORE, 'readonly');
                const req = tx.objectStore(CHUNK_STORE).get(key);
                req.onsuccess = () => resolve(req.result as ArrayBuffer | undefined);
                req.onerror = () => reject(req.error);
              }),
            onProgress: emitExportProgress,
          });

          post({
            type: 'response',
            reqId,
            ok: true,
            filename,
            blob: exported.blob,
            totalBytes: exported.totalBytes,
            version: exported.version,
          });
          return;
        } finally {
          db.close();
        }
      }

      const exported = buildVerifiedExportBlobFromCheckpoint(
        activeCheckpoint,
        CHUNK_SIZE,
        emitExportProgress
      );
      post({
        type: 'response',
        reqId,
        ok: true,
        filename,
        blob: exported.blob,
        totalBytes: exported.totalBytes,
        version: exported.version,
      });
      return;
    }

    if (data.type === 'load-d11-draft') {
      const file = data.file as Blob | undefined;
      const filename =
        typeof data.filename === 'string' && data.filename.trim()
          ? data.filename.trim()
          : 'd11-draft.json';
      const rawJson = file ? await file.text() : String(data.jsonText ?? '');
      const parsed = parseDistilledD11DraftJson(rawJson);
      activeDistilledDraft = parsed.table;
      activeDistilledDraftName = filename;
      if (activeModel) {
        activeModel.setDistilledDraftTable(parsed.table);
      }
      try {
        await saveDistilledDraftToIndexedDb(filename, rawJson, parsed.entryCount);
      } catch {
        // Keep active in RAM even if storage quota is full
      }
      sendStatus(activeSavedOffline);
      post({
        type: 'response',
        reqId,
        ok: true,
        entryCount: parsed.entryCount,
        filename,
        format: parsed.format,
      });
      return;
    }

    if (data.type === 'clear-d11-draft') {
      activeDistilledDraft = null;
      activeDistilledDraftName = null;
      if (activeModel) {
        activeModel.setDistilledDraftTable(undefined);
      }
      try {
        await clearDistilledDraftFromIndexedDb();
      } catch {
        // Ignore storage error
      }
      sendStatus(activeSavedOffline);
      post({ type: 'response', reqId, ok: true });
      return;
    }

    if (data.type === 'clear-offline') {
      abortPrewarm = true;
      if (prewarmPromise) await prewarmPromise.catch(() => {});
      await clearIndexedDbModel();
      activeModel?.dispose();
      activeModel = null;
      activeCheckpoint = null;
      activeDistilledDraft = null;
      activeDistilledDraftName = null;
      sendStatus(false);
      post({ type: 'response', reqId, ok: true });
      return;
    }

    if (data.type === 'reset-conversation') {
      abortPrewarm = true;
      if (prewarmPromise) await prewarmPromise.catch(() => {});
      activeModel?.resetConversation();
      post({ type: 'response', reqId, ok: true });
      return;
    }

    if (data.type === 'abort') {
      abortGeneration = true;
      abortPrewarm = true;
      convertAbortController?.abort();
      return;
    }

    if (data.type === 'prewarm') {
      if (!activeModel) {
        post({ type: 'response', reqId, ok: true, prewarmedTokens: 0, totalTokens: 0, skipped: true });
        return;
      }
      abortPrewarm = true;
      if (prewarmPromise) await prewarmPromise.catch(() => {});
      abortPrewarm = false;
      const systemPrompt = String(data.systemPrompt ?? '');
      const useEpanechnikovSparsemax = Boolean(data.useEpanechnikovSparsemax ?? true);
      const preserve4DHopfFiber = Boolean(data.preserve4DHopfFiber ?? true);
      let summary = { prewarmedTokens: 0, totalTokens: 0, elapsedMs: 0, aborted: false };
      const run = activeModel
        .prewarmSystemPromptAsync(systemPrompt, {
          useEpanechnikovSparsemax,
          preserve4DHopfFiber,
          shouldAbort: () => abortPrewarm,
          onProgress: (done, total) => {
            post({ type: 'prewarm-progress', reqId, done, total });
          },
        })
        .then((res) => {
          summary = res;
        })
        .finally(() => {
          if (prewarmPromise === run) prewarmPromise = null;
        });
      prewarmPromise = run;
      await run;
      post({ type: 'response', reqId, ok: true, ...summary });
      return;
    }

    if (data.type === 'warm-draft') {
      const entries = activeModel ? activeModel.seedDraftWorkspaceText(String(data.text ?? '')) : 0;
      post({ type: 'response', reqId, ok: true, entries });
      return;
    }

    if (data.type === 'generate') {
      if (!activeModel) {
        post({ type: 'response', reqId, ok: false, error: 'No converted UOR-R4 model loaded yet.' });
        return;
      }
      // Immediately pause any in-flight background pre-warm while keeping already-warmed prefix!
      abortPrewarm = true;
      if (prewarmPromise) {
        await prewarmPromise.catch(() => {});
      }
      abortGeneration = false;
      const messages = data.messages as ChatTurnMessage[];
      const maxNewTokens = Number(data.maxNewTokens ?? 1024);
      const temperature = Number(data.temperature ?? 0.35);
      const topP = Number(data.topP ?? 0.9);
      const useEpanechnikovSparsemax = Boolean(data.useEpanechnikovSparsemax ?? true);
      const preserve4DHopfFiber = Boolean(data.preserve4DHopfFiber ?? true);
      const useSpeculativeD11 =
        data.useSpeculativeD11 !== undefined ? Boolean(data.useSpeculativeD11) : undefined;
      const thinkingBudget =
        typeof data.thinkingBudget === 'number' && Number.isFinite(data.thinkingBudget)
          ? data.thinkingBudget
          : null;
      const allowedToolNames = Array.isArray(data.allowedToolNames)
        ? (data.allowedToolNames as string[])
        : undefined;
      const forcedAssistantPrefix =
        typeof data.forcedAssistantPrefix === 'string' && data.forcedAssistantPrefix.length > 0
          ? data.forcedAssistantPrefix
          : undefined;
      const stopOnToolCallClose =
        data.stopOnToolCallClose !== undefined ? Boolean(data.stopOnToolCallClose) : undefined;

      const res = await activeModel.generateChatAsync(messages, {
        maxNewTokens,
        temperature,
        topK: 40,
        topP,
        repetitionPenalty: 1.07,
        frequencyPenalty: 0.03,
        useEpanechnikovSparsemax,
        preserve4DHopfFiber,
        useSpeculativeD11,
        thinkingBudget,
        allowedToolNames,
        forcedAssistantPrefix,
        stopOnToolCallClose,
        shouldAbort: () => abortGeneration,
        onPrefillProgress: (done, total, cachedPrefix) => {
          post({ type: 'prefill', reqId, done, total, cachedPrefix });
        },
        onToken: (ev) => {
          post({ type: 'token', reqId, event: ev });
        },
      });

      post({ type: 'response', reqId, ok: true, result: res });
      return;
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    post({ type: 'response', reqId, ok: false, error: message });
  }
};
