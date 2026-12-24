/**
 * Dedicated Web Worker for 40-Layer Pure-Integer `UORQ40` Serving (`uor_r4_q40_wasm.wasm` + OPFS).
 *
 * Streams all 44 model shards from HuggingFace directly to Origin Private File System
 * (`uor-q40-models/<modelId>/<path>`) via `FileSystemSyncAccessHandle` (zero multi-GB JS RAM copies,
 * automatic resume on reload), then executes the exact `uor-r4-q40-wasm` (`+simd128`) binary with
 * synchronous on-demand shard reads (`ple_hybrid` + `moe_L00..L39` stay strictly on OPFS disk).
 */

import type {
  UorQ40CacheInfo,
  UorQ40DownloadProgress,
  UorQ40GenerateResult,
  UorQ40LoadedInfo,
  UorQ40Manifest,
  UorQ40ManifestFile,
} from './uorQ40Client.ts';
import { UorQ40WebGpuEngine, qwen4Config35B } from './uorQ40WebGpu.ts';

interface WasmExports {
  memory: WebAssembly.Memory;
  q40_alloc: (len: number) => number;
  q40_free: (ptr: number, len: number) => void;
  q40_init: (hotLen: number, vocabLen: number, tokLen: number, maxCtx: number) => number;
  q40_init_tokenizer_only: (tokLen: number) => number;
  q40_reset: () => number;
  q40_tokenize: (utf8Ptr: number, utf8Len: number, outIdsPtr: number, maxIds: number) => number;
  q40_detokenize_one: (tokId: number, outUtf8Ptr: number, maxBytes: number) => number;
  q40_step: (tokId: number, computeNext: number, qsaMode: number) => number;
  q40_step_fnv1a64: (tokId: number, qsaMode: number) => bigint;
}

interface SyncAccessHandle {
  getSize(): number;
  read(buffer: ArrayBufferView, options?: { at?: number }): number;
  write(buffer: ArrayBufferView, options?: { at?: number }): number;
  truncate(newSize: number): void;
  flush(): void;
  close(): void;
}

interface OpfsFileHandle {
  createSyncAccessHandle(): Promise<SyncAccessHandle>;
  getFile(): Promise<File>;
}

const OPFS_ROOT_DIR = 'uor-q40-models';
const EOS_IM_END = 248046;
const EOS_EOT = 248044;

let wasmEx: WasmExports | null = null;
let gpuEngine: UorQ40WebGpuEngine | null = null;
let openHandles: SyncAccessHandle[] = [];
let loadedManifest: UorQ40Manifest | null = null;
let abortFlag = false;

const te = new TextEncoder();
const td = new TextDecoder();

function post(msg: unknown): void {
  (self as unknown as { postMessage: (m: unknown) => void }).postMessage(msg);
}

async function getModelDir(modelId: string, create: boolean): Promise<FileSystemDirectoryHandle> {
  if (typeof navigator === 'undefined' || !navigator.storage?.getDirectory) {
    throw new Error('OPFS (Origin Private File System) is not supported in this browser.');
  }
  const root = await navigator.storage.getDirectory();
  const base = await root.getDirectoryHandle(OPFS_ROOT_DIR, { create });
  return base.getDirectoryHandle(modelId, { create });
}

function manifestBaseUrl(manifestUrl: string): string {
  const idx = manifestUrl.lastIndexOf('/');
  return idx >= 0 ? manifestUrl.slice(0, idx + 1) : manifestUrl;
}

async function fetchManifest(manifestUrl: string): Promise<UorQ40Manifest> {
  const res = await fetch(manifestUrl, { cache: 'no-cache' });
  if (!res.ok) {
    throw new Error(`Failed to fetch manifest (${res.status}): ${manifestUrl}`);
  }
  const json = (await res.json()) as UorQ40Manifest;
  if (json.schema !== 'uorq40-package/1' || !Array.isArray(json.files) || json.files.length === 0) {
    throw new Error('Invalid uorq40-package/1 manifest.');
  }
  return json;
}

function qsaModeToCode(mode: UorQ40Manifest['qsaMode']): number {
  if (mode === 'cubic') return 0;
  if (mode === 'ratpoly8') return 1;
  return 2; // ratpoly16
}

function closeAllHandles(): void {
  if (gpuEngine) {
    try {
      gpuEngine.dispose();
    } catch {
      // ignore dispose errors
    }
    gpuEngine = null;
  }
  for (const h of openHandles) {
    try {
      h.close();
    } catch {
      // ignore close errors
    }
  }
  openHandles = [];
  wasmEx = null;
  loadedManifest = null;
}

function mapManifestToHandles(manifest: UorQ40Manifest): UorQ40ManifestFile[] {
  const byRole = (role: UorQ40ManifestFile['role']) => manifest.files.find((f) => f.role === role);
  const hot = byRole('hot_core');
  const vocab = byRole('vocab');
  const tok = byRole('tokenizer');
  const ple = byRole('ple_hybrid');
  if (!hot || !vocab || !tok || !ple) {
    throw new Error('Manifest missing required core files (hot_core, vocab, tokenizer, ple_hybrid).');
  }
  const ordered: UorQ40ManifestFile[] = [hot, vocab, tok, ple];
  for (let il = 0; il < manifest.nLayer; il++) {
    const shard = manifest.files.find((f) => f.role === 'moe_shard' && f.layer === il);
    if (!shard) {
      throw new Error(`Manifest missing MoE shard for layer ${il}.`);
    }
    ordered.push(shard);
  }
  return ordered;
}

async function handleCheckCache(reqId: number, manifestUrl: string): Promise<void> {
  if (typeof navigator === 'undefined' || !navigator.storage?.getDirectory) {
    post({
      type: 'cache_info',
      reqId,
      info: {
        modelId: '',
        supported: false,
        cachedFiles: 0,
        totalFiles: 0,
        cachedBytes: 0,
        totalBytes: 0,
        complete: false,
      } satisfies UorQ40CacheInfo,
    });
    return;
  }
  const manifest = await fetchManifest(manifestUrl);
  let cachedFiles = 0;
  let cachedBytes = 0;
  try {
    const dir = await getModelDir(manifest.id, false);
    for (const f of manifest.files) {
      try {
        const fh = await dir.getFileHandle(f.path, { create: false });
        const file = await fh.getFile();
        if (file.size === f.bytes) {
          cachedFiles++;
          cachedBytes += f.bytes;
        }
      } catch {
        // missing
      }
    }
  } catch {
    // dir does not exist yet
  }
  post({
    type: 'cache_info',
    reqId,
    info: {
      modelId: manifest.id,
      supported: true,
      cachedFiles,
      totalFiles: manifest.files.length,
      cachedBytes,
      totalBytes: manifest.totalBytes,
      complete: cachedFiles === manifest.files.length,
    } satisfies UorQ40CacheInfo,
  });
}

async function handleDownloadAndLoad(
  reqId: number,
  manifestUrl: string,
  wasmUrl: string
): Promise<void> {
  abortFlag = false;
  closeAllHandles();

  post({
    type: 'progress',
    reqId,
    progress: {
      phase: 'manifest',
      fileIndex: 0,
      totalFiles: 44,
      currentFile: 'manifest.uorq40.json',
      fileLoadedBytes: 0,
      fileTotalBytes: 0,
      totalLoadedBytes: 0,
      totalBytes: 0,
      mbPerSec: 0,
      fromCache: false,
    } satisfies UorQ40DownloadProgress,
  });

  const manifest = await fetchManifest(manifestUrl);
  const ordered = mapManifestToHandles(manifest);
  const baseUrl = manifestBaseUrl(manifestUrl);
  const dir = await getModelDir(manifest.id, true);

  // Request persistent storage so multi-GB OPFS shards aren't silently evicted
  try {
    await navigator.storage?.persist?.();
  } catch {
    // non-fatal
  }

  let completedBytes = 0;
  let downloadedBytesThisRun = 0;
  const runT0 = performance.now();

  for (let idx = 0; idx < ordered.length; idx++) {
    if (abortFlag) {
      throw new Error('Download cancelled.');
    }
    const f = ordered[idx];
    const fh = (await dir.getFileHandle(f.path, { create: true })) as unknown as OpfsFileHandle;
    const existing = await fh.getFile();
    if (existing.size === f.bytes) {
      completedBytes += f.bytes;
      post({
        type: 'progress',
        reqId,
        progress: {
          phase: 'download',
          fileIndex: idx + 1,
          totalFiles: ordered.length,
          currentFile: f.path,
          fileLoadedBytes: f.bytes,
          fileTotalBytes: f.bytes,
          totalLoadedBytes: completedBytes,
          totalBytes: manifest.totalBytes,
          mbPerSec: 0,
          fromCache: true,
        } satisfies UorQ40DownloadProgress,
      });
      continue;
    }

    const sync = await fh.createSyncAccessHandle();
    try {
      sync.truncate(0);
      const res = await fetch(`${baseUrl}${f.path}`);
      if (!res.ok || !res.body) {
        throw new Error(`Failed downloading ${f.path} (HTTP ${res.status})`);
      }
      const reader = res.body.getReader();
      let fileOffset = 0;
      let lastReportMs = 0;
      while (true) {
        if (abortFlag) {
          throw new Error('Download cancelled.');
        }
        const { done, value } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          sync.write(value, { at: fileOffset });
          fileOffset += value.byteLength;
          downloadedBytesThisRun += value.byteLength;
          const now = performance.now();
          if (now - lastReportMs >= 120 || fileOffset === f.bytes) {
            lastReportMs = now;
            const elapsedS = Math.max(0.05, (now - runT0) / 1000);
            const mbPerSec = Number((downloadedBytesThisRun / (1024 * 1024) / elapsedS).toFixed(1));
            post({
              type: 'progress',
              reqId,
              progress: {
                phase: 'download',
                fileIndex: idx + 1,
                totalFiles: ordered.length,
                currentFile: f.path,
                fileLoadedBytes: fileOffset,
                fileTotalBytes: f.bytes,
                totalLoadedBytes: completedBytes + fileOffset,
                totalBytes: manifest.totalBytes,
                mbPerSec,
                fromCache: false,
              } satisfies UorQ40DownloadProgress,
            });
          }
        }
      }
      if (fileOffset !== f.bytes) {
        throw new Error(`Size mismatch for ${f.path}: got ${fileOffset}, expected ${f.bytes}`);
      }
      sync.flush();
      completedBytes += f.bytes;
    } finally {
      sync.close();
    }
  }

  post({
    type: 'progress',
    reqId,
    progress: {
      phase: 'init',
      fileIndex: ordered.length,
      totalFiles: ordered.length,
      currentFile: 'uor_r4_q40_wasm.wasm',
      fileLoadedBytes: 0,
      fileTotalBytes: 0,
      totalLoadedBytes: manifest.totalBytes,
      totalBytes: manifest.totalBytes,
      mbPerSec: 0,
      fromCache: false,
    } satisfies UorQ40DownloadProgress,
  });

  // Open synchronous handles for all 44 files (0=hot_core, 1=vocab, 2=tok, 3=ple, 4..43=moe_L00..L39)
  const handles: SyncAccessHandle[] = [];
  try {
    for (const f of ordered) {
      const fh = (await dir.getFileHandle(f.path, { create: false })) as unknown as OpfsFileHandle;
      handles.push(await fh.createSyncAccessHandle());
    }
  } catch (err) {
    for (const h of handles) {
      try { h.close(); } catch { /* ignore */ }
    }
    throw err;
  }

  const wasmRes = await fetch(wasmUrl);
  if (!wasmRes.ok) {
    for (const h of handles) {
      try { h.close(); } catch { /* ignore */ }
    }
    throw new Error(`Failed loading ${wasmUrl} (HTTP ${wasmRes.status})`);
  }
  const wasmBytes = new Uint8Array(await wasmRes.arrayBuffer());
  const { instance } = await WebAssembly.instantiate(wasmBytes, {
    env: {
      host_read_at(handleId: number, offLo: number, offHi: number, dstPtr: number, len: number): number {
        const h = openHandles[handleId >>> 0];
        if (!h || !wasmEx) return -1;
        const off = (offHi >>> 0) * 4294967296 + (offLo >>> 0);
        const dst = new Uint8Array(wasmEx.memory.buffer, dstPtr >>> 0, len >>> 0);
        try {
          return h.read(dst, { at: off });
        } catch {
          return -2;
        }
      },
    },
  });

  openHandles = handles;
  wasmEx = instance.exports as unknown as WasmExports;

  const tInit = performance.now();
  let backend: 'webgpu' | 'wasm-simd128' = 'wasm-simd128';
  let adapterLabel: string | undefined;
  let gpuSlabBytes: number | undefined;

  if (typeof navigator !== 'undefined' && 'gpu' in navigator) {
    try {
      const tokRc = wasmEx.q40_init_tokenizer_only(ordered[2].bytes);
      if (tokRc !== 0) throw new Error(`q40_init_tokenizer_only rc=${tokRc}`);
      const eng = await UorQ40WebGpuEngine.openOpfs(
        {
          hotCore: openHandles[0],
          hotCoreBytes: ordered[0].bytes,
          vocab: openHandles[1],
          vocabBytes: ordered[1].bytes,
          ple: openHandles[3],
          moe: openHandles.slice(4),
        },
        qwen4Config35B(),
        2048
      );
      gpuEngine = eng;
      backend = 'webgpu';
      adapterLabel = eng.adapterLabel;
      gpuSlabBytes = eng.gpuSlabBytes;
    } catch (gpuErr) {
      console.warn('[uorQ40Worker] WebGPU init unavailable, falling back to WASM SIMD128:', gpuErr);
      gpuEngine = null;
    }
  }

  if (!gpuEngine) {
    const rc = wasmEx.q40_init(ordered[0].bytes, ordered[1].bytes, ordered[2].bytes, 2048);
    if (rc !== 0) {
      closeAllHandles();
      throw new Error(`q40_init failed with error code ${rc}`);
    }
  }
  const initMs = Number((performance.now() - tInit).toFixed(1));
  loadedManifest = manifest;

  post({
    type: 'loaded',
    reqId,
    info: {
      modelId: manifest.id,
      name: manifest.name,
      repoId: manifest.repoId,
      checkpoint: manifest.checkpoint,
      qsaMode: manifest.qsaMode,
      totalBytes: manifest.totalBytes,
      hotBootBytes: manifest.hotBootBytes,
      initMs,
      wasmBytes: wasmBytes.byteLength,
      backend,
      adapterLabel,
      gpuSlabBytes,
    } satisfies UorQ40LoadedInfo,
  });
}

async function handleGenerate(reqId: number, prompt: string, maxNewTokens: number): Promise<void> {
  if (!wasmEx || !loadedManifest) {
    throw new Error('UORQ40 model is not loaded yet.');
  }
  abortFlag = false;
  const ex = wasmEx;
  const modeCode = qsaModeToCode(loadedManifest.qsaMode);
  const eosSet = new Set(loadedManifest.eosTokenIds);
  eosSet.add(EOS_IM_END);
  eosSet.add(EOS_EOT);

  // Tokenize prompt
  const promptBytes = te.encode(prompt);
  const pPtr = ex.q40_alloc(promptBytes.length);
  new Uint8Array(ex.memory.buffer, pPtr, promptBytes.length).set(promptBytes);
  const maxIds = 2048;
  const idsPtr = ex.q40_alloc(maxIds * 4);
  const rawCount = ex.q40_tokenize(pPtr, promptBytes.length, idsPtr, maxIds);
  const nIds = Math.min(Math.max(0, rawCount), maxIds);
  const promptIds = Array.from(new Int32Array(ex.memory.buffer, idsPtr, nIds));
  ex.q40_free(pPtr, promptBytes.length);
  ex.q40_free(idsPtr, maxIds * 4);

  if (promptIds.length === 0) {
    throw new Error('Prompt tokenized to 0 tokens.');
  }

  if (gpuEngine) {
    gpuEngine.reset();
  } else {
    ex.q40_reset();
  }
  const t0 = performance.now();
  let nextTok = 0;

  for (let i = 0; i < promptIds.length; i++) {
    if (abortFlag) {
      post({
        type: 'done',
        reqId,
        result: {
          text: '',
          tokensGenerated: 0,
          promptTokens: promptIds.length,
          elapsedMs: performance.now() - t0,
          tokensPerSec: 0,
          stoppedReason: 'abort',
        } satisfies UorQ40GenerateResult,
      });
      return;
    }
    post({ type: 'prefill', reqId, done: i + 1, total: promptIds.length });
    nextTok = gpuEngine
      ? await gpuEngine.step(promptIds[i], i + 1 === promptIds.length, loadedManifest.qsaMode)
      : ex.q40_step(promptIds[i], i + 1 === promptIds.length ? 1 : 0, modeCode);
    if (nextTok < 0) {
      throw new Error(`q40_step prefill error ${nextTok} at pos ${i}`);
    }
  }

  const outBufPtr = ex.q40_alloc(256);
  let fullText = '';
  let tokensGenerated = 0;
  let stoppedReason: UorQ40GenerateResult['stoppedReason'] = 'max_tokens';
  const genT0 = performance.now();

  try {
    for (let g = 0; g < maxNewTokens; g++) {
      if (abortFlag) {
        stoppedReason = 'abort';
        break;
      }
      if (eosSet.has(nextTok)) {
        stoppedReason = 'eos';
        break;
      }
      const blen = ex.q40_detokenize_one(nextTok, outBufPtr, 256);
      const piece =
        blen > 0
          ? td.decode(new Uint8Array(ex.memory.buffer, outBufPtr, Math.min(blen, 256)), { stream: true })
          : '';
      fullText += piece;
      tokensGenerated++;
      const elapsedMs = Math.max(1, performance.now() - genT0);
      const tokensPerSec = Number((tokensGenerated / (elapsedMs / 1000)).toFixed(2));
      post({
        type: 'token',
        reqId,
        piece,
        tokenId: nextTok,
        tokensGenerated,
        elapsedMs,
        tokensPerSec,
      });
      if (g + 1 < maxNewTokens) {
        nextTok = gpuEngine
          ? await gpuEngine.step(nextTok, true, loadedManifest.qsaMode)
          : ex.q40_step(nextTok, 1, modeCode);
        if (nextTok < 0) {
          throw new Error(`q40_step decode error ${nextTok} at step ${g}`);
        }
      }
    }
    const tail = td.decode();
    if (tail) fullText += tail;
  } finally {
    ex.q40_free(outBufPtr, 256);
  }

  const totalElapsedMs = Math.max(1, performance.now() - t0);
  const genElapsedS = Math.max(0.001, (performance.now() - genT0) / 1000);
  post({
    type: 'done',
    reqId,
    result: {
      text: fullText,
      tokensGenerated,
      promptTokens: promptIds.length,
      elapsedMs: totalElapsedMs,
      tokensPerSec: Number((tokensGenerated / genElapsedS).toFixed(2)),
      stoppedReason,
    } satisfies UorQ40GenerateResult,
  });
}

async function handleClearCache(reqId: number, modelId: string): Promise<void> {
  if (loadedManifest?.id === modelId) {
    closeAllHandles();
  }
  const root = await navigator.storage.getDirectory();
  try {
    const base = await root.getDirectoryHandle(OPFS_ROOT_DIR, { create: false });
    await base.removeEntry(modelId, { recursive: true });
  } catch {
    // not present
  }
  post({ type: 'ok', reqId });
}

self.onmessage = async (ev: MessageEvent<Record<string, unknown>>) => {
  const msg = ev.data;
  const reqId = Number(msg.reqId ?? 0);
  try {
    switch (msg.type) {
      case 'check_cache':
        await handleCheckCache(reqId, String(msg.manifestUrl));
        break;
      case 'download_and_load':
        await handleDownloadAndLoad(reqId, String(msg.manifestUrl), String(msg.wasmUrl));
        break;
      case 'generate':
        await handleGenerate(reqId, String(msg.prompt), Number(msg.maxNewTokens ?? 160));
        break;
      case 'abort':
        abortFlag = true;
        break;
      case 'unload':
        abortFlag = true;
        closeAllHandles();
        post({ type: 'ok', reqId });
        break;
      case 'clear_cache':
        await handleClearCache(reqId, String(msg.modelId));
        break;
      default:
        post({ type: 'error', reqId, message: `Unknown UORQ40 worker command: ${String(msg.type)}` });
    }
  } catch (err) {
    post({
      type: 'error',
      reqId,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
