/**
 * Verified chunked `.uor-r4.bin` export helpers.
 *
 * Guarantees:
 *   1. Single source of truth for IndexedDB chunk keys (`chunk-0`, `chunk-1`, ...).
 *   2. Zero monolithic ArrayBuffer allocation (assembles multi-part `Blob` from 16 MB chunks,
 *      supporting 970 MB Qwen2.5-1.5B through 2.8+ GB Gemma-4 E4B without tab OOM).
 *   3. Mandatory `UOR4` header + exact byte-length verification before handing the Blob to the
 *      browser download manager, making silent all-zero or truncated exports impossible.
 */

import {
  ConvertedUorR4Checkpoint,
  serializeUorR4BinaryChunks,
} from './convertedUorR4Model';

export const UOR4_MAGIC_LE = 0x34524f55; // "UOR4" little-endian
export const INDEXEDDB_CHUNK_KEY_PREFIX = 'chunk-';

export function getIndexedDbChunkKey(index: number): string {
  return `${INDEXEDDB_CHUNK_KEY_PREFIX}${index}`;
}

export interface Uor4HeaderInfo {
  readonly magic: number;
  readonly version: number;
  readonly manifestLen: number;
  readonly manifestPadded: number;
}

/**
 * Validates the first 16 bytes of an exported `.uor-r4.bin` file.
 * Throws a clear error if the header is missing, all zeros, or has an unsupported version.
 */
export function validateUor4HeaderBytes(firstBytes: Uint8Array): Uor4HeaderInfo {
  if (firstBytes.byteLength < 16) {
    throw new Error(
      `Exported .uor-r4.bin is truncated (${firstBytes.byteLength} bytes; expected at least 16-byte UOR4 header).`
    );
  }
  const view = new DataView(firstBytes.buffer, firstBytes.byteOffset, firstBytes.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== UOR4_MAGIC_LE) {
    const hex = `0x${magic.toString(16).padStart(8, '0')}`;
    throw new Error(
      magic === 0
        ? 'Export verification failed: file header is all zeros (missing checkpoint chunks).'
        : `Export verification failed: invalid UOR4 magic header (${hex}, expected 0x34524f55).`
    );
  }
  const version = view.getUint32(4, true);
  if (version !== 1 && version !== 2 && version !== 3) {
    throw new Error(`Export verification failed: unsupported UOR4 version ${version}.`);
  }
  const manifestLen = view.getUint32(8, true);
  const manifestPadded = view.getUint32(12, true);
  if (manifestLen === 0 || manifestPadded < manifestLen) {
    throw new Error(
      `Export verification failed: invalid manifest length (${manifestLen}/${manifestPadded}).`
    );
  }
  return { magic, version, manifestLen, manifestPadded };
}

export interface AssembleExportBlobOptions {
  readonly chunkCount: number;
  readonly expectedTotalBytes: number;
  readonly readChunk: (
    index: number,
    key: string
  ) => Promise<ArrayBuffer | Uint8Array | undefined | null>;
  readonly onProgress?: (percent: number, message: string) => void;
}

export interface VerifiedExportBlobResult {
  readonly blob: Blob;
  readonly totalBytes: number;
  readonly version: number;
  readonly chunkCount: number;
}

/**
 * Streams chunks from IndexedDB (or any chunked store) into a multi-part `Blob`
 * without allocating a single monolithic ArrayBuffer, verifying chunk presence,
 * the `UOR4` header, and exact total byte size.
 */
export async function assembleVerifiedExportBlob(
  options: AssembleExportBlobOptions
): Promise<VerifiedExportBlobResult> {
  const { chunkCount, expectedTotalBytes, readChunk, onProgress } = options;
  if (!Number.isInteger(chunkCount) || chunkCount <= 0 || expectedTotalBytes <= 0) {
    throw new Error(
      `Offline cache metadata is empty (chunkCount=${chunkCount}, totalBytes=${expectedTotalBytes}).`
    );
  }

  const parts: BlobPart[] = [];
  let totalBytes = 0;
  let version = 1;

  for (let i = 0; i < chunkCount; i++) {
    const key = getIndexedDbChunkKey(i);
    const raw = await readChunk(i, key);
    if (!raw) {
      throw new Error(
        `Missing offline cache chunk "${key}" (${i + 1}/${chunkCount}). Re-convert or re-import the model to repair the cache.`
      );
    }
    const chunkBytes =
      raw instanceof Uint8Array
        ? raw
        : new Uint8Array(raw);

    if (chunkBytes.byteLength === 0) {
      throw new Error(
        `Offline cache chunk "${key}" (${i + 1}/${chunkCount}) is empty (0 bytes).`
      );
    }

    if (i === 0) {
      const header = validateUor4HeaderBytes(chunkBytes);
      version = header.version;
    }

    parts.push(chunkBytes as unknown as BlobPart);
    totalBytes += chunkBytes.byteLength;

    if (onProgress && (i === 0 || i === chunkCount - 1 || i % 4 === 0)) {
      const pct = Math.min(99, Math.round(((i + 1) / chunkCount) * 100));
      onProgress(
        pct,
        `Preparing verified .uor-r4.bin export (${i + 1}/${chunkCount} chunks · ${(totalBytes / 1048576).toFixed(0)} MB)…`
      );
    }
  }

  if (totalBytes !== expectedTotalBytes) {
    throw new Error(
      `Export size mismatch: assembled ${totalBytes} bytes across ${chunkCount} chunks, expected ${expectedTotalBytes} bytes.`
    );
  }

  const blob = new Blob(parts, { type: 'application/octet-stream' });
  if (blob.size !== expectedTotalBytes) {
    throw new Error(
      `Export Blob size mismatch: Blob has ${blob.size} bytes, expected ${expectedTotalBytes} bytes.`
    );
  }

  return {
    blob,
    totalBytes,
    version,
    chunkCount,
  };
}

/**
 * Serializes an in-memory checkpoint directly into a verified multi-part `Blob`
 * using 16 MB chunks so large models never need a contiguous 1–3 GB buffer allocation.
 */
export function buildVerifiedExportBlobFromCheckpoint(
  checkpoint: ConvertedUorR4Checkpoint,
  chunkSize = 16 * 1024 * 1024,
  onProgress?: (percent: number, message: string) => void
): VerifiedExportBlobResult {
  const stream = serializeUorR4BinaryChunks(checkpoint, chunkSize);
  const parts: BlobPart[] = [];
  let totalBytes = 0;
  let version = 1;
  let idx = 0;

  for (const chunk of stream.iterateChunks()) {
    if (idx === 0) {
      const header = validateUor4HeaderBytes(chunk);
      version = header.version;
    }
    parts.push(chunk as unknown as BlobPart);
    totalBytes += chunk.byteLength;
    idx++;

    if (onProgress && (idx === 1 || idx === stream.chunkCount || idx % 4 === 0)) {
      const pct = Math.min(99, Math.round((idx / Math.max(1, stream.chunkCount)) * 100));
      onProgress(
        pct,
        `Serializing verified .uor-r4.bin (${idx}/${stream.chunkCount} chunks · ${(totalBytes / 1048576).toFixed(0)} MB)…`
      );
    }
  }

  if (totalBytes !== stream.totalBytes) {
    throw new Error(
      `Checkpoint serialization size mismatch: wrote ${totalBytes} bytes, expected ${stream.totalBytes} bytes.`
    );
  }

  const blob = new Blob(parts, { type: 'application/octet-stream' });
  return {
    blob,
    totalBytes,
    version,
    chunkCount: idx,
  };
}

export interface PrebuiltUorR4Model {
  readonly id: string;
  readonly label: string;
  readonly repoId: string;
  readonly modelId: string;
  readonly filename: string;
  readonly url: string;
  readonly draftUrl?: string;
  readonly draftFilename?: string;
  readonly sizeBytes: number;
  readonly sizeLabel: string;
  readonly precisionLabel: string;
  readonly description: string;
  readonly recommended?: boolean;
}

export const PREBUILT_UOR_R4_MODELS: readonly PrebuiltUorR4Model[] = [
  {
    id: 'caseyallard-gemma4-e4b-uor-r4-kl',
    label: 'Gemma-4 E4B-IT (KL Recovery · Pre-Converted)',
    repoId: 'caseyallard/gemma-4-E4B-it-uor-r4-kl',
    modelId: 'google/gemma-4-E4B-it-uor-r4-kl-step800',
    filename: 'gemma4-e4b-uor-r4-kl-recovery.uor-r4.bin',
    url: 'https://huggingface.co/caseyallard/gemma-4-E4B-it-uor-r4-kl/resolve/main/gemma4-e4b-uor-r4-kl-recovery.uor-r4.bin',
    draftUrl:
      'https://huggingface.co/caseyallard/gemma-4-E4B-it-uor-r4-kl/resolve/main/gemma4-e4b-kl-d11-draft.json',
    draftFilename: 'gemma4-e4b-kl-d11-draft.json',
    sizeBytes: 2_818_639_632,
    sizeLabel: '2.69 GB',
    precisionLabel: '1-Plane 1.58-bit Z/256Z + Tsallis-16',
    description:
      'Flagship Gemma-4 E4B QAT + KL recovery checkpoint (CPU-offloaded PLE, <2 GB active GPU VRAM) — auto-loads the 7,772-transition D11 speculative draft table.',
    recommended: true,
  },
  {
    id: 'caseyallard-qwen25-15b-uor-r4',
    label: 'Qwen2.5-1.5B-Instruct (Pre-Converted)',
    repoId: 'caseyallard/Qwen2.5-1.5B-Instruct-uor-r4',
    modelId: 'Qwen/Qwen2.5-1.5B-Instruct',
    filename: 'Qwen_Qwen2.5-1.5B-Instruct.uor-r4.bin',
    url: 'https://huggingface.co/caseyallard/Qwen2.5-1.5B-Instruct-uor-r4/resolve/main/Qwen_Qwen2.5-1.5B-Instruct.uor-r4.bin',
    sizeBytes: 970_125_356,
    sizeLabel: '925 MB',
    precisionLabel: '3-Plane Z/256Z (4-bit)',
    description:
      'Direct download from public Hugging Face repo — skips the 3 GB SafeTensors conversion and streams straight into offline browser storage + WebGPU/WASM.',
  },
];

const ALLOWED_HF_HOSTS = new Set(['huggingface.co', 'www.huggingface.co', 'hf.co']);

/**
 * Validates and normalizes a public Hugging Face `.uor-r4.bin` download URL.
 * Accepts:
 *   - `https://huggingface.co/<owner>/<repo>/resolve/<rev>/<path>.uor-r4.bin`
 *   - `https://huggingface.co/<owner>/<repo>/blob/<rev>/<path>.uor-r4.bin` (auto-converted to `/resolve/`)
 *   - `https://hf.co/...`
 *   - Shorthand `<owner>/<repo>/<filename>.uor-r4.bin`
 * Rejects non-HTTPS URLs, non-HuggingFace hosts, embedded credentials, path traversal, or non-binary extensions.
 */
export function normalizeAndValidateHfBinaryUrl(rawInput: string): string {
  const trimmed = rawInput.trim();
  if (!trimmed) {
    throw new Error('Enter a public Hugging Face .uor-r4.bin URL.');
  }

  let candidate = trimmed;
  if (!/^https?:\/\//i.test(candidate)) {
    const shorthandMatch = candidate.match(
      /^([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)\/(.+\.(?:uor-r4\.bin|uor-r4|bin))$/i
    );
    if (!shorthandMatch) {
      throw new Error(
        'Use a full https://huggingface.co/.../resolve/main/<file>.uor-r4.bin URL or owner/repo/<file>.uor-r4.bin.'
      );
    }
    const [, owner, repo, filePath] = shorthandMatch;
    candidate = `https://huggingface.co/${owner}/${repo}/resolve/main/${filePath}`;
  }

  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    throw new Error('Invalid URL format. Expected https://huggingface.co/<owner>/<repo>/resolve/main/<file>.uor-r4.bin');
  }

  if (parsed.protocol !== 'https:') {
    throw new Error('Only HTTPS Hugging Face URLs are permitted.');
  }
  if (parsed.username || parsed.password) {
    throw new Error('URLs with embedded credentials are not allowed.');
  }
  if (!ALLOWED_HF_HOSTS.has(parsed.hostname.toLowerCase())) {
    throw new Error('Only public huggingface.co / hf.co model URLs are permitted.');
  }

  const normalizedHost = 'huggingface.co';
  let pathname = parsed.pathname;
  if (pathname.includes('..') || pathname.includes('\\')) {
    throw new Error('Invalid path in Hugging Face model URL.');
  }

  // Convert web viewer `/blob/` links automatically to direct `/resolve/` download links
  pathname = pathname.replace(
    /^\/([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)\/blob\/([^/]+)\/(.+)$/,
    '/$1/$2/resolve/$3/$4'
  );

  const resolveMatch = pathname.match(
    /^\/([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)\/resolve\/([^/]+)\/(.+)$/
  );
  if (!resolveMatch) {
    throw new Error(
      'Hugging Face URL must point to a file via /resolve/<branch>/<file>.uor-r4.bin (or /blob/<branch>/<file>.uor-r4.bin).'
    );
  }

  const filePath = resolveMatch[4];
  if (!/\.(?:uor-r4\.bin|uor-r4|bin)$/i.test(filePath)) {
    throw new Error('Model URL must point to a .uor-r4.bin (or .bin / .uor-r4) checkpoint file.');
  }

  return `https://${normalizedHost}${pathname}`;
}

/**
 * Validates and normalizes a public Hugging Face companion D11 draft `.json` URL.
 */
export function normalizeAndValidateHfDraftUrl(rawInput: string): string {
  const trimmed = rawInput.trim();
  if (!trimmed) {
    throw new Error('Enter a public Hugging Face D11 draft .json URL.');
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error('Invalid Hugging Face draft URL format.');
  }
  if (parsed.protocol !== 'https:') {
    throw new Error('Only HTTPS Hugging Face draft URLs are permitted.');
  }
  if (parsed.username || parsed.password) {
    throw new Error('Draft URLs with embedded credentials are not allowed.');
  }
  if (!ALLOWED_HF_HOSTS.has(parsed.hostname.toLowerCase())) {
    throw new Error('Only public huggingface.co / hf.co draft URLs are permitted.');
  }
  let pathname = parsed.pathname;
  if (pathname.includes('..') || pathname.includes('\\')) {
    throw new Error('Invalid path in Hugging Face draft URL.');
  }
  pathname = pathname.replace(
    /^\/([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)\/blob\/([^/]+)\/(.+)$/,
    '/$1/$2/resolve/$3/$4'
  );
  const resolveMatch = pathname.match(
    /^\/([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)\/resolve\/([^/]+)\/(.+)$/
  );
  if (!resolveMatch || !/\.json$/i.test(resolveMatch[4])) {
    throw new Error('Draft URL must point to a .json file via /resolve/<branch>/<file>.json.');
  }
  return `https://huggingface.co${pathname}`;
}

export interface StreamRemoteUorR4Options {
  readonly url: string;
  readonly chunkSize?: number;
  readonly signal?: AbortSignal;
  readonly fetchImpl?: typeof fetch;
  readonly onChunk: (chunkIndex: number, chunk: Uint8Array) => Promise<void>;
  readonly onProgress?: (
    percent: number,
    message: string,
    receivedBytes: number,
    totalBytes: number
  ) => void;
}

export interface StreamRemoteUorR4Result {
  readonly url: string;
  readonly totalBytes: number;
  readonly chunkCount: number;
  readonly version: number;
}

/**
 * Streams a hosted `.uor-r4.bin` file from Hugging Face in fixed-size chunks (default 16 MB),
 * verifying the `UOR4` header on the very first bytes and flushing each chunk straight to a sink
 * (such as IndexedDB) so 1–3 GB downloads use <32 MB scratch RAM.
 */
export async function streamRemoteUorR4ToChunkSink(
  options: StreamRemoteUorR4Options
): Promise<StreamRemoteUorR4Result> {
  const safeUrl = normalizeAndValidateHfBinaryUrl(options.url);
  const chunkSize = Math.max(1024, options.chunkSize ?? 16 * 1024 * 1024);
  const fetchFn = options.fetchImpl ?? fetch;

  options.onProgress?.(1, 'Connecting to Hugging Face CDN…', 0, 0);

  const response = await fetchFn(safeUrl, {
    method: 'GET',
    mode: 'cors',
    credentials: 'omit',
    redirect: 'follow',
    signal: options.signal,
  });

  if (!response.ok) {
    if (response.status === 401 || response.status === 403 || response.status === 404) {
      throw new Error(
        `Hugging Face download failed (HTTP ${response.status}). Make sure the repository is public and the filename is correct.`
      );
    }
    throw new Error(`Hugging Face download failed (HTTP ${response.status} ${response.statusText}).`);
  }

  if (!response.body) {
    throw new Error('Browser did not expose a readable response stream for this download.');
  }

  const contentLengthHeader = response.headers.get('content-length');
  const expectedTotal = contentLengthHeader ? Number(contentLengthHeader) : 0;
  const knownTotal = Number.isFinite(expectedTotal) && expectedTotal > 0 ? expectedTotal : 0;

  const reader = response.body.getReader();
  let pending = new Uint8Array(chunkSize);
  let filled = 0;
  let chunkIndex = 0;
  let totalReceived = 0;
  let headerValidated = false;
  let formatVersion = 1;
  let lastProgressTs = 0;
  const startedAt = Date.now();

  const emitProgress = (force = false) => {
    if (!options.onProgress) return;
    const now = Date.now();
    if (!force && now - lastProgressTs < 180) return;
    lastProgressTs = now;

    const elapsedSec = Math.max(0.1, (now - startedAt) / 1000);
    const speedMb = totalReceived / 1048576 / elapsedSec;
    const recMb = (totalReceived / 1048576).toFixed(1);
    if (knownTotal > 0) {
      const totMb = (knownTotal / 1048576).toFixed(0);
      const pct = Math.min(76, Math.max(2, Math.round((totalReceived / knownTotal) * 76)));
      options.onProgress(
        pct,
        `Downloading .uor-r4.bin (${recMb} / ${totMb} MB · ${speedMb.toFixed(1)} MB/s)…`,
        totalReceived,
        knownTotal
      );
    } else {
      options.onProgress(
        Math.min(72, 4 + chunkIndex * 2),
        `Downloading .uor-r4.bin (${recMb} MB · ${speedMb.toFixed(1)} MB/s)…`,
        totalReceived,
        0
      );
    }
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;

      let srcOffset = 0;
      while (srcOffset < value.byteLength) {
        const space = chunkSize - filled;
        const take = Math.min(space, value.byteLength - srcOffset);
        pending.set(value.subarray(srcOffset, srcOffset + take), filled);
        filled += take;
        srcOffset += take;
        totalReceived += take;

        // Fail fast as soon as we have the first 16 bytes!
        if (!headerValidated && filled >= 16) {
          const header = validateUor4HeaderBytes(pending.subarray(0, 16));
          formatVersion = header.version;
          headerValidated = true;
        }

        if (filled === chunkSize) {
          const flushChunk = pending;
          pending = new Uint8Array(chunkSize);
          filled = 0;
          await options.onChunk(chunkIndex, flushChunk);
          chunkIndex++;
        }
      }

      emitProgress(false);
    }
  } finally {
    reader.releaseLock();
  }

  if (totalReceived === 0) {
    throw new Error('Downloaded file was empty (0 bytes).');
  }
  if (!headerValidated) {
    const header = validateUor4HeaderBytes(pending.subarray(0, filled));
    formatVersion = header.version;
    headerValidated = true;
  }

  if (filled > 0) {
    const tail = pending.slice(0, filled);
    await options.onChunk(chunkIndex, tail);
    chunkIndex++;
  }

  if (knownTotal > 0 && totalReceived !== knownTotal) {
    throw new Error(
      `Download interrupted before completion (${totalReceived} of ${knownTotal} bytes received).`
    );
  }

  emitProgress(true);
  return {
    url: safeUrl,
    totalBytes: totalReceived,
    chunkCount: chunkIndex,
    version: formatVersion,
  };
}

