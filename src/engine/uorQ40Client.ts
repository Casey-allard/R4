/**
 * Client, presets, URL validator, and Qwen4 non-think chat formatter for the
 * 40-layer pure-integer `UORQ40` browser runtime (`uor_r4_q40_wasm.wasm` + OPFS).
 */

export type UorQ40FileRole =
  | 'hot_core'
  | 'vocab'
  | 'tokenizer'
  | 'ple_hybrid'
  | 'moe_shard';

export interface UorQ40ManifestFile {
  readonly path: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly role: UorQ40FileRole;
  readonly layer?: number;
}

export interface UorQ40Manifest {
  readonly schema: 'uorq40-package/1';
  readonly id: string;
  readonly name: string;
  readonly repoId: string;
  readonly checkpoint: string;
  readonly baseTeacher?: string;
  readonly qsaMode: 'cubic' | 'ratpoly8' | 'ratpoly16';
  readonly nLayer: number;
  readonly dModel: number;
  readonly vocabSize: number;
  readonly eosTokenIds: readonly number[];
  readonly totalBytes: number;
  readonly hotBootBytes: number;
  readonly files: readonly UorQ40ManifestFile[];
}

export interface PrebuiltUorQ40Model {
  readonly id: string;
  readonly label: string;
  readonly repoId: string;
  readonly repoUrl: string;
  readonly manifestUrl: string;
  readonly checkpoint: string;
  readonly totalBytes: number;
  readonly totalSizeLabel: string;
  readonly hotBootBytes: number;
  readonly hotBootLabel: string;
  readonly qsaMode: 'ratpoly16';
  readonly description: string;
  readonly recommended?: boolean;
}

export const PREBUILT_UORQ40_MODELS: readonly PrebuiltUorQ40Model[] = [
  {
    id: 'caseyallard-qwen4-35b-a3b-uorq40-5gb',
    label: 'UOR-R4 Qwen4-35B-A3B (UORQ40 · 4.999 GB)',
    repoId: 'caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb',
    repoUrl: 'https://huggingface.co/caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb',
    manifestUrl:
      'https://huggingface.co/caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb/resolve/main/manifest.uorq40.json',
    checkpoint: 'e5_polish512_step256',
    totalBytes: 4_998_838_666,
    totalSizeLabel: '4.999 GB',
    hotBootBytes: 947_663_774,
    hotBootLabel: '947.7 MB',
    qsaMode: 'ratpoly16',
    description:
      '40L pure-integer, zero-FP, zero-softmax UORQ40 (P7-L1E: 21/30 coding — Rust 10/10, JS 8/10, Py 3/10, val_nll 2.4445). Streams 44 shards straight to OPFS disk (resumable) and runs bit-exactly on WebGPU countOneBits with WASM SIMD128 fallback.',
    recommended: true,
  },
];

const ALLOWED_HF_HOSTS = new Set(['huggingface.co', 'www.huggingface.co', 'hf.co']);

/**
 * Validates and normalizes a Hugging Face `manifest.uorq40.json` URL or `owner/repo` shorthand.
 */
export function normalizeUorQ40ManifestUrl(rawInput: string): string {
  const trimmed = rawInput.trim();
  if (!trimmed) {
    throw new Error('Enter a Hugging Face repo (owner/repo) or manifest.uorq40.json URL.');
  }

  let candidate = trimmed;
  if (!/^https?:\/\//i.test(candidate)) {
    const repoMatch = candidate.match(/^([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)$/);
    const fileMatch = candidate.match(
      /^([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)\/(.+\.json)$/i
    );
    if (repoMatch) {
      const [, owner, repo] = repoMatch;
      candidate = `https://huggingface.co/${owner}/${repo}/resolve/main/manifest.uorq40.json`;
    } else if (fileMatch) {
      const [, owner, repo, filePath] = fileMatch;
      candidate = `https://huggingface.co/${owner}/${repo}/resolve/main/${filePath}`;
    } else {
      throw new Error(
        'Use owner/repo or https://huggingface.co/<owner>/<repo>/resolve/main/manifest.uorq40.json.'
      );
    }
  }

  if (candidate.includes('..') || candidate.includes('\\')) {
    throw new Error('Invalid path in Hugging Face manifest URL.');
  }

  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    throw new Error('Invalid Hugging Face manifest URL.');
  }

  if (parsed.protocol !== 'https:') {
    throw new Error('Only HTTPS Hugging Face URLs are permitted.');
  }
  if (parsed.username || parsed.password) {
    throw new Error('URLs with embedded credentials are not allowed.');
  }
  if (!ALLOWED_HF_HOSTS.has(parsed.hostname.toLowerCase())) {
    throw new Error('Only huggingface.co / hf.co URLs are permitted.');
  }
  if (parsed.pathname.includes('..') || parsed.pathname.includes('\\')) {
    throw new Error('Invalid path in Hugging Face manifest URL.');
  }

  const pathname = parsed.pathname.replace(
    /^\/([^/]+)\/([^/]+)\/blob\/([^/]+)\/(.+)$/,
    '/$1/$2/resolve/$3/$4'
  );
  if (!pathname.toLowerCase().endsWith('.json')) {
    throw new Error('Expected a manifest.uorq40.json URL.');
  }
  return `https://huggingface.co${pathname}`;
}

export interface Qwen4ChatMessage {
  readonly role: 'system' | 'user' | 'assistant';
  readonly content: string;
}

/**
 * Exact Qwen4 non-think chat template matching `P7-L1E` (`e5_polish512_step256`) training & eval.
 */
export function formatQwen4NoThinkChatPrompt(messages: readonly Qwen4ChatMessage[]): string {
  let out = '';
  for (const m of messages) {
    const content = m.content ?? '';
    if (m.role === 'assistant') {
      out += `<|im_start|>assistant\n<think>\n\n</think>\n\n${content}<|im_end|>\n`;
    } else {
      out += `<|im_start|>${m.role}\n${content}<|im_end|>\n`;
    }
  }
  out += '<|im_start|>assistant\n<think>\n\n</think>\n\n';
  return out;
}

export interface UorQ40DownloadProgress {
  readonly phase: 'manifest' | 'download' | 'verify' | 'init';
  readonly fileIndex: number;
  readonly totalFiles: number;
  readonly currentFile: string;
  readonly fileLoadedBytes: number;
  readonly fileTotalBytes: number;
  readonly totalLoadedBytes: number;
  readonly totalBytes: number;
  readonly mbPerSec: number;
  readonly fromCache: boolean;
}

export interface UorQ40CacheInfo {
  readonly modelId: string;
  readonly supported: boolean;
  readonly cachedFiles: number;
  readonly totalFiles: number;
  readonly cachedBytes: number;
  readonly totalBytes: number;
  readonly complete: boolean;
}

export interface UorQ40LoadedInfo {
  readonly modelId: string;
  readonly name: string;
  readonly repoId: string;
  readonly checkpoint: string;
  readonly qsaMode: 'cubic' | 'ratpoly8' | 'ratpoly16';
  readonly totalBytes: number;
  readonly hotBootBytes: number;
  readonly initMs: number;
  readonly wasmBytes: number;
  readonly backend?: 'webgpu' | 'wasm-simd128';
  readonly adapterLabel?: string;
  readonly gpuSlabBytes?: number;
}

export interface UorQ40PrefillProgress {
  readonly done: number;
  readonly total: number;
}

export interface UorQ40GenerateResult {
  readonly text: string;
  readonly tokensGenerated: number;
  readonly promptTokens: number;
  readonly elapsedMs: number;
  readonly tokensPerSec: number;
  readonly stoppedReason: 'eos' | 'max_tokens' | 'abort';
}

type WorkerOutMsg =
  | { type: 'cache_info'; reqId: number; info: UorQ40CacheInfo }
  | { type: 'progress'; reqId: number; progress: UorQ40DownloadProgress }
  | { type: 'loaded'; reqId: number; info: UorQ40LoadedInfo }
  | { type: 'prefill'; reqId: number; done: number; total: number }
  | { type: 'token'; reqId: number; piece: string; tokenId: number; tokensGenerated: number; elapsedMs: number; tokensPerSec: number }
  | { type: 'done'; reqId: number; result: UorQ40GenerateResult }
  | { type: 'ok'; reqId: number }
  | { type: 'error'; reqId: number; message: string };

interface PendingReq {
  resolve: (val: unknown) => void;
  reject: (err: Error) => void;
  onProgress?: (p: UorQ40DownloadProgress) => void;
  onPrefill?: (p: UorQ40PrefillProgress) => void;
  onToken?: (piece: string, stats: { tokenId: number; tokensGenerated: number; elapsedMs: number; tokensPerSec: number }) => void;
}

export function resolveUorQ40WasmUrl(): string {
  const base = (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL ?? '/';
  const normalized = base.endsWith('/') ? base : `${base}/`;
  if (typeof window !== 'undefined' && window.location?.origin) {
    return `${window.location.origin}${normalized}wasm/uor_r4_q40_wasm.wasm`;
  }
  return `${normalized}wasm/uor_r4_q40_wasm.wasm`;
}

export class UorQ40WorkerClient {
  private worker: Worker | null = null;
  private nextReqId = 1;
  private readonly pending = new Map<number, PendingReq>();

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL('./uorQ40Worker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker.onmessage = (ev: MessageEvent<WorkerOutMsg>) => {
        const msg = ev.data;
        const entry = this.pending.get(msg.reqId);
        if (!entry) return;
        if (msg.type === 'progress') {
          entry.onProgress?.(msg.progress);
        } else if (msg.type === 'prefill') {
          entry.onPrefill?.({ done: msg.done, total: msg.total });
        } else if (msg.type === 'token') {
          entry.onToken?.(msg.piece, {
            tokenId: msg.tokenId,
            tokensGenerated: msg.tokensGenerated,
            elapsedMs: msg.elapsedMs,
            tokensPerSec: msg.tokensPerSec,
          });
        } else if (msg.type === 'cache_info') {
          this.pending.delete(msg.reqId);
          entry.resolve(msg.info);
        } else if (msg.type === 'loaded') {
          this.pending.delete(msg.reqId);
          entry.resolve(msg.info);
        } else if (msg.type === 'done') {
          this.pending.delete(msg.reqId);
          entry.resolve(msg.result);
        } else if (msg.type === 'ok') {
          this.pending.delete(msg.reqId);
          entry.resolve(undefined);
        } else if (msg.type === 'error') {
          this.pending.delete(msg.reqId);
          entry.reject(new Error(msg.message));
        }
      };
      this.worker.onerror = (err) => {
        const message = err.message || 'UORQ40 worker error';
        for (const [id, entry] of this.pending.entries()) {
          this.pending.delete(id);
          entry.reject(new Error(message));
        }
      };
    }
    return this.worker;
  }

  private send<T>(
    payload: Record<string, unknown>,
    callbacks?: Pick<PendingReq, 'onProgress' | 'onPrefill' | 'onToken'>
  ): Promise<T> {
    const w = this.ensureWorker();
    const reqId = this.nextReqId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(reqId, {
        resolve: resolve as (val: unknown) => void,
        reject,
        ...callbacks,
      });
      w.postMessage({ ...payload, reqId });
    });
  }

  checkCached(manifestUrl: string): Promise<UorQ40CacheInfo> {
    const normalized = normalizeUorQ40ManifestUrl(manifestUrl);
    return this.send<UorQ40CacheInfo>({
      type: 'check_cache',
      manifestUrl: normalized,
    });
  }

  downloadAndLoad(
    manifestUrl: string,
    onProgress?: (p: UorQ40DownloadProgress) => void
  ): Promise<UorQ40LoadedInfo> {
    const normalized = normalizeUorQ40ManifestUrl(manifestUrl);
    return this.send<UorQ40LoadedInfo>(
      {
        type: 'download_and_load',
        manifestUrl: normalized,
        wasmUrl: resolveUorQ40WasmUrl(),
      },
      { onProgress }
    );
  }

  generate(
    messages: readonly Qwen4ChatMessage[],
    opts: { maxNewTokens?: number; rawPrompt?: string },
    onToken?: PendingReq['onToken'],
    onPrefill?: PendingReq['onPrefill']
  ): Promise<UorQ40GenerateResult> {
    const prompt = opts.rawPrompt ?? formatQwen4NoThinkChatPrompt(messages);
    return this.send<UorQ40GenerateResult>(
      {
        type: 'generate',
        prompt,
        maxNewTokens: Math.max(1, Math.min(1024, opts.maxNewTokens ?? 160)),
      },
      { onToken, onPrefill }
    );
  }

  abort(): void {
    this.worker?.postMessage({ type: 'abort' });
  }

  async unload(): Promise<void> {
    if (!this.worker) return;
    await this.send<void>({ type: 'unload' });
    this.worker.terminate();
    this.worker = null;
  }

  async clearCache(modelId: string): Promise<void> {
    await this.send<void>({ type: 'clear_cache', modelId });
  }
}
