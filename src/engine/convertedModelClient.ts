/**
 * Main-thread typed client for the Sovereign Converted UOR-R4 Web Worker.
 * Handles offline IndexedDB restore, HuggingFace open-weights conversion,
 * local `.uor-r4.bin` export/import, and live streaming general chat.
 */

import { ChatTurnMessage } from './bpeTokenizer';
import {
  ConvertedBackend,
  ConvertedGenerationResult,
  ConvertedModelConfig,
  ConvertedTokenStreamEvent,
} from './convertedUorR4Model';
import { ConversionProgressEvent } from './safetensorsConverter';
import { TernaryPlaneMode } from './ternaryBitPlaneKernel';
import { normalizeAndValidateHfDraftUrl } from './uorBinaryExport';

export interface ConvertedModelStatus {
  readonly loaded: boolean;
  readonly config: ConvertedModelConfig | null;
  readonly backend: ConvertedBackend | null;
  readonly savedOffline: boolean;
  readonly distilledDraftEntries?: number;
  readonly distilledDraftFilename?: string | null;
}

interface PendingReq {
  resolve: (val: Record<string, unknown>) => void;
  reject: (err: Error) => void;
  onToken?: (ev: ConvertedTokenStreamEvent) => void;
  onPrefill?: (done: number, total: number, cachedPrefix: number) => void;
}

export class ConvertedUorR4Client {
  private worker: Worker | null = null;
  private nextReqId = 1;
  private readonly pending = new Map<number, PendingReq>();
  private progressListeners = new Set<(ev: ConversionProgressEvent) => void>();
  private statusListeners = new Set<(status: ConvertedModelStatus) => void>();
  private latestStatus: ConvertedModelStatus = {
    loaded: false,
    config: null,
    backend: null,
    savedOffline: false,
  };

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL('./uorR4Worker.ts', import.meta.url), {
      type: 'module',
    });

    worker.onmessage = (event: MessageEvent) => {
      const msg = event.data as Record<string, unknown>;
      if (msg.type === 'progress') {
        const ev = msg.event as ConversionProgressEvent;
        for (const cb of this.progressListeners) cb(ev);
        return;
      }
      if (msg.type === 'status') {
        this.latestStatus = {
          loaded: Boolean(msg.loaded),
          config: (msg.config as ConvertedModelConfig | null) ?? null,
          backend: (msg.backend as ConvertedBackend | null) ?? null,
          savedOffline: Boolean(msg.savedOffline),
          distilledDraftEntries: Number(msg.distilledDraftEntries ?? 0),
          distilledDraftFilename:
            typeof msg.distilledDraftFilename === 'string' ? msg.distilledDraftFilename : null,
        };
        for (const cb of this.statusListeners) cb(this.latestStatus);
        return;
      }
      if (msg.type === 'prefill') {
        const reqId = msg.reqId as number;
        const p = this.pending.get(reqId);
        if (p?.onPrefill) {
          p.onPrefill(
            Number(msg.done ?? 0),
            Number(msg.total ?? 0),
            Number(msg.cachedPrefix ?? 0)
          );
        }
        return;
      }
      if (msg.type === 'token') {
        const reqId = msg.reqId as number;
        const p = this.pending.get(reqId);
        if (p?.onToken) {
          p.onToken(msg.event as ConvertedTokenStreamEvent);
        }
        return;
      }
      if (msg.type === 'response') {
        const reqId = msg.reqId as number;
        const p = this.pending.get(reqId);
        if (!p) return;
        this.pending.delete(reqId);
        if (msg.ok) {
          p.resolve(msg);
        } else {
          p.reject(new Error(String(msg.error || 'Worker request failed')));
        }
      }
    };

    worker.onerror = (err) => {
      err.preventDefault?.();
      this.worker = null;
      for (const [, p] of this.pending) {
        p.reject(new Error(err.message || 'UOR-R4 worker crashed'));
      }
      this.pending.clear();
    };

    this.worker = worker;
    return worker;
  }

  private sendRequest(
    payload: Record<string, unknown>,
    options?: {
      transfer?: Transferable[];
      onToken?: (ev: ConvertedTokenStreamEvent) => void;
      onPrefill?: (done: number, total: number, cachedPrefix: number) => void;
    }
  ): Promise<Record<string, unknown>> {
    const worker = this.ensureWorker();
    const reqId = this.nextReqId++;
    return new Promise((resolve, reject) => {
      this.pending.set(reqId, {
        resolve,
        reject,
        onToken: options?.onToken,
        onPrefill: options?.onPrefill,
      });
      if (options?.transfer && options.transfer.length > 0) {
        worker.postMessage({ ...payload, reqId }, options.transfer);
      } else {
        worker.postMessage({ ...payload, reqId });
      }
    });
  }

  onProgress(cb: (ev: ConversionProgressEvent) => void): () => void {
    this.progressListeners.add(cb);
    return () => this.progressListeners.delete(cb);
  }

  onStatus(cb: (status: ConvertedModelStatus) => void): () => void {
    this.statusListeners.add(cb);
    cb(this.latestStatus);
    return () => this.statusListeners.delete(cb);
  }

  getStatus(): ConvertedModelStatus {
    return this.latestStatus;
  }

  async restoreOfflineModel(): Promise<boolean> {
    if (typeof Worker === 'undefined') return false;
    try {
      const res = await this.sendRequest({ type: 'restore-offline' });
      return Boolean(res.restored);
    } catch {
      return false;
    }
  }

  async convertAndLoadHfModel(
    repoId: string,
    numPlanes: TernaryPlaneMode = 3
  ): Promise<ConvertedModelConfig> {
    const res = await this.sendRequest({
      type: 'convert-hf',
      repoId,
      numPlanes,
    });
    return res.config as ConvertedModelConfig;
  }

  /**
   * Stream-import a local `.uor-r4.bin` File directly inside the worker via `File.slice()`,
   * supporting >2 GiB checkpoints (such as 2.82 GB Gemma-4 E4B) without monolithic ArrayBuffers.
   */
  async importLocalFile(file: File): Promise<ConvertedModelConfig> {
    const res = await this.sendRequest({ type: 'import-file', file });
    return res.config as ConvertedModelConfig;
  }

  /**
   * Stream-download a pre-converted `.uor-r4.bin` checkpoint directly from a public
   * Hugging Face URL in 16 MB chunks into IndexedDB + WebGPU/WASM.
   */
  async importFromUrl(url: string): Promise<ConvertedModelConfig> {
    const res = await this.sendRequest({ type: 'import-url', url });
    return res.config as ConvertedModelConfig;
  }

  async importLocalBinary(buffer: ArrayBuffer): Promise<ConvertedModelConfig> {
    const copy = buffer.slice(0);
    const res = await this.sendRequest(
      { type: 'import-binary', buffer: copy },
      { transfer: [copy] }
    );
    return res.config as ConvertedModelConfig;
  }

  async exportBinary(): Promise<{
    filename: string;
    blob: Blob;
    totalBytes: number;
    version: number;
  }> {
    const res = await this.sendRequest({ type: 'export-binary' });
    const blob =
      res.blob instanceof Blob
        ? res.blob
        : res.buffer instanceof ArrayBuffer
          ? new Blob([res.buffer], { type: 'application/octet-stream' })
          : null;
    if (!blob || blob.size === 0) {
      throw new Error('Worker returned an empty .uor-r4.bin export.');
    }
    return {
      filename: String(res.filename || 'uor-r4-model.uor-r4.bin'),
      blob,
      totalBytes: typeof res.totalBytes === 'number' ? res.totalBytes : blob.size,
      version: typeof res.version === 'number' ? res.version : 1,
    };
  }

  async loadDistilledDraftFile(file: File): Promise<{ entryCount: number; filename: string }> {
    const res = await this.sendRequest({
      type: 'load-d11-draft',
      file,
      filename: file.name,
    });
    return {
      entryCount: Number(res.entryCount ?? 0),
      filename: String(res.filename ?? file.name),
    };
  }

  async loadDistilledDraftFromUrl(
    url: string,
    filename?: string
  ): Promise<{ entryCount: number; filename: string }> {
    const safeUrl = normalizeAndValidateHfDraftUrl(url);
    const resp = await fetch(safeUrl, {
      method: 'GET',
      mode: 'cors',
      credentials: 'omit',
      redirect: 'follow',
    });
    if (!resp.ok) {
      throw new Error(`D11 draft download failed (HTTP ${resp.status}).`);
    }
    const jsonText = await resp.text();
    const resolvedName =
      filename?.trim() || safeUrl.split('/').pop() || 'd11-draft.json';
    const res = await this.sendRequest({
      type: 'load-d11-draft',
      jsonText,
      filename: resolvedName,
    });
    return {
      entryCount: Number(res.entryCount ?? 0),
      filename: String(res.filename ?? resolvedName),
    };
  }

  async clearDistilledDraft(): Promise<void> {
    await this.sendRequest({ type: 'clear-d11-draft' });
  }

  async clearOfflineCache(): Promise<void> {
    await this.sendRequest({ type: 'clear-offline' });
  }

  async resetConversation(): Promise<void> {
    if (!this.worker) return;
    await this.sendRequest({ type: 'reset-conversation' });
  }

  abort(): void {
    if (this.worker) {
      this.worker.postMessage({ type: 'abort' });
    }
  }

  async prewarmSystemPrompt(
    systemPrompt: string,
    options?: {
      useEpanechnikovSparsemax?: boolean;
      preserve4DHopfFiber?: boolean;
    }
  ): Promise<{ prewarmedTokens: number; totalTokens: number; elapsedMs: number; aborted: boolean }> {
    if (!this.worker || !this.latestStatus.loaded) {
      return { prewarmedTokens: 0, totalTokens: 0, elapsedMs: 0, aborted: false };
    }
    try {
      const res = await this.sendRequest({
        type: 'prewarm',
        systemPrompt,
        useEpanechnikovSparsemax: options?.useEpanechnikovSparsemax ?? true,
        preserve4DHopfFiber: options?.preserve4DHopfFiber ?? true,
      });
      return {
        prewarmedTokens: Number(res.prewarmedTokens ?? 0),
        totalTokens: Number(res.totalTokens ?? 0),
        elapsedMs: Number(res.elapsedMs ?? 0),
        aborted: Boolean(res.aborted),
      };
    } catch {
      return { prewarmedTokens: 0, totalTokens: 0, elapsedMs: 0, aborted: true };
    }
  }

  async warmDraftContext(text: string): Promise<number> {
    if (!this.worker || !this.latestStatus.loaded) return 0;
    try {
      const res = await this.sendRequest({ type: 'warm-draft', text });
      return Number(res.entries ?? 0);
    } catch {
      return 0;
    }
  }

  async generateChat(
    messages: readonly ChatTurnMessage[],
    options: {
      maxNewTokens?: number;
      temperature?: number;
      topP?: number;
      useEpanechnikovSparsemax?: boolean;
      preserve4DHopfFiber?: boolean;
      useSpeculativeD11?: boolean;
      thinkingBudget?: number | null;
      allowedToolNames?: readonly string[];
      forcedAssistantPrefix?: string;
      stopOnToolCallClose?: boolean;
      onPrefill?: (done: number, total: number, cachedPrefix: number) => void;
      onToken?: (ev: ConvertedTokenStreamEvent) => void;
    }
  ): Promise<ConvertedGenerationResult> {
    const res = await this.sendRequest(
      {
        type: 'generate',
        messages,
        maxNewTokens: options.maxNewTokens ?? 1024,
        temperature: options.temperature ?? 0.35,
        topP: options.topP ?? 0.9,
        useEpanechnikovSparsemax: options.useEpanechnikovSparsemax ?? true,
        preserve4DHopfFiber: options.preserve4DHopfFiber ?? true,
        useSpeculativeD11: options.useSpeculativeD11,
        thinkingBudget: options.thinkingBudget ?? null,
        allowedToolNames: options.allowedToolNames,
        forcedAssistantPrefix: options.forcedAssistantPrefix,
        stopOnToolCallClose: options.stopOnToolCallClose,
      },
      { onToken: options.onToken, onPrefill: options.onPrefill }
    );
    return res.result as ConvertedGenerationResult;
  }
}

export const GLOBAL_CONVERTED_MODEL_CLIENT = new ConvertedUorR4Client();
