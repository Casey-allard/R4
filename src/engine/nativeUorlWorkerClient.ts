/**
 * Main-thread Client for Dedicated Native UORL Web Worker (`uorNativeWorker.ts`).
 */

import type {
  NativeUorlBenchmarkReceipt,
  NativeUorlWorkerGenerateResult,
  NativeUorlWorkerLoadedMetadata,
  NativeUorlWorkerRequest,
  NativeUorlWorkerResponse,
  NativeUorlWorkerTokenBatch,
} from './nativeUorlWorkerProtocol.ts';

export function canUseNativeUorlWorker(): boolean {
  try {
    return typeof Worker !== 'undefined';
  } catch {
    return false;
  }
}

interface PendingCall<T> {
  resolve: (value: T) => void;
  reject: (reason?: unknown) => void;
  onBatch?: (batch: NativeUorlWorkerTokenBatch) => void;
}

export class NativeUorlWorkerClient {
  private worker: Worker;
  private nextReqId = 1;
  private readonly pending = new Map<number, PendingCall<unknown>>();
  private disposed = false;

  constructor() {
    if (!canUseNativeUorlWorker()) {
      throw new Error('Web Workers are unavailable in this environment.');
    }
    this.worker = new Worker(new URL('./uorNativeWorker.ts', import.meta.url), {
      type: 'module',
    });
    this.worker.onmessage = (event: MessageEvent<NativeUorlWorkerResponse>) => {
      this.handleMessage(event.data);
    };
    this.worker.onerror = (err) => {
      const msg = err?.message || 'Native UORL Web Worker crashed.';
      for (const [, p] of this.pending) {
        p.reject(new Error(msg));
      }
      this.pending.clear();
    };
  }

  private handleMessage(res: NativeUorlWorkerResponse): void {
    const entry = this.pending.get(res.reqId);
    if (!entry) return;
    if (res.type === 'TOKEN_BATCH') {
      entry.onBatch?.(res.batch);
      return;
    }
    this.pending.delete(res.reqId);
    if (res.type === 'ERROR') {
      entry.reject(new Error(res.error));
      return;
    }
    if (res.type === 'LOADED') {
      entry.resolve(res.meta);
      return;
    }
    if (res.type === 'GENERATE_DONE') {
      entry.resolve(res.result);
      return;
    }
    if (res.type === 'BENCHMARK_DONE') {
      entry.resolve(res.receipt);
      return;
    }
    entry.resolve(undefined);
  }

  private call<T>(
    msgBuilder: (reqId: number) => NativeUorlWorkerRequest,
    opts?: {
      transfer?: Transferable[];
      onBatch?: (batch: NativeUorlWorkerTokenBatch) => void;
      signal?: AbortSignal;
    }
  ): Promise<T> {
    if (this.disposed) {
      return Promise.reject(new Error('NativeUorlWorkerClient has been disposed.'));
    }
    const reqId = this.nextReqId++;
    const msg = msgBuilder(reqId);
    return new Promise<T>((resolve, reject) => {
      const entry: PendingCall<T> = {
        resolve,
        reject,
        onBatch: opts?.onBatch,
      };
      this.pending.set(reqId, entry as PendingCall<unknown>);

      let abortHandler: (() => void) | null = null;
      if (opts?.signal) {
        if (opts.signal.aborted) {
          this.worker.postMessage({ type: 'ABORT', reqId } satisfies NativeUorlWorkerRequest);
        } else {
          abortHandler = () => {
            if (!this.disposed) {
              this.worker.postMessage({ type: 'ABORT', reqId } satisfies NativeUorlWorkerRequest);
            }
          };
          opts.signal.addEventListener('abort', abortHandler, { once: true });
          const origResolve = entry.resolve;
          const origReject = entry.reject;
          entry.resolve = (v) => {
            if (abortHandler && opts.signal) {
              opts.signal.removeEventListener('abort', abortHandler);
            }
            origResolve(v);
          };
          entry.reject = (e) => {
            if (abortHandler && opts.signal) {
              opts.signal.removeEventListener('abort', abortHandler);
            }
            origReject(e);
          };
        }
      }

      if (opts?.transfer && opts.transfer.length > 0) {
        this.worker.postMessage(msg, opts.transfer);
      } else {
        this.worker.postMessage(msg);
      }
    });
  }

  async loadBytes(
    id: string,
    filename: string,
    bytes: ArrayBuffer | Uint8Array,
    tokenizerJson?: string | null
  ): Promise<NativeUorlWorkerLoadedMetadata> {
    // Copy into an independent transferable ArrayBuffer so caller can keep its buffer if needed
    const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const copy = new Uint8Array(src.byteLength);
    copy.set(src);
    return this.call<NativeUorlWorkerLoadedMetadata>(
      (reqId) => ({
        type: 'LOAD_BYTES',
        reqId,
        id,
        filename,
        bytes: copy.buffer,
        tokenizerJson: tokenizerJson ?? null,
      }),
      { transfer: [copy.buffer] }
    );
  }

  async loadFromOpfs(
    packageId: string,
    tokenizerJson?: string | null
  ): Promise<NativeUorlWorkerLoadedMetadata> {
    return this.call<NativeUorlWorkerLoadedMetadata>((reqId) => ({
      type: 'LOAD_OPFS',
      reqId,
      packageId,
      tokenizerJson: tokenizerJson ?? null,
    }));
  }

  async setTokenizerJson(tokenizerJson: string | null): Promise<void> {
    await this.call<void>((reqId) => ({
      type: 'SET_TOKENIZER',
      reqId,
      tokenizerJson,
    }));
  }

  async generate(
    opts: {
      prompt: string;
      maxNewTokens: number;
      repPenaltyQ8: number;
      repWindow: number;
      rawPrompt?: boolean;
      chatTemplate?: string;
      stopSequences?: readonly string[];
      signal?: AbortSignal;
    },
    onBatch?: (batch: NativeUorlWorkerTokenBatch) => void
  ): Promise<NativeUorlWorkerGenerateResult> {
    return this.call<NativeUorlWorkerGenerateResult>(
      (reqId) => ({
        type: 'GENERATE',
        reqId,
        prompt: opts.prompt,
        maxNewTokens: opts.maxNewTokens,
        repPenaltyQ8: opts.repPenaltyQ8,
        repWindow: opts.repWindow,
        rawPrompt: opts.rawPrompt,
        chatTemplate: opts.chatTemplate,
        stopSequences: opts.stopSequences,
      }),
      {
        onBatch,
        signal: opts.signal,
      }
    );
  }

  async benchmark(numTokens = 64): Promise<NativeUorlBenchmarkReceipt> {
    return this.call<NativeUorlBenchmarkReceipt>((reqId) => ({
      type: 'BENCHMARK',
      reqId,
      numTokens,
    }));
  }

  async unload(): Promise<void> {
    if (this.disposed) return;
    await this.call<void>((reqId) => ({ type: 'UNLOAD', reqId }));
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const [, entry] of this.pending) {
      entry.reject(new Error('NativeUorlWorkerClient disposed.'));
    }
    this.pending.clear();
    this.worker.terminate();
  }
}
