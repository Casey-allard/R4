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
  WorkerRuntimeTelemetrySnapshot,
  WorkerTileBankMetadata,
} from './nativeUorlWorkerProtocol.ts';
import { publishOpfsRuntimeTelemetry } from './uorOpfsStore.ts';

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
  private sliceWorkers: Worker[] = [];
  private nextReqId = 1;
  private readonly pending = new Map<number, PendingCall<unknown>>();
  private disposed = false;

  private disposeSliceWorkers(): void {
    for (const w of this.sliceWorkers) {
      try {
        w.terminate();
      } catch {
        // ignore termination errors
      }
    }
    this.sliceWorkers = [];
  }

  private async handleSpawnSlicePool(
    req: Extract<NativeUorlWorkerResponse, { type: 'SPAWN_SLICE_POOL' }>
  ): Promise<void> {
    this.disposeSliceWorkers();
    const spawned: Worker[] = [];
    let ok = false;
    try {
      const readyPromises: Promise<void>[] = [];
      for (let wid = 1; wid < req.numWorkers; wid++) {
        const w = new Worker(new URL('./uorlh2SliceWorker.ts', import.meta.url), {
          type: 'module',
        });
        spawned.push(w);
        readyPromises.push(
          new Promise<void>((resolve, reject) => {
            const timer = setTimeout(() => {
              reject(new Error(`Main-thread slice worker ${wid} READY timed out`));
            }, 5000);
            w.onmessage = (ev: MessageEvent<{ type?: string; error?: string }>) => {
              if (ev.data?.type === 'READY') {
                clearTimeout(timer);
                resolve();
              } else {
                clearTimeout(timer);
                reject(new Error(ev.data?.error || `Main-thread slice worker ${wid} failed`));
              }
            };
            w.onerror = (err) => {
              clearTimeout(timer);
              reject(new Error(err?.message || `Main-thread slice worker ${wid} error`));
            };
            w.onmessageerror = () => {
              clearTimeout(timer);
              reject(new Error(`Main-thread slice worker ${wid} messageerror`));
            };
          })
        );
        w.postMessage({
          sab: req.sab,
          sharedMem: req.sharedMem,
          wasmBytes: req.wasmBytes,
          wid,
          numWorkers: req.numWorkers,
          initGen: req.initGen,
        });
      }
      await Promise.all(readyPromises);
      if (!this.disposed) {
        this.sliceWorkers = spawned;
        ok = true;
      } else {
        for (const w of spawned) {
          try { w.terminate(); } catch { /* ignore */ }
        }
      }
    } catch {
      for (const w of spawned) {
        try { w.terminate(); } catch { /* ignore */ }
      }
      this.sliceWorkers = [];
      ok = false;
    }
    if (!this.disposed) {
      this.worker.postMessage({
        type: 'SLICE_POOL_READY',
        reqId: 0,
        poolReqId: req.poolReqId,
        activeWorkers: ok ? req.numWorkers : 1,
      } satisfies NativeUorlWorkerRequest);
    }
  }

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

  private publishTelemetrySnapshot(telemetry: WorkerRuntimeTelemetrySnapshot): void {
    publishOpfsRuntimeTelemetry({
      pager: telemetry.opfsPager,
      activeTileBank: telemetry.activeTileBank
        ? {
            filename: telemetry.activeTileBank.filename,
            opfsPackageId: telemetry.activeTileBank.opfsPackageId,
            fileBytes: telemetry.activeTileBank.fileBytes,
            verified: telemetry.activeTileBank.verified,
            verifyMs: telemetry.activeTileBank.verifyMs,
            matrixCount: telemetry.activeTileBank.matrices.length,
            compression: telemetry.activeTileBank.compression,
          }
        : null,
      decodeBatchSize: telemetry.lastDecodeBatchSize,
      totalBatchedTokens: telemetry.totalBatchedTokens,
      totalDecodeBatches: telemetry.totalDecodeBatches,
      source: 'worker',
      updatedAtIso: telemetry.updatedAtIso,
    });
  }

  private handleMessage(res: NativeUorlWorkerResponse): void {
    if (res.type === 'SPAWN_SLICE_POOL') {
      void this.handleSpawnSlicePool(res);
      return;
    }
    if (res.type === 'DISPOSE_SLICE_POOL') {
      this.disposeSliceWorkers();
      return;
    }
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
      if (res.meta.pagerStats) {
        publishOpfsRuntimeTelemetry({ pager: res.meta.pagerStats, source: 'worker' });
      }
      entry.resolve(res.meta);
      return;
    }
    if (res.type === 'TILE_BANK_LOADED') {
      this.publishTelemetrySnapshot(res.telemetry);
      entry.resolve({ tileBank: res.tileBank, telemetry: res.telemetry });
      return;
    }
    if (res.type === 'TELEMETRY') {
      this.publishTelemetrySnapshot(res.telemetry);
      entry.resolve(res.telemetry);
      return;
    }
    if (res.type === 'GENERATE_DONE') {
      if (res.result.decodeBatchSize !== undefined) {
        publishOpfsRuntimeTelemetry({
          decodeBatchSize: res.result.decodeBatchSize,
          source: 'worker',
        });
      }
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

  async loadTileBankBytes(
    id: string,
    filename: string,
    bytes: ArrayBuffer | Uint8Array
  ): Promise<{ tileBank: WorkerTileBankMetadata; telemetry: WorkerRuntimeTelemetrySnapshot }> {
    const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const copy = new Uint8Array(src.byteLength);
    copy.set(src);
    return this.call<{ tileBank: WorkerTileBankMetadata; telemetry: WorkerRuntimeTelemetrySnapshot }>(
      (reqId) => ({
        type: 'LOAD_TILE_BANK_BYTES',
        reqId,
        id,
        filename,
        bytes: copy.buffer,
      }),
      { transfer: [copy.buffer] }
    );
  }

  async loadTileBankFromOpfs(
    packageId: string
  ): Promise<{ tileBank: WorkerTileBankMetadata; telemetry: WorkerRuntimeTelemetrySnapshot }> {
    return this.call<{ tileBank: WorkerTileBankMetadata; telemetry: WorkerRuntimeTelemetrySnapshot }>(
      (reqId) => ({
        type: 'LOAD_TILE_BANK_OPFS',
        reqId,
        packageId,
      })
    );
  }

  async saveTileBankToOpfs(
    filename: string,
    bytes: ArrayBuffer | Uint8Array,
    chunkSizeBytes?: number
  ): Promise<{ tileBank: WorkerTileBankMetadata; telemetry: WorkerRuntimeTelemetrySnapshot }> {
    const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const copy = new Uint8Array(src.byteLength);
    copy.set(src);
    return this.call<{ tileBank: WorkerTileBankMetadata; telemetry: WorkerRuntimeTelemetrySnapshot }>(
      (reqId) => ({
        type: 'SAVE_TILE_BANK_OPFS',
        reqId,
        filename,
        bytes: copy.buffer,
        ...(chunkSizeBytes !== undefined ? { chunkSizeBytes } : {}),
      }),
      { transfer: [copy.buffer] }
    );
  }

  async runStage3CSelfTest(
    chunkSizeBytes?: number
  ): Promise<{ tileBank: WorkerTileBankMetadata; telemetry: WorkerRuntimeTelemetrySnapshot }> {
    return this.call<{ tileBank: WorkerTileBankMetadata; telemetry: WorkerRuntimeTelemetrySnapshot }>(
      (reqId) => ({
        type: 'RUN_STAGE3C_SELFTEST',
        reqId,
        ...(chunkSizeBytes !== undefined ? { chunkSizeBytes } : {}),
      })
    );
  }

  async getTelemetry(): Promise<WorkerRuntimeTelemetrySnapshot> {
    return this.call<WorkerRuntimeTelemetrySnapshot>((reqId) => ({
      type: 'GET_TELEMETRY',
      reqId,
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
      decodeBatchSize?: number;
      fastExitStage3A?: boolean;
      signal?: AbortSignal;
    },
    onBatch?: (batch: NativeUorlWorkerTokenBatch) => void
  ): Promise<NativeUorlWorkerGenerateResult> {
    const result = await this.call<NativeUorlWorkerGenerateResult>(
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
        ...(opts.decodeBatchSize !== undefined ? { decodeBatchSize: opts.decodeBatchSize } : {}),
        ...(opts.fastExitStage3A !== undefined ? { fastExitStage3A: opts.fastExitStage3A } : {}),
      }),
      {
        onBatch,
        signal: opts.signal,
      }
    );
    await this.getTelemetry().catch(() => undefined);
    return result;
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

  isDisposed(): boolean {
    return this.disposed;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const [, entry] of this.pending) {
      entry.reject(new Error('NativeUorlWorkerClient disposed.'));
    }
    this.pending.clear();
    this.disposeSliceWorkers();
    this.worker.terminate();
  }
}
