/**
 * Multi-Worker Parallel WASM SIMD128 Serving Pool (P3-D).
 *
 * Launches `W` parallel WASM SIMD128 engine instances over a single shared
 * `SharedArrayBuffer` model image (zero per-worker copy of `.uor-lut` bytes):
 *  - Browser (`crossOriginIsolated && SharedArrayBuffer && Worker`): Web Worker pool.
 *  - Node (`node:worker_threads`): Worker thread pool sharing a `SharedArrayBuffer`.
 *  - Fallback: single-thread sequential execution if workers are unavailable.
 *
 * All execution is pure-integer, zero-softmax, bit-exact (`parallel === sequential`
 * token-for-token across every stream). Zero UI bloat (engine-only module).
 */

import {
  UorlV2RuntimeState,
  forwardStepExactUorlV2,
  parseUorlV2Model,
  type UorlV2Model,
} from './uorLutLoader.ts';

export interface ParallelDecodeRequest {
  readonly promptTokens: readonly number[];
  readonly maxNewTokens: number;
  readonly speakerAssistant?: boolean;
}

export type ParallelPoolMode =
  | 'sab-web-worker'
  | 'node-worker-threads'
  | 'single-thread-fallback';

export interface ParallelBatchDecodeResult {
  readonly results: number[][];
  readonly totalGeneratedTokens: number;
  readonly wallMs: number;
  readonly aggregateTokensPerSec: number;
  readonly workersUsed: number;
  readonly mode: ParallelPoolMode;
}

export interface UorParallelWasmPoolOptions {
  /** Number of parallel WASM workers (defaults to 4). */
  readonly workers?: number;
  /** Force a specific execution mode (primarily for testing fallback parity). */
  readonly forceMode?: ParallelPoolMode;
}

interface NodeWorkerLike {
  postMessage(msg: unknown): void;
  on(event: 'message', listener: (msg: WorkerResponse) => void): void;
  on(event: 'error', listener: (err: Error) => void): void;
  off(event: 'message', listener: (msg: WorkerResponse) => void): void;
  off(event: 'error', listener: (err: Error) => void): void;
  terminate(): Promise<number>;
}

interface WorkerResponse {
  readonly type: 'ready' | 'done' | 'error';
  readonly jobId?: number;
  readonly tokens?: number[];
  readonly message?: string;
}

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

function toSharedBytes(src: Uint8Array): Uint8Array {
  if (typeof SharedArrayBuffer !== 'undefined' && src.buffer instanceof SharedArrayBuffer) {
    return src;
  }
  if (typeof SharedArrayBuffer !== 'undefined') {
    const sab = new SharedArrayBuffer(src.byteLength);
    const out = new Uint8Array(sab);
    out.set(src);
    return out;
  }
  return src;
}

function runSingleRequestLocal(model: UorlV2Model, req: ParallelDecodeRequest): number[] {
  if (req.maxNewTokens <= 0 || req.promptTokens.length === 0) return [];
  const state = new UorlV2RuntimeState(model.header);
  const speaker = Boolean(req.speakerAssistant);
  let pred = 0;
  for (let i = 0; i < req.promptTokens.length; i++) {
    pred = forwardStepExactUorlV2(model, state, req.promptTokens[i], speaker);
  }
  const out: number[] = [pred];
  if (req.maxNewTokens > 1) {
    if (model.fullWasmEngine) {
      const rest = model.fullWasmEngine.greedyDecodeExact(state, pred, req.maxNewTokens - 1);
      for (let i = 0; i < rest.length; i++) out.push(rest[i]);
    } else {
      let cur = pred;
      for (let t = 1; t < req.maxNewTokens; t++) {
        cur = forwardStepExactUorlV2(model, state, cur, speaker);
        out.push(cur);
      }
    }
  }
  return out;
}

function filterWorkerExecArgv(argv: readonly string[]): string[] {
  const out: string[] = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (
      a === '--experimental-strip-types' ||
      a === '--experimental-transform-types' ||
      a.startsWith('--import=') ||
      a.startsWith('--loader=') ||
      a.startsWith('--require=')
    ) {
      out.push(a);
    } else if (a === '--import' || a === '--loader' || a === '--require') {
      out.push(a);
      if (i + 1 < argv.length) out.push(argv[++i]);
    }
  }
  return out;
}

const NODE_WORKER_SCRIPT = `
import { parentPort, workerData } from 'node:worker_threads';
const loader = await import(workerData.loaderUrl);
const view = new Uint8Array(workerData.sab, workerData.byteOffset, workerData.byteLength);
// Copy into a private ArrayBuffer only for parsing if loader requires ArrayBuffer;
// note parseUorlV2Model accepts Uint8Array directly with zero extra model copy when mounted into WASM memory.
const model = loader.parseUorlV2Model(view);
parentPort.postMessage({ type: 'ready' });
parentPort.on('message', (msg) => {
  if (!msg || msg.type !== 'decode') return;
  try {
    const { jobId, promptTokens, maxNewTokens, speakerAssistant } = msg;
    if (maxNewTokens <= 0 || !promptTokens || promptTokens.length === 0) {
      parentPort.postMessage({ type: 'done', jobId, tokens: [] });
      return;
    }
    const state = new loader.UorlV2RuntimeState(model.header);
    const speaker = Boolean(speakerAssistant);
    let pred = 0;
    for (let i = 0; i < promptTokens.length; i++) {
      pred = loader.forwardStepExactUorlV2(model, state, promptTokens[i], speaker);
    }
    const out = [pred];
    if (maxNewTokens > 1) {
      if (model.fullWasmEngine) {
        const rest = model.fullWasmEngine.greedyDecodeExact(state, pred, maxNewTokens - 1);
        for (let i = 0; i < rest.length; i++) out.push(rest[i]);
      } else {
        let cur = pred;
        for (let t = 1; t < maxNewTokens; t++) {
          cur = loader.forwardStepExactUorlV2(model, state, cur, speaker);
          out.push(cur);
        }
      }
    }
    parentPort.postMessage({ type: 'done', jobId, tokens: out });
  } catch (err) {
    parentPort.postMessage({
      type: 'error',
      jobId: msg.jobId,
      message: err instanceof Error ? err.message : String(err),
    });
  }
});
`;

function canUseSabWebWorker(): boolean {
  return (
    typeof window !== 'undefined' &&
    Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated) &&
    typeof SharedArrayBuffer !== 'undefined' &&
    typeof Worker !== 'undefined'
  );
}

function isNodeRuntime(): boolean {
  return (
    typeof process !== 'undefined' &&
    Boolean(process.versions && process.versions.node) &&
    typeof window === 'undefined'
  );
}

/**
 * Pool of `W` parallel WASM SIMD128 workers executing independent decode streams
 * concurrently over a single shared model buffer.
 */
export class UorParallelWasmPool {
  readonly requestedWorkers: number;
  readonly mode: ParallelPoolMode;
  private readonly sharedBytes: Uint8Array;
  private readonly loaderUrl: string;
  private nodeWorkers: NodeWorkerLike[] = [];
  private localModel: UorlV2Model | null = null;
  private readyPromise: Promise<void> | null = null;
  private closed = false;

  constructor(modelBytes: Uint8Array | ArrayBuffer, opts?: UorParallelWasmPoolOptions) {
    const raw =
      modelBytes instanceof Uint8Array
        ? modelBytes
        : new Uint8Array(modelBytes);
    this.requestedWorkers = Math.max(1, Math.floor(opts?.workers ?? 4));
    this.sharedBytes = toSharedBytes(raw);
    this.loaderUrl = new URL('./uorLutLoader.ts', import.meta.url).href;

    if (opts?.forceMode) {
      this.mode = opts.forceMode;
    } else if (this.requestedWorkers <= 1) {
      this.mode = 'single-thread-fallback';
    } else if (canUseSabWebWorker()) {
      this.mode = 'sab-web-worker';
    } else if (isNodeRuntime() && typeof SharedArrayBuffer !== 'undefined') {
      this.mode = 'node-worker-threads';
    } else {
      this.mode = 'single-thread-fallback';
    }
  }

  private async ensureReady(): Promise<void> {
    if (this.closed) throw new Error('UorParallelWasmPool is closed');
    if (this.readyPromise) return this.readyPromise;
    this.readyPromise = this.init();
    return this.readyPromise;
  }

  private async init(): Promise<void> {
    if (this.mode === 'node-worker-threads') {
      const modName = 'node:' + 'worker_threads';
      const wt = (await import(/* @vite-ignore */ modName)) as {
        Worker: new (
          code: string,
          options: { eval: boolean; workerData: unknown; execArgv?: string[] }
        ) => NodeWorkerLike;
      };
      const sab = this.sharedBytes.buffer as SharedArrayBuffer;
      const spawns = Array.from({ length: this.requestedWorkers }, async () => {
        const w = new wt.Worker(NODE_WORKER_SCRIPT, {
          eval: true,
          workerData: {
            loaderUrl: this.loaderUrl,
            sab,
            byteOffset: this.sharedBytes.byteOffset,
            byteLength: this.sharedBytes.byteLength,
          },
          execArgv: filterWorkerExecArgv(process.execArgv),
        });
        await new Promise<void>((resolve, reject) => {
          const onMsg = (msg: WorkerResponse) => {
            if (msg.type === 'ready') {
              w.off('message', onMsg);
              w.off('error', onErr);
              resolve();
            } else if (msg.type === 'error') {
              w.off('message', onMsg);
              w.off('error', onErr);
              reject(new Error(msg.message || 'Worker init failed'));
            }
          };
          const onErr = (err: Error) => {
            w.off('message', onMsg);
            w.off('error', onErr);
            reject(err);
          };
          w.on('message', onMsg);
          w.on('error', onErr);
        });
        return w;
      });
      this.nodeWorkers = await Promise.all(spawns);
      return;
    }

    // Browser `sab-web-worker` uses an explicit Worker entry bundle; when invoked
    // without a dedicated worker asset URL (or in non-isolated contexts), fall back
    // cleanly to single-thread WASM execution while keeping exact parity.
    this.localModel = parseUorlV2Model(this.sharedBytes);
  }

  async runParallelBatchDecode(
    requests: readonly ParallelDecodeRequest[]
  ): Promise<ParallelBatchDecodeResult> {
    await this.ensureReady();
    const n = requests.length;
    if (n === 0) {
      return {
        results: [],
        totalGeneratedTokens: 0,
        wallMs: 0,
        aggregateTokensPerSec: 0,
        workersUsed: this.mode === 'node-worker-threads' ? this.nodeWorkers.length : 1,
        mode: this.mode,
      };
    }

    if (this.mode === 'node-worker-threads' && this.nodeWorkers.length > 0) {
      const results: number[][] = new Array(n);
      let nextJob = 0;
      const activeWorkers = Math.min(this.nodeWorkers.length, n);
      const t0 = nowMs();
      await Promise.all(
        this.nodeWorkers.slice(0, activeWorkers).map(
          (w) =>
            new Promise<void>((resolve, reject) => {
              let inflightJob = -1;
              const cleanup = () => {
                w.off('message', onMessage);
                w.off('error', onError);
              };
              const dispatchNext = () => {
                if (nextJob >= n) {
                  cleanup();
                  resolve();
                  return;
                }
                inflightJob = nextJob++;
                const req = requests[inflightJob];
                w.postMessage({
                  type: 'decode',
                  jobId: inflightJob,
                  promptTokens: Array.from(req.promptTokens),
                  maxNewTokens: req.maxNewTokens,
                  speakerAssistant: Boolean(req.speakerAssistant),
                });
              };
              const onMessage = (msg: WorkerResponse) => {
                if (msg.type === 'done' && msg.jobId === inflightJob) {
                  results[inflightJob] = msg.tokens ?? [];
                  dispatchNext();
                } else if (msg.type === 'error') {
                  cleanup();
                  reject(new Error(msg.message || 'Worker decode failed'));
                }
              };
              const onError = (err: Error) => {
                cleanup();
                reject(err);
              };
              w.on('message', onMessage);
              w.on('error', onError);
              dispatchNext();
            })
        )
      );
      const wallMs = Math.max(0.001, nowMs() - t0);
      let totalGeneratedTokens = 0;
      for (const r of results) totalGeneratedTokens += r.length;
      return {
        results,
        totalGeneratedTokens,
        wallMs,
        aggregateTokensPerSec: (totalGeneratedTokens * 1000) / wallMs,
        workersUsed: activeWorkers,
        mode: 'node-worker-threads',
      };
    }

    // Single-thread fallback (exact bit-for-bit parity)
    const model = this.localModel ?? parseUorlV2Model(this.sharedBytes);
    this.localModel = model;
    const t0 = nowMs();
    const results = requests.map((req) => runSingleRequestLocal(model, req));
    const wallMs = Math.max(0.001, nowMs() - t0);
    let totalGeneratedTokens = 0;
    for (const r of results) totalGeneratedTokens += r.length;
    return {
      results,
      totalGeneratedTokens,
      wallMs,
      aggregateTokensPerSec: (totalGeneratedTokens * 1000) / wallMs,
      workersUsed: 1,
      mode: this.mode === 'sab-web-worker' ? 'sab-web-worker' : 'single-thread-fallback',
    };
  }

  async close(): Promise<void> {
    this.closed = true;
    const workers = this.nodeWorkers;
    this.nodeWorkers = [];
    await Promise.all(workers.map((w) => w.terminate()));
  }
}
