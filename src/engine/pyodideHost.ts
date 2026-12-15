// Client-side host manager for CPython 3.12+ WebAssembly (Pyodide + micropip)
// running in a dedicated browser Web Worker (/vm/pyodide-worker.mjs).
// Bidirectional /workspace sync with IndexedDB BrowserFS — zero Google Cloud backend!

import { GLOBAL_BROWSER_FS, WORKSPACE_MOUNT } from './browserIndexedDbFs';
import { withBase } from './runtimeEnv';
import type { ParsedPythonCommand } from './unifiedShellRouting';
import { loadVmNetworkConfig, type VmNetworkConfig } from './vmNetworking';

export type PyodideState = 'idle' | 'loading' | 'online' | 'error';

export interface PyodideStatus {
  readonly state: PyodideState;
  readonly version: string | null;
  readonly error: string | null;
}

export interface PyodideExecResult {
  readonly ok: boolean;
  readonly exitCode: number;
  readonly stdout: string;
  readonly stderr: string;
  readonly cwd: string;
  readonly runtime: 'pyodide-wasm';
  readonly updatedFiles: boolean;
}

export interface PyodideReplResult {
  readonly exited: boolean;
  readonly needsMore: boolean;
  readonly stdout: string;
  readonly stderr: string;
  readonly updatedFiles: boolean;
}

const BINARY_EXT_RE =
  /\.(png|jpe?g|gif|webp|ico|woff2?|ttf|otf|wasm|bin|lut|d11|holo|zip|gz|xz|tar|pdf|pyc|whl|npy|npz)$/i;
const MAX_SYNC_FILES = 200;
const MAX_SYNC_BYTES = 512 * 1024;
const dec = new TextDecoder();

function fingerprintBytes(bytes: Uint8Array): string {
  let h = 2166136261;
  for (let i = 0; i < bytes.length; i += 1) {
    h ^= bytes[i];
    h = Math.imul(h, 16777619);
  }
  return `${bytes.length}:${(h >>> 0).toString(16)}`;
}

export class PyodideHost {
  private worker: Worker | null = null;
  private readyPromise: Promise<void> | null = null;
  private pending = new Map<
    number,
    { resolve: (data: Record<string, unknown>) => void; reject: (err: Error) => void }
  >();
  private nextId = 1;
  private queue: Promise<unknown> = Promise.resolve();
  private state: PyodideState = 'idle';
  private version: string | null = null;
  private error: string | null = null;
  private statusListeners = new Set<(status: PyodideStatus) => void>();
  private progressListeners = new Set<(msg: string) => void>();
  private workspaceChangeListeners = new Set<() => void>();

  public getStatus(): PyodideStatus {
    return {
      state: this.state,
      version: this.version,
      error: this.error,
    };
  }

  public subscribeStatus(listener: (status: PyodideStatus) => void): () => void {
    this.statusListeners.add(listener);
    listener(this.getStatus());
    return () => {
      this.statusListeners.delete(listener);
    };
  }

  public subscribeProgress(listener: (msg: string) => void): () => void {
    this.progressListeners.add(listener);
    return () => {
      this.progressListeners.delete(listener);
    };
  }

  public subscribeWorkspaceChanges(listener: () => void): () => void {
    this.workspaceChangeListeners.add(listener);
    return () => {
      this.workspaceChangeListeners.delete(listener);
    };
  }

  private emitStatus(): void {
    const snap = this.getStatus();
    for (const l of this.statusListeners) l(snap);
  }

  private emitProgress(msg: string): void {
    for (const l of this.progressListeners) l(msg);
  }

  private emitWorkspaceChanged(): void {
    for (const l of this.workspaceChangeListeners) l();
  }

  private postToWorker(
    action: string,
    payload: Record<string, unknown> = {}
  ): Promise<Record<string, unknown>> {
    if (!this.worker) {
      return Promise.reject(new Error('Pyodide worker is not started'));
    }
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker!.postMessage({ id, action, payload });
    });
  }

  public async ensureReady(): Promise<void> {
    if (this.worker && this.state === 'online') return;
    if (this.readyPromise) return this.readyPromise;

    this.state = 'loading';
    this.error = null;
    this.emitStatus();

    this.readyPromise = (async () => {
      if (typeof Worker === 'undefined') {
        throw new Error('Web Workers are unavailable in this environment');
      }
      const worker = new Worker(withBase('vm/pyodide-worker.mjs'), { type: 'module' });
      this.worker = worker;

      worker.onmessage = (ev: MessageEvent) => {
        const msg = (ev.data || {}) as Record<string, unknown>;
        if (msg.kind === 'progress' && typeof msg.message === 'string') {
          this.emitProgress(msg.message);
          return;
        }
        const id = Number(msg.id);
        const waiter = this.pending.get(id);
        if (!waiter) return;
        this.pending.delete(id);
        if (msg.ok) waiter.resolve(msg);
        else waiter.reject(new Error(String(msg.error || 'Pyodide execution failed')));
      };

      worker.onerror = (ev) => {
        const errMsg = ev.message || 'Pyodide WebAssembly worker crashed';
        this.state = 'error';
        this.error = errMsg;
        this.emitStatus();
        for (const waiter of this.pending.values()) {
          waiter.reject(new Error(errMsg));
        }
        this.pending.clear();
      };

      const res = await this.postToWorker('init');
      this.version = typeof res.version === 'string' ? res.version : '3.12';
      this.state = 'online';
      this.error = null;
      this.emitStatus();
    })().catch((err) => {
      this.state = 'error';
      this.error = err instanceof Error ? err.message : String(err);
      this.readyPromise = null;
      if (this.worker) {
        try {
          this.worker.terminate();
        } catch {
          // ignore
        }
        this.worker = null;
      }
      this.emitStatus();
      throw err;
    });

    return this.readyPromise;
  }

  private async snapshotWorkspaceForWorker(): Promise<{
    files: Array<{ path: string; bytes: Uint8Array }>;
    fingerprints: Map<string, string>;
  }> {
    await GLOBAL_BROWSER_FS.hydrateFromIndexedDb();
    const entries = GLOBAL_BROWSER_FS.listAllEntries(WORKSPACE_MOUNT);
    const files: Array<{ path: string; bytes: Uint8Array }> = [];
    const fingerprints = new Map<string, string>();
    for (const entry of entries) {
      if (entry.kind !== 'file') continue;
      if (!entry.path.startsWith(`${WORKSPACE_MOUNT}/`)) continue;
      const rel = entry.path.slice(WORKSPACE_MOUNT.length + 1).replace(/^\/+/, '');
      if (!rel || files.length >= MAX_SYNC_FILES) continue;
      try {
        const bytes = GLOBAL_BROWSER_FS.readBinaryFile(entry.path, '/');
        if (bytes.byteLength > MAX_SYNC_BYTES) continue;
        files.push({ path: rel, bytes });
        fingerprints.set(rel, fingerprintBytes(bytes));
      } catch {
        // ignore unreadable file
      }
    }
    return { files, fingerprints };
  }

  private applyReturnedWorkspaceFiles(
    returned: Array<{ path: string; bytes: Uint8Array }>,
    prevFingerprints: Map<string, string>
  ): boolean {
    let changed = false;
    for (const item of returned || []) {
      const rel = String(item.path || '').replace(/^\/+/, '');
      if (!rel) continue;
      const bytes = item.bytes instanceof Uint8Array ? item.bytes : new Uint8Array(item.bytes || []);
      const fp = fingerprintBytes(bytes);
      if (prevFingerprints.get(rel) !== fp) {
        const abs = `${WORKSPACE_MOUNT}/${rel}`;
        if (BINARY_EXT_RE.test(rel)) {
          GLOBAL_BROWSER_FS.writeBinaryFile(abs, bytes, '/');
        } else {
          GLOBAL_BROWSER_FS.writeTextFile(abs, dec.decode(bytes), '/');
        }
        changed = true;
      }
    }
    if (changed) {
      this.emitWorkspaceChanged();
    }
    return changed;
  }

  public async execParsed(
    spec: ParsedPythonCommand,
    options?: { cwd?: string; networkConfig?: VmNetworkConfig }
  ): Promise<PyodideExecResult> {
    const run = this.queue.then(async (): Promise<PyodideExecResult> => {
      await this.ensureReady();
      const netCfg = options?.networkConfig ?? loadVmNetworkConfig();
      const { files, fingerprints } = await this.snapshotWorkspaceForWorker();
      const resp = await this.postToWorker('exec', {
        spec,
        cwd: options?.cwd || '/workspace',
        offline: netCfg.mode === 'offline',
        workspaceFiles: files,
      });
      const result = (resp.result || {}) as {
        ok?: boolean;
        exitCode?: number;
        stdout?: string;
        stderr?: string;
        cwd?: string;
        files?: Array<{ path: string; bytes: Uint8Array }>;
      };
      const updatedFiles = this.applyReturnedWorkspaceFiles(result.files || [], fingerprints);
      return {
        ok: Boolean(result.ok),
        exitCode: typeof result.exitCode === 'number' ? result.exitCode : 0,
        stdout: String(result.stdout || ''),
        stderr: String(result.stderr || ''),
        cwd: String(result.cwd || options?.cwd || '/workspace'),
        runtime: 'pyodide-wasm',
        updatedFiles,
      };
    });
    this.queue = run.catch(() => {});
    return run;
  }

  public async execReplLine(line: string, cwd = '/workspace'): Promise<PyodideReplResult> {
    const run = this.queue.then(async (): Promise<PyodideReplResult> => {
      await this.ensureReady();
      const { files, fingerprints } = await this.snapshotWorkspaceForWorker();
      const resp = await this.postToWorker('repl_line', {
        line,
        cwd,
        workspaceFiles: files,
      });
      const result = (resp.result || {}) as {
        exited?: boolean;
        needsMore?: boolean;
        stdout?: string;
        stderr?: string;
        files?: Array<{ path: string; bytes: Uint8Array }>;
      };
      const updatedFiles =
        !result.needsMore && Array.isArray(result.files) && result.files.length > 0
          ? this.applyReturnedWorkspaceFiles(result.files, fingerprints)
          : false;
      return {
        exited: Boolean(result.exited),
        needsMore: Boolean(result.needsMore),
        stdout: String(result.stdout || ''),
        stderr: String(result.stderr || ''),
        updatedFiles,
      };
    });
    this.queue = run.catch(() => {});
    return run;
  }

  public async resetRepl(): Promise<void> {
    if (!this.worker || this.state !== 'online') return;
    await this.postToWorker('repl_reset').catch(() => {});
  }

  public async reset(): Promise<void> {
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch {
        // ignore
      }
      this.worker = null;
    }
    this.readyPromise = null;
    this.pending.clear();
    this.state = 'idle';
    this.version = null;
    this.error = null;
    this.emitStatus();
  }
}

export const GLOBAL_PYODIDE_HOST = new PyodideHost();
