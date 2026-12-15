// Client-side host manager for the bundled RV64IMAC MVM MicroVM (/vm/mvm-worker.mjs +
// /vm/pkg-mvm/uor_r4_mvm_bg.wasm), OPFS/IndexedDB Copy-on-Write persistence,
// bidirectional Studio /workspace sync, and direct zero-cost browser networking.

import { GLOBAL_BROWSER_FS, WORKSPACE_MOUNT } from './browserIndexedDbFs';
import { withBase } from './runtimeEnv';
import {
  GLOBAL_STITCH_BRIDGE,
  describeNetworkMode,
  executeClientSideVmFetch,
  loadVmNetworkConfig,
  type VmNetworkConfig,
} from './vmNetworking';

export type MvmState = 'idle' | 'booting' | 'online' | 'error';

export interface MvmGuestIdentity {
  readonly architecture: string;
  readonly guest_cid: number;
  readonly cwd: string;
}

export interface MvmStatus {
  readonly state: MvmState;
  readonly identity: MvmGuestIdentity | null;
  readonly cwd: string;
  readonly persistence: 'opfs' | 'indexeddb' | 'memory';
  readonly error: string | null;
}

export interface MvmExecResult {
  readonly ok: boolean;
  readonly exitCode: number;
  readonly stdout: string;
  readonly stderr: string;
  readonly cwd: string;
  readonly runtime: 'rv64imac-mvm';
  readonly updatedFiles: boolean;
}

const OPFS_MVM_DIR = 'uor-mvm-snapshots';
const SNAPSHOT_KEY = 'studio-workspace.bin';
const IDB_NAME = 'uor-r4-mvm-cow';
const IDB_STORE = 'snapshots';
const MAX_SYNC_FILES = 180;
const MAX_SYNC_BYTES = 256 * 1024;
const enc = new TextEncoder();
const dec = new TextDecoder();

function openSnapshotIdb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function readCowSnapshot(): Promise<Uint8Array | null> {
  try {
    if (typeof navigator !== 'undefined' && navigator.storage?.getDirectory) {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle(OPFS_MVM_DIR, { create: true });
      const fh = await dir.getFileHandle(SNAPSHOT_KEY);
      const file = await fh.getFile();
      return new Uint8Array(await file.arrayBuffer());
    }
  } catch {
    // Fall through to IndexedDB
  }
  try {
    if (typeof indexedDB === 'undefined') return null;
    const db = await openSnapshotIdb();
    const val = await new Promise<ArrayBuffer | Uint8Array | null>((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).get(SNAPSHOT_KEY);
      req.onsuccess = () => resolve((req.result as ArrayBuffer | Uint8Array | null) || null);
      req.onerror = () => reject(req.error);
    });
    return val ? (val instanceof Uint8Array ? val : new Uint8Array(val)) : null;
  } catch {
    return null;
  }
}

async function writeCowSnapshot(bytes: Uint8Array): Promise<'opfs' | 'indexeddb' | 'memory'> {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  try {
    if (typeof navigator !== 'undefined' && navigator.storage?.getDirectory) {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle(OPFS_MVM_DIR, { create: true });
      const fh = await dir.getFileHandle(SNAPSHOT_KEY, { create: true });
      const writable = await fh.createWritable();
      await writable.write(u8 as unknown as BufferSource);
      await writable.close();
      return 'opfs';
    }
  } catch {
    // Fall through to IndexedDB
  }
  try {
    if (typeof indexedDB !== 'undefined') {
      const db = await openSnapshotIdb();
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(IDB_STORE, 'readwrite');
        tx.objectStore(IDB_STORE).put(u8, SNAPSHOT_KEY);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      return 'indexeddb';
    }
  } catch {
    // Memory only
  }
  return 'memory';
}

async function clearCowSnapshot(): Promise<void> {
  try {
    if (typeof navigator !== 'undefined' && navigator.storage?.getDirectory) {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle(OPFS_MVM_DIR, { create: true });
      await dir.removeEntry(SNAPSHOT_KEY).catch(() => {});
    }
  } catch {
    // ignore
  }
  try {
    if (typeof indexedDB !== 'undefined') {
      const db = await openSnapshotIdb();
      await new Promise<void>((resolve) => {
        const tx = db.transaction(IDB_STORE, 'readwrite');
        tx.objectStore(IDB_STORE).delete(SNAPSHOT_KEY);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      });
    }
  } catch {
    // ignore
  }
}

export function parseMvmNetworkCommand(cmd: string): {
  kind: 'fetch' | 'net-status';
  url?: string;
  method?: string;
} | null {
  const trimmed = cmd.trim();
  if (trimmed === 'net-status' || trimmed === 'stitch-status') {
    return { kind: 'net-status' };
  }
  const fetchMatch = trimmed.match(/^(?:curl|wget|fetch|net-fetch|stitch-fetch)\s+(.+)$/i);
  if (!fetchMatch) return null;
  const tokens = fetchMatch[1].trim().split(/\s+/);
  let method = 'GET';
  let url = '';
  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];
    if ((tok === '-X' || tok === '--request') && tokens[i + 1]) {
      method = tokens[++i].toUpperCase();
    } else if (tok.startsWith('-')) {
      // Ignore common curl/wget display flags like -s, -L, -qO-
      continue;
    } else if (!url) {
      url = tok.replace(/^['"]|['"]$/g, '');
    }
  }
  if (!url) return null;
  if (!/^(https?:|stitch:)\/\//i.test(url)) {
    url = `https://${url}`;
  }
  return { kind: 'fetch', url, method };
}

export function splitUnquotedShellList(
  raw: string
): Array<{ cmd: string; op: '&&' | ';' | null }> {
  const parts: Array<{ cmd: string; op: '&&' | ';' | null }> = [];
  let cur = '';
  let quote: '"' | "'" | null = null;
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (quote) {
      cur += ch;
      if (ch === '\\' && quote === '"' && i + 1 < raw.length) {
        cur += raw[++i];
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      cur += ch;
      continue;
    }
    if (ch === '&' && raw[i + 1] === '&') {
      if (cur.trim()) parts.push({ cmd: cur.trim(), op: '&&' });
      cur = '';
      i += 1;
      continue;
    }
    if (ch === ';') {
      if (cur.trim()) parts.push({ cmd: cur.trim(), op: ';' });
      cur = '';
      continue;
    }
    cur += ch;
  }
  if (cur.trim()) parts.push({ cmd: cur.trim(), op: null });
  return parts;
}

export class MvmHost {
  private worker: Worker | null = null;
  private readyPromise: Promise<void> | null = null;
  private pending = new Map<
    number,
    { resolve: (data: Record<string, unknown>) => void; reject: (err: Error) => void }
  >();
  private nextId = 1;
  private queue: Promise<unknown> = Promise.resolve();
  private state: MvmState = 'idle';
  private identity: MvmGuestIdentity | null = null;
  private cwd = '/workspace';
  private persistence: 'opfs' | 'indexeddb' | 'memory' = 'memory';
  private error: string | null = null;
  private syncedFingerprints = new Map<string, string>();

  private statusListeners = new Set<(status: MvmStatus) => void>();
  private workspaceChangeListeners = new Set<() => void>();

  public getStatus(): MvmStatus {
    return {
      state: this.state,
      identity: this.identity,
      cwd: this.cwd,
      persistence: this.persistence,
      error: this.error,
    };
  }

  public subscribeStatus(listener: (status: MvmStatus) => void): () => void {
    this.statusListeners.add(listener);
    listener(this.getStatus());
    return () => {
      this.statusListeners.delete(listener);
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

  private callWorker(action: string, payload: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    if (!this.worker) {
      return Promise.reject(new Error('RV64IMAC MVM worker is not running'));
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

    if (typeof Worker === 'undefined') {
      this.state = 'error';
      this.error = 'Web Workers are required for RV64IMAC MVM';
      this.emitStatus();
      throw new Error(this.error);
    }

    this.state = 'booting';
    this.error = null;
    this.emitStatus();

    this.readyPromise = (async () => {
      const worker = new Worker(withBase('vm/mvm-worker.mjs'), { type: 'module' });
      this.worker = worker;

      worker.addEventListener('message', ({ data }) => {
        if (!data || typeof data !== 'object') return;
        const msg = data as Record<string, unknown>;
        const id = Number(msg.id);
        const entry = this.pending.get(id);
        if (!entry) return;
        this.pending.delete(id);
        if (msg.ok) {
          entry.resolve(msg);
        } else {
          entry.reject(new Error(String(msg.error || 'MVM worker error')));
        }
      });

      worker.addEventListener('error', (err) => {
        const error = new Error(err?.message || 'RV64IMAC MVM worker failed');
        this.state = 'error';
        this.error = error.message;
        for (const [id, entry] of this.pending.entries()) {
          this.pending.delete(id);
          entry.reject(error);
        }
        this.emitStatus();
      });

      const snapshot = await readCowSnapshot();
      const res = await this.callWorker('init', { snapshot });
      const identity = (res.identity as MvmGuestIdentity | undefined) ?? {
        architecture: 'riscv64-rv64imac',
        guest_cid: 3,
        cwd: '/workspace',
      };
      this.identity = identity;
      this.cwd = typeof res.cwd === 'string' && res.cwd ? res.cwd : '/workspace';
      this.state = 'online';
      this.error = null;
      this.emitStatus();

      await this.syncWorkspaceToMvm();
    })().catch((err) => {
      this.readyPromise = null;
      this.state = 'error';
      this.error = err instanceof Error ? err.message : String(err);
      this.emitStatus();
      throw err;
    });

    return this.readyPromise;
  }

  public async syncWorkspaceToMvm(): Promise<void> {
    if (!this.worker || this.state !== 'online') return;
    await GLOBAL_BROWSER_FS.hydrateFromIndexedDb();
    const entries = GLOBAL_BROWSER_FS.listAllEntries(WORKSPACE_MOUNT);
    let count = 0;
    let lastSnap: Uint8Array | null = null;

    for (const entry of entries) {
      if (entry.kind !== 'file') continue;
      if (!entry.path.startsWith(`${WORKSPACE_MOUNT}/`)) continue;
      if (count >= MAX_SYNC_FILES) break;

      let bytes: Uint8Array;
      try {
        bytes = GLOBAL_BROWSER_FS.readBinaryFile(entry.path, '/');
      } catch {
        continue;
      }
      if (bytes.byteLength > MAX_SYNC_BYTES) continue;

      const fp = `${bytes.byteLength}:${entry.mtimeMs}`;
      if (this.syncedFingerprints.get(entry.path) === fp) {
        count += 1;
        continue;
      }

      try {
        const res = await this.callWorker('write_file', { path: entry.path, bytes });
        if (res.snapshot instanceof Uint8Array) lastSnap = res.snapshot;
        this.syncedFingerprints.set(entry.path, fp);
        count += 1;
      } catch {
        // Ignore read-only protected paths
      }
    }

    if (lastSnap) {
      this.persistence = await writeCowSnapshot(lastSnap);
      this.emitStatus();
    }
  }

  private async syncMvmWorkspaceBack(): Promise<boolean> {
    if (!this.worker || this.state !== 'online') return false;
    try {
      const listRes = await this.callWorker('list_files', { prefix: WORKSPACE_MOUNT });
      const paths = Array.isArray(listRes.files) ? (listRes.files as string[]) : [];
      let changed = false;
      for (const p of paths.slice(0, MAX_SYNC_FILES)) {
        if (!p.startsWith(`${WORKSPACE_MOUNT}/`)) continue;
        const readRes = await this.callWorker('read_file', { path: p });
        const bytes = readRes.bytes instanceof Uint8Array ? readRes.bytes : null;
        if (!bytes) continue;
        const existing = GLOBAL_BROWSER_FS.stat(p, '/');
        const nextText = dec.decode(bytes);
        if (!existing || existing.size !== bytes.byteLength) {
          GLOBAL_BROWSER_FS.writeTextFile(p, nextText, '/');
          this.syncedFingerprints.set(p, `${bytes.byteLength}:${Date.now()}`);
          changed = true;
        } else {
          try {
            const cur = GLOBAL_BROWSER_FS.readBinaryFile(p, '/');
            if (cur.byteLength !== bytes.byteLength || dec.decode(cur) !== nextText) {
              GLOBAL_BROWSER_FS.writeTextFile(p, nextText, '/');
              this.syncedFingerprints.set(p, `${bytes.byteLength}:${Date.now()}`);
              changed = true;
            }
          } catch {
            // ignore
          }
        }
      }
      if (changed) {
        for (const l of this.workspaceChangeListeners) l();
      }
      return changed;
    } catch {
      return false;
    }
  }

  public async execCommand(
    command: string,
    options?: { cwd?: string; networkConfig?: VmNetworkConfig }
  ): Promise<MvmExecResult> {
    const cmd = String(command || '').trim();
    if (!cmd) {
      return {
        ok: true,
        exitCode: 0,
        stdout: '',
        stderr: '',
        cwd: this.cwd,
        runtime: 'rv64imac-mvm',
        updatedFiles: false,
      };
    }

    const run = this.queue.then(async (): Promise<MvmExecResult> => {
      await this.ensureReady();
      const netCfg = options?.networkConfig ?? loadVmNetworkConfig();

      const runNetworkHelper = async (
        netCmd: NonNullable<ReturnType<typeof parseMvmNetworkCommand>>
      ): Promise<MvmExecResult> => {
        if (netCmd.kind === 'net-status') {
          const modeDesc = describeNetworkMode(netCfg.mode);
          const stitch = GLOBAL_STITCH_BRIDGE.getStatus();
          const lines = [
            `RV64IMAC MVM Network Bridge (100% Client-Side · Zero GCP Backend)`,
            `  mode:           ${modeDesc.label}`,
            `  vsock_cid:      guest_cid=${this.identity?.guest_cid ?? 3} -> host_cid=2 (browser)`,
            `  stitch_p2p:     ${stitch.connected ? `connected (${stitch.channelKey}, peer=${stitch.peerId}, peers=${stitch.peers.length})` : 'disconnected'}`,
            `  byo_relay:      ${netCfg.customRelayUrl || '(none — direct browser fetch)'}`,
            `  commands:       curl <https-url> | fetch <url> | stitch-fetch stitch://local/<file>`,
          ];
          return {
            ok: true,
            exitCode: 0,
            stdout: `${lines.join('\n')}\n`,
            stderr: '',
            cwd: this.cwd,
            runtime: 'rv64imac-mvm',
            updatedFiles: false,
          };
        }

        const res = await executeClientSideVmFetch(netCmd.url || '', netCfg, { method: netCmd.method });
        if (!res.ok) {
          return {
            ok: false,
            exitCode: 1,
            stdout: res.body,
            stderr: `[${res.transport}] HTTP ${res.status}: ${res.error || 'Request failed'}\n`,
            cwd: this.cwd,
            runtime: 'rv64imac-mvm',
            updatedFiles: false,
          };
        }
        return {
          ok: true,
          exitCode: 0,
          stdout: res.body.endsWith('\n') ? res.body : `${res.body}\n`,
          stderr: '',
          cwd: this.cwd,
          runtime: 'rv64imac-mvm',
          updatedFiles: false,
        };
      };

      const runRawMvm = async (segmentCmd: string, targetCwd: string): Promise<MvmExecResult> => {
        const resp = await this.callWorker('exec', { cmd: segmentCmd, cwd: targetCwd });
        if (resp.snapshot instanceof Uint8Array) {
          this.persistence = await writeCowSnapshot(resp.snapshot);
        }
        if (resp.identity && typeof resp.identity === 'object') {
          this.identity = resp.identity as MvmGuestIdentity;
        }
        const result = (resp.result || {}) as {
          exit_code?: number;
          stdout?: string;
          stderr?: string;
          cwd?: string;
        };
        const exitCode = typeof result.exit_code === 'number' ? result.exit_code : 0;
        const nextCwd = typeof result.cwd === 'string' && result.cwd ? result.cwd : this.cwd;
        this.cwd = nextCwd;
        this.emitStatus();
        return {
          ok: exitCode === 0,
          exitCode,
          stdout: String(result.stdout ?? ''),
          stderr: String(result.stderr ?? ''),
          cwd: nextCwd,
          runtime: 'rv64imac-mvm',
          updatedFiles: false,
        };
      };

      // Check standalone or chained (&& / ;) client-side network helper commands
      const directNet = parseMvmNetworkCommand(cmd);
      if (directNet) {
        return runNetworkHelper(directNet);
      }

      const chainedParts = splitUnquotedShellList(cmd);
      const hasAnyNetSegment =
        chainedParts.length > 1 && chainedParts.some((seg) => parseMvmNetworkCommand(seg.cmd) !== null);

      await this.syncWorkspaceToMvm();
      const targetCwd = options?.cwd?.trim() || this.cwd || '/workspace';

      if (hasAnyNetSegment) {
        let out = '';
        let err = '';
        let lastCode = 0;
        let ranRaw = false;
        for (let i = 0; i < chainedParts.length; i += 1) {
          const part = chainedParts[i];
          if (i > 0 && chainedParts[i - 1].op === '&&' && lastCode !== 0) break;
          const segNet = parseMvmNetworkCommand(part.cmd);
          const segRes = segNet ? await runNetworkHelper(segNet) : await runRawMvm(part.cmd, this.cwd || targetCwd);
          if (!segNet) ranRaw = true;
          out += segRes.stdout;
          err += segRes.stderr;
          lastCode = segRes.exitCode;
        }
        const updatedFiles = ranRaw ? await this.syncMvmWorkspaceBack() : false;
        return {
          ok: lastCode === 0,
          exitCode: lastCode,
          stdout: out,
          stderr: err,
          cwd: this.cwd,
          runtime: 'rv64imac-mvm',
          updatedFiles,
        };
      }

      const rawRes = await runRawMvm(cmd, targetCwd);
      const updatedFiles = await this.syncMvmWorkspaceBack();
      return { ...rawRes, updatedFiles };
    });

    this.queue = run.catch(() => {});
    return run;
  }

  public async reset(): Promise<void> {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.readyPromise = null;
    this.pending.clear();
    this.syncedFingerprints.clear();
    this.cwd = '/workspace';
    this.identity = null;
    this.state = 'idle';
    this.error = null;
    await clearCowSnapshot();
    this.emitStatus();
    await this.ensureReady();
  }

  public destroy(): void {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.readyPromise = null;
    this.pending.clear();
    this.state = 'idle';
    this.emitStatus();
  }
}

export const GLOBAL_MVM_HOST = new MvmHost();

// Keep `enc` referenced for future binary workspace helpers
void enc;
