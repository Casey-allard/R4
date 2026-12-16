// Client-side host manager for the single unified real x86 Linux 6.18.7 VM (v86 WASM + Buildroot),
// fast gzipped RAM snapshot restore (~1-2s boot), bidirectional /workspace host9p <-> IndexedDB sync,
// transparent 9p Host-RPC Bridge (Python 3.12 + pip via Pyodide WASM; cc/gcc, make, git, jq, curl via RV64 MVM),
// ttyS0 <-> xterm.js serial bridge, and zero-backend browser networking.

import { GLOBAL_BROWSER_FS, WORKSPACE_MOUNT } from './browserIndexedDbFs';
import {
  MVM_BRIDGED_TOOLS,
  NODE_BRIDGED_TOOLS,
  PYTHON_BRIDGED_TOOLS,
  RPC_DONE_PREFIX,
  RPC_ERR_PREFIX,
  RPC_GO_PREFIX,
  RPC_IN_PREFIX,
  RPC_OUT_PREFIX,
  RPC_RC_PREFIX,
  RPC_REPL_EXIT_CODE,
  RPC_REPL_MORE_CODE,
  RPC_REQ_PREFIX,
  buildGuestRpcBootstrapScript,
  buildShellCommandFromArgv,
  decodeNullSeparatedArgs,
  extractRpcGoId,
  resolveAptNoopMessage,
  resolvePythonRpcSpec,
  sanitizeLinuxCommand,
  shellQuoteArg,
} from './linuxRpcBridge';
import { GLOBAL_MVM_HOST } from './mvmHost';
import { GLOBAL_PYODIDE_HOST } from './pyodideHost';
import { GLOBAL_WASM_SHELL } from './wasmBrowserShell';
import { withBase } from './runtimeEnv';
import {
  GLOBAL_STITCH_BRIDGE,
  buildV86NetDeviceConfig,
  loadVmNetworkConfig,
  type VmNetworkConfig,
} from './vmNetworking';

export type LinuxVmState = 'idle' | 'booting' | 'online' | 'error';

export interface LinuxVmStatus {
  readonly state: LinuxVmState;
  readonly kernel: string;
  readonly networkMode: VmNetworkConfig['mode'];
  readonly error: string | null;
  readonly workspaceSyncedFiles: number;
  readonly bootMode: 'snapshot' | 'cold' | null;
  readonly bootTimeMs: number | null;
}

export interface LinuxVmExecResult {
  readonly ok: boolean;
  readonly exitCode: number;
  readonly stdout: string;
  readonly stderr: string;
  readonly cwd: string;
  readonly runtime: 'linux-6.18.7-v86';
  readonly updatedFiles: boolean;
}

interface V86Fs9pLike {
  Search(parentId: number, name: string): number;
  SearchPath(path: string): { id: number; parentid: number };
  CreateDirectory(name: string, parentId: number): number;
  CreateBinaryFile(name: string, parentId: number, buffer: Uint8Array): Promise<void> | void;
  IsDirectory(id: number): boolean;
  RecursiveDelete(path: string): void;
  Unlink(parentId: number, name: string): void;
  read_file(path: string): Promise<Uint8Array> | Uint8Array;
  read_dir(path: string): string[] | null;
  GetInode(id: number): { size: number; mode?: number } | null;
}

interface V86InstanceLike {
  fs9p: V86Fs9pLike;
  bus?: {
    register?: (event: string, cb: (...args: unknown[]) => void) => void;
    send?: (event: string, data: unknown) => void;
  };
  add_listener(event: string, cb: (arg: unknown) => void): void;
  run(): void;
  destroy?(): Promise<void> | void;
  serial0_send(text: string): void;
  keyboard_send_text?(text: string, delayMs?: number): Promise<void> | void;
}

type V86Constructor = new (options: Record<string, unknown>) => V86InstanceLike;

const enc = new TextEncoder();
const dec = new TextDecoder();

export const INTERNAL_9P_SENTINEL_RE = /^\.uor_(boot|cmd|out|err|rc|pwd|rpc|stdin)_/;
const SNAPSHOT_URL = withBase('vm/images/linux-6.18.7-snapshot.bin.gz');
const BINARY_EXT_RE =
  /\.(png|jpe?g|gif|webp|ico|woff2?|ttf|otf|wasm|bin|lut|d11|holo|zip|gz|xz|tar|pdf|rv64)$/i;
const MAX_SYNC_FILE_BYTES = 512 * 1024;
const MAX_SYNC_FILES = 256;

const PYTHON_TOOL_SET = new Set<string>(PYTHON_BRIDGED_TOOLS);
const MVM_TOOL_SET = new Set<string>(MVM_BRIDGED_TOOLS);
const NODE_TOOL_SET = new Set<string>(NODE_BRIDGED_TOOLS);

export function normalize9pRelPath(raw: string): string {
  return String(raw || '')
    .replaceAll('\\', '/')
    .replace(/^\/+/, '')
    .replace(/\/+/g, '/')
    .replace(/\/$/, '');
}

export function isInternal9pSentinel(nameOrPath: string): boolean {
  const base = normalize9pRelPath(nameOrPath).split('/').pop() || '';
  return INTERNAL_9P_SENTINEL_RE.test(base);
}

export function shellSingleQuote(value: string): string {
  return `'${String(value).replace(/'/g, `'\\''`)}'`;
}

function resolveWorkspacePath(cwd: string, target: string): string {
  const raw = String(target || '').trim();
  if (!raw) return WORKSPACE_MOUNT;
  const base = raw.startsWith('/') ? raw : `${cwd.replace(/\/+$/, '') || WORKSPACE_MOUNT}/${raw}`;
  const parts: string[] = [];
  for (const seg of base.split('/')) {
    if (!seg || seg === '.') continue;
    if (seg === '..') {
      parts.pop();
    } else {
      parts.push(seg);
    }
  }
  return `/${parts.join('/')}`;
}

function parseCompilerOutputArg(args: readonly string[], cwd: string): string | null {
  for (let i = 0; i < args.length; i += 1) {
    const tok = args[i];
    if (tok === '-o' && args[i + 1]) {
      return resolveWorkspacePath(cwd, args[i + 1]);
    }
    if (tok.startsWith('-o') && tok.length > 2) {
      return resolveWorkspacePath(cwd, tok.slice(2));
    }
  }
  // If compiling without -c / -E / -S and no -o, C compilers default to a.out
  if (!args.some((a) => a === '-c' || a === '-E' || a === '-S' || a === '--version' || a === '-v')) {
    return resolveWorkspacePath(cwd, 'a.out');
  }
  return null;
}

function isRv64ElfBinary(bytes: Uint8Array): boolean {
  return (
    bytes.byteLength > 20 &&
    bytes[0] === 0x7f &&
    bytes[1] === 0x45 &&
    bytes[2] === 0x4c &&
    bytes[3] === 0x46 &&
    bytes[18] === 0xf3
  );
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  if (typeof crypto !== 'undefined' && crypto.subtle) {
    const copy = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
    const digest = await crypto.subtle.digest('SHA-256', copy);
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
  }
  let h = 2166136261;
  for (let i = 0; i < bytes.length; i += 1) {
    h ^= bytes[i];
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

function toCrLf(text: string): string {
  return String(text || '').replace(/\r?\n/g, '\r\n');
}

let libV86Promise: Promise<V86Constructor> | null = null;
let cachedSnapshotBufferPromise: Promise<ArrayBuffer | null> | null = null;

function loadBundledLibV86(): Promise<V86Constructor> {
  const g = globalThis as unknown as { V86?: V86Constructor; V86Starter?: V86Constructor };
  if (g.V86 || g.V86Starter) {
    return Promise.resolve((g.V86 || g.V86Starter)!);
  }
  if (libV86Promise) return libV86Promise;
  libV86Promise = new Promise<V86Constructor>((resolve, reject) => {
    if (typeof document === 'undefined') {
      libV86Promise = null;
      reject(new Error('v86 requires a browser environment'));
      return;
    }
    const script = document.createElement('script');
    script.src = withBase('vm/v86/libv86.js');
    script.async = false;
    script.onload = () => {
      const Ctor = g.V86 || g.V86Starter;
      if (!Ctor) {
        libV86Promise = null;
        reject(new Error('Bundled /vm/v86/libv86.js loaded but V86 constructor is unavailable'));
        return;
      }
      resolve(Ctor);
    };
    script.onerror = () => {
      libV86Promise = null;
      reject(new Error('Failed to load bundled /vm/v86/libv86.js'));
    };
    document.head.appendChild(script);
  });
  return libV86Promise;
}

function loadBundledSnapshotBuffer(): Promise<ArrayBuffer | null> {
  if (typeof fetch === 'undefined') {
    return Promise.resolve(null);
  }
  if (cachedSnapshotBufferPromise) return cachedSnapshotBufferPromise;

  cachedSnapshotBufferPromise = (async () => {
    try {
      const res = await fetch(SNAPSHOT_URL, { cache: 'force-cache' });
      if (!res.ok) {
        cachedSnapshotBufferPromise = null;
        return null;
      }
      const rawBuf = await res.arrayBuffer();
      const head = new Uint8Array(rawBuf, 0, Math.min(2, rawBuf.byteLength));
      const isGzip = head.length === 2 && head[0] === 0x1f && head[1] === 0x8b;

      let buf: ArrayBuffer;
      if (isGzip) {
        if (typeof DecompressionStream === 'undefined') {
          cachedSnapshotBufferPromise = null;
          return null;
        }
        const decompressedStream = new Blob([rawBuf])
          .stream()
          .pipeThrough(new DecompressionStream('gzip'));
        buf = await new Response(decompressedStream).arrayBuffer();
      } else {
        // Server sent Content-Encoding: gzip and the browser already decompressed it natively
        buf = rawBuf;
      }

      if (buf.byteLength < 10 * 1024 * 1024) {
        cachedSnapshotBufferPromise = null;
        return null;
      }
      return buf;
    } catch {
      cachedSnapshotBufferPromise = null;
      return null;
    }
  })();

  return cachedSnapshotBufferPromise;
}

function createHiddenScreenContainer(): HTMLDivElement | null {
  if (typeof document === 'undefined') return null;
  const host = document.createElement('div');
  host.setAttribute('aria-hidden', 'true');
  host.style.cssText =
    'position:fixed;left:-10000px;top:-10000px;width:640px;height:400px;overflow:hidden;opacity:0;pointer-events:none;';
  const textScreen = document.createElement('div');
  textScreen.style.cssText = 'white-space:pre;font:14px monospace;line-height:14px;';
  const canvas = document.createElement('canvas');
  host.appendChild(textScreen);
  host.appendChild(canvas);
  (document.body || document.documentElement).appendChild(host);
  return host;
}

function readScreenText(container: HTMLElement | null): string {
  if (!container) return '';
  return Array.from(container.querySelectorAll('span,div'))
    .map((el) => el.textContent || '')
    .join('\n');
}

function ensureFs9pDir(fs9p: V86Fs9pLike, dirPath: string): number {
  const clean = normalize9pRelPath(dirPath);
  if (!clean) return 0;
  let parentId = 0;
  for (const seg of clean.split('/')) {
    if (!seg || seg === '.') continue;
    let nextId = fs9p.Search(parentId, seg);
    if (nextId === -1) {
      fs9p.CreateDirectory(seg, parentId);
      nextId = fs9p.Search(parentId, seg);
    }
    if (nextId === -1) {
      throw new Error(`Unable to create 9p directory segment: ${seg}`);
    }
    parentId = nextId;
  }
  return parentId;
}

function delete9pEntry(fs9p: V86Fs9pLike, relPath: string): boolean {
  const clean = normalize9pRelPath(relPath);
  if (!clean) return false;
  const info = fs9p.SearchPath(`/${clean}`);
  if (info.id === -1 || info.parentid === -1) return false;
  const fileName = clean.split('/').pop() || clean;
  if (fs9p.IsDirectory(info.id)) {
    fs9p.RecursiveDelete(`/${clean}`);
  }
  fs9p.Unlink(info.parentid, fileName);
  return true;
}

async function write9pFile(fs9p: V86Fs9pLike, relPath: string, bytes: Uint8Array): Promise<void> {
  const clean = normalize9pRelPath(relPath);
  if (!clean) return;
  const parts = clean.split('/');
  const fileName = parts.pop()!;
  const parentId = ensureFs9pDir(fs9p, parts.join('/'));
  const existingId = fs9p.Search(parentId, fileName);
  if (existingId !== -1) {
    delete9pEntry(fs9p, clean);
  }
  await fs9p.CreateBinaryFile(fileName, parentId, bytes);

  // Grant +x on shebang scripts (e.g. compiled RV64 ELF wrappers or user shell scripts)
  if (bytes.byteLength >= 2 && bytes[0] === 0x23 && bytes[1] === 0x21) {
    const newId = fs9p.Search(parentId, fileName);
    const inode = newId !== -1 ? fs9p.GetInode(newId) : null;
    if (inode && typeof inode.mode === 'number') {
      inode.mode = (inode.mode & ~0o777) | 0o755;
    }
  }
}

async function read9pFileBytes(fs9p: V86Fs9pLike, relPath: string): Promise<Uint8Array | null> {
  const clean = normalize9pRelPath(relPath);
  if (!clean) return null;
  const info = fs9p.SearchPath(`/${clean}`);
  if (info.id === -1 || fs9p.IsDirectory(info.id)) return null;
  try {
    const data = await fs9p.read_file(`/${clean}`);
    return data instanceof Uint8Array ? data : new Uint8Array(data);
  } catch {
    return null;
  }
}

async function walk9pFiles(
  fs9p: V86Fs9pLike,
  prefix = '',
  out = new Map<string, Uint8Array>(),
  depth = 0
): Promise<Map<string, Uint8Array>> {
  if (!fs9p || depth > 12 || out.size >= MAX_SYNC_FILES) return out;
  const dirQuery = prefix ? `/${prefix}` : '/';
  let names: string[] = [];
  try {
    names = fs9p.read_dir(dirQuery) || [];
  } catch {
    return out;
  }
  for (const name of names) {
    if (!name || name === '.' || name === '..' || isInternal9pSentinel(name)) continue;
    const rel = prefix ? `${prefix}/${name}` : name;
    const info = fs9p.SearchPath(`/${rel}`);
    if (info.id === -1) continue;
    if (fs9p.IsDirectory(info.id)) {
      await walk9pFiles(fs9p, rel, out, depth + 1);
      continue;
    }
    const inode = fs9p.GetInode(info.id);
    if (!inode || inode.size > MAX_SYNC_FILE_BYTES) continue;
    const bytes = await read9pFileBytes(fs9p, rel);
    if (bytes) {
      out.set(rel, bytes);
      if (out.size >= MAX_SYNC_FILES) break;
    }
  }
  return out;
}

export class LinuxV86Host {
  private vm: V86InstanceLike | null = null;
  private bootPromise: Promise<V86InstanceLike> | null = null;
  private screenContainer: HTMLDivElement | null = null;
  private state: LinuxVmState = 'idle';
  private error: string | null = null;
  private bootMode: 'snapshot' | 'cold' | null = null;
  private bootTimeMs: number | null = null;
  private networkConfig: VmNetworkConfig = loadVmNetworkConfig();
  private bootLogTail = '';
  private scrollback = '';
  private serialPartial: number[] = [];
  private suppressSerialOutput = false;
  private lastSyncedHashes = new Map<string, string>();
  private syncTail: Promise<unknown> = Promise.resolve();
  private commandTail: Promise<unknown> = Promise.resolve();
  private writeSyncTimer: ReturnType<typeof setTimeout> | null = null;
  private rpcScanTimer: ReturnType<typeof setInterval> | null = null;
  private suppressVmWriteSyncUntil = 0;
  private inFlightRpcIds = new Set<string>();
  private preloaded = false;

  private outputListeners = new Set<(chunk: string) => void>();
  private statusListeners = new Set<(status: LinuxVmStatus) => void>();
  private workspaceChangeListeners = new Set<() => void>();

  public getStatus(): LinuxVmStatus {
    return {
      state: this.state,
      kernel: 'Linux 6.18.7 (x86 Buildroot · v86 WASM)',
      networkMode: this.networkConfig.mode,
      error: this.error,
      workspaceSyncedFiles: this.lastSyncedHashes.size,
      bootMode: this.bootMode,
      bootTimeMs: this.bootTimeMs,
    };
  }

  public getScrollback(): string {
    return this.scrollback;
  }

  public getNetworkConfig(): VmNetworkConfig {
    return this.networkConfig;
  }

  /**
   * Quietly pre-fetches & gunzips the Linux 6.18.7 snapshot + libv86.js into memory
   * so clicking Terminal restores Linux in ~1 second.
   */
  public preloadSnapshot(): void {
    if (this.preloaded || typeof window === 'undefined' || typeof document === 'undefined') return;
    this.preloaded = true;
    void loadBundledLibV86().catch(() => {});
    void loadBundledSnapshotBuffer().catch(() => {});
  }

  public subscribeOutput(listener: (chunk: string) => void): () => void {
    this.outputListeners.add(listener);
    return () => {
      this.outputListeners.delete(listener);
    };
  }

  public subscribeStatus(listener: (status: LinuxVmStatus) => void): () => void {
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

  private emitChunk(text: string): void {
    if (!text) return;
    this.scrollback = (this.scrollback + text).slice(-65536);
    for (const l of this.outputListeners) l(text);
  }

  private emitWorkspaceChanged(): void {
    for (const l of this.workspaceChangeListeners) l();
  }

  private scheduleVmToWorkspaceSync(): void {
    if (this.state !== 'online') return;
    if (Date.now() < this.suppressVmWriteSyncUntil) return;
    if (this.writeSyncTimer) clearTimeout(this.writeSyncTimer);
    this.writeSyncTimer = setTimeout(() => {
      void this.syncVmToWorkspace().catch(() => {});
    }, 350);
  }

  public async syncWorkspaceToVm(allowWhileBooting = false): Promise<{ written: number; deleted: number }> {
    const work = this.syncTail.then(async () => {
      if (!this.vm || (!allowWhileBooting && this.state !== 'online')) {
        return { written: 0, deleted: 0 };
      }
      await GLOBAL_BROWSER_FS.hydrateFromIndexedDb();
      const entries = GLOBAL_BROWSER_FS.listAllEntries(WORKSPACE_MOUNT);
      const nextHashes = new Map<string, string>();
      let written = 0;
      let deleted = 0;

      this.suppressVmWriteSyncUntil = Date.now() + 800;

      for (const entry of entries) {
        if (entry.kind !== 'file') continue;
        if (!entry.path.startsWith(`${WORKSPACE_MOUNT}/`)) continue;
        const rel = normalize9pRelPath(entry.path.slice(WORKSPACE_MOUNT.length + 1));
        if (!rel || isInternal9pSentinel(rel)) continue;
        if (nextHashes.size >= MAX_SYNC_FILES) break;

        let bytes: Uint8Array;
        try {
          bytes = GLOBAL_BROWSER_FS.readBinaryFile(entry.path, '/');
        } catch {
          continue;
        }
        if (bytes.byteLength > MAX_SYNC_FILE_BYTES) continue;
        const hash = await sha256Hex(bytes);
        nextHashes.set(rel, hash);

        const prevHash = this.lastSyncedHashes.get(rel);
        const existingBytes = await read9pFileBytes(this.vm.fs9p, rel);
        if (prevHash !== hash || !existingBytes) {
          await write9pFile(this.vm.fs9p, rel, bytes);
          written += 1;
        }
      }

      for (const oldRel of this.lastSyncedHashes.keys()) {
        if (!nextHashes.has(oldRel)) {
          if (delete9pEntry(this.vm.fs9p, oldRel)) deleted += 1;
        }
      }

      this.lastSyncedHashes = nextHashes;
      this.emitStatus();
      return { written, deleted };
    });
    this.syncTail = work.catch(() => ({ written: 0, deleted: 0 }));
    return work;
  }

  public async syncVmToWorkspace(): Promise<{ writes: number; deletes: number }> {
    const work = this.syncTail.then(async () => {
      if (!this.vm || this.state !== 'online') return { writes: 0, deletes: 0 };
      const vmFiles = await walk9pFiles(this.vm.fs9p);
      const nextHashes = new Map<string, string>();
      let writes = 0;
      let deletes = 0;

      for (const [rel, bytes] of vmFiles.entries()) {
        if (isInternal9pSentinel(rel)) continue;
        const hash = await sha256Hex(bytes);
        nextHashes.set(rel, hash);
        const prevHash = this.lastSyncedHashes.get(rel);
        if (prevHash !== hash) {
          const absPath = `${WORKSPACE_MOUNT}/${rel}`;
          if (BINARY_EXT_RE.test(rel)) {
            GLOBAL_BROWSER_FS.writeBinaryFile(absPath, bytes, '/');
          } else {
            GLOBAL_BROWSER_FS.writeTextFile(absPath, dec.decode(bytes), '/');
          }
          writes += 1;
        }
      }

      for (const oldRel of this.lastSyncedHashes.keys()) {
        if (!nextHashes.has(oldRel)) {
          const absPath = `${WORKSPACE_MOUNT}/${oldRel}`;
          if (GLOBAL_BROWSER_FS.stat(absPath, '/')?.kind === 'file') {
            try {
              GLOBAL_BROWSER_FS.remove(absPath, { force: true, cwd: '/' });
              deletes += 1;
            } catch {
              // ignore
            }
          }
        }
      }

      this.lastSyncedHashes = nextHashes;
      if (writes + deletes > 0) {
        this.emitWorkspaceChanged();
      }
      this.emitStatus();
      return { writes, deletes };
    });
    this.syncTail = work.catch(() => ({ writes: 0, deletes: 0 }));
    return work;
  }

  // ---------------------------------------------------------------------------
  // 9p Host-RPC Bridge: runs Python 3.12 (Pyodide) & MVM tools natively inside
  // the real Linux 6.18.7 guest whenever `/usr/bin/_uor_rpc` writes `.uor_rpc_go_<id>`.
  // ---------------------------------------------------------------------------

  private scanPendingRpcs(): void {
    if (!this.vm || this.state !== 'online') return;
    let names: string[] = [];
    try {
      names = this.vm.fs9p.read_dir('/') || [];
    } catch {
      return;
    }
    for (const name of names) {
      const id = extractRpcGoId(name);
      if (id && !this.inFlightRpcIds.has(id)) {
        this.inFlightRpcIds.add(id);
        void this.handleGuestRpc(id).finally(() => {
          this.inFlightRpcIds.delete(id);
        });
      }
    }
  }

  private async handleGuestRpc(id: string): Promise<void> {
    const vm = this.vm;
    if (!vm) return;

    const goFile = `${RPC_GO_PREFIX}${id}`;
    const reqFile = `${RPC_REQ_PREFIX}${id}`;
    const inFile = `${RPC_IN_PREFIX}${id}`;
    const outFile = `${RPC_OUT_PREFIX}${id}`;
    const errFile = `${RPC_ERR_PREFIX}${id}`;
    const rcFile = `${RPC_RC_PREFIX}${id}`;
    const doneFile = `${RPC_DONE_PREFIX}${id}`;

    let stdout = '';
    let stderr = '';
    let exitCode = 0;

    try {
      delete9pEntry(vm.fs9p, goFile);
      const reqBytes = await read9pFileBytes(vm.fs9p, reqFile);
      const inBytes = await read9pFileBytes(vm.fs9p, inFile);
      const req = reqBytes ? decodeNullSeparatedArgs(reqBytes) : null;
      const stdinText = inBytes ? dec.decode(inBytes) : '';

      if (!req) {
        stderr = 'uor-rpc: malformed request\n';
        exitCode = 1;
      } else if (req.tool === '_py_repl_init') {
        const unsubProgress = GLOBAL_PYODIDE_HOST.subscribeProgress((msg) => {
          this.emitChunk(`\x1b[38;5;244m[pyodide] ${msg}\x1b[0m\r\n`);
        });
        try {
          await GLOBAL_PYODIDE_HOST.ensureReady();
          await GLOBAL_PYODIDE_HOST.resetRepl();
          const st = GLOBAL_PYODIDE_HOST.getStatus();
          stdout = `Python ${st.version || '3.12'} (Pyodide WebAssembly · /workspace synced)\nType exit() or press Ctrl-D to return to Linux.\n`;
          exitCode = 0;
        } finally {
          unsubProgress();
        }
      } else if (req.tool === '_py_repl_line') {
        await this.syncVmToWorkspace();
        const res = await GLOBAL_PYODIDE_HOST.execReplLine(req.args[0] ?? '', req.cwd);
        stdout = res.stdout;
        stderr = res.stderr;
        exitCode = res.exited ? RPC_REPL_EXIT_CODE : res.needsMore ? RPC_REPL_MORE_CODE : 0;
        if (res.updatedFiles) {
          await this.syncWorkspaceToVm();
          this.emitWorkspaceChanged();
        }
      } else if (req.tool === '_py_repl_reset') {
        await GLOBAL_PYODIDE_HOST.resetRepl();
        exitCode = 0;
      } else if (PYTHON_TOOL_SET.has(req.tool.toLowerCase())) {
        const aptNoop = resolveAptNoopMessage(req.tool, req.args);
        if (aptNoop !== null) {
          stdout = aptNoop;
          exitCode = 0;
        } else {
          await this.syncVmToWorkspace();
          const spec = resolvePythonRpcSpec(req.tool, req.args, stdinText);
          if (!spec) {
            stderr = `${req.tool}: unsupported invocation. Try python3, pip install <pkg>, or apt install python3.\n`;
            exitCode = 1;
          } else if (spec.kind === 'python-repl') {
            stderr =
              'Interactive Python REPL requires an interactive TTY. Run bare `python3` in the terminal or pass `-c "..."` / a script path.\n';
            exitCode = 1;
          } else {
            const unsubProgress = GLOBAL_PYODIDE_HOST.subscribeProgress((msg) => {
              if (GLOBAL_PYODIDE_HOST.getStatus().state === 'loading') {
                this.emitChunk(`\x1b[38;5;244m[pyodide] ${msg}\x1b[0m\r\n`);
              }
            });
            try {
              const res = await GLOBAL_PYODIDE_HOST.execParsed(spec, {
                cwd: req.cwd,
                networkConfig: this.networkConfig,
              });
              stdout = res.stdout;
              stderr = res.stderr;
              exitCode = res.exitCode;
              if (res.updatedFiles) {
                await this.syncWorkspaceToVm();
                this.emitWorkspaceChanged();
              }
            } finally {
              unsubProgress();
            }
          }
        }
      } else if (NODE_TOOL_SET.has(req.tool.toLowerCase())) {
        await this.syncVmToWorkspace();
        const nodeCmd = buildShellCommandFromArgv(req.tool.toLowerCase(), req.args);
        const res = await GLOBAL_WASM_SHELL.exec(nodeCmd, { cwd: req.cwd });
        stdout = res.stdout;
        stderr = res.stderr;
        exitCode = res.exitCode;
        await this.syncWorkspaceToVm();
        this.emitWorkspaceChanged();
      } else if (MVM_TOOL_SET.has(req.tool.toLowerCase())) {
        await this.syncVmToWorkspace();
        const lowerTool = req.tool.toLowerCase();
        const baseCmd =
          lowerTool === 'mvm-run'
            ? req.args.map(shellQuoteArg).join(' ')
            : buildShellCommandFromArgv(lowerTool, req.args);

        let fullCmd = baseCmd;
        const stdinTmpAbs = `${WORKSPACE_MOUNT}/.uor_stdin_${id}`;
        let wroteStdinTmp = false;
        if (stdinText.length > 0 && baseCmd) {
          GLOBAL_BROWSER_FS.writeTextFile(stdinTmpAbs, stdinText, '/');
          wroteStdinTmp = true;
          fullCmd = `cat ${shellQuoteArg(stdinTmpAbs)} | ${baseCmd}`;
        }

        try {
          const res = await GLOBAL_MVM_HOST.execCommand(fullCmd, {
            cwd: req.cwd,
            networkConfig: this.networkConfig,
          });
          stdout = res.stdout;
          stderr = res.stderr;
          exitCode = res.exitCode;

          // If C99 cc/gcc/clang compiled an RV64 ELF64 binary, wrap it transparently so
          // `./myprog` inside x86 Linux 6.18.7 automatically runs it in the RV64IMAC MVM!
          if (exitCode === 0 && (lowerTool === 'cc' || lowerTool === 'gcc' || lowerTool === 'clang')) {
            const outAbs = parseCompilerOutputArg(req.args, req.cwd);
            if (outAbs && outAbs.startsWith(`${WORKSPACE_MOUNT}/`)) {
              try {
                const compiledBytes = GLOBAL_BROWSER_FS.readBinaryFile(outAbs, '/');
                if (isRv64ElfBinary(compiledBytes)) {
                  const rv64Path = `${outAbs}.rv64`;
                  GLOBAL_BROWSER_FS.writeBinaryFile(rv64Path, compiledBytes, '/');
                  const wrapperScript = `#!/bin/sh\nexec /usr/bin/_uor_rpc mvm-run ${shellQuoteArg(rv64Path)} "$@"\n`;
                  GLOBAL_BROWSER_FS.writeTextFile(outAbs, wrapperScript, '/');
                }
              } catch {
                // Output file wasn't a workspace binary; ignore
              }
            }
          }

          if (wroteStdinTmp) {
            try {
              GLOBAL_BROWSER_FS.remove(stdinTmpAbs, { force: true, cwd: '/' });
            } catch {
              // ignore
            }
          }

          if (res.updatedFiles || lowerTool === 'cc' || lowerTool === 'gcc' || lowerTool === 'clang') {
            await this.syncWorkspaceToVm();
            this.emitWorkspaceChanged();
          }
        } catch (err) {
          if (wroteStdinTmp) {
            try {
              GLOBAL_BROWSER_FS.remove(stdinTmpAbs, { force: true, cwd: '/' });
            } catch {
              // ignore
            }
          }
          throw err;
        }
      } else {
        stderr = `uor-rpc: unknown bridged tool: ${req.tool}\n`;
        exitCode = 127;
      }
    } catch (err) {
      stderr = `${err instanceof Error ? err.message : String(err)}\n`;
      exitCode = 1;
    }

    if (this.vm === vm) {
      this.suppressVmWriteSyncUntil = Date.now() + 800;
      try {
        await write9pFile(vm.fs9p, outFile, enc.encode(stdout));
        await write9pFile(vm.fs9p, errFile, enc.encode(stderr));
        await write9pFile(vm.fs9p, rcFile, enc.encode(String(exitCode)));
        await write9pFile(vm.fs9p, doneFile, enc.encode('1'));
      } catch {
        // VM may have been destroyed mid-RPC
      }
    }
  }

  private async bootVmInstance(useSnapshot: boolean): Promise<{
    instance: V86InstanceLike;
    bootMode: 'snapshot' | 'cold';
  }> {
    const [V86Ctor, snapshotBuf] = await Promise.all([
      loadBundledLibV86(),
      useSnapshot ? loadBundledSnapshotBuffer() : Promise.resolve(null),
    ]);

    if (!this.screenContainer) {
      this.screenContainer = createHiddenScreenContainer();
    }

    const netDevice = buildV86NetDeviceConfig(this.networkConfig);
    if (this.networkConfig.mode === 'stitch-p2p') {
      GLOBAL_STITCH_BRIDGE.connect(this.networkConfig.stitchChannel);
    }

    const canRestoreSnapshot = Boolean(useSnapshot && snapshotBuf && netDevice);
    const bootMode: 'snapshot' | 'cold' = canRestoreSnapshot ? 'snapshot' : 'cold';

    const options: Record<string, unknown> = {
      wasm_path: withBase('vm/v86/v86.wasm'),
      memory_size: 64 * 1024 * 1024,
      vga_memory_size: 2 * 1024 * 1024,
      screen_container: this.screenContainer || undefined,
      bios: { url: withBase('vm/v86/seabios.bin') },
      vga_bios: { url: withBase('vm/v86/vgabios.bin') },
      filesystem: {},
      autostart: false,
    };

    if (canRestoreSnapshot && snapshotBuf) {
      options.initial_state = { buffer: snapshotBuf.slice(0) };
    } else {
      options.bzimage = { url: withBase('vm/images/buildroot-bzimage.bin') };
      options.cmdline = 'console=tty0 console=ttyS0,115200 rdinit=/init nomodeset';
    }
    if (netDevice) {
      options.net_device = netDevice;
    }

    this.suppressSerialOutput = canRestoreSnapshot;
    const instance = new V86Ctor(options);
    this.vm = instance;

    const utf8Decoder = new TextDecoder('utf-8', { fatal: false });
    instance.add_listener('serial0-output-byte', (rawByte) => {
      const byte = Number(rawByte) & 0xff;
      this.serialPartial.push(byte);
      if (byte < 0x80 || this.serialPartial.length >= 4) {
        const text = utf8Decoder.decode(new Uint8Array(this.serialPartial), { stream: true });
        this.serialPartial = [];
        if (text) {
          this.bootLogTail = (this.bootLogTail + text).slice(-8192);
          if (!this.suppressSerialOutput) {
            this.emitChunk(text);
          }
        }
      }
    });

    instance.bus?.register?.('9p-write-end', () => {
      this.scanPendingRpcs();
      this.scheduleVmToWorkspaceSync();
    });

    if (this.networkConfig.mode === 'stitch-p2p') {
      instance.add_listener('net0-send', (frameBytes) => {
        if (frameBytes instanceof Uint8Array) {
          GLOBAL_STITCH_BRIDGE.broadcastEthFrame(frameBytes);
        }
      });
      GLOBAL_STITCH_BRIDGE.setEthFrameHandler((frame) => {
        if (this.vm && this.state === 'online') {
          this.vm.bus?.send?.('net0-receive', frame);
        }
      });
    }

    const nonce =
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID().replaceAll('-', '')
        : `${Date.now()}${Math.random().toString(36).slice(2)}`;
    const inName = `.uor_boot_in_${nonce}`;
    const outName = `.uor_boot_ok_${nonce}`;
    const rpcInitName = `.uor_boot_rpc_${nonce}.sh`;

    const netUpCmd =
      this.networkConfig.mode !== 'offline'
        ? `{ ip link set eth0 up 2>/dev/null || ifconfig eth0 up 2>/dev/null || true; }; ` +
          `{ ip addr replace 192.168.86.100/24 dev eth0 2>/dev/null || ifconfig eth0 192.168.86.100 netmask 255.255.255.0 up 2>/dev/null || true; }; ` +
          `{ ip route replace default via 192.168.86.1 dev eth0 2>/dev/null || route add default gw 192.168.86.1 eth0 2>/dev/null || true; }; ` +
          `printf 'nameserver 192.168.86.1\\n' > /etc/resolv.conf 2>/dev/null || true; `
        : '';

    const rpcInstallClause = `{ [ -f /usr/bin/.uor_rpc_v4 ] || /bin/sh /mnt/${rpcInitName}; } && `;

    const setupCmd = canRestoreSnapshot
      ? `mount -t 9p -o trans=virtio host9p /mnt 2>/dev/null; { [ -d /workspace ] && [ ! -L /workspace ] || { rm -f /workspace && mkdir -p /workspace; }; } && { grep -q ' /workspace ' /proc/mounts || mount --bind /mnt /workspace 2>/dev/null || { rmdir /workspace 2>/dev/null; ln -sfn /mnt /workspace; }; } && ${rpcInstallClause}cd /workspace && cp /mnt/${inName} /mnt/${outName}\n`
      : `mkdir -p /mnt; ` +
        `{ grep -q ' /mnt 9p ' /proc/mounts || mount -t 9p -o trans=virtio host9p /mnt; } && ` +
        `{ [ -L /workspace ] || grep -q ' /workspace ' /proc/mounts || { mkdir -p /workspace && mount --bind /mnt /workspace 2>/dev/null; } || { rmdir /workspace 2>/dev/null; ln -sfn /mnt /workspace; }; } && ` +
        rpcInstallClause +
        netUpCmd +
        `export PS1='\\w # '; cd /workspace && cp /mnt/${inName} /mnt/${outName}\n`;

    await new Promise<void>((resolve, reject) => {
      let settled = false;
      let pollTimer: ReturnType<typeof setInterval> | null = null;
      let downloadTimer: ReturnType<typeof setTimeout> | null = null;
      let bootTimer: ReturnType<typeof setTimeout> | null = null;
      let started = false;
      let inFileWritten = false;
      let lastProbeSentAt = 0;
      let probeAttempts = 0;
      let tty0RedirectSent = false;
      let vgaReadySince = 0;

      const cleanup = () => {
        if (pollTimer) clearInterval(pollTimer);
        if (downloadTimer) clearTimeout(downloadTimer);
        if (bootTimer) clearTimeout(bootTimer);
      };

      const fail = (message: string) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new Error(message));
      };

      instance.add_listener('download-error', (rawEv) => {
        const ev = (rawEv && typeof rawEv === 'object' ? rawEv : {}) as {
          file_name?: string;
          request?: { status?: number; statusText?: string };
        };
        const filePart = ev.file_name ? ` (${ev.file_name}` : '';
        const statusPart =
          ev.request && typeof ev.request.status === 'number' && ev.request.status > 0
            ? ` HTTP ${ev.request.status}`
            : '';
        const detail = filePart ? `${filePart}${statusPart})` : '';
        fail(`v86 failed to load bundled Linux kernel or BIOS assets from /vm/${detail}`);
      });

      downloadTimer = setTimeout(() => {
        if (!started && !settled) {
          fail('Timed out downloading bundled v86 WASM / Linux 6.18.7 assets from /vm/');
        }
      }, canRestoreSnapshot ? 20000 : 90000);

      instance.add_listener('emulator-loaded', () => {
        if (started || settled) return;
        started = true;
        if (downloadTimer) {
          clearTimeout(downloadTimer);
          downloadTimer = null;
        }
        bootTimer = setTimeout(() => {
          const vgaTail = readScreenText(this.screenContainer).trim().slice(-180);
          const serialTail = this.bootLogTail.trim().slice(-180);
          fail(
            `Linux 6.18.7 ${bootMode} boot timed out (serial: ${serialTail || 'none'} | vga: ${vgaTail || 'none'})`
          );
        }, canRestoreSnapshot ? 14000 : 120000);

        void (async () => {
          try {
            if (!inFileWritten) {
              await write9pFile(instance.fs9p, inName, enc.encode(nonce));
              await write9pFile(instance.fs9p, rpcInitName, enc.encode(buildGuestRpcBootstrapScript()));
              inFileWritten = true;
            }
            instance.run();
            if (canRestoreSnapshot) {
              // Snapshot already sits at the live Linux 6.18.7 shell prompt — mount 9p immediately!
              setTimeout(() => {
                if (settled) return;
                lastProbeSentAt = Date.now();
                probeAttempts += 1;
                instance.serial0_send(`\n${setupCmd}`);
              }, 20);
            }
          } catch (err) {
            fail(err instanceof Error ? err.message : String(err));
          }
        })();
      });

      const hasShellPrompt = (rawText: string): boolean => {
        const lines = rawText
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter(Boolean);
        const last = lines[lines.length - 1] || '';
        return (
          /^(\/[^\s]*)?\s*#$/.test(last) ||
          /~%\s*$/.test(last) ||
          /login:\s*$/.test(last) ||
          /Please press Enter/.test(last) ||
          /Starting crond:\s*OK/.test(rawText)
        );
      };

      const pollIntervalMs = canRestoreSnapshot ? 40 : 250;
      const retryIntervalMs = canRestoreSnapshot ? 4500 : 4000;

      pollTimer = setInterval(async () => {
        if (settled || !started) return;
        try {
          if (canRestoreSnapshot) {
            const now = Date.now();
            if (probeAttempts > 0 && probeAttempts < 5 && now - lastProbeSentAt >= retryIntervalMs) {
              lastProbeSentAt = now;
              probeAttempts += 1;
              instance.serial0_send(`\n${setupCmd}`);
            }
          } else {
            const serialReady = hasShellPrompt(this.bootLogTail);
            const vgaText = readScreenText(this.screenContainer);
            const vgaReady = hasShellPrompt(vgaText);
            if (vgaReady && !vgaReadySince) vgaReadySince = Date.now();

            if (
              !tty0RedirectSent &&
              !serialReady &&
              probeAttempts === 0 &&
              vgaReady &&
              Date.now() - vgaReadySince > 1500
            ) {
              tty0RedirectSent = true;
              if (typeof instance.keyboard_send_text === 'function') {
                if (/Please press Enter/.test(vgaText)) {
                  await instance.keyboard_send_text('\n', 10);
                }
                await instance.keyboard_send_text(
                  'setsid sh -c "exec /bin/sh </dev/ttyS0 >/dev/ttyS0 2>&1" &\n',
                  10
                );
              }
            }

            const now = Date.now();
            if ((serialReady || tty0RedirectSent) && probeAttempts < 8 && now - lastProbeSentAt >= retryIntervalMs) {
              if (/Please press Enter/.test(this.bootLogTail)) {
                instance.serial0_send('\n');
              }
              if (!inFileWritten) {
                await write9pFile(instance.fs9p, inName, enc.encode(nonce));
                await write9pFile(instance.fs9p, rpcInitName, enc.encode(buildGuestRpcBootstrapScript()));
                inFileWritten = true;
              }
              lastProbeSentAt = now;
              probeAttempts += 1;
              instance.serial0_send(setupCmd);
            }
          }

          if (probeAttempts > 0) {
            const outBytes = await read9pFileBytes(instance.fs9p, outName);
            if (outBytes && dec.decode(outBytes).trim() === nonce) {
              delete9pEntry(instance.fs9p, inName);
              delete9pEntry(instance.fs9p, outName);
              delete9pEntry(instance.fs9p, rpcInitName);
              settled = true;
              cleanup();
              if (canRestoreSnapshot) {
                setTimeout(resolve, 60);
              } else {
                resolve();
              }
            }
          }
        } catch {
          // Poll again while VM finishes handshake
        }
      }, pollIntervalMs);
    });

    return { instance, bootMode };
  }

  public async ensureBooted(): Promise<V86InstanceLike> {
    if (this.vm && this.state === 'online') return this.vm;
    if (this.bootPromise) return this.bootPromise;

    this.networkConfig = loadVmNetworkConfig();
    this.state = 'booting';
    this.error = null;
    this.bootMode = null;
    this.bootTimeMs = null;
    this.bootLogTail = '';
    this.serialPartial = [];
    this.emitStatus();

    const bootStartedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const netModeLabel =
      this.networkConfig.mode === 'browser-fetch'
        ? 'Browser Fetch NIC'
        : this.networkConfig.mode === 'stitch-p2p'
          ? `Stitch P2P (${this.networkConfig.stitchChannel})`
          : this.networkConfig.mode === 'custom-relay'
            ? `Custom Relay`
            : 'Offline';

    const wantSnapshot = this.networkConfig.mode !== 'offline';
    this.emitChunk(
      `\x1b[38;5;244m[linux] ${wantSnapshot ? 'Restoring Linux 6.18.7 snapshot' : 'Cold-booting Linux 6.18.7 (air-gapped)'}...\x1b[0m\r\n`
    );

    this.bootPromise = (async () => {
      let booted: { instance: V86InstanceLike; bootMode: 'snapshot' | 'cold' };
      try {
        booted = await this.bootVmInstance(wantSnapshot);
      } catch (snapErr) {
        if (!wantSnapshot) throw snapErr;
        // Seamless automatic fallback to cold boot if snapshot restore ever fails
        if (this.vm) {
          try {
            await this.vm.destroy?.();
          } catch {
            // ignore
          }
          this.vm = null;
        }
        this.suppressSerialOutput = false;
        this.emitChunk(
          `\x1b[38;5;221m[linux] Snapshot unavailable, falling back to cold kernel boot...\x1b[0m\r\n`
        );
        booted = await this.bootVmInstance(false);
      }

      const { instance, bootMode } = booted;
      this.suppressSerialOutput = false;
      this.bootMode = bootMode;
      this.bootTimeMs = Math.max(
        1,
        Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - bootStartedAt)
      );

      await this.syncWorkspaceToVm(true);
      this.state = 'online';
      this.error = null;

      if (this.rpcScanTimer) clearInterval(this.rpcScanTimer);
      this.rpcScanTimer = setInterval(() => {
        this.scanPendingRpcs();
      }, 100);

      this.emitStatus();
      const elapsedSec = (this.bootTimeMs / 1000).toFixed(1);
      this.emitChunk(
        `\x1b[38;5;78mLinux 6.18.7 ready\x1b[0m \x1b[38;5;244m(${bootMode} ${elapsedSec}s · /workspace synced · ${netModeLabel})\x1b[0m\r\n` +
          `\x1b[38;5;244mTools: python3 / pip / pytest · cc / gcc / make / git / jq / curl · vi / top / dmesg / ping (type help)\x1b[0m\r\n` +
          `/workspace # `
      );
      return instance;
    })().catch((err) => {
      this.suppressSerialOutput = false;
      const brokenVm = this.vm;
      this.vm = null;
      this.bootPromise = null;
      this.state = 'error';
      this.error = err instanceof Error ? err.message : String(err);
      this.emitStatus();
      if (brokenVm) {
        try {
          void brokenVm.destroy?.();
        } catch {
          // ignore cleanup failure
        }
      }
      throw err;
    });

    return this.bootPromise;
  }

  public async writeSerial(data: string): Promise<void> {
    if (!data) return;
    const instance = await this.ensureBooted();
    instance.serial0_send(data);
    if (data.includes('\r') || data.includes('\n')) {
      this.scheduleVmToWorkspaceSync();
    }
  }

  public async execCommand(
    command: string,
    options?: { cwd?: string; timeoutMs?: number; echoToTerminal?: boolean }
  ): Promise<LinuxVmExecResult> {
    const cmd = sanitizeLinuxCommand(String(command || '').trim());
    const timeoutMs = options?.timeoutMs ?? 60000;
    const echoToTerminal = options?.echoToTerminal ?? true;
    const rawCwd = options?.cwd?.trim() || '/workspace';
    const safeCwd = rawCwd.startsWith('/')
      ? rawCwd
      : rawCwd === '.'
        ? '/workspace'
        : `/workspace/${rawCwd.replace(/^\.\/+/, '')}`;

    if (!cmd) {
      return {
        ok: true,
        exitCode: 0,
        stdout: '',
        stderr: '',
        cwd: safeCwd,
        runtime: 'linux-6.18.7-v86',
        updatedFiles: false,
      };
    }

    const work = this.commandTail.then(async () => {
      const instance = await this.ensureBooted();
      await this.syncWorkspaceToVm();

      const tag =
        typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
          ? crypto.randomUUID().replaceAll('-', '').slice(0, 12)
          : `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
      const scriptName = `.uor_cmd_${tag}.sh`;
      const outName = `.uor_out_${tag}.txt`;
      const errName = `.uor_err_${tag}.txt`;
      const rcName = `.uor_rc_${tag}.txt`;
      const pwdName = `.uor_pwd_${tag}.txt`;

      const scriptBody = `cd ${shellSingleQuote(safeCwd)} 2>/dev/null || cd /workspace\n${cmd}\n`;
      this.suppressVmWriteSyncUntil = Date.now() + 2000;
      await write9pFile(instance.fs9p, scriptName, enc.encode(scriptBody));

      const invokeLine =
        `\x15stty -echo 2>/dev/null; ` +
        `/bin/sh /workspace/${scriptName} </dev/null > /workspace/${outName} 2> /workspace/${errName}; ` +
        `printf '%s' "$?" > /workspace/${rcName}; ` +
        `pwd > /workspace/${pwdName}; ` +
        `stty echo 2>/dev/null\n`;
      instance.serial0_send(invokeLine);

      const startedAt = Date.now();
      let rcBytes: Uint8Array | null = null;
      while (Date.now() - startedAt < timeoutMs) {
        this.scanPendingRpcs();
        rcBytes = await read9pFileBytes(instance.fs9p, rcName);
        if (rcBytes && rcBytes.byteLength > 0) break;
        await new Promise((r) => setTimeout(r, 40));
      }

      const outBytes = (await read9pFileBytes(instance.fs9p, outName)) || new Uint8Array(0);
      const errBytes = (await read9pFileBytes(instance.fs9p, errName)) || new Uint8Array(0);
      const pwdBytes = (await read9pFileBytes(instance.fs9p, pwdName)) || new Uint8Array(0);
      for (const f of [scriptName, outName, errName, rcName, pwdName]) {
        delete9pEntry(instance.fs9p, f);
      }

      const timedOut = !rcBytes;
      const exitCode = !rcBytes ? 124 : Number.parseInt(dec.decode(rcBytes).trim(), 10) || 0;
      const stdout = dec.decode(outBytes);
      const stderr = dec.decode(errBytes) + (timedOut ? `\nCommand timed out after ${timeoutMs}ms` : '');
      const nextCwd = dec.decode(pwdBytes).trim() || safeCwd;

      const syncResult = await this.syncVmToWorkspace();

      if (echoToTerminal) {
        this.emitChunk(`\r\n\x1b[38;5;111m[linux-6.18.7]\x1b[0m $ ${cmd}\r\n`);
        if (stdout) this.emitChunk(toCrLf(stdout));
        if (stderr) this.emitChunk(`\x1b[38;5;203m${toCrLf(stderr)}\x1b[0m`);
        if ((stdout && !stdout.endsWith('\n')) || (stderr && !stderr.endsWith('\n'))) {
          this.emitChunk('\r\n');
        }
        this.emitChunk(`${nextCwd} # `);
      }

      return {
        ok: exitCode === 0,
        exitCode,
        stdout,
        stderr,
        cwd: nextCwd,
        runtime: 'linux-6.18.7-v86' as const,
        updatedFiles: syncResult.writes + syncResult.deletes > 0,
      };
    });

    this.commandTail = work.catch(() => {});
    return work;
  }

  public async reboot(nextNetworkConfig?: VmNetworkConfig): Promise<void> {
    if (nextNetworkConfig) {
      this.networkConfig = nextNetworkConfig;
    }
    await this.destroy();
    await this.ensureBooted();
  }

  public async destroy(): Promise<void> {
    if (this.writeSyncTimer) {
      clearTimeout(this.writeSyncTimer);
      this.writeSyncTimer = null;
    }
    if (this.rpcScanTimer) {
      clearInterval(this.rpcScanTimer);
      this.rpcScanTimer = null;
    }
    this.inFlightRpcIds.clear();
    this.suppressSerialOutput = false;
    GLOBAL_STITCH_BRIDGE.setEthFrameHandler(null);
    if (this.vm) {
      const target = this.vm;
      this.vm = null;
      this.bootPromise = null;
      this.state = 'idle';
      this.error = null;
      this.bootMode = null;
      this.bootTimeMs = null;
      this.lastSyncedHashes.clear();
      try {
        await target.destroy?.();
      } catch {
        // ignore destroy errors
      }
    }
    if (this.screenContainer?.parentNode) {
      this.screenContainer.parentNode.removeChild(this.screenContainer);
      this.screenContainer = null;
    }
    this.emitStatus();
  }
}

export const GLOBAL_LINUX_V86_HOST = new LinuxV86Host();
