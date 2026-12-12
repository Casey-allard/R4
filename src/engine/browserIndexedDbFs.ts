import { INITIAL_WORKSPACE_FILES } from '../data/workspaceSeed';
import type { WorkspaceFile } from './d11Runtime';

export const WORKSPACE_MOUNT = '/workspace';
const IDB_NAME = 'uor-r4-wasm-vfs-v1';
const IDB_STORE = 'entries';
const IDB_VERSION = 1;

export interface VfsEntry {
  readonly path: string; // Absolute POSIX path, e.g. "/workspace/src/engine/hopf_s3_q30.ts"
  readonly kind: 'file' | 'dir';
  readonly content?: string; // UTF-8 text files
  readonly bytes?: Uint8Array; // Binary files (e.g. .wasm modules)
  readonly mtimeMs: number;
}

export interface VfsStat {
  readonly path: string;
  readonly kind: 'file' | 'dir';
  readonly size: number;
  readonly mtimeMs: number;
  readonly isBinary: boolean;
}

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder('utf-8', { fatal: false });

export function inferWorkspaceLanguage(relPath: string): WorkspaceFile['language'] {
  if (relPath.endsWith('.rs')) return 'rust';
  if (relPath.endsWith('.md')) return 'markdown';
  if (relPath.endsWith('.json')) return 'json';
  return 'typescript';
}

export function normalizePosixPath(rawInput: string, cwd = WORKSPACE_MOUNT): string {
  const trimmed = (rawInput || '.').trim().replace(/\\/g, '/');
  let expanded = trimmed;
  if (expanded === '~') {
    expanded = WORKSPACE_MOUNT;
  } else if (expanded.startsWith('~/')) {
    expanded = `${WORKSPACE_MOUNT}/${expanded.slice(2)}`;
  } else if (!expanded.startsWith('/')) {
    const base = cwd.startsWith('/') ? cwd : `${WORKSPACE_MOUNT}/${cwd}`;
    expanded = `${base}/${expanded}`;
  }

  const parts = expanded.split('/');
  const stack: string[] = [];
  for (const part of parts) {
    if (!part || part === '.') continue;
    if (part === '..') {
      if (stack.length > 0) stack.pop();
      continue;
    }
    stack.push(part);
  }
  return `/${stack.join('/')}`;
}

export function toWorkspaceRelativePath(absPath: string): string | null {
  const norm = normalizePosixPath(absPath, '/');
  if (norm === WORKSPACE_MOUNT) return '.';
  if (norm.startsWith(`${WORKSPACE_MOUNT}/`)) {
    return norm.slice(WORKSPACE_MOUNT.length + 1);
  }
  return null;
}

export function parentPosixDir(absPath: string): string {
  const norm = normalizePosixPath(absPath, '/');
  if (norm === '/') return '/';
  const idx = norm.lastIndexOf('/');
  return idx <= 0 ? '/' : norm.slice(0, idx);
}

export function basenamePosix(absPath: string): string {
  const norm = normalizePosixPath(absPath, '/');
  if (norm === '/') return '/';
  const idx = norm.lastIndexOf('/');
  return norm.slice(idx + 1);
}

interface PersistedRecord {
  path: string;
  kind: 'file' | 'dir';
  content?: string;
  bytes?: ArrayBuffer;
  mtimeMs: number;
}

export class BrowserIndexedDbFs {
  private entries = new Map<string, VfsEntry>();
  private listeners = new Set<() => void>();
  private dbPromise: Promise<IDBDatabase | null> | null = null;
  private hydrated = false;
  private hydratePromise: Promise<void> | null = null;
  private readonly enableIndexedDb: boolean;

  constructor(options?: { enableIndexedDb?: boolean; seedDefaults?: boolean }) {
    this.enableIndexedDb =
      options?.enableIndexedDb ?? (typeof indexedDB !== 'undefined' && indexedDB !== null);
    this.ensureDirSync('/');
    this.ensureDirSync('/tmp');
    this.ensureDirSync('/bin');
    this.ensureDirSync(WORKSPACE_MOUNT);
    if (options?.seedDefaults !== false) {
      this.seedDefaultWorkspaceSync(false);
    }
  }

  public isIndexedDbBacked(): boolean {
    return this.enableIndexedDb;
  }

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emitChange(): void {
    for (const listener of this.listeners) {
      try {
        listener();
      } catch {
        // Ignore subscriber errors
      }
    }
  }

  private openDb(): Promise<IDBDatabase | null> {
    if (!this.enableIndexedDb || typeof indexedDB === 'undefined') {
      return Promise.resolve(null);
    }
    if (!this.dbPromise) {
      this.dbPromise = new Promise((resolve) => {
        try {
          const req = indexedDB.open(IDB_NAME, IDB_VERSION);
          req.onupgradeneeded = () => {
            const db = req.result;
            if (!db.objectStoreNames.contains(IDB_STORE)) {
              db.createObjectStore(IDB_STORE, { keyPath: 'path' });
            }
          };
          req.onsuccess = () => resolve(req.result);
          req.onerror = () => resolve(null);
        } catch {
          resolve(null);
        }
      });
    }
    return this.dbPromise;
  }

  private persistEntry(entry: VfsEntry): void {
    if (!this.enableIndexedDb) return;
    void this.openDb().then((db) => {
      if (!db) return;
      try {
        const tx = db.transaction(IDB_STORE, 'readwrite');
        const store = tx.objectStore(IDB_STORE);
        const rec: PersistedRecord = {
          path: entry.path,
          kind: entry.kind,
          mtimeMs: entry.mtimeMs,
          ...(entry.content !== undefined ? { content: entry.content } : {}),
          ...(entry.bytes !== undefined
            ? {
                bytes: entry.bytes.buffer.slice(
                  entry.bytes.byteOffset,
                  entry.bytes.byteOffset + entry.bytes.byteLength
                ) as ArrayBuffer,
              }
            : {}),
        };
        store.put(rec);
      } catch {
        // Ignore IndexedDB quota/private-mode errors; in-memory FS still works
      }
    });
  }

  private deletePersistedPaths(paths: readonly string[]): void {
    if (!this.enableIndexedDb || paths.length === 0) return;
    void this.openDb().then((db) => {
      if (!db) return;
      try {
        const tx = db.transaction(IDB_STORE, 'readwrite');
        const store = tx.objectStore(IDB_STORE);
        for (const p of paths) {
          store.delete(p);
        }
      } catch {
        // Ignore IndexedDB errors
      }
    });
  }

  private clearPersistedStore(): Promise<void> {
    if (!this.enableIndexedDb) return Promise.resolve();
    return this.openDb().then(
      (db) =>
        new Promise<void>((resolve) => {
          if (!db) {
            resolve();
            return;
          }
          try {
            const tx = db.transaction(IDB_STORE, 'readwrite');
            tx.objectStore(IDB_STORE).clear();
            tx.oncomplete = () => resolve();
            tx.onerror = () => resolve();
          } catch {
            resolve();
          }
        })
    );
  }

  public async hydrateFromIndexedDb(): Promise<void> {
    if (this.hydrated) return;
    if (this.hydratePromise) return this.hydratePromise;

    this.hydratePromise = (async () => {
      const db = await this.openDb();
      if (!db) {
        this.hydrated = true;
        return;
      }

      const records = await new Promise<PersistedRecord[]>((resolve) => {
        try {
          const tx = db.transaction(IDB_STORE, 'readonly');
          const req = tx.objectStore(IDB_STORE).getAll();
          req.onsuccess = () => resolve(Array.isArray(req.result) ? (req.result as PersistedRecord[]) : []);
          req.onerror = () => resolve([]);
        } catch {
          resolve([]);
        }
      });

      if (records.length > 0) {
        this.entries.clear();
        this.ensureDirSync('/', false);
        this.ensureDirSync('/tmp', false);
        this.ensureDirSync('/bin', false);
        this.ensureDirSync(WORKSPACE_MOUNT, false);
        for (const rec of records) {
          if (!rec || typeof rec.path !== 'string') continue;
          const norm = normalizePosixPath(rec.path, '/');
          this.ensureDirSync(parentPosixDir(norm), false);
          this.entries.set(norm, {
            path: norm,
            kind: rec.kind === 'dir' ? 'dir' : 'file',
            content: rec.content,
            bytes: rec.bytes ? new Uint8Array(rec.bytes) : undefined,
            mtimeMs: typeof rec.mtimeMs === 'number' ? rec.mtimeMs : Date.now(),
          });
        }
        // Ensure workspace seed files exist if the DB only stored metadata/tmp files
        const hasAnyWorkspaceFile = Array.from(this.entries.values()).some(
          (e) => e.kind === 'file' && e.path.startsWith(`${WORKSPACE_MOUNT}/`)
        );
        if (!hasAnyWorkspaceFile) {
          this.seedDefaultWorkspaceSync(true);
        }
        this.emitChange();
      } else {
        // Persist initial seeded workspace into IndexedDB
        for (const entry of this.entries.values()) {
          this.persistEntry(entry);
        }
      }
      this.hydrated = true;
    })();

    return this.hydratePromise;
  }

  public seedDefaultWorkspaceSync(persist = true): void {
    const now = Date.now();
    this.ensureDirSync(WORKSPACE_MOUNT, persist);
    for (const file of INITIAL_WORKSPACE_FILES) {
      const abs = normalizePosixPath(file.path, WORKSPACE_MOUNT);
      if (!this.entries.has(abs)) {
        this.ensureDirSync(parentPosixDir(abs), persist);
        const entry: VfsEntry = {
          path: abs,
          kind: 'file',
          content: file.content,
          mtimeMs: now,
        };
        this.entries.set(abs, entry);
        if (persist) this.persistEntry(entry);
      }
    }
  }

  public async resetToDefaultWorkspace(): Promise<void> {
    await this.clearPersistedStore();
    this.entries.clear();
    this.ensureDirSync('/', true);
    this.ensureDirSync('/tmp', true);
    this.ensureDirSync('/bin', true);
    this.ensureDirSync(WORKSPACE_MOUNT, true);
    this.seedDefaultWorkspaceSync(true);
    this.emitChange();
  }

  public ensureDirSync(rawPath: string, persist = true): void {
    const norm = normalizePosixPath(rawPath, WORKSPACE_MOUNT);
    if (norm === '/') {
      if (!this.entries.has('/')) {
        const root: VfsEntry = { path: '/', kind: 'dir', mtimeMs: Date.now() };
        this.entries.set('/', root);
        if (persist) this.persistEntry(root);
      }
      return;
    }
    const parts = norm.split('/').filter(Boolean);
    let current = '';
    const now = Date.now();
    for (const part of parts) {
      current += `/${part}`;
      const existing = this.entries.get(current);
      if (!existing) {
        const dirEntry: VfsEntry = { path: current, kind: 'dir', mtimeMs: now };
        this.entries.set(current, dirEntry);
        if (persist) this.persistEntry(dirEntry);
      } else if (existing.kind !== 'dir') {
        throw new Error(`Not a directory: ${current}`);
      }
    }
  }

  public exists(rawPath: string, cwd = WORKSPACE_MOUNT): boolean {
    return this.entries.has(normalizePosixPath(rawPath, cwd));
  }

  public stat(rawPath: string, cwd = WORKSPACE_MOUNT): VfsStat | null {
    const norm = normalizePosixPath(rawPath, cwd);
    const entry = this.entries.get(norm);
    if (!entry) return null;
    const isBinary = Boolean(entry.bytes && entry.content === undefined);
    const size =
      entry.kind === 'dir'
        ? 0
        : entry.bytes
          ? entry.bytes.byteLength
          : TEXT_ENCODER.encode(entry.content ?? '').byteLength;
    return {
      path: entry.path,
      kind: entry.kind,
      size,
      mtimeMs: entry.mtimeMs,
      isBinary,
    };
  }

  public readTextFile(rawPath: string, cwd = WORKSPACE_MOUNT): string {
    const norm = normalizePosixPath(rawPath, cwd);
    const entry = this.entries.get(norm);
    if (!entry) throw new Error(`ENOENT: no such file or directory: ${rawPath}`);
    if (entry.kind === 'dir') throw new Error(`EISDIR: illegal operation on a directory: ${rawPath}`);
    if (entry.content !== undefined) return entry.content;
    if (entry.bytes) return TEXT_DECODER.decode(entry.bytes);
    return '';
  }

  public readBinaryFile(rawPath: string, cwd = WORKSPACE_MOUNT): Uint8Array {
    const norm = normalizePosixPath(rawPath, cwd);
    const entry = this.entries.get(norm);
    if (!entry) throw new Error(`ENOENT: no such file or directory: ${rawPath}`);
    if (entry.kind === 'dir') throw new Error(`EISDIR: illegal operation on a directory: ${rawPath}`);
    if (entry.bytes) return new Uint8Array(entry.bytes);
    return TEXT_ENCODER.encode(entry.content ?? '');
  }

  public writeTextFile(rawPath: string, content: string, cwd = WORKSPACE_MOUNT, silent = false): string {
    const norm = normalizePosixPath(rawPath, cwd);
    const existing = this.entries.get(norm);
    if (existing && existing.kind === 'dir') {
      throw new Error(`EISDIR: cannot overwrite directory: ${rawPath}`);
    }
    this.ensureDirSync(parentPosixDir(norm), true);
    const entry: VfsEntry = {
      path: norm,
      kind: 'file',
      content,
      mtimeMs: Date.now(),
    };
    this.entries.set(norm, entry);
    this.persistEntry(entry);
    if (!silent) this.emitChange();
    return norm;
  }

  public writeBinaryFile(
    rawPath: string,
    bytes: Uint8Array,
    cwd = WORKSPACE_MOUNT,
    silent = false
  ): string {
    const norm = normalizePosixPath(rawPath, cwd);
    const existing = this.entries.get(norm);
    if (existing && existing.kind === 'dir') {
      throw new Error(`EISDIR: cannot overwrite directory: ${rawPath}`);
    }
    this.ensureDirSync(parentPosixDir(norm), true);
    const copy = new Uint8Array(bytes);
    const entry: VfsEntry = {
      path: norm,
      kind: 'file',
      bytes: copy,
      mtimeMs: Date.now(),
    };
    this.entries.set(norm, entry);
    this.persistEntry(entry);
    if (!silent) this.emitChange();
    return norm;
  }

  public appendTextFile(rawPath: string, content: string, cwd = WORKSPACE_MOUNT): string {
    const norm = normalizePosixPath(rawPath, cwd);
    const prev = this.exists(norm, '/') ? this.readTextFile(norm, '/') : '';
    return this.writeTextFile(norm, prev + content, '/');
  }

  public mkdir(rawPath: string, recursive = false, cwd = WORKSPACE_MOUNT): string {
    const norm = normalizePosixPath(rawPath, cwd);
    if (this.entries.has(norm)) {
      if (recursive && this.entries.get(norm)?.kind === 'dir') return norm;
      throw new Error(`EEXIST: file already exists: ${rawPath}`);
    }
    const parent = parentPosixDir(norm);
    if (!recursive) {
      const parentEntry = this.entries.get(parent);
      if (!parentEntry || parentEntry.kind !== 'dir') {
        throw new Error(`ENOENT: parent directory does not exist: ${parent}`);
      }
      const entry: VfsEntry = { path: norm, kind: 'dir', mtimeMs: Date.now() };
      this.entries.set(norm, entry);
      this.persistEntry(entry);
    } else {
      this.ensureDirSync(norm, true);
    }
    this.emitChange();
    return norm;
  }

  public remove(rawPath: string, options?: { recursive?: boolean; force?: boolean; cwd?: string }): void {
    const cwd = options?.cwd ?? WORKSPACE_MOUNT;
    const norm = normalizePosixPath(rawPath, cwd);
    if (norm === '/' || norm === WORKSPACE_MOUNT) {
      throw new Error(`Refusing to remove protected root directory: ${norm}`);
    }
    const entry = this.entries.get(norm);
    if (!entry) {
      if (options?.force) return;
      throw new Error(`ENOENT: no such file or directory: ${rawPath}`);
    }
    const prefix = `${norm}/`;
    const children = Array.from(this.entries.keys()).filter((p) => p.startsWith(prefix));
    if (entry.kind === 'dir' && children.length > 0 && !options?.recursive) {
      throw new Error(`ENOTEMPTY: directory not empty: ${rawPath}`);
    }
    const removed = [norm, ...children];
    for (const p of removed) {
      this.entries.delete(p);
    }
    this.deletePersistedPaths(removed);
    this.emitChange();
  }

  public copy(srcRaw: string, dstRaw: string, options?: { recursive?: boolean; cwd?: string }): void {
    const cwd = options?.cwd ?? WORKSPACE_MOUNT;
    const src = normalizePosixPath(srcRaw, cwd);
    let dst = normalizePosixPath(dstRaw, cwd);
    const srcEntry = this.entries.get(src);
    if (!srcEntry) throw new Error(`ENOENT: no such file or directory: ${srcRaw}`);
    const dstEntry = this.entries.get(dst);
    if (dstEntry?.kind === 'dir') {
      dst = normalizePosixPath(`${dst}/${basenamePosix(src)}`, '/');
    }

    if (srcEntry.kind === 'file') {
      if (srcEntry.bytes && srcEntry.content === undefined) {
        this.writeBinaryFile(dst, srcEntry.bytes, '/');
      } else {
        this.writeTextFile(dst, srcEntry.content ?? '', '/');
      }
      return;
    }

    if (!options?.recursive) {
      throw new Error(`EISDIR: omitting directory '${srcRaw}' (use -r)`);
    }
    this.ensureDirSync(dst, true);
    const prefix = `${src}/`;
    for (const [p, entry] of Array.from(this.entries.entries())) {
      if (!p.startsWith(prefix)) continue;
      const rel = p.slice(prefix.length);
      const target = normalizePosixPath(`${dst}/${rel}`, '/');
      if (entry.kind === 'dir') {
        this.ensureDirSync(target, true);
      } else if (entry.bytes && entry.content === undefined) {
        this.writeBinaryFile(target, entry.bytes, '/', true);
      } else {
        this.writeTextFile(target, entry.content ?? '', '/', true);
      }
    }
    this.emitChange();
  }

  public move(srcRaw: string, dstRaw: string, cwd = WORKSPACE_MOUNT): void {
    this.copy(srcRaw, dstRaw, { recursive: true, cwd });
    this.remove(srcRaw, { recursive: true, force: true, cwd });
  }

  public readdir(rawDir = '.', cwd = WORKSPACE_MOUNT): VfsStat[] {
    const norm = normalizePosixPath(rawDir, cwd);
    const dirEntry = this.entries.get(norm);
    if (!dirEntry) throw new Error(`ENOENT: no such directory: ${rawDir}`);
    if (dirEntry.kind !== 'dir') {
      const st = this.stat(norm, '/');
      return st ? [st] : [];
    }
    const prefix = norm === '/' ? '/' : `${norm}/`;
    const direct: VfsStat[] = [];
    for (const [p] of this.entries) {
      if (p === norm || !p.startsWith(prefix)) continue;
      const rest = p.slice(prefix.length);
      if (!rest || rest.includes('/')) continue;
      const st = this.stat(p, '/');
      if (st) direct.push(st);
    }
    return direct.sort((a, b) => a.path.localeCompare(b.path));
  }

  public listAllEntries(rawRoot = '/'): VfsEntry[] {
    const norm = normalizePosixPath(rawRoot, '/');
    const prefix = norm === '/' ? '/' : `${norm}/`;
    const out: VfsEntry[] = [];
    for (const [p, entry] of this.entries) {
      if (p === norm || p.startsWith(prefix)) {
        out.push(entry);
      }
    }
    return out.sort((a, b) => a.path.localeCompare(b.path));
  }

  public replaceWorkspaceFiles(files: readonly WorkspaceFile[], silent = false): void {
    const prefix = `${WORKSPACE_MOUNT}/`;
    const removed: string[] = [];
    for (const p of Array.from(this.entries.keys())) {
      if (p.startsWith(prefix)) {
        this.entries.delete(p);
        removed.push(p);
      }
    }
    this.deletePersistedPaths(removed);
    this.ensureDirSync(WORKSPACE_MOUNT, true);
    for (const f of files) {
      this.writeTextFile(f.path, f.content, WORKSPACE_MOUNT, true);
    }
    if (!silent) this.emitChange();
  }

  public listWorkspaceFiles(): WorkspaceFile[] {
    const prefix = `${WORKSPACE_MOUNT}/`;
    const out: WorkspaceFile[] = [];
    for (const [p, entry] of this.entries) {
      if (entry.kind !== 'file' || !p.startsWith(prefix)) continue;
      // Skip pure binary files like .wasm from text editor workspace list
      if (entry.bytes && entry.content === undefined) continue;
      const rel = p.slice(prefix.length);
      if (rel.startsWith('.git/') || rel.includes('/node_modules/')) continue;
      out.push({
        path: rel,
        language: inferWorkspaceLanguage(rel),
        content: entry.content ?? '',
        modified: false,
      });
    }
    return out.sort((a, b) => a.path.localeCompare(b.path));
  }

  public getStorageStats(): { fileCount: number; dirCount: number; totalBytes: number } {
    let fileCount = 0;
    let dirCount = 0;
    let totalBytes = 0;
    for (const entry of this.entries.values()) {
      if (entry.kind === 'dir') {
        dirCount += 1;
      } else {
        fileCount += 1;
        totalBytes += entry.bytes
          ? entry.bytes.byteLength
          : TEXT_ENCODER.encode(entry.content ?? '').byteLength;
      }
    }
    return { fileCount, dirCount, totalBytes };
  }
}

export const GLOBAL_BROWSER_FS = new BrowserIndexedDbFs({
  enableIndexedDb: typeof indexedDB !== 'undefined',
  seedDefaults: true,
});
