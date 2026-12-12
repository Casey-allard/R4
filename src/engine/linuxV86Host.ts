// Client-side host manager for the bundled real x86 Linux 6.18.7 VM (v86 WASM + Buildroot),
// bidirectional /workspace host9p <-> IndexedDB BrowserFS sync, ttyS0 <-> xterm.js serial bridge,
// and zero-backend browser networking (v86 FetchNetworkAdapter or Stitch P2P Ethernet).

import { GLOBAL_BROWSER_FS, WORKSPACE_MOUNT } from './browserIndexedDbFs';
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
  GetInode(id: number): { size: number } | null;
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

export const INTERNAL_9P_SENTINEL_RE = /^\.uor_(boot|cmd|out|err|rc|pwd)_/;
const BINARY_EXT_RE =
  /\.(png|jpe?g|gif|webp|ico|woff2?|ttf|otf|wasm|bin|lut|d11|holo|zip|gz|xz|tar|pdf)$/i;
const MAX_SYNC_FILE_BYTES = 512 * 1024;
const MAX_SYNC_FILES = 256;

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

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  if (typeof crypto !== 'undefined' && crypto.subtle) {
    const copy = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
    const digest = await crypto.subtle.digest('SHA-256', copy);
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
  }
  // Fallback deterministic FNV-1a hex if crypto.subtle is absent in non-HTTPS contexts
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
    script.src = '/vm/v86/libv86.js';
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
  private networkConfig: VmNetworkConfig = loadVmNetworkConfig();
  private bootLogTail = '';
  private scrollback = '';
  private serialPartial: number[] = [];
  private lastSyncedHashes = new Map<string, string>();
  private syncTail: Promise<unknown> = Promise.resolve();
  private commandTail: Promise<unknown> = Promise.resolve();
  private writeSyncTimer: ReturnType<typeof setTimeout> | null = null;
  private suppressVmWriteSyncUntil = 0;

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
    };
  }

  public getScrollback(): string {
    return this.scrollback;
  }

  public getNetworkConfig(): VmNetworkConfig {
    return this.networkConfig;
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

  public async ensureBooted(): Promise<V86InstanceLike> {
    if (this.vm && this.state === 'online') return this.vm;
    if (this.bootPromise) return this.bootPromise;

    this.networkConfig = loadVmNetworkConfig();
    this.state = 'booting';
    this.error = null;
    this.bootLogTail = '';
    this.serialPartial = [];
    this.emitStatus();

    const netModeLabel =
      this.networkConfig.mode === 'browser-fetch'
        ? 'Browser Fetch NIC (zero-cost, no GCP proxy)'
        : this.networkConfig.mode === 'stitch-p2p'
          ? `Stitch P2P Ethernet (${this.networkConfig.stitchChannel})`
          : this.networkConfig.mode === 'custom-relay'
            ? `Custom Relay (${this.networkConfig.customRelayUrl || 'Browser Fetch fallback'})`
            : 'Offline (Air-Gapped)';

    this.emitChunk(
      `\x1b[38;5;244m[v86] Booting bundled Linux 6.18.7 (/vm/images/buildroot-bzimage.bin) · ${netModeLabel}...\x1b[0m\r\n`
    );

    this.bootPromise = (async () => {
      const V86Ctor = await loadBundledLibV86();
      if (!this.screenContainer) {
        this.screenContainer = createHiddenScreenContainer();
      }

      const netDevice = buildV86NetDeviceConfig(this.networkConfig);
      if (this.networkConfig.mode === 'stitch-p2p') {
        GLOBAL_STITCH_BRIDGE.connect(this.networkConfig.stitchChannel);
      }

      const options: Record<string, unknown> = {
        wasm_path: '/vm/v86/v86.wasm',
        memory_size: 64 * 1024 * 1024,
        vga_memory_size: 2 * 1024 * 1024,
        screen_container: this.screenContainer || undefined,
        bios: { url: '/vm/v86/seabios.bin' },
        vga_bios: { url: '/vm/v86/vgabios.bin' },
        bzimage: { url: '/vm/images/buildroot-bzimage.bin' },
        cmdline: 'console=tty0 console=ttyS0,115200 rdinit=/init nomodeset',
        filesystem: {},
        autostart: false,
      };
      if (netDevice) {
        options.net_device = netDevice;
      }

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
            this.emitChunk(text);
          }
        }
      });

      instance.bus?.register?.('9p-write-end', () => {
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

      await new Promise<void>((resolve, reject) => {
        let settled = false;
        let pollTimer: ReturnType<typeof setInterval> | null = null;
        let deadlineTimer: ReturnType<typeof setTimeout> | null = null;
        let started = false;
        let probeSent = false;
        let tty0RedirectSent = false;
        let vgaReadySince = 0;

        const nonce =
          typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
            ? crypto.randomUUID().replaceAll('-', '')
            : `${Date.now()}${Math.random().toString(36).slice(2)}`;
        const inName = `.uor_boot_in_${nonce}`;
        const outName = `.uor_boot_ok_${nonce}`;

        const cleanup = () => {
          if (pollTimer) clearInterval(pollTimer);
          if (deadlineTimer) clearTimeout(deadlineTimer);
        };

        const fail = (message: string) => {
          if (settled) return;
          settled = true;
          cleanup();
          this.state = 'error';
          this.error = message;
          this.emitStatus();
          reject(new Error(message));
        };

        instance.add_listener('download-error', () => {
          fail('v86 failed to load bundled Linux kernel or BIOS assets from /vm/');
        });

        instance.add_listener('emulator-loaded', () => {
          if (started || settled) return;
          started = true;
          try {
            instance.run();
          } catch (err) {
            fail(err instanceof Error ? err.message : String(err));
          }
        });

        deadlineTimer = setTimeout(() => {
          fail(`Linux 6.18.7 boot timed out after 55000ms (tail: ${this.bootLogTail.slice(-220)})`);
        }, 55000);

        pollTimer = setInterval(async () => {
          if (settled || !started) return;
          try {
            const serialReady = /(?:~%|\/ #|#\s*$|login:|Please press Enter)/m.test(this.bootLogTail);
            const vgaText = readScreenText(this.screenContainer);
            const vgaReady = /(?:~%|\/ #|#\s*$|Please press Enter)/.test(vgaText);
            if (vgaReady && !vgaReadySince) vgaReadySince = Date.now();

            if (!tty0RedirectSent && !serialReady && !probeSent && vgaReady && Date.now() - vgaReadySince > 1200) {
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

            if (!probeSent && (serialReady || tty0RedirectSent)) {
              if (/Please press Enter/.test(this.bootLogTail)) {
                instance.serial0_send('\n');
              }
              probeSent = true;
              await write9pFile(instance.fs9p, inName, enc.encode(nonce));
              const netUpCmd =
                this.networkConfig.mode !== 'offline'
                  ? `{ ip link set eth0 up 2>/dev/null || ifconfig eth0 up 2>/dev/null || true; }; ` +
                    `{ ip addr replace 192.168.86.100/24 dev eth0 2>/dev/null || ifconfig eth0 192.168.86.100 netmask 255.255.255.0 up 2>/dev/null || true; }; ` +
                    `{ ip route replace default via 192.168.86.1 dev eth0 2>/dev/null || route add default gw 192.168.86.1 eth0 2>/dev/null || true; }; ` +
                    `printf 'nameserver 192.168.86.1\\n' > /etc/resolv.conf 2>/dev/null || true; `
                  : '';
              const setupCmd =
                `mkdir -p /mnt; ` +
                `{ grep -q ' /mnt 9p ' /proc/mounts || mount -t 9p -o trans=virtio host9p /mnt; } && ` +
                `{ [ -L /workspace ] || grep -q ' /workspace ' /proc/mounts || { mkdir -p /workspace && mount --bind /mnt /workspace 2>/dev/null; } || { rmdir /workspace 2>/dev/null; ln -sfn /mnt /workspace; }; } && ` +
                netUpCmd +
                `cd /workspace && cp /mnt/${inName} /mnt/${outName}\n`;
              instance.serial0_send(setupCmd);
            }

            if (probeSent) {
              const outBytes = await read9pFileBytes(instance.fs9p, outName);
              if (outBytes && dec.decode(outBytes).trim() === nonce) {
                delete9pEntry(instance.fs9p, inName);
                delete9pEntry(instance.fs9p, outName);
                settled = true;
                cleanup();
                resolve();
              }
            }
          } catch {
            // Poll again while kernel finishes init
          }
        }, 250);
      });

      await this.syncWorkspaceToVm(true);
      this.state = 'online';
      this.error = null;
      this.emitStatus();
      this.emitChunk(
        `\r\n\x1b[38;5;78m[v86] Linux 6.18.7 ready (/workspace synced with Studio · ${netModeLabel})\x1b[0m\r\n/workspace # `
      );
      return instance;
    })().catch((err) => {
      this.bootPromise = null;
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
    const cmd = String(command || '').trim();
    const timeoutMs = options?.timeoutMs ?? 25000;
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
        `stty -echo 2>/dev/null; ` +
        `/bin/sh /workspace/${scriptName} > /workspace/${outName} 2> /workspace/${errName}; ` +
        `printf '%s' "$?" > /workspace/${rcName}; ` +
        `pwd > /workspace/${pwdName}; ` +
        `stty echo 2>/dev/null\n`;
      instance.serial0_send(invokeLine);

      const startedAt = Date.now();
      let rcBytes: Uint8Array | null = null;
      while (Date.now() - startedAt < timeoutMs) {
        rcBytes = await read9pFileBytes(instance.fs9p, rcName);
        if (rcBytes && rcBytes.byteLength > 0) break;
        await new Promise((r) => setTimeout(r, 50));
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
    GLOBAL_STITCH_BRIDGE.setEthFrameHandler(null);
    if (this.vm) {
      const target = this.vm;
      this.vm = null;
      this.bootPromise = null;
      this.state = 'idle';
      this.error = null;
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
