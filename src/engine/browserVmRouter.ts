// Unified client-side VM router coordinating the two bundled browser Linux engines:
//   1. 'linux-v86' : Real x86 Linux 6.18.7 (v86 WASM + Buildroot + VirtIO 9p /workspace)
//   2. 'mvm-rv64'  : RV64IMAC MVM MicroVM (Rust-to-Wasm uor_r4_mvm_bg.wasm + C99 cc + CoW FS)
// Falls back to the lightweight QuickJS-Wasm shell only in non-browser runtimes (e.g. Node unit tests).

import { GLOBAL_BROWSER_FS, WORKSPACE_MOUNT } from './browserIndexedDbFs';
import { GLOBAL_LINUX_V86_HOST } from './linuxV86Host';
import { GLOBAL_MVM_HOST } from './mvmHost';
import {
  GLOBAL_STITCH_BRIDGE,
  loadVmNetworkConfig,
  saveVmNetworkConfig,
  type VmNetworkConfig,
} from './vmNetworking';
import { GLOBAL_WASM_SHELL } from './wasmBrowserShell';

export type BrowserVmEngineId = 'linux-v86' | 'mvm-rv64';

export interface UnifiedVmExecResult {
  readonly ok: boolean;
  readonly exitCode: number;
  readonly stdout: string;
  readonly stderr: string;
  readonly cwd: string;
  readonly engine: BrowserVmEngineId | 'wasm-fallback';
  readonly runtimeLabel: string;
  readonly updatedFiles: boolean;
}

const ENGINE_STORAGE_KEY = 'uor.vm.activeEngine.v1';

class BrowserVmRouter {
  private activeEngine: BrowserVmEngineId = this.loadInitialEngine();
  private networkConfig: VmNetworkConfig = loadVmNetworkConfig();
  private listeners = new Set<() => void>();

  constructor() {
    GLOBAL_STITCH_BRIDGE.setLocalResourceResolver(async (relPath) => {
      await GLOBAL_BROWSER_FS.hydrateFromIndexedDb();
      const clean = relPath.replace(/^\/+/, '');
      if (!clean) {
        const list = GLOBAL_BROWSER_FS.listAllEntries(WORKSPACE_MOUNT)
          .filter((e) => e.kind === 'file')
          .map((e) => e.path.replace(`${WORKSPACE_MOUNT}/`, ''));
        return { ok: true, status: 200, body: list.join('\n') };
      }
      const abs = `${WORKSPACE_MOUNT}/${clean}`;
      const st = GLOBAL_BROWSER_FS.stat(abs, '/');
      if (!st || st.kind !== 'file') {
        return { ok: false, status: 404, body: '', error: `File not found: ${clean}` };
      }
      return { ok: true, status: 200, body: GLOBAL_BROWSER_FS.readTextFile(abs, '/') };
    });
  }

  private loadInitialEngine(): BrowserVmEngineId {
    try {
      if (typeof localStorage !== 'undefined') {
        const saved = localStorage.getItem(ENGINE_STORAGE_KEY);
        if (saved === 'linux-v86' || saved === 'mvm-rv64') return saved;
      }
    } catch {
      // ignore
    }
    return 'linux-v86';
  }

  public getActiveEngine(): BrowserVmEngineId {
    return this.activeEngine;
  }

  public setActiveEngine(engine: BrowserVmEngineId): void {
    this.activeEngine = engine;
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(ENGINE_STORAGE_KEY, engine);
      }
    } catch {
      // ignore
    }
    this.notify();
  }

  public getNetworkConfig(): VmNetworkConfig {
    return this.networkConfig;
  }

  public async updateNetworkConfig(
    next: VmNetworkConfig,
    options?: { rebootLinuxIfOnline?: boolean }
  ): Promise<VmNetworkConfig> {
    const saved = saveVmNetworkConfig(next);
    this.networkConfig = saved;
    if (saved.mode === 'stitch-p2p') {
      GLOBAL_STITCH_BRIDGE.connect(saved.stitchChannel);
    } else {
      GLOBAL_STITCH_BRIDGE.disconnect();
    }
    this.notify();

    if (options?.rebootLinuxIfOnline && GLOBAL_LINUX_V86_HOST.getStatus().state === 'online') {
      await GLOBAL_LINUX_V86_HOST.reboot(saved);
    }
    return saved;
  }

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private notify(): void {
    for (const l of this.listeners) l();
  }

  public async exec(
    command: string,
    options?: {
      engine?: BrowserVmEngineId;
      cwd?: string;
      timeoutMs?: number;
      echoToTerminal?: boolean;
    }
  ): Promise<UnifiedVmExecResult> {
    const target = options?.engine ?? this.activeEngine;
    const isBrowser = typeof window !== 'undefined' && typeof document !== 'undefined';

    if (!isBrowser) {
      // Deterministic Node test fallback
      const res = await GLOBAL_WASM_SHELL.exec(command, { cwd: options?.cwd });
      return {
        ok: res.ok,
        exitCode: res.exitCode,
        stdout: res.stdout,
        stderr: res.stderr,
        cwd: res.cwd,
        engine: 'wasm-fallback',
        runtimeLabel: res.engine,
        updatedFiles: true,
      };
    }

    if (target === 'mvm-rv64') {
      const res = await GLOBAL_MVM_HOST.execCommand(command, {
        cwd: options?.cwd,
        networkConfig: this.networkConfig,
      });
      return {
        ok: res.ok,
        exitCode: res.exitCode,
        stdout: res.stdout,
        stderr: res.stderr,
        cwd: res.cwd,
        engine: 'mvm-rv64',
        runtimeLabel: 'RV64IMAC MVM',
        updatedFiles: res.updatedFiles,
      };
    }

    const res = await GLOBAL_LINUX_V86_HOST.execCommand(command, {
      cwd: options?.cwd,
      timeoutMs: options?.timeoutMs,
      echoToTerminal: options?.echoToTerminal,
    });
    return {
      ok: res.ok,
      exitCode: res.exitCode,
      stdout: res.stdout,
      stderr: res.stderr,
      cwd: res.cwd,
      engine: 'linux-v86',
      runtimeLabel: 'Linux 6.18.7 (v86)',
      updatedFiles: res.updatedFiles,
    };
  }
}

export const GLOBAL_VM_ROUTER = new BrowserVmRouter();
