// Single-terminal client-side VM router backed by real x86 Linux 6.18.7 (v86 WASM snapshot boot)
// with transparent 9p Host-RPC bridging for CPython 3.12 + pip (Pyodide WASM) and
// C99 cc/gcc, make, git, jq, curl (RV64IMAC MVM WASM).
// Shares /workspace bidirectionally via IndexedDB (`GLOBAL_BROWSER_FS`).
// 100% client-side in your browser — zero Google Cloud backend, zero server shells, zero paid relays.

import { GLOBAL_BROWSER_FS, WORKSPACE_MOUNT } from './browserIndexedDbFs';
import { GLOBAL_LINUX_V86_HOST } from './linuxV86Host';
import { GLOBAL_MVM_HOST } from './mvmHost';
import { GLOBAL_PYODIDE_HOST } from './pyodideHost';
import { parsePythonCommand } from './unifiedShellRouting';
import {
  GLOBAL_STITCH_BRIDGE,
  loadVmNetworkConfig,
  saveVmNetworkConfig,
  type VmNetworkConfig,
} from './vmNetworking';
import { GLOBAL_WASM_SHELL } from './wasmBrowserShell';

export type BrowserVmEngineId = 'linux-v86' | 'unified' | 'mvm-rv64';
export type BrowserVmExecTarget = BrowserVmEngineId | 'pyodide';

export interface UnifiedVmExecResult {
  readonly ok: boolean;
  readonly exitCode: number;
  readonly stdout: string;
  readonly stderr: string;
  readonly cwd: string;
  readonly engine: BrowserVmEngineId | 'pyodide' | 'wasm-fallback';
  readonly runtimeLabel: string;
  readonly updatedFiles: boolean;
}

class BrowserVmRouter {
  private activeEngine: BrowserVmEngineId = 'linux-v86';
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

  public getActiveEngine(): BrowserVmEngineId {
    return this.activeEngine;
  }

  public setActiveEngine(_engine: BrowserVmEngineId): void {
    // Single unified Linux 6.18.7 terminal
    this.activeEngine = 'linux-v86';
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
      engine?: BrowserVmExecTarget;
      cwd?: string;
      timeoutMs?: number;
      echoToTerminal?: boolean;
    }
  ): Promise<UnifiedVmExecResult> {
    const target = options?.engine ?? 'linux-v86';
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

    if (target === 'pyodide') {
      const spec = parsePythonCommand(command) ?? {
        kind: 'python-code' as const,
        code: command,
        args: [],
      };
      if (spec.kind === 'python-repl') {
        return {
          ok: false,
          exitCode: 1,
          stdout: '',
          stderr:
            'Interactive Python REPL requires an interactive terminal. Run `python3` in the Linux terminal or use `python3 -c "..."`.',
          cwd: options?.cwd || '/workspace',
          engine: 'pyodide',
          runtimeLabel: 'Python 3.12 (Pyodide)',
          updatedFiles: false,
        };
      }
      const res = await GLOBAL_PYODIDE_HOST.execParsed(spec, {
        cwd: options?.cwd,
        networkConfig: this.networkConfig,
      });
      return {
        ok: res.ok,
        exitCode: res.exitCode,
        stdout: res.stdout,
        stderr: res.stderr,
        cwd: res.cwd,
        engine: 'pyodide',
        runtimeLabel: 'Python 3.12 (Pyodide)',
        updatedFiles: res.updatedFiles,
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

    // Default ('linux-v86' or 'unified'): run inside the single fast Linux 6.18.7 VM,
    // where python3, pip, pytest, cc/gcc, make, git, jq, curl, and full POSIX pipes all work natively.
    // Fast-path standalone Python commands directly to Pyodide when Linux v86 is not already online
    // so simple python3 scripts don't block waiting on full x86 VM boot, and fall back cleanly on error or timeout.
    if (!/[|;&<>]/.test(command)) {
      const quickPySpec = parsePythonCommand(command);
      if (
        quickPySpec &&
        quickPySpec.kind !== 'python-repl' &&
        GLOBAL_LINUX_V86_HOST.getStatus().state !== 'online'
      ) {
        const pyRes = await GLOBAL_PYODIDE_HOST.execParsed(quickPySpec, {
          cwd: options?.cwd,
          networkConfig: this.networkConfig,
        });
        return {
          ok: pyRes.ok,
          exitCode: pyRes.exitCode,
          stdout: pyRes.stdout,
          stderr: pyRes.stderr,
          cwd: pyRes.cwd,
          engine: 'pyodide',
          runtimeLabel: 'Python 3.12 (Pyodide)',
          updatedFiles: pyRes.updatedFiles,
        };
      }
    }

    try {
      const res = await GLOBAL_LINUX_V86_HOST.execCommand(command, {
        cwd: options?.cwd,
        timeoutMs: options?.timeoutMs ?? 25000,
        echoToTerminal: options?.echoToTerminal,
      });
      if (res.exitCode === 124 && /Command timed out/i.test(res.stderr)) {
        throw new Error(res.stderr.trim() || 'Linux VM command timed out');
      }
      return {
        ok: res.ok,
        exitCode: res.exitCode,
        stdout: res.stdout,
        stderr: res.stderr,
        cwd: res.cwd,
        engine: 'linux-v86',
        runtimeLabel: 'Linux 6.18.7',
        updatedFiles: res.updatedFiles,
      };
    } catch (vmErr) {
      const pySpec = parsePythonCommand(command);
      if (pySpec && pySpec.kind !== 'python-repl') {
        const res = await GLOBAL_PYODIDE_HOST.execParsed(pySpec, {
          cwd: options?.cwd,
          networkConfig: this.networkConfig,
        });
        return {
          ok: res.ok,
          exitCode: res.exitCode,
          stdout: res.stdout,
          stderr: res.stderr,
          cwd: res.cwd,
          engine: 'pyodide',
          runtimeLabel: 'Python 3.12 (Pyodide fallback)',
          updatedFiles: res.updatedFiles,
        };
      }
      const wasmRes = await GLOBAL_WASM_SHELL.exec(command, { cwd: options?.cwd });
      const errPrefix = vmErr instanceof Error ? `[linux-v86 fallback: ${vmErr.message}]\n` : '';
      return {
        ok: wasmRes.ok,
        exitCode: wasmRes.exitCode,
        stdout: wasmRes.stdout,
        stderr: wasmRes.stderr || (!wasmRes.ok ? `${errPrefix}${wasmRes.stderr}` : ''),
        cwd: wasmRes.cwd,
        engine: 'wasm-fallback',
        runtimeLabel: `${wasmRes.engine} (fallback)`,
        updatedFiles: true,
      };
    }
  }
}

export const GLOBAL_VM_ROUTER = new BrowserVmRouter();
