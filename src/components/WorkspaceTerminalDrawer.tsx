import { useCallback, useEffect, useRef, useState } from 'react';
import { Terminal as XTerm } from '@xterm/xterm';
import { FitAddon } from '@xterm/addon-fit';
import '@xterm/xterm/css/xterm.css';
import {
  Check,
  Globe,
  Maximize2,
  Minimize2,
  RotateCcw,
  ShieldCheck,
  Terminal,
  Trash2,
  WifiOff,
  X,
} from 'lucide-react';
import { GLOBAL_LINUX_V86_HOST, type LinuxVmStatus } from '../engine/linuxV86Host';
import { GLOBAL_MVM_HOST, type MvmStatus } from '../engine/mvmHost';
import { GLOBAL_VM_ROUTER, type BrowserVmEngineId } from '../engine/browserVmRouter';
import {
  GLOBAL_STITCH_BRIDGE,
  describeNetworkMode,
  normalizeCustomRelayUrl,
  type StitchBridgeStatus,
  type VmNetworkConfig,
  type VmNetworkMode,
} from '../engine/vmNetworking';

export interface QueuedTerminalCommand {
  readonly id: number;
  readonly command: string;
  readonly engine?: BrowserVmEngineId;
}

export interface AgentTerminalMirrorEvent {
  readonly id: number;
  readonly command: string;
  readonly cwd: string;
  readonly output: string;
  readonly exitCode: number;
  readonly engine?: BrowserVmEngineId | 'wasm-fallback';
}

interface WorkspaceTerminalDrawerProps {
  open: boolean;
  onClose: () => void;
  onWorkspaceMayHaveChanged?: () => void;
  queuedCommand?: QueuedTerminalCommand | null;
  onConsumeQueuedCommand?: () => void;
  agentExecMirror?: AgentTerminalMirrorEvent | null;
}

const XTERM_THEME = {
  background: '#080A0F',
  foreground: '#E2E8F0',
  cursor: '#A855F7',
  cursorAccent: '#080A0F',
  selectionBackground: 'rgba(139, 92, 246, 0.30)',
  black: '#161B26',
  red: '#F87171',
  green: '#4ADE80',
  yellow: '#FBBF24',
  blue: '#60A5FA',
  magenta: '#C084FC',
  cyan: '#22D3EE',
  white: '#E2E8F0',
  brightBlack: '#64748B',
  brightRed: '#FCA5A5',
  brightGreen: '#86EFAC',
  brightYellow: '#FDE68A',
  brightBlue: '#93C5FD',
  brightMagenta: '#D8B4FE',
  brightCyan: '#67E8F9',
  brightWhite: '#FFFFFF',
};

function normalizeCrLf(text: string): string {
  return String(text || '').replace(/\r?\n/g, '\r\n');
}

function formatMvmPrompt(cwd: string): string {
  const clean = cwd || '/workspace';
  return `\x1b[38;5;141mmvm@riscv64\x1b[0m \x1b[38;5;111m${clean}\x1b[0m $ `;
}

interface EnginePaneActions {
  sendCommand: (cmd: string) => void;
  mirrorAgentExec: (ev: AgentTerminalMirrorEvent) => void;
  clear: () => void;
  reset: () => void;
  focus: () => void;
  fit: () => void;
}

interface LinuxV86PaneProps {
  active: boolean;
  open: boolean;
  heightTrigger: number;
  onWorkspaceMayHaveChanged?: () => void;
  onRegisterActions: (actions: EnginePaneActions | null) => void;
}

function LinuxV86Pane({
  active,
  open,
  heightTrigger,
  onWorkspaceMayHaveChanged,
  onRegisterActions,
}: LinuxV86PaneProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const termRef = useRef<XTerm | null>(null);
  const fitRef = useRef<FitAddon | null>(null);
  const onWorkspaceRef = useRef(onWorkspaceMayHaveChanged);
  onWorkspaceRef.current = onWorkspaceMayHaveChanged;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const term = new XTerm({
      fontFamily:
        'ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace',
      fontSize: 12.5,
      lineHeight: 1.38,
      cursorBlink: true,
      cursorStyle: 'block',
      scrollback: 4000,
      allowProposedApi: false,
      theme: XTERM_THEME,
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(el);
    termRef.current = term;
    fitRef.current = fit;

    term.attachCustomKeyEventHandler((ev) => {
      if (ev.ctrlKey && !ev.metaKey && !ev.altKey && (ev.key === '`' || ev.code === 'Backquote')) {
        return false;
      }
      return true;
    });

    const existingScrollback = GLOBAL_LINUX_V86_HOST.getScrollback();
    if (existingScrollback) {
      term.write(existingScrollback);
    }

    const unsubOutput = GLOBAL_LINUX_V86_HOST.subscribeOutput((chunk) => {
      term.write(chunk);
    });

    const unsubWs = GLOBAL_LINUX_V86_HOST.subscribeWorkspaceChanges(() => {
      onWorkspaceRef.current?.();
    });

    const dataDisposable = term.onData((data) => {
      void GLOBAL_LINUX_V86_HOST.writeSerial(data).catch((err) => {
        const msg = err instanceof Error ? err.message : String(err);
        term.writeln(`\r\n\x1b[38;5;203m[v86 error] ${msg}\x1b[0m`);
      });
    });

    try {
      fit.fit();
    } catch {
      // ignore initial hidden fit
    }

    const observer = new ResizeObserver(() => {
      if (!el.offsetWidth || !el.offsetHeight) return;
      try {
        fit.fit();
      } catch {
        // ignore
      }
    });
    observer.observe(el);

    onRegisterActions({
      sendCommand: (cmd: string) => {
        const clean = cmd.trim();
        if (!clean) return;
        void GLOBAL_LINUX_V86_HOST.writeSerial(`${clean}\n`).catch((err) => {
          const msg = err instanceof Error ? err.message : String(err);
          term.writeln(`\r\n\x1b[38;5;203m[v86 error] ${msg}\x1b[0m`);
        });
        term.focus();
      },
      mirrorAgentExec: (ev: AgentTerminalMirrorEvent) => {
        // When linux_exec already ran via GLOBAL_LINUX_V86_HOST with echoToTerminal=true,
        // output is already streamed. Only print if it came from fallback or silent run.
        if (ev.engine === 'linux-v86') return;
        term.write(`\r\n\x1b[38;5;111m[agent linux]\x1b[0m $ ${ev.command}\r\n`);
        if (ev.output.trim()) {
          term.write(`${normalizeCrLf(ev.output.trim())}\r\n`);
        }
        term.write('/workspace # ');
      },
      clear: () => {
        term.clear();
        term.focus();
      },
      reset: () => {
        term.reset();
        term.writeln('\x1b[38;5;244m[v86] Rebooting bundled Linux 6.18.7 VM...\x1b[0m');
        void GLOBAL_LINUX_V86_HOST.reboot().catch((err) => {
          const msg = err instanceof Error ? err.message : String(err);
          term.writeln(`\r\n\x1b[38;5;203m[v86 boot error] ${msg}\x1b[0m`);
        });
        term.focus();
      },
      focus: () => term.focus(),
      fit: () => {
        try {
          fit.fit();
        } catch {
          // ignore
        }
      },
    });

    return () => {
      onRegisterActions(null);
      observer.disconnect();
      unsubOutput();
      unsubWs();
      dataDisposable.dispose();
      term.dispose();
      termRef.current = null;
      fitRef.current = null;
    };
  }, [onRegisterActions]);

  // Boot real Linux 6.18.7 on first open/activation
  useEffect(() => {
    if (!open || !active) return;
    if (GLOBAL_LINUX_V86_HOST.getStatus().state === 'idle') {
      void GLOBAL_LINUX_V86_HOST.ensureBooted().catch((err) => {
        const msg = err instanceof Error ? err.message : String(err);
        termRef.current?.writeln(`\r\n\x1b[38;5;203m[v86 boot error] ${msg}\x1b[0m`);
      });
    }
    const t = window.setTimeout(() => {
      try {
        fitRef.current?.fit();
        termRef.current?.focus();
      } catch {
        // ignore
      }
    }, 35);
    return () => window.clearTimeout(t);
  }, [open, active, heightTrigger]);

  return (
    <div
      className={`relative h-full w-full ${active ? 'block' : 'hidden'}`}
      data-testid="linux-v86-terminal-pane"
      data-vm-engine="linux-v86"
    >
      <div
        ref={containerRef}
        className="h-full w-full px-3 py-2"
        onClick={() => termRef.current?.focus()}
      />
    </div>
  );
}

interface MvmRv64PaneProps {
  active: boolean;
  open: boolean;
  heightTrigger: number;
  onWorkspaceMayHaveChanged?: () => void;
  onRegisterActions: (actions: EnginePaneActions | null) => void;
}

function MvmRv64Pane({
  active,
  open,
  heightTrigger,
  onWorkspaceMayHaveChanged,
  onRegisterActions,
}: MvmRv64PaneProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const termRef = useRef<XTerm | null>(null);
  const fitRef = useRef<FitAddon | null>(null);
  const unmountedRef = useRef(false);
  const bootedBannerShownRef = useRef(false);
  const onWorkspaceRef = useRef(onWorkspaceMayHaveChanged);
  onWorkspaceRef.current = onWorkspaceMayHaveChanged;

  const cwdRef = useRef('/workspace');
  const lineRef = useRef('');
  const cursorRef = useRef(0);
  const historyRef = useRef<string[]>([]);
  const historyIdxRef = useRef(-1);
  const runningRef = useRef(false);

  const writePrompt = useCallback((term: XTerm) => {
    term.write(formatMvmPrompt(cwdRef.current));
  }, []);

  const redrawLine = useCallback((term: XTerm, nextLine: string, nextCursor: number) => {
    const prevCursor = cursorRef.current;
    if (prevCursor > 0) term.write(`\x1b[${prevCursor}D`);
    term.write('\x1b[K');
    term.write(nextLine);
    const tail = nextLine.length - nextCursor;
    if (tail > 0) term.write(`\x1b[${tail}D`);
    lineRef.current = nextLine;
    cursorRef.current = nextCursor;
  }, []);

  const runMvmCommand = useCallback(
    async (term: XTerm, rawCommand: string) => {
      const cmd = rawCommand.trim();
      if (!cmd) {
        writePrompt(term);
        return;
      }
      if (cmd === 'clear') {
        term.clear();
        writePrompt(term);
        return;
      }
      if (historyRef.current[historyRef.current.length - 1] !== cmd) {
        historyRef.current.push(cmd);
        if (historyRef.current.length > 250) historyRef.current.shift();
      }
      historyIdxRef.current = -1;
      runningRef.current = true;

      try {
        const res = await GLOBAL_MVM_HOST.execCommand(cmd);
        if (unmountedRef.current) return;
        cwdRef.current = res.cwd || '/workspace';
        if (res.stdout) {
          term.write(normalizeCrLf(res.stdout));
          if (!res.stdout.endsWith('\n')) term.write('\r\n');
        }
        if (res.stderr) {
          term.write(`\x1b[38;5;203m${normalizeCrLf(res.stderr)}\x1b[0m`);
          if (!res.stderr.endsWith('\n')) term.write('\r\n');
        }
        if (res.updatedFiles) {
          onWorkspaceRef.current?.();
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        term.writeln(`\x1b[38;5;203m[mvm error] ${msg}\x1b[0m`);
      } finally {
        runningRef.current = false;
        if (!unmountedRef.current) {
          writePrompt(term);
        }
      }
    },
    [writePrompt]
  );

  const handleData = useCallback(
    (term: XTerm, data: string) => {
      if (data === '\x1b[A' || data === '\x1b[B') {
        if (runningRef.current) return;
        const hist = historyRef.current;
        if (hist.length === 0) return;
        let idx = historyIdxRef.current;
        if (data === '\x1b[A') {
          idx = idx === -1 ? hist.length - 1 : Math.max(0, idx - 1);
        } else {
          if (idx === -1) return;
          idx = idx >= hist.length - 1 ? -1 : idx + 1;
        }
        historyIdxRef.current = idx;
        const nextLine = idx === -1 ? '' : hist[idx];
        redrawLine(term, nextLine, nextLine.length);
        return;
      }
      if (data === '\x1b[D') {
        if (!runningRef.current && cursorRef.current > 0) {
          cursorRef.current -= 1;
          term.write('\x1b[D');
        }
        return;
      }
      if (data === '\x1b[C') {
        if (!runningRef.current && cursorRef.current < lineRef.current.length) {
          cursorRef.current += 1;
          term.write('\x1b[C');
        }
        return;
      }
      if (data === '\x1b[H' || data === '\x1bOH') {
        if (!runningRef.current && cursorRef.current > 0) {
          term.write(`\x1b[${cursorRef.current}D`);
          cursorRef.current = 0;
        }
        return;
      }
      if (data === '\x1b[F' || data === '\x1bOF') {
        if (!runningRef.current && cursorRef.current < lineRef.current.length) {
          term.write(`\x1b[${lineRef.current.length - cursorRef.current}C`);
          cursorRef.current = lineRef.current.length;
        }
        return;
      }
      if (data === '\x1b[3~') {
        if (!runningRef.current && cursorRef.current < lineRef.current.length) {
          const next =
            lineRef.current.slice(0, cursorRef.current) +
            lineRef.current.slice(cursorRef.current + 1);
          redrawLine(term, next, cursorRef.current);
        }
        return;
      }
      if (data.startsWith('\x1b')) return;

      for (const ch of data) {
        if (ch === '\x03') {
          lineRef.current = '';
          cursorRef.current = 0;
          term.write('^C\r\n');
          if (!runningRef.current) writePrompt(term);
          continue;
        }
        if (ch === '\x0c') {
          if (!runningRef.current) {
            term.clear();
            writePrompt(term);
            term.write(lineRef.current);
            const tail = lineRef.current.length - cursorRef.current;
            if (tail > 0) term.write(`\x1b[${tail}D`);
          }
          continue;
        }
        if (runningRef.current) continue;
        if (ch === '\x15') {
          redrawLine(term, '', 0);
          continue;
        }
        if (ch === '\r' || ch === '\n') {
          const line = lineRef.current;
          lineRef.current = '';
          cursorRef.current = 0;
          term.write('\r\n');
          void runMvmCommand(term, line);
          continue;
        }
        if (ch === '\x7f' || ch === '\b') {
          if (cursorRef.current > 0) {
            const next =
              lineRef.current.slice(0, cursorRef.current - 1) +
              lineRef.current.slice(cursorRef.current);
            redrawLine(term, next, cursorRef.current - 1);
          }
          continue;
        }
        if (ch >= ' ') {
          const next =
            lineRef.current.slice(0, cursorRef.current) +
            ch +
            lineRef.current.slice(cursorRef.current);
          redrawLine(term, next, cursorRef.current + 1);
        }
      }
    },
    [redrawLine, runMvmCommand, writePrompt]
  );

  useEffect(() => {
    unmountedRef.current = false;
    const el = containerRef.current;
    if (!el) return;

    const term = new XTerm({
      fontFamily:
        'ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace',
      fontSize: 12.5,
      lineHeight: 1.38,
      cursorBlink: true,
      cursorStyle: 'block',
      scrollback: 3000,
      allowProposedApi: false,
      theme: XTERM_THEME,
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(el);
    termRef.current = term;
    fitRef.current = fit;

    term.attachCustomKeyEventHandler((ev) => {
      if (ev.ctrlKey && !ev.metaKey && !ev.altKey && (ev.key === '`' || ev.code === 'Backquote')) {
        return false;
      }
      return true;
    });

    const dataDisposable = term.onData((d) => handleData(term, d));
    const unsubWs = GLOBAL_MVM_HOST.subscribeWorkspaceChanges(() => {
      onWorkspaceRef.current?.();
    });

    try {
      fit.fit();
    } catch {
      // ignore
    }

    const observer = new ResizeObserver(() => {
      if (!el.offsetWidth || !el.offsetHeight) return;
      try {
        fit.fit();
      } catch {
        // ignore
      }
    });
    observer.observe(el);

    onRegisterActions({
      sendCommand: (cmd: string) => {
        const clean = cmd.trim();
        if (!clean || runningRef.current) return;
        redrawLine(term, clean, clean.length);
        lineRef.current = '';
        cursorRef.current = 0;
        term.write('\r\n');
        void runMvmCommand(term, clean);
        term.focus();
      },
      mirrorAgentExec: (ev: AgentTerminalMirrorEvent) => {
        if (ev.cwd) cwdRef.current = ev.cwd;
        term.write(`\r\n\x1b[38;5;141m[agent mvm]\x1b[0m $ ${ev.command}\r\n`);
        if (ev.output.trim()) {
          term.write(`${normalizeCrLf(ev.output.trim())}\r\n`);
        }
        if (ev.exitCode !== 0) {
          term.write(`\x1b[38;5;203m[exit ${ev.exitCode}]\x1b[0m\r\n`);
        }
        writePrompt(term);
        if (lineRef.current) term.write(lineRef.current);
      },
      clear: () => {
        term.clear();
        if (!runningRef.current) {
          writePrompt(term);
          term.write(lineRef.current);
        }
        term.focus();
      },
      reset: () => {
        lineRef.current = '';
        cursorRef.current = 0;
        term.reset();
        term.writeln('\x1b[38;5;244m[mvm] Resetting RV64IMAC MVM sandbox & CoW snapshot...\x1b[0m');
        void GLOBAL_MVM_HOST.reset()
          .then(() => {
            if (unmountedRef.current) return;
            const st = GLOBAL_MVM_HOST.getStatus();
            cwdRef.current = st.cwd || '/workspace';
            term.writeln(
              `\x1b[38;5;78m[mvm] Ready (${st.identity?.architecture ?? 'riscv64-rv64imac'} · guest_cid=${st.identity?.guest_cid ?? 3})\x1b[0m`
            );
            writePrompt(term);
          })
          .catch((err) => {
            term.writeln(`\x1b[38;5;203m[mvm reset error] ${err instanceof Error ? err.message : String(err)}\x1b[0m`);
          });
        term.focus();
      },
      focus: () => term.focus(),
      fit: () => {
        try {
          fit.fit();
        } catch {
          // ignore
        }
      },
    });

    return () => {
      unmountedRef.current = true;
      onRegisterActions(null);
      observer.disconnect();
      unsubWs();
      dataDisposable.dispose();
      term.dispose();
      termRef.current = null;
      fitRef.current = null;
    };
  }, [handleData, onRegisterActions, redrawLine, runMvmCommand, writePrompt]);

  // Boot RV64IMAC MVM Web Worker when first activated
  useEffect(() => {
    if (!open || !active) return;
    const term = termRef.current;
    if (term && !bootedBannerShownRef.current) {
      bootedBannerShownRef.current = true;
      term.writeln(
        '\x1b[38;5;244m[mvm] Booting bundled RV64IMAC MicroVM (/vm/pkg-mvm/uor_r4_mvm_bg.wasm · Web Worker · 0 Server Shells)...\x1b[0m'
      );
      void GLOBAL_MVM_HOST.ensureReady()
        .then(() => {
          if (unmountedRef.current || !termRef.current) return;
          const st = GLOBAL_MVM_HOST.getStatus();
          cwdRef.current = st.cwd || '/workspace';
          termRef.current.writeln(
            `\x1b[38;5;78m[mvm] RV64IMAC MVM ready (arch=${st.identity?.architecture ?? 'riscv64-rv64imac'} · guest_cid=${st.identity?.guest_cid ?? 3} · ${st.persistence.toUpperCase()} CoW · /workspace synced)\x1b[0m`
          );
          termRef.current.writeln(
            '\x1b[38;5;244m[Try: uname -a | ls /workspace | cc -o hi hi.c && ./hi | jq | net-status | curl https://api.github.com/zen]\x1b[0m'
          );
          writePrompt(termRef.current);
        })
        .catch((err) => {
          if (unmountedRef.current || !termRef.current) return;
          termRef.current.writeln(
            `\x1b[38;5;203m[mvm boot error] ${err instanceof Error ? err.message : String(err)}\x1b[0m`
          );
        });
    }
    const t = window.setTimeout(() => {
      try {
        fitRef.current?.fit();
        termRef.current?.focus();
      } catch {
        // ignore
      }
    }, 35);
    return () => window.clearTimeout(t);
  }, [open, active, heightTrigger, writePrompt]);

  return (
    <div
      className={`relative h-full w-full ${active ? 'block' : 'hidden'}`}
      data-testid="mvm-rv64-terminal-pane"
      data-vm-engine="mvm-rv64"
    >
      <div
        ref={containerRef}
        className="h-full w-full px-3 py-2"
        onClick={() => termRef.current?.focus()}
      />
    </div>
  );
}

export function WorkspaceTerminalDrawer({
  open,
  onClose,
  onWorkspaceMayHaveChanged,
  queuedCommand,
  onConsumeQueuedCommand,
  agentExecMirror,
}: WorkspaceTerminalDrawerProps) {
  const [activeEngine, setActiveEngine] = useState<BrowserVmEngineId>(() =>
    GLOBAL_VM_ROUTER.getActiveEngine()
  );
  const [linuxStatus, setLinuxStatus] = useState<LinuxVmStatus>(() =>
    GLOBAL_LINUX_V86_HOST.getStatus()
  );
  const [mvmStatus, setMvmStatus] = useState<MvmStatus>(() => GLOBAL_MVM_HOST.getStatus());
  const [networkConfig, setNetworkConfig] = useState<VmNetworkConfig>(() =>
    GLOBAL_VM_ROUTER.getNetworkConfig()
  );
  const [stitchStatus, setStitchStatus] = useState<StitchBridgeStatus>(() =>
    GLOBAL_STITCH_BRIDGE.getStatus()
  );
  const [showNetworkPopover, setShowNetworkPopover] = useState(false);
  const [draftMode, setDraftMode] = useState<VmNetworkMode>(networkConfig.mode);
  const [draftStitchChannel, setDraftStitchChannel] = useState(networkConfig.stitchChannel);
  const [draftRelayUrl, setDraftRelayUrl] = useState(networkConfig.customRelayUrl);
  const [networkError, setNetworkError] = useState<string | null>(null);
  const [applyingNetwork, setApplyingNetwork] = useState(false);

  const [expanded, setExpanded] = useState(false);
  const [customHeight, setCustomHeight] = useState<number | null>(null);
  const [heightTrigger, setHeightTrigger] = useState(0);
  const [hasEverOpened, setHasEverOpened] = useState(open);

  const lastMirroredIdRef = useRef<number>(0);
  const actionsByEngineRef = useRef<Partial<Record<BrowserVmEngineId, EnginePaneActions>>>({});

  useEffect(() => {
    if (open) setHasEverOpened(true);
  }, [open]);

  useEffect(() => {
    const unsubLinux = GLOBAL_LINUX_V86_HOST.subscribeStatus(setLinuxStatus);
    const unsubMvm = GLOBAL_MVM_HOST.subscribeStatus(setMvmStatus);
    const unsubStitch = GLOBAL_STITCH_BRIDGE.subscribe(setStitchStatus);
    const unsubRouter = GLOBAL_VM_ROUTER.subscribe(() => {
      setActiveEngine(GLOBAL_VM_ROUTER.getActiveEngine());
      const cfg = GLOBAL_VM_ROUTER.getNetworkConfig();
      setNetworkConfig(cfg);
    });
    return () => {
      unsubLinux();
      unsubMvm();
      unsubStitch();
      unsubRouter();
    };
  }, []);

  const handleSelectEngine = (engine: BrowserVmEngineId) => {
    GLOBAL_VM_ROUTER.setActiveEngine(engine);
    setActiveEngine(engine);
  };

  const registerLinuxActions = useCallback((actions: EnginePaneActions | null) => {
    if (actions) actionsByEngineRef.current['linux-v86'] = actions;
    else delete actionsByEngineRef.current['linux-v86'];
  }, []);

  const registerMvmActions = useCallback((actions: EnginePaneActions | null) => {
    if (actions) actionsByEngineRef.current['mvm-rv64'] = actions;
    else delete actionsByEngineRef.current['mvm-rv64'];
  }, []);

  // Mirror AI agent exec runs into the corresponding browser VM terminal pane
  useEffect(() => {
    if (!agentExecMirror || agentExecMirror.id === lastMirroredIdRef.current) return;
    lastMirroredIdRef.current = agentExecMirror.id;
    const targetEngine: BrowserVmEngineId =
      agentExecMirror.engine === 'mvm-rv64' ? 'mvm-rv64' : 'linux-v86';
    actionsByEngineRef.current[targetEngine]?.mirrorAgentExec(agentExecMirror);
  }, [agentExecMirror]);

  // Execute external queued "Run in Terminal" commands
  useEffect(() => {
    if (!open || !queuedCommand) return;
    const cmd = queuedCommand.command.trim();
    if (!cmd) {
      onConsumeQueuedCommand?.();
      return;
    }
    const target = queuedCommand.engine ?? activeEngine;
    if (target !== activeEngine) {
      handleSelectEngine(target);
    }
    const timer = window.setTimeout(() => {
      const actions = actionsByEngineRef.current[target];
      if (actions) {
        actions.sendCommand(cmd);
        onConsumeQueuedCommand?.();
      }
    }, 80);
    return () => window.clearTimeout(timer);
  }, [activeEngine, onConsumeQueuedCommand, open, queuedCommand]);

  const handleOpenNetworkPopover = () => {
    setDraftMode(networkConfig.mode);
    setDraftStitchChannel(networkConfig.stitchChannel);
    setDraftRelayUrl(networkConfig.customRelayUrl);
    setNetworkError(null);
    setShowNetworkPopover((v) => !v);
  };

  const handleApplyNetwork = async () => {
    setNetworkError(null);
    let cleanRelay = '';
    if (draftMode === 'custom-relay') {
      if (!draftRelayUrl.trim()) {
        setNetworkError('Enter your self-hosted wisps://, wss://, or https:// relay URL.');
        return;
      }
      try {
        cleanRelay = normalizeCustomRelayUrl(draftRelayUrl) ?? '';
      } catch (err) {
        setNetworkError(err instanceof Error ? err.message : String(err));
        return;
      }
    }

    setApplyingNetwork(true);
    try {
      const modeChanged =
        draftMode !== networkConfig.mode ||
        cleanRelay !== networkConfig.customRelayUrl ||
        draftStitchChannel.trim() !== networkConfig.stitchChannel;
      await GLOBAL_VM_ROUTER.updateNetworkConfig(
        {
          mode: draftMode,
          stitchChannel: draftStitchChannel,
          customRelayUrl: cleanRelay,
          dohServer: networkConfig.dohServer,
        },
        { rebootLinuxIfOnline: modeChanged && linuxStatus.state === 'online' }
      );
      setShowNetworkPopover(false);
    } catch (err) {
      setNetworkError(err instanceof Error ? err.message : String(err));
    } finally {
      setApplyingNetwork(false);
    }
  };

  const handleStartDragResize = (e: React.MouseEvent) => {
    e.preventDefault();
    const startY = e.clientY;
    const startH = customHeight ?? (expanded ? 430 : 292);
    const onMove = (ev: MouseEvent) => {
      const delta = startY - ev.clientY;
      const nextH = Math.max(180, Math.min(window.innerHeight - 150, startH + delta));
      setCustomHeight(nextH);
      setHeightTrigger((n) => n + 1);
    };
    const onUp = () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      setHeightTrigger((n) => n + 1);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  if (!hasEverOpened) return null;

  const drawerHeightPx = customHeight ?? (expanded ? 440 : 292);
  const activeStatus = activeEngine === 'linux-v86' ? linuxStatus.state : mvmStatus.state;
  const activeModeMeta = describeNetworkMode(networkConfig.mode);

  const statusDotClass =
    activeStatus === 'online'
      ? 'bg-[#4ADE80]'
      : activeStatus === 'booting'
        ? 'bg-[#FBBF24] animate-pulse'
        : activeStatus === 'error'
          ? 'bg-[#F87171]'
          : 'bg-[#64748B]';

  return (
    <section
      aria-label="Client-Side Browser Linux Terminal"
      data-testid="workspace-terminal-drawer"
      data-active-engine={activeEngine}
      data-linux-state={linuxStatus.state}
      data-mvm-state={mvmStatus.state}
      data-network-mode={networkConfig.mode}
      className={`${
        open ? 'flex' : 'hidden'
      } relative shrink-0 flex-col border-t border-[#1F2430] bg-[#080A0F]`}
      style={{ height: `${drawerHeightPx}px` }}
    >
      {/* Top Drag-Resize Handle */}
      <div
        role="separator"
        aria-orientation="horizontal"
        title="Drag to resize terminal"
        onMouseDown={handleStartDragResize}
        className="h-1 w-full shrink-0 cursor-row-resize bg-transparent transition-colors hover:bg-[#8B5CF6]/50"
      />

      {/* Prism-Foundry Style Dual-VM Terminal Header */}
      <div className="flex h-9 shrink-0 items-center justify-between gap-2 border-b border-[#191E2A] bg-[#0D1017] px-3 text-[11px]">
        <div className="flex min-w-0 items-center gap-2">
          <button
            type="button"
            onClick={onClose}
            aria-label="Close terminal panel"
            title="Hide terminal (Ctrl+`)"
            className="rounded p-0.5 text-[#7D8596] transition-colors hover:bg-[#171C28] hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
          <span className="flex items-center gap-1.5 font-medium text-[#E2E8F0]">
            <Terminal className="h-3.5 w-3.5 text-[#94A3B8]" />
            <span>Terminal</span>
          </span>
          <span className="font-mono text-[11px] text-[#64748B]">/workspace</span>
          <span
            className="hidden items-center gap-1.5 font-mono text-[10px] text-[#7D8596] sm:inline-flex"
            title="Runs 100% inside your browser tab with zero Google Cloud server shells"
          >
            <span className={`h-1.5 w-1.5 rounded-full ${statusDotClass}`} />
            <span>
              {activeStatus === 'online'
                ? activeEngine === 'linux-v86'
                  ? 'v86 · 9p synced'
                  : `rv64 · cid ${mvmStatus.identity?.guest_cid ?? 3}`
                : activeStatus === 'booting'
                  ? 'booting...'
                  : activeStatus === 'error'
                    ? 'error'
                    : 'ready'}
            </span>
          </span>
        </div>

        {/* Right Controls: Dual Engine Toggle + Zero-Backend Network Picker + Actions */}
        <div className="flex shrink-0 items-center gap-1.5">
          {/* Segmented Engine Selector matching Prism Foundry: Linux 6.18.7 | RV64IMAC MVM */}
          <div
            role="group"
            aria-label="Browser Linux Engine"
            className="flex items-center rounded-md border border-[#222938] bg-[#111520] p-0.5"
          >
            <button
              type="button"
              aria-pressed={activeEngine === 'linux-v86'}
              onClick={() => handleSelectEngine('linux-v86')}
              className={`rounded px-2.5 py-0.5 font-mono text-[10.5px] transition-colors ${
                activeEngine === 'linux-v86'
                  ? 'bg-[#F1F5F9] font-semibold text-[#0A0D14]'
                  : 'text-[#94A3B8] hover:text-white'
              }`}
            >
              Linux 6.18.7
            </button>
            <button
              type="button"
              aria-pressed={activeEngine === 'mvm-rv64'}
              onClick={() => handleSelectEngine('mvm-rv64')}
              className={`rounded px-2.5 py-0.5 font-mono text-[10.5px] transition-colors ${
                activeEngine === 'mvm-rv64'
                  ? 'bg-[#F1F5F9] font-semibold text-[#0A0D14]'
                  : 'text-[#94A3B8] hover:text-white'
              }`}
            >
              RV64IMAC MVM
            </button>
          </div>

          {/* Client-Side Networking Button */}
          <button
            type="button"
            aria-expanded={showNetworkPopover}
            aria-label="Configure browser VM networking"
            onClick={handleOpenNetworkPopover}
            title={`${activeModeMeta.label} — 100% client-side, zero GCP backend`}
            className={`flex items-center gap-1 rounded border px-2 py-0.5 font-mono text-[10.5px] transition-colors ${
              networkConfig.mode === 'offline'
                ? 'border-[#2A2226] bg-[#161217] text-[#94A3B8] hover:text-white'
                : 'border-[#1E332B] bg-[#0F1B17] text-[#4ADE80] hover:border-[#2C4D40]'
            }`}
          >
            {networkConfig.mode === 'offline' ? (
              <WifiOff className="h-3 w-3" />
            ) : (
              <Globe className="h-3 w-3" />
            )}
            <span className="hidden md:inline">{activeModeMeta.shortLabel}</span>
          </button>

          <button
            type="button"
            onClick={() => actionsByEngineRef.current[activeEngine]?.reset()}
            title={activeEngine === 'linux-v86' ? 'Reboot Linux 6.18.7 VM' : 'Reset RV64IMAC MVM'}
            aria-label="Reset active VM"
            className="rounded p-1 text-[#7D8596] transition-colors hover:bg-[#171C28] hover:text-white"
          >
            <RotateCcw className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => actionsByEngineRef.current[activeEngine]?.clear()}
            title="Clear terminal screen"
            aria-label="Clear terminal"
            className="rounded p-1 text-[#7D8596] transition-colors hover:bg-[#171C28] hover:text-white"
          >
            <Trash2 className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => {
              setCustomHeight(null);
              setExpanded((v) => !v);
              setHeightTrigger((n) => n + 1);
            }}
            title={expanded ? 'Compact terminal height' : 'Expand terminal height'}
            aria-label={expanded ? 'Compact terminal' : 'Expand terminal'}
            className="rounded p-1 text-[#7D8596] transition-colors hover:bg-[#171C28] hover:text-white"
          >
            {expanded ? <Minimize2 className="h-3 w-3" /> : <Maximize2 className="h-3 w-3" />}
          </button>
        </div>
      </div>

      {/* Zero-Backend Browser Networking Configuration Popover (opens upward above bottom drawer) */}
      {showNetworkPopover && (
        <div
          role="dialog"
          aria-label="Browser VM Networking"
          className="absolute bottom-full right-3 z-40 mb-1.5 max-h-[75vh] w-[356px] max-w-[calc(100vw-24px)] overflow-y-auto rounded-lg border border-[#262E40] bg-[#0F131D] p-3 text-[11px] text-[#CBD5E1] shadow-2xl"
        >
          <div className="mb-2 flex items-center justify-between">
            <div className="flex items-center gap-1.5 font-semibold text-[#F1F5F9]">
              <ShieldCheck className="h-3.5 w-3.5 text-[#4ADE80]" />
              <span>Browser-Only VM Networking</span>
            </div>
            <button
              type="button"
              aria-label="Close networking settings"
              onClick={() => setShowNetworkPopover(false)}
              className="rounded p-0.5 text-[#7D8596] hover:bg-[#1B2233] hover:text-white"
            >
              <X className="h-3 w-3" />
            </button>
          </div>

          <p className="mb-2.5 rounded border border-[#1B2E26] bg-[#0B1713] px-2 py-1.5 text-[10.5px] leading-relaxed text-[#86EFAC]">
            100% client-side in your browser. Zero Google Cloud backend, zero hosted proxy, and zero paid relay behind the scenes.
          </p>

          <div className="space-y-1.5">
            {(['browser-fetch', 'stitch-p2p', 'custom-relay', 'offline'] as const).map((mode) => {
              const info = describeNetworkMode(mode);
              const selected = draftMode === mode;
              return (
                <button
                  key={mode}
                  type="button"
                  onClick={() => {
                    setDraftMode(mode);
                    setNetworkError(null);
                  }}
                  className={`flex w-full items-start gap-2 rounded border px-2.5 py-1.5 text-left transition-colors ${
                    selected
                      ? 'border-[#4F8BFF] bg-[#141D30] text-white'
                      : 'border-[#1E2534] bg-[#0B0E16] text-[#94A3B8] hover:border-[#2C364C] hover:text-[#E2E8F0]'
                  }`}
                >
                  <span
                    className={`mt-0.5 flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-full border ${
                      selected
                        ? 'border-[#4F8BFF] bg-[#4F8BFF] text-[#080A0F]'
                        : 'border-[#3B465E]'
                    }`}
                  >
                    {selected && <Check className="h-2.5 w-2.5" />}
                  </span>
                  <span className="min-w-0">
                    <span className="block font-medium text-[11px]">{info.label}</span>
                    <span className="block text-[10px] leading-snug text-[#7D8596]">
                      {info.detail}
                    </span>
                  </span>
                </button>
              );
            })}
          </div>

          {draftMode === 'stitch-p2p' && (
            <div className="mt-2.5 space-y-1 rounded border border-[#1E2534] bg-[#0A0D14] p-2">
              <label className="block font-mono text-[10px] text-[#94A3B8]">
                Stitch Browser Channel (BroadcastChannel LAN)
                <input
                  type="text"
                  value={draftStitchChannel}
                  onChange={(e) => setDraftStitchChannel(e.target.value)}
                  className="mt-1 w-full rounded border border-[#273145] bg-[#101521] px-2 py-1 font-mono text-[11px] text-white outline-none focus:border-[#4F8BFF]"
                />
              </label>
              <div className="font-mono text-[10px] text-[#64748B]">
                Local Peer: {stitchStatus.peerId} · Peers: {stitchStatus.peers.length}
              </div>
            </div>
          )}

          {draftMode === 'custom-relay' && (
            <div className="mt-2.5 space-y-1 rounded border border-[#1E2534] bg-[#0A0D14] p-2">
              <label className="block font-mono text-[10px] text-[#94A3B8]">
                Your Self-Hosted Relay URL (localStorage only)
                <input
                  type="text"
                  placeholder="wisps://your-relay.example/ or http://127.0.0.1:8787"
                  value={draftRelayUrl}
                  onChange={(e) => setDraftRelayUrl(e.target.value)}
                  className="mt-1 w-full rounded border border-[#273145] bg-[#101521] px-2 py-1 font-mono text-[11px] text-white outline-none focus:border-[#4F8BFF]"
                />
              </label>
              <div className="text-[10px] text-[#64748B]">
                Never sent to Google Cloud; connects straight from your browser to your own relay.
              </div>
            </div>
          )}

          {networkError && (
            <div className="mt-2 rounded border border-[#5B2127] bg-[#241014] px-2 py-1 text-[10.5px] text-[#FCA5A5]">
              {networkError}
            </div>
          )}

          <div className="mt-3 flex items-center justify-end gap-2">
            <button
              type="button"
              onClick={() => setShowNetworkPopover(false)}
              className="rounded px-2.5 py-1 text-[11px] text-[#94A3B8] hover:bg-[#192030] hover:text-white"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={applyingNetwork}
              onClick={() => void handleApplyNetwork()}
              className="rounded bg-[#4F8BFF] px-3 py-1 font-medium text-[#080A0F] transition-colors hover:bg-[#6EA0FF] disabled:opacity-50"
            >
              {applyingNetwork
                ? 'Applying...'
                : linuxStatus.state === 'online' && draftMode !== networkConfig.mode
                  ? 'Apply & Reboot Linux'
                  : 'Apply'}
            </button>
          </div>
        </div>
      )}

      {/* Dual Live Browser VM xterm.js Viewports */}
      <div className="min-h-0 flex-1 overflow-hidden bg-[#080A0F]">
        <LinuxV86Pane
          active={activeEngine === 'linux-v86'}
          open={open}
          heightTrigger={heightTrigger}
          onWorkspaceMayHaveChanged={onWorkspaceMayHaveChanged}
          onRegisterActions={registerLinuxActions}
        />
        <MvmRv64Pane
          active={activeEngine === 'mvm-rv64'}
          open={open}
          heightTrigger={heightTrigger}
          onWorkspaceMayHaveChanged={onWorkspaceMayHaveChanged}
          onRegisterActions={registerMvmActions}
        />
      </div>
    </section>
  );
}
