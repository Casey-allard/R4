import { useCallback, useEffect, useRef, useState } from 'react';
import { Terminal as XTerm } from '@xterm/xterm';
import { FitAddon } from '@xterm/addon-fit';
import '@xterm/xterm/css/xterm.css';
import {
  AlertCircle,
  Check,
  Copy,
  Globe,
  Maximize2,
  Minimize2,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Terminal,
  Trash2,
  WifiOff,
  X,
} from 'lucide-react';
import { GLOBAL_LINUX_V86_HOST, type LinuxVmStatus } from '../engine/linuxV86Host';
import { GLOBAL_PYODIDE_HOST, type PyodideStatus } from '../engine/pyodideHost';
import { GLOBAL_VM_ROUTER, type BrowserVmEngineId } from '../engine/browserVmRouter';
import {
  detectTerminalErrorBlock,
  extractTerminalFileLinks,
  type TerminalErrorBlock,
} from '../engine/editorIdeHelpers';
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
  readonly engine?: BrowserVmEngineId | 'pyodide' | 'wasm-fallback';
}

interface WorkspaceTerminalDrawerProps {
  open: boolean;
  onClose: () => void;
  onWorkspaceMayHaveChanged?: () => void;
  queuedCommand?: QueuedTerminalCommand | null;
  onConsumeQueuedCommand?: () => void;
  agentExecMirror?: AgentTerminalMirrorEvent | null;
  workspacePaths?: readonly string[];
  onJumpToFileLine?: (path: string, line: number) => void;
  onAskAgentToFixError?: (payload: {
    command?: string;
    errorSnippet: string;
    filePath?: string;
    line?: number;
  }) => void;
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

interface LinuxPaneActions {
  sendCommand: (cmd: string) => void;
  mirrorAgentExec: (ev: AgentTerminalMirrorEvent) => void;
  clear: () => void;
  reset: () => void;
  focus: () => void;
  fit: () => void;
}

interface LinuxV86PaneProps {
  open: boolean;
  heightTrigger: number;
  workspacePaths?: readonly string[];
  onJumpToFileLine?: (path: string, line: number) => void;
  onDetectedError?: (error: TerminalErrorBlock & { command?: string }) => void;
  onWorkspaceMayHaveChanged?: () => void;
  onRegisterActions: (actions: LinuxPaneActions | null) => void;
}

function LinuxV86Pane({
  open,
  heightTrigger,
  workspacePaths = [],
  onJumpToFileLine,
  onDetectedError,
  onWorkspaceMayHaveChanged,
  onRegisterActions,
}: LinuxV86PaneProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const termRef = useRef<XTerm | null>(null);
  const fitRef = useRef<FitAddon | null>(null);
  const onWorkspaceRef = useRef(onWorkspaceMayHaveChanged);
  onWorkspaceRef.current = onWorkspaceMayHaveChanged;
  const workspacePathsRef = useRef(workspacePaths);
  workspacePathsRef.current = workspacePaths;
  const onJumpRef = useRef(onJumpToFileLine);
  onJumpRef.current = onJumpToFileLine;
  const onDetectedErrorRef = useRef(onDetectedError);
  onDetectedErrorRef.current = onDetectedError;
  const recentOutputRef = useRef<string>('');
  const lastCommandRef = useRef<string>('');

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
      recentOutputRef.current = `${recentOutputRef.current}${chunk}`.slice(-6000);
      if (chunk.includes('\n')) {
        const lines = recentOutputRef.current.split('\n').slice(-24);
        const detected = detectTerminalErrorBlock(lines, workspacePathsRef.current);
        if (detected) {
          onDetectedErrorRef.current?.({
            ...detected,
            command: lastCommandRef.current || undefined,
          });
        }
      }
    });

    const linkDisposable = term.registerLinkProvider({
      provideLinks(bufferLineNumber, callback) {
        const lineObj = term.buffer.active.getLine(bufferLineNumber - 1);
        if (!lineObj) {
          callback(undefined);
          return;
        }
        const lineText = lineObj.translateToString(true);
        const matches = extractTerminalFileLinks(lineText, workspacePathsRef.current);
        if (matches.length === 0) {
          callback(undefined);
          return;
        }
        callback(
          matches.map((hit) => ({
            range: {
              start: { x: hit.startIndex + 1, y: bufferLineNumber },
              end: { x: hit.endIndex, y: bufferLineNumber },
            },
            text: hit.rawText,
            decorations: { pointerCursor: true, underline: true },
            activate: () => {
              onJumpRef.current?.(hit.resolvedPath, hit.line);
            },
          }))
        );
      },
    });

    const unsubWs = GLOBAL_LINUX_V86_HOST.subscribeWorkspaceChanges(() => {
      onWorkspaceRef.current?.();
    });

    const dataDisposable = term.onData((data) => {
      void GLOBAL_LINUX_V86_HOST.writeSerial(data).catch((err) => {
        const msg = err instanceof Error ? err.message : String(err);
        term.writeln(`\r\n\x1b[38;5;203m[linux error] ${msg}\x1b[0m`);
      });
    });

    try {
      fit.fit();
    } catch {
      // ignore initial hidden fit
    }

    let fitRafId = 0;
    const observer = new ResizeObserver(() => {
      if (!el.offsetWidth || !el.offsetHeight) return;
      if (fitRafId) cancelAnimationFrame(fitRafId);
      fitRafId = requestAnimationFrame(() => {
        fitRafId = 0;
        if (!el.offsetWidth || !el.offsetHeight) return;
        try {
          fit.fit();
        } catch {
          // ignore
        }
      });
    });
    observer.observe(el);

    onRegisterActions({
      sendCommand: (cmd: string) => {
        const clean = cmd.trim();
        if (!clean) return;
        lastCommandRef.current = clean;
        recentOutputRef.current = '';
        void GLOBAL_LINUX_V86_HOST.writeSerial(`${clean}\n`).catch((err) => {
          const msg = err instanceof Error ? err.message : String(err);
          term.writeln(`\r\n\x1b[38;5;203m[linux error] ${msg}\x1b[0m`);
        });
        term.focus();
      },
      mirrorAgentExec: (ev: AgentTerminalMirrorEvent) => {
        lastCommandRef.current = ev.command;
        // When linux_exec ran via GLOBAL_LINUX_V86_HOST with echoToTerminal=true,
        // output is already streamed. Only print if it ran via another path.
        if (ev.engine === 'linux-v86') return;
        term.write(`\r\n\x1b[38;5;111m[agent]\x1b[0m $ ${ev.command}\r\n`);
        if (ev.output.trim()) {
          term.write(`${normalizeCrLf(ev.output.trim())}\r\n`);
        }
        term.write('/workspace # ');
      },
      clear: () => {
        recentOutputRef.current = '';
        term.clear();
        term.focus();
      },
      reset: () => {
        recentOutputRef.current = '';
        term.reset();
        term.writeln('\x1b[38;5;244m[linux] Rebooting Linux 6.18.7 VM from snapshot...\x1b[0m');
        void GLOBAL_LINUX_V86_HOST.reboot().catch((err) => {
          const msg = err instanceof Error ? err.message : String(err);
          term.writeln(`\r\n\x1b[38;5;203m[linux boot error] ${msg}\x1b[0m`);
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
      if (fitRafId) cancelAnimationFrame(fitRafId);
      observer.disconnect();
      unsubOutput();
      linkDisposable.dispose();
      unsubWs();
      dataDisposable.dispose();
      term.dispose();
      termRef.current = null;
      fitRef.current = null;
    };
  }, [onRegisterActions]);

  // Boot fast Linux 6.18.7 snapshot on first open
  useEffect(() => {
    if (!open) return;
    if (GLOBAL_LINUX_V86_HOST.getStatus().state === 'idle') {
      void GLOBAL_LINUX_V86_HOST.ensureBooted().catch((err) => {
        const msg = err instanceof Error ? err.message : String(err);
        termRef.current?.writeln(`\r\n\x1b[38;5;203m[linux boot error] ${msg}\x1b[0m`);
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
  }, [open, heightTrigger]);

  return (
    <div
      className="relative h-full w-full"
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

export function WorkspaceTerminalDrawer({
  open,
  onClose,
  onWorkspaceMayHaveChanged,
  queuedCommand,
  onConsumeQueuedCommand,
  agentExecMirror,
  workspacePaths = [],
  onJumpToFileLine,
  onAskAgentToFixError,
}: WorkspaceTerminalDrawerProps) {
  const [linuxStatus, setLinuxStatus] = useState<LinuxVmStatus>(() =>
    GLOBAL_LINUX_V86_HOST.getStatus()
  );
  const [pyodideStatus, setPyodideStatus] = useState<PyodideStatus>(() =>
    GLOBAL_PYODIDE_HOST.getStatus()
  );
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
  const [lastTerminalError, setLastTerminalError] = useState<
    (TerminalErrorBlock & { command?: string }) | null
  >(null);
  const [copiedTermOut, setCopiedTermOut] = useState(false);

  const lastMirroredIdRef = useRef<number>(0);
  const actionsRef = useRef<LinuxPaneActions | null>(null);

  // Warm-prefetch the gzipped Linux 6.18.7 RAM snapshot immediately on app load
  // so opening Terminal restores Linux in ~1 second.
  useEffect(() => {
    GLOBAL_LINUX_V86_HOST.preloadSnapshot();
  }, []);

  useEffect(() => {
    if (open) setHasEverOpened(true);
  }, [open]);

  useEffect(() => {
    const unsubLinux = GLOBAL_LINUX_V86_HOST.subscribeStatus(setLinuxStatus);
    const unsubPy = GLOBAL_PYODIDE_HOST.subscribeStatus(setPyodideStatus);
    const unsubStitch = GLOBAL_STITCH_BRIDGE.subscribe(setStitchStatus);
    const unsubRouter = GLOBAL_VM_ROUTER.subscribe(() => {
      setNetworkConfig(GLOBAL_VM_ROUTER.getNetworkConfig());
    });
    return () => {
      unsubLinux();
      unsubPy();
      unsubStitch();
      unsubRouter();
    };
  }, []);

  useEffect(() => {
    if (!showNetworkPopover) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setShowNetworkPopover(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [showNetworkPopover]);

  const registerActions = useCallback((actions: LinuxPaneActions | null) => {
    actionsRef.current = actions;
  }, []);

  // Mirror AI agent exec runs into the terminal pane when not already echoed
  useEffect(() => {
    if (!agentExecMirror || agentExecMirror.id === lastMirroredIdRef.current) return;
    lastMirroredIdRef.current = agentExecMirror.id;
    actionsRef.current?.mirrorAgentExec(agentExecMirror);
    if (agentExecMirror.exitCode !== 0) {
      const detected = detectTerminalErrorBlock(
        agentExecMirror.output.split('\n').slice(-24),
        workspacePaths
      );
      setLastTerminalError(
        detected
          ? { ...detected, command: agentExecMirror.command }
          : {
              summary: `Command exited with code ${agentExecMirror.exitCode}: ${agentExecMirror.command}`,
              snippet: agentExecMirror.output.trim().slice(-1200) || agentExecMirror.command,
              command: agentExecMirror.command,
            }
      );
    } else {
      setLastTerminalError(null);
    }
  }, [agentExecMirror, workspacePaths]);

  // Execute external queued "Run in Terminal" commands
  useEffect(() => {
    if (!open || !queuedCommand) return;
    const cmd = queuedCommand.command.trim();
    if (!cmd) {
      onConsumeQueuedCommand?.();
      return;
    }
    const timer = window.setTimeout(() => {
      if (actionsRef.current) {
        actionsRef.current.sendCommand(cmd);
        onConsumeQueuedCommand?.();
      }
    }, 80);
    return () => window.clearTimeout(timer);
  }, [onConsumeQueuedCommand, open, queuedCommand]);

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
  const activeModeMeta = describeNetworkMode(networkConfig.mode);
  const pyShortVersion = pyodideStatus.version
    ? pyodideStatus.version.split('.').slice(0, 2).join('.')
    : '3.12';

  const statusText =
    linuxStatus.state === 'booting'
      ? 'restoring linux 6.18.7...'
      : linuxStatus.state === 'error'
        ? 'boot error'
        : linuxStatus.state === 'online'
          ? pyodideStatus.state === 'loading'
            ? 'Linux 6.18.7 · loading python...'
            : pyodideStatus.state === 'online'
              ? `Linux 6.18.7 · py ${pyShortVersion} · 9p synced`
              : 'Linux 6.18.7 · 9p synced'
          : 'Linux 6.18.7';

  const statusDotClass =
    linuxStatus.state === 'online'
      ? pyodideStatus.state === 'loading'
        ? 'bg-[#FBBF24] animate-pulse'
        : 'bg-[#4ADE80]'
      : linuxStatus.state === 'booting'
        ? 'bg-[#FBBF24] animate-pulse'
        : linuxStatus.state === 'error'
          ? 'bg-[#F87171]'
          : 'bg-[#64748B]';

  return (
    <section
      aria-label="Client-Side Browser Linux Terminal"
      data-testid="workspace-terminal-drawer"
      data-active-engine="linux-v86"
      data-linux-state={linuxStatus.state}
      data-linux-boot-mode={linuxStatus.bootMode ?? ''}
      data-linux-boot-ms={linuxStatus.bootTimeMs ?? ''}
      data-pyodide-state={pyodideStatus.state}
      data-network-mode={networkConfig.mode}
      className={`${
        open ? 'flex' : 'hidden'
      } relative shrink-0 flex-col border-t border-white/[0.07] bg-[#080A0F]`}
      style={{ height: `${drawerHeightPx}px` }}
    >
      {/* Top Drag-Resize Handle */}
      <div
        role="separator"
        aria-orientation="horizontal"
        title="Drag to resize terminal"
        onMouseDown={handleStartDragResize}
        className="h-1 w-full shrink-0 cursor-row-resize bg-transparent transition-colors hover:bg-[#38BDF8]/50"
      />

      {/* Single Fast Linux 6.18.7 Terminal Header */}
      <div className="flex h-9 shrink-0 items-center justify-between gap-2 border-b border-white/[0.06] bg-[#0B0E15]/90 px-3 text-[11px] backdrop-blur-xl">
        <div className="flex min-w-0 items-center gap-2">
          <button
            type="button"
            onClick={onClose}
            aria-label="Close terminal panel"
            title="Hide terminal (Ctrl+`)"
            className="rounded-md p-0.5 text-[#7D8596] transition-colors hover:bg-white/[0.07] hover:text-white"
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
            title="Full Linux 6.18.7 + Python 3.12 + pip + cc/gcc + git + jq + curl running 100% inside your browser tab"
          >
            <span className={`h-1.5 w-1.5 rounded-full ${statusDotClass}`} />
            <span>{statusText}</span>
          </span>
          <div className="hidden items-center gap-1 pl-1 lg:flex">
            {(['ls -la', 'python3 --version', 'git status'] as const).map((cmd) => (
              <button
                key={cmd}
                type="button"
                onClick={() => actionsRef.current?.sendCommand(cmd)}
                title={`Run ${cmd}`}
                className="rounded-md border border-white/[0.08] bg-white/[0.03] px-1.5 py-0.5 font-mono text-[10px] text-[#A9B8D6] transition-colors hover:border-[#38BDF8]/40 hover:text-white cursor-pointer"
              >
                {cmd}
              </button>
            ))}
          </div>
        </div>

        {/* Right Controls: Error Fix Pill + Copy Output + Zero-Backend Network Picker + Reboot / Clear / Expand */}
        <div className="flex shrink-0 items-center gap-1.5">
          {agentExecMirror?.output && (
            <button
              type="button"
              onClick={() => {
                navigator.clipboard?.writeText(agentExecMirror.output).catch(() => {});
                setCopiedTermOut(true);
                window.setTimeout(() => setCopiedTermOut(false), 1500);
              }}
              title="Copy latest terminal command output"
              className="hidden items-center gap-1 rounded border border-white/[0.08] bg-white/[0.03] px-2 py-0.5 text-[10.5px] text-[#A9B8D6] transition-colors hover:text-white sm:inline-flex cursor-pointer"
            >
              {copiedTermOut ? (
                <Check className="h-3 w-3 text-[#34D399]" />
              ) : (
                <Copy className="h-3 w-3" />
              )}
              <span>{copiedTermOut ? 'Copied' : 'Copy'}</span>
            </button>
          )}
          {lastTerminalError && onAskAgentToFixError && (
            <div
              data-testid="terminal-error-pill"
              className="flex items-center gap-1 rounded-lg border border-rose-500/35 bg-rose-500/12 px-2 py-0.5 text-[10.5px] text-[#FECACA]"
            >
              <AlertCircle className="h-3 w-3 shrink-0 text-rose-400" />
              {lastTerminalError.filePath && lastTerminalError.line && onJumpToFileLine && (
                <button
                  type="button"
                  onClick={() =>
                    onJumpToFileLine(lastTerminalError.filePath!, lastTerminalError.line!)
                  }
                  title={`Open ${lastTerminalError.filePath}:${lastTerminalError.line}`}
                  className="hidden font-mono text-[10px] text-[#93C5FD] underline decoration-[#93C5FD]/40 hover:text-white md:inline cursor-pointer"
                >
                  {lastTerminalError.filePath.split('/').pop()}:{lastTerminalError.line}
                </button>
              )}
              <button
                type="button"
                data-testid="terminal-ask-fix-btn"
                onClick={() =>
                  onAskAgentToFixError({
                    command: lastTerminalError.command,
                    errorSnippet: lastTerminalError.snippet,
                    filePath: lastTerminalError.filePath,
                    line: lastTerminalError.line,
                  })
                }
                className="flex items-center gap-1 font-medium text-[#7DD3FC] hover:text-white cursor-pointer"
              >
                <Sparkles className="h-3 w-3" />
                <span>Ask Agent to Fix</span>
              </button>
              <button
                type="button"
                onClick={() => setLastTerminalError(null)}
                aria-label="Dismiss error indicator"
                className="ml-0.5 rounded text-[#A6B0C4] hover:text-white cursor-pointer"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          )}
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
            onClick={() => {
              setLastTerminalError(null);
              actionsRef.current?.reset();
            }}
            title="Reboot Linux 6.18.7 VM"
            aria-label="Reboot Linux VM"
            className="rounded p-1 text-[#7D8596] transition-colors hover:bg-[#171C28] hover:text-white"
          >
            <RotateCcw className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => {
              setLastTerminalError(null);
              actionsRef.current?.clear();
            }}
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

      {/* Zero-Backend Browser Networking Configuration Popover */}
      {showNetworkPopover && (
        <div
          role="dialog"
          aria-label="Browser VM Networking"
          className="studio-popover-in absolute bottom-full right-3 z-40 mb-1.5 max-h-[75vh] w-[356px] max-w-[calc(100vw-24px)] overflow-y-auto rounded-2xl border border-white/[0.09] bg-[#0B0E15]/90 p-3 text-[11px] text-[#CBD5E1] shadow-[inset_0_1px_0_rgba(255,255,255,0.07),0_24px_64px_rgba(0,0,0,0.68)] backdrop-blur-2xl"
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

      {/* Single Full Linux 6.18.7 xterm.js PTY Viewport */}
      <div className="min-h-0 flex-1 overflow-hidden bg-[#080A0F]">
        <LinuxV86Pane
          open={open}
          heightTrigger={heightTrigger}
          workspacePaths={workspacePaths}
          onJumpToFileLine={onJumpToFileLine}
          onDetectedError={setLastTerminalError}
          onWorkspaceMayHaveChanged={onWorkspaceMayHaveChanged}
          onRegisterActions={registerActions}
        />
      </div>
    </section>
  );
}
