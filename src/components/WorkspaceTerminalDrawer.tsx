import { useCallback, useEffect, useRef, useState } from 'react';
import { Terminal as XTerm } from '@xterm/xterm';
import { FitAddon } from '@xterm/addon-fit';
import '@xterm/xterm/css/xterm.css';
import {
  Cpu,
  Database,
  Maximize2,
  Minimize2,
  Plus,
  RotateCcw,
  Terminal,
  Trash2,
  X,
} from 'lucide-react';
import { GLOBAL_BROWSER_FS } from '../engine/browserIndexedDbFs';
import { GLOBAL_WASM_SHELL } from '../engine/wasmBrowserShell';

export interface QueuedTerminalCommand {
  readonly id: number;
  readonly command: string;
}

export interface AgentTerminalMirrorEvent {
  readonly id: number;
  readonly command: string;
  readonly cwd: string;
  readonly output: string;
  readonly exitCode: number;
}

interface WorkspaceTerminalDrawerProps {
  open: boolean;
  onClose: () => void;
  onWorkspaceMayHaveChanged?: () => void;
  queuedCommand?: QueuedTerminalCommand | null;
  onConsumeQueuedCommand?: () => void;
  agentExecMirror?: AgentTerminalMirrorEvent | null;
}

interface TerminalTab {
  readonly id: string;
  readonly label: string;
}

const MAX_TABS = 5;

const XTERM_THEME = {
  background: '#080A0F',
  foreground: '#E2E8F0',
  cursor: '#60A5FA',
  cursorAccent: '#080A0F',
  selectionBackground: 'rgba(79, 139, 255, 0.32)',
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

function formatWasmPrompt(relCwd: string): string {
  const display =
    !relCwd || relCwd === '.' || relCwd === '/workspace'
      ? '~'
      : relCwd.startsWith('/')
        ? relCwd
        : `~/${relCwd.replace(/^\.\/+/, '')}`;
  return `\x1b[38;5;78muor@wasm\x1b[0m \x1b[38;5;111m${display}\x1b[0m $ `;
}

function normalizeXtermNewlines(text: string): string {
  return text.replace(/\r?\n/g, '\r\n');
}

interface WasmTabPaneProps {
  tabId: string;
  active: boolean;
  open: boolean;
  heightTrigger: number;
  onWorkspaceMayHaveChanged?: () => void;
  onRegisterActions: (
    tabId: string,
    actions: {
      sendCommand: (cmd: string) => void;
      mirrorAgentExec: (ev: AgentTerminalMirrorEvent) => void;
      clear: () => void;
      reset: () => void;
      focus: () => void;
      fit: () => void;
    } | null
  ) => void;
}

function WasmTabPane({
  tabId,
  active,
  open,
  heightTrigger,
  onWorkspaceMayHaveChanged,
  onRegisterActions,
}: WasmTabPaneProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const termRef = useRef<XTerm | null>(null);
  const fitRef = useRef<FitAddon | null>(null);
  const unmountedRef = useRef(false);
  const onWorkspaceRef = useRef(onWorkspaceMayHaveChanged);
  onWorkspaceRef.current = onWorkspaceMayHaveChanged;

  const cwdRef = useRef('.');
  const lineRef = useRef('');
  const cursorRef = useRef(0);
  const historyRef = useRef<string[]>([]);
  const historyIdxRef = useRef(-1);
  const runningRef = useRef(false);

  const writePrompt = useCallback((term: XTerm) => {
    term.write(formatWasmPrompt(cwdRef.current));
  }, []);

  const redrawLine = useCallback((term: XTerm, nextLine: string, nextCursor: number) => {
    const prevLine = lineRef.current;
    const prevCursor = cursorRef.current;
    // Move cursor back to start of input line, erase to end of line, rewrite, position cursor
    if (prevCursor > 0) {
      term.write(`\x1b[${prevCursor}D`);
    }
    term.write('\x1b[K');
    term.write(nextLine);
    const tail = nextLine.length - nextCursor;
    if (tail > 0) {
      term.write(`\x1b[${tail}D`);
    }
    lineRef.current = nextLine;
    cursorRef.current = nextCursor;
    void prevLine;
  }, []);

  const runWasmCommand = useCallback(
    async (term: XTerm, rawCommand: string) => {
      const cmd = rawCommand.trim();
      if (!cmd) {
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
        await GLOBAL_BROWSER_FS.hydrateFromIndexedDb();
        const result = await GLOBAL_WASM_SHELL.exec(cmd, { sessionId: tabId });
        if (unmountedRef.current) return;

        cwdRef.current = result.relCwd;

        if (result.cleared) {
          term.clear();
          writePrompt(term);
          return;
        }

        if (result.stdout) {
          term.write(normalizeXtermNewlines(result.stdout));
          if (!result.stdout.endsWith('\n')) term.write('\r\n');
        }
        if (result.stderr) {
          term.write(`\x1b[38;5;203m${normalizeXtermNewlines(result.stderr)}\x1b[0m`);
          if (!result.stderr.endsWith('\n')) term.write('\r\n');
        }
        onWorkspaceRef.current?.();
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        term.writeln(`\x1b[38;5;203m[wasm shell error: ${msg}]\x1b[0m`);
      } finally {
        runningRef.current = false;
        if (!unmountedRef.current) {
          writePrompt(term);
        }
      }
    },
    [tabId, writePrompt]
  );

  const handleTerminalData = useCallback(
    (term: XTerm, data: string) => {
      // Handle ANSI escape sequences (arrows, Home, End, Delete)
      if (data === '\x1b[A' || data === '\x1b[B') {
        if (runningRef.current) return;
        const hist = historyRef.current;
        if (hist.length === 0) return;
        let nextIdx = historyIdxRef.current;
        if (data === '\x1b[A') {
          nextIdx = nextIdx === -1 ? hist.length - 1 : Math.max(0, nextIdx - 1);
        } else {
          if (nextIdx === -1) return;
          nextIdx = nextIdx >= hist.length - 1 ? -1 : nextIdx + 1;
        }
        historyIdxRef.current = nextIdx;
        const nextLine = nextIdx === -1 ? '' : hist[nextIdx];
        redrawLine(term, nextLine, nextLine.length);
        return;
      }

      if (data === '\x1b[D') {
        // Left arrow
        if (!runningRef.current && cursorRef.current > 0) {
          cursorRef.current -= 1;
          term.write('\x1b[D');
        }
        return;
      }
      if (data === '\x1b[C') {
        // Right arrow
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
        // Forward Delete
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
          // Ctrl+C
          lineRef.current = '';
          cursorRef.current = 0;
          term.write('^C\r\n');
          if (!runningRef.current) writePrompt(term);
          continue;
        }
        if (ch === '\x0c') {
          // Ctrl+L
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

        if (ch === '\x01') {
          // Ctrl+A (Home)
          if (cursorRef.current > 0) {
            term.write(`\x1b[${cursorRef.current}D`);
            cursorRef.current = 0;
          }
          continue;
        }
        if (ch === '\x05') {
          // Ctrl+E (End)
          if (cursorRef.current < lineRef.current.length) {
            term.write(`\x1b[${lineRef.current.length - cursorRef.current}C`);
            cursorRef.current = lineRef.current.length;
          }
          continue;
        }
        if (ch === '\x15') {
          // Ctrl+U clear input line
          redrawLine(term, '', 0);
          continue;
        }
        if (ch === '\x0b') {
          // Ctrl+K kill to end of line
          redrawLine(term, lineRef.current.slice(0, cursorRef.current), cursorRef.current);
          continue;
        }
        if (ch === '\r' || ch === '\n') {
          const line = lineRef.current;
          lineRef.current = '';
          cursorRef.current = 0;
          term.write('\r\n');
          void runWasmCommand(term, line);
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
        if (ch === '\t') {
          const snapshotLine = lineRef.current;
          const res = GLOBAL_WASM_SHELL.complete(snapshotLine, cursorRef.current, tabId);
          if (res.matches.length === 0) continue;
          const start = Math.max(0, res.replaceStart);
          const replacement =
            res.matches.length === 1
              ? res.matches[0].value
              : res.commonPrefix || snapshotLine.slice(start, cursorRef.current);
          const before = snapshotLine.slice(0, start);
          const after = snapshotLine.slice(cursorRef.current);
          const updated = `${before}${replacement}${after}`;
          const nextCursor = before.length + replacement.length;
          if (updated !== snapshotLine) {
            redrawLine(term, updated, nextCursor);
          } else if (res.matches.length > 1) {
            term.write('\r\n');
            term.writeln(res.matches.slice(0, 24).map((m) => m.display).join('  '));
            writePrompt(term);
            term.write(lineRef.current);
            const tail = lineRef.current.length - cursorRef.current;
            if (tail > 0) term.write(`\x1b[${tail}D`);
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
    [redrawLine, runWasmCommand, tabId, writePrompt]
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
      cursorStyle: 'bar',
      scrollback: 3000,
      allowProposedApi: false,
      theme: XTERM_THEME,
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(el);
    termRef.current = term;
    fitRef.current = fit;

    // Allow global Ctrl+` shortcut to bubble up to toggle the terminal drawer
    term.attachCustomKeyEventHandler((ev) => {
      if (ev.ctrlKey && !ev.metaKey && !ev.altKey && (ev.key === '`' || ev.code === 'Backquote')) {
        return false;
      }
      return true;
    });

    const dataDisposable = term.onData((data) => {
      handleTerminalData(term, data);
    });

    try {
      fit.fit();
    } catch {
      // ignore initial hidden fit
    }

    const session = GLOBAL_WASM_SHELL.getOrCreateSession(tabId);
    cwdRef.current = GLOBAL_WASM_SHELL.getRelativeCwd(session.cwd);
    const storageLabel = GLOBAL_BROWSER_FS.isIndexedDbBacked()
      ? 'IndexedDB + In-Memory VFS'
      : 'In-Memory VFS';
    term.writeln(
      `\x1b[38;5;244m[Client-Side WebAssembly Shell · QuickJS-Wasm + WASI Preview 1 · ${storageLabel} · 0 Server Shells]\x1b[0m`
    );
    term.writeln(
      `\x1b[38;5;244m[Type 'help', 'ls', 'node -e "console.log(6*7)"', or 'wasm --self-test']\x1b[0m`
    );
    writePrompt(term);

    const observer = new ResizeObserver(() => {
      if (!el.offsetWidth || !el.offsetHeight) return;
      try {
        fit.fit();
      } catch {
        // ignore
      }
    });
    observer.observe(el);

    onRegisterActions(tabId, {
      sendCommand: (cmd: string) => {
        const clean = cmd.trim();
        if (!clean || runningRef.current) return;
        redrawLine(term, clean, clean.length);
        lineRef.current = '';
        cursorRef.current = 0;
        term.write('\r\n');
        void runWasmCommand(term, clean);
        term.focus();
      },
      clear: () => {
        term.clear();
        if (!runningRef.current) {
          writePrompt(term);
          term.write(lineRef.current);
          const tail = lineRef.current.length - cursorRef.current;
          if (tail > 0) term.write(`\x1b[${tail}D`);
        }
        term.focus();
      },
      mirrorAgentExec: (ev: AgentTerminalMirrorEvent) => {
        if (ev.cwd) {
          cwdRef.current = ev.cwd;
        }
        const cwdLabel = !ev.cwd || ev.cwd === '.' ? '~' : `~/${ev.cwd.replace(/^\.\/+/, '')}`;
        term.write(`\r\n\x1b[38;5;111m[agent wasm ${cwdLabel}]\x1b[0m $ ${ev.command}\r\n`);
        if (ev.output.trim()) {
          term.write(`${normalizeXtermNewlines(ev.output.trim())}\r\n`);
        }
        if (ev.exitCode !== 0) {
          term.write(`\x1b[38;5;203m[exit ${ev.exitCode}]\x1b[0m\r\n`);
        }
        writePrompt(term);
        if (lineRef.current) {
          term.write(lineRef.current);
        }
      },
      reset: () => {
        GLOBAL_WASM_SHELL.resetSession(tabId);
        cwdRef.current = '.';
        lineRef.current = '';
        cursorRef.current = 0;
        historyIdxRef.current = -1;
        term.reset();
        term.writeln('\x1b[38;5;244m[Wasm shell session reset — IndexedDB workspace preserved]\x1b[0m');
        writePrompt(term);
        term.focus();
      },
      focus: () => {
        term.focus();
      },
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
      onRegisterActions(tabId, null);
      observer.disconnect();
      dataDisposable.dispose();
      term.dispose();
      termRef.current = null;
      fitRef.current = null;
    };
  }, [handleTerminalData, onRegisterActions, redrawLine, runWasmCommand, tabId, writePrompt]);

  useEffect(() => {
    if (!open || !active) return;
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
      data-testid={active ? 'wasm-terminal-active-pane' : undefined}
      data-wasm-runtime="quickjs-wasi"
    >
      <div
        ref={containerRef}
        className="h-full w-full px-2.5 py-2"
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
  const [tabs, setTabs] = useState<TerminalTab[]>([{ id: 'wasm-1', label: 'wasm-sh' }]);
  const [activeTabId, setActiveTabId] = useState<string>('wasm-1');
  const [expanded, setExpanded] = useState(false);
  const [customHeight, setCustomHeight] = useState<number | null>(null);
  const [heightTrigger, setHeightTrigger] = useState(0);
  const [hasEverOpened, setHasEverOpened] = useState(open);

  const tabCounterRef = useRef(1);
  const lastMirroredIdRef = useRef<number>(0);
  const actionsByTabRef = useRef<
    Record<
      string,
      {
        sendCommand: (cmd: string) => void;
        mirrorAgentExec: (ev: AgentTerminalMirrorEvent) => void;
        clear: () => void;
        reset: () => void;
        focus: () => void;
        fit: () => void;
      }
    >
  >({});

  useEffect(() => {
    if (open) setHasEverOpened(true);
  }, [open]);

  // Mirror AI agent shell runs directly into the active client-side Wasm terminal tab
  useEffect(() => {
    if (!agentExecMirror || agentExecMirror.id === lastMirroredIdRef.current) return;
    lastMirroredIdRef.current = agentExecMirror.id;
    const actions = actionsByTabRef.current['wasm-1'] ?? actionsByTabRef.current[activeTabId];
    if (actions) {
      actions.mirrorAgentExec(agentExecMirror);
    }
  }, [activeTabId, agentExecMirror]);

  const registerTabActions = useCallback(
    (
      tabId: string,
      actions: {
        sendCommand: (cmd: string) => void;
        mirrorAgentExec: (ev: AgentTerminalMirrorEvent) => void;
        clear: () => void;
        reset: () => void;
        focus: () => void;
        fit: () => void;
      } | null
    ) => {
      if (actions) {
        actionsByTabRef.current[tabId] = actions;
      } else {
        delete actionsByTabRef.current[tabId];
      }
    },
    []
  );

  // Execute external "Run in Terminal" commands directly inside the active client-side Wasm tab
  useEffect(() => {
    if (!open || !queuedCommand) return;
    const cmd = queuedCommand.command.trim();
    if (!cmd) {
      onConsumeQueuedCommand?.();
      return;
    }
    const timer = window.setTimeout(() => {
      const actions = actionsByTabRef.current[activeTabId];
      if (actions) {
        actions.sendCommand(cmd);
        onConsumeQueuedCommand?.();
      }
    }, 60);
    return () => window.clearTimeout(timer);
  }, [activeTabId, onConsumeQueuedCommand, open, queuedCommand]);

  const handleAddTab = () => {
    if (tabs.length >= MAX_TABS) return;
    tabCounterRef.current += 1;
    const idx = tabCounterRef.current;
    const next: TerminalTab = { id: `wasm-${idx}`, label: `wasm-sh ${idx}` };
    setTabs((prev) => [...prev, next]);
    setActiveTabId(next.id);
  };

  const handleCloseTab = (tabId: string) => {
    if (tabs.length <= 1) {
      actionsByTabRef.current[tabId]?.reset();
      return;
    }
    setTabs((prev) => {
      const remaining = prev.filter((t) => t.id !== tabId);
      if (activeTabId === tabId && remaining.length > 0) {
        setActiveTabId(remaining[remaining.length - 1].id);
      }
      return remaining;
    });
  };

  const handleStartDragResize = (e: React.MouseEvent) => {
    e.preventDefault();
    const startY = e.clientY;
    const startH = customHeight ?? (expanded ? 420 : 260);
    const onMove = (ev: MouseEvent) => {
      const delta = startY - ev.clientY;
      const nextH = Math.max(160, Math.min(window.innerHeight - 160, startH + delta));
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

  const drawerHeightPx = customHeight ?? (expanded ? 430 : 268);

  return (
    <section
      aria-label="Client-Side WebAssembly Terminal"
      data-testid="workspace-terminal-drawer"
      className={`${
        open ? 'flex' : 'hidden'
      } shrink-0 flex-col border-t border-[#1F2430] bg-[#080A0F]`}
      style={{ height: `${drawerHeightPx}px` }}
    >
      {/* Top Drag-Resize Handle */}
      <div
        role="separator"
        aria-orientation="horizontal"
        title="Drag to resize terminal"
        onMouseDown={handleStartDragResize}
        className="h-1 w-full shrink-0 cursor-row-resize bg-transparent transition-colors hover:bg-[#4F8BFF]/50"
      />

      {/* Multi-Tab Client-Side WebAssembly Shell Titlebar */}
      <div className="flex h-8 shrink-0 items-center justify-between gap-2 border-b border-[#191E2A] bg-[#0D1017] px-2.5 text-[11px]">
        <div className="flex min-w-0 items-center gap-1.5 overflow-x-auto">
          {tabs.map((tab) => {
            const isActive = tab.id === activeTabId;
            return (
              <div
                key={tab.id}
                className={`group flex shrink-0 items-center gap-1 rounded border px-2 py-0.5 font-mono text-[10.5px] transition-colors ${
                  isActive
                    ? 'border-[#2D3852] bg-[#151C2C] text-[#E6ECF8]'
                    : 'border-transparent bg-transparent text-[#7D8596] hover:bg-[#131722] hover:text-[#CBD5E1]'
                }`}
              >
                <button
                  type="button"
                  onClick={() => setActiveTabId(tab.id)}
                  className="flex items-center gap-1"
                >
                  <Terminal
                    className={`h-3 w-3 ${isActive ? 'text-[#4ADE80]' : 'text-[#64748B]'}`}
                  />
                  <span>{tab.label}</span>
                </button>
                {tabs.length > 1 && (
                  <button
                    type="button"
                    aria-label={`Close ${tab.label}`}
                    onClick={() => handleCloseTab(tab.id)}
                    className="ml-0.5 rounded p-0.5 text-[#64748B] opacity-70 hover:bg-[#232B3E] hover:text-white hover:opacity-100"
                  >
                    <X className="h-2.5 w-2.5" />
                  </button>
                )}
              </div>
            );
          })}

          {tabs.length < MAX_TABS && (
            <button
              type="button"
              data-testid="terminal-new-tab"
              onClick={handleAddTab}
              title="New client-side Wasm shell tab"
              className="flex h-5 w-5 shrink-0 items-center justify-center rounded text-[#7D8596] transition-colors hover:bg-[#171C28] hover:text-white"
            >
              <Plus className="h-3 w-3" />
            </button>
          )}

          <span className="hidden items-center gap-1.5 truncate font-mono text-[10px] text-[#7D8596] md:inline-flex">
            <span>·</span>
            <Cpu className="h-2.5 w-2.5 text-[#60A5FA]" />
            <span>QuickJS-Wasm + WASI</span>
            <span>·</span>
            <Database className="h-2.5 w-2.5 text-[#4ADE80]" />
            <span>IndexedDB VFS · Local Browser Only</span>
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            onClick={() => actionsByTabRef.current[activeTabId]?.reset()}
            title="Reset shell session"
            aria-label="Reset shell session"
            className="rounded p-1 text-[#7D8596] transition-colors hover:bg-[#171C28] hover:text-white"
          >
            <RotateCcw className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => actionsByTabRef.current[activeTabId]?.clear()}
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
          <button
            type="button"
            onClick={onClose}
            title="Hide terminal (Ctrl+`)"
            aria-label="Hide terminal"
            className="rounded p-1 text-[#7D8596] transition-colors hover:bg-[#171C28] hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Live Interactive xterm.js Client-Side WebAssembly Viewport */}
      <div className="min-h-0 flex-1 overflow-hidden bg-[#080A0F]">
        {tabs.map((tab) => (
          <WasmTabPane
            key={tab.id}
            tabId={tab.id}
            active={tab.id === activeTabId}
            open={open}
            heightTrigger={heightTrigger}
            onWorkspaceMayHaveChanged={onWorkspaceMayHaveChanged}
            onRegisterActions={registerTabActions}
          />
        ))}
      </div>
    </section>
  );
}
