import { useCallback, useEffect, useRef, useState } from 'react';
import { Terminal as XTerm } from '@xterm/xterm';
import { FitAddon } from '@xterm/addon-fit';
import '@xterm/xterm/css/xterm.css';
import {
  Globe,
  Maximize2,
  Minimize2,
  Plus,
  RotateCcw,
  Terminal,
  Trash2,
  X,
} from 'lucide-react';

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

interface MiniLinuxInfo {
  readonly os: string;
  readonly kernel: string;
  readonly arch: string;
  readonly shell: string;
  readonly nodeVersion: string | null;
  readonly npmVersion: string | null;
  readonly pythonVersion: string | null;
  readonly gitVersion: string | null;
  readonly curlAvailable: boolean;
  readonly internetEnabled: boolean;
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

function buildPtyWsUrl(sessionId: string, cols: number, rows: number): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/api/linux/pty?sessionId=${encodeURIComponent(sessionId)}&cols=${cols}&rows=${rows}`;
}

function formatHttpPrompt(relCwd: string): string {
  const display = !relCwd || relCwd === '.' ? '~' : `~/${relCwd.replace(/^\.\/+/, '')}`;
  return `\x1b[38;5;78muor@linux\x1b[0m \x1b[38;5;111m${display}\x1b[0m $ `;
}

function normalizeXtermNewlines(text: string): string {
  return text.replace(/\r?\n/g, '\r\n');
}

type TerminalConnStatus = 'connecting' | 'connected' | 'http-fallback' | 'disconnected';

interface PtyTabPaneProps {
  tabId: string;
  active: boolean;
  open: boolean;
  heightTrigger: number;
  onWorkspaceMayHaveChanged?: () => void;
  onTransportChange?: (tabId: string, mode: 'pty' | 'http') => void;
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

function PtyTabPane({
  tabId,
  active,
  open,
  heightTrigger,
  onWorkspaceMayHaveChanged,
  onTransportChange,
  onRegisterActions,
}: PtyTabPaneProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const termRef = useRef<XTerm | null>(null);
  const fitRef = useRef<FitAddon | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const wsReadyRef = useRef(false);
  const modeRef = useRef<'ws' | 'http'>('ws');
  const unmountedRef = useRef(false);
  const pendingWritesRef = useRef<string[]>([]);
  const onWorkspaceRef = useRef(onWorkspaceMayHaveChanged);
  onWorkspaceRef.current = onWorkspaceMayHaveChanged;
  const onTransportRef = useRef(onTransportChange);
  onTransportRef.current = onTransportChange;

  // HTTP SSE fallback interactive shell state
  const httpCwdRef = useRef('.');
  const httpLineRef = useRef('');
  const httpHistoryRef = useRef<string[]>([]);
  const httpHistoryIdxRef = useRef(-1);
  const httpRunningRef = useRef(false);
  const httpAbortRef = useRef<AbortController | null>(null);
  const httpFallbackInFlightRef = useRef(false);

  const [connStatus, setConnStatus] = useState<TerminalConnStatus>('connecting');
  const [disconnectReason, setDisconnectReason] = useState<string>('PTY disconnected');

  const writeHttpPrompt = useCallback((term: XTerm) => {
    term.write(formatHttpPrompt(httpCwdRef.current));
  }, []);

  const runHttpCommand = useCallback(
    async (term: XTerm, rawCommand: string) => {
      const cmd = rawCommand.trim();
      if (!cmd) {
        writeHttpPrompt(term);
        return;
      }
      if (cmd === 'clear') {
        term.clear();
        writeHttpPrompt(term);
        return;
      }

      if (httpHistoryRef.current[httpHistoryRef.current.length - 1] !== cmd) {
        httpHistoryRef.current.push(cmd);
        if (httpHistoryRef.current.length > 200) httpHistoryRef.current.shift();
      }
      httpHistoryIdxRef.current = -1;
      httpRunningRef.current = true;

      const controller = new AbortController();
      httpAbortRef.current = controller;

      let wroteAny = false;
      let endedWithNewline = true;
      try {
        const resp = await fetch('/api/linux/exec-stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            command: cmd,
            cwd: httpCwdRef.current,
            sessionId: tabId,
          }),
          signal: controller.signal,
        });

        if (!resp.ok || !resp.body) {
          let errMsg = `HTTP ${resp.status}`;
          try {
            const j = (await resp.json()) as { error?: string };
            if (j?.error) errMsg = j.error;
          } catch {
            // ignore non-json error body
          }
          term.writeln(`\x1b[38;5;203m[shell error: ${errMsg}]\x1b[0m`);
          return;
        }

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let sseBuf = '';
        let currentEvent = 'message';

        const dispatchSseBlock = (block: string) => {
          const lines = block.split('\n');
          let evName = currentEvent;
          const dataLines: string[] = [];
          for (const line of lines) {
            if (line.startsWith('event:')) {
              evName = line.slice(6).trim();
            } else if (line.startsWith('data:')) {
              dataLines.push(line.slice(5).trimStart());
            }
          }
          if (dataLines.length === 0) return;
          try {
            const payload = JSON.parse(dataLines.join('\n')) as {
              chunk?: string;
              cwd?: string;
              exitCode?: number;
            };
            if ((evName === 'stdout' || evName === 'stderr') && typeof payload.chunk === 'string') {
              wroteAny = true;
              endedWithNewline = payload.chunk.endsWith('\n');
              term.write(normalizeXtermNewlines(payload.chunk));
            } else if (evName === 'done' && typeof payload.cwd === 'string') {
              httpCwdRef.current = payload.cwd;
            }
          } catch {
            // Ignore malformed SSE frame
          }
          currentEvent = 'message';
        };

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          sseBuf += decoder.decode(value, { stream: true });
          let sep = sseBuf.indexOf('\n\n');
          while (sep !== -1) {
            const block = sseBuf.slice(0, sep);
            sseBuf = sseBuf.slice(sep + 2);
            if (block.trim()) dispatchSseBlock(block);
            sep = sseBuf.indexOf('\n\n');
          }
        }
        if (sseBuf.trim()) dispatchSseBlock(sseBuf);
        if (wroteAny && !endedWithNewline) {
          term.write('\r\n');
        }
        onWorkspaceRef.current?.();
      } catch (err) {
        if (controller.signal.aborted) {
          term.write('^C\r\n');
        } else {
          const msg = err instanceof Error ? err.message : 'Request failed';
          term.writeln(`\x1b[38;5;203m[connection error: ${msg}]\x1b[0m`);
        }
      } finally {
        httpRunningRef.current = false;
        if (httpAbortRef.current === controller) {
          httpAbortRef.current = null;
        }
        if (!unmountedRef.current) {
          writeHttpPrompt(term);
        }
      }
    },
    [tabId, writeHttpPrompt]
  );

  const handleHttpData = useCallback(
    (term: XTerm, data: string) => {
      // Handle ANSI escape sequences (arrow up/down history)
      if (data === '\x1b[A' || data === '\x1b[B') {
        if (httpRunningRef.current) return;
        const hist = httpHistoryRef.current;
        if (hist.length === 0) return;
        let nextIdx = httpHistoryIdxRef.current;
        if (data === '\x1b[A') {
          nextIdx = nextIdx === -1 ? hist.length - 1 : Math.max(0, nextIdx - 1);
        } else {
          if (nextIdx === -1) return;
          nextIdx = nextIdx >= hist.length - 1 ? -1 : nextIdx + 1;
        }
        httpHistoryIdxRef.current = nextIdx;
        const nextLine = nextIdx === -1 ? '' : hist[nextIdx];
        // Erase currently typed characters cleanly
        const prevLen = httpLineRef.current.length;
        if (prevLen > 0) {
          term.write('\b \b'.repeat(prevLen));
        }
        httpLineRef.current = nextLine;
        term.write(nextLine);
        return;
      }

      if (data.startsWith('\x1b')) return;

      for (const ch of data) {
        if (ch === '\x03') {
          if (httpRunningRef.current) {
            httpAbortRef.current?.abort();
          } else {
            httpLineRef.current = '';
            term.write('^C\r\n');
            writeHttpPrompt(term);
          }
          continue;
        }
        if (ch === '\x0c') {
          if (!httpRunningRef.current) {
            term.clear();
            writeHttpPrompt(term);
            term.write(httpLineRef.current);
          }
          continue;
        }
        if (httpRunningRef.current) continue;

        if (ch === '\x15') {
          // Ctrl+U clear current input line
          if (httpLineRef.current.length > 0) {
            term.write('\b \b'.repeat(httpLineRef.current.length));
            httpLineRef.current = '';
          }
          continue;
        }
        if (ch === '\r' || ch === '\n') {
          const line = httpLineRef.current;
          httpLineRef.current = '';
          term.write('\r\n');
          void runHttpCommand(term, line);
          continue;
        }
        if (ch === '\x7f' || ch === '\b') {
          if (httpLineRef.current.length > 0) {
            httpLineRef.current = httpLineRef.current.slice(0, -1);
            term.write('\b \b');
          }
          continue;
        }
        if (ch === '\t') {
          const snapshotLine = httpLineRef.current;
          void fetch('/api/linux/complete', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              line: snapshotLine,
              cursorPos: snapshotLine.length,
              cwd: httpCwdRef.current,
            }),
          })
            .then((r) => (r.ok ? r.json() : null))
            .then(
              (
                res: {
                  replaceStart?: number;
                  commonPrefix?: string;
                  matches?: Array<{ value: string; display: string }>;
                } | null
              ) => {
                if (!res || !Array.isArray(res.matches) || res.matches.length === 0) return;
                if (httpLineRef.current !== snapshotLine || httpRunningRef.current) return;
                const start = Math.max(0, res.replaceStart ?? snapshotLine.length);
                const replacement =
                  res.matches.length === 1
                    ? res.matches[0].value
                    : res.commonPrefix || snapshotLine.slice(start);
                const updated = `${snapshotLine.slice(0, start)}${replacement}`;
                if (updated !== snapshotLine) {
                  term.write('\b \b'.repeat(snapshotLine.length));
                  httpLineRef.current = updated;
                  term.write(updated);
                } else if (res.matches.length > 1) {
                  term.write('\r\n');
                  term.writeln(res.matches.slice(0, 24).map((m) => m.display).join('  '));
                  writeHttpPrompt(term);
                  term.write(httpLineRef.current);
                }
              }
            )
            .catch(() => {});
          continue;
        }
        if (ch >= ' ') {
          httpLineRef.current += ch;
          term.write(ch);
        }
      }
    },
    [runHttpCommand, writeHttpPrompt]
  );

  const activateHttpFallback = useCallback(
    async (term: XTerm) => {
      if (httpFallbackInFlightRef.current || unmountedRef.current) return;
      httpFallbackInFlightRef.current = true;
      try {
        const resp = await fetch('/api/linux/info', {
          signal: AbortSignal.timeout(4000),
        });
        if (!resp.ok) {
          throw new Error(`HTTP ${resp.status}`);
        }
        const info = (await resp.json()) as { os?: string };
        if (!info || !info.os) {
          throw new Error('Unexpected response');
        }
        if (unmountedRef.current) return;

        modeRef.current = 'http';
        onTransportRef.current?.(tabId, 'http');
        setConnStatus('http-fallback');
        term.writeln(
          '\x1b[38;5;244m[Connected via HTTP streaming shell — WebSocket PTY unavailable on this host]\x1b[0m'
        );

        if (pendingWritesRef.current.length > 0) {
          const queued = pendingWritesRef.current.splice(0).join('');
          const firstCmd = queued.replace(/[\r\n]+$/, '').trim();
          if (firstCmd) {
            writeHttpPrompt(term);
            term.write(`${firstCmd}\r\n`);
            void runHttpCommand(term, firstCmd);
            return;
          }
        }
        writeHttpPrompt(term);
      } catch {
        if (unmountedRef.current) return;
        setDisconnectReason('Terminal backend unavailable (static host or server offline)');
        setConnStatus('disconnected');
      } finally {
        httpFallbackInFlightRef.current = false;
      }
    },
    [runHttpCommand, tabId, writeHttpPrompt]
  );

  const sendRaw = useCallback(
    (data: string) => {
      if (modeRef.current === 'http') {
        if (termRef.current) {
          handleHttpData(termRef.current, data);
        }
        return;
      }
      const ws = wsRef.current;
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'input', data }));
      } else {
        pendingWritesRef.current.push(data);
      }
    },
    [handleHttpData]
  );

  const connectWs = useCallback(
    (term: XTerm, fit: FitAddon) => {
      if (wsRef.current) {
        try {
          wsRef.current.close();
        } catch {
          // ignore
        }
      }
      modeRef.current = 'ws';
      wsReadyRef.current = false;
      setDisconnectReason('PTY disconnected');
      setConnStatus('connecting');
      const cols = Math.max(40, term.cols || 100);
      const rows = Math.max(8, term.rows || 18);
      let ws: WebSocket;
      try {
        ws = new WebSocket(buildPtyWsUrl(tabId, cols, rows));
      } catch {
        void activateHttpFallback(term);
        return;
      }
      wsRef.current = ws;

      const triggerFallbackIfNeverReady = () => {
        if (wsRef.current !== ws || unmountedRef.current) return;
        if (!wsReadyRef.current) {
          void activateHttpFallback(term);
        } else {
          setDisconnectReason('PTY disconnected');
          setConnStatus('disconnected');
        }
      };

      ws.onopen = () => {
        if (wsRef.current !== ws) return;
        try {
          fit.fit();
          ws.send(JSON.stringify({ type: 'resize', cols: term.cols, rows: term.rows }));
        } catch {
          // ignore
        }
      };

      ws.onmessage = (ev) => {
        if (wsRef.current !== ws) return;
        try {
          const msg = JSON.parse(String(ev.data)) as {
            type?: string;
            data?: string;
            code?: number;
          };
          if (msg.type === 'ready') {
            wsReadyRef.current = true;
            modeRef.current = 'ws';
            onTransportRef.current?.(tabId, 'pty');
            setConnStatus('connected');
            if (pendingWritesRef.current.length > 0) {
              const queued = pendingWritesRef.current.splice(0);
              for (const chunk of queued) {
                ws.send(JSON.stringify({ type: 'input', data: chunk }));
              }
            }
          } else if (msg.type === 'output' && typeof msg.data === 'string') {
            if (!wsReadyRef.current) {
              wsReadyRef.current = true;
              setConnStatus('connected');
            }
            term.write(msg.data);
          } else if (msg.type === 'fs_hint') {
            onWorkspaceRef.current?.();
          } else if (msg.type === 'exit') {
            term.writeln(
              `\r\n\x1b[38;5;244m[bash exited with code ${msg.code ?? 0} — click Reset to restart PTY]\x1b[0m`
            );
            setDisconnectReason('PTY session exited');
            setConnStatus('disconnected');
          }
        } catch {
          // ignore
        }
      };

      ws.onclose = () => {
        triggerFallbackIfNeverReady();
      };

      ws.onerror = () => {
        triggerFallbackIfNeverReady();
      };
    },
    [activateHttpFallback, tabId]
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
      sendRaw(data);
    });

    const resizeDisposable = term.onResize(({ cols, rows }) => {
      const ws = wsRef.current;
      if (modeRef.current === 'ws' && ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'resize', cols, rows }));
      }
    });

    try {
      fit.fit();
    } catch {
      // ignore initial hidden fit
    }

    connectWs(term, fit);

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
        if (!clean) return;
        if (modeRef.current === 'http') {
          if (httpRunningRef.current) return;
          httpLineRef.current = '';
          term.write(`${clean}\r\n`);
          void runHttpCommand(term, clean);
        } else {
          sendRaw(`${clean}\r`);
        }
        term.focus();
      },
      clear: () => {
        term.clear();
        if (modeRef.current === 'http' && !httpRunningRef.current) {
          writeHttpPrompt(term);
          term.write(httpLineRef.current);
        }
        term.focus();
      },
      mirrorAgentExec: (ev: AgentTerminalMirrorEvent) => {
        if (ev.cwd) {
          httpCwdRef.current = ev.cwd;
        }
        const cwdLabel = !ev.cwd || ev.cwd === '.' ? '~' : `~/${ev.cwd.replace(/^\.\/+/, '')}`;
        term.write(`\r\n\x1b[38;5;111m[agent ${cwdLabel}]\x1b[0m $ ${ev.command}\r\n`);
        if (ev.output.trim()) {
          term.write(`${normalizeXtermNewlines(ev.output.trim())}\r\n`);
        }
        if (ev.exitCode !== 0) {
          term.write(`\x1b[38;5;203m[exit ${ev.exitCode}]\x1b[0m\r\n`);
        }
        if (modeRef.current === 'http') {
          writeHttpPrompt(term);
        }
      },
      reset: () => {
        term.reset();
        if (modeRef.current === 'http') {
          httpAbortRef.current?.abort();
          httpCwdRef.current = '.';
          httpLineRef.current = '';
          void fetch('/api/linux/session/reset', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sessionId: tabId }),
          })
            .catch(() => {})
            .finally(() => {
              if (!unmountedRef.current) {
                writeHttpPrompt(term);
              }
            });
          term.focus();
          return;
        }
        const ws = wsRef.current;
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'reset' }));
        } else {
          connectWs(term, fit);
        }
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
      httpAbortRef.current?.abort();
      onRegisterActions(tabId, null);
      observer.disconnect();
      dataDisposable.dispose();
      resizeDisposable.dispose();
      if (wsRef.current) {
        try {
          wsRef.current.close();
        } catch {
          // ignore
        }
        wsRef.current = null;
      }
      term.dispose();
      termRef.current = null;
      fitRef.current = null;
    };
  }, [connectWs, onRegisterActions, runHttpCommand, sendRaw, tabId, writeHttpPrompt]);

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
      data-testid={active ? 'pty-active-pane' : undefined}
      data-pty-status={connStatus}
    >
      <div
        ref={containerRef}
        className="h-full w-full px-2.5 py-2"
        onClick={() => termRef.current?.focus()}
      />
      {connStatus === 'disconnected' && (
        <div className="pointer-events-auto absolute right-3 bottom-3 flex items-center gap-2 rounded-md border border-[#3B2A2E] bg-[#1A1216]/95 px-2.5 py-1 text-[11px] text-[#FCA5A5] shadow-md">
          <span>{disconnectReason}</span>
          <button
            type="button"
            onClick={() => {
              if (termRef.current && fitRef.current) {
                connectWs(termRef.current, fitRef.current);
              }
            }}
            className="rounded border border-[#3A4766] bg-[#162034] px-2 py-0.5 text-[10.5px] font-medium text-[#93C5FD] hover:text-white"
          >
            Reconnect
          </button>
        </div>
      )}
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
  const [tabs, setTabs] = useState<TerminalTab[]>([{ id: 'pty-1', label: 'bash' }]);
  const [activeTabId, setActiveTabId] = useState<string>('pty-1');
  const [transportByTab, setTransportByTab] = useState<Record<string, 'pty' | 'http'>>({});
  const [expanded, setExpanded] = useState(false);
  const [customHeight, setCustomHeight] = useState<number | null>(null);
  const [heightTrigger, setHeightTrigger] = useState(0);
  const [linuxInfo, setLinuxInfo] = useState<MiniLinuxInfo | null>(null);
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

  // Mirror agent linux_exec runs directly into the shared pty-1 terminal buffer
  useEffect(() => {
    if (!agentExecMirror || agentExecMirror.id === lastMirroredIdRef.current) return;
    lastMirroredIdRef.current = agentExecMirror.id;
    const actions = actionsByTabRef.current['pty-1'] ?? actionsByTabRef.current[activeTabId];
    if (actions) {
      actions.mirrorAgentExec(agentExecMirror);
    }
  }, [activeTabId, agentExecMirror]);

  useEffect(() => {
    if (!open || linuxInfo) return;
    fetch('/api/linux/info')
      .then((r) => (r.ok ? r.json() : null))
      .then((info: MiniLinuxInfo | null) => {
        if (info && info.os) setLinuxInfo(info);
      })
      .catch(() => {});
  }, [open, linuxInfo]);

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

  // Execute external "Run in Terminal" commands directly inside the active live PTY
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
    }, 90);
    return () => window.clearTimeout(timer);
  }, [activeTabId, onConsumeQueuedCommand, open, queuedCommand]);

  const handleAddTab = () => {
    if (tabs.length >= MAX_TABS) return;
    tabCounterRef.current += 1;
    const idx = tabCounterRef.current;
    const next: TerminalTab = { id: `pty-${idx}`, label: `bash ${idx}` };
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
      aria-label="Workspace Mini-Linux PTY Terminal"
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

      {/* Native-style Multi-Tab Mini-Linux PTY Titlebar */}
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
              title="New Mini-Linux PTY tab"
              className="flex h-5 w-5 shrink-0 items-center justify-center rounded text-[#7D8596] transition-colors hover:bg-[#171C28] hover:text-white"
            >
              <Plus className="h-3 w-3" />
            </button>
          )}

          <span className="hidden truncate font-mono text-[10px] text-[#64748B] md:inline">
            · {transportByTab[activeTabId] === 'http' ? 'HTTP Stream' : 'PTY'} ·{' '}
            {linuxInfo ? `${linuxInfo.os} ${linuxInfo.arch}` : 'Linux'}
            {linuxInfo?.nodeVersion ? ` · node ${linuxInfo.nodeVersion}` : ''}
            {linuxInfo?.pythonVersion ? ` · py ${linuxInfo.pythonVersion}` : ''}
          </span>
          {linuxInfo?.internetEnabled && (
            <span
              title="Outbound internet enabled (npm, pip, curl, git)"
              className="hidden items-center gap-1 font-mono text-[10px] text-[#4ADE80] lg:inline-flex"
            >
              <Globe className="h-2.5 w-2.5" />
              <span>Net</span>
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            onClick={() => actionsByTabRef.current[activeTabId]?.reset()}
            title="Restart bash session"
            aria-label="Restart PTY session"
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

      {/* Live Interactive xterm.js PTY / HTTP Stream Viewport */}
      <div className="min-h-0 flex-1 overflow-hidden bg-[#080A0F]">
        {tabs.map((tab) => (
          <PtyTabPane
            key={tab.id}
            tabId={tab.id}
            active={tab.id === activeTabId}
            open={open}
            heightTrigger={heightTrigger}
            onWorkspaceMayHaveChanged={onWorkspaceMayHaveChanged}
            onTransportChange={(id, mode) =>
              setTransportByTab((prev) => (prev[id] === mode ? prev : { ...prev, [id]: mode }))
            }
            onRegisterActions={registerTabActions}
          />
        ))}
      </div>
    </section>
  );
}
