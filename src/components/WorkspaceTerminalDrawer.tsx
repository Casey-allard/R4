import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Globe,
  Maximize2,
  Minimize2,
  Plus,
  RotateCcw,
  Square,
  Terminal,
  Trash2,
  X,
} from 'lucide-react';
import { parseAnsiSpans } from '../engine/terminalAnsi';
import {
  applyCompletionToLine,
  deleteWordBackward,
  findReverseHistoryMatch,
  formatPromptCwd,
  killToLineEnd,
  killToLineStart,
  moveWordBackward,
  moveWordForward,
} from '../engine/terminalInputHelpers';

interface TerminalEntry {
  readonly id: string;
  readonly command: string;
  readonly promptCwd: string;
  readonly stdout: string;
  readonly stderr: string;
  readonly exitCode: number | null;
  readonly streaming?: boolean;
  readonly cancelled?: boolean;
}

interface TerminalTabState {
  readonly id: string;
  readonly label: string;
  readonly sessionId: string;
  readonly cwd: string;
  readonly entries: readonly TerminalEntry[];
}

interface MiniLinuxRuntimeInfo {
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

interface CompletionCandidate {
  readonly value: string;
  readonly display: string;
  readonly isDir: boolean;
}

export interface QueuedTerminalCommand {
  readonly id: number;
  readonly command: string;
}

interface WorkspaceTerminalDrawerProps {
  open: boolean;
  onClose: () => void;
  onWorkspaceMayHaveChanged?: () => void;
  queuedCommand?: QueuedTerminalCommand | null;
  onConsumeQueuedCommand?: () => void;
}

const HISTORY_STORAGE_KEY = 'uor_terminal_history_v1';
const MAX_HISTORY_ITEMS = 200;

function loadSavedHistory(): string[] {
  try {
    const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((x): x is string => typeof x === 'string' && x.trim().length > 0)
      .slice(-MAX_HISTORY_ITEMS);
  } catch {
    return [];
  }
}

function saveHistory(items: readonly string[]): void {
  try {
    window.localStorage.setItem(
      HISTORY_STORAGE_KEY,
      JSON.stringify(items.slice(-MAX_HISTORY_ITEMS))
    );
  } catch {
    // Ignore storage quota errors
  }
}

function AnsiOutput({ text, defaultClass }: { text: string; defaultClass: string }) {
  const spans = parseAnsiSpans(text);
  return (
    <pre className={`whitespace-pre-wrap break-words font-mono text-[12.5px] leading-[1.45] ${defaultClass}`}>
      {spans.map((span, idx) => {
        const cls = [
          span.fgClass ?? '',
          span.bgClass ?? '',
          span.bold ? 'font-semibold' : '',
          span.dim ? 'opacity-65' : '',
          span.italic ? 'italic' : '',
          span.underline ? 'underline' : '',
        ]
          .filter(Boolean)
          .join(' ');
        return cls ? (
          <span key={idx} className={cls}>
            {span.text}
          </span>
        ) : (
          <span key={idx}>{span.text}</span>
        );
      })}
    </pre>
  );
}

export function WorkspaceTerminalDrawer({
  open,
  onClose,
  onWorkspaceMayHaveChanged,
  queuedCommand,
  onConsumeQueuedCommand,
}: WorkspaceTerminalDrawerProps) {
  const [tabs, setTabs] = useState<TerminalTabState[]>([
    { id: 'tab-1', label: 'bash', sessionId: 'term-1', cwd: '.', entries: [] },
  ]);
  const [activeTabId, setActiveTabId] = useState('tab-1');
  const nextTabCounterRef = useRef(2);

  const [linuxInfo, setLinuxInfo] = useState<MiniLinuxRuntimeInfo | null>(null);
  const [command, setCommand] = useState('');
  const [isRunning, setIsRunning] = useState(false);
  const [expanded, setExpanded] = useState(false);

  // Persistent command history + unsent draft preservation
  const [history, setHistory] = useState<string[]>(() => loadSavedHistory());
  const [historyIdx, setHistoryIdx] = useState(-1);
  const draftBeforeHistoryRef = useRef('');

  // Native Tab completion candidates shown below prompt on ambiguous Tab
  const [completionMatches, setCompletionMatches] = useState<CompletionCandidate[]>([]);
  const lastTabKeyRef = useRef('');

  // Native Ctrl+R reverse-i-search state
  const [reverseSearchActive, setReverseSearchActive] = useState(false);
  const [reverseQuery, setReverseQuery] = useState('');
  const [reverseSkip, setReverseSkip] = useState(0);

  const surfaceRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const lastConsumedQueueIdRef = useRef<number>(0);

  const activeTab = tabs.find((t) => t.id === activeTabId) ?? tabs[0];
  const entries = activeTab.entries;
  const cwd = activeTab.cwd;
  const activeSessionId = activeTab.sessionId;

  const updateTab = useCallback(
    (tabId: string, updater: (tab: TerminalTabState) => TerminalTabState) => {
      setTabs((prev) => prev.map((t) => (t.id === tabId ? updater(t) : t)));
    },
    []
  );

  const focusPrompt = useCallback(() => {
    requestAnimationFrame(() => {
      inputRef.current?.focus();
    });
  }, []);

  const setCommandWithCursor = useCallback((nextVal: string, nextCursor: number) => {
    setCommand(nextVal);
    requestAnimationFrame(() => {
      if (inputRef.current) {
        inputRef.current.focus();
        inputRef.current.setSelectionRange(nextCursor, nextCursor);
      }
    });
  }, []);

  // Probe real mini-Linux runtime capabilities once when terminal opens
  useEffect(() => {
    if (!open || linuxInfo) return;
    fetch('/api/linux/info')
      .then((r) => (r.ok ? r.json() : null))
      .then((data: MiniLinuxRuntimeInfo | null) => {
        if (data && data.os) setLinuxInfo(data);
      })
      .catch(() => {});
  }, [open, linuxInfo]);

  useEffect(() => {
    if (open) {
      focusPrompt();
    }
  }, [open, activeTabId, focusPrompt]);

  useEffect(() => {
    if (surfaceRef.current) {
      surfaceRef.current.scrollTop = surfaceRef.current.scrollHeight;
    }
  }, [entries, isRunning, completionMatches, reverseSearchActive, activeTabId]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  // Allow Ctrl+C even while input is disabled during a streaming command
  useEffect(() => {
    if (!open || !isRunning) return;
    const onGlobalKey = (e: KeyboardEvent) => {
      if (e.ctrlKey && !e.metaKey && !e.altKey && e.key.toLowerCase() === 'c') {
        const selection = window.getSelection()?.toString() ?? '';
        if (selection.length > 0) return;
        e.preventDefault();
        abortRef.current?.abort();
      }
    };
    window.addEventListener('keydown', onGlobalKey);
    return () => window.removeEventListener('keydown', onGlobalKey);
  }, [open, isRunning]);

  const promptPath = formatPromptCwd(cwd);

  const pushHistory = useCallback((cmd: string) => {
    setHistory((prev) => {
      const next = prev[prev.length - 1] === cmd ? prev : [...prev, cmd].slice(-MAX_HISTORY_ITEMS);
      saveHistory(next);
      return next;
    });
  }, []);

  const runCommand = useCallback(
    async (rawCmd: string) => {
      const targetTabId = activeTab.id;
      const targetCwd = activeTab.cwd;
      const targetSessionId = activeTab.sessionId;
      const startedPromptCwd = formatPromptCwd(targetCwd);

      const trimmed = rawCmd.trim();
      setCompletionMatches([]);
      setReverseSearchActive(false);
      setReverseQuery('');
      setReverseSkip(0);
      setHistoryIdx(-1);
      draftBeforeHistoryRef.current = '';

      if (isRunning) return;

      // Pressing Enter on an empty line prints a fresh blank prompt line just like macOS/Linux
      if (!trimmed) {
        updateTab(targetTabId, (tab) => ({
          ...tab,
          entries: [
            ...tab.entries.slice(-119),
            {
              id: `term-empty-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              command: '',
              promptCwd: startedPromptCwd,
              stdout: '',
              stderr: '',
              exitCode: 0,
            },
          ],
        }));
        setCommand('');
        focusPrompt();
        return;
      }

      pushHistory(trimmed);
      setCommand('');

      if (trimmed === 'clear' || trimmed === 'cls') {
        updateTab(targetTabId, (tab) => ({ ...tab, entries: [] }));
        focusPrompt();
        return;
      }

      if (trimmed === 'exit' || trimmed === 'logout') {
        if (tabs.length > 1) {
          fetch('/api/linux/session/reset', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sessionId: targetSessionId }),
          }).catch(() => {});
          const remaining = tabs.filter((t) => t.id !== targetTabId);
          setTabs(remaining);
          setActiveTabId(remaining[remaining.length - 1].id);
        } else {
          onClose();
        }
        return;
      }

      if (trimmed === 'history') {
        const nextHist =
          history[history.length - 1] === trimmed ? history : [...history, trimmed];
        const formatted = nextHist
          .map((item, idx) => `${String(idx + 1).padStart(4, ' ')}  ${item}`)
          .join('\n');
        updateTab(targetTabId, (tab) => ({
          ...tab,
          entries: [
            ...tab.entries.slice(-119),
            {
              id: `term-hist-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              command: trimmed,
              promptCwd: startedPromptCwd,
              stdout: formatted ? `${formatted}\n` : '',
              stderr: '',
              exitCode: 0,
            },
          ],
        }));
        focusPrompt();
        return;
      }

      setIsRunning(true);
      const entryId = `term-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;

      updateTab(targetTabId, (tab) => ({
        ...tab,
        entries: [
          ...tab.entries.slice(-119),
          {
            id: entryId,
            command: trimmed,
            promptCwd: startedPromptCwd,
            stdout: '',
            stderr: '',
            exitCode: null,
            streaming: true,
          },
        ],
      }));

      const ac = new AbortController();
      abortRef.current = ac;

      try {
        const resp = await fetch('/api/linux/exec-stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            command: trimmed,
            cwd: targetCwd,
            sessionId: targetSessionId,
          }),
          signal: ac.signal,
        });

        const contentType = resp.headers.get('content-type') || '';
        if (!resp.ok || !resp.body || !contentType.includes('text/event-stream')) {
          const fallback = await fetch('/api/linux/exec', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              command: trimmed,
              cwd: targetCwd,
              sessionId: targetSessionId,
            }),
            signal: ac.signal,
          });
          const data = (await fallback.json()) as {
            stdout?: string;
            stderr?: string;
            exitCode?: number;
            cwd?: string;
            error?: string;
          };
          updateTab(targetTabId, (tab) => ({
            ...tab,
            cwd: typeof data.cwd === 'string' && data.cwd ? data.cwd : tab.cwd,
            entries: tab.entries.map((item) =>
              item.id === entryId
                ? {
                    ...item,
                    stdout: data.stdout ?? '',
                    stderr: data.stderr ?? (data.error ?? ''),
                    exitCode:
                      typeof data.exitCode === 'number' ? data.exitCode : fallback.ok ? 0 : 1,
                    streaming: false,
                  }
                : item
            ),
          }));
          onWorkspaceMayHaveChanged?.();
          return;
        }

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let currentEvent = 'message';
        let finalExit = 0;

        const processLine = (rawLine: string) => {
          const line = rawLine.trimEnd();
          if (line === '') {
            currentEvent = 'message';
            return;
          }
          if (line.startsWith('event:')) {
            currentEvent = line.slice(6).trim();
          } else if (line.startsWith('data:')) {
            const rawJson = line.slice(5).trim();
            if (!rawJson) return;
            try {
              const payload = JSON.parse(rawJson) as {
                chunk?: string;
                exitCode?: number;
                cwd?: string;
              };
              if (currentEvent === 'stdout' && typeof payload.chunk === 'string') {
                updateTab(targetTabId, (tab) => ({
                  ...tab,
                  entries: tab.entries.map((item) =>
                    item.id === entryId
                      ? { ...item, stdout: item.stdout + payload.chunk }
                      : item
                  ),
                }));
              } else if (currentEvent === 'stderr' && typeof payload.chunk === 'string') {
                updateTab(targetTabId, (tab) => ({
                  ...tab,
                  entries: tab.entries.map((item) =>
                    item.id === entryId
                      ? { ...item, stderr: item.stderr + payload.chunk }
                      : item
                  ),
                }));
              } else if (currentEvent === 'done') {
                if (typeof payload.exitCode === 'number') finalExit = payload.exitCode;
                if (typeof payload.cwd === 'string' && payload.cwd) {
                  updateTab(targetTabId, (tab) => ({ ...tab, cwd: payload.cwd! }));
                }
              }
            } catch {
              // Ignore malformed SSE chunk
            }
          }
        };

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop() ?? '';
          for (const rawLine of lines) {
            processLine(rawLine);
          }
        }

        buffer += decoder.decode();
        if (buffer.trim()) {
          for (const rawLine of buffer.split('\n')) {
            processLine(rawLine);
          }
        }

        updateTab(targetTabId, (tab) => ({
          ...tab,
          entries: tab.entries.map((item) =>
            item.id === entryId ? { ...item, exitCode: finalExit, streaming: false } : item
          ),
        }));
        onWorkspaceMayHaveChanged?.();
      } catch (err: unknown) {
        const isAbort = err instanceof DOMException && err.name === 'AbortError';
        updateTab(targetTabId, (tab) => ({
          ...tab,
          entries: tab.entries.map((item) =>
            item.id === entryId
              ? {
                  ...item,
                  stderr:
                    item.stderr +
                    (isAbort
                      ? '^C\n'
                      : err instanceof Error
                        ? `${err.message}\n`
                        : 'Terminal execution failed\n'),
                  exitCode: isAbort ? 130 : 1,
                  streaming: false,
                }
              : item
          ),
        }));
      } finally {
        abortRef.current = null;
        setIsRunning(false);
        focusPrompt();
      }
    },
    [activeTab.cwd, activeTab.id, activeTab.sessionId, focusPrompt, history, isRunning, onClose, onWorkspaceMayHaveChanged, pushHistory, tabs, updateTab]
  );

  // Execute queued command dispatched from Chat code blocks ("Run in Terminal") or tool cards
  useEffect(() => {
    if (!open || !queuedCommand || isRunning) return;
    if (queuedCommand.id === lastConsumedQueueIdRef.current) return;
    lastConsumedQueueIdRef.current = queuedCommand.id;
    onConsumeQueuedCommand?.();
    void runCommand(queuedCommand.command);
  }, [open, queuedCommand, isRunning, onConsumeQueuedCommand, runCommand]);

  if (!open) return null;

  const reverseMatch = reverseSearchActive
    ? findReverseHistoryMatch(history, reverseQuery, reverseSkip)
    : null;

  const stopCommand = () => {
    abortRef.current?.abort();
    abortRef.current = null;
  };

  const clearTerminal = () => {
    updateTab(activeTab.id, (tab) => ({ ...tab, entries: [] }));
    setCompletionMatches([]);
    setReverseSearchActive(false);
    setReverseQuery('');
    setReverseSkip(0);
    focusPrompt();
  };

  const handleResetSession = () => {
    fetch('/api/linux/session/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId: activeSessionId }),
    }).catch(() => {});
    updateTab(activeTab.id, (tab) => ({ ...tab, cwd: '.', entries: [] }));
    focusPrompt();
  };

  const handleAddTab = () => {
    if (tabs.length >= 5) return;
    const num = nextTabCounterRef.current++;
    const newTab: TerminalTabState = {
      id: `tab-${num}`,
      label: `bash ${num}`,
      sessionId: `term-${num}`,
      cwd: '.',
      entries: [],
    };
    setTabs((prev) => [...prev, newTab]);
    setActiveTabId(newTab.id);
    setCommand('');
    setCompletionMatches([]);
    focusPrompt();
  };

  const handleCloseTab = (tabId: string) => {
    const target = tabs.find((t) => t.id === tabId);
    if (target) {
      fetch('/api/linux/session/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sessionId: target.sessionId }),
      }).catch(() => {});
    }
    if (tabs.length <= 1) {
      onClose();
      return;
    }
    const next = tabs.filter((t) => t.id !== tabId);
    setTabs(next);
    if (activeTabId === tabId) {
      setActiveTabId(next[next.length - 1].id);
    }
  };

  const handleTabComplete = async () => {
    const cursor = inputRef.current?.selectionStart ?? command.length;
    try {
      const resp = await fetch('/api/linux/complete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ line: command, cursorPos: cursor, cwd }),
      });
      if (!resp.ok) return;
      const data = (await resp.json()) as {
        replaceStart: number;
        replaceEnd: number;
        commonPrefix: string;
        matches: CompletionCandidate[];
      };

      if (!data.matches || data.matches.length === 0) {
        setCompletionMatches([]);
        return;
      }

      if (data.matches.length === 1) {
        const only = data.matches[0];
        const edited = applyCompletionToLine(
          command,
          data.replaceStart,
          data.replaceEnd,
          only.value,
          !only.isDir
        );
        setCompletionMatches([]);
        lastTabKeyRef.current = '';
        setCommandWithCursor(edited.value, edited.cursor);
        return;
      }

      const currentToken = command.slice(data.replaceStart, data.replaceEnd);
      if (data.commonPrefix.length > currentToken.length) {
        const edited = applyCompletionToLine(
          command,
          data.replaceStart,
          data.replaceEnd,
          data.commonPrefix,
          false
        );
        setCompletionMatches([]);
        lastTabKeyRef.current = `${edited.value}:${edited.cursor}`;
        setCommandWithCursor(edited.value, edited.cursor);
        return;
      }

      setCompletionMatches(data.matches);
      lastTabKeyRef.current = `${command}:${cursor}`;
    } catch {
      // Ignore transient completion errors
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    const key = e.key;
    const lower = key.toLowerCase();
    const cursor = e.currentTarget.selectionStart ?? command.length;

    if (e.metaKey && !e.ctrlKey && !e.altKey && lower === 'k') {
      e.preventDefault();
      e.stopPropagation();
      clearTerminal();
      return;
    }

    if (reverseSearchActive) {
      if (e.ctrlKey && lower === 'r') {
        e.preventDefault();
        setReverseSkip((s) => s + 1);
        return;
      }
      if ((e.ctrlKey && (lower === 'c' || lower === 'g')) || key === 'Escape') {
        e.preventDefault();
        setReverseSearchActive(false);
        setReverseQuery('');
        setReverseSkip(0);
        return;
      }
      if (key === 'Enter') {
        e.preventDefault();
        const chosen = reverseMatch ?? reverseQuery;
        setReverseSearchActive(false);
        setReverseQuery('');
        setReverseSkip(0);
        void runCommand(chosen);
        return;
      }
      if (key === 'Tab' || key === 'ArrowRight' || key === 'ArrowLeft') {
        e.preventDefault();
        const chosen = reverseMatch ?? reverseQuery;
        setReverseSearchActive(false);
        setReverseQuery('');
        setReverseSkip(0);
        setCommandWithCursor(chosen, chosen.length);
        return;
      }
      if (key === 'Backspace') {
        e.preventDefault();
        setReverseQuery((q) => q.slice(0, -1));
        setReverseSkip(0);
        return;
      }
      if (key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        setReverseQuery((q) => q + key);
        setReverseSkip(0);
        return;
      }
      return;
    }

    if (e.ctrlKey && !e.metaKey && !e.altKey) {
      if (lower === 'c') {
        const selection = window.getSelection()?.toString() ?? '';
        if (selection.length > 0 && !isRunning) return;
        e.preventDefault();
        setCompletionMatches([]);
        if (isRunning) {
          stopCommand();
        } else {
          updateTab(activeTab.id, (tab) => ({
            ...tab,
            entries: [
              ...tab.entries.slice(-119),
              {
                id: `term-cancel-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
                command: `${command}^C`,
                promptCwd: promptPath,
                stdout: '',
                stderr: '',
                exitCode: 130,
                cancelled: true,
              },
            ],
          }));
          setCommand('');
          setHistoryIdx(-1);
          draftBeforeHistoryRef.current = '';
        }
        return;
      }
      if (lower === 'l') {
        e.preventDefault();
        clearTerminal();
        return;
      }
      if (lower === 'a') {
        e.preventDefault();
        e.currentTarget.setSelectionRange(0, 0);
        return;
      }
      if (lower === 'e') {
        e.preventDefault();
        e.currentTarget.setSelectionRange(command.length, command.length);
        return;
      }
      if (lower === 'u') {
        e.preventDefault();
        const res = killToLineStart(command, cursor);
        setCommandWithCursor(res.value, res.cursor);
        return;
      }
      if (lower === 'k') {
        e.preventDefault();
        const res = killToLineEnd(command, cursor);
        setCommandWithCursor(res.value, res.cursor);
        return;
      }
      if (lower === 'w') {
        e.preventDefault();
        const res = deleteWordBackward(command, cursor);
        setCommandWithCursor(res.value, res.cursor);
        return;
      }
      if (lower === 'r') {
        e.preventDefault();
        setCompletionMatches([]);
        setReverseSearchActive(true);
        setReverseQuery('');
        setReverseSkip(0);
        return;
      }
      if (lower === 'd') {
        if (command.length === 0 && !isRunning) {
          e.preventDefault();
          onClose();
        }
        return;
      }
    }

    if (e.altKey && !e.ctrlKey && !e.metaKey) {
      if (key === 'ArrowLeft' || lower === 'b') {
        e.preventDefault();
        const nextPos = moveWordBackward(command, cursor);
        e.currentTarget.setSelectionRange(nextPos, nextPos);
        return;
      }
      if (key === 'ArrowRight' || lower === 'f') {
        e.preventDefault();
        const nextPos = moveWordForward(command, cursor);
        e.currentTarget.setSelectionRange(nextPos, nextPos);
        return;
      }
      if (key === 'Backspace') {
        e.preventDefault();
        const res = deleteWordBackward(command, cursor);
        setCommandWithCursor(res.value, res.cursor);
        return;
      }
    }

    if (key === 'Tab') {
      e.preventDefault();
      void handleTabComplete();
      return;
    }

    if (key === 'Enter') {
      e.preventDefault();
      void runCommand(command);
      return;
    }

    if (key === 'ArrowUp' && history.length > 0) {
      e.preventDefault();
      setCompletionMatches([]);
      if (historyIdx === -1) {
        draftBeforeHistoryRef.current = command;
        const next = history.length - 1;
        setHistoryIdx(next);
        setCommandWithCursor(history[next], history[next].length);
      } else if (historyIdx > 0) {
        const next = historyIdx - 1;
        setHistoryIdx(next);
        setCommandWithCursor(history[next], history[next].length);
      }
      return;
    }

    if (key === 'ArrowDown' && historyIdx !== -1) {
      e.preventDefault();
      setCompletionMatches([]);
      if (historyIdx < history.length - 1) {
        const next = historyIdx + 1;
        setHistoryIdx(next);
        setCommandWithCursor(history[next], history[next].length);
      } else {
        setHistoryIdx(-1);
        const draft = draftBeforeHistoryRef.current;
        setCommandWithCursor(draft, draft.length);
      }
      return;
    }

    if (key === 'Escape' && completionMatches.length > 0) {
      e.preventDefault();
      setCompletionMatches([]);
    }
  };

  const handleSurfaceMouseUp = () => {
    const selected = window.getSelection()?.toString() ?? '';
    if (!selected) {
      focusPrompt();
    }
  };

  const runtimeSummary = linuxInfo
    ? [
        `${linuxInfo.os} ${linuxInfo.arch}`,
        linuxInfo.nodeVersion ? `node ${linuxInfo.nodeVersion}` : null,
        linuxInfo.pythonVersion ? `py ${linuxInfo.pythonVersion}` : null,
      ]
        .filter(Boolean)
        .join(' · ')
    : 'Linux · bash';

  return (
    <section
      data-testid="workspace-terminal-drawer"
      aria-label="Workspace Linux terminal"
      className={`flex shrink-0 flex-col border-t border-[#1E2330] bg-[#07090D] transition-[height] duration-150 ${
        expanded ? 'h-[48vh]' : 'h-64'
      }`}
    >
      {/* Native Mini-Linux Multi-Tab Window Bar */}
      <div className="flex h-8 shrink-0 items-center justify-between gap-2 border-b border-[#161A24] bg-[#0C0F16] px-2.5 text-[11px] select-none">
        <div className="flex min-w-0 items-center gap-1.5 overflow-x-auto">
          <div className="flex items-center gap-1">
            {tabs.map((t) => {
              const active = t.id === activeTab.id;
              return (
                <div
                  key={t.id}
                  className={`group flex items-center gap-1 rounded px-2 py-0.5 font-mono text-[11px] transition-colors ${
                    active
                      ? 'bg-[#171C28] text-[#E6ECF8]'
                      : 'text-[#7C869B] hover:bg-[#131722] hover:text-[#CBD2DF]'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => {
                      setActiveTabId(t.id);
                      setCompletionMatches([]);
                      focusPrompt();
                    }}
                    className="flex items-center gap-1.5 whitespace-nowrap"
                  >
                    <Terminal className="h-3 w-3 shrink-0 text-[#7AA8FF]" />
                    <span>{t.label}</span>
                  </button>
                  {tabs.length > 1 && (
                    <button
                      type="button"
                      onClick={() => handleCloseTab(t.id)}
                      aria-label={`Close ${t.label}`}
                      className="rounded p-0.5 text-[#687287] opacity-70 hover:text-white group-hover:opacity-100"
                    >
                      <X className="h-2.5 w-2.5" />
                    </button>
                  )}
                </div>
              );
            })}
            {tabs.length < 5 && (
              <button
                type="button"
                onClick={handleAddTab}
                aria-label="New Linux shell tab"
                title="New shell session"
                className="flex h-5 w-5 items-center justify-center rounded text-[#7A8499] transition-colors hover:bg-[#181D2A] hover:text-white"
              >
                <Plus className="h-3 w-3" />
              </button>
            )}
          </div>

          <span className="hidden truncate font-mono text-[10.5px] text-[#687287] md:inline">
            · {runtimeSummary}
          </span>
          {linuxInfo?.internetEnabled && (
            <span
              title="Outbound internet enabled for npm, curl, git, and python3"
              className="hidden items-center gap-1 font-mono text-[10px] text-[#5E9C76] lg:inline-flex"
            >
              <Globe className="h-2.5 w-2.5" />
              <span>Net</span>
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          {isRunning && (
            <button
              type="button"
              onClick={stopCommand}
              title="Interrupt process (Ctrl+C)"
              className="flex items-center gap-1 rounded border border-[#5B262C] bg-[#241316] px-2 py-0.5 font-mono text-[10px] font-medium text-[#FCA5A5] hover:text-white cursor-pointer"
            >
              <Square className="h-2.5 w-2.5 fill-current" />
              <span>Ctrl+C</span>
            </button>
          )}
          <button
            type="button"
            onClick={handleResetSession}
            aria-label="Reset shell session"
            title="Reset shell environment & directory"
            className="rounded p-1 text-[#7A8499] transition-colors hover:bg-[#181D2A] hover:text-white"
          >
            <RotateCcw className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={clearTerminal}
            disabled={entries.length === 0 && completionMatches.length === 0}
            aria-label="Clear terminal output"
            title="Clear (Ctrl+L / ⌘K)"
            className="rounded p-1 text-[#7A8499] transition-colors hover:bg-[#181D2A] hover:text-white disabled:opacity-35"
          >
            <Trash2 className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            aria-label={expanded ? 'Restore terminal height' : 'Expand terminal height'}
            title={expanded ? 'Restore height' : 'Expand height'}
            className="rounded p-1 text-[#7A8499] transition-colors hover:bg-[#181D2A] hover:text-white"
          >
            {expanded ? <Minimize2 className="h-3 w-3" /> : <Maximize2 className="h-3 w-3" />}
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close terminal drawer"
            title="Close terminal (Ctrl+` / Ctrl+D)"
            className="rounded p-1 text-[#7A8499] transition-colors hover:bg-[#181D2A] hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Unified Native Terminal Surface (Scrollback + Inline Live Prompt) */}
      <div
        ref={surfaceRef}
        onMouseUp={handleSurfaceMouseUp}
        className="min-h-0 flex-1 cursor-text overflow-y-auto px-3.5 py-2.5 font-mono text-[12.5px] leading-[1.45] text-[#D8DEE9]"
      >
        {entries.length === 0 && (
          <div className="mb-2 text-[11.5px] text-[#667085]">
            Mini-Linux workspace shell ({runtimeSummary}) · persistent bash env · outbound internet ready for npm, curl, git &amp; python3
          </div>
        )}

        {entries.map((entry) => (
          <div key={entry.id} className="mb-1">
            <div className="flex items-baseline gap-1.5 break-all">
              <span className="shrink-0 select-none text-[#4ADE80]">uor@linux</span>
              <span className="shrink-0 select-none text-[#7AA8FF]">{entry.promptCwd}</span>
              <span
                className={`shrink-0 select-none ${
                  entry.exitCode !== null && entry.exitCode !== 0 && !entry.cancelled
                    ? 'text-[#F87171]'
                    : 'text-[#8B95A9]'
                }`}
              >
                $
              </span>
              <span className="whitespace-pre-wrap text-[#F1F5F9]">{entry.command}</span>
            </div>
            {entry.stdout && <AnsiOutput text={entry.stdout} defaultClass="text-[#CFD6E3]" />}
            {entry.stderr && <AnsiOutput text={entry.stderr} defaultClass="text-[#FCA5A5]" />}
          </div>
        ))}

        {/* Live Inline Shell Prompt */}
        {!isRunning && (
          <div className="mt-0.5">
            {reverseSearchActive ? (
              <div className="flex items-baseline gap-1.5">
                <span className="shrink-0 select-none text-[#FBBF24]">
                  (reverse-i-search)`{reverseQuery}&apos;:
                </span>
                <span className="min-w-0 flex-1 truncate text-[#F1F5F9]">
                  {reverseMatch ?? <span className="text-[#6B7487]">no match</span>}
                </span>
                <input
                  ref={inputRef}
                  type="text"
                  value=""
                  onChange={() => {}}
                  onKeyDown={handleKeyDown}
                  aria-label="Linux terminal command"
                  className="sr-only"
                />
              </div>
            ) : (
              <div className="flex items-baseline gap-1.5">
                <span className="shrink-0 select-none text-[#4ADE80]">uor@linux</span>
                <span className="shrink-0 select-none text-[#7AA8FF]">{promptPath}</span>
                <span className="shrink-0 select-none text-[#8B95A9]">$</span>
                <input
                  ref={inputRef}
                  type="text"
                  value={command}
                  onChange={(e) => {
                    setCommand(e.target.value);
                    if (completionMatches.length > 0) setCompletionMatches([]);
                    if (historyIdx !== -1) setHistoryIdx(-1);
                  }}
                  onKeyDown={handleKeyDown}
                  autoCapitalize="off"
                  autoComplete="off"
                  autoCorrect="off"
                  spellCheck={false}
                  aria-label="Linux terminal command"
                  className="min-w-0 flex-1 bg-transparent font-mono text-[12.5px] leading-[1.45] text-[#F1F5F9] caret-[#4ADE80] focus:outline-none"
                />
              </div>
            )}

            {/* Native Multi-Column Tab Completion Candidates */}
            {completionMatches.length > 0 && (
              <div
                data-testid="terminal-completion-list"
                className="mt-1.5 grid grid-cols-2 gap-x-4 gap-y-0.5 pl-1 text-[12px] sm:grid-cols-3 md:grid-cols-4"
              >
                {completionMatches.slice(0, 40).map((m) => (
                  <button
                    key={m.value}
                    type="button"
                    onMouseDown={(ev) => {
                      ev.preventDefault();
                      const cursor = inputRef.current?.selectionStart ?? command.length;
                      let start = cursor;
                      while (start > 0 && !/\s/.test(command[start - 1])) start--;
                      const edited = applyCompletionToLine(
                        command,
                        start,
                        cursor,
                        m.value,
                        !m.isDir
                      );
                      setCompletionMatches([]);
                      setCommandWithCursor(edited.value, edited.cursor);
                    }}
                    className={`truncate text-left hover:underline ${
                      m.isDir ? 'font-medium text-[#7AA8FF]' : 'text-[#CBD2DF]'
                    }`}
                  >
                    {m.display}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

