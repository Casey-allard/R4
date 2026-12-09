import { useEffect, useRef, useState } from 'react';
import { ChevronRight, Loader2, Terminal, Trash2, X } from 'lucide-react';

interface TerminalEntry {
  readonly id: string;
  readonly command: string;
  readonly cwd: string;
  readonly stdout: string;
  readonly stderr: string;
  readonly exitCode: number;
  readonly durationMs: number;
}

interface WorkspaceTerminalDrawerProps {
  open: boolean;
  onClose: () => void;
  onWorkspaceMayHaveChanged?: () => void;
}

const QUICK_COMMANDS = ['ls -la', 'uname -a', 'find . -maxdepth 2'] as const;

export function WorkspaceTerminalDrawer({
  open,
  onClose,
  onWorkspaceMayHaveChanged,
}: WorkspaceTerminalDrawerProps) {
  const [entries, setEntries] = useState<TerminalEntry[]>([]);
  const [command, setCommand] = useState('');
  const [cwd, setCwd] = useState('.');
  const [isRunning, setIsRunning] = useState(false);
  const [historyIdx, setHistoryIdx] = useState(-1);
  const outputRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  }, [open]);

  useEffect(() => {
    if (outputRef.current) {
      outputRef.current.scrollTop = outputRef.current.scrollHeight;
    }
  }, [entries, isRunning]);

  if (!open) return null;

  const cmdHistory = entries.map((e) => e.command);

  const runCommand = async (rawCmd: string) => {
    const trimmed = rawCmd.trim();
    if (!trimmed || isRunning) return;
    if (trimmed === 'clear') {
      setEntries([]);
      setCommand('');
      setHistoryIdx(-1);
      return;
    }

    setIsRunning(true);
    setCommand('');
    setHistoryIdx(-1);
    const t0 = performance.now();

    try {
      const resp = await fetch('/api/linux/exec', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ command: trimmed, cwd }),
      });
      const data = (await resp.json()) as {
        stdout?: string;
        stderr?: string;
        exitCode?: number;
        cwd?: string;
        error?: string;
      };
      const durationMs = Math.max(1, Math.round(performance.now() - t0));
      if (typeof data.cwd === 'string' && data.cwd) {
        setCwd(data.cwd);
      }
      setEntries((prev) => [
        ...prev.slice(-49),
        {
          id: `term-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          command: trimmed,
          cwd: data.cwd || cwd,
          stdout: data.stdout ?? '',
          stderr: data.stderr ?? (data.error ?? ''),
          exitCode: typeof data.exitCode === 'number' ? data.exitCode : resp.ok ? 0 : 1,
          durationMs,
        },
      ]);
      onWorkspaceMayHaveChanged?.();
    } catch (err: unknown) {
      const durationMs = Math.max(1, Math.round(performance.now() - t0));
      setEntries((prev) => [
        ...prev.slice(-49),
        {
          id: `term-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          command: trimmed,
          cwd,
          stdout: '',
          stderr: err instanceof Error ? err.message : 'Terminal execution failed',
          exitCode: 1,
          durationMs,
        },
      ]);
    } finally {
      setIsRunning(false);
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowUp' && cmdHistory.length > 0) {
      e.preventDefault();
      const next = historyIdx === -1 ? cmdHistory.length - 1 : Math.max(0, historyIdx - 1);
      setHistoryIdx(next);
      setCommand(cmdHistory[next]);
    } else if (e.key === 'ArrowDown' && historyIdx !== -1) {
      e.preventDefault();
      if (historyIdx < cmdHistory.length - 1) {
        const next = historyIdx + 1;
        setHistoryIdx(next);
        setCommand(cmdHistory[next]);
      } else {
        setHistoryIdx(-1);
        setCommand('');
      }
    }
  };

  return (
    <section
      data-testid="workspace-terminal-drawer"
      aria-label="Workspace Linux terminal"
      className="flex h-60 shrink-0 flex-col border-t border-[#1E2330] bg-[#080A0F]"
    >
      {/* Terminal Header */}
      <div className="flex h-9 shrink-0 items-center justify-between gap-2 border-b border-[#181C26] bg-[#0D1017] px-3.5 text-xs">
        <div className="flex min-w-0 items-center gap-2">
          <Terminal className="h-3.5 w-3.5 shrink-0 text-[#7AA8FF]" />
          <span className="font-medium text-white whitespace-nowrap">Terminal</span>
          <span className="text-[#4B5468]">·</span>
          <span className="truncate font-mono text-[11px] text-[#7A8499]">
            sandbox:{cwd === '.' ? '~' : cwd}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          <div className="hidden items-center gap-1 md:flex">
            {QUICK_COMMANDS.map((qc) => (
              <button
                key={qc}
                type="button"
                disabled={isRunning}
                onClick={() => void runCommand(qc)}
                className="rounded border border-[#222836] bg-[#131722] px-2 py-0.5 font-mono text-[10.5px] text-[#9BA5B8] transition-colors hover:border-[#3A4766] hover:text-white disabled:opacity-45"
              >
                {qc}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => setEntries([])}
            disabled={entries.length === 0}
            aria-label="Clear terminal output"
            title="Clear output"
            className="rounded p-1 text-[#7A8499] transition-colors hover:bg-[#181D2A] hover:text-white disabled:opacity-35"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close terminal drawer"
            title="Hide terminal"
            className="rounded p-1 text-[#7A8499] transition-colors hover:bg-[#181D2A] hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Scrollable Output */}
      <div
        ref={outputRef}
        className="min-h-0 flex-1 space-y-2.5 overflow-y-auto px-4 py-2.5 font-mono text-[12px] leading-5"
      >
        {entries.length === 0 ? (
          <div className="text-[11.5px] text-[#636C7E]">
            Sandboxed Linux shell connected to your workspace. Type any command below (or press ↑ for history).
          </div>
        ) : (
          entries.map((entry) => (
            <div key={entry.id} className="space-y-1">
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-1.5 text-white">
                  <span className="text-[#4ADE80]">$</span>
                  <span className="truncate">{entry.command}</span>
                </div>
                <span
                  className={`shrink-0 text-[10.5px] tabular-nums ${
                    entry.exitCode === 0 ? 'text-[#6D7689]' : 'text-[#FCA5A5]'
                  }`}
                >
                  exit {entry.exitCode} · {entry.durationMs}ms
                </span>
              </div>
              {entry.stdout && (
                <pre className="whitespace-pre-wrap break-words text-[#CBD2DF]">{entry.stdout}</pre>
              )}
              {entry.stderr && (
                <pre className="whitespace-pre-wrap break-words text-[#FCA5A5]">{entry.stderr}</pre>
              )}
            </div>
          ))
        )}
        {isRunning && (
          <div className="flex items-center gap-2 text-[11.5px] text-[#7AA8FF]">
            <Loader2 className="h-3 w-3 animate-spin" />
            <span>Running…</span>
          </div>
        )}
      </div>

      {/* Prompt Input Bar */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void runCommand(command);
        }}
        className="flex h-9 shrink-0 items-center gap-2 border-t border-[#181C26] bg-[#0B0E15] px-3.5"
      >
        <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[#4ADE80]" />
        <input
          ref={inputRef}
          type="text"
          value={command}
          onChange={(e) => setCommand(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={isRunning}
          aria-label="Linux terminal command"
          placeholder="Run a shell command (e.g. ls -la, cat CHARTER.md, uname -a)…"
          className="min-w-0 flex-1 bg-transparent font-mono text-xs text-white placeholder-[#5B6476] focus:outline-none disabled:opacity-50"
        />
      </form>
    </section>
  );
}
