import { useEffect, useRef, useState } from 'react';
import { Activity, Check, Copy, Terminal, Trash2, X } from 'lucide-react';
import { OtelUorSpan, OtelUorTrace, exportTraceToOtlpJson } from '../engine/telemetry';

export interface TerminalLine {
  readonly id: number;
  readonly type: 'cmd' | 'out' | 'err';
  readonly text: string;
}

interface BottomDrawerProps {
  activeTab: 'otel' | 'terminal';
  onTabChange: (tab: 'otel' | 'terminal') => void;
  onClose: () => void;
  traces: readonly OtelUorTrace[];
  terminalLines: readonly TerminalLine[];
  isRunningCommand?: boolean;
  onRunTerminalCommand: (cmd: string) => void;
}

export function BottomDrawer({
  activeTab,
  onTabChange,
  onClose,
  traces,
  terminalLines,
  isRunningCommand = false,
  onRunTerminalCommand,
}: BottomDrawerProps) {
  const [selectedSpanId, setSelectedSpanId] = useState<string | null>(null);
  const [cmdInput, setCmdInput] = useState('');
  const [copiedOtlp, setCopiedOtlp] = useState(false);
  const termEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (activeTab === 'terminal') {
      termEndRef.current?.scrollIntoView({ behavior: 'auto' });
    }
  }, [terminalLines.length, activeTab]);

  const latestTrace = traces[0] ?? null;
  const selectedSpan: OtelUorSpan | null =
    latestTrace?.spans.find((s) => s.spanId === selectedSpanId) ??
    latestTrace?.spans[1] ??
    latestTrace?.spans[0] ??
    null;

  const handleCopyOtlp = () => {
    if (!latestTrace) return;
    navigator.clipboard?.writeText(exportTraceToOtlpJson(latestTrace)).catch(() => {});
    setCopiedOtlp(true);
    setTimeout(() => setCopiedOtlp(false), 1800);
  };

  const handleCmdSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const c = cmdInput.trim();
    if (!c) return;
    onRunTerminalCommand(c);
    setCmdInput('');
  };

  return (
    <section
      aria-label="Linux Shell and Trace Drawer"
      className="flex h-[240px] shrink-0 flex-col border-t border-[#1E222C] bg-[#0E1015]"
    >
      {/* Minimalist Drawer Bar */}
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-[#1E222C] px-3">
        <div className="flex items-center gap-1" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'terminal'}
            onClick={() => onTabChange('terminal')}
            className={`flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors ${
              activeTab === 'terminal'
                ? 'bg-[#1D222E] text-white'
                : 'text-[#8B92A0] hover:bg-[#161922] hover:text-[#D2D7E0]'
            }`}
          >
            <Terminal className="h-3.5 w-3.5 text-[#4ADE80]" />
            <span>Linux Shell</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'otel'}
            onClick={() => onTabChange('otel')}
            className={`flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors ${
              activeTab === 'otel'
                ? 'bg-[#1D222E] text-white'
                : 'text-[#8B92A0] hover:bg-[#161922] hover:text-[#D2D7E0]'
            }`}
          >
            <Activity className="h-3.5 w-3.5 text-[#7AA8FF]" />
            <span>UOR Trace</span>
          </button>
        </div>

        <div className="flex items-center gap-2">
          {activeTab === 'terminal' ? (
            <div className="flex items-center gap-2 text-[11px] font-mono text-[#7A8499]">
              <button
                type="button"
                onClick={() => onRunTerminalCommand('ls -la')}
                className="hidden whitespace-nowrap transition-colors hover:text-white sm:inline-block"
              >
                ls -la
              </button>
              <button
                type="button"
                onClick={() => onRunTerminalCommand('uname -a')}
                className="hidden whitespace-nowrap transition-colors hover:text-white sm:inline-block"
              >
                uname -a
              </button>
              <button
                type="button"
                onClick={() => onRunTerminalCommand('clear')}
                aria-label="Clear terminal output"
                className="rounded p-1 text-[#7A8499] transition-colors hover:bg-[#1D222E] hover:text-white"
              >
                <Trash2 className="h-3 w-3" />
              </button>
            </div>
          ) : (
            latestTrace && (
              <button
                type="button"
                onClick={handleCopyOtlp}
                className="flex items-center gap-1 text-[11px] font-medium whitespace-nowrap text-[#8B92A0] transition-colors hover:text-white"
              >
                {copiedOtlp ? (
                  <Check className="h-3 w-3 text-[#4ADE80]" />
                ) : (
                  <Copy className="h-3 w-3 text-[#7AA8FF]" />
                )}
                <span>{copiedOtlp ? 'Copied OTLP' : 'Copy OTLP'}</span>
              </button>
            )
          )}
          <button
            type="button"
            onClick={onClose}
            aria-label="Close bottom drawer"
            className="flex h-6 w-6 items-center justify-center rounded text-[#8B92A0] transition-colors hover:bg-[#1E222E] hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Content */}
      {activeTab === 'terminal' ? (
        <div className="flex min-h-0 flex-1 flex-col bg-[#0B0D12] font-mono text-xs">
          <div className="flex-1 space-y-1 overflow-y-auto px-3.5 py-2.5">
            {terminalLines.map((line) => (
              <div
                key={line.id}
                className={`whitespace-pre-wrap break-words ${
                  line.type === 'cmd'
                    ? 'text-[#7AA8FF]'
                    : line.type === 'err'
                      ? 'text-[#FCA5A5]'
                      : 'text-[#C5CBD6]'
                }`}
              >
                {line.type === 'cmd' ? `$ ${line.text}` : line.text}
              </div>
            ))}
            {isRunningCommand && (
              <div className="text-[#7AA8FF]">Executing in sandboxed Linux container…</div>
            )}
            <div ref={termEndRef} />
          </div>
          <form
            onSubmit={handleCmdSubmit}
            className="flex items-center gap-2 border-t border-[#1A1E28] px-3.5 py-2"
          >
            <span className="shrink-0 text-[#4ADE80]">/workspace $</span>
            <input
              type="text"
              value={cmdInput}
              onChange={(e) => setCmdInput(e.target.value)}
              disabled={isRunningCommand}
              placeholder="Run bash commands (ls, uname -a, node, python3, grep)…"
              aria-label="Linux shell command input"
              className="min-w-0 flex-1 bg-transparent text-xs text-white placeholder-[#5A6272] focus:outline-none"
            />
          </form>
        </div>
      ) : !latestTrace ? (
        <div className="flex flex-1 items-center justify-center p-4 text-xs text-[#7A8499]">
          Send a prompt in the Agent panel to capture a live UOR + OpenTelemetry trace.
        </div>
      ) : (
        <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-12">
          <div className="overflow-y-auto border-r border-[#1E222C] p-2.5 lg:col-span-7">
            <div className="mb-1.5 flex items-center justify-between px-2 font-mono text-[11px] text-[#8B92A0]">
              <span className="truncate">
                {latestTrace.traceId.slice(0, 14)} · {latestTrace.rootKappa}
              </span>
              <span className="shrink-0 tabular-nums text-[#4ADE80]">
                {latestTrace.totalDurationUs} µs · 0 floats
              </span>
            </div>
            <div className="space-y-0.5">
              {latestTrace.spans.map((span) => {
                const isSel = selectedSpan?.spanId === span.spanId;
                const total = Math.max(1, latestTrace.totalDurationUs);
                const leftPct = Math.min(92, (span.startOffsetUs / total) * 100);
                const widthPct = Math.max(
                  4,
                  Math.min(100 - leftPct, (span.durationUs / total) * 100)
                );
                return (
                  <button
                    key={span.spanId}
                    type="button"
                    onClick={() => setSelectedSpanId(span.spanId)}
                    className={`grid w-full grid-cols-12 items-center gap-2 rounded px-2 py-1 text-left transition-colors ${
                      isSel ? 'bg-[#1D2434] text-white' : 'text-[#C5CBD6] hover:bg-[#161A23]'
                    }`}
                  >
                    <span
                      className={`col-span-5 truncate font-mono text-[11px] ${
                        span.parentSpanId ? 'pl-2.5' : 'font-semibold text-[#7AA8FF]'
                      }`}
                    >
                      {span.name}
                    </span>
                    <div className="col-span-5 h-1.5 overflow-hidden rounded-full bg-[#1E222D]">
                      <div
                        className={`h-full rounded-full ${
                          span.stage === 'hopf_4d' ? 'bg-[#38BDF8]' : 'bg-[#4F8BFF]'
                        }`}
                        style={{ marginLeft: `${leftPct}%`, width: `${widthPct}%` }}
                      />
                    </div>
                    <span className="col-span-2 text-right font-mono text-[11px] tabular-nums text-[#8B92A0]">
                      {span.durationUs} µs
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="overflow-y-auto p-3 lg:col-span-5">
            {selectedSpan && (
              <div className="space-y-2 font-mono text-[11px]">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-white">{selectedSpan.name}</span>
                  <span className="text-[#4ADE80]">{selectedSpan.status}</span>
                </div>
                <div className="break-all rounded border border-[#1E2330] bg-[#0B0D12] p-2 text-[#7AA8FF]">
                  {selectedSpan.uorAddress}
                </div>
                <div className="text-[#8B92A0]">{selectedSpan.kappaDigest}</div>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
