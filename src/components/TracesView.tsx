import { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  FileCode2,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { LiveManifoldSnapshot } from '../engine/d11Runtime';
import { TOKEN_PHASE_META } from '../engine/hopfProjection';
import { isStaticDeployment, probeResponseLooksStatic } from '../engine/runtimeEnv';
import {
  analyzeTraceAnomalies,
  exportTraceToOtlpJson,
  OtelUorSpan,
  OtelUorTrace,
  resolveTokenCodeLink,
  TokenAuditRecord,
  TokenCodeLink,
  TokenPhase,
  TraceAnomaly,
} from '../engine/telemetry';
import { InteractiveHopfCanvas } from './InteractiveHopfCanvas';

interface ServerTraceEntry extends OtelUorTrace {
  source?: 'api' | 'studio';
  model?: string;
}

interface TracesViewProps {
  traces: readonly OtelUorTrace[];
  manifold: LiveManifoldSnapshot;
  preserve4DFiber?: boolean;
  onToggle4DFiber?: () => void;
  initialTraceId?: string | null;
  initialTraceNonce?: number;
  initialTokenIndex?: number | null;
  workspacePaths?: readonly string[];
  onJumpToCode?: (path: string, line?: number) => void;
  onOpenTelemetry?: () => void;
  paused?: boolean;
}

const PHASE_FILTER_OPTIONS: readonly (TokenPhase | 'all')[] = [
  'all',
  'ingest',
  'thought',
  'tool',
  'answer',
];

function formatDuration(us: number): string {
  if (us >= 1_000_000) return `${(us / 1_000_000).toFixed(2)} s`;
  if (us >= 1_000) return `${(us / 1_000).toFixed(1)} ms`;
  return `${Math.round(us)} µs`;
}

function formatTokenChip(piece: string): string {
  if (piece === '\n') return '↵';
  if (piece === ' ') return '␣';
  return piece.replace(/\n/g, '↵');
}

function stageBarColor(stage: OtelUorSpan['stage']): string {
  switch (stage) {
    case 'ingest':
      return 'bg-[#38BDF8]';
    case 'thought':
      return 'bg-[#818CF8]';
    case 'tool':
      return 'bg-[#F59E0B]';
    case 'answer':
      return 'bg-[#34D399]';
    case 'hopf_4d':
      return 'bg-[#38BDF8]';
    default:
      return 'bg-[#4F8BFF]';
  }
}

export function TracesView({
  traces,
  manifold,
  preserve4DFiber = true,
  onToggle4DFiber,
  initialTraceId = null,
  initialTraceNonce = 0,
  initialTokenIndex = null,
  workspacePaths = [],
  onJumpToCode,
  paused = false,
}: TracesViewProps) {
  const [apiTraces, setApiTraces] = useState<ServerTraceEntry[]>([]);
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(initialTraceId);
  const [selectedSpanId, setSelectedSpanId] = useState<string | null>(null);
  const [selectedTokenIndex, setSelectedTokenIndex] = useState<number | null>(initialTokenIndex);
  const [phaseFilter, setPhaseFilter] = useState<TokenPhase | 'all'>('all');
  const [bottomTab, setBottomTab] = useState<'tokens' | 'spans'>('tokens');
  const [cameraZoom, setCameraZoom] = useState<number>(1.0);
  const [resetCamSignal, setResetCamSignal] = useState<number>(0);
  const [isReplaying, setIsReplaying] = useState<boolean>(false);
  const [replayPos, setReplayPos] = useState<number | null>(null);
  const [copiedOtlp, setCopiedOtlp] = useState(false);
  const staticMode = isStaticDeployment();

  const refreshServerTraces = () => {
    if (staticMode) return;
    fetch('/api/v1/traces?limit=40', {
      headers: { 'X-Requested-With': 'uor-r4-studio' },
    })
      .then((r) => (!probeResponseLooksStatic(r) && r.ok ? r.json() : null))
      .then((data: { data?: ServerTraceEntry[] } | null) => {
        if (data && Array.isArray(data.data)) {
          setApiTraces(data.data);
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    refreshServerTraces();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [traces.length]);

  // Honor external jump requests from Side Hopf Panel or Telemetry ("Inspect trace")
  useEffect(() => {
    if (initialTraceId) {
      setSelectedTraceId(initialTraceId);
      setSelectedSpanId(null);
      setReplayPos(null);
      setIsReplaying(false);
      if (initialTokenIndex === null || initialTokenIndex === undefined) {
        setSelectedTokenIndex(null);
      }
    }
    if (initialTokenIndex !== null && initialTokenIndex !== undefined) {
      setSelectedTokenIndex(initialTokenIndex);
      setReplayPos(null);
      setIsReplaying(false);
    }
  }, [initialTraceId, initialTraceNonce, initialTokenIndex]);

  // Merge Studio traces (prioritized first so newest full-turn traces appear at top) + Server API traces
  const mergedTraces: ServerTraceEntry[] = useMemo(() => {
    const normalizeSummary = (s: string | undefined) =>
      (s ?? '')
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, ' ')
        .trim()
        .slice(0, 48);
    const out: ServerTraceEntry[] = [];
    const seen = new Set<string>();
    const richPromptKeys: string[] = [];
    for (const t of traces) {
      if (!seen.has(t.traceId)) {
        seen.add(t.traceId);
        out.push({ ...t, source: 'studio' });
        if (t.tokens && t.tokens.length > 0) {
          const key = normalizeSummary(t.promptSummary);
          if (key.length >= 6) richPromptKeys.push(key);
        }
      }
    }
    for (const t of apiTraces) {
      if (seen.has(t.traceId)) continue;
      const key = normalizeSummary(t.promptSummary);
      const isShallowDup =
        (!t.tokens || t.tokens.length === 0) &&
        key.length >= 6 &&
        richPromptKeys.some((rk) => rk === key || rk.startsWith(key) || key.startsWith(rk));
      if (isShallowDup) continue;
      seen.add(t.traceId);
      out.push(t);
    }
    return out;
  }, [traces, apiTraces]);

  const activeTrace: ServerTraceEntry | null =
    mergedTraces.find((t) => t.traceId === selectedTraceId) ?? mergedTraces[0] ?? null;

  const traceTokens: readonly TokenAuditRecord[] = activeTrace?.tokens ?? [];

  // Default selected token when switching traces
  const activeToken: TokenAuditRecord | null = useMemo(() => {
    if (traceTokens.length === 0) return null;
    if (selectedTokenIndex !== null) {
      const exact = traceTokens.find((t) => t.index === selectedTokenIndex);
      if (exact) return exact;
    }
    // Prefer first answer or thought token if present, else last token
    const firstAnswer = traceTokens.find((t) => t.phase === 'answer');
    return firstAnswer ?? traceTokens[traceTokens.length - 1];
  }, [traceTokens, selectedTokenIndex]);

  const activeSpan: OtelUorSpan | null = useMemo(() => {
    if (!activeTrace) return null;
    if (selectedSpanId) {
      const explicit = activeTrace.spans.find((s) => s.spanId === selectedSpanId);
      if (explicit) return explicit;
    }
    if (activeToken) {
      const tokenSpan = activeTrace.spans.find((s) => s.spanId === activeToken.spanId);
      if (tokenSpan) return tokenSpan;
    }
    return activeTrace.spans[1] ?? activeTrace.spans[0] ?? null;
  }, [activeTrace, selectedSpanId, activeToken]);

  // Phase breakdown & audit KPIs for active trace
  const auditStats = useMemo(() => {
    const counts: Record<TokenPhase, number> = {
      ingest: 0,
      thought: 0,
      tool: 0,
      answer: 0,
    };
    let probSum = 0;
    let entSum = 0;
    let genCount = 0;
    for (const t of traceTokens) {
      counts[t.phase]++;
      if (t.phase !== 'ingest') {
        probSum += t.prob;
        entSum += t.entropyBits;
        genCount++;
      }
    }
    const meanProb = genCount > 0 ? probSum / genCount : traceTokens.length > 0 ? 1 : 0;
    const meanEntropy = genCount > 0 ? entSum / genCount : 0;
    return { counts, meanProb, meanEntropy };
  }, [traceTokens]);

  // Filtered token list for clickable ribbon
  const filteredRibbonTokens = useMemo(() => {
    if (phaseFilter === 'all') return traceTokens;
    return traceTokens.filter((t) => t.phase === phaseFilter);
  }, [traceTokens, phaseFilter]);

  const traceAnomalies: readonly TraceAnomaly[] = useMemo(
    () => (activeTrace ? analyzeTraceAnomalies(activeTrace) : []),
    [activeTrace]
  );

  const activeTokenCodeLink: TokenCodeLink | null = useMemo(
    () =>
      activeTrace && activeToken
        ? resolveTokenCodeLink(activeTrace, activeToken, workspacePaths)
        : null,
    [activeTrace, activeToken, workspacePaths]
  );

  // Trajectory replay timer indexed strictly by array position (0 .. traceTokens.length - 1)
  useEffect(() => {
    if (!isReplaying || traceTokens.length === 0) return;
    const curPos = replayPos ?? 0;
    if (curPos >= traceTokens.length - 1) {
      setIsReplaying(false);
      setReplayPos(null);
      setSelectedTokenIndex(traceTokens[traceTokens.length - 1].index);
      return;
    }
    const timer = window.setTimeout(() => {
      const nextPos = Math.min(traceTokens.length - 1, curPos + 1);
      const nextTok = traceTokens[nextPos];
      setReplayPos(nextPos);
      if (nextTok) setSelectedTokenIndex(nextTok.index);
    }, 180);
    return () => window.clearTimeout(timer);
  }, [isReplaying, replayPos, traceTokens]);

  const handleSelectToken = (tok: TokenAuditRecord) => {
    setIsReplaying(false);
    setSelectedTokenIndex(tok.index);
    setSelectedSpanId(tok.spanId);
  };

  const handleStepToken = (delta: number) => {
    if (traceTokens.length === 0) return;
    const curPos = activeToken
      ? traceTokens.findIndex((t) => t.index === activeToken.index)
      : 0;
    const nextPos = Math.max(0, Math.min(traceTokens.length - 1, curPos + delta));
    const nextTok = traceTokens[nextPos];
    if (nextTok) {
      handleSelectToken(nextTok);
      if (replayPos !== null) {
        setReplayPos(nextPos >= traceTokens.length - 1 ? null : nextPos);
      }
    }
  };

  const handleCopyOtlp = () => {
    if (!activeTrace) return;
    navigator.clipboard?.writeText(exportTraceToOtlpJson(activeTrace)).catch(() => {});
    setCopiedOtlp(true);
    setTimeout(() => setCopiedOtlp(false), 1800);
  };

  const handleDownloadOtlp = () => {
    if (!activeTrace) return;
    const json = exportTraceToOtlpJson(activeTrace);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `uor-otel-trace-${activeTrace.traceId.slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const formatUnitQ = (v: number) => (Math.abs(v) > 2 ? v / 1073741824 : v).toFixed(2);

  return (
    <div
      data-testid="traces-explorer-view"
      className="min-h-0 flex-1 overflow-y-auto bg-[var(--studio-bg-stage)] text-[var(--studio-text-primary)] px-5 py-6 md:px-8"
    >
      <div className="mx-auto max-w-[1440px] space-y-4">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--studio-border-hairline)] pb-4">
          <div>
            <h1 className="text-base font-semibold tracking-tight text-[var(--studio-text-primary)]">
              4D Hopf Traces
            </h1>
            <p className="mt-0.5 text-xs text-[var(--studio-text-muted)]">
              <span className="font-mono text-[#0EA5E9]">Ingest</span> →{' '}
              <span className="font-mono text-[#6366F1]">Thought</span> →{' '}
              <span className="font-mono text-[#D97706]">Tool</span> →{' '}
              <span className="font-mono text-[#10B981]">Answer</span> · OpenTelemetry spans &amp; UOR addressing
            </p>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={staticMode}
              onClick={refreshServerTraces}
              aria-label="Refresh traces"
              title={
                staticMode
                  ? 'Live /api/v1/traces sync is unavailable in static browser deployment'
                  : 'Refresh traces from local /api/v1/traces endpoint'
              }
              className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-[var(--studio-text-muted)] transition-all hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] active:scale-[0.98] disabled:opacity-45 disabled:pointer-events-none whitespace-nowrap cursor-pointer"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>{staticMode ? 'Browser Mode' : 'Refresh'}</span>
            </button>
            {activeTrace && (
              <>
                <button
                  type="button"
                  data-testid="traces-copy-otlp"
                  onClick={handleCopyOtlp}
                  className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-[var(--studio-text-secondary)] transition-all hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] active:scale-[0.98] whitespace-nowrap cursor-pointer"
                >
                  {copiedOtlp ? (
                    <Check className="h-3.5 w-3.5 text-[var(--studio-success-text)]" />
                  ) : (
                    <Copy className="h-3.5 w-3.5 text-[var(--studio-accent-ink)]" />
                  )}
                  <span>{copiedOtlp ? 'Copied' : 'Copy OTLP'}</span>
                </button>
                <button
                  type="button"
                  data-testid="traces-download-otlp"
                  onClick={handleDownloadOtlp}
                  className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-[var(--studio-text-secondary)] transition-all hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] active:scale-[0.98] whitespace-nowrap cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5 text-[var(--studio-accent-ink)]" />
                  <span>Export</span>
                </button>
              </>
            )}
          </div>
        </div>

        {/* 4-Column Audit KPI Strip */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-px overflow-hidden rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-border-hairline)] shadow-[var(--studio-shadow-sm)]">
          <div className="bg-[var(--studio-bg-surface)] px-4 py-3">
            <div className="text-[11px] text-[var(--studio-text-muted)]">Recorded Traces</div>
            <div className="mt-1 font-mono text-base font-semibold tabular-nums text-[var(--studio-text-primary)]">
              {mergedTraces.length}
            </div>
            <div className="mt-0.5 truncate font-mono text-[10.5px] text-[var(--studio-text-subtle)]">
              {activeTrace
                ? `${activeTrace.spans.length} spans · ${
                    activeTrace.provenance?.modelId ?? activeTrace.modelId ?? activeTrace.model ?? 'UOR-R4'
                  }`
                : 'Waiting for turn'}
            </div>
          </div>

          <div className="bg-[var(--studio-bg-surface)] px-4 py-3">
            <div className="text-[11px] text-[var(--studio-text-muted)]">Audited Tokens</div>
            <div className="mt-1 font-mono text-base font-semibold tabular-nums text-[var(--studio-accent-ink)]">
              {traceTokens.length}
            </div>
            <div className="mt-0.5 font-mono text-[10.5px] tabular-nums text-[var(--studio-text-subtle)]">
              <span className="text-[#0EA5E9]">{auditStats.counts.ingest} in</span> ·{' '}
              <span className="text-[#6366F1]">{auditStats.counts.thought} thk</span> ·{' '}
              <span className="text-[#D97706]">{auditStats.counts.tool} tool</span> ·{' '}
              <span className="text-[#10B981]">{auditStats.counts.answer} ans</span>
            </div>
          </div>

          <div className="bg-[var(--studio-bg-surface)] px-4 py-3">
            <div className="text-[11px] text-[var(--studio-text-muted)]">Confidence &amp; Spec</div>
            <div className="mt-1 font-mono text-base font-semibold tabular-nums text-[var(--studio-text-primary)]">
              {traceTokens.length > 0 ? `${Math.round(auditStats.meanProb * 100)}%` : '—'}
              {traceTokens.length > 0 && (
                <span className="ml-2 text-xs font-normal text-[var(--studio-text-muted)]">
                  H {auditStats.meanEntropy.toFixed(2)}b
                </span>
              )}
            </div>
            <div className="mt-0.5 font-mono text-[10.5px] tabular-nums text-[var(--studio-text-subtle)]">
              {activeTrace?.speculativeStats && activeTrace.speculativeStats.drafted > 0
                ? `D11 Spec ${activeTrace.speculativeStats.accepted}/${activeTrace.speculativeStats.drafted} (${Math.round(
                    (activeTrace.speculativeStats.accepted / activeTrace.speculativeStats.drafted) *
                      100
                  )}%)`
                : activeTrace?.backend ?? 'Direct integer sampling'}
            </div>
          </div>

          <div className="bg-[var(--studio-bg-surface)] px-4 py-3">
            <div className="text-[11px] text-[var(--studio-text-muted)]">Latency</div>
            <div className="mt-1 font-mono text-base font-semibold tabular-nums text-[var(--studio-success-text)]">
              {activeTrace ? formatDuration(activeTrace.totalDurationUs) : 'Ready'}
            </div>
            <div className="mt-0.5 font-mono text-[10.5px] text-[var(--studio-text-subtle)]">
              {activeTrace?.backend
                ? activeTrace.backend
                : activeTrace
                  ? `${activeTrace.tokens?.length ?? 0} tok · ${activeTrace.spans.length} spans`
                  : 'No active trace'}
            </div>
          </div>
        </div>

        {/* Audit Health & Anomaly Alerts Strip */}
        {activeTrace && (
          <div
            data-testid="traces-anomaly-strip"
            className="studio-glass-card flex flex-wrap items-center gap-2 rounded-xl px-3.5 py-2 text-[11px]"
          >
            {traceAnomalies.length === 0 ? (
              <div className="flex flex-wrap items-center gap-2 text-[var(--studio-success-text)]">
                <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
                <span className="font-medium">Trace Audit Healthy</span>
                <span className="text-[var(--studio-text-muted)]">
                  Nominal token entropy, D11 speculation &amp; KV prefix utilization.
                </span>
              </div>
            ) : (
              <>
                <span className="flex items-center gap-1.5 font-medium text-[var(--studio-warning-text)]">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                  <span>{traceAnomalies.length} Audit Alert{traceAnomalies.length === 1 ? '' : 's'}</span>
                </span>
                <div className="flex flex-wrap items-center gap-1.5">
                  {traceAnomalies.map((anomaly) => {
                    const clickable = anomaly.targetTokenIndex !== undefined;
                    return (
                      <button
                        key={anomaly.id}
                        type="button"
                        data-testid={`trace-anomaly-${anomaly.kind}`}
                        disabled={!clickable}
                        onClick={() => {
                          if (anomaly.targetTokenIndex !== undefined) {
                            setIsReplaying(false);
                            setReplayPos(null);
                            setSelectedTokenIndex(anomaly.targetTokenIndex);
                          }
                        }}
                        title={anomaly.detail}
                        className={`flex items-center gap-1.5 rounded border px-2 py-0.5 text-left font-mono text-[10.5px] transition-colors ${
                          anomaly.severity === 'warn'
                            ? 'border-amber-500/35 bg-[var(--studio-warning-soft)] text-[var(--studio-warning-text)] hover:brightness-110'
                            : 'border-[var(--studio-accent)]/35 bg-[var(--studio-accent-soft)] text-[var(--studio-accent-ink)] hover:brightness-110'
                        } ${clickable ? 'cursor-pointer' : 'cursor-default'}`}
                      >
                        <span className="font-semibold">{anomaly.label}</span>
                        <span className="hidden text-[var(--studio-text-muted)] xl:inline">· {anomaly.detail}</span>
                      </button>
                    );
                  })}
                </div>
              </>
            )}
          </div>
        )}

        {/* Main Asymmetric Interactive Explorer */}
        {!activeTrace ? (
          <div className="studio-glass-card rounded-2xl border-dashed p-10 text-center">
            <p className="text-sm font-medium text-[var(--studio-text-primary)]">No inference traces yet</p>
            <p className="mt-1 text-xs text-[var(--studio-text-muted)]">
              Send a message in Agent to inspect interactive 4D Hopf token trajectories, Top-K
              selection probabilities, and OpenTelemetry spans.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            {/* Column 1: Recent Traces Selector */}
            <div className="space-y-2 lg:col-span-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-[var(--studio-text-secondary)]">Turn Traces</span>
                <span className="font-mono text-[10.5px] tabular-nums text-[var(--studio-text-subtle)]">
                  {mergedTraces.length} total
                </span>
              </div>
              <div className="studio-glass-card max-h-[680px] space-y-1 overflow-y-auto rounded-2xl p-1.5">
                {mergedTraces.slice(0, 30).map((t) => {
                  const isSel = t.traceId === activeTrace.traceId;
                  const tokCount = t.tokens?.length ?? 0;
                  return (
                    <button
                      key={t.traceId}
                      type="button"
                      onClick={() => {
                        setSelectedTraceId(t.traceId);
                        setSelectedSpanId(null);
                        setSelectedTokenIndex(null);
                        setReplayPos(null);
                        setIsReplaying(false);
                      }}
                      className={`w-full rounded-xl px-2.5 py-2 text-left transition-colors cursor-pointer ${
                        isSel
                          ? 'border border-[var(--studio-border)] bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                          : 'border border-transparent text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                      }`}
                    >
                      <div className="truncate text-xs font-medium text-[var(--studio-text-primary)]">
                        {t.promptSummary || t.traceId.slice(0, 12)}
                      </div>
                      <div className="mt-1 flex items-center justify-between gap-2 font-mono text-[10px] tabular-nums text-[var(--studio-text-muted)]">
                        <span className="truncate">
                          {tokCount > 0 ? `${tokCount} tok` : `${t.spans.length} spans`} ·{' '}
                          {t.backend ?? (t.source === 'api' ? 'API' : 'Studio')}
                        </span>
                        <span className="shrink-0">{formatDuration(t.totalDurationUs)}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Column 2: Large Interactive 4D Hopf Manifold + Token Ribbon / OTel Span Waterfall */}
            <div className="space-y-4 lg:col-span-5">
              {/* Interactive 4D Hopf Explorer Viewport */}
              <div className="studio-code-well overflow-hidden rounded-2xl border border-[var(--studio-border)]">
                {/* Top Filter & Camera Toolbar */}
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] bg-white/[0.03] px-3 py-2">
                  <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Filter Hopf tokens by phase">
                    {PHASE_FILTER_OPTIONS.map((phase) => {
                      const active = phaseFilter === phase;
                      const count =
                        phase === 'all' ? traceTokens.length : auditStats.counts[phase];
                      const label =
                        phase === 'all' ? 'All' : TOKEN_PHASE_META[phase].shortLabel;
                      return (
                        <button
                          key={phase}
                          type="button"
                          data-testid={`hopf-phase-filter-${phase}`}
                          onClick={() => setPhaseFilter(phase)}
                          className={`rounded px-2 py-0.5 font-mono text-[10.5px] transition-colors whitespace-nowrap cursor-pointer ${
                            active
                              ? 'bg-white/[0.15] text-white'
                              : 'text-[#9AA4B8] hover:bg-white/[0.08] hover:text-white'
                          }`}
                        >
                          {phase !== 'all' && (
                            <span
                              className="mr-1 inline-block h-1.5 w-1.5 rounded-full align-middle"
                              style={{ backgroundColor: TOKEN_PHASE_META[phase].hex }}
                            />
                          )}
                          <span>{label}</span>
                          <span className="ml-1 tabular-nums text-[#7C869B]">{count}</span>
                        </button>
                      );
                    })}
                  </div>

                  <div className="flex items-center gap-1 font-mono text-[10.5px]">
                    {onToggle4DFiber && (
                      <button
                        type="button"
                        data-testid="traces-toggle-4d"
                        onClick={onToggle4DFiber}
                        className={`rounded border px-2 py-0.5 transition-colors whitespace-nowrap cursor-pointer ${
                          preserve4DFiber
                            ? 'border-[#38BDF8]/35 bg-[#38BDF8]/15 text-[#7DD3FC]'
                            : 'border-[#F59E0B]/35 bg-[#F59E0B]/15 text-[#FCD34D]'
                        }`}
                      >
                        {preserve4DFiber ? '4D Kept' : '2D Ablated'}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => setCameraZoom((z) => Math.max(0.65, Number((z - 0.15).toFixed(2))))}
                      title="Zoom out"
                      aria-label="Zoom out Hopf diagram"
                      className="flex h-6 w-6 items-center justify-center rounded text-[#9AA4B8] hover:bg-white/[0.08] hover:text-white cursor-pointer"
                    >
                      <ZoomOut className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => setCameraZoom((z) => Math.min(2.4, Number((z + 0.15).toFixed(2))))}
                      title="Zoom in"
                      aria-label="Zoom in Hopf diagram"
                      className="flex h-6 w-6 items-center justify-center rounded text-[#9AA4B8] hover:bg-white/[0.08] hover:text-white cursor-pointer"
                    >
                      <ZoomIn className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setCameraZoom(1.0);
                        setResetCamSignal((n) => n + 1);
                      }}
                      title="Reset camera"
                      aria-label="Reset Hopf camera"
                      className="flex h-6 w-6 items-center justify-center rounded text-[#9AA4B8] hover:bg-white/[0.08] hover:text-white cursor-pointer"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                {/* Large Interactive Canvas */}
                <div className="relative h-[380px] w-full">
                  <InteractiveHopfCanvas
                    variant="explorer"
                    manifold={manifold}
                    tokens={traceTokens}
                    preserve4DFiber={preserve4DFiber}
                    selectedTokenIndex={activeToken?.index ?? null}
                    onSelectToken={handleSelectToken}
                    phaseFilter={phaseFilter}
                    visibleUpToIndex={
                      replayPos !== null && traceTokens[replayPos]
                        ? traceTokens[replayPos].index
                        : undefined
                    }
                    autoRotate={!isReplaying}
                    cameraZoom={cameraZoom}
                    resetCameraSignal={resetCamSignal}
                    paused={paused}
                  />
                  <div
                    className={`pointer-events-none absolute left-3 top-2.5 font-mono text-[10px] ${
                      preserve4DFiber ? 'text-[#8B95AA]' : 'text-[#FBBF24]/90'
                    }`}
                  >
                    {preserve4DFiber
                      ? 'Drag to orbit S³ · Scroll to zoom · Click any node to audit token selection'
                      : '2D Planar Collapse (r = 1) · Scroll to zoom · Click any node to audit token selection'}
                  </div>
                </div>

                {/* Bottom Timeline Replay & Scrubber */}
                {traceTokens.length > 0 && (
                  <div className="flex items-center gap-2.5 border-t border-white/[0.08] bg-white/[0.03] px-3 py-2 font-mono text-[11px]">
                    <button
                      type="button"
                      data-testid="hopf-replay-toggle"
                      onClick={() => {
                        if (isReplaying) {
                          setIsReplaying(false);
                        } else {
                          if (replayPos === null || replayPos >= traceTokens.length - 1) {
                            setReplayPos(0);
                            if (traceTokens[0]) setSelectedTokenIndex(traceTokens[0].index);
                          }
                          setIsReplaying(true);
                        }
                      }}
                      className="flex h-6 items-center gap-1 rounded border border-white/[0.12] bg-white/[0.06] px-2 text-[#E2E8F4] hover:border-[#38BDF8]/50 hover:text-white whitespace-nowrap cursor-pointer"
                    >
                      {isReplaying ? (
                        <Pause className="h-3 w-3 text-[#F59E0B]" />
                      ) : (
                        <Play className="h-3 w-3 text-[#7DD3FC]" />
                      )}
                      <span>{isReplaying ? 'Pause' : 'Replay'}</span>
                    </button>

                    <div className="flex items-center gap-0.5">
                      <button
                        type="button"
                        onClick={() => handleStepToken(-1)}
                        aria-label="Previous token"
                        className="flex h-6 w-6 items-center justify-center rounded text-[#9AA4B8] hover:bg-white/[0.08] hover:text-white cursor-pointer"
                      >
                        <ChevronLeft className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => handleStepToken(1)}
                        aria-label="Next token"
                        className="flex h-6 w-6 items-center justify-center rounded text-[#9AA4B8] hover:bg-white/[0.08] hover:text-white cursor-pointer"
                      >
                        <ChevronRight className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    <input
                      type="range"
                      aria-label="Scrub token trajectory timeline"
                      data-testid="hopf-timeline-scrubber"
                      min={0}
                      max={Math.max(0, traceTokens.length - 1)}
                      value={
                        replayPos !== null
                          ? Math.min(traceTokens.length - 1, replayPos)
                          : activeToken
                            ? Math.max(
                                0,
                                traceTokens.findIndex((t) => t.index === activeToken.index)
                              )
                            : Math.max(0, traceTokens.length - 1)
                      }
                      onChange={(e) => {
                        const pos = Number(e.target.value);
                        const tok = traceTokens[pos];
                        if (tok) {
                          setIsReplaying(false);
                          setReplayPos(pos >= traceTokens.length - 1 ? null : pos);
                          handleSelectToken(tok);
                        }
                      }}
                      className="h-1 flex-1 cursor-pointer accent-[#38BDF8]"
                    />

                    <span className="shrink-0 tabular-nums text-[#9AA4B8]">
                      #{activeToken?.index ?? 0} / {traceTokens[traceTokens.length - 1]?.index ?? 0}
                    </span>
                  </div>
                )}
              </div>

              {/* Bottom Switchable Panel: Token-by-Token Ribbon | OTel Span Waterfall */}
              <div className="studio-glass-card overflow-hidden rounded-2xl">
                <div className="flex items-center justify-between gap-2 border-b border-[var(--studio-border-hairline)] px-3 py-2">
                  <div className="flex items-center gap-1" role="tablist" aria-label="Trace detail view">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={bottomTab === 'tokens'}
                      data-testid="traces-tab-tokens"
                      onClick={() => setBottomTab('tokens')}
                      className={`rounded-lg px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                        bottomTab === 'tokens'
                          ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                          : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                      }`}
                    >
                      Token Stream ({filteredRibbonTokens.length})
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={bottomTab === 'spans'}
                      data-testid="traces-tab-spans"
                      onClick={() => setBottomTab('spans')}
                      className={`rounded-lg px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                        bottomTab === 'spans'
                          ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                          : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                      }`}
                    >
                      OTel Span Waterfall ({activeTrace.spans.length})
                    </button>
                  </div>
                  <span className="truncate font-mono text-[10.5px] text-[var(--studio-text-subtle)]">
                    {activeTrace.rootKappa}
                  </span>
                </div>

                {bottomTab === 'tokens' ? (
                  <div
                    data-testid="traces-token-ribbon"
                    className="max-h-[245px] overflow-y-auto p-3"
                  >
                    {filteredRibbonTokens.length === 0 ? (
                      <p className="py-6 text-center text-xs text-[var(--studio-text-muted)]">
                        No tokens in this phase for the selected trace.
                      </p>
                    ) : (
                      <div className="flex flex-wrap gap-1.5">
                        {filteredRibbonTokens.map((tok) => {
                          const isSel = activeToken?.index === tok.index;
                          const meta = TOKEN_PHASE_META[tok.phase];
                          return (
                            <button
                              key={`${tok.spanId}-${tok.index}`}
                              type="button"
                              data-testid={`trace-token-chip-${tok.index}`}
                              onClick={() => handleSelectToken(tok)}
                              className={`group flex items-center gap-1.5 rounded-lg border px-2 py-1 font-mono text-[11px] transition-colors cursor-pointer ${
                                isSel
                                  ? 'border-[var(--studio-accent)] bg-[var(--studio-accent-soft)] text-[var(--studio-text-primary)]'
                                  : 'border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] text-[var(--studio-text-secondary)] hover:border-[var(--studio-border)] hover:text-[var(--studio-text-primary)]'
                              }`}
                            >
                              <span
                                className="h-1.5 w-1.5 shrink-0 rounded-full"
                                style={{ backgroundColor: meta.hex }}
                              />
                              <span className="text-[9.5px] tabular-nums text-[var(--studio-text-subtle)]">
                                {tok.index}
                              </span>
                              <span className="max-w-[120px] truncate">
                                {formatTokenChip(tok.piece)}
                              </span>
                              <span className="text-[9.5px] tabular-nums text-[var(--studio-text-muted)]">
                                {Math.round(tok.prob * 100)}%
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="max-h-[245px] divide-y divide-[var(--studio-border-hairline)] overflow-y-auto p-2">
                    {activeTrace.spans.map((span) => {
                      const isSel = activeSpan?.spanId === span.spanId;
                      const total = Math.max(1, activeTrace.totalDurationUs);
                      const leftPct = Math.min(90, (span.startOffsetUs / total) * 100);
                      const widthPct = Math.max(
                        4,
                        Math.min(100 - leftPct, (span.durationUs / total) * 100)
                      );
                      return (
                        <button
                          key={span.spanId}
                          type="button"
                          onClick={() => {
                            setSelectedSpanId(span.spanId);
                            // Also focus first token belonging to this span if present
                            const firstTok = traceTokens.find((t) => t.spanId === span.spanId);
                            if (firstTok) setSelectedTokenIndex(firstTok.index);
                          }}
                          className={`grid w-full grid-cols-12 items-center gap-2 rounded-lg px-2.5 py-2 text-left transition-colors cursor-pointer ${
                            isSel
                              ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                              : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)]'
                          }`}
                        >
                          <span
                            className={`col-span-6 truncate font-mono text-[11px] ${
                              span.parentSpanId ? 'pl-2.5' : 'font-semibold text-[var(--studio-accent-ink)]'
                            }`}
                          >
                            {span.name}
                          </span>
                          <div className="col-span-4 h-1.5 overflow-hidden rounded-full bg-[var(--studio-bg-active)]">
                            <div
                              className={`h-full rounded-full ${stageBarColor(span.stage)}`}
                              style={{ marginLeft: `${leftPct}%`, width: `${widthPct}%` }}
                            />
                          </div>
                          <span className="col-span-2 text-right font-mono text-[11px] tabular-nums text-[var(--studio-text-muted)]">
                            {formatDuration(span.durationUs)}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>

            {/* Column 3: Token Decision Audit + Context Provenance + OTel Span Inspector */}
            <div className="space-y-4 lg:col-span-4">
              {/* Selected Token Decision Card */}
              {activeToken && (
                <div
                  data-testid="traces-token-inspector"
                  className="studio-glass-card space-y-3 rounded-2xl p-4"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2 font-mono text-[11px]">
                        <span
                          className="font-semibold"
                          style={{ color: TOKEN_PHASE_META[activeToken.phase].hex }}
                        >
                          {TOKEN_PHASE_META[activeToken.phase].label}
                        </span>
                        <span className="tabular-nums text-[var(--studio-text-muted)]">
                          Step #{activeToken.index} · id {activeToken.tokenId}
                        </span>
                      </div>
                      <div className="mt-1 truncate font-mono text-base font-semibold text-[var(--studio-text-primary)]">
                        &ldquo;{formatTokenChip(activeToken.piece)}&rdquo;
                      </div>
                    </div>
                    <div className="shrink-0 text-right font-mono">
                      <div className="text-sm font-semibold tabular-nums text-[var(--studio-text-primary)]">
                        {(activeToken.prob * 100).toFixed(1)}%
                      </div>
                      <div className="text-[10px] tabular-nums text-[var(--studio-text-muted)]">
                        H {activeToken.entropyBits.toFixed(2)} bits
                      </div>
                    </div>
                  </div>

                  {/* Timing + Speculative Status Strip */}
                  <div className="flex flex-wrap items-center justify-between gap-2 border-y border-[var(--studio-border-hairline)] py-2 font-mono text-[10.5px] tabular-nums text-[var(--studio-text-muted)]">
                    <span>
                      +{formatDuration(activeToken.timestampOffsetUs)} ·{' '}
                      {formatDuration(activeToken.durationUs)}
                    </span>
                    <span
                      className={
                        activeToken.speculativeStatus === 'draft_accepted'
                          ? 'text-[var(--studio-success-text)]'
                          : activeToken.speculativeStatus === 'target_corrected'
                            ? 'text-[var(--studio-warning-text)]'
                            : 'text-[var(--studio-text-muted)]'
                      }
                    >
                      {activeToken.speculativeStatus === 'draft_accepted'
                        ? 'D11 Draft Accepted'
                        : activeToken.speculativeStatus === 'target_corrected'
                          ? 'Target Corrected'
                          : activeToken.phase === 'ingest'
                            ? 'Prompt Prefill'
                            : 'Direct Sample'}
                    </span>
                  </div>

                  {/* Top-K Candidate Probability Distribution */}
                  <div>
                    <div className="mb-1.5 flex items-center justify-between text-[11px]">
                      <span className="font-medium text-[var(--studio-text-secondary)]">
                        Top-K Candidate Selection
                      </span>
                      <span className="font-mono text-[10px] text-[var(--studio-text-subtle)]">
                        Prob · Logit
                      </span>
                    </div>
                    <div className="space-y-1.5" data-testid="traces-topk-bars">
                      {activeToken.topCandidates.map((cand, idx) => {
                        const isChosen = cand.chosen || cand.tokenId === activeToken.tokenId;
                        const barPct = Math.max(2, Math.min(100, cand.prob * 100));
                        return (
                          <div
                            key={`${cand.tokenId}-${idx}`}
                            className="grid grid-cols-12 items-center gap-2 font-mono text-[11px]"
                          >
                            <span
                              className={`col-span-4 truncate ${
                                isChosen
                                  ? 'font-semibold text-[var(--studio-text-primary)]'
                                  : 'text-[var(--studio-text-muted)]'
                              }`}
                            >
                              {formatTokenChip(cand.piece)}
                            </span>
                            <div className="col-span-5 h-2 overflow-hidden rounded-sm bg-[var(--studio-bg-hover)]">
                              <div
                                className="h-full transition-all"
                                style={{
                                  width: `${barPct}%`,
                                  backgroundColor: isChosen
                                    ? TOKEN_PHASE_META[activeToken.phase].hex
                                    : 'var(--studio-text-subtle)',
                                }}
                              />
                            </div>
                            <span className="col-span-3 text-right tabular-nums text-[var(--studio-text-secondary)]">
                              {(cand.prob * 100).toFixed(1)}%
                              {cand.logit !== undefined ? (
                                <span className="ml-1 text-[9.5px] text-[var(--studio-text-subtle)]">
                                  {cand.logit.toFixed(1)}
                                </span>
                              ) : null}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* 4D Hopf S^3 Geometry & Canonical UOR Address */}
                  <div className="space-y-1.5 border-t border-[var(--studio-border-hairline)] pt-2.5 font-mono text-[10.5px] tabular-nums">
                    <div className="flex items-center justify-between text-[var(--studio-text-muted)]">
                      <span>S³ Quaternion</span>
                      <span className="text-[var(--studio-text-primary)]">
                        ({formatUnitQ(activeToken.s3[0])}, {formatUnitQ(activeToken.s3[1])},{' '}
                        {formatUnitQ(activeToken.s3[2])}, {formatUnitQ(activeToken.s3[3])})
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[var(--studio-text-muted)]">
                      <span>Cl(0,6) · Shell · Cell</span>
                      <span className="text-[var(--studio-text-primary)]">
                        f{activeToken.cl06Frame} · s{activeToken.radialShell} ·{' '}
                        {activeToken.cellHex}
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[var(--studio-text-muted)]">
                      <span>S¹ Fiber · E8 Roots</span>
                      <span className="text-[var(--studio-text-primary)]">
                        {Math.round((activeToken.fiberPhaseRad * 180) / Math.PI)}° · [
                        {activeToken.e8Roots.join(',')}]
                      </span>
                    </div>
                    <div className="pt-1">
                      <div className="break-all rounded-lg border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-input)] px-2.5 py-2 text-[10.5px] text-[var(--studio-accent-ink)]">
                        {activeToken.uorAddress}
                      </div>
                    </div>

                    {activeTokenCodeLink && onJumpToCode && (
                      <div className="pt-1.5">
                        <button
                          type="button"
                          data-testid="trace-jump-to-code"
                          onClick={() =>
                            onJumpToCode(activeTokenCodeLink.path, activeTokenCodeLink.line)
                          }
                          className="flex w-full items-center justify-between gap-2 rounded-lg border border-[var(--studio-accent)]/35 bg-[var(--studio-accent-soft)] px-2.5 py-1.5 text-left font-mono text-[11px] text-[var(--studio-accent-ink)] transition-colors hover:brightness-110 cursor-pointer"
                        >
                          <span
                            className="flex min-w-0 items-center gap-1.5"
                            title={activeTokenCodeLink.path}
                          >
                            <FileCode2 className="h-3.5 w-3.5 shrink-0" />
                            <span className="truncate">
                              Jump to {activeTokenCodeLink.path.split('/').pop() ?? activeTokenCodeLink.path}
                              {activeTokenCodeLink.line ? `:${activeTokenCodeLink.line}` : ''}
                            </span>
                          </span>
                          <span className="flex shrink-0 items-center gap-1 text-[10px] text-[var(--studio-text-muted)]">
                            <span>{activeTokenCodeLink.reason}</span>
                            <ArrowUpRight className="h-3 w-3" />
                          </span>
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Context Provenance Card */}
              {activeTrace.provenance && (
                <div className="studio-glass-card space-y-2 rounded-2xl p-4">
                  <div className="text-xs font-medium text-[var(--studio-text-secondary)]">
                    Context &amp; Ingest Provenance
                  </div>
                  <div className="divide-y divide-[var(--studio-border-hairline)] font-mono text-[11px] tabular-nums">
                    <div className="flex items-center justify-between py-1.5">
                      <span className="text-[var(--studio-text-muted)]">Prompt / KV Cached</span>
                      <span className="text-[var(--studio-text-primary)]">
                        {activeTrace.provenance.promptTokens} tok (
                        {activeTrace.provenance.kvCachedTokens} cached)
                      </span>
                    </div>
                    <div className="flex items-start justify-between gap-2 py-1.5">
                      <span className="shrink-0 text-[var(--studio-text-muted)]">Attached Files</span>
                      <div className="flex flex-wrap justify-end gap-1">
                        {activeTrace.provenance.attachedFiles.length > 0 ? (
                          activeTrace.provenance.attachedFiles.map((fp) =>
                            onJumpToCode ? (
                              <button
                                key={fp}
                                type="button"
                                onClick={() => onJumpToCode(fp)}
                                className="max-w-[180px] truncate rounded border border-[var(--studio-accent)]/35 bg-[var(--studio-accent-soft)] px-1.5 py-0.5 text-[10.5px] text-[var(--studio-accent-ink)] transition-colors hover:brightness-110 cursor-pointer"
                              >
                                {fp}
                              </button>
                            ) : (
                              <span key={fp} className="max-w-[180px] truncate text-[var(--studio-text-primary)]">
                                {fp}
                              </span>
                            )
                          )
                        ) : (
                          <span className="text-[var(--studio-text-muted)]">None</span>
                        )}
                      </div>
                    </div>
                    <div className="flex items-start justify-between gap-2 py-1.5">
                      <span className="shrink-0 text-[var(--studio-text-muted)]">RAG Chunks</span>
                      <div className="flex flex-wrap justify-end gap-1">
                        {activeTrace.provenance.ragChunks.length > 0 ? (
                          activeTrace.provenance.ragChunks.map((chunkRef) => {
                            const cleanedPath = chunkRef.split(':')[0].trim();
                            const matchedWs = workspacePaths.find(
                              (w) => w === cleanedPath || w.endsWith(`/${cleanedPath}`)
                            );
                            return matchedWs && onJumpToCode ? (
                              <button
                                key={chunkRef}
                                type="button"
                                onClick={() => onJumpToCode(matchedWs)}
                                className="max-w-[180px] truncate rounded border border-[var(--studio-accent)]/35 bg-[var(--studio-accent-soft)] px-1.5 py-0.5 text-[10.5px] text-[var(--studio-accent-ink)] transition-colors hover:brightness-110 cursor-pointer"
                              >
                                {chunkRef}
                              </button>
                            ) : (
                              <span key={chunkRef} className="max-w-[180px] truncate text-[var(--studio-text-primary)]">
                                {chunkRef}
                              </span>
                            );
                          })
                        ) : (
                          <span className="text-[var(--studio-text-muted)]">None</span>
                        )}
                      </div>
                    </div>
                    <div className="flex items-center justify-between py-1.5">
                      <span className="text-[var(--studio-text-muted)]">Skills / Tool Calls</span>
                      <span className="text-[var(--studio-text-primary)]">
                        {activeTrace.provenance.activeSkills.length} skills ·{' '}
                        {activeTrace.provenance.totalToolCalls} tools
                      </span>
                    </div>
                  </div>
                </div>
              )}

              {/* Active OTel Span Attributes */}
              {activeSpan && (
                <div className="studio-glass-card space-y-2.5 rounded-2xl p-4 font-mono text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-semibold text-[var(--studio-text-primary)]">{activeSpan.name}</span>
                    <span className="shrink-0 text-[10.5px] text-[var(--studio-success-text)]">
                      {activeSpan.status} · {formatDuration(activeSpan.durationUs)}
                    </span>
                  </div>
                  <div className="text-[10.5px] text-[var(--studio-text-subtle)]">
                    span {activeSpan.spanId} · {activeSpan.kappaDigest}
                  </div>
                  <div className="divide-y divide-[var(--studio-border-hairline)] border-t border-[var(--studio-border-hairline)] pt-1">
                    {Object.entries(activeSpan.attributes).map(([k, v]) => (
                      <div
                        key={k}
                        className="flex items-center justify-between gap-3 py-1.5 text-[10.5px]"
                      >
                        <span className="truncate text-[var(--studio-text-muted)]">{k}</span>
                        <span className="max-w-[180px] truncate tabular-nums text-[var(--studio-text-primary)]">
                          {String(v)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
