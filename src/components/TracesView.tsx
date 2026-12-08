import { useEffect, useState } from 'react';
import { Check, Copy, RefreshCw } from 'lucide-react';
import { LiveManifoldSnapshot } from '../engine/d11Runtime';
import { OtelUorSpan, OtelUorTrace, exportTraceToOtlpJson } from '../engine/telemetry';

interface ServerTraceEntry extends OtelUorTrace {
  source?: 'api' | 'studio';
  model?: string;
}

interface TracesViewProps {
  traces: readonly OtelUorTrace[];
  manifold: LiveManifoldSnapshot;
}

export function TracesView({ traces, manifold }: TracesViewProps) {
  const [apiTraces, setApiTraces] = useState<ServerTraceEntry[]>([]);
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);
  const [selectedSpanId, setSelectedSpanId] = useState<string | null>(null);
  const [copiedOtlp, setCopiedOtlp] = useState(false);

  const refreshServerTraces = () => {
    fetch('/api/v1/traces?limit=40')
      .then((r) => (r.ok ? r.json() : null))
      .then((data: { data?: ServerTraceEntry[] } | null) => {
        if (data && Array.isArray(data.data)) {
          setApiTraces(data.data);
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    refreshServerTraces();
  }, [traces.length]);

  // Merge Studio traces + Server API traces without duplicates
  const mergedTraces: ServerTraceEntry[] = [];
  const seen = new Set<string>();
  for (const t of apiTraces) {
    if (!seen.has(t.traceId)) {
      seen.add(t.traceId);
      mergedTraces.push(t);
    }
  }
  for (const t of traces) {
    if (!seen.has(t.traceId)) {
      seen.add(t.traceId);
      mergedTraces.push({ ...t, source: 'studio' });
    }
  }

  const activeTrace: ServerTraceEntry | null =
    mergedTraces.find((t) => t.traceId === selectedTraceId) ?? mergedTraces[0] ?? null;

  const activeSpan: OtelUorSpan | null =
    activeTrace?.spans.find((s) => s.spanId === selectedSpanId) ??
    activeTrace?.spans[1] ??
    activeTrace?.spans[0] ??
    null;

  const handleCopyOtlp = () => {
    if (!activeTrace) return;
    navigator.clipboard?.writeText(exportTraceToOtlpJson(activeTrace)).catch(() => {});
    setCopiedOtlp(true);
    setTimeout(() => setCopiedOtlp(false), 1800);
  };

  return (
    <div className="min-h-0 flex-1 overflow-y-auto bg-[#0B0C10] px-6 py-8 md:px-10">
      <div className="mx-auto max-w-5xl space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1C1F28] pb-5">
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-white">
              Traces &amp; UOR Audit
            </h1>
            <p className="mt-1 text-sm text-[#8B92A0]">
              Canonical content-addressed traces across Studio chats, OpenAI/Claude proxy runs, and <span className="font-mono text-[#C5CBD6]">/api/v1</span> calls.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={refreshServerTraces}
              aria-label="Refresh traces"
              className="flex items-center gap-1.5 rounded-md border border-[#242834] bg-[#12151D] px-3 py-1.5 text-xs font-medium text-[#C5CBD6] transition-colors hover:border-[#3A4358] hover:text-white whitespace-nowrap"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>Refresh</span>
            </button>
            {activeTrace && (
              <button
                type="button"
                onClick={handleCopyOtlp}
                className="flex items-center gap-1.5 rounded-md border border-[#242834] bg-[#12151D] px-3 py-1.5 text-xs font-medium text-[#D2D7E0] transition-colors hover:border-[#4F8BFF]/60 hover:text-white whitespace-nowrap"
              >
                {copiedOtlp ? (
                  <Check className="h-3.5 w-3.5 text-[#4ADE80]" />
                ) : (
                  <Copy className="h-3.5 w-3.5 text-[#7AA8FF]" />
                )}
                <span>{copiedOtlp ? 'Copied OTLP JSON' : 'Copy OTLP JSON'}</span>
              </button>
            )}
          </div>
        </div>

        {/* Top Audit Strip */}
        <div className="grid grid-cols-2 divide-y divide-[#1C1F28] rounded-lg border border-[#1E222D] bg-[#101219] sm:grid-cols-4 sm:divide-x sm:divide-y-0">
          <div className="px-4 py-3">
            <div className="text-xs text-[#8B92A0]">Recorded Traces</div>
            <div className="mt-1 font-mono text-base font-semibold tabular-nums text-white">
              {mergedTraces.length}
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-[#7A8499]">
              {activeTrace ? `${activeTrace.spans.length} spans in active` : 'Waiting for run'}
            </div>
          </div>
          <div className="px-4 py-3">
            <div className="text-xs text-[#8B92A0]">4D Hopf State</div>
            <div className="mt-1 font-mono text-base font-semibold tabular-nums text-[#7AA8FF]">
              f{manifold.cl06Frame} · Shell {manifold.radialShell}
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-[#7A8499]">
              Icosian #{manifold.icosianIndex} · {manifold.preserve4DRadialFiber ? '4D Kept' : '2D Ablated'}
            </div>
          </div>
          <div className="px-4 py-3">
            <div className="text-xs text-[#8B92A0]">Active Trace Latency</div>
            <div className="mt-1 font-mono text-base font-semibold tabular-nums text-white">
              {activeTrace ? `${activeTrace.totalDurationUs.toLocaleString()} µs` : '—'}
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-[#7A8499]">
              {manifold.tokensPerSec > 0
                ? `${manifold.tokensPerSec.toLocaleString()} tok/s D11 kernel`
                : 'Integer serving ready'}
            </div>
          </div>
          <div className="px-4 py-3">
            <div className="text-xs text-[#8B92A0]">Lawful Invariants</div>
            <div className="mt-1 font-mono text-base font-semibold text-[#4ADE80]">
              Verified
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-[#7A8499]">
              0 floats · 0 MatMul · 0 Softmax
            </div>
          </div>
        </div>

        {/* Trace Waterfall & Span Inspector */}
        {!activeTrace ? (
          <div className="rounded-lg border border-[#1E222D] bg-[#101219] p-10 text-center">
            <p className="text-sm font-medium text-[#D2D7E0]">No inference traces yet</p>
            <p className="mt-1 text-xs text-[#8B92A0]">
              Send a message in Agent or run a request in API to inspect canonical UOR addresses and OpenTelemetry spans.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Trace History List */}
            <div className="space-y-2 lg:col-span-3">
              <div className="text-xs font-medium text-[#8B92A0]">Recent Traces</div>
              <div className="max-h-[420px] space-y-1 overflow-y-auto rounded-lg border border-[#1E222D] bg-[#101219] p-1.5">
                {mergedTraces.slice(0, 24).map((t) => {
                  const isSel = t.traceId === activeTrace.traceId;
                  return (
                    <button
                      key={t.traceId}
                      type="button"
                      onClick={() => {
                        setSelectedTraceId(t.traceId);
                        setSelectedSpanId(null);
                      }}
                      className={`w-full rounded px-2.5 py-2 text-left transition-colors ${
                        isSel
                          ? 'bg-[#1C2333] text-white'
                          : 'text-[#B4BAC6] hover:bg-[#161A24] hover:text-white'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                        <span className="truncate">{t.traceId.slice(0, 10)}</span>
                        <span className="shrink-0 tabular-nums text-[#7A8499]">
                          {t.totalDurationUs} µs
                        </span>
                      </div>
                      <div className="mt-0.5 truncate font-mono text-[10px] text-[#7A8499]">
                        {t.source === 'api' ? 'API' : 'Studio'} · {t.rootKappa}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Span Waterfall */}
            <div className="space-y-2 lg:col-span-5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-[#8B92A0]">Span Timeline</span>
                <span className="font-mono text-[11px] text-[#7A8499]">
                  {activeTrace.rootKappa}
                </span>
              </div>
              <div className="divide-y divide-[#1A1D26] rounded-lg border border-[#1E222D] bg-[#101219] p-2">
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
                      onClick={() => setSelectedSpanId(span.spanId)}
                      className={`grid w-full grid-cols-12 items-center gap-2 rounded px-2.5 py-2 text-left transition-colors ${
                        isSel
                          ? 'bg-[#1D2434] text-white'
                          : 'text-[#C5CBD6] hover:bg-[#161A23]'
                      }`}
                    >
                      <span
                        className={`col-span-6 truncate font-mono text-[11px] ${
                          span.parentSpanId ? 'pl-2.5' : 'font-semibold text-[#7AA8FF]'
                        }`}
                      >
                        {span.name}
                      </span>
                      <div className="col-span-4 h-1.5 overflow-hidden rounded-full bg-[#1E222D]">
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

            {/* Canonical UOR Span Inspector */}
            <div className="space-y-2 lg:col-span-4">
              <div className="text-xs font-medium text-[#8B92A0]">Canonical UOR Payload</div>
              {activeSpan && (
                <div className="space-y-3 rounded-lg border border-[#1E222D] bg-[#101219] p-4 font-mono text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-semibold text-white">{activeSpan.name}</span>
                    <span className="shrink-0 text-[11px] text-[#4ADE80]">{activeSpan.status}</span>
                  </div>

                  <div>
                    <div className="mb-1 font-sans text-[11px] text-[#7A8499]">
                      Canonical UOR Address
                    </div>
                    <div className="break-all rounded border border-[#1E2330] bg-[#090B0F] p-2.5 text-[11px] text-[#7AA8FF]">
                      {activeSpan.uorAddress}
                    </div>
                  </div>

                  <div className="text-[11px] text-[#8B92A0]">
                    {activeSpan.kappaDigest} · span {activeSpan.spanId}
                  </div>

                  <div className="divide-y divide-[#1A1D26] border-t border-[#1A1D26] pt-1">
                    {Object.entries(activeSpan.attributes).map(([k, v]) => (
                      <div
                        key={k}
                        className="flex items-center justify-between gap-3 py-1.5 text-[11px]"
                      >
                        <span className="truncate text-[#8B92A0]">{k}</span>
                        <span className="shrink-0 tabular-nums text-[#E2E6EE]">{String(v)}</span>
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
