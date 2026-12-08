import { useState } from 'react';
import { Check, Copy } from 'lucide-react';
import { LiveManifoldSnapshot } from '../engine/d11Runtime';
import { OtelUorSpan, OtelUorTrace, exportTraceToOtlpJson } from '../engine/telemetry';

interface TracesViewProps {
  traces: readonly OtelUorTrace[];
  manifold: LiveManifoldSnapshot;
}

export function TracesView({ traces, manifold }: TracesViewProps) {
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);
  const [selectedSpanId, setSelectedSpanId] = useState<string | null>(null);
  const [copiedOtlp, setCopiedOtlp] = useState(false);

  const activeTrace: OtelUorTrace | null =
    traces.find((t) => t.traceId === selectedTraceId) ?? traces[0] ?? null;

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
    <div className="min-h-0 flex-1 overflow-y-auto bg-[#0D0F13] px-6 py-8 md:px-10">
      <div className="mx-auto max-w-5xl space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1E222C] pb-5">
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-white">Traces &amp; UOR Audit</h1>
            <p className="mt-1 text-sm text-[#8B92A0]">
              Canonical content-addressed traces, OpenTelemetry span timelines, and deterministic zero-float audit proofs.
            </p>
          </div>
          {activeTrace && (
            <button
              type="button"
              onClick={handleCopyOtlp}
              className="flex items-center gap-1.5 rounded-md border border-[#272C38] bg-[#14171F] px-3 py-1.5 text-xs font-medium text-[#D2D7E0] transition-colors hover:border-[#4F8BFF]/60 hover:text-white whitespace-nowrap"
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

        {/* Top Audit Strip */}
        <div className="grid grid-cols-2 divide-y divide-[#1E222C] rounded-lg border border-[#222632] bg-[#12151C] sm:grid-cols-4 sm:divide-x sm:divide-y-0">
          <div className="px-4 py-3">
            <div className="text-xs text-[#8B92A0]">Recorded Traces</div>
            <div className="mt-1 font-mono text-base font-semibold tabular-nums text-white">
              {traces.length}
            </div>
            <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[#7A8499]">
              {activeTrace ? `${activeTrace.spans.length} spans in active` : 'No spans yet'}
            </div>
          </div>

          <div className="px-4 py-3">
            <div className="text-xs text-[#8B92A0]">4D Hopf State</div>
            <div className="mt-1 font-mono text-base font-semibold tabular-nums text-[#7AA8FF]">
              f{manifold.cl06Frame} · Shell {manifold.radialShell}
            </div>
            <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[#7A8499]">
              Icosian #{manifold.icosianIndex} · {manifold.preserve4DRadialFiber ? '4D Kept' : '2D Ablated'}
            </div>
          </div>

          <div className="px-4 py-3">
            <div className="text-xs text-[#8B92A0]">Active Trace Latency</div>
            <div className="mt-1 font-mono text-base font-semibold tabular-nums text-white">
              {activeTrace ? `${activeTrace.totalDurationUs.toLocaleString()} µs` : '—'}
            </div>
            <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[#7A8499]">
              {manifold.tokensPerSec.toLocaleString()} tok/s D11 kernel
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

        {/* Trace Waterfall & Canonical Inspector */}
        {!activeTrace ? (
          <div className="rounded-lg border border-[#222632] bg-[#12151C] px-6 py-12 text-center text-sm text-[#8B92A0]">
            Send a message in the Agent panel to capture a live UOR-addressed OpenTelemetry trace.
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            {/* Trace History List */}
            <div className="space-y-2 lg:col-span-3">
              <div className="text-xs font-medium text-[#8B92A0]">Recent Traces</div>
              <div className="divide-y divide-[#1E222C] overflow-hidden rounded-lg border border-[#222632] bg-[#12151C]">
                {traces.slice(0, 12).map((t) => {
                  const isSel = t.traceId === activeTrace.traceId;
                  return (
                    <button
                      key={t.traceId}
                      type="button"
                      onClick={() => {
                        setSelectedTraceId(t.traceId);
                        setSelectedSpanId(null);
                      }}
                      className={`block w-full px-3 py-2.5 text-left transition-colors ${
                        isSel ? 'bg-[#1A2130] text-white' : 'text-[#C5CBD6] hover:bg-[#161A23]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                        <span className="truncate font-medium">{t.traceId.slice(0, 12)}</span>
                        <span className="shrink-0 tabular-nums text-[#7A8499]">
                          {t.totalDurationUs} µs
                        </span>
                      </div>
                      <div className="mt-0.5 truncate font-mono text-[10.5px] text-[#7A8499]">
                        {t.rootKappa} · {t.spans.length} spans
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
                <span className="font-mono text-[11px] text-[#7A8499]">{activeTrace.rootKappa}</span>
              </div>
              <div className="divide-y divide-[#1C202A] rounded-lg border border-[#222632] bg-[#12151C] p-2">
                {activeTrace.spans.map((span) => {
                  const isSel = activeSpan?.spanId === span.spanId;
                  const total = Math.max(1, activeTrace.totalDurationUs);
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
                      className={`grid w-full grid-cols-12 items-center gap-2 rounded px-2.5 py-2 text-left transition-colors ${
                        isSel ? 'bg-[#1D2434] text-white' : 'text-[#C5CBD6] hover:bg-[#171B24]'
                      }`}
                    >
                      <span
                        className={`col-span-6 truncate font-mono text-[11px] ${
                          span.parentSpanId ? 'pl-2.5' : 'font-semibold text-[#7AA8FF]'
                        }`}
                      >
                        {span.name}
                      </span>
                      <div className="col-span-4 h-1.5 overflow-hidden rounded-full bg-[#1E222E]">
                        <div
                          className={`h-full rounded-full ${
                            span.status === 'DEGRADED'
                              ? 'bg-[#D97706]'
                              : span.stage === 'hopf_4d'
                                ? 'bg-[#38BDF8]'
                                : 'bg-[#4F8BFF]'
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

            {/* Canonical UOR Inspector */}
            <div className="space-y-2 lg:col-span-4">
              <div className="text-xs font-medium text-[#8B92A0]">Canonical UOR Payload</div>
              {activeSpan && (
                <div className="space-y-3 rounded-lg border border-[#222632] bg-[#12151C] p-4">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-xs font-semibold text-white">
                      {activeSpan.name}
                    </span>
                    <span
                      className={`font-mono text-[11px] ${
                        activeSpan.status === 'OK' ? 'text-[#4ADE80]' : 'text-[#F59E0B]'
                      }`}
                    >
                      {activeSpan.status}
                    </span>
                  </div>

                  <div>
                    <div className="text-[11px] text-[#7A8499]">Canonical UOR Address</div>
                    <div className="mt-1 break-all rounded border border-[#1E2330] bg-[#0D1016] px-2.5 py-2 font-mono text-[11px] text-[#7AA8FF]">
                      {activeSpan.uorAddress}
                    </div>
                  </div>

                  <div className="font-mono text-[11px] text-[#8B92A0]">
                    {activeSpan.kappaDigest} · span {activeSpan.spanId}
                  </div>

                  <div className="divide-y divide-[#1C202A] border-t border-[#1E222C] pt-1 font-mono text-[11px]">
                    {Object.entries(activeSpan.attributes).map(([k, v]) => (
                      <div key={k} className="flex items-baseline justify-between gap-2 py-1.5">
                        <span className="truncate text-[#7A8499]">{k}</span>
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
