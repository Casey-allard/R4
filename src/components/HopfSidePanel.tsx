import { useEffect, useState } from 'react';
import { Activity, Box, ChevronRight, Maximize2, MessageSquare, Orbit } from 'lucide-react';
import { LiveManifoldSnapshot, LiveTokenEvent, StudioToolCallLog } from '../engine/d11Runtime';
import { CliffordFactEntry } from '../engine/reads';
import { OtelUorTrace } from '../engine/telemetry';
import { Living4DManifoldBackdrop } from './Living4DManifoldBackdrop';

export type SideTelemetryTab = 'hopf' | 'blocks' | 'audit' | 'chat';

interface HopfSidePanelProps {
  manifold: LiveManifoldSnapshot;
  pulseCounter: number;
  liveTokens: readonly LiveTokenEvent[];
  isStreaming: boolean;
  streamPhase: 'thinking' | 'tool' | 'streaming' | 'done';
  preserve4DFiber: boolean;
  onToggle4DFiber: () => void;
  onResetManifold: () => void;
  traces: readonly OtelUorTrace[];
  cliffordFacts: readonly CliffordFactEntry[];
  recentToolCalls: readonly StudioToolCallLog[];
  activeModelLabel: string;
  defaultTab?: SideTelemetryTab;
  showExpandHopf?: boolean;
  onExpandHopf?: () => void;
  onOpenFullTraces: () => void;
  chatContent?: React.ReactNode;
}

export function HopfSidePanel({
  manifold,
  pulseCounter,
  liveTokens,
  isStreaming,
  streamPhase,
  preserve4DFiber,
  onToggle4DFiber,
  onResetManifold,
  traces,
  cliffordFacts,
  recentToolCalls,
  activeModelLabel,
  defaultTab = 'hopf',
  showExpandHopf = false,
  onExpandHopf,
  onOpenFullTraces,
  chatContent,
}: HopfSidePanelProps) {
  const [activeTab, setActiveTab] = useState<SideTelemetryTab>(defaultTab);

  useEffect(() => {
    setActiveTab(defaultTab);
  }, [defaultTab]);

  const latestTrace = traces[0] ?? null;

  // Build active block tiles from live token stream or recent geodesic trail
  const activeBlocks =
    liveTokens.length > 0
      ? liveTokens.slice(-12).map((t, i) => ({
          id: `${t.tokenId}-${i}`,
          piece: t.piece.replace(/\n/g, '↵').trim() || '·',
          shell: t.radialShell,
          frame: t.cl06Frame,
          phase: t.kind,
        }))
      : manifold.trail.slice(-12).map((pt, i) => ({
          id: `trail-${i}`,
          piece: (pt.piece ?? `#${i + 1}`).replace(/\n/g, '↵').trim() || `b${i}`,
          shell: pt.shell,
          frame: manifold.cl06Frame,
          phase: 'decode' as const,
        }));

  const qScale = 1 / (1 << 30);
  const qa = (manifold.s3[0] * qScale).toFixed(2);
  const qb = (manifold.s3[1] * qScale).toFixed(2);
  const qc = (manifold.s3[2] * qScale).toFixed(2);
  const qd = (manifold.s3[3] * qScale).toFixed(2);

  const tabs: { id: SideTelemetryTab; label: string; icon: typeof Orbit }[] = chatContent
    ? [
        { id: 'hopf', label: '4D Hopf', icon: Orbit },
        { id: 'blocks', label: 'Blocks', icon: Box },
        { id: 'audit', label: 'Audit', icon: Activity },
        { id: 'chat', label: 'Chat', icon: MessageSquare },
      ]
    : [
        { id: 'blocks', label: 'Blocks', icon: Box },
        { id: 'hopf', label: '4D Hopf', icon: Orbit },
        { id: 'audit', label: 'Audit', icon: Activity },
      ];

  return (
    <aside
      aria-label="Live 4D Hopf and Telemetry Panel"
      className="flex h-full w-full flex-col border-l border-[#1C1F28] bg-[#0D0F14] lg:w-[328px] xl:w-[356px]"
    >
      {/* Antigravity Side-Tab Header */}
      <div className="flex h-10 shrink-0 items-center justify-between border-b border-[#1C1F28] px-2.5">
        <div className="flex items-center gap-0.5" role="tablist" aria-label="Telemetry views">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const selected = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={selected}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-1.5 rounded px-2 py-1 text-xs font-medium whitespace-nowrap transition-colors ${
                  selected
                    ? 'bg-[#1A1F2B] text-white'
                    : 'text-[#848B9B] hover:bg-[#141720] hover:text-[#D2D7E0]'
                }`}
              >
                <Icon className="h-3.5 w-3.5 text-[#7AA8FF]" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        {showExpandHopf && onExpandHopf && (
          <button
            type="button"
            onClick={onExpandHopf}
            title="Expand 4D Hopf to full homepage"
            aria-label="Expand 4D Hopf to full view"
            className="flex h-6 w-6 shrink-0 items-center justify-center rounded text-[#848B9B] transition-colors hover:bg-[#1A1F2B] hover:text-white"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        )}
      </div>

      {/* Optional Embedded Sidebar Chat Tab (active on Files / Models / Traces / API) */}
      {activeTab === 'chat' && chatContent && (
        <div className="flex min-h-0 flex-1 flex-col overflow-hidden">{chatContent}</div>
      )}

      {/* Tab 1: Live 4D Hopf Viewport + Compact Active Blocks Box */}
      {activeTab === 'hopf' && (
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">
          {/* Embedded Live 4D Hopf Fibration Canvas */}
          <div className="relative h-[220px] shrink-0 overflow-hidden border-b border-[#1C1F28] bg-[#090B0F]">
            <Living4DManifoldBackdrop
              manifold={manifold}
              intensity="live"
              pulseCounter={pulseCounter}
              liveTokens={liveTokens}
              isStreaming={isStreaming}
              streamPhase={streamPhase}
              heroStage
              embedded
              activeModelLabel={activeModelLabel}
            />
            <div className="pointer-events-none absolute inset-x-3 top-2.5 flex items-center justify-between font-mono text-[10.5px]">
              <span className="text-[#8E96A8]">S³ → S² × S¹</span>
              <span className="text-[#7AA8FF]">
                {isStreaming ? 'Tracing live' : `Shell ${manifold.radialShell} · f${manifold.cl06Frame}`}
              </span>
            </div>
            <div className="absolute inset-x-3 bottom-2 flex items-center justify-between font-mono text-[10.5px]">
              <button
                type="button"
                onClick={onToggle4DFiber}
                className={`transition-colors whitespace-nowrap ${
                  preserve4DFiber
                    ? 'text-[#7AA8FF] hover:text-white'
                    : 'text-[#F59E0B] hover:text-[#FCD34D]'
                }`}
              >
                {preserve4DFiber ? '4D Kept-Fibre' : '2D Ablated'}
              </button>
              <button
                type="button"
                onClick={onResetManifold}
                className="text-[#7A8499] transition-colors hover:text-white whitespace-nowrap"
              >
                Reset Trail
              </button>
            </div>
          </div>

          {/* Coordinate Readout */}
          <div className="border-b border-[#1C1F28] px-3.5 py-2.5 font-mono text-[11px] tabular-nums">
            <div className="flex items-center justify-between text-[#848B9B]">
              <span>Quaternion S³</span>
              <span className="text-[#D2D7E0]">
                ({qa}, {qb}, {qc}, {qd})
              </span>
            </div>
            <div className="mt-1 flex items-center justify-between text-[#848B9B]">
              <span>Fiber Phase · Icosian</span>
              <span className="text-[#D2D7E0]">
                {Math.round((manifold.fiberPhaseRad * 180) / Math.PI)}° · #{manifold.icosianIndex}
              </span>
            </div>
          </div>

          {/* Compact Active Blocks Box */}
          <div className="flex-1 space-y-2.5 p-3.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-[#CFD4DF]">Active Blocks</span>
              <span className="font-mono text-[11px] tabular-nums text-[#7A8499]">
                {activeBlocks.length} active
              </span>
            </div>

            {activeBlocks.length === 0 ? (
              <p className="text-xs text-[#6B7282]">
                Send a message to watch token blocks light up across radial S³ shells.
              </p>
            ) : (
              <div
                data-testid="active-blocks-grid"
                className="grid grid-cols-3 gap-1.5"
              >
                {activeBlocks.map((blk, idx) => {
                  const isNewest = idx === activeBlocks.length - 1;
                  return (
                    <div
                      key={blk.id}
                      className={`rounded border px-2 py-1.5 font-mono transition-colors ${
                        isNewest
                          ? 'border-[#335185] bg-[#131C2E] text-white'
                          : 'border-[#1C202B] bg-[#10131A] text-[#C5CBD6]'
                      }`}
                    >
                      <div className="truncate text-[11px] font-medium">{blk.piece}</div>
                      <div className="mt-0.5 flex items-center justify-between text-[9.5px] tabular-nums text-[#7A8499]">
                        <span>s{blk.shell}</span>
                        <span>f{blk.frame}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {/* Quick Audit Summary Link */}
            {latestTrace && (
              <div className="pt-2">
                <button
                  type="button"
                  onClick={onOpenFullTraces}
                  className="flex w-full items-center justify-between rounded-md border border-[#1C202B] bg-[#10131A] px-3 py-2 text-left text-xs transition-colors hover:border-[#2E3850] hover:bg-[#141822]"
                >
                  <div className="min-w-0">
                    <div className="font-mono text-[11px] text-[#7AA8FF] truncate">
                      {latestTrace.rootKappa}
                    </div>
                    <div className="mt-0.5 font-mono text-[10.5px] tabular-nums text-[#7A8499]">
                      {latestTrace.totalDurationUs.toLocaleString()} µs · 0 floats · 0 Softmax
                    </div>
                  </div>
                  <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[#6D7483]" />
                </button>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Tab 2: Detailed Active Blocks, Sandbox Steps & Clifford Store */}
      {activeTab === 'blocks' && (
        <div className="flex min-h-0 flex-1 flex-col space-y-5 overflow-y-auto p-3.5">
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-white">Live Token Blocks</span>
              <span className="font-mono text-[10.5px] tabular-nums text-[#7A8499]">
                Cl(0,6) · S³
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {activeBlocks.slice(-8).map((blk, idx) => (
                <div
                  key={blk.id}
                  className={`rounded border px-2.5 py-1.5 font-mono ${
                    idx === activeBlocks.slice(-8).length - 1
                      ? 'border-[#335185] bg-[#131C2E]'
                      : 'border-[#1C202B] bg-[#10131A]'
                  }`}
                >
                  <div className="truncate text-xs text-white">{blk.piece}</div>
                  <div className="mt-0.5 text-[10px] tabular-nums text-[#7A8499]">
                    shell {blk.shell} · f{blk.frame}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-white">Agent Tool Activity</span>
              <span className="font-mono text-[10.5px] tabular-nums text-[#7A8499]">
                {recentToolCalls.length}
              </span>
            </div>
            {recentToolCalls.length === 0 ? (
              <p className="text-xs text-[#6B7282]">
                Linux sandbox commands and workspace edits run automatically here when invoked by the Agent.
              </p>
            ) : (
              <div className="space-y-1.5">
                {recentToolCalls.slice(0, 6).map((tc, i) => (
                  <div
                    key={`${tc.name}-${i}`}
                    className="rounded border border-[#1C202B] bg-[#10131A] px-2.5 py-2 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] text-[#E2E6EE]">{tc.name}</span>
                      <span
                        className={`font-mono text-[10px] tabular-nums ${
                          tc.ok ? 'text-[#4ADE80]' : 'text-[#FCA5A5]'
                        }`}
                      >
                        {tc.ok ? `${tc.durationMs}ms` : 'ERR'}
                      </span>
                    </div>
                    <div className="mt-0.5 truncate font-mono text-[10.5px] text-[#7A8499]">
                      {String(tc.args.command ?? tc.args.path ?? JSON.stringify(tc.args))}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-white">Clifford Memory Store</span>
              <span className="font-mono text-[10.5px] tabular-nums text-[#7A8499]">
                {cliffordFacts.length} facts
              </span>
            </div>
            <div className="space-y-1">
              {cliffordFacts.slice(0, 8).map((fact) => (
                <div
                  key={fact.id}
                  className="rounded border border-[#1A1D26] bg-[#101218] px-2.5 py-1.5"
                >
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="truncate font-medium text-[#D2D7E0]">{fact.entity}</span>
                    <span className="shrink-0 font-mono text-[10px] tabular-nums text-[#7A8499]">
                      f{fact.cl06Frame}
                    </span>
                  </div>
                  <div className="truncate font-mono text-[10px] text-[#6B7282]">
                    {fact.uorAddress}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Tab 3: Live OpenTelemetry + UOR Audit Spans */}
      {activeTab === 'audit' && (
        <div className="flex min-h-0 flex-1 flex-col space-y-3.5 overflow-y-auto p-3.5">
          {!latestTrace ? (
            <p className="text-xs text-[#6B7282]">
              No spans captured yet. Send a prompt or call the API harness to inspect deterministic UOR traces.
            </p>
          ) : (
            <>
              <div className="rounded-md border border-[#1C202B] bg-[#10131A] p-3 font-mono text-[11px]">
                <div className="text-[#7AA8FF] truncate">{latestTrace.rootKappa}</div>
                <div className="mt-1 flex items-center justify-between text-[#848B9B] tabular-nums">
                  <span>{latestTrace.spans.length} spans</span>
                  <span className="text-[#4ADE80]">{latestTrace.totalDurationUs} µs</span>
                </div>
              </div>

              <div className="space-y-1.5">
                {latestTrace.spans.map((span) => {
                  const total = Math.max(1, latestTrace.totalDurationUs);
                  const widthPct = Math.max(6, Math.min(100, (span.durationUs / total) * 100));
                  return (
                    <div
                      key={span.spanId}
                      className="rounded border border-[#1A1D26] bg-[#101218] px-2.5 py-2"
                    >
                      <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                        <span className="truncate text-[#DCE1EC]">{span.name}</span>
                        <span className="shrink-0 tabular-nums text-[#7A8499]">
                          {span.durationUs} µs
                        </span>
                      </div>
                      <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-[#1C202B]">
                        <div
                          className="h-full rounded-full bg-[#4F8BFF]"
                          style={{ width: `${widthPct}%` }}
                        />
                      </div>
                      <div className="mt-1 truncate font-mono text-[9.5px] text-[#6B7282]">
                        {span.uorAddress}
                      </div>
                    </div>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={onOpenFullTraces}
                className="w-full rounded-md border border-[#242936] bg-[#121620] py-2 text-xs font-medium text-[#C5CBD6] transition-colors hover:border-[#4F8BFF]/60 hover:text-white"
              >
                Open Full Traces &amp; OTLP Export
              </button>
            </>
          )}
        </div>
      )}
    </aside>
  );
}
