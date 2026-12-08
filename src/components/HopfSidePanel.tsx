import { useEffect, useMemo, useState } from 'react';
import { Maximize2, MessageSquare, Orbit } from 'lucide-react';
import { LiveManifoldSnapshot, LiveTokenEvent } from '../engine/d11Runtime';
import { Living4DManifoldBackdrop } from './Living4DManifoldBackdrop';

export type SidePanelView = 'hopf' | 'chat';

interface HopfSidePanelProps {
  manifold: LiveManifoldSnapshot;
  pulseCounter: number;
  liveTokens: readonly LiveTokenEvent[];
  isStreaming: boolean;
  streamPhase: 'thinking' | 'tool' | 'streaming' | 'done';
  preserve4DFiber: boolean;
  onToggle4DFiber: () => void;
  onResetManifold: () => void;
  activeModelLabel: string;
  showExpandHopf?: boolean;
  onExpandHopf?: () => void;
  chatContent?: React.ReactNode;
}

const ALL_256_CELLS: readonly number[] = Array.from({ length: 256 }, (_, i) => i);

export function HopfSidePanel({
  manifold,
  pulseCounter,
  liveTokens,
  isStreaming,
  streamPhase,
  preserve4DFiber,
  onToggle4DFiber,
  onResetManifold,
  activeModelLabel,
  showExpandHopf = false,
  onExpandHopf,
  chatContent,
}: HopfSidePanelProps) {
  const [activeView, setActiveView] = useState<SidePanelView>('hopf');
  const [hoveredCell, setHoveredCell] = useState<number | null>(null);

  useEffect(() => {
    if (!chatContent && activeView === 'chat') {
      setActiveView('hopf');
    }
  }, [chatContent, activeView]);

  // Compute primary admitted cells (CSR active set) + recent decoded token cells on the 16x16 Z/256Z board
  const { primaryCell, admittedSet, recentSet, activeList } = useMemo(() => {
    const admitted = new Set<number>();
    const ordered: number[] = [];

    for (const c of manifold.admittedCells) {
      const idx = ((c % 256) + 256) % 256;
      if (!admitted.has(idx)) {
        admitted.add(idx);
        ordered.push(idx);
      }
    }

    const recent = new Set<number>();
    for (const tok of liveTokens.slice(-16)) {
      const parsed = Number.parseInt(tok.cellHex.replace(/^0x/i, ''), 16);
      if (Number.isFinite(parsed)) {
        const idx = ((parsed % 256) + 256) % 256;
        recent.add(idx);
      }
    }

    // Include latest decoded token cell as primary if actively streaming
    let primary = ordered[0] ?? -1;
    if (liveTokens.length > 0) {
      const latest = liveTokens[liveTokens.length - 1];
      const parsed = Number.parseInt(latest.cellHex.replace(/^0x/i, ''), 16);
      if (Number.isFinite(parsed)) {
        primary = ((parsed % 256) + 256) % 256;
        admitted.add(primary);
      }
    }

    return {
      primaryCell: primary,
      admittedSet: admitted,
      recentSet: recent,
      activeList: ordered,
    };
  }, [manifold.admittedCells, liveTokens]);

  const openCount = Math.max(admittedSet.size, 1);
  const scanReduction = Math.max(1, Math.round(256 / openCount));

  const qScale = 1 / (1 << 30);
  const qa = (manifold.s3[0] * qScale).toFixed(2);
  const qb = (manifold.s3[1] * qScale).toFixed(2);
  const qc = (manifold.s3[2] * qScale).toFixed(2);
  const qd = (manifold.s3[3] * qScale).toFixed(2);

  return (
    <aside
      aria-label="Live 4D Hopf and CSR Admittance Panel"
      className="flex h-full w-full flex-col border-l border-[#1C1F28] bg-[#0D0F14] lg:w-[328px] xl:w-[356px]"
    >
      {/* Clean Header: No tabs on Agent view; minimal 2-tab switch only when sidebar Agent chat is available */}
      <div className="flex h-10 shrink-0 items-center justify-between border-b border-[#1C1F28] px-3">
        {chatContent ? (
          <div className="flex items-center gap-1" role="tablist" aria-label="Side panel view">
            <button
              type="button"
              role="tab"
              aria-selected={activeView === 'hopf'}
              onClick={() => setActiveView('hopf')}
              className={`flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors ${
                activeView === 'hopf'
                  ? 'bg-[#1A1F2B] text-white'
                  : 'text-[#848B9B] hover:bg-[#141720] hover:text-[#D2D7E0]'
              }`}
            >
              <Orbit className="h-3.5 w-3.5 text-[#7AA8FF]" />
              <span>4D Hopf</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeView === 'chat'}
              onClick={() => setActiveView('chat')}
              className={`flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors ${
                activeView === 'chat'
                  ? 'bg-[#1A1F2B] text-white'
                  : 'text-[#848B9B] hover:bg-[#141720] hover:text-[#D2D7E0]'
              }`}
            >
              <MessageSquare className="h-3.5 w-3.5 text-[#7AA8FF]" />
              <span>Agent</span>
            </button>
          </div>
        ) : (
          <div className="flex items-center gap-2">
            <Orbit className="h-3.5 w-3.5 text-[#7AA8FF]" />
            <span className="text-xs font-medium text-white">4D Hopf · CSR</span>
          </div>
        )}

        <div className="flex items-center gap-2">
          <span className="font-mono text-[10.5px] tabular-nums text-[#7A8499]">
            {isStreaming ? 'Live' : `f${manifold.cl06Frame} · s${manifold.radialShell}`}
          </span>
          {showExpandHopf && onExpandHopf && (
            <button
              type="button"
              onClick={onExpandHopf}
              title="Expand 4D Hopf to full workspace"
              aria-label="Expand 4D Hopf to full view"
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded text-[#848B9B] transition-colors hover:bg-[#1A1F2B] hover:text-white"
            >
              <Maximize2 className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Sidebar Agent Chat (only when viewing Files or Traces) */}
      {activeView === 'chat' && chatContent && (
        <div className="flex min-h-0 flex-1 flex-col overflow-hidden">{chatContent}</div>
      )}

      {/* Unified Live 4D Hopf + 256-Cell Sparse CSR Admittance Board */}
      {activeView === 'hopf' && (
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">
          {/* Embedded Live 4D Hopf Fibration Canvas */}
          <div className="relative h-[212px] shrink-0 overflow-hidden border-b border-[#1C1F28] bg-[#090B0F]">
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

          {/* Quaternion & Fiber Coordinates */}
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

          {/* 256-Cell Sparse CSR Admittance Matrix (16×16 Integer Serving Grid) */}
          <div className="flex flex-1 flex-col gap-3 p-3.5">
            <div className="flex items-baseline justify-between gap-2">
              <div>
                <div className="text-xs font-medium text-white">256-Cell CSR Admittance</div>
                <div className="text-[11px] text-[#7D8596]">
                  Z/256Z sparse integer serving · 0 Softmax
                </div>
              </div>
              <span className="shrink-0 font-mono text-[11px] font-medium tabular-nums text-[#60A5FA]">
                {admittedSet.size} / 256
              </span>
            </div>

            {/* 16×16 Prime-Zeta Sparse Grid — only admitted cells light up blue */}
            <div
              data-testid="csr-256-grid"
              onMouseLeave={() => setHoveredCell(null)}
              className="rounded-lg border border-[#1C212E] bg-[#0A0C11] p-2"
            >
              <div className="grid grid-cols-[repeat(16,minmax(0,1fr))] gap-[3px]">
                {ALL_256_CELLS.map((cell) => {
                  const isPrimary = cell === primaryCell;
                  const isAdmitted = admittedSet.has(cell);
                  const isRecent = !isAdmitted && recentSet.has(cell);
                  const hex = `0x${cell.toString(16).padStart(2, '0')}`;

                  return (
                    <div
                      key={cell}
                      onMouseEnter={() => setHoveredCell(cell)}
                      title={`${hex} · ${
                        isPrimary
                          ? 'Primary Admitted Cell'
                          : isAdmitted
                            ? 'Admitted CSR Cell'
                            : isRecent
                              ? 'Recently Visited Cell'
                              : 'Skipped by CSR'
                      }`}
                      className={`aspect-square rounded-[2px] transition-colors duration-150 ${
                        isPrimary
                          ? 'bg-[#60A5FA] shadow-[0_0_8px_rgba(96,165,250,0.65)]'
                          : isAdmitted
                            ? 'bg-[#2E6FF2]'
                            : isRecent
                              ? 'bg-[#1A3363]'
                              : 'bg-[#141822]'
                      }`}
                    />
                  );
                })}
              </div>
            </div>

            {/* Live CSR Readout & Active Hex Cells */}
            <div className="space-y-2 font-mono text-[11px] tabular-nums">
              <div className="flex items-center justify-between text-[#848B9B]">
                <span>
                  {hoveredCell !== null
                    ? `Cell 0x${hoveredCell.toString(16).padStart(2, '0')}`
                    : 'Scan Reduction'}
                </span>
                <span className="text-[#D2D7E0]">
                  {hoveredCell !== null
                    ? admittedSet.has(hoveredCell)
                      ? 'Admitted (dp4a active)'
                      : recentSet.has(hoveredCell)
                        ? 'Recent trail cell'
                        : 'Pruned (0 ops)'
                    : `${scanReduction}× fewer ops · 0 floats`}
                </span>
              </div>

              {activeList.length > 0 && (
                <div className="flex flex-wrap items-center gap-1 pt-0.5 text-[10.5px]">
                  {activeList.slice(0, 8).map((c, idx) => (
                    <span
                      key={c}
                      className={`rounded border px-1.5 py-0.5 ${
                        idx === 0
                          ? 'border-[#3B6AC9] bg-[#142341] text-[#93C5FD]'
                          : 'border-[#1E2534] bg-[#10141D] text-[#8E9BB2]'
                      }`}
                    >
                      0x{c.toString(16).padStart(2, '0')}
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </aside>
  );
}
