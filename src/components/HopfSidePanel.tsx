import { useEffect, useMemo, useState } from 'react';
import { Activity, ArrowUpRight, Maximize2, MessageSquare, Orbit } from 'lucide-react';
import { LiveManifoldSnapshot, LiveTokenEvent } from '../engine/d11Runtime';
import { TOKEN_PHASE_META } from '../engine/hopfProjection';
import {
  synthesizeHopfCoordinatesForToken,
  TokenAuditRecord,
  TokenPhase,
} from '../engine/telemetry';
import { InteractiveHopfCanvas } from './InteractiveHopfCanvas';

export type SidePanelView = 'hopf' | 'chat';

interface HopfSidePanelProps {
  manifold: LiveManifoldSnapshot;
  pulseCounter: number;
  liveTokens: readonly LiveTokenEvent[];
  turnTokens?: readonly TokenAuditRecord[];
  selectedTokenIndex?: number | null;
  onSelectToken?: (token: TokenAuditRecord) => void;
  onInspectTokenInTraces?: (token: TokenAuditRecord) => void;
  isStreaming: boolean;
  streamPhase: 'thinking' | 'tool' | 'streaming' | 'done';
  preserve4DFiber: boolean;
  onToggle4DFiber: () => void;
  onResetManifold: () => void;
  activeModelLabel: string;
  showExpandHopf?: boolean;
  onExpandHopf?: () => void;
  onOpenTelemetry?: () => void;
  paused?: boolean;
  chatContent?: React.ReactNode;
}

const ALL_256_CELLS: readonly number[] = Array.from({ length: 256 }, (_, i) => i);

const PHASE_LEGEND: readonly TokenPhase[] = ['ingest', 'thought', 'tool', 'answer'];

function formatPiece(piece: string): string {
  if (piece === '\n') return '↵';
  if (piece === ' ') return '␣';
  return piece.replace(/\n/g, '↵');
}

export function HopfSidePanel({
  manifold,
  liveTokens,
  turnTokens,
  selectedTokenIndex,
  onSelectToken,
  onInspectTokenInTraces,
  isStreaming,
  preserve4DFiber,
  onToggle4DFiber,
  onResetManifold,
  showExpandHopf = false,
  onExpandHopf,
  onOpenTelemetry,
  paused = false,
  chatContent,
}: HopfSidePanelProps) {
  const [activeView, setActiveView] = useState<SidePanelView>('hopf');
  const [hoveredCell, setHoveredCell] = useState<number | null>(null);
  const [localSelectedIdx, setLocalSelectedIdx] = useState<number | null>(null);
  const [resetCamSignal, setResetCamSignal] = useState(0);

  useEffect(() => {
    if (!chatContent && activeView === 'chat') {
      setActiveView('hopf');
    }
  }, [chatContent, activeView]);

  // Build interactive token records: prefer full-turn TokenAuditRecords when provided,
  // or synthesize geometric audit records on the fly from liveTokens while streaming.
  const displayTokens: readonly TokenAuditRecord[] = useMemo(() => {
    if (turnTokens && turnTokens.length > 0) {
      return turnTokens;
    }
    if (liveTokens.length === 0) return [];
    return liveTokens.map((tok, idx) => {
      const phase: TokenPhase = tok.kind === 'thought' ? 'thought' : 'answer';
      const geo = synthesizeHopfCoordinatesForToken({
        tokenId: tok.tokenId,
        index: idx,
        phase,
        prevFrame: tok.cl06Frame,
      });
      return {
        index: idx,
        spanId: `live-${idx}`,
        phase,
        tokenId: tok.tokenId,
        piece: tok.piece,
        timestampOffsetUs: idx * 420,
        durationUs: 420,
        prob: 0.78,
        entropyBits: 0.92,
        topCandidates: [
          { tokenId: tok.tokenId, piece: tok.piece, prob: 0.78, chosen: true },
        ],
        speculativeStatus: 'direct',
        ...geo,
        cellHex: tok.cellHex || geo.cellHex,
        cl06Frame: tok.cl06Frame,
        radialShell: tok.radialShell,
        fiberPhaseRad: (tok.phaseDeg * Math.PI) / 180,
        uorAddress: `uor://r4/cl06/f${tok.cl06Frame}/e8/r${geo.e8Roots[0]}/cell/${tok.cellHex || geo.cellHex}/s1/${tok.radialShell}/${phase}`,
        kappaDigest: `kappa:live${idx.toString(16)}`,
      };
    });
  }, [turnTokens, liveTokens]);

  const effectiveSelectedIdx =
    selectedTokenIndex !== undefined && selectedTokenIndex !== null
      ? selectedTokenIndex
      : localSelectedIdx;

  const selectedToken: TokenAuditRecord | null = useMemo(() => {
    if (displayTokens.length === 0) return null;
    if (effectiveSelectedIdx !== null) {
      const found = displayTokens.find((t) => t.index === effectiveSelectedIdx);
      if (found) return found;
    }
    return displayTokens[displayTokens.length - 1];
  }, [displayTokens, effectiveSelectedIdx]);

  const handleSelectToken = (token: TokenAuditRecord) => {
    setLocalSelectedIdx(token.index);
    onSelectToken?.(token);
  };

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
    for (const tok of displayTokens.slice(-20)) {
      const parsed = Number.parseInt(tok.cellHex.replace(/^0x/i, ''), 16);
      if (Number.isFinite(parsed)) {
        const idx = ((parsed % 256) + 256) % 256;
        recent.add(idx);
      }
    }

    let primary = ordered[0] ?? -1;
    if (selectedToken) {
      const parsed = Number.parseInt(selectedToken.cellHex.replace(/^0x/i, ''), 16);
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
  }, [manifold.admittedCells, displayTokens, selectedToken]);

  const openCount = Math.max(admittedSet.size, 1);
  const scanReduction = Math.max(1, Math.round(256 / openCount));

  const formatUnitQ = (v: number) => (Math.abs(v) > 2 ? v / 1073741824 : v).toFixed(2);
  const activeS3 = selectedToken ? selectedToken.s3 : manifold.s3;
  const qa = formatUnitQ(activeS3[0]);
  const qb = formatUnitQ(activeS3[1]);
  const qc = formatUnitQ(activeS3[2]);
  const qd = formatUnitQ(activeS3[3]);
  const activeFrame = selectedToken ? selectedToken.cl06Frame : manifold.cl06Frame;
  const activeShell = selectedToken ? selectedToken.radialShell : manifold.radialShell;
  const activeFiberDeg = Math.round(
    ((selectedToken ? selectedToken.fiberPhaseRad : manifold.fiberPhaseRad) * 180) / Math.PI
  );
  const activeIcosian = selectedToken ? selectedToken.icosianIndex : manifold.icosianIndex;

  return (
    <aside
      aria-label="Live Interactive 4D Hopf and CSR Admittance Panel"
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
            <span className="text-xs font-medium text-white">4D Hopf · Interactive</span>
          </div>
        )}

        <div className="flex items-center gap-1.5">
          <span className="font-mono text-[10.5px] tabular-nums text-[#7A8499]">
            {isStreaming ? 'Tracing' : `${displayTokens.length} tok · f${activeFrame}`}
          </span>
          {onOpenTelemetry && (
            <button
              type="button"
              onClick={onOpenTelemetry}
              title="Open OpenTelemetry System & LLM Monitor"
              aria-label="Open OpenTelemetry System & LLM Monitor"
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded text-[#848B9B] transition-colors hover:bg-[#1A1F2B] hover:text-[#38BDF8]"
            >
              <Activity className="h-3.5 w-3.5" />
            </button>
          )}
          {showExpandHopf && onExpandHopf && (
            <button
              type="button"
              onClick={onExpandHopf}
              title="Open full 4D Hopf Trace Explorer"
              aria-label="Open full 4D Hopf Trace Explorer"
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

      {/* Unified Interactive 4D Hopf + Selected Token Inspector + 256-Cell CSR Board */}
      {activeView === 'hopf' && (
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">
          {/* Interactive 4D Hopf Fibration Canvas */}
          <div className="relative h-[226px] shrink-0 overflow-hidden border-b border-[#1C1F28] bg-[#080A0F]">
            <InteractiveHopfCanvas
              variant="sidebar"
              manifold={manifold}
              tokens={displayTokens}
              preserve4DFiber={preserve4DFiber}
              selectedTokenIndex={selectedToken?.index ?? null}
              onSelectToken={handleSelectToken}
              isStreaming={isStreaming}
              autoRotate
              paused={paused}
              resetCameraSignal={resetCamSignal}
            />
            <div className="pointer-events-none absolute inset-x-3 top-2 flex items-center justify-between font-mono text-[10px]">
              <span className={preserve4DFiber ? 'text-[#8E96A8]' : 'text-[#FBBF24]/90'}>
                {preserve4DFiber ? 'S³ → S² × S¹ · Drag / Click node' : '2D Planar Collapse · r = 1'}
              </span>
              <span className={`tabular-nums ${preserve4DFiber ? 'text-[#7AA8FF]' : 'text-[#F59E0B]'}`}>
                {isStreaming
                  ? 'Live trace'
                  : preserve4DFiber
                    ? `Shell ${activeShell} · f${activeFrame}`
                    : `Collapsed · f${activeFrame}`}
              </span>
            </div>
            <div className="absolute inset-x-3 bottom-2 flex items-center justify-between font-mono text-[10.5px]">
              <button
                type="button"
                data-testid="hopf-side-toggle-4d"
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
                onClick={() => {
                  setLocalSelectedIdx(null);
                  setResetCamSignal((n) => n + 1);
                  onResetManifold();
                }}
                className="text-[#7A8499] transition-colors hover:text-white whitespace-nowrap"
              >
                Reset View
              </button>
            </div>
          </div>

          {/* Phase Legend Strip */}
          <div className="flex items-center justify-between border-b border-[#1C1F28] bg-[#0A0C12] px-3 py-1.5 font-mono text-[10px]">
            {PHASE_LEGEND.map((phase) => {
              const meta = TOKEN_PHASE_META[phase];
              const count = displayTokens.filter((t) => t.phase === phase).length;
              return (
                <div key={phase} className="flex items-center gap-1.5 text-[#9AA3B5]">
                  <span
                    className="inline-block h-1.5 w-1.5 rounded-full"
                    style={{ backgroundColor: meta.hex }}
                  />
                  <span>{meta.shortLabel}</span>
                  <span className="tabular-nums text-[#677084]">{count}</span>
                </div>
              );
            })}
          </div>

          {/* Inline Selected Token Decision Inspector */}
          {selectedToken && (
            <div
              data-testid="hopf-side-token-inspector"
              className="border-b border-[#1C1F28] bg-[#0E1118] px-3.5 py-2.5"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-1.5 font-mono text-[11px]">
                  <span
                    className="shrink-0 font-semibold"
                    style={{ color: TOKEN_PHASE_META[selectedToken.phase].hex }}
                  >
                    {TOKEN_PHASE_META[selectedToken.phase].shortLabel} #{selectedToken.index}
                  </span>
                  <span className="truncate font-semibold text-white">
                    &ldquo;{formatPiece(selectedToken.piece)}&rdquo;
                  </span>
                </div>
                <span className="shrink-0 font-mono text-[11px] font-medium tabular-nums text-[#E2E8F0]">
                  {Math.round(selectedToken.prob * 100)}% · H {selectedToken.entropyBits.toFixed(2)}b
                </span>
              </div>

              {/* Top-3 Candidate Runner-ups */}
              {selectedToken.topCandidates.length > 0 && (
                <div className="mt-2 space-y-1">
                  {selectedToken.topCandidates.slice(0, 3).map((cand, idx) => {
                    const pct = Math.max(2, Math.round(cand.prob * 100));
                    const isChosen = cand.chosen || cand.tokenId === selectedToken.tokenId;
                    return (
                      <div
                        key={`${cand.tokenId}-${idx}`}
                        className="grid grid-cols-12 items-center gap-2 font-mono text-[10.5px]"
                      >
                        <span
                          className={`col-span-5 truncate ${
                            isChosen ? 'font-semibold text-white' : 'text-[#848B9B]'
                          }`}
                        >
                          {formatPiece(cand.piece)}
                        </span>
                        <div className="col-span-5 h-1.5 overflow-hidden rounded-sm bg-[#1A1E29]">
                          <div
                            className="h-full transition-all"
                            style={{
                              width: `${pct}%`,
                              backgroundColor: isChosen
                                ? TOKEN_PHASE_META[selectedToken.phase].hex
                                : '#3B4559',
                            }}
                          />
                        </div>
                        <span className="col-span-2 text-right tabular-nums text-[#A7B0C2]">
                          {Math.round(cand.prob * 100)}%
                        </span>
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Quick action to jump directly into full Traces Explorer */}
              {onInspectTokenInTraces && (
                <div className="mt-2.5 flex items-center justify-between border-t border-[#1A1F2B] pt-2">
                  <span className="truncate font-mono text-[10px] text-[#7A8499]">
                    id {selectedToken.tokenId} · {selectedToken.cellHex}
                  </span>
                  <button
                    type="button"
                    data-testid="hopf-side-inspect-in-traces"
                    onClick={() => onInspectTokenInTraces(selectedToken)}
                    className="inline-flex items-center gap-1 font-mono text-[10.5px] font-medium text-[#7AA8FF] transition-colors hover:text-white whitespace-nowrap"
                  >
                    <span>Inspect in Traces</span>
                    <ArrowUpRight className="h-3 w-3" />
                  </button>
                </div>
              )}
            </div>
          )}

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
                {activeFiberDeg}° · #{activeIcosian}
              </span>
            </div>
          </div>

          {/* 256-Cell Sparse CSR Admittance Matrix (16×16 Integer Serving Grid) */}
          <div className="flex flex-1 flex-col gap-3 p-3.5">
            <div className="flex items-baseline justify-between gap-2">
              <div>
                <div className="text-xs font-medium text-white">256-Cell CSR Admittance</div>
                <div className="text-[11px] text-[#7D8596]">
                  Z/256Z sparse CSR admittance grid (routing telemetry)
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
                          ? 'Primary / Selected Token Cell'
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
            <div className="space-y-2 pb-4 font-mono text-[11px] tabular-nums">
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
                    : `${scanReduction}× fewer grid cells scanned`}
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
