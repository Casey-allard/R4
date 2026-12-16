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
  widthPx?: number;
  embedded?: boolean;
  /** Live per-head write-gate values in Q8 (0..256) when running a V11 native model. */
  headBetaQ8?: readonly number[];
  /** Live normalized per-head memory RMS [0..1] when available. */
  headMemRms?: readonly number[];
  /** Optional label for the active memory engine (e.g. "V11-E Cubic Gate"). */
  nativeMemoryModeLabel?: string;
}

const ALL_256_CELLS: readonly number[] = Array.from({ length: 256 }, (_, i) => i);

const PHASE_LEGEND: readonly TokenPhase[] = ['ingest', 'thought', 'tool', 'answer'];

const Q10_HEAD_HALF_LIVES = ['1t', '2t', '3t', '7t', '14t', '44t', '177t', '709t'] as const;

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
  widthPx,
  embedded = false,
  headBetaQ8,
  headMemRms,
  nativeMemoryModeLabel,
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

  const headStripData = useMemo(() => {
    const hasNative = Array.isArray(headBetaQ8) && headBetaQ8.length >= 4;
    if (hasNative) {
      return Array.from({ length: 8 }, (_, h) => {
        const srcIdx = headBetaQ8.length <= 4 ? (h >> 1) % headBetaQ8.length : h % headBetaQ8.length;
        const beta = Math.max(0, Math.min(256, Math.round(headBetaQ8[srcIdx] ?? 128)));
        const rms = Math.max(0, Math.min(1, headMemRms?.[srcIdx] ?? beta / 256));
        return {
          head: `h${h}`,
          halfLife: Q10_HEAD_HALF_LIVES[h],
          beta,
          fillPct: Math.round((beta / 256) * 100),
          rmsPct: Math.round(rms * 100),
          isSlow: h >= 5,
        };
      });
    }
    const phase = selectedToken ? selectedToken.fiberPhaseRad : manifold.fiberPhaseRad;
    const frame = selectedToken ? selectedToken.cl06Frame : manifold.cl06Frame;
    const shell = selectedToken ? selectedToken.radialShell : manifold.radialShell;
    return Q10_HEAD_HALF_LIVES.map((halfLife, h) => {
      const wave = 0.5 + 0.38 * Math.sin(phase * (h * 0.45 + 1) + frame * 0.19 + shell * 0.7);
      const beta = Math.max(8, Math.min(248, Math.round(wave * 256)));
      return {
        head: `h${h}`,
        halfLife,
        beta,
        fillPct: Math.round((beta / 256) * 100),
        rmsPct: Math.round(wave * 85),
        isSlow: h >= 5,
      };
    });
  }, [headBetaQ8, headMemRms, selectedToken, manifold.fiberPhaseRad, manifold.cl06Frame, manifold.radialShell]);

  const isNativeHeadMode = Array.isArray(headBetaQ8) && headBetaQ8.length >= 4;

  return (
    <aside
      aria-label="Live Interactive 4D Hopf and CSR Admittance Panel"
      style={!embedded && widthPx ? { width: `${widthPx}px` } : undefined}
      className={
        embedded
          ? 'flex h-full w-full flex-col bg-transparent'
          : `flex h-full flex-col border-l border-white/[0.06] bg-[#090B0F]/78 backdrop-blur-2xl ${
              widthPx ? 'w-full lg:w-auto' : 'w-full lg:w-[320px] xl:w-[344px]'
            }`
      }
    >
      {/* Clean Header */}
      <div className="flex h-10 shrink-0 items-center justify-between border-b border-white/[0.06] px-3">
        {chatContent ? (
          <div className="flex items-center gap-0.5 rounded-lg bg-white/[0.03] p-0.5 ring-1 ring-inset ring-white/[0.05]" role="tablist" aria-label="Side panel view">
            <button
              type="button"
              role="tab"
              aria-selected={activeView === 'hopf'}
              onClick={() => setActiveView('hopf')}
              className={`flex items-center gap-1.5 rounded-md px-2 py-0.5 text-xs font-medium whitespace-nowrap transition-all ${
                activeView === 'hopf'
                  ? 'bg-white/[0.09] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                  : 'text-[#808A9E] hover:text-[#D2D7E0]'
              }`}
            >
              <Orbit className="h-3.5 w-3.5 text-[#38BDF8]" />
              <span>4D Hopf</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeView === 'chat'}
              onClick={() => setActiveView('chat')}
              className={`flex items-center gap-1.5 rounded-md px-2 py-0.5 text-xs font-medium whitespace-nowrap transition-all ${
                activeView === 'chat'
                  ? 'bg-white/[0.09] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                  : 'text-[#808A9E] hover:text-[#D2D7E0]'
              }`}
            >
              <MessageSquare className="h-3.5 w-3.5 text-[#38BDF8]" />
              <span>Agent</span>
            </button>
          </div>
        ) : (
          <div className="flex items-center gap-2">
            <Orbit className="h-3.5 w-3.5 text-[#38BDF8]" />
            <span className="text-xs font-medium text-[#E6ECF8]">4D Hopf</span>
          </div>
        )}

        <div className="flex items-center gap-1">
          <span className="mr-1 font-mono text-[10px] tabular-nums text-[#6B758B]">
            {isStreaming ? 'Live' : `f${activeFrame}`}
          </span>
          {onOpenTelemetry && (
            <button
              type="button"
              onClick={onOpenTelemetry}
              title="Open OpenTelemetry System & LLM Monitor"
              aria-label="Open OpenTelemetry System & LLM Monitor"
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-[#758096] transition-all hover:bg-white/[0.07] hover:text-[#38BDF8] active:scale-95"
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
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-[#758096] transition-all hover:bg-white/[0.07] hover:text-white active:scale-95"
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
          <div className="relative h-[236px] shrink-0 overflow-hidden border-b border-white/[0.05] bg-[#07090D]">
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
            <div className="pointer-events-none absolute inset-x-3 top-2.5 flex items-center justify-between font-mono text-[10px]">
              <span className={preserve4DFiber ? 'text-[#788194]' : 'text-[#FBBF24]/90'}>
                {preserve4DFiber ? 'S³ → S² × S¹' : '2D Ablated'}
              </span>
              <span className={`tabular-nums ${preserve4DFiber ? 'text-[#38BDF8]' : 'text-[#F59E0B]'}`}>
                {isStreaming ? 'Live' : `Shell ${activeShell}`}
              </span>
            </div>
            <div className="absolute inset-x-3 bottom-2.5 flex items-center justify-between font-mono text-[10px]">
              <button
                type="button"
                data-testid="hopf-side-toggle-4d"
                onClick={onToggle4DFiber}
                className={`transition-colors whitespace-nowrap ${
                  preserve4DFiber
                    ? 'text-[#38BDF8] hover:text-white'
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
                className="text-[#667085] transition-colors hover:text-white whitespace-nowrap"
              >
                Reset
              </button>
            </div>
          </div>

          {/* Phase Legend Strip */}
          <div className="flex items-center justify-between border-b border-white/[0.05] px-3 py-1.5 font-mono text-[10px]">
            {PHASE_LEGEND.map((phase) => {
              const meta = TOKEN_PHASE_META[phase];
              const count = displayTokens.filter((t) => t.phase === phase).length;
              return (
                <div key={phase} className="flex items-center gap-1.5 text-[#7E879A]">
                  <span
                    className="inline-block h-1.5 w-1.5 rounded-full"
                    style={{ backgroundColor: meta.hex }}
                  />
                  <span>{meta.shortLabel}</span>
                  <span className="tabular-nums text-[#535C6E]">{count}</span>
                </div>
              );
            })}
          </div>

          {/* Inline Selected Token Decision Inspector */}
          {selectedToken && (
            <div
              data-testid="hopf-side-token-inspector"
              className="border-b border-white/[0.05] bg-white/[0.02] px-3.5 py-2.5"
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
                <div className="mt-2.5 flex items-center justify-between border-t border-white/[0.05] pt-2">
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
          <div className="border-b border-white/[0.05] px-3.5 py-2 font-mono text-[10.5px] tabular-nums">
            <div className="flex items-center justify-between text-[#6E778B]">
              <span>S³</span>
              <span className="text-[#C8D1E3]">
                ({qa}, {qb}, {qc}, {qd})
              </span>
            </div>
            <div className="mt-1 flex items-center justify-between text-[#6E778B]">
              <span>Fiber · Icosian</span>
              <span className="text-[#C8D1E3]">
                {activeFiberDeg}° · #{activeIcosian}
              </span>
            </div>
          </div>

          {/* 8-Head Multi-Scale Memory & Write Gate (h0–h7) */}
          <div
            data-testid="hopf-v11-memory-strip"
            className="border-b border-white/[0.05] px-3.5 py-2.5"
          >
            <div className="mb-2 flex items-center justify-between gap-2">
              <span className="text-[11px] font-medium text-[#DDE5F4]">
                8-Head Memory &amp; Gate β(z)
              </span>
              <span
                className={`rounded px-1.5 py-0.5 font-mono text-[9.5px] ${
                  isNativeHeadMode
                    ? 'bg-[#34D399]/15 text-[#6EE7B7]'
                    : 'bg-white/[0.05] text-[#8490A7]'
                }`}
              >
                {nativeMemoryModeLabel || (isNativeHeadMode ? 'Native V11' : 'S¹ Proxy')}
              </span>
            </div>
            <div className="grid grid-cols-8 gap-1">
              {headStripData.map((hd) => {
                const openHigh = hd.beta >= 96;
                const barColor =
                  hd.head === 'h7'
                    ? openHigh
                      ? 'bg-[#34D399]'
                      : 'bg-[#38BDF8]/70'
                    : hd.isSlow
                      ? openHigh
                        ? 'bg-[#38BDF8]'
                        : 'bg-[#4E6B94]'
                      : openHigh
                        ? 'bg-[#64748B]'
                        : 'bg-[#333C4D]';
                return (
                  <div
                    key={hd.head}
                    title={`${hd.head} (Q10 HL ${hd.halfLife}): β_q8=${hd.beta}/256`}
                    className="flex flex-col items-center gap-1"
                  >
                    <span className="font-mono text-[9px] tabular-nums text-[#7C869B]">
                      {hd.beta}
                    </span>
                    <div className="flex h-9 w-full items-end overflow-hidden rounded-sm border border-white/[0.06] bg-[#0B0F18]">
                      <div
                        className={`w-full transition-all duration-150 ${barColor}`}
                        style={{ height: `${Math.max(8, hd.fillPct)}%` }}
                      />
                    </div>
                    <span
                      className={`font-mono text-[9px] ${
                        hd.head === 'h7' ? 'font-semibold text-[#6EE7B7]' : 'text-[#8994AA]'
                      }`}
                    >
                      {hd.head}
                    </span>
                    <span className="font-mono text-[8px] text-[#5C667A]">{hd.halfLife}</span>
                  </div>
                );
              })}
            </div>
          </div>

          {/* 256-Cell Sparse CSR Admittance Matrix (16×16 Integer Serving Grid) */}
          <div className="flex flex-1 flex-col gap-2.5 p-3.5">
            <div className="flex items-center justify-between gap-2">
              <div className="text-[11.5px] font-medium text-[#E6ECF8]">256-Cell CSR Admittance</div>
              <span className="shrink-0 font-mono text-[11px] tabular-nums text-[#38BDF8]">
                {admittedSet.size} / 256
              </span>
            </div>

            {/* 16×16 Prime-Zeta Sparse Grid — only admitted cells light up blue */}
            <div
              data-testid="csr-256-grid"
              onMouseLeave={() => setHoveredCell(null)}
              className="rounded-xl border border-white/[0.05] bg-[#07090D]/80 p-2"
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
                              : 'bg-[#121620]'
                      }`}
                    />
                  );
                })}
              </div>
            </div>

            {/* Live CSR Readout & Active Hex Cells */}
            <div className="space-y-1.5 pb-3 font-mono text-[10.5px] tabular-nums">
              <div className="flex items-center justify-between text-[#6E778B]">
                <span>
                  {hoveredCell !== null
                    ? `0x${hoveredCell.toString(16).padStart(2, '0')}`
                    : 'Scan Reduction'}
                </span>
                <span className="text-[#C8D1E3]">
                  {hoveredCell !== null
                    ? admittedSet.has(hoveredCell)
                      ? 'Admitted'
                      : recentSet.has(hoveredCell)
                        ? 'Recent trail'
                        : 'Pruned'
                    : `${scanReduction}× fewer cells`}
                </span>
              </div>

              {activeList.length > 0 && (
                <div className="truncate text-[10px] text-[#667085]">
                  {activeList.slice(0, 8).map((c, idx) => (
                    <span key={c}>
                      {idx > 0 && <span className="mx-1 text-[#2A3142]">·</span>}
                      <span className={idx === 0 ? 'text-[#38BDF8]' : 'text-[#8B95AA]'}>
                        0x{c.toString(16).padStart(2, '0')}
                      </span>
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
