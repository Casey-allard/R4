import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { LiveManifoldSnapshot } from '../engine/d11Runtime';
import {
  clampHopfCamera,
  findNearestHopfTokenNode,
  HopfCameraState,
  ProjectedHopfTokenNode,
  projectHopfPoint4D,
  projectTokenTrail4D,
  TOKEN_PHASE_META,
} from '../engine/hopfProjection';
import { TokenAuditRecord, TokenPhase } from '../engine/telemetry';

export interface InteractiveHopfCanvasProps {
  readonly variant: 'sidebar' | 'explorer';
  readonly manifold: LiveManifoldSnapshot;
  readonly tokens: readonly TokenAuditRecord[];
  readonly preserve4DFiber: boolean;
  readonly selectedTokenIndex: number | null;
  readonly onSelectToken: (token: TokenAuditRecord) => void;
  readonly phaseFilter?: TokenPhase | 'all';
  readonly visibleUpToIndex?: number;
  readonly isStreaming?: boolean;
  readonly autoRotate?: boolean;
  readonly cameraZoom?: number;
  readonly resetCameraSignal?: number;
  readonly paused?: boolean;
  readonly className?: string;
}

const DEFAULT_CAMERA: HopfCameraState = {
  rotY: 0.42,
  rotX: 0.34,
  zoom: 1.0,
};

const FIBRE_TORI = [
  { alpha: 0.36, count: 6, color: '56, 189, 248' }, // Ingest / cyan inner torus
  { alpha: 0.62, count: 8, color: '129, 140, 248' }, // Thought / indigo middle torus
  { alpha: 0.92, count: 8, color: '52, 211, 153' }, // Answer / emerald outer torus
] as const;

function formatTokenPieceDisplay(piece: string): string {
  if (piece === '\n') return '↵';
  if (piece === ' ') return '␣';
  const trimmed = piece.replace(/\n/g, '↵');
  return trimmed.length > 18 ? `${trimmed.slice(0, 17)}…` : trimmed;
}

export function InteractiveHopfCanvas({
  variant,
  manifold,
  tokens,
  preserve4DFiber,
  selectedTokenIndex,
  onSelectToken,
  phaseFilter = 'all',
  visibleUpToIndex,
  isStreaming = false,
  autoRotate = true,
  cameraZoom,
  resetCameraSignal = 0,
  paused = false,
  className = '',
}: InteractiveHopfCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Camera state stored in ref for butter-smooth 60fps Canvas rendering
  const cameraRef = useRef<HopfCameraState>({ ...DEFAULT_CAMERA });
  const projectedNodesRef = useRef<ProjectedHopfTokenNode[]>([]);
  const dragRef = useRef<{
    active: boolean;
    moved: boolean;
    startX: number;
    startY: number;
    startRotY: number;
    startRotX: number;
  }>({
    active: false,
    moved: false,
    startX: 0,
    startY: 0,
    startRotY: DEFAULT_CAMERA.rotY,
    startRotX: DEFAULT_CAMERA.rotX,
  });

  const [hoveredNode, setHoveredNode] = useState<ProjectedHopfTokenNode | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const hoveredIndexRef = useRef<number | null>(null);
  hoveredIndexRef.current = hoveredNode?.index ?? null;

  // Sync external zoom slider/buttons if supplied
  useEffect(() => {
    if (cameraZoom !== undefined) {
      cameraRef.current = clampHopfCamera({
        ...cameraRef.current,
        zoom: cameraZoom,
      });
    }
  }, [cameraZoom]);

  // Reset camera when parent requests it
  useEffect(() => {
    if (resetCameraSignal > 0) {
      cameraRef.current = {
        ...DEFAULT_CAMERA,
        zoom: cameraZoom ?? 1.0,
      };
    }
  }, [resetCameraSignal, cameraZoom]);

  // Filter tokens according to phaseFilter while preserving original token indices
  const visibleTokens = useMemo(() => {
    const capped =
      visibleUpToIndex !== undefined
        ? tokens.filter((t) => t.index <= visibleUpToIndex)
        : tokens;
    if (phaseFilter === 'all') return capped;
    return capped.filter((t) => t.phase === phaseFilter);
  }, [tokens, phaseFilter, visibleUpToIndex]);

  const propsRef = useRef({
    manifold,
    visibleTokens,
    preserve4DFiber,
    selectedTokenIndex,
    isStreaming,
    autoRotate,
    variant,
    paused,
  });
  propsRef.current = {
    manifold,
    visibleTokens,
    preserve4DFiber,
    selectedTokenIndex,
    isStreaming,
    autoRotate,
    variant,
    paused,
  };

  // Main requestAnimationFrame rendering loop for the interactive 4D Hopf manifold
  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let width = container.clientWidth || 320;
    let height = container.clientHeight || (variant === 'explorer' ? 400 : 230);
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    const resize = () => {
      if (!container) return;
      width = Math.max(160, container.clientWidth);
      height = Math.max(160, container.clientHeight);
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    let lastTs = performance.now();

    const draw = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
      lastTs = now;

      const {
        manifold: m,
        visibleTokens: toks,
        preserve4DFiber: keep4D,
        selectedTokenIndex: selIdx,
        isStreaming: streaming,
        autoRotate: rotate,
        variant: mode,
      } = propsRef.current;

      // Gently orbit when idle (pause while user drags or hovers a token so clicking is effortless)
      if (rotate && !dragRef.current.active && hoveredIndexRef.current === null) {
        const speed = streaming ? 0.32 : mode === 'explorer' ? 0.1 : 0.14;
        cameraRef.current = {
          ...cameraRef.current,
          rotY: cameraRef.current.rotY + dt * speed,
        };
      }

      const cam = cameraRef.current;
      const cx = width * 0.5;
      const cy = height * 0.5;
      const minDim = Math.min(width, height);
      const baseScale = minDim * (mode === 'explorer' ? 0.34 : 0.35);

      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Deep obsidian instrument background with subtle radial depth gradient
      ctx.fillStyle = '#080A0F';
      ctx.fillRect(0, 0, width, height);

      const bgGrad = ctx.createRadialGradient(cx, cy, minDim * 0.04, cx, cy, minDim * 0.62);
      bgGrad.addColorStop(0, 'rgba(30, 58, 138, 0.16)');
      bgGrad.addColorStop(0.55, 'rgba(15, 23, 42, 0.08)');
      bgGrad.addColorStop(1, 'rgba(8, 10, 15, 0)');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, width, height);

      // 1. Subtle U(1) radial shell rings + 16-root E8 calibration halo
      const haloRadius = baseScale * cam.zoom * 1.18;
      ctx.save();
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.11)';
      ctx.lineWidth = 1;
      for (const rMul of [0.48, 0.78, 1.06]) {
        ctx.beginPath();
        ctx.arc(cx, cy, haloRadius * rMul, 0, Math.PI * 2);
        ctx.stroke();
      }
      // 16 E8 root tick marks around outer circumference
      for (let r = 0; r < 16; r++) {
        const ang = (r / 16) * Math.PI * 2 - Math.PI / 2;
        const isActiveRoot = m.e8Roots.includes(r);
        const rIn = haloRadius * (isActiveRoot ? 1.02 : 1.045);
        const rOut = haloRadius * (isActiveRoot ? 1.11 : 1.08);
        ctx.strokeStyle = isActiveRoot
          ? 'rgba(96, 165, 250, 0.72)'
          : 'rgba(148, 163, 184, 0.18)';
        ctx.lineWidth = isActiveRoot ? 1.6 : 1;
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(ang) * rIn, cy + Math.sin(ang) * rIn);
        ctx.lineTo(cx + Math.cos(ang) * rOut, cy + Math.sin(ang) * rOut);
        ctx.stroke();
      }
      ctx.restore();

      // 2. Nested Clifford Torus Hopf Fibers (S³ → S² × S¹)
      const fiberSamples = mode === 'explorer' ? 40 : 28;
      const shellPulse = 1 + (m.radialShell % 4) * 0.03;

      for (const torus of FIBRE_TORI) {
        const cosA = Math.cos(torus.alpha);
        const sinA = Math.sin(torus.alpha);
        ctx.lineWidth = mode === 'explorer' ? 1.05 : 0.9;
        ctx.strokeStyle = `rgba(${torus.color}, ${mode === 'explorer' ? 0.16 : 0.19})`;

        for (let f = 0; f < torus.count; f++) {
          const beta = (f / torus.count) * Math.PI * 2;
          ctx.beginPath();
          for (let s = 0; s <= fiberSamples; s++) {
            const t = (s / fiberSamples) * Math.PI * 2;
            const phi1 = t;
            const phi2 = t + beta;
            const x1 = cosA * Math.cos(phi1);
            const x2 = cosA * Math.sin(phi1);
            const x3 = sinA * Math.cos(phi2);
            const x4 = keep4D ? sinA * Math.sin(phi2) : 0;

            const pt = projectHopfPoint4D({
              x1,
              x2,
              x3,
              x4,
              shellExpand: shellPulse,
              camera: cam,
              cx,
              cy,
              baseScale,
            });
            if (s === 0) ctx.moveTo(pt.sx, pt.sy);
            else ctx.lineTo(pt.sx, pt.sy);
          }
          ctx.stroke();
        }
      }

      // 3. Project all visible geometric token points onto S³
      const projected = projectTokenTrail4D({
        tokens: toks,
        preserve4DFiber: keep4D,
        camera: cam,
        cx,
        cy,
        baseScale,
        selectedIndex: selIdx,
      });
      projectedNodesRef.current = projected;

      // 4. Draw geodesic trajectory connecting consecutive tokens colored by phase
      if (projected.length > 1) {
        for (let i = 1; i < projected.length; i++) {
          const prev = projected[i - 1];
          const curr = projected[i];
          const meta = TOKEN_PHASE_META[curr.token.phase];
          const isAdjSelected =
            selIdx !== null && (prev.index === selIdx || curr.index === selIdx);
          ctx.strokeStyle = isAdjSelected
            ? `rgba(${meta.rgb}, 0.88)`
            : `rgba(${meta.rgb}, ${mode === 'explorer' ? 0.42 : 0.36})`;
          ctx.lineWidth = isAdjSelected ? 2.1 : mode === 'explorer' ? 1.35 : 1.15;
          ctx.beginPath();
          ctx.moveTo(prev.sx, prev.sy);
          ctx.lineTo(curr.sx, curr.sy);
          ctx.stroke();
        }
      }

      // 5. Depth-sorted clickable geometric token nodes
      const sortedByDepth = [...projected].sort((a, b) => a.depth - b.depth);
      const hovIdx = hoveredIndexRef.current;

      for (const node of sortedByDepth) {
        const meta = TOKEN_PHASE_META[node.token.phase];
        const isSel = selIdx === node.index;
        const isHov = hovIdx === node.index;
        const isSpecAccepted = node.token.speculativeStatus === 'draft_accepted';

        // Outer halo for selected, hovered, or high-confidence points
        if (isSel || isHov) {
          ctx.beginPath();
          ctx.arc(node.sx, node.sy, node.radius + (isSel ? 7 : 5), 0, Math.PI * 2);
          ctx.fillStyle = `rgba(${meta.rgb}, ${isSel ? 0.24 : 0.16})`;
          ctx.fill();

          ctx.beginPath();
          ctx.arc(node.sx, node.sy, node.radius + (isSel ? 4.5 : 3), 0, Math.PI * 2);
          ctx.strokeStyle = isSel ? '#FFFFFF' : meta.hex;
          ctx.lineWidth = isSel ? 1.5 : 1.1;
          ctx.stroke();
        }

        // Crosshair reticle lines in explorer mode for the selected token
        if (isSel && mode === 'explorer') {
          ctx.save();
          ctx.strokeStyle = `rgba(${meta.rgb}, 0.45)`;
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(node.sx - 22, node.sy);
          ctx.lineTo(node.sx - node.radius - 6, node.sy);
          ctx.moveTo(node.sx + node.radius + 6, node.sy);
          ctx.lineTo(node.sx + 22, node.sy);
          ctx.moveTo(node.sx, node.sy - 22);
          ctx.lineTo(node.sx, node.sy - node.radius - 6);
          ctx.moveTo(node.sx, node.sy + node.radius + 6);
          ctx.lineTo(node.sx, node.sy + 22);
          ctx.stroke();
          ctx.restore();
        }

        // Node fill
        ctx.beginPath();
        ctx.arc(node.sx, node.sy, isHov ? node.radius + 1.4 : node.radius, 0, Math.PI * 2);
        ctx.fillStyle = isSel ? '#FFFFFF' : meta.hex;
        ctx.fill();

        // Crisp subtle ring for speculatively-accepted tokens or selected node
        if (isSpecAccepted || isSel) {
          ctx.strokeStyle = isSel ? meta.hex : 'rgba(255, 255, 255, 0.72)';
          ctx.lineWidth = isSel ? 2 : 1;
          ctx.stroke();
        }
      }

      // 6. Selected token inline callout label inside explorer viewport
      if (mode === 'explorer' && selIdx !== null) {
        const selNode = projected.find((n) => n.index === selIdx);
        if (selNode) {
          const label = `#${selNode.index} "${formatTokenPieceDisplay(selNode.token.piece)}" · ${Math.round(selNode.token.prob * 100)}%`;
          ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
          const tw = ctx.measureText(label).width;
          const padX = 7;
          const boxW = tw + padX * 2;
          const boxH = 20;
          const lx = Math.min(width - boxW - 10, Math.max(10, selNode.sx + 14));
          const ly = Math.max(12, Math.min(height - boxH - 12, selNode.sy - 26));

          ctx.fillStyle = 'rgba(11, 14, 21, 0.92)';
          ctx.strokeStyle = TOKEN_PHASE_META[selNode.token.phase].hex;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(lx, ly, boxW, boxH, 4);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = '#F1F5F9';
          ctx.fillText(label, lx + padX, ly + 13.5);
        }
      }

      ctx.restore();
      if (!propsRef.current.paused) {
        rafId = requestAnimationFrame(draw);
      }
    };

    if (paused) {
      // Render a single crisp resting frame and release 100% of GPU/CPU frame budget
      draw(performance.now());
    } else {
      rafId = requestAnimationFrame(draw);
    }
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [variant, paused, selectedTokenIndex, visibleTokens.length, preserve4DFiber, cameraZoom, resetCameraSignal]);

  const getPointerPos = useCallback((e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    };
  }, []);

  const handlePointerDown = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      e.currentTarget.setPointerCapture(e.pointerId);
      dragRef.current = {
        active: true,
        moved: false,
        startX: e.clientX,
        startY: e.clientY,
        startRotY: cameraRef.current.rotY,
        startRotX: cameraRef.current.rotX,
      };
      setIsDragging(true);
    },
    []
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      const pos = getPointerPos(e);
      if (dragRef.current.active) {
        const dx = e.clientX - dragRef.current.startX;
        const dy = e.clientY - dragRef.current.startY;
        if (Math.hypot(dx, dy) > 4) {
          dragRef.current.moved = true;
        }
        cameraRef.current = clampHopfCamera({
          ...cameraRef.current,
          rotY: dragRef.current.startRotY + dx * 0.008,
          rotX: dragRef.current.startRotX + dy * 0.008,
        });
        return;
      }

      const hit = findNearestHopfTokenNode(
        projectedNodesRef.current,
        pos.x,
        pos.y,
        variant === 'explorer' ? 20 : 16
      );
      setHoveredNode((prev) => (prev?.index === hit?.index ? prev : hit));
    },
    [getPointerPos, variant]
  );

  const handlePointerUp = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      const wasMoved = dragRef.current.moved;
      dragRef.current.active = false;
      setIsDragging(false);

      if (!wasMoved) {
        const pos = getPointerPos(e);
        const hit = findNearestHopfTokenNode(
          projectedNodesRef.current,
          pos.x,
          pos.y,
          variant === 'explorer' ? 24 : 20
        );
        if (hit) {
          onSelectToken(hit.token);
        }
      }
    },
    [getPointerPos, onSelectToken, variant]
  );

  const handlePointerLeave = useCallback(() => {
    if (!dragRef.current.active) {
      setHoveredNode(null);
    }
  }, []);

  const handleWheel = useCallback(
    (e: React.WheelEvent<HTMLCanvasElement>) => {
      if (variant !== 'explorer') return;
      e.preventDefault();
      const delta = -e.deltaY * 0.0012;
      cameraRef.current = clampHopfCamera({
        ...cameraRef.current,
        zoom: cameraRef.current.zoom + delta,
      });
    },
    [variant]
  );

  return (
    <div
      ref={containerRef}
      className={`relative h-full w-full select-none overflow-hidden bg-[#080A0F] ${className}`}
    >
      <canvas
        ref={canvasRef}
        data-testid={
          variant === 'explorer'
            ? 'interactive-hopf-explorer-canvas'
            : 'interactive-hopf-sidebar-canvas'
        }
        data-token-count={visibleTokens.length}
        data-selected-token-index={selectedTokenIndex ?? ''}
        data-render-paused={paused ? 'true' : 'false'}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={handlePointerLeave}
        onWheel={handleWheel}
        className={`block h-full w-full touch-none ${
          isDragging
            ? 'cursor-grabbing'
            : hoveredNode
              ? 'cursor-pointer'
              : 'cursor-grab'
        }`}
      />

      {/* Hover HUD Tooltip */}
      {hoveredNode && !isDragging && (
        <div
          className="pointer-events-none absolute z-20 max-w-[230px] rounded border border-[#2B3345] bg-[#0B0E16]/95 px-2.5 py-2 font-mono text-[10.5px] shadow-xl backdrop-blur-sm"
          style={{
            left: `${Math.min(
              Math.max(10, hoveredNode.sx + 14),
              Math.max(10, (containerRef.current?.clientWidth ?? 300) - 235)
            )}px`,
            top: `${Math.max(10, hoveredNode.sy - 68)}px`,
          }}
        >
          <div className="flex items-center justify-between gap-3">
            <span
              className="font-semibold"
              style={{ color: TOKEN_PHASE_META[hoveredNode.token.phase].hex }}
            >
              {TOKEN_PHASE_META[hoveredNode.token.phase].shortLabel} #{hoveredNode.index}
            </span>
            <span className="tabular-nums text-[#E2E8F0]">
              {Math.round(hoveredNode.token.prob * 100)}%
            </span>
          </div>
          <div className="mt-0.5 truncate text-xs font-semibold text-white">
            &ldquo;{formatTokenPieceDisplay(hoveredNode.token.piece)}&rdquo;
          </div>
          <div className="mt-1 flex items-center justify-between gap-2 text-[10px] tabular-nums text-[#8B95A8]">
            <span>
              f{hoveredNode.token.cl06Frame} · s{hoveredNode.token.radialShell} ·{' '}
              {hoveredNode.token.cellHex}
            </span>
            <span>H {hoveredNode.token.entropyBits.toFixed(2)}b</span>
          </div>
        </div>
      )}
    </div>
  );
}
