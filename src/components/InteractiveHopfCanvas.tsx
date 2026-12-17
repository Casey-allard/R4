import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { LiveManifoldSnapshot } from '../engine/d11Runtime';
import {
  clampHopfCamera,
  compute2DAliasingSummary,
  computeRadialShellLayout,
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
    let resizeRafId = 0;
    const ro = new ResizeObserver(() => {
      if (resizeRafId) cancelAnimationFrame(resizeRafId);
      resizeRafId = requestAnimationFrame(() => {
        resizeRafId = 0;
        resize();
      });
    });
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

      // Gently orbit in 4D mode when idle (never spin a flat 2D plane!)
      if (keep4D && rotate && !dragRef.current.active && hoveredIndexRef.current === null) {
        const speed = streaming ? 0.34 : mode === 'explorer' ? 0.11 : 0.15;
        cameraRef.current = {
          ...cameraRef.current,
          rotY: cameraRef.current.rotY + dt * speed,
        };
      }

      const cam = cameraRef.current;
      const cx = width * 0.5;
      const cy = height * 0.5;
      const minDim = Math.min(width, height);
      const baseScale = minDim * (mode === 'explorer' ? 0.32 : 0.31);

      const shellLayout = computeRadialShellLayout(toks, m.radialShell);
      const aliasing2D = !keep4D ? compute2DAliasingSummary(toks) : null;

      const themeCodeBg =
        (typeof document !== 'undefined'
          ? getComputedStyle(document.documentElement).getPropertyValue('--studio-code-bg').trim()
          : '') || '#070B14';

      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Theme-aligned deep obsidian/slate instrument background
      ctx.fillStyle = themeCodeBg;
      ctx.fillRect(0, 0, width, height);

      const bgGrad = ctx.createRadialGradient(cx, cy, minDim * 0.04, cx, cy, minDim * 0.62);
      if (keep4D) {
        bgGrad.addColorStop(0, streaming ? 'rgba(52, 211, 153, 0.16)' : 'rgba(56, 189, 248, 0.17)');
        bgGrad.addColorStop(0.55, 'rgba(30, 58, 138, 0.09)');
        bgGrad.addColorStop(1, 'rgba(7, 11, 20, 0)');
      } else {
        bgGrad.addColorStop(0, 'rgba(245, 158, 11, 0.12)');
        bgGrad.addColorStop(0.55, 'rgba(120, 53, 15, 0.05)');
        bgGrad.addColorStop(1, 'rgba(7, 11, 20, 0)');
      }
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, width, height);

      if (keep4D) {
        // =========================================================================
        // 4D KEPT-FIBRE MODE: Growing Concentric Radial Shells + Villarceau Fibers
        // =========================================================================
        const pulseWave = streaming ? 0.5 + 0.5 * Math.sin(now * 0.006) : 0.25;

        // 1. Concentric U(1) radial shell rings that visibly spawn & grow outward with data
        for (const shell of shellLayout.shells) {
          const rPx = baseScale * cam.zoom * shell.normalizedRadius * 0.96;
          const phaseMeta = TOKEN_PHASE_META[shell.dominantPhase];
          const isFrontier = shell.isFrontier;

          // Subtle concentric shell rim
          ctx.beginPath();
          ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
          ctx.strokeStyle = isFrontier
            ? `rgba(${streaming ? '74, 222, 128' : phaseMeta.rgb}, ${0.38 + pulseWave * 0.26})`
            : shell.tokenCount > 0
              ? `rgba(${phaseMeta.rgb}, 0.24)`
              : 'rgba(148, 163, 184, 0.11)';
          ctx.lineWidth = isFrontier ? (streaming ? 1.8 : 1.35) : 0.9;
          ctx.stroke();

          // Soft outer growth halo on the active frontier shell
          if (isFrontier && shellLayout.visibleShellCount > 1) {
            ctx.beginPath();
            ctx.arc(cx, cy, rPx + 4 + pulseWave * 4, 0, Math.PI * 2);
            ctx.strokeStyle = `rgba(${streaming ? '74, 222, 128' : '96, 165, 250'}, ${0.14 + pulseWave * 0.14})`;
            ctx.lineWidth = 1;
            ctx.stroke();
          }

          // Clean shell ring index tags (S0, S1, S2...) showing radial growth
          const showLabel =
            mode === 'explorer' ||
            isFrontier ||
            shell.shellIndex === 0 ||
            shellLayout.visibleShellCount <= 4;
          if (showLabel && rPx > 20) {
            ctx.font = '9.5px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
            ctx.fillStyle = isFrontier
              ? 'rgba(186, 230, 253, 0.85)'
              : 'rgba(148, 163, 184, 0.45)';
            const labelAng = -Math.PI * 0.25;
            const lx = cx + Math.cos(labelAng) * (rPx + 4);
            const ly = cy + Math.sin(labelAng) * (rPx + 4);
            ctx.fillText(`S${shell.shellIndex}`, lx, ly);
          }
        }

        // 2. 16-Root E8 Anchor Orbit halo + active 4-root polygon around the outermost shell
        const outerNorm = shellLayout.shells[shellLayout.shells.length - 1]?.normalizedRadius ?? 0.84;
        const e8Radius = baseScale * cam.zoom * Math.max(0.92, outerNorm + 0.12);
        const activeRootSet = new Set(m.e8Roots);
        const rootCoords: Array<[number, number]> = [];

        for (let r = 0; r < 16; r++) {
          const ang = (r / 16) * Math.PI * 2 - Math.PI / 2 + (m.cl06Frame / 64) * Math.PI * 0.5;
          const rx = cx + Math.cos(ang) * e8Radius;
          const ry = cy + Math.sin(ang) * e8Radius;
          rootCoords.push([rx, ry]);

          const isActive = activeRootSet.has(r);
          ctx.beginPath();
          ctx.arc(rx, ry, isActive ? 3.2 + pulseWave * 1.1 : 1.4, 0, Math.PI * 2);
          ctx.fillStyle = isActive
            ? `rgba(56, 189, 248, ${0.78 + pulseWave * 0.2})`
            : 'rgba(148, 163, 184, 0.22)';
          ctx.fill();
        }

        if (m.e8Roots.length === 4) {
          ctx.beginPath();
          for (let i = 0; i < 4; i++) {
            const [rx, ry] = rootCoords[m.e8Roots[i] & 15];
            if (i === 0) ctx.moveTo(rx, ry);
            else ctx.lineTo(rx, ry);
          }
          ctx.closePath();
          ctx.strokeStyle = `rgba(56, 189, 248, ${0.22 + pulseWave * 0.16})`;
          ctx.lineWidth = 1;
          ctx.stroke();
        }

        // 3. Nested Villarceau Hopf Fibers (S³ → S² × S¹) growing per active radial shell!
        const fiberSamples = mode === 'explorer' ? 40 : 28;
        const maxFiberLayers = Math.min(shellLayout.shells.length, mode === 'explorer' ? 6 : 4);
        const layerIndices: number[] = [];
        for (let i = 0; i < maxFiberLayers; i++) {
          const mapped =
            maxFiberLayers === 1
              ? 0
              : Math.round((i / (maxFiberLayers - 1)) * (shellLayout.shells.length - 1));
          if (!layerIndices.includes(mapped)) layerIndices.push(mapped);
        }

        for (let li = 0; li < layerIndices.length; li++) {
          const shell = shellLayout.shells[layerIndices[li]];
          const eta = 0.36 + (li / Math.max(1, layerIndices.length)) * 0.62;
          const cosEta = Math.cos(eta);
          const sinEta = Math.sin(eta);
          const fibersPerShell = mode === 'explorer' ? 10 : 7;
          const phaseRgb = TOKEN_PHASE_META[shell.dominantPhase].rgb;

          for (let f = 0; f < fibersPerShell; f++) {
            const theta = (f / fibersPerShell) * Math.PI * 2 + m.fiberPhaseRad * (li + 1) * 0.32;
            const isCl06 = shell.isFrontier && f === m.cl06Frame % fibersPerShell;
            const isIcosian = shell.isFrontier && f === m.icosianIndex % fibersPerShell;

            ctx.beginPath();
            for (let k = 0; k <= fiberSamples; k++) {
              const psi = (k / fiberSamples) * Math.PI * 2 + m.fiberPhaseRad;
              const x1 = cosEta * Math.cos(psi + theta);
              const x2 = cosEta * Math.sin(psi + theta);
              const x3 = sinEta * Math.cos(psi);
              const x4 = sinEta * Math.sin(psi);

              const pt = projectHopfPoint4D({
                x1,
                x2,
                x3,
                x4,
                shellExpand: shell.normalizedRadius,
                camera: cam,
                cx,
                cy,
                baseScale,
              });
              if (k === 0) ctx.moveTo(pt.sx, pt.sy);
              else ctx.lineTo(pt.sx, pt.sy);
            }

            if (isCl06) {
              ctx.strokeStyle = `rgba(${streaming ? '74, 222, 128' : '96, 165, 250'}, ${0.58 + pulseWave * 0.25})`;
              ctx.lineWidth = streaming ? 1.85 : 1.45;
            } else if (isIcosian) {
              ctx.strokeStyle = `rgba(56, 189, 248, ${0.36 + pulseWave * 0.16})`;
              ctx.lineWidth = 1.15;
            } else {
              ctx.strokeStyle = `rgba(${phaseRgb}, ${shell.isFrontier ? 0.22 : 0.13 + li * 0.025})`;
              ctx.lineWidth = 0.85;
            }
            ctx.stroke();
          }
        }
      } else {
        // =========================================================================
        // 2D ABLATED MODE (TurboQuant): True Flat 2D Planar Collapse (r = 1, rz = 0)
        // =========================================================================
        const flatRadius = baseScale * cam.zoom * 0.92;
        const gridHalf = Math.max(flatRadius * 1.24, minDim * 0.44);
        const gridStep = flatRadius * 0.46;

        // 1. Crisp 2D Cartesian plane grid
        ctx.save();
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.075)';
        ctx.lineWidth = 1;
        for (let g = -2; g <= 2; g++) {
          if (g === 0) continue;
          const offset = g * gridStep;
          ctx.beginPath();
          ctx.moveTo(cx + offset, cy - gridHalf);
          ctx.lineTo(cx + offset, cy + gridHalf);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(cx - gridHalf, cy + offset);
          ctx.lineTo(cx + gridHalf, cy + offset);
          ctx.stroke();
        }

        // Primary 2D x / y axes
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.26)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(cx - gridHalf, cy);
        ctx.lineTo(cx + gridHalf, cy);
        ctx.moveTo(cx, cy - gridHalf);
        ctx.lineTo(cx, cy + gridHalf);
        ctx.stroke();

        // Axis labels (Re / Im on flat 2D plane)
        ctx.font = '9.5px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
        ctx.fillStyle = 'rgba(251, 191, 36, 0.65)';
        ctx.fillText('+x (Re)', Math.min(width - 48, cx + flatRadius + 6), cy - 5);
        ctx.fillText('+y (Im)', cx + 5, Math.max(24, cy - flatRadius - 6));

        // 2. Faint dashed ghost rings showing ablated 4D shells that collapsed onto r = 1
        if (shellLayout.visibleShellCount > 1) {
          ctx.setLineDash([3, 4]);
          ctx.strokeStyle = 'rgba(245, 158, 11, 0.14)';
          ctx.lineWidth = 0.9;
          for (const shell of shellLayout.shells) {
            const ghostR = baseScale * cam.zoom * shell.normalizedRadius * 0.92;
            if (Math.abs(ghostR - flatRadius) < 6) continue;
            ctx.beginPath();
            ctx.arc(cx, cy, ghostR, 0, Math.PI * 2);
            ctx.stroke();
          }
          ctx.setLineDash([]);
        }

        // 3. Single flat 2D collapsed unit circle (r = 1, S¹)
        ctx.beginPath();
        ctx.arc(cx, cy, flatRadius, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.78)';
        ctx.lineWidth = 2;
        ctx.stroke();

        // Subtle angular sector ticks (every 30 deg) on the 2D unit circle
        for (let deg = 0; deg < 360; deg += 30) {
          const rad = (deg * Math.PI) / 180;
          ctx.beginPath();
          ctx.moveTo(cx + Math.cos(rad) * (flatRadius - 4), cy + Math.sin(rad) * (flatRadius - 4));
          ctx.lineTo(cx + Math.cos(rad) * (flatRadius + 4), cy + Math.sin(rad) * (flatRadius + 4));
          ctx.strokeStyle = 'rgba(245, 158, 11, 0.35)';
          ctx.lineWidth = 1;
          ctx.stroke();
        }

        // 4. Highlight 2D state-aliasing collision hotspots where distinct shells smash together
        if (aliasing2D && aliasing2D.collisionAngles.length > 0) {
          for (const ang of aliasing2D.collisionAngles) {
            const hx = cx + Math.cos(ang) * flatRadius;
            const hy = cy + Math.sin(ang) * flatRadius;
            ctx.beginPath();
            ctx.arc(hx, hy, mode === 'explorer' ? 12 : 9, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(245, 158, 11, 0.16)';
            ctx.fill();
            ctx.strokeStyle = 'rgba(251, 191, 36, 0.58)';
            ctx.lineWidth = 1;
            ctx.stroke();
          }
        }
        ctx.restore();
      }

      // 4. Project all visible geometric token points (4D growing shells vs flat 2D unit ring)
      const projected = projectTokenTrail4D({
        tokens: toks,
        preserve4DFiber: keep4D,
        camera: cam,
        cx,
        cy,
        baseScale,
        selectedIndex: selIdx,
        manifoldRadialShell: m.radialShell,
      });
      projectedNodesRef.current = projected;

      // 5. Draw geodesic trajectory connecting consecutive tokens colored by phase
      //    (In 4D mode, inter-shell climbs glow brighter; in 2D mode, flat chords cut across the 2D disc)
      if (projected.length > 1) {
        for (let i = 1; i < projected.length; i++) {
          const prev = projected[i - 1];
          const curr = projected[i];
          const meta = TOKEN_PHASE_META[curr.token.phase];
          const isAdjSelected =
            selIdx !== null && (prev.index === selIdx || curr.index === selIdx);
          const isShellClimb = keep4D && curr.token.radialShell !== prev.token.radialShell;

          ctx.strokeStyle = isAdjSelected
            ? `rgba(${meta.rgb}, 0.92)`
            : isShellClimb
              ? `rgba(186, 230, 253, ${mode === 'explorer' ? 0.62 : 0.52})`
              : !keep4D
                ? `rgba(245, 158, 11, ${mode === 'explorer' ? 0.28 : 0.24})`
                : `rgba(${meta.rgb}, ${mode === 'explorer' ? 0.46 : 0.4})`;
          ctx.lineWidth = isAdjSelected
            ? 2.2
            : isShellClimb
              ? 1.65
              : mode === 'explorer'
                ? 1.3
                : 1.1;
          ctx.beginPath();
          ctx.moveTo(prev.sx, prev.sy);
          ctx.lineTo(curr.sx, curr.sy);
          ctx.stroke();
        }
      }

      // 6. Depth-sorted clickable geometric token nodes (100% preserved in both 4D and 2D modes)
      const sortedByDepth = [...projected].sort((a, b) => a.depth - b.depth);
      const hovIdx = hoveredIndexRef.current;

      for (const node of sortedByDepth) {
        const meta = TOKEN_PHASE_META[node.token.phase];
        const isSel = selIdx === node.index;
        const isHov = hovIdx === node.index;
        const isSpecAccepted = node.token.speculativeStatus === 'draft_accepted';
        const isAliased = Boolean(aliasing2D?.aliasedTokenIndices.has(node.index));

        // Outer halo for selected, hovered, or 2D-aliased points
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
        } else if (isAliased) {
          ctx.beginPath();
          ctx.arc(node.sx, node.sy, node.radius + 2.5, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(251, 191, 36, 0.52)';
          ctx.lineWidth = 0.9;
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

      // 7. Mode & shell growth status watermark inside Explorer viewport
      if (mode === 'explorer') {
        ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
        ctx.fillStyle = keep4D ? 'rgba(148, 163, 184, 0.72)' : 'rgba(251, 191, 36, 0.85)';
        const statusText = keep4D
          ? `4D S³ → S² × S¹ · ${shellLayout.visibleShellCount} growing radial shell${shellLayout.visibleShellCount === 1 ? '' : 's'} (S0..S${shellLayout.maxShell})`
          : `2D Ablated Plane (r = 1) · ${aliasing2D?.distinctShellsCollapsed ?? 1} shells collapsed · ${aliasing2D?.aliasedTokenIndices.size ?? 0} aliased tokens`;
        ctx.fillText(statusText, 12, height - 12);
      }

      // 8. Selected token inline callout label inside explorer viewport
      if (mode === 'explorer' && selIdx !== null) {
        const selNode = projected.find((n) => n.index === selIdx);
        if (selNode) {
          const label = `#${selNode.index} "${formatTokenPieceDisplay(selNode.token.piece)}" · S${selNode.token.radialShell} · ${Math.round(selNode.token.prob * 100)}%`;
          ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
          const tw = ctx.measureText(label).width;
          const padX = 7;
          const boxW = tw + padX * 2;
          const boxH = 20;
          const lx = Math.min(width - boxW - 10, Math.max(10, selNode.sx + 14));
          const ly = Math.max(12, Math.min(height - boxH - 28, selNode.sy - 26));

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
      if (resizeRafId) cancelAnimationFrame(resizeRafId);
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
      if (propsRef.current.preserve4DFiber) {
        setIsDragging(true);
      }
    },
    []
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      const pos = getPointerPos(e);
      if (dragRef.current.active && propsRef.current.preserve4DFiber) {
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
              : preserve4DFiber
                ? 'cursor-grab'
                : 'cursor-crosshair'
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
