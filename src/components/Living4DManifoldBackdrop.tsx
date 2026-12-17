import { useEffect, useRef } from 'react';
import { LiveManifoldSnapshot, LiveTokenEvent } from '../engine/d11Runtime';

interface Living4DManifoldBackdropProps {
  manifold: LiveManifoldSnapshot;
  intensity: 'live' | 'subtle' | 'off';
  pulseCounter: number;
  liveTokens?: readonly LiveTokenEvent[];
  isStreaming?: boolean;
  streamPhase?: 'thinking' | 'tool' | 'streaming' | 'done';
  heroStage?: boolean;
  chatSidebarOpen?: boolean;
  explorerOpen?: boolean;
  activeModelLabel?: string;
  embedded?: boolean;
  paused?: boolean;
}

/**
 * Real-Time 4D Hopf Fibration (`S³ → S² × S¹`) Hero Stage & Embedded Monitor.
 *
 * Driven 1:1 by the live UOR-R4 integer/ternary model state:
 * - Orientation & fiber twist come directly from the active `UnitS3Q30` quaternion `(a,b,c,d)`
 *   and `Cl(0,6)` holonomy frame.
 * - Supports both full-bleed viewport mode (Antigravity Agent homepage) and docked embedded
 *   window mode (`embedded={true}`) so the live 4D Hopf stays visible while working in Files,
 *   Models, Traces, or API views.
 */
export function Living4DManifoldBackdrop({
  manifold,
  intensity,
  pulseCounter,
  liveTokens = [],
  isStreaming = false,
  streamPhase = 'done',
  heroStage = false,
  chatSidebarOpen = true,
  explorerOpen = false,
  activeModelLabel = '',
  embedded = false,
  paused = false,
}: Living4DManifoldBackdropProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const renderFnRef = useRef<(() => void) | null>(null);

  const stateRef = useRef({
    manifold,
    intensity,
    liveTokens,
    isStreaming,
    streamPhase,
    heroStage,
    chatSidebarOpen,
    explorerOpen,
    activeModelLabel,
    embedded,
    paused,
    smoothRotY: 0.4,
    smoothRotX: 0.42,
    pulseEnergy: 0.85,
  });

  useEffect(() => {
    stateRef.current.manifold = manifold;
    stateRef.current.intensity = intensity;
    stateRef.current.liveTokens = liveTokens;
    stateRef.current.isStreaming = isStreaming;
    stateRef.current.streamPhase = streamPhase;
    stateRef.current.heroStage = heroStage;
    stateRef.current.chatSidebarOpen = chatSidebarOpen;
    stateRef.current.explorerOpen = explorerOpen;
    stateRef.current.activeModelLabel = activeModelLabel;
    stateRef.current.embedded = embedded;
    stateRef.current.paused = paused;
    stateRef.current.pulseEnergy = isStreaming ? 1.0 : heroStage || embedded ? 0.82 : 0.6;
    if (!paused && (typeof document === 'undefined' || !document.hidden)) {
      renderFnRef.current?.();
    }
  }, [
    manifold,
    intensity,
    pulseCounter,
    liveTokens,
    isStreaming,
    streamPhase,
    heroStage,
    chatSidebarOpen,
    explorerOpen,
    activeModelLabel,
    embedded,
    paused,
  ]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const getDimensions = () => {
      if (stateRef.current.embedded && canvas.parentElement) {
        const rect = canvas.parentElement.getBoundingClientRect();
        return { w: Math.max(120, Math.floor(rect.width)), h: Math.max(100, Math.floor(rect.height)) };
      }
      return { w: window.innerWidth, h: window.innerHeight };
    };

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const { w, h } = getDimensions();
      if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
      return { w, h };
    };

    const render = () => {
      const { w, h } = resize();
      const st = stateRef.current;
      const {
        manifold: m,
        intensity: mode,
        pulseEnergy: pulse,
        liveTokens: tokens,
        isStreaming: streaming,
        streamPhase: phase,
        heroStage: isHero,
        chatSidebarOpen: chatOpen,
        explorerOpen: expOpen,
        activeModelLabel: modelLabel,
        embedded: isEmbedded,
      } = st;

      ctx.clearRect(0, 0, w, h);

      if (mode === 'off') return;

      // Compute exact stage rectangle: centered inside parent when embedded, or unobstructed viewport
      const leftInset = isEmbedded ? 0 : w >= 1024 && expOpen ? 240 : 0;
      const rightInset = isEmbedded ? 0 : w >= 1024 && chatOpen ? 420 : 0;
      const topInset = isEmbedded ? 0 : 48;
      const stageW = Math.max(120, w - leftInset - rightInset);
      const stageH = Math.max(100, h - topInset);

      const cx = leftInset + stageW * 0.5;
      const cy = isHero ? topInset + stageH * 0.36 : topInset + stageH * 0.5;
      const baseScale = Math.min(stageW, stageH) * (isHero ? 0.31 : isEmbedded ? 0.43 : 0.34);

      const alphaMul =
        mode === 'live'
          ? isHero
            ? streaming
              ? 0.96
              : 0.78
            : isEmbedded
              ? 0.94
              : 0.48
          : 0.25;

      const qScale = 1 / (1 << 30);
      const qa = m.s3[0] * qScale;
      const qb = m.s3[1] * qScale;
      const qc = m.s3[2] * qScale;
      const qd = m.s3[3] * qScale;

      // 4D camera angles driven strictly by real UnitS3Q30 quaternion + Cl(0,6) frame
      const targetRotY =
        Math.atan2(qc, qa) * 1.15 + (m.cl06Frame / 64) * Math.PI * 2 + m.cumulativeWindingTurns * 0.35;
      const targetRotX =
        0.38 + Math.atan2(qd, Math.hypot(qa, qb)) * 0.65 + (m.icosianIndex / 120) * 0.45;

      st.smoothRotY += (targetRotY - st.smoothRotY) * 0.24;
      st.smoothRotX += (targetRotX - st.smoothRotX) * 0.24;

      const cosY = Math.cos(st.smoothRotY);
      const sinY = Math.sin(st.smoothRotY);
      const cosX = Math.cos(st.smoothRotX);
      const sinX = Math.sin(st.smoothRotX);

      // Telemetry-coupled manifold spectrum:
      //   · thinking -> Prism Violet (168, 85, 247)
      //   · tool     -> Emerald Mint (52, 211, 153)
      //   · active   -> Electric Sky (56, 189, 248)
      //   · 2D flat  -> Warm Amber   (245, 158, 11)
      const activeRgb = !m.preserve4DRadialFiber
        ? '245, 158, 11'
        : streaming && phase === 'thinking'
          ? '168, 85, 247'
          : streaming && phase === 'tool'
            ? '52, 211, 153'
            : '56, 189, 248';
      const secondaryRgb = !m.preserve4DRadialFiber
        ? '251, 191, 36'
        : phase === 'thinking'
          ? '99, 102, 241'
          : '139, 92, 246';

      const projectS3 = (
        x1: number,
        x2: number,
        x3: number,
        x4: number,
        shellExpand: number
      ): [number, number, number] => {
        const denom = Math.max(0.45, 1.48 - x4);
        const px = (x1 / denom) * shellExpand;
        const py = (x2 / denom) * shellExpand;
        const pz = (x3 / denom) * shellExpand;

        const rx = px * cosY + pz * sinY;
        const rz1 = -px * sinY + pz * cosY;
        const ry = py * cosX - rz1 * sinX;
        const rz = py * sinX + rz1 * cosX;

        const persp = 2.65 / (3.45 - rz * 0.42);
        return [cx + rx * baseScale * persp, cy + ry * baseScale * persp, rz];
      };

      ctx.save();

      // 0. Luminous liquid-glass nebula glow behind the Clifford torus
      if (isHero || isEmbedded) {
        const grad = ctx.createRadialGradient(cx, cy, baseScale * 0.06, cx, cy, baseScale * 1.48);
        grad.addColorStop(0, `rgba(${activeRgb}, ${(isHero ? 0.16 : 0.12) * alphaMul})`);
        grad.addColorStop(0.45, `rgba(${secondaryRgb}, ${(isHero ? 0.11 : 0.08) * alphaMul})`);
        grad.addColorStop(0.78, `rgba(99, 102, 241, ${0.045 * alphaMul})`);
        grad.addColorStop(1, 'rgba(4, 8, 20, 0)');
        ctx.fillStyle = grad;
        ctx.fillRect(leftInset, topInset, stageW, stageH);
      }

      // 1 & 2. 4D Growing Concentric Shells + Villarceau Fibers vs. True Flat 2D Planar Collapse
      if (m.preserve4DRadialFiber) {
        const maxShell = Math.min(7, Math.max(m.radialShell, Math.floor(m.trail.length / 10)));
        const shellCount = Math.max(2, maxShell + 1);
        for (let s = 0; s < shellCount; s++) {
          const step = Math.min(0.14, 0.72 / Math.max(1, shellCount - 1));
          const r = baseScale * (0.36 + s * step);
          const isCurrentShell = s === shellCount - 1;
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          ctx.strokeStyle = isCurrentShell
            ? `rgba(${activeRgb}, ${(0.28 + pulse * 0.24) * alphaMul})`
            : `rgba(148, 163, 184, ${(0.08 + (s / shellCount) * 0.07) * alphaMul})`;
          ctx.lineWidth = isCurrentShell ? (streaming ? 1.6 : 1.2) : 0.8;
          ctx.stroke();
        }

        // Villarceau Hopf fibers on nested Clifford tori growing outward with shellCount
        const torusLayers = Math.min(5, Math.max(2, shellCount));
        const fibersPerLayer = isHero ? 14 : 10;
        const fiberSteps = isHero ? 44 : 32;

        for (let layer = 0; layer < torusLayers; layer++) {
          const eta = 0.36 + (layer / Math.max(1, torusLayers)) * 0.62;
          const cosEta = Math.cos(eta);
          const sinEta = Math.sin(eta);
          const shellExpand = 0.46 + (layer / Math.max(1, torusLayers - 1)) * 0.58;

          for (let f = 0; f < fibersPerLayer; f++) {
            const theta = (f / fibersPerLayer) * Math.PI * 2 + m.fiberPhaseRad * (layer + 1) * 0.35;
            const isCl06Highlighted = f === m.cl06Frame % fibersPerLayer;
            const isIcosianHighlighted = f === m.icosianIndex % fibersPerLayer;

            ctx.beginPath();
            for (let k = 0; k <= fiberSteps; k++) {
              const psi = (k / fiberSteps) * Math.PI * 2 + m.fiberPhaseRad;
              const x1 = cosEta * Math.cos(psi + theta);
              const x2 = cosEta * Math.sin(psi + theta);
              const x3 = sinEta * Math.cos(psi);
              const x4 = sinEta * Math.sin(psi);
              const [sx, sy] = projectS3(x1, x2, x3, x4, shellExpand);
              if (k === 0) ctx.moveTo(sx, sy);
              else ctx.lineTo(sx, sy);
            }

            const layerPalette =
              layer === 0
                ? '56, 189, 248'
                : layer === 1
                  ? '99, 102, 241'
                  : layer === 2
                    ? '139, 92, 246'
                    : layer === 3
                      ? '168, 85, 247'
                      : '34, 211, 238';

            if (isCl06Highlighted) {
              ctx.strokeStyle = `rgba(${activeRgb}, ${(0.56 + pulse * 0.28) * alphaMul})`;
              ctx.lineWidth = streaming ? 1.9 : 1.45;
            } else if (isIcosianHighlighted) {
              ctx.strokeStyle = `rgba(251, 191, 36, ${(0.36 + pulse * 0.18) * alphaMul})`;
              ctx.lineWidth = 1.15;
            } else {
              ctx.strokeStyle = isHero
                ? `rgba(${layerPalette}, ${(0.12 + layer * 0.028) * alphaMul})`
                : `rgba(${layerPalette}, ${(0.11 + layer * 0.032) * alphaMul})`;
              ctx.lineWidth = 0.85;
            }
            ctx.stroke();
          }
        }

        // 3. 16-Root E8 Anchor Orbit halo + active 4-root polygon
        const e8Radius = baseScale * 1.14;
        const activeRootSet = new Set(m.e8Roots);
        const rootCoords: [number, number][] = [];

        for (let r = 0; r < 16; r++) {
          const ang = (r / 16) * Math.PI * 2 - Math.PI / 2 + (m.cl06Frame / 64) * Math.PI * 0.5;
          const rx = cx + Math.cos(ang) * e8Radius;
          const ry = cy + Math.sin(ang) * e8Radius;
          rootCoords.push([rx, ry]);

          const isActive = activeRootSet.has(r);
          if (isActive) {
            ctx.beginPath();
            ctx.arc(rx, ry, 7.5 + pulse * 2.5, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(${activeRgb}, ${(0.18 + pulse * 0.12) * alphaMul})`;
            ctx.fill();
          }
          ctx.beginPath();
          ctx.arc(rx, ry, isActive ? 4.2 + pulse * 1.6 : 1.9, 0, Math.PI * 2);
          ctx.fillStyle = isActive
            ? `rgba(125, 211, 252, ${(0.88 + pulse * 0.12) * alphaMul})`
            : `rgba(165, 180, 252, ${0.28 * alphaMul})`;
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
          ctx.strokeStyle = `rgba(${secondaryRgb}, ${(0.38 + pulse * 0.24) * alphaMul})`;
          ctx.lineWidth = 1.3;
          ctx.stroke();
        }
      } else {
        // True flat 2D Planar Ablation (Cartesian grid + single collapsed amber unit circle r = 1)
        const flatR = baseScale * 0.92;
        const half = flatR * 1.24;
        const step = flatR * 0.46;

        ctx.strokeStyle = `rgba(148, 163, 184, ${0.08 * alphaMul})`;
        ctx.lineWidth = 0.9;
        for (let g = -2; g <= 2; g++) {
          if (g === 0) continue;
          const off = g * step;
          ctx.beginPath();
          ctx.moveTo(cx + off, cy - half);
          ctx.lineTo(cx + off, cy + half);
          ctx.moveTo(cx - half, cy + off);
          ctx.lineTo(cx + half, cy + off);
          ctx.stroke();
        }

        ctx.strokeStyle = `rgba(245, 158, 11, ${0.3 * alphaMul})`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(cx - half, cy);
        ctx.lineTo(cx + half, cy);
        ctx.moveTo(cx, cy - half);
        ctx.lineTo(cx, cy + half);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(cx, cy, flatR, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(245, 158, 11, ${(0.68 + pulse * 0.22) * alphaMul})`;
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // 4. Real Live Hopf S³ Token Geodesic Trail (4D growing shells vs flat 2D unit circle)
      if (m.trail.length > 0) {
        const projected: Array<{
          x: number;
          y: number;
          z: number;
          piece?: string;
          shell: number;
        }> = [];
        const maxTrailShell = Math.max(1, m.radialShell, ...m.trail.map((p) => p.shell));
        const flatR = baseScale * 0.92;

        for (let i = 0; i < m.trail.length; i++) {
          const pt = m.trail[i];
          if (!m.preserve4DRadialFiber) {
            const theta = Math.hypot(pt.x, pt.y) > 1e-4 ? Math.atan2(pt.y, pt.x) : Math.atan2(pt.z, pt.x + 1e-3);
            projected.push({
              x: cx + Math.cos(theta) * flatR,
              y: cy + Math.sin(theta) * flatR,
              z: 0,
              piece: pt.piece,
              shell: pt.shell,
            });
            continue;
          }
          const expand = 0.36 + (Math.min(7, pt.shell) / Math.max(1, Math.min(7, maxTrailShell))) * 0.72;
          const [sx, sy, sz] = projectS3(
            pt.x,
            pt.y,
            pt.z,
            Math.sin(pt.phase) * 0.62,
            expand
          );
          projected.push({ x: sx, y: sy, z: sz, piece: pt.piece, shell: pt.shell });
        }

        // Draw age-tapered luminous segments along the real token path
        for (let i = 1; i < projected.length; i++) {
          const ageFrac = i / projected.length;
          const a = projected[i - 1];
          const b = projected[i];
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.strokeStyle = m.preserve4DRadialFiber
            ? `rgba(${ageFrac > 0.65 ? activeRgb : secondaryRgb}, ${(0.18 + ageFrac * (isHero ? 0.54 : 0.78)) * alphaMul})`
            : `rgba(245, 158, 11, ${(0.14 + ageFrac * 0.6) * alphaMul})`;
          ctx.lineWidth = 0.85 + ageFrac * (isHero ? 1.6 : 1.4);
          ctx.stroke();
        }

        // Draw glowing token nodes on the last 18 points
        const nodeStart = Math.max(0, projected.length - 18);
        for (let i = nodeStart; i < projected.length; i++) {
          const p = projected[i];
          const recency = (i - nodeStart + 1) / (projected.length - nodeStart);
          const isHead = i === projected.length - 1;
          ctx.beginPath();
          ctx.arc(p.x, p.y, isHead ? (streaming ? 6.5 : 5.2) : 1.8 + recency * 2.2, 0, Math.PI * 2);
          ctx.fillStyle = isHead
            ? m.preserve4DRadialFiber
              ? `rgba(134, 239, 172, ${0.98 * alphaMul})`
              : `rgba(253, 224, 71, ${0.98 * alphaMul})`
            : m.preserve4DRadialFiber
              ? `rgba(74, 222, 128, ${(0.25 + recency * 0.65) * alphaMul})`
              : `rgba(245, 158, 11, ${(0.25 + recency * 0.65) * alphaMul})`;
          ctx.fill();

          if (isHead && isHero) {
            ctx.beginPath();
            ctx.arc(p.x, p.y, 12 + pulse * 5, 0, Math.PI * 2);
            ctx.strokeStyle = m.preserve4DRadialFiber
              ? `rgba(74, 222, 128, ${(0.25 + pulse * 0.35) * alphaMul})`
              : `rgba(245, 158, 11, ${(0.25 + pulse * 0.35) * alphaMul})`;
            ctx.lineWidth = 1.25;
            ctx.stroke();
          }
        }

        // Render floating real-word labels on the Hero Stage (skipped in compact embedded window)
        if (isHero && !isEmbedded && mode === 'live') {
          const placedLabels: Array<[number, number]> = [];
          const labelStart = Math.max(0, projected.length - 10);
          ctx.font = '11.5px "JetBrains Mono", monospace';
          for (let i = projected.length - 1; i >= labelStart; i--) {
            const p = projected[i];
            const fallbackTok =
              i === projected.length - 1 ? tokens[tokens.length - 1]?.piece : undefined;
            const rawPiece = (p.piece ?? fallbackTok ?? '').replace(/↵/g, ' ').trim();
            if (!rawPiece) continue;

            // Skip overlapping labels so the canvas stays clean and serene
            const tooClose = placedLabels.some(
              ([lx, ly]) => Math.hypot(lx - p.x, ly - p.y) < 34
            );
            if (tooClose) continue;
            placedLabels.push([p.x, p.y]);

            const isHead = i === projected.length - 1;
            const recency = (i - labelStart + 1) / (projected.length - labelStart);
            ctx.fillStyle = isHead
              ? `rgba(241, 245, 249, ${0.95 * alphaMul})`
              : `rgba(186, 230, 253, ${(0.28 + recency * 0.52) * alphaMul})`;
            ctx.fillText(rawPiece.slice(0, 14), p.x + 10, p.y + 4);
            if (placedLabels.length >= 7) break;
          }
        }
      }

      // 5. Quiet, unboxed mathematical coordinate readout at bottom-left on full Hero Stage
      if (isHero && !isEmbedded && mode === 'live') {
        const bottomY = h - 20;
        const leftX = leftInset + 22;
        ctx.font = '11px "JetBrains Mono", monospace';
        ctx.fillStyle = 'rgba(148, 163, 184, 0.72)';
        const stateLine = `S³ (${qa.toFixed(2)}, ${qb.toFixed(2)}, ${qc.toFixed(2)}, ${qd.toFixed(2)})  ·  S¹ ${Math.round((m.fiberPhaseRad * 180) / Math.PI)}°  ·  shell ${m.radialShell}  ·  Cl(0,6) f${m.cl06Frame}`;
        ctx.fillText(stateLine, leftX, bottomY);
      }

      ctx.restore();
    };

    renderFnRef.current = render;
    render();
    window.addEventListener('resize', render);

    let ro: ResizeObserver | null = null;
    let resizeRafId = 0;
    if (typeof ResizeObserver !== 'undefined' && canvas.parentElement) {
      ro = new ResizeObserver(() => {
        if (resizeRafId) cancelAnimationFrame(resizeRafId);
        resizeRafId = requestAnimationFrame(() => {
          resizeRafId = 0;
          render();
        });
      });
      ro.observe(canvas.parentElement);
    }

    const timer = prefersReduced
      ? 0
      : window.setInterval(() => {
          const st = stateRef.current;
          if (st.paused || (typeof document !== 'undefined' && document.hidden)) return;
          if (st.pulseEnergy > 0.02 || st.isStreaming) {
            st.pulseEnergy = Math.max(0, st.pulseEnergy - (st.isStreaming ? 0.035 : 0.08));
            render();
          }
        }, 90);

    return () => {
      renderFnRef.current = null;
      window.removeEventListener('resize', render);
      if (resizeRafId) cancelAnimationFrame(resizeRafId);
      ro?.disconnect();
      if (timer) window.clearInterval(timer);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      data-testid={embedded ? 'docked-4d-hopf-canvas' : 'living-4d-manifold-canvas'}
      data-render-paused={paused ? 'true' : 'false'}
      aria-hidden="true"
      className={
        embedded
          ? `pointer-events-none block h-full w-full ${
              heroStage
                ? '[mask-image:radial-gradient(ellipse_78%_68%_at_50%_38%,black_28%,transparent_92%)]'
                : ''
            }`
          : 'pointer-events-none fixed inset-0 z-0 h-full w-full'
      }
    />
  );
}
