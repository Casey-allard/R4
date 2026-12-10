/**
 * Pure 4D Hopf Fibration (`S³ → S² × S¹`) Projection, Camera Orbit & Spatial Hit-Testing
 *
 * Decoupled from Canvas/React so projection geometry, phase metadata, and pointer hit-testing
 * are 100% deterministic and unit-testable.
 */

import type { TokenAuditRecord, TokenPhase } from './telemetry';

export interface HopfCameraState {
  readonly rotY: number;
  readonly rotX: number;
  readonly zoom: number;
}

export interface ProjectedHopfTokenNode {
  readonly index: number;
  readonly token: TokenAuditRecord;
  readonly sx: number;
  readonly sy: number;
  readonly depth: number;
  readonly radius: number;
}

export interface TokenPhaseVisual {
  readonly label: string;
  readonly shortLabel: string;
  readonly hex: string;
  readonly rgb: string;
  readonly textClass: string;
}

export const TOKEN_PHASE_META: Readonly<Record<TokenPhase, TokenPhaseVisual>> = {
  ingest: {
    label: 'Ingest & Context',
    shortLabel: 'Ingest',
    hex: '#38BDF8',
    rgb: '56, 189, 248',
    textClass: 'text-[#38BDF8]',
  },
  thought: {
    label: 'Thought Train',
    shortLabel: 'Thought',
    hex: '#818CF8',
    rgb: '129, 140, 248',
    textClass: 'text-[#818CF8]',
  },
  tool: {
    label: 'Tool Call',
    shortLabel: 'Tool',
    hex: '#F59E0B',
    rgb: '245, 158, 11',
    textClass: 'text-[#F59E0B]',
  },
  answer: {
    label: 'Final Answer',
    shortLabel: 'Answer',
    hex: '#34D399',
    rgb: '52, 211, 153',
    textClass: 'text-[#34D399]',
  },
};

export interface RadialShellRingSpec {
  readonly shellIndex: number;
  readonly normalizedRadius: number;
  readonly tokenCount: number;
  readonly isFrontier: boolean;
  readonly dominantPhase: TokenPhase;
}

export interface RadialShellLayout {
  readonly maxShell: number;
  readonly visibleShellCount: number;
  readonly shells: readonly RadialShellRingSpec[];
}

export interface Aliasing2DSummary {
  readonly distinctShellsCollapsed: number;
  readonly aliasedTokenIndices: ReadonlySet<number>;
  readonly collisionAngles: readonly number[];
}

/**
 * Computes the growing concentric radial shell layout from actual token & manifold data.
 * Shells grow outward monotonically as data accumulates (Shell 0 inner core -> Shell N frontier)
 * instead of wrapping onto a fixed 3-ring static cage.
 */
export function computeRadialShellLayout(
  tokens: readonly TokenAuditRecord[],
  manifoldRadialShell = 0
): RadialShellLayout {
  const counts = new Map<number, number>();
  const phaseCounts = new Map<number, Record<TokenPhase, number>>();

  let maxShell = Math.max(0, Math.floor(manifoldRadialShell));
  for (const tok of tokens) {
    const s = Math.max(0, Math.floor(tok.radialShell));
    if (s > maxShell) maxShell = s;
    counts.set(s, (counts.get(s) ?? 0) + 1);
    let pc = phaseCounts.get(s);
    if (!pc) {
      pc = { ingest: 0, thought: 0, tool: 0, answer: 0 };
      phaseCounts.set(s, pc);
    }
    pc[tok.phase]++;
  }

  // Also ensure growing data volume unlocks additional outer shells smoothly when shell index is low
  const dataDrivenShells = tokens.length > 0 ? Math.min(7, Math.floor(tokens.length / 10)) : 0;
  const effectiveMax = Math.min(7, Math.max(maxShell, dataDrivenShells));
  const visibleShellCount = Math.max(1, effectiveMax + 1);

  const shells: RadialShellRingSpec[] = [];
  for (let s = 0; s < visibleShellCount; s++) {
    // Inner shell starts compact at 0.34 and each new shell grows outward up to 1.12
    const step = visibleShellCount === 1 ? 0 : Math.min(0.145, 0.78 / Math.max(1, visibleShellCount - 1));
    const normalizedRadius = 0.34 + s * step;
    const pc = phaseCounts.get(s);
    let dominantPhase: TokenPhase = s === 0 ? 'ingest' : s === effectiveMax ? 'answer' : 'thought';
    if (pc) {
      let best = -1;
      for (const ph of ['ingest', 'thought', 'tool', 'answer'] as const) {
        if (pc[ph] > best) {
          best = pc[ph];
          dominantPhase = ph;
        }
      }
    }
    shells.push({
      shellIndex: s,
      normalizedRadius,
      tokenCount: counts.get(s) ?? 0,
      isFrontier: s === effectiveMax,
      dominantPhase,
    });
  }

  return {
    maxShell: effectiveMax,
    visibleShellCount,
    shells,
  };
}

/**
 * Computes the flat 2D planar angle for a token when the 4D radial fiber is ablated
 * (TurboQuant 2D radial-ablated collapse onto the single unit circle r = 1).
 */
export function computeAblated2DAngle(tok: TokenAuditRecord): number {
  const bx = tok.baseS2[0];
  const by = tok.baseS2[1];
  const bz = tok.baseS2[2];
  // Use base (x, y) planar direction, falling back to (x, z) if right at the pole
  if (Math.hypot(bx, by) > 1e-4) {
    return Math.atan2(by, bx);
  }
  return Math.atan2(bz, bx + 1e-3);
}

/**
 * Detects cross-shell state aliasing collisions in 2D Ablated mode:
 * tokens belonging to *different* 4D radial shells that collapse into the same 2D angular bin.
 */
export function compute2DAliasingSummary(tokens: readonly TokenAuditRecord[]): Aliasing2DSummary {
  const bins = new Map<number, { shells: Set<number>; indices: number[]; angleSum: number }>();
  const allShells = new Set<number>();
  const NUM_BINS = 24;

  for (const tok of tokens) {
    const sh = Math.max(0, Math.floor(tok.radialShell));
    allShells.add(sh);
    const angle = computeAblated2DAngle(tok);
    const norm = ((angle % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
    const binIdx = Math.floor((norm / (Math.PI * 2)) * NUM_BINS) % NUM_BINS;
    let entry = bins.get(binIdx);
    if (!entry) {
      entry = { shells: new Set(), indices: [], angleSum: 0 };
      bins.set(binIdx, entry);
    }
    entry.shells.add(sh);
    entry.indices.push(tok.index);
    entry.angleSum += angle;
  }

  const aliasedTokenIndices = new Set<number>();
  const collisionAngles: number[] = [];
  for (const entry of bins.values()) {
    if (entry.shells.size > 1 || entry.indices.length >= 3) {
      for (const idx of entry.indices) aliasedTokenIndices.add(idx);
      collisionAngles.push(entry.angleSum / entry.indices.length);
    }
  }

  return {
    distinctShellsCollapsed: Math.max(1, allShells.size),
    aliasedTokenIndices,
    collisionAngles,
  };
}

/**
 * Stereographically project a 4D point `(x1, x2, x3, x4)` on or near S³ into 2D screen coordinates
 * with depth `rz` for depth-sorting and hit-testing.
 */
export function projectHopfPoint4D(params: {
  readonly x1: number;
  readonly x2: number;
  readonly x3: number;
  readonly x4: number;
  readonly shellExpand: number;
  readonly camera: HopfCameraState;
  readonly cx: number;
  readonly cy: number;
  readonly baseScale: number;
}): { readonly sx: number; readonly sy: number; readonly rz: number } {
  const { x1, x2, x3, x4, shellExpand, camera, cx, cy, baseScale } = params;
  const denom = Math.max(0.45, 1.48 - x4);
  const px = (x1 / denom) * shellExpand;
  const py = (x2 / denom) * shellExpand;
  const pz = (x3 / denom) * shellExpand;

  const cosY = Math.cos(camera.rotY);
  const sinY = Math.sin(camera.rotY);
  const cosX = Math.cos(camera.rotX);
  const sinX = Math.sin(camera.rotX);

  const rx = px * cosY + pz * sinY;
  const rz1 = -px * sinY + pz * cosY;
  const ry = py * cosX - rz1 * sinX;
  const rz = py * sinX + rz1 * cosX;

  const persp = 2.65 / Math.max(0.8, 3.45 - rz * 0.42);
  const scale = baseScale * camera.zoom * persp;
  return {
    sx: cx + rx * scale,
    sy: cy + ry * scale,
    rz,
  };
}

/**
 * Project a full list of `TokenAuditRecord`s onto the viewport:
 * - In **4D Kept-Fibre** mode (`preserve4DFiber = true`), tokens expand outward across their true
 *   growing concentric radial shells on S³ → S² × S¹ with 4D stereographic depth.
 * - In **2D Ablated** mode (`preserve4DFiber = false`), the radial fiber and 3rd/4th dimensions
 *   collapse onto a true flat 2D planar unit circle (r = 1, rz = 0) so state aliasing is directly visible.
 */
export function projectTokenTrail4D(params: {
  readonly tokens: readonly TokenAuditRecord[];
  readonly preserve4DFiber: boolean;
  readonly camera: HopfCameraState;
  readonly cx: number;
  readonly cy: number;
  readonly baseScale: number;
  readonly selectedIndex?: number | null;
  readonly visibleUpToIndex?: number;
  readonly manifoldRadialShell?: number;
}): ProjectedHopfTokenNode[] {
  const {
    tokens,
    preserve4DFiber,
    camera,
    cx,
    cy,
    baseScale,
    selectedIndex = null,
    visibleUpToIndex,
    manifoldRadialShell = 0,
  } = params;
  const limit =
    visibleUpToIndex !== undefined
      ? Math.min(tokens.length, Math.max(0, visibleUpToIndex + 1))
      : tokens.length;

  const sliced = limit === tokens.length ? tokens : tokens.slice(0, limit);
  const layout = computeRadialShellLayout(sliced, manifoldRadialShell);
  const flatRadius = baseScale * camera.zoom * 0.92;

  const out: ProjectedHopfTokenNode[] = [];
  for (let i = 0; i < limit; i++) {
    const tok = tokens[i];
    const isSel = selectedIndex === tok.index;
    const isHead = i === limit - 1;
    const probBoost = Math.max(0, Math.min(1, tok.prob)) * 1.6;
    const radius = isSel ? 7.2 : isHead ? 5.6 : 2.8 + probBoost;

    if (!preserve4DFiber) {
      // True flat 2D radial-ablated collapse: all shells smash onto the 2D unit circle (r = 1, rz = 0)
      const theta = computeAblated2DAngle(tok);
      // Tiny sub-pixel deterministic jitter (<= 3% of radius) only so overlapped points remain inspectable
      const microOffset = ((tok.index % 3) - 1) * 0.018;
      const r = flatRadius * (1 + microOffset);
      out.push({
        index: tok.index,
        token: tok,
        sx: cx + Math.cos(theta) * r,
        sy: cy + Math.sin(theta) * r,
        depth: 0,
        radius,
      });
      continue;
    }

    // 4D Kept-Fibre: place token cleanly on its true growing radial shell
    const shellSlot = Math.min(layout.shells.length - 1, Math.max(0, Math.floor(tok.radialShell)));
    const shellExpand = layout.shells[shellSlot]?.normalizedRadius ?? 0.52;
    const x4 = Math.sin(tok.fiberPhaseRad) * 0.62;
    const { sx, sy, rz } = projectHopfPoint4D({
      x1: tok.baseS2[0],
      x2: tok.baseS2[1],
      x3: tok.baseS2[2],
      x4,
      shellExpand,
      camera,
      cx,
      cy,
      baseScale,
    });
    out.push({ index: tok.index, token: tok, sx, sy, depth: rz, radius });
  }
  return out;
}

/**
 * Spatial pointer hit-test over projected 4D Hopf token nodes.
 * Prefers the closest node within `hitRadiusPx`, breaking ties toward foreground depth (`rz`).
 */
export function findNearestHopfTokenNode(
  nodes: readonly ProjectedHopfTokenNode[],
  pointerX: number,
  pointerY: number,
  hitRadiusPx = 18
): ProjectedHopfTokenNode | null {
  let best: ProjectedHopfTokenNode | null = null;
  let bestScore = Number.POSITIVE_INFINITY;

  for (let i = 0; i < nodes.length; i++) {
    const node = nodes[i];
    const dist = Math.hypot(node.sx - pointerX, node.sy - pointerY);
    if (dist > hitRadiusPx) continue;
    // Slight preference for closer-to-camera nodes when two points overlap in 2D projection
    const score = dist - node.depth * 1.4;
    if (score < bestScore) {
      bestScore = score;
      best = node;
    }
  }
  return best;
}

/**
 * Clamp camera pitch and zoom cleanly during user drag/wheel interaction.
 */
export function clampHopfCamera(cam: HopfCameraState): HopfCameraState {
  return {
    rotY: cam.rotY,
    rotX: Math.max(-1.45, Math.min(1.45, cam.rotX)),
    zoom: Math.max(0.65, Math.min(2.4, cam.zoom)),
  };
}
