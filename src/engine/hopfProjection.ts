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
 * Project a full list of `TokenAuditRecord`s onto the 2D Hopf viewport while keeping
 * deterministic radial shell expansion and phase-aware node sizing.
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
  } = params;
  const limit =
    visibleUpToIndex !== undefined
      ? Math.min(tokens.length, Math.max(0, visibleUpToIndex + 1))
      : tokens.length;

  const out: ProjectedHopfTokenNode[] = [];
  for (let i = 0; i < limit; i++) {
    const tok = tokens[i];
    // Blend base S² point with radial shell and subtle S¹ phase offset so closely-spaced
    // tokens remain visually distinct and individually clickable on the Clifford torus.
    const expand = preserve4DFiber ? 0.56 + (tok.radialShell % 6) * 0.115 : 0.72;
    const x4 = preserve4DFiber ? Math.sin(tok.fiberPhaseRad) * 0.62 : 0;
    const { sx, sy, rz } = projectHopfPoint4D({
      x1: tok.baseS2[0],
      x2: tok.baseS2[1],
      x3: tok.baseS2[2],
      x4,
      shellExpand: expand,
      camera,
      cx,
      cy,
      baseScale,
    });
    const isSel = selectedIndex === tok.index;
    const isHead = i === limit - 1;
    const probBoost = Math.max(0, Math.min(1, tok.prob)) * 1.6;
    const radius = isSel ? 7.2 : isHead ? 5.6 : 2.8 + probBoost;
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
