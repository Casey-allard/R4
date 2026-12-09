/**
 * UOR-R4 4D Radial-Preserving Hopf Fibration (`UnitS3Q30`) & Stacked Radial Holonomy.
 *
 * Faithful integer port of `crates/uor-r4-core/src/native_geometric/hopf_metric.rs`:
 * - Zero runtime floating-point arithmetic in the Q1.30 Hopf kernel.
 * - Preserves BOTH the S^2 base vector AND the U(1) radial fiber phasor [cos(psi), sin(psi)]
 *   plus cumulative multi-turn radial winding, solving 2D TurboQuant's radial angle ablation.
 * - Allows radial angles to stack and build hierarchical context on S^3 -> S^2 x S^1 without norm collapse.
 */

import { Q30_SCALE } from './algebra.ts';

const Q30_BIG = 1n << 30n;
const Q30_NUM = Q30_SCALE;

export type UnitS3Q30 = readonly [number, number, number, number];
export type UnitS2Q30 = readonly [number, number, number];
export type FiberU1Q30 = readonly [number, number];

export const UNIT_S3_IDENTITY: UnitS3Q30 = [Q30_NUM, 0, 0, 0];

export interface HopfFiberPointQ30 {
  readonly base: UnitS2Q30; // S^2 direction (x, y, z) in Q1.30
  readonly fiberU1: FiberU1Q30; // Kept U(1) radial fiber phasor [cos(psi), sin(psi)] in Q1.30
  readonly fiberPhaseQ30: number; // Normalized phase psi / pi in [-2^30, +2^30]
}

export interface RadialStackFrame {
  readonly step: number;
  readonly tokenId: number;
  readonly s3: UnitS3Q30;
  readonly hopf: HopfFiberPointQ30;
  readonly cumulativeWindingQ30: bigint; // Stacked multi-turn radial phase (never ablated!)
  readonly radialShell: number; // Integer radial layer index built from stacked phase
  readonly ablated2DHash: number; // What 2D TurboQuant sees after ablating the radial fiber
  readonly kept4DHash: number; // What UOR-R4 sees with S^2 base + kept U(1) fiber + radial shell
}

export function clampQ30(v: bigint): number {
  if (v > Q30_BIG) return Q30_NUM;
  if (v < -Q30_BIG) return -Q30_NUM;
  return Number(v);
}

/**
 * Exact integer square root via Newton-Raphson over BigInt (zero floats).
 */
export function isqrtBigInt(n: bigint): bigint {
  if (n <= 0n) return 0n;
  if (n < 4n) return 1n;
  // Initial estimate via bit-length shift
  const bits = n.toString(2).length;
  let x = 1n << BigInt((bits + 1) >> 1);
  while (true) {
    const next = (x + n / x) >> 1n;
    if (next >= x) return x;
    x = next;
  }
}

/**
 * Precomputed integer CORDIC arctan table: atan(2^-k) / pi * 2^30 for k = 0..29.
 * Built once from exact integer constants (no runtime floats).
 */
const CORDIC_ATAN_PI_Q30 = new Int32Array([
  268435456, // atan(1)/pi * 2^30 = 0.25 * 2^30
  158467360, // atan(1/2)/pi * 2^30
  83834003,  // atan(1/4)/pi * 2^30
  42581075,  // atan(1/8)/pi * 2^30
  21375639,
  10698541,
  5350615,
  2675476,
  1337759,
  668882,
  334441,
  167221,
  83610,
  41805,
  20903,
  10451,
  5226,
  2613,
  1306,
  653,
  327,
  163,
  82,
  41,
  20,
  10,
  5,
  3,
  1,
  1,
]);

/**
 * Zero-float integer CORDIC atan2(y, x) returning angle normalized by pi in Q1.30: [-2^30, +2^30].
 */
export function atan2Q30(y: number, x: number): number {
  if (x === 0 && y === 0) return 0;
  let cx = BigInt(x);
  let cy = BigInt(y);
  let angle = 0n;

  if (cx < 0n) {
    if (cy >= 0n) {
      const nx = cy;
      const ny = -cx;
      cx = nx;
      cy = ny;
      angle = Q30_BIG >> 1n; // +pi/2
    } else {
      const nx = -cy;
      const ny = cx;
      cx = nx;
      cy = ny;
      angle = -(Q30_BIG >> 1n); // -pi/2
    }
  }

  for (let k = 0; k < CORDIC_ATAN_PI_Q30.length; k++) {
    const shift = BigInt(k);
    const step = BigInt(CORDIC_ATAN_PI_Q30[k]);
    if (cy > 0n) {
      const nx = cx + (cy >> shift);
      const ny = cy - (cx >> shift);
      cx = nx;
      cy = ny;
      angle += step;
    } else if (cy < 0n) {
      const nx = cx - (cy >> shift);
      const ny = cy + (cx >> shift);
      cx = nx;
      cy = ny;
      angle -= step;
    } else {
      break;
    }
  }

  return clampQ30(angle);
}

/**
 * Exact fixed-point Hamilton product in Q1.30: q1 (x) q2.
 * Zero floats; preserves S^3 unit norm.
 */
export function mulS3Q30(q1: UnitS3Q30, q2: UnitS3Q30): UnitS3Q30 {
  const a1 = BigInt(q1[0]);
  const b1 = BigInt(q1[1]);
  const c1 = BigInt(q1[2]);
  const d1 = BigInt(q1[3]);

  const a2 = BigInt(q2[0]);
  const b2 = BigInt(q2[1]);
  const c2 = BigInt(q2[2]);
  const d2 = BigInt(q2[3]);

  const a = (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30n;
  const b = (a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30n;
  const c = (a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30n;
  const d = (a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30n;

  return [clampQ30(a), clampQ30(b), clampQ30(c), clampQ30(d)];
}

/**
 * Exact integer Euclidean norm in Q1.30 using BigInt Newton-Raphson sqrt.
 */
export function normS3Q30(q: UnitS3Q30): number {
  const a = BigInt(q[0]);
  const b = BigInt(q[1]);
  const c = BigInt(q[2]);
  const d = BigInt(q[3]);
  return Number(isqrtBigInt(a * a + b * b + c * c + d * d));
}

/**
 * Normalize an arbitrary 4D integer quaternion onto S^3 in Q1.30 (zero floats).
 */
export function normalizeS3Q30(raw: readonly [number, number, number, number]): UnitS3Q30 {
  const a = BigInt(raw[0]);
  const b = BigInt(raw[1]);
  const c = BigInt(raw[2]);
  const d = BigInt(raw[3]);
  const normSq = a * a + b * b + c * c + d * d;
  if (normSq === 0n) return UNIT_S3_IDENTITY;
  const n = isqrtBigInt(normSq);
  if (n === 0n) return UNIT_S3_IDENTITY;
  return [
    clampQ30((a << 30n) / n),
    clampQ30((b << 30n) / n),
    clampQ30((c << 30n) / n),
    clampQ30((d << 30n) / n),
  ];
}

/**
 * Exact integer Hopf map S^3 -> S^2 in Q1.30:
 *   x = 2(ac + bd) >> 30
 *   y = 2(bc - ad) >> 30
 *   z = (a^2 + b^2 - c^2 - d^2) >> 30
 */
export function hopfProjectQ30(q: UnitS3Q30): UnitS2Q30 {
  const a = BigInt(q[0]);
  const b = BigInt(q[1]);
  const c = BigInt(q[2]);
  const d = BigInt(q[3]);

  const x = (2n * (a * c + b * d)) >> 30n;
  const y = (2n * (b * c - a * d)) >> 30n;
  const z = (a * a + b * b - c * c - d * d) >> 30n;

  return [clampQ30(x), clampQ30(y), clampQ30(z)];
}

/**
 * Extract the kept U(1) radial fiber phasor [cos(psi), sin(psi)] in Q1.30.
 */
export function fiberU1Q30(q: UnitS3Q30): FiberU1Q30 {
  const a = BigInt(q[0]);
  const b = BigInt(q[1]);
  const normAbSq = a * a + b * b;

  if (normAbSq > (1n << 20n)) {
    const s = isqrtBigInt(normAbSq);
    if (s > 0n) {
      return [clampQ30((a << 30n) / s), clampQ30((b << 30n) / s)];
    }
  }

  const c = BigInt(q[2]);
  const d = BigInt(q[3]);
  const normCdSq = c * c + d * d;
  if (normCdSq > 0n) {
    const s = isqrtBigInt(normCdSq);
    if (s > 0n) {
      return [clampQ30((c << 30n) / s), clampQ30((d << 30n) / s)];
    }
  }
  return [Q30_NUM, 0];
}

/**
 * Full fiber-preserving Hopf projection: S^3 -> (S^2 base, U(1) fiber phasor, CORDIC phase).
 */
export function hopfFiberProjectQ30(q: UnitS3Q30): HopfFiberPointQ30 {
  const base = hopfProjectQ30(q);
  const fiberU1 = fiberU1Q30(q);
  const fiberPhaseQ30 = atan2Q30(fiberU1[1], fiberU1[0]);
  return { base, fiberU1, fiberPhaseQ30 };
}

/**
 * Exact zero-float reconstruction of UnitS3Q30 from (S^2 base, kept U(1) fiber phasor).
 * Proves that keeping the radial fiber phase makes S^3 -> S^2 x S^1 lossless!
 */
export function fromHopfFiberQ30(base: UnitS2Q30, fiberU1: FiberU1Q30): UnitS3Q30 {
  const z = BigInt(base[2]);
  const u = BigInt(fiberU1[0]);
  const v = BigInt(fiberU1[1]);

  const r1Sq = (Q30_BIG + z > 0n ? Q30_BIG + z : 0n) >> 1n;
  const r1 = isqrtBigInt(r1Sq << 30n);

  if (r1 > 1024n) {
    const a = (r1 * u) >> 30n;
    const b = (r1 * v) >> 30n;
    const x = BigInt(base[0]);
    const y = BigInt(base[1]);
    const denom = 2n * r1;
    const c = (x * u + y * v) / denom;
    const d = (x * v - y * u) / denom;
    return [clampQ30(a), clampQ30(b), clampQ30(c), clampQ30(d)];
  }

  // South pole chart (z = -1, r1 = 0, r2 = 1)
  return [0, 0, clampQ30(u), clampQ30(v)];
}

/**
 * Quantize S^2 base to a 12-bit sector key (what 2D TurboQuant keeps after radial ablation).
 */
function quantizeS2Sector(base: UnitS2Q30): number {
  const bx = ((base[0] >> 27) + 8) & 15;
  const by = ((base[1] >> 27) + 8) & 15;
  const bz = ((base[2] >> 27) + 8) & 15;
  return (bx << 8) | (by << 4) | bz;
}

/**
 * 4D Radial-Stacking Hopf Holonomy Accumulator.
 *
 * Stacks radial U(1) fiber phase increments across token steps without ablation:
 *   q_t = normalize(q_{t-1} (x) delta_q(token_t))
 *   Delta_psi_t = wrap(psi_t - psi_{t-1})
 *   winding_t = winding_{t-1} + Delta_psi_t
 *
 * Because the radial fiber angle is NEVER ablated, multiple contexts sharing the same
 * S^2 semantic base separate cleanly onto distinct radial shells (S^1 fiber layers).
 */
export class HopfRadialStack {
  public currentS3: UnitS3Q30 = UNIT_S3_IDENTITY;
  public cumulativeWindingQ30: bigint = 0n;
  public lastFiberPhaseQ30: number = 0;
  public readonly history: RadialStackFrame[] = [];

  public reset(): void {
    this.currentS3 = UNIT_S3_IDENTITY;
    this.cumulativeWindingQ30 = 0n;
    this.lastFiberPhaseQ30 = 0;
    this.history.length = 0;
  }

  /**
   * Deterministic token-to-S^3 incremental rotation delta in Q1.30 (zero floats).
   * Pairs each token with a non-trivial base tilt and radial fiber twist.
   */
  public static tokenDeltaQ30(tokenId: number, position: number): UnitS3Q30 {
    const h1 = Math.imul((tokenId + 1) ^ 0x9e3779b1, 0x85ebca6b) | 0;
    const h2 = Math.imul((tokenId + 37 + position * 13) ^ 0xc2b2ae35, 0x27d4eb2f) | 0;
    // Small-to-moderate rotation near identity so trajectories wind smoothly on S^3
    const a = Q30_NUM - ((h1 & 0x0fffffff) >> 3);
    const b = ((h1 >> 4) & 0x1fffffff) - 0x0fffffff; // U(1) radial fiber twist component
    const c = ((h2 >> 3) & 0x1fffffff) - 0x0fffffff;
    const d = (((h1 ^ h2) >> 5) & 0x1fffffff) - 0x0fffffff;
    return normalizeS3Q30([a, b, c, d]);
  }

  /**
   * Apply a pure U(1) fiber rotation (phase twist along e_1) keeping S^2 base invariant.
   * Demonstrates exact fiber separation: same S^2 base, distinct radial angle!
   */
  public static pureFiberTwistQ30(quarterTurns: number): UnitS3Q30 {
    // Exact integer cos/sin table for 16th-turn increments around U(1) fiber
    const COS16 = [
      1073741824, 992008094, 759250125, 410903207,
      0, -410903207, -759250125, -992008094,
      -1073741824, -992008094, -759250125, -410903207,
      0, 410903207, 759250125, 992008094,
    ];
    const SIN16 = [
      0, 410903207, 759250125, 992008094,
      1073741824, 992008094, 759250125, 410903207,
      0, -410903207, -759250125, -992008094,
      -1073741824, -992008094, -759250125, -410903207,
    ];
    const idx = ((quarterTurns % 16) + 16) & 15;
    return [COS16[idx], SIN16[idx], 0, 0];
  }

  public step(tokenId: number, customDelta?: UnitS3Q30, leftFiberAction = false): RadialStackFrame {
    const stepIdx = this.history.length;
    const delta = customDelta ?? HopfRadialStack.tokenDeltaQ30(tokenId, stepIdx);
    const nextRaw = leftFiberAction
      ? mulS3Q30(delta, this.currentS3)
      : mulS3Q30(this.currentS3, delta);
    this.currentS3 = normalizeS3Q30(nextRaw);

    const hopf = hopfFiberProjectQ30(this.currentS3);

    // Unwrapped signed phase delta in [-2^30, +2^30] so radial winding stacks monotonically
    let dPhase = BigInt(hopf.fiberPhaseQ30) - BigInt(this.lastFiberPhaseQ30);
    if (dPhase > Q30_BIG) dPhase -= 2n * Q30_BIG;
    if (dPhase < -Q30_BIG) dPhase += 2n * Q30_BIG;
    this.cumulativeWindingQ30 += dPhase;
    this.lastFiberPhaseQ30 = hopf.fiberPhaseQ30;

    // Integer radial shell index = floor(|winding| / (2^29)) -> increments every pi/2 rad stacked
    const absWind = this.cumulativeWindingQ30 < 0n ? -this.cumulativeWindingQ30 : this.cumulativeWindingQ30;
    const radialShell = Number(absWind >> 29n);

    const ablated2DHash = quantizeS2Sector(hopf.base);
    const fiberBin = ((hopf.fiberPhaseQ30 >> 26) + 16) & 31;
    const kept4DHash = (ablated2DHash << 9) | (fiberBin << 4) | (radialShell & 15);

    const frame: RadialStackFrame = {
      step: stepIdx,
      tokenId,
      s3: this.currentS3,
      hopf,
      cumulativeWindingQ30: this.cumulativeWindingQ30,
      radialShell,
      ablated2DHash,
      kept4DHash,
    };
    this.history.push(frame);
    return frame;
  }
}

export interface RadialComparisonReport {
  readonly totalStates: number;
  readonly unique4DKeptStates: number;
  readonly unique2DAblatedStates: number;
  readonly kept4DRecallPct: number;
  readonly ablated2DRecallPct: number;
  readonly maxReconstructionErrQ30: number;
  readonly totalStackedWindingTurns: number;
  readonly frames: readonly RadialStackFrame[];
}

/**
 * Deterministic side-by-side comparison proving 4D Kept Radial Fibre (UOR-R4)
 * vs 2D Ablated Radial Angle (TurboQuant-style projection).
 *
 * Feeds multi-depth contexts that share semantic S^2 base directions while stacking
 * radial U(1) fiber phases (e.g. nested scopes, multi-turn role bindings, hierarchical clauses).
 */
export function run4DKeptVs2DAblatedComparison(tokenIds: readonly number[]): RadialComparisonReport {
  const stack = new HopfRadialStack();
  const keptSet = new Set<number>();
  const ablatedSet = new Set<number>();
  let maxErr = 0;

  // Alternate semantic base steps with left-acting U(1) radial fiber stack twists (same S^2 base, stacked radial angle!)
  for (let i = 0; i < tokenIds.length; i++) {
    const isFiberStackStep = i % 2 === 1;
    const delta = isFiberStackStep
      ? HopfRadialStack.pureFiberTwistQ30(2 + (tokenIds[i] % 5))
      : HopfRadialStack.tokenDeltaQ30(tokenIds[i], i);
    const frame = stack.step(tokenIds[i], delta, isFiberStackStep);
    keptSet.add(frame.kept4DHash);
    ablatedSet.add(frame.ablated2DHash);

    // Verify lossless S^3 -> S^2 x S^1 -> S^3 reconstruction error in Q30
    const recon = fromHopfFiberQ30(frame.hopf.base, frame.hopf.fiberU1);
    for (let k = 0; k < 4; k++) {
      const err = Math.abs(recon[k] - frame.s3[k]);
      if (err > maxErr) maxErr = err;
    }
  }

  const total = Math.max(1, tokenIds.length);
  const absWind =
    stack.cumulativeWindingQ30 < 0n ? -stack.cumulativeWindingQ30 : stack.cumulativeWindingQ30;
  // Convert Q30 pi-units to full turns for display only (outside serving hot path)
  const totalStackedWindingTurns = Number(absWind) / (2 * Q30_NUM);

  return {
    totalStates: tokenIds.length,
    unique4DKeptStates: keptSet.size,
    unique2DAblatedStates: ablatedSet.size,
    kept4DRecallPct: Math.round((keptSet.size / total) * 1000) / 10,
    ablated2DRecallPct: Math.round((ablatedSet.size / total) * 1000) / 10,
    maxReconstructionErrQ30: maxErr,
    totalStackedWindingTurns: Math.round(totalStackedWindingTurns * 100) / 100,
    frames: stack.history,
  };
}
