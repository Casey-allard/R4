/**
 * UOR-R4 Softmax-Free Attention & Memory Replacements:
 * - PositionHolonomyV1: exact Cl(0,6) prefix scan F_{p,b} = COMPOSE[u_{p,b} * 64 + F_{p-1,b}]
 * - Theorem 4.1 Sign-Code Hamming Kernel: <a, b> = n - 2 * popcount(a XOR b)
 * - Epanechnikov Sparsemax Kernel (1 - u^2)_+ in fixed-point integer arithmetic (ZERO exp() / softmax!)
 * - Causal Dyadic Walsh-Hadamard Mixing (pure add/subtract butterfly, ZERO multiplies!)
 * - Route, Flock, and Relation Reads with kept-fibre Hopf phase coherence
 * - Unbounded Exact Addressed Clifford Object Store (honors Theorem 3.1 rank bound: zero crosstalk)
 */

import { CL06, applyCl06Frame8D, orbitRootSnapN } from './algebra.ts';
import { CODEBOOK } from './codebook.ts';
import type { HopfFiberPointQ30 } from './hopf.ts';

/**
 * Fast 32-bit SWAR popcount (pure integer bit ops).
 */
export function popcount32(x: number): number {
  let v = x >>> 0;
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return (Math.imul((v + (v >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24);
}

/**
 * Theorem 4.1 Sign-Code Hamming Inner Product over 64-bit sign codes:
 *   <a, b> = 64 - 2 * popcount(a XOR b) in [-64, +64]
 */
export function hammingSignInnerProduct64(
  aLo: number,
  aHi: number,
  bLo: number,
  bHi: number
): number {
  const dist = popcount32(aLo ^ bLo) + popcount32(aHi ^ bHi);
  return 64 - (dist << 1);
}

/**
 * Exact Integer Epanechnikov Sparsemax (Martins & Astudillo / READ-MATH Section 1):
 * Projects integer scores z onto the probability simplex in Q15 fixed-point (sum = 32768)
 * using exact piecewise-linear thresholding w_j = max(0, z_j - tau).
 * ZERO exponentials, ZERO floating-point math, exact sparse zeros outside support!
 */
export const SPARSEMAX_UNIT = 32768; // Q15 sum = 1.0

export function integerSparsemaxQ15(scores: Int32Array | readonly number[]): {
  weightsQ15: Int32Array;
  supportSize: number;
  thresholdQ15: number;
} {
  const n = scores.length;
  const weightsQ15 = new Int32Array(n);
  if (n === 0) return { weightsQ15, supportSize: 0, thresholdQ15: 0 };
  if (n === 1) {
    weightsQ15[0] = SPARSEMAX_UNIT;
    return { weightsQ15, supportSize: 1, thresholdQ15: scores[0] - SPARSEMAX_UNIT };
  }

  // Sort scores descending (small context window or top-K candidate shortlist)
  const sorted = new Int32Array(n);
  for (let i = 0; i < n; i++) sorted[i] = scores[i] | 0;
  sorted.sort((a, b) => b - a);

  // Scale raw scores to Q15 domain (shift left by 8 -> score unit = 1/128 of simplex mass)
  let cumSum = 0;
  let k = 1;
  for (let i = 0; i < n; i++) {
    const zScaled = sorted[i] << 8;
    cumSum += zScaled;
    const lhs = SPARSEMAX_UNIT + (i + 1) * zScaled;
    if (lhs > cumSum) {
      k = i + 1;
    } else {
      break;
    }
  }

  let topKSum = 0;
  for (let i = 0; i < k; i++) topKSum += sorted[i] << 8;
  const tau = Math.trunc((topKSum - SPARSEMAX_UNIT) / k);

  let total = 0;
  let maxIdx = 0;
  let maxWeight = -1;
  let supportSize = 0;
  for (let i = 0; i < n; i++) {
    const diff = (scores[i] << 8) - tau;
    if (diff > 0) {
      weightsQ15[i] = diff;
      total += diff;
      supportSize++;
      if (diff > maxWeight) {
        maxWeight = diff;
        maxIdx = i;
      }
    }
  }

  // Exact integer remainder adjustment so sum(weightsQ15) === 32768 identically
  if (total !== SPARSEMAX_UNIT && n > 0) {
    weightsQ15[maxIdx] += SPARSEMAX_UNIT - total;
  }

  return { weightsQ15, supportSize, thresholdQ15: tau };
}

/**
 * Causal Dyadic Walsh-Hadamard Mixing (JOURNAL.md: -0.170 bits, recall x1.9, top-1 +56%).
 * Pure integer add/subtract butterfly over a power-of-two carrier (length 32).
 * Zero multiplications, zero floats!
 */
export function walshHadamardMix32(vec: Int32Array): void {
  for (let len = 1; len < 32; len <<= 1) {
    const step = len << 1;
    for (let i = 0; i < 32; i += step) {
      for (let j = 0; j < len; j++) {
        const u = vec[i + j];
        const v = vec[i + j + len];
        vec[i + j] = u + v;
        vec[i + j + len] = u - v;
      }
    }
  }
  // Arithmetic right shift by 3 (divide by 8, keeping integer dynamic range tight)
  for (let i = 0; i < 32; i++) {
    vec[i] >>= 3;
  }
}

/**
 * PositionHolonomyV1 (`crates/uor-r4-discrete/src/position_mechanism.rs`, #2843):
 * Computes causal prefix holonomy frames over the 64-element Cl(0,6) group:
 *   F_{p} = COMPOSE[u_p * 64 + F_{p-1}]
 *   Relative holonomy H_{t <- s} = COMPOSE[F_t * 64 + INVERSE[F_s]]
 *
 * Strictly sensitive to token order because Cl(0,6) bivectors do not commute!
 */
export class PositionHolonomyScanner {
  public readonly prefixFrames: Uint8Array;
  public length = 0;
  public currentFrame: number = CL06.identityFrame;

  constructor(maxContext = 256) {
    this.prefixFrames = new Uint8Array(maxContext);
  }

  public reset(): void {
    this.length = 0;
    this.currentFrame = CL06.identityFrame;
  }

  public getCurrentFrame(): number {
    return this.currentFrame;
  }

  /**
   * Step the prefix holonomy state for a token using its E8 orbit root as generator selector.
   */
  public pushToken(tokenId: number): number {
    const root0 = CODEBOOK.tokenRoots[(tokenId & 4095) * 4];
    // Pick one of the 15 non-identity bivector generators (1..15) deterministically from root + token parity
    const genSlot = 1 + ((root0 + (tokenId & 7)) % 15);
    const stepFrame = CL06.generators[genSlot];
    const prevFrame = this.length === 0 ? CL06.identityFrame : this.currentFrame;
    const nextFrame = CL06.compose[stepFrame * 64 + prevFrame];
    if (this.length < this.prefixFrames.length) {
      this.prefixFrames[this.length] = nextFrame;
    }
    this.currentFrame = nextFrame;
    this.length++;
    return nextFrame;
  }

  /**
   * Relative holonomy transport frame H_{t <- s} = F_t * F_s^{-1}.
   */
  public relativeHolonomy(fromPos: number, toPos: number): number {
    if (this.length === 0) return CL06.identityFrame;
    const s = Math.max(0, Math.min(this.length - 1, fromPos));
    const t = Math.max(0, Math.min(this.length - 1, toPos));
    const fT = this.prefixFrames[t];
    const fSInv = CL06.inverse[this.prefixFrames[s]];
    return CL06.compose[fT * 64 + fSInv];
  }
}

export interface ContextSlot {
  readonly pos: number;
  readonly tokenId: number;
  readonly holonomyFrame: number;
  readonly hopf: HopfFiberPointQ30;
  readonly radialShell: number;
  readonly cell: number;
}

export interface SoftmaxFreeReadResult {
  readonly mixedCarrier32: Int32Array; // 32D integer carrier after Route + Flock + Relation
  readonly routeBestPos: number;
  readonly flockNeighborCount: number;
  readonly relationPhaseBonus: number;
  readonly sparsemaxSupport: number;
  readonly hammingOps: number;
  readonly softmaxOps: 0; // Strictly zero!
}

/**
 * Combined Softmax-Free Look-Back Read (Route + Flock + Relation + Kept-Fibre Hopf Coherence):
 * 1. Route Read: finds highest Hamming-kernel ancestor slot via Theorem 4.1 XOR-popcount.
 * 2. Flock Read: aggregates top-K sparsemax-weighted neighbors transported by relative Cl(0,6) holonomy.
 * 3. Relation Read: reranks neighbors using kept U(1) radial fiber phase coherence (or ignores it when 2D-ablated!).
 */
export function runSoftmaxFreeReads(
  queryTokenId: number,
  queryHopf: HopfFiberPointQ30,
  queryRadialShell: number,
  slots: readonly ContextSlot[],
  scanner: PositionHolonomyScanner,
  preserve4DRadialFiber: boolean
): SoftmaxFreeReadResult {
  const mixed = new Int32Array(32);
  const qBase = (queryTokenId & 4095) * 32;
  for (let d = 0; d < 32; d++) mixed[d] = CODEBOOK.tokenVectors[qBase + d];

  if (slots.length === 0) {
    return {
      mixedCarrier32: mixed,
      routeBestPos: -1,
      flockNeighborCount: 0,
      relationPhaseBonus: 0,
      sparsemaxSupport: 0,
      hammingOps: 0,
      softmaxOps: 0,
    };
  }

  const windowStart = Math.max(0, slots.length - 32);
  const count = slots.length - windowStart;
  const scores = new Int32Array(count);

  const qLo = CODEBOOK.signCodesLo[queryTokenId & 4095];
  const qHi = CODEBOOK.signCodesHi[queryTokenId & 4095];
  const curPos = slots.length - 1;

  let routeBestPos = windowStart;
  let routeBestScore = -0x7fffffff;
  let totalPhaseBonus = 0;

  for (let i = 0; i < count; i++) {
    const slot = slots[windowStart + i];
    const kLo = CODEBOOK.signCodesLo[slot.tokenId & 4095];
    const kHi = CODEBOOK.signCodesHi[slot.tokenId & 4095];

    // 1. Route score via Theorem 4.1 sign-code Hamming kernel (XOR + popcount)
    let score = hammingSignInnerProduct64(qLo, qHi, kLo, kHi);

    // 2. Recency + S^2 base alignment (integer Q15 dot product, zero floats)
    const s2Dot =
      (Math.imul(queryHopf.base[0] >> 15, slot.hopf.base[0] >> 15) +
        Math.imul(queryHopf.base[1] >> 15, slot.hopf.base[1] >> 15) +
        Math.imul(queryHopf.base[2] >> 15, slot.hopf.base[2] >> 15)) >>
      24; // in [-64, +64]
    score += s2Dot;

    // 3. Relation Read with 4D Kept Radial Fibre coherence (disabled in 2D ablated TurboQuant mode)
    if (preserve4DRadialFiber) {
      const fiberDot =
        (Math.imul(queryHopf.fiberU1[0] >> 15, slot.hopf.fiberU1[0] >> 15) +
          Math.imul(queryHopf.fiberU1[1] >> 15, slot.hopf.fiberU1[1] >> 15)) >>
        25; // in [-32, +32]
      const shellBonus = slot.radialShell === queryRadialShell ? 12 : -4;
      const phaseTerm = fiberDot + shellBonus;
      score += phaseTerm;
      totalPhaseBonus += phaseTerm;
    }

    scores[i] = score;
    if (score > routeBestScore) {
      routeBestScore = score;
      routeBestPos = slot.pos;
    }
  }

  // Exact Epanechnikov Sparsemax weights in Q15 (zero exp / zero softmax!)
  const { weightsQ15, supportSize } = integerSparsemaxQ15(scores);

  // Flock Read: transport each supported neighbor by relative Cl(0,6) holonomy and accumulate
  const transported = new Int32Array(32);
  const accum = new Int32Array(32);
  let activeNeighbors = 0;

  for (let i = 0; i < count; i++) {
    const w = weightsQ15[i];
    if (w <= 0) continue;
    activeNeighbors++;
    const slot = slots[windowStart + i];
    const relFrame = scanner.relativeHolonomy(slot.pos, curPos);
    const vBase = (slot.tokenId & 4095) * 32;

    for (let b = 0; b < 4; b++) {
      applyCl06Frame8D(relFrame, CODEBOOK.tokenVectors, vBase + b * 8, transported, b * 8);
    }
    // Scale by integer weight (shift right by 13 so sum aligns with 4x E8 scale)
    const wShift = w >> 12; // 0..8
    for (let d = 0; d < 32; d++) {
      accum[d] += Math.imul(transported[d], wShift);
    }
  }

  // Combine with query residual and apply Causal Dyadic Walsh-Hadamard mixing + OrbitRootSnapNormV1
  for (let d = 0; d < 32; d++) {
    mixed[d] = (mixed[d] << 2) + accum[d];
  }
  walshHadamardMix32(mixed);

  // Normalize each 8D block onto the 16-root E8 anchor orbit
  for (let b = 0; b < 4; b++) {
    const snapped = orbitRootSnapN(mixed, b * 8, Math.max(1, activeNeighbors));
    const rBase = snapped.rootIndex * 8;
    for (let d = 0; d < 8; d++) {
      mixed[b * 8 + d] = CL06.roots[rBase + d];
    }
  }

  return {
    mixedCarrier32: mixed,
    routeBestPos,
    flockNeighborCount: activeNeighbors,
    relationPhaseBonus: totalPhaseBonus,
    sparsemaxSupport: supportSize,
    hammingOps: count,
    softmaxOps: 0,
  };
}

/**
 * Exact Addressed Clifford Object Store (`docs/mechanisms/object-store.md` & `READ-MATH.md` Thm 3.1).
 *
 * Theorem 3.1 proves fixed-width linear memory suffers crosstalk once bindings exceed rank m.
 * This exact addressed store holds one canonical Clifford-indexed entry per fact/symbol/file
 * so retrieval has ZERO crosstalk and exact 100% recall on known keys, with clean typed abstention.
 */
export interface CliffordFactEntry {
  readonly id: string;
  readonly uorAddress: string;
  readonly entity: string;
  readonly attribute: string;
  readonly value: string;
  readonly source: string;
  readonly cl06Frame: number;
  readonly e8Root: number;
  readonly cell: number;
  readonly signCodeLo: number;
  readonly signCodeHi: number;
  readonly tokens: readonly string[];
}

export class ExactCliffordObjectStore {
  private readonly entries = new Map<string, CliffordFactEntry>();

  public clear(): void {
    this.entries.clear();
  }

  public size(): number {
    return this.entries.size;
  }

  public listAll(): CliffordFactEntry[] {
    return Array.from(this.entries.values());
  }

  private hashTokens(text: string): { lo: number; hi: number; frame: number; root: number; cell: number; words: string[] } {
    const words = text
      .toLowerCase()
      .replace(/[^a-z0-9_.\-/]+/g, ' ')
      .split(/\s+/)
      .filter((w) => w.length >= 2);
    let h1 = 0x811c9dc5;
    let h2 = 0x9e3779b1;
    for (let i = 0; i < text.length; i++) {
      const ch = text.charCodeAt(i);
      h1 = Math.imul(h1 ^ ch, 0x01000193) >>> 0;
      h2 = Math.imul(h2 ^ (ch + i * 31), 0x85ebca6b) >>> 0;
    }
    const frame = h1 & 63;
    const root = (h1 >>> 6) & 15;
    const cell = (h2 >>> 8) & 255;
    return { lo: h1, hi: h2, frame, root, cell, words };
  }

  public bind(entity: string, attribute: string, value: string, source: string): CliffordFactEntry {
    const canonicalKey = `${entity.toLowerCase().trim()}::${attribute.toLowerCase().trim()}`;
    const h = this.hashTokens(`${canonicalKey} ${value}`);
    const cellHex = h.cell.toString(16).padStart(2, '0');
    const digest = ((h.lo ^ h.hi) >>> 0).toString(16).padStart(8, '0');
    const entry: CliffordFactEntry = {
      id: canonicalKey,
      uorAddress: `uor://r4/cl06/f${h.frame}/e8/r${h.root}/cell/0x${cellHex}/${digest}`,
      entity,
      attribute,
      value,
      source,
      cl06Frame: h.frame,
      e8Root: h.root,
      cell: h.cell,
      signCodeLo: h.lo,
      signCodeHi: h.hi,
      tokens: Array.from(new Set([...this.hashTokens(entity).words, ...this.hashTokens(attribute).words, ...h.words])),
    };
    this.entries.set(canonicalKey, entry);
    return entry;
  }

  /**
   * Exact key lookup with typed abstention (returns null when unbound, never fabricates).
   */
  public exactLookup(entity: string, attribute: string): CliffordFactEntry | null {
    const canonicalKey = `${entity.toLowerCase().trim()}::${attribute.toLowerCase().trim()}`;
    return this.entries.get(canonicalKey) ?? null;
  }

  /**
   * Integer lexical + Hamming relevance query over the exact Clifford store.
   */
  public query(text: string, limit = 6): { entry: CliffordFactEntry; score: number }[] {
    const q = this.hashTokens(text);
    const qSet = new Set(q.words);
    const scored: { entry: CliffordFactEntry; score: number }[] = [];

    for (const entry of this.entries.values()) {
      let overlap = 0;
      for (const w of entry.tokens) {
        if (qSet.has(w)) overlap += 24;
        else {
          for (const qw of qSet) {
            if (qw.length >= 4 && (w.includes(qw) || qw.includes(w))) {
              overlap += 10;
              break;
            }
          }
        }
      }
      if (overlap === 0) continue;
      const ham = hammingSignInnerProduct64(q.lo, q.hi, entry.signCodeLo, entry.signCodeHi);
      scored.push({ entry, score: overlap + (ham >> 3) });
    }

    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, limit);
  }
}
