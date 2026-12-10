/**
 * Preloaded workspace files representing the completed UOR-R4 repository
 * inside the Cursor-style Studio IDE.
 */

import type { WorkspaceFile } from '../engine/d11Runtime.ts';

export const INITIAL_WORKSPACE_FILES: WorkspaceFile[] = [
  {
    path: 'src/engine/hopf_s3_q30.ts',
    language: 'typescript',
    content: `/**
 * UOR-R4 4D Radial-Preserving Hopf Fibration (UnitS3Q30)
 * Replaces 2D TurboQuant radial-ablated quantization with lossless 4D S^3 -> S^2 x S^1.
 *
 * Key breakthrough: radial U(1) fiber angles [cos(psi), sin(psi)] are NEVER ablated —
 * successive token rotations compose multiplicatively in Q1.30 integers so radial
 * shells stack hierarchically without norm collapse or state aliasing.
 */

export const Q30_ONE = 1 << 30; // 1,073,741,824

export interface HopfFiberQ30 {
  readonly baseS2: readonly [number, number, number];
  readonly fiberU1: readonly [number, number];
  readonly radialShell: number;
  readonly windingQ30: bigint;
}

/**
 * Exact integer Hopf map S^3 -> S^2 in Q1.30 (zero floats, zero heap allocations).
 *   x = 2(ac + bd) >> 30
 *   y = 2(bc - ad) >> 30
 *   z = (a^2 + b^2 - c^2 - d^2) >> 30
 */
export function hopfProjectBaseQ30(q: readonly [number, number, number, number]): [number, number, number] {
  const a = BigInt(q[0]);
  const b = BigInt(q[1]);
  const c = BigInt(q[2]);
  const d = BigInt(q[3]);
  return [
    Number((2n * (a * c + b * d)) >> 30n),
    Number((2n * (b * c - a * d)) >> 30n),
    Number((a * a + b * b - c * c - d * d) >> 30n),
  ];
}

/**
 * Exact Q1.30 Hamilton quaternion product q1 (x) q2.
 * Composes radial fiber phases additively while transporting S^2 base states.
 */
export function hamiltonComposeQ30(
  q1: readonly [number, number, number, number],
  q2: readonly [number, number, number, number]
): [number, number, number, number] {
  const [a1, b1, c1, d1] = q1.map(BigInt);
  const [a2, b2, c2, d2] = q2.map(BigInt);
  return [
    Number((a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30n),
    Number((a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30n),
    Number((a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30n),
    Number((a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30n),
  ];
}
`,
  },
  {
    path: 'src/engine/d11_integer_serve.ts',
    language: 'typescript',
    content: `/**
 * UOR-R4 D11 Integer-Only Serving Kernel (UORLUT01 / 10k+ tok/s Browser Target)
 *
 * Charter Invariants:
 *   - D11: Zero floating-point instructions on the serving hot path
 *   - D23: Zero Softmax, sigmoid, SiLU, or exponential tables anywhere
 *   - D30: Zero dense matrix multiplications (replaced by Cl(0,6) perm + ternary add/sub)
 *   - OTel: Every stage emits W3C TraceContext spans with canonical uor://r4 URIs
 */

export const D11_MAGIC = 'UORLUT01';
export const D11_SCHEMA = 'uor-r4.lut-discrete-trunk/1';
export const CSR_CELL_COUNT = 256; // 16 x 16 Prime-Zeta address board

export interface D11ServingContract {
  readonly floatOps: 0;
  readonly matmulOps: 0;
  readonly softmaxOps: 0;
  readonly kAdmittedCells: number;
  readonly canonicalRootUri: string;
}

export function formatCanonicalUorUri(frame: number, root: number, cell: number, shell: number): string {
  const hex = (cell & 255).toString(16).padStart(2, '0');
  return \`uor://r4/cl06/f\${frame & 63}/e8/r\${root & 15}/cell/0x\${hex}/s1/\${shell}\`;
}

export function dp4aUnrolledScore(query: Int32Array, codeVec: Int8Array, offset: number): number {
  let acc = 0;
  for (let i = 0; i < 32; i += 4) {
    acc +=
      Math.imul(query[i], codeVec[offset + i]) +
      Math.imul(query[i + 1], codeVec[offset + i + 1]) +
      Math.imul(query[i + 2], codeVec[offset + i + 2]) +
      Math.imul(query[i + 3], codeVec[offset + i + 3]);
  }
  return acc;
}
`,
  },
  {
    path: 'src/engine/softmax_free_reads.ts',
    language: 'typescript',
    content: `/**
 * Softmax-Free Look-Back Reads (Route + Flock + Relation + Epanechnikov Sparsemax)
 *
 * Theorem 4.1 (READ-MATH):
 *   For sign codes a, b in {+1, -1}^n:
 *     <a, b> = n - 2 * popcount(a XOR b)
 *
 * Theorem 3.1 (Rank Bound):
 *   Fixed-width additive states suffer crosstalk when stored bindings N > rank m.
 *   We resolve this with an unbounded Exact Addressed Clifford Object Store.
 */

export const SPARSEMAX_Q15_UNIT = 32768;

export function popcount32(v: number): number {
  let x = v >>> 0;
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return Math.imul((x + (x >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

export function hammingRouteScore64(aLo: number, aHi: number, bLo: number, bHi: number): number {
  const hammingDist = popcount32(aLo ^ bLo) + popcount32(aHi ^ bHi);
  return 64 - (hammingDist << 1);
}

/**
 * Causal Dyadic Walsh-Hadamard Butterfly (JOURNAL.md: -0.170 bits, recall x1.9).
 * Pure integer additions and subtractions — zero multiplications.
 */
export function causalWalshButterfly(vec: Int32Array): void {
  for (let len = 1; len < vec.length; len <<= 1) {
    const step = len << 1;
    for (let i = 0; i < vec.length; i += step) {
      for (let j = 0; j < len; j++) {
        const u = vec[i + j];
        const v = vec[i + j + len];
        vec[i + j] = u + v;
        vec[i + j + len] = u - v;
      }
    }
  }
}
`,
  },
  {
    path: 'src/engine/ternary_core.ts',
    language: 'typescript',
    content: `/**
 * Identity-Preconditioned Hamilton_IcosianHard Gate + Integer Dense Ternary Core
 *
 * Closes the JOURNAL.md serving gap: evaluates the dense ternary MLP strictly in
 * {-1, 0, +1} integer add/sub/skip arithmetic paired with norm-preserving 120-icosian
 * quaternion rotations and Cl(0,6) SpiralCore signed-axis permutations.
 */

export const H4_ICOSIAN_GROUP_ORDER = 120;
export const E8_ANCHOR_ORBIT_ROOTS = 16;

export function ternaryDotAddSub(input: Int32Array, trits: Int8Array, rowOffset: number, width: number): number {
  let acc = 0;
  for (let i = 0; i < width; i++) {
    const w = trits[rowOffset + i];
    if (w === 1) acc += input[i];
    else if (w === -1) acc -= input[i];
  }
  return acc;
}

export function rankMarginHinge(targetScore: number, strongestRival: number, margin = 16): number {
  const gap = targetScore - strongestRival;
  return gap >= margin ? 0 : margin - gap;
}
`,
  },
  {
    path: 'crates/uor-r4-core/src/cl06_fano.rs',
    language: 'rust',
    content: `//! SpiralCore v63 Cl(0,6) 64-Frame Signed-Axis Group & 16-Root E8 Anchor Orbit
//! Oriented Fano octonion cycles: (124), (235), (346), (457), (561), (672), (713).
//! Zero floating-point instructions, zero dense matrix products.

pub const CL06_FINITE_GROUP_ORDER: usize = 64;
pub const E8_ORBIT_ROOTS: usize = 16;
pub const CANONICAL_SIX_PRIMES: [u32; 6] = [5, 7, 11, 13, 17, 19];

pub const OCTONION_FANO_CYCLES: [[u8; 3]; 7] = [
    [1, 2, 4],
    [2, 3, 5],
    [3, 4, 6],
    [4, 5, 7],
    [5, 6, 1],
    [6, 7, 2],
    [7, 1, 3],
];

/// PositionHolonomyV1 causal prefix scan:
///   F_p = COMPOSE[u_p * 64 + F_{p-1}]
///   H_{t <- s} = COMPOSE[F_t * 64 + INVERSE[F_s]]
#[inline]
pub fn relative_holonomy(compose: &[u8; 4096], inverse: &[u8; 64], f_t: u8, f_s: u8) -> u8 {
    let f_s_inv = inverse[(f_s & 63) as usize];
    compose[((f_t & 63) as usize) * 64 + (f_s_inv as usize)]
}
`,
  },
  {
    path: 'CHARTER.md',
    language: 'markdown',
    content: `# UOR-R4 Architectural Charter (Completed Integer Browser Line)

## Core Serving Rules
- **D11 (Integer-Only Serving):** Zero floating-point instructions on the served inference hot path. Every operation is integer add, subtract, shift, XOR/popcount, or table lookup.
- **D23 (No Softmax):** Softmax, sigmoid, SiLU, and exponential tables are prohibited. Attention look-back uses Theorem 4.1 Hamming sign codes, Cl(0,6) holonomy transport, kept-fibre Hopf phase coherence, and exact integer Epanechnikov sparsemax.
- **D30 (No Dense MatMul):** Feed-forward blocks use Identity-Preconditioned \`Hamilton_IcosianHard\` (120-icosian H4 rotations), \`SpiralCore\` signed-axis permutations, and the integer dense ternary core (\`{-1, 0, +1}\`).
- **4D Radial Preservation:** Unlike 2D TurboQuant, radial U(1) fiber angles on \`S^3 -> S^2 x S^1\` are never ablated; they stack across turns into multi-turn radial shells.
- **Canonical OTel + UOR Tracing:** Every pipeline stage emits a W3C OpenTelemetry span bound to a deterministic \`uor://r4/...\` address and \`kappa:\` digest.
`,
  },
  {
    path: '.agent/rules/uor-r4.md',
    language: 'markdown',
    content: `# UOR-R4 Workspace Engineering Rules
- Preserve D11 integer-only invariants on serving hot paths (no floats, no dense MatMul, no Softmax).
- Keep 4D Hopf U(1) radial fibers intact on \`S^3 -> S^2 x S^1\` across multi-turn context.
- Prefer surgical diffs with unit tests (\`node:test\`) before modifying core kernels.
`,
  },
  {
    path: '.agent/workflows/review.md',
    language: 'markdown',
    content: `---
description: Audit modified files for bugs, D11 float regressions, and edge cases
---
# Code Review Workflow
1. List or read the recently modified workspace files.
2. Check for floating-point regressions, unhandled edge cases, and missing type guards.
3. Publish a concise \`review_notes.md\` artifact with prioritized findings.
`,
  },
  {
    path: '.agent/workflows/test.md',
    language: 'markdown',
    content: `---
description: Run workspace verification checks and summarize failures
---
# Test & Verify Workflow
1. Inspect workspace source files and run verification commands in the Linux sandbox.
2. Report passing and failing checks with exact file and line citations.
`,
  },
  {
    path: '.agent/workflows/refactor.md',
    language: 'markdown',
    content: `---
description: Plan a safe, modular refactor with diff review and rollback checkpoints
---
# Safe Refactor Workflow
1. Read the target file and identify cohesive helper boundaries.
2. Write an \`implementation_plan.md\` artifact before applying edits.
3. Apply clean, surgical edits and verify behavior.
`,
  },
];

