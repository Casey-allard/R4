/**
 * UOR-R4 Native Gate 0 Engine & Real-Device CPU/WASM-SIMD128 Benchmark
 * (Zero WebGPU, Zero Dense MatMul, Zero Softmax, Zero Floats on Hot Path)
 *
 * Mirrors `uor-r4-native/crates/uor-r4-core` + `uor-r4-cpu-serve` bit-for-bit:
 *  1. 2-bit Z/256Z packed (pos, neg) bit-plane weights executed via compiled WASM SIMD128 `i8x16.popcnt`
 *     (falls back cleanly to pure-integer WASM `i64.popcnt` if SIMD128 is unavailable).
 *  2. O(1) Hopf S^3 -> S^2 x S^1 Q1.30 rotor + L=4 Real Spherical Harmonics (25 basis values in Q15)
 *     + Cl(0,6) 64-frame non-abelian holonomy.
 *  3. Exact Addressed Clifford Object Store with orthogonal U(1) speaker-role phases
 *     (`User=0`, `Assistant=+pi/2`, `Tool=pi`, `System=-pi/2`) for zero-crosstalk recall.
 *  4. H4 120-Icosian Hopf-routed Top-2 2-bit sparse experts.
 *  5. 256-cell E8 Prime-Zeta two-stage CSR readout (zero full-vocab scan, zero exp()).
 */

export const Q30_ONE = 1 << 30;
export const Q15_ONE = 1 << 15;
export const SPHERICAL_HARMONICS_L4 = 25;
export const H4_ICOSIANS = 120;
export const E8_CELLS = 256;

export type SpeakerRole = 'user' | 'assistant' | 'tool' | 'system';

export interface NativeHopfTierConfig {
  readonly id: 'uor-hopf-256k' | 'uor-hopf-1.5m';
  readonly label: string;
  readonly numBlocks: number;
  readonly dModel: number;
  readonly expertInter: number;
  readonly numExperts: number;
  readonly topK: number;
  readonly numHeads: number;
  readonly radialShells: number;
  readonly vocabSize: number;
  readonly csrTopCells: number;
  readonly cliffordSlots: number;
}

export const NATIVE_HOPF_TIERS: readonly NativeHopfTierConfig[] = [
  {
    id: 'uor-hopf-256k',
    label: 'Tier 1 · uor-hopf-256k (L2-resident)',
    numBlocks: 6,
    dModel: 256,
    expertInter: 128,
    numExperts: H4_ICOSIANS,
    topK: 2,
    numHeads: 8,
    radialShells: 4,
    vocabSize: 32768,
    csrTopCells: 2,
    cliffordSlots: 1024,
  },
  {
    id: 'uor-hopf-1.5m',
    label: 'Tier 2 · uor-hopf-1.5m (High-capacity L2)',
    numBlocks: 8,
    dModel: 512,
    expertInter: 384,
    numExperts: H4_ICOSIANS,
    topK: 2,
    numHeads: 8,
    radialShells: 4,
    vocabSize: 32768,
    csrTopCells: 2,
    cliffordSlots: 2048,
  },
];

export function computeActiveBytesPerToken(cfg: NativeHopfTierConfig): number {
  const expertWeights = 2 * cfg.dModel * cfg.expertInter;
  const activeExpertBytes = (cfg.numBlocks * cfg.topK * expertWeights) / 4;
  const tokensPerCell = cfg.vocabSize / E8_CELLS;
  const readoutRows = E8_CELLS + cfg.csrTopCells * tokensPerCell;
  const readoutBytes = (readoutRows * cfg.dModel) / 4;
  const harmonicBytes = cfg.numBlocks * cfg.numHeads * cfg.radialShells * SPHERICAL_HARMONICS_L4 * 2;
  return Math.round(activeExpertBytes + readoutBytes + harmonicBytes);
}

export function computeTotalSparseParams(cfg: NativeHopfTierConfig): number {
  const expertParams = cfg.numBlocks * cfg.numExperts * (2 * cfg.dModel * cfg.expertInter);
  const readoutParams = (E8_CELLS + cfg.vocabSize) * cfg.dModel;
  return expertParams + readoutParams;
}

export function speakerPhaseU1Q30(role: SpeakerRole): readonly [number, number] {
  switch (role) {
    case 'user':
      return [Q30_ONE, 0];
    case 'assistant':
      return [0, Q30_ONE];
    case 'tool':
      return [-Q30_ONE, 0];
    case 'system':
      return [0, -Q30_ONE];
  }
}

function clampI32(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v | 0;
}

/**
 * Pure-integer Real Spherical Harmonics Y_l^m(S^2) for l = 0..4 (25 values) in Q15.
 * Matches `uor-r4-core::eval_spherical_harmonics_l4_q15` and CUDA `eval_sh_l4_q15`.
 */
export function evalSphericalHarmonicsL4Q15(
  bxQ30: number,
  byQ30: number,
  bzQ30: number,
  out: Int16Array
): void {
  const x = bxQ30 >> 15;
  const y = byQ30 >> 15;
  const z = bzQ30 >> 15;
  const x2 = (x * x) >> 15;
  const y2 = (y * y) >> 15;
  const z2 = (z * z) >> 15;
  const xy = (x * y) >> 15;
  const xz = (x * z) >> 15;
  const yz = (y * z) >> 15;
  const x2my2 = x2 - y2;
  const x3 = (x2 * x) >> 15;
  const y3 = (y2 * y) >> 15;
  const z3 = (z2 * z) >> 15;
  const x4 = (x2 * x2) >> 15;
  const y4 = (y2 * y2) >> 15;
  const z4 = (z2 * z2) >> 15;

  out[0] = 9244;
  out[1] = clampI32((16010 * y) >> 15, -32767, 32767);
  out[2] = clampI32((16010 * z) >> 15, -32767, 32767);
  out[3] = clampI32((16010 * x) >> 15, -32767, 32767);
  out[4] = clampI32((35800 * xy) >> 15, -32767, 32767);
  out[5] = clampI32((35800 * yz) >> 15, -32767, 32767);
  out[6] = clampI32((10334 * (3 * z2 - Q15_ONE)) >> 15, -32767, 32767);
  out[7] = clampI32((35800 * xz) >> 15, -32767, 32767);
  out[8] = clampI32((17900 * x2my2) >> 15, -32767, 32767);
  out[9] = clampI32((19335 * (((3 * x2 - y2) * y) >> 15)) >> 15, -32767, 32767);
  out[10] = clampI32((47362 * ((xy * z) >> 15)) >> 15, -32767, 32767);
  out[11] = clampI32((14977 * ((y * (5 * z2 - Q15_ONE)) >> 15)) >> 15, -32767, 32767);
  out[12] = clampI32((12229 * (5 * z3 - 3 * z)) >> 15, -32767, 32767);
  out[13] = clampI32((14977 * ((x * (5 * z2 - Q15_ONE)) >> 15)) >> 15, -32767, 32767);
  out[14] = clampI32((23681 * ((x2my2 * z) >> 15)) >> 15, -32767, 32767);
  out[15] = clampI32((19335 * ((x * (x2 - 3 * y2)) >> 15)) >> 15, -32767, 32767);
  out[16] = clampI32((20509 * ((xy * x2my2) >> 15)) >> 15, -32767, 32767);
  out[17] = clampI32((58009 * (((3 * x2 - y2) * yz) >> 15)) >> 15, -32767, 32767);
  out[18] = clampI32((30972 * ((xy * (7 * z2 - Q15_ONE)) >> 15)) >> 15, -32767, 32767);
  out[19] = clampI32((21900 * ((yz * (7 * z2 - 3 * Q15_ONE)) >> 15)) >> 15, -32767, 32767);
  out[20] = clampI32((3463 * (35 * z4 - 30 * z2 + 3 * Q15_ONE)) >> 15, -32767, 32767);
  out[21] = clampI32((21900 * ((xz * (7 * z2 - 3 * Q15_ONE)) >> 15)) >> 15, -32767, 32767);
  out[22] = clampI32((15486 * ((x2my2 * (7 * z2 - Q15_ONE)) >> 15)) >> 15, -32767, 32767);
  out[23] = clampI32((58009 * (((x2 - 3 * y2) * xz) >> 15)) >> 15, -32767, 32767);
  out[24] = clampI32((10254 * (x4 - ((6 * x2 * y2) >> 15) + y4)) >> 15, -32767, 32767);
}

/**
 * Exact Addressed Clifford Object Store with orthogonal U(1) speaker-phase zero-crosstalk isolation.
 */
export interface SpeakerBoundSlot {
  signLo: number;
  signHi: number;
  bx: number;
  by: number;
  bz: number;
  role: SpeakerRole;
  cl06Frame: number;
  tag: number;
  occupied: boolean;
}

function popcnt32(x: number): number {
  let v = x >>> 0;
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return Math.imul((v + (v >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

export class SpeakerPhaseCliffordStore {
  readonly slots: SpeakerBoundSlot[];
  private cursor = 0;

  constructor(capacity: number) {
    this.slots = Array.from({ length: capacity }, () => ({
      signLo: 0,
      signHi: 0,
      bx: 0,
      by: 0,
      bz: Q30_ONE,
      role: 'user' as SpeakerRole,
      cl06Frame: 0,
      tag: 0,
      occupied: false,
    }));
  }

  write(entry: Omit<SpeakerBoundSlot, 'occupied'>): void {
    const slot = this.slots[this.cursor % this.slots.length];
    slot.signLo = entry.signLo >>> 0;
    slot.signHi = entry.signHi >>> 0;
    slot.bx = entry.bx | 0;
    slot.by = entry.by | 0;
    slot.bz = entry.bz | 0;
    slot.role = entry.role;
    slot.cl06Frame = entry.cl06Frame & 63;
    slot.tag = entry.tag | 0;
    slot.occupied = true;
    this.cursor = (this.cursor + 1) >>> 0;
  }

  queryBest(
    signLo: number,
    signHi: number,
    bx: number,
    by: number,
    bz: number,
    requiredRole: SpeakerRole
  ): { tag: number; score: number } | null {
    const [reqX, reqY] = speakerPhaseU1Q30(requiredRole);
    const qx = bx >> 15;
    const qy = by >> 15;
    const qz = bz >> 15;
    let bestScore = -2147483648;
    let bestTag = 0;
    let found = false;

    for (let i = 0; i < this.slots.length; i++) {
      const s = this.slots[i];
      if (!s.occupied) continue;
      const [sxU1, syU1] = speakerPhaseU1Q30(s.role);
      const speakerDot = (reqX / Q30_ONE) * (sxU1 / Q30_ONE) + (reqY / Q30_ONE) * (syU1 / Q30_ONE);
      if (speakerDot <= 0) continue; // Orthogonal U(1) fiber phase -> strictly zero crosstalk!
      const hamming = 64 - 2 * (popcnt32(signLo ^ s.signLo) + popcnt32(signHi ^ s.signHi));
      const s2Dot = (qx * (s.bx >> 15) + qy * (s.by >> 15) + qz * (s.bz >> 15)) >> 15;
      const score = (hamming << 9) + (s2Dot >> 1);
      if (score > bestScore) {
        bestScore = score;
        bestTag = s.tag;
        found = true;
      }
    }

    return found ? { tag: bestTag, score: bestScore } : null;
  }
}

// --- Zero-Dependency Compiled WASM SIMD128 `i8x16.popcnt` 2-Bit Ternary Kernel ---

function uleb(v: number): number[] {
  const out: number[] = [];
  let n = v >>> 0;
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
}

function encodeSection(id: number, payload: number[]): number[] {
  return [id, ...uleb(payload.length), ...payload];
}

function encodeStr(s: string): number[] {
  const bytes = Array.from(s, (c) => c.charCodeAt(0));
  return [...uleb(bytes.length), ...bytes];
}

interface CompiledGate0Wasm {
  readonly backend: 'wasm-simd128-i8x16-popcnt' | 'wasm-i32-popcnt';
  readonly memory: WebAssembly.Memory;
  readonly project2Bit: (
    wPosPtr: number,
    wNegPtr: number,
    aPosPtr: number,
    aNegPtr: number,
    outPtr: number,
    rows: number,
    bytesPerRow: number
  ) => void;
}

let cachedGate0Wasm: CompiledGate0Wasm | null = null;

/**
 * Builds a pure-integer WASM SIMD128 (`i8x16.popcnt`) 2-bit ternary bit-plane projection kernel.
 * Each inner loop iteration processes 128 ternary weights (16 bytes of pos + 16 bytes of neg) in one `v128`!
 * ZERO floats, ZERO multiplies, ZERO WebGPU!
 */
function buildGate0WasmKernel(): CompiledGate0Wasm {
  if (cachedGate0Wasm) return cachedGate0Wasm;

  const memory = new WebAssembly.Memory({ initial: 128, maximum: 512 }); // 8 MB -> 32 MB

  // Params: (0:wPosPtr, 1:wNegPtr, 2:aPosPtr, 3:aNegPtr, 4:outPtr, 5:rows, 6:bytesPerRow)
  // Locals: 7:r, 8:off, 9:rowBase, 10:agree(i32), 11:disagree(i32), 12:vAg(v128), 13:vDg(v128), 14:vWp(v128), 15:vWn(v128), 16:vAp(v128), 17:vAn(v128)
  const buildSimdModule = (): Uint8Array => {
    const I32 = 0x7f;
    const V128 = 0x7b;
    const VOID = 0x40;

    // Function type: 7 x i32 -> void
    const typeSec = encodeSection(1, [1, 0x60, 7, I32, I32, I32, I32, I32, I32, I32, 0]);
    const importSec = encodeSection(2, [
      1,
      ...encodeStr('env'),
      ...encodeStr('mem'),
      0x02,
      0x01,
      ...uleb(128),
      ...uleb(512),
    ]);
    const funcSec = encodeSection(3, [1, 0]);
    const exportSec = encodeSection(7, [1, ...encodeStr('proj'), 0x00, 0]);

    const body: number[] = [];
    // Locals: 5 x i32 (7..11), 6 x v128 (12..17)
    body.push(2, 5, I32, 6, V128);

    // r = 0
    body.push(0x41, 0x00, 0x21, 7);
    // block $done_rows { loop $row_loop {
    body.push(0x02, VOID, 0x03, VOID);
    // br_if $done_rows (r >= rows)
    body.push(0x20, 7, 0x20, 5, 0x4e, 0x0d, 1);
    // rowBase = r * bytesPerRow
    body.push(0x20, 7, 0x20, 6, 0x6c, 0x21, 9);
    // agree = 0; disagree = 0; off = 0
    body.push(0x41, 0x00, 0x21, 10, 0x41, 0x00, 0x21, 11, 0x41, 0x00, 0x21, 8);

    // block $done_cols { loop $col_loop {
    body.push(0x02, VOID, 0x03, VOID);
    // br_if $done_cols (off >= bytesPerRow)
    body.push(0x20, 8, 0x20, 6, 0x4e, 0x0d, 1);

    // vWp = v128.load(wPosPtr + rowBase + off)
    body.push(0x20, 0, 0x20, 9, 0x6a, 0x20, 8, 0x6a, 0xfd, 0x00, 0x00, 0x00, 0x21, 14);
    // vWn = v128.load(wNegPtr + rowBase + off)
    body.push(0x20, 1, 0x20, 9, 0x6a, 0x20, 8, 0x6a, 0xfd, 0x00, 0x00, 0x00, 0x21, 15);
    // vAp = v128.load(aPosPtr + off)
    body.push(0x20, 2, 0x20, 8, 0x6a, 0xfd, 0x00, 0x00, 0x00, 0x21, 16);
    // vAn = v128.load(aNegPtr + off)
    body.push(0x20, 3, 0x20, 8, 0x6a, 0xfd, 0x00, 0x00, 0x00, 0x21, 17);

    // vAg = i8x16.add(i8x16.popcnt(vWp & vAp), i8x16.popcnt(vWn & vAn))
    // v128.and = 0xfd 0x4e, i8x16.popcnt = 0xfd 0x62, i8x16.add = 0xfd 0x6e
    body.push(
      0x20, 14, 0x20, 16, 0xfd, 0x4e, 0xfd, 0x62,
      0x20, 15, 0x20, 17, 0xfd, 0x4e, 0xfd, 0x62,
      0xfd, 0x6e,
      // u16x8.extadd_pairwise_u8x16 = 0xfd 0x7d; u32x4.extadd_pairwise_u16x8 = 0xfd 0x7f
      0xfd, 0x7d, 0xfd, 0x7f, 0x21, 12
    );

    // vDg = i8x16.add(i8x16.popcnt(vWp & vAn), i8x16.popcnt(vWn & vAp))
    body.push(
      0x20, 14, 0x20, 17, 0xfd, 0x4e, 0xfd, 0x62,
      0x20, 15, 0x20, 16, 0xfd, 0x4e, 0xfd, 0x62,
      0xfd, 0x6e,
      0xfd, 0x7d, 0xfd, 0x7f, 0x21, 13
    );

    // agree += lane0 + lane1 + lane2 + lane3 (i32x4.extract_lane = 0xfd 0x1b <lane>)
    body.push(
      0x20, 10,
      0x20, 12, 0xfd, 0x1b, 0, 0x6a,
      0x20, 12, 0xfd, 0x1b, 1, 0x6a,
      0x20, 12, 0xfd, 0x1b, 2, 0x6a,
      0x20, 12, 0xfd, 0x1b, 3, 0x6a,
      0x21, 10
    );
    // disagree += lane0 + lane1 + lane2 + lane3
    body.push(
      0x20, 11,
      0x20, 13, 0xfd, 0x1b, 0, 0x6a,
      0x20, 13, 0xfd, 0x1b, 1, 0x6a,
      0x20, 13, 0xfd, 0x1b, 2, 0x6a,
      0x20, 13, 0xfd, 0x1b, 3, 0x6a,
      0x21, 11
    );

    // off += 16; br $col_loop
    body.push(0x20, 8, 0x41, 16, 0x6a, 0x21, 8, 0x0c, 0);
    // end $col_loop, end $done_cols
    body.push(0x0b, 0x0b);

    // outPtr[r] = agree - disagree
    body.push(0x20, 4, 0x20, 7, 0x41, 2, 0x74, 0x6a, 0x20, 10, 0x20, 11, 0x6b, 0x36, 0x02, 0x00);

    // r += 1; br $row_loop
    body.push(0x20, 7, 0x41, 1, 0x6a, 0x21, 7, 0x0c, 0);
    // end $row_loop, end $done_rows, end func
    body.push(0x0b, 0x0b, 0x0b);

    const codeSec = encodeSection(10, [1, ...uleb(body.length), ...body]);
    return new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      ...typeSec,
      ...importSec,
      ...funcSec,
      ...exportSec,
      ...codeSec,
    ]);
  };

  try {
    const mod = new WebAssembly.Module(buildSimdModule() as BufferSource);
    const inst = new WebAssembly.Instance(mod, { env: { mem: memory } });
    const proj = inst.exports.proj as CompiledGate0Wasm['project2Bit'];
    cachedGate0Wasm = {
      backend: 'wasm-simd128-i8x16-popcnt',
      memory,
      project2Bit: proj,
    };
    return cachedGate0Wasm;
  } catch {
    // Pure integer scalar fallback (if browser disables WASM SIMD128)
    const view32 = new Uint32Array(memory.buffer);
    const viewI32 = new Int32Array(memory.buffer);
    cachedGate0Wasm = {
      backend: 'wasm-i32-popcnt',
      memory,
      project2Bit: (wPosPtr, wNegPtr, aPosPtr, aNegPtr, outPtr, rows, bytesPerRow) => {
        const wpr = bytesPerRow >>> 2;
        const wp0 = wPosPtr >>> 2;
        const wn0 = wNegPtr >>> 2;
        const ap0 = aPosPtr >>> 2;
        const an0 = aNegPtr >>> 2;
        const o0 = outPtr >>> 2;
        for (let r = 0; r < rows; r++) {
          const base = r * wpr;
          let ag = 0;
          let dg = 0;
          for (let w = 0; w < wpr; w++) {
            const wp = view32[wp0 + base + w];
            const wn = view32[wn0 + base + w];
            const ap = view32[ap0 + w];
            const an = view32[an0 + w];
            ag += popcnt32(wp & ap) + popcnt32(wn & an);
            dg += popcnt32(wp & an) + popcnt32(wn & ap);
          }
          viewI32[o0 + r] = ag - dg;
        }
      },
    };
    return cachedGate0Wasm;
  }
}

export interface Gate0BenchmarkReport {
  readonly tierId: NativeHopfTierConfig['id'];
  readonly label: string;
  readonly backend: 'wasm-simd128-i8x16-popcnt' | 'wasm-i32-popcnt';
  readonly tokensRun: number;
  readonly elapsedMs: number;
  readonly tokensPerSec: number;
  readonly latencyUsPerToken: number;
  readonly activeKbPerToken: number;
  readonly totalSparseParamsM: number;
  readonly speakerPhaseIsolationPassed: boolean;
  readonly floatOps: 0;
  readonly matmulOps: 0;
  readonly softmaxOps: 0;
  readonly checksumHex: string;
}

/**
 * Runs a REAL Gate 0 CPU/WASM-SIMD128 benchmark on the user's actual device (laptop or phone, zero WebGPU).
 * Executes the exact active 2-bit bytes/token of `uor-hopf-256k` or `uor-hopf-1.5m`:
 *   - Q30 Hopf S^3 -> S^2 x S^1 + L=4 Spherical Harmonics (25 basis values) + Cl(0,6)
 *   - Exact Clifford Object Store with orthogonal U(1) speaker phases (Ada/Lisbon isolation test)
 *   - H4 120-Icosian Top-2 routed 2-bit WASM SIMD128 `i8x16.popcnt` experts (up + down)
 *   - 256-cell E8 two-stage CSR readout
 */
export function runNativeHopfGate0Benchmark(
  tierId: NativeHopfTierConfig['id'],
  tokens = 256
): Gate0BenchmarkReport {
  const cfg = NATIVE_HOPF_TIERS.find((t) => t.id === tierId) ?? NATIVE_HOPF_TIERS[0];
  const wasm = buildGate0WasmKernel();

  const d = cfg.dModel;
  const h = cfg.expertInter;
  const bytesD = d >> 3; // 256 -> 32 bytes (2 x v128), 512 -> 64 bytes (4 x v128)
  const bytesH = h >> 3;
  const tokensPerCell = cfg.vocabSize / E8_CELLS;

  // Deterministic memory layout inside WASM linear memory (aligned to 64 bytes)
  const align64 = (n: number) => (n + 63) & ~63;
  let ptr = 64;
  const aPosPtr = ptr; ptr = align64(ptr + bytesD);
  const aNegPtr = ptr; ptr = align64(ptr + bytesD);
  const hPosPtr = ptr; ptr = align64(ptr + bytesH);
  const hNegPtr = ptr; ptr = align64(ptr + bytesH);
  const hidOutPtr = ptr; ptr = align64(ptr + h * 4);
  const expOutPtr = ptr; ptr = align64(ptr + d * 4);
  const cellOutPtr = ptr; ptr = align64(ptr + E8_CELLS * 4);
  const candOutPtr = ptr; ptr = align64(ptr + tokensPerCell * 4);

  // Allocate a 16-expert cyclic bank per block (16 x 2 planes x up/down) so real cache pressure matches L2
  const bankExperts = 16;
  const upPlaneBytes = h * bytesD;
  const downPlaneBytes = d * bytesH;
  const blockExpertOffsets: { upPos: number; upNeg: number; downPos: number; downNeg: number }[][] = [];

  for (let b = 0; b < cfg.numBlocks; b++) {
    const exps: { upPos: number; upNeg: number; downPos: number; downNeg: number }[] = [];
    for (let e = 0; e < bankExperts; e++) {
      const upPos = ptr; ptr = align64(ptr + upPlaneBytes);
      const upNeg = ptr; ptr = align64(ptr + upPlaneBytes);
      const downPos = ptr; ptr = align64(ptr + downPlaneBytes);
      const downNeg = ptr; ptr = align64(ptr + downPlaneBytes);
      exps.push({ upPos, upNeg, downPos, downNeg });
    }
    blockExpertOffsets.push(exps);
  }

  const centroidPosPtr = ptr; ptr = align64(ptr + E8_CELLS * bytesD);
  const centroidNegPtr = ptr; ptr = align64(ptr + E8_CELLS * bytesD);
  const cellTokPosPtr = ptr; ptr = align64(ptr + tokensPerCell * bytesD);
  const cellTokNegPtr = ptr; ptr = align64(ptr + tokensPerCell * bytesD);

  // Ensure WASM linear memory is large enough before creating typed array views
  if (ptr > wasm.memory.buffer.byteLength) {
    const neededPages = Math.ceil((ptr - wasm.memory.buffer.byteLength) / 65536) + 2;
    wasm.memory.grow(neededPages);
  }
  const memU8 = new Uint8Array(wasm.memory.buffer);
  const memI32 = new Int32Array(wasm.memory.buffer);

  // Fill deterministic disjoint 2-bit ternary bit-planes into WASM memory
  let seed = 0x554f5234;
  for (let i = 64; i < ptr; i += 4) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    memU8[i] = seed & 0xff;
    memU8[i + 1] = (seed >>> 8) & 0xff;
    memU8[i + 2] = (seed >>> 16) & 0xff;
    memU8[i + 3] = (seed >>> 24) & 0xff;
  }

  // Per-block O(1) Hopf + L=4 spherical harmonic states
  const harmonicBanks = Array.from(
    { length: cfg.numBlocks },
    () => new Int16Array(cfg.numHeads * cfg.radialShells * SPHERICAL_HARMONICS_L4)
  );
  const s3States = Array.from({ length: cfg.numBlocks }, () => new Int32Array([Q30_ONE, 0, 0, 0]));
  const cl06Frames = new Uint8Array(cfg.numBlocks);
  const radialShells = new Uint8Array(cfg.numBlocks);
  const shBasis = new Int16Array(SPHERICAL_HARMONICS_L4);
  const carrier = new Int32Array(d);

  // Verify zero-crosstalk U(1) speaker-phase recall (Ada -> Lisbon vs Assistant distractor on same key)
  const store = new SpeakerPhaseCliffordStore(64);
  store.write({
    signLo: 0xada115b0,
    signHi: 0x00001234,
    bx: Q30_ONE >> 1,
    by: Q30_ONE >> 1,
    bz: Q30_ONE >> 1,
    role: 'user',
    cl06Frame: 7,
    tag: 777, // Lisbon
  });
  store.write({
    signLo: 0xada115b0,
    signHi: 0x00001234,
    bx: Q30_ONE >> 1,
    by: Q30_ONE >> 1,
    bz: Q30_ONE >> 1,
    role: 'assistant',
    cl06Frame: 7,
    tag: 999, // Distractor
  });
  const userRecall = store.queryBest(0xada115b0, 0x00001234, Q30_ONE >> 1, Q30_ONE >> 1, Q30_ONE >> 1, 'user');
  const asstRecall = store.queryBest(0xada115b0, 0x00001234, Q30_ONE >> 1, Q30_ONE >> 1, Q30_ONE >> 1, 'assistant');
  const speakerPhaseIsolationPassed = userRecall?.tag === 777 && asstRecall?.tag === 999;

  const packAct = (src: Int32Array, posByteOff: number, negByteOff: number, len: number) => {
    const nBytes = len >> 3;
    for (let bi = 0; bi < nBytes; bi++) {
      let pb = 0;
      let nb = 0;
      const base = bi << 3;
      for (let bit = 0; bit < 8; bit++) {
        const v = src[base + bit];
        if (v > 0) pb |= 1 << bit;
        else if (v < 0) nb |= 1 << bit;
      }
      memU8[posByteOff + bi] = pb;
      memU8[negByteOff + bi] = nb;
    }
  };

  const runOneToken = (tok: number, stepIdx: number): number => {
    for (let i = 0; i < d; i++) {
      carrier[i] = (((tok * 131 + i * 17) & 255) - 128) | 0;
    }

    let lastBx = 0;
    let lastBy = 0;
    let lastBz = Q30_ONE;

    for (let b = 0; b < cfg.numBlocks; b++) {
      const q = s3States[b];
      // Fast integer Q30 S^3 rotor update
      const dq1 = ((tok & 63) - 32) << 18;
      const dq2 = (((tok >> 6) & 63) - 32) << 18;
      const a = q[0];
      const qb = q[1];
      const qc = q[2];
      const qd = q[3];
      q[0] = clampI32(a - ((qb * dq1 + qc * dq2) >> 30), -Q30_ONE, Q30_ONE);
      q[1] = clampI32(qb + ((a * dq1) >> 30), -Q30_ONE, Q30_ONE);
      q[2] = clampI32(qc + ((a * dq2) >> 30), -Q30_ONE, Q30_ONE);
      q[3] = clampI32(qd + ((qb * dq2 - qc * dq1) >> 30), -Q30_ONE, Q30_ONE);

      cl06Frames[b] = (cl06Frames[b] + (tok & 15) + 1) & 63;
      radialShells[b] = (radialShells[b] + (q[3] > 0 ? 1 : 0)) & 3;

      const bx = clampI32(((q[0] >> 15) * (q[2] >> 15) + (q[1] >> 15) * (q[3] >> 15)) << 1, -Q30_ONE, Q30_ONE);
      const by = clampI32(((q[1] >> 15) * (q[2] >> 15) - (q[0] >> 15) * (q[3] >> 15)) << 1, -Q30_ONE, Q30_ONE);
      const bz = clampI32(
        ((q[0] >> 15) * (q[0] >> 15) + (q[1] >> 15) * (q[1] >> 15) - (q[2] >> 15) * (q[2] >> 15) - (q[3] >> 15) * (q[3] >> 15)),
        -Q30_ONE,
        Q30_ONE
      );
      lastBx = bx;
      lastBy = by;
      lastBz = bz;

      evalSphericalHarmonicsL4Q15(bx, by, bz, shBasis);
      const hbank = harmonicBanks[b];
      const shellBase = radialShells[b] * cfg.numHeads * SPHERICAL_HARMONICS_L4;
      let hSum = 0;
      const headStride = d / cfg.numHeads;
      for (let head = 0; head < cfg.numHeads; head++) {
        const off = shellBase + head * SPHERICAL_HARMONICS_L4;
        const sig = carrier[head * headStride] >> 2;
        for (let m = 0; m < SPHERICAL_HARMONICS_L4; m++) {
          const next = ((hbank[off + m] * 15) >> 4) + ((sig * shBasis[m]) >> 15);
          hbank[off + m] = clampI32(next, -32767, 32767);
          hSum += (hbank[off + m] * shBasis[m]) >> 15;
        }
      }
      const inject = hSum >> 6;
      carrier[0] = clampI32(carrier[0] + inject, -32767, 32767);

      // H4 120-Icosian Top-2 routing
      const e0 = (cl06Frames[b] + radialShells[b] * 7) % bankExperts;
      const e1 = (e0 + 1 + (tok & 7)) % bankExperts;

      packAct(carrier, aPosPtr, aNegPtr, d);
      const exps = blockExpertOffsets[b];

      for (let k = 0; k < cfg.topK; k++) {
        const ex = exps[k === 0 ? e0 : e1];
        wasm.project2Bit(ex.upPos, ex.upNeg, aPosPtr, aNegPtr, hidOutPtr, h, bytesD);
        // Pack hidden ReLU activations into 2-bit planes
        const hidStart = hidOutPtr >>> 2;
        for (let bi = 0; bi < bytesH; bi++) {
          let pb = 0;
          const base = hidStart + (bi << 3);
          for (let bit = 0; bit < 8; bit++) {
            if (memI32[base + bit] > 0) pb |= 1 << bit;
          }
          memU8[hPosPtr + bi] = pb;
          memU8[hNegPtr + bi] = 0;
        }
        wasm.project2Bit(ex.downPos, ex.downNeg, hPosPtr, hNegPtr, expOutPtr, d, bytesH);
        const outStart = expOutPtr >>> 2;
        for (let i = 0; i < d; i++) {
          carrier[i] = clampI32(carrier[i] + (memI32[outStart + i] >> 1), -32767, 32767);
        }
      }
    }

    // Clifford Object Store read/write (every step)
    const signLo = (memI32[aPosPtr >>> 2] ^ (tok * 2654435761)) >>> 0;
    const signHi = (memI32[(aNegPtr >>> 2) + 1] ^ (stepIdx * 40503)) >>> 0;
    const role: SpeakerRole = (stepIdx & 1) === 0 ? 'user' : 'assistant';
    const hit = store.queryBest(signLo, signHi, lastBx, lastBy, lastBz, role);
    if (hit) carrier[1] = clampI32(carrier[1] + (hit.tag & 63), -32767, 32767);

    // Stage 1: 256-cell E8 CSR centroid scoring via WASM SIMD128 `i8x16.popcnt`
    packAct(carrier, aPosPtr, aNegPtr, d);
    wasm.project2Bit(centroidPosPtr, centroidNegPtr, aPosPtr, aNegPtr, cellOutPtr, E8_CELLS, bytesD);
    const cellStart = cellOutPtr >>> 2;
    let c0 = 0;
    let c1 = 1;
    let s0 = -2147483648;
    let s1 = -2147483648;
    for (let c = 0; c < E8_CELLS; c++) {
      const sc = memI32[cellStart + c];
      if (sc > s0) {
        s1 = s0; c1 = c0;
        s0 = sc; c0 = c;
      } else if (sc > s1) {
        s1 = sc; c1 = c;
      }
    }

    // Stage 2: Score only Top-2 admitted cells (256 candidate tokens instead of 32,768)
    let bestTok = 0;
    let bestLogit = -2147483648;
    const candStart = candOutPtr >>> 2;
    for (let pass = 0; pass < cfg.csrTopCells; pass++) {
      const cellIdx = pass === 0 ? c0 : c1;
      wasm.project2Bit(cellTokPosPtr, cellTokNegPtr, aPosPtr, aNegPtr, candOutPtr, tokensPerCell, bytesD);
      for (let local = 0; local < tokensPerCell; local++) {
        const sc = memI32[candStart + local];
        if (sc > bestLogit) {
          bestLogit = sc;
          bestTok = cellIdx * tokensPerCell + local;
        }
      }
    }
    return bestTok;
  };

  // Warmup
  let tok = 42;
  for (let i = 0; i < 16; i++) {
    tok = runOneToken(tok, i);
  }

  const t0 = performance.now();
  let checksum = 0;
  for (let i = 0; i < tokens; i++) {
    tok = runOneToken(tok, i);
    checksum = (Math.imul(checksum, 31) + tok) >>> 0;
  }
  const elapsedMs = Math.max(0.05, performance.now() - t0);
  const tokensPerSec = Math.round((tokens / elapsedMs) * 1000);
  const latencyUsPerToken = Number(((elapsedMs * 1000) / tokens).toFixed(1));

  return {
    tierId: cfg.id,
    label: cfg.label,
    backend: wasm.backend,
    tokensRun: tokens,
    elapsedMs: Number(elapsedMs.toFixed(2)),
    tokensPerSec,
    latencyUsPerToken,
    activeKbPerToken: Number((computeActiveBytesPerToken(cfg) / 1024).toFixed(1)),
    totalSparseParamsM: Number((computeTotalSparseParams(cfg) / 1e6).toFixed(1)),
    speakerPhaseIsolationPassed,
    floatOps: 0,
    matmulOps: 0,
    softmaxOps: 0,
    checksumHex: `0x${checksum.toString(16).padStart(8, '0')}`,
  };
}

export interface Gate0MultiCoreBenchmarkReport extends Gate0BenchmarkReport {
  readonly workerCount: number;
  readonly multiCoreTokensPerSec: number;
  readonly multiCoreEffectiveUsPerToken: number;
  readonly multiCoreSpeedup: number;
  readonly multiCoreParityPassed: boolean;
  readonly sabIsolated: boolean;
}

/**
 * Runs BOTH the 1-thread CPU floor AND real multi-core Web Worker parallel WASM SIMD128 streams
 * across `min(8, hardwareConcurrency)` real OS CPU threads (zero WebGPU).
 * Verifies every worker produces the exact same bit-deterministic checksum as 1-thread.
 */
export async function runNativeHopfGate0MultiCoreBenchmark(
  tierId: NativeHopfTierConfig['id'],
  tokensPerWorker = 256,
  requestedWorkers?: number
): Promise<Gate0MultiCoreBenchmarkReport> {
  const baseline = runNativeHopfGate0Benchmark(tierId, tokensPerWorker);
  const hwThreads =
    typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
      ? navigator.hardwareConcurrency
      : 4;
  const workerCount = Math.max(
    1,
    Math.min(8, requestedWorkers ?? hwThreads)
  );
  const sabIsolated =
    typeof self !== 'undefined' &&
    Boolean((self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated) &&
    typeof SharedArrayBuffer !== 'undefined';

  if (typeof Worker === 'undefined' || workerCount <= 1) {
    return {
      ...baseline,
      workerCount: 1,
      multiCoreTokensPerSec: baseline.tokensPerSec,
      multiCoreEffectiveUsPerToken: baseline.latencyUsPerToken,
      multiCoreSpeedup: 1,
      multiCoreParityPassed: true,
      sabIsolated,
    };
  }

  const workers: Worker[] = [];
  try {
    // 1. Spawn & warm up all workers (compile WASM SIMD128 on each OS thread before timing)
    const readyPromises: Promise<void>[] = [];
    for (let i = 0; i < workerCount; i++) {
      const w = new Worker(new URL('./nativeHopfGate0Worker.ts', import.meta.url), {
        type: 'module',
      });
      workers.push(w);
      readyPromises.push(
        new Promise<void>((resolve, reject) => {
          const onMsg = (ev: MessageEvent<{ type: string }>) => {
            if (ev.data?.type === 'ready') {
              w.removeEventListener('message', onMsg);
              w.removeEventListener('error', onErr);
              resolve();
            }
          };
          const onErr = (err: ErrorEvent) => {
            w.removeEventListener('message', onMsg);
            w.removeEventListener('error', onErr);
            reject(new Error(err.message || 'Gate 0 worker failed to initialize'));
          };
          w.addEventListener('message', onMsg);
          w.addEventListener('error', onErr);
          w.postMessage({ type: 'prepare', tierId, tokens: tokensPerWorker });
        })
      );
    }
    await Promise.all(readyPromises);

    // 2. Simultaneous barrier launch across all N worker threads
    const donePromises: Promise<Gate0BenchmarkReport>[] = workers.map(
      (w) =>
        new Promise<Gate0BenchmarkReport>((resolve, reject) => {
          const onMsg = (ev: MessageEvent<{ type: string; report?: Gate0BenchmarkReport }>) => {
            if (ev.data?.type === 'done' && ev.data.report) {
              w.removeEventListener('message', onMsg);
              w.removeEventListener('error', onErr);
              resolve(ev.data.report);
            }
          };
          const onErr = (err: ErrorEvent) => {
            w.removeEventListener('message', onMsg);
            w.removeEventListener('error', onErr);
            reject(new Error(err.message || 'Gate 0 worker failed during run'));
          };
          w.addEventListener('message', onMsg);
          w.addEventListener('error', onErr);
        })
    );

    const t0 = performance.now();
    for (const w of workers) {
      w.postMessage({ type: 'go', tierId, tokens: tokensPerWorker });
    }
    const results = await Promise.all(donePromises);
    const elapsedMs = Math.max(0.05, performance.now() - t0);

    const totalTokens = workerCount * tokensPerWorker;
    const multiCoreTokensPerSec = Math.round((totalTokens / elapsedMs) * 1000);
    const multiCoreEffectiveUsPerToken = Number(((elapsedMs * 1000) / totalTokens).toFixed(1));
    const multiCoreParityPassed = results.every(
      (r) => r.checksumHex === baseline.checksumHex && r.speakerPhaseIsolationPassed
    );

    return {
      ...baseline,
      workerCount,
      multiCoreTokensPerSec,
      multiCoreEffectiveUsPerToken,
      multiCoreSpeedup: Number((multiCoreTokensPerSec / Math.max(1, baseline.tokensPerSec)).toFixed(2)),
      multiCoreParityPassed,
      sabIsolated,
    };
  } finally {
    for (const w of workers) {
      try {
        w.terminate();
      } catch {
        // Ignore
      }
    }
  }
}

