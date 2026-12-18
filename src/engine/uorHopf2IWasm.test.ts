import test from 'node:test';
import assert from 'node:assert/strict';

import {
  matvecHopf2IAddOnly,
  quantizeMatrixHopf2I,
} from './geometricWeightCodes.ts';
import {
  WasmSimd128Hopf2IEngine,
  benchmarkHopf2IWasmVsScalar,
  computeHopf2IParityHash,
  matvecHopf2IIntegerRef,
  packHopf2IMatrixForWasm,
  type Hopf2IPackedIntMatrix,
} from './uorHopf2IWasm.ts';

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x9e3779b9) | 0;
    let t = Math.imul(s ^ (s >>> 16), 0x85ebca6b);
    t ^= t >>> 13;
    t = Math.imul(t, 0xc2b2ae35);
    return ((t ^ (t >>> 16)) >>> 0) / 4294967296;
  };
}

function cosineSimilarity(a: Float64Array, b: Float64Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function assertExactMatvecParity(
  packed: Hopf2IPackedIntMatrix,
  actI16: Int16Array,
  outShift = 15,
  label = 'case'
): { outI32: Int32Array; outI64: BigInt64Array } {
  const ref = matvecHopf2IIntegerRef(packed, actI16, outShift);
  const engine = WasmSimd128Hopf2IEngine.fromMatrix(packed);
  const wasmFast = engine.matvec(0, actI16, outShift);
  const wasmFull = engine.matvecInt64(0, actI16, outShift);

  assert.equal(wasmFast.length, ref.outI32.length, `${label}: length mismatch`);
  for (let r = 0; r < packed.rows; r++) {
    assert.equal(wasmFast[r], ref.outI32[r], `${label}: row ${r} i32 fast mismatch`);
    assert.equal(wasmFull.outI32[r], ref.outI32[r], `${label}: row ${r} i32 full mismatch`);
    assert.equal(wasmFull.outI64[r], ref.outI64[r], `${label}: row ${r} i64 mismatch`);
  }
  return wasmFull;
}

test('WasmSimd128Hopf2IEngine matches BigInt ref bit-for-bit across modes, tail groups, and zero gains', () => {
  const rng = makeRng(0x20261217);
  const configs: Array<{ rows: number; cols: number; levels: 1 | 2; shareHalf: boolean; groupBlocks: number }> = [
    { rows: 8, cols: 64, levels: 1, shareHalf: true, groupBlocks: 16 },
    { rows: 12, cols: 128, levels: 2, shareHalf: true, groupBlocks: 16 },
    { rows: 10, cols: 128, levels: 2, shareHalf: false, groupBlocks: 16 },
    { rows: 7, cols: 76, levels: 2, shareHalf: true, groupBlocks: 8 }, // non-multiple tail group
  ];

  for (const cfg of configs) {
    const w = new Float32Array(cfg.rows * cfg.cols);
    for (let i = 0; i < w.length; i++) {
      // Zero out row 1 or specific blocks to verify zero-gain & zero-scale group skips
      w[i] = Math.floor(i / cfg.cols) === 1 ? 0 : (rng() * 2 - 1) * 0.75;
    }
    const q = quantizeMatrixHopf2I(w, cfg.rows, cfg.cols, cfg.levels, {
      groupBlocks: cfg.groupBlocks,
      shareLevel2HalfScale: cfg.shareHalf,
    });
    const packed = packHopf2IMatrixForWasm(q, cfg.shareHalf);
    // Force some zero block gains in row 0 and a mix of +/- activations
    packed.blockGainQ4[0] = 0;
    const act = new Int16Array(cfg.cols);
    for (let c = 0; c < cfg.cols; c++) {
      act[c] = ((rng() * 2048) | 0) - 1024;
    }

    assertExactMatvecParity(
      packed,
      act,
      15,
      `rows=${cfg.rows},cols=${cfg.cols},L=${cfg.levels},sh=${cfg.shareHalf}`
    );
  }
});

test('WasmSimd128Hopf2IEngine handles > 2^31 signed i64 accumulators and saturated negative activations bit-for-bit', () => {
  const rng = makeRng(0x64b175);
  const rows = 4;
  const cols = 128; // 32 blocks per row = 2 groups of 16
  const w = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const sign = r % 2 === 0 ? 1 : -1;
    for (let c = 0; c < cols; c++) {
      w[r * cols + c] = sign * (0.4 + 0.3 * rng());
    }
  }
  const q = quantizeMatrixHopf2I(w, rows, cols, 2, { shareLevel2HalfScale: true });
  const packed = packHopf2IMatrixForWasm(q, true);

  // Saturated activations pushing group * gScale well past +/- 2^31 in i64
  const act = new Int16Array(cols);
  for (let c = 0; c < cols; c++) {
    act[c] = c % 3 === 0 ? -32768 : 24000;
  }

  const res = assertExactMatvecParity(packed, act, 15, 'i64_gt_2p31');
  const maxAbs64 = res.outI64.reduce((m, v) => (v < 0n ? (-v > m ? -v : m) : v > m ? v : m), 0n);
  assert.ok(maxAbs64 > 2_147_483_647n, `Expected i64 accumulator > 2^31, got ${maxAbs64}`);
});

test('WasmSimd128Hopf2IEngine agrees closely with float64 matvecHopf2IAddOnly (cosine > 0.99999)', () => {
  const rng = makeRng(0xabcdef12);
  const rows = 32;
  const cols = 128;
  const w = new Float32Array(rows * cols);
  for (let i = 0; i < w.length; i++) w[i] = (rng() * 2 - 1) * 0.5;
  const xI32 = new Int32Array(cols);
  const xI16 = new Int16Array(cols);
  for (let i = 0; i < cols; i++) {
    const v = ((rng() * 1024) | 0) - 512;
    xI32[i] = v;
    xI16[i] = v;
  }

  const q = quantizeMatrixHopf2I(w, rows, cols, 2, { shareLevel2HalfScale: true });
  const refFloat = matvecHopf2IAddOnly(q, xI32, true).out;
  const packed = packHopf2IMatrixForWasm(q, true);
  const engine = WasmSimd128Hopf2IEngine.fromMatrix(packed);
  const wasmFloat = engine.matvecFloat64(0, xI16);

  const cos = cosineSimilarity(refFloat, wasmFloat);
  assert.ok(cos > 0.99999, `Expected cosine > 0.99999 vs float64 add-only ref, got ${cos}`);
});

test('WasmSimd128Hopf2IEngine outperforms scalar BigInt ref on (256 x 512) and computeHopf2IParityHash catches 1-byte tamper', () => {
  const bench = benchmarkHopf2IWasmVsScalar(256, 512, 8);
  assert.equal(bench.bitExact, true, 'Benchmark run must be bit-exact');
  assert.ok(
    bench.speedup > 1,
    `Expected WASM SIMD128 to beat scalar BigInt ref (got ${bench.speedup}x: wasm=${bench.wasmMs}ms, ref=${bench.scalarBigIntMs}ms)`
  );

  // Parity tamper checks across every packed plane
  const w = new Float32Array(8 * 64).fill(0.25);
  const packed = packHopf2IMatrixForWasm(quantizeMatrixHopf2I(w, 8, 64, 2), true);
  const h0 = computeHopf2IParityHash(packed);
  assert.equal(h0, computeHopf2IParityHash(packed));

  const t1 = { ...packed, idx1: packed.idx1.slice() };
  t1.idx1[3] ^= 0x01;
  assert.notEqual(computeHopf2IParityHash(t1), h0);

  const t2 = { ...packed, idx2: packed.idx2.slice() };
  t2.idx2[5] ^= 0x01;
  assert.notEqual(computeHopf2IParityHash(t2), h0);

  const t3 = { ...packed, blockGainQ4: packed.blockGainQ4.slice() };
  t3.blockGainQ4[7] ^= 0x01;
  assert.notEqual(computeHopf2IParityHash(t3), h0);

  const t4 = { ...packed, gScaleU16: packed.gScaleU16.slice() };
  t4.gScaleU16[1] ^= 0x01;
  assert.notEqual(computeHopf2IParityHash(t4), h0);
});
