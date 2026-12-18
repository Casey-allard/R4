import assert from 'node:assert/strict';
import test from 'node:test';

import { quantizeMatrixHopf2I } from './geometricWeightCodes.ts';
import {
  WasmSimd128Hopf2IEngine,
  matvecHopf2IIntegerRef,
  packHopf2IMatrixForWasm,
} from './uorHopf2IWasm.ts';
import {
  HOPF2I_MATVEC_WGSL,
  WebGpuHopf2IEngine,
  benchmarkHopf2IWebGpuVsWasm,
  packHopf2IBlocksU32,
  simulateHopf2IWgslBitExact,
} from './uorHopf2IWebGpu.ts';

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

test('simulateHopf2IWgslBitExact matches BigInt ref and WASM SIMD128 bit-for-bit across all modes & > 2^31 i64 accumulators', () => {
  const rng = makeRng(0x99887766);
  const cases: Array<{
    rows: number;
    cols: number;
    levels: 1 | 2;
    shareHalf: boolean;
    groupBlocks: number;
    saturated: boolean;
  }> = [
    { rows: 6, cols: 64, levels: 1, shareHalf: true, groupBlocks: 16, saturated: false },
    { rows: 8, cols: 128, levels: 2, shareHalf: true, groupBlocks: 16, saturated: false },
    { rows: 8, cols: 128, levels: 2, shareHalf: false, groupBlocks: 16, saturated: false },
    { rows: 5, cols: 76, levels: 2, shareHalf: true, groupBlocks: 8, saturated: false },
    { rows: 4, cols: 128, levels: 2, shareHalf: true, groupBlocks: 16, saturated: true },
  ];

  for (const cfg of cases) {
    const w = new Float32Array(cfg.rows * cfg.cols);
    for (let i = 0; i < w.length; i++) {
      const r = Math.floor(i / cfg.cols);
      if (!cfg.saturated && r === 1) {
        w[i] = 0;
      } else {
        const sign = cfg.saturated ? (r % 2 === 0 ? 1 : -1) : 1;
        w[i] = cfg.saturated ? sign * (0.45 + 0.3 * rng()) : (rng() * 2 - 1) * 0.7;
      }
    }
    const q = quantizeMatrixHopf2I(w, cfg.rows, cfg.cols, cfg.levels, {
      groupBlocks: cfg.groupBlocks,
      shareLevel2HalfScale: cfg.shareHalf,
    });
    const packed = packHopf2IMatrixForWasm(q, cfg.shareHalf);
    if (!cfg.saturated) packed.blockGainQ4[0] = 0;

    const act = new Int16Array(cfg.cols);
    for (let c = 0; c < cfg.cols; c++) {
      act[c] = cfg.saturated ? (c % 3 === 0 ? -32768 : 24500) : ((rng() * 2048) | 0) - 1024;
    }

    const ref = matvecHopf2IIntegerRef(packed, act, 15);
    const wasm = WasmSimd128Hopf2IEngine.fromMatrix(packed).matvecInt64(0, act, 15);
    const wgslSim = simulateHopf2IWgslBitExact(packed, act, 15);

    for (let r = 0; r < cfg.rows; r++) {
      assert.equal(wgslSim.outI32[r], ref.outI32[r], `WGSL sim i32 mismatch row=${r}`);
      assert.equal(wgslSim.outI64[r], ref.outI64[r], `WGSL sim i64 mismatch row=${r}`);
      assert.equal(wgslSim.outI64[r], wasm.outI64[r], `WGSL vs WASM i64 mismatch row=${r}`);
    }

    if (cfg.saturated) {
      const maxAbs = wgslSim.outI64.reduce((m, v) => (v < 0n ? (-v > m ? -v : m) : v > m ? v : m), 0n);
      assert.ok(maxAbs > 2_147_483_647n, `Expected >2^31 i64 accumulator, got ${maxAbs}`);
    }
  }
});

test('packHopf2IBlocksU32 and WGSL shader source pass structural checks and Node fallback is graceful', async () => {
  const w = new Float32Array(64 * 128).fill(0.35);
  const packed = packHopf2IMatrixForWasm(quantizeMatrixHopf2I(w, 64, 128, 2), true);
  const words = packHopf2IBlocksU32(packed);
  assert.equal(words.length, packed.idx1.length);
  for (let i = 0; i < 32; i++) {
    assert.equal(words[i] & 0xff, packed.idx1[i]);
    assert.equal((words[i] >>> 8) & 0xff, packed.idx2[i]);
    assert.equal((words[i] >>> 16) & 0xff, packed.blockGainQ4[i]);
  }

  assert.match(HOPF2I_MATVEC_WGSL, /@compute @workgroup_size\(64\)/);
  assert.match(HOPF2I_MATVEC_WGSL, /fn hopf2i_matvec_main/);
  assert.match(HOPF2I_MATVEC_WGSL, /struct I64/);
  assert.match(HOPF2I_MATVEC_WGSL, /53020u/);

  const gpuEngine = await WebGpuHopf2IEngine.create(packed);
  assert.equal(gpuEngine, null, 'Node test environment without navigator.gpu should return null gracefully');

  const bench = await benchmarkHopf2IWebGpuVsWasm(64, 128, 3);
  assert.equal(bench.wasmBitExact, true);
  assert.ok(bench.wasmMs > 0);
  assert.equal(bench.webgpuAvailable, false);
  assert.equal(bench.webgpuError, null);
});
