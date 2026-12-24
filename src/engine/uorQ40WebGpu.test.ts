import test from 'node:test';
import assert from 'node:assert/strict';

import {
  ALL_Q40_WGSL_SHADERS,
  auditQ40WgslZeroFloat,
  DEFAULT_MOE_LRU_BYTES,
  LruByteCache,
  MAX_SLAB_BYTES,
  micro4LayerConfig,
  planUorqSlabs,
  PleHybridOpfsReader,
  qwen4Config35B,
} from './uorQ40WebGpu.ts';
import { decodePleRow18BQ16 } from './uorQ40Wasm.ts';

test('ALL_Q40_WGSL_SHADERS covers 25 pure-integer shaders with zero float opcodes', () => {
  assert.equal(ALL_Q40_WGSL_SHADERS.length, 25);
  for (const s of ALL_Q40_WGSL_SHADERS) {
    const res = auditQ40WgslZeroFloat(s.code);
    assert.equal(
      res.ok,
      true,
      `Shader ${s.name} violated zero-float audit: ${res.violations.join(', ')}`
    );
    assert.equal(res.violations.length, 0);
  }
});

test('auditQ40WgslZeroFloat catches planted floating-point defects', () => {
  for (const bad of [
    'let x: f32 = 1.0;',
    'let x: f16 = 1.0h;',
    'let y = exp(z);',
    'let y = log(z);',
    'let y = sqrt(z);',
    'let y = sin(z);',
    'let y = cos(z);',
    'let y = pow(a, b);',
  ]) {
    const res = auditQ40WgslZeroFloat(bad);
    assert.equal(res.ok, false, `Expected planted defect to fail: ${bad}`);
    assert.ok(res.violations.length > 0);
  }
});

test('planUorqSlabs respects MAX_SLAB_BYTES and keeps every tensor intact & 4B aligned', () => {
  const tensors = [
    { name: 't0', nbytes: 60 * 1024 * 1024, kind: 6, fileOffset: 0 },
    { name: 't1', nbytes: 60 * 1024 * 1024, kind: 6, fileOffset: 60 * 1024 * 1024 },
    { name: 't2', nbytes: 40 * 1024 * 1024 + 2, kind: 6, fileOffset: 120 * 1024 * 1024 },
    { name: 't3', nbytes: 120 * 1024 * 1024, kind: 6, fileOffset: 161 * 1024 * 1024 },
  ];
  const plan = planUorqSlabs(tensors, MAX_SLAB_BYTES);
  assert.equal(plan.slabSizes.length, 3);
  for (const sz of plan.slabSizes) {
    assert.ok(sz <= MAX_SLAB_BYTES);
    assert.equal(sz % 4, 0);
  }
  for (const e of plan.entries) {
    assert.equal(e.slabOffset % 4, 0);
    assert.ok(e.slabOffset + e.nbytes <= plan.slabSizes[e.slabIndex]);
  }
});

test('LruByteCache hits, evicts least-recently-used, and enforces byte budget', () => {
  const c = new LruByteCache(10);
  c.set(1, new Uint8Array(4));
  c.set(2, new Uint8Array(4));
  assert.ok(c.get(1)); // touch 1 so 2 is LRU
  c.set(3, new Uint8Array(4)); // must evict 2
  assert.equal(c.get(2), undefined);
  assert.ok(c.get(1));
  assert.ok(c.get(3));
});

test('PleHybridOpfsReader decodes hot 18B rows identically to Rust/WASM reference', () => {
  // Build minimal valid UORP v3 KIND_PLE_HYBRID_SIGN1 (19) with 64 rows, row 5 hot
  const cbLen = 0;
  const nRows = 64;
  const nHot = 1;
  const hotOff = 64 + cbLen + 8 + 4;
  const buf = new Uint8Array(hotOff + 18);
  const dv = new DataView(buf.buffer);
  buf.set([0x55, 0x4f, 0x52, 0x50], 0); // "UORP"
  dv.setBigUint64(16, BigInt(nRows), true);
  dv.setUint32(24, 19, true); // KIND_PLE_HYBRID_SIGN1
  dv.setUint32(28, 0x3c00, true); // scale 1.0
  dv.setUint32(32, cbLen, true);
  dv.setBigUint64(36, BigInt(nHot), true);
  dv.setBigUint64(44, 0n, true); // no VQ1B fallback
  dv.setUint32(64, 1 << 5, true); // row 5 is hot
  dv.setUint32(72, 0, true); // rank prefix[0] = 0
  const hotRow = new Uint8Array(18);
  for (let i = 0; i < 16; i++) hotRow[i] = (i * 19 + 3) & 0xff;
  hotRow[16] = 0x00;
  hotRow[17] = 0x3c; // f16 1.0
  buf.set(hotRow, hotOff);

  const rd = new PleHybridOpfsReader({
    read(target, opts) {
      const at = opts?.at ?? 0;
      const dst = new Uint8Array(target.buffer, target.byteOffset, target.byteLength);
      dst.set(buf.subarray(at, at + dst.byteLength));
      return dst.byteLength;
    },
  });
  const gotHot = new Int32Array(128);
  const expHot = new Int32Array(128);
  rd.readRowQ16(5, gotHot);
  decodePleRow18BQ16(hotRow, expHot);
  assert.deepEqual(gotHot, expHot);

  const gotCold = new Int32Array(128);
  rd.readRowQ16(6, gotCold);
  assert.equal(gotCold.every((v) => v === 0), true);
});

test('UorQ40WebGpuEngine memory budget stays well under 4 GB browser RAM cap', () => {
  const cfg = qwen4Config35B();
  const micro = micro4LayerConfig();
  assert.equal(cfg.nLayer, 40);
  assert.equal(micro.nLayer, 4);
  const hotCoreAndVocabTail = 938_714_368 + 93_233_312;
  assert.ok(hotCoreAndVocabTail + DEFAULT_MOE_LRU_BYTES < 2 * 1024 * 1024 * 1024);
  assert.ok(hotCoreAndVocabTail + DEFAULT_MOE_LRU_BYTES < 4 * 1024 * 1024 * 1024);
});
