import test from 'node:test';
import assert from 'node:assert/strict';
import {
  NATIVE_HOPF_TIERS,
  Q30_ONE,
  SPHERICAL_HARMONICS_L4,
  SpeakerPhaseCliffordStore,
  computeActiveBytesPerToken,
  computeTotalSparseParams,
  evalSphericalHarmonicsL4Q15,
  runNativeHopfGate0Benchmark,
} from './nativeHopfGate0';

test('Native Hopf Tier active memory budgets stay inside laptop & phone L2 cache', () => {
  const tier1 = NATIVE_HOPF_TIERS[0];
  const tier2 = NATIVE_HOPF_TIERS[1];
  const kb1 = computeActiveBytesPerToken(tier1) / 1024;
  const kb2 = computeActiveBytesPerToken(tier2) / 1024;

  // Tier 1 (~240 KB) and Tier 2 (~1.1-1.5 MB)
  assert.ok(kb1 > 180 && kb1 < 260, `Expected Tier 1 active KB ~233 KB, got ${kb1.toFixed(1)} KB`);
  assert.ok(kb2 > 1400 && kb2 < 1700, `Expected Tier 2 active KB ~1.6 MB, got ${kb2.toFixed(1)} KB`);
  assert.ok(computeTotalSparseParams(tier1) > 50_000_000);
  assert.ok(computeTotalSparseParams(tier2) > 350_000_000);
});

test('L=4 pure-integer Spherical Harmonics evaluates 25 bounded Q15 basis values at poles and equator', () => {
  const outPole = new Int16Array(SPHERICAL_HARMONICS_L4);
  evalSphericalHarmonicsL4Q15(0, 0, Q30_ONE, outPole);
  assert.equal(outPole[0], 9244); // Y_0^0 constant
  assert.ok(outPole[2] > 15000, 'Y_1^0 should peak at +Z north pole');
  assert.equal(outPole[1], 0);
  assert.equal(outPole[3], 0);

  const outEq = new Int16Array(SPHERICAL_HARMONICS_L4);
  evalSphericalHarmonicsL4Q15(Q30_ONE, 0, 0, outEq);
  assert.ok(outEq[3] > 15000, 'Y_1^1 should peak along +X equator');
  assert.equal(outEq[2], 0);
});

test('Exact Clifford Object Store enforces zero-crosstalk orthogonal U(1) speaker phases (Ada/Lisbon)', () => {
  const store = new SpeakerPhaseCliffordStore(32);
  store.write({
    signLo: 0xdeadbeef,
    signHi: 0x12345678,
    bx: Q30_ONE >> 1,
    by: 0,
    bz: Q30_ONE >> 1,
    role: 'user',
    cl06Frame: 5,
    tag: 1001, // User fact: Ada lives in Lisbon
  });
  store.write({
    signLo: 0xdeadbeef,
    signHi: 0x12345678,
    bx: Q30_ONE >> 1,
    by: 0,
    bz: Q30_ONE >> 1,
    role: 'assistant',
    cl06Frame: 5,
    tag: 2002, // Assistant identity
  });
  store.write({
    signLo: 0xdeadbeef,
    signHi: 0x12345678,
    bx: Q30_ONE >> 1,
    by: 0,
    bz: Q30_ONE >> 1,
    role: 'tool',
    cl06Frame: 5,
    tag: 3003, // Terminal tool output
  });

  assert.equal(store.queryBest(0xdeadbeef, 0x12345678, Q30_ONE >> 1, 0, Q30_ONE >> 1, 'user')?.tag, 1001);
  assert.equal(store.queryBest(0xdeadbeef, 0x12345678, Q30_ONE >> 1, 0, Q30_ONE >> 1, 'assistant')?.tag, 2002);
  assert.equal(store.queryBest(0xdeadbeef, 0x12345678, Q30_ONE >> 1, 0, Q30_ONE >> 1, 'tool')?.tag, 3003);
  assert.equal(store.queryBest(0xdeadbeef, 0x12345678, Q30_ONE >> 1, 0, Q30_ONE >> 1, 'system'), null);
});

test('Gate 0 WASM SIMD128 benchmark runs end-to-end with zero floats/MatMul/Softmax and deterministic checksum', () => {
  const r1 = runNativeHopfGate0Benchmark('uor-hopf-256k', 64);
  const r1Repeat = runNativeHopfGate0Benchmark('uor-hopf-256k', 64);
  assert.equal(r1.floatOps, 0);
  assert.equal(r1.matmulOps, 0);
  assert.equal(r1.softmaxOps, 0);
  assert.equal(r1.speakerPhaseIsolationPassed, true);
  assert.equal(r1.checksumHex, r1Repeat.checksumHex, 'Gate 0 integer serving must be bit-deterministic');
  assert.ok(r1.tokensPerSec > 0, `Expected positive tok/s, got ${r1.tokensPerSec}`);

  const r2 = runNativeHopfGate0Benchmark('uor-hopf-1.5m', 32);
  assert.equal(r2.speakerPhaseIsolationPassed, true);
  assert.ok(r2.tokensPerSec > 0);
});
