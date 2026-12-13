import assert from 'node:assert/strict';
import test from 'node:test';
import {
  E8_ROOT_COUNT,
  HOPF_2I_COUNT,
  HOPF_BASE_COUNT,
  HOPF_FIBER_COUNT,
  getE8RootTable,
  getHopf2ICodebook,
  quantizeNearestE8Root,
  quantizeNearestHopf2I,
  runGeometricWeightCodeBakeoff,
} from './geometricWeightCodes.ts';

test('E8 lattice root system: 240 distinct roots, all norm^2 = 2, even-parity Hamming Type B', () => {
  const table = getE8RootTable();
  const seen = new Set<string>();

  for (let i = 0; i < E8_ROOT_COUNT; i++) {
    let normSq = 0;
    const coords: number[] = [];
    for (let k = 0; k < 8; k++) {
      const v = table.rootsFloat[i * 8 + k];
      normSq += v * v;
      coords.push(table.roots2x[i * 8 + k]);
    }
    assert.ok(Math.abs(normSq - 2.0) < 1e-12, `Root ${i} has norm^2=${normSq}`);
    const key = coords.join(',');
    assert.equal(seen.has(key), false, `Duplicate E8 root at ${i}`);
    seen.add(key);

    if (i >= 112) {
      // Type B: all ±1 in 2x units, even number of negatives
      const negs = coords.filter((c) => c === -1).length;
      assert.equal(negs % 2, 0, `Type B root ${i} has odd parity`);
    }
  }
  assert.equal(seen.size, E8_ROOT_COUNT);
});

test('E8 O(1) nearest-root quantizer matches exhaustive 240-root search on 500 random 8D vectors', () => {
  const table = getE8RootTable();
  let s = 987654321;
  const rand = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s / 0xffffffff) * 2 - 1;
  };

  const w = new Float64Array(8);
  for (let trial = 0; trial < 500; trial++) {
    for (let k = 0; k < 8; k++) w[k] = rand();
    const fast = quantizeNearestE8Root(w, 0);

    let bestDot = -Infinity;
    for (let i = 0; i < E8_ROOT_COUNT; i++) {
      let d = 0;
      for (let k = 0; k < 8; k++) d += w[k] * table.rootsFloat[i * 8 + k];
      if (d > bestDot) bestDot = d;
    }

    assert.ok(
      Math.abs(fast.dot - bestDot) < 1e-12,
      `Trial ${trial}: fast dot ${fast.dot} != brute-force ${bestDot}`
    );
  }
});

test('Hopf 2I (600-cell / H4): 120 unit quaternions, 30x4 C4 Hopf cosets, closed under all 14,400 products', () => {
  const cb = getHopf2ICodebook();
  assert.equal(cb.baseIdx.length, HOPF_2I_COUNT);

  const cosetCounts = new Int32Array(HOPF_BASE_COUNT);
  for (let i = 0; i < HOPF_2I_COUNT; i++) {
    const q0 = cb.quatsFloat[i * 4];
    const q1 = cb.quatsFloat[i * 4 + 1];
    const q2 = cb.quatsFloat[i * 4 + 2];
    const q3 = cb.quatsFloat[i * 4 + 3];
    const normSq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
    assert.ok(Math.abs(normSq - 1.0) < 1e-12, `Icosian ${i} not unit: normSq=${normSq}`);
    assert.ok(cb.baseIdx[i] < HOPF_BASE_COUNT);
    assert.ok(cb.fiberIdx[i] < HOPF_FIBER_COUNT);
    cosetCounts[cb.baseIdx[i]]++;
  }
  for (let b = 0; b < HOPF_BASE_COUNT; b++) {
    assert.equal(cosetCounts[b], HOPF_FIBER_COUNT, `Base coset ${b} does not have 4 fiber phases`);
  }

  // Verify full group closure: q_a * q_b in 2I for all 120 x 120 = 14,400 pairs
  const quantKey = (a: number, b: number, c: number, d: number) =>
    `${Math.round(a * 1e6)},${Math.round(b * 1e6)},${Math.round(c * 1e6)},${Math.round(d * 1e6)}`;
  const validSet = new Set<string>();
  for (let i = 0; i < HOPF_2I_COUNT; i++) {
    validSet.add(
      quantKey(
        cb.quatsFloat[i * 4],
        cb.quatsFloat[i * 4 + 1],
        cb.quatsFloat[i * 4 + 2],
        cb.quatsFloat[i * 4 + 3]
      )
    );
  }
  for (let a = 0; a < HOPF_2I_COUNT; a++) {
    const aw = cb.quatsFloat[a * 4];
    const ax = cb.quatsFloat[a * 4 + 1];
    const ay = cb.quatsFloat[a * 4 + 2];
    const az = cb.quatsFloat[a * 4 + 3];
    for (let b = 0; b < HOPF_2I_COUNT; b++) {
      const bw = cb.quatsFloat[b * 4];
      const bx = cb.quatsFloat[b * 4 + 1];
      const by = cb.quatsFloat[b * 4 + 2];
      const bz = cb.quatsFloat[b * 4 + 3];
      const pw = aw * bw - ax * bx - ay * by - az * bz;
      const px = aw * bx + ax * bw + ay * bz - az * by;
      const py = aw * by - ax * bz + ay * bw + az * bx;
      const pz = aw * bz + ax * by - ay * bx + az * bw;
      assert.equal(validSet.has(quantKey(pw, px, py, pz)), true, `Closure failed for (${a}, ${b})`);
    }
  }
});

test('Hopf 2I antipodal-reduced quantizer matches exhaustive 120-icosian search on 500 random 4D vectors', () => {
  const cb = getHopf2ICodebook();
  let s = 135792468;
  const rand = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s / 0xffffffff) * 2 - 1;
  };

  const w = new Float64Array(4);
  for (let trial = 0; trial < 500; trial++) {
    for (let k = 0; k < 4; k++) w[k] = rand();
    const fast = quantizeNearestHopf2I(w, 0);

    let bestDot = -Infinity;
    for (let i = 0; i < HOPF_2I_COUNT; i++) {
      let d = 0;
      for (let k = 0; k < 4; k++) d += w[k] * cb.quatsFloat[i * 4 + k];
      if (d > bestDot) bestDot = d;
    }

    const actualDot =
      w[0] * cb.quatsFloat[fast.index * 4] +
      w[1] * cb.quatsFloat[fast.index * 4 + 1] +
      w[2] * cb.quatsFloat[fast.index * 4 + 2] +
      w[3] * cb.quatsFloat[fast.index * 4 + 3];

    assert.ok(Math.abs(fast.dot - bestDot) < 1e-12, `Trial ${trial}: fast dot ${fast.dot} != ${bestDot}`);
    assert.ok(Math.abs(actualDot - bestDot) < 1e-12, `Trial ${trial}: actual dot ${actualDot} != ${bestDot}`);
  }
});

test('Rule 4 Bake-Off: E8 vs Hopf S^3 (2I) vs Ternary 2-bit add-only parity and SQNR benchmark', () => {
  const rows = runGeometricWeightCodeBakeoff(64, 256, 20261213);
  assert.equal(rows.length, 12);

  // Log exact measured bake-off table to stdout for scientific inspection
  console.log('\n=== Rule 4 Geometric Weight Code Bake-Off (64x256, measured) ===');
  for (const r of rows) {
    console.log(
      `${r.distribution.padEnd(16)} | ${r.scheme.padEnd(32)} | ${r.bitsPerWeight.toFixed(2)} bpw | SQNR ${r.sqnrDb.toFixed(2)} dB | cos ${r.matvecCosine.toFixed(4)} | add/w ${r.avgAddSubPerWeight.toFixed(2)} | parityErr ${r.addOnlyParityMaxRelErr.toExponential(1)}`
    );
  }

  for (const r of rows) {
    assert.ok(r.addOnlyParityMaxRelErr < 1e-4, `Add-only parity drifted for ${r.scheme}: ${r.addOnlyParityMaxRelErr}`);
    assert.ok(r.matvecCosine > 0.70, `Unexpectedly low cosine for ${r.scheme}: ${r.matvecCosine}`);
  }

  // Assert monotonic SQNR gain with 2-level residuals and that geometric codes beat Ternary 2-bit
  for (const dist of ['gaussian', 'heavy-tailed-t4'] as const) {
    const tern = rows.find((r) => r.distribution === dist && r.scheme.startsWith('Ternary'))!;
    const e8L1 = rows.find((r) => r.distribution === dist && r.scheme.includes('E8 Hamming-240 (1-level)'))!;
    const e8L2Half = rows.find((r) => r.distribution === dist && r.scheme.includes('2-lvl, g/2'))!;
    const e8L2Full = rows.find((r) => r.distribution === dist && r.scheme.includes('2-lvl, Q4'))!;
    const hopfL1 = rows.find((r) => r.distribution === dist && r.scheme.includes('1-level, Z[phi]'))!;
    const hopfL2 = rows.find((r) => r.distribution === dist && r.scheme.includes('Hopf S^3 2I (2-lvl'))!;
    assert.ok(e8L2Half.sqnrDb > e8L1.sqnrDb + 2.0, `Expected E8 2-lvl to beat E8 1-lvl on ${dist}`);
    assert.ok(e8L2Full.sqnrDb >= e8L2Half.sqnrDb, `Expected E8 2-lvl Q4 >= g/2 on ${dist}`);
    assert.ok(hopfL2.sqnrDb > hopfL1.sqnrDb + 2.0, `Expected Hopf 2-lvl to beat Hopf 1-lvl on ${dist}`);
    assert.ok(hopfL1.sqnrDb > tern.sqnrDb + 2.0, `Expected Hopf 1-lvl to beat Ternary on ${dist}`);
    assert.ok(e8L2Full.sqnrDb > tern.sqnrDb + 1.0, `Expected E8 2-lvl Q4 to beat Ternary on ${dist}`);
  }
});
