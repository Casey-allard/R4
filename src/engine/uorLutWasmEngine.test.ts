import test from 'node:test';
import assert from 'node:assert/strict';
import {
  WasmSimd128BitplaneEngine,
  UorlV9WasmRunner,
  benchmarkUorlV9Runner,
  createDeterministicUorlV9Package,
  getCl06Table,
  integerSparsemaxQ15,
  isUorlV9Buffer,
  normalizeHuggingFaceUrl,
  parseUorlV9Model,
  UORL_V9_VERSION,
} from './uorLutWasmEngine.ts';
import { Q15_ONE } from './uorLutLoader.ts';

function popcnt32Ref(x: number): number {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

test('WASM SIMD128 i8x16.popcnt kernel compiles and is bit-exact against scalar SWAR reference', () => {
  const wasm = new WasmSimd128BitplaneEngine(16);
  assert.equal(wasm.simdEnabled, true, 'WebAssembly SIMD128 must compile and instantiate cleanly in V8/Chromium');

  const rows = 32;
  const cols = 256; // 4 x 64-bit words = 2 x v128 per row
  const wordsPerRow = 4;
  const u32PerRow = wordsPerRow * 2;
  const posU32 = new Uint32Array(rows * u32PerRow);
  const negU32 = new Uint32Array(rows * u32PerRow);
  const rowScaleQ15 = new Int16Array(rows);

  let s = 1337;
  const next = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s;
  };
  for (let i = 0; i < posU32.length; i++) {
    const m = next();
    const sg = next();
    posU32[i] = (m & sg) >>> 0;
    negU32[i] = (m & ~sg) >>> 0;
  }
  for (let r = 0; r < rows; r++) rowScaleQ15[r] = 1024 + (r * 37);

  const handle = wasm.uploadMatrix({ rows, cols, wordsPerRow, posU32, negU32, rowScaleQ15 });
  const apPtr = wasm.allocAligned(handle.strideBytes * 3);
  const anPtr = wasm.allocAligned(handle.strideBytes * 3);
  const outPtr = wasm.allocAligned(rows * 4);
  const u32 = wasm.getU32View();
  const apBase = apPtr >>> 2;
  const anBase = anPtr >>> 2;
  const strideU32 = handle.strideBytes >>> 2;
  for (let p = 0; p < 3; p++) {
    for (let i = 0; i < strideU32; i++) {
      const m = next();
      const sg = next();
      u32[apBase + p * strideU32 + i] = (m & sg) >>> 0;
      u32[anBase + p * strideU32 + i] = (m & ~sg) >>> 0;
    }
  }

  wasm.matvecInt4(handle, apPtr, anPtr, outPtr, 10);
  const out = wasm.getI32View().subarray(outPtr >>> 2, (outPtr >>> 2) + rows);

  // Bit-exact check against pure scalar reference
  for (let r = 0; r < rows; r++) {
    let d0 = 0, d1 = 0, d2 = 0;
    for (let i = 0; i < u32PerRow; i++) {
      const wp = posU32[r * u32PerRow + i];
      const wn = negU32[r * u32PerRow + i];
      const ap0 = u32[apBase + i], an0 = u32[anBase + i];
      const ap1 = u32[apBase + strideU32 + i], an1 = u32[anBase + strideU32 + i];
      const ap2 = u32[apBase + 2 * strideU32 + i], an2 = u32[anBase + 2 * strideU32 + i];
      d0 += popcnt32Ref(wp & ap0) + popcnt32Ref(wn & an0) - popcnt32Ref(wp & an0) - popcnt32Ref(wn & ap0);
      d1 += popcnt32Ref(wp & ap1) + popcnt32Ref(wn & an1) - popcnt32Ref(wp & an1) - popcnt32Ref(wn & ap1);
      d2 += popcnt32Ref(wp & ap2) + popcnt32Ref(wn & an2) - popcnt32Ref(wp & an2) - popcnt32Ref(wn & ap2);
    }
    const expected = ((d0 + (d1 << 1) + (d2 << 2)) * rowScaleQ15[r]) >> 10;
    assert.equal(out[r], expected, `Row ${r} mismatch: wasm=${out[r]} vs ref=${expected}`);
  }
});

test('Cl+(0,6) 64-frame group satisfies all group axioms (Latin-square, 262,144-triple associativity, homomorphism) and Exact Integer Epanechnikov Sparsemax sums to 32768', () => {
  const g = getCl06Table();
  let nonComm = 0;

  assert.equal(g.generators[0], 0, 'generators[0] must be identity');
  const genSet = new Set<number>(Array.from(g.generators));
  assert.equal(genSet.size, 16, 'generators[0..15] must be 16 distinct frames (identity + 15 bivectors)');

  for (let a = 0; a < 64; a++) {
    assert.equal(g.compose[a], a, `Left identity failed for ${a}`);
    assert.equal(g.compose[a * 64], a, `Right identity failed for ${a}`);
    assert.equal(g.compose[a * 64 + g.inverse[a]], 0);
    assert.equal(g.compose[g.inverse[a] * 64 + a], 0);
    const rowSeen = new Uint8Array(64);
    const colSeen = new Uint8Array(64);
    for (let b = 0; b < 64; b++) {
      const ab = g.compose[a * 64 + b];
      const ba = g.compose[b * 64 + a];
      assert.equal(rowSeen[ab], 0, `Row ${a} is not a Latin-square permutation (duplicate ${ab})`);
      assert.equal(colSeen[ba], 0, `Column ${a} is not a Latin-square permutation (duplicate ${ba})`);
      rowSeen[ab] = 1;
      colSeen[ba] = 1;
      if (ab !== ba) nonComm++;
    }
  }
  assert.ok(nonComm > 1000, `Expected >1000 non-commuting pairs, got ${nonComm}`);

  // Exhaustive associativity across all 64^3 = 262,144 triples
  for (let a = 0; a < 64; a++) {
    const aRow = a * 64;
    for (let b = 0; b < 64; b++) {
      const abRow = g.compose[aRow + b] * 64;
      const bRow = b * 64;
      for (let c = 0; c < 64; c++) {
        const lhs = g.compose[abRow + c];
        const rhs = g.compose[aRow + g.compose[bRow + c]];
        if (lhs !== rhs) {
          assert.fail(`Associativity failed for (${a}, ${b}, ${c}): ${lhs} !== ${rhs}`);
        }
      }
    }
  }

  // Verify 8D signed-axis action homomorphism: F_a(F_b(x)) === F_{ab}(x) for all 4,096 pairs
  const input = [11, -22, 33, -44, 55, -66, 77, -88];
  const apply = (frame: number, vec: number[]): number[] => {
    const out = new Array<number>(8);
    const base = frame * 8;
    for (let j = 0; j < 8; j++) {
      out[g.perm[base + j]] = g.sign[base + j] * vec[j];
    }
    return out;
  };
  for (let a = 0; a < 64; a++) {
    for (let b = 0; b < 64; b++) {
      const seq = apply(a, apply(b, input));
      const comp = apply(g.compose[a * 64 + b], input);
      assert.deepEqual(seq, comp, `8D action homomorphism failed for (${a}, ${b})`);
    }
  }

  const scores = new Int32Array([24000, 20000, -12000, -30000, 1000, 21500]);
  const w = new Int32Array(6);
  const sup = integerSparsemaxQ15(scores, 6, w);
  const sum = w.reduce((acc, v) => acc + v, 0);
  assert.equal(sum, Q15_ONE);
  assert.equal(w[2], 0);
  assert.equal(w[3], 0);
  assert.ok(sup >= 1 && sup <= 4);
});

test('UORL v9 binary roundtrip preserves embedded tokenizer + manifest and runs deterministically via WASM SIMD128', () => {
  const { model, bytes } = createDeterministicUorlV9Package({
    numBlocks: 2,
    dModel: 128,
    numHeads: 4,
    numExperts: 8,
    expertInter: 64,
    sharedInter: 64,
    vocabSize: 256,
    roDim: 64,
    windowSlots: 32,
  });
  assert.equal(isUorlV9Buffer(bytes), true);
  const parsed = parseUorlV9Model(bytes);
  assert.equal(parsed.header.version, UORL_V9_VERSION);
  assert.equal(parsed.header.maxL, 4);
  assert.ok(parsed.embeddedTokenizerJson && parsed.embeddedTokenizerJson.includes('Kuramoto'));
  assert.equal(parsed.manifest?.tier, 'uor-sh-v9-browser-simd128');

  const runnerA = new UorlV9WasmRunner(model);
  const runnerB = new UorlV9WasmRunner(parsed);
  for (const tok of [1, 7, 13, 42, 99, 3, 17, 5]) {
    const a = runnerA.stepToken(tok);
    const b = runnerB.stepToken(tok);
    assert.equal(a, b, 'Serialized/deserialized UORL v9 model must produce bit-identical predictions');
  }

  const bench = benchmarkUorlV9Runner(runnerB, 128);
  assert.equal(bench.simdEnabled, true);
  assert.equal(bench.zeroSoftmax, true);
  assert.ok(bench.singleThreadTokensPerSec > 0);
  console.log(
    `[UORL v9 WASM SIMD128] 1T=${bench.singleThreadTokensPerSec.toLocaleString()} tok/s | ` +
      `est ${bench.hardwareThreads}T=${bench.estimatedMultiCoreTokensPerSec.toLocaleString()} tok/s | ` +
      `kernel=${bench.kernelBitplaneGopsPerSec} Gops/s | Cl(0,6)=f${bench.lastCl06Frame} | ` +
      `sparsemax_k=${bench.lastSparsemaxSupport} | file=${bench.fileKb} KB`
  );
});

test('HuggingFace URL normalizer handles hf:// and /blob/main/ paths cleanly', () => {
  assert.equal(
    normalizeHuggingFaceUrl('hf://uor-r4/uor-sh-sub1gb/uor-r4-v9.uor-lut'),
    'https://huggingface.co/uor-r4/uor-sh-sub1gb/resolve/main/uor-r4-v9.uor-lut'
  );
  assert.equal(
    normalizeHuggingFaceUrl('https://huggingface.co/org/repo/blob/main/weights.uor-lut'),
    'https://huggingface.co/org/repo/resolve/main/weights.uor-lut'
  );
});
