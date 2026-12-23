import assert from "node:assert/strict";
import test from "node:test";
import {
  auditQ40WasmZeroFloat,
  buildQ40PopcntWasmBytes,
  createQ40WasmPopcntKernel,
  decodePleHybridSign1RowQ16,
  decodePleRow18BQ16,
  decodePleVq1bRowQ16,
  KIND_PLE_HYBRID_SIGN1,
  dotBw164096G512Row,
  dotE8240G512Row,
  isqrtBigInt,
  lutDecayExpQ16,
  lutSigmoidQ16,
  makeBw16Tables,
  makeE8256I8,
  Q16_ONE,
  qsaCubicRationalQ16,
  qsaRatPoly16Q16,
  quantizeNearest2iQ16,
  s3ClassScoreQ16,
} from "./uorQ40Wasm.ts";

test("uorQ40Wasm passes static zero-float bytecode audit and catches planted f32.add", () => {
  const bytes = buildQ40PopcntWasmBytes();
  const res = auditQ40WasmZeroFloat(bytes);
  assert.equal(res.ok, true);
  assert.deepEqual(res.fpOpcodes, []);

  // Plant a synthetic f32.add (0x92) opcode into a tiny dummy module
  const bad = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    10, 6, 1, 4, 0, 0x92, 0x0b, 0x0b,
  ]);
  const badRes = auditQ40WasmZeroFloat(bad);
  assert.equal(badRes.ok, false);
  assert.ok(badRes.fpOpcodes.length > 0);
});

test("uorQ40Wasm matches exact BigInt popcnt across 7 signed bit-planes", () => {
  const k = createQ40WasmPopcntKernel();
  const dv = new DataView(k.memory.buffer);
  const wp = 0xf0a5_5a0f_1234_5678n;
  const wn = 0x0f5a_a5f0_8765_4321n;
  const pop64 = (v: bigint) => {
    let c = 0;
    let t = v;
    while (t !== 0n) {
      t &= t - 1n;
      c++;
    }
    return c;
  };
  let expected = 0;
  for (let b = 0; b < 7; b++) {
    const xpb = (0x0123_4567_89ab_cdefn << BigInt(b)) & ((1n << 64n) - 1n);
    const xnb = (0xfedc_ba98_7654_3210n >> BigInt(b)) & ((1n << 64n) - 1n);
    dv.setBigUint64(b * 16, xpb, true);
    dv.setBigUint64(b * 16 + 8, 0n, true);
    dv.setBigUint64(2048 + b * 16, xnb, true);
    dv.setBigUint64(2048 + b * 16 + 8, 0n, true);
    const c = pop64(xpb & wp) - pop64(xpb & wn) - pop64(xnb & wp) + pop64(xnb & wn);
    expected += c << b;
  }
  dv.setBigUint64(4096, wp, true);
  dv.setBigUint64(4096 + 8, 0n, true);
  dv.setBigUint64(4160, wn, true);
  dv.setBigUint64(4160 + 8, 0n, true);
  assert.equal(k.popcntDot128(0, 2048, 4096, 4160), expected);
});

test("uorQ40Wasm matches exact Q16 LUTs, isqrt128, and cubic-rational sum==Q16_ONE", () => {
  assert.ok(Math.abs(lutSigmoidQ16(0) - 32768) <= 2);
  assert.equal(lutDecayExpQ16(0), Q16_ONE);
  assert.equal(lutDecayExpQ16(-12 * Q16_ONE), 0);
  assert.equal(isqrtBigInt(1n << 64n), 1n << 32n);
  const sc = new Int32Array([-2 * Q16_ONE, 0, Q16_ONE, 3 * Q16_ONE]);
  const w = new Int32Array(4);
  qsaCubicRationalQ16(sc, 32768, w);
  assert.equal(w[0], 0);
  const sum = w[0] + w[1] + w[2] + w[3];
  assert.ok(Math.abs(sum - Q16_ONE) <= 4);
});

test("uorQ40Wasm RatPoly16 is shift-invariant, non-negative, and sums near Q16_ONE", () => {
  const sc1 = new Int32Array([-30 * Q16_ONE, -4 * Q16_ONE, -Q16_ONE, 0]);
  const sc2 = new Int32Array([-25 * Q16_ONE, Q16_ONE, 4 * Q16_ONE, 5 * Q16_ONE]);
  const w1 = new Int32Array(4);
  const w2 = new Int32Array(4);
  qsaRatPoly16Q16(sc1, w1);
  qsaRatPoly16Q16(sc2, w2);
  assert.deepEqual(w1, w2);
  assert.equal(w1[0], 0);
  const sum = w1[0] + w1[1] + w1[2] + w1[3];
  assert.ok(Math.abs(sum - Q16_ONE) <= 4);
});

test("uorQ40Wasm Pillar 3 2I quantizer and S^3 9-class score are exact and sign-symmetric", () => {
  const [iPos, gPos] = quantizeNearest2iQ16(Q16_ONE, 0, 0, 0);
  const [iNeg, gNeg] = quantizeNearest2iQ16(-Q16_ONE, 0, 0, 0);
  assert.equal(gPos, BigInt(Q16_ONE));
  assert.equal(gNeg, BigInt(Q16_ONE));
  assert.notEqual(iPos, iNeg);

  const qIdx = new Uint8Array([iPos, iNeg]);
  const kIdx = new Uint8Array([iPos, iPos]);
  const qGain = new BigUint64Array([gPos, gNeg]);
  const kGain = new BigUint64Array([gPos, gPos]);
  const cls = new Int32Array([4096, 2048, -1024, 512, 0, -512, 1024, -2048, -4096]);
  const invSqrtHd = isqrtBigInt((1n << 64n) / 64n);
  const score = s3ClassScoreQ16(qIdx, qGain, kIdx, 0, kGain, cls, 0, invSqrtHd);
  assert.equal(score, 0); // class(iPos,iPos)=0 (+4096) and class(iNeg,iPos)=8 (-4096) cancel exactly
  const clsAsym = new Int32Array([8192, 0, 0, 0, 0, 0, 0, 0, 0]);
  const scoreAsym = s3ClassScoreQ16(qIdx, qGain, kIdx, 0, kGain, clsAsym, 0, invSqrtHd);
  assert.ok(scoreAsym > 0);
});

test("uorQ40Wasm supports E8_240_G512, BW16_4096_G512, and PLE_VQ1B exact integer math", () => {
  const qI8 = new Int8Array(512).fill(64);
  const e8Tab = makeE8256I8();
  const e8Row = new Uint8Array(66);
  e8Row[64] = 0x00; e8Row[65] = 0x3c; // f16 1.0
  const e8Out = dotE8240G512Row(qI8, 127n * BigInt(Q16_ONE), e8Row, e8Tab);
  assert.equal(e8Out, -16384 * Q16_ONE); // code 0 is (-2, -2, 0..0) -> 64 * (-4 * 64) = -16384
  assert.ok(e8Tab.length === 256 * 8);

  const bwTab = makeBw16Tables();
  const bwRow = new Uint8Array(50);
  bwRow[48] = 0x00; bwRow[49] = 0x3c; // f16 1.0
  const bwOut = dotBw164096G512Row(qI8, 127n * BigInt(Q16_ONE), bwRow, bwTab);
  assert.ok(bwOut > 0); // code 0 is RM8 hyperplane with all +1 -> 32 * 8 * 64 = 16384

  const cb = new Int8Array(16 * 128);
  for (let j = 0; j < 128; j++) cb[j] = (j % 2 === 0) ? 10 : -10;
  const outPle = new Int32Array(128);
  decodePleVq1bRowQ16(new Uint8Array([0x00]), cb, 0x3c00, outPle); // f16 1.0
  assert.equal(outPle[0], 10 * Q16_ONE);
  assert.equal(outPle[1], -10 * Q16_ONE);
});

test("uorQ40Wasm KIND_PLE_HYBRID_SIGN1 matches exact popcnt-rank sign1, vq1b, and zero cold fallback", () => {
  assert.equal(KIND_PLE_HYBRID_SIGN1, 19);
  const nRows = 1200;
  const nWords32 = Math.ceil(nRows / 32);
  const nBlocks = Math.ceil(nWords32 / 16);
  const bitmap = new Uint32Array(nWords32);
  const hotIds = [0, 63, 64, 513, 1199];
  for (const r of hotIds) bitmap[r >>> 5] |= 1 << (r & 31);
  const rankPrefix = new Uint32Array(nBlocks);
  let acc = 0;
  const pop = (x: number) => x.toString(2).split("1").length - 1;
  for (let b = 0; b < nBlocks; b++) {
    rankPrefix[b] = acc;
    for (let j = 0; j < 16; j++) {
      const w = b * 16 + j;
      if (w < nWords32) acc += pop(bitmap[w] >>> 0);
    }
  }
  const hotRows = new Uint8Array(hotIds.length * 18);
  for (let i = 0; i < hotIds.length; i++) {
    hotRows[i * 18] = 0x10 + i * 7;
    hotRows[i * 18 + 1] = 0xaa;
    hotRows[i * 18 + 16] = 0x00;
    hotRows[i * 18 + 17] = 0x3c;
  }
  const cb = new Int8Array(2048);
  for (let j = 0; j < 128; j++) cb[j] = (j % 5) - 2;
  const cold = new Uint8Array(nRows);
  const got = new Int32Array(128);
  const exp = new Int32Array(128);
  for (let i = 0; i < hotIds.length; i++) {
    decodePleHybridSign1RowQ16(hotIds[i], bitmap, rankPrefix, hotRows, cold, cb, 0x3c00, got);
    decodePleRow18BQ16(hotRows.subarray(i * 18, i * 18 + 18), exp);
    assert.deepEqual(got, exp);
  }
  decodePleHybridSign1RowQ16(512, bitmap, rankPrefix, hotRows, cold, cb, 0x3c00, got);
  decodePleVq1bRowQ16(new Uint8Array([0x00]), cb, 0x3c00, exp);
  assert.deepEqual(got, exp);
  decodePleHybridSign1RowQ16(512, bitmap, rankPrefix, hotRows, null, null, 0, got);
  assert.ok(got.every((v) => v === 0));
});
