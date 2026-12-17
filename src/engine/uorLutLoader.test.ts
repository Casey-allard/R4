import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ASSOC_MODES_V6,
  ASSOC_MODES_V11B,
  CONV_TAPS_V4,
  E8_CELLS,
  HEAD_DECAY_Q10_V11D,
  HMEM_Q18_MAX,
  SH_L4_COUNT,
  SH_MODES,
  SH_MODES_V4,
  UORL_HEADER_BYTES_V2,
  UORL_V2_VERSION,
  UORL_V3_VERSION,
  UORL_V4_VERSION,
  UORL_V5_VERSION,
  UORL_V6_VERSION,
  UORL_V7_VERSION,
  UORL_V8_VERSION,
  UORL_V10_VERSION,
  UorlV2RuntimeState,
  betaGateQ8L1,
  betaGateQ8L3,
  decayQ18,
  decayQ18Q10,
  decodeIdsHfBpe,
  encodeTextGreedyHfBpe,
  forwardStepExactUorlV2,
  forwardStepWithRepPenaltyUorlV2,
  gateZEff,
  generateWithUorlV2Model,
  parseHfTokenizerJson,
  parseUorlV2Header,
  parseUorlV2Model,
  serializeUorlV10Model,
  verifyLoadedUorlV2Model,
} from './uorLutLoader.ts';
import {
  type UorlV10ExpertSection,
  type UorlV10Manifest,
  assembleUorlV10Bytes,
  computeV10ExpertPlaneOffsets,
  formatCanonicalV10ManifestJson,
  quantizeE8Group64V10,
  sha256HexSyncV10,
  withMemModeFlag,
} from './uorlV10E8.ts';

function buildMinimalSyntheticUorlBytes(
  version: number,
  parityChecksum = 0n,
  numBlocks = 1,
  residualIdentity = false
): Uint8Array {
  const isV4 = version >= UORL_V4_VERSION;
  const isV6 = version >= UORL_V6_VERSION;
  const isV8 = version >= UORL_V8_VERSION;
  const dModel = 64;
  const expertInter = 64;
  const sharedInter = version >= UORL_V3_VERSION ? 64 : 0;
  const numExperts = 4;
  const topK = 2;
  const numHeads = 4;
  const vocabSize = 256;
  const roDim = isV4 ? 64 : 0;
  const shModes = isV6 ? ASSOC_MODES_V6 : isV4 ? SH_MODES_V4 : SH_MODES;
  const wpr = 1; // 64 / 64

  const embedBytes = vocabSize * dModel * 2;
  const convBytes = isV4 ? CONV_TAPS_V4 * dModel * 2 : 0;
  const blockScalarBytes =
    convBytes +
    (4 * dModel +
      numHeads * shModes * SH_L4_COUNT * 2 +
      dModel +
      numExperts) *
      2;
  const bitplaneBytes = (rows: number) => rows * wpr * 8 * 2 + rows * 2;
  const qkPairBytes = isV6 ? bitplaneBytes(numHeads * shModes) * 2 : 0;
  const v8ExtraBytes = isV8 ? bitplaneBytes(dModel) + bitplaneBytes(numExperts) : 0;
  const sharedPairBytes =
    sharedInter > 0 ? bitplaneBytes(sharedInter) + bitplaneBytes(dModel) : 0;
  const expertPairBytes = bitplaneBytes(expertInter) + bitplaneBytes(dModel);
  const readoutBytes = isV4
    ? bitplaneBytes(roDim) + bitplaneBytes(vocabSize) + vocabSize * 2
    : bitplaneBytes(E8_CELLS) +
      bitplaneBytes(vocabSize) +
      (version >= UORL_V3_VERSION ? (E8_CELLS + vocabSize) * 2 : 0);

  const totalBytes =
    UORL_HEADER_BYTES_V2 +
    embedBytes +
    numBlocks *
      (blockScalarBytes +
        qkPairBytes +
        v8ExtraBytes +
        sharedPairBytes +
        numExperts * expertPairBytes) +
    readoutBytes;

  const buf = new Uint8Array(totalBytes);
  const dv = new DataView(buf.buffer);
  buf.set([0x55, 0x4f, 0x52, 0x4c], 0); // "UORL"
  dv.setUint32(4, version, true);
  dv.setUint32(8, numBlocks, true);
  dv.setUint32(12, dModel, true);
  dv.setUint32(16, expertInter, true);
  dv.setUint32(20, numExperts, true);
  dv.setUint32(24, topK, true);
  dv.setUint32(28, numHeads, true);
  dv.setUint32(32, vocabSize, true);
  dv.setUint32(36, isV4 ? roDim : 2, true);
  dv.setUint32(40, 200, true);
  dv.setUint32(44, 1842, true);
  dv.setUint32(48, Number(parityChecksum & 0xffffffffn), true);
  dv.setUint32(52, Number((parityChecksum >> 32n) & 0xffffffffn), true);
  dv.setUint32(56, sharedInter, true);
  dv.setUint32(60, isV4 ? shModes : 0, true);

  let off = UORL_HEADER_BYTES_V2;
  for (let i = 0; i < vocabSize * dModel; i++) {
    dv.setInt16(off, ((i * 19) % 255) - 127, true);
    off += 2;
  }

  const fillBitplane = (rows: number, seed: number, scale = 256) => {
    for (let r = 0; r < rows; r++) {
      dv.setUint32(off, (0x5555aaaa ^ (r * 2654435761 + seed)) >>> 0, true);
      dv.setUint32(off + 4, (0x3333cccc ^ (r * 40503 + seed)) >>> 0, true);
      off += 8;
    }
    for (let r = 0; r < rows; r++) {
      dv.setUint32(off, (0xaaaa5555 ^ (r * 97 + seed)) >>> 0, true);
      dv.setUint32(off + 4, (0xcccc3333 ^ (r * 131 + seed)) >>> 0, true);
      off += 8;
    }
    for (let r = 0; r < rows; r++) {
      dv.setInt16(off, scale, true);
      off += 2;
    }
  };

  for (let b = 0; b < numBlocks; b++) {
    if (isV4) {
      for (let t = 0; t < CONV_TAPS_V4; t++) {
        for (let i = 0; i < dModel; i++) {
          dv.setInt16(off, residualIdentity ? 0 : 512 >> t, true);
          off += 2;
        }
      }
    }
    for (let i = 0; i < 4 * dModel; i++) {
      dv.setInt16(off, (i % 31) - 15, true);
      off += 2;
    }
    for (let i = 0; i < numHeads * shModes * SH_L4_COUNT * 2; i++) {
      dv.setInt16(off, residualIdentity ? ((i * 37) % 1025) - 512 : (i % 63) - 31, true);
      off += 2;
    }
    for (let i = 0; i < dModel; i++) {
      dv.setInt16(off, residualIdentity ? 16 : 384, true);
      off += 2;
    }
    for (let i = 0; i < numExperts; i++) {
      dv.setInt16(off, 0, true);
      off += 2;
    }
    if (isV6) {
      fillBitplane(numHeads * shModes, 301 + b, 256);
      fillBitplane(numHeads * shModes, 302 + b, 256);
    }
    if (isV8) {
      fillBitplane(dModel, 303 + b, 256);
      fillBitplane(numExperts, 304 + b, 128);
    }
    const downScale = residualIdentity ? 32 : isV4 ? 256 : 2048;
    if (sharedInter > 0) {
      fillBitplane(sharedInter, 411 + b, isV4 ? 256 : 2048);
      fillBitplane(dModel, 422 + b, downScale);
    }
    for (let e = 0; e < numExperts; e++) {
      fillBitplane(expertInter, e * 17 + 1 + b, isV4 ? 256 : 2048);
      fillBitplane(dModel, e * 31 + 2 + b, downScale);
    }
  }

  if (isV4) {
    fillBitplane(roDim, 777, 256);
    fillBitplane(vocabSize, 999, 128);
    for (let v = 0; v < vocabSize; v++) {
      dv.setInt16(off, ((v * 7) % 61) - 30, true);
      off += 2;
    }
  } else {
    fillBitplane(E8_CELLS, 777, 2048);
    fillBitplane(vocabSize, 999, 2048);
    if (version >= UORL_V3_VERSION) {
      for (let c = 0; c < E8_CELLS; c++) {
        dv.setInt16(off, ((c * 13) % 41) - 20, true);
        off += 2;
      }
      for (let v = 0; v < vocabSize; v++) {
        dv.setInt16(off, ((v * 7) % 61) - 30, true);
        off += 2;
      }
    }
  }

  assert.equal(off, totalBytes);
  return buf;
}

test('parseUorlV2Model validates UORL v2 backwards compatibility and bit-exact parity checksum', () => {
  const bytes0 = buildMinimalSyntheticUorlBytes(UORL_V2_VERSION, 0n);
  const hdr = parseUorlV2Header(bytes0);
  assert.equal(hdr.version, UORL_V2_VERSION);
  assert.equal(hdr.sharedInter, 0);
  assert.equal(hdr.numBlocks, 1);
  assert.equal(hdr.dModel, 64);
  assert.equal(hdr.trainSteps, 200);
  assert.equal(hdr.valBpb, 1.842);

  const model0 = parseUorlV2Model(bytes0);
  const rep0 = verifyLoadedUorlV2Model(model0, 'synthetic-v2.uor-lut');
  assert.equal(rep0.parityMatchesGpuHeader, true);
  assert.ok(rep0.sampleTokenIds.length === 12);

  const stampedChecksum = BigInt(rep0.computedParityHex);
  const bytes1 = buildMinimalSyntheticUorlBytes(UORL_V2_VERSION, stampedChecksum);
  const rep1 = verifyLoadedUorlV2Model(parseUorlV2Model(bytes1), 'stamped-v2.uor-lut');
  assert.equal(rep1.parityMatchesGpuHeader, true);
  assert.equal(rep1.computedParityHex, rep1.header.parityChecksumHex);

  const bytesBad = buildMinimalSyntheticUorlBytes(UORL_V2_VERSION, stampedChecksum ^ 1n);
  const repBad = verifyLoadedUorlV2Model(parseUorlV2Model(bytesBad), 'tampered-v2.uor-lut');
  assert.equal(repBad.parityMatchesGpuHeader, false);
});

test('parseUorlV2Model validates UORL v3 shared expert + readout biases and bit-exact parity checksum', () => {
  const bytes0 = buildMinimalSyntheticUorlBytes(UORL_V3_VERSION, 0n);
  const hdr = parseUorlV2Header(bytes0);
  assert.equal(hdr.version, UORL_V3_VERSION);
  assert.equal(hdr.sharedInter, 64);

  const model0 = parseUorlV2Model(bytes0);
  assert.equal(model0.blocks[0].sharedUp.rows, 64);
  assert.equal(model0.blocks[0].sharedDown.rows, 64);
  assert.equal(model0.cellBiasQ8.length, E8_CELLS);
  assert.equal(model0.vocabBiasQ8.length, 256);

  const rep0 = verifyLoadedUorlV2Model(model0, 'synthetic-v3.uor-lut');
  assert.equal(rep0.parityMatchesGpuHeader, true);

  const stampedChecksum = BigInt(rep0.computedParityHex);
  const bytes1 = buildMinimalSyntheticUorlBytes(UORL_V3_VERSION, stampedChecksum);
  const rep1 = verifyLoadedUorlV2Model(parseUorlV2Model(bytes1), 'stamped-v3.uor-lut');
  assert.equal(rep1.parityMatchesGpuHeader, true);
  assert.equal(rep1.computedParityHex, rep1.header.parityChecksumHex);
});

test('parseUorlV2Model validates UORL v4 (3-plane INT4 + 4-tap conv + full-vocab readout + 0-block bigram)', () => {
  const bytes0 = buildMinimalSyntheticUorlBytes(UORL_V4_VERSION, 0n, 1);
  const hdr = parseUorlV2Header(bytes0);
  assert.equal(hdr.version, UORL_V4_VERSION);
  assert.equal(hdr.roDim, 64);
  assert.equal(hdr.shModes, SH_MODES_V4);
  assert.equal(hdr.sharedInter, 64);

  const model0 = parseUorlV2Model(bytes0);
  assert.equal(model0.blocks[0].wConv.length, CONV_TAPS_V4 * 64);
  assert.equal(model0.roProj.rows, 64);
  assert.equal(model0.vocabRows.rows, 256);

  const rep0 = verifyLoadedUorlV2Model(model0, 'synthetic-v4.uor-lut');
  assert.equal(rep0.parityMatchesGpuHeader, true);

  const stampedChecksum = BigInt(rep0.computedParityHex);
  const bytes1 = buildMinimalSyntheticUorlBytes(UORL_V4_VERSION, stampedChecksum, 1);
  const rep1 = verifyLoadedUorlV2Model(parseUorlV2Model(bytes1), 'stamped-v4.uor-lut');
  assert.equal(rep1.parityMatchesGpuHeader, true);
  assert.equal(rep1.computedParityHex, rep1.header.parityChecksumHex);

  const bytesBad = buildMinimalSyntheticUorlBytes(UORL_V4_VERSION, stampedChecksum ^ 1n, 1);
  const repBad = verifyLoadedUorlV2Model(parseUorlV2Model(bytesBad), 'tampered-v4.uor-lut');
  assert.equal(repBad.parityMatchesGpuHeader, false);

  // Also test 0-block Bigram Diagnostic Control model
  const bigramBytes = buildMinimalSyntheticUorlBytes(UORL_V4_VERSION, 0n, 0);
  const bigramModel = parseUorlV2Model(bigramBytes);
  assert.equal(bigramModel.blocks.length, 0);
  const repBigram = verifyLoadedUorlV2Model(bigramModel, 'bigram-v4.uor-lut');
  assert.equal(repBigram.parityMatchesGpuHeader, true);
  assert.equal(repBigram.sampleTokenIds.length, 12);
});

test('parseUorlV2Header rejects invalid magic or version', () => {
  const bad = new Uint8Array(64);
  assert.throws(() => parseUorlV2Header(bad), /Invalid UORL magic/);
  bad.set([0x55, 0x4f, 0x52, 0x4c], 0);
  new DataView(bad.buffer).setUint32(4, 1, true);
  assert.throws(() => parseUorlV2Header(bad), /Unsupported UORL version/);
});

test('UORL v4 convex-EMA SH memory preserves 6-block residual identity over 256 tokens without carrier blowup', () => {
  const bytes = buildMinimalSyntheticUorlBytes(UORL_V4_VERSION, 0n, 6, true);
  const model = parseUorlV2Model(bytes);
  const state = new UorlV2RuntimeState(model.header);
  const d = model.header.dModel;
  let lastTok = 0;
  for (let t = 0; t < 256; t++) {
    lastTok = (t * 37 + 13) % model.header.vocabSize;
    forwardStepExactUorlV2(model, state, lastTok, (t & 1) === 1);
  }
  const embBase = lastTok * d;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < d; i++) {
    const a = model.embedQ8[embBase + i];
    const b = state.carrier[i];
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  const cos = dot / Math.max(1e-9, Math.sqrt(na) * Math.sqrt(nb));
  const rmsEmb = Math.sqrt(na / d);
  const rmsCar = Math.sqrt(nb / d);
  assert.ok(
    cos > 0.9 && rmsCar < rmsEmb * 2.0,
    `Expected bounded 6-block carrier after 256 tokens (got cos=${cos.toFixed(4)}, rmsCar=${rmsCar.toFixed(1)} vs rmsEmb=${rmsEmb.toFixed(1)})`
  );
});

test('UORL v4 Centered-RMSNorm eliminates large DC offset without starving INT4 levels', () => {
  const bytes = buildMinimalSyntheticUorlBytes(UORL_V4_VERSION, 0n, 0);
  const model = parseUorlV2Model(bytes);
  const d = model.header.dModel;
  // Inject a huge -11,147 DC bias into token 5 embedding (matching v11 blowup) plus ±160 AC signal
  for (let i = 0; i < d; i++) {
    model.embedQ8[5 * d + i] = -11147 + (i % 2 === 0 ? 160 : -160);
  }
  const state = new UorlV2RuntimeState(model.header);
  forwardStepExactUorlV2(model, state, 5, false);
  let sum = 0;
  let sumSq = 0;
  for (let i = 0; i < d; i++) {
    sum += state.normed[i];
    sumSq += state.normed[i] * state.normed[i];
  }
  const mean = sum / d;
  const rms = Math.sqrt(sumSq / d);
  assert.ok(Math.abs(mean) < 2.0, `Expected near-zero normed mean, got ${mean.toFixed(2)}`);
  assert.ok(rms >= 240 && rms <= 272, `Expected normed RMS near 256, got ${rms.toFixed(2)}`);
});

test('UORL v4 rep-penalty sampler breaks greedy token loops and HF BPE codec round-trips UTF-8 text', () => {
  const bytes = buildMinimalSyntheticUorlBytes(UORL_V4_VERSION, 0n, 1);
  const model = parseUorlV2Model(bytes);
  // Bias token 7 strongly so greedy would repeat it, while rep-penalty forces diversity
  model.vocabBiasQ8[7] = 120;
  const greedyRes = generateWithUorlV2Model(model, [1, 2], 12, 0);
  const repRes = generateWithUorlV2Model(model, [1, 2], 12, 64);
  assert.equal(repRes.tokenIds.length, 12);
  const uniqueRep = new Set(repRes.tokenIds).size;
  const uniqueGreedy = new Set(greedyRes.tokenIds).size;
  assert.ok(
    uniqueRep >= uniqueGreedy && uniqueRep >= 2,
    `Expected rep-penalty to diversify tokens (rep=${uniqueRep}, greedy=${uniqueGreedy})`
  );

  const tokJson = JSON.stringify({
    model: { vocab: { H: 1, e: 2, l: 3, o: 4, Ġ: 5, w: 6, r: 7, d: 8, Hello: 9 } },
  });
  const tok = parseHfTokenizerJson(tokJson);
  const ids = encodeTextGreedyHfBpe(tok, 'Hello world');
  assert.equal(decodeIdsHfBpe(tok, ids), 'Hello world');
});

test('UORL v5 hyperspherical residual validates parity and locks carrier RMS near 256 across 8 adversarial blocks', () => {
  const bytes0 = buildMinimalSyntheticUorlBytes(UORL_V5_VERSION, 0n, 8, false);
  const hdr = parseUorlV2Header(bytes0);
  assert.equal(hdr.version, UORL_V5_VERSION);
  assert.equal(hdr.numBlocks, 8);

  const model0 = parseUorlV2Model(bytes0);
  const rep0 = verifyLoadedUorlV2Model(model0, 'synthetic-v5.uor-lut');
  assert.equal(rep0.parityMatchesGpuHeader, true);
  const stampedChecksum = BigInt(rep0.computedParityHex);

  const bytes1 = buildMinimalSyntheticUorlBytes(UORL_V5_VERSION, stampedChecksum, 8, false);
  const rep1 = verifyLoadedUorlV2Model(parseUorlV2Model(bytes1), 'stamped-v5.uor-lut');
  assert.equal(rep1.parityMatchesGpuHeader, true);
  assert.equal(rep1.computedParityHex, rep1.header.parityChecksumHex);

  const bytesBad = buildMinimalSyntheticUorlBytes(UORL_V5_VERSION, stampedChecksum ^ 1n, 8, false);
  const repBad = verifyLoadedUorlV2Model(parseUorlV2Model(bytesBad), 'tampered-v5.uor-lut');
  assert.equal(repBad.parityMatchesGpuHeader, false);

  // Adversarially inflate every block's conv/sh_out/expert scales and confirm carrier_rms stays locked!
  for (const blk of model0.blocks) {
    blk.wConv.fill(512);
    blk.wShOut.fill(512);
    blk.sharedDown.rowScaleQ15.fill(512);
    for (const dn of blk.expertsDown) {
      dn.rowScaleQ15.fill(512);
    }
  }
  const state = new UorlV2RuntimeState(model0.header);
  const d = model0.header.dModel;
  let maxCarrierRms = 0;
  for (let t = 0; t < 64; t++) {
    forwardStepExactUorlV2(model0, state, (t * 29 + 7) % model0.header.vocabSize, (t & 1) === 1);
    let sumSq = 0;
    for (let i = 0; i < d; i++) {
      sumSq += state.carrier[i] * state.carrier[i];
    }
    const rms = Math.sqrt(sumSq / d);
    if (rms > maxCarrierRms) maxCarrierRms = rms;
  }
  assert.ok(
    maxCarrierRms >= 140 && maxCarrierRms <= 450,
    `Expected UORL v5 hyperspherical residual to lock carrier RMS near 256 (<= 450), got max=${maxCarrierRms.toFixed(1)}`
  );
});

test('UORL v5 recognizes 12-block Tier 3 uor-hopf-6m label and verifies stamped parity bit-exact', () => {
  const bytes0 = buildMinimalSyntheticUorlBytes(UORL_V5_VERSION, 0n, 12, false);
  const model0 = parseUorlV2Model(bytes0);
  const rep0 = verifyLoadedUorlV2Model(model0, 'uor-hopf-6m-gate2b.uor-lut');
  assert.equal(rep0.tierLabel, 'uor-hopf-6m');
  assert.equal(rep0.header.numBlocks, 12);
  assert.equal(rep0.parityMatchesGpuHeader, true);
  const stamped = BigInt(rep0.computedParityHex);
  const rep1 = verifyLoadedUorlV2Model(
    parseUorlV2Model(buildMinimalSyntheticUorlBytes(UORL_V5_VERSION, stamped, 12, false)),
    'uor-hopf-6m-stamped.uor-lut'
  );
  assert.equal(rep1.parityMatchesGpuHeader, true);
  assert.equal(rep1.computedParityHex, rep1.header.parityChecksumHex);
});

test('UORL v6 content-addressed Hopf associative memory validates parity and recalls key-value across 64 tokens', () => {
  const bytes0 = buildMinimalSyntheticUorlBytes(UORL_V6_VERSION, 0n, 1, false);
  const hdr = parseUorlV2Header(bytes0);
  assert.equal(hdr.version, UORL_V6_VERSION);
  assert.equal(hdr.shModes, ASSOC_MODES_V6);

  const model0 = parseUorlV2Model(bytes0);
  assert.equal(model0.blocks[0].wAttnQ.rows, hdr.numHeads * ASSOC_MODES_V6);
  assert.equal(model0.blocks[0].wAttnK.rows, hdr.numHeads * ASSOC_MODES_V6);

  const rep0 = verifyLoadedUorlV2Model(model0, 'synthetic-v6.uor-lut');
  assert.equal(rep0.parityMatchesGpuHeader, true);
  const stamped = BigInt(rep0.computedParityHex);
  const rep1 = verifyLoadedUorlV2Model(
    parseUorlV2Model(buildMinimalSyntheticUorlBytes(UORL_V6_VERSION, stamped, 1, false)),
    'stamped-v6.uor-lut'
  );
  assert.equal(rep1.parityMatchesGpuHeader, true);
  assert.equal(rep1.computedParityHex, rep1.header.parityChecksumHex);

  const repBad = verifyLoadedUorlV2Model(
    parseUorlV2Model(buildMinimalSyntheticUorlBytes(UORL_V6_VERSION, stamped ^ 1n, 1, false)),
    'tampered-v6.uor-lut'
  );
  assert.equal(repBad.parityMatchesGpuHeader, false);

  // Construct an orthogonal key-value recall test on head 3 (slowest decay 254/256)
  const blk = model0.blocks[0];
  blk.wConv.fill(0);
  blk.wShK.fill(0);
  blk.wShQ.fill(0);
  blk.wShOut.fill(1024);
  blk.wAttnQ.posU32.fill(0);
  blk.wAttnQ.negU32.fill(0);
  blk.wAttnK.posU32.fill(0);
  blk.wAttnK.negU32.fill(0);
  blk.sharedDown.rowScaleQ15.fill(0);
  for (const dn of blk.expertsDown) dn.rowScaleQ15.fill(0);

  const d = hdr.dModel;
  const dHead = d / hdr.numHeads; // 16
  // Token 10 = write key (channels 0..15 alternating ±256) + target value in head 3 (channels 48..63)
  // Token 20 = query key (channels 32..47 alternating ±256) with zero value in head 3
  // Token 30 = orthogonal distractor (channels 16..31 alternating ±256)
  // Every embedding is strictly zero-mean so Centered-RMSNorm preserves exact orthogonality!
  for (let i = 0; i < d; i++) {
    model0.embedQ8[10 * d + i] = 0;
    model0.embedQ8[20 * d + i] = 0;
    model0.embedQ8[30 * d + i] = 0;
  }
  const expectedVal = new Int32Array(dHead);
  for (let i = 0; i < 16; i++) {
    const alt = i % 2 === 0 ? 256 : -256;
    model0.embedQ8[10 * d + i] = alt;
    model0.embedQ8[30 * d + 16 + i] = alt;
    model0.embedQ8[20 * d + 32 + i] = alt;
    const v = i % 4 < 2 ? 256 : -256;
    model0.embedQ8[10 * d + 48 + i] = v;
    expectedVal[i] = v;
  }
  // Bind head 3, slot 0 (row = 3 * 8 + 0 = 24):
  // K matches channels 0..15 (low 16 bits of word0_lo); Q matches channels 32..47 (low 16 bits of word0_hi)
  const row = 3 * ASSOC_MODES_V6;
  const u32PerRow = blk.wAttnK.wordsPerRow * 2;
  blk.wAttnK.posU32[row * u32PerRow] = 0x00005555;
  blk.wAttnK.negU32[row * u32PerRow] = 0x0000aaaa;
  blk.wAttnK.rowScaleQ15[row] = 512;
  blk.wAttnQ.posU32[row * u32PerRow + 1] = 0x00005555;
  blk.wAttnQ.negU32[row * u32PerRow + 1] = 0x0000aaaa;
  blk.wAttnQ.rowScaleQ15[row] = 512;

  const state = new UorlV2RuntimeState(hdr);
  forwardStepExactUorlV2(model0, state, 10, false);
  for (let s = 0; s < 64; s++) {
    forwardStepExactUorlV2(model0, state, 30, false);
  }
  forwardStepExactUorlV2(model0, state, 20, false);

  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < dHead; i++) {
    const a = expectedVal[i];
    const b = state.carrier[48 + i];
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  const cos = dot / Math.max(1e-9, Math.sqrt(na) * Math.sqrt(nb));
  assert.ok(
    cos > 0.95,
    `Expected UORL v6 content-addressed associative recall cos > 0.95 across 64 distractors, got ${cos.toFixed(4)}`
  );
});

test('UORL v6 Gated Delta-Rule associative memory never saturates under 512-token adversarial DC', () => {
  const bytes0 = buildMinimalSyntheticUorlBytes(UORL_V6_VERSION, 0n, 1, false);
  const model0 = parseUorlV2Model(bytes0);
  const hdr = model0.header;
  const d = hdr.dModel; // 64
  const blk = model0.blocks[0];
  blk.wConv.fill(0);
  blk.wShK.fill(0);
  blk.wShQ.fill(0);
  blk.wShOut.fill(512);
  blk.sharedDown.rowScaleQ15.fill(0);
  for (const dn of blk.expertsDown) dn.rowScaleQ15.fill(0);

  // Zero-mean alternating ±256 embedding on token 5
  for (let i = 0; i < d; i++) {
    model0.embedQ8[5 * d + i] = i % 2 === 0 ? 256 : -256;
  }
  // Wire EVERY row of wAttnK and wAttnQ (all 4 heads x 8 slots = 32 rows) to match token 5 at scale 256
  // so k_sh[m] = +256 and q_sh[m] = +256 on EVERY token for 512 steps (including Head 3 decay=254/256)!
  const u32PerRow = blk.wAttnK.wordsPerRow * 2;
  for (let r = 0; r < blk.wAttnK.rows; r++) {
    blk.wAttnK.rowScaleQ15[r] = 256;
    blk.wAttnQ.rowScaleQ15[r] = 256;
    for (let w = 0; w < u32PerRow; w++) {
      blk.wAttnK.posU32[r * u32PerRow + w] = 0x55555555;
      blk.wAttnK.negU32[r * u32PerRow + w] = 0xaaaaaaaa;
      blk.wAttnQ.posU32[r * u32PerRow + w] = 0x55555555;
      blk.wAttnQ.negU32[r * u32PerRow + w] = 0xaaaaaaaa;
    }
  }

  const state = new UorlV2RuntimeState(hdr);
  let maxHmem = 0;
  let minRms = Number.POSITIVE_INFINITY;
  let maxRms = 0;
  for (let t = 0; t < 512; t++) {
    forwardStepExactUorlV2(model0, state, 5, false);
    const hm = state.harmonicMem[0];
    for (let i = 0; i < hm.length; i++) {
      const av = Math.abs(hm[i]);
      if (av > maxHmem) maxHmem = av;
    }
    let sumSq = 0;
    for (let i = 0; i < d; i++) {
      sumSq += state.carrier[i] * state.carrier[i];
    }
    const rms = Math.sqrt(sumSq / d);
    if (rms < minRms) minRms = rms;
    if (rms > maxRms) maxRms = rms;
  }

  assert.ok(
    maxHmem <= 8192,
    `Expected UORL v6 Gated Delta-Rule max|hmem| <= 8192 under 512-token adversarial DC, got ${maxHmem}`
  );
  assert.ok(
    minRms >= 200 && maxRms <= 450,
    `Expected UORL v6 carrier_rms in [200, 450] under 512-token adversarial DC, got [${minRms.toFixed(1)}, ${maxRms.toFixed(1)}]`
  );
});

test('UORL v7 uses 0x554f_524c_0007_0000 parity seed and shift-only bounded delta-rule', () => {
  const bytes0 = buildMinimalSyntheticUorlBytes(UORL_V7_VERSION, 0n, 1, false);
  const model0 = parseUorlV2Model(bytes0);
  assert.equal(model0.header.version, UORL_V7_VERSION);

  const rep0 = verifyLoadedUorlV2Model(model0, 'synthetic-v7.uor-lut');
  assert.equal(rep0.parityMatchesGpuHeader, true);
  const stamped = BigInt(rep0.computedParityHex);

  // Confirm v7 parity checksum differs from v6 (both seed and shift-only delta rule differ)
  const repV6 = verifyLoadedUorlV2Model(
    parseUorlV2Model(buildMinimalSyntheticUorlBytes(UORL_V6_VERSION, 0n, 1, false)),
    'synthetic-v6.uor-lut'
  );
  assert.notEqual(rep0.computedParityHex, repV6.computedParityHex);

  const rep1 = verifyLoadedUorlV2Model(
    parseUorlV2Model(buildMinimalSyntheticUorlBytes(UORL_V7_VERSION, stamped, 1, false)),
    'stamped-v7.uor-lut'
  );
  assert.equal(rep1.parityMatchesGpuHeader, true);

  // Extreme outlier channel in embed should never saturate ±16384 under v7 shift-only >> 6 write
  const d = model0.header.dModel;
  model0.embedQ8[9 * d] = 4096;
  for (let i = 1; i < d; i++) {
    model0.embedQ8[9 * d + i] = -64;
  }
  const state = new UorlV2RuntimeState(model0.header);
  let maxHmem = 0;
  for (let t = 0; t < 128; t++) {
    forwardStepExactUorlV2(model0, state, 9, (t & 1) === 1);
    for (let i = 0; i < state.harmonicMem[0].length; i++) {
      const av = Math.abs(state.harmonicMem[0][i]);
      if (av > maxHmem) maxHmem = av;
    }
  }
  assert.ok(
    maxHmem < 16384,
    `Expected UORL v7 bounded shift-only delta-rule max|hmem| < 16384, got ${maxHmem}`
  );
});

test('UORL v8 matches Rust parity seed, learned wAttnV + wGate routing, resLim=512, and phase_sign=1 recall', () => {
  const bytes0 = buildMinimalSyntheticUorlBytes(UORL_V8_VERSION, 0n, 1, false);
  const model0 = parseUorlV2Model(bytes0);
  const hdr = model0.header;
  assert.equal(hdr.version, UORL_V8_VERSION);
  assert.equal(model0.blocks[0].wAttnV?.rows, hdr.dModel);
  assert.equal(model0.blocks[0].wGate?.rows, hdr.numExperts);

  const rep0 = verifyLoadedUorlV2Model(model0, 'synthetic-v8.uor-lut');
  assert.equal(rep0.parityMatchesGpuHeader, true);
  const stamped = BigInt(rep0.computedParityHex);
  const rep1 = verifyLoadedUorlV2Model(
    parseUorlV2Model(buildMinimalSyntheticUorlBytes(UORL_V8_VERSION, stamped, 1, false)),
    'stamped-v8.uor-lut'
  );
  assert.equal(rep1.parityMatchesGpuHeader, true);
  assert.equal(rep1.computedParityHex, rep1.header.parityChecksumHex);

  const repBad = verifyLoadedUorlV2Model(
    parseUorlV2Model(buildMinimalSyntheticUorlBytes(UORL_V8_VERSION, stamped ^ 1n, 1, false)),
    'tampered-v8.uor-lut'
  );
  assert.equal(repBad.parityMatchesGpuHeader, false);

  // Verify UORL v8 phase_sign=1 (odd slot m=1 written in User phase is recalled WITHOUT sign flip in Assistant phase)
  // and learned wAttnV transforms the written value independently of raw normed[dim].
  const blk = model0.blocks[0];
  blk.wConv.fill(0);
  blk.wShK.fill(0);
  blk.wShQ.fill(0);
  blk.wShOut.fill(1024);
  blk.wAttnQ.posU32.fill(0);
  blk.wAttnQ.negU32.fill(0);
  blk.wAttnK.posU32.fill(0);
  blk.wAttnK.negU32.fill(0);
  blk.wAttnV!.posU32.fill(0);
  blk.wAttnV!.negU32.fill(0);
  blk.sharedDown.rowScaleQ15.fill(0);
  for (const dn of blk.expertsDown) dn.rowScaleQ15.fill(0);

  const d = hdr.dModel;
  const dHead = d / hdr.numHeads; // 16
  for (let i = 0; i < d; i++) {
    model0.embedQ8[10 * d + i] = 0;
    model0.embedQ8[20 * d + i] = 0;
  }
  for (let i = 0; i < 16; i++) {
    const alt = i % 2 === 0 ? 256 : -256;
    model0.embedQ8[10 * d + i] = alt; // write key in channels 0..15
    model0.embedQ8[20 * d + 32 + i] = alt; // query key in channels 32..47
  }
  // Bind odd slot m=1 on head 3 (row = 3 * 8 + 1 = 25) to specifically test phase_sign=1 across User->Assistant!
  const oddRow = 3 * ASSOC_MODES_V6 + 1;
  const u32PerRow = blk.wAttnK.wordsPerRow * 2;
  blk.wAttnK.posU32[oddRow * u32PerRow] = 0x00005555;
  blk.wAttnK.negU32[oddRow * u32PerRow] = 0x0000aaaa;
  blk.wAttnK.rowScaleQ15[oddRow] = 512;
  blk.wAttnQ.posU32[oddRow * u32PerRow + 1] = 0x00005555;
  blk.wAttnQ.negU32[oddRow * u32PerRow + 1] = 0x0000aaaa;
  blk.wAttnQ.rowScaleQ15[oddRow] = 512;

  // Wire wAttnV rows 48..63 to project token 10's key (channels 0..15) into alternating +v / -v in head 3
  // even though token 10's raw embedding in channels 48..63 is strictly ZERO!
  const expectedSign = new Int32Array(dHead);
  for (let c = 0; c < dHead; c++) {
    const r = 48 + c;
    const flip = c % 4 < 2;
    blk.wAttnV!.posU32[r * u32PerRow] = flip ? 0x00005555 : 0x0000aaaa;
    blk.wAttnV!.negU32[r * u32PerRow] = flip ? 0x0000aaaa : 0x00005555;
    blk.wAttnV!.rowScaleQ15[r] = 512;
    expectedSign[c] = flip ? 1 : -1;
  }

  const st = new UorlV2RuntimeState(hdr);
  // Write in User phase (speakerIsAssistant = false)
  forwardStepExactUorlV2(model0, st, 10, false);
  // Query in Assistant phase (speakerIsAssistant = true) — in v8, phase_sign=1 preserves exact positive correlation!
  forwardStepExactUorlV2(model0, st, 20, true);

  let dot = 0;
  let normSq = 0;
  for (let c = 0; c < dHead; c++) {
    const val = st.carrier[48 + c];
    dot += val * expectedSign[c];
    normSq += val * val;
  }
  const cos = dot / Math.max(1e-9, Math.sqrt(normSq * dHead));
  assert.ok(
    cos > 0.99 && normSq > 0,
    `Expected UORL v8 wAttnV + phase_sign=1 cross-phase recall cos > 0.99, got cos=${cos.toFixed(4)} normSq=${normSq}`
  );

  // Verify UORL v8 learned content router wGate selects experts deterministically regardless of S^3/Cl(0,6) position
  const modelGate = parseUorlV2Model(buildMinimalSyntheticUorlBytes(UORL_V8_VERSION, 0n, 1, false));
  const blkG = modelGate.blocks[0];
  blkG.wConv.fill(0);
  blkG.wShOut.fill(0);
  blkG.sharedDown.rowScaleQ15.fill(0);
  blkG.routerBias.fill(0);
  blkG.routerBias[2] = 5000;
  blkG.routerBias[3] = 4000;
  // Make expert 2 produce a strong positive residual while experts 0 & 1 are zeroed
  blkG.expertsDown[0].rowScaleQ15.fill(0);
  blkG.expertsDown[1].rowScaleQ15.fill(0);
  blkG.expertsDown[2].rowScaleQ15.fill(512);
  blkG.expertsDown[3].rowScaleQ15.fill(0);
  blkG.wGate!.posU32.fill(0);
  blkG.wGate!.negU32.fill(0);

  const stA = new UorlV2RuntimeState(modelGate.header);
  const stB = new UorlV2RuntimeState(modelGate.header);
  // Perturb stB's S^3 state and Cl(0,6) frame dramatically — geometric router would diverge, wGate MUST match bit-exact!
  stB.s3States[0].set([0, 1 << 30, 0, 0]);
  stB.cl06Frames[0] = 37;
  const predA = forwardStepExactUorlV2(modelGate, stA, 12, false);
  const predB = forwardStepExactUorlV2(modelGate, stB, 12, false);
  assert.equal(predA, predB);
  assert.deepEqual(Array.from(stA.carrier), Array.from(stB.carrier));
});

test('V11 integer Q18 decay, Q10 510-step retention, L1/L3 rational write gates, and body-length dispatch match Rust', () => {
  // 1. Decay symmetry & i64 non-overflow at +-HMEM_Q18_MAX
  assert.equal(decayQ18(0n, 254n), 0n);
  assert.equal(decayQ18Q10(0n, 1023n), 0n);
  for (const x of [1n, 63n, 512n, 513n, 15_360n, HMEM_Q18_MAX]) {
    assert.equal(decayQ18(-x, 254n), -decayQ18(x, 254n));
    assert.equal(decayQ18Q10(-x, 1023n), -decayQ18Q10(x, 1023n));
  }

  // 2. 510-step synthetic retention at x0 = +-60*256 in h7 (1023/1024 -> 0.6076)
  let xp = 60n * 256n;
  let xn = -xp;
  for (let s = 0; s < 510; s++) {
    xp = decayQ18Q10(xp, HEAD_DECAY_Q10_V11D[7]);
    xn = decayQ18Q10(xn, HEAD_DECAY_Q10_V11D[7]);
    assert.equal(xn, -xp);
  }
  const ratio510 = Number(xp) / (60 * 256);
  assert.ok(Math.abs(ratio510 - 0.6076) < 0.005, `Expected L=512 ratio ~0.6076, got ${ratio510}`);

  // 3. L1 & L3 Charter-legal rational write gates
  assert.equal(betaGateQ8L1(0), 128n);
  assert.equal(betaGateQ8L3(0), 128n);
  assert.equal(betaGateQ8L3(-118), 18n);
  assert.equal(betaGateQ8L3(-171), 10n);
  assert.equal(betaGateQ8L3(-278), 4n);
  for (const z of [1, 17, 64, 118, 171, 278, 1024, 65_535, 2_147_483_647]) {
    assert.equal(betaGateQ8L1(-z) + betaGateQ8L1(z), 256n);
    assert.equal(betaGateQ8L3(-z) + betaGateQ8L3(z), 256n);
  }

  // 4. V10 + V11 body-length shape dispatch: shModes=16 with wAttnQ.rows=0 (V11-B) vs wAttnQ.rows=nh (V11-E)
  const buildV11SyntheticBytes = (runName: string, wAttnQRows: number): Uint8Array => {
    const dModel = 64;
    const expertInter = 64;
    const sharedInter = 64;
    const numExperts = 4;
    const topK = 2;
    const numHeads = 4;
    const vocabSize = 256;
    const roDim = 64;
    const shModes = ASSOC_MODES_V11B;
    const qkRows = numHeads * shModes;
    const wpr = 1;
    const bpBytes = (rows: number) => rows * wpr * 16 + rows * 2;
    const hdr = new Uint8Array(UORL_HEADER_BYTES_V2);
    const hdv = new DataView(hdr.buffer);
    hdr.set([0x55, 0x4f, 0x52, 0x4c], 0);
    hdv.setUint32(4, UORL_V10_VERSION, true);
    hdv.setUint32(8, 1, true);
    hdv.setUint32(12, dModel, true);
    hdv.setUint32(16, expertInter, true);
    hdv.setUint32(20, numExperts, true);
    hdv.setUint32(24, topK, true);
    hdv.setUint32(28, numHeads, true);
    hdv.setUint32(32, vocabSize, true);
    hdv.setUint32(36, roDim, true);
    hdv.setUint32(40, 100, true);
    hdv.setUint32(44, 2800, true);
    hdv.setUint32(56, sharedInter, true);
    hdv.setUint32(60, shModes, true);

    const bodyLen =
      vocabSize * dModel * 2 +
      (CONV_TAPS_V4 * dModel + 4 * dModel + numHeads * shModes * SH_L4_COUNT * 2 + dModel + numExperts) * 2 +
      bpBytes(wAttnQRows) +
      bpBytes(qkRows) +
      bpBytes(dModel) +
      bpBytes(numExperts) +
      bpBytes(sharedInter) +
      bpBytes(dModel) +
      bpBytes(roDim) +
      bpBytes(vocabSize) +
      vocabSize * 2;
    const body = new Uint8Array(bodyLen);
    const bdv = new DataView(body.buffer);
    for (let i = 0; i < vocabSize * dModel; i++) {
      bdv.setInt16(i * 2, ((i * 13) % 241) - 120, true);
    }
    const expertsCount = numExperts * 2;
    const groupsPerMatrix = (expertInter * dModel) / 64;
    const totalGroups = expertsCount * groupsPerMatrix;
    const planeI = new Uint8Array(totalGroups * 16);
    const planeQ = new Uint8Array(totalGroups * 4);
    const planeG = new Uint16Array(totalGroups);
    const zeroEnc = quantizeE8Group64V10(new Float32Array(64), 0);
    for (let g = 0; g < totalGroups; g++) {
      for (let k = 0; k < 8; k++) {
        planeI[g * 16 + k] = zeroEnc.idx1[k];
        planeI[g * 16 + 8 + k] = zeroEnc.idx2[k];
      }
      for (let p = 0; p < 4; p++) {
        planeQ[g * 4 + p] = (zeroEnc.q1[2 * p] & 0x0f) | ((zeroEnc.q1[2 * p + 1] & 0x0f) << 4);
      }
      planeG[g] = zeroEnc.G;
    }
    const planeOffsets = computeV10ExpertPlaneOffsets(0, totalGroups);
    const experts: UorlV10ExpertSection = {
      numBlocks: 1,
      numExperts,
      dModel,
      expertInter,
      groupsPerMatrix,
      totalGroups,
      planeI,
      planeQ,
      planeG,
      padItoQ: planeOffsets.padItoQ,
      padQtoG: planeOffsets.padQtoG,
      expertBytes: planeOffsets.expertBytes,
    };
    const manifest: UorlV10Manifest = {
      format: 'uorl',
      version: 10,
      trained: false,
      steps: 100,
      val_nll: 2.8,
      val_bpb: 2.8,
      weight_code: 'e8-2level-sharehalf-g64',
      expert_bpw: 2.75,
      other_tensors: 'uorl-v8-hopf-lut',
      trainer: 'uor-r4-studio-test',
      trainer_commit: '0000000',
      run: runName,
      data: 'synthetic',
      tokenizer_sha256: sha256HexSyncV10(new Uint8Array(0)),
      created_utc: '2026-12-15T00:00:00Z',
    };
    return assembleUorlV10Bytes({
      headerV8Bytes: hdr,
      extFlags: 0,
      valNllX10000: 28000,
      manifestJson: formatCanonicalV10ManifestJson(manifest),
      tokenizerJson: null,
      bodyBytes: body,
      experts,
    });
  };

  const bBytes = buildV11SyntheticBytes('v11b-smoke', 0);
  const bModel = parseUorlV2Model(bBytes);
  assert.equal(bModel.memMode, 6);
  assert.equal(bModel.blocks[0].wAttnQ.rows, 0);
  assert.deepEqual(serializeUorlV10Model(bModel), bBytes);

  const eBytes = buildV11SyntheticBytes('v11e-smoke', 4);
  const eModel = parseUorlV2Model(eBytes);
  assert.equal(eModel.memMode, 9);
  assert.equal(eModel.blocks[0].wAttnQ.rows, 4);
  assert.deepEqual(serializeUorlV10Model(eModel), eBytes);

  // Zeroed wAttnQ in V11-E (mode 9) MUST equal V11-D (mode 8) bit-for-bit!
  const dModelFromSameBytes = parseUorlV2Model(eBytes, { memMode: 8 });
  const stE = new UorlV2RuntimeState(eModel.header);
  const stD = new UorlV2RuntimeState(dModelFromSameBytes.header);
  for (let t = 0; t < 16; t++) {
    const pE = forwardStepExactUorlV2(eModel, stE, (t * 7 + 3) % 256, (t & 1) === 1);
    const pD = forwardStepExactUorlV2(dModelFromSameBytes, stD, (t * 7 + 3) % 256, (t & 1) === 1);
    assert.equal(pE, pD);
    assert.deepEqual(Array.from(stE.carrier), Array.from(stD.carrier));
    assert.deepEqual(Array.from(stE.lastHeadBetaQ8), Array.from(stD.lastHeadBetaQ8));
  }

  // V11-F (mode 10): equal to V11-E at zero bias, different at a non-zero one.
  const run = (m: typeof eModel) => {
    const st = new UorlV2RuntimeState(m.header);
    const betas: number[][] = [];
    for (let t = 0; t < 16; t++) {
      forwardStepExactUorlV2(m, st, (t * 7 + 3) % 256, (t & 1) === 1);
      betas.push(Array.from(st.lastHeadBetaQ8));
    }
    return { carrier: Array.from(st.carrier), betas };
  };
  const f0 = parseUorlV2Model(buildV11SyntheticBytes('v11f-smoke', 4));
  assert.equal(f0.memMode, 10);
  f0.blocks.forEach((b) => b.wShQ.fill(0));
  const e0 = parseUorlV2Model(eBytes);
  assert.deepEqual(run(f0), run(e0));
  f0.blocks.forEach((b) => b.wShQ.fill(-200, 0, 4));
  assert.equal(gateZEff(-200, 130), -70);
  assert.equal(gateZEff(4090, 100), 4096);
  assert.equal(gateZEff(-4090, -100), -4096);
  const biased = run(f0).betas.flat();
  assert.ok(biased.every((b) => b === Number(betaGateQ8L3(-200))), `betas ${biased.slice(0, 4)}`);

  // The recorded mode beats the run name; conflicts, unknown modes and misfits are errors.
  const stamp = (bytes: Uint8Array, flags: number) => {
    const out = new Uint8Array(bytes);
    new DataView(out.buffer).setUint32(80, flags, true);
    return out;
  };
  const stamped = stamp(eBytes, withMemModeFlag(0, 10));
  const sModel = parseUorlV2Model(stamped);
  assert.equal(sModel.memMode, 10);
  assert.equal(sModel.v10Ext?.memMode, 10);
  assert.equal(eModel.v10Ext?.memMode, undefined);
  assert.deepEqual(serializeUorlV10Model(sModel), stamped);
  assert.equal(parseUorlV2Model(stamped, { memMode: 10 }).memMode, 10);
  assert.throws(() => parseUorlV2Model(stamped, { memMode: 9 }), /records mem_mode 10, but 9/);
  assert.throws(() => parseUorlV2Model(stamp(eBytes, withMemModeFlag(0, 11))), /unsupported mem_mode=11/);
  assert.throws(() => parseUorlV2Model(stamp(eBytes, 10 << 8)), /unsupported mem_mode=10/);
  assert.throws(() => parseUorlV2Model(stamp(eBytes, withMemModeFlag(0, 6))), /body_bytes mismatch/);
  assert.throws(() => parseUorlV2Model(stamp(eBytes, withMemModeFlag(0, 4))));
});

test('Full WASM SIMD128 V11 memMode 6..10 (including V11-F gate bias) matches JS BigInt scalar bit-for-bit', () => {
  const numBlocks = 2;
  const dModel = 64;
  const expertInter = 64;
  const sharedInter = 64;
  const numExperts = 4;
  const topK = 2;
  const numHeads = 4;
  const vocabSize = 128;
  const roDim = 64;
  const shModes = ASSOC_MODES_V11B; // 16
  const qkRows = numHeads * shModes;

  let seed = 0x517cc1b7;
  const nextRand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed;
  };
  const randInt = (lo: number, hi: number) => lo + (nextRand() % (hi - lo + 1));

  const fillDeterministicMatrix = (rows: number, cols: number): Uint8Array => {
    const wpr = Math.ceil(cols / 64);
    const out = new Uint8Array(rows * wpr * 16 + rows * 2);
    const dv = new DataView(out.buffer);
    const u32 = new Uint32Array(out.buffer, 0, rows * wpr * 4);
    for (let i = 0; i < u32.length; i += 2) {
      const p = nextRand() & ~0x11111111;
      const n = (nextRand() & ~p) >>> 0;
      u32[i] = p;
      u32[i + 1] = n;
    }
    const scaleOff = rows * wpr * 16;
    for (let r = 0; r < rows; r++) {
      dv.setInt16(scaleOff + r * 2, randInt(120, 480), true);
    }
    return out;
  };

  for (const mode of [6, 7, 8, 9, 10] as const) {
    const wAttnQRows = mode === 6 ? 0 : numHeads;
    const hdr = new Uint8Array(UORL_HEADER_BYTES_V2);
    const hdv = new DataView(hdr.buffer);
    hdr.set([0x55, 0x4f, 0x52, 0x4c], 0);
    hdv.setUint32(4, UORL_V10_VERSION, true);
    hdv.setUint32(8, numBlocks, true);
    hdv.setUint32(12, dModel, true);
    hdv.setUint32(16, expertInter, true);
    hdv.setUint32(20, numExperts, true);
    hdv.setUint32(24, topK, true);
    hdv.setUint32(28, numHeads, true);
    hdv.setUint32(32, vocabSize, true);
    hdv.setUint32(36, roDim, true);
    hdv.setUint32(40, 250, true);
    hdv.setUint32(44, 2450, true);
    hdv.setUint32(56, sharedInter, true);
    hdv.setUint32(60, shModes, true);

    const embedBytes = vocabSize * dModel * 2;
    const embedBuf = new Uint8Array(embedBytes);
    const edv = new DataView(embedBuf.buffer);
    for (let i = 0; i < vocabSize * dModel; i++) {
      edv.setInt16(i * 2, randInt(-280, 280), true);
    }

    const parts: Uint8Array[] = [embedBuf];
    for (let b = 0; b < numBlocks; b++) {
      const i16Count =
        CONV_TAPS_V4 * dModel +
        4 * dModel +
        qkRows * SH_L4_COUNT * 2 +
        dModel +
        numExperts;
      const arrBuf = new Uint8Array(i16Count * 2);
      const adv = new DataView(arrBuf.buffer);
      let idx = 0;
      for (; idx < CONV_TAPS_V4 * dModel; idx++) adv.setInt16(idx * 2, randInt(-320, 320), true);
      for (; idx < CONV_TAPS_V4 * dModel + 4 * dModel; idx++) adv.setInt16(idx * 2, randInt(-180, 180), true);
      // wShK + wShQ (populate bias slots 0..numHeads-1 with distinct positive/negative Q8 biases for mode 10)
      const wShKCount = qkRows * SH_L4_COUNT;
      for (let k = 0; k < wShKCount; k++, idx++) adv.setInt16(idx * 2, randInt(-90, 90), true);
      for (let q = 0; q < wShKCount; q++, idx++) {
        const val = q < numHeads ? (q % 2 === 0 ? -160 - q * 15 : 140 + q * 20) : randInt(-90, 90);
        adv.setInt16(idx * 2, val, true);
      }
      for (let s = 0; s < dModel; s++, idx++) adv.setInt16(idx * 2, randInt(-400, 400), true);
      for (let r = 0; r < numExperts; r++, idx++) adv.setInt16(idx * 2, randInt(-80, 80), true);
      parts.push(
        arrBuf,
        fillDeterministicMatrix(wAttnQRows, dModel),
        fillDeterministicMatrix(qkRows, dModel),
        fillDeterministicMatrix(dModel, dModel),
        fillDeterministicMatrix(numExperts, dModel),
        fillDeterministicMatrix(sharedInter, dModel),
        fillDeterministicMatrix(dModel, sharedInter)
      );
    }
    const vBias = new Uint8Array(vocabSize * 2);
    const vdv = new DataView(vBias.buffer);
    for (let i = 0; i < vocabSize; i++) vdv.setInt16(i * 2, randInt(-60, 60), true);
    parts.push(
      fillDeterministicMatrix(roDim, dModel),
      fillDeterministicMatrix(vocabSize, roDim),
      vBias
    );

    const totalBodyLen = parts.reduce((acc, p) => acc + p.byteLength, 0);
    const body = new Uint8Array(totalBodyLen);
    let off = 0;
    for (const p of parts) {
      body.set(p, off);
      off += p.byteLength;
    }

    const groupsPerMatrix = (expertInter * dModel) / 64;
    const totalGroups = numBlocks * numExperts * 2 * groupsPerMatrix;
    const planeI = new Uint8Array(totalGroups * 16);
    const planeQ = new Uint8Array(totalGroups * 4);
    const planeG = new Uint16Array(totalGroups);
    const fvec = new Float32Array(64);
    for (let g = 0; g < totalGroups; g++) {
      for (let j = 0; j < 64; j++) fvec[j] = ((randInt(-100, 100)) / 100) * 0.4;
      const enc = quantizeE8Group64V10(fvec, 0);
      for (let k = 0; k < 8; k++) {
        planeI[g * 16 + k] = enc.idx1[k];
        planeI[g * 16 + 8 + k] = enc.idx2[k];
      }
      for (let p = 0; p < 4; p++) {
        planeQ[g * 4 + p] = (enc.q1[2 * p] & 0x0f) | ((enc.q1[2 * p + 1] & 0x0f) << 4);
      }
      planeG[g] = Math.max(128, enc.G);
    }
    const planeOffsets = computeV10ExpertPlaneOffsets(0, totalGroups);
    const experts: UorlV10ExpertSection = {
      numBlocks,
      numExperts,
      dModel,
      expertInter,
      groupsPerMatrix,
      totalGroups,
      planeI,
      planeQ,
      planeG,
      padItoQ: planeOffsets.padItoQ,
      padQtoG: planeOffsets.padQtoG,
      expertBytes: planeOffsets.expertBytes,
    };
    const manifest: UorlV10Manifest = {
      format: 'uorl',
      version: 10,
      trained: true,
      steps: 250,
      val_nll: 2.45,
      val_bpb: 2.45,
      weight_code: 'e8-2level-sharehalf-g64',
      expert_bpw: 2.75,
      other_tensors: 'uorl-v8-hopf-lut',
      trainer: 'uor-r4-studio-test',
      trainer_commit: '0000000',
      run: `v11-mode${mode}-smoke`,
      data: 'synthetic',
      tokenizer_sha256: sha256HexSyncV10(new Uint8Array(0)),
      created_utc: '2026-12-17T00:00:00Z',
    };
    const fileBytes = assembleUorlV10Bytes({
      headerV8Bytes: hdr,
      extFlags: withMemModeFlag(1, mode),
      valNllX10000: 24500,
      manifestJson: formatCanonicalV10ManifestJson(manifest),
      tokenizerJson: null,
      bodyBytes: body,
      experts,
    });

    const wasmModel = parseUorlV2Model(fileBytes);
    assert.equal(wasmModel.memMode, mode);
    assert.ok(wasmModel.fullWasmEngine, `memMode ${mode} must activate WasmSimd128FullUorlEngine`);
    const scalarModel = parseUorlV2Model(fileBytes, { mountWasmSimd: false });
    assert.equal(scalarModel.fullWasmEngine, undefined);

    const stW = new UorlV2RuntimeState(wasmModel.header);
    const stS = new UorlV2RuntimeState(scalarModel.header);
    const recent: number[] = [];

    for (let t = 0; t < 24; t++) {
      const tok = (t * 29 + 7) % vocabSize;
      const useRep = t % 3 === 2;
      const pW = useRep
        ? forwardStepWithRepPenaltyUorlV2(wasmModel, stW, tok, (t & 1) === 1, recent, 64)
        : forwardStepExactUorlV2(wasmModel, stW, tok, (t & 1) === 1);
      const pS = useRep
        ? forwardStepWithRepPenaltyUorlV2(scalarModel, stS, tok, (t & 1) === 1, recent, 64, true)
        : forwardStepExactUorlV2(scalarModel, stS, tok, (t & 1) === 1, true);
      assert.equal(pW, pS, `mode ${mode} step ${t} prediction mismatch`);
      assert.deepEqual(Array.from(stW.carrier), Array.from(stS.carrier), `mode ${mode} step ${t} carrier`);
      assert.deepEqual(Array.from(stW.cl06Frames), Array.from(stS.cl06Frames), `mode ${mode} step ${t} cl06Frames`);
      assert.deepEqual(Array.from(stW.lastHeadBetaQ8), Array.from(stS.lastHeadBetaQ8), `mode ${mode} step ${t} betaQ8`);
      for (let h = 0; h < numHeads; h++) {
        assert.ok(Math.abs(stW.lastHeadMemRms[h] - stS.lastHeadMemRms[h]) < 1e-6, `mode ${mode} step ${t} memRms`);
      }
      wasmModel.fullWasmEngine!.flushState(stW);
      for (let b = 0; b < numBlocks; b++) {
        assert.deepEqual(Array.from(stW.harmonicMem[b]), Array.from(stS.harmonicMem[b]), `mode ${mode} step ${t} b${b} hmem`);
      }
      recent.push(pW);
      if (recent.length > 8) recent.shift();
    }
  }
});







