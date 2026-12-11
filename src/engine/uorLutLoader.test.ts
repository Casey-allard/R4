import assert from 'node:assert/strict';
import test from 'node:test';
import {
  E8_CELLS,
  SH_L4_COUNT,
  SH_MODES,
  UORL_HEADER_BYTES_V2,
  UORL_V2_VERSION,
  parseUorlV2Header,
  parseUorlV2Model,
  verifyLoadedUorlV2Model,
} from './uorLutLoader';

function buildMinimalSyntheticUorlV2Bytes(parityChecksum = 0n): Uint8Array {
  const numBlocks = 1;
  const dModel = 64;
  const expertInter = 64;
  const numExperts = 4;
  const topK = 2;
  const numHeads = 4;
  const vocabSize = 256;
  const wpr = 1; // 64 / 64

  const embedBytes = vocabSize * dModel * 2;
  const blockScalarBytes =
    (4 * dModel +
      numHeads * SH_MODES * SH_L4_COUNT * 2 +
      dModel +
      numExperts) *
    2;
  const bitplaneBytes = (rows: number) => rows * wpr * 8 * 2 + rows * 2;
  const expertPairBytes = bitplaneBytes(expertInter) + bitplaneBytes(dModel);
  const totalBytes =
    UORL_HEADER_BYTES_V2 +
    embedBytes +
    numBlocks * (blockScalarBytes + numExperts * expertPairBytes) +
    bitplaneBytes(E8_CELLS) +
    bitplaneBytes(vocabSize);

  const buf = new Uint8Array(totalBytes);
  const dv = new DataView(buf.buffer);
  buf.set([0x55, 0x4f, 0x52, 0x4c], 0); // "UORL"
  dv.setUint32(4, UORL_V2_VERSION, true);
  dv.setUint32(8, numBlocks, true);
  dv.setUint32(12, dModel, true);
  dv.setUint32(16, expertInter, true);
  dv.setUint32(20, numExperts, true);
  dv.setUint32(24, topK, true);
  dv.setUint32(28, numHeads, true);
  dv.setUint32(32, vocabSize, true);
  dv.setUint32(36, 2, true);
  dv.setUint32(40, 200, true);
  dv.setUint32(44, 1842, true);
  dv.setUint32(48, Number(parityChecksum & 0xffffffffn), true);
  dv.setUint32(52, Number((parityChecksum >> 32n) & 0xffffffffn), true);

  // Fill deterministic non-zero weights after header
  let off = UORL_HEADER_BYTES_V2;
  for (let i = 0; i < vocabSize * dModel; i++) {
    dv.setInt16(off, ((i * 19) % 255) - 127, true);
    off += 2;
  }
  // wRotor, wShK, wShQ, wShOut, routerBias
  for (let i = 0; i < 4 * dModel; i++) { dv.setInt16(off, (i % 31) - 15, true); off += 2; }
  for (let i = 0; i < numHeads * SH_MODES * SH_L4_COUNT * 2; i++) { dv.setInt16(off, (i % 63) - 31, true); off += 2; }
  for (let i = 0; i < dModel; i++) { dv.setInt16(off, 512, true); off += 2; }
  for (let i = 0; i < numExperts; i++) { dv.setInt16(off, 0, true); off += 2; }

  const fillBitplane = (rows: number, seed: number) => {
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
      dv.setInt16(off, 2048, true);
      off += 2;
    }
  };

  for (let e = 0; e < numExperts; e++) {
    fillBitplane(expertInter, e * 17 + 1);
    fillBitplane(dModel, e * 31 + 2);
  }
  fillBitplane(E8_CELLS, 777);
  fillBitplane(vocabSize, 999);

  assert.equal(off, totalBytes);
  return buf;
}

test('parseUorlV2Header & parseUorlV2Model validate binary layout and bit-exact parity checksum', () => {
  const bytes0 = buildMinimalSyntheticUorlV2Bytes(0n);
  const hdr = parseUorlV2Header(bytes0);
  assert.equal(hdr.numBlocks, 1);
  assert.equal(hdr.dModel, 64);
  assert.equal(hdr.trainSteps, 200);
  assert.equal(hdr.valBpb, 1.842);

  const model0 = parseUorlV2Model(bytes0);
  const rep0 = verifyLoadedUorlV2Model(model0, 'synthetic-test.uor-lut');
  assert.equal(rep0.parityMatchesGpuHeader, true);
  assert.ok(rep0.sampleTokenIds.length === 12);

  // Stamp computed checksum into header and confirm exact match
  const stampedChecksum = BigInt(rep0.computedParityHex);
  const bytes1 = buildMinimalSyntheticUorlV2Bytes(stampedChecksum);
  const model1 = parseUorlV2Model(bytes1);
  const rep1 = verifyLoadedUorlV2Model(model1, 'stamped-test.uor-lut');
  assert.equal(rep1.parityMatchesGpuHeader, true);
  assert.equal(rep1.computedParityHex, rep1.header.parityChecksumHex);

  // Tamper checksum by 1 and confirm mismatch is detected
  const bytesBad = buildMinimalSyntheticUorlV2Bytes(stampedChecksum ^ 1n);
  const modelBad = parseUorlV2Model(bytesBad);
  const repBad = verifyLoadedUorlV2Model(modelBad, 'tampered-test.uor-lut');
  assert.equal(repBad.parityMatchesGpuHeader, false);
});

test('parseUorlV2Header rejects invalid magic or version', () => {
  const bad = new Uint8Array(64);
  assert.throws(() => parseUorlV2Header(bad), /Invalid UORL magic/);
  bad.set([0x55, 0x4f, 0x52, 0x4c], 0);
  new DataView(bad.buffer).setUint32(4, 1, true);
  assert.throws(() => parseUorlV2Header(bad), /Unsupported UORL version/);
});
