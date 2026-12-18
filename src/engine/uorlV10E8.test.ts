import assert from 'node:assert/strict';
import test from 'node:test';
import {
  E8_MAX_GROUP_SCALE,
  E8_ZERO_SENTINEL,
  UORL_V10_FLAG_MEM_MODE,
  UORL_V10_FLAG_STAGE3B,
  UORL_V10_FLAG_TOKENIZER_EMBEDDED,
  UORL_V10_MEM_MODE_SHIFT,
  UORL_V10_PARITY_SEED,
  UORL_V10_VERSION,
  type UorlStage3BConfig,
  type UorlV10ExpertSection,
  type UorlV10Manifest,
  WasmSimd128E8Engine,
  align4096,
  computeV10ExpertPlaneOffsets,
  e8MatvecDownAccumScalarI64,
  e8MatvecUpScalarI64,
  formatCanonicalV10ManifestJson,
  getE8DoubledRootTable241,
  quantizeE8Group64V10,
  sha256HexSyncV10,
  validateCanonicalE8Planes,
} from './uorlV10E8.ts';
import {
  type LearnedBlockV2,
  type TernaryBitPlaneMatrixU32,
  UORL_V8_VERSION,
  type UorlV2Header,
  type UorlV2Model,
  UorlV2RuntimeState,
  forwardStepExactUorlV2,
  forwardStepWithRepPenaltyUorlV2,
  parseUorlV2Model,
  serializeUorlV10Model,
  verifyLoadedUorlV2Model,
} from './uorLutLoader.ts';
import { runUorlContractSuite } from './uorlContractTest.ts';

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

function makeBitPlaneMatrix(rows: number, cols: number, rng: () => number): TernaryBitPlaneMatrixU32 {
  const wordsPerRow = Math.ceil(cols / 64);
  const u32PerRow = wordsPerRow * 2;
  const posU32 = new Uint32Array(rows * u32PerRow);
  const negU32 = new Uint32Array(rows * u32PerRow);
  const rowScaleQ15 = new Int16Array(rows);
  for (let r = 0; r < rows; r++) {
    rowScaleQ15[r] = 4096 + Math.floor(rng() * 12000);
    for (let c = 0; c < cols; c++) {
      const pick = rng();
      const wi = r * u32PerRow + (c >>> 5);
      const bit = 1 << (c & 31);
      if (pick < 0.33) posU32[wi] |= bit;
      else if (pick < 0.66) negU32[wi] |= bit;
    }
  }
  return { rows, cols, wordsPerRow, posU32, negU32, rowScaleQ15 };
}

function makeI16(len: number, amp: number, rng: () => number): Int16Array {
  const out = new Int16Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = Math.round((rng() * 2 - 1) * amp);
  }
  return out;
}

function packQuantizedGroup(
  planeI: Uint8Array,
  planeQ: Uint8Array,
  planeG: Uint16Array,
  groupIdx: number,
  enc: ReturnType<typeof quantizeE8Group64V10>
): void {
  const iBase = groupIdx * 16;
  const qBase = groupIdx * 4;
  for (let k = 0; k < 8; k++) {
    planeI[iBase + k] = enc.idx1[k];
    planeI[iBase + 8 + k] = enc.idx2[k];
  }
  for (let p = 0; p < 4; p++) {
    planeQ[qBase + p] = (enc.q1[2 * p] & 0x0f) | ((enc.q1[2 * p + 1] & 0x0f) << 4);
  }
  planeG[groupIdx] = enc.G;
}

function buildSyntheticV10ModelBytes(opts?: { embedTokenizer?: boolean; stage3b?: boolean }): {
  bytes: Uint8Array;
  tokenizerJson: string;
  model: UorlV2Model;
} {
  const embedTokenizer = opts?.embedTokenizer ?? true;
  const isS3b = opts?.stage3b ?? false;
  const rng = makeRng(0x554f520a);
  const numBlocks = isS3b ? 3 : 2;
  const dModel = 64;
  const expertInter = 64;
  const sharedInter = 64;
  const numExperts = 4;
  const topK = 2;
  const numHeads = 4;
  const vocabSize = 64;
  const roDim = 64;
  const shModes = isS3b ? 16 : 8;

  // Minimal valid GPT-2 byte-level BPE tokenizer JSON covering printable ASCII
  const vocabObj: Record<string, number> = { '<PAD>': 0, '<BOS>': 1, '<EOS>': 2 };
  const asciiChars = ' abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?';
  for (let i = 0; i < Math.min(asciiChars.length, vocabSize - 3); i++) {
    const ch = asciiChars[i];
    vocabObj[ch === ' ' ? 'Ġ' : ch] = i + 3;
  }
  const tokenizerJson = JSON.stringify({ model: { type: 'BPE', vocab: vocabObj, merges: [] } });
  const tokSha256 = sha256HexSyncV10(new TextEncoder().encode(tokenizerJson));

  const groupsPerMatrix = (expertInter * dModel) / 64;
  const totalGroups = numBlocks * numExperts * 2 * groupsPerMatrix;
  const planeI = new Uint8Array(totalGroups * 16);
  const planeQ = new Uint8Array(totalGroups * 4);
  const planeG = new Uint16Array(totalGroups);

  const wBuf = new Float32Array(64);
  for (let g = 0; g < totalGroups; g++) {
    if (g % 19 === 0) {
      // Include genuine zero-scale groups to exercise canonical zero handling end-to-end
      wBuf.fill(0);
    } else {
      for (let j = 0; j < 64; j++) {
        wBuf[j] = (rng() * 2 - 1) * 0.22;
      }
    }
    const enc = quantizeE8Group64V10(wBuf, 0);
    assert.equal(enc.overflow, false);
    packQuantizedGroup(planeI, planeQ, planeG, g, enc);
  }
  validateCanonicalE8Planes(planeI, planeQ, planeG, totalGroups);

  const planes = computeV10ExpertPlaneOffsets(0, totalGroups);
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
    padItoQ: planes.padItoQ,
    padQtoG: planes.padQtoG,
    expertBytes: planes.expertBytes,
  };

  const blocks: LearnedBlockV2[] = [];
  for (let b = 0; b < numBlocks; b++) {
    blocks.push({
      wConv: makeI16(4 * dModel, 180, rng),
      wRotor: makeI16(4 * dModel, 180, rng),
      wShK: makeI16(numHeads * shModes * 25, 160, rng),
      wShQ: makeI16(numHeads * shModes * 25, 160, rng),
      wShOut: makeI16(dModel, 160, rng),
      routerBias: makeI16(numExperts, 120, rng),
      wAttnQ: makeBitPlaneMatrix(isS3b ? numHeads : numHeads * shModes, dModel, rng),
      wAttnK: makeBitPlaneMatrix(numHeads * shModes, dModel, rng),
      wAttnV: makeBitPlaneMatrix(dModel, dModel, rng),
      wGate: makeBitPlaneMatrix(numExperts, dModel, rng),
      sharedUp: makeBitPlaneMatrix(sharedInter, dModel, rng),
      sharedDown: makeBitPlaneMatrix(dModel, sharedInter, rng),
      expertsUp: [],
      expertsDown: [],
    });
  }

  const manifest: UorlV10Manifest = {
    format: 'uorl',
    version: 10,
    trained: false,
    steps: 0,
    val_nll: 0,
    val_bpb: 0,
    weight_code: 'e8-2level-sharehalf-g64',
    expert_bpw: 2.75,
    other_tensors: 'uorl-v8-hopf-lut',
    trainer: 'uor-r4-studio-test',
    trainer_commit: '0000000',
    run: 'v10_synthetic_smoke',
    data: 'synthetic',
    tokenizer_sha256: tokSha256,
    created_utc: '2026-04-19T00:00:00Z',
  };
  const manifestJson = formatCanonicalV10ManifestJson(manifest);
  const flags =
    (embedTokenizer ? UORL_V10_FLAG_TOKENIZER_EMBEDDED : 0) |
    (isS3b ? UORL_V10_FLAG_STAGE3B | UORL_V10_FLAG_MEM_MODE | (10 << UORL_V10_MEM_MODE_SHIFT) : 0);

  const baseHeader: UorlV2Header = {
    version: UORL_V10_VERSION,
    numBlocks,
    dModel,
    expertInter,
    sharedInter,
    numExperts,
    topK,
    numHeads,
    vocabSize,
    csrTopCells: 0,
    roDim,
    shModes,
    trainSteps: 0,
    valBpb: 0,
    valBpbX1000: 0,
    parityChecksum: 0n,
    parityChecksumHex: '0x0000000000000000',
  };

  const stage3b: UorlStage3BConfig | undefined = isS3b
    ? {
        nLow: 1,
        nUp: 1,
        nPost: 1,
        stride: 4,
        wUpInjQ10: makeI16(dModel, 320, rng),
      }
    : undefined;

  const draftModel: UorlV2Model = {
    header: baseHeader,
    ...(isS3b ? { memMode: 10, stage3b } : {}),
    fileBytes: 0,
    embedQ8: makeI16(vocabSize * dModel, 240, rng),
    blocks,
    cellCentroids: {
      rows: 0,
      cols: dModel,
      wordsPerRow: 1,
      posU32: new Uint32Array(0),
      negU32: new Uint32Array(0),
      rowScaleQ15: new Int16Array(0),
    },
    roProj: makeBitPlaneMatrix(roDim, dModel, rng),
    vocabRows: makeBitPlaneMatrix(vocabSize, roDim, rng),
    cellBiasQ8: new Int16Array(0),
    vocabBiasQ8: makeI16(vocabSize, 120, rng),
    v10Ext: {
      extBytes: 64,
      weightCode: 1,
      groupSize: 64,
      gscaleShift: 17,
      flags,
      trained: false,
      tokenizerEmbedded: embedTokenizer,
      stage3b: isS3b,
      ...(isS3b ? { memMode: 10 } : {}),
      valNllX10000: 0,
      manifestBytes: new TextEncoder().encode(manifestJson).byteLength,
      tokenizerBytes: embedTokenizer ? new TextEncoder().encode(tokenizerJson).byteLength : 0,
      bodyOffset: 4096,
      bodyBytes: 0,
      expertOffset: 0,
      expertBytes: experts.expertBytes,
    },
    v10Manifest: manifest,
    v10ManifestJson: manifestJson,
    v10EmbeddedTokenizerJson: embedTokenizer ? tokenizerJson : null,
    v10Experts: experts,
  };

  // Compute exact v10 parity checksum using seed 0x554F_524C_000A_0000 and stamp header
  const probe = verifyLoadedUorlV2Model(draftModel, 'synthetic-v10.uor-lut');
  const stampedParity = BigInt(probe.computedParityHex);
  const stampedModel: UorlV2Model = {
    ...draftModel,
    header: {
      ...baseHeader,
      parityChecksum: stampedParity,
      parityChecksumHex: probe.computedParityHex,
    },
  };

  const bytes = serializeUorlV10Model(stampedModel);
  const parsed = parseUorlV2Model(bytes);
  return { bytes, tokenizerJson, model: parsed };
}

test('§5.1 Canonical 241x8 doubled E8 root table satisfies all E8 root axioms', () => {
  const table = getE8DoubledRootTable241();
  assert.equal(table.length, 241 * 8);

  const seen = new Set<string>();
  for (let i = 0; i < 240; i++) {
    const base = i * 8;
    let normSq = 0;
    let negs = 0;
    let nonZero = 0;
    const coords: number[] = [];
    for (let j = 0; j < 8; j++) {
      const v = table[base + j];
      coords.push(v);
      normSq += v * v;
      if (v < 0) negs++;
      if (v !== 0) nonZero++;
    }
    // ||2*r||^2 = 4 * ||r||^2 = 8 for every root of E8
    assert.equal(normSq, 8, `root ${i} normSq mismatch`);
    if (i < 112) {
      assert.equal(nonZero, 2, `Type A root ${i} must have 2 non-zero coords`);
      for (const c of coords) assert.ok(c === 0 || c === 2 || c === -2);
    } else {
      assert.equal(nonZero, 8, `Type B root ${i} must have 8 non-zero coords`);
      assert.equal(negs % 2, 0, `Type B root ${i} must have even minus count`);
      for (const c of coords) assert.ok(c === 1 || c === -1);
    }
    const key = coords.join(',');
    assert.equal(seen.has(key), false, `duplicate E8 root at index ${i}`);
    seen.add(key);
  }

  // Row 240 is the exact zero sentinel
  for (let j = 0; j < 8; j++) {
    assert.equal(table[E8_ZERO_SENTINEL * 8 + j], 0);
  }
});

test('Gate V2 + V8: quantizeE8Group64V10 handles zero-scale, mixed-zero, overflow, and exact f32 decode', () => {
  const rootTable = getE8DoubledRootTable241();

  // Gate V8: sub-LSB zero-scale group (max_g = 1e-6 -> G = 0 -> 8 canonical zero blocks)
  const tiny = new Float32Array(64).fill(1e-6);
  const encZero = quantizeE8Group64V10(tiny, 0);
  assert.equal(encZero.G, 0);
  assert.equal(encZero.overflow, false);
  for (let k = 0; k < 8; k++) {
    assert.equal(encZero.idx1[k], E8_ZERO_SENTINEL);
    assert.equal(encZero.idx2[k], E8_ZERO_SENTINEL);
    assert.equal(encZero.q1[k], 0);
  }
  for (let j = 0; j < 64; j++) {
    assert.equal(encZero.deq[j], 0);
  }

  // Mixed-scale group: block 0 large, block 1 tiny so q1[1] rounds to 0 -> canonicalized to 240/240
  const mixed = new Float32Array(64);
  mixed[0] = 0.5;
  mixed[1] = -0.5;
  mixed[8] = 0.001;
  mixed[9] = 0.001;
  const encMixed = quantizeE8Group64V10(mixed, 0);
  assert.ok(encMixed.G > 0 && encMixed.G <= E8_MAX_GROUP_SCALE);
  assert.ok(encMixed.q1[0] > 0);
  assert.equal(encMixed.q1[1], 0);
  assert.equal(encMixed.idx1[1], E8_ZERO_SENTINEL);
  assert.equal(encMixed.idx2[1], E8_ZERO_SENTINEL);

  // Overflow detection: large weights (|w| = 5.0) push rawG > 32767
  const huge = new Float32Array(64).fill(5.0);
  const encHuge = quantizeE8Group64V10(huge, 0);
  assert.equal(encHuge.overflow, true);
  assert.ok(encHuge.rawG > E8_MAX_GROUP_SCALE);
  assert.equal(encHuge.G, E8_MAX_GROUP_SCALE);

  // Exact §8 R1 f32 dequant identity across 64 randomized groups
  const rng = makeRng(0x12345678);
  const planeI = new Uint8Array(64 * 16);
  const planeQ = new Uint8Array(64 * 4);
  const planeG = new Uint16Array(64);
  for (let g = 0; g < 64; g++) {
    const w = new Float32Array(64);
    for (let j = 0; j < 64; j++) w[j] = (rng() * 2 - 1) * 0.4;
    const enc = quantizeE8Group64V10(w, 0);
    assert.equal(enc.overflow, false);
    packQuantizedGroup(planeI, planeQ, planeG, g, enc);

    for (let k = 0; k < 8; k++) {
      const r1Off = enc.idx1[k] * 8;
      const r2Off = enc.idx2[k] * 8;
      for (let j = 0; j < 8; j++) {
        const v = 2 * rootTable[r1Off + j] + rootTable[r2Off + j];
        const wTilde = enc.q1[k] * v;
        const expectedDeq = Math.fround((enc.G * wTilde) / 524288);
        assert.equal(enc.deq[k * 8 + j], expectedDeq);
      }
    }
  }
  validateCanonicalE8Planes(planeI, planeQ, planeG, 64);
});

test('Gate V6: WasmSimd128E8Engine is bit-exact against scalar i64 (including >2^31 sums & negative shifts)', () => {
  const rng = makeRng(0xdeadbeef);
  const rows = 64;
  const cols = 512; // 8 groups per row (matches 6m tier dModel=512)
  const groupsPerRow = cols / 64;
  const totalGroups = rows * groupsPerRow;
  const planeI = new Uint8Array(totalGroups * 16);
  const planeQ = new Uint8Array(totalGroups * 4);
  const planeG = new Uint16Array(totalGroups);

  // Row 0: Adversarial positive >2^31 accumulator (all 8 groups G=32767, q1=15, aligned with +7)
  // Row 1: Adversarial negative <-2^31 accumulator (all 8 groups G=32767, q1=15, opposite to +7)
  // Row 2: All-zero group row (G = 0)
  // Rows 3..63: Randomized quantized groups + mixed negative/positive
  const rootTable = getE8DoubledRootTable241();
  // Type B all-positive root: m=0 has all 8 coords = +1
  const allPosRoot = 112;
  // Type B all-negative root: m=127 has 7 minus -> 8th is also -1 -> all 8 coords = -1
  const allNegRoot = 112 + 127;
  for (let j = 0; j < 8; j++) {
    assert.equal(rootTable[allPosRoot * 8 + j], 1);
    assert.equal(rootTable[allNegRoot * 8 + j], -1);
  }

  for (let g = 0; g < groupsPerRow; g++) {
    // Row 0: max positive -> each block v=+3, wTilde=45, x=+7 -> blkDot=8*7*45=2520, dg=20160, G*dg=660,582,720
    // Across 8 groups: acc = 5,284,661,760 (> 2^31 = 2,147,483,648!)
    const grp0 = 0 * groupsPerRow + g;
    planeG[grp0] = E8_MAX_GROUP_SCALE;
    for (let k = 0; k < 8; k++) {
      planeI[grp0 * 16 + k] = allPosRoot;
      planeI[grp0 * 16 + 8 + k] = allPosRoot;
    }
    planeQ.fill(0xff, grp0 * 4, grp0 * 4 + 4);

    // Row 1: max negative -> acc = -5,284,661,760 (< -2^31!)
    const grp1 = 1 * groupsPerRow + g;
    planeG[grp1] = E8_MAX_GROUP_SCALE;
    for (let k = 0; k < 8; k++) {
      planeI[grp1 * 16 + k] = allNegRoot;
      planeI[grp1 * 16 + 8 + k] = allNegRoot;
    }
    planeQ.fill(0xff, grp1 * 4, grp1 * 4 + 4);

    // Row 2: canonical zero row
    const grp2 = 2 * groupsPerRow + g;
    planeG[grp2] = 0;
    planeI.fill(E8_ZERO_SENTINEL, grp2 * 16, grp2 * 16 + 16);
    planeQ.fill(0, grp2 * 4, grp2 * 4 + 4);
  }

  const wTmp = new Float32Array(64);
  for (let r = 3; r < rows; r++) {
    for (let g = 0; g < groupsPerRow; g++) {
      const grp = r * groupsPerRow + g;
      if ((r + g) % 11 === 0) {
        wTmp.fill(0);
      } else {
        for (let j = 0; j < 64; j++) wTmp[j] = (rng() * 2 - 1) * 0.35;
      }
      const enc = quantizeE8Group64V10(wTmp, 0);
      packQuantizedGroup(planeI, planeQ, planeG, grp, enc);
    }
  }
  validateCanonicalE8Planes(planeI, planeQ, planeG, totalGroups);

  const experts: UorlV10ExpertSection = {
    numBlocks: 1,
    numExperts: 1,
    dModel: cols,
    expertInter: rows,
    groupsPerMatrix: totalGroups,
    totalGroups,
    planeI,
    planeQ,
    planeG,
    padItoQ: 0,
    padQtoG: 0,
    expertBytes: totalGroups * 22,
  };

  const wasm = new WasmSimd128E8Engine(planeI, planeQ, planeG, Math.max(rows, cols));

  // Test 1: all +7 activations (exercises > 2^31 positive & < -2^31 negative in rows 0 and 1!)
  const actAll7 = new Int16Array(cols).fill(7);
  const upScalar = new Int32Array(rows);
  const upWasm = new Int32Array(rows);
  e8MatvecUpScalarI64(experts, 0, rows, cols, actAll7, upScalar);
  wasm.matvecUp(0, rows, cols, actAll7, upWasm);

  assert.equal(upScalar[0], 4096, 'row 0 (>2^31 sum) must clamp to 4096');
  assert.equal(upScalar[1], 0, 'row 1 (<-2^31 sum) must ReLU to 0');
  assert.equal(upScalar[2], 0, 'row 2 (zero group) must be 0');
  assert.deepEqual(Array.from(upWasm), Array.from(upScalar), 'matvecUp WASM != scalar i64 on +7');

  // Test 2: down projection with >2^31 positive & <-2^31 negative sums and non-zero initial outExpert
  const downScalar = new Int32Array(rows);
  const downWasm = new Int32Array(rows);
  for (let r = 0; r < rows; r++) {
    const initVal = Math.round((rng() * 2 - 1) * 500);
    downScalar[r] = initVal;
    downWasm[r] = initVal;
  }
  const wQ15 = 19661; // ~0.6 in Q15
  e8MatvecDownAccumScalarI64(experts, 0, rows, cols, actAll7, wQ15, downScalar);
  wasm.matvecDownAccum(0, rows, cols, actAll7, wQ15, downWasm);
  assert.deepEqual(Array.from(downWasm), Array.from(downScalar), 'matvecDownAccum WASM != scalar i64 on +7');
  // Verify Row 0 and Row 1 did NOT wrap around 32 bits!
  assert.ok(downScalar[0] > 10000, `row 0 down must stay large positive (got ${downScalar[0]})`);
  assert.ok(downScalar[1] < -10000, `row 1 down must stay large negative (got ${downScalar[1]})`);

  // Test 3: random signed {-7..+7} activations across 5 independent draws (including small negative shifts)
  for (let trial = 0; trial < 5; trial++) {
    const actRand = new Int16Array(cols);
    for (let c = 0; c < cols; c++) {
      actRand[c] = Math.floor(rng() * 15) - 7;
    }
    e8MatvecUpScalarI64(experts, 0, rows, cols, actRand, upScalar);
    wasm.matvecUp(0, rows, cols, actRand, upWasm);
    assert.deepEqual(Array.from(upWasm), Array.from(upScalar), `matvecUp mismatch on trial ${trial}`);

    downScalar.fill(trial * 37 - 50);
    downWasm.fill(trial * 37 - 50);
    const w = 8192 + trial * 4096;
    e8MatvecDownAccumScalarI64(experts, 0, rows, cols, actRand, w, downScalar);
    wasm.matvecDownAccum(0, rows, cols, actRand, w, downWasm);
    assert.deepEqual(Array.from(downWasm), Array.from(downScalar), `matvecDownAccum mismatch on trial ${trial}`);
  }
});

test('Gate V5: 6m tier E8 expert plane offsets have zero inter-plane padding and exact 97,320,960 bytes', () => {
  const numBlocks = 12;
  const numExperts = 120;
  const dModel = 512;
  const expertInter = 192;
  const groupsPerMatrix = (expertInter * dModel) / 64;
  assert.equal(groupsPerMatrix, 1536);
  const totalGroups = numBlocks * numExperts * 2 * groupsPerMatrix;
  assert.equal(totalGroups, 4_423_680);

  const planes = computeV10ExpertPlaneOffsets(0x10000, totalGroups);
  assert.equal(planes.iBytes, 70_778_880);
  assert.equal(planes.qBytes, 17_694_720);
  assert.equal(planes.gBytes, 8_847_360);
  assert.equal(planes.padItoQ, 0);
  assert.equal(planes.padQtoG, 0);
  assert.equal(planes.expertBytes, 97_320_960);
  assert.equal(planes.expertBytes, 22 * totalGroups + planes.padItoQ + planes.padQtoG);
});

test('Gate V3 + V5 + V6 + WO-04: full v10 roundtrip, parity seed, WASM==scalar 48-tok rollout, and contract suite', async () => {
  const { bytes, tokenizerJson, model } = buildSyntheticV10ModelBytes({ embedTokenizer: true });

  // Full WASM SIMD128 engine AND E8 adapter must be instantiated on Node/V8 (no silent scalar fallback)
  assert.ok(model.v10Ext);
  assert.ok(model.v10Experts);
  assert.ok(model.fullWasmEngine, 'WasmSimd128FullUorlEngine must instantiate cleanly');
  assert.ok(model.v10Experts.wasmEngine, 'E8 WASM adapter must be mounted');
  assert.equal(model.header.version, UORL_V10_VERSION);

  // Gate V5 size formula
  assert.equal(
    model.v10Ext.expertBytes,
    22 * model.v10Experts.totalGroups + model.v10Experts.padItoQ + model.v10Experts.padQtoG
  );

  // Gate V3: byte-identical parse -> serialize roundtrip
  const reserialized = serializeUorlV10Model(model);
  assert.equal(reserialized.byteLength, bytes.byteLength);
  assert.deepEqual(reserialized, bytes, 'Gate V3 byte-identical roundtrip failed');

  // §7 Parity checksum matches stamped header (uses UORL_V10_PARITY_SEED)
  assert.equal(UORL_V10_PARITY_SEED, 0x554f_524c_000a_0000n);
  const verify = verifyLoadedUorlV2Model(model, 'v10_smoke.uor-lut');
  assert.equal(verify.parityMatchesGpuHeader, true);

  // Gate V6 end-to-end: 48-token forward pass WASM SIMD128 === scalar i64 token-for-token & carrier-for-carrier
  const stateWasm = new UorlV2RuntimeState(model.header);
  const stateScalar = new UorlV2RuntimeState(model.header);
  let tokW = 1;
  let tokS = 1;
  for (let step = 0; step < 48; step++) {
    const isAsst = step >= 16;
    tokW = forwardStepExactUorlV2(model, stateWasm, tokW, isAsst, false);
    tokS = forwardStepExactUorlV2(model, stateScalar, tokS, isAsst, true);
    assert.equal(tokW, tokS, `v10 WASM vs scalar token mismatch at step ${step}`);
  }
  assert.deepEqual(Array.from(stateWasm.carrier), Array.from(stateScalar.carrier));

  // WO-04 Contract Suite passes on v10 with embedded tokenizer
  const report = await runUorlContractSuite({
    modelBytes: bytes,
    greedyCases: [{ prompt: 'hello', maxNewTokens: 12 }],
  });
  assert.equal(report.passed, true, `Contract failures: ${report.failures.join('; ')}`);
  assert.equal(report.formatVersion, 10);
  assert.equal(report.v2ParityOk, true);
  assert.equal(report.trained, false);
  assert.equal(report.weightEncoding, 'e8-2level-sharehalf-g64');
  assert.equal(report.greedyCases[0].actualTokenIds.length, 12);

  // WO-04 Contract Suite rejects mismatched external tokenizer SHA-256 when tokenizer is external
  const { bytes: extBytes } = buildSyntheticV10ModelBytes({ embedTokenizer: false });
  const okExt = await runUorlContractSuite({
    modelBytes: extBytes,
    externalTokenizerJson: tokenizerJson,
    greedyCases: [{ prompt: 'hello', maxNewTokens: 4 }],
  });
  assert.equal(okExt.passed, true);

  const badExt = await runUorlContractSuite({
    modelBytes: extBytes,
    externalTokenizerJson: tokenizerJson + ' ',
    greedyCases: [{ prompt: 'hello', maxNewTokens: 4 }],
  });
  assert.equal(badExt.passed, false);
  assert.ok(badExt.failures.some((f) => f.includes('SHA-256 mismatch')));
});

test('Gate V7: parser rejects every planted canonical-form, header, padding, EOF, and manifest defect', () => {
  const { bytes, model } = buildSyntheticV10ModelBytes({ embedTokenizer: true });
  const ext = model.v10Ext!;
  const exp = model.v10Experts!;
  const planes = computeV10ExpertPlaneOffsets(ext.expertOffset, exp.totalGroups);

  // Locate a non-zero group (gNonZero) and a zero group (gZero)
  let gNonZero = -1;
  let gZero = -1;
  for (let g = 0; g < exp.totalGroups; g++) {
    if (exp.planeG[g] > 0 && gNonZero === -1) gNonZero = g;
    if (exp.planeG[g] === 0 && gZero === -1) gZero = g;
  }
  assert.ok(gNonZero >= 0 && gZero >= 0);

  const expectRejected = (label: string, mutate: (copy: Uint8Array) => Uint8Array | void, pattern: RegExp) => {
    const copy = new Uint8Array(bytes);
    const maybeNew = mutate(copy) ?? copy;
    assert.throws(() => parseUorlV2Model(maybeNew), pattern, `Defect "${label}" was not rejected!`);
  };

  // 1. Non-canonical zero block: idx1 = 240 with q1 != 0
  expectRejected(
    'idx1=240 with q1!=0',
    (c) => {
      c[planes.iOffset + gNonZero * 16 + 0] = E8_ZERO_SENTINEL;
      c[planes.qOffset + gNonZero * 4 + 0] = (c[planes.qOffset + gNonZero * 4 + 0] & 0xf0) | 0x05;
    },
    /non-canonical zero block/
  );

  // 2. Non-canonical zero block: q1 = 0 with idx1 != 240
  expectRejected(
    'q1=0 with idx1!=240',
    (c) => {
      c[planes.iOffset + gNonZero * 16 + 0] = 10;
      c[planes.iOffset + gNonZero * 16 + 8] = E8_ZERO_SENTINEL;
      c[planes.qOffset + gNonZero * 4 + 0] = c[planes.qOffset + gNonZero * 4 + 0] & 0xf0;
    },
    /non-canonical zero block/
  );

  // 3. Out-of-range index byte 241 in idx1
  expectRejected(
    'idx1=241',
    (c) => {
      c[planes.iOffset + gNonZero * 16 + 0] = 241;
    },
    /out-of-range root index/
  );

  // 4. Out-of-range index byte 241 in idx2
  expectRejected(
    'idx2=241',
    (c) => {
      c[planes.iOffset + gNonZero * 16 + 8] = 241;
    },
    /out-of-range root index/
  );

  // 5. Scale G = 40000 (> 32767)
  expectRejected(
    'G=40000',
    (c) => {
      const dv = new DataView(c.buffer);
      dv.setUint16(planes.gOffset + gNonZero * 2, 40000, true);
    },
    /exceeds 32767/
  );

  // 6. G = 0 with non-zero block
  expectRejected(
    'G=0 with non-zero block',
    (c) => {
      const dv = new DataView(c.buffer);
      dv.setUint16(planes.gOffset + gNonZero * 2, 0, true);
    },
    /G=0 with non-zero block/
  );

  // 7. G > 0 on an all-zero group
  expectRejected(
    'G>0 on all-zero group',
    (c) => {
      const dv = new DataView(c.buffer);
      dv.setUint16(planes.gOffset + gZero * 2, 123, true);
    },
    /all-zero group/
  );

  // 8. Non-zero padding byte in header-to-body pad
  expectRejected(
    'non-zero header-to-body pad',
    (c) => {
      const padStart = 128 + ext.manifestBytes + ext.tokenizerBytes;
      assert.ok(padStart < ext.bodyOffset);
      c[padStart] = 0x01;
    },
    /non-zero padding byte/
  );

  // 9. Non-zero padding byte in body-to-expert pad
  expectRejected(
    'non-zero body-to-expert pad',
    (c) => {
      const padStart = ext.bodyOffset + ext.bodyBytes;
      assert.ok(padStart < ext.expertOffset);
      c[padStart] = 0xff;
    },
    /non-zero padding byte/
  );

  // 10. Trailing extra byte at EOF
  expectRejected(
    'trailing EOF byte',
    (c) => {
      const grown = new Uint8Array(c.byteLength + 1);
      grown.set(c, 0);
      return grown;
    },
    /file length mismatch/
  );

  // 11. Wrong gscale_shift (16 instead of 17)
  expectRejected(
    'wrong gscale_shift',
    (c) => {
      new DataView(c.buffer).setUint32(76, 16, true);
    },
    /invalid gscale_shift/
  );

  // 12. Manifest val_nll mismatch with ext.val_nll_x10000
  expectRejected(
    'val_nll mismatch',
    (c) => {
      new DataView(c.buffer).setUint32(84, 25000, true);
    },
    /manifest\.val_nll/
  );

  // 13. Corrupted embedded tokenizer byte (SHA-256 mismatch)
  expectRejected(
    'corrupted embedded tokenizer',
    (c) => {
      c[128 + ext.manifestBytes + 2] ^= 0x01;
    },
    /embedded tokenizer SHA-256 mismatch/
  );

  // 14. Non-zero Plane I-to-Q pad (verified when totalGroups * 16 is not a multiple of 4096)
  assert.ok(planes.padItoQ > 0 || align4096(planes.iBytes) === planes.iBytes);
  if (planes.padItoQ > 0) {
    expectRejected(
      'non-zero Plane I-to-Q pad',
      (c) => {
        c[planes.iOffset + planes.iBytes] = 0x55;
      },
      /non-zero padding byte/
    );
  }
});

test('Full WASM SIMD128: v10 rep-penalty + multi-state swap and v8 odd wordsPerRow (192) match JS scalar bit-for-bit', () => {
  // 1. UORL v10: interleaved multi-state swap + fused repetition penalty parity
  const { model: v10Model } = buildSyntheticV10ModelBytes({ embedTokenizer: true });
  assert.ok(v10Model.fullWasmEngine, 'v10 fullWasmEngine must be active');

  const stW1 = new UorlV2RuntimeState(v10Model.header);
  const stS1 = new UorlV2RuntimeState(v10Model.header);
  const stW2 = new UorlV2RuntimeState(v10Model.header);
  const stS2 = new UorlV2RuntimeState(v10Model.header);
  const recent1: number[] = [];
  const recent2: number[] = [];
  let tW1 = 3;
  let tS1 = 3;
  let tW2 = 17;
  let tS2 = 17;

  for (let step = 0; step < 24; step++) {
    recent1.push(tW1);
    const win1 = recent1.slice(-12);
    tW1 = forwardStepWithRepPenaltyUorlV2(v10Model, stW1, tW1, true, win1, 48, false);
    tS1 = forwardStepWithRepPenaltyUorlV2(v10Model, stS1, tS1, true, win1, 48, true);
    assert.equal(tW1, tS1, `v10 state-1 rep-penalty mismatch at step ${step}`);

    // Interleave second independent state on the SAME model instance (tests snapshot/restore)
    recent2.push(tW2);
    const win2 = recent2.slice(-12);
    tW2 = forwardStepWithRepPenaltyUorlV2(v10Model, stW2, tW2, false, win2, 64, false);
    tS2 = forwardStepWithRepPenaltyUorlV2(v10Model, stS2, tS2, false, win2, 64, true);
    assert.equal(tW2, tS2, `v10 state-2 rep-penalty mismatch at step ${step}`);
  }
  assert.deepEqual(Array.from(stW1.carrier), Array.from(stS1.carrier));
  assert.deepEqual(Array.from(stW2.carrier), Array.from(stS2.carrier));

  // 2. UORL v8 with odd wordsPerRow = 3 (cols = 192 -> SIMD128 16B loop + 8B i64.popcnt tail)
  const rng = makeRng(0x88776655);
  const numBlocks = 2;
  const dModel = 192;
  const expertInter = 192;
  const sharedInter = 192;
  const numExperts = 4;
  const numHeads = 4;
  const shModes = 8;
  const vocabSize = 48;
  const roDim = 192;

  const bpBytes = (rows: number, cols: number) => rows * Math.ceil(cols / 64) * 16 + rows * 2;
  let bodyLen = vocabSize * dModel * 2;
  for (let b = 0; b < numBlocks; b++) {
    bodyLen +=
      4 * dModel * 2 +
      4 * dModel * 2 +
      numHeads * shModes * 25 * 2 * 2 +
      dModel * 2 +
      numExperts * 2 +
      bpBytes(numHeads * shModes, dModel) * 2 +
      bpBytes(dModel, dModel) +
      bpBytes(numExperts, dModel) +
      bpBytes(sharedInter, dModel) +
      bpBytes(dModel, sharedInter) +
      numExperts * (bpBytes(expertInter, dModel) + bpBytes(dModel, expertInter));
  }
  bodyLen += bpBytes(roDim, dModel) + bpBytes(vocabSize, roDim) + vocabSize * 2;

  const v8Bytes = new Uint8Array(64 + bodyLen);
  const dv = new DataView(v8Bytes.buffer);
  v8Bytes.set([0x55, 0x4f, 0x52, 0x4c], 0);
  dv.setUint32(4, UORL_V8_VERSION, true);
  dv.setUint32(8, numBlocks, true);
  dv.setUint32(12, dModel, true);
  dv.setUint32(16, expertInter, true);
  dv.setUint32(20, numExperts, true);
  dv.setUint32(24, 2, true);
  dv.setUint32(28, numHeads, true);
  dv.setUint32(32, vocabSize, true);
  dv.setUint32(36, roDim, true);
  dv.setUint32(56, sharedInter, true);
  dv.setUint32(60, shModes, true);

  let pos = 64;
  const writeI16 = (arr: Int16Array) => {
    for (let i = 0; i < arr.length; i++) dv.setInt16(pos + i * 2, arr[i], true);
    pos += arr.length * 2;
  };
  const writeBp = (m: TernaryBitPlaneMatrixU32) => {
    for (let i = 0; i < m.posU32.length; i++) dv.setUint32(pos + i * 4, m.posU32[i], true);
    pos += m.posU32.length * 4;
    for (let i = 0; i < m.negU32.length; i++) dv.setUint32(pos + i * 4, m.negU32[i], true);
    pos += m.negU32.length * 4;
    writeI16(m.rowScaleQ15);
  };

  writeI16(makeI16(vocabSize * dModel, 240, rng));
  for (let b = 0; b < numBlocks; b++) {
    writeI16(makeI16(4 * dModel, 180, rng));
    writeI16(makeI16(4 * dModel, 180, rng));
    writeI16(makeI16(numHeads * shModes * 25, 160, rng));
    writeI16(makeI16(numHeads * shModes * 25, 160, rng));
    writeI16(makeI16(dModel, 160, rng));
    writeI16(makeI16(numExperts, 120, rng));
    writeBp(makeBitPlaneMatrix(numHeads * shModes, dModel, rng));
    writeBp(makeBitPlaneMatrix(numHeads * shModes, dModel, rng));
    writeBp(makeBitPlaneMatrix(dModel, dModel, rng));
    writeBp(makeBitPlaneMatrix(numExperts, dModel, rng));
    writeBp(makeBitPlaneMatrix(sharedInter, dModel, rng));
    writeBp(makeBitPlaneMatrix(dModel, sharedInter, rng));
    for (let e = 0; e < numExperts; e++) {
      writeBp(makeBitPlaneMatrix(expertInter, dModel, rng));
      writeBp(makeBitPlaneMatrix(dModel, expertInter, rng));
    }
  }
  writeBp(makeBitPlaneMatrix(roDim, dModel, rng));
  writeBp(makeBitPlaneMatrix(vocabSize, roDim, rng));
  writeI16(makeI16(vocabSize, 120, rng));
  assert.equal(pos, v8Bytes.byteLength);

  const v8Model = parseUorlV2Model(v8Bytes);
  assert.ok(v8Model.fullWasmEngine, 'v8 fullWasmEngine must be active');

  // Mutate an embedding & block weight in-place to prove zero-copy shared WASM memory coherence
  v8Model.embedQ8[0] = 211;
  v8Model.blocks[0].wConv[3] = -145;

  const v8W = new UorlV2RuntimeState(v8Model.header);
  const v8S = new UorlV2RuntimeState(v8Model.header);
  let tokV8W = 0;
  let tokV8S = 0;
  const v8Recent: number[] = [];
  for (let step = 0; step < 24; step++) {
    v8Recent.push(tokV8W);
    if (step < 12) {
      tokV8W = forwardStepExactUorlV2(v8Model, v8W, tokV8W, false, false);
      tokV8S = forwardStepExactUorlV2(v8Model, v8S, tokV8S, false, true);
    } else {
      const win = v8Recent.slice(-10);
      tokV8W = forwardStepWithRepPenaltyUorlV2(v8Model, v8W, tokV8W, true, win, 52, false);
      tokV8S = forwardStepWithRepPenaltyUorlV2(v8Model, v8S, tokV8S, true, win, 52, true);
    }
    assert.equal(tokV8W, tokV8S, `v8 odd-wordsPerRow mismatch at step ${step}`);
  }
  assert.deepEqual(Array.from(v8W.carrier), Array.from(v8S.carrier));
});

test('Stage 3B v10 roundtrip, parity probe, and WASM==scalar 20-tok rollout', async () => {
  const { bytes, model } = buildSyntheticV10ModelBytes({ embedTokenizer: true, stage3b: true });
  assert.ok(model.stage3b);
  assert.equal(model.stage3b.nLow, 1);
  assert.equal(model.stage3b.nUp, 1);
  assert.equal(model.stage3b.nPost, 1);
  assert.equal(model.stage3b.stride, 4);
  assert.equal(model.memMode, 10);
  assert.ok(model.v10Ext?.stage3b);
  assert.ok(model.fullWasmEngine, 'Stage 3B WasmSimd128FullUorlEngine must instantiate');

  const reserialized = serializeUorlV10Model(model);
  assert.deepEqual(reserialized, bytes, 'Stage 3B v10 byte-identical roundtrip failed');

  const verify = verifyLoadedUorlV2Model(model, 's3b_synthetic.uor-lut');
  assert.equal(verify.parityMatchesGpuHeader, true);

  // Compare WASM SIMD128 vs scalar BigInt token-by-token over 20 steps (5 full stride=4 chunks)
  const stWasm = new UorlV2RuntimeState(model.header);
  const stScalar = new UorlV2RuntimeState(model.header);
  let tokW = 1;
  let tokS = 1;
  for (let step = 0; step < 20; step++) {
    tokW = forwardStepExactUorlV2(model, stWasm, tokW, (step & 1) === 1, false);
    tokS = forwardStepExactUorlV2(model, stScalar, tokS, (step & 1) === 1, true);
    assert.equal(tokW, tokS, `Stage 3B WASM vs scalar pred mismatch at step ${step}`);
    assert.deepEqual(
      Array.from(stWasm.carrier),
      Array.from(stScalar.carrier),
      `Stage 3B WASM vs scalar carrier mismatch at step ${step}`
    );
  }
});
