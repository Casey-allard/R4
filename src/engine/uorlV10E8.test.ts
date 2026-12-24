import assert from 'node:assert/strict';
import test from 'node:test';
import {
  E8_MAX_GROUP_SCALE,
  E8_ZERO_SENTINEL,
  HOPF2I_HAM_ZERO_SENTINEL,
  HOPF2I_ZPHI_TABLES_FNV1A32,
  HOPF2I_ZPHI_TABLES_FNV1A64,
  S3_PRIMARY_DEFAULT_COUPLING_K_Q15,
  S3_PRIMARY_NUM_2I_CLASSES,
  S3_PRIMARY_Q30_ONE,
  S3_PRIMARY_QUATS_Q15_FNV1A32,
  S3_PRIMARY_QUATS_Q15_FNV1A64,
  S3_PRIMARY_REL_CLASS_LUT_FNV1A32,
  S3_PRIMARY_REL_CLASS_LUT_FNV1A64,
  S3_PRIMARY_VERSION,
  S3_PRIMARY_WINDOW,
  CSR_NUM_CELLS,
  CSR_READOUT_VERSION,
  MTP_VERSION,
  UORL_V10_FLAG_CSR_READOUT,
  UORL_V10_FLAG_DIRECT_READOUT,
  UORL_V10_FLAG_MTP,
  UORL_V10_FLAG_MEM_MODE,
  UORL_V10_FLAG_S3_PRIMARY,
  UORL_V10_FLAG_STAGE3A,
  UORL_V10_FLAG_STAGE3B,
  UORL_V10_FLAG_TOKENIZER_EMBEDDED,
  UORL_V10_HAM_GROUP_SIZE,
  UORL_V10_MEM_MODE_SHIFT,
  UORL_V10_PARITY_SEED,
  UORL_V10_VERSION,
  UORL_V10_WEIGHT_CODE_E8,
  UORL_V10_WEIGHT_CODE_E8_NAME,
  UORL_V10_WEIGHT_CODE_HAM2_NAME,
  UORL_V10_WEIGHT_CODE_HOPF2I_HAM2,
  type UorlCsrReadoutConfig,
  type UorlMtpConfig,
  type UorlS3PrimaryBlockConfig,
  type UorlS3PrimaryConfig,
  type UorlStage3BConfig,
  type UorlV10ExpertSection,
  type UorlV10Manifest,
  WasmSimd128E8Engine,
  align4096,
  buildHopf2IZPhiTables,
  buildS3PrimaryTables,
  computeV10ExpertPlaneOffsets,
  createS3PrimaryBlockState,
  csrArgmaxVocabRowsInt4Ref,
  csrTrailerBytes,
  mtpDraftTokensRef,
  mtpTrailerBytes,
  e8MatvecDownAccumScalarI64,
  e8MatvecUpScalarI64,
  formatCanonicalV10ManifestJson,
  getE8DoubledRootTable241,
  getHopf2IZPhiTables,
  getS3PrimaryTables,
  ham2MatvecDownAccumScalarI64,
  ham2MatvecUpScalarI64,
  hopf2iZPhiTablesFnv1a32,
  hopf2iZPhiTablesFnv1a64,
  quantizeE8Group64V10,
  quatsQ15Fnv1a32,
  quatsQ15Fnv1a64,
  relClassLutFnv1a32,
  relClassLutFnv1a64,
  resetS3PrimaryBlockState,
  s3PrimaryStepExact,
  s3PrimaryTrailerBytes,
  sha256HexSyncV10,
  validateCanonicalE8Planes,
  validateCanonicalHam2Planes,
  B4_PERM_COUNT,
  B4_PERM_FLAT_U8,
  B4_TABLES_FNV1A32,
  B4_TABLES_FNV1A64,
  MOE_2I_SIZE,
  MOE_INV_SQRT2_Q15,
  MOE_QUATS_Q15_FNV1A32,
  TILE4_ELEMS,
  UORL_V10_FLAG_MOE_2I2I,
  UORL_V10_TILE4_GROUP_SIZE,
  UORL_V10_WEIGHT_CODE_TILE4_NAME,
  UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4,
  type UorlMoE2I2IBlockConfig,
  type UorlMoE2I2IConfig,
  type UorlTile4CodebooksConfig,
  b4TablesFnv1a32,
  b4TablesFnv1a64,
  moe2i2iRouteQ12Ref,
  moe2i2iTrailerBytes,
  packSlot4x4,
  parseMoE2I2ITrailer,
  rotUpQ15ScaledRef,
  tile4CodebooksTrailerBytes,
  tile4MatvecAccBigInt,
  tile4MatvecDownAccumBigInt,
  tile4MatvecDownAccumScalarI64,
  tile4MatvecUpScalarI64,
  verifyB4Tables,
} from './uorlV10E8.ts';
import { WasmS3PrimaryStandaloneRunner } from './uorlWasmSimd128Full.ts';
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

function buildSyntheticV10ModelBytes(opts?: {
  embedTokenizer?: boolean;
  stage3b?: boolean;
  s3Primary?: boolean;
  couplingKQ15?: number;
  lMax?: number;
  weightCode?: number;
}): {
  bytes: Uint8Array;
  tokenizerJson: string;
  model: UorlV2Model;
} {
  const embedTokenizer = opts?.embedTokenizer ?? true;
  const isS3b = opts?.stage3b ?? false;
  const isS3p = opts?.s3Primary ?? false;
  const weightCode = opts?.weightCode ?? UORL_V10_WEIGHT_CODE_E8;
  const isHam2 = weightCode === UORL_V10_WEIGHT_CODE_HOPF2I_HAM2;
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
  const shModes = isS3b || isS3p ? 16 : 8;

  // Minimal valid GPT-2 byte-level BPE tokenizer JSON covering printable ASCII
  const vocabObj: Record<string, number> = { '<PAD>': 0, '<BOS>': 1, '<EOS>': 2 };
  const asciiChars = ' abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?';
  for (let i = 0; i < Math.min(asciiChars.length, vocabSize - 3); i++) {
    const ch = asciiChars[i];
    vocabObj[ch === ' ' ? 'Ġ' : ch] = i + 3;
  }
  const tokenizerJson = JSON.stringify({ model: { type: 'BPE', vocab: vocabObj, merges: [] } });
  const tokSha256 = sha256HexSyncV10(new TextEncoder().encode(tokenizerJson));

  const groupWeights = isHam2 ? UORL_V10_HAM_GROUP_SIZE : 64;
  const groupsPerMatrix = (expertInter * dModel) / groupWeights;
  const totalGroups = numBlocks * numExperts * 2 * groupsPerMatrix;
  let planeI: Uint8Array;
  let planeQ: Uint8Array;
  let planeG: Uint16Array;

  if (isHam2) {
    planeI = new Uint8Array(totalGroups * 48).fill(HOPF2I_HAM_ZERO_SENTINEL);
    planeQ = new Uint8Array(totalGroups * 16);
    planeG = new Uint16Array(totalGroups);
    for (let g = 0; g < totalGroups; g++) {
      if (g % 13 === 0) {
        // Canonical all-zero group
        continue;
      }
      let anyNz = false;
      const iBase = g * 48;
      const qBase = g * 16;
      for (let b = 0; b < 16; b++) {
        // Mix active, single-plane-zero, and sentinel-idx2 blocks
        const q0 = b % 5 === 0 ? 0 : 1 + Math.floor(rng() * 15);
        const q1 = b % 3 === 0 ? 0 : 1 + Math.floor(rng() * 7);
        if (q0 > 0) {
          planeI[iBase + b] = Math.floor(rng() * 120);
          planeI[iBase + 16 + b] = b % 4 === 1 ? HOPF2I_HAM_ZERO_SENTINEL : Math.floor(rng() * 120);
          anyNz = true;
        }
        if (q1 > 0) {
          planeI[iBase + 32 + b] = Math.floor(rng() * 120);
          anyNz = true;
        }
        planeQ[qBase + b] = (q0 & 0x0f) | ((q1 & 0x07) << 4);
      }
      planeG[g] = anyNz ? 512 + Math.floor(rng() * 16000) : 0;
    }
    validateCanonicalHam2Planes(planeI, planeQ, planeG, totalGroups);
  } else {
    planeI = new Uint8Array(totalGroups * 16);
    planeQ = new Uint8Array(totalGroups * 4);
    planeG = new Uint16Array(totalGroups);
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
  }

  const planes = computeV10ExpertPlaneOffsets(0, totalGroups, weightCode);
  const experts: UorlV10ExpertSection = {
    weightCode,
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
      wAttnQ: makeBitPlaneMatrix(isS3p ? numHeads * shModes : isS3b ? numHeads : numHeads * shModes, dModel, rng),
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
    weight_code: isHam2 ? UORL_V10_WEIGHT_CODE_HAM2_NAME : UORL_V10_WEIGHT_CODE_E8_NAME,
    expert_bpw: isHam2 ? 2.0625 : 2.75,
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
    (isS3p ? UORL_V10_FLAG_S3_PRIMARY : 0) |
    (isS3b ? UORL_V10_FLAG_STAGE3B : 0) |
    (isS3b || isS3p ? UORL_V10_FLAG_MEM_MODE | (10 << UORL_V10_MEM_MODE_SHIFT) : 0);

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

  const s3Primary: UorlS3PrimaryConfig | undefined = isS3p
    ? {
        version: S3_PRIMARY_VERSION,
        window: S3_PRIMARY_WINDOW,
        lMax: opts?.lMax ?? 8,
        couplingKQ15: opts?.couplingKQ15 ?? S3_PRIMARY_DEFAULT_COUPLING_K_Q15,
        blocks: Array.from({ length: numBlocks }, () => ({
          wRotorQ15: makeI16(numHeads * 3 * 16, 655, rng),
          omegaHeadQ15: Int16Array.from({ length: numHeads }, (_, h) => 655 * (h + 1)),
          classTableQ10: makeI16(numHeads * S3_PRIMARY_NUM_2I_CLASSES, 800, rng),
          gateS3Q10: Int16Array.from({ length: numHeads }, (_, h) => 96 + h * 16),
        })),
      }
    : undefined;

  const draftModel: UorlV2Model = {
    header: baseHeader,
    ...(isS3b || isS3p ? { memMode: 10 } : {}),
    ...(stage3b ? { stage3b } : {}),
    ...(s3Primary ? { s3Primary } : {}),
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
      weightCode,
      groupSize: groupWeights,
      gscaleShift: 17,
      flags,
      trained: false,
      tokenizerEmbedded: embedTokenizer,
      s3Primary: isS3p,
      stage3b: isS3b,
      ...(isS3b || isS3p ? { memMode: 10 } : {}),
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

function splitmix64Big(z: bigint): bigint {
  const M64 = (1n << 64n) - 1n;
  z = (z + 0x9e37_79b9_7f4a_7c15n) & M64;
  z = ((z ^ (z >> 30n)) * 0xbf58_476d_1ce4_e5b9n) & M64;
  z = ((z ^ (z >> 27n)) * 0x94d0_49bb_1331_11ebn) & M64;
  return (z ^ (z >> 31n)) & M64;
}

test('S3Primary: 2I quats_q15 and rel_class_lut match locked Rust FNV-1a 64/32 checksums', () => {
  const tbl = buildS3PrimaryTables();
  assert.equal(tbl.quatsQ15.length, 120 * 4);
  assert.equal(tbl.relClassLut.length, 120 * 120);

  // 120 distinct unit-norm elements in Q15
  for (let i = 0; i < 120; i++) {
    const o = i * 4;
    const nsq =
      BigInt(tbl.quatsQ15[o]) ** 2n +
      BigInt(tbl.quatsQ15[o + 1]) ** 2n +
      BigInt(tbl.quatsQ15[o + 2]) ** 2n +
      BigInt(tbl.quatsQ15[o + 3]) ** 2n;
    const diff = nsq >= (1n << 30n) ? nsq - (1n << 30n) : (1n << 30n) - nsq;
    assert.ok(diff <= 16_384n, `element ${i} norm_sq deviated by ${diff}`);
    for (let j = i + 1; j < 120; j++) {
      const jo = j * 4;
      const same =
        tbl.quatsQ15[o] === tbl.quatsQ15[jo] &&
        tbl.quatsQ15[o + 1] === tbl.quatsQ15[jo + 1] &&
        tbl.quatsQ15[o + 2] === tbl.quatsQ15[jo + 2] &&
        tbl.quatsQ15[o + 3] === tbl.quatsQ15[jo + 3];
      assert.equal(same, false, `duplicate 2I element at ${i}, ${j}`);
    }
  }

  assert.equal(quatsQ15Fnv1a64(tbl.quatsQ15), S3_PRIMARY_QUATS_Q15_FNV1A64);
  assert.equal(quatsQ15Fnv1a32(tbl.quatsQ15), S3_PRIMARY_QUATS_Q15_FNV1A32);
  assert.equal(relClassLutFnv1a64(tbl.relClassLut), S3_PRIMARY_REL_CLASS_LUT_FNV1A64);
  assert.equal(relClassLutFnv1a32(tbl.relClassLut), S3_PRIMARY_REL_CLASS_LUT_FNV1A32);
  assert.equal(quatsQ15Fnv1a64(getS3PrimaryTables().quatsQ15), 0xf56d_ad2e_2e14_d04dn);
  assert.equal(relClassLutFnv1a64(getS3PrimaryTables().relClassLut), 0x6fa4_1acc_1cf2_c8a5n);
});

test('S3Primary: standalone WASM == TS BigInt exact parity over t=0..149 (Rust trace inputs) & couplingKQ15=0', () => {
  const tables = getS3PrimaryTables();
  const nh = 8;
  const dHead = 32;
  const dModel = nh * dHead;
  const qkDim = nh * 16;

  // Reproduce uor-r4-core test_s3_primary_step_exact_trace_150_tokens_and_reset_parity inputs
  let seed = 0x5330_7777n;
  const wRotorQ15 = new Int16Array(nh * 48);
  for (let i = 0; i < wRotorQ15.length; i++) {
    seed = splitmix64Big(seed);
    wRotorQ15[i] = Number(seed % 1311n) - 655;
  }
  const omegaHeadQ15 = Int16Array.from({ length: nh }, (_, h) => 655 * (h + 1));
  const classTableQ10 = new Int16Array(nh * S3_PRIMARY_NUM_2I_CLASSES);
  // Deterministic non-trivial 9-class harmonic table matching [-32767, 32767]
  for (let h = 0; h < nh; h++) {
    for (let c = 0; c < S3_PRIMARY_NUM_2I_CLASSES; c++) {
      classTableQ10[h * 9 + c] = Math.max(-32767, Math.min(32767, 256 + (4 - c) * 160 + h * 11));
    }
  }
  const gateS3Q10 = new Int16Array(nh).fill(102);

  for (const couplingKQ15 of [S3_PRIMARY_DEFAULT_COUPLING_K_Q15, 0]) {
    const cfg: UorlS3PrimaryConfig = {
      version: S3_PRIMARY_VERSION,
      window: S3_PRIMARY_WINDOW,
      lMax: 8,
      couplingKQ15,
      blocks: [{ wRotorQ15, omegaHeadQ15, classTableQ10, gateS3Q10 } satisfies UorlS3PrimaryBlockConfig],
    };

    const run = (mode: 'ts' | 'wasm') => {
      const tsState = createS3PrimaryBlockState(nh, dHead);
      const wasm = mode === 'wasm' ? new WasmS3PrimaryStandaloneRunner(cfg, 0, nh, dHead) : null;
      const runPass = (): Int32Array[] => {
        let s = 0x1357_2468_abcd_ef01n;
        const out: Int32Array[] = [];
        for (let t = 0; t < 150; t++) {
          const normed = new Int32Array(dModel);
          for (let i = 0; i < dModel; i++) {
            s = splitmix64Big(s);
            normed[i] = Number(s % 1025n) - 512;
          }
          const qProj = new Int32Array(qkDim);
          for (let i = 0; i < qkDim; i++) {
            s = splitmix64Big(s);
            qProj[i] = Number(s % 513n) - 256;
          }
          const vProj = new Int32Array(dModel);
          for (let i = 0; i < dModel; i++) {
            s = splitmix64Big(s);
            vProj[i] = Number(s % 2049n) - 1024;
          }
          const carriers = new Int32Array(dModel);
          for (let i = 0; i < dModel; i++) {
            carriers[i] = Math.max(-1024, Math.min(1024, i * 17 - 128));
          }
          const preCar = new Int32Array(carriers);
          if (wasm) {
            wasm.step(normed, qProj, vProj, carriers);
          } else {
            s3PrimaryStepExact(cfg, 0, tables, tsState, normed, qProj, vProj, carriers);
          }
          if (t === 0) {
            assert.deepEqual(carriers, preCar, 't=0 must be strictly causal');
          }
          out.push(carriers);
        }
        return out;
      };
      const pass1 = runPass();
      const qLocal1 = new Int32Array(wasm ? wasm.qLocalView : tsState.qLocal);
      const chunkPrefix1 = new Int32Array(wasm ? wasm.chunkPrefixView : tsState.chunkPrefix);
      const tokPos1 = wasm ? wasm.tokPosView[0] : tsState.tokPos;
      // Reset determinism
      if (wasm) {
        wasm.reset();
      } else {
        resetS3PrimaryBlockState(tsState);
      }
      const pass2 = runPass();
      assert.deepEqual(pass2, pass1, `${mode} reset() must replay bit-identically`);
      assert.equal(tokPos1, 150);
      // Verify unit-norm rotor stability across 63->64 and 127->128 boundaries
      for (let h = 0; h < nh; h++) {
        const qlNorm = Math.hypot(
          qLocal1[h * 4] / S3_PRIMARY_Q30_ONE,
          qLocal1[h * 4 + 1] / S3_PRIMARY_Q30_ONE,
          qLocal1[h * 4 + 2] / S3_PRIMARY_Q30_ONE,
          qLocal1[h * 4 + 3] / S3_PRIMARY_Q30_ONE
        );
        const cpNorm = Math.hypot(
          chunkPrefix1[h * 4] / S3_PRIMARY_Q30_ONE,
          chunkPrefix1[h * 4 + 1] / S3_PRIMARY_Q30_ONE,
          chunkPrefix1[h * 4 + 2] / S3_PRIMARY_Q30_ONE,
          chunkPrefix1[h * 4 + 3] / S3_PRIMARY_Q30_ONE
        );
        assert.ok(Math.abs(qlNorm - 1.0) < 1e-6, `q_local[${h}] drifted: ${qlNorm}`);
        assert.ok(Math.abs(cpNorm - 1.0) < 1e-6, `chunk_prefix[${h}] drifted: ${cpNorm}`);
      }
      return { pass1, qLocal1, chunkPrefix1 };
    };

    const tsRes = run('ts');
    const wasmRes = run('wasm');
    for (let t = 0; t < 150; t++) {
      assert.deepEqual(
        Array.from(wasmRes.pass1[t]),
        Array.from(tsRes.pass1[t]),
        `S3Primary WASM!=TS carrier mismatch at t=${t} (couplingKQ15=${couplingKQ15})`
      );
    }
    assert.deepEqual(Array.from(wasmRes.qLocal1), Array.from(tsRes.qLocal1));
    assert.deepEqual(Array.from(wasmRes.chunkPrefix1), Array.from(tsRes.chunkPrefix1));
    // Ensure attention deltas actually fired after t=0
    assert.ok(tsRes.pass1[65].some((v, i) => v !== Math.max(-1024, Math.min(1024, i * 17 - 128))));
  }
});

test('S3Primary v10: standalone + combined Stage3B roundtrip, WASM==scalar over 140 toks, and trailer validation', () => {
  // 1. Standalone S3Primary
  const { bytes: s3pBytes, model: s3pModel } = buildSyntheticV10ModelBytes({
    embedTokenizer: true,
    s3Primary: true,
  });
  assert.ok(s3pModel.v10Ext?.s3Primary);
  assert.equal(s3pModel.v10Ext?.stage3b, false);
  assert.ok(s3pModel.s3Primary);
  assert.equal(s3pModel.memMode, 10);
  assert.ok(s3pModel.fullWasmEngine, 'S3Primary WasmSimd128FullUorlEngine must instantiate');
  assert.deepEqual(serializeUorlV10Model(s3pModel), s3pBytes, 'S3Primary byte-identical roundtrip failed');
  assert.equal(verifyLoadedUorlV2Model(s3pModel, 's3p.uor-lut').parityMatchesGpuHeader, true);

  // 140-token full-model parity (crosses chunk boundaries 63->64 and 127->128)
  const stW = new UorlV2RuntimeState(s3pModel.header);
  const stS = new UorlV2RuntimeState(s3pModel.header);
  let tW = 1;
  let tS = 1;
  for (let step = 0; step < 140; step++) {
    tW = forwardStepExactUorlV2(s3pModel, stW, tW, (step & 1) === 1, false);
    tS = forwardStepExactUorlV2(s3pModel, stS, tS, (step & 1) === 1, true);
    assert.equal(tW, tS, `S3Primary full-model pred mismatch at step ${step}`);
    assert.deepEqual(
      Array.from(stW.carrier),
      Array.from(stS.carrier),
      `S3Primary full-model carrier mismatch at step ${step}`
    );
  }
  assert.equal(stS.s3PrimaryStates?.[0].tokPos, 140);
  assert.equal(stS.s3PrimaryStates?.[1].tokPos, 140);

  // 2. Combined Stage3B + S3Primary
  const { bytes: bothBytes, model: bothModel } = buildSyntheticV10ModelBytes({
    embedTokenizer: true,
    stage3b: true,
    s3Primary: true,
  });
  assert.ok(bothModel.v10Ext?.stage3b);
  assert.ok(bothModel.v10Ext?.s3Primary);
  assert.ok(bothModel.stage3b);
  assert.ok(bothModel.s3Primary);
  assert.deepEqual(serializeUorlV10Model(bothModel), bothBytes, 'Stage3B+S3Primary roundtrip failed');
  assert.equal(verifyLoadedUorlV2Model(bothModel, 's3b_s3p.uor-lut').parityMatchesGpuHeader, true);

  const bW = new UorlV2RuntimeState(bothModel.header);
  const bS = new UorlV2RuntimeState(bothModel.header);
  let btW = 2;
  let btS = 2;
  for (let step = 0; step < 140; step++) {
    btW = forwardStepExactUorlV2(bothModel, bW, btW, (step & 1) === 1, false);
    btS = forwardStepExactUorlV2(bothModel, bS, btS, (step & 1) === 1, true);
    assert.equal(btW, btS, `Stage3B+S3Primary pred mismatch at step ${step}`);
    assert.deepEqual(
      Array.from(bW.carrier),
      Array.from(bS.carrier),
      `Stage3B+S3Primary carrier mismatch at step ${step}`
    );
  }
  // Upper R4 block (index 1) executes only 1/stride (140 / 4 = 35) times
  assert.equal(bS.s3PrimaryStates?.[0].tokPos, 140);
  assert.equal(bS.s3PrimaryStates?.[1].tokPos, 35);
  assert.equal(bS.s3PrimaryStates?.[2].tokPos, 140);

  // 3. Reject malformed trailers, bad header fields, unknown flags, and invalid mem_mode
  const ext = s3pModel.v10Ext!;
  const tLen = s3PrimaryTrailerBytes(s3pModel.header.numBlocks, s3pModel.header.numHeads);
  const tOff = ext.bodyOffset + ext.bodyBytes - tLen;
  const expectReject = (label: string, mutate: (c: Uint8Array) => void, pat: RegExp) => {
    const copy = new Uint8Array(s3pBytes);
    mutate(copy);
    assert.throws(() => parseUorlV2Model(copy), pat, `Expected rejection for "${label}"`);
  };
  expectReject('bad version', (c) => new DataView(c.buffer).setUint32(tOff + 0, 2, true), /unsupported version/);
  expectReject('bad window', (c) => new DataView(c.buffer).setUint32(tOff + 4, 32, true), /unsupported window/);
  expectReject('bad l_max', (c) => new DataView(c.buffer).setUint32(tOff + 8, 3, true), /invalid l_max/);
  expectReject('bad coupling_k_q15', (c) => new DataView(c.buffer).setUint32(tOff + 12, 32769, true), /coupling_k_q15/);
  expectReject(
    'class_table_q10 == -32768',
    (c) => new DataView(c.buffer).setInt16(tOff + 16 + (4 * 3 * 16 + 4) * 2, -32768, true),
    /-32768/
  );
  expectReject(
    'gate_s3_q10 == 1025',
    (c) => new DataView(c.buffer).setInt16(tOff + 16 + (4 * 3 * 16 + 4 + 4 * 9) * 2, 1025, true),
    /gate_s3_q10/
  );
  expectReject(
    'unknown flag bit 21',
    (c) => {
      const dv = new DataView(c.buffer);
      dv.setUint32(80, dv.getUint32(80, true) | (1 << 21), true);
    },
    /unknown flags/
  );
  expectReject(
    'mem_mode=6 incompatible with s3_primary',
    (c) => {
      const dv = new DataView(c.buffer);
      const flags = dv.getUint32(80, true);
      dv.setUint32(80, (flags & ~(0xff << UORL_V10_MEM_MODE_SHIFT)) | (6 << UORL_V10_MEM_MODE_SHIFT), true);
    },
    /mem_mode 6/
  );
  expectReject(
    'truncated trailer body_bytes',
    (c) => new DataView(c.buffer).setBigUint64(104, BigInt(tLen - 4), true),
    /body_bytes too small|invalid expert_offset/
  );
});

test('HOPF2I_HAM2 (weight_code=3): 2I Z[phi] 1,080B checksums, 6m plane size, and direct WASM==BigInt', () => {
  const zt = buildHopf2IZPhiTables();
  assert.equal(zt.zPhiA.length, 480);
  assert.equal(zt.zPhiB.length, 480);
  assert.equal(zt.fiberIdx.length, 120);
  assert.equal(hopf2iZPhiTablesFnv1a64(zt), HOPF2I_ZPHI_TABLES_FNV1A64);
  assert.equal(hopf2iZPhiTablesFnv1a32(zt), HOPF2I_ZPHI_TABLES_FNV1A32);
  assert.equal(hopf2iZPhiTablesFnv1a64(getHopf2IZPhiTables()), 0x4b21_d432_a518_a4bdn);
  assert.equal(hopf2iZPhiTablesFnv1a32(getHopf2IZPhiTables()), 0xfb58_7cdd);

  // 6m tier Ham2 plane size: 12 * 120 * 2 * (192 * 512 / 256) = 1,105,920 groups * 66 B = 72,990,720 B
  const totalGroups6m = 12 * 120 * 2 * ((192 * 512) / 256);
  assert.equal(totalGroups6m, 1_105_920);
  const planes6m = computeV10ExpertPlaneOffsets(0x10000, totalGroups6m, UORL_V10_WEIGHT_CODE_HOPF2I_HAM2);
  assert.equal(planes6m.iBytes, 53_084_160);
  assert.equal(planes6m.qBytes, 17_694_720);
  assert.equal(planes6m.gBytes, 2_211_840);
  assert.equal(planes6m.padItoQ, 0);
  assert.equal(planes6m.padQtoG, 0);
  assert.equal(planes6m.expertBytes, 72_990_720);

  // Direct WASM vs scalar BigInt check on Ham2 matvec up & down (including max G=32767 & sentinel 240)
  const { model } = buildSyntheticV10ModelBytes({
    embedTokenizer: true,
    weightCode: UORL_V10_WEIGHT_CODE_HOPF2I_HAM2,
  });
  const eng = model.fullWasmEngine!;
  assert.ok(eng);
  assert.equal(model.v10Experts!.wasmEngine, undefined, 'E8 adapter must NOT mount on Ham2 model');
  assert.throws(() => eng.createE8Adapter(), /HOPF2I_HAM2/);

  const exp = model.v10Experts!;
  const rng = makeRng(0x2b2b_2062);
  const act = new Int16Array(exp.dModel);
  const hidScalar = new Int32Array(exp.expertInter);
  const hidWasm = new Int32Array(exp.expertInter);
  const outScalar = new Int32Array(exp.dModel);
  const outWasm = new Int32Array(exp.dModel);

  const i32 = new Int32Array(eng.memory.buffer);
  const md = eng.modelDescPtr >>> 2;
  const sd = eng.stateDescPtr >>> 2;
  const zaPtr = i32[md + 42];
  const zbPtr = i32[md + 43];
  const iBasePtr = i32[md + 21];
  const qBasePtr = i32[md + 22];
  const gBasePtr = i32[md + 23];
  const actPtr = i32[sd + 21];
  const hidPtr = i32[sd + 6];
  const expOutPtr = i32[sd + 8];
  const actView = new Int16Array(eng.memory.buffer, actPtr, exp.dModel);
  const hidView = new Int32Array(eng.memory.buffer, hidPtr, exp.expertInter);
  const outView = new Int32Array(eng.memory.buffer, expOutPtr, exp.dModel);

  for (let trial = 0; trial < 8; trial++) {
    for (let c = 0; c < exp.dModel; c++) act[c] = Math.floor(rng() * 15) - 7;
    ham2MatvecUpScalarI64(exp, 0, exp.expertInter, exp.dModel, act, hidScalar);
    actView.set(act);
    eng.exports.ham2_matvec_up_wasm(zaPtr, zbPtr, iBasePtr, qBasePtr, gBasePtr, actPtr, hidPtr, exp.expertInter, exp.dModel >>> 6);
    hidWasm.set(hidView);
    assert.deepEqual(Array.from(hidWasm), Array.from(hidScalar), `ham2 up mismatch trial ${trial}`);

    for (let r = 0; r < exp.dModel; r++) {
      const init = trial * 19 - 40 + r;
      outScalar[r] = init;
      outWasm[r] = init;
    }
    const wQ15 = 12345 + trial * 1111;
    const dnOff = exp.groupsPerMatrix;
    ham2MatvecDownAccumScalarI64(exp, dnOff, exp.dModel, exp.expertInter, act, wQ15, outScalar);
    outView.set(outWasm);
    eng.exports.ham2_matvec_down_accum_wasm(
      zaPtr, zbPtr,
      iBasePtr + dnOff * 48,
      qBasePtr + dnOff * 16,
      gBasePtr + dnOff * 2,
      actPtr, expOutPtr,
      exp.dModel, exp.expertInter >>> 6, wQ15
    );
    outWasm.set(outView);
    assert.deepEqual(Array.from(outWasm), Array.from(outScalar), `ham2 down mismatch trial ${trial}`);
  }
});

test('HOPF2I_HAM2 v10: standalone, +S3Primary, +Stage3B+S3Primary 140-tok parity & canonical fault rejection', () => {
  const cases = [
    { name: 'Ham2 standalone', stage3b: false, s3Primary: false },
    { name: 'Ham2 + S3Primary', stage3b: false, s3Primary: true },
    { name: 'Ham2 + S3Primary + Stage3B', stage3b: true, s3Primary: true },
  ];

  for (const tc of cases) {
    const { bytes, model } = buildSyntheticV10ModelBytes({
      embedTokenizer: true,
      weightCode: UORL_V10_WEIGHT_CODE_HOPF2I_HAM2,
      stage3b: tc.stage3b,
      s3Primary: tc.s3Primary,
    });
    assert.equal(model.v10Ext?.weightCode, UORL_V10_WEIGHT_CODE_HOPF2I_HAM2);
    assert.equal(model.v10Ext?.groupSize, UORL_V10_HAM_GROUP_SIZE);
    assert.equal(model.v10Manifest?.weight_code, UORL_V10_WEIGHT_CODE_HAM2_NAME);
    assert.equal(model.v10Manifest?.expert_bpw, 2.0625);
    assert.ok(model.fullWasmEngine, `${tc.name}: fullWasmEngine must instantiate`);
    assert.deepEqual(serializeUorlV10Model(model), bytes, `${tc.name}: roundtrip failed`);
    assert.equal(verifyLoadedUorlV2Model(model, 'ham2.uor-lut').parityMatchesGpuHeader, true);

    const stW = new UorlV2RuntimeState(model.header);
    const stS = new UorlV2RuntimeState(model.header);
    let tW = 1;
    let tS = 1;
    for (let step = 0; step < 140; step++) {
      tW = forwardStepExactUorlV2(model, stW, tW, (step & 1) === 1, false);
      tS = forwardStepExactUorlV2(model, stS, tS, (step & 1) === 1, true);
      assert.equal(tW, tS, `${tc.name}: pred mismatch at step ${step}`);
      assert.deepEqual(Array.from(stW.carrier), Array.from(stS.carrier), `${tc.name}: carrier mismatch at step ${step}`);
    }
    if (tc.stage3b && tc.s3Primary) {
      assert.equal(stS.s3PrimaryStates?.[0].tokPos, 140);
      assert.equal(stS.s3PrimaryStates?.[1].tokPos, 35);
      assert.equal(stS.s3PrimaryStates?.[2].tokPos, 140);
    }
  }

  // Canonical & header fault rejections
  const { bytes, model } = buildSyntheticV10ModelBytes({
    embedTokenizer: true,
    weightCode: UORL_V10_WEIGHT_CODE_HOPF2I_HAM2,
  });
  const ext = model.v10Ext!;
  const exp = model.v10Experts!;
  const planes = computeV10ExpertPlaneOffsets(ext.expertOffset, exp.totalGroups, UORL_V10_WEIGHT_CODE_HOPF2I_HAM2);

  let gNz = -1;
  let gZ = -1;
  let bNz0 = -1;
  let bNz1 = -1;
  for (let g = 0; g < exp.totalGroups; g++) {
    if (exp.planeG[g] === 0 && gZ === -1) gZ = g;
    if (exp.planeG[g] > 0 && gNz === -1) {
      for (let b = 0; b < 16; b++) {
        const qb = exp.planeQ[g * 16 + b];
        if ((qb & 0x0f) > 0 && bNz0 === -1) bNz0 = b;
        if (((qb >>> 4) & 0x07) > 0 && bNz1 === -1) bNz1 = b;
      }
      if (bNz0 >= 0 && bNz1 >= 0) gNz = g;
    }
  }
  assert.ok(gNz >= 0 && gZ >= 0 && bNz0 >= 0 && bNz1 >= 0);

  const expectReject = (label: string, mutate: (c: Uint8Array) => void, pat: RegExp) => {
    const copy = new Uint8Array(bytes);
    mutate(copy);
    assert.throws(() => parseUorlV2Model(copy), pat, `Defect "${label}" was not rejected!`);
  };

  expectReject('idx=120 out of range', (c) => { c[planes.iOffset + gNz * 48 + bNz0] = 120; }, /out-of-range index/);
  expectReject('idx=241 out of range', (c) => { c[planes.iOffset + gNz * 48 + 32 + bNz1] = 241; }, /out-of-range index/);
  expectReject('q1=8 bit-7 set', (c) => { c[planes.qOffset + gNz * 16 + bNz1] |= 0x80; }, /q1 > 7/);
  expectReject(
    'Plane 0 q0=0 with idx0_1!=240',
    (c) => { c[planes.qOffset + gNz * 16 + bNz0] &= 0xf0; },
    /Plane 0 zero block/
  );
  expectReject(
    'Plane 0 idx0_1=240 with q0!=0',
    (c) => { c[planes.iOffset + gNz * 48 + bNz0] = HOPF2I_HAM_ZERO_SENTINEL; },
    /Plane 0 zero block/
  );
  expectReject(
    'Plane 0 q0=0 with idx0_2!=240',
    (c) => {
      c[planes.qOffset + gNz * 16 + bNz0] &= 0xf0;
      c[planes.iOffset + gNz * 48 + bNz0] = HOPF2I_HAM_ZERO_SENTINEL;
      c[planes.iOffset + gNz * 48 + 16 + bNz0] = 7;
    },
    /Plane 0 zero block/
  );
  expectReject(
    'Plane 1 q1=0 with idx1_1!=240',
    (c) => { c[planes.qOffset + gNz * 16 + bNz1] &= 0x0f; },
    /Plane 1 zero block/
  );
  expectReject(
    'Plane 1 idx1_1=240 with q1!=0',
    (c) => { c[planes.iOffset + gNz * 48 + 32 + bNz1] = HOPF2I_HAM_ZERO_SENTINEL; },
    /Plane 1 zero block/
  );
  expectReject(
    'g=40000 > 32767',
    (c) => new DataView(c.buffer).setUint16(planes.gOffset + gNz * 2, 40000, true),
    /exceeds 32767/
  );
  expectReject(
    'g=0 with non-zero block',
    (c) => new DataView(c.buffer).setUint16(planes.gOffset + gNz * 2, 0, true),
    /G=0 with non-zero block/
  );
  expectReject(
    'g>0 on all-zero group',
    (c) => new DataView(c.buffer).setUint16(planes.gOffset + gZ * 2, 123, true),
    /all-zero group/
  );
  expectReject(
    'wrong group_size=64 for Ham2',
    (c) => new DataView(c.buffer).setUint32(72, 64, true),
    /invalid group_size=64/
  );
  expectReject(
    'unknown weight_code=2',
    (c) => new DataView(c.buffer).setUint32(68, 2, true),
    /unsupported weight_code=2/
  );
});

// ============================================================================
// P2-D STEP 3: UOR-ADDR TILE4 B_4 (weight_code = 4) & MoE 2I x 2I TESTS
// ============================================================================

function makeSyntheticTile4Planes(
  totalGroups: number,
  kTiles: number,
  rng: () => number,
  includeZeroGroup = true
): { planeI: Uint8Array; planeQ: Uint8Array; planeG: Uint16Array } {
  const planeI = new Uint8Array(totalGroups * 32);
  const planeQ = new Uint8Array(totalGroups * 2);
  const planeG = new Uint16Array(totalGroups);
  for (let g = 0; g < totalGroups; g++) {
    if (includeZeroGroup && g === 1) {
      planeG[g] = 0;
      continue;
    }
    let qMask = 0;
    let anyNz = false;
    for (let s = 0; s < 16; s++) {
      if (s % 5 === 2) continue; // canonical zero slot
      const tid = Math.floor(rng() * kTiles);
      const permId = Math.floor(rng() * B4_PERM_COUNT);
      const signMask = Math.floor(rng() * 16);
      const qTile = 1 + Math.floor(rng() * 7);
      const packed = packSlot4x4(tid, permId, signMask, qTile);
      const lo = packed & 0xffff;
      planeI[g * 32 + s * 2] = lo & 0xff;
      planeI[g * 32 + s * 2 + 1] = (lo >>> 8) & 0xff;
      if ((qTile >>> 2) & 1) qMask |= 1 << s;
      anyNz = true;
    }
    planeQ[g * 2] = qMask & 0xff;
    planeQ[g * 2 + 1] = (qMask >>> 8) & 0xff;
    planeG[g] = anyNz ? 256 + Math.floor(rng() * 8000) : 0;
  }
  return { planeI, planeQ, planeG };
}

function makeTile4Codebooks(
  numBlocks: number,
  kTiles: number,
  rng: () => number
): UorlTile4CodebooksConfig {
  const mkCb = () => {
    const arr = new Int8Array(kTiles * TILE4_ELEMS);
    for (let i = 0; i < arr.length; i++) {
      arr[i] = Math.round((rng() * 2 - 1) * 120); // strictly within [-127, 127]
    }
    return arr;
  };
  return {
    version: 1,
    kTiles,
    upCbI8: Array.from({ length: numBlocks }, mkCb),
    downCbI8: Array.from({ length: numBlocks }, mkCb),
  };
}

function makeMoE2I2IConfig(
  numBlocks: number,
  roDim: number,
  microInter: number,
  cBaseQ15: number,
  cDeltaQ15: number,
  rng: () => number
): UorlMoE2I2IConfig {
  const half = roDim >>> 1;
  const wLen = MOE_2I_SIZE * half;
  const blocks: UorlMoE2I2IBlockConfig[] = Array.from({ length: numBlocks }, () => {
    const wR1Q12 = new Int16Array(wLen);
    const wR2Q12 = new Int16Array(wLen);
    const b1Q12 = new Int32Array(MOE_2I_SIZE);
    const b2Q12 = new Int32Array(MOE_2I_SIZE);
    for (let i = 0; i < wLen; i++) {
      wR1Q12[i] = Math.round((rng() * 2 - 1) * 1024);
      wR2Q12[i] = Math.round((rng() * 2 - 1) * 1024);
    }
    for (let i = 0; i < MOE_2I_SIZE; i++) {
      b1Q12[i] = Math.round((rng() * 2 - 1) * 200);
      b2Q12[i] = Math.round((rng() * 2 - 1) * 200);
    }
    return { roDim, wR1Q12, wR2Q12, b1Q12, b2Q12 };
  });
  return { version: 1, roDim, microInter, cBaseQ15, cDeltaQ15, blocks };
}

test('Tile4 B_4: locked FNV-1a checksums, plane size (36 B/grp = 1.125 bpw), and direct WASM==BigInt', () => {
  assert.equal(b4TablesFnv1a64(), B4_TABLES_FNV1A64);
  assert.equal(b4TablesFnv1a32(), B4_TABLES_FNV1A32);
  assert.doesNotThrow(() => verifyB4Tables());

  // 6m tier: 12 blocks * 8 experts * 2 * (192*512 / 256) = 73,728 groups * 36 B = 2,654,208 B
  const g6m = (192 * 512) / UORL_V10_TILE4_GROUP_SIZE;
  assert.equal(g6m, 384);
  const lay6m = computeV10ExpertPlaneOffsets(0, 12 * 8 * 2 * g6m, UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4);
  assert.equal(lay6m.iBytes, 12 * 8 * 2 * g6m * 32);
  assert.equal(lay6m.qBytes, 12 * 8 * 2 * g6m * 2);
  assert.equal(lay6m.gBytes, 12 * 8 * 2 * g6m * 2);

  // Build tiny standalone Tile4 model to obtain a real WasmSimd128FullUorlEngine instance
  const rng = makeRng(0x3c4b_2026);
  const numBlocks = 1, numExperts = 2, dModel = 64, expertInter = 64, sharedInter = 64, numHeads = 4, vocabSize = 64, roDim = 64, shModes = 8, kTiles = 8;
  const tokJson = JSON.stringify({ model: { type: 'BPE', vocab: { '<PAD>': 0 }, merges: [] } });
  const tokSha = sha256HexSyncV10(new TextEncoder().encode(tokJson));
  const gpm = (expertInter * dModel) / UORL_V10_TILE4_GROUP_SIZE;
  const tg = numBlocks * numExperts * 2 * gpm;
  const { planeI, planeQ, planeG } = makeSyntheticTile4Planes(tg, kTiles, rng, true);
  const planes = computeV10ExpertPlaneOffsets(0, tg, UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4);
  const cb = makeTile4Codebooks(numBlocks, kTiles, rng);
  const manifestJson = formatCanonicalV10ManifestJson({
    format: 'uorl', version: 10, trained: false, steps: 0, val_nll: 0, val_bpb: 0,
    weight_code: UORL_V10_WEIGHT_CODE_TILE4_NAME, expert_bpw: 1.125, other_tensors: 'uorl-v8-hopf-lut',
    trainer: 'test', trainer_commit: '0000000', run: 'tile4', data: 'synth', tokenizer_sha256: tokSha, created_utc: '2026-12-19T00:00:00Z',
  });
  const bytes = serializeUorlV10Model({
    header: {
      version: UORL_V10_VERSION, numBlocks, dModel, expertInter, sharedInter, numExperts, topK: 2, numHeads,
      vocabSize, csrTopCells: 0, roDim, shModes, trainSteps: 0, valBpb: 0, valBpbX1000: 0,
      parityChecksum: 0n, parityChecksumHex: '0x0000000000000000',
    },
    fileBytes: 0,
    embedQ8: makeI16(vocabSize * dModel, 240, rng),
    blocks: [{
      wConv: makeI16(4 * dModel, 180, rng),
      wRotor: makeI16(4 * dModel, 180, rng),
      wShK: makeI16(numHeads * shModes * 25, 160, rng),
      wShQ: makeI16(numHeads * shModes * 25, 160, rng),
      wShOut: makeI16(dModel, 160, rng),
      routerBias: makeI16(numExperts, 120, rng),
      wAttnQ: makeBitPlaneMatrix(numHeads * shModes, dModel, rng),
      wAttnK: makeBitPlaneMatrix(numHeads * shModes, dModel, rng),
      wAttnV: makeBitPlaneMatrix(dModel, dModel, rng),
      wGate: makeBitPlaneMatrix(numExperts, dModel, rng),
      sharedUp: makeBitPlaneMatrix(sharedInter, dModel, rng),
      sharedDown: makeBitPlaneMatrix(dModel, sharedInter, rng),
      expertsUp: [],
      expertsDown: [],
    }],
    cellCentroids: { rows: 0, cols: dModel, wordsPerRow: 1, posU32: new Uint32Array(0), negU32: new Uint32Array(0), rowScaleQ15: new Int16Array(0) },
    roProj: makeBitPlaneMatrix(roDim, dModel, rng),
    vocabRows: makeBitPlaneMatrix(vocabSize, roDim, rng),
    cellBiasQ8: new Int16Array(0),
    vocabBiasQ8: makeI16(vocabSize, 120, rng),
    v10Ext: {
      extBytes: 64, weightCode: UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4, groupSize: UORL_V10_TILE4_GROUP_SIZE,
      gscaleShift: 17, flags: UORL_V10_FLAG_TOKENIZER_EMBEDDED, trained: false, tokenizerEmbedded: true,
      s3Primary: false, stage3b: false, valNllX10000: 0, manifestBytes: manifestJson.length,
      tokenizerBytes: tokJson.length, bodyOffset: 4096, bodyBytes: 0, expertOffset: 0, expertBytes: planes.expertBytes,
    },
    v10Manifest: JSON.parse(manifestJson) as UorlV10Manifest,
    v10ManifestJson: manifestJson,
    v10EmbeddedTokenizerJson: tokJson,
    v10Experts: {
      weightCode: UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4, numBlocks, numExperts, dModel, expertInter,
      groupsPerMatrix: gpm, totalGroups: tg, planeI, planeQ, planeG,
      padItoQ: planes.padItoQ, padQtoG: planes.padQtoG, expertBytes: planes.expertBytes,
    },
    tile4Codebooks: cb,
  });

  const model = parseUorlV2Model(bytes);
  assert.ok(model.fullWasmEngine, 'Tile4 should mount fullWasmEngine');
  const eng = model.fullWasmEngine!;
  const i32 = new Int32Array(eng.memory.buffer);
  const md = eng.modelDescPtr >>> 2;
  const sd = eng.stateDescPtr >>> 2;
  const bd = i32[md + 12] >>> 2;
  const b4PermPtr = i32[md + 44];
  const upCbPtr = i32[bd + 30];
  const dnCbPtr = i32[bd + 31];
  const iPtr = i32[md + 21];
  const qPtr = i32[md + 22];
  const gPtr = i32[md + 23];
  const actPtr = i32[sd + 42];
  const uBasePtr = i32[sd + 44];
  const rBasePtr = i32[sd + 46];
  const hidPtr = i32[sd + 6];
  const expOutPtr = i32[sd + 8];

  const actI32 = new Int32Array(dModel);
  for (let i = 0; i < dModel; i++) actI32[i] = ((i * 5) % 15) - 7;
  new Int32Array(eng.memory.buffer, actPtr, dModel).set(actI32);

  // Mode 0: i64 acc
  eng.exports.tile4_matvec_acc_wasm(b4PermPtr, upCbPtr, iPtr, qPtr, gPtr, actPtr, uBasePtr, expertInter, dModel >>> 6, 0, 0);
  const refAcc = new BigInt64Array(expertInter);
  tile4MatvecAccBigInt(cb.upCbI8[0], planeI, planeQ, planeG, 0, expertInter, dModel, actI32, refAcc);
  assert.deepEqual(new BigInt64Array(eng.memory.buffer, uBasePtr, expertInter), refAcc);

  // Mode 1: up relu+clamp
  eng.exports.tile4_matvec_acc_wasm(b4PermPtr, upCbPtr, iPtr, qPtr, gPtr, actPtr, hidPtr, expertInter, dModel >>> 6, 1, 0);
  const refHid = new Int32Array(expertInter);
  tile4MatvecUpScalarI64(cb.upCbI8[0], model.v10Experts!, 0, expertInter, dModel, actI32, refHid);
  assert.deepEqual(new Int32Array(eng.memory.buffer, hidPtr, expertInter), refHid);

  // Mode 2: down accum i32
  new Int32Array(eng.memory.buffer, expOutPtr, dModel).fill(123);
  eng.exports.tile4_matvec_acc_wasm(b4PermPtr, dnCbPtr, iPtr + gpm * 32, qPtr + gpm * 2, gPtr + gpm * 2, actPtr, expOutPtr, dModel, expertInter >>> 6, 2, 16384);
  const refOut = new Int32Array(dModel).fill(123);
  tile4MatvecDownAccumScalarI64(cb.downCbI8[0], model.v10Experts!, gpm, dModel, expertInter, actI32, 16384, refOut);
  assert.deepEqual(new Int32Array(eng.memory.buffer, expOutPtr, dModel), refOut);

  // Mode 3: down accum i64
  new BigInt64Array(eng.memory.buffer, rBasePtr, dModel).fill(7n);
  eng.exports.tile4_matvec_acc_wasm(b4PermPtr, dnCbPtr, iPtr + gpm * 32, qPtr + gpm * 2, gPtr + gpm * 2, actPtr, rBasePtr, dModel, expertInter >>> 6, 3, 23170);
  const refOut64 = new BigInt64Array(dModel).fill(7n);
  tile4MatvecDownAccumBigInt(cb.downCbI8[0], model.v10Experts!, gpm, dModel, expertInter, actI32, 23170, refOut64);
  assert.deepEqual(new BigInt64Array(eng.memory.buffer, rBasePtr, dModel), refOut64);

  // Direct MoE router tie-break & rational Q15 bound check
  const zeroBlk: UorlMoE2I2IBlockConfig = {
    roDim: 64,
    wR1Q12: new Int16Array(MOE_2I_SIZE * 32),
    wR2Q12: new Int16Array(MOE_2I_SIZE * 32),
    b1Q12: new Int32Array(MOE_2I_SIZE),
    b2Q12: new Int32Array(MOE_2I_SIZE),
  };
  const tieRes = moe2i2iRouteQ12Ref(zeroBlk, new Int8Array(64));
  assert.deepEqual(tieRes.pairs, [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 1]]);
  const sumW = Array.from(tieRes.weightsQ15).reduce((a, b) => a + b, 0);
  assert.ok(sumW > 0 && sumW <= 32768);
  assert.ok(Array.from(tieRes.weightsQ15).every((w) => w > 0 && w <= 16384));

  // Base-only rotUpQ15ScaledRef ignores uDelta completely when cDeltaQ15 == 0
  const ub = new BigInt64Array(8).fill(1n << 25n);
  const udWild = new BigInt64Array(8).fill(1n << 28n);
  const hqb = new Int32Array(8), hqd = new Int32Array(8), hid = new Int32Array(8);
  const q0 = getS3PrimaryTables().quatsQ15;
  rotUpQ15ScaledRef(q0[17 * 4], q0[17 * 4 + 1], q0[17 * 4 + 2], q0[17 * 4 + 3], ub, udWild, 32768n, 0n, hqb, hqd, hid);
  assert.equal(hid[0], Number((ub[0] * 32768n) >> 31n));
  assert.equal(MOE_QUATS_Q15_FNV1A32, S3_PRIMARY_QUATS_Q15_FNV1A32);
  assert.equal(B4_PERM_FLAT_U8.byteLength, 96);
});

test('P2-D Full Stack: Tile4 + MoE 2Ix2I + S3Primary + V11-F mode 10 WASM==BigInt parity & fault rejections', () => {
  const rng = makeRng(0x2d3c_4096);
  const numBlocks = 1;
  const numExperts = 240; // required for MoE 2I x 2I
  const dModel = 64;
  const expertInter = 64;
  const sharedInter = 64;
  const numHeads = 4;
  const shModes = 16; // ASSOC_MODES_V11B
  const qkDim = numHeads * shModes; // 64 >= 8 + 8*4 = 40
  const vocabSize = 64;
  const roDim = 64;
  const kTiles = 4;

  const tokJson = JSON.stringify({ model: { type: 'BPE', vocab: { '<PAD>': 0 }, merges: [] } });
  const tokSha = sha256HexSyncV10(new TextEncoder().encode(tokJson));
  const gpm = (expertInter * dModel) / UORL_V10_TILE4_GROUP_SIZE;
  const tg = numBlocks * numExperts * 2 * gpm;
  const { planeI, planeQ, planeG } = makeSyntheticTile4Planes(tg, kTiles, rng, true);
  const planes = computeV10ExpertPlaneOffsets(0, tg, UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4);
  const cb = makeTile4Codebooks(numBlocks, kTiles, rng);
  const moe = makeMoE2I2IConfig(numBlocks, roDim, expertInter, MOE_INV_SQRT2_Q15, MOE_INV_SQRT2_Q15, rng);
  const s3p: UorlS3PrimaryConfig = {
    version: S3_PRIMARY_VERSION,
    window: S3_PRIMARY_WINDOW,
    lMax: 8,
    couplingKQ15: S3_PRIMARY_DEFAULT_COUPLING_K_Q15,
    blocks: [{
      wRotorQ15: makeI16(numHeads * 3 * 16, 4096, rng),
      omegaHeadQ15: makeI16(numHeads, 1024, rng),
      classTableQ10: makeI16(numHeads * S3_PRIMARY_NUM_2I_CLASSES, 512, rng),
      gateS3Q10: makeI16(numHeads, 512, rng),
    }],
  };

  const flags =
    UORL_V10_FLAG_TOKENIZER_EMBEDDED |
    UORL_V10_FLAG_MOE_2I2I |
    UORL_V10_FLAG_S3_PRIMARY |
    UORL_V10_FLAG_MEM_MODE |
    (10 << UORL_V10_MEM_MODE_SHIFT);
  const manifestJson = formatCanonicalV10ManifestJson({
    format: 'uorl', version: 10, trained: false, steps: 0, val_nll: 0, val_bpb: 0,
    weight_code: UORL_V10_WEIGHT_CODE_TILE4_NAME, expert_bpw: 1.125, other_tensors: 'uorl-v8-hopf-lut',
    trainer: 'test', trainer_commit: '0000000', run: 'p2d-full', data: 'synth', tokenizer_sha256: tokSha, created_utc: '2026-12-19T00:00:00Z',
  });
  const bytes = serializeUorlV10Model({
    header: {
      version: UORL_V10_VERSION, numBlocks, dModel, expertInter, sharedInter, numExperts, topK: 2, numHeads,
      vocabSize, csrTopCells: 0, roDim, shModes, trainSteps: 0, valBpb: 0, valBpbX1000: 0,
      parityChecksum: 0n, parityChecksumHex: '0x0000000000000000',
    },
    fileBytes: 0,
    memMode: 10,
    embedQ8: makeI16(vocabSize * dModel, 240, rng),
    blocks: [{
      wConv: makeI16(4 * dModel, 180, rng),
      wRotor: makeI16(4 * dModel, 180, rng),
      wShK: makeI16(qkDim * 25, 160, rng),
      wShQ: makeI16(qkDim * 25, 160, rng),
      wShOut: makeI16(dModel, 160, rng),
      routerBias: makeI16(numExperts, 120, rng),
      wAttnQ: makeBitPlaneMatrix(qkDim, dModel, rng),
      wAttnK: makeBitPlaneMatrix(qkDim, dModel, rng),
      wAttnV: makeBitPlaneMatrix(dModel, dModel, rng),
      wGate: makeBitPlaneMatrix(numExperts, dModel, rng),
      sharedUp: makeBitPlaneMatrix(sharedInter, dModel, rng),
      sharedDown: makeBitPlaneMatrix(dModel, sharedInter, rng),
      expertsUp: [],
      expertsDown: [],
    }],
    cellCentroids: { rows: 0, cols: dModel, wordsPerRow: 1, posU32: new Uint32Array(0), negU32: new Uint32Array(0), rowScaleQ15: new Int16Array(0) },
    roProj: makeBitPlaneMatrix(roDim, dModel, rng),
    vocabRows: makeBitPlaneMatrix(vocabSize, roDim, rng),
    cellBiasQ8: new Int16Array(0),
    vocabBiasQ8: makeI16(vocabSize, 120, rng),
    v10Ext: {
      extBytes: 64, weightCode: UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4, groupSize: UORL_V10_TILE4_GROUP_SIZE,
      gscaleShift: 17, flags, trained: false, tokenizerEmbedded: true, moe2i2i: true,
      s3Primary: true, stage3b: false, memMode: 10, valNllX10000: 0, manifestBytes: manifestJson.length,
      tokenizerBytes: tokJson.length, bodyOffset: 4096, bodyBytes: 0, expertOffset: 0, expertBytes: planes.expertBytes,
    },
    v10Manifest: JSON.parse(manifestJson) as UorlV10Manifest,
    v10ManifestJson: manifestJson,
    v10EmbeddedTokenizerJson: tokJson,
    v10Experts: {
      weightCode: UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4, numBlocks, numExperts, dModel, expertInter,
      groupsPerMatrix: gpm, totalGroups: tg, planeI, planeQ, planeG,
      padItoQ: planes.padItoQ, padQtoG: planes.padQtoG, expertBytes: planes.expertBytes,
    },
    s3Primary: s3p,
    tile4Codebooks: cb,
    moe2i2i: moe,
  });

  const modelWasm = parseUorlV2Model(bytes);
  const modelRef = parseUorlV2Model(bytes, { mountWasmSimd: false });
  assert.equal(modelWasm.memMode, 10);
  assert.ok(modelWasm.fullWasmEngine, 'P2-D full stack must mount fullWasmEngine');
  assert.ok(modelWasm.tile4Codebooks && modelWasm.moe2i2i && modelWasm.s3Primary);

  // Run 72 tokens (crosses S3_ROT_CHUNK=64 boundary!) and assert bit-exact token + carrier parity
  const stW = new UorlV2RuntimeState(modelWasm.header);
  const stR = new UorlV2RuntimeState(modelRef.header);
  let tokW = 3, tokR = 3;
  for (let t = 0; t < 72; t++) {
    tokW = forwardStepExactUorlV2(modelWasm, stW, tokW, (t & 1) === 1);
    tokR = forwardStepExactUorlV2(modelRef, stR, tokR, (t & 1) === 1);
    assert.equal(tokW, tokR, `Token mismatch at t=${t}: wasm=${tokW} ref=${tokR}`);
    assert.deepEqual(stW.carrier, stR.carrier, `Carrier mismatch at t=${t}`);
  }
  assert.equal(stR.s3PrimaryStates![0].tokPos, 72);

  // Planted-defect rejections
  const dv0 = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const bodyOff = dv0.getUint32(96, true);
  const bodyLen = dv0.getUint32(104, true);
  const expOff = dv0.getUint32(112, true);
  const bodyEnd = bodyOff + bodyLen;
  const moeLen = moe2i2iTrailerBytes(numBlocks, roDim);
  const t4Len = tile4CodebooksTrailerBytes(numBlocks, kTiles);
  const moeStart = bodyEnd - moeLen;
  const t4Start = moeStart - t4Len;
  const expPlanes = computeV10ExpertPlaneOffsets(expOff, tg, UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4);

  const expectReject = (label: string, mutate: (c: Uint8Array) => void, pat: RegExp) => {
    const copy = new Uint8Array(bytes);
    mutate(copy);
    assert.throws(() => parseUorlV2Model(copy), pat, `Defect "${label}" was not rejected!`);
  };

  expectReject('tile4 bad b4_fnv1a32', (c) => new DataView(c.buffer).setUint32(t4Start + 8, 0xdeadbeef, true), /b4_fnv1a32/);
  expectReject('tile4 -128 in codebook', (c) => { c[t4Start + 12] = 0x80; }, /-128 forbidden/);
  expectReject('moe_2i2i bad quats_fnv1a32', (c) => new DataView(c.buffer).setUint32(moeStart + 20, 0xbad00001, true), /quats_fnv1a32/);
  assert.throws(
    () => parseMoE2I2ITrailer(dv0, moeStart, bodyEnd, numBlocks, expertInter, 8),
    /num_experts=240/
  );
  expectReject('tile4 g > 32767', (c) => new DataView(c.buffer).setUint16(expPlanes.gOffset, 40000, true), /exceeds 32767/);
  expectReject('tile4 g=0 with nonzero slot', (c) => new DataView(c.buffer).setUint16(expPlanes.gOffset, 0, true), /g=0 with non-zero/);
  expectReject('tile4 g>0 on all-zero group', (c) => new DataView(c.buffer).setUint16(expPlanes.gOffset + 2, 11, true), /all-zero group/);
  expectReject('tile4 tid >= kTiles', (c) => { c[expPlanes.iOffset] = (c[expPlanes.iOffset] & 0xe0) | kTiles; }, /out-of-range tid/);
  expectReject('tile4 permId >= 24', (c) => {
    const dv = new DataView(c.buffer);
    dv.setUint16(expPlanes.iOffset, packSlot4x4(0, 24, 0, 1) & 0xffff, true);
  }, /perm_id=24/);
  expectReject('tile4 non-canonical zero slot', (c) => {
    const dv = new DataView(c.buffer);
    dv.setUint16(expPlanes.iOffset + 4, packSlot4x4(1, 0, 0, 0) & 0xffff, true);
    dv.setUint16(expPlanes.qOffset, dv.getUint16(expPlanes.qOffset, true) & ~(1 << 2), true);
  }, /non-canonical zero slot/);
});

// ============================================================================
// PHASE 3 / P3-B: 256-CELL CSR READOUT (UORL_V10_FLAG_CSR_READOUT)
// ============================================================================

function buildSyntheticCsrConfig(
  vocabSize: number,
  roDim: number,
  topKCells: number,
  seed: number,
  leaveSomeEmpty = false
): UorlCsrReadoutConfig {
  let rng = seed >>> 0;
  const nextU32 = () => {
    rng ^= rng << 13;
    rng ^= rng >>> 17;
    rng ^= rng << 5;
    return rng >>> 0;
  };
  const wpr = roDim / 64;
  const u32PerRow = wpr * 2;
  const posU32 = new Uint32Array(CSR_NUM_CELLS * u32PerRow);
  const negU32 = new Uint32Array(CSR_NUM_CELLS * u32PerRow);
  const rowScaleQ15 = new Int16Array(CSR_NUM_CELLS);
  const cellBiasQ8 = new Int16Array(CSR_NUM_CELLS);
  for (let c = 0; c < CSR_NUM_CELLS; c++) {
    for (let w = 0; w < u32PerRow; w++) {
      const p = nextU32();
      const n = nextU32() & ~p;
      posU32[c * u32PerRow + w] = p;
      negU32[c * u32PerRow + w] = n;
    }
    rowScaleQ15[c] = (nextU32() % 512) - 128;
    cellBiasQ8[c] = (nextU32() % 65) - 32;
  }

  // Deterministic permutation of 0..vocabSize-1 across 256 cells
  const cellTokens = new Uint32Array(vocabSize);
  for (let i = 0; i < vocabSize; i++) cellTokens[i] = i;
  for (let i = vocabSize - 1; i > 0; i--) {
    const j = nextU32() % (i + 1);
    const tmp = cellTokens[i];
    cellTokens[i] = cellTokens[j];
    cellTokens[j] = tmp;
  }
  const cellOffsets = new Uint32Array(CSR_NUM_CELLS + 1);
  if (leaveSomeEmpty) {
    // Concentrate all tokens into even cells, leaving odd cells empty
    const activeCells = CSR_NUM_CELLS / 2;
    let cur = 0;
    for (let c = 0; c < CSR_NUM_CELLS; c++) {
      cellOffsets[c] = cur;
      if ((c & 1) === 0) {
        const idx = c >>> 1;
        const share = Math.floor(vocabSize / activeCells) + (idx < vocabSize % activeCells ? 1 : 0);
        cur += share;
      }
    }
    cellOffsets[CSR_NUM_CELLS] = vocabSize;
  } else {
    let cur = 0;
    for (let c = 0; c < CSR_NUM_CELLS; c++) {
      cellOffsets[c] = cur;
      cur += Math.floor(vocabSize / CSR_NUM_CELLS) + (c < vocabSize % CSR_NUM_CELLS ? 1 : 0);
    }
    cellOffsets[CSR_NUM_CELLS] = vocabSize;
  }

  return {
    version: CSR_READOUT_VERSION,
    numCells: CSR_NUM_CELLS,
    topKCells,
    roDim,
    centroids: { rows: CSR_NUM_CELLS, cols: roDim, wordsPerRow: wpr, posU32, negU32, rowScaleQ15 },
    cellBiasQ8,
    cellOffsets,
    cellTokens,
  };
}

test('P3-B CSR Readout: trailer size formula, V=4096 & V=32768 tie-breaks/recalledNext, standalone + ALL 5 Pillars WASM==BigInt & tamper rejections', () => {
  // Exact formula check: 2068 + 64 * roDim + 4 * vocabSize
  assert.equal(csrTrailerBytes(4096, 64), 2068 + 64 * 64 + 4 * 4096);
  assert.equal(csrTrailerBytes(32768, 512), 2068 + 64 * 512 + 4 * 32768);
  assert.equal(csrTrailerBytes(32768, 256), 2068 + 64 * 256 + 4 * 32768);

  // Direct scalar ref check at V=4096 and V=32768 (including tie-breaks & recalledNext +2048 boost)
  for (const vocabSize of [4096, 32768]) {
    const roDim = 128;
    const wpr = roDim / 64;
    const u32PerRow = wpr * 2;
    const csr = buildSyntheticCsrConfig(vocabSize, roDim, 4, 0x1357_2468 ^ vocabSize, true);
    const vPos = new Uint32Array(vocabSize * u32PerRow);
    const vNeg = new Uint32Array(vocabSize * u32PerRow);
    const vScale = new Int16Array(vocabSize);
    const vBias = new Int16Array(vocabSize);
    const roPos = new Uint32Array(3 * u32PerRow);
    const roNeg = new Uint32Array(3 * u32PerRow);
    roPos[0] = 0x55aa_1122;
    roNeg[1] = 0x00ff_0011;
    // Deliberately make all tokens tie at logit 0 -> must pick smallest tok inside selected cells
    const r0 = csrArgmaxVocabRowsInt4Ref(
      csr,
      { rows: vocabSize, cols: roDim, wordsPerRow: wpr, posU32: vPos, negU32: vNeg, rowScaleQ15: vScale },
      vBias,
      roPos,
      roNeg,
      null
    );
    assert.equal(r0.bestLogit, 0);
    // Boost a specific token outside/inside top-K by +2048
    const targetTok = vocabSize - 3;
    const rBoost = csrArgmaxVocabRowsInt4Ref(
      csr,
      { rows: vocabSize, cols: roDim, wordsPerRow: wpr, posU32: vPos, negU32: vNeg, rowScaleQ15: vScale },
      vBias,
      roPos,
      roNeg,
      targetTok
    );
    assert.equal(rBoost.bestTok, targetTok);
    assert.equal(rBoost.bestLogit, 2048);
  }

  // Standalone UORL v10 E8 + V10_FLAG_CSR_READOUT round-trip & WASM==scalar parity
  {
    const base = buildSyntheticV10ModelBytes({ embedTokenizer: true });
    const baseModel = parseUorlV2Model(base.bytes);
    const vSize = baseModel.header.vocabSize;
    const roD = baseModel.header.roDim;
    const csrCfg = buildSyntheticCsrConfig(vSize, roD, 4, 0xaaaa_5555, true);
    baseModel.csrReadout = csrCfg;
    const csrBytes = serializeUorlV10Model(baseModel);
    const mWasm = parseUorlV2Model(csrBytes);
    const mRef = parseUorlV2Model(csrBytes);
    mRef.fullWasmEngine = undefined;
    assert.ok(mWasm.fullWasmEngine, 'Expected fullWasmEngine for standalone CSR model');
    assert.ok((mWasm.v10Ext!.flags & UORL_V10_FLAG_CSR_READOUT) !== 0);
    assert.equal(mWasm.csrReadout!.topKCells, 4);

    // Round-trip re-serialization must be byte-exact
    const rtBytes = serializeUorlV10Model(mRef);
    assert.deepEqual(rtBytes, csrBytes);

    const stW = new UorlV2RuntimeState(mWasm.header);
    const stR = new UorlV2RuntimeState(mRef.header);
    let tokW = 5 % vSize;
    let tokR = 5 % vSize;
    for (let t = 0; t < 24; t++) {
      tokW = forwardStepExactUorlV2(mWasm, stW, tokW, (t & 1) === 1);
      tokR = forwardStepExactUorlV2(mRef, stR, tokR, (t & 1) === 1);
      assert.equal(tokW, tokR, `Standalone CSR mismatch at t=${t}: wasm=${tokW} ref=${tokR}`);
    }

    // Tamper rejections on CSR trailer
    const dv0 = new DataView(csrBytes.buffer, csrBytes.byteOffset, csrBytes.byteLength);
    const bodyEnd = dv0.getUint32(96, true) + dv0.getUint32(104, true);
    const csrStart = bodyEnd - csrTrailerBytes(vSize, roD);
    const wpr = roD / 64;
    const posOff = csrStart + 16;
    const negOff = posOff + CSR_NUM_CELLS * wpr * 8;
    const offsetsOff = csrStart + 16 + 2 * CSR_NUM_CELLS * wpr * 8 + CSR_NUM_CELLS * 2 + CSR_NUM_CELLS * 2;
    const tokensOff = offsetsOff + (CSR_NUM_CELLS + 1) * 4;

    const expectCsrReject = (label: string, mutate: (c: Uint8Array) => void, pat: RegExp) => {
      const copy = new Uint8Array(csrBytes);
      mutate(copy);
      assert.throws(() => parseUorlV2Model(copy), pat, `CSR defect "${label}" was not rejected!`);
    };
    expectCsrReject('bad version', (c) => new DataView(c.buffer).setUint32(csrStart, 2, true), /unsupported version/);
    expectCsrReject('bad numCells', (c) => new DataView(c.buffer).setUint32(csrStart + 4, 128, true), /num_cells/);
    expectCsrReject('bad topKCells', (c) => new DataView(c.buffer).setUint32(csrStart + 8, 17, true), /top_k_cells/);
    expectCsrReject('overlapping pos/neg', (c) => {
      const dv = new DataView(c.buffer);
      dv.setUint32(posOff, 1, true);
      dv.setUint32(negOff, 1, true);
    }, /overlapping/);
    expectCsrReject('offsets[0] != 0', (c) => new DataView(c.buffer).setUint32(offsetsOff, 1, true), /cell_offsets\[0\]/);
    expectCsrReject('non-monotonic offsets', (c) => {
      const dv = new DataView(c.buffer);
      const v0 = dv.getUint32(offsetsOff + 4, true);
      dv.setUint32(offsetsOff + 4, v0 + 10, true);
    }, /non-decreasing/);
    expectCsrReject('offsets[256] != vocab', (c) => new DataView(c.buffer).setUint32(offsetsOff + CSR_NUM_CELLS * 4, vSize + 1, true), /cell_offsets\[256\]/);
    expectCsrReject('duplicate token', (c) => {
      const dv = new DataView(c.buffer);
      dv.setUint32(tokensOff + 4, dv.getUint32(tokensOff, true), true);
    }, /duplicate token/);
    expectCsrReject('out-of-range token', (c) => new DataView(c.buffer).setUint32(tokensOff, vSize, true), />= vocab_size/);
    expectCsrReject('truncated body', (c) => new DataView(c.buffer).setUint32(104, dv0.getUint32(104, true) - 4, true), /body_bytes mismatch|too small|body-to-expert pad/);
  }

  // Direct V=32768 WASM == scalar BigInt CSR test via WasmSimd128FullUorlEngine
  {
    const rng = makeRng(0x3276_8001);
    const base = buildSyntheticV10ModelBytes({ embedTokenizer: true });
    const baseModel = parseUorlV2Model(base.bytes);
    const vocabSize = 32768;
    const roDim = 64;
    baseModel.header.vocabSize = vocabSize;
    baseModel.header.roDim = roDim;
    baseModel.embedQ8 = makeI16(vocabSize * baseModel.header.dModel, 240, rng);
    baseModel.roProj = makeBitPlaneMatrix(roDim, baseModel.header.dModel, rng);
    baseModel.vocabRows = makeBitPlaneMatrix(vocabSize, roDim, rng);
    baseModel.vocabBiasQ8 = makeI16(vocabSize, 120, rng);
    baseModel.csrReadout = buildSyntheticCsrConfig(vocabSize, roDim, 8, 0xfeed_face, false);
    const csrBytes = serializeUorlV10Model(baseModel);
    const mWasm = parseUorlV2Model(csrBytes);
    const mRef = parseUorlV2Model(csrBytes);
    mRef.fullWasmEngine = undefined;
    assert.ok(mWasm.fullWasmEngine);
    const stW = new UorlV2RuntimeState(mWasm.header);
    const stR = new UorlV2RuntimeState(mRef.header);
    let tokW = 11;
    let tokR = 11;
    for (let t = 0; t < 8; t++) {
      tokW = forwardStepExactUorlV2(mWasm, stW, tokW, false);
      tokR = forwardStepExactUorlV2(mRef, stR, tokR, false);
      assert.equal(tokW, tokR, `V=32768 CSR mismatch at t=${t}: wasm=${tokW} ref=${tokR}`);
    }
  }

  // ALL 5 Pillars + CSR_READOUT (Tile4 + MoE 2Ix2I + S3Primary + V11-F mode 10 + CSR)
  {
    const rng = makeRng(0x5a5a_c520);
    const dModel = 64, expertInter = 64, sharedInter = 0, numHeads = 4, numBlocks = 1;
    const numExperts = 240, vocabSize = 4096, roDim = 64, kTiles = 4, shModes = 16;
    const qkDim = numHeads * shModes;
    const upCbI8 = [new Int8Array(kTiles * 16).map((_, i) => ((i * 29) % 121) - 60)];
    const downCbI8 = [new Int8Array(kTiles * 16).map((_, i) => ((i * 19) % 121) - 60)];
    const tile4Codebooks: UorlTile4CodebooksConfig = { version: 1, kTiles, upCbI8, downCbI8 };
    const half = roDim / 2;
    const moe2i2i: UorlMoE2I2IConfig = {
      version: 1, roDim, microInter: expertInter, cBaseQ15: 32768, cDeltaQ15: 16384,
      blocks: [{
        roDim,
        wR1Q12: makeI16(120 * half, 200, rng),
        wR2Q12: makeI16(120 * half, 200, rng),
        b1Q12: new Int32Array(120).map((_, i) => (i * 7) % 11 - 5),
        b2Q12: new Int32Array(120).map((_, i) => (i * 5) % 11 - 5),
      }],
    };
    const s3Primary: UorlS3PrimaryConfig = {
      version: S3_PRIMARY_VERSION, window: S3_PRIMARY_WINDOW, lMax: 8, couplingKQ15: S3_PRIMARY_DEFAULT_COUPLING_K_Q15,
      blocks: [{
        wRotorQ15: makeI16(numHeads * 3 * 16, 4096, rng),
        omegaHeadQ15: makeI16(numHeads, 1024, rng),
        classTableQ10: makeI16(numHeads * S3_PRIMARY_NUM_2I_CLASSES, 512, rng),
        gateS3Q10: makeI16(numHeads, 512, rng),
      }],
    };
    const csrCfg = buildSyntheticCsrConfig(vocabSize, roDim, 4, 0x5555_aaaa, false);
    const gpm = (expertInter * dModel) / UORL_V10_TILE4_GROUP_SIZE;
    const tg = numBlocks * numExperts * 2 * gpm;
    const planes = computeV10ExpertPlaneOffsets(0, tg, UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4);
    const planeI = new Uint8Array(tg * 32);
    const planeQ = new Uint8Array(tg * 2);
    const planeG = new Uint16Array(tg);
    const idv = new DataView(planeI.buffer);
    const qdv = new DataView(planeQ.buffer);
    for (let g = 0; g < tg; g++) {
      if ((g % 3) === 0) {
        let qm = 0;
        for (let s = 0; s < 16; s++) {
          const qt = 1 + ((g + s) % 7);
          const pk = packSlot4x4((g + s) % kTiles, (g * 3 + s) % 24, (g + s * 5) & 15, qt);
          idv.setUint16(g * 32 + s * 2, pk & 0xffff, true);
          qm |= ((qt >> 2) & 1) << s;
        }
        qdv.setUint16(g * 2, qm, true);
        planeG[g] = 100 + (g % 500);
      }
    }
    const tokJson = '{}';
    const tokSha = sha256HexSyncV10(new TextEncoder().encode(tokJson));
    const flags =
      UORL_V10_FLAG_TOKENIZER_EMBEDDED |
      UORL_V10_FLAG_CSR_READOUT |
      UORL_V10_FLAG_MOE_2I2I |
      UORL_V10_FLAG_S3_PRIMARY |
      UORL_V10_FLAG_MEM_MODE |
      (10 << UORL_V10_MEM_MODE_SHIFT);
    const manifestJson = formatCanonicalV10ManifestJson({
      format: 'uorl', version: 10, trained: false, steps: 0, val_nll: 0, val_bpb: 0,
      weight_code: UORL_V10_WEIGHT_CODE_TILE4_NAME, expert_bpw: 1.125, other_tensors: 'uorl-v8-hopf-lut',
      trainer: 'test', trainer_commit: '0000000', run: 'p3b-all5', data: 'synth', tokenizer_sha256: tokSha, created_utc: '2026-12-19T00:00:00Z',
    });
    const all5Bytes = serializeUorlV10Model({
      header: {
        version: UORL_V10_VERSION, numBlocks, dModel, expertInter, sharedInter, numExperts, topK: 2, numHeads,
        vocabSize, csrTopCells: 0, roDim, shModes, trainSteps: 0, valBpb: 0, valBpbX1000: 0,
        parityChecksum: 0n, parityChecksumHex: '0x0000000000000000',
      },
      fileBytes: 0,
      memMode: 10,
      embedQ8: makeI16(vocabSize * dModel, 240, rng),
      blocks: [{
        wConv: makeI16(4 * dModel, 180, rng),
        wRotor: makeI16(4 * dModel, 180, rng),
        wShK: makeI16(qkDim * 25, 160, rng),
        wShQ: makeI16(qkDim * 25, 160, rng),
        wShOut: makeI16(dModel, 160, rng),
        routerBias: makeI16(numExperts, 120, rng),
        wAttnQ: makeBitPlaneMatrix(qkDim, dModel, rng),
        wAttnK: makeBitPlaneMatrix(qkDim, dModel, rng),
        wAttnV: makeBitPlaneMatrix(dModel, dModel, rng),
        wGate: makeBitPlaneMatrix(numExperts, dModel, rng),
        sharedUp: makeBitPlaneMatrix(sharedInter, dModel, rng),
        sharedDown: makeBitPlaneMatrix(dModel, sharedInter, rng),
        expertsUp: [],
        expertsDown: [],
      }],
      cellCentroids: { rows: 0, cols: dModel, wordsPerRow: 1, posU32: new Uint32Array(0), negU32: new Uint32Array(0), rowScaleQ15: new Int16Array(0) },
      roProj: makeBitPlaneMatrix(roDim, dModel, rng),
      vocabRows: makeBitPlaneMatrix(vocabSize, roDim, rng),
      cellBiasQ8: new Int16Array(0),
      vocabBiasQ8: makeI16(vocabSize, 120, rng),
      v10Ext: {
        extBytes: 64, weightCode: UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4, groupSize: UORL_V10_TILE4_GROUP_SIZE,
        gscaleShift: 17, flags, trained: false, tokenizerEmbedded: true, csrReadout: true, moe2i2i: true,
        s3Primary: true, stage3b: false, memMode: 10, valNllX10000: 0, manifestBytes: manifestJson.length,
        tokenizerBytes: tokJson.length, bodyOffset: 4096, bodyBytes: 0, expertOffset: 0, expertBytes: planes.expertBytes,
      },
      v10Manifest: JSON.parse(manifestJson) as UorlV10Manifest,
      v10ManifestJson: manifestJson,
      v10EmbeddedTokenizerJson: tokJson,
      v10Experts: {
        weightCode: UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4, numBlocks, numExperts, dModel, expertInter,
        groupsPerMatrix: gpm, totalGroups: tg, planeI, planeQ, planeG,
        padItoQ: planes.padItoQ, padQtoG: planes.padQtoG, expertBytes: planes.expertBytes,
      },
      tile4Codebooks,
      moe2i2i,
      s3Primary,
      csrReadout: csrCfg,
    });

    const mWasm = parseUorlV2Model(all5Bytes);
    const mRef = parseUorlV2Model(all5Bytes);
    mRef.fullWasmEngine = undefined;
    assert.ok(mWasm.fullWasmEngine);
    assert.ok(mWasm.csrReadout && mWasm.moe2i2i && mWasm.s3Primary && mWasm.tile4Codebooks);
    const stW = new UorlV2RuntimeState(mWasm.header);
    const stR = new UorlV2RuntimeState(mRef.header);
    let tokW = 3, tokR = 3;
    for (let t = 0; t < 24; t++) {
      tokW = forwardStepExactUorlV2(mWasm, stW, tokW, (t & 1) === 1);
      tokR = forwardStepExactUorlV2(mRef, stR, tokR, (t & 1) === 1);
      assert.equal(tokW, tokR, `All-5-Pillars+CSR mismatch at t=${t}: wasm=${tokW} ref=${tokR}`);
      assert.deepEqual(stW.carrier, stR.carrier, `Carrier mismatch at t=${t}`);
    }
  }
});

// ============================================================================
// PHASE 3 / P3-C: MTP DRAFT HEADS & BIT-EXACT SPECULATIVE VERIFIER
// ============================================================================

function buildSyntheticMtpConfig(
  numHeads: number,
  roDim: number,
  dModel: number,
  seed: number
): UorlMtpConfig {
  const rng = makeRng(seed);
  const proj = Array.from({ length: numHeads }, () => makeBitPlaneMatrix(roDim, dModel, rng));
  return { version: MTP_VERSION, numHeads, roDim, dModel, proj };
}

test('P3-C MTP: trailer formula, standalone + ALL 5 Pillars+CSR+MTP round-trip, WASM==BigInt draft parity, speculative==autoregressive 32-tok & tamper rejections', () => {
  // Formula check: 16 + numHeads * (2 * roDim * (dModel / 64) * 8 + roDim * 2)
  assert.equal(mtpTrailerBytes(1, 64, 64), 16 + 1 * (2 * 64 * 1 * 8 + 128));
  assert.equal(mtpTrailerBytes(3, 512, 512), 16 + 3 * (2 * 512 * 8 * 8 + 1024));

  // Standalone UORL v10 + MTP (full vocab readout, K=3 heads)
  {
    const base = buildSyntheticV10ModelBytes({ embedTokenizer: true });
    const baseModel = parseUorlV2Model(base.bytes);
    const { roDim, dModel, vocabSize } = baseModel.header;
    baseModel.mtp = buildSyntheticMtpConfig(3, roDim, dModel, 0x33cc_11aa);
    const mtpBytes = serializeUorlV10Model(baseModel);
    const mWasm = parseUorlV2Model(mtpBytes);
    const mRef = parseUorlV2Model(mtpBytes);
    mRef.fullWasmEngine = undefined;
    assert.ok(mWasm.fullWasmEngine);
    assert.ok((mWasm.v10Ext!.flags & UORL_V10_FLAG_MTP) !== 0);
    assert.equal(mWasm.mtp!.numHeads, 3);
    assert.deepEqual(serializeUorlV10Model(mRef), mtpBytes);

    // Compare MTP draft tokens WASM == scalar BigInt over 32 tokens
    const stW = new UorlV2RuntimeState(mWasm.header);
    const stR = new UorlV2RuntimeState(mRef.header);
    let tok = 2 % vocabSize;
    for (let t = 0; t < 32; t++) {
      const pW = forwardStepExactUorlV2(mWasm, stW, tok, false);
      const pR = forwardStepExactUorlV2(mRef, stR, tok, false);
      assert.equal(pW, pR, `MTP primary mismatch at t=${t}`);
      const dW = mWasm.fullWasmEngine!.draftMtpFromCurrentState();
      const dR = mtpDraftTokensRef(mRef.mtp!, stR.actPos, stR.actNeg, mRef.vocabRows, mRef.vocabBiasQ8, mRef.csrReadout);
      assert.deepEqual(dW, dR, `MTP drafts mismatch at t=${t}: wasm=${dW} ref=${dR}`);
      tok = pW;
    }

    // Speculative decode MUST equal sequential autoregressive decode token-for-token
    const stAr = new UorlV2RuntimeState(mWasm.header);
    const arToks: number[] = [];
    let cur = 3 % vocabSize;
    for (let t = 0; t < 32; t++) {
      cur = mWasm.fullWasmEngine!.forwardStep(stAr, cur);
      arToks.push(cur);
    }
    const stSp = new UorlV2RuntimeState(mWasm.header);
    const sp = mWasm.fullWasmEngine!.speculativeGenerateExact(stSp, 3 % vocabSize, 32);
    assert.deepEqual(sp.tokens, arToks, 'Standalone speculative decode diverged from autoregressive!');

    // Tamper rejections
    const dv0 = new DataView(mtpBytes.buffer, mtpBytes.byteOffset, mtpBytes.byteLength);
    const bodyEnd = dv0.getUint32(96, true) + dv0.getUint32(104, true);
    const mtpStart = bodyEnd - mtpTrailerBytes(3, roDim, dModel);
    const expectMtpReject = (label: string, mutate: (c: Uint8Array) => void, pat: RegExp) => {
      const copy = new Uint8Array(mtpBytes);
      mutate(copy);
      assert.throws(() => parseUorlV2Model(copy), pat, `MTP defect "${label}" was not rejected!`);
    };
    expectMtpReject('bad version', (c) => new DataView(c.buffer).setUint32(mtpStart, 2, true), /unsupported version/);
    expectMtpReject('numHeads=0', (c) => new DataView(c.buffer).setUint32(mtpStart + 4, 0, true), /num_heads/);
    expectMtpReject('numHeads=5', (c) => new DataView(c.buffer).setUint32(mtpStart + 4, 5, true), /num_heads/);
    expectMtpReject('bad roDim', (c) => new DataView(c.buffer).setUint32(mtpStart + 8, roDim + 64, true), /ro_dim/);
    expectMtpReject('bad dModel', (c) => new DataView(c.buffer).setUint32(mtpStart + 12, dModel + 64, true), /d_model/);
    expectMtpReject('overlapping pos/neg', (c) => {
      const dv = new DataView(c.buffer);
      const wpr = dModel / 64;
      dv.setUint32(mtpStart + 16, 1, true);
      dv.setUint32(mtpStart + 16 + roDim * wpr * 8, 1, true);
    }, /overlapping/);
    expectMtpReject('truncated trailer', (c) => new DataView(c.buffer).setUint32(104, dv0.getUint32(104, true) - 4, true), /truncated|mismatch|body-to-expert pad/);
  }

  // ALL 5 Pillars + CSR_READOUT + MTP joint round-trip, WASM==BigInt drafts & speculative==autoregressive
  {
    const rng = makeRng(0x7a7a_0003);
    const dModel = 64, expertInter = 64, sharedInter = 0, numHeads = 4, numBlocks = 1;
    const numExperts = 240, vocabSize = 4096, roDim = 64, kTiles = 4, shModes = 16;
    const qkDim = numHeads * shModes;
    const upCbI8 = [new Int8Array(kTiles * 16).map((_, i) => ((i * 29) % 121) - 60)];
    const downCbI8 = [new Int8Array(kTiles * 16).map((_, i) => ((i * 19) % 121) - 60)];
    const tile4Codebooks: UorlTile4CodebooksConfig = { version: 1, kTiles, upCbI8, downCbI8 };
    const half = roDim / 2;
    const moe2i2i: UorlMoE2I2IConfig = {
      version: 1, roDim, microInter: expertInter, cBaseQ15: 32768, cDeltaQ15: 16384,
      blocks: [{
        roDim,
        wR1Q12: makeI16(120 * half, 200, rng),
        wR2Q12: makeI16(120 * half, 200, rng),
        b1Q12: new Int32Array(120).map((_, i) => (i * 7) % 11 - 5),
        b2Q12: new Int32Array(120).map((_, i) => (i * 5) % 11 - 5),
      }],
    };
    const s3Primary: UorlS3PrimaryConfig = {
      version: S3_PRIMARY_VERSION, window: S3_PRIMARY_WINDOW, lMax: 8, couplingKQ15: S3_PRIMARY_DEFAULT_COUPLING_K_Q15,
      blocks: [{
        wRotorQ15: makeI16(numHeads * 3 * 16, 4096, rng),
        omegaHeadQ15: makeI16(numHeads, 1024, rng),
        classTableQ10: makeI16(numHeads * S3_PRIMARY_NUM_2I_CLASSES, 512, rng),
        gateS3Q10: makeI16(numHeads, 512, rng),
      }],
    };
    const csrCfg = buildSyntheticCsrConfig(vocabSize, roDim, 4, 0x5555_aaaa, false);
    const mtpCfg = buildSyntheticMtpConfig(2, roDim, dModel, 0xdead_c0de);
    const gpm = (expertInter * dModel) / UORL_V10_TILE4_GROUP_SIZE;
    const tg = numBlocks * numExperts * 2 * gpm;
    const planes = computeV10ExpertPlaneOffsets(0, tg, UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4);
    const planeI = new Uint8Array(tg * 32);
    const planeQ = new Uint8Array(tg * 2);
    const planeG = new Uint16Array(tg);
    const idv = new DataView(planeI.buffer);
    const qdv = new DataView(planeQ.buffer);
    for (let g = 0; g < tg; g++) {
      if ((g % 3) === 0) {
        let qm = 0;
        for (let s = 0; s < 16; s++) {
          const qt = 1 + ((g + s) % 7);
          const pk = packSlot4x4((g + s) % kTiles, (g * 3 + s) % 24, (g + s * 5) & 15, qt);
          idv.setUint16(g * 32 + s * 2, pk & 0xffff, true);
          qm |= ((qt >> 2) & 1) << s;
        }
        qdv.setUint16(g * 2, qm, true);
        planeG[g] = 100 + (g % 500);
      }
    }
    const tokJson = '{}';
    const tokSha = sha256HexSyncV10(new TextEncoder().encode(tokJson));
    const flags =
      UORL_V10_FLAG_TOKENIZER_EMBEDDED |
      UORL_V10_FLAG_MTP |
      UORL_V10_FLAG_CSR_READOUT |
      UORL_V10_FLAG_MOE_2I2I |
      UORL_V10_FLAG_S3_PRIMARY |
      UORL_V10_FLAG_MEM_MODE |
      (10 << UORL_V10_MEM_MODE_SHIFT);
    const manifestJson = formatCanonicalV10ManifestJson({
      format: 'uorl', version: 10, trained: false, steps: 0, val_nll: 0, val_bpb: 0,
      weight_code: UORL_V10_WEIGHT_CODE_TILE4_NAME, expert_bpw: 1.125, other_tensors: 'uorl-v8-hopf-lut',
      trainer: 'test', trainer_commit: '0000000', run: 'p3c-all5-mtp', data: 'synth', tokenizer_sha256: tokSha, created_utc: '2026-12-19T00:00:00Z',
    });
    const fullBytes = serializeUorlV10Model({
      header: {
        version: UORL_V10_VERSION, numBlocks, dModel, expertInter, sharedInter, numExperts, topK: 2, numHeads,
        vocabSize, csrTopCells: 0, roDim, shModes, trainSteps: 0, valBpb: 0, valBpbX1000: 0,
        parityChecksum: 0n, parityChecksumHex: '0x0000000000000000',
      },
      fileBytes: 0,
      memMode: 10,
      embedQ8: makeI16(vocabSize * dModel, 240, rng),
      blocks: [{
        wConv: makeI16(4 * dModel, 180, rng),
        wRotor: makeI16(4 * dModel, 180, rng),
        wShK: makeI16(qkDim * 25, 160, rng),
        wShQ: makeI16(qkDim * 25, 160, rng),
        wShOut: makeI16(dModel, 160, rng),
        routerBias: makeI16(numExperts, 120, rng),
        wAttnQ: makeBitPlaneMatrix(qkDim, dModel, rng),
        wAttnK: makeBitPlaneMatrix(qkDim, dModel, rng),
        wAttnV: makeBitPlaneMatrix(dModel, dModel, rng),
        wGate: makeBitPlaneMatrix(numExperts, dModel, rng),
        sharedUp: makeBitPlaneMatrix(sharedInter, dModel, rng),
        sharedDown: makeBitPlaneMatrix(dModel, sharedInter, rng),
        expertsUp: [],
        expertsDown: [],
      }],
      cellCentroids: { rows: 0, cols: dModel, wordsPerRow: 1, posU32: new Uint32Array(0), negU32: new Uint32Array(0), rowScaleQ15: new Int16Array(0) },
      roProj: makeBitPlaneMatrix(roDim, dModel, rng),
      vocabRows: makeBitPlaneMatrix(vocabSize, roDim, rng),
      cellBiasQ8: new Int16Array(0),
      vocabBiasQ8: makeI16(vocabSize, 120, rng),
      v10Ext: {
        extBytes: 64, weightCode: UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4, groupSize: UORL_V10_TILE4_GROUP_SIZE,
        gscaleShift: 17, flags, trained: false, tokenizerEmbedded: true, mtp: true, csrReadout: true, moe2i2i: true,
        s3Primary: true, stage3b: false, memMode: 10, valNllX10000: 0, manifestBytes: manifestJson.length,
        tokenizerBytes: tokJson.length, bodyOffset: 4096, bodyBytes: 0, expertOffset: 0, expertBytes: planes.expertBytes,
      },
      v10Manifest: JSON.parse(manifestJson) as UorlV10Manifest,
      v10ManifestJson: manifestJson,
      v10EmbeddedTokenizerJson: tokJson,
      v10Experts: {
        weightCode: UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4, numBlocks, numExperts, dModel, expertInter,
        groupsPerMatrix: gpm, totalGroups: tg, planeI, planeQ, planeG,
        padItoQ: planes.padItoQ, padQtoG: planes.padQtoG, expertBytes: planes.expertBytes,
      },
      tile4Codebooks,
      moe2i2i,
      s3Primary,
      csrReadout: csrCfg,
      mtp: mtpCfg,
    });

    const mWasm = parseUorlV2Model(fullBytes);
    const mRef = parseUorlV2Model(fullBytes);
    mRef.fullWasmEngine = undefined;
    assert.ok(mWasm.fullWasmEngine && mWasm.mtp && mWasm.csrReadout && mWasm.moe2i2i && mWasm.s3Primary);
    assert.deepEqual(serializeUorlV10Model(mRef), fullBytes);

    const stW = new UorlV2RuntimeState(mWasm.header);
    const stR = new UorlV2RuntimeState(mRef.header);
    let tok = 5;
    for (let t = 0; t < 24; t++) {
      const pW = forwardStepExactUorlV2(mWasm, stW, tok, false);
      const pR = forwardStepExactUorlV2(mRef, stR, tok, false);
      assert.equal(pW, pR, `All5+CSR+MTP primary mismatch at t=${t}`);
      const dW = mWasm.fullWasmEngine!.draftMtpFromCurrentState();
      const dR = mtpDraftTokensRef(mRef.mtp!, stR.actPos, stR.actNeg, mRef.vocabRows, mRef.vocabBiasQ8, mRef.csrReadout);
      assert.deepEqual(dW, dR, `All5+CSR+MTP drafts mismatch at t=${t}: wasm=${dW} ref=${dR}`);
      tok = pW;
    }

    // Speculative == autoregressive exact over 32 tokens with CSR+MTP
    const stAr = new UorlV2RuntimeState(mWasm.header);
    const arToks: number[] = [];
    let cur = 7;
    for (let t = 0; t < 32; t++) {
      cur = mWasm.fullWasmEngine!.forwardStep(stAr, cur);
      arToks.push(cur);
    }
    const stSp = new UorlV2RuntimeState(mWasm.header);
    const sp = mWasm.fullWasmEngine!.speculativeGenerateExact(stSp, 7, 32);
    assert.deepEqual(sp.tokens, arToks, 'All5+CSR+MTP speculative decode diverged from autoregressive!');
  }
});

test('P4-D WASM SIMD128: penalized CSR fast path, in-WASM greedyDecodeExact, and B=4 S3Primary wraparound rollback', () => {
  // 1. All 5 Pillars + CSR + MTP across t=0..80 (crosses S^3 Primary W=64 ring wraparound!)
  //    Checks:
  //    - greedyDecodeExact == forwardStep == scalar BigInt (token-for-token + final carrier)
  //    - speculativeGenerateExact (with speculativeBatch4Active == true!) == forwardStep
  //      token-for-token + final carrier + s3States + s3PrimaryStates ring buffer!
  //    - forwardStepWithRepPenaltyUorlV2 with CSR active == scalar BigInt CSR rep penalty!
  const rng = makeRng(0x9b9b_1234);
  const dModel = 64, expertInter = 64, sharedInter = 64, numHeads = 4, numBlocks = 2;
  const numExperts = 240, vocabSize = 512, roDim = 64, kTiles = 4, shModes = 16;
  const qkDim = numHeads * shModes;
  const upCbI8 = Array.from({ length: numBlocks }, (_, b) =>
    new Int8Array(kTiles * 16).map((_, i) => (((i * 29 + b * 17) % 121) - 60))
  );
  const downCbI8 = Array.from({ length: numBlocks }, (_, b) =>
    new Int8Array(kTiles * 16).map((_, i) => (((i * 19 + b * 13) % 121) - 60))
  );
  const tile4Codebooks: UorlTile4CodebooksConfig = { version: 1, kTiles, upCbI8, downCbI8 };
  const half = roDim / 2;
  const moe2i2i: UorlMoE2I2IConfig = {
    version: 1, roDim, microInter: expertInter, cBaseQ15: 32768, cDeltaQ15: 16384,
    blocks: Array.from({ length: numBlocks }, () => ({
      roDim,
      wR1Q12: makeI16(120 * half, 200, rng),
      wR2Q12: makeI16(120 * half, 200, rng),
      b1Q12: new Int32Array(120).map((_, i) => ((i * 7) % 11) - 5),
      b2Q12: new Int32Array(120).map((_, i) => ((i * 5) % 11) - 5),
    })),
  };
  const s3Primary: UorlS3PrimaryConfig = {
    version: S3_PRIMARY_VERSION, window: S3_PRIMARY_WINDOW, lMax: 8, couplingKQ15: S3_PRIMARY_DEFAULT_COUPLING_K_Q15,
    blocks: Array.from({ length: numBlocks }, () => ({
      wRotorQ15: makeI16(numHeads * 3 * 16, 4096, rng),
      omegaHeadQ15: makeI16(numHeads, 1024, rng),
      classTableQ10: makeI16(numHeads * S3_PRIMARY_NUM_2I_CLASSES, 512, rng),
      gateS3Q10: makeI16(numHeads, 512, rng),
    })),
  };
  const csrCfg = buildSyntheticCsrConfig(vocabSize, roDim, 4, 0x4242_abcd, false);
  const mtpCfg = buildSyntheticMtpConfig(3, roDim, dModel, 0xcafe_babe);
  const gpm = (expertInter * dModel) / UORL_V10_TILE4_GROUP_SIZE;
  const tg = numBlocks * numExperts * 2 * gpm;
  const planes = computeV10ExpertPlaneOffsets(0, tg, UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4);
  const planeI = new Uint8Array(tg * 32);
  const planeQ = new Uint8Array(tg * 2);
  const planeG = new Uint16Array(tg);
  const idv = new DataView(planeI.buffer);
  const qdv = new DataView(planeQ.buffer);
  for (let g = 0; g < tg; g++) {
    if ((g % 3) === 0) {
      let qm = 0;
      for (let s = 0; s < 16; s++) {
        const qt = 1 + ((g + s) % 7);
        const pk = packSlot4x4((g + s) % kTiles, (g * 3 + s) % 24, (g + s * 5) & 15, qt);
        idv.setUint16(g * 32 + s * 2, pk & 0xffff, true);
        qm |= ((qt >> 2) & 1) << s;
      }
      qdv.setUint16(g * 2, qm, true);
      planeG[g] = 100 + (g % 500);
    }
  }
  const tokJson = '{}';
  const tokSha = sha256HexSyncV10(new TextEncoder().encode(tokJson));
  const flags =
    UORL_V10_FLAG_TOKENIZER_EMBEDDED |
    UORL_V10_FLAG_MTP |
    UORL_V10_FLAG_CSR_READOUT |
    UORL_V10_FLAG_MOE_2I2I |
    UORL_V10_FLAG_S3_PRIMARY |
    UORL_V10_FLAG_MEM_MODE |
    (10 << UORL_V10_MEM_MODE_SHIFT);
  const manifestJson = formatCanonicalV10ManifestJson({
    format: 'uorl', version: 10, trained: false, steps: 0, val_nll: 0, val_bpb: 0,
    weight_code: UORL_V10_WEIGHT_CODE_TILE4_NAME, expert_bpw: 1.125, other_tensors: 'uorl-v8-hopf-lut',
    trainer: 'test', trainer_commit: '0000000', run: 'p4d-simd-b4', data: 'synth', tokenizer_sha256: tokSha, created_utc: '2026-12-19T00:00:00Z',
  });
  const fullBytes = serializeUorlV10Model({
    header: {
      version: UORL_V10_VERSION, numBlocks, dModel, expertInter, sharedInter, numExperts, topK: 2, numHeads,
      vocabSize, csrTopCells: 0, roDim, shModes, trainSteps: 0, valBpb: 0, valBpbX1000: 0,
      parityChecksum: 0n, parityChecksumHex: '0x0000000000000000',
    },
    fileBytes: 0,
    memMode: 10,
    embedQ8: makeI16(vocabSize * dModel, 240, rng),
    blocks: Array.from({ length: numBlocks }, () => ({
      wConv: makeI16(4 * dModel, 180, rng),
      wRotor: makeI16(4 * dModel, 180, rng),
      wShK: makeI16(qkDim * 25, 160, rng),
      wShQ: makeI16(qkDim * 25, 160, rng),
      wShOut: makeI16(dModel, 160, rng),
      routerBias: makeI16(numExperts, 120, rng),
      wAttnQ: makeBitPlaneMatrix(qkDim, dModel, rng),
      wAttnK: makeBitPlaneMatrix(qkDim, dModel, rng),
      wAttnV: makeBitPlaneMatrix(dModel, dModel, rng),
      wGate: makeBitPlaneMatrix(numExperts, dModel, rng),
      sharedUp: makeBitPlaneMatrix(sharedInter, dModel, rng),
      sharedDown: makeBitPlaneMatrix(dModel, sharedInter, rng),
      expertsUp: [],
      expertsDown: [],
    })),
    cellCentroids: { rows: 0, cols: dModel, wordsPerRow: 1, posU32: new Uint32Array(0), negU32: new Uint32Array(0), rowScaleQ15: new Int16Array(0) },
    roProj: makeBitPlaneMatrix(roDim, dModel, rng),
    vocabRows: makeBitPlaneMatrix(vocabSize, roDim, rng),
    cellBiasQ8: new Int16Array(0),
    vocabBiasQ8: makeI16(vocabSize, 120, rng),
    v10Ext: {
      extBytes: 64, weightCode: UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4, groupSize: UORL_V10_TILE4_GROUP_SIZE,
      gscaleShift: 17, flags, trained: false, tokenizerEmbedded: true, mtp: true, csrReadout: true, moe2i2i: true,
      s3Primary: true, stage3b: false, memMode: 10, valNllX10000: 0, manifestBytes: manifestJson.length,
      tokenizerBytes: tokJson.length, bodyOffset: 4096, bodyBytes: 0, expertOffset: 0, expertBytes: planes.expertBytes,
    },
    v10Manifest: JSON.parse(manifestJson) as UorlV10Manifest,
    v10ManifestJson: manifestJson,
    v10EmbeddedTokenizerJson: tokJson,
    v10Experts: {
      weightCode: UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4, numBlocks, numExperts, dModel, expertInter,
      groupsPerMatrix: gpm, totalGroups: tg, planeI, planeQ, planeG,
      padItoQ: planes.padItoQ, padQtoG: planes.padQtoG, expertBytes: planes.expertBytes,
    },
    tile4Codebooks,
    moe2i2i,
    s3Primary,
    csrReadout: csrCfg,
    mtp: mtpCfg,
  });

  const mWasm = parseUorlV2Model(fullBytes);
  const mRef = parseUorlV2Model(fullBytes);
  mRef.fullWasmEngine = undefined;
  const eng = mWasm.fullWasmEngine!;
  assert.ok(eng.speculativeBatch4Active, 'B=4 batch verification must be enabled for All5+CSR+MTP!');

  const dHead = dModel / numHeads;
  const attachS3pStates = (st: UorlV2RuntimeState) => {
    st.s3PrimaryStates = Array.from({ length: numBlocks }, () => createS3PrimaryBlockState(numHeads, dHead));
    return st;
  };

  // 1a. greedyDecodeExact == sequential forwardStep == scalar BigInt over 80 tokens (crosses W=64 wrap!)
  const stSeq = attachS3pStates(new UorlV2RuntimeState(mWasm.header));
  const seqToks: number[] = [];
  let cur = 11;
  for (let t = 0; t < 80; t++) {
    cur = eng.forwardStep(stSeq, cur);
    seqToks.push(cur);
  }
  eng.flushState(stSeq);

  const stGrd = attachS3pStates(new UorlV2RuntimeState(mWasm.header));
  const grdToks = eng.greedyDecodeExact(stGrd, 11, 80);
  eng.flushState(stGrd);
  assert.deepEqual(grdToks, seqToks, 'greedyDecodeExact diverged from forwardStep!');
  assert.deepEqual(stGrd.carrier, stSeq.carrier);

  // 1b. Default fast in-WASM sequential speculativeGenerateExact == sequential forwardStep
  const stSpSeq = attachS3pStates(new UorlV2RuntimeState(mWasm.header));
  const spSeq = eng.speculativeGenerateExact(stSpSeq, 11, 80);
  eng.flushState(stSpSeq);
  assert.deepEqual(spSeq.tokens, seqToks, 'default sequential speculativeGenerateExact diverged across W=64 wraparound!');
  assert.deepEqual(stSpSeq.carrier, stSeq.carrier, 'carrier mismatch after default speculativeGenerateExact!');

  // 1c. Opt-in B=4 weight-reuse speculativeGenerateExact ({ preferBatch4: true }) + O(1) S3Primary ring rollback
  const stSp = attachS3pStates(new UorlV2RuntimeState(mWasm.header));
  const sp = eng.speculativeGenerateExact(stSp, 11, 80, { preferBatch4: true });
  eng.flushState(stSp);
  assert.deepEqual(sp.tokens, seqToks, 'B=4 speculativeGenerateExact diverged across W=64 wraparound!');
  assert.deepEqual(sp.accepted, spSeq.accepted);
  assert.deepEqual(sp.totalDrafted, spSeq.totalDrafted);
  assert.deepEqual(stSp.carrier, stSeq.carrier, 'carrier mismatch after B=4 rollback!');
  for (let b = 0; b < numBlocks; b++) {
    assert.deepEqual(stSp.s3States[b], stSeq.s3States[b], `s3States[${b}] mismatch after B=4 rollback!`);
    assert.deepEqual(stSp.s3PrimaryStates![b].chunkPrefix, stSeq.s3PrimaryStates![b].chunkPrefix);
    assert.deepEqual(stSp.s3PrimaryStates![b].qLocal, stSeq.s3PrimaryStates![b].qLocal);
    assert.deepEqual(stSp.s3PrimaryStates![b].histKIdx, stSeq.s3PrimaryStates![b].histKIdx);
    assert.deepEqual(stSp.s3PrimaryStates![b].histKGain, stSeq.s3PrimaryStates![b].histKGain);
    assert.deepEqual(stSp.s3PrimaryStates![b].histVQ8, stSeq.s3PrimaryStates![b].histVQ8);
    assert.equal(stSp.s3PrimaryStates![b].tokPos, 80);
    assert.equal(stSeq.s3PrimaryStates![b].tokPos, 80);
  }

  // 1d. Penalized CSR fast path: WASM == scalar BigInt over 32 tokens with repetition penalty!
  const stPW = new UorlV2RuntimeState(mWasm.header);
  const stPR = new UorlV2RuntimeState(mRef.header);
  const winW: number[] = [];
  const winR: number[] = [];
  let pW = 5, pR = 5;
  for (let t = 0; t < 32; t++) {
    pW = forwardStepWithRepPenaltyUorlV2(mWasm, stPW, pW, true, winW, 96, false);
    pR = forwardStepWithRepPenaltyUorlV2(mRef, stPR, pR, true, winR, 96, true);
    assert.equal(pW, pR, `Penalized CSR WASM != scalar at t=${t}`);
    winW.push(pW);
    winR.push(pR);
    if (winW.length > 16) winW.shift();
    if (winR.length > 16) winR.shift();
  }
});

test('Direct readout (UORL_V10_FLAG_DIRECT_READOUT): round-trips, rejects roDim != dModel, and WASM SIMD128 === JS scalar (single + MTP batch4)', () => {
  const base = buildSyntheticV10ModelBytes({ embedTokenizer: true });
  const srcBytes = base.bytes;
  const parsedBase = parseUorlV2Model(srcBytes, { mountWasmSimd: false });
  assert.equal(parsedBase.header.roDim, parsedBase.header.dModel);

  // Build a direct-readout variant (omits roProj) via serializeUorlV10Model
  const directSrc = {
    ...parsedBase,
    directReadout: true,
    roProj: {
      rows: 0,
      cols: parsedBase.header.dModel,
      wordsPerRow: Math.ceil(parsedBase.header.dModel / 64),
      posU32: new Uint32Array(0),
      negU32: new Uint32Array(0),
      rowScaleQ15: new Int16Array(0),
    },
  };
  const directBytes = serializeUorlV10Model(directSrc);
  const roProjBytes =
    parsedBase.header.roDim *
    (2 * Math.ceil(parsedBase.header.dModel / 64) * 8 + 2);
  const mWasm = parseUorlV2Model(directBytes, { mountWasmSimd: true });
  const mRef = parseUorlV2Model(directBytes, { mountWasmSimd: false });
  assert.equal(parsedBase.v10Ext!.bodyBytes - mWasm.v10Ext!.bodyBytes, roProjBytes);
  assert.equal(mWasm.directReadout, true);
  assert.equal(mWasm.v10Ext?.directReadout, true);
  assert.notEqual((mWasm.v10Ext?.flags ?? 0) & UORL_V10_FLAG_DIRECT_READOUT, 0);
  assert.equal(mWasm.roProj.rows, 0);
  assert.ok(mWasm.fullWasmEngine, 'directReadout model must mount fullWasmEngine');

  // Verify rejection when roDim != dModel with UORL_V10_FLAG_DIRECT_READOUT set
  const badBytes = directBytes.slice();
  const badDv = new DataView(badBytes.buffer, badBytes.byteOffset, badBytes.byteLength);
  badDv.setUint32(36, 32, true); // ro_dim = 32 != d_model = 64
  assert.throws(() => parseUorlV2Model(badBytes, { mountWasmSimd: false }), /direct_readout/i);

  // Single-token WASM SIMD128 === JS scalar BigInt parity
  const stW = new UorlV2RuntimeState(mWasm.header);
  const stR = new UorlV2RuntimeState(mRef.header);
  let tW = 3;
  let tR = 3;
  const refToks: number[] = [];
  for (let i = 0; i < 20; i++) {
    tW = forwardStepExactUorlV2(mWasm, stW, tW, i < 10, false);
    tR = forwardStepExactUorlV2(mRef, stR, tR, i < 10, true);
    assert.equal(tW, tR, `directReadout single-step mismatch at i=${i}`);
    refToks.push(tR);
  }
  assert.deepEqual(Array.from(stW.carrier), Array.from(stR.carrier));

  // Verify with MTP + batch4 (FN_FORWARD_BATCH4 directReadout branch!)
  const d = parsedBase.header.dModel;
  const ro = parsedBase.header.roDim;
  const directMtpBytes = serializeUorlV10Model({
    ...directSrc,
    mtp: {
      version: MTP_VERSION,
      numHeads: 3,
      roDim: ro,
      dModel: d,
      proj: [0, 1, 2].map(() => ({
        rows: ro,
        cols: d,
        wordsPerRow: Math.ceil(d / 64),
        posU32: parsedBase.roProj.posU32.slice(),
        negU32: parsedBase.roProj.negU32.slice(),
        rowScaleQ15: parsedBase.roProj.rowScaleQ15.slice(),
      })),
    },
  });
  const mMtpW = parseUorlV2Model(directMtpBytes, { mountWasmSimd: true });
  const mMtpR = parseUorlV2Model(directMtpBytes, { mountWasmSimd: false });
  const stSeq = new UorlV2RuntimeState(mMtpR.header);
  let cur = 3;
  const seqToks: number[] = [];
  for (let i = 0; i < 20; i++) {
    cur = forwardStepExactUorlV2(mMtpR, stSeq, cur, true, true);
    seqToks.push(cur);
  }
  const stSp = new UorlV2RuntimeState(mMtpW.header);
  const sp = mMtpW.fullWasmEngine!.speculativeGenerateExact(stSp, 3, 20, { preferBatch4: true });
  mMtpW.fullWasmEngine!.flushState(stSp);
  assert.deepEqual(sp.tokens, seqToks, 'directReadout MTP batch4 != scalar BigInt!');
  assert.deepEqual(Array.from(stSp.carrier), Array.from(stSeq.carrier));
});

test('UORL v10 Engram round-trips bit-exact and runs deterministic forward steps', () => {
  const bytes = buildSyntheticV10ModelBytes({ embedTokenizer: true }).bytes;
  const parsed = parseUorlV2Model(bytes, { mountWasmSimd: false });
  const d = parsed.header.dModel;
  const wprK = Math.ceil(d / 64);
  const primes = new Uint32Array([11, 13, 17, 19]);
  const totalRows = 11 + 13 + 17 + 19;
  const wkPos = new Uint32Array(256 * wprK * 2);
  const wkNeg = new Uint32Array(256 * wprK * 2);
  const wkSc = new Int16Array(256);
  for (let r = 0; r < 256; r++) {
    wkSc[r] = 192 + (r % 64);
    wkPos[r * wprK * 2] = 0x55555555 >>> 0;
    wkNeg[r * wprK * 2] = 0x0a0a0a0a >>> 0;
  }
  const wvPos = new Uint32Array(d * 8);
  const wvNeg = new Uint32Array(d * 8);
  const wvSc = new Int16Array(d);
  for (let r = 0; r < d; r++) {
    wvSc[r] = 1024 + (r % 64);
    wvPos[r * 8] = 0x55555555 >>> 0;
    wvPos[r * 8 + 1] = 0x55555555 >>> 0;
    wvNeg[r * 8 + 2] = 0x00000001 >>> 0;
  }
  const tablesI8 = new Int8Array(totalRows * 64);
  for (let i = 0; i < tablesI8.length; i++) tablesI8[i] = ((i * 23 + 7) % 127) - 63;

  const engBytes = serializeUorlV10Model({
    ...parsed,
    engram: {
      version: 1,
      dModel: d,
      sites: [
        {
          afterBlock: 0,
          gateBiasQ8: 256,
          primes,
          wK: { rows: 256, cols: d, wordsPerRow: wprK, posU32: wkPos, negU32: wkNeg, rowScaleQ15: wkSc },
          wV: { rows: d, cols: 256, wordsPerRow: 4, posU32: wvPos, negU32: wvNeg, rowScaleQ15: wvSc },
          tablesI8,
        },
      ],
    },
  });
  const m1 = parseUorlV2Model(engBytes, { mountWasmSimd: true });
  const m2 = parseUorlV2Model(engBytes, { mountWasmSimd: false });
  assert.ok(m1.fullWasmEngine, 'Engram model must mount full WASM SIMD128 engine');
  assert.ok(m1.engram);
  assert.equal(m1.v10Ext?.engram, true);
  assert.equal(m1.engram!.sites[0].gateBiasQ8, 256);
  assert.deepEqual(Array.from(m1.engram!.sites[0].tablesI8), Array.from(tablesI8));

  const s1 = new UorlV2RuntimeState(m1.header);
  const s2 = new UorlV2RuntimeState(m2.header);
  let t1 = 5;
  let t2 = 5;
  for (let i = 0; i < 12; i++) {
    t1 = forwardStepExactUorlV2(m1, s1, t1, true, false);
    t2 = forwardStepExactUorlV2(m2, s2, t2, true, true);
    assert.equal(t1, t2, `WASM SIMD128 vs scalar token mismatch at step ${i}`);
  }
  m1.fullWasmEngine!.flushState(s1);
  assert.deepEqual(Array.from(s1.carrier), Array.from(s2.carrier), 'WASM SIMD128 vs scalar carrier mismatch');
  assert.equal(s1.engramPrevTok1, s2.engramPrevTok1);
  assert.equal(s1.engramPrevTok2, s2.engramPrevTok2);

  // Mutating tablesI8 must change forward carrier state after warmup (t >= 1)
  const mutated = parseUorlV2Model(engBytes, { mountWasmSimd: false });
  mutated.engram!.sites[0].tablesI8.fill(100);
  const s3 = new UorlV2RuntimeState(mutated.header);
  let t3 = 5;
  for (let i = 0; i < 12; i++) {
    t3 = forwardStepExactUorlV2(mutated, s3, t3, true, true);
  }
  assert.notDeepEqual(Array.from(s3.carrier), Array.from(s2.carrier));

  // Verify Stage-3B + Engram WASM SIMD128 === Scalar BigInt and upper-block guard
  const s3bBytes = buildSyntheticV10ModelBytes({
    embedTokenizer: true,
    stage3b: true,
  }).bytes;
  const s3bParsed = parseUorlV2Model(s3bBytes, { mountWasmSimd: false });
  const upperBlk = s3bParsed.stage3b!.nLow;
  const postBlk = s3bParsed.stage3b!.nLow + s3bParsed.stage3b!.nUp;
  const s3bEngBytes = serializeUorlV10Model({
    ...s3bParsed,
    engram: {
      version: 1,
      dModel: d,
      sites: [
        {
          afterBlock: 0,
          gateBiasQ8: 256,
          primes,
          wK: { rows: 256, cols: d, wordsPerRow: wprK, posU32: wkPos, negU32: wkNeg, rowScaleQ15: wkSc },
          wV: { rows: d, cols: 256, wordsPerRow: 4, posU32: wvPos, negU32: wvNeg, rowScaleQ15: wvSc },
          tablesI8,
        },
        {
          afterBlock: postBlk,
          gateBiasQ8: 128,
          primes,
          wK: { rows: 256, cols: d, wordsPerRow: wprK, posU32: wkPos, negU32: wkNeg, rowScaleQ15: wkSc },
          wV: { rows: d, cols: 256, wordsPerRow: 4, posU32: wvPos, negU32: wvNeg, rowScaleQ15: wvSc },
          tablesI8,
        },
      ],
    },
  });
  const ms1 = parseUorlV2Model(s3bEngBytes, { mountWasmSimd: true });
  const ms2 = parseUorlV2Model(s3bEngBytes, { mountWasmSimd: false });
  assert.ok(ms1.fullWasmEngine, 'Stage-3B + Engram model must mount full WASM SIMD128 engine');
  const ss1 = new UorlV2RuntimeState(ms1.header);
  const ss2 = new UorlV2RuntimeState(ms2.header);
  let ts1 = 3;
  let ts2 = 3;
  for (let i = 0; i < 12; i++) {
    ts1 = forwardStepExactUorlV2(ms1, ss1, ts1, true, false);
    ts2 = forwardStepExactUorlV2(ms2, ss2, ts2, true, true);
    assert.equal(ts1, ts2, `Stage-3B+Engram WASM vs scalar mismatch at step ${i}`);
  }
  ms1.fullWasmEngine!.flushState(ss1);
  assert.deepEqual(Array.from(ss1.carrier), Array.from(ss2.carrier));

  // Placing an Engram site on upper block must be rejected on parse
  const badS3bEngBytes = serializeUorlV10Model({
    ...s3bParsed,
    engram: {
      version: 1,
      dModel: d,
      sites: [
        {
          afterBlock: upperBlk,
          gateBiasQ8: 128,
          primes,
          wK: { rows: 256, cols: d, wordsPerRow: wprK, posU32: wkPos, negU32: wkNeg, rowScaleQ15: wkSc },
          wV: { rows: d, cols: 256, wordsPerRow: 4, posU32: wvPos, negU32: wvNeg, rowScaleQ15: wvSc },
          tablesI8,
        },
      ],
    },
  });
  assert.throws(() => parseUorlV2Model(badS3bEngBytes, { mountWasmSimd: false }), /upper blocks/);
});

test('Stage 3A round-trips in UORL v10, skips deep blocks on exit, and matches WASM SIMD128 === Scalar BigInt', () => {
  const baseBytes = buildSyntheticV10ModelBytes({ embedTokenizer: true }).bytes;
  const baseParsed = parseUorlV2Model(baseBytes, { mountWasmSimd: false });
  const d = baseParsed.header.dModel;
  const nb = baseParsed.header.numBlocks;
  const splitBlock = Math.max(1, Math.min(nb - 1, 1));
  const wS3aQ8 = new Int16Array(d);
  for (let i = 0; i < d; i++) wS3aQ8[i] = ((i * 37) % 129) - 64;

  // 1. Mixed threshold (exercises both active=true and active=false) -> WASM SIMD128 === Scalar
  const mixedBytes = serializeUorlV10Model({
    ...baseParsed,
    stage3a: { splitBlock, bS3aQ8: 0, wS3aQ8 },
  });
  const mFlag = new DataView(mixedBytes.buffer, mixedBytes.byteOffset, mixedBytes.byteLength).getUint32(80, true);
  assert.notEqual(mFlag & UORL_V10_FLAG_STAGE3A, 0, 'UORL_V10_FLAG_STAGE3A must be set');
  const mw = parseUorlV2Model(mixedBytes, { mountWasmSimd: true });
  const ms = parseUorlV2Model(mixedBytes, { mountWasmSimd: false });
  assert.ok(mw.fullWasmEngine, 'Stage 3A model must mount full WASM SIMD128 engine');
  assert.deepEqual(mw.stage3a, ms.stage3a);
  const sw = new UorlV2RuntimeState(mw.header);
  const ss = new UorlV2RuntimeState(ms.header);
  let tw = 3;
  let ts = 3;
  for (let i = 0; i < 32; i++) {
    tw = forwardStepExactUorlV2(mw, sw, tw, (i & 1) === 1, false);
    ts = forwardStepExactUorlV2(ms, ss, ts, (i & 1) === 1, true);
    assert.equal(tw, ts, `Stage 3A token mismatch at step ${i}`);
  }
  mw.fullWasmEngine!.flushState(sw);
  assert.deepEqual(Array.from(sw.carrier), Array.from(ss.carrier));

  // 2. Forced early exit (bS3aQ8 = -4096): mutating deep blocks must have ZERO effect
  const exitBytes = serializeUorlV10Model({
    ...baseParsed,
    stage3a: { splitBlock, bS3aQ8: -4096, wS3aQ8 },
  });
  const me1 = parseUorlV2Model(exitBytes, { mountWasmSimd: true });
  const me2 = parseUorlV2Model(exitBytes, { mountWasmSimd: false });
  me2.blocks[splitBlock].wAttnQ.rowScaleQ15.fill(0);
  const se1 = new UorlV2RuntimeState(me1.header);
  const se2 = new UorlV2RuntimeState(me2.header);
  assert.equal(
    forwardStepExactUorlV2(me1, se1, 7, false, false),
    forwardStepExactUorlV2(me2, se2, 7, false, true)
  );
  me1.fullWasmEngine!.flushState(se1);
  assert.deepEqual(Array.from(se1.carrier), Array.from(se2.carrier));

  // 3. Forced active (bS3aQ8 = 4096): WASM === Scalar
  const actBytes = serializeUorlV10Model({
    ...baseParsed,
    stage3a: { splitBlock, bS3aQ8: 4096, wS3aQ8 },
  });
  const ma1 = parseUorlV2Model(actBytes, { mountWasmSimd: true });
  const ma2 = parseUorlV2Model(actBytes, { mountWasmSimd: false });
  const sa1 = new UorlV2RuntimeState(ma1.header);
  const sa2 = new UorlV2RuntimeState(ma2.header);
  for (let i = 0; i < 8; i++) {
    assert.equal(
      forwardStepExactUorlV2(ma1, sa1, (i * 5 + 1) % ma1.header.vocabSize, false, false),
      forwardStepExactUorlV2(ma2, sa2, (i * 5 + 1) % ma2.header.vocabSize, false, true)
    );
  }
  ma1.fullWasmEngine!.flushState(sa1);
  assert.deepEqual(Array.from(sa1.carrier), Array.from(sa2.carrier));

  // 4. Combined Stage 3B + Stage 3A: WASM === Scalar and mismatched splitBlock rejected
  const s3bBytes = buildSyntheticV10ModelBytes({ embedTokenizer: true, stage3b: true }).bytes;
  const s3bParsed = parseUorlV2Model(s3bBytes, { mountWasmSimd: false });
  const s3abSplit = s3bParsed.stage3b!.nLow + s3bParsed.stage3b!.nUp;
  if (s3abSplit < s3bParsed.header.numBlocks) {
    const s3abBytes = serializeUorlV10Model({
      ...s3bParsed,
      stage3a: { splitBlock: s3abSplit, bS3aQ8: 0, wS3aQ8 },
    });
    const m31 = parseUorlV2Model(s3abBytes, { mountWasmSimd: true });
    const m32 = parseUorlV2Model(s3abBytes, { mountWasmSimd: false });
    const s31 = new UorlV2RuntimeState(m31.header);
    const s32 = new UorlV2RuntimeState(m32.header);
    for (let i = 0; i < 12; i++) {
      assert.equal(
        forwardStepExactUorlV2(m31, s31, (i * 3 + 2) % m31.header.vocabSize, true, false),
        forwardStepExactUorlV2(m32, s32, (i * 3 + 2) % m32.header.vocabSize, true, true)
      );
    }
    m31.fullWasmEngine!.flushState(s31);
    assert.deepEqual(Array.from(s31.carrier), Array.from(s32.carrier));
  }
  assert.throws(
    () =>
      serializeUorlV10Model({
        ...baseParsed,
        stage3a: { splitBlock: 0, bS3aQ8: 0, wS3aQ8 },
      }),
    /Invalid Stage 3A/
  );
  assert.throws(
    () =>
      serializeUorlV10Model({
        ...baseParsed,
        stage3a: { splitBlock: nb, bS3aQ8: 0, wS3aQ8 },
      }),
    /Invalid Stage 3A/
  );
});
