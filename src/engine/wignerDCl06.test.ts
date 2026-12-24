import assert from 'node:assert/strict';
import test from 'node:test';
import {
  B4_TABLES_FNV1A32,
  MOE_2I_SIZE,
  STAGE3B_CL06_BYTES,
  STAGE3B_CL06_DIM,
  STAGE3B_CL06_FRAMES,
  S3_PRIMARY_NUM_2I_CLASSES,
  S3_PRIMARY_VERSION,
  S3_PRIMARY_WINDOW,
  TILE4_ELEMS,
  UORL_V10_FLAG_MEM_MODE,
  UORL_V10_FLAG_MOE_2I2I,
  UORL_V10_FLAG_S3_PRIMARY,
  UORL_V10_FLAG_STAGE3B,
  UORL_V10_FLAG_STAGE3B_CL06,
  UORL_V10_FLAG_TOKENIZER_EMBEDDED,
  UORL_V10_FLAG_WIGNER_D,
  UORL_V10_MEM_MODE_SHIFT,
  UORL_V10_VERSION,
  UORL_V10_WEIGHT_CODE_E8,
  UORL_V10_WEIGHT_CODE_E8_NAME,
  UORL_V10_WEIGHT_CODE_TILE4_NAME,
  UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4,
  WIGNER_D_D1_Q15_FNV1A64,
  WIGNER_D_D2_Q15_FNV1A64,
  WIGNER_D_HEAD_BYTES,
  WIGNER_D_HEADER_BYTES,
  WIGNER_D_REL_IDX_LUT_FNV1A32,
  WIGNER_D_REL_IDX_LUT_FNV1A64,
  WIGNER_D_VERSION,
  WIGNER_D_W1_ELEMS,
  WIGNER_D_W2_ELEMS,
  type UorlMoE2I2IBlockConfig,
  type UorlMoE2I2IConfig,
  type UorlS3PrimaryBlockConfig,
  type UorlS3PrimaryConfig,
  type UorlStage3BCl06Config,
  type UorlStage3BConfig,
  type UorlTile4CodebooksConfig,
  type UorlV10ExpertSection,
  type UorlV10Manifest,
  type UorlWignerDConfig,
  type UorlWignerDHeadConfig,
  applyCl06VecFwdI32,
  applyCl06VecInvI32,
  buildWignerDTables,
  computeV10ExpertPlaneOffsets,
  contractBlockGroupTablesQ10,
  contractHeadTableFromClassQ10,
  createS3PrimaryBlockState,
  d1Q15Fnv1a64,
  d2Q15Fnv1a64,
  formatCanonicalV10ManifestJson,
  getCl06GroupTables,
  getS3PrimaryTables,
  getWignerDTables,
  packSlot4x4,
  parseStage3BCl06Trailer,
  parseWignerDTrailer,
  quantizeE8Group64V10,
  relIdxLutFnv1a32,
  relIdxLutFnv1a64,
  s3PrimaryStepExact,
  selectCl06FrameExact,
  sha256HexSyncV10,
  verifyWignerDTablesChecksums,
  wignerDTrailerBytes,
} from './uorlV10E8.ts';
import {
  type LearnedBlockV2,
  type TernaryBitPlaneMatrixU32,
  type UorlV2Header,
  type UorlV2Model,
  UorlV2RuntimeState,
  forwardStepExactUorlV2,
  parseUorlV2Model,
  serializeUorlV10Model,
} from './uorLutLoader.ts';
import {
  WasmS3PrimaryStandaloneRunner,
  WasmSimd128FullUorlEngine,
} from './uorlWasmSimd128Full.ts';
import {
  UorMultiCoreSingleStreamEngine,
  computeExactPerTokenBytes,
} from './uorMultiCoreSingleStream.ts';

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

function randomTernaryMatrix(
  rows: number,
  cols: number,
  rng: () => number
): TernaryBitPlaneMatrixU32 {
  const wordsPerRow = Math.ceil(cols / 64);
  const posU32 = new Uint32Array(rows * wordsPerRow * 2);
  const negU32 = new Uint32Array(rows * wordsPerRow * 2);
  const rowScaleQ15 = new Int16Array(rows);
  for (let r = 0; r < rows; r++) {
    rowScaleQ15[r] = 256 + Math.floor(rng() * 512);
    for (let c = 0; c < cols; c++) {
      const pick = rng();
      const wordIdx = (r * wordsPerRow + (c >>> 6)) * 2 + ((c >>> 5) & 1);
      const bit = (1 << (c & 31)) >>> 0;
      if (pick < 0.35) posU32[wordIdx] |= bit;
      else if (pick < 0.7) negU32[wordIdx] |= bit;
    }
  }
  return { rows, cols, wordsPerRow, posU32, negU32, rowScaleQ15 };
}

function buildZeroWignerD(numBlocks: number, numHeads: number): UorlWignerDConfig {
  const heads: UorlWignerDHeadConfig[] = [];
  for (let i = 0; i < numBlocks * numHeads; i++) {
    heads.push({
      w1Q12: new Int16Array(WIGNER_D_W1_ELEMS),
      w2Q12: new Int16Array(WIGNER_D_W2_ELEMS),
    });
  }
  return { version: WIGNER_D_VERSION, numBlocks, numHeads, flags: 0, heads };
}

function buildNonzeroWignerD(numBlocks: number, numHeads: number): UorlWignerDConfig {
  const heads: UorlWignerDHeadConfig[] = [];
  for (let b = 0; b < numBlocks; b++) {
    for (let h = 0; h < numHeads; h++) {
      const w1Q12 = new Int16Array(WIGNER_D_W1_ELEMS);
      const w2Q12 = new Int16Array(WIGNER_D_W2_ELEMS);
      for (let i = 0; i < WIGNER_D_W1_ELEMS; i++) {
        w1Q12[i] = (((b * 7 + h * 11 + i * 31) % 3000) - 1500);
      }
      // Make W¹ strongly antisymmetric to guarantee chirality T[g] != T[g^-1]
      w1Q12[1] = 2400;
      w1Q12[3] = -2400;
      w1Q12[2] = -1800;
      w1Q12[6] = 1800;
      for (let i = 0; i < WIGNER_D_W2_ELEMS; i++) {
        w2Q12[i] = (((b * 13 + h * 5 + i * 19) % 2400) - 1200);
      }
      heads.push({ w1Q12, w2Q12 });
    }
  }
  return { version: WIGNER_D_VERSION, numBlocks, numHeads, flags: 0, heads };
}

function buildNonzeroCl06Selector(): UorlStage3BCl06Config {
  const wFrameQ8 = new Int8Array(STAGE3B_CL06_BYTES);
  for (let f = 0; f < STAGE3B_CL06_FRAMES; f++) {
    for (let i = 0; i < STAGE3B_CL06_DIM; i++) {
      wFrameQ8[f * STAGE3B_CL06_DIM + i] = (((f * 29 + i * 17) % 199) - 99);
    }
  }
  return { wFrameQ8 };
}

function buildSyntheticJointModel(opts?: {
  s3Primary?: boolean;
  stage3b?: boolean;
  wignerD?: UorlWignerDConfig;
  stage3bCl06?: UorlStage3BCl06Config;
  couplingKQ15?: number;
  tile4Moe2i2i?: boolean;
}): { bytes: Uint8Array; model: UorlV2Model } {
  const hasS3p = opts?.s3Primary ?? true;
  const hasS3b = opts?.stage3b ?? true;
  const isTile4Moe = opts?.tile4Moe2i2i ?? false;
  const rng = makeRng(0x2b2b_0421);
  const numBlocks = hasS3b ? 3 : 2;
  const dModel = 64;
  const expertInter = 64;
  const sharedInter = 64;
  const numExperts = isTile4Moe ? 2 * MOE_2I_SIZE : 4;
  const topK = 2;
  const numHeads = 4;
  const vocabSize = 64;
  const roDim = 64;
  const shModes = 16;
  const qkDim = numHeads * shModes;

  const vocabObj: Record<string, number> = { '<PAD>': 0, '<BOS>': 1, '<EOS>': 2 };
  const asciiChars = ' abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?';
  for (let i = 0; i < Math.min(asciiChars.length, vocabSize - 3); i++) {
    const ch = asciiChars[i];
    vocabObj[ch === ' ' ? 'Ġ' : ch] = i + 3;
  }
  const tokenizerJson = JSON.stringify({ model: { type: 'BPE', vocab: vocabObj, merges: [] } });
  const tokSha256 = sha256HexSyncV10(new TextEncoder().encode(tokenizerJson));

  const kTiles = 4;
  let weightCode = UORL_V10_WEIGHT_CODE_E8;
  let groupSize = 64;
  let groupsPerMatrix = (expertInter * dModel) / 64;
  let totalGroups = numBlocks * numExperts * 2 * groupsPerMatrix;
  let planeI: Uint8Array;
  let planeQ: Uint8Array;
  let planeG: Uint16Array;
  let tile4Codebooks: UorlTile4CodebooksConfig | undefined;
  let moe2i2i: UorlMoE2I2IConfig | undefined;

  if (isTile4Moe) {
    weightCode = UORL_V10_WEIGHT_CODE_UOR_ADDR_TILE4;
    groupSize = 256;
    groupsPerMatrix = (expertInter / 4) * (dModel / 64);
    totalGroups = numBlocks * numExperts * 2 * groupsPerMatrix;
    planeI = new Uint8Array(totalGroups * 32);
    planeQ = new Uint8Array(totalGroups * 2);
    planeG = new Uint16Array(totalGroups);
    const dvI = new DataView(planeI.buffer);
    const dvQ = new DataView(planeQ.buffer);
    for (let g = 0; g < totalGroups; g++) {
      if (g % 5 === 0) continue; // sparse zero groups
      let qmask = 0;
      let anyNz = false;
      for (let s = 0; s < 16; s++) {
        if ((g + s) % 3 === 0) continue;
        const tid = (g + s) % kTiles;
        const permId = (g * 3 + s) % 24;
        const signMask = (g + s * 5) & 0x0f;
        const qTile = 1 + ((g + s) % 7);
        const packed = packSlot4x4(tid, permId, signMask, qTile);
        dvI.setUint16(g * 32 + s * 2, packed & 0xffff, true);
        if ((qTile >> 2) & 1) qmask |= 1 << s;
        anyNz = true;
      }
      dvQ.setUint16(g * 2, qmask, true);
      planeG[g] = anyNz ? 512 + ((g * 97) % 4096) : 0;
    }
    const mkCb = () => {
      const cb = new Int8Array(kTiles * TILE4_ELEMS);
      for (let i = 0; i < cb.length; i++) cb[i] = ((i * 23) % 127) - 63;
      return cb;
    };
    tile4Codebooks = {
      version: 1,
      kTiles,
      upCbI8: Array.from({ length: numBlocks }, mkCb),
      downCbI8: Array.from({ length: numBlocks }, mkCb),
    };
    const moeRoDim = 16;
    const half = moeRoDim / 2;
    moe2i2i = {
      version: 1,
      roDim: moeRoDim,
      microInter: expertInter,
      cBaseQ15: 23170,
      cDeltaQ15: 23170,
      blocks: Array.from({ length: numBlocks }, (): UorlMoE2I2IBlockConfig => {
        const mkW = (seedAdd: number) => {
          const w = new Int16Array(MOE_2I_SIZE * half);
          for (let i = 0; i < w.length; i++) w[i] = (((i * 31 + seedAdd) % 4000) - 2000);
          return w;
        };
        const mkB = (seedAdd: number) => {
          const b = new Int32Array(MOE_2I_SIZE);
          for (let i = 0; i < b.length; i++) b[i] = (((i * 47 + seedAdd) % 2000) - 1000);
          return b;
        };
        return { roDim: moeRoDim, wR1Q12: mkW(11), wR2Q12: mkW(29), b1Q12: mkB(7), b2Q12: mkB(19) };
      }),
    };
  } else {
    planeI = new Uint8Array(totalGroups * 16);
    planeQ = new Uint8Array(totalGroups * 4);
    planeG = new Uint16Array(totalGroups);
    const wBuf = new Float32Array(64);
    for (let g = 0; g < totalGroups; g++) {
      if (g % 19 === 0) {
        wBuf.fill(0);
      } else {
        for (let j = 0; j < 64; j++) wBuf[j] = (rng() - 0.5) * 0.4;
      }
      const enc = quantizeE8Group64V10(wBuf);
      planeI.set(enc.idx1, g * 16);
      planeI.set(enc.idx2, g * 16 + 8);
      for (let k = 0; k < 4; k++) {
        planeQ[g * 4 + k] = (enc.q1[2 * k] & 0x0f) | ((enc.q1[2 * k + 1] & 0x0f) << 4);
      }
      planeG[g] = enc.G;
    }
  }

  const embedQ8 = new Int16Array(vocabSize * dModel);
  for (let i = 0; i < embedQ8.length; i++) embedQ8[i] = Math.floor((rng() - 0.5) * 200);

  const blocks: LearnedBlockV2[] = [];
  for (let b = 0; b < numBlocks; b++) {
    const mkI16 = (n: number, scale: number) => {
      const a = new Int16Array(n);
      for (let i = 0; i < n; i++) a[i] = Math.floor((rng() - 0.5) * scale);
      return a;
    };
    blocks.push({
      wConv: mkI16(4 * dModel, 200),
      wRotor: mkI16(4 * dModel, 100),
      wShK: mkI16(qkDim * 25, 100),
      wShQ: mkI16(qkDim * 25, 100),
      wShOut: mkI16(dModel, 100),
      routerBias: mkI16(numExperts, 64),
      wAttnQ: randomTernaryMatrix(qkDim, dModel, rng),
      wAttnK: randomTernaryMatrix(qkDim, dModel, rng),
      wAttnV: randomTernaryMatrix(dModel, dModel, rng),
      wGate: randomTernaryMatrix(numExperts, dModel, rng),
      sharedUp: randomTernaryMatrix(sharedInter, dModel, rng),
      sharedDown: randomTernaryMatrix(dModel, sharedInter, rng),
      expertsUp: [],
      expertsDown: [],
    });
  }

  const s3Primary: UorlS3PrimaryConfig | undefined = hasS3p
    ? {
        version: S3_PRIMARY_VERSION,
        window: S3_PRIMARY_WINDOW,
        lMax: 8,
        couplingKQ15: opts?.couplingKQ15 ?? 1024,
        blocks: Array.from({ length: numBlocks }, (): UorlS3PrimaryBlockConfig => {
          const wRotorQ15 = new Int16Array(numHeads * 3 * 16);
          const omegaHeadQ15 = new Int16Array(numHeads);
          const classTableQ10 = new Int16Array(numHeads * S3_PRIMARY_NUM_2I_CLASSES);
          const gateS3Q10 = new Int16Array(numHeads);
          for (let i = 0; i < wRotorQ15.length; i++) wRotorQ15[i] = Math.floor((rng() - 0.5) * 4000);
          for (let h = 0; h < numHeads; h++) {
            omegaHeadQ15[h] = Math.floor((rng() - 0.5) * 600);
            gateS3Q10[h] = 512 + Math.floor(rng() * 512);
            for (let c = 0; c < S3_PRIMARY_NUM_2I_CLASSES; c++) {
              classTableQ10[h * S3_PRIMARY_NUM_2I_CLASSES + c] = Math.floor(200 + rng() * 1400);
            }
          }
          return { wRotorQ15, omegaHeadQ15, classTableQ10, gateS3Q10 };
        }),
      }
    : undefined;

  const stage3b: UorlStage3BConfig | undefined = hasS3b
    ? {
        nLow: 1,
        nUp: 1,
        nPost: 1,
        stride: 2,
        wUpInjQ10: Int16Array.from({ length: dModel }, (_, i) => 256 + ((i * 19) % 256)),
      }
    : undefined;

  const memMode = 10;
  const header: UorlV2Header = {
    version: UORL_V10_VERSION,
    numBlocks,
    dModel,
    expertInter,
    sharedInter,
    numExperts,
    topK,
    numHeads,
    vocabSize,
    csrTopCells: 16,
    roDim,
    shModes,
    trainSteps: 100,
    valBpbX1000: 1500,
    valBpb: 1.5,
    parityChecksum: 0n,
    parityChecksumHex: '0000000000000000',
  };
  const flags =
    UORL_V10_FLAG_TOKENIZER_EMBEDDED |
    UORL_V10_FLAG_MEM_MODE |
    (memMode << UORL_V10_MEM_MODE_SHIFT) |
    (hasS3p ? UORL_V10_FLAG_S3_PRIMARY : 0) |
    (hasS3b ? UORL_V10_FLAG_STAGE3B : 0) |
    (isTile4Moe ? UORL_V10_FLAG_MOE_2I2I : 0) |
    (opts?.wignerD ? UORL_V10_FLAG_WIGNER_D : 0) |
    (opts?.stage3bCl06 ? UORL_V10_FLAG_STAGE3B_CL06 : 0);

  const manifest: UorlV10Manifest = {
    format: 'uorl',
    version: 10,
    trained: false,
    steps: 100,
    val_nll: 0,
    val_bpb: 1.5,
    weight_code: isTile4Moe ? UORL_V10_WEIGHT_CODE_TILE4_NAME : UORL_V10_WEIGHT_CODE_E8_NAME,
    expert_bpw: isTile4Moe ? 1.125 : 2.75,
    other_tensors: 'uorl-v8-hopf-lut',
    trainer: 'uor-test',
    trainer_commit: '0000000',
    run: 'wigner-cl06-test',
    data: 'synthetic',
    tokenizer_sha256: tokSha256,
    created_utc: '2026-12-24T00:00:00Z',
  };
  const planes = computeV10ExpertPlaneOffsets(0, totalGroups, weightCode);
  const manifestJson = formatCanonicalV10ManifestJson(manifest);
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

  const model: UorlV2Model = {
    header,
    memMode,
    fileBytes: 0,
    embedQ8,
    blocks,
    cellCentroids: randomTernaryMatrix(16, roDim, rng),
    roProj: randomTernaryMatrix(roDim, dModel, rng),
    vocabRows: randomTernaryMatrix(vocabSize, roDim, rng),
    cellBiasQ8: new Int16Array(16),
    vocabBiasQ8: new Int16Array(vocabSize),
    v10Ext: {
      extBytes: 64,
      weightCode,
      groupSize,
      gscaleShift: 17,
      flags,
      trained: false,
      tokenizerEmbedded: true,
      moe2i2i: isTile4Moe,
      s3Primary: hasS3p,
      stage3b: hasS3b,
      wignerD: Boolean(opts?.wignerD),
      stage3bCl06: Boolean(opts?.stage3bCl06),
      memMode,
      valNllX10000: 0,
      manifestBytes: manifestJson.length,
      tokenizerBytes: tokenizerJson.length,
      bodyOffset: 0,
      bodyBytes: 0,
      expertOffset: 0,
      expertBytes: 0,
    },
    v10Manifest: manifest,
    v10ManifestJson: manifestJson,
    v10EmbeddedTokenizerJson: tokenizerJson,
    v10Experts: experts,
    ...(stage3b ? { stage3b } : {}),
    ...(s3Primary ? { s3Primary } : {}),
    ...(tile4Codebooks ? { tile4Codebooks } : {}),
    ...(moe2i2i ? { moe2i2i } : {}),
    ...(opts?.wignerD ? { wignerD: opts.wignerD } : {}),
    ...(opts?.stage3bCl06 ? { stage3bCl06: opts.stage3bCl06 } : {}),
  };

  const bytes = serializeUorlV10Model(model);
  return { bytes, model };
}

test('Wigner-D tables match locked FNV-1a checksums and align with S3PrimaryTables', () => {
  const wd = getWignerDTables();
  const s3 = getS3PrimaryTables();

  assert.equal(relIdxLutFnv1a64(wd.relIdxLut), WIGNER_D_REL_IDX_LUT_FNV1A64);
  assert.equal(relIdxLutFnv1a32(wd.relIdxLut), WIGNER_D_REL_IDX_LUT_FNV1A32);
  assert.equal(d1Q15Fnv1a64(wd.d1Q15), WIGNER_D_D1_Q15_FNV1A64);
  assert.equal(d2Q15Fnv1a64(wd.d2Q15), WIGNER_D_D2_Q15_FNV1A64);

  // Verify alignment: classOf[relIdxLut[q][k]] === relClassLut[q][k] for all 14,400 pairs.
  for (let i = 0; i < 120 * 120; i++) {
    assert.equal(s3.classOf[wd.relIdxLut[i]], s3.relClassLut[i]);
  }
});

test('Planted defect: flipped d1_q15 byte is caught by checksum verifier', () => {
  const fresh = buildWignerDTables();
  verifyWignerDTablesChecksums(fresh);
  const tampered = { ...fresh, d1Q15: fresh.d1Q15.slice() };
  tampered.d1Q15[42] ^= 1;
  assert.throws(() => verifyWignerDTablesChecksums(tampered), /d1_q15 FNV-1a64 mismatch/);
});

test('Cl+(0,6) group satisfies closure, g^3 == g^-1, norm preservation, and roundtrip', () => {
  const grp = getCl06GroupTables();
  const d = 64;
  const x = Int32Array.from({ length: d }, (_, i) => ((i * 173 + 29) % 4096) - 2048);
  const normX = x.reduce((acc, v) => acc + BigInt(v) * BigInt(v), 0n);
  const fwd = new Int32Array(d);
  const back = new Int32Array(d);

  for (let f = 0; f < STAGE3B_CL06_FRAMES; f++) {
    const invF = grp.inverse[f];
    assert.equal(grp.compose[f * 64 + invF], 0);
    assert.equal(grp.compose[invF * 64 + f], 0);
    const g2 = grp.compose[f * 64 + f];
    const g3 = grp.compose[g2 * 64 + f];
    const g4 = grp.compose[g3 * 64 + f];
    assert.equal(g4, 0);
    assert.equal(g3, invF);

    applyCl06VecFwdI32(x, f, fwd, grp);
    const normFwd = fwd.reduce((acc, v) => acc + BigInt(v) * BigInt(v), 0n);
    assert.equal(normFwd, normX);

    applyCl06VecInvI32(fwd, f, back, grp);
    assert.deepEqual(back, x);
  }
});

test('Zero Wigner-D and zero Cl(0,6) match legacy 9-class / no-Cl(0,6) bit-for-bit', () => {
  const { bytes: baseBytes } = buildSyntheticJointModel({ s3Primary: true, stage3b: true });
  const { bytes: zeroBytes } = buildSyntheticJointModel({
    s3Primary: true,
    stage3b: true,
    wignerD: buildZeroWignerD(3, 4),
    stage3bCl06: { wFrameQ8: new Int8Array(STAGE3B_CL06_BYTES) },
  });

  const mBase = parseUorlV2Model(baseBytes, { mountWasmSimd: true });
  const mZero = parseUorlV2Model(zeroBytes, { mountWasmSimd: true });
  const mBaseJs = parseUorlV2Model(baseBytes, { mountWasmSimd: false });
  const mZeroJs = parseUorlV2Model(zeroBytes, { mountWasmSimd: false });
  assert.ok(mBase.fullWasmEngine);
  assert.ok(mZero.fullWasmEngine);
  const wasmBase = mBase.fullWasmEngine;
  const wasmZero = mZero.fullWasmEngine;

  // Confirm zero selector picks frame 0 identically
  const sample = Int32Array.from({ length: 64 }, (_, i) => i * 37 - 512);
  assert.equal(selectCl06FrameExact(mZero.stage3bCl06!.wFrameQ8, sample), 0);

  // Compare 12-token rollout on BOTH JS scalar ref and full WASM SIMD128
  const stBaseJs = new UorlV2RuntimeState(mBaseJs.header);
  const stZeroJs = new UorlV2RuntimeState(mZeroJs.header);
  const stBaseWasm = new UorlV2RuntimeState(mBase.header);
  const stZeroWasm = new UorlV2RuntimeState(mZero.header);
  for (let t = 0; t < 12; t++) {
    const tok = (t * 11 + 5) % 64;
    const pBaseJs = forwardStepExactUorlV2(mBaseJs, stBaseJs, tok, false);
    const pZeroJs = forwardStepExactUorlV2(mZeroJs, stZeroJs, tok, false);
    const pBaseWasm: number = wasmBase.forwardStep(stBaseWasm, tok);
    const pZeroWasm: number = wasmZero.forwardStep(stZeroWasm, tok);
    assert.equal(pZeroJs, pBaseJs, `JS zero mismatch at t=${t}`);
    assert.equal(pBaseWasm, pBaseJs, `WASM base mismatch at t=${t}`);
    assert.equal(pZeroWasm, pBaseJs, `WASM zero mismatch at t=${t}`);
  }
});

test('Non-zero chiral Wigner-D matches standalone WASM (tbl_stride=120) and breaks symmetry', () => {
  const wdTbl = getWignerDTables();
  const s3Tbl = getS3PrimaryTables();
  const nh = 4;
  const dHead = 16;
  const dModel = nh * dHead;
  const qkDim = nh * 16;
  const { model } = buildSyntheticJointModel({
    s3Primary: true,
    stage3b: false,
    wignerD: buildNonzeroWignerD(2, nh),
  });
  const cfg = model.s3Primary!;
  const wd = model.wignerD!;
  const grpTbls = contractBlockGroupTablesQ10(wd, 0, cfg.blocks[0].classTableQ10, wdTbl, s3Tbl.classOf);

  // Confirm chirality: exists g where T[g] !== T[g^-1]
  let foundChiral = false;
  for (let g = 0; g < 120; g++) {
    if (grpTbls[g] !== grpTbls[wdTbl.invTable[g]]) {
      foundChiral = true;
      break;
    }
  }
  assert.ok(foundChiral, 'Non-zero antisymmetric W¹ must break inversion symmetry T[g] != T[g^-1]');

  // Confirm standalone contractHeadTableFromClassQ10 matches classTableQ10 for W=0
  const zeroOut = new Int16Array(120);
  contractHeadTableFromClassQ10(
    wdTbl, s3Tbl.classOf, cfg.blocks[0].classTableQ10, 0,
    new Int16Array(9), new Int16Array(25), zeroOut, 0
  );
  for (let g = 0; g < 120; g++) {
    assert.equal(zeroOut[g], cfg.blocks[0].classTableQ10[s3Tbl.classOf[g]]);
  }

  // Compare JS vs WASM standalone runner (tbl_stride = 120) for 16 steps
  const wignerArg = { relIdxLut: wdTbl.relIdxLut, groupTablesQ10: grpTbls };
  const jsSt = createS3PrimaryBlockState(nh, dHead);
  const wasmRunner = new WasmS3PrimaryStandaloneRunner(cfg, 0, nh, dHead, wignerArg);
  const rng = makeRng(0x9988_7766);

  for (let t = 0; t < 16; t++) {
    const normed = Int32Array.from({ length: dModel }, () => Math.floor((rng() - 0.5) * 600));
    const qProj = Int32Array.from({ length: qkDim }, () => Math.floor((rng() - 0.5) * 600));
    const vProj = Int32Array.from({ length: dModel }, () => Math.floor((rng() - 0.5) * 600));
    const carJs = Int32Array.from({ length: dModel }, () => Math.floor((rng() - 0.5) * 1000));
    const carWasm = carJs.slice();

    s3PrimaryStepExact(cfg, 0, s3Tbl, jsSt, normed, qProj, vProj, carJs, wignerArg);
    wasmRunner.step(normed, qProj, vProj, carWasm);
    assert.deepEqual(carWasm, carJs, `Chiral Wigner-D standalone WASM mismatch at t=${t}`);
  }
});

test('Non-zero Wigner-D + Cl(0,6) joint roundtrip, JS==WASM==MultiCore(W=1), zero-FP, and DRAM accounting', async () => {
  const wd = buildNonzeroWignerD(3, 4);
  const cl06 = buildNonzeroCl06Selector();
  const { bytes: jointBytes } = buildSyntheticJointModel({
    s3Primary: true,
    stage3b: true,
    tile4Moe2i2i: true,
    wignerD: wd,
    stage3bCl06: cl06,
  });

  // 1. Parse and verify exact flags & byte-identical re-serialization
  const m = parseUorlV2Model(jointBytes, { mountWasmSimd: true });
  assert.ok(m.v10Ext?.wignerD);
  assert.ok(m.v10Ext?.stage3bCl06);
  assert.ok(m.wignerD);
  assert.ok(m.stage3bCl06);
  assert.deepEqual(m.wignerD, wd);
  assert.deepEqual(m.stage3bCl06, cl06);
  assert.deepEqual(serializeUorlV10Model(m), jointBytes, 'Joint Wigner-D + Cl(0,6) roundtrip mismatch');

  // 2. Verify JS == full WASM SIMD128 == MultiCore (W=1) across 16 tokens (8 Stage 3B chunk boundaries)
  const mJs = parseUorlV2Model(jointBytes, { mountWasmSimd: false });
  const stJs = new UorlV2RuntimeState(mJs.header);
  const stWasm = new UorlV2RuntimeState(m.header);
  const stMc = new UorlV2RuntimeState(m.header);
  const wasmEng = new WasmSimd128FullUorlEngine(m);
  const mcEng = await UorMultiCoreSingleStreamEngine.create(m, 1);
  try {
    assert.equal(mcEng.fpOpcodesCore, 0, 'core WASM must have 0 FP opcodes');
    assert.equal(mcEng.fpOpcodesBarrier, 0, 'barrier WASM must have 0 FP opcodes');
    for (let t = 0; t < 16; t++) {
      const tok = (t * 17 + 3) % 64;
      const pJs = forwardStepExactUorlV2(mJs, stJs, tok, false);
      const pWasm = wasmEng.forwardStep(stWasm, tok);
      const { pred: pMc } = mcEng.forwardStepExact(stMc, tok);
      assert.equal(pWasm, pJs, `Full WASM mismatch at t=${t}`);
      assert.equal(pMc, pJs, `MultiCore W=1 mismatch at t=${t}`);
    }
    // Verify hidden carrier state is also bit-exact across chunk boundaries
    assert.deepEqual(stWasm.carrier, stJs.carrier, 'WASM carrier diverged from JS');
    assert.deepEqual(stMc.carrier, stJs.carrier, 'MultiCore carrier diverged from JS');

    // 3. Exact DRAM accounting: Wigner-D + Cl(0,6) stay L2/L3-resident, 0 extra DRAM read per token
    const { model: mNoExt } = buildSyntheticJointModel({ s3Primary: true, stage3b: true, tile4Moe2i2i: true });
    const bytesNoExt = computeExactPerTokenBytes(mNoExt);
    const bytesWithExt = computeExactPerTokenBytes(m);
    assert.equal(bytesWithExt.dramReadBytesFullDepth, bytesNoExt.dramReadBytesFullDepth);
    assert.equal(bytesWithExt.dramReadBytesAtEarlyExit80, bytesNoExt.dramReadBytesAtEarlyExit80);
    assert.ok(bytesWithExt.meets128KiBFullDepth);
    const expectedDelta =
      3 * 4 * (120 - S3_PRIMARY_NUM_2I_CLASSES) * 2 + // pre-contracted group_table_q10 vs class_table_q10
      (STAGE3B_CL06_BYTES + 64 * 8 + 64 * 8 + 64);     // selector + Cl+(0,6) perm/sign/inv
    assert.equal(bytesWithExt.l2L3HotCoreBytes - bytesNoExt.l2L3HotCoreBytes, expectedDelta);
  } finally {
    await mcEng.close();
  }
});

test('Prerequisite checks and planted trailer defects are rejected', () => {
  // 1. WIGNER_D without S3_PRIMARY must fail serialize & parse
  assert.throws(() => {
    buildSyntheticJointModel({ s3Primary: false, stage3b: true, wignerD: buildZeroWignerD(3, 4) });
  }, /V10_FLAG_WIGNER_D requires V10_FLAG_S3_PRIMARY/);

  // 2. STAGE3B_CL06 without STAGE3B must fail serialize & parse
  assert.throws(() => {
    buildSyntheticJointModel({
      s3Primary: true,
      stage3b: false,
      stage3bCl06: { wFrameQ8: new Int8Array(STAGE3B_CL06_BYTES) },
    });
  }, /V10_FLAG_STAGE3B_CL06 requires V10_FLAG_STAGE3B/);

  // 3. Bad WIGNER_D version rejected by trailer parser
  const badWd = new Uint8Array(wignerDTrailerBytes(1, 2));
  const dv = new DataView(badWd.buffer);
  dv.setUint32(0, 99, true); // invalid version
  dv.setUint32(4, 1, true);
  dv.setUint32(8, 2, true);
  assert.throws(() => parseWignerDTrailer(dv, 0, badWd.byteLength, 1, 2), /unsupported version 99/);

  // 4. Truncated Stage3BCl06 trailer rejected
  assert.throws(
    () => parseStage3BCl06Trailer(new Uint8Array(STAGE3B_CL06_BYTES - 1), 0, STAGE3B_CL06_BYTES - 1),
    /len 1023 != expected 1024/
  );
  assert.equal(WIGNER_D_HEADER_BYTES + WIGNER_D_HEAD_BYTES, 16 + 68);
});
