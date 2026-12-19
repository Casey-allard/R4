import assert from 'node:assert/strict';
import test from 'node:test';
import {
  UORL_V10_FLAG_TOKENIZER_EMBEDDED,
  UORL_V10_VERSION,
  UORL_V10_WEIGHT_CODE_E8,
  UORL_V10_WEIGHT_CODE_E8_NAME,
  type UorlV10Manifest,
  computeV10ExpertPlaneOffsets,
  formatCanonicalV10ManifestJson,
  quantizeE8Group64V10,
  sha256HexSyncV10,
} from './uorlV10E8.ts';
import {
  UorlV2RuntimeState,
  forwardStepExactUorlV2,
  parseUorlV2Model,
  serializeUorlV10Model,
} from './uorLutLoader.ts';
import { UorParallelWasmPool } from './uorParallelWasmPool.ts';

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s;
  };
}

function makeI16(len: number, amp: number, rng: () => number): Int16Array {
  const out = new Int16Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = (rng() % (2 * amp + 1)) - amp;
  }
  return out;
}

function makeBp(rows: number, cols: number, rng: () => number) {
  const wpr = Math.ceil(cols / 64);
  const posU32 = new Uint32Array(rows * wpr * 2);
  const negU32 = new Uint32Array(rows * wpr * 2);
  const rowScaleQ15 = new Int16Array(rows);
  for (let r = 0; r < rows; r++) {
    for (let w = 0; w < wpr * 2; w++) {
      const p = rng();
      posU32[r * wpr * 2 + w] = p;
      negU32[r * wpr * 2 + w] = rng() & ~p;
    }
    rowScaleQ15[r] = 64 + (rng() % 256);
  }
  return { rows, cols, wordsPerRow: wpr, posU32, negU32, rowScaleQ15 };
}

function buildTinyV10ModelBytes(): Uint8Array {
  const rng = makeRng(0x5041_5241);
  const numBlocks = 2;
  const dModel = 64;
  const expertInter = 64;
  const sharedInter = 0;
  const numExperts = 4;
  const numHeads = 4;
  const vocabSize = 64;
  const roDim = 64;
  const shModes = 8;
  const qkRows = numHeads * shModes;
  const gpm = (expertInter * dModel) / 64;
  const tg = numBlocks * numExperts * 2 * gpm;
  const planes = computeV10ExpertPlaneOffsets(0, tg, UORL_V10_WEIGHT_CODE_E8);
  const planeI = new Uint8Array(tg * 16);
  const planeQ = new Uint8Array(tg * 4);
  const planeG = new Uint16Array(tg);
  const blockW = new Float32Array(64);
  for (let g = 0; g < tg; g++) {
    for (let i = 0; i < 64; i++) blockW[i] = ((rng() % 201) - 100) / 100;
    const q = quantizeE8Group64V10(blockW);
    planeI.set(q.idx1, g * 16);
    planeI.set(q.idx2, g * 16 + 8);
    for (let k = 0; k < 4; k++) {
      planeQ[g * 4 + k] = (q.q1[2 * k] & 0x0f) | ((q.q1[2 * k + 1] & 0x0f) << 4);
    }
    planeG[g] = q.G;
  }
  const tokJson = '{}';
  const tokSha = sha256HexSyncV10(new TextEncoder().encode(tokJson));
  const manifestJson = formatCanonicalV10ManifestJson({
    format: 'uorl',
    version: 10,
    trained: false,
    steps: 0,
    val_nll: 0,
    val_bpb: 0,
    weight_code: UORL_V10_WEIGHT_CODE_E8_NAME,
    expert_bpw: 2.75,
    other_tensors: 'uorl-v8-hopf-lut',
    trainer: 'test',
    trainer_commit: '0000000',
    run: 'parallel-pool-test',
    data: 'synth',
    tokenizer_sha256: tokSha,
    created_utc: '2026-12-19T00:00:00Z',
  });
  return serializeUorlV10Model({
    header: {
      version: UORL_V10_VERSION,
      numBlocks,
      dModel,
      expertInter,
      sharedInter,
      numExperts,
      topK: 2,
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
    },
    fileBytes: 0,
    embedQ8: makeI16(vocabSize * dModel, 240, rng),
    blocks: Array.from({ length: numBlocks }, () => ({
      wConv: makeI16(4 * dModel, 180, rng),
      wRotor: makeI16(4 * dModel, 180, rng),
      wShK: makeI16(qkRows * 25, 160, rng),
      wShQ: makeI16(qkRows * 25, 160, rng),
      wShOut: makeI16(dModel, 160, rng),
      routerBias: makeI16(numExperts, 120, rng),
      wAttnQ: makeBp(qkRows, dModel, rng),
      wAttnK: makeBp(qkRows, dModel, rng),
      wAttnV: makeBp(dModel, dModel, rng),
      wGate: makeBp(numExperts, dModel, rng),
      sharedUp: makeBp(0, dModel, rng),
      sharedDown: makeBp(dModel, 0, rng),
      expertsUp: [],
      expertsDown: [],
    })),
    cellCentroids: makeBp(0, dModel, rng),
    roProj: makeBp(roDim, dModel, rng),
    vocabRows: makeBp(vocabSize, roDim, rng),
    cellBiasQ8: new Int16Array(0),
    vocabBiasQ8: makeI16(vocabSize, 120, rng),
    v10Ext: {
      extBytes: 64,
      weightCode: UORL_V10_WEIGHT_CODE_E8,
      groupSize: 64,
      gscaleShift: 17,
      flags: UORL_V10_FLAG_TOKENIZER_EMBEDDED,
      trained: false,
      tokenizerEmbedded: true,
      s3Primary: false,
      stage3b: false,
      valNllX10000: 0,
      manifestBytes: manifestJson.length,
      tokenizerBytes: tokJson.length,
      bodyOffset: 4096,
      bodyBytes: 0,
      expertOffset: 0,
      expertBytes: planes.expertBytes,
    },
    v10Manifest: JSON.parse(manifestJson) as UorlV10Manifest,
    v10ManifestJson: manifestJson,
    v10EmbeddedTokenizerJson: tokJson,
    v10Experts: {
      weightCode: UORL_V10_WEIGHT_CODE_E8,
      numBlocks,
      numExperts,
      dModel,
      expertInter,
      groupsPerMatrix: gpm,
      totalGroups: tg,
      planeI,
      planeQ,
      planeG,
      padItoQ: planes.padItoQ,
      padQtoG: planes.padQtoG,
      expertBytes: planes.expertBytes,
    },
  });
}

test('P3-D UorParallelWasmPool: 4-worker parallel === sequential token-for-token parity (plus reuse & fallback)', async () => {
  const bytes = buildTinyV10ModelBytes();
  const requests = [
    { promptTokens: [1, 3, 5, 7], maxNewTokens: 20, speakerAssistant: false },
    { promptTokens: [2, 4, 6], maxNewTokens: 20, speakerAssistant: true },
    { promptTokens: [9, 10, 11, 12], maxNewTokens: 20, speakerAssistant: false },
    { promptTokens: [15, 20], maxNewTokens: 20, speakerAssistant: false },
  ];

  // Sequential reference
  const refModel = parseUorlV2Model(bytes);
  const seqExpected = requests.map((req) => {
    const st = new UorlV2RuntimeState(refModel.header);
    let pred = 0;
    for (const tok of req.promptTokens) {
      pred = forwardStepExactUorlV2(refModel, st, tok, Boolean(req.speakerAssistant));
    }
    const out = [pred];
    let cur = pred;
    for (let t = 1; t < req.maxNewTokens; t++) {
      cur = forwardStepExactUorlV2(refModel, st, cur, Boolean(req.speakerAssistant));
      out.push(cur);
    }
    return out;
  });

  // 4-worker parallel pool
  const pool = new UorParallelWasmPool(bytes, { workers: 4 });
  try {
    const res1 = await pool.runParallelBatchDecode(requests);
    assert.equal(res1.mode, 'node-worker-threads');
    assert.equal(res1.workersUsed, 4);
    assert.equal(res1.totalGeneratedTokens, 80);
    assert.ok(res1.aggregateTokensPerSec > 0);
    assert.deepEqual(res1.results, seqExpected, 'Parallel batch #1 diverged from sequential!');

    // Second batch on same pool confirms clean listener detachment / reuse
    const res2 = await pool.runParallelBatchDecode(requests);
    assert.deepEqual(res2.results, seqExpected, 'Parallel batch #2 diverged from sequential!');
  } finally {
    await pool.close();
  }

  // Fallback mode check
  const fallback = new UorParallelWasmPool(bytes, { forceMode: 'single-thread-fallback' });
  try {
    const resFb = await fallback.runParallelBatchDecode(requests);
    assert.equal(resFb.mode, 'single-thread-fallback');
    assert.equal(resFb.workersUsed, 1);
    assert.deepEqual(resFb.results, seqExpected, 'Fallback diverged from sequential!');
  } finally {
    await fallback.close();
  }
});
