import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createDeterministicUorlV9Package,
  UorlV9WasmRunner,
} from './uorLutWasmEngine.ts';
import {
  generateNativeUorlReply,
  runNativeUorlBenchmark,
  runStage15VerificationSuite,
  type NativeUorlLoadedSession,
} from './nativeUorlChat.ts';
import { parseNativeUorlBinaryToSession } from './loadNativeUorlFile.ts';
import {
  ASSOC_MODES_V11B,
  CONV_TAPS_V4,
  SH_L4_COUNT,
  UORL_HEADER_BYTES_V2,
  UORL_V10_VERSION,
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

test('generateNativeUorlReply streams real tokens and OTel trace from UORL v9 WASM SIMD128 binary', async () => {
  const pkg = createDeterministicUorlV9Package();
  const runner = new UorlV9WasmRunner(pkg.model);

  const session: NativeUorlLoadedSession = {
    id: 'test-uorl-v9',
    filename: 'uor-r4-v9-test.uor-lut',
    version: pkg.model.header.version,
    fileBytes: pkg.model.fileBytes,
    archSummary: 'UORL v9 test',
    zeroSoftmax: true,
    wasmSimdEnabled: runner.wasm.simdEnabled,
    tokenizer: null,
    v9Model: pkg.model,
    v9Runner: runner,
  };

  let streamedCallbacks = 0;
  let lastTokPerSec = 0;
  const result = await generateNativeUorlReply(session, 'Hello native UORL v9', {
    maxNewTokens: 16,
    onToken: (_piece, stats) => {
      streamedCallbacks += 1;
      lastTokPerSec = stats.tokensPerSec;
    },
  });

  assert.equal(streamedCallbacks > 0, true, 'should emit streamed token callbacks');
  assert.equal(result.completionTokens, streamedCallbacks);
  assert.equal(result.promptTokens > 0, true);
  assert.equal(result.trained, false);
  assert.equal(result.prefillMs > 0, true);
  assert.equal(result.decodeMs > 0, true);
  assert.equal(Number.isFinite(result.tokensPerSec) && result.tokensPerSec > 0, true);
  assert.equal(Number.isFinite(result.prefillTokensPerSec) && result.prefillTokensPerSec > 0, true);
  assert.equal(Number.isFinite(lastTokPerSec) && lastTokPerSec > 0, true);
  assert.equal(result.trace.spans.length, 2);
  assert.equal(
    result.trace.spans[0].durationUs + result.trace.spans[1].durationUs,
    result.trace.totalDurationUs
  );
  assert.equal(result.trace.spans[0].attributes['uor.trained'], false);
  assert.equal(result.trace.spans[1].attributes['uor.decode_tok_per_sec'], result.tokensPerSec);
  assert.equal(result.trace.modelId, 'uor-r4-v9-test.uor-lut');
  assert.match(result.backendLabel, /UORL v9/);
});

test('parseNativeUorlBinaryToSession + benchmark supports UORL v10 mode 10 (V11-F) with embedded tokenizer & >256 tokens', async () => {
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
  const bpBytes = (rows: number) => rows * 16 + rows * 2;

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
  hdv.setUint32(40, 10000, true);
  hdv.setUint32(44, 2400, true);
  hdv.setUint32(56, sharedInter, true);
  hdv.setUint32(60, shModes, true);

  const bodyLen =
    vocabSize * dModel * 2 +
    (CONV_TAPS_V4 * dModel + 4 * dModel + qkRows * SH_L4_COUNT * 2 + dModel + numExperts) * 2 +
    bpBytes(numHeads) +
    bpBytes(qkRows) +
    bpBytes(dModel) +
    bpBytes(numExperts) +
    bpBytes(sharedInter) +
    bpBytes(dModel) +
    bpBytes(roDim) +
    bpBytes(vocabSize) +
    vocabSize * 2;
  const body = new Uint8Array(bodyLen);

  const groupsPerMatrix = (expertInter * dModel) / 64;
  const totalGroups = numExperts * 2 * groupsPerMatrix;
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

  // Minimal byte-aligned HF tokenizer JSON where lowercase ascii ids decode cleanly
  const tokVocab: Record<string, number> = { '<pad>': 0, '<bos>': 1, '<eos>': 2 };
  for (let i = 32; i <= 126; i++) tokVocab[String.fromCharCode(i)] = i;
  const tokJson = JSON.stringify({ model: { vocab: tokVocab, merges: [] } });
  const manifest: UorlV10Manifest = {
    format: 'uorl',
    version: 10,
    trained: true,
    steps: 10000,
    val_nll: 2.4,
    val_bpb: 2.4,
    weight_code: 'e8-2level-sharehalf-g64',
    expert_bpw: 2.75,
    other_tensors: 'uorl-v8-hopf-lut',
    trainer: 'uor-r4-studio-test',
    trainer_commit: '0000000',
    run: 'v11f-mixcur-smoke',
    data: 'synthetic',
    tokenizer_sha256: sha256HexSyncV10(new TextEncoder().encode(tokJson)),
    created_utc: '2026-12-17T00:00:00Z',
  };
  const bytes = assembleUorlV10Bytes({
    headerV8Bytes: hdr,
    extFlags: withMemModeFlag(3, 10),
    valNllX10000: 24000,
    manifestJson: formatCanonicalV10ManifestJson(manifest),
    tokenizerJson: tokJson,
    bodyBytes: body,
    experts,
  });

  const session = parseNativeUorlBinaryToSession(bytes, 'v11f-m10-test.uor-lut');
  assert.equal(session.version, 10);
  assert.equal(session.memMode, 10);
  assert.equal(session.wasmSimdEnabled, true);
  assert.equal(session.fullWasmEnabled, true);
  assert.ok(session.tokenizer, 'v10 embedded tokenizer must auto-hydrate');
  assert.match(session.archSummary, /V11-F M10/);

  const reply = await generateNativeUorlReply(session, 'hi', {
    maxNewTokens: 280,
    rawPrompt: true,
    repPenaltyQ8: 0,
  });
  assert.match(reply.backendLabel, /V11-F M10/);
  assert.match(reply.backendLabel, /Full WASM SIMD128/);
  assert.ok(reply.completionTokens > 0);
  assert.ok(reply.headBetaQ8 && reply.headBetaQ8.length === numHeads);

  const bench = await runNativeUorlBenchmark(session, 32);
  assert.equal(bench.version, 10);
  assert.equal(bench.memMode, 10);
  assert.equal(bench.parityValid, true);
  assert.equal(bench.decodeTokens, 32);
  assert.ok(bench.decodeTokPerSec > 0);
  assert.ok(bench.prefillTokPerSec > 0);

  const stage15 = await runStage15VerificationSuite(session);
  assert.equal(stage15.benchmark.parityValid, true);
  assert.equal(stage15.memMode, 10);
  assert.ok(stage15.benchmark.decodeTokPerSec > 0);
  assert.ok(stage15.proseReply.length > 0);
  assert.ok(stage15.recallReply.length > 0);
  assert.equal(stage15.headBetaQ8.length, numHeads);
  assert.equal(
    stage15.head7BetaQ8,
    numHeads >= 8 ? stage15.headBetaQ8[7] : null
  );
});
