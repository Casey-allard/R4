import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import test from 'node:test';
import {
  createDeterministicUorlV9Package,
  parseUorlV9Model,
  sha256HexSync,
  verifyUorlPackageManifest,
} from './uorLutWasmEngine.ts';
import {
  encodeTextGreedyHfBpe,
  parseHfTokenizerJson,
} from './uorLutLoader.ts';
import {
  generateNativeUorlReply,
  type NativeUorlLoadedSession,
} from './nativeUorlChat.ts';
import { UorlV9WasmRunner } from './uorLutWasmEngine.ts';
import {
  type GreedyContractCase,
  evaluateTokenizerContract,
  runUorlContractSuite,
} from './uorlContractTest.ts';

test('WO-04: sha256HexSync matches Node crypto SHA-256 byte-for-byte', () => {
  const vectors: Array<string | Uint8Array> = [
    '',
    'abc',
    'The quick brown fox jumps over the lazy dog',
    'UOR-R4 Hopf S^3 -> S^2 x S^1 weight code + Cl+(0,6) holonomy',
    new Uint8Array(257).map((_, i) => (i * 37 + 13) & 0xff),
  ];
  for (const input of vectors) {
    const expected = crypto.createHash('sha256').update(input).digest('hex');
    const actual = sha256HexSync(input);
    assert.equal(actual, expected);
  }
});

test('WO-04: UORL v9 package manifest SHA-256 passes intact and fails on 1-byte tamper', () => {
  const { bytes: pkg } = createDeterministicUorlV9Package({
    numBlocks: 2,
    dModel: 64,
    vocabSize: 256,
    seed: 1337,
  });
  const model = parseUorlV9Model(pkg);

  assert.equal(model.manifest?.trained, false);
  assert.equal(model.manifest?.weightEncoding, 'bitplane-2bit');
  assert.ok(model.manifest?.chatTemplate?.includes('{{prompt}}'));
  assert.ok(Array.isArray(model.manifest?.stopSequences));
  assert.ok(model.embeddedTokenizerJson && model.embeddedTokenizerJson.length > 0);

  const intact = verifyUorlPackageManifest(pkg, model);
  assert.equal(intact.valid, true);
  assert.equal(intact.mismatches.length, 0);

  // Flip 1 byte in weights payload and confirm SHA-256 verification fails
  const tamperedWeights = new Uint8Array(pkg);
  tamperedWeights[120] ^= 0x01;
  const tamperedModel = parseUorlV9Model(tamperedWeights);
  const tamperedReport = verifyUorlPackageManifest(tamperedWeights, tamperedModel);
  assert.equal(tamperedReport.valid, false);
  assert.ok(tamperedReport.mismatches.some((m) => m.includes('weightsPayload')));
});

test('WO-04: Studio greedy reply matches trainer reference character-for-character on UORL v9', async () => {
  const { bytes: pkg } = createDeterministicUorlV9Package({
    numBlocks: 2,
    dModel: 64,
    vocabSize: 256,
    seed: 4242,
  });

  // First run acts as the reference greedy transcript
  const baseline = await runUorlContractSuite({
    modelBytes: pkg,
    greedyCases: [
      { prompt: 'Explain the Hopf fibration.', maxNewTokens: 24 },
      { prompt: '2 + 2 =', maxNewTokens: 16 },
    ],
  });
  assert.equal(baseline.passed, true);
  assert.equal(baseline.greedyCases.length, 2);
  assert.ok(baseline.greedyCases[0].actualTokenIds.length > 0);

  // Second run asserts exact char-for-char and token-for-token parity against the reference
  const verified = await runUorlContractSuite({
    modelBytes: pkg,
    greedyCases: baseline.greedyCases.map((c) => ({
      prompt: c.prompt,
      maxNewTokens: c.prompt === '2 + 2 =' ? 16 : 24,
      expectedReply: c.actualReply,
      expectedTokenIds: c.actualTokenIds,
    })),
  });
  assert.equal(verified.passed, true);
  assert.equal(verified.failures.length, 0);
  for (const res of verified.greedyCases) {
    assert.equal(res.matchedChars, true);
    assert.equal(res.matchedTokenIds, true);
    assert.equal(res.firstMismatchCharIndex, null);
  }

  // Also verify live Studio chat lane (generateNativeUorlReply with repPenaltyQ8=0) matches char-for-char
  const model = parseUorlV9Model(pkg);
  const runner = new UorlV9WasmRunner(model);
  const tokenizer = model.embeddedTokenizerJson
    ? parseHfTokenizerJson(model.embeddedTokenizerJson, model.header.vocabSize)
    : null;
  const session: NativeUorlLoadedSession = {
    id: 'contract-test-v9',
    filename: 'contract-v9.uor-lut',
    version: 9,
    fileBytes: pkg.byteLength,
    archSummary: 'v9 contract fixture',
    zeroSoftmax: true,
    wasmSimdEnabled: runner.wasm.simdEnabled,
    tokenizer,
    v9Model: model,
    v9Runner: runner,
  };
  const chatReply = await generateNativeUorlReply(session, 'Explain the Hopf fibration.', {
    maxNewTokens: 24,
    repPenaltyQ8: 0,
  });
  assert.equal(chatReply.text, baseline.greedyCases[0].actualReply);
});

test('WO-04: Browser BPE encoding matches reference .uort token stream byte-for-byte', () => {
  const vocab: Record<string, number> = {
    '<pad>': 0,
    '<bos>': 1,
    '<eos>': 2,
  };
  for (let b = 33; b < 127; b++) {
    vocab[String.fromCharCode(b)] = b;
  }
  vocab['\u0120'] = 32; // GPT-2 byte-level BPE space ('Ġ')
  vocab['\u010a'] = 10; // GPT-2 byte-level BPE newline ('Ċ')
  vocab['Hopf'] = 128;
  vocab['\u0120fibration'] = 129;
  vocab['User:'] = 130;
  vocab['Assistant:'] = 131;

  const tok = parseHfTokenizerJson(JSON.stringify({ model: { vocab } }), 256);
  const sampleText = 'User: Explain Hopf fibration\nAssistant: Hopf';
  const expectedIds = encodeTextGreedyHfBpe(tok, sampleText);

  // Build an exact UORT v1 binary buffer (64-byte "UORT" header + little-endian u16 token stream)
  const uort = new Uint8Array(64 + expectedIds.length * 2);
  uort.set([0x55, 0x4f, 0x52, 0x54], 0);
  const dv = new DataView(uort.buffer);
  dv.setUint32(4, 1, true); // version = 1
  dv.setUint32(8, expectedIds.length, true); // count low u32
  dv.setUint32(12, 0, true); // count high u32
  dv.setUint32(16, 256, true); // vocab_size
  for (let i = 0; i < expectedIds.length; i++) {
    dv.setUint16(64 + i * 2, expectedIds[i], true);
  }

  const check = evaluateTokenizerContract(tok, sampleText, uort);
  assert.ok(check);
  assert.equal(check.exactMatch, true);
  assert.equal(check.roundTripExact, true);
  assert.equal(check.checkedTokens, expectedIds.length);
  assert.equal(check.firstMismatchIndex, null);

  // Corrupt 1 token in reference .uort stream and assert mismatch is caught at exact index
  dv.setUint16(64 + 2 * 2, 99, true);
  const badCheck = evaluateTokenizerContract(tok, sampleText, uort);
  assert.ok(badCheck);
  assert.equal(badCheck.exactMatch, false);
  assert.equal(badCheck.firstMismatchIndex, 2);
});

test('WO-04 (optional live checkpoint hook): validates real v18.1/v19 .uor-lut when UOR_CONTRACT_MODEL is set', async (t) => {
  const modelPath = process.env.UOR_CONTRACT_MODEL;
  if (!modelPath) {
    t.skip('Set UOR_CONTRACT_MODEL=/path/to/model.uor-lut to run against a real wick/M1 checkpoint');
    return;
  }

  const modelBytes = new Uint8Array(fs.readFileSync(modelPath));
  const externalTokenizerJson = process.env.UOR_CONTRACT_TOKENIZER
    ? fs.readFileSync(process.env.UOR_CONTRACT_TOKENIZER, 'utf8')
    : null;
  const greedyCases: GreedyContractCase[] = process.env.UOR_CONTRACT_GREEDY_LOG
    ? (JSON.parse(fs.readFileSync(process.env.UOR_CONTRACT_GREEDY_LOG, 'utf8')) as GreedyContractCase[])
    : [{ prompt: 'The quick brown fox', maxNewTokens: 32, useChatTemplate: false }];
  const referenceTextForTokenizer = process.env.UOR_CONTRACT_VAL_TEXT
    ? fs.readFileSync(process.env.UOR_CONTRACT_VAL_TEXT, 'utf8')
    : undefined;
  const referenceUortBytes = process.env.UOR_CONTRACT_VAL_UORT
    ? new Uint8Array(fs.readFileSync(process.env.UOR_CONTRACT_VAL_UORT))
    : undefined;

  const report = await runUorlContractSuite({
    modelBytes,
    externalTokenizerJson,
    greedyCases,
    referenceTextForTokenizer,
    referenceUortBytes,
  });

  assert.equal(
    report.passed,
    true,
    `Real checkpoint contract test failed: ${report.failures.join('; ')}`
  );
});
