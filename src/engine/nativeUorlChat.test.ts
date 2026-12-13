import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createDeterministicUorlV9Package,
  UorlV9WasmRunner,
} from './uorLutWasmEngine.ts';
import {
  generateNativeUorlReply,
  type NativeUorlLoadedSession,
} from './nativeUorlChat.ts';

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
