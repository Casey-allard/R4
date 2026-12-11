import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ConvertedUorR4Checkpoint,
  deserializeUorR4Binary,
  serializeUorR4Binary,
  serializeUorR4BinaryChunks,
} from './convertedUorR4Model';
import { packFloatMatrixToTernaryBitPlanes } from './ternaryBitPlaneKernel';
import {
  assembleVerifiedExportBlob,
  buildVerifiedExportBlobFromCheckpoint,
  getIndexedDbChunkKey,
  normalizeAndValidateHfBinaryUrl,
  normalizeAndValidateHfDraftUrl,
  PREBUILT_UOR_R4_MODELS,
  streamRemoteUorR4ToChunkSink,
  UOR4_MAGIC_LE,
  validateUor4HeaderBytes,
} from './uorBinaryExport';

function makeTinyCheckpoint(): ConvertedUorR4Checkpoint {
  const vocabSize = 32;
  const hiddenSize = 64;
  const intermediateSize = 96;
  const numLayers = 2;
  const numAttentionHeads = 4;
  const numKeyValueHeads = 2;
  const headDim = 16;

  const makeMat = (r: number, c: number, seed: number) => {
    const f = new Float32Array(r * c);
    for (let i = 0; i < f.length; i++) f[i] = Math.sin((i + seed) * 0.41) * 0.25;
    return packFloatMatrixToTernaryBitPlanes(f, r, c, 3);
  };
  const ones = (n: number) => new Float32Array(n).fill(1);
  const vocab: Record<string, number> = {};
  for (let i = 3; i < vocabSize; i++) vocab[String.fromCharCode(94 + i)] = i;

  return {
    config: {
      modelId: 'Qwen/Qwen2.5-1.5B-Instruct',
      architecture: 'qwen2',
      vocabSize,
      hiddenSize,
      intermediateSize,
      numLayers,
      numAttentionHeads,
      numKeyValueHeads,
      headDim,
      rmsNormEps: 1e-6,
      ropeTheta: 1000000,
      maxSeqLen: 128,
      tieWordEmbeddings: true,
      numPlanes: 3,
      originalBytes: 100000,
      convertedBytes: 32000,
      avgSnrDb: 22.5,
      avgSparsity: 0.14,
    },
    tokenizerJson: {
      added_tokens: [
        { id: 0, content: '<|endoftext|>', special: true },
        { id: 1, content: '<|im_start|>', special: true },
        { id: 2, content: '<|im_end|>', special: true },
      ],
      model: { type: 'BPE', vocab, merges: [] },
    },
    embedTokens: makeMat(vocabSize, hiddenSize, 1),
    lmHead: null,
    finalNorm: ones(hiddenSize),
    layers: Array.from({ length: numLayers }, (_, l) => ({
      inputNorm: ones(hiddenSize),
      postAttnNorm: ones(hiddenSize),
      qProj: makeMat(hiddenSize, hiddenSize, 10 + l),
      kProj: makeMat(numKeyValueHeads * headDim, hiddenSize, 20 + l),
      vProj: makeMat(numKeyValueHeads * headDim, hiddenSize, 30 + l),
      oProj: makeMat(hiddenSize, hiddenSize, 40 + l),
      gateProj: makeMat(intermediateSize, hiddenSize, 50 + l),
      upProj: makeMat(intermediateSize, hiddenSize, 60 + l),
      downProj: makeMat(hiddenSize, intermediateSize, 70 + l),
    })),
  };
}

test('assembleVerifiedExportBlob reconstructs exact UOR4 binary from chunk-${i} IndexedDB keys', async () => {
  const ckpt = makeTinyCheckpoint();
  const expected = serializeUorR4Binary(ckpt);
  const streamed = serializeUorR4BinaryChunks(ckpt, 1024);

  // Simulate IndexedDB storing chunks under canonical string keys (`chunk-0`, `chunk-1`, ...)
  const idbStore = new Map<string, ArrayBuffer>();
  let idx = 0;
  for (const chunk of streamed.iterateChunks()) {
    idbStore.set(getIndexedDbChunkKey(idx), chunk.slice().buffer);
    idx++;
  }
  assert.ok(idx >= 2, 'Should span multiple chunks');

  const result = await assembleVerifiedExportBlob({
    chunkCount: idx,
    expectedTotalBytes: streamed.totalBytes,
    readChunk: async (_i, key) => idbStore.get(key),
  });

  assert.equal(result.totalBytes, expected.byteLength);
  assert.equal(result.blob.size, expected.byteLength);
  assert.equal(result.version, 1);

  const exportedBytes = new Uint8Array(await result.blob.arrayBuffer());
  assert.deepEqual(
    exportedBytes,
    expected,
    'Exported Blob must match serialized checkpoint byte-for-byte'
  );

  // Confirm UOR4 header and full deserialization round-trip
  const header = validateUor4HeaderBytes(exportedBytes.subarray(0, 16));
  assert.equal(header.magic, UOR4_MAGIC_LE);
  const restored = deserializeUorR4Binary(exportedBytes);
  assert.equal(restored.config.modelId, ckpt.config.modelId);
});

test('assembleVerifiedExportBlob fails loudly on missing/all-zero chunks instead of producing silent blank files', async () => {
  // Missing chunk (simulates the old numeric key bug where IDB returned undefined)
  await assert.rejects(
    () =>
      assembleVerifiedExportBlob({
        chunkCount: 3,
        expectedTotalBytes: 4096,
        readChunk: async () => undefined,
      }),
    /Missing offline cache chunk "chunk-0"/
  );

  // All-zero buffer (simulates corrupted/unwritten header)
  await assert.rejects(
    () =>
      assembleVerifiedExportBlob({
        chunkCount: 1,
        expectedTotalBytes: 1024,
        readChunk: async () => new Uint8Array(1024).buffer,
      }),
    /all zeros/i
  );

  // Size mismatch / truncated chunk
  const ckpt = makeTinyCheckpoint();
  const full = serializeUorR4Binary(ckpt);
  await assert.rejects(
    () =>
      assembleVerifiedExportBlob({
        chunkCount: 1,
        expectedTotalBytes: full.byteLength + 64,
        readChunk: async () => full,
      }),
    /Export size mismatch/
  );
});

test('buildVerifiedExportBlobFromCheckpoint emits valid multi-chunk UOR4 Blob without monolithic copy', async () => {
  const ckpt = makeTinyCheckpoint();
  const expected = serializeUorR4Binary(ckpt);
  const built = buildVerifiedExportBlobFromCheckpoint(ckpt, 1024);

  assert.equal(built.totalBytes, expected.byteLength);
  assert.equal(built.blob.size, expected.byteLength);
  assert.equal(built.version, 1);
  assert.ok(built.chunkCount >= 2);

  const bytes = new Uint8Array(await built.blob.arrayBuffer());
  assert.deepEqual(bytes, expected);
});

test('normalizeAndValidateHfBinaryUrl and normalizeAndValidateHfDraftUrl accept hosted Gemma-4 & Qwen presets while blocking unsafe hosts', () => {
  const gemma = PREBUILT_UOR_R4_MODELS.find((m) => m.id === 'caseyallard-gemma4-e4b-uor-r4-kl');
  const qwen = PREBUILT_UOR_R4_MODELS.find((m) => m.id === 'caseyallard-qwen25-15b-uor-r4');
  assert.ok(gemma, 'Expected Gemma-4 E4B KL hosted preset');
  assert.ok(qwen, 'Expected Qwen2.5-1.5B hosted preset');
  assert.equal(normalizeAndValidateHfBinaryUrl(gemma.url), gemma.url);
  assert.equal(normalizeAndValidateHfBinaryUrl(qwen.url), qwen.url);
  assert.equal(gemma.modelId, 'google/gemma-4-E4B-it-uor-r4-kl-step800');
  assert.equal(gemma.sizeBytes, 2_818_639_632);
  assert.ok(gemma.draftUrl);
  assert.equal(normalizeAndValidateHfDraftUrl(gemma.draftUrl), gemma.draftUrl);

  // Auto-converts /blob/ page URLs to /resolve/ download URLs
  assert.equal(
    normalizeAndValidateHfBinaryUrl(
      'https://huggingface.co/caseyallard/Qwen2.5-1.5B-Instruct-uor-r4/blob/main/Qwen_Qwen2.5-1.5B-Instruct.uor-r4.bin'
    ),
    qwen.url
  );
  assert.equal(
    normalizeAndValidateHfDraftUrl(
      'https://huggingface.co/caseyallard/gemma-4-E4B-it-uor-r4-kl/blob/main/gemma4-e4b-kl-d11-draft.json'
    ),
    gemma.draftUrl
  );

  // Accepts hf.co shorthand and owner/repo/file shorthand
  assert.equal(
    normalizeAndValidateHfBinaryUrl(
      'caseyallard/Qwen2.5-1.5B-Instruct-uor-r4/Qwen_Qwen2.5-1.5B-Instruct.uor-r4.bin'
    ),
    qwen.url
  );

  // Rejects non-HuggingFace hosts, HTTP, credentials, traversal, and non-binary/non-json extensions
  assert.throws(
    () => normalizeAndValidateHfBinaryUrl('https://evil.example.com/a/b/resolve/main/m.uor-r4.bin'),
    /huggingface\.co/i
  );
  assert.throws(
    () =>
      normalizeAndValidateHfBinaryUrl(
        'http://huggingface.co/caseyallard/repo/resolve/main/m.uor-r4.bin'
      ),
    /HTTPS/i
  );
  assert.throws(
    () =>
      normalizeAndValidateHfBinaryUrl(
        'https://user:pass@huggingface.co/caseyallard/repo/resolve/main/m.uor-r4.bin'
      ),
    /credentials/i
  );
  assert.throws(
    () =>
      normalizeAndValidateHfBinaryUrl(
        'https://huggingface.co/caseyallard/repo/resolve/main/README.md'
      ),
    /checkpoint file/i
  );
  assert.throws(
    () => normalizeAndValidateHfDraftUrl('https://evil.example.com/a/b/resolve/main/draft.json'),
    /huggingface\.co/i
  );
  assert.throws(
    () =>
      normalizeAndValidateHfDraftUrl(
        'https://huggingface.co/caseyallard/gemma-4-E4B-it-uor-r4-kl/resolve/main/README.md'
      ),
    /\.json/i
  );
});

test('streamRemoteUorR4ToChunkSink streams arbitrary network slices into fixed chunks and validates UOR4 header early', async () => {
  const ckpt = makeTinyCheckpoint();
  const fullBytes = serializeUorR4Binary(ckpt);

  // Simulate irregular network packet sizes (e.g. 777 bytes at a time)
  const mockFetch: typeof fetch = async () => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        let pos = 0;
        while (pos < fullBytes.byteLength) {
          const end = Math.min(fullBytes.byteLength, pos + 777);
          controller.enqueue(fullBytes.subarray(pos, end));
          pos = end;
        }
        controller.close();
      },
    });
    return new Response(stream, {
      status: 200,
      headers: { 'content-length': String(fullBytes.byteLength) },
    });
  };

  const storedChunks = new Map<string, Uint8Array>();
  const progressSeen: number[] = [];
  const res = await streamRemoteUorR4ToChunkSink({
    url: PREBUILT_UOR_R4_MODELS[0].url,
    chunkSize: 4096,
    fetchImpl: mockFetch,
    onChunk: async (idx, chunk) => {
      storedChunks.set(getIndexedDbChunkKey(idx), chunk.slice());
    },
    onProgress: (pct) => progressSeen.push(pct),
  });

  assert.equal(res.totalBytes, fullBytes.byteLength);
  assert.equal(res.version, 1);
  assert.equal(storedChunks.size, res.chunkCount);
  assert.ok(progressSeen.length >= 2);

  // Reassemble via assembleVerifiedExportBlob and verify byte-exact equality
  const assembled = await assembleVerifiedExportBlob({
    chunkCount: res.chunkCount,
    expectedTotalBytes: res.totalBytes,
    readChunk: async (_i, key) => storedChunks.get(key),
  });
  const finalBytes = new Uint8Array(await assembled.blob.arrayBuffer());
  assert.deepEqual(finalBytes, fullBytes);

  // Also verify fail-fast rejection when remote server returns HTML / non-UOR4 payload
  const badFetch: typeof fetch = async () =>
    new Response('<html>Not a UOR4 binary</html>', {
      status: 200,
      headers: { 'content-length': '31' },
    });

  await assert.rejects(
    () =>
      streamRemoteUorR4ToChunkSink({
        url: PREBUILT_UOR_R4_MODELS[0].url,
        chunkSize: 4096,
        fetchImpl: badFetch,
        onChunk: async () => {},
      }),
    /invalid UOR4 magic header/i
  );
});

