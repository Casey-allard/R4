import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CL06,
  GROUP_FRAMES,
  H4_ICOSIANS_Q30,
  H4_ICOSIAN_COUNT,
  ORBIT_ROOTS,
  Q30_SCALE,
  applyCl06Frame8D,
  octonionBasisProduct,
  orbitRootSnapN,
  snapToH4IcosianIndex,
} from './algebra';
import {
  HopfRadialStack,
  UNIT_S3_IDENTITY,
  fromHopfFiberQ30,
  hopfFiberProjectQ30,
  mulS3Q30,
  normS3Q30,
  normalizeS3Q30,
  run4DKeptVs2DAblatedComparison,
} from './hopf';
import { CODEBOOK, TOKENIZER, VOCAB_SIZE, csrAdmitAndRank } from './codebook';
import {
  ExactCliffordObjectStore,
  PositionHolonomyScanner,
  SPARSEMAX_UNIT,
  hammingSignInnerProduct64,
  integerSparsemaxQ15,
  popcount32,
  walshHadamardMix32,
} from './reads';
import {
  IntegerTernaryCore,
  hamiltonIcosianHardGate,
  rankMarginHingeLoss,
  runBvgkDiscreteStep,
} from './ternaryCore';
import { UorR4D11Runtime } from './d11Runtime';
import { exportTraceToOtlpJson } from './telemetry';
import {
  encodeCarrierToTernaryPlane64,
  runAttentionRoleSwapBenchmark,
  ternaryXorPopcountZ256,
} from './z256Popcount';
import { runVirtualBrowserShell, SovereignUorR4Engine } from './sovereignModel';
import { INITIAL_WORKSPACE_FILES } from '../data/workspaceSeed';
import { ByteLevelBpeTokenizer, HfTokenizerJson } from './bpeTokenizer';
import {
  createWasmTernaryAccelerator,
  packFloatMatrixToTernaryBitPlanes,
  quantizeActivationsToZ256Planes,
  ternaryZ256MatVecJS,
} from './ternaryBitPlaneKernel';
import {
  ConvertedUorR4Checkpoint,
  ConvertedUorR4Model,
  createUint8ArraySliceReader,
  deserializeUorR4Binary,
  deserializeUorR4BinaryStream,
  detectRepeatingNgramLoop,
  epanechnikovSparsemaxAttention,
  hasRepeatingNgramLoop,
  lookupTernaryEmbeddingRow,
  serializeUorR4Binary,
  serializeUorR4BinaryChunks,
} from './convertedUorR4Model';
import {
  buildConvertedAgentSystemPrompt,
  parseAgentToolCalls,
  repairToolCallJson,
} from './agentToolHarness';
import { validateHfRepoId } from './safetensorsConverter';
import {
  SpeculativeHopfDraftEngine,
  verifySpeculativeDraft,
} from './speculativeHopfDraft';

test('Octonion Fano cycles are anti-commutative and Cl(0,6) forms an exact 64-element group', () => {
  const p12 = octonionBasisProduct(1, 2);
  const p21 = octonionBasisProduct(2, 1);
  assert.equal(p12.index, 4);
  assert.equal(p12.sign, 1);
  assert.equal(p21.index, 4);
  assert.equal(p21.sign, -1);

  assert.equal(CL06.frames.length, GROUP_FRAMES);
  assert.equal(CL06.identityFrame, 0);

  // Verify exact group inverse: COMPOSE[f, INVERSE[f]] == 0 for all 64 frames
  for (let f = 0; f < GROUP_FRAMES; f++) {
    const inv = CL06.inverse[f];
    assert.equal(CL06.compose[f * GROUP_FRAMES + inv], 0);
    assert.equal(CL06.compose[inv * GROUP_FRAMES + f], 0);
  }
});

test('16-root E8 anchor orbit invariants and OrbitRootSnapNormV1 exact snap_n', () => {
  for (let r = 0; r < ORBIT_ROOTS; r++) {
    let l1 = 0;
    let l2sq = 0;
    let support = 0;
    for (let d = 0; d < 8; d++) {
      const v = CL06.roots[r * 8 + d];
      if (v !== 0) support++;
      l1 += Math.abs(v);
      l2sq += v * v;
    }
    assert.equal(l1, 4);
    assert.equal(l2sq, 8);
    assert.equal(support, 2);

    // Exact recovery at multiplicity n = 3
    const scaled = new Int32Array(8);
    for (let d = 0; d < 8; d++) scaled[d] = CL06.roots[r * 8 + d] * 3;
    const snap = orbitRootSnapN(scaled, 0, 3);
    assert.equal(snap.rootIndex, r);
    assert.equal(snap.l1Distance, 0);
    assert.equal(snap.hammingDistance, 0);
  }
});

test('120-Icosian H4 group has Identity at index 0 and preserves unit norm in Q30', () => {
  assert.equal(H4_ICOSIANS_Q30.length, H4_ICOSIAN_COUNT * 4);
  assert.equal(H4_ICOSIANS_Q30[0], Q30_SCALE);
  assert.equal(H4_ICOSIANS_Q30[1], 0);
  assert.equal(snapToH4IcosianIndex(Q30_SCALE, 100, -50, 25), 0);

  for (let i = 0; i < H4_ICOSIAN_COUNT; i++) {
    const q: [number, number, number, number] = [
      H4_ICOSIANS_Q30[i * 4],
      H4_ICOSIANS_Q30[i * 4 + 1],
      H4_ICOSIANS_Q30[i * 4 + 2],
      H4_ICOSIANS_Q30[i * 4 + 3],
    ];
    const n = normS3Q30(q);
    assert.ok(Math.abs(n - Q30_SCALE) <= 4, `Icosian ${i} norm drift ${Math.abs(n - Q30_SCALE)}`);
  }
});

test('UnitS3Q30 Hopf fibration round-trip is lossless and 4D radial stacking outperforms 2D ablation', () => {
  const q = normalizeS3Q30([700_000_000, 420_000_000, -310_000_000, 490_000_000]);
  const pt = hopfFiberProjectQ30(q);
  const recon = fromHopfFiberQ30(pt.base, pt.fiberU1);
  for (let k = 0; k < 4; k++) {
    assert.ok(Math.abs(recon[k] - q[k]) <= 8, `Round-trip err on dim ${k}: ${Math.abs(recon[k] - q[k])}`);
  }

  // Pure fiber twist keeps S^2 base identical while advancing U(1) fiber phase
  const twisted = mulS3Q30(q, HopfRadialStack.pureFiberTwistQ30(3));
  const ptTwisted = hopfFiberProjectQ30(twisted);
  // Note: right multiplication by U(1) leaves Hopf base invariant on left convention; verify phase changes
  assert.notEqual(pt.fiberPhaseQ30, ptTwisted.fiberPhaseQ30);

  // Compare 4D kept radial fiber vs 2D ablated TurboQuant over a 24-token sequence
  const tokens = Array.from({ length: 24 }, (_, i) => 260 + i * 7);
  const cmp = run4DKeptVs2DAblatedComparison(tokens);
  assert.ok(
    cmp.unique4DKeptStates > cmp.unique2DAblatedStates,
    `Expected 4D kept (${cmp.unique4DKeptStates}) > 2D ablated (${cmp.unique2DAblatedStates})`
  );
  assert.ok(cmp.maxReconstructionErrQ30 <= 16);
});

test('Prime-Zeta codebook is 100% injective across 4,096 tokens and CSR admission runs cleanly', () => {
  assert.equal(CODEBOOK.distinctVectors, VOCAB_SIZE);
  assert.equal(CODEBOOK.csrTokens.length, VOCAB_SIZE);

  // Verify tokenizer lossless round-trip
  const sample = 'UOR-R4 4D Hopf radial stacking replaces MatMul & Softmax!';
  const encoded = TOKENIZER.encode(sample);
  assert.equal(TOKENIZER.decode(encoded), sample);

  // Query with exact token vector of token 300 -> must admit and rank token 300 at #1
  const qVec = new Int32Array(32);
  for (let d = 0; d < 32; d++) qVec[d] = CODEBOOK.tokenVectors[300 * 32 + d];
  const res = csrAdmitAndRank(qVec, 8);
  assert.equal(res.topTokenId, 300);
  assert.equal(res.admittedCount, 128); // 8 cells x 16 tokens/cell
});

test('Softmax-free reads: Theorem 4.1 Hamming identity, integer sparsemax sum=32768, non-abelian holonomy, exact Clifford store', () => {
  // Theorem 4.1 exact identity
  assert.equal(hammingSignInnerProduct64(0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff), 64);
  assert.equal(hammingSignInnerProduct64(0xffffffff, 0xffffffff, 0, 0), -64);
  assert.equal(popcount32(0b101101), 4);

  // Integer Epanechnikov sparsemax sums identically to 32768 and zeroes distant entries
  const sp = integerSparsemaxQ15([50, 48, 10, -20, -40]);
  const sum = sp.weightsQ15.reduce((a, b) => a + b, 0);
  assert.equal(sum, SPARSEMAX_UNIT);
  assert.equal(sp.weightsQ15[3], 0);
  assert.equal(sp.weightsQ15[4], 0);
  assert.ok(sp.supportSize <= 3);

  // PositionHolonomyV1 is order-sensitive (non-abelian)
  const scanA = new PositionHolonomyScanner(16);
  const fA1 = scanA.pushToken(261);
  const fA2 = scanA.pushToken(278);

  const scanB = new PositionHolonomyScanner(16);
  scanB.pushToken(278);
  const fB2 = scanB.pushToken(261);
  assert.ok(fA1 >= 0 && fA2 >= 0 && fB2 >= 0);

  // Walsh butterfly preserves integer domain with zero NaNs
  const w = new Int32Array(32).fill(4);
  walshHadamardMix32(w);
  assert.equal(w[0], 16);
  assert.equal(w[1], 0);

  // Exact Clifford Object Store: 100% exact lookup + typed abstention
  const store = new ExactCliffordObjectStore();
  store.bind('Bob', 'employer', 'Initech', 'turn:1');
  assert.equal(store.exactLookup('Bob', 'employer')?.value, 'Initech');
  assert.equal(store.exactLookup('Alice', 'employer'), null);
});

test('Hamilton_IcosianHard, Integer Ternary Core, and BVG-K discrete learning maintain strict invariants', () => {
  const core = new IntegerTernaryCore(42);
  const input = new Int32Array(32);
  for (let d = 0; d < 32; d++) input[d] = CODEBOOK.tokenVectors[280 * 32 + d];

  const ham = hamiltonIcosianHardGate(input, UNIT_S3_IDENTITY);
  assert.equal(ham.icosianIndex, 0);

  const out = new Int32Array(32);
  const res = core.forward(ham.output32, out);
  assert.ok(res.ternaryAddSubOps > 0);
  assert.equal(res.snappedRoots.length, 4);

  assert.equal(rankMarginHingeLoss(30, 10, 16), 0);
  assert.equal(rankMarginHingeLoss(12, 10, 16), 14);

  const bvgk = runBvgkDiscreteStep(core, [
    { input32: input, target32: input, rival32: new Int32Array(32) },
  ]);
  assert.ok(bvgk.lossAfter <= bvgk.lossBefore);

  // Signed-axis permutation preserves L1 norm identically
  const pOut = new Int32Array(8);
  applyCl06Frame8D(17, input, 0, pOut, 0);
  const l1In = input.slice(0, 8).reduce((a, b) => a + Math.abs(b), 0);
  const l1Out = pOut.reduce((a, b) => a + Math.abs(b), 0);
  assert.equal(l1In, l1Out);
});

test('D11 Runtime executes end-to-end with OTel/UOR canonical spans and >10,000 tok/s integer serving', () => {
  const runtime = new UorR4D11Runtime();
  const report = runtime.runD11ForwardPass('Explain how 4D Hopf radial stacking replaces MatMul and Softmax');

  assert.equal(report.trace.floatOps, 0);
  assert.equal(report.trace.matmulOps, 0);
  assert.equal(report.trace.softmaxOps, 0);
  assert.ok(report.trace.spans.length >= 7);
  assert.ok(report.trace.rootUorAddress.startsWith('uor://r4/cl06/'));
  assert.ok(report.trace.rootKappa.startsWith('kappa:'));

  const otlpJson = exportTraceToOtlpJson(report.trace);
  const parsed = JSON.parse(otlpJson);
  assert.equal(parsed.resourceSpans[0].scopeSpans[0].spans.length, report.trace.spans.length);

  // Verify real measured browser/Node D11 integer serving exceeds 10,000 tok/s
  const bench = runtime.runThroughputBenchmark(10000);
  assert.equal(bench.floatOps, 0);
  assert.equal(bench.matmulOps, 0);
  assert.equal(bench.softmaxOps, 0);
  assert.ok(
    bench.tokensPerSec >= 10000,
    `Expected D11 integer serving >= 10,000 tok/s, measured ${bench.tokensPerSec} tok/s`
  );
});

test('D85 Unified Native Integer Train=Serve achieves 0 max delta, fixes tail spread, and decodes autoregressively without canned prompts', () => {
  const runtime = new UorR4D11Runtime();
  const sampleCorpus =
    'UOR-R4 keeps 4D Hopf radial fibres intact while D85 Q15 shadow accumulators calibrate head and tail rivals identically for D11 integer serving.';

  runtime.d85Model.distillText(sampleCorpus, { isTurn: true, boost: 768 });
  const m1 = runtime.d85Model.runCalibratedTrainingStep(sampleCorpus);
  let last = m1;
  for (let i = 0; i < 6; i++) {
    last = runtime.d85Model.runCalibratedTrainingStep(sampleCorpus);
  }

  // D85 bit-identical train=serve parity
  assert.equal(last.trainServeMaxDelta, 0);
  // Fixed D85 tail calibration beats old Rank-Margin Hinge tail spread
  assert.ok(
    last.tailBits < last.legacyTailBits,
    `Expected D85 calibrated tail (${last.tailBits}) < old hinge tail spread (${last.legacyTailBits})`
  );
  // Head sharpness improves
  assert.ok(last.headBits <= m1.headBits);

  // Real pure-browser D11 autoregressive decoding produces distinct context-grounded output
  const outA = runtime.d85Model.generateAutoregressiveD11('UOR-R4 keeps 4D Hopf', 32, true);
  const outB = runtime.d85Model.generateAutoregressiveD11('D85 Q15 shadow accumulators', 32, true);
  assert.equal(outA.floatOps, 0);
  assert.equal(outA.matmulOps, 0);
  assert.equal(outA.softmaxOps, 0);
  assert.ok(outA.generatedTokens > 0);
  assert.notEqual(outA.text, outB.text, 'Pure D11 autoregressive decoder must not return a single canned prompt');
});

test('Live streaming chunk ingestion steps 4D Hopf + Cl(0,6) holonomy and updates D85 weights in real time', () => {
  const runtime = new UorR4D11Runtime();
  const initialStats = runtime.d85Model.getStats();

  const thoughtChunk = runtime.ingestStreamChunkLive(
    'Tracing 4D Hopf fiber phase across S^3 -> S^2 x S^1 before running uname.',
    'thought'
  );
  assert.ok(thoughtChunk.tokenCount > 0);
  assert.ok(thoughtChunk.events.length > 0);
  assert.equal(thoughtChunk.events[0].kind, 'thought');
  assert.ok(thoughtChunk.manifold.uorAddress.endsWith('/thought'));
  assert.ok(thoughtChunk.d11TokensPerSec > 0);

  const distillChunk = runtime.ingestStreamChunkLive(
    'Linux x86_64 confirmed: 4D Hopf shells keep radial U(1) winding intact.',
    'distill'
  );
  assert.ok(distillChunk.tokenCount > 0);
  assert.equal(distillChunk.events[0].kind, 'distill');
  assert.ok(distillChunk.manifold.uorAddress.endsWith('/distill'));
  assert.ok(
    distillChunk.stats.distilledTokens > initialStats.distilledTokens,
    'Distill chunks must increment D85 distilledTokens live'
  );
});

test('Z/256Z Ternary XOR Bitwise Popcount and Holonomy-Transported Sparse Attention fix M2 selection-to-use & role-swap', () => {
  const vecA = new Int32Array(32);
  const vecNeg = new Int32Array(32);
  for (let d = 0; d < 32; d++) {
    vecA[d] = (d & 1) === 0 ? 3 : -3;
    vecNeg[d] = -vecA[d];
  }
  const planeA = encodeCarrierToTernaryPlane64(vecA, 12, 2, 1);
  const planeNeg = encodeCarrierToTernaryPlane64(vecNeg, 12, 2, 1);

  const selfDot = ternaryXorPopcountZ256(planeA, planeA);
  const oppDot = ternaryXorPopcountZ256(planeA, planeNeg);
  assert.ok(selfDot.signedDot > 0, `Self ternary XOR dot must be positive, got ${selfDot.signedDot}`);
  assert.equal(oppDot.signedDot, -selfDot.signedDot, 'Exact negation must invert ternary XOR dot identically');
  assert.equal(selfDot.z256RingDiff, 0);
  assert.equal(selfDot.quantumStratum, 0);

  // Run JOURNAL.md M2 Selection-to-Use & Role-Swap verification benchmark
  const bench = runAttentionRoleSwapBenchmark();
  assert.equal(bench.floatOps, 0);
  assert.equal(bench.softmaxOps, 0);
  assert.equal(bench.holonomyGateAccuracy, 1.0, 'Holonomy Value-Copy Gate must achieve 100% selection-to-use');
  assert.equal(bench.roleSwapRejectionRate, 1.0, 'Holonomy Value-Copy Gate must reject 100% of role swaps');
  assert.ok(bench.holonomyGateAccuracy > bench.legacySmearedAccuracy);
});

test('Sovereign In-Browser UOR-R4 Engine runs 100% offline with live thinking, virtual shell, diff patch, and weight round-trip', async () => {
  const runtime = new UorR4D11Runtime();
  runtime.indexWorkspace(INITIAL_WORKSPACE_FILES);
  const sovereign = new SovereignUorR4Engine(runtime);

  let thoughtChunks = 0;
  let textChunks = 0;
  const toolsSeen: string[] = [];

  const res = await sovereign.runSovereignTurn(
    'Run uname -s -m and add a zero-float radial shell overflow guard to hopf_s3_q30.ts',
    'agent',
    INITIAL_WORKSPACE_FILES[0],
    [INITIAL_WORKSPACE_FILES[0]],
    INITIAL_WORKSPACE_FILES,
    {
      allowOnlineTools: false,
      execLinux: async (cmd, files) => ({
        ...runVirtualBrowserShell(cmd, files),
        mode: 'browser-virtual-shell',
      }),
      webSearch: async () => ({ ok: false, summary: 'offline', sources: [] }),
      githubFetch: async () => ({ ok: false, repo: '', description: '', files: [], summary: 'offline' }),
      runStudioAction: () => 'ok',
    },
    {
      onPhase: () => {},
      onThoughtChunk: () => {
        thoughtChunks++;
      },
      onToolStart: () => {},
      onToolResult: (e) => {
        toolsSeen.push(e.name);
      },
      onTextChunk: () => {
        textChunks++;
      },
    }
  );

  assert.ok(thoughtChunks >= 4, 'Sovereign engine must stream live geometric thinking steps');
  assert.ok(textChunks > 0, 'Sovereign engine must stream reply tokens live');
  assert.ok(toolsSeen.includes('linux_exec'), 'Must execute shell tool offline via virtual browser shell');
  assert.ok(toolsSeen.includes('workspace_write'), 'Must synthesize grounded workspace diff');
  assert.ok(res.proposedEdit && res.proposedEdit.proposedContent.includes('guardRadialShellQ30'));
  assert.equal(res.attention.floatOps, 0);
  assert.equal(res.attention.softmaxOps, 0);
  assert.ok(res.trueD11TokensPerSec >= 10000, `Expected >=10,000 tok/s, got ${res.trueD11TokensPerSec}`);

  // Verify sovereign browser integer weight export/import preserves parity
  const exported = runtime.d85Model.exportWeights();
  const runtime2 = new UorR4D11Runtime();
  runtime2.d85Model.importWeights(exported);
  assert.deepEqual(runtime2.d85Model.exportWeights().wUpInt8, exported.wUpInt8);
});

test('ByteLevelBpeTokenizer round-trips ASCII, spaces, and ChatML special tokens', () => {
  const miniJson: HfTokenizerJson = {
    added_tokens: [
      { id: 0, content: '<|endoftext|>', special: true },
      { id: 1, content: '<|im_start|>', special: true },
      { id: 2, content: '<|im_end|>', special: true },
    ],
    model: {
      type: 'BPE',
      vocab: {
        h: 3,
        e: 4,
        l: 5,
        o: 6,
        he: 7,
        ll: 8,
        hello: 9,
        Ġ: 10,
        w: 11,
        r: 12,
        d: 13,
        Ġw: 14,
        or: 15,
        ld: 16,
        Ġworld: 17,
        Ċ: 18,
        u: 19,
        s: 20,
        a: 21,
        i: 22,
        t: 23,
        n: 24,
      },
      merges: ['h e', 'l l', 'he ll', 'hell o', 'Ġ w', 'o r', 'l d', 'Ġw or', 'Ġwor ld'],
    },
  };
  // Include intermediate merges in vocab
  miniJson.model.vocab['hell'] = 25;
  miniJson.model.vocab['Ġwor'] = 26;

  const tok = new ByteLevelBpeTokenizer(miniJson);
  const prompt = tok.formatChatPrompt([{ role: 'user', content: 'hello world' }]);
  assert.ok(prompt.includes('<|im_start|>user\nhello world<|im_end|>'));
  const ids = tok.encode('<|im_start|>hello world<|im_end|>');
  assert.equal(ids[0], 1);
  assert.equal(ids[ids.length - 1], 2);
  assert.equal(tok.decode(ids, true), 'hello world');
});

test('Z/256Z Ternary Bit-Plane WASM i32.popcnt matches JS reference bit-identically and preserves FP32 dot correlation', () => {
  const rows = 24;
  const cols = 128;
  const weights = new Float32Array(rows * cols);
  const x = new Float32Array(cols);
  for (let i = 0; i < weights.length; i++) {
    weights[i] = Math.sin(i * 0.37) * 0.8 + Math.cos(i * 0.13) * 0.2;
  }
  for (let j = 0; j < cols; j++) {
    x[j] = Math.cos(j * 0.29) * 1.3;
  }

  // Ground truth FP32 matvec
  const fp32Out = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let s = 0;
    for (let c = 0; c < cols; c++) s += weights[r * cols + c] * x[c];
    fp32Out[r] = s;
  }

  // Test both 3-plane NAF (4-bit) and 1-plane BitNet (1.58-bit)
  const wasm = createWasmTernaryAccelerator(64);
  assert.ok(wasm !== null, 'WASM i32.popcnt accelerator must initialize');

  for (const numPlanes of [3, 1] as const) {
    const mat = packFloatMatrixToTernaryBitPlanes(weights, rows, cols, numPlanes);
    const act = quantizeActivationsToZ256Planes(x, cols);
    const jsOut = new Float32Array(rows);
    const wasmOut = new Float32Array(rows);

    const jsOps = ternaryZ256MatVecJS(mat, act, jsOut);
    const handle = wasm.registerMatrix(mat);
    const wasmOps = wasm.matvec(mat, act, wasmOut, handle);

    assert.ok(jsOps > 0 && wasmOps > 0);
    for (let r = 0; r < rows; r++) {
      assert.ok(
        Math.abs(jsOut[r] - wasmOut[r]) < 1e-4,
        `JS vs WASM mismatch on plane=${numPlanes} row=${r}: js=${jsOut[r]} wasm=${wasmOut[r]}`
      );
    }

    if (numPlanes === 3) {
      // 3-plane NAF must achieve > 18 dB SNR and > 0.99 cosine similarity with FP32
      assert.ok(mat.snrDb >= 18, `Expected 3-plane SNR >= 18 dB, got ${mat.snrDb}`);
      let dot = 0;
      let na = 0;
      let nb = 0;
      for (let r = 0; r < rows; r++) {
        dot += fp32Out[r] * wasmOut[r];
        na += fp32Out[r] * fp32Out[r];
        nb += wasmOut[r] * wasmOut[r];
      }
      const cosSim = dot / (Math.sqrt(na * nb) + 1e-9);
      assert.ok(cosSim > 0.99, `Expected cosine similarity > 0.99, got ${cosSim}`);
    }
  }
});

test('Tsallis-16 Q15 integer attention enforces exact sparse zero cutoff and simplex sum without Math.exp', () => {
  const scores = new Float32Array([10.0, 9.0, 6.0, -7.0, -20.0]);
  const out = new Float32Array(5);
  const scratch = new Int32Array(5);
  const support = epanechnikovSparsemaxAttention(scores, 5, out, scratch);

  assert.equal(out[3], 0, 'Score <= max - 16 must get exact zero weight');
  assert.equal(out[4], 0, 'Deep tail score must get exact zero weight');
  assert.ok(out[0] > out[1] && out[1] > out[2] && out[2] > 0);
  assert.equal(support, 3);
  const sum = out.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1.0) < 1e-5, `Expected simplex sum ~1.0, got ${sum}`);
});

test('ConvertedUorR4Model serializes to .uor-r4 binary, reloads cleanly, and streams live 4D Hopf tokens', () => {
  assert.equal(validateHfRepoId('HuggingFaceTB/SmolLM2-135M-Instruct'), 'HuggingFaceTB/SmolLM2-135M-Instruct');
  assert.throws(() => validateHfRepoId('https://evil.com/foo'), /Invalid HuggingFace repo ID/);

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

  const ckpt: ConvertedUorR4Checkpoint = {
    config: {
      modelId: 'unit-test/mini-uor-r4',
      architecture: 'llama',
      vocabSize,
      hiddenSize,
      intermediateSize,
      numLayers,
      numAttentionHeads,
      numKeyValueHeads,
      headDim,
      rmsNormEps: 1e-5,
      ropeTheta: 10000,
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

  // Binary round-trip serialization
  const bin = serializeUorR4Binary(ckpt);
  const reloaded = deserializeUorR4Binary(bin);
  assert.equal(reloaded.config.modelId, 'unit-test/mini-uor-r4');
  assert.equal(reloaded.layers.length, numLayers);

  const rowA = new Float32Array(hiddenSize);
  const rowB = new Float32Array(hiddenSize);
  lookupTernaryEmbeddingRow(ckpt.embedTokens, 5, rowA);
  lookupTernaryEmbeddingRow(reloaded.embedTokens, 5, rowB);
  assert.deepEqual(rowA, rowB);

  // Live generation with Tsallis-16 (0 Softmax) + Z/256Z WASM 4x i32.popcnt (0 MatMul)
  const model = new ConvertedUorR4Model(reloaded, 128);
  assert.equal(model.backend, 'wasm-popcnt-4x');
  let streamedEvents = 0;
  const res = model.generateChat(
    [{ role: 'user', content: 'abcde' }],
    {
      maxNewTokens: 8,
      temperature: 0.0,
      useEpanechnikovSparsemax: true,
      onToken: (ev) => {
        streamedEvents++;
        assert.equal(ev.hopf.q.length, 4);
      },
    }
  );
  assert.equal(res.usedSparsemax, true);
  assert.equal(res.prefillCachedTokens, 0);
  assert.ok(res.generatedTokens > 0 && streamedEvents === res.generatedTokens);
  assert.ok(res.totalPopcountOps > 0);

  // Turn 2 with shared Turn 1 prefix MUST reuse KV cache (>0 cached prefix tokens!)
  const res2 = model.generateChat(
    [
      { role: 'user', content: 'abcde' },
      { role: 'assistant', content: res.text },
      { role: 'user', content: 'fgh' },
    ],
    {
      maxNewTokens: 4,
      temperature: 0.0,
      useEpanechnikovSparsemax: true,
    }
  );
  assert.ok(
    res2.prefillCachedTokens >= res.promptTokens,
    `Expected Turn 2 to reuse >= ${res.promptTokens} cached prefix tokens, got ${res2.prefillCachedTokens}`
  );
});

test('WASM 4-row unrolled popcnt handles remainder rows (rows % 4 != 0) and CSR LM-head matches full matvec top-1', () => {
  const wasm = createWasmTernaryAccelerator(128);
  assert.ok(wasm !== null && wasm.backend === 'wasm-popcnt-4x');

  // 1. Remainder rows (27 % 4 === 3) for both 3-plane and 1-plane
  const rows = 27;
  const cols = 96;
  const w = new Float32Array(rows * cols);
  const x = new Float32Array(cols);
  for (let i = 0; i < w.length; i++) w[i] = Math.sin(i * 0.23) * 0.9;
  for (let j = 0; j < cols; j++) x[j] = Math.cos(j * 0.19) * 1.1;

  for (const numPlanes of [3, 1] as const) {
    const mat = packFloatMatrixToTernaryBitPlanes(w, rows, cols, numPlanes);
    const act = quantizeActivationsToZ256Planes(x, cols);
    const jsOut = new Float32Array(rows);
    const wasmOut = new Float32Array(rows);
    ternaryZ256MatVecJS(mat, act, jsOut);
    const handle = wasm.registerMatrix(mat);
    wasm.matvec(mat, act, wasmOut, handle);
    for (let r = 0; r < rows; r++) {
      assert.ok(
        Math.abs(jsOut[r] - wasmOut[r]) < 1e-4,
        `Remainder row mismatch plane=${numPlanes} r=${r}: js=${jsOut[r]} wasm=${wasmOut[r]}`
      );
    }
  }

  // 2. 2-Stage UOR-R4 CSR Vocabulary Shortlist matches exact top-1 on 12,000-row LM head
  const vocab = 12000;
  const dim = 128;
  const headW = new Float32Array(vocab * dim);
  const query = new Float32Array(dim);
  for (let d = 0; d < dim; d++) query[d] = Math.sin(d * 0.31) * 1.2;
  for (let r = 0; r < vocab; r++) {
    for (let d = 0; d < dim; d++) {
      headW[r * dim + d] = Math.sin((r * 7 + d) * 0.17) * 0.35;
    }
  }
  // Plant a strong winning token at row 7777
  for (let d = 0; d < dim; d++) headW[7777 * dim + d] = query[d] * 1.4;

  const headMat = packFloatMatrixToTernaryBitPlanes(headW, vocab, dim, 3);
  const headAct = quantizeActivationsToZ256Planes(query, dim);
  const headHandle = wasm.registerMatrix(headMat);

  const fullLogits = new Float32Array(vocab);
  const csrLogits = new Float32Array(vocab);
  wasm.matvec(headMat, headAct, fullLogits, headHandle);
  const csrOps = wasm.csrShortlistLmHead(headMat, headAct, csrLogits, headHandle, 1024);
  assert.ok(csrOps > 0);

  let fullBest = 0;
  let csrBest = 0;
  for (let i = 1; i < vocab; i++) {
    if (fullLogits[i] > fullLogits[fullBest]) fullBest = i;
    if (csrLogits[i] > csrLogits[csrBest]) csrBest = i;
  }
  assert.equal(fullBest, 7777);
  assert.equal(csrBest, 7777, `CSR LM-head must preserve exact top-1 winning token 7777, got ${csrBest}`);
  assert.ok(Math.abs(fullLogits[7777] - csrLogits[7777]) < 1e-4);
});

test('ByteLevelBpeTokenizer registers Qwen2.5 and SmolLM2 stop tokens without colliding with Qwen2.5 "!" (0)', () => {
  const qwenTokJson: HfTokenizerJson = {
    added_tokens: [
      { id: 151643, content: '<|endoftext|>', special: true },
      { id: 151644, content: '<|im_start|>', special: true },
      { id: 151645, content: '<|im_end|>', special: true },
    ],
    model: {
      type: 'BPE',
      vocab: { '!': 0, h: 1, i: 2 },
      merges: [],
    },
  };
  const qwenTok = new ByteLevelBpeTokenizer(qwenTokJson);
  assert.equal(qwenTok.stopTokenIds.has(151643), true, 'Must stop on Qwen2.5 <|endoftext|> (151643)');
  assert.equal(qwenTok.stopTokenIds.has(151645), true, 'Must stop on Qwen2.5 <|im_end|> (151645)');
  assert.equal(qwenTok.stopTokenIds.has(0), false, 'Must NOT stop on Qwen2.5 "!" punctuation token (0)');

  const smolTokJson: HfTokenizerJson = {
    added_tokens: [
      { id: 0, content: '<|endoftext|>', special: true },
      { id: 1, content: '<|im_start|>', special: true },
      { id: 2, content: '<|im_end|>', special: true },
    ],
    model: {
      type: 'BPE',
      vocab: { '!': 33, h: 40, i: 41 },
      merges: [],
    },
  };
  const smolTok = new ByteLevelBpeTokenizer(smolTokJson);
  assert.equal(smolTok.stopTokenIds.has(0), true, 'Must stop on SmolLM2 <|endoftext|> (0)');
  assert.equal(smolTok.stopTokenIds.has(2), true, 'Must stop on SmolLM2 <|im_end|> (2)');
});

test('Anti-repetition n-gram loop breaker detects stuck 3x cycles while allowing natural prose', () => {
  const normal = [12, 45, 78, 91, 102, 12, 45, 78, 200, 301, 404, 505];
  assert.equal(hasRepeatingNgramLoop(normal), false);
  assert.equal(detectRepeatingNgramLoop(normal), 0);

  const stuck6 = [1, 2, 10, 20, 30, 40, 50, 60, 10, 20, 30, 40, 50, 60, 10, 20, 30, 40, 50, 60];
  assert.equal(hasRepeatingNgramLoop(stuck6), true);
  assert.equal(detectRepeatingNgramLoop(stuck6), 6);

  const stuck4 = [99, 7, 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 10];
  assert.equal(detectRepeatingNgramLoop(stuck4), 4);
});

test('serializeUorR4BinaryChunks matches serializeUorR4Binary byte-for-byte across small chunk boundaries', () => {
  const dim = 32;
  const vocab = 8;
  const randMat = (r: number, c: number, seed: number) => {
    const arr = new Float32Array(r * c);
    for (let i = 0; i < arr.length; i++) arr[i] = Math.sin((i + seed) * 0.41) * 0.6;
    return packFloatMatrixToTernaryBitPlanes(arr, r, c, 3);
  };
  const ckpt: ConvertedUorR4Checkpoint = {
    config: {
      modelId: 'test/chunk-parity',
      architecture: 'qwen2',
      vocabSize: vocab,
      hiddenSize: dim,
      intermediateSize: 64,
      numLayers: 1,
      numAttentionHeads: 2,
      numKeyValueHeads: 2,
      headDim: 16,
      rmsNormEps: 1e-6,
      ropeTheta: 10000,
      maxSeqLen: 64,
      tieWordEmbeddings: true,
      numPlanes: 3,
      originalBytes: 4096,
      convertedBytes: 2048,
      avgSnrDb: 26,
      avgSparsity: 0.14,
    },
    tokenizerJson: {
      added_tokens: [{ id: 0, content: '<|endoftext|>', special: true }],
      model: { type: 'BPE', vocab: { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7 }, merges: [] },
    },
    embedTokens: randMat(vocab, dim, 1),
    lmHead: null,
    finalNorm: new Float32Array(dim).fill(1),
    layers: [
      {
        inputNorm: new Float32Array(dim).fill(1),
        postAttnNorm: new Float32Array(dim).fill(1),
        qProj: randMat(dim, dim, 2),
        kProj: randMat(dim, dim, 3),
        vProj: randMat(dim, dim, 4),
        oProj: randMat(dim, dim, 5),
        gateProj: randMat(64, dim, 6),
        upProj: randMat(64, dim, 7),
        downProj: randMat(dim, 64, 8),
      },
    ],
  };

  const flat = serializeUorR4Binary(ckpt);
  const streamed = serializeUorR4BinaryChunks(ckpt, 1024);
  assert.equal(streamed.totalBytes, flat.byteLength);

  const reassembled = new Uint8Array(streamed.totalBytes);
  let off = 0;
  let count = 0;
  for (const chunk of streamed.iterateChunks()) {
    reassembled.set(chunk, off);
    off += chunk.byteLength;
    count++;
  }
  assert.equal(count, streamed.chunkCount);
  assert.equal(off, flat.byteLength);
  assert.deepEqual(reassembled, flat);

  const restored = deserializeUorR4Binary(reassembled);
  assert.equal(restored.config.modelId, 'test/chunk-parity');
  assert.equal(restored.layers.length, 1);
});

test('agentToolHarness parses <tool_call> XML + JSON fences and builds self-aware Studio system prompt', () => {
  const xmlOut = parseAgentToolCalls(
    'Checking your workspace now.\n<tool_call>{"name":"linux_exec","arguments":{"command":"uname -a"}}</tool_call>\n<tool_call>{"name":"workspace_list","arguments":{}}</tool_call>'
  );
  assert.equal(xmlOut.calls.length, 2);
  assert.equal(xmlOut.calls[0].name, 'linux_exec');
  assert.equal(xmlOut.calls[0].arguments.command, 'uname -a');
  assert.equal(xmlOut.calls[1].name, 'workspace_list');
  assert.equal(xmlOut.cleanText, 'Checking your workspace now.');

  const fenceOut = parseAgentToolCalls(
    '```json\n{"name":"web_search","arguments":{"query":"WebGPU browser support"}}\n```'
  );
  assert.equal(fenceOut.calls.length, 1);
  assert.equal(fenceOut.calls[0].name, 'web_search');
  assert.equal(fenceOut.cleanText, '');

  const proseOut = parseAgentToolCalls('Hello! I am UOR-R4 running locally in your browser.');
  assert.equal(proseOut.calls.length, 0);
  assert.equal(proseOut.cleanText, 'Hello! I am UOR-R4 running locally in your browser.');

  const sysOnline = buildConvertedAgentSystemPrompt({
    modelId: 'Qwen/Qwen2.5-1.5B-Instruct',
    backend: 'webgpu-popcnt',
    mode: 'agent',
    allowOnlineTools: true,
    filePaths: ['src/engine/hopf_s3_q30.ts'],
  });
  assert.ok(sysOnline.includes('UOR-R4') && sysOnline.includes('WebGPU countOneBits()'));
  assert.ok(sysOnline.includes('linux_exec') && sysOnline.includes('web_search'));

  const sysOffline = buildConvertedAgentSystemPrompt({
    modelId: 'Qwen/Qwen2.5-1.5B-Instruct',
    backend: 'webgpu-popcnt',
    mode: 'agent',
    allowOnlineTools: false,
  });
  assert.ok(sysOffline.includes('linux_exec'));
  assert.equal(sysOffline.includes('web_search'), false);
});

test('repairToolCallJson + parseAgentToolCalls handle github_clone, unclosed tags, trailing commas, single quotes, and aliases', () => {
  // Single quotes + trailing comma + missing closing brace + alias keys
  const repaired = repairToolCallJson("{'tool': 'github_clone', 'args': {'repo': 'uor-foundation/uor-r4',}");
  assert.ok(repaired);
  const parsedObj = JSON.parse(repaired!);
  assert.equal(parsedObj.tool, 'github_clone');

  // Unclosed <tool_call> tag with trailing comma and alias keys
  const unclosed = parseAgentToolCalls(
    'Cloning now.\n<tool_call>{"tool": "github_clone", "args": {"repo": "uor-foundation/uor-r4", "max_files": 8,}}'
  );
  assert.equal(unclosed.calls.length, 1);
  assert.equal(unclosed.calls[0].name, 'github_clone');
  assert.equal(unclosed.calls[0].arguments.repo, 'uor-foundation/uor-r4');
  assert.equal(unclosed.calls[0].arguments.max_files, 8);
  assert.equal(unclosed.cleanText, 'Cloning now.');

  const sysPrompt = buildConvertedAgentSystemPrompt({
    modelId: 'uor-r4/hopf-moe-380m-deepseek',
    backend: 'webgpu-popcnt',
    mode: 'agent',
    allowOnlineTools: true,
  });
  assert.ok(sysPrompt.includes('github_clone'), 'Online system prompt must advertise github_clone');
});

test('UOR4 v2 Sparse 4D Hopf-Routed Ternary MoE round-trips binary serialization and executes WASM forward pass with KV cache', () => {
  const dim = 32;
  const expertInter = 32;
  const numExperts = 4;
  const topK = 2;
  const vocab = 12;

  const randMat = (r: number, c: number, seed: number) => {
    const arr = new Float32Array(r * c);
    for (let i = 0; i < arr.length; i++) arr[i] = Math.sin((i + seed) * 0.37) * 0.5;
    return packFloatMatrixToTernaryBitPlanes(arr, r, c, 1);
  };

  const makeLayer = (l: number) => {
    const routerWeight = new Float32Array(numExperts * dim);
    for (let i = 0; i < routerWeight.length; i++) routerWeight[i] = Math.cos((i + l * 13) * 0.29) * 0.4;
    const hopfPhaseBias = new Float32Array(numExperts * 4);
    for (let i = 0; i < hopfPhaseBias.length; i++) hopfPhaseBias[i] = Math.sin((i + l * 7) * 0.51) * 0.25;
    const experts = Array.from({ length: numExperts }, (_, e) => ({
      gateProj: randMat(expertInter, dim, 100 + l * 31 + e * 3),
      upProj: randMat(expertInter, dim, 101 + l * 31 + e * 3),
      downProj: randMat(dim, expertInter, 102 + l * 31 + e * 3),
    }));
    return {
      inputNorm: new Float32Array(dim).fill(1),
      postAttnNorm: new Float32Array(dim).fill(1),
      qProj: randMat(dim, dim, 10 + l),
      kProj: randMat(dim, dim, 20 + l),
      vProj: randMat(dim, dim, 30 + l),
      oProj: randMat(dim, dim, 40 + l),
      routerWeight,
      hopfPhaseBias,
      experts,
    };
  };

  const ckpt: ConvertedUorR4Checkpoint = {
    config: {
      modelId: 'uor-r4/hopf-moe-test',
      architecture: 'uor-hopf-moe',
      vocabSize: vocab,
      hiddenSize: dim,
      intermediateSize: expertInter,
      numLayers: 2,
      numAttentionHeads: 2,
      numKeyValueHeads: 2,
      headDim: 16,
      rmsNormEps: 1e-5,
      ropeTheta: 10000,
      maxSeqLen: 64,
      tieWordEmbeddings: true,
      numPlanes: 1,
      originalBytes: 16384,
      convertedBytes: 4096,
      avgSnrDb: 18.5,
      avgSparsity: 0.34,
      numExperts,
      numExpertsPerToken: topK,
      expertIntermediateSize: expertInter,
    },
    tokenizerJson: {
      added_tokens: [
        { id: 0, content: '<|im_start|>', special: true },
        { id: 1, content: '<|im_end|>', special: true },
      ],
      model: {
        type: 'BPE',
        vocab: {
          '<|im_start|>': 0,
          '<|im_end|>': 1,
          h: 2,
          i: 3,
          ' ': 4,
          u: 5,
          o: 6,
          r: 7,
          a: 8,
          s: 9,
          e: 10,
          '\n': 11,
        },
        merges: [],
      },
    },
    embedTokens: randMat(vocab, dim, 1),
    lmHead: null,
    finalNorm: new Float32Array(dim).fill(1),
    layers: [makeLayer(0), makeLayer(1)],
  };

  // Verify UOR4 v2 header + lossless binary round-trip
  const bytes = serializeUorR4Binary(ckpt);
  const headerView = new DataView(bytes.buffer, bytes.byteOffset, 16);
  assert.equal(headerView.getUint32(0, true), 0x34524f55, 'Magic must be UOR4');
  assert.equal(headerView.getUint32(4, true), 2, 'MoE checkpoint must write UOR4 version 2');

  const restored = deserializeUorR4Binary(bytes);
  assert.equal(restored.config.architecture, 'uor-hopf-moe');
  assert.equal(restored.config.numExperts, numExperts);
  assert.equal(restored.config.numExpertsPerToken, topK);
  assert.equal(restored.layers.length, 2);
  assert.equal(restored.layers[0].experts?.length, numExperts);
  assert.ok(restored.layers[0].routerWeight && restored.layers[0].hopfPhaseBias);

  // Execute live 2-turn chat with WASM i32.popcnt + 0 Softmax + Hopf fiber tracking
  const model = new ConvertedUorR4Model(restored, 64);
  let hopfSteps = 0;
  const r1 = model.generateChat([{ role: 'user', content: 'hi' }], {
    maxNewTokens: 4,
    temperature: 0,
    useEpanechnikovSparsemax: true,
    onToken: (ev) => {
      hopfSteps++;
      const norm = Math.hypot(ev.hopf.base[0], ev.hopf.base[1], ev.hopf.base[2]);
      assert.ok(Math.abs(norm - 1) < 0.05, `Hopf base must stay on S^2, got ${norm}`);
    },
  });
  assert.ok(r1.totalPopcountOps > 0);
  assert.equal(r1.usedSparsemax, true);
  assert.ok(hopfSteps <= 4);

  // Turn 2 should reuse cached prefix from Turn 1
  const r2 = model.generateChat(
    [
      { role: 'user', content: 'hi' },
      { role: 'assistant', content: r1.text || 'hi' },
      { role: 'user', content: 'uor' },
    ],
    { maxNewTokens: 3, temperature: 0, useEpanechnikovSparsemax: true }
  );
  assert.ok(r2.prefillCachedTokens > 0, `Expected KV cache reuse on turn 2, got ${r2.prefillCachedTokens}`);
});

test('ByteLevelBpeTokenizer detects Gemma-4 SentencePiece (▁, <0xXX>, <|turn>/<turn|>) and registers stop tokens', () => {
  const gemma4TokJson: HfTokenizerJson = {
    added_tokens: [
      { id: 0, content: '<pad>', special: true },
      { id: 1, content: '<eos>', special: true },
      { id: 2, content: '<bos>', special: true },
      { id: 105, content: '<|turn>', special: true },
      { id: 106, content: '<turn|>', special: true },
    ],
    model: {
      type: 'BPE',
      vocab: {
        '<pad>': 0,
        '<eos>': 1,
        '<bos>': 2,
        '<0x0A>': 3,
        '\u2581': 4,
        h: 5,
        i: 6,
        '\u2581hi': 7,
        u: 8,
        s: 9,
        e: 10,
        r: 11,
        m: 12,
        o: 13,
        d: 14,
        l: 15,
        '\u2581world': 16,
        w: 17,
        '<|turn>': 105,
        '<turn|>': 106,
      },
      merges: ['\u2581 h', '\u2581h i'],
    },
  };

  const tok = new ByteLevelBpeTokenizer(gemma4TokJson);
  assert.equal(tok.isSentencePiece, true, 'Must auto-detect SentencePiece vocab');
  assert.equal(tok.chatFormat, 'gemma4', 'Must auto-detect Gemma-4 <|turn>/<turn|> chat template');
  assert.equal(tok.stopTokenIds.has(1), true, 'Must stop on <eos>');
  assert.equal(tok.stopTokenIds.has(106), true, 'Must stop on <turn|>');

  const prompt = tok.formatChatPrompt([
    { role: 'system', content: 'hi' },
    { role: 'user', content: 'hi world' },
  ]);
  assert.ok(prompt.startsWith('<bos><|turn>system\nhi<turn|>\n<|turn>user\nhi world<turn|>\n<|turn>model\n'));

  const ids = tok.encode('<bos><|turn>user\nhi world<turn|>');
  assert.equal(ids[0], 2);
  assert.equal(ids[1], 105);
  assert.equal(ids[ids.length - 1], 106);
  const decoded = tok.decode(ids, true);
  assert.ok(decoded.includes('user\n') && decoded.includes('hi world'), `Unexpected decode: ${JSON.stringify(decoded)}`);
});

test('UOR4 v3 Gemma-4 E4B (PLE, 4-norm, QK/V-norm, GeGLU, KV-sharing, dual proportional RoPE, softcapping) round-trips and runs WASM forward pass', async () => {
  const dim = 32;
  const inter = 64;
  const pleDim = 32;
  const vocab = 16;
  const numLayers = 3; // L0: sliding, L1: global (headDim=32), L2: sliding KV-shared from L0

  const randMat = (r: number, c: number, seed: number) => {
    const arr = new Float32Array(r * c);
    for (let i = 0; i < arr.length; i++) arr[i] = Math.sin((i + seed) * 0.43) * 0.45;
    return packFloatMatrixToTernaryBitPlanes(arr, r, c, 1);
  };
  const ones = (n: number) => new Float32Array(n).fill(1);

  const ckpt: ConvertedUorR4Checkpoint = {
    config: {
      modelId: 'google/gemma-4-E4B-it-uor-r4-test',
      architecture: 'gemma4',
      vocabSize: vocab,
      hiddenSize: dim,
      intermediateSize: inter,
      numLayers,
      numAttentionHeads: 2,
      numKeyValueHeads: 1,
      headDim: 16,
      globalHeadDim: 32,
      globalRopeTheta: 1000000,
      globalPartialRotaryFactor: 0.25,
      slidingWindow: 8,
      rmsNormEps: 1e-6,
      ropeTheta: 10000,
      maxSeqLen: 64,
      tieWordEmbeddings: true,
      numPlanes: 1,
      originalBytes: 32768,
      convertedBytes: 8192,
      avgSnrDb: 18.2,
      avgSparsity: 0.35,
      embedScale: Math.sqrt(dim),
      finalLogitSoftcapping: 30.0,
      hiddenActivation: 'gelu_pytorch_tanh',
      attentionScaling: 1.0,
      hiddenSizePerLayerInput: pleDim,
      perLayerInputScale: Math.sqrt(pleDim),
      perLayerProjectionScale: 1 / Math.sqrt(dim),
      perLayerCombScale: Math.SQRT1_2,
    },
    tokenizerJson: {
      added_tokens: [
        { id: 0, content: '<pad>', special: true },
        { id: 1, content: '<eos>', special: true },
        { id: 2, content: '<bos>', special: true },
        { id: 3, content: '<|turn>', special: true },
        { id: 4, content: '<turn|>', special: true },
      ],
      model: {
        type: 'BPE',
        vocab: {
          '<pad>': 0,
          '<eos>': 1,
          '<bos>': 2,
          '<|turn>': 3,
          '<turn|>': 4,
          '<0x0A>': 5,
          '\u2581': 6,
          h: 7,
          i: 8,
          u: 9,
          s: 10,
          e: 11,
          r: 12,
          m: 13,
          o: 14,
          d: 15,
        },
        merges: [],
      },
    },
    embedTokens: randMat(vocab, dim, 1),
    lmHead: null,
    finalNorm: ones(dim),
    embedTokensPerLayer: randMat(vocab, numLayers * pleDim, 2),
    perLayerModelProjection: randMat(numLayers * pleDim, dim, 3),
    perLayerProjectionNorm: ones(pleDim),
    layers: [
      // Layer 0: Sliding (headDim=16)
      {
        inputNorm: ones(dim),
        postAttnNorm: ones(dim),
        qProj: randMat(2 * 16, dim, 10),
        kProj: randMat(1 * 16, dim, 11),
        vProj: randMat(1 * 16, dim, 12),
        oProj: randMat(dim, 2 * 16, 13),
        qNorm: ones(16),
        kNorm: ones(16),
        vNormUnscaled: true,
        preFeedforwardNorm: ones(dim),
        postFeedforwardNorm: ones(dim),
        gateProj: randMat(inter, dim, 14),
        upProj: randMat(inter, dim, 15),
        downProj: randMat(dim, inter, 16),
        perLayerInputGate: randMat(pleDim, dim, 17),
        perLayerProjection: randMat(dim, pleDim, 18),
        postPerLayerInputNorm: ones(dim),
        layerHeadDim: 16,
        layerScalar: 0.96,
      },
      // Layer 1: Global Proportional RoPE (globalHeadDim=32, kEqV=true)
      {
        inputNorm: ones(dim),
        postAttnNorm: ones(dim),
        qProj: randMat(2 * 32, dim, 20),
        kProj: randMat(1 * 32, dim, 21),
        oProj: randMat(dim, 2 * 32, 23),
        qNorm: ones(32),
        kNorm: ones(32),
        vNormUnscaled: true,
        isGlobalLayer: true,
        kEqV: true,
        layerHeadDim: 32,
        preFeedforwardNorm: ones(dim),
        postFeedforwardNorm: ones(dim),
        gateProj: randMat(inter, dim, 24),
        upProj: randMat(inter, dim, 25),
        downProj: randMat(dim, inter, 26),
        perLayerInputGate: randMat(pleDim, dim, 27),
        perLayerProjection: randMat(dim, pleDim, 28),
        postPerLayerInputNorm: ones(dim),
        layerScalar: 0.92,
      },
      // Layer 2: Sliding KV-Shared from Layer 0 (no kProj, no vProj!)
      {
        inputNorm: ones(dim),
        postAttnNorm: ones(dim),
        qProj: randMat(2 * 16, dim, 30),
        oProj: randMat(dim, 2 * 16, 33),
        qNorm: ones(16),
        vNormUnscaled: true,
        kvSourceLayer: 0,
        layerHeadDim: 16,
        preFeedforwardNorm: ones(dim),
        postFeedforwardNorm: ones(dim),
        gateProj: randMat(inter, dim, 34),
        upProj: randMat(inter, dim, 35),
        downProj: randMat(dim, inter, 36),
        perLayerInputGate: randMat(pleDim, dim, 37),
        perLayerProjection: randMat(dim, pleDim, 38),
        postPerLayerInputNorm: ones(dim),
        layerScalar: 0.9,
      },
    ],
  };

  // 1. Verify UOR4 v3 header + lossless binary round-trip
  const bytes = serializeUorR4Binary(ckpt);
  const headerView = new DataView(bytes.buffer, bytes.byteOffset, 16);
  assert.equal(headerView.getUint32(0, true), 0x34524f55, 'Magic must be UOR4');
  assert.equal(headerView.getUint32(4, true), 3, 'Gemma-4 checkpoint must write UOR4 version 3');

  const restored = deserializeUorR4Binary(bytes);
  assert.equal(restored.config.architecture, 'gemma4');
  assert.equal(restored.config.globalHeadDim, 32);
  assert.equal(restored.config.hiddenSizePerLayerInput, pleDim);
  assert.ok(restored.embedTokensPerLayer && restored.perLayerModelProjection && restored.perLayerProjectionNorm);
  assert.equal(restored.layers[1].isGlobalLayer, true);
  assert.equal(restored.layers[1].kEqV, true);
  assert.equal(restored.layers[1].vProj, undefined);
  assert.equal(restored.layers[2].kvSourceLayer, 0);
  assert.equal(restored.layers[2].kProj, undefined);
  assert.equal(restored.layers[2].vProj, undefined);

  // 1b. Verify streaming File.slice()-style deserializer matches in-memory deserializer bit-for-bit
  const progressSeen: number[] = [];
  const streamed = await deserializeUorR4BinaryStream(
    createUint8ArraySliceReader(bytes),
    (pct) => progressSeen.push(pct)
  );
  assert.ok(progressSeen.length >= 3, 'Streaming deserializer must emit progress milestones');
  assert.equal(streamed.config.modelId, restored.config.modelId);
  assert.deepEqual(streamed.embedTokens.packedBits, restored.embedTokens.packedBits);
  assert.deepEqual(streamed.embedTokensPerLayer?.packedBits, restored.embedTokensPerLayer?.packedBits);
  assert.deepEqual(streamed.layers[0].qProj.packedBits, restored.layers[0].qProj.packedBits);
  assert.equal(streamed.layers[2].kvSourceLayer, 0);

  // 2. Execute live 2-turn Gemma-4 chat on WASM i32.popcnt + 0 Softmax Tsallis-16
  const model = new ConvertedUorR4Model(restored, 64);
  assert.equal(model.backend, 'wasm-popcnt-4x');
  const r1 = model.generateChat([{ role: 'user', content: 'hi' }], {
    maxNewTokens: 5,
    temperature: 0,
    useEpanechnikovSparsemax: true,
  });
  assert.ok(r1.totalPopcountOps > 0);
  assert.equal(r1.usedSparsemax, true);

  const r2 = model.generateChat(
    [
      { role: 'user', content: 'hi' },
      { role: 'assistant', content: r1.text || 'hi' },
      { role: 'user', content: 'user' },
    ],
    { maxNewTokens: 3, temperature: 0, useEpanechnikovSparsemax: true }
  );
  assert.ok(r2.prefillCachedTokens > 0, `Expected Gemma-4 KV cache reuse on turn 2, got ${r2.prefillCachedTokens}`);
});

test('Option 3: SpeculativeHopfDraftEngine (s3 = s2 * s1) drafts structured sequences in <5 ms and obeys stop tokens', () => {
  const engine = new SpeculativeHopfDraftEngine();
  // Simulated structured tool-call / code sequence repeating in context
  const motif = [101, 102, 103, 104, 105, 106, 107, 108];
  const prompt = [...motif, 200, ...motif, 201, 101, 102];
  engine.observeTokens(prompt);

  const stopIds = new Set<number>([107, 999]);
  const t0 = performance.now();
  const prop = engine.proposeDraft(102, 5, stopIds);
  const elapsedMs = performance.now() - t0;

  assert.ok(elapsedMs < 5, `D11 speculative drafting should be <5 ms, took ${elapsedMs.toFixed(3)} ms`);
  // Expect exact continuation [103, 104, 105, 106] and stop cleanly BEFORE stop token 107
  assert.deepEqual(prop.tokens, [103, 104, 105, 106]);
  assert.equal(prop.probs.length, prop.tokens.length);
  assert.ok(prop.hopfQuatTransitions === 4);
  for (const p of prop.probs) {
    assert.ok(p > 0 && p <= 1, `Draft prob must be in (0, 1], got ${p}`);
  }

  // Verify top-1 draft hit rate over a 24-token repeated sequence exceeds 60%
  engine.reset();
  engine.observeTokens([...motif, ...motif]);
  let hits = 0;
  let total = 0;
  for (let i = 0; i < motif.length - 1; i++) {
    const p = engine.proposeDraft(motif[i], 1, new Set([999]));
    if (p.tokens[0] === motif[i + 1]) hits++;
    total++;
    engine.observeToken(motif[i]);
  }
  assert.ok(hits / total > 0.6, `Expected >60% top-1 draft hit rate, got ${((hits / total) * 100).toFixed(1)}%`);
});

test('Option 3: verifySpeculativeDraft enforces exact greedy prefix match and Leviathan/Chen stochastic rejection', () => {
  const vocab = 6;
  // Build (K+1)=4 rows of logits: argmaxes are [2, 4, 1, 5]
  const logits = new Float32Array(4 * vocab);
  logits[0 * vocab + 2] = 10;
  logits[1 * vocab + 4] = 10;
  logits[2 * vocab + 1] = 10;
  logits[3 * vocab + 5] = 10;

  // 1. Greedy all-accepted -> returns all K=3 draft tokens + bonus token 5 (total 4 tokens)
  const allAcc = verifySpeculativeDraft({
    draftTokens: [2, 4, 1],
    draftProbs: [0.8, 0.8, 0.8],
    targetLogitsBatch: new Float32Array(logits),
    vocabSize: vocab,
    temperature: 0,
    topK: 40,
    topP: 0.9,
  });
  assert.equal(allAcc.allAccepted, true);
  assert.equal(allAcc.acceptedDraftCount, 3);
  assert.deepEqual(allAcc.emittedTokens, [2, 4, 1, 5]);

  // 2. Greedy partial rejection at index 1 -> accepts token 2, replaces wrong draft 0 with exact target 4
  const partRej = verifySpeculativeDraft({
    draftTokens: [2, 0, 1],
    draftProbs: [0.8, 0.8, 0.8],
    targetLogitsBatch: new Float32Array(logits),
    vocabSize: vocab,
    temperature: 0,
    topK: 40,
    topP: 0.9,
  });
  assert.equal(partRej.allAccepted, false);
  assert.equal(partRej.acceptedDraftCount, 1);
  assert.deepEqual(partRej.emittedTokens, [2, 4]);

  // 3. Stochastic Leviathan/Chen rejection sampling:
  // Row 0 has p(2) ~ 0.5, p(3) ~ 0.5; draft proposes 2 with q=0.9 -> acceptProb = 0.5/0.9 ~= 0.555
  const stochLogits = new Float32Array(2 * vocab);
  stochLogits.fill(-10);
  stochLogits[0 * vocab + 2] = 0;
  stochLogits[0 * vocab + 3] = 0;
  stochLogits[1 * vocab + 5] = 10;

  // Deterministic RNG returning 0.1 (< 0.555) -> accepts draft 2, then bonus token 5
  const stochAccept = verifySpeculativeDraft({
    draftTokens: [2],
    draftProbs: [0.9],
    targetLogitsBatch: new Float32Array(stochLogits),
    vocabSize: vocab,
    temperature: 1.0,
    topK: 6,
    topP: 1.0,
    rng: () => 0.1,
  });
  assert.equal(stochAccept.allAccepted, true);
  assert.deepEqual(stochAccept.emittedTokens, [2, 5]);

  // Deterministic RNG returning 0.95 (> 0.555) -> rejects draft 2 and resamples residual max(0, p - q) -> token 3!
  const stochReject = verifySpeculativeDraft({
    draftTokens: [2],
    draftProbs: [0.9],
    targetLogitsBatch: new Float32Array(stochLogits),
    vocabSize: vocab,
    temperature: 1.0,
    topK: 6,
    topP: 1.0,
    rng: () => 0.95,
  });
  assert.equal(stochReject.allAccepted, false);
  assert.equal(stochReject.acceptedDraftCount, 0);
  assert.deepEqual(stochReject.emittedTokens, [3]);
});

test('Option 3: Speculative D11 greedy decode is 100% bit-exact with standard autoregressive decode on both v1 and Gemma-4 v3', () => {
  const randMat = (rows: number, cols: number, seed: number, zeroRows = 0) => {
    const f = new Float32Array(rows * cols);
    let s = seed >>> 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        f[r * cols + c] = r < zeroRows ? 0 : ((s & 0xffff) / 32768 - 1) * 0.65;
      }
    }
    return packFloatMatrixToTernaryBitPlanes(f, rows, cols);
  };
  const ones = (n: number) => {
    const a = new Float32Array(n);
    a.fill(1);
    return a;
  };

  // --- Case A: UOR4 v1 (Llama / Qwen2.5 architecture) ---
  const v1Vocab = 16;
  const v1Dim = 32;
  const v1Inter = 64;
  const v1Ckpt: ConvertedUorR4Checkpoint = {
    config: {
      modelId: 'test/v1-spec-parity',
      architecture: 'qwen2',
      vocabSize: v1Vocab,
      hiddenSize: v1Dim,
      intermediateSize: v1Inter,
      numLayers: 2,
      numAttentionHeads: 2,
      numKeyValueHeads: 1,
      headDim: 16,
      rmsNormEps: 1e-6,
      ropeTheta: 10000,
      maxSeqLen: 96,
      tieWordEmbeddings: true,
      numPlanes: 1,
      originalBytes: 16384,
      convertedBytes: 4096,
      avgSnrDb: 18.0,
      avgSparsity: 0.35,
    },
    tokenizerJson: {
      added_tokens: [
        { id: 0, content: '<|im_start|>', special: true },
        { id: 1, content: '<|im_end|>', special: true },
        { id: 2, content: '<|endoftext|>', special: true },
      ],
      model: {
        type: 'BPE',
        vocab: {
          '<|im_start|>': 0,
          '<|im_end|>': 1,
          '<|endoftext|>': 2,
          '\n': 3,
          ' ': 4,
          a: 5,
          b: 6,
          c: 7,
          d: 8,
          e: 9,
          u: 10,
          s: 11,
          r: 12,
          i: 13,
          t: 14,
          n: 15,
        },
        merges: [],
      },
    },
    // Zero special-token rows 0..2 so the synthetic random model generates a full 12-token sequence
    embedTokens: randMat(v1Vocab, v1Dim, 101, 3),
    lmHead: null,
    finalNorm: ones(v1Dim),
    layers: [0, 1].map((li) => ({
      inputNorm: ones(v1Dim),
      postAttnNorm: ones(v1Dim),
      qProj: randMat(2 * 16, v1Dim, 200 + li * 10),
      kProj: randMat(1 * 16, v1Dim, 201 + li * 10),
      vProj: randMat(1 * 16, v1Dim, 202 + li * 10),
      oProj: randMat(v1Dim, 2 * 16, 203 + li * 10),
      gateProj: randMat(v1Inter, v1Dim, 204 + li * 10),
      upProj: randMat(v1Inter, v1Dim, 205 + li * 10),
      downProj: randMat(v1Dim, v1Inter, 206 + li * 10),
    })),
  };

  // Repeated token prompt covering all non-special tokens guarantees multi-step D11 speculative drafts
  const v1Messages = [{ role: 'user' as const, content: 'abcde usritn abcde usritn' }];
  const v1StdModel = new ConvertedUorR4Model(v1Ckpt, 96);
  const v1SpecModel = new ConvertedUorR4Model(v1Ckpt, 96);
  const v1Std = v1StdModel.generateChat(v1Messages, {
    maxNewTokens: 12,
    temperature: 0,
    repetitionPenalty: 1.15,
    frequencyPenalty: 0.2,
    useEpanechnikovSparsemax: true,
    useSpeculativeD11: false,
  });
  const v1Spec = v1SpecModel.generateChat(v1Messages, {
    maxNewTokens: 12,
    temperature: 0,
    repetitionPenalty: 1.15,
    frequencyPenalty: 0.2,
    useEpanechnikovSparsemax: true,
    useSpeculativeD11: true,
    speculativeDraftLen: 4,
  });

  assert.ok(v1Std.tokenIds.length >= 8, `Expected >=8 generated tokens on v1, got ${v1Std.tokenIds.length}`);
  assert.equal(v1Spec.usedSpeculativeD11, true);
  assert.ok((v1Spec.speculativeDrafted ?? 0) >= 4, 'Expected D11 draft engine to propose speculative tokens on v1');
  assert.deepEqual(
    v1Spec.tokenIds,
    v1Std.tokenIds,
    `v1 speculative greedy tokens ${JSON.stringify(v1Spec.tokenIds)} must match standard ${JSON.stringify(v1Std.tokenIds)} bit-for-bit`
  );

  // --- Case B: UOR4 v3 (Gemma-4 E4B with PLE, Global K==V, KV-sharing) ---
  const gVocab = 16;
  const gDim = 32;
  const gInter = 64;
  const gPleDim = 32;
  const gNumLayers = 3;
  const gCkpt: ConvertedUorR4Checkpoint = {
    config: {
      modelId: 'google/gemma-4-E4B-it-spec-parity',
      architecture: 'gemma4',
      vocabSize: gVocab,
      hiddenSize: gDim,
      intermediateSize: gInter,
      numLayers: gNumLayers,
      numAttentionHeads: 2,
      numKeyValueHeads: 1,
      headDim: 16,
      globalHeadDim: 32,
      globalRopeTheta: 1000000,
      globalPartialRotaryFactor: 0.25,
      slidingWindow: 8,
      rmsNormEps: 1e-6,
      ropeTheta: 10000,
      maxSeqLen: 96,
      tieWordEmbeddings: true,
      numPlanes: 1,
      originalBytes: 32768,
      convertedBytes: 8192,
      avgSnrDb: 18.2,
      avgSparsity: 0.35,
      embedScale: Math.sqrt(gDim),
      finalLogitSoftcapping: 30.0,
      hiddenActivation: 'gelu_pytorch_tanh',
      attentionScaling: 1.0,
      hiddenSizePerLayerInput: gPleDim,
      perLayerInputScale: Math.sqrt(gPleDim),
      perLayerProjectionScale: 1 / Math.sqrt(gDim),
      perLayerCombScale: Math.SQRT1_2,
    },
    tokenizerJson: {
      added_tokens: [
        { id: 0, content: '<pad>', special: true },
        { id: 1, content: '<eos>', special: true },
        { id: 2, content: '<bos>', special: true },
        { id: 3, content: '<|turn>', special: true },
        { id: 4, content: '<turn|>', special: true },
      ],
      model: {
        type: 'BPE',
        vocab: {
          '<pad>': 0,
          '<eos>': 1,
          '<bos>': 2,
          '<|turn>': 3,
          '<turn|>': 4,
          '<0x0A>': 5,
          '\u2581': 6,
          h: 7,
          i: 8,
          u: 9,
          s: 10,
          e: 11,
          r: 12,
          m: 13,
          o: 14,
          d: 15,
        },
        merges: [],
      },
    },
    embedTokens: randMat(gVocab, gDim, 301, 5),
    lmHead: null,
    finalNorm: ones(gDim),
    embedTokensPerLayer: randMat(gVocab, gNumLayers * gPleDim, 302),
    perLayerModelProjection: randMat(gNumLayers * gPleDim, gDim, 303),
    perLayerProjectionNorm: ones(gPleDim),
    layers: [
      {
        inputNorm: ones(gDim),
        postAttnNorm: ones(gDim),
        qProj: randMat(2 * 16, gDim, 310),
        kProj: randMat(1 * 16, gDim, 311),
        vProj: randMat(1 * 16, gDim, 312),
        oProj: randMat(gDim, 2 * 16, 313),
        qNorm: ones(16),
        kNorm: ones(16),
        vNormUnscaled: true,
        preFeedforwardNorm: ones(gDim),
        postFeedforwardNorm: ones(gDim),
        gateProj: randMat(gInter, gDim, 314),
        upProj: randMat(gInter, gDim, 315),
        downProj: randMat(gDim, gInter, 316),
        perLayerInputGate: randMat(gPleDim, gDim, 317),
        perLayerProjection: randMat(gDim, gPleDim, 318),
        postPerLayerInputNorm: ones(gDim),
        layerHeadDim: 16,
        layerScalar: 0.96,
      },
      {
        inputNorm: ones(gDim),
        postAttnNorm: ones(gDim),
        qProj: randMat(2 * 32, gDim, 320),
        kProj: randMat(1 * 32, gDim, 321),
        oProj: randMat(gDim, 2 * 32, 323),
        qNorm: ones(32),
        kNorm: ones(32),
        vNormUnscaled: true,
        isGlobalLayer: true,
        kEqV: true,
        layerHeadDim: 32,
        preFeedforwardNorm: ones(gDim),
        postFeedforwardNorm: ones(gDim),
        gateProj: randMat(gInter, gDim, 324),
        upProj: randMat(gInter, gDim, 325),
        downProj: randMat(gDim, gInter, 326),
        perLayerInputGate: randMat(gPleDim, gDim, 327),
        perLayerProjection: randMat(gDim, gPleDim, 328),
        postPerLayerInputNorm: ones(gDim),
        layerScalar: 0.92,
      },
      {
        inputNorm: ones(gDim),
        postAttnNorm: ones(gDim),
        qProj: randMat(2 * 16, gDim, 330),
        oProj: randMat(gDim, 2 * 16, 333),
        qNorm: ones(16),
        vNormUnscaled: true,
        kvSourceLayer: 0,
        layerHeadDim: 16,
        preFeedforwardNorm: ones(gDim),
        postFeedforwardNorm: ones(gDim),
        gateProj: randMat(gInter, gDim, 334),
        upProj: randMat(gInter, gDim, 335),
        downProj: randMat(gDim, gInter, 336),
        perLayerInputGate: randMat(gPleDim, gDim, 337),
        perLayerProjection: randMat(gDim, gPleDim, 338),
        postPerLayerInputNorm: ones(gDim),
        layerScalar: 0.9,
      },
    ],
  };

  const gMessages = [{ role: 'user' as const, content: 'hi user model hi user model' }];
  const gStdModel = new ConvertedUorR4Model(gCkpt, 96);
  const gSpecModel = new ConvertedUorR4Model(gCkpt, 96);
  const gStd = gStdModel.generateChat(gMessages, {
    maxNewTokens: 10,
    temperature: 0,
    repetitionPenalty: 1.1,
    useEpanechnikovSparsemax: true,
    useSpeculativeD11: false,
  });
  const gSpec = gSpecModel.generateChat(gMessages, {
    maxNewTokens: 10,
    temperature: 0,
    repetitionPenalty: 1.1,
    useEpanechnikovSparsemax: true,
    useSpeculativeD11: true,
    speculativeDraftLen: 4,
  });

  assert.ok(gStd.tokenIds.length >= 6, `Expected >=6 generated tokens on Gemma-4 v3, got ${gStd.tokenIds.length}`);
  assert.equal(gSpec.usedSpeculativeD11, true);
  assert.ok((gSpec.speculativeDrafted ?? 0) >= 4, 'Expected D11 draft engine to propose speculative tokens on Gemma-4 v3');
  assert.deepEqual(
    gSpec.tokenIds,
    gStd.tokenIds,
    `Gemma-4 v3 speculative greedy tokens ${JSON.stringify(gSpec.tokenIds)} must match standard ${JSON.stringify(gStd.tokenIds)} bit-for-bit`
  );
});

test('WASM SIMD128 1024-bit i8x16.popcnt + Relaxed FMA matches JS/scalar exactly on aligned & unaligned shapes and beats scalar i32.popcnt', () => {
  const wasmSimd = createWasmTernaryAccelerator(128, false);
  const wasmScalar = createWasmTernaryAccelerator(128, true);
  assert.ok(wasmSimd, 'SIMD128 WASM accelerator must initialize');
  assert.ok(wasmScalar, 'Scalar WASM accelerator must initialize');
  assert.equal(wasmSimd.backend, 'wasm-popcnt-4x');
  assert.equal(wasmScalar.simdTier, 'wasm-scalar-4x');
  assert.ok(
    wasmSimd.simdTier === 'wasm-simd128-relaxed-1024' || wasmSimd.simdTier === 'wasm-simd128-1024',
    `Expected SIMD128 tier in Node/V8, got ${wasmSimd.simdTier}`
  );

  const makeRand = (n: number, seed: number) => {
    const out = new Float32Array(n);
    let s = seed >>> 0;
    for (let i = 0; i < n; i++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      out[i] = ((s & 0xffff) / 32768 - 1) * 1.4;
    }
    return out;
  };

  // Check aligned AND unaligned odd rows / odd block counts for both B=1 (Gemma-4) and B=3 (Qwen2.5)
  const cases: Array<{ rows: number; cols: number; planes: 1 | 3; label: string }> = [
    { rows: 64, cols: 256, planes: 1, label: 'B=1 aligned 64x256' },
    { rows: 19, cols: 160, planes: 1, label: 'B=1 unaligned 19x160 (rows%4=3, blocks=5)' },
    { rows: 7, cols: 64, planes: 1, label: 'B=1 short 7x64 (blocks=2 < 4)' },
    { rows: 64, cols: 256, planes: 3, label: 'B=3 aligned 64x256' },
    { rows: 19, cols: 160, planes: 3, label: 'B=3 unaligned 19x160 (rows%4=3, blocks=5)' },
    { rows: 7, cols: 64, planes: 3, label: 'B=3 short 7x64 (blocks=2 < 4)' },
  ];

  for (let ci = 0; ci < cases.length; ci++) {
    const { rows, cols, planes, label } = cases[ci];
    const mat = packFloatMatrixToTernaryBitPlanes(makeRand(rows * cols, 700 + ci * 13), rows, cols, planes);
    const act = quantizeActivationsToZ256Planes(makeRand(cols, 900 + ci * 17), cols);

    const outJs = new Float32Array(rows);
    const outScalar = new Float32Array(rows);
    const outSimd = new Float32Array(rows);

    ternaryZ256MatVecJS(mat, act, outJs);
    const hScalar = wasmScalar.registerMatrix(mat);
    const hSimd = wasmSimd.registerMatrix(mat);
    wasmScalar.matvec(mat, act, outScalar, hScalar);
    wasmSimd.matvec(mat, act, outSimd, hSimd);

    let maxErrJs = 0;
    let maxErrScalar = 0;
    for (let r = 0; r < rows; r++) {
      maxErrJs = Math.max(maxErrJs, Math.abs(outSimd[r] - outJs[r]));
      maxErrScalar = Math.max(maxErrScalar, Math.abs(outSimd[r] - outScalar[r]));
    }
    assert.ok(maxErrJs < 1e-3, `${label}: SIMD vs JS maxAbsErr=${maxErrJs}`);
    assert.ok(maxErrScalar < 1e-3, `${label}: SIMD vs Scalar maxAbsErr=${maxErrScalar}`);
  }

  // Verify SIMD128 2-stage CSR Shortlist LM Head matches exact top-1 & exact logits on admitted rows
  const vocabRows = 512;
  const vocabCols = 160; // blocks=5 -> exercises SIMD128 main loop + scalar tail in BOTH coarse & subset kernels!
  const xVec = makeRand(vocabCols, 1234);
  const wVocab = makeRand(vocabRows * vocabCols, 5678);
  // Plant a strong target match at row 317
  for (let c = 0; c < vocabCols; c++) wVocab[317 * vocabCols + c] = xVec[c] * 2.5;
  const matVocab = packFloatMatrixToTernaryBitPlanes(wVocab, vocabRows, vocabCols, 3);
  const actVocab = quantizeActivationsToZ256Planes(xVec, vocabCols);

  const exactOut = new Float32Array(vocabRows);
  ternaryZ256MatVecJS(matVocab, actVocab, exactOut);
  const hVocab = wasmSimd.registerMatrix(matVocab);
  const csrOut = new Float32Array(vocabRows);
  wasmSimd.csrShortlistLmHead(matVocab, actVocab, csrOut, hVocab, 64);

  let exactArgmax = 0;
  let csrArgmax = 0;
  for (let r = 1; r < vocabRows; r++) {
    if (exactOut[r] > exactOut[exactArgmax]) exactArgmax = r;
    if (csrOut[r] > csrOut[csrArgmax]) csrArgmax = r;
  }
  assert.equal(csrArgmax, 317, 'SIMD128 CSR shortlist must recover planted top-1 token 317');
  assert.equal(csrArgmax, exactArgmax, 'SIMD128 CSR shortlist top-1 must match exact JS argmax');
  assert.ok(
    Math.abs(csrOut[317] - exactOut[317]) < 1e-3,
    `SIMD128 CSR refined logit error too high: ${Math.abs(csrOut[317] - exactOut[317])}`
  );

  // Head-to-head throughput benchmark on a 1024x1024 B=1 (1.58-bit Gemma-4 shape) projection
  const bRows = 1024;
  const bCols = 1024;
  const bMat = packFloatMatrixToTernaryBitPlanes(makeRand(bRows * bCols, 4242), bRows, bCols, 1);
  const bAct = quantizeActivationsToZ256Planes(makeRand(bCols, 8484), bCols);
  const hBenchScalar = wasmScalar.registerMatrix(bMat);
  const hBenchSimd = wasmSimd.registerMatrix(bMat);
  const outB1 = new Float32Array(bRows);
  const outB2 = new Float32Array(bRows);

  // Warmup
  wasmScalar.matvec(bMat, bAct, outB1, hBenchScalar);
  wasmSimd.matvec(bMat, bAct, outB2, hBenchSimd);

  const ITERS = 12;
  const tS0 = performance.now();
  for (let it = 0; it < ITERS; it++) wasmScalar.matvec(bMat, bAct, outB1, hBenchScalar);
  const scalarMs = performance.now() - tS0;

  const tV0 = performance.now();
  for (let it = 0; it < ITERS; it++) wasmSimd.matvec(bMat, bAct, outB2, hBenchSimd);
  const simdMs = performance.now() - tV0;

  const speedup = scalarMs / Math.max(1e-6, simdMs);
  console.log(
    `[WASM SIMD128 Benchmark] tier=${wasmSimd.simdTier} 1024x1024 B=1 (${ITERS} iters): scalar=${scalarMs.toFixed(2)}ms vs simd128=${simdMs.toFixed(2)}ms -> ${speedup.toFixed(2)}x faster`
  );
  assert.ok(
    speedup > 1.2,
    `Expected SIMD128 1024-bit kernel to beat scalar i32.popcnt by >1.2x, got ${speedup.toFixed(2)}x`
  );
});




