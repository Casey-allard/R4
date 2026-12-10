import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildFullTurnOtelTrace,
  computeShannonEntropyBits,
  createBootstrapDemoTurnTrace,
  exportTraceToOtlpJson,
  extractTopCandidatesFromLogits,
  extractTopCandidatesFromRow,
} from './telemetry';
import {
  clampHopfCamera,
  findNearestHopfTokenNode,
  projectHopfPoint4D,
  projectTokenTrail4D,
} from './hopfProjection';

test('extractTopCandidatesFromRow & extractTopCandidatesFromLogits compute calibrated probabilities and Shannon entropy', () => {
  const rowRes = extractTopCandidatesFromRow({
    ids: new Uint32Array([10, 20, 30, 40]),
    logits: new Float32Array([6.0, 4.0, 2.0, 1.0]),
    count: 4,
    chosenTokenId: 10,
    temperature: 1.0,
    decodePiece: (id) => `tok_${id}`,
    maxCandidates: 3,
  });

  assert.equal(rowRes.topCandidates.length, 3);
  assert.equal(rowRes.topCandidates[0].tokenId, 10);
  assert.equal(rowRes.topCandidates[0].chosen, true);
  assert.ok(rowRes.prob > 0.8 && rowRes.prob < 0.92);
  assert.ok(rowRes.entropyBits > 0 && rowRes.entropyBits < 1.2);

  const logits = new Float32Array(256).fill(-4);
  logits[77] = 5.5;
  logits[12] = 4.5;
  const fullRes = extractTopCandidatesFromLogits({
    logits,
    chosenTokenId: 77,
    temperature: 1.0,
    decodePiece: (id) => `#${id}`,
    maxCandidates: 4,
  });
  assert.equal(fullRes.topCandidates[0].tokenId, 77);
  assert.equal(fullRes.topCandidates[1].tokenId, 12);
  assert.ok(fullRes.prob > 0.65);
  assert.equal(computeShannonEntropyBits([0.5, 0.5]), 1);
});

test('buildFullTurnOtelTrace & exportTraceToOtlpJson cover ingest, thought, tool, and answer tokens with W3C OTLP events', () => {
  const demo = createBootstrapDemoTurnTrace();
  assert.ok(demo.tokens && demo.tokens.length >= 25);
  assert.ok(demo.provenance);
  assert.equal(demo.traceId.length, 32);

  const phases = new Set(demo.tokens.map((t) => t.phase));
  assert.deepEqual(Array.from(phases).sort(), ['answer', 'ingest', 'thought', 'tool']);

  // Every token links to an existing span in the trace
  const spanIds = new Set(demo.spans.map((s) => s.spanId));
  for (const tok of demo.tokens) {
    assert.ok(spanIds.has(tok.spanId), `Token ${tok.index} spanId must exist`);
    assert.ok(tok.uorAddress.startsWith('uor://r4/cl06/'));
    assert.ok(tok.topCandidates.length >= 1);
  }

  // OTLP JSON parses cleanly and contains gen_ai.token.selection span events
  const otlp = JSON.parse(exportTraceToOtlpJson(demo)) as {
    resourceSpans: Array<{
      scopeSpans: Array<{
        spans: Array<{ name: string; events: Array<{ name: string }> }>;
      }>;
    }>;
  };
  const spans = otlp.resourceSpans[0].scopeSpans[0].spans;
  assert.ok(spans.some((s) => s.name === 'uor.turn.thought_train'));
  assert.ok(spans.some((s) => s.name === 'uor.turn.final_answer'));
  const answerSpan = spans.find((s) => s.name === 'uor.turn.final_answer');
  assert.ok(answerSpan && answerSpan.events.some((e) => e.name === 'gen_ai.token.selection'));

  // Custom buildFullTurnOtelTrace preserves provenance and speculative counts
  const custom = buildFullTurnOtelTrace({
    promptSummary: 'Check KV cache',
    provenance: {
      promptText: 'Check KV cache',
      modelId: 'gemma-4-e4b',
      backend: 'webgpu',
      promptTokens: 4,
      kvCachedTokens: 96,
      attachedFiles: ['README.md'],
      ragChunks: ['README.md (lines 1-10)'],
      activeSkills: ['Senior Code Reviewer'],
      thinkingBudgetTokens: 128,
      totalToolCalls: 0,
    },
    tokens: [
      { phase: 'ingest', tokenId: 1, piece: 'Check' },
      { phase: 'answer', tokenId: 2, piece: 'Done', prob: 0.94, speculativeStatus: 'draft_accepted' },
    ],
    totalDurationUs: 1200,
    speculativeStats: { drafted: 4, accepted: 3 },
  });
  assert.equal(custom.tokens?.length, 2);
  assert.equal(custom.speculativeStats?.accepted, 3);
  assert.equal(custom.provenance?.kvCachedTokens, 96);
});

test('projectTokenTrail4D and findNearestHopfTokenNode map S3 tokens cleanly and hit-test clicked points', () => {
  const demo = createBootstrapDemoTurnTrace();
  const camera = clampHopfCamera({ rotY: 0.5, rotX: 0.4, zoom: 1.0 });
  const pt = projectHopfPoint4D({
    x1: 0.5,
    x2: -0.3,
    x3: 0.4,
    x4: 0.2,
    shellExpand: 0.85,
    camera,
    cx: 320,
    cy: 200,
    baseScale: 140,
  });
  assert.ok(Number.isFinite(pt.sx) && Number.isFinite(pt.sy) && Number.isFinite(pt.rz));

  const projected = projectTokenTrail4D({
    tokens: demo.tokens ?? [],
    preserve4DFiber: true,
    camera,
    cx: 320,
    cy: 200,
    baseScale: 140,
  });
  assert.equal(projected.length, demo.tokens?.length);

  // Clicking directly on projected node #5 selects node #5 (or an overlapping foreground node within 3px)
  const target = projected[5];
  const hit = findNearestHopfTokenNode(projected, target.sx + 1, target.sy - 1, 18);
  assert.ok(hit !== null);
  assert.ok(Math.hypot(hit.sx - target.sx, hit.sy - target.sy) < 18);

  // Clicking far outside returns null
  assert.equal(findNearestHopfTokenNode(projected, 5, 5, 12), null);
});

test('analyzeTraceAnomalies and resolveTokenCodeLink surface entropy spikes and jumpable workspace files', async () => {
  const { analyzeTraceAnomalies, resolveTokenCodeLink } = await import('./telemetry');
  const trace = buildFullTurnOtelTrace({
    promptSummary: 'Inspect src/engine/hopf_s3_q30.ts',
    provenance: {
      promptText: 'Inspect src/engine/hopf_s3_q30.ts',
      modelId: 'gemma-4-e4b',
      backend: 'webgpu',
      promptTokens: 240,
      kvCachedTokens: 10,
      attachedFiles: ['src/engine/hopf_s3_q30.ts'],
      ragChunks: ['src/engine/hopf_s3_q30.ts (lines 36-46)'],
      activeSkills: [],
      thinkingBudgetTokens: 128,
      totalToolCalls: 1,
    },
    tokens: [
      { phase: 'ingest', tokenId: 1, piece: 'Inspect ' },
      { phase: 'tool', tokenId: 2, piece: 'src/engine/hopf_s3_q30.ts:36', prob: 0.91, entropyBits: 0.3 },
      { phase: 'answer', tokenId: 3, piece: 'maybe', prob: 0.24, entropyBits: 2.85 },
    ],
    totalDurationUs: 5_100_000,
    speculativeStats: { drafted: 10, accepted: 1 },
  });

  const anomalies = analyzeTraceAnomalies(trace);
  assert.ok(anomalies.some((a) => a.kind === 'high_entropy' && a.targetTokenIndex === 2));
  assert.ok(anomalies.some((a) => a.kind === 'low_spec_accept'));
  assert.ok(anomalies.some((a) => a.kind === 'low_kv_cache'));
  assert.ok(anomalies.some((a) => a.kind === 'slow_turn'));

  const toolTok = trace.tokens?.[1] ?? null;
  const link = resolveTokenCodeLink(trace, toolTok, ['src/engine/hopf_s3_q30.ts', 'CHARTER.md']);
  assert.ok(link);
  assert.equal(link.path, 'src/engine/hopf_s3_q30.ts');
  assert.equal(link.line, 36);
});

test('computeRadialShellLayout grows outward with data and 2D Ablated mode flattens onto a camera-invariant 2D planar ring', async () => {
  const { compute2DAliasingSummary, computeRadialShellLayout } = await import('./hopfProjection');
  const demo = createBootstrapDemoTurnTrace();
  const allTokens = demo.tokens ?? [];
  assert.ok(allTokens.length >= 20);

  // Shells grow monotonically as data accumulates
  const smallLayout = computeRadialShellLayout(allTokens.slice(0, 3), 0);
  const fullLayout = computeRadialShellLayout(allTokens, 3);
  assert.ok(fullLayout.visibleShellCount > smallLayout.visibleShellCount);
  for (let i = 1; i < fullLayout.shells.length; i++) {
    assert.ok(fullLayout.shells[i].normalizedRadius > fullLayout.shells[i - 1].normalizedRadius);
  }

  // 2D Ablated projection is truly flat (depth = 0) and invariant to 3D camera rotation (rotX/rotY)
  const camA = clampHopfCamera({ rotY: 0.1, rotX: 0.1, zoom: 1.0 });
  const camB = clampHopfCamera({ rotY: 2.3, rotX: -0.9, zoom: 1.0 });
  const flatA = projectTokenTrail4D({
    tokens: allTokens,
    preserve4DFiber: false,
    camera: camA,
    cx: 300,
    cy: 200,
    baseScale: 120,
  });
  const flatB = projectTokenTrail4D({
    tokens: allTokens,
    preserve4DFiber: false,
    camera: camB,
    cx: 300,
    cy: 200,
    baseScale: 120,
  });
  assert.equal(flatA.length, flatB.length);
  for (let i = 0; i < flatA.length; i++) {
    assert.equal(flatA[i].depth, 0);
    assert.equal(flatA[i].sx, flatB[i].sx);
    assert.equal(flatA[i].sy, flatB[i].sy);
  }

  // Aliasing detector identifies cross-shell collisions on the collapsed 2D unit ring
  const aliasing = compute2DAliasingSummary(allTokens);
  assert.ok(aliasing.distinctShellsCollapsed >= 2);
  assert.ok(aliasing.aliasedTokenIndices.size > 0);
});

