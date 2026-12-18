import test from 'node:test';
import assert from 'node:assert/strict';
import {
  formatThinkingBudgetLabel,
  resolveAdaptiveThinkingBudget,
  sanitizeThinkingBudget,
} from './chatRuntimeLogic';
import {
  applyWindowedPenaltiesToCandidates,
  detectDegenerateTail,
  detectOpenThoughtCloseTag,
  epanechnikovSparsemaxAttention,
} from './convertedUorR4Model';
import { ByteLevelBpeTokenizer, HfTokenizerJson } from './bpeTokenizer';
import {
  SpeculativeHopfDraftEngine,
  verifySpeculativeDraftTopK,
} from './speculativeHopfDraft';
import {
  AGENT_TOOL_REGISTRY,
  buildConvertedAgentSystemPrompt,
  buildConvertedCasualSystemPrompt,
  buildLocalDynamicContextLines,
  buildOpenAiToolSchemas,
  getDefaultEnabledTools,
  grepWorkspaceFiles,
  normalizeTaskSteps,
  parseAgentToolCalls,
  repairToolCallJson,
  sanitizeAssistantToolStream,
  shouldInjectWorkspaceContext,
  shouldUseLightCasualPrompt,
} from './agentToolHarness';
import {
  packFloatMatrixToTernaryBitPlanes,
  popcnt32,
} from './ternaryBitPlaneKernel';
import {
  MATVEC_ROWS_PER_WG,
  RMSNORM_QUANTIZE_BATCH_WGSL,
  RMSNORM_QUANTIZE_WGSL,
  SWIGLU_QUANTIZE_BATCH_WGSL,
  SWIGLU_QUANTIZE_WGSL,
  TERNARY_MATVEC_BATCH_WGSL,
  TERNARY_MATVEC_SUBGROUP_WGSL,
  TERNARY_MATVEC_WGSL,
} from './webGpuTernaryEngine';

test('Adaptive thinking budget scales by prompt complexity, respects presets, and caps at 45% of maxNewTokens', () => {
  assert.equal(sanitizeThinkingBudget('auto'), 'auto');
  assert.equal(sanitizeThinkingBudget('FAST'), 'fast');
  assert.equal(sanitizeThinkingBudget(0), 'off');
  assert.equal(sanitizeThinkingBudget(250), 250);
  assert.equal(sanitizeThinkingBudget('bogus'), 'auto');

  assert.equal(formatThinkingBudgetLabel('auto'), 'Auto (Adaptive)');
  assert.equal(formatThinkingBudgetLabel('fast'), 'Fast (64 tokens)');

  // Greetings skip reasoning completely in auto mode
  assert.equal(
    resolveAdaptiveThinkingBudget({ setting: 'auto', prompt: 'hello!', maxNewTokens: 512 }),
    0
  );
  // Simple question gets a tight budget
  const simpleBudget = resolveAdaptiveThinkingBudget({
    setting: 'auto',
    prompt: 'What is a quaternion?',
    maxNewTokens: 512,
  });
  // Complex debugging prompt gets a larger budget
  const complexBudget = resolveAdaptiveThinkingBudget({
    setting: 'auto',
    prompt: 'Debug this race condition and optimize the WebGPU kernel step-by-step.',
    maxNewTokens: 1024,
  });
  assert.ok(simpleBudget > 0 && simpleBudget < complexBudget);
  assert.ok(complexBudget <= Math.floor(1024 * 0.45));

  // Hard cap prevents thinking from starving small maxNewTokens budgets
  const capped = resolveAdaptiveThinkingBudget({
    setting: 'deep',
    prompt: 'Explain everything',
    maxNewTokens: 200,
  });
  assert.equal(capped, 90);
});

test('SpeculativeHopfDraftEngine preserves workspace seed across reset() and verifySpeculativeDraftTopK verifies exact Top-64 rows', () => {
  const draft = new SpeculativeHopfDraftEngine();
  // Seed repeating workspace tokens (e.g. a real identifier sequence)
  draft.seedWorkspaceContext([101, 202, 303, 404, 505, 101, 202, 303, 404, 505]);
  assert.ok(draft.getWorkspaceEntryCount() > 0);
  // Resetting per-turn history must keep the persistent workspace suffix cache intact
  draft.reset();
  assert.ok(draft.getWorkspaceEntryCount() > 0);
  draft.observeTokens([101, 202, 303]);

  const proposed = draft.proposeDraft(303, 2, new Set<number>());
  assert.equal(proposed.tokens.length, 2);
  assert.equal(proposed.tokens[0], 404);
  assert.equal(proposed.tokens[1], 505);

  // Verify Top-64 speculative verification accepts matching token and corrects mismatch
  const verified = verifySpeculativeDraftTopK({
    draftTokens: [404, 505],
    draftProbs: [0.9, 0.9],
    targetTopKRows: [
      { ids: new Uint32Array([404, 12, 99]), logits: new Float32Array([6.2, 1.1, 0.4]) },
      { ids: new Uint32Array([777, 505, 12]), logits: new Float32Array([5.8, 2.0, 0.1]) },
      { ids: new Uint32Array([888, 12, 99]), logits: new Float32Array([4.5, 0.2, 0.1]) },
    ],
    temperature: 0,
    topK: 40,
    topP: 0.9,
  });
  assert.equal(verified.acceptedDraftCount, 1);
  assert.equal(verified.allAccepted, false);
  assert.deepEqual(verified.emittedTokens, [404, 777]);
});

test('applyWindowedPenaltiesToCandidates penalizes repeated Top-K entries while protecting stop tokens', () => {
  const ids = new Uint32Array([10, 20, 30]);
  const logits = new Float32Array([4.0, 4.0, 4.0]);

  applyWindowedPenaltiesToCandidates({
    ids,
    logits,
    count: 3,
    recentTokens: [10, 20],
    currentGenTokens: [10, 10, 10],
    repetitionPenalty: 1.25,
    frequencyPenalty: 0.2,
    stopTokenIds: new Set([20]),
  });

  // Token 10 was repeated 3x -> penalized below token 30 (fresh)
  assert.ok(logits[0] < logits[2]);
  // Token 20 is a stop token -> untouched
  assert.equal(logits[1], 4.0);
  // Token 30 is fresh -> untouched
  assert.equal(logits[2], 4.0);
});

test('detectOpenThoughtCloseTag identifies unclosed Gemma-4 and DeepSeek/Qwen thinking tags', () => {
  assert.deepEqual(
    detectOpenThoughtCloseTag('<|channel>thought\nLet me inspect the file...'),
    { inThought: true, closeTag: '<channel|>' }
  );
  assert.deepEqual(
    detectOpenThoughtCloseTag('<|channel>thought\nDone.<channel|>Here is the answer.'),
    { inThought: false, closeTag: '' }
  );
  assert.deepEqual(
    detectOpenThoughtCloseTag('<think>\nStep 1: check config'),
    { inThought: true, closeTag: '</think>' }
  );
  assert.deepEqual(
    detectOpenThoughtCloseTag('<think>Step 1</think>Final answer'),
    { inThought: false, closeTag: '' }
  );
});

test('agentToolHarness keeps 22 built-in tools and accepts dynamic mcp__* tools', () => {
  assert.equal(AGENT_TOOL_REGISTRY.length, 22);

  const extraMcpTools = [
    {
      qualifiedName: 'mcp__linear__create_issue' as const,
      serverId: 'linear',
      serverName: 'Linear',
      name: 'create_issue',
      description: 'Create a Linear issue',
      inputSchema: {
        type: 'object',
        properties: { title: { type: 'string' } },
        required: ['title'],
      },
    },
  ];

  const schemas = buildOpenAiToolSchemas(getDefaultEnabledTools(), false, extraMcpTools);
  assert.ok(schemas.some((s) => s.function.name === 'mcp__linear__create_issue'));

  const parsed = parseAgentToolCalls(
    '<tool_call>{"name":"mcp__linear__create_issue","arguments":{"title":"Fix KV cache"}}</tool_call>',
    ['mcp__linear__create_issue']
  );
  assert.equal(parsed.calls.length, 1);
  assert.equal(parsed.calls[0].name, 'mcp__linear__create_issue');
  assert.equal(parsed.calls[0].arguments.title, 'Fix KV cache');
});

test('verifySpeculativeDraftTopK requires fresh Top-K rows at index 0 (regression for zero-padded scratch bug)', () => {
  const realRows = [
    { ids: new Uint32Array([42, 7, 9]), logits: new Float32Array([7.5, 1.2, 0.3]) },
    { ids: new Uint32Array([43, 8, 9]), logits: new Float32Array([6.9, 1.1, 0.2]) },
    { ids: new Uint32Array([44, 5, 6]), logits: new Float32Array([7.1, 0.8, 0.1]) },
  ];
  const clean = verifySpeculativeDraftTopK({
    draftTokens: [42, 43],
    draftProbs: [0.95, 0.95],
    targetTopKRows: realRows,
    temperature: 0,
    topK: 40,
    topP: 0.9,
  });
  assert.equal(clean.acceptedDraftCount, 2);
  assert.deepEqual(clean.emittedTokens, [42, 43, 44]);
  assert.ok(!clean.emittedTokens.includes(0));
});

test('shouldInjectWorkspaceContext keeps casual chat clean and enables rules/workspace for coding prompts', () => {
  assert.equal(
    shouldInjectWorkspaceContext({ text: 'yo', mode: 'agent', attachedCount: 0 }),
    false
  );
  assert.equal(
    shouldInjectWorkspaceContext({ text: 'whats up homie', mode: 'agent', attachedCount: 0 }),
    false
  );
  assert.equal(
    shouldInjectWorkspaceContext({ text: 'chillin dawg, you?', mode: 'agent', attachedCount: 0 }),
    false
  );
  assert.equal(
    shouldInjectWorkspaceContext({
      text: 'What is the capital of France?',
      mode: 'agent',
      attachedCount: 0,
    }),
    false
  );
  assert.equal(
    shouldInjectWorkspaceContext({
      text: 'Search workspace for Hopf and write a walkthrough artifact.',
      mode: 'agent',
      attachedCount: 0,
    }),
    true
  );
  assert.equal(
    shouldInjectWorkspaceContext({ text: 'yo', mode: 'edit', attachedCount: 0 }),
    true
  );
  assert.equal(
    shouldInjectWorkspaceContext({ text: 'yo', mode: 'agent', attachedCount: 1 }),
    true
  );

  const sysPrompt = buildConvertedAgentSystemPrompt({
    modelId: 'Qwen2.5-1.5B-Instruct',
    backend: 'webgpu-popcnt',
    mode: 'agent',
    allowOnlineTools: false,
  });
  assert.match(sysPrompt, /casual chat/i);
  assert.match(sysPrompt, /plain text/i);
});

test('SpeculativeHopfDraftEngine ignores order-1 workspace code hits on casual single tokens', () => {
  const draft = new SpeculativeHopfDraftEngine();
  // Seed workspace with code tokens [500, 501, 502]
  draft.seedWorkspaceContext([500, 501, 502, 500, 501, 502]);
  draft.reset();

  // Casual chat has unrelated preceding token 999 followed by single matching token 500:
  // order-1 workspace fallback must NOT fire false code guesses!
  draft.observeTokens([999, 500]);
  const casualProp = draft.proposeDraft(500, 4, new Set<number>());
  assert.equal(casualProp.tokens.length, 0);

  // When a real 2-token workspace code sequence [500, 501] appears, order >= 2 still drafts 502!
  draft.observeTokens([501]);
  const codeProp = draft.proposeDraft(501, 4, new Set<number>());
  assert.ok(codeProp.tokens.length >= 1);
  assert.equal(codeProp.tokens[0], 502);
});

test('WebGPU ternary matvec and fused norm-quant shaders use uniform barriers and zero array spill', () => {
  assert.equal(MATVEC_ROWS_PER_WG, 8);

  for (const [name, wgsl] of [
    ['TERNARY_MATVEC_WGSL', TERNARY_MATVEC_WGSL],
    ['TERNARY_MATVEC_BATCH_WGSL', TERNARY_MATVEC_BATCH_WGSL],
    ['RMSNORM_QUANTIZE_WGSL', RMSNORM_QUANTIZE_WGSL],
    ['RMSNORM_QUANTIZE_BATCH_WGSL', RMSNORM_QUANTIZE_BATCH_WGSL],
  ] as const) {
    // Ensure no early `return;` exists before any `workgroupBarrier()` inside `fn main`
    const mainIdx = wgsl.indexOf('fn main(');
    assert.ok(mainIdx >= 0, `${name} must define fn main`);
    const mainBody = wgsl.slice(mainIdx);
    const firstBarrier = mainBody.indexOf('workgroupBarrier()');
    assert.ok(firstBarrier > 0, `${name} must call workgroupBarrier()`);
    const beforeBarrier = mainBody.slice(0, firstBarrier).replace(/\/\/[^\n]*/g, '');
    assert.equal(
      /\breturn\b/.test(beforeBarrier),
      false,
      `${name} must not return before workgroupBarrier()`
    );
  }

  assert.match(TERNARY_MATVEC_WGSL, /@compute @workgroup_size\(128\)/);
  assert.match(TERNARY_MATVEC_WGSL, /b = b \+ 16u/);
  assert.match(TERNARY_MATVEC_WGSL, /var<workgroup> partialAcc: array<f32, 128>/);

  assert.match(TERNARY_MATVEC_BATCH_WGSL, /@compute @workgroup_size\(128\)/);
  assert.match(TERNARY_MATVEC_BATCH_WGSL, /bBase = bBase \+ 16u/);
  assert.match(TERNARY_MATVEC_BATCH_WGSL, /var<workgroup> xTilePlanes: array<u32, 640>/);
  assert.match(TERNARY_MATVEC_BATCH_WGSL, /var<workgroup> partialAcc4: array<vec4<f32>, 128>/);

  // Batched matvec must use scalar accumulators (a0..a7), never dynamically indexed array<f32, 16>
  assert.equal(/array<f32,\s*16>/.test(TERNARY_MATVEC_BATCH_WGSL), false);
  assert.match(TERNARY_MATVEC_BATCH_WGSL, /var a7: f32 = 0\.0;/);

  // WGSL reserves `active` as a keyword: ensure no shader declares `let active` or `var active`
  for (const [name, wgsl] of [
    ['TERNARY_MATVEC_WGSL', TERNARY_MATVEC_WGSL],
    ['TERNARY_MATVEC_SUBGROUP_WGSL', TERNARY_MATVEC_SUBGROUP_WGSL],
    ['TERNARY_MATVEC_BATCH_WGSL', TERNARY_MATVEC_BATCH_WGSL],
    ['RMSNORM_QUANTIZE_WGSL', RMSNORM_QUANTIZE_WGSL],
    ['RMSNORM_QUANTIZE_BATCH_WGSL', RMSNORM_QUANTIZE_BATCH_WGSL],
    ['SWIGLU_QUANTIZE_WGSL', SWIGLU_QUANTIZE_WGSL],
    ['SWIGLU_QUANTIZE_BATCH_WGSL', SWIGLU_QUANTIZE_BATCH_WGSL],
  ] as const) {
    assert.equal(
      /\b(?:let|var)\s+active\b/.test(wgsl),
      false,
      `${name} must not declare WGSL reserved keyword \`active\``
    );
  }
});

test('shouldUseLightCasualPrompt routes casual chat to lightweight prompt while preserving tools on coding/web/follow-up turns', () => {
  assert.equal(
    shouldUseLightCasualPrompt({
      text: 'chilling dawg, you?',
      mode: 'agent',
      attachedCount: 0,
      allowOnlineTools: true,
      priorHadToolsOrAttachments: false,
    }),
    true
  );
  // Coding/file intent keeps full Agent tool prompt
  assert.equal(
    shouldUseLightCasualPrompt({
      text: 'Read src/engine/hopf.ts and explain it',
      mode: 'agent',
      attachedCount: 0,
      allowOnlineTools: true,
      priorHadToolsOrAttachments: false,
    }),
    false
  );
  // Online search intent keeps web_search tool when online tools are enabled
  assert.equal(
    shouldUseLightCasualPrompt({
      text: 'What is the latest news today?',
      mode: 'agent',
      attachedCount: 0,
      allowOnlineTools: true,
      priorHadToolsOrAttachments: false,
    }),
    false
  );
  // Follow-up right after a tool-using turn stays in full Agent mode
  assert.equal(
    shouldUseLightCasualPrompt({
      text: 'try again',
      mode: 'agent',
      attachedCount: 0,
      allowOnlineTools: false,
      priorHadToolsOrAttachments: true,
    }),
    false
  );

  const casualPrompt = buildConvertedCasualSystemPrompt({ modelId: 'Qwen/Qwen2.5-1.5B-Instruct' });
  assert.ok(casualPrompt.length < 240);
  assert.equal(casualPrompt.includes('<tool_call>'), false);
  assert.match(casualPrompt, /never repeat a question/i);
});

test('buildLocalDynamicContextLines skips unrequested RAG dumps in Agent mode while keeping Ask mode grounded', () => {
  const filePaths = [
    'src/engine/hopf_s3_q30.ts',
    'src/engine/d11_integer_serve.ts',
    'CHARTER.md',
    '.agent/rules/uor-r4.md',
    '.agent/workflows/review.md',
    '.agent/workflows/test.md',
  ];
  const agentLines = buildLocalDynamicContextLines({
    text: 'Search workspace for Hopf and write a walkthrough artifact.',
    mode: 'agent',
    wantsCodeContext: true,
    projectRulesContext: 'Project rules:\n- Preserve D11 integer invariants.',
    activeSkillsContext: '',
    activeMcpTools: [],
    localFolderName: null,
    activeGithubRepo: null,
    filePaths,
    attachedCount: 0,
    attachedSnippet: '',
    askModeRetrievedSnippet: 'HUGE 1100 CHAR CHUNK OF CHARTER.md THAT SHOULD NOT APPEAR IN AGENT MODE',
    activeFile: { path: 'CHARTER.md', content: '# Charter body' },
  });
  const agentJoined = agentLines.join('\n');
  assert.equal(agentJoined.includes('HUGE 1100 CHAR CHUNK'), false);
  assert.equal(agentJoined.includes('.agent/workflows/review.md'), false);
  assert.ok(agentJoined.length < 400, `expected lean Agent context, got ${agentJoined.length} chars`);

  const askLines = buildLocalDynamicContextLines({
    text: 'Explain CHARTER.md',
    mode: 'ask',
    wantsCodeContext: true,
    projectRulesContext: '',
    activeSkillsContext: '',
    activeMcpTools: [],
    localFolderName: null,
    activeGithubRepo: null,
    filePaths,
    attachedCount: 0,
    attachedSnippet: '',
    askModeRetrievedSnippet: '[CHARTER.md:1-5]\nD11 integer serving',
    activeFile: null,
  });
  assert.ok(askLines.join('\n').includes('D11 integer serving'));
});

test('detectDegenerateTail catches dotted-digit drift and punctuation spam while sparing normal text', () => {
  assert.equal(detectDegenerateTail('Normal release v1.2.3 looks great!'), -1);
  assert.equal(detectDegenerateTail('IP 127.0.0.1 is localhost.'), -1);
  const drift = '/workspace/CHARTER.1.1.1.2.5.4.6.1.8.3.7.4.1.1';
  const idx = detectDegenerateTail(drift);
  assert.ok(idx > 0);
  assert.equal(drift.slice(0, idx), '/workspace/CHARTER');
  assert.ok(detectDegenerateTail('hello world!!!!!!!!') > 0);
});

test('16-lane coalesced 2-tile batched ternary matvec algorithm matches exact single-lane 6-bit GPU dot for B=1..16 (1-plane & 3-plane)', () => {
  const rows = 13; // non-multiple of 8 to test tail row guard
  const cols = 640; // 20 blocks (> 16 lanes so stride-16 loop iterates twice)
  const rawW = new Float32Array(rows * cols);
  for (let i = 0; i < rawW.length; i++) {
    rawW[i] = Math.sin(i * 0.173) * 0.8 + Math.cos(i * 0.041) * 0.3;
  }

  // Exact JS mirror of QUANTIZE_ACT_Z256_BATCH_WGSL (6-bit signed Z/256Z planes, stride 7)
  const quantizeGpu6Bit = (x: Float32Array, numBlocks: number) => {
    const planes = new Uint32Array(numBlocks * 7);
    const scales = new Float32Array(numBlocks);
    for (let b = 0; b < numBlocks; b++) {
      const colStart = b * 32;
      const colEnd = Math.min(colStart + 32, cols);
      let maxAbs = 0;
      for (let c = colStart; c < colEnd; c++) maxAbs = Math.max(maxAbs, Math.abs(x[c]));
      const scale = maxAbs / 63.0;
      scales[b] = scale;
      let signBits = 0, m0 = 0, m1 = 0, m2 = 0, m3 = 0, m4 = 0, m5 = 0;
      if (scale > 1e-12) {
        const inv = 1.0 / scale;
        for (let c = colStart; c < colEnd; c++) {
          const v = x[c];
          const q = Math.min(63, Math.round(Math.abs(v) * inv)) >>> 0;
          if (q > 0) {
            const bit = (1 << (c - colStart)) >>> 0;
            if (v < 0) signBits = (signBits | bit) >>> 0;
            if (q & 1) m0 = (m0 | bit) >>> 0;
            if (q & 2) m1 = (m1 | bit) >>> 0;
            if (q & 4) m2 = (m2 | bit) >>> 0;
            if (q & 8) m3 = (m3 | bit) >>> 0;
            if (q & 16) m4 = (m4 | bit) >>> 0;
            if (q & 32) m5 = (m5 | bit) >>> 0;
          }
        }
      }
      const off = b * 7;
      planes[off] = signBits;
      planes[off + 1] = m0;
      planes[off + 2] = m1;
      planes[off + 3] = m2;
      planes[off + 4] = m3;
      planes[off + 5] = m4;
      planes[off + 6] = m5;
    }
    return { planes, scales };
  };

  for (const numPlanes of [1, 3] as const) {
    const mat = packFloatMatrixToTernaryBitPlanes(rawW, rows, cols, numPlanes);
    const blocks = mat.blocksPerRow;
    const scaleStride = blocks + 4; // mimic maxBlocks > blocksPerRow padding
    for (const B of [1, 5, 8, 9, 16]) {
      const xPlanesBatch = new Uint32Array(B * scaleStride * 7);
      const xScalesBatch = new Float32Array(B * scaleStride);
      const refOut = new Float32Array(B * rows);
      const bias = new Float32Array(rows);
      for (let r = 0; r < rows; r++) bias[r] = (r - 6) * 0.05;

      for (let t = 0; t < B; t++) {
        const x = new Float32Array(cols);
        for (let c = 0; c < cols; c++) x[c] = Math.cos((t + 1) * 0.37 + c * 0.11);
        const q6 = quantizeGpu6Bit(x, blocks);
        xPlanesBatch.set(q6.planes, t * scaleStride * 7);
        xScalesBatch.set(q6.scales, t * scaleStride);

        // Unbatched direct reference across all blocks 0..blocks-1
        for (let r = 0; r < rows; r++) {
          let acc = 0;
          for (let b = 0; b < blocks; b++) {
            const wScale = mat.blockScales[r * blocks + b];
            const wOff = (r * blocks + b) * (numPlanes === 3 ? 4 : 2);
            const wSign = mat.packedBits[wOff];
            const wm0 = mat.packedBits[wOff + 1];
            const wm1 = numPlanes === 3 ? mat.packedBits[wOff + 2] : 0;
            const wm2 = numPlanes === 3 ? mat.packedBits[wOff + 3] : 0;
            const xOff = b * 7;
            const diffSign = (wSign ^ q6.planes[xOff]) >>> 0;
            let p0 = 0, p1 = 0, p2 = 0;
            for (let bit = 0; bit < 6; bit++) {
              const xBit = q6.planes[xOff + 1 + bit];
              const b0 = (wm0 & xBit) >>> 0;
              p0 += (popcnt32(b0) - (popcnt32((b0 & diffSign) >>> 0) << 1)) << bit;
              if (numPlanes === 3) {
                const b1 = (wm1 & xBit) >>> 0;
                p1 += (popcnt32(b1) - (popcnt32((b1 & diffSign) >>> 0) << 1)) << bit;
                const b2 = (wm2 & xBit) >>> 0;
                p2 += (popcnt32(b2) - (popcnt32((b2 & diffSign) >>> 0) << 1)) << bit;
              }
            }
            const blockDot = numPlanes === 3 ? p0 + (p1 << 1) + (p2 << 2) : p0;
            acc += blockDot * (wScale * q6.scales[b]);
          }
          refOut[t * rows + r] = acc + bias[r];
        }
      }

      // Exact simulation of TERNARY_MATVEC_BATCH_WGSL (8 rows x 16 lanes, wid.y = 0..matvecBatchY-1)
      const simOut = new Float32Array(B * rows);
      const numWgX = Math.ceil(rows / MATVEC_ROWS_PER_WG);
      const matvecBatchY = B > 8 ? 2 : 1;
      const wBits = mat.packedBits;
      const wScales = mat.blockScales;

      for (let widY = 0; widY < matvecBatchY; widY++) {
        const kBase = widY * 8;
        const localB = kBase < B ? Math.min(8, B - kBase) : 0;
        for (let widX = 0; widX < numWgX; widX++) {
          for (let rowInWg = 0; rowInWg < 8; rowInWg++) {
            const r = widX * 8 + rowInWg;
            if (r >= rows) continue;
            const laneAcc = Array.from({ length: localB }, () => new Float32Array(16));
            const rowBlockBase = r * blocks;
            for (let lane = 0; lane < 16; lane++) {
              for (let b = lane; b < blocks; b += 16) {
                const wScale = wScales[rowBlockBase + b];
                const wOff = (rowBlockBase + b) * (numPlanes === 3 ? 4 : 2);
                const wSign = wBits[wOff];
                const wm0 = wBits[wOff + 1];
                const wm1 = numPlanes === 3 ? wBits[wOff + 2] : 0;
                const wm2 = numPlanes === 3 ? wBits[wOff + 3] : 0;
                for (let j = 0; j < localB; j++) {
                  const sIdx = (kBase + j) * scaleStride + b;
                  const xOff = sIdx * 7;
                  const diffSign = (wSign ^ xPlanesBatch[xOff]) >>> 0;
                  let p0 = 0, p1 = 0, p2 = 0;
                  for (let bit = 0; bit < 6; bit++) {
                    const xBit = xPlanesBatch[xOff + 1 + bit];
                    const b0 = (wm0 & xBit) >>> 0;
                    p0 += (popcnt32(b0) - (popcnt32((b0 & diffSign) >>> 0) << 1)) << bit;
                    if (numPlanes === 3) {
                      const b1 = (wm1 & xBit) >>> 0;
                      p1 += (popcnt32(b1) - (popcnt32((b1 & diffSign) >>> 0) << 1)) << bit;
                      const b2 = (wm2 & xBit) >>> 0;
                      p2 += (popcnt32(b2) - (popcnt32((b2 & diffSign) >>> 0) << 1)) << bit;
                    }
                  }
                  const blockDot = numPlanes === 3 ? p0 + (p1 << 1) + (p2 << 2) : p0;
                  laneAcc[j][lane] += blockDot * (wScale * xScalesBatch[sIdx]);
                }
              }
            }
            for (let j = 0; j < localB; j++) {
              let sum = 0;
              for (let lane = 0; lane < 16; lane++) sum += laneAcc[j][lane];
              simOut[(kBase + j) * rows + r] = sum + bias[r];
            }
          }
        }
      }

      for (let i = 0; i < refOut.length; i++) {
        assert.ok(
          Math.abs(simOut[i] - refOut[i]) < 1e-4,
          `mismatch at numPlanes=${numPlanes} B=${B} idx=${i}: sim=${simOut[i]} ref=${refOut[i]}`
        );
      }
    }
  }
});

test('ByteLevelBpeTokenizer preserves <tool_call> and </tool_call> in decode(ids, true) across fresh and legacy-cached special flags', () => {
  const makeTok = (toolTagSpecial: boolean) => {
    const raw: HfTokenizerJson = {
      model: {
        vocab: {
          '<|im_start|>': 0,
          '<|im_end|>': 1,
          'hi': 2,
        },
        merges: [],
      },
      added_tokens: [
        { id: 0, content: '<|im_start|>', special: true },
        { id: 1, content: '<|im_end|>', special: true },
        { id: 10, content: '<tool_call>', special: toolTagSpecial },
        { id: 11, content: '</tool_call>', special: toolTagSpecial },
      ],
    };
    return new ByteLevelBpeTokenizer(raw);
  };

  // Fresh Qwen2.5 tokenizer.json (`special: false`)
  const fresh = makeTok(false);
  assert.equal(fresh.decode([0, 10, 2, 11, 1], true), '<tool_call>hi</tool_call>');

  // Legacy IndexedDB cached tokenizer (`special: true`)
  const legacy = makeTok(true);
  assert.equal(legacy.decode([0, 10, 2, 11, 1], true), '<tool_call>hi</tool_call>');

  // Round-trip through toCompactJson preserves special=false and decoding
  const roundTripped = new ByteLevelBpeTokenizer(fresh.toCompactJson());
  assert.equal(roundTripped.decode([10, 2, 11], true), '<tool_call>hi</tool_call>');
});

test('Tsallis-16 compact-support attention keeps non-zero tail at d=-8..-10 and exact cutoff at d<=-16', () => {
  const scores = new Float32Array([20.0, 12.0, 10.0, 4.0, 0.0]); // d = [0, -8, -10, -16, -20]
  const out = new Float32Array(5);
  const support = epanechnikovSparsemaxAttention(scores, 5, out);

  assert.equal(support, 3);
  // Exact Tsallis-16 kernel: u = (1 + d/16)^16 -> (0.5)^16 ≈ 1.526e-5 at d=-8, (0.375)^16 ≈ 1.527e-7 at d=-10
  assert.ok(out[1] > 1.4e-5 && out[1] < 1.7e-5, `expected ~1.526e-5 at d=-8, got ${out[1]}`);
  assert.ok(out[2] > 1.0e-7 && out[2] < 2.0e-7, `expected ~1.527e-7 at d=-10, got ${out[2]}`);
  assert.equal(out[3], 0, 'd == -16 must be exact 0');
  assert.equal(out[4], 0, 'd < -16 must be exact 0');
  const sum = out.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1.0) < 1e-6);
});

test('Agent prompt avoids JS-object call syntax and tool parser handles /workspace_read({path: ...}) and alphanumeric dotted drift', () => {
  const prompt = buildConvertedAgentSystemPrompt({
    modelId: 'Qwen/Qwen2.5-1.5B-Instruct',
    backend: 'webgpu-popcnt',
    mode: 'agent',
    allowOnlineTools: false,
    enabledTools: getDefaultEnabledTools(),
  });
  assert.equal(prompt.includes('workspace_read({'), false, 'must not teach JS-object call syntax');
  assert.ok(prompt.trimEnd().endsWith('</tool_call>'), 'must place <tool_call> example at end for recency bias');

  const repaired = repairToolCallJson('{path: "https://example.com:8080/a.ts", line: 12}');
  assert.deepEqual(JSON.parse(repaired), { path: 'https://example.com:8080/a.ts', line: 12 });

  const parsed = parseAgentToolCalls('/workspace_read({path: "src/engine/hopf_s3_q30.ts"})');
  assert.equal(parsed.calls.length, 1);
  assert.equal(parsed.calls[0].name, 'workspace_read');
  assert.equal(parsed.calls[0].arguments.path, 'src/engine/hopf_s3_q30.ts');

  const alnumDrift = '/workspace_read({path: "src/engine/hopf_30.1.2.4D.1.1';
  const idx = detectDegenerateTail(alnumDrift);
  assert.ok(idx > 0);
  assert.equal(alnumDrift.slice(0, idx), '/workspace_read({path: "src/engine/hopf_30');
  assert.equal(detectDegenerateTail('module.a.b.c.d.e'), -1);

  // Bare standalone JSON without <tool_call> wrapper + 1-char quantization typo ("web_earch" -> "web_search")
  const bareTypo = parseAgentToolCalls('{"name": "web_earch", "arguments": {"query": "Hopf"}}');
  assert.equal(bareTypo.calls.length, 1);
  assert.equal(bareTypo.calls[0].name, 'web_search');
  assert.equal(bareTypo.calls[0].arguments.query, 'Hopf');
  assert.equal(bareTypo.cleanText, '');

  // Small-model alias ("workspace_search" -> "workspace_grep")
  const aliasCall = parseAgentToolCalls('{"name": "workspace_search", "arguments": {"query": "Hopf"}}');
  assert.equal(aliasCall.calls.length, 1);
  assert.equal(aliasCall.calls[0].name, 'workspace_grep');
  assert.equal(aliasCall.calls[0].arguments.query, 'Hopf');

  // Multiline raw newlines inside artifact_write content string
  const multilineRaw = `<tool_call>
{"name": "artifact_write", "arguments": {"name": "walkthrough.md", "title": "Hopf Walkthrough", "content": "# Hopf Walkthrough
- CHARTER.md
- src/engine/hopf_s3_q30.ts"}}
</tool_call>`;
  const multilineParsed = parseAgentToolCalls(multilineRaw);
  assert.equal(multilineParsed.calls.length, 1);
  assert.equal(multilineParsed.calls[0].name, 'artifact_write');
  assert.ok(String(multilineParsed.calls[0].arguments.content).includes('\n- CHARTER.md'));

  // Verbatim Qwen2.5-1.5B output: echoed grep lines + bare JSON + LaTeX \( \) escapes + swapped trailing }}"
  const qwenArtifactRaw = `.agent/rules/uor-r4.md:3: - Keep 4D Hopf U(1) radial fibers intact.
src/engine/hopf_s3_q30.ts:25: export function hopfProjectBaseQ30(q: readonly [number, number, number, number]): [number, number, number] {
{"name": "artifact_write", "arguments": {"name": "walkthrough.md", "title": "Walkthrough", "content": "# Walkthrough\\n- The Hopf map maps \\( S^3 \\) to \\( S^2 \\times S^1 \\), preserving the 4D Hopf map.}}"`;
  const qwenParsed = parseAgentToolCalls(qwenArtifactRaw);
  assert.equal(qwenParsed.calls.length, 1);
  assert.equal(qwenParsed.calls[0].name, 'artifact_write');
  assert.equal(qwenParsed.calls[0].arguments.name, 'walkthrough.md');
  assert.ok(
    String(qwenParsed.calls[0].arguments.content).endsWith('preserving the 4D Hopf map.'),
    `expected clean content ending, got: ${String(qwenParsed.calls[0].arguments.content)}`
  );

  // Unescaped double quotes inside artifact_write content + flat top-level arguments
  const unescapedQuoteRaw = `{"name": "artifact_write", "arguments": {"name": "walkthrough.md", "title": "Hopf Walkthrough", "content": "# Walkthrough\\nFound "Hopf" in CHARTER.md and "UnitS3Q30" in hopf_s3_q30.ts."}}`;
  const unescapedParsed = parseAgentToolCalls(unescapedQuoteRaw);
  assert.equal(unescapedParsed.calls.length, 1);
  assert.equal(unescapedParsed.calls[0].name, 'artifact_write');
  assert.ok(String(unescapedParsed.calls[0].arguments.content).includes('"Hopf"'));

  const flatParsed = parseAgentToolCalls('{"name": "workspace_grep", "query": "Hopf"}');
  assert.equal(flatParsed.calls.length, 1);
  assert.equal(flatParsed.calls[0].name, 'workspace_grep');
  assert.equal(flatParsed.calls[0].arguments.query, 'Hopf');

  // Stream sanitizer hides raw JSON & partial tool tags while preserving normal prose
  const bareStream = sanitizeAssistantToolStream('{"name": "workspace_grep", "arguments": {"query": "Ho', {
    isStreaming: true,
    allowTools: true,
  });
  assert.equal(bareStream.displayText, '');
  assert.equal(bareStream.isToolCallActive, true);
  assert.equal(bareStream.streamingToolName, 'workspace_grep');

  const partialPrefix = sanitizeAssistantToolStream('{"na', { isStreaming: true, allowTools: true });
  assert.equal(partialPrefix.displayText, '');
  assert.equal(partialPrefix.isToolCallActive, true);

  const proseThenTool = sanitizeAssistantToolStream(
    'Searching the workspace now.\n{"name": "workspace_grep", "arguments": {"query": "Hopf"}}',
    { isStreaming: false, allowTools: true }
  );
  assert.equal(proseThenTool.displayText, 'Searching the workspace now.');
  assert.equal(proseThenTool.isToolCallActive, true);
});

test('grepWorkspaceFiles falls back to path matching and task_plan accepts string arrays & malformed fallback JSON', () => {
  const pathHits = grepWorkspaceFiles(
    [
      { path: 'CHARTER.md', content: '# Charter' },
      { path: 'src/engine/hopf_s3_q30.ts', content: 'export function hopfProjectBaseQ30() {}' },
    ],
    'src/engine/hopf_.*.ts'
  );
  assert.equal(pathHits.length, 1);
  assert.equal(pathHits[0].path, 'src/engine/hopf_s3_q30.ts');
  assert.ok(pathHits[0].preview.startsWith('[path match]'));

  const normalized = normalizeTaskSteps([
    'Avoid float conversions in Q30 math',
    { step: 'Cache Hopf base shifts', status: 'in_progress' },
    { text: 'Verify unit tests', status: 'done' },
  ]);
  assert.deepEqual(normalized, [
    { title: 'Avoid float conversions in Q30 math', status: 'pending' },
    { title: 'Cache Hopf base shifts', status: 'in_progress' },
    { title: 'Verify unit tests', status: 'done' },
  ]);

  const malformedTaskPlan = `<tool_call>
{"name": "task_plan", "arguments": {"steps": [{"title": "Keep integer Q30 path", "status": "pending"}, {"title": "Eliminate heap allocations", "status": "pending"`;
  const parsedPlan = parseAgentToolCalls(malformedTaskPlan);
  assert.equal(parsedPlan.calls.length, 1);
  assert.equal(parsedPlan.calls[0].name, 'task_plan');
  const extractedSteps = normalizeTaskSteps(parsedPlan.calls[0].arguments.steps);
  assert.equal(extractedSteps.length, 2);
  assert.equal(extractedSteps[0].title, 'Keep integer Q30 path');

  const stringArrayPlan = `{"name": "task_plan", "arguments": {"steps": ["Profile Q30 multiply shifts", "Verify S3 norm bounds"]}}`;
  const parsedStrPlan = parseAgentToolCalls(stringArrayPlan);
  assert.equal(parsedStrPlan.calls.length, 1);
  assert.equal(normalizeTaskSteps(parsedStrPlan.calls[0].arguments.steps).length, 2);
});

test('detectDegenerateTail catches incrementing-counter and alternating line loops while sparing real file lists and checklists', async () => {
  const incrementingLoop = [
    'The Linux workspace contains the following files:',
    '',
    '.agent/rules/README.md (5 lines)',
    '.agent/workflows/validate.README.md (6 lines)',
    '.agent/workflows/validate.README.md (7 lines)',
    '.agent/workflows/validate.README.md (8 lines)',
    '.agent/workflows/validate.README.md (9 lines)',
  ].join('\n');

  const cutIdx = detectDegenerateTail(incrementingLoop);
  assert.ok(cutIdx > 0, `expected incrementing line loop to trigger, got ${cutIdx}`);
  const trimmed = incrementingLoop.slice(0, cutIdx).trimEnd();
  assert.ok(trimmed.endsWith('.agent/workflows/validate.README.md (6 lines)'));
  assert.ok(!trimmed.includes('(7 lines)'));

  // Alternating 2-line template loop
  const alternatingLoop = [
    'Checking file A (1 lines)',
    'Checking file B (1 lines)',
    'Checking file A (2 lines)',
    'Checking file B (2 lines)',
    'Checking file A (3 lines)',
    'Checking file B (3 lines)',
  ].join('\n');
  assert.ok(detectDegenerateTail(alternatingLoop) > 0);

  // Legitimate real workspace file list must NOT trigger
  const realFileList = [
    '.agent/rules/uor-r4.md (5 lines)',
    '.agent/workflows/refactor.md (8 lines)',
    '.agent/workflows/review.md (8 lines)',
    '.agent/workflows/test.md (7 lines)',
    'CHARTER.md (9 lines)',
    'crates/uor-r4-core/src/cl06_fano.rs (27 lines)',
    'src/engine/d11_integer_serve.ts (39 lines)',
    'src/engine/hopf_s3_q30.ts (54 lines)',
    'src/engine/softmax_free_reads.ts (44 lines)',
    'src/engine/ternary_core.ts (26 lines)',
  ].join('\n');
  assert.equal(detectDegenerateTail(realFileList), -1);

  // Legitimate numbered optimization checklist must NOT trigger
  const checklist = [
    '1. Replace floating-point projections with Q30 integer shifts.',
    '2. Precompute Hopf base lookup tables for hot loops.',
    '3. Keep heap allocations at zero inside inner matvec.',
    '4. Verify all unit tests pass after refactoring.',
  ].join('\n');
  assert.equal(detectDegenerateTail(checklist), -1);

  // Post-tool loop fallback replaces looped/hallucinated reply with grounded tool summary
  const { shouldReplaceLoopedReplyWithToolSummary } = await import('./chatRuntimeLogic');
  assert.equal(
    shouldReplaceLoopedReplyWithToolSummary({
      candidateText: trimmed,
      stoppedReason: 'loop',
      executedLogs: [
        { name: 'linux_exec', ok: true, output: 'Linux localhost 4.19.0-gvisor x86_64 GNU/Linux' },
        { name: 'workspace_list', ok: true, output: realFileList },
      ],
      publishedArtifactNames: [],
    }),
    true
  );

  // Clean EOS post-tool reply is preserved as-is
  assert.equal(
    shouldReplaceLoopedReplyWithToolSummary({
      candidateText: 'Kernel is Linux 4.19.0-gvisor and the workspace contains 10 files including CHARTER.md and src/engine/hopf_s3_q30.ts.',
      stoppedReason: 'eos',
      executedLogs: [
        { name: 'linux_exec', ok: true, output: 'Linux localhost 4.19.0-gvisor x86_64 GNU/Linux' },
      ],
      publishedArtifactNames: [],
    }),
    false
  );
});

test('task_plan rejects placeholder Step 1/Step 2 checklists and post-tool prompt avoids copyable Step 1 JSON templates', async () => {
  const { areTaskStepsPlaceholders, isPlaceholderTaskStepTitle } = await import('./agentToolHarness');
  const { buildPostToolFollowupPrompt } = await import('./chatRuntimeLogic');

  assert.equal(isPlaceholderTaskStepTitle('Step 1'), true);
  assert.equal(isPlaceholderTaskStepTitle('Step 2'), true);
  assert.equal(isPlaceholderTaskStepTitle('Task 3'), true);
  assert.equal(isPlaceholderTaskStepTitle('TODO'), true);
  assert.equal(
    isPlaceholderTaskStepTitle('Eliminate q1.map(BigInt) array allocations in hamiltonComposeQ30'),
    false
  );

  assert.equal(
    areTaskStepsPlaceholders([
      { title: 'Step 1', status: 'pending' },
      { title: 'Step 2', status: 'pending' },
    ]),
    true
  );
  assert.equal(
    areTaskStepsPlaceholders([
      { title: 'Replace BigInt conversions in hopfProjectBaseQ30 with hi/lo integer limbs', status: 'pending' },
      { title: 'Reuse preallocated output tuple buffers to eliminate heap allocations', status: 'pending' },
    ]),
    false
  );

  const followup = buildPostToolFollowupPrompt({
    userPrompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
    toolResponsesText: '<tool_response name="workspace_read" ok="true">\nexport function hopfProjectBaseQ30...\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
  });
  assert.ok(!followup.includes('"title": "Step 1"'), 'Must not include copyable Step 1 JSON template');
  assert.ok(followup.includes('task_plan'));
});




