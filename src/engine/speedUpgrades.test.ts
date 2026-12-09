import test from 'node:test';
import assert from 'node:assert/strict';
import {
  formatThinkingBudgetLabel,
  resolveAdaptiveThinkingBudget,
  sanitizeThinkingBudget,
} from './chatRuntimeLogic';
import {
  applyWindowedPenaltiesToCandidates,
  detectOpenThoughtCloseTag,
} from './convertedUorR4Model';
import {
  SpeculativeHopfDraftEngine,
  verifySpeculativeDraftTopK,
} from './speculativeHopfDraft';
import {
  AGENT_TOOL_REGISTRY,
  buildOpenAiToolSchemas,
  getDefaultEnabledTools,
  parseAgentToolCalls,
} from './agentToolHarness';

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

test('agentToolHarness keeps 16 built-in tools and accepts dynamic mcp__* tools', () => {
  assert.equal(AGENT_TOOL_REGISTRY.length, 16);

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

