import test from 'node:test';
import assert from 'node:assert/strict';
import {
  analyzeToolCallGrammarState,
  applyToolCallGrammarBiasToCandidates,
  isToolCallGrammarPrefix,
} from './toolCallGrammar';

test('analyzeToolCallGrammarState stays idle outside <tool_call> and tracks JSON phases inside', () => {
  assert.equal(analyzeToolCallGrammarState('Hello world, here is your answer.').active, false);
  assert.equal(
    analyzeToolCallGrammarState('<tool_call>{"name":"workspace_list","arguments":{}}</tool_call>\nDone').active,
    false
  );

  const openBrace = analyzeToolCallGrammarState('Checking now.\n<tool_call>');
  assert.equal(openBrace.active, true);
  assert.equal(openBrace.phase, 'open_brace');

  const toolName = analyzeToolCallGrammarState('<tool_call>{"name":"work');
  assert.equal(toolName.active, true);
  assert.equal(toolName.phase, 'tool_name');
  assert.equal(toolName.partialToolName, 'work');

  const afterName = analyzeToolCallGrammarState('<tool_call>{"name":"workspace_read"');
  assert.equal(afterName.active, true);
  assert.equal(afterName.phase, 'after_name');

  const argsPhase = analyzeToolCallGrammarState('<tool_call>{"name":"workspace_read","arguments":{"path":"a.md"');
  assert.equal(argsPhase.active, true);
  assert.equal(argsPhase.phase, 'arguments');

  const closePhase = analyzeToolCallGrammarState('<tool_call>{"name":"workspace_read","arguments":{"path":"a.md"}}');
  assert.equal(closePhase.active, true);
  assert.equal(closePhase.phase, 'close_tag');

  // Bare JSON tool call emitted without <tool_call> wrapper
  const bareName = analyzeToolCallGrammarState('{"name": "');
  assert.equal(bareName.active, true);
  assert.equal(bareName.phase, 'tool_name');
  assert.equal(bareName.partialToolName, '');
  assert.equal(
    analyzeToolCallGrammarState('{"name": "workspace_grep", "arguments": {"query": "Hopf"}}').active,
    false
  );

  // Speculative prefix guard pauses on `{` or `<tool_call` but not normal prose
  assert.equal(isToolCallGrammarPrefix('{'), true);
  assert.equal(isToolCallGrammarPrefix('{"name": "web_'), true);
  assert.equal(isToolCallGrammarPrefix('Sure, let me explain how this works.'), false);
});

test('applyToolCallGrammarBiasToCandidates boosts valid tool continuations and hard-masks hallucinated names', () => {
  const pieces: Record<number, string> = {
    1: 'space_read"',
    2: 'space_fake"',
    3: 'open_bash"',
  };
  const ids = new Uint32Array([1, 2, 3]);
  const logits = new Float32Array([1.0, 2.5, 3.0]);

  const state = analyzeToolCallGrammarState('<tool_call>{"name":"work');
  const applied = applyToolCallGrammarBiasToCandidates({
    state,
    candidateIds: ids,
    candidateLogits: logits,
    count: 3,
    decodeTokenPiece: (id) => pieces[id] ?? '',
    allowedToolNames: ['workspace_read', 'workspace_list', 'linux_exec'],
  });

  assert.equal(applied, true);
  assert.ok(logits[0] > logits[1] && logits[0] > logits[2], 'valid workspace_read continuation must win');
  assert.ok(logits[1] < -1e8 && logits[2] < -1e8, 'invalid tool names must be hard-masked');

  // Single-token ` "web` jump right after `{"name":` must be hard-masked when only `artifact_write` is allowed
  const beforeQuote = analyzeToolCallGrammarState('{"name":');
  assert.equal(beforeQuote.active, true);
  assert.equal(beforeQuote.phase, 'before_tool_name');
  const jumpPieces: Record<number, string> = {
    10: ' "artifact',
    11: ' "web',
    12: ' "',
  };
  const jumpIds = new Uint32Array([10, 11, 12]);
  const jumpLogits = new Float32Array([1.0, 9.0, 0.5]);
  const jumpApplied = applyToolCallGrammarBiasToCandidates({
    state: beforeQuote,
    candidateIds: jumpIds,
    candidateLogits: jumpLogits,
    count: 3,
    decodeTokenPiece: (id) => jumpPieces[id] ?? '',
    allowedToolNames: ['artifact_write'],
  });
  assert.equal(jumpApplied, true);
  assert.ok(jumpLogits[0] > jumpLogits[1], ' "artifact must beat disallowed  "web');
  assert.ok(jumpLogits[2] > jumpLogits[1], 'opening quote must stay allowed');
  assert.ok(jumpLogits[1] < -1e8, 'disallowed single-token jump  "web must be hard-masked');
});
