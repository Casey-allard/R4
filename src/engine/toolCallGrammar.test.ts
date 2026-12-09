import test from 'node:test';
import assert from 'node:assert/strict';
import {
  analyzeToolCallGrammarState,
  applyToolCallGrammarBiasToCandidates,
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
});

test('applyToolCallGrammarBiasToCandidates boosts valid tool continuations and suppresses hallucinated names', () => {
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
});
