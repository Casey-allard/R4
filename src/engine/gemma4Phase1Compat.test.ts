import test from 'node:test';
import assert from 'node:assert/strict';

import { ByteLevelBpeTokenizer, HfTokenizerJson } from './bpeTokenizer';
import { splitModelThinkingOutput } from './chatRuntimeLogic';
import { detectOpenThoughtCloseTag } from './convertedUorR4Model';
import { parseAgentToolCalls, sanitizeAssistantToolStream } from './agentToolHarness';
import {
  analyzeToolCallGrammarState,
  applyToolCallGrammarBiasToCandidates,
  hasCompletedToolCallBlock,
  isToolCallGrammarPrefix,
} from './toolCallGrammar';
import {
  SpeculativeHopfDraftEngine,
  parseDistilledD11DraftJson,
} from './speculativeHopfDraft';

/**
 * Mirrors the exact Gemma-4 E4B UOR4 v3 embedded tokenizer reported by the Phase-1 export:
 *  - `<eos>` = 1, `<bos>` = 2, `<|turn>` = 105, `<turn|>` = 106 (stored in vocab, not necessarily added_tokens)
 *  - `<|thought>`, `<thought|>`, `<tool_call>`, `</tool_call>` are NOT single tokens;
 *    they encode/decode as multi-token plain-text pieces.
 */
function buildGemma4Phase1MockTokenizer(): ByteLevelBpeTokenizer {
  const vocab: Record<string, number> = {
    '<pad>': 0,
    '<eos>': 1,
    '<bos>': 2,
    '<|turn>': 105,
    '<turn|>': 106,
    '\n': 10,
    '<': 20,
    '|': 21,
    '>': 22,
    '/': 23,
    '_': 24,
    'thought': 25,
    'tool': 26,
    'call': 27,
    '{': 28,
    '}': 29,
    '"': 30,
    ':': 31,
    ',': 32,
    'name': 33,
    'arguments': 34,
    'workspace': 35,
    'grep': 36,
    'query': 37,
    'Hopf': 38,
    '\u2581': 39,
    '\u2581the': 40,
    '\u2581Lisbon': 41,
    '\u2581Milo': 42,
    'user': 43,
    'model': 44,
    'system': 45,
    'Plan': 46,
    'Answer': 47,
  };
  const json: HfTokenizerJson = {
    // Deliberately omit added_tokens to prove vocab-resident <turn|>=106 & <eos>=1 still work!
    added_tokens: [],
    model: {
      type: 'BPE',
      vocab,
      merges: [],
    },
  };
  return new ByteLevelBpeTokenizer(json);
}

test('Gemma-4 Phase-1 tokenizer handles vocab-resident <turn|>=106 and <eos>=1 while keeping thought/tool tags multi-token', () => {
  const tok = buildGemma4Phase1MockTokenizer();

  assert.equal(tok.chatFormat, 'gemma4');
  assert.equal(tok.isSentencePiece, true);
  assert.equal(tok.stopTokenIds.has(106), true, '<turn|> = 106 must be a stop token');
  assert.equal(tok.stopTokenIds.has(1), true, '<eos> = 1 must be a stop token');
  assert.equal(tok.tokenToId.has('<|thought>'), false);
  assert.equal(tok.tokenToId.has('<thought|>'), false);
  assert.equal(tok.tokenToId.has('<tool_call>'), false);
  assert.equal(tok.tokenToId.has('</tool_call>'), false);

  const prompt = tok.formatChatPrompt([{ role: 'user', content: 'Milo' }]);
  const encoded = tok.encode(prompt);
  assert.equal(encoded[0], 2, '<bos> must encode as single ID 2');
  assert.equal(encoded[1], 105, '<|turn> must encode as single ID 105');
  assert.ok(encoded.includes(106), '<turn|> must encode as single ID 106');

  // Multi-token plain-text round-trip for <|thought>, <thought|>, <tool_call>, </tool_call>
  const multiTokenIds = [
    20, 21, 25, 22, // <|thought>
    46, // Plan
    20, 25, 21, 22, // <thought|>
    10,
    20, 26, 24, 27, 22, // <tool_call>
    28, 30, 33, 30, 31, 30, 35, 24, 36, 30, 32, 30, 34, 30, 31, 28, 30, 37, 30, 31, 30, 38, 30, 29, 29,
    20, 23, 26, 24, 27, 22, // </tool_call>
  ];
  const decoded = tok.decode(multiTokenIds, true);
  assert.equal(
    decoded,
    '<|thought>Plan<thought|>\n<tool_call>{"name":"workspace_grep","arguments":{"query":"Hopf"}}</tool_call>'
  );

  const split = splitModelThinkingOutput(decoded, false);
  assert.equal(split.thoughtText, 'Plan');
  assert.equal(split.isThinking, false);

  const parsed = parseAgentToolCalls(split.answerText);
  assert.equal(parsed.calls.length, 1);
  assert.equal(parsed.calls[0].name, 'workspace_grep');
  assert.equal(parsed.calls[0].arguments.query, 'Hopf');
});

test('Tool-call grammar & stop detection ignore <tool_call> inside <|thought> and handle multi-token tags after <thought|>', () => {
  // 1. Inside unclosed <|thought>, even a full </tool_call> must NOT halt generation or activate tool grammar
  const midThoughtWithToolMention =
    '<|thought>I will run <tool_call>{"name":"workspace_grep","arguments":{"query":"Hopf"}}</tool_call> once done';
  assert.equal(detectOpenThoughtCloseTag(midThoughtWithToolMention).inThought, true);
  assert.equal(detectOpenThoughtCloseTag(midThoughtWithToolMention).closeTag, '<thought|>');
  assert.equal(hasCompletedToolCallBlock(midThoughtWithToolMention), false);
  assert.equal(isToolCallGrammarPrefix(midThoughtWithToolMention), false);
  assert.equal(analyzeToolCallGrammarState(midThoughtWithToolMention).active, false);

  // 2. Right after <thought|>\n, multi-token plain-text `<tool_call>` pieces pause speculation cleanly
  const afterThoughtPartial1 = '<|thought>Thinking about searching the repo for Hopf.<thought|>\n<';
  const afterThoughtPartial2 = '<|thought>Thinking about searching the repo for Hopf.<thought|>\n<tool';
  assert.equal(isToolCallGrammarPrefix(afterThoughtPartial1), true);
  assert.equal(isToolCallGrammarPrefix(afterThoughtPartial2), true);

  // 3. Streaming sanitizer hides multi-token `<` / `<to` / `<tool` prefixes without flickering
  const san1 = sanitizeAssistantToolStream('Checking files now.\n<to', {
    isStreaming: true,
    allowTools: true,
  });
  assert.equal(san1.displayText, 'Checking files now.');
  assert.equal(san1.isToolCallActive, true);

  // 4. Multi-token `</tool_call>` steering in close_tag phase boosts each remaining piece (`</`, `tool`, `_`, `call`, `>`)
  const partialCloseText =
    '<|thought>Search first.<thought|>\n<tool_call>{"name":"workspace_grep","arguments":{"query":"Hopf"}}</tool';
  const state = analyzeToolCallGrammarState(partialCloseText);
  assert.equal(state.active, true);
  assert.equal(state.phase, 'close_tag');
  assert.equal(state.partialCloseTag, '</tool');

  const candIds = new Uint32Array([1, 2, 3]);
  const candLogits = new Float32Array([1.0, 1.0, 1.0]);
  const pieces: Record<number, string> = { 1: 'foo', 2: '_call>', 3: 'bar' };
  const boosted = applyToolCallGrammarBiasToCandidates({
    state,
    candidateIds: candIds,
    candidateLogits: candLogits,
    count: 3,
    decodeTokenPiece: (id) => pieces[id] ?? '',
    allowedToolNames: ['workspace_grep'],
  });
  assert.equal(boosted, true);
  assert.ok(candLogits[1] > candLogits[0] && candLogits[1] > candLogits[2]);

  // 5. Once `</tool_call>` completes after `<thought|>`, hasCompletedToolCallBlock returns true
  assert.equal(hasCompletedToolCallBlock(`${partialCloseText}_call>`), true);
});

test('parseDistilledD11DraftJson & SpeculativeHopfDraftEngine match Python export_d11_draft_table bigram and unigram hashes', () => {
  // Exact Python `_mix_key_u32` formula from scripts/qat_gemma4_uor_r4.py
  const mixPy = (h: number, v: number): number =>
    Math.imul((h ^ (v >>> 0)) >>> 0, 0x01000193) >>> 0;

  // Suppose Python distilled sequence [105, 44, 10, 47] (<|turn>, model, \n, Answer)
  const h1 = mixPy(0x811c9dc5, 44);
  const k1 = mixPy(h1, 1); // unigram [44] -> 999 (distractor)
  const h2 = mixPy(h1, 105);
  const k2 = mixPy(h2, 2); // bigram [105, 44] -> 10 (exact match should win over unigram!)

  const payload = JSON.stringify({
    format: 'uor-r4-d11-draft-v1',
    num_entries: 2,
    entries: [
      [k1, 999, 0.55],
      [k2, 10, 0.91],
    ],
  });

  const parsed = parseDistilledD11DraftJson(payload);
  assert.equal(parsed.format, 'uor-r4-d11-draft-v1');
  assert.equal(parsed.entryCount, 2);

  const engine = new SpeculativeHopfDraftEngine(parsed.table);
  assert.equal(engine.getDistilledEntryCount(), 2);

  // Observe token 105, then propose draft starting from anchor 44 (history tail = [105, 44])
  engine.observeToken(105);
  const proposal = engine.proposeDraft(44, 1, new Set([106, 1]));
  assert.deepEqual(proposal.tokens, [10], 'Bigram k2 entry must take priority over unigram k1 entry');
  assert.ok(Math.abs(proposal.probs[0] - 0.91) < 1e-4);

  // Reject malformed draft JSON cleanly
  assert.throws(
    () => parseDistilledD11DraftJson('{"format":"wrong-v9","entries":[]}'),
    /Unsupported D11 draft format/
  );
  assert.throws(
    () => parseDistilledD11DraftJson('{"format":"uor-r4-d11-draft-v1","entries":[]}'),
    /0 valid transition entries/
  );
});
