import test from 'node:test';
import assert from 'node:assert/strict';
import { ByteLevelBpeTokenizer, HfTokenizerJson } from './bpeTokenizer';
import {
  buildAvailableChatModels,
  isPrematureAckOnly,
  resolveEndpointMaxTokens,
  resolveLocalMaxNewTokens,
  sanitizeMaxOutputTokens,
} from './chatRuntimeLogic';

test('ByteLevelBpeTokenizer never treats Qwen2.5/GPT-2 token ID 0 ("!") or 2 ("#") as EOS stop tokens', () => {
  const qwenLikeTokenizer: HfTokenizerJson = {
    model: {
      type: 'BPE',
      vocab: {
        '!': 0,
        '"': 1,
        '#': 2,
        '.': 13,
        '?': 30,
        OK: 100,
        Done: 101,
      },
      merges: [],
    },
    added_tokens: [
      { id: 151643, content: '<|endoftext|>', special: true },
      { id: 151644, content: '<|im_start|>', special: true },
      { id: 151645, content: '<|im_end|>', special: true },
    ],
  };

  const tok = new ByteLevelBpeTokenizer(qwenLikeTokenizer);
  assert.equal(tok.stopTokenIds.has(0), false, 'ID 0 ("!") must NOT be a stop token');
  assert.equal(tok.stopTokenIds.has(1), false, 'ID 1 (""") must NOT be a stop token');
  assert.equal(tok.stopTokenIds.has(2), false, 'ID 2 ("#") must NOT be a stop token');
  assert.equal(tok.stopTokenIds.has(151645), true, '<|im_end|> must be a stop token');
  assert.equal(tok.stopTokenIds.has(151643), true, '<|endoftext|> must be a stop token');

  // Core sentence punctuation must be protected from repetition/frequency penalties
  assert.equal(tok.punctuationTokenIds.has(0), true, '"!" should be in punctuationTokenIds');
  assert.equal(tok.punctuationTokenIds.has(13), true, '"." should be in punctuationTokenIds');
  assert.equal(tok.punctuationTokenIds.has(30), true, '"?" should be in punctuationTokenIds');
  assert.equal(tok.punctuationTokenIds.has(100), false, 'regular words must NOT be in punctuationTokenIds');
});

test('ByteLevelBpeTokenizer still stops on named <pad>/<eos>/<turn|> in SentencePiece (Gemma-4) vocabs', () => {
  const gemmaLikeTokenizer: HfTokenizerJson = {
    model: {
      type: 'BPE',
      vocab: {
        '\u2581': 5,
        '\u2581the': 6,
        '.': 7,
        '!': 8,
      },
      merges: [],
    },
    added_tokens: [
      { id: 0, content: '<pad>', special: true },
      { id: 1, content: '<eos>', special: true },
      { id: 2, content: '<bos>', special: true },
      { id: 105, content: '<|turn>', special: true },
      { id: 106, content: '<turn|>', special: true },
    ],
  };

  const tok = new ByteLevelBpeTokenizer(gemmaLikeTokenizer);
  assert.equal(tok.chatFormat, 'gemma4');
  assert.equal(tok.stopTokenIds.has(0), true, 'named <pad> at ID 0 is a stop token');
  assert.equal(tok.stopTokenIds.has(1), true, 'named <eos> at ID 1 is a stop token');
  assert.equal(tok.stopTokenIds.has(106), true, 'named <turn|> at ID 106 is a stop token');
  assert.equal(tok.stopTokenIds.has(7), false, '"." is never a stop token');
  assert.equal(tok.stopTokenIds.has(8), false, '"!" is never a stop token');
});

test('MaxOutputTokensSetting sanitizes and resolves cleanly for both local and endpoint models', () => {
  assert.equal(sanitizeMaxOutputTokens('auto'), 'auto');
  assert.equal(sanitizeMaxOutputTokens(''), 'auto');
  assert.equal(sanitizeMaxOutputTokens(50), 128);
  assert.equal(sanitizeMaxOutputTokens(4096), 4096);
  assert.equal(sanitizeMaxOutputTokens(999999), 32768);

  assert.equal(resolveEndpointMaxTokens('auto'), 4096);
  assert.equal(resolveEndpointMaxTokens(8192), 8192);

  assert.equal(resolveLocalMaxNewTokens('auto', 2048), 1536);
  assert.equal(resolveLocalMaxNewTokens(4096, 2048), 1792);
  assert.equal(resolveLocalMaxNewTokens(512, 2048), 512);
});

test('isPrematureAckOnly catches non-actionable "ok"/"sure" stubs without false positives', () => {
  const realRequest = 'Read src/engine/hopf_s3_q30.ts and explain the fiber projection.';
  assert.equal(isPrematureAckOnly('ok', realRequest, 0), true);
  assert.equal(isPrematureAckOnly('Okay!', realRequest, 0), true);
  assert.equal(isPrematureAckOnly('Sure, let me check.', realRequest, 0), false);
  assert.equal(isPrematureAckOnly('Sure.', realRequest, 0), true);
  // Should NOT trigger when tools already ran or user just said "hi"
  assert.equal(isPrematureAckOnly('ok', realRequest, 1), false);
  assert.equal(isPrematureAckOnly('ok', 'hi there', 0), false);
  assert.equal(
    isPrematureAckOnly('The Hopf projection maps unit S^3 quaternions onto S^2 x S^1.', realRequest, 0),
    false
  );
});

test('buildAvailableChatModels strictly includes only loaded/built-in/configured models', () => {
  const minimal = buildAvailableChatModels({
    convertedLoaded: false,
    convertedModelId: null,
    convertedBackend: null,
    endpointBaseUrl: '',
    endpointModels: [],
  });
  assert.equal(minimal.length, 1);
  assert.equal(minimal[0].label, '4D Hopf Local');

  const populated = buildAvailableChatModels({
    convertedLoaded: true,
    convertedModelId: 'Qwen/Qwen2.5-1.5B-Instruct',
    convertedBackend: 'webgpu-popcnt',
    endpointBaseUrl: 'http://localhost:11434/v1',
    endpointModels: ['deepseek-flash', 'deepseek-v4-pro'],
  });
  assert.equal(populated.length, 4);
  assert.deepEqual(
    populated.map((m) => m.label),
    ['Qwen2.5-1.5B-Instruct', '4D Hopf Local', 'deepseek-flash', 'deepseek-v4-pro']
  );
});
