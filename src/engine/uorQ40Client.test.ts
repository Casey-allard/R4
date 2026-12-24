import assert from 'node:assert/strict';
import test from 'node:test';
import {
  formatQwen4NoThinkChatPrompt,
  normalizeUorQ40ManifestUrl,
  PREBUILT_UORQ40_MODELS,
} from './uorQ40Client.ts';

test('PREBUILT_UORQ40_MODELS includes P7-L1E 4.999 GB Qwen4 UORQ40 package', () => {
  const m = PREBUILT_UORQ40_MODELS.find((x) => x.id === 'caseyallard-qwen4-35b-a3b-uorq40-5gb');
  assert.ok(m);
  assert.equal(m.checkpoint, 'e5_polish512_step256');
  assert.equal(m.qsaMode, 'ratpoly16');
  assert.equal(m.totalBytes, 4_998_838_666);
  assert.equal(m.hotBootBytes, 947_663_774);
  assert.equal(
    m.manifestUrl,
    'https://huggingface.co/caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb/resolve/main/manifest.uorq40.json'
  );
});

test('normalizeUorQ40ManifestUrl accepts shorthand, blob, and resolve HF URLs', () => {
  assert.equal(
    normalizeUorQ40ManifestUrl('caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb'),
    'https://huggingface.co/caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb/resolve/main/manifest.uorq40.json'
  );
  assert.equal(
    normalizeUorQ40ManifestUrl(
      'https://huggingface.co/caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb/blob/main/manifest.uorq40.json'
    ),
    'https://huggingface.co/caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb/resolve/main/manifest.uorq40.json'
  );
  assert.equal(
    normalizeUorQ40ManifestUrl(
      'https://hf.co/caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb/resolve/main/manifest.uorq40.json'
    ),
    'https://huggingface.co/caseyallard/uor-r4-qwen4-35b-a3b-uorq40-5gb/resolve/main/manifest.uorq40.json'
  );
});

test('normalizeUorQ40ManifestUrl rejects insecure, non-HF, credentialed, and traversal URLs', () => {
  assert.throws(() => normalizeUorQ40ManifestUrl(''));
  assert.throws(() =>
    normalizeUorQ40ManifestUrl('http://huggingface.co/a/b/resolve/main/manifest.uorq40.json')
  );
  assert.throws(() =>
    normalizeUorQ40ManifestUrl('https://evil.example/a/b/resolve/main/manifest.uorq40.json')
  );
  assert.throws(() =>
    normalizeUorQ40ManifestUrl('https://user:pass@huggingface.co/a/b/resolve/main/manifest.uorq40.json')
  );
  assert.throws(() =>
    normalizeUorQ40ManifestUrl('https://huggingface.co/a/b/resolve/main/../manifest.uorq40.json')
  );
  assert.throws(() =>
    normalizeUorQ40ManifestUrl('https://huggingface.co/a/b/resolve/main/README.md')
  );
});

test('formatQwen4NoThinkChatPrompt matches exact P7-L1E non-think template', () => {
  const single = formatQwen4NoThinkChatPrompt([{ role: 'user', content: 'hi' }]);
  assert.equal(
    single,
    '<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
  );
  const multi = formatQwen4NoThinkChatPrompt([
    { role: 'system', content: 'Be brief.' },
    { role: 'user', content: 'What is 17 * 13?' },
    { role: 'assistant', content: '221' },
    { role: 'user', content: 'Subtract 21.' },
  ]);
  assert.equal(
    multi,
    '<|im_start|>system\nBe brief.<|im_end|>\n' +
      '<|im_start|>user\nWhat is 17 * 13?<|im_end|>\n' +
      '<|im_start|>assistant\n<think>\n\n</think>\n\n221<|im_end|>\n' +
      '<|im_start|>user\nSubtract 21.<|im_end|>\n' +
      '<|im_start|>assistant\n<think>\n\n</think>\n\n'
  );
});
