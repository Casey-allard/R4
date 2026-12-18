import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import test from 'node:test';
import {
  decodeUordPacket,
  encodeUordPacket,
  floatLogProbToQ88,
  q88ToFloatLogProb,
} from './uorDistillSchema.ts';

test('UORD v1 packet round-trips sparse top-K teacher logits and rejects 1-byte tamper', () => {
  const tokens = [
    {
      tokenId: 42,
      candidates: [
        { id: 100, q88LogProb: floatLogProbToQ88(-0.25) },
        { id: 200, q88LogProb: floatLogProbToQ88(-1.5) },
        { id: 300, q88LogProb: floatLogProbToQ88(-4.125) },
      ],
    },
    {
      tokenId: 999,
      candidates: [
        { id: 5, q88LogProb: floatLogProbToQ88(-0.125) },
        { id: 77, q88LogProb: floatLogProbToQ88(-2.75) },
        { id: 1234, q88LogProb: floatLogProbToQ88(-6.5) },
      ],
    },
  ];

  const encoded = encodeUordPacket({ vocabSize: 32000, topK: 3, tokens });
  const decoded = decodeUordPacket(encoded);
  assert.equal(decoded.version, 1);
  assert.equal(decoded.numTokens, 2);
  assert.equal(decoded.topK, 3);
  assert.equal(decoded.vocabSize, 32000);
  assert.equal(q88ToFloatLogProb(decoded.tokens[0].candidates[0].q88LogProb), -0.25);
  assert.deepEqual(decoded.tokens, tokens);

  // Planted 1-byte corruption inside payload must fail SHA-256 verification
  const tampered = encoded.slice();
  tampered[26] ^= 0x01;
  assert.throws(() => decodeUordPacket(tampered), /SHA-256 mismatch/i);

  // Cross-language byte-exact verification against Python Lane 2 packager
  const pyHex = execFileSync(
    'python3',
    ['scripts/lane2/distill_and_rlvr.py', '--emit-fixture-hex'],
    { encoding: 'utf8' }
  ).trim();
  const tsHex = Buffer.from(encoded).toString('hex');
  assert.equal(tsHex, pyHex);
});
