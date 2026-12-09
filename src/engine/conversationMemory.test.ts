import test from 'node:test';
import assert from 'node:assert/strict';
import { compactConversationHistory } from './conversationMemory';

test('compactConversationHistory keeps short threads untouched and compresses older turns cleanly', () => {
  const short = compactConversationHistory([
    { role: 'user', content: 'Hi, my name is Ada.' },
    { role: 'assistant', content: 'Hello Ada!' },
  ]);
  assert.equal(short.memorySummary, '');
  assert.equal(short.summarizedTurnCount, 0);
  assert.equal(short.recentTurns.length, 2);

  const longTurns = [
    { role: 'user' as const, content: 'My name is Ada and I live in Lisbon. Please inspect src/engine/hopf.ts.' },
    { role: 'assistant' as const, content: 'I checked src/engine/hopf.ts and found the Q30 normalization.' },
    { role: 'user' as const, content: 'Also check uploads/roadmap.md for Q4 targets.' },
    { role: 'assistant' as const, content: 'uploads/roadmap.md sets Q4 latency target at 50ms.' },
    { role: 'user' as const, content: 'Let us optimize the prefill loop next.' },
    { role: 'assistant' as const, content: 'Batched prefill is now active.' },
    { role: 'user' as const, content: 'Great, now check if anything regressed.' },
    { role: 'assistant' as const, content: 'All 56 tests pass.' },
  ];

  const compact = compactConversationHistory(longTurns, {
    recentTurnCount: 4,
    maxSummaryChars: 420,
  });

  assert.equal(compact.summarizedTurnCount, 4);
  assert.equal(compact.recentTurns.length, 4);
  assert.ok(compact.memorySummary.includes('Ada'));
  assert.ok(compact.memorySummary.includes('src/engine/hopf.ts'));
  assert.ok(compact.memorySummary.includes('uploads/roadmap.md'));
  assert.ok(compact.memorySummary.length <= 420);
});
