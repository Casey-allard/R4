import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildPrefixStableMessages,
  compactConversationHistory,
  summarizeTurnToolsForMemory,
} from './conversationMemory';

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

test('buildPrefixStableMessages preserves byte-identical prefixes across turns and stabilizes watermark compaction', () => {
  const systemPrompt = 'You are UOR-R4 local agent.';
  const turn1ModelPrompt = 'Workspace files: src/engine/hopf_s3_q30.ts\n\nUser request:\nInspect Hopf.';
  const turn1Reply = 'Hopf projection uses Q1.30 fixed-point arithmetic without floats.';
  const toolSummary = summarizeTurnToolsForMemory([
    { name: 'workspace_read', args: { path: 'src/engine/hopf_s3_q30.ts' }, ok: true },
    { name: 'artifact_write', args: { name: 'walkthrough.md' }, ok: true },
    { name: 'workspace_read', args: { path: 'missing.ts' }, ok: false },
  ]);
  assert.equal(
    toolSummary,
    '[Actions completed: read src/engine/hopf_s3_q30.ts; published walkthrough.md]'
  );

  // Turn 1
  const t1 = buildPrefixStableMessages({
    systemPrompt,
    priorTurns: [],
    currentUserContent: turn1ModelPrompt,
    maxPromptChars: 4000,
  });
  assert.equal(t1.compacted, false);
  assert.equal(t1.messages.length, 2);

  // Turn 2: Turn 1's messages[0..1] must be byte-identical to t1.messages[0..1] for 100% KV reuse!
  const t2 = buildPrefixStableMessages({
    systemPrompt,
    priorTurns: [
      { role: 'user', content: 'Inspect Hopf.', modelPrompt: turn1ModelPrompt },
      { role: 'assistant', content: turn1Reply, toolSummary },
    ],
    currentUserContent: 'How does it avoid overflow?',
    maxPromptChars: 4000,
    pinnedMemory: t1.nextPinnedMemory,
  });
  assert.equal(t2.compacted, false);
  assert.deepEqual(t2.messages.slice(0, 2), t1.messages);
  assert.ok(t2.messages[2].content.includes('[Actions completed: read src/engine/hopf_s3_q30.ts'));
  assert.ok(t2.messages[2].content.includes(turn1Reply));

  // Turn 3: t2's entire prefix messages[0..3] stays byte-identical!
  const t3 = buildPrefixStableMessages({
    systemPrompt,
    priorTurns: [
      { role: 'user', content: 'Inspect Hopf.', modelPrompt: turn1ModelPrompt },
      { role: 'assistant', content: turn1Reply, toolSummary },
      { role: 'user', content: 'How does it avoid overflow?', modelPrompt: 'How does it avoid overflow?' },
      { role: 'assistant', content: 'It uses BigInt intermediate products.' },
    ],
    currentUserContent: 'Summarize in one line.',
    maxPromptChars: 4000,
    pinnedMemory: t2.nextPinnedMemory,
  });
  assert.equal(t3.compacted, false);
  assert.deepEqual(t3.messages.slice(0, 4), t2.messages);

  // Watermark compaction when budget is tight stays pinned on the next turn
  const bigTurns = Array.from({ length: 8 }, (_, idx) => ({
    role: (idx % 2 === 0 ? 'user' : 'assistant') as 'user' | 'assistant',
    content: `Turn ${idx}: ${'x'.repeat(180)}`,
  }));
  const c1 = buildPrefixStableMessages({
    systemPrompt,
    priorTurns: bigTurns,
    currentUserContent: 'Next question',
    maxPromptChars: 950,
    keepRecentTurnsOnCompact: 2,
  });
  assert.equal(c1.compacted, true);
  assert.ok(c1.nextPinnedMemory !== null);
  assert.equal(c1.nextPinnedMemory.coveredTurnCount, 6);

  // Following turn reuses the pinned summary byte-for-byte without re-compacting
  const c2 = buildPrefixStableMessages({
    systemPrompt,
    priorTurns: [
      ...bigTurns,
      { role: 'user', content: 'Next question' },
      { role: 'assistant', content: 'Short answer' },
    ],
    currentUserContent: 'One more',
    maxPromptChars: 1400,
    pinnedMemory: c1.nextPinnedMemory,
    keepRecentTurnsOnCompact: 2,
  });
  assert.equal(c2.compacted, false);
  assert.deepEqual(c2.messages.slice(0, 4), c1.messages.slice(0, 4));
});

