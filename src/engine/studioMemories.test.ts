import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createStudioMemory,
  formatUserMemoriesForContext,
  loadStudioMemories,
  saveStudioMemories,
  STUDIO_MEMORIES_STORAGE_KEY,
} from './studioMemories.ts';

test('studioMemories creates, saves, loads, and formats active rules with char budgeting', () => {
  const store = new Map<string, string>();
  const mockStorage = {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => {
      store.set(k, v);
    },
  };

  const r1 = createStudioMemory({
    kind: 'rule',
    content: 'Always verify changes with npm run lint and unit tests before replying.',
  });
  const r2 = createStudioMemory({
    kind: 'memory',
    title: 'Hardware Charter',
    content: 'Never emit exp(), softmax(), or sigmoid() in served integer weights.',
  });
  const disabled = { ...createStudioMemory({ content: 'Ignored disabled note' }), enabled: false };

  saveStudioMemories([r1, r2, disabled], mockStorage);
  assert.ok(store.has(STUDIO_MEMORIES_STORAGE_KEY));

  const reloaded = loadStudioMemories(mockStorage);
  assert.equal(reloaded.length, 3);
  assert.equal(reloaded[2].enabled, false);

  const formatted = formatUserMemoriesForContext(reloaded, 220);
  assert.match(formatted, /Studio Persistent Rules & Memories/);
  assert.match(formatted, /User Rule/);
  assert.doesNotMatch(formatted, /Ignored disabled note/);
  assert.ok(formatted.length <= 280);
});
