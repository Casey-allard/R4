import test from 'node:test';
import assert from 'node:assert/strict';
import {
  acceptSingleHunkIntoBaseline,
  computeDiffHunks,
  createTurnCheckpoint,
  diffCheckpointEditedPaths,
  rejectSingleHunk,
} from './diffAndCheckpoints';
import type { WorkspaceFile } from './d11Runtime';

test('computeDiffHunks separates distant edits into independent hunks', () => {
  const before = [
    'line 1',
    'line 2',
    'line 3',
    'line 4',
    'line 5',
    'line 6',
    'line 7',
    'line 8',
    'line 9',
    'line 10',
  ].join('\n');

  const after = [
    'line 1',
    'line 2 EDITED',
    'line 3',
    'line 4',
    'line 5',
    'line 6',
    'line 7',
    'line 8',
    'line 9 EDITED',
    'line 10',
  ].join('\n');

  const diff = computeDiffHunks(before, after, 1);
  assert.equal(diff.identical, false);
  assert.equal(diff.hunks.length, 2);
  assert.equal(diff.totalAdded, 2);
  assert.equal(diff.totalRemoved, 2);
});

test('rejectSingleHunk reverts only the chosen hunk and keeps other hunks', () => {
  const before = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i'].join('\n');
  const after = ['a', 'B_NEW', 'c', 'd', 'e', 'f', 'g', 'H_NEW', 'i'].join('\n');

  const diff = computeDiffHunks(before, after, 1);
  assert.equal(diff.hunks.length, 2);

  // Reject only the first hunk
  const afterRejectFirst = rejectSingleHunk(before, after, diff.hunks[0].id);
  assert.equal(
    afterRejectFirst,
    ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'H_NEW', 'i'].join('\n')
  );

  // Remaining diff should have exactly 1 hunk
  const remaining = computeDiffHunks(before, afterRejectFirst, 1);
  assert.equal(remaining.hunks.length, 1);
});

test('acceptSingleHunkIntoBaseline marks only the accepted hunk as clean', () => {
  const before = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i'].join('\n');
  const after = ['a', 'B_NEW', 'c', 'd', 'e', 'f', 'g', 'H_NEW', 'i'].join('\n');

  const diff = computeDiffHunks(before, after, 1);
  const nextBase = acceptSingleHunkIntoBaseline(before, after, diff.hunks[0].id);
  assert.equal(nextBase, ['a', 'B_NEW', 'c', 'd', 'e', 'f', 'g', 'h', 'i'].join('\n'));

  const remaining = computeDiffHunks(nextBase, after, 1);
  assert.equal(remaining.hunks.length, 1);
  assert.equal(remaining.totalAdded, 1);
});

test('createTurnCheckpoint and diffCheckpointEditedPaths detect modified, added, and removed files', () => {
  const initialFiles: WorkspaceFile[] = [
    { path: 'src/a.ts', language: 'typescript', content: 'export const a = 1;' },
    { path: 'src/b.ts', language: 'typescript', content: 'export const b = 2;' },
  ];
  const chk = createTurnCheckpoint({
    messageId: 'msg-1',
    promptText: 'Refactor module A',
    messageCountBefore: 0,
    files: initialFiles,
  });

  // Mutating original array must not mutate snapshot
  initialFiles[0].content = 'MUTATED';
  assert.equal(chk.filesSnapshot[0].content, 'export const a = 1;');

  const nextFiles: WorkspaceFile[] = [
    { path: 'src/a.ts', language: 'typescript', content: 'export const a = 42;' },
    { path: 'src/c.ts', language: 'typescript', content: 'export const c = 3;' },
  ];

  const changed = diffCheckpointEditedPaths(chk.filesSnapshot, nextFiles);
  assert.deepEqual(changed, ['src/a.ts', 'src/b.ts', 'src/c.ts']);
});
