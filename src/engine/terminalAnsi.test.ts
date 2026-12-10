import test from 'node:test';
import assert from 'node:assert/strict';
import { parseAnsiSpans, stripAnsiCodes } from './terminalAnsi';
import {
  applyCompletionToLine,
  deleteWordBackward,
  findReverseHistoryMatch,
  formatPromptCwd,
  killToLineEnd,
  killToLineStart,
  moveWordBackward,
  moveWordForward,
} from './terminalInputHelpers';

test('parseAnsiSpans parses colors, bold, reset, and strips non-SGR sequences', () => {
  const raw = '\x1b[1;32mPASS\x1b[0m \x1b[36msrc/engine\x1b[0m\x1b]0;title\x07\nplain';
  const spans = parseAnsiSpans(raw);
  assert.equal(spans.length, 4);
  assert.equal(spans[0].text, 'PASS');
  assert.equal(spans[0].bold, true);
  assert.equal(spans[0].fgClass, 'text-[#4ADE80]');
  assert.equal(spans[1].text, ' ');
  assert.equal(spans[1].bold, undefined);
  assert.equal(spans[2].text, 'src/engine');
  assert.equal(spans[2].fgClass, 'text-[#22D3EE]');
  assert.equal(spans[3].text, '\nplain');
  assert.equal(stripAnsiCodes(raw), 'PASS src/engine\nplain');
});

test('readline helpers handle Ctrl+U, Ctrl+K, Ctrl+W, word jumps, Ctrl+R, and Tab insertion', () => {
  assert.deepEqual(killToLineStart('git status --short', 10), { value: ' --short', cursor: 0 });
  assert.deepEqual(killToLineEnd('git status --short', 10), { value: 'git status', cursor: 10 });
  assert.deepEqual(deleteWordBackward('cat src/engine/hopf.ts ', 23), {
    value: 'cat ',
    cursor: 4,
  });
  assert.equal(moveWordBackward('ls -la src/engine', 17), 11);
  assert.equal(moveWordForward('ls -la src/engine', 0), 2);

  const hist = ['ls -la', 'cd src/engine', 'cat hopf.ts', 'ls -la'];
  assert.equal(findReverseHistoryMatch(hist, 'ls', 0), 'ls -la');
  assert.equal(findReverseHistoryMatch(hist, 'ls', 1), null); // deduped
  assert.equal(findReverseHistoryMatch(hist, 'src', 0), 'cd src/engine');

  assert.deepEqual(applyCompletionToLine('cat src/en', 4, 10, 'src/engine/', false), {
    value: 'cat src/engine/',
    cursor: 15,
  });
  assert.deepEqual(applyCompletionToLine('cat CHAR', 4, 8, 'CHARTER.md', true), {
    value: 'cat CHARTER.md ',
    cursor: 15,
  });
  assert.equal(formatPromptCwd('.'), '~');
  assert.equal(formatPromptCwd('src/engine'), '~/src/engine');
});
