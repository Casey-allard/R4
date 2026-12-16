import assert from 'node:assert/strict';
import test from 'node:test';
import {
  analyzeCodeDiagnostics,
  applyAutoClosePair,
  applyEnterAutoIndent,
  applyPairBackspace,
  buildFileTree,
  computeWorkspaceReplacements,
  detectTerminalErrorBlock,
  duplicateSelectedLines,
  extractFileSymbols,
  extractTerminalFileLinks,
  findAndReplaceInText,
  moveSelectedLines,
  parseInlineFileCitation,
  formatReviewCommentsPrompt,
  toggleLineComment,
} from './editorIdeHelpers.ts';

test('toggleLineComment toggles TS single/multi-line comments and Python # comments cleanly', () => {
  const ts = 'const x = 1;\nconst y = 2;';
  const commented = toggleLineComment(ts, 0, ts.length, 'src/engine/test.ts');
  assert.equal(commented.value, '// const x = 1;\n// const y = 2;');

  const uncommented = toggleLineComment(
    commented.value,
    commented.selectionStart,
    commented.selectionEnd,
    'src/engine/test.ts'
  );
  assert.equal(uncommented.value, ts);

  const py = 'def hopf(x):\n  return x + 1';
  const pyCommented = toggleLineComment(py, 0, 3, 'scripts/hopf.py');
  assert.equal(pyCommented.value, '# def hopf(x):\n  return x + 1');

  const html = '<div>hi</div>';
  const htmlCommented = toggleLineComment(html, 0, 5, 'index.html');
  assert.equal(htmlCommented.value, '<!-- <div>hi</div> -->');
  const htmlUncommented = toggleLineComment(htmlCommented.value, 0, 5, 'index.html');
  assert.equal(htmlUncommented.value, html);
});

test('applyEnterAutoIndent handles brace expansion and Python colon indent', () => {
  const braced = 'function f() {}';
  const caretPos = braced.indexOf('{}') + 1;
  const expanded = applyEnterAutoIndent(braced, caretPos, caretPos, 'src/a.ts');
  assert.equal(expanded.value, 'function f() {\n  \n}');
  assert.equal(expanded.selectionStart, 'function f() {\n  '.length);

  const py = 'def hopf():';
  const pyIndented = applyEnterAutoIndent(py, py.length, py.length, 'hopf.py');
  assert.equal(pyIndented.value, 'def hopf():\n  ');
});

test('applyAutoClosePair and applyPairBackspace pair, wrap, skip-over, and delete cleanly', () => {
  const opened = applyAutoClosePair('foo', 3, 3, '(');
  assert.ok(opened);
  assert.equal(opened.value, 'foo()');
  assert.equal(opened.selectionStart, 4);

  const wrapped = applyAutoClosePair('alpha beta', 6, 10, '"');
  assert.ok(wrapped);
  assert.equal(wrapped.value, 'alpha "beta"');
  assert.equal(wrapped.selectionStart, 7);
  assert.equal(wrapped.selectionEnd, 11);

  const skipped = applyAutoClosePair('foo()', 4, 4, ')');
  assert.ok(skipped);
  assert.equal(skipped.value, 'foo()');
  assert.equal(skipped.selectionStart, 5);

  const deleted = applyPairBackspace('foo()', 4, 4);
  assert.ok(deleted);
  assert.equal(deleted.value, 'foo');
  assert.equal(deleted.selectionStart, 3);
});

test('moveSelectedLines and duplicateSelectedLines reorder and duplicate lines cleanly', () => {
  const src = 'alpha\nbeta\ngamma';
  const movedUp = moveSelectedLines(src, 7, 7, 'up');
  assert.ok(movedUp);
  assert.equal(movedUp.value, 'beta\nalpha\ngamma');

  const movedDown = moveSelectedLines(src, 0, 2, 'down');
  assert.ok(movedDown);
  assert.equal(movedDown.value, 'beta\nalpha\ngamma');

  const dup = duplicateSelectedLines(src, 7, 7);
  assert.equal(dup.value, 'alpha\nbeta\nbeta\ngamma');
});

test('findAndReplaceInText handles case, regex, replace-single, replace-all, and invalid regex safely', () => {
  const src = 'let q = q0 + Q;\nconst q2 = q;';
  const ci = findAndReplaceInText(src, 'q', 'k', { matchCase: false, replaceAll: false });
  assert.equal(ci.matches.length, 5);

  const cs = findAndReplaceInText(src, 'Q', 'K', { matchCase: true, replaceAll: true });
  assert.equal(cs.replacedCount, 1);
  assert.equal(cs.nextContent, 'let q = q0 + K;\nconst q2 = q;');

  const single = findAndReplaceInText('a b a', 'a', 'X', { matchIndex: 1 });
  assert.equal(single.nextContent, 'a b X');
  assert.deepEqual(single.nextSelection, { start: 4, end: 5 });

  const badRegex = findAndReplaceInText('abc', '[unclosed', 'x', { useRegex: true });
  assert.ok(badRegex.error);
  assert.equal(badRegex.nextContent, 'abc');
});

test('extractFileSymbols finds TS, Python, Rust, and Markdown symbols with line numbers', () => {
  const tsCode = [
    'export interface Config {',
    '  steps: number;',
    '}',
    'export function runHopf(n: number) {',
    '  return n;',
    '}',
    'export const stepFast = (x: number) => x;',
  ].join('\n');
  const tsSyms = extractFileSymbols(tsCode, 'src/hopf.ts');
  assert.deepEqual(
    tsSyms.map((s) => `${s.kind}:${s.name}:${s.line}`),
    ['interface:Config:1', 'function:runHopf:4', 'const:stepFast:7']
  );

  const pyCode = 'class Fiber:\n  def step(self):\n    pass\ndef helper():\n  return 1\n';
  const pySyms = extractFileSymbols(pyCode, 'hopf.py');
  assert.deepEqual(
    pySyms.map((s) => `${s.kind}:${s.name}:${s.line}`),
    ['class:Fiber:1', 'method:step:2', 'function:helper:4']
  );

  const rsCode = 'pub struct State {}\npub fn forward(x: i32) -> i32 { x }\n';
  const rsSyms = extractFileSymbols(rsCode, 'src/lib.rs', 'rust');
  assert.deepEqual(
    rsSyms.map((s) => `${s.kind}:${s.name}:${s.line}`),
    ['struct:State:1', 'function:forward:2']
  );

  const mdCode = '# Title\n## Section\n### Detail';
  const mdSyms = extractFileSymbols(mdCode, 'README.md', 'markdown');
  assert.equal(mdSyms.length, 3);
  assert.equal(mdSyms[1].name, 'Section');
});

test('analyzeCodeDiagnostics reports JSON parse errors and ignores brackets inside comments/strings', () => {
  const badJson = '{\n  "ok": true,\n  "bad": \n}';
  const jsonDiags = analyzeCodeDiagnostics(badJson, 'config.json', 'json');
  assert.equal(jsonDiags.length, 1);
  assert.equal(jsonDiags[0].severity, 'error');

  const cleanTs = [
    '// unmatched ( in comment should be ignored {',
    '/* also [ in block comment */',
    'const msg = "unmatched { inside string";',
    'export function ok(a: number[]) {',
    '  return a.map((x) => ({ x }));',
    '}',
  ].join('\n');
  assert.deepEqual(analyzeCodeDiagnostics(cleanTs, 'src/ok.ts'), []);

  const brokenTs = 'export function broken() {\n  const x = [1, 2;\n}';
  const diags = analyzeCodeDiagnostics(brokenTs, 'src/broken.ts');
  assert.ok(diags.length >= 1);
  assert.equal(diags[0].line, 3);
});

test('buildFileTree creates recursive sorted folders with modified flags, and computeWorkspaceReplacements spans files', () => {
  const files = [
    { path: 'README.md', language: 'markdown', content: 'hello hopf', modified: false },
    { path: 'src/engine/hopf.ts', language: 'typescript', content: 'const hopf = 1;', modified: true },
    { path: 'src/App.tsx', language: 'typescript', content: 'export const app = "hopf";', modified: false },
  ];
  const tree = buildFileTree(files);
  assert.equal(tree[0].kind, 'folder');
  assert.equal(tree[0].name, 'src');
  assert.equal(tree[0].hasModifiedDescendant, true);
  assert.equal(tree[0].fileCount, 2);
  assert.equal(tree[0].children[0].kind, 'folder');
  assert.equal(tree[0].children[0].name, 'engine');
  assert.equal(tree[1].kind, 'file');
  assert.equal(tree[1].name, 'README.md');

  const rep = computeWorkspaceReplacements(files, 'hopf', 'sphere', { matchCase: true });
  assert.equal(rep.totalMatches, 3);
  assert.equal(rep.affectedFiles.length, 3);
  assert.equal(rep.affectedFiles[1].nextContent, 'const sphere = 1;');
});

test('extractTerminalFileLinks & detectTerminalErrorBlock resolve stack-trace files cleanly', () => {
  const known = ['src/engine/hopf.ts', 'scripts/plot_hopf.py', 'crates/uor-r4-core/src/lib.rs'];

  const pyLinks = extractTerminalFileLinks('  File "/workspace/scripts/plot_hopf.py", line 14, in <module>', known);
  assert.equal(pyLinks.length, 1);
  assert.equal(pyLinks[0].resolvedPath, 'scripts/plot_hopf.py');
  assert.equal(pyLinks[0].line, 14);

  const rsLinks = extractTerminalFileLinks('  --> crates/uor-r4-core/src/lib.rs:55:9', known);
  assert.equal(rsLinks.length, 1);
  assert.equal(rsLinks[0].resolvedPath, 'crates/uor-r4-core/src/lib.rs');
  assert.equal(rsLinks[0].line, 55);
  assert.equal(rsLinks[0].col, 9);

  const err = detectTerminalErrorBlock(
    [
      '\x1b[31mTraceback (most recent call last):\x1b[0m',
      '  File "/workspace/scripts/plot_hopf.py", line 14, in <module>',
      'ValueError: zero-size array',
    ],
    known
  );
  assert.ok(err);
  assert.equal(err.filePath, 'scripts/plot_hopf.py');
  assert.equal(err.line, 14);
  assert.match(err.summary, /ValueError/);
});

test('parseInlineFileCitation resolves known workspace paths and line citations safely', () => {
  const known = ['CHARTER.md', 'src/engine/d11_integer_serve.ts', 'src/App.tsx'];
  assert.deepEqual(parseInlineFileCitation('src/engine/d11_integer_serve.ts:28', known), {
    path: 'src/engine/d11_integer_serve.ts',
    line: 28,
    label: 'd11_integer_serve.ts:28',
  });
  assert.deepEqual(parseInlineFileCitation('d11_integer_serve.ts:L15', known), {
    path: 'src/engine/d11_integer_serve.ts',
    line: 15,
    label: 'd11_integer_serve.ts:15',
  });
  assert.deepEqual(parseInlineFileCitation('./CHARTER.md', known), {
    path: 'CHARTER.md',
    line: undefined,
    label: 'CHARTER.md',
  });
  assert.equal(parseInlineFileCitation('https://example.com/a.ts', known), null);
  assert.equal(parseInlineFileCitation('unknown.ts:10', known), null);
  assert.equal(parseInlineFileCitation('foo(bar)', known), null);
});

test('formatReviewCommentsPrompt groups multi-line inline review comments cleanly', () => {
  const prompt = formatReviewCommentsPrompt([
    {
      id: 'c1',
      path: 'src/engine/hopf.ts',
      line: 42,
      excerpt: 'const theta = atan2(y, x);',
      text: 'Replace float atan2 with LUT projection',
      createdAt: '14:00',
    },
    {
      id: 'c2',
      path: 'src/engine/hopf.ts',
      line: 12,
      endLine: 15,
      text: 'Add docstring for Q8 scaling',
      createdAt: '14:01',
    },
  ]);
  assert.match(prompt, /2 inline code review comments/);
  assert.match(prompt, /### `src\/engine\/hopf\.ts`/);
  assert.match(prompt, /\*\*L12-L15\*\*: Add docstring for Q8 scaling/);
  assert.match(prompt, /\*\*L42\*\* \(`const theta = atan2\(y, x\);`\): Replace float atan2/);
});
