import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildStructuredCompactSummary,
  deriveLiveFocusLabel,
  formatDurationCompact,
  normalizeAskQuestionToolArgs,
  parseFileLinkTarget,
  parseScheduleCommandArgs,
  serializeAskQuestionFence,
  summarizeToolActivityPhases,
} from './antigravityStudioUpgrades.ts';
import { extractInteractiveQuestions } from './interactiveAgentCards.ts';
import type { StudioToolCallLog } from './d11Runtime.ts';

function mockTool(name: StudioToolCallLog['name'], args: Record<string, unknown>, ok = true): StudioToolCallLog {
  return {
    name,
    args,
    output: 'ok',
    ok,
    durationMs: 12,
  };
}

test('deriveLiveFocusLabel respects update_focus and synthesizes phase labels', () => {
  const exploreCalls = [
    mockTool('workspace_read', { path: 'src/App.tsx' }),
    mockTool('workspace_grep', { query: 'Hopf' }),
    mockTool('workspace_read', { path: 'src/engine/hopf.ts' }),
  ];
  assert.equal(deriveLiveFocusLabel(null, exploreCalls), 'Exploring workspace (2 files)');
  assert.equal(
    deriveLiveFocusLabel('Auditing Hopf kernel', exploreCalls),
    'Auditing Hopf kernel'
  );

  const editCalls = [...exploreCalls, mockTool('workspace_replace', { path: 'src/App.tsx' })];
  assert.equal(deriveLiveFocusLabel(null, editCalls), 'Editing 2 files');

  const verifyCalls = [...editCalls, mockTool('linux_exec', { command: 'tsc --noEmit' })];
  assert.equal(deriveLiveFocusLabel(null, verifyCalls), 'Running verification checks');

  const phases = summarizeToolActivityPhases(verifyCalls);
  assert.deepEqual(
    phases.map((p) => `${p.label}:${p.count}`),
    ['Exploring:3', 'Editing:1', 'Verifying:1']
  );
});

test('normalizeAskQuestionToolArgs interoperates with InteractiveDecisionCard fence extractor', () => {
  const block = normalizeAskQuestionToolArgs({
    questions: [
      {
        question: 'Which quantization target should we use?',
        options: ['(Recommended) Hopf 2I (3.00 bpw)', 'E8 v10 (2.75 bpw)'],
        is_multi_select: false,
      },
      {
        question: 'Include verification gates?',
        options: ['Unit tests', 'Browser QA'],
        isMultiSelect: true,
      },
    ],
  });
  assert.ok(block);
  assert.equal(block.questions.length, 2);
  assert.equal(block.questions[1].isMultiSelect, true);

  const fenced = serializeAskQuestionFence(block);
  const reparsed = extractInteractiveQuestions(fenced);
  assert.deepEqual(reparsed?.questions, block.questions);
});

test('parseScheduleCommandArgs handles timers, intervals, list, clear, and invalid inputs', () => {
  assert.deepEqual(parseScheduleCommandArgs(''), { action: 'list' });
  assert.deepEqual(parseScheduleCommandArgs('list'), { action: 'list' });
  assert.deepEqual(parseScheduleCommandArgs('clear'), { action: 'clear' });

  const once = parseScheduleCommandArgs('in 5m Check training status');
  assert.equal(once.action, 'create');
  if (once.action === 'create') {
    assert.equal(once.kind, 'once');
    assert.equal(once.intervalMs, 300_000);
    assert.equal(once.label, 'In 5m');
    assert.equal(once.prompt, 'Check training status');
  }

  const every = parseScheduleCommandArgs('every 90s Poll build logs');
  assert.equal(every.action, 'create');
  if (every.action === 'create') {
    assert.equal(every.kind, 'interval');
    assert.equal(every.intervalMs, 90_000);
    assert.equal(formatDurationCompact(every.intervalMs), '1m 30s');
  }

  const bad = parseScheduleCommandArgs('every 1s Too fast');
  assert.equal(bad.action, 'error');
});

test('parseFileLinkTarget resolves file:// URLs and line ranges against workspace paths', () => {
  const known = ['src/App.tsx', 'src/engine/hopf.ts', 'src/components/MathMarkdown.tsx'];

  assert.deepEqual(
    parseFileLinkTarget('file:///Users/demo/R4/src/App.tsx#L10-L25', known),
    { path: 'src/App.tsx', startLine: 10, endLine: 25, displayLabel: 'App.tsx:10–25' }
  );

  assert.deepEqual(parseFileLinkTarget('src/engine/hopf.ts#L42', known), {
    path: 'src/engine/hopf.ts',
    startLine: 42,
    endLine: undefined,
    displayLabel: 'hopf.ts:42',
  });

  assert.deepEqual(parseFileLinkTarget('hopf.ts:15-20', known), {
    path: 'src/engine/hopf.ts',
    startLine: 15,
    endLine: 20,
    displayLabel: 'hopf.ts:15–20',
  });

  assert.equal(parseFileLinkTarget('https://github.com/Casey-allard/R4', known), null);
});

test('buildStructuredCompactSummary extracts goals, files, commands, and artifacts', () => {
  const summary = buildStructuredCompactSummary(
    [
      { role: 'user', content: 'Wire Stage 2B Hopf kernel and verify builds' },
      {
        role: 'assistant',
        content: 'Wired Hopf 2I STE into gate1.rs. All builds passed cleanly.',
        toolCalls: [
          mockTool('workspace_read', { path: 'src/engine/hopf.ts' }),
          mockTool('workspace_replace', { path: 'src/App.tsx' }),
          mockTool('linux_exec', { command: 'npm run lint' }, true),
          mockTool('artifact_write', { name: 'implementation_plan.md' }),
        ],
      },
    ],
    ['src/components/CursorEditor.tsx'],
    ['walkthrough.md']
  );

  assert.match(summary, /Context Summary \(2 earlier turns compacted\)/);
  assert.match(summary, /Wire Stage 2B Hopf kernel/);
  assert.match(summary, /`src\/components\/CursorEditor\.tsx`/);
  assert.match(summary, /`src\/App\.tsx`/);
  assert.match(summary, /`npm run lint`/);
  assert.match(summary, /`implementation_plan\.md`/);
});
