import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AGENT_TOOL_REGISTRY,
  applyWorkspaceReplace,
  buildOpenAiToolSchemas,
  getDefaultEnabledTools,
  grepWorkspaceFiles,
  normalizeTaskSteps,
  parseAgentToolCalls,
  parseOpenAiToolCalls,
} from './agentToolHarness.ts';

test('AGENT_TOOL_REGISTRY exposes all 13 non-Google Antigravity tools', () => {
  assert.equal(AGENT_TOOL_REGISTRY.length, 13);
  const names = new Set<string>(AGENT_TOOL_REGISTRY.map((t) => t.name));
  for (const required of [
    'workspace_list',
    'workspace_read',
    'workspace_grep',
    'workspace_write',
    'workspace_replace',
    'workspace_delete',
    'linux_exec',
    'task_plan',
    'artifact_write',
    'web_search',
    'github_fetch',
    'github_clone',
    'studio_view',
  ]) {
    assert.ok(names.has(required), `missing tool ${required}`);
  }
});

test('grepWorkspaceFiles matches text and regex with accurate 1-indexed lines', () => {
  const files = [
    { path: 'src/a.ts', content: 'const alpha = 1;\nfunction hopfStep() {}\nconst beta = 2;' },
    { path: 'docs/readme.md', content: '# Hopf Fibration\nLine two' },
  ];
  const insensitive = grepWorkspaceFiles(files, 'hopf');
  assert.equal(insensitive.length, 2);
  assert.equal(insensitive[0].path, 'src/a.ts');
  assert.equal(insensitive[0].line, 2);
  assert.equal(insensitive[1].path, 'docs/readme.md');
  assert.equal(insensitive[1].line, 1);

  const scoped = grepWorkspaceFiles(files, 'Hopf', { caseSensitive: true, pathPrefix: 'docs/' });
  assert.equal(scoped.length, 1);
  assert.equal(scoped[0].path, 'docs/readme.md');
});

test('applyWorkspaceReplace performs surgical single and replaceAll edits', () => {
  const orig = 'foo bar foo';
  const single = applyWorkspaceReplace(orig, 'foo', 'baz', false);
  assert.equal(single.ok, true);
  if (single.ok) {
    assert.equal(single.nextContent, 'baz bar foo');
    assert.equal(single.replacements, 1);
  }
  const all = applyWorkspaceReplace(orig, 'foo', 'baz', true);
  assert.equal(all.ok, true);
  if (all.ok) {
    assert.equal(all.nextContent, 'baz bar baz');
    assert.equal(all.replacements, 2);
  }
  const missing = applyWorkspaceReplace(orig, 'nope', 'x');
  assert.equal(missing.ok, false);
});

test('parseAgentToolCalls parses XML tags, repairs malformed JSON, and strips tags from cleanText', () => {
  const raw =
    'Searching now.\n<tool_call>{"name":"workspace_grep","arguments":{"query":"Hopf",}}</tool_call>\nDone.';
  const parsed = parseAgentToolCalls(raw);
  assert.equal(parsed.calls.length, 1);
  assert.equal(parsed.calls[0].name, 'workspace_grep');
  assert.equal(parsed.calls[0].arguments.query, 'Hopf');
  assert.equal(parsed.cleanText, 'Searching now.\n\nDone.');
});

test('parseOpenAiToolCalls parses native OpenAI function calls and filters unknown tools', () => {
  const calls = parseOpenAiToolCalls([
    { id: 'call_1', function: { name: 'artifact_write', arguments: '{"name":"plan.md","content":"# Plan"}' } },
    { id: 'call_2', function: { name: 'not_a_real_tool', arguments: '{}' } },
  ]);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].id, 'call_1');
  assert.equal(calls[0].name, 'artifact_write');
  assert.equal(calls[0].arguments.name, 'plan.md');
});

test('buildOpenAiToolSchemas respects online toggle and per-tool enable flags', () => {
  const enabled = getDefaultEnabledTools();
  const offlineTools = buildOpenAiToolSchemas(enabled, false);
  assert.ok(!offlineTools.some((t) => t.function.name === 'web_search'));
  assert.ok(offlineTools.some((t) => t.function.name === 'workspace_grep'));

  enabled.linux_exec = false;
  const noShell = buildOpenAiToolSchemas(enabled, true);
  assert.ok(!noShell.some((t) => t.function.name === 'linux_exec'));
  assert.ok(noShell.some((t) => t.function.name === 'web_search'));
});

test('normalizeTaskSteps sanitizes steps and status enums', () => {
  const steps = normalizeTaskSteps([
    { title: 'Inspect files', status: 'done' },
    { title: 'Run tests', status: 'weird_status' },
    { title: '   ', status: 'pending' },
  ]);
  assert.deepEqual(steps, [
    { title: 'Inspect files', status: 'done' },
    { title: 'Run tests', status: 'pending' },
  ]);
});
