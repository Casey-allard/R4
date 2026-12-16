import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AGENT_TOOL_REGISTRY,
  applyWorkspaceReplace,
  buildConvertedAgentSystemPrompt,
  buildOpenAiToolSchemas,
  extractImplicitShellToolCalls,
  getDefaultEnabledTools,
  grepWorkspaceFiles,
  normalizeTaskSteps,
  parseAgentToolCalls,
  parseOpenAiToolCalls,
} from './agentToolHarness.ts';

test('AGENT_TOOL_REGISTRY exposes all 18 non-Google Antigravity & GitHub tools', () => {
  assert.equal(AGENT_TOOL_REGISTRY.length, 18);
  const names = new Set<string>(AGENT_TOOL_REGISTRY.map((t) => t.name));
  for (const required of [
    'workspace_list',
    'workspace_read',
    'workspace_grep',
    'workspace_write',
    'workspace_replace',
    'workspace_delete',
    'linux_exec',
    'python_exec',
    'task_plan',
    'artifact_write',
    'web_search',
    'github_fetch',
    'github_clone',
    'github_pull',
    'github_status',
    'github_push',
    'github_create_pr',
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

test('parseAgentToolCalls parses DeepSeek native and Gemma-4 compact tool call formats', () => {
  const deepseekOut =
    '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>github_pull\n```json\n{"repo":"alice/demo","branch":"main"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>';
  const dsParsed = parseAgentToolCalls(deepseekOut);
  assert.equal(dsParsed.calls.length, 1);
  assert.equal(dsParsed.calls[0].name, 'github_pull');
  assert.equal(dsParsed.calls[0].arguments.repo, 'alice/demo');
  assert.equal(dsParsed.cleanText, '');

  const gemmaOut = 'Checking git status now.\n<|call:github_status{}|>';
  const gParsed = parseAgentToolCalls(gemmaOut);
  assert.equal(gParsed.calls.length, 1);
  assert.equal(gParsed.calls[0].name, 'github_status');
  assert.equal(gParsed.cleanText, 'Checking git status now.');
});

test('parseAgentToolCalls handles nested OpenAI JSON, stringified arguments, and direct function calls', () => {
  const nested = '<tool_call>{"function":{"name":"workspace_read","arguments":"{\\"path\\":\\"uploads/roadmap.md\\"}"}}</tool_call>';
  const nestedParsed = parseAgentToolCalls(nested);
  assert.equal(nestedParsed.calls.length, 1);
  assert.equal(nestedParsed.calls[0].name, 'workspace_read');
  assert.equal(nestedParsed.calls[0].arguments.path, 'uploads/roadmap.md');

  const direct = 'Let me check that file:\nworkspace_read(path="uploads/roadmap.md")';
  const directParsed = parseAgentToolCalls(direct);
  assert.equal(directParsed.calls.length, 1);
  assert.equal(directParsed.calls[0].name, 'workspace_read');
  assert.equal(directParsed.calls[0].arguments.path, 'uploads/roadmap.md');

  const positional = '```python\nlinux_exec("ls -la")\n```';
  const posParsed = parseAgentToolCalls(positional);
  assert.equal(posParsed.calls.length, 1);
  assert.equal(posParsed.calls[0].name, 'linux_exec');
  assert.equal(posParsed.calls[0].arguments.command, 'ls -la');
});

test('extractImplicitShellToolCalls turns fenced open/cat/ls blocks into live workspace_read and linux_exec calls', () => {
  const paths = ['README.md', 'uploads/roadmap.md', 'src/index.ts'];

  const openReply = 'Sure, let me open the file:\n```bash\nopen roadmap.md\n```';
  const openCalls = extractImplicitShellToolCalls(openReply, 'Please review my attached file', paths);
  assert.equal(openCalls.length, 1);
  assert.equal(openCalls[0].name, 'workspace_read');
  assert.equal(openCalls[0].arguments.path, 'uploads/roadmap.md');

  const catReply = '```sh\ncat ./uploads/roadmap.md\n```';
  const catCalls = extractImplicitShellToolCalls(catReply, 'Inspect roadmap.md', paths);
  assert.equal(catCalls.length, 1);
  assert.equal(catCalls[0].name, 'workspace_read');
  assert.equal(catCalls[0].arguments.path, 'uploads/roadmap.md');

  const lsReply = '```bash\n$ ls -la\n```';
  const lsCalls = extractImplicitShellToolCalls(lsReply, 'Check what files are in the linux workspace', paths);
  assert.equal(lsCalls.length, 1);
  assert.equal(lsCalls[0].name, 'linux_exec');
  assert.equal(lsCalls[0].arguments.command, 'ls -la');

  // Tutorial questions must NOT auto-execute
  const tutorialCalls = extractImplicitShellToolCalls(
    '```bash\ncat roadmap.md\n```',
    'How do I write a bash command to view a file?',
    paths
  );
  assert.equal(tutorialCalls.length, 0);
});

test('buildConvertedAgentSystemPrompt advertises live tool access, workspace files, and GitHub/PC folder context', () => {
  const prompt = buildConvertedAgentSystemPrompt({
    modelId: 'gemma4-e4b-uor-r4-step2000',
    backend: 'webgpu-popcnt',
    mode: 'agent',
    allowOnlineTools: false,
    filePaths: ['README.md', 'src/index.ts'],
    activeGithubRepo: 'alice/demo',
    localFolderName: 'my-local-project',
  });
  assert.ok(prompt.includes('never say you lack tools'));
  assert.ok(prompt.includes('github_pull'));
  assert.ok(prompt.includes('github_push'));
  assert.ok(prompt.includes('alice/demo'));
  assert.ok(prompt.includes('my-local-project'));
  assert.ok(prompt.includes('README.md'));
  assert.ok(prompt.includes('Never write tool names like workspace_grep inside bash blocks'));
});

test('extractImplicitShellToolCalls translates CLI-style workspace_grep, workspace_read, and workspace_list bash blocks', () => {
  const paths = ['CHARTER.md', 'src/engine/hopf_s3_q30.ts', 'src/engine/ternary_core.ts'];

  // Exact piped command from Qwen2.5-1.5B -> routes to real Linux linux_exec where .linux/bin/workspace_grep runs it
  const pipedGrep = extractImplicitShellToolCalls(
    'Here is a quick scan:\n```bash\nworkspace_grep -rl "error" src/engines/hopf | wc -l\n```',
    'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
    paths
  );
  assert.equal(pipedGrep.length, 1);
  assert.equal(pipedGrep[0].name, 'linux_exec');
  assert.equal(pipedGrep[0].arguments.command, 'workspace_grep -rl "error" src/engines/hopf | wc -l');

  // Unpiped workspace_grep -> native workspace_grep tool
  const simpleGrep = extractImplicitShellToolCalls(
    '```bash\nworkspace_grep "Hopf" src/engine\n```',
    'Search workspace for Hopf',
    paths
  );
  assert.equal(simpleGrep.length, 1);
  assert.equal(simpleGrep[0].name, 'workspace_grep');
  assert.equal(simpleGrep[0].arguments.query, 'Hopf');
  assert.equal(simpleGrep[0].arguments.pathPrefix, 'src/engine');

  // Unpiped workspace_read & workspace_list -> native workspace tools
  const wsRead = extractImplicitShellToolCalls(
    '```bash\nworkspace_read hopf_s3_q30.ts 1 40\n```',
    'Read hopf_s3_q30.ts',
    paths
  );
  assert.equal(wsRead.length, 1);
  assert.equal(wsRead[0].name, 'workspace_read');
  assert.equal(wsRead[0].arguments.path, 'src/engine/hopf_s3_q30.ts');
  assert.equal(wsRead[0].arguments.startLine, 1);
  assert.equal(wsRead[0].arguments.endLine, 40);

  const wsList = extractImplicitShellToolCalls(
    '```bash\nworkspace_list src/\n```',
    'List workspace files',
    paths
  );
  assert.equal(wsList.length, 1);
  assert.equal(wsList[0].name, 'workspace_list');
  assert.equal(wsList[0].arguments.prefix, 'src/');
});

test('linux_exec strips sudo and python_exec / github_create_pr aliases normalize cleanly', () => {
  const sudoCall = parseAgentToolCalls(
    `<tool_call>{"name":"linux_exec","arguments":{"command":"sudo -E apt-get update && sudo python3 -V"}}</tool_call>`
  );
  assert.equal(sudoCall.calls.length, 1);
  assert.equal(sudoCall.calls[0].name, 'linux_exec');
  assert.equal(sudoCall.calls[0].arguments.command, 'apt-get update && python3 -V');

  const pyAlias = parseAgentToolCalls(
    `<tool_call>{"name":"run_python","arguments":{"script":"\`\`\`python\\nprint(2 + 2)\\n\`\`\`"}}</tool_call>`
  );
  assert.equal(pyAlias.calls.length, 1);
  assert.equal(pyAlias.calls[0].name, 'python_exec');
  assert.equal(pyAlias.calls[0].arguments.code, 'print(2 + 2)');

  const prAlias = parseAgentToolCalls(
    `<tool_call>{"name":"create_pr","arguments":{"title":"Fix bug","branch":"feat/fix","base_branch":"main","description":"Done"}}</tool_call>`
  );
  assert.equal(prAlias.calls.length, 1);
  assert.equal(prAlias.calls[0].name, 'github_create_pr');
  assert.equal(prAlias.calls[0].arguments.head, 'feat/fix');
  assert.equal(prAlias.calls[0].arguments.base, 'main');
  assert.equal(prAlias.calls[0].arguments.body, 'Done');
});

test('buildConvertedAgentSystemPrompt includes python_exec, github_create_pr, and root no-sudo guidance', () => {
  const sys = buildConvertedAgentSystemPrompt({
    modelId: 'Qwen/Qwen2.5-1.5B-Instruct',
    backend: 'webgpu',
    mode: 'agent',
    allowOnlineTools: true,
    activeGithubRepo: 'Casey-allard/R4',
    filePaths: ['src/App.tsx'],
  });
  assert.ok(sys.includes('python_exec: code'));
  assert.ok(sys.includes('github_create_pr: title, head, base, body'));
  assert.ok(sys.includes('never use sudo'));
});

