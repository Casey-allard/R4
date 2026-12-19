import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AGENT_TOOL_REGISTRY,
  TOOL_BY_NAME,
  applyWorkspaceReplace,
  buildConvertedAgentSystemPrompt,
  buildOpenAiToolSchemas,
  detectUnsupportedSandboxBinary,
  extractImplicitShellToolCalls,
  getDefaultEnabledTools,
  grepWorkspaceFiles,
  isWorkspaceTypecheckCommand,
  normalizeAgentToolCall,
  normalizeTaskSteps,
  parseAgentToolCalls,
  parseOpenAiToolCalls,
  shouldUseLightCasualPrompt,
} from './agentToolHarness.ts';
import { OPEN_WEIGHTS_PRESETS } from './safetensorsConverter.ts';

test('AGENT_TOOL_REGISTRY exposes all 25 non-Google Antigravity & GitHub tools', () => {
  assert.equal(AGENT_TOOL_REGISTRY.length, 25);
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
    'spawn_subagent',
    'update_focus',
    'ask_question',
    'schedule_task',
    'artifact_write',
    'web_search',
    'github_fetch',
    'github_clone',
    'github_pull',
    'github_status',
    'github_push',
    'github_create_branch',
    'github_list_prs',
    'github_create_pr',
    'github_merge_pr',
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

test('buildConvertedAgentSystemPrompt includes python_exec, github_create_pr, tsc guidance, and avoids negative npm priming', () => {
  const sys = buildConvertedAgentSystemPrompt({
    modelId: 'Qwen/Qwen2.5-1.5B-Instruct',
    backend: 'webgpu',
    mode: 'agent',
    allowOnlineTools: true,
    activeGithubRepo: 'Casey-allard/R4',
    filePaths: ['src/App.tsx'],
  });
  assert.ok(sys.includes('python_exec'));
  assert.ok(sys.includes('github_create_pr: title, head, base, body'));
  assert.ok(sys.includes('never use sudo'));
  assert.ok(sys.includes('tsc --noEmit'));
  assert.ok(!/host machine|npm install/i.test(sys));
});

test('normalizeAgentToolCall normalizes commands/aliases, reroutes misrouted Python/shell/workspace calls, and updates sampleArgs', () => {
  // workspace_replace sampleArgs points to CHARTER.md which always exists
  assert.equal(TOOL_BY_NAME.workspace_replace.sampleArgs.path, 'CHARTER.md');

  // linux_exec commands array joins with &&
  const arrCmd = normalizeAgentToolCall('linux_exec', { commands: ['uname -s', 'pwd'] });
  assert.equal(arrCmd.name, 'linux_exec');
  assert.equal(arrCmd.arguments.command, 'uname -s && pwd');

  // Python code passed to linux_exec reroutes to python_exec instead of node -e
  const pyInLinux = normalizeAgentToolCall('linux_exec', {
    code: 'import math\nprint(math.pi)',
  });
  assert.equal(pyInLinux.name, 'python_exec');
  assert.equal(pyInLinux.arguments.code, 'import math\nprint(math.pi)');

  // Bare workspace_* commands passed to linux_exec redirect to native workspace tools
  const wsListInLinux = normalizeAgentToolCall('linux_exec', { command: 'workspace_list src/' });
  assert.equal(wsListInLinux.name, 'workspace_list');
  assert.equal(wsListInLinux.arguments.prefix, 'src/');

  const wsReadFlagAndSpace = normalizeAgentToolCall('linux_exec', {
    command: 'workspace_read -p src/engine/hopf_3d_q30. ts',
  });
  assert.equal(wsReadFlagAndSpace.name, 'workspace_read');
  assert.equal(wsReadFlagAndSpace.arguments.path, 'src/engine/hopf_3d_q30.ts');

  // python_exec with `python3 -c "..."` unwraps inline code; pure shell reroutes to linux_exec
  const unwrappedPy = normalizeAgentToolCall('python_exec', { code: 'python3 -c "print(6 * 7)"' });
  assert.equal(unwrappedPy.name, 'python_exec');
  assert.equal(unwrappedPy.arguments.code, 'print(6 * 7)');

  const shellInPy = normalizeAgentToolCall('python_exec', { code: 'sudo ls -la /workspace/' });
  assert.equal(shellInPy.name, 'linux_exec');
  assert.equal(shellInPy.arguments.command, 'ls -la /workspace/');

  // Parameter aliases across workspace_list, workspace_read, workspace_grep, workspace_replace, studio_view
  const listDir = normalizeAgentToolCall('workspace_list', { directory: '/workspace/src/' });
  assert.equal(listDir.arguments.prefix, 'src/');
  const listRoot = normalizeAgentToolCall('workspace_list', { path: '/workspace/' });
  assert.equal(listRoot.arguments.prefix, undefined);

  const readLines = normalizeAgentToolCall('workspace_read', {
    file: 'CHARTER.md',
    from_line: 1,
    to_line: 5,
  });
  assert.equal(readLines.arguments.path, 'CHARTER.md');
  assert.equal(readLines.arguments.startLine, 1);
  assert.equal(readLines.arguments.endLine, 5);

  const grepAliased = normalizeAgentToolCall('workspace_grep', {
    pattern: 'Hopf',
    folder: './src/engine/',
    case_sensitive: true,
  });
  assert.equal(grepAliased.arguments.query, 'Hopf');
  assert.equal(grepAliased.arguments.pathPrefix, 'src/engine/');
  assert.equal(grepAliased.arguments.caseSensitive, true);

  const repAliased = normalizeAgentToolCall('workspace_replace', {
    file: 'CHARTER.md',
    old_text: 'foo',
    new_text: 'bar',
    replace_all: true,
  });
  assert.equal(repAliased.arguments.path, 'CHARTER.md');
  assert.equal(repAliased.arguments.target, 'foo');
  assert.equal(repAliased.arguments.replacement, 'bar');
  assert.equal(repAliased.arguments.replaceAll, true);

  const viewAliased = normalizeAgentToolCall('studio_view', { tab: 'telemetry' });
  assert.equal(viewAliased.arguments.view, 'telemetry');

  const labAliased = normalizeAgentToolCall('studio_view', { tab: 'lab' });
  assert.equal(labAliased.arguments.view, 'traces');

  // npm / cargo in fenced bash blocks are NOT auto-executed via extractImplicitShellToolCalls
  const npmFence = extractImplicitShellToolCalls(
    '```bash\nnpm test\n```',
    'Run tests in workspace',
    ['CHARTER.md']
  );
  assert.equal(npmFence.length, 0);
});

test('extractImplicitShellToolCalls and parseAgentToolCalls handle Python plotting blocks and multiline python_exec fallback', () => {
  const hopfPrompt = 'Run Python to plot a 4D Hopf fibration projection and summarize the fiber twist.';
  const pyReply =
    'Here is a 4D Hopf fibration script:\n```python\nimport matplotlib.pyplot as plt\nplt.plot([0, 1], [0, 1])\nplt.show()\n```';
  const implicitPy = extractImplicitShellToolCalls(pyReply, hopfPrompt, ['CHARTER.md']);
  assert.equal(implicitPy.length, 1);
  assert.equal(implicitPy[0].name, 'python_exec');
  assert.ok(String(implicitPy[0].arguments.code).includes('plt.show()'));

  // Tutorial and explicit non-run prompts do NOT auto-execute Python fences
  const tutorialPy = extractImplicitShellToolCalls(
    pyReply,
    'How do I plot a Hopf projection in Python?',
    ['CHARTER.md']
  );
  assert.equal(tutorialPy.length, 0);
  const noRunPy = extractImplicitShellToolCalls(
    pyReply,
    'Show example Python without running it',
    ['CHARTER.md']
  );
  assert.equal(noRunPy.length, 0);

  // Multiline python_exec JSON fallback with unescaped quote + newline
  const multilineFallback =
    '<tool_call>\n{"name": "python_exec", "arguments": {"code": "import math\nprint("pi=", round(math.pi, 4))"}}\n</tool_call>';
  const parsedFallback = parseAgentToolCalls(multilineFallback);
  assert.equal(parsedFallback.calls.length, 1);
  assert.equal(parsedFallback.calls[0].name, 'python_exec');
  assert.ok(String(parsedFallback.calls[0].arguments.code).includes('import math'));
  assert.ok(String(parsedFallback.calls[0].arguments.code).includes('print('));

  // python_exec fallback strips trailing JSON junk like `"}; "python_version": "3.12"` while keeping Python dict literals
  const junkTailFallback =
    '<tool_call>\n{"name": "python_exec", "arguments": {"code": "import matplotlib.pyplot as plt\nplt.plot([0, 1], [0, 1])\nplt.show()"}; "python_version": "3.12"}\n</tool_call>';
  const parsedJunk = parseAgentToolCalls(junkTailFallback);
  assert.equal(parsedJunk.calls.length, 1);
  assert.equal(
    parsedJunk.calls[0].arguments.code,
    'import matplotlib.pyplot as plt\nplt.plot([0, 1], [0, 1])\nplt.show()'
  );

  const dictPreservingFallback =
    '<tool_call>\n{"name": "python_exec", "arguments": {"code": "d = {"a": "b"}\nplt.plot([0, 1], [0, 1])\nplt.show()"}}\n</tool_call>';
  const parsedDict = parseAgentToolCalls(dictPreservingFallback);
  assert.equal(parsedDict.calls.length, 1);
  assert.equal(
    parsedDict.calls[0].arguments.code,
    'd = {"a": "b"}\nplt.plot([0, 1], [0, 1])\nplt.show()'
  );
});

test('shouldUseLightCasualPrompt keeps tools enabled for Python/plot/Linux prompts while staying light for casual chat', () => {
  assert.equal(
    shouldUseLightCasualPrompt({
      text: 'Run Python to plot a 4D Hopf fibration projection and summarize the fiber twist.',
      mode: 'agent',
      attachedCount: 0,
      allowOnlineTools: false,
      priorHadToolsOrAttachments: false,
    }),
    false
  );
  assert.equal(
    shouldUseLightCasualPrompt({
      text: 'Boot Alpine Linux VM, run uname -a, and inspect the workspace files.',
      mode: 'agent',
      attachedCount: 0,
      allowOnlineTools: false,
      priorHadToolsOrAttachments: false,
    }),
    false
  );
  assert.equal(
    shouldUseLightCasualPrompt({
      text: 'hey how are you doing today?',
      mode: 'agent',
      attachedCount: 0,
      allowOnlineTools: false,
      priorHadToolsOrAttachments: false,
    }),
    true
  );
});

test('studio_view preserves telemetry and scoreboard views and maps aliases cleanly', () => {
  assert.equal(normalizeAgentToolCall('studio_view', { view: 'telemetry' }).arguments.view, 'telemetry');
  assert.equal(normalizeAgentToolCall('studio_view', { view: 'scoreboard' }).arguments.view, 'scoreboard');
  assert.equal(normalizeAgentToolCall('studio_view', { tab: 'metrics' }).arguments.view, 'telemetry');
  assert.equal(normalizeAgentToolCall('studio_view', { tab: 'benchmarks' }).arguments.view, 'scoreboard');
  assert.equal(normalizeAgentToolCall('studio_view', { tab: 'settings' }).arguments.view, 'general');
  assert.equal(normalizeAgentToolCall('studio_view', { tab: 'lab' }).arguments.view, 'traces');
});

test('parseAgentToolCalls extracts nested brace objects without truncation across Gemma, DeepSeek, and fenced JSON', () => {
  const gemmaNested =
    '<|call:task_plan{steps:[{title:<|"|>Audit Hopf projection<|"|>,status:<|"|>pending<|"|>},{title:<|"|>Run verification<|"|>,status:<|"|>in_progress<|"|>}]}|>';
  const gParsed = parseAgentToolCalls(gemmaNested);
  assert.equal(gParsed.calls.length, 1);
  assert.equal(gParsed.calls[0].name, 'task_plan');
  const gSteps = gParsed.calls[0].arguments.steps as Array<{ title: string; status: string }>;
  assert.equal(gSteps.length, 2);
  assert.equal(gSteps[0].title, 'Audit Hopf projection');

  const deepseekNested =
    '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>task_plan\n```json\n{"steps":[{"title":"Inspect hopf_s3_q30","status":"done"}]}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>';
  const dsParsed = parseAgentToolCalls(deepseekNested);
  assert.equal(dsParsed.calls.length, 1);
  assert.equal(dsParsed.calls[0].name, 'task_plan');
  const dsSteps = dsParsed.calls[0].arguments.steps as Array<{ title: string; status: string }>;
  assert.equal(dsSteps[0].title, 'Inspect hopf_s3_q30');

  const fencedNested =
    '```json\n{"name":"task_plan","arguments":{"steps":[{"title":"Verify Q30 bounds","status":"pending"}]}}\n```';
  const fParsed = parseAgentToolCalls(fencedNested);
  assert.equal(fParsed.calls.length, 1);
  assert.equal(fParsed.calls[0].name, 'task_plan');
  const fSteps = fParsed.calls[0].arguments.steps as Array<{ title: string; status: string }>;
  assert.equal(fSteps[0].title, 'Verify Q30 bounds');
});

test('extractToolCallFallback recovers linux_exec with escaped quotes, workspace_replace, and spawn_subagent', () => {
  const linuxWithQuotes =
    '<tool_call>\n{"name":"linux_exec","arguments":{"command":"echo \\"hello world\\"", badTrailing: }\n</tool_call>';
  const lParsed = parseAgentToolCalls(linuxWithQuotes);
  assert.equal(lParsed.calls.length, 1);
  assert.equal(lParsed.calls[0].name, 'linux_exec');
  assert.equal(lParsed.calls[0].arguments.command, 'echo "hello world"');

  const replaceFallback =
    '<tool_call>\n{"name":"workspace_replace","arguments":{"path":"src/App.tsx","old_text":"alpha\\nline2","new_text":"beta\\nline2", bad: }\n</tool_call>';
  const rParsed = parseAgentToolCalls(replaceFallback);
  assert.equal(rParsed.calls.length, 1);
  assert.equal(rParsed.calls[0].name, 'workspace_replace');
  assert.equal(rParsed.calls[0].arguments.path, 'src/App.tsx');
  assert.equal(rParsed.calls[0].arguments.target, 'alpha\nline2');
  assert.equal(rParsed.calls[0].arguments.replacement, 'beta\nline2');

  const subFallback =
    '<tool_call>\n{"name":"spawn_subagent","arguments":{"role":"Security Auditor","task":"Check CORS headers", broken: }\n</tool_call>';
  const sParsed = parseAgentToolCalls(subFallback);
  assert.equal(sParsed.calls.length, 1);
  assert.equal(sParsed.calls[0].name, 'spawn_subagent');
  assert.equal(sParsed.calls[0].arguments.role, 'Security Auditor');
  assert.equal(sParsed.calls[0].arguments.prompt, 'Check CORS headers');
});

test('applyWorkspaceReplace handles CRLF and trailing whitespace normalization on unique matches while rejecting ambiguity', () => {
  const crlfContent = 'function alpha() {   \r\n  return 1;\r\n}\r\n';
  const lfTarget = 'function alpha() {\n  return 1;\n}';
  const res = applyWorkspaceReplace(crlfContent, lfTarget, 'function alpha() {\n  return 2;\n}');
  assert.equal(res.ok, true);
  if (res.ok) {
    assert.equal(res.replacements, 1);
    assert.equal(res.nextContent, 'function alpha() {\r\n  return 2;\r\n}\r\n');
  }

  const ambiguous = 'let x = 1;  \nlet y = 2;\n---\nlet x = 1;   \nlet y = 2;\n';
  const ambRes = applyWorkspaceReplace(ambiguous, 'let x = 1;\nlet y = 2;', 'let x = 9;\nlet y = 2;', false);
  assert.equal(ambRes.ok, false);

  const ambAll = applyWorkspaceReplace(ambiguous, 'let x = 1;\nlet y = 2;', 'let x = 9;\nlet y = 2;', true);
  assert.equal(ambAll.ok, true);
  if (ambAll.ok) {
    assert.equal(ambAll.replacements, 2);
  }
});

test('AGENT_TOOL_REGISTRY GitHub sampleArgs point to real Casey-allard/R4 repo', () => {
  for (const name of ['github_fetch', 'github_clone', 'github_pull', 'github_list_prs'] as const) {
    const repo = String(TOOL_BY_NAME[name].sampleArgs.repo ?? '');
    assert.equal(repo, 'Casey-allard/R4', `expected ${name}.sampleArgs.repo to be Casey-allard/R4`);
    assert.notEqual(repo, 'UOR-Foundation/uor-r4');
    assert.notEqual(repo, 'owner/repo');
  }
});

test('detectUnsupportedSandboxBinary catches host-only CLIs without negative priming and allows valid sandbox commands', () => {
  const npmHit = detectUnsupportedSandboxBinary('npm install -g @microsoft/azure-cli');
  assert.equal(npmHit?.binary, 'npm');
  assert.ok(npmHit?.message.includes('unavailable in this browser sandbox'));
  assert.ok(npmHit?.message.includes('tsc --noEmit'));
  assert.ok(!/host machine|host PATH|npm install/i.test(npmHit?.message ?? ''));

  const npxHit = detectUnsupportedSandboxBinary('FOO=1 npx create-app');
  assert.equal(npxHit?.binary, 'npx');

  const cargoHit = detectUnsupportedSandboxBinary('ls -la && cargo build --release');
  assert.equal(cargoHit?.binary, 'cargo');

  for (const validCmd of [
    'uname -sr',
    'python3 -V',
    'pip install sympy',
    'rg Hopf src/',
    'node -e "console.log(1+1)"',
    'python3 -c "print(\'npm install\')"',
  ]) {
    assert.equal(detectUnsupportedSandboxBinary(validCmd), null, `expected ${validCmd} to be allowed`);
  }
});

test('isWorkspaceTypecheckCommand matches tsc/lint/typecheck/typescript-install commands while rejecting unrelated npm installs', () => {
  assert.deepEqual(isWorkspaceTypecheckCommand('tsc --noEmit'), {});
  assert.deepEqual(isWorkspaceTypecheckCommand('npx tsc src/engine/hopf_s3_q30.ts'), {
    targetPath: 'src/engine/hopf_s3_q30.ts',
  });
  assert.deepEqual(isWorkspaceTypecheckCommand('npm run lint'), {});
  assert.deepEqual(isWorkspaceTypecheckCommand('eslint src/App.tsx'), {
    targetPath: 'src/App.tsx',
  });
  assert.deepEqual(isWorkspaceTypecheckCommand('npm install -g typescript'), {
    builtinInstallRedirect: true,
  });
  assert.equal(isWorkspaceTypecheckCommand('npm install -g @microsoft/azure-cli'), null);
});

test('OPEN_WEIGHTS_PRESETS highlights Qwen2.5-Coder-3B-Instruct as codingRecommended', () => {
  const coder3b = OPEN_WEIGHTS_PRESETS.find((p) => p.repoId === 'Qwen/Qwen2.5-Coder-3B-Instruct');
  assert.ok(coder3b);
  assert.equal(coder3b.codingRecommended, true);
  assert.equal(coder3b.paramsLabel, '3B Code');
});

