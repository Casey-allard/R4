import test from 'node:test';
import assert from 'node:assert/strict';
import { ByteLevelBpeTokenizer, ChatTurnMessage, HfTokenizerJson } from './bpeTokenizer';
import {
  applyWindowedLogitPenalties,
  fitMessagesToCacheBudget,
} from './convertedUorR4Model';
import {
  applyMentionSelection,
  applyOpenAiSseLine,
  buildAvailableChatModels,
  buildPostToolFollowupPrompt,
  computeSideBySideDiff,
  createEndpointProfile,
  createOpenAiSseAccumulator,
  DEFAULT_GENERATION_SETTINGS,
  detectUnfinishedMultiStepReply,
  extractMentionQuery,
  formatConversationAsMarkdown,
  getAccumulatedOpenAiToolCalls,
  isPrematureAckOnly,
  isTruncatedLoopFragment,
  parseSlashCommand,
  resolveEndpointMaxTokens,
  resolveLocalMaxNewTokens,
  resolveRoundAllowedToolNames,
  resolveWorkspaceFilePath,
  resolveWorkspaceReadRedirect,
  sanitizeGenerationSettings,
  sanitizeMaxOutputTokens,
  splitModelThinkingOutput,
} from './chatRuntimeLogic';

test('ByteLevelBpeTokenizer does NOT treat Qwen2.5 token 0 ("!") as a stop token', () => {
  const qwenLike: HfTokenizerJson = {
    added_tokens: [
      { id: 151643, content: '<|endoftext|>', special: true },
      { id: 151644, content: '<|im_start|>', special: true },
      { id: 151645, content: '<|im_end|>', special: true },
    ],
    model: {
      vocab: {
        '!': 0,
        '"': 1,
        '#': 2,
        '.': 13,
        '?': 30,
        OK: 100,
      },
      merges: [],
    },
  };

  const tok = new ByteLevelBpeTokenizer(qwenLike);
  assert.equal(tok.stopTokenIds.has(0), false, 'Token 0 ("!") must NOT trigger EOS');
  assert.equal(tok.stopTokenIds.has(151645), true, '<|im_end|> must trigger EOS');
  assert.equal(tok.stopTokenIds.has(151643), true, '<|endoftext|> must trigger EOS');
  assert.equal(tok.punctuationTokenIds.has(0), true, '"!" should be exempt from harsh repetition penalties');
  assert.equal(tok.punctuationTokenIds.has(13), true, '"." should be exempt from harsh repetition penalties');
  assert.equal(tok.punctuationTokenIds.has(30), true, '"?" should be exempt from harsh repetition penalties');

  // Verify formatSystemPrefix produces the exact leading prefix of formatChatPrompt
  const prefix = tok.formatSystemPrefix('You are helpful.');
  const full = tok.formatChatPrompt([
    { role: 'system', content: 'You are helpful.' },
    { role: 'user', content: 'Hello' },
  ]);
  assert.equal(full.startsWith(prefix), true);
});

test('ByteLevelBpeTokenizer handles Gemma-4 special stop tokens cleanly', () => {
  const gemmaLike: HfTokenizerJson = {
    added_tokens: [
      { id: 0, content: '<pad>', special: true },
      { id: 1, content: '<eos>', special: true },
      { id: 2, content: '<bos>', special: true },
      { id: 105, content: '<|turn>', special: true },
      { id: 106, content: '<turn|>', special: true },
    ],
    model: {
      vocab: {
        '\u2581': 10,
        '.': 20,
        '!': 21,
      },
      merges: [],
    },
  };

  const tok = new ByteLevelBpeTokenizer(gemmaLike);
  assert.equal(tok.stopTokenIds.has(1), true);
  assert.equal(tok.stopTokenIds.has(106), true);
  assert.equal(tok.stopTokenIds.has(21), false, '"!" must not be a stop token');
  assert.equal(tok.punctuationTokenIds.has(20), true);

  const prefix = tok.formatSystemPrefix('Be concise.');
  const full = tok.formatChatPrompt([
    { role: 'system', content: 'Be concise.' },
    { role: 'user', content: 'Hi' },
  ]);
  assert.equal(full.startsWith(prefix), true);
});

test('Max output token sanitization and resolution adapt cleanly to local & endpoint targets', () => {
  assert.equal(sanitizeMaxOutputTokens('auto'), 'auto');
  assert.equal(sanitizeMaxOutputTokens(''), 'auto');
  assert.equal(sanitizeMaxOutputTokens('abc'), 'auto');
  assert.equal(sanitizeMaxOutputTokens(50), 128);
  assert.equal(sanitizeMaxOutputTokens(4096), 4096);
  assert.equal(sanitizeMaxOutputTokens(999999), 32768);

  assert.equal(resolveEndpointMaxTokens('auto'), 4096);
  assert.equal(resolveEndpointMaxTokens(8192), 8192);
  assert.equal(resolveLocalMaxNewTokens('auto', 2048), 1792);
  assert.equal(resolveLocalMaxNewTokens('auto', 3072), 2048);
  assert.equal(resolveLocalMaxNewTokens(512, 2048), 512);
  assert.equal(resolveLocalMaxNewTokens(4096, 2048), 1792);
});

test('sanitizeGenerationSettings clamps temperature, topP, and customInstructions safely', () => {
  assert.deepEqual(sanitizeGenerationSettings(null), DEFAULT_GENERATION_SETTINGS);
  assert.deepEqual(
    sanitizeGenerationSettings({ temperature: -2, topP: 5, customInstructions: 'Be terse.' }),
    { temperature: 0, topP: 1, customInstructions: 'Be terse.' }
  );
  assert.deepEqual(
    sanitizeGenerationSettings({ temperature: 0.72, topP: 0.85, customInstructions: 'Plan first.' }),
    { temperature: 0.72, topP: 0.85, customInstructions: 'Plan first.' }
  );
});

test('isPrematureAckOnly catches non-actionable "ok"/"sure" stops without flagging real replies', () => {
  assert.equal(isPrematureAckOnly('ok', 'Please list all workspace files and inspect hopf.ts', 0), true);
  assert.equal(isPrematureAckOnly('OK!', 'Write a walkthrough artifact for the Hopf fibration', 0), true);
  assert.equal(isPrematureAckOnly('Sure thing.', 'Refactor the workspace file and run tests', 0), true);
  assert.equal(isPrematureAckOnly('ok', 'hi', 0), false);
  assert.equal(isPrematureAckOnly('ok', 'List workspace files please', 1), false);
  assert.equal(
    isPrematureAckOnly(
      'Here are the seven workspace files found in your project directory.',
      'Please list all workspace files',
      0
    ),
    false
  );
});

test('buildPostToolFollowupPrompt and detectUnfinishedMultiStepReply drive artifact_write after workspace search', () => {
  const prompt = buildPostToolFollowupPrompt({
    userPrompt: 'Search workspace for Hopf and write a walkthrough artifact.',
    toolResponsesText: '<tool_response name="workspace_grep" ok="true">CHARTER.md:1: Hopf</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
  });
  assert.ok(prompt.includes('artifact_write'), 'should instruct model to invoke artifact_write');
  assert.ok(prompt.includes('<tool_call>'));

  // Once the artifact is published, switch to concise final answer prompt
  const donePrompt = buildPostToolFollowupPrompt({
    userPrompt: 'Search workspace for Hopf and write a walkthrough artifact.',
    toolResponsesText: '<tool_response name="artifact_write" ok="true">Published</tool_response>',
    publishedArtifactCount: 1,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
  });
  assert.equal(donePrompt.includes('Next, create the requested artifact'), false);

  // Catch exact narration stop observed on Qwen2.5-1.5B
  const nudge = detectUnfinishedMultiStepReply({
    replyText: 'Search results for "Hopf":\n- CHARTER.md\nThe user wants a walkthrough artifact for "Hopf".',
    userPrompt: 'Search workspace for Hopf and write a walkthrough artifact.',
    toolCallCount: 1,
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
  });
  assert.ok(nudge && nudge.includes('artifact_write'));

  // No nudge once artifact is already published
  assert.equal(
    detectUnfinishedMultiStepReply({
      replyText: 'Published walkthrough.md covering all Hopf modules.',
      userPrompt: 'Search workspace for Hopf and write a walkthrough artifact.',
      toolCallCount: 2,
      publishedArtifactCount: 1,
      enabledArtifactWrite: true,
    }),
    null
  );

  // Phase-aware tool narrowing prevents workspace_read retry loops once search context is gathered
  const allTools = ['workspace_list', 'workspace_read', 'workspace_grep', 'artifact_write'];
  assert.deepEqual(
    resolveRoundAllowedToolNames({
      allAllowedToolNames: allTools,
      userPrompt: 'Search workspace for Hopf and write a walkthrough artifact.',
      executedLogs: [],
      publishedArtifactCount: 0,
    }),
    allTools
  );
  assert.deepEqual(
    resolveRoundAllowedToolNames({
      allAllowedToolNames: allTools,
      userPrompt: 'Search workspace for Hopf and write a walkthrough artifact.',
      executedLogs: [{ name: 'workspace_grep', ok: true }],
      publishedArtifactCount: 0,
    }),
    ['artifact_write']
  );
  assert.deepEqual(
    resolveRoundAllowedToolNames({
      allAllowedToolNames: allTools,
      userPrompt: 'Search workspace for Hopf and write a walkthrough artifact.',
      executedLogs: [
        { name: 'workspace_grep', ok: true },
        { name: 'artifact_write', ok: true },
      ],
      publishedArtifactCount: 1,
    }),
    []
  );
  // Repeatedly failing tool is pruned even on non-artifact prompts
  assert.deepEqual(
    resolveRoundAllowedToolNames({
      allAllowedToolNames: allTools,
      userPrompt: 'Inspect missing file and summarize',
      executedLogs: [
        { name: 'workspace_read', ok: false },
        { name: 'workspace_read', ok: false },
      ],
      publishedArtifactCount: 0,
    }),
    ['workspace_list', 'workspace_grep', 'artifact_write']
  );
});

test('resolveWorkspaceReadRedirect and checklist phase-gating fix multi-step Read + Plan flows', () => {
  const files = ['CHARTER.md', 'src/engine/hopf_s3_q30.ts', '.agent/rules/uor-r4.md'];

  // Redirects regex/path-like workspace_grep queries directly to workspace_read
  assert.deepEqual(
    resolveWorkspaceReadRedirect({
      callName: 'workspace_grep',
      callArgs: { query: 'src/engine/hopf_.*.ts' },
      userPrompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
      filePaths: files,
      enabledWorkspaceRead: true,
    }),
    { path: 'src/engine/hopf_s3_q30.ts' }
  );

  // Does NOT redirect plain keyword searches like "Hopf"
  assert.equal(
    resolveWorkspaceReadRedirect({
      callName: 'workspace_grep',
      callArgs: { query: 'Hopf' },
      userPrompt: 'Search workspace for Hopf and write a walkthrough artifact.',
      filePaths: files,
      enabledWorkspaceRead: true,
    }),
    null
  );

  // Fixes quantized-model path mutations on workspace_read (e.g. hopf_30.12.2.ts -> hopf_s3_q30.ts)
  const fullFiles = [
    '.agent/rules/uor-r4.md',
    'CHARTER.md',
    'crates/uor-r4-core/src/cl06_fano.rs',
    'src/engine/d11_integer_serve.ts',
    'src/engine/hopf_s3_q30.ts',
    'src/engine/softmax_free_reads.ts',
    'src/engine/ternary_core.ts',
  ];
  assert.equal(
    resolveWorkspaceFilePath('src/engine/hopf_30.12.2.ts', fullFiles),
    'src/engine/hopf_s3_q30.ts'
  );
  assert.equal(
    resolveWorkspaceFilePath(
      'src/engine/hopf_30.12.2.ts',
      fullFiles,
      'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.'
    ),
    'src/engine/hopf_s3_q30.ts'
  );
  assert.equal(resolveWorkspaceFilePath('.agent/README.md', fullFiles), null);
  assert.equal(resolveWorkspaceFilePath('src/foo/bar.ts', fullFiles), null);

  assert.deepEqual(
    resolveWorkspaceReadRedirect({
      callName: 'workspace_read',
      callArgs: { path: 'src/engine/hopf_30.12.2.ts' },
      userPrompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
      filePaths: fullFiles,
      enabledWorkspaceRead: true,
    }),
    { path: 'src/engine/hopf_s3_q30.ts' }
  );
  assert.equal(
    resolveWorkspaceReadRedirect({
      callName: 'workspace_read',
      callArgs: { path: 'src/engine/hopf_s3_q30.ts' },
      userPrompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
      filePaths: fullFiles,
      enabledWorkspaceRead: true,
    }),
    null
  );

  // Loop-truncation fragment detector catches cut-off stubs like `The file \`src/engine/30`
  assert.equal(isTruncatedLoopFragment('The file `src/engine/30'), true);
  assert.equal(isTruncatedLoopFragment(''), true);
  assert.equal(isTruncatedLoopFragment('Here is the checklist'), true);
  assert.equal(
    isTruncatedLoopFragment(
      'The file `src/engine/hopf_s3_q30.ts` implements Q1.30 integer Hopf projection with zero floats.'
    ),
    false
  );

  // "No matches" does NOT falsely advance buildPostToolFollowupPrompt into task_plan/artifact_write
  const noMatchPrompt = buildPostToolFollowupPrompt({
    userPrompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
    toolResponsesText: '<tool_response name="workspace_grep" ok="true">No matches for "src/engine/hopf_.*.ts".</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
  });
  assert.equal(noMatchPrompt.includes('Publish the optimization checklist'), false);

  // Once workspace_read returns real file contents, prompt explicitly drives task_plan
  const afterReadPrompt = buildPostToolFollowupPrompt({
    userPrompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
    toolResponsesText: '<tool_response name="workspace_read" ok="true">export function hopfProjectBaseQ30() {}</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
  });
  assert.ok(afterReadPrompt.includes('task_plan'));
  assert.ok(afterReadPrompt.includes('<tool_call>'));

  // Once task_plan is published, switch to concise summary with no more tool calls
  const afterPlanPrompt = buildPostToolFollowupPrompt({
    userPrompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
    toolResponsesText: '<tool_response name="task_plan" ok="true">Updated 3 steps</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 3,
    enabledTaskPlan: true,
  });
  assert.ok(afterPlanPrompt.includes('without calling any more tools'));

  // Phase-aware tool narrowing for checklist prompts
  const allTools = ['workspace_list', 'workspace_read', 'workspace_grep', 'task_plan', 'artifact_write'];
  assert.deepEqual(
    resolveRoundAllowedToolNames({
      allAllowedToolNames: allTools,
      userPrompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
      executedLogs: [{ name: 'workspace_grep', ok: true, output: 'No matches for "src/engine/hopf_.*.ts".' }],
      publishedArtifactCount: 0,
      taskStepCount: 0,
    }),
    allTools
  );
  assert.deepEqual(
    resolveRoundAllowedToolNames({
      allAllowedToolNames: allTools,
      userPrompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
      executedLogs: [{ name: 'workspace_read', ok: true, output: 'export function hopfProjectBaseQ30() {}' }],
      publishedArtifactCount: 0,
      taskStepCount: 0,
    }),
    ['task_plan']
  );
  assert.deepEqual(
    resolveRoundAllowedToolNames({
      allAllowedToolNames: allTools,
      userPrompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
      executedLogs: [
        { name: 'workspace_read', ok: true, output: 'export function hopfProjectBaseQ30() {}' },
        { name: 'task_plan', ok: true, output: 'Updated 3 steps' },
      ],
      publishedArtifactCount: 0,
      taskStepCount: 3,
    }),
    []
  );
});

test('buildAvailableChatModels aggregates local models and multiple saved endpoint profiles', () => {
  const ollama = {
    ...createEndpointProfile('Local Ollama', 'http://localhost:11434/v1'),
    models: ['qwen2.5:7b', 'gemma4:e4b'],
    discovered: true,
  };
  const vllm = {
    ...createEndpointProfile('RTX 4090 vLLM', 'http://192.168.1.50:8000/v1'),
    models: ['gemma-4-e4b-uor'],
    discovered: true,
  };
  const emptyProfile = createEndpointProfile('Offline Node', 'http://localhost:9999/v1');

  const full = buildAvailableChatModels({
    convertedLoaded: true,
    convertedModelId: 'Qwen/Qwen2.5-0.5B-Instruct',
    convertedBackend: 'webgpu-popcnt',
    endpointProfiles: [ollama, vllm, emptyProfile],
  });

  assert.equal(full.length, 5);
  assert.equal(full[0].label, 'Qwen2.5-0.5B-Instruct');
  assert.equal(full[1].label, '4D Hopf Local');
  assert.equal(full[2].label, 'qwen2.5:7b');
  assert.equal(full[2].subtitle, 'Local Ollama · localhost:11434');
  assert.equal(full[4].label, 'gemma-4-e4b-uor');
  assert.equal(full[4].subtitle, 'RTX 4090 vLLM · 192.168.1.50:8000');
});

test('Slash commands, @file mention autocomplete, and Markdown export work accurately', () => {
  assert.deepEqual(parseSlashCommand('/plan optimize hopf cache'), {
    name: 'plan',
    args: 'optimize hopf cache',
  });
  assert.deepEqual(parseSlashCommand('/clear'), { name: 'clear', args: '' });
  assert.equal(parseSlashCommand('/unknown foo'), null);
  assert.equal(parseSlashCommand('hello /plan'), null);

  const m = extractMentionQuery('Please inspect @hopf', 20);
  assert.deepEqual(m, { startIndex: 15, endIndex: 20, query: 'hopf' });
  const applied = applyMentionSelection('Please inspect @hopf', m!, 'src/engine/hopf_s3_q30.ts');
  assert.equal(applied.nextText, 'Please inspect @hopf_s3_q30.ts ');
  assert.equal(applied.nextCursor, applied.nextText.length);

  const md = formatConversationAsMarkdown('Hopf Review', [
    { role: 'user', content: 'Explain S3 -> S2 x S1.', timestamp: '5:00 PM' },
    { role: 'assistant', content: 'It preserves radial phase.', engineLabel: '4D Hopf Local' },
  ]);
  assert.ok(md.includes('# Hopf Review'));
  assert.ok(md.includes('## User (5:00 PM)'));
  assert.ok(md.includes('## Assistant · 4D Hopf Local'));
});

test('computeSideBySideDiff computes exact modified, added, and removed line counts', () => {
  const before = ['const a = 1;', 'const b = 2;', 'const c = 3;'].join('\n');
  const after = ['const a = 1;', 'const b = 20;', 'const c = 3;', 'const d = 4;'].join('\n');
  const diff = computeSideBySideDiff(before, after);
  assert.equal(diff.removedCount, 1);
  assert.equal(diff.addedCount, 2);
  assert.equal(diff.rows[0].type, 'context');
  assert.equal(diff.rows[1].type, 'modified');
  assert.equal(diff.rows[1].oldText, 'const b = 2;');
  assert.equal(diff.rows[1].newText, 'const b = 20;');
  assert.equal(diff.rows[2].type, 'context');
  assert.equal(diff.rows[3].type, 'added');
  assert.equal(diff.rows[3].newText, 'const d = 4;');
});

test('splitModelThinkingOutput separates Gemma-4 channel/thought and <think> blocks including streaming mid-tags', () => {
  // Gemma-4 <|channel>thought ... <channel|>
  const gemmaChannel = splitModelThinkingOutput(
    '<|channel>thought\nAnswer: Paris. Final.<channel|>\nThe capital of France is **Paris**.'
  );
  assert.equal(gemmaChannel.hasThoughtBlock, true);
  assert.equal(gemmaChannel.isThinking, false);
  assert.equal(gemmaChannel.thoughtText, 'Answer: Paris. Final.');
  assert.equal(gemmaChannel.answerText, 'The capital of France is **Paris**.');

  // Gemma-4 <|thought> ... <thought|>
  const gemmaThought = splitModelThinkingOutput(
    '<|thought>Debate Lisbon answer.<thought|>You live in Lisbon, Portugal.'
  );
  assert.equal(gemmaThought.thoughtText, 'Debate Lisbon answer.');
  assert.equal(gemmaThought.answerText, 'You live in Lisbon, Portugal.');

  // DeepSeek / Qwen3 <think> ... </think>
  const r1 = splitModelThinkingOutput('<think>Check primes > 1.</think>\nA prime is > 1.');
  assert.equal(r1.thoughtText, 'Check primes > 1.');
  assert.equal(r1.answerText, 'A prime is > 1.');

  // Streaming mid-thought + partial close tag suppression
  const midStream = splitModelThinkingOutput('<|channel>thought\nStep 1: check<chan', true);
  assert.equal(midStream.isThinking, true);
  assert.equal(midStream.thoughtText, 'Step 1: check');
  assert.equal(midStream.answerText, '');

  // Streaming partial opening tag suppression
  const openingPartial = splitModelThinkingOutput('<|chan', true);
  assert.equal(openingPartial.answerText, '');
  assert.equal(openingPartial.isThinking, false);

  // ByteLevelBpeTokenizer keeps Gemma-4 special thought delimiters even when skipSpecialTokens=true
  const gemmaTok = new ByteLevelBpeTokenizer({
    added_tokens: [
      { id: 1, content: '<eos>', special: true },
      { id: 2, content: '<bos>', special: true },
      { id: 105, content: '<|turn>', special: true },
      { id: 106, content: '<turn|>', special: true },
      { id: 107, content: '<|channel>', special: true },
      { id: 108, content: '<channel|>', special: true },
    ],
    model: {
      vocab: {
        '<eos>': 1,
        '<bos>': 2,
        '<|turn>': 105,
        '<turn|>': 106,
        '<|channel>': 107,
        '<channel|>': 108,
        thought: 10,
        '\u2581Paris': 11,
        '<0x0A>': 12,
      },
      merges: [],
    },
  });
  const decoded = gemmaTok.decode([2, 107, 10, 12, 11, 108, 11, 106], true);
  assert.equal(decoded, '<|channel>thought\n Paris<channel|> Paris');
  const parsedFromTok = splitModelThinkingOutput(decoded);
  assert.equal(parsedFromTok.thoughtText, 'Paris');
  assert.equal(parsedFromTok.answerText, 'Paris');
});

test('applyWindowedLogitPenalties stays gentle across long 400-token generations and respects sliding window', () => {
  // Token 5 appeared 80 times early in generation (indices 0..199), never in the last 120 tokens
  const longGen: number[] = [];
  for (let i = 0; i < 200; i++) longGen.push(i % 2 === 0 ? 5 : 10 + (i % 50));
  for (let i = 0; i < 200; i++) longGen.push(100 + (i % 40));

  const logits = new Float32Array(200);
  logits.fill(5.0);
  applyWindowedLogitPenalties({
    row: logits,
    recentTokens: longGen,
    currentGenTokens: longGen,
    repetitionPenalty: 1.07,
    frequencyPenalty: 0.03,
  });

  // Token 5 fell outside both 64-token rep window and 96-token freq window -> completely unpenalized!
  assert.equal(logits[5], 5.0);
  // Token 100 appeared recently -> gently penalized, NOT crushed to gibberish!
  assert.ok(logits[100] > 4.0 && logits[100] < 5.0, `Expected gentle penalty, got ${logits[100]}`);
});

test('fitMessagesToCacheBudget ALWAYS pins system prompt & tool list when trimming long history', () => {
  const mockTokenizer = {
    formatChatPrompt(messages: readonly ChatTurnMessage[]): string {
      return messages.map((m) => `[${m.role}]${m.content}`).join('\n');
    },
    encode(text: string): number[] {
      // 1 char = 1 token for deterministic budget verification
      return Array.from(text).map((ch) => ch.charCodeAt(0));
    },
  };

  const sysText = 'SYSTEM_TOOLS:workspace_list,github_pull,github_push';
  const msgs: ChatTurnMessage[] = [
    { role: 'system', content: sysText },
    { role: 'user', content: 'old turn 1 '.repeat(15) },
    { role: 'assistant', content: 'old reply 1 '.repeat(15) },
    { role: 'user', content: 'old turn 2 '.repeat(15) },
    { role: 'assistant', content: 'old reply 2 '.repeat(15) },
    { role: 'user', content: 'LATEST_USER_REQUEST: list files' },
  ];

  const fitted = fitMessagesToCacheBudget(mockTokenizer, msgs, 130);
  const decoded = String.fromCharCode(...fitted);
  assert.ok(fitted.length <= 130);
  assert.ok(decoded.includes(sysText), 'System prompt & tools must remain pinned at front');
  assert.ok(decoded.includes('LATEST_USER_REQUEST'), 'Latest user turn must remain intact');
});

test('applyOpenAiSseLine streams DeepSeek reasoning_content, content, and incremental tool_calls', () => {
  const acc = createOpenAiSseAccumulator();
  applyOpenAiSseLine(
    acc,
    'data: {"choices":[{"delta":{"reasoning_content":"Checking files..."}}]}'
  );
  applyOpenAiSseLine(
    acc,
    'data: {"choices":[{"delta":{"content":"Let me inspect."}}]}'
  );
  applyOpenAiSseLine(
    acc,
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_9","function":{"name":"github_","arguments":"{\\"repo\\":"}}]}}]}'
  );
  applyOpenAiSseLine(
    acc,
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"pull","arguments":"\\"alice/demo\\"}"}}]},"finish_reason":"tool_calls"}]}'
  );
  const doneRes = applyOpenAiSseLine(acc, 'data: [DONE]');

  assert.equal(doneRes.done, true);
  assert.equal(acc.reasoning, 'Checking files...');
  assert.equal(acc.content, 'Let me inspect.');
  assert.equal(acc.finishReason, 'tool_calls');
  const toolCalls = getAccumulatedOpenAiToolCalls(acc);
  assert.equal(toolCalls.length, 1);
  assert.equal(toolCalls[0].id, 'call_9');
  assert.equal(toolCalls[0].function.name, 'github_pull');
  assert.equal(toolCalls[0].function.arguments, '{"repo":"alice/demo"}');
});


