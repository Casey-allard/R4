import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { ByteLevelBpeTokenizer, ChatTurnMessage, HfTokenizerJson } from './bpeTokenizer';
import {
  applyWindowedLogitPenalties,
  fitMessagesToCacheBudget,
} from './convertedUorR4Model';
import {
  advanceTaskStepsForTool,
  applyMentionSelection,
  applyOpenAiSseLine,
  buildAvailableChatModels,
  buildDeterministicToolFallbackSummary,
  buildPostToolFollowupPrompt,
  computeSideBySideDiff,
  createEndpointProfile,
  createOpenAiSseAccumulator,
  DEFAULT_GENERATION_SETTINGS,
  detectUnfinishedMultiStepReply,
  extractLastAssistantPythonCode,
  extractMentionQuery,
  finalizeTurnTaskSteps,
  formatConversationAsMarkdown,
  getAccumulatedOpenAiToolCalls,
  isFollowupRunPriorCodeRequest,
  isLocalUiSlashCommand,
  isPrematureAckOnly,
  isTruncatedLoopFragment,
  parseSlashCommand,
  resolveEndpointMaxTokens,
  resolveLocalMaxNewTokens,
  resolveMandatoryToolPrefix,
  resolveRoundAllowedToolNames,
  resolveWorkspaceFilePath,
  resolveWorkspaceReadRedirect,
  sanitizeGenerationSettings,
  sanitizeMaxOutputTokens,
  splitModelThinkingOutput,
  stripHallucinatedPlotImageLinks,
} from './chatRuntimeLogic';
import { buildPrefixStableMessages } from './conversationMemory';
import { parseAgentToolCalls } from './agentToolHarness';
import {
  cleanReasoningPreviewLine,
  extractMermaidCodeFromMarkdown,
  looksLikeProseNotShell,
  parseMarkdownBlocks,
} from './markdownBlocks';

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
  assert.deepEqual(parseSlashCommand('/fast fix the bug '), {
    name: 'fast',
    args: 'fix the bug',
  });
  assert.deepEqual(parseSlashCommand('/theme daylight'), { name: 'theme', args: 'daylight' });
  assert.deepEqual(parseSlashCommand('/terminal'), { name: 'terminal', args: '' });
  assert.deepEqual(parseSlashCommand('/settings'), { name: 'settings', args: '' });
  assert.deepEqual(parseSlashCommand('/help'), { name: 'help', args: '' });
  assert.deepEqual(parseSlashCommand('/ask'), { name: 'ask', args: '' });
  assert.equal(isLocalUiSlashCommand('terminal'), true);
  assert.equal(isLocalUiSlashCommand('fast'), true);
  assert.equal(isLocalUiSlashCommand('fast', 'debug race'), false);
  assert.equal(isLocalUiSlashCommand('plan', 'refactor'), false);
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

test('resolveMandatoryToolPrefix forces artifact_write/task_plan JSON prefix once context is gathered', () => {
  // Before context is gathered, do not force artifact_write
  assert.equal(
    resolveMandatoryToolPrefix({
      roundAllowedTools: ['artifact_write'],
      userPrompt: 'Search workspace for Hopf and write a walkthrough artifact.',
      executedLogs: [],
      publishedArtifactCount: 0,
      taskStepCount: 0,
    }),
    undefined
  );

  // After workspace_grep succeeds, force the exact artifact_write prefix for walkthrough.md
  const walkthroughPrefix = resolveMandatoryToolPrefix({
    roundAllowedTools: ['artifact_write'],
    userPrompt: 'Search workspace for Hopf and write a walkthrough artifact.',
    executedLogs: [{ name: 'workspace_grep', ok: true }],
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.ok(walkthroughPrefix?.startsWith('<tool_call>\n{"name": "artifact_write"'));
  assert.ok(walkthroughPrefix?.includes('"name": "walkthrough.md"'));
  assert.ok(walkthroughPrefix?.includes('"content": "# Walkthrough\\n'));

  // After artifact is already published, return undefined
  assert.equal(
    resolveMandatoryToolPrefix({
      roundAllowedTools: ['artifact_write'],
      userPrompt: 'Search workspace for Hopf and write a walkthrough artifact.',
      executedLogs: [
        { name: 'workspace_grep', ok: true },
        { name: 'artifact_write', ok: true },
      ],
      publishedArtifactCount: 1,
      taskStepCount: 0,
    }),
    undefined
  );

  // After workspace_read succeeds on a planning request, force task_plan prefix
  const planPrefix = resolveMandatoryToolPrefix({
    roundAllowedTools: ['task_plan'],
    userPrompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
    executedLogs: [{ name: 'workspace_read', ok: true }],
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.equal(planPrefix, '<tool_call>\n{"name": "task_plan", "arguments": {"steps": [{"title": "');
});

test('isTruncatedLoopFragment catches broken unclosed markdown image/link walkthrough stubs', () => {
  assert.equal(
    isTruncatedLoopFragment('The walkthrough has been successfully published. [![Walkthrough](walkthrough.'),
    true
  );
  assert.equal(
    isTruncatedLoopFragment('Published walkthrough.md covering the Q1.30 Hopf fibration.'),
    false
  );
});

test('buildPrefixStableMessages preserves verbatim modelRawReply for 100% KV prefix reuse on non-tool turns', () => {
  const rawWithThought = '<think>\nChecking math.\n</think>\nThe answer is 42.';
  const res = buildPrefixStableMessages({
    systemPrompt: 'Agent system prompt',
    priorTurns: [
      { role: 'user', content: 'What is 6 * 7?', modelPrompt: 'What is 6 * 7?' },
      {
        role: 'assistant',
        content: 'The answer is 42.',
        modelRawReply: rawWithThought,
      },
      { role: 'user', content: 'Search Hopf', modelPrompt: 'Workspace files: a.ts\n\nUser request:\nSearch Hopf' },
      {
        role: 'assistant',
        content: 'Found 3 matches.',
        modelRawReply: 'ignored when toolSummary exists',
        toolSummary: '[Tools executed: workspace_grep(ok)]',
      },
    ],
    currentUserContent: 'And what about 7 * 8?',
    maxPromptChars: 4000,
    pinnedMemory: null,
  });

  const assistantMsgs = res.messages.filter((m) => m.role === 'assistant');
  assert.equal(assistantMsgs[0]?.content, rawWithThought);
  assert.ok(assistantMsgs[1]?.content.includes('[Tools executed: workspace_grep(ok)]'));
});

test('parseAgentToolCalls parses artifact_write aliases and trailing prose after </tool_call>', () => {
  const withAliases =
    '<tool_call>\n{"name":"artifact_write","arguments":{"filename":"walkthrough.md","heading":"Hopf Walkthrough","body":"# Hopf\\nUses Q1.30 integers."}}\n</tool_call>\nThe walkthrough has been published.';
  const parsed = parseAgentToolCalls(withAliases);
  assert.equal(parsed.calls.length, 1);
  assert.equal(parsed.calls[0].name, 'artifact_write');
  assert.equal(parsed.calls[0].arguments.filename, 'walkthrough.md');
  assert.equal(parsed.calls[0].arguments.body, '# Hopf\nUses Q1.30 integers.');

  // Truncated forced-prefix artifact_write JSON without closing </tool_call>
  const truncatedForced =
    '<tool_call>\n{"name":"artifact_write","arguments":{"name":"walkthrough.md","title":"Hopf Walkthrough","content":"# Hopf Fibration\\n- Found in src/engine/hopf_s3_q30.ts';
  const recovered = parseAgentToolCalls(truncatedForced);
  assert.equal(recovered.calls.length, 1);
  assert.equal(recovered.calls[0].name, 'artifact_write');
  assert.equal(recovered.calls[0].arguments.name, 'walkthrough.md');
  assert.ok(String(recovered.calls[0].arguments.content).includes('hopf_s3_q30.ts'));
});

test('parseMarkdownBlocks rescues prose-filled and unclosed bash fences while keeping real shell/code blocks', () => {
  // Real bash command stays a code block
  const realBash = parseMarkdownBlocks('Run tests:\n```bash\nnpm run test -- --watch=false\ngit status\n```');
  assert.equal(realBash.length, 2);
  assert.equal(realBash[0].kind, 'text');
  assert.equal(realBash[1].kind, 'code');
  if (realBash[1].kind === 'code') {
    assert.equal(realBash[1].lang, 'bash');
    assert.ok(realBash[1].code.includes('npm run test'));
  }

  // Prose & Markdown headings trapped in a closed ```bash block are rescued to normal Markdown text
  const proseInBash = parseMarkdownBlocks(
    '```bash\n### Reasoning\n**Step 1:** Search the workspace for Hopf references.\nThis gives us the exact files to document in the walkthrough.\n```'
  );
  assert.equal(proseInBash.length, 1);
  assert.equal(proseInBash[0].kind, 'text');
  assert.equal(
    looksLikeProseNotShell(
      'bash',
      '### Reasoning\n**Step 1:** Search the workspace for Hopf references.\nThis gives us the exact files.'
    ),
    true
  );

  // Unclosed ```bash fence with prose does not trap the rest of the thinking bubble
  const unclosedBash = parseMarkdownBlocks(
    'Thinking through the plan:\n```bash\nFirst we inspect hopf_s3_q30.ts and summarize the Q1.30 projections.\nNext we write walkthrough.md.'
  );
  assert.equal(unclosedBash.every((b) => b.kind === 'text'), true);

  // Normal TypeScript code block stays a code block, and stray <think> tags are stripped
  const tsBlocks = parseMarkdownBlocks(
    '<think>Plan</think>\n```ts\nexport const x = 1;\n```\nDone.'
  );
  assert.equal(tsBlocks.length, 3);
  assert.equal(tsBlocks[1].kind, 'code');
  if (tsBlocks[0].kind === 'text') {
    assert.equal(tsBlocks[0].text.includes('<think>'), false);
  }

  // Collapsed preview strips Markdown markers cleanly
  assert.equal(
    cleanReasoningPreviewLine('### Step 1\n- Check `src/engine/hopf_s3_q30.ts` for **Hopf**'),
    'Check src/engine/hopf_s3_q30.ts for Hopf'
  );
});

test('buildPostToolFollowupPrompt emits targeted recovery guidance on failed tools', () => {
  const replaceErr = buildPostToolFollowupPrompt({
    userPrompt: 'Update CHARTER.md',
    toolResponsesText:
      '<tool_response name="workspace_replace" ok="false">\nTarget substring was not found in the file.\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
  });
  assert.ok(replaceErr.includes('workspace_read'));

  const missingArgErr = buildPostToolFollowupPrompt({
    userPrompt: 'Run pwd',
    toolResponsesText:
      '<tool_response name="linux_exec" ok="false">\nMissing required "command" argument for linux_exec.\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
  });
  assert.ok(missingArgErr.includes('required JSON field'));

  const offlineErr = buildPostToolFollowupPrompt({
    userPrompt: 'Search web',
    toolResponsesText:
      '<tool_response name="web_search" ok="false">\nOffline mode is active. Enable Web in the composer.\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
  });
  assert.ok(offlineErr.includes('Do NOT retry online tools'));

  const shellErr = buildPostToolFollowupPrompt({
    userPrompt: 'Run test command',
    toolResponsesText:
      '<tool_response name="linux_exec" ok="false">\n[Linux 6.18.7] [cwd: /workspace] [exit: 127]\nsh: cargo: not found\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
  });
  assert.ok(shellErr.includes('Check the exit code and stderr above'));
});

test('resolveMandatoryToolPrefix grounds python_exec on Python plotting prompts and buildPostToolFollowupPrompt summarizes saved plots', () => {
  const hopfPrompt = 'Run Python to plot a 4D Hopf fibration projection and summarize the fiber twist.';
  const hopfPrefix = resolveMandatoryToolPrefix({
    roundAllowedTools: ['python_exec', 'linux_exec', 'workspace_list'],
    userPrompt: hopfPrompt,
    executedLogs: [],
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.equal(hopfPrefix, '<tool_call>\n{"name": "python_exec", "arguments": {"code": "');

  // Tutorial question still skips forced execution
  const tutorialPrefix = resolveMandatoryToolPrefix({
    roundAllowedTools: ['python_exec', 'linux_exec', 'workspace_list'],
    userPrompt: 'How do I run Python to plot a Hopf fibration?',
    executedLogs: [],
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.equal(tutorialPrefix, undefined);

  // Explicit CLI version check still grounds linux_exec on round 0
  const cliPrefix = resolveMandatoryToolPrefix({
    roundAllowedTools: ['python_exec', 'linux_exec', 'workspace_list'],
    userPrompt: 'Run python3 -V in the terminal',
    executedLogs: [],
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.ok(cliPrefix?.includes('"linux_exec"'));

  const plotFollowup = buildPostToolFollowupPrompt({
    userPrompt: hopfPrompt,
    toolResponsesText:
      '<tool_response name="python_exec" ok="true">\n[Python 3.12 (Pyodide)] [cwd: /workspace] [exit: 0]\n[Saved plot: .scratch/plot_1.svg]\nRendered 18 linked S^1 Hopf fibers.\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
    executedLogs: [{ name: 'python_exec', ok: true, output: '[Saved plot: .scratch/plot_1.svg]' }],
  });
  assert.ok(plotFollowup.includes('already displayed inline to the user'));
  assert.ok(plotFollowup.includes('without repeating the full script or calling more tools'));
});

test('isPrematureAckOnly catches zero-tool future-tense narration without code', () => {
  const hopfPrompt = 'Run Python to plot a 4D Hopf fibration projection and summarize the fiber twist.';
  const narration =
    "To summarize, I will first run the Python script to plot the 4D Hopf fibration projection. Then, I'll provide a brief summary of the fiber twist.";

  assert.equal(isPrematureAckOnly(narration, hopfPrompt, 0), true);
  assert.equal(isPrematureAckOnly(narration, hopfPrompt, 1), false);
  assert.equal(
    isPrematureAckOnly(
      `${narration}\n\`\`\`python\nprint(1)\n\`\`\``,
      hopfPrompt,
      0
    ),
    false
  );
  assert.equal(
    isPrematureAckOnly(
      'The Hopf fibration maps S^3 to S^2 with circular S^1 fibers twisted across stereographic R^3.',
      hopfPrompt,
      0
    ),
    false
  );
});

test('extractLastAssistantPythonCode, isFollowupRunPriorCodeRequest, python_exec retry grounding, and stripHallucinatedPlotImageLinks work cleanly', () => {
  assert.equal(isFollowupRunPriorCodeRequest('please run it and show me the picture'), true);
  assert.equal(isFollowupRunPriorCodeRequest('run that code above'), true);
  assert.equal(isFollowupRunPriorCodeRequest('how do I run it in Python?'), false);

  const extracted = extractLastAssistantPythonCode([
    { role: 'user', content: 'Run Python to plot a Hopf fibration' },
    {
      role: 'assistant',
      content: 'Here is a script:\n```python\nimport matplotlib.pyplot as plt\nplt.plot([0, 1], [0, 1])\nplt.show()\n```',
    },
    { role: 'assistant', content: 'Let me know if you want changes.' },
  ]);
  assert.ok(extracted?.includes('plt.plot([0, 1], [0, 1])'));

  const retryAllowed = resolveRoundAllowedToolNames({
    allAllowedToolNames: ['python_exec', 'linux_exec', 'workspace_list'],
    userPrompt: 'please run it and show me the picture',
    executedLogs: [{ name: 'python_exec', ok: false, output: 'NameError: name np is not defined' }],
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.deepEqual(retryAllowed, ['python_exec']);

  const retryPrefix = resolveMandatoryToolPrefix({
    roundAllowedTools: retryAllowed,
    userPrompt: 'please run it and show me the picture',
    executedLogs: [{ name: 'python_exec', ok: false, output: 'NameError: name np is not defined' }],
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.equal(retryPrefix, '<tool_call>\n{"name": "python_exec", "arguments": {"code": "');

  // Stop offering all unrelated tools after 2 python_exec failures or when python_exec is blocked
  const afterTwoFailures = resolveRoundAllowedToolNames({
    allAllowedToolNames: ['python_exec', 'linux_exec', 'workspace_list'],
    userPrompt: 'please run it and show me the picture',
    executedLogs: [
      { name: 'python_exec', ok: false, output: 'err 1' },
      { name: 'python_exec', ok: false, output: 'err 2' },
    ],
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.deepEqual(afterTwoFailures, []);

  const blockedPython = resolveRoundAllowedToolNames({
    allAllowedToolNames: ['python_exec', 'linux_exec', 'workspace_list'],
    userPrompt: 'Run Python to plot a 4D Hopf fibration projection',
    executedLogs: [{ name: 'python_exec', ok: false, output: 'err 1' }],
    publishedArtifactCount: 0,
    taskStepCount: 0,
    blockedToolNames: new Set(['python_exec']),
  });
  assert.deepEqual(blockedPython, []);

  const dupFollowup = buildPostToolFollowupPrompt({
    userPrompt: 'Run Python to plot a 4D Hopf fibration',
    toolResponsesText:
      '<tool_response name="python_exec" ok="false">\nDuplicate call skipped—do NOT call python_exec again.\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
    executedLogs: [{ name: 'python_exec', ok: false, output: 'SyntaxError: bad' }],
  });
  assert.ok(dupFollowup.includes('Do NOT call python_exec again'));

  const exhaustedFollowup = buildPostToolFollowupPrompt({
    userPrompt: 'Run Python to plot a 4D Hopf fibration',
    toolResponsesText:
      '<tool_response name="python_exec" ok="false">\n[Python 3.12 (Pyodide)] [exit: 1]\nValueError: bad shape\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
    executedLogs: [
      { name: 'python_exec', ok: false, output: 'ValueError: bad 1' },
      { name: 'python_exec', ok: false, output: 'ValueError: bad shape' },
    ],
  });
  assert.ok(exhaustedFollowup.includes('Do NOT call python_exec again'));

  const mpl3dRetry = buildPostToolFollowupPrompt({
    userPrompt: 'Run Python to plot a 4D Hopf fibration projection',
    toolResponsesText:
      "<tool_response name=\"python_exec\" ok=\"false\">\n[Python 3.12 (Pyodide)] [exit: 1]\nModuleNotFoundError: No module named 'mpl_3d'\n</tool_response>",
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
    executedLogs: [{ name: 'python_exec', ok: false, output: "ModuleNotFoundError: No module named 'mpl_3d'" }],
  });
  assert.ok(mpl3dRetry.includes('fig.add_subplot(111, projection="3d")'));
  assert.ok(mpl3dRetry.includes('never import mpl_3d'));

  const failedFallbackSummary = buildDeterministicToolFallbackSummary({
    executedLogs: [
      {
        name: 'python_exec',
        ok: false,
        output: '[Python 3.12 (Pyodide)] [cwd: /workspace] [exit: 1]\nTraceback...\nValueError: Argument Z must be 2-dimensional.',
      },
    ],
    publishedArtifactNames: [],
  });
  assert.ok(failedFallbackSummary.includes('Completed 0/1 tool step'));
  assert.ok(failedFallbackSummary.includes('ValueError: Argument Z must be 2-dimensional.'));

  const cleaned = stripHallucinatedPlotImageLinks(
    'Here is the plot:\n\n![](https://uor-r4-studio.s3.amazonaws.com/scratch/plot_1.svg)\n\n![local](.scratch/plot_2.svg)\n\nFiber twist links by +1.'
  );
  assert.equal(cleaned, 'Here is the plot:\n\nFiber twist links by +1.');
});

test('Starter Prompts 2 and 3 ground workspace_list + artifact_write with Mermaid diagram', () => {
  const mermaidPrompt = 'Explain E8 = H4 + phi*H4 with a live Mermaid architecture diagram artifact.';
  const mermaidPrefix = resolveMandatoryToolPrefix({
    roundAllowedTools: ['workspace_list', 'artifact_write', 'linux_exec'],
    userPrompt: mermaidPrompt,
    executedLogs: [],
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.equal(
    mermaidPrefix,
    '<tool_call>\n{"name": "artifact_write", "arguments": {"name": "e8-architecture.md", "title": "E8 = H4 + phi*H4 Architecture", "content": "# E8 = H4 + phi*H4 Architecture\\n\\n```mermaid\\ngraph TD\\n  H4[H4 600-cell] --> '
  );

  const afterMermaidPublished = resolveRoundAllowedToolNames({
    allAllowedToolNames: ['workspace_list', 'artifact_write', 'linux_exec'],
    userPrompt: mermaidPrompt,
    executedLogs: [{ name: 'artifact_write', ok: true, output: 'Published artifact e8-architecture.md' }],
    publishedArtifactCount: 1,
    taskStepCount: 0,
  });
  assert.deepEqual(afterMermaidPublished, []);

  const vmPrompt = 'Boot the Linux VM, run uname -a, and inspect the workspace files.';
  const vmRound0 = resolveMandatoryToolPrefix({
    roundAllowedTools: ['linux_exec', 'workspace_list', 'workspace_read'],
    userPrompt: vmPrompt,
    executedLogs: [],
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.equal(vmRound0, '<tool_call>\n{"name": "linux_exec", "arguments": {"command": "uname -a"');
  const afterUname = resolveRoundAllowedToolNames({
    allAllowedToolNames: ['linux_exec', 'workspace_list', 'workspace_read'],
    userPrompt: vmPrompt,
    executedLogs: [{ name: 'linux_exec', ok: true, args: { command: 'uname -a' }, output: 'Linux 6.18.7' }],
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.deepEqual(afterUname, ['workspace_list']);

  const afterVmList = resolveRoundAllowedToolNames({
    allAllowedToolNames: ['linux_exec', 'workspace_list', 'workspace_read'],
    userPrompt: vmPrompt,
    executedLogs: [
      { name: 'linux_exec', ok: true, args: { command: 'uname -a' }, output: 'Linux 6.18.7' },
      { name: 'workspace_list', ok: true, output: 'README.md\nsrc/engine/hopf_s3_q30.ts' },
    ],
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.deepEqual(afterVmList, []);
});

test('extractMermaidCodeFromMarkdown rescues closed and unclosed mermaid fences', () => {
  const closed = extractMermaidCodeFromMarkdown(
    '# E8\n\n```mermaid\ngraph TD\n  H4 --> E8\n```\nDone.'
  );
  assert.equal(closed, 'graph TD\n  H4 --> E8');

  const unclosed = extractMermaidCodeFromMarkdown(
    '# E8\n\n```mermaid\ngraph TD\n  H4[H4 600-cell] --> E8[E8 Lattice]'
  );
  assert.equal(unclosed, 'graph TD\n  H4[H4 600-cell] --> E8[E8 Lattice]');

  assert.equal(extractMermaidCodeFromMarkdown('Plain text with no diagram'), null);
});

test('advanceTaskStepsForTool and finalizeTurnTaskSteps settle active steps cleanly', () => {
  const initial = [
    { title: 'Inspect workspace files', status: 'pending' as const },
    { title: 'Run verification script', status: 'pending' as const },
    { title: 'Write concise summary', status: 'pending' as const },
  ];

  // task_plan itself does not advance a step
  assert.deepEqual(advanceTaskStepsForTool(initial, 'task_plan', true), initial);

  // Executing first tool marks step 0 done and step 1 in_progress
  const afterFirst = advanceTaskStepsForTool(initial, 'workspace_read', true)!;
  assert.deepEqual(
    afterFirst.map((s) => s.status),
    ['done', 'in_progress', 'pending']
  );

  // A failed tool keeps step 1 in_progress while retrying
  const afterFail = advanceTaskStepsForTool(afterFirst, 'linux_exec', false)!;
  assert.deepEqual(
    afterFail.map((s) => s.status),
    ['done', 'in_progress', 'pending']
  );

  // Aborting marks active step failed and leaves no spinning in_progress step
  const aborted = finalizeTurnTaskSteps(afterFail, {
    ok: false,
    aborted: true,
    executedActionTools: 1,
  })!;
  assert.deepEqual(
    aborted.map((s) => s.status),
    ['done', 'failed', 'pending']
  );

  // Plan-only turns revert stray in_progress steps cleanly to pending
  const planOnly = finalizeTurnTaskSteps(afterFirst, {
    ok: true,
    executedActionTools: 0,
    planOnlyMode: true,
  })!;
  assert.deepEqual(
    planOnly.map((s) => s.status),
    ['done', 'pending', 'pending']
  );

  // Completed turn promotes active in_progress steps to done without fabricating pending steps
  const finishedSmall = finalizeTurnTaskSteps(afterFirst, {
    ok: true,
    executedActionTools: 2,
  })!;
  assert.deepEqual(
    finishedSmall.map((s) => s.status),
    ['done', 'done', 'pending']
  );

  // Longer plan with untouched pending steps keeps them pending rather than claiming done
  const fiveSteps = [
    { title: 'Step A inspect files', status: 'pending' as const },
    { title: 'Step B read config', status: 'pending' as const },
    { title: 'Step C edit handler', status: 'pending' as const },
    { title: 'Step D run tests', status: 'pending' as const },
    { title: 'Step E review diff', status: 'pending' as const },
  ];
  const partialDone = finalizeTurnTaskSteps(fiveSteps, {
    ok: true,
    executedActionTools: 2,
  })!;
  assert.deepEqual(
    partialDone.map((s) => s.status),
    ['pending', 'pending', 'pending', 'pending', 'pending']
  );
});

test('resolveRoundAllowedToolNames focuses python_exec self-repair even after earlier workspace_read succeeded', () => {
  const allowed = resolveRoundAllowedToolNames({
    allAllowedToolNames: ['workspace_read', 'python_exec', 'linux_exec', 'workspace_list'],
    userPrompt: 'Read hopf.ts and plot the fiber twist in Python',
    executedLogs: [
      { name: 'workspace_read', ok: true, output: 'read ok' },
      { name: 'python_exec', ok: false, output: 'NameError: name np is not defined' },
    ],
    publishedArtifactCount: 0,
  });
  assert.deepEqual(allowed, ['python_exec']);
});

test('buildPostToolFollowupPrompt and pyodide-worker handle Axes3D.plot3D / super().plot TypeError regressions', () => {
  const superPlotRetry = buildPostToolFollowupPrompt({
    userPrompt: 'Run Python to plot a 4D Hopf fibration projection',
    toolResponsesText:
      '<tool_response name="python_exec" ok="false">\nTypeError: super(type, obj): obj must be an instance or subtype of type inside Axes3D.plot via plot3D\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
    executedLogs: [{ name: 'python_exec', ok: false, output: 'TypeError in super().plot / plot3D' }],
  });
  assert.ok(superPlotRetry.includes('fig.add_subplot(111, projection="3d")'));
  assert.ok(superPlotRetry.includes('ax.plot(x, y, z)'));
  assert.ok(superPlotRetry.includes('call Axes3D.plot3D directly on the class'));

  const workerPath = path.resolve(process.cwd(), 'public/vm/pyodide-worker.mjs');
  const workerSrc = fs.readFileSync(workerPath, 'utf8');
  assert.ok(workerSrc.includes('_uor_Axes3D.plot3D = _uor_safe_plot_3d'));
  assert.ok(workerSrc.includes('_uor_Axes3D.plot3d = _uor_safe_plot_3d'));
  assert.ok(workerSrc.includes('_uor_mpl_axes.Axes.plot3D = _uor_safe_plot_3d'));
  assert.ok(workerSrc.includes('def _uor_get_or_make_3d_ax'));
  assert.ok(workerSrc.includes('def _uor_sanitize_3d_plot_kwargs'));
  assert.ok(workerSrc.includes('def _uor_whitelist_3d_plot_kwargs'));
});

test('buildPostToolFollowupPrompt redirects unavailable shell commands positively without host/npm priming and drops linux_exec from round tools', () => {
  const npmRetry = buildPostToolFollowupPrompt({
    userPrompt: 'Optimize hopf_s3_q30.ts',
    toolResponsesText:
      '<tool_response name="linux_exec" ok="false">\nCommand "npm" is unavailable in this browser sandbox.\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
    executedLogs: [{ name: 'linux_exec', ok: false, output: 'unavailable' }],
  });
  const followupSuffix = npmRetry.split('</tool_response>')[1] ?? '';
  assert.ok(followupSuffix.includes('workspace_read'));
  assert.ok(followupSuffix.includes('workspace_replace'));
  assert.ok(!/host machine|PATH|\bnpm\b/i.test(followupSuffix));

  const nextRoundAllowed = resolveRoundAllowedToolNames({
    allAllowedToolNames: ['workspace_read', 'workspace_replace', 'linux_exec', 'python_exec'],
    userPrompt: 'Optimize hopf_s3_q30.ts',
    executedLogs: [
      {
        name: 'linux_exec',
        ok: false,
        output: 'Command "npm" is unavailable in this browser sandbox.',
      },
    ],
    publishedArtifactCount: 0,
  });
  assert.ok(!nextRoundAllowed.includes('linux_exec'));
  assert.ok(nextRoundAllowed.includes('workspace_read'));
  assert.ok(nextRoundAllowed.includes('workspace_replace'));
});

test('Execute Plan turns omit linux_exec, ground Round 0 on workspace_read, and resolve broken extension spaces', () => {
  const planPrompt = [
    'Execute the remaining planned steps in order and mark progress:',
    '1. Vectorize quaternion projection helper',
    '',
    'Target file: src/engine/hopf_s3_q30.ts',
    'Inspect the file with workspace_read and apply concrete improvements directly with workspace_replace.',
  ].join('\n');

  const roundAllowed = resolveRoundAllowedToolNames({
    allAllowedToolNames: [
      'workspace_read',
      'workspace_replace',
      'workspace_write',
      'linux_exec',
      'python_exec',
      'task_plan',
    ],
    userPrompt: planPrompt,
    executedLogs: [],
    publishedArtifactCount: 0,
  });
  assert.ok(!roundAllowed.includes('linux_exec'));
  assert.ok(roundAllowed.includes('workspace_read'));
  assert.ok(roundAllowed.includes('workspace_replace'));

  const prefix = resolveMandatoryToolPrefix({
    roundAllowedTools: roundAllowed,
    userPrompt: planPrompt,
    executedLogs: [],
    publishedArtifactCount: 0,
    taskStepCount: 0,
    filePaths: ['src/App.tsx', 'src/engine/hopf_s3_q30.ts'],
  });
  assert.equal(
    prefix,
    '<tool_call>\n{"name": "workspace_read", "arguments": {"path": "src/engine/hopf_s3_q30.ts"'
  );

  assert.equal(
    resolveWorkspaceFilePath('src/engine/hopf_3d_q30. ts', ['src/engine/hopf_s3_q30.ts']),
    'src/engine/hopf_s3_q30.ts'
  );

  // After workspace_read succeeds on Execute Plan, Round 1 drops workspace_list/workspace_grep/workspace_read
  // and narrows directly onto editing tools (workspace_replace, workspace_write, python_exec)
  const round1Allowed = resolveRoundAllowedToolNames({
    allAllowedToolNames: [
      'workspace_list',
      'workspace_read',
      'workspace_grep',
      'workspace_replace',
      'workspace_write',
      'linux_exec',
      'python_exec',
      'task_plan',
    ],
    userPrompt: planPrompt,
    executedLogs: [{ name: 'workspace_read', ok: true, output: 'export function radialShell() {}' }],
    publishedArtifactCount: 0,
  });
  assert.deepEqual(round1Allowed, ['workspace_replace', 'workspace_write', 'python_exec']);

  const readFollowup = buildPostToolFollowupPrompt({
    userPrompt: planPrompt,
    toolResponsesText: '<tool_response name="workspace_read" ok="true">\ncode\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 3,
    enabledTaskPlan: true,
    executedLogs: [{ name: 'workspace_read', ok: true, output: 'code' }],
  });
  assert.ok(readFollowup.includes('Apply one concrete improvement directly now using workspace_replace'));

  const editFollowup = buildPostToolFollowupPrompt({
    userPrompt: planPrompt,
    toolResponsesText:
      '<tool_response name="workspace_replace" ok="true">\nUpdated src/engine/hopf_s3_q30.ts.\n[Auto-check] 0 error(s), 0 warning(s)\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 3,
    enabledTaskPlan: true,
    executedLogs: [
      { name: 'workspace_read', ok: true, output: 'code' },
      { name: 'workspace_replace', ok: true, output: 'Updated src/engine/hopf_s3_q30.ts.\n[Auto-check] 0 error(s), 0 warning(s)' },
    ],
  });
  assert.ok(editFollowup.includes('Your workspace edit succeeded'));

  // Single-step execution stops offering more tools right after applying the edit
  const singleStepPostEdit = resolveRoundAllowedToolNames({
    allAllowedToolNames: ['workspace_read', 'workspace_replace', 'workspace_write', 'task_plan'],
    userPrompt:
      'Execute this planned step on src/engine/hopf_s3_q30.ts using workspace_read and workspace_replace: Optimize radialShell',
    executedLogs: [
      { name: 'workspace_read', ok: true, output: 'code' },
      { name: 'workspace_replace', ok: true, output: 'Updated' },
    ],
    publishedArtifactCount: 0,
  });
  assert.deepEqual(singleStepPostEdit, []);
});




