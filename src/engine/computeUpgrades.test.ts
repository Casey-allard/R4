import test from 'node:test';
import assert from 'node:assert/strict';
import {
  float16BitsToFloat32,
  float32ToFloat16Bits,
  IncrementalTokenDecoder,
  packFloat32ScalesToFp16U32,
  tiledTsallis256AttentionRef,
  unpackFp16U32ToFloat32,
} from './incrementalDecoder';
import { SpeculativeHopfDraftEngine } from './speculativeHopfDraft';
import {
  GPU_ACT_PLANES_STRIDE,
  MAX_PREFILL_BATCH,
  RMSNORM_QUANTIZE_BATCH_WGSL,
  RMSNORM_QUANTIZE_WGSL,
  SWIGLU_QUANTIZE_BATCH_WGSL,
  SWIGLU_QUANTIZE_WGSL,
  TERNARY_MATVEC_BATCH_WGSL,
  TERNARY_MATVEC_SUBGROUP_WGSL,
  TERNARY_MATVEC_WGSL,
} from './webGpuTernaryEngine';

test('FP16 scale packing halves storage and round-trips within binary16 precision for odd & even lengths', () => {
  const scales = new Float32Array([
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.00390625,
    0.015625,
    0.123456,
    -0.04721,
    12.5,
    1e-5,
    0.0001234, // odd 11th element
  ]);
  const packed = packFloat32ScalesToFp16U32(scales);
  assert.equal(packed.length, Math.ceil(scales.length / 2));
  assert.equal(packed.byteLength, 24); // vs 44 bytes in float32

  const unpacked = unpackFp16U32ToFloat32(packed, scales.length);
  for (let i = 0; i < scales.length; i++) {
    const orig = scales[i];
    const got = unpacked[i];
    assert.ok(Number.isFinite(got), `element ${i} must be finite`);
    if (Math.abs(orig) > 1e-4) {
      const relErr = Math.abs(got - orig) / Math.abs(orig);
      assert.ok(relErr < 1e-3, `element ${i} relErr=${relErr} too large (${orig} vs ${got})`);
    } else {
      assert.ok(Math.abs(got - orig) < 1e-4, `small element ${i} absErr too large`);
    }
  }

  // Overflow clamps cleanly to +/-65504 instead of Inf/NaN
  assert.equal(float16BitsToFloat32(float32ToFloat16Bits(1e9)), 65504);
  assert.equal(float16BitsToFloat32(float32ToFloat16Bits(-1e9)), -65504);
});

test('IncrementalTokenDecoder matches full tokenizer.decode() byte-for-byte across ASCII, SentencePiece, and multi-byte UTF-8', () => {
  // Synthetic tokenizer simulating SentencePiece leading-space rules + split multi-byte UTF-8 emojis
  const utf8Decoder = new TextDecoder('utf-8', { fatal: false });
  const byteVocab: Uint8Array[] = [
    new TextEncoder().encode('Hello'),          // 0
    new TextEncoder().encode(' world'),         // 1
    new TextEncoder().encode('! '),             // 2
    new Uint8Array([0xf0, 0x9f]),               // 3: first 2 bytes of 🚀
    new Uint8Array([0x9a, 0x80]),               // 4: last 2 bytes of 🚀
    new TextEncoder().encode(' const '),        // 5
    new TextEncoder().encode('hopf'),           // 6
    new TextEncoder().encode(' = '),            // 7
    new TextEncoder().encode('42;\n'),          // 8
    new Uint8Array([0xe4, 0xb8]),               // 9: partial CJK 中
    new Uint8Array([0xad]),                     // 10: rest of 中
  ];

  const fakeTokenizer = {
    decode(ids: readonly number[]): string {
      let totalLen = 0;
      for (const id of ids) totalLen += byteVocab[id].length;
      const merged = new Uint8Array(totalLen);
      let off = 0;
      for (const id of ids) {
        merged.set(byteVocab[id], off);
        off += byteVocab[id].length;
      }
      return utf8Decoder.decode(merged);
    },
  };

  // Long sequence (80+ tokens) triggering multiple sliding-window commits
  const seq: number[] = [];
  for (let rep = 0; rep < 8; rep++) {
    seq.push(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
  }

  const inc = new IncrementalTokenDecoder(fakeTokenizer, 'PREFIX:');
  const emitted: number[] = [];
  for (const id of seq) {
    emitted.push(id);
    const { fullText } = inc.push(id);
    const expected = 'PREFIX:' + fakeTokenizer.decode(emitted);
    assert.equal(fullText, expected);
  }

  // Test resetTo after loop trim
  const trimmed = seq.slice(0, 20);
  const afterReset = inc.resetTo(trimmed);
  assert.equal(afterReset, 'PREFIX:' + fakeTokenizer.decode(trimmed));
});

test('tiledTsallis256AttentionRef matches full-buffer Tsallis-256 attention beyond the old 3,072 cap (seqLen=3500)', () => {
  const seqLen = 3500;
  const headDim = 32;
  const attnScale = 1 / Math.sqrt(headDim);
  const q = new Float32Array(headDim);
  const kCache = new Float32Array(seqLen * headDim);
  const vCache = new Float32Array(seqLen * headDim);

  // Deterministic pseudo-random vectors
  let seed = 1337;
  const nextRand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };
  for (let i = 0; i < headDim; i++) q[i] = nextRand();
  for (let t = 0; t < seqLen * headDim; t++) {
    kCache[t] = nextRand() * 0.5;
    vCache[t] = nextRand();
  }
  // Make a late position > 3072 strongly aligned with Q so Tsallis-256 focuses sharply past 3072!
  const latePos = 3450;
  for (let i = 0; i < headDim; i++) {
    kCache[latePos * headDim + i] = q[i] * 12.0;
    vCache[latePos * headDim + i] = 7.25;
  }

  // Reference full-buffer Tsallis-256
  const scores = new Float32Array(seqLen);
  let maxScore = -Infinity;
  for (let t = 0; t < seqLen; t++) {
    let dot = 0;
    for (let i = 0; i < headDim; i++) dot += q[i] * kCache[t * headDim + i];
    scores[t] = dot * attnScale;
    if (scores[t] > maxScore) maxScore = scores[t];
  }
  const weights = new Float32Array(seqLen);
  let sumW = 0;
  for (let t = 0; t < seqLen; t++) {
    const d = scores[t] - maxScore;
    if (d > -16) {
      let u = Math.min(1, Math.max(0, 1 + d / 16));
      for (let p = 0; p < 4; p++) u *= u;
      weights[t] = u;
      sumW += u;
    }
  }
  const expected = new Float32Array(headDim);
  for (let t = 0; t < seqLen; t++) {
    if (weights[t] > 0) {
      const nw = weights[t] / sumW;
      for (let i = 0; i < headDim; i++) expected[i] += nw * vCache[t * headDim + i];
    }
  }

  const tiled = tiledTsallis256AttentionRef({
    q,
    kCache,
    vCache,
    seqLen,
    headDim,
    attnScale,
    useSparsemax: true,
    tileSize: 64,
  });

  for (let i = 0; i < headDim; i++) {
    assert.ok(
      Math.abs(tiled[i] - expected[i]) < 1e-4,
      `dim ${i} mismatch: tiled=${tiled[i]} expected=${expected[i]}`
    );
    // Late aligned key at pos 3450 should dominate output (~7.25)
    assert.ok(Math.abs(tiled[i] - 7.25) < 0.25, `dim ${i} did not attend to pos 3450: ${tiled[i]}`);
  }
});

test('SpeculativeHopfDraftEngine.resetSequenceOnly keeps learned transitions warm across turns', () => {
  const draft = new SpeculativeHopfDraftEngine();
  const stop = new Set<number>([999]);

  // Turn 1 learns code pattern [10, 20, 30, 40, 50]
  draft.observeTokens([10, 20, 30, 40, 50, 10, 20, 30, 40, 50]);
  assert.ok(draft.getLearnedEntryCount() > 0);

  // Start Turn 2 with resetSequenceOnly -> learned tables survive!
  draft.resetSequenceOnly();
  draft.observeTokens([10, 20]);
  const prop = draft.proposeDraft(20, 3, stop);
  assert.deepEqual(prop.tokens, [30, 40, 50]);

  // Full reset() clears session learned tables on new conversation
  draft.reset();
  assert.equal(draft.getLearnedEntryCount(), 0);
});

test('WebGPU kernel config enables 64-token batched prefill, 4-bit activation planes, vec4 weight loads, fused kernels, and optional subgroups', () => {
  assert.equal(MAX_PREFILL_BATCH, 64);
  assert.equal(GPU_ACT_PLANES_STRIDE, 5);
  assert.ok(TERNARY_MATVEC_WGSL.includes('wBits: array<vec4<u32>>'));
  assert.ok(TERNARY_MATVEC_WGSL.includes('wScales: array<u32>'));
  assert.ok(TERNARY_MATVEC_WGSL.includes('unpack2x16float'));
  assert.ok(TERNARY_MATVEC_BATCH_WGSL.includes('min(step.batchSize, 64u)'));
  assert.ok(TERNARY_MATVEC_BATCH_WGSL.includes('wBits: array<vec4<u32>>'));
  assert.ok(TERNARY_MATVEC_BATCH_WGSL.includes('xTilePlanes: array<u32, 640>'));
  assert.ok(TERNARY_MATVEC_BATCH_WGSL.includes('partialAcc4: array<vec4<f32>, 128>'));
  assert.ok(TERNARY_MATVEC_BATCH_WGSL.includes('unpack2x16float'));
  assert.ok(TERNARY_MATVEC_SUBGROUP_WGSL.includes('enable subgroups;'));
  assert.ok(TERNARY_MATVEC_SUBGROUP_WGSL.includes('subgroupShuffleXor'));
  assert.ok(RMSNORM_QUANTIZE_WGSL.includes('inverseSqrt'));
  assert.ok(RMSNORM_QUANTIZE_BATCH_WGSL.includes('inverseSqrt'));
  assert.ok(SWIGLU_QUANTIZE_WGSL.includes('maxAbs / 15.0'));
  assert.ok(SWIGLU_QUANTIZE_BATCH_WGSL.includes('maxAbs / 15.0'));
});

test('mergeUniqueTraces suppresses shallow duplicate runtime traces while keeping rich token traces', async () => {
  const { mergeUniqueTraces } = await import('./traceMerging');
  const richTrace = {
    traceId: 'trace-rich-1',
    promptSummary: 'Read src/engine/hopf_s3_q30.ts and summarize',
    tokens: [{ index: 0 }],
  } as unknown as import('./telemetry').OtelUorTrace;
  const shallowDup = {
    traceId: 'trace-shallow-2',
    promptSummary: 'Read src/engine/hopf_s3_q30.ts and summarize',
    tokens: [],
  } as unknown as import('./telemetry').OtelUorTrace;
  const distinctRuntime = {
    traceId: 'trace-other-3',
    promptSummary: 'Distinct unrelated prompt summary',
    tokens: [],
  } as unknown as import('./telemetry').OtelUorTrace;

  const merged = mergeUniqueTraces([richTrace], [shallowDup, distinctRuntime]);
  assert.equal(merged.length, 2);
  assert.equal(merged[0].traceId, 'trace-rich-1');
  assert.equal(merged[1].traceId, 'trace-other-3');
});

test('4D Hopf Local abstains honestly on open-ended general coding prompts without dumping UOR-R4 boilerplate', async () => {
  const { SovereignUorR4Engine } = await import('./sovereignModel');
  const { UorR4D11Runtime } = await import('./d11Runtime');
  const runtime = new UorR4D11Runtime();
  const model = new SovereignUorR4Engine(runtime);

  const result = await model.runSovereignTurn(
    'Write a bubble sort in Python and explain its worst-case time complexity.',
    'agent',
    undefined,
    [],
    [],
    {
      allowOnlineTools: false,
      execLinux: async () => ({ stdout: '', stderr: '', exitCode: 0, mode: 'linux-sandbox' }),
      webSearch: async () => ({ ok: false, summary: '', sources: [] }),
      githubFetch: async () => ({ ok: false, repo: '', description: '', files: [], summary: '' }),
      runStudioAction: () => '',
    },
    {
      onPhase: () => {},
      onThoughtChunk: () => {},
      onToolStart: () => {},
      onToolResult: () => {},
      onTextChunk: () => {},
    }
  );

  assert.ok(result.reply.includes('Settings → Models'), `Expected Settings → Models guidance, got: ${result.reply}`);
  assert.equal(result.reply.includes('D11 Sovereign Integer Continuation'), false);
  assert.equal(result.reply.includes('Prime-Router'), false);
});

test('hasCompletedToolCallBlock stops on tagged </tool_call> and balanced bare JSON tool calls without stopping mid-call or on prose', async () => {
  const { hasCompletedToolCallBlock } = await import('./toolCallGrammar');

  assert.equal(
    hasCompletedToolCallBlock('<tool_call>\n{"name": "linux_exec", "arguments": {"command": "uname -a"}}\n</tool_call>'),
    true
  );
  assert.equal(
    hasCompletedToolCallBlock('{"name": "workspace_list", "arguments": {}}'),
    true
  );
  assert.equal(
    hasCompletedToolCallBlock('```json\n{"name": "linux_exec", "arguments": {"command": "uname -a"}}\n```'),
    true
  );
  assert.equal(
    hasCompletedToolCallBlock('{"name": "linux_exec", "arguments": {"command": "uname'),
    false
  );
  assert.equal(
    hasCompletedToolCallBlock('<tool_call>\n{"name": "linux_exec", "arguments": {"command": "uname -a"}}'),
    false
  );
  assert.equal(
    hasCompletedToolCallBlock('The Linux kernel is 4.19.0-gvisor and the workspace has 10 files.'),
    false
  );
});

test('multi-step "Run uname -a and list files in the Linux workspace." enforces both steps then disables tools for final synthesis', async () => {
  const {
    resolveRoundAllowedToolNames,
    resolveMandatoryToolPrefix,
    buildPostToolFollowupPrompt,
    detectUnfinishedMultiStepReply,
  } = await import('./chatRuntimeLogic');

  const userPrompt = 'Run uname -a and list files in the Linux workspace.';
  const allTools = ['linux_exec', 'workspace_list', 'workspace_read', 'workspace_grep', 'artifact_write', 'task_plan'];

  // Step 1 complete: linux_exec ran, workspace_list still missing
  const afterUnameLogs = [
    {
      name: 'linux_exec',
      ok: true,
      args: { command: 'uname -a' },
      output: 'Linux localhost 4.19.0-gvisor #1 SMP x86_64 GNU/Linux',
    },
  ];
  const allowedAfterUname = resolveRoundAllowedToolNames({
    allAllowedToolNames: allTools,
    userPrompt,
    executedLogs: afterUnameLogs,
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.deepEqual(allowedAfterUname, ['workspace_list']);

  const prefixForList = resolveMandatoryToolPrefix({
    roundAllowedTools: allowedAfterUname,
    userPrompt,
    executedLogs: afterUnameLogs,
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.equal(prefixForList, '<tool_call>\n{"name": "workspace_list", "arguments": {');

  const followupAfterUname = buildPostToolFollowupPrompt({
    userPrompt,
    toolResponsesText: '<tool_response name="linux_exec" ok="true">\nLinux localhost 4.19.0-gvisor\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
    executedLogs: afterUnameLogs,
    enabledWorkspaceList: true,
    enabledLinuxExec: true,
  });
  assert.ok(followupAfterUname.includes('"name": "workspace_list"'));

  const nudgeIfStoppedEarly = detectUnfinishedMultiStepReply({
    replyText: 'The Linux version is: 4.19.0-...',
    userPrompt,
    toolCallCount: 1,
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    executedLogs: afterUnameLogs,
    enabledWorkspaceList: true,
    enabledLinuxExec: true,
  });
  assert.ok(nudgeIfStoppedEarly && nudgeIfStoppedEarly.includes('workspace_list'));

  // Reverse order: workspace_list ran first, linux_exec still missing
  const afterListOnlyLogs = [
    {
      name: 'workspace_list',
      ok: true,
      args: {},
      output: 'CHARTER.md (42 lines)\nsrc/engine/hopf_s3_q30.ts (120 lines)',
    },
  ];
  const allowedAfterList = resolveRoundAllowedToolNames({
    allAllowedToolNames: allTools,
    userPrompt,
    executedLogs: afterListOnlyLogs,
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.deepEqual(allowedAfterList, ['linux_exec']);

  const prefixForShell = resolveMandatoryToolPrefix({
    roundAllowedTools: allowedAfterList,
    userPrompt,
    executedLogs: afterListOnlyLogs,
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.equal(prefixForShell, '<tool_call>\n{"name": "linux_exec", "arguments": {"command": "uname -a"');

  // Both steps complete: stop offering tools so final synthesis stays clean
  const bothDoneLogs = [...afterUnameLogs, ...afterListOnlyLogs];
  const allowedAfterBoth = resolveRoundAllowedToolNames({
    allAllowedToolNames: allTools,
    userPrompt,
    executedLogs: bothDoneLogs,
    publishedArtifactCount: 0,
    taskStepCount: 0,
  });
  assert.deepEqual(allowedAfterBoth, []);

  const finalFollowup = buildPostToolFollowupPrompt({
    userPrompt,
    toolResponsesText: '<tool_response name="workspace_list" ok="true">\nCHARTER.md\n</tool_response>',
    publishedArtifactCount: 0,
    enabledArtifactWrite: true,
    taskStepCount: 0,
    enabledTaskPlan: true,
    executedLogs: bothDoneLogs,
    enabledWorkspaceList: true,
    enabledLinuxExec: true,
  });
  assert.ok(finalFollowup.includes('All requested tool steps are complete'));
  assert.ok(finalFollowup.includes('Do not call more tools'));

  assert.equal(
    detectUnfinishedMultiStepReply({
      replyText: 'Kernel is Linux localhost 4.19.0-gvisor x86_64 GNU/Linux. Files: CHARTER.md, src/engine/hopf_s3_q30.ts.',
      userPrompt,
      toolCallCount: 2,
      publishedArtifactCount: 0,
      enabledArtifactWrite: true,
      executedLogs: bothDoneLogs,
      enabledWorkspaceList: true,
      enabledLinuxExec: true,
    }),
    null
  );

  // Single combined shell command (`uname -a && ls -la`) also satisfies both steps
  const combinedLogs = [
    {
      name: 'linux_exec',
      ok: true,
      args: { command: 'uname -a && ls -la' },
      output: 'Linux localhost 4.19.0-gvisor\nCHARTER.md',
    },
  ];
  assert.deepEqual(
    resolveRoundAllowedToolNames({
      allAllowedToolNames: allTools,
      userPrompt,
      executedLogs: combinedLogs,
      publishedArtifactCount: 0,
      taskStepCount: 0,
    }),
    []
  );
});

test('isTruncatedLoopFragment catches ellipsis/colon stubs and buildDeterministicToolFallbackSummary formats executed outputs', async () => {
  const { isTruncatedLoopFragment, buildDeterministicToolFallbackSummary } = await import('./chatRuntimeLogic');

  assert.equal(isTruncatedLoopFragment('The Linux version is: 4.19.0-...'), true);
  assert.equal(isTruncatedLoopFragment('Here are the files:'), true);
  assert.equal(isTruncatedLoopFragment('The file `src/engine/30'), true);
  assert.equal(
    isTruncatedLoopFragment('Linux localhost 4.19.0-gvisor x86_64 GNU/Linux. Workspace contains 10 files.'),
    false
  );

  const summary = buildDeterministicToolFallbackSummary({
    executedLogs: [
      {
        name: 'linux_exec',
        ok: true,
        args: { command: 'uname -a' },
        output: 'Linux localhost 4.19.0-gvisor #1 SMP x86_64 GNU/Linux',
      },
      {
        name: 'workspace_list',
        ok: true,
        args: {},
        output: 'CHARTER.md (42 lines)\nsrc/engine/hopf_s3_q30.ts (120 lines)',
      },
    ],
    publishedArtifactNames: [],
  });
  assert.ok(summary.includes('`uname -a`'));
  assert.ok(summary.includes('Linux localhost 4.19.0-gvisor'));
  assert.ok(summary.includes('Workspace files (2)'));
  assert.ok(summary.includes('CHARTER.md (42 lines)'));
  assert.ok(summary.includes('src/engine/hopf_s3_q30.ts (120 lines)'));
});

test('buildLocalDynamicContextLines skips duplicate 6-file preview when user asks to list workspace files', async () => {
  const { buildLocalDynamicContextLines } = await import('./agentToolHarness');

  const lines = buildLocalDynamicContextLines({
    text: 'Run uname -a and list files in the Linux workspace.',
    mode: 'agent',
    wantsCodeContext: true,
    projectRulesContext: 'Rule: Follow UOR-R4 invariants strictly across all modules.',
    activeSkillsContext: 'Skill: Hopf S3 review guidelines for ternary shaders.',
    activeMcpTools: [],
    localFolderName: null,
    activeGithubRepo: null,
    filePaths: [
      'CHARTER.md',
      'src/engine/hopf_s3_q30.ts',
      'src/engine/ternary_core.ts',
      'src/engine/d11_integer_serve.ts',
    ],
    attachedCount: 0,
    attachedSnippet: '',
  });

  assert.equal(lines.some((l) => l.startsWith('Workspace files:')), false);
  assert.equal(lines.some((l) => l.includes('Skill:')), false);
});

test('resolveMandatoryToolPrefix grounds Round-0 explicit file/shell/search actions while leaving open-ended and tutorial prompts unconstrained', async () => {
  const { resolveMandatoryToolPrefix } = await import('./chatRuntimeLogic');
  const allTools = ['workspace_read', 'workspace_list', 'workspace_grep', 'linux_exec', 'task_plan', 'artifact_write'];
  const filePaths = ['CHARTER.md', 'src/engine/hopf_s3_q30.ts', 'src/engine/ternary_core.ts'];

  // Explicit file read + checklist -> grounded to exact workspace_read path on Round 0
  assert.equal(
    resolveMandatoryToolPrefix({
      roundAllowedTools: allTools,
      userPrompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
      executedLogs: [],
      publishedArtifactCount: 0,
      taskStepCount: 0,
      filePaths,
    }),
    '<tool_call>\n{"name": "workspace_read", "arguments": {"path": "src/engine/hopf_s3_q30.ts"'
  );

  // Explicit shell command -> grounded to linux_exec on Round 0
  assert.equal(
    resolveMandatoryToolPrefix({
      roundAllowedTools: allTools,
      userPrompt: 'Run uname -a and list files in the Linux workspace.',
      executedLogs: [],
      publishedArtifactCount: 0,
      taskStepCount: 0,
      filePaths,
    }),
    '<tool_call>\n{"name": "linux_exec", "arguments": {"command": "uname -a"'
  );

  // Explicit workspace search -> grounded to workspace_grep on Round 0
  assert.equal(
    resolveMandatoryToolPrefix({
      roundAllowedTools: allTools,
      userPrompt: 'Search workspace for Hopf and write a walkthrough artifact.',
      executedLogs: [],
      publishedArtifactCount: 0,
      taskStepCount: 0,
      filePaths,
    }),
    '<tool_call>\n{"name": "workspace_grep", "arguments": {"query": "'
  );

  // Open-ended coding and tutorial questions stay 100% unconstrained
  assert.equal(
    resolveMandatoryToolPrefix({
      roundAllowedTools: allTools,
      userPrompt: 'Write a bubble sort in Python and explain its time complexity.',
      executedLogs: [],
      publishedArtifactCount: 0,
      taskStepCount: 0,
      filePaths,
    }),
    undefined
  );
  assert.equal(
    resolveMandatoryToolPrefix({
      roundAllowedTools: allTools,
      userPrompt: 'How do I run uname -a in Linux?',
      executedLogs: [],
      publishedArtifactCount: 0,
      taskStepCount: 0,
      filePaths,
    }),
    undefined
  );
});

