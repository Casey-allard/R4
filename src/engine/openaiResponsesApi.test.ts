import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildResponsesApiPayload,
  createResponsesStreamFormatter,
  normalizeChatCompletionsRequest,
  normalizeResponsesApiRequest,
  shouldRouteToBrowserBridge,
} from './openaiResponsesApi';

test('normalizeResponsesApiRequest handles plain string input and instructions', () => {
  const res = normalizeResponsesApiRequest({
    model: 'uor-r4/Qwen2.5-1.5B-Instruct',
    instructions: 'Be concise.',
    input: 'What is the capital of France?',
    max_output_tokens: 128,
    stream: true,
  });

  assert.equal(res.ok, true);
  if (!res.ok) return;
  assert.equal(res.value.requestedModel, 'uor-r4/Qwen2.5-1.5B-Instruct');
  assert.equal(res.value.maxTokens, 128);
  assert.equal(res.value.wantStream, true);
  assert.equal(res.value.lastUserPrompt, 'What is the capital of France?');
  assert.deepEqual(res.value.turns, [
    { role: 'system', content: 'Be concise.' },
    { role: 'user', content: 'What is the capital of France?' },
  ]);
});

test('normalizeResponsesApiRequest handles message arrays with developer role, input_text parts, and function_call_output', () => {
  const res = normalizeResponsesApiRequest({
    model: 'Qwen2.5-1.5B-Instruct',
    input: [
      {
        type: 'message',
        role: 'developer',
        content: [{ type: 'input_text', text: 'Follow strict JSON.' }],
      },
      {
        type: 'message',
        role: 'user',
        content: [
          { type: 'input_text', text: 'Line 1' },
          { type: 'input_text', text: 'Line 2' },
        ],
      },
      {
        type: 'function_call_output',
        call_id: 'call_42',
        output: '{"ok":true}',
      },
    ],
  });

  assert.equal(res.ok, true);
  if (!res.ok) return;
  assert.equal(res.value.turns.length, 3);
  assert.equal(res.value.turns[0].role, 'system');
  assert.equal(res.value.turns[0].content, 'Follow strict JSON.');
  assert.equal(res.value.turns[1].content, 'Line 1\nLine 2');
  assert.equal(res.value.turns[2].content, '[tool_result:call_42] {"ok":true}');
  assert.equal(res.value.lastUserPrompt, '[tool_result:call_42] {"ok":true}');
});

test('normalizeResponsesApiRequest accepts large agent-harness system prompts and extra Responses API item shapes', () => {
  const bigSystemPrompt = 'SYSTEM_RULES\n' + 'x'.repeat(35000) + '\nEND_RULES';
  const res = normalizeResponsesApiRequest({
    model: 'uor-r4/Qwen2.5-1.5B-Instruct',
    instructions: bigSystemPrompt,
    input: [
      { type: 'reasoning', id: 'rs_1', summary: [] },
      { type: 'local_shell_call', id: 'sh_1' },
      { type: 'message', role: 'developer', content: bigSystemPrompt },
      { type: 'message', role: 'assistant', content: null },
      {
        type: 'message',
        role: 'user',
        content: [
          { type: 'input_file', filename: 'context.md' },
          { type: 'input_text', text: 'yo dude' },
        ],
      },
    ],
  });

  assert.equal(res.ok, true);
  if (!res.ok) return;
  assert.equal(res.value.lastUserPrompt, 'yo dude');
  assert.ok(res.value.turns[0].content.includes('[truncated '));
  assert.ok(res.value.turns[0].content.length <= 2100);
  assert.ok(res.value.turns[0].content.startsWith('SYSTEM_RULES'));
  assert.ok(res.value.turns[0].content.endsWith('END_RULES'));
  assert.equal(res.value.turns[res.value.turns.length - 1].content, 'yo dude');
});

test('normalizeResponsesApiRequest rejects missing or absurdly oversized input', () => {
  const missing = normalizeResponsesApiRequest({ model: 'qwen' });
  assert.equal(missing.ok, false);

  const oversized = normalizeResponsesApiRequest({
    input: 'a'.repeat(512001),
  });
  assert.equal(oversized.ok, false);
});

test('normalizeChatCompletionsRequest accepts developer role and array content parts', () => {
  const res = normalizeChatCompletionsRequest({
    model: 'Qwen2.5-1.5B-Instruct',
    max_completion_tokens: 512,
    messages: [
      { role: 'developer', content: 'You are a helpful engine.' },
      { role: 'user', content: [{ type: 'text', text: 'Explain Hopf fibration.' }] },
    ],
  });

  assert.equal(res.ok, true);
  if (!res.ok) return;
  assert.equal(res.value.turns[0].role, 'system');
  assert.equal(res.value.turns[1].content, 'Explain Hopf fibration.');
  assert.equal(res.value.maxTokens, 512);
});

test('shouldRouteToBrowserBridge routes external slugs to live model unless hopf-local is explicitly requested', () => {
  assert.equal(shouldRouteToBrowserBridge(null, 'Qwen2.5-1.5B-Instruct'), false);
  assert.equal(shouldRouteToBrowserBridge('Qwen/Qwen2.5-1.5B-Instruct', ''), true);
  assert.equal(shouldRouteToBrowserBridge('Qwen/Qwen2.5-1.5B-Instruct', 'Qwen2.5-1.5B-Instruct'), true);
  assert.equal(
    shouldRouteToBrowserBridge('Qwen/Qwen2.5-1.5B-Instruct', 'uor-r4/Qwen2.5-1.5B-Instruct'),
    true
  );
  assert.equal(shouldRouteToBrowserBridge('Qwen/Qwen2.5-1.5B-Instruct', 'uor-r4-hopf-local'), false);
  assert.equal(
    shouldRouteToBrowserBridge('Qwen/Qwen2.5-1.5B-Instruct', 'uor-r4/uor-r4-hopf-local'),
    false
  );
});

test('buildResponsesApiPayload and createResponsesStreamFormatter emit spec-compliant OpenAI Responses events', () => {
  const audit = {
    trace_id: 'trace_123',
    root_kappa: 'kappa_abc',
    duration_us: 420,
    cl06_frame: 7,
    radial_shell: 3,
    zero_floats: true as const,
    zero_matmul: true as const,
    zero_softmax: true as const,
  };
  const usage = { input_tokens: 10, output_tokens: 5, total_tokens: 15 };

  const payload = buildResponsesApiPayload({
    responseId: 'resp_uor_1',
    messageId: 'msg_uor_1',
    createdAt: 1700000000,
    model: 'Qwen/Qwen2.5-1.5B-Instruct',
    status: 'completed',
    text: 'Paris',
    usage,
    uorAudit: audit,
  });

  assert.equal(payload.object, 'response');
  assert.equal(payload.status, 'completed');
  assert.equal(payload.output_text, 'Paris');
  assert.equal(payload.output[0].content[0].type, 'output_text');
  assert.equal(payload.output[0].content[0].text, 'Paris');
  assert.deepEqual(payload.usage, usage);

  const formatter = createResponsesStreamFormatter({
    responseId: 'resp_uor_1',
    messageId: 'msg_uor_1',
    createdAt: 1700000000,
    model: 'Qwen/Qwen2.5-1.5B-Instruct',
  });

  const frames = [
    ...formatter.prelude,
    formatter.formatDelta('Par'),
    formatter.formatDelta('is'),
    ...formatter.formatDone({ fullText: 'Paris', usage, uorAudit: audit }),
  ];

  const eventNames = frames.map((f) => {
    const match = f.match(/^event: ([^\n]+)\ndata: (.+)\n\n$/);
    assert.ok(match, `Malformed SSE frame: ${f}`);
    const parsed = JSON.parse(match[2]) as { type: string; sequence_number: number };
    assert.equal(parsed.type, match[1]);
    return match[1];
  });

  assert.deepEqual(eventNames, [
    'response.created',
    'response.in_progress',
    'response.output_item.added',
    'response.content_part.added',
    'response.output_text.delta',
    'response.output_text.delta',
    'response.output_text.done',
    'response.content_part.done',
    'response.output_item.done',
    'response.completed',
  ]);
});
