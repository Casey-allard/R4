import assert from 'node:assert/strict';
import test from 'node:test';
import { executeBrowserOpenAiRequest, type BrowserOpenAiExecutorDeps } from './browserOpenAiGateway.ts';

function createMockDeps(): BrowserOpenAiExecutorDeps {
  return {
    getModels: () => [
      { id: 'qwen2.5-1.5b-webgpu', owned_by: 'uor-r4-studio' },
      { id: 'uor-r4-d11', owned_by: 'uor-r4-studio' },
    ],
    generateText: async ({ model, messages, onToken }) => {
      const last = messages[messages.length - 1]?.content || '';
      const words = [`[${model}]`, 'Echo:', last];
      if (onToken) {
        for (const w of words) onToken(`${w} `);
      }
      return { text: words.join(' '), model };
    },
  };
}

test('GET /v1/models and /api/v1/models return active Studio models', async () => {
  const res = await executeBrowserOpenAiRequest(
    { method: 'GET', path: '/api/v1/models' },
    createMockDeps(),
  );
  assert.equal(res.status, 200);
  const body = res.body as { object: string; data: Array<{ id: string }> };
  assert.equal(body.object, 'list');
  assert.equal(body.data.length, 2);
  assert.equal(body.data[0].id, 'qwen2.5-1.5b-webgpu');
});

test('POST /v1/chat/completions handles both JSON and streaming SSE', async () => {
  const deps = createMockDeps();
  const jsonRes = await executeBrowserOpenAiRequest(
    {
      method: 'POST',
      path: '/v1/chat/completions',
      body: {
        model: 'uor-r4-d11',
        messages: [{ role: 'user', content: 'Explain S3 Hopf' }],
      },
    },
    deps,
  );
  assert.equal(jsonRes.status, 200);
  const jsonBody = jsonRes.body as {
    object: string;
    choices: Array<{ message: { role: string; content: string } }>;
  };
  assert.equal(jsonBody.object, 'chat.completion');
  assert.equal(jsonBody.choices[0].message.role, 'assistant');
  assert.ok(jsonBody.choices[0].message.content.includes('Explain S3 Hopf'));

  const chunks: string[] = [];
  const sseRes = await executeBrowserOpenAiRequest(
    {
      method: 'POST',
      path: '/v1/chat/completions',
      body: {
        model: 'qwen2.5-1.5b-webgpu',
        stream: true,
        messages: [{ role: 'user', content: 'Stream test' }],
      },
    },
    deps,
    { onSseChunk: (c) => chunks.push(c) },
  );
  assert.equal(sseRes.status, 200);
  assert.equal(sseRes.isStream, true);
  assert.ok(chunks.some((c) => c.includes('chat.completion.chunk')));
  assert.equal(chunks[chunks.length - 1], 'data: [DONE]\n\n');
});

test('POST /v1/responses returns standard OpenAI responses payload', async () => {
  const res = await executeBrowserOpenAiRequest(
    {
      method: 'POST',
      path: '/v1/responses',
      body: {
        model: 'qwen2.5-1.5b-webgpu',
        input: 'Summarize E8 shell quantization',
      },
    },
    createMockDeps(),
  );
  assert.equal(res.status, 200);
  const payload = res.body as { object: string; output_text: string };
  assert.equal(payload.object, 'response');
  assert.ok(payload.output_text.includes('Summarize E8 shell quantization'));
});
