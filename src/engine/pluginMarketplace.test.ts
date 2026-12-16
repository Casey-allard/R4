import assert from 'node:assert/strict';
import test from 'node:test';
import {
  connectAndListMcpTools,
  createCustomSkill,
  createMcpServerConfig,
  createSkillFromCatalog,
  exportPluginBundleJson,
  formatActiveSkillsForContext,
  getActiveMcpTools,
  invokeMcpTool,
  makeMcpQualifiedToolName,
  MARKETPLACE_CATALOG,
  parseMcpQualifiedToolName,
  parseMcpRpcResponseText,
  parsePluginBundleJson,
} from './pluginMarketplace.ts';

test('qualified MCP tool naming round-trips cleanly', () => {
  const q = makeMcpQualifiedToolName('srv_github_1', 'list-issues');
  assert.equal(q, 'mcp__srv_github_1__list_issues');
  const parsed = parseMcpQualifiedToolName(q);
  assert.deepEqual(parsed, { serverSlug: 'srv_github_1', toolName: 'list_issues' });
  assert.equal(parseMcpQualifiedToolName('read_file'), null);
});

test('formatActiveSkillsForContext formats only enabled skills within compact budget', () => {
  const catalogSkill = createSkillFromCatalog(MARKETPLACE_CATALOG[0]);
  const disabledSkill = { ...createCustomSkill({ name: 'Hidden', description: 'd', instructions: 'secret' }), enabled: false };
  const ctx = formatActiveSkillsForContext([catalogSkill, disabledSkill], 320);
  assert.ok(ctx.startsWith('[Active Skills]'));
  assert.ok(ctx.includes(catalogSkill.name));
  assert.ok(!ctx.includes('Hidden'));
  assert.ok(ctx.length <= 360);
});

test('connectAndListMcpTools + invokeMcpTool execute real JSON-RPC 2.0 calls (JSON & SSE)', async () => {
  const srv = createMcpServerConfig({
    id: 'local_docs',
    name: 'Local Docs',
    endpointUrl: 'http://127.0.0.1:8787/mcp',
  });

  const mockFetch = (async (_url: string | URL | Request, init?: RequestInit) => {
    const body = JSON.parse(String(init?.body ?? '{}')) as { method: string; params?: Record<string, unknown> };
    if (body.method === 'initialize') {
      return new Response(
        JSON.stringify({ jsonrpc: '2.0', id: 1, result: { protocolVersion: '2025-03-26' } }),
        { status: 200, headers: { 'Mcp-Session-Id': 'sess-42' } }
      );
    }
    if (body.method === 'tools/list') {
      // Simulate Streamable-HTTP SSE response!
      const sse = `event: message\ndata: ${JSON.stringify({
        jsonrpc: '2.0',
        id: 2,
        result: {
          tools: [
            {
              name: 'search_docs',
              description: 'Search local docs',
              inputSchema: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] },
            },
          ],
        },
      })}\n\n`;
      return new Response(sse, { status: 200 });
    }
    if (body.method === 'tools/call') {
      return new Response(
        JSON.stringify({
          jsonrpc: '2.0',
          id: 3,
          result: { content: [{ type: 'text', text: `Matched: ${String((body.params?.arguments as Record<string, unknown>)?.query)}` }] },
        }),
        { status: 200 }
      );
    }
    return new Response('{}', { status: 404 });
  }) as unknown as typeof fetch;

  const tools = await connectAndListMcpTools(srv, mockFetch);
  assert.equal(tools.length, 1);
  assert.equal(tools[0].qualifiedName, 'mcp__local_docs__search_docs');

  const active = getActiveMcpTools([{ ...srv, tools, status: 'connected' }]);
  assert.equal(active.length, 1);

  const callRes = await invokeMcpTool(srv, 'search_docs', { query: 'hopf' }, mockFetch);
  assert.equal(callRes.ok, true);
  assert.equal(callRes.output, 'Matched: hopf');
});

test('parseMcpRpcResponseText + bundle export/import round-trip cleanly', () => {
  const parsed = parseMcpRpcResponseText('data: {"jsonrpc":"2.0","result":{"ok":true}}\n');
  assert.deepEqual(parsed.result, { ok: true });

  const s1 = createCustomSkill({ name: 'Fast Lint', description: 'Check syntax', instructions: 'Run lint checks.' });
  const m1 = createMcpServerConfig({ name: 'Local DB', endpointUrl: 'http://127.0.0.1:8789/mcp' });
  const json = exportPluginBundleJson([s1], [m1]);
  const imported = parsePluginBundleJson(json);
  assert.equal(imported.skills.length, 1);
  assert.equal(imported.skills[0].name, 'Fast Lint');
  assert.equal(imported.mcpServers.length, 1);
  assert.equal(imported.mcpServers[0].endpointUrl, 'http://127.0.0.1:8789/mcp');
});

test('browser://mcp/* servers connect and invoke tools natively without fetch', async () => {
  const srv = createMcpServerConfig({
    id: 'builtin_seq',
    name: 'Sequential Thinking',
    endpointUrl: 'browser://mcp/sequential-thinking',
  });
  const tools = await connectAndListMcpTools(srv);
  assert.ok(tools.some((t) => t.name === 'sequentialthinking'));

  const res = await invokeMcpTool(srv, 'sequentialthinking', {
    thought: 'Verify built-in dispatch',
    thoughtNumber: 1,
    totalThoughts: 1,
    nextThoughtNeeded: false,
  });
  assert.equal(res.ok, true);
  assert.ok(res.output.includes('"thoughtHistoryLength": 1'));
});
