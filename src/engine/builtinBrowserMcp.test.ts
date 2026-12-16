import assert from 'node:assert/strict';
import test from 'node:test';
import {
  getBuiltinBrowserMcpTools,
  invokeBuiltinBrowserMcpTool,
  isBuiltinBrowserMcpUrl,
  resetMemoryGraph,
} from './builtinBrowserMcp.ts';

test('isBuiltinBrowserMcpUrl and tool discovery work for all 4 built-in servers', () => {
  assert.equal(isBuiltinBrowserMcpUrl('browser://mcp/memory'), true);
  assert.equal(isBuiltinBrowserMcpUrl('http://127.0.0.1:8787'), false);
  assert.ok(getBuiltinBrowserMcpTools('browser://mcp/memory').length >= 5);
  assert.ok(getBuiltinBrowserMcpTools('browser://mcp/sequential-thinking').length >= 2);
  assert.ok(getBuiltinBrowserMcpTools('browser://mcp/github').length >= 5);
  assert.ok(getBuiltinBrowserMcpTools('browser://mcp/open-research').length >= 3);
});

test('memory MCP creates entities, relations, and searches them accurately', async () => {
  resetMemoryGraph();
  const cRes = await invokeBuiltinBrowserMcpTool('browser://mcp/memory', 'memory_create_entities', {
    entities: [
      { name: 'V11-E', entityType: 'experiment', observations: ['Cubic write gate run'] },
      { name: 'Hopf-600-cell', entityType: 'geometry', observations: ['120 vertices in 2I'] },
    ],
  });
  assert.equal(cRes.ok, true);

  const rRes = await invokeBuiltinBrowserMcpTool('browser://mcp/memory', 'memory_create_relations', {
    relations: [{ from: 'V11-E', to: 'Hopf-600-cell', relationType: 'uses_geometry' }],
  });
  assert.equal(rRes.ok, true);

  const sRes = await invokeBuiltinBrowserMcpTool('browser://mcp/memory', 'memory_search_nodes', {
    query: 'cubic',
  });
  assert.equal(sRes.ok, true);
  const data = sRes.data as { entities: Array<{ name: string }>; relations: Array<{ from: string }> };
  assert.equal(data.entities.length, 1);
  assert.equal(data.entities[0].name, 'V11-E');
  assert.equal(data.relations.length, 1);
});

test('sequential-thinking MCP records steps, branches, and resets cleanly', async () => {
  await invokeBuiltinBrowserMcpTool('browser://mcp/sequential-thinking', 'sequentialthinking_reset', {});
  const step1 = await invokeBuiltinBrowserMcpTool('browser://mcp/sequential-thinking', 'sequentialthinking', {
    thought: 'Diagnose recall decay vs overwrite.',
    thoughtNumber: 1,
    totalThoughts: 2,
    nextThoughtNeeded: true,
    branchId: 'root-cause',
  });
  assert.equal(step1.ok, true);
  const summary = step1.data as { thoughtHistoryLength: number; branches: string[] };
  assert.equal(summary.thoughtHistoryLength, 1);
  assert.deepEqual(summary.branches, ['root-cause']);
});

test('open-research MCP queries web_search and raw GitHub files without API keys', async () => {
  const mockFetch: typeof fetch = async (input) => {
    const url = String(input);
    if (url.includes('raw.githubusercontent.com/Casey-allard/R4/main/README.md')) {
      return new Response('# UOR-R4 README', { status: 200 });
    }
    if (url.includes('en.wikipedia.org/api/rest_v1/page/summary')) {
      return new Response(JSON.stringify({ title: 'E8 (mathematics)', extract: 'Lie group E8' }), {
        status: 200,
      });
    }
    return new Response(JSON.stringify({ query: { search: [] }, hits: [], items: [] }), { status: 200 });
  };

  const rawRes = await invokeBuiltinBrowserMcpTool(
    'browser://mcp/open-research',
    'fetch_github_raw',
    { repo: 'Casey-allard/R4', path: 'README.md', branch: 'main' },
    { fetchImpl: mockFetch },
  );
  assert.equal(rawRes.ok, true);
  assert.equal(rawRes.contentText, '# UOR-R4 README');

  const wikiRes = await invokeBuiltinBrowserMcpTool(
    'browser://mcp/open-research',
    'wikipedia_summary',
    { title: 'E8' },
    { fetchImpl: mockFetch },
  );
  assert.equal(wikiRes.ok, true);
  assert.ok(wikiRes.contentText.includes('Lie group E8'));
});
