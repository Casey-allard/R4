/**
 * Plugins, Skills & MCP (Model Context Protocol) Marketplace Engine
 *
 * Provides Antigravity-style extensibility right inside the browser Studio:
 *   - Curated Marketplace of Skills & MCP Server templates
 *   - Real JSON-RPC 2.0 MCP Streamable-HTTP / HTTP client (`initialize`, `tools/list`, `tools/call`)
 *   - LocalStorage persistence for installed skills & configured MCP servers
 *   - Compact `[Active Skills]` dynamic context formatter (keeps static KV prefix 100% cacheable!)
 *   - JSON bundle export/import for sharing plugin sets across workstations
 */

import {
  getBuiltinBrowserMcpTools,
  invokeBuiltinBrowserMcpTool,
  isBuiltinBrowserMcpUrl,
} from './builtinBrowserMcp.ts';

export type PluginCategory = 'coding' | 'research' | 'devops' | 'data' | 'security' | 'custom';

export interface SkillAddon {
  readonly id: string;
  readonly name: string;
  readonly description: string;
  readonly category: PluginCategory;
  readonly version: string;
  readonly author: string;
  readonly instructions: string;
  readonly enabled: boolean;
  readonly builtInCatalogId?: string;
}

export interface McpToolDefinition {
  readonly serverId: string;
  readonly serverName: string;
  readonly name: string;
  readonly qualifiedName: string;
  readonly description: string;
  readonly inputSchema: Record<string, unknown>;
}

export interface McpServerConfig {
  readonly id: string;
  readonly name: string;
  readonly endpointUrl: string;
  readonly description: string;
  readonly category: PluginCategory;
  readonly enabled: boolean;
  readonly headers?: Readonly<Record<string, string>>;
  readonly tools: readonly McpToolDefinition[];
  readonly lastSyncedAt?: string;
  readonly status: 'idle' | 'connected' | 'error';
  readonly lastError?: string;
}

export interface MarketplaceCatalogItem {
  readonly id: string;
  readonly kind: 'skill' | 'mcp';
  readonly name: string;
  readonly description: string;
  readonly category: PluginCategory;
  readonly version: string;
  readonly author: string;
  readonly defaultInstructions?: string;
  readonly defaultEndpointUrl?: string;
  readonly tags: readonly string[];
}

export const STORAGE_SKILLS_KEY = 'uor-r4-installed-skills-v1';
export const STORAGE_MCP_SERVERS_KEY = 'uor-r4-mcp-servers-v1';

export const MARKETPLACE_CATALOG: readonly MarketplaceCatalogItem[] = [
  {
    id: 'skill-code-reviewer',
    kind: 'skill',
    name: 'Senior Code Reviewer',
    description: 'Audits diffs for edge cases, race conditions, security flaws, and minimal clean patches.',
    category: 'coding',
    version: '1.2.0',
    author: 'UOR-R4 Core',
    defaultInstructions:
      'Review code for correctness, edge cases, race conditions, and security issues. Cite exact line numbers and propose minimal fixes.',
    tags: ['review', 'diff', 'quality'],
  },
  {
    id: 'skill-test-architect',
    kind: 'skill',
    name: 'Test-Driven Architect',
    description: 'Guides the model to write isolated unit tests first and verify edge cases cleanly.',
    category: 'coding',
    version: '1.1.0',
    author: 'UOR-R4 Core',
    defaultInstructions:
      'Extract pure logic into testable modules. Write targeted unit tests covering happy paths, boundaries, and error cases before finalizing changes.',
    tags: ['testing', 'tdd', 'reliability'],
  },
  {
    id: 'skill-security-auditor',
    kind: 'skill',
    name: 'AppSec Auditor',
    description: 'Checks for injection vectors, unsafe URLs, secret leaks, and missing input validation.',
    category: 'security',
    version: '1.0.4',
    author: 'UOR-R4 Core',
    defaultInstructions:
      'Audit all inputs, file paths, shell commands, and network requests for injection, path traversal, or secret exposure. Suggest parameterized or allowlisted fixes.',
    tags: ['security', 'owasp', 'audit'],
  },
  {
    id: 'skill-webgpu-optimizer',
    kind: 'skill',
    name: 'WebGPU & WGSL Optimizer',
    description: 'Specializes in workgroup shared memory, coalesced reads, FP16 packing, and zero-copy GPU passes.',
    category: 'coding',
    version: '1.3.0',
    author: 'UOR-R4 Core',
    defaultInstructions:
      'Optimize WGSL compute kernels for memory bandwidth: pack FP16 via pack2x16float, keep workgroup storage under 16 KB, and minimize GPU-to-CPU mapAsync transfers.',
    tags: ['webgpu', 'wgsl', 'performance'],
  },
  {
    id: 'skill-doc-synthesizer',
    kind: 'skill',
    name: 'Technical Doc & RFC Writer',
    description: 'Produces crisp architecture docs, migration guides, and executive summaries from code.',
    category: 'research',
    version: '1.0.2',
    author: 'UOR-R4 Core',
    defaultInstructions:
      'Structure documentation with a 2-sentence TL;DR, architecture invariants, concrete usage examples, and explicit failure modes.',
    tags: ['docs', 'rfc', 'writing'],
  },
  {
    id: 'skill-sql-data-analyst',
    kind: 'skill',
    name: 'Data & SQL Analyst',
    description: 'Designs clean schemas, safe parameterized SQL queries, and concise data summaries.',
    category: 'data',
    version: '1.0.1',
    author: 'UOR-R4 Core',
    defaultInstructions:
      'Prefer indexed, parameterized SQL queries, explicit column lists, and clear summary metrics with units when analyzing datasets.',
    tags: ['sql', 'analytics', 'schema'],
  },
  {
    id: 'skill-systematic-debugger',
    kind: 'skill',
    name: 'Systematic Debugger',
    description: 'Reproduces failures first, inspects root cause variables, and verifies fixes without guesswork.',
    category: 'coding',
    version: '1.0.0',
    author: 'Antigravity',
    defaultInstructions:
      'Always reproduce the failing symptom first, isolate exact root cause from observed files/logs, apply the minimal targeted fix, and run verification before claiming resolution.',
    tags: ['debugging', 'root-cause', 'antigravity'],
  },
  {
    id: 'skill-verification-before-completion',
    kind: 'skill',
    name: 'Verification Before Completion',
    description: 'Requires fresh test, lint, and build outputs after final edits before declaring any task done.',
    category: 'coding',
    version: '1.0.0',
    author: 'Antigravity',
    defaultInstructions:
      'Never report tests or builds as passing from memory; execute the exact verification command after the final edit and cite only observed counts and outputs.',
    tags: ['verification', 'testing', 'antigravity'],
  },
  {
    id: 'mcp-builtin-memory',
    kind: 'mcp',
    name: 'Memory Graph MCP',
    description: 'Built-in browser persistent Knowledge Graph (entities, observations, relations) with zero external server.',
    category: 'research',
    version: '1.0.0',
    author: 'Antigravity Built-in',
    defaultEndpointUrl: 'browser://mcp/memory',
    tags: ['mcp', 'memory', 'graph', 'builtin'],
  },
  {
    id: 'mcp-builtin-sequential-thinking',
    kind: 'mcp',
    name: 'Sequential Thinking MCP',
    description: 'Built-in structured multi-step, branching, and revision reasoning trace server in browser memory.',
    category: 'coding',
    version: '1.0.0',
    author: 'Antigravity Built-in',
    defaultEndpointUrl: 'browser://mcp/sequential-thinking',
    tags: ['mcp', 'thinking', 'reasoning', 'builtin'],
  },
  {
    id: 'mcp-builtin-github',
    kind: 'mcp',
    name: 'GitHub Issues & PRs MCP (CORS)',
    description: 'Built-in pure-browser GitHub REST MCP for listing/creating issues, PRs, and comments using your GitHub token.',
    category: 'devops',
    version: '1.0.0',
    author: 'Antigravity Built-in',
    defaultEndpointUrl: 'browser://mcp/github',
    tags: ['mcp', 'github', 'pr', 'builtin'],
  },
  {
    id: 'mcp-builtin-open-research',
    kind: 'mcp',
    name: 'Open Research & Docs MCP',
    description: 'Built-in zero-API-key MCP searching Wikipedia, Hacker News, GitHub repos, and raw.githubusercontent.com.',
    category: 'research',
    version: '1.0.0',
    author: 'Antigravity Built-in',
    defaultEndpointUrl: 'browser://mcp/open-research',
    tags: ['mcp', 'search', 'docs', 'builtin'],
  },
  {
    id: 'mcp-local-filesystem',
    kind: 'mcp',
    name: 'Local Filesystem MCP',
    description: 'Connect a local Streamable-HTTP MCP filesystem bridge on localhost for extended host access.',
    category: 'devops',
    version: '2025.03',
    author: 'MCP Standard',
    defaultEndpointUrl: 'http://127.0.0.1:8787/mcp',
    tags: ['mcp', 'files', 'local'],
  },
  {
    id: 'mcp-github-bridge',
    kind: 'mcp',
    name: 'GitHub Issues & PRs MCP',
    description: 'Connect a local or self-hosted GitHub MCP server to inspect issues, PR diffs, and workflows.',
    category: 'devops',
    version: '2025.03',
    author: 'MCP Standard',
    defaultEndpointUrl: 'http://127.0.0.1:8788/mcp',
    tags: ['mcp', 'github', 'pr'],
  },
  {
    id: 'mcp-postgres-query',
    kind: 'mcp',
    name: 'PostgreSQL / SQLite MCP',
    description: 'Query local databases through an MCP JSON-RPC HTTP endpoint with read-only schema introspection.',
    category: 'data',
    version: '2025.03',
    author: 'MCP Standard',
    defaultEndpointUrl: 'http://127.0.0.1:8789/mcp',
    tags: ['mcp', 'postgres', 'database'],
  },
  {
    id: 'mcp-web-search',
    kind: 'mcp',
    name: 'Web Search & Fetch MCP',
    description: 'Connect a local SearXNG / Brave / Tavily MCP server for live web research tools.',
    category: 'research',
    version: '2025.03',
    author: 'MCP Standard',
    defaultEndpointUrl: 'http://127.0.0.1:8790/mcp',
    tags: ['mcp', 'search', 'web'],
  },
];

function sanitizeSlug(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 32) || 'server';
}

export function makeMcpQualifiedToolName(serverId: string, toolName: string): string {
  const sSlug = sanitizeSlug(serverId);
  const tSlug = sanitizeSlug(toolName);
  return `mcp__${sSlug}__${tSlug}`;
}

export function parseMcpQualifiedToolName(
  qualifiedName: string
): { readonly serverSlug: string; readonly toolName: string } | null {
  if (!qualifiedName.startsWith('mcp__')) return null;
  const rest = qualifiedName.slice(5);
  const sep = rest.indexOf('__');
  if (sep <= 0 || sep + 2 >= rest.length) return null;
  return {
    serverSlug: rest.slice(0, sep),
    toolName: rest.slice(sep + 2),
  };
}

export function createSkillFromCatalog(item: MarketplaceCatalogItem): SkillAddon {
  return {
    id: item.id,
    name: item.name,
    description: item.description,
    category: item.category,
    version: item.version,
    author: item.author,
    instructions: item.defaultInstructions ?? item.description,
    enabled: true,
    builtInCatalogId: item.id,
  };
}

export function createCustomSkill(params: {
  name: string;
  description: string;
  instructions: string;
  category?: PluginCategory;
}): SkillAddon {
  const cleanName = params.name.trim().slice(0, 60) || 'Custom Skill';
  return {
    id: `skill-custom-${sanitizeSlug(cleanName)}-${Date.now().toString(36)}`,
    name: cleanName,
    description: params.description.trim().slice(0, 200) || 'Custom user skill',
    category: params.category ?? 'custom',
    version: '1.0.0',
    author: 'You',
    instructions: params.instructions.trim().slice(0, 1500),
    enabled: true,
  };
}

export function createMcpServerConfig(params: {
  id?: string;
  name: string;
  endpointUrl: string;
  description?: string;
  category?: PluginCategory;
  headers?: Record<string, string>;
}): McpServerConfig {
  const cleanName = params.name.trim().slice(0, 60) || 'MCP Server';
  const cleanUrl = params.endpointUrl.trim().replace(/\/+$/, '');
  const id = params.id ?? `srv_${sanitizeSlug(cleanName)}_${Date.now().toString(36).slice(-4)}`;
  return {
    id,
    name: cleanName,
    endpointUrl: cleanUrl,
    description: params.description?.trim().slice(0, 200) || 'JSON-RPC 2.0 MCP HTTP server',
    category: params.category ?? 'custom',
    enabled: true,
    headers: params.headers,
    tools: [],
    status: 'idle',
  };
}

function createDefaultSeedSkills(): SkillAddon[] {
  const starterIds = ['skill-systematic-debugger', 'skill-verification-before-completion'];
  return MARKETPLACE_CATALOG.filter((item) => starterIds.includes(item.id)).map((item) =>
    createSkillFromCatalog(item),
  );
}

function createDefaultSeedMcpServers(): McpServerConfig[] {
  const seeds = [
    {
      id: 'srv_builtin_memory',
      name: 'Memory Graph MCP',
      endpointUrl: 'browser://mcp/memory',
      description: 'Persistent browser knowledge graph (entities, observations, relations).',
      category: 'research' as PluginCategory,
    },
    {
      id: 'srv_builtin_open_research',
      name: 'Open Research & Docs MCP',
      endpointUrl: 'browser://mcp/open-research',
      description: 'Zero-API-key live search (Wikipedia, Hacker News, GitHub & raw files).',
      category: 'research' as PluginCategory,
    },
  ];
  return seeds.map((s) => {
    const tools = getBuiltinBrowserMcpTools(s.endpointUrl).map((t) => ({
      serverId: s.id,
      serverName: s.name,
      name: t.name,
      qualifiedName: makeMcpQualifiedToolName(s.id, t.name),
      description: t.description,
      inputSchema: t.inputSchema,
    }));
    return {
      ...createMcpServerConfig(s),
      tools,
      status: 'connected' as const,
      lastSyncedAt: new Date().toISOString(),
    };
  });
}

export function loadInstalledSkills(): SkillAddon[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_SKILLS_KEY);
    if (raw === null) {
      const seeded = createDefaultSeedSkills();
      saveInstalledSkills(seeded);
      return seeded;
    }
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((x): x is Record<string, unknown> => Boolean(x && typeof x === 'object'))
      .map((x) => ({
        id: String(x.id ?? ''),
        name: String(x.name ?? 'Skill').slice(0, 60),
        description: String(x.description ?? '').slice(0, 200),
        category: (String(x.category ?? 'custom') as PluginCategory) || 'custom',
        version: String(x.version ?? '1.0.0'),
        author: String(x.author ?? 'Local'),
        instructions: String(x.instructions ?? '').slice(0, 1500),
        enabled: x.enabled !== false,
        builtInCatalogId:
          typeof x.builtInCatalogId === 'string' ? x.builtInCatalogId : undefined,
      }))
      .filter((s) => s.id.length > 0 && s.instructions.length > 0);
  } catch {
    return [];
  }
}

export function saveInstalledSkills(skills: readonly SkillAddon[]): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_SKILLS_KEY, JSON.stringify(skills));
  } catch {
    // Ignore storage errors
  }
}

export function loadMcpServers(): McpServerConfig[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_MCP_SERVERS_KEY);
    if (raw === null) {
      const seeded = createDefaultSeedMcpServers();
      try {
        window.localStorage.setItem(STORAGE_MCP_SERVERS_KEY, JSON.stringify(seeded));
      } catch {
        // ignore storage quota errors
      }
      return seeded;
    }
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((x): x is Record<string, unknown> => Boolean(x && typeof x === 'object'))
      .map((x) => {
        const id = String(x.id ?? '');
        const name = String(x.name ?? 'MCP Server').slice(0, 60);
        const rawTools = Array.isArray(x.tools) ? x.tools : [];
        const tools: McpToolDefinition[] = rawTools
          .filter((t): t is Record<string, unknown> => Boolean(t && typeof t === 'object'))
          .map((t) => {
            const tName = String(t.name ?? '');
            return {
              serverId: id,
              serverName: name,
              name: tName,
              qualifiedName:
                typeof t.qualifiedName === 'string' && t.qualifiedName
                  ? t.qualifiedName
                  : makeMcpQualifiedToolName(id, tName),
              description: String(t.description ?? ''),
              inputSchema:
                t.inputSchema && typeof t.inputSchema === 'object'
                  ? (t.inputSchema as Record<string, unknown>)
                  : { type: 'object', properties: {} },
            };
          })
          .filter((t) => t.name.length > 0);
        return {
          id,
          name,
          endpointUrl: String(x.endpointUrl ?? '').trim(),
          description: String(x.description ?? '').slice(0, 200),
          category: (String(x.category ?? 'custom') as PluginCategory) || 'custom',
          enabled: x.enabled !== false,
          headers:
            x.headers && typeof x.headers === 'object'
              ? (x.headers as Record<string, string>)
              : undefined,
          tools,
          lastSyncedAt: typeof x.lastSyncedAt === 'string' ? x.lastSyncedAt : undefined,
          status: (
            x.status === 'connected' || x.status === 'error' ? x.status : 'idle'
          ) as McpServerConfig['status'],
          lastError: typeof x.lastError === 'string' ? x.lastError : undefined,
        };
      })
      .filter((s) => s.id.length > 0 && s.endpointUrl.length > 0);
  } catch {
    return [];
  }
}

export function saveMcpServers(servers: readonly McpServerConfig[]): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_MCP_SERVERS_KEY, JSON.stringify(servers));
  } catch {
    // Ignore storage errors
  }
}

/**
 * Collect all currently active MCP tools from enabled & synced servers.
 */
export function getActiveMcpTools(servers: readonly McpServerConfig[]): McpToolDefinition[] {
  const out: McpToolDefinition[] = [];
  for (const srv of servers) {
    if (!srv.enabled) continue;
    for (const tool of srv.tools) {
      out.push(tool);
    }
  }
  return out;
}

/**
 * Format enabled skills into a tight dynamic context block (kept outside the static system prompt
 * so KV-cache prefix reuse stays at 100%).
 */
export function formatActiveSkillsForContext(
  skills: readonly SkillAddon[],
  maxChars = 480
): string {
  const enabled = skills.filter((s) => s.enabled && s.instructions.trim().length > 0);
  if (enabled.length === 0) return '';
  const lines: string[] = ['[Active Skills]'];
  let used = lines[0].length;
  for (const s of enabled) {
    const cleanInstr = s.instructions.replace(/\s+/g, ' ').trim();
    const budget = Math.max(40, Math.min(180, maxChars - used - s.name.length - 8));
    if (used + s.name.length + 12 >= maxChars) break;
    const snippet =
      cleanInstr.length > budget ? `${cleanInstr.slice(0, budget - 1)}…` : cleanInstr;
    const line = `- ${s.name}: ${snippet}`;
    lines.push(line);
    used += line.length + 1;
  }
  return lines.length > 1 ? lines.join('\n') : '';
}

/**
 * Parse a JSON-RPC 2.0 response payload that may arrive either as plain `application/json`
 * or as MCP Streamable-HTTP `text/event-stream` (`data: {...}`).
 */
export function parseMcpRpcResponseText(rawText: string): {
  result?: unknown;
  error?: { code?: number; message?: string };
} {
  const trimmed = rawText.trim();
  if (!trimmed) return {};
  if (trimmed.startsWith('{')) {
    return JSON.parse(trimmed) as {
      result?: unknown;
      error?: { code?: number; message?: string };
    };
  }
  // Streamable-HTTP SSE: extract last JSON-RPC data payload
  const lines = trimmed.split(/\r?\n/);
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i].trim();
    if (line.startsWith('data:')) {
      const payload = line.slice(5).trim();
      if (payload && payload !== '[DONE]' && payload.startsWith('{')) {
        return JSON.parse(payload) as {
          result?: unknown;
          error?: { code?: number; message?: string };
        };
      }
    }
  }
  throw new Error('MCP server returned an unrecognized response format');
}

async function sendMcpJsonRpc(
  endpointUrl: string,
  method: string,
  params: Record<string, unknown>,
  headers?: Readonly<Record<string, string>>,
  fetchImpl: typeof fetch = fetch,
  sessionId?: string
): Promise<{
  result?: unknown;
  error?: { code?: number; message?: string };
  sessionId?: string;
}> {
  const reqHeaders: Record<string, string> = {
    'Content-Type': 'application/json',
    Accept: 'application/json, text/event-stream',
    ...(headers ?? {}),
  };
  if (sessionId) {
    reqHeaders['Mcp-Session-Id'] = sessionId;
  }

  const resp = await fetchImpl(endpointUrl, {
    method: 'POST',
    headers: reqHeaders,
    body: JSON.stringify({
      jsonrpc: '2.0',
      id: Date.now(),
      method,
      params,
    }),
  });

  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} ${resp.statusText || 'from MCP server'}`);
  }
  const nextSession = resp.headers?.get?.('Mcp-Session-Id') ?? sessionId;
  const text = await resp.text();
  const parsed = parseMcpRpcResponseText(text);
  if (parsed.error) {
    throw new Error(parsed.error.message || `MCP RPC error (${parsed.error.code ?? -1})`);
  }
  return { result: parsed.result, sessionId: nextSession ?? undefined };
}

/**
 * Connect to a live MCP HTTP / Streamable-HTTP server (`initialize` + `tools/list`)
 * and discover all callable tools it exposes.
 */
export async function connectAndListMcpTools(
  server: McpServerConfig,
  fetchImpl: typeof fetch = fetch
): Promise<McpToolDefinition[]> {
  if (isBuiltinBrowserMcpUrl(server.endpointUrl)) {
    const builtinTools = getBuiltinBrowserMcpTools(server.endpointUrl);
    return builtinTools.map((t) => ({
      serverId: server.id,
      serverName: server.name,
      name: t.name,
      qualifiedName: makeMcpQualifiedToolName(server.id, t.name),
      description: t.description,
      inputSchema: t.inputSchema,
    }));
  }

  if (!/^https?:\/\//i.test(server.endpointUrl)) {
    throw new Error('MCP endpoint URL must start with http://, https://, or browser://mcp/');
  }

  let sessionId: string | undefined;
  try {
    const initRes = await sendMcpJsonRpc(
      server.endpointUrl,
      'initialize',
      {
        protocolVersion: '2025-03-26',
        capabilities: {},
        clientInfo: { name: 'uor-r4-studio', version: '1.0.0' },
      },
      server.headers,
      fetchImpl
    );
    sessionId = initRes.sessionId;
  } catch {
    // Some stateless MCP gateways allow calling tools/list directly without initialize
  }

  const listRes = await sendMcpJsonRpc(
    server.endpointUrl,
    'tools/list',
    {},
    server.headers,
    fetchImpl,
    sessionId
  );

  const rawList =
    listRes.result && typeof listRes.result === 'object'
      ? (listRes.result as { tools?: unknown[] }).tools
      : undefined;

  if (!Array.isArray(rawList)) {
    return [];
  }

  return rawList
    .filter((t): t is Record<string, unknown> => Boolean(t && typeof t === 'object'))
    .map((t) => {
      const name = String(t.name ?? '').trim();
      return {
        serverId: server.id,
        serverName: server.name,
        name,
        qualifiedName: makeMcpQualifiedToolName(server.id, name),
        description: String(t.description ?? `MCP tool ${name}`).slice(0, 300),
        inputSchema:
          t.inputSchema && typeof t.inputSchema === 'object'
            ? (t.inputSchema as Record<string, unknown>)
            : { type: 'object', properties: {} },
      };
    })
    .filter((t) => t.name.length > 0);
}

/**
 * Invoke a live tool on an MCP server (`tools/call`) and flatten its returned content blocks.
 */
export async function invokeMcpTool(
  server: McpServerConfig,
  toolName: string,
  args: Record<string, unknown>,
  fetchImpl: typeof fetch = fetch
): Promise<{ readonly ok: boolean; readonly output: string }> {
  if (isBuiltinBrowserMcpUrl(server.endpointUrl)) {
    const res = await invokeBuiltinBrowserMcpTool(server.endpointUrl, toolName, args, { fetchImpl });
    return {
      ok: res.ok,
      output: (res.ok ? res.contentText : res.error || 'Built-in MCP error').slice(0, 8000),
    };
  }

  try {
    const res = await sendMcpJsonRpc(
      server.endpointUrl,
      'tools/call',
      { name: toolName, arguments: args },
      server.headers,
      fetchImpl
    );

    const payload = res.result as
      | {
          isError?: boolean;
          content?: Array<{ type?: string; text?: string; data?: string }>;
        }
      | undefined;

    if (!payload) {
      return { ok: true, output: '(MCP tool returned empty result)' };
    }

    const parts: string[] = [];
    if (Array.isArray(payload.content)) {
      for (const block of payload.content) {
        if (typeof block.text === 'string') {
          parts.push(block.text);
        } else if (typeof block.data === 'string') {
          parts.push(`[${block.type ?? 'data'} ${block.data.length} bytes]`);
        }
      }
    }
    const text =
      parts.length > 0 ? parts.join('\n') : JSON.stringify(payload, null, 2);

    return {
      ok: !payload.isError,
      output: text.slice(0, 8000),
    };
  } catch (err) {
    return {
      ok: false,
      output: `MCP call failed (${server.name}/${toolName}): ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

export interface PluginBundleExport {
  readonly version: 1;
  readonly exportedAt: string;
  readonly skills: readonly SkillAddon[];
  readonly mcpServers: readonly McpServerConfig[];
}

export function exportPluginBundleJson(
  skills: readonly SkillAddon[],
  mcpServers: readonly McpServerConfig[]
): string {
  const bundle: PluginBundleExport = {
    version: 1,
    exportedAt: new Date().toISOString(),
    skills,
    mcpServers,
  };
  return JSON.stringify(bundle, null, 2);
}

export function parsePluginBundleJson(rawJson: string): {
  readonly skills: SkillAddon[];
  readonly mcpServers: McpServerConfig[];
} {
  const parsed = JSON.parse(rawJson) as Record<string, unknown>;
  const rawSkills = Array.isArray(parsed.skills) ? parsed.skills : [];
  const rawServers = Array.isArray(parsed.mcpServers) ? parsed.mcpServers : [];

  const skills: SkillAddon[] = rawSkills
    .filter((x): x is Record<string, unknown> => Boolean(x && typeof x === 'object'))
    .map((x) => ({
      id: String(x.id ?? `skill-${Date.now()}`),
      name: String(x.name ?? 'Imported Skill').slice(0, 60),
      description: String(x.description ?? '').slice(0, 200),
      category: (String(x.category ?? 'custom') as PluginCategory) || 'custom',
      version: String(x.version ?? '1.0.0'),
      author: String(x.author ?? 'Imported'),
      instructions: String(x.instructions ?? '').slice(0, 1500),
      enabled: x.enabled !== false,
    }))
    .filter((s) => s.instructions.length > 0);

  const mcpServers: McpServerConfig[] = rawServers
    .filter((x): x is Record<string, unknown> => Boolean(x && typeof x === 'object'))
    .map((x) =>
      createMcpServerConfig({
        id: typeof x.id === 'string' && x.id ? x.id : undefined,
        name: String(x.name ?? 'Imported MCP'),
        endpointUrl: String(x.endpointUrl ?? ''),
        description: typeof x.description === 'string' ? x.description : undefined,
        category: (String(x.category ?? 'custom') as PluginCategory) || 'custom',
      })
    )
    .filter((s) => s.endpointUrl.length > 0);

  return { skills, mcpServers };
}
