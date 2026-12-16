/**
 * builtinBrowserMcp.ts — Zero-server Browser-Native MCP servers (browser://mcp/*).
 *
 * Implements standard Antigravity-style MCP servers inside the browser runtime:
 *   1. browser://mcp/memory               — Persistent Knowledge Graph (entities/relations)
 *   2. browser://mcp/sequential-thinking  — Structured step/branch/revision reasoning trace
 *   3. browser://mcp/github               — Live GitHub Issues & PRs over HTTPS CORS
 *   4. browser://mcp/open-research        — Live Wikipedia, HN Algolia, GitHub search & raw file fetch
 */

import type { McpToolDefinition } from './pluginMarketplace.ts';
import { searchOpenWeb, searchWikipedia, type FetchLike } from './browserWebSearch.ts';
import {
  commentOnGitHubIssueOrPr,
  createGitHubIssue,
  createGitHubPullRequest,
  listGitHubIssues,
  listGitHubPulls,
  loadStoredGitHubToken,
  parseGitHubRepoSlug,
} from './githubBrowserClient.ts';

export const MEMORY_GRAPH_STORAGE_KEY = 'uor-r4-mcp-memory-graph-v1';

export interface MemoryEntity {
  name: string;
  entityType: string;
  observations: string[];
}

export interface MemoryRelation {
  from: string;
  to: string;
  relationType: string;
}

export interface MemoryGraphState {
  entities: MemoryEntity[];
  relations: MemoryRelation[];
}

export interface SequentialThoughtEntry {
  thoughtNumber: number;
  totalThoughts: number;
  thought: string;
  nextThoughtNeeded: boolean;
  isRevision?: boolean;
  revisesThought?: number;
  branchId?: string;
}

export interface BuiltinMcpInvokeResult {
  ok: boolean;
  contentText: string;
  data?: unknown;
  error?: string;
}

let inMemoryGraphFallback: MemoryGraphState = { entities: [], relations: [] };
let thoughtHistory: SequentialThoughtEntry[] = [];
let thoughtBranches: Record<string, SequentialThoughtEntry[]> = {};

function hasLocalStorage(): boolean {
  try {
    return typeof globalThis !== 'undefined' && typeof globalThis.localStorage !== 'undefined';
  } catch {
    return false;
  }
}

export function loadMemoryGraph(): MemoryGraphState {
  if (!hasLocalStorage()) {
    return structuredClone(inMemoryGraphFallback);
  }
  try {
    const raw = globalThis.localStorage.getItem(MEMORY_GRAPH_STORAGE_KEY);
    if (!raw) return { entities: [], relations: [] };
    const parsed = JSON.parse(raw) as Partial<MemoryGraphState>;
    return {
      entities: Array.isArray(parsed.entities) ? parsed.entities : [],
      relations: Array.isArray(parsed.relations) ? parsed.relations : [],
    };
  } catch {
    return { entities: [], relations: [] };
  }
}

export function saveMemoryGraph(graph: MemoryGraphState): void {
  inMemoryGraphFallback = structuredClone(graph);
  if (!hasLocalStorage()) return;
  try {
    globalThis.localStorage.setItem(MEMORY_GRAPH_STORAGE_KEY, JSON.stringify(graph));
  } catch {
    // ignore storage quota errors
  }
}

export function resetMemoryGraph(): void {
  saveMemoryGraph({ entities: [], relations: [] });
}

export function isBuiltinBrowserMcpUrl(url: string): boolean {
  return String(url || '').trim().toLowerCase().startsWith('browser://mcp/');
}

function normalizeServerId(url: string): string {
  return String(url || '')
    .trim()
    .toLowerCase()
    .replace(/^browser:\/\/mcp\//, '')
    .replace(/\/+$/, '');
}

export type BuiltinMcpToolSpec = Pick<McpToolDefinition, 'name' | 'description' | 'inputSchema'>;

const MEMORY_TOOLS: BuiltinMcpToolSpec[] = [
  {
    name: 'memory_create_entities',
    description: 'Create or merge named entities with observations in the persistent browser knowledge graph.',
    inputSchema: {
      type: 'object',
      properties: {
        entities: {
          type: 'array',
          description: 'List of { name, entityType, observations[] } objects',
        },
      },
      required: ['entities'],
    },
  },
  {
    name: 'memory_add_observations',
    description: 'Append new observations to existing knowledge graph entities.',
    inputSchema: {
      type: 'object',
      properties: {
        observations: {
          type: 'array',
          description: 'List of { entityName, contents[] } objects',
        },
      },
      required: ['observations'],
    },
  },
  {
    name: 'memory_create_relations',
    description: 'Create directed typed relations (from -> relationType -> to) between entities.',
    inputSchema: {
      type: 'object',
      properties: {
        relations: {
          type: 'array',
          description: 'List of { from, to, relationType } objects',
        },
      },
      required: ['relations'],
    },
  },
  {
    name: 'memory_search_nodes',
    description: 'Search entities and connected relations matching a text query.',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Case-insensitive substring query' },
      },
      required: ['query'],
    },
  },
  {
    name: 'memory_read_graph',
    description: 'Return the complete persistent browser knowledge graph.',
    inputSchema: {
      type: 'object',
      properties: {},
    },
  },
  {
    name: 'memory_delete_entities',
    description: 'Delete named entities and any relations referencing them.',
    inputSchema: {
      type: 'object',
      properties: {
        entityNames: { type: 'array', description: 'Entity names to remove' },
      },
      required: ['entityNames'],
    },
  },
];

const SEQUENTIAL_THINKING_TOOLS: BuiltinMcpToolSpec[] = [
  {
    name: 'sequentialthinking',
    description:
      'Record a structured reasoning step, optional revision of an earlier thought, or alternate branch.',
    inputSchema: {
      type: 'object',
      properties: {
        thought: { type: 'string', description: 'Current reasoning step' },
        thoughtNumber: { type: 'number', description: '1-based index of this step' },
        totalThoughts: { type: 'number', description: 'Estimated total steps needed' },
        nextThoughtNeeded: { type: 'boolean', description: 'Whether more thinking steps are needed' },
        isRevision: { type: 'boolean', description: 'True if revising a previous thought' },
        revisesThought: { type: 'number', description: 'Thought number being revised' },
        branchId: { type: 'string', description: 'Optional branch identifier' },
      },
      required: ['thought', 'thoughtNumber', 'totalThoughts', 'nextThoughtNeeded'],
    },
  },
  {
    name: 'sequentialthinking_reset',
    description: 'Clear all recorded sequential thinking history and branches.',
    inputSchema: {
      type: 'object',
      properties: {},
    },
  },
];

const GITHUB_MCP_TOOLS: BuiltinMcpToolSpec[] = [
  {
    name: 'github_list_issues',
    description: 'List open or closed GitHub issues for a repository via HTTPS CORS.',
    inputSchema: {
      type: 'object',
      properties: {
        repo: { type: 'string', description: 'Repository slug (owner/repo)' },
        state: { type: 'string', description: 'open | closed | all (default open)' },
        perPage: { type: 'number', description: 'Max issues (default 20)' },
      },
      required: ['repo'],
    },
  },
  {
    name: 'github_create_issue',
    description: 'Create a new GitHub issue using the connected GitHub token.',
    inputSchema: {
      type: 'object',
      properties: {
        repo: { type: 'string', description: 'Repository slug (owner/repo)' },
        title: { type: 'string', description: 'Issue title' },
        body: { type: 'string', description: 'Issue markdown body' },
        labels: { type: 'array', description: 'Optional label strings' },
      },
      required: ['repo', 'title'],
    },
  },
  {
    name: 'github_list_pulls',
    description: 'List Pull Requests for a GitHub repository via HTTPS CORS.',
    inputSchema: {
      type: 'object',
      properties: {
        repo: { type: 'string', description: 'Repository slug (owner/repo)' },
        state: { type: 'string', description: 'open | closed | all (default open)' },
        perPage: { type: 'number', description: 'Max PRs (default 20)' },
      },
      required: ['repo'],
    },
  },
  {
    name: 'github_create_pr',
    description: 'Open a Pull Request on GitHub using the connected GitHub token.',
    inputSchema: {
      type: 'object',
      properties: {
        repo: { type: 'string', description: 'Repository slug (owner/repo)' },
        title: { type: 'string', description: 'PR title' },
        head: { type: 'string', description: 'Head branch with pushed changes' },
        base: { type: 'string', description: 'Base branch (default repo default)' },
        body: { type: 'string', description: 'PR markdown description' },
        draft: { type: 'boolean', description: 'Open as draft PR' },
      },
      required: ['repo', 'title', 'head'],
    },
  },
  {
    name: 'github_comment',
    description: 'Post a Markdown comment on an existing GitHub issue or Pull Request.',
    inputSchema: {
      type: 'object',
      properties: {
        repo: { type: 'string', description: 'Repository slug (owner/repo)' },
        issueNumber: { type: 'number', description: 'Issue or PR number' },
        body: { type: 'string', description: 'Comment text' },
      },
      required: ['repo', 'issueNumber', 'body'],
    },
  },
];

const OPEN_RESEARCH_TOOLS: BuiltinMcpToolSpec[] = [
  {
    name: 'web_search',
    description: 'Search Wikipedia REST, Hacker News Algolia, and GitHub Repositories with zero API keys.',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Search query' },
        limitPerSource: { type: 'number', description: 'Results per source (default 4)' },
      },
      required: ['query'],
    },
  },
  {
    name: 'wikipedia_summary',
    description: 'Fetch a clean encyclopedic summary from Wikipedia REST API.',
    inputSchema: {
      type: 'object',
      properties: {
        title: { type: 'string', description: 'Topic or article title (e.g. Hopf_fibration)' },
      },
      required: ['title'],
    },
  },
  {
    name: 'fetch_github_raw',
    description: 'Fetch a raw public file directly from raw.githubusercontent.com.',
    inputSchema: {
      type: 'object',
      properties: {
        repo: { type: 'string', description: 'Repository slug (owner/repo)' },
        path: { type: 'string', description: 'File path inside repository' },
        branch: { type: 'string', description: 'Branch name (default main)' },
      },
      required: ['repo', 'path'],
    },
  },
];

export function getBuiltinBrowserMcpTools(url: string): BuiltinMcpToolSpec[] {
  const id = normalizeServerId(url);
  if (id === 'memory') return MEMORY_TOOLS;
  if (id === 'sequential-thinking') return SEQUENTIAL_THINKING_TOOLS;
  if (id === 'github') return GITHUB_MCP_TOOLS;
  if (id === 'open-research') return OPEN_RESEARCH_TOOLS;
  throw new Error(`Unknown built-in browser MCP server: ${url}`);
}

export async function invokeBuiltinBrowserMcpTool(
  url: string,
  toolName: string,
  args: Record<string, unknown>,
  deps: {
    fetchImpl?: FetchLike;
    getToken?: () => string | null;
  } = {},
): Promise<BuiltinMcpInvokeResult> {
  const id = normalizeServerId(url);
  const fetchImpl = deps.fetchImpl ?? globalThis.fetch;
  const getToken = deps.getToken ?? loadStoredGitHubToken;

  try {
    if (id === 'memory') {
      const graph = loadMemoryGraph();
      if (toolName === 'memory_create_entities') {
        const incoming = Array.isArray(args.entities) ? args.entities : [];
        let created = 0;
        for (const raw of incoming) {
          if (!raw || typeof raw !== 'object') continue;
          const obj = raw as { name?: unknown; entityType?: unknown; observations?: unknown };
          const name = String(obj.name || '').trim();
          const entityType = String(obj.entityType || 'concept').trim();
          const obs = Array.isArray(obj.observations)
            ? obj.observations.map((o) => String(o)).filter(Boolean)
            : [];
          if (!name) continue;
          const existing = graph.entities.find((e) => e.name === name);
          if (existing) {
            for (const line of obs) {
              if (!existing.observations.includes(line)) existing.observations.push(line);
            }
          } else {
            graph.entities.push({ name, entityType, observations: obs });
            created += 1;
          }
        }
        saveMemoryGraph(graph);
        return {
          ok: true,
          contentText: JSON.stringify({ created, totalEntities: graph.entities.length }, null, 2),
          data: graph,
        };
      }

      if (toolName === 'memory_add_observations') {
        const items = Array.isArray(args.observations) ? args.observations : [];
        let added = 0;
        for (const raw of items) {
          if (!raw || typeof raw !== 'object') continue;
          const obj = raw as { entityName?: unknown; contents?: unknown };
          const entityName = String(obj.entityName || '').trim();
          const contents = Array.isArray(obj.contents) ? obj.contents.map(String) : [];
          const ent = graph.entities.find((e) => e.name === entityName);
          if (!ent) continue;
          for (const line of contents) {
            if (line && !ent.observations.includes(line)) {
              ent.observations.push(line);
              added += 1;
            }
          }
        }
        saveMemoryGraph(graph);
        return {
          ok: true,
          contentText: JSON.stringify({ addedObservations: added }, null, 2),
          data: graph,
        };
      }

      if (toolName === 'memory_create_relations') {
        const items = Array.isArray(args.relations) ? args.relations : [];
        let created = 0;
        for (const raw of items) {
          if (!raw || typeof raw !== 'object') continue;
          const obj = raw as { from?: unknown; to?: unknown; relationType?: unknown };
          const from = String(obj.from || '').trim();
          const to = String(obj.to || '').trim();
          const relationType = String(obj.relationType || '').trim();
          if (!from || !to || !relationType) continue;
          const exists = graph.relations.some(
            (r) => r.from === from && r.to === to && r.relationType === relationType,
          );
          if (!exists) {
            graph.relations.push({ from, to, relationType });
            created += 1;
          }
        }
        saveMemoryGraph(graph);
        return {
          ok: true,
          contentText: JSON.stringify({ createdRelations: created, totalRelations: graph.relations.length }, null, 2),
          data: graph,
        };
      }

      if (toolName === 'memory_search_nodes') {
        const q = String(args.query || '').trim().toLowerCase();
        const matchedEntities = graph.entities.filter(
          (e) =>
            !q ||
            e.name.toLowerCase().includes(q) ||
            e.entityType.toLowerCase().includes(q) ||
            e.observations.some((o) => o.toLowerCase().includes(q)),
        );
        const names = new Set(matchedEntities.map((e) => e.name));
        const matchedRelations = graph.relations.filter(
          (r) => names.has(r.from) || names.has(r.to) || (q && r.relationType.toLowerCase().includes(q)),
        );
        const result = { entities: matchedEntities, relations: matchedRelations };
        return {
          ok: true,
          contentText: JSON.stringify(result, null, 2),
          data: result,
        };
      }

      if (toolName === 'memory_read_graph') {
        return {
          ok: true,
          contentText: JSON.stringify(graph, null, 2),
          data: graph,
        };
      }

      if (toolName === 'memory_delete_entities') {
        const toDelete = new Set(
          (Array.isArray(args.entityNames) ? args.entityNames : []).map((n) => String(n)),
        );
        const before = graph.entities.length;
        graph.entities = graph.entities.filter((e) => !toDelete.has(e.name));
        graph.relations = graph.relations.filter((r) => !toDelete.has(r.from) && !toDelete.has(r.to));
        saveMemoryGraph(graph);
        return {
          ok: true,
          contentText: JSON.stringify({ deleted: before - graph.entities.length }, null, 2),
          data: graph,
        };
      }

      return { ok: false, contentText: '', error: `Unknown memory tool: ${toolName}` };
    }

    if (id === 'sequential-thinking') {
      if (toolName === 'sequentialthinking_reset') {
        thoughtHistory = [];
        thoughtBranches = {};
        return {
          ok: true,
          contentText: JSON.stringify({ reset: true, thoughtHistoryLength: 0 }, null, 2),
          data: { reset: true },
        };
      }
      if (toolName === 'sequentialthinking') {
        const entry: SequentialThoughtEntry = {
          thought: String(args.thought || ''),
          thoughtNumber: Number(args.thoughtNumber || thoughtHistory.length + 1),
          totalThoughts: Math.max(
            Number(args.thoughtNumber || 1),
            Number(args.totalThoughts || 1),
          ),
          nextThoughtNeeded: Boolean(args.nextThoughtNeeded),
          isRevision: typeof args.isRevision === 'boolean' ? args.isRevision : undefined,
          revisesThought:
            typeof args.revisesThought === 'number' ? args.revisesThought : undefined,
          branchId: typeof args.branchId === 'string' && args.branchId.trim() ? args.branchId.trim() : undefined,
        };
        thoughtHistory.push(entry);
        if (entry.branchId) {
          if (!thoughtBranches[entry.branchId]) thoughtBranches[entry.branchId] = [];
          thoughtBranches[entry.branchId].push(entry);
        }
        const summary = {
          thoughtNumber: entry.thoughtNumber,
          totalThoughts: entry.totalThoughts,
          nextThoughtNeeded: entry.nextThoughtNeeded,
          branches: Object.keys(thoughtBranches),
          thoughtHistoryLength: thoughtHistory.length,
        };
        return {
          ok: true,
          contentText: JSON.stringify(summary, null, 2),
          data: summary,
        };
      }
      return { ok: false, contentText: '', error: `Unknown sequential-thinking tool: ${toolName}` };
    }

    if (id === 'github') {
      const token = getToken();
      const repo = String(args.repo || 'Casey-allard/R4').trim();
      if (toolName === 'github_list_issues') {
        const state = (args.state as 'open' | 'closed' | 'all' | undefined) ?? 'open';
        const issues = await listGitHubIssues(
          { repo, state, perPage: Number(args.perPage || 20), token },
          fetchImpl,
        );
        return { ok: true, contentText: JSON.stringify(issues, null, 2), data: issues };
      }
      if (toolName === 'github_list_pulls') {
        const state = (args.state as 'open' | 'closed' | 'all' | undefined) ?? 'open';
        const pulls = await listGitHubPulls(
          { repo, state, perPage: Number(args.perPage || 20), token },
          fetchImpl,
        );
        return { ok: true, contentText: JSON.stringify(pulls, null, 2), data: pulls };
      }
      if (toolName === 'github_create_issue') {
        if (!token) throw new Error('Connect a GitHub token in Settings → GitHub first.');
        const issue = await createGitHubIssue(
          {
            repo,
            title: String(args.title || ''),
            body: typeof args.body === 'string' ? args.body : '',
            labels: Array.isArray(args.labels) ? args.labels.map(String) : undefined,
            token,
          },
          fetchImpl,
        );
        return { ok: true, contentText: JSON.stringify(issue, null, 2), data: issue };
      }
      if (toolName === 'github_create_pr') {
        if (!token) throw new Error('Connect a GitHub token in Settings → GitHub first.');
        const pr = await createGitHubPullRequest(
          {
            repo,
            title: String(args.title || ''),
            head: String(args.head || ''),
            base: typeof args.base === 'string' ? args.base : undefined,
            body: typeof args.body === 'string' ? args.body : '',
            draft: Boolean(args.draft),
            token,
          },
          fetchImpl,
        );
        return { ok: true, contentText: JSON.stringify(pr, null, 2), data: pr };
      }
      if (toolName === 'github_comment') {
        if (!token) throw new Error('Connect a GitHub token in Settings → GitHub first.');
        const res = await commentOnGitHubIssueOrPr(
          {
            repo,
            issueNumber: Number(args.issueNumber || 0),
            body: String(args.body || ''),
            token,
          },
          fetchImpl,
        );
        return { ok: true, contentText: JSON.stringify(res, null, 2), data: res };
      }
      return { ok: false, contentText: '', error: `Unknown github MCP tool: ${toolName}` };
    }

    if (id === 'open-research') {
      if (toolName === 'web_search') {
        const res = await searchOpenWeb(String(args.query || ''), {
          limitPerSource: Number(args.limitPerSource || 4),
          fetchImpl,
        });
        return { ok: true, contentText: JSON.stringify(res, null, 2), data: res };
      }
      if (toolName === 'wikipedia_summary') {
        const items = await searchWikipedia(String(args.title || ''), 2, fetchImpl);
        return { ok: true, contentText: JSON.stringify(items, null, 2), data: items };
      }
      if (toolName === 'fetch_github_raw') {
        const { owner, repo } = parseGitHubRepoSlug(String(args.repo || ''));
        const branch = String(args.branch || 'main').trim() || 'main';
        const path = String(args.path || '').replace(/^\/+/, '');
        if (!path) throw new Error('path is required');
        const rawUrl = `https://raw.githubusercontent.com/${owner}/${repo}/${encodeURIComponent(branch)}/${path}`;
        const resp = await fetchImpl(rawUrl);
        if (!resp.ok) {
          throw new Error(`raw.githubusercontent.com HTTP ${resp.status} for ${rawUrl}`);
        }
        const text = await resp.text();
        return {
          ok: true,
          contentText: text.slice(0, 24_000),
          data: { url: rawUrl, bytes: text.length },
        };
      }
      return { ok: false, contentText: '', error: `Unknown open-research tool: ${toolName}` };
    }

    return { ok: false, contentText: '', error: `Unknown built-in MCP server: ${url}` };
  } catch (err) {
    return {
      ok: false,
      contentText: '',
      error: err instanceof Error ? err.message : String(err),
    };
  }
}
