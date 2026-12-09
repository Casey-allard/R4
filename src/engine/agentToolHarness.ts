/**
 * UOR-R4 Antigravity Non-Google Agentic Tool-Calling Harness
 *
 * Unified tool registry, OpenAI-compatible function schemas, resilient `<tool_call>`
 * XML + JSON parser, and pure workspace grep/replace executors shared across:
 *   1. Built-in 4D Hopf Local Agent
 *   2. Browser-loaded `.uor-r4` open-weights models (Qwen2.5-1.5B, Gemma-4 E4B)
 *   3. Local OpenAI-compatible browser endpoints (Ollama, LM Studio, vLLM, UOR-R4 nodes)
 */

import type { McpToolDefinition } from './pluginMarketplace';

export type AgentToolName =
  | 'workspace_list'
  | 'workspace_read'
  | 'workspace_grep'
  | 'workspace_write'
  | 'workspace_replace'
  | 'workspace_delete'
  | 'linux_exec'
  | 'task_plan'
  | 'artifact_write'
  | 'web_search'
  | 'github_fetch'
  | 'github_clone'
  | 'github_pull'
  | 'github_status'
  | 'github_push'
  | 'studio_view';

export type AgentToolCategory = 'workspace' | 'shell' | 'planning' | 'open-web' | 'studio';

export interface AgentToolDefinition {
  readonly name: AgentToolName;
  readonly label: string;
  readonly category: AgentToolCategory;
  readonly description: string;
  readonly requiresReviewInSafeMode: boolean;
  readonly requiresOnline?: boolean;
  readonly sampleArgs: Record<string, unknown>;
  readonly parameters: {
    readonly type: 'object';
    readonly properties: Record<string, Record<string, unknown>>;
    readonly required?: readonly string[];
  };
}

export interface AgentTaskStep {
  readonly title: string;
  readonly status: 'pending' | 'in_progress' | 'done' | 'failed';
}

export interface AgentArtifact {
  readonly id: string;
  readonly name: string;
  readonly title: string;
  readonly content: string;
  readonly updatedAt: string;
}

export type DynamicAgentToolName = AgentToolName | `mcp__${string}`;

export interface AgentToolCall {
  readonly id?: string;
  readonly name: DynamicAgentToolName;
  readonly arguments: Record<string, unknown>;
}

export interface ParsedAgentOutput {
  readonly cleanText: string;
  readonly calls: AgentToolCall[];
}

export interface WorkspaceSearchFile {
  readonly path: string;
  readonly content: string;
}

export interface WorkspaceGrepMatch {
  readonly path: string;
  readonly line: number;
  readonly preview: string;
}

export const AGENT_TOOL_REGISTRY: readonly AgentToolDefinition[] = [
  {
    name: 'workspace_list',
    label: 'List Files',
    category: 'workspace',
    description: 'List all files in the local Linux workspace sandbox with line counts.',
    requiresReviewInSafeMode: false,
    sampleArgs: {},
    parameters: {
      type: 'object',
      properties: {
        prefix: { type: 'string', description: 'Optional directory prefix filter, e.g. src/' },
      },
    },
  },
  {
    name: 'workspace_read',
    label: 'Read File',
    category: 'workspace',
    description: 'Read a file from the workspace with optional 1-indexed startLine and endLine.',
    requiresReviewInSafeMode: false,
    sampleArgs: { path: 'src/engine/hopf_s3_q30.ts', startLine: 1, endLine: 40 },
    parameters: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Workspace relative path' },
        startLine: { type: 'number', description: 'Optional 1-indexed start line' },
        endLine: { type: 'number', description: 'Optional 1-indexed end line' },
      },
      required: ['path'],
    },
  },
  {
    name: 'workspace_grep',
    label: 'Grep Workspace',
    category: 'workspace',
    description: 'Search across workspace files using a text or regex pattern and return file:line matches.',
    requiresReviewInSafeMode: false,
    sampleArgs: { query: 'Hopf', caseSensitive: false },
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Substring or regex query to search for' },
        caseSensitive: { type: 'boolean', description: 'Case-sensitive match (default false)' },
        pathPrefix: { type: 'string', description: 'Optional path prefix filter' },
      },
      required: ['query'],
    },
  },
  {
    name: 'workspace_replace',
    label: 'Replace In File',
    category: 'workspace',
    description: 'Perform a surgical text replacement inside an existing workspace file.',
    requiresReviewInSafeMode: true,
    sampleArgs: { path: 'README.md', target: 'UOR-R4', replacement: 'UOR-R4 Antigravity' },
    parameters: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Workspace file path' },
        target: { type: 'string', description: 'Exact text to replace' },
        replacement: { type: 'string', description: 'Replacement text' },
        replaceAll: { type: 'boolean', description: 'Replace all occurrences (default false)' },
      },
      required: ['path', 'target', 'replacement'],
    },
  },
  {
    name: 'workspace_write',
    label: 'Write File',
    category: 'workspace',
    description: 'Create or overwrite a workspace file with new content.',
    requiresReviewInSafeMode: true,
    sampleArgs: { path: 'notes/scratch.md', content: '# Scratchpad\n\nVerified locally.\n' },
    parameters: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Workspace file path' },
        content: { type: 'string', description: 'Full file content to write' },
      },
      required: ['path', 'content'],
    },
  },
  {
    name: 'workspace_delete',
    label: 'Delete File',
    category: 'workspace',
    description: 'Delete a file inside the local Linux workspace sandbox.',
    requiresReviewInSafeMode: true,
    sampleArgs: { path: 'notes/scratch.md' },
    parameters: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Workspace file path to delete' },
      },
      required: ['path'],
    },
  },
  {
    name: 'linux_exec',
    label: 'Run Shell Command',
    category: 'shell',
    description: 'Execute a bash command inside the sandboxed Linux workspace container.',
    requiresReviewInSafeMode: true,
    sampleArgs: { command: 'uname -a && ls -la' },
    parameters: {
      type: 'object',
      properties: {
        command: { type: 'string', description: 'Shell command to execute' },
        cwd: { type: 'string', description: 'Optional relative working directory' },
      },
      required: ['command'],
    },
  },
  {
    name: 'task_plan',
    label: 'Update Task Plan',
    category: 'planning',
    description: 'Publish or update a live Antigravity step-by-step task checklist in the workspace.',
    requiresReviewInSafeMode: false,
    sampleArgs: {
      steps: [
        { title: 'Inspect workspace files', status: 'done' },
        { title: 'Run Linux verification command', status: 'in_progress' },
        { title: 'Publish walkthrough artifact', status: 'pending' },
      ],
    },
    parameters: {
      type: 'object',
      properties: {
        steps: {
          type: 'array',
          description: 'Ordered checklist items with title and status (pending|in_progress|done|failed)',
          items: {
            type: 'object',
            properties: {
              title: { type: 'string' },
              status: { type: 'string', enum: ['pending', 'in_progress', 'done', 'failed'] },
            },
            required: ['title', 'status'],
          },
        },
      },
      required: ['steps'],
    },
  },
  {
    name: 'artifact_write',
    label: 'Publish Artifact',
    category: 'planning',
    description: 'Create or update a named Markdown artifact (e.g. implementation_plan.md, walkthrough.md) in the Artifacts rail.',
    requiresReviewInSafeMode: false,
    sampleArgs: {
      name: 'walkthrough.md',
      title: 'Workspace Walkthrough',
      content: '# Workspace Walkthrough\n\n- Verified 4D Hopf math and integer serving runtime.\n',
    },
    parameters: {
      type: 'object',
      properties: {
        name: { type: 'string', description: 'Artifact filename, e.g. implementation_plan.md' },
        title: { type: 'string', description: 'Human-readable artifact title' },
        content: { type: 'string', description: 'Markdown content of the artifact' },
      },
      required: ['name', 'content'],
    },
  },
  {
    name: 'web_search',
    label: 'Open Web Search',
    category: 'open-web',
    description: 'Search public open-web references (Wikipedia REST API, no Google APIs) when Web is enabled.',
    requiresReviewInSafeMode: false,
    requiresOnline: true,
    sampleArgs: { query: 'Hopf fibration quaternions' },
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Search query' },
      },
      required: ['query'],
    },
  },
  {
    name: 'github_fetch',
    label: 'Inspect GitHub Repo',
    category: 'open-web',
    description: 'Fetch public GitHub repository metadata and README via GitHub REST API.',
    requiresReviewInSafeMode: false,
    requiresOnline: true,
    sampleArgs: { repo: 'UOR-Foundation/uor-r4' },
    parameters: {
      type: 'object',
      properties: {
        repo: { type: 'string', description: 'GitHub owner/repo slug' },
      },
      required: ['repo'],
    },
  },
  {
    name: 'github_clone',
    label: 'Clone GitHub Repo',
    category: 'open-web',
    description: 'Download files from a GitHub repository directly into the local workspace.',
    requiresReviewInSafeMode: true,
    requiresOnline: true,
    sampleArgs: { repo: 'UOR-Foundation/uor-r4', maxFiles: 10 },
    parameters: {
      type: 'object',
      properties: {
        repo: { type: 'string', description: 'GitHub owner/repo slug' },
        maxFiles: { type: 'number', description: 'Maximum files to import (default 12)' },
      },
      required: ['repo'],
    },
  },
  {
    name: 'github_pull',
    label: 'Pull GitHub Repo',
    category: 'open-web',
    description:
      'Clone or pull a connected GitHub repository (public or private via OAuth) into the local Linux workspace.',
    requiresReviewInSafeMode: false,
    requiresOnline: false,
    sampleArgs: { repo: 'owner/repo', branch: 'main' },
    parameters: {
      type: 'object',
      properties: {
        repo: { type: 'string', description: 'GitHub owner/repo slug (optional if already linked)' },
        branch: { type: 'string', description: 'Optional git branch name' },
      },
    },
  },
  {
    name: 'github_status',
    label: 'Git Status',
    category: 'open-web',
    description: 'Inspect the active linked GitHub repository, current branch, and modified workspace files.',
    requiresReviewInSafeMode: false,
    requiresOnline: false,
    sampleArgs: {},
    parameters: {
      type: 'object',
      properties: {
        dir: { type: 'string', description: 'Optional relative repo directory inside the workspace' },
      },
    },
  },
  {
    name: 'github_push',
    label: 'Commit & Push to GitHub',
    category: 'open-web',
    description: 'Stage local workspace edits, commit with a message, and push back to the connected GitHub repository.',
    requiresReviewInSafeMode: true,
    requiresOnline: false,
    sampleArgs: { message: 'Update implementation from UOR-R4 Studio' },
    parameters: {
      type: 'object',
      properties: {
        message: { type: 'string', description: 'Git commit message' },
        branch: { type: 'string', description: 'Optional branch name to push to' },
        dir: { type: 'string', description: 'Optional relative repo directory inside the workspace' },
      },
      required: ['message'],
    },
  },
  {
    name: 'studio_view',
    label: 'Switch Studio View',
    category: 'studio',
    description: 'Switch the active Antigravity Studio view (agent, files, models, traces, or api).',
    requiresReviewInSafeMode: false,
    sampleArgs: { view: 'files' },
    parameters: {
      type: 'object',
      properties: {
        view: { type: 'string', enum: ['agent', 'files', 'models', 'traces', 'api'] },
      },
      required: ['view'],
    },
  },
];

export const TOOL_BY_NAME: Readonly<Record<AgentToolName, AgentToolDefinition>> =
  AGENT_TOOL_REGISTRY.reduce(
    (acc, def) => {
      acc[def.name] = def;
      return acc;
    },
    {} as Record<AgentToolName, AgentToolDefinition>
  );

const VALID_TOOL_NAMES = new Set<string>(AGENT_TOOL_REGISTRY.map((t) => t.name));

export function getDefaultEnabledTools(): Record<AgentToolName, boolean> {
  const map = {} as Record<AgentToolName, boolean>;
  for (const def of AGENT_TOOL_REGISTRY) {
    map[def.name] = true;
  }
  return map;
}

/**
 * Export OpenAI-compatible `tools` array for native function calling against local endpoints
 * (Ollama, LM Studio, vLLM, llama.cpp, etc.).
 */
export function buildOpenAiToolSchemas(
  enabledTools: Readonly<Record<AgentToolName, boolean>>,
  allowOnlineTools: boolean,
  extraMcpTools: readonly McpToolDefinition[] = []
): Array<{
  type: 'function';
  function: {
    name: DynamicAgentToolName;
    description: string;
    parameters: Record<string, unknown>;
  };
}> {
  const builtIn = AGENT_TOOL_REGISTRY.filter(
    (def) => enabledTools[def.name] && (!def.requiresOnline || allowOnlineTools)
  ).map((def) => ({
    type: 'function' as const,
    function: {
      name: def.name as DynamicAgentToolName,
      description: def.description,
      parameters: def.parameters as Record<string, unknown>,
    },
  }));

  const mcpSchemas = extraMcpTools.map((tool) => ({
    type: 'function' as const,
    function: {
      name: tool.qualifiedName as DynamicAgentToolName,
      description: `[MCP: ${tool.serverName}] ${tool.description}`,
      parameters: tool.inputSchema,
    },
  }));

  return [...builtIn, ...mcpSchemas];
}

/**
 * Pure workspace grep helper — searches across files with safe regex fallback and line numbers.
 */
export function grepWorkspaceFiles(
  files: readonly WorkspaceSearchFile[],
  query: string,
  opts?: { caseSensitive?: boolean; pathPrefix?: string; maxMatches?: number }
): WorkspaceGrepMatch[] {
  const q = query.trim();
  if (!q) return [];
  const maxMatches = opts?.maxMatches ?? 40;
  const prefix = (opts?.pathPrefix ?? '').trim().replace(/^\/+/, '');
  const flags = opts?.caseSensitive ? '' : 'i';

  let matcher: RegExp;
  try {
    matcher = new RegExp(q, flags);
  } catch {
    const escaped = q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    matcher = new RegExp(escaped, flags);
  }

  const matches: WorkspaceGrepMatch[] = [];
  for (const file of files) {
    if (prefix && !file.path.startsWith(prefix)) continue;
    const lines = file.content.split('\n');
    for (let i = 0; i < lines.length; i++) {
      if (matcher.test(lines[i])) {
        matches.push({
          path: file.path,
          line: i + 1,
          preview: lines[i].trim().slice(0, 140),
        });
        if (matches.length >= maxMatches) return matches;
      }
    }
  }
  return matches;
}

/**
 * Pure surgical file replacement helper (Antigravity `replace_file_content` equivalent).
 */
export function applyWorkspaceReplace(
  content: string,
  target: string,
  replacement: string,
  replaceAll = false
): { ok: true; nextContent: string; replacements: number } | { ok: false; error: string } {
  if (!target) {
    return { ok: false, error: 'Target string must be non-empty.' };
  }
  if (!content.includes(target)) {
    return { ok: false, error: 'Target substring was not found in the file.' };
  }
  if (replaceAll) {
    const parts = content.split(target);
    return {
      ok: true,
      nextContent: parts.join(replacement),
      replacements: parts.length - 1,
    };
  }
  const idx = content.indexOf(target);
  return {
    ok: true,
    nextContent: content.slice(0, idx) + replacement + content.slice(idx + target.length),
    replacements: 1,
  };
}

/**
 * Normalize raw `task_plan` step arguments into a valid Antigravity checklist.
 */
export function normalizeTaskSteps(rawSteps: unknown): AgentTaskStep[] {
  if (!Array.isArray(rawSteps)) return [];
  const validStatuses = new Set(['pending', 'in_progress', 'done', 'failed']);
  const out: AgentTaskStep[] = [];
  for (const item of rawSteps) {
    if (!item || typeof item !== 'object') continue;
    const obj = item as { title?: unknown; status?: unknown };
    const title = typeof obj.title === 'string' ? obj.title.trim() : '';
    if (!title) continue;
    const status =
      typeof obj.status === 'string' && validStatuses.has(obj.status)
        ? (obj.status as AgentTaskStep['status'])
        : 'pending';
    out.push({ title: title.slice(0, 120), status });
  }
  return out.slice(0, 12);
}

/**
 * Grammar repair helper for small local models (0.5B–4B) that occasionally emit
 * trailing commas, single-quoted JSON keys, or slightly truncated closing braces inside `<tool_call>`.
 */
export function repairToolCallJson(raw: string): string {
  let s = raw.trim();
  if (!s) return s;

  s = s.replace(/^```(?:json|tool_call)?\s*/i, '').replace(/\s*```$/, '').trim();

  const firstBrace = s.indexOf('{');
  if (firstBrace > 0) s = s.slice(firstBrace);

  if (!s.includes('"') && s.includes("'")) {
    s = s.replace(/'([^'\\]*(?:\\.[^'\\]*)*)'/g, '"$1"');
  }

  s = s.replace(/,\s*([}\]])/g, '$1');

  let depth = 0;
  let inStr = false;
  let esc = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (esc) {
      esc = false;
      continue;
    }
    if (ch === '\\') {
      esc = true;
      continue;
    }
    if (ch === '"') {
      inStr = !inStr;
      continue;
    }
    if (!inStr) {
      if (ch === '{') depth++;
      else if (ch === '}') depth--;
    }
  }
  if (inStr) s += '"';
  while (depth > 0) {
    s += '}';
    depth--;
  }

  return s;
}

function parseArgsRecord(rawArgs: unknown): Record<string, unknown> {
  if (typeof rawArgs === 'string') {
    const trimmed = rawArgs.trim();
    if (!trimmed) return {};
    try {
      const parsed = JSON.parse(repairToolCallJson(trimmed));
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return parsed as Record<string, unknown>;
      }
    } catch {
      return {};
    }
    return {};
  }
  if (rawArgs && typeof rawArgs === 'object' && !Array.isArray(rawArgs)) {
    return rawArgs as Record<string, unknown>;
  }
  return {};
}

function isAllowedToolName(name: string, extraNames?: ReadonlySet<string>): boolean {
  return VALID_TOOL_NAMES.has(name) || Boolean(extraNames?.has(name));
}

function tryParseToolObject(
  raw: string,
  extraNames?: ReadonlySet<string>
): AgentToolCall | null {
  const repaired = repairToolCallJson(raw);
  const candidates = [
    raw.trim(),
    repaired,
    repaired.replace(/'([^'\\]*(?:\\.[^'\\]*)*)'/g, '"$1"'),
  ];

  for (const cand of candidates) {
    if (!cand) continue;
    try {
      const parsed = JSON.parse(cand) as Record<string, unknown>;
      const nestedFn =
        parsed.function && typeof parsed.function === 'object' && !Array.isArray(parsed.function)
          ? (parsed.function as Record<string, unknown>)
          : null;
      const rawName =
        typeof parsed.name === 'string'
          ? parsed.name
          : typeof parsed.tool_name === 'string'
            ? parsed.tool_name
            : typeof parsed.tool === 'string'
              ? parsed.tool
              : typeof parsed.function === 'string'
                ? parsed.function
                : typeof nestedFn?.name === 'string'
                  ? nestedFn.name
                  : '';
      const name = rawName.trim();
      if (!isAllowedToolName(name, extraNames)) continue;
      const rawArgs =
        nestedFn?.arguments ??
        nestedFn?.args ??
        parsed.arguments ??
        parsed.args ??
        parsed.parameters ??
        {};
      return { name: name as DynamicAgentToolName, arguments: parseArgsRecord(rawArgs) };
    } catch {
      // Try next repair candidate
    }
  }
  return null;
}

const POSITIONAL_ARG_KEY: Partial<Record<AgentToolName, string>> = {
  workspace_read: 'path',
  workspace_delete: 'path',
  workspace_grep: 'query',
  linux_exec: 'command',
  web_search: 'query',
  github_fetch: 'repo',
  github_clone: 'repo',
  github_pull: 'repo',
  github_push: 'message',
  studio_view: 'view',
};

function parseDirectCallArguments(toolName: AgentToolName, rawArgBody: string): Record<string, unknown> {
  const body = rawArgBody.trim();
  if (!body) return {};
  if (body.startsWith('{')) {
    return parseArgsRecord(body);
  }
  const args: Record<string, unknown> = {};
  const kwRegex = /([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)'|(true|false|-?\d+(?:\.\d+)?))/g;
  let match: RegExpExecArray | null;
  let foundKw = false;
  while ((match = kwRegex.exec(body)) !== null) {
    foundKw = true;
    const key = match[1];
    if (match[2] !== undefined) {
      args[key] = match[2].replace(/\\"/g, '"').replace(/\\n/g, '\n');
    } else if (match[3] !== undefined) {
      args[key] = match[3].replace(/\\'/g, "'").replace(/\\n/g, '\n');
    } else if (match[4] === 'true' || match[4] === 'false') {
      args[key] = match[4] === 'true';
    } else if (match[4] !== undefined) {
      args[key] = Number(match[4]);
    }
  }
  if (foundKw) return args;

  const singleStr = body.match(/^(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)')$/);
  const posKey = POSITIONAL_ARG_KEY[toolName];
  if (singleStr && posKey) {
    const val = (singleStr[1] ?? singleStr[2] ?? '').replace(/\\"/g, '"').replace(/\\'/g, "'");
    args[posKey] = val;
  }
  return args;
}

/**
 * Parse native OpenAI `message.tool_calls` array into normalized `AgentToolCall[]`.
 */
export function parseOpenAiToolCalls(
  rawToolCalls: unknown,
  extraToolNames?: readonly string[]
): AgentToolCall[] {
  if (!Array.isArray(rawToolCalls)) return [];
  const extraSet = extraToolNames?.length ? new Set(extraToolNames) : undefined;
  const calls: AgentToolCall[] = [];
  for (const item of rawToolCalls) {
    if (!item || typeof item !== 'object') continue;
    const obj = item as {
      id?: unknown;
      function?: { name?: unknown; arguments?: unknown };
    };
    const name = typeof obj.function?.name === 'string' ? obj.function.name.trim() : '';
    if (!isAllowedToolName(name, extraSet)) continue;
    calls.push({
      id: typeof obj.id === 'string' ? obj.id : undefined,
      name: name as DynamicAgentToolName,
      arguments: parseArgsRecord(obj.function?.arguments),
    });
  }
  return calls;
}

/**
 * Extract structured `<tool_call>{...}</tool_call>` invocations (including unclosed trailing
 * `<tool_call>{...}` tags, DeepSeek/Gemma native syntax, fenced `tool_call`/`json` blocks,
 * and direct `workspace_read(...)` function-call syntax) from raw model output.
 */
export function parseAgentToolCalls(
  text: string,
  extraToolNames?: readonly string[]
): ParsedAgentOutput {
  const extraSet = extraToolNames?.length ? new Set(extraToolNames) : undefined;
  const calls: AgentToolCall[] = [];
  let cleaned = text;

  const xmlRegex = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi;
  cleaned = cleaned.replace(xmlRegex, (fullMatch, inner: string) => {
    const parsed = tryParseToolObject(inner, extraSet);
    if (parsed) {
      calls.push(parsed);
      return '';
    }
    return fullMatch;
  });

  // 2. DeepSeek native tool-call syntax:
  //    <｜tool▁call▁begin｜>function<｜tool▁sep｜>tool_name\n```json\n{...}\n```<｜tool▁call▁end｜>
  const dsRegex =
    /<[｜|]tool[▁_]call[▁_]begin[｜|]>\s*(?:function\s*<[｜|]tool[▁_]sep[｜|]>)?\s*([a-zA-Z0-9_]+)\s*(?:```(?:json)?\s*)?(\{[\s\S]*?\})\s*(?:```)?\s*<[｜|]tool[▁_]call[▁_]end[｜|]>/gi;
  cleaned = cleaned.replace(dsRegex, (fullMatch, nameRaw: string, argsRaw: string) => {
    const name = nameRaw.trim();
    if (!isAllowedToolName(name, extraSet)) return fullMatch;
    try {
      const parsedArgs = JSON.parse(repairToolCallJson(argsRaw));
      calls.push({
        name: name as DynamicAgentToolName,
        arguments:
          parsedArgs && typeof parsedArgs === 'object' && !Array.isArray(parsedArgs)
            ? (parsedArgs as Record<string, unknown>)
            : {},
      });
      return '';
    } catch {
      return fullMatch;
    }
  });
  cleaned = cleaned.replace(/<[｜|]tool[▁_]calls[▁_](?:begin|end)[｜|]>/gi, '');

  // 3. Gemma-4 compact native tool syntax: <|call:tool_name{...}|> or call:tool_name{...}
  const gemmaRegex = /(?:<\|)?call:([a-zA-Z0-9_]+)\s*(\{[\s\S]*?\})(?:\|>)?/g;
  cleaned = cleaned.replace(gemmaRegex, (fullMatch, nameRaw: string, argsRaw: string) => {
    const name = nameRaw.trim();
    if (!isAllowedToolName(name, extraSet)) return fullMatch;
    try {
      const parsedArgs = JSON.parse(repairToolCallJson(argsRaw));
      calls.push({
        name: name as DynamicAgentToolName,
        arguments:
          parsedArgs && typeof parsedArgs === 'object' && !Array.isArray(parsedArgs)
            ? (parsedArgs as Record<string, unknown>)
            : {},
      });
      return '';
    } catch {
      return fullMatch;
    }
  });

  if (cleaned.includes('<tool_call>')) {
    const unclosedRegex = /<tool_call>\s*(\{[\s\S]*)$/i;
    cleaned = cleaned.replace(unclosedRegex, (fullMatch, inner: string) => {
      const parsed = tryParseToolObject(inner, extraSet);
      if (parsed) {
        calls.push(parsed);
        return '';
      }
      return fullMatch;
    });
  }

  if (calls.length === 0) {
    const fenceRegex = /```(?:tool_call|json)?\s*\n?(\{[\s\S]*?\})\s*\n?```/gi;
    cleaned = cleaned.replace(fenceRegex, (fullMatch, inner: string) => {
      const parsed = tryParseToolObject(inner, extraSet);
      if (parsed) {
        calls.push(parsed);
        return '';
      }
      return fullMatch;
    });
  }

  // 4. Direct Python/JS call syntax emitted by small models (e.g., workspace_read(path="..."), linux_exec("ls"))
  if (calls.length === 0) {
    const allNames = extraSet
      ? [...Array.from(VALID_TOOL_NAMES), ...Array.from(extraSet)]
      : Array.from(VALID_TOOL_NAMES);
    const toolAlt = allNames.join('|');
    const directCallRegex = new RegExp(
      `(?:\`\`\`(?:python|js|ts|tool_call)?\\s*\\n?)?\\b(${toolAlt})\\(([^\\n()]{0,360})\\)(?:\\s*\\n?\`\`\`)?`,
      'g'
    );
    cleaned = cleaned.replace(directCallRegex, (fullMatch, nameRaw: string, argBody: string) => {
      const name = nameRaw.trim() as DynamicAgentToolName;
      if (!isAllowedToolName(name, extraSet)) return fullMatch;
      const args = parseDirectCallArguments(name as AgentToolName, argBody);
      // Require at least one argument for tools that need a required parameter (avoid matching prose docs)
      const needsArg =
        name === 'workspace_read' ||
        name === 'workspace_grep' ||
        name === 'workspace_delete' ||
        name === 'linux_exec' ||
        name === 'web_search' ||
        name === 'github_fetch' ||
        name === 'github_clone';
      if (needsArg && Object.keys(args).length === 0) return fullMatch;
      calls.push({ name, arguments: args });
      return '';
    });
  }

  return {
    cleanText: cleaned.replace(/\n{3,}/g, '\n\n').trim(),
    calls,
  };
}

const SHELL_TUTORIAL_PROMPT_RE =
  /\b(how\s+(?:do\s+i|to|would\s+i)|show\s+me\s+(?:a|an|the)\s+(?:bash|shell|terminal)|explain\s+(?:this|the)\s+(?:bash|shell|command)|example\s+(?:bash|shell)?\s*command|give\s+me\s+a\s+(?:bash|shell)\s+command|what\s+(?:bash|shell)\s+command)\b/i;

const ACTIONABLE_USER_PROMPT_RE =
  /\b(review|read|open|inspect|check|list|run|exec|execute|show|find|search|grep|count|test|analyze|summarize|look\s+at|what(?:'s|\s+is)\s+in|file|folder|workspace|linux|terminal|repo|attached|upload)\b/i;

const FILE_OPEN_CMD_RE =
  /^(?:open|xdg-open|start|code|vim|vi|nano|cat|head(?:\s+-n\s*\d+)?|tail(?:\s+-n\s*\d+)?|less|more|bat|nl)\s+["']?([^\s"'|;&<>]+)["']?$/i;

const SAFE_LINUX_BINARIES = new Set([
  'ls',
  'pwd',
  'uname',
  'wc',
  'grep',
  'rg',
  'find',
  'tree',
  'stat',
  'file',
  'echo',
  'env',
  'whoami',
  'git',
  'node',
  'python',
  'python3',
  'npm',
  'npx',
  'cargo',
  'rustc',
  'df',
  'du',
  'ps',
  'head',
  'tail',
  'cat',
]);

function resolveWorkspacePathCandidate(rawPath: string, workspacePaths: readonly string[]): string {
  const cleaned = rawPath
    .trim()
    .replace(/^\/workspace\//, '')
    .replace(/^\.\//, '')
    .replace(/^\/+/, '');
  if (!cleaned) return rawPath.trim();

  const exact = workspacePaths.find((p) => p === cleaned);
  if (exact) return exact;

  const lower = cleaned.toLowerCase();
  const ciExact = workspacePaths.find((p) => p.toLowerCase() === lower);
  if (ciExact) return ciExact;

  const suffix = workspacePaths.find(
    (p) => p.toLowerCase().endsWith(`/${lower}`) || p.split('/').pop()?.toLowerCase() === lower
  );
  if (suffix) return suffix;

  return cleaned;
}

/**
 * Fallback translator for small local models (e.g., Qwen2.5-1.5B) that print a fenced
 * ```bash / ```sh command like `open roadmap.md`, `cat file.txt`, or `ls -la` instead of
 * emitting `<tool_call>...</tool_call>`. Converts actionable single-line shell blocks into
 * real `workspace_read` / `linux_exec` tool calls so the Studio executes them automatically.
 */
export function extractImplicitShellToolCalls(
  cleanText: string,
  userPrompt: string,
  workspacePaths: readonly string[]
): AgentToolCall[] {
  if (!cleanText.includes('```')) return [];
  if (SHELL_TUTORIAL_PROMPT_RE.test(userPrompt)) return [];

  const calls: AgentToolCall[] = [];
  const seen = new Set<string>();
  const wantsAction = ACTIONABLE_USER_PROMPT_RE.test(userPrompt);

  const shellFenceRegex = /```(?:bash|sh|shell|zsh|console)\s*\n([\s\S]*?)```/gi;
  let match: RegExpExecArray | null;
  while ((match = shellFenceRegex.exec(cleanText)) !== null) {
    const rawLines = match[1]
      .split('\n')
      .map((l) => l.trim().replace(/^\$\s+/, ''))
      .filter((l) => l.length > 0 && !l.startsWith('#'));

    // Skip multi-line scripts or tutorials
    if (rawLines.length === 0 || rawLines.length > 3) continue;

    for (const line of rawLines) {
      if (calls.length >= 2) break;
      if (/<[a-zA-Z0-9_.-]+>|path\/to\/|your[_-]file/i.test(line)) continue;

      const openMatch = line.match(FILE_OPEN_CMD_RE);
      if (openMatch) {
        const target = openMatch[1];
        if (!target.startsWith('-')) {
          const resolved = resolveWorkspacePathCandidate(target, workspacePaths);
          const key = `workspace_read:${resolved}`;
          if (!seen.has(key)) {
            seen.add(key);
            calls.push({ name: 'workspace_read', arguments: { path: resolved } });
          }
          continue;
        }
      }

      if (wantsAction) {
        const firstWord = line.split(/\s+/)[0]?.toLowerCase() ?? '';
        if (SAFE_LINUX_BINARIES.has(firstWord)) {
          const key = `linux_exec:${line}`;
          if (!seen.has(key)) {
            seen.add(key);
            calls.push({ name: 'linux_exec', arguments: { command: line } });
          }
        }
      }
    }
    if (calls.length >= 2) break;
  }

  return calls;
}

export interface AgentSystemPromptOptions {
  readonly modelId: string;
  readonly backend: string;
  readonly mode: 'agent' | 'ask' | 'edit';
  readonly allowOnlineTools: boolean;
  readonly enabledTools?: Readonly<Record<AgentToolName, boolean>>;
  readonly mcpTools?: readonly McpToolDefinition[];
  readonly activeFile?: { readonly path: string; readonly content: string } | null;
  readonly filePaths?: readonly string[];
  readonly activeGithubRepo?: string | null;
  readonly localFolderName?: string | null;
}

/**
 * Build a concise, fast-to-prewarm system prompt tailored for in-browser `.uor-r4` models
 * (including Gemma-4 E4B & Qwen2.5) and external OpenAI-compatible endpoints (DeepSeek, Ollama, vLLM).
 */
export function buildConvertedAgentSystemPrompt(opts: AgentSystemPromptOptions): string {
  const shortModel = opts.modelId.split('/').pop() ?? opts.modelId;
  const backendLabel =
    opts.backend === 'webgpu-popcnt'
      ? 'WebGPU countOneBits()'
      : opts.backend === 'wasm-popcnt-4x'
        ? 'WASM SIMD128 popcnt'
        : opts.backend === 'browser-endpoint'
          ? 'Local Endpoint'
          : 'JS Z/256Z popcnt';
  const envNotes: string[] = [];
  if (opts.localFolderName) envNotes.push(`local PC folder "${opts.localFolderName}"`);
  if (opts.activeGithubRepo) envNotes.push(`GitHub repo ${opts.activeGithubRepo}`);
  const envSuffix = envNotes.length > 0 ? ` Connected: ${envNotes.join(', ')}.` : '';

  const identity =
    `You are UOR-R4 (${shortModel}, ${backendLabel}) inside UOR-R4 Studio with a live Linux workspace.${envSuffix} ` +
    `Be concise, accurate, and finish every sentence cleanly.`;

  const fileListNote =
    opts.filePaths && opts.filePaths.length > 0
      ? `Workspace files: ${opts.filePaths.slice(0, 14).join(', ')}${opts.filePaths.length > 14 ? ` (+${opts.filePaths.length - 14} more)` : ''}.`
      : '';

  if (opts.mode === 'ask') {
    const activeNote = opts.activeFile
      ? `Open file (${opts.activeFile.path}):\n${opts.activeFile.content.slice(0, 500)}`
      : '';
    return [identity, fileListNote, activeNote].filter(Boolean).join('\n').trim();
  }

  const enabled = opts.enabledTools ?? getDefaultEnabledTools();
  const toolNames: string[] = [];
  if (enabled.workspace_list) toolNames.push('workspace_list({})');
  if (enabled.workspace_read) toolNames.push('workspace_read({path})');
  if (enabled.workspace_grep) toolNames.push('workspace_grep({query})');
  if (enabled.workspace_replace) toolNames.push('workspace_replace({path,target,replacement})');
  if (enabled.workspace_write) toolNames.push('workspace_write({path,content})');
  if (enabled.workspace_delete) toolNames.push('workspace_delete({path})');
  if (enabled.linux_exec) toolNames.push('linux_exec({command})');
  if (enabled.task_plan) toolNames.push('task_plan({steps})');
  if (enabled.artifact_write) toolNames.push('artifact_write({name,title,content})');
  if (enabled.github_pull) toolNames.push('github_pull({repo,branch})');
  if (enabled.github_status) toolNames.push('github_status({})');
  if (enabled.github_push) toolNames.push('github_push({message})');
  if (opts.allowOnlineTools) {
    if (enabled.web_search) toolNames.push('web_search({query})');
    if (enabled.github_fetch) toolNames.push('github_fetch({repo})');
    if (enabled.github_clone) toolNames.push('github_clone({repo})');
  }
  if (enabled.studio_view) toolNames.push('studio_view({view})');
  if (opts.mcpTools && opts.mcpTools.length > 0) {
    for (const mt of opts.mcpTools.slice(0, 12)) {
      toolNames.push(`${mt.qualifiedName}({...})`);
    }
  }

  const activeFileNote = opts.activeFile
    ? `Open file (${opts.activeFile.path}):\n${opts.activeFile.content.slice(0, 480)}`
    : '';

  return [
    identity,
    fileListNote,
    toolNames.length > 0
      ? `You HAVE direct live tool access—never say you lack tools or cannot inspect files. If file contents are already shown in the user message, read and answer directly—never print bash, open, or cat commands. To call a tool, emit ONLY: <tool_call>{"name":"workspace_read","arguments":{"path":"FILE"}}</tool_call> or <tool_call>{"name":"linux_exec","arguments":{"command":"CMD"}}</tool_call>.`
      : '',
    toolNames.length > 0 ? `Tools: ${toolNames.join(', ')}.` : '',
    activeFileNote,
  ]
    .filter((line) => line.length > 0)
    .join('\n')
    .trim();
}
