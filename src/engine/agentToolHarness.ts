/**
 * UOR-R4 Antigravity Non-Google Agentic Tool-Calling Harness
 *
 * Unified tool registry, OpenAI-compatible function schemas, resilient `<tool_call>`
 * XML + JSON parser, and pure workspace grep/replace executors shared across:
 *   1. Built-in 4D Hopf Local Agent
 *   2. Browser-loaded `.uor-r4` open-weights models (Qwen2.5-1.5B, Gemma-4 E4B)
 *   3. Local OpenAI-compatible browser endpoints (Ollama, LM Studio, vLLM, UOR-R4 nodes)
 */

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

export interface AgentToolCall {
  readonly id?: string;
  readonly name: AgentToolName;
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
    description: 'Download files from a public GitHub repository directly into the local workspace.',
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
  allowOnlineTools: boolean
): Array<{
  type: 'function';
  function: {
    name: AgentToolName;
    description: string;
    parameters: AgentToolDefinition['parameters'];
  };
}> {
  return AGENT_TOOL_REGISTRY.filter(
    (def) => enabledTools[def.name] && (!def.requiresOnline || allowOnlineTools)
  ).map((def) => ({
    type: 'function',
    function: {
      name: def.name,
      description: def.description,
      parameters: def.parameters,
    },
  }));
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

function tryParseToolObject(raw: string): AgentToolCall | null {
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
      const rawName =
        typeof parsed.name === 'string'
          ? parsed.name
          : typeof parsed.tool === 'string'
            ? parsed.tool
            : typeof parsed.function === 'string'
              ? parsed.function
              : '';
      const name = rawName.trim();
      if (!VALID_TOOL_NAMES.has(name)) continue;
      const rawArgs = parsed.arguments ?? parsed.args ?? parsed.parameters ?? {};
      const args =
        rawArgs && typeof rawArgs === 'object' && !Array.isArray(rawArgs)
          ? (rawArgs as Record<string, unknown>)
          : {};
      return { name: name as AgentToolName, arguments: args };
    } catch {
      // Try next repair candidate
    }
  }
  return null;
}

/**
 * Parse native OpenAI `message.tool_calls` array into normalized `AgentToolCall[]`.
 */
export function parseOpenAiToolCalls(rawToolCalls: unknown): AgentToolCall[] {
  if (!Array.isArray(rawToolCalls)) return [];
  const calls: AgentToolCall[] = [];
  for (const item of rawToolCalls) {
    if (!item || typeof item !== 'object') continue;
    const obj = item as {
      id?: unknown;
      function?: { name?: unknown; arguments?: unknown };
    };
    const name = typeof obj.function?.name === 'string' ? obj.function.name.trim() : '';
    if (!VALID_TOOL_NAMES.has(name)) continue;
    let args: Record<string, unknown> = {};
    const rawArgs = obj.function?.arguments;
    if (typeof rawArgs === 'string') {
      try {
        const parsed = JSON.parse(repairToolCallJson(rawArgs));
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
          args = parsed as Record<string, unknown>;
        }
      } catch {
        // fallback empty args
      }
    } else if (rawArgs && typeof rawArgs === 'object' && !Array.isArray(rawArgs)) {
      args = rawArgs as Record<string, unknown>;
    }
    calls.push({
      id: typeof obj.id === 'string' ? obj.id : undefined,
      name: name as AgentToolName,
      arguments: args,
    });
  }
  return calls;
}

/**
 * Extract structured `<tool_call>{...}</tool_call>` invocations (including unclosed trailing
 * `<tool_call>{...}` tags or fenced `tool_call`/`json` blocks) from raw model output.
 */
export function parseAgentToolCalls(text: string): ParsedAgentOutput {
  const calls: AgentToolCall[] = [];
  let cleaned = text;

  const xmlRegex = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi;
  cleaned = cleaned.replace(xmlRegex, (fullMatch, inner: string) => {
    const parsed = tryParseToolObject(inner);
    if (parsed) {
      calls.push(parsed);
      return '';
    }
    return fullMatch;
  });

  if (cleaned.includes('<tool_call>')) {
    const unclosedRegex = /<tool_call>\s*(\{[\s\S]*)$/i;
    cleaned = cleaned.replace(unclosedRegex, (fullMatch, inner: string) => {
      const parsed = tryParseToolObject(inner);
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
      const parsed = tryParseToolObject(inner);
      if (parsed) {
        calls.push(parsed);
        return '';
      }
      return fullMatch;
    });
  }

  return {
    cleanText: cleaned.replace(/\n{3,}/g, '\n\n').trim(),
    calls,
  };
}

export interface AgentSystemPromptOptions {
  readonly modelId: string;
  readonly backend: string;
  readonly mode: 'agent' | 'ask' | 'edit';
  readonly allowOnlineTools: boolean;
  readonly enabledTools?: Readonly<Record<AgentToolName, boolean>>;
  readonly activeFile?: { readonly path: string; readonly content: string } | null;
  readonly filePaths?: readonly string[];
}

/**
 * Build a concise, token-efficient system prompt tailored for in-browser and local models
 * with the full non-Google Antigravity tool suite.
 */
export function buildConvertedAgentSystemPrompt(opts: AgentSystemPromptOptions): string {
  const shortModel = opts.modelId.split('/').pop() ?? opts.modelId;
  const backendLabel =
    opts.backend === 'webgpu-popcnt'
      ? 'WebGPU countOneBits()'
      : opts.backend === 'wasm-popcnt-4x'
        ? 'WASM SIMD128 popcnt'
        : opts.backend === 'browser-endpoint'
          ? 'Local OpenAI-Compatible Endpoint'
          : 'JS Z/256Z popcnt';

  const identity =
    `You are UOR-R4, an agentic coding assistant inside UOR-R4 Studio ` +
    `(model: ${shortModel}, backend: ${backendLabel}, live 4D Hopf S^3 token tracing). ` +
    `Answer clearly and concisely without repeating yourself.`;

  if (opts.mode === 'ask') {
    const activeNote = opts.activeFile
      ? `\nOpen file (${opts.activeFile.path}):\n${opts.activeFile.content.slice(0, 600)}`
      : '';
    return `${identity}${activeNote}`;
  }

  const enabled = opts.enabledTools ?? getDefaultEnabledTools();
  const toolLines: string[] = [];
  if (enabled.workspace_list) toolLines.push('workspace_list({"prefix":"..."})');
  if (enabled.workspace_read) toolLines.push('workspace_read({"path":"...","startLine":1,"endLine":60})');
  if (enabled.workspace_grep) toolLines.push('workspace_grep({"query":"..."})');
  if (enabled.workspace_replace) toolLines.push('workspace_replace({"path":"...","target":"...","replacement":"..."})');
  if (enabled.workspace_write) toolLines.push('workspace_write({"path":"...","content":"..."})');
  if (enabled.workspace_delete) toolLines.push('workspace_delete({"path":"..."})');
  if (enabled.linux_exec) toolLines.push('linux_exec({"command":"..."})');
  if (enabled.task_plan) toolLines.push('task_plan({"steps":[{"title":"...","status":"in_progress"}]})');
  if (enabled.artifact_write) toolLines.push('artifact_write({"name":"plan.md","title":"...","content":"..."})');
  if (opts.allowOnlineTools) {
    if (enabled.web_search) toolLines.push('web_search({"query":"..."})');
    if (enabled.github_fetch) toolLines.push('github_fetch({"repo":"owner/name"})');
    if (enabled.github_clone) toolLines.push('github_clone({"repo":"owner/name"})');
  }
  if (enabled.studio_view) toolLines.push('studio_view({"view":"agent|files|models|traces|api"})');

  const activeFileNote = opts.activeFile
    ? `\nOpen file (${opts.activeFile.path}):\n${opts.activeFile.content.slice(0, 650)}`
    : '';

  return [
    identity,
    toolLines.length > 0 ? `Tools available: ${toolLines.join(', ')}.` : '',
    toolLines.length > 0
      ? 'Invoke tools only when needed using: <tool_call>{"name":"workspace_grep","arguments":{"query":"Hopf"}}</tool_call>'
      : '',
    activeFileNote,
  ]
    .filter((line) => line.length > 0)
    .join('\n')
    .trim();
}
