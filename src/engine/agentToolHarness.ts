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
import { sanitizeLinuxCommand } from './linuxRpcBridge.ts';
import { parsePythonCommand } from './unifiedShellRouting.ts';

export type AgentToolName =
  | 'workspace_list'
  | 'workspace_read'
  | 'workspace_grep'
  | 'workspace_write'
  | 'workspace_replace'
  | 'workspace_delete'
  | 'linux_exec'
  | 'python_exec'
  | 'task_plan'
  | 'update_focus'
  | 'ask_question'
  | 'schedule_task'
  | 'artifact_write'
  | 'web_search'
  | 'github_fetch'
  | 'github_clone'
  | 'github_pull'
  | 'github_status'
  | 'github_push'
  | 'github_create_branch'
  | 'github_list_prs'
  | 'github_create_pr'
  | 'github_merge_pr'
  | 'spawn_subagent'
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

export interface StudioSubagentRecord {
  readonly id: string;
  readonly role: string;
  readonly prompt: string;
  readonly status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled';
  readonly startedAt: number;
  readonly finishedAt?: number;
  readonly summary: string;
  readonly output?: string;
  readonly toolCount: number;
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
    sampleArgs: { path: 'CHARTER.md', target: 'UOR-R4', replacement: 'UOR-R4' },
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
    label: 'Run Linux 6.18.7 Command',
    category: 'shell',
    description:
      'Execute a real 100% client-side command inside the fast-boot x86 Linux 6.18.7 VM with /workspace mounted. Includes POSIX shell/pipes, Python 3.12 + pip/pytest, C99 cc/gcc, make, jq, curl, vi, and standard coreutils. Zero server shells.',
    requiresReviewInSafeMode: true,
    sampleArgs: { command: 'uname -sr && python3 --version && ls -la /workspace/' },
    parameters: {
      type: 'object',
      properties: {
        command: {
          type: 'string',
          description:
            'Shell command to execute inside Linux 6.18.7 (supports pipes, redirections, python3, pip install, pytest, cc/gcc, make, git, jq, curl, and standard POSIX tools)',
        },
        cwd: { type: 'string', description: 'Optional working directory (default /workspace)' },
      },
      required: ['command'],
    },
  },
  {
    name: 'python_exec',
    label: 'Run Python 3.12 Scratchpad',
    category: 'shell',
    description:
      'Execute multiline Python 3.12 code in a persistent /workspace scratchpad container (numpy/math/json/csv/matplotlib/pytest when installed), capture stdout/stderr, and auto-publish .scratch/*.svg or *.html plot artifacts without polluting git commits.',
    requiresReviewInSafeMode: false,
    sampleArgs: {
      code: 'import math, sys\nprint("Python", sys.version.split()[0], "pi=", round(math.pi, 6))',
    },
    parameters: {
      type: 'object',
      properties: {
        code: {
          type: 'string',
          description: 'Multiline Python 3.12 script to run in /workspace (.scratch files are excluded from GitHub commits)',
        },
        cwd: { type: 'string', description: 'Optional working directory (default /workspace)' },
      },
      required: ['code'],
    },
  },
  {
    name: 'task_plan',
    label: 'Update Task Plan',
    category: 'planning',
    description: 'Publish or update a live step-by-step task checklist in the workspace.',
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
    name: 'spawn_subagent',
    label: 'Spawn Background Subagent',
    category: 'planning',
    description:
      'Launch an isolated background subagent worker with a specific role (e.g. Researcher, Code Reviewer, Planner) to inspect workspace files or summarize findings in parallel inside the Tasks panel.',
    requiresReviewInSafeMode: false,
    sampleArgs: {
      role: 'Researcher',
      prompt: 'Inspect the engine files and summarize how Hopf Q8 projections work.',
    },
    parameters: {
      type: 'object',
      properties: {
        role: { type: 'string', description: 'Short 1-3 word worker role, e.g. Researcher or Code Reviewer' },
        prompt: { type: 'string', description: 'Focused assignment for the background subagent' },
      },
      required: ['role', 'prompt'],
    },
  },
  {
    name: 'update_focus',
    label: 'Update Live Focus',
    category: 'planning',
    description:
      'Publish a concise 3-8 word present-participle phase label shown to the user while low-level tool actions stay collapsed (e.g. "Inspecting Hopf kernel math").',
    requiresReviewInSafeMode: false,
    sampleArgs: { focus: 'Inspecting workspace kernel implementation' },
    parameters: {
      type: 'object',
      properties: {
        focus: { type: 'string', description: 'Concise present-participle phrase describing current phase' },
      },
      required: ['focus'],
    },
  },
  {
    name: 'ask_question',
    label: 'Ask Decision Question',
    category: 'planning',
    description:
      'Present structured multiple-choice clarification cards to the user and pause cleanly for selection.',
    requiresReviewInSafeMode: false,
    sampleArgs: {
      questions: [
        {
          question: 'Which weight code should we benchmark?',
          options: ['(Recommended) Hopf 2I (3.00 bpw)', 'E8 v10 (2.75 bpw)'],
          is_multi_select: false,
        },
      ],
    },
    parameters: {
      type: 'object',
      properties: {
        questions: {
          type: 'array',
          description: '1 to 4 decision questions with 2-6 options each',
          items: {
            type: 'object',
            properties: {
              question: { type: 'string' },
              options: { type: 'array', items: { type: 'string' } },
              is_multi_select: { type: 'boolean' },
            },
            required: ['question', 'options'],
          },
        },
      },
      required: ['questions'],
    },
  },
  {
    name: 'schedule_task',
    label: 'Schedule Background Task',
    category: 'planning',
    description:
      'Create a one-shot timer or recurring background prompt schedule (e.g. "in 5m Check build", "every 10m Summarize status").',
    requiresReviewInSafeMode: false,
    sampleArgs: { schedule: 'every 10m Summarize workspace status and pending edits' },
    parameters: {
      type: 'object',
      properties: {
        schedule: { type: 'string', description: 'Schedule spec: in <N><s|m|h> <prompt> or every <N><s|m|h> <prompt>' },
      },
      required: ['schedule'],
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
    description:
      'Search live open-web CORS sources (Wikipedia REST, Hacker News Algolia, and GitHub Repositories — zero API keys) when Web is enabled.',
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
    sampleArgs: { repo: 'Casey-allard/R4' },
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
    sampleArgs: { repo: 'Casey-allard/R4', maxFiles: 6 },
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
    sampleArgs: { repo: 'Casey-allard/R4', branch: 'main' },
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
    description:
      'Compare the active workspace against the pulled GitHub snapshot and list real A/M/D file changes (excluding .scratch/).',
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
    description:
      'Stage non-scratch workspace changes (A/M/D), create an atomic GitHub commit via Git Data API, and push to an existing or new branch.',
    requiresReviewInSafeMode: true,
    requiresOnline: true,
    sampleArgs: { message: 'Update implementation from UOR-R4 Studio' },
    parameters: {
      type: 'object',
      properties: {
        message: { type: 'string', description: 'Git commit message' },
        branch: { type: 'string', description: 'Target branch name (creates branch if new)' },
        dir: { type: 'string', description: 'Optional relative repo directory inside the workspace' },
      },
      required: ['message'],
    },
  },
  {
    name: 'github_create_branch',
    label: 'Create GitHub Branch',
    category: 'open-web',
    description:
      'Create a new branch on the connected GitHub repository from a base branch (defaults to active/default branch) using pure-browser REST.',
    requiresReviewInSafeMode: false,
    requiresOnline: true,
    sampleArgs: {
      branch: 'feat/studio-change',
      from_branch: 'main',
    },
    parameters: {
      type: 'object',
      properties: {
        branch: { type: 'string', description: 'New branch name (e.g. feat/hopf-update)' },
        from_branch: { type: 'string', description: 'Optional base branch to branch off (defaults to active/default branch)' },
        repo: { type: 'string', description: 'Optional owner/repo slug (defaults to active connected repo)' },
      },
      required: ['branch'],
    },
  },
  {
    name: 'github_list_prs',
    label: 'List GitHub Pull Requests',
    category: 'open-web',
    description:
      'List open or closed Pull Requests on the active or specified GitHub repository, including PR numbers, head/base branches, and URLs.',
    requiresReviewInSafeMode: false,
    requiresOnline: true,
    sampleArgs: {
      repo: 'Casey-allard/R4',
      state: 'open',
    },
    parameters: {
      type: 'object',
      properties: {
        repo: { type: 'string', description: 'Optional owner/repo slug (defaults to active connected repo)' },
        state: { type: 'string', enum: ['open', 'closed', 'all'], description: 'Filter PRs by state' },
      },
    },
  },
  {
    name: 'github_create_pr',
    label: 'Create GitHub Pull Request',
    category: 'open-web',
    description:
      'Open a real GitHub Pull Request from a pushed head branch to a base branch using the connected GitHub token.',
    requiresReviewInSafeMode: true,
    requiresOnline: true,
    sampleArgs: {
      title: 'feat: update module from UOR-R4 Studio',
      head: 'feat/studio-update',
      base: 'main',
      body: 'Automated PR created from UOR-R4 Studio.',
    },
    parameters: {
      type: 'object',
      properties: {
        title: { type: 'string', description: 'Pull Request title' },
        head: { type: 'string', description: 'Head branch name containing pushed commits' },
        base: { type: 'string', description: 'Base branch to merge into (defaults to repo default branch)' },
        body: { type: 'string', description: 'Pull Request description in Markdown' },
        repo: { type: 'string', description: 'Optional owner/repo slug (defaults to active connected repo)' },
        draft: { type: 'boolean', description: 'Whether to open as a draft PR' },
      },
      required: ['title', 'head'],
    },
  },
  {
    name: 'github_merge_pr',
    label: 'Merge GitHub Pull Request',
    category: 'open-web',
    description:
      'Merge an open GitHub Pull Request via GitHub REST API using squash, merge commit, or rebase.',
    requiresReviewInSafeMode: true,
    requiresOnline: true,
    sampleArgs: {
      pull_number: 1,
      merge_method: 'squash',
    },
    parameters: {
      type: 'object',
      properties: {
        pull_number: { type: 'number', description: 'Pull Request number to merge' },
        merge_method: { type: 'string', enum: ['squash', 'merge', 'rebase'], description: 'Merge strategy (default: squash)' },
        commit_title: { type: 'string', description: 'Optional custom merge commit title' },
        repo: { type: 'string', description: 'Optional owner/repo slug (defaults to active connected repo)' },
      },
      required: ['pull_number'],
    },
  },
  {
    name: 'studio_view',
    label: 'Switch Studio View',
    category: 'studio',
    description: 'Switch the active Antigravity Studio view (agent, files, traces, telemetry, or scoreboard).',
    requiresReviewInSafeMode: false,
    sampleArgs: { view: 'files' },
    parameters: {
      type: 'object',
      properties: {
        view: { type: 'string', enum: ['agent', 'files', 'traces', 'telemetry', 'scoreboard'] },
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
  // If content grep had 0 hits, check if the query was a file path or filename pattern (e.g. `src/engine/hopf_.*.ts`)
  if (matches.length === 0) {
    for (const file of files) {
      if (prefix && !file.path.startsWith(prefix)) continue;
      if (matcher.test(file.path)) {
        const firstLine = file.content.split('\n')[0]?.trim().slice(0, 120) ?? '';
        matches.push({
          path: file.path,
          line: 1,
          preview: `[path match] ${firstLine}`,
        });
        if (matches.length >= maxMatches) return matches;
      }
    }
  }
  return matches;
}

/**
 * Pure surgical file replacement helper (Antigravity `replace_file_content` equivalent).
 * Tries exact substring matching first, then safely falls back to CRLF / trailing-whitespace
 * normalized line matching only when unambiguous (unique match, or `replaceAll = true`).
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
  if (content.includes(target)) {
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

  const usesCrlf = /\r\n/.test(content);
  const eol = usesCrlf ? '\r\n' : '\n';
  const normContent = content.replace(/\r\n/g, '\n');
  const normTarget = target.replace(/\r\n/g, '\n');
  const normReplacement = replacement.replace(/\r\n/g, '\n');

  if (normContent.includes(normTarget)) {
    const parts = normContent.split(normTarget);
    if (replaceAll || parts.length === 2) {
      const joined = replaceAll
        ? parts.join(normReplacement)
        : parts[0] + normReplacement + parts.slice(1).join(normTarget);
      return {
        ok: true,
        nextContent: usesCrlf ? joined.replace(/\n/g, '\r\n') : joined,
        replacements: replaceAll ? parts.length - 1 : 1,
      };
    }
  }

  const origLines = normContent.split('\n');
  const trimmedOrigLines = origLines.map((l) => l.replace(/[ \t]+$/, ''));
  const targetLines = normTarget.split('\n').map((l) => l.replace(/[ \t]+$/, ''));
  if (targetLines.length > 0 && targetLines.some((l) => l.length > 0)) {
    const matchStarts: number[] = [];
    for (let i = 0; i <= trimmedOrigLines.length - targetLines.length; i++) {
      let matched = true;
      for (let k = 0; k < targetLines.length; k++) {
        if (trimmedOrigLines[i + k] !== targetLines[k]) {
          matched = false;
          break;
        }
      }
      if (matched) {
        matchStarts.push(i);
        i += targetLines.length - 1;
      }
    }
    if (matchStarts.length === 1 || (matchStarts.length > 1 && replaceAll)) {
      const repLines = normReplacement.split('\n');
      const rebuilt: string[] = [];
      let cursor = 0;
      for (const start of matchStarts) {
        for (let k = cursor; k < start; k++) rebuilt.push(origLines[k]);
        for (const r of repLines) rebuilt.push(r);
        cursor = start + targetLines.length;
      }
      for (let k = cursor; k < origLines.length; k++) rebuilt.push(origLines[k]);
      return {
        ok: true,
        nextContent: rebuilt.join(eol),
        replacements: matchStarts.length,
      };
    }
    if (matchStarts.length > 1 && !replaceAll) {
      return {
        ok: false,
        error: 'Target substring matched multiple places after whitespace normalization; provide more context or set replaceAll=true.',
      };
    }
  }

  return { ok: false, error: 'Target substring was not found in the file.' };
}

/**
 * Normalize raw `task_plan` step arguments into a valid Antigravity checklist.
 */
export function normalizeTaskSteps(rawSteps: unknown): AgentTaskStep[] {
  if (!Array.isArray(rawSteps)) return [];
  const validStatuses = new Set(['pending', 'in_progress', 'done', 'failed']);
  const out: AgentTaskStep[] = [];
  for (const item of rawSteps) {
    if (typeof item === 'string') {
      const title = item.trim();
      if (title) out.push({ title: title.slice(0, 120), status: 'pending' });
      continue;
    }
    if (!item || typeof item !== 'object') continue;
    const obj = item as { title?: unknown; step?: unknown; text?: unknown; status?: unknown };
    const title =
      typeof obj.title === 'string'
        ? obj.title.trim()
        : typeof obj.step === 'string'
          ? obj.step.trim()
          : typeof obj.text === 'string'
            ? obj.text.trim()
            : '';
    if (!title) continue;
    const status =
      typeof obj.status === 'string' && validStatuses.has(obj.status)
        ? (obj.status as AgentTaskStep['status'])
        : 'pending';
    out.push({ title: title.slice(0, 120), status });
  }
  return out.slice(0, 12);
}

const PLACEHOLDER_TASK_TITLE_RE =
  /^(?:(?:step|task|item|action|todo|checklist(?:\s+item)?|optimization|point)\s*#?\d*\.?:?|\.\.\.|tbd|placeholder)$/i;

/**
 * Returns true when a checklist step title is an empty/generic placeholder such as
 * `"Step 1"`, `"Step 2"`, `"Task 1"`, `"TODO"`, or `"..."` rather than a real actionable step.
 */
export function isPlaceholderTaskStepTitle(title: string): boolean {
  const t = title.trim();
  if (t.length < 8) return true;
  return PLACEHOLDER_TASK_TITLE_RE.test(t);
}

/**
 * Returns true when a `task_plan` step list consists only of generic placeholder titles
 * (or has no meaningful non-placeholder items).
 */
export function areTaskStepsPlaceholders(steps: readonly AgentTaskStep[]): boolean {
  if (steps.length === 0) return true;
  const meaningful = steps.filter((s) => !isPlaceholderTaskStepTitle(s.title));
  return meaningful.length === 0;
}

/**
 * Returns true when `\b`, `\f`, `\n`, `\r`, or `\t` inside a JSON string emitted by an LLM
 * is actually the start of a LaTeX math command (`\times`, `\to`, `\theta`, `\text`, `\frac`,
 * `\forall`, `\beta`, `\begin`, `\right`, `\rho`, `\nabla`, `\neq`, etc.) rather than a JSON
 * control-character escape.
 */
function isLatexControlEscape(next: string, afterNext: string): boolean {
  switch (next) {
    case 't':
      return (
        /^(?:imes|heta|ext(?:bf|it|rm|sf|tt)?|au|an(?:h)?|ilde|op|riangle(?:left|right|q)?|frac|iny|herefore|hick(?:approx|sim)|race|ranspose|wohead(?:rightarrow|leftarrow))(?![A-Za-z])/.test(
          afterNext
        ) || /^o(?=\s|\\|[A-Z0-9({])/.test(afterNext)
      );
    case 'f':
      return /^(?:rac|orall|lat|rown|rak|box)(?![A-Za-z])/.test(afterNext);
    case 'b':
      return /^(?:eta|egin|ar|inom|oldsymbol|oxed|ullet|ot|owtie|ackslash|ecause|etween|ig(?:g|l|r|gl|gr|cup|cap|oplus|otimes|vee|wedge|sqcup|odot|uplus)?)(?![A-Za-z])/.test(
        afterNext
      );
    case 'r':
      return /^(?:ight(?:arrow|leftharpoons|harpoonup|harpoondown|rightarrows)?|ho|angle|ceil|floor|brace|brack|vert|Vert)(?![A-Za-z])/.test(
        afterNext
      );
    case 'n':
      return /^(?:abla|eq|otin|eg|less|gtr|leq|geq|mid|parallel|subset|supset|subseteq|supseteq|vdash|Vdash|models|sim|cong|approx|equiv|rightarrow|leftarrow|leftrightarrow|Rightarrow|Leftarrow|Leftrightarrow|atural|olimits|onumber)(?![A-Za-z])/.test(
        afterNext
      );
    default:
      return false;
  }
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

  // Quote unquoted JS object keys, escape raw control chars & invalid backslash escapes (e.g. LaTeX `\(`, `\)`, `\times`) inside strings
  let quotedKeys = '';
  let inQuote = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (inQuote) {
      if (ch === '\\') {
        const next = s[i + 1];
        if (next === undefined) {
          quotedKeys += '\\\\';
        } else if (
          (next === 'b' || next === 'f' || next === 'n' || next === 'r' || next === 't') &&
          isLatexControlEscape(next, s.slice(i + 2))
        ) {
          // Single-backslash LaTeX command (e.g. `\times`, `\frac`, `\beta`, `\right`, `\nabla`) -> preserve literal backslash
          quotedKeys += '\\\\' + next;
          i++;
        } else if (
          next === '"' ||
          next === '\\' ||
          next === '/' ||
          next === 'b' ||
          next === 'f' ||
          next === 'n' ||
          next === 'r' ||
          next === 't' ||
          (next === 'u' && /^[0-9a-fA-F]{4}/.test(s.slice(i + 2, i + 6)))
        ) {
          quotedKeys += ch + next;
          i++;
        } else {
          // Invalid JSON escape (e.g. `\(`, `\)`, `\S`, `\d`) -> double-escape backslash
          quotedKeys += '\\\\' + next;
          i++;
        }
      } else if (ch === '"') {
        inQuote = false;
        quotedKeys += ch;
      } else if (ch === '\n') {
        quotedKeys += '\\n';
      } else if (ch === '\r') {
        quotedKeys += '\\r';
      } else if (ch === '\t') {
        quotedKeys += '\\t';
      } else {
        quotedKeys += ch;
      }
      continue;
    }
    if (ch === '"') {
      inQuote = true;
      quotedKeys += ch;
      continue;
    }
    if (ch === '{' || ch === ',') {
      quotedKeys += ch;
      const rest = s.slice(i + 1);
      const keyMatch = /^(\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)/.exec(rest);
      if (keyMatch) {
        quotedKeys += `${keyMatch[1]}"${keyMatch[2]}"${keyMatch[3]}`;
        i += keyMatch[0].length;
      }
      continue;
    }
    quotedKeys += ch;
  }
  s = quotedKeys;

  s = s.replace(/,\s*([}\]])/g, '$1');

  const countBalance = (input: string) => {
    let d = 0;
    let str = false;
    let esc = false;
    for (let i = 0; i < input.length; i++) {
      const ch = input[i];
      if (esc) {
        esc = false;
        continue;
      }
      if (str) {
        if (ch === '\\') esc = true;
        else if (ch === '"') str = false;
        continue;
      }
      if (ch === '"') str = true;
      else if (ch === '{') d++;
      else if (ch === '}') d--;
    }
    return { depth: d, inStr: str };
  };

  let bal = countBalance(s);
  // Fix small-model transposition where closing braces are placed just before the final quote: `...text.}}"` -> `...text."}}`
  if (!bal.inStr && bal.depth > 0) {
    const swappedClose = /(\}+)"\s*$/.exec(s);
    if (swappedClose && swappedClose[1].length <= bal.depth) {
      s = `${s.slice(0, swappedClose.index)}"${swappedClose[1]}`;
      bal = countBalance(s);
    }
  }

  if (bal.inStr) s += '"';
  let depth = bal.depth;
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

const TOOL_NAME_ALIASES: Record<string, AgentToolName> = {
  workspace_search: 'workspace_grep',
  search_workspace: 'workspace_grep',
  search_workspace_files: 'workspace_grep',
  grep_workspace: 'workspace_grep',
  search_files: 'workspace_grep',
  find_in_files: 'workspace_grep',
  find_files: 'workspace_grep',
  fs_grep: 'workspace_grep',
  fs_search: 'workspace_grep',
  grep: 'workspace_grep',
  read_file: 'workspace_read',
  open_file: 'workspace_read',
  view_file: 'workspace_read',
  get_file: 'workspace_read',
  fs_read: 'workspace_read',
  read_workspace: 'workspace_read',
  read_workspace_file: 'workspace_read',
  list_files: 'workspace_list',
  list_workspace: 'workspace_list',
  list_workspace_files: 'workspace_list',
  list_dir: 'workspace_list',
  list_directory: 'workspace_list',
  fs_list: 'workspace_list',
  ls_workspace: 'workspace_list',
  write_file: 'workspace_write',
  save_file: 'workspace_write',
  create_file: 'workspace_write',
  fs_write: 'workspace_write',
  write_workspace: 'workspace_write',
  write_workspace_file: 'workspace_write',
  edit_file: 'workspace_replace',
  replace_in_file: 'workspace_replace',
  replace_workspace_file: 'workspace_replace',
  edit_workspace_file: 'workspace_replace',
  fs_replace: 'workspace_replace',
  fs_edit: 'workspace_replace',
  delete_file: 'workspace_delete',
  remove_file: 'workspace_delete',
  rm_file: 'workspace_delete',
  fs_delete: 'workspace_delete',
  delete_workspace_file: 'workspace_delete',
  run_shell: 'linux_exec',
  run_command: 'linux_exec',
  shell_exec: 'linux_exec',
  mvm_exec: 'linux_exec',
  mvm: 'linux_exec',
  bash: 'linux_exec',
  sh: 'linux_exec',
  shell: 'linux_exec',
  exec: 'linux_exec',
  terminal: 'linux_exec',
  run_js_sandbox: 'linux_exec',
  js_sandbox: 'linux_exec',
  run_js: 'linux_exec',
  execute_js: 'linux_exec',
  eval_js: 'linux_exec',
  run_javascript: 'linux_exec',
  python: 'python_exec',
  python3: 'python_exec',
  run_python: 'python_exec',
  execute_python: 'python_exec',
  eval_python: 'python_exec',
  py_exec: 'python_exec',
  code_interpreter: 'python_exec',
  create_branch: 'github_create_branch',
  new_branch: 'github_create_branch',
  git_branch: 'github_create_branch',
  list_prs: 'github_list_prs',
  github_prs: 'github_list_prs',
  list_pull_requests: 'github_list_prs',
  create_pr: 'github_create_pr',
  open_pr: 'github_create_pr',
  github_pr: 'github_create_pr',
  create_pull_request: 'github_create_pr',
  merge_pr: 'github_merge_pr',
  merge_pull_request: 'github_merge_pr',
  clone_repo: 'github_clone',
  git_clone: 'github_clone',
  write_artifact: 'artifact_write',
  create_artifact: 'artifact_write',
  subagent: 'spawn_subagent',
  delegate: 'spawn_subagent',
  invoke_subagent: 'spawn_subagent',
  focus: 'update_focus',
  set_focus: 'update_focus',
  ask: 'ask_question',
  clarify: 'ask_question',
  schedule: 'schedule_task',
  cron: 'schedule_task',
  timer: 'schedule_task',
  search_web: 'web_search',
};

function singleQuoteShellArg(value: string): string {
  return `'${value.replace(/'/g, "'\\''")}'`;
}

function stripCodeFence(val: string): string {
  const trimmed = val.trim();
  const match = /^```(?:[a-zA-Z0-9_-]+)?\s*\n([\s\S]*?)```$/.exec(trimmed);
  return match ? match[1].trim() : trimmed;
}

function buildNodeSandboxCommand(code: string): string {
  const trimmed = code.trim();
  const wrapper = `const __r = (() => {\n${trimmed}\n})(); if (__r !== undefined) console.log(typeof __r === 'object' ? JSON.stringify(__r, null, 2) : __r);`;
  return `node -e ${singleQuoteShellArg(wrapper)}`;
}

const PURE_SHELL_COMMAND_HEADS = new Set([
  'ls',
  'uname',
  'pwd',
  'cat',
  'find',
  'rg',
  'tree',
  'echo',
  'env',
  'whoami',
  'wc',
  'head',
  'tail',
  'grep',
  'mkdir',
  'rm',
  'cp',
  'mv',
  'touch',
  'sh',
  'bash',
  'node',
  'cc',
  'gcc',
  'make',
  'git',
  'jq',
  'curl',
  'wget',
  'df',
  'du',
  'ps',
  'stat',
  'id',
  'date',
  'which',
  'awk',
  'sed',
  'sort',
  'uniq',
  'diff',
]);

function looksLikePythonCode(src: string): boolean {
  const cleaned = stripCodeFence(src).trim();
  if (!cleaned) return false;
  if (/^(?:#!\/bin\/sh|#!\/usr\/bin\/env\s+(?:bash|sh))\b/m.test(cleaned)) return false;
  if (/\b(?:const|let|var|function)\s+\w+|console\.log\s*\(|=>/.test(cleaned)) return false;
  const firstCodeLine =
    cleaned
      .split('\n')
      .map((l) => l.trim())
      .find((l) => l.length > 0 && !l.startsWith('#')) ?? '';
  if (!firstCodeLine) return false;
  return (
    /^(?:import\s+[A-Za-z_]|from\s+[A-Za-z_.0-9]+\s+import\s+|def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(|async\s+def\s+|class\s+[A-Za-z_][A-Za-z0-9_]*[\s:(]|print\s*\(|with\s+open\s*\(|for\s+[A-Za-z_][A-Za-z0-9_]*\s+in\s+)/.test(
      firstCodeLine
    ) && !/&&|\|\||;\s*(?:ls|echo|cat|grep|find)\b/.test(firstCodeLine)
  );
}

function cleanWorkspacePrefixArg(raw: unknown): string | undefined {
  if (typeof raw !== 'string') return undefined;
  const trimmed = raw.trim().replace(/^\/workspace\/?/, '').replace(/^\.\//, '').replace(/^\/+/, '');
  if (!trimmed || trimmed === '.') return undefined;
  return trimmed;
}

function repairBrokenExtensionSpaces(raw: string): string {
  return raw.replace(
    /\.\s+(tsx?|jsx?|mjs|cjs|mts|cts|json|py|md|rs|cu|cuh|css|html|sh|ya?ml|toml)\b/gi,
    '.$1'
  );
}

/**
 * Normalizes argument keys and payloads emitted by Gemma-4 / Qwen / DeepSeek tool aliases
 * into the exact parameter schema expected by UOR-R4 Studio's tool executor.
 */
function normalizeResolvedToolCall(
  name: DynamicAgentToolName,
  rawArgs: Record<string, unknown>
): AgentToolCall {
  const args: Record<string, unknown> = { ...rawArgs };

  if (name === 'workspace_list') {
    const rawPrefix = args.prefix ?? args.dir ?? args.directory ?? args.path ?? args.folder;
    const cleanPrefix = cleanWorkspacePrefixArg(rawPrefix);
    if (cleanPrefix) {
      args.prefix = cleanPrefix;
    } else {
      delete args.prefix;
    }
  } else if (
    name === 'workspace_read' ||
    name === 'workspace_write' ||
    name === 'workspace_replace' ||
    name === 'workspace_delete'
  ) {
    if (typeof args.path !== 'string' || !args.path.trim()) {
      const altPath =
        args.file ?? args.filename ?? args.file_path ?? args.filepath ?? args.target_file;
      if (typeof altPath === 'string' && altPath.trim()) {
        args.path = repairBrokenExtensionSpaces(altPath.trim());
      }
    } else {
      args.path = repairBrokenExtensionSpaces(args.path.trim());
    }
    if (name === 'workspace_read') {
      if (args.startLine === undefined) {
        const altStart = args.start_line ?? args.from_line ?? args.line_start;
        if (altStart !== undefined) args.startLine = Number(altStart);
      }
      if (args.endLine === undefined) {
        const altEnd = args.end_line ?? args.to_line ?? args.line_end;
        if (altEnd !== undefined) args.endLine = Number(altEnd);
      }
    }
    if (name === 'workspace_write' && typeof args.content !== 'string') {
      const altContent =
        args.file_content ?? args.value ?? args.data ?? args.body ?? args.text ?? args.code ?? args.markdown;
      if (typeof altContent === 'string') {
        args.content = altContent;
      }
    }
    if (name === 'workspace_replace') {
      if (typeof args.target !== 'string') {
        const altTarget =
          args.old_text ??
          args.old ??
          args.before ??
          args.match ??
          args.old_str ??
          args.old_string ??
          args.find ??
          args.search;
        if (typeof altTarget === 'string') args.target = altTarget;
      }
      if (typeof args.replacement !== 'string') {
        const altRep =
          args.new_text ??
          args.new ??
          args.after ??
          args.with ??
          args.new_str ??
          args.new_string ??
          args.replace;
        if (typeof altRep === 'string') args.replacement = altRep;
      }
      if (args.replaceAll === undefined) {
        const altAll = args.replace_all ?? args.all ?? args.global;
        if (altAll !== undefined) args.replaceAll = Boolean(altAll);
      }
    }
  } else if (name === 'workspace_grep' || name === 'web_search') {
    if (typeof args.query !== 'string' || !args.query.trim()) {
      const altQuery = args.pattern ?? args.q ?? args.search ?? args.text ?? args.keyword;
      if (typeof altQuery === 'string' && altQuery.trim()) {
        args.query = altQuery.trim();
      }
    }
    if (name === 'workspace_grep') {
      if (typeof args.pathPrefix !== 'string' || !args.pathPrefix.trim()) {
        const altPrefix = cleanWorkspacePrefixArg(
          args.path_prefix ?? args.path ?? args.dir ?? args.directory ?? args.folder ?? args.prefix
        );
        if (altPrefix) args.pathPrefix = altPrefix;
      }
      if (args.caseSensitive === undefined && args.case_sensitive !== undefined) {
        args.caseSensitive = Boolean(args.case_sensitive);
      }
    }
  } else if (name === 'linux_exec') {
    if (typeof args.command !== 'string' || !args.command.trim()) {
      if (Array.isArray(args.commands)) {
        const joined = args.commands
          .map((item) => String(item ?? '').trim())
          .filter(Boolean)
          .join(' && ');
        if (joined) args.command = joined;
      } else {
        const altCmd =
          args.cmd ?? args.script ?? args.shell ?? args.bash ?? args.sh ?? args.input;
        if (typeof altCmd === 'string' && altCmd.trim()) {
          args.command = altCmd.trim();
        } else if (typeof args.code === 'string' && args.code.trim()) {
          const codeStr = stripCodeFence(args.code);
          if (looksLikePythonCode(codeStr)) {
            return {
              name: 'python_exec',
              arguments: {
                code: codeStr,
                ...(typeof args.cwd === 'string' ? { cwd: args.cwd } : {}),
              },
            };
          }
          args.command = buildNodeSandboxCommand(args.code);
        }
      }
    }
    if (typeof args.command === 'string') {
      const strippedCmd = stripCodeFence(args.command);
      if (strippedCmd.includes('\n') && looksLikePythonCode(strippedCmd)) {
        return {
          name: 'python_exec',
          arguments: {
            code: strippedCmd,
            ...(typeof args.cwd === 'string' ? { cwd: args.cwd } : {}),
          },
        };
      }
      const sanitized = sanitizeLinuxCommand(strippedCmd);
      args.command = sanitized;
      if (!/[|;&<>]/.test(sanitized)) {
        const wsListMatch = /^workspace_list(?:\s+["']?([^\s"']+)["']?)?$/i.exec(sanitized);
        if (wsListMatch) {
          const cleanPrefix = cleanWorkspacePrefixArg(wsListMatch[1]);
          return {
            name: 'workspace_list',
            arguments: cleanPrefix ? { prefix: cleanPrefix } : {},
          };
        }
        if (/^workspace_read\s+/i.test(sanitized)) {
          const rest = repairBrokenExtensionSpaces(sanitized.replace(/^workspace_read\s+/i, '').trim());
          const flagTokens = rest.match(/"[^"]*"|'[^']*'|\S+/g) ?? [];
          const cleanTokens: string[] = [];
          for (const rawTok of flagTokens) {
            const tok = rawTok.replace(/^["']|["']$/g, '');
            if (!tok) continue;
            if (/^-(?:p|f)$|^--(?:path|file)$/i.test(tok)) continue;
            if (/^--(?:path|file)=(.+)$/i.test(tok)) {
              const eqVal = tok.replace(/^--(?:path|file)=/i, '').trim();
              if (eqVal) cleanTokens.push(eqVal);
              continue;
            }
            cleanTokens.push(tok);
          }
          if (cleanTokens.length > 0) {
            const rawTarget = cleanTokens[0];
            const readArgs: Record<string, unknown> = {
              path: cleanWorkspacePrefixArg(rawTarget) ?? rawTarget,
            };
            if (cleanTokens[1] && /^\d+$/.test(cleanTokens[1])) {
              readArgs.startLine = Number(cleanTokens[1]);
            }
            if (cleanTokens[2] && /^\d+$/.test(cleanTokens[2])) {
              readArgs.endLine = Number(cleanTokens[2]);
            }
            return { name: 'workspace_read', arguments: readArgs };
          }
        }
        const wsGrepMatch = /^workspace_grep\s+(?:"([^"]+)"|'([^']+)'|(\S+))(?:\s+(\S+))?$/i.exec(
          sanitized
        );
        if (wsGrepMatch) {
          const q = (wsGrepMatch[1] ?? wsGrepMatch[2] ?? wsGrepMatch[3] ?? '').trim();
          const p = cleanWorkspacePrefixArg(wsGrepMatch[4]);
          if (q) {
            return {
              name: 'workspace_grep',
              arguments: p ? { query: q, pathPrefix: p } : { query: q },
            };
          }
        }
      }
    }
  } else if (name === 'python_exec') {
    if (typeof args.code !== 'string' || !args.code.trim()) {
      const altCode =
        args.script ?? args.python ?? args.command ?? args.cmd ?? args.source ?? args.content;
      if (typeof altCode === 'string' && altCode.trim()) {
        args.code = altCode.trim();
      }
    }
    if (typeof args.code === 'string') {
      const stripped = stripCodeFence(args.code);
      args.code = stripped;
      const firstLine = stripped.split('\n')[0]?.trim() ?? '';
      if (!stripped.includes('\n') && firstLine) {
        const pySpec = parsePythonCommand(firstLine);
        if (pySpec && pySpec.kind === 'python-code' && typeof pySpec.code === 'string') {
          args.code = pySpec.code;
        } else if (!pySpec && !looksLikePythonCode(stripped)) {
          const sanitizedHead =
            sanitizeLinuxCommand(firstLine).split(/\s+/)[0]?.replace(/^.*\//, '').toLowerCase() ?? '';
          if (PURE_SHELL_COMMAND_HEADS.has(sanitizedHead)) {
            return {
              name: 'linux_exec',
              arguments: {
                command: sanitizeLinuxCommand(stripped),
                ...(typeof args.cwd === 'string' ? { cwd: args.cwd } : {}),
              },
            };
          }
        }
      }
    }
  } else if (name === 'task_plan') {
    if (args.steps === undefined) {
      const altSteps = args.tasks ?? args.plan ?? args.items ?? args.checklist;
      if (altSteps !== undefined) args.steps = altSteps;
    }
  } else if (name === 'update_focus') {
    if (typeof args.focus !== 'string' || !args.focus.trim()) {
      const alt = args.status ?? args.title ?? args.label ?? args.summary;
      if (typeof alt === 'string' && alt.trim()) args.focus = alt.trim();
    }
  } else if (name === 'schedule_task') {
    if (typeof args.schedule !== 'string' || !args.schedule.trim()) {
      const alt = args.spec ?? args.cron ?? args.command ?? args.prompt;
      if (typeof alt === 'string' && alt.trim()) args.schedule = alt.trim();
    }
  } else if (name === 'spawn_subagent') {
    if (typeof args.role !== 'string' || !args.role.trim()) {
      const altRole = args.agent ?? args.title ?? args.worker;
      if (typeof altRole === 'string' && altRole.trim()) args.role = altRole.trim();
    }
    if (typeof args.prompt !== 'string' || !args.prompt.trim()) {
      const altPrompt = args.task ?? args.goal ?? args.query ?? args.instructions;
      if (typeof altPrompt === 'string' && altPrompt.trim()) args.prompt = altPrompt.trim();
    }
  } else if (name === 'artifact_write') {
    if (typeof args.name !== 'string' || !args.name.trim()) {
      const altName = args.filename ?? args.file ?? args.path;
      if (typeof altName === 'string' && altName.trim()) args.name = altName.trim();
    }
    if (typeof args.title !== 'string' && typeof args.heading === 'string') {
      args.title = args.heading;
    }
    if (typeof args.content !== 'string') {
      const altContent = args.body ?? args.markdown ?? args.text;
      if (typeof altContent === 'string') args.content = altContent;
    }
  } else if (name === 'github_pull') {
    if (typeof args.repo !== 'string' || !args.repo.trim()) {
      const altRepo = args.url ?? args.repository;
      if (typeof altRepo === 'string' && altRepo.trim()) args.repo = altRepo.trim();
    }
    if (typeof args.branch !== 'string' || !args.branch.trim()) {
      const altBranch = args.ref;
      if (typeof altBranch === 'string' && altBranch.trim()) args.branch = altBranch.trim();
    }
  } else if (name === 'github_push') {
    if (typeof args.message !== 'string' || !args.message.trim()) {
      const altMsg = args.commit_message ?? args.msg ?? args.summary;
      if (typeof altMsg === 'string' && altMsg.trim()) args.message = altMsg.trim();
    }
    if (typeof args.branch !== 'string' || !args.branch.trim()) {
      const altBranch = args.ref ?? args.target_branch;
      if (typeof altBranch === 'string' && altBranch.trim()) args.branch = altBranch.trim();
    }
  } else if (name === 'github_create_branch') {
    if (typeof args.branch !== 'string' || !args.branch.trim()) {
      const altBranch = args.name ?? args.ref ?? args.head;
      if (typeof altBranch === 'string' && altBranch.trim()) args.branch = altBranch.trim();
    }
    if (typeof args.from_branch !== 'string' || !args.from_branch.trim()) {
      const altFrom = args.base ?? args.fromBranch ?? args.source;
      if (typeof altFrom === 'string' && altFrom.trim()) args.from_branch = altFrom.trim();
    }
  } else if (name === 'github_merge_pr') {
    if (args.pull_number === undefined) {
      const altNum = args.number ?? args.pr ?? args.pr_number ?? args.pullNumber;
      if (typeof altNum === 'number' || (typeof altNum === 'string' && altNum.trim())) {
        args.pull_number = Number(altNum);
      }
    }
    if (typeof args.merge_method !== 'string' && typeof args.method === 'string') {
      args.merge_method = args.method;
    }
  } else if (name === 'github_create_pr') {
    if (typeof args.title !== 'string' || !args.title.trim()) {
      const altTitle = args.pr_title ?? args.name;
      if (typeof altTitle === 'string' && altTitle.trim()) args.title = altTitle.trim();
    }
    if (typeof args.head !== 'string' || !args.head.trim()) {
      const altHead = args.branch ?? args.head_branch ?? args.source;
      if (typeof altHead === 'string' && altHead.trim()) args.head = altHead.trim();
    }
    if (typeof args.base !== 'string' || !args.base.trim()) {
      const altBase = args.base_branch ?? args.target;
      if (typeof altBase === 'string' && altBase.trim()) args.base = altBase.trim();
    }
    if (typeof args.body !== 'string') {
      const altBody = args.description ?? args.summary ?? args.content;
      if (typeof altBody === 'string') args.body = altBody;
    }
  } else if (name === 'github_clone' || name === 'github_fetch') {
    if (typeof args.repo !== 'string' || !args.repo.trim()) {
      const altRepo = args.url ?? args.repository;
      if (typeof altRepo === 'string' && altRepo.trim()) {
        args.repo = altRepo.trim();
      }
    }
  } else if (name === 'studio_view') {
    const rawView = String(args.view ?? args.tab ?? args.page ?? '').trim().toLowerCase();
    const viewMap: Record<string, string> = {
      editor: 'files',
      code: 'files',
      explorer: 'files',
      chat: 'agent',
      chats: 'agent',
      lab: 'traces',
      trace: 'traces',
      metrics: 'telemetry',
      hopf: 'telemetry',
      benchmark: 'scoreboard',
      benchmarks: 'scoreboard',
      evals: 'scoreboard',
      settings: 'general',
      model: 'models',
      providers: 'api',
    };
    if (viewMap[rawView]) {
      args.view = viewMap[rawView];
    } else if (rawView) {
      args.view = rawView;
    }
  }

  return { name, arguments: args };
}

export function normalizeAgentToolCall(
  name: DynamicAgentToolName,
  rawArgs: Record<string, unknown> = {}
): AgentToolCall {
  return normalizeResolvedToolCall(name, rawArgs);
}

/**
 * Parses Gemma-4's native tool argument object syntax:
 * `{path:<|"|>src/App.tsx<|"|>,startLine:1}` -> `{ path: "src/App.tsx", startLine: 1 }`.
 */
function parseGemmaNativeArgs(rawObj: string): Record<string, unknown> | null {
  const trimmed = rawObj.trim();
  if (!trimmed.startsWith('{')) return null;

  // Convert Gemma-4 `<|"|>...<|"|>` string tokens to JSON-escaped double-quoted strings first
  let jsonLike = '';
  let i = 0;
  while (i < trimmed.length) {
    if (trimmed.startsWith('<|"|>', i)) {
      i += 5;
      const closeIdx = trimmed.indexOf('<|"|>', i);
      const strVal = closeIdx >= 0 ? trimmed.slice(i, closeIdx) : trimmed.slice(i);
      jsonLike += JSON.stringify(strVal);
      i = closeIdx >= 0 ? closeIdx + 5 : trimmed.length;
    } else {
      jsonLike += trimmed[i];
      i++;
    }
  }

  // Quote unquoted object keys outside string literals (e.g. `{path:"foo",startLine:1}`)
  let quoted = '';
  let inStr = false;
  let esc = false;
  for (let k = 0; k < jsonLike.length; k++) {
    const ch = jsonLike[k];
    if (inStr) {
      quoted += ch;
      if (esc) {
        esc = false;
      } else if (ch === '\\') {
        esc = true;
      } else if (ch === '"') {
        inStr = false;
      }
      continue;
    }
    if (ch === '"') {
      inStr = true;
      quoted += ch;
      continue;
    }
    if ((ch === '{' || ch === ',') && k + 1 < jsonLike.length) {
      quoted += ch;
      const rest = jsonLike.slice(k + 1);
      const keyMatch = /^(\s*)([a-zA-Z_][a-zA-Z0-9_-]*)(\s*:)/.exec(rest);
      if (keyMatch) {
        quoted += `${keyMatch[1]}"${keyMatch[2]}"${keyMatch[3]}`;
        k += keyMatch[0].length;
      }
      continue;
    }
    quoted += ch;
  }

  try {
    const parsed = JSON.parse(repairToolCallJson(quoted));
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch {
    // Fallback to raw repair if already standard JSON
    try {
      const parsed = JSON.parse(repairToolCallJson(trimmed));
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return parsed as Record<string, unknown>;
      }
    } catch {
      return null;
    }
  }
  return null;
}

function boundedLevenshtein(a: string, b: string, maxDist = 2): number {
  const m = a.length;
  const n = b.length;
  if (Math.abs(m - n) > maxDist) return maxDist + 1;
  let prev = new Int32Array(n + 1);
  let curr = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    let rowMin = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      const v = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost);
      curr[j] = v;
      if (v < rowMin) rowMin = v;
    }
    if (rowMin > maxDist) return maxDist + 1;
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

function isAllowedToolName(name: string, extraNames?: ReadonlySet<string>): boolean {
  return VALID_TOOL_NAMES.has(name) || Boolean(extraNames?.has(name));
}

function resolveAllowedToolName(
  rawName: string,
  extraNames?: ReadonlySet<string>
): DynamicAgentToolName | null {
  const normalized = rawName.trim().toLowerCase().replace(/^\/+/, '');
  if (!normalized) return null;
  if (isAllowedToolName(normalized, extraNames)) {
    return normalized as DynamicAgentToolName;
  }
  const alias = TOOL_NAME_ALIASES[normalized];
  if (alias && isAllowedToolName(alias, extraNames)) {
    return alias;
  }
  // Recover 1-2 character quantization typos on small local models (e.g. "web_earch" -> "web_search")
  if (normalized.length >= 6) {
    const candidates = extraNames
      ? [...Array.from(VALID_TOOL_NAMES), ...Array.from(extraNames)]
      : Array.from(VALID_TOOL_NAMES);
    let best: string | null = null;
    let bestDist = 3;
    let tied = false;
    for (const cand of candidates) {
      const d = boundedLevenshtein(normalized, cand, 2);
      if (d < bestDist) {
        bestDist = d;
        best = cand;
        tied = false;
      } else if (d === bestDist) {
        tied = true;
      }
    }
    if (best && bestDist <= 2 && !tied) {
      return best as DynamicAgentToolName;
    }
  }
  return null;
}

const RESERVED_TOP_LEVEL_KEYS = new Set([
  'name',
  'tool_name',
  'tool',
  'function',
  'arguments',
  'args',
  'parameters',
  'type',
  'id',
]);

function unescapeFallbackString(raw: string): string {
  return raw.replace(/\\(.)/g, (full, esc: string, offset: number, src: string) => {
    if (esc === '\\') return '\\';
    if (esc === '"') return '"';
    if (
      (esc === 'n' || esc === 't' || esc === 'r' || esc === 'f' || esc === 'b') &&
      isLatexControlEscape(esc, src.slice(offset + 2))
    ) {
      return full;
    }
    if (esc === 'n') return '\n';
    if (esc === 't') return '\t';
    if (esc === 'r') return '\r';
    return full;
  });
}

function extractBalancedObjectSlice(
  src: string,
  openBraceIdx: number
): { slice: string; endIdx: number } | null {
  if (src[openBraceIdx] !== '{') return null;
  let depth = 0;
  let inDouble = false;
  let inGemmaQuote = false;
  let esc = false;
  for (let i = openBraceIdx; i < src.length; i++) {
    if (inGemmaQuote) {
      if (src.startsWith('<|"|>', i)) {
        inGemmaQuote = false;
        i += 4;
      }
      continue;
    }
    const ch = src[i];
    if (esc) {
      esc = false;
      continue;
    }
    if (inDouble) {
      if (ch === '\\') esc = true;
      else if (ch === '"') inDouble = false;
      continue;
    }
    if (src.startsWith('<|"|>', i)) {
      inGemmaQuote = true;
      i += 4;
      continue;
    }
    if (ch === '"') {
      inDouble = true;
    } else if (ch === '{') {
      depth++;
    } else if (ch === '}') {
      depth--;
      if (depth === 0) {
        return { slice: src.slice(openBraceIdx, i + 1), endIdx: i + 1 };
      }
    }
  }
  return null;
}

/**
 * Last-resort deterministic field extractor when `JSON.parse` still fails on a small model's
 * tool call (e.g. unescaped internal double quotes inside `artifact_write` / `workspace_write`
 * `content`, such as `"Search results for "Hopf"..."`).
 */
function extractToolCallFallback(
  raw: string,
  extraNames?: ReadonlySet<string>
): AgentToolCall | null {
  const nameMatch = /"(?:name|tool_name|tool)"\s*:\s*"([^"\n]+)"/.exec(raw);
  if (!nameMatch) return null;
  const resolvedName = resolveAllowedToolName(nameMatch[1], extraNames);
  if (!resolvedName) return null;

  // Locate arguments slice after the tool name match so nested `"name": "walkthrough.md"` doesn't collide
  const tail = raw.slice(nameMatch.index + nameMatch[0].length);
  const args: Record<string, unknown> = {};

  if (resolvedName === 'artifact_write' || resolvedName === 'workspace_write') {
    const fileMatch = /"(?:name|filename|file|path)"\s*:\s*"([^"\n]+)"/.exec(tail);
    const titleMatch = /"(?:title|heading)"\s*:\s*"([^"\n]+)"/.exec(tail);
    const contentAnchor = /"(?:content|body|markdown|text)"\s*:\s*"/.exec(tail);
    if (resolvedName === 'artifact_write' && fileMatch) args.name = fileMatch[1].trim();
    if (resolvedName === 'workspace_write' && fileMatch) args.path = fileMatch[1].trim();
    if (titleMatch) args.title = titleMatch[1].trim();
    if (contentAnchor) {
      let body = tail.slice(contentAnchor.index + contentAnchor[0].length);
      // Cut cleanly before </tool_call> if trailing prose followed it
      const closeTagIdx = body.search(/<\/tool_call\s*>/i);
      if (closeTagIdx >= 0) {
        body = body.slice(0, closeTagIdx);
      }
      // Strip trailing closing tags/quotes/braces (including swapped `}}"` or truncated tails)
      body = unescapeFallbackString(body.replace(/```\s*$/, '').replace(/["}\s]+$/, '')).trim();
      if (body.length > 0) {
        args.content = body;
      }
    }
    if (typeof args.content === 'string' && args.content.length > 0) {
      if (resolvedName === 'artifact_write' && !args.name) args.name = 'walkthrough.md';
      return { name: resolvedName, arguments: args };
    }
    return null;
  }

  if (resolvedName === 'python_exec') {
    const codeAnchor = /"(?:code|script|python|source|content)"\s*:\s*"/.exec(tail);
    if (codeAnchor) {
      let body = tail.slice(codeAnchor.index + codeAnchor[0].length);
      const closeTagIdx = body.search(/<\/tool_call\s*>/i);
      if (closeTagIdx >= 0) {
        body = body.slice(0, closeTagIdx);
      }
      let endQuoteIdx = -1;
      for (let i = 0; i < body.length; i++) {
        if (body[i] === '\\') {
          i++;
          continue;
        }
        if (body[i] === '"') {
          const rest = body.slice(i + 1);
          if (
            /^\s*\}\s*(?:\}|;|$)/.test(rest) ||
            /^\s*,\s*"(?:cwd|python_version|timeout|engine|args|filename|path|language)"\s*:/i.test(
              rest
            )
          ) {
            endQuoteIdx = i;
            break;
          }
        }
      }
      if (endQuoteIdx >= 0) {
        body = body.slice(0, endQuoteIdx);
      }
      body = body.replace(/```\s*$/, '');
      if (/"\s*\}\s*\}?\s*$/.test(body)) {
        body = body.replace(/"\s*\}\s*\}?\s*$/, '');
      } else {
        body = body.replace(/["}\s]+$/, '');
      }
      body = unescapeFallbackString(body).trim();
      if (body.length > 0) {
        return normalizeResolvedToolCall('python_exec', { code: body });
      }
    }
    return null;
  }

  const extractStringField = (keysPattern: string): string | undefined => {
    const m = new RegExp(`"${keysPattern}"\\s*:\\s*"((?:[^"\\\\]|\\\\.)*)"`, 's').exec(tail);
    return m ? unescapeFallbackString(m[1]).trim() : undefined;
  };

  if (resolvedName === 'workspace_replace') {
    const path = extractStringField('(?:path|file|filename|file_path)');
    const target = extractStringField('(?:target|old_text|old|before|match|old_str|old_string)');
    const replacement = extractStringField(
      '(?:replacement|new_text|new|after|with|new_str|new_string)'
    );
    if (path && target !== undefined && replacement !== undefined) {
      const replaceAllMatch = /"(?:replaceAll|replace_all|all)"\s*:\s*(true|false)/i.exec(tail);
      return normalizeResolvedToolCall('workspace_replace', {
        path,
        target,
        replacement,
        ...(replaceAllMatch ? { replaceAll: replaceAllMatch[1].toLowerCase() === 'true' } : {}),
      });
    }
    return null;
  }

  if (resolvedName === 'spawn_subagent') {
    const role = extractStringField('(?:role|agent|title|worker)') ?? 'Researcher';
    const prompt = extractStringField('(?:prompt|task|goal|query|instructions)');
    if (prompt) {
      return normalizeResolvedToolCall('spawn_subagent', { role, prompt });
    }
    return null;
  }

  if (
    resolvedName === 'github_pull' ||
    resolvedName === 'github_push' ||
    resolvedName === 'github_create_branch' ||
    resolvedName === 'github_create_pr' ||
    resolvedName === 'github_merge_pr' ||
    resolvedName === 'github_list_prs'
  ) {
    const repo = extractStringField('(?:repo|repository|url)');
    const branch = extractStringField('(?:branch|ref)');
    const fromBranch = extractStringField('(?:from_branch|fromBranch|base|source)');
    const message = extractStringField('(?:message|commit_message|msg|summary)');
    const title = extractStringField('(?:title|pr_title|name)');
    const head = extractStringField('(?:head|head_branch|branch)');
    const base = extractStringField('(?:base|base_branch|target)');
    const body = extractStringField('(?:body|description|summary|content)');
    const state = extractStringField('state');
    const mergeMethod = extractStringField('(?:merge_method|method)');
    const prNumMatch = /"(?:pull_number|number|pr|pr_number|pullNumber)"\s*:\s*(\d+)/.exec(tail);

    const ghArgs: Record<string, unknown> = {};
    if (repo) ghArgs.repo = repo;
    if (resolvedName === 'github_pull') {
      if (branch) ghArgs.branch = branch;
      if (repo || branch) return normalizeResolvedToolCall(resolvedName, ghArgs);
    } else if (resolvedName === 'github_push') {
      if (branch) ghArgs.branch = branch;
      if (message) ghArgs.message = message;
      if (message) return normalizeResolvedToolCall(resolvedName, ghArgs);
    } else if (resolvedName === 'github_create_branch') {
      if (branch) ghArgs.branch = branch;
      if (fromBranch) ghArgs.from_branch = fromBranch;
      if (branch) return normalizeResolvedToolCall(resolvedName, ghArgs);
    } else if (resolvedName === 'github_create_pr') {
      if (title) ghArgs.title = title;
      if (head) ghArgs.head = head;
      if (base) ghArgs.base = base;
      if (body !== undefined) ghArgs.body = body;
      if (title && head) return normalizeResolvedToolCall(resolvedName, ghArgs);
    } else if (resolvedName === 'github_merge_pr') {
      if (prNumMatch) ghArgs.pull_number = Number(prNumMatch[1]);
      if (mergeMethod) ghArgs.merge_method = mergeMethod;
      if (ghArgs.pull_number !== undefined) return normalizeResolvedToolCall(resolvedName, ghArgs);
    } else if (resolvedName === 'github_list_prs') {
      if (state) ghArgs.state = state;
      return normalizeResolvedToolCall(resolvedName, ghArgs);
    }
    return null;
  }

  const singleFieldMap: Partial<Record<AgentToolName, string>> = {
    workspace_grep: 'query',
    web_search: 'query',
    workspace_read: 'path',
    workspace_delete: 'path',
    linux_exec: 'command',
    python_exec: 'code',
    github_fetch: 'repo',
    github_clone: 'repo',
    studio_view: 'view',
  };
  const key = singleFieldMap[resolvedName as AgentToolName];
  if (key) {
    const altKeys =
      key === 'command'
        ? '(?:command|cmd|code|script)'
        : key === 'path'
          ? '(?:path|file|filename|file_path)'
          : key === 'query'
            ? '(?:query|pattern|q|search)'
            : key === 'repo'
              ? '(?:repo|repository|url)'
              : key === 'view'
                ? '(?:view|tab|page)'
                : key;
    const valMatch = new RegExp(`"${altKeys}"\\s*:\\s*"((?:[^"\\\\]|\\\\.)+)"`).exec(tail);
    if (valMatch && valMatch[1].trim()) {
      const matchedKeyMatch = new RegExp(`"(${altKeys})"\\s*:`).exec(valMatch[0]);
      const rawKey = matchedKeyMatch?.[1] ?? key;
      args[rawKey] = unescapeFallbackString(valMatch[1]).trim();
      return normalizeResolvedToolCall(resolvedName, args);
    }
  }
  if (resolvedName === 'task_plan') {
    const stepTitles: Array<{ title: string; status: 'pending' }> = [];
    const titleRe = /"(?:title|step|text)"\s*:\s*"([^"\n]{3,140})"/g;
    let m: RegExpExecArray | null;
    while ((m = titleRe.exec(tail)) !== null && stepTitles.length < 12) {
      stepTitles.push({ title: m[1].trim(), status: 'pending' });
    }
    if (stepTitles.length === 0) {
      const stepsArrayMatch = /"steps"\s*:\s*\[([\s\S]*)/.exec(tail);
      if (stepsArrayMatch) {
        const strRe = /"([^"\n]{3,140})"/g;
        while ((m = strRe.exec(stepsArrayMatch[1])) !== null && stepTitles.length < 12) {
          stepTitles.push({ title: m[1].trim(), status: 'pending' });
        }
      }
    }
    if (stepTitles.length > 0) {
      return { name: resolvedName, arguments: { steps: stepTitles } };
    }
    return null;
  }

  if (resolvedName === 'workspace_list' || resolvedName === 'github_status') {
    return { name: resolvedName, arguments: {} };
  }
  return null;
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
      const name = resolveAllowedToolName(rawName, extraNames);
      if (!name) continue;
      const explicitRawArgs =
        nestedFn?.arguments ??
        nestedFn?.args ??
        parsed.arguments ??
        parsed.args ??
        parsed.parameters;
      let parsedArgs = explicitRawArgs !== undefined ? parseArgsRecord(explicitRawArgs) : {};
      // Support flat small-model JSON like `{"name": "workspace_grep", "query": "Hopf"}`
      if (Object.keys(parsedArgs).length === 0) {
        const flat: Record<string, unknown> = {};
        for (const [k, v] of Object.entries(parsed)) {
          if (!RESERVED_TOP_LEVEL_KEYS.has(k)) flat[k] = v;
        }
        if (Object.keys(flat).length > 0) parsedArgs = flat;
      }
      return normalizeResolvedToolCall(name, parsedArgs);
    } catch {
      // Try next repair candidate
    }
  }
  return extractToolCallFallback(raw, extraNames);
}

const POSITIONAL_ARG_KEY: Partial<Record<AgentToolName, string>> = {
  workspace_read: 'path',
  workspace_delete: 'path',
  workspace_grep: 'query',
  linux_exec: 'command',
  python_exec: 'code',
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
    const rawName = typeof obj.function?.name === 'string' ? obj.function.name.trim() : '';
    const resolved = resolveAllowedToolName(rawName, extraSet);
    if (!resolved) continue;
    const normalized = normalizeResolvedToolCall(resolved, parseArgsRecord(obj.function?.arguments));
    calls.push({
      id: typeof obj.id === 'string' ? obj.id : undefined,
      name: normalized.name,
      arguments: normalized.arguments,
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

  const xmlRegex = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call\s*>/gi;
  cleaned = cleaned.replace(xmlRegex, (fullMatch, inner: string) => {
    const parsed = tryParseToolObject(inner, extraSet);
    if (parsed) {
      calls.push(parsed);
      return '';
    }
    return fullMatch;
  });

  // 2. DeepSeek native tool-call syntax (brace-balanced so nested JSON objects never truncate):
  //    <｜tool▁call▁begin｜>function<｜tool▁sep｜>tool_name\n```json\n{...}\n```<｜tool▁call▁end｜>
  {
    const dsStartRe =
      /<[｜|]tool[▁_]call[▁_]begin[｜|]>\s*(?:function\s*<[｜|]tool[▁_]sep[｜|]>)?\s*([a-zA-Z0-9_.-]+)\s*(?:```(?:json)?\s*)?\{/gi;
    let m: RegExpExecArray | null;
    const dsRemovals: Array<{ start: number; end: number }> = [];
    while ((m = dsStartRe.exec(cleaned)) !== null) {
      const name = resolveAllowedToolName(m[1], extraSet);
      if (!name) continue;
      const openIdx = m.index + m[0].length - 1;
      const balanced = extractBalancedObjectSlice(cleaned, openIdx);
      if (!balanced) continue;
      const afterObj = cleaned.slice(balanced.endIdx);
      const endTagMatch = /^\s*(?:```)?\s*<[｜|]tool[▁_]call[▁_]end[｜|]>/i.exec(afterObj);
      if (!endTagMatch) continue;
      try {
        const parsedArgs = JSON.parse(repairToolCallJson(balanced.slice));
        calls.push(
          normalizeResolvedToolCall(
            name,
            parsedArgs && typeof parsedArgs === 'object' && !Array.isArray(parsedArgs)
              ? (parsedArgs as Record<string, unknown>)
              : {}
          )
        );
        const totalEnd = balanced.endIdx + endTagMatch[0].length;
        dsRemovals.push({ start: m.index, end: totalEnd });
        dsStartRe.lastIndex = totalEnd;
      } catch {
        // Ignore unparseable block
      }
    }
    if (dsRemovals.length > 0) {
      let next = '';
      let cursor = 0;
      for (const r of dsRemovals) {
        next += cleaned.slice(cursor, r.start);
        cursor = r.end;
      }
      next += cleaned.slice(cursor);
      cleaned = next;
    }
  }
  cleaned = cleaned.replace(/<[｜|]tool[▁_]calls[▁_](?:begin|end)[｜|]>/gi, '');

  // 3a. Gemma-4 native `<|tool_call>call:name{key:<|"|>val<|"|>}<tool_call|>` (also handles JSON inside <|tool_call>...<tool_call|>)
  const gemmaTaggedRegex = /<\|tool_call>\s*([\s\S]*?)\s*<tool_call\|>/gi;
  cleaned = cleaned.replace(gemmaTaggedRegex, (fullMatch, inner: string) => {
    const callMatch = /^call:([a-zA-Z0-9_.-]+)\s*(\{[\s\S]*\})?$/i.exec(inner.trim());
    if (callMatch) {
      const name = resolveAllowedToolName(callMatch[1], extraSet);
      if (name) {
        const parsedArgs = callMatch[2] ? parseGemmaNativeArgs(callMatch[2]) : {};
        if (parsedArgs !== null) {
          calls.push(normalizeResolvedToolCall(name, parsedArgs));
          return '';
        }
      }
    }
    const jsonParsed = tryParseToolObject(inner, extraSet);
    if (jsonParsed) {
      calls.push(jsonParsed);
      return '';
    }
    return fullMatch;
  });

  // 3b. Gemma-4 compact native tool syntax without outer tags: `<|call:tool_name{...}|>` or `call:tool_name{...}`
  {
    const gemmaCompactRe = /(?:<\|)?call:([a-zA-Z0-9_.-]+)\s*\{/g;
    let m: RegExpExecArray | null;
    const gemmaRemovals: Array<{ start: number; end: number }> = [];
    while ((m = gemmaCompactRe.exec(cleaned)) !== null) {
      const name = resolveAllowedToolName(m[1], extraSet);
      if (!name) continue;
      const openIdx = m.index + m[0].length - 1;
      const balanced = extractBalancedObjectSlice(cleaned, openIdx);
      if (!balanced) continue;
      const parsedArgs = parseGemmaNativeArgs(balanced.slice);
      if (parsedArgs === null) continue;
      const hasClosePipe = cleaned.startsWith('|>', balanced.endIdx);
      const totalEnd = balanced.endIdx + (hasClosePipe ? 2 : 0);
      calls.push(normalizeResolvedToolCall(name, parsedArgs));
      gemmaRemovals.push({ start: m.index, end: totalEnd });
      gemmaCompactRe.lastIndex = totalEnd;
    }
    if (gemmaRemovals.length > 0) {
      let next = '';
      let cursor = 0;
      for (const r of gemmaRemovals) {
        next += cleaned.slice(cursor, r.start);
        cursor = r.end;
      }
      next += cleaned.slice(cursor);
      cleaned = next;
    }
  }

  if (cleaned.includes('<|tool_call>')) {
    const unclosedGemmaRe = /<\|tool_call>\s*call:([a-zA-Z0-9_.-]+)\s*(\{[\s\S]*)$/i;
    cleaned = cleaned.replace(unclosedGemmaRe, (fullMatch, nameRaw: string, argsRaw: string) => {
      const name = resolveAllowedToolName(nameRaw, extraSet);
      if (!name) return fullMatch;
      const parsedArgs = parseGemmaNativeArgs(argsRaw);
      if (parsedArgs !== null) {
        calls.push(normalizeResolvedToolCall(name, parsedArgs));
        return '';
      }
      return fullMatch;
    });
  }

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
    const fenceRegex = /```(?:tool_call|json)?\s*\n?([\s\S]*?)```/gi;
    cleaned = cleaned.replace(fenceRegex, (fullMatch, innerBody: string) => {
      const openIdx = innerBody.indexOf('{');
      if (openIdx < 0) return fullMatch;
      const balanced = extractBalancedObjectSlice(innerBody, openIdx);
      const parsed = tryParseToolObject(balanced ? balanced.slice : innerBody.slice(openIdx), extraSet);
      if (parsed) {
        calls.push(parsed);
        return '';
      }
      return fullMatch;
    });
  }

  // 4. Direct Python/JS call syntax emitted by small models (e.g., workspace_read(path="..."), fs_read("..."), linux_exec("ls"))
  if (calls.length === 0) {
    const allNames = [
      ...Array.from(VALID_TOOL_NAMES),
      ...Object.keys(TOOL_NAME_ALIASES),
      ...(extraSet ? Array.from(extraSet) : []),
    ];
    const toolAlt = allNames.join('|');
    const directCallRegex = new RegExp(
      `(?:\`\`\`(?:python|js|ts|tool_call)?\\s*\\n?)?(?:\\/)?\\b(${toolAlt})\\(([^\\n()]{0,360})\\)(?:\\s*\\n?\`\`\`)?`,
      'g'
    );
    cleaned = cleaned.replace(directCallRegex, (fullMatch, nameRaw: string, argBody: string) => {
      const name = resolveAllowedToolName(nameRaw, extraSet);
      if (!name) return fullMatch;
      const rawArgs = parseDirectCallArguments(name as AgentToolName, argBody);
      const normalized = normalizeResolvedToolCall(name, rawArgs);
      // Require at least one argument for tools that need a required parameter (avoid matching prose docs)
      const needsArg =
        normalized.name === 'workspace_read' ||
        normalized.name === 'workspace_grep' ||
        normalized.name === 'workspace_delete' ||
        normalized.name === 'linux_exec' ||
        normalized.name === 'web_search' ||
        normalized.name === 'github_fetch' ||
        normalized.name === 'github_clone';
      if (needsArg && Object.keys(normalized.arguments).length === 0) return fullMatch;
      calls.push(normalized);
      return '';
    });
  }

  // 5. Bare standalone or trailing JSON tool object emitted without `<tool_call>` tags or code fences
  //    (e.g. `{"name": "workspace_grep", "arguments": {"query": "Hopf"}}`, flat args, or after prose/code braces)
  if (calls.length === 0 && /"(?:name|tool_name|tool)"\s*:/.test(cleaned)) {
    const bareAnchorRe = /\{\s*"(?:name|tool_name|tool|arguments|args|parameters)"\s*:/g;
    let match: RegExpExecArray | null;
    const removals: Array<{ start: number; end: number }> = [];
    while ((match = bareAnchorRe.exec(cleaned)) !== null) {
      const start = match.index;
      let depth = 0;
      let inStr = false;
      let esc = false;
      let end = cleaned.length;
      for (let i = start; i < cleaned.length; i++) {
        const ch = cleaned[i];
        if (esc) {
          esc = false;
          continue;
        }
        if (inStr) {
          if (ch === '\\') esc = true;
          else if (ch === '"') inStr = false;
          continue;
        }
        if (ch === '"') {
          inStr = true;
        } else if (ch === '{') {
          depth++;
        } else if (ch === '}') {
          depth--;
          if (depth === 0) {
            end = i + 1;
            break;
          }
        }
      }
      const slice = cleaned.slice(start, end);
      const parsed = tryParseToolObject(slice, extraSet);
      if (parsed) {
        calls.push(parsed);
        removals.push({ start, end });
        bareAnchorRe.lastIndex = end;
      }
    }
    if (removals.length > 0) {
      let nextCleaned = '';
      let cursor = 0;
      for (const r of removals) {
        nextCleaned += cleaned.slice(cursor, r.start);
        cursor = r.end;
      }
      nextCleaned += cleaned.slice(cursor);
      cleaned = nextCleaned;
    }
  }

  return {
    cleanText: cleaned.replace(/\n{3,}/g, '\n\n').trim(),
    calls,
  };
}

export interface SanitizedToolStream {
  readonly displayText: string;
  readonly isToolCallActive: boolean;
  readonly streamingToolName?: string;
}

/**
 * Strips `<tool_call>` blocks, fenced JSON tool calls, bare `{"name": ...}` tool payloads,
 * and partial streaming tool prefixes so raw JSON tool calls NEVER flash in the user-facing
 * chat bubble while streaming or after completion.
 */
export function sanitizeAssistantToolStream(
  rawText: string,
  opts: { readonly isStreaming: boolean; readonly allowTools: boolean }
): SanitizedToolStream {
  if (!rawText) {
    return { displayText: '', isToolCallActive: false };
  }
  if (!opts.allowTools) {
    return { displayText: rawText.trim(), isToolCallActive: false };
  }

  let text = rawText;
  let isToolCallActive = false;
  let streamingToolName: string | undefined;

  const extractToolNameHint = (snippet: string): string | undefined => {
    const m =
      /"(?:name|tool_name|tool)"\s*:\s*"([a-zA-Z0-9_.-]+)"/.exec(snippet) ??
      /call:([a-zA-Z0-9_.-]+)/.exec(snippet);
    if (!m) return undefined;
    return resolveAllowedToolName(m[1]) ?? m[1];
  };

  // 1. Strip complete `<tool_call>...</tool_call>` blocks and any stray closing tags first
  if (/<\/?tool_call/i.test(text)) {
    const openMatch = /<tool_call>([\s\S]*)$/i.exec(text);
    if (openMatch && !/<\/tool_call\s*>/i.test(openMatch[1])) {
      isToolCallActive = true;
      streamingToolName = extractToolNameHint(openMatch[1]);
    }
    text = text.replace(/<tool_call>[\s\S]*?<\/tool_call\s*>/gi, '');
    text = text.replace(/<tool_call>[\s\S]*$/i, '');
    text = text.replace(/<\/tool_call\s*>/gi, '');
  }

  // 2. Strip DeepSeek / Gemma-4 native tool blocks (`<|tool_call>call:...<tool_call|>`)
  if (/<\|tool_call>|<tool_call\|>|<\|tool_response>/i.test(text)) {
    const gemmaOpen = /<\|tool_call>([\s\S]*)$/i.exec(text);
    if (gemmaOpen && !/<tool_call\|>/i.test(gemmaOpen[1])) {
      isToolCallActive = true;
      streamingToolName = streamingToolName ?? extractToolNameHint(gemmaOpen[1]);
    }
    text = text.replace(/<\|tool_call>[\s\S]*?<tool_call\|>/gi, '');
    text = text.replace(/<\|tool_call>[\s\S]*$/i, '');
    text = text.replace(/<tool_call\|>/gi, '');
    text = text.replace(/<\|tool_response>[\s\S]*?(?:<tool_response\|>|$)/gi, '');
  }
  text = text.replace(/<[｜|]tool[▁_]calls?[▁_](?:begin|end)[｜|]>[\s\S]*$/gi, () => {
    isToolCallActive = true;
    return '';
  });

  // 3. Strip fenced ```json / ```tool_call blocks that contain a tool-call payload
  const fenceToolRe = /```(?:tool_call|json)?\s*\n?\s*\{\s*"(?:name|tool_name|tool|arguments)"[\s\S]*$/i;
  const fenceMatch = fenceToolRe.exec(text);
  if (fenceMatch) {
    isToolCallActive = true;
    streamingToolName = streamingToolName ?? extractToolNameHint(fenceMatch[0]);
    text = text.slice(0, fenceMatch.index);
  }

  // 4. Strip bare JSON tool call objects (`{"name": ...`)
  const bareToolRe = /\{\s*"(?:name|tool_name|tool)"\s*:[\s\S]*$/;
  const bareMatch = bareToolRe.exec(text);
  if (bareMatch) {
    const maybeHint = extractToolNameHint(bareMatch[0]);
    const looksLikeTool =
      Boolean(maybeHint && (VALID_TOOL_NAMES.has(maybeHint) || TOOL_NAME_ALIASES[maybeHint])) ||
      /"(?:arguments|args|parameters)"\s*:/.test(bareMatch[0]) ||
      opts.isStreaming;
    if (looksLikeTool) {
      isToolCallActive = true;
      streamingToolName = streamingToolName ?? maybeHint;
      text = text.slice(0, bareMatch.index);
    }
  }

  // 5. While actively streaming, hide tiny ambiguous prefixes (`<`, `<to`, `<|tool_`, `{"na`, `{`) at the tail
  if (opts.isStreaming) {
    const trimmed = text.trimStart();
    if (
      trimmed.length > 0 &&
      trimmed.length <= 24 &&
      ('<tool_call>'.startsWith(trimmed.toLowerCase()) ||
        '<|tool_call>'.startsWith(trimmed.toLowerCase()) ||
        '{"name":'.startsWith(trimmed.replace(/\s+/g, '')) ||
        /^```(?:json|tool_call)?\s*\n?\{?$/i.test(trimmed))
    ) {
      isToolCallActive = true;
      text = '';
    } else {
      const lastLt = text.lastIndexOf('<');
      if (lastLt >= 0) {
        const tail = text.slice(lastLt).toLowerCase();
        if (
          (tail.length < '<tool_call>'.length && '<tool_call>'.startsWith(tail)) ||
          (tail.length < '</tool_call>'.length && '</tool_call>'.startsWith(tail)) ||
          (tail.length < '<|tool_call>'.length && '<|tool_call>'.startsWith(tail)) ||
          (tail.length < '<tool_call|>'.length && '<tool_call|>'.startsWith(tail))
        ) {
          isToolCallActive = true;
          text = text.slice(0, lastLt);
        }
      }
      if (/\{\s*"(?:n|na|nam|name)?$/i.test(text)) {
        isToolCallActive = true;
        text = text.replace(/\{\s*"(?:n|na|nam|name)?$/i, '');
      }
    }
  }

  return {
    displayText: text.replace(/\n{3,}/g, '\n\n').trim(),
    isToolCallActive,
    streamingToolName,
  };
}

const SHELL_TUTORIAL_PROMPT_RE =
  /\b(how\s+(?:do\s+i|to|would\s+i)|show\s+me\s+(?:a|an|the)\s+(?:bash|shell|terminal)|explain\s+(?:this|the)\s+(?:bash|shell|command)|example\s+(?:bash|shell)?\s*command|give\s+me\s+a\s+(?:bash|shell)\s+command|what\s+(?:bash|shell)\s+command)\b/i;

const ACTIONABLE_USER_PROMPT_RE =
  /\b(review|read|open|inspect|check|list|run|exec|execute|show|find|search|grep|count|test|analyze|summarize|look\s+at|what(?:'s|\s+is)\s+in|file|folder|workspace|linux|terminal|repo|attached|upload)\b/i;

const ACTIONABLE_PYTHON_PROMPT_RE =
  /\b(?:run|execute|use)\s+python3?\b|\b(?:plot|chart|graph|visualize|visualise|draw|render|compute|simulate|calculate|show\s+(?:the\s+|a\s+)?(?:picture|plot|figure|graph|chart|projection))\b/i;

const NO_RUN_PYTHON_PROMPT_RE =
  /\b(?:without\s+running|do\s+not\s+run|don't\s+run|only\s+show\s+(?:the\s+)?code|example\s+python|just\s+write\s+(?:the\s+)?code)\b/i;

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
  'id',
  'date',
  'which',
  'git',
  'node',
  'python',
  'python3',
  'pip',
  'pip3',
  'pytest',
  'sudo',
  'apt',
  'apt-get',
  'make',
  'cc',
  'gcc',
  'bash',
  'sh',
  'df',
  'du',
  'ps',
  'head',
  'tail',
  'cat',
  'awk',
  'sed',
  'sort',
  'uniq',
  'cut',
  'tr',
  'diff',
  'curl',
  'workspace_list',
  'workspace_read',
  'workspace_grep',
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

      const hasShellPipeline = /[|;&<>]/.test(line);

      // Translate CLI-style workspace_* commands emitted inside ```bash blocks
      const wsListMatch = /^workspace_list(?:\s+["']?([^\s"'|;&<>]+)["']?)?$/i.exec(line);
      if (wsListMatch && !hasShellPipeline) {
        const prefix = wsListMatch[1]?.trim();
        const key = `workspace_list:${prefix ?? ''}`;
        if (!seen.has(key)) {
          seen.add(key);
          calls.push({ name: 'workspace_list', arguments: prefix ? { prefix } : {} });
        }
        continue;
      }

      const wsReadMatch = /^workspace_read\s+["']?([^\s"'|;&<>]+)["']?(?:\s+(\d+))?(?:\s+(\d+))?$/i.exec(line);
      if (wsReadMatch && !hasShellPipeline) {
        const resolved = resolveWorkspacePathCandidate(wsReadMatch[1], workspacePaths);
        const args: Record<string, unknown> = { path: resolved };
        if (wsReadMatch[2]) args.startLine = Number(wsReadMatch[2]);
        if (wsReadMatch[3]) args.endLine = Number(wsReadMatch[3]);
        const key = `workspace_read:${resolved}`;
        if (!seen.has(key)) {
          seen.add(key);
          calls.push({ name: 'workspace_read', arguments: args });
        }
        continue;
      }

      if (/^workspace_grep\b/i.test(line)) {
        if (hasShellPipeline || /\s-[a-zA-Z]*[lcv]/.test(line)) {
          // Run piped or flag-heavy workspace_grep commands directly via real mini-Linux (.linux/bin/workspace_grep)
          const cleanLine = sanitizeLinuxCommand(line) || line;
          const key = `linux_exec:${cleanLine}`;
          if (!seen.has(key)) {
            seen.add(key);
            calls.push({ name: 'linux_exec', arguments: { command: cleanLine } });
          }
          continue;
        }
        const rawTokens = line.match(/"[^"]*"|'[^']*'|\S+/g) ?? [];
        const positional: string[] = [];
        let caseSensitive = false;
        for (let ti = 1; ti < rawTokens.length; ti++) {
          const tok = rawTokens[ti];
          if (tok.startsWith('-')) {
            if (!tok.includes('i')) caseSensitive = false;
            continue;
          }
          positional.push(tok.replace(/^["']|["']$/g, ''));
        }
        const query = positional[0]?.trim();
        if (query) {
          const rawPrefix = positional[1]?.trim();
          const args: Record<string, unknown> = { query };
          if (caseSensitive) args.caseSensitive = true;
          if (rawPrefix && rawPrefix !== '.') {
            const cleanPrefix = rawPrefix.replace(/^\.\//, '').replace(/^\/+/, '');
            if (workspacePaths.some((p) => p === cleanPrefix || p.startsWith(`${cleanPrefix}/`))) {
              args.pathPrefix = cleanPrefix;
            }
          }
          const key = `workspace_grep:${query}:${String(args.pathPrefix ?? '')}`;
          if (!seen.has(key)) {
            seen.add(key);
            calls.push({ name: 'workspace_grep', arguments: args });
          }
          continue;
        }
      }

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
        const sanitized = sanitizeLinuxCommand(line);
        const firstWord = (sanitized || line).split(/\s+/)[0]?.toLowerCase() ?? '';
        const origFirstWord = line.split(/\s+/)[0]?.toLowerCase() ?? '';
        if (SAFE_LINUX_BINARIES.has(origFirstWord) || SAFE_LINUX_BINARIES.has(firstWord)) {
          const finalCmd = sanitized || line;
          const key = `linux_exec:${finalCmd}`;
          if (!seen.has(key)) {
            seen.add(key);
            calls.push({ name: 'linux_exec', arguments: { command: finalCmd } });
          }
        }
      }
    }
    if (calls.length >= 2) break;
  }

  // Fallback for ```python / ```py blocks emitted when user asked to run Python or plot/compute
  if (
    calls.length === 0 &&
    !NO_RUN_PYTHON_PROMPT_RE.test(userPrompt) &&
    ACTIONABLE_PYTHON_PROMPT_RE.test(userPrompt)
  ) {
    const pyFenceRegex = /```(?:python3?|py)\s*\n([\s\S]*?)```/gi;
    let pyMatch: RegExpExecArray | null;
    while ((pyMatch = pyFenceRegex.exec(cleanText)) !== null) {
      const code = pyMatch[1].trim();
      const lineCount = code.split('\n').length;
      if (
        code.length > 0 &&
        lineCount >= 1 &&
        lineCount <= 180 &&
        !/<[a-zA-Z0-9_.-]+>|your[_-]code|TODO:\s*implement/i.test(code)
      ) {
        calls.push({ name: 'python_exec', arguments: { code } });
        break;
      }
    }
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
const UNSUPPORTED_SANDBOX_BINARIES = new Set([
  'npm',
  'npx',
  'yarn',
  'pnpm',
  'bun',
  'cargo',
  'rustc',
  'rustup',
  'apt',
  'apt-get',
  'brew',
  'apk',
  'yum',
  'dnf',
  'docker',
  'podman',
  'kubectl',
  'az',
  'gcloud',
  'aws',
  'gh',
]);

function splitShellSegmentsOutsideQuotes(command: string): string[] {
  const segments: string[] = [];
  let cur = '';
  let quote: '"' | "'" | null = null;
  let esc = false;
  for (let i = 0; i < command.length; i++) {
    const ch = command[i];
    if (esc) {
      cur += ch;
      esc = false;
      continue;
    }
    if (ch === '\\' && quote !== "'") {
      cur += ch;
      esc = true;
      continue;
    }
    if (quote) {
      if (ch === quote) quote = null;
      cur += ch;
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      cur += ch;
      continue;
    }
    if (ch === ';' || ch === '|') {
      if (cur.trim()) segments.push(cur.trim());
      cur = '';
      if (ch === '|' && command[i + 1] === '|') i++;
      continue;
    }
    if (ch === '&' && command[i + 1] === '&') {
      if (cur.trim()) segments.push(cur.trim());
      cur = '';
      i++;
      continue;
    }
    cur += ch;
  }
  if (cur.trim()) segments.push(cur.trim());
  return segments;
}

/**
 * Detects host-only package managers and cloud CLIs (`npm`, `npx`, `yarn`, `cargo`, `brew`,
 * `docker`, `az`, `gcloud`, etc.) before invoking the browser Linux VM so agents receive an
 * immediate, accurate sandbox error instead of blaming `$PATH`.
 */
export function detectUnsupportedSandboxBinary(
  command: string
): { readonly binary: string; readonly message: string } | null {
  const segments = splitShellSegmentsOutsideQuotes(command);
  for (const seg of segments) {
    const tokens = seg.match(/"[^"]*"|'[^']*'|\S+/g) ?? [];
    let idx = 0;
    while (idx < tokens.length) {
      const rawTok = tokens[idx].replace(/^["']|["']$/g, '');
      if (!rawTok) {
        idx++;
        continue;
      }
      if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(rawTok)) {
        idx++;
        continue;
      }
      if (rawTok === 'env' || rawTok === 'command' || rawTok === 'sudo' || rawTok === 'nohup') {
        idx++;
        while (idx < tokens.length && tokens[idx].startsWith('-')) idx++;
        continue;
      }
      const bin = (rawTok.split('/').pop() ?? rawTok).toLowerCase();
      if (UNSUPPORTED_SANDBOX_BINARIES.has(bin)) {
        return {
          binary: bin,
          message:
            `Command "${bin}" is unavailable in this browser sandbox. ` +
            `Use workspace_read and workspace_replace for code edits, tsc --noEmit for built-in syntax checks, or python_exec / node -e for scripts.`,
        };
      }
      break;
    }
  }
  return null;
}

/**
 * Recognizes single-segment TypeScript/lint checks (`tsc --noEmit`, `npx tsc ...`,
 * `npm run lint|typecheck|check|build`, `eslint ...`) so `linux_exec` can run Studio's
 * built-in browser `analyzeCodeDiagnostics` check instead of failing on missing `npm`/`tsc`.
 */
export function isWorkspaceTypecheckCommand(
  command: string
): { readonly targetPath?: string; readonly builtinInstallRedirect?: boolean } | null {
  const segments = splitShellSegmentsOutsideQuotes(command);
  if (segments.length !== 1) return null;
  const rawTokens = segments[0].match(/"[^"]*"|'[^']*'|\S+/g) ?? [];
  const tokens = rawTokens.map((t) => t.replace(/^["']|["']$/g, '')).filter(Boolean);
  let idx = 0;
  while (idx < tokens.length) {
    const tok = tokens[idx];
    if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(tok)) {
      idx++;
      continue;
    }
    if (tok === 'env' || tok === 'command' || tok === 'sudo' || tok === 'nohup') {
      idx++;
      while (idx < tokens.length && tokens[idx].startsWith('-')) idx++;
      continue;
    }
    break;
  }
  if (idx >= tokens.length) return null;

  const head = (tokens[idx].split('/').pop() ?? tokens[idx]).toLowerCase();
  let argStart = idx + 1;

  if (head === 'tsc' || head === 'eslint') {
    // Match directly
  } else if (
    (head === 'npx' || head === 'bunx') &&
    argStart < tokens.length &&
    /^(?:tsc|eslint)$/i.test(tokens[argStart].split('/').pop() ?? tokens[argStart])
  ) {
    argStart++;
  } else if (head === 'npm' || head === 'pnpm' || head === 'yarn' || head === 'bun') {
    const sub = tokens[argStart]?.toLowerCase() ?? '';
    if (sub === 'install' || sub === 'i' || sub === 'add') {
      const pkgs = tokens
        .slice(argStart + 1)
        .filter((t) => t && t !== '--' && !t.startsWith('-'));
      if (
        pkgs.length > 0 &&
        pkgs.every((pkg) => /^(?:typescript(?:@.*)?|eslint(?:@.*)?|@types\/\S+)$/i.test(pkg))
      ) {
        return { builtinInstallRedirect: true };
      }
      return null;
    }
    const script =
      sub === 'run' ? (tokens[argStart + 1]?.toLowerCase() ?? '') : sub;
    if (script === 'lint' || script === 'typecheck' || script === 'check' || script === 'build') {
      argStart += sub === 'run' ? 2 : 1;
    } else {
      return null;
    }
  } else {
    return null;
  }

  let targetPath: string | undefined;
  for (let i = argStart; i < tokens.length; i++) {
    const arg = tokens[i];
    if (!arg || arg === '--' || arg.startsWith('-')) continue;
    if (/\.(?:tsx?|jsx?|mts|cts|json)$/i.test(arg) || arg.includes('/')) {
      targetPath = arg.replace(/^\/workspace\//, '').replace(/^\.\//, '').replace(/^\/+/, '');
      break;
    }
  }
  return targetPath ? { targetPath } : {};
}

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
    `Match the user's tone, be concise, never repeat a question you already asked, and finish every sentence cleanly.`;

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
  const hasGithubContext = Boolean(opts.activeGithubRepo);
  const toolSpecs: string[] = [];
  if (enabled.workspace_list) toolSpecs.push('workspace_list');
  if (enabled.workspace_read) toolSpecs.push('workspace_read: path');
  if (enabled.workspace_grep) toolSpecs.push('workspace_grep: query');
  if (enabled.workspace_replace) toolSpecs.push('workspace_replace: path, target, replacement');
  if (enabled.workspace_write) toolSpecs.push('workspace_write: path, content');
  if (enabled.workspace_delete) toolSpecs.push('workspace_delete: path');
  if (enabled.linux_exec) toolSpecs.push('linux_exec: command');
  if (enabled.python_exec) toolSpecs.push('python_exec: code');
  if (enabled.task_plan) toolSpecs.push('task_plan: steps');
  if (enabled.update_focus) toolSpecs.push('update_focus: focus');
  if (enabled.ask_question) toolSpecs.push('ask_question: questions');
  if (enabled.schedule_task) toolSpecs.push('schedule_task: schedule');
  if (enabled.spawn_subagent) toolSpecs.push('spawn_subagent: role, prompt');
  if (enabled.artifact_write) toolSpecs.push('artifact_write: name, title, content');
  if (hasGithubContext) {
    if (enabled.github_pull) toolSpecs.push('github_pull: repo, branch');
    if (enabled.github_status) toolSpecs.push('github_status');
    if (enabled.github_push) toolSpecs.push('github_push: message');
    if (enabled.github_create_branch) toolSpecs.push('github_create_branch: branch');
    if (enabled.github_list_prs) toolSpecs.push('github_list_prs: state');
    if (enabled.github_create_pr) toolSpecs.push('github_create_pr: title, head, base, body');
    if (enabled.github_merge_pr) toolSpecs.push('github_merge_pr: pull_number, merge_method');
  }
  if (opts.allowOnlineTools) {
    if (enabled.web_search) toolSpecs.push('web_search: query');
    if (enabled.github_fetch) toolSpecs.push('github_fetch: repo');
    if (enabled.github_clone) toolSpecs.push('github_clone: repo');
  }
  if (enabled.studio_view) toolSpecs.push('studio_view: view');
  if (opts.mcpTools && opts.mcpTools.length > 0) {
    for (const mt of opts.mcpTools.slice(0, 8)) {
      toolSpecs.push(mt.qualifiedName);
    }
  }

  const activeFileNote = opts.activeFile
    ? `Open file (${opts.activeFile.path}):\n${opts.activeFile.content.slice(0, 480)}`
    : '';

  return [
    identity,
    fileListNote,
    activeFileNote,
    toolSpecs.length > 0 ? `Tools: ${toolSpecs.join(' | ')}.` : '',
    toolSpecs.length > 0
      ? `You have live tool access—never say you lack tools. Use workspace_read and workspace_replace for code edits, tsc --noEmit for built-in TypeScript/syntax checks, python_exec ({"code": "..."}) for multiline Python 3.12 code in /workspace, and linux_exec ({"command": "..."}) for shell utilities (sh, python3, node, cc/gcc, make, jq, curl, rg, tree). You are already root (never use sudo); for GitHub use github_status/github_pull/github_push/github_create_pr instead of git when no .git exists. Use workspace_list for file lists, read files with workspace_read before workspace_replace, and copy file paths verbatim. Never write tool names like workspace_grep inside bash blocks. Always finish final answers completely (never truncate with "..."). For casual chat, reply in plain text. To call a tool, output ONLY ONE <tool_call> block:\n<tool_call>\n{"name": "workspace_read", "arguments": {"path": "src/file.ts"}}\n</tool_call>`
      : '',
  ]
    .filter((line) => line.length > 0)
    .join('\n')
    .trim();
}

export interface LocalDynamicContextOptions {
  readonly text: string;
  readonly mode: 'agent' | 'ask' | 'edit';
  readonly wantsCodeContext: boolean;
  readonly projectRulesContext: string;
  readonly activeSkillsContext: string;
  readonly activeMcpTools: readonly { readonly qualifiedName: string; readonly description: string }[];
  readonly localFolderName: string | null;
  readonly activeGithubRepo: string | null;
  readonly filePaths: readonly string[];
  readonly attachedCount: number;
  readonly attachedSnippet: string;
  readonly askModeRetrievedSnippet?: string;
  readonly activeFile?: { readonly path: string; readonly content: string } | null;
}

/**
 * Builds lean per-turn dynamic context lines for small in-browser `.uor-r4` models.
 *
 * Critically, in Agent/Edit mode when the user has not explicitly attached files, we do NOT
 * auto-dump 1,100+ chars of raw workspace files into the user message—the agent has live
 * `workspace_grep`/`workspace_read` tools, and skipping unrequested RAG dumps cuts prefill
 * latency by ~6x–8x while preventing context-overload hallucinations on 1.5B–4B models.
 */
export function buildLocalDynamicContextLines(opts: LocalDynamicContextOptions): string[] {
  const lines: string[] = [];
  if (opts.wantsCodeContext) {
    const explicitlyMentionedPath = opts.filePaths.find((p) => opts.text.includes(p));
    const explicitlyAsksToListFiles =
      /\b(list|show|enumerate)\s+(?:all\s+|the\s+)?(?:workspace\s+|linux\s+workspace\s+|project\s+)?files?\b|\blist\s+(?:the\s+)?(?:linux\s+)?workspace\b/i.test(
        opts.text
      );
    if (opts.projectRulesContext) {
      const ruleLimit = explicitlyMentionedPath || explicitlyAsksToListFiles ? 110 : 180;
      const compactRules =
        opts.projectRulesContext.length > ruleLimit
          ? `${opts.projectRulesContext.slice(0, ruleLimit).trimEnd()}…`
          : opts.projectRulesContext;
      lines.push(compactRules);
    }
    if (opts.activeSkillsContext && !explicitlyMentionedPath && !explicitlyAsksToListFiles) {
      const compactSkills =
        opts.activeSkillsContext.length > 150
          ? `${opts.activeSkillsContext.slice(0, 150).trimEnd()}…`
          : opts.activeSkillsContext;
      lines.push(compactSkills);
    }
    if (opts.mode !== 'ask' && opts.activeMcpTools.length > 0) {
      lines.push(
        `MCP tools: ${opts.activeMcpTools
          .slice(0, 6)
          .map((t) => t.qualifiedName)
          .join(', ')}.`
      );
    }
    const envParts: string[] = [];
    if (opts.localFolderName) envParts.push(`PC folder "${opts.localFolderName}"`);
    if (opts.activeGithubRepo) envParts.push(`GitHub ${opts.activeGithubRepo}`);
    if (envParts.length > 0) {
      lines.push(`Connected: ${envParts.join(', ')}.`);
    }
    // Skip truncated 6-file preview when the user explicitly asks to list workspace files so
    // the model invokes `workspace_list` cleanly and saves ~60 prefill tokens.
    if (opts.filePaths.length > 0 && !explicitlyMentionedPath && !explicitlyAsksToListFiles) {
      const mentionsWorkflow = /workflow|^\s*\//i.test(opts.text);
      const filteredPaths = mentionsWorkflow
        ? opts.filePaths
        : opts.filePaths.filter((p) => !p.startsWith('.agent/workflows/'));
      const sourcePaths = filteredPaths.length > 0 ? filteredPaths : opts.filePaths;
      const previewPaths = sourcePaths.slice(0, 6);
      lines.push(
        `Workspace files: ${previewPaths.join(', ')}${sourcePaths.length > 6 ? ` (+${sourcePaths.length - 6} more)` : ''}.`
      );
    }
    // Only auto-inject RAG / active file excerpts in Ask mode (where tools are disabled)
    if (opts.mode === 'ask' && opts.attachedCount === 0) {
      if (opts.askModeRetrievedSnippet) {
        lines.push(opts.askModeRetrievedSnippet);
      } else if (opts.activeFile) {
        lines.push(
          `Active file (${opts.activeFile.path}):\n\`\`\`\n${opts.activeFile.content.slice(0, 360)}\n\`\`\``
        );
      }
    }
  }
  if (opts.attachedSnippet) {
    lines.push(opts.attachedSnippet);
  }
  return lines;
}

const WORKSPACE_OR_TOOL_INTENT_RE =
  /@\w|\.(ts|tsx|js|jsx|rs|py|md|json|css|html|wgsl|toml|yaml|yml|sh)\b|hopf_s3|uor-r4|workspace|active file|codebase|editor|refactor|file|folder|repo|github|\bgit\b|debug|\bfix\b|implement|artifact|walkthrough|terminal|shell|command|script|\btest\b|\bbuild\b|compile|lint|search|grep|\bread\b|\bwrite\b|\bedit\b|\bdelete\b|\bmcp\b|\bskill\b|plugin|\btool\b|\bproject\b|\brules?\b|\bcode\b|\bfunction\b|\bclass\b|\bcomponent\b|\bshader\b|webgpu|wasm|kernel|\bengine\b|\bpython3?\b|\bpip3?\b|\bpytest\b|\bmatplotlib\b|\bnumpy\b|\blinux\b|\balpine\b|\bplot\b|\bchart\b|\bgraph\b|\bvisualiz|\bvisualis|\bdiagram\b|\bmermaid\b|\bcalculate\b|\bcompute\b|\bsimulate\b|\bfibration\b|\b(?:run|execute)\b/i;

const ONLINE_TOOL_INTENT_RE =
  /\b(latest|news|weather|price|stock|score|today|current|look up|google|web|internet|online|wikipedia|fetch)\b|https?:\/\//i;

/**
 * Returns true only when the user turn actually involves workspace files, coding, tools,
 * skills, or MCP servers. Casual greetings and general chat stay clean so small local
 * models do not hallucinate JSON from project rules and so the KV cache prefix reuses 100%.
 */
export function shouldInjectWorkspaceContext(params: {
  readonly text: string;
  readonly mode: 'agent' | 'ask' | 'edit';
  readonly attachedCount: number;
}): boolean {
  if (params.mode === 'edit' || params.attachedCount > 0) return true;
  return WORKSPACE_OR_TOOL_INTENT_RE.test(params.text);
}

/**
 * Returns true when a local Agent-mode turn is plain casual conversation with no workspace,
 * coding, attachment, prior-tool, or online-search intent. Dropping the ~150-token tool-schema
 * block keeps small quantized models natural, cuts prefill latency, and gives earlier chat turns
 * ~5x more attention weight so the model tracks what it already asked.
 */
export function shouldUseLightCasualPrompt(params: {
  readonly text: string;
  readonly mode: 'agent' | 'ask' | 'edit';
  readonly attachedCount: number;
  readonly allowOnlineTools: boolean;
  readonly priorHadToolsOrAttachments: boolean;
}): boolean {
  if (params.mode !== 'agent') return false;
  if (params.attachedCount > 0 || params.priorHadToolsOrAttachments) return false;
  if (WORKSPACE_OR_TOOL_INTENT_RE.test(params.text)) return false;
  if (params.allowOnlineTools && ONLINE_TOOL_INTENT_RE.test(params.text)) return false;
  return true;
}

/**
 * Lightweight conversational system prompt (~30 tokens) used for casual chat turns on small
 * local `.uor-r4` models so formal tool schemas do not push replies into stiff canned reflexes.
 */
export function buildConvertedCasualSystemPrompt(opts: { readonly modelId: string }): string {
  const shortModel = opts.modelId.split('/').pop() ?? opts.modelId;
  return (
    `You are UOR-R4 (${shortModel}). ` +
    `Talk naturally, match the user's tone and energy, keep replies brief, and pay attention to earlier turns so you never repeat a question you already asked.`
  );
}


