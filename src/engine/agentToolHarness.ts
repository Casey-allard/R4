/**
 * UOR-R4 Sovereign Agentic Tool-Calling Harness
 *
 * Gives the in-browser UOR-R4 model (converted Qwen/SmolLM OR native GPU-trained UOR-R4):
 *   1. Crisp self-awareness (knows it runs locally inside the user's browser on Z/256Z
 *      Ternary bit-planes with 0 MatMul, Q15 Tsallis-16 sparse attention with 0 Softmax,
 *      and live 4D Hopf S^3 token tracing).
 *   2. Resilient ChatGPT/Cursor-style tool calling via `<tool_call>{...}</tool_call>`
 *      with automatic JSON grammar repair for smaller 0.5B–1.5B models:
 *        - `linux_exec`     : execute real Linux commands in the workspace shell
 *        - `web_search`     : live internet search (when online tools are enabled)
 *        - `github_fetch`   : inspect public GitHub repo metadata & README (when online)
 *        - `github_clone`   : download public GitHub repo files into the Studio workspace
 *        - `workspace_list` : list files in the Studio workspace
 *        - `workspace_read` : read any workspace file
 *        - `workspace_write`: propose an editable diff / create a file in the Studio editor
 *        - `studio_view`    : switch Studio views (`hopf`, `editor`, `architecture`, `benchmarks`, `terminal`)
 */

export type AgentToolName =
  | 'linux_exec'
  | 'web_search'
  | 'github_fetch'
  | 'github_clone'
  | 'workspace_list'
  | 'workspace_read'
  | 'workspace_write'
  | 'studio_view';

export interface AgentToolCall {
  readonly name: AgentToolName;
  readonly arguments: Record<string, unknown>;
}

const VALID_TOOL_NAMES = new Set<string>([
  'linux_exec',
  'web_search',
  'github_fetch',
  'github_clone',
  'workspace_list',
  'workspace_read',
  'workspace_write',
  'studio_view',
]);

export interface ParsedAgentOutput {
  readonly cleanText: string;
  readonly calls: AgentToolCall[];
}

/**
 * Grammar repair helper for small local models (0.5B–1.5B) that occasionally emit
 * trailing commas, single-quoted JSON keys, or slightly truncated closing braces inside `<tool_call>`.
 */
export function repairToolCallJson(raw: string): string {
  let s = raw.trim();
  if (!s) return s;

  // Strip accidental markdown fences inside <tool_call>
  s = s.replace(/^```(?:json|tool_call)?\s*/i, '').replace(/\s*```$/, '').trim();

  // Extract the first balanced or semi-balanced JSON object substring
  const firstBrace = s.indexOf('{');
  if (firstBrace > 0) s = s.slice(firstBrace);

  // Convert single-quoted JSON keys/values when the model emits Python-dict style JSON
  if (!s.includes('"') && s.includes("'")) {
    s = s.replace(/'([^'\\]*(?:\\.[^'\\]*)*)'/g, '"$1"');
  }

  // Remove trailing commas before } or ]
  s = s.replace(/,\s*([}\]])/g, '$1');

  // Auto-close missing trailing braces if model stopped 1–2 chars early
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
 * Extract structured `<tool_call>{...}</tool_call>` invocations (including unclosed trailing
 * `<tool_call>{...}` tags or fenced `tool_call`/`json` blocks) from raw model output.
 */
export function parseAgentToolCalls(text: string): ParsedAgentOutput {
  const calls: AgentToolCall[] = [];
  let cleaned = text;

  // 1. Primary native Qwen2.5/Hermes XML syntax: <tool_call>{...}</tool_call>
  const xmlRegex = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi;
  cleaned = cleaned.replace(xmlRegex, (fullMatch, inner: string) => {
    const parsed = tryParseToolObject(inner);
    if (parsed) {
      calls.push(parsed);
      return '';
    }
    return fullMatch;
  });

  // 2. Unclosed trailing <tool_call>{...} (when model stops right after closing brace)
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

  // 3. Fallback: fenced ```tool_call or ```json block that explicitly matches a valid studio tool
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
  readonly activeFile?: { readonly path: string; readonly content: string } | null;
  readonly filePaths?: readonly string[];
}

/**
 * Build a concise, token-efficient system prompt tailored for 135M–3B in-browser models
 * (keeps KV prefill fast while giving full self-awareness + Studio tool calling).
 */
export function buildConvertedAgentSystemPrompt(opts: AgentSystemPromptOptions): string {
  const shortModel = opts.modelId.split('/').pop() ?? opts.modelId;
  const backendLabel =
    opts.backend === 'webgpu-popcnt'
      ? 'WebGPU countOneBits()'
      : opts.backend === 'wasm-popcnt-4x'
        ? 'WASM SIMD128 popcnt'
        : 'JS Z/256Z popcnt';

  const identity =
    `You are UOR-R4, a helpful local AI assistant running offline inside the user's browser in UOR-R4 Studio ` +
    `(model: ${shortModel} on Z/256Z ternary bit-planes, 0 MatMul, Q15 Tsallis-16 sparse attention, 0 Softmax, ${backendLabel}, live 4D Hopf S^3 token tracing). ` +
    `Answer the user's question directly and concisely without repeating yourself.`;

  if (opts.mode === 'ask') {
    const activeNote = opts.activeFile
      ? `\nOpen file (${opts.activeFile.path}):\n${opts.activeFile.content.slice(0, 600)}`
      : '';
    return `${identity}${activeNote}`;
  }

  const tools: string[] = [
    'linux_exec({"command":"..."})',
    ...(opts.allowOnlineTools
      ? [
          'web_search({"query":"..."})',
          'github_fetch({"repo":"owner/name"})',
          'github_clone({"repo":"owner/name"})',
        ]
      : []),
    'workspace_list({})',
    'workspace_read({"path":"..."})',
    'workspace_write({"path":"...","content":"..."})',
    'studio_view({"view":"hopf|editor|models|traces|terminal"})',
  ];

  const activeFileNote = opts.activeFile
    ? `\nOpen file (${opts.activeFile.path}):\n${opts.activeFile.content.slice(0, 650)}`
    : '';

  return [
    identity,
    `Tools available if needed: ${tools.join(', ')}.`,
    'Only call a tool when the user explicitly asks to run a command, search the web, inspect/clone GitHub, read/edit files, or switch views, using: <tool_call>{"name":"linux_exec","arguments":{"command":"uname -a"}}</tool_call>',
    activeFileNote,
  ]
    .filter((line) => line.length > 0)
    .join('\n')
    .trim();
}
