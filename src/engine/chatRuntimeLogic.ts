/**
 * Pure runtime helpers for UOR-R4 Studio:
 * - Multi-endpoint profile persistence & available chat model discovery
 * - Configurable max output tokens, temperature, top-P, and custom system instructions
 * - Premature-acknowledgment recovery
 * - Slash commands, inline @file mention autocomplete, and Markdown chat export
 * - Side-by-side LCS line diff engine for undoable workspace file edits
 */

export type MaxOutputTokensSetting = 'auto' | number;

export const STORAGE_MAX_OUTPUT_TOKENS_KEY = 'uor-r4-max-output-tokens-v1';
export const STORAGE_GENERATION_SETTINGS_KEY = 'uor-r4-generation-settings-v1';
export const STORAGE_ENDPOINT_PROFILES_KEY = 'uor-r4-endpoint-profiles-v2';
export const LEGACY_STORAGE_ENDPOINT_KEY = 'uor-r4-browser-endpoint-v1';

export const MAX_OUTPUT_TOKEN_PRESETS: ReadonlyArray<{
  readonly value: MaxOutputTokensSetting;
  readonly label: string;
}> = [
  { value: 'auto', label: 'Auto' },
  { value: 1024, label: '1,024' },
  { value: 2048, label: '2,048' },
  { value: 4096, label: '4,096' },
  { value: 8192, label: '8,192' },
];

export const MIN_OUTPUT_TOKENS = 128;
export const MAX_OUTPUT_TOKENS = 32768;

export function sanitizeMaxOutputTokens(raw: unknown): MaxOutputTokensSetting {
  if (raw === 'auto' || raw === null || raw === undefined || raw === '') {
    return 'auto';
  }
  const num = typeof raw === 'number' ? raw : Number(String(raw).trim());
  if (!Number.isFinite(num) || num <= 0) {
    return 'auto';
  }
  return Math.max(MIN_OUTPUT_TOKENS, Math.min(MAX_OUTPUT_TOKENS, Math.round(num)));
}

export function loadMaxOutputTokensSetting(): MaxOutputTokensSetting {
  if (typeof window === 'undefined') return 'auto';
  try {
    const raw = window.localStorage.getItem(STORAGE_MAX_OUTPUT_TOKENS_KEY);
    if (!raw) return 'auto';
    return sanitizeMaxOutputTokens(raw);
  } catch {
    return 'auto';
  }
}

export function saveMaxOutputTokensSetting(setting: MaxOutputTokensSetting): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_MAX_OUTPUT_TOKENS_KEY, String(setting));
  } catch {
    // Ignore storage errors
  }
}

/**
 * Resolve `max_tokens` for an OpenAI-compatible browser endpoint request.
 * In `auto` mode, uses a generous 4096-token budget (paired with automatic continuation
 * when `finish_reason === 'length'`).
 */
export function resolveEndpointMaxTokens(setting: MaxOutputTokensSetting): number {
  if (setting === 'auto') return 4096;
  return Math.max(MIN_OUTPUT_TOKENS, Math.min(MAX_OUTPUT_TOKENS, Math.round(setting)));
}

/**
 * Resolves the effective browser KV cache window for a loaded `.uor-r4` model.
 * Gemma-4 E4B checkpoints exported from 1,024-token QAT runs natively support 128K context via
 * global proportional RoPE (theta = 1,000,000) and share KV across layers 24–41, so unlocking
 * them to 4,096 tokens uses only ~140 MB FP16 KV VRAM while 4×-ing prompt & reply capacity.
 */
export function resolveLocalKvCacheWindow(config: {
  readonly architecture?: string;
  readonly maxSeqLen?: number;
}): number {
  const rawMax = config.maxSeqLen && config.maxSeqLen > 0 ? config.maxSeqLen : 4096;
  if (config.architecture === 'gemma4' && rawMax >= 512) {
    return Math.max(4096, Math.min(8192, rawMax));
  }
  return Math.max(1024, Math.min(8192, rawMax));
}

/**
 * Resolve `maxNewTokens` for a locally loaded `.uor-r4` model running in the browser.
 * Respects the model's active KV cache window (`maxCacheLen`) so long answers never collide
 * with prompt capacity while lifting the old 260-token hard cap.
 */
export function resolveLocalMaxNewTokens(
  setting: MaxOutputTokensSetting,
  maxCacheLen = 3072
): number {
  const safeMaxForLocal = Math.max(256, maxCacheLen - 256);
  if (setting === 'auto') {
    return Math.min(2048, safeMaxForLocal);
  }
  return Math.max(MIN_OUTPUT_TOKENS, Math.min(safeMaxForLocal, Math.round(setting)));
}

// --- Auto-Adaptive Thinking Budget ---

export type ThinkingBudgetSetting = 'auto' | 'off' | 'fast' | 'balanced' | 'deep' | number;

export const STORAGE_THINKING_BUDGET_KEY = 'uor-r4-thinking-budget-v1';

export const THINKING_BUDGET_PRESETS: ReadonlyArray<{
  readonly value: ThinkingBudgetSetting;
  readonly label: string;
  readonly tokensHint: string;
}> = [
  { value: 'auto', label: 'Auto', tokensHint: 'Adaptive' },
  { value: 'off', label: 'Off', tokensHint: '0 tok' },
  { value: 'fast', label: 'Fast', tokensHint: '64 tok' },
  { value: 'balanced', label: 'Balanced', tokensHint: '192 tok' },
  { value: 'deep', label: 'Deep', tokensHint: '384 tok' },
];

export function sanitizeThinkingBudget(raw: unknown): ThinkingBudgetSetting {
  if (
    raw === 'auto' ||
    raw === 'off' ||
    raw === 'fast' ||
    raw === 'balanced' ||
    raw === 'deep'
  ) {
    return raw;
  }
  if (raw === null || raw === undefined || raw === '') return 'auto';
  const str = String(raw).trim().toLowerCase();
  if (str === 'auto' || str === 'off' || str === 'fast' || str === 'balanced' || str === 'deep') {
    return str;
  }
  const num = Number(str);
  if (!Number.isFinite(num) || num < 0) return 'auto';
  if (num === 0) return 'off';
  return Math.max(32, Math.min(2048, Math.round(num)));
}

export function loadThinkingBudgetSetting(): ThinkingBudgetSetting {
  if (typeof window === 'undefined') return 'auto';
  try {
    const raw = window.localStorage.getItem(STORAGE_THINKING_BUDGET_KEY);
    if (!raw) return 'auto';
    return sanitizeThinkingBudget(raw);
  } catch {
    return 'auto';
  }
}

export function saveThinkingBudgetSetting(setting: ThinkingBudgetSetting): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_THINKING_BUDGET_KEY, String(setting));
  } catch {
    // Ignore storage errors
  }
}

export function formatThinkingBudgetLabel(setting: ThinkingBudgetSetting): string {
  if (setting === 'auto') return 'Auto (Adaptive)';
  if (setting === 'off') return 'Off (Direct)';
  if (setting === 'fast') return 'Fast (64 tokens)';
  if (setting === 'balanced') return 'Balanced (192 tokens)';
  if (setting === 'deep') return 'Deep (384 tokens)';
  return `${setting} tokens`;
}

/**
 * Compute the effective token budget for internal reasoning (`<|channel>thought` / `<think>`)
 * on a turn. In `'auto'` mode, scales automatically with prompt complexity while capping at
 * 45% of `maxNewTokens` so thinking never starves the visible answer.
 */
export function resolveAdaptiveThinkingBudget(params: {
  readonly setting: ThinkingBudgetSetting;
  readonly prompt: string;
  readonly maxNewTokens: number;
  readonly hasAttachedFiles?: boolean;
}): number {
  const { setting, prompt, maxNewTokens, hasAttachedFiles = false } = params;
  const maxAllowed = Math.max(48, Math.floor(maxNewTokens * 0.45));

  if (setting === 'off') return 0;
  if (setting === 'fast') return Math.min(64, maxAllowed);
  if (setting === 'balanced') return Math.min(192, maxAllowed);
  if (setting === 'deep') return Math.min(384, maxAllowed);
  if (typeof setting === 'number') {
    return setting <= 0 ? 0 : Math.min(maxAllowed, Math.max(32, Math.round(setting)));
  }

  // 'auto': analyze prompt complexity in <0.05 ms
  const trimmed = prompt.trim();
  const lower = trimmed.toLowerCase();
  if (/^(hi|hello|hey|thanks|thank you|ok|okay|ping|test)[\s!.?]*$/i.test(trimmed)) {
    return 0;
  }

  const complexCue =
    /```|\b(debug|refactor|architect|implement|algorithm|optimize|compare|benchmark|prove|derive|design|migrate|security|audit|race condition|memory leak|step[- ]by[- ]step|explain why|how does .* work)\b/i.test(
      lower
    );
  const simpleCue =
    trimmed.length < 75 &&
    !hasAttachedFiles &&
    !complexCue &&
    /^(what is|what's|who is|define|list|give me|convert|translate|write a short|how many|when did|where is)\b/i.test(
      lower
    );

  let target: number;
  if (simpleCue || (trimmed.length < 48 && !hasAttachedFiles && !complexCue)) {
    target = 96;
  } else if (complexCue || hasAttachedFiles || trimmed.length >= 220) {
    target = 320;
  } else {
    target = 192;
  }
  return Math.min(maxAllowed, target);
}

// --- Generation Settings (Temperature, Top-P, Custom System Instructions) ---

export interface GenerationSettings {
  readonly temperature: number;
  readonly topP: number;
  readonly customInstructions: string;
}

export const DEFAULT_GENERATION_SETTINGS: GenerationSettings = {
  temperature: 0.35,
  topP: 0.9,
  customInstructions: '',
};

export const SYSTEM_INSTRUCTION_PRESETS: ReadonlyArray<{
  readonly id: string;
  readonly label: string;
  readonly text: string;
}> = [
  {
    id: 'concise-engineer',
    label: 'Concise Engineer',
    text: 'Be direct, technical, and concise. Prefer working code, concrete commands, and exact file paths over filler.',
  },
  {
    id: 'architect',
    label: 'Step-by-Step Architect',
    text: 'Before editing files, outline a clear numbered plan explaining trade-offs, invariants, and verification steps.',
  },
  {
    id: 'reviewer',
    label: 'Code Reviewer',
    text: 'Prioritize edge cases, correctness, performance bottlenecks, and security pitfalls. Cite specific line numbers and suggest minimal fixes.',
  },
  {
    id: 'teacher',
    label: 'Clear Explainer',
    text: 'Explain concepts in plain, intuitive language with concrete examples and short summaries before diving into formulas or code.',
  },
];

export function sanitizeGenerationSettings(raw: unknown): GenerationSettings {
  if (!raw || typeof raw !== 'object') {
    return { ...DEFAULT_GENERATION_SETTINGS };
  }
  const obj = raw as Record<string, unknown>;
  const rawTemp = typeof obj.temperature === 'number' ? obj.temperature : Number(obj.temperature);
  const rawTopP = typeof obj.topP === 'number' ? obj.topP : Number(obj.topP);
  const temperature = Number.isFinite(rawTemp)
    ? Math.round(Math.max(0, Math.min(1.5, rawTemp)) * 100) / 100
    : DEFAULT_GENERATION_SETTINGS.temperature;
  const topP = Number.isFinite(rawTopP)
    ? Math.round(Math.max(0.1, Math.min(1.0, rawTopP)) * 100) / 100
    : DEFAULT_GENERATION_SETTINGS.topP;
  const customInstructions =
    typeof obj.customInstructions === 'string'
      ? obj.customInstructions.slice(0, 4000)
      : '';
  return { temperature, topP, customInstructions };
}

export function loadGenerationSettings(): GenerationSettings {
  if (typeof window === 'undefined') return { ...DEFAULT_GENERATION_SETTINGS };
  try {
    const raw = window.localStorage.getItem(STORAGE_GENERATION_SETTINGS_KEY);
    if (!raw) return { ...DEFAULT_GENERATION_SETTINGS };
    return sanitizeGenerationSettings(JSON.parse(raw));
  } catch {
    return { ...DEFAULT_GENERATION_SETTINGS };
  }
}

export function saveGenerationSettings(settings: GenerationSettings): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(
      STORAGE_GENERATION_SETTINGS_KEY,
      JSON.stringify(sanitizeGenerationSettings(settings))
    );
  } catch {
    // Ignore storage errors
  }
}

// --- Multi-Endpoint Profiles (Keyless Local/LAN OpenAI-Compatible Nodes) ---

export interface EndpointProfile {
  readonly id: string;
  readonly name: string;
  readonly baseUrl: string;
  readonly apiKey?: string;
  readonly models: readonly string[];
  readonly discovered: boolean;
  readonly error?: string;
}

export function normalizeEndpointBaseUrl(rawUrl: string): string {
  return rawUrl.trim().replace(/\/+$/, '');
}

export function inferEndpointName(baseUrl: string, fallbackIndex = 1): string {
  const clean = normalizeEndpointBaseUrl(baseUrl);
  try {
    const u = new URL(clean);
    if (u.port === '11434') return 'Local Ollama';
    if (u.port === '1234') return 'LM Studio';
    if (u.port === '8000') return 'vLLM Server';
    if (u.port === '8080') return 'llama.cpp Server';
    return u.host || `Endpoint ${fallbackIndex}`;
  } catch {
    return `Endpoint ${fallbackIndex}`;
  }
}

export function createEndpointProfile(
  name: string,
  baseUrl: string,
  apiKey?: string
): EndpointProfile {
  const normalized = normalizeEndpointBaseUrl(baseUrl);
  const label = name.trim() || inferEndpointName(normalized);
  const cleanKey = apiKey?.trim();
  return {
    id: `ep-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    name: label.slice(0, 60),
    baseUrl: normalized,
    ...(cleanKey ? { apiKey: cleanKey } : {}),
    models: [],
    discovered: false,
  };
}

export function loadEndpointProfiles(): EndpointProfile[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_ENDPOINT_PROFILES_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as unknown;
      if (Array.isArray(parsed)) {
        return parsed
          .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
          .map((item, idx) => {
            const baseUrl = normalizeEndpointBaseUrl(String(item.baseUrl ?? ''));
            const models = Array.isArray(item.models)
              ? item.models.filter((m): m is string => typeof m === 'string' && m.trim().length > 0)
              : [];
            const cleanKey = typeof item.apiKey === 'string' && item.apiKey.trim()
              ? item.apiKey.trim()
              : undefined;
            return {
              id: typeof item.id === 'string' && item.id ? item.id : `ep-migrated-${idx}`,
              name:
                typeof item.name === 'string' && item.name.trim()
                  ? item.name.trim().slice(0, 60)
                  : inferEndpointName(baseUrl, idx + 1),
              baseUrl,
              ...(cleanKey ? { apiKey: cleanKey } : {}),
              models,
              discovered: Boolean(item.discovered) && models.length > 0,
            };
          })
          .filter((p) => p.baseUrl.length > 0);
      }
    }

    // One-time migration from legacy single browser endpoint setting
    const legacy = window.localStorage.getItem(LEGACY_STORAGE_ENDPOINT_KEY);
    if (legacy) {
      const parsed = JSON.parse(legacy) as { baseUrl?: string };
      const cleanUrl = normalizeEndpointBaseUrl(parsed.baseUrl ?? '');
      if (cleanUrl) {
        return [
          {
            id: 'ep-legacy-1',
            name: inferEndpointName(cleanUrl, 1),
            baseUrl: cleanUrl,
            models: [],
            discovered: false,
          },
        ];
      }
    }
  } catch {
    // Ignore corrupt cache
  }
  return [];
}

export function saveEndpointProfiles(profiles: readonly EndpointProfile[]): void {
  if (typeof window === 'undefined') return;
  try {
    const serializable = profiles.map((p) => ({
      id: p.id,
      name: p.name,
      baseUrl: normalizeEndpointBaseUrl(p.baseUrl),
      models: p.models,
      discovered: p.discovered,
    }));
    window.localStorage.setItem(STORAGE_ENDPOINT_PROFILES_KEY, JSON.stringify(serializable));
  } catch {
    // Ignore storage errors
  }
}

/**
 * Detect when an agentic model stops on round 0 with only a brief non-actionable
 * acknowledgment ("ok", "okay", "sure", "got it", etc.) without invoking any tool or
 * answering a substantive user request.
 */
export function isPrematureAckOnly(
  replyText: string,
  userPrompt: string,
  toolCallCount: number
): boolean {
  if (toolCallCount > 0) return false;
  const trimmedPrompt = userPrompt.trim();
  if (trimmedPrompt.length < 16) return false;

  // Ignore simple greetings or pure conversational sign-offs
  if (/^(hi|hello|hey|thanks|thank you|ok|okay|cool|nice|great|bye)[\s!.?]*$/i.test(trimmedPrompt)) {
    return false;
  }

  const clean = replyText.trim();
  if (!clean || clean.length > 220) return false;

  if (
    !clean.includes('```') &&
    /^(?:(?:to\s+summarize|sure|okay|ok|alright|certainly|great|first)[,:\s]+)?(?:i\s+(?:will|'ll)\s+(?:first\s+)?(?:run|execute|plot|create|write|check|list|search|read|inspect)|let\s+me\s+(?:first\s+)?(?:run|execute|plot|create|write|check|list|search|read|inspect))\b/i.test(
      clean
    )
  ) {
    return true;
  }

  if (clean.length > 48) return false;

  const normalized = clean
    .toLowerCase()
    .replace(/^[\s"'`*_-]+|[\s"'`*_.!,?:;]+$/g, '')
    .replace(/\s+/g, ' ');

  const ACK_PHRASES = new Set([
    'ok',
    'okay',
    'k',
    'sure',
    'sure thing',
    'yes',
    'yep',
    'got it',
    'understood',
    'alright',
    'all right',
    'roger',
    'will do',
    'on it',
    'sounds good',
    'done',
    'no problem',
    'of course',
    'certainly',
    'acknowledged',
    "i'll do that",
    'i will do that',
    'let me do that',
    'ok let me check',
    'okay let me check',
    'sure let me check',
  ]);

  return ACK_PHRASES.has(normalized);
}

const ARTIFACT_REQUEST_RE = /\b(walkthrough|artifact)\b/i;
const CREATE_VERB_RE = /\b(write|create|generate|make|draft|publish|save|produce|build)\b/i;
const MERMAID_ARTIFACT_REQUEST_RE =
  /\bmermaid\b[\s\S]{0,60}\b(?:diagram|artifact|chart|graph)\b|\b(?:live\s+)?(?:mermaid|architecture)\s+diagram\s+artifact\b/i;

function isArtifactCreationRequest(userPrompt: string): boolean {
  return (
    (ARTIFACT_REQUEST_RE.test(userPrompt) &&
      (CREATE_VERB_RE.test(userPrompt) ||
        /\bwith\s+(?:a|an)\s+(?:live\s+)?(?:mermaid|architecture|walkthrough|diagram|visual)\b/i.test(
          userPrompt
        ))) ||
    MERMAID_ARTIFACT_REQUEST_RE.test(userPrompt)
  );
}

const CHECKLIST_REQUEST_RE = /\b(checklist|task\s*plan)\b/i;
const EXECUTE_PLAN_REQUEST_RE =
  /^Execute\s+(?:the\s+remaining\s+planned\s+steps|this\s+planned\s+step)\b/i;
const WORKSPACE_LIST_REQUEST_RE =
  /\b(?:list|show|enumerate|display)\s+(?:all\s+|the\s+)?(?:workspace\s+|linux\s+workspace\s+|project\s+)?files?\b|\binspect\s+(?:all\s+|the\s+)?(?:workspace|linux\s+workspace|project)\s+files\b|\blist\s+(?:the\s+)?(?:linux\s+)?workspace\b/i;
const SHELL_COMMAND_REQUEST_RE =
  /\b(?:run|execute)\s+`?(?:uname|ls|pwd|whoami|node|tsc|python3?\s+(?:-[Vc]|--version|\S+\.py\b)|git|curl|wget|cat|wc|df|du|env|ps|echo|date|id|head|tail|find|grep|rg)\b|\buname\s+-[a-z]+\b/i;
const PYTHON_EXEC_REQUEST_RE =
  /\b(?:run|execute|use)\s+python\b(?!3?\s+(?:-[Vc]|--version))|\b(?:plot|visualiz|draw|graph|chart)\b[\s\S]{0,80}\b(?:python|matplotlib|projection|fibration|hopf)\b/i;
const UNFINISHED_NARRATION_TAIL_RE =
  /(?:the user wants|next,?\s*i (?:will|need to|should|can)|let me (?:now )?(?:write|create|build|call|draft|list|run)|i will now|now i will|now let's)\b[^\n]{0,140}\.?$/i;

export interface ExecutedToolLogLike {
  readonly name: string;
  readonly ok: boolean;
  readonly output?: string;
  readonly args?: Record<string, unknown>;
}

function hasWorkspaceListResult(logs: readonly ExecutedToolLogLike[]): boolean {
  return logs.some((l) => {
    if (!l.ok) return false;
    if (l.name === 'workspace_list') return true;
    if (l.name === 'linux_exec') {
      const cmd = String(l.args?.command ?? '');
      return /\b(?:ls|find|tree)\b/i.test(cmd);
    }
    return false;
  });
}

function hasLinuxExecResult(logs: readonly ExecutedToolLogLike[]): boolean {
  return logs.some((l) => l.ok && (l.name === 'linux_exec' || l.name === 'python_exec'));
}

function hasPythonExecResult(logs: readonly ExecutedToolLogLike[]): boolean {
  return logs.some((l) => l.ok && l.name === 'python_exec');
}

function extractExplicitShellCommand(userPrompt: string): string | null {
  const m =
    /\b(?:run|execute)\s+`?((?:uname|ls|pwd|whoami|node|python3?|git|env|ps|date|id|df|du)(?:\s+-[A-Za-z0-9]+)*)`?/i.exec(
      userPrompt
    ) ?? /\b(uname\s+-[A-Za-z]+)\b/i.exec(userPrompt);
  return m?.[1]?.trim() || null;
}

function areAllRequestedMultiStepsComplete(params: {
  readonly userPrompt: string;
  readonly executedLogs: readonly ExecutedToolLogLike[];
  readonly publishedArtifactCount: number;
  readonly taskStepCount: number;
}): boolean {
  const { userPrompt, executedLogs, publishedArtifactCount, taskStepCount } = params;
  if (executedLogs.length === 0 || !executedLogs.some((l) => l.ok)) return false;

  const wantsArtifact = isArtifactCreationRequest(userPrompt);
  const wantsChecklist =
    CHECKLIST_REQUEST_RE.test(userPrompt) && /\b(plan|create|make|build|write|draft)\b/i.test(userPrompt);
  const wantsList = WORKSPACE_LIST_REQUEST_RE.test(userPrompt);
  const wantsShell = SHELL_COMMAND_REQUEST_RE.test(userPrompt);
  const wantsPython = PYTHON_EXEC_REQUEST_RE.test(userPrompt);

  if (wantsArtifact && publishedArtifactCount === 0) return false;
  if (wantsChecklist && taskStepCount === 0) return false;
  if (wantsList && !hasWorkspaceListResult(executedLogs)) return false;
  if (wantsShell && !hasLinuxExecResult(executedLogs)) return false;
  if (wantsPython && !hasPythonExecResult(executedLogs) && !hasLinuxExecResult(executedLogs)) {
    return false;
  }

  return wantsArtifact || wantsChecklist || wantsList || wantsShell || wantsPython;
}

/**
 * Builds the round-N follow-up prompt right after executing agent tools so small local
 * models immediately execute the next requested step (e.g., `workspace_list` after
 * `linux_exec`, or `artifact_write` after `workspace_grep`) instead of stopping early
 * or truncating the final answer.
 */
export function buildPostToolFollowupPrompt(params: {
  readonly userPrompt: string;
  readonly toolResponsesText: string;
  readonly publishedArtifactCount: number;
  readonly enabledArtifactWrite: boolean;
  readonly taskStepCount: number;
  readonly enabledTaskPlan: boolean;
  readonly executedLogs?: readonly ExecutedToolLogLike[];
  readonly enabledWorkspaceList?: boolean;
  readonly enabledLinuxExec?: boolean;
}): string {
  const {
    userPrompt,
    toolResponsesText,
    publishedArtifactCount,
    enabledArtifactWrite,
    taskStepCount,
    enabledTaskPlan,
    executedLogs = [],
    enabledWorkspaceList = true,
    enabledLinuxExec = true,
  } = params;

  const hasUsableToolResult =
    !/\b(?:no matches for|file not found|duplicate call skipped)\b/i.test(toolResponsesText) &&
    !/ok="false"/.test(toolResponsesText);

  if (publishedArtifactCount > 0 && isArtifactCreationRequest(userPrompt)) {
    return `${toolResponsesText}\nThe artifact (and any live Mermaid diagram inside it) is now published and displayed inline. Give a concise 2-3 sentence final summary of what you explained and published, without calling any more tools.`;
  }

  if (taskStepCount > 0 && CHECKLIST_REQUEST_RE.test(userPrompt)) {
    return `${toolResponsesText}\nSummarize the concrete optimization steps you planned above and the exact functions or bottlenecks they target in 2-3 sentences, without calling any more tools.`;
  }

  if (
    hasUsableToolResult &&
    enabledWorkspaceList &&
    !EXECUTE_PLAN_REQUEST_RE.test(userPrompt) &&
    WORKSPACE_LIST_REQUEST_RE.test(userPrompt) &&
    !hasWorkspaceListResult(executedLogs)
  ) {
    return `${toolResponsesText}\nNow complete the remaining step by listing the workspace files. Output ONLY:\n<tool_call>\n{"name": "workspace_list", "arguments": {}}\n</tool_call>`;
  }

  if (
    hasUsableToolResult &&
    enabledLinuxExec &&
    SHELL_COMMAND_REQUEST_RE.test(userPrompt) &&
    !hasLinuxExecResult(executedLogs)
  ) {
    return `${toolResponsesText}\nNow run the requested Linux shell command using linux_exec. Output ONLY:\n<tool_call>\n{"name": "linux_exec", "arguments": {"command": "..."}}\n</tool_call>`;
  }

  if (
    hasUsableToolResult &&
    enabledArtifactWrite &&
    publishedArtifactCount === 0 &&
    isArtifactCreationRequest(userPrompt)
  ) {
    return `${toolResponsesText}\nDo not repeat the search lines. Start immediately with <tool_call> for artifact_write (fields: name, title, content) summarizing the real files, functions, and findings above in Markdown.`;
  }

  if (
    hasUsableToolResult &&
    enabledTaskPlan &&
    taskStepCount === 0 &&
    CHECKLIST_REQUEST_RE.test(userPrompt) &&
    /\b(plan|create|make|build|write|draft)\b/i.test(userPrompt)
  ) {
    return `${toolResponsesText}\nDo not repeat the code. Call task_plan using <tool_call> with 3 to 5 specific, actionable optimization steps referencing real functions, allocations, or operations in the file above (each item has "title" and "status": "pending"). Never use generic titles like "Step 1" or "Step 2".`;
  }

  if (!hasUsableToolResult && /\bfile not found\b/i.test(toolResponsesText)) {
    return `${toolResponsesText}\nThat file does not exist. Call workspace_list if you need exact paths, or reply concisely without guessing filenames.`;
  }

  if (!hasUsableToolResult && /\btarget substring was not found\b/i.test(toolResponsesText)) {
    return `${toolResponsesText}\nYour workspace_replace target text did not match the file verbatim. Call workspace_read on that file first to inspect the exact lines, then retry workspace_replace.`;
  }

  if (
    !hasUsableToolResult &&
    /\b(?:missing required|missing shell command|missing python code)\b/i.test(toolResponsesText)
  ) {
    return `${toolResponsesText}\nYour last tool call omitted a required parameter. Re-emit the <tool_call> using the exact required JSON field shown in the error above.`;
  }

  if (!hasUsableToolResult && /\boffline mode is active\b/i.test(toolResponsesText)) {
    return `${toolResponsesText}\nDo NOT retry online tools while Web mode is off. Briefly inform the user and suggest enabling Web in the composer or settings.`;
  }

  if (
    !hasUsableToolResult &&
    /<tool_response\s+name="python_exec"\s+ok="false">/i.test(toolResponsesText)
  ) {
    const isRejectedNotice = /\b(?:is not needed for this step|Duplicate call skipped)\b/i.test(
      toolResponsesText
    );
    const pyFailCount = executedLogs.filter((l) => l.name === 'python_exec' && !l.ok).length;
    if (isRejectedNotice || pyFailCount >= 2) {
      return `${toolResponsesText}\nDo NOT call python_exec again. Briefly report the exact Python error above (or give a concise summary without calling any more tools).`;
    }
    const surfaceHint = /2-dimensional|plot_surface/i.test(toolResponsesText)
      ? ' If plotting 1D arrays x, y, z on a 3D axes, use ax.plot(x, y, z) or ax.scatter(x, y, z) instead of ax.plot_surface (or create 2D grids with np.meshgrid).'
      : '';
    const mpl3dHint = /mpl_toolkits|mpl_3d|Axes3D|plot3D|plot3d|super\(\)\.plot|projection|gca\(|No module named/i.test(
      toolResponsesText
    )
      ? ' For 3D plots use standard matplotlib: import matplotlib.pyplot as plt; fig = plt.figure(); ax = fig.add_subplot(111, projection="3d"); ax.plot(x, y, z) (never import mpl_3d, call Axes3D.plot3D directly on the class, or pass projection to gca()).'
      : '';
    return `${toolResponsesText}\nYour Python script exited with an error and NO plot was saved. Fix the exact bug in the traceback above (include import numpy as np and import matplotlib.pyplot as plt, and use vectorized NumPy operations instead of scalar if-checks on arrays).${surfaceHint}${mpl3dHint} Output ONLY valid <tool_call>\n{"name": "python_exec", "arguments": {"code": "..."}}\n</tool_call> with no extra JSON keys.`;
  }

  if (
    !hasUsableToolResult &&
    /<tool_response\s+name="linux_exec"\s+ok="false">/i.test(toolResponsesText)
  ) {
    if (/unavailable in this browser sandbox|not installed in this browser-only Linux sandbox/i.test(toolResponsesText)) {
      return `${toolResponsesText}\nSkip that shell command and continue the user's coding task directly: call workspace_read to inspect the target file and workspace_replace to apply concrete edits, or give a concise technical answer directly from the workspace files.`;
    }
    return `${toolResponsesText}\nThe command failed. Check the exit code and stderr above, fix the syntax or tool choice (you are already root without sudo; use workspace_read/workspace_replace for code edits, tsc --noEmit for built-in syntax checks, python_exec for Python code, and github_status/github_pull for repo status when no .git exists), and retry once with a corrected command or explain the error concisely.`;
  }

  if (
    hasUsableToolResult &&
    hasPythonExecResult(executedLogs) &&
    (/\[Saved plot:/i.test(toolResponsesText) || PYTHON_EXEC_REQUEST_RE.test(userPrompt))
  ) {
    return `${toolResponsesText}\nPython execution succeeded (and any generated plot is already displayed inline to the user). Answer the user's question directly in 2-3 concise sentences summarizing the plotted geometry, printed values, or findings above—never mention font caches or say "no further text is provided"—without repeating the full script or calling more tools. Do NOT emit any Markdown image links like ![](...) — the plot is already rendered inline.`;
  }

  if (
    areAllRequestedMultiStepsComplete({
      userPrompt,
      executedLogs,
      publishedArtifactCount,
      taskStepCount,
    })
  ) {
    return `${toolResponsesText}\nAll requested tool steps are complete. Give a concise, factual final summary covering the exact command output and real workspace files above. Do not call more tools, do not invent extra filenames, and do not repeat lines.`;
  }

  if (hasUsableToolResult && EXECUTE_PLAN_REQUEST_RE.test(userPrompt)) {
    if (
      executedLogs.some(
        (l) => l.ok && (l.name === 'workspace_replace' || l.name === 'workspace_write')
      )
    ) {
      return `${toolResponsesText}\nYour workspace edit succeeded (see the auto-check output above). Give a concise 2-3 sentence summary of the exact optimization applied and the diagnostics status, without calling unrelated tools.`;
    }
    if (executedLogs.some((l) => l.ok && l.name === 'workspace_read')) {
      return `${toolResponsesText}\nYou have read the target file above. Apply one concrete improvement directly now using workspace_replace (copy an exact target snippet verbatim from the file above and provide the improved replacement), or explain concisely why no edit is needed.`;
    }
  }

  return `${toolResponsesText}\nIf the user's request still needs another tool (such as workspace_list, workspace_read, linux_exec, artifact_write, or task_plan), call it now; otherwise give a complete final answer covering the tool output above without truncating with "...".`;
}

function splitPathTokens(p: string): {
  readonly ext: string;
  readonly dirs: string[];
  readonly stem: string;
  readonly stemTokens: string[];
  readonly alphaStemTokens: string[];
} {
  const clean = p.trim().replace(/^\/+/, '').replace(/\\/g, '/').toLowerCase();
  const parts = clean.split('/').filter(Boolean);
  const fileName = parts[parts.length - 1] ?? '';
  const dirs = parts.slice(0, -1);
  const lastDot = fileName.lastIndexOf('.');
  const ext = lastDot > 0 ? fileName.slice(lastDot) : '';
  const stem = lastDot > 0 ? fileName.slice(0, lastDot) : fileName;
  const stemTokens = stem.split(/[_\-.\s]+/).filter((t) => t.length >= 2);
  const alphaStemTokens = stemTokens.filter((t) => /[a-z]{3,}/.test(t));
  return { ext, dirs, stem, stemTokens, alphaStemTokens };
}

/**
 * Resolves a workspace file path resiliently when small quantized local models slightly
 * mutate digits or underscores inside a filename (e.g. `src/engine/hopf_30.12.2.ts` ->
 * `src/engine/hopf_s3_q30.ts`), while returning `null` for genuinely nonexistent files.
 */
export function resolveWorkspaceFilePath(
  requestedPath: string,
  filePaths: readonly string[],
  userPrompt = ''
): string | null {
  const rawClean = requestedPath
    .trim()
    .replace(/^\/+/, '')
    .replace(/\\/g, '/')
    .replace(/\.\s+(tsx?|jsx?|mjs|cjs|mts|cts|json|py|md|rs|cu|cuh|css|html|sh|ya?ml|toml)\b/gi, '.$1');
  if (!rawClean || filePaths.length === 0) return null;
  const rawLower = rawClean.toLowerCase();

  // 1. Exact or case-insensitive match (preserves real `workspace/...` paths if present)
  const rawExact =
    filePaths.find((p) => p === rawClean) ??
    filePaths.find((p) => p.toLowerCase() === rawLower);
  if (rawExact) return rawExact;

  // Strip redundant `./` or `workspace/` prefix often emitted by Gemma-4 (`workspace/src/App.tsx`)
  const clean = rawClean.replace(/^(?:\.\/|workspace\/)+/i, '');
  if (!clean) return null;
  const lower = clean.toLowerCase();
  if (clean !== rawClean) {
    const strippedExact =
      filePaths.find((p) => p === clean) ??
      filePaths.find((p) => p.toLowerCase() === lower);
    if (strippedExact) return strippedExact;
  }

  // 2. Unique suffix match (e.g. `hopf_s3_q30.ts` -> `src/engine/hopf_s3_q30.ts`)
  const suffixMatches = filePaths.filter((p) => p.toLowerCase().endsWith(`/${lower}`));
  if (suffixMatches.length === 1) return suffixMatches[0];

  const reqInfo = splitPathTokens(clean);

  // 3. Explicit path mentioned in the user prompt when requestedPath is a plausible typo of it
  if (userPrompt) {
    const promptLower = userPrompt.toLowerCase();
    const mentionedPaths = filePaths.filter((p) => promptLower.includes(p.toLowerCase()));
    if (mentionedPaths.length > 0) {
      let bestMentioned: string | null = null;
      let bestOverlap = 0;
      for (const candidate of mentionedPaths) {
        const candInfo = splitPathTokens(candidate);
        let overlap = 0;
        if (reqInfo.ext && reqInfo.ext === candInfo.ext) overlap += 1;
        for (const d of reqInfo.dirs) {
          if (candInfo.dirs.includes(d)) overlap += 1;
        }
        for (const tok of reqInfo.alphaStemTokens) {
          if (candInfo.alphaStemTokens.includes(tok) || candInfo.stem.includes(tok)) {
            overlap += 3;
          }
        }
        const prefixLen = Math.min(4, reqInfo.stem.length, candInfo.stem.length);
        if (prefixLen >= 3 && reqInfo.stem.slice(0, prefixLen) === candInfo.stem.slice(0, prefixLen)) {
          overlap += 2;
        }
        if (overlap > bestOverlap) {
          bestOverlap = overlap;
          bestMentioned = candidate;
        }
      }
      if (bestMentioned && bestOverlap >= 3) {
        return bestMentioned;
      }
    }
  }

  // 4. Unique fuzzy token match across workspace files (requires shared alphabetic stem & extension)
  let bestPath: string | null = null;
  let bestScore = 0;
  let secondBestScore = 0;

  for (const candidate of filePaths) {
    const candInfo = splitPathTokens(candidate);
    if (reqInfo.ext && candInfo.ext && reqInfo.ext !== candInfo.ext) continue;

    let alphaMatches = 0;
    for (const tok of reqInfo.alphaStemTokens) {
      if (candInfo.alphaStemTokens.includes(tok) || candInfo.stem.includes(tok)) {
        alphaMatches += 1;
      }
    }
    const prefixLen = Math.min(4, reqInfo.stem.length, candInfo.stem.length);
    const hasPrefixMatch =
      prefixLen >= 3 && reqInfo.stem.slice(0, prefixLen) === candInfo.stem.slice(0, prefixLen);

    // Require genuine lexical similarity in the filename stem itself so unrelated files never match
    if (alphaMatches === 0 && !hasPrefixMatch) continue;

    let score = alphaMatches * 3 + (hasPrefixMatch ? 2 : 0);
    for (const d of reqInfo.dirs) {
      if (candInfo.dirs.includes(d)) score += 1;
    }
    for (const tok of reqInfo.stemTokens) {
      if (/^\d+$/.test(tok) && candInfo.stem.includes(tok)) {
        score += 1;
      }
    }

    if (score > bestScore) {
      secondBestScore = bestScore;
      bestScore = score;
      bestPath = candidate;
    } else if (score > secondBestScore) {
      secondBestScore = score;
    }
  }

  if (bestPath && bestScore >= 4 && bestScore > secondBestScore) {
    return bestPath;
  }

  return null;
}

/**
 * Detects an obviously cut-off fragment left behind when the repetition-loop guard or a small
 * local model stops mid-sentence, mid-identifier, or with a truncated ellipsis stub
 * (e.g. ``The file `src/engine/30`` or `The Linux version is: 4.19.0-...`).
 */
export function isTruncatedLoopFragment(text: string): boolean {
  const t = text.trim();
  if (!t) return true;
  const fenceCount = (t.match(/```/g) ?? []).length;
  if (fenceCount % 2 === 1) return true;
  const backtickCount = (t.match(/`/g) ?? []).length;
  if (backtickCount % 2 === 1) return true;
  // Unclosed markdown link/image tail, e.g. `[![Walkthrough](walkthrough.` or `[Walkthrough](`
  if (/\[[^\]]*\]\([^)\n]*$/.test(t) || /\[!?\[?[^\]\n]{1,40}$/.test(t)) return true;
  // Truncated ellipsis stub such as `The Linux version is: 4.19.0-...` or trailing `...` on a short reply
  if (/(?:[-_./:\\]\s*(?:\.\.\.|…)|(?:\.\.\.|…))\s*$/.test(t) && t.length < 120) return true;
  if (/[\/_(:-]$/.test(t)) return true;
  if (t.length < 48 && !/[.!?)"'\]]$/.test(t)) return true;
  return false;
}

/**
 * Decides whether a local model's post-tool final reply should be replaced with the exact
 * deterministic summary of executed tool outputs (preventing hallucinated file lists or
 * incrementing-counter loop debris from reaching the user when real tool results exist).
 */
export function shouldReplaceLoopedReplyWithToolSummary(params: {
  readonly candidateText: string;
  readonly stoppedReason?: string;
  readonly executedLogs: readonly ExecutedToolLogLike[];
  readonly publishedArtifactNames: readonly string[];
  readonly taskStepCount?: number;
}): boolean {
  const {
    candidateText,
    stoppedReason,
    executedLogs,
    publishedArtifactNames,
    taskStepCount = 0,
  } = params;
  const hasRealToolOutputs =
    executedLogs.length > 0 || publishedArtifactNames.length > 0 || taskStepCount > 0;
  if (!hasRealToolOutputs) return false;

  const trimmed = candidateText.trim();
  if (!trimmed) return true;

  // If the generation loop broke on an n-gram or template/counter loop after tools already ran,
  // prefer the grounded tool summary over potentially hallucinated loop-prefix text.
  if (stoppedReason === 'loop') return true;

  if (
    isTruncatedLoopFragment(trimmed) &&
    (/(?:\.\.\.|…)\s*$/.test(trimmed) || trimmed.length < 48)
  ) {
    return true;
  }

  return false;
}

/**
 * Formats a clean, factual Markdown summary directly from real executed tool outputs when a
 * small local model still returns an empty or truncated stub after recovery.
 */
export function buildDeterministicToolFallbackSummary(params: {
  readonly executedLogs: readonly ExecutedToolLogLike[];
  readonly publishedArtifactNames: readonly string[];
  readonly taskSteps?: readonly { readonly title: string }[];
}): string {
  const { executedLogs, publishedArtifactNames, taskSteps } = params;
  if (publishedArtifactNames.length > 0) {
    return `Published ${publishedArtifactNames.map((n) => `**${n}**`).join(', ')} based on the workspace search above.`;
  }
  if (taskSteps && taskSteps.length > 0) {
    return `Created a ${taskSteps.length}-step checklist above:\n${taskSteps.map((s, idx) => `${idx + 1}. ${s.title}`).join('\n')}`;
  }
  const okLogs = executedLogs.filter((l) => l.ok && (l.output ?? '').trim().length > 0);
  if (okLogs.length === 0) {
    if (executedLogs.length === 0) return '';
    const lastFailed = [...executedLogs]
      .reverse()
      .find((l) => !l.ok && (l.output ?? '').trim().length > 0);
    const errLines = (lastFailed?.output ?? '')
      .split('\n')
      .map((line) => line.trim())
      .filter((line) => line.length > 0 && !/^\[[^\]]+\](?:\s*\[[^\]]+\])*$/.test(line));
    const errTail = errLines[errLines.length - 1]?.slice(0, 220);
    const baseMsg = `Completed ${executedLogs.filter((l) => l.ok).length}/${executedLogs.length} tool step${executedLogs.length === 1 ? '' : 's'} — expand the tool card${executedLogs.length === 1 ? '' : 's'} above for full output.`;
    return errTail ? `${baseMsg}\n\nLast error: \`${errTail}\`` : baseMsg;
  }

  const sections: string[] = [];
  for (const log of okLogs) {
    const out = (log.output ?? '').trim();
    if (log.name === 'linux_exec') {
      const cmd = String(log.args?.command ?? '').trim();
      const firstLines = out.split('\n').slice(0, 8).join('\n');
      sections.push(cmd ? `**\`${cmd}\`:**\n\`\`\`\n${firstLines}\n\`\`\`` : `\`\`\`\n${firstLines}\n\`\`\``);
    } else if (log.name === 'python_exec') {
      const firstLines = out.split('\n').slice(0, 10).join('\n');
      sections.push(`**Python output:**\n\`\`\`\n${firstLines}\n\`\`\``);
    } else if (log.name === 'workspace_list') {
      const fileLines = out
        .split('\n')
        .map((line) => line.trim())
        .filter(Boolean)
        .slice(0, 20);
      sections.push(`**Workspace files (${fileLines.length}):**\n${fileLines.map((l) => `- \`${l}\``).join('\n')}`);
    } else if (log.name === 'workspace_read') {
      const path = String(log.args?.path ?? 'file').trim();
      sections.push(`Read **\`${path}\`** (${out.split('\n').length} lines).`);
    } else if (log.name === 'workspace_grep') {
      const q = String(log.args?.query ?? '').trim();
      const hits = out.split('\n').filter(Boolean).slice(0, 6);
      sections.push(`**Search results for \`${q}\`:**\n${hits.map((h) => `- ${h}`).join('\n')}`);
    } else {
      sections.push(`**${log.name}:** ${out.slice(0, 260)}`);
    }
  }
  return sections.join('\n\n');
}

/**
 * Returns the exact `<tool_call>` assistant prefix to prefill when a local `.uor-r4` turn
 * must execute a concrete workspace tool:
 * - Round 0: explicit file read (`Read src/engine/hopf_s3_q30.ts ...`), explicit Python run
 *   (`Run Python to plot ...` -> `python_exec`), explicit shell run (`Run uname -a ...`),
 *   explicit workspace search (`Search workspace for ...`), or explicit file listing
 *   (`List files in the workspace`) so 1.5B models never skip tools (`Tool 0`) and
 *   hallucinate fake bash/python snippets.
 * - Round N (>0): narrowed follow-up step (`workspace_list`, `linux_exec`, `python_exec`,
 *   `artifact_write`, or `task_plan`).
 * Open-ended questions, casual chat, and non-tool prompts always return `undefined`.
 */
export function resolveMandatoryToolPrefix(params: {
  readonly roundAllowedTools: readonly string[];
  readonly userPrompt: string;
  readonly executedLogs: readonly ExecutedToolLogLike[];
  readonly publishedArtifactCount: number;
  readonly taskStepCount: number;
  readonly filePaths?: readonly string[];
}): string | undefined {
  const {
    roundAllowedTools,
    userPrompt,
    executedLogs,
    publishedArtifactCount,
    taskStepCount,
    filePaths = [],
  } = params;

  if (roundAllowedTools.length === 0) return undefined;

  // Round 0 grounding for explicit workspace/shell commands
  if (executedLogs.length === 0) {
    const isTutorial = /\b(?:how\s+(?:do\s+i|to)|explain\s+(?:the\s+|this\s+)?command|what\s+does)\b/i.test(
      userPrompt
    );
    if (!isTutorial) {
      if (
        roundAllowedTools.includes('workspace_read') &&
        filePaths.length > 0 &&
        (/\b(?:read|open|inspect|review|analyze|examine|audit|check|summarize)\b/i.test(userPrompt) ||
          EXECUTE_PLAN_REQUEST_RE.test(userPrompt))
      ) {
        const promptLower = userPrompt.toLowerCase();
        const mentionedPath = filePaths.find((p) => promptLower.includes(p.toLowerCase()));
        if (mentionedPath) {
          return `<tool_call>\n{"name": "workspace_read", "arguments": {"path": ${JSON.stringify(mentionedPath)}`;
        }
      }
      if (
        roundAllowedTools.includes('python_exec') &&
        PYTHON_EXEC_REQUEST_RE.test(userPrompt) &&
        !SHELL_COMMAND_REQUEST_RE.test(userPrompt)
      ) {
        return `<tool_call>\n{"name": "python_exec", "arguments": {"code": "`;
      }
      if (
        roundAllowedTools.includes('linux_exec') &&
        SHELL_COMMAND_REQUEST_RE.test(userPrompt)
      ) {
        const explicitCmd = extractExplicitShellCommand(userPrompt);
        return explicitCmd
          ? `<tool_call>\n{"name": "linux_exec", "arguments": {"command": ${JSON.stringify(explicitCmd)}`
          : `<tool_call>\n{"name": "linux_exec", "arguments": {"command": "`;
      }
      if (
        roundAllowedTools.includes('workspace_grep') &&
        /\b(?:search|grep|find)\s+(?:the\s+)?(?:workspace|codebase|project|repo|files?)\s+for\b/i.test(
          userPrompt
        )
      ) {
        return `<tool_call>\n{"name": "workspace_grep", "arguments": {"query": "`;
      }
      if (
        roundAllowedTools.includes('workspace_list') &&
        WORKSPACE_LIST_REQUEST_RE.test(userPrompt)
      ) {
        return `<tool_call>\n{"name": "workspace_list", "arguments": {`;
      }
      if (
        roundAllowedTools.includes('artifact_write') &&
        publishedArtifactCount === 0 &&
        MERMAID_ARTIFACT_REQUEST_RE.test(userPrompt)
      ) {
        const isE8 = /\bE8\b/i.test(userPrompt) && /\bH4\b/i.test(userPrompt);
        const fileName = isE8 ? 'e8-architecture.md' : 'architecture-diagram.md';
        const title = isE8 ? 'E8 = H4 + phi*H4 Architecture' : 'Architecture Diagram';
        const starterNode = isE8 ? '  H4[H4 600-cell] --> ' : '';
        return `<tool_call>\n{"name": "artifact_write", "arguments": {"name": "${fileName}", "title": "${title}", "content": "# ${title}\\n\\n\`\`\`mermaid\\ngraph TD\\n${starterNode}`;
      }
    }
    return undefined;
  }

  if (roundAllowedTools.length !== 1) return undefined;

  const onlyTool = roundAllowedTools[0];
  if (
    onlyTool === 'python_exec' &&
    executedLogs.length === 1 &&
    !executedLogs[0].ok &&
    executedLogs[0].name === 'python_exec'
  ) {
    return `<tool_call>\n{"name": "python_exec", "arguments": {"code": "`;
  }

  const hasAnyOkTool = executedLogs.some((l) => l.ok);
  if (!hasAnyOkTool) return undefined;

  if (
    onlyTool === 'workspace_list' &&
    WORKSPACE_LIST_REQUEST_RE.test(userPrompt) &&
    !hasWorkspaceListResult(executedLogs)
  ) {
    return `<tool_call>\n{"name": "workspace_list", "arguments": {`;
  }

  if (
    onlyTool === 'linux_exec' &&
    SHELL_COMMAND_REQUEST_RE.test(userPrompt) &&
    !hasLinuxExecResult(executedLogs)
  ) {
    const explicitCmd = extractExplicitShellCommand(userPrompt);
    return explicitCmd
      ? `<tool_call>\n{"name": "linux_exec", "arguments": {"command": ${JSON.stringify(explicitCmd)}`
      : `<tool_call>\n{"name": "linux_exec", "arguments": {"command": "`;
  }

  if (
    onlyTool === 'python_exec' &&
    PYTHON_EXEC_REQUEST_RE.test(userPrompt) &&
    !hasPythonExecResult(executedLogs)
  ) {
    return `<tool_call>\n{"name": "python_exec", "arguments": {"code": "`;
  }

  const hasUsableContext = executedLogs.some(
    (l) =>
      l.ok &&
      (l.name === 'workspace_grep' || l.name === 'workspace_read' || l.name === 'workspace_list') &&
      !/^no matches for /i.test((l.output ?? '').trim())
  );
  if (!hasUsableContext) return undefined;

  if (onlyTool === 'artifact_write' && publishedArtifactCount === 0) {
    const isPlan = /\bimplementation\s+plan\b/i.test(userPrompt);
    const fileName = isPlan ? 'implementation_plan.md' : 'walkthrough.md';
    const title = isPlan ? 'Implementation Plan' : 'Walkthrough';
    return `<tool_call>\n{"name": "artifact_write", "arguments": {"name": "${fileName}", "title": "${title}", "content": "# ${title}\\n`;
  }

  if (onlyTool === 'task_plan' && taskStepCount === 0) {
    return `<tool_call>\n{"name": "task_plan", "arguments": {"steps": [{"title": "`;
  }

  return undefined;
}

/**
 * Redirects either:
 * - a `workspace_grep` call whose query is actually a workspace file path or filename pattern
 *   (e.g. `src/engine/hopf_.*.ts`) into a direct `workspace_read`, OR
 * - a `workspace_read` call whose path has a minor quantized-model typo
 *   (e.g. `src/engine/hopf_30.12.2.ts`) into the exact matching workspace file (`src/engine/hopf_s3_q30.ts`).
 */
export function resolveWorkspaceReadRedirect(params: {
  readonly callName: string;
  readonly callArgs: Record<string, unknown>;
  readonly userPrompt: string;
  readonly filePaths: readonly string[];
  readonly enabledWorkspaceRead: boolean;
}): { readonly path: string } | null {
  const { callName, callArgs, userPrompt, filePaths, enabledWorkspaceRead } = params;
  if (!enabledWorkspaceRead || filePaths.length === 0) {
    return null;
  }

  if (callName === 'workspace_read') {
    const rawPath = String(callArgs.path ?? '').trim().replace(/^\/+/, '');
    if (!rawPath || filePaths.includes(rawPath)) return null;
    const resolved = resolveWorkspaceFilePath(rawPath, filePaths, userPrompt);
    return resolved && resolved !== rawPath ? { path: resolved } : null;
  }

  if (callName !== 'workspace_grep') {
    return null;
  }

  const query = String(callArgs.query ?? '').trim().replace(/^\/+/, '');
  if (!query) return null;

  const looksLikePath = /[/.]/.test(query) || /\.[a-z0-9]{1,5}$/i.test(query);
  if (!looksLikePath) return null;

  // 1. Direct exact/suffix/fuzzy path resolution
  const direct = resolveWorkspaceFilePath(query, filePaths, userPrompt);
  if (direct) return { path: direct };

  // 2. Regex/glob-like query matching a unique file path (e.g. `src/engine/hopf_.*.ts`)
  try {
    const re = new RegExp(query, 'i');
    const regexMatches = filePaths.filter((p) => re.test(p));
    if (regexMatches.length === 1) return { path: regexMatches[0] };
  } catch {
    // Fall through to prompt check
  }

  // 3. If the user explicitly named an existing workspace file to read/inspect
  if (/\b(read|open|inspect|review|check|analyze)\b/i.test(userPrompt)) {
    const mentioned = filePaths.find((p) => userPrompt.includes(p));
    if (mentioned) return { path: mentioned };
  }

  return null;
}

/**
 * Narrows the grammar-allowed tool list for each round of a local multi-step agent turn so
 * small models execute every requested step (e.g. `linux_exec` + `workspace_list`,
 * `workspace_grep` + `artifact_write`, `workspace_read` + `task_plan`) and then stop offering
 * tools once all requested steps are complete so synthesis stays clean.
 */
export function resolveRoundAllowedToolNames(params: {
  readonly allAllowedToolNames: readonly string[];
  readonly userPrompt: string;
  readonly executedLogs: readonly ExecutedToolLogLike[];
  readonly publishedArtifactCount: number;
  readonly taskStepCount?: number;
  readonly blockedToolNames?: ReadonlySet<string>;
}): string[] {
  const {
    allAllowedToolNames,
    userPrompt,
    executedLogs,
    publishedArtifactCount,
    taskStepCount = 0,
    blockedToolNames,
  } = params;
  if (allAllowedToolNames.length === 0) return [];

  const wantsArtifact = isArtifactCreationRequest(userPrompt);
  const wantsChecklist =
    CHECKLIST_REQUEST_RE.test(userPrompt) && /\b(plan|create|make|build|write|draft)\b/i.test(userPrompt);
  const wantsList = WORKSPACE_LIST_REQUEST_RE.test(userPrompt);
  const wantsShell = SHELL_COMMAND_REQUEST_RE.test(userPrompt);

  // All explicitly requested multi-step tools already succeeded -> stop offering tools so the model summarizes cleanly
  if (
    areAllRequestedMultiStepsComplete({
      userPrompt,
      executedLogs,
      publishedArtifactCount,
      taskStepCount,
    })
  ) {
    return [];
  }

  // Count failures per tool, drop any tool that failed twice or was blocked, and keep
  // pure Execute Plan turns on workspace/code tools rather than shell installers.
  const failCounts = new Map<string, number>();
  let linuxBlockedHostBinary = false;
  for (const log of executedLogs) {
    if (!log.ok) {
      failCounts.set(log.name, (failCounts.get(log.name) ?? 0) + 1);
      if (
        log.name === 'linux_exec' &&
        /unavailable in this browser sandbox|not installed in this browser-only Linux sandbox/i.test(
          log.output ?? ''
        )
      ) {
        linuxBlockedHostBinary = true;
      }
    }
  }
  const suppressLinuxForPlan =
    EXECUTE_PLAN_REQUEST_RE.test(userPrompt) && !SHELL_COMMAND_REQUEST_RE.test(userPrompt);
  const available = allAllowedToolNames.filter(
    (name) =>
      !blockedToolNames?.has(name) &&
      (failCounts.get(name) ?? 0) < 2 &&
      !((linuxBlockedHostBinary || suppressLinuxForPlan) && name === 'linux_exec')
  );

  // If python_exec just failed and has not hit its retry cap, force a focused python_exec self-repair round
  const lastLog = executedLogs[executedLogs.length - 1];
  if (
    lastLog &&
    !lastLog.ok &&
    lastLog.name === 'python_exec' &&
    available.includes('python_exec')
  ) {
    return ['python_exec'];
  }

  // Once python_exec is exhausted/blocked on a Python prompt or after all-failed python_exec attempts,
  // stop offering unrelated tools so small models synthesize a clean final answer instead of looping.
  if (
    (PYTHON_EXEC_REQUEST_RE.test(userPrompt) ||
      (executedLogs.length > 0 && executedLogs.every((l) => l.name === 'python_exec' && !l.ok))) &&
    !available.includes('python_exec')
  ) {
    return [];
  }

  if (EXECUTE_PLAN_REQUEST_RE.test(userPrompt)) {
    const hasReadTarget = executedLogs.some((l) => l.ok && l.name === 'workspace_read');
    const hasAppliedEdit = executedLogs.some(
      (l) => l.ok && (l.name === 'workspace_replace' || l.name === 'workspace_write')
    );
    if (hasAppliedEdit) {
      if (/^Execute this planned step\b/i.test(userPrompt)) {
        return [];
      }
      const postEditTools = ['workspace_replace', 'workspace_write', 'python_exec', 'task_plan'].filter(
        (t) => available.includes(t)
      );
      if (postEditTools.length > 0) return postEditTools;
    } else if (hasReadTarget) {
      const editTools = ['workspace_replace', 'workspace_write', 'python_exec'].filter((t) =>
        available.includes(t)
      );
      if (editTools.length > 0) return editTools;
    }
  }

  // After a shell command succeeds on a "run X and list files" prompt, focus strictly on `workspace_list`
  if (
    wantsList &&
    !hasWorkspaceListResult(executedLogs) &&
    executedLogs.some((l) => l.ok) &&
    available.includes('workspace_list')
  ) {
    return ['workspace_list'];
  }

  // After listing files on a "run X and list files" prompt, focus strictly on `linux_exec`
  if (
    wantsShell &&
    !hasLinuxExecResult(executedLogs) &&
    executedLogs.some((l) => l.ok) &&
    available.includes('linux_exec')
  ) {
    return ['linux_exec'];
  }

  const hasUsableContext = executedLogs.some(
    (l) =>
      l.ok &&
      (l.name === 'workspace_grep' || l.name === 'workspace_read' || l.name === 'workspace_list') &&
      !/^no matches for /i.test((l.output ?? '').trim())
  );

  // Once workspace context is gathered and the user asked for a walkthrough/artifact,
  // focus the tool grammar strictly on `artifact_write` so small models don't wander into reading missing files.
  if (
    wantsArtifact &&
    publishedArtifactCount === 0 &&
    hasUsableContext &&
    available.includes('artifact_write')
  ) {
    return ['artifact_write'];
  }

  // Once file context is gathered and the user asked for a checklist/plan, focus strictly on `task_plan`
  if (
    wantsChecklist &&
    taskStepCount === 0 &&
    hasUsableContext &&
    available.includes('task_plan')
  ) {
    return ['task_plan'];
  }

  return available;
}

/**
 * Detects when a small local model stops after tool round 1 with an unfinished narration line
 * or before completing a second explicitly requested tool step (e.g., `workspace_list` after
 * `linux_exec`, or `artifact_write` after `workspace_grep`).
 */
export function detectUnfinishedMultiStepReply(params: {
  readonly replyText: string;
  readonly userPrompt: string;
  readonly toolCallCount: number;
  readonly publishedArtifactCount: number;
  readonly enabledArtifactWrite: boolean;
  readonly executedLogs?: readonly ExecutedToolLogLike[];
  readonly enabledWorkspaceList?: boolean;
  readonly enabledLinuxExec?: boolean;
  readonly taskStepCount?: number;
  readonly enabledTaskPlan?: boolean;
}): string | null {
  const {
    replyText,
    userPrompt,
    toolCallCount,
    publishedArtifactCount,
    enabledArtifactWrite,
    executedLogs = [],
    enabledWorkspaceList = true,
    enabledLinuxExec = true,
    taskStepCount = 0,
    enabledTaskPlan = true,
  } = params;

  if (toolCallCount === 0) return null;
  const trimmed = replyText.trim();

  if (
    enabledWorkspaceList &&
    WORKSPACE_LIST_REQUEST_RE.test(userPrompt) &&
    !hasWorkspaceListResult(executedLogs)
  ) {
    return 'You still need to list the workspace files. Output ONLY:\n<tool_call>\n{"name": "workspace_list", "arguments": {}}\n</tool_call>';
  }

  if (
    enabledLinuxExec &&
    SHELL_COMMAND_REQUEST_RE.test(userPrompt) &&
    !hasLinuxExecResult(executedLogs)
  ) {
    return 'You still need to run the requested Linux command. Output ONLY:\n<tool_call>\n{"name": "linux_exec", "arguments": {"command": "..."}}\n</tool_call>';
  }

  if (
    enabledArtifactWrite &&
    publishedArtifactCount === 0 &&
    isArtifactCreationRequest(userPrompt)
  ) {
    return 'Now publish the requested walkthrough artifact using <tool_call> with artifact_write (name, title, content) based on the actual workspace findings above.';
  }

  if (
    enabledTaskPlan &&
    taskStepCount === 0 &&
    CHECKLIST_REQUEST_RE.test(userPrompt) &&
    /\b(plan|create|make|build|write|draft)\b/i.test(userPrompt)
  ) {
    return 'Now publish 3 to 5 concrete optimization steps using <tool_call> with task_plan referencing actual functions or bottlenecks from the file above (never use generic titles like "Step 1" or "Step 2").';
  }

  if (trimmed.length > 0 && UNFINISHED_NARRATION_TAIL_RE.test(trimmed)) {
    return 'Do not narrate what you plan to do—complete the requested action or final answer directly now.';
  }

  return null;
}

export type ChatModelTarget =
  | { kind: 'hopf-local' }
  | { kind: 'uorq40-local'; modelId: string; label: string }
  | { kind: 'native-uorl'; modelName: string; version: number }
  | { kind: 'converted-local' }
  | { kind: 'browser-endpoint'; model: string; endpointId?: string; baseUrl?: string };

export interface AvailableChatModelOption {
  readonly id: string;
  readonly label: string;
  readonly subtitle: string;
  readonly group: 'local' | 'endpoint';
  readonly target: ChatModelTarget;
}

/**
 * Build the strict list of currently available models for the main chat model switcher.
 * Setup/downloading/endpoint configuration happens exclusively in Settings.
 */
export function buildAvailableChatModels(params: {
  readonly convertedLoaded: boolean;
  readonly convertedModelId: string | null;
  readonly convertedBackend: string | null;
  readonly uorq40Model?: {
    readonly modelId: string;
    readonly label: string;
    readonly subtitle?: string;
  } | null;
  readonly nativeUorlModel?: {
    readonly filename: string;
    readonly version: number;
    readonly backend: string;
  } | null;
  readonly endpointProfiles?: readonly EndpointProfile[];
  readonly endpointBaseUrl?: string;
  readonly endpointModels?: readonly string[];
}): AvailableChatModelOption[] {
  const list: AvailableChatModelOption[] = [];

  if (params.uorq40Model) {
    list.push({
      id: `uorq40:${params.uorq40Model.modelId}`,
      label: params.uorq40Model.label,
      subtitle: params.uorq40Model.subtitle ?? '40L Pure-Integer · WASM SIMD128 + OPFS',
      group: 'local',
      target: {
        kind: 'uorq40-local',
        modelId: params.uorq40Model.modelId,
        label: params.uorq40Model.label,
      },
    });
  }

  if (params.nativeUorlModel) {
    list.push({
      id: `native-uorl:${params.nativeUorlModel.filename}`,
      label: params.nativeUorlModel.filename,
      subtitle: `UORL v${params.nativeUorlModel.version} · ${params.nativeUorlModel.backend}`,
      group: 'local',
      target: {
        kind: 'native-uorl',
        modelName: params.nativeUorlModel.filename,
        version: params.nativeUorlModel.version,
      },
    });
  }

  if (params.convertedLoaded && params.convertedModelId) {
    const shortName = params.convertedModelId.split('/').pop() ?? params.convertedModelId;
    const backendLabel =
      params.convertedBackend === 'webgpu-popcnt'
        ? 'Loaded · WebGPU (FP16/F32 · Tsallis-16)'
        : params.convertedBackend === 'wasm-popcnt-4x'
          ? 'Loaded · WASM (Tsallis-16)'
          : 'Loaded · Browser';
    list.push({
      id: `converted:${params.convertedModelId}`,
      label: shortName,
      subtitle: backendLabel,
      group: 'local',
      target: { kind: 'converted-local' },
    });
  }

  list.push({
    id: 'local:hopf',
    label: '4D Hopf Local',
    subtitle: 'Workspace Agent · D11 Routing Kernel',
    group: 'local',
    target: { kind: 'hopf-local' },
  });

  if (params.endpointProfiles && params.endpointProfiles.length > 0) {
    for (const profile of params.endpointProfiles) {
      const base = normalizeEndpointBaseUrl(profile.baseUrl);
      if (!base || profile.models.length === 0) continue;
      let host = base;
      try {
        host = new URL(base).host || base;
      } catch {
        host = base;
      }
      const subtitle = profile.name && profile.name !== host ? `${profile.name} · ${host}` : host;
      const seenInProfile = new Set<string>();
      for (const rawModel of profile.models) {
        const m = rawModel.trim();
        if (!m || seenInProfile.has(m)) continue;
        seenInProfile.add(m);
        list.push({
          id: `endpoint:${profile.id}:${m}`,
          label: m,
          subtitle,
          group: 'endpoint',
          target: {
            kind: 'browser-endpoint',
            endpointId: profile.id,
            baseUrl: base,
            model: m,
          },
        });
      }
    }
  } else if (params.endpointBaseUrl?.trim() && params.endpointModels && params.endpointModels.length > 0) {
    let hostLabel = 'Endpoint';
    try {
      hostLabel = new URL(params.endpointBaseUrl.trim()).host || 'Endpoint';
    } catch {
      hostLabel = 'Endpoint';
    }
    const seen = new Set<string>();
    for (const model of params.endpointModels) {
      const m = model.trim();
      if (!m || seen.has(m)) continue;
      seen.add(m);
      list.push({
        id: `endpoint:${m}`,
        label: m,
        subtitle: hostLabel,
        group: 'endpoint',
        target: { kind: 'browser-endpoint', model: m, baseUrl: params.endpointBaseUrl.trim() },
      });
    }
  }

  return list;
}

// --- Slash Commands, Inline @file Mentions & Markdown Export ---

export type SlashCommandName =
  | 'plan'
  | 'fast'
  | 'ask'
  | 'run'
  | 'terminal'
  | 'theme'
  | 'settings'
  | 'help'
  | 'files'
  | 'split'
  | 'diff'
  | 'pr'
  | 'merge'
  | 'hopf'
  | 'bench'
  | 'rewind'
  | 'snippet'
  | 'learn'
  | 'focus'
  | 'schedule'
  | 'compact'
  | 'clear'
  | 'export';

export interface SlashCommandDef {
  readonly command: `/${SlashCommandName}`;
  readonly name: SlashCommandName;
  readonly description: string;
  readonly usage: string;
  readonly takesArg: boolean;
}

export const SLASH_COMMANDS: readonly SlashCommandDef[] = [
  {
    command: '/plan',
    name: 'plan',
    description: 'Switch to Plan mode and create an implementation plan artifact',
    usage: '/plan <goal>',
    takesArg: true,
  },
  {
    command: '/fast',
    name: 'fast',
    description: 'Switch to Fast Agent mode (or run a prompt in Fast Agent mode)',
    usage: '/fast [prompt]',
    takesArg: false,
  },
  {
    command: '/ask',
    name: 'ask',
    description: 'Switch to Read-Only Ask mode (or ask a read-only question)',
    usage: '/ask [question]',
    takesArg: false,
  },
  {
    command: '/terminal',
    name: 'terminal',
    description: 'Toggle the integrated client-side Linux Terminal drawer',
    usage: '/terminal',
    takesArg: false,
  },
  {
    command: '/theme',
    name: 'theme',
    description: 'Switch or cycle Studio theme (obsidian, midnight, daylight)',
    usage: '/theme [obsidian|midnight|daylight]',
    takesArg: false,
  },
  {
    command: '/settings',
    name: 'settings',
    description: 'Open Studio Settings',
    usage: '/settings',
    takesArg: false,
  },
  {
    command: '/help',
    name: 'help',
    description: 'Show Studio Keyboard Shortcuts & command guide',
    usage: '/help',
    takesArg: false,
  },
  {
    command: '/split',
    name: 'split',
    description: 'Toggle Dual-Pane Split View (Agent + Code Editor side-by-side)',
    usage: '/split',
    takesArg: false,
  },
  {
    command: '/focus',
    name: 'focus',
    description: 'Toggle Zen Focus Mode (hides surrounding panels cleanly)',
    usage: '/focus',
    takesArg: false,
  },
  {
    command: '/snippet',
    name: 'snippet',
    description: 'Open Saved Prompt Snippets picker or save a template',
    usage: '/snippet',
    takesArg: false,
  },
  {
    command: '/learn',
    name: 'learn',
    description: 'Save a persistent rule or memory for future chats (or open Rules & Memory manager)',
    usage: '/learn <rule or preference>',
    takesArg: true,
  },
  {
    command: '/diff',
    name: 'diff',
    description: 'Open pending workspace file changes in Diff review mode',
    usage: '/diff',
    takesArg: false,
  },
  {
    command: '/pr',
    name: 'pr',
    description: 'Open GitHub Pull Request creator & Copilot-style merge drawer',
    usage: '/pr',
    takesArg: false,
  },
  {
    command: '/merge',
    name: 'merge',
    description: 'Review and merge the active GitHub Pull Request',
    usage: '/merge',
    takesArg: false,
  },
  {
    command: '/hopf',
    name: 'hopf',
    description: 'Toggle 4D Kept-Fibre vs 2D Ablated Hopf manifold mode',
    usage: '/hopf',
    takesArg: false,
  },
  {
    command: '/bench',
    name: 'bench',
    description: 'Open the Lab Scoreboard & checkpoint comparison view',
    usage: '/bench',
    takesArg: false,
  },
  {
    command: '/rewind',
    name: 'rewind',
    description: 'Restore conversation & workspace files to the last turn checkpoint',
    usage: '/rewind',
    takesArg: false,
  },
  {
    command: '/run',
    name: 'run',
    description: 'Execute a Linux shell command in the sandbox workspace',
    usage: '/run <command>',
    takesArg: true,
  },
  {
    command: '/files',
    name: 'files',
    description: 'List and inspect all files in the workspace',
    usage: '/files',
    takesArg: false,
  },
  {
    command: '/compact',
    name: 'compact',
    description: 'Compact older conversation turns into a structured Context Summary card',
    usage: '/compact',
    takesArg: false,
  },
  {
    command: '/schedule',
    name: 'schedule',
    description: 'Run a prompt on a timer or recurring interval (/schedule in 5m ... | every 10m ...)',
    usage: '/schedule <in 5m|every 10m|list|clear> [prompt]',
    takesArg: true,
  },
  {
    command: '/export',
    name: 'export',
    description: 'Download the current conversation as a Markdown file',
    usage: '/export',
    takesArg: false,
  },
  {
    command: '/clear',
    name: 'clear',
    description: 'Start a fresh conversation thread',
    usage: '/clear',
    takesArg: false,
  },
];

export function isLocalUiSlashCommand(name: SlashCommandName, args = ''): boolean {
  if (name === 'fast' || name === 'ask') {
    return args.trim().length === 0;
  }
  return name !== 'plan' && name !== 'files';
}

export function parseSlashCommand(
  input: string
): { readonly name: SlashCommandName; readonly args: string } | null {
  const trimmed = input.trim();
  if (!trimmed.startsWith('/')) return null;
  const match = /^\/([a-z-]+)(?:\s+([\s\S]*))?$/i.exec(trimmed);
  if (!match) return null;
  const cmd = match[1].toLowerCase();
  const valid = SLASH_COMMANDS.find((c) => c.name === cmd);
  if (!valid) return null;
  return { name: valid.name, args: (match[2] ?? '').trim() };
}

export interface MentionMatch {
  readonly startIndex: number;
  readonly endIndex: number;
  readonly query: string;
}

/**
 * Extract an active `@file` mention token immediately preceding the cursor.
 */
export function extractMentionQuery(text: string, cursorPos: number): MentionMatch | null {
  const safeCursor = Math.max(0, Math.min(text.length, cursorPos));
  const before = text.slice(0, safeCursor);
  const match = /(^|[\s(])@([^\s@]*)$/.exec(before);
  if (!match) return null;
  const atIndex = safeCursor - match[2].length - 1;
  return {
    startIndex: atIndex,
    endIndex: safeCursor,
    query: match[2],
  };
}

export function applyMentionSelection(
  text: string,
  mention: MentionMatch,
  filePath: string
): { readonly nextText: string; readonly nextCursor: number } {
  const shortName = filePath.split('/').pop() ?? filePath;
  const insertion = `@${shortName} `;
  const nextText = text.slice(0, mention.startIndex) + insertion + text.slice(mention.endIndex);
  return {
    nextText,
    nextCursor: mention.startIndex + insertion.length,
  };
}

export function formatConversationAsMarkdown(
  title: string,
  messages: ReadonlyArray<{
    readonly role: 'user' | 'assistant';
    readonly content: string;
    readonly timestamp?: string;
    readonly engineLabel?: string;
  }>
): string {
  const lines: string[] = [
    `# ${title || 'UOR-R4 Conversation'}`,
    '',
    `Exported from UOR-R4 Studio · ${new Date().toISOString()}`,
    '',
  ];
  for (const msg of messages) {
    const heading =
      msg.role === 'user'
        ? `## User${msg.timestamp ? ` (${msg.timestamp})` : ''}`
        : `## Assistant${msg.engineLabel ? ` · ${msg.engineLabel}` : ''}${msg.timestamp ? ` (${msg.timestamp})` : ''}`;
    lines.push('---', '', heading, '', msg.content.trim(), '');
  }
  return lines.join('\n');
}

// --- Side-by-Side Line Diff Engine (LCS) ---

export interface DiffRow {
  readonly type: 'context' | 'added' | 'removed' | 'modified';
  readonly oldLineNum: number | null;
  readonly newLineNum: number | null;
  readonly oldText: string;
  readonly newText: string;
}

export interface SideBySideDiffResult {
  readonly rows: readonly DiffRow[];
  readonly addedCount: number;
  readonly removedCount: number;
}

/**
 * Compute a clean side-by-side line diff between `before` and `after`.
 * Uses exact LCS for files up to 600 lines and falls back to prefix/suffix line alignment
 * for larger files so diff rendering stays instant (<5 ms).
 */
export function computeSideBySideDiff(before: string, after: string): SideBySideDiffResult {
  const oldLines = before === '' ? [] : before.split('\n');
  const newLines = after === '' ? [] : after.split('\n');

  // Trim shared prefix and suffix first for fast O(diff) runtime
  let prefix = 0;
  const minLen = Math.min(oldLines.length, newLines.length);
  while (prefix < minLen && oldLines[prefix] === newLines[prefix]) {
    prefix++;
  }
  let suffix = 0;
  while (
    suffix < minLen - prefix &&
    oldLines[oldLines.length - 1 - suffix] === newLines[newLines.length - 1 - suffix]
  ) {
    suffix++;
  }

  const rows: DiffRow[] = [];
  for (let i = 0; i < prefix; i++) {
    rows.push({
      type: 'context',
      oldLineNum: i + 1,
      newLineNum: i + 1,
      oldText: oldLines[i],
      newText: newLines[i],
    });
  }

  const midOld = oldLines.slice(prefix, oldLines.length - suffix);
  const midNew = newLines.slice(prefix, newLines.length - suffix);
  let addedCount = 0;
  let removedCount = 0;

  type EditOp = { kind: 'equal' | 'del' | 'ins'; oldIdx: number; newIdx: number };
  const ops: EditOp[] = [];

  if (midOld.length * midNew.length <= 250000) {
    const m = midOld.length;
    const n = midNew.length;
    const dp = new Int32Array((m + 1) * (n + 1));
    const stride = n + 1;
    for (let i = m - 1; i >= 0; i--) {
      for (let j = n - 1; j >= 0; j--) {
        if (midOld[i] === midNew[j]) {
          dp[i * stride + j] = dp[(i + 1) * stride + (j + 1)] + 1;
        } else {
          const down = dp[(i + 1) * stride + j];
          const right = dp[i * stride + (j + 1)];
          dp[i * stride + j] = down >= right ? down : right;
        }
      }
    }
    let i = 0;
    let j = 0;
    while (i < m && j < n) {
      if (midOld[i] === midNew[j]) {
        ops.push({ kind: 'equal', oldIdx: prefix + i, newIdx: prefix + j });
        i++;
        j++;
      } else if (dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)]) {
        ops.push({ kind: 'del', oldIdx: prefix + i, newIdx: -1 });
        i++;
      } else {
        ops.push({ kind: 'ins', oldIdx: -1, newIdx: prefix + j });
        j++;
      }
    }
    while (i < m) {
      ops.push({ kind: 'del', oldIdx: prefix + i, newIdx: -1 });
      i++;
    }
    while (j < n) {
      ops.push({ kind: 'ins', oldIdx: -1, newIdx: prefix + j });
      j++;
    }
  } else {
    for (let i = 0; i < midOld.length; i++) {
      ops.push({ kind: 'del', oldIdx: prefix + i, newIdx: -1 });
    }
    for (let j = 0; j < midNew.length; j++) {
      ops.push({ kind: 'ins', oldIdx: -1, newIdx: prefix + j });
    }
  }

  // Pair contiguous deletions and insertions side-by-side as 'modified' rows
  let k = 0;
  while (k < ops.length) {
    const op = ops[k];
    if (op.kind === 'equal') {
      rows.push({
        type: 'context',
        oldLineNum: op.oldIdx + 1,
        newLineNum: op.newIdx + 1,
        oldText: oldLines[op.oldIdx],
        newText: newLines[op.newIdx],
      });
      k++;
      continue;
    }

    const dels: number[] = [];
    const ins: number[] = [];
    while (k < ops.length && ops[k].kind !== 'equal') {
      if (ops[k].kind === 'del') dels.push(ops[k].oldIdx);
      else ins.push(ops[k].newIdx);
      k++;
    }
    removedCount += dels.length;
    addedCount += ins.length;

    const pairs = Math.max(dels.length, ins.length);
    for (let p = 0; p < pairs; p++) {
      const hasOld = p < dels.length;
      const hasNew = p < ins.length;
      rows.push({
        type: hasOld && hasNew ? 'modified' : hasNew ? 'added' : 'removed',
        oldLineNum: hasOld ? dels[p] + 1 : null,
        newLineNum: hasNew ? ins[p] + 1 : null,
        oldText: hasOld ? oldLines[dels[p]] : '',
        newText: hasNew ? newLines[ins[p]] : '',
      });
    }
  }

  for (let s = 0; s < suffix; s++) {
    const oldIdx = oldLines.length - suffix + s;
    const newIdx = newLines.length - suffix + s;
    rows.push({
      type: 'context',
      oldLineNum: oldIdx + 1,
      newLineNum: newIdx + 1,
      oldText: oldLines[oldIdx],
      newText: newLines[newIdx],
    });
  }

  return { rows, addedCount, removedCount };
}

// --- Gemma-4 & Reasoning Model Thinking-Block Parser ---

export interface ParsedModelThinking {
  readonly thoughtText: string;
  readonly answerText: string;
  readonly isThinking: boolean;
  readonly hasThoughtBlock: boolean;
}

interface ThoughtDelimiterSpec {
  readonly open: string;
  readonly close: string;
  readonly stripLeadingThoughtWord?: boolean;
}

const THOUGHT_DELIMITERS: readonly ThoughtDelimiterSpec[] = [
  { open: '<|channel>thought', close: '<channel|>' },
  { open: '<|channel>', close: '<channel|>', stripLeadingThoughtWord: true },
  { open: '<|thought|>', close: '<|/thought|>' },
  { open: '<|thought>', close: '<thought|>' },
  { open: '<think>', close: '</think>' },
  { open: '<thought>', close: '</thought>' },
];

const OPEN_TAG_PREFIXES: readonly string[] = [
  '<|channel>thought',
  '<|thought|>',
  '<|thought>',
  '<think>',
  '<thought>',
];

function trimPartialTrailingTag(text: string, candidates: readonly string[]): string {
  const lastLt = text.lastIndexOf('<');
  if (lastLt < 0) return text;
  const tail = text.slice(lastLt).toLowerCase();
  if (tail.length === 0) return text;
  for (const tag of candidates) {
    if (tag.startsWith(tail) && tail.length < tag.length) {
      return text.slice(0, lastLt);
    }
  }
  return text;
}

/**
 * Separates Gemma-4 (`<|channel>thought...<channel|>`, `<|thought>...<thought|>`) and
 * `<think>...</think>` reasoning blocks from the visible final answer.
 * When `isStreaming` is true, partial trailing tag fragments are held back so they never
 * flicker into the main chat bubble.
 */
export function splitModelThinkingOutput(
  rawText: string,
  isStreaming = false
): ParsedModelThinking {
  if (!rawText) {
    return {
      thoughtText: '',
      answerText: '',
      isThinking: false,
      hasThoughtBlock: false,
    };
  }

  const lower = rawText.toLowerCase();
  const thoughts: string[] = [];
  const answers: string[] = [];
  let cursor = 0;
  let isThinking = false;
  let hasThoughtBlock = false;

  while (cursor < rawText.length) {
    let bestIdx = -1;
    let bestSpec: ThoughtDelimiterSpec | null = null;

    for (const spec of THOUGHT_DELIMITERS) {
      const idx = lower.indexOf(spec.open, cursor);
      if (idx >= 0 && (bestIdx < 0 || idx < bestIdx)) {
        // For bare `<|channel>`, only treat it as a thought block if followed by `thought`
        if (spec.stripLeadingThoughtWord) {
          const afterOpen = lower.slice(idx + spec.open.length);
          const trimmedAfter = afterOpen.replace(/^[\s\n]+/, '');
          if (
            !trimmedAfter.startsWith('thought') &&
            !(isStreaming && 'thought'.startsWith(trimmedAfter))
          ) {
            continue;
          }
        }
        bestIdx = idx;
        bestSpec = spec;
      }
    }

    if (bestIdx < 0 || !bestSpec) {
      let rest = rawText.slice(cursor);
      if (isStreaming) {
        rest = trimPartialTrailingTag(rest, OPEN_TAG_PREFIXES);
      }
      answers.push(rest);
      break;
    }

    if (bestIdx > cursor) {
      answers.push(rawText.slice(cursor, bestIdx));
    }

    hasThoughtBlock = true;
    let bodyStart = bestIdx + bestSpec.open.length;
    if (bestSpec.stripLeadingThoughtWord) {
      const after = rawText.slice(bodyStart);
      const match = after.match(/^[\s\n]*thought\b[\s\n]*/i);
      if (match) {
        bodyStart += match[0].length;
      } else if (isStreaming) {
        isThinking = true;
        break;
      }
    } else if (rawText[bodyStart] === '\n') {
      bodyStart += 1;
    }

    const closeIdx = lower.indexOf(bestSpec.close, bodyStart);
    if (closeIdx < 0) {
      let openThought = rawText.slice(bodyStart);
      if (isStreaming) {
        openThought = trimPartialTrailingTag(openThought, [bestSpec.close]);
      }
      if (openThought.trim().length > 0) {
        thoughts.push(openThought.trim());
      }
      isThinking = true;
      break;
    }

    const block = rawText.slice(bodyStart, closeIdx).trim();
    if (block.length > 0) {
      thoughts.push(block);
    }
    cursor = closeIdx + bestSpec.close.length;
    // Consume a single trailing newline right after closing thinking tag
    if (rawText[cursor] === '\n') {
      cursor += 1;
    }
  }

  return {
    thoughtText: thoughts.join('\n\n'),
    answerText: answers.join('').trimStart(),
    isThinking,
    hasThoughtBlock,
  };
}

// --- OpenAI-Compatible SSE Stream Accumulator (DeepSeek / Ollama / LM Studio / vLLM) ---

export interface StreamedOpenAiToolCall {
  id: string;
  type: 'function';
  function: {
    name: string;
    arguments: string;
  };
}

export interface OpenAiSseDeltaResult {
  readonly contentDelta: string;
  readonly reasoningDelta: string;
  readonly finishReason: string | null;
  readonly done: boolean;
}

export interface OpenAiSseAccumulatorState {
  content: string;
  reasoning: string;
  finishReason: string | null;
  toolCallsByIndex: Map<number, StreamedOpenAiToolCall>;
  chunkCount: number;
}

export function createOpenAiSseAccumulator(): OpenAiSseAccumulatorState {
  return {
    content: '',
    reasoning: '',
    finishReason: null,
    toolCallsByIndex: new Map(),
    chunkCount: 0,
  };
}

/**
 * Parse a single SSE `data: ...` line from an OpenAI-compatible `/v1/chat/completions` stream
 * (supporting DeepSeek `delta.reasoning_content`, standard `delta.content`, and incremental `delta.tool_calls`).
 */
export function applyOpenAiSseLine(
  state: OpenAiSseAccumulatorState,
  rawLine: string
): OpenAiSseDeltaResult {
  const trimmed = rawLine.trim();
  if (!trimmed || !trimmed.startsWith('data:')) {
    return { contentDelta: '', reasoningDelta: '', finishReason: null, done: false };
  }
  const payload = trimmed.slice(5).trim();
  if (!payload) {
    return { contentDelta: '', reasoningDelta: '', finishReason: null, done: false };
  }
  if (payload === '[DONE]') {
    return { contentDelta: '', reasoningDelta: '', finishReason: state.finishReason, done: true };
  }

  let parsed: {
    choices?: Array<{
      finish_reason?: string | null;
      delta?: {
        content?: string | null;
        reasoning_content?: string | null;
        reasoning?: string | null;
        tool_calls?: Array<{
          index?: number;
          id?: string;
          type?: string;
          function?: { name?: string; arguments?: string };
        }>;
      };
    }>;
  };
  try {
    parsed = JSON.parse(payload);
  } catch {
    return { contentDelta: '', reasoningDelta: '', finishReason: null, done: false };
  }

  state.chunkCount += 1;
  const choice = parsed.choices?.[0];
  if (!choice) {
    return { contentDelta: '', reasoningDelta: '', finishReason: null, done: false };
  }

  const delta = choice.delta ?? {};
  const contentDelta = typeof delta.content === 'string' ? delta.content : '';
  const reasoningDelta =
    typeof delta.reasoning_content === 'string'
      ? delta.reasoning_content
      : typeof delta.reasoning === 'string'
        ? delta.reasoning
        : '';

  if (contentDelta) state.content += contentDelta;
  if (reasoningDelta) state.reasoning += reasoningDelta;

  if (Array.isArray(delta.tool_calls)) {
    for (let i = 0; i < delta.tool_calls.length; i++) {
      const tc = delta.tool_calls[i];
      const idx = typeof tc.index === 'number' ? tc.index : i;
      let existing = state.toolCallsByIndex.get(idx);
      if (!existing) {
        existing = {
          id: tc.id || `call_${idx}_${Date.now()}`,
          type: 'function',
          function: { name: '', arguments: '' },
        };
        state.toolCallsByIndex.set(idx, existing);
      }
      if (tc.id) existing.id = tc.id;
      if (tc.function?.name) existing.function.name += tc.function.name;
      if (tc.function?.arguments) existing.function.arguments += tc.function.arguments;
    }
  }

  const finishReason =
    typeof choice.finish_reason === 'string' && choice.finish_reason.length > 0
      ? choice.finish_reason
      : null;
  if (finishReason) state.finishReason = finishReason;

  return { contentDelta, reasoningDelta, finishReason, done: false };
}

export function getAccumulatedOpenAiToolCalls(
  state: OpenAiSseAccumulatorState
): StreamedOpenAiToolCall[] {
  return Array.from(state.toolCallsByIndex.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([, tc]) => tc)
    .filter((tc) => tc.function.name.trim().length > 0);
}

/**
 * Returns true for conversational follow-ups asking to run a Python snippet just shown in the
 * previous assistant turn (e.g. "please run it and show me the picture").
 */
export function isFollowupRunPriorCodeRequest(text: string): boolean {
  const clean = text.trim();
  if (!clean || clean.length > 180) return false;
  if (/\b(?:how\s+(?:do\s+i|to)|why\s+did|explain|what\s+does)\b/i.test(clean)) return false;
  return (
    /\b(?:please\s+)?(?:run|execute)\s+(?:it|that|this|the\s+(?:code|script|snippet|program)(?:\s+above)?)\b/i.test(
      clean
    ) ||
    /\bshow\s+(?:me\s+)?(?:the\s+)?(?:picture|plot|image|chart|graph|output|result)\b/i.test(clean)
  );
}

/**
 * Extracts the last Python fenced code block from the most recent assistant message that contains
 * one (ignoring short toy fragments under 12 characters).
 */
export function extractLastAssistantPythonCode(
  priorMessages: readonly { readonly role: string; readonly content: string }[]
): string | null {
  for (let i = priorMessages.length - 1; i >= 0; i--) {
    const msg = priorMessages[i];
    if (msg.role !== 'assistant' || !msg.content) continue;
    const matches = Array.from(msg.content.matchAll(/```(?:python|py)\s*\n([\s\S]*?)```/gi));
    for (let j = matches.length - 1; j >= 0; j--) {
      const candidate = matches[j][1]?.trim() ?? '';
      if (candidate.length >= 12) return candidate;
    }
  }
  return null;
}

/**
 * Removes hallucinated remote/scratch Markdown image links emitted by small models when the
 * real `.scratch/plot_*.svg` preview is already displayed inline via `inlineVisuals`.
 */
export function stripHallucinatedPlotImageLinks(text: string): string {
  return text
    .replace(/!\[[^\]]*\]\((?:https?:\/\/[^)\s]*uor-r4[^)\s]*|[^)\s]*\.?scratch\/plot_[^)\s]+)\)/gi, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export interface TaskChecklistStepLike {
  readonly title: string;
  readonly status: 'pending' | 'in_progress' | 'done' | 'failed';
}

/**
 * Advances the active/next `task_plan` checklist item whenever an execution tool completes,
 * preventing checklists published by small models from staying frozen at `pending` forever.
 */
export function advanceTaskStepsForTool<T extends TaskChecklistStepLike>(
  steps: readonly T[] | undefined,
  toolName: string,
  ok: boolean
): T[] | undefined {
  if (!steps || steps.length === 0 || toolName === 'task_plan') {
    return steps as T[] | undefined;
  }
  const activeIdx = steps.findIndex((s) => s.status === 'in_progress');
  const pendingIdx = steps.findIndex((s) => s.status === 'pending');
  const targetIdx = activeIdx >= 0 ? activeIdx : pendingIdx;
  if (targetIdx < 0) {
    return [...steps];
  }
  const next = steps.map((s) => ({ ...s }));
  if (ok) {
    next[targetIdx] = { ...next[targetIdx], status: 'done' };
    const nextPendingIdx = next.findIndex((s) => s.status === 'pending');
    if (nextPendingIdx >= 0) {
      next[nextPendingIdx] = { ...next[nextPendingIdx], status: 'in_progress' };
    }
  } else {
    next[targetIdx] = { ...next[targetIdx], status: 'in_progress' };
  }
  return next;
}

/**
 * Ensures no `task_plan` step stays stuck in `in_progress` once an assistant turn finishes,
 * cleanly settling steps to `done`, `pending` (for plan-only reviews), or `failed` (on abort/error).
 */
export function finalizeTurnTaskSteps<T extends TaskChecklistStepLike>(
  steps: readonly T[] | undefined,
  opts: {
    readonly ok: boolean;
    readonly aborted?: boolean;
    readonly executedActionTools: number;
    readonly planOnlyMode?: boolean;
  }
): T[] | undefined {
  if (!steps || steps.length === 0) {
    return steps as T[] | undefined;
  }
  if (opts.aborted || !opts.ok) {
    return steps.map((s) =>
      s.status === 'in_progress' ? { ...s, status: 'failed' as const } : { ...s }
    );
  }
  if (opts.planOnlyMode || opts.executedActionTools === 0) {
    return steps.map((s) =>
      s.status === 'in_progress' ? { ...s, status: 'pending' as const } : { ...s }
    );
  }

  return steps.map((s) =>
    s.status === 'in_progress' ? { ...s, status: 'done' as const } : { ...s }
  );
}




