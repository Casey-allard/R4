/**
 * Antigravity Studio Upgrades: Pure, zero-DOM logic shared across Web Studio UI & Agent Harness.
 *
 * Covers:
 *  1. Phase Focus Synthesizer (`deriveLiveFocusLabel`, `summarizeToolActivityPhases`)
 *  2. First-class `ask_question` tool normalization (`normalizeAskQuestionToolArgs`)
 *  3. Recurring & one-shot `/schedule` task parser and runner helpers
 *  4. Clickable `file://` & workspace line-range parser (`parseFileLinkTarget`)
 *  5. Structured `/compact` Context Summary builder & Planner<->Executor model pairing
 */

import type { StudioToolCallLog } from './d11Runtime';
import type { InteractiveQuestionBlock, InteractiveQuestionItem } from './interactiveAgentCards';

// ============================================================================
// 1. LIVE PHASE FOCUS SYNTHESIZER & COLLAPSED TOOL GROUPING
// ============================================================================

export type ToolActivityPhaseKind = 'explore' | 'edit' | 'verify' | 'plan' | 'web' | 'subagent';

export interface ToolActivityPhaseSummary {
  readonly kind: ToolActivityPhaseKind;
  readonly label: string;
  readonly count: number;
}

const EXPLORE_TOOLS = new Set(['workspace_list', 'workspace_read', 'workspace_grep']);
const EDIT_TOOLS = new Set(['workspace_write', 'workspace_replace', 'workspace_delete']);
const VERIFY_TOOLS = new Set(['linux_exec', 'python_exec']);
const WEB_TOOLS = new Set([
  'web_search',
  'github_fetch',
  'github_clone',
  'github_pull',
  'github_status',
  'github_push',
  'github_create_branch',
  'github_list_prs',
  'github_create_pr',
  'github_merge_pr',
]);

function classifyToolPhase(name: string): ToolActivityPhaseKind {
  if (EXPLORE_TOOLS.has(name)) return 'explore';
  if (EDIT_TOOLS.has(name)) return 'edit';
  if (VERIFY_TOOLS.has(name)) return 'verify';
  if (name === 'spawn_subagent') return 'subagent';
  if (WEB_TOOLS.has(name) || name.startsWith('mcp__')) return 'web';
  return 'plan';
}

export function summarizeToolActivityPhases(
  toolCalls: readonly StudioToolCallLog[]
): ToolActivityPhaseSummary[] {
  const counts = new Map<ToolActivityPhaseKind, number>();
  for (const tc of toolCalls) {
    if (tc.name === 'update_focus' || tc.name === 'task_plan') continue;
    const kind = classifyToolPhase(tc.name);
    counts.set(kind, (counts.get(kind) ?? 0) + 1);
  }
  const labels: Record<ToolActivityPhaseKind, string> = {
    explore: 'Exploring',
    edit: 'Editing',
    verify: 'Verifying',
    plan: 'Planning',
    web: 'Researching',
    subagent: 'Subagents',
  };
  const order: ToolActivityPhaseKind[] = ['explore', 'plan', 'edit', 'verify', 'web', 'subagent'];
  const out: ToolActivityPhaseSummary[] = [];
  for (const kind of order) {
    const count = counts.get(kind) ?? 0;
    if (count > 0) out.push({ kind, label: labels[kind], count });
  }
  return out;
}

/**
 * Derives a calm present-participle Antigravity focus phrase when streaming or collapsed.
 */
export function deriveLiveFocusLabel(
  explicitFocus: string | null | undefined,
  toolCalls: readonly StudioToolCallLog[],
  activeToolName?: string | null
): string | null {
  const cleanExplicit = typeof explicitFocus === 'string' ? explicitFocus.trim() : '';
  if (cleanExplicit) return cleanExplicit;

  // Check if any `update_focus` tool call ran inside this turn
  for (let i = toolCalls.length - 1; i >= 0; i--) {
    const tc = toolCalls[i];
    if (tc.name === 'update_focus' && typeof tc.args.focus === 'string' && tc.args.focus.trim()) {
      return tc.args.focus.trim();
    }
  }

  const probeName = activeToolName || toolCalls[toolCalls.length - 1]?.name;
  if (!probeName) return null;

  const uniquePaths = new Set<string>();
  for (const tc of toolCalls) {
    if (typeof tc.args.path === 'string' && tc.args.path.trim()) {
      uniquePaths.add(tc.args.path.trim());
    }
  }

  const phase = classifyToolPhase(probeName);
  switch (phase) {
    case 'explore':
      return uniquePaths.size > 0
        ? `Exploring workspace (${uniquePaths.size} ${uniquePaths.size === 1 ? 'file' : 'files'})`
        : 'Exploring workspace files';
    case 'edit':
      return uniquePaths.size > 0
        ? `Editing ${uniquePaths.size} ${uniquePaths.size === 1 ? 'file' : 'files'}`
        : 'Editing workspace files';
    case 'verify':
      return 'Running verification checks';
    case 'subagent':
      return 'Coordinating background subagent';
    case 'web':
      return 'Inspecting remote sources';
    case 'plan':
      return probeName === 'artifact_write' ? 'Drafting structured artifact' : 'Planning next steps';
  }
}

// ============================================================================
// 2. FIRST-CLASS `ask_question` TOOL NORMALIZATION
// ============================================================================

export function normalizeAskQuestionToolArgs(
  args: Record<string, unknown>
): InteractiveQuestionBlock | null {
  const rawList = Array.isArray(args.questions)
    ? args.questions
    : args.question && Array.isArray(args.options)
      ? [args]
      : [];

  const questions: InteractiveQuestionItem[] = [];
  for (const entry of rawList) {
    if (!entry || typeof entry !== 'object') continue;
    const obj = entry as Record<string, unknown>;
    const q = typeof obj.question === 'string' ? obj.question.trim() : '';
    const opts = (Array.isArray(obj.options) ? obj.options : [])
      .filter((item): item is string => typeof item === 'string')
      .map((item) => item.replace(/\s+/g, ' ').trim())
      .filter((item) => item.length > 0 && item.length <= 220);
    if (q.length > 0 && opts.length >= 2 && opts.length <= 6) {
      questions.push({
        question: q,
        options: opts,
        isMultiSelect: obj.isMultiSelect === true || obj.is_multi_select === true,
      });
    }
  }
  if (questions.length === 0) return null;
  return { questions: questions.slice(0, 4) };
}

export function serializeAskQuestionFence(block: InteractiveQuestionBlock): string {
  return `\`\`\`ask_question\n${JSON.stringify({ questions: block.questions }, null, 2)}\n\`\`\``;
}

// ============================================================================
// 3. `/schedule` TIMER & RECURRING CRON RUNNER ENGINE
// ============================================================================

export interface StudioScheduledTask {
  readonly id: string;
  readonly label: string;
  readonly prompt: string;
  readonly kind: 'once' | 'interval';
  readonly intervalMs: number;
  readonly nextRunAt: number;
  readonly runCount: number;
  readonly maxRuns?: number;
  readonly paused: boolean;
  readonly lastRunAt?: number;
  readonly createdAt: number;
}

export type ParsedScheduleCommand =
  | { readonly action: 'list' }
  | { readonly action: 'clear' }
  | {
      readonly action: 'create';
      readonly kind: 'once' | 'interval';
      readonly intervalMs: number;
      readonly prompt: string;
      readonly label: string;
    }
  | { readonly action: 'error'; readonly message: string };

function parseDurationUnitMs(amountStr: string, unitRaw: string): number | null {
  const n = Number(amountStr);
  if (!Number.isFinite(n) || n <= 0) return null;
  const u = unitRaw.toLowerCase();
  if (u === 's' || u === 'sec' || u === 'secs' || u === 'second' || u === 'seconds') {
    return Math.round(n * 1000);
  }
  if (u === 'm' || u === 'min' || u === 'mins' || u === 'minute' || u === 'minutes') {
    return Math.round(n * 60_000);
  }
  if (u === 'h' || u === 'hr' || u === 'hrs' || u === 'hour' || u === 'hours') {
    return Math.round(n * 3_600_000);
  }
  return null;
}

export function formatDurationCompact(ms: number): string {
  const totalSec = Math.max(0, Math.round(ms / 1000));
  if (totalSec < 60) return `${totalSec}s`;
  const mins = Math.floor(totalSec / 60);
  const remSec = totalSec % 60;
  if (mins < 60) return remSec > 0 ? `${mins}m ${remSec}s` : `${mins}m`;
  const hrs = Math.floor(mins / 60);
  const remMin = mins % 60;
  return remMin > 0 ? `${hrs}h ${remMin}m` : `${hrs}h`;
}

/**
 * Parses `/schedule` arguments:
 *   - `/schedule` or `/schedule list`
 *   - `/schedule clear`
 *   - `/schedule in 5m <prompt>`
 *   - `/schedule every 10m <prompt>`
 */
export function parseScheduleCommandArgs(rawArgs: string): ParsedScheduleCommand {
  const trimmed = rawArgs.trim();
  if (!trimmed || /^list$/i.test(trimmed)) {
    return { action: 'list' };
  }
  if (/^clear$/i.test(trimmed)) {
    return { action: 'clear' };
  }

  const m =
    /^(in|every)\s+(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\s+([\s\S]+)$/i.exec(
      trimmed
    );
  if (!m) {
    return {
      action: 'error',
      message: 'Usage: /schedule in 5m <prompt>  |  /schedule every 10m <prompt>  |  /schedule clear',
    };
  }

  const kind = m[1].toLowerCase() === 'in' ? 'once' : 'interval';
  const intervalMs = parseDurationUnitMs(m[2], m[3]);
  const prompt = m[4].trim();
  if (!intervalMs || intervalMs < 5_000) {
    return {
      action: 'error',
      message: 'Minimum schedule interval is 5 seconds (e.g. /schedule every 30s Check status).',
    };
  }
  if (!prompt) {
    return {
      action: 'error',
      message: 'Please provide a prompt to run on the schedule.',
    };
  }

  return {
    action: 'create',
    kind,
    intervalMs,
    prompt,
    label: `${kind === 'once' ? 'In' : 'Every'} ${formatDurationCompact(intervalMs)}`,
  };
}

export const STORAGE_SCHEDULED_TASKS_KEY = 'uor_r4_scheduled_tasks_v1';

export function loadScheduledTasks(): StudioScheduledTask[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_SCHEDULED_TASKS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (t): t is StudioScheduledTask =>
        Boolean(t) &&
        typeof t === 'object' &&
        typeof (t as StudioScheduledTask).id === 'string' &&
        typeof (t as StudioScheduledTask).prompt === 'string' &&
        typeof (t as StudioScheduledTask).intervalMs === 'number'
    );
  } catch {
    return [];
  }
}

export function saveScheduledTasks(tasks: readonly StudioScheduledTask[]): void {
  try {
    window.localStorage.setItem(STORAGE_SCHEDULED_TASKS_KEY, JSON.stringify(tasks));
  } catch {
    // ignore storage quota errors
  }
}

// ============================================================================
// 4. CLICKABLE `file://` & WORKSPACE LINE-RANGE CITATION PARSER
// ============================================================================

export interface ParsedFileLinkTarget {
  readonly path: string;
  readonly startLine?: number;
  readonly endLine?: number;
  readonly displayLabel: string;
}

/**
 * Parses markdown link targets (`file:///.../src/App.tsx#L10-L25`, `src/App.tsx#L12`,
 * `src/engine/hopf.ts:40-55`) and matches against workspace paths.
 */
export function parseFileLinkTarget(
  rawHref: string,
  knownPaths: readonly string[]
): ParsedFileLinkTarget | null {
  const trimmed = (rawHref || '').trim();
  if (!trimmed || knownPaths.length === 0) return null;

  let working = trimmed;
  let lineSpec = '';

  // Strip fragment `#L10-L25` or `#L10`
  const hashIdx = working.indexOf('#');
  if (hashIdx >= 0) {
    lineSpec = working.slice(hashIdx + 1);
    working = working.slice(0, hashIdx);
  } else {
    // Check `:10-25` or `:10` suffix (ignoring protocol colon like `file:`)
    const protoEnd = working.indexOf('://');
    const searchFrom = protoEnd >= 0 ? protoEnd + 3 : 0;
    const tailMatch = /:L?(\d+)(?:-L?(\d+))?$/.exec(working.slice(searchFrom));
    if (tailMatch) {
      lineSpec = tailMatch[0].slice(1);
      working = working.slice(0, working.length - tailMatch[0].length);
    }
  }

  if (working.startsWith('file://')) {
    working = decodeURIComponent(working.slice('file://'.length));
  } else if (/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(working)) {
    // http://, https://, etc. — external URL, not a local workspace file
    return null;
  }

  working = working.replace(/\\/g, '/').replace(/^\/workspace\//, '').replace(/^\.\//, '');

  // Exact or suffix match against workspace files (pick longest matching suffix)
  let matchedPath: string | null = null;
  if (knownPaths.includes(working)) {
    matchedPath = working;
  } else {
    let bestLen = 0;
    for (const kp of knownPaths) {
      if (working === kp || working.endsWith(`/${kp}`)) {
        if (kp.length > bestLen) {
          bestLen = kp.length;
          matchedPath = kp;
        }
      }
    }
    if (!matchedPath) {
      const base = working.split('/').pop() ?? '';
      if (base && base.includes('.')) {
        const baseHits = knownPaths.filter((kp) => kp === base || kp.endsWith(`/${base}`));
        if (baseHits.length === 1) {
          matchedPath = baseHits[0];
        }
      }
    }
  }

  if (!matchedPath) return null;

  let startLine: number | undefined;
  let endLine: number | undefined;
  if (lineSpec) {
    const lm = /^L?(\d+)(?:-L?(\d+))?$/i.exec(lineSpec.trim());
    if (lm) {
      const s = Number(lm[1]);
      if (Number.isFinite(s) && s >= 1) {
        startLine = s;
        if (lm[2]) {
          const e = Number(lm[2]);
          if (Number.isFinite(e) && e >= s) endLine = e;
        }
      }
    }
  }

  const baseName = matchedPath.split('/').pop() ?? matchedPath;
  const displayLabel =
    startLine && endLine && endLine > startLine
      ? `${baseName}:${startLine}–${endLine}`
      : startLine
        ? `${baseName}:${startLine}`
        : baseName;

  return {
    path: matchedPath,
    startLine,
    endLine,
    displayLabel,
  };
}

// ============================================================================
// 5. STRUCTURED `/compact` DIGEST + PLANNER <-> EXECUTOR MODEL PAIRING
// ============================================================================

export interface CompactableMessageLike {
  readonly role: 'user' | 'assistant';
  readonly content: string;
  readonly toolCalls?: readonly StudioToolCallLog[];
  readonly artifactNames?: readonly string[];
}

export function buildStructuredCompactSummary(
  olderMessages: readonly CompactableMessageLike[],
  modifiedPaths: readonly string[] = [],
  activeArtifactNames: readonly string[] = []
): string {
  const userGoals: string[] = [];
  const filesRead = new Set<string>();
  const filesEdited = new Set<string>(modifiedPaths);
  const verifiedCmds: string[] = [];
  const keyOutcomes: string[] = [];
  const artifactsSeen = new Set<string>(activeArtifactNames);

  for (const m of olderMessages) {
    const flat = m.content.replace(/\s+/g, ' ').trim();
    if (m.role === 'user' && flat) {
      userGoals.push(flat.length > 120 ? `${flat.slice(0, 117)}…` : flat);
    } else if (m.role === 'assistant' && flat) {
      const firstSentence = flat.split(/(?<=[.!?])\s+/)[0] ?? flat;
      if (firstSentence.length > 8) {
        keyOutcomes.push(
          firstSentence.length > 135 ? `${firstSentence.slice(0, 132)}…` : firstSentence
        );
      }
    }

    for (const tc of m.toolCalls ?? []) {
      const p = typeof tc.args.path === 'string' ? tc.args.path.trim() : '';
      if (p) {
        if (tc.name === 'workspace_read') filesRead.add(p);
        if (tc.name === 'workspace_write' || tc.name === 'workspace_replace') filesEdited.add(p);
      }
      if (tc.name === 'linux_exec' && tc.ok && typeof tc.args.command === 'string') {
        const cmd = tc.args.command.trim();
        if (cmd) verifiedCmds.push(cmd.length > 70 ? `${cmd.slice(0, 67)}…` : cmd);
      }
      if (tc.name === 'artifact_write' && typeof tc.args.name === 'string') {
        artifactsSeen.add(tc.args.name);
      }
    }
    for (const a of m.artifactNames ?? []) artifactsSeen.add(a);
  }

  const lines: string[] = [
    `### Context Summary (${olderMessages.length} earlier turns compacted)`,
    '',
  ];

  if (userGoals.length > 0) {
    lines.push('**User Requests & Goals**');
    for (const g of userGoals.slice(-5)) lines.push(`- ${g}`);
    lines.push('');
  }

  if (keyOutcomes.length > 0) {
    lines.push('**Key Decisions & Outcomes**');
    for (const o of keyOutcomes.slice(-4)) lines.push(`- ${o}`);
    lines.push('');
  }

  if (filesEdited.size > 0 || filesRead.size > 0) {
    lines.push('**Workspace Files**');
    if (filesEdited.size > 0) {
      lines.push(`- Modified: ${Array.from(filesEdited).slice(0, 10).map((p) => `\`${p}\``).join(', ')}`);
    }
    if (filesRead.size > 0) {
      lines.push(`- Inspected: ${Array.from(filesRead).slice(0, 10).map((p) => `\`${p}\``).join(', ')}`);
    }
    lines.push('');
  }

  if (verifiedCmds.length > 0 || artifactsSeen.size > 0) {
    lines.push('**Verification & Artifacts**');
    if (verifiedCmds.length > 0) {
      lines.push(`- Commands run: ${Array.from(new Set(verifiedCmds)).slice(-4).map((c) => `\`${c}\``).join(', ')}`);
    }
    if (artifactsSeen.size > 0) {
      lines.push(`- Artifacts: ${Array.from(artifactsSeen).slice(0, 6).map((a) => `\`${a}\``).join(', ')}`);
    }
  }

  return lines.join('\n').trim();
}

export interface PlannerExecutorPairing {
  readonly enabled: boolean;
  /** Target id encoded as `hopf-local`, `converted`, or `endpoint:<profileId>` */
  readonly plannerTargetKey: string;
  readonly executorTargetKey: string;
}

export const STORAGE_PLANNER_EXECUTOR_KEY = 'uor_r4_planner_executor_pairing_v1';

export function loadPlannerExecutorPairing(): PlannerExecutorPairing {
  try {
    const raw = window.localStorage.getItem(STORAGE_PLANNER_EXECUTOR_KEY);
    if (!raw) {
      return { enabled: false, plannerTargetKey: 'hopf-local', executorTargetKey: 'hopf-local' };
    }
    const p = JSON.parse(raw) as Partial<PlannerExecutorPairing>;
    return {
      enabled: Boolean(p.enabled),
      plannerTargetKey: typeof p.plannerTargetKey === 'string' && p.plannerTargetKey ? p.plannerTargetKey : 'hopf-local',
      executorTargetKey: typeof p.executorTargetKey === 'string' && p.executorTargetKey ? p.executorTargetKey : 'hopf-local',
    };
  } catch {
    return { enabled: false, plannerTargetKey: 'hopf-local', executorTargetKey: 'hopf-local' };
  }
}

export function savePlannerExecutorPairing(pairing: PlannerExecutorPairing): void {
  try {
    window.localStorage.setItem(STORAGE_PLANNER_EXECUTOR_KEY, JSON.stringify(pairing));
  } catch {
    // ignore storage errors
  }
}
