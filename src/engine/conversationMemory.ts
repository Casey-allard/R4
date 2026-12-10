/**
 * Auto-Rolling Conversation Memory Compressor
 *
 * Keeps the most recent turns verbatim while condensing older turns into a compact
 * structured memory note (goals, mentioned files/symbols, decisions, and key facts)
 * so long local debugging sessions stay coherent without inflating KV prefill length.
 */

export interface MemoryTurn {
  readonly role: 'user' | 'assistant';
  readonly content: string;
}

export interface CompactHistoryOptions {
  readonly recentTurnCount?: number;
  readonly maxRecentChars?: number;
  readonly maxSummaryChars?: number;
}

export interface CompactHistoryResult {
  readonly memorySummary: string;
  readonly recentTurns: MemoryTurn[];
  readonly summarizedTurnCount: number;
}

const FILE_OR_SYMBOL_RE =
  /(?:[a-zA-Z0-9_-]+\/[a-zA-Z0-9_./-]+|\b[a-zA-Z0-9_-]+\.(?:ts|tsx|js|jsx|py|rs|md|json|pdf|csv|txt|sh|bin)\b)/g;

function collapseWhitespace(text: string): string {
  return text.replace(/```[\s\S]*?```/g, '[code]').replace(/\s+/g, ' ').trim();
}

function firstMeaningfulClause(text: string, maxLen: number): string {
  const cleaned = collapseWhitespace(text);
  if (cleaned.length <= maxLen) return cleaned;
  const sentenceEnd = cleaned.search(/[.!?]\s/);
  if (sentenceEnd >= 20 && sentenceEnd <= maxLen) {
    return cleaned.slice(0, sentenceEnd + 1);
  }
  return `${cleaned.slice(0, maxLen - 1).trimEnd()}…`;
}

/**
 * Condense older conversation turns into a compact deterministic memory block while
 * preserving the newest `recentTurnCount` turns verbatim.
 */
export function compactConversationHistory(
  turns: readonly MemoryTurn[],
  options: CompactHistoryOptions = {}
): CompactHistoryResult {
  const recentTurnCount = options.recentTurnCount ?? 4;
  const maxRecentChars = options.maxRecentChars ?? 600;
  const maxSummaryChars = options.maxSummaryChars ?? 460;

  const valid = turns.filter((t) => t.content.trim().length > 0);
  if (valid.length <= recentTurnCount) {
    return {
      memorySummary: '',
      recentTurns: valid.map((t) => ({
        role: t.role,
        content: t.content.slice(0, maxRecentChars),
      })),
      summarizedTurnCount: 0,
    };
  }

  const splitIdx = valid.length - recentTurnCount;
  const older = valid.slice(0, splitIdx);
  const recent = valid.slice(splitIdx).map((t) => ({
    role: t.role,
    content: t.content.slice(0, maxRecentChars),
  }));

  const referencedFiles = new Set<string>();
  const bullets: string[] = [];

  for (const turn of older) {
    const matches = turn.content.match(FILE_OR_SYMBOL_RE);
    if (matches) {
      for (const m of matches) {
        if (referencedFiles.size < 8) referencedFiles.add(m);
      }
    }
    const prefix = turn.role === 'user' ? 'U' : 'A';
    const clause = firstMeaningfulClause(turn.content, 92);
    if (clause.length > 0) {
      bullets.push(`${prefix}: ${clause}`);
    }
  }

  // Keep the earliest turn (initial goal/facts) + most recent older turns within char budget
  const keptBullets: string[] = [];
  if (bullets.length > 0) {
    keptBullets.push(bullets[0]);
  }
  const tailBullets = bullets.slice(1).slice(-4);
  for (const b of tailBullets) {
    keptBullets.push(b);
  }

  const fileLine =
    referencedFiles.size > 0 ? `Files: ${Array.from(referencedFiles).join(', ')}. ` : '';
  let summary = `[Earlier conversation memory (${older.length} turns)] ${fileLine}${keptBullets.join(' | ')}`;
  if (summary.length > maxSummaryChars) {
    summary = `${summary.slice(0, maxSummaryChars - 1).trimEnd()}…`;
  }

  return {
    memorySummary: summary,
    recentTurns: recent,
    summarizedTurnCount: older.length,
  };
}

export interface ToolLogSummaryInput {
  readonly name: string;
  readonly args?: Record<string, unknown>;
  readonly ok: boolean;
  readonly output?: string;
}

export interface PrefixStableTurnInput {
  readonly role: 'user' | 'assistant';
  readonly content: string;
  /** Exact formatted prompt previously sent to the model (preserves byte-identical KV prefix). */
  readonly modelPrompt?: string;
  /** Optional terse summary of tool actions taken during this assistant turn. */
  readonly toolSummary?: string;
}

export interface PinnedConversationMemory {
  /** Number of earliest turns already condensed into `summary`. */
  readonly coveredTurnCount: number;
  readonly summary: string;
}

export interface BuildPrefixStableMessagesParams {
  readonly systemPrompt: string;
  readonly priorTurns: readonly PrefixStableTurnInput[];
  readonly currentUserContent: string;
  /** Approximate character budget for the entire prompt (~3.6 chars/token). */
  readonly maxPromptChars: number;
  /** Existing pinned watermark summary from previous turns in this session. */
  readonly pinnedMemory?: PinnedConversationMemory | null;
  /** Maximum characters for a single carried-forward assistant/user turn before trimming. */
  readonly maxTurnChars?: number;
  /** Keep at least this many recent turns verbatim when compacting. */
  readonly keepRecentTurnsOnCompact?: number;
}

export interface BuildPrefixStableMessagesResult {
  readonly messages: Array<{ readonly role: 'system' | 'user' | 'assistant'; readonly content: string }>;
  readonly nextPinnedMemory: PinnedConversationMemory | null;
  readonly compacted: boolean;
}

/**
 * Produces a compact, deterministic 1-line summary of tools used during an assistant turn
 * so follow-up turns remember which files were read, edited, or published without replaying
 * multi-kilobyte raw tool outputs.
 */
export function summarizeTurnToolsForMemory(
  toolLogs: readonly ToolLogSummaryInput[] | undefined
): string {
  if (!toolLogs || toolLogs.length === 0) return '';
  const items: string[] = [];
  const seen = new Set<string>();
  for (const log of toolLogs) {
    if (!log.ok) continue;
    const args = log.args ?? {};
    let label = '';
    if (log.name === 'workspace_read' && typeof args.path === 'string') {
      label = `read ${args.path}`;
    } else if (log.name === 'workspace_write' && typeof args.path === 'string') {
      label = `wrote ${args.path}`;
    } else if (log.name === 'workspace_replace' && typeof args.path === 'string') {
      label = `edited ${args.path}`;
    } else if (log.name === 'workspace_grep' && typeof args.query === 'string') {
      label = `searched "${args.query.slice(0, 32)}"`;
    } else if (log.name === 'artifact_write' && typeof args.name === 'string') {
      label = `published ${args.name}`;
    } else if (log.name === 'linux_exec' && typeof args.command === 'string') {
      label = `ran \`${args.command.slice(0, 36)}\``;
    } else if (log.name === 'task_plan') {
      label = 'created task plan';
    }
    if (label && !seen.has(label)) {
      seen.add(label);
      items.push(label);
      if (items.length >= 4) break;
    }
  }
  return items.length > 0 ? `[Actions completed: ${items.join('; ')}]` : '';
}

function formatCarriedTurn(turn: PrefixStableTurnInput, maxTurnChars: number): string {
  const base =
    turn.role === 'user' && turn.modelPrompt && turn.modelPrompt.trim().length > 0
      ? turn.modelPrompt
      : turn.content;
  const trimmedBase =
    base.length > maxTurnChars ? `${base.slice(0, maxTurnChars - 1).trimEnd()}…` : base;
  if (turn.role === 'assistant' && turn.toolSummary && turn.toolSummary.trim().length > 0) {
    return `${turn.toolSummary.trim()}\n${trimmedBase}`;
  }
  return trimmedBase;
}

/**
 * Builds an append-only, KV-cache-prefix-stable chat message list for local models.
 *
 * Key invariant:
 *   As long as the prompt stays within `maxPromptChars`, every prior turn is emitted in the
 *   exact same order with the exact same text (`modelPrompt` for user turns, verbatim reply +
 *   tool summary for assistant turns), so the local model's KV cache matches ~95–100% of the
 *   previous turn's prefix and only prefills the new user message!
 *
 *   When the conversation approaches the context budget, compaction advances a pinned
 *   watermark (`coveredTurnCount`) in a single step, keeping `keepRecentTurnsOnCompact` recent
 *   turns intact so subsequent turns after compaction remain prefix-stable again.
 */
export function buildPrefixStableMessages(
  params: BuildPrefixStableMessagesParams
): BuildPrefixStableMessagesResult {
  const maxTurnChars = params.maxTurnChars ?? 2200;
  const keepRecent = Math.max(2, params.keepRecentTurnsOnCompact ?? 4);
  const valid = params.priorTurns.filter((t) => (t.modelPrompt ?? t.content).trim().length > 0);

  let activePinned: PinnedConversationMemory | null =
    params.pinnedMemory &&
    params.pinnedMemory.coveredTurnCount > 0 &&
    params.pinnedMemory.coveredTurnCount <= valid.length &&
    params.pinnedMemory.summary.trim().length > 0
      ? params.pinnedMemory
      : null;

  const assemble = (pinned: PinnedConversationMemory | null) => {
    const startIdx = pinned ? pinned.coveredTurnCount : 0;
    const tailTurns = valid.slice(startIdx).map((t) => ({
      role: t.role,
      content: formatCarriedTurn(t, maxTurnChars),
    }));
    const msgs: Array<{ readonly role: 'system' | 'user' | 'assistant'; readonly content: string }> = [
      { role: 'system', content: params.systemPrompt },
      ...(pinned ? [{ role: 'user' as const, content: pinned.summary }] : []),
      ...tailTurns,
      { role: 'user', content: params.currentUserContent },
    ];
    const totalChars = msgs.reduce((sum, m) => sum + m.content.length + 24, 0);
    return { msgs, totalChars };
  };

  const initial = assemble(activePinned);
  if (initial.totalChars <= params.maxPromptChars || valid.length <= keepRecent) {
    return {
      messages: initial.msgs,
      nextPinnedMemory: activePinned,
      compacted: false,
    };
  }

  // Trigger watermark compaction: condense everything except the newest `keepRecent` turns
  const compactCount = Math.max(1, valid.length - keepRecent);
  const compacted = compactConversationHistory(
    valid.slice(0, compactCount).map((t) => ({
      role: t.role,
      content: t.toolSummary ? `${t.toolSummary} ${t.content}` : t.content,
    })),
    {
      recentTurnCount: 0,
      maxRecentChars: maxTurnChars,
      maxSummaryChars: Math.min(720, Math.max(280, Math.floor(params.maxPromptChars * 0.14))),
    }
  );

  activePinned = {
    coveredTurnCount: compactCount,
    summary: compacted.memorySummary,
  };

  const afterCompact = assemble(activePinned);
  return {
    messages: afterCompact.msgs,
    nextPinnedMemory: activePinned,
    compacted: true,
  };
}

