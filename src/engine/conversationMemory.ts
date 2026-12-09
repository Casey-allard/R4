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
