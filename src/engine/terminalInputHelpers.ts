/**
 * Pure Readline & macOS/Unix Shell Editing Helpers for the In-Browser Terminal.
 *
 * Implements Ctrl+U, Ctrl+K, Ctrl+W, Option+Left/Right word navigation,
 * Ctrl+R reverse-i-search, history navigation with unsent draft preservation,
 * and Tab completion insertion.
 */

export interface LineEditResult {
  readonly value: string;
  readonly cursor: number;
}

export function killToLineStart(value: string, cursor: number): LineEditResult {
  const pos = Math.max(0, Math.min(value.length, cursor));
  return {
    value: value.slice(pos),
    cursor: 0,
  };
}

export function killToLineEnd(value: string, cursor: number): LineEditResult {
  const pos = Math.max(0, Math.min(value.length, cursor));
  return {
    value: value.slice(0, pos),
    cursor: pos,
  };
}

export function deleteWordBackward(value: string, cursor: number): LineEditResult {
  const pos = Math.max(0, Math.min(value.length, cursor));
  let start = pos;
  while (start > 0 && /\s/.test(value[start - 1])) start--;
  while (start > 0 && !/\s/.test(value[start - 1])) start--;
  return {
    value: value.slice(0, start) + value.slice(pos),
    cursor: start,
  };
}

export function moveWordBackward(value: string, cursor: number): number {
  let pos = Math.max(0, Math.min(value.length, cursor));
  while (pos > 0 && !/[A-Za-z0-9_.-]/.test(value[pos - 1])) pos--;
  while (pos > 0 && /[A-Za-z0-9_.-]/.test(value[pos - 1])) pos--;
  return pos;
}

export function moveWordForward(value: string, cursor: number): number {
  let pos = Math.max(0, Math.min(value.length, cursor));
  while (pos < value.length && !/[A-Za-z0-9_.-]/.test(value[pos])) pos++;
  while (pos < value.length && /[A-Za-z0-9_.-]/.test(value[pos])) pos++;
  return pos;
}

export function findReverseHistoryMatch(
  history: readonly string[],
  query: string,
  skipCount = 0
): string | null {
  if (history.length === 0) return null;
  const q = query.toLowerCase();
  let seenMatches = 0;
  const deduped = new Set<string>();
  for (let i = history.length - 1; i >= 0; i--) {
    const cmd = history[i];
    if (deduped.has(cmd)) continue;
    if (!q || cmd.toLowerCase().includes(q)) {
      deduped.add(cmd);
      if (seenMatches === skipCount) return cmd;
      seenMatches++;
    }
  }
  return null;
}

export function applyCompletionToLine(
  line: string,
  replaceStart: number,
  replaceEnd: number,
  replacement: string,
  addTrailingSpace: boolean
): LineEditResult {
  const safeStart = Math.max(0, Math.min(line.length, replaceStart));
  const safeEnd = Math.max(safeStart, Math.min(line.length, replaceEnd));
  const suffix = line.slice(safeEnd);
  const needsSpace = addTrailingSpace && !suffix.startsWith(' ');
  const inserted = needsSpace ? `${replacement} ` : replacement;
  return {
    value: line.slice(0, safeStart) + inserted + suffix,
    cursor: safeStart + inserted.length,
  };
}

export function formatPromptCwd(relCwd: string): string {
  if (!relCwd || relCwd === '.') return '~';
  return `~/${relCwd.replace(/^\.\/+/, '')}`;
}
