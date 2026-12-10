import type { OtelUorTrace } from './telemetry';

export function normalizeTracePromptKey(summary: string | undefined): string {
  return (summary ?? '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim()
    .slice(0, 48);
}

/**
 * Merge full rich turn traces (with per-token audit telemetry) with lightweight runtime traces,
 * suppressing shallow duplicate runtime spans that share the same normalized prompt summary.
 */
export function mergeUniqueTraces(
  fullTraces: readonly OtelUorTrace[],
  runtimeTraces: readonly OtelUorTrace[]
): OtelUorTrace[] {
  const merged: OtelUorTrace[] = [];
  const seenIds = new Set<string>();
  const richPromptKeys: string[] = [];

  for (const t of fullTraces) {
    if (!seenIds.has(t.traceId)) {
      seenIds.add(t.traceId);
      merged.push(t);
      const key = normalizeTracePromptKey(t.promptSummary);
      if (key.length >= 6) richPromptKeys.push(key);
    }
  }

  for (const t of runtimeTraces) {
    if (seenIds.has(t.traceId)) continue;
    const key = normalizeTracePromptKey(t.promptSummary);
    const isShallowDuplicate =
      (!t.tokens || t.tokens.length === 0) &&
      key.length >= 6 &&
      richPromptKeys.some((rk) => rk === key || rk.startsWith(key) || key.startsWith(rk));
    if (isShallowDuplicate) continue;
    seenIds.add(t.traceId);
    merged.push(t);
  }

  return merged.slice(0, 48);
}
