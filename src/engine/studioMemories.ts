export type StudioMemoryKind = 'rule' | 'memory';

export interface StudioMemoryItem {
  readonly id: string;
  readonly kind: StudioMemoryKind;
  readonly title: string;
  readonly content: string;
  readonly enabled: boolean;
  readonly createdAt: string;
}

export const STUDIO_MEMORIES_STORAGE_KEY = 'uor-r4-studio-memories-v1';

export function createStudioMemory(input: {
  readonly title?: string;
  readonly content: string;
  readonly kind?: StudioMemoryKind;
}): StudioMemoryItem {
  const cleanContent = input.content.trim();
  const inferredTitle =
    input.title?.trim() ||
    cleanContent
      .replace(/^[-*]\s+/, '')
      .split(/[\n.!?]/)[0]
      .trim()
      .slice(0, 54) ||
    'Workspace Rule';
  return {
    id: `mem-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    kind: input.kind ?? 'rule',
    title: inferredTitle,
    content: cleanContent,
    enabled: true,
    createdAt: new Date().toISOString(),
  };
}

export function loadStudioMemories(storage?: Pick<Storage, 'getItem'> | null): StudioMemoryItem[] {
  const store =
    storage !== undefined
      ? storage
      : typeof globalThis !== 'undefined' && 'localStorage' in globalThis
        ? globalThis.localStorage
        : null;
  if (!store) return [];
  try {
    const raw = store.getItem(STUDIO_MEMORIES_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
      .map((item) => ({
        id: typeof item.id === 'string' && item.id ? item.id : `mem-${Math.random().toString(36).slice(2, 7)}`,
        kind: (item.kind === 'memory' ? 'memory' : 'rule') as StudioMemoryKind,
        title: typeof item.title === 'string' && item.title.trim() ? item.title.trim() : 'Workspace Rule',
        content: typeof item.content === 'string' ? item.content.trim() : '',
        enabled: item.enabled !== false,
        createdAt: typeof item.createdAt === 'string' ? item.createdAt : new Date().toISOString(),
      }))
      .filter((item) => item.content.length > 0);
  } catch {
    return [];
  }
}

export function saveStudioMemories(
  items: readonly StudioMemoryItem[],
  storage?: Pick<Storage, 'setItem'> | null
): void {
  const store =
    storage !== undefined
      ? storage
      : typeof globalThis !== 'undefined' && 'localStorage' in globalThis
        ? globalThis.localStorage
        : null;
  if (!store) return;
  try {
    store.setItem(STUDIO_MEMORIES_STORAGE_KEY, JSON.stringify(items));
  } catch {
    // Ignore storage quota / privacy-mode errors cleanly
  }
}

export function formatUserMemoriesForContext(
  items: readonly StudioMemoryItem[],
  maxChars = 600
): string {
  const active = items.filter((item) => item.enabled && item.content.trim().length > 0);
  if (active.length === 0) return '';

  const blocks: string[] = [];
  let remaining = maxChars;
  for (const item of active) {
    const tag = item.kind === 'memory' ? 'Memory' : 'User Rule';
    const line = `- [${tag}] ${item.title}: ${item.content}`;
    if (line.length <= remaining) {
      blocks.push(line);
      remaining -= line.length + 1;
    } else if (remaining > 48) {
      blocks.push(`${line.slice(0, remaining - 1).trimEnd()}…`);
      break;
    } else {
      break;
    }
  }
  return blocks.length > 0 ? `[Studio Persistent Rules & Memories]\n${blocks.join('\n')}` : '';
}
