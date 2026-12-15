export interface PromptSnippet {
  readonly id: string;
  readonly title: string;
  readonly prompt: string;
  readonly tag?: string;
  readonly createdAt: string;
}

const STORAGE_SNIPPETS_KEY = 'uor_r4_prompt_snippets_v1';

export const DEFAULT_PROMPT_SNIPPETS: readonly PromptSnippet[] = [
  {
    id: 'snip-review',
    title: 'Code Review Checklist',
    tag: 'review',
    prompt:
      'Review @modified for edge cases, regressions, type safety, and performance. Cite exact file paths and suggest minimal fixes.',
    createdAt: 'Built-in',
  },
  {
    id: 'snip-hopf-audit',
    title: '4D Hopf Invariant Audit',
    tag: 'hopf',
    prompt:
      'Audit src/engine/hopf_s3_q30.ts for Q30 overflow bounds, 4D radial fiber preservation, and propose a verification checklist artifact.',
    createdAt: 'Built-in',
  },
  {
    id: 'snip-handoff',
    title: 'Single-Block Handoff Summary',
    tag: 'handoff',
    prompt:
      'Summarize the current workspace changes, open risks, and exact next verification commands concisely.',
    createdAt: 'Built-in',
  },
];

export function loadPromptSnippets(): PromptSnippet[] {
  if (typeof window === 'undefined') return [...DEFAULT_PROMPT_SNIPPETS];
  try {
    const raw = window.localStorage.getItem(STORAGE_SNIPPETS_KEY);
    if (!raw) return [...DEFAULT_PROMPT_SNIPPETS];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [...DEFAULT_PROMPT_SNIPPETS];
    const valid = parsed.filter(
      (item): item is PromptSnippet =>
        Boolean(item) &&
        typeof item === 'object' &&
        typeof (item as PromptSnippet).id === 'string' &&
        typeof (item as PromptSnippet).title === 'string' &&
        typeof (item as PromptSnippet).prompt === 'string'
    );
    return valid.length > 0 ? valid : [...DEFAULT_PROMPT_SNIPPETS];
  } catch {
    return [...DEFAULT_PROMPT_SNIPPETS];
  }
}

export function savePromptSnippets(snippets: readonly PromptSnippet[]): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_SNIPPETS_KEY, JSON.stringify(snippets.slice(0, 32)));
  } catch {
    // Ignore storage quota errors
  }
}

export function createPromptSnippet(title: string, prompt: string, tag?: string): PromptSnippet {
  const cleanTitle = title.trim() || prompt.trim().slice(0, 32) || 'Saved Snippet';
  return {
    id: `snip-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    title: cleanTitle,
    prompt: prompt.trim(),
    tag: tag?.trim() || undefined,
    createdAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
  };
}
