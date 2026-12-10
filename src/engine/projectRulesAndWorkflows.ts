/**
 * Auto-discovery of Antigravity / project rules & slash workflows from the active workspace
 * or attached local folder, plus fast workspace-wide code search.
 */

import type { WorkspaceFile } from './d11Runtime';

export interface DiscoveredProjectRule {
  readonly id: string;
  readonly path: string;
  readonly title: string;
  readonly content: string;
}

export interface DiscoveredSlashWorkflow {
  readonly id: string;
  readonly command: string; // e.g. '/review'
  readonly slug: string; // e.g. 'review'
  readonly title: string;
  readonly description: string;
  readonly sourcePath: string;
  readonly promptTemplate: string;
}

export interface WorkspaceSearchMatch {
  readonly path: string;
  readonly line: number;
  readonly column: number;
  readonly preview: string;
}

const RULE_FILE_PATTERNS: readonly RegExp[] = [
  /^AGENTS\.md$/i,
  /^CLAUDE\.md$/i,
  /^\.cursorrules$/i,
  /^\.antigravity\/rules\/.+\.(md|txt)$/i,
  /^\.antigravity\/instructions\.(md|txt)$/i,
  /^\.agent\/rules\/.+\.(md|txt)$/i,
];

const WORKFLOW_FILE_PATTERNS: readonly RegExp[] = [
  /^\.agent\/workflows\/([^/]+)\.(md|txt)$/i,
  /^\.antigravity\/workflows\/([^/]+)\.(md|txt)$/i,
];

function extractTitleAndDescription(
  content: string,
  fallbackTitle: string
): { title: string; description: string; body: string } {
  let body = content.trim();
  let frontmatterDesc = '';

  // Parse optional YAML frontmatter (`--- ... ---`)
  const fmMatch = body.match(/^---\s*\n([\s\S]*?)\n---\s*\n?([\s\S]*)$/);
  if (fmMatch) {
    const fmBlock = fmMatch[1];
    body = fmMatch[2].trim();
    const descMatch = fmBlock.match(/^description:\s*(.+)$/im);
    if (descMatch) {
      frontmatterDesc = descMatch[1].trim().replace(/^["']|["']$/g, '');
    }
  }

  const lines = body.split('\n').map((l) => l.trim());
  const headingLine = lines.find((l) => l.startsWith('# '));
  const title = headingLine ? headingLine.replace(/^#\s+/, '').trim() : fallbackTitle;
  const firstProse =
    frontmatterDesc ||
    lines.find((l) => l.length > 0 && !l.startsWith('#') && !l.startsWith('```')) ||
    `Run ${fallbackTitle} workflow`;

  return {
    title,
    description: firstProse.replace(/^[-*]\s+/, '').slice(0, 96),
    body,
  };
}

/**
 * Scan workspace / attached-folder files for project rules (`AGENTS.md`, `CLAUDE.md`,
 * `.antigravity/rules/*`, `.agent/rules/*`, `.cursorrules`).
 */
export function discoverProjectRules(
  files: readonly WorkspaceFile[]
): DiscoveredProjectRule[] {
  const rules: DiscoveredProjectRule[] = [];
  for (const file of files) {
    const normPath = file.path.replace(/^\/+/, '');
    if (RULE_FILE_PATTERNS.some((rx) => rx.test(normPath))) {
      const base = normPath.split('/').pop() ?? normPath;
      const { title, body } = extractTitleAndDescription(file.content, base);
      if (body.length > 0) {
        rules.push({
          id: `rule-${normPath}`,
          path: normPath,
          title,
          content: body,
        });
      }
    }
  }
  return rules;
}

/**
 * Scan workspace / attached-folder files for Antigravity slash workflows
 * (`.agent/workflows/*.md`, `.antigravity/workflows/*.md`).
 */
export function discoverProjectWorkflows(
  files: readonly WorkspaceFile[]
): DiscoveredSlashWorkflow[] {
  const seenSlugs = new Set<string>();
  const workflows: DiscoveredSlashWorkflow[] = [];

  for (const file of files) {
    const normPath = file.path.replace(/^\/+/, '');
    for (const rx of WORKFLOW_FILE_PATTERNS) {
      const m = normPath.match(rx);
      if (!m) continue;
      const slug = m[1]
        .toLowerCase()
        .replace(/[^a-z0-9_-]+/g, '-')
        .replace(/^-+|-+$/g, '');
      if (!slug || seenSlugs.has(slug)) continue;
      seenSlugs.add(slug);

      const { title, description, body } = extractTitleAndDescription(file.content, slug);
      workflows.push({
        id: `wf-${slug}`,
        command: `/${slug}`,
        slug,
        title,
        description,
        sourcePath: normPath,
        promptTemplate: body,
      });
    }
  }

  return workflows.sort((a, b) => a.slug.localeCompare(b.slug));
}

/**
 * Format discovered project rules concisely for system-prompt injection with a tight char cap
 * so local ternary models keep prefill fast.
 */
export function formatProjectRulesForContext(
  rules: readonly DiscoveredProjectRule[],
  maxChars = 720
): string {
  if (rules.length === 0) return '';
  const blocks: string[] = [];
  let remaining = maxChars;

  for (const rule of rules) {
    const header = `[Project Rule · ${rule.path}]\n`;
    const budget = remaining - header.length - 4;
    if (budget <= 40) break;
    const snippet =
      rule.content.length > budget
        ? `${rule.content.slice(0, budget - 1).trimEnd()}…`
        : rule.content;
    blocks.push(`${header}${snippet}`);
    remaining -= header.length + snippet.length + 2;
  }

  if (blocks.length === 0) return '';
  return `Workspace Rules (auto-loaded):\n${blocks.join('\n\n')}`;
}

/**
 * Expand a user slash workflow invocation (e.g. `/review src/engine/hopf.ts`) into a clean prompt.
 */
export function expandWorkflowPrompt(
  workflow: DiscoveredSlashWorkflow,
  userArgs: string
): string {
  const trimmedArgs = userArgs.trim();
  const base = `Execute workflow "${workflow.command}" (${workflow.sourcePath}):\n${workflow.promptTemplate}`;
  return trimmedArgs ? `${base}\n\nTarget / Arguments: ${trimmedArgs}` : base;
}

/**
 * Fast workspace-wide text search (supports plain substring or `/regex/`).
 */
export function searchWorkspaceContent(
  files: readonly WorkspaceFile[],
  rawQuery: string,
  options?: { caseSensitive?: boolean; useRegex?: boolean; maxMatches?: number }
): WorkspaceSearchMatch[] {
  const query = rawQuery.trim();
  if (!query) return [];
  const maxMatches = options?.maxMatches ?? 80;
  const caseSensitive = Boolean(options?.caseSensitive);
  let regex: RegExp | null = null;

  if (options?.useRegex) {
    try {
      regex = new RegExp(query, caseSensitive ? '' : 'i');
    } catch {
      return [];
    }
  }

  const needle = caseSensitive ? query : query.toLowerCase();
  const matches: WorkspaceSearchMatch[] = [];

  for (const file of files) {
    const lines = file.content.split('\n');
    for (let i = 0; i < lines.length; i++) {
      const lineText = lines[i];
      let col = -1;
      if (regex) {
        const m = regex.exec(lineText);
        if (m) col = m.index + 1;
      } else {
        const hay = caseSensitive ? lineText : lineText.toLowerCase();
        const idx = hay.indexOf(needle);
        if (idx !== -1) col = idx + 1;
      }

      if (col !== -1) {
        matches.push({
          path: file.path,
          line: i + 1,
          column: col,
          preview: lineText.trim().slice(0, 140),
        });
        if (matches.length >= maxMatches) return matches;
      }
    }
  }

  return matches;
}
