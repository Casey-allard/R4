// Runtime environment helpers for subpath-safe asset URLs (e.g. GitHub Pages /R4/),
// automatic static-host detection (skipping /api/* polling when no Node server exists),
// and zero-backend public GitHub repository inspection/import via browser CORS.

import type { WorkspaceFile } from './d11Runtime';

let backendUnavailable = false;

export function withBase(relPath: string): string {
  const metaEnv = (import.meta as unknown as { env?: Record<string, string | undefined> }).env;
  const rawBase = metaEnv?.BASE_URL || '/';
  const base = rawBase.endsWith('/') ? rawBase : `${rawBase}/`;
  const clean = String(relPath || '').replace(/^\/+/, '');
  return `${base}${clean}`;
}

export function isStaticDeployment(): boolean {
  if (backendUnavailable) return true;
  const metaEnv = (import.meta as unknown as { env?: Record<string, string | undefined> }).env;
  if (metaEnv?.VITE_STATIC_PAGES === 'true') return true;
  if (typeof window !== 'undefined' && window.location.hostname.endsWith('.github.io')) {
    return true;
  }
  return false;
}

export function markBackendUnavailable(): void {
  backendUnavailable = true;
}

/** Checks whether a fetch Response indicates an absent backend (404/405 or HTML SPA fallback). */
export function probeResponseLooksStatic(resp: Response): boolean {
  if (resp.status === 404 || resp.status === 405) {
    markBackendUnavailable();
    return true;
  }
  const ct = (resp.headers.get('content-type') || '').toLowerCase();
  if (ct && !ct.includes('application/json') && !ct.includes('text/event-stream')) {
    markBackendUnavailable();
    return true;
  }
  return false;
}

function parseGitHubRepoSlug(raw: string): { owner: string; repo: string } | null {
  const trimmed = String(raw || '').trim();
  if (!trimmed) return null;
  const cleaned = trimmed
    .replace(/^https?:\/\/(?:www\.)?github\.com\//i, '')
    .replace(/\.git$/i, '')
    .replace(/^\/+|\/+$/g, '');
  const parts = cleaned.split('/').filter(Boolean);
  if (parts.length < 2) return null;
  const owner = parts[0];
  const repo = parts[1];
  if (!/^[A-Za-z0-9_.-]+$/.test(owner) || !/^[A-Za-z0-9_.-]+$/.test(repo)) {
    return null;
  }
  return { owner, repo };
}

export function inferWorkspaceLanguage(filePath: string): WorkspaceFile['language'] {
  const lower = filePath.toLowerCase();
  if (lower.endsWith('.rs')) return 'rust';
  if (lower.endsWith('.md') || lower.endsWith('.mdx') || lower.endsWith('.txt')) return 'markdown';
  if (lower.endsWith('.json') || lower.endsWith('.jsonl')) return 'json';
  return 'typescript';
}

const SKIP_BINARY_EXT_RE =
  /\.(png|jpe?g|gif|webp|ico|svg|wasm|bin|gz|zip|tar|xz|bz2|pdf|safetensors|gguf|uor-lut|uor-r4|mp4|mp3|wav|woff2?|ttf|otf|eot|pyc|so|dylib|dll|exe|o|a|rmeta|rlib)$/i;
const SKIP_DIR_RE =
  /(?:^|\/)(?:node_modules|dist|build|target|\.git|vendor|__pycache__|\.next)\//i;

function scoreRepoTreePath(p: string): number {
  const lower = p.toLowerCase();
  if (lower === 'readme.md') return 0;
  if (lower === 'package.json' || lower === 'cargo.toml') return 1;
  if (lower.startsWith('src/') || lower.startsWith('docs/')) return 2;
  if (/\.(ts|tsx|rs|py|cu|cuh|md|json|toml|sh)$/i.test(lower)) return 3;
  return 4;
}

export interface PublicGitHubSummaryResult {
  ok: boolean;
  repo: string;
  description: string;
  stars?: number;
  language?: string;
  readmeExcerpt?: string;
  files: WorkspaceFile[];
  summary: string;
  error?: string;
}

export async function fetchPublicGitHubRepoSummary(
  repoSpec: string
): Promise<PublicGitHubSummaryResult> {
  const slug = parseGitHubRepoSlug(repoSpec);
  if (!slug) {
    return {
      ok: false,
      repo: repoSpec,
      description: '',
      files: [],
      summary: 'Invalid repository slug. Use owner/repo (for example: casey-allard/R4).',
      error: 'Invalid repository slug. Use owner/repo.',
    };
  }
  const full = `${slug.owner}/${slug.repo}`;
  try {
    const repoResp = await fetch(`https://api.github.com/repos/${slug.owner}/${slug.repo}`, {
      headers: { Accept: 'application/vnd.github+json' },
    });
    if (!repoResp.ok) {
      const msg =
        repoResp.status === 404
          ? `Repository ${full} not found or private (GitHub public API requires public access in static mode).`
          : `GitHub API returned HTTP ${repoResp.status}.`;
      return { ok: false, repo: full, description: '', files: [], summary: msg, error: msg };
    }
    const meta = (await repoResp.json()) as {
      description?: string | null;
      stargazers_count?: number;
      language?: string | null;
      default_branch?: string;
    };
    let readmeExcerpt = '';
    try {
      const readmeResp = await fetch(
        `https://api.github.com/repos/${slug.owner}/${slug.repo}/readme`,
        { headers: { Accept: 'application/vnd.github.raw+json' } }
      );
      if (readmeResp.ok) {
        readmeExcerpt = (await readmeResp.text()).slice(0, 1200);
      }
    } catch {
      // Optional README
    }
    const description = meta.description ?? '';
    const language = meta.language ?? 'unknown';
    const stars = typeof meta.stargazers_count === 'number' ? meta.stargazers_count : 0;
    const summary = `${full} (${language}, ★${stars})\n${description}\n${readmeExcerpt}`.trim();
    return {
      ok: true,
      repo: full,
      description,
      stars,
      language,
      readmeExcerpt,
      files: [],
      summary,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'GitHub request failed.';
    return { ok: false, repo: full, description: '', files: [], summary: msg, error: msg };
  }
}

export async function fetchPublicGitHubRepoFiles(
  repoSpec: string,
  maxFiles = 20
): Promise<{
  ok: boolean;
  repo: string;
  branch?: string;
  files?: WorkspaceFile[];
  summary?: string;
  error?: string;
}> {
  const slug = parseGitHubRepoSlug(repoSpec);
  if (!slug) {
    return {
      ok: false,
      repo: repoSpec,
      error: 'Invalid repository slug. Use owner/repo (for example: casey-allard/R4).',
    };
  }
  const full = `${slug.owner}/${slug.repo}`;
  const limit = Math.max(1, Math.min(40, Math.floor(maxFiles) || 20));
  try {
    const metaResp = await fetch(`https://api.github.com/repos/${slug.owner}/${slug.repo}`, {
      headers: { Accept: 'application/vnd.github+json' },
    });
    if (!metaResp.ok) {
      return {
        ok: false,
        repo: full,
        error:
          metaResp.status === 404
            ? `Repository ${full} not found or private. Static GitHub Pages mode can import public repositories.`
            : `GitHub API returned HTTP ${metaResp.status}.`,
      };
    }
    const meta = (await metaResp.json()) as { default_branch?: string };
    const branch = meta.default_branch || 'main';

    const treeResp = await fetch(
      `https://api.github.com/repos/${slug.owner}/${slug.repo}/git/trees/${encodeURIComponent(branch)}?recursive=1`,
      { headers: { Accept: 'application/vnd.github+json' } }
    );
    if (!treeResp.ok) {
      return {
        ok: false,
        repo: full,
        branch,
        error: `Failed to read repository tree (HTTP ${treeResp.status}).`,
      };
    }
    const treeJson = (await treeResp.json()) as {
      tree?: Array<{ path?: string; type?: string; size?: number }>;
    };
    const candidates = (treeJson.tree ?? [])
      .filter(
        (entry) =>
          entry.type === 'blob' &&
          typeof entry.path === 'string' &&
          !SKIP_DIR_RE.test(entry.path) &&
          !SKIP_BINARY_EXT_RE.test(entry.path) &&
          (typeof entry.size !== 'number' || entry.size <= 120_000)
      )
      .sort((a, b) => {
        const scoreDiff = scoreRepoTreePath(a.path!) - scoreRepoTreePath(b.path!);
        return scoreDiff !== 0 ? scoreDiff : a.path!.localeCompare(b.path!);
      })
      .slice(0, limit);

    const files: WorkspaceFile[] = [];
    await Promise.all(
      candidates.map(async (entry) => {
        const p = entry.path!;
        const encodedPath = p.split('/').map(encodeURIComponent).join('/');
        const rawUrl = `https://raw.githubusercontent.com/${slug.owner}/${slug.repo}/${encodeURIComponent(branch)}/${encodedPath}`;
        try {
          const resp = await fetch(rawUrl);
          if (!resp.ok) return;
          const content = await resp.text();
          files.push({
            path: p,
            language: inferWorkspaceLanguage(p),
            content,
            modified: false,
          });
        } catch {
          // Skip individual file fetch failures
        }
      })
    );

    files.sort((a, b) => a.path.localeCompare(b.path));
    return {
      ok: true,
      repo: full,
      branch,
      files,
      summary: `Imported ${files.length} files from public repo ${full} (${branch}) directly into your browser workspace.`,
    };
  } catch (err) {
    return {
      ok: false,
      repo: full,
      error: err instanceof Error ? err.message : 'Failed to import GitHub repository.',
    };
  }
}
