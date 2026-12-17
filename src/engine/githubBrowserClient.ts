/**
 * githubBrowserClient.ts — Pure-browser CORS client for GitHub REST + Git Data APIs.
 *
 * Enables real authentication (Fine-Grained or classic PAT stored locally),
 * repository/branch browsing, full recursive tree pulling with base snapshot
 * tracking, git M/A/D diffing (excluding .scratch/), atomic Git Data API commits
 * & branch pushes, Pull Request creation, and Issue/PR operations directly from
 * static GitHub Pages with zero backend proxy.
 */

import type { GitHubAuthUser } from '../components/GitHubSettingsPanel';

export const GITHUB_API_BASE = 'https://api.github.com';
export const GITHUB_TOKEN_STORAGE_KEY = 'uor-r4-github-pat-v1';

export type FetchLike = typeof fetch;

export interface GitHubRepoSummary {
  fullName: string;
  private: boolean;
  defaultBranch: string;
  description: string;
  htmlUrl?: string;
  updatedAt?: string;
  permissions?: {
    push?: boolean;
    pull?: boolean;
    admin?: boolean;
  };
}

export interface GitHubBranchSummary {
  name: string;
  commitSha: string;
  protected: boolean;
}

export interface GitHubRepoSnapshot {
  repo: string;
  branch: string;
  baseCommitSha: string;
  baseTreeSha: string;
  files: Record<string, string>;
  pulledAt: string;
}

export interface GitFileChange {
  path: string;
  status: 'A' | 'M' | 'D';
}

export interface GitHubPullResult {
  repo: string;
  branch: string;
  baseCommitSha: string;
  baseTreeSha: string;
  files: Record<string, string>;
  skipped: Array<{ path: string; reason: string }>;
}

export interface GitHubPushResult {
  ok: boolean;
  repo: string;
  branch: string;
  createdBranch: boolean;
  commitSha: string;
  commitUrl: string;
  changedCount: number;
  changes: GitFileChange[];
}

export interface GitHubPullRequestResult {
  number: number;
  url: string;
  htmlUrl: string;
  title: string;
  state: string;
  head: string;
  base: string;
  draft: boolean;
}

export interface GitHubIssueSummary {
  number: number;
  title: string;
  state: string;
  htmlUrl: string;
  author: string;
  isPullRequest: boolean;
  createdAt: string;
  labels: string[];
  body: string;
}

const BINARY_EXT_RE =
  /\.(png|jpe?g|gif|webp|ico|bmp|tiff?|woff2?|ttf|otf|eot|pdf|zip|tar|gz|bz2|xz|7z|wasm|bin|exe|dll|so|dylib|uor-lut|safetensors|gguf|pt|pth|onnx|mp3|mp4|wav|ogg|mov|avi)$/i;

let sessionMemoryToken: string | null = null;

function hasLocalStorage(): boolean {
  try {
    return typeof globalThis !== 'undefined' && typeof globalThis.localStorage !== 'undefined';
  } catch {
    return false;
  }
}

export function loadStoredGitHubToken(): string | null {
  if (sessionMemoryToken && sessionMemoryToken.trim()) {
    return sessionMemoryToken.trim();
  }
  if (!hasLocalStorage()) return null;
  try {
    const raw = globalThis.localStorage.getItem(GITHUB_TOKEN_STORAGE_KEY);
    return raw && raw.trim() ? raw.trim() : null;
  } catch {
    return null;
  }
}

export function saveStoredGitHubToken(token: string, remember = true): void {
  const clean = token.trim();
  sessionMemoryToken = clean || null;
  if (!hasLocalStorage()) return;
  try {
    if (!clean || !remember) {
      globalThis.localStorage.removeItem(GITHUB_TOKEN_STORAGE_KEY);
    } else {
      globalThis.localStorage.setItem(GITHUB_TOKEN_STORAGE_KEY, clean);
    }
  } catch {
    // ignore storage quota errors
  }
}

export function clearStoredGitHubToken(): void {
  sessionMemoryToken = null;
  if (!hasLocalStorage()) return;
  try {
    globalThis.localStorage.removeItem(GITHUB_TOKEN_STORAGE_KEY);
  } catch {
    // ignore
  }
}

export function parseGitHubRepoSlug(input: string): { owner: string; repo: string; fullName: string } {
  const trimmed = String(input || '').trim();
  const strippedUrl = trimmed
    .replace(/^https?:\/\/github\.com\//i, '')
    .replace(/^git@github\.com:/i, '')
    .replace(/\.git$/i, '')
    .replace(/^\/+|\/+$/g, '');
  const parts = strippedUrl.split('/').filter(Boolean);
  if (parts.length < 2) {
    throw new Error(`Invalid GitHub repository "${input}". Expected "owner/repo".`);
  }
  const [owner, repo] = parts;
  if (!/^[A-Za-z0-9_.-]+$/.test(owner) || !/^[A-Za-z0-9_.-]+$/.test(repo)) {
    throw new Error(`Invalid GitHub repository characters in "${owner}/${repo}".`);
  }
  return { owner, repo, fullName: `${owner}/${repo}` };
}

export function normalizeRepoRelativePath(rawPath: string): string {
  let clean = String(rawPath || '').replace(/\\/g, '/').trim();
  clean = clean.replace(/^\/+/, '');
  if (clean.startsWith('workspace/')) {
    clean = clean.slice('workspace/'.length);
  }
  clean = clean.replace(/^\.\//, '');
  return clean;
}

export function isScratchOrIgnoredPath(rawPath: string): boolean {
  const rel = normalizeRepoRelativePath(rawPath);
  if (!rel) return true;
  if (
    rel === '.scratch' ||
    rel.startsWith('.scratch/') ||
    rel === '.git' ||
    rel.startsWith('.git/') ||
    rel === '.uor-trash' ||
    rel.startsWith('.uor-trash/')
  ) {
    return true;
  }
  return false;
}

export function decodeBase64Utf8(b64: string): string {
  const clean = b64.replace(/\s+/g, '');
  if (typeof globalThis.atob === 'function') {
    const bin = globalThis.atob(clean);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
    return new TextDecoder('utf-8', { fatal: false }).decode(bytes);
  }
  // Fallback for environments without global atob
  const Buf = (globalThis as { Buffer?: { from: (s: string, enc: string) => Uint8Array } }).Buffer;
  if (Buf) {
    return new TextDecoder('utf-8', { fatal: false }).decode(Buf.from(clean, 'base64'));
  }
  throw new Error('Base64 decoder unavailable in this runtime.');
}

async function githubRequest<T>(
  pathOrUrl: string,
  options: {
    method?: string;
    token?: string | null;
    body?: unknown;
    fetchImpl?: FetchLike;
  } = {},
): Promise<{ status: number; data: T }> {
  const fetchFn = options.fetchImpl ?? globalThis.fetch;
  const url = pathOrUrl.startsWith('http') ? pathOrUrl : `${GITHUB_API_BASE}${pathOrUrl}`;
  const headers: Record<string, string> = {
    Accept: 'application/vnd.github+json',
    'X-GitHub-Api-Version': '2022-11-28',
  };
  if (options.token && options.token.trim()) {
    headers.Authorization = `Bearer ${options.token.trim()}`;
  }
  if (options.body !== undefined) {
    headers['Content-Type'] = 'application/json';
  }
  const resp = await fetchFn(url, {
    method: options.method ?? 'GET',
    headers,
    body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
  });

  const text = await resp.text();
  let parsed: unknown = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    parsed = { message: text };
  }

  if (!resp.ok) {
    const msg =
      (parsed && typeof parsed === 'object' && 'message' in parsed && typeof (parsed as { message?: unknown }).message === 'string'
        ? (parsed as { message: string }).message
        : text) || `GitHub HTTP ${resp.status}`;
    const err = new Error(`GitHub API ${resp.status}: ${msg}`) as Error & { status?: number };
    err.status = resp.status;
    throw err;
  }

  return { status: resp.status, data: parsed as T };
}

export async function fetchGitHubUser(
  token: string,
  fetchImpl?: FetchLike,
): Promise<GitHubAuthUser> {
  const clean = token.trim();
  if (!clean) {
    throw new Error('GitHub token is empty.');
  }
  const { data } = await githubRequest<{
    login: string;
    name?: string | null;
    avatar_url?: string | null;
    email?: string | null;
  }>('/user', { token: clean, fetchImpl });

  return {
    login: data.login,
    name: data.name || data.login,
    avatarUrl: data.avatar_url || '',
    email: data.email || `${data.login}@users.noreply.github.com`,
  };
}

export async function listGitHubUserRepos(
  token: string,
  opts: { perPage?: number } = {},
  fetchImpl?: FetchLike,
): Promise<GitHubRepoSummary[]> {
  const perPage = Math.min(100, Math.max(1, opts.perPage ?? 60));
  const { data } = await githubRequest<
    Array<{
      full_name: string;
      private: boolean;
      default_branch: string;
      description?: string | null;
      html_url?: string;
      updated_at?: string;
      permissions?: { push?: boolean; pull?: boolean; admin?: boolean };
    }>
  >(`/user/repos?sort=updated&per_page=${perPage}&affiliation=owner,collaborator,organization_member`, {
    token,
    fetchImpl,
  });

  return (Array.isArray(data) ? data : []).map((r) => ({
    fullName: r.full_name,
    private: Boolean(r.private),
    defaultBranch: r.default_branch || 'main',
    description: r.description || '',
    htmlUrl: r.html_url,
    updatedAt: r.updated_at,
    permissions: r.permissions,
  }));
}

export async function listGitHubBranches(
  repo: string,
  token?: string | null,
  fetchImpl?: FetchLike,
): Promise<GitHubBranchSummary[]> {
  const { owner, repo: repoName } = parseGitHubRepoSlug(repo);
  const { data } = await githubRequest<
    Array<{
      name: string;
      protected?: boolean;
      commit?: { sha?: string };
    }>
  >(`/repos/${owner}/${repoName}/branches?per_page=100`, {
    token,
    fetchImpl,
  });

  return (Array.isArray(data) ? data : []).map((b) => ({
    name: b.name,
    commitSha: b.commit?.sha || '',
    protected: Boolean(b.protected),
  }));
}

async function runWithConcurrency<T, R>(
  items: T[],
  limit: number,
  worker: (item: T) => Promise<R>,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let cursor = 0;
  const runners = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (cursor < items.length) {
      const idx = cursor++;
      results[idx] = await worker(items[idx]);
    }
  });
  await Promise.all(runners);
  return results;
}

export async function pullGitHubRepoTree(
  opts: {
    repo: string;
    branch?: string;
    token?: string | null;
    maxFiles?: number;
    maxFileBytes?: number;
  },
  fetchImpl?: FetchLike,
): Promise<GitHubPullResult> {
  const { owner, repo: repoName, fullName } = parseGitHubRepoSlug(opts.repo);
  const maxFiles = opts.maxFiles ?? 220;
  const maxFileBytes = opts.maxFileBytes ?? 350_000;

  let branch = opts.branch?.trim() || '';
  if (!branch) {
    const meta = await githubRequest<{ default_branch?: string }>(
      `/repos/${owner}/${repoName}`,
      { token: opts.token, fetchImpl },
    );
    branch = meta.data.default_branch || 'main';
  }

  const encodedBranch = branch
    .split('/')
    .map((seg) => encodeURIComponent(seg))
    .join('/');
  const refRes = await githubRequest<{ object?: { sha?: string } }>(
    `/repos/${owner}/${repoName}/git/ref/heads/${encodedBranch}`,
    { token: opts.token, fetchImpl },
  );
  const baseCommitSha = refRes.data.object?.sha || '';
  if (!baseCommitSha) {
    throw new Error(`Could not resolve commit SHA for ${fullName}@${branch}.`);
  }

  const commitRes = await githubRequest<{ tree?: { sha?: string } }>(
    `/repos/${owner}/${repoName}/git/commits/${baseCommitSha}`,
    { token: opts.token, fetchImpl },
  );
  const baseTreeSha = commitRes.data.tree?.sha || '';
  if (!baseTreeSha) {
    throw new Error(`Could not resolve tree SHA for ${fullName}@${branch}.`);
  }

  const treeRes = await githubRequest<{
    truncated?: boolean;
    tree?: Array<{ path: string; type: string; sha: string; size?: number }>;
  }>(`/repos/${owner}/${repoName}/git/trees/${baseTreeSha}?recursive=1`, {
    token: opts.token,
    fetchImpl,
  });

  const blobs = (treeRes.data.tree || []).filter((n) => n.type === 'blob');
  const skipped: Array<{ path: string; reason: string }> = [];
  const eligible: Array<{ path: string; sha: string }> = [];

  for (const node of blobs) {
    const cleanPath = normalizeRepoRelativePath(node.path);
    if (!cleanPath || isScratchOrIgnoredPath(cleanPath)) {
      continue;
    }
    if (BINARY_EXT_RE.test(cleanPath)) {
      skipped.push({ path: cleanPath, reason: 'binary asset' });
      continue;
    }
    if (typeof node.size === 'number' && node.size > maxFileBytes) {
      skipped.push({ path: cleanPath, reason: `size ${node.size} > ${maxFileBytes} bytes` });
      continue;
    }
    if (eligible.length >= maxFiles) {
      skipped.push({ path: cleanPath, reason: `exceeded maxFiles (${maxFiles})` });
      continue;
    }
    eligible.push({ path: cleanPath, sha: node.sha });
  }

  const files: Record<string, string> = {};
  await runWithConcurrency(eligible, 8, async (item) => {
    const blobRes = await githubRequest<{ content?: string; encoding?: string }>(
      `/repos/${owner}/${repoName}/git/blobs/${item.sha}`,
      { token: opts.token, fetchImpl },
    );
    if (blobRes.data.encoding === 'base64' && typeof blobRes.data.content === 'string') {
      files[item.path] = decodeBase64Utf8(blobRes.data.content);
    } else if (typeof blobRes.data.content === 'string') {
      files[item.path] = blobRes.data.content;
    }
  });

  return {
    repo: fullName,
    branch,
    baseCommitSha,
    baseTreeSha,
    files,
    skipped,
  };
}

export function computeGitWorkspaceStatus(
  baseFiles: Record<string, string>,
  currentFiles: Record<string, string>,
): GitFileChange[] {
  const baseMap = new Map<string, string>();
  const currMap = new Map<string, string>();

  for (const [k, v] of Object.entries(baseFiles || {})) {
    const norm = normalizeRepoRelativePath(k);
    if (!isScratchOrIgnoredPath(norm)) {
      baseMap.set(norm, v);
    }
  }
  for (const [k, v] of Object.entries(currentFiles || {})) {
    const norm = normalizeRepoRelativePath(k);
    if (!isScratchOrIgnoredPath(norm)) {
      currMap.set(norm, v);
    }
  }

  const changes: GitFileChange[] = [];
  for (const [path, content] of currMap.entries()) {
    if (!baseMap.has(path)) {
      changes.push({ path, status: 'A' });
    } else if (baseMap.get(path) !== content) {
      changes.push({ path, status: 'M' });
    }
  }
  for (const path of baseMap.keys()) {
    if (!currMap.has(path)) {
      changes.push({ path, status: 'D' });
    }
  }

  changes.sort((a, b) => a.path.localeCompare(b.path));
  return changes;
}

export async function commitAndPushToGitHub(
  opts: {
    repo: string;
    branch: string;
    baseBranch?: string;
    baseCommitSha?: string;
    baseFiles: Record<string, string>;
    currentFiles: Record<string, string>;
    message: string;
    token: string;
  },
  fetchImpl?: FetchLike,
): Promise<GitHubPushResult> {
  const token = opts.token.trim();
  if (!token) {
    throw new Error('GitHub token required to commit and push.');
  }
  const message = opts.message.trim();
  if (!message) {
    throw new Error('Commit message is required.');
  }

  const { owner, repo: repoName, fullName } = parseGitHubRepoSlug(opts.repo);
  const targetBranch = opts.branch.trim();
  if (!targetBranch) {
    throw new Error('Target branch is required.');
  }

  const changes = computeGitWorkspaceStatus(opts.baseFiles, opts.currentFiles);
  if (changes.length === 0) {
    throw new Error('Working tree clean (no modified, added, or deleted files outside .scratch/).');
  }

  // Normalized current file map so lookups match normalized change paths
  const currNorm = new Map<string, string>();
  for (const [k, v] of Object.entries(opts.currentFiles || {})) {
    const rel = normalizeRepoRelativePath(k);
    if (!isScratchOrIgnoredPath(rel)) {
      currNorm.set(rel, v);
    }
  }

  // Check if targetBranch already exists on GitHub
  let createdBranch = false;
  let parentCommitSha = '';
  const encodeBranch = (b: string) =>
    b
      .split('/')
      .map((s) => encodeURIComponent(s))
      .join('/');

  try {
    const refRes = await githubRequest<{ object?: { sha?: string } }>(
      `/repos/${owner}/${repoName}/git/ref/heads/${encodeBranch(targetBranch)}`,
      { token, fetchImpl },
    );
    parentCommitSha = refRes.data.object?.sha || '';
  } catch (err) {
    const status = (err as { status?: number }).status;
    if (status !== 404) throw err;
    createdBranch = true;
    const fallbackBranch = opts.baseBranch?.trim();
    if (opts.baseCommitSha?.trim()) {
      parentCommitSha = opts.baseCommitSha.trim();
    } else if (fallbackBranch) {
      const baseRef = await githubRequest<{ object?: { sha?: string } }>(
        `/repos/${owner}/${repoName}/git/ref/heads/${encodeBranch(fallbackBranch)}`,
        { token, fetchImpl },
      );
      parentCommitSha = baseRef.data.object?.sha || '';
    } else {
      const repoMeta = await githubRequest<{ default_branch?: string }>(
        `/repos/${owner}/${repoName}`,
        { token, fetchImpl },
      );
      const def = repoMeta.data.default_branch || 'main';
      const baseRef = await githubRequest<{ object?: { sha?: string } }>(
        `/repos/${owner}/${repoName}/git/ref/heads/${encodeBranch(def)}`,
        { token, fetchImpl },
      );
      parentCommitSha = baseRef.data.object?.sha || '';
    }
  }

  if (!parentCommitSha) {
    throw new Error(`Could not resolve parent commit SHA for ${fullName}@${targetBranch}.`);
  }

  const parentCommit = await githubRequest<{ tree?: { sha?: string } }>(
    `/repos/${owner}/${repoName}/git/commits/${parentCommitSha}`,
    { token, fetchImpl },
  );
  const baseTreeSha = parentCommit.data.tree?.sha;
  if (!baseTreeSha) {
    throw new Error(`Could not resolve base tree SHA for commit ${parentCommitSha}.`);
  }

  const upsertChanges = changes.filter((c) => c.status === 'A' || c.status === 'M');
  const treeEntries: Array<{
    path: string;
    mode: '100644';
    type: 'blob';
    sha: string | null;
  }> = [];

  const createdBlobs = await runWithConcurrency(upsertChanges, 6, async (ch) => {
    const content = currNorm.get(ch.path) ?? '';
    const blobRes = await githubRequest<{ sha: string }>(
      `/repos/${owner}/${repoName}/git/blobs`,
      {
        method: 'POST',
        token,
        body: { content, encoding: 'utf-8' },
        fetchImpl,
      },
    );
    return {
      path: ch.path,
      mode: '100644' as const,
      type: 'blob' as const,
      sha: blobRes.data.sha,
    };
  });

  treeEntries.push(...createdBlobs);
  for (const ch of changes) {
    if (ch.status === 'D') {
      treeEntries.push({
        path: ch.path,
        mode: '100644',
        type: 'blob',
        sha: null,
      });
    }
  }

  const newTree = await githubRequest<{ sha: string }>(
    `/repos/${owner}/${repoName}/git/trees`,
    {
      method: 'POST',
      token,
      body: {
        base_tree: baseTreeSha,
        tree: treeEntries,
      },
      fetchImpl,
    },
  );

  const newCommit = await githubRequest<{ sha: string; html_url?: string }>(
    `/repos/${owner}/${repoName}/git/commits`,
    {
      method: 'POST',
      token,
      body: {
        message,
        tree: newTree.data.sha,
        parents: [parentCommitSha],
      },
      fetchImpl,
    },
  );

  if (createdBranch) {
    await githubRequest(`/repos/${owner}/${repoName}/git/refs`, {
      method: 'POST',
      token,
      body: {
        ref: `refs/heads/${targetBranch}`,
        sha: newCommit.data.sha,
      },
      fetchImpl,
    });
  } else {
    await githubRequest(
      `/repos/${owner}/${repoName}/git/refs/heads/${encodeBranch(targetBranch)}`,
      {
        method: 'PATCH',
        token,
        body: {
          sha: newCommit.data.sha,
          force: false,
        },
        fetchImpl,
      },
    );
  }

  return {
    ok: true,
    repo: fullName,
    branch: targetBranch,
    createdBranch,
    commitSha: newCommit.data.sha,
    commitUrl: newCommit.data.html_url || `https://github.com/${fullName}/commit/${newCommit.data.sha}`,
    changedCount: changes.length,
    changes,
  };
}

export async function createGitHubPullRequest(
  opts: {
    repo: string;
    title: string;
    body?: string;
    head: string;
    base?: string;
    draft?: boolean;
    token: string;
  },
  fetchImpl?: FetchLike,
): Promise<GitHubPullRequestResult> {
  const token = opts.token.trim();
  if (!token) {
    throw new Error('GitHub token required to create a Pull Request.');
  }
  const { owner, repo: repoName } = parseGitHubRepoSlug(opts.repo);
  let base = opts.base?.trim() || '';
  if (!base) {
    const meta = await githubRequest<{ default_branch?: string }>(
      `/repos/${owner}/${repoName}`,
      { token, fetchImpl },
    );
    base = meta.data.default_branch || 'main';
  }
  const { data } = await githubRequest<{
    number: number;
    url: string;
    html_url: string;
    title: string;
    state: string;
    head?: { ref?: string };
    base?: { ref?: string };
    draft?: boolean;
  }>(`/repos/${owner}/${repoName}/pulls`, {
    method: 'POST',
    token,
    body: {
      title: opts.title.trim(),
      body: opts.body ?? '',
      head: opts.head.trim(),
      base,
      draft: Boolean(opts.draft),
    },
    fetchImpl,
  });

  return {
    number: data.number,
    url: data.url,
    htmlUrl: data.html_url,
    title: data.title,
    state: data.state,
    head: data.head?.ref || opts.head.trim(),
    base: data.base?.ref || base,
    draft: Boolean(data.draft),
  };
}

export async function listGitHubIssues(
  opts: { repo: string; state?: 'open' | 'closed' | 'all'; perPage?: number; token?: string | null },
  fetchImpl?: FetchLike,
): Promise<GitHubIssueSummary[]> {
  const { owner, repo: repoName } = parseGitHubRepoSlug(opts.repo);
  const state = opts.state ?? 'open';
  const perPage = Math.min(50, Math.max(1, opts.perPage ?? 20));
  const { data } = await githubRequest<
    Array<{
      number: number;
      title: string;
      state: string;
      html_url: string;
      user?: { login?: string };
      pull_request?: unknown;
      created_at: string;
      labels?: Array<{ name?: string } | string>;
      body?: string | null;
    }>
  >(`/repos/${owner}/${repoName}/issues?state=${state}&per_page=${perPage}`, {
    token: opts.token,
    fetchImpl,
  });

  return (Array.isArray(data) ? data : []).map((it) => ({
    number: it.number,
    title: it.title,
    state: it.state,
    htmlUrl: it.html_url,
    author: it.user?.login || 'unknown',
    isPullRequest: Boolean(it.pull_request),
    createdAt: it.created_at,
    labels: (it.labels || []).map((l) => (typeof l === 'string' ? l : l.name || '')).filter(Boolean),
    body: it.body || '',
  }));
}

export async function listGitHubPulls(
  opts: { repo: string; state?: 'open' | 'closed' | 'all'; perPage?: number; token?: string | null },
  fetchImpl?: FetchLike,
): Promise<GitHubIssueSummary[]> {
  const { owner, repo: repoName } = parseGitHubRepoSlug(opts.repo);
  const state = opts.state ?? 'open';
  const perPage = Math.min(50, Math.max(1, opts.perPage ?? 20));
  const { data } = await githubRequest<
    Array<{
      number: number;
      title: string;
      state: string;
      html_url: string;
      user?: { login?: string };
      created_at: string;
      labels?: Array<{ name?: string } | string>;
      body?: string | null;
    }>
  >(`/repos/${owner}/${repoName}/pulls?state=${state}&per_page=${perPage}`, {
    token: opts.token,
    fetchImpl,
  });

  return (Array.isArray(data) ? data : []).map((it) => ({
    number: it.number,
    title: it.title,
    state: it.state,
    htmlUrl: it.html_url,
    author: it.user?.login || 'unknown',
    isPullRequest: true,
    createdAt: it.created_at,
    labels: (it.labels || []).map((l) => (typeof l === 'string' ? l : l.name || '')).filter(Boolean),
    body: it.body || '',
  }));
}

export async function createGitHubIssue(
  opts: { repo: string; title: string; body?: string; labels?: string[]; token: string },
  fetchImpl?: FetchLike,
): Promise<GitHubIssueSummary> {
  const { owner, repo: repoName } = parseGitHubRepoSlug(opts.repo);
  const { data } = await githubRequest<{
    number: number;
    title: string;
    state: string;
    html_url: string;
    user?: { login?: string };
    created_at: string;
    labels?: Array<{ name?: string }>;
    body?: string | null;
  }>(`/repos/${owner}/${repoName}/issues`, {
    method: 'POST',
    token: opts.token,
    body: {
      title: opts.title.trim(),
      body: opts.body ?? '',
      labels: opts.labels,
    },
    fetchImpl,
  });

  return {
    number: data.number,
    title: data.title,
    state: data.state,
    htmlUrl: data.html_url,
    author: data.user?.login || 'unknown',
    isPullRequest: false,
    createdAt: data.created_at,
    labels: (data.labels || []).map((l) => l.name || '').filter(Boolean),
    body: data.body || '',
  };
}

export async function commentOnGitHubIssueOrPr(
  opts: { repo: string; issueNumber: number; body: string; token: string },
  fetchImpl?: FetchLike,
): Promise<{ id: number; htmlUrl: string; body: string }> {
  const { owner, repo: repoName } = parseGitHubRepoSlug(opts.repo);
  const { data } = await githubRequest<{ id: number; html_url: string; body: string }>(
    `/repos/${owner}/${repoName}/issues/${opts.issueNumber}/comments`,
    {
      method: 'POST',
      token: opts.token,
      body: { body: opts.body },
      fetchImpl,
    },
  );
  return {
    id: data.id,
    htmlUrl: data.html_url,
    body: data.body,
  };
}

export interface GitHubCreateBranchResult {
  ref: string;
  branch: string;
  commitSha: string;
}

export interface GitHubPullRequestSummary {
  number: number;
  title: string;
  state: string;
  merged: boolean;
  mergedAt?: string | null;
  htmlUrl: string;
  author: string;
  head: string;
  headSha?: string;
  base: string;
  draft: boolean;
  createdAt: string;
  updatedAt: string;
  mergeableState?: string;
}

export interface GitHubCheckRunSummary {
  readonly id: number;
  readonly name: string;
  readonly status: 'queued' | 'in_progress' | 'completed' | string;
  readonly conclusion: string | null;
  readonly htmlUrl?: string;
}

export interface GitHubCommitChecksSummary {
  readonly overall: 'success' | 'failure' | 'pending' | 'none';
  readonly total: number;
  readonly passed: number;
  readonly failed: number;
  readonly pending: number;
  readonly runs: readonly GitHubCheckRunSummary[];
}

export interface GitHubMergeResult {
  merged: boolean;
  sha: string;
  message: string;
}

function encodeBranchPath(branch: string): string {
  return branch
    .trim()
    .split('/')
    .map((s) => encodeURIComponent(s))
    .join('/');
}

/**
 * Create a new remote branch on GitHub from `fromBranch` (or repository default branch).
 */
export async function createGitHubBranch(
  opts: { repo: string; branch: string; fromBranch?: string; token: string },
  fetchImpl?: FetchLike,
): Promise<GitHubCreateBranchResult> {
  const token = opts.token.trim();
  if (!token) {
    throw new Error('GitHub token required to create a branch.');
  }
  const branch = opts.branch.trim().replace(/^refs\/heads\//, '');
  if (!branch) {
    throw new Error('Branch name is required.');
  }
  const { owner, repo: repoName } = parseGitHubRepoSlug(opts.repo);
  let baseBranch = opts.fromBranch?.trim() || '';
  if (!baseBranch) {
    const meta = await githubRequest<{ default_branch?: string }>(
      `/repos/${owner}/${repoName}`,
      { token, fetchImpl },
    );
    baseBranch = meta.data.default_branch || 'main';
  }
  const baseRef = await githubRequest<{ object?: { sha?: string } }>(
    `/repos/${owner}/${repoName}/git/ref/heads/${encodeBranchPath(baseBranch)}`,
    { token, fetchImpl },
  );
  const baseSha = baseRef.data.object?.sha;
  if (!baseSha) {
    throw new Error(`Could not resolve base branch "${baseBranch}" SHA.`);
  }
  const { data } = await githubRequest<{ ref: string; object?: { sha?: string } }>(
    `/repos/${owner}/${repoName}/git/refs`,
    {
      method: 'POST',
      token,
      body: {
        ref: `refs/heads/${branch}`,
        sha: baseSha,
      },
      fetchImpl,
    },
  );
  return {
    ref: data.ref || `refs/heads/${branch}`,
    branch,
    commitSha: data.object?.sha || baseSha,
  };
}

/**
 * List Pull Requests with head/base branch, author, draft, and mergeable metadata.
 */
export async function listGitHubPullRequestsDetailed(
  opts: { repo: string; state?: 'open' | 'closed' | 'all'; perPage?: number; token?: string | null },
  fetchImpl?: FetchLike,
): Promise<GitHubPullRequestSummary[]> {
  const { owner, repo: repoName } = parseGitHubRepoSlug(opts.repo);
  const state = opts.state ?? 'open';
  const perPage = Math.min(50, Math.max(1, opts.perPage ?? 20));
  const { data } = await githubRequest<
    Array<{
      number: number;
      title: string;
      state: string;
      merged?: boolean;
      merged_at?: string | null;
      html_url: string;
      user?: { login?: string };
      head?: { ref?: string; sha?: string };
      base?: { ref?: string };
      draft?: boolean;
      created_at: string;
      updated_at?: string;
      mergeable_state?: string;
    }>
  >(`/repos/${owner}/${repoName}/pulls?state=${state}&per_page=${perPage}`, {
    token: opts.token,
    fetchImpl,
  });

  return (Array.isArray(data) ? data : []).map((pr) => {
    const merged = Boolean(pr.merged || pr.merged_at);
    return {
      number: pr.number,
      title: pr.title,
      state: pr.state,
      merged,
      mergedAt: pr.merged_at ?? null,
      htmlUrl: pr.html_url,
      author: pr.user?.login || 'unknown',
      head: pr.head?.ref || '',
      headSha: pr.head?.sha,
      base: pr.base?.ref || '',
      draft: Boolean(pr.draft),
      createdAt: pr.created_at,
      updatedAt: pr.updated_at || pr.created_at,
      mergeableState: pr.mergeable_state,
    };
  });
}

/**
 * Merge a Pull Request directly via GitHub REST API (`squash`, `merge`, or `rebase`).
 */
export async function mergeGitHubPullRequest(
  opts: {
    repo: string;
    pullNumber: number;
    mergeMethod?: 'squash' | 'merge' | 'rebase';
    commitTitle?: string;
    commitMessage?: string;
    token: string;
  },
  fetchImpl?: FetchLike,
): Promise<GitHubMergeResult> {
  const token = opts.token.trim();
  if (!token) {
    throw new Error('GitHub token required to merge a Pull Request.');
  }
  const { owner, repo: repoName } = parseGitHubRepoSlug(opts.repo);
  const pullNumber = Math.floor(Number(opts.pullNumber));
  if (!Number.isFinite(pullNumber) || pullNumber <= 0) {
    throw new Error(`Invalid pull request number: ${opts.pullNumber}`);
  }
  const { data } = await githubRequest<{ merged?: boolean; sha?: string; message?: string }>(
    `/repos/${owner}/${repoName}/pulls/${pullNumber}/merge`,
    {
      method: 'PUT',
      token,
      body: {
        merge_method: opts.mergeMethod ?? 'squash',
        ...(opts.commitTitle?.trim() ? { commit_title: opts.commitTitle.trim() } : {}),
        ...(opts.commitMessage?.trim() ? { commit_message: opts.commitMessage.trim() } : {}),
      },
      fetchImpl,
    },
  );
  return {
    merged: Boolean(data.merged),
    sha: data.sha || '',
    message: data.message || 'Pull Request merged.',
  };
}

/**
 * Fetches GitHub Actions check runs for a commit SHA or branch ref so PR review can show live CI status.
 */
export async function getGitHubCommitChecks(
  opts: { repo: string; ref: string; token?: string | null },
  fetchImpl?: FetchLike,
): Promise<GitHubCommitChecksSummary> {
  const cleanRef = opts.ref.trim();
  if (!cleanRef) {
    return { overall: 'none', total: 0, passed: 0, failed: 0, pending: 0, runs: [] };
  }
  const { owner, repo: repoName } = parseGitHubRepoSlug(opts.repo);
  const { data } = await githubRequest<{
    total_count?: number;
    check_runs?: Array<{
      id: number;
      name: string;
      status: string;
      conclusion: string | null;
      html_url?: string;
    }>;
  }>(`/repos/${owner}/${repoName}/commits/${encodeURIComponent(cleanRef)}/check-runs?per_page=30`, {
    token: opts.token,
    fetchImpl,
  });

  const rawRuns = Array.isArray(data?.check_runs) ? data.check_runs : [];
  const runs: GitHubCheckRunSummary[] = rawRuns.map((r) => ({
    id: r.id,
    name: r.name,
    status: r.status,
    conclusion: r.conclusion,
    htmlUrl: r.html_url,
  }));

  let passed = 0;
  let failed = 0;
  let pending = 0;
  for (const run of runs) {
    if (run.status !== 'completed') {
      pending++;
    } else if (
      run.conclusion === 'success' ||
      run.conclusion === 'neutral' ||
      run.conclusion === 'skipped'
    ) {
      passed++;
    } else {
      failed++;
    }
  }

  const overall: GitHubCommitChecksSummary['overall'] =
    runs.length === 0
      ? 'none'
      : failed > 0
        ? 'failure'
        : pending > 0
          ? 'pending'
          : 'success';

  return {
    overall,
    total: runs.length,
    passed,
    failed,
    pending,
    runs,
  };
}

export const GITHUB_OAUTH_CONFIG_KEY = 'uor-r4-github-oauth-cfg-v1';
export const GITHUB_OAUTH_PKCE_STATE_KEY = 'uor-r4-github-pkce-state-v1';

export interface GitHubOAuthClientConfig {
  clientId: string;
  exchangeUrl: string;
}

export function loadGitHubOAuthConfig(): GitHubOAuthClientConfig {
  if (!hasLocalStorage()) return { clientId: '', exchangeUrl: '' };
  try {
    const raw = globalThis.localStorage.getItem(GITHUB_OAUTH_CONFIG_KEY);
    if (!raw) return { clientId: '', exchangeUrl: '' };
    const parsed = JSON.parse(raw) as Partial<GitHubOAuthClientConfig>;
    return {
      clientId: typeof parsed.clientId === 'string' ? parsed.clientId : '',
      exchangeUrl: typeof parsed.exchangeUrl === 'string' ? parsed.exchangeUrl : '',
    };
  } catch {
    return { clientId: '', exchangeUrl: '' };
  }
}

export function saveGitHubOAuthConfig(cfg: GitHubOAuthClientConfig): void {
  if (!hasLocalStorage()) return;
  try {
    globalThis.localStorage.setItem(
      GITHUB_OAUTH_CONFIG_KEY,
      JSON.stringify({
        clientId: cfg.clientId.trim(),
        exchangeUrl: cfg.exchangeUrl.trim(),
      }),
    );
  } catch {
    // ignore storage errors
  }
}

function toBase64Url(bytes: Uint8Array): string {
  let binary = '';
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  const b64 =
    typeof globalThis.btoa === 'function'
      ? globalThis.btoa(binary)
      : (globalThis as { Buffer?: { from: (b: Uint8Array) => { toString: (e: string) => string } } }).Buffer?.from(bytes).toString('base64') ?? '';
  return b64.replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

export async function generatePkceVerifierAndChallenge(): Promise<{
  codeVerifier: string;
  codeChallenge: string;
  state: string;
}> {
  const randomBytes = new Uint8Array(32);
  const stateBytes = new Uint8Array(16);
  if (typeof globalThis.crypto !== 'undefined' && globalThis.crypto.getRandomValues) {
    globalThis.crypto.getRandomValues(randomBytes);
    globalThis.crypto.getRandomValues(stateBytes);
  } else {
    for (let i = 0; i < randomBytes.length; i++) randomBytes[i] = Math.floor(Math.random() * 256);
    for (let i = 0; i < stateBytes.length; i++) stateBytes[i] = Math.floor(Math.random() * 256);
  }
  const codeVerifier = toBase64Url(randomBytes);
  const state = toBase64Url(stateBytes);

  let codeChallenge = codeVerifier;
  if (typeof globalThis.crypto !== 'undefined' && globalThis.crypto.subtle) {
    const digest = await globalThis.crypto.subtle.digest(
      'SHA-256',
      new TextEncoder().encode(codeVerifier),
    );
    codeChallenge = toBase64Url(new Uint8Array(digest));
  }
  return { codeVerifier, codeChallenge, state };
}

export function buildGitHubOAuthAuthorizeUrl(opts: {
  clientId: string;
  redirectUri: string;
  state: string;
  codeChallenge: string;
  scope?: string;
}): string {
  const cleanClient = opts.clientId.trim();
  if (!cleanClient) {
    throw new Error('GitHub OAuth Client ID is required.');
  }
  const params = new URLSearchParams({
    client_id: cleanClient,
    redirect_uri: opts.redirectUri,
    scope: opts.scope ?? 'repo read:user user:email',
    state: opts.state,
    code_challenge: opts.codeChallenge,
    code_challenge_method: 'S256',
  });
  return `https://github.com/login/oauth/authorize?${params.toString()}`;
}

export async function exchangeGitHubOAuthCode(
  opts: {
    exchangeUrl: string;
    code: string;
    codeVerifier: string;
    clientId: string;
    redirectUri: string;
  },
  fetchImpl?: FetchLike,
): Promise<{ accessToken: string; scope: string; tokenType: string }> {
  const cleanUrl = opts.exchangeUrl.trim();
  if (!cleanUrl) {
    throw new Error('OAuth token exchange URL is required for pure-browser OAuth login.');
  }
  const fetchFn = fetchImpl ?? globalThis.fetch;
  const resp = await fetchFn(cleanUrl, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      code: opts.code,
      code_verifier: opts.codeVerifier,
      client_id: opts.clientId.trim(),
      redirect_uri: opts.redirectUri,
    }),
  });
  const payload = (await resp.json().catch(() => ({}))) as {
    access_token?: string;
    scope?: string;
    token_type?: string;
    error?: string;
    error_description?: string;
  };
  if (!resp.ok || !payload.access_token) {
    throw new Error(
      payload.error_description ||
        payload.error ||
        `OAuth exchange failed (HTTP ${resp.status}).`,
    );
  }
  return {
    accessToken: payload.access_token,
    scope: payload.scope || '',
    tokenType: payload.token_type || 'bearer',
  };
}

export const GITHUB_OAUTH_CLOUDFLARE_WORKER_SNIPPET = `// Free Cloudflare Worker CORS OAuth/PKCE exchange for UOR-R4 Studio
// Secrets: npx wrangler secret put GITHUB_CLIENT_SECRET
export default {
  async fetch(req, env) {
    const cors = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type',
    };
    if (req.method === 'OPTIONS') return new Response(null, { headers: cors });
    const { code, code_verifier, client_id, redirect_uri } = await req.json();
    const res = await fetch('https://github.com/login/oauth/access_token', {
      method: 'POST',
      headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
      body: JSON.stringify({
        client_id,
        client_secret: env.GITHUB_CLIENT_SECRET,
        code,
        code_verifier,
        redirect_uri,
      }),
    });
    return new Response(await res.text(), {
      status: res.status,
      headers: { ...cors, 'Content-Type': 'application/json' },
    });
  },
};`;
