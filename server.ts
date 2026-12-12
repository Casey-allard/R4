import 'dotenv/config';
import express from 'express';
import cookieParser from 'cookie-parser';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { INITIAL_WORKSPACE_FILES } from './src/data/workspaceSeed.ts';
import { UorR4D11Runtime } from './src/engine/d11Runtime.ts';
import { SovereignUorR4Engine } from './src/engine/sovereignModel.ts';
import type { OtelUorTrace } from './src/engine/telemetry.ts';
import {
  buildResponsesApiPayload,
  createResponsesStreamFormatter,
  normalizeChatCompletionsRequest,
  normalizeResponsesApiRequest,
  shouldRouteToBrowserBridge,
  type NormalizedInferenceRequest,
  type UorAuditMetadata,
} from './src/engine/openaiResponsesApi.ts';
import {
  SESSION_COOKIE_NAME,
  STATE_COOKIE_NAME,
  consumeOAuthState,
  createOAuthState,
  deleteOAuthSession,
  getOAuthSession,
  getRedirectUri,
  isAllowedRequestOrigin,
  renderOAuthCallbackHtml,
  saveOAuthSession,
  setSessionActiveRepo,
} from './server/oauthHelpers.ts';
import {
  completeSandboxedInput,
  getMiniLinuxInfo,
  resetMiniLinuxSession,
  runSandboxedShell,
  safeResolveWorkspacePath,
  spawnSandboxedShell,
} from './server/terminalShell.ts';
import { attachPtyWebSocketServer } from './server/ptyTerminal.ts';

const execFileAsync = promisify(execFile);

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';
const WORKSPACE_ROOT = '/tmp/uor-r4-workspace';

// --- Sandboxed Local Linux Workspace Helpers ---

function ensureWorkspaceSeeded(): void {
  fs.mkdirSync(WORKSPACE_ROOT, { recursive: true });
  for (const file of INITIAL_WORKSPACE_FILES) {
    const abs = safeResolvePath(file.path);
    if (!fs.existsSync(abs)) {
      fs.mkdirSync(path.dirname(abs), { recursive: true });
      fs.writeFileSync(abs, file.content, 'utf8');
    }
  }
}

function safeResolvePath(relPath: string): string {
  const cleaned = String(relPath || '.').replace(/^\/+/, '');
  const resolved = path.resolve(WORKSPACE_ROOT, cleaned);
  if (resolved !== WORKSPACE_ROOT && !resolved.startsWith(WORKSPACE_ROOT + path.sep)) {
    throw new Error(`Path escapes Linux workspace sandbox: ${relPath}`);
  }
  return resolved;
}

function inferLanguage(filePath: string): 'typescript' | 'rust' | 'markdown' | 'json' {
  if (filePath.endsWith('.rs')) return 'rust';
  if (filePath.endsWith('.md')) return 'markdown';
  if (filePath.endsWith('.json')) return 'json';
  return 'typescript';
}

function isBinaryWorkspaceBuffer(buf: Buffer): boolean {
  const len = Math.min(buf.length, 4096);
  for (let i = 0; i < len; i++) {
    if (buf[i] === 0) return true;
  }
  return false;
}

function walkWorkspaceFiles(dir = WORKSPACE_ROOT): {
  path: string;
  language: 'typescript' | 'rust' | 'markdown' | 'json';
  content: string;
  sizeBytes: number;
}[] {
  const results: {
    path: string;
    language: 'typescript' | 'rust' | 'markdown' | 'json';
    content: string;
    sizeBytes: number;
  }[] = [];

  if (!fs.existsSync(dir)) return results;

  const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (entry.name === '.git' || entry.name === 'node_modules' || entry.name === '.linux') continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkWorkspaceFiles(full));
    } else if (entry.isFile()) {
      const stat = fs.statSync(full);
      if (stat.size > 256 * 1024) continue;
      const rawBuf = fs.readFileSync(full);
      if (isBinaryWorkspaceBuffer(rawBuf)) continue;
      const rel = path.relative(WORKSPACE_ROOT, full).replace(/\\/g, '/');
      results.push({
        path: rel,
        language: inferLanguage(rel),
        content: rawBuf.toString('utf8'),
        sizeBytes: stat.size,
      });
    }
  }
  return results;
}

async function runLinuxCommand(
  command: string,
  relCwd = '.',
  sessionId = 'pty-1'
): Promise<{ stdout: string; stderr: string; exitCode: number; cwd: string; sessionId?: string }> {
  ensureWorkspaceSeeded();
  return runSandboxedShell({
    workspaceRoot: WORKSPACE_ROOT,
    command,
    relCwd,
    sessionId,
    timeoutMs: 60000,
    maxBytes: 128 * 1024,
  });
}

async function startServer() {
  ensureWorkspaceSeeded();

  const app = express();
  // CRITICAL: Reverse proxy terminates TLS and forwards X-Forwarded-Proto: https.
  app.set('trust proxy', 1);
  app.use(express.json({ limit: '2mb' }));
  app.use(cookieParser());

  // --- GitHub OAuth 2.0 + Sandboxed Git Pull/Status/Push ---
  const GITHUB_AUTHORIZE_URL = 'https://github.com/login/oauth/authorize';
  const GITHUB_TOKEN_URL = 'https://github.com/login/oauth/access_token';
  const GITHUB_OAUTH_SCOPE = 'repo read:user';

  const SESSION_COOKIE_OPTIONS = {
    httpOnly: true,
    secure: true,
    sameSite: 'none' as const,
    path: '/',
  };

  const STATE_COOKIE_OPTIONS = {
    httpOnly: true,
    secure: true,
    sameSite: 'none' as const,
    path: '/auth/callback',
  };

  function getGitHubAuthEnv(accessToken: string, extra?: Record<string, string>): NodeJS.ProcessEnv {
    const basic = Buffer.from(`x-access-token:${accessToken}`, 'utf8').toString('base64');
    return {
      PATH: process.env['PATH'] ?? '/usr/local/bin:/usr/bin:/bin',
      HOME: WORKSPACE_ROOT,
      GIT_TERMINAL_PROMPT: '0',
      GIT_CONFIG_COUNT: '1',
      GIT_CONFIG_KEY_0: 'http.https://github.com/.extraheader',
      GIT_CONFIG_VALUE_0: `AUTHORIZATION: basic ${basic}`,
      ...extra,
    };
  }

  function sanitizeGitError(err: unknown): string {
    const raw =
      err && typeof err === 'object' && 'stderr' in err && typeof (err as { stderr?: unknown }).stderr === 'string'
        ? (err as { stderr: string }).stderr
        : err instanceof Error
          ? err.message
          : String(err);
    return raw
      .replace(/basic\s+[A-Za-z0-9+/=]+/gi, 'basic [REDACTED]')
      .replace(/gh[pousr]_[A-Za-z0-9_]+/g, '[REDACTED]')
      .trim()
      .slice(0, 400);
  }

  function validateGitHubSlug(raw: unknown): string | null {
    const clean = String(raw ?? '')
      .trim()
      .replace(/^https?:\/\/github\.com\//i, '')
      .replace(/\.git$/, '')
      .replace(/\/+$/, '');
    if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(clean)) return null;
    if (clean.includes('..')) return null;
    return clean;
  }

  function validateGitBranch(raw: unknown): string | null {
    const b = String(raw ?? '').trim();
    if (!b) return null;
    if (b.startsWith('-') || b.includes('..') || !/^[A-Za-z0-9._/-]{1,120}$/.test(b)) {
      return null;
    }
    return b;
  }

  // 1. Authorization URL + browser-bound CSRF state nonce cookie
  app.get('/api/auth/github/url', (_req, res) => {
    const clientId = process.env['GITHUB_CLIENT_ID'];
    const clientSecret = process.env['GITHUB_CLIENT_SECRET'];
    if (!clientId || !clientSecret) {
      res.status(400).json({
        error: 'GitHub OAuth is not configured yet. Add GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET in Settings > Secrets.',
        callbackUrl: getRedirectUri('/auth/callback'),
      });
      return;
    }

    const { state, nonce } = createOAuthState();
    res.cookie(STATE_COOKIE_NAME, nonce, {
      ...STATE_COOKIE_OPTIONS,
      maxAge: 10 * 60 * 1000,
    });

    const params = new URLSearchParams({
      client_id: clientId,
      redirect_uri: getRedirectUri('/auth/callback'),
      scope: GITHUB_OAUTH_SCOPE,
      state,
    });
    res.json({ url: `${GITHUB_AUTHORIZE_URL}?${params.toString()}` });
  });

  // 2. OAuth callback handler — register BOTH with and without trailing slash
  app.get(['/auth/callback', '/auth/callback/'], async (req, res) => {
    const error = typeof req.query['error'] === 'string' ? req.query['error'] : undefined;
    const code = typeof req.query['code'] === 'string' ? req.query['code'] : undefined;
    const state = typeof req.query['state'] === 'string' ? req.query['state'] : undefined;
    const stateNonce = req.cookies?.[STATE_COOKIE_NAME] as string | undefined;

    res.clearCookie(STATE_COOKIE_NAME, STATE_COOKIE_OPTIONS);

    if (error || !code || !consumeOAuthState(state, stateNonce)) {
      res
        .status(400)
        .type('html')
        .send(renderOAuthCallbackHtml(false, error || 'Invalid or expired OAuth state'));
      return;
    }

    try {
      const tokenResp = await fetch(GITHUB_TOKEN_URL, {
        method: 'POST',
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/x-www-form-urlencoded',
          'User-Agent': 'UOR-R4-Sovereign-Studio/1.0',
        },
        body: new URLSearchParams({
          client_id: process.env['GITHUB_CLIENT_ID'] || '',
          client_secret: process.env['GITHUB_CLIENT_SECRET'] || '',
          code,
          redirect_uri: getRedirectUri('/auth/callback'),
        }),
        signal: AbortSignal.timeout(10000),
      });

      const tokenData = (await tokenResp.json()) as {
        access_token?: string;
        error?: string;
        error_description?: string;
      };
      if (!tokenResp.ok || !tokenData.access_token) {
        throw new Error(tokenData.error_description || tokenData.error || 'Token exchange failed');
      }

      const userResp = await fetch('https://api.github.com/user', {
        headers: {
          Accept: 'application/vnd.github+json',
          Authorization: `Bearer ${tokenData.access_token}`,
          'User-Agent': 'UOR-R4-Sovereign-Studio/1.0',
        },
        signal: AbortSignal.timeout(10000),
      });
      if (!userResp.ok) {
        throw new Error('Unable to load GitHub profile');
      }
      const rawUser = (await userResp.json()) as {
        login?: string;
        name?: string | null;
        avatar_url?: string;
        email?: string | null;
      };
      const login = rawUser.login || 'github-user';
      const userProfile = {
        login,
        name: rawUser.name || login,
        avatarUrl: rawUser.avatar_url || '',
        email: rawUser.email || `${login}@users.noreply.github.com`,
      };

      const sessionId = crypto.randomBytes(32).toString('hex');
      saveOAuthSession(sessionId, tokenData.access_token, userProfile);
      res.cookie(SESSION_COOKIE_NAME, sessionId, {
        ...SESSION_COOKIE_OPTIONS,
        maxAge: 7 * 24 * 60 * 60 * 1000,
      });
      res.type('html').send(renderOAuthCallbackHtml(true));
    } catch (err) {
      console.error('GitHub OAuth callback error:', sanitizeGitError(err));
      // Avoid 502/503/504 (AI Studio Nginx intercepts them)
      res
        .status(500)
        .type('html')
        .send(renderOAuthCallbackHtml(false, 'GitHub sign-in could not be completed'));
    }
  });

  // 3. Connection status (never returns raw access token)
  app.get('/api/auth/github/status', (req, res) => {
    const sid = req.cookies?.[SESSION_COOKIE_NAME] as string | undefined;
    const session = getOAuthSession(sid);
    const configured = Boolean(
      process.env['GITHUB_CLIENT_ID'] && process.env['GITHUB_CLIENT_SECRET']
    );
    res.json({
      configured,
      connected: Boolean(session),
      user: session?.user ?? null,
      activeRepo: session?.activeRepo ?? null,
      callbackUrl: getRedirectUri('/auth/callback'),
    });
  });

  // 4. Logout (CSRF-protected via exact Origin header check)
  app.post('/api/auth/github/logout', (req, res) => {
    if (!isAllowedRequestOrigin(req.headers.origin, req.headers.host, req.headers['x-forwarded-host'])) {
      res.status(403).json({ error: 'Forbidden origin' });
      return;
    }
    const sid = req.cookies?.[SESSION_COOKIE_NAME] as string | undefined;
    deleteOAuthSession(sid);
    res.clearCookie(SESSION_COOKIE_NAME, SESSION_COOKIE_OPTIONS);
    res.json({ ok: true });
  });

  // 5. List connected user's repositories
  app.get('/api/github/repos', async (req, res) => {
    const sid = req.cookies?.[SESSION_COOKIE_NAME] as string | undefined;
    const session = getOAuthSession(sid);
    if (!session) {
      res.status(401).json({ error: 'Connect GitHub first to list repositories.' });
      return;
    }
    try {
      const resp = await fetch(
        'https://api.github.com/user/repos?sort=updated&per_page=40&affiliation=owner,collaborator,organization_member',
        {
          headers: {
            Accept: 'application/vnd.github+json',
            Authorization: `Bearer ${session.accessToken}`,
            'User-Agent': 'UOR-R4-Sovereign-Studio/1.0',
          },
          signal: AbortSignal.timeout(10000),
        }
      );
      if (!resp.ok) {
        res.status(resp.status === 401 ? 401 : 400).json({
          error: `GitHub API returned HTTP ${resp.status}.`,
        });
        return;
      }
      const raw = (await resp.json()) as Array<{
        full_name?: string;
        name?: string;
        private?: boolean;
        default_branch?: string;
        description?: string | null;
        updated_at?: string;
      }>;
      const repos = raw
        .filter((r) => typeof r.full_name === 'string')
        .map((r) => ({
          fullName: r.full_name!,
          name: r.name || r.full_name!.split('/')[1] || 'repo',
          private: Boolean(r.private),
          defaultBranch: r.default_branch || 'main',
          description: r.description || '',
          updatedAt: r.updated_at || '',
        }));
      res.json({ ok: true, repos });
    } catch (err) {
      res.status(500).json({ error: sanitizeGitError(err) });
    }
  });

  // 6. Real Git Pull / Clone into local Linux workspace using ephemeral OAuth header
  app.post('/api/github/pull', async (req, res) => {
    if (!isAllowedRequestOrigin(req.headers.origin, req.headers.host, req.headers['x-forwarded-host'])) {
      res.status(403).json({ error: 'Forbidden origin' });
      return;
    }
    const sid = req.cookies?.[SESSION_COOKIE_NAME] as string | undefined;
    const session = getOAuthSession(sid);
    if (!session) {
      res.status(401).json({
        ok: false,
        error: 'GitHub is not connected. Open Settings > GitHub to sign in first.',
      });
      return;
    }

    const requestedRepo = validateGitHubSlug(req.body?.repo || session.activeRepo?.repo);
    if (!requestedRepo) {
      res.status(400).json({
        ok: false,
        error: 'Valid GitHub repository slug (owner/repo) is required.',
      });
      return;
    }
    const requestedBranch = req.body?.branch ? validateGitBranch(req.body.branch) : null;
    if (req.body?.branch && !requestedBranch) {
      res.status(400).json({ ok: false, error: 'Invalid git branch name.' });
      return;
    }

    try {
      const repoName = requestedRepo.split('/')[1].replace(/[^A-Za-z0-9_.-]/g, '_');
      const relDir = `repos/${repoName}`;
      const absDir = safeResolvePath(relDir);
      const gitUrl = `https://github.com/${requestedRepo}.git`;
      const env = getGitHubAuthEnv(session.accessToken);

      if (fs.existsSync(path.join(absDir, '.git'))) {
        if (requestedBranch) {
          await execFileAsync('git', ['fetch', 'origin', requestedBranch], {
            cwd: absDir,
            env,
            timeout: 30000,
            maxBuffer: 1024 * 1024,
          });
          await execFileAsync('git', ['checkout', requestedBranch], {
            cwd: absDir,
            env,
            timeout: 15000,
          }).catch(async () => {
            await execFileAsync('git', ['checkout', '-b', requestedBranch, `origin/${requestedBranch}`], {
              cwd: absDir,
              env,
              timeout: 15000,
            });
          });
          await execFileAsync('git', ['pull', '--ff-only', 'origin', requestedBranch], {
            cwd: absDir,
            env,
            timeout: 30000,
            maxBuffer: 1024 * 1024,
          });
        } else {
          await execFileAsync('git', ['pull', '--ff-only'], {
            cwd: absDir,
            env,
            timeout: 30000,
            maxBuffer: 1024 * 1024,
          });
        }
      } else {
        fs.rmSync(absDir, { recursive: true, force: true });
        fs.mkdirSync(path.dirname(absDir), { recursive: true });
        const cloneArgs = ['clone', '--depth', '50'];
        if (requestedBranch) {
          cloneArgs.push('--branch', requestedBranch);
        }
        cloneArgs.push(gitUrl, absDir);
        await execFileAsync('git', cloneArgs, {
          cwd: WORKSPACE_ROOT,
          env,
          timeout: 45000,
          maxBuffer: 2 * 1024 * 1024,
        });
      }

      const { stdout: branchOut } = await execFileAsync(
        'git',
        ['rev-parse', '--abbrev-ref', 'HEAD'],
        { cwd: absDir, env, timeout: 5000 }
      );
      const activeBranch = branchOut.trim() || requestedBranch || 'main';
      const activeRepo = {
        repo: requestedRepo,
        branch: activeBranch,
        dir: relDir,
        lastSyncedAt: new Date().toISOString(),
      };
      setSessionActiveRepo(sid, activeRepo);

      res.json({
        ok: true,
        ...activeRepo,
        files: walkWorkspaceFiles(),
        summary: `Pulled ${requestedRepo} (${activeBranch}) into ${relDir}/ in the local Linux workspace.`,
      });
    } catch (err) {
      res.status(400).json({
        ok: false,
        error: `Git pull failed: ${sanitizeGitError(err)}`,
      });
    }
  });

  // 7. Git Status for active linked repository
  app.get('/api/github/status', async (req, res) => {
    const sid = req.cookies?.[SESSION_COOKIE_NAME] as string | undefined;
    const session = getOAuthSession(sid);
    if (!session) {
      res.status(401).json({ ok: false, error: 'GitHub is not connected.' });
      return;
    }

    const relDir =
      typeof req.query['dir'] === 'string' && req.query['dir'].trim()
        ? req.query['dir'].trim()
        : session.activeRepo?.dir;
    if (!relDir) {
      res.json({
        ok: true,
        connected: true,
        repo: null,
        branch: null,
        dir: null,
        clean: true,
        changes: [],
        summary: 'GitHub is connected, but no repository has been pulled into the workspace yet.',
      });
      return;
    }

    try {
      const absDir = safeResolvePath(relDir);
      if (!fs.existsSync(path.join(absDir, '.git'))) {
        res.status(404).json({ ok: false, error: `No git repository found at ${relDir}.` });
        return;
      }
      const { stdout: branchOut } = await execFileAsync(
        'git',
        ['rev-parse', '--abbrev-ref', 'HEAD'],
        { cwd: absDir, timeout: 5000 }
      );
      const { stdout: statusOut } = await execFileAsync('git', ['status', '--porcelain'], {
        cwd: absDir,
        timeout: 5000,
      });
      const changes = statusOut
        .split('\n')
        .filter((line) => line.trim().length > 0)
        .map((line) => ({
          status: line.slice(0, 2).trim() || 'M',
          path: line.slice(3).trim(),
        }));
      const branch = branchOut.trim() || session.activeRepo?.branch || 'main';
      res.json({
        ok: true,
        connected: true,
        repo: session.activeRepo?.repo ?? relDir,
        branch,
        dir: relDir,
        clean: changes.length === 0,
        changes,
        summary:
          changes.length === 0
            ? `${session.activeRepo?.repo ?? relDir} (${branch}) has a clean working tree.`
            : `${session.activeRepo?.repo ?? relDir} (${branch}) has ${changes.length} pending change(s).`,
      });
    } catch (err) {
      res.status(400).json({ ok: false, error: sanitizeGitError(err) });
    }
  });

  // 8. Stage, Commit & Push local Linux workspace edits back to GitHub
  app.post('/api/github/push', async (req, res) => {
    if (!isAllowedRequestOrigin(req.headers.origin, req.headers.host, req.headers['x-forwarded-host'])) {
      res.status(403).json({ error: 'Forbidden origin' });
      return;
    }
    const sid = req.cookies?.[SESSION_COOKIE_NAME] as string | undefined;
    const session = getOAuthSession(sid);
    if (!session) {
      res.status(401).json({
        ok: false,
        error: 'GitHub is not connected. Open Settings > GitHub to sign in first.',
      });
      return;
    }

    const commitMsg = String(req.body?.message ?? '').trim().slice(0, 300);
    if (!commitMsg) {
      res.status(400).json({ ok: false, error: 'A commit message is required.' });
      return;
    }
    const relDir =
      typeof req.body?.dir === 'string' && req.body.dir.trim()
        ? req.body.dir.trim()
        : session.activeRepo?.dir;
    if (!relDir) {
      res.status(400).json({
        ok: false,
        error: 'No GitHub repository has been pulled into the workspace yet.',
      });
      return;
    }

    const requestedBranch = req.body?.branch ? validateGitBranch(req.body.branch) : null;
    if (req.body?.branch && !requestedBranch) {
      res.status(400).json({ ok: false, error: 'Invalid git branch name.' });
      return;
    }

    try {
      const absDir = safeResolvePath(relDir);
      if (!fs.existsSync(path.join(absDir, '.git'))) {
        res.status(404).json({ ok: false, error: `No git repository found at ${relDir}.` });
        return;
      }

      const env = getGitHubAuthEnv(session.accessToken, {
        GIT_AUTHOR_NAME: session.user.name || session.user.login,
        GIT_AUTHOR_EMAIL: session.user.email,
        GIT_COMMITTER_NAME: session.user.name || session.user.login,
        GIT_COMMITTER_EMAIL: session.user.email,
      });

      const { stdout: branchOut } = await execFileAsync(
        'git',
        ['rev-parse', '--abbrev-ref', 'HEAD'],
        { cwd: absDir, env, timeout: 5000 }
      );
      const targetBranch = requestedBranch || branchOut.trim() || session.activeRepo?.branch || 'main';

      await execFileAsync('git', ['add', '-A'], { cwd: absDir, env, timeout: 10000 });
      const { stdout: statusOut } = await execFileAsync('git', ['status', '--porcelain'], {
        cwd: absDir,
        env,
        timeout: 5000,
      });

      let committed = false;
      if (statusOut.trim().length > 0) {
        await execFileAsync('git', ['commit', '-m', commitMsg], {
          cwd: absDir,
          env,
          timeout: 15000,
        });
        committed = true;
      }

      await execFileAsync('git', ['push', 'origin', `HEAD:${targetBranch}`], {
        cwd: absDir,
        env,
        timeout: 45000,
        maxBuffer: 1024 * 1024,
      });

      const { stdout: hashOut } = await execFileAsync('git', ['rev-parse', '--short', 'HEAD'], {
        cwd: absDir,
        env,
        timeout: 5000,
      });
      const commitHash = hashOut.trim();
      const repoLabel = session.activeRepo?.repo ?? relDir;
      if (session.activeRepo) {
        setSessionActiveRepo(sid, {
          ...session.activeRepo,
          branch: targetBranch,
          lastSyncedAt: new Date().toISOString(),
        });
      }

      res.json({
        ok: true,
        repo: repoLabel,
        branch: targetBranch,
        commitHash,
        committed,
        summary: committed
          ? `Committed (${commitHash}) and pushed to ${repoLabel} (${targetBranch}).`
          : `Pushed existing HEAD (${commitHash}) to ${repoLabel} (${targetBranch}).`,
      });
    } catch (err) {
      res.status(400).json({
        ok: false,
        error: `Git push failed: ${sanitizeGitError(err)}`,
      });
    }
  });

  // --- UOR-R4 API Harness Runtime & Trace Ring Buffer ---
  const serverStartedAt = Date.now();
  const harnessRuntime = new UorR4D11Runtime();
  const harnessModel = new SovereignUorR4Engine(harnessRuntime);
  const MAX_SERVER_TRACES = 100;
  const serverTraces: Array<OtelUorTrace & { source: 'api' | 'studio'; model: string; createdAt: number }> = [];

  function recordServerTrace(
    trace: OtelUorTrace,
    source: 'api' | 'studio',
    modelName: string
  ): void {
    serverTraces.unshift({
      ...trace,
      source,
      model: modelName,
      createdAt: Date.now(),
    });
    if (serverTraces.length > MAX_SERVER_TRACES) {
      serverTraces.length = MAX_SERVER_TRACES;
    }
  }

  // UOR-R4 API harness is free and open for local & external tools (no auth, password, or key required).

  interface LoadedBrowserModelBridge {
    clientId: string;
    modelId: string;
    numPlanes: number;
    backend: string;
    res: express.Response;
    keepAlive: ReturnType<typeof setInterval>;
    connectedAt: number;
  }

  interface PendingBridgeJob {
    resolve: (val: { text: string; tokens: number; tokPerSec: number }) => void;
    reject: (err: Error) => void;
    onDelta?: (piece: string) => void;
    onHeartbeat?: () => void;
    timer: ReturnType<typeof setTimeout>;
    disconnectTimer?: ReturnType<typeof setTimeout>;
    lastActivityAt: number;
  }

  let activeBrowserBridge: LoadedBrowserModelBridge | null = null;
  const pendingBridgeJobs = new Map<string, PendingBridgeJob>();

  function refreshPendingJobActivity(job: PendingBridgeJob) {
    job.lastActivityAt = Date.now();
    if (job.disconnectTimer) {
      clearTimeout(job.disconnectTimer);
      job.disconnectTimer = undefined;
    }
    job.onHeartbeat?.();
  }

  function getHarnessModels() {
    const base = [
      {
        id: 'uor-r4-hopf-local',
        object: 'model',
        created: 1733600000,
        owned_by: 'uor-r4-studio',
        capabilities: {
          hopf_4d: true,
          zero_float_d11: true,
          zero_softmax_tsallis16: true,
          otel_uor_audit: true,
          streaming: true,
        },
      },
    ];
    if (activeBrowserBridge) {
      return [
        {
          id: activeBrowserBridge.modelId,
          object: 'model',
          created: Math.floor(activeBrowserBridge.connectedAt / 1000),
          owned_by: 'uor-r4-loaded',
          capabilities: {
            hopf_4d: true,
            live_loaded: true,
            zero_float_d11: true,
            zero_softmax_tsallis16: true,
            backend: activeBrowserBridge.backend,
            num_planes: activeBrowserBridge.numPlanes,
            streaming: true,
          },
        },
        ...base,
      ];
    }
    return base;
  }

  // Downloadable pure Rust + CUDA Gate 0 & Gate 1 workspace bundle
  app.get(['/api/gate1/bundle.tar.gz', '/api/gate0/bundle.tar.gz'], async (req, res) => {
    try {
      const nativeDir = path.resolve(process.cwd(), 'uor-r4-native');
      if (!fs.existsSync(nativeDir)) {
        res.status(404).json({ error: 'uor-r4-native workspace not found' });
        return;
      }
      for (const scriptName of ['run_gate0.sh', 'run_gate1.sh', 'run_gate2b.sh', 'run_gate2c.sh']) {
        const scriptPath = path.join(nativeDir, scriptName);
        if (fs.existsSync(scriptPath)) {
          try {
            fs.chmodSync(scriptPath, 0o755);
          } catch {
            // Ignore chmod errors on read-only fs
          }
        }
      }
      const { stdout } = await execFileAsync(
        'tar',
        [
          '-czf',
          '-',
          '-C',
          process.cwd(),
          '--sort=name',
          '--exclude=uor-r4-native/target',
          '--exclude=uor-r4-native/gate1-out',
          '--exclude=uor-r4-native/gate2b-out',
          '--exclude=uor-r4-native/gate2c-out',
          '--exclude=uor-r4-native/*.uor-lut',
          'uor-r4-native',
        ],
        {
          encoding: 'buffer',
          maxBuffer: 10 * 1024 * 1024,
          env: { ...process.env, GZIP: '-n' },
        }
      );
      const isGate1 = req.path.includes('gate1');
      const filename = isGate1 ? 'uor-r4-native-gate1.tar.gz' : 'uor-r4-native-gate0.tar.gz';
      const sha256 = crypto.createHash('sha256').update(stdout).digest('hex');
      res.setHeader('Content-Type', 'application/gzip');
      res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
      res.setHeader('X-Bundle-Sha256', sha256);
      res.setHeader('Cache-Control', 'no-store');
      res.send(stdout);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to build native tarball',
      });
    }
  });

  // Live SSE bridge connecting a browser-loaded .uor-r4 model (Qwen2.5 / Gemma-4) to /api/v1/chat/completions
  app.get('/api/v1/bridge/stream', (req, res) => {
    const rawModel = typeof req.query.model === 'string' ? req.query.model.trim() : '';
    if (!rawModel || !/^[A-Za-z0-9_.:/@-]{2,120}$/.test(rawModel)) {
      res.status(400).json({ error: { message: 'Valid model query parameter is required.' } });
      return;
    }
    const numPlanes = Number(req.query.planes) === 3 ? 3 : 1;
    const backend =
      typeof req.query.backend === 'string' && /^[A-Za-z0-9_-]{2,40}$/.test(req.query.backend)
        ? req.query.backend
        : 'wasm-popcnt-4x';

    if (activeBrowserBridge) {
      clearInterval(activeBrowserBridge.keepAlive);
      try {
        activeBrowserBridge.res.end();
      } catch {
        // Ignore
      }
      activeBrowserBridge = null;
    }

    const clientId = crypto.randomBytes(6).toString('hex');
    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();
    res.write(`event: ready\ndata: ${JSON.stringify({ clientId, modelId: rawModel })}\n\n`);

    const keepAlive = setInterval(() => {
      try {
        if (!res.writableEnded && !res.destroyed) {
          res.write(': ping\n\n');
        }
      } catch {
        clearInterval(keepAlive);
      }
    }, 10000);

    activeBrowserBridge = {
      clientId,
      modelId: rawModel,
      numPlanes,
      backend,
      res,
      keepAlive,
      connectedAt: Date.now(),
    };

    // Browser reconnected: cancel any pending disconnect grace timers on in-flight jobs
    for (const job of pendingBridgeJobs.values()) {
      if (job.disconnectTimer) {
        clearTimeout(job.disconnectTimer);
        job.disconnectTimer = undefined;
      }
    }

    req.on('close', () => {
      clearInterval(keepAlive);
      if (activeBrowserBridge?.clientId === clientId) {
        activeBrowserBridge = null;
        // Do NOT kill in-flight jobs immediately on an EventSource reconnect or proxy blink:
        // the browser Web Worker posts chunks/completion over separate HTTP POSTs.
        // Only abort if neither reconnect nor chunk/progress heartbeat arrives within 45s.
        for (const [jobId, job] of pendingBridgeJobs.entries()) {
          if (job.disconnectTimer) clearTimeout(job.disconnectTimer);
          job.disconnectTimer = setTimeout(() => {
            const current = pendingBridgeJobs.get(jobId);
            if (!current) return;
            const recentlyActive = Date.now() - current.lastActivityAt < 40000;
            if (activeBrowserBridge || recentlyActive) {
              current.disconnectTimer = undefined;
              return;
            }
            clearTimeout(current.timer);
            pendingBridgeJobs.delete(jobId);
            current.reject(new Error('Loaded browser model disconnected before completing the request.'));
          }, 45000);
        }
      }
    });
  });

  app.post('/api/v1/bridge/progress', (req, res) => {
    const body = req.body as { jobId?: unknown };
    if (typeof body.jobId !== 'string') {
      res.status(400).json({ ok: false });
      return;
    }
    const job = pendingBridgeJobs.get(body.jobId);
    if (job) {
      refreshPendingJobActivity(job);
    }
    res.json({ ok: true });
  });

  app.post('/api/v1/bridge/chunk', (req, res) => {
    const body = req.body as { jobId?: unknown; delta?: unknown };
    if (typeof body.jobId !== 'string' || typeof body.delta !== 'string') {
      res.status(400).json({ ok: false });
      return;
    }
    const job = pendingBridgeJobs.get(body.jobId);
    if (job) {
      refreshPendingJobActivity(job);
      if (job.onDelta) {
        job.onDelta(body.delta);
      }
    }
    res.json({ ok: true });
  });

  app.post('/api/v1/bridge/complete', (req, res) => {
    const body = req.body as {
      jobId?: unknown;
      text?: unknown;
      tokens?: unknown;
      tokPerSec?: unknown;
      error?: unknown;
    };
    if (typeof body.jobId !== 'string') {
      res.status(400).json({ ok: false });
      return;
    }
    const job = pendingBridgeJobs.get(body.jobId);
    if (!job) {
      res.json({ ok: false });
      return;
    }
    clearTimeout(job.timer);
    if (job.disconnectTimer) clearTimeout(job.disconnectTimer);
    pendingBridgeJobs.delete(body.jobId);
    if (typeof body.error === 'string' && body.error.trim().length > 0) {
      job.reject(new Error(body.error.trim()));
    } else {
      job.resolve({
        text: typeof body.text === 'string' ? body.text : '',
        tokens: typeof body.tokens === 'number' && Number.isFinite(body.tokens) ? body.tokens : 1,
        tokPerSec:
          typeof body.tokPerSec === 'number' && Number.isFinite(body.tokPerSec) ? body.tokPerSec : 0,
      });
    }
    res.json({ ok: true });
  });

  // Scoped CORS for the intentionally keyless OpenAI-compatible gateway routes only
  // (excludes /api/v1/bridge/*, /api/workspace/*, /api/linux/*, and /api/auth/*).
  const PUBLIC_OPENAI_V1_PATHS = new Set([
    '/api/v1/health',
    '/api/v1/models',
    '/api/v1/chat/completions',
    '/api/v1/responses',
    '/api/v1/traces',
  ]);

  app.use('/api/v1', (req, res, next) => {
    const cleanPath = (req.baseUrl + req.path).replace(/\/+$/, '');
    if (!PUBLIC_OPENAI_V1_PATHS.has(cleanPath)) {
      next();
      return;
    }
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization, X-Requested-With');
    res.setHeader(
      'Access-Control-Expose-Headers',
      'X-UOR-Trace-Id, X-UOR-Root-Kappa, X-UOR-Zero-Float'
    );
    if (req.method === 'OPTIONS') {
      res.status(204).end();
      return;
    }
    next();
  });

  app.get('/api/v1/health', (_req, res) => {
    res.json({
      ok: true,
      harness: 'uor-r4-studio',
      authRequired: false,
      loadedModel: activeBrowserBridge ? activeBrowserBridge.modelId : null,
      defaultModel: activeBrowserBridge ? activeBrowserBridge.modelId : 'uor-r4-hopf-local',
      tracesRecorded: serverTraces.length,
      uptimeSec: Math.round((Date.now() - serverStartedAt) / 1000),
      endpoints: [
        'GET /api/v1/health',
        'GET /api/v1/models',
        'POST /api/v1/chat/completions',
        'POST /api/v1/responses',
        'GET /api/v1/traces',
      ],
    });
  });

  app.get('/api/v1/models', (_req, res) => {
    res.json({
      object: 'list',
      data: getHarnessModels(),
    });
  });

  app.get('/api/v1/traces', (req, res) => {
    const rawLimit = Number(req.query.limit);
    const limit = Number.isFinite(rawLimit) ? Math.min(100, Math.max(1, Math.floor(rawLimit))) : 30;
    res.json({
      object: 'list',
      count: serverTraces.length,
      data: serverTraces.slice(0, limit),
    });
  });

  app.post('/api/v1/traces', (req, res) => {
    const body = req.body as {
      trace?: OtelUorTrace;
      model?: string;
    };
    const t = body?.trace;
    if (
      !t ||
      typeof t.traceId !== 'string' ||
      typeof t.rootKappa !== 'string' ||
      !Array.isArray(t.spans) ||
      t.spans.length > 32
    ) {
      res.status(400).json({ error: { message: 'Invalid UOR trace payload', type: 'invalid_request_error' } });
      return;
    }
    const modelName = typeof body.model === 'string' ? body.model.slice(0, 80) : 'uor-r4-hopf-local';
    if (!serverTraces.some((existing) => existing.traceId === t.traceId)) {
      recordServerTrace(t, 'studio', modelName);
    }
    res.json({ ok: true, count: serverTraces.length });
  });

  const executeExternalHarnessInference = async (
    normalized: NormalizedInferenceRequest,
    callbacks?: {
      onStartStream?: (resolvedModel: string) => void;
      onDelta?: (piece: string) => void;
      onHeartbeat?: () => void;
    }
  ): Promise<{
    modelId: string;
    text: string;
    promptTokens: number;
    completionTokens: number;
    trace: OtelUorTrace;
    audit: UorAuditMetadata;
  }> => {
    const useLoadedBrowserModel = shouldRouteToBrowserBridge(
      activeBrowserBridge?.modelId,
      normalized.requestedModel
    );

    if (
      useLoadedBrowserModel &&
      activeBrowserBridge &&
      !activeBrowserBridge.res.writableEnded &&
      !activeBrowserBridge.res.destroyed
    ) {
      const bridge = activeBrowserBridge;
      const jobId = `job-${crypto.randomBytes(8).toString('hex')}`;
      callbacks?.onStartStream?.(bridge.modelId);

      const result = await new Promise<{ text: string; tokens: number; tokPerSec: number }>(
        (resolve, reject) => {
          const timer = setTimeout(() => {
            const current = pendingBridgeJobs.get(jobId);
            if (current?.disconnectTimer) clearTimeout(current.disconnectTimer);
            pendingBridgeJobs.delete(jobId);
            reject(new Error('Loaded browser model timed out after 180 seconds.'));
          }, 180000);
          pendingBridgeJobs.set(jobId, {
            resolve,
            reject,
            onDelta: callbacks?.onDelta,
            onHeartbeat: callbacks?.onHeartbeat,
            timer,
            lastActivityAt: Date.now(),
          });
          try {
            bridge.res.write(
              `event: completion\ndata: ${JSON.stringify({
                jobId,
                messages: normalized.turns,
                maxTokens: normalized.maxTokens,
              })}\n\n`
            );
          } catch (writeErr) {
            clearTimeout(timer);
            pendingBridgeJobs.delete(jobId);
            reject(
              writeErr instanceof Error
                ? writeErr
                : new Error('Failed to dispatch job to loaded browser model.')
            );
          }
        }
      );

      const auditStep = harnessRuntime.runD11ForwardPass(result.text.slice(0, 256) || 'ok');
      const trace = auditStep.trace;
      recordServerTrace(trace, 'api', bridge.modelId);
      const promptTokens = Math.max(1, Math.ceil(normalized.lastUserPrompt.length / 4));
      const completionTokens = Math.max(1, result.tokens);

      return {
        modelId: bridge.modelId,
        text: result.text,
        promptTokens,
        completionTokens,
        trace,
        audit: {
          trace_id: trace.traceId,
          root_kappa: trace.rootKappa,
          duration_us: trace.totalDurationUs,
          cl06_frame: auditStep.cl06Frame,
          radial_shell: auditStep.lastHopfFrame.radialShell,
          zero_floats: true,
          zero_matmul: true,
          zero_softmax: true,
        },
      };
    }

    const fallbackModelId = normalized.requestedModel || 'uor-r4-hopf-local';
    const workspaceFiles = walkWorkspaceFiles().map((f) => ({
      path: f.path,
      language: f.language,
      content: f.content,
      modified: false,
    }));
    harnessRuntime.indexWorkspace(workspaceFiles);

    // Run deterministic UOR-R4 D11 integer engine (read-only sandbox; no shell exec from external API callers)
    const turn = await harnessModel.runSovereignTurn(
      normalized.lastUserPrompt,
      'ask',
      workspaceFiles[0],
      [],
      workspaceFiles,
      {
        allowOnlineTools: false,
        execLinux: async () => ({
          stdout: '',
          stderr: 'Shell execution is disabled for external /api/v1 API calls.',
          exitCode: 126,
          mode: 'browser-virtual-shell',
        }),
        webSearch: async () => ({
          ok: false,
          summary: 'Web search is disabled for external API callers.',
          sources: [],
        }),
        githubFetch: async (repo) => ({
          ok: false,
          repo,
          description: '',
          files: [],
          summary: 'GitHub fetch is disabled for external API callers.',
        }),
        runStudioAction: () => 'Studio UI actions are disabled for external API callers.',
      },
      {
        onPhase: () => {},
        onThoughtChunk: () => {},
        onToolStart: () => {},
        onToolResult: () => {},
        onTextChunk: () => {},
      }
    );

    const trace = turn.stepReport.trace;
    recordServerTrace(trace, 'api', fallbackModelId);
    const promptTokens = Math.max(1, Math.ceil(normalized.lastUserPrompt.length / 4));
    const completionTokens = Math.max(1, turn.tokensProcessed);

    callbacks?.onStartStream?.(fallbackModelId);
    if (callbacks?.onDelta) {
      const words = turn.reply.split(/(\s+)/).filter((w: string) => w.length > 0);
      for (let i = 0; i < words.length; i += 4) {
        callbacks.onDelta(words.slice(i, i + 4).join(''));
      }
    }

    return {
      modelId: fallbackModelId,
      text: turn.reply,
      promptTokens,
      completionTokens,
      trace,
      audit: {
        trace_id: trace.traceId,
        root_kappa: trace.rootKappa,
        duration_us: trace.totalDurationUs,
        cl06_frame: turn.stepReport.cl06Frame,
        radial_shell: turn.stepReport.lastHopfFrame.radialShell,
        zero_floats: true,
        zero_matmul: true,
        zero_softmax: true,
      },
    };
  };

  app.post('/api/v1/chat/completions', async (req, res) => {
    try {
      const parsed = normalizeChatCompletionsRequest(req.body);
      if (!parsed.ok) {
        res.status(400).json({
          error: { message: parsed.error, type: 'invalid_request_error' },
        });
        return;
      }

      const normalized = parsed.value;
      const completionId = `chatcmpl-uor-${crypto.randomBytes(8).toString('hex')}`;
      const created = Math.floor(Date.now() / 1000);
      let streamModel = activeBrowserBridge?.modelId || normalized.requestedModel || 'uor-r4-hopf-local';
      let sseKeepAlive: ReturnType<typeof setInterval> | null = null;

      try {
        const outcome = await executeExternalHarnessInference(
          normalized,
          normalized.wantStream
            ? {
                onStartStream: (resolvedModel) => {
                  streamModel = resolvedModel;
                  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
                  res.setHeader('Cache-Control', 'no-cache, no-transform');
                  res.setHeader('Connection', 'keep-alive');
                  res.setHeader('X-Accel-Buffering', 'no');
                  res.flushHeaders?.();
                  const roleChunk = {
                    id: completionId,
                    object: 'chat.completion.chunk',
                    created,
                    model: resolvedModel,
                    choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }],
                  };
                  res.write(`data: ${JSON.stringify(roleChunk)}\n\n`);
                  sseKeepAlive = setInterval(() => {
                    if (!res.writableEnded && !res.destroyed) {
                      res.write(': ping\n\n');
                    }
                  }, 10000);
                },
                onHeartbeat: () => {
                  if (!res.writableEnded && !res.destroyed && res.headersSent) {
                    res.write(': ping\n\n');
                  }
                },
                onDelta: (piece) => {
                  if (res.writableEnded) return;
                  const chunk = {
                    id: completionId,
                    object: 'chat.completion.chunk',
                    created,
                    model: streamModel,
                    choices: [{ index: 0, delta: { content: piece }, finish_reason: null }],
                  };
                  res.write(`data: ${JSON.stringify(chunk)}\n\n`);
                },
              }
            : undefined
        );

        if (sseKeepAlive) {
          clearInterval(sseKeepAlive);
          sseKeepAlive = null;
        }

        if (normalized.wantStream) {
          if (!res.writableEnded) {
            const doneChunk = {
              id: completionId,
              object: 'chat.completion.chunk',
              created,
              model: outcome.modelId,
              choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
              uor_audit: outcome.audit,
            };
            res.write(`data: ${JSON.stringify(doneChunk)}\n\n`);
            res.write('data: [DONE]\n\n');
            res.end();
          }
          return;
        }

        res.setHeader('X-UOR-Trace-Id', outcome.trace.traceId);
        res.setHeader('X-UOR-Root-Kappa', outcome.trace.rootKappa);
        res.setHeader('X-UOR-Zero-Float', 'true');
        res.json({
          id: completionId,
          object: 'chat.completion',
          created,
          model: outcome.modelId,
          choices: [
            {
              index: 0,
              message: {
                role: 'assistant',
                content: outcome.text,
              },
              finish_reason: 'stop',
            },
          ],
          usage: {
            prompt_tokens: outcome.promptTokens,
            completion_tokens: outcome.completionTokens,
            total_tokens: outcome.promptTokens + outcome.completionTokens,
          },
          uor_audit: outcome.audit,
        });
      } finally {
        if (sseKeepAlive) {
          clearInterval(sseKeepAlive);
          sseKeepAlive = null;
        }
      }
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Completion failed';
      if (res.headersSent) {
        if (!res.writableEnded) {
          res.write(`data: ${JSON.stringify({ error: { message, type: 'server_error' } })}\n\n`);
          res.write('data: [DONE]\n\n');
          res.end();
        }
        return;
      }
      res.status(500).json({
        error: { message, type: 'server_error' },
      });
    }
  });

  app.post('/api/v1/responses', async (req, res) => {
    try {
      const parsed = normalizeResponsesApiRequest(req.body);
      if (!parsed.ok) {
        res.status(400).json({
          error: { message: parsed.error, type: 'invalid_request_error' },
        });
        return;
      }

      const normalized = parsed.value;
      const responseId = `resp_uor_${crypto.randomBytes(8).toString('hex')}`;
      const messageId = `msg_uor_${crypto.randomBytes(8).toString('hex')}`;
      const createdAt = Math.floor(Date.now() / 1000);
      const streamState: {
        formatter: ReturnType<typeof createResponsesStreamFormatter> | null;
      } = { formatter: null };
      let sseKeepAlive: ReturnType<typeof setInterval> | null = null;

      try {
        const outcome = await executeExternalHarnessInference(
          normalized,
          normalized.wantStream
            ? {
                onStartStream: (resolvedModel) => {
                  const activeFormatter = createResponsesStreamFormatter({
                    responseId,
                    messageId,
                    createdAt,
                    model: resolvedModel,
                  });
                  streamState.formatter = activeFormatter;
                  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
                  res.setHeader('Cache-Control', 'no-cache, no-transform');
                  res.setHeader('Connection', 'keep-alive');
                  res.setHeader('X-Accel-Buffering', 'no');
                  res.flushHeaders?.();
                  for (const frame of activeFormatter.prelude) {
                    res.write(frame);
                  }
                  sseKeepAlive = setInterval(() => {
                    if (!res.writableEnded && !res.destroyed) {
                      res.write(': ping\n\n');
                    }
                  }, 10000);
                },
                onHeartbeat: () => {
                  if (!res.writableEnded && !res.destroyed && res.headersSent) {
                    res.write(': ping\n\n');
                  }
                },
                onDelta: (piece) => {
                  if (res.writableEnded || !streamState.formatter) return;
                  res.write(streamState.formatter.formatDelta(piece));
                },
              }
            : undefined
        );

        if (sseKeepAlive) {
          clearInterval(sseKeepAlive);
          sseKeepAlive = null;
        }

        const usage = {
          input_tokens: outcome.promptTokens,
          output_tokens: outcome.completionTokens,
          total_tokens: outcome.promptTokens + outcome.completionTokens,
        };

        if (normalized.wantStream) {
          if (!res.writableEnded && streamState.formatter) {
            const doneFrames = streamState.formatter.formatDone({
              fullText: outcome.text,
              usage,
              uorAudit: outcome.audit,
            });
            for (const frame of doneFrames) {
              res.write(frame);
            }
            res.end();
          }
          return;
        }

        res.setHeader('X-UOR-Trace-Id', outcome.trace.traceId);
        res.setHeader('X-UOR-Root-Kappa', outcome.trace.rootKappa);
        res.setHeader('X-UOR-Zero-Float', 'true');
        res.json(
          buildResponsesApiPayload({
            responseId,
            messageId,
            createdAt,
            model: outcome.modelId,
            status: 'completed',
            text: outcome.text,
            usage,
            uorAudit: outcome.audit,
          })
        );
      } finally {
        if (sseKeepAlive) {
          clearInterval(sseKeepAlive);
          sseKeepAlive = null;
        }
      }
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Response generation failed';
      if (res.headersSent) {
        if (!res.writableEnded) {
          res.write(
            `event: error\ndata: ${JSON.stringify({ type: 'error', error: { message, type: 'server_error' } })}\n\n`
          );
          res.end();
        }
        return;
      }
      res.status(500).json({
        error: { message, type: 'server_error' },
      });
    }
  });

  // --- Local Linux Workspace Sandbox API ---

  app.get('/api/workspace/files', (_req, res) => {
    try {
      ensureWorkspaceSeeded();
      res.json({ root: WORKSPACE_ROOT, files: walkWorkspaceFiles() });
    } catch (err: unknown) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list files' });
    }
  });

  app.post('/api/workspace/write', (req, res) => {
    try {
      const { path: relPath, content } = req.body as { path?: string; content?: string };
      if (!relPath || typeof content !== 'string') {
        res.status(400).json({ error: 'path and content are required' });
        return;
      }
      const abs = safeResolvePath(relPath);
      fs.mkdirSync(path.dirname(abs), { recursive: true });
      fs.writeFileSync(abs, content, 'utf8');
      res.json({ ok: true, path: relPath, files: walkWorkspaceFiles() });
    } catch (err: unknown) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Write failed' });
    }
  });

  app.post('/api/workspace/delete', (req, res) => {
    try {
      const { path: relPath } = req.body as { path?: string };
      if (!relPath || typeof relPath !== 'string') {
        res.status(400).json({ error: 'path is required' });
        return;
      }
      const abs = safeResolvePath(relPath);
      if (abs === WORKSPACE_ROOT) {
        res.status(400).json({ error: 'Cannot delete workspace root' });
        return;
      }
      if (!fs.existsSync(abs) || !fs.statSync(abs).isFile()) {
        res.status(404).json({ error: `File not found: ${relPath}` });
        return;
      }
      fs.unlinkSync(abs);
      res.json({ ok: true, path: relPath, files: walkWorkspaceFiles() });
    } catch (err: unknown) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Delete failed' });
    }
  });

  app.get('/api/linux/info', (_req, res) => {
    try {
      ensureWorkspaceSeeded();
      res.json(getMiniLinuxInfo(WORKSPACE_ROOT));
    } catch (err: unknown) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to read Linux info' });
    }
  });

  app.post('/api/linux/session/reset', (req, res) => {
    if (req.headers.origin && !isAllowedRequestOrigin(req.headers.origin, req.headers.host, req.headers['x-forwarded-host'])) {
      res.status(403).json({ error: 'Forbidden origin' });
      return;
    }
    try {
      ensureWorkspaceSeeded();
      const { sessionId } = req.body as { sessionId?: string };
      resetMiniLinuxSession(WORKSPACE_ROOT, typeof sessionId === 'string' ? sessionId : 'default');
      res.json({ ok: true });
    } catch (err: unknown) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Session reset failed' });
    }
  });

  app.post('/api/linux/exec', async (req, res) => {
    if (req.headers.origin && !isAllowedRequestOrigin(req.headers.origin, req.headers.host, req.headers['x-forwarded-host'])) {
      res.status(403).json({ error: 'Forbidden origin' });
      return;
    }
    try {
      const { command, cwd, sessionId } = req.body as {
        command?: string;
        cwd?: string;
        sessionId?: string;
      };
      if (!command || typeof command !== 'string') {
        res.status(400).json({ error: 'command is required' });
        return;
      }
      const result = await runLinuxCommand(
        command,
        cwd || '.',
        typeof sessionId === 'string' && sessionId.trim() ? sessionId : 'pty-1'
      );
      res.json(result);
    } catch (err: unknown) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Execution failed' });
    }
  });

  app.post('/api/linux/exec-stream', (req, res) => {
    if (req.headers.origin && !isAllowedRequestOrigin(req.headers.origin, req.headers.host, req.headers['x-forwarded-host'])) {
      res.status(403).json({ error: 'Forbidden origin' });
      return;
    }
    try {
      ensureWorkspaceSeeded();
      const {
        command,
        cwd: relCwd,
        sessionId,
      } = req.body as { command?: string; cwd?: string; sessionId?: string };
      if (!command || typeof command !== 'string') {
        res.status(400).json({ error: 'command is required' });
        return;
      }
      const cwd = safeResolveWorkspacePath(WORKSPACE_ROOT, relCwd || '.');
      if (!fs.existsSync(cwd)) {
        res.status(400).json({ error: `Working directory does not exist: ${relCwd || '.'}` });
        return;
      }

      res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
      res.setHeader('Cache-Control', 'no-cache, no-transform');
      res.setHeader('Connection', 'keep-alive');
      res.setHeader('X-Accel-Buffering', 'no');
      res.flushHeaders?.();

      const sendEvent = (event: string, data: Record<string, unknown>) => {
        if (!res.writableEnded) {
          res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
        }
      };

      const handle = spawnSandboxedShell(
        {
          workspaceRoot: WORKSPACE_ROOT,
          command,
          relCwd: relCwd || '.',
          sessionId: typeof sessionId === 'string' && sessionId.trim() ? sessionId : 'default',
          timeoutMs: 90000,
          maxBytes: 128 * 1024,
        },
        {
          onStdout: (chunk) => sendEvent('stdout', { chunk }),
          onStderr: (chunk) => sendEvent('stderr', { chunk }),
          onDone: ({ exitCode, cwd: nextCwd }) => {
            sendEvent('done', { exitCode, cwd: nextCwd });
            if (!res.writableEnded) {
              res.end();
            }
          },
        }
      );

      // CRITICAL: Listen on `res.on('close')` (NOT `req.on('close')`, which fires immediately
      // in Node 16+ once express.json() finishes reading the POST body) so we only kill the
      // child process if the client actually disconnects before the response finishes.
      res.on('close', () => {
        if (!res.writableEnded) {
          handle.cancel();
        }
      });
    } catch (err: unknown) {
      if (!res.headersSent) {
        res.status(400).json({ error: err instanceof Error ? err.message : 'Execution failed' });
      } else {
        res.end();
      }
    }
  });

  app.post('/api/linux/complete', (req, res) => {
    if (req.headers.origin && !isAllowedRequestOrigin(req.headers.origin, req.headers.host, req.headers['x-forwarded-host'])) {
      res.status(403).json({ error: 'Forbidden origin' });
      return;
    }
    try {
      ensureWorkspaceSeeded();
      const { line, cursorPos, cwd: relCwd } = req.body as {
        line?: string;
        cursorPos?: number;
        cwd?: string;
      };
      const result = completeSandboxedInput({
        workspaceRoot: WORKSPACE_ROOT,
        relCwd: typeof relCwd === 'string' && relCwd ? relCwd : '.',
        line: typeof line === 'string' ? line : '',
        cursorPos: typeof cursorPos === 'number' ? cursorPos : undefined,
      });
      res.json(result);
    } catch (err: unknown) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Completion failed' });
    }
  });

  // --- Optional Online-Only Utility Endpoints (Strictly Opt-In, Zero Cloud LLMs) ---

  app.post('/api/net/search', async (req, res) => {
    try {
      const { query } = req.body as { query?: string };
      const q = String(query ?? '').trim().slice(0, 300);
      if (!q) {
        res.status(400).json({ ok: false, summary: 'Search query is required', sources: [] });
        return;
      }

      const decodeHtml = (s: string): string =>
        s
          .replace(/<[^>]+>/g, ' ')
          .replace(/&quot;/g, '"')
          .replace(/&#x27;|&#39;/g, "'")
          .replace(/&amp;/g, '&')
          .replace(/&lt;/g, '<')
          .replace(/&gt;/g, '>')
          .replace(/\s+/g, ' ')
          .trim();

      const normalizeSafeHttpUrl = (rawHref: string): string | null => {
        try {
          let candidate = rawHref.trim();
          if (candidate.startsWith('//')) candidate = `https:${candidate}`;
          const parsed = new URL(candidate, 'https://duckduckgo.com');
          const uddg = parsed.searchParams.get('uddg');
          const target = uddg ? new URL(uddg) : parsed;
          if (target.protocol !== 'http:' && target.protocol !== 'https:') return null;
          return target.toString();
        } catch {
          return null;
        }
      };

      const sources: { title: string; url: string; snippet: string }[] = [];

      // 1. Live open-web search via DuckDuckGo HTML endpoint (public, no API key required)
      try {
        const ddgUrl = `https://html.duckduckgo.com/html/?q=${encodeURIComponent(q)}`;
        const ddgResp = await fetch(ddgUrl, {
          headers: {
            'User-Agent': 'Mozilla/5.0 (compatible; UOR-R4-Studio/1.0)',
            Accept: 'text/html,application/xhtml+xml',
          },
          signal: AbortSignal.timeout(7000),
        });
        if (ddgResp.ok) {
          const html = await ddgResp.text();
          const resultBlocks = html.split(/class="result\b[^>]*>/i).slice(1);
          for (const block of resultBlocks) {
            if (sources.length >= 5) break;
            const linkMatch = block.match(
              /class="result__a"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i
            );
            if (!linkMatch) continue;
            const safeUrl = normalizeSafeHttpUrl(linkMatch[1]);
            const title = decodeHtml(linkMatch[2]);
            if (!safeUrl || !title) continue;
            const snippetMatch = block.match(/class="result__snippet"[^>]*>([\s\S]*?)<\/(?:a|div)>/i);
            const snippet = snippetMatch ? decodeHtml(snippetMatch[1]) : '';
            sources.push({ title, url: safeUrl, snippet });
          }
        }
      } catch {
        // Fall through cleanly to Wikipedia backup if DDG is unreachable or rate-limited
      }

      // 2. Fallback / supplement via Wikipedia Search API if open-web returned no results
      if (sources.length === 0) {
        const wikiUrl = `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(q)}&srlimit=4&format=json`;
        const wikiResp = await fetch(wikiUrl, {
          headers: { 'User-Agent': 'UOR-R4-Sovereign-Studio/1.0' },
          signal: AbortSignal.timeout(7000),
        });
        if (wikiResp.ok) {
          const data = (await wikiResp.json()) as {
            query?: { search?: { title: string; snippet: string; pageid: number }[] };
          };
          for (const item of data.query?.search ?? []) {
            sources.push({
              title: item.title,
              url: `https://en.wikipedia.org/?curid=${item.pageid}`,
              snippet: decodeHtml(item.snippet),
            });
          }
        }
      }

      res.json({
        ok: sources.length > 0,
        summary:
          sources.length > 0
            ? `Found ${sources.length} live web sources for "${q}".`
            : `No live matches found for "${q}".`,
        sources,
      });
    } catch (err: unknown) {
      res.json({
        ok: false,
        summary: `Offline or network unreachable: ${err instanceof Error ? err.message : 'search failed'}`,
        sources: [],
      });
    }
  });

  app.post('/api/net/github', async (req, res) => {
    try {
      const { repo } = req.body as { repo?: string };
      const clean = String(repo ?? '').trim().replace(/^https?:\/\/github\.com\//i, '').replace(/\.git$/, '');
      if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(clean)) {
        res.status(400).json({
          ok: false,
          repo: clean,
          description: '',
          files: [],
          summary: 'Invalid GitHub repository format. Use owner/repo (e.g. UOR-Foundation/uor-r4).',
        });
        return;
      }

      const headers = {
        Accept: 'application/vnd.github+json',
        'User-Agent': 'UOR-R4-Sovereign-Studio/1.0',
      };

      const metaResp = await fetch(`https://api.github.com/repos/${clean}`, {
        headers,
        signal: AbortSignal.timeout(8000),
      });
      if (!metaResp.ok) {
        res.json({
          ok: false,
          repo: clean,
          description: '',
          files: [],
          summary: `GitHub returned HTTP ${metaResp.status} for ${clean}.`,
        });
        return;
      }

      const meta = (await metaResp.json()) as {
        full_name?: string;
        description?: string;
        stargazers_count?: number;
        language?: string;
        default_branch?: string;
      };

      const branch = meta.default_branch || 'main';
      const files: { path: string; content: string }[] = [];

      // Fetch README.md directly from raw.githubusercontent.com
      const readmeResp = await fetch(
        `https://raw.githubusercontent.com/${clean}/${encodeURIComponent(branch)}/README.md`,
        { headers: { 'User-Agent': 'UOR-R4-Sovereign-Studio/1.0' }, signal: AbortSignal.timeout(6000) }
      );
      if (readmeResp.ok) {
        const readmeText = await readmeResp.text();
        files.push({ path: 'README.md', content: readmeText.slice(0, 12000) });
      }

      // Fetch top-level repo contents summary
      const contentsResp = await fetch(`https://api.github.com/repos/${clean}/contents`, {
        headers,
        signal: AbortSignal.timeout(6000),
      });
      if (contentsResp.ok) {
        const items = (await contentsResp.json()) as { name: string; type: string; size?: number; download_url?: string }[];
        if (Array.isArray(items)) {
          const manifest = items
            .map((it) => `${it.type === 'dir' ? '[dir]' : '[file]'} ${it.name}${it.size ? ` (${it.size}B)` : ''}`)
            .join('\n');
          files.push({
            path: 'REPO_INDEX.md',
            content: `# ${meta.full_name ?? clean}\n\n${meta.description ?? ''}\n\nStars: ${meta.stargazers_count ?? 0} | Primary language: ${meta.language ?? 'unknown'}\n\n## Top-level structure\n${manifest}\n`,
          });
        }
      }

      res.json({
        ok: true,
        repo: meta.full_name ?? clean,
        description: meta.description ?? '',
        stars: meta.stargazers_count,
        language: meta.language,
        files,
        summary: `Connected github.com/${meta.full_name ?? clean} (${meta.language ?? 'multi'}, ★${meta.stargazers_count ?? 0}) — fetched ${files.length} files for sovereign browser indexing.`,
      });
    } catch (err: unknown) {
      res.json({
        ok: false,
        repo: String(req.body?.repo ?? ''),
        description: '',
        files: [],
        summary: `Offline or GitHub unreachable: ${err instanceof Error ? err.message : 'fetch failed'}`,
      });
    }
  });

  app.post('/api/net/github-clone', async (req, res) => {
    try {
      const { repo, maxFiles } = req.body as { repo?: string; maxFiles?: number };
      const clean = String(repo ?? '')
        .trim()
        .replace(/^https?:\/\/github\.com\//i, '')
        .replace(/\.git$/, '')
        .replace(/\/+$/, '');
      if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(clean)) {
        res.status(400).json({
          ok: false,
          repo: clean,
          downloaded: [],
          summary: 'Invalid GitHub repo format. Use owner/repo (e.g. Casey-allard/prime-router).',
        });
        return;
      }

      const sid = req.cookies?.[SESSION_COOKIE_NAME] as string | undefined;
      const oauthSession = getOAuthSession(sid);
      const headers: Record<string, string> = {
        Accept: 'application/vnd.github+json',
        'User-Agent': 'UOR-R4-Sovereign-Studio/1.0',
      };
      if (oauthSession?.accessToken) {
        headers['Authorization'] = `Bearer ${oauthSession.accessToken}`;
      }
      const metaResp = await fetch(`https://api.github.com/repos/${clean}`, {
        headers,
        signal: AbortSignal.timeout(8000),
      });
      if (!metaResp.ok) {
        res.json({
          ok: false,
          repo: clean,
          downloaded: [],
          summary: `GitHub returned HTTP ${metaResp.status} for ${clean}.`,
        });
        return;
      }
      const meta = (await metaResp.json()) as {
        full_name?: string;
        name?: string;
        default_branch?: string;
        description?: string;
      };
      const branch = meta.default_branch || 'main';
      const repoSlug = (meta.name || clean.split('/')[1] || 'repo').replace(/[^A-Za-z0-9_.-]/g, '_');
      const targetRoot = `repos/${repoSlug}`;

      const treeResp = await fetch(
        `https://api.github.com/repos/${clean}/git/trees/${encodeURIComponent(branch)}?recursive=1`,
        { headers, signal: AbortSignal.timeout(8000) }
      );
      if (!treeResp.ok) {
        res.json({
          ok: false,
          repo: clean,
          downloaded: [],
          summary: `Could not read git tree for ${clean} (HTTP ${treeResp.status}).`,
        });
        return;
      }

      const treeData = (await treeResp.json()) as {
        tree?: { path: string; type: string; size?: number }[];
      };
      const ALLOWED_EXT = /\.(md|txt|ts|tsx|js|jsx|py|rs|json|toml|yaml|yml|sh|css|html|c|h|cpp)$/i;
      const limit = Math.min(20, Math.max(1, Number(maxFiles) || 12));
      const candidates = (treeData.tree ?? [])
        .filter(
          (item) =>
            item.type === 'blob' &&
            typeof item.path === 'string' &&
            !item.path.includes('..') &&
            !item.path.startsWith('.') &&
            (item.size ?? 0) <= 65536 &&
            ALLOWED_EXT.test(item.path)
        )
        .sort((a, b) => {
          const aReadme = /readme/i.test(a.path) ? 0 : 1;
          const bReadme = /readme/i.test(b.path) ? 0 : 1;
          if (aReadme !== bReadme) return aReadme - bReadme;
          return a.path.split('/').length - b.path.split('/').length;
        })
        .slice(0, limit);

      const downloaded: string[] = [];
      for (const item of candidates) {
        try {
          const rawUrl = `https://raw.githubusercontent.com/${clean}/${encodeURIComponent(branch)}/${item.path
            .split('/')
            .map(encodeURIComponent)
            .join('/')}`;
          const fileResp = await fetch(rawUrl, {
            headers: { 'User-Agent': 'UOR-R4-Sovereign-Studio/1.0' },
            signal: AbortSignal.timeout(6000),
          });
          if (!fileResp.ok) continue;
          const text = await fileResp.text();
          const relPath = `${targetRoot}/${item.path}`;
          const abs = safeResolvePath(relPath);
          fs.mkdirSync(path.dirname(abs), { recursive: true });
          fs.writeFileSync(abs, text, 'utf8');
          downloaded.push(relPath);
        } catch {
          // Skip individual file fetch timeouts cleanly
        }
      }

      res.json({
        ok: downloaded.length > 0,
        repo: meta.full_name ?? clean,
        targetDir: targetRoot,
        downloaded,
        files: walkWorkspaceFiles(),
        summary:
          downloaded.length > 0
            ? `Cloned ${downloaded.length} files from github.com/${meta.full_name ?? clean} into ${targetRoot}/.`
            : `Connected ${clean} but found no eligible text source files under 64 KB.`,
      });
    } catch (err: unknown) {
      res.json({
        ok: false,
        repo: String(req.body?.repo ?? ''),
        downloaded: [],
        summary: `GitHub clone failed: ${err instanceof Error ? err.message : 'network unreachable'}`,
      });
    }
  });

  app.get('/api/scripts/train-uor-r4', (_req, res) => {
    try {
      const scriptPath = path.resolve(process.cwd(), 'scripts', 'train_uor_r4_gpu.py');
      if (!fs.existsSync(scriptPath)) {
        res.status(404).json({ error: 'Trainer script not found' });
        return;
      }
      const content = fs.readFileSync(scriptPath, 'utf8');
      res.setHeader('Content-Type', 'text/x-python; charset=utf-8');
      res.setHeader('Content-Disposition', 'attachment; filename="train_uor_r4_gpu.py"');
      res.send(content);
    } catch (err: unknown) {
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  // --- Mount Vite Dev Middleware or Static Production Build ---

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: process.env.DISABLE_HMR !== 'true',
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const httpServer = http.createServer(app);
  attachPtyWebSocketServer({
    server: httpServer,
    workspaceRoot: WORKSPACE_ROOT,
    ensureWorkspaceSeeded,
    isAllowedOrigin: isAllowedRequestOrigin,
  });

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`[UOR-R4 Sovereign Studio] Listening on http://0.0.0.0:${PORT} (Linux workspace: ${WORKSPACE_ROOT})`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start UOR-R4 Sovereign Studio server:', err);
  process.exit(1);
});
