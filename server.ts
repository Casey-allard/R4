import 'dotenv/config';
import express from 'express';
import cookieParser from 'cookie-parser';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { INITIAL_WORKSPACE_FILES } from './src/data/workspaceSeed.ts';
import { UorR4D11Runtime } from './src/engine/d11Runtime.ts';
import { SovereignUorR4Engine } from './src/engine/sovereignModel.ts';
import { createDeterministicUorlV9Package, UorlV9WasmRunner } from './src/engine/uorLutWasmEngine.ts';
import { generateNativeUorlReply, type NativeUorlLoadedSession } from './src/engine/nativeUorlChat.ts';
import { parseHfTokenizerJson, type SimpleHfBpeTokenizer } from './src/engine/uorLutLoader.ts';
import type { OtelUorTrace } from './src/engine/telemetry.ts';
import {
  buildResponsesApiPayload,
  createResponsesStreamFormatter,
  normalizeChatCompletionsRequest,
  normalizeResponsesApiRequest,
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
} from './server/oauthHelpers.ts';

const execFileAsync = promisify(execFile);

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

function inferLanguage(filePath: string): 'typescript' | 'rust' | 'markdown' | 'json' {
  if (filePath.endsWith('.rs')) return 'rust';
  if (filePath.endsWith('.md')) return 'markdown';
  if (filePath.endsWith('.json')) return 'json';
  return 'typescript';
}

async function startServer() {
  const app = express();
  // CRITICAL: Reverse proxy terminates TLS and forwards X-Forwarded-Proto: https.
  app.set('trust proxy', 1);
  app.use((_req, res, next) => {
    // Enable Cross-Origin Isolation so browsers grant SharedArrayBuffer for all-core WASM SIMD128.
    // `credentialless` matches public/coi-serviceworker.js and keeps third-party HuggingFace fetches working.
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'credentialless');
    next();
  });
  app.use(express.json({ limit: '2mb' }));
  app.use(cookieParser());

  // --- Lightweight OpenTelemetry HTTP & Host System Metrics ---
  const otelHttpCounters = {
    requestsTotal: 0,
    errorsTotal: 0,
    totalLatencyMs: 0,
  };

  app.use((req, res, next) => {
    // Count real application/inference API traffic without self-counting the OTel poller
    if (req.path.startsWith('/api/') && req.path !== '/api/otel/system') {
      const started = process.hrtime.bigint();
      res.on('finish', () => {
        const elapsedMs = Number(process.hrtime.bigint() - started) / 1e6;
        otelHttpCounters.requestsTotal += 1;
        otelHttpCounters.totalLatencyMs += elapsedMs;
        if (res.statusCode >= 400) {
          otelHttpCounters.errorsTotal += 1;
        }
      });
    }
    next();
  });

  type CpuTickSample = { idle: number; total: number };
  const sampleCpuTicks = (): CpuTickSample => {
    const cpus = os.cpus();
    let idle = 0;
    let total = 0;
    for (const c of cpus) {
      idle += c.times.idle;
      total += c.times.user + c.times.nice + c.times.sys + c.times.idle + c.times.irq;
    }
    return { idle, total };
  };
  let prevCpuTicks = sampleCpuTicks();
  let lastCpuUsagePct = 0;

  type NetSample = { rxBytes: number; txBytes: number; tsMs: number; available: boolean };
  const readProcNetBytes = (): NetSample => {
    const tsMs = Date.now();
    try {
      const raw = fs.readFileSync('/proc/net/dev', 'utf8');
      const lines = raw.split('\n').slice(2);
      let rxBytes = 0;
      let txBytes = 0;
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed || !trimmed.includes(':')) continue;
        const [ifaceRaw, rest] = trimmed.split(':');
        const iface = ifaceRaw.trim();
        if (iface === 'lo') continue;
        const cols = rest.trim().split(/\s+/);
        if (cols.length >= 9) {
          const rx = Number(cols[0]);
          const tx = Number(cols[8]);
          if (Number.isFinite(rx)) rxBytes += rx;
          if (Number.isFinite(tx)) txBytes += tx;
        }
      }
      return { rxBytes, txBytes, tsMs, available: true };
    } catch {
      return { rxBytes: 0, txBytes: 0, tsMs, available: false };
    }
  };
  let prevNetSample = readProcNetBytes();

  let cachedHostGpu: {
    checkedAt: number;
    data: {
      available: boolean;
      name: string | null;
      utilPct: number | null;
      memUsedMb: number | null;
      memTotalMb: number | null;
      tempC: number | null;
      powerW: number | null;
    };
  } = {
    checkedAt: 0,
    data: {
      available: false,
      name: null,
      utilPct: null,
      memUsedMb: null,
      memTotalMb: null,
      tempC: null,
      powerW: null,
    },
  };

  let nvidiaSmiUnavailable = false;
  const sampleHostGpu = async () => {
    const now = Date.now();
    if (nvidiaSmiUnavailable) return cachedHostGpu.data;
    if (now - cachedHostGpu.checkedAt < 4500) return cachedHostGpu.data;
    cachedHostGpu.checkedAt = now;
    try {
      const { stdout } = await execFileAsync(
        'nvidia-smi',
        [
          '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
          '--format=csv,noheader,nounits',
        ],
        { timeout: 1400 }
      );
      const firstLine = stdout.trim().split('\n')[0]?.trim();
      if (firstLine) {
        const parts = firstLine.split(',').map((s) => s.trim());
        const parseNum = (v?: string): number | null => {
          if (!v || v === '[N/A]' || v === 'N/A') return null;
          const n = Number(v);
          return Number.isFinite(n) ? n : null;
        };
        cachedHostGpu.data = {
          available: true,
          name: parts[0] || 'NVIDIA GPU',
          utilPct: parseNum(parts[1]),
          memUsedMb: parseNum(parts[2]),
          memTotalMb: parseNum(parts[3]),
          tempC: parseNum(parts[4]),
          powerW: parseNum(parts[5]),
        };
      }
    } catch (err: unknown) {
      const code = (err as { code?: string })?.code;
      if (code === 'ENOENT') {
        // Host has no nvidia-smi binary; don't re-spawn on every poll
        nvidiaSmiUnavailable = true;
      }
      cachedHostGpu.data = {
        available: false,
        name: null,
        utilPct: null,
        memUsedMb: null,
        memTotalMb: null,
        tempC: null,
        powerW: null,
      };
    }
    return cachedHostGpu.data;
  };

  // --- GitHub OAuth 2.0 (Pure HTTPS API, zero server-side shell/git subprocesses) ---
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

  // Server-side git pull/status/push subprocess routes are removed;
  // repositories are imported statelessly via /api/net/github-clone into browser IndexedDB VFS.

  // --- Server-Side Access Control (Closes public prompt log & open proxy routes) ---
  function timingSafeMatchesSecret(candidate: string, expected: string): boolean {
    const a = crypto.createHash('sha256').update(candidate, 'utf8').digest();
    const b = crypto.createHash('sha256').update(expected, 'utf8').digest();
    return crypto.timingSafeEqual(a, b);
  }

  function extractOriginFromRequest(req: express.Request): string | undefined {
    if (typeof req.headers.origin === 'string' && req.headers.origin.trim()) {
      return req.headers.origin.trim();
    }
    if (typeof req.headers.referer === 'string' && req.headers.referer.trim()) {
      try {
        return new URL(req.headers.referer).origin;
      } catch {
        return undefined;
      }
    }
    return undefined;
  }

  function isSameOriginBrowserRequest(req: express.Request): boolean {
    const studioHeader = req.headers['x-requested-with'];
    const secFetchSite = req.headers['sec-fetch-site'];
    if (studioHeader !== 'uor-r4-studio') return false;
    if (secFetchSite && secFetchSite !== 'same-origin') return false;

    const origin = extractOriginFromRequest(req);
    if (origin) {
      return isAllowedRequestOrigin(origin, req.headers.host, req.headers['x-forwarded-host']);
    }
    // Browsers omit Origin on same-origin GETs and may strip Referer inside iframes;
    // Sec-Fetch-Site is a forbidden Fetch Metadata header that cross-site scripts cannot forge.
    return secFetchSite === 'same-origin';
  }

  function isAuthorizedStudioRequest(req: express.Request): boolean {
    const configuredKey = (process.env['STUDIO_API_KEY'] || '').trim();
    const authHeader = typeof req.headers.authorization === 'string' ? req.headers.authorization.trim() : '';
    if (configuredKey) {
      if (authHeader.toLowerCase().startsWith('bearer ')) {
        const token = authHeader.slice(7).trim();
        if (token && timingSafeMatchesSecret(token, configuredKey)) {
          return true;
        }
      }
      // When STUDIO_API_KEY is configured, never allow unauthenticated header spoofing;
      // require either a valid Bearer token or an authenticated server-side OAuth session + same-origin check.
      const sid = req.cookies?.[SESSION_COOKIE_NAME] as string | undefined;
      if (sid && getOAuthSession(sid) && isSameOriginBrowserRequest(req)) {
        return true;
      }
      return false;
    }

    // Preview/local mode (no STUDIO_API_KEY set): require same-origin Studio UI browser headers
    return isSameOriginBrowserRequest(req);
  }

  function requireStudioAccess(req: express.Request, res: express.Response, next: express.NextFunction): void {
    if (!isAuthorizedStudioRequest(req)) {
      res.status(401).json({
        error: {
          message:
            'Authentication required. Set STUDIO_API_KEY in Settings > Secrets and pass Authorization: Bearer <STUDIO_API_KEY>, or call from the same-origin Studio UI.',
          type: 'authentication_error',
        },
      });
      return;
    }
    next();
  }

  // --- UOR-R4 API Harness Runtime & Redacted Trace Ring Buffer (NEVER logs raw user prompts) ---
  const serverStartedAt = Date.now();
  const harnessRuntime = new UorR4D11Runtime();
  const harnessModel = new SovereignUorR4Engine(harnessRuntime);

  // Boot native UORL v9 WASM SIMD128 reference package so /api/v1/chat/completions can serve real .uor-lut inference
  let nativeV9Session: NativeUorlLoadedSession | null = null;
  try {
    const pkg = createDeterministicUorlV9Package();
    const runner = new UorlV9WasmRunner(pkg.model);
    let tokenizer: SimpleHfBpeTokenizer | null = null;
    if (pkg.model.embeddedTokenizerJson) {
      try {
        tokenizer = parseHfTokenizerJson(pkg.model.embeddedTokenizerJson, pkg.model.header.vocabSize);
      } catch {
        tokenizer = null;
      }
    }
    nativeV9Session = {
      id: 'uor-r4-uorl-v9-untrained-ref',
      filename: 'uor-r4-v9-simd128-untrained-ref.uor-lut',
      version: pkg.model.header.version,
      fileBytes: pkg.bytes.byteLength,
      archSummary: 'Untrained Deterministic Reference · Nested S^3 Hopf + Cl+(0,6) + Kuramoto + Exact Sparsemax (WASM SIMD128)',
      trained: false,
      zeroSoftmax: true,
      wasmSimdEnabled: runner.wasm.simdEnabled,
      tokenizer,
      v9Model: pkg.model,
      v9Runner: runner,
    };
  } catch {
    nativeV9Session = null;
  }

  const MAX_SERVER_TRACES = 100;
  const serverTraces: Array<OtelUorTrace & { source: 'api' | 'studio'; model: string; createdAt: number }> = [];

  function sanitizeTraceForServer(trace: OtelUorTrace): OtelUorTrace {
    const traceId = String(trace.traceId || 'trace-unknown').slice(0, 80);
    return {
      traceId,
      createdAtIso: typeof trace.createdAtIso === 'string' ? trace.createdAtIso : new Date().toISOString(),
      promptSummary: '[redacted]',
      rootUorAddress: String(trace.rootUorAddress || 'uor://r4/redacted').slice(0, 120),
      rootKappa: String(trace.rootKappa || '0x0000').slice(0, 40),
      totalDurationUs: Math.max(0, Math.floor(Number(trace.totalDurationUs) || 0)),
      floatOps: Math.max(0, Math.floor(Number(trace.floatOps) || 0)),
      matmulOps: Math.max(0, Math.floor(Number(trace.matmulOps) || 0)),
      softmaxOps: Math.max(0, Math.floor(Number(trace.softmaxOps) || 0)),
      modelId: trace.modelId ? String(trace.modelId).slice(0, 80) : undefined,
      backend: trace.backend ? String(trace.backend).slice(0, 80) : undefined,
      spans: Array.isArray(trace.spans)
        ? trace.spans.slice(0, 16).map((s) => ({
            traceId,
            spanId: String(s.spanId || 'span').slice(0, 80),
            parentSpanId: s.parentSpanId ? String(s.parentSpanId).slice(0, 80) : null,
            name: String(s.name || 'span').slice(0, 80),
            stage: s.stage || 'root',
            uorAddress: String(s.uorAddress || 'uor://r4/redacted').slice(0, 120),
            kappaDigest: String(s.kappaDigest || '0x0000').slice(0, 40),
            startOffsetUs: Number(s.startOffsetUs) || 0,
            durationUs: Number(s.durationUs) || 0,
            status: s.status === 'DEGRADED' || s.status === 'ERROR' ? s.status : 'OK',
            attributes: s.attributes ?? {},
            events: [],
          }))
        : [],
    };
  }

  function recordServerTrace(
    trace: OtelUorTrace,
    source: 'api' | 'studio',
    modelName: string
  ): void {
    serverTraces.unshift({
      ...sanitizeTraceForServer(trace),
      source,
      model: modelName,
      createdAt: Date.now(),
    });
    if (serverTraces.length > MAX_SERVER_TRACES) {
      serverTraces.length = MAX_SERVER_TRACES;
    }
  }

  function getHarnessModels() {
    const models = [
      {
        id: 'uor-r4-hopf-local',
        object: 'model',
        created: 1733600000,
        owned_by: 'uor-r4-studio',
        trained: false,
        capabilities: {
          hopf_4d: true,
          d11_routing_kernel: true,
          otel_uor_audit: true,
          streaming: true,
        },
      },
    ];
    if (nativeV9Session) {
      models.push({
        id: nativeV9Session.id,
        object: 'model',
        created: 1733600000,
        owned_by: 'uor-r4-studio',
        trained: Boolean(nativeV9Session.trained),
        capabilities: {
          hopf_4d: true,
          d11_routing_kernel: false,
          otel_uor_audit: true,
          streaming: true,
        },
      });
    }
    return models;
  }

  // Downloadable pure Rust + CUDA Gate 0 & Gate 1 workspace bundle
  app.get(['/api/gate1/bundle.tar.gz', '/api/gate0/bundle.tar.gz'], async (req, res) => {
    try {
      const nativeDir = path.resolve(process.cwd(), 'uor-r4-native');
      if (!fs.existsSync(nativeDir)) {
        res.status(404).json({ error: 'uor-r4-native workspace not found' });
        return;
      }
      for (const scriptName of ['run_gate0.sh', 'run_gate1.sh', 'run_gate2b.sh', 'run_gate2c.sh', 'run_gate2d.sh', 'run_gate2e.sh', 'run_gate2f_v9.sh']) {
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
          '--exclude=uor-r4-native/gate2d-out',
          '--exclude=uor-r4-native/gate2e-out',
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

  // Strictly same-origin CORS (never wildcard '*') for authenticated /api/v1 endpoints.
  app.use('/api/v1', (req, res, next) => {
    const origin = typeof req.headers.origin === 'string' ? req.headers.origin : undefined;
    if (origin && isAllowedRequestOrigin(origin, req.headers.host, req.headers['x-forwarded-host'])) {
      res.setHeader('Access-Control-Allow-Origin', origin);
      res.setHeader('Vary', 'Origin');
      res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
      res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization, X-Requested-With');
      res.setHeader(
        'Access-Control-Expose-Headers',
        'X-UOR-Trace-Id, X-UOR-Root-Kappa, X-UOR-Zero-Float'
      );
    }
    if (req.method === 'OPTIONS') {
      res.status(204).end();
      return;
    }
    next();
  });

  app.get('/api/v1/health', (_req, res) => {
    const apiKeyConfigured = Boolean((process.env['STUDIO_API_KEY'] || '').trim());
    res.json({
      ok: true,
      harness: 'uor-r4-studio',
      authRequired: true,
      apiKeyConfigured,
      promptLoggingEnabled: false,
      loadedModel: nativeV9Session ? nativeV9Session.id : null,
      loadedModelTrained: Boolean(nativeV9Session?.trained),
      defaultModel: 'uor-r4-hopf-local',
      serverShellDisabled: true,
      tracesRecorded: serverTraces.length,
      uptimeSec: Math.round((Date.now() - serverStartedAt) / 1000),
      endpoints: [
        'GET /api/v1/health',
        'GET /api/v1/models (auth required)',
        'POST /api/v1/chat/completions (auth required)',
        'POST /api/v1/responses (auth required)',
        'GET /api/v1/traces (auth required · prompts redacted)',
        'GET /api/otel/system (auth required · host CPU/RAM/net/GPU)',
      ],
    });
  });

  app.get('/api/otel/system', requireStudioAccess, async (_req, res) => {
    const now = Date.now();
    const curCpu = sampleCpuTicks();
    const dTotal = curCpu.total - prevCpuTicks.total;
    const dIdle = curCpu.idle - prevCpuTicks.idle;
    if (dTotal > 0) {
      lastCpuUsagePct = Math.max(0, Math.min(100, ((dTotal - dIdle) / dTotal) * 100));
      prevCpuTicks = curCpu;
    }

    const cpus = os.cpus();
    const loadAvg = os.loadavg();
    const totalMem = os.totalmem();
    const freeMem = os.freemem();
    const usedMem = Math.max(0, totalMem - freeMem);
    const procMem = process.memoryUsage();

    const curNet = readProcNetBytes();
    const dtSec = Math.max(0.1, (curNet.tsMs - prevNetSample.tsMs) / 1000);
    const rxBytesPerSec =
      curNet.available && prevNetSample.available
        ? Math.max(0, (curNet.rxBytes - prevNetSample.rxBytes) / dtSec)
        : 0;
    const txBytesPerSec =
      curNet.available && prevNetSample.available
        ? Math.max(0, (curNet.txBytes - prevNetSample.txBytes) / dtSec)
        : 0;
    prevNetSample = curNet;

    const gpu = await sampleHostGpu();

    res.json({
      timestampMs: now,
      platform: os.platform(),
      arch: os.arch(),
      uptimeSec: Math.round(os.uptime()),
      cpu: {
        usagePct: Number(lastCpuUsagePct.toFixed(1)),
        cores: cpus.length,
        model: cpus[0]?.model?.trim() || `${os.platform()} ${os.arch()} CPU`,
        loadAvg1m: Number((loadAvg[0] ?? 0).toFixed(2)),
        loadAvg5m: Number((loadAvg[1] ?? 0).toFixed(2)),
        loadAvg15m: Number((loadAvg[2] ?? 0).toFixed(2)),
      },
      memory: {
        usedBytes: usedMem,
        totalBytes: totalMem,
        usedPct: totalMem > 0 ? Number(((usedMem / totalMem) * 100).toFixed(1)) : 0,
        processRssBytes: procMem.rss,
        processHeapUsedBytes: procMem.heapUsed,
      },
      network: {
        rxBytesPerSec: Number(rxBytesPerSec.toFixed(1)),
        txBytesPerSec: Number(txBytesPerSec.toFixed(1)),
        totalRxBytes: curNet.rxBytes,
        totalTxBytes: curNet.txBytes,
        httpRequestsTotal: otelHttpCounters.requestsTotal,
        httpErrorsTotal: otelHttpCounters.errorsTotal,
        httpAvgLatencyMs:
          otelHttpCounters.requestsTotal > 0
            ? Number((otelHttpCounters.totalLatencyMs / otelHttpCounters.requestsTotal).toFixed(1))
            : 0,
        procNetAvailable: curNet.available,
      },
      gpu,
    });
  });

  app.get('/api/v1/models', requireStudioAccess, (_req, res) => {
    res.json({
      object: 'list',
      data: getHarnessModels(),
    });
  });

  app.get('/api/v1/traces', requireStudioAccess, (req, res) => {
    const rawLimit = Number(req.query.limit);
    const limit = Number.isFinite(rawLimit) ? Math.min(100, Math.max(1, Math.floor(rawLimit))) : 30;
    res.json({
      object: 'list',
      promptLoggingEnabled: false,
      count: serverTraces.length,
      data: serverTraces.slice(0, limit),
    });
  });

  app.post('/api/v1/traces', requireStudioAccess, (req, res) => {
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
    const requested = (normalized.requestedModel || '').trim();
    if (
      nativeV9Session &&
      (requested === nativeV9Session.id ||
        requested === 'uor-r4-uorl-v9' ||
        requested.endsWith('.uor-lut'))
    ) {
      callbacks?.onStartStream?.(nativeV9Session.id);
      const nativeRes = await generateNativeUorlReply(nativeV9Session, normalized.lastUserPrompt, {
        maxNewTokens: Math.min(128, Math.max(16, normalized.maxTokens ?? 48)),
        onToken: (piece) => {
          callbacks?.onDelta?.(piece);
        },
      });
      recordServerTrace(nativeRes.trace, 'api', nativeV9Session.id);
      return {
        modelId: nativeV9Session.id,
        text: nativeRes.text,
        promptTokens: nativeRes.promptTokens,
        completionTokens: nativeRes.completionTokens,
        trace: nativeRes.trace,
        audit: {
          trace_id: nativeRes.trace.traceId,
          root_kappa: nativeRes.trace.rootKappa,
          duration_us: nativeRes.trace.totalDurationUs,
          cl06_frame: nativeRes.cl06Frame,
          radial_shell: 0,
          trained: Boolean(nativeV9Session.trained),
          zero_floats: true,
          zero_matmul: true,
          zero_softmax: true,
        },
      };
    }

    const fallbackModelId = requested || 'uor-r4-hopf-local';
    const workspaceFiles = INITIAL_WORKSPACE_FILES.map((f) => ({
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
        trained: false,
        zero_floats: true,
        zero_matmul: true,
        zero_softmax: true,
      },
    };
  };

  app.post('/api/v1/chat/completions', requireStudioAccess, async (req, res) => {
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
      let streamModel = normalized.requestedModel || 'uor-r4-hopf-local';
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

  app.post('/api/v1/responses', requireStudioAccess, async (req, res) => {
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

  // Server-side workspace disk (/api/workspace/*) and shell/terminal (/api/linux/*) routes
  // have been completely removed. All shell execution and workspace persistence run 100%
  // client-side in WebAssembly (QuickJS-Wasm + WASI Preview 1) and browser IndexedDB.

  // --- Optional Online-Only Utility Endpoints (Strictly Opt-In, Zero Cloud LLMs) ---

  app.post('/api/net/search', requireStudioAccess, async (req, res) => {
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

  app.post('/api/net/github', requireStudioAccess, async (req, res) => {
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

  app.post('/api/net/github-clone', requireStudioAccess, async (req, res) => {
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
      const fetchedFiles: Array<{
        path: string;
        language: 'typescript' | 'rust' | 'markdown' | 'json';
        content: string;
      }> = [];
      for (const item of candidates) {
        try {
          const rawUrl = `https://raw.githubusercontent.com/${clean}/${encodeURIComponent(branch)}/${item.path
            .split('/')
            .map(encodeURIComponent)
            .join('/')}`;
          const fileResp = await fetch(rawUrl, {
            headers: {
              'User-Agent': 'UOR-R4-Sovereign-Studio/1.0',
              ...(oauthSession?.accessToken ? { Authorization: `Bearer ${oauthSession.accessToken}` } : {}),
            },
            signal: AbortSignal.timeout(6000),
          });
          if (!fileResp.ok) continue;
          const text = await fileResp.text();
          const relPath = `${targetRoot}/${item.path}`;
          downloaded.push(relPath);
          fetchedFiles.push({
            path: relPath,
            language: inferLanguage(relPath),
            content: text,
          });
        } catch {
          // Skip individual file fetch timeouts cleanly
        }
      }

      res.json({
        ok: downloaded.length > 0,
        repo: meta.full_name ?? clean,
        branch,
        targetDir: targetRoot,
        downloaded,
        files: fetchedFiles,
        summary:
          downloaded.length > 0
            ? `Fetched ${downloaded.length} files from github.com/${meta.full_name ?? clean} (${branch}) for client-side IndexedDB workspace import.`
            : `Connected ${clean} but found no eligible text source files under 64 KB.`,
      });
    } catch (err: unknown) {
      res.json({
        ok: false,
        repo: String(req.body?.repo ?? ''),
        downloaded: [],
        files: [],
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

  const httpServer = http.createServer(app);

  // --- Mount Vite Dev Middleware or Static Production Build ---

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: process.env.ENABLE_HMR === 'true' ? { server: httpServer } : false,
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

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`[UOR-R4 Sovereign Studio] Listening on http://0.0.0.0:${PORT} (Client-side Wasm shell; server shell disabled)`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start UOR-R4 Sovereign Studio server:', err);
  process.exit(1);
});
