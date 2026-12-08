import 'dotenv/config';
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { createServer as createViteServer } from 'vite';
import { INITIAL_WORKSPACE_FILES } from './src/data/workspaceSeed.ts';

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
    if (entry.name === '.git' || entry.name === 'node_modules') continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkWorkspaceFiles(full));
    } else if (entry.isFile()) {
      const stat = fs.statSync(full);
      if (stat.size > 256 * 1024) continue;
      const rel = path.relative(WORKSPACE_ROOT, full).replace(/\\/g, '/');
      results.push({
        path: rel,
        language: inferLanguage(rel),
        content: fs.readFileSync(full, 'utf8'),
        sizeBytes: stat.size,
      });
    }
  }
  return results;
}

async function runLinuxCommand(
  command: string,
  relCwd = '.'
): Promise<{ stdout: string; stderr: string; exitCode: number; cwd: string }> {
  const cwd = safeResolvePath(relCwd);
  if (!fs.existsSync(cwd)) {
    throw new Error(`Working directory does not exist: ${relCwd}`);
  }

  const trimmed = command.trim();
  if (!trimmed) {
    return { stdout: '', stderr: '', exitCode: 0, cwd: path.relative(WORKSPACE_ROOT, cwd) || '.' };
  }

  // Block destructive host-escaping patterns while allowing normal dev commands
  if (/\b(rm\s+-rf\s+\/|mkfs|shutdown|reboot|dd\s+if=)\b/i.test(trimmed)) {
    return {
      stdout: '',
      stderr: 'Command blocked by workspace sandbox policy.',
      exitCode: 126,
      cwd: path.relative(WORKSPACE_ROOT, cwd) || '.',
    };
  }

  try {
    const { stdout, stderr } = await execFileAsync('bash', ['-lc', trimmed], {
      cwd,
      timeout: 8000,
      maxBuffer: 256 * 1024,
      env: {
        PATH: process.env.PATH ?? '/usr/local/bin:/usr/bin:/bin',
        HOME: WORKSPACE_ROOT,
        PWD: cwd,
        TERM: 'xterm-256color',
        UOR_WORKSPACE: WORKSPACE_ROOT,
      },
    });
    return {
      stdout: stdout.slice(0, 16000),
      stderr: stderr.slice(0, 8000),
      exitCode: 0,
      cwd: path.relative(WORKSPACE_ROOT, cwd) || '.',
    };
  } catch (err: unknown) {
    const e = err as { stdout?: string; stderr?: string; code?: number | string; message?: string };
    return {
      stdout: String(e.stdout ?? '').slice(0, 16000),
      stderr: String(e.stderr ?? e.message ?? 'Command failed').slice(0, 8000),
      exitCode: typeof e.code === 'number' ? e.code : 1,
      cwd: path.relative(WORKSPACE_ROOT, cwd) || '.',
    };
  }
}

async function startServer() {
  ensureWorkspaceSeeded();

  const app = express();
  app.use(express.json({ limit: '2mb' }));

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

  app.post('/api/linux/exec', async (req, res) => {
    try {
      const { command, cwd } = req.body as { command?: string; cwd?: string };
      if (!command || typeof command !== 'string') {
        res.status(400).json({ error: 'command is required' });
        return;
      }
      const result = await runLinuxCommand(command, cwd || '.');
      res.json(result);
    } catch (err: unknown) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Execution failed' });
    }
  });

  // --- Optional Online-Only Utility Endpoints (Strictly Opt-In, Zero Cloud LLMs) ---

  app.post('/api/net/search', async (req, res) => {
    try {
      const { query } = req.body as { query?: string };
      const q = String(query ?? '').trim();
      if (!q) {
        res.status(400).json({ ok: false, summary: 'Search query is required', sources: [] });
        return;
      }

      const sources: { title: string; url: string; snippet: string }[] = [];

      // Query Wikipedia REST/Search API (public, no API key required)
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
          const cleanSnippet = item.snippet.replace(/<[^>]+>/g, '').replace(/&quot;/g, '"').replace(/&amp;/g, '&');
          sources.push({
            title: item.title,
            url: `https://en.wikipedia.org/?curid=${item.pageid}`,
            snippet: cleanSnippet,
          });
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

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[UOR-R4 Sovereign Studio] Listening on http://0.0.0.0:${PORT} (Linux workspace: ${WORKSPACE_ROOT})`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start UOR-R4 Sovereign Studio server:', err);
  process.exit(1);
});
