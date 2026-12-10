import fs from 'node:fs';
import path from 'node:path';
import { spawn, type ChildProcess } from 'node:child_process';
import type { Readable } from 'node:stream';

const BLOCKED_COMMAND_RE =
  /(?:^|[\s;|&])(?:rm\s+-[a-z]*(?:rf|fr)[a-z]*\s+\/(?:\s|$|[;|&])|mkfs\b|shutdown\b|reboot\b|dd\s+if=)/i;

export interface SandboxedShellResult {
  readonly stdout: string;
  readonly stderr: string;
  readonly exitCode: number;
  readonly cwd: string;
}

export interface SandboxedShellStreamCallbacks {
  readonly onStdout: (chunk: string) => void;
  readonly onStderr: (chunk: string) => void;
  readonly onDone: (result: { exitCode: number; cwd: string }) => void;
}

export function isBlockedShellCommand(command: string): boolean {
  return BLOCKED_COMMAND_RE.test(command.trim());
}

export function safeResolveWorkspacePath(workspaceRoot: string, relPath: string): string {
  const root = path.resolve(workspaceRoot);
  const cleaned = String(relPath || '.').replace(/^\/+/, '');
  const resolved = path.resolve(root, cleaned);
  if (resolved !== root && !resolved.startsWith(root + path.sep)) {
    throw new Error(`Path escapes Linux workspace sandbox: ${relPath}`);
  }
  return resolved;
}

/**
 * Clamps a shell-reported absolute working directory back inside `workspaceRoot`
 * and returns a clean relative path (`'.'` for root).
 */
export function clampSandboxCwd(
  workspaceRoot: string,
  reportedAbsPath: string,
  fallbackRelCwd = '.'
): string {
  const root = path.resolve(workspaceRoot);
  const candidate = reportedAbsPath.trim();
  if (!candidate) return fallbackRelCwd || '.';

  let resolvedRoot = root;
  let resolvedCandidate = path.resolve(candidate);
  try {
    resolvedRoot = fs.realpathSync(root);
    if (fs.existsSync(resolvedCandidate)) {
      resolvedCandidate = fs.realpathSync(resolvedCandidate);
    }
  } catch {
    // Fall back to lexical path.resolve comparison
  }

  if (
    resolvedCandidate === resolvedRoot ||
    resolvedCandidate.startsWith(resolvedRoot + path.sep)
  ) {
    return path.relative(resolvedRoot, resolvedCandidate).replace(/\\/g, '/') || '.';
  }
  return fallbackRelCwd || '.';
}

export function resolveExitCode(code: number | null, signal: NodeJS.Signals | null): number {
  if (typeof code === 'number') return code;
  if (signal === 'SIGINT') return 130;
  if (signal === 'SIGKILL') return 137;
  if (signal === 'SIGTERM') return 143;
  return signal ? 128 : 1;
}

/**
 * Spawns a sandboxed bash command that streams stdout & stderr live while reporting
 * the final working directory on dedicated fd 3 (so `cd` persists across terminal commands
 * without ever polluting stdout or breaking exit codes).
 */
export function spawnSandboxedShell(
  opts: {
    readonly workspaceRoot: string;
    readonly command: string;
    readonly relCwd?: string;
    readonly timeoutMs?: number;
    readonly maxBytes?: number;
  },
  callbacks: SandboxedShellStreamCallbacks
): {
  readonly cancel: () => void;
  readonly child: ChildProcess | null;
} {
  const { workspaceRoot, command, relCwd = '.', timeoutMs = 12000, maxBytes = 32 * 1024 } = opts;
  const root = path.resolve(workspaceRoot);
  const cwd = safeResolveWorkspacePath(root, relCwd);
  if (!fs.existsSync(cwd)) {
    throw new Error(`Working directory does not exist: ${relCwd}`);
  }
  const initialRelCwd = path.relative(root, cwd).replace(/\\/g, '/') || '.';
  const trimmed = command.trim();

  if (!trimmed) {
    callbacks.onDone({ exitCode: 0, cwd: initialRelCwd });
    return { cancel: () => {}, child: null };
  }

  if (isBlockedShellCommand(trimmed)) {
    callbacks.onStderr('Command blocked by workspace sandbox policy.\n');
    callbacks.onDone({ exitCode: 126, cwd: initialRelCwd });
    return { cancel: () => {}, child: null };
  }

  // Dedicated fd 3 captures final pwd even across `cd`, pipelines, or `exit N`.
  const wrapper = 'trap \'pwd -P >&3 2>/dev/null || true\' EXIT; eval "$1"';
  const child = spawn('bash', ['-c', wrapper, '--', trimmed], {
    cwd,
    stdio: ['ignore', 'pipe', 'pipe', 'pipe'],
    env: {
      PATH: process.env.PATH ?? '/usr/local/bin:/usr/bin:/bin',
      HOME: root,
      PWD: cwd,
      TERM: 'xterm-256color',
      COLORTERM: 'truecolor',
      CLICOLOR: '1',
      FORCE_COLOR: '1',
      UOR_WORKSPACE: root,
    },
  });

  let bytesSent = 0;
  let finished = false;
  let reportedCwdRaw = '';

  const finish = (exitCode: number) => {
    if (finished) return;
    finished = true;
    clearTimeout(killTimer);
    const nextCwd = clampSandboxCwd(root, reportedCwdRaw, initialRelCwd);
    callbacks.onDone({ exitCode, cwd: nextCwd });
  };

  const killTimer = setTimeout(() => {
    if (finished) return;
    try {
      child.kill('SIGKILL');
    } catch {
      // Ignore
    }
    callbacks.onStderr(`\n[Command timed out after ${Math.round(timeoutMs / 1000)}s]\n`);
  }, timeoutMs);

  child.stdout?.on('data', (buf: Buffer) => {
    if (finished || bytesSent >= maxBytes) return;
    const text = buf.toString('utf8').slice(0, maxBytes - bytesSent);
    bytesSent += text.length;
    if (text) callbacks.onStdout(text);
  });

  child.stderr?.on('data', (buf: Buffer) => {
    if (finished || bytesSent >= maxBytes) return;
    const text = buf.toString('utf8').slice(0, maxBytes - bytesSent);
    bytesSent += text.length;
    if (text) callbacks.onStderr(text);
  });

  const fd3 = child.stdio[3] as Readable | null;
  fd3?.on('data', (buf: Buffer) => {
    if (reportedCwdRaw.length < 2048) {
      reportedCwdRaw += buf.toString('utf8');
    }
  });

  child.on('error', (err) => {
    callbacks.onStderr(err.message);
    finish(1);
  });

  child.on('close', (code, signal) => {
    finish(resolveExitCode(code, signal));
  });

  const cancel = () => {
    clearTimeout(killTimer);
    if (!finished && !child.killed) {
      try {
        child.kill('SIGTERM');
      } catch {
        // Ignore
      }
    }
  };

  return { cancel, child };
}

export function runSandboxedShell(opts: {
  readonly workspaceRoot: string;
  readonly command: string;
  readonly relCwd?: string;
  readonly timeoutMs?: number;
  readonly maxBytes?: number;
}): Promise<SandboxedShellResult> {
  return new Promise((resolve, reject) => {
    let stdout = '';
    let stderr = '';
    try {
      spawnSandboxedShell(opts, {
        onStdout: (chunk) => {
          stdout += chunk;
        },
        onStderr: (chunk) => {
          stderr += chunk;
        },
        onDone: ({ exitCode, cwd }) => {
          resolve({
            stdout: stdout.slice(0, 16000),
            stderr: stderr.slice(0, 8000),
            exitCode,
            cwd,
          });
        },
      });
    } catch (err) {
      reject(err);
    }
  });
}

export interface TerminalCompletionMatch {
  readonly value: string;
  readonly display: string;
  readonly isDir: boolean;
}

export interface TerminalCompletionResult {
  readonly replaceStart: number;
  readonly replaceEnd: number;
  readonly commonPrefix: string;
  readonly matches: TerminalCompletionMatch[];
  readonly kind: 'command' | 'path';
}

const SHELL_BUILTINS = [
  'alias',
  'bg',
  'cd',
  'clear',
  'echo',
  'env',
  'exit',
  'export',
  'fg',
  'history',
  'jobs',
  'pwd',
  'set',
  'source',
  'type',
  'umask',
  'unalias',
  'unset',
  'which',
] as const;

let cachedPathCommands: string[] | null = null;

function getAvailablePathCommands(): string[] {
  if (cachedPathCommands) return cachedPathCommands;
  const found = new Set<string>(SHELL_BUILTINS);
  const pathEnv = process.env.PATH ?? '/usr/local/bin:/usr/bin:/bin';
  for (const dir of pathEnv.split(path.delimiter)) {
    if (!dir) continue;
    try {
      const entries = fs.readdirSync(dir, { withFileTypes: true });
      for (const entry of entries) {
        if (entry.name.startsWith('.')) continue;
        if (entry.isFile() || entry.isSymbolicLink()) {
          found.add(entry.name);
        }
      }
    } catch {
      // Ignore unreadable PATH directory
    }
  }
  cachedPathCommands = Array.from(found).sort((a, b) => a.localeCompare(b));
  return cachedPathCommands;
}

function longestCommonPrefix(values: readonly string[]): string {
  if (values.length === 0) return '';
  let prefix = values[0];
  for (let i = 1; i < values.length; i++) {
    const cur = values[i];
    let j = 0;
    while (j < prefix.length && j < cur.length && prefix[j] === cur[j]) {
      j++;
    }
    prefix = prefix.slice(0, j);
    if (!prefix) break;
  }
  return prefix;
}

function escapeShellToken(token: string): string {
  return token.replace(/([ '"\\()&;|<>])/g, '\\$1');
}

/**
 * Computes native bash/zsh-style Tab completion candidates (commands/builtins or
 * sandboxed workspace files & directories) for the token at `cursorPos`.
 */
export function completeSandboxedInput(opts: {
  readonly workspaceRoot: string;
  readonly relCwd?: string;
  readonly line: string;
  readonly cursorPos?: number;
}): TerminalCompletionResult {
  const root = path.resolve(opts.workspaceRoot);
  const cwdAbs = safeResolveWorkspacePath(root, opts.relCwd || '.');
  const line = String(opts.line ?? '');
  const cursor = Math.max(0, Math.min(line.length, opts.cursorPos ?? line.length));
  const beforeCursor = line.slice(0, cursor);

  // Scan backwards from cursor to find token start (respecting backslash-escaped spaces)
  let tokenStart = cursor;
  while (tokenStart > 0) {
    const ch = beforeCursor[tokenStart - 1];
    if (/\s/.test(ch)) {
      // Check if escaped by preceding backslash
      let bs = 0;
      for (let k = tokenStart - 2; k >= 0 && beforeCursor[k] === '\\'; k--) bs++;
      if (bs % 2 === 0) break;
    }
    if (ch === ';' || ch === '|' || ch === '&') break;
    tokenStart--;
  }

  const rawToken = beforeCursor.slice(tokenStart, cursor);
  const unescapedToken = rawToken.replace(/\\(.)/g, '$1');
  const prefixBeforeToken = beforeCursor.slice(0, tokenStart).trimEnd();
  const isCommandPosition =
    prefixBeforeToken.length === 0 ||
    /(?:&&|\|\||[;|&])$/.test(prefixBeforeToken);

  const shouldCompletePath =
    !isCommandPosition ||
    unescapedToken.includes('/') ||
    unescapedToken.startsWith('.') ||
    unescapedToken.startsWith('~');

  if (!shouldCompletePath) {
    const commands = getAvailablePathCommands();
    const filtered = commands
      .filter((cmd) => cmd.startsWith(unescapedToken))
      .slice(0, 80)
      .map<TerminalCompletionMatch>((cmd) => ({
        value: cmd,
        display: cmd,
        isDir: false,
      }));
    return {
      replaceStart: tokenStart,
      replaceEnd: cursor,
      commonPrefix: longestCommonPrefix(filtered.map((m) => m.value)),
      matches: filtered,
      kind: 'command',
    };
  }

  // Path completion clamped inside workspace sandbox
  const expandedPrefix =
    unescapedToken === '~' || unescapedToken.startsWith('~/')
      ? unescapedToken.slice(1)
      : unescapedToken;
  const fromRoot = unescapedToken === '~' || unescapedToken.startsWith('~/');
  const lastSlash = expandedPrefix.lastIndexOf('/');
  const dirPart = lastSlash >= 0 ? expandedPrefix.slice(0, lastSlash + 1) : '';
  const basePrefix = lastSlash >= 0 ? expandedPrefix.slice(lastSlash + 1) : expandedPrefix;
  const tokenDirPrefix =
    fromRoot ? `~${dirPart || '/'}` : dirPart;

  let searchDirAbs: string;
  try {
    if (fromRoot) {
      searchDirAbs = safeResolveWorkspacePath(root, dirPart.replace(/^\/+/, '') || '.');
    } else if (dirPart.startsWith('/')) {
      // Treat leading slash as workspace root for safety inside sandbox
      searchDirAbs = safeResolveWorkspacePath(root, dirPart.replace(/^\/+/, '') || '.');
    } else {
      const candidateAbs = path.resolve(cwdAbs, dirPart || '.');
      if (candidateAbs !== root && !candidateAbs.startsWith(root + path.sep)) {
        return {
          replaceStart: tokenStart,
          replaceEnd: cursor,
          commonPrefix: rawToken,
          matches: [],
          kind: 'path',
        };
      }
      searchDirAbs = candidateAbs;
    }
  } catch {
    return {
      replaceStart: tokenStart,
      replaceEnd: cursor,
      commonPrefix: rawToken,
      matches: [],
      kind: 'path',
    };
  }

  let entries: fs.Dirent[] = [];
  try {
    entries = fs.readdirSync(searchDirAbs, { withFileTypes: true });
  } catch {
    entries = [];
  }

  const includeHidden = basePrefix.startsWith('.');
  const matches: TerminalCompletionMatch[] = entries
    .filter((entry) => {
      if (!includeHidden && entry.name.startsWith('.')) return false;
      return entry.name.startsWith(basePrefix);
    })
    .sort((a, b) => {
      if (a.isDirectory() !== b.isDirectory()) return a.isDirectory() ? -1 : 1;
      return a.name.localeCompare(b.name);
    })
    .slice(0, 80)
    .map((entry) => {
      const isDir = entry.isDirectory();
      const suffix = isDir ? '/' : '';
      const display = `${entry.name}${suffix}`;
      const rawVal = `${tokenDirPrefix}${entry.name}${suffix}`;
      return {
        value: escapeShellToken(rawVal),
        display,
        isDir,
      };
    });

  return {
    replaceStart: tokenStart,
    replaceEnd: cursor,
    commonPrefix: longestCommonPrefix(matches.map((m) => m.value)),
    matches,
    kind: 'path',
  };
}

