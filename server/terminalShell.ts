import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import type { Readable } from 'node:stream';

const BLOCKED_COMMAND_RE =
  /(?:^|[\s;|&])(?:rm\s+-[a-z]*(?:rf|fr)[a-z]*\s+\/(?:\s|$|[;|&])|mkfs\b|shutdown\b|reboot\b|dd\s+if=|:\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:)|\/proc\/(?:self|\d+)\/environ\b|\/app\/applet\/\.env\b|\/etc\/(?:passwd|shadow|gshadow|sudoers)\b/i;

const SAFE_FORWARDED_ENV_KEYS = [
  'HTTP_PROXY',
  'HTTPS_PROXY',
  'http_proxy',
  'https_proxy',
  'NO_PROXY',
  'no_proxy',
  'ALL_PROXY',
  'all_proxy',
  'SSL_CERT_FILE',
  'NODE_EXTRA_CA_CERTS',
  'PIP_CERT',
  'CURL_CA_BUNDLE',
  'REQUESTS_CA_BUNDLE',
  'GIT_SSL_CAINFO',
  'LANG',
  'LANGUAGE',
  'LC_ALL',
  'TZ',
  'npm_config_nodedir',
] as const;

export interface SandboxedShellResult {
  readonly stdout: string;
  readonly stderr: string;
  readonly exitCode: number;
  readonly cwd: string;
  readonly sessionId?: string;
}

export interface SandboxedShellStreamCallbacks {
  readonly onStdout: (chunk: string) => void;
  readonly onStderr: (chunk: string) => void;
  readonly onDone: (result: { exitCode: number; cwd: string }) => void;
}

export interface MiniLinuxInfo {
  readonly os: string;
  readonly kernel: string;
  readonly arch: string;
  readonly shell: string;
  readonly nodeVersion: string | null;
  readonly npmVersion: string | null;
  readonly pythonVersion: string | null;
  readonly gitVersion: string | null;
  readonly curlAvailable: boolean;
  readonly internetEnabled: boolean;
  readonly workspaceRoot: string;
}

export function isBlockedShellCommand(command: string): boolean {
  return BLOCKED_COMMAND_RE.test(command.trim());
}

export function sanitizeSessionId(raw?: string): string {
  const cleaned = String(raw ?? 'default')
    .trim()
    .replace(/[^A-Za-z0-9_-]/g, '')
    .slice(0, 48);
  return cleaned || 'default';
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
 * Bootstraps the per-workspace mini-Linux home & local package prefix directories
 * (`npm install -g`, `pip install --user`, local `.linux/bin`, caches, and session state)
 * strictly inside `workspaceRoot/.linux`.
 */
export function ensureMiniLinuxHome(workspaceRoot: string): {
  readonly linuxRoot: string;
  readonly binDir: string;
  readonly npmPrefix: string;
  readonly npmCache: string;
  readonly pyBase: string;
  readonly pipCache: string;
  readonly configDir: string;
  readonly cacheDir: string;
  readonly tmpDir: string;
  readonly sessionsDir: string;
} {
  const root = path.resolve(workspaceRoot);
  const linuxRoot = path.join(root, '.linux');
  const binDir = path.join(linuxRoot, 'bin');
  const npmPrefix = path.join(linuxRoot, 'npm');
  const npmCache = path.join(linuxRoot, 'cache', 'npm');
  const pyBase = path.join(linuxRoot, 'py');
  const pipCache = path.join(linuxRoot, 'cache', 'pip');
  const configDir = path.join(linuxRoot, 'config');
  const cacheDir = path.join(linuxRoot, 'cache');
  const tmpDir = path.join(linuxRoot, 'tmp');
  const sessionsDir = path.join(linuxRoot, 'sessions');

  for (const dir of [
    binDir,
    path.join(npmPrefix, 'bin'),
    path.join(pyBase, 'bin'),
    npmCache,
    pipCache,
    configDir,
    cacheDir,
    tmpDir,
    sessionsDir,
  ]) {
    fs.mkdirSync(dir, { recursive: true });
  }

  return {
    linuxRoot,
    binDir,
    npmPrefix,
    npmCache,
    pyBase,
    pipCache,
    configDir,
    cacheDir,
    tmpDir,
    sessionsDir,
  };
}

/**
 * Generates an interactive workspace-contained `.linux/bashrc` for the live PTY terminal:
 * - Confines `cd` inside `$UOR_WORKSPACE` so users cannot accidentally escape the project root
 * - Sets a crisp native-style ANSI prompt (`uor@linux ~/path $ `) with persistent history
 * - Provides standard Linux aliases (`ll`, `la`, `l`) and colorized `ls`/`grep`
 */
export function ensureWorkspaceBashrc(workspaceRoot: string): string {
  const root = path.resolve(workspaceRoot);
  const dirs = ensureMiniLinuxHome(root);
  const rcPath = path.join(dirs.linuxRoot, 'bashrc');
  const rcContent = [
    '# UOR-R4 Mini-Linux Interactive Workspace Bashrc',
    'shopt -s histappend checkwinsize expand_aliases 2>/dev/null || true',
    'export HISTFILE="$UOR_WORKSPACE/.linux/bash_history"',
    'export HISTSIZE=1000',
    'export HISTFILESIZE=2000',
    'export HISTCONTROL=ignoredups:erasedups',
    '',
    'cd() {',
    '  local target="${1:-$UOR_WORKSPACE}"',
    '  local resolved',
    '  if [ "$target" = "-" ]; then',
    '    builtin cd - >/dev/null 2>&1 || return $?',
    '    resolved="$(pwd -P)"',
    '  else',
    '    resolved="$(builtin cd -- "$target" 2>/dev/null && pwd -P)" || {',
    '      printf "bash: cd: %s: No such file or directory\\n" "$target" >&2',
    '      return 1',
    '    }',
    '  fi',
    '  case "$resolved" in',
    '    "$UOR_WORKSPACE"|"$UOR_WORKSPACE"/*)',
    '      builtin cd -- "$resolved"',
    '      ;;',
    '    *)',
    '      printf "bash: cd: restricted to workspace (%s)\\n" "$UOR_WORKSPACE" >&2',
    '      builtin cd -- "$UOR_WORKSPACE"',
    '      return 1',
    '      ;;',
    '  esac',
    '}',
    '',
    '__uor_rel_pwd() {',
    '  local p; p="$(pwd -P)"',
    '  if [ "$p" = "$UOR_WORKSPACE" ]; then',
    '    printf "~"',
    '  elif [ "${p#"$UOR_WORKSPACE"/}" != "$p" ]; then',
    '    printf "~/%s" "${p#"$UOR_WORKSPACE"/}"',
    '  else',
    '    printf "%s" "$p"',
    '  fi',
    '}',
    '',
    'PS1="\\[\\e[38;5;78m\\]uor@linux\\[\\e[0m\\] \\[\\e[38;5;111m\\]\\$(__uor_rel_pwd)\\[\\e[0m\\] \\$ "',
    'alias ls="ls --color=auto"',
    'alias grep="grep --color=auto"',
    'alias ll="ls -la --color=auto"',
    'alias la="ls -A --color=auto"',
    'alias l="ls -CF --color=auto"',
    '',
  ].join('\n');
  fs.writeFileSync(rcPath, rcContent, 'utf8');
  return rcPath;
}

/**
 * Builds the isolated mini-Linux environment. Explicitly allowlists only safe network,
 * proxy, TLS CA bundle, and locale variables so outbound internet (`npm`, `curl`, `git`,
 * `python3`) works seamlessly while server API keys and secrets are NEVER exposed.
 */
export function buildMiniLinuxEnv(
  workspaceRoot: string,
  cwd: string,
  baseEnv: NodeJS.ProcessEnv = process.env,
  extra?: Record<string, string>
): NodeJS.ProcessEnv {
  const root = path.resolve(workspaceRoot);
  const dirs = ensureMiniLinuxHome(root);

  const env: NodeJS.ProcessEnv = {};
  for (const key of SAFE_FORWARDED_ENV_KEYS) {
    const val = baseEnv[key];
    if (typeof val === 'string' && val.length > 0) {
      env[key] = val;
    }
  }

  // Mirror SSL_CERT_FILE to curl/python/git CA vars when egress proxy uses a custom CA bundle
  const caCert = env['SSL_CERT_FILE'] || env['PIP_CERT'];
  if (caCert) {
    if (!env['CURL_CA_BUNDLE']) env['CURL_CA_BUNDLE'] = caCert;
    if (!env['REQUESTS_CA_BUNDLE']) env['REQUESTS_CA_BUNDLE'] = caCert;
    if (!env['GIT_SSL_CAINFO']) env['GIT_SSL_CAINFO'] = caCert;
  }

  const basePath = baseEnv['PATH'] ?? '/usr/local/bin:/usr/bin:/bin';
  const localPathEntries = [
    path.join(root, 'node_modules', '.bin'),
    dirs.binDir,
    path.join(dirs.npmPrefix, 'bin'),
    path.join(dirs.pyBase, 'bin'),
  ];

  env['PATH'] = `${localPathEntries.join(path.delimiter)}${path.delimiter}${basePath}`;
  env['HOME'] = root;
  env['PWD'] = cwd;
  env['SHELL'] = '/bin/bash';
  env['USER'] = 'uor';
  env['TERM'] = 'xterm-256color';
  env['COLORTERM'] = 'truecolor';
  env['CLICOLOR'] = '1';
  env['FORCE_COLOR'] = '1';
  env['UOR_WORKSPACE'] = root;
  env['NPM_CONFIG_PREFIX'] = dirs.npmPrefix;
  env['NPM_CONFIG_CACHE'] = dirs.npmCache;
  env['NPM_CONFIG_UPDATE_NOTIFIER'] = 'false';
  env['NPM_CONFIG_FUND'] = 'false';
  env['NPM_CONFIG_AUDIT'] = 'false';
  env['PYTHONUSERBASE'] = dirs.pyBase;
  env['PIP_CACHE_DIR'] = dirs.pipCache;
  env['PIP_DISABLE_PIP_VERSION_CHECK'] = '1';
  env['XDG_CONFIG_HOME'] = dirs.configDir;
  env['XDG_CACHE_HOME'] = dirs.cacheDir;
  env['TMPDIR'] = dirs.tmpDir;
  if (!env['LANG']) env['LANG'] = 'en_US.UTF-8';

  if (extra) {
    for (const [k, v] of Object.entries(extra)) {
      env[k] = v;
    }
  }

  return env;
}

export function resetMiniLinuxSession(workspaceRoot: string, sessionId = 'default'): void {
  const dirs = ensureMiniLinuxHome(workspaceRoot);
  const safeId = sanitizeSessionId(sessionId);
  const file = path.join(dirs.sessionsDir, `${safeId}.sh`);
  try {
    fs.rmSync(file, { force: true });
  } catch {
    // Ignore missing session state file
  }
}

let cachedLinuxInfo: Omit<MiniLinuxInfo, 'workspaceRoot'> | null = null;

function probeToolVersion(cmd: string, args: readonly string[]): string | null {
  try {
    const out = execFileSync(cmd, [...args], {
      encoding: 'utf8',
      timeout: 2500,
      stdio: ['ignore', 'pipe', 'pipe'],
    }).trim();
    return out.split('\n')[0]?.trim() || null;
  } catch {
    return null;
  }
}

export function getMiniLinuxInfo(workspaceRoot: string): MiniLinuxInfo {
  if (!cachedLinuxInfo) {
    const nodeRaw = probeToolVersion('node', ['-v']);
    const npmRaw = probeToolVersion('npm', ['-v']);
    const pyRaw = probeToolVersion('python3', ['--version']);
    const gitRaw = probeToolVersion('git', ['--version']);
    const curlRaw = probeToolVersion('curl', ['--version']);
    cachedLinuxInfo = {
      os: os.type(),
      kernel: os.release(),
      arch: os.arch(),
      shell: 'bash',
      nodeVersion: nodeRaw,
      npmVersion: npmRaw ? `v${npmRaw}` : null,
      pythonVersion: pyRaw ? pyRaw.replace(/^Python\s+/i, 'v') : null,
      gitVersion: gitRaw ? gitRaw.replace(/^git version\s+/i, 'v') : null,
      curlAvailable: Boolean(curlRaw),
      internetEnabled: true,
    };
  }
  return {
    ...cachedLinuxInfo,
    workspaceRoot: path.resolve(workspaceRoot),
  };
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

function killProcessGroup(child: ChildProcess, signal: NodeJS.Signals): void {
  try {
    if (typeof child.pid === 'number' && child.pid > 0) {
      process.kill(-child.pid, signal);
      return;
    }
  } catch {
    // Fall back to direct child kill
  }
  try {
    child.kill(signal);
  } catch {
    // Ignore already exited child
  }
}

/**
 * Spawns a persistent mini-Linux bash command that streams stdout & stderr live while:
 * - Persisting `cd` working directory via dedicated fd 3 (zero stdout pollution)
 * - Persisting exported env vars & shell aliases per `sessionId` inside `.linux/sessions/`
 * - Supporting full outbound internet (`npm install`, `curl`, `git`, `python3`) with secret isolation
 * - Killing the entire detached process group cleanly on Ctrl+C or timeout.
 */
export function spawnSandboxedShell(
  opts: {
    readonly workspaceRoot: string;
    readonly command: string;
    readonly relCwd?: string;
    readonly sessionId?: string;
    readonly timeoutMs?: number;
    readonly maxBytes?: number;
  },
  callbacks: SandboxedShellStreamCallbacks
): {
  readonly cancel: () => void;
  readonly child: ChildProcess | null;
} {
  const {
    workspaceRoot,
    command,
    relCwd = '.',
    sessionId,
    timeoutMs = 60000,
    maxBytes = 128 * 1024,
  } = opts;
  const root = path.resolve(workspaceRoot);
  const dirs = ensureMiniLinuxHome(root);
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
    callbacks.onStderr('Command blocked by mini-Linux workspace safety policy.\n');
    callbacks.onDone({ exitCode: 126, cwd: initialRelCwd });
    return { cancel: () => {}, child: null };
  }

  const safeSid = sessionId ? sanitizeSessionId(sessionId) : null;
  const sessionFile = safeSid ? path.join(dirs.sessionsDir, `${safeSid}.sh`) : '';

  // Workspace-jailed cd() prevents escaping $UOR_WORKSPACE even inside chained commands.
  const cdJailFn = [
    'cd() {',
    '  local __t="${1:-$UOR_WORKSPACE}"',
    '  local __r',
    '  __r="$(builtin cd -- "$__t" 2>/dev/null && pwd -P)" || { printf "bash: cd: %s: No such file or directory\\n" "$__t" >&2; return 1; }',
    '  case "$__r" in',
    '    "$UOR_WORKSPACE"|"$UOR_WORKSPACE"/*) builtin cd -- "$__r" ;;',
    '    *) printf "bash: cd: restricted to workspace\\n" >&2; return 1 ;;',
    '  esac',
    '}',
  ].join('\n');

  // Dedicated fd 3 captures final pwd even across `cd`, pipelines, or `exit N`.
  // When a sessionId is provided, exported env vars and aliases are loaded before eval and
  // atomically persisted on EXIT while preserving the exact command exit code.
  const wrapper = safeSid
    ? [
        'shopt -s expand_aliases 2>/dev/null || true',
        cdJailFn,
        'if [ -f "$UOR_SESSION_FILE" ]; then . "$UOR_SESSION_FILE" 2>/dev/null || true; fi',
        '__uor_save_state() {',
        '  local __ec=$?',
        '  pwd -P >&3 2>/dev/null || true',
        '  if [ -n "$UOR_SESSION_FILE" ]; then',
        '    local __tmp="${UOR_SESSION_FILE}.tmp.$$"',
        '    {',
        '      declare -px 2>/dev/null | grep -Ev "^declare -[^ ]*r|^declare -x (PWD|OLDPWD|SHLVL|_|UID|EUID|PPID|RANDOM|SECONDS|LINENO|BASH|FUNCNAME|PIPESTATUS|GROUPS|HIST|MAIL|IFS|OPT|SHELLOPTS|BASHOPTS|UOR_SESSION_FILE|PATH|HOME|SHELL|TERM|COLORTERM|UOR_WORKSPACE|NPM_CONFIG_|PYTHONUSERBASE|PIP_|XDG_|TMPDIR|HTTP_PROXY|HTTPS_PROXY|http_proxy|https_proxy|NO_PROXY|no_proxy|ALL_PROXY|all_proxy|SSL_CERT_FILE|NODE_EXTRA_CA_CERTS|CURL_CA_BUNDLE|REQUESTS_CA_BUNDLE|GIT_SSL_CAINFO)=" || true',
        '      alias -p 2>/dev/null || true',
        '    } > "$__tmp" 2>/dev/null && mv -f "$__tmp" "$UOR_SESSION_FILE" 2>/dev/null || rm -f "$__tmp" 2>/dev/null',
        '  fi',
        '  return $__ec',
        '}',
        'trap __uor_save_state EXIT',
        'eval "$1"',
      ].join('\n')
    : [
        'shopt -s expand_aliases 2>/dev/null || true',
        cdJailFn,
        'trap \'pwd -P >&3 2>/dev/null || true\' EXIT',
        'eval "$1"',
      ].join('\n');

  const env = buildMiniLinuxEnv(
    root,
    cwd,
    process.env,
    sessionFile ? { UOR_SESSION_FILE: sessionFile } : undefined
  );

  const child = spawn('bash', ['-c', wrapper, '--', trimmed], {
    cwd,
    detached: true,
    stdio: ['ignore', 'pipe', 'pipe', 'pipe'],
    env,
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
    killProcessGroup(child, 'SIGKILL');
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
      killProcessGroup(child, 'SIGTERM');
      setTimeout(() => {
        if (!finished) {
          killProcessGroup(child, 'SIGKILL');
        }
      }, 600);
    }
  };

  return { cancel, child };
}

export function runSandboxedShell(opts: {
  readonly workspaceRoot: string;
  readonly command: string;
  readonly relCwd?: string;
  readonly sessionId?: string;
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
            stdout: stdout.slice(0, 32000),
            stderr: stderr.slice(0, 16000),
            exitCode,
            cwd,
            sessionId: opts.sessionId ? sanitizeSessionId(opts.sessionId) : undefined,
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

let cachedSystemPathCommands: string[] | null = null;

function getAvailablePathCommands(workspaceRoot?: string): string[] {
  if (!cachedSystemPathCommands) {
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
    cachedSystemPathCommands = Array.from(found).sort((a, b) => a.localeCompare(b));
  }

  if (!workspaceRoot) return cachedSystemPathCommands;

  // Include locally installed npm / python / custom .linux/bin executables dynamically!
  const root = path.resolve(workspaceRoot);
  const localDirs = [
    path.join(root, 'node_modules', '.bin'),
    path.join(root, '.linux', 'bin'),
    path.join(root, '.linux', 'npm', 'bin'),
    path.join(root, '.linux', 'py', 'bin'),
  ];
  const merged = new Set<string>(cachedSystemPathCommands);
  for (const dir of localDirs) {
    try {
      const entries = fs.readdirSync(dir, { withFileTypes: true });
      for (const entry of entries) {
        if (entry.name.startsWith('.')) continue;
        if (entry.isFile() || entry.isSymbolicLink()) {
          merged.add(entry.name);
        }
      }
    } catch {
      // Directory may not exist yet
    }
  }
  return Array.from(merged).sort((a, b) => a.localeCompare(b));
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
 * Computes native bash/zsh-style Tab completion candidates (commands/builtins, locally
 * installed npm/pip binaries, or workspace files & directories) for the token at `cursorPos`.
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
    const commands = getAvailablePathCommands(root);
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
  const tokenDirPrefix = fromRoot ? `~${dirPart || '/'}` : dirPart;

  let searchDirAbs: string;
  try {
    if (fromRoot) {
      searchDirAbs = safeResolveWorkspacePath(root, dirPart.replace(/^\/+/, '') || '.');
    } else if (dirPart.startsWith('/')) {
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
      if (entry.name === '.linux') return false;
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
