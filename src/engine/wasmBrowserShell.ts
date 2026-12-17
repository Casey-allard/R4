import {
  BrowserIndexedDbFs,
  GLOBAL_BROWSER_FS,
  WORKSPACE_MOUNT,
  basenamePosix,
  normalizePosixPath,
  parentPosixDir,
  toWorkspaceRelativePath,
} from './browserIndexedDbFs';
import {
  buildWasiSelfTestBinary,
  runQuickJsWasm,
  runWasiBinary,
} from './wasmQuickJsRuntime';
import { sanitizeLinuxCommand } from './unifiedShellRouting.ts';

export interface WasmShellSession {
  id: string;
  cwd: string;
  prevCwd: string;
  env: Record<string, string>;
  history: string[];
  lastExitCode: number;
  createdAt: number;
}

export interface WasmShellExecResult {
  readonly ok: boolean;
  readonly stdout: string;
  readonly stderr: string;
  readonly exitCode: number;
  readonly cwd: string;
  readonly relCwd: string;
  readonly durationMs: number;
  readonly engine: 'busybox-wasm' | 'quickjs-wasm' | 'wasi-preview1';
  readonly cleared?: boolean;
}

export interface WasmCompletionMatch {
  readonly value: string;
  readonly display: string;
  readonly kind: 'command' | 'dir' | 'file';
}

export interface WasmCompletionResult {
  readonly replaceStart: number;
  readonly commonPrefix: string;
  readonly matches: readonly WasmCompletionMatch[];
}

export interface WasmRuntimeInfo {
  readonly os: string;
  readonly kernel: string;
  readonly arch: string;
  readonly shell: string;
  readonly jsRuntime: string;
  readonly wasiRuntime: string;
  readonly storage: 'IndexedDB + In-Memory VFS' | 'In-Memory VFS';
  readonly serverShellDisabled: true;
}

export const BUILTIN_COMMANDS = [
  'awk',
  'base64',
  'basename',
  'cat',
  'cd',
  'clear',
  'cp',
  'cut',
  'date',
  'df',
  'diff',
  'dirname',
  'du',
  'echo',
  'env',
  'export',
  'false',
  'find',
  'grep',
  'head',
  'help',
  'history',
  'hostname',
  'id',
  'js',
  'ls',
  'mkdir',
  'mv',
  'nl',
  'node',
  'printenv',
  'printf',
  'pwd',
  'qjs',
  'realpath',
  'reset-fs',
  'rev',
  'rg',
  'rm',
  'rmdir',
  'sed',
  'seq',
  'sha256sum',
  'sort',
  'stat',
  'tail',
  'tee',
  'test',
  'touch',
  'tr',
  'tree',
  'true',
  'type',
  'uname',
  'uniq',
  'unset',
  'uptime',
  'wasm',
  'wc',
  'which',
  'whoami',
  'xargs',
] as const;

interface TokenSegment {
  readonly text: string;
  readonly expand: boolean;
}

interface Token {
  readonly kind: 'word' | 'op';
  readonly value: string;
  readonly segments?: TokenSegment[];
  readonly quoted?: boolean;
}

interface Redirection {
  readonly type: '>' | '>>' | '<' | '2>' | '2>>' | '2>&1';
  readonly target?: Token;
}

interface SimpleCommand {
  readonly argTokens: Token[];
  readonly assignTokens: Array<[string, Token]>;
  readonly redirects: Redirection[];
}

interface Pipeline {
  readonly commands: SimpleCommand[];
}

interface ListItem {
  readonly pipeline: Pipeline;
  readonly nextOp: ';' | '&&' | '||' | null;
}

function expandEnvVars(
  raw: string,
  env: Record<string, string>,
  lastExitCode: number
): string {
  return raw.replace(/\$(\?|\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))/g, (_m, full, braced, bare) => {
    if (full === '?') return String(lastExitCode);
    const key = braced || bare;
    return env[key] ?? '';
  });
}

function evaluateToken(tok: Token, env: Record<string, string>, lastExitCode: number): string {
  if (!tok.segments) return tok.value;
  return tok.segments
    .map((seg) => (seg.expand ? expandEnvVars(seg.text, env, lastExitCode) : seg.text))
    .join('');
}

function tokenizeCommandLine(input: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;
  let segments: TokenSegment[] = [];
  let hasToken = false;
  let wasQuoted = false;

  const flushWord = () => {
    if (hasToken) {
      const value = segments.map((s) => s.text).join('');
      tokens.push({ kind: 'word', value, segments, quoted: wasQuoted });
      segments = [];
      hasToken = false;
      wasQuoted = false;
    }
  };

  while (i < input.length) {
    const ch = input[i];

    // Comments start with # when not inside a token
    if (ch === '#' && !hasToken) {
      break;
    }

    if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') {
      flushWord();
      i += 1;
      continue;
    }

    // Two/four char operators
    if (!hasToken && input.slice(i, i + 4) === '2>&1') {
      tokens.push({ kind: 'op', value: '2>&1' });
      i += 4;
      continue;
    }
    if (!hasToken && input.slice(i, i + 3) === '2>>') {
      tokens.push({ kind: 'op', value: '2>>' });
      i += 3;
      continue;
    }
    if (!hasToken && input.slice(i, i + 2) === '2>') {
      tokens.push({ kind: 'op', value: '2>' });
      i += 2;
      continue;
    }

    const two = input.slice(i, i + 2);
    if (two === '&&' || two === '||' || two === '>>') {
      flushWord();
      tokens.push({ kind: 'op', value: two });
      i += 2;
      continue;
    }

    if (ch === '|' || ch === ';' || ch === '>' || ch === '<') {
      flushWord();
      tokens.push({ kind: 'op', value: ch });
      i += 1;
      continue;
    }

    if (ch === "'") {
      hasToken = true;
      wasQuoted = true;
      i += 1;
      let buf = '';
      while (i < input.length && input[i] !== "'") {
        buf += input[i];
        i += 1;
      }
      if (i < input.length && input[i] === "'") i += 1;
      segments.push({ text: buf, expand: false });
      continue;
    }

    if (ch === '"') {
      hasToken = true;
      wasQuoted = true;
      i += 1;
      let buf = '';
      while (i < input.length && input[i] !== '"') {
        if (input[i] === '\\' && i + 1 < input.length) {
          const next = input[i + 1];
          if (next === '"' || next === '\\' || next === '$' || next === '`') {
            if (buf) {
              segments.push({ text: buf, expand: true });
              buf = '';
            }
            segments.push({ text: next, expand: false });
            i += 2;
            continue;
          }
        }
        buf += input[i];
        i += 1;
      }
      if (i < input.length && input[i] === '"') i += 1;
      if (buf) segments.push({ text: buf, expand: true });
      continue;
    }

    if (ch === '\\' && i + 1 < input.length) {
      hasToken = true;
      segments.push({ text: input[i + 1], expand: false });
      i += 2;
      continue;
    }

    // Unquoted text chunk up to next delimiter/quote
    hasToken = true;
    let rawChunk = '';
    while (i < input.length) {
      const c = input[i];
      if (
        c === ' ' ||
        c === '\t' ||
        c === '\r' ||
        c === '\n' ||
        c === '|' ||
        c === ';' ||
        c === '>' ||
        c === '<' ||
        c === "'" ||
        c === '"' ||
        c === '\\' ||
        input.slice(i, i + 2) === '&&'
      ) {
        break;
      }
      rawChunk += c;
      i += 1;
    }
    if (rawChunk) segments.push({ text: rawChunk, expand: true });
  }

  flushWord();
  return tokens;
}

function parseList(tokens: readonly Token[]): ListItem[] {
  const items: ListItem[] = [];
  let commands: SimpleCommand[] = [];
  let curArgs: Token[] = [];
  let curAssigns: Array<[string, Token]> = [];
  let curRedirects: Redirection[] = [];

  const pushCommand = () => {
    if (curArgs.length > 0 || curAssigns.length > 0 || curRedirects.length > 0) {
      commands.push({
        argTokens: curArgs,
        assignTokens: curAssigns,
        redirects: curRedirects,
      });
      curArgs = [];
      curAssigns = [];
      curRedirects = [];
    }
  };

  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];
    if (tok.kind === 'op') {
      if (tok.value === '|') {
        pushCommand();
        continue;
      }
      if (tok.value === ';' || tok.value === '&&' || tok.value === '||') {
        pushCommand();
        if (commands.length > 0) {
          items.push({ pipeline: { commands }, nextOp: tok.value });
          commands = [];
        }
        continue;
      }
      if (tok.value === '2>&1') {
        curRedirects.push({ type: '2>&1' });
        continue;
      }
      if (
        tok.value === '>' ||
        tok.value === '>>' ||
        tok.value === '<' ||
        tok.value === '2>' ||
        tok.value === '2>>'
      ) {
        const next = tokens[i + 1];
        if (next && next.kind === 'word') {
          curRedirects.push({ type: tok.value, target: next });
          i += 1;
        }
        continue;
      }
    } else {
      const assignMatch =
        curArgs.length === 0 && !tok.quoted
          ? tok.value.match(/^([A-Za-z_][A-Za-z0-9_]*)=(.*)$/)
          : null;
      if (assignMatch) {
        curAssigns.push([
          assignMatch[1],
          { kind: 'word', value: assignMatch[2], segments: [{ text: assignMatch[2], expand: true }] },
        ]);
      } else {
        curArgs.push(tok);
      }
    }
  }

  pushCommand();
  if (commands.length > 0) {
    items.push({ pipeline: { commands }, nextOp: null });
  }
  return items;
}

function globToRegExp(glob: string, caseInsensitive = false): RegExp {
  let re = '^';
  for (let i = 0; i < glob.length; i += 1) {
    const c = glob[i];
    if (c === '*') re += '.*';
    else if (c === '?') re += '.';
    else if ('\\^$.|+()[]{}'.includes(c)) re += `\\${c}`;
    else re += c;
  }
  re += '$';
  return new RegExp(re, caseInsensitive ? 'i' : '');
}

function expandGlobs(
  args: readonly string[],
  quotedFlags: readonly boolean[],
  cwd: string,
  fs: BrowserIndexedDbFs
): string[] {
  const out: string[] = [];
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    const quoted = quotedFlags[i];
    if (quoted || (!arg.includes('*') && !arg.includes('?'))) {
      out.push(arg);
      continue;
    }
    const lastSlash = arg.lastIndexOf('/');
    const dirPart = lastSlash === -1 ? '.' : arg.slice(0, lastSlash) || '/';
    const patPart = lastSlash === -1 ? arg : arg.slice(lastSlash + 1);
    const re = globToRegExp(patPart);
    try {
      const entries = fs.readdir(dirPart, cwd);
      const matched = entries
        .map((st) => basenamePosix(st.path))
        .filter((name) => {
          if (name.startsWith('.') && !patPart.startsWith('.')) return false;
          return re.test(name);
        })
        .map((name) =>
          lastSlash === -1 ? name : dirPart === '/' ? `/${name}` : `${dirPart}/${name}`
        );
      if (matched.length > 0) {
        out.push(...matched);
      } else {
        out.push(arg);
      }
    } catch {
      out.push(arg);
    }
  }
  return out;
}

function formatHumanBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes}B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)}K`;
  return `${(bytes / (1024 * 1024)).toFixed(1)}M`;
}

function formatLsDate(ms: number): string {
  const d = new Date(ms);
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const mon = months[d.getMonth()] ?? 'Jan';
  const day = String(d.getDate()).padStart(2, ' ');
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  return `${mon} ${day} ${hh}:${mm}`;
}

function decodeBase64(b64: string): string {
  const clean = b64.replace(/\s+/g, '');
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(clean, 'base64').toString('utf8');
  }
  const binary = atob(clean);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return new TextDecoder().decode(bytes);
}

function encodeBase64(text: string): string {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(text, 'utf8').toString('base64');
  }
  const bytes = new TextEncoder().encode(text);
  let bin = '';
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin);
}

async function sha256Hex(data: Uint8Array): Promise<string> {
  if (typeof crypto !== 'undefined' && crypto.subtle) {
    const buf = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
    const digest = await crypto.subtle.digest('SHA-256', buf);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
  }
  // Fallback pure JS FNV-style notice if crypto.subtle unavailable
  throw new Error('WebCrypto SHA-256 unavailable in this environment');
}

function longestCommonPrefix(values: readonly string[]): string {
  if (values.length === 0) return '';
  let prefix = values[0];
  for (let i = 1; i < values.length; i += 1) {
    while (!values[i].startsWith(prefix) && prefix.length > 0) {
      prefix = prefix.slice(0, -1);
    }
  }
  return prefix;
}

function applySedExpression(text: string, expr: string): string {
  const m = expr.match(/^s(.)((?:\\.|(?!\1).)*)\1((?:\\.|(?!\1).)*)\1([gi]*)$/);
  if (!m) {
    throw new Error(`sed: unsupported expression '${expr}' (use s/pattern/replacement/[g][i])`);
  }
  const [, , pattern, replacement, flags] = m;
  const re = new RegExp(pattern, flags);
  return text
    .split('\n')
    .map((line) => line.replace(re, replacement))
    .join('\n');
}

export class WasmBrowserShell {
  public readonly fs: BrowserIndexedDbFs;
  private sessions = new Map<string, WasmShellSession>();
  private readonly bootTimeMs = Date.now();

  constructor(fs: BrowserIndexedDbFs = GLOBAL_BROWSER_FS) {
    this.fs = fs;
  }

  public getRuntimeInfo(): WasmRuntimeInfo {
    return {
      os: 'Linux (Browser Wasm)',
      kernel: '6.8.0-wasm32',
      arch: 'wasm32',
      shell: 'busybox-wasm + QuickJS-Wasm',
      jsRuntime: 'QuickJS 0.32 (C -> Wasm)',
      wasiRuntime: 'WASI Preview 1',
      storage: this.fs.isIndexedDbBacked() ? 'IndexedDB + In-Memory VFS' : 'In-Memory VFS',
      serverShellDisabled: true,
    };
  }

  public getOrCreateSession(sessionId = 'wasm-1'): WasmShellSession {
    const existing = this.sessions.get(sessionId);
    if (existing) return existing;
    const session: WasmShellSession = {
      id: sessionId,
      cwd: WORKSPACE_MOUNT,
      prevCwd: WORKSPACE_MOUNT,
      env: {
        HOME: WORKSPACE_MOUNT,
        PWD: WORKSPACE_MOUNT,
        USER: 'uor',
        SHELL: '/bin/sh',
        PATH: '/bin:/usr/bin',
        TERM: 'xterm-256color',
        UOR_SANDBOX: 'client-wasm',
      },
      history: [],
      lastExitCode: 0,
      createdAt: Date.now(),
    };
    this.sessions.set(sessionId, session);
    return session;
  }

  public resetSession(sessionId = 'wasm-1'): WasmShellSession {
    this.sessions.delete(sessionId);
    return this.getOrCreateSession(sessionId);
  }

  public getRelativeCwd(absCwd: string): string {
    return toWorkspaceRelativePath(absCwd) ?? absCwd;
  }

  public complete(line: string, cursorPos: number, sessionId = 'wasm-1'): WasmCompletionResult {
    const session = this.getOrCreateSession(sessionId);
    const before = line.slice(0, Math.max(0, Math.min(cursorPos, line.length)));
    const sepIdx = Math.max(
      before.lastIndexOf(' '),
      before.lastIndexOf('\t'),
      before.lastIndexOf('|'),
      before.lastIndexOf(';'),
      before.lastIndexOf('&')
    );
    const tokenStart = sepIdx + 1;
    const prefix = before.slice(tokenStart);
    const prevSegment = before.slice(0, tokenStart).trim();
    const isCommandPosition =
      prevSegment === '' ||
      prevSegment.endsWith('|') ||
      prevSegment.endsWith(';') ||
      prevSegment.endsWith('&&') ||
      prevSegment.endsWith('||');

    if (isCommandPosition && !prefix.includes('/')) {
      const matches: WasmCompletionMatch[] = BUILTIN_COMMANDS.filter((c) => c.startsWith(prefix)).map(
        (c) => ({
          value: `${c} `,
          display: c,
          kind: 'command',
        })
      );
      return {
        replaceStart: tokenStart,
        commonPrefix: longestCommonPrefix(matches.map((m) => m.value)),
        matches,
      };
    }

    const lastSlash = prefix.lastIndexOf('/');
    const dirPart = lastSlash === -1 ? '.' : prefix.slice(0, lastSlash) || '/';
    const namePrefix = lastSlash === -1 ? prefix : prefix.slice(lastSlash + 1);
    const dirPrefixOut = lastSlash === -1 ? '' : prefix.slice(0, lastSlash + 1);

    try {
      const entries = this.fs.readdir(dirPart, session.cwd);
      const matches: WasmCompletionMatch[] = [];
      for (const st of entries) {
        const name = basenamePosix(st.path);
        if (!name.startsWith(namePrefix)) continue;
        if (name.startsWith('.') && !namePrefix.startsWith('.')) continue;
        const suffix = st.kind === 'dir' ? '/' : '';
        matches.push({
          value: `${dirPrefixOut}${name}${suffix}`,
          display: `${name}${suffix}`,
          kind: st.kind === 'dir' ? 'dir' : 'file',
        });
      }
      return {
        replaceStart: tokenStart,
        commonPrefix: longestCommonPrefix(matches.map((m) => m.value)),
        matches,
      };
    } catch {
      return { replaceStart: tokenStart, commonPrefix: prefix, matches: [] };
    }
  }

  public async exec(
    rawCommand: string,
    options?: {
      sessionId?: string;
      cwd?: string;
      onStdout?: (chunk: string) => void;
      onStderr?: (chunk: string) => void;
    }
  ): Promise<WasmShellExecResult> {
    const t0 = Date.now();
    const session = this.getOrCreateSession(options?.sessionId ?? 'wasm-1');
    if (options?.cwd) {
      const normalized = normalizePosixPath(options.cwd, WORKSPACE_MOUNT);
      const st = this.fs.stat(normalized, '/');
      if (st?.kind === 'dir') {
        session.cwd = normalized;
        session.env.PWD = normalized;
      }
    }

    const trimmed = sanitizeLinuxCommand(rawCommand).trim();
    if (!trimmed) {
      return {
        ok: true,
        stdout: '',
        stderr: '',
        exitCode: 0,
        cwd: session.cwd,
        relCwd: this.getRelativeCwd(session.cwd),
        durationMs: 0,
        engine: 'busybox-wasm',
      };
    }

    if (session.history[session.history.length - 1] !== trimmed) {
      session.history.push(trimmed);
      if (session.history.length > 300) session.history.shift();
    }

    const tokens = tokenizeCommandLine(trimmed);
    const list = parseList(tokens);

    let totalStdout = '';
    let totalStderr = '';
    let lastCode = 0;
    let usedEngine: WasmShellExecResult['engine'] = 'busybox-wasm';
    let cleared = false;

    for (let i = 0; i < list.length; i += 1) {
      const item = list[i];
      if (i > 0) {
        const prevOp = list[i - 1].nextOp;
        if (prevOp === '&&' && lastCode !== 0) continue;
        if (prevOp === '||' && lastCode === 0) continue;
      }

      const pipeRes = await this.execPipeline(item.pipeline, session);
      totalStdout += pipeRes.stdout;
      totalStderr += pipeRes.stderr;
      lastCode = pipeRes.exitCode;
      session.lastExitCode = lastCode;
      if (pipeRes.engine !== 'busybox-wasm') usedEngine = pipeRes.engine;
      if (pipeRes.cleared) cleared = true;
      if (pipeRes.stdout) options?.onStdout?.(pipeRes.stdout);
      if (pipeRes.stderr) options?.onStderr?.(pipeRes.stderr);
    }

    return {
      ok: lastCode === 0,
      stdout: totalStdout,
      stderr: totalStderr,
      exitCode: lastCode,
      cwd: session.cwd,
      relCwd: this.getRelativeCwd(session.cwd),
      durationMs: Math.max(0, Date.now() - t0),
      engine: usedEngine,
      cleared,
    };
  }

  private async execPipeline(
    pipeline: Pipeline,
    session: WasmShellSession
  ): Promise<{
    stdout: string;
    stderr: string;
    exitCode: number;
    engine: WasmShellExecResult['engine'];
    cleared?: boolean;
  }> {
    let stdinData = '';
    let collectedStderr = '';
    let lastCode = 0;
    let engine: WasmShellExecResult['engine'] = 'busybox-wasm';
    let cleared = false;

    for (let idx = 0; idx < pipeline.commands.length; idx += 1) {
      const cmd = pipeline.commands[idx];
      const isLast = idx === pipeline.commands.length - 1;

      const evalAssigns: Array<[string, string]> = cmd.assignTokens.map(([k, tok]) => [
        k,
        evaluateToken(tok, session.env, session.lastExitCode),
      ]);

      // Apply standalone variable assignments when there is no command name
      if (cmd.argTokens.length === 0) {
        for (const [k, v] of evalAssigns) {
          session.env[k] = v;
        }
        continue;
      }

      // Handle stdin redirection `<`
      let currentStdin = stdinData;
      for (const redir of cmd.redirects) {
        if (redir.type === '<' && redir.target) {
          const targetPath = evaluateToken(redir.target, session.env, session.lastExitCode);
          try {
            currentStdin = this.fs.readTextFile(targetPath, session.cwd);
          } catch (err) {
            return {
              stdout: '',
              stderr: `${collectedStderr}sh: ${err instanceof Error ? err.message : String(err)}\n`,
              exitCode: 1,
              engine,
            };
          }
        }
      }

      const tempEnv = { ...session.env };
      for (const [k, v] of evalAssigns) {
        tempEnv[k] = v;
      }

      const evalArgs = cmd.argTokens.map((t) => evaluateToken(t, tempEnv, session.lastExitCode));
      const quotedFlags = cmd.argTokens.map((t) => Boolean(t.quoted));
      const expandedArgs = expandGlobs(evalArgs, quotedFlags, session.cwd, this.fs);
      const res = await this.execSingleCommand(expandedArgs, currentStdin, session, tempEnv);

      let out = res.stdout;
      let err = res.stderr;
      lastCode = res.exitCode;
      if (res.engine !== 'busybox-wasm') engine = res.engine;
      if (res.cleared) cleared = true;

      // Apply output redirections
      let stdoutRedirected = false;
      let stderrRedirected = false;
      for (const redir of cmd.redirects) {
        if (redir.type === '2>&1') {
          out += err;
          err = '';
          stderrRedirected = true;
        } else if ((redir.type === '>' || redir.type === '>>') && redir.target) {
          const targetPath = evaluateToken(redir.target, tempEnv, session.lastExitCode);
          try {
            if (redir.type === '>') {
              this.fs.writeTextFile(targetPath, out, session.cwd);
            } else {
              this.fs.appendTextFile(targetPath, out, session.cwd);
            }
            out = '';
            stdoutRedirected = true;
          } catch (e) {
            err += `sh: ${e instanceof Error ? e.message : String(e)}\n`;
            lastCode = 1;
          }
        } else if ((redir.type === '2>' || redir.type === '2>>') && redir.target) {
          const targetPath = evaluateToken(redir.target, tempEnv, session.lastExitCode);
          try {
            if (redir.type === '2>') {
              this.fs.writeTextFile(targetPath, err, session.cwd);
            } else {
              this.fs.appendTextFile(targetPath, err, session.cwd);
            }
            err = '';
            stderrRedirected = true;
          } catch (e) {
            err += `sh: ${e instanceof Error ? e.message : String(e)}\n`;
            lastCode = 1;
          }
        }
      }

      if (!stderrRedirected) collectedStderr += err;
      stdinData = stdoutRedirected ? '' : out;
      if (isLast) {
        return {
          stdout: stdinData,
          stderr: collectedStderr,
          exitCode: lastCode,
          engine,
          cleared,
        };
      }
    }

    return { stdout: stdinData, stderr: collectedStderr, exitCode: lastCode, engine, cleared };
  }

  private async execSingleCommand(
    argv: string[],
    stdin: string,
    session: WasmShellSession,
    env: Record<string, string>
  ): Promise<{
    stdout: string;
    stderr: string;
    exitCode: number;
    engine: WasmShellExecResult['engine'];
    cleared?: boolean;
  }> {
    const [cmd, ...args] = argv;
    const ok = (stdout = '', engine: WasmShellExecResult['engine'] = 'busybox-wasm', cleared = false) => ({
      stdout,
      stderr: '',
      exitCode: 0,
      engine,
      cleared,
    });
    const fail = (stderr: string, exitCode = 1, stdout = '') => ({
      stdout,
      stderr: stderr.endsWith('\n') ? stderr : `${stderr}\n`,
      exitCode,
      engine: 'busybox-wasm' as const,
    });

    try {
      switch (cmd) {
        case 'true':
          return ok();
        case 'false':
          return { stdout: '', stderr: '', exitCode: 1, engine: 'busybox-wasm' };
        case 'clear':
          return ok('', 'busybox-wasm', true);

        case 'pwd':
          return ok(`${session.cwd}\n`);

        case 'cd': {
          const target = args[0] ?? WORKSPACE_MOUNT;
          const next = target === '-' ? session.prevCwd : normalizePosixPath(target, session.cwd);
          const st = this.fs.stat(next, '/');
          if (!st) return fail(`cd: ${target}: No such file or directory`);
          if (st.kind !== 'dir') return fail(`cd: ${target}: Not a directory`);
          session.prevCwd = session.cwd;
          session.cwd = next;
          session.env.PWD = next;
          return ok(target === '-' ? `${next}\n` : '');
        }

        case 'echo': {
          let noNewline = false;
          let interpretEscapes = false;
          let idx = 0;
          while (idx < args.length && /^-[neE]+$/.test(args[idx])) {
            if (args[idx].includes('n')) noNewline = true;
            if (args[idx].includes('e')) interpretEscapes = true;
            idx += 1;
          }
          let out = args.slice(idx).join(' ');
          if (interpretEscapes) {
            out = out
              .replace(/\\n/g, '\n')
              .replace(/\\t/g, '\t')
              .replace(/\\r/g, '\r')
              .replace(/\\\\/g, '\\');
          }
          return ok(noNewline ? out : `${out}\n`);
        }

        case 'printf': {
          if (args.length === 0) return ok();
          const fmt = args[0]
            .replace(/\\n/g, '\n')
            .replace(/\\t/g, '\t')
            .replace(/\\r/g, '\r');
          let argIdx = 1;
          const out = fmt.replace(/%[sd]/g, (spec) => {
            const val = args[argIdx++] ?? '';
            return spec === '%d' ? String(Number(val) || 0) : val;
          });
          return ok(out);
        }

        case 'ls': {
          let longFmt = false;
          let showAll = false;
          let recursive = false;
          let human = false;
          const paths: string[] = [];
          for (const a of args) {
            if (a.startsWith('-') && a.length > 1) {
              if (a.includes('l')) longFmt = true;
              if (a.includes('a')) showAll = true;
              if (a.includes('R')) recursive = true;
              if (a.includes('h')) human = true;
            } else {
              paths.push(a);
            }
          }
          const targets = paths.length > 0 ? paths : ['.'];
          const sections: string[] = [];

          const renderDir = (dirPath: string, showHeader: boolean) => {
            const st = this.fs.stat(dirPath, session.cwd);
            if (!st) throw new Error(`ls: cannot access '${dirPath}': No such file or directory`);
            if (st.kind === 'file') {
              if (longFmt) {
                const sz = human ? formatHumanBytes(st.size).padStart(6) : String(st.size).padStart(7);
                sections.push(`-rw-r--r-- 1 uor uor ${sz} ${formatLsDate(st.mtimeMs)} ${dirPath}`);
              } else {
                sections.push(dirPath);
              }
              return;
            }
            const children = this.fs
              .readdir(dirPath, session.cwd)
              .filter((c) => showAll || !basenamePosix(c.path).startsWith('.'));
            const lines: string[] = [];
            if (showHeader) lines.push(`${dirPath}:`);
            for (const c of children) {
              const name = basenamePosix(c.path);
              if (longFmt) {
                const perm = c.kind === 'dir' ? 'drwxr-xr-x' : '-rw-r--r--';
                const sz = human ? formatHumanBytes(c.size).padStart(6) : String(c.size).padStart(7);
                lines.push(`${perm} 1 uor uor ${sz} ${formatLsDate(c.mtimeMs)} ${name}${c.kind === 'dir' ? '/' : ''}`);
              } else {
                lines.push(c.kind === 'dir' ? `${name}/` : name);
              }
            }
            sections.push(lines.join('\n'));
            if (recursive) {
              for (const c of children) {
                if (c.kind === 'dir') {
                  const subRel = dirPath === '.' ? basenamePosix(c.path) : `${dirPath.replace(/\/$/, '')}/${basenamePosix(c.path)}`;
                  renderDir(subRel, true);
                }
              }
            }
          };

          for (const t of targets) {
            renderDir(t, targets.length > 1 || recursive);
          }
          const body = sections.filter(Boolean).join('\n\n');
          return ok(body ? `${body}\n` : '');
        }

        case 'tree': {
          let maxDepth = 4;
          let target = '.';
          for (let i = 0; i < args.length; i += 1) {
            if (args[i] === '-L' && args[i + 1]) {
              maxDepth = Math.max(1, Number(args[i + 1]) || 4);
              i += 1;
            } else if (!args[i].startsWith('-')) {
              target = args[i];
            }
          }
          const root = normalizePosixPath(target, session.cwd);
          const st = this.fs.stat(root, '/');
          if (!st) return fail(`tree: ${target}: No such file or directory`);
          const lines: string[] = [target];
          let dirs = 0;
          let files = 0;
          const walk = (dir: string, prefix: string, depth: number) => {
            if (depth > maxDepth) return;
            const entries = this.fs
              .readdir(dir, '/')
              .filter((e) => !basenamePosix(e.path).startsWith('.'));
            entries.forEach((e, idx) => {
              const last = idx === entries.length - 1;
              const branch = last ? '└── ' : '├── ';
              const name = basenamePosix(e.path);
              lines.push(`${prefix}${branch}${name}${e.kind === 'dir' ? '/' : ''}`);
              if (e.kind === 'dir') {
                dirs += 1;
                walk(e.path, `${prefix}${last ? '    ' : '│   '}`, depth + 1);
              } else {
                files += 1;
              }
            });
          };
          if (st.kind === 'dir') walk(root, '', 1);
          lines.push('', `${dirs} directories, ${files} files`);
          return ok(`${lines.join('\n')}\n`);
        }

        case 'cat': {
          let numberLines = false;
          const files: string[] = [];
          for (const a of args) {
            if (a === '-n') numberLines = true;
            else if (!a.startsWith('-')) files.push(a);
          }
          const content =
            files.length === 0
              ? stdin
              : files.map((f) => this.fs.readTextFile(f, session.cwd)).join('');
          if (!numberLines) return ok(content);
          const lines = content.split('\n');
          if (lines[lines.length - 1] === '') lines.pop();
          return ok(
            lines.map((l, i) => `${String(i + 1).padStart(6)}  ${l}`).join('\n') +
              (lines.length ? '\n' : '')
          );
        }

        case 'head':
        case 'tail': {
          let count = 10;
          const files: string[] = [];
          for (let i = 0; i < args.length; i += 1) {
            const a = args[i];
            if (a === '-n' && args[i + 1]) {
              count = Math.max(0, Number(args[i + 1]) || 10);
              i += 1;
            } else if (/^-\d+$/.test(a)) {
              count = Math.max(0, Number(a.slice(1)) || 10);
            } else if (!a.startsWith('-')) {
              files.push(a);
            }
          }
          const src =
            files.length === 0
              ? stdin
              : files.map((f) => this.fs.readTextFile(f, session.cwd)).join('\n');
          const lines = src.split('\n');
          if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
          const sliced = cmd === 'head' ? lines.slice(0, count) : lines.slice(-count);
          return ok(sliced.length ? `${sliced.join('\n')}\n` : '');
        }

        case 'wc': {
          let showL = false;
          let showW = false;
          let showC = false;
          const files: string[] = [];
          for (const a of args) {
            if (a.startsWith('-') && a.length > 1) {
              if (a.includes('l')) showL = true;
              if (a.includes('w')) showW = true;
              if (a.includes('c')) showC = true;
            } else {
              files.push(a);
            }
          }
          if (!showL && !showW && !showC) {
            showL = true;
            showW = true;
            showC = true;
          }
          const fmtRow = (text: string, label?: string) => {
            const lineCount = text === '' ? 0 : (text.match(/\n/g)?.length ?? 0);
            const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0;
            const byteCount = new TextEncoder().encode(text).byteLength;
            const cols: string[] = [];
            if (showL) cols.push(String(lineCount));
            if (showW) cols.push(String(wordCount));
            if (showC) cols.push(String(byteCount));
            return `${cols.join(' ')}${label ? ` ${label}` : ''}`;
          };
          if (files.length === 0) {
            return ok(`${fmtRow(stdin)}\n`);
          }
          const rows = files.map((f) => fmtRow(this.fs.readTextFile(f, session.cwd), f));
          return ok(`${rows.join('\n')}\n`);
        }

        case 'rg':
        case 'grep': {
          let recursive = cmd === 'rg';
          let ignoreCase = false;
          let showLineNum = cmd === 'rg';
          let invert = false;
          let countOnly = false;
          let filesOnly = false;
          let fixedString = false;
          const positional: string[] = [];
          for (let i = 0; i < args.length; i += 1) {
            const a = args[i];
            if ((a === '-e' || a === '--regexp') && args[i + 1]) {
              positional.unshift(args[i + 1]);
              i += 1;
            } else if (a === '-g' || a === '--glob' || a === '-t' || a === '--type' || a === '-m' || a === '--max-count' || a === '-A' || a === '-B' || a === '-C') {
              if (i + 1 < args.length) i += 1;
            } else if (a.startsWith('--')) {
              if (a === '--ignore-case') ignoreCase = true;
              else if (a === '--line-number') showLineNum = true;
              else if (a === '--no-line-number') showLineNum = false;
              else if (a === '--invert-match') invert = true;
              else if (a === '--count') countOnly = true;
              else if (a === '--files-with-matches') filesOnly = true;
              else if (a === '--fixed-strings') fixedString = true;
              // Ignore ripgrep display flags such as --no-heading, --color=never, --smart-case
            } else if (a.startsWith('-') && a.length > 1) {
              if (a.includes('r') || a.includes('R')) recursive = true;
              if (a.includes('i') || (cmd === 'rg' && a.includes('S'))) ignoreCase = true;
              if (a.includes('n')) showLineNum = true;
              if (a.includes('v')) invert = true;
              if (a.includes('c')) countOnly = true;
              if (a.includes('l')) filesOnly = true;
              if (a.includes('F')) fixedString = true;
            } else {
              positional.push(a);
            }
          }
          if (positional.length === 0) return fail(`${cmd}: missing pattern`);
          const pattern = positional[0];
          const targets = positional.slice(1);
          if (targets.length === 0 && cmd === 'rg' && !stdin) {
            targets.push('.');
          }
          const re = fixedString
            ? new RegExp(pattern.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), ignoreCase ? 'i' : '')
            : new RegExp(pattern, ignoreCase ? 'i' : '');

          const outputLines: string[] = [];
          let totalMatches = 0;

          const searchText = (text: string, label: string | null) => {
            const lines = text.split('\n');
            if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
            let fileMatches = 0;
            for (let idx = 0; idx < lines.length; idx += 1) {
              const matched = re.test(lines[idx]);
              if (invert ? !matched : matched) {
                fileMatches += 1;
                totalMatches += 1;
                if (!countOnly && !filesOnly) {
                  const prefix = `${label ? `${label}:` : ''}${showLineNum ? `${idx + 1}:` : ''}`;
                  outputLines.push(`${prefix}${lines[idx]}`);
                }
              }
            }
            if (filesOnly && fileMatches > 0 && label) outputLines.push(label);
            if (countOnly) outputLines.push(`${label ? `${label}:` : ''}${fileMatches}`);
          };

          if (targets.length === 0) {
            searchText(stdin, null);
          } else {
            const filesToScan: Array<{ abs: string; display: string }> = [];
            for (const t of targets) {
              const abs = normalizePosixPath(t, session.cwd);
              const st = this.fs.stat(abs, '/');
              if (!st) return fail(`grep: ${t}: No such file or directory`);
              if (st.kind === 'dir') {
                if (!recursive) return fail(`grep: ${t}: Is a directory (use -r)`);
                for (const entry of this.fs.listAllEntries(abs)) {
                  if (entry.kind === 'file' && !(entry.bytes && entry.content === undefined)) {
                    const disp =
                      entry.path.startsWith(`${session.cwd}/`)
                        ? entry.path.slice(session.cwd.length + 1)
                        : entry.path;
                    filesToScan.push({ abs: entry.path, display: disp });
                  }
                }
              } else {
                filesToScan.push({ abs, display: t });
              }
            }
            const showFileLabel = filesToScan.length > 1 || recursive;
            for (const item of filesToScan) {
              searchText(this.fs.readTextFile(item.abs, '/'), showFileLabel ? item.display : null);
            }
          }

          return {
            stdout: outputLines.length ? `${outputLines.join('\n')}\n` : '',
            stderr: '',
            exitCode: totalMatches > 0 ? 0 : 1,
            engine: 'busybox-wasm',
          };
        }

        case 'find': {
          let rootArg = '.';
          let nameGlob: string | null = null;
          let inameGlob: string | null = null;
          let typeFilter: 'f' | 'd' | null = null;
          let maxDepth = Infinity;
          let i = 0;
          if (args[0] && !args[0].startsWith('-')) {
            rootArg = args[0];
            i = 1;
          }
          for (; i < args.length; i += 1) {
            if (args[i] === '-name' && args[i + 1]) {
              nameGlob = args[++i];
            } else if (args[i] === '-iname' && args[i + 1]) {
              inameGlob = args[++i];
            } else if (args[i] === '-type' && (args[i + 1] === 'f' || args[i + 1] === 'd')) {
              typeFilter = args[++i] as 'f' | 'd';
            } else if (args[i] === '-maxdepth' && args[i + 1]) {
              maxDepth = Number(args[++i]) || 0;
            }
          }
          const absRoot = normalizePosixPath(rootArg, session.cwd);
          const rootSt = this.fs.stat(absRoot, '/');
          if (!rootSt) return fail(`find: '${rootArg}': No such file or directory`);
          const nameRe = nameGlob ? globToRegExp(nameGlob, false) : null;
          const inameRe = inameGlob ? globToRegExp(inameGlob, true) : null;

          const out: string[] = [];
          const rootDepth = absRoot === '/' ? 0 : absRoot.split('/').filter(Boolean).length;
          for (const entry of this.fs.listAllEntries(absRoot)) {
            const entryDepth = entry.path === '/' ? 0 : entry.path.split('/').filter(Boolean).length;
            if (entryDepth - rootDepth > maxDepth) continue;
            if (typeFilter === 'f' && entry.kind !== 'file') continue;
            if (typeFilter === 'd' && entry.kind !== 'dir') continue;
            const base = basenamePosix(entry.path);
            if (nameRe && !nameRe.test(base)) continue;
            if (inameRe && !inameRe.test(base)) continue;
            if (entry.path === absRoot) {
              out.push(rootArg);
            } else {
              const rel = entry.path.slice(absRoot === '/' ? 1 : absRoot.length + 1);
              out.push(rootArg === '/' ? `/${rel}` : `${rootArg.replace(/\/$/, '')}/${rel}`);
            }
          }
          return ok(out.length ? `${out.join('\n')}\n` : '');
        }

        case 'sort': {
          let reverse = false;
          let unique = false;
          let numeric = false;
          let foldCase = false;
          const files: string[] = [];
          for (const a of args) {
            if (a.startsWith('-') && a.length > 1) {
              if (a.includes('r')) reverse = true;
              if (a.includes('u')) unique = true;
              if (a.includes('n')) numeric = true;
              if (a.includes('f')) foldCase = true;
            } else {
              files.push(a);
            }
          }
          const text =
            files.length === 0
              ? stdin
              : files.map((f) => this.fs.readTextFile(f, session.cwd)).join('');
          let lines = text.split('\n');
          if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
          lines.sort((a, b) => {
            if (numeric) return (parseFloat(a) || 0) - (parseFloat(b) || 0);
            const aa = foldCase ? a.toLowerCase() : a;
            const bb = foldCase ? b.toLowerCase() : b;
            return aa.localeCompare(bb);
          });
          if (reverse) lines.reverse();
          if (unique) lines = Array.from(new Set(lines));
          return ok(lines.length ? `${lines.join('\n')}\n` : '');
        }

        case 'uniq': {
          let count = false;
          const files: string[] = [];
          for (const a of args) {
            if (a === '-c') count = true;
            else if (!a.startsWith('-')) files.push(a);
          }
          const text = files.length === 0 ? stdin : this.fs.readTextFile(files[0], session.cwd);
          const lines = text.split('\n');
          if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
          const out: string[] = [];
          for (let i = 0; i < lines.length; ) {
            let j = i + 1;
            while (j < lines.length && lines[j] === lines[i]) j += 1;
            const runLen = j - i;
            out.push(count ? `${String(runLen).padStart(7)} ${lines[i]}` : lines[i]);
            i = j;
          }
          return ok(out.length ? `${out.join('\n')}\n` : '');
        }

        case 'cut': {
          let delim = '\t';
          let fieldsSpec = '1';
          const files: string[] = [];
          for (let i = 0; i < args.length; i += 1) {
            if (args[i] === '-d' && args[i + 1]) delim = args[++i];
            else if (args[i].startsWith('-d')) delim = args[i].slice(2);
            else if (args[i] === '-f' && args[i + 1]) fieldsSpec = args[++i];
            else if (args[i].startsWith('-f')) fieldsSpec = args[i].slice(2);
            else if (!args[i].startsWith('-')) files.push(args[i]);
          }
          const indices = fieldsSpec
            .split(',')
            .map((n) => Math.max(1, Number(n) || 1) - 1);
          const text = files.length === 0 ? stdin : this.fs.readTextFile(files[0], session.cwd);
          const lines = text.split('\n');
          if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
          const out = lines.map((line) => {
            const parts = line.split(delim);
            return indices.map((idx) => parts[idx] ?? '').join(delim);
          });
          return ok(out.length ? `${out.join('\n')}\n` : '');
        }

        case 'tr': {
          let del = false;
          const sets: string[] = [];
          for (const a of args) {
            if (a === '-d') del = true;
            else sets.push(a);
          }
          if (del && sets[0]) {
            const chars = new Set(sets[0].split(''));
            return ok(
              stdin
                .split('')
                .filter((c) => !chars.has(c))
                .join('')
            );
          }
          if (sets.length >= 2) {
            if ((sets[0] === 'a-z' || sets[0] === '[:lower:]') && (sets[1] === 'A-Z' || sets[1] === '[:upper:]')) {
              return ok(stdin.toUpperCase());
            }
            if ((sets[0] === 'A-Z' || sets[0] === '[:upper:]') && (sets[1] === 'a-z' || sets[1] === '[:lower:]')) {
              return ok(stdin.toLowerCase());
            }
            const map = new Map<string, string>();
            for (let i = 0; i < sets[0].length; i += 1) {
              map.set(sets[0][i], sets[1][Math.min(i, sets[1].length - 1)] ?? '');
            }
            return ok(
              stdin
                .split('')
                .map((c) => map.get(c) ?? c)
                .join('')
            );
          }
          return fail('tr: missing operand');
        }

        case 'sed': {
          let inPlace = false;
          const exprs: string[] = [];
          const files: string[] = [];
          for (let i = 0; i < args.length; i += 1) {
            if (args[i] === '-i') inPlace = true;
            else if (args[i] === '-e' && args[i + 1]) exprs.push(args[++i]);
            else if (exprs.length === 0 && !args[i].startsWith('-')) exprs.push(args[i]);
            else if (!args[i].startsWith('-')) files.push(args[i]);
          }
          if (exprs.length === 0) return fail('sed: missing expression');
          const runExprs = (input: string) =>
            exprs.reduce((acc, ex) => applySedExpression(acc, ex), input);
          if (files.length === 0) {
            return ok(runExprs(stdin));
          }
          let out = '';
          for (const f of files) {
            const updated = runExprs(this.fs.readTextFile(f, session.cwd));
            if (inPlace) {
              this.fs.writeTextFile(f, updated, session.cwd);
            } else {
              out += updated;
            }
          }
          return ok(out);
        }

        case 'awk': {
          let sep: string | RegExp = /\s+/;
          const pos: string[] = [];
          for (let i = 0; i < args.length; i += 1) {
            if (args[i] === '-F' && args[i + 1]) sep = args[++i];
            else if (args[i].startsWith('-F')) sep = args[i].slice(2);
            else pos.push(args[i]);
          }
          if (pos.length === 0) return fail('awk: missing program');
          const prog = pos[0];
          const files = pos.slice(1);
          const text =
            files.length === 0
              ? stdin
              : files.map((f) => this.fs.readTextFile(f, session.cwd)).join('');
          const lines = text.split('\n');
          if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
          const printMatch = prog.match(/\{?\s*print\s+([^}]+)\}?/);
          if (!printMatch) return fail(`awk: unsupported program '${prog}'`);
          const fieldsExpr = printMatch[1].split(',').map((s) => s.trim());
          const out = lines.map((line, idx) => {
            const fields = typeof sep === 'string' ? line.split(sep) : line.trim().split(sep);
            return fieldsExpr
              .map((expr) => {
                if (expr === '$0') return line;
                if (expr === 'NR') return String(idx + 1);
                if (expr === 'NF') return String(fields.length);
                const m = expr.match(/^\$(\d+)$/);
                if (m) return fields[Number(m[1]) - 1] ?? '';
                return expr.replace(/^["']|["']$/g, '');
              })
              .join(' ');
          });
          return ok(out.length ? `${out.join('\n')}\n` : '');
        }

        case 'diff': {
          const files = args.filter((a) => !a.startsWith('-'));
          if (files.length < 2) return fail('diff: missing file operand');
          const aLines = this.fs.readTextFile(files[0], session.cwd).split('\n');
          const bLines = this.fs.readTextFile(files[1], session.cwd).split('\n');
          const diffs: string[] = [];
          const maxLen = Math.max(aLines.length, bLines.length);
          for (let i = 0; i < maxLen; i += 1) {
            if (aLines[i] !== bLines[i]) {
              if (aLines[i] !== undefined) diffs.push(`- ${i + 1}: ${aLines[i]}`);
              if (bLines[i] !== undefined) diffs.push(`+ ${i + 1}: ${bLines[i]}`);
            }
          }
          if (diffs.length === 0) return ok();
          return {
            stdout: `--- ${files[0]}\n+++ ${files[1]}\n${diffs.join('\n')}\n`,
            stderr: '',
            exitCode: 1,
            engine: 'busybox-wasm',
          };
        }

        case 'touch': {
          if (args.length === 0) return fail('touch: missing file operand');
          for (const f of args) {
            if (!this.fs.exists(f, session.cwd)) {
              this.fs.writeTextFile(f, '', session.cwd);
            } else {
              const st = this.fs.stat(f, session.cwd);
              if (st?.kind === 'file') {
                this.fs.writeTextFile(f, this.fs.readTextFile(f, session.cwd), session.cwd);
              }
            }
          }
          return ok();
        }

        case 'mkdir': {
          let parents = false;
          const dirs: string[] = [];
          for (const a of args) {
            if (a === '-p') parents = true;
            else if (!a.startsWith('-')) dirs.push(a);
          }
          if (dirs.length === 0) return fail('mkdir: missing operand');
          for (const d of dirs) {
            this.fs.mkdir(d, parents, session.cwd);
          }
          return ok();
        }

        case 'rm': {
          let recursive = false;
          let force = false;
          const targets: string[] = [];
          for (const a of args) {
            if (a.startsWith('-') && a.length > 1) {
              if (a.includes('r') || a.includes('R')) recursive = true;
              if (a.includes('f')) force = true;
            } else {
              targets.push(a);
            }
          }
          if (targets.length === 0) return force ? ok() : fail('rm: missing operand');
          for (const t of targets) {
            this.fs.remove(t, { recursive, force, cwd: session.cwd });
          }
          return ok();
        }

        case 'rmdir': {
          if (args.length === 0) return fail('rmdir: missing operand');
          for (const d of args) {
            this.fs.remove(d, { recursive: false, force: false, cwd: session.cwd });
          }
          return ok();
        }

        case 'cp': {
          let recursive = false;
          const pos: string[] = [];
          for (const a of args) {
            if (a.startsWith('-') && a.length > 1) {
              if (a.includes('r') || a.includes('R')) recursive = true;
            } else {
              pos.push(a);
            }
          }
          if (pos.length < 2) return fail('cp: missing file operand');
          const dst = pos[pos.length - 1];
          for (const src of pos.slice(0, -1)) {
            this.fs.copy(src, dst, { recursive, cwd: session.cwd });
          }
          return ok();
        }

        case 'mv': {
          const pos = args.filter((a) => !a.startsWith('-'));
          if (pos.length < 2) return fail('mv: missing file operand');
          const dst = pos[pos.length - 1];
          for (const src of pos.slice(0, -1)) {
            this.fs.move(src, dst, session.cwd);
          }
          return ok();
        }

        case 'stat': {
          if (args.length === 0) return fail('stat: missing operand');
          const lines: string[] = [];
          for (const f of args) {
            const st = this.fs.stat(f, session.cwd);
            if (!st) return fail(`stat: cannot stat '${f}': No such file or directory`);
            lines.push(
              `  File: ${st.path}\n  Type: ${st.kind === 'dir' ? 'directory' : st.isBinary ? 'binary file' : 'regular file'}\n  Size: ${st.size} bytes\nModify: ${new Date(st.mtimeMs).toISOString()}`
            );
          }
          return ok(`${lines.join('\n')}\n`);
        }

        case 'basename':
          if (!args[0]) return fail('basename: missing operand');
          return ok(`${basenamePosix(args[0])}\n`);

        case 'dirname':
          if (!args[0]) return fail('dirname: missing operand');
          return ok(`${parentPosixDir(normalizePosixPath(args[0], session.cwd))}\n`);

        case 'realpath':
          return ok(`${normalizePosixPath(args[0] ?? '.', session.cwd)}\n`);

        case 'du': {
          const target = args.find((a) => !a.startsWith('-')) ?? '.';
          const abs = normalizePosixPath(target, session.cwd);
          const entries = this.fs.listAllEntries(abs);
          let total = 0;
          for (const e of entries) {
            if (e.kind === 'file') {
              total += e.bytes ? e.bytes.byteLength : new TextEncoder().encode(e.content ?? '').byteLength;
            }
          }
          return ok(`${formatHumanBytes(total)}\t${target}\n`);
        }

        case 'df': {
          const stats = this.fs.getStorageStats();
          return ok(
            `Filesystem          Type       Files  Used     Mounted on\n` +
              `indexeddb-vfs       wasm-idb   ${String(stats.fileCount).padEnd(6)} ${formatHumanBytes(stats.totalBytes).padEnd(8)} ${WORKSPACE_MOUNT}\n`
          );
        }

        case 'uname': {
          const flag = args[0] ?? '-s';
          if (flag === '-a') {
            return ok('Linux wasm-browser 6.8.0-wasm32 #1 BusyBox+QuickJS+WASI wasm32 GNU/Linux\n');
          }
          if (flag === '-m') return ok('wasm32\n');
          if (flag === '-r') return ok('6.8.0-wasm32\n');
          if (flag === '-n') return ok('wasm-browser\n');
          return ok('Linux\n');
        }

        case 'whoami':
          return ok('uor\n');

        case 'id':
          return ok('uid=1000(uor) gid=1000(uor) groups=1000(uor),wasm\n');

        case 'hostname':
          return ok('wasm-browser\n');

        case 'date': {
          const now = new Date();
          if (args.includes('+%s')) return ok(`${Math.floor(now.getTime() / 1000)}\n`);
          if (args.includes('-u')) return ok(`${now.toUTCString()}\n`);
          return ok(`${now.toString()}\n`);
        }

        case 'uptime': {
          const sec = Math.floor((Date.now() - this.bootTimeMs) / 1000);
          return ok(`up ${sec}s, 1 browser tab, client-side WebAssembly runtime (0 server shells)\n`);
        }

        case 'env':
        case 'printenv': {
          if (args[0]) {
            return env[args[0]] !== undefined
              ? ok(`${env[args[0]]}\n`)
              : { stdout: '', stderr: '', exitCode: 1, engine: 'busybox-wasm' };
          }
          return ok(
            Object.entries(env)
              .map(([k, v]) => `${k}=${v}`)
              .join('\n') + '\n'
          );
        }

        case 'export': {
          if (args.length === 0) {
            return ok(
              Object.entries(session.env)
                .map(([k, v]) => `export ${k}="${v}"`)
                .join('\n') + '\n'
            );
          }
          for (const a of args) {
            const idx = a.indexOf('=');
            if (idx > 0) {
              session.env[a.slice(0, idx)] = a.slice(idx + 1);
            }
          }
          return ok();
        }

        case 'unset': {
          for (const a of args) delete session.env[a];
          return ok();
        }

        case 'which':
        case 'type': {
          if (!args[0]) return fail(`${cmd}: missing operand`);
          const found = (BUILTIN_COMMANDS as readonly string[]).includes(args[0]);
          if (!found) return fail(`${args[0]} not found`);
          return ok(cmd === 'type' ? `${args[0]} is a client-side wasm builtin (/bin/${args[0]})\n` : `/bin/${args[0]}\n`);
        }

        case 'seq': {
          const nums = args.map(Number);
          const start = nums.length >= 2 ? nums[0] : 1;
          const end = nums.length >= 2 ? nums[nums.length - 1] : nums[0] || 0;
          const step = nums.length === 3 ? nums[1] : 1;
          if (step === 0) return fail('seq: zero increment');
          const out: number[] = [];
          for (let n = start; step > 0 ? n <= end : n >= end; n += step) {
            out.push(n);
            if (out.length > 10000) break;
          }
          return ok(out.length ? `${out.join('\n')}\n` : '');
        }

        case 'rev': {
          const text = args[0] ? this.fs.readTextFile(args[0], session.cwd) : stdin;
          const lines = text.split('\n');
          if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
          return ok(lines.map((l) => l.split('').reverse().join('')).join('\n') + (lines.length ? '\n' : ''));
        }

        case 'nl': {
          const text = args[0] ? this.fs.readTextFile(args[0], session.cwd) : stdin;
          const lines = text.split('\n');
          if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
          return ok(lines.map((l, i) => `${String(i + 1).padStart(6)}\t${l}`).join('\n') + (lines.length ? '\n' : ''));
        }

        case 'tee': {
          let append = false;
          const targets: string[] = [];
          for (const a of args) {
            if (a === '-a') append = true;
            else targets.push(a);
          }
          for (const t of targets) {
            if (append) this.fs.appendTextFile(t, stdin, session.cwd);
            else this.fs.writeTextFile(t, stdin, session.cwd);
          }
          return ok(stdin);
        }

        case 'xargs': {
          const items = stdin.trim() ? stdin.trim().split(/\s+/) : [];
          const sub = args.length > 0 ? [...args, ...items] : ['echo', ...items];
          return this.execSingleCommand(sub, '', session, env);
        }

        case 'base64': {
          const decode = args.includes('-d') || args.includes('--decode');
          const fileArg = args.find((a) => !a.startsWith('-'));
          const text = fileArg ? this.fs.readTextFile(fileArg, session.cwd) : stdin;
          return ok(`${decode ? decodeBase64(text) : encodeBase64(text)}\n`);
        }

        case 'sha256sum': {
          const files = args.filter((a) => !a.startsWith('-'));
          if (files.length === 0) {
            const hex = await sha256Hex(new TextEncoder().encode(stdin));
            return ok(`${hex}  -\n`);
          }
          const rows: string[] = [];
          for (const f of files) {
            const bytes = this.fs.readBinaryFile(f, session.cwd);
            const hex = await sha256Hex(bytes);
            rows.push(`${hex}  ${f}`);
          }
          return ok(`${rows.join('\n')}\n`);
        }

        case 'test':
        case '[': {
          const cleaned = cmd === '[' && args[args.length - 1] === ']' ? args.slice(0, -1) : args;
          let pass = false;
          if (cleaned.length === 2) {
            const [op, val] = cleaned;
            const st = this.fs.stat(val, session.cwd);
            if (op === '-f') pass = st?.kind === 'file';
            else if (op === '-d') pass = st?.kind === 'dir';
            else if (op === '-e') pass = Boolean(st);
            else if (op === '-z') pass = val.length === 0;
            else if (op === '-n') pass = val.length > 0;
          } else if (cleaned.length === 3) {
            const [a, op, b] = cleaned;
            if (op === '=' || op === '==') pass = a === b;
            else if (op === '!=') pass = a !== b;
            else if (op === '-eq') pass = Number(a) === Number(b);
            else if (op === '-ne') pass = Number(a) !== Number(b);
            else if (op === '-gt') pass = Number(a) > Number(b);
            else if (op === '-lt') pass = Number(a) < Number(b);
          }
          return { stdout: '', stderr: '', exitCode: pass ? 0 : 1, engine: 'busybox-wasm' };
        }

        case 'history':
          return ok(
            session.history.map((h, i) => `${String(i + 1).padStart(4)}  ${h}`).join('\n') + '\n'
          );

        case 'reset-fs': {
          await this.fs.resetToDefaultWorkspace();
          session.cwd = WORKSPACE_MOUNT;
          session.env.PWD = WORKSPACE_MOUNT;
          return ok('Workspace IndexedDB filesystem reset to default seed files.\n');
        }

        case 'help': {
          return ok(
            [
              'UOR-R4 Client-Side WebAssembly Shell (0 Server Shells)',
              '  Runtime:   QuickJS-Wasm (C -> Wasm) + WASI Preview 1 + POSIX/BusyBox builtins',
              '  Storage:   Browser IndexedDB + In-Memory VFS mounted at /workspace',
              '',
              'WebAssembly runtimes:',
              '  node -e "<js>" | node <file.js>   Execute JavaScript in isolated QuickJS-Wasm',
              '  qjs / js                          Aliases for QuickJS-Wasm',
              '  wasm --self-test                  Run compiled WASI Preview 1 self-test module',
              '  wasm run <file.wasm> [args...]    Execute a WASI Preview 1 .wasm binary against /workspace',
              '  wasm info                         Inspect WebAssembly runtime & IndexedDB VFS stats',
              '',
              'POSIX / BusyBox commands:',
              '  ls, cd, pwd, tree, cat, head, tail, grep, find, wc, sort, uniq, cut, tr, sed, awk, diff,',
              '  echo, printf, touch, mkdir, rm, cp, mv, stat, du, df, uname, env, export, sha256sum, base64, reset-fs',
            ].join('\n') + '\n'
          );
        }

        case 'node':
        case 'js':
        case 'qjs': {
          if (args.includes('-v') || args.includes('--version')) {
            return ok('v20.0.0-quickjs-wasm (QuickJS 0.32.0 compiled to WebAssembly)\n', 'quickjs-wasm');
          }
          let code = '';
          let filename = '<eval>';
          let scriptArgs: string[] = [];
          const evalIdx = args.findIndex((a) => a === '-e' || a === '--eval' || a === '-p');
          if (evalIdx !== -1) {
            const flag = args[evalIdx];
            const expr = args[evalIdx + 1] ?? '';
            code = flag === '-p' ? `console.log(${expr});` : expr;
            scriptArgs = args.slice(evalIdx + 2);
          } else if (args[0] && !args[0].startsWith('-')) {
            filename = args[0];
            code = this.fs.readTextFile(args[0], session.cwd);
            scriptArgs = args.slice(1);
          } else if (stdin.trim()) {
            code = stdin;
          } else {
            return fail('Usage: node -e "<code>" | node -p "<expr>" | node <script.js>');
          }
          const wasmRes = await runQuickJsWasm({
            code,
            filename,
            argv: [filename, ...scriptArgs],
            cwd: session.cwd,
            env,
            fs: this.fs,
          });
          return wasmRes;
        }

        case 'wasm': {
          const sub = args[0] ?? 'info';
          if (sub === '--self-test' || sub === 'self-test') {
            const binary = buildWasiSelfTestBinary();
            return runWasiBinary({
              wasmBytes: binary,
              args: ['self-test.wasm'],
              env,
              cwd: session.cwd,
              fs: this.fs,
            });
          }
          if (sub === 'info') {
            const info = this.getRuntimeInfo();
            const stats = this.fs.getStorageStats();
            return ok(
              [
                `OS:          ${info.os} (${info.kernel})`,
                `JS Engine:   ${info.jsRuntime}`,
                `WASI Engine: ${info.wasiRuntime}`,
                `Filesystem:  ${info.storage} (${stats.fileCount} files, ${formatHumanBytes(stats.totalBytes)})`,
                `Server Shell: DISABLED (100% client-side browser sandbox)`,
              ].join('\n') + '\n',
              'wasi-preview1'
            );
          }
          if (sub === 'run' && args[1]) {
            const wasmBytes = this.fs.readBinaryFile(args[1], session.cwd);
            return runWasiBinary({
              wasmBytes,
              args: args.slice(1),
              env,
              cwd: session.cwd,
              fs: this.fs,
            });
          }
          return fail('Usage: wasm info | wasm --self-test | wasm run <file.wasm> [args...]');
        }

        case 'git':
        case 'python':
        case 'python3':
        case 'cargo':
        case 'rustc':
        case 'rustup':
        case 'npm':
        case 'npx':
        case 'yarn':
        case 'pnpm':
        case 'bun':
        case 'curl':
        case 'wget':
        case 'apt':
        case 'apt-get':
        case 'brew':
        case 'apk':
        case 'yum':
        case 'dnf':
        case 'docker':
        case 'podman':
        case 'kubectl':
        case 'az':
        case 'gcloud':
        case 'aws':
        case 'gh':
          return fail(
            `${cmd}: unavailable in the browser WebAssembly sandbox (server-side shell is disabled).\n` +
              `Use built-in Wasm tools (node/qjs, wasm, grep, rg, find, sed, awk) here, or run the repo locally on your own machine for native ${cmd}.`,
            127
          );

        default:
          return fail(`sh: ${cmd}: command not found (run 'help' for available Wasm & BusyBox commands)`, 127);
      }
    } catch (err) {
      return fail(err instanceof Error ? err.message : String(err));
    }
  }
}

export const GLOBAL_WASM_SHELL = new WasmBrowserShell(GLOBAL_BROWSER_FS);
