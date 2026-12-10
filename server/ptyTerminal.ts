import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import type http from 'node:http';
import path from 'node:path';
import { WebSocketServer, type WebSocket } from 'ws';
import {
  buildMiniLinuxEnv,
  ensureWorkspaceBashrc,
  sanitizeSessionId,
} from './terminalShell.ts';

const MAX_ACTIVE_PTYS = 8;
const IDLE_TIMEOUT_MS = 30 * 60 * 1000;
const WS_PING_INTERVAL_MS = 25_000;
const MAX_INPUT_FRAME_BYTES = 16 * 1024;

let cachedPythonAvailable: boolean | null = null;
let cachedBashAvailable: boolean | null = null;

function hasBinary(cmd: string, args: readonly string[]): boolean {
  try {
    const res = spawnSync(cmd, [...args], {
      timeout: 2000,
      stdio: 'ignore',
    });
    return !res.error && res.status === 0;
  } catch {
    return false;
  }
}

function isPython3Available(): boolean {
  if (cachedPythonAvailable === null) {
    cachedPythonAvailable = hasBinary('python3', ['--version']);
  }
  return cachedPythonAvailable;
}

function isBashAvailable(): boolean {
  if (cachedBashAvailable === null) {
    cachedBashAvailable = hasBinary('bash', ['--version']);
  }
  return cachedBashAvailable;
}

/**
 * Python 3 stdlib real kernel PTY bridge (`pty.openpty` + `setsid` + `TIOCSCTTY` + `TIOCSWINSZ`).
 * Receives newline-delimited JSON control frames on stdin:
 *   {"t":"i","d":"..."}   -> raw UTF-8 terminal input (keystrokes, \x03 Ctrl+C, \t Tab, etc.)
 *   {"t":"r","c":120,"r":30} -> ioctl TIOCSWINSZ resize + SIGWINCH
 * Emits newline-delimited JSON frames on stdout:
 *   {"t":"o","d":"<base64>"} -> raw PTY bytes from bash / interactive child processes
 *   {"t":"e","c":0}          -> shell exited with code
 */
const PYTHON_PTY_SHIM = `
import base64, errno, fcntl, json, os, pty, select, signal, struct, sys, termios

rcfile = sys.argv[1]
init_cols = max(20, min(400, int(sys.argv[2])))
init_rows = max(6, min(160, int(sys.argv[3])))

master_fd, slave_fd = pty.openpty()

def set_winsize(fd, rows, cols):
    try:
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    except OSError:
        pass

set_winsize(slave_fd, init_rows, init_cols)

pid = os.fork()
if pid == 0:
    os.close(master_fd)
    os.setsid()
    try:
        fcntl.ioctl(slave_fd, termios.TIOCSCTTY, 0)
    except OSError:
        pass
    os.dup2(slave_fd, 0)
    os.dup2(slave_fd, 1)
    os.dup2(slave_fd, 2)
    if slave_fd > 2:
        os.close(slave_fd)
    os.execvp("bash", ["bash", "--rcfile", rcfile, "-i"])
    os._exit(127)

os.close(slave_fd)

def emit(obj):
    try:
        sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\\n")
        sys.stdout.flush()
    except OSError:
        pass

def cleanup(*_args):
    try:
        os.killpg(pid, signal.SIGHUP)
    except OSError:
        pass
    try:
        os.close(master_fd)
    except OSError:
        pass
    sys.exit(0)

signal.signal(signal.SIGTERM, cleanup)
signal.signal(signal.SIGINT, cleanup)

stdin_fd = sys.stdin.fileno()
in_buf = b""
exit_code = 0

try:
    while True:
        rlist, _, _ = select.select([master_fd, stdin_fd], [], [], 0.25)
        if master_fd in rlist:
            try:
                chunk = os.read(master_fd, 8192)
            except OSError as e:
                if e.errno == errno.EIO:
                    chunk = b""
                else:
                    raise
            if not chunk:
                break
            emit({"t": "o", "d": base64.b64encode(chunk).decode("ascii")})
        if stdin_fd in rlist:
            data = os.read(stdin_fd, 8192)
            if not data:
                break
            in_buf += data
            while b"\\n" in in_buf:
                line, in_buf = in_buf.split(b"\\n", 1)
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode("utf-8", errors="ignore"))
                except Exception:
                    continue
                t = msg.get("t")
                if t == "i":
                    raw = msg.get("d", "")
                    if isinstance(raw, str) and raw:
                        try:
                            os.write(master_fd, raw.encode("utf-8"))
                        except OSError:
                            pass
                elif t == "r":
                    cols = max(20, min(400, int(msg.get("c", 80))))
                    rows = max(6, min(160, int(msg.get("r", 24))))
                    set_winsize(master_fd, rows, cols)
                    try:
                        os.killpg(pid, signal.SIGWINCH)
                    except OSError:
                        pass
        wpid, status = os.waitpid(pid, os.WNOHANG)
        if wpid == pid:
            exit_code = os.waitstatus_to_exitcode(status)
            # Drain remaining PTY bytes
            while True:
                r2, _, _ = select.select([master_fd], [], [], 0.05)
                if master_fd not in r2:
                    break
                try:
                    rem = os.read(master_fd, 8192)
                    if not rem:
                        break
                    emit({"t": "o", "d": base64.b64encode(rem).decode("ascii")})
                except OSError:
                    break
            break
finally:
    try:
        os.killpg(pid, signal.SIGHUP)
    except OSError:
        pass
    try:
        os.close(master_fd)
    except OSError:
        pass
    emit({"t": "e", "c": exit_code})
`;

export type PtyBackendMode = 'python-pty' | 'pipe-shell';

export interface PtySessionCallbacks {
  readonly onOutput: (data: string) => void;
  readonly onExit: (exitCode: number) => void;
}

function normalizePipeOutputForXterm(chunk: string): string {
  return chunk.replace(/\r?\n/g, '\r\n');
}

export class PtySession {
  readonly id: string;
  backendMode: PtyBackendMode;
  private readonly root: string;
  private readonly rcPath: string;
  private readonly env: NodeJS.ProcessEnv;
  private readonly callbacks: PtySessionCallbacks;
  private readonly cols: number;
  private readonly rows: number;
  private child!: ChildProcess;
  private stdoutLineBuf = '';
  private closed = false;
  private emittedAnyOutput = false;
  private fallbackAttempted = false;
  private pipeLineBuf = '';
  lastActivityAt = Date.now();

  constructor(opts: {
    id: string;
    workspaceRoot: string;
    cols?: number;
    rows?: number;
    preferredBackend?: 'auto' | PtyBackendMode;
    callbacks: PtySessionCallbacks;
  }) {
    this.id = sanitizeSessionId(opts.id);
    this.root = path.resolve(opts.workspaceRoot);
    this.rcPath = ensureWorkspaceBashrc(this.root);
    this.cols = Math.max(20, Math.min(400, Math.round(opts.cols ?? 100)));
    this.rows = Math.max(6, Math.min(160, Math.round(opts.rows ?? 24)));
    this.env = buildMiniLinuxEnv(this.root, this.root, process.env);
    this.callbacks = opts.callbacks;

    const preferred = opts.preferredBackend ?? 'auto';
    const usePythonPty =
      preferred === 'python-pty' ||
      (preferred === 'auto' && isPython3Available() && isBashAvailable());

    if (usePythonPty) {
      this.backendMode = 'python-pty';
      this.spawnPythonPty();
    } else {
      this.backendMode = 'pipe-shell';
      this.fallbackAttempted = true;
      this.spawnPipeShell();
    }
  }

  private spawnPythonPty(): void {
    const child = spawn(
      'python3',
      ['-u', '-c', PYTHON_PTY_SHIM, this.rcPath, String(this.cols), String(this.rows)],
      {
        cwd: this.root,
        env: this.env,
        stdio: ['pipe', 'pipe', 'pipe'],
      }
    );
    this.child = child;
    this.stdoutLineBuf = '';

    const fallbackToPipe = () => {
      if (this.closed || this.fallbackAttempted) return false;
      this.fallbackAttempted = true;
      this.backendMode = 'pipe-shell';
      try {
        child.kill('SIGTERM');
      } catch {
        // ignore
      }
      this.spawnPipeShell();
      return true;
    };

    child.stdout?.on('data', (buf: Buffer) => {
      if (this.closed || this.child !== child) return;
      this.lastActivityAt = Date.now();
      this.stdoutLineBuf += buf.toString('utf8');
      let nlIdx = this.stdoutLineBuf.indexOf('\n');
      while (nlIdx !== -1) {
        const line = this.stdoutLineBuf.slice(0, nlIdx).trim();
        this.stdoutLineBuf = this.stdoutLineBuf.slice(nlIdx + 1);
        if (line) {
          try {
            const msg = JSON.parse(line) as { t?: string; d?: string; c?: number };
            if (msg.t === 'o' && typeof msg.d === 'string') {
              const decoded = Buffer.from(msg.d, 'base64').toString('utf8');
              if (decoded) {
                this.emittedAnyOutput = true;
                this.callbacks.onOutput(decoded);
              }
            } else if (msg.t === 'e') {
              if (!this.emittedAnyOutput && fallbackToPipe()) {
                return;
              }
              this.closed = true;
              this.callbacks.onExit(typeof msg.c === 'number' ? msg.c : 0);
            }
          } catch {
            // Ignore malformed line
          }
        }
        nlIdx = this.stdoutLineBuf.indexOf('\n');
      }
    });

    child.on('error', () => {
      if (this.closed || this.child !== child) return;
      if (fallbackToPipe()) return;
      this.closed = true;
      this.callbacks.onExit(127);
    });

    child.on('exit', (code) => {
      if (this.closed || this.child !== child) return;
      if (!this.emittedAnyOutput && code !== 0 && fallbackToPipe()) {
        return;
      }
      this.closed = true;
      this.callbacks.onExit(typeof code === 'number' ? code : 0);
    });
  }

  private spawnPipeShell(): void {
    const useBash = isBashAvailable();
    const shellCmd = useBash ? 'bash' : 'sh';
    const shellArgs = useBash ? ['--rcfile', this.rcPath, '-i'] : ['-i'];

    const child = spawn(shellCmd, shellArgs, {
      cwd: this.root,
      env: this.env,
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    this.child = child;
    this.pipeLineBuf = '';

    const emitChunk = (buf: Buffer) => {
      if (this.closed || this.child !== child) return;
      this.lastActivityAt = Date.now();
      const raw = buf.toString('utf8');
      if (!raw) return;
      // Strip noisy non-tty bash job-control warning on initial startup
      const cleaned = raw.replace(
        /bash: cannot set terminal process group[^\n]*\n?|bash: no job control in this shell\n?/g,
        ''
      );
      if (!cleaned) return;
      this.emittedAnyOutput = true;
      this.callbacks.onOutput(normalizePipeOutputForXterm(cleaned));
    };

    child.stdout?.on('data', emitChunk);
    child.stderr?.on('data', emitChunk);

    child.on('error', (err) => {
      if (this.closed || this.child !== child) return;
      this.callbacks.onOutput(`\r\n[shell error: ${err.message}]\r\n`);
      this.closed = true;
      this.callbacks.onExit(127);
    });

    child.on('exit', (code) => {
      if (this.closed || this.child !== child) return;
      this.closed = true;
      this.callbacks.onExit(typeof code === 'number' ? code : 0);
    });
  }

  write(data: string): void {
    if (this.closed || !this.child?.stdin || this.child.stdin.destroyed) return;
    this.lastActivityAt = Date.now();
    const safe = data.length > MAX_INPUT_FRAME_BYTES ? data.slice(0, MAX_INPUT_FRAME_BYTES) : data;
    if (this.backendMode === 'python-pty') {
      this.child.stdin.write(`${JSON.stringify({ t: 'i', d: safe })}\n`);
      return;
    }

    // Pipe-shell fallback: emulate basic local line echo, backspace, and Ctrl+C SIGINT
    for (const ch of safe) {
      if (ch === '\x03') {
        this.pipeLineBuf = '';
        this.callbacks.onOutput('^C\r\n');
        try {
          this.child.kill('SIGINT');
        } catch {
          // ignore
        }
        this.child.stdin.write('\n');
      } else if (ch === '\r' || ch === '\n') {
        const line = this.pipeLineBuf;
        this.pipeLineBuf = '';
        this.callbacks.onOutput('\r\n');
        this.child.stdin.write(`${line}\n`);
      } else if (ch === '\x7f' || ch === '\b') {
        if (this.pipeLineBuf.length > 0) {
          this.pipeLineBuf = this.pipeLineBuf.slice(0, -1);
          this.callbacks.onOutput('\b \b');
        }
      } else if (ch >= ' ' || ch === '\t') {
        this.pipeLineBuf += ch;
        this.callbacks.onOutput(ch);
      }
    }
  }

  resize(cols: number, rows: number): void {
    if (this.closed || !this.child?.stdin || this.child.stdin.destroyed) return;
    if (this.backendMode !== 'python-pty') return;
    this.lastActivityAt = Date.now();
    const safeCols = Math.max(20, Math.min(400, Math.round(cols)));
    const safeRows = Math.max(6, Math.min(160, Math.round(rows)));
    this.child.stdin.write(`${JSON.stringify({ t: 'r', c: safeCols, r: safeRows })}\n`);
  }

  destroy(): void {
    if (this.closed) return;
    this.closed = true;
    try {
      this.child?.stdin?.end();
    } catch {
      // ignore
    }
    try {
      this.child?.kill('SIGTERM');
    } catch {
      // ignore
    }
    const target = this.child;
    setTimeout(() => {
      try {
        if (target && !target.killed) target.kill('SIGKILL');
      } catch {
        // ignore
      }
    }, 400).unref();
  }
}

export function attachPtyWebSocketServer(params: {
  server: http.Server;
  workspaceRoot: string;
  ensureWorkspaceSeeded: () => void;
  isAllowedOrigin: (
    origin: string | undefined,
    host: string | undefined,
    forwardedHost?: string | string[] | undefined
  ) => boolean;
}): WebSocketServer {
  const { server, workspaceRoot, ensureWorkspaceSeeded, isAllowedOrigin } = params;
  const wss = new WebSocketServer({ noServer: true, maxPayload: 64 * 1024 });
  const activeSessions = new Set<PtySession>();

  const reaper = setInterval(() => {
    const now = Date.now();
    for (const s of activeSessions) {
      if (now - s.lastActivityAt > IDLE_TIMEOUT_MS) {
        s.destroy();
        activeSessions.delete(s);
      }
    }
  }, 60_000);
  reaper.unref();

  server.on('upgrade', (req, socket, head) => {
    const rawUrl = req.url || '';
    let pathname = '';
    try {
      pathname = new URL(rawUrl, 'http://localhost').pathname;
    } catch {
      return;
    }
    if (pathname !== '/api/linux/pty') {
      return;
    }

    const origin = req.headers.origin;
    if (origin && !isAllowedOrigin(origin, req.headers.host, req.headers['x-forwarded-host'])) {
      socket.write('HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n');
      socket.destroy();
      return;
    }

    if (activeSessions.size >= MAX_ACTIVE_PTYS) {
      socket.write('HTTP/1.1 429 Too Many Requests\r\nConnection: close\r\n\r\n');
      socket.destroy();
      return;
    }

    wss.handleUpgrade(req, socket, head, (ws) => {
      wss.emit('connection', ws, req);
    });
  });

  wss.on('connection', (ws: WebSocket, req: http.IncomingMessage) => {
    ensureWorkspaceSeeded();
    const parsed = new URL(req.url || '/api/linux/pty', 'http://localhost');
    const sessionId = sanitizeSessionId(parsed.searchParams.get('sessionId') ?? 'pty-1');
    const cols = Number(parsed.searchParams.get('cols') ?? 100) || 100;
    const rows = Number(parsed.searchParams.get('rows') ?? 24) || 24;

    let fsHintTimer: ReturnType<typeof setTimeout> | null = null;
    let alive = true;
    ws.on('pong', () => {
      alive = true;
    });

    // Keep Cloud Run / reverse-proxy WebSockets warm against idle timeouts
    const pingTimer = setInterval(() => {
      if (ws.readyState !== ws.OPEN) {
        clearInterval(pingTimer);
        return;
      }
      if (!alive) {
        ws.terminate();
        return;
      }
      alive = false;
      try {
        ws.ping();
      } catch {
        clearInterval(pingTimer);
      }
    }, WS_PING_INTERVAL_MS);
    pingTimer.unref();

    const sendJson = (payload: Record<string, unknown>) => {
      if (ws.readyState === ws.OPEN) {
        ws.send(JSON.stringify(payload));
      }
    };

    const spawnSession = (c: number, r: number): PtySession => {
      const s = new PtySession({
        id: sessionId,
        workspaceRoot,
        cols: c,
        rows: r,
        callbacks: {
          onOutput: (data) => sendJson({ type: 'output', data }),
          onExit: (code) => {
            activeSessions.delete(s);
            sendJson({ type: 'exit', code });
          },
        },
      });
      activeSessions.add(s);
      return s;
    };

    let currentCols = cols;
    let currentRows = rows;
    let session = spawnSession(currentCols, currentRows);
    sendJson({ type: 'ready', sessionId: session.id, backend: session.backendMode });

    ws.on('message', (raw) => {
      try {
        const msg = JSON.parse(String(raw)) as {
          type?: string;
          data?: string;
          cols?: number;
          rows?: number;
        };
        if (msg.type === 'input' && typeof msg.data === 'string') {
          session.write(msg.data);
          if (msg.data.includes('\r') || msg.data.includes('\n')) {
            if (fsHintTimer) clearTimeout(fsHintTimer);
            fsHintTimer = setTimeout(() => {
              sendJson({ type: 'fs_hint' });
            }, 700);
          }
        } else if (msg.type === 'resize' && typeof msg.cols === 'number' && typeof msg.rows === 'number') {
          currentCols = msg.cols;
          currentRows = msg.rows;
          session.resize(currentCols, currentRows);
        } else if (msg.type === 'reset') {
          activeSessions.delete(session);
          session.destroy();
          session = spawnSession(currentCols, currentRows);
          sendJson({ type: 'ready', sessionId: session.id, backend: session.backendMode });
        }
      } catch {
        // Ignore invalid JSON frames
      }
    });

    ws.on('close', () => {
      clearInterval(pingTimer);
      if (fsHintTimer) clearTimeout(fsHintTimer);
      activeSessions.delete(session);
      session.destroy();
    });
  });

  return wss;
}
