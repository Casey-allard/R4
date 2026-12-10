import { spawn, type ChildProcess } from 'node:child_process';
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
const MAX_INPUT_FRAME_BYTES = 16 * 1024;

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

export interface PtySessionCallbacks {
  readonly onOutput: (data: string) => void;
  readonly onExit: (exitCode: number) => void;
}

export class PtySession {
  readonly id: string;
  private readonly child: ChildProcess;
  private stdoutLineBuf = '';
  private closed = false;
  lastActivityAt = Date.now();

  constructor(opts: {
    id: string;
    workspaceRoot: string;
    cols?: number;
    rows?: number;
    callbacks: PtySessionCallbacks;
  }) {
    this.id = sanitizeSessionId(opts.id);
    const root = path.resolve(opts.workspaceRoot);
    const rcPath = ensureWorkspaceBashrc(root);
    const cols = Math.max(20, Math.min(400, Math.round(opts.cols ?? 100)));
    const rows = Math.max(6, Math.min(160, Math.round(opts.rows ?? 24)));

    const env = buildMiniLinuxEnv(root, root, process.env);

    this.child = spawn(
      'python3',
      ['-u', '-c', PYTHON_PTY_SHIM, rcPath, String(cols), String(rows)],
      {
        cwd: root,
        env,
        stdio: ['pipe', 'pipe', 'pipe'],
      }
    );

    this.child.stdout?.on('data', (buf: Buffer) => {
      if (this.closed) return;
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
              if (decoded) opts.callbacks.onOutput(decoded);
            } else if (msg.t === 'e') {
              this.closed = true;
              opts.callbacks.onExit(typeof msg.c === 'number' ? msg.c : 0);
            }
          } catch {
            // Ignore malformed line
          }
        }
        nlIdx = this.stdoutLineBuf.indexOf('\n');
      }
    });

    this.child.on('exit', (code) => {
      if (!this.closed) {
        this.closed = true;
        opts.callbacks.onExit(typeof code === 'number' ? code : 0);
      }
    });
  }

  write(data: string): void {
    if (this.closed || !this.child.stdin || this.child.stdin.destroyed) return;
    this.lastActivityAt = Date.now();
    const safe = data.length > MAX_INPUT_FRAME_BYTES ? data.slice(0, MAX_INPUT_FRAME_BYTES) : data;
    this.child.stdin.write(`${JSON.stringify({ t: 'i', d: safe })}\n`);
  }

  resize(cols: number, rows: number): void {
    if (this.closed || !this.child.stdin || this.child.stdin.destroyed) return;
    this.lastActivityAt = Date.now();
    const safeCols = Math.max(20, Math.min(400, Math.round(cols)));
    const safeRows = Math.max(6, Math.min(160, Math.round(rows)));
    this.child.stdin.write(`${JSON.stringify({ t: 'r', c: safeCols, r: safeRows })}\n`);
  }

  destroy(): void {
    if (this.closed) return;
    this.closed = true;
    try {
      this.child.stdin?.end();
    } catch {
      // ignore
    }
    try {
      this.child.kill('SIGTERM');
    } catch {
      // ignore
    }
    setTimeout(() => {
      try {
        if (!this.child.killed) this.child.kill('SIGKILL');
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
  isAllowedOrigin: (origin: string | undefined, host: string | undefined) => boolean;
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
    if (origin && !isAllowedOrigin(origin, req.headers.host)) {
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
    sendJson({ type: 'ready', sessionId: session.id });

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
          sendJson({ type: 'ready', sessionId: session.id });
        }
      } catch {
        // Ignore invalid JSON frames
      }
    });

    ws.on('close', () => {
      if (fsHintTimer) clearTimeout(fsHintTimer);
      activeSessions.delete(session);
      session.destroy();
    });
  });

  return wss;
}
