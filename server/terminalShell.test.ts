import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  clampSandboxCwd,
  completeSandboxedInput,
  isBlockedShellCommand,
  resolveExitCode,
  runSandboxedShell,
  safeResolveWorkspacePath,
  spawnSandboxedShell,
} from './terminalShell';

function createTempWorkspace(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'uor-term-test-'));
  fs.mkdirSync(path.join(dir, 'src', 'engine'), { recursive: true });
  fs.writeFileSync(path.join(dir, 'CHARTER.md'), '# Charter\n', 'utf8');
  fs.writeFileSync(path.join(dir, 'src', 'engine', 'hopf.ts'), 'export const hopf = 1;\n', 'utf8');
  return dir;
}

test('runSandboxedShell executes commands, streams stdout/stderr, and tracks cd inside sandbox', async () => {
  const ws = createTempWorkspace();
  try {
    const lsRes = await runSandboxedShell({ workspaceRoot: ws, command: 'ls -la' });
    assert.equal(lsRes.exitCode, 0);
    assert.equal(lsRes.cwd, '.');
    assert.ok(lsRes.stdout.includes('CHARTER.md'));
    assert.ok(lsRes.stdout.includes('src'));

    // cd into nested directory persists in returned cwd without polluting stdout
    const cdRes = await runSandboxedShell({ workspaceRoot: ws, command: 'cd src/engine && echo ok' });
    assert.equal(cdRes.exitCode, 0);
    assert.equal(cdRes.stdout.trim(), 'ok');
    assert.equal(cdRes.cwd, 'src/engine');

    // Subsequent command uses updated relCwd
    const nestedLs = await runSandboxedShell({ workspaceRoot: ws, command: 'ls', relCwd: cdRes.cwd });
    assert.equal(nestedLs.exitCode, 0);
    assert.ok(nestedLs.stdout.includes('hopf.ts'));

    // Escaping sandbox via `cd /` is rejected by hardened workspace jail and keeps cwd inside workspace
    const escapeRes = await runSandboxedShell({ workspaceRoot: ws, command: 'cd / && echo escaped', relCwd: 'src' });
    assert.notEqual(escapeRes.exitCode, 0);
    assert.equal(escapeRes.stdout.includes('escaped'), false);
    assert.equal(escapeRes.cwd, 'src');

    // Failing command preserves non-zero exit code & stderr
    const failRes = await runSandboxedShell({ workspaceRoot: ws, command: 'ls definitely_missing_xyz' });
    assert.notEqual(failRes.exitCode, 0);
    assert.ok(failRes.stderr.length > 0);
  } finally {
    fs.rmSync(ws, { recursive: true, force: true });
  }
});

test('spawnSandboxedShell streams chunks cleanly and blocks destructive commands', async () => {
  const ws = createTempWorkspace();
  try {
    const chunks: string[] = [];
    const doneResult = await new Promise<{ exitCode: number; cwd: string }>((resolve) => {
      spawnSandboxedShell(
        { workspaceRoot: ws, command: 'printf "line1\\nline2\\n"' },
        {
          onStdout: (c) => chunks.push(c),
          onStderr: () => {},
          onDone: resolve,
        }
      );
    });
    assert.equal(doneResult.exitCode, 0);
    assert.equal(chunks.join(''), 'line1\nline2\n');

    assert.equal(isBlockedShellCommand('rm -rf /'), true);
    assert.equal(isBlockedShellCommand('ls -la'), false);
    assert.equal(resolveExitCode(null, 'SIGTERM'), 143);
    assert.equal(resolveExitCode(null, 'SIGKILL'), 137);
    assert.equal(resolveExitCode(2, null), 2);
    assert.equal(clampSandboxCwd(ws, '/etc', 'src'), 'src');
    assert.throws(() => safeResolveWorkspacePath(ws, '../../etc/passwd'));

    const blocked = await runSandboxedShell({ workspaceRoot: ws, command: 'rm -rf /' });
    assert.equal(blocked.exitCode, 126);
    assert.ok(blocked.stderr.includes('blocked'));
  } finally {
    fs.rmSync(ws, { recursive: true, force: true });
  }
});

test('completeSandboxedInput completes builtins/commands, nested workspace paths, and blocks sandbox escape', () => {
  const ws = createTempWorkspace();
  try {
    // Builtin command completion
    const cmdRes = completeSandboxedInput({
      workspaceRoot: ws,
      relCwd: '.',
      line: 'hist',
      cursorPos: 4,
    });
    assert.equal(cmdRes.kind, 'command');
    assert.ok(cmdRes.matches.some((m) => m.value === 'history'));

    // Directory path completion appends trailing slash
    const dirRes = completeSandboxedInput({
      workspaceRoot: ws,
      relCwd: '.',
      line: 'cat src/en',
      cursorPos: 10,
    });
    assert.equal(dirRes.kind, 'path');
    assert.equal(dirRes.replaceStart, 4);
    assert.equal(dirRes.matches.length, 1);
    assert.equal(dirRes.matches[0].value, 'src/engine/');
    assert.equal(dirRes.matches[0].isDir, true);

    // File completion inside nested cwd
    const fileRes = completeSandboxedInput({
      workspaceRoot: ws,
      relCwd: 'src/engine',
      line: 'cat ho',
      cursorPos: 6,
    });
    assert.equal(fileRes.matches.length, 1);
    assert.equal(fileRes.matches[0].value, 'hopf.ts');
    assert.equal(fileRes.matches[0].isDir, false);

    // Sandbox traversal attempt returns zero matches
    const escapeRes = completeSandboxedInput({
      workspaceRoot: ws,
      relCwd: '.',
      line: 'cat ../../../et',
      cursorPos: 15,
    });
    assert.equal(escapeRes.matches.length, 0);
  } finally {
    fs.rmSync(ws, { recursive: true, force: true });
  }
});

test('mini-Linux session persists exported env vars and aliases while isolating server secrets', async () => {
  const { buildMiniLinuxEnv, getMiniLinuxInfo, resetMiniLinuxSession } = await import('./terminalShell');
  const ws = createTempWorkspace();
  try {
    // 1. Secret isolation + outbound proxy/CA allowlisting
    const env = buildMiniLinuxEnv(ws, ws, {
      PATH: '/usr/bin:/bin',
      HTTP_PROXY: 'http://127.0.0.1:3128',
      HTTPS_PROXY: 'http://127.0.0.1:3128',
      SSL_CERT_FILE: '/tmp/test-ca.pem',
      GEMINI_API_KEY: 'AIzaSecretShouldNeverLeak',
      GITHUB_CLIENT_SECRET: 'ghs_secret_should_never_leak',
    });
    assert.equal(env.HTTP_PROXY, 'http://127.0.0.1:3128');
    assert.equal(env.HTTPS_PROXY, 'http://127.0.0.1:3128');
    assert.equal(env.CURL_CA_BUNDLE, '/tmp/test-ca.pem');
    assert.equal(env.REQUESTS_CA_BUNDLE, '/tmp/test-ca.pem');
    assert.equal(env.GEMINI_API_KEY, undefined);
    assert.equal(env.GITHUB_CLIENT_SECRET, undefined);
    assert.ok(env.PATH?.includes('.linux/npm/bin'));
    assert.ok(env.PATH?.includes('node_modules/.bin'));

    // 2. Persistent session env vars + aliases across separate invocations
    const s1 = await runSandboxedShell({
      workspaceRoot: ws,
      command: 'export MY_MINI_VAR=hopf_live && alias greet="echo hello_linux"',
      sessionId: 'tab-1',
    });
    assert.equal(s1.exitCode, 0);

    const s2 = await runSandboxedShell({
      workspaceRoot: ws,
      command: 'echo "$MY_MINI_VAR" && greet',
      sessionId: 'tab-1',
    });
    assert.equal(s2.exitCode, 0);
    assert.ok(s2.stdout.includes('hopf_live'));
    assert.ok(s2.stdout.includes('hello_linux'));

    // 3. Session reset clears persisted variables cleanly
    resetMiniLinuxSession(ws, 'tab-1');
    const s3 = await runSandboxedShell({
      workspaceRoot: ws,
      command: 'echo "VAL=$MY_MINI_VAR"',
      sessionId: 'tab-1',
    });
    assert.equal(s3.stdout.trim(), 'VAL=');

    // 4. Blocks attempts to dump host process environ or sensitive system files
    assert.equal(isBlockedShellCommand('cat /proc/self/environ'), true);
    assert.equal(isBlockedShellCommand('cat /etc/passwd'), true);

    // 4b. Jailed cd rejects escaping outside workspace root
    const jailRes = await runSandboxedShell({
      workspaceRoot: ws,
      command: 'cd /etc && pwd',
      sessionId: 'tab-1',
    });
    assert.notEqual(jailRes.exitCode, 0);
    assert.ok(jailRes.stderr.includes('restricted to workspace'));

    // 5. Real Linux runtime info probe
    const info = getMiniLinuxInfo(ws);
    assert.equal(info.shell, 'bash');
    assert.equal(info.internetEnabled, true);
    assert.ok(info.nodeVersion?.startsWith('v'));
  } finally {
    fs.rmSync(ws, { recursive: true, force: true });
  }
});

test('PtySession runs real interactive bash PTY with persistent env, workspace jail, resize, and Ctrl+C SIGINT', async () => {
  const { PtySession } = await import('./ptyTerminal');
  const ws = createTempWorkspace();
  let buf = '';
  const waitForOutput = (needle: string, timeoutMs = 6000): Promise<void> =>
    new Promise((resolve, reject) => {
      if (buf.includes(needle)) {
        resolve();
        return;
      }
      const start = Date.now();
      const iv = setInterval(() => {
        if (buf.includes(needle)) {
          clearInterval(iv);
          resolve();
        } else if (Date.now() - start > timeoutMs) {
          clearInterval(iv);
          reject(new Error(`Timed out waiting for ${JSON.stringify(needle)}; got:\n${buf}`));
        }
      }, 25);
    });

  const pty = new PtySession({
    id: 'pty-test-1',
    workspaceRoot: ws,
    cols: 80,
    rows: 24,
    callbacks: {
      onOutput: (chunk: string) => {
        buf += chunk;
      },
      onExit: () => {},
    },
  });

  try {
    // Wait for initial shell prompt, then verify persistent env & Python REPL execution
    pty.write('export PTY_CHECK=hopf_pty_ok && echo "VAR=$PTY_CHECK"\r');
    await waitForOutput('VAR=hopf_pty_ok');

    // Verify workspace jail inside interactive PTY
    pty.write('cd /etc\r');
    await waitForOutput('restricted to workspace');

    // Verify resize succeeds cleanly without crashing PTY
    pty.resize(110, 32);

    // Verify real Ctrl+C (SIGINT) interrupts a sleeping command before chained echo runs
    // (Use shell quote concatenation so PTY input echo differs from actual executed output)
    pty.write('sleep 20 && echo "DID""_NOT_INTERRUPT"\r');
    await new Promise((r) => setTimeout(r, 250));
    pty.write('\x03');
    await new Promise((r) => setTimeout(r, 200));
    pty.write('echo AFTER_SIGINT_OK\r');
    await waitForOutput('AFTER_SIGINT_OK');
    assert.equal(buf.includes('DID_NOT_INTERRUPT'), false);
  } finally {
    pty.destroy();
    await new Promise((r) => setTimeout(r, 100));
    fs.rmSync(ws, { recursive: true, force: true, maxRetries: 5 });
  }
});

test('real mini-Linux .linux/bin installs working workspace_* CLI commands with pipes and fuzzy path resolution', async () => {
  const ws = createTempWorkspace();
  try {
    // 1. workspace_list lists files skipping .linux
    const listRes = await runSandboxedShell({ workspaceRoot: ws, command: 'workspace_list' });
    assert.equal(listRes.exitCode, 0);
    assert.ok(listRes.stdout.includes('CHARTER.md'));
    assert.ok(listRes.stdout.includes('src/engine/hopf.ts'));
    assert.equal(listRes.stdout.includes('.linux/'), false);

    // 2. workspace_grep works with GNU flags (-rl), typo directory (`src/engines/hopf`), and pipes (`| wc -l`)
    const grepPipeRes = await runSandboxedShell({
      workspaceRoot: ws,
      command: 'workspace_grep -rl "hopf" src/engines/hopf | wc -l',
    });
    assert.equal(grepPipeRes.exitCode, 0);
    assert.equal(grepPipeRes.stderr, '');
    assert.equal(grepPipeRes.stdout.trim(), '1');

    // 3. workspace_read resolves exact and slightly mistyped filenames
    const readRes = await runSandboxedShell({
      workspaceRoot: ws,
      command: 'workspace_read src/engine/hopf_99.ts',
    });
    assert.equal(readRes.exitCode, 0);
    assert.ok(readRes.stdout.includes('export const hopf = 1;'));

    // 4. workspace_write, workspace_replace, and workspace_delete work end-to-end inside sandbox
    const writeRes = await runSandboxedShell({
      workspaceRoot: ws,
      command: 'workspace_write notes/check.txt "alpha beta"',
    });
    assert.equal(writeRes.exitCode, 0);

    const replaceRes = await runSandboxedShell({
      workspaceRoot: ws,
      command: 'workspace_replace notes/check.txt "beta" "gamma"',
    });
    assert.equal(replaceRes.exitCode, 0);
    assert.equal(fs.readFileSync(path.join(ws, 'notes/check.txt'), 'utf8'), 'alpha gamma');

    const delRes = await runSandboxedShell({
      workspaceRoot: ws,
      command: 'workspace_delete notes/check.txt',
    });
    assert.equal(delRes.exitCode, 0);
    assert.equal(fs.existsSync(path.join(ws, 'notes/check.txt')), false);
  } finally {
    fs.rmSync(ws, { recursive: true, force: true });
  }
});

test('isAllowedRequestOrigin accepts published Cloud Run X-Forwarded-Host and rejects spoofed origins', async () => {
  const { isAllowedRequestOrigin } = await import('./oauthHelpers');
  // Published Cloud Run / AI Studio reverse proxy rewrites Host to internal host while forwarding public host in X-Forwarded-Host
  assert.equal(
    isAllowedRequestOrigin(
      'https://ais-pre-2co7auuvduqtr44qjkjwbe-347033088654.us-west2.run.app',
      'localhost:8080',
      'ais-pre-2co7auuvduqtr44qjkjwbe-347033088654.us-west2.run.app'
    ),
    true
  );
  // Handles comma-separated proxy chains and default :443 port normalization
  assert.equal(
    isAllowedRequestOrigin(
      'https://my-app.run.app',
      'internal.service:8080',
      'my-app.run.app:443, proxy.internal'
    ),
    true
  );
  // Strictly blocks cross-site spoofed origins
  assert.equal(
    isAllowedRequestOrigin(
      'https://evil.example.com',
      'localhost:8080',
      'my-app.run.app'
    ),
    false
  );
  assert.equal(isAllowedRequestOrigin(undefined, 'my-app.run.app'), false);
});

test('PtySession pipe-shell fallback executes commands cleanly without python3 and enforces workspace jail', async () => {
  const { PtySession } = await import('./ptyTerminal');
  const ws = createTempWorkspace();
  let buf = '';
  const waitForOutput = (needle: string, timeoutMs = 5000): Promise<void> =>
    new Promise((resolve, reject) => {
      if (buf.includes(needle)) {
        resolve();
        return;
      }
      const start = Date.now();
      const iv = setInterval(() => {
        if (buf.includes(needle)) {
          clearInterval(iv);
          resolve();
        } else if (Date.now() - start > timeoutMs) {
          clearInterval(iv);
          reject(new Error(`Timed out waiting for ${JSON.stringify(needle)}; got:\n${buf}`));
        }
      }, 25);
    });

  const pty = new PtySession({
    id: 'pipe-fallback-test',
    workspaceRoot: ws,
    preferredBackend: 'pipe-shell',
    callbacks: {
      onOutput: (chunk: string) => {
        buf += chunk;
      },
      onExit: () => {},
    },
  });

  try {
    assert.equal(pty.backendMode, 'pipe-shell');
    pty.write('echo PIPE_FALLBACK_OK\r');
    await waitForOutput('PIPE_FALLBACK_OK');
    pty.write('cd /etc\r');
    await waitForOutput('restricted to workspace');
  } finally {
    pty.destroy();
    await new Promise((r) => setTimeout(r, 100));
    fs.rmSync(ws, { recursive: true, force: true, maxRetries: 5 });
  }
});
