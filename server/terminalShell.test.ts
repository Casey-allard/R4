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

    // Escaping sandbox via `cd /` clamps cwd back inside workspace
    const escapeRes = await runSandboxedShell({ workspaceRoot: ws, command: 'cd / && echo escaped', relCwd: 'src' });
    assert.equal(escapeRes.exitCode, 0);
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

