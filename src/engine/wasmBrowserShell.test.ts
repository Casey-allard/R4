import assert from 'node:assert/strict';
import test from 'node:test';
import { BrowserIndexedDbFs, WORKSPACE_MOUNT, normalizePosixPath } from './browserIndexedDbFs';
import { WasmBrowserShell } from './wasmBrowserShell';

function createTestShell(): WasmBrowserShell {
  const fs = new BrowserIndexedDbFs({ enableIndexedDb: false, seedDefaults: true });
  return new WasmBrowserShell(fs);
}

test('VFS normalizes paths safely and prevents escaping root', () => {
  assert.equal(normalizePosixPath('../../../../etc/passwd', WORKSPACE_MOUNT), '/etc/passwd');
  assert.equal(normalizePosixPath('~/src/../README.md', '/tmp'), '/workspace/README.md');
  assert.equal(normalizePosixPath('./src/engine', WORKSPACE_MOUNT), '/workspace/src/engine');
});

test('POSIX shell executes pwd, ls, mkdir, redirections, pipes, &&/||, and env vars', async () => {
  const shell = createTestShell();

  const pwdRes = await shell.exec('pwd');
  assert.equal(pwdRes.exitCode, 0);
  assert.equal(pwdRes.stdout.trim(), '/workspace');

  const writeRes = await shell.exec(
    'mkdir -p demo/sub && echo "alpha" > demo/sub/notes.txt && echo "beta" >> demo/sub/notes.txt && cat demo/sub/notes.txt | grep beta | wc -l'
  );
  assert.equal(writeRes.exitCode, 0);
  assert.equal(writeRes.stdout.trim(), '1');

  const envRes = await shell.exec('export GREETING=uor-wasm && echo "$GREETING-ok"');
  assert.equal(envRes.exitCode, 0);
  assert.equal(envRes.stdout.trim(), 'uor-wasm-ok');

  const orRes = await shell.exec('false || echo recovered');
  assert.equal(orRes.exitCode, 0);
  assert.equal(orRes.stdout.trim(), 'recovered');

  const sedRes = await shell.exec('sed -i "s/alpha/gamma/g" demo/sub/notes.txt && cat demo/sub/notes.txt');
  assert.equal(sedRes.exitCode, 0);
  assert.equal(sedRes.stdout, 'gamma\nbeta\n');

  const rmRes = await shell.exec('rm -rf demo && test -d demo');
  assert.equal(rmRes.exitCode, 1);
});

test('QuickJS-Wasm executes JavaScript with VFS fs bindings and enforces infinite-loop timeout', async () => {
  const shell = createTestShell();

  const jsRes = await shell.exec(
    'node -e "const fs = require(\'fs\'); fs.writeFileSync(\'calc.txt\', String(6 * 7)); console.log(fs.readFileSync(\'calc.txt\'));"'
  );
  assert.equal(jsRes.exitCode, 0);
  assert.equal(jsRes.engine, 'quickjs-wasm');
  assert.equal(jsRes.stdout.trim(), '42');
  assert.equal(shell.fs.readTextFile('calc.txt', WORKSPACE_MOUNT), '42');

  const scriptRes = await shell.exec(
    'echo "console.log(process.platform, 2 + 2);" > run.js && qjs run.js'
  );
  assert.equal(scriptRes.exitCode, 0);
  assert.equal(scriptRes.stdout.trim(), 'wasm32 4');

  // Verify interrupt handler stops runaway loops safely without hanging host
  const loopRes = await shell.exec('node -e "while (true) {}"');
  assert.notEqual(loopRes.exitCode, 0);
  assert.match(loopRes.stderr, /interrupted/i);
});

test('WASI Preview 1 runtime executes compiled WebAssembly binary via wasm --self-test', async () => {
  const shell = createTestShell();
  const res = await shell.exec('wasm --self-test');
  assert.equal(res.exitCode, 0);
  assert.equal(res.engine, 'wasi-preview1');
  assert.match(res.stdout, /WASI Preview 1 runtime OK/);
});

test('Tab completion completes builtin commands and workspace file paths', () => {
  const shell = createTestShell();
  const cmdComp = shell.complete('un', 2, 'wasm-1');
  assert.ok(cmdComp.matches.some((m) => m.display === 'uname'));

  const pathComp = shell.complete('cat src/', 8, 'wasm-1');
  assert.ok(pathComp.matches.length > 0);
});

test('Host-only native binaries return clear sandbox explanation (0 server shells)', async () => {
  const shell = createTestShell();
  for (const cmd of [
    'git status',
    'npm install -g @microsoft/azure-cli',
    'yarn add foo',
  ]) {
    const res = await shell.exec(cmd);
    assert.equal(res.exitCode, 127);
    assert.match(res.stderr, /server-side shell is disabled/i);
  }
});

test('rg searches workspace files recursively with line numbers and ignores common ripgrep flags', async () => {
  const shell = createTestShell();
  await shell.exec('mkdir -p /workspace/src && printf "alpha\\nhopfStep\\nomega\\n" > /workspace/src/demo.ts');
  const res = await shell.exec('rg --no-heading --line-number hopfStep');
  assert.equal(res.exitCode, 0);
  assert.match(res.stdout, /src\/demo\.ts:2:hopfStep/);
});
