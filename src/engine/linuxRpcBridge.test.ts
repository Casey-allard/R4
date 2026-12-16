import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  RPC_GO_PREFIX,
  extractRpcGoId,
  decodeNullSeparatedArgs,
  buildShellCommandFromArgv,
  resolvePythonRpcSpec,
  resolveAptNoopMessage,
  sanitizeLinuxCommand,
  buildGuestRpcBootstrapScript,
} from './linuxRpcBridge.ts';

const enc = new TextEncoder();

describe('linuxRpcBridge', () => {
  it('extracts valid RPC trigger IDs and ignores unrelated files', () => {
    assert.equal(extractRpcGoId(`${RPC_GO_PREFIX}abc123`), 'abc123');
    assert.equal(extractRpcGoId(`/${RPC_GO_PREFIX}9f0e-12_3`), '9f0e-12_3');
    assert.equal(extractRpcGoId('.uor_rpc_req_abc123'), null);
    assert.equal(extractRpcGoId('README.md'), null);
    assert.equal(extractRpcGoId(`${RPC_GO_PREFIX}bad/path`), null);
  });

  it('decodes NUL-delimited argv preserving spaces, quotes, and newlines', () => {
    const payload = enc.encode('python3\0/workspace/sub\0-c\0print("hi\\nthere")\0arg with spaces\0');
    const decoded = decodeNullSeparatedArgs(payload);
    assert.deepEqual(decoded, {
      tool: 'python3',
      cwd: '/workspace/sub',
      args: ['-c', 'print("hi\\nthere")', 'arg with spaces'],
    });
  });

  it('rejects empty or truncated RPC payloads', () => {
    assert.equal(decodeNullSeparatedArgs(new Uint8Array(0)), null);
    assert.equal(decodeNullSeparatedArgs(enc.encode('onlytool\0')), null);
  });

  it('quotes argv safely and normalizes gcc/clang to cc', () => {
    assert.equal(
      buildShellCommandFromArgv('gcc', ['hello.c', '-o', 'my app']),
      `cc hello.c -o 'my app'`
    );
    assert.equal(
      buildShellCommandFromArgv('jq', [".a | select(. != 'x')", 'data.json']),
      `jq '.a | select(. != '\\''x'\\'')' data.json`
    );
  });

  it('resolves python3 -, pip install, and apt install python3 specs', () => {
    const fromStdin = resolvePythonRpcSpec('python3', ['-', '--flag'], 'print(6 * 7)\n');
    assert.ok(fromStdin);
    assert.equal(fromStdin.kind, 'python-code');
    assert.equal(fromStdin.code, 'print(6 * 7)\n');
    assert.deepEqual(fromStdin.args, ['--flag']);

    const pipInst = resolvePythonRpcSpec('pip', ['install', 'six', 'numpy'], '');
    assert.ok(pipInst);
    assert.equal(pipInst.kind, 'pip-install');
    assert.deepEqual(pipInst.packages, ['six', 'numpy']);

    const aptPy = resolvePythonRpcSpec('apt', ['install', '-y', 'python3'], '');
    assert.ok(aptPy);
    assert.equal(aptPy.kind, 'install-python');

    const aptPkg = resolvePythonRpcSpec('apt', ['install', 'six'], '');
    assert.ok(aptPkg);
    assert.equal(aptPkg.kind, 'pip-install');
    assert.deepEqual(aptPkg.packages, ['six']);
  });

  it('generates a complete guest shim bootstrap script for sudo, bash, node, rg, python3, pip, git, jq, cc, curl, and help', () => {
    const script = buildGuestRpcBootstrapScript();
    for (const expected of [
      '/usr/bin/_uor_rpc',
      '/usr/bin/sudo',
      '/bin/bash',
      '/usr/bin/bash',
      '/usr/bin/node',
      '/usr/bin/js',
      '/usr/bin/qjs',
      '/usr/bin/rg',
      '/usr/bin/python3',
      '/usr/bin/python',
      '/usr/bin/pip',
      '/usr/bin/git',
      '/usr/bin/jq',
      '/usr/bin/curl',
      '/usr/bin/wget',
      '/usr/bin/tree',
      '/usr/bin/workspace_list',
      '/usr/bin/workspace_read',
      '/usr/bin/workspace_grep',
      '/usr/bin/cc',
      '/usr/bin/gcc',
      '/usr/bin/make',
      '/usr/bin/apt',
      '/usr/bin/brew',
      '/usr/bin/yum',
      '/usr/bin/help',
      '/usr/bin/.uor_rpc_v4',
    ]) {
      assert.ok(script.includes(expected), `Missing ${expected} in bootstrap script`);
    }
    assert.ok(script.includes('exec /bin/sh "$@"'));
    assert.ok(script.includes('--files) files_only=1 ;;'));
    assert.ok(!script.includes('ln -sf /bin/sh /bin/bash'));
  });

  it('sanitizes unquoted sudo and flags while preserving quoted strings', () => {
    assert.equal(sanitizeLinuxCommand('sudo apt-get update && sudo -E python3 app.py'), 'apt-get update && python3 app.py');
    assert.equal(sanitizeLinuxCommand('sudo -u root -H ls -la | sudo tee log.txt'), 'ls -la | tee log.txt');
    assert.equal(sanitizeLinuxCommand('echo "sudo is harmless" && sudo pwd'), 'echo "sudo is harmless" && pwd');
  });

  it('handles apt-get update / preinstalled system packages and strips python3- prefix (including leading flags)', () => {
    assert.ok(resolveAptNoopMessage('apt-get', ['update'])?.includes('up to date'));
    assert.ok(resolveAptNoopMessage('apt', ['-qq', 'update'])?.includes('up to date'));
    assert.ok(resolveAptNoopMessage('apt-get', ['-y', 'install', 'jq'])?.includes('preinstalled'));
    assert.ok(resolveAptNoopMessage('apt', ['install', '-y', 'build-essential', 'git'])?.includes('preinstalled'));
    assert.equal(resolveAptNoopMessage('apt', ['install', '-y', 'python3-numpy']), null);

    const numpySpec = resolvePythonRpcSpec('apt-get', ['-y', 'install', 'python3-numpy', 'build-essential'], '');
    assert.ok(numpySpec);
    assert.equal(numpySpec.kind, 'pip-install');
    assert.deepEqual(numpySpec.packages, ['numpy']);

    const brewSympy = resolvePythonRpcSpec('brew', ['install', 'sympy'], '');
    assert.ok(brewSympy);
    assert.equal(brewSympy.kind, 'pip-install');
    assert.deepEqual(brewSympy.packages, ['sympy']);
  });
});
