import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  DEFAULT_VM_NETWORK_CONFIG,
  buildV86NetDeviceConfig,
  describeNetworkMode,
  executeClientSideVmFetch,
  normalizeCustomRelayUrl,
  normalizeStitchChannel,
} from './vmNetworking';
import { isInternal9pSentinel, normalize9pRelPath, shellSingleQuote } from './linuxV86Host';
import { parseMvmNetworkCommand, splitUnquotedShellList } from './mvmHost';

test('bundled VM static assets exist locally in public/vm/ (zero external CDN or GCP shell)', () => {
  const requiredAssets = [
    'public/vm/v86/libv86.js',
    'public/vm/v86/v86.wasm',
    'public/vm/v86/seabios.bin',
    'public/vm/v86/vgabios.bin',
    'public/vm/images/buildroot-bzimage.bin',
    'public/vm/images/linux-6.18.7-snapshot.bin.gz',
    'public/vm/pkg-mvm/uor_r4_mvm.js',
    'public/vm/pkg-mvm/uor_r4_mvm_bg.wasm',
    'public/vm/mvm-worker.mjs',
    'public/vm/pyodide-worker.mjs',
  ];
  for (const rel of requiredAssets) {
    const abs = path.resolve(process.cwd(), rel);
    assert.ok(fs.existsSync(abs), `Missing bundled asset: ${rel}`);
    const stat = fs.statSync(abs);
    assert.ok(stat.size > 1000, `Bundled asset looks truncated (${stat.size}B): ${rel}`);
  }

  // Guard against browser environments (e.g. iframe hosts / polyfills) that inject `window.process`
  // without Node's `global.setImmediate`.
  const libV86 = fs.readFileSync(path.resolve(process.cwd(), 'public/vm/v86/libv86.js'), 'utf8');
  assert.equal(
    libV86.includes('if("undefined"!==typeof process)G.prototype.yield='),
    false,
    'libv86.js must guard Node yield branch with process.versions.node and global.setImmediate'
  );
  assert.ok(
    libV86.includes(
      'if("undefined"!==typeof process&&process.versions&&process.versions.node&&"undefined"!==typeof global&&"function"===typeof global.setImmediate)G.prototype.yield='
    ),
    'Expected guarded Node yield check in libv86.js'
  );
});

test('default networking uses v86 FetchNetworkAdapter with zero Google proxy or paid relay', () => {
  assert.equal(DEFAULT_VM_NETWORK_CONFIG.mode, 'browser-fetch');
  assert.equal(DEFAULT_VM_NETWORK_CONFIG.customRelayUrl, '');

  const netDevice = buildV86NetDeviceConfig(DEFAULT_VM_NETWORK_CONFIG);
  assert.ok(netDevice);
  assert.equal(netDevice.type, 'ne2k');
  assert.equal(netDevice.relay_url, 'fetch');
  assert.equal(netDevice.dns_method, 'doh');
  assert.equal(netDevice.vm_ip, '192.168.86.100');
  assert.equal('cors_proxy' in netDevice, false);
});

test('stitch-p2p and offline modes never attach an external relay server', () => {
  const stitchNet = buildV86NetDeviceConfig({
    ...DEFAULT_VM_NETWORK_CONFIG,
    mode: 'stitch-p2p',
  });
  assert.deepEqual(stitchNet, { type: 'ne2k' });

  const offlineNet = buildV86NetDeviceConfig({
    ...DEFAULT_VM_NETWORK_CONFIG,
    mode: 'offline',
  });
  assert.equal(offlineNet, undefined);
});

test('custom relay validation enforces TLS for remote hosts and rejects embedded credentials', () => {
  assert.equal(normalizeCustomRelayUrl(''), null);
  assert.equal(normalizeCustomRelayUrl('wisps://relay.example.com/'), 'wisps://relay.example.com/');
  assert.equal(normalizeCustomRelayUrl('wss://relay.example.com/ws'), 'wss://relay.example.com/ws');
  assert.equal(normalizeCustomRelayUrl('http://127.0.0.1:8787'), 'http://127.0.0.1:8787/');
  assert.equal(normalizeCustomRelayUrl('ws://localhost:9000/wisp'), 'ws://localhost:9000/wisp');

  assert.throws(() => normalizeCustomRelayUrl('http://remote.example.com/relay'), /loopback|localhost/i);
  assert.throws(() => normalizeCustomRelayUrl('ws://remote.example.com/relay'), /loopback|localhost/i);
  assert.throws(() => normalizeCustomRelayUrl('https://user:pass@relay.example.com'), /credentials/i);
  assert.throws(() => normalizeCustomRelayUrl('ftp://relay.example.com'), /protocol/i);

  const customV86 = buildV86NetDeviceConfig({
    ...DEFAULT_VM_NETWORK_CONFIG,
    mode: 'custom-relay',
    customRelayUrl: 'wisps://my-own-relay.example/',
  });
  assert.deepEqual(customV86, {
    type: 'ne2k',
    relay_url: 'wisps://my-own-relay.example/',
  });
});

test('offline client fetch blocks outbound network requests cleanly', async () => {
  const res = await executeClientSideVmFetch('https://api.github.com/zen', {
    ...DEFAULT_VM_NETWORK_CONFIG,
    mode: 'offline',
  });
  assert.equal(res.ok, false);
  assert.equal(res.transport, 'offline');
  assert.match(res.error || '', /Offline/i);
});

test('9p path normalization, sentinel filtering, and MVM network command parser', () => {
  assert.equal(normalize9pRelPath('/src//App.tsx/'), 'src/App.tsx');
  assert.equal(normalize9pRelPath('\\docs\\readme.md'), 'docs/readme.md');
  assert.equal(isInternal9pSentinel('.uor_boot_in_1234'), true);
  assert.equal(isInternal9pSentinel('.uor_cmd_abcd.sh'), true);
  assert.equal(isInternal9pSentinel('.uor_rpc_go_99aabb'), true);
  assert.equal(isInternal9pSentinel('.uor_stdin_99aabb'), true);
  assert.equal(isInternal9pSentinel('src/App.tsx'), false);
  assert.equal(shellSingleQuote("/workspace/a'b"), "'/workspace/a'\\''b'");
  assert.equal(normalizeStitchChannel('  My Team #1!  '), 'my-team--1-');
  assert.match(describeNetworkMode('browser-fetch').detail, /zero Google Cloud/i);

  assert.deepEqual(parseMvmNetworkCommand('net-status'), { kind: 'net-status' });
  assert.deepEqual(parseMvmNetworkCommand('curl -s https://api.github.com/zen'), {
    kind: 'fetch',
    url: 'https://api.github.com/zen',
    method: 'GET',
  });
  assert.deepEqual(parseMvmNetworkCommand('stitch-fetch stitch://local/README.md'), {
    kind: 'fetch',
    url: 'stitch://local/README.md',
    method: 'GET',
  });
  assert.equal(parseMvmNetworkCommand('cc -o app app.c'), null);
  assert.deepEqual(splitUnquotedShellList('uname -a && net-status; echo "a && b"'), [
    { cmd: 'uname -a', op: '&&' },
    { cmd: 'net-status', op: ';' },
    { cmd: 'echo "a && b"', op: null },
  ]);
});
