import assert from 'node:assert/strict';
import test from 'node:test';
import {
  clearRememberedFolderHandle,
  hasIgnoredDirSegment,
  isPathIgnoredByGitignore,
  loadRememberedFolderHandle,
  parseSimpleGitignore,
  saveRememberedFolderHandle,
} from './localFolderBridge.ts';

test('hasIgnoredDirSegment allows .antigravity, .agent, .cursor, and .github while skipping .git and node_modules', () => {
  assert.equal(hasIgnoredDirSegment(['.antigravity', 'rules', 'uor-r4.md']), false);
  assert.equal(hasIgnoredDirSegment(['.agent', 'workflows', 'deploy.md']), false);
  assert.equal(hasIgnoredDirSegment(['.cursor', 'rules', 'r4.mdc']), false);
  assert.equal(hasIgnoredDirSegment(['.github', 'workflows', 'pages.yml']), false);

  assert.equal(hasIgnoredDirSegment(['.git', 'config']), true);
  assert.equal(hasIgnoredDirSegment(['node_modules', 'pkg', 'index.js']), true);
  assert.equal(hasIgnoredDirSegment(['.vscode', 'settings.json']), true);
});

test('parseSimpleGitignore and isPathIgnoredByGitignore match logs, trailing-slash dirs, and suffix globs cleanly', () => {
  const patterns = parseSimpleGitignore(`
# build artifacts
tmp/
*.log
out/bin
  `);
  assert.deepEqual(patterns, ['tmp/', '*.log', 'out/bin']);

  assert.equal(isPathIgnoredByGitignore('tmp/cache.txt', patterns), true);
  assert.equal(isPathIgnoredByGitignore('debug.log', patterns), true);
  assert.equal(isPathIgnoredByGitignore('src/run.log', patterns), true);
  assert.equal(isPathIgnoredByGitignore('out/bin/trainer', patterns), true);

  assert.equal(isPathIgnoredByGitignore('src/engine/hopf.ts', patterns), false);
  assert.equal(isPathIgnoredByGitignore('.agent/rules/uor-r4.md', patterns), false);
});

test('remembered folder handle helpers degrade safely when indexedDB is absent', async () => {
  const loaded = await loadRememberedFolderHandle();
  assert.equal(loaded, null);
  await clearRememberedFolderHandle();
  await saveRememberedFolderHandle({ name: 'R4' } as FileSystemDirectoryHandle);
});
