import test from 'node:test';
import assert from 'node:assert/strict';
import {
  extractTextFromPdfBytes,
  formatAttachedFilesForPrompt,
  ingestFolderFileList,
  ingestUploadedFiles,
} from './localFolderBridge';

function makeMockFile(name: string, content: string | Uint8Array, relPath?: string, type = 'text/plain'): File {
  const blobPart = typeof content === 'string' ? content : new Uint8Array(content);
  const file = new File([blobPart], name, { type });
  if (relPath) {
    Object.defineProperty(file, 'webkitRelativePath', {
      value: relPath,
      configurable: true,
    });
  }
  return file;
}

test('ingestFolderFileList strips shared root folder, skips ignored dirs and binary files', async () => {
  const files = [
    makeMockFile('README.md', '# My Project\nHello world', 'my-app/README.md', 'text/markdown'),
    makeMockFile('index.ts', 'export const answer = 42;\n', 'my-app/src/index.ts', 'text/typescript'),
    makeMockFile('data.csv', 'name,score\nAda,99\n', 'my-app/data/data.csv', 'text/csv'),
    makeMockFile('dep.js', 'module.exports = 1;', 'my-app/node_modules/pkg/dep.js', 'text/javascript'),
    makeMockFile('config', '[core]', 'my-app/.git/config', 'text/plain'),
    makeMockFile('photo.png', new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x00, 0x01]), 'my-app/photo.png', 'image/png'),
  ];

  const session = await ingestFolderFileList(files);
  assert.equal(session.name, 'my-app');
  assert.equal(session.mode, 'browser-import');
  assert.equal(session.rootHandle, null);
  assert.deepEqual(
    session.files.map((f) => f.path),
    ['data/data.csv', 'README.md', 'src/index.ts']
  );
  assert.equal(session.skippedCount, 1); // photo.png skipped
});

test('ingestUploadedFiles reads text/code/PDF files, deduplicates collisions, and warns on binary', async () => {
  const simplePdf =
    '%PDF-1.4\n1 0 obj\n<< /Length 44 >>\nstream\nBT /F1 12 Tf (Hello from local PDF) Tj ET\nendstream\nendobj\n%%EOF';

  const result = await ingestUploadedFiles(
    [
      makeMockFile('notes.md', '# Meeting Notes\nShip Gemma-4 E4B.', undefined, 'text/markdown'),
      makeMockFile('spec.pdf', simplePdf, undefined, 'application/pdf'),
      makeMockFile('bin.dat', new Uint8Array([0x00, 0x01, 0x02, 0x03]), undefined, 'application/octet-stream'),
    ],
    ['uploads/notes.md']
  );

  assert.equal(result.files.length, 2);
  assert.equal(result.files[0].path, 'uploads/notes_2.md');
  assert.equal(result.files[1].path, 'uploads/spec.pdf.md');
  assert.match(result.files[1].content, /Hello from local PDF/);
  assert.deepEqual(result.skippedNames, ['bin.dat']);
  assert.equal(result.warnings.length, 1);
});

test('extractTextFromPdfBytes decodes TJ arrays and escaped parentheses', async () => {
  const pdf =
    '%PDF-1.4\nstream\nBT [(UOR-R4 ) -10 (\\(Gemma-4\\) Ready)] TJ ET\nendstream\n%%EOF';
  const text = await extractTextFromPdfBytes(new TextEncoder().encode(pdf));
  assert.equal(text, 'UOR-R4 (Gemma-4) Ready');
});

test('formatAttachedFilesForPrompt budgets multi-file content and hints workspace_read on truncation', () => {
  const big = 'line\n'.repeat(1200);
  const formatted = formatAttachedFilesForPrompt(
    [
      { path: 'uploads/small.txt', content: 'short content' },
      { path: 'uploads/large.log', content: big },
    ],
    1000
  );

  assert.match(formatted, /uploads\/small\.txt/);
  assert.match(formatted, /short content/);
  assert.match(formatted, /uploads\/large\.log/);
  assert.match(formatted, /workspace_read\("uploads\/large\.log"\)/);
});
