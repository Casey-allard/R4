import test from 'node:test';
import assert from 'node:assert/strict';
import {
  formatRetrievedChunksForPrompt,
  retrieveRelevantFileChunks,
} from './localRagRetriever';

test('retrieveRelevantFileChunks locates deeply buried passages in large documents within budget', () => {
  const filler = Array.from({ length: 120 }, (_, i) => `Line ${i + 1}: generic quarterly notes and routine status update.`).join('\n');
  const needle =
    'Line 121: CRITICAL_TOKEN_BUDGET = 4096;\nLine 122: The Hopf quaternion stabilizer prevents drift on layer 28.\nLine 123: End of core invariant.';
  const trailing = Array.from({ length: 80 }, (_, i) => `Line ${i + 124}: appendix table row ${i}.`).join('\n');

  const docs = [
    { path: 'uploads/big_report.md', content: `${filler}\n${needle}\n${trailing}` },
    { path: 'README.md', content: '# Intro\nHello world.' },
  ];

  const chunks = retrieveRelevantFileChunks(docs, 'What is CRITICAL_TOKEN_BUDGET and how does Hopf stabilizer work?', {
    maxChunks: 2,
    maxTotalChars: 1200,
  });

  assert.ok(chunks.length >= 1);
  assert.equal(chunks[0].path, 'uploads/big_report.md');
  assert.ok(chunks[0].text.includes('CRITICAL_TOKEN_BUDGET = 4096'));
  assert.ok(chunks[0].startLine > 90);
  const totalLen = chunks.reduce((sum, c) => sum + c.text.length, 0);
  assert.ok(totalLen <= 1200);
});

test('retrieveRelevantFileChunks falls back cleanly on broad summary queries', () => {
  const docs = [
    { path: 'uploads/notes.txt', content: 'Project Alpha launches Q3.\nBudget is $50k.\nOwner is Ada.' },
  ];
  const chunks = retrieveRelevantFileChunks(docs, 'Please summarize this file', {
    maxChunks: 2,
    maxTotalChars: 800,
    prioritizePaths: ['uploads/notes.txt'],
  });
  assert.equal(chunks.length, 1);
  assert.ok(chunks[0].text.includes('Project Alpha'));

  const formatted = formatRetrievedChunksForPrompt(chunks);
  assert.ok(formatted.includes('uploads/notes.txt (lines 1-3)'));
  assert.ok(formatted.includes('answer directly without printing a bash'));
});
