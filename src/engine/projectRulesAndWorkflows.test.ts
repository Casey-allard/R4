import test from 'node:test';
import assert from 'node:assert/strict';
import {
  discoverProjectRules,
  discoverProjectWorkflows,
  expandWorkflowPrompt,
  formatProjectRulesForContext,
  searchWorkspaceContent,
} from './projectRulesAndWorkflows';
import type { WorkspaceFile } from './d11Runtime';

const SAMPLE_FILES: WorkspaceFile[] = [
  {
    path: 'AGENTS.md',
    language: 'markdown',
    content: '# Project Rules\n- Keep integer hot paths free of floats.\n- Always add unit tests.',
  },
  {
    path: '.agent/rules/hopf.md',
    language: 'markdown',
    content: '# Hopf Geometry Rule\nPreserve U(1) radial fibers on S^3.',
  },
  {
    path: '.agent/workflows/review.md',
    language: 'markdown',
    content:
      '---\ndescription: Audit modified files for bugs and float regressions\n---\n# Code Review\n1. Inspect diff hunks.\n2. Verify tests.',
  },
  {
    path: '.antigravity/workflows/test.md',
    language: 'markdown',
    content: '# Run Tests\nExecute unit tests and report failing assertions.',
  },
  {
    path: 'src/engine/demo.ts',
    language: 'typescript',
    content: 'export function hopfStep(x: number) {\n  return x * 2;\n}\n',
  },
];

test('discoverProjectRules finds AGENTS.md and .agent/rules/*.md', () => {
  const rules = discoverProjectRules(SAMPLE_FILES);
  assert.equal(rules.length, 2);
  assert.equal(rules[0].path, 'AGENTS.md');
  assert.equal(rules[1].path, '.agent/rules/hopf.md');

  const formatted = formatProjectRulesForContext(rules, 400);
  assert.ok(formatted.includes('AGENTS.md'));
  assert.ok(formatted.includes('Preserve U(1) radial fibers'));
});

test('discoverProjectWorkflows parses YAML frontmatter and expands slash prompt', () => {
  const workflows = discoverProjectWorkflows(SAMPLE_FILES);
  assert.equal(workflows.length, 2);
  const review = workflows.find((w) => w.slug === 'review');
  assert.ok(review);
  assert.equal(review.command, '/review');
  assert.equal(review.description, 'Audit modified files for bugs and float regressions');

  const prompt = expandWorkflowPrompt(review, 'src/engine/demo.ts');
  assert.ok(prompt.includes('Execute workflow "/review"'));
  assert.ok(prompt.includes('Target / Arguments: src/engine/demo.ts'));
});

test('searchWorkspaceContent finds case-insensitive and regex matches with line numbers', () => {
  const hits = searchWorkspaceContent(SAMPLE_FILES, 'hopfStep');
  assert.equal(hits.length, 1);
  assert.equal(hits[0].path, 'src/engine/demo.ts');
  assert.equal(hits[0].line, 1);

  const regexHits = searchWorkspaceContent(SAMPLE_FILES, 'return\\s+x\\s*\\*\\s*2', {
    useRegex: true,
  });
  assert.equal(regexHits.length, 1);
  assert.equal(regexHits[0].line, 2);
});
