import assert from 'node:assert/strict';
import test from 'node:test';
import {
  extractInteractiveQuestions,
  formatInteractiveAnswersPrompt,
  stripAskQuestionBlocks,
} from './interactiveAgentCards.ts';

test('extractInteractiveQuestions parses ask_question JSON blocks and strips them from markdown', () => {
  const md = [
    'Before editing the kernel, pick a rounding mode:',
    '```ask_question',
    JSON.stringify({
      questions: [
        {
          question: 'Which rounding mode should V11-A use?',
          options: ['(Recommended) Round half away from zero', 'Truncate toward zero'],
          isMultiSelect: false,
        },
      ],
    }),
    '```',
  ].join('\n');

  const extracted = extractInteractiveQuestions(md);
  assert.ok(extracted);
  assert.equal(extracted.questions.length, 1);
  assert.equal(extracted.questions[0].question, 'Which rounding mode should V11-A use?');
  assert.equal(extracted.questions[0].options[0], '(Recommended) Round half away from zero');

  const stripped = stripAskQuestionBlocks(md);
  assert.equal(stripped, 'Before editing the kernel, pick a rounding mode:');
});

test('extractInteractiveQuestions detects prose question + numbered options without triggering on code blocks', () => {
  const prose = [
    'I found two clean ways to integrate the preview:',
    '',
    'Which layout should we wire first?',
    '1. **(Recommended)** Dock inside the active Editor Preview tab',
    '2. Open in the Right Inspector Preview pane only',
    '3. Keep both synchronized',
  ].join('\n');

  const extracted = extractInteractiveQuestions(prose);
  assert.ok(extracted);
  assert.equal(extracted.questions[0].question, 'Which layout should we wire first?');
  assert.deepEqual(extracted.questions[0].options, [
    '(Recommended) Dock inside the active Editor Preview tab',
    'Open in the Right Inspector Preview pane only',
    'Keep both synchronized',
  ]);

  const codeOnly = [
    'Here is the snippet?',
    '```ts',
    '1. const a = 1;',
    '2. const b = 2;',
    '```',
  ].join('\n');
  assert.equal(extractInteractiveQuestions(codeOnly), null);
});

test('formatInteractiveAnswersPrompt formats single and multi-question selections cleanly', () => {
  const single = formatInteractiveAnswersPrompt(
    [{ question: 'Pick a theme?', options: ['Obsidian', 'Daylight'] }],
    { 0: ['Obsidian'] },
    {}
  );
  assert.equal(single, 'Obsidian');

  const multi = formatInteractiveAnswersPrompt(
    [
      { question: 'Theme?', options: ['Obsidian', 'Daylight'] },
      { question: 'Scope?', options: ['Editor', 'Chat'], isMultiSelect: true },
    ],
    { 0: ['Daylight'], 1: ['Editor'] },
    { 1: 'also Terminal' }
  );
  assert.equal(multi, '- **Theme?** Daylight\n- **Scope?** Editor, also Terminal');
});
