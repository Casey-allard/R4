import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  renderLatexToHtml,
  repairJsonCorruptedLatex,
  tokenizeInlineMarkdownWithMath,
} from './latexMarkdown';
import { cleanReasoningPreviewLine, parseMarkdownBlocks } from './markdownBlocks';
import { parseAgentToolCalls, repairToolCallJson } from './agentToolHarness';

describe('LaTeX Markdown tokenizer and KaTeX renderer', () => {
  it('parses the Hopf map \\( S^3 \\) to \\( S^2 \\times S^1 \\) inline LaTeX delimiters', () => {
    const tokens = tokenizeInlineMarkdownWithMath(
      'The exact integer Hopf map from \\( S^3 \\) to \\( S^2 \\times S^1 \\) has been implemented.'
    );
    const mathTokens = tokens.filter((t) => t.kind === 'math_inline');
    assert.equal(mathTokens.length, 2);
    assert.deepEqual(
      mathTokens.map((t) => (t.kind === 'math_inline' ? t.tex : '')),
      ['S^3', 'S^2 \\times S^1']
    );
  });

  it('parses $...$ inline math including ring notation and arrows', () => {
    const tokens = tokenizeInlineMarkdownWithMath(
      'Projection $S^3 \\to S^2 \\times S^1$ over $\\mathbb{Z}/256\\mathbb{Z}$ with Q1.30 precision.'
    );
    const mathTokens = tokens.filter((t) => t.kind === 'math_inline');
    assert.equal(mathTokens.length, 2);
    assert.equal(mathTokens[0].kind === 'math_inline' && mathTokens[0].tex, 'S^3 \\to S^2 \\times S^1');
    assert.equal(mathTokens[1].kind === 'math_inline' && mathTokens[1].tex, '\\mathbb{Z}/256\\mathbb{Z}');
  });

  it('does not misparse currency amounts, shell prompts, or env vars as math', () => {
    const cases = [
      'Costs $5 today and $10 tomorrow.',
      'Between $10 and $20 per month.',
      '$ ls -la src/engine',
      'Run echo $HOME and check $PATH',
      'Price is $9.99 (or $19.99 pro).',
    ];
    for (const line of cases) {
      const tokens = tokenizeInlineMarkdownWithMath(line);
      const mathTokens = tokens.filter(
        (t) => t.kind === 'math_inline' || t.kind === 'math_display'
      );
      assert.equal(mathTokens.length, 0, `Expected 0 math tokens for: ${line}`);
    }
  });

  it('keeps backticked LaTeX literal inside inline code spans', () => {
    const tokens = tokenizeInlineMarkdownWithMath(
      'Use `\\(S^3\\)` or `$x^2$` in Markdown to render \\(x^2\\).'
    );
    const codeTokens = tokens.filter((t) => t.kind === 'code');
    const mathTokens = tokens.filter((t) => t.kind === 'math_inline');
    assert.deepEqual(
      codeTokens.map((t) => (t.kind === 'code' ? t.value : '')),
      ['\\(S^3\\)', '$x^2$']
    );
    assert.deepEqual(
      mathTokens.map((t) => (t.kind === 'math_inline' ? t.tex : '')),
      ['x^2']
    );
  });

  it('renders inline LaTeX nested inside bold and italic spans', () => {
    const tokens = tokenizeInlineMarkdownWithMath(
      '**Hopf map \\(S^3 \\to S^2\\)** and *fiber $S^1$*'
    );
    const bold = tokens.find((t) => t.kind === 'bold');
    const italic = tokens.find((t) => t.kind === 'italic');
    assert.ok(bold && bold.kind === 'bold');
    assert.ok(italic && italic.kind === 'italic');
    assert.ok(bold.children.some((c) => c.kind === 'math_inline' && c.tex === 'S^3 \\to S^2'));
    assert.ok(italic.children.some((c) => c.kind === 'math_inline' && c.tex === 'S^1'));
  });

  it('extracts display math blocks from $$, \\[...\\], and ```math while preserving code fences', () => {
    const md = [
      'Intro with \\(S^3\\).',
      '$$',
      '\\pi(q) = (q_0^2 + q_1^2 - q_2^2 - q_3^2,\\; 2(q_1 q_2 + q_0 q_3))',
      '$$',
      '\\[\\kappa = \\text{popcnt}(w \\oplus x)\\]',
      '```math',
      '\\sum_{i=0}^{255} x_i \\equiv 0 \\pmod{256}',
      '```',
      '```bash',
      'echo "$$not_math$$ and \\[literal\\]"',
      '```',
    ].join('\n');

    const blocks = parseMarkdownBlocks(md);
    const mathBlocks = blocks.filter((b) => b.kind === 'math');
    const codeBlocks = blocks.filter((b) => b.kind === 'code');

    assert.equal(mathBlocks.length, 3);
    assert.equal(codeBlocks.length, 1);
    assert.equal(codeBlocks[0].kind === 'code' && codeBlocks[0].lang, 'bash');
    assert.ok(
      codeBlocks[0].kind === 'code' && codeBlocks[0].code.includes('$$not_math$$')
    );
  });

  it('strips raw LaTeX delimiters in collapsed reasoning preview lines', () => {
    const preview = cleanReasoningPreviewLine(
      'Analyzing Hopf projection \\( S^3 \\) to \\( S^2 \\times S^1 \\)'
    );
    assert.equal(preview, 'Analyzing Hopf projection S^3 to S^2 \\times S^1');
  });

  it('renders KaTeX HTML cleanly and enforces trust: false against javascript: links', () => {
    const inline = renderLatexToHtml('S^2 \\times S^1', false);
    assert.equal(inline.ok, true);
    assert.ok(inline.html.includes('class="katex"'));
    assert.ok(inline.html.includes('×') || inline.html.includes('times'));

    const display = renderLatexToHtml('\\frac{\\mathbb{Z}}{256\\mathbb{Z}}', true);
    assert.equal(display.ok, true);
    assert.ok(display.html.includes('katex-display'));

    const unsafe = renderLatexToHtml('\\href{javascript:alert(1)}{click}', false);
    assert.ok(!/<a\b/i.test(unsafe.html));
    assert.ok(!/\bhref=/i.test(unsafe.html));
    const renderedHtmlPart = unsafe.html.split('class="katex-html"')[1] ?? '';
    assert.ok(!renderedHtmlPart.includes('javascript:'));
  });

  it('repairs JSON-eaten LaTeX control escapes (\\times -> tab+imes, \\frac, \\beta, \\right, \\nabla)', () => {
    // Simulate what JSON.parse produces when an LLM emits single-backslash \times, \to, \frac, \beta, \right, \neq
    const corruptedTimes = 'S^2 \times S^1'; // real tab (0x09) + "imes"
    assert.equal(repairJsonCorruptedLatex(corruptedTimes), 'S^2 \\times S^1');
    const renderedTimes = renderLatexToHtml(corruptedTimes, false);
    assert.equal(renderedTimes.ok, true);
    const visualHtml = renderedTimes.html.split('class="katex-html"')[1] ?? '';
    assert.ok(visualHtml.includes('×'));
    assert.ok(!visualHtml.includes('imes'));

    const corruptedCombo = 'S^3 \to \frac{\x08eta}{\rho} \\left( x \right) \nabla \neq 0';
    const fixedCombo = repairJsonCorruptedLatex(corruptedCombo);
    assert.equal(
      fixedCombo,
      'S^3 \\to \\frac{\\beta}{\\rho} \\left( x \\right) \\nabla \\neq 0'
    );
    assert.equal(renderLatexToHtml(corruptedCombo, false).ok, true);
  });

  it('preserves LaTeX commands inside artifact_write tool calls in both repairToolCallJson and fallback extraction', () => {
    const rawToolJson = String.raw`{"name": "artifact_write", "arguments": {"name": "walkthrough.md", "title": "Hopf Walkthrough", "content": "# Walkthrough\nFrom \( S^3 \) to \( S^2 \times S^1 \) with \frac{1}{2} and \beta \to \rho \neq 0."}}`;
    const repaired = repairToolCallJson(rawToolJson);
    const parsed = JSON.parse(repaired);
    const content: string = parsed.arguments.content;
    assert.ok(content.includes('\nFrom \\( S^3 \\) to \\( S^2 \\times S^1 \\)'));
    assert.ok(content.includes('\\frac{1}{2}'));
    assert.ok(content.includes('\\beta \\to \\rho \\neq 0'));
    assert.ok(!content.includes('\times'));

    // Also test fallback extractor (triggered when content contains unescaped inner quotes)
    const malformedCall = `<tool_call>\n${String.raw`{"name": "artifact_write", "arguments": {"name": "walkthrough.md", "content": "See "Hopf" map\nfrom \( S^3 \) to \( S^2 \times S^1 \) and \\times kept."}}`}\n</tool_call>`;
    const { calls } = parseAgentToolCalls(malformedCall);
    assert.equal(calls.length, 1);
    const fallbackContent = String(calls[0].arguments.content ?? '');
    assert.ok(fallbackContent.includes('\\( S^2 \\times S^1 \\)'));
    assert.ok(!fallbackContent.includes('\times'));
    assert.ok(fallbackContent.includes('\nfrom'));
  });
});
