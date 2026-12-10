import { Fragment, ReactNode } from 'react';
import {
  InlineMarkdownToken,
  renderLatexToHtml,
  tokenizeInlineMarkdownWithMath,
} from '../engine/latexMarkdown';

export function DisplayMathBlock({
  tex,
  compact = false,
}: {
  tex: string;
  compact?: boolean;
}) {
  const rendered = renderLatexToHtml(tex, true);
  if (!rendered.html) {
    return (
      <pre className="overflow-x-auto rounded-lg border border-[#1E2432] bg-[#0B0E15] px-3 py-2 font-mono text-[12px] text-[#D6DCE8]">
        <code>{tex}</code>
      </pre>
    );
  }
  return (
    <div
      data-testid="latex-math-block"
      className={
        compact
          ? 'overflow-x-auto rounded-md border border-[#1B2130] bg-[#0A0D14] px-3 py-1.5 text-center'
          : 'overflow-x-auto rounded-lg border border-[#1E2432] bg-[#0B0E15] px-4 py-2.5 text-center'
      }
      dangerouslySetInnerHTML={{ __html: rendered.html }}
    />
  );
}

function renderTokens(
  tokens: readonly InlineMarkdownToken[],
  codeClassName: string,
  keyPrefix = ''
): ReactNode[] {
  return tokens.map((token, idx) => {
    const key = `${keyPrefix}${idx}`;
    switch (token.kind) {
      case 'text':
        return <Fragment key={key}>{token.value}</Fragment>;
      case 'code':
        return (
          <code key={key} className={codeClassName}>
            {token.value}
          </code>
        );
      case 'math_inline': {
        const rendered = renderLatexToHtml(token.tex, false);
        if (!rendered.html) {
          return (
            <code key={key} className={codeClassName}>
              {token.tex}
            </code>
          );
        }
        return (
          <span
            key={key}
            data-testid="latex-math-inline"
            className="inline-block align-baseline px-0.5"
            dangerouslySetInnerHTML={{ __html: rendered.html }}
          />
        );
      }
      case 'math_display': {
        const rendered = renderLatexToHtml(token.tex, true);
        if (!rendered.html) {
          return (
            <code key={key} className={codeClassName}>
              {token.tex}
            </code>
          );
        }
        // Use a block-styled <span> rather than <div> so inline display math stays valid inside <p>.
        return (
          <span
            key={key}
            data-testid="latex-math-display"
            className="my-2 block overflow-x-auto rounded-lg border border-[#1E2432] bg-[#0B0E15] px-4 py-2.5 text-center"
            dangerouslySetInnerHTML={{ __html: rendered.html }}
          />
        );
      }
      case 'link':
        return (
          <a
            key={key}
            href={token.href}
            target="_blank"
            rel="noopener noreferrer"
            className="text-[#7AA8FF] underline decoration-[#7AA8FF]/40 underline-offset-2 transition-colors hover:text-[#A3C4FF] hover:decoration-[#A3C4FF]"
          >
            {token.label}
          </a>
        );
      case 'bold':
        return (
          <strong key={key} className="font-semibold text-white">
            {renderTokens(token.children, codeClassName, `${key}-b-`)}
          </strong>
        );
      case 'italic':
        return (
          <em key={key} className="italic text-[#B4BCCB]">
            {renderTokens(token.children, codeClassName, `${key}-i-`)}
          </em>
        );
    }
  });
}

export function InlineMarkdownWithMath({
  text,
  codeClassName = 'rounded bg-[#191E2A] px-1.5 py-0.5 font-mono text-[12px] text-[#93B8FF]',
}: {
  text: string;
  codeClassName?: string;
}) {
  const tokens = tokenizeInlineMarkdownWithMath(text);
  return <>{renderTokens(tokens, codeClassName)}</>;
}
