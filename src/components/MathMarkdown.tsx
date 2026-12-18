import { Fragment, ReactNode } from 'react';
import { FileCode2 } from 'lucide-react';
import { parseFileLinkTarget } from '../engine/antigravityStudioUpgrades';
import { parseInlineFileCitation } from '../engine/editorIdeHelpers';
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
      <pre className="overflow-x-auto rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-2 font-mono text-[12px] text-[var(--studio-text-primary)]">
        <code>{tex}</code>
      </pre>
    );
  }
  return (
    <div
      data-testid="latex-math-block"
      className={
        compact
          ? 'overflow-x-auto rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-center text-[var(--studio-text-primary)]'
          : 'overflow-x-auto rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-4 py-2.5 text-center text-[var(--studio-text-primary)]'
      }
      dangerouslySetInnerHTML={{ __html: rendered.html }}
    />
  );
}

function renderTokens(
  tokens: readonly InlineMarkdownToken[],
  codeClassName: string,
  keyPrefix = '',
  workspacePaths?: readonly string[],
  onOpenFileAtLine?: (path: string, line?: number, endLine?: number) => void
): ReactNode[] {
  return tokens.map((token, idx) => {
    const key = `${keyPrefix}${idx}`;
    switch (token.kind) {
      case 'text':
        return <Fragment key={key}>{token.value}</Fragment>;
      case 'code': {
        if (workspacePaths && onOpenFileAtLine) {
          const hit = parseInlineFileCitation(token.value, workspacePaths);
          if (hit) {
            return (
              <button
                key={key}
                type="button"
                data-testid="inline-file-citation"
                title={`Open ${hit.path}${hit.line ? `:${hit.line}` : ''}`}
                onClick={() => onOpenFileAtLine(hit.path, hit.line)}
                className="mx-0.5 inline-flex items-center gap-1 rounded-md border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-1.5 py-0.5 align-baseline font-mono text-[11.5px] text-[var(--studio-accent-text)] transition-colors hover:brightness-110 cursor-pointer"
              >
                <FileCode2 className="h-3 w-3 shrink-0 text-[var(--studio-accent)]" />
                <span>{hit.label}</span>
              </button>
            );
          }
        }
        return (
          <code key={key} className={codeClassName}>
            {token.value}
          </code>
        );
      }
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
            className="my-2 block overflow-x-auto rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-4 py-2.5 text-center text-[var(--studio-text-primary)]"
            dangerouslySetInnerHTML={{ __html: rendered.html }}
          />
        );
      }
      case 'link': {
        if (workspacePaths && onOpenFileAtLine) {
          const hit = parseFileLinkTarget(token.href, workspacePaths);
          if (hit) {
            return (
              <button
                key={key}
                type="button"
                data-testid="inline-file-link-pill"
                title={`Open ${hit.path}${hit.startLine ? `:${hit.startLine}${hit.endLine ? `-${hit.endLine}` : ''}` : ''}`}
                onClick={() => onOpenFileAtLine(hit.path, hit.startLine, hit.endLine)}
                className="mx-0.5 inline-flex items-center gap-1 rounded-md border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-1.5 py-0.5 align-baseline font-mono text-[11.5px] text-[var(--studio-accent-text)] transition-colors hover:brightness-110 cursor-pointer"
              >
                <FileCode2 className="h-3 w-3 shrink-0 text-[var(--studio-accent)]" />
                <span>{token.label || hit.displayLabel}</span>
              </button>
            );
          }
        }
        return (
          <a
            key={key}
            href={token.href}
            target="_blank"
            rel="noopener noreferrer"
            className="text-[var(--studio-accent-text)] underline decoration-[var(--studio-accent-border)] underline-offset-2 transition-colors hover:opacity-80"
          >
            {token.label}
          </a>
        );
      }
      case 'bold':
        return (
          <strong key={key} className="font-semibold text-[var(--studio-text-primary)]">
            {renderTokens(
              token.children,
              codeClassName,
              `${key}-b-`,
              workspacePaths,
              onOpenFileAtLine
            )}
          </strong>
        );
      case 'italic':
        return (
          <em key={key} className="italic text-[var(--studio-text-secondary)]">
            {renderTokens(
              token.children,
              codeClassName,
              `${key}-i-`,
              workspacePaths,
              onOpenFileAtLine
            )}
          </em>
        );
    }
  });
}

export function InlineMarkdownWithMath({
  text,
  codeClassName = 'rounded border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-1.5 py-0.5 font-mono text-[12px] text-[var(--studio-accent-text)]',
  workspacePaths,
  onOpenFileAtLine,
}: {
  text: string;
  codeClassName?: string;
  workspacePaths?: readonly string[];
  onOpenFileAtLine?: (path: string, line?: number, endLine?: number) => void;
}) {
  const tokens = tokenizeInlineMarkdownWithMath(text);
  return <>{renderTokens(tokens, codeClassName, '', workspacePaths, onOpenFileAtLine)}</>;
}
