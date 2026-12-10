import katex from 'katex';

export type InlineMarkdownToken =
  | { readonly kind: 'text'; readonly value: string }
  | { readonly kind: 'code'; readonly value: string }
  | { readonly kind: 'math_inline'; readonly tex: string }
  | { readonly kind: 'math_display'; readonly tex: string }
  | { readonly kind: 'link'; readonly label: string; readonly href: string }
  | { readonly kind: 'bold'; readonly children: readonly InlineMarkdownToken[] }
  | { readonly kind: 'italic'; readonly children: readonly InlineMarkdownToken[] };

const JSON_CORRUPTED_LATEX_PATTERNS: ReadonlyArray<readonly [RegExp, string]> = [
  // \t (0x09) eaten from \times, \to, \theta, \text, \tau, \tan, \tilde, \top, \triangle, \tfrac, etc.
  [
    /\\?\t(imes|heta|ext(?:bf|it|rm|sf|tt)?|au|an(?:h)?|ilde|op|riangle(?:left|right|q)?|frac|iny|herefore|hick(?:approx|sim)|race|ranspose|wohead(?:rightarrow|leftarrow))(?![A-Za-z])/g,
    '\\t$1',
  ],
  [/\\?\t(o)(?=$|[\s\\^_{}()[\]|0-9A-Z])/g, '\\t$1'],
  // \f (0x0C) eaten from \frac, \forall, \flat, \frown, \frak, \fbox
  [/\\?\f(rac|orall|lat|rown|rak|box)(?![A-Za-z])/g, '\\f$1'],
  // \b (0x08) eaten from \beta, \begin, \bar, \binom, \boldsymbol, \boxed, \bullet, \bot, \big*, etc.
  [
    /\\?\x08(eta|egin|ar|inom|oldsymbol|oxed|ullet|ot|owtie|ackslash|ecause|etween|ig(?:g|l|r|gl|gr|cup|cap|oplus|otimes|vee|wedge|sqcup|odot|uplus)?|f|m)(?![A-Za-z])/g,
    '\\b$1',
  ],
  // \r (0x0D) eaten from \right, \rightarrow, \rho, \rangle, \rceil, \rfloor, \rbrace, \rm, etc.
  [
    /\\?\r(ight(?:arrow|leftharpoons|harpoonup|harpoondown|rightarrows)?|ho|angle|ceil|floor|brace|brack|vert|Vert|m)(?![A-Za-z])/g,
    '\\r$1',
  ],
  // \n (0x0A) eaten from \nabla, \neq, \ne, \nu, \neg, \notin, \nleq, \ngeq, \natural, \norm, etc.
  [
    /\\?\n(abla|eq|e|u|eg|otin|i|less|gtr|leq|geq|mid|parallel|subset|supset|subseteq|supseteq|vdash|Vdash|models|sim|cong|approx|equiv|rightarrow|leftarrow|leftrightarrow|Rightarrow|Leftarrow|Leftrightarrow|atural|ot|ewline|olimits|onumber|orm)(?![A-Za-z])/g,
    '\\n$1',
  ],
];

/**
 * Repairs LaTeX commands whose leading backslash was accidentally interpreted as a JSON
 * control escape (`\t` -> tab in `\times`/`\to`/`\theta`, `\f` -> form-feed in `\frac`,
 * `\b` -> backspace in `\beta`/`\begin`, `\r` -> CR in `\right`/`\rho`, `\n` -> LF in `\nabla`/`\neq`).
 */
export function repairJsonCorruptedLatex(rawTex: string): string {
  let fixed = rawTex;
  for (const [pattern, replacement] of JSON_CORRUPTED_LATEX_PATTERNS) {
    fixed = fixed.replace(pattern, replacement);
  }
  return fixed;
}

/**
 * Safely renders a LaTeX expression to KaTeX HTML + MathML.
 * `trust: false` guarantees KaTeX never emits executable HTML or javascript: links.
 */
export function renderLatexToHtml(
  rawTex: string,
  displayMode: boolean
): { readonly ok: boolean; readonly html: string } {
  const tex = repairJsonCorruptedLatex(rawTex).trim();
  if (!tex) {
    return { ok: false, html: '' };
  }
  try {
    const html = katex.renderToString(tex, {
      displayMode,
      throwOnError: false,
      strict: 'ignore',
      trust: false,
      errorColor: '#f87171',
      output: 'htmlAndMathml',
    });
    return { ok: !html.includes('katex-error'), html };
  } catch {
    return { ok: false, html: '' };
  }
}

function isEscaped(str: string, index: number): boolean {
  let backslashes = 0;
  for (let i = index - 1; i >= 0 && str[i] === '\\'; i--) {
    backslashes++;
  }
  return backslashes % 2 === 1;
}

/**
 * Finds the closing `$` for a single-dollar inline math span starting at `openIdx` (`line[openIdx] === '$'`),
 * applying strict Pandoc/GitHub rules so prices (`$5`, `$10 to $20`), shell prompts (`$ ls`), and
 * env vars (`$HOME`) are never misparsed as math.
 */
function findClosingSingleDollar(line: string, openIdx: number): number {
  if (openIdx > 0 && (line[openIdx - 1] === '$' || /[A-Za-z0-9]/.test(line[openIdx - 1]))) {
    return -1;
  }
  if (isEscaped(line, openIdx)) return -1;
  const nextCh = line[openIdx + 1];
  if (!nextCh || nextCh === '$' || /\s/.test(nextCh)) return -1;

  for (let i = openIdx + 1; i < line.length; i++) {
    if (line[i] === '\n') return -1;
    if (line[i] === '$' && !isEscaped(line, i)) {
      if (line[i + 1] === '$') return -1;
      const prevCh = line[i - 1];
      if (/\s/.test(prevCh)) return -1;
      const afterCh = line[i + 1];
      // Prevent currency ranges like `$5 and $10` where closing `$` is immediately followed by a digit
      if (afterCh && /[0-9]/.test(afterCh)) continue;

      const body = line.slice(openIdx + 1, i);
      if (!body.trim()) return -1;
      // Avoid plain English sentences caught between two stray currency signs (e.g. `$50 for lunch and $20`)
      if (/^\d[\d,.]*\s+[a-z]{2,}/i.test(body) && !/[\\^_{}=<>+\-*/×÷∑∫√]/.test(body)) {
        return -1;
      }
      return i;
    }
  }
  return -1;
}

function findUnescapedDelimiter(line: string, start: number, delim: string): number {
  let idx = line.indexOf(delim, start);
  while (idx !== -1) {
    if (!isEscaped(line, idx)) {
      return idx;
    }
    idx = line.indexOf(delim, idx + delim.length);
  }
  return -1;
}

/**
 * Tokenizes a single line of Markdown into inline code, LaTeX math (`\(...\)`, `\[...\]`,
 * `$$...$$`, and currency-safe `$...$`), links, bold (recursively supporting math inside),
 * italic, and plain text. Code spans always take precedence over math delimiters.
 */
export function tokenizeInlineMarkdownWithMath(
  line: string,
  depth = 0
): InlineMarkdownToken[] {
  const tokens: InlineMarkdownToken[] = [];
  let textBuf = '';
  let i = 0;

  const flushText = () => {
    if (textBuf) {
      tokens.push({ kind: 'text', value: textBuf });
      textBuf = '';
    }
  };

  while (i < line.length) {
    const ch = line[i];

    // 1. Inline code span (`...`) takes highest precedence so backticked LaTeX stays literal
    if (ch === '`') {
      const close = line.indexOf('`', i + 1);
      if (close > i + 1) {
        flushText();
        tokens.push({ kind: 'code', value: line.slice(i + 1, close) });
        i = close + 1;
        continue;
      }
    }

    // 2. LaTeX \( ... \) inline math and \[ ... \] display math
    if (ch === '\\' && !isEscaped(line, i)) {
      const next = line[i + 1];
      if (next === '(') {
        const close = line.indexOf('\\)', i + 2);
        if (close > i + 2) {
          const tex = line.slice(i + 2, close).trim();
          if (tex) {
            flushText();
            tokens.push({ kind: 'math_inline', tex });
            i = close + 2;
            continue;
          }
        }
      } else if (next === '[') {
        const close = line.indexOf('\\]', i + 2);
        if (close > i + 2) {
          const tex = line.slice(i + 2, close).trim();
          if (tex) {
            flushText();
            tokens.push({ kind: 'math_display', tex });
            i = close + 2;
            continue;
          }
        }
      }
    }

    // 3. Dollar-delimited math: $$ ... $$ (display) or currency-safe $ ... $ (inline)
    if (ch === '$' && !isEscaped(line, i)) {
      if (line[i + 1] === '$') {
        const close = findUnescapedDelimiter(line, i + 2, '$$');
        if (close > i + 2) {
          const tex = line.slice(i + 2, close).trim();
          if (tex) {
            flushText();
            tokens.push({ kind: 'math_display', tex });
            i = close + 2;
            continue;
          }
        }
      } else {
        const close = findClosingSingleDollar(line, i);
        if (close > i + 1) {
          const tex = line.slice(i + 1, close).trim();
          if (tex) {
            flushText();
            tokens.push({ kind: 'math_inline', tex });
            i = close + 1;
            continue;
          }
        }
      }
    }

    // 4. Markdown HTTP(S) link: [label](https://...)
    if (ch === '[') {
      const linkMatch = /^\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/.exec(line.slice(i));
      if (linkMatch) {
        flushText();
        tokens.push({ kind: 'link', label: linkMatch[1], href: linkMatch[2] });
        i += linkMatch[0].length;
        continue;
      }
    }

    // 5. Bold (**...**) — recursively tokenize inner content so math works inside bold
    if (ch === '*' && line[i + 1] === '*' && depth < 3) {
      const close = line.indexOf('**', i + 2);
      if (close > i + 2) {
        const inner = line.slice(i + 2, close);
        if (inner.trim().length > 0) {
          flushText();
          tokens.push({
            kind: 'bold',
            children: tokenizeInlineMarkdownWithMath(inner, depth + 1),
          });
          i = close + 2;
          continue;
        }
      }
    }

    // 6. Italic (*...*) — avoid matching standalone `* ` or `**`
    if (ch === '*' && line[i + 1] !== '*' && line[i + 1] !== ' ' && depth < 3) {
      const close = line.indexOf('*', i + 1);
      if (close > i + 1 && line[close - 1] !== ' ' && line[close + 1] !== '*') {
        const inner = line.slice(i + 1, close);
        if (inner.trim().length > 0 && !inner.includes('\n')) {
          flushText();
          tokens.push({
            kind: 'italic',
            children: tokenizeInlineMarkdownWithMath(inner, depth + 1),
          });
          i = close + 1;
          continue;
        }
      }
    }

    textBuf += ch;
    i++;
  }

  flushText();
  return tokens;
}
