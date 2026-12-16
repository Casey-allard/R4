export interface IdeWorkspaceFileLike {
  readonly path: string;
  readonly language: string;
  readonly content: string;
  readonly modified?: boolean;
}

export interface TextEditResult {
  readonly value: string;
  readonly selectionStart: number;
  readonly selectionEnd: number;
}

export interface FindMatchItem {
  readonly index: number;
  readonly length: number;
  readonly line: number;
}

export interface FindReplaceResult {
  readonly matches: readonly FindMatchItem[];
  readonly nextContent: string;
  readonly replacedCount: number;
  readonly nextSelection?: { readonly start: number; readonly end: number };
  readonly error?: string;
}

export type SymbolKind =
  | 'function'
  | 'class'
  | 'interface'
  | 'type'
  | 'const'
  | 'struct'
  | 'trait'
  | 'method'
  | 'heading';

export interface EditorSymbol {
  readonly name: string;
  readonly kind: SymbolKind;
  readonly line: number;
  readonly detail?: string;
}

export interface CodeDiagnostic {
  readonly line: number;
  readonly col: number;
  readonly severity: 'error' | 'warning';
  readonly message: string;
  readonly source: string;
}

export interface FileTreeNode<T extends IdeWorkspaceFileLike = IdeWorkspaceFileLike> {
  readonly id: string;
  readonly name: string;
  readonly fullPath: string;
  readonly kind: 'folder' | 'file';
  readonly file?: T;
  readonly children: FileTreeNode<T>[];
  readonly hasModifiedDescendant: boolean;
  readonly fileCount: number;
}

export interface WorkspaceReplaceFileResult {
  readonly path: string;
  readonly matchCount: number;
  readonly nextContent: string;
}

export interface WorkspaceReplaceSummary {
  readonly totalMatches: number;
  readonly affectedFiles: readonly WorkspaceReplaceFileResult[];
  readonly error?: string;
}

export interface TerminalFileLink {
  readonly resolvedPath: string;
  readonly rawText: string;
  readonly line: number;
  readonly col?: number;
  readonly startIndex: number; // 0-based char offset in lineText
  readonly endIndex: number; // 0-based exclusive char offset in lineText
}

export interface TerminalErrorBlock {
  readonly summary: string;
  readonly snippet: string;
  readonly filePath?: string;
  readonly line?: number;
}

type CommentStyle =
  | { readonly kind: 'line'; readonly prefix: string }
  | { readonly kind: 'block'; readonly open: string; readonly close: string };

function resolveCommentStyle(path: string, language?: string): CommentStyle {
  const lower = path.toLowerCase();
  if (
    lower.endsWith('.py') ||
    lower.endsWith('.sh') ||
    lower.endsWith('.bash') ||
    lower.endsWith('.zsh') ||
    lower.endsWith('.yaml') ||
    lower.endsWith('.yml') ||
    lower.endsWith('.toml') ||
    lower.endsWith('.env') ||
    lower.endsWith('.cfg') ||
    lower.endsWith('.ini')
  ) {
    return { kind: 'line', prefix: '# ' };
  }
  if (lower.endsWith('.html') || lower.endsWith('.htm') || lower.endsWith('.svg') || lower.endsWith('.xml')) {
    return { kind: 'block', open: '<!-- ', close: ' -->' };
  }
  if (lower.endsWith('.sql')) {
    return { kind: 'line', prefix: '-- ' };
  }
  if (lower.endsWith('.md') || lower.endsWith('.markdown') || language === 'markdown') {
    return { kind: 'block', open: '<!-- ', close: ' -->' };
  }
  return { kind: 'line', prefix: '// ' };
}

function lineBoundsForSelection(content: string, start: number, end: number): {
  lineStart: number;
  lineEnd: number;
  lines: string[];
  firstLineIdx: number;
} {
  const s = Math.max(0, Math.min(start, content.length));
  let e = Math.max(s, Math.min(end, content.length));
  // If selection ends cleanly at column 0 of a subsequent line, don't pull that next line in
  if (e > s && content[e - 1] === '\n') {
    e -= 1;
  }
  const lineStart = content.lastIndexOf('\n', s - 1) + 1;
  const nextNl = content.indexOf('\n', e);
  const lineEnd = nextNl === -1 ? content.length : nextNl;
  const block = content.slice(lineStart, lineEnd);
  const firstLineIdx = content.slice(0, lineStart).split('\n').length - 1;
  return { lineStart, lineEnd, lines: block.split('\n'), firstLineIdx };
}

export function toggleLineComment(
  content: string,
  start: number,
  end: number,
  path: string,
  language?: string
): TextEditResult {
  const style = resolveCommentStyle(path, language);
  const { lineStart, lineEnd, lines } = lineBoundsForSelection(content, start, end);
  const nonEmpty = lines.filter((l) => l.trim().length > 0);
  const targetLines = nonEmpty.length > 0 ? nonEmpty : lines;

  let nextLines: string[];
  if (style.kind === 'line') {
    const trimmedToken = style.prefix.trim();
    const allCommented = targetLines.every((l) => l.trimStart().startsWith(trimmedToken));
    if (allCommented) {
      nextLines = lines.map((l) => {
        if (l.trim().length === 0 && nonEmpty.length > 0) return l;
        const idx = l.indexOf(trimmedToken);
        if (idx === -1) return l;
        const after = l.slice(idx + trimmedToken.length);
        const stripSpace = after.startsWith(' ') ? after.slice(1) : after;
        return `${l.slice(0, idx)}${stripSpace}`;
      });
    } else {
      const minIndent = targetLines.reduce((min, l) => {
        const m = /^(\s*)/.exec(l);
        const len = m ? m[1].length : 0;
        return Math.min(min, len);
      }, Infinity);
      const padCol = Number.isFinite(minIndent) ? minIndent : 0;
      nextLines = lines.map((l) => {
        if (l.trim().length === 0 && nonEmpty.length > 0) return l;
        return `${l.slice(0, padCol)}${style.prefix}${l.slice(padCol)}`;
      });
    }
  } else {
    const openTok = style.open.trim();
    const closeTok = style.close.trim();
    const allCommented = targetLines.every((l) => {
      const t = l.trim();
      return t.startsWith(openTok) && t.endsWith(closeTok);
    });
    if (allCommented) {
      nextLines = lines.map((l) => {
        const m = /^(\s*)<!--\s?(.*?)\s?-->(\s*)$/.exec(l);
        if (!m) return l;
        return `${m[1]}${m[2]}${m[3]}`;
      });
    } else {
      nextLines = lines.map((l) => {
        if (l.trim().length === 0 && nonEmpty.length > 0) return l;
        const m = /^(\s*)(.*)$/.exec(l);
        const indent = m ? m[1] : '';
        const body = m ? m[2] : l;
        return `${indent}${style.open}${body}${style.close}`;
      });
    }
  }

  const replaced = nextLines.join('\n');
  const nextValue = `${content.slice(0, lineStart)}${replaced}${content.slice(lineEnd)}`;
  const delta = replaced.length - (lineEnd - lineStart);
  if (start === end) {
    const caret = Math.max(lineStart, Math.min(nextValue.length, start + delta));
    return { value: nextValue, selectionStart: caret, selectionEnd: caret };
  }
  return {
    value: nextValue,
    selectionStart: lineStart,
    selectionEnd: lineStart + replaced.length,
  };
}

export function applyEnterAutoIndent(
  content: string,
  start: number,
  end: number,
  path: string,
  language?: string
): TextEditResult {
  const s = Math.max(0, Math.min(start, content.length));
  const e = Math.max(s, Math.min(end, content.length));
  const lineStart = content.lastIndexOf('\n', s - 1) + 1;
  const beforeCursorOnLine = content.slice(lineStart, s);
  const indentMatch = /^([ \t]*)/.exec(beforeCursorOnLine);
  const baseIndent = indentMatch ? indentMatch[1] : '';

  const charBefore = s > 0 ? content[s - 1] : '';
  const charAfter = e < content.length ? content[e] : '';
  const matchingBetweenBrackets =
    s === e &&
    ((charBefore === '{' && charAfter === '}') ||
      (charBefore === '[' && charAfter === ']') ||
      (charBefore === '(' && charAfter === ')'));

  if (matchingBetweenBrackets) {
    const innerIndent = `${baseIndent}  `;
    const insertion = `\n${innerIndent}\n${baseIndent}`;
    const nextValue = `${content.slice(0, s)}${insertion}${content.slice(e)}`;
    const caret = s + 1 + innerIndent.length;
    return { value: nextValue, selectionStart: caret, selectionEnd: caret };
  }

  const trimmedBefore = beforeCursorOnLine.trimEnd();
  const lastChar = trimmedBefore.slice(-1);
  const isPythonOrYaml = /\.(py|ya?ml)$/i.test(path) || (language === 'markdown' && false);
  const shouldExtraIndent =
    lastChar === '{' ||
    lastChar === '[' ||
    lastChar === '(' ||
    (lastChar === ':' && (isPythonOrYaml || /^(if|elif|else|for|while|def|class|try|except|finally|with|match|case)\b/.test(trimmedBefore.trim())));

  const nextIndent = shouldExtraIndent ? `${baseIndent}  ` : baseIndent;
  const nextValue = `${content.slice(0, s)}\n${nextIndent}${content.slice(e)}`;
  const caret = s + 1 + nextIndent.length;
  return { value: nextValue, selectionStart: caret, selectionEnd: caret };
}

const AUTO_CLOSE_MAP: Record<string, string> = {
  '(': ')',
  '[': ']',
  '{': '}',
  '"': '"',
  "'": "'",
  '`': '`',
};
const CLOSING_DELIMS = new Set([']', '}', ')', '"', "'", '`']);

export function applyAutoClosePair(
  content: string,
  start: number,
  end: number,
  typedChar: string
): TextEditResult | null {
  const s = Math.max(0, Math.min(start, content.length));
  const e = Math.max(s, Math.min(end, content.length));
  const nextChar = content[e] ?? '';

  // Skip over closing delimiter if already present right ahead (and no selection)
  if (s === e && CLOSING_DELIMS.has(typedChar) && nextChar === typedChar) {
    return { value: content, selectionStart: s + 1, selectionEnd: s + 1 };
  }

  const closing = AUTO_CLOSE_MAP[typedChar];
  if (!closing) return null;

  // Don't auto-close quotes if immediately following a word/quote char (e.g. apostrophe in "don't")
  if (s === e && (typedChar === "'" || typedChar === '"') && s > 0 && /[A-Za-z0-9_$]/.test(content[s - 1])) {
    return null;
  }

  // Wrap selection if non-empty
  if (e > s) {
    const selected = content.slice(s, e);
    const nextValue = `${content.slice(0, s)}${typedChar}${selected}${closing}${content.slice(e)}`;
    return { value: nextValue, selectionStart: s + 1, selectionEnd: e + 1 };
  }

  // Only auto-pair empty quotes/brackets when next char is whitespace, closing delim, punctuation, or EOF
  if (nextChar && !/[\s)\]}.,;:]/.test(nextChar)) {
    return null;
  }

  const nextValue = `${content.slice(0, s)}${typedChar}${closing}${content.slice(e)}`;
  return { value: nextValue, selectionStart: s + 1, selectionEnd: s + 1 };
}

export function applyPairBackspace(
  content: string,
  start: number,
  end: number
): TextEditResult | null {
  if (start !== end || start <= 0 || start >= content.length) return null;
  const prev = content[start - 1];
  const next = content[start];
  if (AUTO_CLOSE_MAP[prev] && AUTO_CLOSE_MAP[prev] === next) {
    const nextValue = `${content.slice(0, start - 1)}${content.slice(start + 1)}`;
    return { value: nextValue, selectionStart: start - 1, selectionEnd: start - 1 };
  }
  return null;
}

export function moveSelectedLines(
  content: string,
  start: number,
  end: number,
  direction: 'up' | 'down'
): TextEditResult | null {
  const allLines = content.split('\n');
  const { lineStart, lines, firstLineIdx } = lineBoundsForSelection(content, start, end);
  const blockCount = lines.length;
  const lastLineIdx = firstLineIdx + blockCount - 1;

  if (direction === 'up' && firstLineIdx === 0) return null;
  if (direction === 'down' && lastLineIdx >= allLines.length - 1) return null;

  const nextLines = [...allLines];
  if (direction === 'up') {
    const above = nextLines[firstLineIdx - 1];
    nextLines.splice(firstLineIdx - 1, blockCount + 1, ...lines, above);
    const nextValue = nextLines.join('\n');
    const shift = -(above.length + 1);
    return {
      value: nextValue,
      selectionStart: Math.max(0, start + shift),
      selectionEnd: Math.max(0, end + shift),
    };
  } else {
    const below = nextLines[lastLineIdx + 1];
    nextLines.splice(firstLineIdx, blockCount + 1, below, ...lines);
    const nextValue = nextLines.join('\n');
    const shift = below.length + 1;
    return {
      value: nextValue,
      selectionStart: Math.max(lineStart, start + shift),
      selectionEnd: Math.max(lineStart, end + shift),
    };
  }
}

export function duplicateSelectedLines(
  content: string,
  start: number,
  end: number
): TextEditResult {
  const { lineStart, lineEnd, lines } = lineBoundsForSelection(content, start, end);
  const blockText = lines.join('\n');
  const inserted = `\n${blockText}`;
  const nextValue = `${content.slice(0, lineEnd)}${inserted}${content.slice(lineEnd)}`;
  const shift = blockText.length + 1;
  return {
    value: nextValue,
    selectionStart: start + shift,
    selectionEnd: end + shift,
  };
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function buildSearchRegex(query: string, opts: { matchCase?: boolean; useRegex?: boolean }): {
  regex: RegExp | null;
  error?: string;
} {
  if (!query) return { regex: null };
  const flags = opts.matchCase ? 'g' : 'gi';
  const pattern = opts.useRegex ? query : escapeRegExp(query);
  try {
    return { regex: new RegExp(pattern, flags) };
  } catch (err) {
    return {
      regex: null,
      error: err instanceof Error ? err.message : 'Invalid regular expression',
    };
  }
}

export function findAndReplaceInText(
  content: string,
  query: string,
  replacement: string,
  opts: {
    matchCase?: boolean;
    useRegex?: boolean;
    replaceAll?: boolean;
    matchIndex?: number;
  } = {}
): FindReplaceResult {
  if (!query) {
    return { matches: [], nextContent: content, replacedCount: 0 };
  }
  const { regex, error } = buildSearchRegex(query, opts);
  if (error || !regex) {
    return { matches: [], nextContent: content, replacedCount: 0, error };
  }

  const matches: FindMatchItem[] = [];
  let line = 1;
  let lastScanned = 0;
  let m: RegExpExecArray | null;
  while ((m = regex.exec(content)) !== null && matches.length < 2000) {
    const idx = m.index;
    const slice = content.slice(lastScanned, idx);
    for (let i = 0; i < slice.length; i++) {
      if (slice.charCodeAt(i) === 10) line++;
    }
    lastScanned = idx;
    matches.push({ index: idx, length: m[0].length, line });
    if (m[0].length === 0) {
      regex.lastIndex = idx + 1;
    }
  }

  if (matches.length === 0) {
    return { matches, nextContent: content, replacedCount: 0 };
  }

  if (opts.replaceAll) {
    const single = new RegExp(regex.source, regex.flags);
    const nextContent = content.replace(single, replacement);
    return {
      matches,
      nextContent,
      replacedCount: matches.length,
    };
  }

  if (typeof opts.matchIndex === 'number') {
    const wrapped = ((opts.matchIndex % matches.length) + matches.length) % matches.length;
    const hit = matches[wrapped];
    const singleRegex = new RegExp(regex.source, opts.matchCase ? '' : 'i');
    const actualSub = content.slice(hit.index, hit.index + hit.length);
    const replacedSub = opts.useRegex ? actualSub.replace(singleRegex, replacement) : replacement;
    const nextContent = `${content.slice(0, hit.index)}${replacedSub}${content.slice(
      hit.index + hit.length
    )}`;
    return {
      matches,
      nextContent,
      replacedCount: 1,
      nextSelection: { start: hit.index, end: hit.index + replacedSub.length },
    };
  }

  return { matches, nextContent: content, replacedCount: 0 };
}

export function extractFileSymbols(
  content: string,
  path: string,
  language?: string
): EditorSymbol[] {
  const symbols: EditorSymbol[] = [];
  const lines = content.split('\n');
  const lower = path.toLowerCase();
  const isMd = lower.endsWith('.md') || lower.endsWith('.markdown') || language === 'markdown';
  const isPy = lower.endsWith('.py');
  const isRust = lower.endsWith('.rs') || language === 'rust';
  const isCudaOrC = /\.(cu|cuh|c|h|cpp|hpp|cc)$/i.test(lower);

  for (let i = 0; i < lines.length; i++) {
    const lineNum = i + 1;
    const raw = lines[i];
    const trimmed = raw.trim();
    if (!trimmed) continue;

    if (isMd) {
      const h = /^(#{1,4})\s+(.+?)\s*$/.exec(trimmed);
      if (h) {
        symbols.push({
          name: h[2],
          kind: 'heading',
          line: lineNum,
          detail: h[1],
        });
      }
      continue;
    }

    if (isPy) {
      const pyClass = /^(?:class)\s+([A-Za-z_][A-Za-z0-9_]*)/.exec(trimmed);
      if (pyClass) {
        symbols.push({ name: pyClass[1], kind: 'class', line: lineNum });
        continue;
      }
      const pyFn = /^(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/.exec(trimmed);
      if (pyFn) {
        const isMethod = /^\s{2,}/.test(raw);
        symbols.push({
          name: pyFn[1],
          kind: isMethod ? 'method' : 'function',
          line: lineNum,
        });
      }
      continue;
    }

    if (isRust) {
      const rsItem = /^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+)?(fn|struct|enum|trait|type|impl)\s+([A-Za-z_][A-Za-z0-9_<>,:\s]*?)(?:[\s({;=]|where|$)/.exec(
        trimmed
      );
      if (rsItem) {
        const kw = rsItem[1];
        const rawName = rsItem[2].trim().split(/[\s<]/)[0] || rsItem[2].trim();
        const kind: SymbolKind =
          kw === 'fn'
            ? 'function'
            : kw === 'struct' || kw === 'enum'
              ? 'struct'
              : kw === 'trait'
                ? 'trait'
                : kw === 'impl'
                  ? 'class'
                  : 'type';
        symbols.push({ name: kw === 'impl' ? `impl ${rawName}` : rawName, kind, line: lineNum });
      }
      continue;
    }

    if (isCudaOrC) {
      const cStruct = /^(?:typedef\s+)?(struct|class|enum)\s+([A-Za-z_][A-Za-z0-9_]*)/.exec(trimmed);
      if (cStruct) {
        symbols.push({ name: cStruct[2], kind: 'struct', line: lineNum });
        continue;
      }
      const cFn = /^(?:(?:__global__|__device__|__host__|static|inline|extern)\s+)*[A-Za-z_][A-Za-z0-9_*:<>\s]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*$/.exec(
        trimmed
      );
      if (cFn && !/^(if|for|while|switch|return)$/.test(cFn[1])) {
        symbols.push({ name: cFn[1], kind: 'function', line: lineNum });
      }
      continue;
    }

    // TypeScript / JavaScript
    const tsDecl = /^(?:export\s+(?:default\s+)?)?(?:async\s+)?(function\*?|class|interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)/.exec(
      trimmed
    );
    if (tsDecl) {
      const kw = tsDecl[1].replace('*', '');
      const kind: SymbolKind =
        kw === 'function'
          ? 'function'
          : kw === 'class'
            ? 'class'
            : kw === 'interface'
              ? 'interface'
              : 'type';
      symbols.push({ name: tsDecl[2], kind, line: lineNum });
      continue;
    }

    const tsConst = /^(?:export\s+)?const\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\(|[A-Za-z_$]|function)/.exec(
      trimmed
    );
    if (tsConst) {
      symbols.push({ name: tsConst[1], kind: 'const', line: lineNum });
      continue;
    }

    const classMethod = /^(?:(?:public|private|protected|static|async|readonly)\s+)*(?:async\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\s*\([^)]*\)\s*(?::\s*[^=>{]+)?\s*\{/.exec(
      trimmed
    );
    if (
      classMethod &&
      /^\s{2,}/.test(raw) &&
      !/^(if|for|while|switch|catch|return|else)$/.test(classMethod[1])
    ) {
      symbols.push({ name: classMethod[1], kind: 'method', line: lineNum });
    }
  }

  return symbols;
}

function offsetToLineCol(content: string, offset: number): { line: number; col: number } {
  const clamped = Math.max(0, Math.min(offset, content.length));
  const slice = content.slice(0, clamped);
  const lastNl = slice.lastIndexOf('\n');
  const line = slice.split('\n').length;
  const col = clamped - lastNl;
  return { line, col };
}

export function analyzeCodeDiagnostics(
  content: string,
  path: string,
  language?: string
): CodeDiagnostic[] {
  const lower = path.toLowerCase();
  if (lower.endsWith('.json') || language === 'json') {
    if (!content.trim()) return [];
    try {
      JSON.parse(content);
      return [];
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Invalid JSON syntax';
      const posMatch = /position\s+(\d+)/i.exec(msg);
      const lineColMatch = /line\s+(\d+)\s+column\s+(\d+)/i.exec(msg);
      if (lineColMatch) {
        return [
          {
            line: Math.max(1, Number(lineColMatch[1])),
            col: Math.max(1, Number(lineColMatch[2])),
            severity: 'error',
            message: msg,
            source: 'json',
          },
        ];
      }
      if (posMatch) {
        const pos = offsetToLineCol(content, Number(posMatch[1]));
        return [{ ...pos, severity: 'error', message: msg, source: 'json' }];
      }
      return [{ line: 1, col: 1, severity: 'error', message: msg, source: 'json' }];
    }
  }

  // Skip prose-heavy markdown/text/svg files for bracket matching
  if (lower.endsWith('.md') || lower.endsWith('.markdown') || lower.endsWith('.txt') || lower.endsWith('.svg')) {
    return [];
  }

  const isPy = lower.endsWith('.py');
  const isJsFamily = /\.(js|mjs|cjs|ts|tsx|jsx|rs|cu|cuh|c|cpp|h|hpp|sh)$/i.test(lower);
  if (!isPy && !isJsFamily && language === 'markdown') {
    return [];
  }

  const diagnostics: CodeDiagnostic[] = [];
  const stack: Array<{ ch: string; expected: string; line: number; col: number }> = [];
  const pairs: Record<string, string> = { '(': ')', '[': ']', '{': '}' };
  const openersForCloser: Record<string, string> = { ')': '(', ']': '[', '}': '{' };

  let line = 1;
  let col = 1;
  let inSingleQuote = false;
  let singleQuoteStart = { line: 1, col: 1 };
  let inDoubleQuote = false;
  let doubleQuoteStart = { line: 1, col: 1 };
  let inBacktick = false;
  let backtickStart = { line: 1, col: 1 };
  let inPyTripleSingle = false;
  let inPyTripleDouble = false;
  let inLineComment = false;
  let inBlockComment = false;
  let blockCommentStart = { line: 1, col: 1 };

  for (let i = 0; i < content.length; i++) {
    const ch = content[i];
    const next = content[i + 1] ?? '';

    if (ch === '\n') {
      if (inSingleQuote) {
        diagnostics.push({
          ...singleQuoteStart,
          severity: 'error',
          message: "Unclosed string literal (')",
          source: 'syntax',
        });
        inSingleQuote = false;
      }
      if (inDoubleQuote) {
        diagnostics.push({
          ...doubleQuoteStart,
          severity: 'error',
          message: 'Unclosed string literal (")',
          source: 'syntax',
        });
        inDoubleQuote = false;
      }
      inLineComment = false;
      line++;
      col = 1;
      continue;
    }

    if (inLineComment) {
      col++;
      continue;
    }

    if (inBlockComment) {
      if (ch === '*' && next === '/') {
        inBlockComment = false;
        i++;
        col += 2;
        continue;
      }
      col++;
      continue;
    }

    if (inPyTripleSingle) {
      if (ch === '\\') {
        i++;
        col += 2;
        continue;
      }
      if (content.slice(i, i + 3) === "'''") {
        inPyTripleSingle = false;
        i += 2;
        col += 3;
        continue;
      }
      col++;
      continue;
    }

    if (inPyTripleDouble) {
      if (ch === '\\') {
        i++;
        col += 2;
        continue;
      }
      if (content.slice(i, i + 3) === '"""') {
        inPyTripleDouble = false;
        i += 2;
        col += 3;
        continue;
      }
      col++;
      continue;
    }

    if (inSingleQuote || inDoubleQuote || inBacktick) {
      if (ch === '\\') {
        i++;
        col += 2;
        continue;
      }
      if (inSingleQuote && ch === "'") inSingleQuote = false;
      else if (inDoubleQuote && ch === '"') inDoubleQuote = false;
      else if (inBacktick && ch === '`') inBacktick = false;
      col++;
      continue;
    }

    // Comments
    if (!isPy && ch === '/' && next === '/') {
      inLineComment = true;
      i++;
      col += 2;
      continue;
    }
    if (!isPy && ch === '/' && next === '*') {
      inBlockComment = true;
      blockCommentStart = { line, col };
      i++;
      col += 2;
      continue;
    }
    if ((isPy || lower.endsWith('.sh')) && ch === '#') {
      inLineComment = true;
      col++;
      continue;
    }

    // Python triple-quoted strings
    if (isPy && content.slice(i, i + 3) === "'''") {
      inPyTripleSingle = true;
      i += 2;
      col += 3;
      continue;
    }
    if (isPy && content.slice(i, i + 3) === '"""') {
      inPyTripleDouble = true;
      i += 2;
      col += 3;
      continue;
    }

    // Rust lifetime `'a` vs char literal `'x'` heuristic: skip quote tracking if Rust `'ident` without closing `'` on same line
    if (ch === "'" && (lower.endsWith('.rs') || language === 'rust')) {
      const rest = content.slice(i + 1, i + 6);
      if (/^[A-Za-z_][A-Za-z0-9_]*(?!')/.test(rest) && content[i + 2] !== "'") {
        col++;
        continue;
      }
    }

    if (ch === "'") {
      inSingleQuote = true;
      singleQuoteStart = { line, col };
      col++;
      continue;
    }
    if (ch === '"') {
      inDoubleQuote = true;
      doubleQuoteStart = { line, col };
      col++;
      continue;
    }
    if (!isPy && ch === '`') {
      inBacktick = true;
      backtickStart = { line, col };
      col++;
      continue;
    }

    if (pairs[ch]) {
      stack.push({ ch, expected: pairs[ch], line, col });
    } else if (openersForCloser[ch]) {
      const top = stack[stack.length - 1];
      if (!top) {
        diagnostics.push({
          line,
          col,
          severity: 'error',
          message: `Unexpected closing '${ch}' with no matching '${openersForCloser[ch]}'`,
          source: 'delimiters',
        });
      } else if (top.expected !== ch) {
        diagnostics.push({
          line,
          col,
          severity: 'error',
          message: `Mismatched delimiter: expected '${top.expected}' (opened at line ${top.line}), found '${ch}'`,
          source: 'delimiters',
        });
        stack.pop();
      } else {
        stack.pop();
      }
    }

    col++;
  }

  if (inSingleQuote) {
    diagnostics.push({ ...singleQuoteStart, severity: 'error', message: "Unclosed string literal (')", source: 'syntax' });
  }
  if (inDoubleQuote) {
    diagnostics.push({ ...doubleQuoteStart, severity: 'error', message: 'Unclosed string literal (")', source: 'syntax' });
  }
  if (inBacktick) {
    diagnostics.push({ ...backtickStart, severity: 'error', message: 'Unclosed template literal (`)', source: 'syntax' });
  }
  if (inBlockComment) {
    diagnostics.push({ ...blockCommentStart, severity: 'error', message: 'Unclosed block comment (/*)', source: 'syntax' });
  }
  for (const unclosed of stack) {
    diagnostics.push({
      line: unclosed.line,
      col: unclosed.col,
      severity: 'error',
      message: `Unclosed '${unclosed.ch}' (missing '${unclosed.expected}')`,
      source: 'delimiters',
    });
  }

  // Extra JS parser check via Function constructor when module syntax isn't present
  if (
    diagnostics.length === 0 &&
    /\.(js|mjs|cjs)$/i.test(lower) &&
    !/^\s*(?:import|export)\b/m.test(content)
  ) {
    try {
      // eslint-disable-next-line no-new-func
      new Function(content);
    } catch (err) {
      diagnostics.push({
        line: 1,
        col: 1,
        severity: 'error',
        message: err instanceof Error ? err.message : 'JavaScript syntax error',
        source: 'js-parse',
      });
    }
  }

  return diagnostics.slice(0, 40);
}

interface MutableFolderNode<T extends IdeWorkspaceFileLike> {
  id: string;
  name: string;
  fullPath: string;
  kind: 'folder' | 'file';
  file?: T;
  childrenMap: Map<string, MutableFolderNode<T>>;
  fileNodes: FileTreeNode<T>[];
}

function finalizeTreeNode<T extends IdeWorkspaceFileLike>(
  folder: MutableFolderNode<T>
): FileTreeNode<T>[] {
  const subFolders = Array.from(folder.childrenMap.values())
    .sort((a, b) => a.name.localeCompare(b.name))
    .map<FileTreeNode<T>>((child) => {
      const children = finalizeTreeNode(child);
      const hasModifiedDescendant = children.some(
        (c) => (c.kind === 'file' ? Boolean(c.file?.modified) : c.hasModifiedDescendant)
      );
      const fileCount = children.reduce(
        (sum, c) => sum + (c.kind === 'file' ? 1 : c.fileCount),
        0
      );
      return {
        id: child.id,
        name: child.name,
        fullPath: child.fullPath,
        kind: 'folder',
        children,
        hasModifiedDescendant,
        fileCount,
      };
    });

  const sortedFiles = [...folder.fileNodes].sort((a, b) => a.name.localeCompare(b.name));
  return [...subFolders, ...sortedFiles];
}

export function buildFileTree<T extends IdeWorkspaceFileLike>(files: readonly T[]): FileTreeNode<T>[] {
  const root: MutableFolderNode<T> = {
    id: 'dir:root',
    name: '',
    fullPath: '',
    kind: 'folder',
    childrenMap: new Map(),
    fileNodes: [],
  };

  for (const file of files) {
    const cleaned = file.path.replace(/^\/+/, '');
    const parts = cleaned.split('/').filter(Boolean);
    if (parts.length === 0) continue;

    let cursor = root;
    for (let i = 0; i < parts.length - 1; i++) {
      const seg = parts[i];
      const fullPath = parts.slice(0, i + 1).join('/');
      let sub = cursor.childrenMap.get(seg);
      if (!sub) {
        sub = {
          id: `dir:${fullPath}`,
          name: seg,
          fullPath,
          kind: 'folder',
          childrenMap: new Map(),
          fileNodes: [],
        };
        cursor.childrenMap.set(seg, sub);
      }
      cursor = sub;
    }

    const fileName = parts[parts.length - 1];
    cursor.fileNodes.push({
      id: `file:${file.path}`,
      name: fileName,
      fullPath: file.path,
      kind: 'file',
      file,
      children: [],
      hasModifiedDescendant: Boolean(file.modified),
      fileCount: 1,
    });
  }

  return finalizeTreeNode(root);
}

export function computeWorkspaceReplacements(
  files: readonly IdeWorkspaceFileLike[],
  query: string,
  replacement: string,
  opts: { matchCase?: boolean; useRegex?: boolean } = {}
): WorkspaceReplaceSummary {
  if (!query) {
    return { totalMatches: 0, affectedFiles: [] };
  }
  const { regex, error } = buildSearchRegex(query, opts);
  if (error || !regex) {
    return { totalMatches: 0, affectedFiles: [], error };
  }

  const affectedFiles: WorkspaceReplaceFileResult[] = [];
  let totalMatches = 0;
  for (const file of files) {
    const res = findAndReplaceInText(file.content, query, replacement, {
      matchCase: opts.matchCase,
      useRegex: opts.useRegex,
      replaceAll: true,
    });
    if (res.error) {
      return { totalMatches: 0, affectedFiles: [], error: res.error };
    }
    if (res.matches.length > 0 && res.nextContent !== file.content) {
      totalMatches += res.matches.length;
      affectedFiles.push({
        path: file.path,
        matchCount: res.matches.length,
        nextContent: res.nextContent,
      });
    }
  }
  return { totalMatches, affectedFiles };
}

function resolveWorkspaceCandidate(rawPath: string, knownPaths: readonly string[]): string | null {
  const cleaned = rawPath
    .trim()
    .replace(/^['"`]|['"`]$/g, '')
    .replace(/^\/workspace\//, '')
    .replace(/^\.\//, '');
  if (!cleaned) return null;

  const exact = knownPaths.find((p) => p === cleaned);
  if (exact) return exact;

  const suffixMatches = knownPaths.filter((p) => p.endsWith(`/${cleaned}`) || p === cleaned);
  if (suffixMatches.length === 1) return suffixMatches[0];

  const base = cleaned.split('/').pop() ?? '';
  if (base) {
    const baseMatches = knownPaths.filter((p) => (p.split('/').pop() ?? '') === base);
    if (baseMatches.length === 1) return baseMatches[0];
  }
  return null;
}

export function extractTerminalFileLinks(
  lineText: string,
  knownPaths: readonly string[]
): TerminalFileLink[] {
  if (!lineText || knownPaths.length === 0) return [];
  const links: TerminalFileLink[] = [];
  const seenRanges = new Set<string>();

  const pushLink = (
    rawText: string,
    rawPath: string,
    lineNumStr: string,
    colStr: string | undefined,
    startIndex: number
  ) => {
    const lineNum = Number(lineNumStr);
    if (!Number.isFinite(lineNum) || lineNum < 1) return;
    const resolvedPath = resolveWorkspaceCandidate(rawPath, knownPaths);
    if (!resolvedPath) return;
    const endIndex = startIndex + rawText.length;
    const rangeKey = `${startIndex}:${endIndex}`;
    if (seenRanges.has(rangeKey)) return;
    seenRanges.add(rangeKey);
    links.push({
      resolvedPath,
      rawText,
      line: lineNum,
      col: colStr ? Number(colStr) : undefined,
      startIndex,
      endIndex,
    });
  };

  // Pattern 1: Python tracebacks: File "/workspace/src/hopf.py", line 14
  const pyRe = /File\s+"([^"]+)",\s+line\s+(\d+)/g;
  let m: RegExpExecArray | null;
  while ((m = pyRe.exec(lineText)) !== null) {
    pushLink(m[0], m[1], m[2], undefined, m.index);
  }

  // Pattern 2: path/file.ext:14 or path/file.ext:14:9
  const colonRe =
    /(?:^|[\s(>'"[])((?:\.?\/workspace\/|\.?\/)?[A-Za-z0-9_.\-/]+\.[A-Za-z0-9]+):(\d+)(?::(\d+))?/g;
  while ((m = colonRe.exec(lineText)) !== null) {
    const fullMatch = m[0];
    const token = m[1];
    const tokenStart = m.index + fullMatch.indexOf(token);
    const rawSlice = lineText.slice(tokenStart, m.index + fullMatch.length);
    pushLink(rawSlice, token, m[2], m[3], tokenStart);
  }

  return links.sort((a, b) => a.startIndex - b.startIndex);
}

export function stripAnsiSequences(text: string): string {
  // eslint-disable-next-line no-control-regex
  return text.replace(/\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g, '');
}

const TERMINAL_ERROR_RE =
  /^(?:Traceback \(most recent call last\):|[A-Za-z]*(?:Error|Exception|Panic):|SyntaxError:|TypeError:|NameError:|ReferenceError:|ModuleNotFoundError:|ImportError:|error\[E\d+\]:|error:|fatal:|FAIL\b)/;

export function detectTerminalErrorBlock(
  recentLines: readonly string[],
  knownPaths: readonly string[] = []
): TerminalErrorBlock | null {
  const cleaned = recentLines
    .map((l) => stripAnsiSequences(l).replace(/\r/g, '').trimEnd())
    .filter((l) => l.trim().length > 0);
  if (cleaned.length === 0) return null;

  let matchIdx = -1;
  for (let i = cleaned.length - 1; i >= 0; i--) {
    if (TERMINAL_ERROR_RE.test(cleaned[i].trim())) {
      matchIdx = i;
      break;
    }
  }
  if (matchIdx === -1) return null;

  const startIdx = Math.max(0, matchIdx - 4);
  const windowLines = cleaned.slice(startIdx, Math.min(cleaned.length, matchIdx + 6));
  const summaryLine = cleaned[matchIdx].trim().slice(0, 120);

  let foundPath: string | undefined;
  let foundLine: number | undefined;
  for (let i = windowLines.length - 1; i >= 0; i--) {
    const links = extractTerminalFileLinks(windowLines[i], knownPaths);
    if (links.length > 0) {
      foundPath = links[0].resolvedPath;
      foundLine = links[0].line;
      break;
    }
  }

  return {
    summary: summaryLine,
    snippet: windowLines.join('\n').slice(0, 1400),
    filePath: foundPath,
    line: foundLine,
  };
}

export interface InlineFileCitation {
  readonly path: string;
  readonly line?: number;
  readonly label: string;
}

export function parseInlineFileCitation(
  rawCode: string,
  knownPaths: readonly string[]
): InlineFileCitation | null {
  const trimmed = rawCode.trim();
  if (!trimmed || trimmed.length > 220 || /\s/.test(trimmed) || trimmed.includes('://')) {
    return null;
  }
  const m =
    /^((?:\/workspace\/|\.\/)?[A-Za-z0-9_.\-/]+\.[A-Za-z0-9]+)(?::L?(\d+)(?::\d+)?(?:-L?\d+)?)?$/.exec(
      trimmed
    );
  if (!m) return null;

  const resolvedPath = resolveWorkspaceCandidate(m[1], knownPaths);
  if (!resolvedPath) return null;

  const lineNum = m[2] ? Number(m[2]) : undefined;
  const line = lineNum && Number.isFinite(lineNum) && lineNum >= 1 ? lineNum : undefined;
  const baseName = resolvedPath.split('/').pop() ?? resolvedPath;
  const label = line ? `${baseName}:${line}` : baseName;
  return { path: resolvedPath, line, label };
}

export interface InlineReviewComment {
  readonly id: string;
  readonly path: string;
  readonly line: number;
  readonly endLine?: number;
  readonly excerpt?: string;
  readonly text: string;
  readonly createdAt: string;
}

export function formatReviewCommentsPrompt(
  comments: readonly InlineReviewComment[]
): string {
  if (comments.length === 0) return '';
  const byFile = new Map<string, InlineReviewComment[]>();
  for (const c of comments) {
    const list = byFile.get(c.path) ?? [];
    list.push(c);
    byFile.set(c.path, list);
  }

  const sections: string[] = [
    `Please address ${comments.length} inline code review comment${comments.length === 1 ? '' : 's'}:`,
  ];
  for (const [path, list] of byFile.entries()) {
    const sorted = [...list].sort((a, b) => a.line - b.line);
    sections.push('', `### \`${path}\``);
    for (const item of sorted) {
      const span =
        item.endLine && item.endLine > item.line
          ? `L${item.line}-L${item.endLine}`
          : `L${item.line}`;
      const excerptPart = item.excerpt?.trim()
        ? ` (\`${item.excerpt.trim().slice(0, 72)}\`)`
        : '';
      sections.push(`- **${span}**${excerptPart}: ${item.text.trim()}`);
    }
  }
  return sections.join('\n').trim();
}
