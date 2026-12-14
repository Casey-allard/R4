export type SyntaxTokenKind =
  | 'plain'
  | 'comment'
  | 'string'
  | 'number'
  | 'keyword'
  | 'type'
  | 'property'
  | 'punctuation';

export interface SyntaxToken {
  readonly kind: SyntaxTokenKind;
  readonly text: string;
}

const TS_KEYWORDS = new Set([
  'as',
  'async',
  'await',
  'break',
  'case',
  'catch',
  'class',
  'const',
  'continue',
  'default',
  'do',
  'else',
  'enum',
  'export',
  'extends',
  'false',
  'finally',
  'for',
  'from',
  'function',
  'if',
  'implements',
  'import',
  'in',
  'instanceof',
  'interface',
  'let',
  'new',
  'null',
  'of',
  'private',
  'protected',
  'public',
  'readonly',
  'return',
  'static',
  'super',
  'switch',
  'this',
  'throw',
  'true',
  'try',
  'type',
  'typeof',
  'undefined',
  'var',
  'void',
  'while',
  'yield',
]);

const RUST_KEYWORDS = new Set([
  'as',
  'async',
  'await',
  'break',
  'const',
  'continue',
  'crate',
  'dyn',
  'else',
  'enum',
  'extern',
  'false',
  'fn',
  'for',
  'if',
  'impl',
  'in',
  'let',
  'loop',
  'match',
  'mod',
  'move',
  'mut',
  'pub',
  'ref',
  'return',
  'self',
  'Self',
  'static',
  'struct',
  'super',
  'trait',
  'true',
  'type',
  'unsafe',
  'use',
  'where',
  'while',
]);

const RUST_TYPES = new Set([
  'bool',
  'char',
  'f32',
  'f64',
  'i8',
  'i16',
  'i32',
  'i64',
  'i128',
  'isize',
  'str',
  'u8',
  'u16',
  'u32',
  'u64',
  'u128',
  'usize',
  'Option',
  'Result',
  'Vec',
  'String',
  'Box',
]);

const PY_KEYWORDS = new Set([
  'and',
  'as',
  'assert',
  'async',
  'await',
  'break',
  'class',
  'continue',
  'def',
  'del',
  'elif',
  'else',
  'except',
  'False',
  'finally',
  'for',
  'from',
  'global',
  'if',
  'import',
  'in',
  'is',
  'lambda',
  'None',
  'nonlocal',
  'not',
  'or',
  'pass',
  'raise',
  'return',
  'True',
  'try',
  'while',
  'with',
  'yield',
]);

export function resolveSyntaxLanguage(
  filePath: string,
  declared?: string
): 'typescript' | 'rust' | 'json' | 'markdown' | 'python' | 'shell' {
  const lower = filePath.toLowerCase();
  if (lower.endsWith('.rs') || declared === 'rust') return 'rust';
  if (lower.endsWith('.json') || declared === 'json') return 'json';
  if (lower.endsWith('.md') || declared === 'markdown') return 'markdown';
  if (lower.endsWith('.py')) return 'python';
  if (lower.endsWith('.sh') || lower.endsWith('.bash')) return 'shell';
  return 'typescript';
}

export const SYNTAX_TOKEN_CLASS: Readonly<Record<SyntaxTokenKind, string>> = {
  plain: 'text-[#E2E8F4]',
  comment: 'text-[#5F6C82] italic',
  string: 'text-[#86EFAC]',
  number: 'text-[#FCD34D]',
  keyword: 'text-[#7DD3FC]',
  type: 'text-[#C4B5FD]',
  property: 'text-[#93C5FD]',
  punctuation: 'text-[#7C879E]',
};

/**
 * Pure, XSS-safe single-line tokenizer returning typed spans for React rendering.
 * Never outputs raw HTML.
 */
export function tokenizeCodeLine(
  line: string,
  lang: 'typescript' | 'rust' | 'json' | 'markdown' | 'python' | 'shell'
): SyntaxToken[] {
  if (!line) return [{ kind: 'plain', text: '' }];

  if (lang === 'markdown') {
    const trimmed = line.trimStart();
    if (trimmed.startsWith('#')) {
      return [{ kind: 'keyword', text: line }];
    }
    if (trimmed.startsWith('```')) {
      return [{ kind: 'type', text: line }];
    }
    if (trimmed.startsWith('>')) {
      return [{ kind: 'comment', text: line }];
    }
  }

  const tokens: SyntaxToken[] = [];
  const len = line.length;
  let i = 0;

  const push = (kind: SyntaxTokenKind, text: string) => {
    if (!text) return;
    const prev = tokens[tokens.length - 1];
    if (prev && prev.kind === kind) {
      tokens[tokens.length - 1] = { kind, text: prev.text + text };
    } else {
      tokens.push({ kind, text });
    }
  };

  while (i < len) {
    const ch = line[i];
    const next = i + 1 < len ? line[i + 1] : '';

    // Line comments
    if (
      (lang !== 'json' && lang !== 'python' && lang !== 'shell' && ch === '/' && next === '/') ||
      ((lang === 'python' || lang === 'shell') && ch === '#')
    ) {
      push('comment', line.slice(i));
      break;
    }

    // Inline block comments /* ... */
    if (lang !== 'json' && ch === '/' && next === '*') {
      const end = line.indexOf('*/', i + 2);
      if (end === -1) {
        push('comment', line.slice(i));
        break;
      }
      push('comment', line.slice(i, end + 2));
      i = end + 2;
      continue;
    }

    // Strings ("...", '...', `...`)
    if (ch === '"' || ch === "'" || (ch === '`' && lang !== 'json')) {
      const quote = ch;
      let j = i + 1;
      while (j < len) {
        if (line[j] === '\\') {
          j += 2;
          continue;
        }
        if (line[j] === quote) {
          j += 1;
          break;
        }
        j += 1;
      }
      const literal = line.slice(i, j);
      if (lang === 'json' && quote === '"') {
        const after = line.slice(j).trimStart();
        push(after.startsWith(':') ? 'property' : 'string', literal);
      } else {
        push('string', literal);
      }
      i = j;
      continue;
    }

    // Numbers (decimal, hex, binary, float)
    if (/[0-9]/.test(ch) && (i === 0 || !/[A-Za-z0-9_$]/.test(line[i - 1]))) {
      let j = i + 1;
      while (j < len && /[0-9a-fA-FxXoObB._eE+-]/.test(line[j])) {
        if ((line[j] === '+' || line[j] === '-') && line[j - 1] !== 'e' && line[j - 1] !== 'E') {
          break;
        }
        j += 1;
      }
      push('number', line.slice(i, j));
      i = j;
      continue;
    }

    // Identifiers, keywords, and types
    if (/[A-Za-z_$]/.test(ch)) {
      let j = i + 1;
      while (j < len && /[A-Za-z0-9_$]/.test(line[j])) j += 1;
      const word = line.slice(i, j);

      if (lang === 'rust') {
        if (RUST_KEYWORDS.has(word)) {
          push('keyword', word);
        } else if (RUST_TYPES.has(word) || /^[A-Z][A-Za-z0-9_]*$/.test(word)) {
          push('type', word);
        } else {
          push('plain', word);
        }
      } else if (lang === 'python') {
        if (PY_KEYWORDS.has(word)) {
          push('keyword', word);
        } else if (/^[A-Z][A-Za-z0-9_]*$/.test(word)) {
          push('type', word);
        } else {
          push('plain', word);
        }
      } else if (lang === 'json') {
        if (word === 'true' || word === 'false' || word === 'null') {
          push('keyword', word);
        } else {
          push('plain', word);
        }
      } else {
        if (TS_KEYWORDS.has(word)) {
          push('keyword', word);
        } else if (/^[A-Z][A-Za-z0-9_]*$/.test(word)) {
          push('type', word);
        } else {
          push('plain', word);
        }
      }
      i = j;
      continue;
    }

    // Punctuation & operators
    if (/[{}()[\].,:;?+\-*/=<>!&|^~%]/.test(ch)) {
      push('punctuation', ch);
      i += 1;
      continue;
    }

    push('plain', ch);
    i += 1;
  }

  return tokens;
}
