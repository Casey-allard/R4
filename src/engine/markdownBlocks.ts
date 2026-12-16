/**
 * Pure Markdown block & fence parser for chat replies and collapsible reasoning bubbles.
 *
 * Prevents common small-LLM formatting failures from corrupting the UI:
 * - Unclosed ```bash / ``` fences swallowing normal prose and headings into IDE code windows.
 * - Prose-filled ```bash / ```sh / ``` blocks that contain Markdown headings, bold labels,
 *   or English sentences instead of shell commands.
 * - Stray internal control tags (<think>, </think>, <|channel>thought, <tool_call>, etc.).
 */

export type MarkdownBlock =
  | { readonly kind: 'text'; readonly text: string }
  | { readonly kind: 'code'; readonly lang: string; readonly code: string }
  | { readonly kind: 'math'; readonly tex: string };

const SHELL_LANGS = new Set(['', 'bash', 'sh', 'shell', 'zsh', 'console', 'text', 'txt', 'plain']);

const SHELL_LINE_RE =
  /^\s*(?:\$\s+)?(?:cd|ls|pwd|cat|echo|grep|rg|find|git|npm|npx|pnpm|yarn|node|tsx|cargo|rustc|python|python3|pip|mkdir|rm|cp|mv|chmod|curl|wget|sed|awk|head|tail|wc|sort|uniq|diff|make|cmake|docker|kubectl|export|source|env|which|ps|kill|tar|zip|unzip|touch|tree|pytest|vitest|jest)\b|^\s*[A-Za-z_][A-Za-z0-9_]*=[^\s]|^\s*(?:#!\/|export\s+|alias\s+|set\s+-[a-z]+)|[|]{1,2}\s*[a-zA-Z]|&&\s*[a-zA-Z]|--[a-zA-Z0-9-]+|\.[\/\\][a-zA-Z0-9_./-]+/;

export function stripInternalControlTags(raw: string): string {
  return raw
    .replace(/<\/?think>/gi, '')
    .replace(/<\|channel>thought\s*/gi, '')
    .replace(/<channel\|>\s*/gi, '')
    .replace(/<\/?tool_call\s*>/gi, '')
    .replace(/<\/?tool_response[^>]*>/gi, '');
}

/**
 * Returns true when a fenced block labeled as shell/bash/untyped is actually Markdown prose
 * (e.g. headings, bold text, bullet explanations, or multi-sentence English paragraphs) rather
 * than executable shell commands.
 */
export function looksLikeProseNotShell(lang: string, body: string): boolean {
  const normalizedLang = lang.trim().toLowerCase();
  if (!SHELL_LANGS.has(normalizedLang)) return false;

  const lines = body
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length === 0) return false;

  // Explicit Markdown prose markers inside a "bash" or untyped fence are a dead giveaway.
  const hasMarkdownHeading = lines.some((l) => /^#{1,4}\s+[A-Z0-9]/.test(l) && !/^#!/.test(l));
  const hasMarkdownBold = /\*\*[^*\n]{2,}\*\*/.test(body);
  const hasBulletProse = lines.some((l) => /^[-*]\s+[A-Z][a-z]+\s+[a-z]+/.test(l));
  const hasNumberedProse = lines.some((l) => /^\d+\.\s+[A-Z][a-z]+\s+[a-z]+/.test(l));

  let shellLikeLines = 0;
  let proseSentenceLines = 0;

  for (const line of lines) {
    if (SHELL_LINE_RE.test(line)) {
      shellLikeLines++;
      continue;
    }
    const wordCount = line.split(/\s+/).filter(Boolean).length;
    const looksLikeSentence =
      wordCount >= 5 &&
      /[A-Za-z]{3,}/.test(line) &&
      (/[.!?:]$/.test(line) || /^(?:The|This|We|I|To|For|In|On|It|Here|First|Next|Then|Finally|Note|Step|Summary)\b/i.test(line));
    if (looksLikeSentence) {
      proseSentenceLines++;
    }
  }

  if (shellLikeLines > 0 && !hasMarkdownHeading && !hasMarkdownBold && proseSentenceLines === 0) {
    return false;
  }

  if (hasMarkdownHeading || hasMarkdownBold) {
    return shellLikeLines === 0 || proseSentenceLines >= shellLikeLines;
  }

  if ((hasBulletProse || hasNumberedProse) && shellLikeLines === 0) {
    return true;
  }

  return proseSentenceLines >= 2 && shellLikeLines === 0;
}

/**
 * Clean a single-line reasoning preview (for the collapsed thinking bar) by removing
 * Markdown prefixes, backticks, emphasis markers, and raw LaTeX delimiters.
 */
export function cleanReasoningPreviewLine(raw: string): string {
  const cleaned = stripInternalControlTags(raw)
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !/^```/.test(l) && l !== '$$' && l !== '\\[' && l !== '\\]');
  const last = cleaned[cleaned.length - 1] ?? '';
  return last
    .replace(/^#{1,6}\s+/, '')
    .replace(/^[-*+]\s+/, '')
    .replace(/^\d+\.\s+/, '')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/\*([^*]+)\*/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\\\(([^)]+)\\\)/g, (_, inner: string) => inner.trim())
    .replace(/\\\[([^\]]+)\\\]/g, (_, inner: string) => inner.trim())
    .replace(/\$\$([^$]+)\$\$/g, (_, inner: string) => inner.trim())
    .trim();
}

export function parseMarkdownBlocks(raw: string): MarkdownBlock[] {
  const cleaned = stripInternalControlTags(raw);
  const lines = cleaned.split('\n');
  const blocks: MarkdownBlock[] = [];
  let textLines: string[] = [];

  const flushText = () => {
    if (textLines.length === 0) return;
    const joined = textLines.join('\n');
    textLines = [];
    if (blocks.length > 0 && blocks[blocks.length - 1].kind === 'text') {
      const prev = blocks[blocks.length - 1];
      if (prev.kind === 'text') {
        blocks[blocks.length - 1] = { kind: 'text', text: `${prev.text}\n${joined}` };
        return;
      }
    }
    blocks.push({ kind: 'text', text: joined });
  };

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    // 1. Fenced code block (or ```math display math block)
    const openMatch = /^\s*```([A-Za-z0-9_+#.-]{0,20})\s*$/.exec(line);
    if (openMatch) {
      const lang = (openMatch[1] ?? '').trim().toLowerCase();
      const codeLines: string[] = [];
      let closed = false;
      let j = i + 1;
      while (j < lines.length) {
        if (/^\s*```\s*$/.test(lines[j])) {
          closed = true;
          j++;
          break;
        }
        codeLines.push(lines[j]);
        j++;
      }

      const body = codeLines.join('\n').trimEnd();
      if (!body.trim()) {
        i = j;
        continue;
      }

      if (lang === 'math') {
        flushText();
        blocks.push({ kind: 'math', tex: body.trim() });
        i = j;
        continue;
      }

      const shouldRescueAsProse =
        looksLikeProseNotShell(lang, body) ||
        (!closed &&
          SHELL_LANGS.has(lang) &&
          codeLines.some(
            (l) =>
              /^#{1,4}\s+/.test(l.trim()) ||
              /^[-*]\s+/.test(l.trim()) ||
              /\*\*[^*\n]+\*\*/.test(l) ||
              l.trim().split(/\s+/).length >= 8
          ));

      if (shouldRescueAsProse) {
        textLines.push(body);
        i = j;
        continue;
      }

      flushText();
      blocks.push({ kind: 'code', lang, code: body });
      i = j;
      continue;
    }

    // 2. Standalone single-line display math: $$ ... $$ or \[ ... \]
    const singleDollarBlock = /^\$\$(.+?)\$\$$/.exec(trimmed);
    if (singleDollarBlock && singleDollarBlock[1].trim()) {
      flushText();
      blocks.push({ kind: 'math', tex: singleDollarBlock[1].trim() });
      i++;
      continue;
    }

    const singleBracketBlock = /^\\\[(.+?)\\\]$/.exec(trimmed);
    if (singleBracketBlock && singleBracketBlock[1].trim()) {
      flushText();
      blocks.push({ kind: 'math', tex: singleBracketBlock[1].trim() });
      i++;
      continue;
    }

    // 3. Multi-line display math: $$ ... $$
    if (trimmed === '$$' || (trimmed.startsWith('$$') && !trimmed.slice(2).includes('$$'))) {
      const mathLines: string[] = [];
      const firstRest = trimmed.slice(2).trim();
      if (firstRest) mathLines.push(firstRest);
      let j = i + 1;
      let closed = false;
      while (j < lines.length) {
        const curTrim = lines[j].trim();
        if (curTrim === '$$') {
          closed = true;
          j++;
          break;
        }
        if (curTrim.endsWith('$$')) {
          const before = curTrim.slice(0, -2).trim();
          if (before) mathLines.push(before);
          closed = true;
          j++;
          break;
        }
        mathLines.push(lines[j]);
        j++;
      }
      if (closed && mathLines.join('\n').trim()) {
        flushText();
        blocks.push({ kind: 'math', tex: mathLines.join('\n').trim() });
        i = j;
        continue;
      }
    }

    // 4. Multi-line display math: \[ ... \]
    if (trimmed === '\\[' || (trimmed.startsWith('\\[') && !trimmed.includes('\\]'))) {
      const mathLines: string[] = [];
      const firstRest = trimmed.slice(2).trim();
      if (firstRest) mathLines.push(firstRest);
      let j = i + 1;
      let closed = false;
      while (j < lines.length) {
        const curTrim = lines[j].trim();
        if (curTrim === '\\]') {
          closed = true;
          j++;
          break;
        }
        if (curTrim.endsWith('\\]')) {
          const before = curTrim.slice(0, -2).trim();
          if (before) mathLines.push(before);
          closed = true;
          j++;
          break;
        }
        mathLines.push(lines[j]);
        j++;
      }
      if (closed && mathLines.join('\n').trim()) {
        flushText();
        blocks.push({ kind: 'math', tex: mathLines.join('\n').trim() });
        i = j;
        continue;
      }
    }

    textLines.push(line);
    i++;
  }

  flushText();
  return blocks;
}

/**
 * Extracts a Mermaid diagram block from Markdown (supporting both closed ```` ```mermaid ... ``` ````
 * fences and unclosed EOF fences emitted by small local models).
 */
export function extractMermaidCodeFromMarkdown(markdown: string): string | null {
  if (!markdown) return null;
  const closed = /```mermaid\s*\n([\s\S]*?)```/i.exec(markdown);
  const candidate =
    closed?.[1]?.trim() ??
    /```mermaid\s*\n([\s\S]+)$/i.exec(markdown)?.[1]?.trim() ??
    '';
  return candidate.length >= 10 ? candidate : null;
}
