/**
 * Pure ANSI SGR Escape Sequence Parser for Native In-Browser Terminal Rendering.
 *
 * Parses standard SGR color/style codes (\x1b[...m) into styled spans while
 * cleanly stripping non-SGR control/OSC sequences so shell output looks crisp
 * and native without leaking raw escape characters.
 */

export interface AnsiSpan {
  readonly text: string;
  readonly fgClass?: string;
  readonly bgClass?: string;
  readonly bold?: boolean;
  readonly dim?: boolean;
  readonly italic?: boolean;
  readonly underline?: boolean;
}

const FG_CLASSES: Record<number, string> = {
  30: 'text-[#4B5563]',
  31: 'text-[#F87171]',
  32: 'text-[#4ADE80]',
  33: 'text-[#FBBF24]',
  34: 'text-[#60A5FA]',
  35: 'text-[#C084FC]',
  36: 'text-[#22D3EE]',
  37: 'text-[#E5E7EB]',
  90: 'text-[#6B7280]',
  91: 'text-[#FCA5A5]',
  92: 'text-[#86EFAC]',
  93: 'text-[#FDE047]',
  94: 'text-[#93C5FD]',
  95: 'text-[#D8B4FE]',
  96: 'text-[#67E8F9]',
  97: 'text-[#FFFFFF]',
};

const BG_CLASSES: Record<number, string> = {
  40: 'bg-[#111827]',
  41: 'bg-[#7F1D1D]/70',
  42: 'bg-[#14532D]/70',
  43: 'bg-[#78350F]/70',
  44: 'bg-[#1E3A8A]/70',
  45: 'bg-[#581C87]/70',
  46: 'bg-[#164E63]/70',
  47: 'bg-[#374151]',
  100: 'bg-[#1F2937]',
  101: 'bg-[#991B1B]/70',
  102: 'bg-[#166534]/70',
  103: 'bg-[#92400E]/70',
  104: 'bg-[#1D4ED8]/70',
  105: 'bg-[#6B21A8]/70',
  106: 'bg-[#155E75]/70',
  107: 'bg-[#4B5563]',
};

// Matches OSC sequences (\x1b]...\x07 or \x1b]...\x1b\\) and non-SGR CSI sequences
const NON_SGR_ESCAPE_RE = /\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-9;?]*[A-LN-Za-ln-z]/g;
const SGR_TOKEN_RE = /\x1b\[([0-9;]*)m/g;

export function parseAnsiSpans(input: string): AnsiSpan[] {
  if (!input) return [];
  const cleaned = input.replace(/\r\n/g, '\n').replace(NON_SGR_ESCAPE_RE, '');
  const spans: AnsiSpan[] = [];

  let fgClass: string | undefined;
  let bgClass: string | undefined;
  let bold = false;
  let dim = false;
  let italic = false;
  let underline = false;

  let lastIndex = 0;
  SGR_TOKEN_RE.lastIndex = 0;
  let match: RegExpExecArray | null;

  const pushText = (chunk: string) => {
    if (!chunk) return;
    spans.push({
      text: chunk,
      ...(fgClass ? { fgClass } : {}),
      ...(bgClass ? { bgClass } : {}),
      ...(bold ? { bold: true } : {}),
      ...(dim ? { dim: true } : {}),
      ...(italic ? { italic: true } : {}),
      ...(underline ? { underline: true } : {}),
    });
  };

  while ((match = SGR_TOKEN_RE.exec(cleaned)) !== null) {
    if (match.index > lastIndex) {
      pushText(cleaned.slice(lastIndex, match.index));
    }
    const rawCodes = match[1];
    const codes = rawCodes
      ? rawCodes.split(';').map((c) => (c === '' ? 0 : Number.parseInt(c, 10)))
      : [0];

    for (let i = 0; i < codes.length; i++) {
      const code = codes[i];
      if (Number.isNaN(code) || code === 0) {
        fgClass = undefined;
        bgClass = undefined;
        bold = false;
        dim = false;
        italic = false;
        underline = false;
      } else if (code === 1) {
        bold = true;
      } else if (code === 2) {
        dim = true;
      } else if (code === 3) {
        italic = true;
      } else if (code === 4) {
        underline = true;
      } else if (code === 22) {
        bold = false;
        dim = false;
      } else if (code === 23) {
        italic = false;
      } else if (code === 24) {
        underline = false;
      } else if (code === 39) {
        fgClass = undefined;
      } else if (code === 49) {
        bgClass = undefined;
      } else if (code in FG_CLASSES) {
        fgClass = FG_CLASSES[code];
      } else if (code in BG_CLASSES) {
        bgClass = BG_CLASSES[code];
      } else if (code === 38 || code === 48) {
        // Skip extended 256-color (5;n) or truecolor (2;r;g;b) arguments cleanly
        const mode = codes[i + 1];
        if (mode === 5) i += 2;
        else if (mode === 2) i += 4;
      }
    }

    lastIndex = match.index + match[0].length;
  }

  if (lastIndex < cleaned.length) {
    pushText(cleaned.slice(lastIndex));
  }

  return spans;
}

export function stripAnsiCodes(input: string): string {
  return parseAnsiSpans(input)
    .map((s) => s.text)
    .join('');
}
