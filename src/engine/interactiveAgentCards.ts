export interface InteractiveQuestionItem {
  readonly question: string;
  readonly options: readonly string[];
  readonly isMultiSelect?: boolean;
}

export interface InteractiveQuestionBlock {
  readonly questions: readonly InteractiveQuestionItem[];
}

const ASK_QUESTION_FENCE_RE = /```ask_question\s*\n([\s\S]*?)```/gi;
const ANY_CODE_FENCE_RE = /```[\s\S]*?```/g;

function cleanOptionText(raw: string): string {
  let out = raw.trim();
  // Normalize bold "(Recommended)" markers inside option strings
  out = out.replace(/^\*\*(\(Recommended\))\*\*\s*/i, '$1 ');
  out = out.replace(/\*\*(\(Recommended\))\*\*/gi, '$1');
  // Strip outer bold wrapping like **Option Name** — description -> Option Name — description
  out = out.replace(/^\*\*([^*]+)\*\*/, '$1');
  return out.replace(/\s+/g, ' ').trim();
}

function validateQuestionsArray(raw: unknown): InteractiveQuestionItem[] {
  if (!Array.isArray(raw)) return [];
  const valid: InteractiveQuestionItem[] = [];
  for (const entry of raw) {
    if (!entry || typeof entry !== 'object') continue;
    const obj = entry as Record<string, unknown>;
    const q = typeof obj.question === 'string' ? obj.question.trim() : '';
    const rawOpts = Array.isArray(obj.options) ? obj.options : [];
    const options = rawOpts
      .filter((o): o is string => typeof o === 'string')
      .map((o) => cleanOptionText(o))
      .filter((o) => o.length > 0 && o.length <= 220);
    if (q.length > 0 && options.length >= 2 && options.length <= 6) {
      valid.push({
        question: q,
        options,
        isMultiSelect: obj.isMultiSelect === true || obj.is_multi_select === true,
      });
    }
  }
  return valid;
}

/**
 * Strip ```ask_question ... ``` fenced JSON blocks so prose renders cleanly alongside the UI card.
 */
export function stripAskQuestionBlocks(markdown: string): string {
  if (!markdown) return markdown;
  return markdown
    .replace(ASK_QUESTION_FENCE_RE, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

/**
 * Extract structured interactive decision choices from either an explicit ```ask_question JSON fence
 * or a clear trailing question paragraph followed by 2–5 numbered/lettered choice items outside code fences.
 */
export function extractInteractiveQuestions(markdown: string): InteractiveQuestionBlock | null {
  const src = (markdown || '').trim();
  if (!src) return null;

  // 1. Explicit ```ask_question { "questions": [...] } ``` fence
  const fenceMatches = Array.from(src.matchAll(ASK_QUESTION_FENCE_RE));
  for (const match of fenceMatches) {
    try {
      const parsed = JSON.parse(match[1].trim()) as Record<string, unknown> | unknown[];
      const candidates = Array.isArray(parsed)
        ? parsed
        : parsed && typeof parsed === 'object'
          ? parsed.questions ?? (parsed.question && parsed.options ? [parsed] : [])
          : [];
      const validated = validateQuestionsArray(candidates);
      if (validated.length > 0) {
        return { questions: validated.slice(0, 4) };
      }
    } catch {
      // Ignore invalid JSON fences and fall through
    }
  }

  // 2. Fallback heuristic outside code fences: question line ending in `?` followed by 2-5 short choice lines
  const withoutCode = src.replace(ANY_CODE_FENCE_RE, '\n');
  const lines = withoutCode.split('\n').map((l) => l.trim());

  let lastQuestionIdx = -1;
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i];
    if (!line || line.length > 260) continue;
    if (line.endsWith('?') && !/^[-*]\s+/.test(line) && !/^(?:\d+[.)]|[A-Da-d][.)])\s+/.test(line)) {
      lastQuestionIdx = i;
      break;
    }
  }
  if (lastQuestionIdx === -1) return null;

  const collectedOptions: string[] = [];
  for (let i = lastQuestionIdx + 1; i < lines.length; i++) {
    const line = lines[i];
    if (!line) {
      if (collectedOptions.length >= 2) break;
      continue;
    }
    const choiceMatch =
      /^(?:(\d+)[.)]|([A-Da-d])[.)]|[-*]\s+\*{0,2}(?:\(Recommended\)|Option\s+[A-Da-d0-9]+))\s*([\s\S]+)$/i.exec(
        line
      );
    if (choiceMatch) {
      const text = cleanOptionText(
        choiceMatch[3] && line.startsWith('-')
          ? line.replace(/^[-*]\s+/, '')
          : choiceMatch[3] ?? ''
      );
      if (text.length >= 2 && text.length <= 160) {
        collectedOptions.push(text);
        continue;
      }
    }
    if (collectedOptions.length > 0) break;
  }

  if (collectedOptions.length < 2 || collectedOptions.length > 5) {
    return null;
  }

  // Sort (Recommended) first if present on any item while preserving order of others
  const questionText = lines[lastQuestionIdx].replace(/^\*\*|\*\*$/g, '').trim();
  if (!questionText) return null;

  return {
    questions: [
      {
        question: questionText,
        options: collectedOptions,
        isMultiSelect: /select all|choose (?:multiple|one or more)/i.test(questionText),
      },
    ],
  };
}

export function formatInteractiveAnswersPrompt(
  questions: readonly InteractiveQuestionItem[],
  selections: Readonly<Record<number, readonly string[]>>,
  customInputs: Readonly<Record<number, string>>
): string {
  const lines: string[] = [];
  questions.forEach((q, idx) => {
    const picked = [...(selections[idx] ?? [])];
    const custom = (customInputs[idx] ?? '').trim();
    if (custom) picked.push(custom);
    if (picked.length === 0) return;
    if (questions.length === 1) {
      lines.push(picked.join(', '));
    } else {
      lines.push(`- **${q.question}** ${picked.join(', ')}`);
    }
  });
  return lines.join('\n').trim();
}
