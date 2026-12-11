/**
 * Lightweight Structured Grammar Guide for Local `.uor-r4` Tool Calls
 *
 * Activates ONLY once the model emits `<tool_call>` so normal prose, code, and thinking blocks
 * remain 100% unconstrained. Inside `<tool_call>...</tool_call>`, steers candidate logits so
 * small 1.5B-4B models always emit valid JSON framing and valid enabled tool names on the first try.
 */

export interface ToolGrammarState {
  readonly active: boolean;
  readonly phase:
    | 'idle'
    | 'open_brace'
    | 'before_tool_name'
    | 'tool_name'
    | 'after_name'
    | 'arguments'
    | 'close_tag';
  readonly partialToolName: string;
  readonly partialCloseTag?: string;
  readonly braceDepth: number;
  readonly isBareJson?: boolean;
}

const OPEN_MARKER = '<tool_call>';
const CLOSE_MARKER = '</tool_call>';

const THOUGHT_TAG_PAIRS: ReadonlyArray<{ readonly open: string; readonly close: string }> = [
  { open: '<|channel>thought', close: '<channel|>' },
  { open: '<|thought|>', close: '<|/thought|>' },
  { open: '<|thought>', close: '<thought|>' },
  { open: '<think>', close: '</think>' },
  { open: '<thought>', close: '</thought>' },
];

/**
 * Removes completed reasoning blocks (`<|thought>...<thought|>`, `<|channel>thought...<channel|>`,
 * `<think>...</think>`, etc.) and reports whether `decodedText` is currently inside an unclosed
 * thought block. Prevents `<tool_call>` / `</tool_call>` mentioned during internal reasoning from
 * falsely activating tool grammar or halting generation mid-thought, and ensures multi-token
 * `<tool_call>` written right after `<thought|>` is inspected cleanly.
 */
export function extractVisiblePostThoughtText(decodedText: string): {
  readonly visibleText: string;
  readonly inOpenThought: boolean;
} {
  if (!decodedText) return { visibleText: '', inOpenThought: false };
  const lower = decodedText.toLowerCase();
  let cursor = 0;
  let visible = '';

  while (cursor < decodedText.length) {
    let bestIdx = -1;
    let bestPair: { readonly open: string; readonly close: string } | null = null;
    for (const pair of THOUGHT_TAG_PAIRS) {
      const idx = lower.indexOf(pair.open, cursor);
      if (idx >= 0 && (bestIdx < 0 || idx < bestIdx)) {
        bestIdx = idx;
        bestPair = pair;
      }
    }

    if (bestIdx < 0 || !bestPair) {
      visible += decodedText.slice(cursor);
      return { visibleText: visible, inOpenThought: false };
    }

    if (bestIdx > cursor) {
      visible += decodedText.slice(cursor, bestIdx);
    }

    const bodyStart = bestIdx + bestPair.open.length;
    const closeIdx = lower.indexOf(bestPair.close, bodyStart);
    if (closeIdx < 0) {
      return { visibleText: visible, inOpenThought: true };
    }
    cursor = closeIdx + bestPair.close.length;
  }

  return { visibleText: visible, inOpenThought: false };
}

const GEMMA_OPEN_MARKER = '<|tool_call>';
const GEMMA_CLOSE_MARKER = '<tool_call|>';

function endsWithPartialOpenToolTag(text: string): boolean {
  const lastLt = text.lastIndexOf('<');
  if (lastLt < 0) return false;
  const tail = text.slice(lastLt).toLowerCase();
  if (tail.length === 0) return false;
  return (
    (tail.length < OPEN_MARKER.length && OPEN_MARKER.startsWith(tail)) ||
    (tail.length < GEMMA_OPEN_MARKER.length && GEMMA_OPEN_MARKER.startsWith(tail))
  );
}

/**
 * Fast check used by speculative decoding to pause multi-token drafting right when a reply
 * begins emitting `<tool_call>` (even when split across multiple plain-text tokens after
 * `<|thought>...<thought|>`) or bare JSON tool call `{"name": ...}` so every tool-name
 * token runs through exact single-token grammar steering.
 */
export function isToolCallGrammarPrefix(decodedText: string): boolean {
  if (!decodedText) return false;
  const { visibleText, inOpenThought } = extractVisiblePostThoughtText(decodedText);
  if (inOpenThought) return false;

  if (visibleText.includes(OPEN_MARKER)) {
    return analyzeToolCallGrammarState(decodedText).active;
  }
  if (visibleText.includes(GEMMA_OPEN_MARKER)) {
    return visibleText.lastIndexOf(GEMMA_CLOSE_MARKER) < visibleText.lastIndexOf(GEMMA_OPEN_MARKER);
  }
  const trimmed = visibleText.trimStart();
  if (trimmed.length === 0) return false;
  if (endsWithPartialOpenToolTag(visibleText)) {
    return true;
  }
  if (
    trimmed.length <= 20 &&
    (OPEN_MARKER.startsWith(trimmed.toLowerCase()) ||
      GEMMA_OPEN_MARKER.startsWith(trimmed.toLowerCase()) ||
      trimmed.startsWith('{'))
  ) {
    return true;
  }
  if (trimmed.includes('{')) {
    return analyzeToolCallGrammarState(decodedText).active;
  }
  return false;
}

/**
 * Returns true once the model has completed either:
 *  - a standard `<tool_call>...</tool_call>` block (outside of `<|thought>...<thought|>`),
 *  - a Gemma-4 native `<|tool_call>call:...<tool_call|>` block, OR
 *  - a complete standalone bare JSON tool call (`{"name": "...", "arguments": {...}}`)
 * so `stopOnToolCallClose` stops immediately instead of letting small quantized models
 * hallucinate extra chained JSON objects or fake `<|tool_response>` turns.
 */
export function hasCompletedToolCallBlock(decodedText: string): boolean {
  if (!decodedText) return false;
  const { visibleText, inOpenThought } = extractVisiblePostThoughtText(decodedText);
  if (inOpenThought) return false;

  if (/<\/tool_call\s*>/i.test(visibleText)) return true;
  if (/<tool_call\|>/i.test(visibleText)) return true;

  const trimmed = visibleText.trimStart();
  const candidate = trimmed.replace(/^```(?:json|tool_call)?\s*\n?/i, '').trimStart();
  if (!/^\{\s*"(?:name|tool_name|tool)"\s*:\s*"[a-z0-9_.-]+"/i.test(candidate)) {
    return false;
  }
  if (!/"(?:arguments|args|parameters)"\s*:/i.test(candidate)) {
    return false;
  }

  let depth = 0;
  let inStr = false;
  let escaped = false;
  let sawOpen = false;
  for (let i = 0; i < candidate.length; i++) {
    const ch = candidate[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inStr) {
      if (ch === '\\') escaped = true;
      else if (ch === '"') inStr = false;
      continue;
    }
    if (ch === '"') {
      inStr = true;
    } else if (ch === '{') {
      depth++;
      sawOpen = true;
    } else if (ch === '}') {
      depth--;
      if (sawOpen && depth === 0) {
        return true;
      }
    }
  }
  return false;
}

function analyzeJsonToolBody(trimmed: string, isBareJson: boolean): ToolGrammarState {
  // Stage 1: right after `<tool_call>`, before `{`
  if (!trimmed.startsWith('{')) {
    return { active: true, phase: 'open_brace', partialToolName: '', braceDepth: 0, isBareJson };
  }

  // Stage 1b: right after `{"name":` before opening `"` — guards single-token ` "tool` BPE jumps
  if (/^\{\s*"name"\s*:\s*$/.test(trimmed)) {
    return {
      active: true,
      phase: 'before_tool_name',
      partialToolName: '',
      braceDepth: 1,
      isBareJson,
    };
  }

  // Check whether `"name":"<partial>` is currently being written
  const nameKeyMatch = /^\{\s*"name"\s*:\s*"([^"]*)$/.exec(trimmed);
  if (nameKeyMatch) {
    return {
      active: true,
      phase: 'tool_name',
      partialToolName: nameKeyMatch[1],
      braceDepth: 1,
      isBareJson,
    };
  }

  // Check if we're right after `{"name":"valid_tool"` waiting for `,"arguments":{`
  const afterNameMatch = /^\{\s*"name"\s*:\s*"[a-z0-9_]+"(\s*,?\s*)$/.exec(trimmed);
  if (afterNameMatch) {
    return { active: true, phase: 'after_name', partialToolName: '', braceDepth: 1, isBareJson };
  }

  // Track JSON brace depth (respecting string literals) and record closing `}` index
  let depth = 0;
  let inStr = false;
  let escaped = false;
  let sawOpenBrace = false;
  let closeBraceIdx = -1;
  for (let i = 0; i < trimmed.length; i++) {
    const ch = trimmed[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inStr) {
      if (ch === '\\') escaped = true;
      else if (ch === '"') inStr = false;
      continue;
    }
    if (ch === '"') {
      inStr = true;
    } else if (ch === '{') {
      depth++;
      sawOpenBrace = true;
    } else if (ch === '}') {
      depth--;
      if (sawOpenBrace && depth === 0 && closeBraceIdx < 0) {
        closeBraceIdx = i;
      }
    }
  }

  if (sawOpenBrace && depth <= 0 && !inStr) {
    if (isBareJson) {
      return { active: false, phase: 'idle', partialToolName: '', braceDepth: 0, isBareJson };
    }
    const afterBrace = closeBraceIdx >= 0 ? trimmed.slice(closeBraceIdx + 1).trimStart() : '';
    const partialCloseTag = CLOSE_MARKER.startsWith(afterBrace.toLowerCase()) ? afterBrace : '';
    return {
      active: true,
      phase: 'close_tag',
      partialToolName: '',
      partialCloseTag,
      braceDepth: 0,
      isBareJson,
    };
  }

  return {
    active: true,
    phase: 'arguments',
    partialToolName: '',
    braceDepth: Math.max(1, depth),
    isBareJson,
  };
}

/**
 * Inspect the decoded output generated so far and determine whether the model is currently
 * inside an open `<tool_call>...</tool_call>` block (or a bare JSON `{"name": ...}` tool call)
 * outside of `<|thought>...<thought|>`, and what grammatical phase comes next.
 */
export function analyzeToolCallGrammarState(decodedText: string): ToolGrammarState {
  const { visibleText, inOpenThought } = extractVisiblePostThoughtText(decodedText);
  if (inOpenThought) {
    return { active: false, phase: 'idle', partialToolName: '', braceDepth: 0 };
  }

  const lastOpen = visibleText.lastIndexOf(OPEN_MARKER);
  if (lastOpen >= 0) {
    const lastClose = visibleText.lastIndexOf(CLOSE_MARKER);
    if (lastClose > lastOpen) {
      return { active: false, phase: 'idle', partialToolName: '', braceDepth: 0 };
    }
    const inner = visibleText.slice(lastOpen + OPEN_MARKER.length);
    return analyzeJsonToolBody(inner.trimStart(), false);
  }

  // Also detect bare JSON tool call emitted without `<tool_call>` wrapper: `{"name": ...`
  const trimmed = visibleText.trimStart();
  const bareCandidate = trimmed.replace(/^```(?:json|tool_call)?\s*\n?/i, '').trimStart();
  if (/^\{\s*"name"\s*:/.test(bareCandidate)) {
    return analyzeJsonToolBody(bareCandidate, true);
  }

  return { active: false, phase: 'idle', partialToolName: '', braceDepth: 0 };
}

/**
 * Apply structured grammar biasing/masking to a candidate list (`ids` + `logits` in-place)
 * when the model is inside an active `<tool_call>` or bare JSON tool call block.
 *
 * Designed to run over compact Top-K candidates (length 64) in <0.02 ms per token, or over
 * full-row logits by passing the top candidates. Never throws or leaves all logits at -Infinity.
 */
export function applyToolCallGrammarBiasToCandidates(params: {
  readonly state: ToolGrammarState;
  readonly candidateIds: ArrayLike<number>;
  readonly candidateLogits: Float32Array;
  readonly count: number;
  readonly decodeTokenPiece: (tokenId: number) => string;
  readonly allowedToolNames: readonly string[];
}): boolean {
  const { state, candidateIds, candidateLogits, count, decodeTokenPiece, allowedToolNames } = params;
  if (!state.active || count <= 0 || allowedToolNames.length === 0) return false;

  if (state.phase === 'open_brace') {
    let anyBoosted = false;
    for (let i = 0; i < count; i++) {
      const piece = decodeTokenPiece(candidateIds[i]);
      const p = piece.trimStart();
      if (p.startsWith('{') || p === '{"name":' || p === '{"name":"') {
        candidateLogits[i] += 6.0;
        anyBoosted = true;
      } else if (p.length > 0 && !/^\s*$/.test(piece)) {
        candidateLogits[i] -= 4.0;
      }
    }
    return anyBoosted;
  }

  if (state.phase === 'before_tool_name') {
    let anyValid = false;
    const validFlags = new Uint8Array(count);

    for (let i = 0; i < count; i++) {
      const piece = decodeTokenPiece(candidateIds[i]);
      if (!piece) continue;
      if (/^\s+$/.test(piece)) {
        validFlags[i] = 1;
        anyValid = true;
        continue;
      }
      const trimmedPiece = piece.trimStart();
      if (!trimmedPiece.startsWith('"')) continue;
      const afterOpen = trimmedPiece.slice(1);
      if (afterOpen.length === 0) {
        validFlags[i] = 1;
        anyValid = true;
        continue;
      }
      const closeQuoteIdx = afterOpen.indexOf('"');
      const namePart = closeQuoteIdx >= 0 ? afterOpen.slice(0, closeQuoteIdx) : afterOpen;
      const valid =
        closeQuoteIdx >= 0
          ? allowedToolNames.includes(namePart)
          : allowedToolNames.some((t) => t.startsWith(namePart));
      if (valid) {
        validFlags[i] = 1;
        anyValid = true;
      }
    }

    if (anyValid) {
      for (let i = 0; i < count; i++) {
        if (validFlags[i] === 1) {
          candidateLogits[i] += 6.0;
        } else {
          candidateLogits[i] = -1e9;
        }
      }
      return true;
    }
    return false;
  }

  if (state.phase === 'tool_name') {
    const prefix = state.partialToolName;
    const matchingTools = allowedToolNames.filter((t) => t.startsWith(prefix));
    if (matchingTools.length === 0) return false;

    const exactMatch = matchingTools.includes(prefix);
    let anyValid = false;
    const validFlags = new Uint8Array(count);

    for (let i = 0; i < count; i++) {
      const piece = decodeTokenPiece(candidateIds[i]);
      if (!piece) continue;

      // If prefix already matches a complete tool name, allow closing quote (`"` or `","` etc.)
      if (exactMatch && piece.startsWith('"')) {
        validFlags[i] = 1;
        anyValid = true;
        continue;
      }

      // Check if appending `piece` stays a prefix of any allowed tool name (or closes one cleanly)
      const quoteIdx = piece.indexOf('"');
      const namePart = quoteIdx >= 0 ? piece.slice(0, quoteIdx) : piece;
      const combined = prefix + namePart;

      const valid =
        quoteIdx >= 0
          ? matchingTools.includes(combined)
          : matchingTools.some((t) => t.startsWith(combined));
      if (valid) {
        validFlags[i] = 1;
        anyValid = true;
      }
    }

    if (anyValid) {
      for (let i = 0; i < count; i++) {
        if (validFlags[i] === 1) {
          candidateLogits[i] += 6.0;
        } else {
          // Hard grammar mask: prevents quantized 1.5B models from emitting misspelled or disabled tool names
          candidateLogits[i] = -1e9;
        }
      }
      return true;
    }
    return false;
  }

  if (state.phase === 'after_name') {
    let anyBoosted = false;
    for (let i = 0; i < count; i++) {
      const piece = decodeTokenPiece(candidateIds[i]).trimStart();
      if (
        piece.startsWith(',') ||
        piece.startsWith('"arguments') ||
        piece.startsWith('arguments')
      ) {
        candidateLogits[i] += 4.5;
        anyBoosted = true;
      }
    }
    return anyBoosted;
  }

  if (state.phase === 'close_tag') {
    const partial = (state.partialCloseTag ?? '').toLowerCase();
    const remaining = CLOSE_MARKER.slice(partial.length);
    let anyBoosted = false;
    for (let i = 0; i < count; i++) {
      const rawPiece = decodeTokenPiece(candidateIds[i]);
      const piece = partial.length === 0 ? rawPiece.trimStart() : rawPiece;
      const lowerPiece = piece.toLowerCase();
      if (partial.length === 0 && rawPiece === '\n') {
        candidateLogits[i] += 5.0;
        anyBoosted = true;
      } else if (
        lowerPiece.length > 0 &&
        (remaining.startsWith(lowerPiece) || lowerPiece.startsWith(remaining))
      ) {
        candidateLogits[i] += 6.5;
        anyBoosted = true;
      }
    }
    return anyBoosted;
  }

  return false;
}
