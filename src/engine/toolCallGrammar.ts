/**
 * Lightweight Structured Grammar Guide for Local `.uor-r4` Tool Calls
 *
 * Activates ONLY once the model emits `<tool_call>` so normal prose, code, and thinking blocks
 * remain 100% unconstrained. Inside `<tool_call>...</tool_call>`, steers candidate logits so
 * small 1.5B-4B models always emit valid JSON framing and valid enabled tool names on the first try.
 */

export interface ToolGrammarState {
  readonly active: boolean;
  readonly phase: 'idle' | 'open_brace' | 'tool_name' | 'after_name' | 'arguments' | 'close_tag';
  readonly partialToolName: string;
  readonly braceDepth: number;
}

const OPEN_MARKER = '<tool_call>';
const CLOSE_MARKER = '</tool_call>';

/**
 * Inspect the decoded output generated so far and determine whether the model is currently
 * inside an open `<tool_call>...</tool_call>` block and what grammatical phase comes next.
 */
export function analyzeToolCallGrammarState(decodedText: string): ToolGrammarState {
  const lastOpen = decodedText.lastIndexOf(OPEN_MARKER);
  if (lastOpen < 0) {
    return { active: false, phase: 'idle', partialToolName: '', braceDepth: 0 };
  }
  const lastClose = decodedText.lastIndexOf(CLOSE_MARKER);
  if (lastClose > lastOpen) {
    return { active: false, phase: 'idle', partialToolName: '', braceDepth: 0 };
  }

  const inner = decodedText.slice(lastOpen + OPEN_MARKER.length);
  const trimmed = inner.trimStart();

  // Stage 1: right after `<tool_call>`, before `{"name":"` is complete
  if (!trimmed.startsWith('{')) {
    return { active: true, phase: 'open_brace', partialToolName: '', braceDepth: 0 };
  }

  // Check whether `"name":"<partial>` is currently being written
  const nameKeyMatch = /^\{\s*"name"\s*:\s*"([^"]*)$/.exec(trimmed);
  if (nameKeyMatch) {
    return {
      active: true,
      phase: 'tool_name',
      partialToolName: nameKeyMatch[1],
      braceDepth: 1,
    };
  }

  // Check if we're right after `{"name":"valid_tool"` waiting for `,"arguments":{`
  const afterNameMatch = /^\{\s*"name"\s*:\s*"[a-z0-9_]+"(\s*,?\s*)$/.exec(trimmed);
  if (afterNameMatch) {
    return { active: true, phase: 'after_name', partialToolName: '', braceDepth: 1 };
  }

  // Track JSON brace depth (respecting string literals)
  let depth = 0;
  let inStr = false;
  let escaped = false;
  let sawOpenBrace = false;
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
    }
  }

  if (sawOpenBrace && depth <= 0 && !inStr) {
    return { active: true, phase: 'close_tag', partialToolName: '', braceDepth: 0 };
  }

  return { active: true, phase: 'arguments', partialToolName: '', braceDepth: Math.max(1, depth) };
}

/**
 * Apply structured grammar biasing/masking to a candidate list (`ids` + `logits` in-place)
 * when the model is inside an active `<tool_call>` block.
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
          candidateLogits[i] += 5.5;
        } else {
          candidateLogits[i] -= 10.0;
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
    let anyBoosted = false;
    for (let i = 0; i < count; i++) {
      const piece = decodeTokenPiece(candidateIds[i]).trimStart();
      if (
        piece.startsWith('</tool_call') ||
        piece.startsWith('</') ||
        piece === '<' ||
        piece === '\n'
      ) {
        candidateLogits[i] += 6.5;
        anyBoosted = true;
      }
    }
    return anyBoosted;
  }

  return false;
}
