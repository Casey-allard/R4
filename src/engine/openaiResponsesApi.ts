export type NormalizedTurnRole = 'system' | 'user' | 'assistant';

export interface NormalizedChatTurn {
  role: NormalizedTurnRole;
  content: string;
}

export interface NormalizedInferenceRequest {
  requestedModel: string;
  turns: NormalizedChatTurn[];
  lastUserPrompt: string;
  maxTokens: number;
  wantStream: boolean;
}

export type NormalizationResult =
  | { ok: true; value: NormalizedInferenceRequest }
  | { ok: false; error: string };

export interface UorAuditMetadata {
  trace_id: string;
  root_kappa: string;
  duration_us: number;
  cl06_frame: number;
  radial_shell: number;
  zero_floats: true;
  zero_matmul: true;
  zero_softmax: true;
}

export interface ResponsesApiUsage {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
}

export interface ResponsesApiMessageItem {
  id: string;
  type: 'message';
  status: 'in_progress' | 'completed';
  role: 'assistant';
  content: Array<{
    type: 'output_text';
    text: string;
    annotations: unknown[];
  }>;
}

export interface ResponsesApiPayload {
  id: string;
  object: 'response';
  created_at: number;
  status: 'in_progress' | 'completed';
  error: null;
  incomplete_details: null;
  model: string;
  output: ResponsesApiMessageItem[];
  output_text: string;
  usage: ResponsesApiUsage | null;
  uor_audit?: UorAuditMetadata;
}

const MAX_TURNS = 64;
const MAX_CONTENT_CHARS = 16000;
const MAX_MODEL_CHARS = 120;
const MIN_MAX_TOKENS = 16;
const MAX_MAX_TOKENS = 1024;
const DEFAULT_MAX_TOKENS = 256;

/**
 * Extracts plain text from either a string or an OpenAI content-parts array
 * (e.g. [{ type: 'input_text' | 'text' | 'output_text', text: '...' }]).
 * Returns null if the shape is invalid or unsupported.
 */
export function extractTextFromContent(content: unknown): string | null {
  if (typeof content === 'string') {
    return content;
  }
  if (!Array.isArray(content) || content.length > 128) {
    return null;
  }
  const parts: string[] = [];
  for (const part of content) {
    if (typeof part === 'string') {
      parts.push(part);
      continue;
    }
    if (!part || typeof part !== 'object') {
      return null;
    }
    const p = part as Record<string, unknown>;
    if (typeof p.text === 'string') {
      parts.push(p.text);
    } else if (typeof p.input_text === 'string') {
      parts.push(p.input_text);
    } else if (typeof p.content === 'string') {
      parts.push(p.content);
    } else if (p.type === 'input_image' || p.type === 'image_url') {
      // Ignore non-text attachments gracefully rather than failing text harnesses
      continue;
    } else {
      return null;
    }
  }
  return parts.join('\n');
}

function normalizeRole(rawRole: unknown): NormalizedTurnRole | null {
  if (rawRole === 'system' || rawRole === 'developer') return 'system';
  if (rawRole === 'user' || rawRole === 'tool') return 'user';
  if (rawRole === 'assistant') return 'assistant';
  return null;
}

function clampMaxTokens(raw: unknown): number {
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    return Math.max(MIN_MAX_TOKENS, Math.min(MAX_MAX_TOKENS, Math.floor(raw)));
  }
  return DEFAULT_MAX_TOKENS;
}

function cleanRequestedModel(raw: unknown): string {
  if (typeof raw === 'string' && raw.trim().length > 0) {
    return raw.trim().slice(0, MAX_MODEL_CHARS);
  }
  return '';
}

/**
 * Validates and normalizes an OpenAI Chat Completions payload (`POST /api/v1/chat/completions`).
 * Supports modern `role: "developer"`, `role: "tool"`, `max_completion_tokens`, and array `content` parts.
 */
export function normalizeChatCompletionsRequest(body: unknown): NormalizationResult {
  if (!body || typeof body !== 'object') {
    return { ok: false, error: 'Request body must be a JSON object.' };
  }
  const payload = body as Record<string, unknown>;
  const messages = payload.messages;

  if (!Array.isArray(messages) || messages.length === 0 || messages.length > MAX_TURNS) {
    return {
      ok: false,
      error: `messages must be a non-empty array of up to ${MAX_TURNS} chat turns.`,
    };
  }

  const turns: NormalizedChatTurn[] = [];
  let lastUserPrompt = '';

  for (const item of messages) {
    if (!item || typeof item !== 'object') {
      return { ok: false, error: 'Each message must be an object with role and content.' };
    }
    const m = item as Record<string, unknown>;
    const role = normalizeRole(m.role);
    if (!role) {
      return {
        ok: false,
        error: 'Message role must be system, developer, user, assistant, or tool.',
      };
    }

    const extracted = extractTextFromContent(m.content);
    if (extracted === null || extracted.length > MAX_CONTENT_CHARS) {
      return {
        ok: false,
        error: `Message content must be a string or text-parts array <= ${MAX_CONTENT_CHARS.toLocaleString()} characters.`,
      };
    }

    turns.push({ role, content: extracted });
    if (role === 'user' && extracted.trim().length > 0) {
      lastUserPrompt = extracted.trim();
    }
  }

  if (!lastUserPrompt) {
    return {
      ok: false,
      error: 'At least one user message with non-empty content is required.',
    };
  }

  const maxTokens = clampMaxTokens(
    payload.max_completion_tokens ?? payload.max_tokens ?? payload.max_output_tokens
  );

  return {
    ok: true,
    value: {
      requestedModel: cleanRequestedModel(payload.model),
      turns,
      lastUserPrompt,
      maxTokens,
      wantStream: payload.stream === true,
    },
  };
}

/**
 * Validates and normalizes an OpenAI Responses API payload (`POST /api/v1/responses`).
 * Supports:
 *  - `input` as a plain string
 *  - `input` as an array of message items (`{ type?: 'message', role, content: string | parts[] }`)
 *  - `input` containing `function_call_output` items (`{ type: 'function_call_output', call_id, output }`)
 *  - `instructions` top-level system prompt
 *  - `max_output_tokens` / `max_tokens`
 */
export function normalizeResponsesApiRequest(body: unknown): NormalizationResult {
  if (!body || typeof body !== 'object') {
    return { ok: false, error: 'Request body must be a JSON object.' };
  }
  const payload = body as Record<string, unknown>;
  const turns: NormalizedChatTurn[] = [];

  if (typeof payload.instructions === 'string' && payload.instructions.trim().length > 0) {
    if (payload.instructions.length > MAX_CONTENT_CHARS) {
      return {
        ok: false,
        error: `instructions must be <= ${MAX_CONTENT_CHARS.toLocaleString()} characters.`,
      };
    }
    turns.push({ role: 'system', content: payload.instructions.trim() });
  }

  const input = payload.input;
  let lastUserPrompt = '';

  if (typeof input === 'string') {
    if (input.length > MAX_CONTENT_CHARS) {
      return {
        ok: false,
        error: `input must be <= ${MAX_CONTENT_CHARS.toLocaleString()} characters.`,
      };
    }
    const trimmed = input.trim();
    if (!trimmed) {
      return { ok: false, error: 'input must be a non-empty string or array of input items.' };
    }
    turns.push({ role: 'user', content: input });
    lastUserPrompt = trimmed;
  } else if (Array.isArray(input)) {
    if (input.length === 0 || input.length > MAX_TURNS) {
      return {
        ok: false,
        error: `input array must contain between 1 and ${MAX_TURNS} items.`,
      };
    }

    for (const rawItem of input) {
      if (typeof rawItem === 'string') {
        if (rawItem.length > MAX_CONTENT_CHARS) {
          return {
            ok: false,
            error: `input item must be <= ${MAX_CONTENT_CHARS.toLocaleString()} characters.`,
          };
        }
        turns.push({ role: 'user', content: rawItem });
        if (rawItem.trim()) lastUserPrompt = rawItem.trim();
        continue;
      }

      if (!rawItem || typeof rawItem !== 'object') {
        return { ok: false, error: 'Each input item must be an object or string.' };
      }

      const item = rawItem as Record<string, unknown>;

      // Handle OpenAI Responses API function_call_output items
      if (item.type === 'function_call_output') {
        const outputText =
          typeof item.output === 'string'
            ? item.output
            : item.output != null
              ? JSON.stringify(item.output)
              : '';
        if (outputText.length > MAX_CONTENT_CHARS) {
          return {
            ok: false,
            error: `function_call_output exceeds ${MAX_CONTENT_CHARS.toLocaleString()} characters.`,
          };
        }
        const callId = typeof item.call_id === 'string' ? item.call_id.slice(0, 80) : 'tool';
        const formatted = `[tool_result:${callId}] ${outputText}`;
        turns.push({ role: 'user', content: formatted });
        if (outputText.trim()) lastUserPrompt = formatted.trim();
        continue;
      }

      // Skip reasoning or function_call echo items that carry no user text
      if (item.type === 'reasoning' || item.type === 'function_call') {
        continue;
      }

      const role = normalizeRole(item.role ?? 'user');
      if (!role) {
        return {
          ok: false,
          error: 'Input item role must be system, developer, user, assistant, or tool.',
        };
      }

      const extracted = extractTextFromContent(item.content ?? item.text);
      if (extracted === null || extracted.length > MAX_CONTENT_CHARS) {
        return {
          ok: false,
          error: `Input item content must be a string or text-parts array <= ${MAX_CONTENT_CHARS.toLocaleString()} characters.`,
        };
      }

      turns.push({ role, content: extracted });
      if (role === 'user' && extracted.trim().length > 0) {
        lastUserPrompt = extracted.trim();
      }
    }
  } else {
    return {
      ok: false,
      error: 'input is required and must be a string or an array of input items.',
    };
  }

  if (turns.length > MAX_TURNS + 1) {
    return { ok: false, error: `Request exceeds maximum of ${MAX_TURNS} turns.` };
  }

  // Fallback if caller sent only instructions/system or assistant history without an explicit user turn
  if (!lastUserPrompt) {
    const fallbackTurn = [...turns].reverse().find((t) => t.content.trim().length > 0);
    if (!fallbackTurn) {
      return { ok: false, error: 'At least one non-empty prompt is required in input.' };
    }
    lastUserPrompt = fallbackTurn.content.trim();
  }

  const maxTokens = clampMaxTokens(
    payload.max_output_tokens ?? payload.max_tokens ?? payload.max_completion_tokens
  );

  return {
    ok: true,
    value: {
      requestedModel: cleanRequestedModel(payload.model),
      turns,
      lastUserPrompt,
      maxTokens,
      wantStream: payload.stream === true,
    },
  };
}

/**
 * Decides whether an incoming external API call should be dispatched to the live
 * browser-loaded .uor-r4 model bridge (e.g. Qwen2.5-1.5B or Gemma-4 E4B).
 * External harnesses often pass short slugs or provider-prefixed names like
 * `Qwen2.5-1.5B-Instruct` or `uor-r4/Qwen2.5-1.5B-Instruct`; route to the live
 * browser model whenever connected unless the caller explicitly pinned
 * `uor-r4-hopf-local`.
 */
export function shouldRouteToBrowserBridge(
  activeBridgeModelId: string | null | undefined,
  requestedModel: string
): boolean {
  if (!activeBridgeModelId) return false;
  const normalized = requestedModel.trim().toLowerCase();
  if (
    normalized === 'uor-r4-hopf-local' ||
    normalized.endsWith('/uor-r4-hopf-local')
  ) {
    return false;
  }
  return true;
}

export function buildResponsesApiPayload(params: {
  responseId: string;
  messageId: string;
  createdAt: number;
  model: string;
  status: 'in_progress' | 'completed';
  text: string;
  usage: ResponsesApiUsage | null;
  uorAudit?: UorAuditMetadata;
}): ResponsesApiPayload {
  const outputItem: ResponsesApiMessageItem = {
    id: params.messageId,
    type: 'message',
    status: params.status,
    role: 'assistant',
    content: [
      {
        type: 'output_text',
        text: params.text,
        annotations: [],
      },
    ],
  };

  const payload: ResponsesApiPayload = {
    id: params.responseId,
    object: 'response',
    created_at: params.createdAt,
    status: params.status,
    error: null,
    incomplete_details: null,
    model: params.model,
    output: params.status === 'in_progress' && params.text === '' ? [] : [outputItem],
    output_text: params.text,
    usage: params.usage,
  };

  if (params.uorAudit) {
    payload.uor_audit = params.uorAudit;
  }
  return payload;
}

export function formatResponsesSseEvent(
  eventType: string,
  data: Record<string, unknown>
): string {
  return `event: ${eventType}\ndata: ${JSON.stringify({ type: eventType, ...data })}\n\n`;
}

export interface ResponsesStreamFrames {
  prelude: string[];
  formatDelta: (delta: string) => string;
  formatDone: (params: {
    fullText: string;
    usage: ResponsesApiUsage;
    uorAudit: UorAuditMetadata;
  }) => string[];
}

/**
 * Generates the exact OpenAI Responses API SSE event lifecycle:
 * response.created -> response.in_progress -> response.output_item.added
 * -> response.content_part.added -> response.output_text.delta*
 * -> response.output_text.done -> response.content_part.done
 * -> response.output_item.done -> response.completed
 */
export function createResponsesStreamFormatter(params: {
  responseId: string;
  messageId: string;
  createdAt: number;
  model: string;
}): ResponsesStreamFrames {
  let sequenceNumber = 0;
  const nextSeq = () => sequenceNumber++;

  const initialResponse = buildResponsesApiPayload({
    responseId: params.responseId,
    messageId: params.messageId,
    createdAt: params.createdAt,
    model: params.model,
    status: 'in_progress',
    text: '',
    usage: null,
  });

  const inProgressItem: ResponsesApiMessageItem = {
    id: params.messageId,
    type: 'message',
    status: 'in_progress',
    role: 'assistant',
    content: [],
  };

  const prelude = [
    formatResponsesSseEvent('response.created', {
      sequence_number: nextSeq(),
      response: initialResponse,
    }),
    formatResponsesSseEvent('response.in_progress', {
      sequence_number: nextSeq(),
      response: initialResponse,
    }),
    formatResponsesSseEvent('response.output_item.added', {
      sequence_number: nextSeq(),
      output_index: 0,
      item: inProgressItem,
    }),
    formatResponsesSseEvent('response.content_part.added', {
      sequence_number: nextSeq(),
      item_id: params.messageId,
      output_index: 0,
      content_index: 0,
      part: {
        type: 'output_text',
        text: '',
        annotations: [],
      },
    }),
  ];

  const formatDelta = (delta: string): string =>
    formatResponsesSseEvent('response.output_text.delta', {
      sequence_number: nextSeq(),
      item_id: params.messageId,
      output_index: 0,
      content_index: 0,
      delta,
    });

  const formatDone = (doneParams: {
    fullText: string;
    usage: ResponsesApiUsage;
    uorAudit: UorAuditMetadata;
  }): string[] => {
    const completedResponse = buildResponsesApiPayload({
      responseId: params.responseId,
      messageId: params.messageId,
      createdAt: params.createdAt,
      model: params.model,
      status: 'completed',
      text: doneParams.fullText,
      usage: doneParams.usage,
      uorAudit: doneParams.uorAudit,
    });

    return [
      formatResponsesSseEvent('response.output_text.done', {
        sequence_number: nextSeq(),
        item_id: params.messageId,
        output_index: 0,
        content_index: 0,
        text: doneParams.fullText,
      }),
      formatResponsesSseEvent('response.content_part.done', {
        sequence_number: nextSeq(),
        item_id: params.messageId,
        output_index: 0,
        content_index: 0,
        part: {
          type: 'output_text',
          text: doneParams.fullText,
          annotations: [],
        },
      }),
      formatResponsesSseEvent('response.output_item.done', {
        sequence_number: nextSeq(),
        output_index: 0,
        item: completedResponse.output[0],
      }),
      formatResponsesSseEvent('response.completed', {
        sequence_number: nextSeq(),
        response: completedResponse,
      }),
    ];
  };

  return { prelude, formatDelta, formatDone };
}
