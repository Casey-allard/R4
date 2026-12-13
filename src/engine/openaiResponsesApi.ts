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
  trained?: boolean;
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

const MAX_TURNS = 256;
const MAX_FORWARD_TURNS = 12;
const MAX_INPUT_CHARS = 512000;
const SYSTEM_TURN_CHARS = 2000;
const USER_TURN_CHARS = 4000;
const MAX_CONTENT_PARTS = 512;
const MAX_MODEL_CHARS = 120;
const MIN_MAX_TOKENS = 16;
const MAX_MAX_TOKENS = 1024;
const DEFAULT_MAX_TOKENS = 256;

function clipForLocalModel(text: string, maxChars = USER_TURN_CHARS): string {
  if (text.length <= maxChars) return text;
  const head = Math.floor(maxChars * 0.65);
  const tail = Math.max(64, maxChars - head - 36);
  return `${text.slice(0, head)}\n...[truncated ${text.length - maxChars} chars]...\n${text.slice(text.length - tail)}`;
}

function clipTurnForRole(role: NormalizedTurnRole, text: string): string {
  return clipForLocalModel(text, role === 'system' ? SYSTEM_TURN_CHARS : USER_TURN_CHARS);
}

function capForwardedTurns(turns: NormalizedChatTurn[]): NormalizedChatTurn[] {
  if (turns.length <= MAX_FORWARD_TURNS) return turns;
  const firstSystem = turns[0]?.role === 'system' ? [turns[0]] : [];
  const remainingBudget = MAX_FORWARD_TURNS - firstSystem.length;
  return [...firstSystem, ...turns.slice(-remainingBudget)];
}

/**
 * Extracts plain text from a string, null/undefined, single content object, or
 * OpenAI content-parts array (e.g. [{ type: 'input_text' | 'text' | 'output_text', text: '...' }]).
 * Gracefully ignores non-text attachments (images, files, tool blocks) instead of rejecting
 * valid agent-harness payloads.
 */
export function extractTextFromContent(content: unknown): string | null {
  if (content === null || content === undefined) {
    return '';
  }
  if (typeof content === 'string') {
    return content;
  }
  if (!Array.isArray(content)) {
    if (typeof content === 'object') {
      const obj = content as Record<string, unknown>;
      if (typeof obj.text === 'string') return obj.text;
      if (typeof obj.input_text === 'string') return obj.input_text;
      if (typeof obj.output_text === 'string') return obj.output_text;
      if (typeof obj.refusal === 'string') return obj.refusal;
      if (typeof obj.content === 'string') return obj.content;
      return '';
    }
    return null;
  }
  if (content.length > MAX_CONTENT_PARTS) {
    return null;
  }
  const parts: string[] = [];
  for (const part of content) {
    if (part === null || part === undefined) {
      continue;
    }
    if (typeof part === 'string') {
      parts.push(part);
      continue;
    }
    if (typeof part !== 'object') {
      return null;
    }
    const p = part as Record<string, unknown>;
    if (typeof p.text === 'string') {
      parts.push(p.text);
    } else if (typeof p.input_text === 'string') {
      parts.push(p.input_text);
    } else if (typeof p.output_text === 'string') {
      parts.push(p.output_text);
    } else if (typeof p.refusal === 'string') {
      parts.push(p.refusal);
    } else if (typeof p.summary === 'string') {
      parts.push(p.summary);
    } else if (typeof p.content === 'string') {
      parts.push(p.content);
    } else {
      // Gracefully skip non-text attachment parts (input_image, input_file, audio, tool metadata, etc.)
      continue;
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

const IGNORED_RESPONSE_ITEM_TYPES = new Set([
  'reasoning',
  'function_call',
  'custom_tool_call',
  'computer_call',
  'web_search_call',
  'file_search_call',
  'code_interpreter_call',
  'local_shell_call',
  'shell_call',
  'mcp_call',
  'mcp_list_tools',
  'mcp_approval_request',
  'mcp_approval_response',
  'item_reference',
]);

const TOOL_OUTPUT_ITEM_TYPES = new Set([
  'function_call_output',
  'custom_tool_call_output',
  'local_shell_call_output',
  'shell_call_output',
  'computer_call_output',
  'mcp_call_output',
]);

/**
 * Validates and normalizes an OpenAI Chat Completions payload (`POST /api/v1/chat/completions`).
 * Supports modern `role: "developer"`, `role: "tool"`, `content: null` tool-call turns,
 * large harness system prompts, `max_completion_tokens`, and array `content` parts.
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
    if (extracted === null || extracted.length > MAX_INPUT_CHARS) {
      return {
        ok: false,
        error: `Message content must be a string or text-parts array <= ${MAX_INPUT_CHARS.toLocaleString()} characters.`,
      };
    }

    const clipped = clipTurnForRole(role, extracted);
    if (clipped.trim().length > 0) {
      turns.push({ role, content: clipped });
    }
    if (role === 'user' && clipped.trim().length > 0) {
      lastUserPrompt = clipped.trim();
    }
  }

  if (!lastUserPrompt) {
    const fallbackTurn = [...turns].reverse().find((t) => t.content.trim().length > 0);
    if (!fallbackTurn) {
      return {
        ok: false,
        error: 'At least one user message with non-empty content is required.',
      };
    }
    lastUserPrompt = fallbackTurn.content.trim();
  }

  const maxTokens = clampMaxTokens(
    payload.max_completion_tokens ?? payload.max_tokens ?? payload.max_output_tokens
  );

  return {
    ok: true,
    value: {
      requestedModel: cleanRequestedModel(payload.model),
      turns: capForwardedTurns(turns),
      lastUserPrompt,
      maxTokens,
      wantStream: payload.stream === true,
    },
  };
}

/**
 * Validates and normalizes an OpenAI Responses API payload (`POST /api/v1/responses`).
 * Supports:
 *  - `input` as a plain string or array of message/tool/text items
 *  - Large harness `instructions` / `developer` prompts (gracefully clipped for local context)
 *  - `function_call_output` / `custom_tool_call_output` / `shell_call_output` items
 *  - `reasoning` / `function_call` / `item_reference` echo items (skipped cleanly)
 *  - `max_output_tokens` / `max_tokens`
 */
export function normalizeResponsesApiRequest(body: unknown): NormalizationResult {
  if (!body || typeof body !== 'object') {
    return { ok: false, error: 'Request body must be a JSON object.' };
  }
  const payload = body as Record<string, unknown>;
  const turns: NormalizedChatTurn[] = [];

  if (payload.instructions !== undefined && payload.instructions !== null) {
    const instrText = extractTextFromContent(payload.instructions);
    if (instrText === null || instrText.length > MAX_INPUT_CHARS) {
      return {
        ok: false,
        error: `instructions must be a string <= ${MAX_INPUT_CHARS.toLocaleString()} characters.`,
      };
    }
    if (instrText.trim().length > 0) {
      turns.push({ role: 'system', content: clipTurnForRole('system', instrText.trim()) });
    }
  }

  const input = payload.input;
  let lastUserPrompt = '';

  if (typeof input === 'string') {
    if (input.length > MAX_INPUT_CHARS) {
      return {
        ok: false,
        error: `input must be <= ${MAX_INPUT_CHARS.toLocaleString()} characters.`,
      };
    }
    const trimmed = input.trim();
    if (!trimmed) {
      return { ok: false, error: 'input must be a non-empty string or array of input items.' };
    }
    const clipped = clipForLocalModel(input);
    turns.push({ role: 'user', content: clipped });
    lastUserPrompt = clipped.trim();
  } else if (Array.isArray(input)) {
    if (input.length === 0 || input.length > MAX_TURNS) {
      return {
        ok: false,
        error: `input array must contain between 1 and ${MAX_TURNS} items.`,
      };
    }

    for (const rawItem of input) {
      if (typeof rawItem === 'string') {
        if (rawItem.length > MAX_INPUT_CHARS) {
          return {
            ok: false,
            error: `input item must be <= ${MAX_INPUT_CHARS.toLocaleString()} characters.`,
          };
        }
        const clipped = clipForLocalModel(rawItem);
        if (clipped.trim()) {
          turns.push({ role: 'user', content: clipped });
          lastUserPrompt = clipped.trim();
        }
        continue;
      }

      if (!rawItem || typeof rawItem !== 'object') {
        return { ok: false, error: 'Each input item must be an object or string.' };
      }

      const item = rawItem as Record<string, unknown>;
      const itemType = typeof item.type === 'string' ? item.type : '';

      // Handle OpenAI Responses API tool/function output items
      if (TOOL_OUTPUT_ITEM_TYPES.has(itemType)) {
        const outputText =
          typeof item.output === 'string'
            ? item.output
            : item.output != null
              ? JSON.stringify(item.output)
              : '';
        if (outputText.length > MAX_INPUT_CHARS) {
          return {
            ok: false,
            error: `${itemType} exceeds ${MAX_INPUT_CHARS.toLocaleString()} characters.`,
          };
        }
        const callId = typeof item.call_id === 'string' ? item.call_id.slice(0, 80) : 'tool';
        const formatted = clipForLocalModel(`[tool_result:${callId}] ${outputText}`);
        turns.push({ role: 'user', content: formatted });
        if (outputText.trim()) lastUserPrompt = formatted.trim();
        continue;
      }

      // Skip reasoning, tool-call echoes, and item references that carry no user text
      if (IGNORED_RESPONSE_ITEM_TYPES.has(itemType)) {
        continue;
      }

      const role = normalizeRole(item.role ?? 'user');
      if (!role) {
        return {
          ok: false,
          error: 'Input item role must be system, developer, user, assistant, or tool.',
        };
      }

      const rawContent = item.content !== undefined ? item.content : item.text;
      const extracted = extractTextFromContent(rawContent);
      if (extracted === null || extracted.length > MAX_INPUT_CHARS) {
        return {
          ok: false,
          error: `Input item content must be a string or text-parts array <= ${MAX_INPUT_CHARS.toLocaleString()} characters.`,
        };
      }

      const clipped = clipTurnForRole(role, extracted);
      if (clipped.trim().length > 0) {
        turns.push({ role, content: clipped });
      }
      if (role === 'user' && clipped.trim().length > 0) {
        lastUserPrompt = clipped.trim();
      }
    }
  } else {
    return {
      ok: false,
      error: 'input is required and must be a string or an array of input items.',
    };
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
      turns: capForwardedTurns(turns),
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
