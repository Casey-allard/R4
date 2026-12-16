/**
 * browserOpenAiGateway.ts — Pure-browser OpenAI /v1/* request executor +
 * local loopback WebSocket bridge client (ws://127.0.0.1:11435/bridge).
 *
 * Lets UOR-R4 Studio execute /v1/models, /v1/chat/completions (JSON + SSE),
 * and /v1/responses directly against whichever model is loaded in the browser
 * (WebGPU Qwen2.5/SmolLM2, Native UORL .uor-lut, or 4D Hopf D11), and forward
 * external CLI harness requests from scripts/studio-api-bridge.mjs.
 */

export const DEFAULT_BRIDGE_PORT = 11435;
export const DEFAULT_BRIDGE_HTTP_URL = `http://127.0.0.1:${DEFAULT_BRIDGE_PORT}/v1`;
export const DEFAULT_BRIDGE_WS_URL = `ws://127.0.0.1:${DEFAULT_BRIDGE_PORT}/bridge`;

export interface BrowserOpenAiModelInfo {
  id: string;
  owned_by?: string;
  metadata?: Record<string, unknown>;
}

export interface BrowserOpenAiExecutorDeps {
  getModels: () => BrowserOpenAiModelInfo[];
  generateText: (opts: {
    model: string;
    messages: Array<{ role: string; content: string }>;
    temperature?: number;
    maxTokens?: number;
    onToken?: (tok: string) => void;
  }) => Promise<{
    text: string;
    model?: string;
    usage?: {
      prompt_tokens: number;
      completion_tokens: number;
      total_tokens: number;
    };
  }>;
}

export interface BrowserGatewayRequest {
  method: string;
  path: string;
  body?: unknown;
}

export interface BrowserGatewayResult {
  status: number;
  headers: Record<string, string>;
  body: unknown;
  isStream?: boolean;
  sseChunks?: string[];
}

export interface BrowserLoopbackBridgeState {
  status: 'disconnected' | 'connecting' | 'connected' | 'error';
  url: string;
  requestsServed: number;
  lastError?: string;
}

function normalizeMessageContent(raw: unknown): string {
  if (typeof raw === 'string') return raw;
  if (Array.isArray(raw)) {
    return raw
      .map((part) => {
        if (typeof part === 'string') return part;
        if (part && typeof part === 'object' && 'text' in part) {
          return String((part as { text?: unknown }).text ?? '');
        }
        return '';
      })
      .filter(Boolean)
      .join('\n');
  }
  return raw == null ? '' : String(raw);
}

function normalizeMessagesFromBody(body: Record<string, unknown>): Array<{ role: string; content: string }> {
  if (Array.isArray(body.messages)) {
    return body.messages
      .filter((m): m is Record<string, unknown> => Boolean(m && typeof m === 'object'))
      .map((m) => ({
        role: String(m.role || 'user'),
        content: normalizeMessageContent(m.content),
      }))
      .filter((m) => m.content.trim().length > 0);
  }
  const out: Array<{ role: string; content: string }> = [];
  if (typeof body.instructions === 'string' && body.instructions.trim()) {
    out.push({ role: 'system', content: body.instructions.trim() });
  }
  if (typeof body.input === 'string' && body.input.trim()) {
    out.push({ role: 'user', content: body.input.trim() });
  } else if (Array.isArray(body.input)) {
    for (const item of body.input) {
      if (typeof item === 'string') {
        out.push({ role: 'user', content: item });
      } else if (item && typeof item === 'object') {
        const obj = item as Record<string, unknown>;
        out.push({
          role: String(obj.role || 'user'),
          content: normalizeMessageContent(obj.content),
        });
      }
    }
  }
  return out.length > 0 ? out : [{ role: 'user', content: 'Hello' }];
}

function estimateUsage(messages: Array<{ content: string }>, text: string) {
  const promptChars = messages.reduce((acc, m) => acc + m.content.length, 0);
  const prompt_tokens = Math.max(1, Math.ceil(promptChars / 4));
  const completion_tokens = Math.max(1, Math.ceil(text.length / 4));
  return {
    prompt_tokens,
    completion_tokens,
    total_tokens: prompt_tokens + completion_tokens,
  };
}

export async function executeBrowserOpenAiRequest(
  req: BrowserGatewayRequest,
  deps: BrowserOpenAiExecutorDeps,
  opts: { onSseChunk?: (chunk: string) => void } = {},
): Promise<BrowserGatewayResult> {
  const method = String(req.method || 'GET').toUpperCase();
  const cleanPath = String(req.path || '/')
    .split('?')[0]
    .replace(/^\/api(?=\/v1\/)/, '');

  const models = deps.getModels();
  const defaultModelId = models[0]?.id || 'uor-r4-studio';
  const nowSec = Math.floor(Date.now() / 1000);

  if (method === 'GET' && cleanPath === '/v1/models') {
    return {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
      body: {
        object: 'list',
        data: models.map((m) => ({
          id: m.id,
          object: 'model',
          created: nowSec,
          owned_by: m.owned_by || 'uor-r4-studio',
          ...(m.metadata || {}),
        })),
      },
    };
  }

  const bodyObj =
    req.body && typeof req.body === 'object' ? (req.body as Record<string, unknown>) : {};

  if (method === 'POST' && cleanPath === '/v1/chat/completions') {
    const requestedModel = typeof bodyObj.model === 'string' && bodyObj.model.trim()
      ? bodyObj.model.trim()
      : defaultModelId;
    const messages = normalizeMessagesFromBody(bodyObj);
    const stream = Boolean(bodyObj.stream);
    const temperature =
      typeof bodyObj.temperature === 'number' ? bodyObj.temperature : undefined;
    const maxTokens =
      typeof bodyObj.max_tokens === 'number' ? bodyObj.max_tokens : undefined;

    const completionId = `chatcmpl_uor_${Date.now().toString(36)}`;
    const sseChunks: string[] = [];
    let streamedAnyToken = false;

    const emitChunk = (chunkObj: unknown) => {
      const line = `data: ${JSON.stringify(chunkObj)}\n\n`;
      sseChunks.push(line);
      opts.onSseChunk?.(line);
    };

    const result = await deps.generateText({
      model: requestedModel,
      messages,
      temperature,
      maxTokens,
      onToken: stream
        ? (tok) => {
            if (!tok) return;
            streamedAnyToken = true;
            emitChunk({
              id: completionId,
              object: 'chat.completion.chunk',
              created: nowSec,
              model: requestedModel,
              choices: [{ index: 0, delta: { content: tok }, finish_reason: null }],
            });
          }
        : undefined,
    });

    const resolvedModel = result.model || requestedModel;
    const usage = result.usage || estimateUsage(messages, result.text);

    if (stream) {
      if (!streamedAnyToken && result.text) {
        emitChunk({
          id: completionId,
          object: 'chat.completion.chunk',
          created: nowSec,
          model: resolvedModel,
          choices: [{ index: 0, delta: { content: result.text }, finish_reason: null }],
        });
      }
      emitChunk({
        id: completionId,
        object: 'chat.completion.chunk',
        created: nowSec,
        model: resolvedModel,
        choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
        usage,
      });
      const doneLine = 'data: [DONE]\n\n';
      sseChunks.push(doneLine);
      opts.onSseChunk?.(doneLine);

      return {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream; charset=utf-8' },
        body: sseChunks.join(''),
        isStream: true,
        sseChunks,
      };
    }

    return {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
      body: {
        id: completionId,
        object: 'chat.completion',
        created: nowSec,
        model: resolvedModel,
        choices: [
          {
            index: 0,
            message: { role: 'assistant', content: result.text },
            finish_reason: 'stop',
          },
        ],
        usage,
      },
    };
  }

  if (method === 'POST' && cleanPath === '/v1/responses') {
    const requestedModel = typeof bodyObj.model === 'string' && bodyObj.model.trim()
      ? bodyObj.model.trim()
      : defaultModelId;
    const messages = normalizeMessagesFromBody(bodyObj);
    const stream = Boolean(bodyObj.stream);
    const responseId = `resp_uor_${Date.now().toString(36)}`;
    const sseChunks: string[] = [];

    const emitEvent = (eventName: string, payload: unknown) => {
      const line = `event: ${eventName}\ndata: ${JSON.stringify(payload)}\n\n`;
      sseChunks.push(line);
      opts.onSseChunk?.(line);
    };

    let streamedAny = false;
    const result = await deps.generateText({
      model: requestedModel,
      messages,
      onToken: stream
        ? (tok) => {
            if (!tok) return;
            streamedAny = true;
            emitEvent('response.output_text.delta', { type: 'response.output_text.delta', delta: tok });
          }
        : undefined,
    });

    const resolvedModel = result.model || requestedModel;
    const usage = result.usage || estimateUsage(messages, result.text);
    const responsePayload = {
      id: responseId,
      object: 'response',
      created_at: nowSec,
      status: 'completed',
      model: resolvedModel,
      output_text: result.text,
      output: [
        {
          id: `msg_${responseId}`,
          type: 'message',
          role: 'assistant',
          content: [{ type: 'output_text', text: result.text }],
        },
      ],
      usage,
    };

    if (stream) {
      if (!streamedAny && result.text) {
        emitEvent('response.output_text.delta', {
          type: 'response.output_text.delta',
          delta: result.text,
        });
      }
      emitEvent('response.completed', { type: 'response.completed', response: responsePayload });
      return {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream; charset=utf-8' },
        body: sseChunks.join(''),
        isStream: true,
        sseChunks,
      };
    }

    return {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
      body: responsePayload,
    };
  }

  return {
    status: 404,
    headers: { 'Content-Type': 'application/json' },
    body: {
      error: {
        message: `Unsupported browser OpenAI route: ${method} ${cleanPath}`,
        type: 'invalid_request_error',
      },
    },
  };
}

export class BrowserLoopbackBridgeClient {
  private ws: WebSocket | null = null;
  private state: BrowserLoopbackBridgeState = {
    status: 'disconnected',
    url: DEFAULT_BRIDGE_WS_URL,
    requestsServed: 0,
  };
  private listeners = new Set<(state: BrowserLoopbackBridgeState) => void>();
  private executor: (() => BrowserOpenAiExecutorDeps) | null = null;

  public setExecutor(factory: () => BrowserOpenAiExecutorDeps): void {
    this.executor = factory;
  }

  public getState(): BrowserLoopbackBridgeState {
    return { ...this.state };
  }

  public subscribe(listener: (state: BrowserLoopbackBridgeState) => void): () => void {
    this.listeners.add(listener);
    listener(this.getState());
    return () => {
      this.listeners.delete(listener);
    };
  }

  private updateState(patch: Partial<BrowserLoopbackBridgeState>): void {
    this.state = { ...this.state, ...patch };
    const snap = this.getState();
    for (const fn of this.listeners) fn(snap);
  }

  public connect(url = DEFAULT_BRIDGE_WS_URL): void {
    if (typeof WebSocket === 'undefined') {
      this.updateState({
        status: 'error',
        url,
        lastError: 'WebSocket unavailable in this environment.',
      });
      return;
    }
    this.disconnect();
    this.updateState({ status: 'connecting', url, lastError: undefined });

    try {
      const ws = new WebSocket(url);
      this.ws = ws;

      ws.onopen = () => {
        if (this.ws !== ws) return;
        this.updateState({ status: 'connected', url, lastError: undefined });
      };

      ws.onmessage = async (event) => {
        if (this.ws !== ws) return;
        let msg: { id?: string; kind?: string; method?: string; path?: string; body?: unknown };
        try {
          msg = JSON.parse(String(event.data || '{}'));
        } catch {
          return;
        }
        if (msg.kind !== 'request' || !msg.id) return;
        if (!this.executor) {
          ws.send(
            JSON.stringify({
              id: msg.id,
              kind: 'response',
              status: 500,
              body: { error: { message: 'Browser OpenAI executor not attached.' } },
            }),
          );
          return;
        }

        try {
          const isStreamReq =
            msg.body && typeof msg.body === 'object' && Boolean((msg.body as { stream?: unknown }).stream);
          let streamStarted = false;
          const result = await executeBrowserOpenAiRequest(
            {
              method: msg.method || 'GET',
              path: msg.path || '/v1/models',
              body: msg.body,
            },
            this.executor(),
            {
              onSseChunk: (chunk) => {
                if (ws.readyState !== WebSocket.OPEN) return;
                if (!streamStarted) {
                  streamStarted = true;
                  ws.send(JSON.stringify({ id: msg.id, kind: 'stream_start', status: 200 }));
                }
                ws.send(JSON.stringify({ id: msg.id, kind: 'stream_chunk', data: chunk }));
              },
            },
          );

          if (ws.readyState !== WebSocket.OPEN) return;
          if (isStreamReq || result.isStream) {
            if (!streamStarted) {
              ws.send(JSON.stringify({ id: msg.id, kind: 'stream_start', status: result.status }));
              ws.send(
                JSON.stringify({
                  id: msg.id,
                  kind: 'stream_chunk',
                  data: typeof result.body === 'string' ? result.body : JSON.stringify(result.body),
                }),
              );
            }
            ws.send(JSON.stringify({ id: msg.id, kind: 'stream_end' }));
          } else {
            ws.send(
              JSON.stringify({
                id: msg.id,
                kind: 'response',
                status: result.status,
                headers: result.headers,
                body: result.body,
              }),
            );
          }
          this.updateState({ requestsServed: this.state.requestsServed + 1 });
        } catch (err) {
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(
              JSON.stringify({
                id: msg.id,
                kind: 'response',
                status: 500,
                body: {
                  error: {
                    message: err instanceof Error ? err.message : String(err),
                  },
                },
              }),
            );
          }
        }
      };

      ws.onerror = () => {
        if (this.ws !== ws) return;
        this.updateState({
          status: 'error',
          lastError: `Could not connect to ${url}. Start local bridge: node studio-api-bridge.mjs`,
        });
      };

      ws.onclose = () => {
        if (this.ws !== ws) return;
        this.ws = null;
        if (this.state.status !== 'error') {
          this.updateState({ status: 'disconnected' });
        }
      };
    } catch (err) {
      this.updateState({
        status: 'error',
        lastError: err instanceof Error ? err.message : String(err),
      });
    }
  }

  public disconnect(): void {
    const cur = this.ws;
    this.ws = null;
    if (cur) {
      try {
        cur.close();
      } catch {
        // ignore
      }
    }
    this.updateState({ status: 'disconnected', lastError: undefined });
  }
}

export const GLOBAL_LOOPBACK_BRIDGE = new BrowserLoopbackBridgeClient();

export const STUDIO_API_BRIDGE_DOWNLOAD_COMMAND = 'node studio-api-bridge.mjs';
