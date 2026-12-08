/**
 * Pure runtime helpers for UOR-R4 Studio chat model availability,
 * configurable max output tokens, and premature-acknowledgment recovery.
 */

export type MaxOutputTokensSetting = 'auto' | number;

export const STORAGE_MAX_OUTPUT_TOKENS_KEY = 'uor-r4-max-output-tokens-v1';

export const MAX_OUTPUT_TOKEN_PRESETS: ReadonlyArray<{
  readonly value: MaxOutputTokensSetting;
  readonly label: string;
}> = [
  { value: 'auto', label: 'Auto' },
  { value: 1024, label: '1,024' },
  { value: 2048, label: '2,048' },
  { value: 4096, label: '4,096' },
  { value: 8192, label: '8,192' },
];

export const MIN_OUTPUT_TOKENS = 128;
export const MAX_OUTPUT_TOKENS = 32768;

export function sanitizeMaxOutputTokens(raw: unknown): MaxOutputTokensSetting {
  if (raw === 'auto' || raw === null || raw === undefined || raw === '') {
    return 'auto';
  }
  const num = typeof raw === 'number' ? raw : Number(String(raw).trim());
  if (!Number.isFinite(num) || num <= 0) {
    return 'auto';
  }
  return Math.max(MIN_OUTPUT_TOKENS, Math.min(MAX_OUTPUT_TOKENS, Math.round(num)));
}

export function loadMaxOutputTokensSetting(): MaxOutputTokensSetting {
  if (typeof window === 'undefined') return 'auto';
  try {
    const raw = window.localStorage.getItem(STORAGE_MAX_OUTPUT_TOKENS_KEY);
    if (!raw) return 'auto';
    return sanitizeMaxOutputTokens(raw);
  } catch {
    return 'auto';
  }
}

export function saveMaxOutputTokensSetting(setting: MaxOutputTokensSetting): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_MAX_OUTPUT_TOKENS_KEY, String(setting));
  } catch {
    // Ignore storage errors
  }
}

/**
 * Resolve `max_tokens` for an OpenAI-compatible browser endpoint request.
 * In `auto` mode, uses a generous 4096-token budget (paired with automatic continuation
 * when `finish_reason === 'length'`).
 */
export function resolveEndpointMaxTokens(setting: MaxOutputTokensSetting): number {
  if (setting === 'auto') return 4096;
  return Math.max(MIN_OUTPUT_TOKENS, Math.min(MAX_OUTPUT_TOKENS, Math.round(setting)));
}

/**
 * Resolve `maxNewTokens` for a locally loaded `.uor-r4` model running in the browser.
 * Respects the model's active KV cache window (`maxCacheLen`) so long answers never collide
 * with prompt capacity while lifting the old 260-token hard cap.
 */
export function resolveLocalMaxNewTokens(
  setting: MaxOutputTokensSetting,
  maxCacheLen = 2048
): number {
  const safeMaxForLocal = Math.max(256, maxCacheLen - 256);
  if (setting === 'auto') {
    return Math.min(1536, safeMaxForLocal);
  }
  return Math.max(MIN_OUTPUT_TOKENS, Math.min(safeMaxForLocal, Math.round(setting)));
}

/**
 * Detect when an agentic model stops on round 0 with only a brief non-actionable
 * acknowledgment ("ok", "okay", "sure", "got it", etc.) without invoking any tool or
 * answering a substantive user request.
 */
export function isPrematureAckOnly(
  replyText: string,
  userPrompt: string,
  toolCallCount: number
): boolean {
  if (toolCallCount > 0) return false;
  const trimmedPrompt = userPrompt.trim();
  if (trimmedPrompt.length < 16) return false;

  // Ignore simple greetings or pure conversational sign-offs
  if (/^(hi|hello|hey|thanks|thank you|ok|okay|cool|nice|great|bye)[\s!.?]*$/i.test(trimmedPrompt)) {
    return false;
  }

  const clean = replyText.trim();
  if (!clean || clean.length > 48) return false;

  const normalized = clean
    .toLowerCase()
    .replace(/^[\s"'`*_-]+|[\s"'`*_.!,?:;]+$/g, '')
    .replace(/\s+/g, ' ');

  const ACK_PHRASES = new Set([
    'ok',
    'okay',
    'k',
    'sure',
    'sure thing',
    'yes',
    'yep',
    'got it',
    'understood',
    'alright',
    'all right',
    'roger',
    'will do',
    'on it',
    'sounds good',
    'done',
    'no problem',
    'of course',
    'certainly',
    'acknowledged',
    "i'll do that",
    'i will do that',
    'let me do that',
    'ok let me check',
    'okay let me check',
    'sure let me check',
  ]);

  return ACK_PHRASES.has(normalized);
}

export interface AvailableChatModelOption {
  readonly id: string;
  readonly label: string;
  readonly subtitle: string;
  readonly group: 'local' | 'endpoint';
  readonly target:
    | { kind: 'hopf-local' }
    | { kind: 'converted-local' }
    | { kind: 'browser-endpoint'; model: string };
}

/**
 * Build the strict list of currently available models for the main chat model switcher.
 * Setup/downloading/endpoint configuration happens exclusively in Settings.
 */
export function buildAvailableChatModels(params: {
  readonly convertedLoaded: boolean;
  readonly convertedModelId: string | null;
  readonly convertedBackend: string | null;
  readonly endpointBaseUrl: string;
  readonly endpointModels: readonly string[];
}): AvailableChatModelOption[] {
  const list: AvailableChatModelOption[] = [];

  if (params.convertedLoaded && params.convertedModelId) {
    const shortName = params.convertedModelId.split('/').pop() ?? params.convertedModelId;
    const backendLabel =
      params.convertedBackend === 'webgpu-popcnt'
        ? 'Loaded · WebGPU'
        : params.convertedBackend === 'wasm-popcnt-4x'
          ? 'Loaded · WASM'
          : 'Loaded · Browser';
    list.push({
      id: `converted:${params.convertedModelId}`,
      label: shortName,
      subtitle: backendLabel,
      group: 'local',
      target: { kind: 'converted-local' },
    });
  }

  list.push({
    id: 'local:hopf',
    label: '4D Hopf Local',
    subtitle: 'Built-in · Browser',
    group: 'local',
    target: { kind: 'hopf-local' },
  });

  if (params.endpointBaseUrl.trim() && params.endpointModels.length > 0) {
    let hostLabel = 'Endpoint';
    try {
      hostLabel = new URL(params.endpointBaseUrl.trim()).host || 'Endpoint';
    } catch {
      hostLabel = 'Endpoint';
    }
    const seen = new Set<string>();
    for (const model of params.endpointModels) {
      const m = model.trim();
      if (!m || seen.has(m)) continue;
      seen.add(m);
      list.push({
        id: `endpoint:${m}`,
        label: m,
        subtitle: hostLabel,
        group: 'endpoint',
        target: { kind: 'browser-endpoint', model: m },
      });
    }
  }

  return list;
}
