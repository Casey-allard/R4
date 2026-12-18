import { useEffect, useState } from 'react';
import { Check, Copy, Download, Loader2, Play, Plus, Radio, RefreshCw, Trash2 } from 'lucide-react';
import { EndpointProfile } from '../engine/chatRuntimeLogic';
import type { PlannerExecutorPairing } from '../engine/antigravityStudioUpgrades';
import { isStaticDeployment, probeResponseLooksStatic } from '../engine/runtimeEnv';
import {
  DEFAULT_BRIDGE_HTTP_URL,
  type BrowserGatewayRequest,
  type BrowserGatewayResult,
  type BrowserLoopbackBridgeState,
} from '../engine/browserOpenAiGateway';
import { STUDIO_API_BRIDGE_SOURCE } from '../engine/studioBridgeSource';
import { HarnessTarget } from './CursorChatPanel';

interface HarnessHealth {
  ok: boolean;
  harness: string;
  authRequired: boolean;
  loadedModel?: string | null;
  defaultModel?: string;
  tracesRecorded: number;
  uptimeSec: number;
}

interface ApiHarnessViewProps {
  onTraceRecorded?: () => void;
  loadedModelId?: string | null;
  endpointProfiles: readonly EndpointProfile[];
  onAddEndpointProfile: (name: string, baseUrl: string, apiKey?: string) => Promise<void>;
  onRemoveEndpointProfile: (id: string) => void;
  onDiscoverEndpointProfile: (id: string) => Promise<void>;
  onDiscoverAllEndpoints: () => Promise<void>;
  discoveringEndpointId: string | null;
  harnessTarget: HarnessTarget;
  onSelectEndpointModel: (target: HarnessTarget) => void;
  onExecuteBrowserApiRequest?: (
    req: BrowserGatewayRequest,
    opts?: { onSseChunk?: (chunk: string) => void },
  ) => Promise<BrowserGatewayResult>;
  recordedTraceCount?: number;
  localLoadedModelCount?: number;
  bridgeState?: BrowserLoopbackBridgeState;
  onConnectBridge?: () => void;
  onDisconnectBridge?: () => void;
  plannerExecutorPairing?: PlannerExecutorPairing;
  onChangePlannerExecutorPairing?: (next: PlannerExecutorPairing) => void;
}

const ENDPOINTS = [
  {
    method: 'POST',
    path: '/api/v1/chat/completions',
    summary: 'OpenAI Chat Completions (JSON + SSE)',
  },
  {
    method: 'POST',
    path: '/api/v1/responses',
    summary: 'OpenAI Responses API (JSON + SSE)',
  },
  {
    method: 'GET',
    path: '/api/v1/models',
    summary: 'List built-in 4D Hopf runtime models',
  },
  {
    method: 'GET',
    path: '/api/v1/traces',
    summary: 'Stream recorded OTLP + UOR canonical traces',
  },
] as const;

const QUICK_ENDPOINT_PRESETS = [
  { name: 'Local Ollama', url: 'http://localhost:11434/v1' },
  { name: 'LM Studio', url: 'http://localhost:1234/v1' },
  { name: 'Local vLLM', url: 'http://localhost:8000/v1' },
] as const;

export function ApiHarnessView({
  onTraceRecorded,
  loadedModelId,
  endpointProfiles,
  onAddEndpointProfile,
  onRemoveEndpointProfile,
  onDiscoverEndpointProfile,
  onDiscoverAllEndpoints,
  discoveringEndpointId,
  harnessTarget,
  onSelectEndpointModel,
  onExecuteBrowserApiRequest,
  recordedTraceCount = 0,
  localLoadedModelCount = 0,
  bridgeState,
  onConnectBridge,
  onDisconnectBridge,
  plannerExecutorPairing,
  onChangePlannerExecutorPairing,
}: ApiHarnessViewProps) {
  const [apiTab, setApiTab] = useState<'endpoints' | 'gateway' | 'test'>('endpoints');
  const [health, setHealth] = useState<HarnessHealth | null>(null);
  const [snippetTab, setSnippetTab] = useState<'curl' | 'typescript' | 'python'>('curl');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [newProfileName, setNewProfileName] = useState('');
  const [newProfileUrl, setNewProfileUrl] = useState('');
  const [newProfileApiKey, setNewProfileApiKey] = useState('');
  const [testPrompt, setTestPrompt] = useState(
    'Explain how 4D radial-preserving Hopf fibration prevents state aliasing.'
  );
  const [streamTest, setStreamTest] = useState(false);
  const [isTesting, setIsTesting] = useState(false);
  const [testResponse, setTestResponse] = useState<{
    status: number;
    latencyMs: number;
    traceId: string;
    rootKappa: string;
    body: string;
  } | null>(null);

  const origin =
    typeof window !== 'undefined' && window.location?.origin
      ? window.location.origin
      : 'http://localhost:3000';
  const staticMode = isStaticDeployment();
  const baseUrl =
    staticMode || bridgeState?.status === 'connected'
      ? DEFAULT_BRIDGE_HTTP_URL
      : `${origin}/api/v1`;
  const hostedModel = loadedModelId || health?.loadedModel || 'uor-r4-hopf-local';

  const handleDownloadBridgeScript = () => {
    const blob = new Blob([STUDIO_API_BRIDGE_SOURCE], {
      type: 'application/javascript;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'studio-api-bridge.mjs';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const fetchHealth = () => {
    if (isStaticDeployment()) return;
    fetch('/api/v1/health', {
      headers: { 'X-Requested-With': 'uor-r4-studio' },
    })
      .then((r) => (!probeResponseLooksStatic(r) && r.ok ? r.json() : null))
      .then((data: HarnessHealth | null) => {
        if (data) setHealth(data);
      })
      .catch(() => {});
  };

  useEffect(() => {
    fetchHealth();
  }, [loadedModelId]);

  const copyText = (key: string, text: string) => {
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1600);
  };

  const handleAddProfileSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanUrl = newProfileUrl.trim();
    if (!cleanUrl) return;
    await onAddEndpointProfile(
      newProfileName.trim(),
      cleanUrl,
      newProfileApiKey.trim() || undefined
    );
    setNewProfileName('');
    setNewProfileUrl('');
    setNewProfileApiKey('');
  };

  const snippets: Record<'curl' | 'typescript' | 'python', string> = {
    curl: `curl -X POST "${baseUrl}/chat/completions" \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer $STUDIO_API_KEY" \\
  -d '{
    "model": "${hostedModel}",
    "messages": [
      { "role": "user", "content": "Summarize the 4D Hopf integer serving architecture." }
    ]
  }'`,
    typescript: `import OpenAI from 'openai';

const client = new OpenAI({
  baseURL: '${baseUrl}',
  apiKey: process.env.STUDIO_API_KEY,
});

const response = await client.chat.completions.create({
  model: '${hostedModel}',
  messages: [{ role: 'user', content: 'Inspect the Hopf radial shell invariants.' }],
});
console.log(response.choices[0].message.content);`,
    python: `import os
from openai import OpenAI

client = OpenAI(
    base_url="${baseUrl}",
    api_key=os.environ["STUDIO_API_KEY"],
)

resp = client.chat.completions.create(
    model="${hostedModel}",
    messages=[{"role": "user", "content": "Explain UOR-R4 Sparsemax attention."}],
)
print(resp.choices[0].message.content)`,
  };

  const handleRunTest = async (e: React.FormEvent) => {
    e.preventDefault();
    const prompt = testPrompt.trim();
    if (!prompt || isTesting) return;

    setIsTesting(true);
    const t0 = performance.now();
    try {
      if (onExecuteBrowserApiRequest) {
        let streamedPreview = '';
        const res = await onExecuteBrowserApiRequest(
          {
            method: 'POST',
            path: '/v1/chat/completions',
            body: {
              model: hostedModel,
              stream: streamTest,
              messages: [{ role: 'user', content: prompt }],
            },
          },
          streamTest
            ? {
                onSseChunk: (chunk) => {
                  streamedPreview += chunk;
                  setTestResponse({
                    status: 200,
                    latencyMs: Math.max(1, Math.round(performance.now() - t0)),
                    traceId: 'browser-openai-gateway',
                    rootKappa: hostedModel,
                    body: streamedPreview,
                  });
                },
              }
            : undefined,
        );

        const formattedBody =
          typeof res.body === 'string'
            ? res.body
            : JSON.stringify(res.body, null, 2);

        setTestResponse({
          status: res.status,
          latencyMs: Math.max(1, Math.round(performance.now() - t0)),
          traceId: 'browser-openai-gateway',
          rootKappa: hostedModel,
          body: formattedBody,
        });
        onTraceRecorded?.();
        return;
      }

      if (isStaticDeployment()) {
        setTestResponse({
          status: 0,
          latencyMs: 0,
          traceId: '',
          rootKappa: '',
          body: 'Browser OpenAI executor is initializing. Try again in a moment.',
        });
        return;
      }

      const res = await fetch('/api/v1/chat/completions', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Requested-With': 'uor-r4-studio',
        },
        body: JSON.stringify({
          model: hostedModel,
          stream: streamTest,
          messages: [{ role: 'user', content: prompt }],
        }),
      });
      const traceId = res.headers.get('X-UOR-Trace-Id') ?? '';
      const rootKappa = res.headers.get('X-UOR-Root-Kappa') ?? '';
      const rawText = await res.text();
      let formatted = rawText;
      if (!streamTest) {
        try {
          formatted = JSON.stringify(JSON.parse(rawText), null, 2);
        } catch {
          // keep raw text
        }
      }
      setTestResponse({
        status: res.status,
        latencyMs: Math.max(1, Math.round(performance.now() - t0)),
        traceId,
        rootKappa,
        body: formatted,
      });
      fetchHealth();
      onTraceRecorded?.();
    } catch (err: unknown) {
      setTestResponse({
        status: 0,
        latencyMs: Math.max(1, Math.round(performance.now() - t0)),
        traceId: '',
        rootKappa: '',
        body: err instanceof Error ? err.message : 'Request failed',
      });
    } finally {
      setIsTesting(false);
    }
  };

  const totalDiscoveredModels = endpointProfiles.reduce((acc, p) => acc + p.models.length, 0);

  return (
    <div className="bg-transparent px-6 py-7 md:px-10">
      <div className="mx-auto max-w-3xl space-y-6">
        {/* Minimal Summary Header */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--studio-border-hairline)] pb-4">
          <p className="font-mono text-[11px] tabular-nums text-[var(--studio-text-muted)]">
            <span className="text-[var(--studio-success-text)]">{hostedModel}</span> ·{' '}
            {Math.max(health?.tracesRecorded ?? 0, recordedTraceCount)} traces ·{' '}
            {totalDiscoveredModels + localLoadedModelCount}{' '}
            {totalDiscoveredModels + localLoadedModelCount === 1 ? 'model' : 'models'}
          </p>
          <button
            type="button"
            onClick={() => copyText('base', baseUrl)}
            className="flex items-center gap-2 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-3 py-1.5 font-mono text-xs text-[var(--studio-text-secondary)] transition-colors hover:border-[var(--studio-border-strong)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] whitespace-nowrap cursor-pointer"
          >
            {copiedKey === 'base' ? (
              <Check className="h-3.5 w-3.5 text-[var(--studio-success)]" />
            ) : (
              <Copy className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
            )}
            <span className="max-w-[240px] truncate">{baseUrl}</span>
          </button>
        </div>

        {/* Clean Segmented Sub-Tabs */}
        <div
          role="tablist"
          aria-label="API Harness sections"
          className="inline-flex flex-wrap items-center gap-1 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-1"
        >
          {(
            [
              { id: 'endpoints', label: `Local Endpoints (${endpointProfiles.length})` },
              { id: 'gateway', label: 'Gateway & Snippets' },
              { id: 'test', label: 'Live Test' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={apiTab === tab.id}
              onClick={() => setApiTab(tab.id)}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                apiTab === tab.id
                  ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                  : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* TAB 1: LOCAL ENDPOINTS */}
        {apiTab === 'endpoints' && (
          <section data-testid="endpoint-profiles-section" className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs text-[var(--studio-text-muted)]">
                Connect directly to local OpenAI-compatible servers (Ollama, LM Studio, vLLM).
              </p>
              {endpointProfiles.length > 1 && (
                <button
                  type="button"
                  onClick={() => void onDiscoverAllEndpoints()}
                  disabled={discoveringEndpointId !== null}
                  className="flex shrink-0 items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] disabled:opacity-50 cursor-pointer"
                >
                  <RefreshCw
                    className={`h-3 w-3 ${discoveringEndpointId === 'all' ? 'animate-spin' : ''}`}
                  />
                  <span>Pull All</span>
                </button>
              )}
            </div>

            <form
              onSubmit={handleAddProfileSubmit}
              className="space-y-2.5 rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-4"
            >
              <div className="flex flex-col gap-2 sm:flex-row">
                <input
                  type="text"
                  value={newProfileName}
                  onChange={(e) => setNewProfileName(e.target.value)}
                  aria-label="Endpoint profile name"
                  placeholder="Label (e.g. wick vLLM)"
                  className="w-full rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none sm:w-36"
                />
                <input
                  type="url"
                  value={newProfileUrl}
                  onChange={(e) => setNewProfileUrl(e.target.value)}
                  aria-label="Local OpenAI-compatible Base URL"
                  placeholder="http://localhost:11434/v1"
                  className="min-w-0 flex-1 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 font-mono text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                />
                <input
                  type="password"
                  value={newProfileApiKey}
                  onChange={(e) => setNewProfileApiKey(e.target.value)}
                  data-testid="endpoint-api-key-input"
                  aria-label="Bearer token (optional)"
                  placeholder="Bearer token (optional)"
                  autoComplete="off"
                  className="w-full rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 font-mono text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none sm:w-52"
                />
                <button
                  type="submit"
                  data-testid="add-endpoint-btn"
                  disabled={!newProfileUrl.trim() || discoveringEndpointId !== null}
                  className="flex shrink-0 items-center justify-center gap-1.5 rounded-xl bg-[var(--studio-accent)] px-3.5 py-1.5 text-xs font-medium text-[var(--studio-text-on-accent)] transition-all hover:brightness-110 disabled:opacity-45 whitespace-nowrap cursor-pointer"
                >
                  <Plus className="h-3.5 w-3.5" />
                  <span>Add &amp; Pull</span>
                </button>
              </div>
              <div className="flex flex-wrap items-center gap-3 text-[11px] text-[var(--studio-text-muted)]">
                <span>Quick fill:</span>
                {QUICK_ENDPOINT_PRESETS.map((preset) => (
                  <button
                    key={preset.url}
                    type="button"
                    onClick={() => {
                      setNewProfileName(preset.name);
                      setNewProfileUrl(preset.url);
                    }}
                    className="font-mono text-[var(--studio-accent-text)] transition-colors hover:text-[var(--studio-text-primary)] cursor-pointer"
                  >
                    {preset.name}
                  </button>
                ))}
              </div>
            </form>

            {endpointProfiles.length === 0 ? (
              <div className="rounded-2xl border border-dashed border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-4 py-6 text-center text-xs text-[var(--studio-text-muted)]">
                No local endpoints saved yet.
              </div>
            ) : (
              <div className="space-y-2.5">
                {endpointProfiles.map((profile) => {
                  const isPulling =
                    discoveringEndpointId === profile.id || discoveringEndpointId === 'all';
                  return (
                    <div
                      key={profile.id}
                      data-testid="endpoint-profile-card"
                      className="space-y-2.5 rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-4"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="text-xs font-medium text-[var(--studio-text-primary)]">
                              {profile.name}
                            </span>
                            <span className="truncate font-mono text-[11px] text-[var(--studio-text-muted)]">
                              {profile.baseUrl}
                            </span>
                            {profile.apiKey && (
                              <span className="rounded bg-[var(--studio-accent-soft)] px-1.5 py-0.5 font-mono text-[9.5px] text-[var(--studio-accent-text)]">
                                Bearer auth
                              </span>
                            )}
                          </div>
                          <div className="mt-0.5 font-mono text-[11px] tabular-nums">
                            {profile.discovered && profile.models.length > 0 ? (
                              <span className="text-[var(--studio-success-text)]">
                                {profile.models.length} model{profile.models.length === 1 ? '' : 's'}
                              </span>
                            ) : (
                              <span className="text-[var(--studio-text-muted)]">Not discovered</span>
                            )}
                          </div>
                        </div>

                        <div className="flex shrink-0 items-center gap-1">
                          <button
                            type="button"
                            onClick={() => void onDiscoverEndpointProfile(profile.id)}
                            disabled={isPulling}
                            className="flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] disabled:opacity-50 cursor-pointer"
                          >
                            <RefreshCw className={`h-3 w-3 ${isPulling ? 'animate-spin' : ''}`} />
                            <span>Pull</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => onRemoveEndpointProfile(profile.id)}
                            aria-label={`Remove ${profile.name}`}
                            className="rounded-lg p-1.5 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-danger-soft)] hover:text-[var(--studio-danger-text)] cursor-pointer"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>

                      {profile.error && (
                        <div className="font-mono text-[11px] text-[var(--studio-warning-text)]">
                          {profile.error}
                        </div>
                      )}

                      {profile.models.length > 0 && (
                        <div className="flex flex-wrap gap-1.5 pt-0.5">
                          {profile.models.map((m) => {
                            const active =
                              harnessTarget.kind === 'browser-endpoint' &&
                              harnessTarget.model === m &&
                              (!harnessTarget.endpointId || harnessTarget.endpointId === profile.id);
                            return (
                              <button
                                key={`${profile.id}:${m}`}
                                type="button"
                                onClick={() =>
                                  onSelectEndpointModel({
                                    kind: 'browser-endpoint',
                                    endpointId: profile.id,
                                    baseUrl: profile.baseUrl,
                                    model: m,
                                  })
                                }
                                className={`rounded-lg px-2.5 py-1 font-mono text-[11px] transition-colors cursor-pointer ${
                                  active
                                    ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)] ring-1 ring-inset ring-[var(--studio-accent-border)]'
                                    : 'bg-[var(--studio-bg-recessed)] text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                                }`}
                              >
                                {m}
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {plannerExecutorPairing && onChangePlannerExecutorPairing && (
              <div
                data-testid="planner-executor-pairing-card"
                className="space-y-3 rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-[var(--studio-text-primary)]">
                      Two-Phase Planner ↔ Fast Executor Model Pairing
                    </div>
                    <p className="mt-0.5 text-[11.5px] text-[var(--studio-text-muted)]">
                      Automatically route read-only Plan Mode to your Planner model and hand off approved plans to your Fast Executor model.
                    </p>
                  </div>
                  <button
                    type="button"
                    data-testid="planner-executor-toggle-btn"
                    role="switch"
                    aria-checked={plannerExecutorPairing.enabled}
                    onClick={() =>
                      onChangePlannerExecutorPairing({
                        ...plannerExecutorPairing,
                        enabled: !plannerExecutorPairing.enabled,
                      })
                    }
                    className={`rounded-full border px-3 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                      plannerExecutorPairing.enabled
                        ? 'border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)]'
                        : 'border-[var(--studio-border)] bg-[var(--studio-bg-hover)] text-[var(--studio-text-muted)]'
                    }`}
                  >
                    {plannerExecutorPairing.enabled ? 'Enabled' : 'Disabled'}
                  </button>
                </div>

                {(() => {
                  const targetOptions: Array<{ key: string; label: string }> = [
                    { key: 'hopf-local', label: 'Built-in 4D Hopf Local Engine' },
                    { key: 'converted', label: 'Loaded Browser Open-Weights Model' },
                  ];
                  for (const prof of endpointProfiles) {
                    const models = prof.models.length > 0 ? prof.models : ['default'];
                    for (const modelName of models) {
                      targetOptions.push({
                        key: `endpoint:${prof.id}:${modelName}`,
                        label: `${prof.name} · ${modelName}`,
                      });
                    }
                  }
                  return (
                    <div className="grid gap-3 sm:grid-cols-2">
                      <label className="space-y-1 text-[11px]">
                        <span className="block font-medium text-[var(--studio-text-secondary)]">
                          Planner Model (Plan Mode)
                        </span>
                        <select
                          aria-label="Planner model"
                          value={plannerExecutorPairing.plannerTargetKey}
                          onChange={(e) =>
                            onChangePlannerExecutorPairing({
                              ...plannerExecutorPairing,
                              plannerTargetKey: e.target.value,
                            })
                          }
                          className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 text-xs text-[var(--studio-text-primary)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                        >
                          {targetOptions.map((opt) => (
                            <option key={`plan-${opt.key}`} value={opt.key}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label className="space-y-1 text-[11px]">
                        <span className="block font-medium text-[var(--studio-text-secondary)]">
                          Fast Executor Model (Approve &amp; Proceed)
                        </span>
                        <select
                          aria-label="Executor model"
                          value={plannerExecutorPairing.executorTargetKey}
                          onChange={(e) =>
                            onChangePlannerExecutorPairing({
                              ...plannerExecutorPairing,
                              executorTargetKey: e.target.value,
                            })
                          }
                          className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 text-xs text-[var(--studio-text-primary)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                        >
                          {targetOptions.map((opt) => (
                            <option key={`exec-${opt.key}`} value={opt.key}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </label>
                    </div>
                  );
                })()}
              </div>
            )}
          </section>
        )}

        {/* TAB 2: GATEWAY & SNIPPETS */}
        {apiTab === 'gateway' && (
          <div className="space-y-6">
            {/* Local Loopback HTTP -> WebSocket Bridge */}
            <section
              data-testid="loopback-bridge-card"
              className="space-y-3 rounded-2xl border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] p-4"
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex items-center gap-2 text-xs font-semibold text-[var(--studio-text-primary)]">
                    <Radio
                      className={`h-3.5 w-3.5 ${
                        bridgeState?.status === 'connected'
                          ? 'text-[var(--studio-success)]'
                          : bridgeState?.status === 'connecting'
                            ? 'text-[var(--studio-warning-text)] animate-pulse'
                            : 'text-[var(--studio-accent-text)]'
                      }`}
                    />
                    <span>Local Loopback Bridge (Use External CLI Harnesses with Browser Models)</span>
                  </div>
                  <p className="text-[11.5px] leading-relaxed text-[var(--studio-text-secondary)]">
                    Even from <code className="font-mono text-[var(--studio-text-primary)]">casey-allard.github.io/R4/</code>, run the zero-dependency Node bridge on your machine so Cursor, Continue, Cline, OpenCode, or Python scripts call{' '}
                    <code className="font-mono text-[var(--studio-text-primary)]">{DEFAULT_BRIDGE_HTTP_URL}</code> directly against the model loaded in this tab.
                  </p>
                </div>
                <span
                  data-testid="bridge-status-badge"
                  className={`rounded-lg border px-2.5 py-1 font-mono text-[10.5px] ${
                    bridgeState?.status === 'connected'
                      ? 'border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] text-[var(--studio-success-text)]'
                      : bridgeState?.status === 'error'
                        ? 'border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] text-[var(--studio-danger-text)]'
                        : 'border-[var(--studio-border)] bg-[var(--studio-bg-card)] text-[var(--studio-text-secondary)]'
                  }`}
                >
                  {bridgeState?.status === 'connected'
                    ? `connected · ${bridgeState.requestsServed} reqs`
                    : bridgeState?.status || 'disconnected'}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  data-testid="bridge-download-btn"
                  onClick={handleDownloadBridgeScript}
                  className="flex items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
                  <span>Download studio-api-bridge.mjs</span>
                </button>
                <button
                  type="button"
                  onClick={() => copyText('bridge-cmd', 'node studio-api-bridge.mjs')}
                  className="flex items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 font-mono text-[11px] text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                >
                  {copiedKey === 'bridge-cmd' ? (
                    <Check className="h-3 w-3 text-[var(--studio-success)]" />
                  ) : (
                    <Copy className="h-3 w-3 text-[var(--studio-accent-text)]" />
                  )}
                  <span>node studio-api-bridge.mjs</span>
                </button>
                {bridgeState?.status === 'connected' ? (
                  <button
                    type="button"
                    data-testid="bridge-connect-btn"
                    onClick={onDisconnectBridge}
                    className="rounded-lg border border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] px-3 py-1.5 text-xs font-medium text-[var(--studio-danger-text)] hover:brightness-110 cursor-pointer"
                  >
                    Disconnect Bridge
                  </button>
                ) : (
                  <button
                    type="button"
                    data-testid="bridge-connect-btn"
                    onClick={onConnectBridge}
                    className="rounded-lg bg-[var(--studio-accent)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-on-accent)] hover:brightness-110 cursor-pointer"
                  >
                    {bridgeState?.status === 'connecting' ? 'Connecting…' : 'Connect ws://127.0.0.1:11435'}
                  </button>
                )}
              </div>

              {bridgeState?.lastError && (
                <div className="font-mono text-[11px] text-[var(--studio-danger-text)]">
                  {bridgeState.lastError}
                </div>
              )}
            </section>
            <section className="space-y-2.5">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-medium text-[var(--studio-text-secondary)]">
                  Hosted Gateway Endpoints
                </h2>
                <span className="font-mono text-[11px] text-[var(--studio-text-muted)]">
                  Bearer $STUDIO_API_KEY
                </span>
              </div>
              <div className="divide-y divide-[var(--studio-border-hairline)] rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)]">
                {ENDPOINTS.map((ep) => (
                  <div
                    key={ep.path}
                    className="flex flex-col gap-1 px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:gap-4"
                  >
                    <div className="flex items-center gap-3 font-mono text-xs">
                      <span
                        className={`w-10 shrink-0 font-semibold ${
                          ep.method === 'POST'
                            ? 'text-[var(--studio-accent-text)]'
                            : 'text-[var(--studio-success-text)]'
                        }`}
                      >
                        {ep.method}
                      </span>
                      <span className="text-[var(--studio-text-primary)]">{ep.path}</span>
                    </div>
                    <p className="text-xs text-[var(--studio-text-muted)] sm:text-right">
                      {ep.summary}
                    </p>
                  </div>
                ))}
              </div>
            </section>

            <section className="space-y-2.5">
              <div className="flex items-center justify-between gap-3">
                <h2 className="text-xs font-medium text-[var(--studio-text-secondary)]">
                  Quick Connect
                </h2>
                <div className="flex items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-0.5">
                  {(['curl', 'typescript', 'python'] as const).map((tab) => (
                    <button
                      key={tab}
                      type="button"
                      onClick={() => setSnippetTab(tab)}
                      className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                        snippetTab === tab
                          ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                          : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                      }`}
                    >
                      {tab === 'curl' ? 'cURL' : tab === 'typescript' ? 'TypeScript' : 'Python'}
                    </button>
                  ))}
                </div>
              </div>

              <div className="overflow-hidden rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)]">
                <div className="flex items-center justify-between border-b border-[var(--studio-border-hairline)] px-3.5 py-2 text-[11px] text-[var(--studio-text-muted)]">
                  <span className="font-mono">{snippetTab}</span>
                  <button
                    type="button"
                    onClick={() => copyText('snippet', snippets[snippetTab])}
                    className="flex items-center gap-1 transition-colors hover:text-[var(--studio-text-primary)] cursor-pointer"
                  >
                    {copiedKey === 'snippet' ? (
                      <Check className="h-3 w-3 text-[var(--studio-success)]" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                    <span>{copiedKey === 'snippet' ? 'Copied' : 'Copy'}</span>
                  </button>
                </div>
                <pre className="overflow-x-auto bg-[var(--studio-bg-input)] p-4 font-mono text-xs leading-6 text-[var(--studio-text-primary)]">
                  <code>{snippets[snippetTab]}</code>
                </pre>
              </div>
            </section>
          </div>
        )}

        {/* TAB 3: LIVE TEST */}
        {apiTab === 'test' && (
          <section className="space-y-3">
            {onExecuteBrowserApiRequest ? (
              <div className="rounded-xl border border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] px-4 py-2.5 text-xs text-[var(--studio-success-text)]">
                <span className="font-medium">Browser OpenAI Gateway Ready:</span> Dispatches{' '}
                <code className="font-mono font-semibold">POST /v1/chat/completions</code> directly against your active loaded model ({hostedModel}) with zero server or API key.
              </div>
            ) : (
              staticMode && (
                <div className="rounded-xl border border-[var(--studio-warning-border)] bg-[var(--studio-warning-soft)] px-4 py-3 text-xs text-[var(--studio-warning-text)]">
                  <span className="font-medium">Browser-Only Static Mode:</span>{' '}
                  <code className="font-mono font-semibold">POST /api/v1/chat/completions</code>{' '}
                  requires running the optional local server (<code className="font-mono font-semibold">npm run dev</code>).
                </div>
              )
            )}
            <div className="flex items-center justify-between gap-2">
              <p className="text-xs text-[var(--studio-text-muted)]">
                Dispatch a live request to{' '}
                <span className="font-mono text-[var(--studio-text-secondary)]">
                  POST /api/v1/chat/completions
                </span>
                .
              </p>
              <label className="flex cursor-pointer items-center gap-2 text-xs text-[var(--studio-text-secondary)]">
                <input
                  type="checkbox"
                  checked={streamTest}
                  onChange={(e) => setStreamTest(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-[var(--studio-border)] bg-[var(--studio-bg-input)] accent-[var(--studio-accent)]"
                />
                <span>Stream SSE</span>
              </label>
            </div>

            <form onSubmit={handleRunTest} className="flex flex-col gap-2 sm:flex-row">
              <input
                type="text"
                value={testPrompt}
                onChange={(e) => setTestPrompt(e.target.value)}
                aria-label="Test API prompt"
                placeholder="Send a prompt…"
                className="min-w-0 flex-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3.5 py-2 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
              <button
                type="submit"
                disabled={isTesting}
                className="flex shrink-0 items-center justify-center gap-1.5 rounded-lg bg-[var(--studio-accent)] px-4 py-2 text-xs font-medium text-[var(--studio-text-on-accent)] transition-all hover:brightness-110 disabled:opacity-50 whitespace-nowrap cursor-pointer"
              >
                {isTesting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Play className="h-3.5 w-3.5" />
                )}
                <span>{isTesting ? 'Sending…' : 'Send Request'}</span>
              </button>
            </form>

            {testResponse && (
              <div className="overflow-hidden rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)]">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--studio-border-hairline)] px-3.5 py-2 font-mono text-[11px]">
                  <div className="flex items-center gap-2.5">
                    <span
                      className={
                        testResponse.status >= 200 && testResponse.status < 300
                          ? 'font-semibold text-[var(--studio-success-text)]'
                          : 'font-semibold text-[var(--studio-danger-text)]'
                      }
                    >
                      HTTP {testResponse.status || 'ERR'}
                    </span>
                    <span className="text-[var(--studio-text-subtle)]">·</span>
                    <span className="tabular-nums text-[var(--studio-text-secondary)]">
                      {testResponse.latencyMs} ms
                    </span>
                    {testResponse.rootKappa && (
                      <>
                        <span className="text-[var(--studio-text-subtle)]">·</span>
                        <span className="text-[var(--studio-accent-text)]">
                          {testResponse.rootKappa}
                        </span>
                      </>
                    )}
                  </div>
                  {testResponse.traceId && (
                    <span className="text-[var(--studio-text-muted)]">
                      trace {testResponse.traceId.slice(0, 12)}
                    </span>
                  )}
                </div>
                <pre className="max-h-72 overflow-auto bg-[var(--studio-bg-input)] p-3.5 font-mono text-[11.5px] leading-relaxed text-[var(--studio-text-primary)]">
                  <code>{testResponse.body}</code>
                </pre>
              </div>
            )}

            {plannerExecutorPairing && onChangePlannerExecutorPairing && (
              <div
                data-testid="planner-executor-pairing-card"
                className="space-y-3 rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-[var(--studio-text-primary)]">
                      Two-Phase Planner ↔ Fast Executor Model Pairing
                    </div>
                    <p className="mt-0.5 text-[11.5px] text-[var(--studio-text-muted)]">
                      Automatically route read-only Plan Mode to your Planner model and hand off approved plans to your Fast Executor model.
                    </p>
                  </div>
                  <button
                    type="button"
                    data-testid="planner-executor-toggle-btn"
                    role="switch"
                    aria-checked={plannerExecutorPairing.enabled}
                    onClick={() =>
                      onChangePlannerExecutorPairing({
                        ...plannerExecutorPairing,
                        enabled: !plannerExecutorPairing.enabled,
                      })
                    }
                    className={`rounded-full border px-3 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                      plannerExecutorPairing.enabled
                        ? 'border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)]'
                        : 'border-[var(--studio-border)] bg-[var(--studio-bg-hover)] text-[var(--studio-text-muted)]'
                    }`}
                  >
                    {plannerExecutorPairing.enabled ? 'Enabled' : 'Disabled'}
                  </button>
                </div>

                {(() => {
                  const targetOptions: Array<{ key: string; label: string }> = [
                    { key: 'hopf-local', label: 'Built-in 4D Hopf Local Engine' },
                    { key: 'converted', label: 'Loaded Browser Open-Weights Model' },
                  ];
                  for (const prof of endpointProfiles) {
                    const models = prof.models.length > 0 ? prof.models : ['default'];
                    for (const modelName of models) {
                      targetOptions.push({
                        key: `endpoint:${prof.id}:${modelName}`,
                        label: `${prof.name} · ${modelName}`,
                      });
                    }
                  }
                  return (
                    <div className="grid gap-3 sm:grid-cols-2">
                      <label className="space-y-1 text-[11px]">
                        <span className="block font-medium text-[var(--studio-text-secondary)]">
                          Planner Model (Plan Mode)
                        </span>
                        <select
                          aria-label="Planner model"
                          value={plannerExecutorPairing.plannerTargetKey}
                          onChange={(e) =>
                            onChangePlannerExecutorPairing({
                              ...plannerExecutorPairing,
                              plannerTargetKey: e.target.value,
                            })
                          }
                          className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 text-xs text-[var(--studio-text-primary)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                        >
                          {targetOptions.map((opt) => (
                            <option key={`plan-${opt.key}`} value={opt.key}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label className="space-y-1 text-[11px]">
                        <span className="block font-medium text-[var(--studio-text-secondary)]">
                          Fast Executor Model (Approve &amp; Proceed)
                        </span>
                        <select
                          aria-label="Executor model"
                          value={plannerExecutorPairing.executorTargetKey}
                          onChange={(e) =>
                            onChangePlannerExecutorPairing({
                              ...plannerExecutorPairing,
                              executorTargetKey: e.target.value,
                            })
                          }
                          className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 text-xs text-[var(--studio-text-primary)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                        >
                          {targetOptions.map((opt) => (
                            <option key={`exec-${opt.key}`} value={opt.key}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </label>
                    </div>
                  );
                })()}
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  );
}
