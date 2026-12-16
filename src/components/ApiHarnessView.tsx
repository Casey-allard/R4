import { useEffect, useState } from 'react';
import { Check, Copy, Download, Loader2, Play, Plus, Radio, RefreshCw, Trash2 } from 'lucide-react';
import { EndpointProfile } from '../engine/chatRuntimeLogic';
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
    <div className="min-h-0 flex-1 overflow-y-auto bg-[#090B0F] px-6 py-7 md:px-10">
      <div className="mx-auto max-w-3xl space-y-6">
        {/* Minimal Summary Header */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/[0.055] pb-4">
          <p className="font-mono text-[11px] tabular-nums text-[#7D879B]">
            <span className="text-[#4ADE80]">{hostedModel}</span> ·{' '}
            {Math.max(health?.tracesRecorded ?? 0, recordedTraceCount)} traces ·{' '}
            {totalDiscoveredModels + localLoadedModelCount}{' '}
            {totalDiscoveredModels + localLoadedModelCount === 1 ? 'model' : 'models'}
          </p>
          <button
            type="button"
            onClick={() => copyText('base', baseUrl)}
            className="flex items-center gap-2 rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-1.5 font-mono text-xs text-[#C5CBD6] transition-colors hover:border-white/[0.14] hover:bg-white/[0.05] hover:text-white whitespace-nowrap"
          >
            {copiedKey === 'base' ? (
              <Check className="h-3.5 w-3.5 text-[#4ADE80]" />
            ) : (
              <Copy className="h-3.5 w-3.5 text-[#7AA8FF]" />
            )}
            <span className="max-w-[240px] truncate">{baseUrl}</span>
          </button>
        </div>

        {/* Clean Segmented Sub-Tabs */}
        <div
          role="tablist"
          aria-label="API Harness sections"
          className="inline-flex items-center gap-1 rounded-xl border border-white/[0.055] bg-white/[0.02] p-1"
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
              className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                apiTab === tab.id
                  ? 'bg-white/[0.09] text-white'
                  : 'text-[#7C869A] hover:text-[#D4DCEB]'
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
              <p className="text-xs text-[#7D879B]">
                Connect directly to local OpenAI-compatible servers (Ollama, LM Studio, vLLM).
              </p>
              {endpointProfiles.length > 1 && (
                <button
                  type="button"
                  onClick={() => void onDiscoverAllEndpoints()}
                  disabled={discoveringEndpointId !== null}
                  className="flex shrink-0 items-center gap-1.5 rounded-md px-2.5 py-1 text-xs text-[#98A4BC] transition-colors hover:bg-[#141925] hover:text-white disabled:opacity-50"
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
              className="space-y-2.5 rounded-2xl border border-white/[0.055] bg-white/[0.02] p-4"
            >
              <div className="flex flex-col gap-2 sm:flex-row">
                <input
                  type="text"
                  value={newProfileName}
                  onChange={(e) => setNewProfileName(e.target.value)}
                  aria-label="Endpoint profile name"
                  placeholder="Label (e.g. wick vLLM)"
                  className="w-full rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-1.5 text-xs text-white placeholder-[#535C6E] focus:border-white/[0.18] focus:outline-none sm:w-36"
                />
                <input
                  type="url"
                  value={newProfileUrl}
                  onChange={(e) => setNewProfileUrl(e.target.value)}
                  aria-label="Local OpenAI-compatible Base URL"
                  placeholder="http://localhost:11434/v1"
                  className="min-w-0 flex-1 rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-1.5 font-mono text-xs text-white placeholder-[#535C6E] focus:border-white/[0.18] focus:outline-none"
                />
                <input
                  type="password"
                  value={newProfileApiKey}
                  onChange={(e) => setNewProfileApiKey(e.target.value)}
                  data-testid="endpoint-api-key-input"
                  aria-label="Bearer token (optional)"
                  placeholder="Bearer token (optional)"
                  autoComplete="off"
                  className="w-full rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-1.5 font-mono text-xs text-white placeholder-[#535C6E] focus:border-white/[0.18] focus:outline-none sm:w-52"
                />
                <button
                  type="submit"
                  data-testid="add-endpoint-btn"
                  disabled={!newProfileUrl.trim() || discoveringEndpointId !== null}
                  className="flex shrink-0 items-center justify-center gap-1.5 rounded-xl bg-[#E6ECF8] px-3.5 py-1.5 text-xs font-medium text-[#090B0F] transition-colors hover:bg-white disabled:opacity-45 whitespace-nowrap"
                >
                  <Plus className="h-3.5 w-3.5" />
                  <span>Add &amp; Pull</span>
                </button>
              </div>
              <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#6E778B]">
                <span>Quick fill:</span>
                {QUICK_ENDPOINT_PRESETS.map((preset) => (
                  <button
                    key={preset.url}
                    type="button"
                    onClick={() => {
                      setNewProfileName(preset.name);
                      setNewProfileUrl(preset.url);
                    }}
                    className="font-mono text-[#89B0FF] transition-colors hover:text-white"
                  >
                    {preset.name}
                  </button>
                ))}
              </div>
            </form>

            {endpointProfiles.length === 0 ? (
              <div className="rounded-2xl border border-dashed border-white/[0.06] bg-white/[0.015] px-4 py-6 text-center text-xs text-[#6E778B]">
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
                      className="space-y-2.5 rounded-2xl border border-white/[0.055] bg-white/[0.02] p-4"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="text-xs font-medium text-white">{profile.name}</span>
                            <span className="truncate font-mono text-[11px] text-[#6E778B]">
                              {profile.baseUrl}
                            </span>
                            {profile.apiKey && (
                              <span className="rounded bg-[#38BDF8]/12 px-1.5 py-0.5 font-mono text-[9.5px] text-[#7DD3FC]">
                                Bearer auth
                              </span>
                            )}
                          </div>
                          <div className="mt-0.5 font-mono text-[11px] tabular-nums">
                            {profile.discovered && profile.models.length > 0 ? (
                              <span className="text-[#4ADE80]">
                                {profile.models.length} model{profile.models.length === 1 ? '' : 's'}
                              </span>
                            ) : (
                              <span className="text-[#6E778B]">Not discovered</span>
                            )}
                          </div>
                        </div>

                        <div className="flex shrink-0 items-center gap-1">
                          <button
                            type="button"
                            onClick={() => void onDiscoverEndpointProfile(profile.id)}
                            disabled={isPulling}
                            className="flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs text-[#98A4BC] transition-colors hover:bg-[#171C28] hover:text-white disabled:opacity-50"
                          >
                            <RefreshCw className={`h-3 w-3 ${isPulling ? 'animate-spin' : ''}`} />
                            <span>Pull</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => onRemoveEndpointProfile(profile.id)}
                            aria-label={`Remove ${profile.name}`}
                            className="rounded-md p-1.5 text-[#7A8499] transition-colors hover:bg-[#221317] hover:text-[#FCA5A5]"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>

                      {profile.error && (
                        <div className="font-mono text-[11px] text-[#F59E0B]">{profile.error}</div>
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
                                className={`rounded-md px-2.5 py-1 font-mono text-[11px] transition-colors ${
                                  active
                                    ? 'bg-[#1A263E] text-white'
                                    : 'bg-[#131722] text-[#A6B0C4] hover:bg-[#192030] hover:text-white'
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
          </section>
        )}

        {/* TAB 2: GATEWAY & SNIPPETS */}
        {apiTab === 'gateway' && (
          <div className="space-y-6">
            {/* Local Loopback HTTP -> WebSocket Bridge */}
            <section
              data-testid="loopback-bridge-card"
              className="rounded-2xl border border-indigo-500/25 bg-indigo-500/[0.05] p-4 space-y-3"
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex items-center gap-2 text-xs font-semibold text-white">
                    <Radio
                      className={`h-3.5 w-3.5 ${
                        bridgeState?.status === 'connected'
                          ? 'text-[#4ADE80]'
                          : bridgeState?.status === 'connecting'
                            ? 'text-amber-300 animate-pulse'
                            : 'text-[#89B0FF]'
                      }`}
                    />
                    <span>Local Loopback Bridge (Use External CLI Harnesses with Browser Models)</span>
                  </div>
                  <p className="text-[11.5px] text-[#9AA5BA] leading-relaxed">
                    Even from <code className="font-mono text-[#D8E0EE]">casey-allard.github.io/R4/</code>, run the zero-dependency Node bridge on your machine so Cursor, Continue, Cline, OpenCode, or Python scripts call{' '}
                    <code className="font-mono text-[#D8E0EE]">{DEFAULT_BRIDGE_HTTP_URL}</code> directly against the model loaded in this tab.
                  </p>
                </div>
                <span
                  data-testid="bridge-status-badge"
                  className={`rounded-lg border px-2.5 py-1 font-mono text-[10.5px] ${
                    bridgeState?.status === 'connected'
                      ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                      : bridgeState?.status === 'error'
                        ? 'border-rose-500/30 bg-rose-500/10 text-rose-300'
                        : 'border-white/[0.08] bg-white/[0.04] text-[#9BA3B4]'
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
                  className="flex items-center gap-1.5 rounded-lg border border-white/[0.12] bg-white/[0.05] px-3 py-1.5 text-xs font-medium text-[#E6ECF8] transition-colors hover:bg-white/[0.1] hover:text-white cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5 text-[#7AA8FF]" />
                  <span>Download studio-api-bridge.mjs</span>
                </button>
                <button
                  type="button"
                  onClick={() => copyText('bridge-cmd', 'node studio-api-bridge.mjs')}
                  className="flex items-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#0B0E14] px-3 py-1.5 font-mono text-[11px] text-[#B8C4D8] hover:text-white cursor-pointer"
                >
                  {copiedKey === 'bridge-cmd' ? (
                    <Check className="h-3 w-3 text-[#4ADE80]" />
                  ) : (
                    <Copy className="h-3 w-3 text-[#7AA8FF]" />
                  )}
                  <span>node studio-api-bridge.mjs</span>
                </button>
                {bridgeState?.status === 'connected' ? (
                  <button
                    type="button"
                    data-testid="bridge-connect-btn"
                    onClick={onDisconnectBridge}
                    className="rounded-lg border border-rose-500/30 bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-500/25 cursor-pointer"
                  >
                    Disconnect Bridge
                  </button>
                ) : (
                  <button
                    type="button"
                    data-testid="bridge-connect-btn"
                    onClick={onConnectBridge}
                    className="rounded-lg bg-indigo-500 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-400 cursor-pointer"
                  >
                    {bridgeState?.status === 'connecting' ? 'Connecting…' : 'Connect ws://127.0.0.1:11435'}
                  </button>
                )}
              </div>

              {bridgeState?.lastError && (
                <div className="font-mono text-[11px] text-rose-300">{bridgeState.lastError}</div>
              )}
            </section>
            <section className="space-y-2.5">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-medium text-[#98A3B8]">Hosted Gateway Endpoints</h2>
                <span className="font-mono text-[11px] text-[#6E778B]">
                  Bearer $STUDIO_API_KEY
                </span>
              </div>
              <div className="divide-y divide-white/[0.05] rounded-2xl border border-white/[0.055] bg-white/[0.02]">
                {ENDPOINTS.map((ep) => (
                  <div
                    key={ep.path}
                    className="flex flex-col gap-1 px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:gap-4"
                  >
                    <div className="flex items-center gap-3 font-mono text-xs">
                      <span
                        className={`w-10 shrink-0 font-semibold ${
                          ep.method === 'POST' ? 'text-[#7AA8FF]' : 'text-[#4ADE80]'
                        }`}
                      >
                        {ep.method}
                      </span>
                      <span className="text-white">{ep.path}</span>
                    </div>
                    <p className="text-xs text-[#7D879B] sm:text-right">{ep.summary}</p>
                  </div>
                ))}
              </div>
            </section>

            <section className="space-y-2.5">
              <div className="flex items-center justify-between gap-3">
                <h2 className="text-xs font-medium text-[#98A3B8]">Quick Connect</h2>
                <div className="flex items-center gap-1 rounded-lg border border-white/[0.055] bg-white/[0.02] p-0.5">
                  {(['curl', 'typescript', 'python'] as const).map((tab) => (
                    <button
                      key={tab}
                      type="button"
                      onClick={() => setSnippetTab(tab)}
                      className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors ${
                        snippetTab === tab
                          ? 'bg-white/[0.09] text-white'
                          : 'text-[#7D879B] hover:text-white'
                      }`}
                    >
                      {tab === 'curl' ? 'cURL' : tab === 'typescript' ? 'TypeScript' : 'Python'}
                    </button>
                  ))}
                </div>
              </div>

              <div className="overflow-hidden rounded-2xl border border-white/[0.055] bg-white/[0.02]">
                <div className="flex items-center justify-between border-b border-white/[0.05] px-3.5 py-2 text-[11px] text-[#7D879B]">
                  <span className="font-mono">{snippetTab}</span>
                  <button
                    type="button"
                    onClick={() => copyText('snippet', snippets[snippetTab])}
                    className="flex items-center gap-1 transition-colors hover:text-white"
                  >
                    {copiedKey === 'snippet' ? (
                      <Check className="h-3 w-3 text-[#4ADE80]" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                    <span>{copiedKey === 'snippet' ? 'Copied' : 'Copy'}</span>
                  </button>
                </div>
                <pre className="overflow-x-auto p-4 font-mono text-xs leading-6 text-[#D8E0EE]">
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
              <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
                <span className="font-medium">Browser OpenAI Gateway Ready:</span> Dispatches{' '}
                <code className="font-mono text-emerald-100">POST /v1/chat/completions</code> directly against your active loaded model ({hostedModel}) with zero server or API key.
              </div>
            ) : (
              staticMode && (
                <div className="rounded-xl border border-amber-500/25 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
                  <span className="font-medium">Browser-Only Static Mode:</span>{' '}
                  <code className="font-mono text-amber-100">POST /api/v1/chat/completions</code>{' '}
                  requires running the optional local server (<code className="font-mono text-amber-100">npm run dev</code>).
                </div>
              )
            )}
            <div className="flex items-center justify-between gap-2">
              <p className="text-xs text-[#7D879B]">
                Dispatch a live request to{' '}
                <span className="font-mono text-[#B8C4D8]">POST /api/v1/chat/completions</span>.
              </p>
              <label className="flex cursor-pointer items-center gap-2 text-xs text-[#98A4BC]">
                <input
                  type="checkbox"
                  checked={streamTest}
                  onChange={(e) => setStreamTest(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-[#242B3A] bg-[#0D1017] accent-[#4F8BFF]"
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
                className="min-w-0 flex-1 rounded-lg border border-[#1B202E] bg-[#0E1118] px-3.5 py-2 text-xs text-white placeholder-[#535C6E] focus:border-[#3A4D73] focus:outline-none"
              />
              <button
                type="submit"
                disabled={isTesting}
                className="flex shrink-0 items-center justify-center gap-1.5 rounded-lg bg-[#E6ECF8] px-4 py-2 text-xs font-medium text-[#090B0F] transition-colors hover:bg-white disabled:opacity-50 whitespace-nowrap"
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
              <div className="overflow-hidden rounded-2xl border border-white/[0.055] bg-white/[0.02]">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.05] px-3.5 py-2 font-mono text-[11px]">
                  <div className="flex items-center gap-2.5">
                    <span
                      className={
                        testResponse.status >= 200 && testResponse.status < 300
                          ? 'font-semibold text-[#4ADE80]'
                          : 'font-semibold text-[#FCA5A5]'
                      }
                    >
                      HTTP {testResponse.status || 'ERR'}
                    </span>
                    <span className="text-[#545D70]">·</span>
                    <span className="tabular-nums text-[#9BA2B0]">{testResponse.latencyMs} ms</span>
                    {testResponse.rootKappa && (
                      <>
                        <span className="text-[#545D70]">·</span>
                        <span className="text-[#7AA8FF]">{testResponse.rootKappa}</span>
                      </>
                    )}
                  </div>
                  {testResponse.traceId && (
                    <span className="text-[#727C91]">trace {testResponse.traceId.slice(0, 12)}</span>
                  )}
                </div>
                <pre className="max-h-72 overflow-auto p-3.5 font-mono text-[11.5px] leading-relaxed text-[#CFD5E0]">
                  <code>{testResponse.body}</code>
                </pre>
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  );
}
