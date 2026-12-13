import { useEffect, useState } from 'react';
import { Check, Copy, Loader2, Play, Plus, RefreshCw, Trash2 } from 'lucide-react';
import { EndpointProfile } from '../engine/chatRuntimeLogic';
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
  onAddEndpointProfile: (name: string, baseUrl: string) => Promise<void>;
  onRemoveEndpointProfile: (id: string) => void;
  onDiscoverEndpointProfile: (id: string) => Promise<void>;
  onDiscoverAllEndpoints: () => Promise<void>;
  discoveringEndpointId: string | null;
  harnessTarget: HarnessTarget;
  onSelectEndpointModel: (target: HarnessTarget) => void;
}

const ENDPOINTS = [
  {
    method: 'POST',
    path: '/api/v1/chat/completions',
    summary: 'OpenAI Chat Completions serving the stateless 4D Hopf D11 engine (JSON + SSE).',
  },
  {
    method: 'POST',
    path: '/api/v1/responses',
    summary: 'OpenAI Responses API endpoint for modern harnesses (Ollama, DeepSeek, OpenAI SDK) with JSON + SSE.',
  },
  {
    method: 'GET',
    path: '/api/v1/models',
    summary: 'List built-in 4D Hopf runtime models (no server-side bridge or shell).',
  },
  {
    method: 'GET',
    path: '/api/v1/traces',
    summary: 'Stream recorded OpenTelemetry + UOR canonical traces from API and Studio sessions.',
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
}: ApiHarnessViewProps) {
  const [health, setHealth] = useState<HarnessHealth | null>(null);
  const [snippetTab, setSnippetTab] = useState<'curl' | 'typescript' | 'python'>('curl');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [newProfileName, setNewProfileName] = useState('');
  const [newProfileUrl, setNewProfileUrl] = useState('');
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
  const baseUrl = `${origin}/api/v1`;
  const hostedModel = loadedModelId || health?.loadedModel || 'uor-r4-hopf-local';

  const fetchHealth = () => {
    fetch('/api/v1/health', {
      headers: { 'X-Requested-With': 'uor-r4-studio' },
    })
      .then((r) => (r.ok ? r.json() : null))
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
    await onAddEndpointProfile(newProfileName.trim(), cleanUrl);
    setNewProfileName('');
    setNewProfileUrl('');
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
    <div className="min-h-0 flex-1 overflow-y-auto bg-[#0B0C10] px-6 py-8 md:px-10">
      <div className="mx-auto max-w-4xl space-y-10">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1C1F28] pb-5">
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-white">API Harness</h1>
            <p className="mt-1 text-sm text-[#8B92A0]">
              Authenticated OpenAI-compatible gateway (requires <span className="font-mono text-[#C5CBD6]">STUDIO_API_KEY</span> for external callers; prompts are never logged publicly), plus saved local browser endpoints.
            </p>
          </div>
          <button
            type="button"
            onClick={() => copyText('base', baseUrl)}
            className="flex items-center gap-2 rounded-md border border-[#242834] bg-[#12151D] px-3 py-1.5 font-mono text-xs text-[#C5CBD6] transition-colors hover:border-[#4F8BFF]/60 hover:text-white whitespace-nowrap"
          >
            {copiedKey === 'base' ? (
              <Check className="h-3.5 w-3.5 text-[#4ADE80]" />
            ) : (
              <Copy className="h-3.5 w-3.5 text-[#7AA8FF]" />
            )}
            <span className="max-w-[260px] truncate">{baseUrl}</span>
          </button>
        </div>

        {/* Quiet 3-Metric Harness Summary */}
        <div className="grid grid-cols-1 divide-y divide-[#1C1F28] rounded-lg border border-[#1E222D] bg-[#101219] sm:grid-cols-3 sm:divide-x sm:divide-y-0">
          <div className="px-4 py-3.5">
            <div className="text-xs text-[#8B92A0]">Hosted Model</div>
            <div className="mt-1 truncate font-mono text-sm font-semibold text-[#4ADE80]">
              {hostedModel}
            </div>
            <div className="mt-0.5 text-[11px] text-[#6D7483]">
              OpenAI v1 · Auth required · Prompts redacted
            </div>
          </div>
          <div className="px-4 py-3.5">
            <div className="text-xs text-[#8B92A0]">Recorded Audit Traces</div>
            <div className="mt-1 font-mono text-sm font-semibold tabular-nums text-white">
              {health?.tracesRecorded ?? 0}
            </div>
            <div className="mt-0.5 text-[11px] text-[#6D7483]">
              Shared across API calls &amp; Studio runs
            </div>
          </div>
          <div className="px-4 py-3.5">
            <div className="text-xs text-[#8B92A0]">Saved Endpoint Models</div>
            <div className="mt-1 font-mono text-sm font-semibold tabular-nums text-[#7AA8FF]">
              {totalDiscoveredModels} ready
            </div>
            <div className="mt-0.5 text-[11px] text-[#6D7483]">
              {endpointProfiles.length} saved local profile{endpointProfiles.length === 1 ? '' : 's'}
            </div>
          </div>
        </div>

        {/* Multi-Endpoint Profiles (Stored Strictly in Local Browser Storage) */}
        <section data-testid="endpoint-profiles-section" className="space-y-3">
          <div className="flex flex-wrap items-end justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-white">Saved Endpoint Profiles</h2>
              <p className="mt-0.5 text-xs text-[#8B92A0]">
                Connect directly from your browser to keyless OpenAI-compatible servers (Ollama, LM Studio, vLLM, or your RTX 4090 box). Stored only in browser localStorage—reachable models appear automatically in the chat model menu.
              </p>
            </div>
            {endpointProfiles.length > 1 && (
              <button
                type="button"
                onClick={() => void onDiscoverAllEndpoints()}
                disabled={discoveringEndpointId !== null}
                className="flex shrink-0 items-center gap-1.5 rounded-md border border-[#283144] bg-[#151A26] px-2.5 py-1.5 text-xs font-medium text-[#D2D7E0] whitespace-nowrap transition-colors hover:border-[#4F8BFF]/60 hover:text-white disabled:opacity-50"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${discoveringEndpointId === 'all' ? 'animate-spin' : ''}`}
                />
                <span>Pull All</span>
              </button>
            )}
          </div>

          {/* Add New Endpoint Form */}
          <form
            onSubmit={handleAddProfileSubmit}
            className="space-y-2.5 rounded-lg border border-[#1E222D] bg-[#101219] p-4"
          >
            <div className="flex flex-col gap-2 sm:flex-row">
              <input
                type="text"
                value={newProfileName}
                onChange={(e) => setNewProfileName(e.target.value)}
                aria-label="Endpoint profile name"
                placeholder="Label (e.g. RTX 4090 vLLM)"
                className="w-full rounded-md border border-[#232836] bg-[#0B0D12] px-3 py-1.5 text-xs text-white placeholder-[#5C6475] focus:border-[#4F8BFF] focus:outline-none sm:w-44"
              />
              <input
                type="url"
                value={newProfileUrl}
                onChange={(e) => setNewProfileUrl(e.target.value)}
                aria-label="Local OpenAI-compatible Base URL"
                placeholder="http://localhost:11434/v1"
                className="min-w-0 flex-1 rounded-md border border-[#232836] bg-[#0B0D12] px-3 py-1.5 font-mono text-xs text-white placeholder-[#5C6475] focus:border-[#4F8BFF] focus:outline-none"
              />
              <button
                type="submit"
                data-testid="add-endpoint-btn"
                disabled={!newProfileUrl.trim() || discoveringEndpointId !== null}
                className="flex shrink-0 items-center justify-center gap-1.5 rounded-md bg-[#4F8BFF] px-3.5 py-1.5 text-xs font-medium text-white whitespace-nowrap transition-colors hover:bg-[#3B7AF5] disabled:opacity-45"
              >
                <Plus className="h-3.5 w-3.5" />
                <span>Add &amp; Pull</span>
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-[11px] text-[#7A8499]">
              <span>Quick fill:</span>
              {QUICK_ENDPOINT_PRESETS.map((preset) => (
                <button
                  key={preset.url}
                  type="button"
                  onClick={() => {
                    setNewProfileName(preset.name);
                    setNewProfileUrl(preset.url);
                  }}
                  className="font-mono text-[#93B8FF] transition-colors hover:text-white"
                >
                  {preset.name}
                </button>
              ))}
            </div>
          </form>

          {/* Saved Profile List */}
          {endpointProfiles.length === 0 ? (
            <div className="rounded-lg border border-dashed border-[#1E2330] bg-[#0D1016] px-4 py-5 text-center text-xs text-[#7A8499]">
              No local endpoints saved yet. Add an Ollama, LM Studio, or vLLM base URL above to populate its models in chat.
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
                    className="space-y-2.5 rounded-lg border border-[#1E222D] bg-[#101219] p-4"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="text-xs font-semibold text-white">{profile.name}</span>
                          <span className="text-[#4B5468]">·</span>
                          <span className="truncate font-mono text-[11px] text-[#8B92A0]">
                            {profile.baseUrl}
                          </span>
                        </div>
                        <div className="mt-0.5 font-mono text-[11px] tabular-nums">
                          {profile.discovered && profile.models.length > 0 ? (
                            <span className="text-[#4ADE80]">
                              {profile.models.length} model{profile.models.length === 1 ? '' : 's'} available
                            </span>
                          ) : (
                            <span className="text-[#7A8499]">Not yet discovered</span>
                          )}
                        </div>
                      </div>

                      <div className="flex shrink-0 items-center gap-2">
                        <button
                          type="button"
                          onClick={() => void onDiscoverEndpointProfile(profile.id)}
                          disabled={isPulling}
                          className="flex items-center gap-1.5 rounded-md border border-[#283144] bg-[#151A26] px-2.5 py-1.5 text-xs font-medium text-[#D2D7E0] whitespace-nowrap transition-colors hover:border-[#4F8BFF]/60 hover:text-white disabled:opacity-50"
                        >
                          <RefreshCw className={`h-3 w-3 ${isPulling ? 'animate-spin' : ''}`} />
                          <span>Pull</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => onRemoveEndpointProfile(profile.id)}
                          aria-label={`Remove ${profile.name}`}
                          className="flex items-center gap-1 rounded-md border border-[#283144] bg-[#151A26] px-2 py-1.5 text-xs text-[#9BA2B0] whitespace-nowrap transition-colors hover:border-[#5B262C] hover:text-[#FCA5A5]"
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
                              className={`rounded border px-2.5 py-1 font-mono text-[11px] transition-colors ${
                                active
                                  ? 'border-[#4F8BFF] bg-[#1A253C] text-white'
                                  : 'border-[#232836] bg-[#141721] text-[#B4BAC6] hover:border-[#3A4766] hover:text-white'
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

        {/* Live Endpoint Directory */}
        <section className="space-y-3">
          <h2 className="text-sm font-semibold text-white">Hosted Gateway Endpoints</h2>
          <div className="divide-y divide-[#1A1D26] rounded-lg border border-[#1E222D] bg-[#101219]">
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
                <p className="text-xs text-[#8B92A0] sm:text-right">{ep.summary}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Interactive Live Endpoint Playground */}
        <section className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-white">Live Endpoint Test</h2>
              <p className="text-xs text-[#8B92A0]">
                Dispatches a real HTTP request to <span className="font-mono text-[#C5CBD6]">POST /api/v1/chat/completions</span> and records an auditable trace.
              </p>
            </div>
            <label className="flex cursor-pointer items-center gap-2 text-xs text-[#9BA2B0]">
              <input
                type="checkbox"
                checked={streamTest}
                onChange={(e) => setStreamTest(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-[#2C313E] bg-[#101219] accent-[#4F8BFF]"
              />
              <span>Stream SSE</span>
            </label>
          </div>

          <form onSubmit={handleRunTest} className="flex flex-col gap-2.5 sm:flex-row">
            <input
              type="text"
              value={testPrompt}
              onChange={(e) => setTestPrompt(e.target.value)}
              aria-label="Test API prompt"
              placeholder="Send a prompt to /api/v1/chat/completions…"
              className="min-w-0 flex-1 rounded-md border border-[#222633] bg-[#101219] px-3.5 py-2 text-xs text-white placeholder-[#626978] focus:border-[#4F8BFF] focus:outline-none"
            />
            <button
              type="submit"
              disabled={isTesting}
              className="flex shrink-0 items-center justify-center gap-1.5 rounded-md bg-[#4F8BFF] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#3B7AF5] disabled:opacity-50 whitespace-nowrap"
            >
              {isTesting ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              <span>{isTesting ? 'Calling API…' : 'Send Test Request'}</span>
            </button>
          </form>

          {testResponse && (
            <div className="overflow-hidden rounded-lg border border-[#1E222D] bg-[#0D0F14]">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1A1D26] px-3.5 py-2 font-mono text-[11px]">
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
                  <span className="text-[#6D7483]">·</span>
                  <span className="tabular-nums text-[#9BA2B0]">{testResponse.latencyMs} ms</span>
                  {testResponse.rootKappa && (
                    <>
                      <span className="text-[#6D7483]">·</span>
                      <span className="text-[#7AA8FF]">{testResponse.rootKappa}</span>
                    </>
                  )}
                </div>
                {testResponse.traceId && (
                  <span className="text-[#7A8499]">trace {testResponse.traceId.slice(0, 12)}</span>
                )}
              </div>
              <pre className="max-h-64 overflow-auto p-3.5 font-mono text-[11.5px] leading-relaxed text-[#CFD5E0]">
                <code>{testResponse.body}</code>
              </pre>
            </div>
          )}
        </section>

        {/* Client Snippets */}
        <section className="space-y-3 pb-4">
          <div className="flex items-center justify-between gap-3">
            <h2 className="text-sm font-semibold text-white">Quick Connect</h2>
            <div className="flex items-center gap-1 rounded-md bg-[#12151D] p-0.5">
              {(['curl', 'typescript', 'python'] as const).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setSnippetTab(tab)}
                  className={`rounded px-2.5 py-1 text-xs font-medium capitalize whitespace-nowrap transition-colors ${
                    snippetTab === tab
                      ? 'bg-[#222836] text-white'
                      : 'text-[#8B92A0] hover:text-white'
                  }`}
                >
                  {tab === 'curl' ? 'cURL' : tab === 'typescript' ? 'TypeScript' : 'Python'}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-hidden rounded-lg border border-[#1E222D] bg-[#0D0F14]">
            <div className="flex items-center justify-between border-b border-[#1A1D26] px-3.5 py-1.5 text-[11px] text-[#8B92A0]">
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
            <pre className="overflow-x-auto p-3.5 font-mono text-xs leading-6 text-[#DCE1EC]">
              <code>{snippets[snippetTab]}</code>
            </pre>
          </div>
        </section>
      </div>
    </div>
  );
}
