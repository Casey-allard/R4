import { useEffect, useState } from 'react';
import { Check, Copy, Loader2, Play, RefreshCw, Trash2 } from 'lucide-react';
import { BrowserEndpointState, HarnessTarget } from './CursorChatPanel';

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
  browserEndpoint: BrowserEndpointState;
  onChangeBrowserEndpointUrl: (url: string) => void;
  onDiscoverBrowserEndpoint: (urlOverride?: string) => void;
  onClearBrowserEndpoint: () => void;
  isDiscoveringEndpoint: boolean;
  harnessTarget: HarnessTarget;
  onSelectEndpointModel: (target: HarnessTarget) => void;
}

const ENDPOINTS = [
  {
    method: 'POST',
    path: '/api/v1/chat/completions',
    summary: 'Free, no-auth OpenAI-compatible chat completions serving your loaded UOR-R4 model (JSON + SSE).',
  },
  {
    method: 'GET',
    path: '/api/v1/models',
    summary: 'List the currently loaded UOR-R4 model and built-in 4D Hopf runtime.',
  },
  {
    method: 'GET',
    path: '/api/v1/traces',
    summary: 'Stream recorded OpenTelemetry + UOR canonical traces from API and Studio sessions.',
  },
] as const;

export function ApiHarnessView({
  onTraceRecorded,
  loadedModelId,
  browserEndpoint,
  onChangeBrowserEndpointUrl,
  onDiscoverBrowserEndpoint,
  onClearBrowserEndpoint,
  isDiscoveringEndpoint,
  harnessTarget,
  onSelectEndpointModel,
}: ApiHarnessViewProps) {
  const [health, setHealth] = useState<HarnessHealth | null>(null);
  const [snippetTab, setSnippetTab] = useState<'curl' | 'typescript' | 'python'>('curl');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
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
    fetch('/api/v1/health')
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

  const snippets: Record<'curl' | 'typescript' | 'python', string> = {
    curl: `curl -X POST "${baseUrl}/chat/completions" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${hostedModel}",
    "messages": [
      { "role": "user", "content": "Summarize the 4D Hopf integer serving architecture." }
    ]
  }'`,
    typescript: `import OpenAI from 'openai';

const client = new OpenAI({
  baseURL: '${baseUrl}',
  apiKey: 'not-required',
});

const response = await client.chat.completions.create({
  model: '${hostedModel}',
  messages: [{ role: 'user', content: 'Inspect the Hopf radial shell invariants.' }],
});
console.log(response.choices[0].message.content);`,
    python: `from openai import OpenAI

client = OpenAI(
    base_url="${baseUrl}",
    api_key="not-required",
)

resp = client.chat.completions.create(
    model="${hostedModel}",
    messages=[{"role": "user", "content": "Explain UOR-R4 Tsallis-16 attention."}],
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
        headers: { 'Content-Type': 'application/json' },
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

  return (
    <div className="min-h-0 flex-1 overflow-y-auto bg-[#0B0C10] px-6 py-8 md:px-10">
      <div className="mx-auto max-w-4xl space-y-10">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1C1F28] pb-5">
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-white">API Harness</h1>
            <p className="mt-1 text-sm text-[#8B92A0]">
              Free, zero-auth OpenAI-compatible gateway automatically hosting your loaded UOR-R4 model and canonical audit traces.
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
              Free · OpenAI v1 · no auth required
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
            <div className="text-xs text-[#8B92A0]">Response Audit Headers</div>
            <div className="mt-1 font-mono text-sm font-semibold text-[#7AA8FF]">
              X-UOR-Root-Kappa
            </div>
            <div className="mt-0.5 text-[11px] text-[#6D7483]">
              Attached to every completion &amp; SSE stream
            </div>
          </div>
        </div>

        {/* Browser-Local Keyless Endpoint (Saved only in the user's browser cache) */}
        <section className="space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-white">Local Browser Endpoint (No Server)</h2>
            <p className="mt-0.5 text-xs text-[#8B92A0]">
              Connect directly from your browser to any keyless OpenAI-compatible endpoint (Ollama, LM Studio, vLLM, or another UOR-R4 node). Stored only in your browser cache — never sent to any server.
            </p>
          </div>

          <div className="space-y-3 rounded-lg border border-[#1E222D] bg-[#101219] p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-white">OpenAI-Compatible Local URL</span>
              <span
                className={`font-mono text-[11px] ${
                  browserEndpoint.discovered ? 'text-[#4ADE80]' : 'text-[#8B92A0]'
                }`}
              >
                {browserEndpoint.discovered
                  ? `${browserEndpoint.models.length} models discovered`
                  : 'Browser localStorage only'}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <input
                type="url"
                value={browserEndpoint.baseUrl}
                onChange={(e) => onChangeBrowserEndpointUrl(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    onDiscoverBrowserEndpoint(browserEndpoint.baseUrl);
                  }
                }}
                aria-label="Local OpenAI-compatible Base URL"
                placeholder="http://localhost:11434/v1"
                className="min-w-0 flex-1 rounded-md border border-[#232836] bg-[#0B0D12] px-3 py-1.5 font-mono text-xs text-white placeholder-[#5C6475] focus:border-[#4F8BFF] focus:outline-none"
              />
              <button
                type="button"
                onClick={() => onDiscoverBrowserEndpoint(browserEndpoint.baseUrl)}
                disabled={isDiscoveringEndpoint || !browserEndpoint.baseUrl.trim()}
                className="flex shrink-0 items-center gap-1.5 rounded-md border border-[#283144] bg-[#151A26] px-3 py-1.5 text-xs font-medium text-[#D2D7E0] whitespace-nowrap transition-colors hover:border-[#4F8BFF]/60 hover:text-white disabled:opacity-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${isDiscoveringEndpoint ? 'animate-spin' : ''}`} />
                <span>Pull Models</span>
              </button>
              {browserEndpoint.baseUrl.trim() && (
                <button
                  type="button"
                  onClick={onClearBrowserEndpoint}
                  className="flex shrink-0 items-center gap-1.5 rounded-md border border-[#283144] bg-[#151A26] px-2.5 py-1.5 text-xs text-[#9BA2B0] whitespace-nowrap transition-colors hover:border-[#4F8BFF]/60 hover:text-white"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  <span>Clear</span>
                </button>
              )}
            </div>

            {browserEndpoint.error && (
              <div className="font-mono text-[11px] text-[#F59E0B]">{browserEndpoint.error}</div>
            )}

            {browserEndpoint.models.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {browserEndpoint.models.map((m) => {
                  const active =
                    harnessTarget.kind === 'browser-endpoint' && harnessTarget.model === m;
                  return (
                    <button
                      key={m}
                      type="button"
                      onClick={() => onSelectEndpointModel({ kind: 'browser-endpoint', model: m })}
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
        </section>

        {/* Live Endpoint Directory */}
        <section className="space-y-3">
          <h2 className="text-sm font-semibold text-white">Endpoints</h2>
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
