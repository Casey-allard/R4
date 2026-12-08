/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useMemo, useState } from 'react';
import { PanelLeft, Plus } from 'lucide-react';
import { INITIAL_WORKSPACE_FILES } from './data/workspaceSeed';
import {
  ChatMode,
  D11BenchmarkResult,
  GLOBAL_UOR_RUNTIME,
  LiveManifoldSnapshot,
  LiveTokenEvent,
  ProposedCodeEdit,
  StudioToolCallLog,
  WorkspaceFile,
} from './engine/d11Runtime';
import {
  RadialComparisonReport,
  run4DKeptVs2DAblatedComparison,
} from './engine/hopf';
import { OtelUorTrace } from './engine/telemetry';
import {
  runVirtualBrowserShell,
  SovereignUorR4Engine,
} from './engine/sovereignModel';
import {
  ConvertedModelStatus,
  GLOBAL_CONVERTED_MODEL_CLIENT,
} from './engine/convertedModelClient';
import { ConversionProgressEvent } from './engine/safetensorsConverter';
import { TernaryPlaneMode } from './engine/ternaryBitPlaneKernel';
import { ChatTurnMessage } from './engine/bpeTokenizer';
import {
  AgentToolCall,
  buildConvertedAgentSystemPrompt,
  parseAgentToolCalls,
} from './engine/agentToolHarness';
import { Living4DManifoldBackdrop } from './components/Living4DManifoldBackdrop';
import { CursorExplorer } from './components/CursorExplorer';
import { CursorEditor } from './components/CursorEditor';
import {
  BrowserEndpointState,
  ChatMessage,
  CursorChatPanel,
  HarnessTarget,
} from './components/CursorChatPanel';
import { HopfSidePanel } from './components/HopfSidePanel';
import { ModelsView } from './components/ModelsView';
import { TracesView } from './components/TracesView';
import { ApiHarnessView } from './components/ApiHarnessView';

type CenterView = 'agent' | 'files' | 'models' | 'traces' | 'api';
type MobilePane = 'main' | 'telemetry';

const STORAGE_MESSAGES_KEY = 'uor_r4_antigravity_messages_v5';
const LEGACY_PROVIDER_URLS_KEY = 'uor_r4_provider_base_urls_v1';
const STORAGE_BROWSER_ENDPOINT_KEY = 'uor_r4_browser_endpoint_v2';
const GLOBAL_SOVEREIGN_ENGINE = new SovereignUorR4Engine(GLOBAL_UOR_RUNTIME);

const EMPTY_BROWSER_ENDPOINT: BrowserEndpointState = {
  baseUrl: '',
  models: [],
  discovered: false,
};

function normalizeBrowserEndpointUrl(rawBase: string, suffix: '/models' | '/chat/completions'): string {
  const cleaned = rawBase.trim().replace(/\/+$/, '');
  const parsed = new URL(cleaned);
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error('Endpoint URL must start with http:// or https://.');
  }
  const cleanPath = parsed.pathname.replace(/\/+$/, '');
  const fullPath = cleanPath === '' ? `/v1${suffix}` : `${cleanPath}${suffix}`;
  return `${parsed.origin}${fullPath}`;
}

function extractEndpointModelIds(payload: unknown): string[] {
  const rawList = Array.isArray(payload)
    ? payload
    : payload && typeof payload === 'object' && Array.isArray((payload as { data?: unknown }).data)
      ? (payload as { data: unknown[] }).data
      : payload && typeof payload === 'object' && Array.isArray((payload as { models?: unknown }).models)
        ? (payload as { models: unknown[] }).models
        : [];

  const seen = new Set<string>();
  const ids: string[] = [];
  for (const entry of rawList) {
    const id =
      typeof entry === 'string'
        ? entry.trim()
        : entry && typeof entry === 'object' && typeof (entry as { id?: unknown }).id === 'string'
          ? (entry as { id: string }).id.trim()
          : '';
    if (id && !seen.has(id)) {
      seen.add(id);
      ids.push(id);
    }
  }
  return ids.slice(0, 48);
}

function loadSavedBrowserEndpoint(): BrowserEndpointState {
  try {
    window.localStorage.removeItem(LEGACY_PROVIDER_URLS_KEY);
    const raw = window.localStorage.getItem(STORAGE_BROWSER_ENDPOINT_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<BrowserEndpointState>;
      const baseUrl = typeof parsed.baseUrl === 'string' ? parsed.baseUrl : '';
      const models = Array.isArray(parsed.models)
        ? parsed.models.filter((m): m is string => typeof m === 'string')
        : [];
      return {
        baseUrl,
        models,
        discovered: Boolean(parsed.discovered && models.length > 0),
      };
    }
  } catch {
    // Ignore storage error
  }
  return { ...EMPTY_BROWSER_ENDPOINT };
}

function loadSavedMessages(): ChatMessage[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_MESSAGES_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [files, setFiles] = useState<WorkspaceFile[]>(() =>
    INITIAL_WORKSPACE_FILES.map((f) => ({ ...f }))
  );
  const [openPaths, setOpenPaths] = useState<string[]>([
    'src/engine/hopf_s3_q30.ts',
    'src/engine/d11_integer_serve.ts',
  ]);
  const [activeFilePath, setActiveFilePath] = useState<string>('src/engine/hopf_s3_q30.ts');
  const [attachedPaths, setAttachedPaths] = useState<string[]>([]);

  const [centerView, setCenterView] = useState<CenterView>('agent');
  const [mobilePane, setMobilePane] = useState<MobilePane>('main');
  const [showExplorer, setShowExplorer] = useState(true);

  const [chatMode, setChatMode] = useState<ChatMode>('agent');
  const [allowOnlineTools, setAllowOnlineTools] = useState<boolean>(true);
  const [harnessTarget, setHarnessTarget] = useState<HarnessTarget>({ kind: 'local' });
  const [browserEndpoint, setBrowserEndpoint] = useState<BrowserEndpointState>(() =>
    loadSavedBrowserEndpoint()
  );
  const [isDiscoveringEndpoint, setIsDiscoveringEndpoint] = useState<boolean>(false);

  const [convertedStatus, setConvertedStatus] = useState<ConvertedModelStatus>(() =>
    GLOBAL_CONVERTED_MODEL_CLIENT.getStatus()
  );
  const [convertProgress, setConvertProgress] = useState<ConversionProgressEvent | null>(null);
  const [isConvertingModel, setIsConvertingModel] = useState<boolean>(false);
  const [convertError, setConvertError] = useState<string | null>(null);
  const [useSparsemax, setUseSparsemax] = useState<boolean>(true);
  const [useSpeculativeD11, setUseSpeculativeD11] = useState<boolean>(true);

  const [messages, setMessages] = useState<ChatMessage[]>(() => loadSavedMessages());
  const [isGenerating, setIsGenerating] = useState(false);
  const [recentToolCalls, setRecentToolCalls] = useState<StudioToolCallLog[]>([]);

  const [preserve4DFiber, setPreserve4DFiber] = useState<boolean>(true);
  const [manifold, setManifold] = useState<LiveManifoldSnapshot>(() =>
    GLOBAL_UOR_RUNTIME.getLatestManifold()
  );
  const [traces, setTraces] = useState<readonly OtelUorTrace[]>(() =>
    GLOBAL_UOR_RUNTIME.getTraces()
  );
  const [pulseCounter, setPulseCounter] = useState(0);

  const [benchmarkResult, setBenchmarkResult] = useState<D11BenchmarkResult | null>(null);
  const [radialReport] = useState<RadialComparisonReport>(() =>
    run4DKeptVs2DAblatedComparison(Array.from({ length: 32 }, (_, i) => 260 + i * 7))
  );
  const [cliffordVersion, setCliffordVersion] = useState(0);
  const [liveBackdropTokens, setLiveBackdropTokens] = useState<readonly LiveTokenEvent[]>([]);
  const [activeStreamPhase, setActiveStreamPhase] = useState<
    'thinking' | 'tool' | 'streaming' | 'done'
  >('done');

  const recordTraceToServer = useCallback((trace: OtelUorTrace | undefined) => {
    if (!trace) return;
    fetch('/api/v1/traces', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ trace }),
    }).catch(() => {});
  }, []);

  const persistBrowserEndpoint = useCallback((next: BrowserEndpointState) => {
    try {
      if (!next.baseUrl.trim() && next.models.length === 0) {
        window.localStorage.removeItem(STORAGE_BROWSER_ENDPOINT_KEY);
      } else {
        window.localStorage.setItem(
          STORAGE_BROWSER_ENDPOINT_KEY,
          JSON.stringify({
            baseUrl: next.baseUrl,
            models: next.models,
            discovered: next.discovered,
          })
        );
      }
    } catch {
      // Ignore storage error
    }
  }, []);

  const handleChangeBrowserEndpointUrl = useCallback(
    (url: string) => {
      setBrowserEndpoint((prev) => {
        const next: BrowserEndpointState = { ...prev, baseUrl: url, error: undefined };
        persistBrowserEndpoint(next);
        return next;
      });
    },
    [persistBrowserEndpoint]
  );

  const handleClearBrowserEndpoint = useCallback(() => {
    setBrowserEndpoint({ ...EMPTY_BROWSER_ENDPOINT });
    setHarnessTarget((prev) => (prev.kind === 'browser-endpoint' ? { kind: 'local' } : prev));
    try {
      window.localStorage.removeItem(STORAGE_BROWSER_ENDPOINT_KEY);
      window.localStorage.removeItem(LEGACY_PROVIDER_URLS_KEY);
    } catch {
      // Ignore
    }
  }, []);

  const handleDiscoverBrowserEndpoint = useCallback(
    async (urlOverride?: string) => {
      const targetUrl = (urlOverride ?? browserEndpoint.baseUrl).trim();
      if (!targetUrl) return;
      setIsDiscoveringEndpoint(true);
      try {
        const modelsUrl = normalizeBrowserEndpointUrl(targetUrl, '/models');
        const res = await fetch(modelsUrl, {
          method: 'GET',
          signal: AbortSignal.timeout(10000),
        });
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} from ${modelsUrl}`);
        }
        const payload = (await res.json()) as unknown;
        const models = extractEndpointModelIds(payload);
        if (models.length === 0) {
          throw new Error(`No models returned from ${modelsUrl}`);
        }
        const next: BrowserEndpointState = {
          baseUrl: targetUrl,
          models,
          discovered: true,
        };
        setBrowserEndpoint(next);
        persistBrowserEndpoint(next);
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : 'Could not reach endpoint directly from browser (check URL and CORS).';
        setBrowserEndpoint((prev) => ({
          ...prev,
          baseUrl: targetUrl,
          discovered: false,
          error: message,
        }));
      } finally {
        setIsDiscoveringEndpoint(false);
      }
    },
    [browserEndpoint.baseUrl, persistBrowserEndpoint]
  );

  // Bootstrap workspace files and initial 4D Hopf state
  useEffect(() => {
    let active = true;
    const bootstrap = async () => {
      let loadedFiles: WorkspaceFile[] = INITIAL_WORKSPACE_FILES.map((f) => ({ ...f }));
      try {
        const wsRes = await fetch('/api/workspace/files').catch(() => null);
        if (wsRes && wsRes.ok) {
          const data = (await wsRes.json()) as { files?: WorkspaceFile[] };
          if (Array.isArray(data.files) && data.files.length > 0) {
            loadedFiles = data.files;
            if (active) setFiles(loadedFiles);
          }
        }
      } catch {
        // Offline fallback
      }
      if (!active) return;

      GLOBAL_UOR_RUNTIME.indexWorkspace(loadedFiles);
      const bootReport = GLOBAL_UOR_RUNTIME.runD11ForwardPass(
        'Initialize UOR-R4 4D Hopf manifold and local workspace'
      );
      const initialBench = GLOBAL_UOR_RUNTIME.runThroughputBenchmark(10000);
      setManifold(bootReport.manifold);
      setTraces([...GLOBAL_UOR_RUNTIME.getTraces()]);
      setBenchmarkResult(initialBench);
      setCliffordVersion((v) => v + 1);
      setPulseCounter((c) => c + 1);
    };
    bootstrap();
    return () => {
      active = false;
    };
  }, []);

  // Subscribe to Converted UOR-R4 Web Worker & auto-restore cached checkpoint
  useEffect(() => {
    const unsubStatus = GLOBAL_CONVERTED_MODEL_CLIENT.onStatus((st) => {
      setConvertedStatus(st);
    });
    const unsubProg = GLOBAL_CONVERTED_MODEL_CLIENT.onProgress((ev) => {
      setConvertProgress(ev);
    });
    GLOBAL_CONVERTED_MODEL_CLIENT.restoreOfflineModel().catch(() => {});
    return () => {
      unsubStatus();
      unsubProg();
    };
  }, []);

  // Automatically expose any loaded browser .uor-r4 model (Qwen2.5 / Gemma-4) on /api/v1/chat/completions
  useEffect(() => {
    if (!convertedStatus.loaded || !convertedStatus.config) return;
    const cfg = convertedStatus.config;
    const backend = convertedStatus.backend ?? 'wasm-popcnt-4x';
    const qs = new URLSearchParams({
      model: cfg.modelId,
      planes: String(cfg.numPlanes),
      backend,
    });
    const es = new EventSource(`/api/v1/bridge/stream?${qs.toString()}`);

    const handleCompletion: EventListener = (rawEv: Event) => {
      const ev = rawEv as MessageEvent<string>;
      let jobId = '';
      (async () => {
        try {
          const payload = JSON.parse(ev.data) as {
            jobId: string;
            messages: ChatTurnMessage[];
            maxTokens?: number;
          };
          jobId = payload.jobId;
          const result = await GLOBAL_CONVERTED_MODEL_CLIENT.generateChat(payload.messages, {
            maxNewTokens: payload.maxTokens ?? 256,
            temperature: 0.45,
            useEpanechnikovSparsemax: useSparsemax,
            preserve4DHopfFiber: preserve4DFiber,
            useSpeculativeD11,
            onToken: (tokEv) => {
              fetch('/api/v1/bridge/chunk', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ jobId, delta: tokEv.piece }),
              }).catch(() => {});
              setManifold((prev) => ({
                ...prev,
                s3: tokEv.hopf.q,
                baseS2: tokEv.hopf.base,
                fiberU1: [tokEv.hopf.fiberCos, tokEv.hopf.fiberSin],
                fiberPhaseRad: Math.atan2(tokEv.hopf.fiberSin, tokEv.hopf.fiberCos),
                radialShell: tokEv.radialShell,
                cl06Frame: tokEv.cl06Frame,
                tokensPerSec: Math.round(tokEv.tokensPerSec),
                stepCount: prev.stepCount + 1,
              }));
              setPulseCounter((c) => c + 1);
            },
          });
          await fetch('/api/v1/bridge/complete', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              jobId,
              text: result.text,
              tokens: result.generatedTokens,
              tokPerSec: result.tokensPerSec,
            }),
          });
        } catch (err) {
          if (jobId) {
            fetch('/api/v1/bridge/complete', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                jobId,
                error: err instanceof Error ? err.message : 'Loaded model inference failed',
              }),
            }).catch(() => {});
          }
        }
      })();
    };

    es.addEventListener('completion', handleCompletion);
    return () => {
      es.removeEventListener('completion', handleCompletion);
      es.close();
    };
  }, [
    convertedStatus.loaded,
    convertedStatus.config,
    convertedStatus.backend,
    preserve4DFiber,
    useSparsemax,
    useSpeculativeD11,
  ]);

  // Persist compact chat history locally
  useEffect(() => {
    try {
      const compact = messages.slice(-24).map((m) => ({
        id: m.id,
        role: m.role,
        content: m.content,
        mode: m.mode,
        engineLabel: m.engineLabel,
        attachedPaths: m.attachedPaths,
        toolCalls: m.toolCalls,
        timestamp: m.timestamp,
      }));
      window.localStorage.setItem(STORAGE_MESSAGES_KEY, JSON.stringify(compact));
    } catch {
      // Ignore storage quota errors
    }
  }, [messages]);

  const openFiles = useMemo(
    () =>
      openPaths
        .map((p) => files.find((f) => f.path === p))
        .filter((f): f is WorkspaceFile => f !== undefined),
    [openPaths, files]
  );

  const activeFile = useMemo(
    () => files.find((f) => f.path === activeFilePath) ?? null,
    [files, activeFilePath]
  );

  const cliffordFacts = useMemo(() => {
    void cliffordVersion;
    return GLOBAL_UOR_RUNTIME.cliffordStore.listAll();
  }, [cliffordVersion]);

  const activeModelLabel = useMemo(() => {
    if (harnessTarget.kind === 'browser-endpoint') return harnessTarget.model;
    if (convertedStatus.loaded && convertedStatus.config) {
      return convertedStatus.config.modelId.split('/').pop() ?? convertedStatus.config.modelId;
    }
    return '4D Hopf Local';
  }, [harnessTarget, convertedStatus]);

  const syncFileToLinuxWorkspace = useCallback((path: string, content: string) => {
    fetch('/api/workspace/write', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path, content }),
    }).catch(() => {});
  }, []);

  const handleSelectFile = useCallback((path: string) => {
    setActiveFilePath(path);
    setOpenPaths((prev) => (prev.includes(path) ? prev : [...prev, path]));
    setCenterView('files');
    setMobilePane('main');
  }, []);

  const handleCloseTab = useCallback(
    (path: string) => {
      setOpenPaths((prev) => {
        const next = prev.filter((p) => p !== path);
        if (activeFilePath === path) {
          setActiveFilePath(next[next.length - 1] ?? '');
        }
        return next;
      });
    },
    [activeFilePath]
  );

  const handleCreateFile = useCallback(
    (path: string) => {
      if (files.some((f) => f.path === path)) {
        handleSelectFile(path);
        return;
      }
      const language: WorkspaceFile['language'] = path.endsWith('.rs')
        ? 'rust'
        : path.endsWith('.md')
          ? 'markdown'
          : path.endsWith('.json')
            ? 'json'
            : 'typescript';
      const content = `/**\n * Created in UOR-R4 (${manifold.uorAddress})\n */\n\nexport function step(input: Int32Array): Int32Array {\n  return input;\n}\n`;
      const created: WorkspaceFile = { path, language, modified: true, content };
      const updated = [...files, created];
      setFiles(updated);
      syncFileToLinuxWorkspace(path, content);
      GLOBAL_UOR_RUNTIME.indexWorkspace(updated);
      setCliffordVersion((v) => v + 1);
      handleSelectFile(path);
    },
    [files, handleSelectFile, manifold.uorAddress, syncFileToLinuxWorkspace]
  );

  const handleChangeFileContent = useCallback(
    (path: string, newContent: string) => {
      setFiles((prev) => {
        const exists = prev.some((f) => f.path === path);
        const next = exists
          ? prev.map((f) => (f.path === path ? { ...f, content: newContent, modified: true } : f))
          : [
              ...prev,
              {
                path,
                language: path.endsWith('.rs')
                  ? 'rust'
                  : path.endsWith('.md')
                    ? 'markdown'
                    : path.endsWith('.json')
                      ? 'json'
                      : 'typescript',
                content: newContent,
                modified: true,
              } as WorkspaceFile,
            ];
        GLOBAL_UOR_RUNTIME.indexWorkspace(next);
        return next;
      });
      syncFileToLinuxWorkspace(path, newContent);
      setCliffordVersion((v) => v + 1);
    },
    [syncFileToLinuxWorkspace]
  );

  const handleToggleAttachFile = useCallback((path: string) => {
    setAttachedPaths((prev) =>
      prev.includes(path) ? prev.filter((p) => p !== path) : [...prev, path]
    );
  }, []);

  const handleToggle4DFiber = useCallback((nextVal?: boolean) => {
    setPreserve4DFiber((prev) => {
      const resolved = typeof nextVal === 'boolean' ? nextVal : !prev;
      GLOBAL_UOR_RUNTIME.preserve4DRadialFiber = resolved;
      const step = GLOBAL_UOR_RUNTIME.runD11ForwardPass(
        resolved ? 'Enable 4D Kept-Fibre Hopf stacking' : 'Enable 2D Ablated control'
      );
      setManifold(step.manifold);
      setTraces([...GLOBAL_UOR_RUNTIME.getTraces()]);
      setPulseCounter((c) => c + 1);
      return resolved;
    });
  }, []);

  const handleResetManifold = useCallback(() => {
    GLOBAL_UOR_RUNTIME.hopfStack.reset();
    GLOBAL_UOR_RUNTIME.holonomy.reset();
    const report = GLOBAL_UOR_RUNTIME.runD11ForwardPass('Reset 4D Hopf trail');
    setManifold(report.manifold);
    setTraces([...GLOBAL_UOR_RUNTIME.getTraces()]);
    setPulseCounter((c) => c + 1);
  }, []);

  const handleRunBenchmark = useCallback((tokenCount: number) => {
    const bench = GLOBAL_UOR_RUNTIME.runThroughputBenchmark(tokenCount);
    setBenchmarkResult(bench);
    setManifold({ ...GLOBAL_UOR_RUNTIME.getLatestManifold(), tokensPerSec: bench.tokensPerSec });
    setPulseCounter((c) => c + 1);
  }, []);

  // Model conversion / upload / cache handlers
  const handleConvertPreset = useCallback(async (repoId: string, numPlanes: TernaryPlaneMode) => {
    setConvertError(null);
    setIsConvertingModel(true);
    setConvertProgress({
      phase: 'downloading',
      message: `Starting conversion of ${repoId.split('/').pop()}…`,
      percent: 2,
    });
    try {
      await GLOBAL_CONVERTED_MODEL_CLIENT.convertAndLoadHfModel(repoId, numPlanes);
      setHarnessTarget({ kind: 'local' });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (!msg.toLowerCase().includes('abort')) {
        setConvertError(msg);
      }
    } finally {
      setIsConvertingModel(false);
    }
  }, []);

  const handleAbortConvert = useCallback(() => {
    GLOBAL_CONVERTED_MODEL_CLIENT.abort();
    setIsConvertingModel(false);
    setConvertProgress(null);
  }, []);

  const handleExportConvertedBinary = useCallback(async () => {
    try {
      const { filename, buffer } = await GLOBAL_CONVERTED_MODEL_CLIENT.exportBinary();
      const blob = new Blob([buffer], { type: 'application/octet-stream' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      // Export failed
    }
  }, []);

  const handleImportConvertedBinary = useCallback(async (file: File) => {
    setConvertError(null);
    setIsConvertingModel(true);
    try {
      const buf = await file.arrayBuffer();
      await GLOBAL_CONVERTED_MODEL_CLIENT.importLocalBinary(buf);
      setHarnessTarget({ kind: 'local' });
    } catch (err) {
      setConvertError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsConvertingModel(false);
    }
  }, []);

  const handleClearConvertedCache = useCallback(async () => {
    await GLOBAL_CONVERTED_MODEL_CLIENT.clearOfflineCache();
    setConvertProgress(null);
  }, []);

  const handleStopGenerating = useCallback(() => {
    GLOBAL_CONVERTED_MODEL_CLIENT.abort();
    setIsGenerating(false);
    setActiveStreamPhase('done');
  }, []);

  const handleNewSession = useCallback(() => {
    setMessages([]);
    setRecentToolCalls([]);
    setLiveBackdropTokens([]);
    GLOBAL_CONVERTED_MODEL_CLIENT.resetConversation().catch(() => {});
    setCenterView('agent');
    setMobilePane('main');
  }, []);

  // Unified Agent Message Handler:
  // Path 0: Direct browser-local OpenAI-compatible endpoint (zero central server)
  // Path 1: Loaded Local .uor-r4 Model (Qwen2.5-1.5B or Gemma-4 E4B)
  // Path 2: Built-in 4D Hopf Local Agent with silent Linux sandbox & workspace tools
  const handleSendMessage = useCallback(
    async (text: string, overrideMode?: ChatMode) => {
      const effectiveMode = overrideMode ?? chatMode;
      const nowLabel = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      const turnStartMs = performance.now();
      const userMsgId = `u-${Date.now()}`;
      const assistantMsgId = `a-${Date.now() + 1}`;
      const isBrowserEndpoint = harnessTarget.kind === 'browser-endpoint';
      const useConverted =
        !isBrowserEndpoint && Boolean(convertedStatus.loaded && convertedStatus.config);

      const userMsg: ChatMessage = {
        id: userMsgId,
        role: 'user',
        content: text,
        mode: effectiveMode,
        attachedPaths: [...attachedPaths],
        timestamp: nowLabel,
      };

      const placeholderAssistant: ChatMessage = {
        id: assistantMsgId,
        role: 'assistant',
        content: '',
        mode: effectiveMode,
        engineLabel: isBrowserEndpoint
          ? harnessTarget.model
          : useConverted
            ? 'converted-uor-r4'
            : '4d-hopf-local',
        thoughtText: '',
        liveTokens: [],
        toolCalls: [],
        isStreaming: true,
        streamPhase: 'thinking',
        streamStats: {
          elapsedMs: 0,
          streamedTokens: 0,
          streamTokPerSec: 0,
          d11IngestTokPerSec: benchmarkResult?.tokensPerSec ?? manifold.tokensPerSec,
          d11ComputeUs: 0,
          modelName: activeModelLabel,
        },
        timestamp: nowLabel,
      };

      setMessages((prev) => [...prev, userMsg, placeholderAssistant]);
      setIsGenerating(true);
      setActiveStreamPhase('thinking');
      setLiveBackdropTokens([]);

      const updateAssistant = (updater: (msg: ChatMessage) => ChatMessage) => {
        setMessages((prev) => prev.map((m) => (m.id === assistantMsgId ? updater(m) : m)));
      };

      const attached = files.filter((f) => attachedPaths.includes(f.path));

      // Path 0: Direct browser fetch to user's local keyless OpenAI-compatible endpoint
      if (isBrowserEndpoint) {
        try {
          if (!browserEndpoint.baseUrl.trim()) {
            throw new Error('No local endpoint URL configured.');
          }
          const chatUrl = normalizeBrowserEndpointUrl(browserEndpoint.baseUrl, '/chat/completions');
          const contextSnippet = attached
            .map((f) => `File: ${f.path}\n\`\`\`\n${f.content.slice(0, 1800)}\n\`\`\``)
            .join('\n\n');

          const historyPayload = [
            {
              role: 'system',
              content:
                'You are running inside the UOR-R4 Studio workspace. Give clear, concise, direct answers.' +
                (contextSnippet ? `\n\nAttached workspace files:\n${contextSnippet}` : ''),
            },
            ...messages
              .filter((m) => !m.isError && m.content.trim().length > 0)
              .slice(-10)
              .map((m) => ({ role: m.role, content: m.content.slice(0, 2000) })),
            { role: 'user', content: text },
          ];

          const res = await fetch(chatUrl, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              model: harnessTarget.model,
              messages: historyPayload,
              max_tokens: 1024,
            }),
            signal: AbortSignal.timeout(45000),
          });

          if (!res.ok) {
            const errText = (await res.text()).slice(0, 300);
            throw new Error(`Endpoint HTTP ${res.status}: ${errText}`);
          }

          const data = (await res.json()) as {
            choices?: Array<{ message?: { content?: string; reasoning_content?: string } }>;
          };

          const replyText = data.choices?.[0]?.message?.content ?? '';
          const reasoningText = data.choices?.[0]?.message?.reasoning_content ?? '';
          if (!replyText) {
            throw new Error('Endpoint returned an empty completion.');
          }

          const live = GLOBAL_UOR_RUNTIME.ingestStreamChunkLive(replyText, 'distill');
          const traceReport = GLOBAL_UOR_RUNTIME.runD11ForwardPass(replyText.slice(0, 256));
          const elapsedMs = Math.max(1, Math.round(performance.now() - turnStartMs));

          setManifold(traceReport.manifold);
          setLiveBackdropTokens(live.events.slice(-16));
          setTraces([...GLOBAL_UOR_RUNTIME.getTraces()]);
          setPulseCounter((c) => c + 1);

          const thoughtSummary = [
            `Direct browser request -> ${harnessTarget.model}`,
            `Root κ: ${traceReport.trace.rootKappa}`,
            ...(reasoningText ? ['', reasoningText] : []),
          ].join('\n');

          updateAssistant((msg) => ({
            ...msg,
            content: replyText,
            thoughtText: thoughtSummary,
            stepReport: traceReport,
            liveTokens: live.events.slice(-24),
            isStreaming: false,
            streamPhase: 'done',
            streamStats: {
              elapsedMs,
              streamedTokens: live.events.length,
              streamTokPerSec: live.d11TokensPerSec,
              d11IngestTokPerSec: live.d11TokensPerSec,
              d11ComputeUs: live.d11ComputeUs,
              modelName: harnessTarget.model,
            },
          }));
          setActiveStreamPhase('done');
        } catch (err) {
          const message = err instanceof Error ? err.message : 'Local endpoint request failed.';
          updateAssistant((msg) => ({
            ...msg,
            content: message,
            isError: true,
            isStreaming: false,
            streamPhase: 'done',
          }));
          setActiveStreamPhase('done');
        } finally {
          setIsGenerating(false);
        }
        return;
      }

      // Path 1: Loaded Converted Open-Weights .uor-r4 Model (Qwen2.5-1.5B or Gemma-4 E4B)
      if (useConverted && convertedStatus.config) {
        try {
          const cfg = convertedStatus.config;
          const backendId = convertedStatus.backend ?? 'wasm-popcnt-4x';
          const wantsCodeContext =
            effectiveMode === 'edit' ||
            attachedPaths.length > 0 ||
            /@\w|\.ts\b|\.rs\b|hopf_s3|workspace|active file|codebase|editor|refactor/i.test(text);
          const systemPrompt = buildConvertedAgentSystemPrompt({
            modelId: cfg.modelId,
            backend: backendId,
            mode: effectiveMode,
            allowOnlineTools,
            activeFile:
              wantsCodeContext && activeFile
                ? { path: activeFile.path, content: activeFile.content }
                : null,
            filePaths: files.map((f) => f.path),
          });

          const priorTurns: ChatTurnMessage[] = messages
            .filter((m) => !m.isError && m.content.trim().length > 0)
            .slice(-6)
            .map((m) => ({ role: m.role, content: m.content.slice(0, 500) }));

          const chatHistory: ChatTurnMessage[] = [
            { role: 'system', content: systemPrompt },
            ...priorTurns,
            { role: 'user', content: text },
          ];

          const backendLabel =
            backendId === 'webgpu-popcnt' ? 'WebGPU countOneBits' : 'WASM SIMD128 1024-bit';
          const thoughtHeader = `${cfg.modelId.split('/').pop()} · ${cfg.numPlanes}-plane Z/256Z · ${backendLabel}`;

          updateAssistant((msg) => ({
            ...msg,
            thoughtText: `${thoughtHeader}\nPrefilling KV cache…`,
            streamPhase: 'thinking',
          }));

          const executeConvertedTool = async (
            call: AgentToolCall
          ): Promise<{ log: StudioToolCallLog; edit?: ProposedCodeEdit }> => {
            const t0 = performance.now();
            const args = call.arguments;
            if (call.name === 'linux_exec') {
              const command = String(args.command ?? '').trim() || 'ls -la';
              try {
                const res = await fetch('/api/linux/exec', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ command, cwd: '.' }),
                });
                if (res.ok) {
                  const data = (await res.json()) as {
                    stdout?: string;
                    stderr?: string;
                    exitCode?: number;
                  };
                  const out =
                    [data.stdout?.trimEnd(), data.stderr?.trimEnd()].filter(Boolean).join('\n') ||
                    `(exit ${data.exitCode ?? 0})`;
                  return {
                    log: {
                      name: 'linux_exec',
                      args: { command },
                      ok: (data.exitCode ?? 0) === 0,
                      output: out.slice(0, 1400),
                      durationMs: Math.max(1, Math.round(performance.now() - t0)),
                    },
                  };
                }
              } catch {
                // Offline fallback
              }
              const virt = runVirtualBrowserShell(command, files);
              const out = [virt.stdout, virt.stderr].filter(Boolean).join('\n') || '(ok)';
              return {
                log: {
                  name: 'linux_exec',
                  args: { command },
                  ok: virt.exitCode === 0,
                  output: out.slice(0, 1400),
                  durationMs: Math.max(1, Math.round(performance.now() - t0)),
                },
              };
            }

            if (call.name === 'web_search') {
              const query = String(args.query ?? '').trim();
              if (!allowOnlineTools) {
                return {
                  log: {
                    name: 'web_search',
                    args: { query },
                    ok: false,
                    output: 'Offline mode active. Enable Web in the composer bar to search.',
                    durationMs: 1,
                  },
                };
              }
              try {
                const res = await fetch('/api/net/search', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ query }),
                });
                if (res.ok) {
                  const data = (await res.json()) as {
                    ok: boolean;
                    summary: string;
                    sources?: { title: string; url: string; snippet: string }[];
                  };
                  const lines = [
                    data.summary,
                    ...(data.sources ?? [])
                      .slice(0, 4)
                      .map((s) => `- ${s.title} (${s.url}): ${s.snippet}`),
                  ]
                    .filter(Boolean)
                    .join('\n');
                  return {
                    log: {
                      name: 'web_search',
                      args: { query },
                      ok: data.ok,
                      output: (lines || 'No results returned.').slice(0, 1400),
                      durationMs: Math.max(1, Math.round(performance.now() - t0)),
                    },
                  };
                }
              } catch {
                // Offline
              }
              return {
                log: {
                  name: 'web_search',
                  args: { query },
                  ok: false,
                  output: 'Network unavailable.',
                  durationMs: Math.max(1, Math.round(performance.now() - t0)),
                },
              };
            }

            if (call.name === 'github_fetch' || call.name === 'github_clone') {
              const repo = String(args.repo ?? '').trim();
              if (!allowOnlineTools) {
                return {
                  log: {
                    name: call.name,
                    args: { repo },
                    ok: false,
                    output: 'Offline mode active. Enable Web in the composer bar.',
                    durationMs: 1,
                  },
                };
              }
              try {
                const endpoint =
                  call.name === 'github_clone' ? '/api/net/github-clone' : '/api/net/github';
                const res = await fetch(endpoint, {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ repo, maxFiles: Number(args.maxFiles ?? 12) }),
                });
                if (res.ok) {
                  const data = (await res.json()) as {
                    ok: boolean;
                    summary?: string;
                    description?: string;
                    downloaded?: string[];
                    files?: WorkspaceFile[];
                  };
                  if (call.name === 'github_clone' && Array.isArray(data.files) && data.files.length > 0) {
                    setFiles(data.files);
                    GLOBAL_UOR_RUNTIME.indexWorkspace(data.files);
                    if (data.downloaded && data.downloaded.length > 0) {
                      const first = data.downloaded[0];
                      setActiveFilePath(first);
                      setOpenPaths((prev) => (prev.includes(first) ? prev : [...prev, first]));
                    }
                  }
                  const out = data.summary || data.description || `Fetched ${repo}`;
                  return {
                    log: {
                      name: call.name,
                      args: { repo },
                      ok: data.ok,
                      output: out.slice(0, 1400),
                      durationMs: Math.max(1, Math.round(performance.now() - t0)),
                    },
                  };
                }
              } catch {
                // Offline
              }
              return {
                log: {
                  name: call.name,
                  args: { repo },
                  ok: false,
                  output: 'GitHub request failed.',
                  durationMs: Math.max(1, Math.round(performance.now() - t0)),
                },
              };
            }

            if (call.name === 'workspace_list') {
              return {
                log: {
                  name: 'workspace_list',
                  args: {},
                  ok: true,
                  output: files.map((f) => f.path).join('\n'),
                  durationMs: 1,
                },
              };
            }

            if (call.name === 'workspace_read') {
              const reqPath = String(args.path ?? '').trim();
              const match =
                files.find((f) => f.path === reqPath) ??
                files.find((f) => f.path.endsWith(reqPath));
              return {
                log: {
                  name: 'workspace_read',
                  args: { path: reqPath },
                  ok: Boolean(match),
                  output: match
                    ? match.content.slice(0, 1400)
                    : `File not found: ${reqPath}`,
                  durationMs: 1,
                },
              };
            }

            if (call.name === 'workspace_write') {
              const reqPath = String(args.path ?? activeFile?.path ?? 'src/new_file.ts').trim();
              const newContent = String(args.content ?? '');
              const existing = files.find((f) => f.path === reqPath);
              const origContent = existing?.content ?? '';
              const origLines = origContent ? origContent.split('\n').length : 0;
              const nextLines = newContent ? newContent.split('\n').length : 0;
              const proposed: ProposedCodeEdit = {
                filePath: reqPath,
                originalContent: origContent,
                proposedContent: newContent,
                summary: `Prepared update to ${reqPath}`,
                addedLines: Math.max(1, nextLines - origLines + 1),
                removedLines: Math.max(0, origLines - nextLines),
                uorAddress: manifold.uorAddress,
              };
              return {
                log: {
                  name: 'workspace_write',
                  args: { path: reqPath },
                  ok: true,
                  output: `Prepared update for ${reqPath} (${nextLines} lines).`,
                  durationMs: 1,
                },
                edit: proposed,
              };
            }

            const rawView = String(args.view ?? 'agent').toLowerCase();
            const mappedView: CenterView =
              rawView === 'files' || rawView === 'editor'
                ? 'files'
                : rawView === 'models'
                  ? 'models'
                  : rawView === 'traces'
                    ? 'traces'
                    : rawView === 'api'
                      ? 'api'
                      : 'agent';
            setCenterView(mappedView);
            return {
              log: {
                name: 'studio_view',
                args: { view: mappedView },
                ok: true,
                output: `Switched view to ${mappedView}.`,
                durationMs: 1,
              },
            };
          };

          const MAX_AGENT_ROUNDS = effectiveMode === 'ask' ? 1 : 3;
          let accumLive: LiveTokenEvent[] = [];
          let accumToolLogs: StudioToolCallLog[] = [];
          let latestProposedEdit: ProposedCodeEdit | undefined;
          let finalReplyText = '';
          let totalGeneratedTokens = 0;
          let totalPopOps = 0;
          let lastTokPerSec = 0;
          let lastCachedPrefill = 0;
          let lastComputedPrefill = 0;
          let lastBackend = backendId;
          let totalSpecDrafted = 0;
          let totalSpecAccepted = 0;

          for (let round = 0; round < MAX_AGENT_ROUNDS; round++) {
            let roundRaw = '';
            const genResult = await GLOBAL_CONVERTED_MODEL_CLIENT.generateChat(chatHistory, {
              maxNewTokens: 260,
              temperature: 0.45,
              useEpanechnikovSparsemax: useSparsemax,
              preserve4DHopfFiber: preserve4DFiber,
              useSpeculativeD11,
              onPrefill: (done, total, cachedPrefix) => {
                const cacheNote = cachedPrefix > 0 ? ` (${cachedPrefix} KV-cached)` : '';
                updateAssistant((msg) => ({
                  ...msg,
                  thoughtText: `${thoughtHeader}\nPrefill ${done}/${total}${cacheNote}…`,
                  streamPhase: 'thinking',
                }));
              },
              onToken: (ev) => {
                roundRaw += ev.piece;
                const phaseDeg = Math.round(
                  (Math.atan2(ev.hopf.fiberSin, ev.hopf.fiberCos) * 180) / Math.PI
                );
                const cellHex = `0x${(ev.tokenId & 0xff).toString(16).padStart(2, '0')}`;
                const cleanPiece = ev.piece.replace(/\n/g, '↵') || '·';
                const tokenEv: LiveTokenEvent = {
                  tokenId: ev.tokenId,
                  piece: cleanPiece,
                  cellHex,
                  cl06Frame: ev.cl06Frame,
                  radialShell: ev.radialShell,
                  phaseDeg,
                  kind: 'decode',
                };
                accumLive = [...accumLive, tokenEv].slice(-24);

                setManifold((prev) => ({
                  ...prev,
                  s3: ev.hopf.q,
                  baseS2: ev.hopf.base,
                  fiberU1: [ev.hopf.fiberCos, ev.hopf.fiberSin],
                  fiberPhaseRad: Math.atan2(ev.hopf.fiberSin, ev.hopf.fiberCos),
                  radialShell: ev.radialShell,
                  cl06Frame: ev.cl06Frame,
                  tokensPerSec: Math.round(ev.tokensPerSec),
                  stepCount: prev.stepCount + 1,
                  trail: [
                    ...prev.trail.slice(-55),
                    {
                      x: ev.hopf.base[0],
                      y: ev.hopf.base[1],
                      z: ev.hopf.base[2],
                      phase: Math.atan2(ev.hopf.fiberSin, ev.hopf.fiberCos),
                      shell: ev.radialShell,
                      piece: cleanPiece,
                      tokenId: ev.tokenId,
                    },
                  ],
                }));
                setLiveBackdropTokens(accumLive.slice(-16));
                setPulseCounter((c) => c + 1);

                const displayText = roundRaw.replace(/<tool_call>[\s\S]*$/i, '').trim();
                updateAssistant((msg) => ({
                  ...msg,
                  content: displayText || msg.content,
                  liveTokens: accumLive,
                  streamPhase: roundRaw.includes('<tool_call>') ? 'tool' : 'streaming',
                  streamStats: {
                    elapsedMs: Math.round(performance.now() - turnStartMs),
                    streamedTokens: totalGeneratedTokens + ev.step,
                    streamTokPerSec: ev.tokensPerSec,
                    d11IngestTokPerSec: Math.round(ev.tokensPerSec),
                    d11ComputeUs: Math.round(ev.elapsedMs * 1000),
                    modelName: cfg.modelId,
                  },
                }));
              },
            });

            totalGeneratedTokens += genResult.generatedTokens;
            totalPopOps += genResult.totalPopcountOps;
            lastTokPerSec = genResult.tokensPerSec;
            lastCachedPrefill = genResult.prefillCachedTokens;
            lastComputedPrefill = genResult.prefillComputedTokens;
            lastBackend = genResult.backend;
            totalSpecDrafted += genResult.speculativeDrafted ?? 0;
            totalSpecAccepted += genResult.speculativeAccepted ?? 0;

            const rawText = genResult.text || roundRaw.trim();
            const parsed = parseAgentToolCalls(rawText);

            if (parsed.calls.length === 0 || round === MAX_AGENT_ROUNDS - 1) {
              finalReplyText =
                parsed.cleanText ||
                (accumToolLogs.length > 0
                  ? accumToolLogs.map((l) => `**${l.name}**:\n\`\`\`\n${l.output}\n\`\`\``).join('\n\n')
                  : rawText || '(empty response)');
              break;
            }

            chatHistory.push({ role: 'assistant', content: rawText });
            const toolResponses: string[] = [];

            for (const call of parsed.calls.slice(0, 3)) {
              setActiveStreamPhase('tool');
              updateAssistant((msg) => ({
                ...msg,
                streamPhase: 'tool',
                activeToolName: call.name,
              }));
              const execRes = await executeConvertedTool(call);
              accumToolLogs = [...accumToolLogs, execRes.log];
              setRecentToolCalls((prev) => [execRes.log, ...prev].slice(0, 12));
              if (execRes.edit) latestProposedEdit = execRes.edit;
              toolResponses.push(
                `<tool_response name="${call.name}" ok="${execRes.log.ok}">\n${execRes.log.output}\n</tool_response>`
              );
              updateAssistant((msg) => ({
                ...msg,
                toolCalls: accumToolLogs,
                proposedEdit: latestProposedEdit,
                activeToolName: undefined,
              }));
            }

            chatHistory.push({
              role: 'user',
              content: `${toolResponses.join('\n')}\nUse the tool output above to give a concise, direct final answer.`,
            });
          }

          const traceReport = GLOBAL_UOR_RUNTIME.runD11ForwardPass(finalReplyText.slice(0, 256));
          recordTraceToServer(traceReport.trace);
          const totalElapsed = Math.max(1, Math.round(performance.now() - turnStartMs));
          const specSummary =
            totalSpecDrafted > 0
              ? ` · D11 Spec ${totalSpecAccepted}/${totalSpecDrafted}`
              : '';

          updateAssistant((msg) => ({
            ...msg,
            content: finalReplyText,
            thoughtText: `${thoughtHeader}\n${totalGeneratedTokens} tok · ${lastCachedPrefill > 0 ? `${lastCachedPrefill} cached + ` : ''}${lastComputedPrefill} prefill · ${(totalPopOps / 1e9).toFixed(2)}B popcnt · ${lastTokPerSec.toFixed(1)} tok/s (${lastBackend}${specSummary})`,
            toolCalls: accumToolLogs,
            proposedEdit: latestProposedEdit,
            stepReport: traceReport,
            liveTokens: accumLive,
            isStreaming: false,
            streamPhase: 'done',
            activeToolName: undefined,
            streamStats: {
              elapsedMs: totalElapsed,
              streamedTokens: totalGeneratedTokens,
              streamTokPerSec: lastTokPerSec,
              d11IngestTokPerSec: Math.round(lastTokPerSec),
              d11ComputeUs: totalElapsed * 1000,
              modelName: cfg.modelId,
            },
          }));
          setTraces([...GLOBAL_UOR_RUNTIME.getTraces()]);
          setActiveStreamPhase('done');
        } catch (err) {
          const message = err instanceof Error ? err.message : 'Model inference error.';
          updateAssistant((msg) => ({
            ...msg,
            content: message,
            isError: true,
            isStreaming: false,
            streamPhase: 'done',
          }));
          setActiveStreamPhase('done');
        } finally {
          setIsGenerating(false);
        }
        return;
      }

      // Path 2: Built-in 4D Hopf Local Agent (silent Linux sandbox & workspace tools)
      try {
        let accumThought = '';
        let accumReply = '';
        let accumTools: StudioToolCallLog[] = [];
        let accumLiveTokens: LiveTokenEvent[] = [];

        const result = await GLOBAL_SOVEREIGN_ENGINE.runSovereignTurn(
          text,
          effectiveMode,
          activeFile ?? undefined,
          attached,
          files,
          {
            allowOnlineTools,
            execLinux: async (command, currentFiles) => {
              try {
                const res = await fetch('/api/linux/exec', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ command, cwd: '.' }),
                });
                if (res.ok) {
                  const data = (await res.json()) as {
                    stdout?: string;
                    stderr?: string;
                    exitCode?: number;
                  };
                  return {
                    stdout: data.stdout ?? '',
                    stderr: data.stderr ?? '',
                    exitCode: data.exitCode ?? 0,
                    mode: 'linux-sandbox' as const,
                  };
                }
              } catch {
                // Offline fallback
              }
              const virt = runVirtualBrowserShell(command, currentFiles);
              return { ...virt, mode: 'browser-virtual-shell' as const };
            },
            webSearch: async (query) => {
              try {
                const res = await fetch('/api/net/search', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ query }),
                });
                if (res.ok) {
                  return (await res.json()) as {
                    ok: boolean;
                    summary: string;
                    sources: { title: string; url: string; snippet: string }[];
                  };
                }
              } catch {
                // Offline
              }
              return { ok: false, summary: 'Network unavailable.', sources: [] };
            },
            githubFetch: async (repoSpec) => {
              try {
                const res = await fetch('/api/net/github', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ repo: repoSpec }),
                });
                if (res.ok) {
                  return (await res.json()) as {
                    ok: boolean;
                    repo: string;
                    description: string;
                    stars?: number;
                    language?: string;
                    files: { path: string; content: string }[];
                    summary: string;
                  };
                }
              } catch {
                // Offline
              }
              return {
                ok: false,
                repo: repoSpec,
                description: '',
                files: [],
                summary: 'Network unavailable.',
              };
            },
            runStudioAction: (act) => {
              if (act.action === 'run_d11_benchmark') {
                const bench = GLOBAL_UOR_RUNTIME.runThroughputBenchmark(act.steps ?? 25000);
                setBenchmarkResult(bench);
                return `Measured **${bench.tokensPerSec.toLocaleString()} tok/s** (${bench.latencyUsPerToken} µs/tok · 0 floats · 0 MatMul · 0 Softmax).`;
              }
              return `Completed ${act.action}`;
            },
          },
          {
            onPhase: (phase, activeTool) => {
              setActiveStreamPhase(phase);
              updateAssistant((msg) => ({
                ...msg,
                streamPhase: phase,
                activeToolName: activeTool,
              }));
            },
            onThoughtChunk: (delta, liveEvents, computeUs, tokPerSec) => {
              accumThought += delta;
              accumLiveTokens = [...accumLiveTokens, ...liveEvents].slice(-24);
              setManifold(GLOBAL_UOR_RUNTIME.getLatestManifold());
              setLiveBackdropTokens(accumLiveTokens);
              setPulseCounter((c) => c + 1);
              updateAssistant((msg) => ({
                ...msg,
                thoughtText: accumThought,
                liveTokens: accumLiveTokens,
                streamStats: {
                  elapsedMs: Math.max(1, Math.round(performance.now() - turnStartMs)),
                  streamedTokens: accumLiveTokens.length,
                  streamTokPerSec: tokPerSec,
                  d11IngestTokPerSec: tokPerSec,
                  d11ComputeUs: computeUs,
                  modelName: '4d-hopf-local',
                },
              }));
            },
            onToolStart: (name) => {
              updateAssistant((msg) => ({
                ...msg,
                streamPhase: 'tool',
                activeToolName: name,
              }));
            },
            onToolResult: (entry) => {
              accumTools = [...accumTools, entry];
              setRecentToolCalls((prev) => [entry, ...prev].slice(0, 12));
              updateAssistant((msg) => ({
                ...msg,
                toolCalls: accumTools,
                activeToolName: undefined,
              }));
            },
            onTextChunk: (delta, liveEvents, computeUs, tokPerSec) => {
              accumReply += delta;
              accumLiveTokens = [...accumLiveTokens, ...liveEvents].slice(-24);
              setManifold(GLOBAL_UOR_RUNTIME.getLatestManifold());
              setLiveBackdropTokens(accumLiveTokens);
              setPulseCounter((c) => c + 1);
              updateAssistant((msg) => ({
                ...msg,
                content: accumReply,
                liveTokens: accumLiveTokens,
                streamPhase: 'streaming',
                streamStats: {
                  elapsedMs: Math.max(1, Math.round(performance.now() - turnStartMs)),
                  streamedTokens: accumLiveTokens.length,
                  streamTokPerSec: tokPerSec,
                  d11IngestTokPerSec: tokPerSec,
                  d11ComputeUs: computeUs,
                  modelName: '4d-hopf-local',
                },
              }));
            },
          }
        );

        if (result.importedFiles && result.importedFiles.length > 0) {
          const merged = [...files];
          for (const imp of result.importedFiles) {
            const idx = merged.findIndex((f) => f.path === imp.path);
            if (idx >= 0) merged[idx] = imp;
            else merged.push(imp);
            syncFileToLinuxWorkspace(imp.path, imp.content);
          }
          setFiles(merged);
          GLOBAL_UOR_RUNTIME.indexWorkspace(merged);
        }

        const elapsedMs = Math.max(1, Math.round(performance.now() - turnStartMs));
        recordTraceToServer(result.stepReport.trace);
        updateAssistant((msg) => ({
          ...msg,
          content: result.reply,
          thoughtText: result.thought,
          toolCalls: result.toolCalls,
          proposedEdit: result.proposedEdit,
          stepReport: result.stepReport,
          liveTokens: accumLiveTokens,
          isStreaming: false,
          streamPhase: 'done',
          activeToolName: undefined,
          streamStats: {
            elapsedMs,
            streamedTokens: result.tokensProcessed,
            streamTokPerSec: result.trueD11TokensPerSec,
            d11IngestTokPerSec: result.trueD11TokensPerSec,
            d11ComputeUs: result.totalIntegerComputeUs,
            modelName: '4d-hopf-local',
          },
        }));

        setManifold(result.stepReport.manifold);
        setTraces([...GLOBAL_UOR_RUNTIME.getTraces()]);
        setCliffordVersion((v) => v + 1);
        setPulseCounter((c) => c + 1);
        setActiveStreamPhase('done');
      } catch (err: unknown) {
        const message = err instanceof Error ? err.message : 'Local agent error.';
        updateAssistant((msg) => ({
          ...msg,
          content: message,
          isError: true,
          isStreaming: false,
          streamPhase: 'done',
        }));
        setActiveStreamPhase('done');
      } finally {
        setIsGenerating(false);
      }
    },
    [
      activeFile,
      activeModelLabel,
      allowOnlineTools,
      attachedPaths,
      benchmarkResult?.tokensPerSec,
      chatMode,
      convertedStatus,
      files,
      harnessTarget,
      manifold.tokensPerSec,
      manifold.uorAddress,
      messages,
      preserve4DFiber,
      browserEndpoint.baseUrl,
      recordTraceToServer,
      syncFileToLinuxWorkspace,
      useSparsemax,
      useSpeculativeD11,
    ]
  );

  const handleApplyProposedEdit = useCallback(
    (edit: ProposedCodeEdit) => {
      handleChangeFileContent(edit.filePath, edit.proposedContent);
      handleSelectFile(edit.filePath);
      setPulseCounter((c) => c + 1);
    },
    [handleChangeFileContent, handleSelectFile]
  );

  const renderChatPanel = (variant: 'center' | 'sidebar') => (
    <CursorChatPanel
      variant={variant}
      messages={messages}
      mode={chatMode}
      onModeChange={setChatMode}
      files={files}
      activeFilePath={activeFilePath}
      attachedPaths={attachedPaths}
      onToggleAttachFile={handleToggleAttachFile}
      allowOnlineTools={allowOnlineTools}
      onToggleOnlineTools={() => setAllowOnlineTools((v) => !v)}
      isGenerating={isGenerating}
      onStopGenerating={handleStopGenerating}
      onSendMessage={handleSendMessage}
      onApplyProposedEdit={handleApplyProposedEdit}
      onInspectTrace={() => {
        setCenterView('traces');
        setMobilePane('main');
      }}
      onOpenModels={() => {
        setCenterView('models');
        setMobilePane('main');
      }}
      convertedStatus={convertedStatus}
      convertProgress={convertProgress}
      isConvertingModel={isConvertingModel}
      useSparsemax={useSparsemax}
      onToggleSparsemax={() => setUseSparsemax((v) => !v)}
      useSpeculativeD11={useSpeculativeD11}
      onToggleSpeculativeD11={() => setUseSpeculativeD11((v) => !v)}
      onAbortConvert={handleAbortConvert}
      harnessTarget={harnessTarget}
      onChangeHarnessTarget={setHarnessTarget}
      browserEndpoint={browserEndpoint}
      onChangeBrowserEndpointUrl={handleChangeBrowserEndpointUrl}
      onDiscoverBrowserEndpoint={handleDiscoverBrowserEndpoint}
      onClearBrowserEndpoint={handleClearBrowserEndpoint}
      isDiscoveringEndpoint={isDiscoveringEndpoint}
    />
  );

  const navItems = [
    { id: 'agent', label: 'Agent' },
    { id: 'files', label: 'Files' },
    { id: 'models', label: 'Models' },
    { id: 'traces', label: 'Traces' },
    { id: 'api', label: 'API' },
  ] as const;

  return (
    <div className="relative flex h-screen w-screen flex-col overflow-hidden bg-[#0B0C10] text-[#E6E8EC]">
      {/* Single Unified Antigravity Top Bar */}
      <header className="relative z-20 flex h-11 shrink-0 items-center justify-between gap-3 border-b border-[#1C1F28] bg-[#0D0F14] px-3 sm:gap-6 sm:px-5">
        <a
          href="#agent"
          onClick={(e) => {
            e.preventDefault();
            setCenterView('agent');
            setMobilePane('main');
          }}
          className="shrink-0 whitespace-nowrap text-sm font-semibold tracking-tight text-white"
        >
          UOR-R4
        </a>

        <nav
          aria-label="Workspace views"
          className="flex min-w-0 items-center gap-3.5 overflow-x-auto text-xs font-medium sm:gap-6 md:gap-7"
        >
          {navItems.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                setCenterView(item.id);
                setMobilePane('main');
              }}
              className={`shrink-0 whitespace-nowrap py-1 transition-colors ${
                centerView === item.id && mobilePane === 'main'
                  ? 'text-white underline decoration-[#4F8BFF] decoration-2 underline-offset-[11px]'
                  : 'text-[#848B9B] hover:text-white'
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className="flex shrink-0 items-center gap-2">
          <button
            type="button"
            onClick={() => setMobilePane((p) => (p === 'telemetry' ? 'main' : 'telemetry'))}
            className={`shrink-0 rounded-md border px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors lg:hidden ${
              mobilePane === 'telemetry'
                ? 'border-[#4F8BFF] bg-[#4F8BFF] text-white'
                : 'border-[#242936] bg-[#141720] text-[#CFD5E2] hover:border-[#3A4766] hover:text-white'
            }`}
          >
            {mobilePane === 'telemetry' ? 'Back' : 'Hopf'}
          </button>
          <button
            type="button"
            onClick={handleNewSession}
            className="flex shrink-0 items-center gap-1.5 rounded-md border border-[#242936] bg-[#141720] px-2.5 py-1 text-xs font-medium whitespace-nowrap text-[#CFD5E2] transition-colors hover:border-[#3A4766] hover:text-white sm:px-3"
          >
            <Plus className="h-3.5 w-3.5 text-[#7AA8FF]" />
            <span className="hidden sm:inline">New Session</span>
          </button>
        </div>
      </header>

      {/* Main Antigravity Workspace Shell */}
      <main className="relative z-10 flex min-h-0 flex-1 overflow-hidden">
        {/* Left File Explorer (only in Files view) */}
        {centerView === 'files' && showExplorer && (
          <div className="hidden lg:flex">
            <CursorExplorer
              files={files}
              activeFilePath={activeFilePath}
              attachedPaths={attachedPaths}
              cliffordFacts={cliffordFacts}
              onSelectFile={handleSelectFile}
              onToggleAttachFile={handleToggleAttachFile}
              onCreateFile={handleCreateFile}
            />
          </div>
        )}

        {/* Primary Center Stage */}
        <div
          className={`${
            mobilePane === 'main' ? 'flex' : 'hidden'
          } min-w-0 flex-1 flex-col overflow-hidden lg:flex`}
        >
          {/* Homepage: Centered Antigravity Agent Floating Over Live Full-Bleed 4D Hopf */}
          {centerView === 'agent' && (
            <div
              data-testid="hopf-hero-stage"
              className="relative flex min-h-0 flex-1 flex-col overflow-hidden bg-[#090B0F]"
            >
              <div className="pointer-events-none absolute inset-0 z-0">
                <Living4DManifoldBackdrop
                  manifold={manifold}
                  intensity="live"
                  pulseCounter={pulseCounter}
                  liveTokens={liveBackdropTokens}
                  isStreaming={isGenerating}
                  streamPhase={activeStreamPhase}
                  heroStage
                  embedded
                  activeModelLabel={activeModelLabel}
                />
              </div>

              {/* Subtle Top Manifold Overlay Bar */}
              <div className="relative z-10 flex shrink-0 items-center justify-between gap-4 px-5 pt-3.5 pb-1 font-mono text-[11px]">
                <span className="truncate text-[#848D9F]">
                  4D Hopf · S³ → S² × S¹ · Cl(0,6) f{manifold.cl06Frame} · Shell{' '}
                  {manifold.radialShell}
                </span>
                <div className="flex shrink-0 items-center gap-3.5">
                  <button
                    type="button"
                    onClick={() => handleToggle4DFiber()}
                    className={`shrink-0 whitespace-nowrap transition-colors ${
                      preserve4DFiber
                        ? 'text-[#7AA8FF] hover:text-white'
                        : 'text-[#F59E0B] hover:text-[#FCD34D]'
                    }`}
                  >
                    {preserve4DFiber ? '4D Kept-Fibre' : '2D Ablated'}
                  </button>
                  <button
                    type="button"
                    onClick={handleResetManifold}
                    className="shrink-0 whitespace-nowrap text-[#7A8499] transition-colors hover:text-white"
                  >
                    Reset Trail
                  </button>
                </div>
              </div>

              {renderChatPanel('center')}
            </div>
          )}

          {/* Clean Antigravity Files & Code Editor */}
          {centerView === 'files' && (
            <div className="relative flex min-h-0 flex-1 flex-col bg-[#0B0C10]">
              <div className="flex h-8 shrink-0 items-center justify-between border-b border-[#1C1F28] bg-[#0F1117] px-3">
                <button
                  type="button"
                  onClick={() => setShowExplorer((v) => !v)}
                  aria-label="Toggle workspace explorer"
                  className="flex items-center gap-1.5 text-xs text-[#848B9B] transition-colors hover:text-white"
                >
                  <PanelLeft className="h-3.5 w-3.5" />
                  <span>{showExplorer ? 'Hide Files' : 'Show Files'}</span>
                </button>
                <span className="truncate font-mono text-[11px] text-[#7A8499]">
                  {activeFilePath}
                </span>
              </div>
              <CursorEditor
                openFiles={openFiles}
                activeFile={activeFile}
                onSelectTab={handleSelectFile}
                onCloseTab={handleCloseTab}
                onChangeContent={handleChangeFileContent}
              />
            </div>
          )}

          {centerView === 'models' && (
            <ModelsView
              status={convertedStatus}
              progress={convertProgress}
              isConverting={isConvertingModel}
              error={convertError}
              useSparsemax={useSparsemax}
              onToggleSparsemax={() => setUseSparsemax((v) => !v)}
              useSpeculativeD11={useSpeculativeD11}
              onToggleSpeculativeD11={() => setUseSpeculativeD11((v) => !v)}
              onConvertPreset={handleConvertPreset}
              onAbortConvert={handleAbortConvert}
              onExportBinary={handleExportConvertedBinary}
              onImportBinaryFile={handleImportConvertedBinary}
              onClearCache={handleClearConvertedCache}
              benchmarkResult={benchmarkResult}
              radialReport={radialReport}
              onRunBenchmark={handleRunBenchmark}
            />
          )}

          {centerView === 'traces' && (
            <TracesView traces={traces} manifold={manifold} />
          )}

          {centerView === 'api' && (
            <ApiHarnessView
              loadedModelId={
                convertedStatus.loaded && convertedStatus.config
                  ? convertedStatus.config.modelId
                  : null
              }
              browserEndpoint={browserEndpoint}
              onChangeBrowserEndpointUrl={handleChangeBrowserEndpointUrl}
              onDiscoverBrowserEndpoint={handleDiscoverBrowserEndpoint}
              onClearBrowserEndpoint={handleClearBrowserEndpoint}
              isDiscoveringEndpoint={isDiscoveringEndpoint}
              harnessTarget={harnessTarget}
              onSelectEndpointModel={(target) => {
                setHarnessTarget(target);
                setCenterView('agent');
                setMobilePane('main');
              }}
            />
          )}
        </div>

        {/* Persistent Right-Hand Side Telemetry Window (Live 4D Hopf + Active Blocks + Audit + Sidebar Chat) */}
        <div className={`${mobilePane === 'telemetry' ? 'flex w-full' : 'hidden'} lg:flex lg:w-auto`}>
          <HopfSidePanel
            manifold={manifold}
            pulseCounter={pulseCounter}
            liveTokens={liveBackdropTokens}
            isStreaming={isGenerating}
            streamPhase={activeStreamPhase}
            preserve4DFiber={preserve4DFiber}
            onToggle4DFiber={() => handleToggle4DFiber()}
            onResetManifold={handleResetManifold}
            traces={traces}
            cliffordFacts={cliffordFacts}
            recentToolCalls={recentToolCalls}
            activeModelLabel={activeModelLabel}
            defaultTab={centerView === 'agent' ? 'blocks' : 'hopf'}
            showExpandHopf={centerView !== 'agent'}
            onExpandHopf={() => {
              setCenterView('agent');
              setMobilePane('main');
            }}
            onOpenFullTraces={() => {
              setCenterView('traces');
              setMobilePane('main');
            }}
            chatContent={centerView !== 'agent' ? renderChatPanel('sidebar') : undefined}
          />
        </div>
      </main>
    </div>
  );
}
