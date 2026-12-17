import { useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronRight,
  CloudDownload,
  Download,
  Link2,
  Loader2,
  Play,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import qatGemma4ScriptRaw from '../../scripts/qat_gemma4_uor_r4.py?raw';
import { ConvertedModelStatus } from '../engine/convertedModelClient';
import { isStaticDeployment } from '../engine/runtimeEnv';
import { D11BenchmarkResult } from '../engine/d11Runtime';
import { RadialComparisonReport } from '../engine/hopf';
import {
  ConversionProgressEvent,
  OPEN_WEIGHTS_PRESETS,
} from '../engine/safetensorsConverter';
import { TernaryPlaneMode } from '../engine/ternaryBitPlaneKernel';
import { PREBUILT_UOR_R4_MODELS } from '../engine/uorBinaryExport';
import {
  Gate0MultiCoreBenchmarkReport,
  runNativeHopfGate0MultiCoreBenchmark,
} from '../engine/nativeHopfGate0';
import {
  SimpleHfBpeTokenizer,
  UorlLocalGenResult,
  UorlV2Model,
  UorlV2VerificationReport,
  encodeTextGreedyHfBpe,
  generateWithUorlV2Model,
  parseHfTokenizerJson,
  parseUorlV2Model,
  verifyLoadedUorlV2Model,
} from '../engine/uorLutLoader';
import {
  HfDownloadProgress,
  UorlPackageIntegrityReport,
  UorlV9BenchmarkResult,
  UorlV9BrowserModel,
  UorlV9WasmRunner,
  benchmarkUorlV9Runner,
  createDeterministicUorlV9Package,
  fetchUorlPackageFromUrl,
  isUorlV9Buffer,
  parseUorlV9Model,
  verifyUorlPackageManifest,
} from '../engine/uorLutWasmEngine';
import { NativeUorlLoadedSession } from '../engine/nativeUorlChat';

import {
  DEFAULT_GENERATION_SETTINGS,
  GenerationSettings,
  MAX_OUTPUT_TOKENS,
  MAX_OUTPUT_TOKEN_PRESETS,
  MIN_OUTPUT_TOKENS,
  MaxOutputTokensSetting,
  THINKING_BUDGET_PRESETS,
  ThinkingBudgetSetting,
  formatThinkingBudgetLabel,
  sanitizeMaxOutputTokens,
} from '../engine/chatRuntimeLogic';

interface ModelsViewProps {
  status: ConvertedModelStatus;
  progress: ConversionProgressEvent | null;
  isConverting: boolean;
  error: string | null;
  useSparsemax: boolean;
  onToggleSparsemax: () => void;
  useSpeculativeD11: boolean;
  onToggleSpeculativeD11: () => void;
  maxOutputTokens: MaxOutputTokensSetting;
  onChangeMaxOutputTokens: (val: MaxOutputTokensSetting) => void;
  thinkingBudget: ThinkingBudgetSetting;
  onChangeThinkingBudget: (val: ThinkingBudgetSetting) => void;
  generationSettings: GenerationSettings;
  onChangeGenerationSettings: (next: GenerationSettings) => void;
  onConvertPreset: (repoId: string, numPlanes: TernaryPlaneMode) => void;
  onAbortConvert: () => void;
  onExportBinary: () => void;
  onImportBinaryFile: (file: File) => void;
  onImportBinaryUrl: (
    url: string,
    options?: { draftUrl?: string; draftFilename?: string }
  ) => void;
  onImportD11DraftFile: (file: File) => void;
  onClearD11Draft: () => void;
  onClearCache: () => void;
  benchmarkResult: D11BenchmarkResult | null;
  radialReport: RadialComparisonReport;
  onRunBenchmark: (tokenCount: number) => void;
  activeNativeUorl?: NativeUorlLoadedSession | null;
  onNativeUorlLoaded?: (session: NativeUorlLoadedSession, openInChat?: boolean) => void;
}

type ModelsSectionTab = 'native' | 'bridge' | 'generation';

export function ModelsView({
  status,
  progress,
  isConverting,
  error,
  useSparsemax,
  onToggleSparsemax,
  useSpeculativeD11,
  onToggleSpeculativeD11,
  maxOutputTokens,
  onChangeMaxOutputTokens,
  thinkingBudget,
  onChangeThinkingBudget,
  generationSettings,
  onChangeGenerationSettings,
  onConvertPreset,
  onAbortConvert,
  onExportBinary,
  onImportBinaryFile,
  onImportBinaryUrl,
  onImportD11DraftFile,
  onClearD11Draft,
  onClearCache,
  benchmarkResult,
  radialReport,
  onRunBenchmark,
  activeNativeUorl,
  onNativeUorlLoaded,
}: ModelsViewProps) {
  const [sectionTab, setSectionTab] = useState<ModelsSectionTab>('native');
  const [numPlanes, setNumPlanes] = useState<TernaryPlaneMode>(3);
  const [isDragging, setIsDragging] = useState(false);
  const [customHfUrl, setCustomHfUrl] = useState('');
  const [customTokenInput, setCustomTokenInput] = useState<string>(
    typeof maxOutputTokens === 'number' ? String(maxOutputTokens) : ''
  );
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const draftFileInputRef = useRef<HTMLInputElement | null>(null);
  const uorLutInputRef = useRef<HTMLInputElement | null>(null);
  const uorTokInputRef = useRef<HTMLInputElement | null>(null);
  const [gate0Reports, setGate0Reports] = useState<Gate0MultiCoreBenchmarkReport[]>([]);
  const [runningGate0, setRunningGate0] = useState(false);
  const [uorlModel, setUorlModel] = useState<UorlV2Model | null>(null);
  const [uorlReport, setUorlReport] = useState<UorlV2VerificationReport | null>(null);
  const [uorlError, setUorlError] = useState<string | null>(null);
  const [uorlTokenizer, setUorlTokenizer] = useState<SimpleHfBpeTokenizer | null>(null);
  const [uorlTokenizerName, setUorlTokenizerName] = useState<string | null>(null);
  const [uorlPrompt, setUorlPrompt] = useState('The capital of France is');
  const [uorlRepPenalty, setUorlRepPenalty] = useState<number>(48);
  const [uorlGenResult, setUorlGenResult] = useState<UorlLocalGenResult | null>(null);
  const [uorlV9Model, setUorlV9Model] = useState<UorlV9BrowserModel | null>(null);
  const [uorlV9Bench, setUorlV9Bench] = useState<UorlV9BenchmarkResult | null>(null);
  const [uorlV9SourceLabel, setUorlV9SourceLabel] = useState<string | null>(null);
  const [hfUorlUrl, setHfUorlUrl] = useState('');
  const [hfProgress, setHfProgress] = useState<HfDownloadProgress | null>(null);
  const [hfDownloading, setHfDownloading] = useState(false);

  const [latestNativeSession, setLatestNativeSession] = useState<NativeUorlLoadedSession | null>(
    activeNativeUorl ?? null
  );
  const [uorlV9Integrity, setUorlV9Integrity] = useState<UorlPackageIntegrityReport | null>(null);
  const [webGpuInfo, setWebGpuInfo] = useState<{
    readonly status: 'checking' | 'ready' | 'unavailable';
    readonly maxBufferMb: number | null;
  }>({ status: 'checking', maxBufferMb: null });

  useEffect(() => {
    let cancelled = false;
    const probe = async () => {
      try {
        const navGpu = (
          navigator as Navigator & {
            gpu?: {
              requestAdapter?: () => Promise<{
                limits?: { maxBufferSize?: number };
              } | null>;
            };
          }
        ).gpu;
        if (!navGpu?.requestAdapter) {
          if (!cancelled) setWebGpuInfo({ status: 'unavailable', maxBufferMb: null });
          return;
        }
        const adapter = await navGpu.requestAdapter();
        if (cancelled) return;
        if (!adapter) {
          setWebGpuInfo({ status: 'unavailable', maxBufferMb: null });
          return;
        }
        const maxBytes = Number(adapter.limits?.maxBufferSize ?? 0);
        const maxBufferMb =
          Number.isFinite(maxBytes) && maxBytes > 0 ? Math.round(maxBytes / (1024 * 1024)) : null;
        setWebGpuInfo({ status: 'ready', maxBufferMb });
      } catch {
        if (!cancelled) setWebGpuInfo({ status: 'unavailable', maxBufferMb: null });
      }
    };
    void probe();
    return () => {
      cancelled = true;
    };
  }, []);

  const loadUorlBytes = (buf: ArrayBuffer | Uint8Array, sourceLabel: string) => {
    setUorlError(null);
    setUorlGenResult(null);
    if (isUorlV9Buffer(buf)) {
      const rawBytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
      const v9 = parseUorlV9Model(rawBytes);
      const integrity = verifyUorlPackageManifest(rawBytes, v9);
      if (!integrity.valid) {
        throw new Error(
          `Package manifest SHA-256 verification failed: ${integrity.mismatches.join('; ')}`
        );
      }
      const runner = new UorlV9WasmRunner(v9);
      const bench = benchmarkUorlV9Runner(runner, 512);
      setUorlV9Model(v9);
      setUorlV9Bench(bench);
      setUorlV9Integrity(integrity);
      setUorlV9SourceLabel(sourceLabel);
      setUorlModel(null);
      setUorlReport(null);
      let parsedTok: SimpleHfBpeTokenizer | null = null;
      if (v9.embeddedTokenizerJson) {
        try {
          parsedTok = parseHfTokenizerJson(v9.embeddedTokenizerJson, v9.header.vocabSize);
          setUorlTokenizer(parsedTok);
          setUorlTokenizerName('embedded inside .uor-lut (SHA-256 verified)');
        } catch {
          parsedTok = null;
        }
      }
      const session: NativeUorlLoadedSession = {
        id: `uorl-v${v9.header.version}:${sourceLabel}`,
        filename: sourceLabel,
        version: v9.header.version,
        fileBytes: v9.fileBytes,
        archSummary: `UORL v${v9.header.version} (${v9.manifest?.trained ? 'trained' : 'untrained'} · ${v9.manifest?.weightEncoding ?? 'bitplane-2bit'})`,
        zeroSoftmax: true,
        wasmSimdEnabled: runner.wasm.simdEnabled,
        tokenizer: parsedTok,
        v9Model: v9,
        v9Runner: runner,
      };
      setLatestNativeSession(session);
      onNativeUorlLoaded?.(session, false);
      return;
    }
    const model = parseUorlV2Model(buf);
    const report = verifyLoadedUorlV2Model(model, sourceLabel);
    setUorlV9Model(null);
    setUorlV9Bench(null);
    setUorlV9SourceLabel(null);
    setUorlModel(model);
    setUorlReport(report);
    const session: NativeUorlLoadedSession = {
      id: `uorl-v${model.header.version}:${sourceLabel}`,
      filename: sourceLabel,
      version: model.header.version,
      fileBytes: buf.byteLength,
      archSummary: `${report.tierLabel} · ${model.header.numBlocks} blocks · ${model.header.numExperts} H4 experts`,
      zeroSoftmax: true,
      wasmSimdEnabled: false,
      tokenizer: uorlTokenizer,
      v2Model: model,
    };
    setLatestNativeSession(session);
    onNativeUorlLoaded?.(session, false);
  };

  const handleUorLutFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      loadUorlBytes(buf, file.name);
    } catch (err) {
      setUorlModel(null);
      setUorlReport(null);
      setUorlV9Model(null);
      setUorlV9Bench(null);
      setUorlError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleBootUorlV9WasmSimd = () => {
    setUorlError(null);
    try {
      const { bytes } = createDeterministicUorlV9Package({
        numBlocks: 2,
        dModel: 128,
        numHeads: 4,
        numExperts: 8,
        expertInter: 64,
        sharedInter: 64,
        vocabSize: 256,
        roDim: 64,
        windowSlots: 32,
      });
      loadUorlBytes(bytes, 'uor-r4-v9-simd128-ref.uor-lut');
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleFetchHfUorl = async () => {
    if (!hfUorlUrl.trim()) return;
    setHfDownloading(true);
    setUorlError(null);
    setHfProgress(null);
    try {
      const { bytes, resolvedUrl, fromCache } = await fetchUorlPackageFromUrl(hfUorlUrl, (p) =>
        setHfProgress(p)
      );
      const label = resolvedUrl.split('/').pop() || 'huggingface.uor-lut';
      loadUorlBytes(bytes, `${label}${fromCache ? ' (cached)' : ''}`);
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
    } finally {
      setHfDownloading(false);
    }
  };

  const handleUorTokenizerFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setUorlError(null);
    try {
      const text = await file.text();
      const tok = parseHfTokenizerJson(text, uorlModel?.header.vocabSize);
      setUorlTokenizer(tok);
      setUorlTokenizerName(file.name);
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRunUorlLocalGenerate = () => {
    if (!uorlModel) return;
    const vocab = uorlModel.header.vocabSize;
    let promptIds: number[];
    if (uorlTokenizer) {
      promptIds = encodeTextGreedyHfBpe(uorlTokenizer, uorlPrompt.trim() || 'The');
    } else {
      const rawBytes = new TextEncoder().encode(uorlPrompt.trim() || 'Hello');
      promptIds = Array.from(rawBytes, (b) => b % vocab);
    }
    const res = generateWithUorlV2Model(uorlModel, promptIds, 48, uorlRepPenalty, uorlTokenizer);
    setUorlGenResult(res);
  };

  const handleRunGate0CpuBenchmark = async () => {
    setRunningGate0(true);
    try {
      const r1 = await runNativeHopfGate0MultiCoreBenchmark('uor-hopf-256k', 1024);
      const r2 = await runNativeHopfGate0MultiCoreBenchmark('uor-hopf-1.5m', 512);
      setGate0Reports([r1, r2]);
    } finally {
      setRunningGate0(false);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      if (file.name.toLowerCase().endsWith('.json')) {
        onImportD11DraftFile(file);
      } else {
        onImportBinaryFile(file);
      }
    }
    e.target.value = '';
  };

  const handleDraftFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) onImportD11DraftFile(file);
    e.target.value = '';
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const files = Array.from(e.dataTransfer.files ?? []);
    for (const file of files) {
      if (file.name.toLowerCase().endsWith('.uor-lut')) {
        void file.arrayBuffer().then((buf) => {
          try {
            loadUorlBytes(buf, file.name);
          } catch (err) {
            setUorlError(err instanceof Error ? err.message : String(err));
          }
        });
      } else if (file.name.toLowerCase().endsWith('.json')) {
        onImportD11DraftFile(file);
      } else {
        onImportBinaryFile(file);
      }
    }
  };

  const handleDownloadGemma4Script = () => {
    const blob = new Blob([qatGemma4ScriptRaw], { type: 'text/x-python;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'qat_gemma4_uor_r4.py';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const activeRepoId = status.config?.modelId ?? null;
  const activeKernelLabel =
    status.backend === 'webgpu-popcnt' ? 'WebGPU countOneBits' : 'WASM SIMD128 1024-bit';

  return (
    <div className="bg-transparent px-6 py-7 md:px-10">
      <div className="mx-auto max-w-3xl space-y-6">
        <input
          ref={fileInputRef}
          type="file"
          accept=".bin,.uor-r4,.json"
          className="hidden"
          onChange={handleFileChange}
        />
        <input
          ref={draftFileInputRef}
          type="file"
          data-testid="d11-draft-file-input"
          accept=".json,application/json"
          className="hidden"
          onChange={handleDraftFileChange}
        />
        <input
          ref={uorLutInputRef}
          type="file"
          data-testid="uor-lut-file-input"
          accept=".uor-lut"
          className="hidden"
          onChange={handleUorLutFileChange}
        />
        <input
          ref={uorTokInputRef}
          type="file"
          data-testid="uor-tok-file-input"
          accept=".json,application/json"
          className="hidden"
          onChange={handleUorTokenizerFileChange}
        />

        {/* Minimal Antigravity Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--studio-border-hairline)] pb-4">
          <p className="text-xs text-[var(--studio-text-muted)]">
            Native <span className="font-mono text-[var(--studio-text-secondary)]">.uor-lut</span> checkpoints, bridge{' '}
            <span className="font-mono text-[var(--studio-text-secondary)]">.uor-r4.bin</span> weights, and decoding controls.
          </p>
          {status.loaded && status.config && (
            <div className="flex items-center gap-1.5 text-xs">
              <button
                type="button"
                onClick={onExportBinary}
                className="flex cursor-pointer items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] whitespace-nowrap"
              >
                <Download className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
                <span>Export .uor-r4.bin</span>
              </button>
              <button
                type="button"
                onClick={onClearCache}
                className="flex cursor-pointer items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-danger-soft)] hover:text-[var(--studio-danger-text)] whitespace-nowrap"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span>Unload</span>
              </button>
            </div>
          )}
        </div>

        {/* Clean Segmented Sub-Tabs */}
        <div
          role="tablist"
          aria-label="Models sections"
          className="inline-flex flex-wrap items-center gap-1 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-1"
        >
          {(
            [
              { id: 'native', label: 'Native (.uor-lut)' },
              { id: 'bridge', label: 'Bridge (.uor-r4)' },
              { id: 'generation', label: 'Generation & Eval' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={sectionTab === tab.id}
              onClick={() => setSectionTab(tab.id)}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                sectionTab === tab.id
                  ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                  : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Live Conversion Progress */}
        {isConverting && (
          <section
            aria-label="Model conversion progress"
            className="space-y-2.5 rounded-xl border border-[var(--studio-accent-border)] bg-[var(--studio-bg-card)] p-4"
          >
            <div className="flex items-center justify-between gap-3 text-xs">
              <span className="flex min-w-0 items-center gap-2 font-medium text-[var(--studio-accent-text)]">
                <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
                <span className="truncate">{progress?.message ?? 'Streaming & packing weights…'}</span>
              </span>
              <div className="flex shrink-0 items-center gap-3">
                <span className="font-mono tabular-nums text-[var(--studio-text-primary)]">
                  {progress?.percent ?? 0}%
                </span>
                <button
                  type="button"
                  onClick={onAbortConvert}
                  aria-label="Cancel model conversion"
                  className="cursor-pointer rounded p-1 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
            <div className="h-1 w-full overflow-hidden rounded-full bg-[var(--studio-bg-recessed)]">
              <div
                className="h-full bg-[var(--studio-accent)] transition-all duration-200"
                style={{ width: `${Math.max(4, progress?.percent ?? 5)}%` }}
              />
            </div>
          </section>
        )}

        {error && (
          <div className="rounded-xl border border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] px-4 py-3 text-xs text-[var(--studio-danger-text)]">
            {error}
          </div>
        )}

        {/* TAB 1: NATIVE .uor-lut */}
        {sectionTab === 'native' && (
          <div className="space-y-5">
            {/* Drop / Pick + HuggingFace Stream */}
            <section className="space-y-4 rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-5">
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
                className={`flex flex-col items-start justify-between gap-4 rounded-xl border border-dashed px-5 py-4 transition-colors sm:flex-row sm:items-center ${
                  isDragging
                    ? 'border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)]'
                    : 'border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] hover:border-[var(--studio-border-strong)]'
                }`}
              >
                <div className="flex items-center gap-3.5">
                  <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[var(--studio-bg-card)] text-[var(--studio-accent-text)]">
                    <Upload className="h-4 w-4" />
                  </div>
                  <div>
                    <div className="text-sm font-medium text-[var(--studio-text-primary)]">
                      Load local <span className="font-mono text-[var(--studio-accent-text)]">.uor-lut</span> checkpoint
                    </div>
                    <div className="mt-0.5 text-xs text-[var(--studio-text-muted)]">
                      Supports v2–v10 trained checkpoints · bit-exact browser CPU &amp; WASM SIMD128 decode
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => uorLutInputRef.current?.click()}
                  data-testid="load-trained-uor-lut"
                  className="shrink-0 cursor-pointer rounded-lg bg-[var(--studio-cta-bg)] px-3.5 py-1.5 text-xs font-medium text-[var(--studio-cta-fg)] transition-opacity hover:opacity-90 whitespace-nowrap"
                >
                  Choose .uor-lut
                </button>
              </div>

              {/* Direct HuggingFace stream */}
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
                <div className="relative flex-1">
                  <Link2 className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--studio-text-muted)]" />
                  <input
                    type="text"
                    data-testid="hf-uorl-url-input"
                    value={hfUorlUrl}
                    onChange={(e) => setHfUorlUrl(e.target.value)}
                    placeholder="hf://org/repo/model.uor-lut or direct HuggingFace URL"
                    className="w-full rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] py-2 pl-9 pr-3 font-mono text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                  />
                </div>
                <button
                  type="button"
                  disabled={hfDownloading || !hfUorlUrl.trim()}
                  onClick={handleFetchHfUorl}
                  data-testid="stream-hf-uorl-btn"
                  className="flex shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3.5 py-2 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-border-strong)] hover:bg-[var(--studio-bg-hover)] disabled:opacity-45 whitespace-nowrap"
                >
                  {hfDownloading ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--studio-accent-text)]" />
                  ) : (
                    <CloudDownload className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
                  )}
                  <span>{hfDownloading ? 'Streaming…' : 'Stream URL'}</span>
                </button>
              </div>

              {hfProgress && (
                <div className="font-mono text-[11px] tabular-nums text-[var(--studio-text-secondary)]">
                  {hfProgress.fromCache
                    ? `Loaded from IndexedDB cache (${(hfProgress.loadedBytes / (1024 * 1024)).toFixed(2)} MB)`
                    : `Downloading ${(hfProgress.loadedBytes / (1024 * 1024)).toFixed(2)} MB${hfProgress.totalBytes > 0 ? ` / ${(hfProgress.totalBytes / (1024 * 1024)).toFixed(2)} MB (${hfProgress.percent}%)` : ''} · ${hfProgress.mbPerSec} MB/s`}
                </div>
              )}

              {uorlError && (
                <div className="rounded-lg border border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] px-3 py-2 font-mono text-xs text-[var(--studio-danger-text)]">
                  {uorlError}
                </div>
              )}

              {/* Loaded v9/v10 Package Summary */}
              {uorlV9Model && uorlV9Bench && (
                <div
                  data-testid="uorlv9-simd-result"
                  className="space-y-2.5 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-xs font-medium text-[var(--studio-text-primary)]">
                      {uorlV9SourceLabel} · UORL v{uorlV9Model.header.version} ({uorlV9Bench.fileKb} KB ·{' '}
                      {uorlV9Model.manifest?.trained ? 'trained' : 'untrained prototype'})
                    </span>
                    <span className="font-mono text-[11px] text-[var(--studio-success-text)]">
                      WASM SIMD128 ({uorlV9Bench.simdEnabled ? 'i8x16.popcnt' : 'SWAR'}) · 0 Softmax
                    </span>
                  </div>
                  <div className="font-mono text-xs tabular-nums text-[var(--studio-text-secondary)]">
                    {uorlV9Bench.singleThreadTokensPerSec.toLocaleString()} tok/s ·{' '}
                    {uorlV9Bench.elapsedMs} ms / {uorlV9Bench.tokensEvaluated} tok ·{' '}
                    {uorlV9Bench.kernelBitplaneGopsPerSec} Gops/s · SHA-256:{' '}
                    {uorlV9Integrity?.valid
                      ? uorlV9Integrity.weightsPayloadSha256Computed.slice(0, 10)
                      : 'unverified'}
                  </div>
                  {latestNativeSession && onNativeUorlLoaded && (
                    <div className="flex items-center justify-between gap-2 border-t border-[var(--studio-border-hairline)] pt-2.5">
                      <span className="text-[11px] text-[var(--studio-text-muted)]">
                        Registered in the chat model switcher.
                      </span>
                      <button
                        type="button"
                        data-testid="use-native-uorl-in-chat"
                        onClick={() => onNativeUorlLoaded(latestNativeSession, true)}
                        className="cursor-pointer rounded-lg bg-[var(--studio-cta-bg)] px-3 py-1 text-xs font-medium text-[var(--studio-cta-fg)] transition-opacity hover:opacity-90 whitespace-nowrap"
                      >
                        Use in Live Chat →
                      </button>
                    </div>
                  )}
                </div>
              )}

              {/* Loaded v2–v8 Verification + Inline Local Decode */}
              {uorlReport && (
                <div
                  data-testid="uor-lut-verification-result"
                  className="space-y-3 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-xs font-medium text-[var(--studio-text-primary)]">
                      {uorlReport.fileName} · {uorlReport.tierLabel} ({uorlReport.fileMb} MB)
                    </span>
                    <span
                      className={`font-mono text-[11px] ${
                        uorlReport.parityMatchesGpuHeader
                          ? 'text-[var(--studio-success-text)]'
                          : 'text-[var(--studio-danger-text)]'
                      }`}
                    >
                      {uorlReport.parityMatchesGpuHeader
                        ? `GPU == Browser CPU (${uorlReport.computedParityHex})`
                        : `PARITY MISMATCH (${uorlReport.computedParityHex})`}
                    </span>
                  </div>
                  <div className="font-mono text-xs tabular-nums text-[var(--studio-text-secondary)]">
                    Step {uorlReport.header.trainSteps.toLocaleString()} · val BPB{' '}
                    {uorlReport.header.valBpb.toFixed(3)} ·{' '}
                    {uorlReport.browserCpuTokensPerSec.toLocaleString()} tok/s ·{' '}
                    {uorlReport.header.numBlocks} blocks · d={uorlReport.header.dModel} ·{' '}
                    {uorlReport.header.numExperts} experts
                  </div>
                  {latestNativeSession && onNativeUorlLoaded && (
                    <div className="flex items-center justify-between gap-2 border-t border-[var(--studio-border-hairline)] pt-2.5">
                      <span className="text-[11px] text-[var(--studio-text-muted)]">
                        Ready for live chat (UORL v{uorlReport.header.version} bit-exact).
                      </span>
                      <button
                        type="button"
                        data-testid="use-native-uorl-in-chat"
                        onClick={() =>
                          onNativeUorlLoaded(
                            {
                              ...latestNativeSession,
                              tokenizer: uorlTokenizer ?? latestNativeSession.tokenizer,
                            },
                            true
                          )
                        }
                        className="cursor-pointer rounded-lg bg-[var(--studio-cta-bg)] px-3 py-1 text-xs font-medium text-[var(--studio-cta-fg)] transition-opacity hover:opacity-90 whitespace-nowrap"
                      >
                        Use in Live Chat →
                      </button>
                    </div>
                  )}

                  {uorlModel && (
                    <div className="space-y-2.5 border-t border-[var(--studio-border-hairline)] pt-3">
                      <div className="flex flex-wrap items-center gap-2">
                        <input
                          id="uorl-prompt-input"
                          type="text"
                          value={uorlPrompt}
                          onChange={(e) => setUorlPrompt(e.target.value)}
                          placeholder="Quick 48-token decode test prompt…"
                          className="min-w-[180px] flex-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                        />
                        <select
                          id="uorl-rep-penalty"
                          value={uorlRepPenalty}
                          onChange={(e) => setUorlRepPenalty(Number(e.target.value))}
                          className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2 py-1.5 font-mono text-xs text-[var(--studio-text-primary)] focus:outline-none"
                        >
                          <option value={0}>Rep: Off</option>
                          <option value={24}>Rep: 24</option>
                          <option value={48}>Rep: 48</option>
                          <option value={72}>Rep: 72</option>
                        </select>
                        <button
                          type="button"
                          onClick={() => uorTokInputRef.current?.click()}
                          className="flex cursor-pointer items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] whitespace-nowrap"
                        >
                          <Upload className="h-3 w-3 text-[var(--studio-accent-text)]" />
                          <span>{uorlTokenizerName ? uorlTokenizerName : 'tokenizer.json'}</span>
                        </button>
                        <button
                          type="button"
                          onClick={handleRunUorlLocalGenerate}
                          data-testid="run-uor-lut-local-gen"
                          className="flex cursor-pointer items-center gap-1.5 rounded-lg bg-[var(--studio-accent)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-on-accent)] transition-all hover:brightness-110 whitespace-nowrap"
                        >
                          <Play className="h-3 w-3" />
                          <span>Generate</span>
                        </button>
                      </div>
                      {uorlGenResult && (
                        <div
                          data-testid="uor-lut-gen-output"
                          className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] p-3"
                        >
                          <div className="flex items-center justify-between gap-2 font-mono text-[11px] text-[var(--studio-text-muted)]">
                            <span>{uorlTokenizer ? 'Decoded output' : 'Token IDs'}</span>
                            <span className="tabular-nums text-[var(--studio-success-text)]">
                              {uorlGenResult.tokensPerSec.toLocaleString()} tok/s ·{' '}
                              {uorlGenResult.elapsedMs} ms
                            </span>
                          </div>
                          <div className="mt-1.5 whitespace-pre-wrap break-words font-mono text-xs text-[var(--studio-text-primary)]">
                            {uorlGenResult.decodedText}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </section>

            {/* Quiet Collapsible Advanced Tools */}
            <details className="group rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)]">
              <summary className="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-xs font-medium text-[var(--studio-text-secondary)] transition-colors hover:text-[var(--studio-text-primary)]">
                <span className="flex items-center gap-2">
                  <ChevronRight className="h-3.5 w-3.5 transition-transform group-open:rotate-90" />
                  <span>Advanced tools · v9 WASM prototype · Gate 0 benchmark · source bundle</span>
                </span>
              </summary>
              <div className="space-y-3 border-t border-[var(--studio-border-hairline)] px-4 py-3.5">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={handleBootUorlV9WasmSimd}
                    data-testid="run-uorlv9-wasm-simd"
                    className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] whitespace-nowrap"
                  >
                    <Play className="h-3 w-3 text-[var(--studio-accent-text)]" />
                    <span>Run UORL v9 WASM SIMD128</span>
                  </button>
                  <button
                    type="button"
                    disabled={runningGate0}
                    onClick={handleRunGate0CpuBenchmark}
                    data-testid="run-gate0-cpu-benchmark"
                    className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] disabled:opacity-50 whitespace-nowrap"
                  >
                    {runningGate0 ? (
                      <Loader2 className="h-3 w-3 animate-spin text-[var(--studio-accent-text)]" />
                    ) : (
                      <Play className="h-3 w-3 text-[var(--studio-success)]" />
                    )}
                    <span>{runningGate0 ? 'Measuring…' : 'Gate 0 Multi-Core'}</span>
                  </button>
                  <a
                    href={
                      isStaticDeployment()
                        ? 'https://github.com/casey-allard/R4/archive/refs/heads/main.tar.gz'
                        : '/api/gate1/bundle.tar.gz'
                    }
                    download="uor-r4-native-v20-uorlv9.tar.gz"
                    target={isStaticDeployment() ? '_blank' : undefined}
                    rel={isStaticDeployment() ? 'noreferrer' : undefined}
                    data-testid="download-gate1-bundle"
                    className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] whitespace-nowrap"
                  >
                    <Download className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
                    <span>uor-r4-native-v20.tar.gz</span>
                  </a>
                </div>

                {gate0Reports.length > 0 && (
                  <div
                    data-testid="gate0-results"
                    className="grid grid-cols-1 gap-3 sm:grid-cols-2"
                  >
                    {gate0Reports.map((rep) => (
                      <div
                        key={rep.tierId}
                        className="rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-3"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate font-mono text-xs font-medium text-[var(--studio-text-primary)]">
                            {rep.label}
                          </span>
                          <span className="shrink-0 font-mono text-[11px] text-[var(--studio-success-text)]">
                            {rep.speakerPhaseIsolationPassed ? 'U(1) OK' : 'FAIL'}
                          </span>
                        </div>
                        <div className="mt-1 flex items-baseline gap-2 font-mono tabular-nums">
                          <span className="text-base font-semibold text-[var(--studio-accent-text)]">
                            {rep.multiCoreTokensPerSec.toLocaleString()} tok/s
                          </span>
                          <span className="text-[11px] text-[var(--studio-success-text)]">
                            {rep.workerCount}T · {rep.multiCoreSpeedup}×
                          </span>
                        </div>
                        <div className="mt-0.5 font-mono text-[11px] text-[var(--studio-text-muted)]">
                          1T {rep.tokensPerSec.toLocaleString()} tok/s · {rep.activeKbPerToken} KB/tok ·{' '}
                          {rep.multiCoreParityPassed ? 'bit-exact' : 'mismatch'}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </details>
          </div>
        )}

        {/* TAB 2: BRIDGE (.uor-r4) */}
        {sectionTab === 'bridge' && (
          <div className="space-y-6">
            {/* Active Loaded Bridge Model */}
            {!isConverting && status.loaded && status.config && (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--studio-accent-border)] bg-[var(--studio-bg-card)] px-4 py-3.5">
                <div className="min-w-0">
                  <div className="truncate text-sm font-medium text-[var(--studio-text-primary)]">
                    {status.config.modelId.split('/').pop()}
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[var(--studio-text-secondary)]">
                    {(status.config.convertedBytes / 1048576).toFixed(1)} MB ·{' '}
                    {status.config.numPlanes}-plane · {status.config.avgSnrDb.toFixed(1)} dB ·{' '}
                    {activeKernelLabel}
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={onToggleSpeculativeD11}
                    aria-pressed={useSpeculativeD11}
                    data-testid="toggle-d11-spec-full"
                    className={`cursor-pointer rounded-md px-2.5 py-1 font-mono text-[11px] transition-colors ${
                      useSpeculativeD11
                        ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)]'
                        : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                    }`}
                  >
                    {useSpeculativeD11 ? 'D11 Spec On' : 'Single-Token'}
                  </button>
                  <button
                    type="button"
                    onClick={onToggleSparsemax}
                    aria-pressed={useSparsemax}
                    className={`cursor-pointer rounded-md px-2.5 py-1 font-mono text-[11px] transition-colors ${
                      useSparsemax
                        ? 'bg-[var(--studio-success-soft)] text-[var(--studio-success-text)]'
                        : 'bg-[var(--studio-warning-soft)] text-[var(--studio-warning-text)]'
                    }`}
                  >
                    {useSparsemax ? 'Tsallis-16' : 'Softmax A/B'}
                  </button>
                </div>
              </div>
            )}

            {/* Hosted Pre-Converted Checkpoints */}
            <section aria-label="Hosted pre-converted Hugging Face models" className="space-y-2.5">
              <div className="text-xs font-medium text-[var(--studio-text-secondary)]">
                Hosted Checkpoints (Hugging Face)
              </div>
              <div className="divide-y divide-[var(--studio-border-hairline)] rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)]">
                {PREBUILT_UOR_R4_MODELS.map((model) => {
                  const isLoaded = activeRepoId === model.modelId;
                  return (
                    <div
                      key={model.id}
                      className="flex flex-col justify-between gap-3 px-4 py-3.5 sm:flex-row sm:items-center"
                    >
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-mono text-xs font-semibold text-[var(--studio-text-primary)]">
                            {model.label}
                          </span>
                          <span className="font-mono text-[11px] tabular-nums text-[var(--studio-accent-text)]">
                            {model.sizeLabel} · {model.precisionLabel}
                          </span>
                        </div>
                        <p className="text-xs text-[var(--studio-text-muted)]">{model.description}</p>
                      </div>
                      <div className="shrink-0">
                        {isLoaded ? (
                          <span className="flex items-center gap-1.5 font-mono text-xs text-[var(--studio-success-text)]">
                            <Check className="h-3.5 w-3.5" />
                            <span>Active</span>
                          </span>
                        ) : (
                          <button
                            type="button"
                            data-testid={`download-prebuilt-${model.id}`}
                            disabled={isConverting}
                            onClick={() =>
                              onImportBinaryUrl(model.url, {
                                draftUrl: model.draftUrl,
                                draftFilename: model.draftFilename,
                              })
                            }
                            className="flex cursor-pointer items-center gap-1.5 rounded-lg bg-[var(--studio-cta-bg)] px-3 py-1.5 text-xs font-medium text-[var(--studio-cta-fg)] transition-opacity hover:opacity-90 disabled:opacity-50 whitespace-nowrap"
                          >
                            <CloudDownload className="h-3.5 w-3.5" />
                            <span>Load</span>
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}

                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (!customHfUrl.trim() || isConverting) return;
                    onImportBinaryUrl(customHfUrl.trim());
                  }}
                  className="flex flex-col gap-2 px-4 py-3 sm:flex-row sm:items-center"
                >
                  <div className="relative flex-1">
                    <Link2 className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--studio-text-muted)]" />
                    <input
                      type="text"
                      data-testid="hf-url-input"
                      value={customHfUrl}
                      onChange={(e) => setCustomHfUrl(e.target.value)}
                      disabled={isConverting}
                      placeholder="Custom public Hugging Face .uor-r4.bin URL…"
                      className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] py-1.5 pl-8 pr-3 font-mono text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none disabled:opacity-50"
                    />
                  </div>
                  <button
                    type="submit"
                    data-testid="hf-url-load-btn"
                    disabled={isConverting || !customHfUrl.trim()}
                    className="shrink-0 cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-border-strong)] hover:bg-[var(--studio-bg-hover)] disabled:opacity-45 whitespace-nowrap"
                  >
                    Load URL
                  </button>
                </form>
              </div>
            </section>

            {/* Local .uor-r4.bin + Optional D11 Draft */}
            <section aria-label="Local checkpoint upload" className="space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-[var(--studio-text-secondary)]">
                  Local .uor-r4.bin Checkpoint
                </span>
                <button
                  type="button"
                  onClick={handleDownloadGemma4Script}
                  data-testid="download-gemma4-qat-btn"
                  className="flex cursor-pointer items-center gap-1 text-[11px] text-[var(--studio-accent-text)] transition-colors hover:text-[var(--studio-text-primary)]"
                >
                  <Download className="h-3 w-3" />
                  <span>qat_gemma4_uor_r4.py</span>
                </button>
              </div>

              <div className="divide-y divide-[var(--studio-border-hairline)] rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)]">
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={handleDrop}
                  className={`flex flex-col items-start justify-between gap-3 px-4 py-4 transition-colors sm:flex-row sm:items-center ${
                    isDragging ? 'bg-[var(--studio-accent-soft)]' : ''
                  }`}
                >
                  <div>
                    <div className="text-xs font-medium text-[var(--studio-text-primary)]">
                      Upload local <span className="font-mono text-[var(--studio-accent-text)]">.uor-r4.bin</span>
                    </div>
                    <div className="mt-0.5 text-[11px] text-[var(--studio-text-muted)]">
                      Gemma-4 E4B QAT or v1/v2 bridge exports · cached offline in IndexedDB
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={isConverting}
                    className="shrink-0 cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] disabled:opacity-50"
                  >
                    Choose File
                  </button>
                </div>

                <div className="flex flex-col items-start justify-between gap-3 px-4 py-3 sm:flex-row sm:items-center">
                  <div>
                    <div className="text-xs font-medium text-[var(--studio-text-primary)]">
                      D11 Speculative Draft Table{' '}
                      <span className="font-mono text-[11px] text-[var(--studio-text-muted)]">(.json)</span>
                    </div>
                    <div className="mt-0.5 text-[11px] text-[var(--studio-text-muted)]">
                      Optional cold-start transition table for speculative decoding.
                    </div>
                  </div>
                  <div className="flex shrink-0 items-center gap-2">
                    {(status.distilledDraftEntries ?? 0) > 0 ? (
                      <>
                        <span
                          data-testid="d11-draft-badge"
                          className="flex items-center gap-1 font-mono text-xs tabular-nums text-[var(--studio-success-text)]"
                        >
                          <Check className="h-3.5 w-3.5" />
                          <span>{status.distilledDraftEntries!.toLocaleString()}</span>
                        </span>
                        <button
                          type="button"
                          data-testid="clear-d11-draft-btn"
                          onClick={onClearD11Draft}
                          className="cursor-pointer rounded-md px-2 py-1 text-xs text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-danger-soft)] hover:text-[var(--studio-danger-text)]"
                        >
                          Remove
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        data-testid="upload-d11-draft-btn"
                        disabled={isConverting}
                        onClick={() => draftFileInputRef.current?.click()}
                        className="cursor-pointer rounded-md px-2.5 py-1.5 text-xs text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] disabled:opacity-45"
                      >
                        Attach .json
                      </button>
                    )}
                  </div>
                </div>
              </div>
            </section>

            {/* Featured Coding Presets & SafeTensors Converter */}
            <details open className="group rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)]">
              <summary className="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-xs font-medium text-[var(--studio-text-secondary)] transition-colors hover:text-[var(--studio-text-primary)]">
                <span className="flex items-center gap-2">
                  <ChevronRight className="h-3.5 w-3.5 transition-transform group-open:rotate-90" />
                  <span>Featured Coding Presets &amp; SafeTensors Converter</span>
                </span>
                <span className="flex items-center gap-2 font-mono text-[11px] text-[var(--studio-text-muted)]">
                  <span
                    data-testid="webgpu-headroom-badge"
                    className={`rounded-md border px-1.5 py-0.5 text-[10px] ${
                      webGpuInfo.status === 'ready'
                        ? 'border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] text-[var(--studio-success-text)]'
                        : 'border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] text-[var(--studio-text-muted)]'
                    }`}
                  >
                    {webGpuInfo.status === 'ready'
                      ? webGpuInfo.maxBufferMb
                        ? `WebGPU ready · max ${(webGpuInfo.maxBufferMb / 1024).toFixed(1)} GB`
                        : 'WebGPU ready'
                      : webGpuInfo.status === 'checking'
                        ? 'Probing WebGPU…'
                        : 'CPU WASM fallback'}
                  </span>
                  <span>{numPlanes === 3 ? '3-Plane' : '1-Plane'}</span>
                </span>
              </summary>
              <div className="space-y-3 border-t border-[var(--studio-border-hairline)] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs text-[var(--studio-text-muted)]">
                    Bit-plane packing precision
                  </span>
                  <div
                    className="flex items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-0.5"
                    role="group"
                    aria-label="Bit-plane packing precision"
                  >
                    <button
                      type="button"
                      onClick={() => setNumPlanes(3)}
                      className={`cursor-pointer rounded-md px-2.5 py-1 font-mono text-[11px] transition-colors ${
                        numPlanes === 3
                          ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                          : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                      }`}
                    >
                      3-Plane (4-bit)
                    </button>
                    <button
                      type="button"
                      onClick={() => setNumPlanes(1)}
                      className={`cursor-pointer rounded-md px-2.5 py-1 font-mono text-[11px] transition-colors ${
                        numPlanes === 1
                          ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                          : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                      }`}
                    >
                      1-Plane (1.58-bit)
                    </button>
                  </div>
                </div>
                <div className="divide-y divide-[var(--studio-border-hairline)] rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)]">
                  {OPEN_WEIGHTS_PRESETS.map((preset) => {
                    const isLoaded = activeRepoId === preset.repoId;
                    const targetMb = numPlanes === 3 ? preset.uorR4Mb3Plane : preset.uorR4Mb1Plane;
                    const tightHeadroom =
                      webGpuInfo.status === 'ready' &&
                      webGpuInfo.maxBufferMb !== null &&
                      targetMb > webGpuInfo.maxBufferMb;
                    return (
                      <div
                        key={preset.id}
                        className="flex flex-col justify-between gap-2 px-3.5 py-3 sm:flex-row sm:items-center"
                      >
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-mono text-xs font-medium text-[var(--studio-text-primary)]">
                              {preset.label}
                            </span>
                            {preset.codingRecommended && (
                              <span
                                data-testid="coding-recommended-badge"
                                className="rounded-md border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--studio-accent-text)]"
                              >
                                Recommended for coding
                              </span>
                            )}
                            <span className="font-mono text-[11px] tabular-nums text-[var(--studio-text-muted)]">
                              {preset.paramsLabel} · ~{targetMb} MB
                            </span>
                            {tightHeadroom && (
                              <span className="rounded-md border border-[var(--studio-warning-border)] bg-[var(--studio-warning-soft)] px-1.5 py-0.5 text-[10px] text-[var(--studio-warning)]">
                                Try 1-Plane ({preset.uorR4Mb1Plane} MB)
                              </span>
                            )}
                          </div>
                          <p className="mt-0.5 text-[11px] text-[var(--studio-text-muted)]">
                            {preset.description}
                          </p>
                        </div>
                        {isLoaded ? (
                          <span className="font-mono text-xs text-[var(--studio-success-text)]">
                            Active
                          </span>
                        ) : (
                          <button
                            type="button"
                            disabled={isConverting}
                            onClick={() => onConvertPreset(preset.repoId, numPlanes)}
                            className="shrink-0 cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] disabled:opacity-50"
                          >
                            Convert
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            </details>
          </div>
        )}

        {/* TAB 3: GENERATION & EVAL */}
        {sectionTab === 'generation' && (
          <div className="space-y-5">
            {/* Decoding Controls Card */}
            <div className="divide-y divide-[var(--studio-border-hairline)] rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)]">
              {/* Max Output Tokens */}
              <section aria-label="Response length and output token budget" className="space-y-3 p-4">
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <h2 className="text-xs font-semibold text-[var(--studio-text-primary)]">
                      Max Output Tokens
                    </h2>
                    <p className="mt-0.5 text-[11px] text-[var(--studio-text-muted)]">
                      Auto adapts to the active model and continues long replies seamlessly.
                    </p>
                  </div>
                  <span
                    data-testid="active-max-tokens-badge"
                    className="font-mono text-xs tabular-nums text-[var(--studio-accent-text)]"
                  >
                    {maxOutputTokens === 'auto'
                      ? 'Auto'
                      : `${maxOutputTokens.toLocaleString()} tok`}
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  {MAX_OUTPUT_TOKEN_PRESETS.map((preset) => {
                    const selected = maxOutputTokens === preset.value;
                    return (
                      <button
                        key={String(preset.value)}
                        type="button"
                        onClick={() => {
                          onChangeMaxOutputTokens(preset.value);
                          setCustomTokenInput(
                            typeof preset.value === 'number' ? String(preset.value) : ''
                          );
                        }}
                        className={`cursor-pointer rounded-lg px-2.5 py-1 font-mono text-xs transition-colors ${
                          selected
                            ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)] ring-1 ring-inset ring-[var(--studio-accent-border)]'
                            : 'bg-[var(--studio-bg-recessed)] text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]'
                        }`}
                      >
                        {preset.label}
                      </button>
                    );
                  })}
                  <input
                    type="number"
                    min={MIN_OUTPUT_TOKENS}
                    max={MAX_OUTPUT_TOKENS}
                    step={128}
                    value={customTokenInput}
                    onChange={(e) => setCustomTokenInput(e.target.value)}
                    onBlur={() => {
                      if (!customTokenInput.trim()) return;
                      const next = sanitizeMaxOutputTokens(customTokenInput);
                      onChangeMaxOutputTokens(next);
                      setCustomTokenInput(typeof next === 'number' ? String(next) : '');
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault();
                        if (!customTokenInput.trim()) {
                          onChangeMaxOutputTokens('auto');
                          return;
                        }
                        const next = sanitizeMaxOutputTokens(customTokenInput);
                        onChangeMaxOutputTokens(next);
                        setCustomTokenInput(typeof next === 'number' ? String(next) : '');
                      }
                    }}
                    aria-label="Custom max output tokens"
                    placeholder="Custom…"
                    className="w-24 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1 font-mono text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                  />
                </div>
              </section>

              {/* Thinking Budget */}
              <section
                data-testid="thinking-budget-section"
                aria-label="Thinking budget controls"
                className="space-y-3 p-4"
              >
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <h2 className="text-xs font-semibold text-[var(--studio-text-primary)]">
                      Thinking Budget
                    </h2>
                    <p className="mt-0.5 text-[11px] text-[var(--studio-text-muted)]">
                      Cap internal reasoning tokens for reasoning-capable models.
                    </p>
                  </div>
                  <span
                    data-testid="active-thinking-budget-badge"
                    className="font-mono text-xs tabular-nums text-[var(--studio-accent-text)]"
                  >
                    {formatThinkingBudgetLabel(thinkingBudget)}
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  {THINKING_BUDGET_PRESETS.map((preset) => {
                    const selected = thinkingBudget === preset.value;
                    return (
                      <button
                        key={String(preset.value)}
                        type="button"
                        data-testid={`thinking-budget-${String(preset.value)}`}
                        onClick={() => onChangeThinkingBudget(preset.value)}
                        className={`flex cursor-pointer items-center gap-1.5 rounded-lg px-2.5 py-1 font-mono text-xs transition-colors ${
                          selected
                            ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)] ring-1 ring-inset ring-[var(--studio-accent-border)]'
                            : 'bg-[var(--studio-bg-recessed)] text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]'
                        }`}
                      >
                        <span>{preset.label}</span>
                        <span className="text-[10px] text-[var(--studio-text-muted)]">
                          {preset.tokensHint}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </section>

              {/* Sampling Controls */}
              <section
                data-testid="sampling-controls-section"
                aria-label="Sampling controls"
                className="space-y-3.5 p-4"
              >
                <div className="flex items-center justify-between gap-3">
                  <h2 className="text-xs font-semibold text-[var(--studio-text-primary)]">
                    Sampling
                  </h2>
                  {(generationSettings.temperature !== DEFAULT_GENERATION_SETTINGS.temperature ||
                    generationSettings.topP !== DEFAULT_GENERATION_SETTINGS.topP) && (
                    <button
                      type="button"
                      onClick={() =>
                        onChangeGenerationSettings({
                          ...generationSettings,
                          temperature: DEFAULT_GENERATION_SETTINGS.temperature,
                          topP: DEFAULT_GENERATION_SETTINGS.topP,
                        })
                      }
                      className="cursor-pointer font-mono text-[11px] text-[var(--studio-accent-text)] hover:text-[var(--studio-text-primary)]"
                    >
                      Reset
                    </button>
                  )}
                </div>
                <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <label htmlFor="sampling-temperature" className="text-[var(--studio-text-secondary)]">
                        Temperature
                      </label>
                      <span
                        data-testid="temperature-value"
                        className="font-mono tabular-nums text-[var(--studio-accent-text)]"
                      >
                        {generationSettings.temperature.toFixed(2)}
                      </span>
                    </div>
                    <input
                      id="sampling-temperature"
                      type="range"
                      min={0}
                      max={1.5}
                      step={0.05}
                      value={generationSettings.temperature}
                      onChange={(e) =>
                        onChangeGenerationSettings({
                          ...generationSettings,
                          temperature: Number(e.target.value),
                        })
                      }
                      className="w-full cursor-pointer accent-[var(--studio-accent)]"
                    />
                  </div>
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <label htmlFor="sampling-top-p" className="text-[var(--studio-text-secondary)]">
                        Top-P
                      </label>
                      <span
                        data-testid="top-p-value"
                        className="font-mono tabular-nums text-[var(--studio-accent-text)]"
                      >
                        {generationSettings.topP.toFixed(2)}
                      </span>
                    </div>
                    <input
                      id="sampling-top-p"
                      type="range"
                      min={0.1}
                      max={1.0}
                      step={0.05}
                      value={generationSettings.topP}
                      onChange={(e) =>
                        onChangeGenerationSettings({
                          ...generationSettings,
                          topP: Number(e.target.value),
                        })
                      }
                      className="w-full cursor-pointer accent-[var(--studio-accent)]"
                    />
                  </div>
                </div>
              </section>
            </div>

            {/* Serving Eval & Lawful Audit */}
            <section aria-label="Quick serving evaluation" className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h2 className="text-xs font-medium text-[var(--studio-text-secondary)]">
                  Serving Eval &amp; Lawful Audit
                </h2>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={onToggleSpeculativeD11}
                    aria-pressed={useSpeculativeD11}
                    data-testid="toggle-d11-spec-full"
                    className="cursor-pointer rounded-lg px-2.5 py-1 font-mono text-[11px] text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
                  >
                    {useSpeculativeD11 ? 'D11 Spec: On' : 'D11 Spec: Off'}
                  </button>
                  <button
                    type="button"
                    onClick={() => onRunBenchmark(25000)}
                    className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] whitespace-nowrap"
                  >
                    <Play className="h-3 w-3 text-[var(--studio-accent-text)]" />
                    <span>Run D11 Benchmark</span>
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 divide-y divide-[var(--studio-border-hairline)] rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] sm:grid-cols-3 sm:divide-x sm:divide-y-0">
                <div className="px-4 py-3.5">
                  <div className="text-[11px] text-[var(--studio-text-muted)]">
                    D11 Routing Kernel
                  </div>
                  <div
                    data-testid="benchmark-tok-per-sec"
                    className="mt-1 font-mono text-base font-semibold tabular-nums text-[var(--studio-text-primary)]"
                  >
                    {benchmarkResult ? `${benchmarkResult.tokensPerSec.toLocaleString()} tok/s` : '—'}
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[var(--studio-text-muted)]">
                    {benchmarkResult ? `${benchmarkResult.latencyUsPerToken} µs/tok` : 'Not run yet'}
                  </div>
                </div>
                <div className="px-4 py-3.5">
                  <div className="text-[11px] text-[var(--studio-text-muted)]">
                    4D Hopf Fiber Recall
                  </div>
                  <div className="mt-1 font-mono text-base font-semibold tabular-nums text-[var(--studio-success-text)]">
                    {radialReport.kept4DRecallPct}%
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[var(--studio-text-muted)]">
                    {radialReport.unique4DKeptStates}/{radialReport.totalStates} S³ shells ·{' '}
                    {radialReport.maxReconstructionErrQ30} ULP
                  </div>
                </div>
                <div className="px-4 py-3.5">
                  <div className="text-[11px] text-[var(--studio-text-muted)]">Active Runtime</div>
                  <div className="mt-1 font-mono text-sm font-semibold text-[var(--studio-accent-text)]">
                    {status.loaded
                      ? status.backend === 'webgpu-popcnt'
                        ? 'WebGPU Ternary'
                        : 'WASM Ternary'
                      : latestNativeSession
                        ? `UORL v${latestNativeSession.version}`
                        : 'D11 Integer'}
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] text-[var(--studio-text-muted)]">
                    {status.loaded
                      ? useSparsemax
                        ? 'Tsallis-16 (0 Softmax)'
                        : 'Softmax A/B'
                      : latestNativeSession?.wasmSimdEnabled
                        ? 'WASM SIMD128 · 0 Softmax'
                        : 'Integer bit-plane'}
                  </div>
                </div>
              </div>
            </section>
          </div>
        )}
      </div>
    </div>
  );
}
