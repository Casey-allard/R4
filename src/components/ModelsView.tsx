import { useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronRight,
  CloudDownload,
  Cpu,
  Download,
  ExternalLink,
  Link2,
  Loader2,
  Play,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type { HarnessTarget } from './CursorChatPanel';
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
import type {
  UorQ40CacheInfo,
  UorQ40DownloadProgress,
  UorQ40LoadedInfo,
} from '../engine/uorQ40Client';
import {
  Gate0MultiCoreBenchmarkReport,
  runNativeHopfGate0MultiCoreBenchmark,
} from '../engine/nativeHopfGate0';
import {
  SimpleHfBpeTokenizer,
  UorlLocalGenResult,
  UorlV2Model,
  encodeTextGreedyHfBpe,
  generateWithUorlV2Model,
  parseHfTokenizerJson,
} from '../engine/uorLutLoader';
import {
  HfDownloadProgress,
  PREBUILT_UORLH2_MODELS,
  PrebuiltUorlh2Model,
  UorlPackageIntegrityReport,
  UorlV9BenchmarkResult,
  createDeterministicUorlV9Package,
  fetchUorlPackageFromUrl,
} from '../engine/uorLutWasmEngine';
import {
  type NativeUorlBenchmarkReceipt,
  type NativeUorlLoadedSession,
  generateNativeUorlReply,
  runNativeUorlBenchmark,
} from '../engine/nativeUorlChat';
import {
  type Stage15VerificationReport,
  loadNativeUorlBytesWithWorker,
  loadTileBankBytesWithWorker,
  runStage15VerificationSuite,
  runStage3CTileBankSelfTestInWorker,
} from '../engine/loadNativeUorlFile';
import { isUorAddrTileBankBuffer } from '../engine/uorAddrCodebook';
import {
  type OpfsStorageStats,
  type OpfsStoredPackage,
  deleteOpfsPackage,
  getOpfsStorageStats,
  isOpfsSupported,
  listOpfsPackages,
} from '../engine/uorOpfsStore';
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
  harnessTarget?: HarnessTarget;
  onSelectHarnessTarget?: (target: HarnessTarget) => void;
  uorlh2Stage3AFast?: boolean;
  onToggleUorlh2Stage3AFast?: () => void;
  // Retained optional props for call-site compatibility
  uorq40Loaded?: UorQ40LoadedInfo | null;
  uorq40Cache?: UorQ40CacheInfo | null;
  uorq40Progress?: UorQ40DownloadProgress | null;
  uorq40Loading?: boolean;
  uorq40Error?: string | null;
  onDownloadLoadUorQ40?: (manifestUrl: string) => void;
  onAbortUorQ40?: () => void;
  onUnloadUorQ40?: () => void;
  onClearUorQ40Cache?: (modelId: string) => void;
}

type ModelsSectionTab = 'models' | 'generation';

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
  harnessTarget,
  onSelectHarnessTarget,
  uorlh2Stage3AFast = true,
  onToggleUorlh2Stage3AFast,
}: ModelsViewProps) {
  const [sectionTab, setSectionTab] = useState<ModelsSectionTab>('models');
  const [numPlanes, setNumPlanes] = useState<TernaryPlaneMode>(3);
  const [isDragging, setIsDragging] = useState(false);
  const [customHfUrl, setCustomHfUrl] = useState('');
  const [hfUorlUrl, setHfUorlUrl] = useState('');
  const [customTokenInput, setCustomTokenInput] = useState<string>(
    typeof maxOutputTokens === 'number' ? String(maxOutputTokens) : ''
  );

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const draftFileInputRef = useRef<HTMLInputElement | null>(null);
  const uorLutInputRef = useRef<HTMLInputElement | null>(null);
  const uorTokInputRef = useRef<HTMLInputElement | null>(null);

  const [uorlModel, setUorlModel] = useState<UorlV2Model | null>(null);
  const [uorlTokenizer, setUorlTokenizer] = useState<SimpleHfBpeTokenizer | null>(null);
  const [uorlTokenizerName, setUorlTokenizerName] = useState<string | null>(null);
  const [customTokenizerJsonText, setCustomTokenizerJsonText] = useState<string | null>(null);
  const [uorlError, setUorlError] = useState<string | null>(null);
  const [uorlLoading, setUorlLoading] = useState(false);
  const [hfProgress, setHfProgress] = useState<HfDownloadProgress | null>(null);
  const [hfDownloading, setHfDownloading] = useState(false);
  const [downloadingPresetId, setDownloadingPresetId] = useState<string | null>(null);
  const [uorlV9Bench, setUorlV9Bench] = useState<UorlV9BenchmarkResult | null>(null);
  const [uorlV9Integrity, setUorlV9Integrity] = useState<UorlPackageIntegrityReport | null>(null);
  const [uorlPrompt, setUorlPrompt] = useState('The capital of France is');
  const [uorlGenResult, setUorlGenResult] = useState<UorlLocalGenResult | null>(null);
  const [uorlGeneratingLocal, setUorlGeneratingLocal] = useState(false);

  const [latestNativeSession, setLatestNativeSession] = useState<NativeUorlLoadedSession | null>(
    activeNativeUorl ?? null
  );
  const [benchmarkReceipt, setBenchmarkReceipt] = useState<NativeUorlBenchmarkReceipt | null>(null);
  const [benchmarkRunning, setBenchmarkRunning] = useState(false);
  const [stage15Running, setStage15Running] = useState(false);
  const [stage15Report, setStage15Report] = useState<Stage15VerificationReport | null>(null);
  const [gate0Reports, setGate0Reports] = useState<Gate0MultiCoreBenchmarkReport[]>([]);
  const [runningGate0, setRunningGate0] = useState(false);
  const [opfsPackages, setOpfsPackages] = useState<OpfsStoredPackage[]>([]);
  const [opfsStats, setOpfsStats] = useState<OpfsStorageStats | null>(null);
  const [opfsBusy, setOpfsBusy] = useState(false);
  const [opfsStatusMsg, setOpfsStatusMsg] = useState<string | null>(null);
  const [webGpuInfo, setWebGpuInfo] = useState<{
    readonly status: 'checking' | 'ready' | 'unavailable';
    readonly maxBufferMb: number | null;
  }>({ status: 'checking', maxBufferMb: null });

  const refreshOpfsCatalog = async () => {
    try {
      if (!isOpfsSupported()) return;
      const [pkgs, stats] = await Promise.all([listOpfsPackages(), getOpfsStorageStats()]);
      setOpfsPackages(pkgs);
      setOpfsStats(stats);
    } catch {
      // Non-fatal in private browsing
    }
  };

  useEffect(() => {
    void refreshOpfsCatalog();
  }, []);

  useEffect(() => {
    if (activeNativeUorl && activeNativeUorl.id !== latestNativeSession?.id) {
      setLatestNativeSession(activeNativeUorl);
    }
  }, [activeNativeUorl, latestNativeSession?.id]);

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

  const applyLoadedDetailedResult = (
    detailed: Awaited<ReturnType<typeof loadNativeUorlBytesWithWorker>>,
    openInChat: boolean,
    overrideTokenizer?: { tok: SimpleHfBpeTokenizer; label: string }
  ) => {
    setBenchmarkReceipt(null);
    setStage15Report(null);
    setOpfsStatusMsg(null);
    const { session, embeddedTokenizerJson, v9Bench, v9Integrity } = detailed;

    let finalSession = session;
    if (overrideTokenizer) {
      setUorlTokenizer(overrideTokenizer.tok);
      setUorlTokenizerName(overrideTokenizer.label);
      finalSession = { ...session, tokenizer: overrideTokenizer.tok };
    } else if (embeddedTokenizerJson && !customTokenizerJsonText) {
      try {
        const parsedTok = parseHfTokenizerJson(embeddedTokenizerJson, session.vocabSize);
        setUorlTokenizer(parsedTok);
        setUorlTokenizerName(`embedded inside .uor-lut v${session.version}`);
      } catch {
        // Ignore malformed optional embedded tokenizer
      }
    }

    if (session.version === 9 && v9Bench) {
      setUorlV9Bench(v9Bench);
      setUorlV9Integrity(v9Integrity ?? null);
      setUorlModel(null);
    } else {
      setUorlV9Bench(null);
      setUorlV9Integrity(null);
      setUorlModel(finalSession.v2Model ?? null);
    }

    setLatestNativeSession(finalSession);
    onNativeUorlLoaded?.(finalSession, openInChat);
  };

  const loadUorlBytes = async (
    buf: ArrayBuffer | Uint8Array,
    sourceLabel: string,
    opts?: { openInChat?: boolean; tokenizerJson?: string | null; tokenizerLabel?: string }
  ) => {
    setUorlError(null);
    setUorlGenResult(null);
    setUorlLoading(true);
    try {
      const rawBytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
      if (sourceLabel.toLowerCase().endsWith('.uort') || isUorAddrTileBankBuffer(rawBytes)) {
        const res = await loadTileBankBytesWithWorker(rawBytes, sourceLabel, {
          persistToOpfs: isOpfsSupported(),
        });
        await refreshOpfsCatalog();
        setOpfsStatusMsg(
          `Verified ${res.tileBank.filename} · ${res.tileBank.compression.uniqueTiles} unique tiles (${res.tileBank.compression.dedupRatio.toFixed(1)}× dedup · ${res.tileBank.compression.effectiveBitsPerWeight.toFixed(2)} bpw)`
        );
        return;
      }
      const tokText = opts?.tokenizerJson ?? customTokenizerJsonText;
      const detailed = await loadNativeUorlBytesWithWorker(rawBytes, sourceLabel, {
        fallbackTokenizer: uorlTokenizer,
        customTokenizerJson: tokText,
        preferWorker: true,
      });
      let overrideTok: { tok: SimpleHfBpeTokenizer; label: string } | undefined;
      if (opts?.tokenizerJson) {
        try {
          overrideTok = {
            tok: parseHfTokenizerJson(opts.tokenizerJson, detailed.session.vocabSize),
            label: opts.tokenizerLabel ?? 'companion tokenizer.json',
          };
        } catch {
          // Non-fatal if companion tokenizer fails to parse
        }
      }
      applyLoadedDetailedResult(detailed, Boolean(opts?.openInChat), overrideTok);
    } finally {
      setUorlLoading(false);
    }
  };

  const handleDownloadUorlh2Preset = async (preset: PrebuiltUorlh2Model) => {
    setDownloadingPresetId(preset.id);
    setHfDownloading(true);
    setUorlError(null);
    setHfProgress(null);
    try {
      const tokPromise = fetch(preset.tokenizerUrl, { mode: 'cors' })
        .then(async (r) => (r.ok ? await r.text() : null))
        .catch(() => null);
      const [{ bytes }, tokText] = await Promise.all([
        fetchUorlPackageFromUrl(preset.url, (p) => setHfProgress(p)),
        tokPromise,
      ]);
      if (tokText) {
        setCustomTokenizerJsonText(tokText);
      } else {
        setOpfsStatusMsg(
          'Warning: companion tokenizer32k.json could not be fetched; using byte fallback until you attach it manually.'
        );
      }
      await loadUorlBytes(bytes, preset.filename, {
        openInChat: true,
        tokenizerJson: tokText,
        tokenizerLabel: `${preset.repoId}/tokenizer32k.json`,
      });
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
    } finally {
      setHfDownloading(false);
      setDownloadingPresetId(null);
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
      const label = resolvedUrl.split('/').pop() || 'huggingface.uorlh2';
      await loadUorlBytes(bytes, `${label}${fromCache ? ' (cached)' : ''}`, { openInChat: false });
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
    } finally {
      setHfDownloading(false);
    }
  };

  const handleUorLutFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      await loadUorlBytes(buf, file.name, { openInChat: false });
    } catch (err) {
      setUorlModel(null);
      setUorlV9Bench(null);
      setUorlError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleUorTokenizerFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setUorlError(null);
    try {
      const text = await file.text();
      const vocab = uorlModel?.header.vocabSize ?? latestNativeSession?.vocabSize;
      const tok = parseHfTokenizerJson(text, vocab);
      setCustomTokenizerJsonText(text);
      setUorlTokenizer(tok);
      setUorlTokenizerName(file.name);
      if (latestNativeSession) {
        if (latestNativeSession.workerClient) {
          await latestNativeSession.workerClient.setTokenizerJson(text);
        }
        const updatedSession: NativeUorlLoadedSession = {
          ...latestNativeSession,
          tokenizer: tok,
        };
        setLatestNativeSession(updatedSession);
        onNativeUorlLoaded?.(updatedSession, false);
      }
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleBootUorlV9WasmSimd = async () => {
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
      await loadUorlBytes(bytes, 'uor-r4-v9-simd128-ref.uor-lut');
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRunUorlLocalGenerate = async () => {
    if (latestNativeSession && !uorlV9Bench) {
      setUorlGeneratingLocal(true);
      setUorlError(null);
      try {
        const res = await generateNativeUorlReply(
          latestNativeSession,
          uorlPrompt.trim() || 'The capital of France is',
          { maxNewTokens: 48, repPenaltyQ8: 48, rawPrompt: true }
        );
        setUorlGenResult({
          tokenIds: [],
          decodedText: res.text,
          tokensPerSec: res.tokensPerSec,
          elapsedMs: res.elapsedMs,
        });
      } catch (err) {
        setUorlError(err instanceof Error ? err.message : String(err));
      } finally {
        setUorlGeneratingLocal(false);
      }
      return;
    }
    if (!uorlModel) return;
    const vocab = uorlModel.header.vocabSize;
    const promptIds = uorlTokenizer
      ? encodeTextGreedyHfBpe(uorlTokenizer, uorlPrompt.trim() || 'The')
      : Array.from(new TextEncoder().encode(uorlPrompt.trim() || 'Hello'), (b) => b % vocab);
    setUorlGenResult(generateWithUorlV2Model(uorlModel, promptIds, 48, 48, uorlTokenizer));
  };

  const handleRunNativeBenchmark = async () => {
    if (!latestNativeSession) return;
    setBenchmarkRunning(true);
    setUorlError(null);
    try {
      setBenchmarkReceipt(await runNativeUorlBenchmark(latestNativeSession, 64));
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
    } finally {
      setBenchmarkRunning(false);
    }
  };

  const handleRunStage15Verify = async () => {
    if (!latestNativeSession) return;
    setStage15Running(true);
    setUorlError(null);
    try {
      const report = await runStage15VerificationSuite(latestNativeSession);
      setStage15Report(report);
      setBenchmarkReceipt(report.benchmark);
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
    } finally {
      setStage15Running(false);
    }
  };

  const handleRunStage3CTileBankSelfTest = async () => {
    setOpfsBusy(true);
    setUorlError(null);
    setOpfsStatusMsg('Verifying Stage 3C 8×8 UorAddrTileBank & OpfsChunkPager…');
    try {
      const res = await runStage3CTileBankSelfTestInWorker(4096);
      await refreshOpfsCatalog();
      setOpfsStatusMsg(
        `Verified ${res.tileBank.filename}: ${res.tileBank.compression.uniqueTiles}/${res.tileBank.compression.totalTileSlots} unique tiles (${res.tileBank.compression.dedupRatio.toFixed(1)}× dedup · ${res.tileBank.compression.effectiveBitsPerWeight.toFixed(2)} bpw)`
      );
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
      setOpfsStatusMsg(null);
    } finally {
      setOpfsBusy(false);
    }
  };

  const handleDeleteFromOpfs = async (pkgId: string) => {
    setOpfsBusy(true);
    try {
      const res = await deleteOpfsPackage(pkgId);
      await refreshOpfsCatalog();
      if (res.deleted) {
        setOpfsStatusMsg(`Removed cached package · reclaimed ${res.reclaimedChunks} chunk(s)`);
      }
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
    } finally {
      setOpfsBusy(false);
    }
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
      const lowerName = file.name.toLowerCase();
      if (
        lowerName.endsWith('.uorlh2') ||
        lowerName.endsWith('.uor-lut') ||
        lowerName.endsWith('.uort')
      ) {
        void file
          .arrayBuffer()
          .then((buf) => loadUorlBytes(buf, file.name))
          .catch((err) => {
            setUorlError(err instanceof Error ? err.message : String(err));
          });
      } else if (lowerName.endsWith('.json')) {
        onImportD11DraftFile(file);
      } else {
        onImportBinaryFile(file);
      }
    }
  };

  const t7Preset = PREBUILT_UORLH2_MODELS[0];
  const coderPreset = PREBUILT_UOR_R4_MODELS[0];
  const activeRepoId = status.config?.modelId ?? null;
  const hopfActive = !harnessTarget || harnessTarget.kind === 'hopf-local';
  const t7Loaded = Boolean(
    latestNativeSession &&
      (latestNativeSession.filename.includes('t7_tiled_int5') ||
        latestNativeSession.filename.toLowerCase().endsWith('.uorlh2') ||
        latestNativeSession.uorlh2Engine)
  );
  const t7Active = harnessTarget?.kind === 'native-uorl' && t7Loaded;
  const coderLoaded = Boolean(status.loaded && coderPreset && activeRepoId === coderPreset.modelId);
  const coderActive = harnessTarget?.kind === 'converted-local' && coderLoaded;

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
          accept=".uorlh2,.uor-lut,.uort"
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

        {/* Minimal Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--studio-border-hairline)] pb-4">
          <div className="space-y-1">
            <h2 className="text-sm font-semibold text-[var(--studio-text-primary)]">Models</h2>
            <p className="text-xs text-[var(--studio-text-muted)]">
              Three clean options ready to run locally in your browser.
            </p>
          </div>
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

        {/* Clean 2-Tab Navigation */}
        <div
          role="tablist"
          aria-label="Models sections"
          className="inline-flex items-center gap-1 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-1"
        >
          {(
            [
              { id: 'models', label: 'Models' },
              { id: 'generation', label: 'Generation & Eval' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={sectionTab === tab.id}
              onClick={() => setSectionTab(tab.id)}
              className={`cursor-pointer rounded-lg px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                sectionTab === tab.id
                  ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                  : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Live Download / Conversion Progress (for .uor-r4.bin) */}
        {isConverting && (
          <section
            aria-label="Model download or conversion progress"
            className="space-y-2.5 rounded-xl border border-[var(--studio-accent-border)] bg-[var(--studio-bg-card)] p-4"
          >
            <div className="flex items-center justify-between gap-3 text-xs">
              <span className="flex min-w-0 items-center gap-2 font-medium text-[var(--studio-accent-text)]">
                <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
                <span className="truncate">{progress?.message ?? 'Downloading & packing weights…'}</span>
              </span>
              <div className="flex shrink-0 items-center gap-3">
                <span className="font-mono tabular-nums text-[var(--studio-text-primary)]">
                  {progress?.percent ?? 0}%
                </span>
                <button
                  type="button"
                  onClick={onAbortConvert}
                  aria-label="Cancel download"
                  className="cursor-pointer rounded p-1 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--studio-bg-recessed)]">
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

        {uorlError && (
          <div className="rounded-xl border border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] px-4 py-3 text-xs text-[var(--studio-danger-text)]">
            {uorlError}
          </div>
        )}

        {/* TAB 1: CURATED 3-MODEL SHELF */}
        {sectionTab === 'models' && (
          <div className="space-y-5">
            <div className="grid grid-cols-1 gap-3.5">
              {/* 1. Basic 4D Hopf (Built-in) */}
              <section
                data-testid="model-card-hopf"
                className={`flex flex-col justify-between gap-4 rounded-2xl border bg-[var(--studio-bg-card)] p-5 sm:flex-row sm:items-center ${
                  hopfActive
                    ? 'border-[var(--studio-accent-border)]'
                    : 'border-[var(--studio-border)]'
                }`}
              >
                <div className="min-w-0 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-sm font-semibold text-[var(--studio-text-primary)]">
                      Basic 4D Hopf
                    </h3>
                    <span className="rounded-full bg-[var(--studio-bg-recessed)] px-2 py-0.5 font-mono text-[10.5px] text-[var(--studio-text-secondary)]">
                      Built-in · 0 MB · Instant
                    </span>
                  </div>
                  <p className="text-xs text-[var(--studio-text-muted)]">
                    Local pure-integer 4D Hopf / S³ reference manifold — zero download, always available for geometry &amp; routing checks.
                  </p>
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  {hopfActive ? (
                    <span className="inline-flex items-center gap-1.5 rounded-full bg-[var(--studio-success-soft)] px-3 py-1 font-mono text-[11px] font-medium text-[var(--studio-success-text)]">
                      <Check className="h-3.5 w-3.5" />
                      <span>Active in Chat</span>
                    </span>
                  ) : (
                    <button
                      type="button"
                      data-testid="use-hopf-btn"
                      onClick={() => onSelectHarnessTarget?.({ kind: 'hopf-local' })}
                      className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3.5 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] whitespace-nowrap"
                    >
                      Use in Chat
                    </button>
                  )}
                </div>
              </section>

              {/* 2. UOR-R4 T7 Pure-S³ (.uorlh2) */}
              {t7Preset && (
                <section
                  data-testid="model-card-t7-uorlh2"
                  className={`space-y-3 rounded-2xl border bg-[var(--studio-bg-card)] p-5 ${
                    t7Active
                      ? 'border-[var(--studio-accent-border)]'
                      : 'border-[var(--studio-border)]'
                  }`}
                >
                  <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-start">
                    <div className="min-w-0 space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <h3 className="text-sm font-semibold text-[var(--studio-text-primary)]">
                          {t7Preset.label}
                        </h3>
                        <span className="rounded-full bg-[var(--studio-accent-soft)] px-2 py-0.5 font-mono text-[10.5px] font-medium text-[var(--studio-accent-text)]">
                          Native Pure-S³ · {t7Preset.sizeLabel} · 0 FP
                        </span>
                        <span className="rounded-full bg-[var(--studio-warning-soft)] px-2 py-0.5 font-mono text-[10.5px] text-[var(--studio-warning-text)]">
                          Early Preview · 0/30 coding
                        </span>
                      </div>
                      <div className="font-mono text-[11px] tabular-nums text-[var(--studio-text-secondary)]">
                        {t7Preset.dramLabel} DRAM · {t7Preset.speedLabel} · Multi-Core WASM SIMD128
                      </div>
                      <p className="text-xs text-[var(--studio-text-muted)]">
                        Pure-integer multi-tiered spherical harmonic checkpoint (200M-token Phase-A speed &amp; format proof — not yet coherent). Auto-loads <span className="font-mono">tokenizer32k.json</span>.
                      </p>
                      <a
                        href={t7Preset.repoUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 font-mono text-[11px] text-[var(--studio-accent-text)] hover:underline"
                      >
                        <span>Hugging Face ({t7Preset.repoId})</span>
                        <ExternalLink className="h-3 w-3" />
                      </a>
                    </div>

                    <div className="flex shrink-0 flex-wrap items-center gap-2">
                      {onToggleUorlh2Stage3AFast && (
                        <div
                          className="inline-flex items-center rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-0.5 font-mono text-[10.5px]"
                          role="group"
                          aria-label="UORL-H v2 execution tier"
                        >
                          <button
                            type="button"
                            data-testid="uorlh2-mode-stage3a"
                            aria-pressed={uorlh2Stage3AFast}
                            onClick={() => {
                              if (!uorlh2Stage3AFast) onToggleUorlh2Stage3AFast();
                            }}
                            className={`cursor-pointer rounded-md px-2 py-1 transition-colors whitespace-nowrap ${
                              uorlh2Stage3AFast
                                ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)]'
                                : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                            }`}
                          >
                            Stage 3A Fast
                          </button>
                          <button
                            type="button"
                            data-testid="uorlh2-mode-full"
                            aria-pressed={!uorlh2Stage3AFast}
                            onClick={() => {
                              if (uorlh2Stage3AFast) onToggleUorlh2Stage3AFast();
                            }}
                            className={`cursor-pointer rounded-md px-2 py-1 transition-colors whitespace-nowrap ${
                              !uorlh2Stage3AFast
                                ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                                : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                            }`}
                          >
                            Full Deep
                          </button>
                        </div>
                      )}
                      {t7Active ? (
                        <span className="inline-flex items-center gap-1.5 rounded-full bg-[var(--studio-success-soft)] px-3 py-1 font-mono text-[11px] font-medium text-[var(--studio-success-text)]">
                          <Check className="h-3.5 w-3.5" />
                          <span>Active in Chat</span>
                        </span>
                      ) : t7Loaded && latestNativeSession ? (
                        <button
                          type="button"
                          onClick={() => onNativeUorlLoaded?.(latestNativeSession, true)}
                          className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3.5 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] whitespace-nowrap"
                        >
                          Use in Chat
                        </button>
                      ) : (
                        <button
                          type="button"
                          data-testid="download-t7-uorlh2-btn"
                          disabled={hfDownloading || uorlLoading}
                          onClick={() => void handleDownloadUorlh2Preset(t7Preset)}
                          className="flex cursor-pointer items-center gap-1.5 rounded-lg bg-[var(--studio-cta-bg)] px-3.5 py-1.5 text-xs font-medium text-[var(--studio-cta-fg)] transition-opacity hover:opacity-90 disabled:opacity-50 whitespace-nowrap"
                        >
                          {downloadingPresetId === t7Preset.id ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <CloudDownload className="h-3.5 w-3.5" />
                          )}
                          <span>
                            {downloadingPresetId === t7Preset.id
                              ? 'Downloading…'
                              : 'Download & Load'}
                          </span>
                        </button>
                      )}
                    </div>
                  </div>

                  {downloadingPresetId === t7Preset.id && hfProgress && (
                    <div className="space-y-1.5 border-t border-[var(--studio-border-hairline)] pt-3">
                      <div className="flex items-center justify-between font-mono text-[11px] tabular-nums text-[var(--studio-text-secondary)]">
                        <span>
                          {hfProgress.fromCache
                            ? `Loaded from browser cache (${(hfProgress.loadedBytes / (1024 * 1024)).toFixed(1)} MB)`
                            : `${(hfProgress.loadedBytes / (1024 * 1024)).toFixed(1)} / ${(hfProgress.totalBytes / (1024 * 1024)).toFixed(1)} MB · ${hfProgress.mbPerSec} MB/s`}
                        </span>
                        <span>{hfProgress.percent}%</span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--studio-bg-recessed)]">
                        <div
                          className="h-full bg-[var(--studio-accent)] transition-all duration-150"
                          style={{ width: `${Math.max(4, hfProgress.percent)}%` }}
                        />
                      </div>
                    </div>
                  )}
                </section>
              )}

              {/* 3. Qwen2.5-Coder-1.5B-Instruct (.uor-r4.bin) */}
              {coderPreset && (
                <section
                  data-testid="model-card-qwen25-coder-15b"
                  className={`flex flex-col justify-between gap-4 rounded-2xl border bg-[var(--studio-bg-card)] p-5 sm:flex-row sm:items-start ${
                    coderActive
                      ? 'border-[var(--studio-accent-border)]'
                      : 'border-[var(--studio-border)]'
                  }`}
                >
                  <div className="min-w-0 space-y-1.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-sm font-semibold text-[var(--studio-text-primary)]">
                        {coderPreset.label}
                      </h3>
                      <span className="rounded-full bg-[var(--studio-accent-soft)] px-2 py-0.5 font-mono text-[10.5px] font-medium text-[var(--studio-accent-text)]">
                        {coderPreset.precisionLabel} · {coderPreset.sizeLabel} · Coding
                      </span>
                    </div>
                    <div className="font-mono text-[11px] text-[var(--studio-text-secondary)]">
                      WebGPU / WASM SIMD128 · Offline IndexedDB Cache
                    </div>
                    <p className="text-xs text-[var(--studio-text-muted)]">
                      Compiled bridge coding specialist for real chat, refactoring, and multi-step tool calls directly in the browser.
                    </p>
                    <a
                      href={`https://huggingface.co/${coderPreset.repoId}`}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 font-mono text-[11px] text-[var(--studio-accent-text)] hover:underline"
                    >
                      <span>Hugging Face ({coderPreset.repoId})</span>
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  </div>

                  <div className="flex shrink-0 flex-wrap items-center gap-2">
                    {coderActive ? (
                      <span className="inline-flex items-center gap-1.5 rounded-full bg-[var(--studio-success-soft)] px-3 py-1 font-mono text-[11px] font-medium text-[var(--studio-success-text)]">
                        <Check className="h-3.5 w-3.5" />
                        <span>Active in Chat</span>
                      </span>
                    ) : coderLoaded ? (
                      <button
                        type="button"
                        onClick={() => onSelectHarnessTarget?.({ kind: 'converted-local' })}
                        className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3.5 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] whitespace-nowrap"
                      >
                        Use in Chat
                      </button>
                    ) : (
                      <button
                        type="button"
                        data-testid={`download-prebuilt-${coderPreset.id}`}
                        disabled={isConverting}
                        onClick={() => onImportBinaryUrl(coderPreset.url)}
                        className="flex cursor-pointer items-center gap-1.5 rounded-lg bg-[var(--studio-cta-bg)] px-3.5 py-1.5 text-xs font-medium text-[var(--studio-cta-fg)] transition-opacity hover:opacity-90 disabled:opacity-50 whitespace-nowrap"
                      >
                        <CloudDownload className="h-3.5 w-3.5" />
                        <span>Download &amp; Load</span>
                      </button>
                    )}
                  </div>
                </section>
              )}
            </div>

            {/* Active Native Session Quick Check (only shown when a native model is loaded) */}
            {latestNativeSession && !uorlV9Bench && (
              <section className="space-y-3 rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div className="truncate font-mono text-xs font-medium text-[var(--studio-text-primary)]">
                      Loaded: {latestNativeSession.filename}
                    </div>
                    <div className="mt-0.5 flex flex-wrap items-center gap-2 font-mono text-[11px] text-[var(--studio-text-muted)]">
                      <span>
                        {(latestNativeSession.fileBytes / (1024 * 1024)).toFixed(2)} MiB ·{' '}
                        {latestNativeSession.wasmSimdEnabled ? 'WASM SIMD128' : 'Integer'} ·{' '}
                        Tokenizer: {uorlTokenizerName ?? (latestNativeSession.tokenizer ? 'loaded' : 'byte fallback')}
                      </span>
                      <span
                        data-testid="native-active-workers-badge"
                        className="rounded-md bg-[var(--studio-accent-soft)] px-1.5 py-0.5 text-[10px] text-[var(--studio-accent-text)]"
                      >
                        W={latestNativeSession.activeWorkers ?? 1} core{(latestNativeSession.activeWorkers ?? 1) > 1 ? 's' : ''}
                      </span>
                      {latestNativeSession.crossOriginIsolated === false && (
                        <span className="rounded-md bg-[var(--studio-warning-soft)] px-1.5 py-0.5 text-[10px] text-[var(--studio-warning-text)]">
                          COOP/COEP off — reload tab for multi-core
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => uorTokInputRef.current?.click()}
                      className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2.5 py-1 text-xs text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]"
                    >
                      Tokenizer .json
                    </button>
                    <button
                      type="button"
                      disabled={benchmarkRunning}
                      onClick={() => void handleRunNativeBenchmark()}
                      className="flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2.5 py-1 text-xs text-[var(--studio-text-primary)] disabled:opacity-50"
                    >
                      {benchmarkRunning ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <Cpu className="h-3 w-3 text-[var(--studio-accent-text)]" />
                      )}
                      <span>Benchmark</span>
                    </button>
                  </div>
                </div>
                {benchmarkReceipt && (
                  <div className="rounded-lg bg-[var(--studio-bg-recessed)] px-3 py-2 font-mono text-[11px] tabular-nums text-[var(--studio-text-secondary)]">
                    {benchmarkReceipt.decodeTokPerSec.toLocaleString()} tok/s decode ·{' '}
                    {benchmarkReceipt.prefillTokPerSec.toLocaleString()} tok/s prefill ·{' '}
                    {benchmarkReceipt.decodeMs.toFixed(1)} ms / {benchmarkReceipt.decodeTokens} tok ·{' '}
                    {benchmarkReceipt.parityValid ? 'parity OK' : benchmarkReceipt.parityLabel}
                  </div>
                )}
                <div className="flex flex-col gap-2 sm:flex-row">
                  <input
                    type="text"
                    value={uorlPrompt}
                    onChange={(e) => setUorlPrompt(e.target.value)}
                    placeholder="Quick raw prompt…"
                    className="min-w-0 flex-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 font-mono text-xs text-[var(--studio-text-primary)]"
                  />
                  <button
                    type="button"
                    disabled={uorlGeneratingLocal}
                    onClick={() => void handleRunUorlLocalGenerate()}
                    className="shrink-0 cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] disabled:opacity-50"
                  >
                    {uorlGeneratingLocal ? 'Running…' : 'Test Generate'}
                  </button>
                </div>
                {uorlGenResult && (
                  <div className="rounded-lg bg-[var(--studio-bg-recessed)] p-3 font-mono text-[11px] text-[var(--studio-text-secondary)]">
                    <div className="mb-1 text-[var(--studio-accent-text)]">
                      {uorlGenResult.tokensPerSec.toLocaleString()} tok/s · {uorlGenResult.elapsedMs} ms
                    </div>
                    <div className="whitespace-pre-wrap break-words text-[var(--studio-text-primary)]">
                      {uorlGenResult.decodedText || '(empty output)'}
                    </div>
                  </div>
                )}
              </section>
            )}

            {/* Collapsible Custom Models, Local Files & Advanced Tools */}
            <details className="group rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)]">
              <summary className="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-xs font-medium text-[var(--studio-text-secondary)] transition-colors hover:text-[var(--studio-text-primary)]">
                <span className="flex items-center gap-2">
                  <ChevronRight className="h-3.5 w-3.5 transition-transform group-open:rotate-90" />
                  <span>Custom Models, Local Files &amp; Advanced Tools</span>
                </span>
                <span className="font-mono text-[10.5px] text-[var(--studio-text-muted)]">
                  {webGpuInfo.status === 'ready' ? 'WebGPU ready' : 'CPU WASM'}
                </span>
              </summary>

              <div className="space-y-5 border-t border-[var(--studio-border-hairline)] p-4">
                {/* Local file drop zone */}
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={handleDrop}
                  className={`flex flex-col items-start justify-between gap-3 rounded-xl border border-dashed px-4 py-3.5 transition-colors sm:flex-row sm:items-center ${
                    isDragging
                      ? 'border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)]'
                      : 'border-[var(--studio-border)] bg-[var(--studio-bg-recessed)]'
                  }`}
                >
                  <div className="flex items-center gap-3">
                    <Upload className="h-4 w-4 shrink-0 text-[var(--studio-accent-text)]" />
                    <div className="text-xs text-[var(--studio-text-secondary)]">
                      Drop or pick <span className="font-mono text-[var(--studio-text-primary)]">.uorlh2</span>,{' '}
                      <span className="font-mono text-[var(--studio-text-primary)]">.uor-lut</span>,{' '}
                      <span className="font-mono text-[var(--studio-text-primary)]">.uor-r4.bin</span>, or{' '}
                      <span className="font-mono text-[var(--studio-text-primary)]">.json</span>
                    </div>
                  </div>
                  <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => uorLutInputRef.current?.click()}
                      className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-xs text-[var(--studio-text-primary)]"
                    >
                      .uorlh2 / .uor-lut
                    </button>
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      disabled={isConverting}
                      className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-xs text-[var(--studio-text-primary)] disabled:opacity-50"
                    >
                      .uor-r4.bin
                    </button>
                    <button
                      type="button"
                      onClick={() => uorTokInputRef.current?.click()}
                      className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-xs text-[var(--studio-text-primary)]"
                    >
                      tokenizer.json
                    </button>
                  </div>
                </div>

                {/* Custom HF URLs */}
                <div className="space-y-2.5">
                  <div className="flex flex-col gap-2 sm:flex-row">
                    <div className="relative flex-1">
                      <Link2 className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--studio-text-muted)]" />
                      <input
                        type="text"
                        data-testid="hf-uorl-url-input"
                        value={hfUorlUrl}
                        onChange={(e) => setHfUorlUrl(e.target.value)}
                        placeholder="Custom hf://org/repo/model.uorlh2 or .uor-lut URL…"
                        className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] py-1.5 pl-8 pr-3 font-mono text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)]"
                      />
                    </div>
                    <button
                      type="button"
                      disabled={hfDownloading || !hfUorlUrl.trim()}
                      onClick={() => void handleFetchHfUorl()}
                      className="shrink-0 cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] disabled:opacity-45"
                    >
                      Load Native URL
                    </button>
                  </div>

                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      if (!customHfUrl.trim() || isConverting) return;
                      onImportBinaryUrl(customHfUrl.trim());
                    }}
                    className="flex flex-col gap-2 sm:flex-row"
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
                        className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] py-1.5 pl-8 pr-3 font-mono text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] disabled:opacity-50"
                      />
                    </div>
                    <button
                      type="submit"
                      data-testid="hf-url-load-btn"
                      disabled={isConverting || !customHfUrl.trim()}
                      className="shrink-0 cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] disabled:opacity-45"
                    >
                      Load Bridge URL
                    </button>
                  </form>
                </div>

                {/* Optional D11 draft table */}
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3.5 py-2.5">
                  <div className="text-xs text-[var(--studio-text-secondary)]">
                    Optional D11 Speculative Draft Table (`.json`)
                  </div>
                  {(status.distilledDraftEntries ?? 0) > 0 ? (
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs text-[var(--studio-success-text)]">
                        {status.distilledDraftEntries!.toLocaleString()} entries
                      </span>
                      <button
                        type="button"
                        onClick={onClearD11Draft}
                        className="cursor-pointer text-xs text-[var(--studio-danger-text)] hover:underline"
                      >
                        Remove
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      disabled={isConverting}
                      onClick={() => draftFileInputRef.current?.click()}
                      className="cursor-pointer rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-xs text-[var(--studio-text-primary)] disabled:opacity-45"
                    >
                      Attach .json
                    </button>
                  )}
                </div>

                {/* OPFS cache cleanup */}
                <div className="space-y-2 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-medium text-[var(--studio-text-secondary)]">
                      OPFS Local Cache
                      {opfsStats
                        ? ` · ${(opfsStats.storedDiskBytes / (1024 * 1024)).toFixed(1)} MB (${opfsPackages.length} pkg)`
                        : ''}
                    </span>
                    <button
                      type="button"
                      disabled={opfsBusy || !isOpfsSupported()}
                      onClick={() => void handleRunStage3CTileBankSelfTest()}
                      className="cursor-pointer rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-[11px] text-[var(--studio-text-primary)] disabled:opacity-45"
                    >
                      Verify 8×8 Tile Bank
                    </button>
                  </div>
                  {opfsStatusMsg && (
                    <div className="font-mono text-[11px] text-[var(--studio-accent-text)]">
                      {opfsStatusMsg}
                    </div>
                  )}
                  {opfsPackages.length > 0 && (
                    <div className="divide-y divide-[var(--studio-border-hairline)]">
                      {opfsPackages.map((pkg) => (
                        <div key={pkg.id} className="flex items-center justify-between gap-2 py-1.5 text-xs">
                          <span className="truncate font-mono text-[var(--studio-text-secondary)]">
                            {pkg.filename} ({(pkg.totalBytes / (1024 * 1024)).toFixed(1)} MB)
                          </span>
                          <button
                            type="button"
                            disabled={opfsBusy}
                            onClick={() => void handleDeleteFromOpfs(pkg.id)}
                            className="cursor-pointer text-[var(--studio-danger-text)] hover:underline"
                          >
                            Delete
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* In-browser SafeTensors converter */}
                <div className="space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-medium text-[var(--studio-text-secondary)]">
                      In-Browser SafeTensors Converter
                    </span>
                    <div className="flex items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-0.5">
                      <button
                        type="button"
                        onClick={() => setNumPlanes(3)}
                        className={`cursor-pointer rounded-md px-2 py-0.5 font-mono text-[11px] ${
                          numPlanes === 3
                            ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                            : 'text-[var(--studio-text-muted)]'
                        }`}
                      >
                        3-Plane
                      </button>
                      <button
                        type="button"
                        onClick={() => setNumPlanes(1)}
                        className={`cursor-pointer rounded-md px-2 py-0.5 font-mono text-[11px] ${
                          numPlanes === 1
                            ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                            : 'text-[var(--studio-text-muted)]'
                        }`}
                      >
                        1-Plane
                      </button>
                    </div>
                  </div>
                  <div className="divide-y divide-[var(--studio-border-hairline)] rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)]">
                    {OPEN_WEIGHTS_PRESETS.map((preset) => {
                      const targetMb = numPlanes === 3 ? preset.uorR4Mb3Plane : preset.uorR4Mb1Plane;
                      return (
                        <div
                          key={preset.id}
                          className="flex items-center justify-between gap-3 px-3.5 py-2.5"
                        >
                          <div className="min-w-0">
                            <div className="truncate font-mono text-xs text-[var(--studio-text-primary)]">
                              {preset.label}{' '}
                              <span className="text-[var(--studio-text-muted)]">
                                · ~{targetMb} MB
                              </span>
                            </div>
                          </div>
                          {activeRepoId === preset.repoId ? (
                            <span className="font-mono text-xs text-[var(--studio-success-text)]">
                              Active
                            </span>
                          ) : (
                            <button
                              type="button"
                              disabled={isConverting}
                              onClick={() => onConvertPreset(preset.repoId, numPlanes)}
                              className="shrink-0 cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-xs text-[var(--studio-text-primary)] disabled:opacity-50"
                            >
                              Convert
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Native Diagnostics */}
                <div className="space-y-2.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void handleBootUorlV9WasmSimd()}
                      data-testid="run-uorlv9-wasm-simd"
                      className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)]"
                    >
                      Run UORL v9 Prototype
                    </button>
                    <button
                      type="button"
                      disabled={runningGate0}
                      onClick={() => void handleRunGate0CpuBenchmark()}
                      data-testid="run-gate0-cpu-benchmark"
                      className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)] disabled:opacity-50"
                    >
                      {runningGate0 ? 'Measuring…' : 'Gate 0 Multi-Core'}
                    </button>
                    {latestNativeSession && (
                      <button
                        type="button"
                        disabled={stage15Running}
                        onClick={() => void handleRunStage15Verify()}
                        data-testid="run-stage15-verify"
                        className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)] disabled:opacity-50"
                      >
                        {stage15Running ? 'Running Stage 15…' : 'Stage 15 Suite'}
                      </button>
                    )}
                    <a
                      href={
                        isStaticDeployment()
                          ? 'https://github.com/casey-allard/R4/archive/refs/heads/main.tar.gz'
                          : '/api/gate1/bundle.tar.gz'
                      }
                      download="uor-r4-native-v20-uorlv9.tar.gz"
                      target={isStaticDeployment() ? '_blank' : undefined}
                      rel={isStaticDeployment() ? 'noreferrer' : undefined}
                      className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]"
                    >
                      <Download className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
                      <span>Source Bundle</span>
                    </a>
                  </div>

                  {uorlV9Bench && latestNativeSession?.version === 9 && (
                    <div className="rounded-lg bg-[var(--studio-bg-recessed)] px-3 py-2 font-mono text-[11px] text-[var(--studio-text-secondary)]">
                      v9 WASM SIMD128: {uorlV9Bench.singleThreadTokensPerSec.toLocaleString()} tok/s ·{' '}
                      {uorlV9Bench.fileKb} KB · SHA-256:{' '}
                      {uorlV9Integrity?.valid
                        ? uorlV9Integrity.weightsPayloadSha256Computed.slice(0, 10)
                        : 'verified'}
                    </div>
                  )}

                  {stage15Report && (
                    <div className="rounded-lg bg-[var(--studio-bg-recessed)] px-3 py-2 font-mono text-[11px] text-[var(--studio-text-secondary)]">
                      Stage 15: {stage15Report.recallMatched ? 'RECALL OK' : 'CHECK'} ·{' '}
                      {stage15Report.benchmark.decodeTokPerSec.toLocaleString()} tok/s decode
                    </div>
                  )}

                  {gate0Reports.length > 0 && (
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      {gate0Reports.map((rep) => (
                        <div
                          key={rep.tierId}
                          className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-2.5 font-mono text-[11px]"
                        >
                          <div className="text-[var(--studio-text-primary)]">{rep.label}</div>
                          <div className="text-[var(--studio-accent-text)]">
                            {rep.multiCoreTokensPerSec.toLocaleString()} tok/s ({rep.workerCount}T)
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </details>
          </div>
        )}

        {/* TAB 2: GENERATION & EVAL */}
        {sectionTab === 'generation' && (
          <div className="space-y-5">
            <div className="divide-y divide-[var(--studio-border-hairline)] rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)]">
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

            <section aria-label="Quick serving evaluation" className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h2 className="text-xs font-medium text-[var(--studio-text-secondary)]">
                  Serving Eval &amp; Lawful Audit
                </h2>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={onToggleSparsemax}
                    aria-pressed={useSparsemax}
                    className="cursor-pointer rounded-lg px-2.5 py-1 font-mono text-[11px] text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
                  >
                    {useSparsemax ? 'Tsallis-16: On' : 'Softmax A/B'}
                  </button>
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
                        ? latestNativeSession.uorlh2Engine
                          ? 'UORLH2 Pure-S³'
                          : `UORL v${latestNativeSession.version}`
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
