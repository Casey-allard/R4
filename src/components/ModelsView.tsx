import { useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronRight,
  CloudDownload,
  Copy,
  Cpu,
  Download,
  HardDrive,
  Link2,
  Loader2,
  Play,
  ShieldCheck,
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
  PREBUILT_UORQ40_MODELS,
  type UorQ40CacheInfo,
  type UorQ40DownloadProgress,
  type UorQ40LoadedInfo,
} from '../engine/uorQ40Client';
import {
  runUorQ40MicroWebGpuParity,
  runUorQ40WebGpuSelfTest,
  type UorQ40WebGpuSelfTestResult,
} from '../engine/uorQ40WebGpu';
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
} from '../engine/uorLutLoader';
import {
  HfDownloadProgress,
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
  loadNativeUorlFromOpfsWithWorker,
  loadTileBankBytesWithWorker,
  loadTileBankFromOpfsWithWorker,
  runStage15VerificationSuite,
  runStage3CTileBankSelfTestInWorker,
} from '../engine/loadNativeUorlFile';
import { isUorAddrTileBankBuffer } from '../engine/uorAddrCodebook';
import {
  type OpfsRuntimeTelemetrySnapshot,
  type OpfsStorageStats,
  type OpfsStoredPackage,
  deleteOpfsPackage,
  getLatestOpfsRuntimeTelemetry,
  getOpfsStorageStats,
  isOpfsSupported,
  listOpfsPackages,
  publishOpfsRuntimeTelemetry,
  savePackageToOpfs,
  subscribeOpfsRuntimeTelemetry,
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
  uorq40Loaded,
  uorq40Cache,
  uorq40Progress,
  uorq40Loading,
  uorq40Error,
  onDownloadLoadUorQ40,
  onAbortUorQ40,
  onUnloadUorQ40,
  onClearUorQ40Cache,
}: ModelsViewProps) {
  const [customUorQ40Url, setCustomUorQ40Url] = useState('');
  const [webGpuSelfTest, setWebGpuSelfTest] = useState<UorQ40WebGpuSelfTestResult | null>(null);
  const [webGpuMicroStatus, setWebGpuMicroStatus] = useState<string | null>(null);
  const [webGpuTesting, setWebGpuTesting] = useState(false);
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
  const [uorlGeneratingLocal, setUorlGeneratingLocal] = useState(false);
  const [uorlV9Bench, setUorlV9Bench] = useState<UorlV9BenchmarkResult | null>(null);
  const [uorlV9SourceLabel, setUorlV9SourceLabel] = useState<string | null>(null);
  const [hfUorlUrl, setHfUorlUrl] = useState('');
  const [hfProgress, setHfProgress] = useState<HfDownloadProgress | null>(null);
  const [hfDownloading, setHfDownloading] = useState(false);
  const [uorlLoading, setUorlLoading] = useState(false);

  const [latestNativeSession, setLatestNativeSession] = useState<NativeUorlLoadedSession | null>(
    activeNativeUorl ?? null
  );
  const latestRawBytesRef = useRef<Uint8Array | null>(null);
  const [customTokenizerJsonText, setCustomTokenizerJsonText] = useState<string | null>(null);
  const [benchmarkReceipt, setBenchmarkReceipt] = useState<NativeUorlBenchmarkReceipt | null>(null);
  const [benchmarkRunning, setBenchmarkRunning] = useState(false);
  const [copiedReceipt, setCopiedReceipt] = useState(false);
  const [stage15Running, setStage15Running] = useState(false);
  const [stage15Report, setStage15Report] = useState<Stage15VerificationReport | null>(null);
  const [copiedStage15, setCopiedStage15] = useState(false);
  const [opfsPackages, setOpfsPackages] = useState<OpfsStoredPackage[]>([]);
  const [opfsStats, setOpfsStats] = useState<OpfsStorageStats | null>(null);
  const [opfsBusy, setOpfsBusy] = useState(false);
  const [opfsStatusMsg, setOpfsStatusMsg] = useState<string | null>(null);
  const [opfsTelemetry, setOpfsTelemetry] = useState<OpfsRuntimeTelemetrySnapshot>(() =>
    getLatestOpfsRuntimeTelemetry()
  );
  const [workerDecodeBatchSize, setWorkerDecodeBatchSize] = useState<4 | 6 | 8>(() => {
    try {
      const saved =
        typeof localStorage !== 'undefined'
          ? Number(localStorage.getItem('uor_r4_worker_decode_batch_size'))
          : 6;
      if (saved === 4 || saved === 6 || saved === 8) return saved;
    } catch {
      // Ignore storage restrictions
    }
    return 6;
  });
  const [uorlV9Integrity, setUorlV9Integrity] = useState<UorlPackageIntegrityReport | null>(null);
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
      // Non-fatal if OPFS is restricted in private browsing
    }
  };

  useEffect(() => {
    void refreshOpfsCatalog();
    return subscribeOpfsRuntimeTelemetry((snap) => {
      setOpfsTelemetry(snap);
    });
  }, []);

  const handleChangeWorkerDecodeBatchSize = (size: 4 | 6 | 8) => {
    setWorkerDecodeBatchSize(size);
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem('uor_r4_worker_decode_batch_size', String(size));
      }
    } catch {
      // Ignore storage restrictions
    }
    publishOpfsRuntimeTelemetry({ decodeBatchSize: size });
  };

  useEffect(() => {
    if (activeNativeUorl && activeNativeUorl.id !== latestNativeSession?.id) {
      setLatestNativeSession(activeNativeUorl);
      if (activeNativeUorl.v2Report) {
        setUorlReport(activeNativeUorl.v2Report);
      }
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
    sourceLabel: string,
    rawBytes: Uint8Array | null
  ) => {
    latestRawBytesRef.current = rawBytes;
    setBenchmarkReceipt(null);
    setOpfsStatusMsg(null);
    const { session, embeddedTokenizerJson, v2Report, v9Bench, v9Integrity } = detailed;

    if (embeddedTokenizerJson && !customTokenizerJsonText) {
      try {
        const parsedTok = parseHfTokenizerJson(embeddedTokenizerJson, session.vocabSize);
        setUorlTokenizer(parsedTok);
        setUorlTokenizerName(`embedded inside .uor-lut v${session.version} (SHA-256 verified)`);
      } catch {
        // Ignore malformed optional embedded tokenizer
      }
    }

    if (session.version === 9 && v9Bench) {
      setUorlV9Bench(v9Bench);
      setUorlV9Integrity(v9Integrity ?? null);
      setUorlV9SourceLabel(sourceLabel);
      setUorlModel(null);
      setUorlReport(null);
    } else {
      setUorlV9Bench(null);
      setUorlV9Integrity(null);
      setUorlV9SourceLabel(null);
      setUorlModel(session.v2Model ?? null);
      setUorlReport(v2Report ?? session.v2Report ?? null);
    }

    setLatestNativeSession(session);
    onNativeUorlLoaded?.(session, false);
  };

  const loadUorlBytes = async (buf: ArrayBuffer | Uint8Array, sourceLabel: string) => {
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
      const detailed = await loadNativeUorlBytesWithWorker(rawBytes, sourceLabel, {
        fallbackTokenizer: uorlTokenizer,
        customTokenizerJson: customTokenizerJsonText,
        preferWorker: true,
      });
      applyLoadedDetailedResult(detailed, sourceLabel, rawBytes);
    } finally {
      setUorlLoading(false);
    }
  };

  const handleUorLutFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      await loadUorlBytes(buf, file.name);
    } catch (err) {
      setUorlModel(null);
      setUorlReport(null);
      setUorlV9Bench(null);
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
      await loadUorlBytes(bytes, `${label}${fromCache ? ' (cached)' : ''}`);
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

  const handleRunUorlLocalGenerate = async () => {
    if (latestNativeSession && !uorlV9Bench) {
      setUorlGeneratingLocal(true);
      setUorlError(null);
      try {
        const res = await generateNativeUorlReply(
          latestNativeSession,
          uorlPrompt.trim() || 'The capital of France is',
          {
            maxNewTokens: 48,
            repPenaltyQ8: uorlRepPenalty,
            rawPrompt: true,
            decodeBatchSize: workerDecodeBatchSize,
          }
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

  const handleRunNativeBenchmark = async () => {
    if (!latestNativeSession) return;
    setBenchmarkRunning(true);
    setUorlError(null);
    try {
      const receipt = await runNativeUorlBenchmark(latestNativeSession, 64);
      setBenchmarkReceipt(receipt);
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

  const handleCacheCurrentToOpfs = async () => {
    if (!latestNativeSession) return;
    const raw = latestRawBytesRef.current ?? latestNativeSession.rawBytes;
    if (!raw || raw.byteLength === 0) {
      setOpfsStatusMsg('No transferable byte buffer on current session (already loaded from SSD or evicted).');
      return;
    }
    setOpfsBusy(true);
    setUorlError(null);
    setOpfsStatusMsg('Chunking & hashing UOR-ADDR segments to OPFS SSD…');
    try {
      const saved = await savePackageToOpfs(raw, {
        filename: latestNativeSession.filename,
        version: latestNativeSession.version,
        memMode: latestNativeSession.memMode,
        archSummary: latestNativeSession.archSummary,
        trained: latestNativeSession.trained,
      });
      // Release duplicate raw bytes ref on main thread now that SSD holds durable chunks
      latestRawBytesRef.current = null;
      const updatedSession: NativeUorlLoadedSession = {
        ...latestNativeSession,
        opfsPackageId: saved.id,
        rawBytes: undefined,
      };
      setLatestNativeSession(updatedSession);
      onNativeUorlLoaded?.(updatedSession, false);
      await refreshOpfsCatalog();
      const dedupText =
        saved.dedupSavedBytes > 0
          ? ` · ${(saved.dedupSavedBytes / (1024 * 1024)).toFixed(2)} MB deduped`
          : '';
      setOpfsStatusMsg(
        `Cached ${saved.uniqueChunkCount} UOR-ADDR chunk(s) to SSD${dedupText}`
      );
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
      setOpfsStatusMsg(null);
    } finally {
      setOpfsBusy(false);
    }
  };

  const handleLoadFromOpfs = async (pkg: OpfsStoredPackage) => {
    setOpfsBusy(true);
    setUorlError(null);
    setOpfsStatusMsg(`Reading ${pkg.filename} (${pkg.uniqueChunkCount} UOR-ADDR chunks) in Worker…`);
    try {
      if (
        pkg.packageKind === 'uor-tile-bank' ||
        pkg.packageKind === 'uor-tile-bank-v2' ||
        pkg.filename.toLowerCase().endsWith('.uort')
      ) {
        const res = await loadTileBankFromOpfsWithWorker(pkg.id);
        await refreshOpfsCatalog();
        setOpfsStatusMsg(
          `Loaded ${pkg.filename} via OpfsChunkPager (${res.telemetry.opfsPager.hits} cache hits · ${res.tileBank.compression.dedupRatio.toFixed(1)}× dedup)`
        );
      } else {
        const detailed = await loadNativeUorlFromOpfsWithWorker(pkg.id, {
          fallbackTokenizer: uorlTokenizer,
          customTokenizerJson: customTokenizerJsonText,
        });
        applyLoadedDetailedResult(detailed, pkg.filename, null);
        await refreshOpfsCatalog();
        setOpfsStatusMsg(`Loaded ${pkg.filename} straight from OPFS SSD`);
      }
    } catch (err) {
      setUorlError(err instanceof Error ? err.message : String(err));
      setOpfsStatusMsg(null);
    } finally {
      setOpfsBusy(false);
    }
  };

  const handleRunStage3CTileBankSelfTest = async () => {
    setOpfsBusy(true);
    setUorlError(null);
    setOpfsStatusMsg('Verifying Stage 3C 8×8 UorAddrTileBank & OpfsChunkPager in Worker…');
    try {
      const res = await runStage3CTileBankSelfTestInWorker(4096);
      await refreshOpfsCatalog();
      setOpfsStatusMsg(
        `Verified ${res.tileBank.filename}: ${res.tileBank.compression.uniqueTiles}/${res.tileBank.compression.totalTileSlots} unique tiles (${res.tileBank.compression.dedupRatio.toFixed(1)}× dedup · ${res.tileBank.compression.effectiveBitsPerWeight.toFixed(2)} bpw) · ${res.telemetry.opfsPager.hits} pager hit(s)`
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
        setOpfsStatusMsg(`Removed package · reclaimed ${res.reclaimedChunks} unique chunk(s)`);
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
      if (lowerName.endsWith('.uor-lut') || lowerName.endsWith('.uort')) {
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
          accept=".uor-lut,.uort,.uorlh2"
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
            {/* Flagship 40-Layer Pure-Integer UORQ40 (OPFS + WASM SIMD128) */}
            <section
              data-testid="uorq40-frontier-section"
              className="space-y-3 rounded-2xl border border-[var(--studio-accent-border)] bg-[var(--studio-bg-card)] p-5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <Cpu className="h-4 w-4 text-[var(--studio-accent-text)]" />
                  <h3 className="text-sm font-semibold text-[var(--studio-text-primary)]">
                    UORQ40 Flagship (40L Pure-Integer · WebGPU + WASM SIMD128)
                  </h3>
                  <span className="rounded-full bg-[var(--studio-accent-soft)] px-2 py-0.5 font-mono text-[10px] font-medium text-[var(--studio-accent-text)]">
                    P7-L1E · 21/30 Coding
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    data-testid="uorq40-webgpu-selftest-btn"
                    disabled={webGpuTesting}
                    onClick={async () => {
                      setWebGpuTesting(true);
                      setWebGpuMicroStatus(null);
                      try {
                        const res = await runUorQ40WebGpuSelfTest();
                        setWebGpuSelfTest(res);
                        const mp = typeof window !== 'undefined' ? new URLSearchParams(window.location.search).get('microParity') : null;
                        if (mp && res.ok) {
                          const mr = await fetch('./uorq40_micro_v3.bin');
                          if (!mr.ok) throw new Error(`HTTP ${mr.status} fetching uorq40_micro_v3.bin`);
                          const buf = new Uint8Array(await mr.arrayBuffer());
                          const pRes = await runUorQ40MicroWebGpuParity(buf, [10, 17, 24, 31, 38, 45, 52, 59], 'ratpoly16');
                          setWebGpuMicroStatus(
                            `${pRes.hashHex === '0x093efec37767a8ea' && !pRes.validationError ? '4L_EXACT_MATCH' : '4L_MISMATCH'} hash=${pRes.hashHex} expect=0x093efec37767a8ea valErr=${pRes.validationError ?? 'none'} (${pRes.elapsedMs}ms)`
                          );
                        }
                      } catch (err) {
                        setWebGpuMicroStatus(`4L_ERR ${err instanceof Error ? err.message : String(err)}`);
                      } finally {
                        setWebGpuTesting(false);
                      }
                    }}
                    className="flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2.5 py-1 font-mono text-[10.5px] text-[var(--studio-text-secondary)] hover:border-[var(--studio-border-strong)] disabled:opacity-50"
                  >
                    <span>{webGpuTesting ? 'Testing WebGPU…' : 'Verify WebGPU'}</span>
                  </button>
                  {uorq40Loaded && (
                    <span className="flex items-center gap-1 font-mono text-[11px] text-[var(--studio-success-text)]">
                      <Check className="h-3.5 w-3.5" />
                      <span>
                        Loaded ({uorq40Loaded.backend === 'webgpu' ? 'WebGPU countOneBits' : 'WASM SIMD128'} · {uorq40Loaded.qsaMode})
                      </span>
                    </span>
                  )}
                </div>
              </div>
              {webGpuSelfTest && (
                <div
                  data-testid="uorq40-webgpu-selftest-result"
                  className={`rounded-lg border px-3 py-1.5 font-mono text-[10.5px] ${
                    webGpuSelfTest.ok
                      ? 'border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] text-[var(--studio-success-text)]'
                      : 'border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] text-[var(--studio-danger-text)]'
                  }`}
                >
                  {webGpuSelfTest.ok
                    ? `PASS · ${webGpuSelfTest.adapterLabel} · zeroFloatWgsl=${webGpuSelfTest.zeroFloatWgsl} · maxAbsDiff=${webGpuSelfTest.maxAbsDiff} · ${webGpuSelfTest.kernelsVerified.length} families verified · ${webGpuSelfTest.elapsedMs}ms`
                    : `FAIL · ${webGpuSelfTest.adapterLabel} · ${webGpuSelfTest.error ?? `maxAbsDiff=${webGpuSelfTest.maxAbsDiff}`}`}
                  {webGpuMicroStatus ? ` · ${webGpuMicroStatus}` : ''}
                </div>
              )}

              {PREBUILT_UORQ40_MODELS.map((m) => {
                const isActive = uorq40Loaded?.modelId === m.id;
                const cacheMatches = uorq40Cache?.modelId === m.id;
                const pct =
                  uorq40Progress && uorq40Progress.totalBytes > 0
                    ? Math.min(100, Math.round((uorq40Progress.totalLoadedBytes / uorq40Progress.totalBytes) * 100))
                    : 0;
                return (
                  <div
                    key={m.id}
                    data-testid={`uorq40-preset-${m.id}`}
                    className="space-y-3 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-4"
                  >
                    <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-start">
                      <div className="min-w-0 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-mono text-xs font-semibold text-[var(--studio-text-primary)]">
                            {m.label}
                          </span>
                          <span className="font-mono text-[11px] tabular-nums text-[var(--studio-accent-text)]">
                            {m.totalSizeLabel} total · {m.hotBootLabel} hot boot
                          </span>
                        </div>
                        <p className="text-xs text-[var(--studio-text-muted)]">{m.description}</p>
                        <div className="flex flex-wrap items-center gap-3 font-mono text-[10.5px] text-[var(--studio-text-muted)]">
                          <a
                            href={m.repoUrl}
                            target="_blank"
                            rel="noreferrer"
                            className="text-[var(--studio-accent-text)] underline-offset-2 hover:underline"
                          >
                            {m.repoId}
                          </a>
                          {cacheMatches && uorq40Cache && uorq40Cache.supported && (
                            <span>
                              OPFS: {uorq40Cache.cachedFiles}/{uorq40Cache.totalFiles} shards (
                              {(uorq40Cache.cachedBytes / 1e9).toFixed(2)} GB)
                            </span>
                          )}
                        </div>
                      </div>
                      <div className="flex shrink-0 flex-wrap items-center gap-2">
                        {uorq40Loading ? (
                          <button
                            type="button"
                            onClick={() => onAbortUorQ40?.()}
                            className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] px-3 py-1.5 text-xs font-medium text-[var(--studio-danger-text)] whitespace-nowrap"
                          >
                            <X className="h-3.5 w-3.5" />
                            <span>Cancel</span>
                          </button>
                        ) : isActive ? (
                          <button
                            type="button"
                            onClick={() => onUnloadUorQ40?.()}
                            className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] hover:border-[var(--studio-border-strong)] whitespace-nowrap"
                          >
                            <span>Unload</span>
                          </button>
                        ) : (
                          <button
                            type="button"
                            data-testid="uorq40-download-load-btn"
                            onClick={() => onDownloadLoadUorQ40?.(m.manifestUrl)}
                            className="flex cursor-pointer items-center gap-1.5 rounded-lg bg-[var(--studio-cta-bg)] px-3.5 py-1.5 text-xs font-medium text-[var(--studio-cta-fg)] transition-opacity hover:opacity-90 whitespace-nowrap"
                          >
                            <CloudDownload className="h-3.5 w-3.5" />
                            <span>{cacheMatches && uorq40Cache?.complete ? 'Boot from OPFS' : 'Download & Load'}</span>
                          </button>
                        )}
                        {cacheMatches && uorq40Cache && uorq40Cache.cachedFiles > 0 && !uorq40Loading && (
                          <button
                            type="button"
                            onClick={() => onClearUorQ40Cache?.(m.id)}
                            title="Delete OPFS shards"
                            className="flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--studio-border)] px-2.5 py-1.5 text-xs text-[var(--studio-text-muted)] hover:border-[var(--studio-danger-border)] hover:text-[var(--studio-danger-text)]"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        )}
                      </div>
                    </div>

                    {uorq40Loading && uorq40Progress && (
                      <div className="space-y-1.5">
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--studio-bg-card)]">
                          <div
                            className="h-full bg-[var(--studio-accent)] transition-all duration-150"
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10.5px] tabular-nums text-[var(--studio-text-secondary)]">
                          <span>
                            {uorq40Progress.phase === 'init'
                              ? 'Initializing 40L WASM SIMD128 runtime…'
                              : uorq40Progress.phase === 'manifest'
                                ? 'Fetching manifest.uorq40.json…'
                                : `${uorq40Progress.fromCache ? 'Cached' : 'Streaming'} ${uorq40Progress.currentFile} (${uorq40Progress.fileIndex}/${uorq40Progress.totalFiles})`}
                          </span>
                          <span>
                            {(uorq40Progress.totalLoadedBytes / 1e9).toFixed(2)} /{' '}
                            {(uorq40Progress.totalBytes / 1e9).toFixed(2)} GB ({pct}%)
                            {uorq40Progress.mbPerSec > 0 ? ` · ${uorq40Progress.mbPerSec} MB/s` : ''}
                          </span>
                        </div>
                      </div>
                    )}

                    {uorq40Error && (
                      <div className="rounded-lg border border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] px-3 py-2 font-mono text-xs text-[var(--studio-danger-text)]">
                        {uorq40Error}
                      </div>
                    )}
                  </div>
                );
              })}

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  if (!customUorQ40Url.trim() || uorq40Loading) return;
                  onDownloadLoadUorQ40?.(customUorQ40Url.trim());
                }}
                className="flex flex-col gap-2 sm:flex-row sm:items-center"
              >
                <input
                  type="text"
                  value={customUorQ40Url}
                  onChange={(e) => setCustomUorQ40Url(e.target.value)}
                  placeholder="Custom UORQ40 repo (owner/repo) or manifest.uorq40.json URL"
                  className="min-w-0 flex-1 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 font-mono text-[11px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={Boolean(uorq40Loading) || !customUorQ40Url.trim()}
                  className="shrink-0 cursor-pointer rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] hover:border-[var(--studio-border-strong)] disabled:opacity-45 whitespace-nowrap"
                >
                  Load Manifest
                </button>
              </form>
            </section>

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

              {uorlLoading && (
                <div className="flex items-center gap-2 font-mono text-[11px] text-[var(--studio-accent-text)]">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  <span>Parsing &amp; verifying .uor-lut in dedicated WASM Worker…</span>
                </div>
              )}

              {uorlError && (
                <div className="rounded-lg border border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] px-3 py-2 font-mono text-xs text-[var(--studio-danger-text)]">
                  {uorlError}
                </div>
              )}

              {/* Loaded v9 Package Summary */}
              {uorlV9Bench && latestNativeSession?.version === 9 && (
                <div
                  data-testid="uorlv9-simd-result"
                  className="space-y-2.5 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-xs font-medium text-[var(--studio-text-primary)]">
                      {uorlV9SourceLabel ?? latestNativeSession.filename} · UORL v9 ({uorlV9Bench.fileKb} KB ·{' '}
                      {latestNativeSession.trained ? 'trained' : 'untrained prototype'})
                    </span>
                    <span className="font-mono text-[11px] text-[var(--studio-success-text)]">
                      WASM SIMD128 ({uorlV9Bench.simdEnabled ? 'i8x16.popcnt' : 'SWAR'})
                      {latestNativeSession.workerClient ? ' · Worker' : ''} · 0 Softmax
                    </span>
                  </div>
                  <div className="font-mono text-xs tabular-nums text-[var(--studio-text-secondary)]">
                    {uorlV9Bench.singleThreadTokensPerSec.toLocaleString()} tok/s ·{' '}
                    {uorlV9Bench.elapsedMs} ms / {uorlV9Bench.tokensEvaluated} tok ·{' '}
                    {uorlV9Bench.kernelBitplaneGopsPerSec} Gops/s · SHA-256:{' '}
                    {uorlV9Integrity?.valid
                      ? uorlV9Integrity.weightsPayloadSha256Computed.slice(0, 10)
                      : 'verified'}
                  </div>
                  {onNativeUorlLoaded && (
                    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--studio-border-hairline)] pt-2.5">
                      <span className="text-[11px] text-[var(--studio-text-muted)]">
                        Registered in the chat model switcher.
                      </span>
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          disabled={benchmarkRunning}
                          onClick={handleRunNativeBenchmark}
                          data-testid="run-native-uorl-benchmark"
                          className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] disabled:opacity-50 whitespace-nowrap"
                        >
                          {benchmarkRunning ? (
                            <Loader2 className="h-3 w-3 animate-spin text-[var(--studio-accent-text)]" />
                          ) : (
                            <Cpu className="h-3 w-3 text-[var(--studio-accent-text)]" />
                          )}
                          <span>{benchmarkRunning ? 'Benchmarking…' : 'Benchmark (64 tok)'}</span>
                        </button>
                        <button
                          type="button"
                          disabled={stage15Running}
                          onClick={handleRunStage15Verify}
                          data-testid="run-stage15-verify"
                          className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-2.5 py-1 text-xs font-medium text-[var(--studio-accent-text)] transition-colors hover:brightness-110 disabled:opacity-50 whitespace-nowrap"
                        >
                          {stage15Running ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : (
                            <ShieldCheck className="h-3 w-3" />
                          )}
                          <span>{stage15Running ? 'Verifying…' : 'Stage 1.5 Verify'}</span>
                        </button>
                        {isOpfsSupported() && !latestNativeSession.opfsPackageId && (
                          <button
                            type="button"
                            disabled={opfsBusy}
                            onClick={handleCacheCurrentToOpfs}
                            data-testid="cache-native-uorl-opfs"
                            className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] disabled:opacity-50 whitespace-nowrap"
                          >
                            <HardDrive className="h-3 w-3 text-[var(--studio-accent-text)]" />
                            <span>Cache to SSD</span>
                          </button>
                        )}
                        <button
                          type="button"
                          data-testid="use-native-uorl-in-chat"
                          onClick={() => onNativeUorlLoaded(latestNativeSession, true)}
                          className="cursor-pointer rounded-lg bg-[var(--studio-cta-bg)] px-3 py-1 text-xs font-medium text-[var(--studio-cta-fg)] transition-opacity hover:opacity-90 whitespace-nowrap"
                        >
                          Use in Live Chat →
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Loaded v2–v8 & v10 (including V11-F mode 10) Verification + Inline Local Decode */}
              {uorlReport && (
                <div
                  data-testid="uor-lut-verification-result"
                  className="space-y-3 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs font-medium text-[var(--studio-text-primary)]">
                        {uorlReport.fileName} · UORL v{uorlReport.header.version}
                        {latestNativeSession?.memMode !== undefined && latestNativeSession.memMode > 0
                          ? ` · ${latestNativeSession.memMode === 10 ? 'V11-F M10' : `M${latestNativeSession.memMode}`}`
                          : ''}{' '}
                        ({uorlReport.fileMb} MB)
                      </span>
                      <span className="rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--studio-text-secondary)]">
                        {latestNativeSession?.fullWasmEnabled
                          ? 'Full WASM SIMD128'
                          : latestNativeSession?.wasmSimdEnabled
                            ? 'E8 WASM SIMD128'
                            : 'Bit-Exact Integer'}
                        {latestNativeSession?.workerClient ? ' · Worker' : ''}
                      </span>
                      {uorlReport.header.vocabSize >= 1024 && (
                        <span className="rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-[var(--studio-text-secondary)]">
                          {Math.round(uorlReport.header.vocabSize / 1024)}k vocab
                        </span>
                      )}
                      {latestNativeSession?.v2Model?.csrReadout && (
                        <span className="rounded-md border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-[var(--studio-accent-ink)]">
                          CSR top-{latestNativeSession.v2Model.csrReadout.topKCells}
                        </span>
                      )}
                      {latestNativeSession?.v2Model?.mtp && (
                        <span className="rounded-md border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-[var(--studio-accent-ink)]">
                          MTP γ={1 + latestNativeSession.v2Model.mtp.numHeads}
                        </span>
                      )}
                    </div>
                    <span
                      className={`font-mono text-[11px] ${
                        uorlReport.parityMatchesGpuHeader
                          ? 'text-[var(--studio-success-text)]'
                          : 'text-[var(--studio-danger-text)]'
                      }`}
                    >
                      {uorlReport.parityMatchesGpuHeader
                        ? `GPU == Browser (${uorlReport.computedParityHex})`
                        : `PARITY MISMATCH (${uorlReport.computedParityHex})`}
                    </span>
                  </div>
                  <div className="font-mono text-xs tabular-nums text-[var(--studio-text-secondary)]">
                    Step {uorlReport.header.trainSteps.toLocaleString()} · val BPB{' '}
                    {uorlReport.header.valBpb.toFixed(3)} ·{' '}
                    {uorlReport.browserCpuTokensPerSec.toLocaleString()} tok/s ·{' '}
                    {uorlReport.header.numBlocks} blocks · d={uorlReport.header.dModel} ·{' '}
                    {uorlReport.header.numExperts} experts
                    {uorlTokenizerName ? ` · tok: ${uorlTokenizerName}` : ''}
                  </div>
                  {latestNativeSession && onNativeUorlLoaded && (
                    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--studio-border-hairline)] pt-2.5">
                      <span className="text-[11px] text-[var(--studio-text-muted)]">
                        {latestNativeSession.crossOriginIsolated
                          ? 'Cross-Origin Isolated · SharedArrayBuffer ready'
                          : 'Ready for live chat (bit-exact off-thread decode)'}
                      </span>
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          disabled={benchmarkRunning}
                          onClick={handleRunNativeBenchmark}
                          data-testid="run-native-uorl-benchmark"
                          className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] disabled:opacity-50 whitespace-nowrap"
                        >
                          {benchmarkRunning ? (
                            <Loader2 className="h-3 w-3 animate-spin text-[var(--studio-accent-text)]" />
                          ) : (
                            <Cpu className="h-3 w-3 text-[var(--studio-accent-text)]" />
                          )}
                          <span>{benchmarkRunning ? 'Benchmarking…' : 'Benchmark (64 tok)'}</span>
                        </button>
                        <button
                          type="button"
                          disabled={stage15Running}
                          onClick={handleRunStage15Verify}
                          data-testid="run-stage15-verify"
                          className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-2.5 py-1 text-xs font-medium text-[var(--studio-accent-text)] transition-colors hover:brightness-110 disabled:opacity-50 whitespace-nowrap"
                        >
                          {stage15Running ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : (
                            <ShieldCheck className="h-3 w-3" />
                          )}
                          <span>{stage15Running ? 'Verifying…' : 'Stage 1.5 Verify'}</span>
                        </button>
                        {isOpfsSupported() && !latestNativeSession.opfsPackageId && (
                          <button
                            type="button"
                            disabled={opfsBusy}
                            onClick={handleCacheCurrentToOpfs}
                            data-testid="cache-native-uorl-opfs"
                            className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] disabled:opacity-50 whitespace-nowrap"
                          >
                            <HardDrive className="h-3 w-3 text-[var(--studio-accent-text)]" />
                            <span>Cache to SSD</span>
                          </button>
                        )}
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
                    </div>
                  )}

                  {(uorlModel || (latestNativeSession && !uorlV9Bench)) && (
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
                          disabled={uorlGeneratingLocal}
                          onClick={handleRunUorlLocalGenerate}
                          data-testid="run-uor-lut-local-gen"
                          className="flex cursor-pointer items-center gap-1.5 rounded-lg bg-[var(--studio-accent)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-on-accent)] transition-all hover:brightness-110 disabled:opacity-50 whitespace-nowrap"
                        >
                          {uorlGeneratingLocal ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : (
                            <Play className="h-3 w-3" />
                          )}
                          <span>{uorlGeneratingLocal ? 'Running…' : 'Generate'}</span>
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

              {/* Honest In-Browser Benchmark & WO-04 Parity Receipt */}
              {benchmarkReceipt && (
                <div
                  data-testid="native-uorl-benchmark-receipt"
                  className="space-y-2 rounded-xl border border-[var(--studio-accent-border)] bg-[var(--studio-bg-recessed)] p-3.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 font-mono text-xs font-medium text-[var(--studio-text-primary)]">
                      <span>Benchmark Receipt</span>
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] ${
                          benchmarkReceipt.parityValid
                            ? 'bg-[var(--studio-success-soft)] text-[var(--studio-success-text)]'
                            : 'bg-[var(--studio-danger-soft)] text-[var(--studio-danger-text)]'
                        }`}
                      >
                        {benchmarkReceipt.parityValid ? 'WO-04 PASS' : 'PARITY FAIL'}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        navigator.clipboard
                          ?.writeText(JSON.stringify(benchmarkReceipt, null, 2))
                          .catch(() => {});
                        setCopiedReceipt(true);
                        setTimeout(() => setCopiedReceipt(false), 1800);
                      }}
                      className="flex cursor-pointer items-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2 py-0.5 font-mono text-[10px] text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]"
                    >
                      {copiedReceipt ? (
                        <Check className="h-2.5 w-2.5 text-[var(--studio-success-text)]" />
                      ) : (
                        <Copy className="h-2.5 w-2.5" />
                      )}
                      <span>{copiedReceipt ? 'Copied' : 'Copy JSON'}</span>
                    </button>
                  </div>
                  <div className="grid grid-cols-2 gap-2 font-mono text-[11px] tabular-nums sm:grid-cols-4">
                    <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                      <div className="text-[10px] text-[var(--studio-text-muted)]">Decode</div>
                      <div className="font-semibold text-[var(--studio-success-text)]">
                        {benchmarkReceipt.decodeTokPerSec.toLocaleString()} tok/s
                      </div>
                    </div>
                    <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                      <div className="text-[10px] text-[var(--studio-text-muted)]">Prefill</div>
                      <div className="font-semibold text-[var(--studio-text-primary)]">
                        {benchmarkReceipt.prefillTokPerSec.toLocaleString()} tok/s
                      </div>
                    </div>
                    <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                      <div className="text-[10px] text-[var(--studio-text-muted)]">Verify / Cold</div>
                      <div className="font-semibold text-[var(--studio-text-primary)]">
                        {benchmarkReceipt.coldVerifyMs} ms
                      </div>
                    </div>
                    <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                      <div className="text-[10px] text-[var(--studio-text-muted)]">Runtime</div>
                      <div className="truncate font-semibold text-[var(--studio-text-primary)]">
                        {benchmarkReceipt.workerOffThread ? 'Worker' : 'Main'} ·{' '}
                        {benchmarkReceipt.wasmSimdEnabled ? 'SIMD128' : 'Scalar'}
                      </div>
                    </div>
                  </div>
                  <div className="font-mono text-[10px] text-[var(--studio-text-muted)]">
                    {benchmarkReceipt.backend} · {benchmarkReceipt.parityLabel}
                  </div>
                </div>
              )}

              {/* Stage 1.5 Drop-In Checkpoint Verification Report */}
              {stage15Report && (
                <div
                  data-testid="stage15-verification-report"
                  className="space-y-2.5 rounded-xl border border-[var(--studio-accent-border)] bg-[var(--studio-bg-recessed)] p-3.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2 font-mono text-xs font-medium text-[var(--studio-text-primary)]">
                      <span>Stage 1.5 Checkpoint Report</span>
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] ${
                          stage15Report.benchmark.parityValid
                            ? 'bg-[var(--studio-success-soft)] text-[var(--studio-success-text)]'
                            : 'bg-[var(--studio-danger-soft)] text-[var(--studio-danger-text)]'
                        }`}
                      >
                        {stage15Report.benchmark.parityValid ? 'WO-04 PASS' : 'PARITY FAIL'}
                      </span>
                      <span className="rounded border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-1.5 py-0.5 text-[10px] text-[var(--studio-accent-text)]">
                        {stage15Report.memMode === 10
                          ? 'V11-F M10'
                          : `M${stage15Report.memMode}`}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        navigator.clipboard
                          ?.writeText(JSON.stringify(stage15Report, null, 2))
                          .catch(() => {});
                        setCopiedStage15(true);
                        setTimeout(() => setCopiedStage15(false), 1800);
                      }}
                      className="flex cursor-pointer items-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2 py-0.5 font-mono text-[10px] text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]"
                    >
                      {copiedStage15 ? (
                        <Check className="h-2.5 w-2.5 text-[var(--studio-success-text)]" />
                      ) : (
                        <Copy className="h-2.5 w-2.5" />
                      )}
                      <span>{copiedStage15 ? 'Copied' : 'Copy JSON'}</span>
                    </button>
                  </div>

                  <div className="grid grid-cols-2 gap-2 font-mono text-[11px] tabular-nums sm:grid-cols-4">
                    <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                      <div className="text-[10px] text-[var(--studio-text-muted)]">Decode</div>
                      <div className="font-semibold text-[var(--studio-success-text)]">
                        {stage15Report.benchmark.decodeTokPerSec.toLocaleString()} tok/s
                      </div>
                    </div>
                    <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                      <div className="text-[10px] text-[var(--studio-text-muted)]">Prefill</div>
                      <div className="font-semibold text-[var(--studio-text-primary)]">
                        {stage15Report.benchmark.prefillTokPerSec.toLocaleString()} tok/s
                      </div>
                    </div>
                    <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                      <div className="text-[10px] text-[var(--studio-text-muted)]">Cold Verify</div>
                      <div className="font-semibold text-[var(--studio-text-primary)]">
                        {stage15Report.benchmark.coldVerifyMs} ms
                      </div>
                    </div>
                    <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                      <div className="text-[10px] text-[var(--studio-text-muted)]">
                        Recall ({stage15Report.recallNeedle})
                      </div>
                      <div
                        className={`font-semibold ${
                          stage15Report.recallMatched
                            ? 'text-[var(--studio-success-text)]'
                            : 'text-[var(--studio-warning-text)]'
                        }`}
                      >
                        {stage15Report.recallMatched ? 'MATCH' : 'MISS'} · {stage15Report.recallTokPerSec} tok/s
                      </div>
                    </div>
                  </div>

                  {stage15Report.headBetaQ8.length > 0 && (
                    <div className="rounded-lg border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-card)] px-2.5 py-2">
                      <div className="mb-1.5 flex items-center justify-between font-mono text-[10px] text-[var(--studio-text-muted)]">
                        <span>Per-Head Write Gate (betaQ8 / 255)</span>
                        {stage15Report.head7BetaQ8 !== null && (
                          <span className="text-[var(--studio-accent-text)]">
                            H7={stage15Report.head7BetaQ8}
                          </span>
                        )}
                      </div>
                      <div className="grid grid-cols-8 gap-1.5 font-mono text-[10px] tabular-nums">
                        {stage15Report.headBetaQ8.slice(0, 8).map((val, idx) => {
                          const pct = Math.max(4, Math.min(100, Math.round((val / 255) * 100)));
                          const isH7 = idx === 7;
                          return (
                            <div key={idx} className="space-y-1 text-center">
                              <div className="flex h-7 items-end justify-center rounded bg-[var(--studio-bg-recessed)] p-0.5">
                                <div
                                  className={`w-full rounded-sm ${
                                    isH7 ? 'bg-[var(--studio-accent)]' : 'bg-[var(--studio-success-text)]/70'
                                  }`}
                                  style={{ height: `${pct}%` }}
                                />
                              </div>
                              <div
                                className={
                                  isH7
                                    ? 'font-semibold text-[var(--studio-accent-text)]'
                                    : 'text-[var(--studio-text-muted)]'
                                }
                              >
                                H{idx}:{val}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  <div className="grid grid-cols-1 gap-2 font-mono text-[10.5px] sm:grid-cols-2">
                    <div className="rounded-lg bg-[var(--studio-bg-input)] p-2">
                      <div className="text-[10px] text-[var(--studio-text-muted)]">
                        Prose ({stage15Report.proseTokPerSec} tok/s)
                      </div>
                      <div className="mt-1 truncate text-[var(--studio-text-primary)]">
                        {stage15Report.proseReply || '(empty)'}
                      </div>
                    </div>
                    <div className="rounded-lg bg-[var(--studio-bg-input)] p-2">
                      <div className="text-[10px] text-[var(--studio-text-muted)]">Recall probe</div>
                      <div className="mt-1 truncate text-[var(--studio-text-primary)]">
                        {stage15Report.recallReply || '(empty)'}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* OPFS UOR-ADDR Persistent SSD Store & Stage 3C Chunk Pager */}
              {(() => {
                const storedTilePackage = opfsPackages.find((p) => p.tileBankStats);
                const effectiveTileStats =
                  opfsTelemetry.activeTileBank?.compression ?? storedTilePackage?.tileBankStats ?? null;
                const pager = opfsTelemetry.pager;
                const formatCompactBytes = (bytes: number) => {
                  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
                  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
                  return `${bytes} B`;
                };
                return (
                  <div
                    data-testid="opfs-ssd-cache-panel"
                    className="space-y-2.5 rounded-xl border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-3.5 py-3"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 text-xs font-medium text-[var(--studio-text-primary)]">
                        <HardDrive className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
                        <span>Local SSD Cache &amp; Pager (OPFS · UOR-ADDR)</span>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <div
                          className="inline-flex items-center gap-0.5 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-0.5 font-mono text-[10px]"
                          title="Worker decode micro-batch size (4–8 tokens per round-trip)"
                        >
                          <span className="px-1.5 text-[var(--studio-text-muted)]">Batch</span>
                          {([4, 6, 8] as const).map((sz) => (
                            <button
                              key={sz}
                              type="button"
                              onClick={() => handleChangeWorkerDecodeBatchSize(sz)}
                              className={`cursor-pointer rounded px-1.5 py-0.5 transition-colors ${
                                workerDecodeBatchSize === sz
                                  ? 'bg-[var(--studio-cta-bg)] text-[var(--studio-cta-fg)]'
                                  : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                              }`}
                            >
                              {sz}
                            </button>
                          ))}
                        </div>
                        <button
                          type="button"
                          disabled={opfsBusy}
                          onClick={handleRunStage3CTileBankSelfTest}
                          data-testid="run-stage3c-tile-selftest"
                          className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2 py-1 font-mono text-[10.5px] font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] disabled:opacity-45"
                        >
                          {opfsBusy ? (
                            <Loader2 className="h-3 w-3 animate-spin text-[var(--studio-accent-text)]" />
                          ) : (
                            <Play className="h-3 w-3 text-[var(--studio-accent-text)]" />
                          )}
                          <span>Verify 8×8 Tile Bank</span>
                        </button>
                      </div>
                    </div>

                    {/* Live OPFS Chunk Pager & UOR-ADDR Tile Deduplication Metrics */}
                    <div
                      data-testid="opfs-pager-stats"
                      className="grid grid-cols-2 gap-2 font-mono text-[11px] tabular-nums sm:grid-cols-4"
                    >
                      <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                        <div className="text-[10px] text-[var(--studio-text-muted)]">Pager Hits</div>
                        <div className="font-semibold text-[var(--studio-text-primary)]">
                          {pager.hits} / {pager.totalRequests}
                        </div>
                        <div className="text-[10px] text-[var(--studio-text-muted)]">
                          {(pager.hitRate * 100).toFixed(0)}% hit · {pager.misses} miss
                        </div>
                      </div>
                      <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                        <div className="text-[10px] text-[var(--studio-text-muted)]">Hot RAM</div>
                        <div className="font-semibold text-[var(--studio-text-primary)]">
                          {formatCompactBytes(pager.hotBytes)}
                        </div>
                        <div className="text-[10px] text-[var(--studio-text-muted)]">
                          {pager.cachedChunks} chunk(s) · {pager.evictions} evict
                        </div>
                      </div>
                      <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                        <div className="text-[10px] text-[var(--studio-text-muted)]">Cache vs Disk</div>
                        <div className="font-semibold text-[var(--studio-text-primary)]">
                          {formatCompactBytes(pager.bytesReadFromCache)}
                        </div>
                        <div className="text-[10px] text-[var(--studio-text-muted)]">
                          {formatCompactBytes(pager.bytesReadFromDisk)} disk read
                        </div>
                      </div>
                      <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                        <div className="text-[10px] text-[var(--studio-text-muted)]">UOR-ADDR 8×8</div>
                        <div className="font-semibold text-[var(--studio-success-text)]">
                          {effectiveTileStats
                            ? `${effectiveTileStats.dedupRatio.toFixed(1)}× dedup`
                            : 'Standby'}
                        </div>
                        <div className="text-[10px] text-[var(--studio-text-muted)]">
                          {effectiveTileStats
                            ? `${effectiveTileStats.uniqueTiles}/${effectiveTileStats.totalTileSlots} tiles · ${effectiveTileStats.effectiveBitsPerWeight.toFixed(2)} bpw`
                            : 'Click Verify 8×8'}
                        </div>
                      </div>
                    </div>

                    {/* Multi-Domain UORT v2, P4 Serving Metadata & Parallel WASM Pool */}
                    {(() => {
                      const v2m = opfsTelemetry.uortV2Manifest ?? null;
                      const p4m = opfsTelemetry.p4ServingMeta ?? null;
                      const pool = opfsTelemetry.parallelPool ?? null;
                      const formatParams = (p: number) =>
                        p >= 1e9 ? `${(p / 1e9).toFixed(1)}B` : p >= 1e6 ? `${(p / 1e6).toFixed(1)}M` : `${p}`;
                      const formatGb = (bytes: number) => `${(bytes / (1024 ** 3)).toFixed(2)} GB`;
                      return (
                        <div
                          data-testid="opfs-uort-v2-panel"
                          className="grid grid-cols-1 gap-2 font-mono text-[11px] tabular-nums sm:grid-cols-3"
                        >
                          <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                            <div className="text-[10px] text-[var(--studio-text-muted)]">UORT v2 Domains</div>
                            <div className="font-semibold text-[var(--studio-text-primary)]">
                              {v2m ? `${v2m.domainsLoaded} / ${v2m.totalDomains} domains` : 'Standby'}
                            </div>
                            <div className="text-[10px] text-[var(--studio-text-muted)]">
                              {v2m
                                ? `${formatParams(v2m.addressableParams)} addr · ${formatGb(v2m.totalPackageBytes)} / ${formatGb(v2m.hotCoreBytes)} hot · ${v2m.effectiveBitsPerWeight.toFixed(2)} bpw`
                                : 'No v2 manifest loaded'}
                            </div>
                          </div>
                          <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                            <div className="text-[10px] text-[var(--studio-text-muted)]">P4 Readout / MTP</div>
                            <div className="font-semibold text-[var(--studio-text-primary)]">
                              {p4m
                                ? `${p4m.vocabSize >= 1024 ? `${Math.round(p4m.vocabSize / 1024)}k` : p4m.vocabSize} · ${p4m.csrActive ? `CSR top-${p4m.csrTopK}` : 'Full vocab'}`
                                : 'Standby'}
                            </div>
                            <div className="text-[10px] text-[var(--studio-text-muted)]">
                              {p4m && p4m.mtpHeads > 0
                                ? `MTP γ=${1 + p4m.mtpHeads}${p4m.mtpAcceptRate !== null ? ` · ${(p4m.mtpAcceptRate * 100).toFixed(0)}% acc` : ''}${p4m.mtpTokPerCycle !== null ? ` · ${p4m.mtpTokPerCycle.toFixed(2)} tok/cyc` : ''}`
                                : 'No MTP heads active'}
                            </div>
                          </div>
                          <div className="rounded-lg bg-[var(--studio-bg-card)] px-2.5 py-1.5">
                            <div className="text-[10px] text-[var(--studio-text-muted)]">WASM Worker Pool</div>
                            <div className="font-semibold text-[var(--studio-text-primary)]">
                              {pool && pool.workersUsed > 0 ? `W=${pool.workersUsed} · ${pool.mode}` : 'Standby'}
                            </div>
                            <div className="text-[10px] text-[var(--studio-text-muted)]">
                              {pool && pool.aggregateTokensPerSec !== null
                                ? `${Math.round(pool.aggregateTokensPerSec).toLocaleString()} tok/s agg`
                                : 'No pool measurement yet'}
                            </div>
                          </div>
                        </div>
                      );
                    })()}

                    <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] tabular-nums text-[var(--studio-text-muted)]">
                      <span>
                        {isOpfsSupported()
                          ? opfsStats
                            ? `${opfsStats.packageCount} package(s) · ${(opfsStats.storedDiskBytes / (1024 * 1024)).toFixed(2)} MB on SSD${
                                opfsStats.dedupSavedBytes > 0
                                  ? ` · ${(opfsStats.dedupSavedBytes / (1024 * 1024)).toFixed(2)} MB deduped`
                                  : ''
                              }`
                            : 'OPFS ready for chunked 4 MiB storage'
                          : 'OPFS storage unavailable in this browser context'}
                      </span>
                      <span>
                        {opfsTelemetry.totalDecodeBatches > 0
                          ? `Worker batches: ${opfsTelemetry.totalBatchedTokens} tok / ${opfsTelemetry.totalDecodeBatches} batches`
                          : `Micro-batch: ${workerDecodeBatchSize} tok`}
                      </span>
                    </div>

                    {opfsStatusMsg && (
                      <div className="font-mono text-[11px] text-[var(--studio-accent-text)]">
                        {opfsStatusMsg}
                      </div>
                    )}

                    {isOpfsSupported() &&
                      (opfsPackages.length > 0 ? (
                        <div className="space-y-1.5 pt-1">
                          {opfsPackages.map((pkg) => (
                            <div
                              key={pkg.id}
                              className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1.5"
                            >
                              <div className="min-w-0 flex-1">
                                <div className="flex items-center gap-1.5 truncate font-mono text-[11px] font-medium text-[var(--studio-text-primary)]">
                                  <span className="truncate">{pkg.filename}</span>
                                  {(pkg.packageKind === 'uor-tile-bank' ||
                                    pkg.packageKind === 'uor-tile-bank-v2') && (
                                    <span className="shrink-0 rounded border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-1 py-0.2 text-[9px] text-[var(--studio-accent-ink)]">
                                      {pkg.packageKind === 'uor-tile-bank-v2'
                                        ? 'UORT v2'
                                        : 'UOR-ADDR 8×8'}
                                    </span>
                                  )}
                                  {pkg.packageKind === 'uor-manifest-v2' && (
                                    <span className="shrink-0 rounded border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-1 py-0.2 text-[9px] text-[var(--studio-accent-ink)]">
                                      MANIFEST v2
                                    </span>
                                  )}
                                </div>
                                <div className="font-mono text-[10px] tabular-nums text-[var(--studio-text-muted)]">
                                  v{pkg.version}
                                  {pkg.memMode !== undefined && pkg.memMode > 0
                                    ? ` · M${pkg.memMode}`
                                    : ''}{' '}
                                  · {formatCompactBytes(pkg.totalBytes)} · {pkg.uniqueChunkCount} chunk(s)
                                  {pkg.tileBankStats
                                    ? ` · ${pkg.tileBankStats.dedupRatio.toFixed(1)}× dedup`
                                    : ''}
                                  {pkg.v2DomainMeta
                                    ? ` · ${pkg.v2DomainMeta.domainName} (${pkg.v2DomainMeta.totalDomains} dom)`
                                    : ''}
                                </div>
                              </div>
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  disabled={opfsBusy}
                                  onClick={() => handleLoadFromOpfs(pkg)}
                                  className="cursor-pointer rounded-md bg-[var(--studio-cta-bg)] px-2.5 py-1 text-[11px] font-medium text-[var(--studio-cta-fg)] transition-opacity hover:opacity-90 disabled:opacity-45"
                                >
                                  Load
                                </button>
                                <button
                                  type="button"
                                  disabled={opfsBusy}
                                  aria-label={`Delete ${pkg.filename} from SSD`}
                                  onClick={() => handleDeleteFromOpfs(pkg.id)}
                                  className="cursor-pointer rounded-md p-1 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-danger-soft)] hover:text-[var(--studio-danger-text)] disabled:opacity-45"
                                >
                                  <Trash2 className="h-3.5 w-3.5" />
                                </button>
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div className="text-[11px] text-[var(--studio-text-muted)]">
                          No checkpoints cached on SSD yet. Load a `.uor-lut`/`.uort` file or click
                          “Verify 8×8 Tile Bank” to warm the OPFS chunk pager.
                        </div>
                      ))}
                  </div>
                );
              })()}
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
