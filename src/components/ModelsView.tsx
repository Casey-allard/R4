import { useRef, useState } from 'react';
import {
  Check,
  CloudDownload,
  Copy,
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
  const [copiedClaudePrompt, setCopiedClaudePrompt] = useState(false);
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

  const claudeGate1Prompt = [
    'Studio shipped **Gate 2F (v20, UORL v9 — Full Geometric Remediation)** after auditing all Gate 2B–2E gaps (`uor-r4-native/ENGINEERING_RULES.md`):',
    '- **1. Genuine 4D Nested S³ Hopf + 64-Frame Cl+(0,6) + Octave Kuramoto Clock + Exact Integer Epanechnikov Sparsemax (ZERO Softmax, ZERO exp()):** `crates/uor-r4-core/src/v9.rs` implements the real 64-element Fano-octonion Cl+(0,6) group (1,920 non-commuting pairs, exact inverses), 3-level Nested S³ (Micro -> Meso -> Macro) Hopf L=4 Spherical Harmonics (75 modes) with kept U(1) radial fiber phase, Octave SpiralCore Kuramoto Clock (pure 256-entry Q15 LUT returning a free coherence bit per head + phase-difference resonance), Holonomy/Content split Sparsemax attention, and Gauge-Covariant Cl+(0,6) conjugated FFN (`F_t^{-1} o FFN o F_t`).',
    '- **2. Pre-Verified Mathematical Proof (`verify_v9_math.cpp`):** Locally proven before shipping: `[PASS 1/4]` Cl+(0,6)/Nested-S³/Sparsemax algebraic laws, `[PASS 2/4]` finite-difference gradcheck across 358 params (`global cos = 0.999973`, ZERO Softmax), `[PASS 3/4]` **99/100 (99%) pure-neural associative recall across 8 random distractors with ZERO external lookup table**, and `[PASS 4/4]` **32/32 verbatim English Q&A + self-knowledge overfit with Structured Lie Growth (`L1 -> L2 -> L4`)**.',
    '- **3. Single-File Sub-1GB Package Format & Clean English Filter:** UORL v9 embeds `tokenizer.json` + self-knowledge manifest directly inside `.uor-lut` for 1-click HuggingFace streaming into Studio WASM SIMD128, adds `TIER_SUB1GB` (`uor-sh-sub1gb`, ~3.05B sparse params in ~804 MB < 1 GB), and adds `is_clean_english_qa` to block multilingual/LaTeX corpus pollution.',
    '',
    'Please execute these steps cleanly on M1 and `wick`:',
    '1. Extract `uor-r4-native-gate1.tar.gz` fresh and run `./run_gate2f_v9.sh` on M1 (verifies **23/23** Rust workspace tests including 19 v2–v8 compat + 4 new UORL v9 tests, runs `verify_v9_math.cpp` all 4 math gates, and builds release `uor-r4-cpu-serve`).',
    '2. Verify backwards compatibility on older v14/v15/v17/v18 `.uor-lut` files with the new `uor-r4-cpu-serve`.',
    '3. Stage on `wick` SSD, run `./run_gate2f_v9.sh`, verify GPU is idle, and confirm all 4 pre-flight gates pass before any multi-hour GPU training run.',
  ].join('\n');

  const handleCopyClaudePrompt = async () => {
    try {
      await navigator.clipboard.writeText(claudeGate1Prompt);
      setCopiedClaudePrompt(true);
      window.setTimeout(() => setCopiedClaudePrompt(false), 2000);
    } catch {
      // Clipboard blocked in some iframe contexts
    }
  };

  const [latestNativeSession, setLatestNativeSession] = useState<NativeUorlLoadedSession | null>(
    activeNativeUorl ?? null
  );

  const [uorlV9Integrity, setUorlV9Integrity] = useState<UorlPackageIntegrityReport | null>(null);

  const loadUorlBytes = (buf: ArrayBuffer | Uint8Array, sourceLabel: string) => {
    setUorlError(null);
    setUorlGenResult(null);
    if (isUorlV9Buffer(buf)) {
      const rawBytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
      const v9 = parseUorlV9Model(rawBytes);
      const integrity = verifyUorlPackageManifest(rawBytes, v9);
      if (!integrity.valid) {
        throw new Error(`Package manifest SHA-256 verification failed: ${integrity.mismatches.join('; ')}`);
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
          setUorlTokenizerName('embedded inside .uor-lut v9 (SHA-256 verified)');
        } catch {
          parsedTok = null;
        }
      }
      const session: NativeUorlLoadedSession = {
        id: `uorl-v9:${sourceLabel}`,
        filename: sourceLabel,
        version: v9.header.version,
        fileBytes: v9.fileBytes,
        archSummary: `UORL v9 Forward Pass (${v9.manifest?.trained ? 'trained' : 'untrained'} · ${v9.manifest?.weightEncoding ?? 'bitplane-2bit'})`,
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
      if (file.name.toLowerCase().endsWith('.json')) {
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
    status.backend === 'webgpu-popcnt'
      ? 'WebGPU countOneBits'
      : 'WASM SIMD128 1024-bit';

  return (
    <div className="min-h-0 flex-1 overflow-y-auto bg-[#0D0F13] px-6 py-8 md:px-10">
      <div className="mx-auto max-w-4xl space-y-10">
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

        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1E222C] pb-5">
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-white">Models</h1>
            <p className="mt-1 text-sm text-[#8B92A0]">
              Load your trained Gemma-4 E4B checkpoint or stream a local Qwen2.5 model directly into browser Z/256Z ternary weights.
            </p>
          </div>
          {status.loaded && status.config && (
            <div className="flex items-center gap-3 text-xs">
              <button
                type="button"
                onClick={onExportBinary}
                className="flex items-center gap-1.5 rounded-md border border-[#272C38] bg-[#14171F] px-3 py-1.5 font-medium text-[#D2D7E0] transition-colors hover:border-[#3A4254] hover:text-white whitespace-nowrap"
              >
                <Download className="h-3.5 w-3.5 text-[#7AA8FF]" />
                <span>Export .uor-r4.bin</span>
              </button>
              <button
                type="button"
                onClick={onClearCache}
                className="flex items-center gap-1.5 rounded-md border border-[#272C38] bg-[#14171F] px-3 py-1.5 font-medium text-[#9BA2B0] transition-colors hover:border-[#5B262C] hover:text-[#FCA5A5] whitespace-nowrap"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span>Unload</span>
              </button>
            </div>
          )}
        </div>

        {/* Live Conversion Progress */}
        {isConverting && (
          <section
            aria-label="Model conversion progress"
            className="space-y-2.5 rounded-lg border border-[#28354E] bg-[#121620] p-4"
          >
            <div className="flex items-center justify-between gap-3 text-xs">
              <span className="flex min-w-0 items-center gap-2 font-medium text-[#93B8FF]">
                <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
                <span className="truncate">{progress?.message ?? 'Streaming & packing weights…'}</span>
              </span>
              <div className="flex shrink-0 items-center gap-3">
                <span className="font-mono tabular-nums text-white">{progress?.percent ?? 0}%</span>
                <button
                  type="button"
                  onClick={onAbortConvert}
                  aria-label="Cancel model conversion"
                  className="rounded p-1 text-[#8B92A0] transition-colors hover:bg-[#1E2432] hover:text-white"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#1C2230]">
              <div
                className="h-full bg-[#4F8BFF] transition-all duration-200"
                style={{ width: `${Math.max(4, progress?.percent ?? 5)}%` }}
              />
            </div>
          </section>
        )}

        {error && (
          <div className="rounded-lg border border-[#5B262C] bg-[#1E1114] px-4 py-3 text-xs text-[#FCA5A5]">
            {error}
          </div>
        )}

        {/* Active Loaded Model Summary + Serving Controls */}
        {!isConverting && status.loaded && status.config && (
          <section aria-label="Active loaded model" className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-white">
                  {status.config.modelId.split('/').pop()}
                </h2>
                <p className="mt-0.5 font-mono text-xs tabular-nums text-[#8B92A0]">
                  {(status.config.convertedBytes / 1048576).toFixed(1)} MB packed ·{' '}
                  {status.config.numPlanes}-plane Z/256Z · {status.config.avgSnrDb.toFixed(1)} dB SNR ·{' '}
                  {(status.config.avgSparsity * 100).toFixed(1)}% zeros · {activeKernelLabel} ·{' '}
                  {status.savedOffline ? 'Cached offline' : 'In memory'}
                  {(status.distilledDraftEntries ?? 0) > 0
                    ? ` · ${status.distilledDraftEntries!.toLocaleString()} D11 draft transitions`
                    : ''}
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={onToggleSpeculativeD11}
                  aria-pressed={useSpeculativeD11}
                  data-testid="toggle-d11-spec-full"
                  className={`rounded-md border px-3 py-1.5 font-mono text-xs transition-colors whitespace-nowrap ${
                    useSpeculativeD11
                      ? 'border-[#2D4673] bg-[#152035] text-[#93B8FF]'
                      : 'border-[#252A36] bg-[#14171F] text-[#8B92A0] hover:text-white'
                  }`}
                >
                  {useSpeculativeD11 ? 'D11 Speculative On' : 'Single-Token Decode'}
                </button>
                <button
                  type="button"
                  onClick={onToggleSparsemax}
                  aria-pressed={useSparsemax}
                  className={`rounded-md border px-3 py-1.5 font-mono text-xs transition-colors whitespace-nowrap ${
                    useSparsemax
                      ? 'border-[#234332] bg-[#12231A] text-[#4ADE80]'
                      : 'border-[#4A3B1E] bg-[#241D11] text-[#F59E0B]'
                  }`}
                >
                  {useSparsemax ? 'Tsallis-16 (0 Softmax)' : 'Softmax A/B'}
                </button>
              </div>
            </div>
          </section>
        )}

        {/* Hosted Pre-Converted .uor-r4.bin on Hugging Face (Fast Direct Download) */}
        <section aria-label="Hosted pre-converted Hugging Face models" className="space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-white">
              Hosted Pre-Converted Checkpoints (Hugging Face)
            </h2>
            <p className="mt-0.5 text-xs text-[#8B92A0]">
              Stream ready-to-run <span className="font-mono text-[#93B8FF]">.uor-r4.bin</span> files directly from public Hugging Face repos—no 3 GB SafeTensors conversion needed, cached offline in IndexedDB.
            </p>
          </div>

          <div className="divide-y divide-[#1E222C] rounded-lg border border-[#243047] bg-[#101521]">
            {PREBUILT_UOR_R4_MODELS.map((model) => {
              const isLoaded = activeRepoId === model.modelId;
              return (
                <div
                  key={model.id}
                  className="flex flex-col justify-between gap-3 px-4 py-4 sm:flex-row sm:items-center"
                >
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-sm font-semibold text-white">
                        {model.label}
                      </span>
                      <span className="font-mono text-xs tabular-nums text-[#7AA8FF]">
                        {model.sizeLabel} · {model.precisionLabel}
                      </span>
                    </div>
                    <p className="text-xs text-[#8B92A0]">{model.description}</p>
                    <div className="truncate font-mono text-[11px] text-[#667389]">
                      huggingface.co/{model.repoId}
                    </div>
                  </div>

                  <div className="flex shrink-0 items-center gap-2">
                    {isLoaded ? (
                      <span className="flex items-center gap-1.5 font-mono text-xs text-[#4ADE80] whitespace-nowrap">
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
                        className="flex items-center gap-1.5 rounded-md bg-[#4F8BFF] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#3B7AF5] disabled:opacity-50 whitespace-nowrap"
                      >
                        <CloudDownload className="h-3.5 w-3.5" />
                        <span>Download &amp; Load</span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })}

            {/* Custom public Hugging Face .uor-r4.bin URL loader (for future R4 checkpoints) */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (!customHfUrl.trim() || isConverting) return;
                onImportBinaryUrl(customHfUrl.trim());
              }}
              className="flex flex-col gap-2 px-4 py-3 sm:flex-row sm:items-center"
            >
              <div className="relative flex-1">
                <Link2 className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#69758A]" />
                <input
                  type="text"
                  data-testid="hf-url-input"
                  value={customHfUrl}
                  onChange={(e) => setCustomHfUrl(e.target.value)}
                  disabled={isConverting}
                  placeholder="Paste any public Hugging Face .uor-r4.bin URL (e.g. user/repo/model.uor-r4.bin)"
                  className="w-full rounded-md border border-[#232A3A] bg-[#0B0E15] py-1.5 pl-8 pr-3 font-mono text-xs text-white placeholder-[#5B6579] focus:border-[#4F8BFF] focus:outline-none disabled:opacity-50"
                />
              </div>
              <button
                type="submit"
                data-testid="hf-url-load-btn"
                disabled={isConverting || !customHfUrl.trim()}
                className="shrink-0 rounded-md border border-[#2C354A] bg-[#161C29] px-3.5 py-1.5 text-xs font-medium text-[#D8DFEC] transition-colors hover:border-[#4F8BFF] hover:text-white disabled:opacity-45 whitespace-nowrap"
              >
                Load URL
              </button>
            </form>
          </div>
        </section>

        {/* Response Length / Max Output Tokens */}
        <section
          aria-label="Response length and output token budget"
          className="space-y-3 rounded-lg border border-[#1E2330] bg-[#0F1219] p-4"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-white">Max Output Tokens</h2>
              <p className="mt-0.5 text-xs text-[#8B92A0]">
                Control how long replies can run before stopping. <span className="text-[#CFD5E2]">Auto</span> adapts to your active model and automatically continues long endpoint replies so answers never cut off mid-sentence.
              </p>
            </div>
            <span
              data-testid="active-max-tokens-badge"
              className="shrink-0 font-mono text-xs tabular-nums text-[#7AA8FF]"
            >
              {maxOutputTokens === 'auto'
                ? 'Auto (Adaptive)'
                : `${maxOutputTokens.toLocaleString()} tokens`}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2 pt-0.5">
            {MAX_OUTPUT_TOKEN_PRESETS.map((preset) => {
              const selected = maxOutputTokens === preset.value;
              return (
                <button
                  key={String(preset.value)}
                  type="button"
                  onClick={() => {
                    onChangeMaxOutputTokens(preset.value);
                    setCustomTokenInput(typeof preset.value === 'number' ? String(preset.value) : '');
                  }}
                  className={`rounded-md border px-3 py-1.5 font-mono text-xs transition-colors ${
                    selected
                      ? 'border-[#4F8BFF] bg-[#18243A] text-white'
                      : 'border-[#252B39] bg-[#131722] text-[#A2AAB9] hover:border-[#3A4661] hover:text-white'
                  }`}
                >
                  {preset.label}
                </button>
              );
            })}

            <div className="flex items-center gap-1.5">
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
                className="w-24 rounded-md border border-[#252B39] bg-[#0B0D12] px-2.5 py-1.5 font-mono text-xs text-white placeholder-[#5C6475] focus:border-[#4F8BFF] focus:outline-none"
              />
            </div>
          </div>
        </section>

        {/* Auto-Adaptive Thinking Budget */}
        <section
          data-testid="thinking-budget-section"
          aria-label="Thinking budget controls"
          className="space-y-3 rounded-lg border border-[#1E2330] bg-[#0F1219] p-4"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-white">Thinking Budget</h2>
              <p className="mt-0.5 text-xs text-[#8B92A0]">
                Cap internal reasoning tokens for Gemma-4 and reasoning models before switching to the final answer.{' '}
                <span className="text-[#CFD5E2]">Auto</span> adapts to prompt complexity so quick questions stay fast.
              </p>
            </div>
            <span
              data-testid="active-thinking-budget-badge"
              className="shrink-0 font-mono text-xs tabular-nums text-[#7AA8FF]"
            >
              {formatThinkingBudgetLabel(thinkingBudget)}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2 pt-0.5">
            {THINKING_BUDGET_PRESETS.map((preset) => {
              const selected = thinkingBudget === preset.value;
              return (
                <button
                  key={String(preset.value)}
                  type="button"
                  data-testid={`thinking-budget-${String(preset.value)}`}
                  onClick={() => onChangeThinkingBudget(preset.value)}
                  className={`flex items-center gap-1.5 rounded-md border px-3 py-1.5 font-mono text-xs transition-colors ${
                    selected
                      ? 'border-[#4F8BFF] bg-[#18243A] text-white'
                      : 'border-[#252B39] bg-[#131722] text-[#A2AAB9] hover:border-[#3A4661] hover:text-white'
                  }`}
                >
                  <span>{preset.label}</span>
                  <span className="text-[10.5px] text-[#7A8499]">{preset.tokensHint}</span>
                </button>
              );
            })}
          </div>
        </section>

        {/* Sampling Controls (Temperature & Top-P) */}
        <section
          data-testid="sampling-controls-section"
          aria-label="Sampling controls"
          className="space-y-4 rounded-lg border border-[#1E2330] bg-[#0F1219] p-4"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-white">Sampling Controls</h2>
              <p className="mt-0.5 text-xs text-[#8B92A0]">
                Tune determinism vs creativity across local <span className="font-mono text-[#CFD5E2]">.uor-r4</span> checkpoints and saved endpoint models.
              </p>
            </div>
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
                className="font-mono text-[11px] text-[#7AA8FF] transition-colors hover:text-white"
              >
                Reset defaults
              </button>
            )}
          </div>

          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="sampling-temperature" className="font-medium text-[#D2D7E0]">
                  Temperature
                </label>
                <span
                  data-testid="temperature-value"
                  className="font-mono tabular-nums text-[#7AA8FF]"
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
                className="w-full cursor-pointer accent-[#4F8BFF]"
              />
              <div className="flex justify-between text-[10.5px] text-[#6D7483]">
                <span>0.00 Precise code</span>
                <span>1.50 Creative</span>
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="sampling-top-p" className="font-medium text-[#D2D7E0]">
                  Top-P (Nucleus)
                </label>
                <span
                  data-testid="top-p-value"
                  className="font-mono tabular-nums text-[#7AA8FF]"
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
                className="w-full cursor-pointer accent-[#4F8BFF]"
              />
              <div className="flex justify-between text-[10.5px] text-[#6D7483]">
                <span>0.10 Focused</span>
                <span>1.00 Full vocab</span>
              </div>
            </div>
          </div>
        </section>

        {/* Section 1: Flagship Gemma-4 E4B Checkpoint Upload */}
        <section aria-label="Flagship Gemma-4 E4B checkpoint" className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-white">Gemma-4 E4B Flagship (.uor-r4.bin)</h2>
              <p className="mt-0.5 text-xs text-[#8B92A0]">
                Drop your RTX 4090 QAT export here to run Gemma-4 E4B locally with 1.58-bit ternary weights, D11 speculative verification, and 4D Hopf tracing.
              </p>
            </div>
            <button
              type="button"
              onClick={handleDownloadGemma4Script}
              data-testid="download-gemma4-qat-btn"
              className="flex items-center gap-1.5 text-xs font-medium text-[#7AA8FF] transition-colors hover:text-white whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5" />
              <span>qat_gemma4_uor_r4.py</span>
            </button>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            className={`flex flex-col items-center justify-between gap-4 rounded-lg border border-dashed px-6 py-5 transition-colors sm:flex-row ${
              isDragging
                ? 'border-[#4F8BFF] bg-[#151E30]'
                : 'border-[#2A3040] bg-[#12151C] hover:border-[#3A4358]'
            }`}
          >
            <div className="flex items-center gap-3.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-[#1A202D] text-[#7AA8FF]">
                <Upload className="h-4 w-4" />
              </div>
              <div>
                <div className="text-sm font-medium text-white">
                  Upload local <span className="font-mono text-[#93B8FF]">.uor-r4.bin</span> checkpoint
                </div>
                <div className="mt-0.5 text-xs text-[#7A8499]">
                  Supports UOR4 v3 Gemma-4 E4B (PLE, dual proportional RoPE, KV-sharing) and v1/v2 checkpoints · cached offline in IndexedDB
                </div>
              </div>
            </div>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={isConverting}
              className="shrink-0 rounded-md bg-[#4F8BFF] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#3B7AF5] disabled:opacity-50 whitespace-nowrap"
            >
              Choose File
            </button>
          </div>

          {/* Optional Distilled D11 Speculative Draft Table (gemma4-e4b-d11-draft.json) */}
          <div className="flex flex-col items-start justify-between gap-3 rounded-lg border border-[#1E2330] bg-[#0F1219] px-4 py-3 sm:flex-row sm:items-center">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2 text-xs font-medium text-white">
                <span>Distilled D11 Speculative Draft Table</span>
                <span className="font-mono text-[11px] text-[#7A8499]">uor-r4-d11-draft-v1 (.json)</span>
              </div>
              <p className="mt-0.5 text-xs text-[#7F889B]">
                Optional companion table (e.g. <span className="font-mono text-[#B7C3D9]">gemma4-e4b-d11-draft.json</span>) for cold-start speculative decoding — auto-saved offline.
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              {(status.distilledDraftEntries ?? 0) > 0 ? (
                <>
                  <span
                    data-testid="d11-draft-badge"
                    className="flex items-center gap-1.5 font-mono text-xs tabular-nums text-[#4ADE80] whitespace-nowrap"
                  >
                    <Check className="h-3.5 w-3.5" />
                    <span>{status.distilledDraftEntries!.toLocaleString()} transitions</span>
                  </span>
                  <button
                    type="button"
                    data-testid="clear-d11-draft-btn"
                    onClick={onClearD11Draft}
                    className="rounded-md border border-[#272C38] bg-[#14171F] px-2.5 py-1 text-xs text-[#9BA2B0] transition-colors hover:border-[#5B262C] hover:text-[#FCA5A5] whitespace-nowrap"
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
                  className="rounded-md border border-[#2C354A] bg-[#161C29] px-3 py-1.5 text-xs font-medium text-[#D8DFEC] transition-colors hover:border-[#4F8BFF] hover:text-white disabled:opacity-45 whitespace-nowrap"
                >
                  Attach Draft .json
                </button>
              )}
            </div>
          </div>
        </section>

        {/* Section 2: Curated Bridge Models (Qwen2.5-1.5B-Instruct Primary) */}
        <section aria-label="Curated browser models" className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-white">Convert from Raw SafeTensors</h2>
              <p className="mt-0.5 text-xs text-[#8B92A0]">
                Optional in-browser conversion from unquantized Hugging Face SafeTensors into 3-plane or 1-plane Z/256Z bit-planes.
              </p>
            </div>

            <div
              className="flex items-center gap-1 rounded-md border border-[#222632] bg-[#11141A] p-0.5"
              role="group"
              aria-label="Bit-plane packing precision"
            >
              <button
                type="button"
                onClick={() => setNumPlanes(3)}
                className={`rounded px-2.5 py-1 font-mono text-[11px] transition-colors whitespace-nowrap ${
                  numPlanes === 3
                    ? 'bg-[#222836] text-white'
                    : 'text-[#8B92A0] hover:text-white'
                }`}
              >
                3-Plane (4-bit)
              </button>
              <button
                type="button"
                onClick={() => setNumPlanes(1)}
                className={`rounded px-2.5 py-1 font-mono text-[11px] transition-colors whitespace-nowrap ${
                  numPlanes === 1
                    ? 'bg-[#222836] text-white'
                    : 'text-[#8B92A0] hover:text-white'
                }`}
              >
                1-Plane (1.58-bit)
              </button>
            </div>
          </div>

          <div className="divide-y divide-[#1E222C] rounded-lg border border-[#222632] bg-[#12151C]">
            {OPEN_WEIGHTS_PRESETS.map((preset) => {
              const isLoaded = activeRepoId === preset.repoId;
              const targetMb = numPlanes === 3 ? preset.uorR4Mb3Plane : preset.uorR4Mb1Plane;
              return (
                <div
                  key={preset.id}
                  className="flex flex-col justify-between gap-3 px-4 py-3.5 transition-colors hover:bg-[#161A23] sm:flex-row sm:items-center"
                >
                  <div className="min-w-0 space-y-0.5">
                    <div className="flex items-center gap-2.5">
                      <span className="font-mono text-sm font-medium text-white">
                        {preset.label}
                      </span>
                      <span className="font-mono text-xs text-[#7A8499] tabular-nums">
                        {preset.paramsLabel} · ~{targetMb} MB
                        {preset.recommended ? ' · Primary' : ''}
                      </span>
                    </div>
                    <p className="text-xs text-[#8B92A0]">{preset.description}</p>
                  </div>

                  <div className="flex shrink-0 items-center gap-2">
                    {isLoaded ? (
                      <span className="flex items-center gap-1.5 font-mono text-xs text-[#4ADE80] whitespace-nowrap">
                        <Check className="h-3.5 w-3.5" />
                        <span>Active</span>
                      </span>
                    ) : (
                      <button
                        type="button"
                        disabled={isConverting}
                        onClick={() => onConvertPreset(preset.repoId, numPlanes)}
                        className="rounded-md border border-[#2C3344] bg-[#181C26] px-3.5 py-1.5 text-xs font-medium text-[#E2E6EE] transition-colors hover:border-[#4F8BFF] hover:bg-[#1D2536] hover:text-white disabled:opacity-50 whitespace-nowrap"
                      >
                        Convert &amp; Load
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Section 3: Minimal Serving & Eval Baseline */}
        <section aria-label="Quick serving evaluation" className="space-y-3 border-t border-[#1E222C] pt-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-white">Serving Eval &amp; Lawful Audit</h2>
              <p className="mt-0.5 text-xs text-[#8B92A0]">
                Baseline check for the active D11 speculative kernel, 4D Hopf fiber fidelity, and zero-float serving invariants.
              </p>
            </div>
            <div className="flex items-center gap-2">
              {!status.loaded && (
                <button
                  type="button"
                  onClick={onToggleSpeculativeD11}
                  aria-pressed={useSpeculativeD11}
                  data-testid="toggle-d11-spec-full"
                  className="rounded-md border border-[#262B38] bg-[#13161E] px-3 py-1.5 font-mono text-xs text-[#9BA2B0] transition-colors hover:text-white whitespace-nowrap"
                >
                  {useSpeculativeD11 ? 'D11 Spec: On' : 'D11 Spec: Off'}
                </button>
              )}
              <button
                type="button"
                onClick={() => onRunBenchmark(25000)}
                className="flex items-center gap-1.5 rounded-md border border-[#2B354A] bg-[#161B26] px-3.5 py-1.5 text-xs font-medium text-[#E2E6EE] transition-colors hover:border-[#4F8BFF] hover:text-white whitespace-nowrap"
              >
                <Play className="h-3.5 w-3.5 text-[#7AA8FF]" />
                <span>Run D11 Kernel Benchmark</span>
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 divide-y divide-[#1E222C] rounded-lg border border-[#222632] bg-[#12151C] sm:grid-cols-3 sm:divide-x sm:divide-y-0">
            <div className="px-4 py-3.5">
              <div className="text-xs text-[#8B92A0]">D11 Routing Kernel (Measured)</div>
              <div
                data-testid="benchmark-tok-per-sec"
                className="mt-1 font-mono text-lg font-semibold tabular-nums text-white"
              >
                {benchmarkResult ? `${benchmarkResult.tokensPerSec.toLocaleString()} tok/s` : '—'}
              </div>
              <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[#7A8499]">
                {benchmarkResult ? `${benchmarkResult.latencyUsPerToken} µs/tok (draft routing only)` : 'Run benchmark to measure'}
              </div>
            </div>

            <div className="px-4 py-3.5">
              <div className="text-xs text-[#8B92A0]">4D Hopf Fiber Recall</div>
              <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#4ADE80]">
                {radialReport.kept4DRecallPct}%
              </div>
              <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[#7A8499]">
                {radialReport.unique4DKeptStates}/{radialReport.totalStates} unique S³ shells · {radialReport.maxReconstructionErrQ30} ULP err
              </div>
            </div>

            <div className="px-4 py-3.5">
              <div className="text-xs text-[#8B92A0]">Active Runtime Precision</div>
              <div className="mt-1 font-mono text-sm font-semibold text-[#7AA8FF]">
                {status.loaded
                  ? status.backend === 'webgpu-popcnt'
                    ? 'WebGPU FP16/F32 + Ternary'
                    : 'WASM + Ternary'
                  : latestNativeSession
                    ? `UORL v${latestNativeSession.version} Bit-Plane`
                    : 'D11 Integer Draft'}
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-[#7A8499]">
                {status.loaded
                  ? useSparsemax
                    ? 'Tsallis-16 (0 Softmax · FP activations)'
                    : 'Softmax A/B (FP activations)'
                  : latestNativeSession
                    ? latestNativeSession.wasmSimdEnabled
                      ? 'WASM SIMD128 · 0 Softmax · 0 exp()'
                      : 'Integer Bit-Plane · 0 Softmax'
                    : '0 floats in D11 routing kernel'}
              </div>
            </div>
          </div>

          {/* Native UOR-R4 Gate 0 & Gate 1 Real-Device CPU/WASM-SIMD128 + wick Trainer Bundle */}
          <div className="mt-4 rounded-lg border border-[#222632] bg-[#12151C] p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-white">
                  Native `.uor-lut` Package Loader (v2–v8 Trained Checkpoints · v9 Forward-Pass Prototype)
                </h3>
                <p className="mt-0.5 text-xs text-[#8B92A0]">
                  <strong className="text-[#FCD34D]">Status:</strong> UORL v9 is currently a <strong className="text-white">forward pass only with no CUDA trainer yet</strong> — its current projections are 2-bit bit-planes (Hopf S³ → S² × S¹ weight code planned for v10 per Rule 4), and <strong className="text-white">none of v9 has been trained</strong>. Load a trained v2–v8 `.uor-lut` checkpoint from disk/HuggingFace or test the untrained v9 WASM SIMD128 forward prototype below.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <a
                  href="/api/gate1/bundle.tar.gz"
                  download="uor-r4-native-v20-uorlv9.tar.gz"
                  data-testid="download-gate1-bundle"
                  className="flex items-center gap-1.5 rounded-md border border-[#2B354A] bg-[#161B26] px-3 py-1.5 text-xs font-medium text-[#7AA8FF] transition-colors hover:border-[#4F8BFF] hover:text-white whitespace-nowrap"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>uor-r4-native-v20.tar.gz</span>
                </a>
                <button
                  type="button"
                  onClick={handleCopyClaudePrompt}
                  data-testid="copy-claude-gate1-prompt"
                  className="flex items-center gap-1.5 rounded-md border border-[#2B354A] bg-[#161B26] px-3 py-1.5 text-xs font-medium text-[#D8DFEC] transition-colors hover:border-[#4F8BFF] hover:text-white whitespace-nowrap"
                >
                  {copiedClaudePrompt ? (
                    <Check className="h-3.5 w-3.5 text-[#4ADE80]" />
                  ) : (
                    <Copy className="h-3.5 w-3.5 text-[#8B92A0]" />
                  )}
                  <span>{copiedClaudePrompt ? 'Copied UORL v9 Prompt' : 'Copy Claude UORL v9 Prompt'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => uorLutInputRef.current?.click()}
                  data-testid="load-trained-uor-lut"
                  className="flex items-center gap-1.5 rounded-md border border-[#2B354A] bg-[#161B26] px-3 py-1.5 text-xs font-medium text-[#D8DFEC] transition-colors hover:border-[#4F8BFF] hover:text-white whitespace-nowrap"
                >
                  <Upload className="h-3.5 w-3.5 text-[#7AA8FF]" />
                  <span>Load .uor-lut (v2–v9)</span>
                </button>
                <button
                  type="button"
                  onClick={handleBootUorlV9WasmSimd}
                  data-testid="run-uorlv9-wasm-simd"
                  className="flex items-center gap-1.5 rounded-md bg-[#4F8BFF] px-3.5 py-1.5 text-xs font-medium text-white transition-colors hover:bg-[#3B7AF5] whitespace-nowrap"
                >
                  <Play className="h-3.5 w-3.5" />
                  <span>Run UORL v9 WASM SIMD128</span>
                </button>
                <button
                  type="button"
                  disabled={runningGate0}
                  onClick={handleRunGate0CpuBenchmark}
                  data-testid="run-gate0-cpu-benchmark"
                  className="flex items-center gap-1.5 rounded-md border border-[#2B354A] bg-[#161B26] px-3.5 py-1.5 text-xs font-medium text-[#E2E6EE] transition-colors hover:border-[#4F8BFF] hover:text-white disabled:opacity-50 whitespace-nowrap"
                >
                  {runningGate0 ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-[#7AA8FF]" />
                  ) : (
                    <Play className="h-3.5 w-3.5 text-[#4ADE80]" />
                  )}
                  <span>{runningGate0 ? 'Measuring CPU...' : 'Gate 0 Multi-Core'}</span>
                </button>
              </div>
            </div>

            {/* Single-File HuggingFace `.uor-lut` Streaming Bar */}
            <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-[#1D2434] pt-3">
              <div className="relative min-w-[240px] flex-1">
                <Link2 className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#64748B]" />
                <input
                  type="text"
                  data-testid="hf-uorl-url-input"
                  value={hfUorlUrl}
                  onChange={(e) => setHfUorlUrl(e.target.value)}
                  placeholder="hf://org/repo/model.uor-lut or https://huggingface.co/.../resolve/main/model.uor-lut"
                  className="w-full rounded-md border border-[#252D3F] bg-[#0D1017] py-1.5 pl-8 pr-3 font-mono text-xs text-white placeholder-[#64748B] focus:border-[#4F8BFF] focus:outline-none"
                />
              </div>
              <button
                type="button"
                disabled={hfDownloading || !hfUorlUrl.trim()}
                onClick={handleFetchHfUorl}
                data-testid="stream-hf-uorl-btn"
                className="flex items-center gap-1.5 rounded-md border border-[#2B354A] bg-[#161B26] px-3 py-1.5 text-xs font-medium text-[#D8DFEC] transition-colors hover:border-[#4F8BFF] hover:text-white disabled:opacity-50 whitespace-nowrap"
              >
                {hfDownloading ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-[#7AA8FF]" />
                ) : (
                  <CloudDownload className="h-3.5 w-3.5 text-[#7AA8FF]" />
                )}
                <span>{hfDownloading ? 'Streaming...' : 'Stream .uor-lut from HuggingFace'}</span>
              </button>
            </div>

            {hfProgress && (
              <div className="mt-2 font-mono text-[11px] text-[#A2AAB9]">
                {hfProgress.fromCache
                  ? `Loaded from IndexedDB cache (${(hfProgress.loadedBytes / (1024 * 1024)).toFixed(2)} MB)`
                  : `Downloading: ${(hfProgress.loadedBytes / (1024 * 1024)).toFixed(2)} MB${hfProgress.totalBytes > 0 ? ` / ${(hfProgress.totalBytes / (1024 * 1024)).toFixed(2)} MB (${hfProgress.percent}%)` : ''} · ${hfProgress.mbPerSec} MB/s`}
              </div>
            )}

            {uorlV9Model && uorlV9Bench && (
              <div
                data-testid="uorlv9-simd-result"
                className="mt-3 rounded-md border border-[#24324A] bg-[#0D1017] p-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-xs font-medium text-white">
                    {uorlV9SourceLabel} · UORL v{uorlV9Model.header.version} ({uorlV9Bench.fileKb} KB · {uorlV9Model.manifest?.trained ? 'TRAINED' : 'UNTRAINED FORWARD PROTOTYPE'})
                  </span>
                  <span className="font-mono text-[11px] text-[#4ADE80]">
                    WASM SIMD128 ({uorlV9Bench.simdEnabled ? 'i8x16.popcnt' : 'SWAR'}) · {uorlV9Model.manifest?.weightEncoding ?? 'bitplane-2bit'} · 0 Softmax
                  </span>
                </div>
                <div className="mt-1.5 font-mono text-xs tabular-nums text-[#E2E8F0]">
                  Measured 1-Thread (untrained weights): <span className="text-[#7AA8FF]">{uorlV9Bench.singleThreadTokensPerSec.toLocaleString()} tok/s</span> ·{' '}
                  {uorlV9Bench.elapsedMs} ms / {uorlV9Bench.tokensEvaluated} tok · Kernel: {uorlV9Bench.kernelBitplaneGopsPerSec} Gops/s
                </div>
                <div className="mt-1 font-mono text-[11px] text-[#8B92A0]">
                  Nested S³ (L≤{uorlV9Model.header.maxL}) · Cl+(0,6)=f{uorlV9Bench.lastCl06Frame} · Kuramoto lock=0x{uorlV9Bench.lastKuramotoLockBits.toString(16)} · Sparsemax k={uorlV9Bench.lastSparsemaxSupport}/{uorlV9Model.header.windowSlots} · Manifest SHA-256:{' '}
                  {uorlV9Integrity?.valid ? `OK (${uorlV9Integrity.weightsPayloadSha256Computed.slice(0, 10)})` : 'UNVERIFIED'}
                </div>
                {latestNativeSession && onNativeUorlLoaded && (
                  <div className="mt-2.5 flex items-center justify-between gap-2 border-t border-[#1D2434] pt-2.5">
                    <span className="text-[11px] text-[#9BA3B4]">
                      Registered in Studio Chat switcher as a live local `.uor-lut` lane.
                    </span>
                    <button
                      type="button"
                      data-testid="use-native-uorl-in-chat"
                      onClick={() => onNativeUorlLoaded(latestNativeSession, true)}
                      className="rounded-md bg-[#4F8BFF] px-3 py-1 text-xs font-medium text-white transition-colors hover:bg-[#3B7AF5] whitespace-nowrap"
                    >
                      Use in Live Chat →
                    </button>
                  </div>
                )}
              </div>
            )}

            {uorlError && (
              <div className="mt-3 rounded-md border border-[#5B262C] bg-[#1E1114] px-3 py-2 font-mono text-xs text-[#FCA5A5]">
                {uorlError}
              </div>
            )}

            {uorlReport && (
              <div
                data-testid="uor-lut-verification-result"
                className="mt-3 rounded-md border border-[#24324A] bg-[#0D1017] p-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-xs font-medium text-white">
                    {uorlReport.fileName} · {uorlReport.tierLabel} ({uorlReport.fileMb} MB)
                  </span>
                  <span
                    className={`font-mono text-[11px] ${
                      uorlReport.parityMatchesGpuHeader ? 'text-[#4ADE80]' : 'text-[#FCA5A5]'
                    }`}
                  >
                    {uorlReport.parityMatchesGpuHeader
                      ? `GPU == Browser CPU BIT-EXACT (${uorlReport.computedParityHex})`
                      : `PARITY MISMATCH (${uorlReport.computedParityHex} != ${uorlReport.header.parityChecksumHex})`}
                  </span>
                </div>
                <div className="mt-1.5 font-mono text-xs tabular-nums text-[#A2AAB9]">
                  Steps: {uorlReport.header.trainSteps.toLocaleString()} · Val est BPB:{' '}
                  {uorlReport.header.valBpb.toFixed(3)} · Browser CPU:{' '}
                  {uorlReport.browserCpuTokensPerSec.toLocaleString()} tok/s ({uorlReport.latencyUsPerToken} µs/tok)
                </div>
                <div className="mt-0.5 font-mono text-[11px] text-[#64748B]">
                  {uorlReport.header.numBlocks} blocks · d={uorlReport.header.dModel} · inter={uorlReport.header.expertInter} · {uorlReport.header.numExperts} H4 experts (top-{uorlReport.header.topK}) · vocab={uorlReport.header.vocabSize}
                </div>
                {latestNativeSession && onNativeUorlLoaded && (
                  <div className="mt-2.5 flex items-center justify-between gap-2 border-t border-[#1D2434] pt-2.5">
                    <span className="text-[11px] text-[#9BA3B4]">
                      Ready for live Studio Chat (UORL v{uorlReport.header.version} bit-exact).
                    </span>
                    <button
                      type="button"
                      data-testid="use-native-uorl-in-chat"
                      onClick={() =>
                        onNativeUorlLoaded(
                          { ...latestNativeSession, tokenizer: uorlTokenizer ?? latestNativeSession.tokenizer },
                          true
                        )
                      }
                      className="rounded-md bg-[#4F8BFF] px-3 py-1 text-xs font-medium text-white transition-colors hover:bg-[#3B7AF5] whitespace-nowrap"
                    >
                      Use in Live Chat →
                    </button>
                  </div>
                )}

                {uorlModel && (
                  <div className="mt-3 border-t border-[#1D2434] pt-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <label htmlFor="uorl-prompt-input" className="sr-only">
                        Local UORL prompt
                      </label>
                      <input
                        id="uorl-prompt-input"
                        type="text"
                        value={uorlPrompt}
                        onChange={(e) => setUorlPrompt(e.target.value)}
                        placeholder="Prompt text for local browser CPU decode..."
                        className="min-w-[200px] flex-1 rounded-md border border-[#252D3F] bg-[#121621] px-2.5 py-1.5 text-xs text-white placeholder-[#64748B] focus:border-[#4F8BFF] focus:outline-none"
                      />
                      <label htmlFor="uorl-rep-penalty" className="sr-only">
                        Repetition penalty
                      </label>
                      <select
                        id="uorl-rep-penalty"
                        value={uorlRepPenalty}
                        onChange={(e) => setUorlRepPenalty(Number(e.target.value))}
                        className="rounded-md border border-[#252D3F] bg-[#121621] px-2 py-1.5 font-mono text-xs text-[#D8DFEC] focus:border-[#4F8BFF] focus:outline-none"
                      >
                        <option value={0}>Rep-Pen: Off</option>
                        <option value={24}>Rep-Pen: 24</option>
                        <option value={48}>Rep-Pen: 48</option>
                        <option value={72}>Rep-Pen: 72</option>
                      </select>
                      <button
                        type="button"
                        onClick={() => uorTokInputRef.current?.click()}
                        className="flex items-center gap-1.5 rounded-md border border-[#2B354A] bg-[#161B26] px-2.5 py-1.5 text-xs font-medium text-[#A2AAB9] transition-colors hover:border-[#4F8BFF] hover:text-white whitespace-nowrap"
                      >
                        <Upload className="h-3 w-3 text-[#7AA8FF]" />
                        <span>{uorlTokenizerName ? uorlTokenizerName : 'Load tokenizer.json'}</span>
                      </button>
                      <button
                        type="button"
                        onClick={handleRunUorlLocalGenerate}
                        data-testid="run-uor-lut-local-gen"
                        className="flex items-center gap-1.5 rounded-md bg-[#4F8BFF] px-3 py-1.5 text-xs font-medium text-white transition-colors hover:bg-[#3B7AF5] whitespace-nowrap"
                      >
                        <Play className="h-3 w-3" />
                        <span>Generate (48 tok)</span>
                      </button>
                    </div>
                    {uorlGenResult && (
                      <div
                        data-testid="uor-lut-gen-output"
                        className="mt-2.5 rounded border border-[#1E2738] bg-[#0A0D13] p-2.5"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[#7A8499]">
                          <span>
                            {uorlTokenizer ? 'Decoded UTF-8 Output' : 'Token IDs (load tokenizer.json for text)'}
                          </span>
                          <span className="tabular-nums text-[#4ADE80]">
                            {uorlGenResult.tokensPerSec.toLocaleString()} tok/s · {uorlGenResult.elapsedMs} ms
                          </span>
                        </div>
                        <div className="mt-1 whitespace-pre-wrap break-words font-mono text-xs text-[#E2E8F0]">
                          {uorlGenResult.decodedText}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {gate0Reports.length > 0 && (
              <div
                data-testid="gate0-results"
                className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2"
              >
                {gate0Reports.map((rep) => (
                  <div
                    key={rep.tierId}
                    className="rounded-md border border-[#1E2330] bg-[#0D1017] p-3"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-xs font-medium text-white">
                        {rep.label}
                      </span>
                      <span className="shrink-0 whitespace-nowrap font-mono text-[11px] text-[#4ADE80]">
                        {rep.speakerPhaseIsolationPassed ? 'U(1) Recall OK' : 'U(1) FAIL'}
                      </span>
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                      <span className="font-mono text-lg font-semibold tabular-nums text-[#7AA8FF]">
                        {rep.multiCoreTokensPerSec.toLocaleString()} tok/s
                      </span>
                      <span className="font-mono text-xs tabular-nums text-[#4ADE80]">
                        ({rep.workerCount} threads · {rep.multiCoreSpeedup}×)
                      </span>
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[#A2AAB9]">
                      1-thread floor: {rep.tokensPerSec.toLocaleString()} tok/s ({rep.latencyUsPerToken} µs/tok) ·{' '}
                      {rep.multiCoreParityPassed ? 'Bit-exact' : 'PARITY FAIL'}
                    </div>
                    <div className="mt-1 font-mono text-[11px] text-[#7A8499]">
                      {rep.activeKbPerToken} KB active/tok · {rep.totalSparseParamsM}M sparse 2-bit · {rep.backend}
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] text-[#64748B]">
                      0 floats · 0 MatMul · 0 Softmax · {rep.checksumHex}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
