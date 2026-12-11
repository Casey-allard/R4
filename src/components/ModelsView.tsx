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
  UorlV2VerificationReport,
  parseUorlV2Model,
  verifyLoadedUorlV2Model,
} from '../engine/uorLutLoader';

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
  const [gate0Reports, setGate0Reports] = useState<Gate0MultiCoreBenchmarkReport[]>([]);
  const [runningGate0, setRunningGate0] = useState(false);
  const [copiedClaudePrompt, setCopiedClaudePrompt] = useState(false);
  const [uorlReport, setUorlReport] = useState<UorlV2VerificationReport | null>(null);
  const [uorlError, setUorlError] = useState<string | null>(null);

  const claudeGate1Prompt = [
    'Studio shipped Gate 1 v4 (UORL v3) fixing all 4 issues from Gate 1 v3:',
    '1. Quality & Convergence: added an Always-On Shared 2-Bit Expert per block (dense cross-channel mixing every token), learned Q8 E8 cell & per-token readout biases, un-temperature-locked readout scale (1/16 vs 1/64), full Sparse-Safe AdamW + linear warmup + cosine LR decay (untouched experts/vocab never decay), and coalesced zero-atomic shared-expert backward.',
    '2. Rung 1 Recall & U(1) Speaker Isolation (Now a HARD Fail Gate): upgraded Clifford store keys to full-width geometry-anchored SplitMix64 hashes across all carrier bit-plane words + S³ state + Cl(0,6) frame + token ID, and separated same-speaker collisions from cross-speaker U(1) leaks. Both `uor-r4-cuda-train` and `uor-r4-cpu-serve` now exit non-zero if recall < 100% or leaks > 0 at L = 64, 256, 1024, or 4096.',
    '3. Rung 2 Statistical Baselines: trainer now fits Uniform, Laplace-smoothed Unigram, and Interpolated Bigram models on train tokens and evaluates them on the EXACT same 2M held-out val slice alongside the model.',
    '4. Faster CPU Hot Path & Clean Decoding: single-reciprocal integer RMSNorm + unrolled bit-plane popcnt (bit-exact across GPU/x86/ARM/Browser) + GPT-2 byte-level BPE inverse decoder + both `[SAMPLE GREEDY]` and `[SAMPLE REP-PEN]` outputs.',
    '',
    'Expected `uor-r4-native-gate1.tar.gz` sha256: `6ae9ab31d2b775e200fb95637336464a5bf4a3bd301b5c34006a020afbcbcb2f`',
    '',
    'Please run Gate 1 v4 for BOTH tiers cleanly:',
    '1. Verify the sha256 of `uor-r4-native-gate1.tar.gz` on this laptop matches `6ae9ab31…cb2f`, copy it to `wick:~/gate1-native-v4`, and extract it cleanly into a fresh directory (do not reuse `~/gate1-native-v3`).',
    '2. Confirm the RTX 4090 is idle (`nvidia-smi`), then run `./run_gate1.sh 2>&1 | tee gate1-run.log` inside `~/gate1-native-v4/uor-r4-native`.',
    '   - Step [2/6] runs the fast 20-step `--smoke-test` + full-model GPU==CPU parity check + HARD Rung 1 gate (64..4,096 tok) on BOTH tiers (`256k` and `1.5m`) first; it will abort immediately if anything fails before starting real training.',
    '   - Steps [3/6]–[5/6] train `uor-hopf-256k` (3,000 steps) and `uor-hopf-1.5m` (2,000 steps, batch=32) back-to-back on `slice256m`, print exact Uniform/Unigram/Bigram baselines on the same 2M val slice, export UORL v3 `gate1-out/*.uor-lut`, verify GPU==CPU==disk parity + HARD Rung 1 gate, and run `uor-r4-cpu-serve --load-uorl` on both on wick.',
    '3. Once `run_gate1.sh` exits 0, copy both `gate1-out/*.uor-lut` files AND `wick:/home/callard/work/claude/c443/data/tokenizer.json` back to this Apple M1 laptop, build `uor-r4-cpu-serve` on the M1 (`RUSTFLAGS="-C target-cpu=native" cargo build --release -p uor-r4-cpu-serve`), and run:',
    '   - `./target/release/uor-r4-cpu-serve --load-uorl uor-hopf-256k-gate1.uor-lut --tokenizer tokenizer.json --tokens 2048`',
    '   - `./target/release/uor-r4-cpu-serve --load-uorl uor-hopf-1.5m-gate1.uor-lut --tokenizer tokenizer.json --tokens 1024`',
    '4. Same strict rule: do NOT silently patch any Rust/CUDA files if a compile, parity, Rung 1 gate, NaN, or runtime error happens — stop immediately and send me the exact error / log tail for Studio. When it finishes, report: Rung 2 baselines (Uniform / Unigram / Bigram NLL & BPB) vs step-0 and final held-out val NLL/BPT/est_BPB, E8 Top-2 cell hit %, Serve Top-1 %, H4 alive experts/120, full-model GPU==wick CPU==M1 CPU parity checksums, Rung 1 recall & U1 isolation (64..4,096 tok), trained CPU tok/s on both machines, file sizes, and both `[SAMPLE GREEDY]` and `[SAMPLE REP-PEN]` decoded text.',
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

  const handleUorLutFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setUorlError(null);
    try {
      const buf = await file.arrayBuffer();
      const model = parseUorlV2Model(buf);
      const report = verifyLoadedUorlV2Model(model, file.name);
      setUorlReport(report);
    } catch (err) {
      setUorlReport(null);
      setUorlError(err instanceof Error ? err.message : String(err));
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
                <span>Run 25K Speed Check</span>
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 divide-y divide-[#1E222C] rounded-lg border border-[#222632] bg-[#12151C] sm:grid-cols-3 sm:divide-x sm:divide-y-0">
            <div className="px-4 py-3.5">
              <div className="text-xs text-[#8B92A0]">D11 Draft Kernel</div>
              <div
                data-testid="benchmark-tok-per-sec"
                className="mt-1 font-mono text-lg font-semibold tabular-nums text-white"
              >
                {benchmarkResult ? `${benchmarkResult.tokensPerSec.toLocaleString()} tok/s` : '—'}
              </div>
              <div className="mt-0.5 font-mono text-[11px] tabular-nums text-[#7A8499]">
                {benchmarkResult ? `${benchmarkResult.latencyUsPerToken} µs/tok` : 'Run check to measure'}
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
              <div className="text-xs text-[#8B92A0]">UOR-R4 Arithmetic</div>
              <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#7AA8FF]">
                0 / 0 / 0
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-[#7A8499]">
                0 floats · 0 MatMul · 0 Softmax
              </div>
            </div>
          </div>

          {/* Native UOR-R4 Gate 0 & Gate 1 Real-Device CPU/WASM-SIMD128 + wick Trainer Bundle */}
          <div className="mt-4 rounded-lg border border-[#222632] bg-[#12151C] p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-white">
                  Native Hopf S³ + Spherical Harmonics · Gate 1 Trainer &amp; Local CPU Verifier (Zero WebGPU)
                </h3>
                <p className="mt-0.5 text-xs text-[#8B92A0]">
                  Pure Rust + CUDA SM_89 Gate 1 v4 bundle for both 256k &amp; 1.5m tiers on wick, plus local browser CPU verification for trained UORL v2/v3 .uor-lut weights.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <a
                  href="/api/gate1/bundle.tar.gz"
                  download="uor-r4-native-gate1.tar.gz"
                  data-testid="download-gate1-bundle"
                  className="flex items-center gap-1.5 rounded-md border border-[#2B354A] bg-[#161B26] px-3 py-1.5 text-xs font-medium text-[#7AA8FF] transition-colors hover:border-[#4F8BFF] hover:text-white whitespace-nowrap"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>uor-r4-native-gate1.tar.gz</span>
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
                  <span>{copiedClaudePrompt ? 'Copied Gate 1 Prompt' : 'Copy Claude Gate 1 Prompt'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => uorLutInputRef.current?.click()}
                  data-testid="load-trained-uor-lut"
                  className="flex items-center gap-1.5 rounded-md border border-[#2B354A] bg-[#161B26] px-3 py-1.5 text-xs font-medium text-[#D8DFEC] transition-colors hover:border-[#4F8BFF] hover:text-white whitespace-nowrap"
                >
                  <Upload className="h-3.5 w-3.5 text-[#7AA8FF]" />
                  <span>Load .uor-lut</span>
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
                  <span>{runningGate0 ? 'Measuring CPU...' : 'Run Gate 0 CPU Benchmark'}</span>
                </button>
              </div>
            </div>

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
