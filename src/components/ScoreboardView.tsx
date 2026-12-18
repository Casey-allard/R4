import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeftRight,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ClipboardCopy,
  Cpu,
  Download,
  FileJson,
  MoreHorizontal,
  ShieldCheck,
  TrendingDown,
  Trash2,
  Upload,
  XCircle,
} from 'lucide-react';
import {
  type WeightCodeBakeoffRow,
  matvecHopf2IAddOnly,
  quantizeMatrixHopf2I,
  runGeometricWeightCodeBakeoff,
} from '../engine/geometricWeightCodes';
import {
  WasmSimd128Hopf2IEngine,
  computeHopf2IParityHash,
  packHopf2IMatrixForWasm,
} from '../engine/uorHopf2IWasm';
import {
  type Hopf2IWebGpuVsWasmReport,
  benchmarkHopf2IWebGpuVsWasm,
} from '../engine/uorHopf2IWebGpu';
import {
  type UordPacket,
  type UordShardManifest,
  decodeUordPacket,
  encodeUordPacket,
  floatLogProbToQ88,
  parseUordShardManifest,
  q88ToFloatLogProb,
} from '../engine/uorDistillSchema';
import {
  EVAL_RECEIPT_SCHEMA_VERSION,
  UorEvalReceipt,
  buildEvalReceiptSchemaExample,
  loadStoredEvalReceipts,
  mergeEvalReceipts,
  parseEvalReceiptsJson,
  saveStoredEvalReceipts,
} from '../engine/scoreboardReceipts';
import type { LoadedCheckpointRecord } from '../engine/loadNativeUorlFile';

interface ScoreboardViewProps {
  loadedCheckpoints?: readonly LoadedCheckpointRecord[];
  activeCheckpointId?: string | null;
  onActivateCheckpoint?: (record: LoadedCheckpointRecord) => void;
  onTriggerLoadCheckpoint?: () => void;
}

function fmtNum(val: number | null | undefined, digits = 3): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return val.toFixed(digits);
}

function fmtBytesShort(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function fmtDelta(r4Bpb: number, baselineBpb: number | null | undefined): string {
  if (baselineBpb === null || baselineBpb === undefined || !Number.isFinite(baselineBpb)) {
    return '—';
  }
  const d = r4Bpb - baselineBpb;
  return `${d <= 0 ? '' : '+'}${d.toFixed(3)}`;
}

interface V11MilestoneRow {
  readonly id: string;
  readonly label: string;
  readonly mechanism: string;
  readonly proseNll: number;
  readonly recallSummary: string;
  readonly gateSummary: string;
  readonly fuses: string;
  readonly highlight?: boolean;
}

const V11_RESEARCH_MILESTONES: readonly V11MilestoneRow[] = [
  {
    id: 'baseline',
    label: 'Baseline (v10)',
    mechanism: 'gbcombo.sh E8 2.75 bpw',
    proseNll: 2.8967,
    recallSummary: '0% (store OFF)',
    gateSummary: 'fixed',
    fuses: '0 / 0',
  },
  {
    id: 'v11a',
    label: 'V11-A (Q18)',
    mechanism: 'Q18 hmem + round-half-away decay',
    proseNll: 2.8992,
    recallSummary: 'L=16 +66.4 (2k)',
    gateSummary: '128 fixed',
    fuses: '0 / 0',
  },
  {
    id: 'v11b',
    label: 'V11-B (d_k=16)',
    mechanism: 'Wider 16-mode keys, tied Q=K',
    proseNll: 2.8621,
    recallSummary: 'L=16 +95.3 · L=64 +50.8',
    gateSummary: '128 fixed',
    fuses: '1 / 1',
  },
  {
    id: 'v11c',
    label: 'V11-C (L1 gate)',
    mechanism: '0.5*(1 + z/(64+|z|)) rational gate, race-free',
    proseNll: 2.8312,
    recallSummary: 'L=16 +97.7 · L=64 +96.1',
    gateSummary: 'h7 128.5 / 34.5',
    fuses: '1 / 0',
  },
  {
    id: 'v11d',
    label: 'V11-D (Q10 decay)',
    mechanism: 'Multi-scale Q10 decay (h7 1023/1024)',
    proseNll: 2.8082,
    recallSummary: '16/64: +99.2 / +96.9 (0.9156) · int: L128 +60.2 · L256 +34.4 · L512 +3.9',
    gateSummary: 'h7 94.5 / 43.5',
    fuses: '0 / 0',
  },
  {
    id: 'v11e',
    label: 'V11-E (L3 cubic)',
    mechanism: 'Cubic tail 0.5*128^3/(128+|z|)^3 (PR #19)',
    proseNll: 2.7931,
    recallSummary: 'int 4k: L16 +80.5 · L64 +76.6 · L128 +68.0 · L256 +44.5 · L512 +13.3 (10k active)',
    gateSummary: 'h7 27 / 8 (L=512)',
    fuses: '0 / 0',
  },
  {
    id: 'v11f',
    label: 'V11-F (M10)',
    mechanism: 'Learned Q8 gate bias (PR #22; 2048-ctx prose P=2.7498)',
    proseNll: 2.7498,
    recallSummary: 'L16 +95.3 · L64 +94.5 · L128 +93.0 · L256 +78.9 · L512 +44.5',
    gateSummary: 'h7 +5..+37 (L=512)',
    fuses: '0 / 0',
  },
  {
    id: 'b2',
    label: 'B2 Speedup',
    mechanism: 'Tiled grads + INT8 TC expert fwd (PR #29, 32,854 tok/s, 2.94x)',
    proseNll: 2.7498,
    recallSummary: 'Zero math change · 20-step exact parity vs main',
    gateSummary: '1.55x over B1',
    fuses: '0 / 0',
    highlight: true,
  },
];

interface Hopf2IWasmCardReport extends Hopf2IWebGpuVsWasmReport {
  readonly cosineVsFloat64: number;
  readonly parityHashPrefix: string;
  readonly tamperCaught: boolean;
}

interface UordInspectorResult {
  readonly sourceLabel: string;
  readonly kind: 'packet' | 'manifest';
  readonly packet?: UordPacket;
  readonly manifest?: UordShardManifest;
  readonly tamperCaught?: boolean;
}

export function ScoreboardView({
  loadedCheckpoints = [],
  activeCheckpointId = null,
  onActivateCheckpoint,
  onTriggerLoadCheckpoint,
}: ScoreboardViewProps) {
  const [receipts, setReceipts] = useState<UorEvalReceipt[]>(() => loadStoredEvalReceipts());
  const [ledgerExpanded, setLedgerExpanded] = useState(true);
  const [pasteOpen, setPasteOpen] = useState(false);
  const [pasteText, setPasteText] = useState('');
  const [validationErrors, setValidationErrors] = useState<string[]>([]);
  const [importNotice, setImportNotice] = useState<string | null>(null);
  const [copiedSchema, setCopiedSchema] = useState(false);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const pasteInputRef = useRef<HTMLTextAreaElement | null>(null);
  const moreMenuRef = useRef<HTMLDivElement | null>(null);
  const [confirmClearAll, setConfirmClearAll] = useState(false);
  const [hopf2IBench, setHopf2IBench] = useState<Hopf2IWasmCardReport | null>(null);
  const [hopf2IRunning, setHopf2IRunning] = useState(false);
  const [hopf2IError, setHopf2IError] = useState<string | null>(null);

  const [bakeoffRows, setBakeoffRows] = useState<WeightCodeBakeoffRow[] | null>(null);
  const [bakeoffDist, setBakeoffDist] = useState<'heavy-tailed-t4' | 'gaussian'>('heavy-tailed-t4');
  const [bakeoffRunning, setBakeoffRunning] = useState(false);

  const [uordInspection, setUordInspection] = useState<UordInspectorResult | null>(null);
  const [uordError, setUordError] = useState<string | null>(null);
  const uordFileRef = useRef<HTMLInputElement | null>(null);

  const handleRunHopf2IWasmBench = async () => {
    setHopf2IRunning(true);
    setHopf2IError(null);
    try {
      const perf = await benchmarkHopf2IWebGpuVsWasm(256, 512, 12);
      const rows = 32;
      const cols = 128;
      const w = new Float32Array(rows * cols);
      const xI32 = new Int32Array(cols);
      const xI16 = new Int16Array(cols);
      let s = 0x51a72e1 >>> 0;
      const nextRand = () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 4294967296;
      };
      for (let i = 0; i < w.length; i++) w[i] = (nextRand() * 2 - 1) * 0.5;
      for (let i = 0; i < cols; i++) {
        const v = ((nextRand() * 1024) | 0) - 512;
        xI32[i] = v;
        xI16[i] = v;
      }
      const q = quantizeMatrixHopf2I(w, rows, cols, 2, { shareLevel2HalfScale: true });
      const refF64 = matvecHopf2IAddOnly(q, xI32, true).out;
      const packed = packHopf2IMatrixForWasm(q, true);
      const engine = WasmSimd128Hopf2IEngine.fromMatrix(packed);
      const wasmF64 = engine.matvecFloat64(0, xI16);

      let dot = 0;
      let na = 0;
      let nb = 0;
      for (let r = 0; r < rows; r++) {
        dot += refF64[r] * wasmF64[r];
        na += refF64[r] * refF64[r];
        nb += wasmF64[r] * wasmF64[r];
      }
      const cosineVsFloat64 = dot / (Math.sqrt(na) * Math.sqrt(nb));

      const baseHash = computeHopf2IParityHash(packed);
      const tampered = { ...packed, idx1: packed.idx1.slice() };
      tampered.idx1[0] ^= 0x01;
      const tamperCaught = computeHopf2IParityHash(tampered) !== baseHash;

      setHopf2IBench({
        ...perf,
        cosineVsFloat64,
        parityHashPrefix: baseHash.slice(0, 16),
        tamperCaught,
      });
    } catch (err) {
      setHopf2IError(err instanceof Error ? err.message : String(err));
    } finally {
      setHopf2IRunning(false);
    }
  };

  const handleRunWeightCodeBakeoff = () => {
    setBakeoffRunning(true);
    try {
      setBakeoffRows(runGeometricWeightCodeBakeoff(32, 128));
    } finally {
      setBakeoffRunning(false);
    }
  };

  const handleVerifyCanonicalUord = () => {
    setUordError(null);
    try {
      const bytes = encodeUordPacket({
        vocabSize: 32000,
        topK: 3,
        flags: 0,
        tokens: [
          {
            tokenId: 42,
            candidates: [
              { id: 100, q88LogProb: floatLogProbToQ88(-0.25) },
              { id: 200, q88LogProb: floatLogProbToQ88(-1.5) },
              { id: 300, q88LogProb: floatLogProbToQ88(-4.125) },
            ],
          },
          {
            tokenId: 999,
            candidates: [
              { id: 5, q88LogProb: floatLogProbToQ88(-0.125) },
              { id: 77, q88LogProb: floatLogProbToQ88(-2.75) },
              { id: 1234, q88LogProb: floatLogProbToQ88(-6.5) },
            ],
          },
        ],
      });
      const packet = decodeUordPacket(bytes);
      const tampered = bytes.slice();
      tampered[26] ^= 0x01;
      let tamperCaught = false;
      try {
        decodeUordPacket(tampered);
      } catch {
        tamperCaught = true;
      }
      setUordInspection({
        sourceLabel: 'canonical-fixture-v1.uord',
        kind: 'packet',
        packet,
        tamperCaught,
      });
    } catch (err) {
      setUordError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleUordFileUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    setUordError(null);
    try {
      if (file.name.endsWith('.json')) {
        const text = await file.text();
        const manifest = parseUordShardManifest(text);
        setUordInspection({ sourceLabel: file.name, kind: 'manifest', manifest });
      } else {
        const bytes = new Uint8Array(await file.arrayBuffer());
        const packet = decodeUordPacket(bytes);
        setUordInspection({ sourceLabel: file.name, kind: 'packet', packet });
      }
    } catch (err) {
      setUordError(err instanceof Error ? err.message : String(err));
    } finally {
      if (uordFileRef.current) uordFileRef.current.value = '';
    }
  };

  const toggleCompareCheckpoint = (id: string) => {
    setCompareIds((prev) => {
      if (prev.includes(id)) return prev.filter((item) => item !== id);
      if (prev.length >= 2) return [prev[1], id];
      return [...prev, id];
    });
  };

  const comparedCheckpoints = compareIds
    .map((id) => loadedCheckpoints.find((c) => c.id === id))
    .filter((c): c is LoadedCheckpointRecord => Boolean(c));

  const ingestJsonText = (rawText: string, sourceLabel: string) => {
    const result = parseEvalReceiptsJson(rawText);
    if (!result.ok) {
      setValidationErrors(result.errors);
      setImportNotice(null);
      return false;
    }
    setValidationErrors([]);
    const merged = mergeEvalReceipts(receipts, result.receipts);
    setReceipts(merged);
    saveStoredEvalReceipts(merged);
    setImportNotice(
      `Imported ${result.receipts.length} verified JSON receipt${result.receipts.length === 1 ? '' : 's'} from ${sourceLabel}.`
    );
    return true;
  };

  const handleFileUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const allErrors: string[] = [];
    let current = receipts;
    let addedCount = 0;

    for (const file of Array.from(files)) {
      const text = await file.text();
      const res = parseEvalReceiptsJson(text);
      if (!res.ok) {
        allErrors.push(...res.errors.map((e) => `${file.name}: ${e}`));
      } else {
        current = mergeEvalReceipts(current, res.receipts);
        addedCount += res.receipts.length;
      }
    }

    if (addedCount > 0) {
      setReceipts(current);
      saveStoredEvalReceipts(current);
      setImportNotice(`Imported ${addedCount} receipt${addedCount === 1 ? '' : 's'}.`);
    }
    setValidationErrors(allErrors);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleDeleteReceipt = (receiptId: string) => {
    const next = receipts.filter((r) => r.receiptId !== receiptId);
    setReceipts(next);
    saveStoredEvalReceipts(next);
  };

  const handleClearAll = () => {
    setReceipts([]);
    saveStoredEvalReceipts([]);
    setImportNotice(null);
    setValidationErrors([]);
    setConfirmClearAll(false);
  };
  const [moreMenuOpen, setMoreMenuOpen] = useState(false);

  useEffect(() => {
    if (!pasteOpen) return;
    const id = window.requestAnimationFrame(() => pasteInputRef.current?.focus());
    return () => window.cancelAnimationFrame(id);
  }, [pasteOpen]);

  useEffect(() => {
    if (!moreMenuOpen) {
      setConfirmClearAll(false);
      return;
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setMoreMenuOpen(false);
        setConfirmClearAll(false);
      }
    };
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (moreMenuRef.current && !moreMenuRef.current.contains(target)) {
        setMoreMenuOpen(false);
        setConfirmClearAll(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    document.addEventListener('pointerdown', onPointerDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('pointerdown', onPointerDown);
    };
  }, [moreMenuOpen]);

  const handleDownloadSchema = () => {
    const blob = new Blob([buildEvalReceiptSchemaExample()], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'uor-eval-receipt-v1.template.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopySchema = async () => {
    try {
      await navigator.clipboard.writeText(buildEvalReceiptSchemaExample());
      setCopiedSchema(true);
      setTimeout(() => setCopiedSchema(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <div
      data-testid="scoreboard-view"
      className="flex h-full min-h-0 flex-1 flex-col overflow-y-auto bg-[var(--studio-bg-stage)] px-5 py-6 text-[var(--studio-text-primary)] backdrop-blur-xl md:px-8"
    >
      <div className="mx-auto flex w-full max-w-[1440px] flex-1 flex-col">
      {/* Header */}
      <div className="mb-5 flex flex-wrap items-end justify-between gap-4 border-b border-[var(--studio-border-hairline)] pb-4">
        <div>
          <div className="flex flex-wrap items-baseline gap-2.5">
            <h1 className="text-base font-semibold tracking-tight text-[var(--studio-text-primary)]">Scoreboard</h1>
            <span className="font-mono text-[11px] text-[var(--studio-accent-ink)]">
              {EVAL_RECEIPT_SCHEMA_VERSION}
            </span>
          </div>
          <p className="mt-0.5 text-xs text-[var(--studio-text-muted)]">
            Verified JSON eval receipts comparing R4 val BPB against KN5, matched-transformer baselines, and ablations.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1">
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            multiple
            className="hidden"
            onChange={(e) => handleFileUpload(e.target.files)}
          />
          {onTriggerLoadCheckpoint && (
            <button
              type="button"
              onClick={onTriggerLoadCheckpoint}
              className="flex items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-2.5 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-all hover:bg-[var(--studio-bg-active)] active:scale-[0.98] cursor-pointer"
            >
              <Cpu className="h-3.5 w-3.5 text-[var(--studio-accent-ink)]" />
              Load .uor-lut
            </button>
          )}
          <button
            type="button"
            data-testid="scoreboard-upload-btn"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-all hover:bg-[var(--studio-bg-hover)] active:scale-[0.98] cursor-pointer"
          >
            <Upload className="h-3.5 w-3.5" />
            Load Receipt
          </button>
          <div ref={moreMenuRef} className="relative">
            <button
              type="button"
              data-testid="scoreboard-more-menu-btn"
              aria-expanded={moreMenuOpen}
              aria-label="More scoreboard actions"
              onClick={() => setMoreMenuOpen((v) => !v)}
              className="flex h-7 w-7 items-center justify-center rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-active)] hover:text-[var(--studio-text-primary)] cursor-pointer"
            >
              <MoreHorizontal className="h-3.5 w-3.5" />
            </button>
            {moreMenuOpen && (
              <div className="studio-popover-in studio-glass-modal absolute top-full right-0 z-30 mt-1.5 w-48 overflow-hidden rounded-xl p-1 text-xs">
                <button
                  type="button"
                  data-testid="scoreboard-paste-toggle"
                  onClick={() => {
                    setPasteOpen((v) => !v);
                    setMoreMenuOpen(false);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                >
                  <FileJson className="h-3.5 w-3.5 text-[var(--studio-accent-ink)]" />
                  <span>{pasteOpen ? 'Hide Paste JSON' : 'Paste Receipt JSON'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    void handleCopySchema();
                    setMoreMenuOpen(false);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                >
                  <ClipboardCopy className="h-3.5 w-3.5 text-[var(--studio-text-muted)]" />
                  <span>{copiedSchema ? 'Copied Schema' : 'Copy JSON Schema'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    handleDownloadSchema();
                    setMoreMenuOpen(false);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5 text-[var(--studio-text-muted)]" />
                  <span>Download Template</span>
                </button>
                {receipts.length > 0 && (
                  <button
                    type="button"
                    data-testid="scoreboard-clear-receipts-btn"
                    onClick={() => {
                      if (!confirmClearAll) {
                        setConfirmClearAll(true);
                        return;
                      }
                      handleClearAll();
                      setMoreMenuOpen(false);
                    }}
                    className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left transition-colors cursor-pointer ${
                      confirmClearAll
                        ? 'bg-[var(--studio-danger-soft)] font-semibold text-[var(--studio-danger-text)]'
                        : 'text-[var(--studio-danger-text)] hover:bg-[var(--studio-danger-soft)]'
                    }`}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    <span>{confirmClearAll ? 'Confirm Clear All?' : 'Clear Saved Receipts'}</span>
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Paste JSON Drawer (anchored directly below header for immediate visibility) */}
      {pasteOpen && (
        <div
          data-testid="scoreboard-paste-drawer"
          className="studio-popover-in studio-glass-card mb-5 rounded-2xl p-4"
        >
          <div className="mb-2 flex items-center justify-between">
            <span className="font-mono text-[11px] text-[var(--studio-text-muted)]">
              Paste a {EVAL_RECEIPT_SCHEMA_VERSION} JSON object or array
            </span>
            <button
              type="button"
              onClick={() => setPasteOpen(false)}
              className="text-[11px] text-[var(--studio-text-muted)] transition-colors hover:text-[var(--studio-text-primary)] cursor-pointer"
            >
              Close
            </button>
          </div>
          <textarea
            ref={pasteInputRef}
            data-testid="scoreboard-paste-input"
            value={pasteText}
            onChange={(e) => setPasteText(e.target.value)}
            rows={7}
            placeholder='{"schemaVersion": "uor-eval-receipt/v1", ...}'
            className="w-full rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] p-3 font-mono text-[11px] text-[var(--studio-text-primary)] placeholder-[var(--studio-text-subtle)] focus:border-[var(--studio-accent)] focus:outline-none"
          />
          <div className="mt-2.5 flex justify-end gap-2">
            <button
              type="button"
              data-testid="scoreboard-paste-submit"
              onClick={() => {
                if (ingestJsonText(pasteText, 'pasted JSON')) {
                  setPasteText('');
                  setPasteOpen(false);
                }
              }}
              className="rounded-lg bg-[var(--studio-accent)] px-3 py-1.5 text-xs font-medium text-white hover:brightness-110 cursor-pointer"
            >
              Validate &amp; Add
            </button>
          </div>
        </div>
      )}

      {/* Notices / Errors */}
      {importNotice && (
        <div className="mb-4 flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-[var(--studio-success-soft)] px-3 py-2 text-xs text-[var(--studio-success-text)]">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{importNotice}</span>
        </div>
      )}

      {validationErrors.length > 0 && (
        <div
          data-testid="scoreboard-validation-errors"
          className="mb-4 rounded-lg border border-rose-500/30 bg-[var(--studio-danger-soft)] p-3 text-xs text-[var(--studio-danger-text)]"
        >
          <div className="mb-1.5 flex items-center gap-1.5 font-medium">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            Receipt rejected by schema validator
          </div>
          <ul className="list-disc space-y-0.5 pl-5 font-mono text-[11px]">
            {validationErrors.map((err, i) => (
              <li key={i}>{err}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Verified UOR-R4 V11 Research Ledger */}
      <section
        data-testid="v11-research-ledger"
        className="studio-glass-card mb-5 rounded-2xl p-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => setLedgerExpanded((v) => !v)}
            className="flex items-center gap-2 text-left text-xs font-semibold text-[var(--studio-text-primary)] transition-colors hover:text-[var(--studio-accent-ink)] cursor-pointer"
          >
            {ledgerExpanded ? (
              <ChevronDown className="h-3.5 w-3.5 text-[var(--studio-accent-ink)]" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-[var(--studio-accent-ink)]" />
            )}
            <TrendingDown className="h-3.5 w-3.5 text-[var(--studio-success-text)]" />
            <span>Verified UOR-R4 V11 Research Ledger (PRs #15–#19)</span>
          </button>
          <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
            <span className="rounded-full border border-emerald-500/30 bg-[var(--studio-success-soft)] px-2 py-0.5 text-[var(--studio-success-text)]">
              Zero Softmax / Exp / Sigmoid
            </span>
            <span className="rounded-full border border-[var(--studio-accent)]/30 bg-[var(--studio-accent-soft)] px-2 py-0.5 text-[var(--studio-accent-ink)]">
              Bit-Exact GPU == CPU == Disk
            </span>
            <span className="rounded-full border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-2 py-0.5 text-[var(--studio-text-secondary)]">
              Clifford Store OFF
            </span>
            <span className="rounded-full border border-purple-500/30 bg-purple-500/12 px-2 py-0.5 text-purple-400">
              1,200/1,200 Fwd Determinism
            </span>
          </div>
        </div>

        {ledgerExpanded && (
          <div className="mt-4 space-y-4">
            {/* Prose 2k NLL Monotonic Descent SVG Chart */}
            <div className="rounded-xl border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] p-3">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="font-medium text-[var(--studio-text-primary)]">
                  Prose 2k Val NLL Progression (zero added parameters vs baseline)
                </span>
                <span className="font-mono text-[var(--studio-success-text)]">
                  2.8967 → 2.7931 (−0.1036 NLL)
                </span>
              </div>
              {(() => {
                const w = 720;
                const h = 126;
                const padL = 68;
                const padR = 46;
                const padT = 22;
                const padB = 26;
                const gridLeft = 48;
                const gridRight = w - 16;
                const minY = 2.73;
                const maxY = 2.91;
                const pts = V11_RESEARCH_MILESTONES.map((row, idx) => {
                  const x =
                    padL +
                    (idx / Math.max(1, V11_RESEARCH_MILESTONES.length - 1)) * (w - padL - padR);
                  const y =
                    padT + ((maxY - row.proseNll) / (maxY - minY)) * (h - padT - padB);
                  return { ...row, x, y };
                });
                const poly = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
                return (
                  <svg
                    viewBox={`0 0 ${w} ${h}`}
                    className="h-28 w-full overflow-visible"
                    role="img"
                    aria-label="Prose Val NLL progression from 2.8967 down to 2.7498"
                  >
                    {[2.9, 2.85, 2.8, 2.75].map((tick) => {
                      const ty = padT + ((maxY - tick) / (maxY - minY)) * (h - padT - padB);
                      return (
                        <g key={tick}>
                          <line
                            x1={gridLeft}
                            x2={gridRight}
                            y1={ty}
                            y2={ty}
                            stroke="var(--studio-border-hairline)"
                            strokeDasharray="3 3"
                          />
                          <text
                            x={gridLeft - 6}
                            y={ty + 3}
                            textAnchor="end"
                            fill="var(--studio-text-subtle)"
                            fontSize="9"
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {tick.toFixed(2)}
                          </text>
                        </g>
                      );
                    })}
                    <polyline
                      fill="none"
                      stroke="#0EA5E9"
                      strokeWidth="2.2"
                      strokeLinejoin="round"
                      strokeLinecap="round"
                      points={poly}
                    />
                    {pts.map((p) => (
                      <g key={p.id}>
                        <circle
                          cx={p.x}
                          cy={p.y}
                          r={p.highlight ? 4.5 : 3.5}
                          fill={p.highlight ? '#10B981' : '#0EA5E9'}
                          stroke="var(--studio-bg-surface)"
                          strokeWidth="1.5"
                        />
                        <text
                          x={p.x}
                          y={p.y - 8}
                          textAnchor="middle"
                          fill={p.highlight ? 'var(--studio-success-text)' : 'var(--studio-text-primary)'}
                          fontSize="9.5"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {p.proseNll.toFixed(4)}
                        </text>
                        <text
                          x={p.x}
                          y={h - 6}
                          textAnchor="middle"
                          fill="var(--studio-text-muted)"
                          fontSize="9.5"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {p.label.split(' ')[0]}
                        </text>
                      </g>
                    ))}
                  </svg>
                );
              })()}
            </div>

            {/* Verified Milestone Table */}
            <div className="mb-1.5 font-mono text-[10.5px] text-[var(--studio-text-muted)] md:hidden">
              Swipe horizontally to view all columns →
            </div>
            <div className="overflow-x-auto rounded-xl border border-[var(--studio-border-hairline)]">
              <table className="w-full min-w-[680px] border-collapse text-left text-[11.5px]">
                <thead className="bg-[var(--studio-bg-hover)] text-[10.5px] uppercase tracking-wider text-[var(--studio-text-muted)]">
                  <tr>
                    <th className="px-3 py-2 font-medium">Track</th>
                    <th className="px-3 py-2 font-medium">Single Variable</th>
                    <th className="px-3 py-2 font-mono font-medium">Prose 2k NLL</th>
                    <th className="px-3 py-2 font-medium">Pure Neural Recall (M−alt, Store OFF)</th>
                    <th className="px-3 py-2 font-mono font-medium">Gate (fact/fill)</th>
                    <th className="px-3 py-2 font-mono font-medium">Recall Fuses</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--studio-border-hairline)]">
                  {V11_RESEARCH_MILESTONES.map((row) => (
                    <tr
                      key={row.id}
                      className={row.highlight ? 'bg-[var(--studio-success-soft)]' : 'hover:bg-[var(--studio-bg-hover)]'}
                    >
                      <td className="px-3 py-2 font-mono font-semibold whitespace-nowrap text-[var(--studio-text-primary)]">
                        {row.label}
                      </td>
                      <td className="px-3 py-2 text-[var(--studio-text-secondary)]">{row.mechanism}</td>
                      <td className="px-3 py-2 font-mono tabular-nums text-[var(--studio-accent-ink)]">
                        {row.proseNll.toFixed(4)}
                      </td>
                      <td className="px-3 py-2 font-mono text-[11px] text-[var(--studio-text-primary)]">
                        {row.recallSummary}
                      </td>
                      <td className="px-3 py-2 font-mono whitespace-nowrap text-[var(--studio-text-muted)]">
                        {row.gateSummary}
                      </td>
                      <td className="px-3 py-2 font-mono whitespace-nowrap text-[var(--studio-success-text)]">
                        {row.fuses}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {/* Stage 2B Hopf 2I (Z[phi]) WASM SIMD128 Kernel & WO-04 Parity */}
      <section
        data-testid="hopf2i-wasm-benchmark-card"
        className="studio-glass-card mb-5 space-y-3 rounded-2xl p-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[var(--studio-accent-ink)]" />
              <span className="text-xs font-semibold text-[var(--studio-text-primary)]">
                Hopf 2I (Z[φ]) WASM SIMD128 Kernel &amp; WO-04 Parity
              </span>
            </div>
            <p className="mt-0.5 text-[11px] text-[var(--studio-text-muted)]">
              Add-only binary icosahedral (2I) golden-ratio weights evaluated via{' '}
              <code className="font-mono text-[var(--studio-accent-ink)]">i32x4.dot_i16x8_s</code>{' '}
              with single-per-group <code className="font-mono">i64</code> recombination.
            </p>
          </div>
          <button
            type="button"
            disabled={hopf2IRunning}
            onClick={handleRunHopf2IWasmBench}
            data-testid="run-hopf2i-wasm-bench"
            className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-3 py-1.5 text-xs font-medium text-[var(--studio-accent-text)] transition-all hover:brightness-110 disabled:opacity-50"
          >
            <Cpu className="h-3.5 w-3.5" />
            <span>{hopf2IRunning ? 'Running…' : 'Run Hopf 2I SIMD128 Bench'}</span>
          </button>
        </div>

        {hopf2IError && (
          <div className="rounded-lg border border-[var(--studio-danger-text)]/30 bg-[var(--studio-danger-soft)] px-3 py-2 text-xs text-[var(--studio-danger-text)]">
            {hopf2IError}
          </div>
        )}

        {hopf2IBench && (
          <div className="space-y-2">
            <div
              data-testid="hopf2i-wasm-bench-results"
              className="grid grid-cols-2 gap-2 font-mono text-[11px] tabular-nums sm:grid-cols-3 lg:grid-cols-6"
            >
              <div className="rounded-lg bg-[var(--studio-bg-hover)] px-3 py-2">
                <div className="text-[10px] text-[var(--studio-text-muted)]">
                  WASM SIMD128 ({hopf2IBench.rows}×{hopf2IBench.cols})
                </div>
                <div className="mt-0.5 font-semibold text-[var(--studio-success-text)]">
                  {hopf2IBench.wasmMs} ms
                </div>
              </div>
              <div className="rounded-lg bg-[var(--studio-bg-hover)] px-3 py-2">
                <div className="text-[10px] text-[var(--studio-text-muted)]">WebGPU WGSL I64</div>
                <div
                  className={`mt-0.5 font-semibold ${
                    hopf2IBench.webgpuAvailable && hopf2IBench.webgpuBitExact
                      ? 'text-[var(--studio-success-text)]'
                      : 'text-[var(--studio-text-secondary)]'
                  }`}
                >
                  {hopf2IBench.webgpuAvailable && hopf2IBench.webgpuMs !== null
                    ? `${hopf2IBench.webgpuMs} ms · ${hopf2IBench.webgpuBitExact ? 'BIT-EXACT' : 'ERR'}`
                    : 'WebGPU N/A · WASM'}
                </div>
              </div>
              <div className="rounded-lg bg-[var(--studio-bg-hover)] px-3 py-2">
                <div className="text-[10px] text-[var(--studio-text-muted)]">Scalar BigInt Ref</div>
                <div className="mt-0.5 font-semibold text-[var(--studio-text-primary)]">
                  {hopf2IBench.scalarBigIntMs} ms
                </div>
              </div>
              <div className="rounded-lg bg-[var(--studio-bg-hover)] px-3 py-2">
                <div className="text-[10px] text-[var(--studio-text-muted)]">WASM Speedup</div>
                <div className="mt-0.5 font-semibold text-[var(--studio-accent-ink)]">
                  {hopf2IBench.wasmSpeedup}× · {hopf2IBench.wasmBitExact ? 'BIT-EXACT' : 'MISMATCH'}
                </div>
              </div>
              <div className="rounded-lg bg-[var(--studio-bg-hover)] px-3 py-2">
                <div className="text-[10px] text-[var(--studio-text-muted)]">Cosine vs Float64</div>
                <div className="mt-0.5 font-semibold text-[var(--studio-text-primary)]">
                  {hopf2IBench.cosineVsFloat64.toFixed(6)}
                </div>
              </div>
              <div className="rounded-lg bg-[var(--studio-bg-hover)] px-3 py-2">
                <div className="text-[10px] text-[var(--studio-text-muted)]">
                  WO-04 ({hopf2IBench.parityHashPrefix}…)
                </div>
                <div
                  className={`mt-0.5 font-semibold ${
                    hopf2IBench.tamperCaught
                      ? 'text-[var(--studio-success-text)]'
                      : 'text-[var(--studio-danger-text)]'
                  }`}
                >
                  {hopf2IBench.tamperCaught ? 'TAMPER CAUGHT' : 'TAMPER MISSED'}
                </div>
              </div>
            </div>
            {hopf2IBench.webgpuAdapterLabel && (
              <div className="font-mono text-[10px] text-[var(--studio-text-muted)]">
                WebGPU Adapter: {hopf2IBench.webgpuAdapterLabel}
                {hopf2IBench.webgpuSpeedupVsScalar !== null
                  ? ` · ${hopf2IBench.webgpuSpeedupVsScalar}× vs Scalar`
                  : ''}
                {hopf2IBench.webgpuError ? ` · Error: ${hopf2IBench.webgpuError}` : ''}
              </div>
            )}
          </div>
        )}
      </section>

      {/* Weight-Code Bake-Off (Hopf 2I vs E8 vs 2-Bit Ternary) + .uord Teacher Shard Inspector */}
      <div className="mb-5 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <section
          data-testid="weight-code-bakeoff-card"
          className="studio-glass-card space-y-3 rounded-2xl p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <TrendingDown className="h-4 w-4 text-[var(--studio-accent-ink)]" />
                <span className="text-xs font-semibold text-[var(--studio-text-primary)]">
                  Weight-Code Bake-Off (Hopf 2I vs E8 vs Ternary)
                </span>
              </div>
              <p className="mt-0.5 text-[11px] text-[var(--studio-text-muted)]">
                Live SQNR, bits/weight, and add-only Z[φ]/E8 parity on synthetic weights.
              </p>
            </div>
            <div className="flex items-center gap-1.5">
              {bakeoffRows && (
                <select
                  aria-label="Weight distribution"
                  value={bakeoffDist}
                  onChange={(e) => setBakeoffDist(e.target.value as 'heavy-tailed-t4' | 'gaussian')}
                  className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-2 py-1 font-mono text-[11px] text-[var(--studio-text-primary)]"
                >
                  <option value="heavy-tailed-t4">heavy-tailed t4</option>
                  <option value="gaussian">gaussian</option>
                </select>
              )}
              <button
                type="button"
                disabled={bakeoffRunning}
                onClick={handleRunWeightCodeBakeoff}
                data-testid="run-weight-code-bakeoff"
                className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-2.5 py-1.5 text-xs font-medium text-[var(--studio-accent-text)] transition-all hover:brightness-110 disabled:opacity-50"
              >
                <span>{bakeoffRunning ? 'Running…' : 'Run Weight-Code Bake-Off'}</span>
              </button>
            </div>
          </div>

          {bakeoffRows && (
            <div
              data-testid="weight-code-bakeoff-results"
              className="overflow-x-auto rounded-xl border border-[var(--studio-border-hairline)]"
            >
              <table className="w-full border-collapse text-left font-mono text-[11px]">
                <thead className="bg-[var(--studio-bg-hover)] text-[10px] uppercase tracking-wider text-[var(--studio-text-muted)]">
                  <tr>
                    <th className="px-2.5 py-1.5">Scheme</th>
                    <th className="px-2.5 py-1.5">BPW</th>
                    <th className="px-2.5 py-1.5">SQNR</th>
                    <th className="px-2.5 py-1.5">Cosine</th>
                    <th className="px-2.5 py-1.5">Add/Sub</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--studio-border-hairline)] tabular-nums">
                  {bakeoffRows
                    .filter((r) => r.distribution === bakeoffDist)
                    .map((row) => (
                      <tr key={`${row.scheme}-${row.distribution}`} className="hover:bg-[var(--studio-bg-hover)]">
                        <td className="px-2.5 py-1.5 text-[var(--studio-text-primary)]">{row.scheme}</td>
                        <td className="px-2.5 py-1.5 text-[var(--studio-accent-ink)]">
                          {row.bitsPerWeight.toFixed(2)}
                        </td>
                        <td className="px-2.5 py-1.5 text-[var(--studio-success-text)]">
                          {row.sqnrDb.toFixed(1)} dB
                        </td>
                        <td className="px-2.5 py-1.5 text-[var(--studio-text-primary)]">
                          {row.matvecCosine.toFixed(5)}
                        </td>
                        <td className="px-2.5 py-1.5 text-[var(--studio-text-muted)]">
                          {row.avgAddSubPerWeight.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section
          data-testid="uord-inspector-card"
          className="studio-glass-card space-y-3 rounded-2xl p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-[var(--studio-accent-ink)]" />
                <span className="text-xs font-semibold text-[var(--studio-text-primary)]">
                  Teacher Shard Inspector (.uord / manifest)
                </span>
              </div>
              <p className="mt-0.5 text-[11px] text-[var(--studio-text-muted)]">
                SHA-256 verification and Q8.8 top-K teacher logprobs decoder for Lane 2 shards.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <input
                ref={uordFileRef}
                type="file"
                accept=".uord,.json"
                onChange={(e) => handleUordFileUpload(e.target.files)}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => uordFileRef.current?.click()}
                className="flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-2.5 py-1.5 text-xs text-[var(--studio-text-primary)] hover:border-[var(--studio-accent-border)]"
              >
                <Upload className="h-3 w-3 text-[var(--studio-accent-ink)]" />
                <span>Load .uord</span>
              </button>
              <button
                type="button"
                onClick={handleVerifyCanonicalUord}
                data-testid="run-uord-fixture-check"
                className="flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-2.5 py-1.5 text-xs font-medium text-[var(--studio-accent-text)] transition-all hover:brightness-110"
              >
                <span>Verify Canonical .uord + Tamper</span>
              </button>
            </div>
          </div>

          {uordError && (
            <div className="rounded-lg border border-[var(--studio-danger-text)]/30 bg-[var(--studio-danger-soft)] px-3 py-2 text-xs text-[var(--studio-danger-text)]">
              {uordError}
            </div>
          )}

          {uordInspection && (
            <div data-testid="uord-inspector-results" className="space-y-2 font-mono text-[11px]">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-[var(--studio-bg-hover)] px-3 py-2">
                <span className="truncate text-[var(--studio-text-primary)]">{uordInspection.sourceLabel}</span>
                {uordInspection.tamperCaught !== undefined && (
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                      uordInspection.tamperCaught
                        ? 'bg-[var(--studio-success-soft)] text-[var(--studio-success-text)]'
                        : 'bg-[var(--studio-danger-soft)] text-[var(--studio-danger-text)]'
                    }`}
                  >
                    {uordInspection.tamperCaught ? 'TAMPER CAUGHT' : 'TAMPER MISSED'}
                  </span>
                )}
              </div>

              {uordInspection.kind === 'packet' && uordInspection.packet && (
                <>
                  <div className="flex flex-wrap gap-x-3 gap-y-1 text-[10.5px] text-[var(--studio-text-secondary)]">
                    <span>v{uordInspection.packet.version}</span>
                    <span>tokens={uordInspection.packet.numTokens}</span>
                    <span>topK={uordInspection.packet.topK}</span>
                    <span>vocab={uordInspection.packet.vocabSize.toLocaleString()}</span>
                    <span className="text-[var(--studio-success-text)]">
                      sha256={uordInspection.packet.sha256Hex.slice(0, 16)}…
                    </span>
                  </div>
                  <div className="overflow-x-auto rounded-lg border border-[var(--studio-border-hairline)]">
                    <table className="w-full border-collapse text-left text-[10.5px]">
                      <thead className="bg-[var(--studio-bg-hover)] text-[10px] uppercase text-[var(--studio-text-muted)]">
                        <tr>
                          <th className="px-2.5 py-1">Token ID</th>
                          <th className="px-2.5 py-1">Top-K Candidates (id : Q8.8 logProb)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--studio-border-hairline)] tabular-nums">
                        {uordInspection.packet.tokens.slice(0, 4).map((tok, i) => (
                          <tr key={`${tok.tokenId}-${i}`}>
                            <td className="px-2.5 py-1 text-[var(--studio-accent-ink)]">#{tok.tokenId}</td>
                            <td className="px-2.5 py-1 text-[var(--studio-text-primary)]">
                              {tok.candidates
                                .map((c) => `${c.id}: ${q88ToFloatLogProb(c.q88LogProb).toFixed(3)}`)
                                .join(' · ')}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}

              {uordInspection.kind === 'manifest' && uordInspection.manifest && (
                <div className="flex flex-wrap gap-x-3 gap-y-1 rounded-lg bg-[var(--studio-bg-hover)] px-3 py-2 text-[10.5px] text-[var(--studio-text-secondary)]">
                  <span>{uordInspection.manifest.format}</span>
                  <span>shards={uordInspection.manifest.shardCount}</span>
                  <span>tokens={uordInspection.manifest.totalTokens}</span>
                  <span>topK={uordInspection.manifest.topK}</span>
                  <span className="text-[var(--studio-success-text)]">
                    sha256={uordInspection.manifest.manifestSha256.slice(0, 16)}…
                  </span>
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      {/* Session Loaded .uor-lut Checkpoints & Side-by-Side Compare */}
      {loadedCheckpoints.length > 0 && (
        <section className="studio-glass-card mb-5 space-y-3 rounded-2xl p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[var(--studio-accent-ink)]" />
              <span className="text-xs font-semibold text-[var(--studio-text-primary)]">
                Session Checkpoints ({loadedCheckpoints.length})
              </span>
              <span className="text-[11px] text-[var(--studio-text-muted)]">
                Select any two to compare side-by-side or activate for live chat
              </span>
            </div>
            {compareIds.length > 0 && (
              <button
                type="button"
                onClick={() => setCompareIds([])}
                className="text-[11px] text-[var(--studio-text-muted)] transition-colors hover:text-[var(--studio-text-primary)] cursor-pointer"
              >
                Clear compare
              </button>
            )}
          </div>

          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {loadedCheckpoints.map((ckpt) => {
              const isActive = ckpt.id === activeCheckpointId;
              const isCompared = compareIds.includes(ckpt.id);
              return (
                <div
                  key={ckpt.id}
                  className={`flex flex-col justify-between gap-2 rounded-xl border p-3 transition-all ${
                    isActive
                      ? 'border-[var(--studio-accent)]/40 bg-[var(--studio-accent-soft)]'
                      : 'border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] hover:border-[var(--studio-border)]'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-xs font-medium text-[var(--studio-text-primary)]">
                        {ckpt.filename}
                      </span>
                      <span className="shrink-0 font-mono text-[10px] text-[var(--studio-accent-ink)]">
                        v{ckpt.version}
                      </span>
                    </div>
                    <div className="mt-1 truncate text-[11px] text-[var(--studio-text-muted)]">
                      {ckpt.archSummary}
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-x-2.5 gap-y-0.5 font-mono text-[10.5px] tabular-nums text-[var(--studio-text-subtle)]">
                      <span>{fmtBytesShort(ckpt.fileBytes)}</span>
                      {ckpt.trainSteps !== null && <span>{ckpt.trainSteps.toLocaleString()} steps</span>}
                      {ckpt.valBpb !== null && (
                        <span className="text-[var(--studio-success-text)]">val {ckpt.valBpb.toFixed(4)}</span>
                      )}
                      <span>{ckpt.loadedAt}</span>
                    </div>
                  </div>
                  <div className="flex items-center justify-between gap-2 pt-1">
                    {onActivateCheckpoint && (
                      <button
                        type="button"
                        onClick={() => onActivateCheckpoint(ckpt)}
                        className={`rounded-lg px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                          isActive
                            ? 'bg-[var(--studio-success-soft)] text-[var(--studio-success-text)]'
                            : 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)] hover:brightness-110'
                        }`}
                      >
                        {isActive ? 'Active in Chat' : 'Use in Chat'}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => toggleCompareCheckpoint(ckpt.id)}
                      className={`flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] transition-colors cursor-pointer ${
                        isCompared
                          ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-ink)]'
                          : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-active)] hover:text-[var(--studio-text-primary)]'
                      }`}
                    >
                      <ArrowLeftRight className="h-3 w-3" />
                      <span>{isCompared ? 'Comparing' : 'Compare'}</span>
                    </button>
                  </div>
                </div>
              );
            })}
          </div>

          {comparedCheckpoints.length === 2 && (
            <div className="overflow-x-auto rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-surface)]">
              <table className="w-full text-left font-mono text-[11px] tabular-nums">
                <thead>
                  <tr className="border-b border-[var(--studio-border-hairline)] text-[var(--studio-text-muted)]">
                    <th className="px-3 py-2 font-medium">Metric</th>
                    <th className="px-3 py-2 font-medium text-[var(--studio-text-primary)]">{comparedCheckpoints[0].filename}</th>
                    <th className="px-3 py-2 font-medium text-[var(--studio-text-primary)]">{comparedCheckpoints[1].filename}</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--studio-border-hairline)] text-[var(--studio-text-secondary)]">
                  <tr>
                    <td className="px-3 py-1.5 text-[var(--studio-text-muted)]">Format / Engine</td>
                    <td className="px-3 py-1.5">
                      UORL v{comparedCheckpoints[0].version}
                      {comparedCheckpoints[0].wasmSimd ? ' · WASM SIMD128' : ' · Exact Integer'}
                    </td>
                    <td className="px-3 py-1.5">
                      UORL v{comparedCheckpoints[1].version}
                      {comparedCheckpoints[1].wasmSimd ? ' · WASM SIMD128' : ' · Exact Integer'}
                    </td>
                  </tr>
                  <tr>
                    <td className="px-3 py-1.5 text-[var(--studio-text-muted)]">Architecture</td>
                    <td className="px-3 py-1.5">{comparedCheckpoints[0].archSummary}</td>
                    <td className="px-3 py-1.5">{comparedCheckpoints[1].archSummary}</td>
                  </tr>
                  <tr>
                    <td className="px-3 py-1.5 text-[var(--studio-text-muted)]">Binary Size</td>
                    <td className="px-3 py-1.5">{fmtBytesShort(comparedCheckpoints[0].fileBytes)}</td>
                    <td className="px-3 py-1.5">{fmtBytesShort(comparedCheckpoints[1].fileBytes)}</td>
                  </tr>
                  <tr>
                    <td className="px-3 py-1.5 text-[var(--studio-text-muted)]">Steps / Val BPB</td>
                    <td className="px-3 py-1.5">
                      {comparedCheckpoints[0].trainSteps ?? '—'} / {fmtNum(comparedCheckpoints[0].valBpb, 4)}
                    </td>
                    <td className="px-3 py-1.5">
                      {comparedCheckpoints[1].trainSteps ?? '—'} / {fmtNum(comparedCheckpoints[1].valBpb, 4)}
                    </td>
                  </tr>
                  <tr>
                    <td className="px-3 py-1.5 text-[var(--studio-text-muted)]">Parity Checksum</td>
                    <td className="px-3 py-1.5 text-[var(--studio-text-muted)]">
                      {comparedCheckpoints[0].parityChecksumHex ?? 'manifest-sha256'}
                    </td>
                    <td className="px-3 py-1.5 text-[var(--studio-text-muted)]">
                      {comparedCheckpoints[1].parityChecksumHex ?? 'manifest-sha256'}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Empty State vs Table */}
      {receipts.length === 0 ? (
        <div
          data-testid="scoreboard-empty-state"
          className="studio-glass-card flex flex-1 flex-col items-center justify-center rounded-2xl border-dashed px-6 py-16 text-center"
        >
          <ShieldCheck className="mb-3 h-7 w-7 text-[var(--studio-accent-ink)]" />
          <h2 className="text-sm font-medium text-[var(--studio-text-primary)]">No eval receipts loaded</h2>
          <p className="mt-1 max-w-md text-xs leading-relaxed text-[var(--studio-text-muted)]">
            Load or paste a{' '}
            <code className="font-mono text-[var(--studio-accent-ink)]">{EVAL_RECEIPT_SCHEMA_VERSION}</code> JSON
            receipt emitted by <code className="font-mono text-[var(--studio-text-primary)]">uor-r4-eval</code>.
          </p>
        </div>
      ) : (
        <>
          <div className="mb-1.5 font-mono text-[10.5px] text-[var(--studio-text-muted)] md:hidden">
            Swipe horizontally to view all columns →
          </div>
          <div className="studio-glass-card overflow-x-auto rounded-2xl">
          <table className="w-full min-w-[980px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] font-mono text-[10px] uppercase tracking-wider text-[var(--studio-text-muted)]">
                <th className="px-3 py-2.5">Model / Encoding</th>
                <th className="px-3 py-2.5">R4 Val BPB</th>
                <th className="px-3 py-2.5">KN5 BPB (Δ)</th>
                <th className="px-3 py-2.5">Matched Xformer (Δ)</th>
                <th className="px-3 py-2.5">Null Ablations (BPB)</th>
                <th className="px-3 py-2.5">Speed / True Bytes</th>
                <th className="px-3 py-2.5">WO-04 Contract</th>
                <th className="px-3 py-2.5">Provenance</th>
                <th className="px-2 py-2.5"></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--studio-border-hairline)]">
              {receipts.map((r) => {
                const beatsKn5 =
                  r.baselines.kn5Bpb !== null && r.metrics.valBpb < r.baselines.kn5Bpb;
                return (
                  <tr key={r.receiptId} className="hover:bg-[var(--studio-bg-hover)]">
                    <td className="px-3 py-3 align-top">
                      <div className="font-medium text-[var(--studio-text-primary)]">{r.modelLabel}</div>
                      <div className="mt-0.5 font-mono text-[10.5px] text-[var(--studio-text-muted)]">
                        {r.architecture} · {r.weightEncoding}
                      </div>
                      <div className="mt-1 flex items-center gap-1.5 font-mono text-[10.5px]">
                        <span
                          className={
                            r.trained ? 'text-[var(--studio-success-text)]' : 'text-[var(--studio-warning-text)]'
                          }
                        >
                          {r.trained ? 'Trained' : 'Untrained'}
                        </span>
                        <span className="text-[var(--studio-text-subtle)]">·</span>
                        <span
                          className={
                            r.status === 'verified'
                              ? 'text-[var(--studio-accent-ink)]'
                              : r.status === 'failed-gate'
                                ? 'text-[var(--studio-danger-text)]'
                                : 'text-[var(--studio-text-muted)]'
                          }
                        >
                          {r.status}
                        </span>
                      </div>
                    </td>

                    <td className="px-3 py-3 align-top font-mono">
                      <div className="text-sm font-semibold text-[var(--studio-text-primary)]">
                        {fmtNum(r.metrics.valBpb, 4)}
                      </div>
                      <div className="mt-0.5 text-[10.5px] text-[var(--studio-text-muted)]">
                        NLL {fmtNum(r.metrics.valNll, 4)}
                      </div>
                    </td>

                    <td className="px-3 py-3 align-top font-mono">
                      <div className="text-[var(--studio-text-secondary)]">{fmtNum(r.baselines.kn5Bpb, 4)}</div>
                      <div
                        className={`mt-0.5 text-[10.5px] ${
                          r.baselines.kn5Bpb === null
                            ? 'text-[var(--studio-text-subtle)]'
                            : beatsKn5
                              ? 'text-[var(--studio-success-text)]'
                              : 'text-[var(--studio-danger-text)]'
                        }`}
                      >
                        Δ {fmtDelta(r.metrics.valBpb, r.baselines.kn5Bpb)}
                      </div>
                    </td>

                    <td className="px-3 py-3 align-top font-mono">
                      <div className="text-[var(--studio-text-secondary)]">
                        {fmtNum(r.baselines.matchedTransformerBpb, 4)}
                      </div>
                      <div className="mt-0.5 text-[10.5px] text-[var(--studio-text-muted)]">
                        Δ {fmtDelta(r.metrics.valBpb, r.baselines.matchedTransformerBpb)}
                      </div>
                      {r.baselines.bigramBpb !== undefined && r.baselines.bigramBpb !== null && (
                        <div className="mt-0.5 text-[10px] text-[var(--studio-text-subtle)]">
                          Bigram {fmtNum(r.baselines.bigramBpb, 3)}
                        </div>
                      )}
                    </td>

                    <td className="px-3 py-3 align-top font-mono text-[10.5px] text-[var(--studio-text-muted)]">
                      <div>Shuffled: {fmtNum(r.nulls.shuffledRoutingBpb, 3)}</div>
                      <div>No-phase: {fmtNum(r.nulls.ablatedPhaseBpb, 3)}</div>
                      <div>Zero-Hopf: {fmtNum(r.nulls.zeroHopfBpb, 3)}</div>
                    </td>

                    <td className="px-3 py-3 align-top font-mono text-[10.5px]">
                      <div className="text-[var(--studio-text-secondary)]">
                        {r.metrics.tokensPerSec !== null && r.metrics.tokensPerSec !== undefined
                          ? `${r.metrics.tokensPerSec.toFixed(1)} tok/s`
                          : '—'}
                      </div>
                      <div className="mt-0.5 text-[var(--studio-text-muted)]">
                        {r.metrics.trueBytesCounted.toLocaleString()} B
                      </div>
                    </td>

                    <td className="px-3 py-3 align-top">
                      {r.metrics.contractTestPassed ? (
                        <span className="inline-flex items-center gap-1 font-mono text-[11px] text-[var(--studio-success-text)]">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          PASS
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 font-mono text-[11px] text-[var(--studio-danger-text)]">
                          <XCircle className="h-3.5 w-3.5" />
                          FAIL / N/A
                        </span>
                      )}
                    </td>

                    <td className="px-3 py-3 align-top font-mono text-[10px] text-[var(--studio-text-muted)]">
                      <div>git: {r.provenance.gitSha.slice(0, 10)}</div>
                      <div>ckpt: {r.provenance.checkpointSha256.slice(0, 12)}…</div>
                      <div>corpus: {r.provenance.corpusSha256.slice(0, 12)}…</div>
                      <div className="text-[var(--studio-text-subtle)]">
                        {r.provenance.hardware} ({r.provenance.threads}T)
                      </div>
                    </td>

                    <td className="px-2 py-3 align-top">
                      <button
                        type="button"
                        title="Remove receipt"
                        onClick={() => handleDeleteReceipt(r.receiptId)}
                        className="rounded p-1 text-[var(--studio-text-subtle)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-danger-text)] cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        </>
      )}
      </div>
    </div>
  );
}
