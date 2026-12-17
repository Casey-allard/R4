import { useRef, useState } from 'react';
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
    highlight: true,
  },
];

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
  };
  const [moreMenuOpen, setMoreMenuOpen] = useState(false);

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
      className="flex h-full min-h-0 flex-1 flex-col overflow-y-auto bg-[#040814]/88 px-5 py-6 text-[#E6E8EC] backdrop-blur-xl md:px-8"
    >
      <div className="mx-auto flex w-full max-w-[1440px] flex-1 flex-col">
      {/* Header */}
      <div className="mb-5 flex flex-wrap items-end justify-between gap-4 border-b border-white/[0.055] pb-4">
        <div>
          <div className="flex flex-wrap items-baseline gap-2.5">
            <h1 className="text-base font-semibold tracking-tight text-white">Scoreboard</h1>
            <span className="font-mono text-[11px] text-[#38BDF8]">
              {EVAL_RECEIPT_SCHEMA_VERSION}
            </span>
          </div>
          <p className="mt-0.5 text-xs text-[#788296]">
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
              className="flex items-center gap-1.5 rounded-lg border border-white/[0.09] bg-white/[0.04] px-2.5 py-1.5 text-xs font-medium text-[#D6E0F2] transition-all hover:border-white/[0.18] hover:bg-white/[0.08] hover:text-white active:scale-[0.98]"
            >
              <Cpu className="h-3.5 w-3.5 text-[#38BDF8]" />
              Load .uor-lut
            </button>
          )}
          <button
            type="button"
            data-testid="scoreboard-upload-btn"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 rounded-lg border border-white/[0.14] bg-white/[0.08] px-3 py-1.5 text-xs font-medium text-white transition-all hover:bg-white/[0.13] active:scale-[0.98]"
          >
            <Upload className="h-3.5 w-3.5" />
            Load Receipt
          </button>
          <div className="relative">
            <button
              type="button"
              data-testid="scoreboard-more-menu-btn"
              aria-expanded={moreMenuOpen}
              aria-label="More scoreboard actions"
              onClick={() => setMoreMenuOpen((v) => !v)}
              className="flex h-7 w-7 items-center justify-center rounded-lg border border-white/[0.09] bg-white/[0.04] text-[#A9B8D6] transition-colors hover:bg-white/[0.09] hover:text-white cursor-pointer"
            >
              <MoreHorizontal className="h-3.5 w-3.5" />
            </button>
            {moreMenuOpen && (
              <div className="studio-popover-in studio-glass-modal absolute top-full right-0 z-30 mt-1.5 w-44 overflow-hidden rounded-xl border border-white/[0.12] p-1 text-xs">
                <button
                  type="button"
                  data-testid="scoreboard-paste-toggle"
                  onClick={() => {
                    setPasteOpen((v) => !v);
                    setMoreMenuOpen(false);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[#D5E3FF] hover:bg-white/[0.08] hover:text-white cursor-pointer"
                >
                  <FileJson className="h-3.5 w-3.5" />
                  <span>{pasteOpen ? 'Hide Paste JSON' : 'Paste Receipt JSON'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    void handleCopySchema();
                    setMoreMenuOpen(false);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[#D5E3FF] hover:bg-white/[0.08] hover:text-white cursor-pointer"
                >
                  <ClipboardCopy className="h-3.5 w-3.5" />
                  <span>{copiedSchema ? 'Copied Schema' : 'Copy JSON Schema'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    handleDownloadSchema();
                    setMoreMenuOpen(false);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[#D5E3FF] hover:bg-white/[0.08] hover:text-white cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Download Template</span>
                </button>
                {receipts.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      handleClearAll();
                      setMoreMenuOpen(false);
                    }}
                    className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[#FCA5A5] hover:bg-rose-500/15 cursor-pointer"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    <span>Clear Saved Receipts</span>
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Verified UOR-R4 V11 Research Ledger */}
      <section
        data-testid="v11-research-ledger"
        className="mb-5 rounded-2xl border border-white/[0.08] bg-white/[0.025] p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.05)]"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => setLedgerExpanded((v) => !v)}
            className="flex items-center gap-2 text-left text-xs font-semibold text-white transition-colors hover:text-[#7DD3FC]"
          >
            {ledgerExpanded ? (
              <ChevronDown className="h-3.5 w-3.5 text-[#38BDF8]" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-[#38BDF8]" />
            )}
            <TrendingDown className="h-3.5 w-3.5 text-[#34D399]" />
            <span>Verified UOR-R4 V11 Research Ledger (PRs #15–#19)</span>
          </button>
          <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
            <span className="rounded-full border border-emerald-400/30 bg-emerald-400/12 px-2 py-0.5 text-[#6EE7B7]">
              Zero Softmax / Exp / Sigmoid
            </span>
            <span className="rounded-full border border-[#38BDF8]/30 bg-[#38BDF8]/12 px-2 py-0.5 text-[#7DD3FC]">
              Bit-Exact GPU == CPU == Disk
            </span>
            <span className="rounded-full border border-white/[0.12] bg-white/[0.05] px-2 py-0.5 text-[#C5D3EE]">
              Clifford Store OFF
            </span>
            <span className="rounded-full border border-purple-400/35 bg-purple-500/14 px-2 py-0.5 text-[#D8B4FE]">
              1,200/1,200 Fwd Determinism
            </span>
          </div>
        </div>

        {ledgerExpanded && (
          <div className="mt-4 space-y-4">
            {/* Prose 2k NLL Monotonic Descent SVG Chart */}
            <div className="rounded-xl border border-white/[0.06] bg-[#07090E]/80 p-3">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="font-medium text-[#D6DFEF]">
                  Prose 2k Val NLL Progression (zero added parameters vs baseline)
                </span>
                <span className="font-mono text-[#34D399]">
                  2.8967 → 2.7931 (−0.1036 NLL)
                </span>
              </div>
              {(() => {
                const w = 720;
                const h = 118;
                const padL = 42;
                const padR = 24;
                const padT = 18;
                const padB = 26;
                const minY = 2.78;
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
                    aria-label="Prose 2k Val NLL progression from 2.8967 down to 2.7931"
                  >
                    {[2.9, 2.85, 2.8].map((tick) => {
                      const ty = padT + ((maxY - tick) / (maxY - minY)) * (h - padT - padB);
                      return (
                        <g key={tick}>
                          <line
                            x1={padL}
                            x2={w - padR}
                            y1={ty}
                            y2={ty}
                            stroke="rgba(255,255,255,0.06)"
                            strokeDasharray="3 3"
                          />
                          <text
                            x={padL - 6}
                            y={ty + 3}
                            textAnchor="end"
                            fill="#64748B"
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
                      stroke="#38BDF8"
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
                          fill={p.highlight ? '#34D399' : '#38BDF8'}
                          stroke="#07090E"
                          strokeWidth="1.5"
                        />
                        <text
                          x={p.x}
                          y={p.y - 7}
                          textAnchor="middle"
                          fill={p.highlight ? '#6EE7B7' : '#E2E8F0'}
                          fontSize="9.5"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {p.proseNll.toFixed(4)}
                        </text>
                        <text
                          x={p.x}
                          y={h - 6}
                          textAnchor="middle"
                          fill="#8D98AE"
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
            <div className="mb-1.5 font-mono text-[10.5px] text-[#6F798E] md:hidden">
              Swipe horizontally to view all columns →
            </div>
            <div className="overflow-x-auto rounded-xl border border-white/[0.06]">
              <table className="w-full min-w-[680px] border-collapse text-left text-[11.5px]">
                <thead className="bg-white/[0.03] text-[10.5px] uppercase tracking-wider text-[#7D879B]">
                  <tr>
                    <th className="px-3 py-2 font-medium">Track</th>
                    <th className="px-3 py-2 font-medium">Single Variable</th>
                    <th className="px-3 py-2 font-mono font-medium">Prose 2k NLL</th>
                    <th className="px-3 py-2 font-medium">Pure Neural Recall (M−alt, Store OFF)</th>
                    <th className="px-3 py-2 font-mono font-medium">Gate (fact/fill)</th>
                    <th className="px-3 py-2 font-mono font-medium">Recall Fuses</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {V11_RESEARCH_MILESTONES.map((row) => (
                    <tr
                      key={row.id}
                      className={row.highlight ? 'bg-[#34D399]/[0.05]' : 'hover:bg-white/[0.02]'}
                    >
                      <td className="px-3 py-2 font-mono font-semibold whitespace-nowrap text-white">
                        {row.label}
                      </td>
                      <td className="px-3 py-2 text-[#B8C2D4]">{row.mechanism}</td>
                      <td className="px-3 py-2 font-mono tabular-nums text-[#7DD3FC]">
                        {row.proseNll.toFixed(4)}
                      </td>
                      <td className="px-3 py-2 font-mono text-[11px] text-[#E2E8F0]">
                        {row.recallSummary}
                      </td>
                      <td className="px-3 py-2 font-mono whitespace-nowrap text-[#A7B2C7]">
                        {row.gateSummary}
                      </td>
                      <td className="px-3 py-2 font-mono whitespace-nowrap text-[#6EE7B7]">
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

      {/* Session Loaded .uor-lut Checkpoints & Side-by-Side Compare */}
      {loadedCheckpoints.length > 0 && (
        <section className="mb-5 space-y-3 rounded-2xl border border-white/[0.07] bg-white/[0.025] p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[#38BDF8]" />
              <span className="text-xs font-semibold text-white">
                Session Checkpoints ({loadedCheckpoints.length})
              </span>
              <span className="text-[11px] text-[#7D879B]">
                Select any two to compare side-by-side or activate for live chat
              </span>
            </div>
            {compareIds.length > 0 && (
              <button
                type="button"
                onClick={() => setCompareIds([])}
                className="text-[11px] text-[#8A94A8] transition-colors hover:text-white"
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
                      ? 'border-[#38BDF8]/35 bg-[#38BDF8]/[0.06]'
                      : 'border-white/[0.06] bg-white/[0.02] hover:border-white/[0.12]'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-xs font-medium text-white">
                        {ckpt.filename}
                      </span>
                      <span className="shrink-0 font-mono text-[10px] text-[#38BDF8]">
                        v{ckpt.version}
                      </span>
                    </div>
                    <div className="mt-1 truncate text-[11px] text-[#8E98AE]">
                      {ckpt.archSummary}
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-x-2.5 gap-y-0.5 font-mono text-[10.5px] tabular-nums text-[#748096]">
                      <span>{fmtBytesShort(ckpt.fileBytes)}</span>
                      {ckpt.trainSteps !== null && <span>{ckpt.trainSteps.toLocaleString()} steps</span>}
                      {ckpt.valBpb !== null && (
                        <span className="text-[#34D399]">val {ckpt.valBpb.toFixed(4)}</span>
                      )}
                      <span>{ckpt.loadedAt}</span>
                    </div>
                  </div>
                  <div className="flex items-center justify-between gap-2 pt-1">
                    {onActivateCheckpoint && (
                      <button
                        type="button"
                        onClick={() => onActivateCheckpoint(ckpt)}
                        className={`rounded-lg px-2 py-1 text-[11px] font-medium transition-colors ${
                          isActive
                            ? 'bg-[#34D399]/15 text-[#34D399]'
                            : 'bg-white/[0.05] text-[#D0D8E8] hover:bg-white/[0.1] hover:text-white'
                        }`}
                      >
                        {isActive ? 'Active in Chat' : 'Use in Chat'}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => toggleCompareCheckpoint(ckpt.id)}
                      className={`flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] transition-colors ${
                        isCompared
                          ? 'bg-[#38BDF8]/18 text-[#93C5FD]'
                          : 'text-[#848E9F] hover:bg-white/[0.07] hover:text-white'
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
            <div className="overflow-x-auto rounded-xl border border-white/[0.07] bg-[#090B0F]/70">
              <table className="w-full text-left font-mono text-[11px] tabular-nums">
                <thead>
                  <tr className="border-b border-white/[0.06] text-[#7D879B]">
                    <th className="px-3 py-2 font-medium">Metric</th>
                    <th className="px-3 py-2 font-medium text-white">{comparedCheckpoints[0].filename}</th>
                    <th className="px-3 py-2 font-medium text-white">{comparedCheckpoints[1].filename}</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05] text-[#CBD4E6]">
                  <tr>
                    <td className="px-3 py-1.5 text-[#7D879B]">Format / Engine</td>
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
                    <td className="px-3 py-1.5 text-[#7D879B]">Architecture</td>
                    <td className="px-3 py-1.5">{comparedCheckpoints[0].archSummary}</td>
                    <td className="px-3 py-1.5">{comparedCheckpoints[1].archSummary}</td>
                  </tr>
                  <tr>
                    <td className="px-3 py-1.5 text-[#7D879B]">Binary Size</td>
                    <td className="px-3 py-1.5">{fmtBytesShort(comparedCheckpoints[0].fileBytes)}</td>
                    <td className="px-3 py-1.5">{fmtBytesShort(comparedCheckpoints[1].fileBytes)}</td>
                  </tr>
                  <tr>
                    <td className="px-3 py-1.5 text-[#7D879B]">Steps / Val BPB</td>
                    <td className="px-3 py-1.5">
                      {comparedCheckpoints[0].trainSteps ?? '—'} / {fmtNum(comparedCheckpoints[0].valBpb, 4)}
                    </td>
                    <td className="px-3 py-1.5">
                      {comparedCheckpoints[1].trainSteps ?? '—'} / {fmtNum(comparedCheckpoints[1].valBpb, 4)}
                    </td>
                  </tr>
                  <tr>
                    <td className="px-3 py-1.5 text-[#7D879B]">Parity Checksum</td>
                    <td className="px-3 py-1.5 text-[#8E98AE]">
                      {comparedCheckpoints[0].parityChecksumHex ?? 'manifest-sha256'}
                    </td>
                    <td className="px-3 py-1.5 text-[#8E98AE]">
                      {comparedCheckpoints[1].parityChecksumHex ?? 'manifest-sha256'}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Paste JSON Panel */}
      {pasteOpen && (
        <div className="studio-popover-in mb-4 rounded-2xl border border-white/[0.07] bg-white/[0.025] p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]">
          <div className="mb-2 flex items-center justify-between">
            <span className="font-mono text-[11px] text-[#8A94A8]">
              Paste a {EVAL_RECEIPT_SCHEMA_VERSION} JSON object or array
            </span>
            <button
              type="button"
              onClick={() => setPasteOpen(false)}
              className="text-[11px] text-[#788296] transition-colors hover:text-white"
            >
              Close
            </button>
          </div>
          <textarea
            data-testid="scoreboard-paste-input"
            value={pasteText}
            onChange={(e) => setPasteText(e.target.value)}
            rows={7}
            placeholder='{"schemaVersion": "uor-eval-receipt/v1", ...}'
            className="w-full rounded-xl border border-white/[0.08] bg-[#090B0F]/80 p-3 font-mono text-[11px] text-[#E6E8EC] focus:border-[#38BDF8]/50 focus:outline-none"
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
              className="rounded-lg bg-[#E6ECF8] px-3 py-1.5 text-xs font-medium text-[#090B0F] hover:bg-white"
            >
              Validate &amp; Add
            </button>
          </div>
        </div>
      )}

      {/* Notices / Errors */}
      {importNotice && (
        <div className="mb-4 flex items-center gap-2 rounded-lg border border-[#1A3D2E] bg-[#0D1E17] px-3 py-2 text-xs text-[#6EE7B7]">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{importNotice}</span>
        </div>
      )}

      {validationErrors.length > 0 && (
        <div
          data-testid="scoreboard-validation-errors"
          className="mb-4 rounded-lg border border-[#4D2228] bg-[#190F12] p-3 text-xs text-[#FCA5A5]"
        >
          <div className="mb-1.5 flex items-center gap-1.5 font-medium text-[#F87171]">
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

      {/* Empty State vs Table */}
      {receipts.length === 0 ? (
        <div
          data-testid="scoreboard-empty-state"
          className="flex flex-1 flex-col items-center justify-center rounded-2xl border border-dashed border-white/[0.06] bg-white/[0.015] px-6 py-16 text-center"
        >
          <ShieldCheck className="mb-3 h-7 w-7 text-[#4F8BFF]/80" />
          <h2 className="text-sm font-medium text-white">No eval receipts loaded</h2>
          <p className="mt-1 max-w-md text-xs leading-relaxed text-[#788296]">
            Load or paste a{' '}
            <code className="font-mono text-[#9CC7FF]">{EVAL_RECEIPT_SCHEMA_VERSION}</code> JSON
            receipt emitted by <code className="font-mono text-[#C8D1E3]">uor-r4-eval</code>.
          </p>
        </div>
      ) : (
        <>
          <div className="mb-1.5 font-mono text-[10.5px] text-[#6F798E] md:hidden">
            Swipe horizontally to view all columns →
          </div>
          <div className="overflow-x-auto rounded-2xl border border-white/[0.055] bg-white/[0.02]">
          <table className="w-full min-w-[980px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[#151923] bg-[#0B0E14] font-mono text-[10px] uppercase tracking-wider text-[#788296]">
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
            <tbody className="divide-y divide-[#1A1E28]">
              {receipts.map((r) => {
                const beatsKn5 =
                  r.baselines.kn5Bpb !== null && r.metrics.valBpb < r.baselines.kn5Bpb;
                return (
                  <tr key={r.receiptId} className="hover:bg-[#141824]/60">
                    <td className="px-3 py-3 align-top">
                      <div className="font-medium text-white">{r.modelLabel}</div>
                      <div className="mt-0.5 font-mono text-[10.5px] text-[#8D96A8]">
                        {r.architecture} · {r.weightEncoding}
                      </div>
                      <div className="mt-1 flex items-center gap-1.5 font-mono text-[10.5px]">
                        <span
                          className={
                            r.trained ? 'text-[#34D399]' : 'text-[#F59E0B]'
                          }
                        >
                          {r.trained ? 'Trained' : 'Untrained'}
                        </span>
                        <span className="text-[#2B3345]">·</span>
                        <span
                          className={
                            r.status === 'verified'
                              ? 'text-[#38BDF8]'
                              : r.status === 'failed-gate'
                                ? 'text-[#F87171]'
                                : 'text-[#848E9F]'
                          }
                        >
                          {r.status}
                        </span>
                      </div>
                    </td>

                    <td className="px-3 py-3 align-top font-mono">
                      <div className="text-sm font-semibold text-white">
                        {fmtNum(r.metrics.valBpb, 4)}
                      </div>
                      <div className="mt-0.5 text-[10.5px] text-[#848B9B]">
                        NLL {fmtNum(r.metrics.valNll, 4)}
                      </div>
                    </td>

                    <td className="px-3 py-3 align-top font-mono">
                      <div className="text-[#CFD5E2]">{fmtNum(r.baselines.kn5Bpb, 4)}</div>
                      <div
                        className={`mt-0.5 text-[10.5px] ${
                          r.baselines.kn5Bpb === null
                            ? 'text-[#6E788C]'
                            : beatsKn5
                              ? 'text-[#6EE7B7]'
                              : 'text-[#FCA5A5]'
                        }`}
                      >
                        Δ {fmtDelta(r.metrics.valBpb, r.baselines.kn5Bpb)}
                      </div>
                    </td>

                    <td className="px-3 py-3 align-top font-mono">
                      <div className="text-[#CFD5E2]">
                        {fmtNum(r.baselines.matchedTransformerBpb, 4)}
                      </div>
                      <div className="mt-0.5 text-[10.5px] text-[#8D96A8]">
                        Δ {fmtDelta(r.metrics.valBpb, r.baselines.matchedTransformerBpb)}
                      </div>
                      {r.baselines.bigramBpb !== undefined && r.baselines.bigramBpb !== null && (
                        <div className="mt-0.5 text-[10px] text-[#6E788C]">
                          Bigram {fmtNum(r.baselines.bigramBpb, 3)}
                        </div>
                      )}
                    </td>

                    <td className="px-3 py-3 align-top font-mono text-[10.5px] text-[#9AA2B4]">
                      <div>Shuffled: {fmtNum(r.nulls.shuffledRoutingBpb, 3)}</div>
                      <div>No-phase: {fmtNum(r.nulls.ablatedPhaseBpb, 3)}</div>
                      <div>Zero-Hopf: {fmtNum(r.nulls.zeroHopfBpb, 3)}</div>
                    </td>

                    <td className="px-3 py-3 align-top font-mono text-[10.5px]">
                      <div className="text-[#CFD5E2]">
                        {r.metrics.tokensPerSec !== null && r.metrics.tokensPerSec !== undefined
                          ? `${r.metrics.tokensPerSec.toFixed(1)} tok/s`
                          : '—'}
                      </div>
                      <div className="mt-0.5 text-[#848B9B]">
                        {r.metrics.trueBytesCounted.toLocaleString()} B
                      </div>
                    </td>

                    <td className="px-3 py-3 align-top">
                      {r.metrics.contractTestPassed ? (
                        <span className="inline-flex items-center gap-1 font-mono text-[11px] text-[#6EE7B7]">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          PASS
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 font-mono text-[11px] text-[#F87171]">
                          <XCircle className="h-3.5 w-3.5" />
                          FAIL / N/A
                        </span>
                      )}
                    </td>

                    <td className="px-3 py-3 align-top font-mono text-[10px] text-[#8D96A8]">
                      <div>git: {r.provenance.gitSha.slice(0, 10)}</div>
                      <div>ckpt: {r.provenance.checkpointSha256.slice(0, 12)}…</div>
                      <div>corpus: {r.provenance.corpusSha256.slice(0, 12)}…</div>
                      <div className="text-[#6E788C]">
                        {r.provenance.hardware} ({r.provenance.threads}T)
                      </div>
                    </td>

                    <td className="px-2 py-3 align-top">
                      <button
                        type="button"
                        title="Remove receipt"
                        onClick={() => handleDeleteReceipt(r.receiptId)}
                        className="rounded p-1 text-[#6E788C] hover:bg-[#1E222E] hover:text-[#F87171]"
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
