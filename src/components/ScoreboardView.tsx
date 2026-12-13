import { useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCopy,
  Download,
  FileJson,
  ShieldCheck,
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

function fmtNum(val: number | null | undefined, digits = 3): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return val.toFixed(digits);
}

function fmtDelta(r4Bpb: number, baselineBpb: number | null | undefined): string {
  if (baselineBpb === null || baselineBpb === undefined || !Number.isFinite(baselineBpb)) {
    return '—';
  }
  const d = r4Bpb - baselineBpb;
  return `${d <= 0 ? '' : '+'}${d.toFixed(3)}`;
}

export function ScoreboardView() {
  const [receipts, setReceipts] = useState<UorEvalReceipt[]>(() => loadStoredEvalReceipts());
  const [pasteOpen, setPasteOpen] = useState(false);
  const [pasteText, setPasteText] = useState('');
  const [validationErrors, setValidationErrors] = useState<string[]>([]);
  const [importNotice, setImportNotice] = useState<string | null>(null);
  const [copiedSchema, setCopiedSchema] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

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
      className="flex h-full min-h-0 flex-1 flex-col overflow-y-auto bg-[#0B0C10] px-5 py-5 text-[#E6E8EC]"
    >
      {/* Header */}
      <div className="mb-5 flex flex-wrap items-start justify-between gap-4 border-b border-[#1C1F28] pb-4">
        <div className="max-w-2xl">
          <div className="flex items-center gap-2">
            <h1 className="text-base font-semibold tracking-tight text-white">
              Eval Scoreboard
            </h1>
            <span className="border border-[#233247] bg-[#101826] px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-[#86C5FF]">
              {EVAL_RECEIPT_SCHEMA_VERSION}
            </span>
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-[#9AA2B4]">
            Renders validated JSON eval receipts only — zero hard-coded scores. Every row compares
            R4 validation BPB (normalized by true UTF-8 bytes) alongside KN5 and matched-transformer
            baselines, null ablations, SHA-256 checkpoint provenance, and WO-04 contract-test status.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            multiple
            className="hidden"
            onChange={(e) => handleFileUpload(e.target.files)}
          />
          <button
            type="button"
            data-testid="scoreboard-upload-btn"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 rounded-md border border-[#2C4B78] bg-[#122038] px-3 py-1.5 text-xs font-medium text-[#9CC7FF] transition-colors hover:border-[#4F8BFF] hover:text-white"
          >
            <Upload className="h-3.5 w-3.5" />
            Load JSON Receipt
          </button>
          <button
            type="button"
            data-testid="scoreboard-paste-toggle"
            onClick={() => setPasteOpen((v) => !v)}
            className="flex items-center gap-1.5 rounded-md border border-[#242936] bg-[#141720] px-3 py-1.5 text-xs font-medium text-[#CFD5E2] transition-colors hover:border-[#3A4766] hover:text-white"
          >
            <FileJson className="h-3.5 w-3.5" />
            Paste JSON
          </button>
          <button
            type="button"
            onClick={handleCopySchema}
            className="flex items-center gap-1.5 rounded-md border border-[#242936] bg-[#141720] px-3 py-1.5 text-xs font-medium text-[#9AA2B4] transition-colors hover:border-[#3A4766] hover:text-white"
          >
            <ClipboardCopy className="h-3.5 w-3.5" />
            {copiedSchema ? 'Schema Copied' : 'Copy Schema'}
          </button>
          <button
            type="button"
            onClick={handleDownloadSchema}
            className="flex items-center gap-1.5 rounded-md border border-[#242936] bg-[#141720] px-3 py-1.5 text-xs font-medium text-[#9AA2B4] transition-colors hover:border-[#3A4766] hover:text-white"
          >
            <Download className="h-3.5 w-3.5" />
            Template
          </button>
          {receipts.length > 0 && (
            <button
              type="button"
              onClick={handleClearAll}
              className="flex items-center gap-1.5 rounded-md border border-[#3B2024] bg-[#1B1012] px-2.5 py-1.5 text-xs text-[#F87171] transition-colors hover:border-[#EF4444]"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear
            </button>
          )}
        </div>
      </div>

      {/* Paste JSON Panel */}
      {pasteOpen && (
        <div className="mb-4 rounded-lg border border-[#242936] bg-[#11141C] p-3.5">
          <div className="mb-2 flex items-center justify-between">
            <span className="font-mono text-[11px] text-[#9AA2B4]">
              Paste a single {EVAL_RECEIPT_SCHEMA_VERSION} JSON object or array
            </span>
            <button
              type="button"
              onClick={() => setPasteOpen(false)}
              className="text-[11px] text-[#788296] hover:text-white"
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
            className="w-full rounded border border-[#242936] bg-[#0B0C10] p-2.5 font-mono text-[11px] text-[#E6E8EC] focus:border-[#4F8BFF] focus:outline-none"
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
              className="rounded-md bg-[#2A62C9] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#3B76E1]"
            >
              Validate & Add Receipt
            </button>
          </div>
        </div>
      )}

      {/* Notices / Errors */}
      {importNotice && (
        <div className="mb-4 flex items-center gap-2 rounded-md border border-[#1E4735] bg-[#0E2119] px-3 py-2 text-xs text-[#6EE7B7]">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{importNotice}</span>
        </div>
      )}

      {validationErrors.length > 0 && (
        <div
          data-testid="scoreboard-validation-errors"
          className="mb-4 rounded-md border border-[#5B2329] bg-[#1F1013] p-3 text-xs text-[#FCA5A5]"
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
          className="flex flex-1 flex-col items-center justify-center rounded-lg border border-dashed border-[#242936] bg-[#0E1017] px-6 py-12 text-center"
        >
          <ShieldCheck className="mb-3 h-8 w-8 text-[#4F8BFF]" />
          <h2 className="text-sm font-medium text-white">No Verified Eval Receipts Loaded</h2>
          <p className="mt-1.5 max-w-lg text-xs leading-relaxed text-[#8D96A8]">
            This scoreboard intentionally ships with zero hard-coded scores. Load a{' '}
            <code className="font-mono text-[#9CC7FF]">{EVAL_RECEIPT_SCHEMA_VERSION}</code> JSON
            receipt emitted by <code className="font-mono text-[#CFD5E2]">uor-r4-eval</code> on
            wick or M1 to compare R4 BPB against KN5, matched-transformer baselines, and null
            ablations.
          </p>
          <div className="mt-5 grid w-full max-w-2xl grid-cols-1 gap-2.5 text-left sm:grid-cols-3">
            <div className="rounded border border-[#1E2330] bg-[#12151E] p-3">
              <div className="font-mono text-[10px] uppercase tracking-wider text-[#6E788C]">
                Required Provenance
              </div>
              <div className="mt-1 font-mono text-[11px] text-[#CFD5E2]">
                gitSha · checkpointSha256 · corpusSha256 · hardware · threads
              </div>
            </div>
            <div className="rounded border border-[#1E2330] bg-[#12151E] p-3">
              <div className="font-mono text-[10px] uppercase tracking-wider text-[#6E788C]">
                Baselines Beside R4
              </div>
              <div className="mt-1 font-mono text-[11px] text-[#CFD5E2]">
                kn5Bpb · matchedTransformerBpb · bigramBpb (same val bytes)
              </div>
            </div>
            <div className="rounded border border-[#1E2330] bg-[#12151E] p-3">
              <div className="font-mono text-[10px] uppercase tracking-wider text-[#6E788C]">
                Null Ablations & Parity
              </div>
              <div className="mt-1 font-mono text-[11px] text-[#CFD5E2]">
                shuffledRoutingBpb · ablatedPhaseBpb · zeroHopfBpb · contractTestPassed
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="overflow-x-auto rounded-lg border border-[#1E222E] bg-[#0F1118]">
          <table className="w-full min-w-[980px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[#1E222E] bg-[#131620] font-mono text-[10px] uppercase tracking-wider text-[#848B9B]">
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
                      <div className="mt-1 flex flex-wrap gap-1.5 font-mono text-[10px]">
                        <span
                          className={`border px-1.5 py-0.5 ${
                            r.trained
                              ? 'border-[#1F4A37] bg-[#0E2219] text-[#6EE7B7]'
                              : 'border-[#573A18] bg-[#22170A] text-[#FBBF24]'
                          }`}
                        >
                          {r.trained ? 'TRAINED' : 'UNTRAINED'}
                        </span>
                        <span
                          className={`border px-1.5 py-0.5 uppercase ${
                            r.status === 'verified'
                              ? 'border-[#223B5E] bg-[#101C2E] text-[#86C5FF]'
                              : r.status === 'failed-gate'
                                ? 'border-[#5B2329] bg-[#241013] text-[#FCA5A5]'
                                : 'border-[#2E3444] bg-[#181B24] text-[#9AA2B4]'
                          }`}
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
      )}
    </div>
  );
}
