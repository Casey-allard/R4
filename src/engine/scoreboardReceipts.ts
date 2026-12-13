/**
 * WO-12 Eval Receipt Schema & Strict Validator.
 *
 * The Studio Scoreboard renders validated `uor-eval-receipt/v1` JSON receipts ONLY.
 * No hard-coded scores or unverified claims are permitted. Every row requires:
 *   - Immutable provenance (`gitSha`, `checkpointSha256`, `corpusSha256`, `hardware`, `threads`)
 *   - True-byte normalized validation metrics (`valNll`, `valBpb`, `trueBytesCounted`)
 *   - Explicit baseline slots (`kn5Bpb`, `matchedTransformerBpb`, `bigramBpb`)
 *   - Null-ablation slots (`shuffledRoutingBpb`, `ablatedPhaseBpb`, `zeroHopfBpb`)
 *   - WO-04 contract-test boolean (`contractTestPassed`)
 */

export const EVAL_RECEIPT_SCHEMA_VERSION = 'uor-eval-receipt/v1' as const;

export interface EvalReceiptProvenance {
  readonly gitSha: string;
  readonly checkpointSha256: string;
  readonly corpusSha256: string;
  readonly tokenizerSha256?: string | null;
  readonly hardware: string;
  readonly threads: number;
}

export interface EvalReceiptMetrics {
  readonly valNll: number;
  readonly valBpb: number;
  readonly trueBytesCounted: number;
  readonly tokensPerSec?: number | null;
  readonly wallSeconds?: number | null;
  readonly contractTestPassed: boolean;
}

export interface EvalReceiptBaselines {
  readonly kn5Bpb: number | null;
  readonly matchedTransformerBpb: number | null;
  readonly bigramBpb?: number | null;
}

export interface EvalReceiptNulls {
  readonly shuffledRoutingBpb?: number | null;
  readonly ablatedPhaseBpb?: number | null;
  readonly zeroHopfBpb?: number | null;
  readonly note?: string;
}

export interface UorEvalReceipt {
  readonly schemaVersion: typeof EVAL_RECEIPT_SCHEMA_VERSION;
  readonly receiptId: string;
  readonly createdAtIso: string;
  readonly modelLabel: string;
  readonly architecture: string;
  readonly weightEncoding: 'bitplane-2bit' | 'hopf-s3-2i' | 'float-reference';
  readonly trained: boolean;
  readonly status: 'verified' | 'failed-gate' | 'diagnostic';
  readonly provenance: EvalReceiptProvenance;
  readonly metrics: EvalReceiptMetrics;
  readonly baselines: EvalReceiptBaselines;
  readonly nulls: EvalReceiptNulls;
  readonly notes?: string;
}

export interface ReceiptValidationResult {
  readonly ok: boolean;
  readonly receipts: UorEvalReceipt[];
  readonly errors: string[];
}

const STORAGE_KEY = 'uor_r4_eval_receipts_v1';

function isNonEmptyString(v: unknown): v is string {
  return typeof v === 'string' && v.trim().length > 0;
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

function isNullableFiniteNumber(v: unknown): v is number | null | undefined {
  return v === null || v === undefined || isFiniteNumber(v);
}

function isValidHexSha(v: unknown, minLen = 7): boolean {
  return typeof v === 'string' && /^[0-9a-fA-F]{7,64}$/.test(v.trim()) && v.trim().length >= minLen;
}

export function validateSingleEvalReceipt(raw: unknown, indexLabel = 'receipt'): {
  receipt: UorEvalReceipt | null;
  errors: string[];
} {
  const errors: string[] = [];
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { receipt: null, errors: [`${indexLabel}: must be a JSON object.`] };
  }
  const r = raw as Record<string, unknown>;

  if (r.schemaVersion !== EVAL_RECEIPT_SCHEMA_VERSION) {
    errors.push(
      `${indexLabel}.schemaVersion: must be "${EVAL_RECEIPT_SCHEMA_VERSION}".`
    );
  }
  if (!isNonEmptyString(r.receiptId)) errors.push(`${indexLabel}.receiptId: required non-empty string.`);
  if (!isNonEmptyString(r.createdAtIso)) errors.push(`${indexLabel}.createdAtIso: required ISO timestamp.`);
  if (!isNonEmptyString(r.modelLabel)) errors.push(`${indexLabel}.modelLabel: required non-empty string.`);
  if (!isNonEmptyString(r.architecture)) errors.push(`${indexLabel}.architecture: required non-empty string.`);
  if (
    r.weightEncoding !== 'bitplane-2bit' &&
    r.weightEncoding !== 'hopf-s3-2i' &&
    r.weightEncoding !== 'float-reference'
  ) {
    errors.push(`${indexLabel}.weightEncoding: must be "bitplane-2bit", "hopf-s3-2i", or "float-reference".`);
  }
  if (typeof r.trained !== 'boolean') errors.push(`${indexLabel}.trained: required boolean.`);
  if (r.status !== 'verified' && r.status !== 'failed-gate' && r.status !== 'diagnostic') {
    errors.push(`${indexLabel}.status: must be "verified", "failed-gate", or "diagnostic".`);
  }

  // Provenance
  const prov = r.provenance as Record<string, unknown> | undefined;
  if (!prov || typeof prov !== 'object') {
    errors.push(`${indexLabel}.provenance: required object.`);
  } else {
    if (!isValidHexSha(prov.gitSha, 7)) {
      errors.push(`${indexLabel}.provenance.gitSha: must be 7-64 hex characters.`);
    }
    if (!isValidHexSha(prov.checkpointSha256, 16)) {
      errors.push(`${indexLabel}.provenance.checkpointSha256: must be 16-64 hex characters.`);
    }
    if (!isValidHexSha(prov.corpusSha256, 16)) {
      errors.push(`${indexLabel}.provenance.corpusSha256: must be 16-64 hex characters.`);
    }
    if (!isNonEmptyString(prov.hardware)) {
      errors.push(`${indexLabel}.provenance.hardware: required non-empty string.`);
    }
    if (!isFiniteNumber(prov.threads) || prov.threads < 1) {
      errors.push(`${indexLabel}.provenance.threads: must be a positive number.`);
    }
  }

  // Metrics
  const met = r.metrics as Record<string, unknown> | undefined;
  if (!met || typeof met !== 'object') {
    errors.push(`${indexLabel}.metrics: required object.`);
  } else {
    if (!isFiniteNumber(met.valNll) || met.valNll <= 0) {
      errors.push(`${indexLabel}.metrics.valNll: must be a positive finite number.`);
    }
    if (!isFiniteNumber(met.valBpb) || met.valBpb <= 0) {
      errors.push(`${indexLabel}.metrics.valBpb: must be a positive finite number.`);
    }
    if (!isFiniteNumber(met.trueBytesCounted) || met.trueBytesCounted <= 0) {
      errors.push(`${indexLabel}.metrics.trueBytesCounted: must be > 0 (true UTF-8 validation bytes).`);
    }
    if (!isNullableFiniteNumber(met.tokensPerSec)) {
      errors.push(`${indexLabel}.metrics.tokensPerSec: must be a finite number or null.`);
    }
    if (!isNullableFiniteNumber(met.wallSeconds)) {
      errors.push(`${indexLabel}.metrics.wallSeconds: must be a finite number or null.`);
    }
    if (typeof met.contractTestPassed !== 'boolean') {
      errors.push(`${indexLabel}.metrics.contractTestPassed: required boolean.`);
    }
  }

  // Baselines
  const base = r.baselines as Record<string, unknown> | undefined;
  if (!base || typeof base !== 'object') {
    errors.push(`${indexLabel}.baselines: required object (include kn5Bpb and matchedTransformerBpb, or null if not yet run).`);
  } else {
    if (!isNullableFiniteNumber(base.kn5Bpb)) {
      errors.push(`${indexLabel}.baselines.kn5Bpb: must be a finite number or null.`);
    }
    if (!isNullableFiniteNumber(base.matchedTransformerBpb)) {
      errors.push(`${indexLabel}.baselines.matchedTransformerBpb: must be a finite number or null.`);
    }
    if (!isNullableFiniteNumber(base.bigramBpb)) {
      errors.push(`${indexLabel}.baselines.bigramBpb: must be a finite number or null.`);
    }
  }

  // Nulls
  const nulls = r.nulls as Record<string, unknown> | undefined;
  if (!nulls || typeof nulls !== 'object') {
    errors.push(`${indexLabel}.nulls: required object (null-ablation metrics or {}).`);
  } else {
    if (!isNullableFiniteNumber(nulls.shuffledRoutingBpb)) {
      errors.push(`${indexLabel}.nulls.shuffledRoutingBpb: must be a finite number or null.`);
    }
    if (!isNullableFiniteNumber(nulls.ablatedPhaseBpb)) {
      errors.push(`${indexLabel}.nulls.ablatedPhaseBpb: must be a finite number or null.`);
    }
    if (!isNullableFiniteNumber(nulls.zeroHopfBpb)) {
      errors.push(`${indexLabel}.nulls.zeroHopfBpb: must be a finite number or null.`);
    }
  }

  if (errors.length > 0) {
    return { receipt: null, errors };
  }

  return {
    receipt: raw as UorEvalReceipt,
    errors: [],
  };
}

export function parseEvalReceiptsJson(jsonText: string): ReceiptValidationResult {
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch (err) {
    return {
      ok: false,
      receipts: [],
      errors: [`Invalid JSON: ${err instanceof Error ? err.message : String(err)}`],
    };
  }

  const items = Array.isArray(parsed) ? parsed : [parsed];
  if (items.length === 0) {
    return { ok: false, receipts: [], errors: ['Receipt JSON array is empty.'] };
  }

  const receipts: UorEvalReceipt[] = [];
  const errors: string[] = [];
  items.forEach((item, idx) => {
    const res = validateSingleEvalReceipt(item, items.length > 1 ? `receipt[${idx}]` : 'receipt');
    if (res.receipt) receipts.push(res.receipt);
    errors.push(...res.errors);
  });

  return {
    ok: errors.length === 0 && receipts.length > 0,
    receipts,
    errors,
  };
}

export function loadStoredEvalReceipts(): UorEvalReceipt[] {
  if (typeof window === 'undefined' || !window.localStorage) return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = parseEvalReceiptsJson(raw);
    return parsed.ok ? parsed.receipts : [];
  } catch {
    return [];
  }
}

export function saveStoredEvalReceipts(receipts: readonly UorEvalReceipt[]): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(receipts));
  } catch {
    // Quota warning is handled globally
  }
}

export function mergeEvalReceipts(
  existing: readonly UorEvalReceipt[],
  incoming: readonly UorEvalReceipt[]
): UorEvalReceipt[] {
  const byId = new Map<string, UorEvalReceipt>();
  for (const r of existing) byId.set(r.receiptId, r);
  for (const r of incoming) byId.set(r.receiptId, r);
  return Array.from(byId.values()).sort((a, b) =>
    b.createdAtIso.localeCompare(a.createdAtIso)
  );
}

/**
 * Empty structural template showing the exact JSON fields `uor-r4-eval` must emit.
 * Intentionally uses null/placeholder instructions instead of fabricated benchmark numbers.
 */
export function buildEvalReceiptSchemaExample(): string {
  return JSON.stringify(
    {
      schemaVersion: EVAL_RECEIPT_SCHEMA_VERSION,
      receiptId: 'replace-with-unique-run-id',
      createdAtIso: '2026-12-13T00:00:00Z',
      modelLabel: 'model-name-from-checkpoint',
      architecture: 'UORL v10 (Hopf S3 -> S2 x S1)',
      weightEncoding: 'hopf-s3-2i',
      trained: true,
      status: 'verified',
      provenance: {
        gitSha: '0000000',
        checkpointSha256: '0000000000000000000000000000000000000000000000000000000000000000',
        corpusSha256: '0000000000000000000000000000000000000000000000000000000000000000',
        tokenizerSha256: null,
        hardware: 'wick-rtx-or-apple-m1',
        threads: 8,
      },
      metrics: {
        valNll: 0.0,
        valBpb: 0.0,
        trueBytesCounted: 0,
        tokensPerSec: null,
        wallSeconds: null,
        contractTestPassed: false,
      },
      baselines: {
        kn5Bpb: null,
        matchedTransformerBpb: null,
        bigramBpb: null,
      },
      nulls: {
        shuffledRoutingBpb: null,
        ablatedPhaseBpb: null,
        zeroHopfBpb: null,
        note: 'Populate directly from uor-r4-eval JSON output',
      },
    },
    null,
    2
  );
}
