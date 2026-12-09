/**
 * OpenTelemetry (W3C TraceContext / OTLP-compatible) + UOR Canonical Addressing Tracer.
 *
 * Couples every integer mechanism execution inside UOR-R4 with:
 * - Canonical W3C traceId (32 hex) & spanId (16 hex) parent-child hierarchy
 * - UOR Canonical Content Address (`uor://r4/cl06/f<frame>/e8/r<root>/cell/0x<cell>/hopf/<phase>`)
 * - Deterministic `kappa:` content digest (canonical hex hash of integer state transitions)
 * - Full OTLP JSON export for end-to-end auditability across Tokenizer -> Embedding -> Holonomy ->
 *   4D Hopf Radial Stack -> Softmax-Free Reads -> Hamilton/Ternary FFN -> E8 Snap -> CSR Admission.
 */

export type SpanStage =
  | 'root'
  | 'tokenize'
  | 'embed'
  | 'holonomy'
  | 'hopf_4d'
  | 'reads'
  | 'ternary_ffn'
  | 'orbit_norm'
  | 'csr_head'
  | 'clifford_store';

export interface OtelSpanEvent {
  readonly timestampUs: number;
  readonly name: string;
  readonly uorAddress?: string;
  readonly attributes?: Record<string, string | number | boolean>;
}

export interface OtelUorSpan {
  readonly traceId: string;
  readonly spanId: string;
  readonly parentSpanId: string | null;
  readonly name: string;
  readonly stage: SpanStage;
  readonly uorAddress: string;
  readonly kappaDigest: string;
  readonly startOffsetUs: number;
  readonly durationUs: number;
  readonly status: 'OK' | 'DEGRADED' | 'ERROR';
  readonly attributes: Record<string, string | number | boolean>;
  readonly events: readonly OtelSpanEvent[];
}

export interface OtelUorTrace {
  readonly traceId: string;
  readonly createdAtIso: string;
  readonly promptSummary: string;
  readonly rootUorAddress: string;
  readonly rootKappa: string;
  readonly totalDurationUs: number;
  readonly floatOps: 0;
  readonly matmulOps: 0;
  readonly softmaxOps: 0;
  readonly spans: readonly OtelUorSpan[];
}

/**
 * Deterministic 64-bit canonical FNV-1a / Murmur integer mix returning 16 hex chars (zero floats).
 */
export function canonicalHex64(seed: number, parts: readonly (number | string)[]): string {
  let h1 = (0x811c9dc5 ^ (seed | 0)) >>> 0;
  let h2 = (0x9e3779b1 ^ Math.imul(seed | 0, 0x85ebca6b)) >>> 0;

  for (let i = 0; i < parts.length; i++) {
    const p = parts[i];
    if (typeof p === 'number') {
      const n = p | 0;
      h1 = Math.imul(h1 ^ n, 0x01000193) >>> 0;
      h2 = Math.imul(h2 ^ (n >>> 16) ^ (n << 16), 0x85ebca6b) >>> 0;
    } else {
      for (let j = 0; j < p.length; j++) {
        const c = p.charCodeAt(j);
        h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
        h2 = Math.imul(h2 ^ (c + j * 17), 0x27d4eb2f) >>> 0;
      }
    }
  }

  return h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0');
}

/**
 * Format a canonical UOR-R4 geometric address URI.
 */
export function formatUorAddress(params: {
  cl06Frame: number;
  e8Root: number;
  cell: number;
  radialShell?: number;
  stageTag?: string;
}): string {
  const frame = params.cl06Frame & 63;
  const root = params.e8Root & 15;
  const cellHex = (params.cell & 255).toString(16).padStart(2, '0');
  const shell = params.radialShell ?? 0;
  const tag = params.stageTag ? `/${params.stageTag}` : '';
  return `uor://r4/cl06/f${frame}/e8/r${root}/cell/0x${cellHex}/s1/${shell}${tag}`;
}

/**
 * Lightweight, zero-overhead OpenTelemetry trace builder for a single UOR-R4 inference pass.
 */
export class UorOtelTraceBuilder {
  public readonly traceId: string;
  private readonly rootSpanId: string;
  private readonly startPerfUs: number;
  private readonly spans: OtelUorSpan[] = [];
  private readonly promptSummary: string;
  private seq = 1;

  constructor(promptSummary: string, seed: number) {
    this.promptSummary = promptSummary;
    const lo = canonicalHex64(seed, [promptSummary, Date.now() & 0xfffffff]);
    const hi = canonicalHex64(seed ^ 0x5bd1e995, [promptSummary.length, lo]);
    this.traceId = lo + hi; // 32-hex W3C trace ID
    this.rootSpanId = canonicalHex64(seed + 1, [this.traceId, 'root']);
    this.startPerfUs = Math.round(performance.now() * 1000);
  }

  public recordSpan(opts: {
    name: string;
    stage: SpanStage;
    startPerfUs: number;
    endPerfUs: number;
    cl06Frame: number;
    e8Root: number;
    cell: number;
    radialShell?: number;
    status?: 'OK' | 'DEGRADED' | 'ERROR';
    attributes: Record<string, string | number | boolean>;
    events?: OtelSpanEvent[];
  }): OtelUorSpan {
    const spanId = canonicalHex64(this.seq++, [this.traceId, opts.name, opts.cl06Frame, opts.cell]);
    const uorAddress = formatUorAddress({
      cl06Frame: opts.cl06Frame,
      e8Root: opts.e8Root,
      cell: opts.cell,
      radialShell: opts.radialShell,
      stageTag: opts.stage,
    });
    const kappaDigest = `kappa:${canonicalHex64(this.seq * 31, [
      uorAddress,
      opts.name,
      ...Object.values(opts.attributes).map(String),
    ])}`;

    const startOffsetUs = Math.max(0, opts.startPerfUs - this.startPerfUs);
    const durationUs = Math.max(1, opts.endPerfUs - opts.startPerfUs);

    const span: OtelUorSpan = {
      traceId: this.traceId,
      spanId,
      parentSpanId: this.rootSpanId,
      name: opts.name,
      stage: opts.stage,
      uorAddress,
      kappaDigest,
      startOffsetUs,
      durationUs,
      status: opts.status ?? 'OK',
      attributes: opts.attributes,
      events: opts.events ?? [],
    };
    this.spans.push(span);
    return span;
  }

  public finish(rootFrame: number, rootE8: number, rootCell: number, radialShell: number): OtelUorTrace {
    const endPerfUs = Math.round(performance.now() * 1000);
    const totalDurationUs = Math.max(10, endPerfUs - this.startPerfUs);
    const rootUorAddress = formatUorAddress({
      cl06Frame: rootFrame,
      e8Root: rootE8,
      cell: rootCell,
      radialShell,
      stageTag: 'inference',
    });
    const rootKappa = `kappa:${canonicalHex64(997, [
      this.traceId,
      rootUorAddress,
      ...this.spans.map((s) => s.kappaDigest),
    ])}`;

    const rootSpan: OtelUorSpan = {
      traceId: this.traceId,
      spanId: this.rootSpanId,
      parentSpanId: null,
      name: 'uor.r4.d11.inference',
      stage: 'root',
      uorAddress: rootUorAddress,
      kappaDigest: rootKappa,
      startOffsetUs: 0,
      durationUs: totalDurationUs,
      status: 'OK',
      attributes: {
        'uor.serving.mode': 'D11_INTEGER_ONLY',
        'uor.float.ops': 0,
        'uor.matmul.ops': 0,
        'uor.softmax.ops': 0,
        'uor.spans.count': this.spans.length,
        'uor.radial.shell': radialShell,
      },
      events: [],
    };

    return {
      traceId: this.traceId,
      createdAtIso: new Date().toISOString(),
      promptSummary: this.promptSummary,
      rootUorAddress,
      rootKappa,
      totalDurationUs,
      floatOps: 0,
      matmulOps: 0,
      softmaxOps: 0,
      spans: [rootSpan, ...this.spans],
    };
  }
}

/**
 * Serialize a UOR-R4 trace into standards-compliant OTLP JSON (`resourceSpans`).
 */
export function exportTraceToOtlpJson(trace: OtelUorTrace): string {
  const otlp = {
    resourceSpans: [
      {
        resource: {
          attributes: [
            { key: 'service.name', value: { stringValue: 'uor-r4-d11-browser-engine' } },
            { key: 'uor.canonical.root', value: { stringValue: trace.rootUorAddress } },
            { key: 'uor.canonical.kappa', value: { stringValue: trace.rootKappa } },
            { key: 'uor.charter.d11_integer_only', value: { boolValue: true } },
          ],
        },
        scopeSpans: [
          {
            scope: { name: 'uor.r4.geometric.pipeline', version: '1.0.0' },
            spans: trace.spans.map((s) => ({
              traceId: s.traceId,
              spanId: s.spanId,
              parentSpanId: s.parentSpanId ?? '',
              name: s.name,
              kind: 1,
              startTimeUnixNano: String(s.startOffsetUs * 1000),
              endTimeUnixNano: String((s.startOffsetUs + s.durationUs) * 1000),
              attributes: [
                { key: 'uor.address', value: { stringValue: s.uorAddress } },
                { key: 'uor.kappa', value: { stringValue: s.kappaDigest } },
                ...Object.entries(s.attributes).map(([key, val]) => ({
                  key,
                  value:
                    typeof val === 'boolean'
                      ? { boolValue: val }
                      : typeof val === 'number'
                        ? { intValue: String(Math.trunc(val)) }
                        : { stringValue: val },
                })),
              ],
              status: { code: s.status === 'OK' ? 1 : 2 },
            })),
          },
        ],
      },
    ],
  };
  return JSON.stringify(otlp, null, 2);
}
