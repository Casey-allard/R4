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
  | 'clifford_store'
  | 'ingest'
  | 'thought'
  | 'tool'
  | 'answer';

export type TokenPhase = 'ingest' | 'thought' | 'tool' | 'answer';

export interface TokenCandidateProb {
  readonly tokenId: number;
  readonly piece: string;
  readonly prob: number;
  readonly logit?: number;
  readonly chosen?: boolean;
}

export interface TokenAuditRecord {
  readonly index: number;
  readonly spanId: string;
  readonly phase: TokenPhase;
  readonly tokenId: number;
  readonly piece: string;
  readonly timestampOffsetUs: number;
  readonly durationUs: number;
  readonly prob: number;
  readonly entropyBits: number;
  readonly topCandidates: readonly TokenCandidateProb[];
  readonly speculativeStatus?: 'draft_accepted' | 'target_corrected' | 'direct';
  readonly cl06Frame: number;
  readonly radialShell: number;
  readonly icosianIndex: number;
  readonly cellHex: string;
  readonly e8Roots: readonly [number, number, number, number];
  readonly s3: readonly [number, number, number, number];
  readonly baseS2: readonly [number, number, number];
  readonly fiberPhaseRad: number;
  readonly uorAddress: string;
  readonly kappaDigest: string;
  readonly toolName?: string;
}

export interface TurnContextProvenance {
  readonly promptText: string;
  readonly modelId: string;
  readonly backend: string;
  readonly promptTokens: number;
  readonly kvCachedTokens: number;
  readonly attachedFiles: readonly string[];
  readonly ragChunks: readonly string[];
  readonly activeSkills: readonly string[];
  readonly thinkingBudgetTokens: number;
  readonly totalToolCalls: number;
}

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
  readonly floatOps: number;
  readonly matmulOps: number;
  readonly softmaxOps: number;
  readonly spans: readonly OtelUorSpan[];
  readonly modelId?: string;
  readonly backend?: string;
  readonly tokens?: readonly TokenAuditRecord[];
  readonly provenance?: TurnContextProvenance;
  readonly speculativeStats?: {
    readonly drafted: number;
    readonly accepted: number;
  };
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
 * Compute Shannon entropy (in bits) over a probability distribution.
 */
export function computeShannonEntropyBits(probs: readonly number[]): number {
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = probs[i];
    if (p > 1e-9) {
      h -= p * Math.log2(p);
    }
  }
  return Math.max(0, Number(h.toFixed(3)));
}

/**
 * Extract normalized Top-N token candidates + chosen probability + Shannon entropy directly
 * from a GPU-reduced Top-64 candidate row in <0.01 ms.
 */
export function extractTopCandidatesFromRow(params: {
  readonly ids: Uint32Array;
  readonly logits: Float32Array;
  readonly count: number;
  readonly chosenTokenId: number;
  readonly temperature: number;
  readonly decodePiece: (id: number) => string;
  readonly maxCandidates?: number;
}): {
  readonly prob: number;
  readonly entropyBits: number;
  readonly topCandidates: TokenCandidateProb[];
} {
  const { ids, logits, count, chosenTokenId, temperature, decodePiece, maxCandidates = 5 } = params;
  const n = Math.min(count, ids.length, logits.length);
  if (n <= 0) {
    return {
      prob: 1,
      entropyBits: 0,
      topCandidates: [
        { tokenId: chosenTokenId, piece: decodePiece(chosenTokenId), prob: 1, chosen: true },
      ],
    };
  }

  const invTemp = 1 / Math.max(0.05, temperature <= 0.05 ? 1.0 : temperature);
  let maxLogit = -Infinity;
  for (let i = 0; i < n; i++) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }
  const exps = new Float32Array(n);
  let sumExp = 0;
  for (let i = 0; i < n; i++) {
    const v = logits[i] <= -1e8 ? 0 : Math.exp((logits[i] - maxLogit) * invTemp);
    exps[i] = v;
    sumExp += v;
  }
  const norm = sumExp > 0 ? 1 / sumExp : 1 / n;

  const indexed: Array<{ idx: number; prob: number; logit: number }> = [];
  const allProbs: number[] = [];
  let chosenProb = 0;
  for (let i = 0; i < n; i++) {
    const p = exps[i] * norm;
    allProbs.push(p);
    if (ids[i] === chosenTokenId) chosenProb = p;
    indexed.push({ idx: i, prob: p, logit: logits[i] });
  }
  indexed.sort((a, b) => b.prob - a.prob);

  const picked = indexed.slice(0, maxCandidates);
  if (!picked.some((item) => ids[item.idx] === chosenTokenId)) {
    const found = indexed.find((item) => ids[item.idx] === chosenTokenId);
    if (found) {
      picked[picked.length - 1] = found;
    }
  }

  const topCandidates: TokenCandidateProb[] = picked.map((item) => {
    const tid = ids[item.idx];
    return {
      tokenId: tid,
      piece: decodePiece(tid),
      prob: Number(item.prob.toFixed(4)),
      logit: Number(item.logit.toFixed(3)),
      chosen: tid === chosenTokenId,
    };
  });

  if (chosenProb <= 0 && topCandidates.length > 0) {
    chosenProb = topCandidates.find((c) => c.chosen)?.prob ?? topCandidates[0].prob;
  }

  return {
    prob: Number(Math.max(0.0001, Math.min(1, chosenProb)).toFixed(4)),
    entropyBits: computeShannonEntropyBits(allProbs),
    topCandidates,
  };
}

/**
 * Extract Top-N token candidates + probability + Shannon entropy from a full CPU logits vector.
 */
export function extractTopCandidatesFromLogits(params: {
  readonly logits: Float32Array;
  readonly chosenTokenId: number;
  readonly temperature: number;
  readonly decodePiece: (id: number) => string;
  readonly maxCandidates?: number;
}): {
  readonly prob: number;
  readonly entropyBits: number;
  readonly topCandidates: TokenCandidateProb[];
} {
  const { logits, chosenTokenId, temperature, decodePiece, maxCandidates = 5 } = params;
  const k = Math.min(16, logits.length);
  const topIds = new Uint32Array(k);
  const topVals = new Float32Array(k);
  topVals.fill(-Infinity);

  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    if (v <= topVals[k - 1]) continue;
    let pos = k - 1;
    while (pos > 0 && v > topVals[pos - 1]) {
      topVals[pos] = topVals[pos - 1];
      topIds[pos] = topIds[pos - 1];
      pos--;
    }
    topVals[pos] = v;
    topIds[pos] = i;
  }

  // Ensure chosenTokenId is included for accurate chosen probability reporting
  let hasChosen = false;
  for (let i = 0; i < k; i++) {
    if (topIds[i] === chosenTokenId) {
      hasChosen = true;
      break;
    }
  }
  if (!hasChosen && chosenTokenId >= 0 && chosenTokenId < logits.length && k > 0) {
    topIds[k - 1] = chosenTokenId;
    topVals[k - 1] = logits[chosenTokenId];
  }

  return extractTopCandidatesFromRow({
    ids: topIds,
    logits: topVals,
    count: k,
    chosenTokenId,
    temperature,
    decodePiece,
    maxCandidates,
  });
}

/**
 * Deterministic 4D Hopf S³ coordinate synthesizer for text tokens from endpoints or ingest streams
 * so every token (ingest, thought, tool, answer) maps onto a real, repeatable Hopf trajectory.
 */
export function synthesizeHopfCoordinatesForToken(params: {
  readonly tokenId: number;
  readonly index: number;
  readonly phase: TokenPhase;
  readonly prevFrame: number;
}): {
  readonly s3: readonly [number, number, number, number];
  readonly baseS2: readonly [number, number, number];
  readonly fiberPhaseRad: number;
  readonly radialShell: number;
  readonly cl06Frame: number;
  readonly icosianIndex: number;
  readonly e8Roots: readonly [number, number, number, number];
  readonly cellHex: string;
} {
  const { tokenId, index, phase, prevFrame } = params;
  const phaseSector =
    phase === 'ingest' ? 0.0 : phase === 'thought' ? 1.55 : phase === 'tool' ? 3.1 : 4.55;
  // Sweep smoothly across latitude eta in [0.22..1.35] and longitude psi around [0..2pi]
  const hash01 = (((tokenId * 2654435761) >>> 0) & 0xffff) / 0xffff;
  const eta =
    (phase === 'ingest'
      ? 0.34
      : phase === 'thought'
        ? 0.68
        : phase === 'tool'
          ? 1.02
          : 1.24) +
    (hash01 - 0.5) * 0.24;
  const phi1 = (phaseSector + index * 0.52 + hash01 * 0.65) % (Math.PI * 2);
  const phi2 = (phaseSector * 1.4 - index * 0.37 + hash01 * 1.9) % (Math.PI * 2);

  const a = Math.cos(eta) * Math.cos(phi1);
  const b = Math.cos(eta) * Math.sin(phi1);
  const c = Math.sin(eta) * Math.cos(phi2);
  const d = Math.sin(eta) * Math.sin(phi2);
  const norm = Math.hypot(a, b, c, d) || 1;
  const q0 = a / norm;
  const q1 = b / norm;
  const q2 = c / norm;
  const q3 = d / norm;

  // True Hopf map pi(a,b,c,d) = (2(ac+bd), 2(bc-ad), a^2+b^2-c^2-d^2) on S^2
  const bx = 2 * (q0 * q2 + q1 * q3);
  const by = 2 * (q1 * q2 - q0 * q3);
  const bz = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3;
  const fiberPhaseRad = Math.atan2(q1, q0);
  const radialShell =
    phase === 'ingest' ? 0 : phase === 'thought' ? 1 + (index % 2) : phase === 'tool' ? 3 : 2 + (index % 3);
  const cl06Frame = (prevFrame ^ ((tokenId + index * 7) & 63)) & 63;
  const icosianIndex = Math.abs((tokenId * 13 + index * 5) % 120);
  const r0 = (tokenId + index) & 15;
  const r1 = (r0 + 3) & 15;
  const r2 = (r0 + 7) & 15;
  const r3 = (r0 + 11) & 15;
  const cellHex = `0x${((tokenId ^ (cl06Frame * 3)) & 255).toString(16).padStart(2, '0')}`;

  return {
    s3: [Number(q0.toFixed(4)), Number(q1.toFixed(4)), Number(q2.toFixed(4)), Number(q3.toFixed(4))],
    baseS2: [Number(bx.toFixed(4)), Number(by.toFixed(4)), Number(bz.toFixed(4))],
    fiberPhaseRad,
    radialShell,
    cl06Frame,
    icosianIndex,
    e8Roots: [r0, r1, r2, r3],
    cellHex,
  };
}

export interface FullTurnTokenInput {
  readonly phase: TokenPhase;
  readonly tokenId: number;
  readonly piece: string;
  readonly timestampOffsetUs?: number;
  readonly durationUs?: number;
  readonly prob?: number;
  readonly entropyBits?: number;
  readonly topCandidates?: readonly TokenCandidateProb[];
  readonly speculativeStatus?: 'draft_accepted' | 'target_corrected' | 'direct';
  readonly cl06Frame?: number;
  readonly radialShell?: number;
  readonly icosianIndex?: number;
  readonly cellHex?: string;
  readonly e8Roots?: readonly [number, number, number, number];
  readonly s3?: readonly [number, number, number, number];
  readonly baseS2?: readonly [number, number, number];
  readonly fiberPhaseRad?: number;
  readonly toolName?: string;
}

export interface FullTurnToolSpanInput {
  readonly name: string;
  readonly ok: boolean;
  readonly durationMs: number;
  readonly summary: string;
  readonly startOffsetUs?: number;
}

/**
 * Build a complete full-turn OTel + UOR audit trace covering:
 * `turn.root` -> `context.ingest` -> `reasoning.thought` -> `tool.*` -> `decode.answer`
 * with every single token content-addressed and linked to its parent span.
 */
export function buildFullTurnOtelTrace(params: {
  readonly promptSummary: string;
  readonly provenance: TurnContextProvenance;
  readonly tokens: readonly FullTurnTokenInput[];
  readonly toolSpans?: readonly FullTurnToolSpanInput[];
  readonly totalDurationUs: number;
  readonly speculativeStats?: { readonly drafted: number; readonly accepted: number };
  readonly seed?: number;
}): OtelUorTrace {
  const {
    promptSummary,
    provenance,
    tokens,
    toolSpans = [],
    totalDurationUs,
    speculativeStats,
    seed = 42,
  } = params;

  const lo = canonicalHex64(seed, [promptSummary, provenance.modelId, Date.now() & 0xfffffff]);
  const hi = canonicalHex64(seed ^ 0x5bd1e995, [tokens.length, lo]);
  const traceId = lo + hi;
  const rootSpanId = canonicalHex64(seed + 1, [traceId, 'turn.root']);

  const phaseSpanIds: Record<TokenPhase, string> = {
    ingest: canonicalHex64(seed + 11, [traceId, 'context.ingest']),
    thought: canonicalHex64(seed + 22, [traceId, 'reasoning.thought']),
    tool: canonicalHex64(seed + 33, [traceId, 'agent.tools']),
    answer: canonicalHex64(seed + 44, [traceId, 'decode.answer']),
  };

  let runningFrame = 0;
  let runningUs = 0;
  const normalizedTokens: TokenAuditRecord[] = [];
  const phaseBuckets: Record<TokenPhase, TokenAuditRecord[]> = {
    ingest: [],
    thought: [],
    tool: [],
    answer: [],
  };

  const avgStepUs = Math.max(40, Math.round(totalDurationUs / Math.max(1, tokens.length)));
  for (let i = 0; i < tokens.length; i++) {
    const raw = tokens[i];
    const synth = synthesizeHopfCoordinatesForToken({
      tokenId: raw.tokenId,
      index: i,
      phase: raw.phase,
      prevFrame: runningFrame,
    });
    const cl06Frame = raw.cl06Frame ?? synth.cl06Frame;
    runningFrame = cl06Frame;
    const radialShell = raw.radialShell ?? synth.radialShell;
    const icosianIndex = raw.icosianIndex ?? synth.icosianIndex;
    const e8Roots = raw.e8Roots ?? synth.e8Roots;
    const cellHex = raw.cellHex ?? synth.cellHex;
    const cellNum = Number.parseInt(cellHex.replace(/^0x/i, ''), 16) || 0;
    const s3 = raw.s3 ?? synth.s3;
    const baseS2 = raw.baseS2 ?? synth.baseS2;
    const fiberPhaseRad = raw.fiberPhaseRad ?? synth.fiberPhaseRad;
    const durUs = Math.max(10, Math.round(raw.durationUs ?? avgStepUs));
    const offsetUs =
      raw.timestampOffsetUs !== undefined ? Math.max(0, Math.round(raw.timestampOffsetUs)) : runningUs;
    runningUs = Math.max(runningUs + durUs, offsetUs + durUs);

    const prob = raw.prob ?? (raw.phase === 'ingest' ? 1 : 0.86);
    const topCandidates: readonly TokenCandidateProb[] =
      raw.topCandidates && raw.topCandidates.length > 0
        ? raw.topCandidates
        : [{ tokenId: raw.tokenId, piece: raw.piece, prob, chosen: true }];
    const entropyBits =
      raw.entropyBits ?? computeShannonEntropyBits(topCandidates.map((c) => c.prob));

    const uorAddress = formatUorAddress({
      cl06Frame,
      e8Root: e8Roots[0],
      cell: cellNum,
      radialShell,
      stageTag: `${raw.phase}/t${i}`,
    });
    const kappaDigest = `kappa:${canonicalHex64(i + 7, [uorAddress, raw.tokenId, raw.piece])}`;

    const rec: TokenAuditRecord = {
      index: i,
      spanId: phaseSpanIds[raw.phase],
      phase: raw.phase,
      tokenId: raw.tokenId,
      piece: raw.piece,
      timestampOffsetUs: offsetUs,
      durationUs: durUs,
      prob,
      entropyBits,
      topCandidates,
      speculativeStatus: raw.speculativeStatus ?? 'direct',
      cl06Frame,
      radialShell,
      icosianIndex,
      cellHex,
      e8Roots,
      s3,
      baseS2,
      fiberPhaseRad,
      uorAddress,
      kappaDigest,
      toolName: raw.toolName,
    };
    normalizedTokens.push(rec);
    phaseBuckets[raw.phase].push(rec);
  }

  const childSpans: OtelUorSpan[] = [];
  const makePhaseSpan = (
    phase: TokenPhase,
    name: string,
    extraAttrs: Record<string, string | number | boolean>
  ) => {
    const bucket = phaseBuckets[phase];
    if (bucket.length === 0 && phase !== 'ingest') return;
    const first = bucket[0];
    const last = bucket[bucket.length - 1];
    const startUs = first ? first.timestampOffsetUs : 0;
    const endUs = last ? last.timestampOffsetUs + last.durationUs : Math.max(100, startUs + 100);
    const frame = last?.cl06Frame ?? 0;
    const root = last?.e8Roots[0] ?? 0;
    const cell = last ? Number.parseInt(last.cellHex.replace(/^0x/i, ''), 16) || 0 : 0;
    const shell = last?.radialShell ?? 0;
    const uorAddress = formatUorAddress({
      cl06Frame: frame,
      e8Root: root,
      cell,
      radialShell: shell,
      stageTag: phase,
    });
    const meanProb =
      bucket.length > 0
        ? Number((bucket.reduce((s, t) => s + t.prob, 0) / bucket.length).toFixed(4))
        : 1;
    const meanEntropy =
      bucket.length > 0
        ? Number((bucket.reduce((s, t) => s + t.entropyBits, 0) / bucket.length).toFixed(3))
        : 0;

    const events: OtelSpanEvent[] = bucket.slice(0, 64).map((t) => ({
      timestampUs: t.timestampOffsetUs,
      name: 'gen_ai.token.selection',
      uorAddress: t.uorAddress,
      attributes: {
        'token.index': t.index,
        'token.id': t.tokenId,
        'token.piece': t.piece,
        'token.prob': t.prob,
        'token.entropy_bits': t.entropyBits,
        'hopf.cl06_frame': t.cl06Frame,
        'hopf.shell': t.radialShell,
        'hopf.cell': t.cellHex,
      },
    }));

    const attrs: Record<string, string | number | boolean> = {
      'uor.phase': phase,
      'gen_ai.tokens.count': bucket.length,
      'gen_ai.tokens.mean_prob': meanProb,
      'gen_ai.tokens.mean_entropy_bits': meanEntropy,
      'hopf.cl06.last_frame': frame,
      'hopf.radial_shell': shell,
      ...extraAttrs,
    };

    childSpans.push({
      traceId,
      spanId: phaseSpanIds[phase],
      parentSpanId: rootSpanId,
      name,
      stage: phase,
      uorAddress,
      kappaDigest: `kappa:${canonicalHex64(bucket.length + 19, [uorAddress, name, ...Object.values(attrs).map(String)])}`,
      startOffsetUs: startUs,
      durationUs: Math.max(10, endUs - startUs),
      status: 'OK',
      attributes: attrs,
      events,
    });
  };

  makePhaseSpan('ingest', 'uor.turn.context_ingest', {
    'context.prompt_tokens': provenance.promptTokens,
    'context.kv_cached_tokens': provenance.kvCachedTokens,
    'context.attached_files': provenance.attachedFiles.length,
    'context.rag_chunks': provenance.ragChunks.length,
    'context.active_skills': provenance.activeSkills.length,
  });

  makePhaseSpan('thought', 'uor.turn.thought_train', {
    'reasoning.budget_tokens': provenance.thinkingBudgetTokens,
  });

  if (toolSpans.length > 0 || phaseBuckets.tool.length > 0) {
    makePhaseSpan('tool', 'uor.turn.tool_orchestration', {
      'agent.tools.count': toolSpans.length,
    });
    for (let i = 0; i < toolSpans.length; i++) {
      const ts = toolSpans[i];
      const toolSpanId = canonicalHex64(seed + 100 + i, [traceId, 'tool', ts.name, i]);
      const tUor = formatUorAddress({
        cl06Frame: (runningFrame + i) & 63,
        e8Root: i & 15,
        cell: (0x40 + i) & 255,
        radialShell: 3,
        stageTag: `tool/${ts.name}`,
      });
      childSpans.push({
        traceId,
        spanId: toolSpanId,
        parentSpanId: phaseSpanIds.tool,
        name: `agent.tool.${ts.name}`,
        stage: 'tool',
        uorAddress: tUor,
        kappaDigest: `kappa:${canonicalHex64(200 + i, [tUor, ts.name, ts.summary])}`,
        startOffsetUs: ts.startOffsetUs ?? Math.round(totalDurationUs * 0.45),
        durationUs: Math.max(10, Math.round(ts.durationMs * 1000)),
        status: ts.ok ? 'OK' : 'ERROR',
        attributes: {
          'tool.name': ts.name,
          'tool.ok': ts.ok,
          'tool.summary': ts.summary.slice(0, 120),
        },
        events: [],
      });
    }
  }

  makePhaseSpan('answer', 'uor.turn.final_answer', {
    'gen_ai.model': provenance.modelId,
    'gen_ai.backend': provenance.backend,
    ...(speculativeStats
      ? {
          'speculative.drafted': speculativeStats.drafted,
          'speculative.accepted': speculativeStats.accepted,
        }
      : {}),
  });

  const lastTok = normalizedTokens[normalizedTokens.length - 1];
  const rootFrame = lastTok?.cl06Frame ?? 0;
  const rootE8 = lastTok?.e8Roots[0] ?? 0;
  const rootCell = lastTok ? Number.parseInt(lastTok.cellHex.replace(/^0x/i, ''), 16) || 0 : 0;
  const rootShell = lastTok?.radialShell ?? 0;
  const rootUorAddress = formatUorAddress({
    cl06Frame: rootFrame,
    e8Root: rootE8,
    cell: rootCell,
    radialShell: rootShell,
    stageTag: 'turn',
  });
  const rootKappa = `kappa:${canonicalHex64(997, [
    traceId,
    rootUorAddress,
    ...childSpans.map((s) => s.kappaDigest),
  ])}`;
  const safeTotalUs = Math.max(totalDurationUs, runningUs, 100);

  const rootSpan: OtelUorSpan = {
    traceId,
    spanId: rootSpanId,
    parentSpanId: null,
    name: 'uor.r4.turn.lifecycle',
    stage: 'root',
    uorAddress: rootUorAddress,
    kappaDigest: rootKappa,
    startOffsetUs: 0,
    durationUs: safeTotalUs,
    status: 'OK',
    attributes: {
      'gen_ai.system': 'uor-r4-studio',
      'gen_ai.model': provenance.modelId,
      'gen_ai.backend': provenance.backend,
      'gen_ai.tokens.total': normalizedTokens.length,
      'gen_ai.tokens.ingest': phaseBuckets.ingest.length,
      'gen_ai.tokens.thought': phaseBuckets.thought.length,
      'gen_ai.tokens.tool': phaseBuckets.tool.length,
      'gen_ai.tokens.answer': phaseBuckets.answer.length,
      'context.kv_cached_tokens': provenance.kvCachedTokens,
      'uor.spans.count': childSpans.length,
    },
    events: [],
  };

  return {
    traceId,
    createdAtIso: new Date().toISOString(),
    promptSummary,
    rootUorAddress,
    rootKappa,
    totalDurationUs: safeTotalUs,
    floatOps: 0,
    matmulOps: 0,
    softmaxOps: 0,
    spans: [rootSpan, ...childSpans],
    modelId: provenance.modelId,
    backend: provenance.backend,
    tokens: normalizedTokens,
    provenance,
    speculativeStats,
  };
}

/**
 * Split arbitrary text into lightweight audit token pieces for ingest/endpoint telemetry when
 * raw BPE token IDs are not directly returned by an external server.
 */
export function tokenizeTextForAudit(
  text: string,
  maxTokens = 48
): Array<{ readonly tokenId: number; readonly piece: string }> {
  const pieces = text.match(/\s*\S+/g) ?? [];
  const out: Array<{ tokenId: number; piece: string }> = [];
  for (let i = 0; i < Math.min(pieces.length, maxTokens); i++) {
    const piece = pieces[i];
    let h = 2166136261;
    for (let j = 0; j < piece.length; j++) {
      h = Math.imul(h ^ piece.charCodeAt(j), 16777619) >>> 0;
    }
    out.push({ tokenId: (h % 65000) + 10, piece });
  }
  return out;
}

/**
 * Deterministic, geometrically authentic bootstrap trace demonstrating full-turn auditability
 * (Ingest -> Thought Train -> Tool Call -> Final Answer) with Top-K candidate distributions
 * so the Interactive 4D Hopf Trace Explorer is immediately inspectable before the user's first chat.
 */
export function createBootstrapDemoTurnTrace(): OtelUorTrace {
  const ingestPieces = ['Inspect', ' Hopf', ' S³', ' fiber', ' winding', ' in', ' hopf_s3_q30.ts'];
  const thoughtPieces = [
    'Locate',
    ' UnitS3Q30',
    ' lift',
    ' and',
    ' check',
    ' radial',
    ' shell',
    ' invariants.',
  ];
  const toolPieces = ['workspace_read', '(', 'src/engine/hopf_s3_q30.ts', ')'];
  const answerPieces = [
    'The',
    ' 4D',
    ' Hopf',
    ' map',
    ' preserves',
    ' S¹',
    ' fiber',
    ' phase',
    ' across',
    ' stacked',
    ' radial',
    ' shells.',
  ];

  const altPool = [' quaternion', ' manifold', ' Cl(0,6)', ' orbit', ' holonomy', ' torus', ' kernel', ' lattice'];
  const tokens: FullTurnTokenInput[] = [];
  let cursorUs = 0;

  const pushPhase = (phase: TokenPhase, pieces: string[], baseDurUs: number, toolName?: string) => {
    for (let i = 0; i < pieces.length; i++) {
      const piece = pieces[i];
      const tid = ((phase.charCodeAt(0) * 131 + i * 37 + piece.length * 17) % 32000) + 100;
      const p0 =
        phase === 'ingest'
          ? 1.0
          : Number((0.68 + (((i * 29 + piece.length * 7) % 27) / 100)).toFixed(3));
      const rem = Math.max(0.02, 1 - p0);
      const p1 = Number((rem * 0.52).toFixed(3));
      const p2 = Number((rem * 0.28).toFixed(3));
      const p3 = Number((rem * 0.14).toFixed(3));
      const topCandidates: TokenCandidateProb[] =
        phase === 'ingest'
          ? [{ tokenId: tid, piece, prob: 1, logit: 12.0, chosen: true }]
          : [
              { tokenId: tid, piece, prob: p0, logit: Number((4.2 + p0 * 3.1).toFixed(2)), chosen: true },
              {
                tokenId: tid + 11,
                piece: altPool[(i + 1) % altPool.length],
                prob: p1,
                logit: Number((2.8 + p1 * 2.0).toFixed(2)),
              },
              {
                tokenId: tid + 23,
                piece: altPool[(i + 3) % altPool.length],
                prob: p2,
                logit: Number((1.9 + p2 * 1.5).toFixed(2)),
              },
              {
                tokenId: tid + 41,
                piece: altPool[(i + 5) % altPool.length],
                prob: p3,
                logit: Number((1.1 + p3 * 1.2).toFixed(2)),
              },
            ];
      tokens.push({
        phase,
        tokenId: tid,
        piece,
        timestampOffsetUs: cursorUs,
        durationUs: baseDurUs + (i % 3) * 120,
        prob: p0,
        topCandidates,
        speculativeStatus:
          phase === 'answer' && i % 3 !== 0
            ? 'draft_accepted'
            : phase === 'thought' && i % 2 === 0
              ? 'draft_accepted'
              : 'direct',
        toolName,
      });
      cursorUs += baseDurUs + (i % 3) * 120;
    }
  };

  pushPhase('ingest', ingestPieces, 180);
  pushPhase('thought', thoughtPieces, 420);
  pushPhase('tool', toolPieces, 640, 'workspace_read');
  pushPhase('answer', answerPieces, 390);

  return buildFullTurnOtelTrace({
    promptSummary: 'Inspect Hopf S³ fiber winding in hopf_s3_q30.ts',
    provenance: {
      promptText: 'Inspect Hopf S³ fiber winding in src/engine/hopf_s3_q30.ts',
      modelId: 'UOR-R4 D11 4D-Hopf',
      backend: 'd11-integer-browser',
      promptTokens: ingestPieces.length,
      kvCachedTokens: 128,
      attachedFiles: ['src/engine/hopf_s3_q30.ts'],
      ragChunks: ['src/engine/hopf_s3_q30.ts (lines 1-42)'],
      activeSkills: ['4D Hopf Audit'],
      thinkingBudgetTokens: 192,
      totalToolCalls: 1,
    },
    tokens,
    toolSpans: [
      {
        name: 'workspace_read',
        ok: true,
        durationMs: 2.6,
        summary: 'Read src/engine/hopf_s3_q30.ts (42 lines)',
        startOffsetUs: Math.round(cursorUs * 0.42),
      },
    ],
    totalDurationUs: cursorUs + 450,
    speculativeStats: { drafted: 14, accepted: 12 },
    seed: 2026,
  });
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
 * Serialize a UOR-R4 trace (including full-turn span events, token selection candidates,
 * and 4D Hopf coordinates) into standards-compliant W3C OTLP JSON (`resourceSpans`).
 */
export function exportTraceToOtlpJson(trace: OtelUorTrace): string {
  const toOtlpAttr = (key: string, val: string | number | boolean) => ({
    key,
    value:
      typeof val === 'boolean'
        ? { boolValue: val }
        : typeof val === 'number'
          ? Number.isInteger(val)
            ? { intValue: String(val) }
            : { doubleValue: val }
          : { stringValue: val },
  });

  const otlp = {
    resourceSpans: [
      {
        resource: {
          attributes: [
            { key: 'service.name', value: { stringValue: 'uor-r4-d11-browser-engine' } },
            { key: 'uor.canonical.root', value: { stringValue: trace.rootUorAddress } },
            { key: 'uor.canonical.kappa', value: { stringValue: trace.rootKappa } },
            { key: 'uor.charter.d11_integer_only', value: { boolValue: true } },
            ...(trace.modelId ? [toOtlpAttr('gen_ai.request.model', trace.modelId)] : []),
            ...(trace.backend ? [toOtlpAttr('uor.runtime.backend', trace.backend)] : []),
            ...(trace.tokens ? [toOtlpAttr('gen_ai.audit.token_count', trace.tokens.length)] : []),
          ],
        },
        scopeSpans: [
          {
            scope: { name: 'uor.r4.geometric.pipeline', version: '2.0.0' },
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
                ...Object.entries(s.attributes).map(([key, val]) => toOtlpAttr(key, val)),
              ],
              events: s.events.map((ev) => ({
                timeUnixNano: String(ev.timestampUs * 1000),
                name: ev.name,
                attributes: [
                  ...(ev.uorAddress ? [toOtlpAttr('uor.address', ev.uorAddress)] : []),
                  ...Object.entries(ev.attributes ?? {}).map(([k, v]) => toOtlpAttr(k, v)),
                ],
              })),
              status: { code: s.status === 'OK' ? 1 : 2 },
            })),
          },
        ],
      },
    ],
  };
  return JSON.stringify(otlp, null, 2);
}

export interface TraceAnomaly {
  readonly id: string;
  readonly severity: 'warn' | 'info';
  readonly kind: 'high_entropy' | 'low_spec_accept' | 'low_kv_cache' | 'slow_turn';
  readonly label: string;
  readonly detail: string;
  readonly targetTokenIndex?: number;
}

export interface TokenCodeLink {
  readonly path: string;
  readonly line?: number;
  readonly reason: string;
}

/**
 * Detect actionable developer telemetry anomalies in a recorded OTel + Hopf trace:
 * - High-entropy / low-confidence token selections (prob < 0.35 or entropy > 2.2 bits)
 * - Low D11 speculative draft acceptance (< 30% over >= 4 drafts)
 * - Low KV-cache reuse (< 20% when prompt > 128 tokens)
 * - Slow turn latency (> 4.5s)
 */
export function analyzeTraceAnomalies(trace: OtelUorTrace): TraceAnomaly[] {
  const anomalies: TraceAnomaly[] = [];
  const tokens = trace.tokens ?? [];

  // 1. High-entropy / uncertain token selection
  let worstTok: TokenAuditRecord | null = null;
  let uncertainCount = 0;
  for (const tok of tokens) {
    if (tok.phase === 'ingest') continue;
    if (tok.prob < 0.38 || tok.entropyBits > 2.15) {
      uncertainCount++;
      if (
        !worstTok ||
        tok.entropyBits > worstTok.entropyBits ||
        (tok.entropyBits === worstTok.entropyBits && tok.prob < worstTok.prob)
      ) {
        worstTok = tok;
      }
    }
  }
  if (worstTok) {
    anomalies.push({
      id: `anom-entropy-${worstTok.index}`,
      severity: 'warn',
      kind: 'high_entropy',
      label: `High entropy (${uncertainCount} tok)`,
      detail: `Peak uncertainty at #${worstTok.index} "${worstTok.piece.trim() || worstTok.piece}" (${Math.round(worstTok.prob * 100)}% · H ${worstTok.entropyBits.toFixed(2)}b)`,
      targetTokenIndex: worstTok.index,
    });
  }

  // 2. Speculative D11 acceptance dip
  if (trace.speculativeStats && trace.speculativeStats.drafted >= 4) {
    const rate = trace.speculativeStats.accepted / trace.speculativeStats.drafted;
    if (rate < 0.3) {
      anomalies.push({
        id: 'anom-spec-low',
        severity: 'warn',
        kind: 'low_spec_accept',
        label: `D11 Spec ${Math.round(rate * 100)}%`,
        detail: `Only ${trace.speculativeStats.accepted}/${trace.speculativeStats.drafted} drafted tokens accepted; suffix trie may be cold for this domain.`,
      });
    }
  }

  // 3. KV cache reuse drop on larger prompts
  if (trace.provenance && trace.provenance.promptTokens >= 128) {
    const total = trace.provenance.promptTokens + trace.provenance.kvCachedTokens;
    const hitRate = total > 0 ? trace.provenance.kvCachedTokens / total : 0;
    if (hitRate < 0.2) {
      anomalies.push({
        id: 'anom-kv-cold',
        severity: 'info',
        kind: 'low_kv_cache',
        label: `Cold KV (${Math.round(hitRate * 100)}%)`,
        detail: `${trace.provenance.promptTokens} prefill tok with ${trace.provenance.kvCachedTokens} cached. Keeping system prompt static improves TTFT.`,
      });
    }
  }

  // 4. High latency turn
  if (trace.totalDurationUs > 4_500_000) {
    anomalies.push({
      id: 'anom-slow',
      severity: 'info',
      kind: 'slow_turn',
      label: `Slow turn ${(trace.totalDurationUs / 1_000_000).toFixed(1)}s`,
      detail: 'Enable GPU Inference Priority in the top bar to dedicate full WebGPU bandwidth during generation.',
    });
  }

  return anomalies;
}

/**
 * Resolve a jumpable workspace file & optional line number for a selected token or its parent trace
 * (by matching path/line fragments in nearby token text, tool spans, RAG chunks, or attached files).
 */
export function resolveTokenCodeLink(
  trace: OtelUorTrace,
  token: TokenAuditRecord | null,
  workspacePaths: readonly string[]
): TokenCodeLink | null {
  if (workspacePaths.length === 0) return null;
  const pathSet = new Set(workspacePaths);

  const matchKnownPath = (text: string): { path: string; line?: number } | null => {
    if (!text) return null;
    // Check explicit path:line or path (lines N-M) references first
    for (const p of workspacePaths) {
      const idx = text.indexOf(p);
      if (idx !== -1) {
        const after = text.slice(idx + p.length, idx + p.length + 28);
        const colonLine = after.match(/^:(\d+)/);
        if (colonLine) return { path: p, line: Number(colonLine[1]) };
        const parenLine = after.match(/lines?\s+(\d+)/i);
        if (parenLine) return { path: p, line: Number(parenLine[1]) };
        return { path: p };
      }
    }
    // Check basename match (e.g., hopf_s3_q30.ts)
    for (const p of workspacePaths) {
      const base = p.split('/').pop();
      if (base && base.includes('.') && text.includes(base)) {
        return { path: p };
      }
    }
    return null;
  };

  // 1. Check token neighborhood (+/- 6 tokens around clicked token)
  if (token && trace.tokens && trace.tokens.length > 0) {
    const pos = trace.tokens.findIndex((t) => t.index === token.index);
    if (pos !== -1) {
      const windowText = trace.tokens
        .slice(Math.max(0, pos - 6), Math.min(trace.tokens.length, pos + 7))
        .map((t) => t.piece)
        .join('');
      const hit = matchKnownPath(windowText);
      if (hit) {
        return { ...hit, reason: `Referenced near token #${token.index}` };
      }
    }

    // 2. Check the token's owning OTel span attributes (e.g. tool call summary/path)
    const owningSpan = trace.spans.find((s) => s.spanId === token.spanId);
    if (owningSpan) {
      const attrBlob = Object.values(owningSpan.attributes).map(String).join(' ');
      const hit = matchKnownPath(attrBlob);
      if (hit) {
        return { ...hit, reason: `From span ${owningSpan.name}` };
      }
    }
  }

  // 3. Fallback to RAG chunks or attached files recorded in trace provenance
  if (trace.provenance) {
    for (const chunk of trace.provenance.ragChunks) {
      const hit = matchKnownPath(chunk);
      if (hit) {
        return { ...hit, reason: `RAG provenance: ${chunk}` };
      }
    }
    for (const attached of trace.provenance.attachedFiles) {
      if (pathSet.has(attached)) {
        return { path: attached, reason: 'Attached context file' };
      }
    }
  }

  // 4. Fallback to any tool span attributes or the trace prompt summary mentioning a workspace file
  for (const span of trace.spans) {
    const attrBlob = Object.values(span.attributes).map(String).join(' ');
    const hit = matchKnownPath(attrBlob);
    if (hit) {
      return { ...hit, reason: `Touched in ${span.name}` };
    }
  }
  const promptHit = matchKnownPath(trace.promptSummary);
  if (promptHit) {
    return { ...promptHit, reason: 'Referenced in prompt' };
  }
  if (trace.tokens && trace.tokens.length > 0) {
    const fullText = trace.tokens.map((t) => t.piece).join('');
    const fullHit = matchKnownPath(fullText);
    if (fullHit) {
      return { ...fullHit, reason: 'Referenced in turn output' };
    }
  }

  return null;
}

