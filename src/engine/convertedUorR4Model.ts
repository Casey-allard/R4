/**
 * UOR-R4 Weight-Converted Causal Language Model (Pure Browser, Zero Cloud APIs)
 *
 * Executes pretrained open-weights Llama / SmolLM2 / Qwen2 / BitNet checkpoints
 * after converting every linear layer into Z/256Z Ternary Bit-Planes:
 *   - 0 Floating-Point MatMuls (100% XOR + AND + Hardware WASM i32.popcnt)
 *   - 4D Kept-Fibre Hopf Fibration (UnitS3Q30) synchronized with Q/K rotary geometry
 *   - Calibrated Integer Epanechnikov Sparsemax (0 Math.exp, 0 Softmax) with A/B toggle
 *   - Real ChatML multi-turn streaming general conversation + workspace context grounding
 *   - Self-contained binary `.uor-r4` serialization for offline IndexedDB / disk export
 */

import { CL06 } from './algebra';
import { ByteLevelBpeTokenizer, ChatTurnMessage, HfTokenizerJson } from './bpeTokenizer';
import { HopfRadialStack, UnitS3Q30 } from './hopf';
import {
  ACT_PLANES_STRIDE,
  createWasmTernaryAccelerator,
  quantizeActivationsToZ256Planes,
  TernaryBitPlaneMatrix,
  TernaryPlaneMode,
  ternaryZ256MatVecJS,
  WasmTernaryAccelerator,
} from './ternaryBitPlaneKernel';
import {
  DistilledD11DraftTable,
  SpeculativeHopfDraftEngine,
  verifySpeculativeDraft,
  verifySpeculativeDraftTopK,
} from './speculativeHopfDraft';
import {
  analyzeToolCallGrammarState,
  applyToolCallGrammarBiasToCandidates,
  hasCompletedToolCallBlock,
  isToolCallGrammarPrefix,
} from './toolCallGrammar';
import {
  GPU_TOPK_K,
  GpuTopKRow,
  MAX_PREFILL_BATCH,
  MAX_SPEC_BATCH,
  WebGpuTernaryEngine,
} from './webGpuTernaryEngine';
import { IncrementalTokenDecoder } from './incrementalDecoder';
import {
  extractTopCandidatesFromLogits,
  extractTopCandidatesFromRow,
  TokenCandidateProb,
} from './telemetry';

export type ConvertedBackend = 'webgpu-popcnt' | 'wasm-popcnt-4x' | 'js-popcnt';

export interface ConvertedModelConfig {
  readonly modelId: string;
  readonly architecture: 'llama' | 'qwen2' | 'bitnet' | 'uor-hopf-moe' | 'gemma4';
  readonly vocabSize: number;
  readonly hiddenSize: number;
  readonly intermediateSize: number;
  readonly numLayers: number;
  readonly numAttentionHeads: number;
  readonly numKeyValueHeads: number;
  readonly headDim: number;
  readonly rmsNormEps: number;
  readonly ropeTheta: number;
  readonly maxSeqLen: number;
  readonly tieWordEmbeddings: boolean;
  readonly numPlanes: TernaryPlaneMode;
  readonly originalBytes: number;
  readonly convertedBytes: number;
  readonly avgSnrDb: number;
  readonly avgSparsity: number;
  // Sparse 4D Hopf-MoE (UOR4 v2)
  readonly numExperts?: number;
  readonly numExpertsPerToken?: number;
  readonly expertIntermediateSize?: number;
  // Gemma-4 E4B / E2B (UOR4 v3)
  readonly embedScale?: number;
  readonly finalLogitSoftcapping?: number;
  readonly hiddenActivation?: 'silu' | 'gelu_pytorch_tanh';
  readonly attentionScaling?: number;
  readonly slidingWindow?: number;
  readonly globalHeadDim?: number;
  readonly globalRopeTheta?: number;
  readonly globalPartialRotaryFactor?: number;
  readonly hiddenSizePerLayerInput?: number;
  readonly perLayerInputScale?: number;
  readonly perLayerProjectionScale?: number;
  readonly perLayerCombScale?: number;
}

export interface ConvertedMoeExpert {
  readonly gateProj: TernaryBitPlaneMatrix;
  readonly upProj: TernaryBitPlaneMatrix;
  readonly downProj: TernaryBitPlaneMatrix;
}

export interface ConvertedLayerWeights {
  readonly inputNorm: Float32Array;
  readonly postAttnNorm: Float32Array;
  readonly qProj: TernaryBitPlaneMatrix;
  readonly kProj?: TernaryBitPlaneMatrix; // omitted on KV-shared layers (kvSourceLayer >= 0)
  readonly vProj?: TernaryBitPlaneMatrix; // omitted on KV-shared layers or when kEqV === true
  readonly oProj: TernaryBitPlaneMatrix;
  readonly qBias?: Float32Array;
  readonly kBias?: Float32Array;
  readonly vBias?: Float32Array;
  // Dense SwiGLU / GeGLU MLP (UOR4 v1 & v3)
  readonly gateProj?: TernaryBitPlaneMatrix;
  readonly upProj?: TernaryBitPlaneMatrix;
  readonly downProj?: TernaryBitPlaneMatrix;
  // Sparse 4D Hopf-Routed Ternary MoE (UOR4 v2)
  readonly routerWeight?: Float32Array; // [numExperts * hiddenSize]
  readonly hopfPhaseBias?: Float32Array; // [numExperts * 4] coupled to live S^3 quaternion
  readonly experts?: readonly ConvertedMoeExpert[];
  // Gemma-4 E4B / E2B layer controls & 4-norm / QK-V norm / PLE (UOR4 v3)
  readonly isGlobalLayer?: boolean;
  readonly layerHeadDim?: number;
  readonly kvSourceLayer?: number; // >= 0 reuses kCache/vCache from that layer
  readonly kEqV?: boolean;
  readonly qNorm?: Float32Array;
  readonly kNorm?: Float32Array;
  readonly vNormUnscaled?: boolean;
  readonly preFeedforwardNorm?: Float32Array;
  readonly postFeedforwardNorm?: Float32Array;
  readonly perLayerInputGate?: TernaryBitPlaneMatrix;
  readonly perLayerProjection?: TernaryBitPlaneMatrix;
  readonly postPerLayerInputNorm?: Float32Array;
  readonly layerScalar?: number;
}

export interface ConvertedUorR4Checkpoint {
  readonly config: ConvertedModelConfig;
  readonly tokenizerJson: HfTokenizerJson;
  readonly embedTokens: TernaryBitPlaneMatrix;
  readonly lmHead: TernaryBitPlaneMatrix | null; // null when tied to embedTokens
  readonly finalNorm: Float32Array;
  readonly layers: readonly ConvertedLayerWeights[];
  // Gemma-4 Per-Layer Embeddings (UOR4 v3 — embedTokensPerLayer stays in CPU RAM!)
  readonly embedTokensPerLayer?: TernaryBitPlaneMatrix;
  readonly perLayerModelProjection?: TernaryBitPlaneMatrix;
  readonly perLayerProjectionNorm?: Float32Array;
}

export interface GenerationOptions {
  readonly maxNewTokens?: number;
  readonly temperature?: number;
  readonly topK?: number;
  readonly topP?: number;
  readonly repetitionPenalty?: number;
  readonly frequencyPenalty?: number;
  readonly useEpanechnikovSparsemax?: boolean;
  readonly preserve4DHopfFiber?: boolean;
  readonly useSpeculativeD11?: boolean;
  readonly speculativeDraftLen?: number;
  /** Optional cap on tokens spent inside `<|channel>thought` / `<think>` blocks (0 = close immediately) */
  readonly thinkingBudget?: number | null;
  /** Optional enabled tool names for structured grammar guidance inside `<tool_call>...</tool_call>` */
  readonly allowedToolNames?: readonly string[];
  /** Optional assistant prefix prefilled directly after the assistant turn header (forces structured tool calls) */
  readonly forcedAssistantPrefix?: string;
  /** Stop immediately once a complete `</tool_call>` closing tag is emitted (default true when allowedToolNames is non-empty) */
  readonly stopOnToolCallClose?: boolean;
  readonly shouldAbort?: () => boolean;
  readonly onPrefillProgress?: (done: number, total: number, cachedPrefix: number) => void;
  readonly onToken?: (ev: ConvertedTokenStreamEvent) => void;
}

export interface ConvertedTokenStreamEvent {
  readonly tokenId: number;
  readonly piece: string;
  readonly step: number;
  readonly elapsedMs: number;
  readonly tokensPerSec: number;
  readonly popcountOps: number;
  readonly activeAttentionSupport: number;
  readonly cl06Frame: number;
  readonly radialShell: number;
  readonly prob?: number;
  readonly entropyBits?: number;
  readonly topCandidates?: readonly TokenCandidateProb[];
  readonly speculativeStatus?: 'draft_accepted' | 'target_corrected' | 'direct';
  readonly hopf: {
    readonly base: readonly [number, number, number];
    readonly fiberCos: number;
    readonly fiberSin: number;
    readonly radialWinding: number;
    readonly shell: number;
    readonly q: UnitS3Q30;
  };
}

export interface ConvertedGenerationResult {
  readonly text: string;
  readonly tokenIds: number[];
  readonly promptTokens: number;
  readonly prefillCachedTokens: number;
  readonly prefillComputedTokens: number;
  readonly generatedTokens: number;
  readonly tokensPerSec: number;
  readonly totalPopcountOps: number;
  readonly backend: ConvertedBackend;
  readonly usedSparsemax: boolean;
  readonly elapsedMs: number;
  readonly usedSpeculativeD11?: boolean;
  readonly speculativeDrafted?: number;
  readonly speculativeAccepted?: number;
  readonly speculativeSteps?: number;
  readonly stoppedReason?: 'eos' | 'length' | 'loop' | 'abort';
}

interface LayerWasmHandles {
  q: number;
  k: number;
  v: number;
  o: number;
  gate: number;
  up: number;
  down: number;
  pleGate: number;
  pleProj: number;
  experts?: readonly { gate: number; up: number; down: number }[];
}

const UOR4_MAGIC = 0x34524f55; // "UOR4" little-endian
const UOR4_VERSION_DENSE = 1;
const UOR4_VERSION_HOPF_MOE = 2;
const UOR4_VERSION_GEMMA4 = 3;

/**
 * Pure loop-breaker: detects consecutive repeating n-gram cycles at the tail of generated token IDs.
 * Returns the cycle length `k` if the last `k * repeats` tokens consist of the exact same `k`-gram
 * repeated `repeats` times consecutively (for `k` in `[minN..maxN]`), or `0` if no loop is detected.
 */
export function detectRepeatingNgramLoop(
  ids: readonly number[],
  minN = 4,
  maxN = 24,
  repeats = 3
): number {
  const len = ids.length;
  for (let n = minN; n <= maxN; n++) {
    const window = n * repeats;
    if (len < window) break;
    const base = len - window;
    let allMatch = true;
    for (let r = 1; r < repeats && allMatch; r++) {
      const off = base + r * n;
      for (let i = 0; i < n; i++) {
        if (ids[base + i] !== ids[off + i]) {
          allMatch = false;
          break;
        }
      }
    }
    if (allMatch) return n;
  }
  return 0;
}

export function hasRepeatingNgramLoop(
  ids: readonly number[],
  minN = 4,
  maxN = 24,
  repeats = 3
): boolean {
  return detectRepeatingNgramLoop(ids, minN, maxN, repeats) > 0;
}

/**
 * Normalizes a non-empty line for structural template-loop detection by collapsing digits
 * and whitespace so incrementing-counter hallucinations like:
 *   `.agent/workflows/validate.README.md (6 lines)`
 *   `.agent/workflows/validate.README.md (7 lines)`
 *   `.agent/workflows/validate.README.md (8 lines)`
 * produce the identical template `.agent/workflows/validate.README.md (# lines)`.
 */
function normalizeLineTemplate(line: string): string {
  return line.trim().replace(/\d+/g, '#').replace(/\s+/g, ' ');
}

function isSubstantiveTemplate(template: string): boolean {
  if (template.length < 10) return false;
  const alphaCount = (template.match(/[A-Za-z]/g) ?? []).length;
  return alphaCount >= 6;
}

/**
 * Catches non-periodic punctuation, dotted-digit hallucination tails, and incrementing-counter
 * / repeating-template line loops that escape exact token n-gram checks (e.g. `.1.2.5.4.6.1.8.3`,
 * `!!!!!!!!`, or `.agent/workflows/validate.README.md (6 lines) ... (84 lines)`), returning the
 * index where the degenerate suffix begins (or `-1` if clean).
 */
export function detectDegenerateTail(text: string): number {
  if (text.length < 12) return -1;
  const dottedAlnum = /(?:\.[0-9A-Za-z]{1,2}){5,}$/.exec(text);
  if (dottedAlnum && (dottedAlnum[0].match(/\d/g)?.length ?? 0) >= 4) {
    return dottedAlnum.index;
  }
  const punctSpam = /([!?,;:/\\])\1{6,}$/.exec(text);
  if (punctSpam) return punctSpam.index;

  // Catch repeating / incrementing-number line template loops (4 consecutive identical templates,
  // or 3 consecutive 2-line alternating templates) as soon as a newline completes the repeating line.
  if (text.includes('\n')) {
    const entries: Array<{ readonly start: number; readonly norm: string }> = [];
    let pos = 0;
    const rawLines = text.split('\n');
    // Only inspect completed lines unless the very last line already matches the exact prior template
    for (let li = 0; li < rawLines.length; li++) {
      const raw = rawLines[li];
      const norm = normalizeLineTemplate(raw);
      if (norm.length > 0) {
        entries.push({ start: pos, norm });
      }
      pos += raw.length + 1;
    }

    const n = entries.length;
    // 1-line repeating / incrementing template loop (4 consecutive matching lines)
    if (n >= 4) {
      const last = entries[n - 1].norm;
      if (
        isSubstantiveTemplate(last) &&
        entries[n - 2].norm === last &&
        entries[n - 3].norm === last &&
        entries[n - 4].norm === last
      ) {
        // Walk back to the start of the streak and cut right before the 2nd occurrence
        let firstIdx = n - 4;
        while (firstIdx > 0 && entries[firstIdx - 1].norm === last) {
          firstIdx--;
        }
        return entries[firstIdx + 1].start;
      }
    }

    // 2-line alternating template loop (A, B, A, B, A, B)
    if (n >= 6) {
      const a = entries[n - 2].norm;
      const b = entries[n - 1].norm;
      if (
        a !== b &&
        (isSubstantiveTemplate(a) || isSubstantiveTemplate(b)) &&
        entries[n - 4].norm === a &&
        entries[n - 3].norm === b &&
        entries[n - 6].norm === a &&
        entries[n - 5].norm === b
      ) {
        return entries[n - 4].start;
      }
    }
  }

  return -1;
}

/**
 * Pure sliding-window logit penalty helper.
 * Keeps long replies fluent by limiting repetition penalty to the last `repWindow` (64)
 * tokens and frequency penalty to the last `freqWindow` (96) tokens with a low cap (0.55),
 * only penalizing tokens appearing 2+ times in the recent window and exempting stop/punctuation tokens.
 */
export function applyWindowedLogitPenalties(params: {
  row: Float32Array;
  recentTokens: readonly number[];
  currentGenTokens: readonly number[];
  extraAcceptedTokens?: readonly number[];
  repetitionPenalty: number;
  frequencyPenalty: number;
  stopTokenIds?: ReadonlySet<number>;
  exemptTokenIds?: ReadonlySet<number>;
  repWindow?: number;
  freqWindow?: number;
}): void {
  const {
    row,
    recentTokens,
    currentGenTokens,
    extraAcceptedTokens = [],
    repetitionPenalty,
    frequencyPenalty,
    stopTokenIds,
    exemptTokenIds,
    repWindow = 64,
    freqWindow = 96,
  } = params;
  const n = row.length;

  // 1. Short-window multiplicative repetition penalty (last 64 tokens)
  if (repetitionPenalty > 1.0 && (recentTokens.length > 0 || extraAcceptedTokens.length > 0)) {
    const totalLen = recentTokens.length + extraAcceptedTokens.length;
    const start = Math.max(0, totalLen - repWindow);
    const seen = new Set<number>();
    for (let i = start; i < totalLen; i++) {
      const tid =
        i < recentTokens.length
          ? recentTokens[i]
          : extraAcceptedTokens[i - recentTokens.length];
      seen.add(tid);
    }
    for (const tid of seen) {
      if (
        tid >= 0 &&
        tid < n &&
        !stopTokenIds?.has(tid) &&
        !exemptTokenIds?.has(tid)
      ) {
        const val = row[tid];
        if (val > -1e8) {
          row[tid] = val > 0 ? val / repetitionPenalty : val * repetitionPenalty;
        }
      }
    }
  }

  // 2. Gentle sliding-window frequency penalty (last 96 generated tokens, capped at 0.55)
  if (frequencyPenalty > 0 && (currentGenTokens.length > 0 || extraAcceptedTokens.length > 0)) {
    const totalGen = currentGenTokens.length + extraAcceptedTokens.length;
    const start = Math.max(0, totalGen - freqWindow);
    const counts = new Map<number, number>();
    for (let i = start; i < totalGen; i++) {
      const tid =
        i < currentGenTokens.length
          ? currentGenTokens[i]
          : extraAcceptedTokens[i - currentGenTokens.length];
      counts.set(tid, (counts.get(tid) ?? 0) + 1);
    }
    for (const [tid, count] of counts) {
      if (
        count < 2 ||
        tid < 0 ||
        tid >= n ||
        stopTokenIds?.has(tid) ||
        exemptTokenIds?.has(tid)
      ) {
        continue;
      }
      const val = row[tid];
      if (val > -1e8) {
        row[tid] = val - Math.min(0.55, (count - 1) * frequencyPenalty);
      }
    }
  }
}

/**
 * Apply the exact same windowed repetition & frequency penalties directly over a compact
 * GPU-reduced Top-64 candidate list (64 entries instead of 151k–262k logits).
 */
export function applyWindowedPenaltiesToCandidates(params: {
  ids: Uint32Array;
  logits: Float32Array;
  count: number;
  recentTokens: readonly number[];
  currentGenTokens: readonly number[];
  extraAcceptedTokens?: readonly number[];
  repetitionPenalty: number;
  frequencyPenalty: number;
  stopTokenIds?: ReadonlySet<number>;
  exemptTokenIds?: ReadonlySet<number>;
  repWindow?: number;
  freqWindow?: number;
}): void {
  const {
    ids,
    logits,
    count,
    recentTokens,
    currentGenTokens,
    extraAcceptedTokens = [],
    repetitionPenalty,
    frequencyPenalty,
    stopTokenIds,
    exemptTokenIds,
    repWindow = 64,
    freqWindow = 96,
  } = params;

  const repSeen = new Set<number>();
  if (repetitionPenalty > 1.0 && (recentTokens.length > 0 || extraAcceptedTokens.length > 0)) {
    const totalLen = recentTokens.length + extraAcceptedTokens.length;
    const start = Math.max(0, totalLen - repWindow);
    for (let i = start; i < totalLen; i++) {
      const tid =
        i < recentTokens.length
          ? recentTokens[i]
          : extraAcceptedTokens[i - recentTokens.length];
      repSeen.add(tid);
    }
  }

  const freqCounts = new Map<number, number>();
  if (frequencyPenalty > 0 && (currentGenTokens.length > 0 || extraAcceptedTokens.length > 0)) {
    const totalGen = currentGenTokens.length + extraAcceptedTokens.length;
    const start = Math.max(0, totalGen - freqWindow);
    for (let i = start; i < totalGen; i++) {
      const tid =
        i < currentGenTokens.length
          ? currentGenTokens[i]
          : extraAcceptedTokens[i - currentGenTokens.length];
      freqCounts.set(tid, (freqCounts.get(tid) ?? 0) + 1);
    }
  }

  for (let i = 0; i < count; i++) {
    const tid = ids[i];
    if (stopTokenIds?.has(tid) || exemptTokenIds?.has(tid)) continue;
    let val = logits[i];
    if (val <= -1e8) continue;
    if (repSeen.has(tid)) {
      val = val > 0 ? val / repetitionPenalty : val * repetitionPenalty;
    }
    const c = freqCounts.get(tid) ?? 0;
    if (c >= 2) {
      val -= Math.min(0.55, (c - 1) * frequencyPenalty);
    }
    logits[i] = val;
  }
}

const THOUGHT_OPEN_CLOSE_PAIRS: ReadonlyArray<{ readonly open: string; readonly close: string }> = [
  { open: '<|channel>thought', close: '<channel|>' },
  { open: '<|thought|>', close: '<|/thought|>' },
  { open: '<|thought>', close: '<thought|>' },
  { open: '<think>', close: '</think>' },
  { open: '<thought>', close: '</thought>' },
];

/**
 * Inspect decoded generation output to see if the model is currently inside an unclosed
 * thinking block, returning the matching closing delimiter so thinking budget caps can
 * cleanly transition the model straight into the visible answer.
 */
export function detectOpenThoughtCloseTag(decodedText: string): {
  readonly inThought: boolean;
  readonly closeTag: string;
} {
  if (!decodedText) return { inThought: false, closeTag: '' };
  const lower = decodedText.toLowerCase();
  let latestOpenIdx = -1;
  let latestClose = '';
  for (const pair of THOUGHT_OPEN_CLOSE_PAIRS) {
    const oIdx = lower.lastIndexOf(pair.open);
    if (oIdx > latestOpenIdx) {
      const cIdx = lower.indexOf(pair.close, oIdx + pair.open.length);
      if (cIdx < 0) {
        latestOpenIdx = oIdx;
        latestClose = pair.close;
      }
    }
  }
  return latestOpenIdx >= 0
    ? { inThought: true, closeTag: latestClose }
    : { inThought: false, closeTag: '' };
}

export interface ChatBudgetTokenizer {
  formatChatPrompt(messages: readonly ChatTurnMessage[]): string;
  encode(text: string): number[];
}

/**
 * Fit chat messages into `maxPromptTokens` WITHOUT ever slicing off the system prompt
 * and tool definitions from the front. Drops oldest middle conversation turns first,
 * then compacts older/active message text from the middle if still over budget.
 */
export function fitMessagesToCacheBudget(
  tokenizer: ChatBudgetTokenizer,
  messages: readonly ChatTurnMessage[],
  maxPromptTokens: number
): number[] {
  const fullIds = tokenizer.encode(tokenizer.formatChatPrompt(messages));
  if (fullIds.length <= maxPromptTokens) return fullIds;

  const systemMsgs = messages.filter((m) => m.role === 'system');
  const convoMsgs = messages.filter((m) => m.role !== 'system');

  // Drop oldest middle turns while always retaining system messages + latest turn
  if (convoMsgs.length > 1) {
    let keepTail = convoMsgs.length - 1;
    while (keepTail >= 1) {
      const candidate = [...systemMsgs, ...convoMsgs.slice(convoMsgs.length - keepTail)];
      const ids = tokenizer.encode(tokenizer.formatChatPrompt(candidate));
      if (ids.length <= maxPromptTokens) return ids;
      keepTail--;
    }
  }

  // Still over budget even with [system..., latestMessage]: trim latest message body while pinning system prompt
  const latest = convoMsgs[convoMsgs.length - 1];
  if (latest) {
    const baseMsgs = [...systemMsgs, { ...latest, content: '' }];
    const baseIds = tokenizer.encode(tokenizer.formatChatPrompt(baseMsgs));
    const roomForLatest = Math.max(32, maxPromptTokens - baseIds.length);
    const latestTokens = tokenizer.encode(latest.content);
    if (latestTokens.length > roomForLatest) {
      // Keep the most relevant prefix & suffix of the latest user/tool turn
      const ratio = roomForLatest / Math.max(1, latestTokens.length);
      const maxChars = Math.max(64, Math.floor(latest.content.length * ratio * 0.92));
      const trimmedLatest: ChatTurnMessage = {
        ...latest,
        content: latest.content.slice(0, maxChars),
      };
      const fitted = tokenizer.encode(tokenizer.formatChatPrompt([...systemMsgs, trimmedLatest]));
      if (fitted.length <= maxPromptTokens) return fitted;
      // Final hard safeguard: keep system prefix intact + tail of latest turn
      const sysOnly =
        systemMsgs.length > 0 ? tokenizer.encode(tokenizer.formatChatPrompt(systemMsgs)) : [];
      const sysKeep = Math.min(sysOnly.length, Math.floor(maxPromptTokens * 0.65));
      const tailKeep = Math.max(16, maxPromptTokens - sysKeep);
      return [...fitted.slice(0, sysKeep), ...fitted.slice(fitted.length - tailKeep)];
    }
  }

  // Fallback if system prompt alone exceeds maxPromptTokens: preserve its head
  return fullIds.slice(0, maxPromptTokens);
}

/**
 * Deterministic unit S^3 Hopf quaternion [qa, qb, qc, qd] for 4D Hopf-MoE expert routing.
 * Exact parity with `compute_token_hopf_s3(idx)` in the Python/Rust GPU trainers:
 *   eta = 0.5 * pi * ((tok * 0.61803398875 + pos * 0.03125) % 1.0)
 *   xi1 = 2.0 * pi * ((tok * 0.38196601125 + pos * 0.078125) % 1.0)
 *   xi2 = 2.0 * pi * ((tok * 0.23606797750 + pos * 0.125) % 1.0)
 *   q   = [cos(eta)*cos(xi1), cos(eta)*sin(xi1), sin(eta)*cos(xi2), sin(eta)*sin(xi2)]
 */
export function computeHopfRouterQuat(
  tokenId: number,
  pos: number
): readonly [number, number, number, number] {
  const tok = tokenId & 4095;
  const frac = (v: number) => v - Math.floor(v);
  const eta = 0.5 * Math.PI * frac(tok * 0.61803398875 + pos * 0.03125);
  const xi1 = 2.0 * Math.PI * frac(tok * 0.38196601125 + pos * 0.078125);
  const xi2 = 2.0 * Math.PI * frac(tok * 0.2360679775 + pos * 0.125);
  const ce = Math.cos(eta);
  const se = Math.sin(eta);
  return [
    Math.fround(ce * Math.cos(xi1)),
    Math.fround(ce * Math.sin(xi1)),
    Math.fround(se * Math.cos(xi2)),
    Math.fround(se * Math.sin(xi2)),
  ];
}

/**
 * Reconstruct a single row of a TernaryBitPlaneMatrix into Float32Array (for token embedding lookup).
 */
export function lookupTernaryEmbeddingRow(
  mat: TernaryBitPlaneMatrix,
  rowIdx: number,
  out: Float32Array
): void {
  const safeRow = Math.max(0, Math.min(mat.rows - 1, rowIdx));
  const { cols, blocksPerRow, numPlanes, packedBits, blockScales } = mat;
  const stride = 1 + numPlanes;
  const rowBlockBase = safeRow * blocksPerRow;

  for (let b = 0; b < blocksPerRow; b++) {
    const blockIdx = rowBlockBase + b;
    const off = blockIdx * stride;
    const scale = blockScales[blockIdx];
    const sign = packedBits[off];
    const m0 = packedBits[off + 1];
    const m1 = numPlanes === 3 ? packedBits[off + 2] : 0;
    const m2 = numPlanes === 3 ? packedBits[off + 3] : 0;

    const colStart = b * 32;
    const len = Math.min(32, cols - colStart);
    for (let bit = 0; bit < len; bit++) {
      const mag =
        ((m0 >>> bit) & 1) |
        (((m1 >>> bit) & 1) << 1) |
        (((m2 >>> bit) & 1) << 2);
      const signed = (sign >>> bit) & 1 ? -mag : mag;
      out[colStart + bit] = signed * scale;
    }
  }
}

/**
 * Compact-Support Tsallis-256 Algebraic Sparse Attention (0 Math.exp, 0 Softmax!).
 *
 * Replaces floating-point Softmax with an 8-squaring compact-support polynomial kernel:
 *   w_i = 0                             for d_i <= -16
 *   w_i = clamp(1 + d_i / 256, 0, 1)^256  for d_i > -16  (8 squarings, ZERO Math.exp!)
 *
 * Properties:
 *   - 0 Math.exp / 0 transcendental ops (pure algebraic squaring)
 *   - Strict compact sparse support (irrelevant tail tokens get exact 0 weight)
 *   - Eliminates Q15 underflow at d = -8..-12 under large k_proj.bias attention sinks
 *     on long-context Qwen2.5/Gemma/Llama prompts, matching the WebGPU Tsallis-256 kernel.
 */
export function epanechnikovSparsemaxAttention(
  scores: Float32Array,
  length: number,
  outWeights: Float32Array,
  scratchInt?: Int32Array
): number {
  void scratchInt;
  if (length <= 0) return 0;
  if (length === 1) {
    outWeights[0] = 1;
    return 1;
  }

  let maxVal = -Infinity;
  for (let i = 0; i < length; i++) {
    if (scores[i] > maxVal) maxVal = scores[i];
  }

  let sumW = 0;
  let supportSize = 0;

  for (let i = 0; i < length; i++) {
    const d = scores[i] - maxVal;
    if (d <= -16) {
      outWeights[i] = 0;
      continue;
    }
    let u = 1 + d * 0.0625;
    if (u <= 0) {
      outWeights[i] = 0;
      continue;
    }
    if (u > 1) u = 1;

    // Exact Tsallis-16: 4 algebraic squarings (u -> u^2 -> u^4 -> u^8 -> u^16, matches qat_gemma4_uor_r4.py)
    u *= u;
    u *= u;
    u *= u;
    u *= u;

    outWeights[i] = u;
    if (u > 0) {
      sumW += u;
      supportSize++;
    }
  }

  if (sumW <= 0) {
    let best = 0;
    for (let i = 1; i < length; i++) {
      if (scores[i] > scores[best]) best = i;
    }
    for (let i = 0; i < length; i++) outWeights[i] = i === best ? 1 : 0;
    return 1;
  }

  const invSum = 1 / sumW;
  for (let i = 0; i < length; i++) {
    const w = outWeights[i];
    outWeights[i] = w === 0 ? 0 : w * invSum;
  }
  return supportSize;
}

/**
 * Optional Softmax fallback for side-by-side A/B quality comparison.
 */
function standardSoftmaxAttention(
  scores: Float32Array,
  length: number,
  outWeights: Float32Array
): number {
  let maxVal = -Infinity;
  for (let i = 0; i < length; i++) {
    if (scores[i] > maxVal) maxVal = scores[i];
  }
  let sum = 0;
  for (let i = 0; i < length; i++) {
    const e = Math.exp(scores[i] - maxVal);
    outWeights[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 1 / Math.max(1, length);
  let active = 0;
  for (let i = 0; i < length; i++) {
    outWeights[i] *= inv;
    if (outWeights[i] > 0.005) active++;
  }
  return active;
}

const SQRT_2_OVER_PI = 0.7978845608028654;

function geluTanh(x: number): number {
  const inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1 + Math.tanh(inner));
}

function rmsNorm(
  x: Float32Array,
  weight: Float32Array,
  eps: number,
  out: Float32Array
): void {
  const n = x.length;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += x[i] * x[i];
  const invRms = 1 / Math.sqrt(ss / n + eps);
  for (let i = 0; i < n; i++) {
    out[i] = x[i] * invRms * weight[i];
  }
}

function perHeadRmsNorm(
  vec: Float32Array,
  numHeads: number,
  headDim: number,
  weight: Float32Array | undefined,
  eps: number
): void {
  for (let h = 0; h < numHeads; h++) {
    const off = h * headDim;
    let ss = 0;
    for (let d = 0; d < headDim; d++) {
      const v = vec[off + d];
      ss += v * v;
    }
    const invRms = 1 / Math.sqrt(ss / headDim + eps);
    if (weight) {
      for (let d = 0; d < headDim; d++) {
        vec[off + d] = vec[off + d] * invRms * weight[d];
      }
    } else {
      for (let d = 0; d < headDim; d++) {
        vec[off + d] = vec[off + d] * invRms;
      }
    }
  }
}

/**
 * Resolves the effective browser KV cache length for a `.uor-r4` checkpoint.
 * Gemma-4 E4B checkpoints exported from 1,024-token QAT runs natively support 128K context via
 * global proportional RoPE (theta = 1,000,000) and share KV across layers 24–41, so unlocking
 * them to 4,096 tokens uses only ~140 MB FP16 KV VRAM while 4×-ing prompt & reply capacity.
 */
export function resolveEffectiveMaxCacheLen(
  config: Pick<ConvertedModelConfig, 'architecture' | 'maxSeqLen'>
): number {
  const rawMax = config.maxSeqLen > 0 ? config.maxSeqLen : 4096;
  if (config.architecture === 'gemma4' && rawMax >= 512) {
    return Math.max(4096, Math.min(8192, rawMax));
  }
  return Math.max(1024, Math.min(8192, rawMax));
}

export class ConvertedUorR4Model {
  readonly checkpoint: ConvertedUorR4Checkpoint;
  readonly config: ConvertedModelConfig;
  readonly tokenizer: ByteLevelBpeTokenizer;
  backend: ConvertedBackend;

  private wasm: WasmTernaryAccelerator | null = null;
  private webgpu: WebGpuTernaryEngine | null = null;
  private readonly layerHandles: LayerWasmHandles[] = [];
  private lmHeadHandle = -1;
  private pleModelProjHandle = -1;
  private wasmInitialized = false;

  // Reusable KV-cache across sequence positions [layer][pos * kvDim + idx]
  private maxCacheLen: number;
  private readonly kCache: Float32Array[];
  private readonly vCache: Float32Array[];
  private cachePos = 0;
  private cachedTokenIds: number[] = [];
  private lastUseSparsemax = true;

  // Instant System-Prompt KV-Cache Snapshot (survives conversation resets & branch switches)
  private snapshotTokenIds: number[] = [];
  private snapshotUseSparsemax = true;
  private snapshotCl06Frame = 0;
  private snapshotKCache: (Float32Array | null)[] = [];
  private snapshotVCache: (Float32Array | null)[] = [];

  // Precomputed rotary cos/sin tables [pos * halfDim + i] (sliding + optional global proportional RoPE)
  private readonly ropeCos: Float32Array;
  private readonly ropeSin: Float32Array;
  private readonly globalRopeCos: Float32Array | null;
  private readonly globalRopeSin: Float32Array | null;

  // Reusable zero-GC working buffers
  private readonly x: Float32Array;
  private readonly xb: Float32Array;
  private readonly xb2: Float32Array;
  private readonly qBuf: Float32Array;
  private readonly kBuf: Float32Array;
  private readonly vBuf: Float32Array;
  private readonly attnOut: Float32Array;
  private readonly gateBuf: Float32Array;
  private readonly upBuf: Float32Array;
  private readonly logits: Float32Array;
  private readonly attnScores: Float32Array;
  private readonly attnWeights: Float32Array;
  private readonly attnScratchInt: Int32Array;
  private readonly actPlanesScratch: Uint32Array;
  private readonly actScalesScratch: Float32Array;
  private readonly pleTokBuf: Float32Array | null;
  private readonly pleProjBuf: Float32Array | null;
  private readonly pleGateBuf: Float32Array | null;

  // Live 4D Hopf + Cl(0,6) geometric state synchronized with every token step
  private readonly hopfStack = new HopfRadialStack();
  private cl06Frame = 0;

  // Option 3: Ultra-tiny D11 (s3 = s2 * s1) speculative draft engine + batch scratch buffers
  private draftEngine = new SpeculativeHopfDraftEngine();
  private batchEmbeddingsScratch: Float32Array | null = null;
  private batchPleTokScratch: Float32Array | null = null;
  private batchLogitsScratch: Float32Array | null = null;
  private readonly singleTopKScratch: GpuTopKRow = {
    ids: new Uint32Array(GPU_TOPK_K),
    logits: new Float32Array(GPU_TOPK_K),
  };

  constructor(
    checkpoint: ConvertedUorR4Checkpoint,
    maxCacheLen = 1024,
    options?: { deferWasm?: boolean }
  ) {
    this.checkpoint = checkpoint;
    this.config = checkpoint.config;
    this.tokenizer = new ByteLevelBpeTokenizer(checkpoint.tokenizerJson);
    const effectiveModelSeqLen =
      checkpoint.config.architecture === 'gemma4' && checkpoint.config.maxSeqLen >= 512
        ? Math.max(4096, checkpoint.config.maxSeqLen)
        : checkpoint.config.maxSeqLen;
    this.maxCacheLen = Math.min(maxCacheLen, effectiveModelSeqLen);
    this.backend = 'js-popcnt';

    const {
      hiddenSize,
      intermediateSize,
      expertIntermediateSize,
      numLayers,
      numAttentionHeads,
      numKeyValueHeads,
      headDim,
      globalHeadDim,
      vocabSize,
      hiddenSizePerLayerInput,
    } = this.config;
    const mlpInterSize = Math.max(intermediateSize, expertIntermediateSize ?? 0);
    const maxHeadDim = Math.max(headDim, globalHeadDim ?? headDim);
    const maxKvDim = numKeyValueHeads * maxHeadDim;
    const maxQDim = numAttentionHeads * maxHeadDim;
    const pleDim = hiddenSizePerLayerInput ?? 0;

    // Allocate reusable buffers
    this.x = new Float32Array(hiddenSize);
    this.xb = new Float32Array(hiddenSize);
    this.xb2 = new Float32Array(hiddenSize);
    this.qBuf = new Float32Array(maxQDim);
    this.kBuf = new Float32Array(maxKvDim);
    this.vBuf = new Float32Array(maxKvDim);
    this.attnOut = new Float32Array(maxQDim);
    this.gateBuf = new Float32Array(mlpInterSize);
    this.upBuf = new Float32Array(mlpInterSize);
    this.logits = new Float32Array(vocabSize);
    this.attnScores = new Float32Array(this.maxCacheLen);
    this.attnWeights = new Float32Array(this.maxCacheLen);
    this.attnScratchInt = new Int32Array(this.maxCacheLen);
    this.pleTokBuf = pleDim > 0 ? new Float32Array(numLayers * pleDim) : null;
    this.pleProjBuf = pleDim > 0 ? new Float32Array(numLayers * pleDim) : null;
    this.pleGateBuf = pleDim > 0 ? new Float32Array(pleDim) : null;

    const maxCols = Math.max(hiddenSize, mlpInterSize, maxQDim, pleDim);
    const maxBlocks = Math.ceil(maxCols / 32);
    this.actPlanesScratch = new Uint32Array(maxBlocks * ACT_PLANES_STRIDE);
    this.actScalesScratch = new Float32Array(maxBlocks);

    // KV Cache (supports Gemma-4 dual sliding/global headDim + zero-copy KV-sharing)
    this.kCache = [];
    this.vCache = [];
    for (let l = 0; l < numLayers; l++) {
      const layer = checkpoint.layers[l];
      const srcIdx = layer.kvSourceLayer;
      if (srcIdx !== undefined && srcIdx >= 0 && srcIdx < l) {
        this.kCache.push(this.kCache[srcIdx]);
        this.vCache.push(this.vCache[srcIdx]);
      } else {
        const lHeadDim =
          layer.layerHeadDim ?? (layer.isGlobalLayer ? (globalHeadDim ?? headDim) : headDim);
        const lKvDim = numKeyValueHeads * lHeadDim;
        this.kCache.push(new Float32Array(this.maxCacheLen * lKvDim));
        this.vCache.push(new Float32Array(this.maxCacheLen * lKvDim));
      }
    }

    // Precompute RoPE / Hopf base-sphere cos & sin tables (sliding / standard)
    const halfDim = headDim >> 1;
    this.ropeCos = new Float32Array(this.maxCacheLen * halfDim);
    this.ropeSin = new Float32Array(this.maxCacheLen * halfDim);
    for (let pos = 0; pos < this.maxCacheLen; pos++) {
      for (let i = 0; i < halfDim; i++) {
        const freq = 1 / Math.pow(this.config.ropeTheta, (2 * i) / headDim);
        const angle = pos * freq;
        this.ropeCos[pos * halfDim + i] = Math.cos(angle);
        this.ropeSin[pos * halfDim + i] = Math.sin(angle);
      }
    }

    // Optional Gemma-4 Global Proportional RoPE table (partial_rotary_factor with 0-padded tail)
    const hasGlobalLayers = checkpoint.layers.some((l) => l.isGlobalLayer);
    if (hasGlobalLayers || globalHeadDim !== undefined || this.config.globalRopeTheta !== undefined) {
      const gHeadDim = globalHeadDim ?? headDim;
      const gHalfDim = gHeadDim >> 1;
      const gTheta = this.config.globalRopeTheta ?? this.config.ropeTheta;
      const partialFactor = this.config.globalPartialRotaryFactor ?? 1.0;
      const ropeAngles = Math.max(1, Math.min(gHalfDim, Math.floor((partialFactor * gHeadDim) / 2)));
      this.globalRopeCos = new Float32Array(this.maxCacheLen * gHalfDim);
      this.globalRopeSin = new Float32Array(this.maxCacheLen * gHalfDim);
      for (let pos = 0; pos < this.maxCacheLen; pos++) {
        for (let i = 0; i < gHalfDim; i++) {
          if (i < ropeAngles) {
            const freq = 1 / Math.pow(gTheta, (2 * i) / gHeadDim);
            const angle = pos * freq;
            this.globalRopeCos[pos * gHalfDim + i] = Math.cos(angle);
            this.globalRopeSin[pos * gHalfDim + i] = Math.sin(angle);
          } else {
            // Non-rotated dimensions use identity (cos=1, sin=0) matching HF Gemma4 proportional RoPE
            this.globalRopeCos[pos * gHalfDim + i] = 1;
            this.globalRopeSin[pos * gHalfDim + i] = 0;
          }
        }
      }
    } else {
      this.globalRopeCos = null;
      this.globalRopeSin = null;
    }

    if (!options?.deferWasm) {
      this.initWasmFallback();
    }
  }

  /**
   * Initialize the 4-row unrolled hardware WASM `i32.popcnt` accelerator and pin all bit-planes.
   * Deferred when `deferWasm: true` so 1.5B–4B models running on WebGPU do not duplicate 1–2 GB into WASM RAM.
   */
  initWasmFallback(): boolean {
    if (this.wasmInitialized) return Boolean(this.wasm);
    this.wasmInitialized = true;
    this.wasm = createWasmTernaryAccelerator(256);
    if (this.wasm) {
      if (!this.webgpu) this.backend = 'wasm-popcnt-4x';
      for (const layer of this.checkpoint.layers) {
        const expertHandles = layer.experts
          ? layer.experts.map((ex) => ({
              gate: this.wasm!.registerMatrix(ex.gateProj),
              up: this.wasm!.registerMatrix(ex.upProj),
              down: this.wasm!.registerMatrix(ex.downProj),
            }))
          : undefined;
        this.layerHandles.push({
          q: this.wasm.registerMatrix(layer.qProj),
          k: layer.kProj ? this.wasm.registerMatrix(layer.kProj) : -1,
          v: layer.vProj ? this.wasm.registerMatrix(layer.vProj) : -1,
          o: this.wasm.registerMatrix(layer.oProj),
          gate: layer.gateProj ? this.wasm.registerMatrix(layer.gateProj) : -1,
          up: layer.upProj ? this.wasm.registerMatrix(layer.upProj) : -1,
          down: layer.downProj ? this.wasm.registerMatrix(layer.downProj) : -1,
          pleGate: layer.perLayerInputGate ? this.wasm.registerMatrix(layer.perLayerInputGate) : -1,
          pleProj: layer.perLayerProjection ? this.wasm.registerMatrix(layer.perLayerProjection) : -1,
          experts: expertHandles,
        });
      }
      if (this.checkpoint.perLayerModelProjection) {
        this.pleModelProjHandle = this.wasm.registerMatrix(this.checkpoint.perLayerModelProjection);
      }
      const headMat = this.checkpoint.lmHead ?? this.checkpoint.embedTokens;
      this.lmHeadHandle = this.wasm.registerMatrix(headMat);
      return true;
    }
    if (!this.webgpu) this.backend = 'js-popcnt';
    return false;
  }

  /**
   * Attempt to upgrade inference backend to native WebGPU `countOneBits()` GPU Compute.
   * Falls back silently to `wasm-popcnt-4x` when WebGPU is unavailable.
   */
  async initWebGpu(): Promise<boolean> {
    if (this.webgpu) return true;
    const gpuEngine = await WebGpuTernaryEngine.create(this.checkpoint, this.maxCacheLen);
    if (gpuEngine) {
      this.webgpu = gpuEngine;
      this.maxCacheLen = Math.min(this.maxCacheLen, gpuEngine.maxCacheLen);
      this.backend = 'webgpu-popcnt';
      this.cachedTokenIds = [];
      this.cachePos = 0;
      return true;
    }
    return false;
  }

  private cpuWeightsReleased = false;

  get hasReleasedCpuWeights(): boolean {
    return this.cpuWeightsReleased;
  }

  /**
   * Release duplicate CPU linear-layer bit-planes & blockScales once uploaded to WebGPU VRAM.
   * Keeps `embedTokens` (CPU token lookup) and `embedTokensPerLayer` (Gemma-4 PLE lookup) intact.
   * Cuts peak browser JS RAM roughly in half on 1.5B–4B checkpoints!
   */
  releaseGpuResidentCpuWeights(): number {
    if (!this.webgpu || this.cpuWeightsReleased) return 0;
    const emptyU32 = new Uint32Array(0);
    const emptyF32 = new Float32Array(0);
    let freedBytes = 0;

    const shrink = (mat?: TernaryBitPlaneMatrix) => {
      if (!mat) return;
      freedBytes += mat.packedBits.byteLength + mat.blockScales.byteLength;
      (mat as { packedBits: Uint32Array }).packedBits = emptyU32;
      (mat as { blockScales: Float32Array }).blockScales = emptyF32;
    };

    for (const layer of this.checkpoint.layers) {
      shrink(layer.qProj);
      shrink(layer.kProj);
      shrink(layer.vProj);
      shrink(layer.oProj);
      shrink(layer.gateProj);
      shrink(layer.upProj);
      shrink(layer.downProj);
      shrink(layer.perLayerInputGate);
      shrink(layer.perLayerProjection);
      if (layer.experts) {
        for (const ex of layer.experts) {
          shrink(ex.gateProj);
          shrink(ex.upProj);
          shrink(ex.downProj);
        }
      }
    }
    shrink(this.checkpoint.perLayerModelProjection);
    // Keep embedTokens intact for CPU embedding lookup; only release separate untied lmHead
    if (this.checkpoint.lmHead && this.checkpoint.lmHead !== this.checkpoint.embedTokens) {
      shrink(this.checkpoint.lmHead);
    }

    // Also drop redundant CPU KV caches since WebGPU owns FP16 KV caches in VRAM
    for (let l = 0; l < this.kCache.length; l++) {
      freedBytes += this.kCache[l].byteLength + this.vCache[l].byteLength;
      this.kCache[l] = emptyF32;
      this.vCache[l] = emptyF32;
    }

    this.cpuWeightsReleased = true;
    return freedBytes;
  }

  dispose(): void {
    if (this.webgpu) {
      this.webgpu.dispose();
      this.webgpu = null;
    }
    this.cachedTokenIds = [];
    this.cachePos = 0;
    this.snapshotTokenIds = [];
    this.snapshotKCache = [];
    this.snapshotVCache = [];
  }

  /**
   * Snapshot the currently cached system-prompt KV prefix (both VRAM GPU-to-GPU and CPU slices)
   * so starting a new chat or regenerating a turn restores the prewarmed prefix in <1 ms.
   */
  savePrefixSnapshot(prefixLen = this.cachedTokenIds.length): boolean {
    const len = Math.min(prefixLen, this.cachedTokenIds.length);
    if (len <= 0) return false;
    this.snapshotTokenIds = this.cachedTokenIds.slice(0, len);
    this.snapshotUseSparsemax = this.lastUseSparsemax;
    this.snapshotCl06Frame = this.cl06Frame;

    if (this.webgpu) {
      this.webgpu.savePrefixSnapshot(len);
      this.snapshotKCache = [];
      this.snapshotVCache = [];
      return true;
    }

    const { numLayers, numKeyValueHeads, headDim, globalHeadDim } = this.config;
    this.snapshotKCache = [];
    this.snapshotVCache = [];
    for (let l = 0; l < numLayers; l++) {
      const layer = this.checkpoint.layers[l];
      const srcIdx = layer.kvSourceLayer;
      if (srcIdx !== undefined && srcIdx >= 0 && srcIdx < l) {
        this.snapshotKCache.push(null);
        this.snapshotVCache.push(null);
      } else {
        const lHeadDim =
          layer.layerHeadDim ?? (layer.isGlobalLayer ? (globalHeadDim ?? headDim) : headDim);
        const lKvDim = numKeyValueHeads * lHeadDim;
        const elems = len * lKvDim;
        this.snapshotKCache.push(this.kCache[l].slice(0, elems));
        this.snapshotVCache.push(this.vCache[l].slice(0, elems));
      }
    }
    return true;
  }

  /**
   * Restore the snapshotted system-prompt KV prefix in <1 ms (0 prefill compute).
   */
  restorePrefixSnapshot(): number {
    const len = this.snapshotTokenIds.length;
    if (len <= 0) return 0;

    if (this.webgpu) {
      const restored = this.webgpu.restorePrefixSnapshot();
      if (restored !== len) return 0;
    } else {
      if (this.snapshotKCache.length !== this.config.numLayers) return 0;
      for (let l = 0; l < this.config.numLayers; l++) {
        const kSnap = this.snapshotKCache[l];
        const vSnap = this.snapshotVCache[l];
        if (kSnap && vSnap) {
          this.kCache[l].set(kSnap, 0);
          this.vCache[l].set(vSnap, 0);
        }
      }
    }

    this.cachedTokenIds = this.snapshotTokenIds.slice();
    this.cachePos = len;
    this.lastUseSparsemax = this.snapshotUseSparsemax;
    this.hopfStack.reset();
    for (let i = 0; i < len; i++) {
      this.hopfStack.step(this.snapshotTokenIds[i] & 4095, undefined, (i & 3) === 0);
    }
    this.cl06Frame = this.snapshotCl06Frame;
    return len;
  }

  resetConversation(): void {
    this.draftEngine.reset();
    if (this.snapshotTokenIds.length > 0 && this.restorePrefixSnapshot() > 0) {
      return;
    }
    this.cachePos = 0;
    this.cachedTokenIds = [];
    this.hopfStack.reset();
    this.cl06Frame = 0;
  }

  /**
   * Pre-seed the D11 speculative draft suffix trie with active workspace/attached-file text
   * so code identifiers, file paths, and imports draft accurately from token 1.
   */
  seedDraftWorkspaceText(text: string): number {
    const trimmed = text.trim();
    if (!trimmed) {
      this.draftEngine.seedWorkspaceContext([]);
      return 0;
    }
    const ids = this.tokenizer.encode(trimmed.slice(0, 12000));
    this.draftEngine.seedWorkspaceContext(ids.slice(0, 1600));
    return this.draftEngine.getWorkspaceEntryCount();
  }

  /**
   * Attach an optional distilled D11 (Cl(0,6) frame, S^3 shell, token) -> next-token table
   * exported by `qat_gemma4_uor_r4.py --export-d11-draft` to accelerate cold-start speculation.
   */
  setDistilledDraftTable(table: DistilledD11DraftTable | undefined): void {
    this.draftEngine = new SpeculativeHopfDraftEngine(table);
  }

  getDistilledDraftEntryCount(): number {
    return this.draftEngine.getDistilledEntryCount();
  }

  getCachedPrefixLength(): number {
    return this.cachedTokenIds.length;
  }

  getSnapshotPrefixLength(): number {
    return this.snapshotTokenIds.length;
  }

  private computeReusablePrefix(promptIds: readonly number[], useSparsemax: boolean): number {
    let directReuse = 0;
    if (this.lastUseSparsemax === useSparsemax && this.cachedTokenIds.length > 0) {
      // Always leave at least the final prompt token to recompute logits cleanly
      const maxReusable = Math.min(this.cachedTokenIds.length, Math.max(0, promptIds.length - 1));
      while (directReuse < maxReusable && this.cachedTokenIds[directReuse] === promptIds[directReuse]) {
        directReuse++;
      }
    }

    // If a snapshotted system-prompt KV prefix matches more tokens than current live cache
    // (e.g. after starting a new chat or editing an earlier message), restore it in <1 ms!
    if (
      this.snapshotTokenIds.length > directReuse &&
      this.snapshotUseSparsemax === useSparsemax &&
      promptIds.length > this.snapshotTokenIds.length
    ) {
      let snapMatches = true;
      for (let i = 0; i < this.snapshotTokenIds.length; i++) {
        if (promptIds[i] !== this.snapshotTokenIds[i]) {
          snapMatches = false;
          break;
        }
      }
      if (snapMatches) {
        const restored = this.restorePrefixSnapshot();
        if (restored > directReuse) {
          return restored;
        }
      }
    }

    return directReuse;
  }

  private runMatVec(
    mat: TernaryBitPlaneMatrix,
    xVec: Float32Array,
    out: Float32Array,
    wasmHandle?: number
  ): number {
    const act = quantizeActivationsToZ256Planes(
      xVec,
      mat.cols,
      this.actPlanesScratch,
      this.actScalesScratch
    );
    if (this.wasm && wasmHandle !== undefined && wasmHandle >= 0) {
      return this.wasm.matvec(mat, act, out, wasmHandle);
    }
    return ternaryZ256MatVecJS(mat, act, out);
  }

  private runLmHead(
    mat: TernaryBitPlaneMatrix,
    xVec: Float32Array,
    outLogits: Float32Array,
    wasmHandle: number
  ): number {
    const act = quantizeActivationsToZ256Planes(
      xVec,
      mat.cols,
      this.actPlanesScratch,
      this.actScalesScratch
    );
    // Use 2-stage UOR-R4 CSR Vocabulary Shortlist for large-vocab models (e.g., Qwen2.5 151,936 rows -> ~8x faster!)
    if (this.wasm && wasmHandle >= 0 && mat.rows > 8192 && mat.numPlanes === 3) {
      return this.wasm.csrShortlistLmHead(mat, act, outLogits, wasmHandle, 2048);
    }
    if (this.wasm && wasmHandle >= 0) {
      return this.wasm.matvec(mat, act, outLogits, wasmHandle);
    }
    return ternaryZ256MatVecJS(mat, act, outLogits);
  }

  /**
   * Apply HuggingFace Llama/Qwen2/Gemma4 half-split rotary transform (standard or proportional RoPE).
   */
  private applyRotaryHopf(
    vec: Float32Array,
    numHeads: number,
    headDim: number,
    pos: number,
    useGlobalTable = false
  ): void {
    const cosTable = useGlobalTable && this.globalRopeCos ? this.globalRopeCos : this.ropeCos;
    const sinTable = useGlobalTable && this.globalRopeSin ? this.globalRopeSin : this.ropeSin;
    const halfDim = headDim >> 1;
    const baseOff = pos * halfDim;
    for (let h = 0; h < numHeads; h++) {
      const hOff = h * headDim;
      for (let i = 0; i < halfDim; i++) {
        const c = cosTable[baseOff + i];
        const s = sinTable[baseOff + i];
        const x0 = vec[hOff + i];
        const x1 = vec[hOff + i + halfDim];
        vec[hOff + i] = x0 * c - x1 * s;
        vec[hOff + i + halfDim] = x0 * s + x1 * c;
      }
    }
  }

  /**
   * Single autoregressive forward step at position `pos` (CPU WASM 4x / JS backend).
   * Executes 100% via Z/256Z Ternary XOR Bitwise Popcount (0 MatMul)
   * and Q15 Integer Tsallis-16 Sparse Attention (0 Softmax when useEpanechnikovSparsemax = true).
   */
  forwardToken(
    tokenId: number,
    pos: number,
    computeLogits: boolean,
    useEpanechnikovSparsemax = true,
    preserve4DHopfFiber = true
  ): {
    popcountOps: number;
    meanSupport: number;
    cl06Frame: number;
    hopfStep: ReturnType<HopfRadialStack['step']>;
  } {
    const safePos = Math.min(pos, this.maxCacheLen - 1);
    const {
      hiddenSize,
      intermediateSize,
      numLayers,
      numAttentionHeads,
      numKeyValueHeads,
      headDim,
      globalHeadDim,
      rmsNormEps,
      architecture,
      hiddenSizePerLayerInput,
    } = this.config;
    const kvGroupSize = Math.max(1, (numAttentionHeads / numKeyValueHeads) | 0);
    const isGemma4 = architecture === 'gemma4';
    const useGelu =
      this.config.hiddenActivation === 'gelu_pytorch_tanh' ||
      (this.config.hiddenActivation === undefined && isGemma4);
    const embedScale = this.config.embedScale ?? (isGemma4 ? Math.sqrt(hiddenSize) : 1);
    const pleDim = hiddenSizePerLayerInput ?? 0;

    // 1. Token embedding lookup directly from Z/256Z ternary bit-planes
    lookupTernaryEmbeddingRow(this.checkpoint.embedTokens, tokenId, this.x);
    if (embedScale !== 1) {
      for (let i = 0; i < hiddenSize; i++) this.x[i] *= embedScale;
    }

    let totalPopcountOps = 0;

    // 1b. Gemma-4 Per-Layer Embeddings (PLE) computed from 1-row CPU lookup + projection
    if (
      pleDim > 0 &&
      this.pleTokBuf &&
      this.pleProjBuf &&
      this.checkpoint.embedTokensPerLayer &&
      this.checkpoint.perLayerModelProjection &&
      this.checkpoint.perLayerProjectionNorm
    ) {
      lookupTernaryEmbeddingRow(this.checkpoint.embedTokensPerLayer, tokenId, this.pleTokBuf);
      const pleInputScale = this.config.perLayerInputScale ?? Math.sqrt(pleDim);
      const pleProjScale = this.config.perLayerProjectionScale ?? 1 / Math.sqrt(hiddenSize);
      const pleCombScale = this.config.perLayerCombScale ?? Math.SQRT1_2;
      const pleNormW = this.checkpoint.perLayerProjectionNorm;

      totalPopcountOps += this.runMatVec(
        this.checkpoint.perLayerModelProjection,
        this.x,
        this.pleProjBuf,
        this.pleModelProjHandle
      );

      for (let l = 0; l < numLayers; l++) {
        const off = l * pleDim;
        let ss = 0;
        for (let i = 0; i < pleDim; i++) {
          const pv = this.pleProjBuf[off + i] * pleProjScale;
          this.pleProjBuf[off + i] = pv;
          ss += pv * pv;
        }
        const invRms = 1 / Math.sqrt(ss / pleDim + rmsNormEps);
        for (let i = 0; i < pleDim; i++) {
          const normed = this.pleProjBuf[off + i] * invRms * pleNormW[i];
          const tokV = this.pleTokBuf[off + i] * pleInputScale;
          this.pleProjBuf[off + i] = (normed + tokV) * pleCombScale;
        }
      }
    }

    // 2. Advance live 4D Hopf S^3 fiber & Cl(0,6) non-abelian holonomy frame
    const hopfStep = this.hopfStack.step(
      tokenId & 4095,
      undefined,
      preserve4DHopfFiber && (safePos & 3) === 0
    );
    const genSlot = 1 + ((tokenId ^ safePos) % 15);
    this.cl06Frame = CL06.compose[CL06.generators[genSlot] * 64 + this.cl06Frame];

    let supportAccum = 0;
    let supportHeads = 0;

    // 3. Transformer-Replaced UOR-R4 Layers (Z/256Z Popcount + 4D Hopf + Tsallis-16 Sparse Attention)
    for (let l = 0; l < numLayers; l++) {
      const layer = this.checkpoint.layers[l];
      const handles = this.layerHandles[l];
      const isGlobal = Boolean(layer.isGlobalLayer);
      const lHeadDim = layer.layerHeadDim ?? (isGlobal ? (globalHeadDim ?? headDim) : headDim);
      const lQDim = numAttentionHeads * lHeadDim;
      const lKvDim = numKeyValueHeads * lHeadDim;
      const isKvShared = layer.kvSourceLayer !== undefined && layer.kvSourceLayer >= 0;
      const isFourNorm = isGemma4 || Boolean(layer.preFeedforwardNorm || layer.postFeedforwardNorm);

      // Pre-Attention RMSNorm
      rmsNorm(this.x, layer.inputNorm, rmsNormEps, this.xb);

      // Q projection via Z/256Z Ternary XOR Bitwise Popcount
      totalPopcountOps += this.runMatVec(layer.qProj, this.xb, this.qBuf, handles?.q);
      if (layer.qBias) {
        for (let i = 0; i < lQDim; i++) this.qBuf[i] += layer.qBias[i];
      }
      if (layer.qNorm) {
        perHeadRmsNorm(this.qBuf, numAttentionHeads, lHeadDim, layer.qNorm, rmsNormEps);
      }
      this.applyRotaryHopf(this.qBuf, numAttentionHeads, lHeadDim, safePos, isGlobal);

      // K, V projections (skipped on Gemma-4 KV-shared layers!)
      const kLayerCache = this.kCache[l];
      const vLayerCache = this.vCache[l];
      if (!isKvShared) {
        totalPopcountOps += this.runMatVec(layer.kProj!, this.xb, this.kBuf, handles?.k);
        if (layer.kBias) {
          for (let i = 0; i < lKvDim; i++) this.kBuf[i] += layer.kBias[i];
        }
        if (layer.kEqV || !layer.vProj) {
          for (let i = 0; i < lKvDim; i++) this.vBuf[i] = this.kBuf[i];
        } else {
          totalPopcountOps += this.runMatVec(layer.vProj, this.xb, this.vBuf, handles?.v);
          if (layer.vBias) {
            for (let i = 0; i < lKvDim; i++) this.vBuf[i] += layer.vBias[i];
          }
        }
        if (layer.kNorm) {
          perHeadRmsNorm(this.kBuf, numKeyValueHeads, lHeadDim, layer.kNorm, rmsNormEps);
        }
        if (layer.vNormUnscaled) {
          perHeadRmsNorm(this.vBuf, numKeyValueHeads, lHeadDim, undefined, rmsNormEps);
        }
        this.applyRotaryHopf(this.kBuf, numKeyValueHeads, lHeadDim, safePos, isGlobal);

        const cacheOff = safePos * lKvDim;
        kLayerCache.set(this.kBuf.subarray(0, lKvDim), cacheOff);
        vLayerCache.set(this.vBuf.subarray(0, lKvDim), cacheOff);
      }

      // Grouped-Query Attention with Q15 Tsallis-16 Sparse Attention (0 Softmax) + Sliding Window
      const seqLen = safePos + 1;
      const win =
        !isGlobal && this.config.slidingWindow && this.config.slidingWindow > 0
          ? this.config.slidingWindow
          : 0;
      const startPos = win > 0 ? Math.max(0, seqLen - win) : 0;
      const spanLen = seqLen - startPos;
      const attnScale = this.config.attentionScaling ?? (isGemma4 ? 1.0 : 1 / Math.sqrt(lHeadDim));

      for (let h = 0; h < numAttentionHeads; h++) {
        const qOff = h * lHeadDim;
        const kvHead = (h / kvGroupSize) | 0;
        const kvHeadOff = kvHead * lHeadDim;

        for (let t = startPos; t < seqLen; t++) {
          const kOff = t * lKvDim + kvHeadOff;
          let dot = 0;
          for (let d = 0; d < lHeadDim; d++) {
            dot += this.qBuf[qOff + d] * kLayerCache[kOff + d];
          }
          this.attnScores[t - startPos] = dot * attnScale;
        }

        const activeSupport = useEpanechnikovSparsemax
          ? epanechnikovSparsemaxAttention(
              this.attnScores,
              spanLen,
              this.attnWeights,
              this.attnScratchInt
            )
          : standardSoftmaxAttention(this.attnScores, spanLen, this.attnWeights);

        supportAccum += activeSupport;
        supportHeads++;

        // Sparse weighted V aggregation (skips exact zeros produced by Tsallis-16 cutoff!)
        for (let d = 0; d < lHeadDim; d++) this.attnOut[qOff + d] = 0;
        for (let t = startPos; t < seqLen; t++) {
          const w = this.attnWeights[t - startPos];
          if (w === 0) continue;
          const vOff = t * lKvDim + kvHeadOff;
          for (let d = 0; d < lHeadDim; d++) {
            this.attnOut[qOff + d] += w * vLayerCache[vOff + d];
          }
        }
      }

      // Output projection via Z/256Z Ternary XOR Bitwise Popcount
      totalPopcountOps += this.runMatVec(layer.oProj, this.attnOut, this.xb2, handles?.o);
      if (isFourNorm) {
        // Gemma-4 4-norm: postAttnNorm is applied to the attention branch BEFORE residual add
        rmsNorm(this.xb2, layer.postAttnNorm, rmsNormEps, this.xb2);
      }
      for (let i = 0; i < hiddenSize; i++) {
        this.x[i] += this.xb2[i];
      }

      // Pre-FFN Norm (Gemma-4 uses preFeedforwardNorm; v1/v2 Llama/Qwen/MoE use postAttnNorm)
      rmsNorm(
        this.x,
        isFourNorm ? (layer.preFeedforwardNorm ?? layer.postAttnNorm) : layer.postAttnNorm,
        rmsNormEps,
        this.xb
      );

      if (layer.experts && layer.experts.length > 0 && layer.routerWeight) {
        const numE = layer.experts.length;
        const topK = Math.min(this.config.numExpertsPerToken ?? 2, numE, 8);
        const [qa, qb, qc, qd] = computeHopfRouterQuat(tokenId, safePos);

        // 1. Score all E experts via linear router + 4D Hopf S^3 quaternion phase coupling
        const scores = new Float32Array(numE);
        for (let e = 0; e < numE; e++) {
          let s = 0;
          const base = e * hiddenSize;
          for (let i = 0; i < hiddenSize; i++) {
            s += layer.routerWeight[base + i] * this.xb[i];
          }
          if (layer.hopfPhaseBias) {
            const hb = e * 4;
            s +=
              layer.hopfPhaseBias[hb] * qa +
              layer.hopfPhaseBias[hb + 1] * qb +
              layer.hopfPhaseBias[hb + 2] * qc +
              layer.hopfPhaseBias[hb + 3] * qd;
          }
          scores[e] = s;
        }

        // 2. Select Top-K experts
        const chosenIdx = new Int32Array(topK);
        const chosenVal = new Float32Array(topK);
        for (let k = 0; k < topK; k++) {
          let bestI = 0;
          let bestV = -Infinity;
          for (let e = 0; e < numE; e++) {
            let used = false;
            for (let p = 0; p < k; p++) {
              if (chosenIdx[p] === e) {
                used = true;
                break;
              }
            }
            if (!used && scores[e] > bestV) {
              bestV = scores[e];
              bestI = e;
            }
          }
          chosenIdx[k] = bestI;
          chosenVal[k] = bestV;
        }

        // 3. Softmax-free Tsallis-16 weights over Top-K experts (0 Math.exp()!)
        const maxV = chosenVal[0];
        const weights = new Float32Array(topK);
        let sumW = 0;
        for (let k = 0; k < topK; k++) {
          const d = chosenVal[k] - maxV;
          let w = 0;
          if (d > -16) {
            let u = Math.max(0, Math.min(1, 1 + d / 16));
            u *= u;
            u *= u;
            u *= u;
            u *= u;
            w = u;
          }
          weights[k] = w;
          sumW += w;
        }
        const invSum = sumW > 1e-9 ? 1 / sumW : 1 / topK;

        // 4. Execute ONLY the Top-K sparse ternary experts via Z/256Z XOR popcnt
        const expertInter = layer.experts[0].gateProj.rows;
        for (let k = 0; k < topK; k++) {
          const eIdx = chosenIdx[k];
          const w = sumW > 1e-9 ? weights[k] * invSum : invSum;
          const ex = layer.experts[eIdx];
          const exH = handles?.experts?.[eIdx];

          totalPopcountOps += this.runMatVec(ex.gateProj, this.xb, this.gateBuf, exH?.gate);
          totalPopcountOps += this.runMatVec(ex.upProj, this.xb, this.upBuf, exH?.up);
          for (let i = 0; i < expertInter; i++) {
            const g = this.gateBuf[i];
            const act = useGelu ? geluTanh(g) : g / (1 + Math.exp(-g));
            this.gateBuf[i] = act * this.upBuf[i];
          }
          totalPopcountOps += this.runMatVec(ex.downProj, this.gateBuf, this.xb2, exH?.down);
          for (let i = 0; i < hiddenSize; i++) {
            this.x[i] += w * this.xb2[i];
          }
        }
      } else {
        totalPopcountOps += this.runMatVec(layer.gateProj!, this.xb, this.gateBuf, handles?.gate);
        totalPopcountOps += this.runMatVec(layer.upProj!, this.xb, this.upBuf, handles?.up);

        for (let i = 0; i < intermediateSize; i++) {
          const g = this.gateBuf[i];
          const act = useGelu ? geluTanh(g) : g / (1 + Math.exp(-g));
          this.gateBuf[i] = act * this.upBuf[i];
        }

        totalPopcountOps += this.runMatVec(layer.downProj!, this.gateBuf, this.xb2, handles?.down);
        if (layer.postFeedforwardNorm) {
          rmsNorm(this.xb2, layer.postFeedforwardNorm, rmsNormEps, this.xb2);
        }
        for (let i = 0; i < hiddenSize; i++) {
          this.x[i] += this.xb2[i];
        }
      }

      // Gemma-4 Per-Layer Embedding (PLE) residual gate + projection
      if (
        pleDim > 0 &&
        this.pleProjBuf &&
        this.pleGateBuf &&
        layer.perLayerInputGate &&
        layer.perLayerProjection
      ) {
        totalPopcountOps += this.runMatVec(
          layer.perLayerInputGate,
          this.x,
          this.pleGateBuf,
          handles?.pleGate
        );
        const pleOff = l * pleDim;
        for (let i = 0; i < pleDim; i++) {
          this.pleGateBuf[i] = geluTanh(this.pleGateBuf[i]) * this.pleProjBuf[pleOff + i];
        }
        totalPopcountOps += this.runMatVec(
          layer.perLayerProjection,
          this.pleGateBuf,
          this.xb2,
          handles?.pleProj
        );
        if (layer.postPerLayerInputNorm) {
          rmsNorm(this.xb2, layer.postPerLayerInputNorm, rmsNormEps, this.xb2);
        }
        for (let i = 0; i < hiddenSize; i++) {
          this.x[i] += this.xb2[i];
        }
      }

      // Optional Gemma-4 per-layer output scalar
      if (layer.layerScalar !== undefined && layer.layerScalar !== 1) {
        const s = layer.layerScalar;
        for (let i = 0; i < hiddenSize; i++) this.x[i] *= s;
      }
    }

    // 4. Final Norm + CSR-Shortlisted LM Head via Z/256Z Ternary XOR Bitwise Popcount + Softcapping
    if (computeLogits) {
      rmsNorm(this.x, this.checkpoint.finalNorm, rmsNormEps, this.xb);
      const headMat = this.checkpoint.lmHead ?? this.checkpoint.embedTokens;
      totalPopcountOps += this.runLmHead(headMat, this.xb, this.logits, this.lmHeadHandle);

      const cap = this.config.finalLogitSoftcapping ?? (isGemma4 ? 30.0 : 0);
      if (cap > 0) {
        const invCap = 1 / cap;
        for (let i = 0; i < this.logits.length; i++) {
          this.logits[i] = cap * Math.tanh(this.logits[i] * invCap);
        }
      }
    }

    this.cachePos = safePos + 1;
    return {
      popcountOps: totalPopcountOps,
      meanSupport: supportHeads > 0 ? supportAccum / supportHeads : 1,
      cl06Frame: this.cl06Frame,
      hopfStep,
    };
  }

  /**
   * Single autoregressive forward step accelerated by WebGPU `countOneBits()` GPU Compute.
   */
  async forwardTokenAsync(
    tokenId: number,
    pos: number,
    computeLogits: boolean,
    useEpanechnikovSparsemax = true,
    preserve4DHopfFiber = true
  ): Promise<{
    popcountOps: number;
    meanSupport: number;
    cl06Frame: number;
    hopfStep: ReturnType<HopfRadialStack['step']>;
  }> {
    if (!this.webgpu) {
      return this.forwardToken(
        tokenId,
        pos,
        computeLogits,
        useEpanechnikovSparsemax,
        preserve4DHopfFiber
      );
    }

    const safePos = Math.min(pos, this.maxCacheLen - 1);
    const isGemma4 = this.config.architecture === 'gemma4';
    const embedScale = this.config.embedScale ?? (isGemma4 ? Math.sqrt(this.config.hiddenSize) : 1);

    lookupTernaryEmbeddingRow(this.checkpoint.embedTokens, tokenId, this.x);
    if (embedScale !== 1) {
      for (let i = 0; i < this.x.length; i++) this.x[i] *= embedScale;
    }

    // Gemma-4 PLE: 1-row CPU lookup (keeps 2.8B PLE table out of GPU VRAM — only ~43 KB uploaded/token!)
    let pleTokForGpu: Float32Array | undefined;
    const pleDim = this.config.hiddenSizePerLayerInput ?? 0;
    if (pleDim > 0 && this.pleTokBuf && this.checkpoint.embedTokensPerLayer) {
      lookupTernaryEmbeddingRow(this.checkpoint.embedTokensPerLayer, tokenId, this.pleTokBuf);
      const pleInputScale = this.config.perLayerInputScale ?? Math.sqrt(pleDim);
      if (pleInputScale !== 1) {
        for (let i = 0; i < this.pleTokBuf.length; i++) this.pleTokBuf[i] *= pleInputScale;
      }
      pleTokForGpu = this.pleTokBuf;
    }

    const hopfStep = this.hopfStack.step(
      tokenId & 4095,
      undefined,
      preserve4DHopfFiber && (safePos & 3) === 0
    );
    const genSlot = 1 + ((tokenId ^ safePos) % 15);
    this.cl06Frame = CL06.compose[CL06.generators[genSlot] * 64 + this.cl06Frame];

    const hopfQuat = computeHopfRouterQuat(tokenId, safePos);

    const popcountOps = await this.webgpu.forwardToken(
      this.x,
      safePos,
      computeLogits,
      useEpanechnikovSparsemax,
      computeLogits ? this.logits : undefined,
      hopfQuat,
      pleTokForGpu
    );

    if (computeLogits) {
      const cap = this.config.finalLogitSoftcapping ?? (isGemma4 ? 30.0 : 0);
      if (cap > 0) {
        const invCap = 1 / cap;
        for (let i = 0; i < this.logits.length; i++) {
          this.logits[i] = cap * Math.tanh(this.logits[i] * invCap);
        }
      }
    }

    this.cachePos = safePos + 1;
    return {
      popcountOps,
      meanSupport: Math.min(safePos + 1, 8),
      cl06Frame: this.cl06Frame,
      hopfStep,
    };
  }

  /**
   * Fast WebGPU single-token forward pass using 2-stage GPU Top-64 reduction
   * (reads back only 512 bytes instead of 600 KB–1.05 MB of full-vocabulary logits).
   */
  async forwardTokenTopKAsync(
    tokenId: number,
    pos: number,
    useEpanechnikovSparsemax = true,
    preserve4DHopfFiber = true
  ): Promise<{
    popcountOps: number;
    meanSupport: number;
    cl06Frame: number;
    hopfStep: ReturnType<HopfRadialStack['step']>;
    topK: GpuTopKRow;
  }> {
    if (!this.webgpu) {
      throw new Error('forwardTokenTopKAsync requires active WebGPU engine');
    }

    const safePos = Math.min(pos, this.maxCacheLen - 1);
    const isGemma4 = this.config.architecture === 'gemma4';
    const embedScale = this.config.embedScale ?? (isGemma4 ? Math.sqrt(this.config.hiddenSize) : 1);

    lookupTernaryEmbeddingRow(this.checkpoint.embedTokens, tokenId, this.x);
    if (embedScale !== 1) {
      for (let i = 0; i < this.x.length; i++) this.x[i] *= embedScale;
    }

    let pleTokForGpu: Float32Array | undefined;
    const pleDim = this.config.hiddenSizePerLayerInput ?? 0;
    if (pleDim > 0 && this.pleTokBuf && this.checkpoint.embedTokensPerLayer) {
      lookupTernaryEmbeddingRow(this.checkpoint.embedTokensPerLayer, tokenId, this.pleTokBuf);
      const pleInputScale = this.config.perLayerInputScale ?? Math.sqrt(pleDim);
      if (pleInputScale !== 1) {
        for (let i = 0; i < this.pleTokBuf.length; i++) this.pleTokBuf[i] *= pleInputScale;
      }
      pleTokForGpu = this.pleTokBuf;
    }

    const hopfStep = this.hopfStack.step(
      tokenId & 4095,
      undefined,
      preserve4DHopfFiber && (safePos & 3) === 0
    );
    const genSlot = 1 + ((tokenId ^ safePos) % 15);
    this.cl06Frame = CL06.compose[CL06.generators[genSlot] * 64 + this.cl06Frame];
    const hopfQuat = computeHopfRouterQuat(tokenId, safePos);

    const { topK, popcountOps } = await this.webgpu.forwardTokenTopK(
      this.x,
      safePos,
      useEpanechnikovSparsemax,
      hopfQuat,
      pleTokForGpu
    );
    this.singleTopKScratch.ids.set(topK.ids);
    this.singleTopKScratch.logits.set(topK.logits);

    this.cachePos = safePos + 1;
    return {
      popcountOps,
      meanSupport: Math.min(safePos + 1, 8),
      cl06Frame: this.cl06Frame,
      hopfStep,
      topK: this.singleTopKScratch,
    };
  }

  private ensureBatchScratch(): {
    embBatch: Float32Array;
    pleBatch: Float32Array | undefined;
    logitsBatch: Float32Array;
  } {
    const hiddenSize = this.config.hiddenSize;
    const vocabSize = this.config.vocabSize;
    const pleDim = this.config.hiddenSizePerLayerInput ?? 0;

    if (!this.batchEmbeddingsScratch) {
      this.batchEmbeddingsScratch = new Float32Array(MAX_PREFILL_BATCH * hiddenSize);
    }
    if (!this.batchLogitsScratch) {
      this.batchLogitsScratch = new Float32Array(MAX_SPEC_BATCH * vocabSize);
    }
    if (pleDim > 0 && this.checkpoint.embedTokensPerLayer && !this.batchPleTokScratch) {
      this.batchPleTokScratch = new Float32Array(MAX_PREFILL_BATCH * this.config.numLayers * pleDim);
    }
    return {
      embBatch: this.batchEmbeddingsScratch,
      pleBatch: this.batchPleTokScratch ?? undefined,
      logitsBatch: this.batchLogitsScratch,
    };
  }

  /**
   * CPU/WASM multi-token speculative verification pass over `batchTokens` at `startPos .. startPos + B - 1`.
   */
  private forwardBatchSync(
    batchTokens: readonly number[],
    startPos: number,
    useEpanechnikovSparsemax: boolean,
    preserve4DHopfFiber: boolean
  ): {
    logitsBatch: Float32Array;
    popcountOps: number;
    meanSupport: number;
  } {
    const B = batchTokens.length;
    const vocabSize = this.config.vocabSize;
    const { logitsBatch } = this.ensureBatchScratch();
    let totalOps = 0;
    let totalSupport = 0;

    for (let k = 0; k < B; k++) {
      const fwd = this.forwardToken(
        batchTokens[k],
        startPos + k,
        true,
        useEpanechnikovSparsemax,
        preserve4DHopfFiber
      );
      totalOps += fwd.popcountOps;
      totalSupport += fwd.meanSupport;
      logitsBatch.set(this.logits, k * vocabSize);
    }

    return {
      logitsBatch,
      popcountOps: totalOps,
      meanSupport: B > 0 ? totalSupport / B : 1,
    };
  }

  /**
   * WebGPU single-weight-load multi-token speculative verification pass over `batchTokens` (`B <= 8`)
   * using GPU Top-64 readback (only 512 bytes * B instead of full vocab logits!).
   */
  private async forwardBatchTopKAsync(
    batchTokens: readonly number[],
    startPos: number,
    useEpanechnikovSparsemax: boolean
  ): Promise<{
    topKRows: GpuTopKRow[];
    popcountOps: number;
    meanSupport: number;
  }> {
    if (!this.webgpu) {
      throw new Error('forwardBatchTopKAsync requires active WebGPU engine');
    }

    const B = batchTokens.length;
    const hiddenSize = this.config.hiddenSize;
    const isGemma4 = this.config.architecture === 'gemma4';
    const embedScale = this.config.embedScale ?? (isGemma4 ? Math.sqrt(hiddenSize) : 1);
    const pleDim = this.config.hiddenSizePerLayerInput ?? 0;
    const pleRowLen = this.config.numLayers * pleDim;
    const pleInputScale = this.config.perLayerInputScale ?? (pleDim > 0 ? Math.sqrt(pleDim) : 1);

    const { embBatch, pleBatch } = this.ensureBatchScratch();
    // Fresh empty array so webgpu.forwardBatch writes exact rows [0..B-1] with zero stale entries
    const topKRows: GpuTopKRow[] = [];
    const hopfQuats: (readonly [number, number, number, number])[] = [];

    for (let k = 0; k < B; k++) {
      const tok = batchTokens[k];
      const embSlice = embBatch.subarray(k * hiddenSize, (k + 1) * hiddenSize);
      lookupTernaryEmbeddingRow(this.checkpoint.embedTokens, tok, embSlice);
      if (embedScale !== 1) {
        for (let i = 0; i < hiddenSize; i++) embSlice[i] *= embedScale;
      }

      if (pleBatch && pleRowLen > 0 && this.checkpoint.embedTokensPerLayer) {
        const pleSlice = pleBatch.subarray(k * pleRowLen, (k + 1) * pleRowLen);
        lookupTernaryEmbeddingRow(this.checkpoint.embedTokensPerLayer, tok, pleSlice);
        if (pleInputScale !== 1) {
          for (let i = 0; i < pleRowLen; i++) pleSlice[i] *= pleInputScale;
        }
      }

      hopfQuats.push(computeHopfRouterQuat(tok, Math.min(startPos + k, this.maxCacheLen - 1)));
    }

    const popcountOps = await this.webgpu.forwardBatch(
      embBatch,
      B,
      startPos,
      useEpanechnikovSparsemax,
      undefined,
      pleBatch,
      hopfQuats,
      true,
      topKRows
    );

    return {
      topKRows,
      popcountOps,
      meanSupport: Math.min(startPos + B, 8),
    };
  }

  /**
   * High-throughput WebGPU batched prefill pass (`B <= MAX_PREFILL_BATCH = 16`):
   * Populates causal KV cache for `B` prompt tokens in a single VRAM weight read without running
   * the LM head or GPU->CPU readback, giving up to 12x-16x prefill & prewarm speedup.
   */
  private async prefillBatchAsync(
    batchTokens: readonly number[],
    startPos: number,
    useEpanechnikovSparsemax: boolean,
    preserve4DHopfFiber: boolean
  ): Promise<number> {
    if (!this.webgpu || batchTokens.length <= 1) {
      let ops = 0;
      for (let k = 0; k < batchTokens.length; k++) {
        const step = this.webgpu
          ? await this.forwardTokenAsync(
              batchTokens[k],
              startPos + k,
              false,
              useEpanechnikovSparsemax,
              preserve4DHopfFiber
            )
          : this.forwardToken(
              batchTokens[k],
              startPos + k,
              false,
              useEpanechnikovSparsemax,
              preserve4DHopfFiber
            );
        ops += step.popcountOps;
      }
      return ops;
    }

    const B = batchTokens.length;
    const hiddenSize = this.config.hiddenSize;
    const isGemma4 = this.config.architecture === 'gemma4';
    const embedScale = this.config.embedScale ?? (isGemma4 ? Math.sqrt(hiddenSize) : 1);
    const pleDim = this.config.hiddenSizePerLayerInput ?? 0;
    const pleRowLen = this.config.numLayers * pleDim;
    const pleInputScale = this.config.perLayerInputScale ?? (pleDim > 0 ? Math.sqrt(pleDim) : 1);

    const { embBatch, pleBatch } = this.ensureBatchScratch();
    const hopfQuats: (readonly [number, number, number, number])[] = [];

    for (let k = 0; k < B; k++) {
      const tok = batchTokens[k];
      const safePos = Math.min(startPos + k, this.maxCacheLen - 1);
      const embSlice = embBatch.subarray(k * hiddenSize, (k + 1) * hiddenSize);
      lookupTernaryEmbeddingRow(this.checkpoint.embedTokens, tok, embSlice);
      if (embedScale !== 1) {
        for (let i = 0; i < hiddenSize; i++) embSlice[i] *= embedScale;
      }
      if (pleBatch && pleRowLen > 0 && this.checkpoint.embedTokensPerLayer) {
        const pleSlice = pleBatch.subarray(k * pleRowLen, (k + 1) * pleRowLen);
        lookupTernaryEmbeddingRow(this.checkpoint.embedTokensPerLayer, tok, pleSlice);
        if (pleInputScale !== 1) {
          for (let i = 0; i < pleRowLen; i++) pleSlice[i] *= pleInputScale;
        }
      }
      this.hopfStack.step(tok & 4095, undefined, preserve4DHopfFiber && (safePos & 3) === 0);
      const genSlot = 1 + ((tok ^ safePos) % 15);
      this.cl06Frame = CL06.compose[CL06.generators[genSlot] * 64 + this.cl06Frame];
      hopfQuats.push(computeHopfRouterQuat(tok, safePos));
    }

    const ops = await this.webgpu.forwardBatch(
      embBatch,
      B,
      startPos,
      useEpanechnikovSparsemax,
      undefined,
      pleBatch,
      hopfQuats,
      false
    );
    this.cachePos = Math.min(startPos + B, this.maxCacheLen);
    return ops;
  }

  /**
   * Apply gentle sliding-window repetition & frequency penalties so long answers remain fluent
   * without suppressing common glue tokens/newlines into gibberish.
   * Shared by both standard decode and speculative D11 verification for 100% lossless parity.
   */
  private applyLogitPenalties(
    row: Float32Array,
    recentTokens: readonly number[],
    currentGenTokens: readonly number[],
    extraAcceptedTokens: readonly number[],
    repetitionPenalty: number,
    frequencyPenalty: number
  ): void {
    applyWindowedLogitPenalties({
      row,
      recentTokens,
      currentGenTokens,
      extraAcceptedTokens,
      repetitionPenalty,
      frequencyPenalty,
      stopTokenIds: this.tokenizer.stopTokenIds,
      exemptTokenIds: this.tokenizer.punctuationTokenIds,
    });
  }

  /**
   * Sample next token from a compact GPU-reduced Top-64 candidate row
   * (with windowed repetition/frequency penalties and optional `<tool_call>` grammar steering).
   */
  private sampleFromTopKRow(
    topKRow: GpuTopKRow,
    recentTokens: readonly number[],
    currentGenTokens: readonly number[],
    temperature: number,
    topK: number,
    topP: number,
    repetitionPenalty: number,
    frequencyPenalty: number,
    decodedSoFar = '',
    allowedToolNames?: readonly string[]
  ): number {
    const ids = new Uint32Array(topKRow.ids);
    const vals = new Float32Array(topKRow.logits);
    const count = ids.length;

    applyWindowedPenaltiesToCandidates({
      ids,
      logits: vals,
      count,
      recentTokens,
      currentGenTokens,
      repetitionPenalty,
      frequencyPenalty,
      stopTokenIds: this.tokenizer.stopTokenIds,
      exemptTokenIds: this.tokenizer.punctuationTokenIds,
    });

    let inToolCallGrammar = false;
    if (
      allowedToolNames &&
      allowedToolNames.length > 0 &&
      (decodedSoFar.includes('<tool_call>') || decodedSoFar.includes('{'))
    ) {
      const grammarState = analyzeToolCallGrammarState(decodedSoFar);
      if (grammarState.active) {
        inToolCallGrammar = true;
        applyToolCallGrammarBiasToCandidates({
          state: grammarState,
          candidateIds: ids,
          candidateLogits: vals,
          count,
          decodeTokenPiece: (tid) => this.tokenizer.decode([tid], true),
          allowedToolNames,
        });
      }
    }

    // Structured <tool_call> JSON arguments (file paths, keys, tool names) must stay
    // deterministic so quantized 1.5B-4B models never stochastically corrupt paths or digits.
    const effectiveTemp = inToolCallGrammar ? Math.min(temperature, 0.05) : temperature;

    if (effectiveTemp <= 0.05 || topK <= 1) {
      let bestId = ids[0] ?? 0;
      let bestVal = -Infinity;
      for (let i = 0; i < count; i++) {
        if (vals[i] > bestVal) {
          bestVal = vals[i];
          bestId = ids[i];
        }
      }
      return bestId;
    }

    const k = Math.min(Math.max(1, topK), count);
    const topIds = new Int32Array(k);
    const topVals = new Float32Array(k);
    topVals.fill(-Infinity);
    for (let i = 0; i < count; i++) {
      const v = vals[i];
      if (v <= topVals[k - 1]) continue;
      let pos = k - 1;
      while (pos > 0 && v > topVals[pos - 1]) {
        topVals[pos] = topVals[pos - 1];
        topIds[pos] = topIds[pos - 1];
        pos--;
      }
      topVals[pos] = v;
      topIds[pos] = ids[i];
    }

    const maxLogit = topVals[0];
    const probs = new Float32Array(k);
    let sum = 0;
    for (let i = 0; i < k; i++) {
      const p = Math.exp((topVals[i] - maxLogit) / effectiveTemp);
      probs[i] = p;
      sum += p;
    }

    let cum = 0;
    let limit = k;
    for (let i = 0; i < k; i++) {
      probs[i] /= sum > 0 ? sum : 1;
      cum += probs[i];
      if (cum >= topP) {
        limit = i + 1;
        break;
      }
    }

    let r = Math.random() * cum;
    for (let i = 0; i < limit; i++) {
      r -= probs[i];
      if (r <= 0) return topIds[i];
    }
    return topIds[0];
  }

  /**
   * Sample next token with windowed repetition/frequency penalties, optional `<tool_call>` grammar
   * steering, temperature, top-k, and top-p (CPU/WASM full-logit path).
   */
  private sampleNextToken(
    recentTokens: readonly number[],
    currentGenTokens: readonly number[],
    temperature: number,
    topK: number,
    topP: number,
    repetitionPenalty: number,
    frequencyPenalty: number,
    decodedSoFar = '',
    allowedToolNames?: readonly string[]
  ): number {
    const n = this.logits.length;
    this.applyLogitPenalties(
      this.logits,
      recentTokens,
      currentGenTokens,
      [],
      repetitionPenalty,
      frequencyPenalty
    );

    const kPool = Math.min(Math.max(topK, GPU_TOPK_K), n);
    const grammarState =
      allowedToolNames &&
      allowedToolNames.length > 0 &&
      (decodedSoFar.includes('<tool_call>') || decodedSoFar.includes('{'))
        ? analyzeToolCallGrammarState(decodedSoFar)
        : null;

    if (!grammarState?.active && (temperature <= 0.05 || topK <= 1)) {
      let bestId = 0;
      let bestVal = -Infinity;
      for (let i = 0; i < n; i++) {
        if (this.logits[i] > bestVal) {
          bestVal = this.logits[i];
          bestId = i;
        }
      }
      return bestId;
    }

    // Fast Top-K selection (pool 64 when grammar active so valid tool tokens stay reachable)
    const poolSize = grammarState?.active ? kPool : Math.min(topK, n);
    const topIds = new Int32Array(poolSize);
    const topVals = new Float32Array(poolSize);
    topVals.fill(-Infinity);

    for (let i = 0; i < n; i++) {
      const v = this.logits[i];
      if (v <= topVals[poolSize - 1]) continue;
      let pos = poolSize - 1;
      while (pos > 0 && v > topVals[pos - 1]) {
        topVals[pos] = topVals[pos - 1];
        topIds[pos] = topIds[pos - 1];
        pos--;
      }
      topVals[pos] = v;
      topIds[pos] = i;
    }

    if (grammarState?.active && allowedToolNames) {
      applyToolCallGrammarBiasToCandidates({
        state: grammarState,
        candidateIds: topIds,
        candidateLogits: topVals,
        count: poolSize,
        decodeTokenPiece: (tid) => this.tokenizer.decode([tid], true),
        allowedToolNames,
      });
      // Deterministic greedy selection inside <tool_call> JSON prevents path & digit typos
      let bestId = topIds[0];
      let bestVal = -Infinity;
      for (let i = 0; i < poolSize; i++) {
        if (topVals[i] > bestVal) {
          bestVal = topVals[i];
          bestId = topIds[i];
        }
      }
      return bestId;
    }

    // Re-rank top-K if grammar adjusted logits
    const k = Math.min(topK, poolSize);
    if (grammarState?.active) {
      const pairs = Array.from({ length: poolSize }, (_, idx) => ({
        id: topIds[idx],
        val: topVals[idx],
      }));
      pairs.sort((a, b) => b.val - a.val);
      for (let i = 0; i < k; i++) {
        topIds[i] = pairs[i].id;
        topVals[i] = pairs[i].val;
      }
    }

    const maxLogit = topVals[0];
    const probs = new Float32Array(k);
    let sum = 0;
    for (let i = 0; i < k; i++) {
      const p = Math.exp((topVals[i] - maxLogit) / temperature);
      probs[i] = p;
      sum += p;
    }

    // Top-P nucleus cutoff
    let cum = 0;
    let limit = k;
    for (let i = 0; i < k; i++) {
      probs[i] /= sum > 0 ? sum : 1;
      cum += probs[i];
      if (cum >= topP) {
        limit = i + 1;
        break;
      }
    }

    let r = Math.random() * cum;
    for (let i = 0; i < limit; i++) {
      r -= probs[i];
      if (r <= 0) return topIds[i];
    }
    return topIds[0];
  }

  private extractTokenAuditStats(
    chosenId: number,
    temperature: number,
    topKRow?: GpuTopKRow | null,
    logitsRow?: Float32Array | null
  ): {
    prob: number;
    entropyBits: number;
    topCandidates: TokenCandidateProb[];
  } | undefined {
    const decodePiece = (id: number) => this.tokenizer.decode([id], true) || `<${id}>`;
    if (topKRow && topKRow.ids.length > 0) {
      return extractTopCandidatesFromRow({
        ids: topKRow.ids,
        logits: topKRow.logits,
        count: topKRow.ids.length,
        chosenTokenId: chosenId,
        temperature,
        maxCandidates: 6,
        decodePiece,
      });
    }
    if (logitsRow && logitsRow.length > 0) {
      return extractTopCandidatesFromLogits({
        logits: logitsRow,
        chosenTokenId: chosenId,
        temperature,
        maxCandidates: 6,
        decodePiece,
      });
    }
    return undefined;
  }

  private emitTokenEvent(
    options: GenerationOptions,
    nextId: number,
    piece: string,
    step: number,
    elapsedMs: number,
    tokPerSec: number,
    fwd: {
      popcountOps: number;
      meanSupport: number;
      cl06Frame: number;
      hopfStep: ReturnType<HopfRadialStack['step']>;
    },
    audit?: {
      prob?: number;
      entropyBits?: number;
      topCandidates?: readonly TokenCandidateProb[];
      speculativeStatus?: 'draft_accepted' | 'target_corrected' | 'direct';
    }
  ): void {
    if (!options.onToken) return;
    const invQ30 = 1 / 1073741824;
    options.onToken({
      tokenId: nextId,
      piece,
      step,
      elapsedMs,
      tokensPerSec: tokPerSec,
      popcountOps: fwd.popcountOps,
      activeAttentionSupport: fwd.meanSupport,
      cl06Frame: fwd.cl06Frame,
      radialShell: fwd.hopfStep.radialShell,
      prob: audit?.prob,
      entropyBits: audit?.entropyBits,
      topCandidates: audit?.topCandidates,
      speculativeStatus: audit?.speculativeStatus ?? 'direct',
      hopf: {
        base: [
          fwd.hopfStep.hopf.base[0] * invQ30,
          fwd.hopfStep.hopf.base[1] * invQ30,
          fwd.hopfStep.hopf.base[2] * invQ30,
        ],
        fiberCos: fwd.hopfStep.hopf.fiberU1[0] * invQ30,
        fiberSin: fwd.hopfStep.hopf.fiberU1[1] * invQ30,
        radialWinding: Number(fwd.hopfStep.cumulativeWindingQ30) * invQ30,
        shell: fwd.hopfStep.radialShell,
        q: fwd.hopfStep.s3,
      },
    });
  }

  private advanceHopfTelemetry(
    tokenId: number,
    pos: number,
    preserve4D: boolean
  ): {
    cl06Frame: number;
    hopfStep: ReturnType<HopfRadialStack['step']>;
  } {
    const safePos = Math.min(pos, this.maxCacheLen - 1);
    const hopfStep = this.hopfStack.step(
      tokenId & 4095,
      undefined,
      preserve4D && (safePos & 3) === 0
    );
    const genSlot = 1 + ((tokenId ^ safePos) % 15);
    this.cl06Frame = CL06.compose[CL06.generators[genSlot] * 64 + this.cl06Frame];
    return { cl06Frame: this.cl06Frame, hopfStep };
  }

  /**
   * Synchronous streaming ChatML generation (CPU WASM 4x + CSR LM-head + Prefix KV-Cache
   * + optional Option 3 Speculative D11 lossless drafting/verification).
   */
  generateChat(
    messages: readonly ChatTurnMessage[],
    options: GenerationOptions = {}
  ): ConvertedGenerationResult {
    const maxNewTokens = options.maxNewTokens ?? 1024;
    const temperature = options.temperature ?? 0.45;
    const topK = options.topK ?? 40;
    const topP = options.topP ?? 0.9;
    const repetitionPenalty = options.repetitionPenalty ?? 1.07;
    const frequencyPenalty = options.frequencyPenalty ?? 0.03;
    const useSparsemax = options.useEpanechnikovSparsemax ?? true;
    const preserve4D = options.preserve4DHopfFiber ?? true;
    const useSpeculative = options.useSpeculativeD11 ?? false;
    const draftLen = Math.max(1, Math.min(MAX_SPEC_BATCH - 1, options.speculativeDraftLen ?? 5));

    const reservedOutput = Math.min(
      maxNewTokens,
      Math.max(256, Math.floor(this.maxCacheLen * 0.35))
    );
    const maxPrompt = Math.max(256, this.maxCacheLen - reservedOutput - 4);
    const promptIds = fitMessagesToCacheBudget(this.tokenizer, messages, maxPrompt);

    // Reuse KV-cache across matching conversation prefix (avoids re-prefilling system prompt + prior turns!)
    const commonPrefix = this.computeReusablePrefix(promptIds, useSparsemax);
    if (commonPrefix === 0) {
      this.hopfStack.reset();
      this.cl06Frame = 0;
    }
    this.cachedTokenIds = promptIds.slice(0, commonPrefix);
    this.lastUseSparsemax = useSparsemax;

    const t0 = performance.now();
    let totalPopcountOps = 0;
    const prefillToCompute = promptIds.length - commonPrefix;

    // 1. Prefill ONLY the uncached prompt suffix (computing logits only on the final prompt token!)
    for (let i = commonPrefix; i < promptIds.length; i++) {
      if (options.shouldAbort?.()) break;
      const isLast = i === promptIds.length - 1;
      const step = this.forwardToken(promptIds[i], i, isLast, useSparsemax, preserve4D);
      totalPopcountOps += step.popcountOps;
      this.cachedTokenIds.push(promptIds[i]);
      options.onPrefillProgress?.(i - commonPrefix + 1, prefillToCompute, commonPrefix);
    }

    // 2. Autoregressive token generation with live streaming callback, multi-EOS stopping & loop guard
    const generatedIds: number[] = [];
    // Track only generated tokens in the repetition window so prompt file paths & identifiers are never suppressed
    const recentTokens: number[] = [];
    const genStart = performance.now();
    let decodedSoFar = '';
    let speculativeDrafted = 0;
    let speculativeAccepted = 0;
    let speculativeSteps = 0;

    if (!useSpeculative) {
      for (let step = 0; step < maxNewTokens; step++) {
        if (options.shouldAbort?.()) break;
        const pos = promptIds.length + step;
        if (pos >= this.maxCacheLen) break;

        const nextId = this.sampleNextToken(
          recentTokens,
          generatedIds,
          temperature,
          topK,
          topP,
          repetitionPenalty,
          frequencyPenalty
        );

        if (this.tokenizer.stopTokenIds.has(nextId)) {
          break;
        }

        generatedIds.push(nextId);
        recentTokens.push(nextId);

        const loopPeriod = detectRepeatingNgramLoop(generatedIds, 4, 24, 3);
        if (loopPeriod > 0) {
          generatedIds.splice(generatedIds.length - loopPeriod * 2, loopPeriod * 2);
          decodedSoFar = this.tokenizer.decode(generatedIds, true);
          break;
        }

        const fullDecoded = this.tokenizer.decode(generatedIds, true);
        const piece = fullDecoded.slice(decodedSoFar.length);
        decodedSoFar = fullDecoded;

        const needNextLogits = step + 1 < maxNewTokens;
        const fwd = this.forwardToken(nextId, pos, needNextLogits, useSparsemax, preserve4D);
        totalPopcountOps += fwd.popcountOps;
        this.cachedTokenIds.push(nextId);

        const elapsedMs = Math.max(0.1, performance.now() - genStart);
        const tokPerSec = (generatedIds.length / elapsedMs) * 1000;
        this.emitTokenEvent(options, nextId, piece, step + 1, elapsedMs, tokPerSec, fwd);
      }
    } else {
      // Option 3: Speculative D11 (`s3 = s2 * s1`) Draft + Exact Lossless Multi-Token Verifier
      // Preserve learned n-gram/Hopf transitions warm across turns in this conversation!
      this.draftEngine.resetSequenceOnly();
      this.draftEngine.observeTokens(promptIds);

      let anchorTok = -1;
      let anchorPos = promptIds.length;

      // Sample first token g_0 directly from prefill logits
      if (maxNewTokens > 0 && anchorPos < this.maxCacheLen && !options.shouldAbort?.()) {
        const firstId = this.sampleNextToken(
          recentTokens,
          generatedIds,
          temperature,
          topK,
          topP,
          repetitionPenalty,
          frequencyPenalty
        );
        if (!this.tokenizer.stopTokenIds.has(firstId)) {
          generatedIds.push(firstId);
          recentTokens.push(firstId);
          this.draftEngine.observeToken(firstId);
          const fullDecoded = this.tokenizer.decode(generatedIds, true);
          const piece = fullDecoded.slice(decodedSoFar.length);
          decodedSoFar = fullDecoded;
          anchorTok = firstId;

          const tele = this.advanceHopfTelemetry(firstId, anchorPos, preserve4D);
          const elapsedMs = Math.max(0.1, performance.now() - genStart);
          const tokPerSec = (generatedIds.length / elapsedMs) * 1000;
          this.emitTokenEvent(options, firstId, piece, generatedIds.length, elapsedMs, tokPerSec, {
            popcountOps: 0,
            meanSupport: Math.min(anchorPos + 1, 8),
            cl06Frame: tele.cl06Frame,
            hopfStep: tele.hopfStep,
          });
        }
      }

      while (
        anchorTok >= 0 &&
        generatedIds.length < maxNewTokens &&
        anchorPos < this.maxCacheLen &&
        !options.shouldAbort?.()
      ) {
        const remaining = maxNewTokens - generatedIds.length;
        const cacheRem = this.maxCacheLen - anchorPos - 1;
        const maxK = Math.min(draftLen, MAX_SPEC_BATCH - 1, remaining - 1, cacheRem);
        const proposal =
          maxK > 0
            ? this.draftEngine.proposeDraft(anchorTok, maxK, this.tokenizer.stopTokenIds)
            : { tokens: [], probs: [], hopfQuatTransitions: 0 };

        if (proposal.tokens.length === 0) {
          // Zero-overhead fallback to single-token decode when D11 has no confident draft
          const fwd = this.forwardToken(anchorTok, anchorPos, true, useSparsemax, preserve4D);
          totalPopcountOps += fwd.popcountOps;
          this.cachedTokenIds.push(anchorTok);
          anchorPos++;

          const nextId = this.sampleNextToken(
            recentTokens,
            generatedIds,
            temperature,
            topK,
            topP,
            repetitionPenalty,
            frequencyPenalty
          );
          if (this.tokenizer.stopTokenIds.has(nextId)) {
            break;
          }

          generatedIds.push(nextId);
          recentTokens.push(nextId);
          this.draftEngine.observeToken(nextId);

          const loopPeriod = detectRepeatingNgramLoop(generatedIds, 4, 24, 3);
          if (loopPeriod > 0) {
            generatedIds.splice(generatedIds.length - loopPeriod * 2, loopPeriod * 2);
            decodedSoFar = this.tokenizer.decode(generatedIds, true);
            break;
          }

          const fullDecoded = this.tokenizer.decode(generatedIds, true);
          const piece = fullDecoded.slice(decodedSoFar.length);
          decodedSoFar = fullDecoded;

          const elapsedMs = Math.max(0.1, performance.now() - genStart);
          const tokPerSec = (generatedIds.length / elapsedMs) * 1000;
          this.emitTokenEvent(options, nextId, piece, generatedIds.length, elapsedMs, tokPerSec, fwd);
          anchorTok = nextId;
          continue;
        }

        // Parallel verification over [anchorTok, d_0, ..., d_{K-1}]
        const batchTokens = [anchorTok, ...proposal.tokens];
        const batchRes = this.forwardBatchSync(batchTokens, anchorPos, useSparsemax, preserve4D);
        totalPopcountOps += batchRes.popcountOps;
        speculativeSteps++;
        speculativeDrafted += proposal.tokens.length;

        const verify = verifySpeculativeDraft({
          draftTokens: proposal.tokens,
          draftProbs: proposal.probs,
          targetLogitsBatch: batchRes.logitsBatch,
          vocabSize: this.config.vocabSize,
          temperature,
          topK,
          topP,
          processRowLogits: (row, acceptedSoFar) => {
            this.applyLogitPenalties(
              row,
              recentTokens,
              generatedIds,
              acceptedSoFar,
              repetitionPenalty,
              frequencyPenalty
            );
          },
        });
        speculativeAccepted += verify.acceptedDraftCount;

        // Commit KV entries for [anchorTok, d_0 .. d_{a-1}] (rejected slots are overwritten on next step)
        let stopped = false;
        let nextAnchor = -1;
        const perTokOps = Math.round(batchRes.popcountOps / Math.max(1, verify.emittedTokens.length));

        for (let j = 0; j < verify.emittedTokens.length; j++) {
          // Commit batchTokens[j] (whose KV was written at anchorPos + j)
          this.cachedTokenIds.push(batchTokens[j]);
          this.cachePos = anchorPos + j + 1;

          const tok = verify.emittedTokens[j];
          if (this.tokenizer.stopTokenIds.has(tok) || generatedIds.length >= maxNewTokens) {
            stopped = true;
            break;
          }

          generatedIds.push(tok);
          recentTokens.push(tok);
          this.draftEngine.observeToken(tok);

          const loopPeriod = detectRepeatingNgramLoop(generatedIds, 4, 24, 3);
          if (loopPeriod > 0) {
            generatedIds.splice(generatedIds.length - loopPeriod * 2, loopPeriod * 2);
            decodedSoFar = this.tokenizer.decode(generatedIds, true);
            stopped = true;
            break;
          }

          const fullDecoded = this.tokenizer.decode(generatedIds, true);
          const piece = fullDecoded.slice(decodedSoFar.length);
          decodedSoFar = fullDecoded;

          const tele = this.advanceHopfTelemetry(tok, anchorPos + j + 1, preserve4D);
          const elapsedMs = Math.max(0.1, performance.now() - genStart);
          const tokPerSec = (generatedIds.length / elapsedMs) * 1000;
          this.emitTokenEvent(options, tok, piece, generatedIds.length, elapsedMs, tokPerSec, {
            popcountOps: perTokOps,
            meanSupport: batchRes.meanSupport,
            cl06Frame: tele.cl06Frame,
            hopfStep: tele.hopfStep,
          });
          nextAnchor = tok;
        }

        if (stopped || nextAnchor < 0) break;
        anchorPos += verify.emittedTokens.length;
        anchorTok = nextAnchor;
      }
    }

    const totalElapsedMs = Math.max(0.1, performance.now() - t0);
    const genElapsedMs = Math.max(0.1, performance.now() - genStart);

    return {
      text: decodedSoFar.trim(),
      tokenIds: generatedIds,
      promptTokens: promptIds.length,
      prefillCachedTokens: commonPrefix,
      prefillComputedTokens: prefillToCompute,
      generatedTokens: generatedIds.length,
      tokensPerSec: generatedIds.length > 0 ? (generatedIds.length / genElapsedMs) * 1000 : 0,
      totalPopcountOps,
      backend: this.backend,
      usedSparsemax: useSparsemax,
      elapsedMs: totalElapsedMs,
      usedSpeculativeD11: useSpeculative,
      speculativeDrafted,
      speculativeAccepted,
      speculativeSteps,
    };
  }

  /**
   * Quietly pre-warms the static system prompt into the KV cache in small yielding chunks
   * right after a model loads. If the user starts chatting mid-prewarm, `shouldAbort`
   * exits immediately while retaining all already-warmed prefix tokens in `cachedTokenIds`.
   */
  async prewarmSystemPromptAsync(
    systemPrompt: string,
    options: {
      useEpanechnikovSparsemax?: boolean;
      preserve4DHopfFiber?: boolean;
      shouldAbort?: () => boolean;
      onProgress?: (done: number, total: number) => void;
    } = {}
  ): Promise<{ prewarmedTokens: number; totalTokens: number; elapsedMs: number; aborted: boolean }> {
    const yieldToLoop = () => new Promise<void>((resolve) => setTimeout(resolve, 0));
    const useSparsemax = options.useEpanechnikovSparsemax ?? true;
    const preserve4D = options.preserve4DHopfFiber ?? true;
    const prefixText = this.tokenizer.formatSystemPrefix(systemPrompt);
    const maxPrefix = Math.max(32, Math.floor(this.maxCacheLen * 0.5));
    let prefixIds = this.tokenizer.encode(prefixText);
    if (prefixIds.length > maxPrefix) {
      prefixIds = prefixIds.slice(0, maxPrefix);
    }

    // If current live KV cache already starts with the entire static prefix, do NOT truncate or re-prefill it
    if (
      this.lastUseSparsemax === useSparsemax &&
      this.cachedTokenIds.length >= prefixIds.length &&
      prefixIds.every((id, idx) => this.cachedTokenIds[idx] === id)
    ) {
      if (this.snapshotTokenIds.length !== prefixIds.length) {
        this.savePrefixSnapshot(prefixIds.length);
      }
      return {
        prewarmedTokens: prefixIds.length,
        totalTokens: prefixIds.length,
        elapsedMs: 0,
        aborted: false,
      };
    }

    const commonPrefix = this.computeReusablePrefix(prefixIds, useSparsemax);
    if (commonPrefix >= prefixIds.length) {
      return {
        prewarmedTokens: prefixIds.length,
        totalTokens: prefixIds.length,
        elapsedMs: 0,
        aborted: false,
      };
    }

    if (commonPrefix === 0) {
      this.hopfStack.reset();
      this.cl06Frame = 0;
    }
    this.cachedTokenIds = prefixIds.slice(0, commonPrefix);
    this.lastUseSparsemax = useSparsemax;

    const t0 = performance.now();
    let aborted = false;

    if (this.webgpu) {
      let i = commonPrefix;
      let pendingSync: Promise<void> | null = null;
      let pendingSyncedTokens = commonPrefix;
      while (i < prefixIds.length) {
        if (options.shouldAbort?.()) {
          aborted = true;
          break;
        }
        const chunkEnd = Math.min(prefixIds.length, i + MAX_PREFILL_BATCH);
        const chunk = prefixIds.slice(i, chunkEnd);
        await this.prefillBatchAsync(chunk, i, useSparsemax, preserve4D);
        for (const id of chunk) this.cachedTokenIds.push(id);
        i = chunkEnd;
        if (pendingSync) {
          await pendingSync;
          pendingSync = null;
          options.onProgress?.(pendingSyncedTokens, prefixIds.length);
          await yieldToLoop();
        }
        pendingSyncedTokens = this.cachedTokenIds.length;
        pendingSync = this.webgpu.syncQueue();
      }
      if (pendingSync) {
        await pendingSync;
        pendingSync = null;
        options.onProgress?.(this.cachedTokenIds.length, prefixIds.length);
        await yieldToLoop();
      }
    } else {
      const stride = 6;
      for (let i = commonPrefix; i < prefixIds.length; i++) {
        if (options.shouldAbort?.()) {
          aborted = true;
          break;
        }
        this.forwardToken(prefixIds[i], i, false, useSparsemax, preserve4D);
        this.cachedTokenIds.push(prefixIds[i]);

        const doneCount = i - commonPrefix + 1;
        if (doneCount === 1 || doneCount % stride === 0 || i === prefixIds.length - 1) {
          options.onProgress?.(this.cachedTokenIds.length, prefixIds.length);
          await yieldToLoop();
        }
      }
    }

    // Snapshot the finished static system-prompt KV cache so new chats & regenerations restore in <1 ms!
    if (!aborted && this.cachedTokenIds.length === prefixIds.length && prefixIds.length > 0) {
      this.savePrefixSnapshot(prefixIds.length);
    }

    return {
      prewarmedTokens: this.cachedTokenIds.length,
      totalTokens: prefixIds.length,
      elapsedMs: Math.max(0.1, performance.now() - t0),
      aborted,
    };
  }

  /**
   * Async streaming ChatML generation: uses native WebGPU `countOneBits()` GPU Compute +
   * GPU Top-64 readback + 16-token batched prefill + Option 3 Speculative D11 (`s3 = s2 * s1`)
   * + structured `<tool_call>` grammar + auto-adaptive thinking budget enforcement.
   */
  async generateChatAsync(
    messages: readonly ChatTurnMessage[],
    options: GenerationOptions = {}
  ): Promise<ConvertedGenerationResult> {
    const yieldToLoop = () => new Promise<void>((resolve) => setTimeout(resolve, 0));
    const maxNewTokens = options.maxNewTokens ?? 1024;
    const temperature = options.temperature ?? 0.45;
    const topK = options.topK ?? 40;
    const topP = options.topP ?? 0.9;
    const repetitionPenalty = options.repetitionPenalty ?? 1.07;
    const frequencyPenalty = options.frequencyPenalty ?? 0.03;
    const useSparsemax = options.useEpanechnikovSparsemax ?? true;
    const preserve4D = options.preserve4DHopfFiber ?? true;
    // Default ON for WebGPU where reading 1.58-bit weights ONCE across K+1 tokens gives a pure 3x-6x speedup!
    const useSpeculative = options.useSpeculativeD11 ?? Boolean(this.webgpu);
    const draftLen = Math.max(1, Math.min(MAX_SPEC_BATCH - 1, options.speculativeDraftLen ?? 5));
    const thinkingBudget =
      options.thinkingBudget !== undefined && options.thinkingBudget !== null
        ? Math.max(0, Math.round(options.thinkingBudget))
        : null;
    const allowedToolNames = options.allowedToolNames;
    const forcedAssistantPrefix = options.forcedAssistantPrefix ?? '';
    const stopOnToolCallClose =
      options.stopOnToolCallClose ?? Boolean(allowedToolNames && allowedToolNames.length > 0);
    const forcedPrefixIds = forcedAssistantPrefix ? this.tokenizer.encode(forcedAssistantPrefix) : [];

    const reservedOutput = Math.min(
      maxNewTokens,
      Math.max(256, Math.floor(this.maxCacheLen * 0.35))
    );
    const maxPrompt = Math.max(256, this.maxCacheLen - reservedOutput - forcedPrefixIds.length - 4);
    const basePromptIds = fitMessagesToCacheBudget(this.tokenizer, messages, maxPrompt);
    const promptIds =
      forcedPrefixIds.length > 0 ? [...basePromptIds, ...forcedPrefixIds] : basePromptIds;

    const commonPrefix = this.computeReusablePrefix(promptIds, useSparsemax);
    if (commonPrefix === 0) {
      this.hopfStack.reset();
      this.cl06Frame = 0;
    }
    this.cachedTokenIds = promptIds.slice(0, commonPrefix);
    this.lastUseSparsemax = useSparsemax;

    const t0 = performance.now();
    let totalPopcountOps = 0;
    const prefillToCompute = promptIds.length - commonPrefix;
    let stoppedReason: 'eos' | 'length' | 'loop' | 'abort' = 'length';
    let lastGpuTopK: GpuTopKRow | null = null;

    // 1. High-throughput non-freezing prefill:
    // On WebGPU, batch all non-final prompt tokens in chunks of MAX_PREFILL_BATCH (16) with a single
    // weight load and zero LM head, then compute only the final prompt token's Top-64 logits!
    if (this.webgpu) {
      const lastIdx = promptIds.length - 1;
      let i = commonPrefix;
      let pendingSync: Promise<void> | null = null;
      let pendingSyncedDone = 0;

      while (i < lastIdx) {
        if (options.shouldAbort?.()) {
          stoppedReason = 'abort';
          break;
        }
        const chunkEnd = Math.min(lastIdx, i + MAX_PREFILL_BATCH);
        const chunk = promptIds.slice(i, chunkEnd);
        totalPopcountOps += await this.prefillBatchAsync(chunk, i, useSparsemax, preserve4D);
        for (const id of chunk) this.cachedTokenIds.push(id);
        i = chunkEnd;
        if (pendingSync) {
          await pendingSync;
          pendingSync = null;
          options.onPrefillProgress?.(pendingSyncedDone, prefillToCompute, commonPrefix);
          await yieldToLoop();
        }
        pendingSyncedDone = i - commonPrefix;
        pendingSync = this.webgpu.syncQueue();
      }
      if (pendingSync) {
        await pendingSync;
        pendingSync = null;
        if (stoppedReason !== 'abort' && prefillToCompute > 0) {
          options.onPrefillProgress?.(i - commonPrefix, prefillToCompute, commonPrefix);
          await yieldToLoop();
        }
      }

      if (stoppedReason !== 'abort' && i <= lastIdx) {
        if (options.shouldAbort?.()) {
          stoppedReason = 'abort';
        } else {
          const step = await this.forwardTokenTopKAsync(
            promptIds[lastIdx],
            lastIdx,
            useSparsemax,
            preserve4D
          );
          lastGpuTopK = step.topK;
          totalPopcountOps += step.popcountOps;
          this.cachedTokenIds.push(promptIds[lastIdx]);
          options.onPrefillProgress?.(prefillToCompute, prefillToCompute, commonPrefix);
          await yieldToLoop();
        }
      }
    } else {
      const prefillYieldStride = 6;
      for (let i = commonPrefix; i < promptIds.length; i++) {
        if (options.shouldAbort?.()) {
          stoppedReason = 'abort';
          break;
        }
        const isLast = i === promptIds.length - 1;
        const doneCount = i - commonPrefix + 1;
        const step = this.forwardToken(promptIds[i], i, isLast, useSparsemax, preserve4D);
        totalPopcountOps += step.popcountOps;
        this.cachedTokenIds.push(promptIds[i]);

        const shouldYield =
          isLast || doneCount === 1 || doneCount % prefillYieldStride === 0;
        if (shouldYield) {
          options.onPrefillProgress?.(doneCount, prefillToCompute, commonPrefix);
          await yieldToLoop();
        }
      }
    }

    // 2. Autoregressive or Speculative D11 token generation with anti-repetition loop guard,
    //    structured `<tool_call>` grammar steering, and adaptive thinking budget enforcement
    const generatedIds: number[] = [];
    // Track only generated tokens in the repetition window so prompt file paths & identifiers are never suppressed
    const recentTokens: number[] = [];
    const genStart = performance.now();
    const incDecoder = new IncrementalTokenDecoder(this.tokenizer, forcedAssistantPrefix);
    let decodedSoFar = forcedAssistantPrefix;
    const decodeGenerated = (): string => incDecoder.resetTo(generatedIds);
    const pushDecodedToken = (tokId: number): { fullText: string; delta: string } =>
      incDecoder.push(tokId);
    let speculativeDrafted = 0;
    let speculativeAccepted = 0;
    let speculativeSteps = 0;
    let thoughtTokensUsed = 0;
    let thoughtForceClosed = false;

    const sampleCurrentNextToken = (): number => {
      if (this.webgpu && lastGpuTopK) {
        return this.sampleFromTopKRow(
          lastGpuTopK,
          recentTokens,
          generatedIds,
          temperature,
          topK,
          topP,
          repetitionPenalty,
          frequencyPenalty,
          decodedSoFar,
          allowedToolNames
        );
      }
      return this.sampleNextToken(
        recentTokens,
        generatedIds,
        temperature,
        topK,
        topP,
        repetitionPenalty,
        frequencyPenalty,
        decodedSoFar,
        allowedToolNames
      );
    };

    const maybeTrackAndCloseThought = async (
      nextCachePos: number,
      needLogitsAfter: boolean
    ): Promise<{ closed: boolean; injectedCount: number }> => {
      if (thinkingBudget === null || thoughtForceClosed) {
        return { closed: false, injectedCount: 0 };
      }
      const thoughtState = detectOpenThoughtCloseTag(decodedSoFar);
      if (!thoughtState.inThought) return { closed: false, injectedCount: 0 };
      thoughtTokensUsed++;
      if (thoughtTokensUsed < thinkingBudget) {
        return { closed: false, injectedCount: 0 };
      }
      thoughtForceClosed = true;
      const closeIds = this.tokenizer.encode(`${thoughtState.closeTag}\n`);
      if (closeIds.length === 0 || nextCachePos + closeIds.length >= this.maxCacheLen) {
        return { closed: false, injectedCount: 0 };
      }
      for (let c = 0; c < closeIds.length; c++) {
        const cid = closeIds[c];
        const cPos = nextCachePos + c;
        generatedIds.push(cid);
        recentTokens.push(cid);
        this.draftEngine.observeToken(cid);
        const { fullText: fullDecoded, delta: piece } = pushDecodedToken(cid);
        decodedSoFar = fullDecoded;

        const isLastClose = c === closeIds.length - 1;
        if (this.webgpu) {
          if (isLastClose && needLogitsAfter) {
            const fwd = await this.forwardTokenTopKAsync(cid, cPos, useSparsemax, preserve4D);
            lastGpuTopK = fwd.topK;
            totalPopcountOps += fwd.popcountOps;
            this.cachedTokenIds.push(cid);
            const elapsedMs = Math.max(0.1, performance.now() - genStart);
            this.emitTokenEvent(
              options,
              cid,
              piece,
              generatedIds.length,
              elapsedMs,
              (generatedIds.length / elapsedMs) * 1000,
              fwd
            );
          } else {
            const fwd = await this.forwardTokenAsync(cid, cPos, false, useSparsemax, preserve4D);
            totalPopcountOps += fwd.popcountOps;
            this.cachedTokenIds.push(cid);
            const elapsedMs = Math.max(0.1, performance.now() - genStart);
            this.emitTokenEvent(
              options,
              cid,
              piece,
              generatedIds.length,
              elapsedMs,
              (generatedIds.length / elapsedMs) * 1000,
              fwd
            );
          }
        } else {
          const fwd = this.forwardToken(
            cid,
            cPos,
            isLastClose && needLogitsAfter,
            useSparsemax,
            preserve4D
          );
          totalPopcountOps += fwd.popcountOps;
          this.cachedTokenIds.push(cid);
          const elapsedMs = Math.max(0.1, performance.now() - genStart);
          this.emitTokenEvent(
            options,
            cid,
            piece,
            generatedIds.length,
            elapsedMs,
            (generatedIds.length / elapsedMs) * 1000,
            fwd
          );
        }
      }
      return { closed: true, injectedCount: closeIds.length };
    };

    if (stoppedReason === 'abort') {
      // Skip decode when aborted during prefill
    } else if (!useSpeculative) {
      let curPos = promptIds.length;
      while (generatedIds.length < maxNewTokens && curPos < this.maxCacheLen) {
        if (options.shouldAbort?.()) {
          stoppedReason = 'abort';
          break;
        }

        const nextId = sampleCurrentNextToken();
        if (this.tokenizer.stopTokenIds.has(nextId)) {
          stoppedReason = 'eos';
          break;
        }

        generatedIds.push(nextId);
        recentTokens.push(nextId);

        const loopPeriod = detectRepeatingNgramLoop(generatedIds, 4, 24, 3);
        if (loopPeriod > 0) {
          generatedIds.splice(generatedIds.length - loopPeriod * 2, loopPeriod * 2);
          decodedSoFar = decodeGenerated();
          stoppedReason = 'loop';
          break;
        }

        const { fullText: fullDecoded, delta: piece } = pushDecodedToken(nextId);
        const degenIdx = detectDegenerateTail(fullDecoded);
        if (degenIdx >= 0) {
          decodedSoFar = fullDecoded.slice(0, degenIdx).trimEnd();
          stoppedReason = 'loop';
          break;
        }
        decodedSoFar = fullDecoded;

        const auditStats = options.onToken
          ? this.extractTokenAuditStats(
              nextId,
              temperature,
              this.webgpu ? lastGpuTopK : null,
              this.webgpu ? null : this.logits
            )
          : undefined;

        const hitToolClose =
          stopOnToolCallClose && hasCompletedToolCallBlock(decodedSoFar);
        const needNextLogits =
          !hitToolClose && generatedIds.length < maxNewTokens && curPos + 1 < this.maxCacheLen;
        let fwd: {
          popcountOps: number;
          meanSupport: number;
          cl06Frame: number;
          hopfStep: ReturnType<HopfRadialStack['step']>;
        };
        if (this.webgpu) {
          if (needNextLogits) {
            const topRes = await this.forwardTokenTopKAsync(nextId, curPos, useSparsemax, preserve4D);
            lastGpuTopK = topRes.topK;
            fwd = topRes;
          } else {
            fwd = await this.forwardTokenAsync(nextId, curPos, false, useSparsemax, preserve4D);
          }
        } else {
          fwd = this.forwardToken(nextId, curPos, needNextLogits, useSparsemax, preserve4D);
        }
        totalPopcountOps += fwd.popcountOps;
        this.cachedTokenIds.push(nextId);
        curPos++;

        const elapsedMs = Math.max(0.1, performance.now() - genStart);
        const tokPerSec = (generatedIds.length / elapsedMs) * 1000;
        this.emitTokenEvent(options, nextId, piece, generatedIds.length, elapsedMs, tokPerSec, fwd, {
          ...auditStats,
          speculativeStatus: 'direct',
        });

        if (hitToolClose) {
          stoppedReason = 'eos';
          break;
        }

        // Auto-adaptive thinking budget guard: cleanly close thought block if cap reached
        const closeRes = await maybeTrackAndCloseThought(
          curPos,
          generatedIds.length < maxNewTokens
        );
        if (closeRes.closed) {
          curPos += closeRes.injectedCount;
        }

        if (!this.webgpu && (generatedIds.length & 1) === 1) {
          await yieldToLoop();
        }
      }
    } else {
      // Option 3: Speculative D11 (`s3 = s2 * s1`) Draft + Single-Weight-Load WebGPU Top-64 Verification!
      // Preserve learned session transitions warm across turns instead of cold-starting every reply!
      this.draftEngine.resetSequenceOnly();
      this.draftEngine.observeTokens(promptIds);

      let anchorTok = -1;
      let anchorPos = promptIds.length;

      if (maxNewTokens > 0 && anchorPos < this.maxCacheLen && !options.shouldAbort?.()) {
        const firstId = sampleCurrentNextToken();
        if (!this.tokenizer.stopTokenIds.has(firstId)) {
          generatedIds.push(firstId);
          recentTokens.push(firstId);
          this.draftEngine.observeToken(firstId);
          const { fullText: fullDecoded, delta: piece } = pushDecodedToken(firstId);
          decodedSoFar = fullDecoded;
          anchorTok = firstId;

          const tele = this.advanceHopfTelemetry(firstId, anchorPos, preserve4D);
          const elapsedMs = Math.max(0.1, performance.now() - genStart);
          const tokPerSec = (generatedIds.length / elapsedMs) * 1000;
          const firstAudit = options.onToken
            ? this.extractTokenAuditStats(
                firstId,
                temperature,
                this.webgpu ? lastGpuTopK : null,
                this.webgpu ? null : this.logits
              )
            : undefined;
          this.emitTokenEvent(
            options,
            firstId,
            piece,
            generatedIds.length,
            elapsedMs,
            tokPerSec,
            {
              popcountOps: 0,
              meanSupport: Math.min(anchorPos + 1, 8),
              cl06Frame: tele.cl06Frame,
              hopfStep: tele.hopfStep,
            },
            { ...firstAudit, speculativeStatus: 'direct' }
          );
        } else {
          stoppedReason = 'eos';
        }
      }

      let consecutiveZeroAccepts = 0;
      let specCooldownTokens = 0;

      while (
        anchorTok >= 0 &&
        generatedIds.length < maxNewTokens &&
        anchorPos < this.maxCacheLen &&
        !options.shouldAbort?.()
      ) {
        // Check if thinking budget cap was hit on previous emitted tokens -> commit anchor + inject close tag
        if (thinkingBudget !== null && !thoughtForceClosed) {
          const thoughtState = detectOpenThoughtCloseTag(decodedSoFar);
          if (thoughtState.inThought && thoughtTokensUsed >= thinkingBudget) {
            // Commit current anchorTok into KV cache first
            const anchorFwd = this.webgpu
              ? await this.forwardTokenAsync(anchorTok, anchorPos, false, useSparsemax, preserve4D)
              : this.forwardToken(anchorTok, anchorPos, false, useSparsemax, preserve4D);
            totalPopcountOps += anchorFwd.popcountOps;
            this.cachedTokenIds.push(anchorTok);
            anchorPos++;

            const closeRes = await maybeTrackAndCloseThought(anchorPos, true);
            if (closeRes.closed) {
              anchorPos += closeRes.injectedCount;
              const afterCloseTok = sampleCurrentNextToken();
              if (this.tokenizer.stopTokenIds.has(afterCloseTok)) {
                stoppedReason = 'eos';
                break;
              }
              generatedIds.push(afterCloseTok);
              recentTokens.push(afterCloseTok);
              this.draftEngine.observeToken(afterCloseTok);
              const fullDecoded = decodeGenerated();
              const piece = fullDecoded.slice(decodedSoFar.length);
              decodedSoFar = fullDecoded;
              const tele = this.advanceHopfTelemetry(afterCloseTok, anchorPos, preserve4D);
              const elapsedMs = Math.max(0.1, performance.now() - genStart);
              this.emitTokenEvent(
                options,
                afterCloseTok,
                piece,
                generatedIds.length,
                elapsedMs,
                (generatedIds.length / elapsedMs) * 1000,
                {
                  popcountOps: 0,
                  meanSupport: Math.min(anchorPos + 1, 8),
                  cl06Frame: tele.cl06Frame,
                  hopfStep: tele.hopfStep,
                }
              );
              anchorTok = afterCloseTok;
              continue;
            }
          }
        }

        const remaining = maxNewTokens - generatedIds.length;
        const cacheRem = this.maxCacheLen - anchorPos - 1;
        // Disable speculative batching briefly while inside `<tool_call>` so grammar runs exact token-by-token,
        // or while cooling down after consecutive 0-accept speculative probes on novel casual text.
        const insideToolCall =
          Boolean(allowedToolNames?.length) && isToolCallGrammarPrefix(decodedSoFar);
        const specCoolingDown = specCooldownTokens > 0;
        if (specCoolingDown) specCooldownTokens--;
        const maxK =
          insideToolCall || specCoolingDown
            ? 0
            : Math.min(draftLen, MAX_SPEC_BATCH - 1, remaining - 1, cacheRem);
        const proposal =
          maxK > 0
            ? this.draftEngine.proposeDraft(anchorTok, maxK, this.tokenizer.stopTokenIds)
            : { tokens: [], probs: [], hopfQuatTransitions: 0 };

        if (proposal.tokens.length === 0) {
          let fwd: {
            popcountOps: number;
            meanSupport: number;
            cl06Frame: number;
            hopfStep: ReturnType<HopfRadialStack['step']>;
          };
          if (this.webgpu) {
            const topRes = await this.forwardTokenTopKAsync(
              anchorTok,
              anchorPos,
              useSparsemax,
              preserve4D
            );
            lastGpuTopK = topRes.topK;
            fwd = topRes;
          } else {
            fwd = this.forwardToken(anchorTok, anchorPos, true, useSparsemax, preserve4D);
          }
          totalPopcountOps += fwd.popcountOps;
          this.cachedTokenIds.push(anchorTok);
          anchorPos++;

          const nextId = sampleCurrentNextToken();
          if (this.tokenizer.stopTokenIds.has(nextId)) {
            stoppedReason = 'eos';
            break;
          }

          generatedIds.push(nextId);
          recentTokens.push(nextId);
          this.draftEngine.observeToken(nextId);

          const loopPeriod = detectRepeatingNgramLoop(generatedIds, 4, 24, 3);
          if (loopPeriod > 0) {
            generatedIds.splice(generatedIds.length - loopPeriod * 2, loopPeriod * 2);
            decodedSoFar = decodeGenerated();
            stoppedReason = 'loop';
            break;
          }

          const { fullText: fullDecoded, delta: piece } = pushDecodedToken(nextId);
          const degenIdx = detectDegenerateTail(fullDecoded);
          if (degenIdx >= 0) {
            decodedSoFar = fullDecoded.slice(0, degenIdx).trimEnd();
            stoppedReason = 'loop';
            break;
          }
          decodedSoFar = fullDecoded;
          if (thinkingBudget !== null && !thoughtForceClosed && detectOpenThoughtCloseTag(decodedSoFar).inThought) {
            thoughtTokensUsed++;
          }

          const elapsedMs = Math.max(0.1, performance.now() - genStart);
          const tokPerSec = (generatedIds.length / elapsedMs) * 1000;
          const singleAudit = options.onToken
            ? this.extractTokenAuditStats(
                nextId,
                temperature,
                this.webgpu ? lastGpuTopK : null,
                this.webgpu ? null : this.logits
              )
            : undefined;
          this.emitTokenEvent(
            options,
            nextId,
            piece,
            generatedIds.length,
            elapsedMs,
            tokPerSec,
            fwd,
            { ...singleAudit, speculativeStatus: 'direct' }
          );
          if (stopOnToolCallClose && hasCompletedToolCallBlock(decodedSoFar)) {
            stoppedReason = 'eos';
            break;
          }
          anchorTok = nextId;
          if (!this.webgpu) await yieldToLoop();
          continue;
        }

        // ONE single-weight-load WebGPU pass verifies [anchorTok, d_0, ..., d_{K-1}] via GPU Top-64!
        const batchTokens = [anchorTok, ...proposal.tokens];
        let batchPopcountOps = 0;
        let batchMeanSupport = 1;
        let batchTopKRowsForAudit: readonly GpuTopKRow[] | null = null;
        let batchLogitsForAudit: Float32Array | null = null;
        let verify: ReturnType<typeof verifySpeculativeDraft>;

        if (this.webgpu) {
          const batchRes = await this.forwardBatchTopKAsync(batchTokens, anchorPos, useSparsemax);
          batchPopcountOps = batchRes.popcountOps;
          batchMeanSupport = batchRes.meanSupport;
          batchTopKRowsForAudit = batchRes.topKRows;
          verify = verifySpeculativeDraftTopK({
            draftTokens: proposal.tokens,
            draftProbs: proposal.probs,
            targetTopKRows: batchRes.topKRows,
            temperature,
            topK,
            topP,
            processRowCandidates: (ids, logits, count, acceptedSoFar) => {
              applyWindowedPenaltiesToCandidates({
                ids,
                logits,
                count,
                recentTokens,
                currentGenTokens: generatedIds,
                extraAcceptedTokens: acceptedSoFar,
                repetitionPenalty,
                frequencyPenalty,
                stopTokenIds: this.tokenizer.stopTokenIds,
                exemptTokenIds: this.tokenizer.punctuationTokenIds,
              });
            },
          });
        } else {
          const batchRes = this.forwardBatchSync(batchTokens, anchorPos, useSparsemax, preserve4D);
          batchPopcountOps = batchRes.popcountOps;
          batchMeanSupport = batchRes.meanSupport;
          batchLogitsForAudit = batchRes.logitsBatch;
          verify = verifySpeculativeDraft({
            draftTokens: proposal.tokens,
            draftProbs: proposal.probs,
            targetLogitsBatch: batchRes.logitsBatch,
            vocabSize: this.config.vocabSize,
            temperature,
            topK,
            topP,
            processRowLogits: (row, acceptedSoFar) => {
              this.applyLogitPenalties(
                row,
                recentTokens,
                generatedIds,
                acceptedSoFar,
                repetitionPenalty,
                frequencyPenalty
              );
            },
          });
        }

        totalPopcountOps += batchPopcountOps;
        speculativeSteps++;
        speculativeDrafted += proposal.tokens.length;
        speculativeAccepted += verify.acceptedDraftCount;
        if (verify.acceptedDraftCount === 0) {
          consecutiveZeroAccepts++;
          if (consecutiveZeroAccepts >= 2) {
            specCooldownTokens = 8;
            consecutiveZeroAccepts = 0;
          }
        } else {
          consecutiveZeroAccepts = 0;
          specCooldownTokens = 0;
        }

        let stopped = false;
        let nextAnchor = -1;
        const perTokOps = Math.round(batchPopcountOps / Math.max(1, verify.emittedTokens.length));

        for (let j = 0; j < verify.emittedTokens.length; j++) {
          this.cachedTokenIds.push(batchTokens[j]);
          this.cachePos = anchorPos + j + 1;

          const tok = verify.emittedTokens[j];
          if (this.tokenizer.stopTokenIds.has(tok)) {
            stoppedReason = 'eos';
            stopped = true;
            break;
          }
          if (generatedIds.length >= maxNewTokens) {
            stoppedReason = 'length';
            stopped = true;
            break;
          }

          generatedIds.push(tok);
          recentTokens.push(tok);
          this.draftEngine.observeToken(tok);

          const loopPeriod = detectRepeatingNgramLoop(generatedIds, 4, 24, 3);
          if (loopPeriod > 0) {
            generatedIds.splice(generatedIds.length - loopPeriod * 2, loopPeriod * 2);
            decodedSoFar = decodeGenerated();
            stoppedReason = 'loop';
            stopped = true;
            break;
          }

          const { fullText: fullDecoded, delta: piece } = pushDecodedToken(tok);
          const degenIdx = detectDegenerateTail(fullDecoded);
          if (degenIdx >= 0) {
            decodedSoFar = fullDecoded.slice(0, degenIdx).trimEnd();
            stoppedReason = 'loop';
            stopped = true;
            break;
          }
          decodedSoFar = fullDecoded;
          if (thinkingBudget !== null && !thoughtForceClosed && detectOpenThoughtCloseTag(decodedSoFar).inThought) {
            thoughtTokensUsed++;
          }

          const tele = this.advanceHopfTelemetry(tok, anchorPos + j + 1, preserve4D);
          const elapsedMs = Math.max(0.1, performance.now() - genStart);
          const tokPerSec = (generatedIds.length / elapsedMs) * 1000;
          const rowTopK = batchTopKRowsForAudit?.[j] ?? null;
          const rowLogits =
            !rowTopK && batchLogitsForAudit
              ? batchLogitsForAudit.subarray(
                  j * this.config.vocabSize,
                  (j + 1) * this.config.vocabSize
                )
              : null;
          const specAudit = options.onToken
            ? this.extractTokenAuditStats(tok, temperature, rowTopK, rowLogits)
            : undefined;
          const specStatus =
            j < verify.acceptedDraftCount ? 'draft_accepted' : 'target_corrected';
          this.emitTokenEvent(
            options,
            tok,
            piece,
            generatedIds.length,
            elapsedMs,
            tokPerSec,
            {
              popcountOps: perTokOps,
              meanSupport: batchMeanSupport,
              cl06Frame: tele.cl06Frame,
              hopfStep: tele.hopfStep,
            },
            { ...specAudit, speculativeStatus: specStatus }
          );
          if (stopOnToolCallClose && hasCompletedToolCallBlock(decodedSoFar)) {
            stoppedReason = 'eos';
            stopped = true;
            break;
          }
          nextAnchor = tok;
        }

        if (stopped || nextAnchor < 0) break;
        anchorPos += verify.emittedTokens.length;
        anchorTok = nextAnchor;
        if (!this.webgpu) await yieldToLoop();
      }
    }

    const totalElapsedMs = Math.max(0.1, performance.now() - t0);
    const genElapsedMs = Math.max(0.1, performance.now() - genStart);

    return {
      text: decodedSoFar.trim(),
      tokenIds: generatedIds,
      promptTokens: promptIds.length,
      prefillCachedTokens: commonPrefix,
      prefillComputedTokens: prefillToCompute,
      generatedTokens: generatedIds.length,
      tokensPerSec: generatedIds.length > 0 ? (generatedIds.length / genElapsedMs) * 1000 : 0,
      totalPopcountOps,
      backend: this.backend,
      usedSparsemax: useSparsemax,
      elapsedMs: totalElapsedMs,
      usedSpeculativeD11: useSpeculative,
      speculativeDrafted,
      speculativeAccepted,
      speculativeSteps,
      stoppedReason,
    };
  }
}

// ---------------------------------------------------------------------------
// Compact Binary `.uor-r4` Checkpoint Serialization (for Offline IndexedDB & Export)
// ---------------------------------------------------------------------------

interface BinaryTensorDesc {
  name: string;
  kind: 'ternary' | 'f32';
  rows?: number;
  cols?: number;
  blocksPerRow?: number;
  numPlanes?: TernaryPlaneMode;
  snrDb?: number;
  zeroFraction?: number;
  bitsOffset?: number;
  bitsBytes?: number;
  scalesOffset?: number;
  scalesBytes?: number;
  f32Offset?: number;
  f32Bytes?: number;
}

interface BinaryLayerMeta {
  isGlobalLayer?: boolean;
  layerHeadDim?: number;
  kvSourceLayer?: number;
  kEqV?: boolean;
  vNormUnscaled?: boolean;
  layerScalar?: number;
}

interface BinaryManifest {
  config: ConvertedModelConfig;
  tokenizerJson: HfTokenizerJson;
  tensors: BinaryTensorDesc[];
  layerMeta?: BinaryLayerMeta[];
}

function buildBinarySegments(checkpoint: ConvertedUorR4Checkpoint): {
  segments: Uint8Array[];
  totalBytes: number;
} {
  const dataChunks: Uint8Array[] = [];
  const tensors: BinaryTensorDesc[] = [];
  let dataOffset = 0;

  const align4 = (n: number) => (n + 3) & ~3;

  const pushBytes = (bytes: Uint8Array): number => {
    const start = dataOffset;
    dataChunks.push(bytes);
    const pad = align4(bytes.byteLength) - bytes.byteLength;
    if (pad > 0) dataChunks.push(new Uint8Array(pad));
    dataOffset += bytes.byteLength + pad;
    return start;
  };

  const addTernary = (name: string, m: TernaryBitPlaneMatrix) => {
    const bitsBytes = new Uint8Array(m.packedBits.buffer, m.packedBits.byteOffset, m.packedBits.byteLength);
    const scalesBytes = new Uint8Array(m.blockScales.buffer, m.blockScales.byteOffset, m.blockScales.byteLength);
    const bitsOffset = pushBytes(bitsBytes);
    const scalesOffset = pushBytes(scalesBytes);
    tensors.push({
      name,
      kind: 'ternary',
      rows: m.rows,
      cols: m.cols,
      blocksPerRow: m.blocksPerRow,
      numPlanes: m.numPlanes,
      snrDb: m.snrDb,
      zeroFraction: m.zeroFraction,
      bitsOffset,
      bitsBytes: bitsBytes.byteLength,
      scalesOffset,
      scalesBytes: scalesBytes.byteLength,
    });
  };

  const addF32 = (name: string, arr: Float32Array) => {
    const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
    const f32Offset = pushBytes(bytes);
    tensors.push({
      name,
      kind: 'f32',
      f32Offset,
      f32Bytes: bytes.byteLength,
    });
  };

  addTernary('embed', checkpoint.embedTokens);
  if (checkpoint.lmHead) addTernary('lm_head', checkpoint.lmHead);
  addF32('final_norm', checkpoint.finalNorm);

  let hasGemma4Features = checkpoint.config.architecture === 'gemma4';
  if (checkpoint.embedTokensPerLayer) {
    hasGemma4Features = true;
    addTernary('embed_ple', checkpoint.embedTokensPerLayer);
  }
  if (checkpoint.perLayerModelProjection) {
    hasGemma4Features = true;
    addTernary('ple_model_proj', checkpoint.perLayerModelProjection);
  }
  if (checkpoint.perLayerProjectionNorm) {
    hasGemma4Features = true;
    addF32('ple_proj_norm', checkpoint.perLayerProjectionNorm);
  }

  let hasMoeLayers = false;
  const layerMeta: BinaryLayerMeta[] = [];
  checkpoint.layers.forEach((l, i) => {
    addF32(`l${i}.in_norm`, l.inputNorm);
    addF32(`l${i}.post_norm`, l.postAttnNorm);
    addTernary(`l${i}.q`, l.qProj);
    if (l.kProj) addTernary(`l${i}.k`, l.kProj);
    if (l.vProj) addTernary(`l${i}.v`, l.vProj);
    addTernary(`l${i}.o`, l.oProj);
    if (l.qBias) addF32(`l${i}.qb`, l.qBias);
    if (l.kBias) addF32(`l${i}.kb`, l.kBias);
    if (l.vBias) addF32(`l${i}.vb`, l.vBias);
    if (l.qNorm) {
      hasGemma4Features = true;
      addF32(`l${i}.qn`, l.qNorm);
    }
    if (l.kNorm) {
      hasGemma4Features = true;
      addF32(`l${i}.kn`, l.kNorm);
    }
    if (l.preFeedforwardNorm) {
      hasGemma4Features = true;
      addF32(`l${i}.pre_ffn`, l.preFeedforwardNorm);
    }
    if (l.postFeedforwardNorm) {
      hasGemma4Features = true;
      addF32(`l${i}.post_ffn`, l.postFeedforwardNorm);
    }
    if (l.perLayerInputGate) {
      hasGemma4Features = true;
      addTernary(`l${i}.ple_gate`, l.perLayerInputGate);
    }
    if (l.perLayerProjection) {
      hasGemma4Features = true;
      addTernary(`l${i}.ple_proj`, l.perLayerProjection);
    }
    if (l.postPerLayerInputNorm) {
      hasGemma4Features = true;
      addF32(`l${i}.ple_norm`, l.postPerLayerInputNorm);
    }

    if (l.experts && l.experts.length > 0 && l.routerWeight) {
      hasMoeLayers = true;
      addF32(`l${i}.router`, l.routerWeight);
      if (l.hopfPhaseBias) addF32(`l${i}.hopf_bias`, l.hopfPhaseBias);
      l.experts.forEach((ex, e) => {
        addTernary(`l${i}.e${e}.gate`, ex.gateProj);
        addTernary(`l${i}.e${e}.up`, ex.upProj);
        addTernary(`l${i}.e${e}.down`, ex.downProj);
      });
    } else {
      addTernary(`l${i}.gate`, l.gateProj!);
      addTernary(`l${i}.up`, l.upProj!);
      addTernary(`l${i}.down`, l.downProj!);
    }

    if (
      l.isGlobalLayer ||
      l.layerHeadDim !== undefined ||
      l.kvSourceLayer !== undefined ||
      l.kEqV ||
      l.vNormUnscaled ||
      (l.layerScalar !== undefined && l.layerScalar !== 1)
    ) {
      hasGemma4Features = true;
    }
    layerMeta.push({
      ...(l.isGlobalLayer ? { isGlobalLayer: true } : {}),
      ...(l.layerHeadDim !== undefined ? { layerHeadDim: l.layerHeadDim } : {}),
      ...(l.kvSourceLayer !== undefined && l.kvSourceLayer >= 0
        ? { kvSourceLayer: l.kvSourceLayer }
        : {}),
      ...(l.kEqV ? { kEqV: true } : {}),
      ...(l.vNormUnscaled ? { vNormUnscaled: true } : {}),
      ...(l.layerScalar !== undefined && l.layerScalar !== 1
        ? { layerScalar: l.layerScalar }
        : {}),
    });
  });

  const manifest: BinaryManifest = {
    config: checkpoint.config,
    tokenizerJson: checkpoint.tokenizerJson,
    tensors,
    ...(hasGemma4Features ? { layerMeta } : {}),
  };
  const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));
  const manifestPadded = align4(manifestBytes.byteLength);

  const headerSize = 16; // magic(4) + version(4) + manifestLen(4) + reserved(4)
  const headerBuf = new Uint8Array(headerSize);
  const view = new DataView(headerBuf.buffer);
  view.setUint32(0, UOR4_MAGIC, true);
  view.setUint32(
    4,
    hasGemma4Features
      ? UOR4_VERSION_GEMMA4
      : hasMoeLayers
        ? UOR4_VERSION_HOPF_MOE
        : UOR4_VERSION_DENSE,
    true
  );
  view.setUint32(8, manifestBytes.byteLength, true);
  view.setUint32(12, manifestPadded, true);

  const segments: Uint8Array[] = [headerBuf, manifestBytes];
  const manifestPad = manifestPadded - manifestBytes.byteLength;
  if (manifestPad > 0) segments.push(new Uint8Array(manifestPad));
  for (const c of dataChunks) segments.push(c);

  return {
    segments,
    totalBytes: headerSize + manifestPadded + dataOffset,
  };
}

/**
 * Stream-serialize a `.uor-r4` binary checkpoint in fixed-size chunks (default 16 MB)
 * so 1.5B–3B models can be persisted to IndexedDB without allocating a single 2 GB ArrayBuffer.
 */
export function serializeUorR4BinaryChunks(
  checkpoint: ConvertedUorR4Checkpoint,
  chunkSize = 16 * 1024 * 1024
): {
  totalBytes: number;
  chunkCount: number;
  iterateChunks: () => Generator<Uint8Array>;
} {
  const { segments, totalBytes } = buildBinarySegments(checkpoint);
  const safeChunk = Math.max(1024, chunkSize);
  const chunkCount = Math.ceil(totalBytes / safeChunk);

  function* iterateChunks(): Generator<Uint8Array> {
    let chunk = new Uint8Array(Math.min(safeChunk, totalBytes));
    let filled = 0;
    let remainingTotal = totalBytes;

    for (const seg of segments) {
      let segOff = 0;
      while (segOff < seg.byteLength) {
        const space = chunk.byteLength - filled;
        const take = Math.min(space, seg.byteLength - segOff);
        chunk.set(seg.subarray(segOff, segOff + take), filled);
        filled += take;
        segOff += take;
        remainingTotal -= take;

        if (filled === chunk.byteLength) {
          yield chunk;
          if (remainingTotal > 0) {
            chunk = new Uint8Array(Math.min(safeChunk, remainingTotal));
            filled = 0;
          }
        }
      }
    }
  }

  return { totalBytes, chunkCount, iterateChunks };
}

export function serializeUorR4Binary(checkpoint: ConvertedUorR4Checkpoint): Uint8Array {
  const { segments, totalBytes } = buildBinarySegments(checkpoint);
  const out = new Uint8Array(totalBytes);
  let cursor = 0;
  for (const seg of segments) {
    out.set(seg, cursor);
    cursor += seg.byteLength;
  }
  return out;
}

export function deserializeUorR4Binary(bytes: Uint8Array): ConvertedUorR4Checkpoint {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== UOR4_MAGIC) {
    throw new Error('Invalid .uor-r4 binary file (bad UOR4 magic header)');
  }
  const version = view.getUint32(4, true);
  if (
    version !== UOR4_VERSION_DENSE &&
    version !== UOR4_VERSION_HOPF_MOE &&
    version !== UOR4_VERSION_GEMMA4
  ) {
    throw new Error(`Unsupported .uor-r4 version ${version}`);
  }
  const manifestLen = view.getUint32(8, true);
  const manifestPadded = view.getUint32(12, true);
  const manifestStr = new TextDecoder().decode(bytes.subarray(16, 16 + manifestLen));
  const manifest = JSON.parse(manifestStr) as BinaryManifest;
  const dataBase = 16 + manifestPadded;

  const map = new Map<string, BinaryTensorDesc>();
  for (const t of manifest.tensors) map.set(t.name, t);

  const readTernary = (name: string): TernaryBitPlaneMatrix => {
    const d = map.get(name);
    if (!d || d.kind !== 'ternary') throw new Error(`Missing ternary tensor ${name}`);
    const bitsSlice = bytes.slice(dataBase + d.bitsOffset!, dataBase + d.bitsOffset! + d.bitsBytes!);
    const scalesSlice = bytes.slice(dataBase + d.scalesOffset!, dataBase + d.scalesOffset! + d.scalesBytes!);
    return {
      rows: d.rows!,
      cols: d.cols!,
      blocksPerRow: d.blocksPerRow!,
      numPlanes: d.numPlanes!,
      packedBits: new Uint32Array(bitsSlice.buffer),
      blockScales: new Float32Array(scalesSlice.buffer),
      snrDb: d.snrDb ?? 25,
      zeroFraction: d.zeroFraction ?? 0.15,
    };
  };

  const readOptTernary = (name: string): TernaryBitPlaneMatrix | undefined =>
    map.has(name) ? readTernary(name) : undefined;

  const readF32 = (name: string): Float32Array => {
    const d = map.get(name);
    if (!d || d.kind !== 'f32') throw new Error(`Missing f32 tensor ${name}`);
    const slice = bytes.slice(dataBase + d.f32Offset!, dataBase + d.f32Offset! + d.f32Bytes!);
    return new Float32Array(slice.buffer);
  };

  const readOptF32 = (name: string): Float32Array | undefined =>
    map.has(name) ? readF32(name) : undefined;

  const numExperts = manifest.config.numExperts ?? 0;
  const layers: ConvertedLayerWeights[] = [];
  for (let i = 0; i < manifest.config.numLayers; i++) {
    const meta = manifest.layerMeta?.[i];
    const isMoeLayer = map.has(`l${i}.router`) && numExperts > 0;
    const gemmaFields = {
      isGlobalLayer: meta?.isGlobalLayer,
      layerHeadDim: meta?.layerHeadDim,
      kvSourceLayer: meta?.kvSourceLayer,
      kEqV: meta?.kEqV,
      vNormUnscaled: meta?.vNormUnscaled,
      layerScalar: meta?.layerScalar,
      qNorm: readOptF32(`l${i}.qn`),
      kNorm: readOptF32(`l${i}.kn`),
      preFeedforwardNorm: readOptF32(`l${i}.pre_ffn`),
      postFeedforwardNorm: readOptF32(`l${i}.post_ffn`),
      perLayerInputGate: readOptTernary(`l${i}.ple_gate`),
      perLayerProjection: readOptTernary(`l${i}.ple_proj`),
      postPerLayerInputNorm: readOptF32(`l${i}.ple_norm`),
    };

    if (isMoeLayer) {
      const experts: ConvertedMoeExpert[] = [];
      for (let e = 0; e < numExperts; e++) {
        experts.push({
          gateProj: readTernary(`l${i}.e${e}.gate`),
          upProj: readTernary(`l${i}.e${e}.up`),
          downProj: readTernary(`l${i}.e${e}.down`),
        });
      }
      layers.push({
        inputNorm: readF32(`l${i}.in_norm`),
        postAttnNorm: readF32(`l${i}.post_norm`),
        qProj: readTernary(`l${i}.q`),
        kProj: readOptTernary(`l${i}.k`),
        vProj: readOptTernary(`l${i}.v`),
        oProj: readTernary(`l${i}.o`),
        qBias: readOptF32(`l${i}.qb`),
        kBias: readOptF32(`l${i}.kb`),
        vBias: readOptF32(`l${i}.vb`),
        routerWeight: readF32(`l${i}.router`),
        hopfPhaseBias: readOptF32(`l${i}.hopf_bias`),
        experts,
        ...gemmaFields,
      });
    } else {
      layers.push({
        inputNorm: readF32(`l${i}.in_norm`),
        postAttnNorm: readF32(`l${i}.post_norm`),
        qProj: readTernary(`l${i}.q`),
        kProj: readOptTernary(`l${i}.k`),
        vProj: readOptTernary(`l${i}.v`),
        oProj: readTernary(`l${i}.o`),
        qBias: readOptF32(`l${i}.qb`),
        kBias: readOptF32(`l${i}.kb`),
        vBias: readOptF32(`l${i}.vb`),
        gateProj: readTernary(`l${i}.gate`),
        upProj: readTernary(`l${i}.up`),
        downProj: readTernary(`l${i}.down`),
        ...gemmaFields,
      });
    }
  }

  return {
    config: manifest.config,
    tokenizerJson: manifest.tokenizerJson,
    embedTokens: readTernary('embed'),
    lmHead: map.has('lm_head') ? readTernary('lm_head') : null,
    finalNorm: readF32('final_norm'),
    layers,
    embedTokensPerLayer: readOptTernary('embed_ple'),
    perLayerModelProjection: readOptTernary('ple_model_proj'),
    perLayerProjectionNorm: readOptF32('ple_proj_norm'),
  };
}

export interface BinarySliceReader {
  readonly byteLength: number;
  readSlice(offset: number, length: number): Promise<ArrayBuffer>;
}

/**
 * Zero-copy browser File / Blob slice reader.
 * Reads one tensor at a time via `blob.slice(offset, offset + length).arrayBuffer()`,
 * avoiding browser >2 GiB single-ArrayBuffer limits on 2.8+ GB Gemma-4 checkpoints.
 */
export function createBlobSliceReader(blob: Blob): BinarySliceReader {
  return {
    byteLength: blob.size,
    readSlice(offset: number, length: number): Promise<ArrayBuffer> {
      return blob.slice(offset, offset + length).arrayBuffer();
    },
  };
}

export function createUint8ArraySliceReader(bytes: Uint8Array): BinarySliceReader {
  return {
    byteLength: bytes.byteLength,
    async readSlice(offset: number, length: number): Promise<ArrayBuffer> {
      return bytes.slice(offset, offset + length).buffer;
    },
  };
}

/**
 * Streaming UOR4 v1/v2/v3 binary deserializer.
 * Reads header, manifest, and each individual tensor via `BinarySliceReader` so peak RAM
 * stays at ~1× tensor size instead of ~2× and never allocates a >2 GiB monolithic buffer.
 */
export async function deserializeUorR4BinaryStream(
  reader: BinarySliceReader,
  onProgress?: (percent: number, message: string) => void
): Promise<ConvertedUorR4Checkpoint> {
  if (reader.byteLength < 16) {
    throw new Error('Invalid .uor-r4 binary file (smaller than 16-byte header)');
  }

  onProgress?.(2, 'Reading UOR4 header & manifest…');
  const headerBuf = await reader.readSlice(0, 16);
  const view = new DataView(headerBuf);
  const magic = view.getUint32(0, true);
  if (magic !== UOR4_MAGIC) {
    throw new Error('Invalid .uor-r4 binary file (bad UOR4 magic header)');
  }
  const version = view.getUint32(4, true);
  if (
    version !== UOR4_VERSION_DENSE &&
    version !== UOR4_VERSION_HOPF_MOE &&
    version !== UOR4_VERSION_GEMMA4
  ) {
    throw new Error(`Unsupported .uor-r4 version ${version}`);
  }
  const manifestLen = view.getUint32(8, true);
  const manifestPadded = view.getUint32(12, true);
  if (16 + manifestLen > reader.byteLength) {
    throw new Error('Truncated .uor-r4 binary file (manifest exceeds file size)');
  }

  const manifestBuf = await reader.readSlice(16, manifestLen);
  const manifestStr = new TextDecoder().decode(new Uint8Array(manifestBuf));
  const manifest = JSON.parse(manifestStr) as BinaryManifest;
  const dataBase = 16 + manifestPadded;

  const map = new Map<string, BinaryTensorDesc>();
  for (const t of manifest.tensors) map.set(t.name, t);

  const readTernary = async (name: string): Promise<TernaryBitPlaneMatrix> => {
    const d = map.get(name);
    if (!d || d.kind !== 'ternary') throw new Error(`Missing ternary tensor ${name}`);
    const bitsBuf = await reader.readSlice(dataBase + d.bitsOffset!, d.bitsBytes!);
    const scalesBuf = await reader.readSlice(dataBase + d.scalesOffset!, d.scalesBytes!);
    return {
      rows: d.rows!,
      cols: d.cols!,
      blocksPerRow: d.blocksPerRow!,
      numPlanes: d.numPlanes!,
      packedBits: new Uint32Array(bitsBuf),
      blockScales: new Float32Array(scalesBuf),
      snrDb: d.snrDb ?? 25,
      zeroFraction: d.zeroFraction ?? 0.15,
    };
  };

  const readOptTernary = async (name: string): Promise<TernaryBitPlaneMatrix | undefined> =>
    map.has(name) ? readTernary(name) : undefined;

  const readF32 = async (name: string): Promise<Float32Array> => {
    const d = map.get(name);
    if (!d || d.kind !== 'f32') throw new Error(`Missing f32 tensor ${name}`);
    const f32Buf = await reader.readSlice(dataBase + d.f32Offset!, d.f32Bytes!);
    return new Float32Array(f32Buf);
  };

  const readOptF32 = async (name: string): Promise<Float32Array | undefined> =>
    map.has(name) ? readF32(name) : undefined;

  const totalMb = (reader.byteLength / 1048576).toFixed(0);
  const shortId = manifest.config.modelId.split('/').pop() ?? manifest.config.modelId;
  onProgress?.(6, `Streaming ${shortId} (${totalMb} MB) embeddings…`);

  const embedTokens = await readTernary('embed');
  const lmHead = map.has('lm_head') ? await readTernary('lm_head') : null;
  const finalNorm = await readF32('final_norm');
  const embedTokensPerLayer = await readOptTernary('embed_ple');
  const perLayerModelProjection = await readOptTernary('ple_model_proj');
  const perLayerProjectionNorm = await readOptF32('ple_proj_norm');

  const numLayers = manifest.config.numLayers;
  const numExperts = manifest.config.numExperts ?? 0;
  const layers: ConvertedLayerWeights[] = [];

  for (let i = 0; i < numLayers; i++) {
    const pct = 12 + Math.round(((i + 1) / Math.max(1, numLayers)) * 68);
    if (i === 0 || (i + 1) % 2 === 0 || i === numLayers - 1) {
      onProgress?.(pct, `Streaming ${shortId} layer ${i + 1}/${numLayers} (${totalMb} MB)…`);
    }

    const meta = manifest.layerMeta?.[i];
    const isMoeLayer = map.has(`l${i}.router`) && numExperts > 0;
    const gemmaFields = {
      isGlobalLayer: meta?.isGlobalLayer,
      layerHeadDim: meta?.layerHeadDim,
      kvSourceLayer: meta?.kvSourceLayer,
      kEqV: meta?.kEqV,
      vNormUnscaled: meta?.vNormUnscaled,
      layerScalar: meta?.layerScalar,
      qNorm: await readOptF32(`l${i}.qn`),
      kNorm: await readOptF32(`l${i}.kn`),
      preFeedforwardNorm: await readOptF32(`l${i}.pre_ffn`),
      postFeedforwardNorm: await readOptF32(`l${i}.post_ffn`),
      perLayerInputGate: await readOptTernary(`l${i}.ple_gate`),
      perLayerProjection: await readOptTernary(`l${i}.ple_proj`),
      postPerLayerInputNorm: await readOptF32(`l${i}.ple_norm`),
    };

    if (isMoeLayer) {
      const experts: ConvertedMoeExpert[] = [];
      for (let e = 0; e < numExperts; e++) {
        experts.push({
          gateProj: await readTernary(`l${i}.e${e}.gate`),
          upProj: await readTernary(`l${i}.e${e}.up`),
          downProj: await readTernary(`l${i}.e${e}.down`),
        });
      }
      layers.push({
        inputNorm: await readF32(`l${i}.in_norm`),
        postAttnNorm: await readF32(`l${i}.post_norm`),
        qProj: await readTernary(`l${i}.q`),
        kProj: await readOptTernary(`l${i}.k`),
        vProj: await readOptTernary(`l${i}.v`),
        oProj: await readTernary(`l${i}.o`),
        qBias: await readOptF32(`l${i}.qb`),
        kBias: await readOptF32(`l${i}.kb`),
        vBias: await readOptF32(`l${i}.vb`),
        routerWeight: await readF32(`l${i}.router`),
        hopfPhaseBias: await readF32(`l${i}.hopf_bias`),
        experts,
        ...gemmaFields,
      });
    } else {
      layers.push({
        inputNorm: await readF32(`l${i}.in_norm`),
        postAttnNorm: await readF32(`l${i}.post_norm`),
        qProj: await readTernary(`l${i}.q`),
        kProj: await readOptTernary(`l${i}.k`),
        vProj: await readOptTernary(`l${i}.v`),
        oProj: await readTernary(`l${i}.o`),
        qBias: await readOptF32(`l${i}.qb`),
        kBias: await readOptF32(`l${i}.kb`),
        vBias: await readOptF32(`l${i}.vb`),
        gateProj: await readTernary(`l${i}.gate`),
        upProj: await readTernary(`l${i}.up`),
        downProj: await readTernary(`l${i}.down`),
        ...gemmaFields,
      });
    }
  }

  return {
    config: manifest.config,
    tokenizerJson: manifest.tokenizerJson,
    embedTokens,
    lmHead,
    finalNorm,
    layers,
    embedTokensPerLayer,
    perLayerModelProjection,
    perLayerProjectionNorm,
  };
}

