/**
 * Native UOR-R4 `.uor-lut` (v2–v9) Live Chat & API Inference Runner.
 *
 * Bridges real loaded `.uor-lut` binaries (both UORL v2–v8 bit-exact CPU models and
 * UORL v9 WebAssembly SIMD128 `i8x16.popcnt` models) directly into Studio Chat and
 * `/api/v1/chat/completions` with real token streaming, real measured tok/s, and
 * auditable OTel/UOR traces (zero fake fallbacks).
 */

import {
  decodeIdsHfBpe,
  encodeTextGreedyHfBpe,
  forwardStepExactUorlV2,
  forwardStepWithRepPenaltyUorlV2,
  type SimpleHfBpeTokenizer,
  type UorlV2Model,
  UorlV2RuntimeState,
} from './uorLutLoader.ts';
import {
  type UorlV9BrowserModel,
  UorlV9WasmRunner,
} from './uorLutWasmEngine.ts';
import type { OtelUorTrace } from './telemetry.ts';

export interface NativeUorlLoadedSession {
  readonly id: string;
  readonly filename: string;
  readonly version: number;
  readonly fileBytes: number;
  readonly archSummary: string;
  readonly trained?: boolean;
  readonly zeroSoftmax: true;
  readonly wasmSimdEnabled: boolean;
  readonly tokenizer: SimpleHfBpeTokenizer | null;
  readonly v2Model?: UorlV2Model;
  readonly v9Model?: UorlV9BrowserModel;
  readonly v9Runner?: UorlV9WasmRunner;
}

export interface NativeUorlGenerateOptions {
  readonly maxNewTokens?: number;
  readonly repPenaltyQ8?: number;
  readonly repWindow?: number;
  readonly signal?: AbortSignal;
  readonly onToken?: (piece: string, stats: {
    tokensGenerated: number;
    tokensPerSec: number;
    elapsedMs: number;
    cl06Frame: number;
    sparsemaxSupport: number;
    headBetaQ8?: readonly number[];
    headMemRms?: readonly number[];
  }) => void;
}

export interface NativeUorlGenerateResult {
  readonly text: string;
  readonly promptTokens: number;
  readonly completionTokens: number;
  readonly elapsedMs: number;
  readonly prefillMs: number;
  readonly decodeMs: number;
  readonly tokensPerSec: number;
  readonly prefillTokensPerSec: number;
  readonly trained: boolean;
  readonly backendLabel: string;
  readonly cl06Frame: number;
  readonly sparsemaxSupport: number;
  readonly headBetaQ8?: readonly number[];
  readonly headMemRms?: readonly number[];
  readonly trace: OtelUorTrace;
}

export function formatPromptWithTemplate(
  prompt: string,
  chatTemplate?: string
): string {
  const tpl = chatTemplate && chatTemplate.includes('{{prompt}}')
    ? chatTemplate
    : 'User: {{prompt}}\nAssistant:';
  return tpl.replace('{{prompt}}', prompt.trim());
}

function encodePromptToTokenIds(
  prompt: string,
  vocabSize: number,
  tokenizer: SimpleHfBpeTokenizer | null,
  chatTemplate?: string
): number[] {
  const formatted = formatPromptWithTemplate(prompt, chatTemplate);
  if (tokenizer) {
    const ids = encodeTextGreedyHfBpe(tokenizer, formatted);
    if (ids.length > 0) {
      return ids.map((id) => ((id % vocabSize) + vocabSize) % vocabSize);
    }
  }
  const bytes = new TextEncoder().encode(formatted);
  const ids: number[] = [];
  for (let i = 0; i < bytes.length; i++) {
    ids.push(((bytes[i] % vocabSize) + vocabSize) % vocabSize);
  }
  return ids.length > 0 ? ids : [1];
}

function decodeTokenPiece(
  tokenId: number,
  tokenizer: SimpleHfBpeTokenizer | null
): string {
  if (tokenizer) {
    return decodeIdsHfBpe(tokenizer, [tokenId]);
  }
  const byte = tokenId & 0xff;
  if (byte === 10 || (byte >= 32 && byte <= 126)) {
    return String.fromCharCode(byte);
  }
  return `<tok:${tokenId}>`;
}

function makeNativeTraceId(): string {
  const rand = Math.floor(Math.random() * 0xffffffff)
    .toString(16)
    .padStart(8, '0');
  return `uor-native-${Date.now().toString(16)}-${rand}`;
}

export async function generateNativeUorlReply(
  session: NativeUorlLoadedSession,
  prompt: string,
  opts: NativeUorlGenerateOptions = {}
): Promise<NativeUorlGenerateResult> {
  const maxNewTokens = Math.max(8, Math.min(256, opts.maxNewTokens ?? 64));
  const repPenaltyQ8 = opts.repPenaltyQ8 ?? 64;
  const repWindow = opts.repWindow ?? 24;
  const vocabSize = session.v9Model
    ? session.v9Model.header.vocabSize
    : session.v2Model
      ? session.v2Model.header.vocabSize
      : 256;

  const chatTemplate = session.v9Model?.manifest?.chatTemplate;
  const stopSequences = session.v9Model?.manifest?.stopSequences ?? ['\nUser:'];
  const promptIds = encodePromptToTokenIds(prompt, vocabSize, session.tokenizer, chatTemplate);
  const t0 = performance.now();
  let tPrefillEnd = t0;

  let generatedText = '';
  const generatedIds: number[] = [];
  let cl06Frame = 0;
  let sparsemaxSupport = 0;
  let latestHeadBetaQ8: number[] | undefined;
  let latestHeadMemRms: number[] | undefined;

  if (session.v9Model && session.v9Runner) {
    const runner = session.v9Runner;
    runner.reset();
    let nextTok = 1;
    for (let i = 0; i < promptIds.length; i++) {
      nextTok = runner.stepToken(promptIds[i]);
    }
    tPrefillEnd = performance.now();

    const recent: number[] = [];
    for (let step = 0; step < maxNewTokens; step++) {
      if (opts.signal?.aborted) break;
      // Apply lightweight repetition guard on top logits if repetition penalty > 0
      if (repPenaltyQ8 > 0 && recent.length > 0) {
        const logits = runner.getLogitsSlice();
        let bestId = nextTok;
        let bestVal = -2147483648;
        for (let v = 0; v < vocabSize; v++) {
          let val = logits[v];
          if (recent.includes(v)) val -= repPenaltyQ8 << 3;
          if (val > bestVal) {
            bestVal = val;
            bestId = v;
          }
        }
        nextTok = bestId;
      }

      if (nextTok === 2) break; // <EOS>
      generatedIds.push(nextTok);
      recent.push(nextTok);
      if (recent.length > repWindow) recent.shift();

      const piece = decodeTokenPiece(nextTok, session.tokenizer);
      generatedText += piece;
      cl06Frame = runner.lastCl06Frame;
      sparsemaxSupport = runner.lastSparsemaxSupport;

      const now = performance.now();
      const elapsedMs = Math.max(0.1, now - t0);
      const decodeElapsedMs = Math.max(0.1, now - tPrefillEnd);
      const tokPerSec = Math.round((generatedIds.length / decodeElapsedMs) * 1000);
      opts.onToken?.(piece, {
        tokensGenerated: generatedIds.length,
        tokensPerSec: tokPerSec,
        elapsedMs,
        cl06Frame,
        sparsemaxSupport,
      });

      const hitStop = stopSequences.find((s) => s && s !== '<EOS>' && generatedText.includes(s));
      if (hitStop) {
        generatedText = generatedText.split(hitStop)[0];
        break;
      }

      nextTok = runner.stepToken(nextTok);
      // Yield to browser paint every 8 tokens so streaming stays responsive
      if ((step & 7) === 7) {
        await new Promise((r) => setTimeout(r, 0));
      }
    }
  } else if (session.v2Model) {
    const model = session.v2Model;
    const state = new UorlV2RuntimeState(model.header);
    let nextTok = 1;
    for (let i = 0; i < promptIds.length; i++) {
      nextTok = forwardStepExactUorlV2(model, state, promptIds[i], false);
    }
    tPrefillEnd = performance.now();

    const recentV2: number[] = [];
    for (let step = 0; step < maxNewTokens; step++) {
      if (opts.signal?.aborted) break;
      if (nextTok === 2) break;
      generatedIds.push(nextTok);
      recentV2.push(nextTok);
      if (recentV2.length > repWindow) recentV2.shift();
      const piece = decodeTokenPiece(nextTok, session.tokenizer);
      generatedText += piece;

      const now = performance.now();
      const elapsedMs = Math.max(0.1, now - t0);
      const decodeElapsedMs = Math.max(0.1, now - tPrefillEnd);
      const tokPerSec = Math.round((generatedIds.length / decodeElapsedMs) * 1000);
      latestHeadBetaQ8 = Array.from(state.lastHeadBetaQ8);
      latestHeadMemRms = Array.from(state.lastHeadMemRms);
      cl06Frame = state.cl06Frames[Math.max(0, state.cl06Frames.length - 1)] ?? 0;
      opts.onToken?.(piece, {
        tokensGenerated: generatedIds.length,
        tokensPerSec: tokPerSec,
        elapsedMs,
        cl06Frame,
        sparsemaxSupport: 0,
        headBetaQ8: latestHeadBetaQ8,
        headMemRms: latestHeadMemRms,
      });

      const hitStop = stopSequences.find((s) => s && s !== '<EOS>' && generatedText.includes(s));
      if (hitStop) {
        generatedText = generatedText.split(hitStop)[0];
        break;
      }

      nextTok = forwardStepWithRepPenaltyUorlV2(
        model,
        state,
        nextTok,
        true,
        recentV2,
        repPenaltyQ8
      );
      if ((step & 7) === 7) {
        await new Promise((r) => setTimeout(r, 0));
      }
    }
  } else {
    throw new Error('Native UORL session has no parsed v2–v8 or v9 model loaded.');
  }

  const tEnd = performance.now();
  const prefillMs = Math.max(0.01, tPrefillEnd - t0);
  const decodeMs = Math.max(0.01, tEnd - tPrefillEnd);
  const elapsedMs = Math.max(0.1, tEnd - t0);
  const totalTokens = promptIds.length + generatedIds.length;
  // Report honest decode-only completion throughput (never inflating decode tok/s with prompt tokens)
  const tokensPerSec = generatedIds.length > 0
    ? Math.round((generatedIds.length / decodeMs) * 1000)
    : 0;
  const prefillTokensPerSec = Math.round((promptIds.length / prefillMs) * 1000);
  const trained =
    session.trained !== undefined
      ? Boolean(session.trained)
      : Boolean(session.v2Model?.v10Ext?.trained);
  const traceId = makeNativeTraceId();
  const rootKappa = `0x${((cl06Frame << 8) | (generatedIds.length & 0xff))
    .toString(16)
    .padStart(4, '0')}`;
  const rootUorAddress = `uor://r4/cl06/f${cl06Frame}/uorl/v${session.version}/tok/${totalTokens}`;
  const prefillUs = Math.max(1, Math.round(prefillMs * 1000));
  const decodeUs = Math.max(1, Math.round(decodeMs * 1000));
  const durationUs = prefillUs + decodeUs;

  const backendLabel = session.v9Model
    ? session.wasmSimdEnabled
      ? `UORL v9 · WASM SIMD128 (i8x16.popcnt)`
      : `UORL v9 · SWAR Integer`
    : session.v2Model?.header.version === 10
      ? session.v2Model.fullWasmEngine
        ? `UORL v10 · Full WASM SIMD128 (E8 2.75 bpw)`
        : session.v2Model.v10Experts?.wasmEngine
          ? `UORL v10 · E8 WASM SIMD128 (2.75 bpw)`
          : `UORL v10 · E8 Integer (2.75 bpw)`
      : session.v2Model?.fullWasmEngine
        ? `UORL v${session.version} · Full WASM SIMD128 (Bit-Plane)`
        : `UORL v${session.version} · Bit-Exact Integer`;

  const trace: OtelUorTrace = {
    traceId,
    createdAtIso: new Date().toISOString(),
    promptSummary: prompt.slice(0, 80),
    rootUorAddress,
    rootKappa,
    totalDurationUs: durationUs,
    floatOps: 0,
    matmulOps: 0,
    softmaxOps: 0,
    modelId: session.filename,
    backend: backendLabel,
    spans: [
      {
        traceId,
        spanId: `${traceId}-prefill`,
        parentSpanId: null,
        name: `uorl.v${session.version}.prefill`,
        stage: 'hopf_4d',
        uorAddress: rootUorAddress,
        kappaDigest: rootKappa,
        startOffsetUs: 0,
        durationUs: prefillUs,
        status: 'OK',
        attributes: {
          'uor.format': `UORL-v${session.version}`,
          'uor.trained': trained,
          'uor.prompt_tokens': promptIds.length,
          'uor.prefill_tok_per_sec': prefillTokensPerSec,
          'uor.zero_softmax': true,
          'uor.wasm_simd128': session.wasmSimdEnabled,
        },
        events: [],
      },
      {
        traceId,
        spanId: `${traceId}-decode`,
        parentSpanId: `${traceId}-prefill`,
        name: `uorl.v${session.version}.decode`,
        stage: 'answer',
        uorAddress: `${rootUorAddress}/decode`,
        kappaDigest: rootKappa,
        startOffsetUs: prefillUs,
        durationUs: decodeUs,
        status: 'OK',
        attributes: {
          'uor.trained': trained,
          'uor.completion_tokens': generatedIds.length,
          'uor.tok_per_sec': tokensPerSec,
          'uor.decode_tok_per_sec': tokensPerSec,
          'uor.cl06_frame': cl06Frame,
          'uor.sparsemax_support': sparsemaxSupport,
        },
        events: [],
      },
    ],
  };

  const cleanedText = generatedText.trim();
  const displayText =
    cleanedText ||
    (generatedIds.length > 0
      ? `[UORL v${session.version} emitted ${generatedIds.length} integer token IDs: ${generatedIds.slice(0, 16).join(', ')}${generatedIds.length > 16 ? ', …' : ''}] (Synthetic/untrained weights — load a trained .uor-lut checkpoint + matching tokenizer.json for English text.)`
      : '(EOS reached immediately — load a trained .uor-lut checkpoint + matching tokenizer.json for English text.)');

  return {
    text: displayText,
    promptTokens: promptIds.length,
    completionTokens: generatedIds.length,
    elapsedMs: Number(elapsedMs.toFixed(2)),
    prefillMs: Number(prefillMs.toFixed(2)),
    decodeMs: Number(decodeMs.toFixed(2)),
    tokensPerSec,
    prefillTokensPerSec,
    trained,
    backendLabel,
    cl06Frame,
    sparsemaxSupport,
    ...(latestHeadBetaQ8 ? { headBetaQ8: latestHeadBetaQ8 } : {}),
    ...(latestHeadMemRms ? { headMemRms: latestHeadMemRms } : {}),
    trace,
  };
}
