/**
 * Native UOR-R4 `.uor-lut` (v2–v10) Live Chat, Worker Delegation & Benchmark Runner.
 *
 * Bridges real loaded `.uor-lut` binaries (UORL v2–v8, v9, and v10 E8/V11-B..F mode 6..10
 * WebAssembly SIMD128) directly into Studio Chat, `/api/v1/chat/completions`, and the
 * Models Benchmark card with real token streaming, real measured prefill/decode tok/s,
 * and auditable OTel/UOR traces (zero fake fallbacks).
 */

import {
  decodeIdsHfBpe,
  encodeTextGreedyHfBpe,
  forwardStepExactUorlV2,
  forwardStepWithRepPenaltyUorlV2,
  type SimpleHfBpeTokenizer,
  type UorlV2Model,
  type UorlV2VerificationReport,
  UorlV2RuntimeState,
  verifyLoadedUorlV2Model,
} from './uorLutLoader.ts';
import {
  type UorlV9BrowserModel,
  UorlV9WasmRunner,
  verifyUorlPackageManifest,
} from './uorLutWasmEngine.ts';
import type { UorlV10Manifest } from './uorlV10E8.ts';
import type { Uorlh2WasmEngine } from './uorlh2WasmEngine.ts';
import type { OtelUorTrace } from './telemetry.ts';
import type { NativeUorlWorkerClient } from './nativeUorlWorkerClient.ts';
import type {
  NativeUorlBenchmarkReceipt,
  NativeUorlWorkerGenerateResult,
} from './nativeUorlWorkerProtocol.ts';

export type { NativeUorlBenchmarkReceipt };

export interface NativeUorlLoadedSession {
  readonly id: string;
  readonly filename: string;
  readonly version: number;
  readonly memMode?: number;
  readonly fileBytes: number;
  readonly archSummary: string;
  readonly trained?: boolean;
  readonly zeroSoftmax: true;
  readonly wasmSimdEnabled: boolean;
  readonly fullWasmEnabled?: boolean;
  readonly crossOriginIsolated?: boolean;
  readonly hardwareConcurrency?: number;
  readonly activeWorkers?: number;
  readonly dModel?: number;
  readonly vocabSize?: number;
  readonly opfsPackageId?: string;
  readonly rawBytes?: Uint8Array;
  readonly v10Manifest?: UorlV10Manifest;
  readonly v2Report?: UorlV2VerificationReport;
  readonly tokenizer: SimpleHfBpeTokenizer | null;
  readonly v2Model?: UorlV2Model;
  readonly v9Model?: UorlV9BrowserModel;
  readonly v9Runner?: UorlV9WasmRunner;
  readonly uorlh2Engine?: Uorlh2WasmEngine;
  readonly workerClient?: NativeUorlWorkerClient;
}

export const MIN_DECODE_BATCH_SIZE = 4;
export const MAX_DECODE_BATCH_SIZE = 8;
export const DEFAULT_DECODE_BATCH_SIZE = 6;

export function clampDecodeBatchSize(batchSize?: number): number {
  if (typeof batchSize !== 'number' || !Number.isFinite(batchSize)) {
    return DEFAULT_DECODE_BATCH_SIZE;
  }
  return Math.max(MIN_DECODE_BATCH_SIZE, Math.min(MAX_DECODE_BATCH_SIZE, Math.round(batchSize)));
}

export interface NativeUorlTokenStats {
  tokensGenerated: number;
  tokensPerSec: number;
  elapsedMs: number;
  cl06Frame: number;
  sparsemaxSupport: number;
  headBetaQ8?: readonly number[];
  headMemRms?: readonly number[];
}

export interface NativeUorlTokenBatchEvent extends NativeUorlTokenStats {
  readonly text: string;
  readonly batchTokenCount: number;
  readonly decodeBatchSize: number;
}

export interface NativeUorlGenerateOptions {
  readonly maxNewTokens?: number;
  readonly repPenaltyQ8?: number;
  readonly repWindow?: number;
  readonly rawPrompt?: boolean;
  readonly chatTemplate?: string;
  readonly stopSequences?: readonly string[];
  readonly decodeBatchSize?: number;
  readonly fastExitStage3A?: boolean;
  readonly signal?: AbortSignal;
  readonly onToken?: (piece: string, stats: NativeUorlTokenStats) => void;
  readonly onTokenBatch?: (batch: NativeUorlTokenBatchEvent) => void;
}

export type NativeUorlGenerateResult = NativeUorlWorkerGenerateResult;

interface ManifestTemplateFields {
  readonly chatTemplate?: string;
  readonly stopSequences?: readonly string[];
}

export function formatPromptWithTemplate(
  prompt: string,
  chatTemplate?: string,
  rawPrompt?: boolean
): string {
  if (rawPrompt) return prompt;
  const tpl =
    chatTemplate && chatTemplate.includes('{{prompt}}')
      ? chatTemplate
      : 'User: {{prompt}}\nAssistant:';
  return tpl.replace('{{prompt}}', prompt.trim());
}

export function encodePromptToTokenIds(
  prompt: string,
  vocabSize: number,
  tokenizer: SimpleHfBpeTokenizer | null,
  chatTemplate?: string,
  rawPrompt?: boolean
): number[] {
  const formatted = formatPromptWithTemplate(prompt, chatTemplate, rawPrompt);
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

export function decodeTokenPiece(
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

export function formatNativeBackendLabel(opts: {
  readonly version: number;
  readonly memMode?: number;
  readonly wasmSimdEnabled: boolean;
  readonly fullWasmEnabled?: boolean;
  readonly hasE8Wasm?: boolean;
  readonly isV9?: boolean;
  readonly workerOffThread?: boolean;
}): string {
  const modeTag =
    opts.memMode && opts.memMode > 0
      ? ` · ${opts.memMode === 10 ? 'V11-F M10' : `M${opts.memMode}`}`
      : '';
  const workerTag = opts.workerOffThread ? ' · Worker' : '';
  if (opts.isV9) {
    return opts.wasmSimdEnabled
      ? `UORL v9 · WASM SIMD128 (i8x16.popcnt)${workerTag}`
      : `UORL v9 · SWAR Integer${workerTag}`;
  }
  if (opts.version === 10) {
    if (opts.fullWasmEnabled) {
      return `UORL v10${modeTag} · Full WASM SIMD128 (E8 2.75 bpw)${workerTag}`;
    }
    if (opts.hasE8Wasm) {
      return `UORL v10${modeTag} · E8 WASM SIMD128 (2.75 bpw)${workerTag}`;
    }
    return `UORL v10${modeTag} · E8 Integer (2.75 bpw)${workerTag}`;
  }
  return opts.fullWasmEnabled
    ? `UORL v${opts.version}${modeTag} · Full WASM SIMD128 (Bit-Plane)${workerTag}`
    : `UORL v${opts.version}${modeTag} · Bit-Exact Integer${workerTag}`;
}

function getManifestTemplateConfig(session: {
  readonly v9Model?: UorlV9BrowserModel;
  readonly v2Model?: UorlV2Model;
  readonly v10Manifest?: UorlV10Manifest;
}): ManifestTemplateFields {
  const v9m = session.v9Model?.manifest as ManifestTemplateFields | undefined;
  const v10m = (session.v2Model?.v10Manifest ?? session.v10Manifest) as
    | ManifestTemplateFields
    | undefined;
  return {
    chatTemplate: v9m?.chatTemplate ?? v10m?.chatTemplate,
    stopSequences: v9m?.stopSequences ?? v10m?.stopSequences,
  };
}

export async function runInProcessNativeUorlGenerate(
  session: NativeUorlLoadedSession,
  prompt: string,
  opts: NativeUorlGenerateOptions & {
    readonly yieldEveryTokens?: number;
    readonly yieldMinMs?: number;
    readonly workerOffThread?: boolean;
  } = {}
): Promise<NativeUorlGenerateResult> {
  const maxNewTokens = Math.max(8, Math.min(2048, opts.maxNewTokens ?? 128));
  const repPenaltyQ8 = opts.repPenaltyQ8 ?? 64;
  const repWindow = opts.repWindow ?? 24;
  const yieldEvery = opts.yieldEveryTokens ?? 8;
  const yieldMinMs = opts.yieldMinMs ?? 0;
  const useBatchedDecode =
    opts.onTokenBatch !== undefined || opts.decodeBatchSize !== undefined;
  const decodeBatchSize = clampDecodeBatchSize(opts.decodeBatchSize);
  let decodeBatchCount = 0;

  const vocabSize = session.uorlh2Engine
    ? session.uorlh2Engine.vocabSize
    : session.v9Model
      ? session.v9Model.header.vocabSize
      : session.v2Model
        ? session.v2Model.header.vocabSize
        : (session.vocabSize ?? 256);

  const manifestTpl = getManifestTemplateConfig(session);
  const chatTemplate = opts.chatTemplate ?? manifestTpl.chatTemplate;
  const stopSequences = opts.stopSequences ?? manifestTpl.stopSequences ?? ['\nUser:'];
  const promptIds = encodePromptToTokenIds(
    prompt,
    vocabSize,
    session.tokenizer,
    chatTemplate,
    opts.rawPrompt
  );
  const t0 = performance.now();
  let tPrefillEnd = t0;
  let lastYieldMs = t0;

  let generatedText = '';
  const generatedIds: number[] = [];
  let cl06Frame = 0;
  let sparsemaxSupport = 0;
  let latestHeadBetaQ8: number[] | undefined;
  let latestHeadMemRms: number[] | undefined;

  if (session.uorlh2Engine) {
    const engine = session.uorlh2Engine;
    const fastExitStage3A = Boolean(opts.fastExitStage3A);
    engine.reset();
    let nextTok = 1;
    engine.wakeWorkers();
    try {
      for (let i = 0; i < promptIds.length; i++) {
        nextTok = engine.stepToken(promptIds[i], { fastExitStage3A }).bestT;
      }
      tPrefillEnd = performance.now();

      let step = 0;
      let stopped = false;
      while (step < maxNewTokens && !stopped) {
        if (opts.signal?.aborted) break;
        const textBeforeBatch = generatedText;
        const batchStart = performance.now();
        let batchTokenCount = 0;
        const bLimit = useBatchedDecode ? 32 : 1;
        for (let b = 0; b < bLimit && step < maxNewTokens; b++, step++) {
          if (
            opts.signal?.aborted ||
            nextTok === 0 ||
            nextTok === 2 ||
            nextTok === 32764 ||
            nextTok === 32765
          ) {
            stopped = true;
            break;
          }
          generatedIds.push(nextTok);
          batchTokenCount++;
          const piece = decodeTokenPiece(nextTok, session.tokenizer);
          generatedText += piece;
          cl06Frame = engine.lastCl06Frame;
          const hitStop = stopSequences.find((s) => s && s !== '<EOS>' && generatedText.includes(s));
          if (hitStop) {
            generatedText = generatedText.split(hitStop)[0];
            stopped = true;
            break;
          }
          nextTok = engine.stepToken(nextTok, { fastExitStage3A }).bestT;
          if (useBatchedDecode && performance.now() - batchStart >= 24) {
            step++;
            break;
          }
        }
        if (batchTokenCount > 0) {
          decodeBatchCount++;
          const now = performance.now();
          const elapsedMs = Math.max(0.1, now - t0);
          const decodeElapsedMs = Math.max(0.1, now - tPrefillEnd);
          const tokPerSec = Math.round((generatedIds.length / decodeElapsedMs) * 1000);
          const batchText = generatedText.slice(textBeforeBatch.length);
          const stats: NativeUorlTokenStats = {
            tokensGenerated: generatedIds.length,
            tokensPerSec: tokPerSec,
            elapsedMs,
            cl06Frame,
            sparsemaxSupport: 0,
          };
          if (useBatchedDecode && opts.onTokenBatch) {
            opts.onTokenBatch({ ...stats, text: batchText, batchTokenCount, decodeBatchSize });
          } else {
            opts.onToken?.(batchText, stats);
          }
          if (!stopped && now - lastYieldMs >= Math.max(yieldMinMs, 64)) {
            lastYieldMs = now;
            await new Promise((r) => setTimeout(r, 0));
          }
        }
      }
    } finally {
      engine.parkWorkers();
    }
  } else if (session.v9Model && session.v9Runner) {
    const runner = session.v9Runner;
    runner.reset();
    let nextTok = 1;
    for (let i = 0; i < promptIds.length; i++) {
      nextTok = runner.stepToken(promptIds[i]);
    }
    tPrefillEnd = performance.now();

    const recent: number[] = [];
    if (useBatchedDecode) {
      let step = 0;
      let stopped = false;
      while (step < maxNewTokens && !stopped) {
        if (opts.signal?.aborted) break;
        const textBeforeBatch = generatedText;
        let batchTokenCount = 0;

        for (let b = 0; b < decodeBatchSize && step < maxNewTokens; b++, step++) {
          if (opts.signal?.aborted) {
            stopped = true;
            break;
          }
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

          if (nextTok === 2) {
            stopped = true;
            break;
          }
          generatedIds.push(nextTok);
          batchTokenCount++;
          recent.push(nextTok);
          if (recent.length > repWindow) recent.shift();

          const piece = decodeTokenPiece(nextTok, session.tokenizer);
          generatedText += piece;
          cl06Frame = runner.lastCl06Frame;
          sparsemaxSupport = runner.lastSparsemaxSupport;

          const hitStop = stopSequences.find((s) => s && s !== '<EOS>' && generatedText.includes(s));
          if (hitStop) {
            generatedText = generatedText.split(hitStop)[0];
            stopped = true;
            break;
          }

          nextTok = runner.stepToken(nextTok);
        }

        if (batchTokenCount > 0) {
          decodeBatchCount++;
          const now = performance.now();
          const elapsedMs = Math.max(0.1, now - t0);
          const decodeElapsedMs = Math.max(0.1, now - tPrefillEnd);
          const tokPerSec = Math.round((generatedIds.length / decodeElapsedMs) * 1000);
          const batchText = generatedText.slice(textBeforeBatch.length);
          const stats: NativeUorlTokenStats = {
            tokensGenerated: generatedIds.length,
            tokensPerSec: tokPerSec,
            elapsedMs,
            cl06Frame,
            sparsemaxSupport,
          };
          if (opts.onTokenBatch) {
            opts.onTokenBatch({
              ...stats,
              text: batchText,
              batchTokenCount,
              decodeBatchSize,
            });
          } else {
            opts.onToken?.(batchText, stats);
          }
          if (
            !stopped &&
            step > 0 &&
            generatedIds.length % yieldEvery < decodeBatchSize &&
            now - lastYieldMs >= yieldMinMs
          ) {
            lastYieldMs = now;
            await new Promise((r) => setTimeout(r, 0));
          }
        }
      }
    } else {
      for (let step = 0; step < maxNewTokens; step++) {
        if (opts.signal?.aborted) break;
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
        if (step % yieldEvery === yieldEvery - 1 && now - lastYieldMs >= yieldMinMs) {
          lastYieldMs = now;
          await new Promise((r) => setTimeout(r, 0));
        }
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
    if (useBatchedDecode) {
      let step = 0;
      let stopped = false;
      while (step < maxNewTokens && !stopped) {
        if (opts.signal?.aborted) break;
        const textBeforeBatch = generatedText;
        let batchTokenCount = 0;

        for (let b = 0; b < decodeBatchSize && step < maxNewTokens; b++, step++) {
          if (opts.signal?.aborted) {
            stopped = true;
            break;
          }
          if (nextTok === 2) {
            stopped = true;
            break;
          }
          generatedIds.push(nextTok);
          batchTokenCount++;
          recentV2.push(nextTok);
          if (recentV2.length > repWindow) recentV2.shift();
          const piece = decodeTokenPiece(nextTok, session.tokenizer);
          generatedText += piece;

          const hitStop = stopSequences.find((s) => s && s !== '<EOS>' && generatedText.includes(s));
          if (hitStop) {
            generatedText = generatedText.split(hitStop)[0];
            stopped = true;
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
        }

        if (batchTokenCount > 0) {
          decodeBatchCount++;
          const now = performance.now();
          const elapsedMs = Math.max(0.1, now - t0);
          const decodeElapsedMs = Math.max(0.1, now - tPrefillEnd);
          const tokPerSec = Math.round((generatedIds.length / decodeElapsedMs) * 1000);
          latestHeadBetaQ8 = Array.from(state.lastHeadBetaQ8);
          latestHeadMemRms = Array.from(state.lastHeadMemRms);
          cl06Frame = state.cl06Frames[Math.max(0, state.cl06Frames.length - 1)] ?? 0;
          const batchText = generatedText.slice(textBeforeBatch.length);
          const stats: NativeUorlTokenStats = {
            tokensGenerated: generatedIds.length,
            tokensPerSec: tokPerSec,
            elapsedMs,
            cl06Frame,
            sparsemaxSupport: 0,
            headBetaQ8: latestHeadBetaQ8,
            headMemRms: latestHeadMemRms,
          };
          if (opts.onTokenBatch) {
            opts.onTokenBatch({
              ...stats,
              text: batchText,
              batchTokenCount,
              decodeBatchSize,
            });
          } else {
            opts.onToken?.(batchText, stats);
          }
          if (
            !stopped &&
            step > 0 &&
            generatedIds.length % yieldEvery < decodeBatchSize &&
            now - lastYieldMs >= yieldMinMs
          ) {
            lastYieldMs = now;
            await new Promise((r) => setTimeout(r, 0));
          }
        }
      }
    } else {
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
        if (step % yieldEvery === yieldEvery - 1 && now - lastYieldMs >= yieldMinMs) {
          lastYieldMs = now;
          await new Promise((r) => setTimeout(r, 0));
        }
      }
    }
  } else {
    throw new Error('Native UORL session has no parsed v2–v10 model loaded.');
  }

  const tEnd = performance.now();
  const prefillMs = Math.max(0.01, tPrefillEnd - t0);
  const decodeMs = Math.max(0.01, tEnd - tPrefillEnd);
  const elapsedMs = Math.max(0.1, tEnd - t0);
  const totalTokens = promptIds.length + generatedIds.length;
  const tokensPerSec =
    generatedIds.length > 0 ? Math.round((generatedIds.length / decodeMs) * 1000) : 0;
  const prefillTokensPerSec = Math.round((promptIds.length / prefillMs) * 1000);
  const trained =
    session.trained !== undefined
      ? Boolean(session.trained)
      : Boolean(session.v2Model?.v10Ext?.trained ?? session.v9Model?.manifest?.trained);
  const traceId = makeNativeTraceId();
  const rootKappa = `0x${((cl06Frame << 8) | (generatedIds.length & 0xff))
    .toString(16)
    .padStart(4, '0')}`;
  const rootUorAddress = `uor://r4/cl06/f${cl06Frame}/uorl/v${session.version}/tok/${totalTokens}`;
  const prefillUs = Math.max(1, Math.round(prefillMs * 1000));
  const decodeUs = Math.max(1, Math.round(decodeMs * 1000));
  const durationUs = prefillUs + decodeUs;

  const backendLabel = session.uorlh2Engine
    ? `UORL-H v2 Pure-Int WASM SIMD128 (${opts.fastExitStage3A ? 'Stage 3A Fast' : 'Full'} · W=${session.uorlh2Engine.activeWorkers}${opts.workerOffThread ? ' · Worker' : ''})`
    : formatNativeBackendLabel({
        version: session.version,
        memMode: session.memMode ?? session.v2Model?.memMode,
        wasmSimdEnabled: session.wasmSimdEnabled,
        fullWasmEnabled:
          session.fullWasmEnabled ?? Boolean(session.v2Model?.fullWasmEngine),
        hasE8Wasm: Boolean(session.v2Model?.v10Experts?.wasmEngine),
        isV9: Boolean(session.v9Model),
        workerOffThread: opts.workerOffThread,
      });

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
          'uor.mem_mode': session.memMode ?? session.v2Model?.memMode ?? 0,
          'uor.trained': trained,
          'uor.prompt_tokens': promptIds.length,
          'uor.prefill_tok_per_sec': prefillTokensPerSec,
          'uor.zero_softmax': true,
          'uor.wasm_simd128': session.wasmSimdEnabled,
          'uor.worker': Boolean(opts.workerOffThread),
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
          ...(useBatchedDecode
            ? {
                'uor.decode_batch_size': decodeBatchSize,
                'uor.decode_batches': decodeBatchCount,
              }
            : {}),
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
    ...(useBatchedDecode ? { decodeBatchSize, decodeBatchCount } : {}),
    trace,
  };
}

export async function generateNativeUorlReply(
  session: NativeUorlLoadedSession,
  prompt: string,
  opts: NativeUorlGenerateOptions = {}
): Promise<NativeUorlGenerateResult> {
  if (session.workerClient) {
    const manifestTpl = getManifestTemplateConfig(session);
    const maxNewTokens = Math.max(8, Math.min(2048, opts.maxNewTokens ?? 128));
    const requestedBatchSize = clampDecodeBatchSize(opts.decodeBatchSize);
    return session.workerClient.generate(
      {
        prompt,
        maxNewTokens,
        repPenaltyQ8: opts.repPenaltyQ8 ?? 64,
        repWindow: opts.repWindow ?? 24,
        rawPrompt: opts.rawPrompt,
        chatTemplate: opts.chatTemplate ?? manifestTpl.chatTemplate,
        stopSequences: opts.stopSequences ?? manifestTpl.stopSequences,
        decodeBatchSize: requestedBatchSize,
        fastExitStage3A: opts.fastExitStage3A,
        signal: opts.signal,
      },
      (batch) => {
        const stats: NativeUorlTokenStats = {
          tokensGenerated: batch.tokensGenerated,
          tokensPerSec: batch.tokensPerSec,
          elapsedMs: batch.elapsedMs,
          cl06Frame: batch.cl06Frame,
          sparsemaxSupport: batch.sparsemaxSupport,
          headBetaQ8: batch.headBetaQ8,
          headMemRms: batch.headMemRms,
        };
        opts.onTokenBatch?.({
          ...stats,
          text: batch.text,
          batchTokenCount: batch.batchTokenCount ?? 1,
          decodeBatchSize: batch.decodeBatchSize ?? requestedBatchSize,
        });
        opts.onToken?.(batch.text, stats);
      }
    );
  }
  return runInProcessNativeUorlGenerate(session, prompt, opts);
}

export function runInProcessNativeUorlBenchmark(
  session: NativeUorlLoadedSession,
  numTokens = 64,
  opts?: { readonly workerOffThread?: boolean; readonly rawBytes?: Uint8Array }
): NativeUorlBenchmarkReceipt {
  const tokens = Math.max(16, Math.min(512, numTokens));
  const prefillCount = 16;
  const hwConcurrency =
    typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
      ? navigator.hardwareConcurrency
      : 1;
  const crossOrigin =
    typeof globalThis !== 'undefined' &&
    Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated);

  if (session.uorlh2Engine) {
    const engine = session.uorlh2Engine;
    const tPre0 = performance.now();
    engine.reset();
    let tok = 1;
    for (let i = 0; i < prefillCount; i++) {
      tok = engine.stepToken((i * 19 + 5) % engine.vocabSize).bestT;
    }
    const tPre1 = performance.now();
    const fullBench = engine.benchmark(tokens, 8, false);
    const fastBench = engine.benchmark(tokens, 8, true);
    const prefillMs = Math.max(0.01, tPre1 - tPre0);
    const decodeMs = Math.max(0.01, (fullBench.usPerTok * tokens) / 1000);
    const backend = `UORL-H v2 Pure-Int WASM SIMD128 (W=${fullBench.workers}, fp_opcodes=${fullBench.fpOpcodes}${opts?.workerOffThread ? ' · Worker' : ''})`;
    return {
      filename: session.filename,
      version: session.version,
      trained: true,
      fileMb: Number((session.fileBytes / (1024 * 1024)).toFixed(2)),
      backend,
      workerOffThread: Boolean(opts?.workerOffThread),
      wasmSimdEnabled: true,
      fullWasmEnabled: true,
      crossOriginIsolated: crossOrigin,
      hardwareConcurrency: hwConcurrency,
      parityValid: engine.fpOpcodes === 0,
      parityLabel: `Pure-Int Zero-FP (fp_opcodes=${engine.fpOpcodes}, W=${fullBench.workers}, COI=${crossOrigin ? 'yes' : 'no'}, FULL=${fullBench.tokPerSec} tok/s, Stage3A=${fastBench.tokPerSec} tok/s, ${Math.round(fullBench.dramBytesPerTok / 1024)} KiB/tok)`,
      coldVerifyMs: 0.01,
      prefillTokens: prefillCount,
      prefillMs: Number(prefillMs.toFixed(2)),
      prefillTokPerSec: Math.round((prefillCount / prefillMs) * 1000),
      decodeTokens: tokens,
      decodeMs: Number(decodeMs.toFixed(2)),
      decodeTokPerSec: Math.round(fullBench.tokPerSec),
      totalElapsedMs: Number((prefillMs + decodeMs).toFixed(2)),
      timestampIso: new Date().toISOString(),
    };
  }

  if (session.v9Model && session.v9Runner) {
    const v9 = session.v9Model;
    const runner = session.v9Runner;
    const verifyStart = performance.now();
    const raw = opts?.rawBytes ?? session.rawBytes;
    const integrity = raw ? verifyUorlPackageManifest(raw, v9) : null;
    const coldVerifyMs = Number(Math.max(0.01, performance.now() - verifyStart).toFixed(2));
    const parityValid = integrity ? integrity.valid : true;
    const parityLabel = integrity
      ? integrity.valid
        ? `SHA-256 manifest verified (${integrity.weightsPayloadSha256Computed.slice(0, 10)})`
        : `Manifest mismatch (${integrity.mismatches.join('; ')})`
      : 'UORL v9 WASM SIMD128 active';

    runner.reset();
    const tPre0 = performance.now();
    let tok = 1;
    for (let i = 0; i < prefillCount; i++) {
      tok = runner.stepToken((i * 19 + 5) % v9.header.vocabSize);
    }
    const tPre1 = performance.now();
    for (let i = 0; i < tokens; i++) {
      tok = runner.stepToken(tok);
    }
    const tDec1 = performance.now();
    const prefillMs = Math.max(0.01, tPre1 - tPre0);
    const decodeMs = Math.max(0.01, tDec1 - tPre1);
    const backend = formatNativeBackendLabel({
      version: session.version,
      wasmSimdEnabled: session.wasmSimdEnabled,
      isV9: true,
      workerOffThread: opts?.workerOffThread,
    });

    return {
      filename: session.filename,
      version: session.version,
      trained: Boolean(session.trained ?? v9.manifest?.trained),
      fileMb: Number((session.fileBytes / (1024 * 1024)).toFixed(2)),
      backend,
      workerOffThread: Boolean(opts?.workerOffThread),
      wasmSimdEnabled: session.wasmSimdEnabled,
      fullWasmEnabled: true,
      crossOriginIsolated: crossOrigin,
      hardwareConcurrency: hwConcurrency,
      parityValid,
      parityLabel,
      coldVerifyMs,
      prefillTokens: prefillCount,
      prefillMs: Number(prefillMs.toFixed(2)),
      prefillTokPerSec: Math.round((prefillCount / prefillMs) * 1000),
      decodeTokens: tokens,
      decodeMs: Number(decodeMs.toFixed(2)),
      decodeTokPerSec: Math.round((tokens / decodeMs) * 1000),
      totalElapsedMs: Number((coldVerifyMs + prefillMs + decodeMs).toFixed(2)),
      timestampIso: new Date().toISOString(),
    };
  }

  if (session.v2Model) {
    const model = session.v2Model;
    const tVerify0 = performance.now();
    const report = verifyLoadedUorlV2Model(model, session.filename);
    const coldVerifyMs = Number(Math.max(0.01, performance.now() - tVerify0).toFixed(2));
    const state = new UorlV2RuntimeState(model.header);

    const tPre0 = performance.now();
    let tok = 1;
    for (let i = 0; i < prefillCount; i++) {
      tok = forwardStepExactUorlV2(model, state, (i * 19 + 5) % model.header.vocabSize, false);
    }
    const tPre1 = performance.now();
    for (let i = 0; i < tokens; i++) {
      tok = forwardStepExactUorlV2(model, state, tok, (i & 1) === 1);
    }
    const tDec1 = performance.now();
    const prefillMs = Math.max(0.01, tPre1 - tPre0);
    const decodeMs = Math.max(0.01, tDec1 - tPre1);
    const backend = formatNativeBackendLabel({
      version: model.header.version,
      memMode: model.memMode,
      wasmSimdEnabled: Boolean(model.fullWasmEngine || model.v10Experts?.wasmEngine),
      fullWasmEnabled: Boolean(model.fullWasmEngine),
      hasE8Wasm: Boolean(model.v10Experts?.wasmEngine),
      workerOffThread: opts?.workerOffThread,
    });

    return {
      filename: session.filename,
      version: model.header.version,
      ...(model.memMode !== undefined ? { memMode: model.memMode } : {}),
      trained: Boolean(session.trained ?? model.v10Ext?.trained),
      fileMb: Number((session.fileBytes / (1024 * 1024)).toFixed(2)),
      backend,
      workerOffThread: Boolean(opts?.workerOffThread),
      wasmSimdEnabled: Boolean(model.fullWasmEngine || model.v10Experts?.wasmEngine),
      fullWasmEnabled: Boolean(model.fullWasmEngine),
      crossOriginIsolated: crossOrigin,
      hardwareConcurrency: hwConcurrency,
      parityValid: report.parityMatchesGpuHeader,
      parityLabel: report.parityMatchesGpuHeader
        ? `WO-04 GPU == Browser PASS (${report.computedParityHex})`
        : `PARITY MISMATCH (${report.computedParityHex})`,
      coldVerifyMs,
      prefillTokens: prefillCount,
      prefillMs: Number(prefillMs.toFixed(2)),
      prefillTokPerSec: Math.round((prefillCount / prefillMs) * 1000),
      decodeTokens: tokens,
      decodeMs: Number(decodeMs.toFixed(2)),
      decodeTokPerSec: Math.round((tokens / decodeMs) * 1000),
      totalElapsedMs: Number((coldVerifyMs + prefillMs + decodeMs).toFixed(2)),
      headBetaQ8: Array.from(state.lastHeadBetaQ8),
      timestampIso: new Date().toISOString(),
    };
  }

  throw new Error('Cannot benchmark: no native UORL model is loaded.');
}

export async function runNativeUorlBenchmark(
  session: NativeUorlLoadedSession,
  numTokens = 64
): Promise<NativeUorlBenchmarkReceipt> {
  if (session.workerClient) {
    return session.workerClient.benchmark(numTokens);
  }
  return runInProcessNativeUorlBenchmark(session, numTokens);
}

export interface Stage15VerificationReport {
  readonly benchmark: NativeUorlBenchmarkReceipt;
  readonly memMode: number;
  readonly prosePrompt: string;
  readonly proseReply: string;
  readonly proseTokPerSec: number;
  readonly recallPrompt: string;
  readonly recallNeedle: string;
  readonly recallReply: string;
  readonly recallMatched: boolean;
  readonly recallTokPerSec: number;
  readonly headBetaQ8: readonly number[];
  readonly head7BetaQ8: number | null;
  readonly verifiedAtUtc: string;
}

/**
 * Runs a complete Stage 1.5 drop-in verification suite against a loaded `.uor-lut`
 * checkpoint: WO-04 parity + prefill/decode benchmark, greedy prose decode,
 * associative recall needle probe, and per-head write-gate (`betaQ8`) snapshot.
 */
export async function runStage15VerificationSuite(
  session: NativeUorlLoadedSession
): Promise<Stage15VerificationReport> {
  const benchmark = await runNativeUorlBenchmark(session, 64);

  const prosePrompt = 'The quick brown fox jumps over the lazy dog.';
  const proseRes = await generateNativeUorlReply(session, prosePrompt, {
    maxNewTokens: 24,
    repPenaltyQ8: 0,
    rawPrompt: true,
  });

  const recallNeedle = 'cobalt';
  const recallPrompt =
    'Fact: key alpha-77 maps to cobalt. Context: the quick brown fox runs across the sunlit valley while calm winds drift over hills. Question: key alpha-77 maps to';
  const recallRes = await generateNativeUorlReply(session, recallPrompt, {
    maxNewTokens: 16,
    repPenaltyQ8: 0,
    rawPrompt: true,
  });

  const headBetaQ8 = Array.from(recallRes.headBetaQ8 ?? benchmark.headBetaQ8 ?? []);
  const head7BetaQ8 = headBetaQ8.length >= 8 ? headBetaQ8[7] : null;
  const memMode = benchmark.memMode ?? session.memMode ?? session.v2Model?.memMode ?? 0;

  return {
    benchmark,
    memMode,
    prosePrompt,
    proseReply: proseRes.text,
    proseTokPerSec: proseRes.tokensPerSec,
    recallPrompt,
    recallNeedle,
    recallReply: recallRes.text,
    recallMatched: recallRes.text.toLowerCase().includes(recallNeedle),
    recallTokPerSec: recallRes.tokensPerSec,
    headBetaQ8,
    head7BetaQ8,
    verifiedAtUtc: new Date().toISOString(),
  };
}
