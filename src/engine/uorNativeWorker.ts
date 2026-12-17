/**
 * Dedicated Browser Web Worker for Native `.uor-lut` (UORL v2–v10) Inference & Benchmarks.
 *
 * Keeps full-model WASM SIMD128 execution off the main UI thread (60fps UI at high tok/s),
 * batches token streams cleanly, honors immediate abort signals, and loads OPFS `UOR-ADDR`
 * cached checkpoints directly via `FileSystemSyncAccessHandle` inside worker context.
 */

/// <reference lib="webworker" />

import {
  formatNativeBackendLabel,
  type NativeUorlLoadedSession,
  runInProcessNativeUorlBenchmark,
  runInProcessNativeUorlGenerate,
} from './nativeUorlChat.ts';
import type {
  NativeUorlWorkerLoadedMetadata,
  NativeUorlWorkerRequest,
  NativeUorlWorkerResponse,
} from './nativeUorlWorkerProtocol.ts';
import {
  parseHfTokenizerJson,
  parseUorlV2Model,
  type SimpleHfBpeTokenizer,
  verifyLoadedUorlV2Model,
} from './uorLutLoader.ts';
import {
  benchmarkUorlV9Runner,
  isUorlV9Buffer,
  parseUorlV9Model,
  UorlV9WasmRunner,
  verifyUorlPackageManifest,
} from './uorLutWasmEngine.ts';
import { loadPackageBytesFromOpfs } from './uorOpfsStore.ts';

let activeSession: NativeUorlLoadedSession | null = null;
let activeRawBytes: Uint8Array | null = null;
let customTokenizerJson: string | null = null;
const abortControllers = new Map<number, AbortController>();

function postRes(msg: NativeUorlWorkerResponse): void {
  self.postMessage(msg);
}

function loadRawBytesInWorker(
  id: string,
  filename: string,
  rawBytes: Uint8Array,
  tokenizerJsonOverride?: string | null,
  opfsPackageId?: string
): NativeUorlWorkerLoadedMetadata {
  activeRawBytes = rawBytes;
  if (tokenizerJsonOverride !== undefined) {
    customTokenizerJson = tokenizerJsonOverride;
  }
  const crossOriginIsolated = Boolean(
    (self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated
  );
  const hardwareConcurrency =
    typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
      ? navigator.hardwareConcurrency
      : 1;

  if (isUorlV9Buffer(rawBytes)) {
    const v9 = parseUorlV9Model(rawBytes);
    const integrity = verifyUorlPackageManifest(rawBytes, v9);
    if (!integrity.valid) {
      throw new Error(
        `Package manifest SHA-256 verification failed: ${integrity.mismatches.join('; ')}`
      );
    }
    const runner = new UorlV9WasmRunner(v9);
    const bench = benchmarkUorlV9Runner(runner, 512);
    const tokJson = customTokenizerJson ?? v9.embeddedTokenizerJson ?? null;
    let parsedTok: SimpleHfBpeTokenizer | null = null;
    if (tokJson) {
      try {
        parsedTok = parseHfTokenizerJson(tokJson, v9.header.vocabSize);
      } catch {
        parsedTok = null;
      }
    }
    const archSummary = `UORL v${v9.header.version} (${v9.manifest?.trained ? 'trained' : 'untrained'} · ${v9.manifest?.weightEncoding ?? 'bitplane-2bit'})`;
    activeSession = {
      id,
      filename,
      version: v9.header.version,
      memMode: 0,
      fileBytes: v9.fileBytes,
      archSummary,
      trained: Boolean(v9.manifest?.trained),
      zeroSoftmax: true,
      wasmSimdEnabled: runner.wasm.simdEnabled,
      fullWasmEnabled: true,
      crossOriginIsolated,
      hardwareConcurrency,
      dModel: v9.header.dModel,
      vocabSize: v9.header.vocabSize,
      ...(opfsPackageId ? { opfsPackageId } : {}),
      tokenizer: parsedTok,
      v9Model: v9,
      v9Runner: runner,
    };

    return {
      id,
      filename,
      version: v9.header.version,
      memMode: 0,
      fileBytes: v9.fileBytes,
      archSummary,
      trained: Boolean(v9.manifest?.trained),
      wasmSimdEnabled: runner.wasm.simdEnabled,
      fullWasmEnabled: true,
      crossOriginIsolated,
      hardwareConcurrency,
      dModel: v9.header.dModel,
      vocabSize: v9.header.vocabSize,
      numBlocks: v9.header.numBlocks,
      numExperts: v9.header.numExperts,
      numHeads: v9.header.numHeads,
      embeddedTokenizerJson: v9.embeddedTokenizerJson ?? null,
      ...(v9.manifest ? { v9Manifest: v9.manifest } : {}),
      v9Bench: bench,
      v9Integrity: integrity,
      ...(opfsPackageId ? { opfsPackageId } : {}),
    };
  }

  const model = parseUorlV2Model(rawBytes);
  const report = verifyLoadedUorlV2Model(model, filename);
  const fullWasmEnabled = Boolean(model.fullWasmEngine);
  const wasmSimdEnabled = Boolean(model.fullWasmEngine || model.v10Experts?.wasmEngine);
  const tokJson = customTokenizerJson ?? model.v10EmbeddedTokenizerJson ?? null;
  let parsedTok: SimpleHfBpeTokenizer | null = null;
  if (tokJson) {
    try {
      parsedTok = parseHfTokenizerJson(tokJson, model.header.vocabSize);
    } catch {
      parsedTok = null;
    }
  }
  const modeLabel =
    model.memMode !== undefined && model.memMode > 0
      ? model.memMode === 10
        ? 'V11-F M10'
        : `M${model.memMode}`
      : '';
  const archSummary =
    model.header.version === 10
      ? `UORL v10${modeLabel ? ` · ${modeLabel}` : ''} · ${report.tierLabel} · ${model.header.numBlocks}B · E8 2.75bpw`
      : `${report.tierLabel} · ${model.header.numBlocks} blocks · ${model.header.numExperts} H4 experts`;

  activeSession = {
    id,
    filename,
    version: model.header.version,
    memMode: model.memMode,
    fileBytes: rawBytes.byteLength,
    archSummary,
    trained: Boolean(model.v10Ext?.trained),
    zeroSoftmax: true,
    wasmSimdEnabled,
    fullWasmEnabled,
    crossOriginIsolated,
    hardwareConcurrency,
    dModel: model.header.dModel,
    vocabSize: model.header.vocabSize,
    ...(opfsPackageId ? { opfsPackageId } : {}),
    v10Manifest: model.v10Manifest,
    tokenizer: parsedTok,
    v2Model: model,
  };

  return {
    id,
    filename,
    version: model.header.version,
    memMode: model.memMode,
    fileBytes: rawBytes.byteLength,
    archSummary,
    trained: Boolean(model.v10Ext?.trained),
    wasmSimdEnabled,
    fullWasmEnabled,
    crossOriginIsolated,
    hardwareConcurrency,
    dModel: model.header.dModel,
    vocabSize: model.header.vocabSize,
    numBlocks: model.header.numBlocks,
    numExperts: model.header.numExperts,
    numHeads: model.header.numHeads,
    embeddedTokenizerJson: model.v10EmbeddedTokenizerJson ?? null,
    v10Manifest: model.v10Manifest,
    v2Report: report,
    ...(opfsPackageId ? { opfsPackageId } : {}),
  };
}

self.onmessage = async (event: MessageEvent<NativeUorlWorkerRequest>) => {
  const req = event.data;
  try {
    if (req.type === 'LOAD_BYTES') {
      const meta = loadRawBytesInWorker(
        req.id,
        req.filename,
        new Uint8Array(req.bytes),
        req.tokenizerJson,
        req.opfsPackageId
      );
      postRes({ type: 'LOADED', reqId: req.reqId, meta });
      return;
    }

    if (req.type === 'LOAD_OPFS') {
      const { pkg, bytes } = await loadPackageBytesFromOpfs(req.packageId);
      const meta = loadRawBytesInWorker(
        `uorl-v${pkg.version}:${pkg.filename}`,
        pkg.filename,
        bytes,
        req.tokenizerJson,
        pkg.id
      );
      postRes({ type: 'LOADED', reqId: req.reqId, meta });
      return;
    }

    if (req.type === 'SET_TOKENIZER') {
      customTokenizerJson = req.tokenizerJson;
      if (activeSession) {
        const tokJson =
          req.tokenizerJson ??
          activeSession.v9Model?.embeddedTokenizerJson ??
          activeSession.v2Model?.v10EmbeddedTokenizerJson ??
          null;
        let parsedTok: SimpleHfBpeTokenizer | null = null;
        if (tokJson) {
          const vocab = activeSession.vocabSize ?? 32768;
          parsedTok = parseHfTokenizerJson(tokJson, vocab);
        }
        activeSession = {
          ...activeSession,
          tokenizer: parsedTok,
        };
      }
      postRes({ type: 'OK', reqId: req.reqId });
      return;
    }

    if (req.type === 'ABORT') {
      abortControllers.get(req.reqId)?.abort();
      return;
    }

    if (req.type === 'UNLOAD') {
      activeSession = null;
      activeRawBytes = null;
      postRes({ type: 'OK', reqId: req.reqId });
      return;
    }

    if (req.type === 'BENCHMARK') {
      if (!activeSession) {
        throw new Error('No native UORL model is loaded in worker.');
      }
      const receipt = runInProcessNativeUorlBenchmark(activeSession, req.numTokens, {
        workerOffThread: true,
        rawBytes: activeRawBytes ?? undefined,
      });
      postRes({ type: 'BENCHMARK_DONE', reqId: req.reqId, receipt });
      return;
    }

    if (req.type === 'GENERATE') {
      if (!activeSession) {
        throw new Error('No native UORL model is loaded in worker.');
      }
      const ac = new AbortController();
      abortControllers.set(req.reqId, ac);
      let pendingBatchText = '';
      let lastFlushMs = performance.now();
      let lastStats: {
        tokensGenerated: number;
        tokensPerSec: number;
        elapsedMs: number;
        cl06Frame: number;
        sparsemaxSupport: number;
        headBetaQ8?: number[];
        headMemRms?: number[];
      } | null = null;

      try {
        const result = await runInProcessNativeUorlGenerate(activeSession, req.prompt, {
          maxNewTokens: req.maxNewTokens,
          repPenaltyQ8: req.repPenaltyQ8,
          repWindow: req.repWindow,
          rawPrompt: req.rawPrompt,
          chatTemplate: req.chatTemplate,
          stopSequences: req.stopSequences,
          signal: ac.signal,
          yieldEveryTokens: 16,
          yieldMinMs: 16,
          workerOffThread: true,
          onToken: (piece, stats) => {
            pendingBatchText += piece;
            lastStats = {
              tokensGenerated: stats.tokensGenerated,
              tokensPerSec: stats.tokensPerSec,
              elapsedMs: stats.elapsedMs,
              cl06Frame: stats.cl06Frame,
              sparsemaxSupport: stats.sparsemaxSupport,
              headBetaQ8: stats.headBetaQ8 ? [...stats.headBetaQ8] : undefined,
              headMemRms: stats.headMemRms ? [...stats.headMemRms] : undefined,
            };
            const now = performance.now();
            if ((stats.tokensGenerated & 3) === 0 || now - lastFlushMs >= 16) {
              lastFlushMs = now;
              postRes({
                type: 'TOKEN_BATCH',
                reqId: req.reqId,
                batch: {
                  text: pendingBatchText,
                  ...lastStats,
                },
              });
              pendingBatchText = '';
            }
          },
        });

        if (pendingBatchText && lastStats !== null) {
          const snap: {
            tokensGenerated: number;
            tokensPerSec: number;
            elapsedMs: number;
            cl06Frame: number;
            sparsemaxSupport: number;
            headBetaQ8?: number[];
            headMemRms?: number[];
          } = lastStats;
          postRes({
            type: 'TOKEN_BATCH',
            reqId: req.reqId,
            batch: {
              text: pendingBatchText,
              tokensGenerated: snap.tokensGenerated,
              tokensPerSec: snap.tokensPerSec,
              elapsedMs: snap.elapsedMs,
              cl06Frame: snap.cl06Frame,
              sparsemaxSupport: snap.sparsemaxSupport,
              ...(snap.headBetaQ8 ? { headBetaQ8: snap.headBetaQ8 } : {}),
              ...(snap.headMemRms ? { headMemRms: snap.headMemRms } : {}),
            },
          });
        }
        postRes({
          type: 'GENERATE_DONE',
          reqId: req.reqId,
          result: {
            ...result,
            backendLabel:
              result.backendLabel ||
              formatNativeBackendLabel({
                version: activeSession.version,
                memMode: activeSession.memMode,
                wasmSimdEnabled: activeSession.wasmSimdEnabled,
                fullWasmEnabled: activeSession.fullWasmEnabled,
                isV9: Boolean(activeSession.v9Model),
                workerOffThread: true,
              }),
          },
        });
      } finally {
        abortControllers.delete(req.reqId);
      }
      return;
    }
  } catch (err) {
    postRes({
      type: 'ERROR',
      reqId: req.reqId,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
