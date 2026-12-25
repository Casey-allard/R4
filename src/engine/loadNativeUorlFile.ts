import {
  parseHfTokenizerJson,
  parseUorlV2Model,
  type SimpleHfBpeTokenizer,
  type UorlV2VerificationReport,
  verifyLoadedUorlV2Model,
} from './uorLutLoader.ts';
import {
  type Uorlh2WasmEngine,
  Uorlh2WasmEngine as Uorlh2EngineCtor,
  isUorlh2Buffer,
} from './uorlh2WasmEngine.ts';
import {
  type UorlPackageIntegrityReport,
  type UorlV9BenchmarkResult,
  benchmarkUorlV9Runner,
  isUorlV9Buffer,
  parseUorlV9Model,
  UorlV9WasmRunner,
  verifyUorlPackageManifest,
} from './uorLutWasmEngine.ts';
import {
  type NativeUorlLoadedSession,
  type Stage15VerificationReport,
  runStage15VerificationSuite,
} from './nativeUorlChat.ts';
export { runStage15VerificationSuite, type Stage15VerificationReport };
import {
  NativeUorlWorkerClient,
  canUseNativeUorlWorker,
} from './nativeUorlWorkerClient.ts';
import type {
  NativeUorlWorkerLoadedMetadata,
  WorkerRuntimeTelemetrySnapshot,
  WorkerTileBankMetadata,
} from './nativeUorlWorkerProtocol.ts';
import {
  createCanonicalStage3CTileBankFixture,
  loadTileBankWithStatsFromOpfs,
  saveTileBankToOpfs,
  UorAddrTileBank,
} from './uorAddrCodebook.ts';
import {
  createMemoryOpfsBackend,
  OpfsChunkPager,
  publishOpfsRuntimeTelemetry,
} from './uorOpfsStore.ts';

export interface LoadedCheckpointRecord {
  readonly id: string;
  readonly filename: string;
  readonly version: number;
  readonly memMode?: number;
  readonly fileBytes: number;
  readonly archSummary: string;
  readonly loadedAt: string;
  readonly trained: boolean;
  readonly wasmSimd: boolean;
  readonly trainSteps: number | null;
  readonly valBpb: number | null;
  readonly parityChecksumHex: string | null;
  readonly session: NativeUorlLoadedSession;
}

export interface NativeUorlLoadDetailedResult {
  readonly session: NativeUorlLoadedSession;
  readonly embeddedTokenizerJson: string | null;
  readonly v2Report?: UorlV2VerificationReport;
  readonly v9Bench?: UorlV9BenchmarkResult;
  readonly v9Integrity?: UorlPackageIntegrityReport;
}

export function buildCheckpointRecord(session: NativeUorlLoadedSession): LoadedCheckpointRecord {
  const v2Hdr = session.v2Model?.header ?? session.v2Report?.header;
  return {
    id: session.id,
    filename: session.filename,
    version: session.version,
    ...(session.memMode !== undefined ? { memMode: session.memMode } : {}),
    fileBytes: session.fileBytes,
    archSummary: session.archSummary,
    loadedAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
    trained: Boolean(
      session.trained ??
        session.v2Model?.v10Ext?.trained ??
        session.v10Manifest?.trained ??
        session.v9Model?.manifest?.trained ??
        (v2Hdr ? v2Hdr.trainSteps > 0 : false)
    ),
    wasmSimd: session.wasmSimdEnabled,
    trainSteps: v2Hdr ? v2Hdr.trainSteps : null,
    valBpb: v2Hdr && v2Hdr.valBpb > 0 ? v2Hdr.valBpb : null,
    parityChecksumHex: v2Hdr?.parityChecksumHex ?? null,
    session,
  };
}

function parseEmbeddedTokenizerSafe(
  tokenizerJson: string | null | undefined,
  vocabSize: number,
  fallback: SimpleHfBpeTokenizer | null
): SimpleHfBpeTokenizer | null {
  if (!tokenizerJson) return fallback;
  try {
    return parseHfTokenizerJson(tokenizerJson, vocabSize);
  } catch {
    return fallback;
  }
}

export function parseNativeUorlBinaryToSession(
  buf: ArrayBuffer | Uint8Array,
  sourceLabel: string,
  fallbackTokenizer: SimpleHfBpeTokenizer | null = null
): NativeUorlLoadedSession {
  const rawBytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  if (isUorlh2Buffer(rawBytes)) {
    const engine: Uorlh2WasmEngine = new Uorlh2EngineCtor(rawBytes);
    const dramKib = (engine.exactDramBytesPerTok(false) / 1024).toFixed(2);
    return {
      id: `uorlh2:${sourceLabel}:${Date.now().toString(36)}`,
      filename: sourceLabel,
      version: 2,
      memMode: 10,
      fileBytes: rawBytes.byteLength,
      archSummary: `UORL-H v2 · Pure S³ INT${engine.header.actPlanes + 1} · ${dramKib} KiB/tok · Zero-FP WASM SIMD128`,
      trained: true,
      zeroSoftmax: true,
      wasmSimdEnabled: true,
      fullWasmEnabled: true,
      crossOriginIsolated: engine.sharedMemoryEnabled,
      dModel: engine.dModel,
      vocabSize: engine.vocabSize,
      rawBytes,
      tokenizer: fallbackTokenizer,
      uorlh2Engine: engine,
    };
  }
  if (isUorlV9Buffer(rawBytes)) {
    const v9 = parseUorlV9Model(rawBytes);
    const integrity = verifyUorlPackageManifest(rawBytes, v9);
    if (!integrity.valid) {
      throw new Error(
        `Package manifest SHA-256 verification failed: ${integrity.mismatches.join('; ')}`
      );
    }
    const runner = new UorlV9WasmRunner(v9);
    const parsedTok = parseEmbeddedTokenizerSafe(
      v9.embeddedTokenizerJson,
      v9.header.vocabSize,
      fallbackTokenizer
    );
    return {
      id: `uorl-v${v9.header.version}:${sourceLabel}:${Date.now().toString(36)}`,
      filename: sourceLabel,
      version: v9.header.version,
      memMode: 0,
      fileBytes: v9.fileBytes,
      archSummary: `UORL v${v9.header.version} (${v9.manifest?.trained ? 'trained' : 'untrained'} · ${v9.manifest?.weightEncoding ?? 'bitplane-2bit'})`,
      trained: Boolean(v9.manifest?.trained),
      zeroSoftmax: true,
      wasmSimdEnabled: runner.wasm.simdEnabled,
      fullWasmEnabled: true,
      dModel: v9.header.dModel,
      vocabSize: v9.header.vocabSize,
      rawBytes,
      tokenizer: parsedTok,
      v9Model: v9,
      v9Runner: runner,
    };
  }

  const model = parseUorlV2Model(rawBytes);
  const report = verifyLoadedUorlV2Model(model, sourceLabel);
  const fullWasmEnabled = Boolean(model.fullWasmEngine);
  const wasmSimdEnabled = Boolean(model.fullWasmEngine || model.v10Experts?.wasmEngine);
  const parsedTok = parseEmbeddedTokenizerSafe(
    model.v10EmbeddedTokenizerJson,
    model.header.vocabSize,
    fallbackTokenizer
  );
  const modeTag =
    model.memMode !== undefined && model.memMode > 0
      ? model.memMode === 10
        ? 'V11-F M10'
        : `M${model.memMode}`
      : '';
  const archSummary =
    model.header.version === 10
      ? `UORL v10${modeTag ? ` · ${modeTag}` : ''} · ${report.tierLabel} · ${model.header.numBlocks}B · E8 2.75bpw`
      : `${report.tierLabel} · ${model.header.numBlocks} blocks · ${model.header.numExperts} H4 experts`;

  return {
    id: `uorl-v${model.header.version}:${sourceLabel}:${Date.now().toString(36)}`,
    filename: sourceLabel,
    version: model.header.version,
    memMode: model.memMode,
    fileBytes: rawBytes.byteLength,
    archSummary,
    trained: Boolean(model.v10Ext?.trained ?? (model.header.trainSteps > 0)),
    zeroSoftmax: true,
    wasmSimdEnabled,
    fullWasmEnabled,
    dModel: model.header.dModel,
    vocabSize: model.header.vocabSize,
    rawBytes,
    v10Manifest: model.v10Manifest,
    v2Report: report,
    tokenizer: parsedTok,
    v2Model: model,
  };
}

function workerMetaToSession(
  meta: NativeUorlWorkerLoadedMetadata,
  workerClient: NativeUorlWorkerClient,
  fallbackTokenizer: SimpleHfBpeTokenizer | null,
  rawBytes?: Uint8Array
): NativeUorlLoadDetailedResult {
  const parsedTok = parseEmbeddedTokenizerSafe(
    meta.embeddedTokenizerJson,
    meta.vocabSize,
    fallbackTokenizer
  );
  const session: NativeUorlLoadedSession = {
    id: meta.id,
    filename: meta.filename,
    version: meta.version,
    ...(meta.memMode !== undefined ? { memMode: meta.memMode } : {}),
    fileBytes: meta.fileBytes,
    archSummary: meta.archSummary,
    trained: meta.trained,
    zeroSoftmax: true,
    wasmSimdEnabled: meta.wasmSimdEnabled,
    fullWasmEnabled: meta.fullWasmEnabled,
    crossOriginIsolated: meta.crossOriginIsolated,
    hardwareConcurrency: meta.hardwareConcurrency,
    ...(meta.activeWorkers !== undefined ? { activeWorkers: meta.activeWorkers } : {}),
    dModel: meta.dModel,
    vocabSize: meta.vocabSize,
    ...(meta.opfsPackageId ? { opfsPackageId: meta.opfsPackageId } : {}),
    ...(rawBytes ? { rawBytes } : {}),
    ...(meta.v10Manifest ? { v10Manifest: meta.v10Manifest } : {}),
    ...(meta.v2Report ? { v2Report: meta.v2Report } : {}),
    tokenizer: parsedTok,
    workerClient,
  };
  return {
    session,
    embeddedTokenizerJson: meta.embeddedTokenizerJson,
    v2Report: meta.v2Report,
    v9Bench: meta.v9Bench,
    v9Integrity: meta.v9Integrity,
  };
}

/**
 * Loads raw `.uor-lut` bytes into a dedicated off-thread Web Worker when available,
 * falling back cleanly to synchronous in-process parsing if Web Workers cannot spawn.
 */
export async function loadNativeUorlBytesWithWorker(
  buf: ArrayBuffer | Uint8Array,
  sourceLabel: string,
  opts?: {
    fallbackTokenizer?: SimpleHfBpeTokenizer | null;
    customTokenizerJson?: string | null;
    preferWorker?: boolean;
  }
): Promise<NativeUorlLoadDetailedResult> {
  const rawBytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const fallbackTok = opts?.fallbackTokenizer ?? null;
  if (opts?.preferWorker !== false && canUseNativeUorlWorker()) {
    let client: NativeUorlWorkerClient | null = null;
    try {
      client = new NativeUorlWorkerClient();
      const id = `uorl:${sourceLabel}:${Date.now().toString(36)}`;
      const meta = await client.loadBytes(
        id,
        sourceLabel,
        rawBytes,
        opts?.customTokenizerJson ?? null
      );
      return workerMetaToSession(meta, client, fallbackTok, rawBytes);
    } catch {
      client?.dispose();
    }
  }

  // In-process fallback (Node tests or environments blocking module Workers)
  const session = parseNativeUorlBinaryToSession(rawBytes, sourceLabel, fallbackTok);
  if (session.v9Model && session.v9Runner) {
    const v9Integrity = verifyUorlPackageManifest(rawBytes, session.v9Model);
    const v9Bench = benchmarkUorlV9Runner(session.v9Runner, 512);
    return {
      session,
      embeddedTokenizerJson: session.v9Model.embeddedTokenizerJson ?? null,
      v9Bench,
      v9Integrity,
    };
  }
  return {
    session,
    embeddedTokenizerJson: session.v2Model?.v10EmbeddedTokenizerJson ?? null,
    v2Report: session.v2Report,
  };
}

/** Loads a cached `.uor-lut` directly from OPFS (`uor-r4-packages/`) inside the dedicated Web Worker. */
export async function loadNativeUorlFromOpfsWithWorker(
  packageId: string,
  opts?: {
    fallbackTokenizer?: SimpleHfBpeTokenizer | null;
    customTokenizerJson?: string | null;
  }
): Promise<NativeUorlLoadDetailedResult> {
  if (!canUseNativeUorlWorker()) {
    throw new Error('Dedicated Web Worker is required for direct OPFS worker loading.');
  }
  const client = new NativeUorlWorkerClient();
  try {
    const meta = await client.loadFromOpfs(packageId, opts?.customTokenizerJson ?? null);
    return workerMetaToSession(meta, client, opts?.fallbackTokenizer ?? null);
  } catch (err) {
    client.dispose();
    throw err;
  }
}

let sharedOpfsUtilityWorker: NativeUorlWorkerClient | null = null;

/**
 * Returns a persistent off-thread Worker so `OpfsChunkPager` retains warm LRU cache state
 * across repeated Stage 3C `UorAddrTileBank` and OPFS operations.
 */
export function getOrCreateOpfsUtilityWorker(): NativeUorlWorkerClient {
  if (!sharedOpfsUtilityWorker || sharedOpfsUtilityWorker.isDisposed()) {
    sharedOpfsUtilityWorker = new NativeUorlWorkerClient();
  }
  return sharedOpfsUtilityWorker;
}

export async function loadTileBankBytesWithWorker(
  buf: ArrayBuffer | Uint8Array,
  filename: string,
  opts?: { persistToOpfs?: boolean; chunkSizeBytes?: number }
): Promise<{ tileBank: WorkerTileBankMetadata; telemetry: WorkerRuntimeTelemetrySnapshot }> {
  const rawBytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  if (canUseNativeUorlWorker()) {
    const client = getOrCreateOpfsUtilityWorker();
    if (opts?.persistToOpfs) {
      return client.saveTileBankToOpfs(filename, rawBytes, opts.chunkSizeBytes);
    }
    return client.loadTileBankBytes(`uort:${filename}:${Date.now().toString(36)}`, filename, rawBytes);
  }
  const t0 = performance.now();
  const bank = UorAddrTileBank.deserialize(rawBytes);
  const verifyMs = Number(Math.max(0.01, performance.now() - t0).toFixed(2));
  const pager = new OpfsChunkPager({ verifyHashes: true });
  const tileBank: WorkerTileBankMetadata = {
    id: `uort:${filename}`,
    filename,
    fileBytes: rawBytes.byteLength,
    verified: true,
    verifyMs,
    compression: bank.getCompressionStats(),
    matrices: bank.getMatrixSummaries(),
    pagerStats: pager.getStats(),
  };
  const telemetry: WorkerRuntimeTelemetrySnapshot = {
    opfsPager: tileBank.pagerStats,
    activeTileBank: tileBank,
    defaultDecodeBatchSize: 6,
    lastDecodeBatchSize: 6,
    totalBatchedTokens: 0,
    totalDecodeBatches: 0,
    updatedAtIso: new Date().toISOString(),
  };
  publishOpfsRuntimeTelemetry({
    pager: telemetry.opfsPager,
    activeTileBank: {
      filename: tileBank.filename,
      fileBytes: tileBank.fileBytes,
      verified: tileBank.verified,
      verifyMs: tileBank.verifyMs,
      matrixCount: tileBank.matrices.length,
      compression: tileBank.compression,
    },
    source: 'main',
  });
  return { tileBank, telemetry };
}

export async function loadTileBankFromOpfsWithWorker(
  packageId: string
): Promise<{ tileBank: WorkerTileBankMetadata; telemetry: WorkerRuntimeTelemetrySnapshot }> {
  if (!canUseNativeUorlWorker()) {
    throw new Error('Dedicated Web Worker is required for OPFS tile bank loading.');
  }
  const client = getOrCreateOpfsUtilityWorker();
  return client.loadTileBankFromOpfs(packageId);
}

export async function runStage3CTileBankSelfTestInWorker(
  chunkSizeBytes = 4096
): Promise<{ tileBank: WorkerTileBankMetadata; telemetry: WorkerRuntimeTelemetrySnapshot }> {
  if (canUseNativeUorlWorker()) {
    const client = getOrCreateOpfsUtilityWorker();
    return client.runStage3CSelfTest(chunkSizeBytes);
  }
  // Node / no-Worker fallback using deterministic memory OPFS backend
  const memBackend = createMemoryOpfsBackend();
  const pager = new OpfsChunkPager({ backend: memBackend, verifyHashes: true });
  const bank = createCanonicalStage3CTileBankFixture();
  const pkg = await saveTileBankToOpfs(bank, 'stage3c-canonical-8x8.uort', {
    backend: memBackend,
    chunkSizeBytes,
  });
  await loadTileBankWithStatsFromOpfs(pkg.id, { backend: memBackend, pager });
  const warm = await loadTileBankWithStatsFromOpfs(pkg.id, { backend: memBackend, pager });
  const tileBank: WorkerTileBankMetadata = {
    id: `uort-v${pkg.version}:${pkg.filename}`,
    filename: pkg.filename,
    fileBytes: pkg.totalBytes,
    opfsPackageId: pkg.id,
    verified: true,
    verifyMs: warm.verifyMs,
    compression: warm.tileStats,
    matrices: warm.bank.getMatrixSummaries(),
    pagerStats: warm.pagerStats,
  };
  const telemetry: WorkerRuntimeTelemetrySnapshot = {
    opfsPager: warm.pagerStats,
    activeTileBank: tileBank,
    defaultDecodeBatchSize: 6,
    lastDecodeBatchSize: 6,
    totalBatchedTokens: 0,
    totalDecodeBatches: 0,
    updatedAtIso: new Date().toISOString(),
  };
  publishOpfsRuntimeTelemetry({
    pager: warm.pagerStats,
    activeTileBank: {
      filename: tileBank.filename,
      opfsPackageId: tileBank.opfsPackageId,
      fileBytes: tileBank.fileBytes,
      verified: tileBank.verified,
      verifyMs: tileBank.verifyMs,
      matrixCount: tileBank.matrices.length,
      compression: tileBank.compression,
    },
    source: 'main',
  });
  return { tileBank, telemetry };
}
