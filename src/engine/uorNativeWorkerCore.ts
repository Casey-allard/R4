/**
 * Pure TypeScript Core for `uorNativeWorker.ts` — testable in Node with `createMemoryOpfsBackend()`
 * and executed inside the browser Web Worker (`uorNativeWorker.ts`).
 *
 * Wires:
 *  - Persistent Worker-side `OpfsChunkPager` (zero main-thread stalls, LRU hot-RAM eviction)
 *  - Stage 3C `UorAddrTileBank` (`8x8` canonical tile codebook) load, verify, and OPFS persistence
 *  - 4–8 token batched decode streaming over `.uor-lut` (UORL v2–v10)
 */

import {
  clampDecodeBatchSize,
  DEFAULT_DECODE_BATCH_SIZE,
  formatNativeBackendLabel,
  type NativeUorlLoadedSession,
  runInProcessNativeUorlBenchmark,
  runInProcessNativeUorlGenerate,
} from './nativeUorlChat.ts';
import type {
  NativeUorlWorkerLoadedMetadata,
  NativeUorlWorkerRequest,
  NativeUorlWorkerResponse,
  WorkerRuntimeTelemetrySnapshot,
  WorkerTileBankMetadata,
} from './nativeUorlWorkerProtocol.ts';
import {
  createCanonicalStage3CTileBankFixture,
  isUorAddrTileBankBuffer,
  loadTileBankWithStatsFromOpfs,
  saveTileBankToOpfs,
  UorAddrTileBank,
} from './uorAddrCodebook.ts';
import {
  parseHfTokenizerJson,
  parseUorlV2Model,
  type SimpleHfBpeTokenizer,
  verifyLoadedUorlV2Model,
} from './uorLutLoader.ts';
import {
  Uorlh2WasmEngine,
  isUorlh2Buffer,
} from './uorlh2WasmEngine.ts';
import {
  benchmarkUorlV9Runner,
  isUorlV9Buffer,
  parseUorlV9Model,
  UorlV9WasmRunner,
  verifyUorlPackageManifest,
} from './uorLutWasmEngine.ts';
import {
  DEFAULT_HOT_CACHE_BUDGET_BYTES,
  loadPackageBytesFromOpfs,
  OpfsChunkPager,
  type OpfsBackendAdapter,
} from './uorOpfsStore.ts';

export interface UorNativeWorkerCoreOptions {
  readonly postMessage: (msg: NativeUorlWorkerResponse) => void;
  readonly opfsBackend?: OpfsBackendAdapter;
  readonly maxHotBytes?: number;
  readonly allowExternalSlicePool?: boolean;
}

export class UorNativeWorkerCore {
  private readonly postRes: (msg: NativeUorlWorkerResponse) => void;
  private readonly opfsBackend?: OpfsBackendAdapter;
  private readonly pager: OpfsChunkPager;
  private readonly allowExternalSlicePool: boolean;
  private nextPoolReqId = 1;
  private readonly pendingPoolResolvers = new Map<number, (activeWorkers: number) => void>();

  private activeSession: NativeUorlLoadedSession | null = null;
  private activeRawBytes: Uint8Array | null = null;
  private activeTileBank: UorAddrTileBank | null = null;
  private activeTileBankMeta: WorkerTileBankMetadata | null = null;
  private customTokenizerJson: string | null = null;
  private readonly abortControllers = new Map<number, AbortController>();

  private lastDecodeBatchSize = DEFAULT_DECODE_BATCH_SIZE;
  private totalBatchedTokens = 0;
  private totalDecodeBatches = 0;

  constructor(opts: UorNativeWorkerCoreOptions) {
    this.postRes = opts.postMessage;
    this.opfsBackend = opts.opfsBackend;
    this.allowExternalSlicePool = Boolean(opts.allowExternalSlicePool);
    this.pager = new OpfsChunkPager({
      backend: opts.opfsBackend,
      maxHotBytes: opts.maxHotBytes ?? DEFAULT_HOT_CACHE_BUDGET_BYTES,
      verifyHashes: true,
    });
  }

  private async initUorlh2PoolWithFallback(engine: Uorlh2WasmEngine): Promise<number> {
    let activeW = await engine.initWorkerPool();
    if (activeW === 1 && this.allowExternalSlicePool) {
      const spec = engine.getExternalPoolInitSpec();
      if (spec && spec.numWorkers > 1) {
        const poolReqId = this.nextPoolReqId++;
        const extW = await new Promise<number>((resolve) => {
          const timer = setTimeout(() => {
            this.pendingPoolResolvers.delete(poolReqId);
            resolve(1);
          }, 6000);
          this.pendingPoolResolvers.set(poolReqId, (w) => {
            clearTimeout(timer);
            resolve(w);
          });
          this.postRes({
            type: 'SPAWN_SLICE_POOL',
            poolReqId,
            sab: spec.sab,
            sharedMem: spec.sharedMem,
            wasmBytes: spec.wasmBytes,
            numWorkers: spec.numWorkers,
            initGen: spec.initGen,
          });
        });
        if (extW > 1) {
          engine.attachExternalWorkerPool(extW, spec.initGen);
          activeW = extW;
        }
      }
    }
    return activeW;
  }

  getPager(): OpfsChunkPager {
    return this.pager;
  }

  getActiveTileBank(): UorAddrTileBank | null {
    return this.activeTileBank;
  }

  buildTelemetrySnapshot(): WorkerRuntimeTelemetrySnapshot {
    return {
      opfsPager: this.pager.getStats(),
      activeTileBank: this.activeTileBankMeta,
      defaultDecodeBatchSize: DEFAULT_DECODE_BATCH_SIZE,
      lastDecodeBatchSize: this.lastDecodeBatchSize,
      totalBatchedTokens: this.totalBatchedTokens,
      totalDecodeBatches: this.totalDecodeBatches,
      updatedAtIso: new Date().toISOString(),
    };
  }

  private loadTileBankBytes(
    id: string,
    filename: string,
    rawBytes: Uint8Array,
    opfsPackageId?: string
  ): WorkerTileBankMetadata {
    const t0 = performance.now();
    const bank = UorAddrTileBank.deserialize(rawBytes);
    const verifyMs = Number(Math.max(0.01, performance.now() - t0).toFixed(2));
    const meta: WorkerTileBankMetadata = {
      id,
      filename,
      fileBytes: rawBytes.byteLength,
      ...(opfsPackageId ? { opfsPackageId } : {}),
      verified: true,
      verifyMs,
      compression: bank.getCompressionStats(),
      matrices: bank.getMatrixSummaries(),
      pagerStats: this.pager.getStats(),
    };
    this.activeTileBank = bank;
    this.activeTileBankMeta = meta;
    return meta;
  }

  private loadRawBytesInWorker(
    id: string,
    filename: string,
    rawBytes: Uint8Array,
    tokenizerJsonOverride?: string | null,
    opfsPackageId?: string
  ): NativeUorlWorkerLoadedMetadata {
    const prevEngine = this.activeSession?.uorlh2Engine;
    const prevRawBytes = this.activeRawBytes;
    const prevCustomTok = this.customTokenizerJson;
    if (tokenizerJsonOverride !== undefined) {
      this.customTokenizerJson = tokenizerJsonOverride;
    }
    const crossOriginIsolated = Boolean(
      (globalThis as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated
    );
    const hardwareConcurrency =
      typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
        ? navigator.hardwareConcurrency
        : 1;

    try {
    if (isUorlh2Buffer(rawBytes)) {
      const engine = new Uorlh2WasmEngine(rawBytes, { allowShared: crossOriginIsolated });
      const tokJson = this.customTokenizerJson ?? null;
      let parsedTok: SimpleHfBpeTokenizer | null = null;
      if (tokJson) {
        try {
          parsedTok = parseHfTokenizerJson(tokJson, engine.vocabSize);
        } catch {
          parsedTok = null;
        }
      }
      const dramKib = (engine.exactDramBytesPerTok(false) / 1024).toFixed(2);
      const archSummary = `UORL-H v2 · Pure S³ INT${engine.header.actPlanes + 1} · ${dramKib} KiB/tok · Zero-FP WASM SIMD128`;
      prevEngine?.dispose();
      if (prevEngine) {
        this.postRes({ type: 'DISPOSE_SLICE_POOL' });
      }
      this.activeRawBytes = rawBytes;
      this.activeSession = {
        id,
        filename,
        version: 2,
        memMode: 10,
        fileBytes: rawBytes.byteLength,
        archSummary,
        trained: true,
        zeroSoftmax: true,
        wasmSimdEnabled: true,
        fullWasmEnabled: true,
        crossOriginIsolated,
        hardwareConcurrency,
        dModel: engine.dModel,
        vocabSize: engine.vocabSize,
        ...(opfsPackageId ? { opfsPackageId } : {}),
        tokenizer: parsedTok,
        uorlh2Engine: engine,
      };
      return {
        id,
        filename,
        version: 2,
        memMode: 10,
        fileBytes: rawBytes.byteLength,
        archSummary,
        trained: true,
        wasmSimdEnabled: true,
        fullWasmEnabled: true,
        crossOriginIsolated,
        hardwareConcurrency,
        dModel: engine.dModel,
        vocabSize: engine.vocabSize,
        numBlocks: 5,
        numExperts: 14400,
        numHeads: 16,
        embeddedTokenizerJson: null,
        ...(opfsPackageId ? { opfsPackageId } : {}),
        pagerStats: this.pager.getStats(),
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
      const bench = benchmarkUorlV9Runner(runner, 512);
      const tokJson = this.customTokenizerJson ?? v9.embeddedTokenizerJson ?? null;
      let parsedTok: SimpleHfBpeTokenizer | null = null;
      if (tokJson) {
        try {
          parsedTok = parseHfTokenizerJson(tokJson, v9.header.vocabSize);
        } catch {
          parsedTok = null;
        }
      }
      const archSummary = `UORL v${v9.header.version} (${v9.manifest?.trained ? 'trained' : 'untrained'} · ${v9.manifest?.weightEncoding ?? 'bitplane-2bit'})`;
      this.activeSession = {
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
      prevEngine?.dispose();
      if (prevEngine) {
        this.postRes({ type: 'DISPOSE_SLICE_POOL' });
      }
      this.activeRawBytes = rawBytes;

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
        pagerStats: this.pager.getStats(),
      };
    }

    const model = parseUorlV2Model(rawBytes);
    const report = verifyLoadedUorlV2Model(model, filename);
    const fullWasmEnabled = Boolean(model.fullWasmEngine);
    const wasmSimdEnabled = Boolean(model.fullWasmEngine || model.v10Experts?.wasmEngine);
    const tokJson = this.customTokenizerJson ?? model.v10EmbeddedTokenizerJson ?? null;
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

    this.activeSession = {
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
    prevEngine?.dispose();
    this.activeRawBytes = rawBytes;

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
      pagerStats: this.pager.getStats(),
    };
    } catch (err) {
      this.activeRawBytes = prevRawBytes;
      this.customTokenizerJson = prevCustomTok;
      throw err;
    }
  }

  async handleRequest(req: NativeUorlWorkerRequest): Promise<void> {
    try {
      if (req.type === 'LOAD_BYTES') {
        const bytes = new Uint8Array(req.bytes);
        if (isUorAddrTileBankBuffer(bytes)) {
          const tileBank = this.loadTileBankBytes(
            req.id,
            req.filename,
            bytes,
            req.opfsPackageId
          );
          this.postRes({
            type: 'TILE_BANK_LOADED',
            reqId: req.reqId,
            tileBank,
            telemetry: this.buildTelemetrySnapshot(),
          });
          return;
        }
        const meta = this.loadRawBytesInWorker(
          req.id,
          req.filename,
          bytes,
          req.tokenizerJson,
          req.opfsPackageId
        );
        if (this.activeSession?.uorlh2Engine) {
          const activeW = await this.initUorlh2PoolWithFallback(this.activeSession.uorlh2Engine);
          const updatedArch = `${meta.archSummary} (W=${activeW})`;
          this.activeSession = {
            ...this.activeSession,
            archSummary: updatedArch,
            activeWorkers: activeW,
          };
          this.postRes({
            type: 'LOADED',
            reqId: req.reqId,
            meta: { ...meta, archSummary: updatedArch, activeWorkers: activeW },
          });
          return;
        }
        this.postRes({ type: 'LOADED', reqId: req.reqId, meta });
        return;
      }

      if (req.type === 'LOAD_OPFS') {
        const { pkg, bytes } = await loadPackageBytesFromOpfs(req.packageId, {
          backend: this.opfsBackend,
          verifyHashes: true,
          pager: this.pager,
        });
        if (pkg.packageKind === 'uor-tile-bank' || isUorAddrTileBankBuffer(bytes)) {
          const tileBank = this.loadTileBankBytes(
            `uort-v${pkg.version}:${pkg.filename}`,
            pkg.filename,
            bytes,
            pkg.id
          );
          this.postRes({
            type: 'TILE_BANK_LOADED',
            reqId: req.reqId,
            tileBank,
            telemetry: this.buildTelemetrySnapshot(),
          });
          return;
        }
        const meta = this.loadRawBytesInWorker(
          `uorl-v${pkg.version}:${pkg.filename}`,
          pkg.filename,
          bytes,
          req.tokenizerJson,
          pkg.id
        );
        if (this.activeSession?.uorlh2Engine) {
          const activeW = await this.initUorlh2PoolWithFallback(this.activeSession.uorlh2Engine);
          const updatedArch = `${meta.archSummary} (W=${activeW})`;
          this.activeSession = {
            ...this.activeSession,
            archSummary: updatedArch,
            activeWorkers: activeW,
          };
          this.postRes({
            type: 'LOADED',
            reqId: req.reqId,
            meta: { ...meta, archSummary: updatedArch, activeWorkers: activeW },
          });
          return;
        }
        this.postRes({ type: 'LOADED', reqId: req.reqId, meta });
        return;
      }

      if (req.type === 'LOAD_TILE_BANK_BYTES') {
        const tileBank = this.loadTileBankBytes(
          req.id,
          req.filename,
          new Uint8Array(req.bytes),
          req.opfsPackageId
        );
        this.postRes({
          type: 'TILE_BANK_LOADED',
          reqId: req.reqId,
          tileBank,
          telemetry: this.buildTelemetrySnapshot(),
        });
        return;
      }

      if (req.type === 'LOAD_TILE_BANK_OPFS') {
        const { bank, pkg, pagerStats, tileStats, verifyMs } = await loadTileBankWithStatsFromOpfs(
          req.packageId,
          { backend: this.opfsBackend, pager: this.pager }
        );
        const tileBank: WorkerTileBankMetadata = {
          id: `uort-v${pkg.version}:${pkg.filename}`,
          filename: pkg.filename,
          fileBytes: pkg.totalBytes,
          opfsPackageId: pkg.id,
          verified: true,
          verifyMs,
          compression: tileStats,
          matrices: bank.getMatrixSummaries(),
          pagerStats,
        };
        this.activeTileBank = bank;
        this.activeTileBankMeta = tileBank;
        this.postRes({
          type: 'TILE_BANK_LOADED',
          reqId: req.reqId,
          tileBank,
          telemetry: this.buildTelemetrySnapshot(),
        });
        return;
      }

      if (req.type === 'SAVE_TILE_BANK_OPFS') {
        const raw = new Uint8Array(req.bytes);
        const bank = UorAddrTileBank.deserialize(raw);
        const pkg = await saveTileBankToOpfs(bank, req.filename, {
          backend: this.opfsBackend,
          chunkSizeBytes: req.chunkSizeBytes,
        });
        const loaded = await loadTileBankWithStatsFromOpfs(pkg.id, {
          backend: this.opfsBackend,
          pager: this.pager,
        });
        const tileBank: WorkerTileBankMetadata = {
          id: `uort-v${pkg.version}:${pkg.filename}`,
          filename: pkg.filename,
          fileBytes: pkg.totalBytes,
          opfsPackageId: pkg.id,
          verified: true,
          verifyMs: loaded.verifyMs,
          compression: loaded.tileStats,
          matrices: loaded.bank.getMatrixSummaries(),
          pagerStats: loaded.pagerStats,
        };
        this.activeTileBank = loaded.bank;
        this.activeTileBankMeta = tileBank;
        this.postRes({
          type: 'TILE_BANK_LOADED',
          reqId: req.reqId,
          tileBank,
          telemetry: this.buildTelemetrySnapshot(),
        });
        return;
      }

      if (req.type === 'RUN_STAGE3C_SELFTEST') {
        const fixtureBank = createCanonicalStage3CTileBankFixture();
        const pkg = await saveTileBankToOpfs(fixtureBank, 'stage3c-canonical-8x8.uort', {
          backend: this.opfsBackend,
          chunkSizeBytes: req.chunkSizeBytes ?? 4096,
        });
        // Cold pass populates OpfsChunkPager + verifies SHA-256 chunks; warm pass proves LRU cache hits
        await loadTileBankWithStatsFromOpfs(pkg.id, {
          backend: this.opfsBackend,
          pager: this.pager,
        });
        const warm = await loadTileBankWithStatsFromOpfs(pkg.id, {
          backend: this.opfsBackend,
          pager: this.pager,
        });

        // Verify dense matvec parity on matrix 0
        const m0 = warm.bank.getMatrix(0);
        const x = new Float32Array(m0.cols);
        for (let i = 0; i < m0.cols; i++) x[i] = Math.sin(i * 0.23 + 0.1);
        const yTile = warm.bank.matvec(0, x);
        const dense = warm.bank.decodeMatrix(0);
        let maxDiff = 0;
        for (let r = 0; r < m0.rows; r++) {
          let acc = 0;
          for (let c = 0; c < m0.cols; c++) acc += dense[r * m0.cols + c] * x[c];
          const diff = Math.abs(yTile[r] - acc);
          if (diff > maxDiff) maxDiff = diff;
        }
        if (maxDiff >= 1e-3) {
          throw new Error(`Stage 3C UOR-ADDR matvec parity mismatch (maxDiff=${maxDiff})`);
        }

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
        this.activeTileBank = warm.bank;
        this.activeTileBankMeta = tileBank;
        this.postRes({
          type: 'TILE_BANK_LOADED',
          reqId: req.reqId,
          tileBank,
          telemetry: this.buildTelemetrySnapshot(),
        });
        return;
      }

      if (req.type === 'GET_TELEMETRY') {
        this.postRes({
          type: 'TELEMETRY',
          reqId: req.reqId,
          telemetry: this.buildTelemetrySnapshot(),
        });
        return;
      }

      if (req.type === 'SET_TOKENIZER') {
        this.customTokenizerJson = req.tokenizerJson;
        if (this.activeSession) {
          const tokJson =
            req.tokenizerJson ??
            this.activeSession.v9Model?.embeddedTokenizerJson ??
            this.activeSession.v2Model?.v10EmbeddedTokenizerJson ??
            null;
          let parsedTok: SimpleHfBpeTokenizer | null = null;
          if (tokJson) {
            const vocab = this.activeSession.vocabSize ?? 32768;
            parsedTok = parseHfTokenizerJson(tokJson, vocab);
          }
          this.activeSession = {
            ...this.activeSession,
            tokenizer: parsedTok,
          };
        }
        this.postRes({ type: 'OK', reqId: req.reqId });
        return;
      }

      if (req.type === 'SLICE_POOL_READY') {
        const resolver = this.pendingPoolResolvers.get(req.poolReqId);
        if (resolver) {
          this.pendingPoolResolvers.delete(req.poolReqId);
          resolver(req.activeWorkers);
        }
        return;
      }

      if (req.type === 'ABORT') {
        this.abortControllers.get(req.reqId)?.abort();
        return;
      }

      if (req.type === 'UNLOAD') {
        if (this.activeSession?.uorlh2Engine) {
          this.activeSession.uorlh2Engine.dispose();
          this.postRes({ type: 'DISPOSE_SLICE_POOL' });
        }
        this.activeSession = null;
        this.activeRawBytes = null;
        this.postRes({ type: 'OK', reqId: req.reqId });
        return;
      }

      if (req.type === 'BENCHMARK') {
        if (!this.activeSession) {
          throw new Error('No native UORL model is loaded in worker.');
        }
        const receipt = runInProcessNativeUorlBenchmark(this.activeSession, req.numTokens, {
          workerOffThread: true,
          rawBytes: this.activeRawBytes ?? undefined,
        });
        this.postRes({ type: 'BENCHMARK_DONE', reqId: req.reqId, receipt });
        return;
      }

      if (req.type === 'GENERATE') {
        if (!this.activeSession) {
          throw new Error('No native UORL model is loaded in worker.');
        }
        const ac = new AbortController();
        this.abortControllers.set(req.reqId, ac);
        const decodeBatchSize = clampDecodeBatchSize(req.decodeBatchSize);
        this.lastDecodeBatchSize = decodeBatchSize;

        try {
          const result = await runInProcessNativeUorlGenerate(this.activeSession, req.prompt, {
            maxNewTokens: req.maxNewTokens,
            repPenaltyQ8: req.repPenaltyQ8,
            repWindow: req.repWindow,
            rawPrompt: req.rawPrompt,
            chatTemplate: req.chatTemplate,
            stopSequences: req.stopSequences,
            decodeBatchSize,
            fastExitStage3A: Boolean(req.fastExitStage3A),
            signal: ac.signal,
            yieldEveryTokens: 16,
            yieldMinMs: 16,
            workerOffThread: true,
            onTokenBatch: (batch) => {
              this.totalBatchedTokens += batch.batchTokenCount;
              this.totalDecodeBatches += 1;
              this.postRes({
                type: 'TOKEN_BATCH',
                reqId: req.reqId,
                batch: {
                  text: batch.text,
                  tokensGenerated: batch.tokensGenerated,
                  tokensPerSec: batch.tokensPerSec,
                  elapsedMs: batch.elapsedMs,
                  cl06Frame: batch.cl06Frame,
                  sparsemaxSupport: batch.sparsemaxSupport,
                  batchTokenCount: batch.batchTokenCount,
                  decodeBatchSize: batch.decodeBatchSize,
                  ...(batch.headBetaQ8 ? { headBetaQ8: [...batch.headBetaQ8] } : {}),
                  ...(batch.headMemRms ? { headMemRms: [...batch.headMemRms] } : {}),
                },
              });
            },
          });

          this.postRes({
            type: 'GENERATE_DONE',
            reqId: req.reqId,
            result: {
              ...result,
              backendLabel:
                result.backendLabel ||
                formatNativeBackendLabel({
                  version: this.activeSession.version,
                  memMode: this.activeSession.memMode,
                  wasmSimdEnabled: this.activeSession.wasmSimdEnabled,
                  fullWasmEnabled: this.activeSession.fullWasmEnabled,
                  isV9: Boolean(this.activeSession.v9Model),
                  workerOffThread: true,
                }),
            },
          });
        } finally {
          this.abortControllers.delete(req.reqId);
        }
        return;
      }
    } catch (err) {
      this.postRes({
        type: 'ERROR',
        reqId: req.reqId,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }
}
