/**
 * Shared Worker Protocol Types for Dedicated Native UORL (`.uor-lut`) Runtime.
 */

import type { UorlV2VerificationReport } from './uorLutLoader.ts';
import type {
  UorlPackageIntegrityReport,
  UorlV9BenchmarkResult,
  UorlV9Manifest,
} from './uorLutWasmEngine.ts';
import type { UorlV10Manifest } from './uorlV10E8.ts';
import type { OtelUorTrace } from './telemetry.ts';
import type { OpfsChunkPagerStats, OpfsTileBankStats } from './uorOpfsStore.ts';

export interface WorkerTileBankMatrixSummary {
  readonly name: string;
  readonly rows: number;
  readonly cols: number;
  readonly tilesY: number;
  readonly tilesX: number;
  readonly slotCount: number;
}

export interface WorkerTileBankMetadata {
  readonly id: string;
  readonly filename: string;
  readonly fileBytes: number;
  readonly opfsPackageId?: string;
  readonly verified: boolean;
  readonly verifyMs: number;
  readonly compression: OpfsTileBankStats;
  readonly matrices: readonly WorkerTileBankMatrixSummary[];
  readonly pagerStats: OpfsChunkPagerStats;
}

export interface WorkerRuntimeTelemetrySnapshot {
  readonly opfsPager: OpfsChunkPagerStats;
  readonly activeTileBank: WorkerTileBankMetadata | null;
  readonly defaultDecodeBatchSize: number;
  readonly lastDecodeBatchSize: number;
  readonly totalBatchedTokens: number;
  readonly totalDecodeBatches: number;
  readonly updatedAtIso: string;
}

export interface NativeUorlBenchmarkReceipt {
  readonly filename: string;
  readonly version: number;
  readonly memMode?: number;
  readonly trained: boolean;
  readonly fileMb: number;
  readonly backend: string;
  readonly workerOffThread: boolean;
  readonly wasmSimdEnabled: boolean;
  readonly fullWasmEnabled: boolean;
  readonly crossOriginIsolated: boolean;
  readonly hardwareConcurrency: number;
  readonly parityValid: boolean;
  readonly parityLabel: string;
  readonly coldVerifyMs: number;
  readonly prefillTokens: number;
  readonly prefillMs: number;
  readonly prefillTokPerSec: number;
  readonly decodeTokens: number;
  readonly decodeMs: number;
  readonly decodeTokPerSec: number;
  readonly totalElapsedMs: number;
  readonly headBetaQ8?: readonly number[];
  readonly timestampIso: string;
}

export interface NativeUorlWorkerLoadedMetadata {
  readonly id: string;
  readonly filename: string;
  readonly version: number;
  readonly memMode?: number;
  readonly fileBytes: number;
  readonly archSummary: string;
  readonly trained: boolean;
  readonly wasmSimdEnabled: boolean;
  readonly fullWasmEnabled: boolean;
  readonly crossOriginIsolated: boolean;
  readonly hardwareConcurrency: number;
  readonly activeWorkers?: number;
  readonly dModel: number;
  readonly vocabSize: number;
  readonly numBlocks: number;
  readonly numExperts: number;
  readonly numHeads: number;
  readonly embeddedTokenizerJson: string | null;
  readonly v10Manifest?: UorlV10Manifest;
  readonly v9Manifest?: UorlV9Manifest;
  readonly v9Bench?: UorlV9BenchmarkResult;
  readonly v9Integrity?: UorlPackageIntegrityReport;
  readonly v2Report?: UorlV2VerificationReport;
  readonly opfsPackageId?: string;
  readonly pagerStats?: OpfsChunkPagerStats;
}

export interface NativeUorlWorkerTokenBatch {
  readonly text: string;
  readonly tokensGenerated: number;
  readonly tokensPerSec: number;
  readonly elapsedMs: number;
  readonly cl06Frame: number;
  readonly sparsemaxSupport: number;
  readonly batchTokenCount?: number;
  readonly decodeBatchSize?: number;
  readonly headBetaQ8?: readonly number[];
  readonly headMemRms?: readonly number[];
}

export interface NativeUorlWorkerGenerateResult {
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
  readonly decodeBatchSize?: number;
  readonly decodeBatchCount?: number;
  readonly headBetaQ8?: readonly number[];
  readonly headMemRms?: readonly number[];
  readonly trace: OtelUorTrace;
}

export type NativeUorlWorkerRequest =
  | {
      type: 'LOAD_BYTES';
      reqId: number;
      id: string;
      filename: string;
      bytes: ArrayBuffer;
      tokenizerJson?: string | null;
      opfsPackageId?: string;
    }
  | {
      type: 'LOAD_OPFS';
      reqId: number;
      packageId: string;
      tokenizerJson?: string | null;
    }
  | {
      type: 'LOAD_TILE_BANK_BYTES';
      reqId: number;
      id: string;
      filename: string;
      bytes: ArrayBuffer;
      opfsPackageId?: string;
    }
  | {
      type: 'LOAD_TILE_BANK_OPFS';
      reqId: number;
      packageId: string;
    }
  | {
      type: 'SAVE_TILE_BANK_OPFS';
      reqId: number;
      filename: string;
      bytes: ArrayBuffer;
      chunkSizeBytes?: number;
    }
  | {
      type: 'RUN_STAGE3C_SELFTEST';
      reqId: number;
      chunkSizeBytes?: number;
    }
  | {
      type: 'GET_TELEMETRY';
      reqId: number;
    }
  | {
      type: 'SET_TOKENIZER';
      reqId: number;
      tokenizerJson: string | null;
    }
  | {
      type: 'GENERATE';
      reqId: number;
      prompt: string;
      maxNewTokens: number;
      repPenaltyQ8: number;
      repWindow: number;
      rawPrompt?: boolean;
      chatTemplate?: string;
      stopSequences?: readonly string[];
      decodeBatchSize?: number;
      fastExitStage3A?: boolean;
    }
  | {
      type: 'BENCHMARK';
      reqId: number;
      numTokens: number;
    }
  | {
      type: 'SLICE_POOL_READY';
      reqId: number;
      poolReqId: number;
      activeWorkers: number;
    }
  | {
      type: 'ABORT';
      reqId: number;
    }
  | {
      type: 'UNLOAD';
      reqId: number;
    };

export type NativeUorlWorkerResponse =
  | {
      type: 'LOADED';
      reqId: number;
      meta: NativeUorlWorkerLoadedMetadata;
    }
  | {
      type: 'SPAWN_SLICE_POOL';
      poolReqId: number;
      sab: SharedArrayBuffer;
      sharedMem: WebAssembly.Memory;
      wasmBytes: Uint8Array;
      numWorkers: number;
      initGen: number;
    }
  | {
      type: 'DISPOSE_SLICE_POOL';
    }
  | {
      type: 'TILE_BANK_LOADED';
      reqId: number;
      tileBank: WorkerTileBankMetadata;
      telemetry: WorkerRuntimeTelemetrySnapshot;
    }
  | {
      type: 'TELEMETRY';
      reqId: number;
      telemetry: WorkerRuntimeTelemetrySnapshot;
    }
  | {
      type: 'TOKEN_BATCH';
      reqId: number;
      batch: NativeUorlWorkerTokenBatch;
    }
  | {
      type: 'GENERATE_DONE';
      reqId: number;
      result: NativeUorlWorkerGenerateResult;
    }
  | {
      type: 'BENCHMARK_DONE';
      reqId: number;
      receipt: NativeUorlBenchmarkReceipt;
    }
  | {
      type: 'OK';
      reqId: number;
    }
  | {
      type: 'ERROR';
      reqId: number;
      error: string;
    };
