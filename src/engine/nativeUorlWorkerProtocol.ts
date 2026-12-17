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
}

export interface NativeUorlWorkerTokenBatch {
  readonly text: string;
  readonly tokensGenerated: number;
  readonly tokensPerSec: number;
  readonly elapsedMs: number;
  readonly cl06Frame: number;
  readonly sparsemaxSupport: number;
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
    }
  | {
      type: 'BENCHMARK';
      reqId: number;
      numTokens: number;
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
