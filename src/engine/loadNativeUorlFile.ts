import {
  parseHfTokenizerJson,
  parseUorlV2Model,
  verifyLoadedUorlV2Model,
  type SimpleHfBpeTokenizer,
} from './uorLutLoader';
import {
  isUorlV9Buffer,
  parseUorlV9Model,
  UorlV9WasmRunner,
  verifyUorlPackageManifest,
} from './uorLutWasmEngine';
import type { NativeUorlLoadedSession } from './nativeUorlChat';

export interface LoadedCheckpointRecord {
  readonly id: string;
  readonly filename: string;
  readonly version: number;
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

export function buildCheckpointRecord(session: NativeUorlLoadedSession): LoadedCheckpointRecord {
  const v2Hdr = session.v2Model?.header;
  return {
    id: session.id,
    filename: session.filename,
    version: session.version,
    fileBytes: session.fileBytes,
    archSummary: session.archSummary,
    loadedAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
    trained: Boolean(session.trained ?? session.v9Model?.manifest?.trained ?? (v2Hdr ? v2Hdr.trainSteps > 0 : false)),
    wasmSimd: session.wasmSimdEnabled,
    trainSteps: v2Hdr ? v2Hdr.trainSteps : null,
    valBpb: v2Hdr && v2Hdr.valBpb > 0 ? v2Hdr.valBpb : null,
    parityChecksumHex: v2Hdr?.parityChecksumHex ?? null,
    session,
  };
}

export function parseNativeUorlBinaryToSession(
  buf: ArrayBuffer | Uint8Array,
  sourceLabel: string,
  fallbackTokenizer: SimpleHfBpeTokenizer | null = null
): NativeUorlLoadedSession {
  if (isUorlV9Buffer(buf)) {
    const rawBytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
    const v9 = parseUorlV9Model(rawBytes);
    const integrity = verifyUorlPackageManifest(rawBytes, v9);
    if (!integrity.valid) {
      throw new Error(
        `Package manifest SHA-256 verification failed: ${integrity.mismatches.join('; ')}`
      );
    }
    const runner = new UorlV9WasmRunner(v9);
    let parsedTok: SimpleHfBpeTokenizer | null = fallbackTokenizer;
    if (v9.embeddedTokenizerJson) {
      try {
        parsedTok = parseHfTokenizerJson(v9.embeddedTokenizerJson, v9.header.vocabSize);
      } catch {
        parsedTok = fallbackTokenizer;
      }
    }
    return {
      id: `uorl-v${v9.header.version}:${sourceLabel}:${Date.now().toString(36)}`,
      filename: sourceLabel,
      version: v9.header.version,
      fileBytes: v9.fileBytes,
      archSummary: `UORL v${v9.header.version} (${v9.manifest?.trained ? 'trained' : 'untrained'} · ${v9.manifest?.weightEncoding ?? 'bitplane-2bit'})`,
      trained: Boolean(v9.manifest?.trained),
      zeroSoftmax: true,
      wasmSimdEnabled: runner.wasm.simdEnabled,
      tokenizer: parsedTok,
      v9Model: v9,
      v9Runner: runner,
    };
  }

  const model = parseUorlV2Model(buf);
  const report = verifyLoadedUorlV2Model(model, sourceLabel);
  return {
    id: `uorl-v${model.header.version}:${sourceLabel}:${Date.now().toString(36)}`,
    filename: sourceLabel,
    version: model.header.version,
    fileBytes: buf.byteLength,
    archSummary: `${report.tierLabel} · ${model.header.numBlocks} blocks · ${model.header.numExperts} H4 experts`,
    trained: model.header.trainSteps > 0,
    zeroSoftmax: true,
    wasmSimdEnabled: false,
    tokenizer: fallbackTokenizer,
    v2Model: model,
  };
}
