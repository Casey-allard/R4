/**
 * WO-04 Studio Contract Test Harness (Browser + Node.js).
 *
 * Verifies the serving contract between the native Rust/CUDA trainer and the
 * browser/Node UOR-R4 runtime:
 *   1. `.uor-lut` package integrity (header magic, parity/SHA-256 manifest checks
 *      covering tokenizer JSON, chat template, stop rules, and weights payload).
 *   2. Greedy decoding parity (Rung 3): Studio greedy reply matches trainer greedy
 *      reference output character-for-character (and token-for-token when IDs given).
 *   3. Tokenizer stream parity: browser BPE encoding matches the reference token
 *      stream (`.uort` little-endian uint32 IDs or exact round-trip text).
 */

import {
  type SimpleHfBpeTokenizer,
  UORL_V10_VERSION,
  UorlV2RuntimeState,
  decodeIdsHfBpe,
  encodeTextGreedyHfBpe,
  forwardStepExactUorlV2,
  parseHfTokenizerJson,
  parseUorlV2Model,
  verifyLoadedUorlV2Model,
} from './uorLutLoader.ts';
import { verifyExternalTokenizerSha256V10 } from './uorlV10E8.ts';
import {
  type UorlPackageIntegrityReport,
  UorlV9WasmRunner,
  isUorlV9Buffer,
  parseUorlV9Model,
  sha256HexSync,
  verifyUorlPackageManifest,
} from './uorLutWasmEngine.ts';
import { formatPromptWithTemplate } from './nativeUorlChat.ts';

export interface GreedyContractCase {
  readonly prompt: string;
  readonly maxNewTokens: number;
  readonly expectedReply?: string;
  readonly expectedTokenIds?: readonly number[];
  readonly useChatTemplate?: boolean;
}

export interface GreedyContractCaseResult {
  readonly prompt: string;
  readonly actualReply: string;
  readonly actualTokenIds: number[];
  readonly matchedChars: boolean;
  readonly matchedTokenIds: boolean;
  readonly firstMismatchCharIndex: number | null;
}

export interface TokenizerStreamCheckResult {
  readonly checkedTokens: number;
  readonly exactMatch: boolean;
  readonly firstMismatchIndex: number | null;
  readonly roundTripExact: boolean;
}

export interface UorlContractReport {
  readonly formatVersion: number;
  readonly packageSha256: string;
  readonly manifestIntegrity: UorlPackageIntegrityReport | null;
  readonly v2ParityOk: boolean | null;
  readonly trained: boolean | null;
  readonly weightEncoding: string;
  readonly greedyCases: GreedyContractCaseResult[];
  readonly tokenizerCheck: TokenizerStreamCheckResult | null;
  readonly passed: boolean;
  readonly failures: string[];
}

function firstCharDiffIndex(a: string, b: string): number | null {
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    if (a.charCodeAt(i) !== b.charCodeAt(i)) return i;
  }
  return a.length === b.length ? null : len;
}

function decodeGreedyPiece(tokenId: number, tokenizer: SimpleHfBpeTokenizer | null): string {
  if (tokenizer) {
    return decodeIdsHfBpe(tokenizer, [tokenId]);
  }
  const byte = tokenId & 0xff;
  if (byte === 10 || (byte >= 32 && byte <= 126)) {
    return String.fromCharCode(byte);
  }
  return `<tok:${tokenId}>`;
}

function encodeGreedyInput(
  text: string,
  vocabSize: number,
  tokenizer: SimpleHfBpeTokenizer | null
): number[] {
  if (tokenizer) {
    const ids = encodeTextGreedyHfBpe(tokenizer, text);
    if (ids.length > 0) {
      return ids.map((id) => ((id % vocabSize) + vocabSize) % vocabSize);
    }
  }
  const bytes = new TextEncoder().encode(text);
  const out: number[] = [];
  for (let i = 0; i < bytes.length; i++) {
    out.push(((bytes[i] % vocabSize) + vocabSize) % vocabSize);
  }
  return out.length > 0 ? out : [1];
}

function applyStopSequences(text: string, stopSequences: readonly string[]): {
  stopped: boolean;
  trimmed: string;
} {
  for (const seq of stopSequences) {
    if (!seq) continue;
    const idx = text.indexOf(seq);
    if (idx !== -1) {
      return { stopped: true, trimmed: text.slice(0, idx) };
    }
  }
  return { stopped: false, trimmed: text };
}

/**
 * Run deterministic greedy decoding (temperature 0, repetition penalty 0) on a
 * loaded UORL v2–v8 or v9 package so outputs can be compared character-for-character
 * against the native Rust/CUDA trainer.
 */
export async function runUorlContractSuite(params: {
  readonly modelBytes: Uint8Array;
  readonly externalTokenizerJson?: string | null;
  readonly greedyCases: readonly GreedyContractCase[];
  readonly referenceTextForTokenizer?: string;
  readonly referenceUortBytes?: Uint8Array;
}): Promise<UorlContractReport> {
  const { modelBytes, greedyCases } = params;
  const packageSha256 = sha256HexSync(modelBytes);
  const failures: string[] = [];

  if (isUorlV9Buffer(modelBytes)) {
    const model = parseUorlV9Model(modelBytes);
    const manifestIntegrity = verifyUorlPackageManifest(modelBytes, model);
    if (!manifestIntegrity.valid) {
      failures.push(...manifestIntegrity.mismatches);
    }

    const tokSource = model.embeddedTokenizerJson ?? params.externalTokenizerJson ?? null;
    const tokenizer = tokSource ? parseHfTokenizerJson(tokSource, model.header.vocabSize) : null;
    const stopSequences = model.manifest?.stopSequences ?? ['\nUser:'];
    const runner = new UorlV9WasmRunner(model);
    const results: GreedyContractCaseResult[] = [];

    for (const c of greedyCases) {
      runner.reset();
      const inputText =
        c.useChatTemplate !== false
          ? formatPromptWithTemplate(c.prompt, model.manifest?.chatTemplate)
          : c.prompt;
      const promptIds = encodeGreedyInput(inputText, model.header.vocabSize, tokenizer);
      let nextTok = 1;
      for (let i = 0; i < promptIds.length; i++) {
        nextTok = runner.stepToken(promptIds[i]);
      }

      const generatedIds: number[] = [];
      let reply = '';
      for (let step = 0; step < c.maxNewTokens; step++) {
        if (nextTok === 2) break; // <EOS>
        generatedIds.push(nextTok);
        reply += decodeGreedyPiece(nextTok, tokenizer);
        const stopCheck = applyStopSequences(reply, stopSequences);
        if (stopCheck.stopped) {
          reply = stopCheck.trimmed;
          break;
        }
        nextTok = runner.stepToken(nextTok);
      }

      const diffIdx =
        c.expectedReply !== undefined ? firstCharDiffIndex(reply, c.expectedReply) : null;
      const matchedChars = c.expectedReply === undefined || diffIdx === null;
      const matchedTokenIds =
        c.expectedTokenIds === undefined ||
        (generatedIds.length === c.expectedTokenIds.length &&
          generatedIds.every((id, i) => id === c.expectedTokenIds![i]));

      if (!matchedChars) {
        failures.push(
          `Greedy char mismatch for prompt "${c.prompt.slice(0, 32)}" at char ${diffIdx}`
        );
      }
      if (!matchedTokenIds) {
        failures.push(`Greedy token ID mismatch for prompt "${c.prompt.slice(0, 32)}"`);
      }

      results.push({
        prompt: c.prompt,
        actualReply: reply,
        actualTokenIds: generatedIds,
        matchedChars,
        matchedTokenIds,
        firstMismatchCharIndex: diffIdx,
      });
    }

    const tokenizerCheck = evaluateTokenizerContract(
      tokenizer,
      params.referenceTextForTokenizer,
      params.referenceUortBytes
    );
    if (tokenizerCheck && (!tokenizerCheck.exactMatch || !tokenizerCheck.roundTripExact)) {
      failures.push(
        `Tokenizer stream mismatch (first mismatch at index ${tokenizerCheck.firstMismatchIndex ?? 'roundtrip'})`
      );
    }

    return {
      formatVersion: model.header.version,
      packageSha256,
      manifestIntegrity,
      v2ParityOk: null,
      trained: model.manifest?.trained ?? false,
      weightEncoding: model.manifest?.weightEncoding ?? 'bitplane-2bit',
      greedyCases: results,
      tokenizerCheck,
      passed: failures.length === 0,
      failures,
    };
  }

  // UORL v2–v8 and v10 E8 path (e.g. v18.1 / v19 / v10 checkpoints from wick)
  const model = parseUorlV2Model(modelBytes);
  const verification = verifyLoadedUorlV2Model(model, 'contract-checkpoint.uor-lut');
  if (!verification.parityMatchesGpuHeader) {
    const expectedHex = `0x${verification.header.parityChecksum.toString(16).padStart(16, '0')}`;
    failures.push(
      `UORL v${model.header.version} parity checksum mismatch (expected ${expectedHex}, got ${verification.computedParityHex})`
    );
  }
  let tokenizerJsonForV2: string | null = params.externalTokenizerJson ?? null;
  if (model.header.version === UORL_V10_VERSION && model.v10Manifest) {
    if (model.v10EmbeddedTokenizerJson) {
      tokenizerJsonForV2 = model.v10EmbeddedTokenizerJson;
    } else if (params.externalTokenizerJson) {
      try {
        verifyExternalTokenizerSha256V10(model.v10Manifest, params.externalTokenizerJson);
      } catch (err) {
        failures.push(err instanceof Error ? err.message : String(err));
      }
    }
  }
  const tokenizer = tokenizerJsonForV2
    ? parseHfTokenizerJson(tokenizerJsonForV2, model.header.vocabSize)
    : null;
  const results: GreedyContractCaseResult[] = [];

  for (const c of greedyCases) {
    const state = new UorlV2RuntimeState(model.header);
    const inputText =
      c.useChatTemplate !== false ? formatPromptWithTemplate(c.prompt) : c.prompt;
    const promptIds = encodeGreedyInput(inputText, model.header.vocabSize, tokenizer);
    let nextTok = 1;
    for (let i = 0; i < promptIds.length; i++) {
      nextTok = forwardStepExactUorlV2(model, state, promptIds[i], false);
    }

    const generatedIds: number[] = [];
    let reply = '';
    for (let step = 0; step < c.maxNewTokens; step++) {
      if (nextTok === 2) break;
      generatedIds.push(nextTok);
      reply += decodeGreedyPiece(nextTok, tokenizer);
      const stopCheck = applyStopSequences(reply, ['\nUser:']);
      if (stopCheck.stopped) {
        reply = stopCheck.trimmed;
        break;
      }
      nextTok = forwardStepExactUorlV2(model, state, nextTok, true);
    }

    const diffIdx =
      c.expectedReply !== undefined ? firstCharDiffIndex(reply, c.expectedReply) : null;
    const matchedChars = c.expectedReply === undefined || diffIdx === null;
    const matchedTokenIds =
      c.expectedTokenIds === undefined ||
      (generatedIds.length === c.expectedTokenIds.length &&
        generatedIds.every((id, i) => id === c.expectedTokenIds![i]));

    if (!matchedChars) {
      failures.push(
        `Greedy char mismatch for prompt "${c.prompt.slice(0, 32)}" at char ${diffIdx}`
      );
    }
    if (!matchedTokenIds) {
      failures.push(`Greedy token ID mismatch for prompt "${c.prompt.slice(0, 32)}"`);
    }

    results.push({
      prompt: c.prompt,
      actualReply: reply,
      actualTokenIds: generatedIds,
      matchedChars,
      matchedTokenIds,
      firstMismatchCharIndex: diffIdx,
    });
  }

  const tokenizerCheck = evaluateTokenizerContract(
    tokenizer,
    params.referenceTextForTokenizer,
    params.referenceUortBytes
  );
  if (tokenizerCheck && (!tokenizerCheck.exactMatch || !tokenizerCheck.roundTripExact)) {
    failures.push(
      `Tokenizer stream mismatch (first mismatch at index ${tokenizerCheck.firstMismatchIndex ?? 'roundtrip'})`
    );
  }

  return {
    formatVersion: model.header.version,
    packageSha256,
    manifestIntegrity: null,
    v2ParityOk: verification.parityMatchesGpuHeader,
    trained: model.v10Ext ? model.v10Ext.trained : null,
    weightEncoding:
      model.header.version === UORL_V10_VERSION
        ? (model.v10Manifest?.weight_code ?? 'e8-2level-sharehalf-g64')
        : 'bitplane-2bit',
    greedyCases: results,
    tokenizerCheck,
    passed: failures.length === 0,
    failures,
  };
}

/**
 * Check browser BPE encoding against a reference `.uort` binary token stream
 * (matching `UortDataset::parse_tokens_bytes` in `uor-r4-core/src/model.rs`:
 * 64-byte `"UORT"` v1 header [magic, version:u32=1, count:u64, vocab_size:u32, zero-pad]
 * followed by little-endian `u16` token IDs, or raw headerless `u16le`) and exact UTF-8 round-trip.
 */
export function evaluateTokenizerContract(
  tokenizer: SimpleHfBpeTokenizer | null,
  referenceText?: string,
  referenceUortBytes?: Uint8Array
): TokenizerStreamCheckResult | null {
  if (!tokenizer || referenceText === undefined) return null;
  const encoded = encodeTextGreedyHfBpe(tokenizer, referenceText);
  const decoded = decodeIdsHfBpe(tokenizer, encoded);
  const roundTripExact = decoded === referenceText;

  if (!referenceUortBytes) {
    return {
      checkedTokens: encoded.length,
      exactMatch: roundTripExact,
      firstMismatchIndex: roundTripExact ? null : 0,
      roundTripExact,
    };
  }

  // Exact UORT v1 parser (matches crates/uor-r4-core/src/model.rs::UortDataset::parse_tokens_bytes)
  let byteOffset = 0;
  let headerCount: number | null = null;
  if (
    referenceUortBytes.byteLength >= 64 &&
    referenceUortBytes[0] === 0x55 &&
    referenceUortBytes[1] === 0x4f &&
    referenceUortBytes[2] === 0x52 &&
    referenceUortBytes[3] === 0x54
  ) {
    const hdrDv = new DataView(
      referenceUortBytes.buffer,
      referenceUortBytes.byteOffset,
      64
    );
    const version = hdrDv.getUint32(4, true);
    if (version !== 1) {
      throw new Error(`Unsupported UORT header version ${version} (expected 1)`);
    }
    const lo = hdrDv.getUint32(8, true);
    const hi = hdrDv.getUint32(12, true);
    headerCount = lo + hi * 0x100000000;
    byteOffset = 64;
  }

  const availU16 = Math.floor((referenceUortBytes.byteLength - byteOffset) / 2);
  const refCount = headerCount && headerCount > 0 ? Math.min(availU16, headerCount) : availU16;
  const dv = new DataView(
    referenceUortBytes.buffer,
    referenceUortBytes.byteOffset + byteOffset,
    refCount * 2
  );
  const cmpLen = Math.min(encoded.length, refCount);
  let firstMismatchIndex: number | null = null;
  for (let i = 0; i < cmpLen; i++) {
    const refId = dv.getUint16(i * 2, true);
    if (encoded[i] !== refId) {
      firstMismatchIndex = i;
      break;
    }
  }
  if (firstMismatchIndex === null && encoded.length !== refCount) {
    firstMismatchIndex = cmpLen;
  }

  return {
    checkedTokens: cmpLen,
    exactMatch: firstMismatchIndex === null,
    firstMismatchIndex,
    roundTripExact,
  };
}
