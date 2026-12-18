/**
 * `UORD` v1 — Binary Top-K Sparse Teacher Distillation Packet (Lane 2).
 *
 * Byte-for-byte compatible with `scripts/lane2/distill_and_rlvr.py`:
 *   - 24-byte header (little-endian): magic(0x554f5244), version(1), numTokens, topK, vocabSize, flags
 *   - Per-token record: uint32 tokenId + topK * (uint32 candidateId, int16 q88LogProb)
 *   - Trailing 32-byte SHA-256 digest over payload bytes
 */

import { sha256HexSyncV10 } from './uorlV10E8.ts';

export const UORD_MAGIC = 0x554f5244; // 'UORD'
export const UORD_VERSION = 1;
export const UORD_HEADER_BYTES = 24;
export const UORD_DIGEST_BYTES = 32;

export interface UordCandidate {
  readonly id: number;
  /** Signed Q8.8 fixed-point log probability (logProb * 256, clamped to [-32768..32767]). */
  readonly q88LogProb: number;
}

export interface UordTokenTarget {
  readonly tokenId: number;
  readonly candidates: readonly UordCandidate[];
}

export interface UordPacket {
  readonly version: number;
  readonly numTokens: number;
  readonly topK: number;
  readonly vocabSize: number;
  readonly flags: number;
  readonly tokens: readonly UordTokenTarget[];
  readonly sha256Hex: string;
}

export interface UordShardEntry {
  readonly index: number;
  readonly filename: string;
  readonly numTokens: number;
  readonly byteLength: number;
  readonly tokenOffsetStart: number;
  readonly tokenOffsetEnd: number;
  readonly sha256: string;
  readonly uorAddr: string;
}

export interface UordShardManifest {
  readonly schemaVersion: 1;
  readonly format: 'UORD-v1-shards';
  readonly vocabSize: number;
  readonly topK: number;
  readonly flags: number;
  readonly tokensPerShard: number;
  readonly totalTokens: number;
  readonly totalBytes: number;
  readonly shardCount: number;
  readonly shards: readonly UordShardEntry[];
  readonly manifestSha256: string;
  readonly manifestUorAddr: string;
}

export function parseUordShardManifest(jsonText: string): UordShardManifest {
  const parsed = JSON.parse(jsonText) as Partial<UordShardManifest>;
  if (
    !parsed ||
    parsed.schemaVersion !== 1 ||
    parsed.format !== 'UORD-v1-shards' ||
    !Array.isArray(parsed.shards) ||
    typeof parsed.manifestSha256 !== 'string'
  ) {
    throw new Error('Invalid UORD v1 shard manifest JSON.');
  }
  return parsed as UordShardManifest;
}

export function floatLogProbToQ88(logProb: number): number {
  const scaled = Math.round(logProb * 256);
  return Math.max(-32768, Math.min(32767, scaled));
}

export function q88ToFloatLogProb(q88: number): number {
  return q88 / 256;
}

export function encodeUordPacket(opts: {
  vocabSize: number;
  topK: number;
  tokens: readonly UordTokenTarget[];
  flags?: number;
}): Uint8Array {
  const { vocabSize, topK, tokens, flags = 0 } = opts;
  if (topK < 1 || topK > 256) {
    throw new RangeError(`UORD topK must be in [1..256], got ${topK}`);
  }
  const numTokens = tokens.length;
  const recordBytes = 4 + topK * 6;
  const payloadBytes = UORD_HEADER_BYTES + numTokens * recordBytes;
  const out = new Uint8Array(payloadBytes + UORD_DIGEST_BYTES);
  const dv = new DataView(out.buffer);

  dv.setUint32(0, UORD_MAGIC, true);
  dv.setUint32(4, UORD_VERSION, true);
  dv.setUint32(8, numTokens, true);
  dv.setUint32(12, topK, true);
  dv.setUint32(16, vocabSize, true);
  dv.setUint32(20, flags, true);

  let cursor = UORD_HEADER_BYTES;
  for (let i = 0; i < numTokens; i++) {
    const rec = tokens[i];
    if (rec.candidates.length !== topK) {
      throw new Error(`Token ${i} has ${rec.candidates.length} candidates, expected ${topK}`);
    }
    dv.setUint32(cursor, rec.tokenId >>> 0, true);
    cursor += 4;
    for (let k = 0; k < topK; k++) {
      const c = rec.candidates[k];
      if (c.id < 0 || c.id >= vocabSize) {
        throw new RangeError(`Candidate id ${c.id} out of vocabSize ${vocabSize}`);
      }
      dv.setUint32(cursor, c.id >>> 0, true);
      dv.setInt16(cursor + 4, Math.max(-32768, Math.min(32767, Math.round(c.q88LogProb))), true);
      cursor += 6;
    }
  }

  const sha256Hex = sha256HexSyncV10(out.subarray(0, payloadBytes));
  for (let i = 0; i < 32; i++) {
    out[payloadBytes + i] = parseInt(sha256Hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

export function decodeUordPacket(rawBytes: Uint8Array): UordPacket {
  if (rawBytes.byteLength < UORD_HEADER_BYTES + UORD_DIGEST_BYTES) {
    throw new Error(`Truncated UORD packet (${rawBytes.byteLength} bytes)`);
  }
  const payloadEnd = rawBytes.byteLength - UORD_DIGEST_BYTES;
  const expectedHex = sha256HexSyncV10(rawBytes.subarray(0, payloadEnd));
  let actualHex = '';
  for (let i = 0; i < 32; i++) {
    actualHex += rawBytes[payloadEnd + i].toString(16).padStart(2, '0');
  }
  if (actualHex !== expectedHex) {
    throw new Error(`UORD SHA-256 mismatch (expected ${expectedHex}, got ${actualHex})`);
  }

  const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);
  const magic = dv.getUint32(0, true);
  const version = dv.getUint32(4, true);
  if (magic !== UORD_MAGIC || version !== UORD_VERSION) {
    throw new Error(`Invalid UORD header (0x${magic.toString(16)} v${version})`);
  }

  const numTokens = dv.getUint32(8, true);
  const topK = dv.getUint32(12, true);
  const vocabSize = dv.getUint32(16, true);
  const flags = dv.getUint32(20, true);
  const expectedPayload = UORD_HEADER_BYTES + numTokens * (4 + topK * 6);
  if (expectedPayload !== payloadEnd) {
    throw new Error(`UORD payload length mismatch: ${payloadEnd} !== ${expectedPayload}`);
  }

  const tokens: UordTokenTarget[] = [];
  let cursor = UORD_HEADER_BYTES;
  for (let i = 0; i < numTokens; i++) {
    const tokenId = dv.getUint32(cursor, true);
    cursor += 4;
    const candidates: UordCandidate[] = [];
    for (let k = 0; k < topK; k++) {
      const id = dv.getUint32(cursor, true);
      const q88LogProb = dv.getInt16(cursor + 4, true);
      if (id >= vocabSize) {
        throw new RangeError(`Candidate id ${id} exceeds vocabSize ${vocabSize}`);
      }
      candidates.push({ id, q88LogProb });
      cursor += 6;
    }
    tokens.push({ tokenId, candidates });
  }

  return { version, numTokens, topK, vocabSize, flags, tokens, sha256Hex: expectedHex };
}
