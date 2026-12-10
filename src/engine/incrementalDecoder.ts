/**
 * Pure Compute & Streaming Helpers for UOR-R4 Local Inference:
 *  1. IEEE-754 FP16 Scale Packing (`packFloat32ScalesToFp16U32`) — halves WebGPU scale VRAM &
 *     memory bandwidth using universal core WGSL `unpack2x16float` (no optional f16 extension).
 *  2. O(1) Incremental Token Decoder (`IncrementalTokenDecoder`) — avoids O(N^2) full-sequence
 *     BPE re-decoding on every generated token while preserving UTF-8 & SentencePiece boundaries.
 *  3. 2-Pass Tiled Online Tsallis-256 FlashAttention reference (`tiledTsallis256AttentionRef`) —
 *     matches the WGSL tiled FlashDecoding kernel without any 3,072-token shared-memory cap.
 */

const _f32Scratch = new Float32Array(1);
const _u32Scratch = new Uint32Array(_f32Scratch.buffer);

/**
 * Convert a single IEEE-754 float32 to IEEE-754 binary16 (uint16 bits),
 * using round-to-nearest-even and clamping overflow to +/-65504 so weights never become NaN/Inf.
 */
export function float32ToFloat16Bits(val: number): number {
  _f32Scratch[0] = val;
  const bits = _u32Scratch[0];
  const sign = (bits >>> 16) & 0x8000;
  let exp = ((bits >>> 23) & 0xff) - 127;
  let mant = bits & 0x7fffff;

  if (exp === 128) {
    // Inf or NaN -> clamp to max finite fp16 for safety on scale factors
    return sign | 0x7bff;
  }

  if (exp > 15) {
    // Overflow -> clamp to max finite fp16 (65504)
    return sign | 0x7bff;
  }

  if (exp < -14) {
    // Subnormal or underflow to zero
    if (exp < -24) {
      return sign;
    }
    mant |= 0x800000;
    const shift = -14 - exp + 13;
    const half = 1 << (shift - 1);
    const rem = mant & ((1 << shift) - 1);
    let sub = mant >>> shift;
    if (rem > half || (rem === half && (sub & 1) !== 0)) {
      sub++;
    }
    return sign | sub;
  }

  // Normal fp16
  let hExp = exp + 15;
  const rem = mant & 0x1fff;
  let hMant = mant >>> 13;
  if (rem > 0x1000 || (rem === 0x1000 && (hMant & 1) !== 0)) {
    hMant++;
    if (hMant === 0x400) {
      hMant = 0;
      hExp++;
      if (hExp >= 31) {
        return sign | 0x7bff;
      }
    }
  }
  return sign | (hExp << 10) | hMant;
}

/**
 * Convert IEEE-754 binary16 (uint16 bits) back to float32 (exact match to WGSL `unpack2x16float`).
 */
export function float16BitsToFloat32(h: number): number {
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x3ff;

  if (exp === 0) {
    if (mant === 0) {
      _u32Scratch[0] = sign;
      return _f32Scratch[0];
    }
    // Subnormal
    let m = mant;
    let e = -14;
    while ((m & 0x400) === 0) {
      m <<= 1;
      e--;
    }
    m &= 0x3ff;
    _u32Scratch[0] = sign | ((e + 127) << 23) | (m << 13);
    return _f32Scratch[0];
  }

  if (exp === 31) {
    _u32Scratch[0] = sign | 0x7f800000 | (mant << 13);
    return _f32Scratch[0];
  }

  _u32Scratch[0] = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  return _f32Scratch[0];
}

/**
 * Pack pairs of float32 block scales into a Uint32Array (2 × FP16 per u32).
 * Matches WGSL `unpack2x16float(wScales[idx >> 1u])`:
 *   - even index `idx` -> `.x` (low 16 bits)
 *   - odd index `idx`  -> `.y` (high 16 bits)
 */
export function packFloat32ScalesToFp16U32(scales: Float32Array): Uint32Array {
  const pairCount = Math.max(1, Math.ceil(scales.length / 2));
  const out = new Uint32Array(pairCount);
  for (let i = 0; i < pairCount; i++) {
    const lo = i * 2 < scales.length ? float32ToFloat16Bits(scales[i * 2]) : 0;
    const hi = i * 2 + 1 < scales.length ? float32ToFloat16Bits(scales[i * 2 + 1]) : 0;
    out[i] = (lo | (hi << 16)) >>> 0;
  }
  return out;
}

/**
 * Unpack a Uint32Array of FP16 pairs back to Float32Array of exact `length`.
 */
export function unpackFp16U32ToFloat32(packed: Uint32Array, length: number): Float32Array {
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    const word = packed[i >>> 1];
    const bits = (i & 1) === 0 ? word & 0xffff : (word >>> 16) & 0xffff;
    out[i] = float16BitsToFloat32(bits);
  }
  return out;
}

export interface TokenDecoderLike {
  decode(ids: readonly number[], skipSpecialTokens?: boolean): string;
}

/**
 * O(1) amortized incremental BPE/SentencePiece streaming decoder.
 *
 * Instead of re-decoding `generatedIds[0..N-1]` from scratch on every single token (O(N^2)),
 * this decoder keeps a committed string prefix and decodes only a bounded sliding tail window
 * (`anchor + activeTail`, <= 16 tokens), preserving exact multi-byte UTF-8 and BPE spacing parity.
 */
export class IncrementalTokenDecoder {
  private readonly tokenizer: TokenDecoderLike;
  private readonly prefix: string;
  private readonly ids: number[] = [];
  private committedCount = 0;
  private committedText = '';
  private currentText: string;

  // Keep a small anchor before committedCount so SentencePiece / byte-BPE spacing stays identical
  private readonly anchorSize = 4;
  private readonly commitBatch = 8;
  private readonly keepTail = 4;

  constructor(tokenizer: TokenDecoderLike, forcedPrefix = '') {
    this.tokenizer = tokenizer;
    this.prefix = forcedPrefix;
    this.currentText = forcedPrefix;
  }

  getText(): string {
    return this.currentText;
  }

  /**
   * Append a newly generated token ID in O(1) amortized time and return the exact newly
   * completed text delta + full decoded string.
   */
  push(tokenId: number): { fullText: string; delta: string } {
    const prevText = this.currentText;
    this.ids.push(tokenId);

    const anchorStart = Math.max(0, this.committedCount - this.anchorSize);
    const anchorIds = this.ids.slice(anchorStart, this.committedCount);
    const windowIds = this.ids.slice(anchorStart);

    const anchorStr = anchorIds.length > 0 ? this.tokenizer.decode(anchorIds, true) : '';
    const windowStr = this.tokenizer.decode(windowIds, true);

    let tailStr: string;
    if (anchorStr.length === 0) {
      tailStr = windowStr;
    } else if (windowStr.startsWith(anchorStr)) {
      tailStr = windowStr.slice(anchorStr.length);
    } else {
      // Rare BPE merge across anchor boundary -> fall back cleanly to full decode and re-anchor
      const full = this.tokenizer.decode(this.ids, true);
      this.committedCount = 0;
      this.committedText = '';
      this.currentText = this.prefix + full;
      const delta = this.currentText.startsWith(prevText)
        ? this.currentText.slice(prevText.length)
        : this.currentText.slice(Math.min(prevText.length, this.currentText.length));
      return { fullText: this.currentText, delta };
    }

    this.currentText = this.prefix + this.committedText + tailStr;

    // Advance committed boundary periodically when tail is safely past any multi-byte UTF-8 sequence
    const uncommitted = this.ids.length - this.committedCount;
    if (uncommitted >= this.commitBatch + this.keepTail && !tailStr.includes('\uFFFD')) {
      const nextCommitCount = this.ids.length - this.keepTail;
      const nextSlice = this.ids.slice(anchorStart, nextCommitCount);
      const nextSliceStr = this.tokenizer.decode(nextSlice, true);
      if (
        !nextSliceStr.endsWith('\uFFFD') &&
        (anchorStr.length === 0 || nextSliceStr.startsWith(anchorStr))
      ) {
        const newlyCommitted = anchorStr.length === 0
          ? nextSliceStr
          : nextSliceStr.slice(anchorStr.length);
        // Verify that keeping the new boundary still produces exact concatenation
        const verifyTailWindow = this.ids.slice(Math.max(0, nextCommitCount - this.anchorSize));
        const verifyAnchor = this.ids.slice(
          Math.max(0, nextCommitCount - this.anchorSize),
          nextCommitCount
        );
        const verifyAnchorStr = verifyAnchor.length > 0 ? this.tokenizer.decode(verifyAnchor, true) : '';
        const verifyWindowStr = this.tokenizer.decode(verifyTailWindow, true);
        if (
          verifyWindowStr.startsWith(verifyAnchorStr) &&
          this.committedText + newlyCommitted + verifyWindowStr.slice(verifyAnchorStr.length) ===
            this.committedText + tailStr
        ) {
          this.committedText += newlyCommitted;
          this.committedCount = nextCommitCount;
        }
      }
    }

    const delta = this.currentText.startsWith(prevText)
      ? this.currentText.slice(prevText.length)
      : '';
    return { fullText: this.currentText, delta };
  }

  /**
   * Reset decoder state to an exact token array (e.g. after repeating n-gram loop trimming).
   */
  resetTo(ids: readonly number[]): string {
    this.ids.length = 0;
    for (let i = 0; i < ids.length; i++) this.ids.push(ids[i]);
    const full = this.tokenizer.decode(this.ids, true);
    this.committedCount = 0;
    this.committedText = '';
    this.currentText = this.prefix + full;
    return this.currentText;
  }
}

/**
 * Pure reference implementation of 2-pass Tiled Online Tsallis-256 FlashAttention (tileSize = 64).
 * Zero full-length `scores[]` array allocation -> supports arbitrary context lengths (4K, 8K, 16K+)
 * with identical numerical results to full-buffer Tsallis-256 / Softmax attention.
 */
export function tiledTsallis256AttentionRef(params: {
  q: Float32Array;
  kCache: Float32Array; // [seqLen * headDim]
  vCache: Float32Array; // [seqLen * headDim]
  seqLen: number;
  headDim: number;
  attnScale: number;
  useSparsemax: boolean;
  tileSize?: number;
}): Float32Array {
  const { q, kCache, vCache, seqLen, headDim, attnScale, useSparsemax } = params;
  const tileSize = params.tileSize ?? 64;

  // Pass 1: Streaming max over all KV positions (zero scores[] buffer)
  let maxScore = -1e30;
  for (let t = 0; t < seqLen; t++) {
    let dot = 0;
    const kOff = t * headDim;
    for (let i = 0; i < headDim; i++) {
      dot += q[i] * kCache[kOff + i];
    }
    const sc = dot * attnScale;
    if (sc > maxScore) maxScore = sc;
  }

  // Pass 2: Tiled weight computation + sparse V aggregation (tile buffer size = tileSize)
  const tileWeights = new Float32Array(tileSize);
  const out = new Float32Array(headDim);
  let sumW = 0;

  for (let tileBase = 0; tileBase < seqLen; tileBase += tileSize) {
    const tileLen = Math.min(tileSize, seqLen - tileBase);
    for (let j = 0; j < tileLen; j++) {
      const t = tileBase + j;
      let dot = 0;
      const kOff = t * headDim;
      for (let i = 0; i < headDim; i++) {
        dot += q[i] * kCache[kOff + i];
      }
      const d = dot * attnScale - maxScore;
      let w = 0;
      if (useSparsemax) {
        if (d > -16.0) {
          let u = Math.min(1.0, Math.max(0.0, 1.0 + d * 0.00390625));
          u = u * u;
          u = u * u;
          u = u * u;
          u = u * u;
          u = u * u;
          u = u * u;
          u = u * u;
          u = u * u;
          w = u;
        }
      } else {
        w = Math.exp(d);
      }
      tileWeights[j] = w;
      sumW += w;
    }

    for (let j = 0; j < tileLen; j++) {
      const wt = tileWeights[j];
      if (wt > 0) {
        const vOff = (tileBase + j) * headDim;
        for (let i = 0; i < headDim; i++) {
          out[i] += wt * vCache[vOff + i];
        }
      }
    }
  }

  const invSum = sumW > 0 ? 1 / sumW : 0;
  for (let i = 0; i < headDim; i++) {
    out[i] *= invSum;
  }
  return out;
}
