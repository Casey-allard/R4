/**
 * Pure TypeScript Byte-Level BPE Tokenizer for HuggingFace `tokenizer.json`
 * Supports SmolLM2 (Llama), Qwen2.5, and BitNet ChatML tokenizers with zero external deps.
 */

export interface HfTokenizerJson {
  added_tokens?: Array<{
    id: number;
    content: string;
    special?: boolean;
  }>;
  model: {
    type?: string;
    vocab: Record<string, number>;
    merges: Array<string | [string, string]>;
  };
}

export interface ChatTurnMessage {
  readonly role: 'system' | 'user' | 'assistant';
  readonly content: string;
}

/**
 * Standard GPT-2 byte-to-unicode bijective table used by HuggingFace ByteLevel BPE.
 */
function buildByteEncoder(): {
  byteToChar: string[];
  charToByte: Map<string, number>;
} {
  const bs: number[] = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);

  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }

  const byteToChar = new Array<string>(256);
  const charToByte = new Map<string, number>();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const { byteToChar: BYTE_TO_CHAR, charToByte: CHAR_TO_BYTE } = buildByteEncoder();
const UTF8_ENCODER = new TextEncoder();
const UTF8_DECODER = new TextDecoder('utf-8', { fatal: false });

// GPT-2 / Llama-style pre-tokenization splitter
const PRETOKENIZE_RE =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

// Structural reasoning-channel & tool-call delimiters kept during decode
// so the Studio UI and Agent harness cleanly parse thinking panels and Qwen2.5 / Gemma-4 tool blocks.
const PRESERVED_DELIMITER_TOKENS: ReadonlySet<string> = new Set([
  '<|thought>',
  '<thought|>',
  '<|thought|>',
  '<|/thought|>',
  '<|think|>',
  '<|channel>',
  '<channel|>',
  '<think>',
  '</think>',
  '<thought>',
  '</thought>',
  '<tool_call>',
  '</tool_call>',
  '<|tool_call>',
  '<tool_call|>',
  '<|"|>',
]);

export class ByteLevelBpeTokenizer {
  readonly vocabSize: number;
  readonly idToToken: string[];
  readonly tokenToId: Map<string, number>;
  readonly mergeRanks: Map<string, number>;
  readonly addedTokens: Map<string, number>;
  readonly specialTokens: Map<string, number>;
  readonly specialTokenStrings: string[];
  readonly bosId: number;
  readonly eosId: number;
  readonly imStartId: number;
  readonly imEndId: number;
  readonly stopTokenIds: ReadonlySet<number>;
  readonly punctuationTokenIds: ReadonlySet<number>;
  readonly isSentencePiece: boolean;
  readonly chatFormat: 'gemma4' | 'gemma3' | 'chatml';
  private readonly bpeCache = new Map<string, string[]>();

  constructor(json: HfTokenizerJson) {
    this.tokenToId = new Map<string, number>();
    let maxId = 0;

    for (const [tok, id] of Object.entries(json.model.vocab)) {
      this.tokenToId.set(tok, id);
      if (id > maxId) maxId = id;
    }

    this.addedTokens = new Map<string, number>();
    this.specialTokens = new Map<string, number>();
    if (json.added_tokens) {
      for (const added of json.added_tokens) {
        this.tokenToId.set(added.content, added.id);
        this.addedTokens.set(added.content, added.id);
        if (added.special !== false && !PRESERVED_DELIMITER_TOKENS.has(added.content)) {
          this.specialTokens.set(added.content, added.id);
        }
        if (added.id > maxId) maxId = added.id;
      }
    }

    this.vocabSize = maxId + 1;
    this.idToToken = new Array<string>(this.vocabSize).fill('');
    for (const [tok, id] of this.tokenToId.entries()) {
      this.idToToken[id] = tok;
    }

    // Detect SentencePiece (Gemma 2/3/4) vs GPT-2 ByteLevel BPE (Qwen/SmolLM/Llama3)
    this.isSentencePiece =
      this.tokenToId.has('\u2581') ||
      this.tokenToId.has('\u2581the') ||
      this.tokenToId.has('<|turn>') ||
      this.tokenToId.has('<start_of_turn>');

    this.chatFormat =
      this.tokenToId.has('<|turn>') && this.tokenToId.has('<turn|>')
        ? 'gemma4'
        : this.tokenToId.has('<start_of_turn>') && this.tokenToId.has('<end_of_turn>')
          ? 'gemma3'
          : 'chatml';

    // Ensure canonical turn/BOS/EOS control tokens present in `model.vocab` are also registered
    // as atomic special tokens even if an exporter omitted them from `added_tokens` (e.g., Gemma-4
    // `<|turn>`, `<turn|>` = 106, `<bos>`, `<eos>` = 1). Note: `<|thought>`, `<thought|>`,
    // `<tool_call>`, and `</tool_call>` are intentionally NOT forced here—when absent from the
    // vocab/added_tokens, they encode/decode naturally as plain-text multi-token sequences and
    // Studio matches them by decoded string.
    for (const ctrl of [
      '<|turn>',
      '<turn|>',
      '<bos>',
      '<eos>',
      '<start_of_turn>',
      '<end_of_turn>',
      '<|im_start|>',
      '<|im_end|>',
      '<|endoftext|>',
      '<|eot_id|>',
      '<|begin_of_text|>',
      '<|end_of_text|>',
      '<pad>',
      '<|pad|>',
    ]) {
      const id = this.tokenToId.get(ctrl);
      if (id !== undefined) {
        if (!this.addedTokens.has(ctrl)) this.addedTokens.set(ctrl, id);
        if (!this.specialTokens.has(ctrl)) this.specialTokens.set(ctrl, id);
      }
    }

    // Longest added/special token first for greedy splitting (includes <|turn>, <turn|>, <|im_start|>, etc.)
    this.specialTokenStrings = Array.from(this.addedTokens.keys()).sort(
      (a, b) => b.length - a.length
    );

    this.mergeRanks = new Map<string, number>();
    const merges = json.model.merges || [];
    for (let i = 0; i < merges.length; i++) {
      const m = merges[i];
      const key = Array.isArray(m) ? `${m[0]}\u0000${m[1]}` : m.replace(' ', '\u0000');
      this.mergeRanks.set(key, i);
    }

    const foundImStart =
      this.tokenToId.get('<|im_start|>') ??
      this.tokenToId.get('<|turn>') ??
      this.tokenToId.get('<start_of_turn>');
    const foundImEnd =
      this.tokenToId.get('<|im_end|>') ??
      this.tokenToId.get('<turn|>') ??
      this.tokenToId.get('<end_of_turn>');
    const foundEos =
      this.tokenToId.get('<turn|>') ??
      this.tokenToId.get('<eos>') ??
      this.tokenToId.get('<end_of_turn>') ??
      this.tokenToId.get('<|im_end|>') ??
      this.tokenToId.get('<|endoftext|>') ??
      this.tokenToId.get('</s>');
    const foundBos =
      this.tokenToId.get('<bos>') ??
      this.tokenToId.get('<|im_start|>') ??
      this.tokenToId.get('<|begin_of_text|>') ??
      this.tokenToId.get('<s>');

    this.imStartId = foundImStart ?? -1;
    this.imEndId = foundImEnd ?? -1;
    this.eosId = foundEos ?? -1;
    this.bosId = foundBos ?? -1;

    // CRITICAL: Only register genuine named EOS/turn-end/pad special tokens.
    // Never blindly add numeric ID 0/1/2 — in GPT-2/Qwen2.5 ByteLevel BPE,
    // token ID 0 is '!', ID 1 is '"', and ID 2 is '#'!
    const stops = new Set<number>();
    for (const sp of [
      '<|im_end|>',
      '<|endoftext|>',
      '</s>',
      '<|eot_id|>',
      '<|end_of_text|>',
      '<turn|>',
      '<eos>',
      '<end_of_turn>',
      '<pad>',
      '<|pad|>',
    ]) {
      const id = this.tokenToId.get(sp);
      if (id !== undefined) stops.add(id);
    }
    if (stops.size === 0 && this.eosId >= 0) {
      stops.add(this.eosId);
    }
    this.stopTokenIds = stops;

    // Precompute core punctuation & whitespace token IDs so repetition/frequency penalties
    // do not suppress sentence-ending '.', '!', '?' below <|im_end|>.
    const punct = new Set<number>();
    const PUNCT_RE = /^[\s.,!?;:\-–—()[\]{}'"`\u2581\u0120\u010A]+$/;
    for (let id = 0; id < this.vocabSize; id++) {
      if (stops.has(id)) continue;
      const tok = this.idToToken[id];
      if (!tok || tok.length > 3 || this.specialTokens.has(tok)) continue;
      if (PUNCT_RE.test(tok)) {
        punct.add(id);
      }
    }
    this.punctuationTokenIds = punct;
  }

  private bpe(token: string): string[] {
    const cached = this.bpeCache.get(token);
    if (cached) return cached;

    let word = Array.from(token);
    if (word.length <= 1) {
      this.bpeCache.set(token, word);
      return word;
    }

    while (word.length > 1) {
      let bestRank = Infinity;
      let bestA = '';
      let bestB = '';
      for (let i = 0; i < word.length - 1; i++) {
        const key = `${word[i]}\u0000${word[i + 1]}`;
        const rank = this.mergeRanks.get(key);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestA = word[i];
          bestB = word[i + 1];
        }
      }
      if (bestRank === Infinity) break;

      const next: string[] = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === bestA && word[i + 1] === bestB) {
          next.push(bestA + bestB);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }

    if (this.bpeCache.size > 32768) {
      this.bpeCache.clear();
    }
    this.bpeCache.set(token, word);
    return word;
  }

  private encodePlainSegment(segment: string, out: number[]): void {
    if (!segment) return;

    if (this.isSentencePiece) {
      const spText = segment.replace(/ /g, '\u2581');
      const matches = spText.match(/[^\n]+|\n+/g);
      if (!matches) return;
      for (const chunk of matches) {
        const pieces = this.bpe(chunk);
        for (const piece of pieces) {
          const id = this.tokenToId.get(piece);
          if (id !== undefined) {
            out.push(id);
          } else {
            // SentencePiece <0xXX> byte fallback
            const bytes = UTF8_ENCODER.encode(piece);
            for (let i = 0; i < bytes.length; i++) {
              const hex = `<0x${bytes[i].toString(16).toUpperCase().padStart(2, '0')}>`;
              const bid = this.tokenToId.get(hex);
              if (bid !== undefined) out.push(bid);
            }
          }
        }
      }
      return;
    }

    const matches = segment.match(PRETOKENIZE_RE);
    if (!matches) return;

    for (const chunk of matches) {
      const bytes = UTF8_ENCODER.encode(chunk);
      let byteEncoded = '';
      for (let i = 0; i < bytes.length; i++) {
        byteEncoded += BYTE_TO_CHAR[bytes[i]];
      }
      const pieces = this.bpe(byteEncoded);
      for (const piece of pieces) {
        const id = this.tokenToId.get(piece);
        if (id !== undefined) {
          out.push(id);
        } else {
          // Fallback byte-by-byte
          for (const ch of piece) {
            const cid = this.tokenToId.get(ch);
            if (cid !== undefined) out.push(cid);
          }
        }
      }
    }
  }

  encode(text: string): number[] {
    const out: number[] = [];
    let pos = 0;
    const n = text.length;

    while (pos < n) {
      let matchedSpecial: string | null = null;
      for (const sp of this.specialTokenStrings) {
        if (text.startsWith(sp, pos)) {
          matchedSpecial = sp;
          break;
        }
      }
      if (matchedSpecial !== null) {
        out.push(this.addedTokens.get(matchedSpecial)!);
        pos += matchedSpecial.length;
        continue;
      }

      // Find nearest next special token
      let nextSpecialIdx = n;
      for (const sp of this.specialTokenStrings) {
        const idx = text.indexOf(sp, pos);
        if (idx !== -1 && idx < nextSpecialIdx) {
          nextSpecialIdx = idx;
        }
      }

      this.encodePlainSegment(text.slice(pos, nextSpecialIdx), out);
      pos = nextSpecialIdx;
    }

    return out;
  }

  decode(ids: readonly number[], skipSpecialTokens = true): string {
    const byteBuf: number[] = [];
    let textOut = '';

    const flushBytes = () => {
      if (byteBuf.length === 0) return;
      textOut += UTF8_DECODER.decode(new Uint8Array(byteBuf));
      byteBuf.length = 0;
    };

    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      if (id < 0 || id >= this.vocabSize) continue;
      const tok = this.idToToken[id];
      if (!tok) continue;
      if (this.addedTokens.has(tok)) {
        const isTrueSpecial = this.specialTokens.has(tok);
        if (!skipSpecialTokens || !isTrueSpecial || PRESERVED_DELIMITER_TOKENS.has(tok)) {
          flushBytes();
          textOut += tok;
        }
        continue;
      }

      if (this.isSentencePiece) {
        if (tok.length === 6 && tok.startsWith('<0x') && tok.endsWith('>')) {
          const byteVal = Number.parseInt(tok.slice(3, 5), 16);
          if (!Number.isNaN(byteVal)) {
            byteBuf.push(byteVal);
            continue;
          }
        }
        flushBytes();
        textOut += tok.replace(/\u2581/g, ' ');
        continue;
      }

      for (const ch of tok) {
        const b = CHAR_TO_BYTE.get(ch);
        if (b !== undefined) {
          byteBuf.push(b);
        } else {
          flushBytes();
          textOut += ch;
        }
      }
    }
    flushBytes();
    return textOut;
  }

  decodeToken(id: number, skipSpecialTokens = true): string {
    return this.decode([id], skipSpecialTokens);
  }

  /**
   * Formats multi-turn conversation in Gemma 4 (`<|turn>...<turn|>`), Gemma 3, or ChatML format.
   */
  formatChatPrompt(messages: readonly ChatTurnMessage[]): string {
    if (this.chatFormat === 'gemma4') {
      let prompt = this.tokenToId.has('<bos>') ? '<bos>' : '';
      for (const msg of messages) {
        const role = msg.role === 'assistant' ? 'model' : msg.role;
        prompt += `<|turn>${role}\n${msg.content}<turn|>\n`;
      }
      prompt += '<|turn>model\n';
      return prompt;
    }
    if (this.chatFormat === 'gemma3') {
      let prompt = this.tokenToId.has('<bos>') ? '<bos>' : '';
      for (const msg of messages) {
        const role = msg.role === 'assistant' ? 'model' : msg.role === 'system' ? 'user' : msg.role;
        prompt += `<start_of_turn>${role}\n${msg.content}<end_of_turn>\n`;
      }
      prompt += '<start_of_turn>model\n';
      return prompt;
    }
    let prompt = '';
    for (const msg of messages) {
      prompt += `<|im_start|>${msg.role}\n${msg.content}<|im_end|>\n`;
    }
    prompt += '<|im_start|>assistant\n';
    return prompt;
  }

  /**
   * Formats ONLY the leading system turn so background KV-cache pre-warming
   * produces the exact token prefix reused by the first real chat turn.
   */
  formatSystemPrefix(systemPrompt: string): string {
    if (this.chatFormat === 'gemma4') {
      const bos = this.tokenToId.has('<bos>') ? '<bos>' : '';
      return `${bos}<|turn>system\n${systemPrompt}<turn|>\n`;
    }
    if (this.chatFormat === 'gemma3') {
      const bos = this.tokenToId.has('<bos>') ? '<bos>' : '';
      return `${bos}<start_of_turn>user\n${systemPrompt}<end_of_turn>\n`;
    }
    return `<|im_start|>system\n${systemPrompt}<|im_end|>\n`;
  }

  /**
   * Compact JSON representation for binary `.uor-r4` serialization.
   */
  toCompactJson(): HfTokenizerJson {
    const vocab: Record<string, number> = {};
    const added_tokens: Array<{ id: number; content: string; special?: boolean }> = [];
    for (let id = 0; id < this.vocabSize; id++) {
      const tok = this.idToToken[id];
      if (!tok) continue;
      if (this.addedTokens.has(tok)) {
        added_tokens.push({ id, content: tok, special: this.specialTokens.has(tok) });
      } else {
        vocab[tok] = id;
      }
    }
    const merges: string[] = new Array(this.mergeRanks.size);
    for (const [k, rank] of this.mergeRanks.entries()) {
      merges[rank] = k.replace('\u0000', ' ');
    }
    return {
      added_tokens,
      model: { type: 'BPE', vocab, merges },
    };
  }
}
