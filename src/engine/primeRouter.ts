/**
 * Mechanism 11: Prime Router Knowledge Store (Tier-A Engram + Tier-C Exact κ / Prime-Factor Store).
 *
 * Bit-for-bit compatible with `uor-r4-native/crates/uor-r4-core/src/prime_router.rs`:
 * - Exact zero-dependency BLAKE3-256 (`blake3_256`, `kappaBytes`, `formatKappa`).
 * - Append-only arrival-order `PrimeAtomRegistry` & sorted sparse `PrimeAddress` (`mul`/`gcd`/`lcm`/`divides`).
 * - Tier-C `PrimeKnowledgeStore` (`UORPK01`) with residual-`2I` semantic IDs (`120³ = 1,728,000`),
 *   exact integer `SemanticIdTrie`, zero-retrain `M3.2` post-training insertion, `M3.3` `gcd`/containment,
 *   and root manifest `κ` verification / tamper rejection.
 */

const B3_IV = new Uint32Array([
  0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
  0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
]);

const B3_MSG_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const B3_CHUNK_LEN = 1024;
const B3_BLOCK_LEN = 64;
const B3_OUT_LEN = 32;
const B3_FLAG_CHUNK_START = 1;
const B3_FLAG_CHUNK_END = 2;
const B3_FLAG_PARENT = 4;
const B3_FLAG_ROOT = 8;

const UTF8_ENC = new TextEncoder();
const UTF8_DEC = new TextDecoder('utf-8', { fatal: true });

function rotr32(x: number, n: number): number {
  return ((x >>> n) | (x << (32 - n))) >>> 0;
}

function b3G(s: Uint32Array, a: number, b: number, c: number, d: number, mx: number, my: number): void {
  s[a] = (s[a] + s[b] + mx) >>> 0;
  s[d] = rotr32((s[d] ^ s[a]) >>> 0, 16);
  s[c] = (s[c] + s[d]) >>> 0;
  s[b] = rotr32((s[b] ^ s[c]) >>> 0, 12);
  s[a] = (s[a] + s[b] + my) >>> 0;
  s[d] = rotr32((s[d] ^ s[a]) >>> 0, 8);
  s[c] = (s[c] + s[d]) >>> 0;
  s[b] = rotr32((s[b] ^ s[c]) >>> 0, 7);
}

function b3Round(s: Uint32Array, m: Uint32Array): void {
  b3G(s, 0, 4, 8, 12, m[0], m[1]);
  b3G(s, 1, 5, 9, 13, m[2], m[3]);
  b3G(s, 2, 6, 10, 14, m[4], m[5]);
  b3G(s, 3, 7, 11, 15, m[6], m[7]);
  b3G(s, 0, 5, 10, 15, m[8], m[9]);
  b3G(s, 1, 6, 11, 12, m[10], m[11]);
  b3G(s, 2, 7, 8, 13, m[12], m[13]);
  b3G(s, 3, 4, 9, 14, m[14], m[15]);
}

function b3Compress(
  cv: Uint32Array,
  blockWords: Uint32Array,
  counter: bigint,
  blockLen: number,
  flags: number
): Uint32Array {
  const s = new Uint32Array(16);
  s.set(cv, 0);
  s.set(B3_IV, 8);
  s[12] = Number(counter & 0xffffffffn) >>> 0;
  s[13] = Number((counter >> 32n) & 0xffffffffn) >>> 0;
  s[14] = blockLen >>> 0;
  s[15] = flags >>> 0;

  let m = new Uint32Array(blockWords);
  const tmp = new Uint32Array(16);
  for (let r = 0; r < 7; r++) {
    b3Round(s, m);
    if (r < 6) {
      for (let i = 0; i < 16; i++) tmp[i] = m[B3_MSG_PERM[i]];
      m.set(tmp);
    }
  }
  for (let i = 0; i < 8; i++) {
    s[i] = (s[i] ^ s[i + 8]) >>> 0;
    s[i + 8] = (s[i + 8] ^ cv[i]) >>> 0;
  }
  return s;
}

function wordsFromBlock(block: Uint8Array): Uint32Array {
  const buf = new Uint8Array(B3_BLOCK_LEN);
  buf.set(block.subarray(0, Math.min(block.length, B3_BLOCK_LEN)));
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const w = new Uint32Array(16);
  for (let i = 0; i < 16; i++) w[i] = dv.getUint32(i * 4, true);
  return w;
}

interface B3Output {
  cv: Uint32Array;
  blockWords: Uint32Array;
  counter: bigint;
  blockLen: number;
  flags: number;
}

function b3ChainingValue(o: B3Output): Uint32Array {
  return b3Compress(o.cv, o.blockWords, o.counter, o.blockLen, o.flags).slice(0, 8);
}

function b3RootBytes(o: B3Output): Uint8Array {
  const w = b3Compress(o.cv, o.blockWords, 0n, o.blockLen, o.flags | B3_FLAG_ROOT);
  const out = new Uint8Array(B3_OUT_LEN);
  const dv = new DataView(out.buffer);
  for (let i = 0; i < 8; i++) dv.setUint32(i * 4, w[i], true);
  return out;
}

function b3ParentOutput(left: Uint32Array, right: Uint32Array, keyWords: Uint32Array): B3Output {
  const bw = new Uint32Array(16);
  bw.set(left, 0);
  bw.set(right, 8);
  return { cv: keyWords, blockWords: bw, counter: 0n, blockLen: B3_BLOCK_LEN, flags: B3_FLAG_PARENT };
}

class B3ChunkState {
  cv: Uint32Array;
  chunkCounter: bigint;
  block = new Uint8Array(B3_BLOCK_LEN);
  blockLen = 0;
  blocksCompressed = 0;

  constructor(keyWords: Uint32Array, chunkCounter: bigint) {
    this.cv = new Uint32Array(keyWords);
    this.chunkCounter = chunkCounter;
  }

  len(): number {
    return B3_BLOCK_LEN * this.blocksCompressed + this.blockLen;
  }

  startFlag(): number {
    return this.blocksCompressed === 0 ? B3_FLAG_CHUNK_START : 0;
  }

  update(input: Uint8Array): void {
    let off = 0;
    while (off < input.length) {
      if (this.blockLen === B3_BLOCK_LEN) {
        const words = wordsFromBlock(this.block);
        this.cv = b3Compress(this.cv, words, this.chunkCounter, B3_BLOCK_LEN, this.startFlag()).slice(0, 8);
        this.blocksCompressed += 1;
        this.block.fill(0);
        this.blockLen = 0;
      }
      const take = Math.min(B3_BLOCK_LEN - this.blockLen, input.length - off);
      this.block.set(input.subarray(off, off + take), this.blockLen);
      this.blockLen += take;
      off += take;
    }
  }

  output(): B3Output {
    return {
      cv: this.cv,
      blockWords: wordsFromBlock(this.block),
      counter: this.chunkCounter,
      blockLen: this.blockLen,
      flags: this.startFlag() | B3_FLAG_CHUNK_END,
    };
  }
}

export function blake3_256(input: Uint8Array): Uint8Array {
  const keyWords = B3_IV;
  let chunk = new B3ChunkState(keyWords, 0n);
  const cvStack: Uint32Array[] = [];
  let off = 0;

  while (off < input.length) {
    if (chunk.len() === B3_CHUNK_LEN) {
      let newCv = b3ChainingValue(chunk.output());
      const totalChunks = chunk.chunkCounter + 1n;
      let tc = totalChunks;
      while ((tc & 1n) === 0n) {
        const left = cvStack.pop()!;
        newCv = b3ChainingValue(b3ParentOutput(left, newCv, keyWords));
        tc >>= 1n;
      }
      cvStack.push(newCv);
      chunk = new B3ChunkState(keyWords, totalChunks);
    }
    const want = B3_CHUNK_LEN - chunk.len();
    const take = Math.min(want, input.length - off);
    chunk.update(input.subarray(off, off + take));
    off += take;
  }

  let output = chunk.output();
  while (cvStack.length > 0) {
    const left = cvStack.pop()!;
    output = b3ParentOutput(left, b3ChainingValue(output), keyWords);
  }
  return b3RootBytes(output);
}

export function hexEncode(bytes: Uint8Array): string {
  let s = '';
  for (let i = 0; i < bytes.length; i++) {
    s += bytes[i].toString(16).padStart(2, '0');
  }
  return s;
}

export function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

export function kappaBytes(domain: string | Uint8Array, payload: Uint8Array): Uint8Array {
  const dom = typeof domain === 'string' ? UTF8_ENC.encode(domain) : domain;
  const buf = new Uint8Array(4 + dom.length + payload.length);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, dom.length >>> 0, true);
  buf.set(dom, 4);
  buf.set(payload, 4 + dom.length);
  return blake3_256(buf);
}

export function formatKappa(k: Uint8Array): string {
  return `kappa:blake3:${hexEncode(k)}`;
}

// ============================================================================
// PRIME ATOM REGISTRY & SORTED-FACTOR PRIME ADDRESS ALGEBRA
// ============================================================================

export function isPrimeU32(n: number): boolean {
  if (n < 2) return false;
  if (n === 2 || n === 3) return true;
  if ((n & 1) === 0 || n % 3 === 0) return false;
  for (let i = 5; i * i <= n; i += 6) {
    if (n % i === 0 || n % (i + 2) === 0) return false;
  }
  return true;
}

export function nthPrime(idx: number): number {
  if (idx === 0) return 2;
  let count = 1;
  let cand = 3;
  while (true) {
    if (isPrimeU32(cand)) {
      if (count === idx) return cand;
      count += 1;
    }
    cand += 2;
  }
}

export function nextFourPrimes(base: number): [number, number, number, number] {
  const out: number[] = [];
  let cand = Math.max(2, base | 0);
  while (out.length < 4) {
    if (isPrimeU32(cand)) out.push(cand);
    cand += 1;
  }
  return [out[0], out[1], out[2], out[3]];
}

class ByteWriter {
  private chunks: Uint8Array[] = [];
  private total = 0;

  pushBytes(b: Uint8Array): void {
    this.chunks.push(b);
    this.total += b.length;
  }
  pushU8(v: number): void {
    this.pushBytes(new Uint8Array([v & 0xff]));
  }
  pushU16LE(v: number): void {
    const b = new Uint8Array(2);
    new DataView(b.buffer).setUint16(0, v & 0xffff, true);
    this.pushBytes(b);
  }
  pushU32LE(v: number): void {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v >>> 0, true);
    this.pushBytes(b);
  }
  pushLenBytes(b: Uint8Array): void {
    this.pushU32LE(b.length);
    this.pushBytes(b);
  }
  toUint8Array(): Uint8Array {
    const out = new Uint8Array(this.total);
    let off = 0;
    for (const c of this.chunks) {
      out.set(c, off);
      off += c.length;
    }
    return out;
  }
}

export class PrimeAtomRegistry {
  atoms: string[] = [];
  private byName = new Map<string, number>();

  getIdx(name: string): number | undefined {
    return this.byName.get(name);
  }
  getName(idx: number): string | undefined {
    return this.atoms[idx];
  }
  register(name: string): number {
    const existing = this.byName.get(name);
    if (existing !== undefined) return existing;
    const idx = this.atoms.length;
    this.byName.set(name, idx);
    this.atoms.push(name);
    return idx;
  }
  canonicalBytes(): Uint8Array {
    const w = new ByteWriter();
    w.pushU32LE(this.atoms.length);
    for (const a of this.atoms) w.pushLenBytes(UTF8_ENC.encode(a));
    return w.toUint8Array();
  }
  static fromCanonicalBytes(bytes: Uint8Array, offset = 0): { registry: PrimeAtomRegistry; consumed: number } {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (offset + 4 > bytes.length) throw new Error('prime registry truncated');
    const n = dv.getUint32(offset, true);
    let off = offset + 4;
    const reg = new PrimeAtomRegistry();
    for (let i = 0; i < n; i++) {
      if (off + 4 > bytes.length) throw new Error('prime registry atom len truncated');
      const alen = dv.getUint32(off, true);
      off += 4;
      if (off + alen > bytes.length) throw new Error('prime registry atom bytes truncated');
      const s = UTF8_DEC.decode(bytes.subarray(off, off + alen));
      if (reg.byName.has(s)) throw new Error(`duplicate atom ${s}`);
      reg.register(s);
      off += alen;
    }
    return { registry: reg, consumed: off - offset };
  }
  kappa(): Uint8Array {
    return kappaBytes('uor-r4:prime-registry:v1', this.canonicalBytes());
  }
}

export type PrimeFactor = [primeIdx: number, exp: number];

export class PrimeAddress {
  factors: PrimeFactor[];

  constructor(factors: PrimeFactor[]) {
    this.factors = factors;
  }

  static fromUnsorted(raw: PrimeFactor[]): PrimeAddress {
    const sorted = raw.filter(([, e]) => e > 0).sort((a, b) => a[0] - b[0]);
    const out: PrimeFactor[] = [];
    for (const [p, e] of sorted) {
      if (out.length > 0 && out[out.length - 1][0] === p) {
        out[out.length - 1][1] = Math.min(0xffff, out[out.length - 1][1] + e);
      } else {
        out.push([p, e]);
      }
    }
    return new PrimeAddress(out);
  }

  static fromAtomIdx(idx: number): PrimeAddress {
    return new PrimeAddress([[idx, 1]]);
  }

  mul(other: PrimeAddress): PrimeAddress {
    let i = 0, j = 0;
    const out: PrimeFactor[] = [];
    while (i < this.factors.length && j < other.factors.length) {
      const [pa, ea] = this.factors[i];
      const [pb, eb] = other.factors[j];
      if (pa === pb) {
        out.push([pa, Math.min(0xffff, ea + eb)]);
        i++; j++;
      } else if (pa < pb) {
        out.push([pa, ea]); i++;
      } else {
        out.push([pb, eb]); j++;
      }
    }
    while (i < this.factors.length) out.push([...this.factors[i++]]);
    while (j < other.factors.length) out.push([...other.factors[j++]]);
    return new PrimeAddress(out);
  }

  gcd(other: PrimeAddress): PrimeAddress {
    let i = 0, j = 0;
    const out: PrimeFactor[] = [];
    while (i < this.factors.length && j < other.factors.length) {
      const [pa, ea] = this.factors[i];
      const [pb, eb] = other.factors[j];
      if (pa === pb) {
        out.push([pa, Math.min(ea, eb)]);
        i++; j++;
      } else if (pa < pb) {
        i++;
      } else {
        j++;
      }
    }
    return new PrimeAddress(out);
  }

  lcm(other: PrimeAddress): PrimeAddress {
    let i = 0, j = 0;
    const out: PrimeFactor[] = [];
    while (i < this.factors.length && j < other.factors.length) {
      const [pa, ea] = this.factors[i];
      const [pb, eb] = other.factors[j];
      if (pa === pb) {
        out.push([pa, Math.max(ea, eb)]);
        i++; j++;
      } else if (pa < pb) {
        out.push([pa, ea]); i++;
      } else {
        out.push([pb, eb]); j++;
      }
    }
    while (i < this.factors.length) out.push([...this.factors[i++]]);
    while (j < other.factors.length) out.push([...other.factors[j++]]);
    return new PrimeAddress(out);
  }

  divides(other: PrimeAddress): boolean {
    let i = 0, j = 0;
    while (i < this.factors.length) {
      if (j >= other.factors.length) return false;
      const [pa, ea] = this.factors[i];
      const [pb, eb] = other.factors[j];
      if (pa === pb) {
        if (ea > eb) return false;
        i++; j++;
      } else if (pa > pb) {
        j++;
      } else {
        return false;
      }
    }
    return true;
  }

  toBigInt(): bigint {
    let acc = 1n;
    for (const [pidx, exp] of this.factors) {
      const p = BigInt(nthPrime(pidx));
      for (let k = 0; k < exp; k++) acc *= p;
    }
    return acc;
  }

  canonicalBytes(): Uint8Array {
    const w = new ByteWriter();
    w.pushU32LE(this.factors.length);
    for (const [p, e] of this.factors) {
      w.pushU32LE(p);
      w.pushU16LE(e);
    }
    return w.toUint8Array();
  }

  static fromCanonicalBytes(bytes: Uint8Array, offset = 0): { addr: PrimeAddress; consumed: number } {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (offset + 4 > bytes.length) throw new Error('prime address truncated');
    const n = dv.getUint32(offset, true);
    const need = 4 + n * 6;
    if (offset + need > bytes.length) throw new Error('prime address factors truncated');
    const factors: PrimeFactor[] = [];
    let prev = -1;
    let off = offset + 4;
    for (let i = 0; i < n; i++) {
      const p = dv.getUint32(off, true);
      const e = dv.getUint16(off + 4, true);
      off += 6;
      if (e === 0) throw new Error('prime address zero exponent');
      if (p <= prev) throw new Error('prime address not strictly sorted');
      prev = p;
      factors.push([p, e]);
    }
    return { addr: new PrimeAddress(factors), consumed: need };
  }

  kappa(): Uint8Array {
    return kappaBytes('uor-r4:prime-addr:v1', this.canonicalBytes());
  }
}

// ============================================================================
// TIER-C EXACT KNOWLEDGE STORE (UORPK01) & SEMANTIC ID TRIE
// ============================================================================

export const UORPK_MAGIC = UTF8_ENC.encode('UORPK01');
export const UORPK_VERSION = 1;
export const SEMANTIC_ID_LEVELS = 3;
export const SEMANTIC_ID_RADIX = 120;

export type SemanticId = [number, number, number];

function sidKey(sid: SemanticId): number {
  return sid[0] * 14400 + sid[1] * 120 + sid[2];
}

export class SemanticIdTrie {
  private l0: [bigint, bigint] = [0n, 0n];
  private l1 = new Map<number, [bigint, bigint]>();
  private l2 = new Map<number, [bigint, bigint]>();

  private static setBit(mask: [bigint, bigint], code: number): void {
    const w = code >> 6;
    mask[w] |= 1n << BigInt(code & 63);
  }
  private static collect(mask: [bigint, bigint]): number[] {
    const out: number[] = [];
    for (let w = 0; w < 2; w++) {
      for (let b = 0; b < 64; b++) {
        const code = w * 64 + b;
        if (code >= SEMANTIC_ID_RADIX) break;
        if (((mask[w] >> BigInt(b)) & 1n) !== 0n) out.push(code);
      }
    }
    return out;
  }

  insert(sid: SemanticId): void {
    SemanticIdTrie.setBit(this.l0, sid[0]);
    let m1 = this.l1.get(sid[0]);
    if (!m1) { m1 = [0n, 0n]; this.l1.set(sid[0], m1); }
    SemanticIdTrie.setBit(m1, sid[1]);
    const k2 = sid[0] * 120 + sid[1];
    let m2 = this.l2.get(k2);
    if (!m2) { m2 = [0n, 0n]; this.l2.set(k2, m2); }
    SemanticIdTrie.setBit(m2, sid[2]);
  }

  validNext(prefix: number[]): number[] {
    if (prefix.length === 0) return SemanticIdTrie.collect(this.l0);
    if (prefix.length === 1) {
      const m = this.l1.get(prefix[0]);
      return m ? SemanticIdTrie.collect(m) : [];
    }
    if (prefix.length === 2) {
      const m = this.l2.get(prefix[0] * 120 + prefix[1]);
      return m ? SemanticIdTrie.collect(m) : [];
    }
    return [];
  }

  contains(sid: SemanticId): boolean {
    const m = this.l2.get(sid[0] * 120 + sid[1]);
    if (!m) return false;
    return ((m[sid[2] >> 6] >> BigInt(sid[2] & 63)) & 1n) !== 0n;
  }
}

export interface PrimeRecord {
  id: number;
  entity: string;
  relation: string;
  primeAddr: PrimeAddress;
  semanticId: SemanticId;
  payload: Uint8Array;
  kappa: Uint8Array;
}

export function computeRecordKappa(
  entity: string,
  relation: string,
  primeAddr: PrimeAddress,
  semanticId: SemanticId,
  payload: Uint8Array
): Uint8Array {
  const w = new ByteWriter();
  w.pushLenBytes(UTF8_ENC.encode(entity));
  w.pushLenBytes(UTF8_ENC.encode(relation));
  w.pushLenBytes(primeAddr.canonicalBytes());
  w.pushU8(semanticId[0]);
  w.pushU8(semanticId[1]);
  w.pushU8(semanticId[2]);
  w.pushLenBytes(payload);
  return kappaBytes('uor-r4:prime-record:v1', w.toUint8Array());
}

export function verifyRecordKappa(r: PrimeRecord): boolean {
  return bytesEqual(
    computeRecordKappa(r.entity, r.relation, r.primeAddr, r.semanticId, r.payload),
    r.kappa
  );
}

/** Deterministic content-derived 4-D Q12 vector matching Rust `content_vec_from_bytes`. */
export function contentVecFromBytes(data: Uint8Array): [number, number, number, number] {
  const h = kappaBytes('uor-r4:semantic-vec:v1', data);
  const dv = new DataView(h.buffer, h.byteOffset, h.byteLength);
  const v: [number, number, number, number] = [0, 0, 0, 0];
  for (let c = 0; c < 4; c++) {
    v[c] = (dv.getUint32(c * 4, true) & 0x1fff) - 4096;
  }
  if (v[0] === 0 && v[1] === 0 && v[2] === 0 && v[3] === 0) v[0] = 4096;
  return v;
}

export class PrimeKnowledgeStore {
  registry = new PrimeAtomRegistry();
  records: PrimeRecord[] = [];
  trie = new SemanticIdTrie();
  private bySid = new Map<number, number>();
  private byKappa = new Map<string, number>();

  private resolveCollision(sid: SemanticId): SemanticId {
    let [c0, c1, c2] = sid;
    while (this.bySid.has(sidKey([c0, c1, c2]))) {
      c2 += 1;
      if (c2 >= SEMANTIC_ID_RADIX) {
        c2 = 0;
        c1 += 1;
        if (c1 >= SEMANTIC_ID_RADIX) {
          c1 = 0;
          c0 = (c0 + 1) % SEMANTIC_ID_RADIX;
        }
      }
    }
    return [c0, c1, c2];
  }

  /** Inserts a fact using an explicit or caller-supplied `quatsQ15` residual-2I encoder. */
  insertFactWithSid(
    entity: string,
    relation: string,
    extraAtoms: string[],
    payload: Uint8Array,
    baseSid: SemanticId
  ): PrimeRecord {
    const pe = this.registry.register(entity);
    const pr = this.registry.register(relation);
    const factors: PrimeFactor[] = [[pe, 1], [pr, 1]];
    for (const a of extraAtoms) factors.push([this.registry.register(a), 1]);
    const primeAddr = PrimeAddress.fromUnsorted(factors);
    const semanticId = this.resolveCollision(baseSid);
    const kappa = computeRecordKappa(entity, relation, primeAddr, semanticId, payload);
    const rec: PrimeRecord = {
      id: this.records.length,
      entity,
      relation,
      primeAddr,
      semanticId,
      payload,
      kappa,
    };
    const pos = this.records.length;
    this.bySid.set(sidKey(semanticId), pos);
    this.byKappa.set(hexEncode(kappa), pos);
    this.trie.insert(semanticId);
    this.records.push(rec);
    return rec;
  }

  getBySemanticId(sid: SemanticId): PrimeRecord | undefined {
    const idx = this.bySid.get(sidKey(sid));
    if (idx === undefined) return undefined;
    const rec = this.records[idx];
    return verifyRecordKappa(rec) ? rec : undefined;
  }

  getByKappa(k: Uint8Array): PrimeRecord | undefined {
    const idx = this.byKappa.get(hexEncode(k));
    if (idx === undefined) return undefined;
    const rec = this.records[idx];
    return verifyRecordKappa(rec) ? rec : undefined;
  }

  queryGcdShared(idA: number, idB: number): PrimeAddress | undefined {
    const a = this.records[idA];
    const b = this.records[idB];
    if (!a || !b) return undefined;
    return a.primeAddr.gcd(b.primeAddr);
  }

  queryContaining(requiredAtoms: string[]): PrimeRecord[] {
    const factors: PrimeFactor[] = [];
    for (const a of requiredAtoms) {
      const idx = this.registry.getIdx(a);
      if (idx === undefined) return [];
      factors.push([idx, 1]);
    }
    const target = PrimeAddress.fromUnsorted(factors);
    return this.records.filter((r) => target.divides(r.primeAddr));
  }

  manifestKappa(): Uint8Array {
    const w = new ByteWriter();
    w.pushBytes(this.registry.kappa());
    w.pushU32LE(this.records.length);
    for (const r of this.records) w.pushBytes(r.kappa);
    return kappaBytes('uor-r4:prime-store:v1', w.toUint8Array());
  }

  toBytes(): Uint8Array {
    const w = new ByteWriter();
    w.pushBytes(UORPK_MAGIC);
    w.pushU8(0);
    w.pushU32LE(UORPK_VERSION);
    w.pushU32LE(this.records.length);
    w.pushLenBytes(this.registry.canonicalBytes());
    for (const r of this.records) {
      w.pushU32LE(r.id);
      w.pushLenBytes(UTF8_ENC.encode(r.entity));
      w.pushLenBytes(UTF8_ENC.encode(r.relation));
      w.pushLenBytes(r.primeAddr.canonicalBytes());
      w.pushU8(r.semanticId[0]);
      w.pushU8(r.semanticId[1]);
      w.pushU8(r.semanticId[2]);
      w.pushLenBytes(r.payload);
      w.pushBytes(r.kappa);
    }
    w.pushBytes(this.manifestKappa());
    return w.toUint8Array();
  }

  static fromBytes(bytes: Uint8Array): PrimeKnowledgeStore {
    if (bytes.length < 16 + 32) throw new Error('UORPK01 truncated');
    if (!bytesEqual(bytes.subarray(0, 7), UORPK_MAGIC)) throw new Error('UORPK01 bad magic');
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const ver = dv.getUint32(8, true);
    if (ver !== UORPK_VERSION) throw new Error(`UORPK01 unsupported version ${ver}`);
    const numRec = dv.getUint32(12, true);
    if (bytes.length < 20 + 32) throw new Error('UORPK01 registry len truncated');
    const regLen = dv.getUint32(16, true);
    const bodyEnd = bytes.length - 32;
    if (20 + regLen > bodyEnd) throw new Error('UORPK01 registry truncated');
    const { registry, consumed } = PrimeAtomRegistry.fromCanonicalBytes(bytes, 20);
    if (consumed !== regLen) throw new Error('UORPK01 registry trailing bytes');

    let off = 20 + regLen;
    const readU32 = (): number => {
      if (off + 4 > bodyEnd) throw new Error('UORPK01 record truncated');
      const v = dv.getUint32(off, true);
      off += 4;
      return v;
    };
    const store = new PrimeKnowledgeStore();
    store.registry = registry;
    for (let i = 0; i < numRec; i++) {
      const id = readU32();
      const elen = readU32();
      if (off + elen > bodyEnd) throw new Error('UORPK01 entity truncated');
      const entity = UTF8_DEC.decode(bytes.subarray(off, off + elen));
      off += elen;
      const rlen = readU32();
      if (off + rlen > bodyEnd) throw new Error('UORPK01 relation truncated');
      const relation = UTF8_DEC.decode(bytes.subarray(off, off + rlen));
      off += rlen;
      const palen = readU32();
      if (off + palen > bodyEnd) throw new Error('UORPK01 prime_addr truncated');
      const { addr: primeAddr, consumed: pac } = PrimeAddress.fromCanonicalBytes(bytes, off);
      if (pac !== palen) throw new Error('UORPK01 prime_addr trailing bytes');
      off += palen;
      if (off + SEMANTIC_ID_LEVELS > bodyEnd) throw new Error('UORPK01 semantic_id truncated');
      const sid: SemanticId = [bytes[off], bytes[off + 1], bytes[off + 2]];
      off += SEMANTIC_ID_LEVELS;
      if (sid.some((c) => c >= SEMANTIC_ID_RADIX)) throw new Error('UORPK01 semantic_id out of range');
      const plen = readU32();
      if (off + plen + 32 > bodyEnd) throw new Error('UORPK01 payload/kappa truncated');
      const payload = bytes.slice(off, off + plen);
      off += plen;
      const kappa = bytes.slice(off, off + 32);
      off += 32;
      const rec: PrimeRecord = { id, entity, relation, primeAddr, semanticId: sid, payload, kappa };
      if (!verifyRecordKappa(rec)) throw new Error(`UORPK01 record ${i} kappa mismatch`);
      const sk = sidKey(sid);
      if (store.bySid.has(sk)) throw new Error(`UORPK01 duplicate semantic_id at record ${i}`);
      store.bySid.set(sk, i);
      store.byKappa.set(hexEncode(kappa), i);
      store.trie.insert(sid);
      store.records.push(rec);
    }
    if (off !== bodyEnd) throw new Error('UORPK01 trailing body bytes');
    const expectedRoot = bytes.subarray(bodyEnd);
    const actualRoot = store.manifestKappa();
    if (!bytesEqual(expectedRoot, actualRoot)) throw new Error('UORPK01 root manifest kappa mismatch');
    return store;
  }
}
