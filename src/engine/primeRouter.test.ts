import assert from 'node:assert/strict';
import test from 'node:test';
import {
  blake3_256,
  hexEncode,
  PrimeAddress,
  PrimeKnowledgeStore,
  formatKappa,
} from './primeRouter.ts';

test('blake3_256 matches official BLAKE3 test vectors', () => {
  assert.equal(
    hexEncode(blake3_256(new Uint8Array(0))),
    'af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262'
  );
  assert.equal(
    hexEncode(blake3_256(new TextEncoder().encode('abc'))),
    '6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85'
  );
  const seq1024 = new Uint8Array(1024);
  for (let i = 0; i < 1024; i++) seq1024[i] = i % 251;
  assert.equal(
    hexEncode(blake3_256(seq1024)),
    '42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7'
  );
  const seq2049 = new Uint8Array(2049);
  for (let i = 0; i < 2049; i++) seq2049[i] = i % 251;
  assert.equal(
    hexEncode(blake3_256(seq2049)),
    '5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030'
  );
});

test('PrimeAddress algebra matches BigInt arithmetic', () => {
  const bigGcd = (a: bigint, b: bigint): bigint => {
    while (b !== 0n) { const t = a % b; a = b; b = t; }
    return a;
  };
  const a = PrimeAddress.fromUnsorted([[2, 2], [0, 1], [5, 3], [0, 2]]);
  const b = PrimeAddress.fromUnsorted([[0, 2], [2, 1], [7, 1]]);
  const av = a.toBigInt();
  const bv = b.toBigInt();
  assert.equal(a.gcd(b).toBigInt(), bigGcd(av, bv));
  assert.equal(a.lcm(b).toBigInt(), (av / bigGcd(av, bv)) * bv);
  assert.equal(a.mul(b).toBigInt(), av * bv);
  assert.equal(a.gcd(b).divides(a), true);
  assert.equal(a.divides(b), false);
});

test('PrimeKnowledgeStore UORPK01 round-trip, M3.2 insert, M3.3 gcd, and tamper rejection', () => {
  const enc = new TextEncoder();
  const store = new PrimeKnowledgeStore();
  const r0 = store.insertFactWithSid('film:inception', 'director', ['person:nolan', 'genre:scifi'], enc.encode('Nolan 2010'), [1, 2, 3]);
  const r1 = store.insertFactWithSid('film:interstellar', 'director', ['person:nolan', 'genre:scifi'], enc.encode('Nolan 2014'), [1, 2, 4]);
  const r2 = store.insertFactWithSid('film:dune', 'director', ['person:villeneuve', 'genre:scifi'], enc.encode('Villeneuve 2021'), [5, 6, 7]);
  const r3 = store.insertFactWithSid('film:tenet', 'director', ['person:nolan', 'genre:scifi'], enc.encode('Nolan 2020'), [1, 2, 3]); // collision resolves deterministically

  assert.notDeepEqual(r3.semanticId, r0.semanticId);
  assert.equal(store.trie.contains(r3.semanticId), true);
  assert.ok(store.trie.validNext([r0.semanticId[0], r0.semanticId[1]]).includes(r3.semanticId[2]));
  assert.equal(store.queryContaining(['person:nolan']).length, 3);
  const nolan = store.registry.getIdx('person:nolan')!;
  assert.equal(PrimeAddress.fromAtomIdx(nolan).divides(store.queryGcdShared(r0.id, r1.id)!), true);
  assert.equal(PrimeAddress.fromAtomIdx(nolan).divides(store.queryGcdShared(r0.id, r2.id)!), false);

  const bytes = store.toBytes();
  const reloaded = PrimeKnowledgeStore.fromBytes(bytes);
  assert.equal(formatKappa(reloaded.manifestKappa()), formatKappa(store.manifestKappa()));
  assert.equal(reloaded.getByKappa(r3.kappa)?.entity, 'film:tenet');

  const tampered = bytes.slice();
  tampered[bytes.length - 1] ^= 0x01;
  assert.throws(() => PrimeKnowledgeStore.fromBytes(tampered), /root manifest kappa mismatch/);
});
