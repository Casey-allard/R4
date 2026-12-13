import assert from 'node:assert/strict';
import test from 'node:test';
import {
  EVAL_RECEIPT_SCHEMA_VERSION,
  mergeEvalReceipts,
  parseEvalReceiptsJson,
} from './scoreboardReceipts.ts';

const VALID_RECEIPT = {
  schemaVersion: EVAL_RECEIPT_SCHEMA_VERSION,
  receiptId: 'run-test-001',
  createdAtIso: '2026-12-13T08:00:00Z',
  modelLabel: 'uor-r4-test-v10',
  architecture: 'UORL v10 (Hopf S3 -> S2 x S1)',
  weightEncoding: 'hopf-s3-2i',
  trained: true,
  status: 'verified',
  provenance: {
    gitSha: 'a1b2c3d',
    checkpointSha256: '0123456789abcdef0123456789abcdef',
    corpusSha256: 'fedcba9876543210fedcba9876543210',
    hardware: 'Apple M1 (8 cores)',
    threads: 8,
  },
  metrics: {
    valNll: 3.12,
    valBpb: 1.48,
    trueBytesCounted: 1200000,
    tokensPerSec: 64.2,
    wallSeconds: 18.4,
    contractTestPassed: true,
  },
  baselines: {
    kn5Bpb: 1.62,
    matchedTransformerBpb: 1.44,
    bigramBpb: 2.31,
  },
  nulls: {
    shuffledRoutingBpb: 1.71,
    ablatedPhaseBpb: 1.66,
    zeroHopfBpb: 1.74,
  },
};

test('WO-12: accepts valid uor-eval-receipt/v1 JSON with provenance, baselines, and nulls', () => {
  const res = parseEvalReceiptsJson(JSON.stringify(VALID_RECEIPT));
  assert.equal(res.ok, true);
  assert.equal(res.errors.length, 0);
  assert.equal(res.receipts.length, 1);
  assert.equal(res.receipts[0].receiptId, 'run-test-001');
  assert.equal(res.receipts[0].baselines.kn5Bpb, 1.62);
});

test('WO-12: rejects receipts missing provenance hashes, trueBytesCounted, or baselines', () => {
  const bad = {
    ...VALID_RECEIPT,
    provenance: { ...VALID_RECEIPT.provenance, checkpointSha256: 'short' },
    metrics: { ...VALID_RECEIPT.metrics, trueBytesCounted: 0 },
    baselines: undefined,
  };
  const res = parseEvalReceiptsJson(JSON.stringify(bad));
  assert.equal(res.ok, false);
  assert.ok(res.errors.some((e) => e.includes('checkpointSha256')));
  assert.ok(res.errors.some((e) => e.includes('trueBytesCounted')));
  assert.ok(res.errors.some((e) => e.includes('baselines')));
});

test('WO-12: merges receipts by receiptId sorted newest first', () => {
  const older = { ...VALID_RECEIPT, receiptId: 'r1', createdAtIso: '2026-12-12T00:00:00Z' };
  const newer = { ...VALID_RECEIPT, receiptId: 'r2', createdAtIso: '2026-12-13T12:00:00Z' };
  const merged = mergeEvalReceipts(
    parseEvalReceiptsJson(JSON.stringify(older)).receipts,
    parseEvalReceiptsJson(JSON.stringify(newer)).receipts
  );
  assert.deepEqual(
    merged.map((r) => r.receiptId),
    ['r2', 'r1']
  );
});
