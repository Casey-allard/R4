import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildSharedBarrierWasm,
  auditWasmBytesZeroFp,
  computeExactPerTokenBytes,
  UorMultiCoreSingleStreamEngine,
} from './uorMultiCoreSingleStream.ts';
import { buildFullUorlSimd128Wasm, WasmSimd128FullUorlEngine } from './uorlWasmSimd128Full.ts';
import { UorlV2RuntimeState, parseUorlV2Model } from './uorLutLoader.ts';
import fs from 'node:fs';
import path from 'node:path';

test('Test 1: shared-memory WASM barrier & core modules have ZERO FP opcodes', () => {
  const barrierBytes = buildSharedBarrierWasm(64);
  const bAudit = auditWasmBytesZeroFp(barrierBytes);
  assert.equal(bAudit.fpOpcodes, 0, `barrier FP opcodes must be 0, got ${bAudit.fpOpcodes}`);
  assert.ok(bAudit.atomicOpcodes > 0, 'barrier module must emit real WASM atomic opcodes');

  const coreBytes = buildFullUorlSimd128Wasm(64);
  const cAudit = auditWasmBytesZeroFp(coreBytes);
  assert.equal(cAudit.fpOpcodes, 0, `core FP opcodes must be 0, got ${cAudit.fpOpcodes}`);
  assert.ok(cAudit.simdOpcodes > 0, 'core module must emit real WASM SIMD128 opcodes');
});

test('Test 1: planted-defect FP opcode detector catches injected f32.const', () => {
  const bytes = buildSharedBarrierWasm(64);
  const mutated = new Uint8Array(bytes.length + 1);
  // Copy and verify clean first
  assert.equal(auditWasmBytesZeroFp(bytes).fpOpcodes, 0);
  // Build a minimal valid WASM function containing f32.const 1.0 (0x43 00 00 80 3f)
  const fpModule = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7d,
    0x03, 0x02, 0x01, 0x00,
    0x0a, 0x09, 0x01, 0x07, 0x00, 0x43, 0x00, 0x00, 0x80, 0x3f, 0x0b,
  ]);
  const audit = auditWasmBytesZeroFp(fpModule);
  assert.ok(audit.fpOpcodes >= 1, `planted f32.const must be caught, got ${audit.fpOpcodes}`);
  assert.ok(mutated.length > bytes.length);
});

test('Test 1: live shared-memory single-stream multi-core parity (W=1 vs W=2 vs W=4)', async (t) => {
  const envPath = process.env.UOR_MULTICORE_TEST_MODEL;
  if (!envPath || !fs.existsSync(envPath)) {
    t.skip('Set UOR_MULTICORE_TEST_MODEL=/path/to/model.uor-lut for live multi-core parity test');
    return;
  }
  const buf = new Uint8Array(fs.readFileSync(path.resolve(envPath)));
  const prompt = [1, 17, 42, 99, 7, 13];
  const nGen = 16;

  // Reference single-thread engine
  const mRef = parseUorlV2Model(buf.slice());
  const refEng = new WasmSimd128FullUorlEngine(mRef as never);
  const stRef = new UorlV2RuntimeState(mRef.header);
  let tok = 1;
  for (const p of prompt) tok = refEng.forwardStep(stRef, p);
  const refOut: number[] = [];
  for (let i = 0; i < nGen; i++) {
    tok = refEng.forwardStep(stRef, tok);
    refOut.push(tok);
  }

  // Shared-memory multi-core W=1, W=2, W=4 must match bit-exact
  for (const W of [1, 2, 4]) {
    const m = parseUorlV2Model(buf.slice());
    const eng = await UorMultiCoreSingleStreamEngine.create(m, W);
    try {
      const st = new UorlV2RuntimeState(m.header);
      const res = eng.benchSingleStreamDecode(st, prompt, nGen);
      assert.deepEqual(res.tokens, refOut, `W=${W} single-stream multi-core must match ref bit-exact`);
      const bytes = computeExactPerTokenBytes(m);
      assert.ok(bytes.l2L3HotCoreBytes > 0);
      assert.ok(bytes.dramReadBytesFullDepth > 0);
    } finally {
      await eng.close();
    }
  }
});
