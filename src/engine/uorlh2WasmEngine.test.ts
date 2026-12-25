import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  buildUorlh2WasmModule,
  computeExactUorlh2DramBytes,
  computeOptimalUorlh2Workers,
  countFpOpcodes,
  isUorlh2Buffer,
  Uorlh2WasmEngine,
} from './uorlh2WasmEngine.ts';
import { UorNativeWorkerCore } from './uorNativeWorkerCore.ts';
import type { NativeUorlWorkerResponse } from './nativeUorlWorkerProtocol.ts';

const hex64 = (v: bigint): string => '0x' + v.toString(16).padStart(16, '0');

// 1. Validate both non-shared and shared WASM modules compile with zero FP opcodes
for (const shared of [false, true]) {
  const { wasm, fpCount } = buildUorlh2WasmModule(32, shared);
  assert.equal(fpCount, 0, `expected fpCount=0 for shared=${shared}`);
  assert.equal(WebAssembly.validate(wasm as BufferSource), true, `WASM invalid for shared=${shared}`);
}
// Planted-defect checks on countFpOpcodes (including v128.const 16-byte immediate skip)
assert.equal(countFpOpcodes(Uint8Array.from([1, 3, 0, 0x92, 0x0b])), 1, 'must catch f32.add');
assert.equal(
  countFpOpcodes(Uint8Array.from([1, 19, 0, 0xfd, 0x0c, ...new Array(16).fill(0), 0x0b])),
  0,
  'must skip v128.const immediate cleanly'
);
assert.equal(
  countFpOpcodes(Uint8Array.from([1, 21, 0, 0xfd, 0x0c, ...new Array(16).fill(0), 0xfd, 0xe4, 0x0b])),
  1,
  'must catch f32x4.add after v128.const'
);
assert.equal(isUorlh2Buffer(new Uint8Array(16)), false);
assert.equal(isUorlh2Buffer(new Uint8Array(512)), false);
assert.equal(computeExactUorlh2DramBytes(false), 116375);
assert.equal(computeExactUorlh2DramBytes(true), 34050);
assert.equal(computeOptimalUorlh2Workers(1), 1);
assert.equal(computeOptimalUorlh2Workers(4), 4);
assert.equal(computeOptimalUorlh2Workers(8), 4);
assert.equal(computeOptimalUorlh2Workers(10), 6);
assert.equal(computeOptimalUorlh2Workers(16), 12);
assert.equal(computeOptimalUorlh2Workers(32), 12);
console.log('[PASS] uorlh2 WASM validation (shared=false/true), fp_opcodes=0, DRAM=116375/34050, worker sizing OK');

// 2. If local scratch T7 model + golden exist, prove 0/32 bit-exact parity + WorkerCore e2e
const SCRATCH_MODEL =
  '/Users/casey.allard/.gemini/antigravity/brain/083be5c1-86e5-4aad-9655-3b2a37ea6e8e/scratch/t7_wasm/t7_tiled_int5.uorlh2';
const SCRATCH_GOLDEN =
  '/Users/casey.allard/.gemini/antigravity/brain/083be5c1-86e5-4aad-9655-3b2a37ea6e8e/scratch/t7_wasm/t7_golden_int5.json';

if (fs.existsSync(SCRATCH_MODEL) && fs.existsSync(SCRATCH_GOLDEN)) {
  const raw = new Uint8Array(fs.readFileSync(SCRATCH_MODEL));
  const golden = JSON.parse(fs.readFileSync(SCRATCH_GOLDEN, 'utf8'));
  assert.equal(isUorlh2Buffer(raw), true);

  const engine = new Uorlh2WasmEngine(raw, { allowShared: false });
  assert.equal(engine.fpOpcodes, 0);
  assert.equal(engine.exactDramBytesPerTok(false), 116375);
  assert.equal(engine.exactDramBytesPerTok(true), 34050);

  engine.wakeWorkers();
  engine.reset();
  let lastTok = 1;
  for (const p of golden.prompt_ids) {
    lastTok = engine.stepToken(p).bestT;
  }
  let mism = 0;
  for (let s = 0; s < golden.gen_ids.length; s++) {
    const tr = engine.stepToken(lastTok, { recordTrace: true });
    const ok =
      tr.bestT === golden.gen_ids[s] &&
      tr.bestL === golden.gen_logits_q12[s] &&
      hex64(tr.top128Fnv) === golden.top128_fnv[s] &&
      tr.clTrace!.every((v, i) => v === golden.cl_frames[s][i]) &&
      tr.moeTrace!.every((v, i) => v === golden.moe_experts[s][i]);
    if (!ok) mism++;
    lastTok = tr.bestT;
  }
  engine.parkWorkers();
  assert.equal(mism, 0, `expected 0/${golden.gen_ids.length} parity mismatches, got ${mism}`);
  engine.dispose();
  console.log(`[PASS] Browser TS Uorlh2WasmEngine parity: mismatches=0/${golden.gen_ids.length} (GPU == CPU == Browser TS)`);

  // 3. End-to-end UorNativeWorkerCore LOAD_BYTES -> BENCHMARK -> GENERATE -> UNLOAD
  const msgs: NativeUorlWorkerResponse[] = [];
  const core = new UorNativeWorkerCore({ postMessage: (m) => msgs.push(m) });
  await core.handleRequest({
    type: 'LOAD_BYTES',
    reqId: 1,
    id: 'test-uorlh2',
    filename: 't7_tiled_int5.uorlh2',
    bytes: raw.slice().buffer,
  });
  const loaded = msgs.find((m) => 'reqId' in m && m.reqId === 1);
  assert.equal(loaded?.type, 'LOADED');
  if (loaded?.type === 'LOADED') {
    assert.equal(loaded.meta.version, 2);
    assert.equal(loaded.meta.fullWasmEnabled, true);
    assert.equal(loaded.meta.vocabSize, 32768);
  }

  await core.handleRequest({ type: 'BENCHMARK', reqId: 2, numTokens: 16 });
  const bench = msgs.find((m) => 'reqId' in m && m.reqId === 2);
  assert.equal(bench?.type, 'BENCHMARK_DONE');
  if (bench?.type === 'BENCHMARK_DONE') {
    assert.equal(bench.receipt.parityValid, true);
    console.log(
      `[PASS] UorNativeWorkerCore BENCHMARK: ${bench.receipt.decodeTokPerSec} tok/s | ${bench.receipt.parityLabel}`
    );
  }

  await core.handleRequest({
    type: 'GENERATE',
    reqId: 3,
    prompt: 'def add(a, b):',
    maxNewTokens: 12,
    repPenaltyQ8: 0,
    repWindow: 24,
    decodeBatchSize: 4,
    fastExitStage3A: false,
  });
  const gen = msgs.find((m) => m.type === 'GENERATE_DONE' && m.reqId === 3);
  assert.equal(gen?.type, 'GENERATE_DONE');
  if (gen?.type === 'GENERATE_DONE') {
    assert.equal(gen.result.trace.floatOps, 0);
    assert.equal(gen.result.trace.matmulOps, 0);
    assert.equal(gen.result.trace.softmaxOps, 0);
    assert.ok(gen.result.backendLabel.includes('Full'), `expected Full label, got ${gen.result.backendLabel}`);
    console.log(
      `[PASS] UorNativeWorkerCore GENERATE (Full): ${gen.result.completionTokens} tok @ ${gen.result.tokensPerSec} tok/s | ${gen.result.backendLabel}`
    );
  }

  await core.handleRequest({
    type: 'GENERATE',
    reqId: 30,
    prompt: 'def add(a, b):',
    maxNewTokens: 12,
    repPenaltyQ8: 0,
    repWindow: 24,
    decodeBatchSize: 4,
    fastExitStage3A: true,
  });
  const genFast = msgs.find((m) => m.type === 'GENERATE_DONE' && m.reqId === 30);
  assert.equal(genFast?.type, 'GENERATE_DONE');
  if (genFast?.type === 'GENERATE_DONE') {
    assert.equal(genFast.result.trace.floatOps, 0);
    assert.ok(
      genFast.result.backendLabel.includes('Stage 3A Fast'),
      `expected Stage 3A Fast label, got ${genFast.result.backendLabel}`
    );
    console.log(
      `[PASS] UorNativeWorkerCore GENERATE (Stage 3A Fast): ${genFast.result.completionTokens} tok @ ${genFast.result.tokensPerSec} tok/s | ${genFast.result.backendLabel}`
    );
  }

  // Planted-defect: truncated .uorlh2 and corrupted table checksum must throw cleanly
  assert.throws(() => new Uorlh2WasmEngine(raw.subarray(0, raw.byteLength - 16), { allowShared: false }), /Truncated/);
  const tampered = raw.slice();
  tampered[312] ^= 0xff; // inside tables section
  assert.throws(() => new Uorlh2WasmEngine(tampered, { allowShared: false }), /checksum mismatch/);

  await core.handleRequest({ type: 'UNLOAD', reqId: 4 });
  const unl = msgs.find((m) => 'reqId' in m && m.reqId === 4);
  assert.equal(unl?.type, 'OK');
  console.log('[PASS] UorNativeWorkerCore UNLOAD clean + truncation/checksum negative checks');
} else {
  console.log('[SKIP] Local T7 scratch .uorlh2 not present — skipping parity check');
}
