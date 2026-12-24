// Test 1: True Single-Stream Intra-Token Multi-Core CPU WASM SIMD128 Benchmark
// Measures real shared-memory Atomics spin-barrier latency, exact per-token DRAM read bytes,
// and single-stream decode tok/s across W = 1, 2, 4, 8, 12, 16 cores on wick.
// Zero Python tooling, zero assumptions, zero FP WASM opcodes.

import fs from 'node:fs';
import os from 'node:os';
import { performance } from 'node:perf_hooks';
import { parseUorlV2Model, UorlV2RuntimeState } from '../../src/engine/uorLutLoader.ts';
import { WasmSimd128FullUorlEngine } from '../../src/engine/uorlWasmSimd128Full.ts';
import {
  UorMultiCoreSingleStreamEngine,
  computeExactPerTokenBytes,
} from '../../src/engine/uorMultiCoreSingleStream.ts';

const modelPath = process.argv[2] || '/mnt/nvme2tb/claude/uor-native/runs/p4b-real-32k/P4B-All5-32K-MTP4-CSR.uor-lut';
const maxNew = Number(process.argv[3] || 64);
const workersList = (process.argv[4] || '1,2,4,8,12,16').split(',').map(Number);

const raw = new Uint8Array(fs.readFileSync(modelPath));
const prompt = [1, 17, 42, 99, 7, 13, 255, 19];

console.log(`=== TEST 1: SINGLE-STREAM INTRA-TOKEN MULTI-CORE WASM SIMD128 ===`);
console.log(`host=${os.hostname()} cpus=${os.cpus().length} model=${os.cpus()[0]?.model}`);
console.log(`loadavg=${os.loadavg().map((x) => x.toFixed(2)).join(',')}`);
console.log(`file=${modelPath} bytes=${raw.byteLength} gen_tokens=${maxNew}`);

// Baseline non-shared single-thread WasmSimd128FullUorlEngine
const mRef = parseUorlV2Model(raw.slice());
const refBytes = computeExactPerTokenBytes(mRef);
console.log(`EXACT_BYTES_FULL_MODEL=${JSON.stringify(refBytes)}`);
const refEng = new WasmSimd128FullUorlEngine(mRef);
const stRef = new UorlV2RuntimeState(mRef.header);
let lastTok = 1;
for (const p of prompt) lastTok = refEng.forwardStep(stRef, p);
const tRef0 = performance.now();
const refTokens = [];
for (let i = 0; i < maxNew; i++) {
  lastTok = refEng.forwardStep(stRef, lastTok);
  refTokens.push(lastTok);
}
const refWallMs = performance.now() - tRef0;
const refTps = (maxNew / refWallMs) * 1000;
console.log(`REF_SINGLE_THREAD_NONSHARED tok_s=${refTps.toFixed(2)} us_tok=${((refWallMs * 1000) / maxNew).toFixed(1)} wall_ms=${refWallMs.toFixed(2)} tokens_head=${refTokens.slice(0, 8).join(',')}`);

// Test 1A: Full-depth 12-block single-stream scaling across W cores
console.log(`\n--- TEST 1A: FULL 12-BLOCK SINGLE-STREAM SCALING ---`);
for (const W of workersList) {
  const m = parseUorlV2Model(raw.slice());
  const eng = await UorMultiCoreSingleStreamEngine.create(m, W);
  try {
    const barNs = eng.benchBarrierNs(10000);
    // Warm up 1 token
    const stWarm = new UorlV2RuntimeState(m.header);
    eng.forwardStepExact(stWarm, 1);

    const st = new UorlV2RuntimeState(m.header);
    const { tokens, stats } = eng.benchSingleStreamDecode(st, prompt, maxNew);
    const exact = tokens.length === refTokens.length && tokens.every((v, i) => v === refTokens[i]);
    const barUs = barNs / 1000;
    console.log(
      `FULL W=${String(W).padStart(2)} exact=${exact} tok_s=${stats.tokPerSec.toFixed(2)} us_tok=${stats.usPerToken.toFixed(1)} ` +
      `barrier_us=${barUs.toFixed(2)} dense_us=${(stats.denseParallelUs / maxNew).toFixed(1)} ` +
      `moe_us=${(stats.moeUs / maxNew).toFixed(1)} csr_us=${(stats.csrParallelUs / maxNew).toFixed(1)} ` +
      `glue_us=${(stats.glueUs / maxNew).toFixed(1)} fp_core=${stats.fpOpcodesCore} fp_bar=${stats.fpOpcodesBarrier} ` +
      `dram_B=${stats.exactBytes.dramReadBytesFullDepth}`
    );
  } finally {
    await eng.close();
  }
}

// Test 1B: Exact Stage 3A fast path (split_block=2, csr_topk=4) checking <= 128 KB/tok DRAM budget
console.log(`\n--- TEST 1B: STAGE 3A FAST PATH (split_block=2, 0/2..12) SINGLE-STREAM SCALING ---`);
const mFastInfo = parseUorlV2Model(raw.slice());
const fastByteInfo = computeExactPerTokenBytes(mFastInfo, { stage3aSplitBlockOverride: 2, csrTopKOverride: 4 });
console.log(`EXACT_BYTES_STAGE3A_S2_CSR4=${JSON.stringify({
  l2L3HotCoreBytes: fastByteInfo.l2L3HotCoreBytes,
  s3CayleyLutBytes: fastByteInfo.s3CayleyLutBytes,
  routedBytesPerBlock: fastByteInfo.routedBytesPerBlock,
  csrCentroidsBytes: fastByteInfo.csrCentroidsBytes,
  csrStage2AvgBytes: fastByteInfo.csrStage2AvgBytes,
  dramReadBytesStage3AFast: fastByteInfo.dramReadBytesStage3AFast,
  dramReadBytesFullDepth: fastByteInfo.dramReadBytesFullDepth,
  dramReadBytesAtEarlyExit80: fastByteInfo.dramReadBytesAtEarlyExit80,
  meets128KiBAt80: fastByteInfo.meets128KiBAt80,
})}`);

for (const W of workersList) {
  const m = parseUorlV2Model(raw.slice());
  if (m.csrReadout) m.csrReadout.topKCells = 4;
  const eng = await UorMultiCoreSingleStreamEngine.create(m, W);
  try {
    const st = new UorlV2RuntimeState(m.header);
    const { stats } = eng.benchSingleStreamDecode(st, prompt, maxNew, {
      stage3aForceFastBlock: 2,
      csrTopKOverride: 4,
    });
    const mtp123 = stats.tokPerSec * 1.23; // exact measured P4-B AR tok/cycle = 1.230
    const mtp214 = stats.tokPerSec * 2.143; // exact measured P4-A AR tok/cycle = 2.143
    console.log(
      `FAST_S2_CSR4 W=${String(W).padStart(2)} raw_tok_s=${stats.tokPerSec.toFixed(2)} us_tok=${stats.usPerToken.toFixed(1)} ` +
      `dense_us=${(stats.denseParallelUs / maxNew).toFixed(1)} moe_us=${(stats.moeUs / maxNew).toFixed(1)} ` +
      `csr_us=${(stats.csrParallelUs / maxNew).toFixed(1)} glue_us=${(stats.glueUs / maxNew).toFixed(1)} ` +
      `dram_fast_B=${stats.exactBytes.dramReadBytesStage3AFast} ` +
      `ref_mtp123=${mtp123.toFixed(0)} ref_mtp214=${mtp214.toFixed(0)}`
    );
  } finally {
    await eng.close();
  }
}

// Test 1C: Exact <= 128 KiB/tok budget path (split_block=1, csr_topk=2 => 128,512 B <= 131,072 B)
console.log(`\n--- TEST 1C: STAGE 3A <= 128 KiB/tok PATH (split_block=1, csr_topk=2) ---`);
const mS1Info = parseUorlV2Model(raw.slice());
const s1ByteInfo = computeExactPerTokenBytes(mS1Info, { stage3aSplitBlockOverride: 1, csrTopKOverride: 2 });
console.log(`EXACT_BYTES_STAGE3A_S1_CSR2=${JSON.stringify({
  l2L3HotCoreBytes: s1ByteInfo.l2L3HotCoreBytes,
  s3CayleyLutBytes: s1ByteInfo.s3CayleyLutBytes,
  routedBytesPerBlock: s1ByteInfo.routedBytesPerBlock,
  csrCentroidsBytes: s1ByteInfo.csrCentroidsBytes,
  csrStage2AvgBytes: s1ByteInfo.csrStage2AvgBytes,
  dramReadBytesStage3AFast: s1ByteInfo.dramReadBytesStage3AFast,
  meets128KiBFast: s1ByteInfo.dramReadBytesStage3AFast <= 131_072,
  dramReadBytesFullDepth: s1ByteInfo.dramReadBytesFullDepth,
  dramReadBytesAtEarlyExit80: s1ByteInfo.dramReadBytesAtEarlyExit80,
  meets128KiBAt80: s1ByteInfo.meets128KiBAt80,
})}`);

for (const W of workersList) {
  const m = parseUorlV2Model(raw.slice());
  if (m.csrReadout) m.csrReadout.topKCells = 2;
  const eng = await UorMultiCoreSingleStreamEngine.create(m, W);
  try {
    const st = new UorlV2RuntimeState(m.header);
    const { stats } = eng.benchSingleStreamDecode(st, prompt, maxNew, {
      stage3aForceFastBlock: 1,
      csrTopKOverride: 2,
    });
    const mtp123 = stats.tokPerSec * 1.23;
    const mtp214 = stats.tokPerSec * 2.143;
    console.log(
      `FAST_S1_CSR2 W=${String(W).padStart(2)} raw_tok_s=${stats.tokPerSec.toFixed(2)} us_tok=${stats.usPerToken.toFixed(1)} ` +
      `dense_us=${(stats.denseParallelUs / maxNew).toFixed(1)} moe_us=${(stats.moeUs / maxNew).toFixed(1)} ` +
      `csr_us=${(stats.csrParallelUs / maxNew).toFixed(1)} glue_us=${(stats.glueUs / maxNew).toFixed(1)} ` +
      `dram_fast_B=${stats.exactBytes.dramReadBytesStage3AFast} ` +
      `ref_mtp123=${mtp123.toFixed(0)} ref_mtp214=${mtp214.toFixed(0)}`
    );
  } finally {
    await eng.close();
  }
}

console.log(`END_LOADAVG=${os.loadavg().map((x) => x.toFixed(2)).join(',')}`);
