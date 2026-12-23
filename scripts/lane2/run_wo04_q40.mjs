// Stage P7-L1A: 3-Way Bit-Exact `WO-04` Gate (`Rust CPU == CUDA SM 8.9 == Browser WASM SIMD128`)
// Zero Python (Operating Law 8). Includes 2 planted-defect checks + WASM SIMD128 popcnt benchmark.

import fs from "node:fs";
import { execFileSync } from "node:child_process";

// Load TS module via Node's native type-stripping or compiled JS path; passed via --engine-js.
const args = process.argv.slice(2);
let bin = "/mnt/nvme2tb/claude/uor-native/runs/r4-main/uor-r4-native/target/release/uor-r4-q40-serve";
let micro = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1a-native/uorq40/uorq40_micro.bin";
let engineModPath = "./uorQ40Wasm.mjs";
let qsaMode = "ratpoly16";
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--bin") bin = args[++i];
  else if (args[i] === "--micro") micro = args[++i];
  else if (args[i] === "--engine") engineModPath = args[++i];
  else if (args[i] === "--qsa-mode") qsaMode = args[++i];
}

const mod = await import(engineModPath);
const { auditQ40WasmZeroFloat, buildQ40PopcntWasmBytes, createQ40WasmPopcntKernel, fnv1aI32Hex, UorqContainer, UorQ40WasmEngine } = mod;

// 1. Static zero-float WASM bytecode audit
const wasmBytes = buildQ40PopcntWasmBytes();
const audit = auditQ40WasmZeroFloat(wasmBytes);
console.log(`[WO04-Q40] wasm_zero_fp_audit ok=${audit.ok} bytes=${wasmBytes.length} fp_opcodes=${audit.fpOpcodes.length} mode=${qsaMode}`);
if (!audit.ok) throw new Error("WASM zero-FP audit FAILED");

// 2. Run Rust CPU + CUDA SM 8.9 reference on micro fixture
const refJsonPath = "/tmp/wo04_q40_cpu_ref.json";
const cpuGpuOut = execFileSync(bin, ["--micro", micro, "--cuda", "--qsa-mode", qsaMode, "--dump-json", refJsonPath], { encoding: "utf8" });
process.stdout.write(cpuGpuOut);
const cpuRef = JSON.parse(fs.readFileSync(refJsonPath, "utf8"));

// 3. Run Browser WASM SIMD128 on exact same micro fixture & tokens
const raw = new Uint8Array(fs.readFileSync(micro));
const runWasm = (buf) => {
  const eng = new UorQ40WasmEngine(UorqContainer.fromBytes(buf), 128);
  let logits = new Int32Array(0);
  const t0 = performance.now();
  for (let i = 1; i <= 8; i++) logits = eng.forwardToken(i * 7 + 3, qsaMode);
  const dt = (performance.now() - t0) / 1000;
  return { logits, dt, fnv: fnv1aI32Hex(logits) };
};

const w = runWasm(raw);
let maxDiff = 0;
let firstDiff = "";
for (let i = 0; i < cpuRef.logits.length; i++) {
  const d = Math.abs(cpuRef.logits[i] - w.logits[i]);
  if (d > maxDiff) {
    maxDiff = d;
    if (!firstDiff) firstDiff = `idx=${i} cpu=${cpuRef.logits[i]} wasm=${w.logits[i]}`;
  }
}
console.log(`[WO04-Q40] wasm_fnv1a64=${w.fnv} cpu_gpu_fnv1a64=${cpuRef.fnv1a64} max_abs_diff=${maxDiff} elapsed=${w.dt.toFixed(3)}s (${(8 / w.dt).toFixed(2)} tok/s)`);
if (maxDiff !== 0 || w.fnv !== cpuRef.fnv1a64) {
  throw new Error(`3-WAY PARITY MISMATCH! ${firstDiff}`);
}
console.log("[WO04-Q40] 3-WAY_EXACT_MATCH: Rust_CPU == CUDA_SM89 == Browser_WASM_SIMD128 (max_abs_diff=0)");

// 4. Planted Defect 1: Flip 1 bit in blk.0 ternary MoE weight bit-plane
const cBase = UorqContainer.fromBytes(raw);
const badMoe = new Uint8Array(raw);
const m0 = cBase.tensors.get("blk.0.ffn_gate_exps.weight");
badMoe[cBase.dataBase + m0.offset] ^= 1;
const d1 = runWasm(badMoe);
const d1Caught = d1.fnv !== cpuRef.fnv1a64;
console.log(`[WO04-Q40] planted_defect_1_moe_bitflip caught=${d1Caught} hash=${d1.fnv}`);
if (!d1Caught) throw new Error("Planted defect 1 (MoE flip) NOT caught!");

// 5. Planted Defect 2: Flip 1 bit in an ACTUALLY ACCESSED blk.1 1-bit PLE row (token 0 = 10, head 0)
const badPle = new Uint8Array(raw);
const m1 = cBase.tensors.get("blk.1.ple_table_sign1");
const pleRow0 = Number((((10n * 179424673n) ^ (2n * 15485863n)) & ((1n << 64n) - 1n)) % 64n);
badPle[cBase.dataBase + m1.offset + pleRow0 * 18] ^= 1;
const d2 = runWasm(badPle);
const d2Caught = d2.fnv !== cpuRef.fnv1a64;
console.log(`[WO04-Q40] planted_defect_2_ple_bitflip row=${pleRow0} caught=${d2Caught} hash=${d2.fnv}`);
if (!d2Caught) throw new Error("Planted defect 2 (PLE flip) NOT caught!");

// 6. Planted Defect 3: Flip 1 bit in Pillar 3 S^3 9-class table (blk.3.attn_s3_class.weight)
let defectsCaught = 2;
const mS3 = cBase.tensors.get("blk.3.attn_s3_class.weight");
if (mS3) {
  const badS3 = new Uint8Array(raw);
  badS3[cBase.dataBase + mS3.offset + 4 * 4 + 2] ^= 0x04; // flip 1 bit in head 0, 2I class 4 (90-deg conjugacy class)
  const d3 = runWasm(badS3);
  const d3Caught = d3.fnv !== cpuRef.fnv1a64;
  console.log(`[WO04-Q40] planted_defect_3_s3_class_bitflip caught=${d3Caught} hash=${d3.fnv}`);
  if (!d3Caught) throw new Error("Planted defect 3 (S^3 class flip) NOT caught!");
  defectsCaught = 3;
}
console.log(`[WO04-Q40] planted_defects_caught=${defectsCaught}/${mS3 ? 3 : 2}`);

// 6. Microbenchmark raw WASM SIMD128 `i8x16.popcnt` throughput (128 weights x 7 planes / call)
const k = createQ40WasmPopcntKernel();
const iters = 200000;
const nChunks = 16; // 16 * 128 = 2048 weights per batch call
const tB0 = performance.now();
let sink = 0;
for (let i = 0; i < iters; i++) sink |= k.popcntDotBatch(0, 2048, 4096, 4160, nChunks);
const tB = (performance.now() - tB0) / 1000;
const totalOps = iters * nChunks * 128 * 7; // binary AND+POPCNT ops
console.log(`[WO04-Q40] wasm_simd128_popcnt_bench calls=${iters} n_chunks=${nChunks} elapsed=${tB.toFixed(3)}s eff_GOPS=${(totalOps / tB / 1e9).toFixed(2)} sink=${sink}`);
console.log("[WO04-Q40] WO04_Q40_ALL_PASS");
fs.rmSync(refJsonPath, { force: true });
