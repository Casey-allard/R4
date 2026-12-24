// Stage P7-L1E-HF: Verify 40-Layer `uor_r4_q40_wasm.wasm` (`+simd128`) bit-exact parity
// against Rust CPU & CUDA SM 8.9 (`fnv1a64=0x697710cac50e9e63`, `mode=RatPoly16`).
// Zero Python (Operating Law 8). Uses `fs.readSync` identically to OPFS `FileSystemSyncAccessHandle`.

import fs from "node:fs";
import path from "node:path";

const args = process.argv.slice(2);
let wasmPath = "/mnt/nvme2tb/claude/uor-native/runs/r4-main/uor-r4-native/target/wasm32-unknown-unknown/release/uor_r4_q40_wasm.wasm";
let modelDir = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/e5_polish512_step256";
let oraclePath = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1a-native/oracle_cubic.bin";
let expectHex = "0x697710cac50e9e63";
let runChat = true;
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--wasm") wasmPath = args[++i];
  else if (args[i] === "--model-dir") modelDir = args[++i];
  else if (args[i] === "--oracle") oraclePath = args[++i];
  else if (args[i] === "--expect") expectHex = args[++i];
  else if (args[i] === "--no-chat") runChat = false;
}

const fileNames = [
  "uorq40_hot_core.bin",
  "uorq40_vocab.bin",
  "uorq40_tokenizer.bin",
  "uorq40_ple_hybrid.bin",
];
for (let il = 0; il < 40; il++) {
  fileNames.push(`uorq40_moe_L${String(il).padStart(2, "0")}.bin`);
}
const fds = fileNames.map((nm) => fs.openSync(path.join(modelDir, nm), "r"));
const sizes = fileNames.map((nm) => fs.statSync(path.join(modelDir, nm)).size);

let mem = null;
const wasmBytes = fs.readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes, {
  env: {
    host_read_at(handleId, offLo, offHi, dstPtr, len) {
      const fd = fds[handleId >>> 0];
      if (fd === undefined) return -1;
      const off = (offHi >>> 0) * 4294967296 + (offLo >>> 0);
      const dst = new Uint8Array(mem.buffer, dstPtr >>> 0, len >>> 0);
      try {
        const n = fs.readSync(fd, dst, 0, len >>> 0, off);
        return n;
      } catch {
        return -2;
      }
    },
  },
});

const ex = instance.exports;
mem = ex.memory;

const t0 = performance.now();
const rc = ex.q40_init(sizes[0], sizes[1], sizes[2], 2048);
const initMs = performance.now() - t0;
console.log(`[q40-wasm] init rc=${rc} elapsed=${initMs.toFixed(1)}ms wasm_bytes=${wasmBytes.length}`);
if (rc !== 0) {
  throw new Error(`q40_init failed with code ${rc}`);
}

// Parse oracle tokens (`UORO` v1)
const ora = fs.readFileSync(oraclePath);
if (ora.subarray(0, 4).toString("ascii") !== "UORO") throw new Error("Bad UORO magic");
const nt = ora.readUInt32LE(8);
const oracleTokens = [];
for (let i = 0; i < nt; i++) oracleTokens.push(ora.readInt32LE(12 + i * 4));

ex.q40_reset();
const tp0 = performance.now();
let lastHash = 0n;
for (let i = 0; i < oracleTokens.length; i++) {
  if (i + 1 === oracleTokens.length) {
    lastHash = BigInt.asUintN(64, ex.q40_step_fnv1a64(oracleTokens[i], 2));
  } else {
    const sr = ex.q40_step(oracleTokens[i], 0, 2);
    if (sr < 0) throw new Error(`q40_step failed at prefill ${i}: ${sr}`);
  }
}
const parityMs = performance.now() - tp0;
const gotHex = "0x" + lastHash.toString(16).padStart(16, "0");
console.log(
  `[40L-wasm-parity] mode=RatPoly16 n_tok=${oracleTokens.length} wasm_fnv1a64=${gotHex} expect=${expectHex} elapsed=${(parityMs / 1000).toFixed(3)}s (${(oracleTokens.length / (parityMs / 1000)).toFixed(2)} tok/s)`
);
if (gotHex !== expectHex) {
  throw new Error(`40L WASM PARITY MISMATCH: got=${gotHex} expect=${expectHex}`);
}
console.log("[40L-wasm-parity] EXACT_MATCH 40-LAYER Rust_CPU == CUDA_SM89 == Browser_WASM32_SIMD128");

if (runChat) {
  const te = new TextEncoder();
  const td = new TextDecoder();
  const prompt = "<|im_start|>user\nWrite a simple JavaScript function sumEven(arr) that returns the sum of all even numbers in an array.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
  const pb = te.encode(prompt);
  const pPtr = ex.q40_alloc(pb.length);
  new Uint8Array(mem.buffer, pPtr, pb.length).set(pb);
  const maxIds = 512;
  const idsPtr = ex.q40_alloc(maxIds * 4);
  const nIds = ex.q40_tokenize(pPtr, pb.length, idsPtr, maxIds);
  const promptIds = Array.from(new Int32Array(mem.buffer, idsPtr, Math.min(nIds, maxIds)));
  ex.q40_free(pPtr, pb.length);
  ex.q40_free(idsPtr, maxIds * 4);

  ex.q40_reset();
  const tc0 = performance.now();
  let nextTok = 0;
  for (let i = 0; i < promptIds.length; i++) {
    nextTok = ex.q40_step(promptIds[i], i + 1 === promptIds.length ? 1 : 0, 2);
  }
  const genIds = [];
  const outBufPtr = ex.q40_alloc(256);
  let outStr = "";
  let stoppedEos = false;
  for (let g = 0; g < 80; g++) {
    genIds.push(nextTok);
    if (nextTok === 248046 || nextTok === 248044) {
      stoppedEos = true;
      break;
    }
    const blen = ex.q40_detokenize_one(nextTok, outBufPtr, 256);
    if (blen > 0) {
      outStr += td.decode(new Uint8Array(mem.buffer, outBufPtr, Math.min(blen, 256)), { stream: true });
    }
    nextTok = ex.q40_step(nextTok, 1, 2);
  }
  outStr += td.decode();
  ex.q40_free(outBufPtr, 256);
  const chatS = (performance.now() - tc0) / 1000;
  console.log(`[q40-wasm-chat] n_prompt=${promptIds.length} n_gen=${genIds.length} stopped_eos=${stoppedEos} last_tok=${genIds[genIds.length - 1]} elapsed=${chatS.toFixed(2)}s (${(genIds.length / chatS).toFixed(2)} tok/s)`);
  console.log(outStr);
}

for (const fd of fds) fs.closeSync(fd);
