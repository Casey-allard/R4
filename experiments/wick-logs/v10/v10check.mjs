// Read-only: v10 checks on a real checkpoint with Studio's own loader (no writes).
import fs from 'node:fs';
const E = '/mnt/nvme2tb/claude/uor-native/runs/v10-cuda/src/engine/uorLutLoader.ts';
const { parseUorlV2Model, verifyLoadedUorlV2Model, serializeUorlV10Model, forwardStepExactUorlV2, UorlV2RuntimeState } = await import(E);
const path = process.argv[2];
const bytes = new Uint8Array(fs.readFileSync(path));
const model = parseUorlV2Model(bytes);
const hex = (x) => `0x${BigInt.asUintN(64, BigInt(x)).toString(16).padStart(16, '0')}`;
console.log(`file ${path} ${bytes.byteLength} bytes, version ${model.header.version}`);
console.log(`wasmEngine defined: ${model.v10Experts?.wasmEngine !== undefined}`);
console.log(`header parity: ${hex(model.header.parityChecksum)}`);
for (let i = 0; i < 3; i++) {
  const r = verifyLoadedUorlV2Model(model, 'v10smoke50');
  console.log(`verify run ${i + 1}: parity ${r.computedParityHex} matches=${r.computedParityHex === '0x7e3ae319c5b3730b'} | ${r.browserCpuTokensPerSec} tok/s (${r.latencyUsPerToken} us/tok, 32 tokens, WASM path)`);
}
// V6: alternating User/Assistant, 48 tokens, WASM vs scalar. (a) self-fed; (b) inputs forced to the probe sequence.
for (const mode of ['self-fed', 'forced-probe-inputs']) {
  const sw = new UorlV2RuntimeState(model.header), ss = new UorlV2RuntimeState(model.header);
  let tw = 1, ts = 1, mism = -1; const outs = [];
  for (let t = 0; t < 48; t++) {
    const inW = mode === 'self-fed' ? tw : (t * 173 + 29) % model.header.vocabSize;
    const inS = mode === 'self-fed' ? ts : inW;
    tw = forwardStepExactUorlV2(model, sw, inW, (t & 1) === 1, false);
    ts = forwardStepExactUorlV2(model, ss, inS, (t & 1) === 1, true);
    outs.push(tw);
    if (tw !== ts && mism < 0) mism = t;
  }
  let carrierEq = sw.carrier.length === ss.carrier.length && sw.carrier.every((v, i) => v === ss.carrier[i]);
  console.log(`V6 ${mode}: first token mismatch=${mism < 0 ? 'none' : mism} | final carrier equal=${carrierEq} | distinct outputs=${new Set(outs).size} | outs[0..12]=${outs.slice(0, 12).join(',')}`);
}
// Throughput, warm, 256 tokens each path.
for (const scalar of [false, true]) {
  const st = new UorlV2RuntimeState(model.header);
  let tok = 1; const t0 = performance.now();
  for (let t = 0; t < 256; t++) tok = forwardStepExactUorlV2(model, st, (t * 173 + 29) % model.header.vocabSize, (t & 1) === 1, scalar);
  const ms = performance.now() - t0;
  console.log(`${scalar ? 'scalar i64' : 'WASM SIMD128'}: ${(256000 / ms).toFixed(1)} tok/s over 256 tokens, single thread`);
}
// V3: byte-identical reserialize.
const re = serializeUorlV10Model(model);
let firstDiff = -1;
for (let i = 0; i < Math.min(re.byteLength, bytes.byteLength); i++) if (re[i] !== bytes[i]) { firstDiff = i; break; }
console.log(`V3 reserialize: ${re.byteLength} bytes, identical=${re.byteLength === bytes.byteLength && firstDiff < 0}${firstDiff >= 0 ? ' first diff at ' + firstDiff : ''}`);
