// Check 2: Real All-Core SharedArrayBuffer WASM SIMD128 i8x16.swizzle + 2-Plane Stage-2 Benchmark
// Zero Python, zero external deps, zero FP WASM opcodes (enforced by bytecode scanner).
//
// Measures true single-stream intra-token CPU-only decode readout latency:
//   - Stage-1 LUT build: INT8 centroids (B x 16 x sub, L1d-resident) dot INT4/INT5 z_q[512] -> int8 T_i8[B*16]
//   - Stage-1 scan: Transposed packed-nibble codes_packed[tile][b_pair][16] (V=32,768 = 2,048 tiles x 16)
//     using real WASM SIMD128 i8x16.swizzle + i16x8.extend_low/high + i16x8.add + i16x8.ge_s/bitmask skip
//     feeding each worker's exact top-M min-heap (100% provably exact with tie-break safety).
//   - Stage-2 refine: Exact 2-plane residual ternary (T1*2 + T2) x 3-plane INT4 {-7..+7} dot_bitplane_int4
//     at roDim=512 (258 B/row) using real WASM SIMD128 i8x16.popcnt + i16x8.extadd_pairwise_i8x16_s.
//
// Usage: node scripts/lane2/bench_pq_swizzle_multicore.mjs [steps=512] [workers=1,2,4,8,12,16]

import os from 'node:os';
import { performance } from 'node:perf_hooks';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';

const VOCAB = 32768;
const TILES = VOCAB / 16; // 2,048 tiles of 16 tokens
const RO_DIM = 512;
const WPR = RO_DIM / 64; // 8 u64 words = 64 bytes per plane
const PLANE_BYTES = WPR * 8; // 64 B
const ROW_2P_BYTES = 4 * PLANE_BYTES + 2; // 258 B/row (pos1, neg1, pos2, neg2, scale_q15)

const STEPS = Number(process.argv[2] || 512);
const MAX_CPUS = os.cpus().length;
const WORKERS_LIST = (process.argv[3] || '1,2,4,8,12,16')
  .split(',')
  .map(Number)
  .filter((w) => w >= 1 && w <= MAX_CPUS);

// -----------------------------------------------------------------------------
// Minimal WASM binary encoder + FP-opcode verifier (zero external deps)
// -----------------------------------------------------------------------------
function uleb(n) {
  const out = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}
function sleb(n) {
  const out = [];
  let v = n | 0;
  let more = true;
  while (more) {
    let b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
  return out;
}
const vec = (items) => [...uleb(items.length), ...items.flat()];
const sec = (id, bytes) => [id, ...uleb(bytes.length), ...bytes];
const encStr = (s) => {
  const b = [...new TextEncoder().encode(s)];
  return [...uleb(b.length), ...b];
};
const lGet = (i) => [0x20, ...uleb(i)];
const lSet = (i) => [0x21, ...uleb(i)];
const lTee = (i) => [0x22, ...uleb(i)];
const i32C = (v) => [0x41, ...sleb(v)];
const i32Add = () => [0x6a];
const i32Sub = () => [0x6b];
const i32Mul = () => [0x6c];
const i32And = () => [0x71];
const i32Shl = () => [0x74];
const i32ShrS = () => [0x75];
const i32ShrU = () => [0x76];
const i32LtS = () => [0x48];
const i32LtU = () => [0x49];
const i32GtS = () => [0x4a];
const i32Eqz = () => [0x45];
const i32Load = (off = 0, align = 2) => [0x28, ...uleb(align), ...uleb(off)];
const i32Load8S = (off = 0) => [0x2c, 0x00, ...uleb(off)];
const i32Load16S = (off = 0) => [0x2e, 0x01, ...uleb(off)];
const i32Store = (off = 0, align = 2) => [0x36, ...uleb(align), ...uleb(off)];
const i32Store8 = (off = 0) => [0x3a, 0x00, ...uleb(off)];
const i32Store16 = (off = 0) => [0x3b, 0x01, ...uleb(off)];
const i32Load16U = (off = 0) => [0x2f, 0x01, ...uleb(off)];
const simd = (op) => [0xfd, ...uleb(op)];
const v128Load = (off = 0, align = 0) => [...simd(0x00), ...uleb(align), ...uleb(off)];
const v128Store = (off = 0, align = 0) => [...simd(0x0b), ...uleb(align), ...uleb(off)];
const i8x16Swizzle = () => simd(0x0e);
const i8x16Splat = () => simd(0x0f);
const i16x8Splat = () => simd(0x10);
const i16x8GeS = () => simd(0x35);
const v128And = () => simd(0x4e);
const v128Or = () => simd(0x50);
const i8x16Popcnt = () => simd(0x62);
const i8x16ShrU = () => simd(0x6d);
const i16x8ExtAddS = () => simd(0x7c);
const i32x4ExtAddS = () => simd(0x7e);
const i16x8Bitmask = () => simd(0x84);
const i16x8ExtendLowS = () => simd(0x87);
const i16x8ExtendHighS = () => simd(0x88);
const i16x8Add = () => simd(0x8e);
const i32x4Extract = (l) => [...simd(0x1b), l];
const i32x4Add = () => simd(0xae);

// Scan WASM code section strictly for ANY float/double opcode (0x2a,0x2b,0x38,0x39,0x43,0x44,0x5b..0x66,0x8b..0xa6,0xb2..0xbf)
function countFpOpcodes(codeBytes) {
  let count = 0;
  let i = 0;
  const nFuncs = (() => {
    let r = 0, s = 0;
    while (i < codeBytes.length) { const b = codeBytes[i++]; r |= (b & 0x7f) << s; if (!(b & 0x80)) break; s += 7; }
    return r;
  })();
  for (let f = 0; f < nFuncs; f++) {
    let bodyLen = 0, s = 0;
    while (i < codeBytes.length) { const b = codeBytes[i++]; bodyLen |= (b & 0x7f) << s; if (!(b & 0x80)) break; s += 7; }
    const end = i + bodyLen;
    // Skip locals decl
    let nLoc = 0; s = 0;
    while (i < end) { const b = codeBytes[i++]; nLoc |= (b & 0x7f) << s; if (!(b & 0x80)) break; s += 7; }
    for (let l = 0; l < nLoc; l++) {
      while (i < end && (codeBytes[i++] & 0x80)) {}
      i++; // valtype
    }
    while (i < end) {
      const op = codeBytes[i++];
      if (op === 0xfd) {
        let sub = 0; s = 0;
        while (i < end) { const b = codeBytes[i++]; sub |= (b & 0x7f) << s; if (!(b & 0x80)) break; s += 7; }
        if (sub >= 0x41 && sub <= 0x4c) count++; // f32x4/f64x2 cmp
        if (sub >= 0xe0) count++; // f32x4/f64x2 arith/conv
        if (sub === 0x13 || sub === 0x14 || sub === 0x1f || sub === 0x20 || sub === 0x21 || sub === 0x22) count++;
        if (sub === 0x00 || sub === 0x0b) {
          while (i < end && (codeBytes[i++] & 0x80)) {}
          while (i < end && (codeBytes[i++] & 0x80)) {}
        }
      } else if (op === 0xfe) {
        let sub = 0; s = 0;
        while (i < end) { const b = codeBytes[i++]; sub |= (b & 0x7f) << s; if (!(b & 0x80)) break; s += 7; }
        if (sub !== 0x03 && sub !== 0x17) {
          while (i < end && (codeBytes[i++] & 0x80)) {}
          while (i < end && (codeBytes[i++] & 0x80)) {}
        }
      } else if (op === 0x43) { i += 4; count++; }
      else if (op === 0x44) { i += 8; count++; }
      else if ((op >= 0x2a && op <= 0x2b) || (op >= 0x38 && op <= 0x39)) {
        count++;
        while (i < end && (codeBytes[i++] & 0x80)) {}
        while (i < end && (codeBytes[i++] & 0x80)) {}
      } else if ((op >= 0x5b && op <= 0x66) || (op >= 0x8b && op <= 0xa6) || (op >= 0xb2 && op <= 0xbf)) {
        count++;
      } else if (op === 0x28 || op === 0x29 || (op >= 0x2c && op <= 0x37) || (op >= 0x3a && op <= 0x3e)) {
        while (i < end && (codeBytes[i++] & 0x80)) {}
        while (i < end && (codeBytes[i++] & 0x80)) {}
      } else if (op === 0x41 || op === 0x42) {
        while (i < end && (codeBytes[i++] & 0x80)) {}
      } else if (op === 0x20 || op === 0x21 || op === 0x22 || op === 0x23 || op === 0x24 || op === 0x0c || op === 0x0d || op === 0x10) {
        while (i < end && (codeBytes[i++] & 0x80)) {}
      } else if (op === 0x02 || op === 0x03 || op === 0x04) {
        i++; // blocktype
      }
    }
    i = end;
  }
  return count;
}

function buildPqSwizzleWasmModule(memPages) {
  // Types:
  // 0: (i32, i32, i32, i32, i32, i32, i32, i32) -> i32  (pq_lut_build_i8)
  // 1: (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32  (pq_scan_tiles_topm)
  // 2: (i32, i32, i32, i32, i32, i32, i32, i32) -> i32  (stage2_2p_int4_eval)
  const types = vec([
    [0x60, ...vec([0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f]), ...vec([0x7f])],
    [0x60, ...vec([0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f]), ...vec([0x7f])],
    [0x60, ...vec([0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f]), ...vec([0x7f])],
  ]);
  // Shared memory import: env.mem
  const imports = vec([
    [...encStr('env'), ...encStr('mem'), 0x02, 0x03, ...uleb(memPages), ...uleb(memPages)],
  ]);
  const funcs = vec([[0], [1], [2]]);
  const exports = vec([
    [...encStr('pq_lut_build_i8'), 0x00, 0],
    [...encStr('pq_scan_tiles_topm'), 0x00, 1],
    [...encStr('stage2_2p_int4_eval'), 0x00, 2],
  ]);

  // Func 0: pq_lut_build_i8(z_i8_ptr, cent_i8_ptr, tf_i32_ptr, ti8_ptr, B, sub, out_max_abs, do_quant) -> max_abs
  // If do_quant==0: computes tf_i32[b*16+k] = sum_d z[b*sub+d]*cent[(b*16+k)*sub+d], tracks & returns max_abs
  // If do_quant==1: quantizes tf_i32[0..B*16] into ti8[0..B*16] with int scale max_abs (clamped [-127,127]): q = clamp(tf * 127 / max_abs)
  const f0Body = [
    // locals: 8=b, 9=k, 10=d, 11=acc, 12=max_abs, 13=n_bk, 14=idx, 15=v
    ...vec([
      [8, 0x7f], // i32
    ]),
    // if do_quant == 0
    ...lGet(7), ...i32Eqz(), 0x04, 0x40,
      ...i32C(0), ...lSet(12),
      ...i32C(0), ...lSet(8),
      0x03, 0x40, // loop b
        ...i32C(0), ...lSet(9),
        0x03, 0x40, // loop k
          ...i32C(0), ...lSet(11),
          ...i32C(0), ...lSet(10),
          0x03, 0x40, // loop d
            // z[b*sub + d]
            ...lGet(0), ...lGet(8), ...lGet(5), ...i32Mul(), ...i32Add(), ...lGet(10), ...i32Add(), ...i32Load8S(0),
            // cent[(b*16+k)*sub + d]
            ...lGet(1), ...lGet(8), ...i32C(4), ...i32Shl(), ...lGet(9), ...i32Add(), ...lGet(5), ...i32Mul(), ...i32Add(), ...lGet(10), ...i32Add(), ...i32Load8S(0),
            ...i32Mul(), ...lGet(11), ...i32Add(), ...lSet(11),
            ...lGet(10), ...i32C(1), ...i32Add(), ...lTee(10), ...lGet(5), ...i32LtS(), 0x0d, 0,
          0x0b, // end d
          // tf[(b*16+k)*4] = acc
          ...lGet(2), ...lGet(8), ...i32C(4), ...i32Shl(), ...lGet(9), ...i32Add(), ...i32C(2), ...i32Shl(), ...i32Add(),
          ...lGet(11), ...i32Store(0, 2),
          // v = abs(acc)
          ...lGet(11), ...i32C(0), ...i32LtS(), 0x04, 0x7f, ...i32C(0), ...lGet(11), ...i32Sub(), 0x05, ...lGet(11), 0x0b, ...lSet(15),
          ...lGet(15), ...lGet(12), ...i32GtS(), 0x04, 0x40, ...lGet(15), ...lSet(12), 0x0b,
          ...lGet(9), ...i32C(1), ...i32Add(), ...lTee(9), ...i32C(16), ...i32LtS(), 0x0d, 0,
        0x0b, // end k
        ...lGet(8), ...i32C(1), ...i32Add(), ...lTee(8), ...lGet(4), ...i32LtS(), 0x0d, 0,
      0x0b, // end b
      ...lGet(12), 0x0f,
    0x0b, // end if
    // do_quant == 1: scale tf_i32[0..B*16] into ti8[0..B*16]
    ...lGet(4), ...i32C(4), ...i32Shl(), ...lSet(13),
    ...lGet(6), ...i32C(1), ...i32LtS(), 0x04, 0x40, ...i32C(1), ...lSet(6), 0x0b,
    ...i32C(0), ...lSet(14),
    0x03, 0x40,
      ...lGet(2), ...lGet(14), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
      ...i32C(127), ...i32Mul(), ...lSet(11),
      // round-to-nearest integer div by max_abs (symmetric +/- half)
      ...lGet(11), ...i32C(0), ...i32LtS(), 0x04, 0x7f,
        ...lGet(11), ...lGet(6), ...i32C(1), ...i32ShrS(), ...i32Sub(),
      0x05,
        ...lGet(11), ...lGet(6), ...i32C(1), ...i32ShrS(), ...i32Add(),
      0x0b,
      ...lGet(6), 0x6d, // i32.div_s
      ...lTee(15),
      ...i32C(127), ...i32GtS(), 0x04, 0x40, ...i32C(127), ...lSet(15), 0x0b,
      ...lGet(15), ...i32C(-127), ...i32LtS(), 0x04, 0x40, ...i32C(-127), ...lSet(15), 0x0b,
      ...lGet(3), ...lGet(14), ...i32Add(), ...lGet(15), ...i32Store8(0),
      ...lGet(14), ...i32C(1), ...i32Add(), ...lTee(14), ...lGet(13), ...i32LtS(), 0x0d, 0,
    0x0b,
    ...lGet(6), 0x0b,
  ];

  // Func 1: pq_scan_tiles_topm(
  //   0=codes_ptr, 1=ti8_ptr, 2=bias_i16_ptr, 3=tile_start, 4=tile_end, 5=b_pairs,
  //   6=heap_scores_ptr (i32[M]), 7=heap_toks_ptr (i32[M]), 8=M, 9=scores_out_ptr (0=skip)
  // ) -> heap_size
  // Transposed layout: codes[tile * b_pairs * 16 + bp * 16 + lane] holds (code_b0 | (code_b1 << 4))
  // Uses real WASM SIMD128 i8x16.swizzle + i16x8.extend_low/high + i16x8.add + i16x8.ge_s/bitmask fast-skip!
  const f1Body = [
    ...vec([
      [11, 0x7f], // i32 locals: 10=tile, 11=bp, 12=c_ptr, 13=t_ptr, 14=mask, 15=lane, 16=sc, 17=tok, 18=hsz, 19=thresh, 20=tmp
      [4, 0x7f],  // 21=ci, 22=li, 23=ri, 24=sw
      [8, 0x7b],  // v128 locals: 25=mask0f, 26=accLo, 27=accHi, 28=pk, 29=lut, 30=v, 31=threshV, 32=bPtrTmp(no, use 32=geMask)
    ]),
    // mask0f = i8x16.splat(0x0f)
    ...i32C(0x0f), ...i8x16Splat(), ...lSet(25),
    ...i32C(0), ...lSet(18), // heap_size = 0
    ...i32C(-32768), ...lSet(19), // thresh = -32768
    ...i32C(-32768), ...i16x8Splat(), ...lSet(31),
    // tile loop
    ...lGet(3), ...lSet(10),
    0x03, 0x40, // loop tiles
      // Load vocab_bias_q8[tile*16 .. tile*16+16] into accLo, accHi
      ...lGet(2), ...lGet(10), ...i32C(5), ...i32Shl(), ...i32Add(), ...lTee(20),
      ...v128Load(0, 1), ...lSet(26),
      ...lGet(20), ...v128Load(16, 1), ...lSet(27),
      // c_ptr = codes_ptr + tile * b_pairs * 16
      ...lGet(0), ...lGet(10), ...lGet(5), ...i32Mul(), ...i32C(4), ...i32Shl(), ...i32Add(), ...lSet(12),
      ...lGet(1), ...lSet(13), // t_ptr = ti8_ptr
      ...i32C(0), ...lSet(11), // bp = 0
      0x03, 0x40, // loop b_pairs
        ...lGet(12), ...v128Load(0, 0), ...lSet(28),
        // low nibble -> subspace 2*bp
        ...lGet(13), ...v128Load(0, 0), ...lSet(29),
        ...lGet(29), ...lGet(28), ...lGet(25), ...v128And(), ...i8x16Swizzle(), ...lSet(30),
        ...lGet(26), ...lGet(30), ...i16x8ExtendLowS(), ...i16x8Add(), ...lSet(26),
        ...lGet(27), ...lGet(30), ...i16x8ExtendHighS(), ...i16x8Add(), ...lSet(27),
        // high nibble -> subspace 2*bp + 1
        ...lGet(13), ...v128Load(16, 0), ...lSet(29),
        ...lGet(29), ...lGet(28), ...i32C(4), ...i8x16ShrU(), ...i8x16Swizzle(), ...lSet(30),
        ...lGet(26), ...lGet(30), ...i16x8ExtendLowS(), ...i16x8Add(), ...lSet(26),
        ...lGet(27), ...lGet(30), ...i16x8ExtendHighS(), ...i16x8Add(), ...lSet(27),

        ...lGet(12), ...i32C(16), ...i32Add(), ...lSet(12),
        ...lGet(13), ...i32C(32), ...i32Add(), ...lSet(13),
        ...lGet(11), ...i32C(1), ...i32Add(), ...lTee(11), ...lGet(5), ...i32LtS(), 0x0d, 0,
      0x0b, // end bp loop

      // Optional full scores dump for bit-exact parity verification
      ...lGet(9), 0x04, 0x40,
        ...lGet(9), ...lGet(10), ...i32C(5), ...i32Shl(), ...i32Add(), ...lTee(20),
        ...lGet(26), ...v128Store(0, 1),
        ...lGet(20), ...lGet(27), ...v128Store(16, 1),
      0x0b,

      // Fast SIMD128 threshold check: skip entire 16-token tile if NO lane >= thresh!
      ...lGet(26), ...lGet(31), ...i16x8GeS(),
      ...lGet(27), ...lGet(31), ...i16x8GeS(),
      ...v128Or(), ...i16x8Bitmask(), ...lTee(14),
      0x04, 0x40, // if mask != 0
        // Store 16 i16 scores to per-worker scratch area at heap_scores_ptr + 2048 (race-free!)
        ...lGet(6), ...i32C(2048), ...i32Add(), ...lTee(20),
        ...lGet(26), ...v128Store(0, 1),
        ...lGet(20), ...lGet(27), ...v128Store(16, 1),
        ...i32C(0), ...lSet(15), // lane = 0
        0x03, 0x40, // loop 16 lanes
          // if (acc[lane] >= thresh) — check bit (lane & 7) in mask (lane<8 ? accLo : accHi => OR mask covers both)
          ...lGet(14), ...i32C(1), ...lGet(15), ...i32C(7), ...i32And(), ...i32Shl(), ...i32And(),
          0x04, 0x40,
            ...lGet(20), ...lGet(15), ...i32C(1), ...i32Shl(), ...i32Add(), ...i32Load16S(0), ...lSet(16),
            ...lGet(10), ...i32C(4), ...i32Shl(), ...lGet(15), ...i32Add(), ...lSet(17),
            // Insert into min-heap of size M (min at index 0; tie-break: LARGER tok_id is smaller/worse so evicted first!)
            ...lGet(18), ...lGet(8), ...i32LtS(),
            0x04, 0x40, // heap not full: push at hsz, sift up
              ...lGet(6), ...lGet(18), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(16), ...i32Store(0, 2),
              ...lGet(7), ...lGet(18), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(17), ...i32Store(0, 2),
              ...lGet(18), ...lTee(21), ...i32C(1), ...i32Add(), ...lSet(18),
              // sift up
              0x02, 0x40, 0x03, 0x40,
                ...lGet(21), ...i32Eqz(), 0x0d, 1,
                ...lGet(21), ...i32C(1), ...i32Sub(), ...i32C(1), ...i32ShrS(), ...lSet(22), // parent
                // swap if child < parent (sc < psc || (sc == psc && tok > ptok))
                ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                ...lGet(6), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                ...i32LtS(),
                ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                ...lGet(6), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                0x46, // i32.eq
                ...lGet(7), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                ...lGet(7), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                ...i32GtS(), ...i32And(),
                0x72, // i32.or
                0x04, 0x40,
                  // swap scores
                  ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(24),
                  ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(),
                  ...lGet(6), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
                  ...lGet(6), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(24), ...i32Store(0, 2),
                  // swap toks
                  ...lGet(7), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(24),
                  ...lGet(7), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(),
                  ...lGet(7), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
                  ...lGet(7), ...lGet(22), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(24), ...i32Store(0, 2),
                  ...lGet(22), ...lSet(21),
                  0x0c, 1,
                0x0b,
              0x0b, 0x0b,
              // if hsz == M update thresh
              ...lGet(18), ...lGet(8), 0x46, 0x04, 0x40,
                ...lGet(6), ...i32Load(0, 2), ...lTee(19), ...i16x8Splat(), ...lSet(31),
              0x0b,
            0x05, // heap full: replace root if better (sc > h0 || (sc == h0 && tok < t0))
              ...lGet(16), ...lGet(6), ...i32Load(0, 2), ...i32GtS(),
              ...lGet(16), ...lGet(6), ...i32Load(0, 2), 0x46,
              ...lGet(17), ...lGet(7), ...i32Load(0, 2), ...i32LtS(), ...i32And(),
              0x72, // i32.or
              0x04, 0x40,
                ...lGet(6), ...lGet(16), ...i32Store(0, 2),
                ...lGet(7), ...lGet(17), ...i32Store(0, 2),
                // sift down from 0
                ...i32C(0), ...lSet(21),
                0x02, 0x40, 0x03, 0x40,
                  ...lGet(21), ...i32C(1), ...i32Shl(), ...i32C(1), ...i32Add(), ...lSet(22), // left
                  ...lGet(22), ...lGet(8), 0x4e, 0x0d, 1, // i32.ge_s -> break
                  ...lGet(22), ...lSet(24), // smallest = left
                  ...lGet(22), ...i32C(1), ...i32Add(), ...lTee(23), ...lGet(8), ...i32LtS(), 0x04, 0x40,
                    // if right < left
                    ...lGet(6), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                    ...lGet(6), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                    ...i32LtS(),
                    ...lGet(6), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                    ...lGet(6), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                    0x46,
                    ...lGet(7), ...lGet(23), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                    ...lGet(7), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                    ...i32GtS(), ...i32And(),
                    0x72,
                    0x04, 0x40, ...lGet(23), ...lSet(24), 0x0b,
                  0x0b,
                  // if smallest < ci swap
                  ...lGet(6), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                  ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                  ...i32LtS(),
                  ...lGet(6), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                  ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                  0x46,
                  ...lGet(7), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                  ...lGet(7), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2),
                  ...i32GtS(), ...i32And(),
                  0x72,
                  0x04, 0x40,
                    ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(23),
                    ...lGet(6), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(),
                    ...lGet(6), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
                    ...lGet(6), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(23), ...i32Store(0, 2),
                    ...lGet(7), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lSet(23),
                    ...lGet(7), ...lGet(21), ...i32C(2), ...i32Shl(), ...i32Add(),
                    ...lGet(7), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...i32Store(0, 2),
                    ...lGet(7), ...lGet(24), ...i32C(2), ...i32Shl(), ...i32Add(), ...lGet(23), ...i32Store(0, 2),
                    ...lGet(24), ...lSet(21),
                    0x0c, 1,
                  0x0b,
                0x0b, 0x0b,
                // update thresh
                ...lGet(6), ...i32Load(0, 2), ...lTee(19), ...i16x8Splat(), ...lSet(31),
              0x0b,
            0x0b, // end heap push/replace
          0x0b, // end lane mask check
          ...lGet(15), ...i32C(1), ...i32Add(), ...lTee(15), ...i32C(16), ...i32LtS(), 0x0d, 0,
        0x0b, // end lane loop
      0x0b, // end mask != 0
      ...lGet(10), ...i32C(1), ...i32Add(), ...lTee(10), ...lGet(4), ...i32LtS(), 0x0d, 0,
    0x0b, // end tile loop
    ...lGet(18), 0x0b,
  ];

  // Func 2: stage2_2p_int4_eval(
  //   0=w2p_ptr (VOCAB x 258 B), 1=bias_i16_ptr, 2=ap_ptr (3*64 B), 3=an_ptr (3*64 B),
  //   4=cand_toks_ptr, 5=cand_start, 6=cand_end, 7=out_best_ptr (i32[2]: best_logit, best_tok)
  // ) -> best_logit
  // Exact 2-plane (T1*2 + T2) x 3-plane INT4 {-7..+7} dot using WASM SIMD128 i8x16.popcnt!
  const planeDot16 = (wpOff, wnOff, apOff, anOff) => [
    ...lGet(11), ...v128Load(wpOff, 2), ...lSet(16),
    ...lGet(11), ...v128Load(wnOff, 2), ...lSet(17),
    ...lGet(2), ...v128Load(apOff, 2), ...lSet(18),
    ...lGet(3), ...v128Load(anOff, 2), ...lSet(19),
    // agree - disagree
    ...lGet(16), ...lGet(18), ...v128And(), ...i8x16Popcnt(), ...i16x8ExtAddS(),
    ...lGet(17), ...lGet(19), ...v128And(), ...i8x16Popcnt(), ...i16x8ExtAddS(),
    ...i16x8Add(),
    ...lGet(16), ...lGet(19), ...v128And(), ...i8x16Popcnt(), ...i16x8ExtAddS(),
    ...lGet(17), ...lGet(18), ...v128And(), ...i8x16Popcnt(), ...i16x8ExtAddS(),
    ...i16x8Add(),
    ...simd(0x91), // i16x8.sub
  ];
  const sumPlane4 = (wpOff, wnOff, apOff, anOff) => [
    ...planeDot16(wpOff + 0, wnOff + 0, apOff + 0, anOff + 0),
    ...planeDot16(wpOff + 16, wnOff + 16, apOff + 16, anOff + 16), ...i16x8Add(),
    ...planeDot16(wpOff + 32, wnOff + 32, apOff + 32, anOff + 32), ...i16x8Add(),
    ...planeDot16(wpOff + 48, wnOff + 48, apOff + 48, anOff + 48), ...i16x8Add(),
    ...i32x4ExtAddS(),
  ];
  const dotPlaneHsum = (wpOff, wnOff) => [
    // p0 + (p1 << 1) + (p2 << 2)
    ...sumPlane4(wpOff, wnOff, 0, 0),
    ...sumPlane4(wpOff, wnOff, 64, 64), ...simd(0xab), // placeholder? Use i32x4.add twice instead!
  ];
  const dotPlaneExact = (wpOff, wnOff) => [
    ...sumPlane4(wpOff, wnOff, 0, 0),
    ...sumPlane4(wpOff, wnOff, 64, 64), ...lTee(20), ...lGet(20), ...i32x4Add(), ...i32x4Add(),
    ...sumPlane4(wpOff, wnOff, 128, 128), ...lTee(20), ...lGet(20), ...i32x4Add(), ...lTee(20), ...lGet(20), ...i32x4Add(), ...i32x4Add(),
    ...lTee(20), ...i32x4Extract(0),
    ...lGet(20), ...i32x4Extract(1), ...i32Add(),
    ...lGet(20), ...i32x4Extract(2), ...i32Add(),
    ...lGet(20), ...i32x4Extract(3), ...i32Add(),
  ];

  const f2Body = [];
  f2Body.push(
    ...vec([
      [8, 0x7f], // 8=idx, 9=tok, 10=logit, 11=row_ptr, 12=d1, 13=d2, 14=bestL, 15=bestT
      [5, 0x7b], // 16..20 v128
    ]),
    ...i32C(-2147483648), ...lSet(14),
    ...i32C(0), ...lSet(15),
    ...lGet(5), ...lSet(8),
    0x03, 0x40,
      ...lGet(4), ...lGet(8), ...i32C(2), ...i32Shl(), ...i32Add(), ...i32Load(0, 2), ...lTee(9),
      ...i32C(ROW_2P_BYTES), ...i32Mul(), ...lGet(0), ...i32Add(), ...lSet(11),
      ...dotPlaneExact(0, 64), ...lSet(12),
      ...dotPlaneExact(128, 192), ...lSet(13),
      ...lGet(12), ...i32C(1), ...i32Shl(), ...lGet(13), ...i32Add(),
      ...lGet(11), ...i32Load16S(256), ...i32Mul(), ...i32C(9), ...i32ShrS(),
      ...lGet(1), ...lGet(9), ...i32C(1), ...i32Shl(), ...i32Add(), ...i32Load16S(0), ...i32Add(),
      ...lTee(10),
      ...lGet(14), ...i32GtS(),
      ...lGet(10), ...lGet(14), 0x46, ...lGet(9), ...lGet(15), ...i32LtS(), ...i32And(),
      0x72,
      0x04, 0x40,
        ...lGet(10), ...lSet(14),
        ...lGet(9), ...lSet(15),
      0x0b,
      ...lGet(8), ...i32C(1), ...i32Add(), ...lTee(8), ...lGet(6), ...i32LtS(), 0x0d, 0,
    0x0b,
    ...lGet(7), ...lGet(14), ...i32Store(0, 2),
    ...lGet(7), ...lGet(15), ...i32Store(4, 2),
    ...lGet(14), 0x0b,
  );
  void dotPlaneHsum;

  const codeEntries = [f0Body, f1Body, f2Body].map((b) => [...uleb(b.length), ...b]);
  const codePayload = vec(codeEntries);
  const wasm = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...sec(1, types),
    ...sec(2, imports),
    ...sec(3, funcs),
    ...sec(7, exports),
    ...sec(10, codePayload),
  ]);
  const fpCount = countFpOpcodes(codePayload);
  return { wasm, fpCount };
}

// -----------------------------------------------------------------------------
// Deterministic PRNG & data builder
// -----------------------------------------------------------------------------
function xorshift32(s) {
  let x = s >>> 0;
  return () => {
    x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
    return x >>> 0;
  };
}
function popcnt8(x) {
  x -= (x >> 1) & 0x55;
  x = (x & 0x33) + ((x >> 2) & 0x33);
  return (x + (x >> 4)) & 0x0f;
}

// Shared memory layout (fixed offsets, 64B aligned)
const OFF_SYNC = 0; // 128 B: [0]=gen, [1]=cmd, [2]=B, [3]=M, [4]=max_abs, [5..21]=done_flags
const OFF_DONE = 64; // per-worker done flags (up to 32 workers x 4B)
const OFF_W_BEST = 256; // 32 workers x 8B (logit, tok)
const OFF_W_HSZ = 512; // 32 workers x 4B (heap size)
const OFF_Z_I8 = 1024; // 512 B (INT4/INT5 activations)
const OFF_AP = 2048; // 192 B (3 x 64 B)
const OFF_AN = 2304; // 192 B (3 x 64 B)
const OFF_CENT = 4096; // up to 128 * 16 * 4 = 8192 B
const OFF_TF = 16384; // up to 128 * 16 * 4 = 8192 B
const OFF_TI8 = 24576; // 2048 B (+4096 scratch at 28672)
const OFF_BIAS = 32768; // 32768 * 2 = 65536 B
const OFF_CANDS = 98304; // global merged top-M toks (i32[512] = 2048 B)
const OFF_HEAPS = 102400; // 32 workers x 2112 B (1024 scores + 1024 toks + 32 scratch + 32 pad) = 67584 B
const OFF_CODES = 196608; // max 2,097,152 B (B=128)
const OFF_W2P = 2359296; // 32768 * 258 = 8,454,144 B
const OFF_SCORES_DBG = 10878976; // 32768 * 2 = 65536 B (parity check only)
const TOTAL_BYTES = 11 * 1024 * 1024; // 11 MiB -> 176 pages
const MEM_PAGES = TOTAL_BYTES / 65536;

// -----------------------------------------------------------------------------
// Worker Thread
// -----------------------------------------------------------------------------
if (!isMainThread) {
  const { sab, wasmBytes, wid, numWorkers, initGen } = workerData;
  const mem = new WebAssembly.Memory({ initial: MEM_PAGES, maximum: MEM_PAGES, shared: true });
  // Note: workers share the EXACT same SharedArrayBuffer via WebAssembly.Memory passed directly!
  void mem;
  const sharedMem = workerData.sharedMem;
  const mod = new WebAssembly.Module(wasmBytes);
  const inst = new WebAssembly.Instance(mod, { env: { mem: sharedMem } });
  const { pq_lut_build_i8, pq_scan_tiles_topm, stage2_2p_int4_eval } = inst.exports;
  const ctrl = new Int32Array(sab, OFF_SYNC, 32);
  const done = new Int32Array(sab, OFF_DONE, 32);
  const wBest = new Int32Array(sab, OFF_W_BEST, 64);
  const wHsz = new Int32Array(sab, OFF_W_HSZ, 32);
  let lastGen = initGen;

  while (true) {
    let g = Atomics.load(ctrl, 0);
    while (g === lastGen) {
      g = Atomics.load(ctrl, 0);
    }
    lastGen = g;
    const cmd = Atomics.load(ctrl, 1);
    if (cmd === 0) break; // shutdown
    if (cmd === 1) {
      // barrier ping
      Atomics.store(done, wid, g);
      continue;
    }
    if (cmd === 2) {
      // Stage-1 scan + local exact top-M heap
      const B = Atomics.load(ctrl, 2);
      const M = Atomics.load(ctrl, 3);
      const dumpPtr = Atomics.load(ctrl, 5);
      const bPairs = B >>> 1;
      const tStart = Math.floor((wid * TILES) / numWorkers);
      const tEnd = Math.floor(((wid + 1) * TILES) / numWorkers);
      const hScores = OFF_HEAPS + wid * 2112;
      const hToks = hScores + 1024;
      const hsz = pq_scan_tiles_topm(OFF_CODES, OFF_TI8, OFF_BIAS, tStart, tEnd, bPairs, hScores, hToks, M, dumpPtr);
      wHsz[wid] = hsz;
      Atomics.store(done, wid, g);
      continue;
    }
    if (cmd === 3) {
      // Stage-2 exact 2-plane refinement over assigned slice of global top-M
      const M = Atomics.load(ctrl, 3);
      const cStart = Math.floor((wid * M) / numWorkers);
      const cEnd = Math.floor(((wid + 1) * M) / numWorkers);
      const outPtr = OFF_W_BEST + wid * 8;
      if (cStart < cEnd) {
        stage2_2p_int4_eval(OFF_W2P, OFF_BIAS, OFF_AP, OFF_AN, OFF_CANDS, cStart, cEnd, outPtr);
      } else {
        wBest[wid * 2] = -2147483648;
        wBest[wid * 2 + 1] = 0;
      }
      Atomics.store(done, wid, g);
      continue;
    }
  }
  parentPort?.postMessage('exit');
  process.exit(0);
}

// -----------------------------------------------------------------------------
// Pure-integer scalar JS reference verifier
// -----------------------------------------------------------------------------
function jsRefStage1(codes, ti8, biasI16, B) {
  const bp = B >>> 1;
  const out = new Int16Array(VOCAB);
  for (let tile = 0; tile < TILES; tile++) {
    for (let lane = 0; lane < 16; lane++) {
      let acc = biasI16[tile * 16 + lane];
      for (let p = 0; p < bp; p++) {
        const byte = codes[tile * bp * 16 + p * 16 + lane];
        acc += ti8[(2 * p) * 16 + (byte & 0x0f)];
        acc += ti8[(2 * p + 1) * 16 + (byte >>> 4)];
      }
      out[tile * 16 + lane] = acc;
    }
  }
  return out;
}
function jsRefStage2(w2p, biasI16, ap, an, cands, M) {
  let bestL = -2147483648, bestT = 0;
  for (let i = 0; i < M; i++) {
    const tok = cands[i];
    const base = tok * ROW_2P_BYTES;
    const dotPlane = (wpOff, wnOff) => {
      let sum = 0;
      for (let p = 0; p < 3; p++) {
        let pd = 0;
        for (let b = 0; b < 64; b++) {
          const wp = w2p[base + wpOff + b];
          const wn = w2p[base + wnOff + b];
          const abp = ap[p * 64 + b];
          const abn = an[p * 64 + b];
          pd += popcnt8(wp & abp) + popcnt8(wn & abn) - popcnt8(wp & abn) - popcnt8(wn & abp);
        }
        sum += pd << p;
      }
      return sum;
    };
    const d1 = dotPlane(0, 64);
    const d2 = dotPlane(128, 192);
    const lo = w2p[base + 256];
    const hi = w2p[base + 257];
    let sc = lo | (hi << 8);
    if (sc >= 32768) sc -= 65536;
    const logit = (((d1 * 2 + d2) * sc) >> 9) + biasI16[tok];
    if (logit > bestL || (logit === bestL && tok < bestT)) { bestL = logit; bestT = tok; }
  }
  return { bestL, bestT };
}

// -----------------------------------------------------------------------------
// Main thread benchmark driver
// -----------------------------------------------------------------------------
const { wasm: wasmBytes, fpCount } = buildPqSwizzleWasmModule(MEM_PAGES);
const valid = WebAssembly.validate(wasmBytes);
console.log(`=== CHECK 2: ALL-CORE WASM SIMD128 i8x16.swizzle + 2P STAGE-2 BENCH ===`);
console.log(`host=${os.hostname()} arch=${os.arch()} cpus=${MAX_CPUS} model=${os.cpus()[0]?.model}`);
console.log(`loadavg=${os.loadavg().map((x) => x.toFixed(2)).join(',')}`);
console.log(`wasm_bytes=${wasmBytes.length} valid=${valid} fp_opcodes=${fpCount} steps=${STEPS}`);
if (!valid || fpCount !== 0) {
  console.error(`FATAL: WASM validation failed (valid=${valid}, fp_opcodes=${fpCount})`);
  process.exit(1);
}

const sharedMem = new WebAssembly.Memory({ initial: MEM_PAGES, maximum: MEM_PAGES, shared: true });
const sab = sharedMem.buffer;
const u8 = new Uint8Array(sab);
const i8 = new Int8Array(sab);
const i16 = new Int16Array(sab);
const i32 = new Int32Array(sab);
const ctrl = new Int32Array(sab, OFF_SYNC, 32);
const done = new Int32Array(sab, OFF_DONE, 32);
const wBest = new Int32Array(sab, OFF_W_BEST, 64);
const wHsz = new Int32Array(sab, OFF_W_HSZ, 32);

const mainMod = new WebAssembly.Module(wasmBytes);
const mainInst = new WebAssembly.Instance(mainMod, { env: { mem: sharedMem } });
const { pq_lut_build_i8, pq_scan_tiles_topm, stage2_2p_int4_eval } = mainInst.exports;

// Populate synthetic realistic weights (zero bias/sparsity cheats!)
function populateData(B) {
  const rng = xorshift32(0x1337c0de ^ B);
  const bp = B >>> 1;
  const sub = RO_DIM / B;
  // Bias in [-4000, +4000] so B*127 + bias strictly fits i16 [-32768, 32767]
  for (let v = 0; v < VOCAB; v++) i16[(OFF_BIAS >>> 1) + v] = ((rng() % 8001) - 4000);
  for (let i = 0; i < TILES * bp * 16; i++) u8[OFF_CODES + i] = rng() & 0xff;
  for (let i = 0; i < B * 16 * sub; i++) i8[OFF_CENT + i] = ((rng() % 255) - 127);
  // 2-plane weights (non-overlapping pos/neg bits)
  for (let v = 0; v < VOCAB; v++) {
    const base = OFF_W2P + v * ROW_2P_BYTES;
    for (let b = 0; b < 64; b++) {
      const r1 = rng(), r2 = rng();
      u8[base + b] = r1 & 0x55;
      u8[base + 64 + b] = (r1 >>> 8) & 0xaa;
      u8[base + 128 + b] = r2 & 0x55;
      u8[base + 192 + b] = (r2 >>> 8) & 0xaa;
    }
    const sc = ((rng() % 2001) + 256);
    u8[base + 256] = sc & 0xff;
    u8[base + 257] = (sc >>> 8) & 0xff;
  }
  // INT4 activations {-7..+7} + encoded 3-plane bit-planes
  const z = new Int8Array(RO_DIM);
  for (let d = 0; d < RO_DIM; d++) {
    const val = (rng() % 15) - 7;
    z[d] = val;
    i8[OFF_Z_I8 + d] = val;
  }
  u8.fill(0, OFF_AP, OFF_AP + 192);
  u8.fill(0, OFF_AN, OFF_AN + 192);
  for (let d = 0; d < RO_DIM; d++) {
    const v = z[d];
    const mag = v < 0 ? -v : v;
    const byteIdx = d >>> 3;
    const bit = 1 << (d & 7);
    for (let p = 0; p < 3; p++) {
      if ((mag >> p) & 1) {
        if (v > 0) u8[OFF_AP + p * 64 + byteIdx] |= bit;
        else if (v < 0) u8[OFF_AN + p * 64 + byteIdx] |= bit;
      }
    }
  }
}

function mergeWorkerHeaps(W, M) {
  // Collect all W*hsz candidates and select exact global top-M (tie-break: smaller tok wins)
  let total = 0;
  for (let w = 0; w < W; w++) total += wHsz[w];
  // Simple fast extraction: copy into reusable typed arrays and partial-select
  const scArr = mergeScBuf;
  const tkArr = mergeTkBuf;
  let n = 0;
  for (let w = 0; w < W; w++) {
    const hsz = wHsz[w];
    const hsOff = (OFF_HEAPS + w * 2112) >>> 2;
    const htOff = hsOff + 256;
    for (let i = 0; i < hsz; i++) { scArr[n] = i32[hsOff + i]; tkArr[n] = i32[htOff + i]; n++; }
  }
  // Exact insertion-free top-M via min-heap or quick sort when n <= 4096 (for W<=16, M<=256)
  // For max speed in JS: use a tiny binary min-heap of size M directly on i32!
  let hs = 0;
  for (let i = 0; i < n; i++) {
    const sc = scArr[i], tk = tkArr[i];
    if (hs < M) {
      gHeapS[hs] = sc; gHeapT[hs] = tk;
      let c = hs++;
      while (c > 0) {
        const p = (c - 1) >>> 1;
        if (gHeapS[c] < gHeapS[p] || (gHeapS[c] === gHeapS[p] && gHeapT[c] > gHeapT[p])) {
          const ts = gHeapS[c]; gHeapS[c] = gHeapS[p]; gHeapS[p] = ts;
          const tt = gHeapT[c]; gHeapT[c] = gHeapT[p]; gHeapT[p] = tt;
          c = p;
        } else break;
      }
    } else if (sc > gHeapS[0] || (sc === gHeapS[0] && tk < gHeapT[0])) {
      gHeapS[0] = sc; gHeapT[0] = tk;
      let c = 0;
      while (true) {
        const l = (c << 1) + 1;
        if (l >= M) break;
        let sm = l;
        const r = l + 1;
        if (r < M && (gHeapS[r] < gHeapS[l] || (gHeapS[r] === gHeapS[l] && gHeapT[r] > gHeapT[l]))) sm = r;
        if (gHeapS[sm] < gHeapS[c] || (gHeapS[sm] === gHeapS[c] && gHeapT[sm] > gHeapT[c])) {
          const ts = gHeapS[c]; gHeapS[c] = gHeapS[sm]; gHeapS[sm] = ts;
          const tt = gHeapT[c]; gHeapT[c] = gHeapT[sm]; gHeapT[sm] = tt;
          c = sm;
        } else break;
      }
    }
  }
  const cOff = OFF_CANDS >>> 2;
  for (let i = 0; i < hs; i++) i32[cOff + i] = gHeapT[i];
  return hs;
}
const mergeScBuf = new Int32Array(32 * 256);
const mergeTkBuf = new Int32Array(32 * 256);
const gHeapS = new Int32Array(256);
const gHeapT = new Int32Array(256);

async function spawnPool(W) {
  const workers = [];
  const initGen = Atomics.load(ctrl, 0);
  Atomics.store(ctrl, 1, 99);
  for (let wid = 0; wid < W; wid++) {
    const w = new Worker(new URL(import.meta.url), {
      workerData: { sab, sharedMem, wasmBytes, wid, numWorkers: W, initGen },
    });
    workers.push(w);
  }
  // Wait briefly for all workers to spin up
  await new Promise((r) => setTimeout(r, 40));
  return workers;
}
function runCmd(workers, gen, cmd) {
  const W = workers.length;
  Atomics.store(ctrl, 1, cmd);
  Atomics.store(ctrl, 0, gen);
  for (let wid = 0; wid < W; wid++) {
    while (Atomics.load(done, wid) !== gen) {}
  }
}
async function closePool(workers) {
  const gen = Atomics.load(ctrl, 0) + 1;
  Atomics.store(ctrl, 1, 0);
  Atomics.store(ctrl, 0, gen);
  await Promise.all(workers.map((w) => new Promise((r) => w.once('exit', r))));
}

const MATRIX = [
  { B: 128, M: 64 },
  { B: 128, M: 128 },
  { B: 128, M: 256 },
  { B: 64, M: 128 },
];

for (const cfg of MATRIX) {
  const { B, M } = cfg;
  const sub = RO_DIM / B;
  const codeKiB = (VOCAB * B * 4) / 8 / 1024;
  const s2KiB = (M * ROW_2P_BYTES) / 1024;
  populateData(B);

  // Build LUT once for exactness check
  const maxAbs = pq_lut_build_i8(OFF_Z_I8, OFF_CENT, OFF_TF, OFF_TI8, B, sub, 1, 0);
  pq_lut_build_i8(OFF_Z_I8, OFF_CENT, OFF_TF, OFF_TI8, B, sub, maxAbs, 1);

  // JS reference Stage-1 scores & exact top-M
  const codesView = u8.subarray(OFF_CODES, OFF_CODES + TILES * (B >>> 1) * 16);
  const ti8View = i8.subarray(OFF_TI8, OFF_TI8 + B * 16);
  const biasView = i16.subarray(OFF_BIAS >>> 1, (OFF_BIAS >>> 1) + VOCAB);
  const refS1 = jsRefStage1(codesView, ti8View, biasView, B);

  // Compute exact ref top-M set
  const refOrder = Int32Array.from({ length: VOCAB }, (_, i) => i);
  refOrder.sort((a, b) => (refS1[b] - refS1[a]) || (a - b));
  const refTopM = Array.from(refOrder.subarray(0, M));
  const refTopMSet = new Set(refTopM);
  const refS2 = jsRefStage2(
    u8.subarray(OFF_W2P, OFF_W2P + VOCAB * ROW_2P_BYTES),
    biasView,
    u8.subarray(OFF_AP, OFF_AP + 192),
    u8.subarray(OFF_AN, OFF_AN + 192),
    refTopM,
    M
  );

  // Verify single-thread WASM exact Stage-1 array + top-M + Stage-2
  pq_scan_tiles_topm(OFF_CODES, OFF_TI8, OFF_BIAS, 0, TILES, B >>> 1, OFF_HEAPS, OFF_HEAPS + 1024, M, OFF_SCORES_DBG);
  const wasmS1 = i16.subarray(OFF_SCORES_DBG >>> 1, (OFF_SCORES_DBG >>> 1) + VOCAB);
  for (let v = 0; v < VOCAB; v++) {
    if (wasmS1[v] !== refS1[v]) {
      console.error(`FATAL S1 MISMATCH B=${B} v=${v} wasm=${wasmS1[v]} ref=${refS1[v]}`);
      process.exit(2);
    }
  }
  wHsz[0] = M;
  mergeWorkerHeaps(1, M);
  const wasmTopM = Array.from(i32.subarray(OFF_CANDS >>> 2, (OFF_CANDS >>> 2) + M));
  if (wasmTopM.some((t) => !refTopMSet.has(t))) {
    console.error(`FATAL TOP-M MISMATCH B=${B} M=${M} W=1`);
    process.exit(3);
  }
  stage2_2p_int4_eval(OFF_W2P, OFF_BIAS, OFF_AP, OFF_AN, OFF_CANDS, 0, M, OFF_W_BEST);
  if (wBest[0] !== refS2.bestL || wBest[1] !== refS2.bestT) {
    console.error(`FATAL S2 MISMATCH B=${B} M=${M} W=1 got=(${wBest[0]},${wBest[1]}) ref=(${refS2.bestL},${refS2.bestT})`);
    process.exit(4);
  }

  console.log(`\n--- B=${B} K=16 (code=${codeKiB.toFixed(0)}KiB) M=${M} (s2=${s2KiB.toFixed(1)}KiB) [EXACT_S1+TOPM+S2_VERIFIED] ---`);

  for (const W of WORKERS_LIST) {
    const workers = await spawnPool(W);
    try {
      let gen = Atomics.load(ctrl, 0);
      // Barrier latency
      const tb0 = performance.now();
      for (let i = 0; i < 1000; i++) runCmd(workers, ++gen, 1);
      const barUs = ((performance.now() - tb0) * 1000) / 1000;

      // Restore clean LUT before each W's exact parity check (previous W's timed loop perturbed OFF_Z_I8/OFF_TI8)
      populateData(B);
      const maChk = pq_lut_build_i8(OFF_Z_I8, OFF_CENT, OFF_TF, OFF_TI8, B, sub, 1, 0);
      pq_lut_build_i8(OFF_Z_I8, OFF_CENT, OFF_TF, OFF_TI8, B, sub, maChk, 1);

      // Verify multi-core parity ONCE
      Atomics.store(ctrl, 2, B); Atomics.store(ctrl, 3, M); Atomics.store(ctrl, 5, 0);
      runCmd(workers, ++gen, 2);
      mergeWorkerHeaps(W, M);
      const mcTopM = Array.from(i32.subarray(OFF_CANDS >>> 2, (OFF_CANDS >>> 2) + M));
      if (mcTopM.some((t) => !refTopMSet.has(t))) {
        const bad = mcTopM.filter((t) => !refTopMSet.has(t));
        console.error(`FATAL TOP-M MISMATCH B=${B} M=${M} W=${W} hsz=${Array.from(wHsz.subarray(0, W))} bad_n=${bad.length} bad_sample=${bad.slice(0, 5).map((t) => `${t}:${refS1[t]}`)} ref_min=${refS1[refTopM[M - 1]]} ref_min_tok=${refTopM[M - 1]}`);
        process.exit(5);
      }
      runCmd(workers, ++gen, 3);
      let gL = -2147483648, gT = 0;
      for (let w = 0; w < W; w++) {
        const wl = wBest[w * 2], wt = wBest[w * 2 + 1];
        if (wl > gL || (wl === gL && wt < gT)) { gL = wl; gT = wt; }
      }
      if (gL !== refS2.bestL || gT !== refS2.bestT) {
        console.error(`FATAL S2 MISMATCH B=${B} M=${M} W=${W}`);
        process.exit(6);
      }

      // Warmup 16 steps
      for (let s = 0; s < 16; s++) {
        const ma = pq_lut_build_i8(OFF_Z_I8, OFF_CENT, OFF_TF, OFF_TI8, B, sub, 1, 0);
        pq_lut_build_i8(OFF_Z_I8, OFF_CENT, OFF_TF, OFF_TI8, B, sub, ma, 1);
        runCmd(workers, ++gen, 2);
        mergeWorkerHeaps(W, M);
        runCmd(workers, ++gen, 3);
      }

      // Timed decode loop (STEPS tokens, full LUT build + Stage-1 + merge + Stage-2!)
      let lutNs = 0, s1Ns = 0, mgNs = 0, s2Ns = 0;
      const tTot0 = performance.now();
      for (let s = 0; s < STEPS; s++) {
        // Perturb 1 input lane per token so CPU cannot speculate constants
        i8[OFF_Z_I8 + (s & 511)] = ((s % 15) - 7);
        const t0 = performance.now();
        const ma = pq_lut_build_i8(OFF_Z_I8, OFF_CENT, OFF_TF, OFF_TI8, B, sub, 1, 0);
        pq_lut_build_i8(OFF_Z_I8, OFF_CENT, OFF_TF, OFF_TI8, B, sub, ma, 1);
        const t1 = performance.now();
        runCmd(workers, ++gen, 2);
        const t2 = performance.now();
        mergeWorkerHeaps(W, M);
        const t3 = performance.now();
        runCmd(workers, ++gen, 3);
        const t4 = performance.now();
        lutNs += (t1 - t0) * 1000;
        s1Ns += (t2 - t1) * 1000;
        mgNs += (t3 - t2) * 1000;
        s2Ns += (t4 - t3) * 1000;
      }
      const wallMs = performance.now() - tTot0;
      const totUs = (wallMs * 1000) / STEPS;
      const tps = 1e6 / totUs;
      console.log(
        `B=${String(B).padStart(3)} M=${String(M).padStart(3)} W=${String(W).padStart(2)} exact=true | ` +
        `lut_us=${(lutNs / STEPS).toFixed(1)} s1_us=${(s1Ns / STEPS).toFixed(1)} ` +
        `merge_us=${(mgNs / STEPS).toFixed(1)} s2_us=${(s2Ns / STEPS).toFixed(1)} ` +
        `bar_us=${barUs.toFixed(2)} | total_us=${totUs.toFixed(1)} readout_tok_s=${tps.toFixed(0)}`
      );
    } finally {
      await closePool(workers);
    }
  }
}
console.log(`END_LOADAVG=${os.loadavg().map((x) => x.toFixed(2)).join(',')}`);
