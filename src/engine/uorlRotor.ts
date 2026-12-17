/**
 * Stage 2A key rotor of mem_mode 11 and 12, bit-identical to `uor_r4_core::rotor`: q_t = norm(q_{t-1} * dq_t) turns each
 * token's raw memory keys (4 quaternions per head) before their QK-Norm. Every rounding is half away from zero.
 */
export const MEM_MODE_ROTOR = 11;
export const MEM_MODE_ROTOR_FIXED = 12;

const ONE_Q30 = 1n << 30n;
const R_MAX = 1n << 30n;

const clamp = (v: bigint, m: bigint): bigint => (v < -m ? -m : v > m ? m : v);

/** `a / b` for `b > 0`, rounded half away from zero (BigInt division truncates). */
function divHalfAway(a: bigint, b: bigint): bigint {
  return (a + (a >= 0n ? b / 2n : -(b / 2n))) / b;
}

function isqrt(n: bigint): bigint {
  if (n < 2n) return n;
  let x = 1n << BigInt((n.toString(2).length + 1) >> 1);
  for (;;) {
    const next = (x + n / x) >> 1n;
    if (next >= x) return x;
    x = next;
  }
}

function unitQ30(v: bigint[]): Int32Array {
  const n = isqrt(v.reduce((s, x) => s + x * x, 0n));
  if (n === 0n) return new Int32Array([1 << 30, 0, 0, 0]);
  return Int32Array.from(v, (x) => Number(clamp(divHalfAway(x << 30n, n), ONE_Q30)));
}

function mulWide(p: ArrayLike<number>, q: ArrayLike<number>): bigint[] {
  const [a1, b1, c1, d1] = [BigInt(p[0]), BigInt(p[1]), BigInt(p[2]), BigInt(p[3])];
  const [a2, b2, c2, d2] = [BigInt(q[0]), BigInt(q[1]), BigInt(q[2]), BigInt(q[3])];
  return [
    a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
    a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
    a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
    a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2,
  ];
}

/** This token's turn dq_t (Q30): r = 1 + W x for mode 11, r = wRotor[0..4] for mode 12, divided by its length. */
export function rotorDq(memMode: number, normed: ArrayLike<number>, wRotor: ArrayLike<number>, d: number): Int32Array {
  const r: bigint[] = [];
  for (let c = 0; c < 4; c++) {
    if (memMode === MEM_MODE_ROTOR_FIXED) {
      r.push(BigInt(wRotor[c]) << 15n);
      continue;
    }
    // |normed * w| <= 2^11 * 2^15 and d <= 2^12, so the sum is exact in a double.
    let acc = c === 0 ? 1 << 22 : 0;
    for (let i = 0; i < d; i++) acc += normed[i] * wRotor[c * d + i];
    r.push(clamp(BigInt(acc), R_MAX));
  }
  return unitQ30(r);
}

/** q <- norm(q * dq), in place. */
export function rotorAdvance(q: Int32Array, dq: Int32Array): void {
  q.set(unitQ30(mulWide(q, dq).map((x) => clamp(divHalfAway(x, ONE_Q30), ONE_Q30))));
}

/** k' = q * k on the first `n` raw keys, 4 at a time, in place. */
export function rotateKeys(q: Int32Array, k: Int32Array, n: number): void {
  for (let i = 0; i + 4 <= n; i += 4) {
    const r = mulWide(q, k.subarray(i, i + 4));
    for (let j = 0; j < 4; j++) k[i + j] = Number(divHalfAway(r[j], ONE_Q30));
  }
}
