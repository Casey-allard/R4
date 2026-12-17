import assert from 'node:assert/strict';
import { test } from 'node:test';
import { MEM_MODE_ROTOR, MEM_MODE_ROTOR_FIXED, rotateKeys, rotorAdvance, rotorDq } from './uorlRotor.ts';

test('key rotor gives the numbers of the Rust golden_vector test', () => {
  const d = 64;
  const w = Int16Array.from({ length: 4 * d }, (_, i) => ((i * 7919) % 401) - 200);
  const q = new Int32Array([1 << 30, 0, 0, 0]);
  let k = new Int32Array(8);
  for (let t = 0; t < 50; t++) {
    const x = Int32Array.from({ length: d }, (_, i) => ((i * 613 + t * 977) % 1201) - 600);
    rotorAdvance(q, rotorDq(MEM_MODE_ROTOR, x, w, d));
    k = Int32Array.from({ length: 8 }, (_, i) => ((i * 3571 + t * 89) % 8191) - 4095);
    rotateKeys(q, k, 8);
  }
  assert.deepEqual([...q], [311149760, -738361857, 625618678, 345731643]);
  assert.deepEqual([...k], [2274, 2806, 3081, -804, 2121, 3093, -868, 578]);
  rotorAdvance(q, rotorDq(MEM_MODE_ROTOR_FIXED, [], [30273, 12539, 0, 0], 8));
  assert.deepEqual([...q], [570016011, -563093379, 710300965, 80010242]);
});

test('a zero rotor leaves keys exactly as they are', () => {
  const q = new Int32Array([1 << 30, 0, 0, 0]);
  const k = Int32Array.from([5, -4096, 4096, 1]);
  for (let t = 0; t < 100; t++) rotorAdvance(q, rotorDq(MEM_MODE_ROTOR, new Int32Array(64).fill(t * 20), new Int16Array(256), 64));
  rotateKeys(q, k, 4);
  assert.deepEqual([...q], [1 << 30, 0, 0, 0]);
  assert.deepEqual([...k], [5, -4096, 4096, 1]);
});
