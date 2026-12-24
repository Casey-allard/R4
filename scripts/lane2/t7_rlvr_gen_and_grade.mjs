// Pure Node ESM interactive chat probe + compiler-verified training rollout builder (Law 8)
// Drives uor_tg1_uorlh_v2 --eval-stdio with custom --readout and --ckpt.
// Spawns python3/rustc/node strictly as target-language code test graders.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import { spawn, spawnSync } from 'node:child_process';

const args = process.argv.slice(2);
function getArg(k, d) { const i = args.indexOf(k); return (i >= 0 && i + 1 < args.length) ? args[i + 1] : d; }
const bin = getArg('--bin', '/mnt/nvme2tb/claude/uor-native/runs/tg1-uorlh-v2/uor_tg1_uorlh_v2');
const ckpt = getArg('--ckpt', '');
const readout = getArg('--readout', '/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0a3_best_pq_b128_k16.bin');
const tokPath = getArg('--tok', '/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/tokenizer32k.json');
const outJsonl = getArg('--out', '');
const mode = getArg('--mode', 'chat'); // chat | rlvr

function buildByteMaps() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  const dec = new Map(), enc = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCodePoint(cs[i]);
    dec.set(ch, bs[i]); enc.set(bs[i], ch);
  }
  return { dec, enc };
}
const { dec: bpeCharToByte, enc: byteToBpeChar } = buildByteMaps();
const tokJson = JSON.parse(fs.readFileSync(tokPath, 'utf8'));
const pieces = new Array(32768).fill('');
const pieceToId = new Map();
for (const [piece, id] of Object.entries(tokJson.model.vocab)) {
  if (id >= 0 && id < 32764) { pieces[id] = piece; if (!pieceToId.has(piece)) pieceToId.set(piece, id); }
}
const mergeRanks = new Map();
if (Array.isArray(tokJson.model.merges)) {
  for (let i = 0; i < tokJson.model.merges.length; i++) {
    const m = tokJson.model.merges[i];
    mergeRanks.set(Array.isArray(m) ? `${m[0]} ${m[1]}` : m, i);
  }
}
const BOS = 32764, EOS = 32765, UNK = 32766;
const td = new TextDecoder('utf-8', { fatal: false });
const te = new TextEncoder();

function decodeIds(ids) {
  const bytes = [];
  for (const id of ids) {
    if (id === BOS || id === EOS || id >= 32764) continue;
    for (const ch of (pieces[id] || '')) {
      const b = bpeCharToByte.get(ch);
      if (b !== undefined) bytes.push(b);
      else for (const ub of te.encode(ch)) bytes.push(ub);
    }
  }
  return td.decode(new Uint8Array(bytes));
}
function encodeText(text) {
  const parts = text.match(/ ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+/gu) || [text];
  const ids = [];
  for (const part of parts) {
    let bpe = '';
    for (const b of te.encode(part)) bpe += byteToBpeChar.get(b) || '';
    if (pieceToId.has(bpe)) { ids.push(pieceToId.get(bpe)); continue; }
    let syms = Array.from(bpe);
    while (syms.length > 1) {
      let br = Infinity, bi = -1;
      for (let i = 0; i < syms.length - 1; i++) {
        const r = mergeRanks.get(`${syms[i]} ${syms[i + 1]}`);
        if (r !== undefined && r < br) { br = r; bi = i; }
      }
      if (bi < 0) break;
      syms.splice(bi, 2, syms[bi] + syms[bi + 1]);
    }
    for (const s of syms) ids.push(pieceToId.has(s) ? pieceToId.get(s) : UNK);
  }
  return ids;
}

const CHAT_PROMPTS = [
  'User: Write a Python function to reverse a string.\nAssistant:\n',
  'User: What is the difference between a stack and a queue?\nAssistant:\n',
  'User: Write a JavaScript function that returns the sum of an array of numbers.\nAssistant:\n',
  'User: Write a Rust function that adds two i64 numbers.\nAssistant:\n',
  'User: Explain recursion in two sentences.\nAssistant:\n',
  'def add(a, b):\n',
  'def is_palindrome(s):\n',
  'pub fn add(a: i64, b: i64) -> i64 {\n',
  'exports.add = (a, b) =>',
  'The capital of Japan is'
];

// Strictly disjoint TRAINING tasks (ZERO overlap with heldout_tasks_p5_32k.jsonl!)
const TRAIN_TASKS = [
  { id: 'py_add', lang: 'python', prompt: 'def add(a, b):\n', ref: '    return a + b\n', test: 'assert add(2,3)==5 and add(-1,4)==3' },
  { id: 'py_mul', lang: 'python', prompt: 'def multiply(a, b):\n', ref: '    return a * b\n', test: 'assert multiply(3,4)==12 and multiply(-2,5)==-10' },
  { id: 'py_abs', lang: 'python', prompt: 'def abs_val(x):\n', ref: '    return -x if x < 0 else x\n', test: 'assert abs_val(-7)==7 and abs_val(3)==3 and abs_val(0)==0' },
  { id: 'py_is_odd', lang: 'python', prompt: 'def is_odd(n):\n', ref: '    return n % 2 != 0\n', test: 'assert is_odd(3) is True and is_odd(4) is False' },
  { id: 'py_sum_list', lang: 'python', prompt: 'def sum_list(xs):\n', ref: '    return sum(xs)\n', test: 'assert sum_list([1,2,3,4])==10 and sum_list([])==0' },
  { id: 'py_rev_str', lang: 'python', prompt: 'def reverse_str(s):\n', ref: '    return s[::-1]\n', test: 'assert reverse_str("abc")=="cba" and reverse_str("")==""' },
  { id: 'py_count_char', lang: 'python', prompt: 'def count_char(s, ch):\n', ref: '    return s.count(ch)\n', test: 'assert count_char("banana","a")==3 and count_char("abc","z")==0' },
  { id: 'py_clamp', lang: 'python', prompt: 'def clamp(x, lo, hi):\n', ref: '    return max(lo, min(hi, x))\n', test: 'assert clamp(5,0,10)==5 and clamp(-3,0,10)==0 and clamp(15,0,10)==10' },
  { id: 'py_sq_list', lang: 'python', prompt: 'def square_list(xs):\n', ref: '    return [x * x for x in xs]\n', test: 'assert square_list([1,2,3])==[1,4,9]' },
  { id: 'py_max_list', lang: 'python', prompt: 'def max_in_list(xs):\n', ref: '    return max(xs)\n', test: 'assert max_in_list([3,9,1,4])==9 and max_in_list([-5,-2])==-2' },
  { id: 'py_min_list', lang: 'python', prompt: 'def min_in_list(xs):\n', ref: '    return min(xs)\n', test: 'assert min_in_list([3,9,1,4])==1 and min_in_list([-5,-2])==-5' },
  { id: 'py_is_pal', lang: 'python', prompt: 'def is_palindrome(s):\n', ref: '    return s == s[::-1]\n', test: 'assert is_palindrome("racecar") and not is_palindrome("abc")' },
  { id: 'py_fact', lang: 'python', prompt: 'def factorial(n):\n', ref: '    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r\n', test: 'assert factorial(0)==1 and factorial(5)==120' },
  { id: 'py_unique', lang: 'python', prompt: 'def unique_sorted(xs):\n', ref: '    return sorted(set(xs))\n', test: 'assert unique_sorted([3,1,2,3,1])==[1,2,3]' },
  { id: 'py_avg', lang: 'python', prompt: 'def mean_val(xs):\n', ref: '    return sum(xs) / len(xs)\n', test: 'assert mean_val([2,4,6])==4.0' },
  { id: 'py_pos_only', lang: 'python', prompt: 'def positives(xs):\n', ref: '    return [x for x in xs if x > 0]\n', test: 'assert positives([-1,0,2,5,-3])==[2,5]' },
  { id: 'py_gcd', lang: 'python', prompt: 'def gcd_val(a, b):\n', ref: '    a, b = abs(a), abs(b)\n    while b:\n        a, b = b, a % b\n    return a\n', test: 'assert gcd_val(12,18)==6 and gcd_val(7,5)==1' },
  { id: 'py_fib', lang: 'python', prompt: 'def fib_n(n):\n', ref: '    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n', test: 'assert fib_n(0)==0 and fib_n(1)==1 and fib_n(7)==13' },
  { id: 'py_vowels', lang: 'python', prompt: 'def count_vowels(s):\n', ref: '    return sum(1 for c in s.lower() if c in "aeiou")\n', test: 'assert count_vowels("Hello World")==3' },
  { id: 'py_flatten', lang: 'python', prompt: 'def flatten_once(xss):\n', ref: '    return [x for xs in xss for x in xs]\n', test: 'assert flatten_once([[1,2],[3],[4,5]])==[1,2,3,4,5]' },
  { id: 'rs_add', lang: 'rustc', prompt: 'pub fn add_two(a: i64, b: i64) -> i64 {\n', ref: '    a + b\n}\n', test: 'assert_eq!(add_two(2, 3), 5); assert_eq!(add_two(-4, 1), -3);' },
  { id: 'rs_mul', lang: 'rustc', prompt: 'pub fn mul_two(a: i64, b: i64) -> i64 {\n', ref: '    a * b\n}\n', test: 'assert_eq!(mul_two(3, 4), 12); assert_eq!(mul_two(-2, 5), -10);' },
  { id: 'rs_abs', lang: 'rustc', prompt: 'pub fn abs_i64(x: i64) -> i64 {\n', ref: '    if x < 0 { -x } else { x }\n}\n', test: 'assert_eq!(abs_i64(-7), 7); assert_eq!(abs_i64(4), 4);' },
  { id: 'rs_min2', lang: 'rustc', prompt: 'pub fn min2(a: i64, b: i64) -> i64 {\n', ref: '    if a < b { a } else { b }\n}\n', test: 'assert_eq!(min2(3, 9), 3); assert_eq!(min2(-1, -5), -5);' },
  { id: 'rs_is_even', lang: 'rustc', prompt: 'pub fn is_even(x: i64) -> bool {\n', ref: '    x % 2 == 0\n}\n', test: 'assert!(is_even(4)); assert!(!is_even(5));' },
  { id: 'rs_is_pos', lang: 'rustc', prompt: 'pub fn is_pos(x: i64) -> bool {\n', ref: '    x > 0\n}\n', test: 'assert!(is_pos(3)); assert!(!is_pos(0)); assert!(!is_pos(-1));' },
  { id: 'rs_cube', lang: 'rustc', prompt: 'pub fn cube(x: i64) -> i64 {\n', ref: '    x * x * x\n}\n', test: 'assert_eq!(cube(3), 27); assert_eq!(cube(-2), -8);' },
  { id: 'rs_sum_even', lang: 'rustc', prompt: 'pub fn sum_even(xs: &[i64]) -> i64 {\n', ref: '    xs.iter().copied().filter(|x| x % 2 == 0).sum()\n}\n', test: 'assert_eq!(sum_even(&[1,2,3,4,6]), 12);' },
  { id: 'rs_count_neg', lang: 'rustc', prompt: 'pub fn count_neg(xs: &[i64]) -> usize {\n', ref: '    xs.iter().filter(|&&x| x < 0).count()\n}\n', test: 'assert_eq!(count_neg(&[-1,2,-3,0]), 2);' },
  { id: 'rs_max_slice', lang: 'rustc', prompt: 'pub fn max_slice(xs: &[i64]) -> i64 {\n', ref: '    xs.iter().copied().max().unwrap_or(0)\n}\n', test: 'assert_eq!(max_slice(&[3,9,1,4]), 9);' },
  { id: 'js_add', lang: 'node', prompt: 'exports.add = (a, b) =>', ref: ' a + b;\n', test: 'const a=require("assert"); a.strictEqual(exports.add(2,3),5);' },
  { id: 'js_mul', lang: 'node', prompt: 'exports.mul = (a, b) =>', ref: ' a * b;\n', test: 'const a=require("assert"); a.strictEqual(exports.mul(3,4),12);' },
  { id: 'js_abs', lang: 'node', prompt: 'exports.absVal = (x) =>', ref: ' x < 0 ? -x : x;\n', test: 'const a=require("assert"); a.strictEqual(exports.absVal(-7),7); a.strictEqual(exports.absVal(3),3);' },
  { id: 'js_min2', lang: 'node', prompt: 'exports.min2 = (a, b) =>', ref: ' a < b ? a : b;\n', test: 'const a=require("assert"); a.strictEqual(exports.min2(3,9),3);' },
  { id: 'js_is_even', lang: 'node', prompt: 'exports.isEven = (x) =>', ref: ' x % 2 === 0;\n', test: 'const a=require("assert"); a.strictEqual(exports.isEven(4),true); a.strictEqual(exports.isEven(5),false);' },
  { id: 'js_is_pos', lang: 'node', prompt: 'exports.isPos = (x) =>', ref: ' x > 0;\n', test: 'const a=require("assert"); a.strictEqual(exports.isPos(3),true); a.strictEqual(exports.isPos(0),false);' },
  { id: 'js_cube', lang: 'node', prompt: 'exports.cube = (x) =>', ref: ' x * x * x;\n', test: 'const a=require("assert"); a.strictEqual(exports.cube(3),27);' },
  { id: 'js_sum_even', lang: 'node', prompt: 'exports.sumEven = (xs) =>', ref: ' xs.filter(x => x % 2 === 0).reduce((a, b) => a + b, 0);\n', test: 'const a=require("assert"); a.strictEqual(exports.sumEven([1,2,3,4,6]),12);' },
  { id: 'js_count_neg', lang: 'node', prompt: 'exports.countNeg = (xs) =>', ref: ' xs.filter(x => x < 0).length;\n', test: 'const a=require("assert"); a.strictEqual(exports.countNeg([-1,2,-3,0]),2);' },
  { id: 'js_max_arr', lang: 'node', prompt: 'exports.maxArr = (xs) =>', ref: ' Math.max(...xs);\n', test: 'const a=require("assert"); a.strictEqual(exports.maxArr([3,9,1,4]),9);' },
  { id: 'js_rev', lang: 'node', prompt: 'exports.revStr = (s) =>', ref: ' s.split("").reverse().join("");\n', test: 'const a=require("assert"); a.strictEqual(exports.revStr("abc"),"cba");' },
  { id: 'js_avg', lang: 'node', prompt: 'exports.avg = (xs) =>', ref: ' xs.reduce((a, b) => a + b, 0) / xs.length;\n', test: 'const a=require("assert"); a.strictEqual(exports.avg([2,4,6]),4);' }
];

function gradeCode(task, full) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 't7g-'));
  try {
    if (task.lang === 'python') {
      const p = path.join(tmpDir, 't.py');
      fs.writeFileSync(p, full + '\n' + task.test + '\n');
      return spawnSync('python3', [p], { timeout: 3000 }).status === 0;
    }
    if (task.lang === 'node') {
      const p = path.join(tmpDir, 't.js');
      fs.writeFileSync(p, full + '\n' + task.test + '\n');
      return spawnSync('node', [p], { timeout: 3000 }).status === 0;
    }
    if (task.lang === 'rustc') {
      const src = path.join(tmpDir, 't.rs');
      const exe = path.join(tmpDir, 't');
      fs.writeFileSync(src, full + '\nfn main() {\n' + task.test + '\n}\n');
      if (spawnSync('rustc', ['--edition=2021', src, '-o', exe], { timeout: 8000 }).status !== 0) return false;
      return spawnSync(exe, [], { timeout: 3000 }).status === 0;
    }
    return false;
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

async function run() {
  if (mode === 'chat') {
    const proc = spawn(bin, ['--eval-stdio', '--ckpt', ckpt, '--readout', readout], { stdio: ['pipe', 'pipe', 'inherit'] });
    const rl = readline.createInterface({ input: proc.stdout });
    const it = rl[Symbol.asyncIterator]();
    console.log(`=== T7 CHAT/CODE PROBE ckpt=${ckpt} readout=${readout} ===`);
    for (let i = 0; i < CHAT_PROMPTS.length; i++) {
      const prompt = CHAT_PROMPTS[i];
      const pids = [BOS, ...encodeText(prompt)];
      proc.stdin.write(JSON.stringify({ id: `c${i}`, prompt_ids: pids, max_tokens: 72 }) + '\n');
      const line = (await it.next()).value;
      const resp = JSON.parse(line);
      const gen = decodeIds(resp.gen_ids || []);
      console.log(`\n[PROMPT ${i}] ${JSON.stringify(prompt)}\n  -> (${resp.tps.toFixed(1)} tok/s) ${JSON.stringify(gen)}`);
    }
    proc.stdin.end();
    await new Promise((r) => proc.once('close', r));
    return;
  }

  // RLVR mode: verify all reference solutions pass real compilers + collect student passing completions
  const rows = [];
  let refPass = 0;
  for (const t of TRAIN_TASKS) {
    const ok = gradeCode(t, t.prompt + t.ref);
    if (!ok) { console.error(`FATAL: ref failed for ${t.id}`); process.exit(2); }
    refPass++;
    const pIds = [BOS, ...encodeText(t.prompt)];
    const rIds = [...encodeText(t.ref), EOS];
    rows.push({ task_id: `${t.id}_ref`, lang: t.lang, tokens: [...pIds, ...rIds], prompt_len: pIds.length, passed: true, source: 'ref' });
  }
  console.log(`[RLVR-REFS] ${refPass}/${TRAIN_TASKS.length} passed real compilers`);

  if (ckpt) {
    const proc = spawn(bin, ['--eval-stdio', '--ckpt', ckpt, '--readout', readout], { stdio: ['pipe', 'pipe', 'inherit'] });
    const rl = readline.createInterface({ input: proc.stdout });
    const it = rl[Symbol.asyncIterator]();
    let stuPass = 0;
    for (const t of TRAIN_TASKS) {
      const pIds = [BOS, ...encodeText(t.prompt)];
      proc.stdin.write(JSON.stringify({ id: t.id, prompt_ids: pIds, max_tokens: 64 }) + '\n');
      const resp = JSON.parse((await it.next()).value);
      const genIds = resp.gen_ids || [];
      const genTxt = decodeIds(genIds);
      const ok = gradeCode(t, t.prompt + genTxt);
      if (ok) {
        stuPass++;
        rows.push({ task_id: `${t.id}_stu`, lang: t.lang, tokens: [...pIds, ...genIds], prompt_len: pIds.length, passed: true, source: 'student' });
      }
    }
    proc.stdin.end();
    await new Promise((r) => proc.once('close', r));
    console.log(`[RLVR-STUDENT] ${stuPass}/${TRAIN_TASKS.length} passed real compilers`);
  }
  if (outJsonl) {
    fs.writeFileSync(outJsonl, rows.map((r) => JSON.stringify(r)).join('\n') + '\n');
    console.log(`[RLVR-SAVED] ${rows.length} passing sequences -> ${outJsonl}`);
  }
  console.log('=== T7_RLVR_GEN_OK ===');
}
run().catch((e) => { console.error(e); process.exit(1); });
