// Transfer-Gate-0C (TG0-C): Live Greedy Prose + 30-Task Coding pass@1 Evaluator
// Pure Node ESM (Law 8: Zero Python tooling; python3 spawned ONLY as target code test grader).
// Drives `uor_tg0c_frozen_bank_heal --eval-stdio` over stdin/stdout JSON lines using the
// exact serving path (1P hot core + 2,048 full-rank r=512 native BW16/E8 experts + PQ B=128 K=16 M=128 + 2P Stage-2).

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import { spawn, spawnSync } from 'node:child_process';

const args = process.argv.slice(2);
let bin = '/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/uor_tg0c_frozen_bank_heal';
let ckpt = '/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0c_best.bin';
let bank = '/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin';
let readout = '/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0a3_best_pq_b128_k16.bin';
let tokPath = '/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/tokenizer32k.json';
let tasksPath = '/mnt/nvme2tb/claude/uor-native/runs/p6b2d-muse-rlvr/heldout_tasks_p5_32k.jsonl';
let label = 'tg0c';
let noExperts = false;
let selfTest = false;

for (let i = 0; i < args.length; i++) {
  if (args[i] === '--bin') bin = args[++i];
  else if (args[i] === '--ckpt') ckpt = args[++i];
  else if (args[i] === '--bank') bank = args[++i];
  else if (args[i] === '--readout') readout = args[++i];
  else if (args[i] === '--tok') tokPath = args[++i];
  else if (args[i] === '--tasks') tasksPath = args[++i];
  else if (args[i] === '--label') label = args[++i];
  else if (args[i] === '--no-experts') noExperts = true;
  else if (args[i] === '--self-test') selfTest = true;
}

// GPT-2 ByteLevel byte<->unicode map matching Qwen/HF tokenizers
function buildByteDecoder() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const dec = new Map();
  const enc = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCodePoint(cs[i]);
    dec.set(ch, bs[i]);
    enc.set(bs[i], ch);
  }
  return { dec, enc };
}

const { dec: bpeCharToByte, enc: byteToBpeChar } = buildByteDecoder();
const tokJson = JSON.parse(fs.readFileSync(tokPath, 'utf8'));
const vocabMap = tokJson.model.vocab;
const pieces = new Array(32768).fill('');
const pieceToId = new Map();
for (const [piece, id] of Object.entries(vocabMap)) {
  if (id >= 0 && id < 32764) {
    pieces[id] = piece;
    if (!pieceToId.has(piece)) pieceToId.set(piece, id);
  }
}
const mergeRanks = new Map();
if (Array.isArray(tokJson.model.merges)) {
  for (let i = 0; i < tokJson.model.merges.length; i++) {
    const m = tokJson.model.merges[i];
    const key = Array.isArray(m) ? `${m[0]} ${m[1]}` : m;
    mergeRanks.set(key, i);
  }
}
const BOS = 32764;
const EOS = 32765;
const UNK = 32766;
const td = new TextDecoder('utf-8', { fatal: false });
const te = new TextEncoder();

function decodeIds(ids) {
  const bytes = [];
  for (const id of ids) {
    if (id === BOS || id === EOS || id >= 32764) continue;
    const s = pieces[id] || '';
    for (const ch of s) {
      const b = bpeCharToByte.get(ch);
      if (b !== undefined) bytes.push(b);
      else for (const ub of te.encode(ch)) bytes.push(ub);
    }
  }
  return td.decode(new Uint8Array(bytes));
}

function encodeBpeWord(bpeStr) {
  if (pieceToId.has(bpeStr)) return [pieceToId.get(bpeStr)];
  let syms = Array.from(bpeStr);
  while (syms.length > 1) {
    let bestRank = Infinity;
    let bestIdx = -1;
    for (let i = 0; i < syms.length - 1; i++) {
      const r = mergeRanks.get(`${syms[i]} ${syms[i + 1]}`);
      if (r !== undefined && r < bestRank) {
        bestRank = r;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) break;
    syms.splice(bestIdx, 2, syms[bestIdx] + syms[bestIdx + 1]);
  }
  const out = [];
  for (const s of syms) {
    const id = pieceToId.get(s);
    if (id !== undefined) out.push(id);
    else out.push(UNK);
  }
  return out;
}

function encodeText(text) {
  // Split roughly on ByteLevel regex (words w/ optional leading space, numbers, punct, newlines)
  const parts = text.match(/ ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+/gu) || [text];
  const ids = [];
  for (const part of parts) {
    const raw = te.encode(part);
    let bpe = '';
    for (const b of raw) bpe += byteToBpeChar.get(b) || '';
    ids.push(...encodeBpeWord(bpe));
  }
  return ids;
}

function bigramStats(ids) {
  if (ids.length < 2) return { rep: 0, uniqBi: 1 };
  const s = new Set();
  let rep = 0;
  for (let i = 0; i < ids.length - 1; i++) {
    const k = ids[i] * 65536 + ids[i + 1];
    if (s.has(k)) rep++;
    s.add(k);
  }
  return { rep, uniqBi: s.size / (ids.length - 1) };
}

function extractCandidate(language, prompt, completion) {
  let clean = completion.replace(/^```[a-zA-Z0-9]*\n?/, '');
  const fenceIdx = clean.indexOf('```');
  if (fenceIdx >= 0) clean = clean.slice(0, fenceIdx);
  const full = prompt + '\n' + clean;
  if (language === 'python') {
    const lines = full.split('\n');
    const kept = [lines[0]];
    for (let i = 1; i < lines.length; i++) {
      const ln = lines[i];
      if (ln.trim() === '' || ln.startsWith(' ') || ln.startsWith('\t')) kept.push(ln);
      else break;
    }
    return kept.join('\n').trimEnd() + '\n';
  }
  if (language === 'rustc') {
    let depth = 0, started = false, endIdx = full.length;
    for (let i = 0; i < full.length; i++) {
      if (full[i] === '{') { depth++; started = true; }
      else if (full[i] === '}') { depth--; if (started && depth === 0) { endIdx = i + 1; break; } }
    }
    return full.slice(0, endIdx).trimEnd() + '\n';
  }
  const first = full.split('\n')[0];
  if (first.includes('=>') && !first.trimEnd().endsWith('{')) {
    const semi = clean.indexOf(';');
    if (semi >= 0) return prompt + ' ' + clean.slice(0, semi + 1).trim() + '\n';
    return prompt + ' ' + (clean.split('\n')[0] ?? '').trim() + '\n';
  }
  let depth = 0, started = false, endIdx = full.length;
  for (let i = 0; i < full.length; i++) {
    if (full[i] === '{') { depth++; started = true; }
    else if (full[i] === '}') { depth--; if (started && depth === 0) { endIdx = full[i + 1] === ';' ? i + 2 : i + 1; break; } }
  }
  return full.slice(0, endIdx).trimEnd() + '\n';
}

function gradeOne(language, code, testCode) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tg0c_eval_'));
  try {
    if (language === 'python') {
      const fp = path.join(dir, 't.py');
      fs.writeFileSync(fp, code + '\n' + testCode + '\n');
      const r = spawnSync('python3', [fp], { timeout: 5000, encoding: 'utf8' });
      return { ok: r.status === 0, err: (r.stderr || '').trim().slice(0, 140) };
    }
    if (language === 'rustc') {
      const fp = path.join(dir, 't.rs');
      const ob = path.join(dir, 'tbin');
      const wrappedTest = /\bfn\s+main\s*\(/.test(testCode)
        ? testCode
        : `fn main() {\n${testCode}\n}`;
      fs.writeFileSync(fp, code + '\n' + wrappedTest + '\n');
      const c = spawnSync('rustc', ['--edition=2021', '-O', fp, '-o', ob], { timeout: 15000, encoding: 'utf8' });
      if (c.status !== 0) return { ok: false, err: (c.stderr || '').trim().slice(0, 140) };
      const r = spawnSync(ob, [], { timeout: 5000, encoding: 'utf8' });
      return { ok: r.status === 0, err: (r.stderr || '').trim().slice(0, 140) };
    }
    const f = path.join(dir, 'sol.cjs');
    const t = path.join(dir, 'test.cjs');
    fs.writeFileSync(f, code, 'utf8');
    fs.writeFileSync(t, `const sol = require("./sol.cjs");\n${testCode}\n`, 'utf8');
    const r = spawnSync('node', [t], { cwd: dir, timeout: 5000, encoding: 'utf8' });
    return { ok: r.status === 0, err: (r.stderr || '').trim().slice(0, 140) };
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function runSelfTest() {
  const cases = [
    {
      name: 'rustc_planted_defect_rs_ho_max2',
      lang: 'rustc',
      code: 'pub fn max2(a: i64, b: i64) -> i64 { return 10; }',
      test: 'fn main(){ assert_eq!(max2(3,9),9); assert_eq!(max2(-1,-5),-1); }',
      expectOk: false,
    },
    {
      name: 'rustc_positive_rs_ho_max2',
      lang: 'rustc',
      code: 'pub fn max2(a: i64, b: i64) -> i64 { if a > b { a } else { b } }',
      test: 'fn main(){ assert_eq!(max2(3,9),9); assert_eq!(max2(-1,-5),-1); }',
      expectOk: true,
    },
    {
      name: 'python_planted_defect_second_max',
      lang: 'python',
      code: 'def second_max(xs):\n    return 10\n',
      test: 'assert second_max([3,1,4,4,2]) == 3 and second_max([5,1]) == 1',
      expectOk: false,
    },
    {
      name: 'python_positive_second_max',
      lang: 'python',
      code: 'def second_max(xs):\n    return sorted(set(xs))[-2]\n',
      test: 'assert second_max([3,1,4,4,2]) == 3 and second_max([5,1]) == 1',
      expectOk: true,
    },
    {
      name: 'node_planted_defect_sub',
      lang: 'node',
      code: 'exports.sub = (a, b) => 0;\n',
      test: 'if (sol.sub(10,3)!==7 || sol.sub(3,10)!==-7) process.exit(1);',
      expectOk: false,
    },
    {
      name: 'node_positive_sub',
      lang: 'node',
      code: 'exports.sub = (a, b) => a - b;\n',
      test: 'if (sol.sub(10,3)!==7 || sol.sub(3,10)!==-7) process.exit(1);',
      expectOk: true,
    },
  ];
  let passed = 0;
  for (const c of cases) {
    const r = gradeOne(c.lang, c.code, c.test);
    const ok = r.ok === c.expectOk;
    if (ok) passed++;
    console.log(`[${ok ? 'PASS' : 'FAIL'}] ${c.name} (got ok=${r.ok}, expected=${c.expectOk})${r.err ? ' | err=' + r.err.replace(/\n/g, ' ') : ''}`);
  }
  console.log(`[GRADER-SELFTEST] passed=${passed}/${cases.length}`);
  if (passed === cases.length) {
    console.log('=== TG0C_GRADER_SELFTEST_PASS ===');
    process.exit(0);
  }
  console.log('=== TG0C_GRADER_SELFTEST_FAIL ===');
  process.exit(1);
}

async function main() {
  if (selfTest) { runSelfTest(); return; }
  const procArgs = ['--eval-stdio', '--ckpt', ckpt, '--bank', bank, '--readout', readout];
  if (noExperts) procArgs.push('--no-experts');
  const proc = spawn(bin, procArgs, { stdio: ['pipe', 'pipe', 'pipe'] });
  proc.stderr.on('data', (d) => process.stderr.write(d));
  const rl = readline.createInterface({ input: proc.stdout });
  const lines = [];
  let pendingResolve = null;
  rl.on('line', (ln) => {
    if (!ln.startsWith('{')) { process.stderr.write(ln + '\n'); return; }
    if (pendingResolve) { const r = pendingResolve; pendingResolve = null; r(ln); }
    else lines.push(ln);
  });
  const nextLine = () => new Promise((res, rej) => {
    if (lines.length > 0) res(lines.shift());
    else pendingResolve = res;
  });
  const ask = async (id, prompt, maxTokens) => {
    const promptIds = [BOS, ...encodeText(prompt)];
    proc.stdin.write(JSON.stringify({ id, prompt_ids: promptIds, max_tokens: maxTokens }) + '\n');
    const resp = JSON.parse(await nextLine());
    return { genIds: resp.gen_ids, text: decodeIds(resp.gen_ids), tps: resp.tps || 0 };
  };

  console.log(`=== TG0-C LIVE EVAL label=${label} ckpt=${ckpt} ===`);
  const prompts = [
    'The quick brown fox',
    'What is the capital of France?',
    'In mathematics, a prime number is',
    'def is_palindrome(s: str) -> bool:\n',
    'function sumEven(arr) {\n',
  ];
  let collapsed = 0;
  let sumUni = 0;
  for (let i = 0; i < prompts.length; i++) {
    const p = prompts[i];
    const r = await ask(`prose_${i}`, p, 48);
    const bs = bigramStats(r.genIds);
    sumUni += bs.uniqBi;
    if (bs.uniqBi < 0.5) collapsed++;
    console.log(`[PROMPT] ${JSON.stringify(p)} -> ${JSON.stringify(r.text.slice(0, 140))} | tok=${r.genIds.length} bi_uniq=${bs.uniqBi.toFixed(3)} rep=${bs.rep} tps=${r.tps.toFixed(1)}`);
  }
  console.log(`[PROSE-SUMMARY] label=${label} collapsed=${collapsed}/${prompts.length} avg_bi_uniq=${(sumUni / prompts.length).toFixed(3)}`);

  if (fs.existsSync(tasksPath)) {
    const tasks = fs.readFileSync(tasksPath, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
    let pass = 0;
    const byLang = {};
    for (const t of tasks) {
      const r = await ask(t.task_id, t.prompt + '\n', 96);
      const cand = extractCandidate(t.language, t.prompt, r.text);
      const g = gradeOne(t.language, cand, t.test_code);
      byLang[t.language] = byLang[t.language] || { pass: 0, total: 0 };
      byLang[t.language].total++;
      if (g.ok) { pass++; byLang[t.language].pass++; }
      console.log(`[TASK] ${t.task_id} (${t.language}) -> ${g.ok ? 'PASS' : 'FAIL'} | tps=${r.tps.toFixed(1)} | gen=${JSON.stringify(r.text.slice(0, 64))}`);
    }
    console.log(`[PASS1] label=${label} pass=${pass}/${tasks.length} (${(100 * pass / tasks.length).toFixed(1)}%) by_lang=${JSON.stringify(byLang)}`);
  } else {
    console.log(`[WARN] tasks file not found: ${tasksPath}`);
  }

  proc.stdin.end();
  await new Promise((res) => proc.on('close', res));
  console.log('=== TG0C_EVAL_DONE ===');
}

main().catch((err) => { console.error(err); process.exit(1); });
