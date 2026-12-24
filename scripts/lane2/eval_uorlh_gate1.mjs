// Gate 1 Evaluator for Native UORL-H v1 (.uor-lut + qwen4_top32k_vocab.json)
// Pure Node/TypeScript (zero Python tooling; python3 invoked ONLY as target code test interpreter).
// Runs:
//   1. Exact greedy prose + code completions on 5 standard prompts (reports repetition & bigram diversity).
//   2. Live 30-task coding pass@1 (Python / Rust / JS) on heldout_tasks_p5_32k.jsonl.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { performance } from 'node:perf_hooks';
import { parseUorlV2Model, UorlV2RuntimeState } from '../../src/engine/uorLutLoader.ts';
import { WasmSimd128FullUorlEngine } from '../../src/engine/uorlWasmSimd128Full.ts';

const modelPath = process.argv[2];
const vocabPath = process.argv[3];
const tasksPath = process.argv[4] || '/mnt/nvme2tb/claude/uor-native/runs/p6b2d-muse-rlvr/heldout_tasks_p5_32k.jsonl';
const label = process.argv[5] || 'uorlh';
const runPass1 = process.argv.includes('--pass1');

if (!modelPath || !vocabPath) {
  console.error('Usage: node --import tsx scripts/lane2/eval_uorlh_gate1.mjs <model.uor-lut> <qwen4_top32k_vocab.json> [tasks.jsonl] [label] [--pass1]');
  process.exit(1);
}

// Build GPT-2 byte-level BPE unicode->byte map matching Qwen/HF tokenizers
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
const vocabJson = JSON.parse(fs.readFileSync(vocabPath, 'utf8'));
const pieces = vocabJson.pieces;
const pieceToId = new Map();
for (let i = 0; i < 32764; i++) {
  const p = pieces[i];
  if (p && !pieceToId.has(p)) pieceToId.set(p, i);
}
const BOS = vocabJson.bosId ?? 32764;
const EOS = vocabJson.eosId ?? 32765;
const UNK = vocabJson.unkId ?? 32766;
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

// Greedy longest-match tokenizer over the exact Qwen4 GPT-2 byte-level pieces
function encodeText(text) {
  const raw = te.encode(text);
  let bpe = '';
  for (const b of raw) bpe += byteToBpeChar.get(b) || '';
  const ids = [];
  let i = 0;
  while (i < bpe.length) {
    let bestLen = 0;
    let bestId = UNK;
    const maxL = Math.min(32, bpe.length - i);
    for (let len = maxL; len >= 1; len--) {
      const id = pieceToId.get(bpe.slice(i, i + len));
      if (id !== undefined) {
        bestLen = len;
        bestId = id;
        break;
      }
    }
    ids.push(bestId);
    i += Math.max(1, bestLen);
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
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'uorlh_eval_'));
  try {
    if (language === 'python') {
      const fp = path.join(dir, 't.py');
      fs.writeFileSync(fp, code + '\n' + testCode + '\n');
      const r = spawnSync('python3', [fp], { timeout: 5000, encoding: 'utf8' });
      return r.status === 0;
    }
    if (language === 'rustc') {
      const fp = path.join(dir, 't.rs');
      const ob = path.join(dir, 'tbin');
      fs.writeFileSync(fp, code + '\nfn main() {\n' + testCode + '\n}\n');
      const c = spawnSync('rustc', ['--edition=2021', '-O', fp, '-o', ob], { timeout: 15000, encoding: 'utf8' });
      if (c.status !== 0) return false;
      const r = spawnSync(ob, [], { timeout: 5000, encoding: 'utf8' });
      return r.status === 0;
    }
    const f = path.join(dir, 'sol.cjs');
    const t = path.join(dir, 'test.cjs');
    fs.writeFileSync(f, code, 'utf8');
    fs.writeFileSync(t, `const sol = require("./sol.cjs");\n${testCode}\n`, 'utf8');
    const r = spawnSync('node', [t], { cwd: dir, timeout: 5000, encoding: 'utf8' });
    return r.status === 0;
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

const raw = new Uint8Array(fs.readFileSync(modelPath));
const model = parseUorlV2Model(raw);
const eng = new WasmSimd128FullUorlEngine(model);

function generateGreedy(prompt, maxNew) {
  const st = new UorlV2RuntimeState(model.header);
  const pids = encodeText(prompt);
  let tok = BOS;
  for (const id of pids) tok = eng.forwardStep(st, id);
  const gen = [];
  const t0 = performance.now();
  for (let i = 0; i < maxNew; i++) {
    gen.push(tok);
    if (tok === EOS) break;
    tok = eng.forwardStep(st, tok);
  }
  const ms = performance.now() - t0;
  return { gen, text: decodeIds(gen), tps: (gen.length / Math.max(ms, 0.01)) * 1000 };
}

console.log(`=== UORL-H GATE 1 EVAL label=${label} bytes=${raw.byteLength} ===`);
const prompts = [
  'The quick brown fox',
  'What is the capital of France?',
  'In mathematics, a prime number is',
  'def is_palindrome(s: str) -> bool:\n',
  'function sumEven(arr) {\n',
];

let collapsed = 0;
let sumUni = 0;
for (const p of prompts) {
  const r = generateGreedy(p, 48);
  const bs = bigramStats(r.gen);
  sumUni += bs.uniqBi;
  if (bs.uniqBi < 0.5) collapsed++;
  console.log(`[PROMPT] ${JSON.stringify(p)} -> ${JSON.stringify(r.text.slice(0, 140))} | tok=${r.gen.length} bi_uniq=${bs.uniqBi.toFixed(3)} rep=${bs.rep} tps=${r.tps.toFixed(1)}`);
}
console.log(`[PROSE-SUMMARY] label=${label} collapsed=${collapsed}/${prompts.length} avg_bi_uniq=${(sumUni / prompts.length).toFixed(3)}`);

if (runPass1 && fs.existsSync(tasksPath)) {
  const tasks = fs.readFileSync(tasksPath, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
  let pass = 0;
  const byLang = {};
  for (const t of tasks) {
    const r = generateGreedy(t.prompt + '\n', 96);
    const cand = extractCandidate(t.language, t.prompt, r.text);
    const ok = gradeOne(t.language, cand, t.test_code);
    byLang[t.language] = byLang[t.language] || { pass: 0, total: 0 };
    byLang[t.language].total++;
    if (ok) { pass++; byLang[t.language].pass++; }
  }
  console.log(`[PASS1] label=${label} pass=${pass}/${tasks.length} (${(100 * pass / tasks.length).toFixed(1)}%) by_lang=${JSON.stringify(byLang)}`);
}
