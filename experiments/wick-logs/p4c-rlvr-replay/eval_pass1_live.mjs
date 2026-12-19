#!/usr/bin/env node
/**
 * Live compiler-verified held-out pass@1 evaluator for P4-C RLVR.
 *
 * Generates greedy completions directly from a `.uor-lut` checkpoint using
 * `WasmSimd128FullUorlEngine` + `ByteLevelBpeTokenizer`, executes real
 * `python3`, `rustc --edition 2021`, or `node` subprocesses against each
 * task's unit tests, and reports exact pass@1 (plus non-code prompt repetition
 * health check so collapse like P3-C's `*` loop is caught immediately!).
 *
 * Usage:
 *   node --experimental-strip-types eval_pass1_live.mjs \
 *     --model <path.uor-lut> --tokenizer <tokenizer32k.json> \
 *     --tasks <heldout_tasks_32k.jsonl> --max-new 96 [--out <result.json>]
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { performance } from 'node:perf_hooks';
import {
  parseUorlV2Model,
  UorlV2RuntimeState,
} from '../../../src/engine/uorLutLoader.ts';
import { ByteLevelBpeTokenizer } from '../../../src/engine/bpeTokenizer.ts';

function parseArgs(argv) {
  const out = { maxNew: 96, out: null, mode: 'full' };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--model') out.model = argv[++i];
    else if (a === '--tokenizer') out.tokenizer = argv[++i];
    else if (a === '--tasks') out.tasks = argv[++i];
    else if (a === '--max-new') out.maxNew = Number(argv[++i]);
    else if (a === '--out') out.out = argv[++i];
  }
  if (!out.model || !out.tokenizer || !out.tasks) {
    throw new Error('Required: --model --tokenizer --tasks');
  }
  return out;
}

function uniqueBigramRatio(text) {
  const clean = text.trim();
  if (clean.length < 4) return 0;
  const bigrams = new Set();
  for (let i = 0; i < clean.length - 1; i++) bigrams.add(clean.slice(i, i + 2));
  return bigrams.size / (clean.length - 1);
}

function maxRepeatRun(text) {
  let best = 0;
  let cur = 0;
  let prev = '';
  for (const ch of text) {
    if (ch === prev) cur++;
    else { cur = 1; prev = ch; }
    if (cur > best) best = cur;
  }
  return best;
}

function extractCandidate(language, prompt, completion) {
  const full = prompt + '\n' + completion;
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
    // Balance braces starting from prompt header
    let depth = 0;
    let started = false;
    let endIdx = full.length;
    for (let i = 0; i < full.length; i++) {
      if (full[i] === '{') { depth++; started = true; }
      else if (full[i] === '}') {
        depth--;
        if (started && depth === 0) { endIdx = i + 1; break; }
      }
    }
    return full.slice(0, endIdx).trimEnd() + '\n';
  }
  // node: stop at first blank line or semicolon closing statement
  const lines = full.split('\n');
  const first = lines[0];
  if (first.includes('=>') && !first.trimEnd().endsWith('{')) {
    const semi = completion.indexOf(';');
    if (semi >= 0) return prompt + ' ' + completion.slice(0, semi + 1).trim() + '\n';
    return prompt + ' ' + (completion.split('\n')[0] ?? '').trim() + '\n';
  }
  let depth = 0;
  let started = false;
  let endIdx = full.length;
  for (let i = 0; i < full.length; i++) {
    if (full[i] === '{') { depth++; started = true; }
    else if (full[i] === '}') {
      depth--;
      if (started && depth === 0) {
        const semi = full[i + 1] === ';' ? i + 2 : i + 1;
        endIdx = semi;
        break;
      }
    }
  }
  return full.slice(0, endIdx).trimEnd() + '\n';
}

function gradeOne(language, code, testCode) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'uor_p4c_eval_'));
  try {
    if (language === 'python') {
      const f = path.join(dir, 'sol.py');
      fs.writeFileSync(f, `${code}\n\n${testCode}\n`, 'utf8');
      const r = spawnSync('python3', [f], { cwd: dir, timeout: 5000, encoding: 'utf8' });
      return { passed: r.status === 0, err: (r.stderr || r.stdout || '').trim().slice(0, 200) };
    }
    if (language === 'node') {
      const f = path.join(dir, 'sol.cjs');
      const t = path.join(dir, 'test.cjs');
      fs.writeFileSync(f, code, 'utf8');
      fs.writeFileSync(t, `const sol = require('./sol.cjs');\n${testCode}\n`, 'utf8');
      const r = spawnSync('node', [t], { cwd: dir, timeout: 5000, encoding: 'utf8' });
      return { passed: r.status === 0, err: (r.stderr || r.stdout || '').trim().slice(0, 200) };
    }
    const src = path.join(dir, 'main.rs');
    const exe = path.join(dir, 'bin');
    fs.writeFileSync(src, `${code}\n\n${testCode}\n`, 'utf8');
    const c = spawnSync('rustc', ['--edition', '2021', src, '-o', exe], { cwd: dir, timeout: 10000, encoding: 'utf8' });
    if (c.status !== 0) return { passed: false, err: (c.stderr || c.stdout || '').trim().slice(0, 200) };
    const r = spawnSync(exe, [], { cwd: dir, timeout: 5000, encoding: 'utf8' });
    return { passed: r.status === 0, err: (r.stderr || r.stdout || '').trim().slice(0, 200) };
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

const NON_CODE_PROMPTS = [
  'The quick brown fox',
  'What is the capital of France?',
  'Explain the Hopf fibration.',
  'Write a short poem about the sea.',
  'In mathematics, a prime number is',
];

function generateGreedy(eng, h, tok, bosId, eosId, promptText, maxNew) {
  const st = new UorlV2RuntimeState(h);
  const pids = [bosId, ...tok.encode(promptText)];
  let pred = 0;
  for (let i = 0; i < pids.length; i++) pred = eng.forwardStep(st, pids[i]);
  const outIds = [];
  for (let i = 0; i < maxNew; i++) {
    if (pred === eosId) break;
    outIds.push(pred);
    pred = eng.forwardStep(st, pred);
  }
  return { ids: outIds, text: tok.decode(outIds) };
}

const args = parseArgs(process.argv.slice(2));
const t0 = performance.now();
const bytes = new Uint8Array(fs.readFileSync(args.model));
const model = parseUorlV2Model(bytes);
const h = model.header;
const eng = model.fullWasmEngine;
if (!eng) throw new Error('WASM SIMD128 engine unavailable');
const tokJson = JSON.parse(fs.readFileSync(args.tokenizer, 'utf8'));
const tok = new ByteLevelBpeTokenizer(tokJson);
const bosId = tok.tokenToId.get('<|bos|>') ?? 0;
const eosId = tok.tokenToId.get('<|eos|>') ?? 1;

const tasks = fs.readFileSync(args.tasks, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l));
let passed = 0;
const byLang = {};
const details = [];
for (const t of tasks) {
  const gen = generateGreedy(eng, h, tok, bosId, eosId, t.prompt + '\n', args.maxNew);
  const cand = extractCandidate(t.language, t.prompt, gen.text);
  const g = gradeOne(t.language, cand, t.test_code);
  const st = (byLang[t.language] ??= { pass: 0, total: 0 });
  st.total++;
  if (g.passed) { passed++; st.pass++; }
  details.push({ task_id: t.task_id, language: t.language, passed: g.passed, err: g.err, cand: cand.slice(0, 240) });
}

const proseChecks = [];
let collapseCount = 0;
for (const p of NON_CODE_PROMPTS) {
  const gen = generateGreedy(eng, h, tok, bosId, eosId, p, 48);
  const run = maxRepeatRun(gen.text);
  const ubg = uniqueBigramRatio(gen.text);
  const collapsed = run >= 12 || ubg < 0.25;
  if (collapsed) collapseCount++;
  proseChecks.push({ prompt: p, text: gen.text.slice(0, 160), max_repeat_run: run, unique_bigram_ratio: Number(ubg.toFixed(3)), collapsed });
}

const summary = {
  model: args.model,
  vocab: h.vocabSize,
  parity_hex: '0x' + BigInt(h.parityChecksum ?? 0n).toString(16).padStart(16, '0'),
  pass_at_1: passed,
  total_tasks: tasks.length,
  pass_at_1_pct: Number(((100 * passed) / Math.max(1, tasks.length)).toFixed(2)),
  by_language: byLang,
  non_code_collapse_count: collapseCount,
  non_code_total: NON_CODE_PROMPTS.length,
  wall_s: Number(((performance.now() - t0) / 1000).toFixed(2)),
  prose_checks: proseChecks,
  details,
};

console.log(`[P4C-EVAL] model=${path.basename(args.model)} parity=${summary.parity_hex} pass@1=${passed}/${tasks.length} (${summary.pass_at_1_pct}%) | collapse=${collapseCount}/${NON_CODE_PROMPTS.length} | ${summary.wall_s}s`);
for (const [l, st] of Object.entries(byLang).sort()) console.log(`  lang=${l.padEnd(6)}: ${st.pass}/${st.total}`);
for (const pc of proseChecks) console.log(`  [PROSE ${pc.collapsed ? 'COLLAPSE' : 'OK'}] "${pc.prompt}" -> ${JSON.stringify(pc.text.slice(0, 90))} (rep=${pc.max_repeat_run}, bi=${pc.unique_bigram_ratio})`);

if (args.out) {
  fs.mkdirSync(path.dirname(args.out), { recursive: true });
  fs.writeFileSync(args.out, JSON.stringify(summary, null, 2) + '\n', 'utf8');
}
