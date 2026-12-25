// Pure Node ESM 6-pillar live greedy probe runner for R4-v2 Stage-2A (Law 8: Zero Python).
// Exercises --eval-stdio (MAX_T=1024) on:
//   1. code_bare:  bare Python def completion (no <|user|> wrapper!)
//   2. code_chat:  chat-formatted function request
//   3. reason:     multi-step math reasoning with <think>
//   4. agent:      JSON <tool_call> prompt
//   5. chat:       multi-turn constraint-following instruction
//   6. stem:       pure STEM spectroscopy/electrochemistry explanation
//   7. recall_512: 512+ token distractor span + exact needle lookup (untruncated with MAX_T=1024)

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import readline from 'node:readline';

const args = process.argv.slice(2);
const getArg = (k, d) => {
  const i = args.indexOf(k);
  return (i >= 0 && i + 1 < args.length) ? args[i + 1] : d;
};

const engine  = getArg('--engine', './uor_r4v2_moe_native');
const ckpt    = getArg('--ckpt', 'r4v2_stage2a_best.bin');
const readout = getArg('--readout', 'r4v2_stage2a_readout.bin');
const tokPath = getArg('--tok', '/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/tokenizer32k.json');

function buildByteMaps() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  const enc = new Map(), dec = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCodePoint(cs[i]);
    enc.set(bs[i], ch); dec.set(ch, bs[i]);
  }
  return { enc, dec };
}
const { enc: byteToBpeChar, dec: bpeCharToByte } = buildByteMaps();
const tokJson = JSON.parse(fs.readFileSync(tokPath, 'utf8'));
const pieces = new Array(32768).fill('');
const pieceToId = new Map();
for (const [p, id] of Object.entries(tokJson.model.vocab)) {
  if (id >= 0 && id < 32764) { pieces[id] = p; if (!pieceToId.has(p)) pieceToId.set(p, id); }
}
const mergeRanks = new Map();
if (Array.isArray(tokJson.model.merges)) {
  for (let i = 0; i < tokJson.model.merges.length; i++) {
    const m = tokJson.model.merges[i];
    mergeRanks.set(Array.isArray(m) ? `${m[0]} ${m[1]}` : m, i);
  }
}
const BOS = 32764, EOS = 32765, UNK = 32766;
const te = new TextEncoder();
const td = new TextDecoder('utf-8', { fatal: false });
const PART_RE = / ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+/gu;

function encodeText(text) {
  const parts = text.match(PART_RE);
  if (!parts) return [];
  const ids = [];
  for (const part of parts) {
    const raw = te.encode(part);
    let bpe = '';
    for (let i = 0; i < raw.length; i++) bpe += byteToBpeChar.get(raw[i]) || '';
    if (pieceToId.has(bpe)) { ids.push(pieceToId.get(bpe)); continue; }
    const syms = Array.from(bpe);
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
function decodeIds(ids) {
  const bytes = [];
  for (const id of ids) {
    if (id === BOS || id === EOS || id >= 32764) continue;
    const str = pieces[id] || '';
    for (let j = 0; j < str.length; j++) {
      const b = bpeCharToByte.get(str[j]);
      if (b !== undefined) bytes.push(b);
      else for (const ub of te.encode(str[j])) bytes.push(ub);
    }
  }
  return td.decode(new Uint8Array(bytes));
}

// Build a deterministic >512-token needle-in-a-haystack prompt
const recallLines = ['[config] cfg_core_alpha_0 = tok_ab42f9 (region=us-e, ttl=60s)'];
for (let i = 1; i <= 26; i++) {
  recallLines.push(`[config] cfg_net_node_${i} = tok_${(0x100000 + i * 7919).toString(16)} (region=eu-w, ttl=${60 + (i % 7) * 30}s)`);
}
recallLines.push('');
recallLines.push('<|user|>');
recallLines.push('What exact value is assigned to cfg_core_alpha_0?');
recallLines.push('<|assistant|>');
const recallPrompt = recallLines.join('\n');

const probes = [
  { id: 'code_bare', max_tokens: 64, text: 'def sum_even(nums: list[int]) -> int:\n    """Return the sum of all even integers in nums."""\n' },
  { id: 'code_chat', max_tokens: 64, text: '<|user|>\nWrite a Python function sum_even(nums) that returns the sum of all even integers in nums.\n<|assistant|>\n' },
  { id: 'reason', max_tokens: 64, text: '<|user|>\nA store sells 12 notebooks at $4 each and 5 pens at $2 each. What is the total revenue?\n<|assistant|>\n<think>\n' },
  { id: 'agent', max_tokens: 64, text: '<|system|>\nYou have tool get_weather(city: str). Emit JSON inside <tool_call>...</tool_call>.\n<|user|>\nWhat is the weather in Tokyo?\n<|assistant|>\n<tool_call>\n' },
  { id: 'chat', max_tokens: 64, text: '<|user|>\nList exactly 3 primary colors as a numbered list.\n<|assistant|>\n' },
  { id: 'stem', max_tokens: 64, text: '<|user|>\nExplain how the Nernst equation relates cell potential to ion concentration.\n<|assistant|>\n' },
  { id: 'recall_512', max_tokens: 32, text: recallPrompt + '\n' },
];

const proc = spawn(engine, ['--eval-stdio', '--ckpt', ckpt, '--readout', readout], { stdio: ['pipe', 'pipe', 'inherit'] });
const rl = readline.createInterface({ input: proc.stdout });
const pending = new Map();
rl.on('line', (line) => {
  if (!line.startsWith('{')) return;
  const obj = JSON.parse(line);
  const res = pending.get(obj.id);
  if (res) { pending.delete(obj.id); res(obj); }
});

function ask(p) {
  const prompt_ids = [BOS, ...encodeText(p.text)];
  return new Promise((resolve) => {
    pending.set(p.id, (obj) => resolve({ ...obj, prompt_len: prompt_ids.length }));
    proc.stdin.write(JSON.stringify({ id: p.id, prompt_ids, max_tokens: p.max_tokens }) + '\n');
  });
}

async function main() {
  console.log('=== R4-V2 STAGE-2A LIVE 6-PILLAR PROBES (MAX_T=1024) ===');
  for (const p of probes) {
    const r = await ask(p);
    console.log(`\n--- [${p.id}] (prompt_tok=${r.prompt_len}, gen_tok=${r.gen_ids.length}, ${r.tps} tok/s) ---`);
    const out = decodeIds(r.gen_ids);
    console.log(out);
    if (p.id === 'recall_512') {
      console.log(`[NEEDLE CHECK] target=tok_ab42f9 hit=${out.includes('tok_ab42f9')}`);
    }
  }
  proc.stdin.end();
  proc.kill('SIGTERM');
}
main().catch((e) => { console.error(e); proc.kill('SIGTERM'); process.exit(1); });
