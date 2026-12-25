// Pure Node ESM builder for R4-Corpus-v1 (Law 8: Zero Python tooling).
// Implements docs/R4_CORPUS_V1_SPEC.md:
//   - Pillar A (30% = 15.0M tok): Coding, debugging & multi-lang (OpenCodeInstruct + Magicoder)
//   - Pillar B (20% = 10.0M tok): Deep reasoning, math & logic (MetaMathQA verified CoT + <think>)
//   - Pillar C (20% = 10.0M tok): Agentic multi-turn tool-use (Hermes FC + Glaive v2, JSON-validated)
//   - Pillar D (15% =  7.5M tok): Clean multi-turn chat & instruction following (OpenHermes 2.5)
//   - Pillar E (10% =  5.0M tok): High-density STEM/CS textbooks (filtered Cosmopedia)
//   - Pillar F ( 5% =  2.5M tok): Deterministic long-context multi-hop state tracking & KV recall
// Outputs:
//   - r4_corpus_v1_50m.tokens.u16 (exact 50M-token interleaved stream, <bos>=32764, <eos>=32765)
//   - 6 disjoint held-out val sets: val_{code,reason,agent,chat,stem,recall}.u16 (>=100K tok each)
//   - manifest.json (per-pillar token counts, unique docs, dedup/invalid drops, contamination=0, sha256)

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';

const args = process.argv.slice(2);
const getArg = (k, d) => {
  const i = args.indexOf(k);
  return (i >= 0 && i + 1 < args.length) ? args[i + 1] : d;
};

const tokPath     = getArg('--tok', '/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/tokenizer32k.json');
const heldoutPath = getArg('--heldout', '/mnt/nvme2tb/claude/uor-native/runs/p6b2d-muse-rlvr/heldout_tasks_p5_32k.jsonl');
const rawDir      = getArg('--raw-dir', '/mnt/nvme2tb/claude/uor-native/data/r4_corpus_v1/raw');
const opencodeP   = getArg('--opencode', '/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/data/opencode_pass.jsonl');
const magicoderP  = getArg('--magicoder', '/mnt/nvme2tb/claude/uor-native/data/corpus_p5_raw/magicoder/data-oss_instruct-decontaminated.jsonl');
const cosmoP      = getArg('--cosmo', '/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/data/cosmopedia_sample.jsonl');
const outDir      = getArg('--out-dir', '/mnt/nvme2tb/claude/uor-native/data/r4_corpus_v1');
const targetTotal = Number(getArg('--target-tokens', '50000000'));
const valPerPillar = Number(getArg('--val-per-pillar', '131072')); // 128K tok each >= 100K

fs.mkdirSync(outDir, { recursive: true });

// ---- GPT-2 ByteLevel BPE (exact match to qwen4_prefix32k / eval_tg0c_pass1.mjs) ----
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
const te = new TextEncoder();
const td = new TextDecoder('utf-8', { fatal: false });
const wordCache = new Map();

function encodeBpeWord(bpeStr) {
  const hit = wordCache.get(bpeStr);
  if (hit !== undefined) return hit;
  let out;
  const direct = pieceToId.get(bpeStr);
  if (direct !== undefined) out = [direct];
  else {
    const syms = Array.from(bpeStr);
    while (syms.length > 1) {
      let br = Infinity, bi = -1;
      for (let i = 0; i < syms.length - 1; i++) {
        const r = mergeRanks.get(`${syms[i]} ${syms[i + 1]}`);
        if (r !== undefined && r < br) { br = r; bi = i; }
      }
      if (bi < 0) break;
      syms.splice(bi, 2, syms[bi] + syms[bi + 1]);
    }
    out = syms.map((s) => (pieceToId.has(s) ? pieceToId.get(s) : UNK));
  }
  if (wordCache.size < 300000) wordCache.set(bpeStr, out);
  return out;
}
const PART_RE = / ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+/gu;
function encodeText(text) {
  const parts = text.match(PART_RE);
  if (!parts) return [];
  const ids = [];
  for (let p = 0; p < parts.length; p++) {
    const raw = te.encode(parts[p]);
    let bpe = '';
    for (let i = 0; i < raw.length; i++) bpe += byteToBpeChar.get(raw[i]) || '';
    const w = encodeBpeWord(bpe);
    for (let i = 0; i < w.length; i++) ids.push(w[i]);
  }
  return ids;
}
function decodeRange(u16, s, e) {
  const bytes = [];
  for (let i = s; i < e; i++) {
    const id = u16[i];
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

// ---- Strict Held-Out Contamination Filter ----
const heldoutTasks = fs.readFileSync(heldoutPath, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
const denySigs = [];
const denyRegex = [];
for (const t of heldoutTasks) {
  const p = t.prompt.trim();
  denySigs.push(p.toLowerCase());
  const mPy = p.match(/^def\s+([a-zA-Z_]\w*)\s*\(/);
  if (mPy) denyRegex.push(new RegExp(`\\bdef\\s+${mPy[1]}\\s*\\(`, 'i'));
  const mRs = p.match(/fn\s+([a-zA-Z_]\w*)\s*\(/);
  if (mRs) denyRegex.push(new RegExp(`\\bfn\\s+${mRs[1]}\\s*\\(`, 'i'));
  const mJs = p.match(/exports\.([a-zA-Z_]\w*)\s*=/);
  if (mJs) denyRegex.push(new RegExp(`\\bexports\\.${mJs[1]}\\b|\\bfunction\\s+${mJs[1]}\\s*\\(`, 'i'));
}
function isContaminated(text) {
  const low = text.toLowerCase();
  for (const s of denySigs) if (low.includes(s)) return true;
  for (const r of denyRegex) if (r.test(text)) return true;
  return false;
}

// ---- Deterministic PRNG ----
function splitmix64(st) {
  let z = (st + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
  st = z;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn;
  return [st, z ^ (z >> 31n)];
}
function makeRng(seed) {
  let st = BigInt(seed);
  return {
    next() { let r; [st, r] = splitmix64(st); return r; },
    int(n) { return Number(this.next() % BigInt(n)); },
    shuffle(arr) {
      for (let i = arr.length - 1; i > 0; i--) {
        const j = this.int(i + 1);
        const tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
      }
    }
  };
}

// ---- Dedup & Pillar Containers ----
const seenHashes = new Set();
const stats = {
  code:   { target: Math.floor(targetTotal * 0.30), trainTok: 0, valTok: 0, docs: 0, dedup: 0, invalid: 0, contam: 0, train: [], val: [] },
  reason: { target: Math.floor(targetTotal * 0.20), trainTok: 0, valTok: 0, docs: 0, dedup: 0, invalid: 0, contam: 0, train: [], val: [] },
  agent:  { target: Math.floor(targetTotal * 0.20), trainTok: 0, valTok: 0, docs: 0, dedup: 0, invalid: 0, contam: 0, train: [], val: [] },
  chat:   { target: Math.floor(targetTotal * 0.15), trainTok: 0, valTok: 0, docs: 0, dedup: 0, invalid: 0, contam: 0, train: [], val: [] },
  stem:   { target: Math.floor(targetTotal * 0.10), trainTok: 0, valTok: 0, docs: 0, dedup: 0, invalid: 0, contam: 0, train: [], val: [] },
  recall: { target: Math.floor(targetTotal * 0.05), trainTok: 0, valTok: 0, docs: 0, dedup: 0, invalid: 0, contam: 0, train: [], val: [] },
};
// Ensure exact sum == targetTotal
stats.code.target += targetTotal - Object.values(stats).reduce((a, b) => a + b.target, 0);

const splitRng = makeRng(0x20261224n);
function pushDoc(pillar, text, minTok = 20, maxTok = 1536) {
  const st = stats[pillar];
  if (st.trainTok >= st.target && st.valTok >= valPerPillar) return false;
  const tr = text.trim();
  if (tr.length < 40 || tr.length > 9000) { st.invalid++; return true; }
  if (isContaminated(tr)) { st.contam++; return true; }
  const h = crypto.createHash('sha256').update(tr).digest('hex').slice(0, 24);
  if (seenHashes.has(h)) { st.dedup++; return true; }
  const ids = encodeText(tr);
  if (ids.length < minTok || ids.length > maxTok) { st.invalid++; return true; }
  for (let i = 0; i < ids.length; i++) if (ids[i] >= 32764) { st.invalid++; return true; }
  seenHashes.add(h);
  const toVal = (st.valTok < valPerPillar) && (st.trainTok >= st.target || splitRng.int(100) < 3);
  if (toVal) { st.val.push(ids); st.valTok += ids.length + 2; }
  else { st.train.push(ids); st.trainTok += ids.length + 2; }
  st.docs++;
  return true;
}

async function readJsonl(p, cb) {
  const rl = readline.createInterface({ input: fs.createReadStream(p, 'utf8'), crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line) continue;
    let obj; try { obj = JSON.parse(line); } catch { continue; }
    if (cb(obj) === false) break;
  }
}

function validateToolCalls(text) {
  const re = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/g;
  let m, count = 0;
  while ((m = re.exec(text)) !== null) {
    let parsed;
    try { parsed = JSON.parse(m[1].trim()); } catch { return -1; }
    if (!parsed || typeof parsed !== 'object' || typeof parsed.name !== 'string' || !parsed.name.length) return -1;
    if (parsed.arguments !== undefined && (typeof parsed.arguments !== 'object' || parsed.arguments === null)) return -1;
    count++;
  }
  return count;
}

function formatConv(convs) {
  if (!Array.isArray(convs) || convs.length < 2) return null;
  const parts = [];
  for (const m of convs) {
    const role = (m.from || m.role || '').toLowerCase();
    const val = (m.value ?? m.content ?? '').trim();
    if (!val) continue;
    if (role === 'system') parts.push(`<|system|>\n${val}`);
    else if (role === 'human' || role === 'user') parts.push(`<|user|>\n${val}`);
    else if (role === 'gpt' || role === 'assistant') parts.push(`<|assistant|>\n${val}`);
    else if (role === 'tool' || role === 'function') parts.push(`<|tool|>\n${val}`);
  }
  return parts.length >= 2 ? parts.join('\n') : null;
}

const STEM_RE = /\b(algorithm|theorem|matrix|integral|derivative|compiler|memory|database|kernel|neural|gradient|vector|graph|binary|recursion|quantum|physics|chemistry|calculus|probability|statistics|encryption|protocol|architecture|distributed|polynomial|differential|topology|complexity|programming|function|software|hardware|circuit|packet|shader|gpu|cpu)\b/i;

function buildRecallDocs() {
  const rng = makeRng(0x524543414C4Cn);
  const vars = ['alpha', 'beta', 'gamma', 'delta', 'sigma', 'omega', 'theta', 'lambda', 'kappa', 'zeta',
                'nodeA', 'nodeB', 'bufX', 'bufY', 'acc0', 'acc1', 'regP', 'regQ', 'idxM', 'idxN',
                'rate', 'gain', 'bias', 'norm', 'seed', 'mask', 'port', 'slot', 'rank', 'head'];
  const mods = ['core', 'net', 'io', 'vm', 'ast', 'cfg', 'opt', 'mem', 'log', 'api'];
  let idx = 0;
  while (stats.recall.trainTok < stats.recall.target || stats.recall.valTok < valPerPillar) {
    const mode = idx++ % 3;
    const lines = [];
    if (mode === 0) {
      // Multi-hop variable mutation tracking across distractors
      const state = new Map();
      const kCount = 6 + rng.int(5);
      const chosen = [];
      for (let i = 0; i < kCount; i++) {
        const v = vars[(i * 3 + rng.int(vars.length)) % vars.length] + '_' + i;
        const val = rng.int(90) + 10;
        state.set(v, val); chosen.push(v);
        lines.push(`let ${v} = ${val};`);
      }
      const steps = 18 + rng.int(16);
      for (let s = 0; s < steps; s++) {
        const a = chosen[rng.int(chosen.length)];
        const op = rng.int(3);
        if (op === 0) {
          const d = rng.int(19) + 1;
          state.set(a, state.get(a) + d);
          lines.push(`// step ${s}: adjust ${a}\n${a} = ${a} + ${d};`);
        } else if (op === 1) {
          const d = rng.int(11) + 1;
          state.set(a, state.get(a) - d);
          lines.push(`// step ${s}: subtract ${d} from ${a}\n${a} = ${a} - ${d};`);
        } else {
          const b = chosen[rng.int(chosen.length)];
          lines.push(`// audit log: observed ${b} during phase ${s % 5}; checksum=${rng.int(9000) + 1000}`);
        }
      }
      const q1 = chosen[rng.int(chosen.length)];
      const q2 = chosen[(chosen.indexOf(q1) + 1) % chosen.length];
      lines.push(`\n<|user|>\nAfter all steps above, what are the exact final values of ${q1} and ${q2}, and their sum?`);
      lines.push(`<|assistant|>\n<think>\nTracking ${q1} and ${q2} through the mutations yields ${q1} = ${state.get(q1)} and ${q2} = ${state.get(q2)}. Sum = ${state.get(q1)} + ${state.get(q2)} = ${state.get(q1) + state.get(q2)}.\n</think>\n${q1}=${state.get(q1)}, ${q2}=${state.get(q2)}, sum=${state.get(q1) + state.get(q2)}`);
    } else if (mode === 1) {
      // Cross-file symbol dependency lookup
      const nFiles = 12 + rng.int(8);
      const defs = [];
      for (let f = 0; f < nFiles; f++) {
        const mod = mods[f % mods.length] + f;
        const fn = `fn_${rng.int(899) + 100}_${f}`;
        const ret = rng.int(900) + 100;
        const dep = f > 0 ? defs[rng.int(f)].fn : 'base_val';
        defs.push({ file: `src/${mod}/module.ts`, fn, ret, dep });
        lines.push(`// file: src/${mod}/module.ts\nexport function ${fn}(x: number) { const ref = "${dep}"; return x + ${ret}; }`);
      }
      const pick = defs[rng.int(defs.length)];
      lines.push(`\n<|user|>\nWhich file defines ${pick.fn}, what symbol does ref point to, and what constant does it add?`);
      lines.push(`<|assistant|>\nFile: ${pick.file}\nref: ${pick.dep}\nconstant: ${pick.ret}`);
    } else {
      // Multi-key needle recall with realistic config noise
      const nPairs = 24 + rng.int(20);
      const pairs = [];
      for (let i = 0; i < nPairs; i++) {
        const key = `cfg_${mods[i % mods.length]}_${vars[i % vars.length]}_${i}`;
        const val = `tok_${(rng.next() & 0xffffffn).toString(16)}`;
        pairs.push([key, val]);
        lines.push(`[config] ${key} = ${val} (region=${['us-e', 'eu-w', 'ap-n'][i % 3]}, ttl=${60 + (i % 7) * 30}s)`);
      }
      const q = pairs[rng.int(Math.floor(nPairs * 0.6))]; // force long-distance lookup
      lines.push(`\n<|user|>\nWhat exact value is assigned to ${q[0]}?`);
      lines.push(`<|assistant|>\n${q[1]}`);
    }
    pushDoc('recall', lines.join('\n'), 64, 1536);
  }
}

async function main() {
  console.log(`[R4-CORPUS-V1] Building targetTotal=${targetTotal} tok, valPerPillar=${valPerPillar} tok`);
  console.log(`[DENYLIST] ${heldoutTasks.length} held-out tasks loaded`);

  // ---- Pillar A: Coding, Debugging & Multi-lang (30%) ----
  console.log('[A] Loading Magicoder + OpenCodeInstruct...');
  await readJsonl(magicoderP, (obj) => {
    if (!obj.problem || !obj.solution) return true;
    const lang = (obj.lang || 'code').toLowerCase();
    const doc = `<|user|>\n[${lang}] ${obj.problem.trim()}\n<|assistant|>\n${obj.solution.trim()}`;
    return pushDoc('code', doc, 24, 1400);
  });
  await readJsonl(opencodeP, (obj) => {
    if (!obj.problem || !obj.solution) return true;
    const doc = `<|user|>\n${obj.problem.trim()}\n<|assistant|>\n${obj.solution.trim()}`;
    return pushDoc('code', doc, 24, 1400);
  });

  // ---- Pillar B: Verified Math & Step-by-Step Reasoning (20%) ----
  console.log('[B] Loading MetaMathQA-395K...');
  await readJsonl(path.join(rawDir, 'metamath_80k.jsonl'), (obj) => {
    if (!obj.query || !obj.response) return true;
    const resp = obj.response.trim();
    const mAns = resp.match(/The answer is:\s*([^\n.]+)/i);
    if (!mAns) { stats.reason.invalid++; return true; }
    const ans = mAns[1].trim();
    const doc = `<|user|>\n${obj.query.trim()}\n<|assistant|>\n<think>\n${resp}\n</think>\nFinal Answer: ${ans}`;
    return pushDoc('reason', doc, 24, 1200);
  });

  // ---- Pillar C: Agentic Tool-Use (JSON-validated, 20%) ----
  console.log('[C] Loading Hermes FC + Glaive v2 (strict JSON tool_call validation)...');
  await readJsonl(path.join(rawDir, 'hermes_fc.jsonl'), (obj) => {
    const conv = formatConv(obj.conversations);
    if (!conv) { stats.agent.invalid++; return true; }
    if (conv.includes('<tool_call>') && validateToolCalls(conv) <= 0) { stats.agent.invalid++; return true; }
    return pushDoc('agent', conv, 32, 1536);
  });
  await readJsonl(path.join(rawDir, 'glaive_v2_40k.jsonl'), (obj) => {
    if (!obj.chat) return true;
    const sys = (obj.system || '').replace(/^SYSTEM:\s*/i, '').trim();
    const chat = obj.chat
      .replace(/<functioncall>\s*(\{[\s\S]*?\})(?=\s*(?:<|ASSISTANT:|USER:|$))/g, (_, j) => `<tool_call>\n${j.trim()}\n</tool_call>`)
      .replace(/FUNCTION RESPONSE:\s*/g, '<|tool|>\n<tool_response>\n')
      .replace(/USER:\s*/g, '<|user|>\n')
      .replace(/ASSISTANT:\s*/g, '<|assistant|>\n')
      .replace(/<\|endoftext\|>/g, '')
      .trim();
    const doc = (sys ? `<|system|>\n${sys}\n` : '') + chat;
    if (doc.includes('<tool_call>') && validateToolCalls(doc) <= 0) { stats.agent.invalid++; return true; }
    return pushDoc('agent', doc, 32, 1536);
  });

  // ---- Pillar D: Clean Multi-Turn Chat & Instruction Following (15%) ----
  console.log('[D] Loading OpenHermes-2.5...');
  await readJsonl(path.join(rawDir, 'openhermes_40k.jsonl'), (obj) => {
    const doc = formatConv(obj.conversations);
    if (!doc) { stats.chat.invalid++; return true; }
    return pushDoc('chat', doc, 24, 1400);
  });

  // ---- Pillar E: High-Density STEM/CS Textbooks (10%) ----
  console.log('[E] Loading STEM/CS filtered Cosmopedia...');
  await readJsonl(cosmoP, (obj) => {
    const txt = (obj.text || '').trim();
    if (!STEM_RE.test(txt)) return true;
    return pushDoc('stem', txt, 40, 1400);
  });
  // Fallback if filtered STEM didn't fill 10%
  if (stats.stem.trainTok < stats.stem.target) {
    await readJsonl(cosmoP, (obj) => {
      const txt = (obj.text || '').trim();
      return pushDoc('stem', txt, 40, 1400);
    });
  }

  // ---- Pillar F: Long-Context State & Recall (5%) ----
  console.log('[F] Generating deterministic long-context state & recall docs...');
  buildRecallDocs();

  // ---- Shuffle & Interleave Exact 6-Pillar Mix ----
  const mixRng = makeRng(0xCAFEBABE2026n);
  for (const k of Object.keys(stats)) {
    mixRng.shuffle(stats[k].train);
    mixRng.shuffle(stats[k].val);
    console.log(`[PILLAR ${k.toUpperCase()}] docs=${stats[k].docs} trainTok=${stats[k].trainTok}/${stats[k].target} valTok=${stats[k].valTok} dedup=${stats[k].dedup} invalid=${stats[k].invalid} contam=${stats[k].contam}`);
  }

  // UORT v1 64-byte header matching qwen4_export_uord & load_val_seqs
  function makeUortBuf(u16Arr) {
    const hdr = Buffer.alloc(64, 0);
    hdr.write('UORT', 0, 'ascii');
    hdr.writeUInt32LE(1, 4);
    hdr.writeBigUInt64LE(BigInt(u16Arr.length), 8);
    hdr.writeBigUInt64LE(32768n, 16);
    return Buffer.concat([hdr, Buffer.from(u16Arr.buffer, u16Arr.byteOffset, u16Arr.byteLength)]);
  }

  // Write 6 disjoint val files (UORT v1 format)
  const valMeta = {};
  for (const k of Object.keys(stats)) {
    const arr = [];
    for (const ids of stats[k].val) {
      arr.push(BOS); for (let i = 0; i < ids.length; i++) arr.push(ids[i]); arr.push(EOS);
    }
    const u16 = new Uint16Array(arr);
    const vbuf = makeUortBuf(u16);
    const vp = path.join(outDir, `val_${k}.u16`);
    fs.writeFileSync(vp, vbuf);
    valMeta[k] = { path: vp, tokens: u16.length, sha256: crypto.createHash('sha256').update(vbuf).digest('hex') };
  }

  // Weighted deficit interleaving into exact targetTotal stream
  const keys = Object.keys(stats);
  const cursors = Object.fromEntries(keys.map((k) => [k, 0]));
  const emitted = Object.fromEntries(keys.map((k) => [k, 0]));
  const shares  = Object.fromEntries(keys.map((k) => [k, stats[k].target / targetTotal]));
  const trainU16 = new Uint16Array(targetTotal);
  let pos = 0, wraps = Object.fromEntries(keys.map((k) => [k, 0]));
  while (pos < targetTotal) {
    // Pick pillar furthest below target share
    let bestK = keys[0], bestDef = -1e9;
    for (const k of keys) {
      if (stats[k].train.length === 0) continue;
      const def = shares[k] * (pos + 1) - emitted[k];
      if (def > bestDef) { bestDef = def; bestK = k; }
    }
    const docs = stats[bestK].train;
    if (cursors[bestK] >= docs.length) { cursors[bestK] = 0; wraps[bestK]++; }
    const ids = docs[cursors[bestK]++];
    const need = ids.length + 2;
    if (pos + need > targetTotal) {
      trainU16[pos++] = BOS;
      for (let i = 0; i < ids.length && pos < targetTotal - 1; i++) trainU16[pos++] = ids[i];
      if (pos < targetTotal) trainU16[pos++] = EOS;
      break;
    }
    trainU16[pos++] = BOS;
    for (let i = 0; i < ids.length; i++) trainU16[pos++] = ids[i];
    trainU16[pos++] = EOS;
    emitted[bestK] += need;
  }

  // ---- Post-Write Decoded Contamination Audit ----
  console.log('[AUDIT] Scanning decoded 50M train stream for held-out leaks...');
  let postLeaks = 0;
  const stride = 200000, overlap = 256;
  for (let s = 0; s < trainU16.length; s += stride) {
    const e = Math.min(trainU16.length, s + stride + overlap);
    const txt = decodeRange(trainU16, s, e);
    if (isContaminated(txt)) postLeaks++;
  }
  console.log(`[AUDIT] post_write_leaks=${postLeaks}`);
  if (postLeaks !== 0) {
    console.error('FATAL: Contamination detected in post-write audit!');
    process.exit(2);
  }

  const outU16 = path.join(outDir, 'r4_corpus_v1_50m.tokens.u16');
  const buf = makeUortBuf(trainU16);
  fs.writeFileSync(outU16, buf);
  const sha = crypto.createHash('sha256').update(buf).digest('hex');

  const manifest = {
    name: 'R4-Corpus-v1',
    tokenizer: tokPath,
    target_tokens: targetTotal,
    written_tokens: pos,
    train_u16: outU16,
    train_sha256: sha,
    post_write_leaks: postLeaks,
    pillars: Object.fromEntries(keys.map((k) => [k, {
      target_tokens: stats[k].target,
      emitted_tokens: emitted[k],
      emitted_pct: +(100 * emitted[k] / pos).toFixed(2),
      unique_train_tokens: stats[k].trainTok,
      unique_docs: stats[k].docs,
      wraps: wraps[k],
      dedup_dropped: stats[k].dedup,
      invalid_dropped: stats[k].invalid,
      contam_dropped: stats[k].contam,
      val: valMeta[k],
    }])),
  };
  const mp = path.join(outDir, 'manifest.json');
  fs.writeFileSync(mp, JSON.stringify(manifest, null, 2));
  console.log(`[DONE] wrote ${outU16} (${pos} tokens, sha256=${sha})`);
  console.log(`[MANIFEST] ${mp}`);
  for (const k of keys) {
    const p = manifest.pillars[k];
    console.log(`  ${k.padEnd(7)} emitted=${p.emitted_tokens} (${p.emitted_pct}%) unique=${p.unique_train_tokens} wraps=${p.wraps}`);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
