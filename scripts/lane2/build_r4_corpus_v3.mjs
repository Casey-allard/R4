// Pure Node ESM builder for R4-Corpus-v3 (Law 8: Zero Python tooling).
// Re-weighted from the Second Recurring 6-Pillar Mid-Training Corpus Audit (Stage-2A):
//   - Pillar A (30% = 31.2M tok): Code — 50/50 bare (stack-smol-xs + fenced blocks from
//     magicoder, opencode_pass, AND oh_code.jsonl) / chat (magicoder + opencode_pass + oh_code.jsonl).
//   - Pillar B (25% = 26.0M tok, +5%): Reason — oh_reason.jsonl + FULL stem-deduped
//     metamath_all.jsonl (first-100-char dedup, verified final answer).
//   - Pillar C (10% = 10.4M tok, -5%, stricter schema): Agent — hermes_fc.jsonl + FULL
//     glaive_v2_all.jsonl. Every <tool_call> MUST pass 4 strict checks:
//       (a) valid JSON.parse, (b) non-empty string "name" + non-null plain object "arguments",
//       (c) zero duplicate JSON keys, (d) "name" matches declared tool in <|system|> if present.
//   - Pillar D (20% = 20.8M tok, +5%): Chat — cleaned OpenHermes-2.5 (oh_chat_clean.jsonl).
//   - Pillar E (10% = 10.4M tok, -5%): STEM — pure oh_stem.jsonl + STEM_RE-filtered cosmopedia.
//     ZERO unfiltered fallback!
//   - Pillar F ( 5% =  5.2M tok): Recall — 16 varied templates, 6 KV/state formats, explicit
//     exact verbatim copy + multi-key disambiguation across 256..1,024 tokens.
//
// Hard build checks: exits non-zero if post_write_leaks > 0 OR wraps > 0 on ANY pillar.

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
const rawV1Dir    = getArg('--raw-v1', '/mnt/nvme2tb/claude/uor-native/data/r4_corpus_v1/raw');
const rawV2Dir    = getArg('--raw-v2', '/mnt/nvme2tb/claude/uor-native/data/r4_corpus_v2/raw');
const rawV3Dir    = getArg('--raw-v3', '/mnt/nvme2tb/claude/uor-native/data/r4_corpus_v3/raw');
const stackDir    = getArg('--stack-dir', '/mnt/nvme2tb/claude/uor-native/data/corpus_p5_raw/stack-smol-xs/data');
const opencodeP   = getArg('--opencode', '/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/data/opencode_pass.jsonl');
const magicoderP  = getArg('--magicoder', '/mnt/nvme2tb/claude/uor-native/data/corpus_p5_raw/magicoder/data-oss_instruct-decontaminated.jsonl');
const cosmoP      = getArg('--cosmo', '/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/data/cosmopedia_sample.jsonl');
const outDir      = getArg('--out-dir', '/mnt/nvme2tb/claude/uor-native/data/r4_corpus_v3');
const targetTotal = Number(getArg('--target-tokens', '104000000'));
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
  if (wordCache.size < 400000) wordCache.set(bpeStr, out);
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

// ---- Strict Recursive-Descent Duplicate JSON Key Detector ----
function hasDuplicateJsonKeys(src) {
  let i = 0;
  const n = src.length;
  const skipWs = () => { while (i < n && src.charCodeAt(i) <= 32) i++; };
  const readStr = () => {
    if (src[i] !== '"') return null;
    i++;
    let out = '';
    while (i < n) {
      const ch = src[i++];
      if (ch === '\\') {
        if (i >= n) return null;
        out += ch + src[i++];
      } else if (ch === '"') {
        return out;
      } else {
        out += ch;
      }
    }
    return null;
  };
  const parseVal = () => {
    skipWs();
    if (i >= n) return false;
    const ch = src[i];
    if (ch === '{') {
      i++;
      const keys = new Set();
      skipWs();
      if (src[i] === '}') { i++; return true; }
      while (i < n) {
        skipWs();
        const k = readStr();
        if (k === null) return false;
        if (keys.has(k)) return false; // DUPLICATE KEY!
        keys.add(k);
        skipWs();
        if (src[i] !== ':') return false;
        i++;
        if (!parseVal()) return false;
        skipWs();
        if (src[i] === ',') { i++; continue; }
        if (src[i] === '}') { i++; return true; }
        return false;
      }
      return false;
    } else if (ch === '[') {
      i++;
      skipWs();
      if (src[i] === ']') { i++; return true; }
      while (i < n) {
        if (!parseVal()) return false;
        skipWs();
        if (src[i] === ',') { i++; continue; }
        if (src[i] === ']') { i++; return true; }
        return false;
      }
      return false;
    } else if (ch === '"') {
      return readStr() !== null;
    } else {
      while (i < n && !',]} \t\r\n'.includes(src[i])) i++;
      return true;
    }
  };
  const ok = parseVal();
  skipWs();
  return !(ok && i === n);
}

// Extract declared tool names from <|system|> block (if any)
function extractDeclaredTools(text) {
  const sysIdx = text.indexOf('<|system|>');
  if (sysIdx < 0) return new Set();
  const nextTurn = text.indexOf('<|user|>', sysIdx);
  const sysBlock = nextTurn >= 0 ? text.slice(sysIdx, nextTurn) : text.slice(sysIdx);
  const names = new Set();
  const re = /"name"\s*:\s*"([^"]+)"/g;
  let m;
  while ((m = re.exec(sysBlock)) !== null) {
    if (m[1].length > 0 && m[1].length < 80) names.add(m[1]);
  }
  return names;
}

// 4 Strict Checks for every <tool_call> block:
//   (a) valid JSON.parse
//   (b) non-empty string "name" AND non-null plain object "arguments"
//   (c) zero duplicate JSON keys in raw object text
//   (d) "name" matches a tool declared in <|system|> (when tools are declared)
function validateToolCallsStrict(text) {
  const declared = extractDeclaredTools(text);
  const re = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/g;
  let m, count = 0;
  while ((m = re.exec(text)) !== null) {
    const raw = m[1].trim();
    if (!raw.startsWith('{') || !raw.endsWith('}')) return -1;
    if (hasDuplicateJsonKeys(raw)) return -1;
    let parsed;
    try { parsed = JSON.parse(raw); } catch { return -1; }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return -1;
    if (typeof parsed.name !== 'string' || parsed.name.trim().length === 0) return -1;
    if (typeof parsed.arguments !== 'object' || parsed.arguments === null || Array.isArray(parsed.arguments)) return -1;
    if (declared.size > 0 && !declared.has(parsed.name)) return -1;
    count++;
  }
  return count;
}

// ---- Dedup & Pillar Containers (V3 Mix: 30/25/10/20/10/5) ----
const seenHashes = new Set();
const seenReasonStems = new Set();
const stats = {
  code:   { target: Math.floor(targetTotal * 0.30), trainTok: 0, valTok: 0, docs: 0, dedup: 0, invalid: 0, contam: 0, train: [], val: [], bareTok: 0, chatTok: 0 },
  reason: { target: Math.floor(targetTotal * 0.25), trainTok: 0, valTok: 0, docs: 0, dedup: 0, invalid: 0, contam: 0, train: [], val: [] },
  agent:  { target: Math.floor(targetTotal * 0.10), trainTok: 0, valTok: 0, docs: 0, dedup: 0, invalid: 0, contam: 0, train: [], val: [] },
  chat:   { target: Math.floor(targetTotal * 0.20), trainTok: 0, valTok: 0, docs: 0, dedup: 0, invalid: 0, contam: 0, train: [], val: [] },
  stem:   { target: Math.floor(targetTotal * 0.10), trainTok: 0, valTok: 0, docs: 0, dedup: 0, invalid: 0, contam: 0, train: [], val: [] },
  recall: { target: Math.floor(targetTotal * 0.05), trainTok: 0, valTok: 0, docs: 0, dedup: 0, invalid: 0, contam: 0, train: [], val: [] },
};
stats.code.target += targetTotal - Object.values(stats).reduce((a, b) => a + b.target, 0);

const splitRng = makeRng(0x20261226n);
function pushDoc(pillar, text, minTok = 20, maxTok = 1536, codeKind = null) {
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
  else {
    st.train.push(ids);
    st.trainTok += ids.length + 2;
    if (pillar === 'code' && codeKind === 'bare') st.bareTok += ids.length + 2;
    if (pillar === 'code' && codeKind === 'chat') st.chatTok += ids.length + 2;
  }
  st.docs++;
  return true;
}

async function readJsonl(p, cb) {
  if (!fs.existsSync(p)) { console.log(`[WARN] missing ${p}`); return; }
  const rl = readline.createInterface({ input: fs.createReadStream(p, 'utf8'), crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line) continue;
    let obj; try { obj = JSON.parse(line); } catch { continue; }
    if (cb(obj) === false) break;
  }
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

function extractBareCodeBlocks(text) {
  const out = [];
  const re = /```[a-zA-Z0-9_+#-]*\n([\s\S]*?)```/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    const code = m[1].trim();
    if (code.length < 80) continue;
    if (/\b(def\s+\w+\s*\(|fn\s+\w+\s*[<(]|function\s+\w+\s*\(|exports\.\w+\s*=|export\s+(?:default\s+)?(?:function|const|class)|class\s+\w+|struct\s+\w+|impl\s+\w+|int\s+\w+\s*\(|void\s+\w+\s*\()/.test(code)) {
      out.push(code);
    }
  }
  return out;
}

const STEM_RE = /\b(algorithm|theorem|proof|matrix|eigenvalue|integral|derivative|compiler|memory|database|kernel|neural|gradient|vector|graph|binary|recursion|quantum|physics|chemistry|thermodynamics|electromagnetic|calculus|probability|statistics|encryption|protocol|architecture|distributed|polynomial|differential|topology|complexity|programming|hardware|circuit|packet|shader|gpu|cpu|molecular|protein|cell|electron|photon|entropy|manifold|algebra)\b/i;

// 16 varied prompt templates, 6 KV/state formats, explicit exact verbatim copy + multi-key disambiguation (256..1024 tok)
function buildRecallDocs() {
  const rng = makeRng(0x524543414C4C03n);
  const vars = ['alpha', 'beta', 'gamma', 'delta', 'sigma', 'omega', 'theta', 'lambda', 'kappa', 'zeta',
                'nodeA', 'nodeB', 'bufX', 'bufY', 'acc0', 'acc1', 'regP', 'regQ', 'idxM', 'idxN',
                'rate', 'gain', 'bias', 'norm', 'seed', 'mask', 'port', 'slot', 'rank', 'head'];
  const mods = ['core', 'net', 'io', 'vm', 'ast', 'cfg', 'opt', 'mem', 'log', 'api', 'sec', 'db'];
  const regions = ['us-e', 'us-w', 'eu-w', 'eu-c', 'ap-n', 'ap-s'];
  const qTemplates = [
    (k) => `What exact value is assigned to ${k}?`,
    (k) => `Look up the entry for "${k}" above and return only its exact token/value.`,
    (k) => `Retrieve the stored value for key ${k}.`,
    (k) => `From the records above, what is ${k} set to?`,
    (k) => `Report the exact value associated with ${k} (no extra text).`,
    (k) => `Check earlier entries: ${k} = ?`,
    (k) => `Question: Which value was bound to ${k}?`,
    (k) => `Identify the literal value of ${k} from the context above.`,
    (k) => `Find ${k} in the log/config above and copy its value verbatim.`,
    (k) => `State the exact string assigned to ${k}.`,
    (k) => `What value appears right after ${k}?`,
    (k) => `Please extract the exact value of field ${k}.`,
    (k) => `Copy character-for-character the value stored under ${k}.`,
    (k) => `Return only the literal string for ${k}, ignoring similar keys.`,
    (k) => `Verbatim lookup: ${k} -> ?`,
    (k) => `Without guessing or rounding, output the exact value of ${k}.`,
  ];
  let idx = 0;
  while (stats.recall.trainTok < stats.recall.target || stats.recall.valTok < valPerPillar) {
    const mode = idx++ % 6;
    const lines = [];
    if (mode === 0) {
      // Multi-hop variable mutation
      const state = new Map();
      const kCount = 8 + rng.int(6);
      const chosen = [];
      for (let i = 0; i < kCount; i++) {
        const v = vars[(i * 3 + rng.int(vars.length)) % vars.length] + '_' + i;
        const val = rng.int(90) + 10;
        state.set(v, val); chosen.push(v);
        lines.push(`let ${v} = ${val};`);
      }
      const steps = 20 + rng.int(22);
      for (let s = 0; s < steps; s++) {
        const a = chosen[rng.int(chosen.length)];
        const op = rng.int(4);
        if (op === 0) { const d = rng.int(19) + 1; state.set(a, state.get(a) + d); lines.push(`${a} = ${a} + ${d}; // tick ${s}`); }
        else if (op === 1) { const d = rng.int(11) + 1; state.set(a, state.get(a) - d); lines.push(`${a} = ${a} - ${d}; // tick ${s}`); }
        else { const b = chosen[rng.int(chosen.length)]; lines.push(`// heartbeat phase=${s % 7} host=${mods[s % mods.length]} saw=${b} crc=${rng.int(90000) + 10000}`); }
      }
      const q1 = chosen[rng.int(chosen.length)];
      const q2 = chosen[(chosen.indexOf(q1) + 1) % chosen.length];
      lines.push(`\n<|user|>\nAfter all mutations, give the final values of ${q1} and ${q2} and their sum.`);
      lines.push(`<|assistant|>\n${q1}=${state.get(q1)}, ${q2}=${state.get(q2)}, sum=${state.get(q1) + state.get(q2)}`);
    } else if (mode === 1) {
      // Cross-file symbol dependency lookup
      const nFiles = 14 + rng.int(14);
      const defs = [];
      for (let f = 0; f < nFiles; f++) {
        const mod = mods[f % mods.length] + f;
        const fn = `fn_${rng.int(899) + 100}_${f}`;
        const ret = rng.int(900) + 100;
        const dep = f > 0 ? defs[rng.int(f)].fn : 'base_val';
        defs.push({ file: `src/${mod}/module.ts`, fn, ret, dep });
        lines.push(`// file: src/${mod}/module.ts\nexport function ${fn}(x: number) { const ref = "${dep}"; return x + ${ret}; }`);
      }
      const pick = defs[rng.int(Math.floor(nFiles * 0.55))];
      lines.push(`\n<|user|>\nWhich file defines ${pick.fn}, what does ref reference, and what integer is added?`);
      lines.push(`<|assistant|>\nFile: ${pick.file}\nref: ${pick.dep}\nconstant: ${pick.ret}`);
    } else if (mode === 2) {
      // Config-style needle recall with near-miss distractor keys (exact-copy!)
      const nPairs = 24 + rng.int(24);
      const pairs = [];
      const baseMod = mods[rng.int(mods.length)];
      const baseVar = vars[rng.int(vars.length)];
      for (let i = 0; i < nPairs; i++) {
        const nearMiss = (i < 6);
        const key = nearMiss ? `cfg_${baseMod}_${baseVar}_${i}` : `cfg_${mods[i % mods.length]}_${vars[i % vars.length]}_${i}`;
        const val = `tok_${(rng.next() & 0xffffffn).toString(16).padStart(6, '0')}`;
        pairs.push([key, val]);
        lines.push(`[config] ${key} = ${val} (region=${regions[i % regions.length]}, ttl=${60 + (i % 7) * 30}s)`);
      }
      const q = pairs[rng.int(Math.min(6, pairs.length))];
      const tmpl = qTemplates[rng.int(qTemplates.length)];
      lines.push(`\n<|user|>\n${tmpl(q[0])}\n<|assistant|>\n${q[1]}`);
    } else if (mode === 3) {
      // JSON / ENV records needle recall
      const nPairs = 22 + rng.int(22);
      const pairs = [];
      const isJson = (rng.int(2) === 0);
      for (let i = 0; i < nPairs; i++) {
        const key = `${mods[i % mods.length].toUpperCase()}_${vars[i % vars.length].toUpperCase()}_${i}`;
        const val = `v_${(rng.next() & 0xffffffn).toString(16).padStart(6, '0')}`;
        pairs.push([key, val]);
        if (isJson) lines.push(`{"id":${i},"key":"${key}","value":"${val}","zone":"${regions[i % regions.length]}","ok":true}`);
        else lines.push(`export ${key}="${val}" # svc=${mods[i % mods.length]} shard=${i % 16}`);
      }
      const q = pairs[rng.int(Math.floor(nPairs * 0.45))];
      const tmpl = qTemplates[rng.int(qTemplates.length)];
      lines.push(`\n<|user|>\n${tmpl(q[0])}\n<|assistant|>\n${q[1]}`);
    } else if (mode === 4) {
      // Structured log recall
      const nPairs = 22 + rng.int(22);
      const pairs = [];
      for (let i = 0; i < nPairs; i++) {
        const key = `k_${vars[i % vars.length]}_${rng.int(90) + 10}_${i}`;
        const val = `id_${(rng.next() & 0xfffffn).toString(16).padStart(5, '0')}`;
        pairs.push([key, val]);
        lines.push(`2026-12-${String(1 + (i % 28)).padStart(2, '0')}T0${i % 10}:${String((i * 7) % 60).padStart(2, '0')}:00Z INFO [${mods[i % mods.length]}] bound ${key}=${val} latency_ms=${1 + (i % 35)}`);
      }
      const q = pairs[rng.int(Math.floor(nPairs * 0.45))];
      const tmpl = qTemplates[rng.int(qTemplates.length)];
      lines.push(`\n<|user|>\n${tmpl(q[0])}\n<|assistant|>\n${q[1]}`);
    } else {
      // Multi-key hex-digest disambiguation + exact verbatim copy
      const nPairs = 20 + rng.int(20);
      const pairs = [];
      for (let i = 0; i < nPairs; i++) {
        const key = `sha_${mods[i % mods.length]}_${i}`;
        const val = `${(rng.next() & 0xffffffffn).toString(16).padStart(8, '0')}`;
        pairs.push([key, val]);
        lines.push(`digest[${key}] = 0x${val}; // verify=ok slot=${i % 8}`);
      }
      const i1 = rng.int(Math.floor(nPairs * 0.4));
      const i2 = i1 + 1 + rng.int(Math.max(1, Math.floor(nPairs * 0.35)));
      const p1 = pairs[i1], p2 = pairs[Math.min(i2, pairs.length - 1)];
      lines.push(`\n<|user|>\nCopy verbatim the exact hex values for ${p1[0]} and ${p2[0]}.`);
      lines.push(`<|assistant|>\n${p1[0]}=0x${p1[1]}\n${p2[0]}=0x${p2[1]}`);
    }
    pushDoc('recall', lines.join('\n'), 180, 1536);
  }
}

async function main() {
  console.log(`[R4-CORPUS-V3] Building targetTotal=${targetTotal} tok, valPerPillar=${valPerPillar} tok`);
  console.log(`[DENYLIST] ${heldoutTasks.length} held-out tasks loaded`);

  const codeHalfBare = Math.floor(stats.code.target * 0.50);

  // ---- Pillar A1: Bare Standalone Code (50% of Code = 15.6M tok) ----
  console.log('[A1] Loading bare standalone code (stack-smol-xs + fenced blocks from magicoder/opencode/oh_code)...');
  for (const lang of ['python', 'rust', 'javascript', 'typescript', 'c']) {
    const p = path.join(stackDir, lang, 'data.json');
    await readJsonl(p, (obj) => {
      if (stats.code.bareTok >= codeHalfBare) return false;
      if (!obj.content) return true;
      return pushDoc('code', obj.content.trim(), 24, 1400, 'bare');
    });
  }
  await readJsonl(magicoderP, (obj) => {
    if (stats.code.bareTok >= codeHalfBare) return false;
    if (!obj.solution) return true;
    for (const blk of extractBareCodeBlocks(obj.solution)) {
      if (stats.code.bareTok >= codeHalfBare) return false;
      pushDoc('code', blk, 24, 1400, 'bare');
    }
    return true;
  });
  await readJsonl(opencodeP, (obj) => {
    if (stats.code.bareTok >= codeHalfBare) return false;
    if (!obj.solution) return true;
    for (const blk of extractBareCodeBlocks(obj.solution)) {
      if (stats.code.bareTok >= codeHalfBare) return false;
      pushDoc('code', blk, 24, 1400, 'bare');
    }
    return true;
  });
  await readJsonl(path.join(rawV2Dir, 'oh_code.jsonl'), (obj) => {
    if (stats.code.bareTok >= codeHalfBare) return false;
    const convs = obj.conversations;
    if (!Array.isArray(convs)) return true;
    for (const m of convs) {
      const role = (m.from || m.role || '').toLowerCase();
      if (role !== 'gpt' && role !== 'assistant') continue;
      for (const blk of extractBareCodeBlocks(m.value ?? m.content ?? '')) {
        if (stats.code.bareTok >= codeHalfBare) return false;
        pushDoc('code', blk, 24, 1400, 'bare');
      }
    }
    return true;
  });

  // ---- Pillar A2: Chat-Formatted Coding & Debugging (50% of Code = 15.6M tok) ----
  console.log('[A2] Loading chat-formatted coding/debugging (Magicoder + OpenCodeInstruct + oh_code)...');
  await readJsonl(magicoderP, (obj) => {
    if (stats.code.trainTok >= stats.code.target && stats.code.valTok >= valPerPillar) return false;
    if (!obj.problem || !obj.solution) return true;
    const lang = (obj.lang || 'code').toLowerCase();
    return pushDoc('code', `<|user|>\n[${lang}] ${obj.problem.trim()}\n<|assistant|>\n${obj.solution.trim()}`, 24, 1400, 'chat');
  });
  await readJsonl(opencodeP, (obj) => {
    if (stats.code.trainTok >= stats.code.target && stats.code.valTok >= valPerPillar) return false;
    if (!obj.problem || !obj.solution) return true;
    return pushDoc('code', `<|user|>\n${obj.problem.trim()}\n<|assistant|>\n${obj.solution.trim()}`, 24, 1400, 'chat');
  });
  await readJsonl(path.join(rawV2Dir, 'oh_code.jsonl'), (obj) => {
    if (stats.code.trainTok >= stats.code.target && stats.code.valTok >= valPerPillar) return false;
    const doc = formatConv(obj.conversations);
    if (!doc) { stats.code.invalid++; return true; }
    return pushDoc('code', doc, 24, 1400, 'chat');
  });
  console.log(`[A DONE] bareTok=${stats.code.bareTok} chatTok=${stats.code.chatTok} total=${stats.code.trainTok}/${stats.code.target}`);

  // ---- Pillar B: Full Stem-Deduped MetaMathQA + CoT Reasoning (25% = 26.0M tok) ----
  console.log('[B] Loading oh_reason + FULL stem-deduplicated metamath_all.jsonl...');
  await readJsonl(path.join(rawV2Dir, 'oh_reason.jsonl'), (obj) => {
    const doc = formatConv(obj.conversations);
    if (!doc) { stats.reason.invalid++; return true; }
    return pushDoc('reason', doc, 32, 1200);
  });
  const mmPath = fs.existsSync(path.join(rawV3Dir, 'metamath_all.jsonl'))
    ? path.join(rawV3Dir, 'metamath_all.jsonl')
    : path.join(rawV1Dir, 'metamath_80k.jsonl');
  await readJsonl(mmPath, (obj) => {
    if (!obj.query || !obj.response) return true;
    const qNorm = obj.query.trim().toLowerCase().replace(/\s+/g, ' ').slice(0, 100);
    if (seenReasonStems.has(qNorm)) { stats.reason.dedup++; return true; }
    const resp = obj.response.trim();
    const mAns = resp.match(/The answer is:\s*([^\n.]+)/i);
    if (!mAns) { stats.reason.invalid++; return true; }
    seenReasonStems.add(qNorm);
    const ans = mAns[1].trim();
    return pushDoc('reason', `<|user|>\n${obj.query.trim()}\n<|assistant|>\n<think>\n${resp}\n</think>\nFinal Answer: ${ans}`, 24, 1200);
  });

  // ---- Pillar C: Agentic Tool-Use (4 Strict Schema Checks, 10% = 10.4M tok) ----
  console.log('[C] Loading Hermes FC + FULL Glaive v2 (4-check strict JSON/schema/dup-key/declared-tool validation)...');
  await readJsonl(path.join(rawV1Dir, 'hermes_fc.jsonl'), (obj) => {
    const conv = formatConv(obj.conversations);
    if (!conv) { stats.agent.invalid++; return true; }
    if (conv.includes('<tool_call>') && validateToolCallsStrict(conv) <= 0) { stats.agent.invalid++; return true; }
    return pushDoc('agent', conv, 32, 1536);
  });
  const glPath = fs.existsSync(path.join(rawV3Dir, 'glaive_v2_all.jsonl'))
    ? path.join(rawV3Dir, 'glaive_v2_all.jsonl')
    : path.join(rawV1Dir, 'glaive_v2_40k.jsonl');
  await readJsonl(glPath, (obj) => {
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
    if (doc.includes('<tool_call>') && validateToolCallsStrict(doc) <= 0) { stats.agent.invalid++; return true; }
    return pushDoc('agent', doc, 32, 1536);
  });

  // ---- Pillar D: Clean Multi-Turn Chat (20% = 20.8M tok) ----
  console.log('[D] Loading cleaned OpenHermes-2.5 chat (oh_chat_clean.jsonl)...');
  await readJsonl(path.join(rawV2Dir, 'oh_chat_clean.jsonl'), (obj) => {
    const doc = formatConv(obj.conversations);
    if (!doc) { stats.chat.invalid++; return true; }
    return pushDoc('chat', doc, 24, 1400);
  });

  // ---- Pillar E: Pure STEM/CS (10% = 10.4M tok, ZERO unfiltered fallback!) ----
  console.log('[E] Loading pure STEM/CS (oh_stem.jsonl + strictly STEM_RE-filtered Cosmopedia)...');
  await readJsonl(path.join(rawV2Dir, 'oh_stem.jsonl'), (obj) => {
    const doc = formatConv(obj.conversations);
    if (!doc) { stats.stem.invalid++; return true; }
    return pushDoc('stem', doc, 32, 1400);
  });
  await readJsonl(cosmoP, (obj) => {
    const txt = (obj.text || '').trim();
    if (!STEM_RE.test(txt)) return true;
    return pushDoc('stem', txt, 40, 1400);
  });

  // ---- Pillar F: Exact-Copy Multi-Key Disambiguation Recall (5% = 5.2M tok) ----
  console.log('[F] Generating 16-template 6-format exact-copy recall docs...');
  buildRecallDocs();

  // ---- Shuffle & Interleave Exact 6-Pillar Mix ----
  const mixRng = makeRng(0xCAFEBABE2028n);
  for (const k of Object.keys(stats)) {
    mixRng.shuffle(stats[k].train);
    mixRng.shuffle(stats[k].val);
    console.log(`[PILLAR ${k.toUpperCase()}] docs=${stats[k].docs} trainTok=${stats[k].trainTok}/${stats[k].target} valTok=${stats[k].valTok} dedup=${stats[k].dedup} invalid=${stats[k].invalid} contam=${stats[k].contam}`);
  }

  function makeUortBuf(u16Arr) {
    const hdr = Buffer.alloc(64, 0);
    hdr.write('UORT', 0, 'ascii');
    hdr.writeUInt32LE(1, 4);
    hdr.writeBigUInt64LE(BigInt(u16Arr.length), 8);
    hdr.writeBigUInt64LE(32768n, 16);
    return Buffer.concat([hdr, Buffer.from(u16Arr.buffer, u16Arr.byteOffset, u16Arr.byteLength)]);
  }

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

  const keys = Object.keys(stats);
  const cursors = Object.fromEntries(keys.map((k) => [k, 0]));
  const emitted = Object.fromEntries(keys.map((k) => [k, 0]));
  const shares  = Object.fromEntries(keys.map((k) => [k, stats[k].target / targetTotal]));
  const trainU16 = new Uint16Array(targetTotal);
  let pos = 0, wraps = Object.fromEntries(keys.map((k) => [k, 0]));
  while (pos < targetTotal) {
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
  console.log(`[AUDIT] Scanning decoded ${pos} train tokens for held-out leaks...`);
  let postLeaks = 0;
  const stride = 200000, overlap = 256;
  for (let s = 0; s < trainU16.length; s += stride) {
    const e = Math.min(trainU16.length, s + stride + overlap);
    const txt = decodeRange(trainU16, s, e);
    if (isContaminated(txt)) postLeaks++;
  }
  console.log(`[AUDIT] post_write_leaks=${postLeaks}`);

  const outU16 = path.join(outDir, 'r4_corpus_v3_104m.tokens.u16');
  const buf = makeUortBuf(trainU16);
  fs.writeFileSync(outU16, buf);
  const sha = crypto.createHash('sha256').update(buf).digest('hex');

  const manifest = {
    name: 'R4-Corpus-v3',
    tokenizer: tokPath,
    target_tokens: targetTotal,
    written_tokens: pos,
    train_u16: outU16,
    train_sha256: sha,
    post_write_leaks: postLeaks,
    code_bare_tokens: stats.code.bareTok,
    code_chat_tokens: stats.code.chatTok,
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
  let anyWrap = false;
  for (const k of keys) {
    const p = manifest.pillars[k];
    console.log(`  ${k.padEnd(7)} emitted=${p.emitted_tokens} (${p.emitted_pct}%) unique=${p.unique_train_tokens} wraps=${p.wraps}`);
    if (p.wraps > 0) anyWrap = true;
  }
  if (postLeaks !== 0) {
    console.error('FATAL: Contamination detected in post-write audit!');
    process.exit(2);
  }
  if (anyWrap) {
    console.error('FATAL: One or more pillars wrapped (insufficient unique tokens)!');
    process.exit(3);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
