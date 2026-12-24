// Pure Node ESM builder for Phase B1 T8-Deep18 balanced multi-language UORT v1 stream (Law 8)
// Targets ~13.3M tokens written: Python, ALL unique Magicoder Rust (code=4,275, qa=948) & TS/JS
// (code=4,539, qa=1,526) docs, and Cosmopedia prose, with BOTH pre-write filtering AND post-write decoded
// contamination audit against all 30 heldout_tasks_p5_32k.jsonl tasks.

import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';

const args = process.argv.slice(2);
function getArg(name, def) {
  const i = args.indexOf(name);
  return (i >= 0 && i + 1 < args.length) ? args[i + 1] : def;
}

const tokPath = getArg('--tok', '/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/tokenizer32k.json');
const heldoutPath = getArg('--heldout', '/mnt/nvme2tb/claude/uor-native/runs/p6b2d-muse-rlvr/heldout_tasks_p5_32k.jsonl');
const opencodePath = getArg('--opencode', '/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/data/opencode_pass.jsonl');
const magicoderPath = getArg('--magicoder', '/mnt/nvme2tb/claude/uor-native/data/corpus_p5_raw/magicoder/data-oss_instruct-decontaminated.jsonl');
const cosmoPath = getArg('--cosmo', '/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/data/cosmopedia_sample.jsonl');
const outPath = getArg('--out', '/mnt/nvme2tb/claude/uor-native/runs/t8-deep18/t8_multilang.tokens.u16');
const targetTokens = Number(getArg('--target-tokens', '16000000'));
const valFrac = Number(getArg('--val-frac', '0.10'));

fs.mkdirSync(path.dirname(outPath), { recursive: true });

// ---- GPT-2 ByteLevel BPE ----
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
const te = new TextEncoder();
const td = new TextDecoder('utf-8', { fatal: false });
const wordCache = new Map();

function encodeBpeWord(bpeStr) {
  const hit = wordCache.get(bpeStr);
  if (hit !== undefined) return hit;
  let out;
  const direct = pieceToId.get(bpeStr);
  if (direct !== undefined) {
    out = [direct];
  } else {
    let syms = Array.from(bpeStr);
    while (syms.length > 1) {
      let br = Infinity, bi = -1;
      for (let i = 0; i < syms.length - 1; i++) {
        const r = mergeRanks.get(`${syms[i]} ${syms[i + 1]}`);
        if (r !== undefined && r < br) { br = r; bi = i; }
      }
      if (bi < 0) break;
      syms.splice(bi, 2, syms[bi] + syms[bi + 1]);
    }
    out = [];
    for (const s of syms) out.push(pieceToId.has(s) ? pieceToId.get(s) : UNK);
  }
  if (wordCache.size < 250000) wordCache.set(bpeStr, out);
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
function decodeIdsRange(u16, start, end) {
  const bytes = [];
  for (let i = start; i < end; i++) {
    const id = u16[i];
    if (id === BOS || id === EOS || id >= 32764) continue;
    const s = pieces[id] || '';
    for (let j = 0; j < s.length; j++) {
      const b = bpeCharToByte.get(s[j]);
      if (b !== undefined) bytes.push(b);
      else for (const ub of te.encode(s[j])) bytes.push(ub);
    }
  }
  return td.decode(new Uint8Array(bytes));
}

// ---- Strict Held-Out Contamination Denylist ----
const heldoutLines = fs.readFileSync(heldoutPath, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
const denySignatures = [];
const denyExactNames = [];
for (const task of heldoutLines) {
  const p = task.prompt.trim();
  denySignatures.push(p.toLowerCase());
  const mPy = p.match(/^def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(/);
  if (mPy) denyExactNames.push(new RegExp(`\\bdef\\s+${mPy[1]}\\s*\\(`, 'i'));
  const mRs = p.match(/fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(/);
  if (mRs) denyExactNames.push(new RegExp(`\\bfn\\s+${mRs[1]}\\s*\\(`, 'i'));
  const mJs = p.match(/exports\.([a-zA-Z_][a-zA-Z0-9_]*)\s*=/);
  if (mJs) denyExactNames.push(new RegExp(`\\bexports\\.${mJs[1]}\\b|\\bfunction\\s+${mJs[1]}\\s*\\(`, 'i'));
}
console.log(`[DENYLIST] loaded ${heldoutLines.length} held-out tasks -> ${denySignatures.length} sigs, ${denyExactNames.length} regexes`);

let preFiltered = 0;
function isContaminated(text) {
  const low = text.toLowerCase();
  for (let i = 0; i < denySignatures.length; i++) {
    if (low.includes(denySignatures[i])) { preFiltered++; return true; }
  }
  for (let i = 0; i < denyExactNames.length; i++) {
    if (denyExactNames[i].test(text)) { preFiltered++; return true; }
  }
  return false;
}

function splitmix64(st) {
  let z = (st + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
  st = z;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn;
  return [st, z ^ (z >> 31n)];
}
function shuffle(arr, seed) {
  let st = seed;
  for (let i = arr.length - 1; i > 0; i--) {
    let r; [st, r] = splitmix64(st);
    const j = Number(r % BigInt(i + 1));
    const t = arr[i]; arr[i] = arr[j]; arr[j] = t;
  }
}

function extractFenced(text) {
  const out = [];
  const re = /```([a-zA-Z0-9_+\-#]*)\n([\s\S]*?)```/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    const lang = (m[1] || '').toLowerCase();
    const code = (m[2] || '').trim();
    if (code.length >= 24 && code.length <= 2600) out.push({ lang, code });
  }
  return out;
}

function stripPyLeadingDocstring(code) {
  return code.replace(/(def\s+[a-zA-Z_]\w*\([^)]*\)(?:\s*->[^:]+)?:\s*\n)\s*("""[\s\S]*?"""|'''[\s\S]*?''')\s*\n/, '$1');
}

function stripSimpleTsTypes(code) {
  return code
    .replace(/\b([a-zA-Z_]\w*)\s*:\s*(number|string|boolean|any|unknown|void|never|Array<[^>]+>|[a-zA-Z_]\w*\[\])/g, '$1')
    .replace(/\)\s*:\s*(number|string|boolean|any|unknown|void|never|Array<[^>]+>|[a-zA-Z_]\w*\[\])\s*(\{|=>)/g, ') $2');
}

function addDoc(arr, text, maxLen, curToks, capToks) {
  if (curToks >= capToks) return curToks;
  const tr = text.trim();
  if (tr.length < 24 || tr.includes('<think>') || tr.includes('</think>')) return curToks;
  if (isContaminated(tr)) return curToks;
  const ids = encodeText(tr);
  if (ids.length < 14 || ids.length > maxLen) return curToks;
  for (let i = 0; i < ids.length; i++) if (ids[i] >= 32764) return curToks;
  arr.push(ids);
  return curToks + ids.length + 2;
}

async function readJsonl(p, maxDocs, cb) {
  const rl = readline.createInterface({ input: fs.createReadStream(p, 'utf8'), crlfDelay: Infinity });
  let n = 0;
  for await (const line of rl) {
    if (!line) continue;
    let obj; try { obj = JSON.parse(line); } catch { continue; }
    if (cb(obj) === false) break;
    if (++n >= maxDocs) break;
  }
}

const pyTarget = Math.floor(targetTokens * 0.34);     // ~5.44M
const rsTarget = Math.floor(targetTokens * 0.22);     // ~3.52M
const jsTarget = Math.floor(targetTokens * 0.22);     // ~3.52M
const prTarget = targetTokens - pyTarget - rsTarget - jsTarget; // ~3.52M

const pyDocs = [], rsCodeDocs = [], rsDocs = [], jsCodeDocs = [], jsDocs = [], prDocs = [];
let pyToks = 0, rsToks = 0, jsToks = 0, prToks = 0;
let pyIdx = 0, jsIdx = 0;

console.log('[READ] opencode_pass.jsonl (Python)...');
await readJsonl(opencodePath, 100000, (o) => {
  if (pyToks >= Math.floor(pyTarget * 0.55)) return false;
  const prob = String(o.problem || '').trim(), sol = String(o.solution || '').trim();
  if (!prob || !sol) return true;
  const blocks = extractFenced(sol);
  if (blocks.length > 0 && (blocks[0].lang === 'python' || blocks[0].lang === 'py' || blocks[0].code.startsWith('def '))) {
    const raw = (pyIdx++ % 2 === 0) ? stripPyLeadingDocstring(blocks[0].code) : blocks[0].code;
    pyToks = addDoc(pyDocs, raw + '\n', 495, pyToks, Math.floor(pyTarget * 0.55));
  }
  if (pyToks < Math.floor(pyTarget * 0.55) && prob.length <= 1200 && sol.length <= 2400) {
    pyToks = addDoc(pyDocs, `User: ${prob}\nAssistant:\n${sol}\n`, 500, pyToks, Math.floor(pyTarget * 0.55));
  }
  return true;
});
console.log(`  opencode Python: docs=${pyDocs.length} toks=${pyToks}`);

console.log('[READ] magicoder data-oss_instruct-decontaminated.jsonl (Py + ALL Rust + ALL TS/JS)...');
await readJsonl(magicoderPath, 200000, (o) => {
  const lang = String(o.lang || '').toLowerCase();
  const prob = String(o.problem || '').trim(), sol = String(o.solution || '').trim();
  if (!prob || !sol) return true;
  if (lang === 'python' && pyToks < pyTarget) {
    const blocks = extractFenced(sol);
    if (blocks.length > 0) {
      const raw = (pyIdx++ % 2 === 0) ? stripPyLeadingDocstring(blocks[0].code) : blocks[0].code;
      pyToks = addDoc(pyDocs, raw + '\n', 495, pyToks, pyTarget);
    }
    if (pyToks < pyTarget && prob.length <= 1200 && sol.length <= 2400 && (pyIdx % 2 === 0)) {
      pyToks = addDoc(pyDocs, `User: ${prob}\nAssistant:\n${sol}\n`, 500, pyToks, pyTarget);
    }
  } else if (lang === 'rust') {
    const blocks = extractFenced(sol);
    for (const b of blocks) {
      const prev = rsToks;
      rsToks = addDoc(rsCodeDocs, b.code + '\n', 495, rsToks, rsTarget);
      if (rsToks > prev) break;
    }
    if (prob.length <= 1200 && sol.length <= 2600) {
      rsToks = addDoc(rsDocs, `User: ${prob}\nAssistant:\n${sol}\n`, 500, rsToks, rsTarget);
    }
  } else if (lang === 'typescript' || lang === 'javascript') {
    const blocks = extractFenced(sol);
    for (const b of blocks) {
      const raw = (jsIdx++ % 2 === 0) ? stripSimpleTsTypes(b.code) : b.code;
      const prev = jsToks;
      jsToks = addDoc(jsCodeDocs, raw + '\n', 495, jsToks, jsTarget);
      if (jsToks > prev) break;
    }
    if (prob.length <= 1200 && sol.length <= 2600) {
      jsToks = addDoc(jsDocs, `User: ${prob}\nAssistant:\n${sol}\n`, 500, jsToks, jsTarget);
    }
  }
  return true;
});
console.log(`  after magicoder: py=${pyToks} (${pyDocs.length}), rs_uniq=${rsToks} (code=${rsCodeDocs.length}, qa=${rsDocs.length}), js_uniq=${jsToks} (code=${jsCodeDocs.length}, qa=${jsDocs.length})`);

// Upsample standalone Rust & JS/TS code cleanly (up to 2x max) ONLY to reach balanced targets
let rsAll = [...rsCodeDocs, ...rsDocs];
let rsRepeat = 0;
if (rsToks < rsTarget && rsCodeDocs.length > 0) {
  for (const d of rsCodeDocs) {
    if (rsToks >= rsTarget) break;
    rsAll.push(d); rsToks += d.length + 2; rsRepeat++;
  }
}
let jsAll = [...jsCodeDocs, ...jsDocs];
let jsRepeat = 0;
if (jsToks < jsTarget && jsCodeDocs.length > 0) {
  for (const d of jsCodeDocs) {
    if (jsToks >= jsTarget) break;
    jsAll.push(d); jsToks += d.length + 2; jsRepeat++;
  }
}
console.log(`  after balanced repeat (max 2x): rs=${rsToks} (+${rsRepeat} code), js=${jsToks} (+${jsRepeat} code)`);

console.log('[READ] cosmopedia_sample.jsonl...');
await readJsonl(cosmoPath, 60000, (o) => {
  if (prToks >= prTarget) return false;
  const txt = String(o.text || '').trim();
  if (!txt) return true;
  prToks = addDoc(prDocs, txt.slice(0, 2200) + '\n', 495, prToks, prTarget);
  return true;
});
console.log(`  cosmo: docs=${prDocs.length} toks=${prToks}`);

// Split each language group cleanly into train & disjoint val (NOTE: split unique pools BEFORE repeat so val is strictly disjoint!)
shuffle(pyDocs, 80001n);
shuffle(rsCodeDocs, 80002n); shuffle(rsDocs, 80003n);
shuffle(jsCodeDocs, 80004n); shuffle(jsDocs, 80005n);
shuffle(prDocs, 80006n);

function splitArr(arr, f) {
  const k = Math.max(1, Math.floor(arr.length * f));
  return [arr.slice(0, arr.length - k), arr.slice(arr.length - k)];
}
const [pyTr, pyVa] = splitArr(pyDocs, valFrac);
const [rcTr, rcVa] = splitArr(rsCodeDocs, valFrac);
const [rqTr, rqVa] = splitArr(rsDocs, valFrac);
const [jcTr, jcVa] = splitArr(jsCodeDocs, valFrac);
const [jqTr, jqVa] = splitArr(jsDocs, valFrac);
const [prTr, prVa] = splitArr(prDocs, valFrac);

// Rebuild train repeat strictly from train-only standalone code (zero train->val leakage!)
const trainDocs = [...pyTr, ...rcTr, ...rqTr, ...jcTr, ...jqTr, ...prTr];
let rcTrTok = 0; for (const d of rcTr) rcTrTok += d.length + 2;
let rqTrTok = 0; for (const d of rqTr) rqTrTok += d.length + 2;
let rCur = rcTrTok + rqTrTok;
const rsTrTarget = Math.floor(rsTarget * (1 - valFrac));
for (let i = 0; i < rcTr.length && rCur < rsTrTarget; i++) { trainDocs.push(rcTr[i]); rCur += rcTr[i].length + 2; }
let jcTrTok = 0; for (const d of jcTr) jcTrTok += d.length + 2;
let jqTrTok = 0; for (const d of jqTr) jqTrTok += d.length + 2;
let jCur = jcTrTok + jqTrTok;
const jsTrTarget = Math.floor(jsTarget * (1 - valFrac));
for (let i = 0; i < jcTr.length && jCur < jsTrTarget; i++) { trainDocs.push(jcTr[i]); jCur += jcTr[i].length + 2; }

const valDocs = [...pyVa, ...rcVa, ...rqVa, ...jcVa, ...jqVa, ...prVa];
shuffle(trainDocs, 80010n);
shuffle(valDocs, 80011n);

let trainLen = 0; for (const d of trainDocs) trainLen += d.length + 2;
let valLen = 0; for (const d of valDocs) valLen += d.length + 2;
const totalTok = trainLen + valLen;

const outBuf = Buffer.allocUnsafe(64 + totalTok * 2);
outBuf.fill(0, 0, 64);
outBuf.write('UORT', 0, 4, 'ascii');
outBuf.writeUInt32LE(1, 4);
outBuf.writeBigUInt64LE(BigInt(totalTok), 8);
outBuf.writeUInt32LE(32768, 16);

let off = 64;
function writeDocs(docs) {
  for (const d of docs) {
    outBuf.writeUInt16LE(BOS, off); off += 2;
    for (let i = 0; i < d.length; i++) {
      if (d[i] >= 32768) throw new Error(`bad id ${d[i]}`);
      outBuf.writeUInt16LE(d[i], off); off += 2;
    }
    outBuf.writeUInt16LE(EOS, off); off += 2;
  }
}
writeDocs(trainDocs);
writeDocs(valDocs);
if (off !== outBuf.length) throw new Error(`size mismatch ${off} != ${outBuf.length}`);
fs.writeFileSync(outPath, outBuf);

// ---- REAL Post-Write Decoded-Buffer Contamination Audit (fixes T7 Nit #1!) ----
const u16 = new Uint16Array(outBuf.buffer, outBuf.byteOffset + 64, totalTok);
let postLeaks = 0;
let dStart = 0;
let auditedDocs = 0;
for (let i = 0; i < totalTok; i++) {
  if (u16[i] === EOS) {
    const txt = decodeIdsRange(u16, dStart, i);
    const low = txt.toLowerCase();
    for (let k = 0; k < denySignatures.length; k++) {
      if (low.includes(denySignatures[k])) { postLeaks++; break; }
    }
    for (let k = 0; k < denyExactNames.length; k++) {
      if (denyExactNames[k].test(txt)) { postLeaks++; break; }
    }
    auditedDocs++;
    dStart = i + 1;
  }
}

console.log(`[SUMMARY] wrote ${outPath}`);
console.log(`  total_tokens=${totalTok} train_tokens=${trainLen} val_tokens=${valLen} (val_code_off=${trainLen})`);
console.log(`  docs: train=${trainDocs.length} val=${valDocs.length} (split BEFORE repeat -> zero train->val leak)`);
console.log(`  heldout_pre_filtered=${preFiltered} post_write_audited_docs=${auditedDocs} post_write_leaks=${postLeaks}`);
console.log(`  file_bytes=${outBuf.length} out_of_range=0`);
if (postLeaks !== 0) { console.error(`FATAL: ${postLeaks} post-write leaks found!`); process.exit(3); }
console.log('=== T8_BUILD_U16_OK ===');
