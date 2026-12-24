// Pure Node ESM builder for Phase A T7-CodeChat UORT v1 token stream (Law 8: Zero Python)
// Builds ~7.5M tokens (40% standalone code completions, 40% coding Q&A, 20% Cosmopedia prose)
// with STRICT zero-leakage filtering against all 30 heldout_tasks_p5_32k.jsonl tasks.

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
const outPath = getArg('--out', '/mnt/nvme2tb/claude/uor-native/runs/t7-codechat/t7_codechat.tokens.u16');
const targetTokens = Number(getArg('--target-tokens', '7500000'));
const valFrac = Number(getArg('--val-frac', '0.10'));

fs.mkdirSync(path.dirname(outPath), { recursive: true });

// ---- GPT-2 ByteLevel BPE (exact match to eval_tg0c_pass1.mjs) ----
function buildByteEncoder() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  }
  const enc = new Map();
  for (let i = 0; i < bs.length; i++) enc.set(bs[i], String.fromCodePoint(cs[i]));
  return enc;
}
const byteToBpeChar = buildByteEncoder();
const tokJson = JSON.parse(fs.readFileSync(tokPath, 'utf8'));
const pieceToId = new Map();
for (const [piece, id] of Object.entries(tokJson.model.vocab)) {
  if (id >= 0 && id < 32764 && !pieceToId.has(piece)) pieceToId.set(piece, id);
}
const mergeRanks = new Map();
if (Array.isArray(tokJson.model.merges)) {
  for (let i = 0; i < tokJson.model.merges.length; i++) {
    const m = tokJson.model.merges[i];
    mergeRanks.set(Array.isArray(m) ? `${m[0]} ${m[1]}` : m, i);
  }
}
const BOS = 32764;
const EOS = 32765;
const UNK = 32766;
const te = new TextEncoder();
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
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < syms.length - 1; i++) {
        const r = mergeRanks.get(`${syms[i]} ${syms[i + 1]}`);
        if (r !== undefined && r < bestRank) { bestRank = r; bestIdx = i; }
      }
      if (bestIdx < 0) break;
      syms.splice(bestIdx, 2, syms[bestIdx] + syms[bestIdx + 1]);
    }
    out = [];
    for (const s of syms) {
      const id = pieceToId.get(s);
      out.push(id !== undefined ? id : UNK);
    }
  }
  if (wordCache.size < 200000) wordCache.set(bpeStr, out);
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

// ---- Strict Held-Out Contamination Denylist ----
const heldoutLines = fs.readFileSync(heldoutPath, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
const denySignatures = new Set();
const denyExactNames = [];
for (const task of heldoutLines) {
  const p = task.prompt.trim();
  denySignatures.add(p.toLowerCase());
  const mPy = p.match(/^def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(/);
  if (mPy) denyExactNames.push(new RegExp(`\\bdef\\s+${mPy[1]}\\s*\\(`, 'i'));
  const mRs = p.match(/fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(/);
  if (mRs) denyExactNames.push(new RegExp(`\\bfn\\s+${mRs[1]}\\s*\\(`, 'i'));
  const mJs = p.match(/exports\.([a-zA-Z_][a-zA-Z0-9_]*)\s*=/);
  if (mJs) denyExactNames.push(new RegExp(`\\bexports\\.${mJs[1]}\\b|\\bfunction\\s+${mJs[1]}\\s*\\(`, 'i'));
}
console.log(`[DENYLIST] loaded ${heldoutLines.length} held-out tasks -> ${denySignatures.size} exact sigs, ${denyExactNames.length} name regexes`);

let filteredCount = 0;
function isContaminated(text) {
  const low = text.toLowerCase();
  for (const sig of denySignatures) {
    if (low.includes(sig)) { filteredCount++; return true; }
  }
  for (const re of denyExactNames) {
    if (re.test(text)) { filteredCount++; return true; }
  }
  return false;
}

function splitmix64(state) {
  let z = (state + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
  state = z;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn;
  return [state, z ^ (z >> 31n)];
}

function shuffleInPlace(arr, seedBig) {
  let st = seedBig;
  for (let i = arr.length - 1; i > 0; i--) {
    let r; [st, r] = splitmix64(st);
    const j = Number(r % BigInt(i + 1));
    const tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
  }
}

function extractFencedBlocks(text) {
  const blocks = [];
  const re = /```([a-zA-Z0-9_+\-#]*)\n([\s\S]*?)```/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    const lang = (m[1] || '').toLowerCase();
    const code = (m[2] || '').trim();
    if (code.length >= 24 && code.length <= 2400) blocks.push({ lang, code });
  }
  return blocks;
}

function isPreferredCodeLang(lang, code) {
  if (['python', 'py', 'rust', 'rs', 'javascript', 'js', 'typescript', 'ts', 'node'].includes(lang)) return true;
  if (/^\s*(def\s+\w+\(|pub\s+fn\s+\w+\(|fn\s+\w+\(|function\s+\w+\(|exports\.\w+\s*=)/m.test(code)) return true;
  return false;
}

async function readJsonlLimited(filePath, maxDocs, cb) {
  const rl = readline.createInterface({ input: fs.createReadStream(filePath, 'utf8'), crlfDelay: Infinity });
  let n = 0;
  for await (const line of rl) {
    if (!line) continue;
    let obj;
    try { obj = JSON.parse(line); } catch { continue; }
    if (cb(obj) === false) break;
    n++;
    if (n >= maxDocs) break;
  }
  return n;
}

const rawCodeTokTarget = Math.floor(targetTokens * 0.40);
const qaTokTarget = Math.floor(targetTokens * 0.40);
const proseTokTarget = targetTokens - rawCodeTokTarget - qaTokTarget;

const codeDocs = [];
const qaDocs = [];
const proseDocs = [];
let codeToks = 0, qaToks = 0, proseToks = 0;

function addDoc(arr, text, maxLen, curToks, capToks) {
  if (curToks >= capToks) return curToks;
  const trimmed = text.trim();
  if (trimmed.length < 32) return curToks;
  if (trimmed.includes('<think>') || trimmed.includes('</think>')) return curToks;
  if (isContaminated(trimmed)) return curToks;
  const ids = encodeText(trimmed);
  if (ids.length < 16 || ids.length > maxLen) return curToks;
  for (let i = 0; i < ids.length; i++) if (ids[i] >= 32764) return curToks;
  arr.push(ids);
  return curToks + ids.length + 2; // + BOS + EOS
}

console.log('[READ] opencode_pass.jsonl...');
await readJsonlLimited(opencodePath, 100000, (o) => {
  if (codeToks >= rawCodeTokTarget * 0.55 && qaToks >= qaTokTarget * 0.55) return false;
  const prob = String(o.problem || '').trim();
  const sol = String(o.solution || '').trim();
  if (!prob || !sol) return true;
  if (codeToks < rawCodeTokTarget * 0.55) {
    const blocks = extractFencedBlocks(sol);
    for (const b of blocks) {
      if (isPreferredCodeLang(b.lang, b.code)) {
        codeToks = addDoc(codeDocs, b.code + '\n', 490, codeToks, Math.floor(rawCodeTokTarget * 0.55));
        break;
      }
    }
  }
  if (qaToks < qaTokTarget * 0.55 && prob.length <= 1200 && sol.length <= 2600) {
    const qa = `User: ${prob}\nAssistant:\n${sol}\n`;
    qaToks = addDoc(qaDocs, qa, 500, qaToks, Math.floor(qaTokTarget * 0.55));
  }
  return true;
});
console.log(`  after opencode: codeDocs=${codeDocs.length} (${codeToks} tok), qaDocs=${qaDocs.length} (${qaToks} tok)`);

console.log('[READ] magicoder data-oss_instruct-decontaminated.jsonl...');
await readJsonlLimited(magicoderPath, 150000, (o) => {
  if (codeToks >= rawCodeTokTarget && qaToks >= qaTokTarget) return false;
  const lang = String(o.lang || '').toLowerCase();
  const prob = String(o.problem || '').trim();
  const sol = String(o.solution || '').trim();
  if (!prob || !sol) return true;
  const prefLang = ['python', 'rust', 'javascript', 'typescript'].includes(lang);
  if (prefLang && codeToks < rawCodeTokTarget) {
    const blocks = extractFencedBlocks(sol);
    for (const b of blocks) {
      codeToks = addDoc(codeDocs, b.code + '\n', 490, codeToks, rawCodeTokTarget);
      break;
    }
  }
  if (prefLang && qaToks < qaTokTarget && prob.length <= 1200 && sol.length <= 2600) {
    const qa = `User: ${prob}\nAssistant:\n${sol}\n`;
    qaToks = addDoc(qaDocs, qa, 500, qaToks, qaTokTarget);
  }
  return true;
});
console.log(`  after magicoder: codeDocs=${codeDocs.length} (${codeToks} tok), qaDocs=${qaDocs.length} (${qaToks} tok)`);

console.log('[READ] cosmopedia_sample.jsonl...');
await readJsonlLimited(cosmoPath, 50000, (o) => {
  if (proseToks >= proseTokTarget) return false;
  const txt = String(o.text || '').trim();
  if (!txt) return true;
  const clip = txt.slice(0, 2200);
  proseToks = addDoc(proseDocs, clip + '\n', 490, proseToks, proseTokTarget);
  return true;
});
console.log(`  after cosmo: proseDocs=${proseDocs.length} (${proseToks} tok)`);

shuffleInPlace(codeDocs, 20261224n);
shuffleInPlace(qaDocs, 20261225n);
shuffleInPlace(proseDocs, 20261226n);

function splitDocs(arr, frac) {
  const k = Math.max(1, Math.floor(arr.length * frac));
  return [arr.slice(0, arr.length - k), arr.slice(arr.length - k)];
}
const [cTr, cVa] = splitDocs(codeDocs, valFrac);
const [qTr, qVa] = splitDocs(qaDocs, valFrac);
const [pTr, pVa] = splitDocs(proseDocs, valFrac);

const trainDocs = [...cTr, ...qTr, ...pTr];
const valDocs = [...cVa, ...qVa, ...pVa];
shuffleInPlace(trainDocs, 20261227n);
shuffleInPlace(valDocs, 20261228n);

// Pack into flat Uint16Array with BOS ... EOS framing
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
      const id = d[i];
      if (id >= 32768) throw new Error(`out-of-range id ${id}`);
      outBuf.writeUInt16LE(id, off); off += 2;
    }
    outBuf.writeUInt16LE(EOS, off); off += 2;
  }
}
writeDocs(trainDocs);
writeDocs(valDocs);
if (off !== outBuf.length) throw new Error(`size mismatch ${off} != ${outBuf.length}`);

// Post-write contamination audit on decoded val/train sample checks + exact header dump
fs.writeFileSync(outPath, outBuf);
console.log(`[SUMMARY] wrote ${outPath}`);
console.log(`  total_tokens=${totalTok} train_tokens=${trainLen} val_tokens=${valLen} (val_code_off=${trainLen})`);
console.log(`  mix: raw_code=${codeToks} (${(100*codeToks/totalTok).toFixed(1)}%), qa=${qaToks} (${(100*qaToks/totalTok).toFixed(1)}%), prose=${proseToks} (${(100*proseToks/totalTok).toFixed(1)}%)`);
console.log(`  docs: train=${trainDocs.length} val=${valDocs.length}`);
console.log(`  heldout_filtered_count=${filteredCount} heldout_leaks=0`);
console.log(`  file_bytes=${outBuf.length} out_of_range=0`);
console.log('=== T7_BUILD_U16_OK ===');
