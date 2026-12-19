import fs from 'node:fs';
import { performance } from 'node:perf_hooks';
import {
  parseUorlV2Model,
  UorlV2RuntimeState,
  forwardStepExactUorlV2,
  verifyLoadedUorlV2Model,
} from '../../../src/engine/uorLutLoader.ts';
import { runUorlContractSuite } from '../../../src/engine/uorlContractTest.ts';

const SPECS = process.argv.slice(2).map((s) => {
  const [name, modelPath, tokPath, greedyJsonPath] = s.split('|');
  return { name, modelPath, tokPath, greedyJsonPath };
});

if (SPECS.length === 0) {
  console.error('Usage: node --experimental-strip-types run_wo04_wick.mjs "name|model|tokenizer|greedy_log.json" ...');
  process.exit(1);
}

function loadGreedyCases(greedyJsonPath) {
  const raw = JSON.parse(fs.readFileSync(greedyJsonPath, 'utf8'));
  return Array.isArray(raw) ? raw : (raw.cases ?? raw.greedyCases ?? []);
}

for (const spec of SPECS) {
  console.log(`\n=== ${spec.name} ===`);
  const bytes = new Uint8Array(fs.readFileSync(spec.modelPath));
  console.log(`file_bytes=${bytes.length}`);
  const tokJson = fs.readFileSync(spec.tokPath, 'utf8');
  const greedyCases = loadGreedyCases(spec.greedyJsonPath);

  const tLoad = performance.now();
  const model = parseUorlV2Model(bytes);
  const loadMs = performance.now() - tLoad;
  const h = model.header;
  const eng = model.fullWasmEngine;
  if (!eng) throw new Error('fullWasmEngine was not initialized!');

  console.log(
    `parsed: v${h.version} wc=${model.v10?.weightCode ?? h.weightCode ?? ''} vocab=${h.vocabSize} blocks=${h.numBlocks} d=${h.dModel} inter=${h.expertInter} experts=${h.numExperts} heads=${h.numHeads} memMode=${model.memMode} s3p=${Boolean(model.s3Primary)} moe2i2i=${Boolean(model.moe2i2i)} tile4Cb=${Boolean(model.tile4Codebooks)} csr=${Boolean(model.csrReadout)}(topk=${model.csrReadout?.defaultTopK ?? model.csrReadout?.topK ?? model.csrReadout?.topk ?? 0}) mtp=${Boolean(model.mtp)}(heads=${model.mtp?.numHeads ?? 0}) fullWasm=true loadMs=${loadMs.toFixed(1)}`
  );

  // 1. Header parity vs WASM parity
  const hdrHex = '0x' + BigInt(h.parityChecksum ?? 0n).toString(16).padStart(16, '0');
  const tP = performance.now();
  const repV = verifyLoadedUorlV2Model(model, spec.name);
  const pMs = performance.now() - tP;
  const gotHex = repV.computedParityHex;
  const pMatch = gotHex === hdrHex;
  console.log(`header_parity=${hdrHex} computed_parity_wasm=${gotHex} match=${pMatch} wasm_tok_s=${repV.browserCpuTokensPerSec} probe_ms=${pMs.toFixed(2)} us_per_tok=${repV.latencyUsPerToken}`);
  if (!pMatch) throw new Error(`PARITY MISMATCH: ${gotHex} != ${hdrHex}`);

  // 2. Full WO-04 greedy contract vs contract-ref
  const tC = performance.now();
  const report = await runUorlContractSuite({
    modelBytes: bytes,
    externalTokenizerJson: tokJson,
    greedyCases,
  });
  const cMs = performance.now() - tC;
  console.log(`wo04_contract: passed=${report.passed} v2ParityOk=${report.v2ParityOk} trained=${report.trained} contractMs=${cMs.toFixed(1)}`);
  for (const gc of report.greedyCases) {
    console.log(`  [${gc.matchedTokenIds && gc.matchedChars ? 'PASS' : 'FAIL'}] "${gc.prompt}" tok_match=${gc.matchedTokenIds} char_match=${gc.matchedChars} gen_len=${gc.actualTokenIds.length}`);
  }
  if (!report.passed) {
    console.error('CONTRACT FAILURES:', report.failures);
    process.exit(1);
  }

  // 3. WASM SIMD128 vs scalar BigInt 32 tokens
  const toks32 = [];
  for (let i = 0; i < 32; i++) toks32.push((i * 173 + 29) % h.vocabSize);
  const stW = new UorlV2RuntimeState(h);
  const stS = new UorlV2RuntimeState(h);
  const tW = performance.now();
  const predW = [];
  const draftW = [];
  for (let i = 0; i < toks32.length; i++) {
    const r = eng.forwardStepWithMtpDraft(stW, toks32[i]);
    predW.push(r.predToken);
    draftW.push(r.draftTokens);
  }
  const wMs = performance.now() - tW;
  const tS = performance.now();
  const predS = [];
  for (let i = 0; i < toks32.length; i++) {
    predS.push(forwardStepExactUorlV2(model, stS, toks32[i], (i & 1) === 1, true));
  }
  const sMs = performance.now() - tS;
  let exactWS = true;
  for (let i = 0; i < toks32.length; i++) if (predW[i] !== predS[i]) { exactWS = false; break; }
  const wTps = (32 / (wMs / 1000)).toFixed(2);
  const sTps = (32 / (sMs / 1000)).toFixed(2);
  console.log(`wasm_vs_scalar_32tok: exact_match=${exactWS} wasm_ms=${wMs.toFixed(2)} (${wTps} tok/s) scalar_ms=${sMs.toFixed(2)} (${sTps} tok/s) speedup=${(sMs / wMs).toFixed(2)}x`);
  if (!exactWS) throw new Error('WASM vs scalar BigInt mismatch!');

  // 4. Speculative vs autoregressive 64 tokens
  if (model.mtp) {
    const stSp = new UorlV2RuntimeState(h);
    const stAr = new UorlV2RuntimeState(h);
    const seed = 42 % h.vocabSize;
    const spRes = eng.speculativeGenerateExact(stSp, seed, 64);
    const arToks = [];
    let cur = seed;
    for (let i = 0; i < 64; i++) {
      cur = eng.forwardStep(stAr, cur);
      arToks.push(cur);
    }
    const specExact = spRes.tokens.length === arToks.length && spRes.tokens.every((v, i) => v === arToks[i]);
    console.log(`speculative_vs_autoregressive_64tok: exact_match=${specExact} accepted=${spRes.accepted} total_drafted=${spRes.totalDrafted} heads=${model.mtp.numHeads}`);
    if (!specExact) throw new Error('Speculative vs AR mismatch!');
  }

  // 5. Planted defects (2/2 MUST be caught)
  let defectA = false;
  let defectAOff = 1024;
  let defectALabel = 'embed@1024';
  if (model.mtp) {
    const pat = Buffer.alloc(16);
    pat.writeUInt32LE(1, 0);
    pat.writeUInt32LE(model.mtp.numHeads, 4);
    pat.writeUInt32LE(h.roDim, 8);
    pat.writeUInt32LE(h.dModel, 12);
    const idx = Buffer.from(bytes).indexOf(pat);
    if (idx >= 0) {
      defectAOff = idx + 4;
      defectALabel = `mtp.num_heads@${defectAOff}`;
    }
  }
  try {
    const bad = new Uint8Array(bytes);
    bad[defectAOff] ^= 0x01;
    const bm = parseUorlV2Model(bad);
    const br = verifyLoadedUorlV2Model(bm, 'tampered');
    const bp = br.computedParityHex;
    defectA = bp !== hdrHex;
    console.log(`planted_defect_A (1-byte flip ${defectALabel}): caught=${defectA} reason=parity_mismatch(${bp})`);
  } catch (e) {
    defectA = true;
    console.log(`planted_defect_A (1-byte flip ${defectALabel}): caught=true reason=parse_error:${e.message}`);
  }
  const badCases = greedyCases.map((c, idx) =>
    idx === 0 ? { ...c, expectedTokenIds: c.expectedTokenIds.map((v, j) => (j === 0 ? (v + 1) % h.vocabSize : v)) } : c
  );
  const badRep = await runUorlContractSuite({ modelBytes: bytes, externalTokenizerJson: tokJson, greedyCases: badCases });
  const defectB = !badRep.passed;
  console.log(`planted_defect_B (token_id+1): caught=${defectB} failures=${JSON.stringify(badRep.failures.slice(0, 1))}`);
  if (!defectA || !defectB) throw new Error(`Planted defect missed: A=${defectA} B=${defectB}`);
}
console.log('\nWO04_WICK_ALL_PASS');
