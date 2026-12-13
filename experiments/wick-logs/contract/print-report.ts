// Read-only: prints the contract report (Studio actual vs trainer expected) for the real checkpoint.
import fs from 'node:fs';
import { runUorlContractSuite } from '../../../src/engine/uorlContractTest.ts';
const C = process.argv[2];
const cases = JSON.parse(fs.readFileSync(`${C}/greedy_log.json`, 'utf8'));
const r = await runUorlContractSuite({
  modelBytes: new Uint8Array(fs.readFileSync(`${C}/v19_control.uor-lut`)),
  externalTokenizerJson: fs.readFileSync(`${C}/tokenizer.json`, 'utf8'),
  greedyCases: cases,
  referenceTextForTokenizer: fs.readFileSync(`${C}/val_slice.txt`, 'utf8'),
  referenceUortBytes: new Uint8Array(fs.readFileSync(`${C}/val_slice.uort`)),
});
console.log(JSON.stringify({ formatVersion: r.formatVersion, v2ParityOk: r.v2ParityOk, tokenizerCheck: r.tokenizerCheck, failures: r.failures }, null, 1));
r.greedyCases.forEach((g, i) => {
  console.log(`case ${i} "${g.prompt}"\n  studio  ids ${JSON.stringify(g.actualTokenIds)}\n  trainer ids ${JSON.stringify(cases[i].expectedTokenIds)}\n  studio  text ${JSON.stringify(g.actualReply)}\n  trainer text ${JSON.stringify(cases[i].expectedReply)}`);
});
