import { parseUorlV2Model, UorlV2RuntimeState, forwardStepExactUorlV2 } from '/home/claude/casey-allard/r4/src/engine/uorLutLoader.ts';
import { readFileSync } from 'fs';
const m = parseUorlV2Model(new Uint8Array(readFileSync('/tmp/r4rev/parity_v8.uor-lut')));
for (const asst of [false, true]) {
  const st = new UorlV2RuntimeState(m.header);
  const out: number[] = []; let t = 5;
  for (let i = 0; i < 48; i++) { const inp = i < 8 ? [3,9,27,81,1,2,4,8][i] : t; t = forwardStepExactUorlV2(m, st, inp, asst); out.push(t); }
  console.log(`ts v${m.header.version} ${asst?'assistant':'user'}: ${JSON.stringify(out)}`);
}
