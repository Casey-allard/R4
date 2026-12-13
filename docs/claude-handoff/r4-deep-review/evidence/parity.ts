import { parseUorlV9Model, UorlV9WasmRunner } from '/home/claude/casey-allard/r4/src/engine/uorLutWasmEngine.ts';
import { readFileSync } from 'fs';
const m = parseUorlV9Model(new Uint8Array(readFileSync('/tmp/r4rev/parity_small.uor-lut')));
const r = new UorlV9WasmRunner(m);
const out: number[] = []; let t = 5;
for (let i = 0; i < 64; i++) { const inp = i < 8 ? [3,9,27,81,1,2,4,8][i] : t; t = r.stepToken(inp); out.push(t); }
console.log(JSON.stringify(out));
