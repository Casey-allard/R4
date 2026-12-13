import { writeFileSync } from 'node:fs';
import { getCl06Table } from '../../src/engine/uorLutWasmEngine.ts';
const t = getCl06Table();
const parts = [t.perm, new Uint8Array(t.sign.buffer, t.sign.byteOffset, t.sign.length), t.compose, t.inverse, t.generators];
const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
writeFileSync(process.argv[2], out);
