import { createDeterministicUorlV9Package, UorlV9WasmRunner } from '/home/claude/casey-allard/r4/src/engine/uorLutWasmEngine.ts';
function run(name: string, o: any, n: number) {
  const t = performance.now();
  const pkg = createDeterministicUorlV9Package(o);
  const r = new UorlV9WasmRunner(pkg.model);
  const tb = performance.now() - t;
  let tok = 1;
  for (let i = 0; i < 40; i++) tok = r.stepToken(tok);
  const t0 = performance.now();
  for (let i = 0; i < n; i++) tok = r.stepToken(tok);
  const ms = performance.now() - t0;
  console.log(`${name}: file ${(pkg.bytes.byteLength/1048576).toFixed(1)} MB, build ${(tb/1000).toFixed(1)} s, simd=${r.wasm.simdEnabled}, ${(n/ms*1000).toFixed(1)} tok/s single thread`);
}
run('v9 TS/WASM toy default (4x128)', {}, 2000);
run('v9 TS/WASM at 6m shape', { numBlocks: 12, dModel: 512, numHeads: 8, numExperts: 120, expertInter: 192, sharedInter: 384, vocabSize: 4096, roDim: 256, windowSlots: 64 }, 300);
