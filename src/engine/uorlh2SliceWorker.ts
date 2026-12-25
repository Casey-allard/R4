/**
 * Dedicated Browser Web Worker executing a single intra-token slice of
 * `Uorlh2WasmEngine` over shared `WebAssembly.Memory({ shared: true })`.
 * Zero `postMessage` inside the decode loop — synchronized purely via `Atomics`
 * with 64-byte cache-line padded `OFF_DONE` stride (`wid * 16`).
 */

/// <reference lib="webworker" />

import {
  CMD_BAR,
  CMD_EXIT,
  CMD_SLEEP,
  CMD_WAKE,
  OFF_DONE,
  OFF_SYNC,
  OFF_W_HSZ,
  execUorlh2Slice,
  type Uorlh2WasmExports,
} from './uorlh2WasmEngine.ts';

interface SliceWorkerInitMsg {
  readonly sab: SharedArrayBuffer;
  readonly sharedMem: WebAssembly.Memory;
  readonly wasmBytes: Uint8Array;
  readonly wid: number;
  readonly numWorkers: number;
  readonly initGen: number;
}

self.onmessage = (event: MessageEvent<SliceWorkerInitMsg>) => {
  const { sab, sharedMem, wasmBytes, wid, numWorkers, initGen } = event.data;
  let ctrl: Int32Array;
  let done: Int32Array;
  let wHsz: Int32Array;
  let i32Mem: Int32Array;
  let ex: Uorlh2WasmExports;
  try {
    ctrl = new Int32Array(sab, OFF_SYNC, 32);
    done = new Int32Array(sab, OFF_DONE, 32 * 16);
    wHsz = new Int32Array(sab, OFF_W_HSZ, 32);
    i32Mem = new Int32Array(sab);
    const mod = new WebAssembly.Module(wasmBytes as BufferSource);
    ex = new WebAssembly.Instance(mod, {
      env: { mem: sharedMem },
    }).exports as unknown as Uorlh2WasmExports;
    self.postMessage({ type: 'READY', wid });
  } catch (err) {
    self.postMessage({
      type: 'ERROR',
      wid,
      error: err instanceof Error ? err.message : String(err),
    });
    self.close();
    return;
  }

  const wArgs = new Int32Array(12);
  let seen = initGen;
  let sleeping = true;
  while (true) {
    let g: number;
    if (sleeping) {
      while ((g = Atomics.load(ctrl, 0)) === seen) {
        Atomics.wait(ctrl, 0, seen);
      }
    } else {
      while ((g = Atomics.load(ctrl, 0)) === seen) {
        // Sub-microsecond intra-token barrier spin during active burst
      }
    }
    seen = g;
    const cmd = Atomics.load(ctrl, 1);
    if (cmd === CMD_EXIT) {
      Atomics.store(done, wid * 16, g);
      break;
    }
    if (cmd === CMD_SLEEP) {
      sleeping = true;
      Atomics.store(done, wid * 16, g);
      continue;
    }
    if (cmd === CMD_WAKE) {
      sleeping = false;
      Atomics.store(done, wid * 16, g);
      continue;
    }
    if (cmd === CMD_BAR) {
      Atomics.store(done, wid * 16, g);
      continue;
    }
    for (let i = 0; i < 12; i++) wArgs[i] = ctrl[2 + i];
    execUorlh2Slice(ex, wid, numWorkers, cmd, wArgs, i32Mem, wHsz);
    Atomics.store(done, wid * 16, g);
  }
  self.close();
};
