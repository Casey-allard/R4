import {
  NativeHopfTierConfig,
  runNativeHopfGate0Benchmark,
} from './nativeHopfGate0';

interface WorkerCmd {
  type: 'prepare' | 'go';
  tierId: NativeHopfTierConfig['id'];
  tokens: number;
}

let preparedTier: NativeHopfTierConfig['id'] = 'uor-hopf-256k';
let preparedTokens = 256;

self.onmessage = (ev: MessageEvent<WorkerCmd>) => {
  const msg = ev.data;
  if (msg.type === 'prepare') {
    preparedTier = msg.tierId;
    preparedTokens = msg.tokens;
    // Warm up WASM SIMD128 compilation + linear memory on this worker core before barrier
    runNativeHopfGate0Benchmark(preparedTier, 16);
    self.postMessage({ type: 'ready' });
    return;
  }
  if (msg.type === 'go') {
    const rep = runNativeHopfGate0Benchmark(msg.tierId, msg.tokens);
    self.postMessage({ type: 'done', report: rep });
  }
};
