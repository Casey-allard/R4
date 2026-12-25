/**
 * Dedicated Browser Web Worker for Native `.uor-lut` (UORL v2–v10) & Stage 3C `UorAddrTileBank`.
 *
 * Keeps full-model WASM SIMD128 execution off the main UI thread (60fps UI at high tok/s),
 * batches 4–8 tokens per Worker round-trip, honors immediate abort signals, and streams
 * OPFS `UOR-ADDR` chunks via persistent `OpfsChunkPager` inside worker context.
 */

/// <reference lib="webworker" />

import type { NativeUorlWorkerRequest } from './nativeUorlWorkerProtocol.ts';
import { UorNativeWorkerCore } from './uorNativeWorkerCore.ts';

const workerCore = new UorNativeWorkerCore({
  postMessage: (msg) => self.postMessage(msg),
  allowExternalSlicePool: true,
});

self.onmessage = async (event: MessageEvent<NativeUorlWorkerRequest>) => {
  await workerCore.handleRequest(event.data);
};
