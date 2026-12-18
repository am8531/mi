/**
 * Dedicated Web Worker Entry Point (`miBrainWorkerThread.ts`)
 * -----------------------------------------------------------
 * Runs `MiBrainWorkerKernel` completely off the main render thread:
 *  - Ticks 64-dim GRU & 7-drive emotional homeostasis at ~2 Hz (`500ms`)
 *  - Handles typed RPC requests (`process_event`, `query_memories`, `apply_plasticity`,
 *    `sync_memories`, `consolidate_dreams`, `ping`)
 *  - Pushes lightweight immutable `BrainWorkerSnapshot` frames back via `postMessage`
 */

import {
  MiBrainWorkerKernel,
  handleBrainWorkerRequest,
  type BrainWorkerRequest,
  type BrainWorkerResponse,
} from './miBrainWorkerKernel';

const kernel = new MiBrainWorkerKernel('off_thread_active');

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<BrainWorkerRequest>) => void) | null;
  postMessage: (msg: BrainWorkerResponse) => void;
};

workerScope.onmessage = (ev: MessageEvent<BrainWorkerRequest>) => {
  const req = ev.data;
  if (!req || typeof req !== 'object' || typeof req.type !== 'string') return;
  const res = handleBrainWorkerRequest(kernel, req);
  workerScope.postMessage(res);
};

// Background 2 Hz homeostatic tick off the main thread; emit snapshot every 2 ticks (~1 Hz)
let bgTicks = 0;
setInterval(() => {
  const snap = kernel.stepHomeostasis(0.5);
  bgTicks += 1;
  if (bgTicks % 2 === 0) {
    workerScope.postMessage({ id: 0, type: 'snapshot', snapshot: snap });
  }
}, 500);
