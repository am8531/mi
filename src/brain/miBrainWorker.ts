/**
 * Off-Main-Thread Neural Cortex Worker Bridge (`miBrainWorker.ts`)
 * ----------------------------------------------------------------
 * Spawns `miBrainWorkerThread.ts` in a dedicated Web Worker with typed `postMessage`
 * RPC and transparent automatic fallback to `MiBrainWorkerKernel` on the main thread
 * if a restricted WebView or Node environment blocks `Worker` creation.
 *
 * Zero per-frame allocations; pushes immutable `BrainWorkerSnapshot` updates to
 * `useSyncExternalStore` subscribers (`MiBrainObservatory`, `miAgencyEngine`, etc.).
 */

import { useSyncExternalStore } from 'react';
import {
  MiBrainWorkerKernel,
  handleBrainWorkerRequest,
  type BrainWorkerMode,
  type BrainWorkerRequest,
  type BrainWorkerResponse,
  type BrainWorkerSnapshot,
  type WorkerHomeostaticDrives,
  type WorkerSensoryPulse,
} from './miBrainWorkerKernel';
import {
  miSemanticMemoryStore,
  type DreamConsolidationOutput,
  type SemanticMemoryHit,
  type SemanticMemoryRecord,
  type SemanticMemoryUiSnapshot,
} from './miSemanticMemory';

export type {
  BrainWorkerMode,
  BrainWorkerRequest,
  BrainWorkerResponse,
  BrainWorkerSnapshot,
  WorkerHomeostaticDrives,
  WorkerSensoryPulse,
};

interface PendingRpc {
  resolve: (res: BrainWorkerResponse) => void;
  timer: ReturnType<typeof setTimeout>;
}

export class MiBrainWorkerBridge {
  private worker: Worker | null = null;
  private fallbackKernel: MiBrainWorkerKernel | null = null;
  private fallbackInterval: ReturnType<typeof setInterval> | null = null;
  private started = false;
  private nextReqId = 1;
  private pending = new Map<number, PendingRpc>();
  private snapshot: BrainWorkerSnapshot;
  private listeners = new Set<() => void>();
  private cachedRecords: SemanticMemoryRecord[] = [];
  private readonly allowRealWorker: boolean;

  constructor(options?: { allowRealWorker?: boolean }) {
    this.allowRealWorker = options?.allowRealWorker ?? true;
    const bootKernel = new MiBrainWorkerKernel('initializing');
    this.snapshot = bootKernel.getSnapshot();
  }

  public start(): void {
    if (this.started) return;
    this.started = true;

    const canSpawnWorker =
      this.allowRealWorker &&
      typeof window !== 'undefined' &&
      typeof Worker !== 'undefined';

    if (canSpawnWorker) {
      try {
        const worker = new Worker(new URL('./miBrainWorkerThread.ts', import.meta.url), {
          type: 'module',
        });
        this.worker = worker;

        worker.onmessage = (ev: MessageEvent<BrainWorkerResponse>) => {
          const msg = ev.data;
          if (!msg || typeof msg !== 'object') return;
          if (msg.snapshot) {
            this.applySnapshot(msg.snapshot);
          }
          if (msg.id > 0) {
            const pend = this.pending.get(msg.id);
            if (pend) {
              clearTimeout(pend.timer);
              this.pending.delete(msg.id);
              pend.resolve(msg);
            }
          }
        };

        worker.onerror = () => {
          this.switchToMainThreadFallback();
        };

        // Handshake ping; if blocked silently by CSP/WebView, fall back cleanly after 3.2s
        void this.sendRpc({ id: 0, type: 'ping' }, 3200).then((res) => {
          if (!res && this.worker === worker) {
            this.switchToMainThreadFallback();
          } else if (res && this.cachedRecords.length > 0) {
            this.syncMemories(this.cachedRecords);
          }
        });
        return;
      } catch {
        // Fall through cleanly to main-thread kernel
      }
    }

    this.switchToMainThreadFallback();
  }

  private switchToMainThreadFallback(): void {
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch {
        // ignore
      }
      this.worker = null;
    }
    if (!this.fallbackKernel) {
      this.fallbackKernel = new MiBrainWorkerKernel('main_thread_fallback');
      if (this.cachedRecords.length > 0) {
        this.fallbackKernel.syncMemories(this.cachedRecords);
      }
      this.applySnapshot(this.fallbackKernel.getSnapshot());
    }
    if (!this.fallbackInterval && typeof setInterval !== 'undefined') {
      let tickMod = 0;
      this.fallbackInterval = setInterval(() => {
        if (!this.fallbackKernel) return;
        const snap = this.fallbackKernel.stepHomeostasis(0.5);
        tickMod += 1;
        if (tickMod % 2 === 0) {
          this.applySnapshot(snap);
        }
      }, 500);
      // Do not keep Node test processes alive when running in unit tests
      const maybeUnref = this.fallbackInterval as unknown as { unref?: () => void };
      maybeUnref.unref?.();
    }
  }

  public stop(): void {
    this.started = false;
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch {
        // ignore
      }
      this.worker = null;
    }
    if (this.fallbackInterval) {
      clearInterval(this.fallbackInterval);
      this.fallbackInterval = null;
    }
    for (const pend of this.pending.values()) {
      clearTimeout(pend.timer);
    }
    this.pending.clear();
  }

  private sendRpc(
    reqWithoutId: BrainWorkerRequest,
    timeoutMs = 600,
  ): Promise<BrainWorkerResponse | null> {
    if (!this.started) this.start();

    const id = this.nextReqId++;
    const req = { ...reqWithoutId, id } as BrainWorkerRequest;

    if (this.worker) {
      return new Promise((resolve) => {
        const timer = setTimeout(() => {
          this.pending.delete(id);
          resolve(null);
        }, timeoutMs);
        this.pending.set(id, { resolve, timer });
        try {
          this.worker!.postMessage(req);
        } catch {
          clearTimeout(timer);
          this.pending.delete(id);
          this.switchToMainThreadFallback();
          if (this.fallbackKernel) {
            const res = handleBrainWorkerRequest(this.fallbackKernel, req);
            this.applySnapshot(res.snapshot);
            resolve(res);
          } else {
            resolve(null);
          }
        }
      });
    }

    if (!this.fallbackKernel) {
      this.fallbackKernel = new MiBrainWorkerKernel('main_thread_fallback');
    }
    const res = handleBrainWorkerRequest(this.fallbackKernel, req);
    this.applySnapshot(res.snapshot);
    return Promise.resolve(res);
  }

  public syncPulse(pulse: WorkerSensoryPulse): void {
    if (!this.started) this.start();
    if (this.worker) {
      try {
        this.worker.postMessage({ id: 0, type: 'sync_pulse', pulse } satisfies BrainWorkerRequest);
        return;
      } catch {
        this.switchToMainThreadFallback();
      }
    }
    if (this.fallbackKernel) {
      this.fallbackKernel.syncPulse(pulse);
    }
  }

  public syncMemories(records: SemanticMemoryRecord[]): void {
    this.cachedRecords = records.slice(0, 160);
    if (!this.started) this.start();
    if (this.worker) {
      try {
        this.worker.postMessage({
          id: 0,
          type: 'sync_memories',
          records: this.cachedRecords,
        } satisfies BrainWorkerRequest);
        return;
      } catch {
        this.switchToMainThreadFallback();
      }
    }
    if (this.fallbackKernel) {
      this.fallbackKernel.syncMemories(this.cachedRecords);
      this.applySnapshot(this.fallbackKernel.getSnapshot());
    }
  }

  public async processEventAsync(params: {
    text: string;
    valenceHint?: number;
    arousalHint?: number;
    pulse?: WorkerSensoryPulse;
    topK?: number;
  }): Promise<{
    hits: SemanticMemoryHit[];
    formattedHeader: string | null;
    snapshot: BrainWorkerSnapshot;
  }> {
    const res = await this.sendRpc({
      id: 0,
      type: 'process_event',
      text: params.text,
      valenceHint: params.valenceHint,
      arousalHint: params.arousalHint,
      pulse: params.pulse,
      topK: params.topK,
    });
    if (res && res.type === 'query_result') {
      if (res.hits.length > 0) {
        miSemanticMemoryStore.recordRecall(params.text, res.hits);
      }
      return {
        hits: res.hits,
        formattedHeader: res.formattedHeader,
        snapshot: res.snapshot,
      };
    }
    return {
      hits: [],
      formattedHeader: null,
      snapshot: this.snapshot,
    };
  }

  public async queryMemoriesAsync(
    query: string,
    topK = 4,
    nowMs = Date.now(),
  ): Promise<{
    hits: SemanticMemoryHit[];
    formattedHeader: string | null;
    snapshot: BrainWorkerSnapshot;
  }> {
    const res = await this.sendRpc({
      id: 0,
      type: 'query_memories',
      query,
      topK,
      nowMs,
    });
    if (res && res.type === 'query_result') {
      if (res.hits.length > 0) {
        miSemanticMemoryStore.recordRecall(query, res.hits);
      }
      return {
        hits: res.hits,
        formattedHeader: res.formattedHeader,
        snapshot: res.snapshot,
      };
    }
    return { hits: [], formattedHeader: null, snapshot: this.snapshot };
  }

  public applyPlasticity(reward: number, reason: string): void {
    if (!this.started) this.start();
    if (this.worker) {
      try {
        this.worker.postMessage({
          id: 0,
          type: 'apply_plasticity',
          reward,
          reason,
        } satisfies BrainWorkerRequest);
        return;
      } catch {
        this.switchToMainThreadFallback();
      }
    }
    if (this.fallbackKernel) {
      const snap = this.fallbackKernel.applyPlasticity(reward, reason);
      this.applySnapshot(snap);
    }
  }

  public nudgeDrives(deltas: Partial<WorkerHomeostaticDrives>): void {
    if (!this.started) this.start();
    if (this.worker) {
      try {
        this.worker.postMessage({
          id: 0,
          type: 'nudge_drives',
          deltas,
        } satisfies BrainWorkerRequest);
        return;
      } catch {
        this.switchToMainThreadFallback();
      }
    }
    if (this.fallbackKernel) {
      const snap = this.fallbackKernel.nudgeDrives(deltas);
      this.applySnapshot(snap);
    }
  }

  public async consolidateDreamsAsync(nowMs = Date.now()): Promise<DreamConsolidationOutput | null> {
    const res = await this.sendRpc({
      id: 0,
      type: 'consolidate_dreams',
      nowMs,
    });
    if (res && res.type === 'dream_result') {
      miSemanticMemoryStore.recordDreamConsolidation(res.result.mailboxLetter);
      return res.result;
    }
    return null;
  }

  public getSnapshot(): BrainWorkerSnapshot {
    return this.snapshot;
  }

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private applySnapshot(next: BrainWorkerSnapshot): void {
    this.snapshot = next;
    for (const fn of this.listeners) fn();
  }
}

export const miBrainWorker = new MiBrainWorkerBridge();

export function useBrainWorkerSnapshot(): BrainWorkerSnapshot {
  return useSyncExternalStore(
    (cb) => miBrainWorker.subscribe(cb),
    () => miBrainWorker.getSnapshot(),
    () => miBrainWorker.getSnapshot(),
  );
}

export function useSemanticMemorySnapshot(): SemanticMemoryUiSnapshot {
  return useSyncExternalStore(
    (cb) => miSemanticMemoryStore.subscribe(cb),
    () => miSemanticMemoryStore.getSnapshot(),
    () => miSemanticMemoryStore.getSnapshot(),
  );
}
