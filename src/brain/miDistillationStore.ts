/**
 * Mi Built-In Live Distillation Dataset Capture (`miDistillationStore.ts`)
 * ------------------------------------------------------------------------
 * Captures high-quality Mi turns in the exact `mi_yumi_dataset_v2.jsonl` chat format:
 *   {"messages": [
 *     {"role": "system", "content": "<YUMI_STATIC_SYSTEM_PROMPT>"},
 *     ...up to 3 clean prior turns (user + assistant compact JSON),
 *     {"role": "user", "content": "[Right now: ...]\n<user message>"},
 *     {"role": "assistant", "content": "{\"th\":...,\"m\":...,\"a\":...,\"t\":...,\"mem\":...,\"r\":...}"}
 *   ]}
 *
 * Modes (`localStorage` key `mi_distillation_mode_v1`):
 *  - 'starred_only' (Default): only saves turns when the user taps `☆ -> ★` in Quiet Log.
 *  - 'auto_cloud': automatically saves every Cloud API turn to IndexedDB (and still supports starring any turn).
 *
 * Storage: IndexedDB `mi_training_captures_db` / store `mi_training_captures`.
 * Export: Android APK writes directly via `MiLlamaServer.exportTextFile` to
 *         `Download/MiModels/mi_live_captures.jsonl`; Web Preview downloads a Blob.
 */

import { useEffect, useState } from 'react';
import { Capacitor } from '@capacitor/core';
import { MiLlamaServer } from './miLlamaServerBridge';
import { miBuiltInCortex } from './miBuiltInCortex';
import type { VoiceChatMessage } from './voicePromptAndParser';

export type DistillationCaptureMode = 'starred_only' | 'auto_cloud';

export interface DistillationCaptureRecord {
  id: string;
  createdAt: number;
  sourceModel: string;
  starred: boolean;
  messages: VoiceChatMessage[];
}

export interface DistillationStoreSnapshot {
  mode: DistillationCaptureMode;
  savedCount: number;
  starredCount: number;
  starredIds: string[];
  savedIds: string[];
  lastExportMessage: string | null;
}

const MODE_STORAGE_KEY = 'mi_distillation_mode_v1';
const DB_NAME = 'mi_training_captures_db';
const DB_VERSION = 1;
const STORE_NAME = 'mi_training_captures';
const MAX_STAGED_TURNS = 50;

/**
 * Pure helper: formats capture records into strict JSONL matching `mi_yumi_dataset_v2.jsonl`
 * (one `{"messages":[...]}` object per line, sorted oldest-first).
 */
export function formatCapturesToJsonl(
  records: ReadonlyArray<Pick<DistillationCaptureRecord, 'createdAt' | 'messages'>>,
): string {
  const ordered = [...records].sort((a, b) => a.createdAt - b.createdAt);
  return ordered
    .filter((r) => Array.isArray(r.messages) && r.messages.length >= 2)
    .map((r) =>
      JSON.stringify({
        messages: r.messages.map((m) => ({
          role: m.role,
          content: m.content,
        })),
      }),
    )
    .join('\n');
}

function readPersistedMode(): DistillationCaptureMode {
  if (typeof window === 'undefined' || !window.localStorage) return 'starred_only';
  try {
    const raw = window.localStorage.getItem(MODE_STORAGE_KEY);
    return raw === 'auto_cloud' ? 'auto_cloud' : 'starred_only';
  } catch {
    return 'starred_only';
  }
}

function writePersistedMode(mode: DistillationCaptureMode): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(MODE_STORAGE_KEY, mode);
  } catch {
    /* ignore */
  }
}

function openCaptureDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function idbLoadAllCaptures(): Promise<DistillationCaptureRecord[]> {
  const db = await openCaptureDb();
  if (!db) return [];
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const req = store.getAll();
      req.onsuccess = () => {
        const rows = Array.isArray(req.result)
          ? (req.result as DistillationCaptureRecord[])
          : [];
        resolve(rows);
      };
      req.onerror = () => resolve([]);
    } catch {
      resolve([]);
    }
  });
}

async function idbPutCapture(record: DistillationCaptureRecord): Promise<void> {
  const db = await openCaptureDb();
  if (!db) return;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

async function idbDeleteCapture(id: string): Promise<void> {
  const db = await openCaptureDb();
  if (!db) return;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

async function idbClearAllCaptures(): Promise<void> {
  const db = await openCaptureDb();
  if (!db) return;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

class MiDistillationStore {
  private mode: DistillationCaptureMode = readPersistedMode();
  private saved = new Map<string, DistillationCaptureRecord>();
  private staged = new Map<string, DistillationCaptureRecord>();
  private listeners = new Set<() => void>();
  private lastExportMessage: string | null = null;
  private hydrated = false;
  private snapshotCache: DistillationStoreSnapshot | null = null;

  constructor() {
    void this.hydrate();
  }

  public async hydrate(): Promise<void> {
    if (this.hydrated) return;
    this.hydrated = true;
    const rows = await idbLoadAllCaptures();
    for (const r of rows) {
      if (r && typeof r.id === 'string' && Array.isArray(r.messages)) {
        this.saved.set(r.id, r);
      }
    }
    this.emit();
  }

  private emit(): void {
    const savedRecords = Array.from(this.saved.values());
    const starredIds = savedRecords.filter((r) => r.starred).map((r) => r.id);
    this.snapshotCache = {
      mode: this.mode,
      savedCount: savedRecords.length,
      starredCount: starredIds.length,
      starredIds,
      savedIds: savedRecords.map((r) => r.id),
      lastExportMessage: this.lastExportMessage,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): DistillationStoreSnapshot {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  }

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  public getMode(): DistillationCaptureMode {
    return this.mode;
  }

  public setMode(mode: DistillationCaptureMode): void {
    if (this.mode === mode) return;
    this.mode = mode;
    writePersistedMode(mode);
    this.emit();
  }

  /**
   * Stages a completed turn for instant `☆ -> ★` starring in Quiet Log, and
   * automatically persists it to IndexedDB if `mode === 'auto_cloud'` and `isCloudApi` is true.
   * Returns the `captureId` to attach to the Quiet Log transcript item.
   */
  public recordCompletedTurn(params: {
    sourceModel: string;
    isCloudApi: boolean;
    messages: VoiceChatMessage[];
  }): string {
    const id = `cap_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    const record: DistillationCaptureRecord = {
      id,
      createdAt: Date.now(),
      sourceModel: params.sourceModel,
      starred: false,
      messages: params.messages.map((m) => ({ role: m.role, content: m.content })),
    };

    this.staged.set(id, record);
    if (this.staged.size > MAX_STAGED_TURNS) {
      const oldestKey = this.staged.keys().next().value;
      if (oldestKey) this.staged.delete(oldestKey);
    }

    if (this.mode === 'auto_cloud' && params.isCloudApi) {
      this.saved.set(id, record);
      void idbPutCapture(record);
      this.emit();
    }

    return id;
  }

  /**
   * Toggles the `☆ / ★` gold-turn star for a Quiet Log entry.
   * In `starred_only` mode, unstarring removes the capture; in `auto_cloud` mode,
   * unstarring flips `starred` back to false while keeping auto-saved cloud turns.
   */
  public async toggleStarCapture(id: string): Promise<boolean> {
    if (!id) return false;
    const existing = this.saved.get(id);
    if (existing) {
      if (existing.starred) {
        if (this.mode === 'starred_only') {
          this.saved.delete(id);
          this.emit();
          await idbDeleteCapture(id);
        } else {
          const updated: DistillationCaptureRecord = { ...existing, starred: false };
          this.saved.set(id, updated);
          this.emit();
          await idbPutCapture(updated);
        }
        return false;
      }
      const updated: DistillationCaptureRecord = { ...existing, starred: true };
      this.saved.set(id, updated);
      this.emit();
      await idbPutCapture(updated);
      miBuiltInCortex.applyPlasticityReward({
        reward: 0.75,
        reason: 'gold turn starred (★)',
      });
      return true;
    }

    const staged = this.staged.get(id);
    if (!staged) return false;
    const promoted: DistillationCaptureRecord = { ...staged, starred: true };
    this.saved.set(id, promoted);
    this.emit();
    await idbPutCapture(promoted);
    miBuiltInCortex.applyPlasticityReward({
      reward: 0.75,
      reason: 'gold turn starred (★)',
    });
    return true;
  }

  public isStarred(id: string | undefined): boolean {
    if (!id) return false;
    return Boolean(this.saved.get(id)?.starred);
  }

  public async getAllSavedCaptures(): Promise<DistillationCaptureRecord[]> {
    await this.hydrate();
    return Array.from(this.saved.values()).sort((a, b) => a.createdAt - b.createdAt);
  }

  /**
   * Exports all saved training captures as `mi_live_captures.jsonl` matching `mi_yumi_dataset_v2.jsonl`.
   * On Android APK, writes directly to `Download/MiModels/mi_live_captures.jsonl` via `MiLlamaServer.exportTextFile`.
   * On Web Preview, triggers a standard `.jsonl` Blob download.
   */
  public async exportCapturesJsonl(): Promise<{
    ok: boolean;
    count: number;
    message: string;
  }> {
    const records = await this.getAllSavedCaptures();
    if (records.length === 0) {
      const msg = 'No saved turns to export yet — star a reply in Quiet Log or enable Auto-Save Cloud API.';
      this.lastExportMessage = msg;
      this.emit();
      return { ok: false, count: 0, message: msg };
    }

    const jsonl = formatCapturesToJsonl(records);
    const fileName = 'mi_live_captures.jsonl';

    try {
      if (Capacitor.isNativePlatform()) {
        const res = await MiLlamaServer.exportTextFile({
          fileName,
          content: jsonl,
        });
        const msg = `Exported ${records.length} ${records.length === 1 ? 'turn' : 'turns'} to ${res.destination || 'Downloads/MiModels/mi_live_captures.jsonl'}`;
        this.lastExportMessage = msg;
        this.emit();
        return { ok: true, count: records.length, message: msg };
      }

      if (typeof document !== 'undefined' && typeof Blob !== 'undefined') {
        const blob = new Blob([jsonl + '\n'], { type: 'application/x-ndjson' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = fileName;
        a.click();
        URL.revokeObjectURL(url);
      }

      const msg = `Exported ${records.length} ${records.length === 1 ? 'turn' : 'turns'} as ${fileName}`;
      this.lastExportMessage = msg;
      this.emit();
      return { ok: true, count: records.length, message: msg };
    } catch (err) {
      const msg = `Export failed: ${err instanceof Error ? err.message : String(err)}`;
      this.lastExportMessage = msg;
      this.emit();
      return { ok: false, count: 0, message: msg };
    }
  }

  public async clearCaptures(): Promise<void> {
    this.saved.clear();
    this.lastExportMessage = 'Cleared all captured distillation turns.';
    await idbClearAllCaptures();
    this.emit();
  }
}

export const miDistillationStore = new MiDistillationStore();

export function useDistillationSnapshot(): DistillationStoreSnapshot {
  const [snap, setSnap] = useState<DistillationStoreSnapshot>(() =>
    miDistillationStore.getSnapshot(),
  );
  useEffect(() => {
    setSnap(miDistillationStore.getSnapshot());
    return miDistillationStore.subscribe(() => {
      setSnap(miDistillationStore.getSnapshot());
    });
  }, []);
  return snap;
}
