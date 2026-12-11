import type { SerializedMiMind } from './miNeuralBrain';

const WORLD_DB_NAME = 'mi_world_brain_db';
const WORLD_DB_VERSION = 1;

const STORE_MIND = 'mind_snapshots';
const STORE_DENSE_WEIGHTS = 'dense_weights';
const STORE_TAUGHT_DRAWINGS = 'taught_drawings';
const STORE_WORLD_MEMORIES = 'world_memories';

// Legacy DB name for one-time read migration only (all new writes go to mi_world_brain_db)
const LEGACY_DB_NAME = 'mi_embodied_brain_db';
const LEGACY_STORE = 'mind_snapshots';

const IDB_MOE_KEY = 'primary_v3_moe';
const IDB_CORTEX_KEY = 'cortex_v3_flagship';
const LEGACY_CORTEX_KEY = 'cortex_v2_hybrid';
const IDB_DENSE_WEIGHTS_KEY = 'tier_b_dense_v2_9m';
const LEGACY_DENSE_WEIGHTS_KEY = 'tier_b_dense_v1';

export type DenseBrainTierId = 'A' | 'B1' | 'B2' | 'B3';

export const DENSE_TIER_STORAGE_KEYS: Record<DenseBrainTierId, string> = {
  A: 'weights_tier_A',
  B1: 'weights_tier_B1',
  B2: 'weights_tier_B2',
  B3: 'weights_tier_B3',
};

export const DENSE_TIER_RECORD_VERSION = 3;

export interface DenseTierMeta {
  trainSteps: number;
  lastLoss: number;
  frozenLayers: string[];
  likedTopics?: string[];
  topicAffinities?: Record<string, number>;
}

export interface DenseTierWeightRecord {
  version: number;
  tier: DenseBrainTierId;
  tensorCount: number;
  totalElements: number;
  checksum: number;
  tensors: Record<string, Float32Array>;
  meta: DenseTierMeta;
  updatedAt: number;
}

/**
 * Fast deterministic integrity checksum over a tensor map (~0.2ms even for 4.3M floats)
 * using sorted tensor names, exact element lengths, and strided IEEE-754 bit samples so a
 * partial/corrupt IndexedDB write on sudden mobile swipe-close is caught immediately and
 * safely falls back to clean init for ONLY that single tier.
 */
export function computeTensorMapChecksum(tensors: Record<string, Float32Array>): {
  tensorCount: number;
  totalElements: number;
  checksum: number;
  hasNonFinite: boolean;
} {
  const keys = Object.keys(tensors).sort();
  let hash = (2166136261 ^ keys.length) >>> 0;
  let totalElements = 0;
  let hasNonFinite = false;
  const scratch = new DataView(new ArrayBuffer(4));

  const mixU32 = (u: number) => {
    hash = Math.imul(hash ^ (u >>> 0), 16777619) >>> 0;
  };

  for (const key of keys) {
    const arr = tensors[key];
    for (let c = 0; c < key.length; c++) {
      mixU32(key.charCodeAt(c));
    }
    const len = arr?.length ?? 0;
    totalElements += len;
    mixU32(len);
    if (len === 0) continue;
    const stride = Math.max(1, Math.floor(len / 64));
    for (let i = 0; i < len; i += stride) {
      const v = arr[i];
      if (!Number.isFinite(v)) {
        hasNonFinite = true;
        mixU32(0xdeadbeef);
      } else {
        scratch.setFloat32(0, v, true);
        mixU32(scratch.getUint32(0, true));
      }
    }
    const last = arr[len - 1];
    if (!Number.isFinite(last)) {
      hasNonFinite = true;
      mixU32(0xdeadbeef);
    } else {
      scratch.setFloat32(0, last, true);
      mixU32(scratch.getUint32(0, true));
    }
  }

  return {
    tensorCount: keys.length,
    totalElements,
    checksum: hash >>> 0,
    hasNonFinite,
  };
}

export function createDenseTierRecord(
  tier: DenseBrainTierId,
  tensors: Record<string, Float32Array>,
  meta: DenseTierMeta,
  updatedAt = Date.now(),
): DenseTierWeightRecord {
  const sig = computeTensorMapChecksum(tensors);
  return {
    version: DENSE_TIER_RECORD_VERSION,
    tier,
    tensorCount: sig.tensorCount,
    totalElements: sig.totalElements,
    checksum: sig.checksum,
    tensors,
    meta,
    updatedAt,
  };
}

export function validateDenseTierRecord(
  raw: unknown,
  expectedTier: DenseBrainTierId,
): DenseTierWeightRecord | null {
  if (!raw || typeof raw !== 'object') return null;
  const rec = raw as Partial<DenseTierWeightRecord>;
  if (rec.version !== DENSE_TIER_RECORD_VERSION) return null;
  if (rec.tier !== expectedTier) return null;
  if (!rec.tensors || typeof rec.tensors !== 'object') return null;

  const normalized: Record<string, Float32Array> = {};
  for (const [k, v] of Object.entries(rec.tensors)) {
    if (v instanceof Float32Array) {
      normalized[k] = v;
    } else if (Array.isArray(v)) {
      normalized[k] = Float32Array.from(v);
    } else {
      return null;
    }
  }

  const sig = computeTensorMapChecksum(normalized);
  if (
    sig.hasNonFinite ||
    sig.tensorCount === 0 ||
    sig.tensorCount !== rec.tensorCount ||
    sig.totalElements !== rec.totalElements ||
    typeof rec.checksum !== 'number' ||
    sig.checksum !== (rec.checksum >>> 0)
  ) {
    return null;
  }

  if (!rec.meta || typeof rec.meta !== 'object') return null;

  return {
    version: DENSE_TIER_RECORD_VERSION,
    tier: expectedTier,
    tensorCount: sig.tensorCount,
    totalElements: sig.totalElements,
    checksum: sig.checksum,
    tensors: normalized,
    meta: {
      trainSteps: Number(rec.meta.trainSteps) || 0,
      lastLoss: Number(rec.meta.lastLoss) || 0,
      frozenLayers: Array.isArray(rec.meta.frozenLayers) ? rec.meta.frozenLayers.map(String) : [],
      ...(Array.isArray(rec.meta.likedTopics) ? { likedTopics: rec.meta.likedTopics.map(String) } : {}),
      ...(rec.meta.topicAffinities && typeof rec.meta.topicAffinities === 'object'
        ? { topicAffinities: { ...rec.meta.topicAffinities } }
        : {}),
    },
    updatedAt: Number(rec.updatedAt) || Date.now(),
  };
}

export interface StoredTaughtDrawing {
  id: string;
  label: string;
  /** Visual embedding (768-dim unified; 512-dim CLIP-Base vectors zero-padded cleanly) */
  clipEmbedding?: Float32Array | number[] | null;
  /** Legacy 512-dim field kept optional for seamless migration of earlier drawings */
  clipEmbedding512?: Float32Array | number[] | null;
  /** Active visual encoder ID when captured (exact HF modelId e.g. 'Xenova/clip-vit-base-patch16', or 'fallback') */
  encoderId?: string;
  fusedFeature: Float32Array | number[];
  strokes: [number, number][][];
  thumbnailDataUrl: string | null;
  sampleCount: number;
  createdAt: number;
  updatedAt: number;
}

export interface StoredWorldMemory {
  id: string;
  kind: 'nickname' | 'fact';
  objectId?: string;
  label: string;
  text: string;
  /** Semantic embedding (1024-dim unified; 384/768-dim encoders zero-padded cleanly) */
  embedding1024?: Float32Array | number[] | null;
  /** Legacy 768-dim field kept optional for automatic re-embedding on load */
  embedding768?: Float32Array | number[] | null;
  /** Active semantic encoder ID when captured (exact HF modelId e.g. 'Xenova/bge-base-en-v1.5', or 'fallback') */
  encoderId?: string;
  createdAt: number;
  updatedAt: number;
}

export interface StoredDenseBrainWeights {
  version: number; // 2 = legacy monolithic, 3 = per-tier split records
  motorMicro?: Record<string, Float32Array>;
  motorMicroMeta?: {
    trainSteps: number;
    lastLoss: number;
    frozenLayers: string[];
  };
  semanticEars?: Record<string, Float32Array>;
  semanticEarsMeta?: {
    trainSteps: number;
    lastLoss: number;
    frozenLayers: string[];
  };
  worldCognitive?: Record<string, Float32Array>;
  worldCognitiveMeta?: {
    trainSteps: number;
    lastLoss: number;
    frozenLayers: string[];
  };
  episodicMemory?: Record<string, Float32Array>;
  episodicMemoryMeta?: {
    trainSteps: number;
    lastLoss: number;
    frozenLayers: string[];
    likedTopics?: string[];
    topicAffinities?: Record<string, number>;
  };
  corruptedTiers?: DenseBrainTierId[];
  updatedAt: number;
}

function openWorldBrainDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(WORLD_DB_NAME, WORLD_DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_MIND)) {
          db.createObjectStore(STORE_MIND);
        }
        if (!db.objectStoreNames.contains(STORE_DENSE_WEIGHTS)) {
          db.createObjectStore(STORE_DENSE_WEIGHTS);
        }
        if (!db.objectStoreNames.contains(STORE_TAUGHT_DRAWINGS)) {
          db.createObjectStore(STORE_TAUGHT_DRAWINGS, { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains(STORE_WORLD_MEMORIES)) {
          db.createObjectStore(STORE_WORLD_MEMORIES, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

function openLegacyBrainDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(LEGACY_DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(LEGACY_STORE)) {
          db.createObjectStore(LEGACY_STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function idbPut(storeName: string, key: string, value: unknown): Promise<boolean> {
  const db = await openWorldBrainDb();
  if (!db) return false;
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(storeName, 'readwrite');
      tx.objectStore(storeName).put(value, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    return true;
  } catch {
    return false;
  } finally {
    db.close();
  }
}

async function idbPutMany(
  storeName: string,
  entries: ReadonlyArray<{ key: string; value: unknown }>,
): Promise<boolean> {
  if (entries.length === 0) return true;
  const db = await openWorldBrainDb();
  if (!db) return false;
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(storeName, 'readwrite');
      const store = tx.objectStore(storeName);
      for (const entry of entries) {
        store.put(entry.value, entry.key);
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    return true;
  } catch {
    return false;
  } finally {
    db.close();
  }
}

async function idbGet<T>(storeName: string, key: string): Promise<T | null> {
  const db = await openWorldBrainDb();
  if (!db) return null;
  try {
    return await new Promise<T | null>((resolve) => {
      const tx = db.transaction(storeName, 'readonly');
      const req = tx.objectStore(storeName).get(key);
      req.onsuccess = () => resolve((req.result as T) ?? null);
      req.onerror = () => resolve(null);
    });
  } catch {
    return null;
  } finally {
    db.close();
  }
}

async function idbDelete(storeName: string, key: string): Promise<void> {
  const db = await openWorldBrainDb();
  if (!db) return;
  try {
    await new Promise<void>((resolve) => {
      const tx = db.transaction(storeName, 'readwrite');
      tx.objectStore(storeName).delete(key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  } catch {
    /* ignore */
  } finally {
    db.close();
  }
}

async function idbGetLegacy<T>(key: string): Promise<T | null> {
  const db = await openLegacyBrainDb();
  if (!db) return null;
  try {
    return await new Promise<T | null>((resolve) => {
      const tx = db.transaction(LEGACY_STORE, 'readonly');
      const req = tx.objectStore(LEGACY_STORE).get(key);
      req.onsuccess = () => resolve((req.result as T) ?? null);
      req.onerror = () => resolve(null);
    });
  } catch {
    return null;
  } finally {
    db.close();
  }
}

// --- Tier A Embodied Motor MoE ---
// Strictly persisted in IndexedDB `mi_world_brain_db` (NEVER localStorage)

export async function saveMiMindToStorage(mind: SerializedMiMind): Promise<void> {
  await idbPut(STORE_MIND, IDB_MOE_KEY, mind);
}

export async function loadMiMindFromStorage(): Promise<SerializedMiMind | null> {
  const found = await idbGet<SerializedMiMind>(STORE_MIND, IDB_MOE_KEY);
  if (found) return found;
  return await idbGetLegacy<SerializedMiMind>(IDB_MOE_KEY);
}

export async function clearMiMindStorage(): Promise<void> {
  await idbDelete(STORE_MIND, IDB_MOE_KEY);
}

// --- Cortex Bundle (Ears MLP, Vision Head, Sketch RNN, Game Net) ---

export async function saveCortexToStorage<T>(cortex: T): Promise<void> {
  await idbPut(STORE_MIND, IDB_CORTEX_KEY, cortex);
}

export async function loadCortexFromStorage<T>(): Promise<T | null> {
  const found = await idbGet<T>(STORE_MIND, IDB_CORTEX_KEY);
  if (found) return found;
  const v2 = await idbGet<T>(STORE_MIND, LEGACY_CORTEX_KEY);
  if (v2) return v2;
  return await idbGetLegacy<T>('cortex_v1_hybrid');
}

export async function clearCortexStorage(): Promise<void> {
  await idbDelete(STORE_MIND, IDB_CORTEX_KEY);
  await idbDelete(STORE_MIND, LEGACY_CORTEX_KEY);
  await clearDenseBrainWeights();
}

// --- Per-Tier Binary Float32Array Storage for ~9.48M 4-Tier Neural Brain ---
// Split into 4 independent IndexedDB records (`weights_tier_A`, `weights_tier_B1`,
// `weights_tier_B2`, `weights_tier_B3`) with lightweight checksum headers so only dirty tiers
// are written and any corrupt tier cleanly falls back without touching other tiers or memories.

export async function saveDirtyDenseBrainTiers(
  records: ReadonlyArray<DenseTierWeightRecord>,
): Promise<boolean> {
  if (records.length === 0) return true;
  return idbPutMany(
    STORE_DENSE_WEIGHTS,
    records.map((rec) => ({ key: DENSE_TIER_STORAGE_KEYS[rec.tier], value: rec })),
  );
}

export async function saveDenseBrainWeights(payload: StoredDenseBrainWeights): Promise<boolean> {
  const now = payload.updatedAt || Date.now();
  const records: DenseTierWeightRecord[] = [];
  if (payload.motorMicro && payload.motorMicroMeta) {
    records.push(createDenseTierRecord('A', payload.motorMicro, payload.motorMicroMeta, now));
  }
  if (payload.semanticEars && payload.semanticEarsMeta) {
    records.push(createDenseTierRecord('B1', payload.semanticEars, payload.semanticEarsMeta, now));
  }
  if (payload.worldCognitive && payload.worldCognitiveMeta) {
    records.push(createDenseTierRecord('B2', payload.worldCognitive, payload.worldCognitiveMeta, now));
  }
  if (payload.episodicMemory && payload.episodicMemoryMeta) {
    records.push(createDenseTierRecord('B3', payload.episodicMemory, payload.episodicMemoryMeta, now));
  }
  return saveDirtyDenseBrainTiers(records);
}

export async function loadDenseBrainWeights(): Promise<StoredDenseBrainWeights | null> {
  const [rawA, rawB1, rawB2, rawB3] = await Promise.all([
    idbGet<unknown>(STORE_DENSE_WEIGHTS, DENSE_TIER_STORAGE_KEYS.A),
    idbGet<unknown>(STORE_DENSE_WEIGHTS, DENSE_TIER_STORAGE_KEYS.B1),
    idbGet<unknown>(STORE_DENSE_WEIGHTS, DENSE_TIER_STORAGE_KEYS.B2),
    idbGet<unknown>(STORE_DENSE_WEIGHTS, DENSE_TIER_STORAGE_KEYS.B3),
  ]);

  const hasAnyPerTier =
    rawA !== null || rawB1 !== null || rawB2 !== null || rawB3 !== null;

  if (hasAnyPerTier) {
    const corruptedTiers: DenseBrainTierId[] = [];
    const recA = rawA !== null ? validateDenseTierRecord(rawA, 'A') : null;
    if (rawA !== null && !recA) {
      corruptedTiers.push('A');
      void idbDelete(STORE_DENSE_WEIGHTS, DENSE_TIER_STORAGE_KEYS.A);
    }
    const recB1 = rawB1 !== null ? validateDenseTierRecord(rawB1, 'B1') : null;
    if (rawB1 !== null && !recB1) {
      corruptedTiers.push('B1');
      void idbDelete(STORE_DENSE_WEIGHTS, DENSE_TIER_STORAGE_KEYS.B1);
    }
    const recB2 = rawB2 !== null ? validateDenseTierRecord(rawB2, 'B2') : null;
    if (rawB2 !== null && !recB2) {
      corruptedTiers.push('B2');
      void idbDelete(STORE_DENSE_WEIGHTS, DENSE_TIER_STORAGE_KEYS.B2);
    }
    const recB3 = rawB3 !== null ? validateDenseTierRecord(rawB3, 'B3') : null;
    if (rawB3 !== null && !recB3) {
      corruptedTiers.push('B3');
      void idbDelete(STORE_DENSE_WEIGHTS, DENSE_TIER_STORAGE_KEYS.B3);
    }

    return {
      version: DENSE_TIER_RECORD_VERSION,
      ...(recA ? { motorMicro: recA.tensors, motorMicroMeta: recA.meta } : {}),
      ...(recB1 ? { semanticEars: recB1.tensors, semanticEarsMeta: recB1.meta } : {}),
      ...(recB2 ? { worldCognitive: recB2.tensors, worldCognitiveMeta: recB2.meta } : {}),
      ...(recB3 ? { episodicMemory: recB3.tensors, episodicMemoryMeta: recB3.meta } : {}),
      corruptedTiers,
      updatedAt: Math.max(
        recA?.updatedAt ?? 0,
        recB1?.updatedAt ?? 0,
        recB2?.updatedAt ?? 0,
        recB3?.updatedAt ?? 0,
      ),
    };
  }

  // Transparent one-time migration from legacy monolithic 38 MB record (`tier_b_dense_v2_9m`)
  const v2 = await idbGet<StoredDenseBrainWeights>(STORE_DENSE_WEIGHTS, IDB_DENSE_WEIGHTS_KEY);
  if (v2 && v2.version === 2) {
    void saveDenseBrainWeights(v2).then((ok) => {
      if (ok) void idbDelete(STORE_DENSE_WEIGHTS, IDB_DENSE_WEIGHTS_KEY);
    });
    return v2;
  }

  // Cleanly retire incompatible v1 (~3.5M) weight blob so ~9.48M initializes cleanly without shape errors
  const old = await idbGet<StoredDenseBrainWeights>(STORE_DENSE_WEIGHTS, LEGACY_DENSE_WEIGHTS_KEY);
  if (old) {
    await idbDelete(STORE_DENSE_WEIGHTS, LEGACY_DENSE_WEIGHTS_KEY);
  }
  return null;
}

export async function clearDenseBrainWeights(): Promise<void> {
  await Promise.all([
    idbDelete(STORE_DENSE_WEIGHTS, IDB_DENSE_WEIGHTS_KEY),
    idbDelete(STORE_DENSE_WEIGHTS, LEGACY_DENSE_WEIGHTS_KEY),
    idbDelete(STORE_DENSE_WEIGHTS, DENSE_TIER_STORAGE_KEYS.A),
    idbDelete(STORE_DENSE_WEIGHTS, DENSE_TIER_STORAGE_KEYS.B1),
    idbDelete(STORE_DENSE_WEIGHTS, DENSE_TIER_STORAGE_KEYS.B2),
    idbDelete(STORE_DENSE_WEIGHTS, DENSE_TIER_STORAGE_KEYS.B3),
  ]);
}

// --- Taught Drawing Prototypes (Thumbnails, Strokes, 512/768-dim CLIP Embeddings + encoderId) ---

export async function saveAllTaughtDrawings(items: StoredTaughtDrawing[]): Promise<void> {
  const db = await openWorldBrainDb();
  if (!db) return;
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_TAUGHT_DRAWINGS, 'readwrite');
      const store = tx.objectStore(STORE_TAUGHT_DRAWINGS);
      store.clear();
      for (const item of items) {
        store.put(item);
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    /* ignore */
  } finally {
    db.close();
  }
}

export async function loadAllTaughtDrawings(): Promise<StoredTaughtDrawing[]> {
  const db = await openWorldBrainDb();
  if (!db) return [];
  try {
    return await new Promise<StoredTaughtDrawing[]>((resolve) => {
      const tx = db.transaction(STORE_TAUGHT_DRAWINGS, 'readonly');
      const req = tx.objectStore(STORE_TAUGHT_DRAWINGS).getAll();
      req.onsuccess = () =>
        resolve(Array.isArray(req.result) ? (req.result as StoredTaughtDrawing[]) : []);
      req.onerror = () => resolve([]);
    });
  } catch {
    return [];
  } finally {
    db.close();
  }
}

export async function clearTaughtDrawings(): Promise<void> {
  const db = await openWorldBrainDb();
  if (!db) return;
  try {
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_TAUGHT_DRAWINGS, 'readwrite');
      tx.objectStore(STORE_TAUGHT_DRAWINGS).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  } catch {
    /* ignore */
  } finally {
    db.close();
  }
}

// --- Taught World Memories & Object Nicknames (with 1024-dim Unified Semantic Embeddings) ---

export async function saveAllWorldMemories(items: StoredWorldMemory[]): Promise<void> {
  const db = await openWorldBrainDb();
  if (!db) return;
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_WORLD_MEMORIES, 'readwrite');
      const store = tx.objectStore(STORE_WORLD_MEMORIES);
      store.clear();
      for (const item of items) {
        store.put(item);
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    /* ignore */
  } finally {
    db.close();
  }
}

export async function loadAllWorldMemories(): Promise<StoredWorldMemory[]> {
  const db = await openWorldBrainDb();
  if (!db) return [];
  try {
    return await new Promise<StoredWorldMemory[]>((resolve) => {
      const tx = db.transaction(STORE_WORLD_MEMORIES, 'readonly');
      const req = tx.objectStore(STORE_WORLD_MEMORIES).getAll();
      req.onsuccess = () =>
        resolve(Array.isArray(req.result) ? (req.result as StoredWorldMemory[]) : []);
      req.onerror = () => resolve([]);
    });
  } catch {
    return [];
  } finally {
    db.close();
  }
}

export async function clearWorldMemories(): Promise<void> {
  const db = await openWorldBrainDb();
  if (!db) return;
  try {
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_WORLD_MEMORIES, 'readwrite');
      tx.objectStore(STORE_WORLD_MEMORIES).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  } catch {
    /* ignore */
  } finally {
    db.close();
  }
}
