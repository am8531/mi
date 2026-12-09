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

export interface StoredTaughtDrawing {
  id: string;
  label: string;
  /** Visual embedding (768-dim unified; 512-dim CLIP-Base vectors zero-padded cleanly) */
  clipEmbedding?: Float32Array | number[] | null;
  /** Legacy 512-dim field kept optional for seamless migration of earlier drawings */
  clipEmbedding512?: Float32Array | number[] | null;
  /** Active visual encoder ID when captured ('clip_b32' | 'clip_b16' | 'clip_l14' | 'fallback') */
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
  encoderId?: string;
  createdAt: number;
  updatedAt: number;
}

export interface StoredDenseBrainWeights {
  version: number; // 2 = ~9.2M 4-tier flagship architecture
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
  await idbDelete(STORE_DENSE_WEIGHTS, IDB_DENSE_WEIGHTS_KEY);
  await idbDelete(STORE_DENSE_WEIGHTS, LEGACY_DENSE_WEIGHTS_KEY);
}

// --- Binary Float32Array Storage for ~9.2M 4-Tier Neural Brain (~37 MB binary) ---
// Stored directly via IndexedDB structured clone (zero JSON stringification, zero localStorage!)
// Auto-migrates cleanly if older v1 weight shapes exist in IndexedDB.

export async function saveDenseBrainWeights(payload: StoredDenseBrainWeights): Promise<boolean> {
  return await idbPut(STORE_DENSE_WEIGHTS, IDB_DENSE_WEIGHTS_KEY, payload);
}

export async function loadDenseBrainWeights(): Promise<StoredDenseBrainWeights | null> {
  const v2 = await idbGet<StoredDenseBrainWeights>(STORE_DENSE_WEIGHTS, IDB_DENSE_WEIGHTS_KEY);
  if (v2 && v2.version === 2) return v2;
  // Cleanly retire incompatible v1 (~3.5M) weight blob so ~9.2M initializes cleanly without shape errors
  const old = await idbGet<StoredDenseBrainWeights>(STORE_DENSE_WEIGHTS, LEGACY_DENSE_WEIGHTS_KEY);
  if (old) {
    await idbDelete(STORE_DENSE_WEIGHTS, LEGACY_DENSE_WEIGHTS_KEY);
  }
  return null;
}

export async function clearDenseBrainWeights(): Promise<void> {
  await idbDelete(STORE_DENSE_WEIGHTS, IDB_DENSE_WEIGHTS_KEY);
  await idbDelete(STORE_DENSE_WEIGHTS, LEGACY_DENSE_WEIGHTS_KEY);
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
