import type { SerializedMiMind } from './miNeuralBrain';

const IDB_NAME = 'mi_embodied_brain_db';
const IDB_STORE = 'mind_snapshots';
const IDB_KEY = 'primary_v3_moe';
const LS_FALLBACK_KEY = 'mi_embodied_brain_fallback_v3_moe';

function openBrainDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          db.createObjectStore(IDB_STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function saveMiMindToStorage(mind: SerializedMiMind): Promise<void> {
  const db = await openBrainDb();
  if (db) {
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(IDB_STORE, 'readwrite');
        tx.objectStore(IDB_STORE).put(mind, IDB_KEY);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      db.close();
      return;
    } catch {
      db.close();
    }
  }
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(LS_FALLBACK_KEY, JSON.stringify(mind));
    }
  } catch {
    /* ignore storage quota limits */
  }
}

export async function loadMiMindFromStorage(): Promise<SerializedMiMind | null> {
  const db = await openBrainDb();
  if (db) {
    try {
      const found = await new Promise<SerializedMiMind | null>((resolve) => {
        const tx = db.transaction(IDB_STORE, 'readonly');
        const req = tx.objectStore(IDB_STORE).get(IDB_KEY);
        req.onsuccess = () => resolve((req.result as SerializedMiMind) ?? null);
        req.onerror = () => resolve(null);
      });
      db.close();
      if (found) return found;
    } catch {
      db.close();
    }
  }
  try {
    if (typeof localStorage !== 'undefined') {
      const raw = localStorage.getItem(LS_FALLBACK_KEY);
      if (raw) return JSON.parse(raw) as SerializedMiMind;
    }
  } catch {
    /* ignore corrupt fallback */
  }
  return null;
}

export async function clearMiMindStorage(): Promise<void> {
  const db = await openBrainDb();
  if (db) {
    try {
      await new Promise<void>((resolve) => {
        const tx = db.transaction(IDB_STORE, 'readwrite');
        tx.objectStore(IDB_STORE).delete(IDB_KEY);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      });
    } catch {
      /* ignore */
    } finally {
      db.close();
    }
  }
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.removeItem(LS_FALLBACK_KEY);
    }
  } catch {
    /* ignore */
  }
}

const IDB_CORTEX_KEY = 'cortex_v1_hybrid';
const LS_CORTEX_FALLBACK_KEY = 'mi_cortex_fallback_v1_hybrid';

export async function saveCortexToStorage<T>(cortex: T): Promise<void> {
  const db = await openBrainDb();
  if (db) {
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(IDB_STORE, 'readwrite');
        tx.objectStore(IDB_STORE).put(cortex, IDB_CORTEX_KEY);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      db.close();
      return;
    } catch {
      db.close();
    }
  }
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(LS_CORTEX_FALLBACK_KEY, JSON.stringify(cortex));
    }
  } catch {
    /* ignore quota */
  }
}

export async function loadCortexFromStorage<T>(): Promise<T | null> {
  const db = await openBrainDb();
  if (db) {
    try {
      const found = await new Promise<T | null>((resolve) => {
        const tx = db.transaction(IDB_STORE, 'readonly');
        const req = tx.objectStore(IDB_STORE).get(IDB_CORTEX_KEY);
        req.onsuccess = () => resolve((req.result as T) ?? null);
        req.onerror = () => resolve(null);
      });
      db.close();
      if (found) return found;
    } catch {
      db.close();
    }
  }
  try {
    if (typeof localStorage !== 'undefined') {
      const raw = localStorage.getItem(LS_CORTEX_FALLBACK_KEY);
      if (raw) return JSON.parse(raw) as T;
    }
  } catch {
    /* ignore */
  }
  return null;
}

export async function clearCortexStorage(): Promise<void> {
  const db = await openBrainDb();
  if (db) {
    try {
      await new Promise<void>((resolve) => {
        const tx = db.transaction(IDB_STORE, 'readwrite');
        tx.objectStore(IDB_STORE).delete(IDB_CORTEX_KEY);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      });
    } catch {
      /* ignore */
    } finally {
      db.close();
    }
  }
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.removeItem(LS_CORTEX_FALLBACK_KEY);
    }
  } catch {
    /* ignore */
  }
}

