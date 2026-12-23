export type CustomMusicSlot = 'default_bgm' | 'carousel_bgm';

export interface StoredCustomTrack {
  slot: CustomMusicSlot;
  name: string;
  mimeType: string;
  bytes: ArrayBuffer;
  updatedAt: number;
}

export interface CustomTrackInfo {
  slot: CustomMusicSlot;
  name: string;
  source: 'uploaded' | 'bundled' | 'synth';
  sizeBytes?: number;
}

export interface CustomMusicStateSnapshot {
  default_bgm: CustomTrackInfo;
  carousel_bgm: CustomTrackInfo;
}

const DB_NAME = 'mi_custom_music_v1';
const STORE_NAME = 'tracks';
const DB_VERSION = 1;

function hasIndexedDb(): boolean {
  return typeof indexedDB !== 'undefined' && indexedDB !== null;
}

function openMusicDb(): Promise<IDBDatabase | null> {
  if (!hasIndexedDb()) return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'slot' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

/**
 * Validates that an ArrayBuffer looks like real audio data rather than empty bytes
 * or an SPA HTML fallback (`index.html`) returned by a dev/static server.
 */
export function validateAudioArrayBuffer(
  bytes: ArrayBuffer,
  contentType?: string | null,
): boolean {
  if (!bytes || bytes.byteLength < 64) return false;

  const ct = (contentType || '').toLowerCase().trim();
  if (ct.includes('text/html') || ct.includes('application/xhtml') || ct.includes('text/plain')) {
    return false;
  }

  // Inspect leading bytes to reject accidental HTML/XML/JSON payloads even if content-type is omitted
  const view = new Uint8Array(bytes, 0, Math.min(32, bytes.byteLength));
  let asciiPrefix = '';
  for (let i = 0; i < view.length; i++) {
    const ch = view[i];
    if (ch >= 32 && ch <= 126) {
      asciiPrefix += String.fromCharCode(ch);
    } else if (ch === 9 || ch === 10 || ch === 13) {
      asciiPrefix += ' ';
    }
  }
  const trimmed = asciiPrefix.trimStart().toLowerCase();
  if (
    trimmed.startsWith('<!doctype') ||
    trimmed.startsWith('<html') ||
    trimmed.startsWith('<?xml') ||
    trimmed.startsWith('<head') ||
    trimmed.startsWith('<script')
  ) {
    return false;
  }

  if (
    ct.startsWith('audio/') ||
    ct === 'application/ogg' ||
    ct === 'video/mp4' ||
    ct === 'video/webm'
  ) {
    return true;
  }

  // Check common binary audio container signatures when content-type is generic/empty
  // ID3 (MP3), RIFF (WAV), OggS (OGG/Opus), fLaC (FLAC), ftyp (M4A/MP4), EBML (WebM/MKA), MPEG frame sync
  const isId3 = view[0] === 0x49 && view[1] === 0x44 && view[2] === 0x33;
  const isRiff = view[0] === 0x52 && view[1] === 0x49 && view[2] === 0x46 && view[3] === 0x46;
  const isOgg = view[0] === 0x4f && view[1] === 0x67 && view[2] === 0x67 && view[3] === 0x53;
  const isFlac = view[0] === 0x66 && view[1] === 0x4c && view[2] === 0x61 && view[3] === 0x43;
  const isMpegSync = view[0] === 0xff && (view[1] & 0xe0) === 0xe0;
  const isEbml = view[0] === 0x1a && view[1] === 0x45 && view[2] === 0xdf && view[3] === 0xa3;
  const isFtyp =
    view.length >= 8 &&
    view[4] === 0x66 &&
    view[5] === 0x74 &&
    view[6] === 0x79 &&
    view[7] === 0x70;

  return isId3 || isRiff || isOgg || isFlac || isMpegSync || isEbml || isFtyp;
}

export async function saveCustomMusicTrack(
  slot: CustomMusicSlot,
  name: string,
  mimeType: string,
  bytes: ArrayBuffer,
): Promise<StoredCustomTrack> {
  const record: StoredCustomTrack = {
    slot,
    name,
    mimeType: mimeType || 'audio/mpeg',
    bytes,
    updatedAt: Date.now(),
  };
  const db = await openMusicDb();
  if (!db) return record;

  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    } catch {
      resolve();
    }
  });
  try {
    db.close();
  } catch {
    /* ignore */
  }
  return record;
}

export async function loadCustomMusicTrack(
  slot: CustomMusicSlot,
): Promise<StoredCustomTrack | null> {
  const db = await openMusicDb();
  if (!db) return null;

  const result = await new Promise<StoredCustomTrack | null>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(slot);
      req.onsuccess = () => {
        const val = req.result as StoredCustomTrack | undefined;
        if (val && val.bytes instanceof ArrayBuffer && val.bytes.byteLength >= 64) {
          resolve(val);
        } else {
          resolve(null);
        }
      };
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  try {
    db.close();
  } catch {
    /* ignore */
  }
  return result;
}

export async function deleteCustomMusicTrack(slot: CustomMusicSlot): Promise<void> {
  const db = await openMusicDb();
  if (!db) return;

  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete(slot);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    } catch {
      resolve();
    }
  });
  try {
    db.close();
  } catch {
    /* ignore */
  }
}
