/**
 * Pure Resumable Download Formatting & Partial-State Helpers (`downloadResumeUtils.ts`)
 * -------------------------------------------------------------------------------------
 * Zero Capacitor/DOM dependencies so unit tests run directly in Node (`node:test`).
 */

export type DownloadTransferStatus = 'downloading' | 'retrying' | 'paused';

export interface PartialDownloadEntry {
  filename: string;
  partialBytes: number;
  updatedAt: number;
}

export interface ActiveDownloadProgressState {
  filename: string;
  downloadedBytes: number;
  totalBytes: number;
  speedBytesPerSec: number;
  percent: number;
  status: DownloadTransferStatus;
  attempt: number;
  maxAttempts: number;
}

export const DEFAULT_DOWNLOAD_MAX_RETRIES = 8;

/**
 * Formats byte counts cleanly for 64-bit model sizes (KB, MB, or GB — e.g. `1.42 GB`, `388 MB`, `42.5 MB`).
 */
export function formatBytesHuman(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) {
    return `${gb.toFixed(2)} GB`;
  }
  const mb = bytes / (1024 * 1024);
  if (mb >= 100) {
    return `${Math.round(mb)} MB`;
  }
  if (mb >= 1) {
    return `${mb.toFixed(1)} MB`;
  }
  const kb = Math.max(1, Math.round(bytes / 1024));
  return `${kb} KB`;
}

/**
 * Formats transfer speed (`MB/s` or `KB/s`), returning empty string when speed is 0 / warming up.
 */
export function formatDownloadSpeed(speedBytesPerSec: number): string {
  if (!Number.isFinite(speedBytesPerSec) || speedBytesPerSec <= 0) return '';
  const mbPerSec = speedBytesPerSec / (1024 * 1024);
  if (mbPerSec >= 0.1) {
    return `${mbPerSec.toFixed(1)} MB/s`;
  }
  const kbPerSec = Math.max(1, Math.round(speedBytesPerSec / 1024));
  return `${kbPerSec} KB/s`;
}

/**
 * Formats the live download progress readout: `1.42 GB / 3.11 GB · 8.4 MB/s` or `412 MB / 855 MB`.
 */
export function formatActiveDownloadMetrics(
  downloadedBytes: number,
  totalBytes: number,
  speedBytesPerSec: number,
): string {
  const safeDown = Math.max(0, Number.isFinite(downloadedBytes) ? downloadedBytes : 0);
  const safeTotal = Math.max(0, Number.isFinite(totalBytes) ? totalBytes : 0);
  const sizePart =
    safeTotal > 0
      ? `${formatBytesHuman(safeDown)} / ${formatBytesHuman(Math.max(safeDown, safeTotal))}`
      : `${formatBytesHuman(safeDown)} downloaded`;
  const speedPart = formatDownloadSpeed(speedBytesPerSec);
  return speedPart ? `${sizePart} · ${speedPart}` : sizePart;
}

/**
 * Formats the primary Resume CTA label when a `.part` file exists on disk.
 */
export function formatResumeButtonLabel(partialBytes: number): string {
  return `Resume (${formatBytesHuman(partialBytes)} saved)`;
}

/**
 * Formats the live reconnecting banner when the native downloader is auto-retrying after a network drop.
 */
export function formatReconnectingBanner(
  attempt: number,
  maxAttempts: number,
  savedBytes: number,
): string {
  const safeAttempt = Math.max(1, Math.round(Number.isFinite(attempt) ? attempt : 1));
  const safeMax = Math.max(
    safeAttempt,
    Math.round(Number.isFinite(maxAttempts) && maxAttempts > 0 ? maxAttempts : DEFAULT_DOWNLOAD_MAX_RETRIES),
  );
  return `Reconnecting (attempt ${safeAttempt}/${safeMax}) — keeping ${formatBytesHuman(savedBytes)} saved...`;
}

/**
 * Normalizes a list of native partial download entries into a lowercase-keyed lookup map.
 */
export function normalizePartialDownloadsMap(
  partials: ReadonlyArray<PartialDownloadEntry> | null | undefined,
): Record<string, PartialDownloadEntry> {
  const out: Record<string, PartialDownloadEntry> = {};
  if (!Array.isArray(partials)) return out;
  for (const item of partials) {
    if (!item || typeof item.filename !== 'string') continue;
    const filename = item.filename.trim();
    const partialBytes = Number(item.partialBytes) || 0;
    if (!filename || partialBytes <= 0) continue;
    out[filename.toLowerCase()] = {
      filename,
      partialBytes,
      updatedAt: Number(item.updatedAt) || 0,
    };
  }
  return out;
}

/**
 * Case-insensitive lookup for a single filename in a partial downloads map.
 */
export function lookupPartialDownload(
  map: Record<string, PartialDownloadEntry> | null | undefined,
  filename: string,
): PartialDownloadEntry | null {
  if (!map || !filename) return null;
  const key = filename.trim().toLowerCase();
  return map[key] ?? null;
}

/**
 * Aggregates partial download bytes across multiple filenames (e.g. Slot 2 GGUF + mmproj bundle).
 */
export function sumPartialsForFilenames(
  map: Record<string, PartialDownloadEntry> | null | undefined,
  filenames: ReadonlyArray<string>,
): { totalSavedBytes: number; matchingFilenames: string[] } {
  if (!map) return { totalSavedBytes: 0, matchingFilenames: [] };
  let totalSavedBytes = 0;
  const matchingFilenames: string[] = [];
  for (const name of filenames) {
    const entry = lookupPartialDownload(map, name);
    if (entry && entry.partialBytes > 0) {
      totalSavedBytes += entry.partialBytes;
      matchingFilenames.push(entry.filename);
    }
  }
  return { totalSavedBytes, matchingFilenames };
}
