/**
 * Native Android Upstream `llama.cpp` Unified Multimodal Senses (`miNativeSenses.ts`)
 * -----------------------------------------------------------------------------------
 * Runs `ggml-org/embeddinggemma-2-GGUF` (Text + Vision `mmproj` ONLY — zero audio!)
 * natively outside Android WebView on loopback `127.0.0.1:18082` via `MiLlamaServer`:
 *   - `embeddinggemma-2-Q8_0.gguf` (~310 MB)
 *   - `mmproj-embeddinggemma-2-Q8_0.gguf` (~109 MB)
 *
 * Inside Web Preview (`!Capacitor.isNativePlatform()`), stays safely inert so WebView
 * classic BGE/CLIP & ONNX EmbeddingGemma 2 continue working automatically.
 */

import { useSyncExternalStore } from 'react';
import { Capacitor, type PluginListenerHandle } from '@capacitor/core';
import { Directory, Filesystem } from '@capacitor/filesystem';
import { FileTransfer, type ProgressStatus } from '@capacitor/file-transfer';
import {
  buildEmbeddingImageRequestBody,
  buildEmbeddingTextRequestBody,
  LLAMA_EMBED_PORT,
  MiLlamaServer,
  parseOpenAiEmbeddingResponse,
} from './miLlamaServerBridge';
import {
  buildHfGgufUrl,
  formatGgufSize,
  NATIVE_MODELS_SUBDIR,
  stripFileUriScheme,
} from './miNativeLlm';
import {
  scoreUnifiedImageAgainstLabels,
  UNIFIED_EMBED_DIM,
  type UnifiedTextPurpose,
} from './unifiedSensesUtils';

export const NATIVE_SENSES_REPO = 'ggml-org/embeddinggemma-2-GGUF';
export const NATIVE_SENSES_ENCODER_ID = 'ggml-org/embeddinggemma-2-GGUF';

export interface NativeSensesFileSpec {
  id: 'model' | 'mmproj';
  repo: string;
  filename: string;
  displayName: string;
  approxSizeMb: number;
  minValidBytes: number;
}

export const NATIVE_SENSES_FILES: ReadonlyArray<NativeSensesFileSpec> = [
  {
    id: 'model',
    repo: NATIVE_SENSES_REPO,
    filename: 'embeddinggemma-2-Q8_0.gguf',
    displayName: 'EmbeddingGemma 2 Text/Core (Q8_0)',
    approxSizeMb: 310,
    minValidBytes: 40 * 1024 * 1024,
  },
  {
    id: 'mmproj',
    repo: NATIVE_SENSES_REPO,
    filename: 'mmproj-embeddinggemma-2-Q8_0.gguf',
    displayName: 'EmbeddingGemma 2 Vision mmproj (Q8_0)',
    approxSizeMb: 109,
    minValidBytes: 15 * 1024 * 1024,
  },
];

export const NATIVE_SENSES_APPROX_TOTAL_MB = 419;
const PROGRESS_EMIT_INTERVAL_MS = 250;

export type NativeSensesStatus =
  | 'not_downloaded'
  | 'downloading'
  | 'on_disk'
  | 'loading'
  | 'ready'
  | 'error';

export interface NativeSensesDiskFile {
  id: 'model' | 'mmproj';
  filename: string;
  displayName: string;
  sizeBytes: number;
  uri: string;
  present: boolean;
  isLoaded: boolean;
}

export interface NativeSensesSnapshot {
  isNativePlatform: boolean;
  port: number;
  status: NativeSensesStatus;
  activeFile: string;
  downloadedBytes: number;
  totalBytes: number;
  progressPercent: number;
  diskFiles: NativeSensesDiskFile[];
  totalDiskBytes: number;
  allFilesOnDisk: boolean;
  lastLatencyMs: number;
  lastError: string | null;
  scannedAt: number;
}

type NativeSensesLogSink = (
  level: 'info' | 'ok' | 'warn' | 'error',
  category: 'UNIFIED' | 'CACHE',
  message: string,
) => void;

/**
 * Pure helper: computes combined download progress across the two EmbeddingGemma 2 GGUF files.
 */
export function computeCombinedSensesProgress(params: {
  completedBytesBeforeCurrent: number;
  currentFileDownloadedBytes: number;
  currentFileTotalBytes: number;
  remainingApproxBytes: number;
}): { downloadedBytes: number; totalBytes: number; percent: number } {
  const downloadedBytes = Math.max(
    0,
    params.completedBytesBeforeCurrent + Math.max(0, params.currentFileDownloadedBytes),
  );
  const totalBytes = Math.max(
    downloadedBytes,
    params.completedBytesBeforeCurrent +
      Math.max(0, params.currentFileTotalBytes) +
      Math.max(0, params.remainingApproxBytes),
  );
  const percent =
    totalBytes > 0 ? Math.max(0, Math.min(100, Math.round((downloadedBytes / totalBytes) * 100))) : 0;
  return { downloadedBytes, totalBytes, percent };
}

/**
 * Encodes a 224x224 RGBA buffer into a compact JPEG data URL (`data:image/jpeg;base64,...`)
 * using a single lazily-allocated offscreen canvas (zero per-frame canvas leaks).
 */
let _jpegScratchCanvas: HTMLCanvasElement | null = null;
let _jpegScratchImageData: ImageData | null = null;

export function encodeRgba224ToJpegDataUrl(
  rgba224: Uint8ClampedArray,
  width = 224,
  height = 224,
  quality = 0.85,
): string | null {
  if (typeof document === 'undefined' || rgba224.length < width * height * 4) {
    return null;
  }
  if (!_jpegScratchCanvas) {
    _jpegScratchCanvas = document.createElement('canvas');
    _jpegScratchCanvas.width = width;
    _jpegScratchCanvas.height = height;
  }
  if (_jpegScratchCanvas.width !== width || _jpegScratchCanvas.height !== height) {
    _jpegScratchCanvas.width = width;
    _jpegScratchCanvas.height = height;
    _jpegScratchImageData = null;
  }
  const ctx = _jpegScratchCanvas.getContext('2d');
  if (!ctx) return null;
  if (!_jpegScratchImageData) {
    _jpegScratchImageData = ctx.createImageData(width, height);
  }
  _jpegScratchImageData.data.set(rgba224.subarray(0, width * height * 4));
  ctx.putImageData(_jpegScratchImageData, 0, 0);
  try {
    return _jpegScratchCanvas.toDataURL('image/jpeg', quality);
  } catch {
    return null;
  }
}

class MiNativeSensesManager {
  private readonly isNative: boolean;
  private readonly port = LLAMA_EMBED_PORT;
  private readonly ctxSize = 8192;
  private readonly batchSize = 2048;
  private readonly threads = 4;

  private status: NativeSensesStatus = 'not_downloaded';
  private activeFile = '';
  private downloadedBytes = 0;
  private totalBytes = NATIVE_SENSES_APPROX_TOTAL_MB * 1024 * 1024;
  private progressPercent = 0;
  private diskFiles: NativeSensesDiskFile[];
  private lastLatencyMs = 0;
  private lastError: string | null = null;
  private scannedAt = 0;
  private busy = false;
  private unloadHooksInstalled = false;

  // Cached classification label vectors so repeated glances don't re-embed labels every time
  private labelEmbedCache = new Map<string, Float32Array>();

  private logSink: NativeSensesLogSink | null = null;
  private statusChangeHooks = new Set<(ready: boolean) => void>();
  private listeners = new Set<() => void>();
  private snapshotCache: NativeSensesSnapshot | null = null;

  constructor() {
    let native = false;
    try {
      native = Boolean(Capacitor.isNativePlatform());
    } catch {
      native = false;
    }
    this.isNative = native;
    this.diskFiles = NATIVE_SENSES_FILES.map((spec) => ({
      id: spec.id,
      filename: spec.filename,
      displayName: spec.displayName,
      sizeBytes: 0,
      uri: '',
      present: false,
      isLoaded: false,
    }));

    if (this.isNative) {
      this.installLifecycleHooks();
    }
  }

  public setLogSink(sink: NativeSensesLogSink): void {
    this.logSink = sink;
  }

  public onStatusChange(hook: (ready: boolean) => void): () => void {
    this.statusChangeHooks.add(hook);
    return () => {
      this.statusChangeHooks.delete(hook);
    };
  }

  private log(
    level: 'info' | 'ok' | 'warn' | 'error',
    category: 'UNIFIED' | 'CACHE',
    message: string,
  ): void {
    this.logSink?.(level, category, message);
  }

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(): void {
    const totalDiskBytes = this.diskFiles.reduce((acc, f) => acc + f.sizeBytes, 0);
    const allFilesOnDisk = this.diskFiles.every((f) => f.present);
    this.snapshotCache = {
      isNativePlatform: this.isNative,
      port: this.port,
      status: this.status,
      activeFile: this.activeFile,
      downloadedBytes: this.downloadedBytes,
      totalBytes: this.totalBytes,
      progressPercent: this.progressPercent,
      diskFiles: this.diskFiles.map((f) => ({ ...f })),
      totalDiskBytes,
      allFilesOnDisk,
      lastLatencyMs: this.lastLatencyMs,
      lastError: this.lastError,
      scannedAt: this.scannedAt,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): NativeSensesSnapshot {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  }

  public isNativePlatform(): boolean {
    return this.isNative;
  }

  public isReady(): boolean {
    return this.isNative && this.status === 'ready';
  }

  public isBusy(): boolean {
    return this.busy || this.status === 'downloading' || this.status === 'loading';
  }

  private installLifecycleHooks(): void {
    if (this.unloadHooksInstalled || typeof window === 'undefined') return;
    this.unloadHooksInstalled = true;
    const stopSafe = () => {
      if (this.status === 'ready') {
        void this.unload();
      }
    };
    window.addEventListener('beforeunload', stopSafe);
    window.addEventListener('pagehide', stopSafe);
  }

  private async ensureModelsDirectory(): Promise<void> {
    if (!this.isNative) return;
    try {
      await Filesystem.mkdir({
        path: NATIVE_MODELS_SUBDIR,
        directory: Directory.Data,
        recursive: true,
      });
    } catch {
      // Directory already exists
    }
  }

  private async getFileUri(filename: string): Promise<string> {
    const { uri } = await Filesystem.getUri({
      path: `${NATIVE_MODELS_SUBDIR}/${filename}`,
      directory: Directory.Data,
    });
    return uri;
  }

  /**
   * Scans `Directory.Data/models/` for BOTH `embeddinggemma-2-Q8_0.gguf` and `mmproj-embeddinggemma-2-Q8_0.gguf`.
   * Called lazily on Settings -> Files or user action — never on Settings open!
   */
  public async scanDiskFiles(): Promise<NativeSensesDiskFile[]> {
    if (!this.isNative) {
      this.scannedAt = Date.now();
      this.emit();
      return this.diskFiles;
    }

    await this.ensureModelsDirectory();

    const updated: NativeSensesDiskFile[] = [];
    for (const spec of NATIVE_SENSES_FILES) {
      let sizeBytes = 0;
      let uri = '';
      let present = false;
      try {
        const st = await Filesystem.stat({
          path: `${NATIVE_MODELS_SUBDIR}/${spec.filename}`,
          directory: Directory.Data,
        });
        sizeBytes = Number(st.size) || 0;
        uri = st.uri || (await this.getFileUri(spec.filename));
        present = sizeBytes >= spec.minValidBytes;
      } catch {
        present = false;
      }
      updated.push({
        id: spec.id,
        filename: spec.filename,
        displayName: spec.displayName,
        sizeBytes,
        uri,
        present,
        isLoaded: this.status === 'ready' && present,
      });
    }

    this.diskFiles = updated;
    this.scannedAt = Date.now();

    if (this.status !== 'downloading' && this.status !== 'loading' && this.status !== 'ready') {
      const allPresent = updated.every((f) => f.present);
      this.status = allPresent ? 'on_disk' : 'not_downloaded';
      if (allPresent) {
        const total = updated.reduce((a, f) => a + f.sizeBytes, 0);
        this.downloadedBytes = total;
        this.totalBytes = total;
        this.progressPercent = 100;
      }
    }

    this.emit();
    return updated;
  }

  /**
   * Downloads BOTH `embeddinggemma-2-Q8_0.gguf` (~310 MB) and `mmproj-embeddinggemma-2-Q8_0.gguf` (~109 MB)
   * directly to disk via `@capacitor/file-transfer` with combined progress throttled at >= 250ms.
   */
  public async downloadFiles(): Promise<boolean> {
    if (!this.isNative) {
      this.log('warn', 'UNIFIED', 'Native EmbeddingGemma 2 GGUF download is Android APK only.');
      return false;
    }
    if (this.busy) {
      this.log('warn', 'UNIFIED', 'Native Unified Senses operation already in progress.');
      return false;
    }

    this.busy = true;
    this.status = 'downloading';
    this.lastError = null;
    this.downloadedBytes = 0;
    this.totalBytes = NATIVE_SENSES_APPROX_TOTAL_MB * 1024 * 1024;
    this.progressPercent = 0;
    this.activeFile = NATIVE_SENSES_FILES[0].filename;
    this.emit();

    this.log(
      'info',
      'UNIFIED',
      '[NATIVE SENSES] Downloading EmbeddingGemma 2 (Text + Vision mmproj · ~419 MB, zero audio)...',
    );

    let completedBytesBeforeCurrent = 0;

    try {
      await this.ensureModelsDirectory();
      const existing = await this.scanDiskFiles();

      for (let i = 0; i < NATIVE_SENSES_FILES.length; i += 1) {
        const spec = NATIVE_SENSES_FILES[i];
        const already = existing.find((f) => f.id === spec.id);
        if (already && already.present) {
          completedBytesBeforeCurrent += already.sizeBytes;
          continue;
        }

        const remainingApproxBytes = NATIVE_SENSES_FILES.slice(i + 1).reduce(
          (acc, nextSpec) => acc + nextSpec.approxSizeMb * 1024 * 1024,
          0,
        );
        const url = buildHfGgufUrl(spec.repo, spec.filename);
        const targetUri = await this.getFileUri(spec.filename);
        this.activeFile = spec.filename;
        this.emit();

        let lastEmitAt = 0;
        let progressHandle: PluginListenerHandle | null = null;
        try {
          progressHandle = await FileTransfer.addListener('progress', (ev: ProgressStatus) => {
            if (ev.type !== 'download') return;
            if (ev.url && ev.url !== url) return;
            const now = Date.now();
            const fileDown = Math.max(0, Number(ev.bytes) || 0);
            const fileTotal = Math.max(
              fileDown,
              Number(ev.contentLength) || spec.approxSizeMb * 1024 * 1024,
            );
            const combined = computeCombinedSensesProgress({
              completedBytesBeforeCurrent,
              currentFileDownloadedBytes: fileDown,
              currentFileTotalBytes: fileTotal,
              remainingApproxBytes,
            });
            this.downloadedBytes = combined.downloadedBytes;
            this.totalBytes = combined.totalBytes;
            this.progressPercent = combined.percent;

            if (now - lastEmitAt >= PROGRESS_EMIT_INTERVAL_MS || combined.percent >= 100) {
              lastEmitAt = now;
              this.emit();
            }
          });

          await FileTransfer.downloadFile({
            url,
            path: targetUri,
            progress: true,
            connectTimeout: 30_000,
            readTimeout: 0,
          });
        } finally {
          if (progressHandle) {
            try {
              await progressHandle.remove();
            } catch {
              // ignore
            }
          }
        }

        const stat = await Filesystem.stat({
          path: `${NATIVE_MODELS_SUBDIR}/${spec.filename}`,
          directory: Directory.Data,
        });
        const finalSize = Number(stat.size) || 0;
        if (finalSize < spec.minValidBytes) {
          try {
            await Filesystem.deleteFile({
              path: `${NATIVE_MODELS_SUBDIR}/${spec.filename}`,
              directory: Directory.Data,
            });
          } catch {
            // ignore
          }
          throw new Error(
            `${spec.filename} looks truncated (${formatGgufSize(finalSize)}) — please retry.`,
          );
        }
        completedBytesBeforeCurrent += finalSize;
        this.log(
          'ok',
          'UNIFIED',
          `[NATIVE SENSES] Saved ${spec.filename} (${formatGgufSize(finalSize)}).`,
        );
      }

      this.activeFile = '';
      this.status = 'on_disk';
      this.progressPercent = 100;
      this.lastError = null;
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.status = 'error';
      this.lastError = msg;
      this.activeFile = '';
      this.log('error', 'UNIFIED', `[NATIVE SENSES] Download failed: ${msg}`);
      return false;
    } finally {
      this.busy = false;
      await this.scanDiskFiles();
      this.emit();
    }
  }

  /**
   * Starts the native EmbeddingGemma 2 sidecar on `127.0.0.1:18082` (`slot: 'embed'`,
   * `ctxSize: 8192`, `batchSize: 2048`, `threads: 4`, `embeddings: true`, `mmprojPath`).
   */
  public async load(): Promise<boolean> {
    if (!this.isNative) {
      this.log('warn', 'UNIFIED', 'Native EmbeddingGemma 2 sidecar is Android APK only.');
      return false;
    }
    if (this.busy) return false;
    if (this.status === 'ready') return true;

    this.busy = true;
    this.status = 'loading';
    this.lastError = null;
    this.emit();

    try {
      const files = await this.scanDiskFiles();
      const modelFile = files.find((f) => f.id === 'model');
      const mmprojFile = files.find((f) => f.id === 'mmproj');

      if (!modelFile?.present || !mmprojFile?.present) {
        throw new Error('Download both EmbeddingGemma 2 GGUF & mmproj files first.');
      }

      const t0 = performance.now();
      this.log(
        'info',
        'UNIFIED',
        `[NATIVE SENSES] Launching upstream llama-server (EmbeddingGemma 2 + Vision mmproj) on 127.0.0.1:${this.port}...`,
      );

      const started = await MiLlamaServer.startServer({
        slot: 'embed',
        modelPath: stripFileUriScheme(modelFile.uri),
        mmprojPath: stripFileUriScheme(mmprojFile.uri),
        port: this.port,
        ctxSize: this.ctxSize,
        batchSize: this.batchSize,
        threads: this.threads,
        embeddings: true,
      });

      if (!started.ok) {
        throw new Error('MiLlamaServer.startServer(embed) returned ok=false');
      }

      this.labelEmbedCache.clear();
      this.status = 'ready';
      this.lastError = null;
      this.diskFiles = this.diskFiles.map((f) => ({ ...f, isLoaded: f.present }));

      const elapsedSec = ((performance.now() - t0) / 1000).toFixed(1);
      this.log(
        'ok',
        'UNIFIED',
        `[NATIVE SENSES] EmbeddingGemma 2 (768d Text + Vision) active on 127.0.0.1:${started.port} in ${elapsedSec}s (zero WebView RAM).`,
      );
      this.statusChangeHooks.forEach((fn) => fn(true));
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.status = this.diskFiles.every((f) => f.present) ? 'on_disk' : 'error';
      this.lastError = msg;
      this.log('error', 'UNIFIED', `[NATIVE SENSES] Failed to start sidecar: ${msg}`);
      return false;
    } finally {
      this.busy = false;
      this.emit();
    }
  }

  public async unload(): Promise<void> {
    if (!this.isNative) return;
    const wasReady = this.status === 'ready';
    try {
      await MiLlamaServer.stopServer({ slot: 'embed' });
    } catch {
      // ignore if already stopped
    }
    this.labelEmbedCache.clear();
    this.diskFiles = this.diskFiles.map((f) => ({ ...f, isLoaded: false }));
    this.status = this.diskFiles.every((f) => f.present) ? 'on_disk' : 'not_downloaded';
    if (wasReady) {
      this.log('info', 'UNIFIED', '[NATIVE SENSES] Stopped EmbeddingGemma 2 sidecar.');
      this.statusChangeHooks.forEach((fn) => fn(false));
    }
    this.emit();
  }

  public async deleteDiskFile(filename: string): Promise<boolean> {
    if (!this.isNative || !filename) return false;
    if (this.status === 'ready') {
      await this.unload();
    }
    try {
      await Filesystem.deleteFile({
        path: `${NATIVE_MODELS_SUBDIR}/${filename}`,
        directory: Directory.Data,
      });
      this.log('info', 'CACHE', `[NATIVE SENSES] Deleted ${filename} from device storage.`);
      await this.scanDiskFiles();
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.log('warn', 'CACHE', `[NATIVE SENSES] Failed to delete ${filename}: ${msg}`);
      await this.scanDiskFiles();
      return false;
    }
  }

  public async deleteAllFiles(): Promise<boolean> {
    if (!this.isNative) return false;
    if (this.status === 'ready') {
      await this.unload();
    }
    for (const spec of NATIVE_SENSES_FILES) {
      try {
        await Filesystem.deleteFile({
          path: `${NATIVE_MODELS_SUBDIR}/${spec.filename}`,
          directory: Directory.Data,
        });
      } catch {
        // ignore missing file
      }
    }
    this.status = 'not_downloaded';
    this.downloadedBytes = 0;
    this.progressPercent = 0;
    this.lastError = null;
    this.log('info', 'CACHE', '[NATIVE SENSES] Deleted EmbeddingGemma 2 GGUF + mmproj files.');
    await this.scanDiskFiles();
    return true;
  }

  public async getServerLogs(): Promise<string[]> {
    if (!this.isNative) return [];
    try {
      const st = await MiLlamaServer.getStatus({ slot: 'embed' });
      return Array.isArray(st.logs) ? st.logs : [];
    } catch {
      return [];
    }
  }

  /**
   * Generates a 768-dim L2-normalized text embedding via native `127.0.0.1:18082/v1/embeddings`
   * formatted with exact EmbeddingGemma 2 task prefixes.
   */
  public async embedText(
    text: string,
    purpose: UnifiedTextPurpose = 'query',
    title?: string | null,
  ): Promise<{ vector: Float32Array; latencyMs: number } | null> {
    if (!this.isReady()) return null;
    const t0 = performance.now();
    try {
      const payload = buildEmbeddingTextRequestBody(text, purpose, title);
      const resp = await MiLlamaServer.httpRequest({
        port: this.port,
        path: '/v1/embeddings',
        method: 'POST',
        body: JSON.stringify(payload),
        timeoutMs: 25_000,
      });
      if (resp.status < 200 || resp.status >= 300) {
        return null;
      }
      const vec = parseOpenAiEmbeddingResponse(resp.body, UNIFIED_EMBED_DIM);
      if (!vec) return null;
      const latencyMs = Math.max(1, Math.round(performance.now() - t0));
      this.lastLatencyMs = latencyMs;
      return { vector: vec, latencyMs };
    } catch {
      return null;
    }
  }

  /**
   * Generates a 768-dim L2-normalized visual embedding via native `127.0.0.1:18082/v1/embeddings`
   * sending a compact `224x224` JPEG data URL with ZERO text prefix.
   */
  public async embedImage(
    rgba224: Uint8ClampedArray,
  ): Promise<{ vector: Float32Array; latencyMs: number } | null> {
    if (!this.isReady()) return null;
    const jpegUrl = encodeRgba224ToJpegDataUrl(rgba224, 224, 224, 0.85);
    if (!jpegUrl) return null;

    const t0 = performance.now();
    try {
      const payload = buildEmbeddingImageRequestBody(jpegUrl);
      const resp = await MiLlamaServer.httpRequest({
        port: this.port,
        path: '/v1/embeddings',
        method: 'POST',
        body: JSON.stringify(payload),
        timeoutMs: 30_000,
      });
      if (resp.status < 200 || resp.status >= 300) {
        return null;
      }
      const vec = parseOpenAiEmbeddingResponse(resp.body, UNIFIED_EMBED_DIM);
      if (!vec) return null;
      const latencyMs = Math.max(1, Math.round(performance.now() - t0));
      this.lastLatencyMs = latencyMs;
      return { vector: vec, latencyMs };
    } catch {
      return null;
    }
  }

  /**
   * Zero-shot sight scoring in the shared 768-dim EmbeddingGemma 2 space with cached label embeddings.
   */
  public async scoreImageAgainstLabels(
    rgba224: Uint8ClampedArray,
    labels: ReadonlyArray<string>,
  ): Promise<{
    vector: Float32Array;
    scores: Array<{ label: string; score: number }>;
    latencyMs: number;
  } | null> {
    if (!this.isReady() || labels.length === 0) return null;
    const t0 = performance.now();
    const imgRes = await this.embedImage(rgba224);
    if (!imgRes) return null;

    const labelVecs: Array<{ label: string; vector: Float32Array }> = [];
    for (const label of labels) {
      let cached = this.labelEmbedCache.get(label);
      if (!cached) {
        const textRes = await this.embedText(label, 'classification');
        if (!textRes) continue;
        cached = textRes.vector;
        this.labelEmbedCache.set(label, cached);
        if (this.labelEmbedCache.size > 256) {
          const oldest = this.labelEmbedCache.keys().next().value;
          if (oldest !== undefined) this.labelEmbedCache.delete(oldest);
        }
      }
      labelVecs.push({ label, vector: cached });
    }

    const ranked = scoreUnifiedImageAgainstLabels(imgRes.vector, labelVecs).map((r) => ({
      label: r.label,
      score: r.score,
    }));
    const latencyMs = Math.max(1, Math.round(performance.now() - t0));
    this.lastLatencyMs = latencyMs;
    return { vector: imgRes.vector, scores: ranked, latencyMs };
  }
}

export const miNativeSenses = new MiNativeSensesManager();

export function useNativeSensesSnapshot(): NativeSensesSnapshot {
  return useSyncExternalStore(
    (cb) => miNativeSenses.subscribe(cb),
    () => miNativeSenses.getSnapshot(),
    () => miNativeSenses.getSnapshot(),
  );
}
