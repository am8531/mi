/**
 * Native Android Upstream `llama.cpp` Unified Multimodal Senses (`miNativeSenses.ts`)
 * -----------------------------------------------------------------------------------
 * Runs `ggml-org/embeddinggemma-2-GGUF` (Text + Vision `mmproj` ONLY — zero audio!)
 * natively outside Android WebView on loopback `127.0.0.1:18082` (`--parallel 2`) via `MiLlamaServer`:
 *   - `embeddinggemma-2-Q8_0.gguf` (~310 MB)
 *   - `mmproj-embeddinggemma-2-Q8_0.gguf` (~109 MB)
 *
 * Ears (`embedText`) and Eyes (`embedImage`) run on completely independent lanes (zero shared mutex)
 * so ~30ms text embeddings never stall behind an ongoing 192x192 vision frame!
 * Inside Web Preview (`!Capacitor.isNativePlatform()`), stays cleanly inert while Mi's built-in
 * 9.48M local JS cortex provides instant embeddings & telemetry.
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
import { computePacketsPerSec } from './neuralWaveformMath';
import {
  scoreUnifiedImageAgainstLabels,
  UNIFIED_EMBED_DIM,
  type UnifiedTextPurpose,
} from './unifiedSensesUtils';

export const NATIVE_SENSES_REPO = 'ggml-org/embeddinggemma-2-GGUF';
export const NATIVE_SENSES_ENCODER_ID = 'ggml-org/embeddinggemma-2-GGUF';
export const LIVE_EYES_CAPTURE_SIZE = 192;
export const LIVE_EYES_JPEG_QUALITY = 0.68;
export const LIVE_EYES_ACTIVE_INTERVAL_MS = 350;
export const LIVE_EYES_IDLE_INTERVAL_MS = 1000;
export const LIVE_EYES_MAX_INTERVAL_MS = 2000;
export const LIVE_EYES_STATIC_SKIP_MAX_MS = 2500;
export const LIVE_EYES_DIFF_THRESHOLD = 0.006;
export const LIVE_EYES_ACTIVITY_WINDOW_MS = 12_000;
export const LIVE_EYES_INTERVAL_MS = LIVE_EYES_ACTIVE_INTERVAL_MS;

const LIVE_EYES_STORAGE_KEY = 'mi_native_live_eyes_v1';

/**
 * Computes the next chained `setTimeout` delay for Mi's Live Eyes loop.
 * Enforces `350ms` active / `1000ms` idle cadence with a strict self-throttling
 * duty-cycle floor (`lastEmbedLatencyMs * 3`, capped at `2000ms`) so Slot 2
 * never exceeds ~25% duty cycle and never queues overlapping calls.
 */
export function computeAdaptiveLiveEyesDelayMs(
  isActive: boolean,
  lastEmbedLatencyMs: number,
): number {
  const targetMs = isActive ? LIVE_EYES_ACTIVE_INTERVAL_MS : LIVE_EYES_IDLE_INTERVAL_MS;
  const safeLatency = Number.isFinite(lastEmbedLatencyMs) ? Math.max(0, lastEmbedLatencyMs) : 0;
  const dutyFloorMs = Math.round(safeLatency * 3);
  return Math.min(LIVE_EYES_MAX_INTERVAL_MS, Math.max(targetMs, dutyFloorMs));
}

/**
 * Zero-allocation 16x16 grayscale luma sampler and normalized frame-diff ratio in [0, 1].
 * Writes the current 256-byte luma grid into `currLuma256` and compares against `prevLuma256`.
 * Returns `1.0` when `hasPrev` is false so the very first frame is always embedded.
 */
export function computeLuma16x16DiffRatio(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  prevLuma256: Uint8Array,
  currLuma256: Uint8Array,
  hasPrev: boolean,
): number {
  if (width <= 0 || height <= 0 || rgba.length < width * height * 4) {
    return 1.0;
  }
  let totalAbsDiff = 0;
  for (let gy = 0; gy < 16; gy++) {
    const py = Math.min(height - 1, Math.floor(((gy + 0.5) * height) / 16));
    const rowOff = py * width;
    for (let gx = 0; gx < 16; gx++) {
      const px = Math.min(width - 1, Math.floor(((gx + 0.5) * width) / 16));
      const idx = (rowOff + px) * 4;
      // Fast integer Rec.601 luma approximation in [0..255]
      const luma = (rgba[idx] * 77 + rgba[idx + 1] * 150 + rgba[idx + 2] * 29) >> 8;
      const cell = (gy << 4) | gx;
      currLuma256[cell] = luma;
      if (hasPrev) {
        const d = luma - prevLuma256[cell];
        totalAbsDiff += d < 0 ? -d : d;
      }
    }
  }
  if (!hasPrev) return 1.0;
  return totalAbsDiff / (256 * 255);
}

/**
 * Skips redundant static-frame embeddings (< 0.6% luma change) while ensuring
 * at least one heartbeat refresh every `2500ms`.
 */
export function shouldSkipStaticLiveEyesFrame(
  diffRatio: number,
  msSinceLastEmbed: number,
): boolean {
  return (
    Number.isFinite(diffRatio) &&
    diffRatio < LIVE_EYES_DIFF_THRESHOLD &&
    msSinceLastEmbed < LIVE_EYES_STATIC_SKIP_MAX_MS
  );
}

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
    minValidBytes: 290 * 1024 * 1024, // >= 290 MB exact byte-size floor
  },
  {
    id: 'mmproj',
    repo: NATIVE_SENSES_REPO,
    filename: 'mmproj-embeddinggemma-2-Q8_0.gguf',
    displayName: 'EmbeddingGemma 2 Vision mmproj (Q8_0)',
    approxSizeMb: 545,
    minValidBytes: 520 * 1024 * 1024, // >= 520 MB exact byte-size floor
  },
];

export const NATIVE_SENSES_APPROX_TOTAL_MB = 855;
const PROGRESS_EMIT_INTERVAL_MS = 250;

export interface DownloadByteVerificationResult {
  ok: boolean;
  reason: string | null;
}

/**
 * Pure atomic-download verification helper shared by Slot 1 (Brain LLM) and Slot 2 (Senses).
 * Rejects empty, truncated, or contentLength-mismatched `.part` files before renaming to `.gguf`.
 */
export function verifyDownloadedFileBytes(
  actualBytes: number,
  minValidBytes: number,
  expectedContentLength = 0,
): DownloadByteVerificationResult {
  const safeActual = Number.isFinite(actualBytes) ? Math.max(0, actualBytes) : 0;
  const safeMin = Number.isFinite(minValidBytes) ? Math.max(0, minValidBytes) : 0;
  const safeExpected = Number.isFinite(expectedContentLength) ? Math.max(0, expectedContentLength) : 0;

  if (safeActual <= 0) {
    return { ok: false, reason: 'Downloaded file is empty (0 bytes) — partial file removed, please retry.' };
  }
  if (safeActual < safeMin) {
    const gotMb = (safeActual / (1024 * 1024)).toFixed(1);
    const minMb = (safeMin / (1024 * 1024)).toFixed(0);
    return {
      ok: false,
      reason: `Downloaded file truncated (${gotMb} MB < minimum ${minMb} MB) — partial file removed, please retry.`,
    };
  }
  if (safeExpected > 0 && safeActual < safeExpected) {
    const gotMb = (safeActual / (1024 * 1024)).toFixed(1);
    const expMb = (safeExpected / (1024 * 1024)).toFixed(1);
    return {
      ok: false,
      reason: `Download incomplete (${gotMb} MB of ${expMb} MB) — partial file removed, please retry.`,
    };
  }
  return { ok: true, reason: null };
}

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

export interface NativeSensesLaneTelemetry {
  earsLatencyMs: number;
  earsPacketsPerSec: number;
  earsLastPulseAt: number;
  earsTotalCount: number;
  eyesLatencyMs: number;
  eyesPacketsPerSec: number;
  eyesLastPulseAt: number;
  eyesTotalCount: number;
}

export interface NativeSensesSnapshot {
  isNativePlatform: boolean;
  port: number;
  status: NativeSensesStatus;
  liveEyesEnabled: boolean;
  visionInFlight: boolean;
  activeFile: string;
  downloadedBytes: number;
  totalBytes: number;
  progressPercent: number;
  diskFiles: NativeSensesDiskFile[];
  totalDiskBytes: number;
  allFilesOnDisk: boolean;
  lastLatencyMs: number;
  earsLatencyMs: number;
  eyesLatencyMs: number;
  lastError: string | null;
  scannedAt: number;
}

type NativeSensesLogSink = (
  level: 'info' | 'ok' | 'warn' | 'error',
  category: 'UNIFIED' | 'EYES' | 'EARS' | 'CACHE',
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
 * Encodes an RGBA frame (e.g. `224x224`) into a lightweight `192x192` JPEG data URL (`quality: 0.65`)
 * using pre-allocated offscreen canvases (zero per-frame canvas allocations).
 * Must always be called asynchronously outside `requestAnimationFrame`.
 */
let _srcScratchCanvas: HTMLCanvasElement | null = null;
let _srcScratchImageData: ImageData | null = null;
let _jpegOutCanvas: HTMLCanvasElement | null = null;

export function encodeRgba224ToJpegDataUrl(
  rgba: Uint8ClampedArray,
  srcWidth = 224,
  srcHeight = 224,
  quality = LIVE_EYES_JPEG_QUALITY,
  dstSize = LIVE_EYES_CAPTURE_SIZE,
): string | null {
  if (typeof document === 'undefined' || rgba.length < srcWidth * srcHeight * 4) {
    return null;
  }
  if (!_srcScratchCanvas) {
    _srcScratchCanvas = document.createElement('canvas');
    _srcScratchCanvas.width = srcWidth;
    _srcScratchCanvas.height = srcHeight;
  }
  if (_srcScratchCanvas.width !== srcWidth || _srcScratchCanvas.height !== srcHeight) {
    _srcScratchCanvas.width = srcWidth;
    _srcScratchCanvas.height = srcHeight;
    _srcScratchImageData = null;
  }
  const srcCtx = _srcScratchCanvas.getContext('2d');
  if (!srcCtx) return null;
  if (!_srcScratchImageData) {
    _srcScratchImageData = srcCtx.createImageData(srcWidth, srcHeight);
  }
  _srcScratchImageData.data.set(rgba.subarray(0, srcWidth * srcHeight * 4));
  srcCtx.putImageData(_srcScratchImageData, 0, 0);

  if (dstSize === srcWidth && dstSize === srcHeight) {
    try {
      return _srcScratchCanvas.toDataURL('image/jpeg', quality);
    } catch {
      return null;
    }
  }

  if (!_jpegOutCanvas) {
    _jpegOutCanvas = document.createElement('canvas');
    _jpegOutCanvas.width = dstSize;
    _jpegOutCanvas.height = dstSize;
  }
  if (_jpegOutCanvas.width !== dstSize || _jpegOutCanvas.height !== dstSize) {
    _jpegOutCanvas.width = dstSize;
    _jpegOutCanvas.height = dstSize;
  }
  const outCtx = _jpegOutCanvas.getContext('2d');
  if (!outCtx) return null;
  outCtx.imageSmoothingEnabled = true;
  outCtx.drawImage(_srcScratchCanvas, 0, 0, dstSize, dstSize);
  try {
    return _jpegOutCanvas.toDataURL('image/jpeg', quality);
  } catch {
    return null;
  }
}

function loadLiveEyesPref(): boolean {
  try {
    if (typeof localStorage === 'undefined') return true;
    const saved = localStorage.getItem(LIVE_EYES_STORAGE_KEY);
    if (saved === '0' || saved === 'false') return false;
    return true;
  } catch {
    return true;
  }
}

class MiNativeSensesManager {
  private readonly isNative: boolean;
  private readonly port = LLAMA_EMBED_PORT;
  private readonly ctxSize = 8192;
  private readonly batchSize = 2048;
  private readonly threads = 4;

  private status: NativeSensesStatus = 'not_downloaded';
  private liveEyesEnabled: boolean = loadLiveEyesPref();
  private visionInFlight = false;
  private llmBusy = false;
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
  private loggedFirstEyesOk = false;

  // Independent per-lane telemetry (zero shared lock between Ears & Eyes!)
  private earsLatencyMs = 0;
  private earsLastPulseAt = 0;
  private earsTotalCount = 0;
  private earsTimestamps: number[] = [];

  private eyesLatencyMs = 0;
  private eyesLastPulseAt = 0;
  private eyesTotalCount = 0;
  private eyesTimestamps: number[] = [];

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
    category: 'UNIFIED' | 'EYES' | 'EARS' | 'CACHE',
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
      liveEyesEnabled: this.liveEyesEnabled,
      visionInFlight: this.visionInFlight,
      activeFile: this.activeFile,
      downloadedBytes: this.downloadedBytes,
      totalBytes: this.totalBytes,
      progressPercent: this.progressPercent,
      diskFiles: this.diskFiles.map((f) => ({ ...f })),
      totalDiskBytes,
      allFilesOnDisk,
      lastLatencyMs: this.lastLatencyMs,
      earsLatencyMs: this.earsLatencyMs,
      eyesLatencyMs: this.eyesLatencyMs,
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

  public isLiveEyesEnabled(): boolean {
    return this.liveEyesEnabled;
  }

  public setLiveEyesEnabled(enabled: boolean): void {
    if (this.liveEyesEnabled === enabled) return;
    this.liveEyesEnabled = enabled;
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(LIVE_EYES_STORAGE_KEY, enabled ? '1' : '0');
      }
    } catch {
      // ignore storage failure
    }
    this.log(
      'info',
      'EYES',
      enabled
        ? '[EYES] Continuous Live Eyes loop resumed (2.5s cadence, 192x192 JPEG).'
        : '[EYES] Continuous Live Eyes loop paused (manual Glance Now still available).',
    );
    this.emit();
  }

  public isVisionInFlight(): boolean {
    return this.visionInFlight;
  }

  public setVisionInFlight(active: boolean): void {
    this.visionInFlight = active;
  }

  public isLlmBusy(): boolean {
    return this.llmBusy;
  }

  public setLlmBusy(busy: boolean): void {
    this.llmBusy = busy;
  }

  /**
   * Records a completed Ears or Eyes embedding pulse (either native 18082 or local JS fallback)
   * without triggering React re-renders — read at 60 FPS by Brain Flow waveform canvas!
   */
  public recordLanePulse(lane: 'ears' | 'eyes', latencyMs: number): void {
    const now = Date.now();
    const safeMs = Math.max(1, Math.round(latencyMs));
    if (lane === 'ears') {
      this.earsLatencyMs = safeMs;
      this.earsLastPulseAt = now;
      this.earsTotalCount += 1;
      this.earsTimestamps.push(now);
      if (this.earsTimestamps.length > 64) {
        this.earsTimestamps.splice(0, this.earsTimestamps.length - 64);
      }
    } else {
      this.eyesLatencyMs = safeMs;
      this.eyesLastPulseAt = now;
      this.eyesTotalCount += 1;
      this.eyesTimestamps.push(now);
      if (this.eyesTimestamps.length > 64) {
        this.eyesTimestamps.splice(0, this.eyesTimestamps.length - 64);
      }
    }
  }

  public getLaneTelemetry(nowMs = Date.now()): NativeSensesLaneTelemetry {
    return {
      earsLatencyMs: this.earsLatencyMs,
      earsPacketsPerSec: computePacketsPerSec(this.earsTimestamps, nowMs, 10_000),
      earsLastPulseAt: this.earsLastPulseAt,
      earsTotalCount: this.earsTotalCount,
      eyesLatencyMs: this.eyesLatencyMs,
      eyesPacketsPerSec: computePacketsPerSec(this.eyesTimestamps, nowMs, 10_000),
      eyesLastPulseAt: this.eyesLastPulseAt,
      eyesTotalCount: this.eyesTotalCount,
    };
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
      `[NATIVE SENSES] Downloading EmbeddingGemma 2 (Text + Vision mmproj · ~${NATIVE_SENSES_APPROX_TOTAL_MB} MB, atomic .part)...`,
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
        const finalRelPath = `${NATIVE_MODELS_SUBDIR}/${spec.filename}`;
        const partFilename = `${spec.filename}.part`;
        const partRelPath = `${NATIVE_MODELS_SUBDIR}/${partFilename}`;

        try {
          await Filesystem.deleteFile({ path: partRelPath, directory: Directory.Data });
        } catch {
          // ignore if no stale .part file exists
        }

        const partUri = await this.getFileUri(partFilename);
        this.activeFile = spec.filename;
        this.emit();

        let expectedContentLength = 0;
        let lastEmitAt = 0;
        let progressHandle: PluginListenerHandle | null = null;
        try {
          progressHandle = await FileTransfer.addListener('progress', (ev: ProgressStatus) => {
            if (ev.type !== 'download') return;
            if (ev.url && ev.url !== url) return;
            const now = Date.now();
            const fileDown = Math.max(0, Number(ev.bytes) || 0);
            const reportedLen = Number(ev.contentLength) || 0;
            if (reportedLen > 0) {
              expectedContentLength = Math.max(expectedContentLength, reportedLen);
            }
            const fileTotal = Math.max(
              fileDown,
              reportedLen || spec.approxSizeMb * 1024 * 1024,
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
            path: partUri,
            progress: true,
            connectTimeout: 30_000,
            readTimeout: 0,
          });
        } catch (dlErr) {
          try {
            await Filesystem.deleteFile({ path: partRelPath, directory: Directory.Data });
          } catch {
            // ignore cleanup failure
          }
          throw dlErr;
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
          path: partRelPath,
          directory: Directory.Data,
        });
        const finalSize = Number(stat.size) || 0;
        const check = verifyDownloadedFileBytes(
          finalSize,
          spec.minValidBytes,
          expectedContentLength,
        );
        if (!check.ok) {
          try {
            await Filesystem.deleteFile({
              path: partRelPath,
              directory: Directory.Data,
            });
          } catch {
            // ignore
          }
          throw new Error(`${spec.filename}: ${check.reason}`);
        }

        try {
          await Filesystem.deleteFile({ path: finalRelPath, directory: Directory.Data });
        } catch {
          // ignore if final target did not exist
        }
        await Filesystem.rename({
          from: partRelPath,
          to: finalRelPath,
          directory: Directory.Data,
          toDirectory: Directory.Data,
        });

        completedBytesBeforeCurrent += finalSize;
        this.log(
          'ok',
          'UNIFIED',
          `[NATIVE SENSES] Verified & saved ${spec.filename} (${formatGgufSize(finalSize)}).`,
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
   * `ctxSize: 8192`, `batchSize: 2048`, `threads: 4`, `embeddings: true`, `--parallel 2`, `mmprojPath`).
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
        throw new Error('Download or import both EmbeddingGemma 2 GGUF & mmproj files first.');
      }

      const t0 = performance.now();
      this.log(
        'info',
        'UNIFIED',
        `[NATIVE SENSES] Launching upstream llama-server (EmbeddingGemma 2 + Vision mmproj · --parallel 2) on 127.0.0.1:${this.port}...`,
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
      this.loggedFirstEyesOk = false;
      this.status = 'ready';
      this.lastError = null;
      this.diskFiles = this.diskFiles.map((f) => ({ ...f, isLoaded: f.present }));

      const elapsedSec = ((performance.now() - t0) / 1000).toFixed(1);
      this.log(
        'ok',
        'UNIFIED',
        `[NATIVE SENSES] EmbeddingGemma 2 (768d Text + Vision · --parallel 2) active on 127.0.0.1:${started.port} in ${elapsedSec}s.`,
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
    this.loggedFirstEyesOk = false;
    this.visionInFlight = false;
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
   * formatted with exact EmbeddingGemma 2 task prefixes. Completely independent of Eyes lane!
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
        this.log(
          'warn',
          'EARS',
          `[EARS] HTTP ${resp.status} from 127.0.0.1:${this.port}/v1/embeddings: ${resp.body.slice(0, 180)}`,
        );
        return null;
      }
      const vec = parseOpenAiEmbeddingResponse(resp.body, UNIFIED_EMBED_DIM);
      if (!vec) return null;
      const latencyMs = Math.max(1, Math.round(performance.now() - t0));
      this.lastLatencyMs = latencyMs;
      this.recordLanePulse('ears', latencyMs);
      return { vector: vec, latencyMs };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.log('warn', 'EARS', `[EARS] Native text embedding error: ${msg}`);
      return null;
    }
  }

  /**
   * Generates a 768-dim L2-normalized visual embedding via native `127.0.0.1:18082/v1/embeddings`
   * sending a lightweight `192x192` JPEG (`quality: 0.65`) inside `{ input: [{ content: [{ type: "image_url", ... }] }] }`
   * with ZERO text prefix. Completely independent of Ears lane!
   */
  public async embedImage(
    rgba224: Uint8ClampedArray,
    srcWidth = 224,
    srcHeight = 224,
  ): Promise<{ vector: Float32Array; latencyMs: number } | null> {
    if (!this.isReady()) return null;
    const jpegUrl = encodeRgba224ToJpegDataUrl(
      rgba224,
      srcWidth,
      srcHeight,
      LIVE_EYES_JPEG_QUALITY,
      LIVE_EYES_CAPTURE_SIZE,
    );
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
        this.log(
          'error',
          'EYES',
          `[EYES] HTTP ${resp.status} from 127.0.0.1:${this.port}/v1/embeddings: ${resp.body.slice(0, 220)}`,
        );
        return null;
      }
      const vec = parseOpenAiEmbeddingResponse(resp.body, UNIFIED_EMBED_DIM);
      if (!vec) {
        this.log(
          'warn',
          'EYES',
          `[EYES] Empty or non-768d embedding from 127.0.0.1:${this.port}: ${resp.body.slice(0, 140)}`,
        );
        return null;
      }
      const latencyMs = Math.max(1, Math.round(performance.now() - t0));
      this.lastLatencyMs = latencyMs;
      this.recordLanePulse('eyes', latencyMs);
      if (!this.loggedFirstEyesOk) {
        this.loggedFirstEyesOk = true;
        this.log(
          'ok',
          'EYES',
          `[EYES] Native EmbeddingGemma 2 multimodal vision active (dim=${vec.length} · ${LIVE_EYES_CAPTURE_SIZE}x${LIVE_EYES_CAPTURE_SIZE} JPEG · ${latencyMs}ms).`,
        );
      }
      return { vector: vec, latencyMs };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.log('error', 'EYES', `[EYES] Native image embedding error: ${msg}`);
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
