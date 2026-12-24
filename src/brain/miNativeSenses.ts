/**
 * Native Android Hybrid Hardware-Accelerated Unified Multimodal Senses (`miNativeSenses.ts`)
 * ------------------------------------------------------------------------------------------
 * Unified Slot 2 Router supporting BOTH:
 *   1. **LiteRT Hardware (Recommended · Auto NPU -> GPU -> CPU)**:
 *      Google AI Edge `UniversalEmbedder` (`com.google.mediapipe:tasks-retrieval`) running
 *      `embeddinggemma-2-text-vision-440m.litertlm` (~388 MB) OR any offline-imported
 *      `.litertlm` bundle (e.g., Qualcomm-compiled `*_Qualcomm_*.litertlm`) via `MiLiteRtSenses`.
 *   2. **llama.cpp CPU Fallback (Slot 2 · 127.0.0.1:18082)**:
 *      `ggml-org/embeddinggemma-2-GGUF` (`embeddinggemma-2-Q8_0.gguf` + `mmproj-embeddinggemma-2-Q8_0.gguf`)
 *      via `MiLlamaServer` (`--parallel 2`).
 *
 * Mutual exclusion guarantees RAM is never doubled: starting LiteRT stops `llama-server` Slot 2,
 * and starting `llama-server` Slot 2 unloads LiteRT. Both backends output identical 768-dim
 * L2-normalized vectors for Mi's adaptive 350ms Mind's Eye loop, Teach Mi, Episodic Diary recall,
 * and Active Inference Surprise meter.
 */

import { useSyncExternalStore } from 'react';
import { Capacitor, type PluginListenerHandle } from '@capacitor/core';
import { Directory, Filesystem } from '@capacitor/filesystem';
import {
  DEFAULT_DOWNLOAD_MAX_RETRIES,
  formatBytesHuman,
  lookupPartialDownload,
  normalizePartialDownloadsMap,
  type ActiveDownloadProgressState,
  type PartialDownloadEntry,
} from './downloadResumeUtils';
import {
  buildEmbeddingImageRequestBody,
  buildEmbeddingTextRequestBody,
  LLAMA_EMBED_PORT,
  MiLlamaServer,
  parseOpenAiEmbeddingResponse,
  type DownloadProgressEvent,
} from './miLlamaServerBridge';
import {
  extractBase64FromDataUrl,
  formatLiteRtModelDisplayName,
  formatSlot2AcceleratorBadge,
  formatSlot2DiagnosticSummary,
  formatSlot2TextInput,
  GENERIC_NPU_REFUSAL_ERROR,
  isLiteRtModelFilename,
  isQualcommNpuSensesFilename,
  LITERT_SENSES_CATALOG,
  MiLiteRtSenses,
  normalizeActiveBackend,
  normalizeLiteRtPreferredBackend,
  normalizeSlot2EngineMode,
  parseLiteRtEmbeddingVector,
  shouldShowSlot2CrashDiagnostic,
  validateSlot2BackendForFile,
  type LiteRtLastCrashInfoResult,
  type LiteRtPreferredBackend,
  type Slot2ActiveBackend,
  type Slot2EngineMode,
} from './miLiteRtSensesBridge';
import {
  buildHfGgufUrl,
  formatGgufSize,
  NATIVE_MODELS_SUBDIR,
  stripFileUriScheme,
} from './miNativeLlm';
import { computePacketsPerSec } from './neuralWaveformMath';
import {
  formatUnifiedTextForPurpose,
  scoreUnifiedImageAgainstLabels,
  selectConfidentVisionMatches,
  UNIFIED_EMBED_DIM,
  type UnifiedTextPurpose,
} from './unifiedSensesUtils';

export {
  GENERIC_NPU_REFUSAL_ERROR,
  LITERT_SENSES_CATALOG,
  formatLiteRtModelDisplayName,
  formatSlot2AcceleratorBadge,
  formatSlot2DiagnosticSummary,
  formatSlot2TextInput,
  isLiteRtModelFilename,
  isQualcommNpuSensesFilename,
  shouldShowSlot2CrashDiagnostic,
  validateSlot2BackendForFile,
  type LiteRtLastCrashInfoResult,
  type LiteRtPreferredBackend,
  type Slot2ActiveBackend,
  type Slot2EngineMode,
};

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
const SLOT2_ENGINE_STORAGE_KEY = 'mi_slot2_engine_mode_v1';
const SLOT2_BACKEND_STORAGE_KEY = 'mi_slot2_litert_backend_v1';
const SLOT2_LITERT_FILE_STORAGE_KEY = 'mi_slot2_litert_file_v1';
const SLOT2_MULTIMODAL_TOWERS_STORAGE_KEY = 'mi_slot2_multimodal_towers_v1';

const CUSTOM_LITERT_MIN_VALID_BYTES = 10 * 1024 * 1024; // 10 MB sanity floor for custom .litertlm bundles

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
 * Rejects empty, truncated, or contentLength-mismatched `.part` files before renaming to final model file.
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

export interface LiteRtDiskFile {
  filename: string;
  displayName: string;
  sizeBytes: number;
  uri: string;
  isOfficialCatalog: boolean;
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
  engineMode: Slot2EngineMode;
  preferredBackend: LiteRtPreferredBackend;
  activeEngine: Slot2EngineMode | null;
  activeBackend: Slot2ActiveBackend | null;
  activeModelName: string | null;
  activeAcceleratorBadge: string | null;
  selectedLiteRtFilename: string;
  liteRtDiskFiles: LiteRtDiskFile[];
  liteRtCatalogOnDisk: boolean;
  downloadingEngine: Slot2EngineMode | null;
  liveEyesEnabled: boolean;
  multimodalTowersEnabled: boolean;
  visionInFlight: boolean;
  activeFile: string;
  downloadedBytes: number;
  totalBytes: number;
  progressPercent: number;
  partialDownloads: Record<string, PartialDownloadEntry>;
  activeDownload: ActiveDownloadProgressState | null;
  diskFiles: NativeSensesDiskFile[];
  totalDiskBytes: number;
  allFilesOnDisk: boolean;
  lastLatencyMs: number;
  earsLatencyMs: number;
  eyesLatencyMs: number;
  lastError: string | null;
  lastCrashInfo: LiteRtLastCrashInfoResult | null;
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
 * Encodes an RGBA frame (e.g. `224x224`) into a lightweight `192x192` JPEG data URL (`quality: 0.68`)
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

function loadEngineModePref(): Slot2EngineMode {
  try {
    if (typeof localStorage === 'undefined') return 'litert';
    return normalizeSlot2EngineMode(localStorage.getItem(SLOT2_ENGINE_STORAGE_KEY));
  } catch {
    return 'litert';
  }
}

function loadPreferredBackendPref(): LiteRtPreferredBackend {
  try {
    if (typeof localStorage === 'undefined') return 'cpu';
    const saved = localStorage.getItem(SLOT2_BACKEND_STORAGE_KEY);
    if (!saved) return 'cpu';
    return normalizeLiteRtPreferredBackend(saved);
  } catch {
    return 'cpu';
  }
}

function loadSelectedLiteRtFilePref(): string {
  try {
    if (typeof localStorage === 'undefined') return LITERT_SENSES_CATALOG.filename;
    const saved = localStorage.getItem(SLOT2_LITERT_FILE_STORAGE_KEY);
    if (saved && isLiteRtModelFilename(saved)) {
      return saved;
    }
    return LITERT_SENSES_CATALOG.filename;
  } catch {
    return LITERT_SENSES_CATALOG.filename;
  }
}

function loadMultimodalTowersPref(): boolean {
  try {
    if (typeof localStorage === 'undefined') return false;
    const saved = localStorage.getItem(SLOT2_MULTIMODAL_TOWERS_STORAGE_KEY);
    return saved === '1' || saved === 'true';
  } catch {
    return false;
  }
}

class MiNativeSensesManager {
  private readonly isNative: boolean;
  private readonly port = LLAMA_EMBED_PORT;
  private readonly ctxSize = 8192;
  private readonly batchSize = 2048;
  private readonly threads = 4;

  private status: NativeSensesStatus = 'not_downloaded';
  private engineMode: Slot2EngineMode = loadEngineModePref();
  private preferredBackend: LiteRtPreferredBackend = loadPreferredBackendPref();
  private activeEngine: Slot2EngineMode | null = null;
  private activeBackend: Slot2ActiveBackend | null = null;
  private activeModelName: string | null = null;
  private selectedLiteRtFilename: string = loadSelectedLiteRtFilePref();
  private liteRtDiskFiles: LiteRtDiskFile[] = [];
  private downloadingEngine: Slot2EngineMode | null = null;

  private liveEyesEnabled: boolean = loadLiveEyesPref();
  private multimodalTowersEnabled: boolean = loadMultimodalTowersPref();
  private visionInFlight = false;
  private llmBusy = false;
  private activeFile = '';
  private downloadedBytes = 0;
  private totalBytes = LITERT_SENSES_CATALOG.approxSizeMb * 1024 * 1024;
  private progressPercent = 0;
  private partialDownloads: Record<string, PartialDownloadEntry> = {};
  private activeDownload: ActiveDownloadProgressState | null = null;
  private pauseRequested = false;
  private diskFiles: NativeSensesDiskFile[];
  private lastLatencyMs = 0;
  private lastError: string | null = null;
  private lastCrashInfo: LiteRtLastCrashInfoResult | null = null;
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
      void this.refreshPartialDownloads();
      void this.refreshLastCrashInfo();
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

  private recomputeIdleStatus(): void {
    if (this.status === 'downloading' || this.status === 'loading' || this.status === 'ready') {
      return;
    }
    if (this.engineMode === 'litert') {
      const hasSelectedLiteRt = this.liteRtDiskFiles.some(
        (f) => f.filename.toLowerCase() === this.selectedLiteRtFilename.toLowerCase(),
      );
      const hasAnyLiteRt = this.liteRtDiskFiles.length > 0;
      this.status = hasSelectedLiteRt || hasAnyLiteRt ? 'on_disk' : 'not_downloaded';
    } else {
      const allGgufPresent = this.diskFiles.every((f) => f.present);
      this.status = allGgufPresent ? 'on_disk' : 'not_downloaded';
    }
  }

  private emit(): void {
    const ggufDiskBytes = this.diskFiles.reduce((acc, f) => acc + f.sizeBytes, 0);
    const liteRtDiskBytes = this.liteRtDiskFiles.reduce((acc, f) => acc + f.sizeBytes, 0);
    const totalDiskBytes = ggufDiskBytes + liteRtDiskBytes;
    const allFilesOnDisk = this.diskFiles.every((f) => f.present);
    const liteRtCatalogOnDisk = this.liteRtDiskFiles.some((f) => f.isOfficialCatalog);
    const displayLatencyMs = this.eyesLatencyMs || this.earsLatencyMs || this.lastLatencyMs || null;
    const activeAcceleratorBadge = formatSlot2AcceleratorBadge({
      activeEngine: this.activeEngine,
      activeBackend: this.activeBackend,
      latencyMs: displayLatencyMs,
    });

    this.snapshotCache = {
      isNativePlatform: this.isNative,
      port: this.port,
      status: this.status,
      engineMode: this.engineMode,
      preferredBackend: this.preferredBackend,
      activeEngine: this.activeEngine,
      activeBackend: this.activeBackend,
      activeModelName: this.activeModelName,
      activeAcceleratorBadge,
      selectedLiteRtFilename: this.selectedLiteRtFilename,
      liteRtDiskFiles: this.liteRtDiskFiles.map((f) => ({ ...f })),
      liteRtCatalogOnDisk,
      downloadingEngine: this.downloadingEngine,
      liveEyesEnabled: this.liveEyesEnabled,
      multimodalTowersEnabled: this.multimodalTowersEnabled,
      visionInFlight: this.visionInFlight,
      activeFile: this.activeFile,
      downloadedBytes: this.downloadedBytes,
      totalBytes: this.totalBytes,
      progressPercent: this.progressPercent,
      partialDownloads: { ...this.partialDownloads },
      activeDownload: this.activeDownload ? { ...this.activeDownload } : null,
      diskFiles: this.diskFiles.map((f) => ({ ...f })),
      totalDiskBytes,
      allFilesOnDisk,
      lastLatencyMs: this.lastLatencyMs,
      earsLatencyMs: this.earsLatencyMs,
      eyesLatencyMs: this.eyesLatencyMs,
      lastError: this.lastError,
      lastCrashInfo: this.lastCrashInfo ? { ...this.lastCrashInfo } : null,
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
    return this.isNative && this.status === 'ready' && this.activeEngine !== null;
  }

  public isBusy(): boolean {
    return this.busy || this.status === 'downloading' || this.status === 'loading';
  }

  public getEngineMode(): Slot2EngineMode {
    return this.engineMode;
  }

  public setEngineMode(mode: Slot2EngineMode): void {
    const normalized = normalizeSlot2EngineMode(mode);
    if (this.engineMode === normalized) return;
    this.engineMode = normalized;
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(SLOT2_ENGINE_STORAGE_KEY, normalized);
      }
    } catch {
      // ignore storage error
    }
    this.recomputeIdleStatus();
    this.emit();
  }

  public getPreferredBackend(): LiteRtPreferredBackend {
    return this.preferredBackend;
  }

  public setPreferredBackend(backend: LiteRtPreferredBackend): void {
    const normalized = normalizeLiteRtPreferredBackend(backend);
    if (this.preferredBackend === normalized) return;
    this.preferredBackend = normalized;
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(SLOT2_BACKEND_STORAGE_KEY, normalized);
      }
    } catch {
      // ignore storage error
    }
    const guard = validateSlot2BackendForFile(this.selectedLiteRtFilename, normalized);
    if (!guard.ok) {
      this.lastError = guard.error;
    } else if (this.lastError === GENERIC_NPU_REFUSAL_ERROR) {
      this.lastError = null;
    }
    this.emit();
  }

  public selectLiteRtFile(filename: string): void {
    if (!isLiteRtModelFilename(filename)) return;
    if (this.selectedLiteRtFilename === filename) return;
    this.selectedLiteRtFilename = filename;
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(SLOT2_LITERT_FILE_STORAGE_KEY, filename);
      }
    } catch {
      // ignore storage error
    }
    const guard = validateSlot2BackendForFile(filename, this.preferredBackend);
    if (!guard.ok) {
      this.lastError = guard.error;
    } else if (this.lastError === GENERIC_NPU_REFUSAL_ERROR) {
      this.lastError = null;
    }
    this.recomputeIdleStatus();
    this.emit();
  }

  public isMultimodalTowersEnabled(): boolean {
    return this.multimodalTowersEnabled;
  }

  public setMultimodalTowersEnabled(enabled: boolean): void {
    const next = Boolean(enabled);
    if (this.multimodalTowersEnabled === next) return;
    this.multimodalTowersEnabled = next;
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(SLOT2_MULTIMODAL_TOWERS_STORAGE_KEY, next ? '1' : '0');
      }
    } catch {
      // ignore storage failure
    }
    this.log(
      'info',
      'UNIFIED',
      next
        ? '[SLOT 2] Vision & Audio Towers enabled (reload Slot 2 to initialize vision/audio on CPU).'
        : '[SLOT 2] Safe Text-Only mode enabled (reload Slot 2 to run lightweight text tower only).',
    );
    this.emit();
  }

  public async refreshLastCrashInfo(): Promise<LiteRtLastCrashInfoResult | null> {
    if (!this.isNative) return this.lastCrashInfo;
    try {
      const info = await MiLiteRtSenses.getLastCrashInfo();
      if (info && info.ok !== false) {
        this.lastCrashInfo = info;
        this.emit();
        return info;
      }
    } catch {
      // ignore on unsupported Web/older builds
    }
    return this.lastCrashInfo;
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
        ? '[EYES] Continuous Live Eyes loop resumed (adaptive 350ms active / 1000ms idle, 192x192 JPEG).'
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
   * Records a completed Ears or Eyes embedding pulse (LiteRT, llama.cpp 18082, or local JS fallback)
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
   * Scans `Directory.Data/models/` for:
   *   1. All `.litertlm` bundles (official catalog + offline-imported Qualcomm/custom bundles)
   *   2. Both `llama.cpp` GGUF files (`embeddinggemma-2-Q8_0.gguf` & `mmproj-embeddinggemma-2-Q8_0.gguf`)
   */
  public async scanDiskFiles(): Promise<NativeSensesDiskFile[]> {
    if (!this.isNative) {
      this.scannedAt = Date.now();
      this.emit();
      return this.diskFiles;
    }

    await this.ensureModelsDirectory();

    // 1. Scan llama.cpp GGUF fallback files
    const updatedGguf: NativeSensesDiskFile[] = [];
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
      updatedGguf.push({
        id: spec.id,
        filename: spec.filename,
        displayName: spec.displayName,
        sizeBytes,
        uri,
        present,
        isLoaded: this.status === 'ready' && this.activeEngine === 'llamacpp' && present,
      });
    }

    // 2. Scan all `.litertlm` bundles in models/ (official catalog + imported Qualcomm/custom bundles)
    const discoveredLiteRt: LiteRtDiskFile[] = [];
    try {
      const listing = await Filesystem.readdir({
        path: NATIVE_MODELS_SUBDIR,
        directory: Directory.Data,
      });
      const files = listing.files ?? [];
      for (const entry of files) {
        const name = typeof entry === 'string' ? entry : entry.name;
        if (!name || !isLiteRtModelFilename(name)) continue;
        try {
          const st = await Filesystem.stat({
            path: `${NATIVE_MODELS_SUBDIR}/${name}`,
            directory: Directory.Data,
          });
          const sizeBytes = Number(st.size) || 0;
          const isOfficialCatalog =
            name.toLowerCase() === LITERT_SENSES_CATALOG.filename.toLowerCase();
          const minFloor = isOfficialCatalog
            ? LITERT_SENSES_CATALOG.minValidBytes
            : CUSTOM_LITERT_MIN_VALID_BYTES;
          if (sizeBytes < minFloor) continue;

          const uri = st.uri || (await this.getFileUri(name));
          discoveredLiteRt.push({
            filename: name,
            displayName: formatLiteRtModelDisplayName(name),
            sizeBytes,
            uri,
            isOfficialCatalog,
            isLoaded:
              this.status === 'ready' &&
              this.activeEngine === 'litert' &&
              this.activeModelName?.toLowerCase() === name.toLowerCase(),
          });
        } catch {
          // ignore transient stat error
        }
      }
    } catch {
      // Directory read failed — keep empty list
    }

    discoveredLiteRt.sort((a, b) => {
      if (a.isOfficialCatalog !== b.isOfficialCatalog) {
        return a.isOfficialCatalog ? -1 : 1;
      }
      return a.filename.localeCompare(b.filename);
    });

    this.diskFiles = updatedGguf;
    this.liteRtDiskFiles = discoveredLiteRt;

    // If selected .litertlm isn't on disk yet but an imported bundle IS on disk, select it automatically
    if (
      discoveredLiteRt.length > 0 &&
      !discoveredLiteRt.some(
        (f) => f.filename.toLowerCase() === this.selectedLiteRtFilename.toLowerCase(),
      )
    ) {
      this.selectedLiteRtFilename = discoveredLiteRt[0].filename;
    }

    this.scannedAt = Date.now();
    await this.refreshPartialDownloadsInternal();
    this.recomputeIdleStatus();
    this.emit();
    return updatedGguf;
  }

  private async refreshPartialDownloadsInternal(): Promise<Record<string, PartialDownloadEntry>> {
    if (!this.isNative) {
      this.partialDownloads = {};
      return this.partialDownloads;
    }
    try {
      const res = await MiLlamaServer.listPartialDownloads();
      this.partialDownloads = normalizePartialDownloadsMap(res?.partials);
    } catch {
      // Keep prior partial map on transient error
    }
    return this.partialDownloads;
  }

  /**
   * Scans `filesDir/models/` for saved `*.part` files so Resume UI stays synchronized.
   */
  public async refreshPartialDownloads(): Promise<Record<string, PartialDownloadEntry>> {
    const map = await this.refreshPartialDownloadsInternal();
    this.emit();
    return map;
  }

  /**
   * Cleanly pauses an active Slot 2 download while preserving `<filename>.part` on disk.
   */
  public async pauseDownload(filename?: string): Promise<boolean> {
    const target = (filename || this.activeFile || '').trim();
    if (!this.isNative || !target) return false;
    this.pauseRequested = true;
    try {
      const res = await MiLlamaServer.pauseDownload({ filename: target });
      this.log(
        'info',
        'UNIFIED',
        `[SLOT 2] Pausing ${target} (${formatBytesHuman(res.partialBytes)} saved)...`,
      );
      return Boolean(res.paused);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.log('warn', 'UNIFIED', `[SLOT 2] Pause request failed for ${target}: ${msg}`);
      return false;
    }
  }

  /**
   * Explicitly deletes one saved Slot 2 `.part` file after user confirmation.
   */
  public async deletePartialDownload(filename: string): Promise<boolean> {
    if (!this.isNative || !filename) return false;
    try {
      const res = await MiLlamaServer.deletePartialDownload({ filename });
      this.lastError = null;
      await this.refreshPartialDownloads();
      this.log('info', 'CACHE', `[SLOT 2] Discarded partial download for ${filename}.`);
      return Boolean(res.deleted);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.log('warn', 'CACHE', `[SLOT 2] Failed to discard partial ${filename}: ${msg}`);
      await this.refreshPartialDownloads();
      return false;
    }
  }

  /**
   * Deletes multiple partial files (e.g. both EmbeddingGemma 2 GGUF + mmproj `.part` files).
   */
  public async deletePartialDownloads(filenames: ReadonlyArray<string>): Promise<boolean> {
    if (!this.isNative || filenames.length === 0) return false;
    let deletedAny = false;
    for (const name of filenames) {
      if (!name) continue;
      try {
        const res = await MiLlamaServer.deletePartialDownload({ filename: name });
        if (res.deleted) deletedAny = true;
      } catch {
        // continue deleting remaining partials
      }
    }
    this.lastError = null;
    await this.refreshPartialDownloads();
    if (deletedAny) {
      this.log('info', 'CACHE', `[SLOT 2] Discarded partial download(s): ${filenames.join(', ')}.`);
    }
    return deletedAny;
  }

  /**
   * Downloads or resumes the official ungated EmbeddingGemma 2 Text+Vision 440M `.litertlm` bundle (~388 MB)
   * via native `MiLlamaServer.downloadModel` with 64-bit HTTP Range resume and auto-retry.
   */
  public async downloadLiteRtModel(): Promise<boolean> {
    if (!this.isNative) {
      this.log('warn', 'UNIFIED', 'LiteRT .litertlm download is available inside the Android APK build.');
      return false;
    }
    if (this.busy) {
      this.log('warn', 'UNIFIED', 'Slot 2 operation already in progress.');
      return false;
    }

    const filename = LITERT_SENSES_CATALOG.filename;
    const existingPartial = lookupPartialDownload(this.partialDownloads, filename);
    const startBytes = existingPartial?.partialBytes ?? 0;
    const initialTotal = Math.max(startBytes, LITERT_SENSES_CATALOG.approxSizeMb * 1024 * 1024);
    const initialPercent =
      initialTotal > 0 ? Math.min(99, Math.round((startBytes / initialTotal) * 100)) : 0;

    this.busy = true;
    this.pauseRequested = false;
    this.downloadingEngine = 'litert';
    this.engineMode = 'litert';
    this.status = 'downloading';
    this.lastError = null;
    this.downloadedBytes = startBytes;
    this.totalBytes = initialTotal;
    this.progressPercent = initialPercent;
    this.activeFile = filename;
    this.activeDownload = {
      filename,
      downloadedBytes: startBytes,
      totalBytes: initialTotal,
      speedBytesPerSec: 0,
      percent: initialPercent,
      status: 'downloading',
      attempt: 1,
      maxAttempts: DEFAULT_DOWNLOAD_MAX_RETRIES,
    };
    this.emit();

    this.log(
      'info',
      'UNIFIED',
      startBytes > 0
        ? `[LITERT SENSES] Resuming ${LITERT_SENSES_CATALOG.displayName} from ${formatBytesHuman(startBytes)} saved...`
        : `[LITERT SENSES] Downloading ${LITERT_SENSES_CATALOG.displayName} (Range resumable)...`,
    );

    let progressHandle: PluginListenerHandle | null = null;
    let lastEmitAt = 0;

    try {
      await this.ensureModelsDirectory();

      progressHandle = await MiLlamaServer.addListener(
        'downloadProgress',
        (ev: DownloadProgressEvent) => {
          const evFile = ev.filename || ev.fileName || '';
          if (evFile.toLowerCase() !== filename.toLowerCase()) return;
          const now = Date.now();
          const down = Math.max(0, Number(ev.downloadedBytes) || 0);
          const total = Math.max(down, Number(ev.totalBytes) || this.totalBytes);
          const pct =
            typeof ev.percent === 'number' && Number.isFinite(ev.percent)
              ? Math.max(0, Math.min(100, Math.round(ev.percent)))
              : total > 0
                ? Math.min(100, Math.round((down / total) * 100))
                : 0;
          const status = ev.status || 'downloading';
          const attempt = Math.max(1, Number(ev.attempt) || 1);
          const maxAttempts = Math.max(1, Number(ev.maxAttempts) || DEFAULT_DOWNLOAD_MAX_RETRIES);
          const speed = Math.max(0, Number(ev.speedBytesPerSec) || 0);

          this.downloadedBytes = down;
          this.totalBytes = total;
          this.progressPercent = pct;
          this.activeDownload = {
            filename,
            downloadedBytes: down,
            totalBytes: total,
            speedBytesPerSec: speed,
            percent: pct,
            status,
            attempt,
            maxAttempts,
          };

          if (
            now - lastEmitAt >= PROGRESS_EMIT_INTERVAL_MS ||
            pct >= 100 ||
            status === 'retrying' ||
            status === 'paused'
          ) {
            lastEmitAt = now;
            this.emit();
          }
        },
      );

      const res = await MiLlamaServer.downloadModel({
        url: LITERT_SENSES_CATALOG.url,
        filename,
        minBytes: LITERT_SENSES_CATALOG.minValidBytes,
      });

      if (res.paused || this.pauseRequested) {
        const saved = Math.max(0, Number(res.partialBytes) || this.downloadedBytes);
        this.activeFile = '';
        this.status = 'not_downloaded';
        this.lastError = null;
        this.log(
          'info',
          'UNIFIED',
          `[LITERT SENSES] Paused ${filename} (${formatBytesHuman(saved)} saved on disk — tap Resume anytime).`,
        );
        return false;
      }

      if (!res.ok) {
        throw new Error('MiLlamaServer.downloadModel returned ok=false');
      }

      const finalSize = Math.max(0, Number(res.sizeBytes) || 0);
      this.selectLiteRtFile(filename);
      this.activeFile = '';
      this.status = 'on_disk';
      this.downloadedBytes = finalSize;
      this.totalBytes = finalSize;
      this.progressPercent = 100;
      this.lastError = null;
      this.log(
        'ok',
        'UNIFIED',
        `[LITERT SENSES] Verified & saved ${filename} (${formatGgufSize(finalSize)}).`,
      );
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.status = 'error';
      this.lastError = msg;
      this.activeFile = '';
      this.log('error', 'UNIFIED', `[LITERT SENSES] Download interrupted: ${msg}`);
      return false;
    } finally {
      if (progressHandle) {
        try {
          await progressHandle.remove();
        } catch {
          // ignore
        }
      }
      this.pauseRequested = false;
      this.activeDownload = null;
      this.busy = false;
      this.downloadingEngine = null;
      await this.scanDiskFiles();
      this.emit();
    }
  }

  /**
   * Downloads or resumes BOTH `llama.cpp` fallback files (`embeddinggemma-2-Q8_0.gguf` + `mmproj-embeddinggemma-2-Q8_0.gguf`)
   * via native `MiLlamaServer.downloadModel` with 64-bit HTTP Range resume and Pause/Resume support.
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
    this.pauseRequested = false;
    this.downloadingEngine = 'llamacpp';
    this.engineMode = 'llamacpp';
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
      `[NATIVE SENSES] Downloading llama.cpp CPU fallback (EmbeddingGemma 2 GGUF + Vision mmproj · ~${NATIVE_SENSES_APPROX_TOTAL_MB} MB, Range resumable)...`,
    );

    let completedBytesBeforeCurrent = 0;

    try {
      await this.ensureModelsDirectory();
      const existing = await this.scanDiskFiles();

      for (let i = 0; i < NATIVE_SENSES_FILES.length; i += 1) {
        if (this.pauseRequested) {
          this.activeFile = '';
          this.status = 'not_downloaded';
          this.lastError = null;
          return false;
        }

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
        const existingPartial = lookupPartialDownload(this.partialDownloads, spec.filename);
        const fileStartBytes = existingPartial?.partialBytes ?? 0;
        const initialCombined = computeCombinedSensesProgress({
          completedBytesBeforeCurrent,
          currentFileDownloadedBytes: fileStartBytes,
          currentFileTotalBytes: Math.max(fileStartBytes, spec.approxSizeMb * 1024 * 1024),
          remainingApproxBytes,
        });

        this.activeFile = spec.filename;
        this.downloadedBytes = initialCombined.downloadedBytes;
        this.totalBytes = initialCombined.totalBytes;
        this.progressPercent = initialCombined.percent;
        this.activeDownload = {
          filename: spec.filename,
          downloadedBytes: initialCombined.downloadedBytes,
          totalBytes: initialCombined.totalBytes,
          speedBytesPerSec: 0,
          percent: initialCombined.percent,
          status: 'downloading',
          attempt: 1,
          maxAttempts: DEFAULT_DOWNLOAD_MAX_RETRIES,
        };
        this.emit();

        let lastEmitAt = 0;
        let progressHandle: PluginListenerHandle | null = null;
        try {
          progressHandle = await MiLlamaServer.addListener(
            'downloadProgress',
            (ev: DownloadProgressEvent) => {
              const evFile = ev.filename || ev.fileName || '';
              if (evFile.toLowerCase() !== spec.filename.toLowerCase()) return;
              const now = Date.now();
              const fileDown = Math.max(0, Number(ev.downloadedBytes) || 0);
              const fileTotal = Math.max(
                fileDown,
                Number(ev.totalBytes) || spec.approxSizeMb * 1024 * 1024,
              );
              const combined = computeCombinedSensesProgress({
                completedBytesBeforeCurrent,
                currentFileDownloadedBytes: fileDown,
                currentFileTotalBytes: fileTotal,
                remainingApproxBytes,
              });
              const status = ev.status || 'downloading';
              const attempt = Math.max(1, Number(ev.attempt) || 1);
              const maxAttempts = Math.max(1, Number(ev.maxAttempts) || DEFAULT_DOWNLOAD_MAX_RETRIES);
              const speed = Math.max(0, Number(ev.speedBytesPerSec) || 0);

              this.downloadedBytes = combined.downloadedBytes;
              this.totalBytes = combined.totalBytes;
              this.progressPercent = combined.percent;
              this.activeDownload = {
                filename: spec.filename,
                downloadedBytes: combined.downloadedBytes,
                totalBytes: combined.totalBytes,
                speedBytesPerSec: speed,
                percent: combined.percent,
                status,
                attempt,
                maxAttempts,
              };

              if (
                now - lastEmitAt >= PROGRESS_EMIT_INTERVAL_MS ||
                combined.percent >= 100 ||
                status === 'retrying' ||
                status === 'paused'
              ) {
                lastEmitAt = now;
                this.emit();
              }
            },
          );

          const res = await MiLlamaServer.downloadModel({
            url,
            filename: spec.filename,
            minBytes: spec.minValidBytes,
          });

          if (res.paused || this.pauseRequested) {
            const saved = Math.max(0, Number(res.partialBytes) || fileStartBytes);
            this.activeFile = '';
            this.status = 'not_downloaded';
            this.lastError = null;
            this.log(
              'info',
              'UNIFIED',
              `[NATIVE SENSES] Paused ${spec.filename} (${formatBytesHuman(saved)} saved on disk — tap Resume anytime).`,
            );
            return false;
          }

          if (!res.ok) {
            throw new Error(`MiLlamaServer.downloadModel returned ok=false for ${spec.filename}`);
          }

          const finalSize = Math.max(0, Number(res.sizeBytes) || 0);
          completedBytesBeforeCurrent += finalSize;
          this.log(
            'ok',
            'UNIFIED',
            `[NATIVE SENSES] Verified & saved ${spec.filename} (${formatGgufSize(finalSize)}).`,
          );
        } finally {
          if (progressHandle) {
            try {
              await progressHandle.remove();
            } catch {
              // ignore
            }
          }
        }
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
      this.log('error', 'UNIFIED', `[NATIVE SENSES] Download interrupted: ${msg}`);
      return false;
    } finally {
      this.pauseRequested = false;
      this.activeDownload = null;
      this.busy = false;
      this.downloadingEngine = null;
      await this.scanDiskFiles();
      this.emit();
    }
  }

  /**
   * Loads Slot 2 using the selected engine (`'litert'` hardware UniversalEmbedder or `'llamacpp'` CPU fallback).
   * Enforces strict mutual exclusion:
   *   - Starting LiteRT automatically stops `llama-server` Slot 2 (`18082`).
   *   - Starting `llama.cpp` Slot 2 automatically unloads LiteRT.
   */
  public async load(
    explicitMode?: Slot2EngineMode,
    explicitLiteRtFilename?: string,
  ): Promise<boolean> {
    if (!this.isNative) {
      this.log('warn', 'UNIFIED', 'Native Slot 2 Senses engine is Android APK only.');
      return false;
    }
    if (this.busy) return false;

    const targetMode: Slot2EngineMode = explicitMode ?? this.engineMode;
    if (explicitMode && explicitMode !== this.engineMode) {
      this.setEngineMode(explicitMode);
    }
    if (explicitLiteRtFilename && isLiteRtModelFilename(explicitLiteRtFilename)) {
      this.selectLiteRtFile(explicitLiteRtFilename);
    }

    if (
      this.status === 'ready' &&
      this.activeEngine === targetMode &&
      (targetMode === 'llamacpp' ||
        this.activeModelName?.toLowerCase() === this.selectedLiteRtFilename.toLowerCase())
    ) {
      return true;
    }

    this.busy = true;
    this.status = 'loading';
    this.lastError = null;
    this.emit();

    try {
      await this.scanDiskFiles();

      if (targetMode === 'litert') {
        // Mutual exclusion: always stop llama-server Slot 2 (18082) before loading LiteRT so RAM is never doubled
        try {
          await MiLlamaServer.stopServer({ slot: 'embed' });
        } catch {
          // ignore if not running
        }

        const targetFile =
          this.liteRtDiskFiles.find(
            (f) => f.filename.toLowerCase() === this.selectedLiteRtFilename.toLowerCase(),
          ) ?? this.liteRtDiskFiles[0];

        if (!targetFile) {
          throw new Error(
            'Download or import an EmbeddingGemma 2 .litertlm bundle first.',
          );
        }

        this.selectedLiteRtFilename = targetFile.filename;
        const backendGuard = validateSlot2BackendForFile(
          targetFile.filename,
          this.preferredBackend,
        );
        if (!backendGuard.ok) {
          throw new Error(backendGuard.error || GENERIC_NPU_REFUSAL_ERROR);
        }

        const t0 = performance.now();
        this.log(
          'info',
          'UNIFIED',
          `[LITERT SENSES] Loading ${targetFile.filename} via LiteRT-LM EmbeddingEngine (backend: ${backendGuard.effectiveBackend.toUpperCase()} · ${this.multimodalTowersEnabled ? 'Text+Vision+Audio' : 'Text-Only safe boot'} · maxInputLength: 512)...`,
        );

        const loaded = await MiLiteRtSenses.loadModel({
          modelPath: stripFileUriScheme(targetFile.uri),
          preferredBackend: backendGuard.effectiveBackend,
          multimodalTowers: this.multimodalTowersEnabled,
        });

        void this.refreshLastCrashInfo();

        if (!loaded.ok) {
          throw new Error(
            loaded.error?.trim() || 'MiLiteRtSenses.loadModel failed without a detailed error.',
          );
        }

        const resolvedBackend = normalizeActiveBackend(loaded.backend) ?? 'CPU';
        this.labelEmbedCache.clear();
        this.loggedFirstEyesOk = false;
        this.activeEngine = 'litert';
        this.activeBackend = resolvedBackend;
        this.activeModelName = targetFile.filename;
        this.status = 'ready';
        this.lastError = null;
        this.diskFiles = this.diskFiles.map((f) => ({ ...f, isLoaded: false }));
        this.liteRtDiskFiles = this.liteRtDiskFiles.map((f) => ({
          ...f,
          isLoaded: f.filename.toLowerCase() === targetFile.filename.toLowerCase(),
        }));

        const loadSec = ((loaded.loadMs || performance.now() - t0) / 1000).toFixed(1);
        const badge = formatSlot2AcceleratorBadge({
          activeEngine: 'litert',
          activeBackend: resolvedBackend,
        });
        this.log(
          'ok',
          'UNIFIED',
          `[LITERT SENSES] Active Slot 2: ${badge} (${targetFile.filename} · ${loaded.dim || UNIFIED_EMBED_DIM}d Text + Vision · ready in ${loadSec}s).`,
        );
        this.statusChangeHooks.forEach((fn) => fn(true));
        return true;
      }

      // targetMode === 'llamacpp'
      // Mutual exclusion: always unload LiteRT UniversalEmbedder before launching llama-server Slot 2
      try {
        await MiLiteRtSenses.unloadModel();
      } catch {
        // ignore if not loaded
      }

      const modelFile = this.diskFiles.find((f) => f.id === 'model');
      const mmprojFile = this.diskFiles.find((f) => f.id === 'mmproj');

      if (!modelFile?.present || !mmprojFile?.present) {
        throw new Error('Download or import both EmbeddingGemma 2 GGUF & mmproj files first.');
      }

      const t0 = performance.now();
      this.log(
        'info',
        'UNIFIED',
        `[NATIVE SENSES] Launching llama.cpp CPU fallback (EmbeddingGemma 2 + Vision mmproj · --parallel 2) on 127.0.0.1:${this.port}...`,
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
      this.activeEngine = 'llamacpp';
      this.activeBackend = 'CPU';
      this.activeModelName = modelFile.filename;
      this.status = 'ready';
      this.lastError = null;
      this.diskFiles = this.diskFiles.map((f) => ({ ...f, isLoaded: f.present }));
      this.liteRtDiskFiles = this.liteRtDiskFiles.map((f) => ({ ...f, isLoaded: false }));

      const elapsedSec = ((performance.now() - t0) / 1000).toFixed(1);
      this.log(
        'ok',
        'UNIFIED',
        `[NATIVE SENSES] Active Slot 2: llama.cpp · CPU (768d Text + Vision · 127.0.0.1:${started.port} · ready in ${elapsedSec}s).`,
      );
      this.statusChangeHooks.forEach((fn) => fn(true));
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.activeEngine = null;
      this.activeBackend = null;
      this.activeModelName = null;
      this.lastError = msg;
      this.status = 'error';
      this.log('error', 'UNIFIED', `[SLOT 2] Failed to start ${targetMode}: ${msg}`);
      return false;
    } finally {
      this.busy = false;
      this.emit();
    }
  }

  public async unload(): Promise<void> {
    if (!this.isNative) return;
    const wasReady = this.status === 'ready';
    const prevEngine = this.activeEngine;
    try {
      await MiLiteRtSenses.unloadModel();
    } catch {
      // ignore if not loaded
    }
    try {
      await MiLlamaServer.stopServer({ slot: 'embed' });
    } catch {
      // ignore if already stopped
    }
    this.activeEngine = null;
    this.activeBackend = null;
    this.activeModelName = null;
    this.labelEmbedCache.clear();
    this.loggedFirstEyesOk = false;
    this.visionInFlight = false;
    this.diskFiles = this.diskFiles.map((f) => ({ ...f, isLoaded: false }));
    this.liteRtDiskFiles = this.liteRtDiskFiles.map((f) => ({ ...f, isLoaded: false }));
    this.status = 'not_downloaded';
    this.recomputeIdleStatus();
    if (wasReady) {
      this.log(
        'info',
        'UNIFIED',
        prevEngine === 'litert'
          ? '[LITERT SENSES] Unloaded LiteRT-LM EmbeddingEngine.'
          : '[NATIVE SENSES] Stopped llama.cpp EmbeddingGemma 2 sidecar.',
      );
      this.statusChangeHooks.forEach((fn) => fn(false));
    }
    this.emit();
  }

  public async deleteDiskFile(filename: string): Promise<boolean> {
    if (!this.isNative || !filename) return false;
    if (
      this.status === 'ready' &&
      (this.activeEngine === 'llamacpp' ||
        this.activeModelName?.toLowerCase() === filename.toLowerCase())
    ) {
      await this.unload();
    }
    try {
      await Filesystem.deleteFile({
        path: `${NATIVE_MODELS_SUBDIR}/${filename}`,
        directory: Directory.Data,
      });
      this.log('info', 'CACHE', `[SLOT 2] Deleted ${filename} from device storage.`);
      await this.scanDiskFiles();
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.log('warn', 'CACHE', `[SLOT 2] Failed to delete ${filename}: ${msg}`);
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
    for (const liteFile of this.liteRtDiskFiles) {
      try {
        await Filesystem.deleteFile({
          path: `${NATIVE_MODELS_SUBDIR}/${liteFile.filename}`,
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
    this.log('info', 'CACHE', '[SLOT 2] Deleted all Slot 2 Senses model files (.litertlm + .gguf).');
    await this.scanDiskFiles();
    return true;
  }

  public async getServerLogs(): Promise<string[]> {
    if (!this.isNative) return [];
    const lines: string[] = [];
    try {
      const liteSt = await MiLiteRtSenses.getStatus();
      if (liteSt.loaded) {
        lines.push(
          `[MiLiteRtSenses] ACTIVE (${liteSt.backend || 'CPU'}) model=${liteSt.modelName || 'unknown'}`,
        );
      } else if (liteSt.lastError) {
        lines.push(`[MiLiteRtSenses] lastError=${liteSt.lastError}`);
      }
    } catch {
      // ignore
    }
    try {
      const st = await MiLlamaServer.getStatus({ slot: 'embed' });
      if (Array.isArray(st.logs)) {
        lines.push(...st.logs);
      }
    } catch {
      // ignore
    }
    return lines;
  }

  /**
   * Generates a 768-dim L2-normalized text embedding via whichever Slot 2 engine is loaded:
   *   - LiteRT UniversalEmbedder (`NPU -> GPU -> CPU`)
   *   - llama.cpp CPU fallback (`127.0.0.1:18082/v1/embeddings`)
   * Always formats with exact EmbeddingGemma 2 task prefixes.
   */
  public async embedText(
    text: string,
    purpose: UnifiedTextPurpose = 'query',
    title?: string | null,
  ): Promise<{ vector: Float32Array; latencyMs: number } | null> {
    if (!this.isReady()) return null;
    const t0 = performance.now();

    if (this.activeEngine === 'litert') {
      try {
        const formatted = formatUnifiedTextForPurpose(text, purpose, title);
        const resp = await MiLiteRtSenses.embedText({
          text: formatted,
          purpose: purpose === 'document' ? 'memory' : 'query',
        });
        if (resp.ok === false) {
          const errMsg = resp.error?.trim() || 'LiteRT-LM embedText returned ok=false.';
          this.lastError = errMsg;
          this.log('warn', 'EARS', `[EARS] LiteRT text embedding failed: ${errMsg}`);
          this.emit();
          return null;
        }
        const vec = parseLiteRtEmbeddingVector(resp.embedding, UNIFIED_EMBED_DIM);
        if (!vec) {
          this.log('warn', 'EARS', `[EARS] LiteRT embedText returned empty/non-768d vector for purpose=${purpose} text="${text.slice(0, 80)}"`);
          return null;
        }
        const resolvedBackend = normalizeActiveBackend(resp.backend);
        if (resolvedBackend) {
          this.activeBackend = resolvedBackend;
        }
        const latencyMs = Math.max(1, Math.round(resp.latencyMs || performance.now() - t0));
        let normSq = 0;
        for (let i = 0; i < vec.length; i += 1) normSq += vec[i] * vec[i];
        this.log(
          'info',
          'EARS',
          `[EMBED TEXT] backend=${resolvedBackend ?? this.activeBackend ?? 'CPU'} purpose=${purpose} dim=${vec.length} norm=${Math.sqrt(normSq).toFixed(3)} ${latencyMs}ms text="${text.slice(0, 110)}${text.length > 110 ? '…' : ''}"`,
        );
        this.lastLatencyMs = latencyMs;
        this.recordLanePulse('ears', latencyMs);
        return { vector: vec, latencyMs };
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.lastError = msg;
        this.log('warn', 'EARS', `[EARS] LiteRT text embedding error: ${msg}`);
        this.emit();
        return null;
      }
    }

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
   * Generates a 768-dim L2-normalized visual embedding from a lightweight `192x192` JPEG
   * via whichever Slot 2 engine is loaded (LiteRT UniversalEmbedder OR llama.cpp `18082`).
   * Keeps ZERO text prefix on image inputs.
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

    if (this.activeEngine === 'litert') {
      if (!this.multimodalTowersEnabled) {
        // Safe Text-Only boot: skip vision calls cleanly until user opts into Vision & Audio Towers.
        return null;
      }
      try {
        const base64Jpeg = extractBase64FromDataUrl(jpegUrl);
        const resp = await MiLiteRtSenses.embedImage({ base64Jpeg });
        if (resp.ok === false) {
          const errMsg = resp.error?.trim() || 'LiteRT-LM embedImage returned ok=false.';
          this.lastError = errMsg;
          this.log('error', 'EYES', `[EYES] LiteRT image embedding failed: ${errMsg}`);
          this.emit();
          return null;
        }
        const vec = parseLiteRtEmbeddingVector(resp.embedding, UNIFIED_EMBED_DIM);
        if (!vec) {
          this.log('warn', 'EYES', '[EYES] LiteRT returned empty or non-768d image embedding.');
          return null;
        }
        const resolvedBackend = normalizeActiveBackend(resp.backend);
        if (resolvedBackend) {
          this.activeBackend = resolvedBackend;
        }
        const latencyMs = Math.max(1, Math.round(resp.latencyMs || performance.now() - t0));
        this.lastLatencyMs = latencyMs;
        this.recordLanePulse('eyes', latencyMs);
        let normSq = 0;
        for (let i = 0; i < vec.length; i += 1) normSq += vec[i] * vec[i];
        this.log(
          'info',
          'EYES',
          `[EMBED IMG] backend=${resolvedBackend ?? this.activeBackend ?? 'CPU'} dim=${vec.length} norm=${Math.sqrt(normSq).toFixed(3)} jpegLen=${base64Jpeg.length}ch ${latencyMs}ms`,
        );
        if (!this.loggedFirstEyesOk) {
          this.loggedFirstEyesOk = true;
          const badge = formatSlot2AcceleratorBadge({
            activeEngine: 'litert',
            activeBackend: this.activeBackend,
            latencyMs,
          });
          this.log(
            'ok',
            'EYES',
            `[EYES] ${badge} active (dim=${vec.length} · ${LIVE_EYES_CAPTURE_SIZE}x${LIVE_EYES_CAPTURE_SIZE} JPEG).`,
          );
          this.emit();
        }
        return { vector: vec, latencyMs };
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.lastError = msg;
        this.log('error', 'EYES', `[EYES] LiteRT image embedding error: ${msg}`);
        this.emit();
        return null;
      }
    }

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
        const badge = formatSlot2AcceleratorBadge({
          activeEngine: 'llamacpp',
          activeBackend: 'CPU',
          latencyMs,
        });
        this.log(
          'ok',
          'EYES',
          `[EYES] ${badge} active (dim=${vec.length} · ${LIVE_EYES_CAPTURE_SIZE}x${LIVE_EYES_CAPTURE_SIZE} JPEG).`,
        );
        this.emit();
      }
      return { vector: vec, latencyMs };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.log('error', 'EYES', `[EYES] Native image embedding error: ${msg}`);
      return null;
    }
  }

  /**
   * Generates a 768-dim L2-normalized audio embedding from raw base64 WAV bytes
   * via LiteRT-LM `EmbeddingEngine` (audio tower runs safely on CPU; zero text prefix).
   */
  public async embedAudio(
    base64AudioOrDataUrl: string,
  ): Promise<{ vector: Float32Array; latencyMs: number } | null> {
    if (!this.isReady() || this.activeEngine !== 'litert') return null;
    const base64Audio = extractBase64FromDataUrl(base64AudioOrDataUrl);
    if (!base64Audio) return null;
    const t0 = performance.now();
    try {
      const resp = await MiLiteRtSenses.embedAudio({ base64Audio });
      if (resp.ok === false) {
        const errMsg = resp.error?.trim() || 'LiteRT-LM embedAudio returned ok=false.';
        this.lastError = errMsg;
        this.log('warn', 'EARS', `[EARS] LiteRT audio embedding failed: ${errMsg}`);
        this.emit();
        return null;
      }
      const vec = parseLiteRtEmbeddingVector(resp.embedding, UNIFIED_EMBED_DIM);
      if (!vec) {
        this.log('warn', 'EARS', '[EARS] LiteRT returned empty or non-768d audio embedding.');
        return null;
      }
      const latencyMs = Math.max(1, Math.round(resp.latencyMs || performance.now() - t0));
      this.lastLatencyMs = latencyMs;
      this.recordLanePulse('ears', latencyMs);
      return { vector: vec, latencyMs };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.lastError = msg;
      this.log('warn', 'EARS', `[EARS] LiteRT audio embedding error: ${msg}`);
      this.emit();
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

    const rankedAll = scoreUnifiedImageAgainstLabels(imgRes.vector, labelVecs);
    const confident = selectConfidentVisionMatches(rankedAll, { topK: 4 }).map((r) => ({
      label: r.label,
      score: r.score,
    }));
    const latencyMs = Math.max(1, Math.round(performance.now() - t0));
    const topRawStr = rankedAll
      .slice(0, 6)
      .map((r) => `${r.label}:${r.score.toFixed(3)}(dot=${r.rawDot.toFixed(3)})`)
      .join(', ');
    const keptStr = confident.map((c) => `${c.label}:${c.score.toFixed(3)}`).join(', ') || 'none';
    this.log(
      'info',
      'EYES',
      `[VISION SCORE] labels=${labels.length} cached=${labelVecs.length} ${latencyMs}ms | rawTop6=[${topRawStr}] | passed=[${keptStr}]`,
    );
    this.lastLatencyMs = latencyMs;
    return { vector: imgRes.vector, scores: confident, latencyMs };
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
