/**
 * Native C++ Capacitor `llama.cpp` Engine + Streaming GGUF Downloader (`miNativeLlm.ts`)
 * --------------------------------------------------------------------------------------
 * Automatically detects `Capacitor.isNativePlatform()`:
 *  - Inside the Android/iOS APK: streams 1.2B–2.6B LiquidAI `.gguf` models directly to
 *    `Directory.Data/models/<filename>` via `@capacitor/file-transfer` (zero WebView RAM spike),
 *    runs in-process native C++ inference via `llama-cpp-pro` with `use_mmap: true`, `n_ctx: 2048`,
 *    and enforces strict single-pass Cognitive JSON via GBNF grammar.
 *  - Inside Web Preview / Browser: stays inert with zero errors while exposing the catalog
 *    for Settings -> Mind and Settings -> Files, allowing Web Preview's ONNX Voice worker to run.
 */

import { useSyncExternalStore } from 'react';
import { Capacitor, type PluginListenerHandle } from '@capacitor/core';
import { Directory, Filesystem } from '@capacitor/filesystem';
import { FileTransfer, type ProgressStatus } from '@capacitor/file-transfer';
import { initLlama, type LlamaContext } from 'llama-cpp-pro';
import {
  buildCognitiveMessages,
  COGNITIVE_GBNF_GRAMMAR,
  parseCognitiveJsonPacket,
  type CognitivePacket,
  type CognitivePromptInput,
} from './cognitiveJsonSchema';
import { estimateTokenCount } from './voicePromptAndParser';

export type NativeGgufModelKey = 'lfm25_1_2b' | 'lfm25_2_6b' | 'lfm3_1_7b';

export interface NativeGgufModelSpec {
  id: NativeGgufModelKey;
  repo: string;
  filename: string;
  displayName: string;
  shortLabel: string;
  approxSizeMb: number;
  badge: string;
  badgeTone: 'recommended' | 'flagship' | 'experimental';
  description: string;
}

export const NATIVE_MODELS_SUBDIR = 'models';

export const NATIVE_GGUF_MODELS: ReadonlyArray<NativeGgufModelSpec> = [
  {
    id: 'lfm25_1_2b',
    repo: 'LiquidAI/LFM2.5-1.2B-Instruct-GGUF',
    filename: 'LFM2.5-1.2B-Instruct-Q4_K_M.gguf',
    displayName: 'LFM2.5-1.2B-Instruct (Q4_K_M)',
    shortLabel: 'LFM2.5-1.2B Native',
    approxSizeMb: 730,
    badge: 'Recommended for S25 Ultra APK (Fast & Smart)',
    badgeTone: 'recommended',
    description:
      'Fast, grounded 1.2B LiquidAI hybrid model in native C++ RAM with mmap & grammar-locked single-pass cognition.',
  },
  {
    id: 'lfm25_2_6b',
    repo: 'LiquidAI/LFM2.5-2.6B-GGUF',
    filename: 'LFM2.5-2.6B-Q4_K_M.gguf',
    displayName: 'LFM2.5-2.6B (Q4_K_M)',
    shortLabel: 'LFM2.5-2.6B Native',
    approxSizeMb: 1600,
    badge: 'Flagship APK Brain (12GB RAM · Highest IQ)',
    badgeTone: 'flagship',
    description:
      'Flagship 2.6B LiquidAI brain for 12GB+ RAM Android devices — richer inner thoughts, memory recall, and dialogue.',
  },
  {
    id: 'lfm3_1_7b',
    repo: 'LiquidAI/LFM3-1.7B-GGUF',
    filename: 'LFM3-1.7B-QAD-Q4_0.gguf',
    displayName: 'LFM3-1.7B (QAD-Q4_0)',
    shortLabel: 'LFM3-1.7B Native',
    approxSizeMb: 1050,
    badge: 'Experimental (Requires llama.cpp b11960+)',
    badgeTone: 'experimental',
    description:
      'Next-gen LiquidAI LFM3 1.7B QAD quantization. Experimental — requires llama.cpp build b11960 or newer.',
  },
];

export type NativeModelStatus =
  | 'not_downloaded'
  | 'downloading'
  | 'on_disk'
  | 'loading'
  | 'ready'
  | 'error';

export interface NativeGgufModelState {
  spec: NativeGgufModelSpec;
  status: NativeModelStatus;
  diskSizeBytes: number;
  diskUri: string | null;
  downloadedBytes: number;
  totalBytes: number;
  progressPercent: number;
  loadProgressPercent: number;
  error: string | null;
}

export interface NativeDiskGgufFile {
  filename: string;
  modelKey: NativeGgufModelKey | null;
  displayName: string;
  sizeBytes: number;
  uri: string;
  isLoaded: boolean;
}

export interface NativeLlmSnapshot {
  isNativePlatform: boolean;
  platform: string;
  models: Record<NativeGgufModelKey, NativeGgufModelState>;
  diskFiles: NativeDiskGgufFile[];
  totalDiskBytes: number;
  activeModelKey: NativeGgufModelKey | null;
  activeModelLabel: string | null;
  busyModelKey: NativeGgufModelKey | null;
  nThreads: number;
  nCtx: number;
  lastLatencyMs: number;
  lastTokensPerSec: number | null;
  lastError: string | null;
  scannedAt: number;
}

export interface NativeCognitiveGenerationResult {
  packet: CognitivePacket;
  rawText: string;
  tokenCount: number;
  latencyMs: number;
  tokensPerSec: number | null;
  modelKey: NativeGgufModelKey;
  modelLabel: string;
}

type NativeLogSink = (
  level: 'info' | 'ok' | 'warn' | 'error',
  category: 'LLM' | 'CACHE',
  message: string,
) => void;

const MIN_VALID_GGUF_BYTES = 10 * 1024 * 1024; // 10 MB sanity floor against truncated HTML/error files

/** Builds the canonical direct Hugging Face `.gguf` download URL. */
export function buildHfGgufUrl(repo: string, filename: string): string {
  const cleanRepo = repo.replace(/^\/+|\/+$/g, '');
  const cleanFile = filename.replace(/^\/+/, '');
  return `https://huggingface.co/${cleanRepo}/resolve/main/${cleanFile}`;
}

/** Strips a leading `file://` URI prefix so C++ `llama.cpp` receives a POSIX file path. */
export function stripFileUriScheme(uri: string): string {
  if (!uri) return '';
  return uri.startsWith('file://') ? uri.slice(7) : uri;
}

/** Formats byte counts into crisp MB or GB labels for Settings UI. */
export function formatGgufSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
  const mb = bytes / (1024 * 1024);
  if (mb >= 1024) {
    return `${(mb / 1024).toFixed(2)} GB`;
  }
  return `${mb.toFixed(1)} MB`;
}

/** Computes `downloaded MB / total MB (%)` progress formatting for streaming GGUF downloads. */
export function formatGgufProgress(
  downloadedBytes: number,
  totalBytes: number,
): {
  downloadedMb: string;
  totalMb: string;
  percent: number;
  label: string;
} {
  const safeDown = Math.max(0, Number.isFinite(downloadedBytes) ? downloadedBytes : 0);
  const safeTotal = Math.max(0, Number.isFinite(totalBytes) ? totalBytes : 0);
  const downloadedMb = (safeDown / (1024 * 1024)).toFixed(1);
  const totalMb = safeTotal > 0 ? (safeTotal / (1024 * 1024)).toFixed(1) : '?';
  const percent =
    safeTotal > 0 ? Math.max(0, Math.min(100, Math.round((safeDown / safeTotal) * 100))) : 0;
  const label =
    safeTotal > 0
      ? `${downloadedMb} MB / ${totalMb} MB (${percent}%)`
      : `${downloadedMb} MB downloaded`;
  return { downloadedMb, totalMb, percent, label };
}

/** Picks mobile-safe native thread count: 6 on 8+ core Android flagships, 4 otherwise. */
export function getRecommendedNativeThreads(hardwareConcurrency?: number): number {
  const cores =
    typeof hardwareConcurrency === 'number' && Number.isFinite(hardwareConcurrency)
      ? hardwareConcurrency
      : typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
        ? navigator.hardwareConcurrency
        : 4;
  return cores >= 8 ? 6 : 4;
}

function createInitialModelState(spec: NativeGgufModelSpec): NativeGgufModelState {
  return {
    spec,
    status: 'not_downloaded',
    diskSizeBytes: 0,
    diskUri: null,
    downloadedBytes: 0,
    totalBytes: spec.approxSizeMb * 1024 * 1024,
    progressPercent: 0,
    loadProgressPercent: 0,
    error: null,
  };
}

class MiNativeLlmManager {
  private readonly isNative: boolean;
  private readonly platformName: string;
  private readonly nCtx = 2048;
  private readonly nThreads: number;

  private models: Record<NativeGgufModelKey, NativeGgufModelState>;
  private diskFiles: NativeDiskGgufFile[] = [];
  private activeContext: LlamaContext | null = null;
  private activeModelKey: NativeGgufModelKey | null = null;
  private busyModelKey: NativeGgufModelKey | null = null;
  private lastLatencyMs = 0;
  private lastTokensPerSec: number | null = null;
  private lastError: string | null = null;
  private scannedAt = 0;
  private unloadHooksInstalled = false;

  private logSink: NativeLogSink | null = null;
  private listeners = new Set<() => void>();
  private snapshotCache: NativeLlmSnapshot | null = null;

  constructor() {
    let native = false;
    let platform = 'web';
    try {
      native = Boolean(Capacitor.isNativePlatform());
      platform = Capacitor.getPlatform();
    } catch {
      native = false;
      platform = 'web';
    }
    this.isNative = native;
    this.platformName = platform;
    this.nThreads = getRecommendedNativeThreads();

    this.models = {
      lfm25_1_2b: createInitialModelState(NATIVE_GGUF_MODELS[0]),
      lfm25_2_6b: createInitialModelState(NATIVE_GGUF_MODELS[1]),
      lfm3_1_7b: createInitialModelState(NATIVE_GGUF_MODELS[2]),
    };

    if (typeof window !== 'undefined' && this.isNative) {
      this.installUnloadCleanupHooks();
      void this.scanDiskModels();
    }
  }

  public setLogSink(sink: NativeLogSink): void {
    this.logSink = sink;
  }

  private log(
    level: 'info' | 'ok' | 'warn' | 'error',
    category: 'LLM' | 'CACHE',
    message: string,
  ): void {
    if (this.logSink) {
      this.logSink(level, category, message);
    }
  }

  private installUnloadCleanupHooks(): void {
    if (this.unloadHooksInstalled || typeof window === 'undefined') return;
    this.unloadHooksInstalled = true;
    const handleUnload = () => {
      if (this.activeContext) {
        void this.unloadModel();
      }
    };
    window.addEventListener('pagehide', handleUnload);
    window.addEventListener('beforeunload', handleUnload);
  }

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  private emit(): void {
    const totalDiskBytes = this.diskFiles.reduce((acc, f) => acc + f.sizeBytes, 0);
    const activeSpec = this.activeModelKey ? this.models[this.activeModelKey].spec : null;
    this.snapshotCache = {
      isNativePlatform: this.isNative,
      platform: this.platformName,
      models: {
        lfm25_1_2b: { ...this.models.lfm25_1_2b },
        lfm25_2_6b: { ...this.models.lfm25_2_6b },
        lfm3_1_7b: { ...this.models.lfm3_1_7b },
      },
      diskFiles: this.diskFiles.map((f) => ({ ...f })),
      totalDiskBytes,
      activeModelKey: this.activeModelKey,
      activeModelLabel: activeSpec ? activeSpec.shortLabel : null,
      busyModelKey: this.busyModelKey,
      nThreads: this.nThreads,
      nCtx: this.nCtx,
      lastLatencyMs: this.lastLatencyMs,
      lastTokensPerSec: this.lastTokensPerSec,
      lastError: this.lastError,
      scannedAt: this.scannedAt,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): NativeLlmSnapshot {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  }

  public isNativePlatform(): boolean {
    return this.isNative;
  }

  public isReady(): boolean {
    return this.isNative && this.activeContext !== null && this.activeModelKey !== null;
  }

  public getActiveModelLabel(): string | null {
    return this.activeModelKey ? this.models[this.activeModelKey].spec.shortLabel : null;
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
      // Directory already exists — safe to continue
    }
  }

  /**
   * Scans `Directory.Data/models` via `@capacitor/filesystem` (`stat` & `readdir`)
   * so existing `.gguf` files are detected on startup and NEVER redownloaded.
   */
  public async scanDiskModels(): Promise<NativeDiskGgufFile[]> {
    if (!this.isNative) {
      this.diskFiles = [];
      this.scannedAt = Date.now();
      this.emit();
      return [];
    }

    const foundByFilename = new Map<string, NativeDiskGgufFile>();

    // First inspect known catalog models via `Filesystem.stat`
    for (const spec of NATIVE_GGUF_MODELS) {
      const relPath = `${NATIVE_MODELS_SUBDIR}/${spec.filename}`;
      const prev = this.models[spec.id];
      const isBusy = prev.status === 'downloading' || prev.status === 'loading';
      try {
        const st = await Filesystem.stat({
          directory: Directory.Data,
          path: relPath,
        });
        if (st && st.type === 'file' && st.size >= MIN_VALID_GGUF_BYTES) {
          foundByFilename.set(spec.filename, {
            filename: spec.filename,
            modelKey: spec.id,
            displayName: spec.displayName,
            sizeBytes: st.size,
            uri: st.uri,
            isLoaded: this.activeModelKey === spec.id,
          });
          if (!isBusy) {
            this.models[spec.id] = {
              ...prev,
              status: this.activeModelKey === spec.id ? 'ready' : 'on_disk',
              diskSizeBytes: st.size,
              diskUri: st.uri,
              downloadedBytes: st.size,
              totalBytes: st.size,
              progressPercent: 100,
              error: null,
            };
          }
          continue;
        }
      } catch {
        // File does not exist yet
      }

      if (!isBusy) {
        this.models[spec.id] = {
          ...prev,
          status: prev.status === 'error' ? 'error' : 'not_downloaded',
          diskSizeBytes: 0,
          diskUri: null,
          progressPercent: 0,
        };
      }
    }

    // Also list any extra `.gguf` files in `Directory.Data/models` for Settings -> Files visibility
    try {
      const listing = await Filesystem.readdir({
        directory: Directory.Data,
        path: NATIVE_MODELS_SUBDIR,
      });
      for (const file of listing.files) {
        if (file.type !== 'file' || !file.name.toLowerCase().endsWith('.gguf')) continue;
        if (foundByFilename.has(file.name)) continue;
        const spec = NATIVE_GGUF_MODELS.find((m) => m.filename === file.name) ?? null;
        foundByFilename.set(file.name, {
          filename: file.name,
          modelKey: spec?.id ?? null,
          displayName: spec?.displayName ?? file.name,
          sizeBytes: file.size ?? 0,
          uri: file.uri,
          isLoaded: Boolean(spec && this.activeModelKey === spec.id),
        });
      }
    } catch {
      // models/ folder may not exist yet
    }

    this.diskFiles = Array.from(foundByFilename.values()).sort((a, b) => b.sizeBytes - a.sizeBytes);
    this.scannedAt = Date.now();
    this.emit();
    return this.diskFiles;
  }

  /**
   * Streams a `.gguf` model directly to Android/iOS disk via `@capacitor/file-transfer`
   * (zero WebView RAM buffering) and verifies existence via `Filesystem.stat` first.
   */
  public async downloadModel(modelKey: NativeGgufModelKey): Promise<boolean> {
    const spec = this.models[modelKey].spec;
    if (!this.isNative) {
      const msg = 'Native GGUF downloads are available inside the Android APK build.';
      this.models[modelKey] = { ...this.models[modelKey], error: msg };
      this.emit();
      return false;
    }

    if (this.busyModelKey) {
      return false;
    }

    const relPath = `${NATIVE_MODELS_SUBDIR}/${spec.filename}`;

    // Verify if already present on disk — never redownload an existing `.gguf`!
    try {
      const existing = await Filesystem.stat({
        directory: Directory.Data,
        path: relPath,
      });
      if (existing && existing.type === 'file' && existing.size >= MIN_VALID_GGUF_BYTES) {
        this.log(
          'ok',
          'CACHE',
          `[NATIVE DL] ${spec.filename} already on disk (${formatGgufSize(existing.size)}) — skipped redownload.`,
        );
        await this.scanDiskModels();
        return true;
      }
    } catch {
      // Not on disk yet — proceed with native streaming download
    }

    this.busyModelKey = modelKey;
    this.lastError = null;
    this.models[modelKey] = {
      ...this.models[modelKey],
      status: 'downloading',
      downloadedBytes: 0,
      totalBytes: spec.approxSizeMb * 1024 * 1024,
      progressPercent: 1,
      error: null,
    };
    this.emit();

    const url = buildHfGgufUrl(spec.repo, spec.filename);
    let progressHandle: PluginListenerHandle | null = null;
    let lastEmitAt = 0;

    try {
      await this.ensureModelsDirectory();
      const uriRes = await Filesystem.getUri({
        directory: Directory.Data,
        path: relPath,
      });

      this.log(
        'info',
        'LLM',
        `[NATIVE DL] Streaming ${spec.filename} (~${spec.approxSizeMb} MB) directly to device storage...`,
      );

      progressHandle = await FileTransfer.addListener('progress', (ev: ProgressStatus) => {
        if (ev.type !== 'download') return;
        if (ev.url && !ev.url.includes(spec.filename) && ev.url !== url) return;
        const now = Date.now();
        const total =
          ev.lengthComputable && ev.contentLength > 0
            ? ev.contentLength
            : spec.approxSizeMb * 1024 * 1024;
        const pct = total > 0 ? Math.max(1, Math.min(99, Math.round((ev.bytes / total) * 100))) : 1;
        this.models[modelKey] = {
          ...this.models[modelKey],
          status: 'downloading',
          downloadedBytes: ev.bytes,
          totalBytes: total,
          progressPercent: pct,
        };
        if (now - lastEmitAt >= 150 || pct >= 99) {
          lastEmitAt = now;
          this.emit();
        }
      });

      await FileTransfer.downloadFile({
        url,
        path: uriRes.uri,
        progress: true,
        readTimeout: 180_000,
        connectTimeout: 30_000,
      });

      const verified = await Filesystem.stat({
        directory: Directory.Data,
        path: relPath,
      });
      if (!verified || verified.size < MIN_VALID_GGUF_BYTES) {
        try {
          await Filesystem.deleteFile({ directory: Directory.Data, path: relPath });
        } catch {
          /* ignore */
        }
        throw new Error(
          `Downloaded file too small (${verified?.size ?? 0} bytes) — Hugging Face download may have been interrupted.`,
        );
      }

      this.models[modelKey] = {
        ...this.models[modelKey],
        status: 'on_disk',
        diskSizeBytes: verified.size,
        diskUri: verified.uri,
        downloadedBytes: verified.size,
        totalBytes: verified.size,
        progressPercent: 100,
        error: null,
      };
      this.log(
        'ok',
        'LLM',
        `[NATIVE DL] Downloaded ${spec.filename} (${formatGgufSize(verified.size)}) to native storage.`,
      );
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.lastError = msg;
      this.models[modelKey] = {
        ...this.models[modelKey],
        status: 'error',
        progressPercent: 0,
        error: msg,
      };
      this.log('error', 'LLM', `[NATIVE DL ERR] ${spec.filename}: ${msg}`);
      return false;
    } finally {
      if (progressHandle) {
        try {
          await progressHandle.remove();
        } catch {
          /* ignore */
        }
      }
      if (this.busyModelKey === modelKey) {
        this.busyModelKey = null;
      }
      await this.scanDiskModels();
    }
  }

  /**
   * Releases any currently active native `llama.cpp` context and frees C++ RAM cleanly.
   */
  public async unloadModel(): Promise<void> {
    const prevKey = this.activeModelKey;
    const prevCtx = this.activeContext;
    this.activeContext = null;
    this.activeModelKey = null;

    if (prevCtx) {
      try {
        await prevCtx.release();
        this.log(
          'info',
          'LLM',
          `[NATIVE LLM] Released C++ context (${prevKey ? this.models[prevKey].spec.shortLabel : 'GGUF'}).`,
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.log('warn', 'LLM', `[NATIVE LLM] Release warning: ${msg}`);
      }
    }

    if (prevKey && this.models[prevKey].status === 'ready') {
      this.models[prevKey] = {
        ...this.models[prevKey],
        status: this.models[prevKey].diskSizeBytes >= MIN_VALID_GGUF_BYTES ? 'on_disk' : 'not_downloaded',
        loadProgressPercent: 0,
      };
    }
    this.diskFiles = this.diskFiles.map((f) => ({ ...f, isLoaded: false }));
    this.emit();
  }

  /**
   * Loads a downloaded `.gguf` into in-process native C++ `llama.cpp` with mobile-safe params:
   * `n_ctx: 2048`, `n_threads: 4–6`, `use_mmap: true`, `use_mlock: false`, `n_gpu_layers: 0`.
   */
  public async loadModel(modelKey: NativeGgufModelKey): Promise<boolean> {
    const spec = this.models[modelKey].spec;
    if (!this.isNative) {
      return false;
    }
    if (this.activeModelKey === modelKey && this.activeContext) {
      return true;
    }
    if (this.busyModelKey) {
      return false;
    }

    // Explicitly release any previous native context BEFORE initializing a new GGUF!
    if (this.activeContext) {
      await this.unloadModel();
    }

    const relPath = `${NATIVE_MODELS_SUBDIR}/${spec.filename}`;
    this.busyModelKey = modelKey;
    this.lastError = null;
    this.models[modelKey] = {
      ...this.models[modelKey],
      status: 'loading',
      loadProgressPercent: 5,
      error: null,
    };
    this.emit();

    const t0 = performance.now();
    try {
      const st = await Filesystem.stat({
        directory: Directory.Data,
        path: relPath,
      });
      if (!st || st.size < MIN_VALID_GGUF_BYTES) {
        throw new Error(`${spec.filename} is not downloaded yet.`);
      }

      const nativeModelPath = stripFileUriScheme(st.uri);
      this.log(
        'info',
        'LLM',
        `[NATIVE LLM] Loading ${spec.shortLabel} via C++ llama.cpp (n_ctx=${this.nCtx}, threads=${this.nThreads}, mmap=true)...`,
      );

      const ctx = await initLlama(
        {
          model: nativeModelPath,
          n_ctx: this.nCtx,
          n_threads: this.nThreads,
          use_mmap: true,
          use_mlock: false,
          n_gpu_layers: 0,
        },
        (progress) => {
          const pct = Math.max(5, Math.min(99, Math.round(progress * 100)));
          this.models[modelKey] = {
            ...this.models[modelKey],
            status: 'loading',
            loadProgressPercent: pct,
          };
          this.emit();
        },
      );

      this.activeContext = ctx;
      this.activeModelKey = modelKey;
      const loadMs = Math.max(1, Math.round(performance.now() - t0));
      this.lastLatencyMs = loadMs;
      this.models[modelKey] = {
        ...this.models[modelKey],
        status: 'ready',
        diskSizeBytes: st.size,
        diskUri: st.uri,
        loadProgressPercent: 100,
        error: null,
      };
      this.log(
        'ok',
        'LLM',
        `[NATIVE LLM] Ready: ${spec.shortLabel} (${formatGgufSize(st.size)}) in ${loadMs}ms · GBNF single-pass active.`,
      );
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.lastError = msg;
      this.models[modelKey] = {
        ...this.models[modelKey],
        status: 'error',
        loadProgressPercent: 0,
        error: msg,
      };
      this.log('error', 'LLM', `[NATIVE LLM ERR] Failed to load ${spec.shortLabel}: ${msg}`);
      return false;
    } finally {
      if (this.busyModelKey === modelKey) {
        this.busyModelKey = null;
      }
      await this.scanDiskModels();
    }
  }

  /**
   * Unloads (if active) and deletes a native `.gguf` file from `Directory.Data/models/`.
   */
  public async deleteDiskFile(filename: string): Promise<boolean> {
    if (!this.isNative) return false;

    const spec = NATIVE_GGUF_MODELS.find((m) => m.filename === filename) ?? null;
    if (spec && this.activeModelKey === spec.id) {
      await this.unloadModel();
    }

    try {
      await Filesystem.deleteFile({
        directory: Directory.Data,
        path: `${NATIVE_MODELS_SUBDIR}/${filename}`,
      });
      this.log('info', 'CACHE', `[NATIVE FILES] Deleted ${filename} from device storage.`);
      if (spec) {
        this.models[spec.id] = createInitialModelState(spec);
      }
      await this.scanDiskModels();
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.log('warn', 'CACHE', `[NATIVE FILES] Could not delete ${filename}: ${msg}`);
      await this.scanDiskModels();
      return false;
    }
  }

  public async deleteModel(modelKey: NativeGgufModelKey): Promise<boolean> {
    return this.deleteDiskFile(this.models[modelKey].spec.filename);
  }

  /**
   * Runs single-pass GBNF-constrained cognitive JSON generation in native C++ `llama.cpp`.
   * Returns `null` if no native model is loaded or generation/parsing fails (so caller falls back cleanly).
   */
  public async generateCognitivePacket(
    input: CognitivePromptInput,
  ): Promise<NativeCognitiveGenerationResult | null> {
    if (!this.isNative || !this.activeContext || !this.activeModelKey) {
      return null;
    }

    const modelKey = this.activeModelKey;
    const spec = this.models[modelKey].spec;
    const messages = buildCognitiveMessages(input);
    const t0 = performance.now();

    try {
      const result = await this.activeContext.completion({
        messages,
        grammar: COGNITIVE_GBNF_GRAMMAR,
        n_predict: 140,
        temperature: input.mode === 'inspect' ? 0.1 : 0.35,
        top_k: 40,
        top_p: 0.9,
        penalty_repeat: 1.08,
        enable_thinking: false,
      });

      const rawText = (result.content || result.text || '').trim();
      const packet = parseCognitiveJsonPacket(rawText);
      const latencyMs = Math.max(1, Math.round(performance.now() - t0));
      const tokenCount = Math.max(
        1,
        result.tokens_predicted || estimateTokenCount(rawText),
      );
      const tokensPerSec =
        typeof result.timings?.predicted_per_second === 'number' &&
        Number.isFinite(result.timings.predicted_per_second) &&
        result.timings.predicted_per_second > 0
          ? Number(result.timings.predicted_per_second.toFixed(1))
          : Number(((tokenCount / latencyMs) * 1000).toFixed(1));

      this.lastLatencyMs = latencyMs;
      this.lastTokensPerSec = tokensPerSec;
      this.emit();

      if (!packet) {
        this.log(
          'warn',
          'LLM',
          `[NATIVE LLM] ${spec.shortLabel} returned unparseable JSON (${latencyMs}ms): "${rawText.slice(0, 120)}"`,
        );
        return null;
      }

      this.log(
        'info',
        'LLM',
        `[NATIVE LLM] ${spec.shortLabel} generated ${tokenCount} tok (${tokensPerSec} tok/s, ${latencyMs}ms) · mood=${packet.mood} action=${packet.action}`,
      );

      return {
        packet,
        rawText,
        tokenCount,
        latencyMs,
        tokensPerSec,
        modelKey,
        modelLabel: spec.shortLabel,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.lastError = msg;
      this.log('error', 'LLM', `[NATIVE LLM ERR] Completion failed: ${msg}`);
      this.emit();
      return null;
    }
  }
}

export const miNativeLlm = new MiNativeLlmManager();

export function useNativeLlmSnapshot(): NativeLlmSnapshot {
  return useSyncExternalStore(
    (cb) => miNativeLlm.subscribe(cb),
    () => miNativeLlm.getSnapshot(),
    () => miNativeLlm.getSnapshot(),
  );
}
