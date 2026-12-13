/**
 * Native Android Upstream `llama.cpp` Sidecar Brain LLM (`miNativeLlm.ts`)
 * ------------------------------------------------------------------------
 * Automatically detects `Capacitor.isNativePlatform()`:
 *  - Inside the Android APK: streams 1.2B–2.6B LiquidAI `.gguf` models directly to
 *    `Directory.Data/models/<filename>` via `@capacitor/file-transfer` (zero WebView RAM spike),
 *    also detects ANY user-imported custom `.gguf` file in `Directory.Data/models/`,
 *    runs latest upstream `libllama_server.so` (Arm KleidiAI) on loopback `127.0.0.1:18081`
 *    (`n_ctx=4096`, `threads=4`), and enforces strict single-pass Cognitive JSON via OpenAI
 *    `response_format: { type: "json_schema" }`.
 *  - Inside Web Preview / Browser: stays safely inert with zero errors while Mi runs her
 *    instant built-in 9.48M local JS brain.
 */

import { useSyncExternalStore } from 'react';
import { Capacitor, type PluginListenerHandle } from '@capacitor/core';
import { Directory, Filesystem } from '@capacitor/filesystem';
import { FileTransfer, type ProgressStatus } from '@capacitor/file-transfer';
import {
  buildCognitiveMessages,
  buildPlainTextCognitivePacket,
  formatPacketToCompactJson,
  parseCognitiveJsonPacket,
  type CognitivePacket,
  type CognitivePromptInput,
} from './cognitiveJsonSchema';
import {
  buildChatCompletionsRequestBody,
  classifyGgufFilename,
  LLAMA_LLM_PORT,
  MiLlamaServer,
  parseChatCompletionsResponse,
} from './miLlamaServerBridge';
import { miNativeSenses, verifyDownloadedFileBytes } from './miNativeSenses';
import { estimateTokenCount, type VoiceChatMessage } from './voicePromptAndParser';

export type NativeGgufModelKey =
  | 'lfm3_1_7b'
  | 'gemma3_1b'
  | 'llama32_3b'
  | 'gemma4_e2b'
  | 'lfm25_1_2b'
  | 'lfm25_2_6b';

export interface NativeGgufModelSpec {
  id: NativeGgufModelKey;
  repo: string;
  filename: string;
  displayName: string;
  shortLabel: string;
  approxSizeMb: number;
  minBytes: number;
  supportsThinking: boolean;
  badge: string;
  badgeTone: 'recommended' | 'flagship' | 'experimental';
  description: string;
}

export const NATIVE_MODELS_SUBDIR = 'models';
const PROGRESS_EMIT_INTERVAL_MS = 250;

export const NATIVE_GGUF_MODELS: ReadonlyArray<NativeGgufModelSpec> = [
  {
    id: 'lfm3_1_7b',
    repo: 'LiquidAI/LFM3-1.7B-GGUF',
    filename: 'LFM3-1.7B-Q4_K_M.gguf',
    displayName: 'LFM3-1.7B (Q4_K_M)',
    shortLabel: 'LFM3-1.7B Native',
    approxSizeMb: 1050,
    minBytes: 950_000_000,
    supportsThinking: true,
    badge: 'Recommended · Flagship 2026 Tri-Hybrid Brain',
    badgeTone: 'recommended',
    description:
      'Flagship 2026 LiquidAI LFM3 1.7B running on latest upstream llama.cpp (Arm KleidiAI) with KV-cached static prompt & compact JSON cognition.',
  },
  {
    id: 'gemma3_1b',
    repo: 'unsloth/gemma-3-1b-it-GGUF',
    filename: 'gemma-3-1b-it-Q4_K_M.gguf',
    displayName: 'Gemma 3 1B (Blazing Fast · ~806 MB)',
    shortLabel: 'Gemma 3 1B Native',
    approxSizeMb: 806,
    minBytes: 750_000_000,
    supportsThinking: false,
    badge: 'Blazing Fast · ~806 MB · Low Latency',
    badgeTone: 'recommended',
    description:
      'Snappy 1B Gemma 3 instruction model with sub-second KV-cached replies and minimal RAM usage.',
  },
  {
    id: 'llama32_3b',
    repo: 'bartowski/Llama-3.2-3B-Instruct-GGUF',
    filename: 'Llama-3.2-3B-Instruct-Q4_K_M.gguf',
    displayName: 'Llama 3.2 3B Instruct (Smart 3B · ~2.0 GB)',
    shortLabel: 'Llama 3.2 3B Native',
    approxSizeMb: 2020,
    minBytes: 1_900_000_000,
    supportsThinking: false,
    badge: 'Smart 3B · ~2.0 GB · Sharp Persona',
    badgeTone: 'flagship',
    description:
      'Strong 3B instruction-following companion model for crisp, accurate answers in Mi’s quiet lowercase voice.',
  },
  {
    id: 'gemma4_e2b',
    repo: 'unsloth/gemma-4-E2B-it-GGUF',
    filename: 'gemma-4-E2B-it-Q4_K_M.gguf',
    displayName: 'Gemma 4 E2B (2.3B Active · ~3.11 GB)',
    shortLabel: 'Gemma 4 E2B Native',
    approxSizeMb: 3110,
    minBytes: 2_900_000_000,
    supportsThinking: true,
    badge: '2.3B Active · ~3.11 GB · Flagship Quality',
    badgeTone: 'flagship',
    description:
      'Next-gen Gemma 4 E2B with 2.3B active parameters per token — deepest conversational subtlety and memory recall.',
  },
  {
    id: 'lfm25_1_2b',
    repo: 'LiquidAI/LFM2.5-1.2B-Instruct-GGUF',
    filename: 'LFM2.5-1.2B-Instruct-Q4_K_M.gguf',
    displayName: 'LFM2.5-1.2B-Instruct (Q4_K_M)',
    shortLabel: 'LFM2.5-1.2B Native',
    approxSizeMb: 730,
    minBytes: 650_000_000,
    supportsThinking: false,
    badge: 'Fast & Lightweight',
    badgeTone: 'experimental',
    description:
      'Ultra-responsive 1.2B LiquidAI hybrid model in native sidecar RAM with lowest storage footprint.',
  },
  {
    id: 'lfm25_2_6b',
    repo: 'LiquidAI/LFM2.5-2.6B-GGUF',
    filename: 'LFM2.5-2.6B-Q4_K_M.gguf',
    displayName: 'LFM2.5-2.6B (Q4_K_M)',
    shortLabel: 'LFM2.5-2.6B Native',
    approxSizeMb: 1600,
    minBytes: 1_450_000_000,
    supportsThinking: false,
    badge: 'Max Reasoning (12GB RAM)',
    badgeTone: 'flagship',
    description:
      'Max-capacity 2.6B LiquidAI brain for 12GB+ RAM Android devices — richest inner thoughts, memory recall, and dialogue.',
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
  isCustom: boolean;
  displayName: string;
  sizeBytes: number;
  uri: string;
  isLoaded: boolean;
}

export interface NativeLlmSnapshot {
  isNativePlatform: boolean;
  platform: string;
  port: number;
  models: Record<NativeGgufModelKey, NativeGgufModelState>;
  diskFiles: NativeDiskGgufFile[];
  customDiskFiles: NativeDiskGgufFile[];
  totalDiskBytes: number;
  activeModelKey: NativeGgufModelKey | null;
  activeCustomFilename: string | null;
  activeModelLabel: string | null;
  busyModelKey: NativeGgufModelKey | null;
  busyCustomFilename: string | null;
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
  compactAssistantJson: string;
  messages: VoiceChatMessage[];
  tokenCount: number;
  latencyMs: number;
  promptMs: number | null;
  tokensPerSec: number | null;
  modelKey: NativeGgufModelKey | 'custom';
  modelLabel: string;
  badgeLabel: string;
  attemptUsed: 1 | 2;
  httpStatus: number;
}

export interface NativeLlmDiagnosticResult {
  ok: boolean;
  httpStatus: number | null;
  latencyMs: number;
  attemptUsed: 1 | 2 | null;
  modelLabel: string | null;
  reply: string | null;
  rawSnippet: string | null;
  error: string | null;
}

/**
 * Formats a compact model badge name for Quiet Log (e.g., `LFM3-1.7B`, `LFM2.5-1.2B`, `LFM2.5-2.6B`).
 */
export function formatNativeModelBadgeName(modelLabel: string | null | undefined): string {
  const clean = (modelLabel ?? '')
    .replace(/\s+Native$/i, '')
    .replace(/\s*\(Q\d[^)]*\)/gi, '')
    .trim();
  if (!clean) return 'Native LLM';
  return clean.length > 22 ? `${clean.slice(0, 21)}…` : clean;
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

/** Strips a leading `file://` URI prefix so C++ `llama-server` receives a POSIX file path. */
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

/** Picks mobile-safe native thread count for Slot 1 `llama-server` (up to 6 threads on modern Arm64). */
export function getRecommendedNativeThreads(hardwareConcurrency?: number): number {
  const cores =
    typeof hardwareConcurrency === 'number' && Number.isFinite(hardwareConcurrency)
      ? hardwareConcurrency
      : typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
        ? navigator.hardwareConcurrency
        : 6;
  if (cores >= 6) return 6;
  return Math.max(2, Math.min(6, Math.floor(cores)));
}

/** Detects whether a GGUF filename belongs to a thinking-capable family (LFM3 / Gemma 4 / Qwen3). */
export function inferSupportsThinkingFromFilename(filename: string): boolean {
  const lower = filename.trim().toLowerCase();
  return (
    lower.includes('lfm3') ||
    lower.includes('gemma-4') ||
    lower.includes('gemma_4') ||
    lower.includes('gemma4') ||
    lower.includes('qwen3') ||
    lower.includes('deepseek-r1')
  );
}

/** Formats a custom imported `.gguf` filename into a clean short label. */
export function formatCustomGgufLabel(filename: string): string {
  return filename.replace(/\.gguf$/i, '').slice(0, 34);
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
  private readonly port = LLAMA_LLM_PORT;
  private readonly nCtx = 2048;
  private readonly nThreads: number;

  private models: Record<NativeGgufModelKey, NativeGgufModelState>;
  private diskFiles: NativeDiskGgufFile[] = [];
  private activeModelKey: NativeGgufModelKey | null = null;
  private activeCustomFilename: string | null = null;
  private busyModelKey: NativeGgufModelKey | null = null;
  private busyCustomFilename: string | null = null;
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

    const map = {} as Record<NativeGgufModelKey, NativeGgufModelState>;
    for (const spec of NATIVE_GGUF_MODELS) {
      map[spec.id] = createInitialModelState(spec);
    }
    this.models = map;

    if (this.isNative) {
      this.installLifecycleHooks();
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
    this.logSink?.(level, category, message);
  }

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(): void {
    const modelsCopy = {} as Record<NativeGgufModelKey, NativeGgufModelState>;
    for (const spec of NATIVE_GGUF_MODELS) {
      modelsCopy[spec.id] = { ...this.models[spec.id] };
    }
    const diskCopy = this.diskFiles.map((f) => ({ ...f }));
    const customDiskFiles = diskCopy.filter((f) => f.isCustom);
    const totalDiskBytes = diskCopy.reduce((acc, f) => acc + f.sizeBytes, 0);
    const activeModelLabel = this.activeModelKey
      ? this.models[this.activeModelKey].spec.shortLabel
      : this.activeCustomFilename
        ? `${formatCustomGgufLabel(this.activeCustomFilename)} Native`
        : null;

    this.snapshotCache = {
      isNativePlatform: this.isNative,
      platform: this.platformName,
      port: this.port,
      models: modelsCopy,
      diskFiles: diskCopy,
      customDiskFiles,
      totalDiskBytes,
      activeModelKey: this.activeModelKey,
      activeCustomFilename: this.activeCustomFilename,
      activeModelLabel,
      busyModelKey: this.busyModelKey,
      busyCustomFilename: this.busyCustomFilename,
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
    return this.isNative && (this.activeModelKey !== null || this.activeCustomFilename !== null);
  }

  public isBusy(): boolean {
    return this.busyModelKey !== null || this.busyCustomFilename !== null;
  }

  public getActiveModelLabel(): string | null {
    if (this.activeModelKey) return this.models[this.activeModelKey].spec.shortLabel;
    if (this.activeCustomFilename) return `${formatCustomGgufLabel(this.activeCustomFilename)} Native`;
    return null;
  }

  private installLifecycleHooks(): void {
    if (this.unloadHooksInstalled || typeof window === 'undefined') return;
    this.unloadHooksInstalled = true;
    const stopSafe = () => {
      if (this.activeModelKey || this.activeCustomFilename) {
        void this.unloadModel();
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

  private async getModelFileUri(filename: string): Promise<string> {
    const { uri } = await Filesystem.getUri({
      path: `${NATIVE_MODELS_SUBDIR}/${filename}`,
      directory: Directory.Data,
    });
    return uri;
  }

  /**
   * Scans `Directory.Data/models/` for Brain LLM `.gguf` files (both catalog & user-imported custom GGUFs,
   * excluding EmbeddingGemma 2 / mmproj senses files). Called lazily on Settings -> Files or user actions.
   */
  public async scanDiskModels(): Promise<NativeDiskGgufFile[]> {
    if (!this.isNative) {
      this.diskFiles = [];
      this.scannedAt = Date.now();
      this.emit();
      return [];
    }

    await this.ensureModelsDirectory();

    const found: NativeDiskGgufFile[] = [];
    const byLowerName = new Map<string, NativeDiskGgufFile>();

    try {
      const listing = await Filesystem.readdir({
        path: NATIVE_MODELS_SUBDIR,
        directory: Directory.Data,
      });

      for (const entry of listing.files) {
        const name = typeof entry === 'string' ? entry : entry.name;
        if (!name || !name.toLowerCase().endsWith('.gguf')) continue;
        if (classifyGgufFilename(name) === 'catalog_senses') continue;

        let sizeBytes = typeof entry === 'string' ? 0 : Number(entry.size) || 0;
        let uri = typeof entry === 'string' ? '' : entry.uri || '';

        if (!uri || sizeBytes <= 0) {
          try {
            const st = await Filesystem.stat({
              path: `${NATIVE_MODELS_SUBDIR}/${name}`,
              directory: Directory.Data,
            });
            sizeBytes = Number(st.size) || sizeBytes;
            uri = st.uri || uri;
          } catch {
            // Keep partial stat
          }
        }
        if (!uri) {
          try {
            uri = await this.getModelFileUri(name);
          } catch {
            uri = `${NATIVE_MODELS_SUBDIR}/${name}`;
          }
        }

        const matchedSpec =
          NATIVE_GGUF_MODELS.find((m) => m.filename.toLowerCase() === name.toLowerCase()) ?? null;
        const isCustom = matchedSpec === null;
        const record: NativeDiskGgufFile = {
          filename: name,
          modelKey: matchedSpec?.id ?? null,
          isCustom,
          displayName: matchedSpec?.displayName ?? formatCustomGgufLabel(name),
          sizeBytes,
          uri,
          isLoaded: matchedSpec
            ? this.activeModelKey === matchedSpec.id
            : this.activeCustomFilename === name,
        };
        found.push(record);
        byLowerName.set(name.toLowerCase(), record);
      }
    } catch (err) {
      this.log(
        'warn',
        'CACHE',
        `Native GGUF scan skipped: ${err instanceof Error ? err.message : String(err)}`,
      );
    }

    found.sort((a, b) => b.sizeBytes - a.sizeBytes);
    this.diskFiles = found;
    this.scannedAt = Date.now();

    for (const spec of NATIVE_GGUF_MODELS) {
      const st = this.models[spec.id];
      const disk = byLowerName.get(spec.filename.toLowerCase());
      if (st.status === 'downloading' || st.status === 'loading') continue;

      if (disk && disk.sizeBytes >= spec.minBytes) {
        st.diskSizeBytes = disk.sizeBytes;
        st.diskUri = disk.uri;
        st.totalBytes = disk.sizeBytes;
        st.downloadedBytes = disk.sizeBytes;
        st.progressPercent = 100;
        st.status = this.activeModelKey === spec.id ? 'ready' : 'on_disk';
      } else {
        st.diskSizeBytes = disk?.sizeBytes ?? 0;
        st.diskUri = disk?.uri ?? null;
        if (this.activeModelKey !== spec.id) {
          st.status = 'not_downloaded';
          st.downloadedBytes = 0;
          st.progressPercent = 0;
        }
      }
    }

    this.emit();
    return found;
  }

  /**
   * Streams a `.gguf` directly to device storage using native `@capacitor/file-transfer`.
   * Progress UI emits are strictly throttled to >= 250ms.
   */
  public async downloadModel(modelKey: NativeGgufModelKey): Promise<boolean> {
    if (!this.isNative) {
      this.log('warn', 'LLM', 'Native GGUF download is only available inside the Android APK.');
      return false;
    }
    if (this.isBusy()) {
      this.log('warn', 'LLM', 'Another native model operation is already in progress.');
      return false;
    }

    const st = this.models[modelKey];
    const spec = st.spec;
    const url = buildHfGgufUrl(spec.repo, spec.filename);
    const finalRelPath = `${NATIVE_MODELS_SUBDIR}/${spec.filename}`;
    const partFilename = `${spec.filename}.part`;
    const partRelPath = `${NATIVE_MODELS_SUBDIR}/${partFilename}`;

    this.busyModelKey = modelKey;
    st.status = 'downloading';
    st.error = null;
    st.downloadedBytes = 0;
    st.totalBytes = spec.approxSizeMb * 1024 * 1024;
    st.progressPercent = 0;
    this.lastError = null;
    this.emit();

    this.log(
      'info',
      'LLM',
      `[NATIVE LLM] Streaming ${spec.displayName} (~${spec.approxSizeMb} MB) to atomic .part staging file...`,
    );

    let progressHandle: PluginListenerHandle | null = null;
    let lastEmitAt = 0;
    let expectedContentLength = 0;

    try {
      await this.ensureModelsDirectory();
      try {
        await Filesystem.deleteFile({ path: partRelPath, directory: Directory.Data });
      } catch {
        // ignore if no stale .part exists
      }
      const partUri = await this.getModelFileUri(partFilename);

      progressHandle = await FileTransfer.addListener('progress', (ev: ProgressStatus) => {
        if (ev.type !== 'download') return;
        if (ev.url && ev.url !== url) return;
        const now = Date.now();
        const bytes = Math.max(0, Number(ev.bytes) || 0);
        const reportedLen = Number(ev.contentLength) || 0;
        if (reportedLen > 0) {
          expectedContentLength = Math.max(expectedContentLength, reportedLen);
        }
        const total = Math.max(bytes, reportedLen || st.totalBytes);
        const pct = total > 0 ? Math.min(100, Math.round((bytes / total) * 100)) : 0;

        st.downloadedBytes = bytes;
        st.totalBytes = total;
        st.progressPercent = pct;

        if (now - lastEmitAt >= PROGRESS_EMIT_INTERVAL_MS || pct >= 100) {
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

      const stat = await Filesystem.stat({
        path: partRelPath,
        directory: Directory.Data,
      });
      const finalSize = Number(stat.size) || 0;
      const check = verifyDownloadedFileBytes(
        finalSize,
        spec.minBytes,
        expectedContentLength,
      );
      if (!check.ok) {
        try {
          await Filesystem.deleteFile({ path: partRelPath, directory: Directory.Data });
        } catch {
          // ignore cleanup failure
        }
        throw new Error(check.reason ?? 'Downloaded model file failed byte-size verification.');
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

      const finalUri = await this.getModelFileUri(spec.filename);
      st.diskSizeBytes = finalSize;
      st.diskUri = finalUri;
      st.downloadedBytes = finalSize;
      st.totalBytes = finalSize;
      st.progressPercent = 100;
      st.status = 'on_disk';
      st.error = null;

      this.log(
        'ok',
        'LLM',
        `[NATIVE LLM] Verified & saved ${spec.filename} (${formatGgufSize(finalSize)}) to device disk.`,
      );
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      st.status = 'error';
      st.error = msg;
      this.lastError = msg;
      this.log('error', 'LLM', `[NATIVE LLM] Download failed for ${spec.displayName}: ${msg}`);
      try {
        await Filesystem.deleteFile({ path: partRelPath, directory: Directory.Data });
      } catch {
        // ignore if file wasn't created
      }
      return false;
    } finally {
      if (progressHandle) {
        try {
          await progressHandle.remove();
        } catch {
          // ignore
        }
      }
      this.busyModelKey = null;
      await this.scanDiskModels();
      this.emit();
    }
  }

  /**
   * Starts the native upstream `llama-server` sidecar process on loopback `127.0.0.1:18081`
   * for a catalog LiquidAI GGUF model.
   */
  public async loadModel(modelKey: NativeGgufModelKey): Promise<boolean> {
    if (!this.isNative) {
      this.log('warn', 'LLM', 'Native llama.cpp sidecar is only available inside the Android APK.');
      return false;
    }
    if (this.isBusy()) {
      this.log('warn', 'LLM', 'Another native model operation is already in progress.');
      return false;
    }

    if (this.activeModelKey === modelKey && !this.activeCustomFilename) {
      return true;
    }

    const st = this.models[modelKey];
    const spec = st.spec;

    this.busyModelKey = modelKey;
    st.error = null;
    this.lastError = null;

    try {
      if (!st.diskUri || st.diskSizeBytes < MIN_VALID_GGUF_BYTES) {
        await this.scanDiskModels();
      }
      if (!st.diskUri || st.diskSizeBytes < MIN_VALID_GGUF_BYTES) {
        throw new Error(`Model file ${spec.filename} is not on disk. Download or import it first.`);
      }

      if (this.activeModelKey || this.activeCustomFilename) {
        await this.unloadModelInternal();
      }

      st.status = 'loading';
      st.loadProgressPercent = 25;
      this.emit();

      const posixPath = stripFileUriScheme(st.diskUri);
      const t0 = performance.now();

      this.log(
        'info',
        'LLM',
        `[NATIVE LLM] Launching upstream llama-server (KleidiAI) for ${spec.displayName} on 127.0.0.1:${this.port} (ctx=${this.nCtx}, threads=${this.nThreads})...`,
      );

      const started = await MiLlamaServer.startServer({
        slot: 'llm',
        modelPath: posixPath,
        port: this.port,
        ctxSize: this.nCtx,
        threads: this.nThreads,
        embeddings: false,
        supportsThinking: spec.supportsThinking,
      });

      if (!started.ok) {
        throw new Error('MiLlamaServer.startServer returned ok=false');
      }

      this.activeModelKey = modelKey;
      this.activeCustomFilename = null;
      st.status = 'ready';
      st.loadProgressPercent = 100;
      st.error = null;

      const elapsedSec = ((performance.now() - t0) / 1000).toFixed(1);
      this.log(
        'ok',
        'LLM',
        `[NATIVE LLM] ${spec.shortLabel} ready on 127.0.0.1:${started.port} in ${elapsedSec}s (ctx=${this.nCtx}, ${this.nThreads}t, KV cache + JSON Schema locked).`,
      );
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      st.status = st.diskSizeBytes >= spec.minBytes ? 'on_disk' : 'error';
      st.loadProgressPercent = 0;
      st.error = msg;
      this.lastError = msg;
      this.activeModelKey = null;
      this.log('error', 'LLM', `[NATIVE LLM] Failed to start ${spec.displayName}: ${msg}`);
      return false;
    } finally {
      this.busyModelKey = null;
      this.syncDiskLoadedFlags();
      this.emit();
    }
  }

  /**
   * Starts Slot 1 (`127.0.0.1:18081`) with ANY user-imported custom `.gguf` file on disk!
   */
  public async loadCustomModel(filename: string): Promise<boolean> {
    if (!this.isNative) {
      this.log('warn', 'LLM', 'Native llama.cpp sidecar is only available inside the Android APK.');
      return false;
    }
    if (this.isBusy()) {
      this.log('warn', 'LLM', 'Another native model operation is already in progress.');
      return false;
    }
    if (this.activeCustomFilename === filename && !this.activeModelKey) {
      return true;
    }

    this.busyCustomFilename = filename;
    this.lastError = null;
    this.emit();

    try {
      const files = await this.scanDiskModels();
      const target = files.find((f) => f.filename === filename);
      if (!target || target.sizeBytes < MIN_VALID_GGUF_BYTES) {
        throw new Error(`Custom GGUF file ${filename} not found or incomplete on disk.`);
      }

      if (this.activeModelKey || this.activeCustomFilename) {
        await this.unloadModelInternal();
      }

      const posixPath = stripFileUriScheme(target.uri);
      const t0 = performance.now();
      this.log(
        'info',
        'LLM',
        `[NATIVE LLM] Launching custom GGUF ${filename} on 127.0.0.1:${this.port} (ctx=${this.nCtx}, threads=${this.nThreads})...`,
      );

      const started = await MiLlamaServer.startServer({
        slot: 'llm',
        modelPath: posixPath,
        port: this.port,
        ctxSize: this.nCtx,
        threads: this.nThreads,
        embeddings: false,
        supportsThinking: inferSupportsThinkingFromFilename(filename),
      });

      if (!started.ok) {
        throw new Error('MiLlamaServer.startServer returned ok=false');
      }

      this.activeModelKey = null;
      this.activeCustomFilename = filename;

      const elapsedSec = ((performance.now() - t0) / 1000).toFixed(1);
      this.log(
        'ok',
        'LLM',
        `[NATIVE LLM] Custom model ${formatCustomGgufLabel(filename)} ready on 127.0.0.1:${started.port} in ${elapsedSec}s.`,
      );
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.lastError = msg;
      this.activeCustomFilename = null;
      this.log('error', 'LLM', `[NATIVE LLM] Failed to start custom model ${filename}: ${msg}`);
      return false;
    } finally {
      this.busyCustomFilename = null;
      this.syncDiskLoadedFlags();
      this.emit();
    }
  }

  private async unloadModelInternal(): Promise<void> {
    const prevKey = this.activeModelKey;
    const prevCustom = this.activeCustomFilename;
    this.activeModelKey = null;
    this.activeCustomFilename = null;
    try {
      await MiLlamaServer.stopServer({ slot: 'llm' });
    } catch {
      // Ignore stop error if already dead
    }
    if (prevKey) {
      const st = this.models[prevKey];
      st.status = st.diskSizeBytes >= MIN_VALID_GGUF_BYTES ? 'on_disk' : 'not_downloaded';
      st.loadProgressPercent = 0;
      this.log('info', 'LLM', `[NATIVE LLM] Stopped ${st.spec.shortLabel} sidecar.`);
    } else if (prevCustom) {
      this.log('info', 'LLM', `[NATIVE LLM] Stopped custom model ${prevCustom} sidecar.`);
    }
    this.syncDiskLoadedFlags();
  }

  public async unloadModel(): Promise<void> {
    if (!this.isNative) return;
    await this.unloadModelInternal();
    this.emit();
  }

  public async deleteDiskFile(filename: string): Promise<boolean> {
    if (!this.isNative || !filename) return false;
    const matched = NATIVE_GGUF_MODELS.find(
      (m) => m.filename.toLowerCase() === filename.toLowerCase(),
    );
    if (
      (matched && this.activeModelKey === matched.id) ||
      this.activeCustomFilename === filename
    ) {
      await this.unloadModelInternal();
    }
    try {
      await Filesystem.deleteFile({
        path: `${NATIVE_MODELS_SUBDIR}/${filename}`,
        directory: Directory.Data,
      });
      if (matched) {
        const st = this.models[matched.id];
        st.status = 'not_downloaded';
        st.diskSizeBytes = 0;
        st.diskUri = null;
        st.downloadedBytes = 0;
        st.progressPercent = 0;
        st.error = null;
      }
      this.log('info', 'CACHE', `[NATIVE LLM] Deleted ${filename} from device storage.`);
      await this.scanDiskModels();
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.log('warn', 'CACHE', `[NATIVE LLM] Failed to delete ${filename}: ${msg}`);
      await this.scanDiskModels();
      return false;
    }
  }

  public async getServerLogs(): Promise<string[]> {
    if (!this.isNative) return [];
    try {
      const status = await MiLlamaServer.getStatus({ slot: 'llm' });
      return Array.isArray(status.logs) ? status.logs : [];
    } catch {
      return [];
    }
  }

  private syncDiskLoadedFlags(): void {
    this.diskFiles = this.diskFiles.map((f) => ({
      ...f,
      isLoaded: f.modelKey
        ? f.modelKey === this.activeModelKey
        : f.filename === this.activeCustomFilename,
    }));
  }

  /**
   * Executes single-pass JSON-Schema-constrained cognition over native loopback
   * `POST http://127.0.0.1:18081/v1/chat/completions` via `MiLlamaServer.httpRequest`.
   *
   * - Pauses Slot 2 Live Eyes via `miNativeSenses.setLlmBusy(true/false)` so Slot 1 gets 100% CPU cores.
   * - Uses static Yumi system prompt + `cache_prompt: true` + `max_tokens: 130` for fast KV hits.
   * - Never mixes `chat_template_kwargs` with `response_format` on Attempt 1.
   * - Logs `prompt_ms` and `tok/s` timings to Runtime Log.
   */
  public async generateCognitivePacket(
    input: CognitivePromptInput & { maxTokens?: number },
  ): Promise<NativeCognitiveGenerationResult | null> {
    if (!this.isReady()) {
      return null;
    }

    const modelKey: NativeGgufModelKey | 'custom' = this.activeModelKey ?? 'custom';
    const modelLabel = this.getActiveModelLabel() ?? 'Native GGUF';
    const badgeLabel = formatNativeModelBadgeName(modelLabel);
    const maxTokens = input.maxTokens ?? 130;

    miNativeSenses.setLlmBusy(true);
    try {
      const executeRequest = async (
        attempt: 1 | 2,
        payload: Record<string, unknown>,
      ): Promise<{
        status: number;
        body: string;
        latencyMs: number;
        error?: string;
      }> => {
        const t0 = performance.now();
        try {
          const resp = await MiLlamaServer.httpRequest({
            port: this.port,
            path: '/v1/chat/completions',
            method: 'POST',
            body: JSON.stringify(payload),
            timeoutMs: 45_000,
          });
          const latencyMs = Math.max(1, Math.round(performance.now() - t0));
          const parsedQuick = resp.status >= 200 && resp.status < 300
            ? parseChatCompletionsResponse(resp.body ?? '')
            : null;
          const timingNote = parsedQuick
            ? ` · prompt=${parsedQuick.promptMs ?? '?'}ms · ${parsedQuick.tokensPerSec ?? '?'} tok/s`
            : '';
          const bodyPreview = (resp.body ?? '').replace(/[\r\n]+/g, ' ').slice(0, 180);
          this.log(
            resp.status >= 200 && resp.status < 300 ? 'ok' : 'warn',
            'LLM',
            `[NATIVE LLM]${attempt === 2 ? ' [Retry]' : ''} HTTP ${resp.status} · ${latencyMs}ms${timingNote} · body=${bodyPreview}`,
          );
          return {
            status: resp.status,
            body: resp.body ?? '',
            latencyMs,
          };
        } catch (err) {
          const latencyMs = Math.max(1, Math.round(performance.now() - t0));
          const msg = err instanceof Error ? err.message : String(err);
          this.log(
            'warn',
            'LLM',
            `[NATIVE LLM]${attempt === 2 ? ' [Retry]' : ''} Request error · ${latencyMs}ms · ${msg}`,
          );
          return {
            status: 0,
            body: '',
            latencyMs,
            error: msg,
          };
        }
      };

      // --- Attempt 1: Strict Compact JSON Schema + KV Cache (NO chat_template_kwargs!) ---
      const messages1 = buildCognitiveMessages(input, { retryMode: false });
      const payload1 = buildChatCompletionsRequestBody(messages1, {
        maxTokens,
        cachePrompt: true,
        temperature: 0.72,
        topP: 0.9,
        minP: 0.06,
        repeatPenalty: 1.12,
        useCognitiveJsonSchema: true,
        includeChatTemplateKwargs: false,
      });

      const resp1 = await executeRequest(1, payload1);
      if (resp1.status >= 200 && resp1.status < 300) {
        const parsedResp1 = parseChatCompletionsResponse(resp1.body);
        if (parsedResp1) {
          const packet1 = parseCognitiveJsonPacket(parsedResp1.content);
          if (packet1) {
            const tokenCount =
              parsedResp1.completionTokens ?? Math.max(1, estimateTokenCount(parsedResp1.content));
            const tokensPerSec =
              parsedResp1.tokensPerSec ??
              (resp1.latencyMs > 0
                ? Number(((tokenCount / resp1.latencyMs) * 1000).toFixed(1))
                : null);
            this.lastLatencyMs = resp1.latencyMs;
            this.lastTokensPerSec = tokensPerSec;
            this.lastError = null;
            this.emit();
            return {
              packet: packet1,
              rawText: parsedResp1.content,
              compactAssistantJson: formatPacketToCompactJson(packet1),
              messages: messages1,
              tokenCount,
              latencyMs: resp1.latencyMs,
              promptMs: parsedResp1.promptMs,
              tokensPerSec,
              modelKey,
              modelLabel,
              badgeLabel,
              attemptUsed: 1,
              httpStatus: resp1.status,
            };
          }
        }
      }

      // --- Attempt 2: Automatic Fallback WITHOUT response_format (same static prompt for KV cache) ---
      this.log(
        'info',
        'LLM',
        `[NATIVE LLM] Attempt 1 (${resp1.status === 0 ? 'network/err' : `HTTP ${resp1.status}`}) did not yield a valid packet — retrying without response_format.`,
      );

      const payload2 = buildChatCompletionsRequestBody(messages1, {
        maxTokens,
        cachePrompt: true,
        temperature: 0.72,
        topP: 0.9,
        minP: 0.06,
        repeatPenalty: 1.12,
        useCognitiveJsonSchema: false,
        includeChatTemplateKwargs: false,
      });

      const resp2 = await executeRequest(2, payload2);
      const totalLatencyMs = resp1.latencyMs + resp2.latencyMs;
      if (resp2.status >= 200 && resp2.status < 300) {
        const parsedResp2 = parseChatCompletionsResponse(resp2.body);
        if (parsedResp2) {
          const packet2 =
            parseCognitiveJsonPacket(parsedResp2.content) ??
            buildPlainTextCognitivePacket(parsedResp2.content, input.mood);
          if (packet2) {
            const tokenCount =
              parsedResp2.completionTokens ?? Math.max(1, estimateTokenCount(parsedResp2.content));
            const tokensPerSec =
              parsedResp2.tokensPerSec ??
              (resp2.latencyMs > 0
                ? Number(((tokenCount / resp2.latencyMs) * 1000).toFixed(1))
                : null);
            this.lastLatencyMs = resp2.latencyMs;
            this.lastTokensPerSec = tokensPerSec;
            this.lastError = null;
            this.emit();
            return {
              packet: packet2,
              rawText: parsedResp2.content,
              compactAssistantJson: formatPacketToCompactJson(packet2),
              messages: messages1,
              tokenCount,
              latencyMs: resp2.latencyMs,
              promptMs: parsedResp2.promptMs,
              tokensPerSec,
              modelKey,
              modelLabel,
              badgeLabel,
              attemptUsed: 2,
              httpStatus: resp2.status,
            };
          }
        }
      }

      this.lastLatencyMs = totalLatencyMs;
      this.lastError =
        resp2.error ??
        (resp2.status >= 400
          ? `HTTP ${resp2.status} on retry`
          : resp1.status >= 400
            ? `HTTP ${resp1.status}`
            : 'Empty or unparseable completion from Slot 1');
      this.log(
        'warn',
        'LLM',
        `[NATIVE LLM] Both Attempt 1 and Attempt 2 failed (${this.lastError}).`,
      );
      this.emit();
      return null;
    } finally {
      miNativeSenses.setLlmBusy(false);
    }
  }

  /**
   * 1-tap diagnostic check for Settings -> Mind ("Test LLM" button):
   * sends `"Hi Mi! Do you like night or day?"` straight to `127.0.0.1:18081/v1/chat/completions`
   * and returns exact HTTP status, latency (ms), and parsed reply.
   */
  public async runDiagnosticTest(): Promise<NativeLlmDiagnosticResult> {
    if (!this.isNative) {
      const msg = 'Web Preview mode — Native Slot 1 runs inside the Android APK.';
      this.log('info', 'LLM', `[TEST LLM] ${msg}`);
      return {
        ok: false,
        httpStatus: null,
        latencyMs: 0,
        attemptUsed: null,
        modelLabel: null,
        reply: null,
        rawSnippet: null,
        error: msg,
      };
    }

    if (!this.isReady()) {
      const msg = 'Slot 1 sidecar is not loaded. Tap "Load Sidecar" on a downloaded model first.';
      this.log('warn', 'LLM', `[TEST LLM] ${msg}`);
      return {
        ok: false,
        httpStatus: null,
        latencyMs: 0,
        attemptUsed: null,
        modelLabel: null,
        reply: null,
        rawSnippet: null,
        error: msg,
      };
    }

    const modelLabel = this.getActiveModelLabel() ?? 'Native GGUF';
    this.log('info', 'LLM', `[TEST LLM] Sending diagnostic prompt to 127.0.0.1:${this.port} (${modelLabel})...`);
    const t0 = performance.now();
    const res = await this.generateCognitivePacket({
      verifiedFact: 'quiet paper courtyard',
      near: 'easel',
      mood: 'curious',
      userMessage: 'Hi Mi! Do you like night or day?',
      mode: 'chat',
      maxTokens: 130,
    });
    const elapsedMs = Math.max(1, Math.round(performance.now() - t0));

    if (res) {
      this.log(
        'ok',
        'LLM',
        `[TEST LLM] PASS · HTTP ${res.httpStatus} · ${res.latencyMs}ms (prompt=${res.promptMs ?? '?'}ms, ${res.tokensPerSec ?? '?'} tok/s, attempt ${res.attemptUsed}) · reply="${res.packet.reply}"`,
      );
      return {
        ok: true,
        httpStatus: res.httpStatus,
        latencyMs: res.latencyMs,
        attemptUsed: res.attemptUsed,
        modelLabel: res.badgeLabel,
        reply: res.packet.reply,
        rawSnippet: res.rawText.slice(0, 160),
        error: null,
      };
    }

    const errMsg = this.lastError ?? 'Slot 1 failed both Attempt 1 and Attempt 2 (check Runtime Log).';
    this.log('warn', 'LLM', `[TEST LLM] FAIL · ${elapsedMs}ms · ${errMsg}`);
    return {
      ok: false,
      httpStatus: null,
      latencyMs: elapsedMs,
      attemptUsed: 2,
      modelLabel: formatNativeModelBadgeName(modelLabel),
      reply: null,
      rawSnippet: null,
      error: errMsg,
    };
  }

  /**
   * Short private inner reflection generation for Deep Inner Reflection when Native LLM is loaded.
   */
  public async generateShortReflection(
    systemPrompt: string,
    userPrompt: string,
    maxTokens = 48,
  ): Promise<{ text: string; model: string } | null> {
    if (!this.isReady()) return null;
    const modelLabel = this.getActiveModelLabel() ?? 'Native GGUF';
    const payload = buildChatCompletionsRequestBody(
      [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: userPrompt },
      ],
      {
        maxTokens,
        cachePrompt: true,
        temperature: 0.55,
        useCognitiveJsonSchema: false,
        includeChatTemplateKwargs: false,
      },
    );
    miNativeSenses.setLlmBusy(true);
    try {
      const resp = await MiLlamaServer.httpRequest({
        port: this.port,
        path: '/v1/chat/completions',
        method: 'POST',
        body: JSON.stringify(payload),
        timeoutMs: 25_000,
      });
      if (resp.status < 200 || resp.status >= 300) return null;
      const parsed = parseChatCompletionsResponse(resp.body);
      if (!parsed?.content) return null;
      return { text: parsed.content.replace(/^["']|["']$/g, '').trim(), model: modelLabel };
    } catch {
      return null;
    } finally {
      miNativeSenses.setLlmBusy(false);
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
