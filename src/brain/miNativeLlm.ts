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
import {
  buildCognitiveMessages,
  buildPlainTextCognitivePacket,
  formatPacketToCompactJson,
  parseCognitiveJsonPacket,
  type CognitivePacket,
  type CognitivePromptInput,
} from './cognitiveJsonSchema';
import {
  DEFAULT_DOWNLOAD_MAX_RETRIES,
  formatBytesHuman,
  lookupPartialDownload,
  normalizePartialDownloadsMap,
  type ActiveDownloadProgressState,
  type PartialDownloadEntry,
} from './downloadResumeUtils';
import {
  buildChatCompletionsRequestBody,
  classifyGgufFilename,
  LLAMA_LLM_PORT,
  MiLlamaServer,
  parseChatCompletionsResponse,
  type DownloadProgressEvent,
} from './miLlamaServerBridge';
import {
  buildLiteRtChatPrompts,
  buildLiteRtPromptFromMessages,
  checkAssistantReplyRepetition,
  detectStiffOrRoboticReply,
  formatLiteRtLlmLabel,
  formatSlot1AcceleratorBadge,
  isLiteRtLlmFilename,
  isQualcommNpuLiteRtFilename,
  isRepetitiveAssistantReply,
  LITERT_LLM_CATALOG,
  LITERT_MI_SYSTEM_PROMPT,
  MiLiteRtLlm,
  normalizeLiteRtLlmBackend,
  normalizeSlot1ActiveBackend,
  normalizeSlot1EngineMode,
  parseLiteRtLlmReply,
  PRIMARY_LITERT_LLM_ENTRY,
  resolveLiteRtDownloadAuthToken,
  stripLiteRtThoughtAndNoise,
  stripLiteRtThoughtPreserveLines,
  type LiteRtLlmCatalogEntry,
  type LiteRtLlmOneShotOptions,
  type LiteRtLlmOneShotResult,
  type LiteRtLlmPreferredBackend,
  type LiteRtLlmTestResult,
  type Slot1ActiveBackend,
  type Slot1EngineMode,
} from './miLiteRtLlmBridge';
import { miNativeSenses } from './miNativeSenses';
import { miPromptConfig } from './miPromptConfig';
import { miLastTurnInspector } from './miLastTurnInspector';
import { miGameStateEngine } from './miGameStateEngine';
import { miBondStore } from './miEpisodicDistiller';
import { estimateTokenCount, type VoiceChatMessage } from './voicePromptAndParser';

export {
  buildLiteRtChatPrompts,
  buildLiteRtPromptFromMessages,
  checkAssistantReplyRepetition,
  detectStiffOrRoboticReply,
  formatLiteRtLlmLabel,
  formatSlot1AcceleratorBadge,
  isLiteRtLlmFilename,
  isQualcommNpuLiteRtFilename,
  isRepetitiveAssistantReply,
  LITERT_LLM_CATALOG,
  LITERT_MI_SYSTEM_PROMPT,
  normalizeLiteRtLlmBackend,
  normalizeSlot1ActiveBackend,
  normalizeSlot1EngineMode,
  parseLiteRtLlmReply,
  PRIMARY_LITERT_LLM_ENTRY,
  resolveLiteRtDownloadAuthToken,
  stripLiteRtThoughtAndNoise,
  stripLiteRtThoughtPreserveLines,
  type LiteRtLlmCatalogEntry,
  type LiteRtLlmOneShotOptions,
  type LiteRtLlmOneShotResult,
  type LiteRtLlmPreferredBackend,
  type LiteRtLlmTestResult,
  type Slot1ActiveBackend,
  type Slot1EngineMode,
};

export interface NativeLlmOneShotResult {
  ok: boolean;
  skipped: boolean;
  reason?: string;
  text: string;
  latencyMs: number;
  backend: Slot1ActiveBackend | null;
  activeBackend?: string | null;
  engine: Slot1EngineMode | null;
  modelLabel: string | null;
}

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

export interface NativeDiskLiteRtLlmFile {
  filename: string;
  catalogId: string | null;
  isOfficialCatalog: boolean;
  isQualcommNpu: boolean;
  displayName: string;
  sizeBytes: number;
  uri: string;
  isLoaded: boolean;
}

export interface NativeLlmSnapshot {
  isNativePlatform: boolean;
  platform: string;
  port: number;
  slot1EngineMode: Slot1EngineMode;
  activeEngine: Slot1EngineMode | null;
  activeBackend: Slot1ActiveBackend | null;
  activeBackendDisplay: string | null;
  activeSlot1Badge: string | null;
  liteRtPreferredBackend: LiteRtLlmPreferredBackend;
  npuLibsFound: boolean | null;
  hfToken: string;
  models: Record<NativeGgufModelKey, NativeGgufModelState>;
  diskFiles: NativeDiskGgufFile[];
  customDiskFiles: NativeDiskGgufFile[];
  liteRtDiskFiles: NativeDiskLiteRtLlmFile[];
  liteRtCatalogOnDisk: boolean;
  liteRtDownloadingFilename: string | null;
  liteRtDownloadedBytes: number;
  liteRtTotalBytes: number;
  liteRtDownloadPercent: number;
  partialDownloads: Record<string, PartialDownloadEntry>;
  activeDownload: ActiveDownloadProgressState | null;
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
  modelKey: NativeGgufModelKey | 'custom' | 'litertlm';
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
  rawText?: string | null;
  activeBackend?: string | null;
  npuLibsFound?: boolean | null;
  error: string | null;
}

/**
 * Formats a compact model badge name for Quiet Log (e.g., `LFM3-1.7B`, `LFM2.5-1.2B`, `Gemma 3 1B LiteRT`).
 */
export function formatNativeModelBadgeName(modelLabel: string | null | undefined): string {
  const clean = (modelLabel ?? '')
    .replace(/\s*·\s*(?:LiteRT-LM|llama\.cpp)[\s\S]*$/i, '')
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
const MIN_VALID_CUSTOM_LITERT_BYTES = 10 * 1024 * 1024;
const SLOT1_ENGINE_MODE_STORAGE_KEY = 'mi_slot1_engine_mode_v1';
const SLOT1_LITERT_BACKEND_STORAGE_KEY = 'mi_slot1_litert_backend_v1';
const SLOT1_HF_TOKEN_STORAGE_KEY = 'mi_slot1_hf_token_v1';

function readLocalPref(key: string): string | null {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return null;
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeLocalPref(key: string, value: string): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    if (value) {
      window.localStorage.setItem(key, value);
    } else {
      window.localStorage.removeItem(key);
    }
  } catch {
    // Ignore private-mode storage errors
  }
}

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

  private slot1EngineMode: Slot1EngineMode = 'llamacpp';
  private activeEngine: Slot1EngineMode | null = null;
  private activeBackend: Slot1ActiveBackend | null = null;
  private activeBackendDisplay: string | null = null;
  private npuLibsFound: boolean | null = null;
  private liteRtPreferredBackend: LiteRtLlmPreferredBackend = 'gpu';
  private userPickedLiteRtBackend = false;
  private hfToken = '';

  private models: Record<NativeGgufModelKey, NativeGgufModelState>;
  private diskFiles: NativeDiskGgufFile[] = [];
  private liteRtDiskFiles: NativeDiskLiteRtLlmFile[] = [];
  private liteRtDownloadingFilename: string | null = null;
  private liteRtDownloadedBytes = 0;
  private liteRtTotalBytes = 0;
  private liteRtDownloadPercent = 0;
  private partialDownloads: Record<string, PartialDownloadEntry> = {};
  private activeDownload: ActiveDownloadProgressState | null = null;

  private activeModelKey: NativeGgufModelKey | null = null;
  private activeCustomFilename: string | null = null;
  private busyModelKey: NativeGgufModelKey | null = null;
  private busyCustomFilename: string | null = null;
  private chatInProgress = false;
  private oneShotInProgress = false;
  private liteRtChatTurnCount = 0;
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
    this.slot1EngineMode = normalizeSlot1EngineMode(readLocalPref(SLOT1_ENGINE_MODE_STORAGE_KEY));
    const savedLiteRtBackend = readLocalPref(SLOT1_LITERT_BACKEND_STORAGE_KEY);
    this.userPickedLiteRtBackend = Boolean(savedLiteRtBackend);
    this.liteRtPreferredBackend = normalizeLiteRtLlmBackend(savedLiteRtBackend);
    this.hfToken = readLocalPref(SLOT1_HF_TOKEN_STORAGE_KEY) ?? '';

    const map = {} as Record<NativeGgufModelKey, NativeGgufModelState>;
    for (const spec of NATIVE_GGUF_MODELS) {
      map[spec.id] = createInitialModelState(spec);
    }
    this.models = map;

    if (this.isNative) {
      this.installLifecycleHooks();
      void this.refreshPartialDownloads();
    }
  }

  public setSlot1EngineMode(mode: Slot1EngineMode): void {
    const normalized = normalizeSlot1EngineMode(mode);
    if (this.slot1EngineMode === normalized) return;
    this.slot1EngineMode = normalized;
    writeLocalPref(SLOT1_ENGINE_MODE_STORAGE_KEY, normalized);
    this.emit();
  }

  public setLiteRtPreferredBackend(backend: LiteRtLlmPreferredBackend): void {
    const normalized = normalizeLiteRtLlmBackend(backend);
    this.userPickedLiteRtBackend = true;
    if (this.liteRtPreferredBackend === normalized) return;
    this.liteRtPreferredBackend = normalized;
    writeLocalPref(SLOT1_LITERT_BACKEND_STORAGE_KEY, normalized);
    this.emit();
  }

  public setHfToken(token: string): void {
    const clean = token.trim();
    if (this.hfToken === clean) return;
    this.hfToken = clean;
    writeLocalPref(SLOT1_HF_TOKEN_STORAGE_KEY, clean);
    this.emit();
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
    const liteRtCopy = this.liteRtDiskFiles.map((f) => ({ ...f }));
    const liteRtCatalogOnDisk = liteRtCopy.some((f) => f.isOfficialCatalog);
    const totalDiskBytes =
      diskCopy.reduce((acc, f) => acc + f.sizeBytes, 0) +
      liteRtCopy.reduce((acc, f) => acc + f.sizeBytes, 0);

    const activeSlot1Badge = formatSlot1AcceleratorBadge({
      activeEngine: this.activeEngine,
      activeBackend: this.activeBackend,
      latencyMs: this.lastLatencyMs,
    });

    const baseModelLabel = this.activeModelKey
      ? this.models[this.activeModelKey].spec.shortLabel
      : this.activeCustomFilename
        ? this.activeEngine === 'litertlm'
          ? formatLiteRtLlmLabel(this.activeCustomFilename)
          : `${formatCustomGgufLabel(this.activeCustomFilename)} Native`
        : null;

    const activeModelLabel =
      baseModelLabel && activeSlot1Badge
        ? `${baseModelLabel} · ${activeSlot1Badge}`
        : baseModelLabel;

    this.snapshotCache = {
      isNativePlatform: this.isNative,
      platform: this.platformName,
      port: this.port,
      slot1EngineMode: this.slot1EngineMode,
      activeEngine: this.activeEngine,
      activeBackend: this.activeBackend,
      activeBackendDisplay: this.activeBackendDisplay,
      activeSlot1Badge,
      liteRtPreferredBackend: this.liteRtPreferredBackend,
      npuLibsFound: this.npuLibsFound,
      hfToken: this.hfToken,
      models: modelsCopy,
      diskFiles: diskCopy,
      customDiskFiles,
      liteRtDiskFiles: liteRtCopy,
      liteRtCatalogOnDisk,
      liteRtDownloadingFilename: this.liteRtDownloadingFilename,
      liteRtDownloadedBytes: this.liteRtDownloadedBytes,
      liteRtTotalBytes: this.liteRtTotalBytes,
      liteRtDownloadPercent: this.liteRtDownloadPercent,
      partialDownloads: { ...this.partialDownloads },
      activeDownload: this.activeDownload ? { ...this.activeDownload } : null,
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
    return (
      this.busyModelKey !== null ||
      this.busyCustomFilename !== null ||
      this.liteRtDownloadingFilename !== null
    );
  }

  public isChatInProgress(): boolean {
    return this.chatInProgress;
  }

  public isOneShotInProgress(): boolean {
    return this.oneShotInProgress;
  }

  public getActiveBackendLabel(): string {
    if (!this.isReady()) return 'Local';
    if (this.activeEngine === 'litertlm') {
      if (this.activeBackend === 'NPU') return 'NPU';
      if (this.activeBackend === 'GPU') return 'GPU';
      if (this.activeBackend === 'CPU') return 'CPU';
      return this.activeBackendDisplay || 'LiteRT';
    }
    return 'CPU';
  }

  public getActiveModelLabel(): string | null {
    if (this.activeModelKey) return this.models[this.activeModelKey].spec.shortLabel;
    if (this.activeCustomFilename) {
      return this.activeEngine === 'litertlm'
        ? formatLiteRtLlmLabel(this.activeCustomFilename)
        : `${formatCustomGgufLabel(this.activeCustomFilename)} Native`;
    }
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
   * Scans `Directory.Data/models/` for BOTH Brain LLM `.gguf` files (catalog & custom,
   * excluding EmbeddingGemma 2 / mmproj senses files) AND `.litertlm` LLM files
   * (catalog Gemma 3 1B GPU & any custom `.litertlm` LLM, excluding `embeddinggemma*`).
   */
  public async scanDiskModels(): Promise<NativeDiskGgufFile[]> {
    if (!this.isNative) {
      this.diskFiles = [];
      this.liteRtDiskFiles = [];
      this.scannedAt = Date.now();
      this.emit();
      return [];
    }

    await this.ensureModelsDirectory();

    const found: NativeDiskGgufFile[] = [];
    const foundLiteRt: NativeDiskLiteRtLlmFile[] = [];
    const byLowerName = new Map<string, NativeDiskGgufFile>();

    try {
      const listing = await Filesystem.readdir({
        path: NATIVE_MODELS_SUBDIR,
        directory: Directory.Data,
      });

      for (const entry of listing.files) {
        const name = typeof entry === 'string' ? entry : entry.name;
        if (!name) continue;
        const lower = name.toLowerCase();

        if (lower.endsWith('.gguf')) {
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
            NATIVE_GGUF_MODELS.find((m) => m.filename.toLowerCase() === lower) ?? null;
          const isCustom = matchedSpec === null;
          const record: NativeDiskGgufFile = {
            filename: name,
            modelKey: matchedSpec?.id ?? null,
            isCustom,
            displayName: matchedSpec?.displayName ?? formatCustomGgufLabel(name),
            sizeBytes,
            uri,
            isLoaded:
              this.activeEngine === 'llamacpp' &&
              (matchedSpec
                ? this.activeModelKey === matchedSpec.id
                : this.activeCustomFilename === name),
          };
          found.push(record);
          byLowerName.set(lower, record);
        } else if (isLiteRtLlmFilename(name)) {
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

          const catalogMatch =
            LITERT_LLM_CATALOG.find((c) => c.filename.toLowerCase() === lower) ?? null;
          const minFloor = catalogMatch ? catalogMatch.minBytes : MIN_VALID_CUSTOM_LITERT_BYTES;
          if (sizeBytes < minFloor) continue;

          foundLiteRt.push({
            filename: name,
            catalogId: catalogMatch?.id ?? null,
            isOfficialCatalog: catalogMatch !== null,
            isQualcommNpu: isQualcommNpuLiteRtFilename(name),
            displayName: catalogMatch?.displayName ?? formatLiteRtLlmLabel(name),
            sizeBytes,
            uri,
            isLoaded:
              this.activeEngine === 'litertlm' &&
              this.activeCustomFilename?.toLowerCase() === lower,
          });
        }
      }
    } catch (err) {
      this.log(
        'warn',
        'CACHE',
        `Native model scan skipped: ${err instanceof Error ? err.message : String(err)}`,
      );
    }

    found.sort((a, b) => b.sizeBytes - a.sizeBytes);
    foundLiteRt.sort((a, b) => {
      if (a.isOfficialCatalog !== b.isOfficialCatalog) {
        return a.isOfficialCatalog ? -1 : 1;
      }
      return b.sizeBytes - a.sizeBytes;
    });
    this.diskFiles = found;
    this.liteRtDiskFiles = foundLiteRt;
    this.scannedAt = Date.now();

    // Auto-suggest Snapdragon Hexagon NPU when a Qualcomm SM8750 .litertlm bundle is present
    // and the user has not explicitly locked a different backend preference yet.
    if (
      !this.userPickedLiteRtBackend &&
      this.liteRtPreferredBackend !== 'npu' &&
      foundLiteRt.some((f) => f.isQualcommNpu)
    ) {
      this.liteRtPreferredBackend = 'npu';
    }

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
        st.status =
          this.activeEngine === 'llamacpp' && this.activeModelKey === spec.id ? 'ready' : 'on_disk';
      } else {
        st.diskSizeBytes = disk?.sizeBytes ?? 0;
        st.diskUri = disk?.uri ?? null;
        if (!(this.activeEngine === 'llamacpp' && this.activeModelKey === spec.id)) {
          st.status = 'not_downloaded';
          st.downloadedBytes = 0;
          st.progressPercent = 0;
        }
      }
    }

    await this.refreshPartialDownloadsInternal();
    this.emit();
    return found;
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
      // Keep previous partial map on transient bridge read error
    }
    return this.partialDownloads;
  }

  /**
   * Scans `filesDir/models/` for any saved `*.part` files so Resume controls persist across app restarts.
   */
  public async refreshPartialDownloads(): Promise<Record<string, PartialDownloadEntry>> {
    const map = await this.refreshPartialDownloadsInternal();
    this.emit();
    return map;
  }

  /**
   * Pauses an active Slot 1 download cleanly while preserving every downloaded byte in `<filename>.part`.
   */
  public async pauseDownload(filename: string): Promise<boolean> {
    if (!this.isNative || !filename) return false;
    try {
      const res = await MiLlamaServer.pauseDownload({ filename });
      this.log(
        'info',
        'LLM',
        `[NATIVE LLM] Pausing ${filename} (${formatBytesHuman(res.partialBytes)} saved)...`,
      );
      return Boolean(res.paused);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.log('warn', 'LLM', `[NATIVE LLM] Pause request failed for ${filename}: ${msg}`);
      return false;
    }
  }

  /**
   * Explicitly deletes a saved `<filename>.part` file after user confirmation.
   */
  public async deletePartialDownload(filename: string): Promise<boolean> {
    if (!this.isNative || !filename) return false;
    try {
      const res = await MiLlamaServer.deletePartialDownload({ filename });
      const matched = NATIVE_GGUF_MODELS.find(
        (m) => m.filename.toLowerCase() === filename.toLowerCase(),
      );
      if (matched) {
        const st = this.models[matched.id];
        if (st.status !== 'ready' && st.status !== 'on_disk') {
          st.status = 'not_downloaded';
          st.downloadedBytes = 0;
          st.progressPercent = 0;
          st.error = null;
        }
      }
      await this.refreshPartialDownloads();
      this.log('info', 'CACHE', `[NATIVE LLM] Discarded partial download for ${filename}.`);
      return Boolean(res.deleted);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.log('warn', 'CACHE', `[NATIVE LLM] Failed to discard partial ${filename}: ${msg}`);
      await this.refreshPartialDownloads();
      return false;
    }
  }

  /**
   * Streams or resumes a `.gguf` directly to device storage using native `MiLlamaServer.downloadModel`
   * with 64-bit HTTP Range resume, auto-retry on network drops, and Pause/Resume support.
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
    const existingPartial = lookupPartialDownload(this.partialDownloads, spec.filename);
    const startBytes = existingPartial?.partialBytes ?? 0;
    const initialTotal = Math.max(startBytes, spec.approxSizeMb * 1024 * 1024);
    const initialPercent =
      initialTotal > 0 ? Math.min(99, Math.round((startBytes / initialTotal) * 100)) : 0;

    this.busyModelKey = modelKey;
    st.status = 'downloading';
    st.error = null;
    st.downloadedBytes = startBytes;
    st.totalBytes = initialTotal;
    st.progressPercent = initialPercent;
    this.activeDownload = {
      filename: spec.filename,
      downloadedBytes: startBytes,
      totalBytes: initialTotal,
      speedBytesPerSec: 0,
      percent: initialPercent,
      status: 'downloading',
      attempt: 1,
      maxAttempts: DEFAULT_DOWNLOAD_MAX_RETRIES,
    };
    this.lastError = null;
    this.emit();

    this.log(
      'info',
      'LLM',
      startBytes > 0
        ? `[NATIVE LLM] Resuming ${spec.displayName} from ${formatBytesHuman(startBytes)} saved...`
        : `[NATIVE LLM] Downloading ${spec.displayName} (~${spec.approxSizeMb} MB) with Range resume...`,
    );

    let progressHandle: PluginListenerHandle | null = null;
    let lastEmitAt = 0;

    try {
      await this.ensureModelsDirectory();

      progressHandle = await MiLlamaServer.addListener(
        'downloadProgress',
        (ev: DownloadProgressEvent) => {
          const evFile = ev.filename || ev.fileName || '';
          if (evFile.toLowerCase() !== spec.filename.toLowerCase()) return;
          const now = Date.now();
          const down = Math.max(0, Number(ev.downloadedBytes) || 0);
          const total = Math.max(down, Number(ev.totalBytes) || st.totalBytes);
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

          st.downloadedBytes = down;
          st.totalBytes = total;
          st.progressPercent = pct;
          this.activeDownload = {
            filename: spec.filename,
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
        url,
        filename: spec.filename,
        minBytes: spec.minBytes,
        authToken: this.hfToken || undefined,
      });

      if (res.paused) {
        const saved = Math.max(0, Number(res.partialBytes) || st.downloadedBytes);
        st.status = 'not_downloaded';
        st.downloadedBytes = saved;
        st.error = null;
        this.lastError = null;
        this.log(
          'info',
          'LLM',
          `[NATIVE LLM] Paused ${spec.displayName} (${formatBytesHuman(saved)} saved on disk — tap Resume anytime).`,
        );
        return false;
      }

      if (!res.ok) {
        throw new Error('MiLlamaServer.downloadModel returned ok=false');
      }

      const finalSize = Math.max(0, Number(res.sizeBytes) || 0);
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
      this.log('error', 'LLM', `[NATIVE LLM] Download interrupted for ${spec.displayName}: ${msg}`);
      return false;
    } finally {
      if (progressHandle) {
        try {
          await progressHandle.remove();
        } catch {
          // ignore
        }
      }
      this.activeDownload = null;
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

      if (this.activeModelKey || this.activeCustomFilename || this.activeEngine) {
        await this.unloadModelInternal();
      } else {
        try {
          await MiLiteRtLlm.unloadModel();
        } catch {
          // ignore if LiteRT-LM was not active
        }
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

      this.activeEngine = 'llamacpp';
      this.activeBackend = 'CPU';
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
      this.activeEngine = null;
      this.activeBackend = null;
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
    if (this.activeEngine === 'llamacpp' && this.activeCustomFilename === filename && !this.activeModelKey) {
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

      if (this.activeModelKey || this.activeCustomFilename || this.activeEngine) {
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

      this.activeEngine = 'llamacpp';
      this.activeBackend = 'CPU';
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
      this.activeEngine = null;
      this.activeBackend = null;
      this.log('error', 'LLM', `[NATIVE LLM] Failed to start custom model ${filename}: ${msg}`);
      return false;
    } finally {
      this.busyCustomFilename = null;
      this.syncDiskLoadedFlags();
      this.emit();
    }
  }

  /**
   * Selects a Slot 1 LiteRT-LM catalog model and automatically switches the execution
   * backend to `NPU (Snapdragon)` when the model targets Qualcomm SM8750 Hexagon NPU.
   */
  public selectLiteRtCatalogModel(entry: Pick<LiteRtLlmCatalogEntry, 'filename' | 'preferredBackend'>): void {
    if (entry.preferredBackend === 'npu' || isQualcommNpuLiteRtFilename(entry.filename)) {
      this.setLiteRtPreferredBackend('npu');
    }
  }

  /**
   * Streams a `.litertlm` Slot 1 LLM bundle (e.g. Gemma 4 E2B SM8750 NPU or Gemma 3 1B GPU/CPU)
   * to `filesDir/models/` using native `MiLlamaServer.downloadModel` with host-scoped Bearer auth
   * (only for gated repos; never sent for open Apache 2.0 repos or forwarded across CDN redirects)
   * and atomic `.part` + `minBytes` verification.
   */
  public async downloadLiteRtModel(
    entry: LiteRtLlmCatalogEntry = PRIMARY_LITERT_LLM_ENTRY,
    explicitAuthToken?: string,
  ): Promise<boolean> {
    if (entry.preferredBackend === 'npu' || isQualcommNpuLiteRtFilename(entry.filename)) {
      this.setLiteRtPreferredBackend('npu');
    }
    if (!this.isNative) {
      this.log('warn', 'LLM', 'LiteRT-LM downloads are only available inside the Android APK.');
      return false;
    }
    if (this.isBusy()) {
      this.log('warn', 'LLM', 'Another native model operation is already in progress.');
      return false;
    }

    const tokenToUse = resolveLiteRtDownloadAuthToken(entry, this.hfToken, explicitAuthToken);
    const existingPartial = lookupPartialDownload(this.partialDownloads, entry.filename);
    const startBytes = existingPartial?.partialBytes ?? 0;
    const initialTotal = Math.max(startBytes, entry.approxSizeMb * 1024 * 1024);
    const initialPercent =
      initialTotal > 0 ? Math.min(99, Math.round((startBytes / initialTotal) * 100)) : 0;

    this.liteRtDownloadingFilename = entry.filename;
    this.liteRtDownloadedBytes = startBytes;
    this.liteRtTotalBytes = initialTotal;
    this.liteRtDownloadPercent = initialPercent;
    this.activeDownload = {
      filename: entry.filename,
      downloadedBytes: startBytes,
      totalBytes: initialTotal,
      speedBytesPerSec: 0,
      percent: initialPercent,
      status: 'downloading',
      attempt: 1,
      maxAttempts: DEFAULT_DOWNLOAD_MAX_RETRIES,
    };
    this.lastError = null;
    this.emit();

    this.log(
      'info',
      'LLM',
      startBytes > 0
        ? `[LITERT-LM] Resuming ${entry.displayName} from ${formatBytesHuman(startBytes)} saved...`
        : `[LITERT-LM] Downloading ${entry.displayName} (${tokenToUse ? 'with HF token' : 'no token'})...`,
    );

    let progressHandle: PluginListenerHandle | null = null;
    let lastEmitAt = 0;

    try {
      progressHandle = await MiLlamaServer.addListener(
        'downloadProgress',
        (ev: DownloadProgressEvent) => {
          const evFile = ev.filename || ev.fileName || '';
          if (evFile.toLowerCase() !== entry.filename.toLowerCase()) return;
          const now = Date.now();
          const down = Math.max(0, Number(ev.downloadedBytes) || 0);
          const total = Math.max(down, Number(ev.totalBytes) || this.liteRtTotalBytes);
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

          this.liteRtDownloadedBytes = down;
          this.liteRtTotalBytes = total;
          this.liteRtDownloadPercent = pct;
          this.activeDownload = {
            filename: entry.filename,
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
        url: entry.url,
        filename: entry.filename,
        minBytes: entry.minBytes,
        authToken: tokenToUse || undefined,
      });

      if (res.paused) {
        const saved = Math.max(0, Number(res.partialBytes) || this.liteRtDownloadedBytes);
        this.lastError = null;
        this.log(
          'info',
          'LLM',
          `[LITERT-LM] Paused ${entry.filename} (${formatBytesHuman(saved)} saved — tap Resume anytime).`,
        );
        return false;
      }

      if (!res.ok) {
        throw new Error('MiLlamaServer.downloadModel returned ok=false');
      }

      this.liteRtDownloadedBytes = res.sizeBytes;
      this.liteRtTotalBytes = res.sizeBytes;
      this.liteRtDownloadPercent = 100;
      this.lastError = null;
      if (entry.preferredBackend === 'npu' || isQualcommNpuLiteRtFilename(entry.filename)) {
        this.setLiteRtPreferredBackend('npu');
      }
      this.log(
        'ok',
        'LLM',
        `[LITERT-LM] Verified & saved ${entry.filename} (${formatGgufSize(res.sizeBytes)}) to device disk.`,
      );
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.lastError = msg;
      this.log('error', 'LLM', `[LITERT-LM] Download interrupted for ${entry.filename}: ${msg}`);
      return false;
    } finally {
      if (progressHandle) {
        try {
          await progressHandle.remove();
        } catch {
          // ignore
        }
      }
      this.activeDownload = null;
      this.liteRtDownloadingFilename = null;
      await this.scanDiskModels();
      this.emit();
    }
  }

  /**
   * Loads ANY `.litertlm` Brain LLM on Slot 1 via pure-Java `MiLiteRtLlmPlugin` (`NPU` / `GPU` / `Auto` / `CPU`).
   * Automatically stops `llama-server` Slot 1 (`18081`) first so RAM is never doubled.
   */
  public async loadLiteRtModel(
    filename: string = PRIMARY_LITERT_LLM_ENTRY.filename,
    preferredBackend?: LiteRtLlmPreferredBackend,
  ): Promise<boolean> {
    if (!preferredBackend && isQualcommNpuLiteRtFilename(filename)) {
      this.setLiteRtPreferredBackend('npu');
    }
    if (!this.isNative) {
      this.log('warn', 'LLM', 'LiteRT-LM Slot 1 is only available inside the Android APK.');
      return false;
    }
    if (this.isBusy()) {
      this.log('warn', 'LLM', 'Another native model operation is already in progress.');
      return false;
    }

    const backendPref = preferredBackend
      ? normalizeLiteRtLlmBackend(preferredBackend)
      : isQualcommNpuLiteRtFilename(filename)
        ? 'npu'
        : this.liteRtPreferredBackend;

    const alreadyMatchesBackend =
      backendPref === 'auto' ||
      (this.activeBackend !== null && this.activeBackend.toLowerCase() === backendPref);
    if (
      this.activeEngine === 'litertlm' &&
      this.activeCustomFilename?.toLowerCase() === filename.toLowerCase() &&
      alreadyMatchesBackend
    ) {
      return true;
    }

    this.busyCustomFilename = filename;
    this.lastError = null;
    this.emit();

    try {
      await this.scanDiskModels();
      const target = this.liteRtDiskFiles.find(
        (f) => f.filename.toLowerCase() === filename.toLowerCase(),
      );
      if (!target) {
        throw new Error(
          `LiteRT-LM file ${filename} not found on disk. Download it or import via Settings → Files.`,
        );
      }

      // Mutual exclusion: always unload previous llama-server Slot 1 or previous LiteRT-LM first
      if (this.activeModelKey || this.activeCustomFilename || this.activeEngine) {
        await this.unloadModelInternal();
      } else {
        try {
          await MiLlamaServer.stopServer({ slot: 'llm' });
        } catch {
          // ignore if llama-server was not running
        }
      }

      const posixPath = stripFileUriScheme(target.uri);
      this.log(
        'info',
        'LLM',
        `[LITERT-LM] Initializing ${target.filename} (preferredBackend=${backendPref.toUpperCase()})...`,
      );

      const loadedRes = await MiLiteRtLlm.loadModel({
        modelPath: posixPath,
        preferredBackend: backendPref,
      });

      if (!loadedRes.ok) {
        throw new Error('MiLiteRtLlm.loadModel returned ok=false');
      }

      const resolvedBackend =
        normalizeSlot1ActiveBackend(loadedRes.backend ?? loadedRes.activeBackend) ?? 'GPU';
      const backendDisplay = loadedRes.activeBackend || resolvedBackend;
      this.activeEngine = 'litertlm';
      this.activeBackend = resolvedBackend;
      this.activeBackendDisplay = backendDisplay;
      this.npuLibsFound =
        typeof loadedRes.npuLibsFound === 'boolean' ? loadedRes.npuLibsFound : this.npuLibsFound;
      this.activeModelKey = null;
      this.activeCustomFilename = target.filename;
      this.lastLatencyMs = 0;
      this.lastTokensPerSec = null;
      this.lastError = null;

      this.log(
        'ok',
        'LLM',
        `[LITERT-LM] ${formatLiteRtLlmLabel(target.filename)} ready on ${backendDisplay} in ${(loadedRes.loadMs / 1000).toFixed(1)}s.`,
      );
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.lastError = msg;
      this.activeEngine = null;
      this.activeBackend = null;
      this.activeBackendDisplay = null;
      this.activeCustomFilename = null;
      this.log('error', 'LLM', `[LITERT-LM] Failed to load ${filename}: ${msg}`);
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
    const prevEngine = this.activeEngine;
    this.activeModelKey = null;
    this.activeCustomFilename = null;
    this.activeEngine = null;
    this.activeBackend = null;
    this.activeBackendDisplay = null;
    try {
      await MiLlamaServer.stopServer({ slot: 'llm' });
    } catch {
      // Ignore stop error if already dead
    }
    try {
      await MiLiteRtLlm.unloadModel();
    } catch {
      // Ignore if LiteRT-LM plugin wasn't active
    }
    if (prevKey) {
      const st = this.models[prevKey];
      st.status = st.diskSizeBytes >= MIN_VALID_GGUF_BYTES ? 'on_disk' : 'not_downloaded';
      st.loadProgressPercent = 0;
      this.log('info', 'LLM', `[NATIVE LLM] Stopped ${st.spec.shortLabel} sidecar.`);
    } else if (prevCustom) {
      this.log(
        'info',
        'LLM',
        prevEngine === 'litertlm'
          ? `[LITERT-LM] Unloaded ${prevCustom}.`
          : `[NATIVE LLM] Stopped custom model ${prevCustom} sidecar.`,
      );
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
      this.activeCustomFilename?.toLowerCase() === filename.toLowerCase()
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
    if (this.activeEngine === 'litertlm') {
      try {
        const status = await MiLiteRtLlm.getStatus();
        return [
          `[LiteRT-LM] loaded=${status.loaded} backend=${status.backend ?? 'none'} model=${status.modelName ?? 'none'}${status.lastError ? ` error=${status.lastError}` : ''}`,
        ];
      } catch {
        return [];
      }
    }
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
      isLoaded:
        this.activeEngine === 'llamacpp' &&
        (f.modelKey
          ? f.modelKey === this.activeModelKey
          : f.filename === this.activeCustomFilename),
    }));
    this.liteRtDiskFiles = this.liteRtDiskFiles.map((f) => ({
      ...f,
      isLoaded:
        this.activeEngine === 'litertlm' &&
        this.activeCustomFilename?.toLowerCase() === f.filename.toLowerCase(),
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

    const promptCfg = miPromptConfig.getConfig();
    const { sampling } = promptCfg;

    if (this.activeEngine === 'litertlm') {
      const modelLabel = this.getActiveModelLabel() ?? 'LiteRT-LM';
      const badgeLabel = formatNativeModelBadgeName(modelLabel);
      let trimmedHistoryTurns = 0;
      const guardsCaptured: string[] = [];
      const captureTrace = (msg: string) => {
        this.log('info', 'LLM', msg);
        const trimM = msg.match(/trimmedBudget=(\d+)/);
        if (trimM) trimmedHistoryTurns = Number(trimM[1]) || 0;
        const guardM = msg.match(/guards=\[([^\]]+)\]/);
        if (guardM && guardM[1] && guardM[1] !== 'none') {
          guardsCaptured.push(...guardM[1].split(',').map((s) => s.trim()).filter(Boolean));
        }
      };
      const { systemPrompt, userPrompt } = buildLiteRtChatPrompts(
        input,
        undefined,
        captureTrace,
      );
      const messages1: VoiceChatMessage[] = [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: userPrompt },
      ];
      const maxTokens = Math.max(
        32,
        Math.min(320, Math.round(input.maxTokens ?? sampling.maxTokens)),
      );

      this.log(
        'info',
        'LLM',
        `[LITERT-LM REQ] model=${modelLabel} backend=${this.activeBackendDisplay || this.activeBackend || '?'} preset=${promptCfg.activePresetId} mode=${input.mode ?? 'chat'} mood=${input.mood} temp=${sampling.temperature} topP=${sampling.topP} topK=${sampling.topK} seed=${sampling.seed} maxTok=${maxTokens} sysLen=${systemPrompt.length}ch userLen=${userPrompt.length}ch (~${estimateTokenCount(systemPrompt + userPrompt)} tok)`,
      );

      this.chatInProgress = true;
      miNativeSenses.setLlmBusy(true);
      try {
        const t0 = performance.now();
        // Stateless one-shot chat turn: reuses the already-loaded NPU/GPU Engine via a fresh
        // temporary Conversation with ZERO reload and ZERO stale [LIVE SCENE] or malformed-turn
        // KV-cache accumulation. If a background one-shot is finishing, politely retry briefly.
        const oneShotReq = {
          prompt: userPrompt,
          systemPrompt,
          temperature: sampling.temperature,
          topP: sampling.topP,
          topK: sampling.topK,
          seed: sampling.seed,
          maxTokens,
        };
        let genRes = await MiLiteRtLlm.generateOneShot(oneShotReq);
        let busyRetries = 0;
        while (genRes.skipped && genRes.reason === 'busy' && busyRetries < 8) {
          busyRetries += 1;
          this.log('warn', 'LLM', `[LITERT-LM BUSY] retry #${busyRetries}/8 after 180ms (reason=${genRes.reason})`);
          await new Promise((resolve) => setTimeout(resolve, 180));
          genRes = await MiLiteRtLlm.generateOneShot(oneShotReq);
        }

        let latencyMs = Math.max(1, Math.round(genRes.latencyMs || performance.now() - t0));
        let rawText = String(genRes.text ?? genRes.rawText ?? '').trim();
        let attemptUsed: 1 | 2 = 1;
        const resolvedBackend =
          normalizeSlot1ActiveBackend(genRes.backend ?? genRes.activeBackend) ??
          this.activeBackend ??
          'GPU';
        this.activeBackend = resolvedBackend;
        if (genRes.activeBackend) {
          this.activeBackendDisplay = genRes.activeBackend;
        }
        if (typeof genRes.npuLibsFound === 'boolean') {
          this.npuLibsFound = genRes.npuLibsFound;
        }

        this.log(
          genRes.skipped ? 'warn' : 'info',
          'LLM',
          `[LITERT-LM RES] backend=${genRes.activeBackend ?? resolvedBackend} npuLibs=${String(genRes.npuLibsFound ?? this.npuLibsFound)} skipped=${Boolean(genRes.skipped)} reason=${genRes.reason ?? 'none'} busyRetries=${busyRetries} latency=${latencyMs}ms rawLen=${rawText.length}ch`,
        );

        if (genRes.skipped) {
          this.lastLatencyMs = latencyMs;
          this.lastError = `LiteRT-LM one-shot skipped (${genRes.reason || 'busy'}).`;
          this.log('warn', 'LLM', `[LITERT-LM] ${this.lastError} (${latencyMs}ms)`);
          this.emit();
          return null;
        }

        let packet = parseLiteRtLlmReply(
          rawText,
          input.mood,
          input.userMessage,
          captureTrace,
        );
        if (!packet) {
          this.liteRtChatTurnCount = 0;
          this.lastLatencyMs = latencyMs;
          this.lastError = genRes.reason
            ? `LiteRT-LM returned empty output (${genRes.reason}).`
            : 'LiteRT-LM returned an empty response.';
          this.log('warn', 'LLM', `[LITERT-LM] ${this.lastError} (${latencyMs}ms) · raw="${rawText.slice(0, 240)}"`);
          this.emit();
          return null;
        }

        let lastAntiEchoSim = 0;
        // Anti-echo & voice quality retry for stateless 2B NPU one-shot (LiteRT-LM does not expose repeatPenalty):
        // If the reply echoes a recent turn OR slips into stiff/robotic AI phrasing, regenerate once cleanly.
        if (input.mode !== 'inspect') {
          const repCheck = checkAssistantReplyRepetition(packet.reply, input.recentExchanges);
          const stiffCheck = detectStiffOrRoboticReply(packet.reply);
          lastAntiEchoSim = repCheck.similarity;
          this.log(
            repCheck.repetitive ? 'warn' : 'info',
            'LLM',
            `[ANTI-ECHO CHECK] repetitive=${repCheck.repetitive} reason=${repCheck.reason} sim=${repCheck.similarity.toFixed(3)} prev="${(repCheck.matchedPrev ?? '').slice(0, 90)}"`,
          );
          if (stiffCheck.stiff) {
            this.log(
              'warn',
              'LLM',
              `[VOICE GUARD CHECK] stiff=true phrase="${stiffCheck.matchedPhrase}" reply="${packet.reply.slice(0, 90)}"`,
            );
          }
          if (repCheck.repetitive || stiffCheck.stiff) {
            const retryReason = stiffCheck.stiff
              ? `stiff(${stiffCheck.matchedPhrase})`
              : `echo(${repCheck.reason})`;
            const retryTemp = Math.min(1.15, Number((sampling.temperature + 0.22).toFixed(2)));
            const retryTopK = Math.max(56, sampling.topK);
            this.log(
              'info',
              'LLM',
              `[VOICE GUARD RETRY] reason=${retryReason} regenerating with temp=${retryTemp} topK=${retryTopK} seed=-1`,
            );
            const retryHint = stiffCheck.stiff
              ? `Speak casually and naturally like Mi — never use robotic or stiff phrasing like "${stiffCheck.matchedPhrase}". Respond directly to the user in 1-2 breezy lowercase sentences.`
              : `Do NOT repeat phrases or sentences from your recent replies. Answer the user's latest message directly in fresh, natural words with an expression that fits your current mood.`;
            const retryT0 = performance.now();
            const retryRes = await MiLiteRtLlm.generateOneShot({
              ...oneShotReq,
              prompt: `${userPrompt}\n\n[FRESH REPLY]\n${retryHint}`,
              temperature: retryTemp,
              topK: retryTopK,
              seed: -1,
            });
            if (retryRes.skipped) {
              this.log(
                'warn',
                'LLM',
                `[VOICE GUARD RETRY SKIPPED] reason=${retryRes.reason ?? 'busy'}`,
              );
            } else {
              const retryMs = Math.max(1, Math.round(retryRes.latencyMs || performance.now() - retryT0));
              const retryRaw = String(retryRes.text ?? retryRes.rawText ?? '').trim();
              this.log(
                'info',
                'LLM',
                `[VOICE GUARD RETRY RAW] (+${retryMs}ms, ${retryRaw.length}ch): ${retryRaw}`,
              );
              const retryPacket = parseLiteRtLlmReply(
                retryRaw,
                input.mood,
                input.userMessage,
                (msg) => this.log('info', 'LLM', `[RETRY] ${msg}`),
              );
              if (
                retryPacket &&
                retryPacket.reply.trim().length > 0 &&
                retryPacket.reply.trim().toLowerCase() !== packet.reply.trim().toLowerCase()
              ) {
                const retryRep = checkAssistantReplyRepetition(retryPacket.reply, input.recentExchanges);
                const retryStiff = detectStiffOrRoboticReply(retryPacket.reply);
                const improvedVoice = !retryStiff.stiff || stiffCheck.stiff;
                if (improvedVoice) {
                  packet = retryPacket;
                  rawText = retryRaw;
                  latencyMs += retryMs;
                  attemptUsed = 2;
                  this.log(
                    'ok',
                    'LLM',
                    `[VOICE GUARD RETRY ADOPTED] (+${retryMs}ms) reason=${retryReason} newSim=${retryRep.similarity.toFixed(3)} newRepetitive=${retryRep.repetitive} newStiff=${retryStiff.stiff} reply="${retryPacket.reply}"`,
                  );
                } else {
                  this.log(
                    'warn',
                    'LLM',
                    `[VOICE GUARD RETRY DISCARDED] retry introduced stiff phrase "${retryStiff.matchedPhrase}" — keeping attempt 1`,
                  );
                }
              } else {
                this.log(
                  'warn',
                  'LLM',
                  `[VOICE GUARD RETRY DISCARDED] identical or empty after parse — keeping attempt 1`,
                );
              }
            }
          }
        }

        this.liteRtChatTurnCount += 1;
        const tokenCount = Math.max(1, estimateTokenCount(rawText));
        const tokensPerSec =
          latencyMs > 0 ? Number(((tokenCount / latencyMs) * 1000).toFixed(1)) : null;

        this.lastLatencyMs = latencyMs;
        this.lastTokensPerSec = tokensPerSec;
        this.lastError = null;
        this.log(
          'ok',
          'LLM',
          `[LITERT-LM] ${this.activeBackendDisplay || resolvedBackend} · one-shot · attempt=${attemptUsed} · ${latencyMs}ms · ~${tokensPerSec ?? '?'} tok/s · expr=${packet.directiveExpr ?? 'null'} · act=${packet.directiveIntent ?? packet.action} · mood=${packet.mood} · reply="${packet.reply}"`,
        );
        miLastTurnInspector.recordTurn({
          userText: input.userMessage ?? '',
          engine: modelLabel,
          backend: this.activeBackendDisplay || resolvedBackend,
          presetId: promptCfg.activePresetId,
          latencyMs,
          tokensPerSec,
          promptTokensEst: estimateTokenCount(systemPrompt + userPrompt),
          trimmedHistoryTurns,
          activeGameLine: miGameStateEngine.formatForLiveScene(),
          bondLine: miBondStore.formatForPrompt(),
          liveSceneText: input.sensoryPacket ?? '',
          recalledMemories: input.recalled ? input.recalled.split(' / ').filter(Boolean) : [],
          rawOutput: rawText,
          parsedExpr: packet.directiveExpr ?? null,
          parsedAction: packet.directiveIntent ?? packet.action,
          guardsFired: Array.from(new Set(guardsCaptured)),
          antiEchoSim: lastAntiEchoSim,
          retryAdopted: attemptUsed === 2,
          finalReply: packet.reply,
        });
        this.emit();

        return {
          packet,
          rawText,
          compactAssistantJson: formatPacketToCompactJson(packet),
          messages: messages1,
          tokenCount,
          latencyMs,
          promptMs: null,
          tokensPerSec,
          modelKey: 'litertlm',
          modelLabel,
          badgeLabel,
          attemptUsed,
          httpStatus: 200,
        };
      } catch (err) {
        this.liteRtChatTurnCount = 0;
        const msg = err instanceof Error ? err.message : String(err);
        this.lastError = msg;
        this.log('warn', 'LLM', `[LITERT-LM] Generation error: ${msg}`);
        this.emit();
        return null;
      } finally {
        this.chatInProgress = false;
        miNativeSenses.setLlmBusy(false);
      }
    }

    const modelKey: NativeGgufModelKey | 'custom' = this.activeModelKey ?? 'custom';
    const modelLabel = this.getActiveModelLabel() ?? 'Native GGUF';
    const badgeLabel = formatNativeModelBadgeName(modelLabel);
    const maxTokens = Math.max(32, Math.min(320, Math.round(input.maxTokens ?? sampling.maxTokens)));

    this.chatInProgress = true;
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
          const bodyPreview = (resp.body ?? '').replace(/[\r\n]+/g, ' ').slice(0, 900);
          this.log(
            resp.status >= 200 && resp.status < 300 ? 'ok' : 'warn',
            'LLM',
            `[NATIVE LLM]${attempt === 2 ? ' [Retry]' : ''} HTTP ${resp.status} · ${latencyMs}ms${timingNote} · reqTemp=${String(payload.temperature ?? '?')} topK=${String(payload.top_k ?? '?')} topP=${String(payload.top_p ?? '?')} minP=${String(payload.min_p ?? '?')} rep=${String(payload.repeat_penalty ?? '?')} · body=${bodyPreview}`,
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
        temperature: sampling.temperature,
        topP: sampling.topP,
        topK: sampling.topK,
        minP: sampling.minP,
        repeatPenalty: sampling.repeatPenalty,
        seed: sampling.seed,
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
        temperature: sampling.temperature,
        topP: sampling.topP,
        topK: sampling.topK,
        minP: sampling.minP,
        repeatPenalty: sampling.repeatPenalty,
        seed: sampling.seed,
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
      this.chatInProgress = false;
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
    if (this.activeEngine === 'litertlm') {
      this.log('info', 'LLM', `[TEST LLM] Running native LiteRT-LM testLlm (${modelLabel})...`);
      miNativeSenses.setLlmBusy(true);
      try {
        const testRes = await MiLiteRtLlm.testLlm({
          prompt: 'Hi Mi! Do you like night or day?',
          systemPrompt: LITERT_MI_SYSTEM_PROMPT,
        });
        const resolvedBackend =
          normalizeSlot1ActiveBackend(testRes.backend ?? testRes.activeBackend) ??
          this.activeBackend;
        if (resolvedBackend) this.activeBackend = resolvedBackend;
        if (testRes.activeBackend) this.activeBackendDisplay = testRes.activeBackend;
        this.npuLibsFound = Boolean(testRes.npuLibsFound);
        this.lastLatencyMs = Math.max(0, Math.round(testRes.latencyMs || 0));

        const parsed = parseLiteRtLlmReply(testRes.rawText ?? '', 'curious');
        const cleanedReply = parsed?.reply ?? stripLiteRtThoughtAndNoise(testRes.rawText ?? '');
        const ok = Boolean(testRes.ok) && cleanedReply.length > 0;
        const activeBackendLabel =
          testRes.activeBackend || this.activeBackendDisplay || resolvedBackend || 'LiteRT-LM';

        if (ok) {
          this.lastError = null;
          this.log(
            'ok',
            'LLM',
            `[TEST LLM] PASS · LiteRT-LM (${activeBackendLabel}) · ${this.lastLatencyMs}ms · npuLibs=${testRes.npuLibsFound} · reply="${cleanedReply}"`,
          );
        } else {
          const errMsg = testRes.error || 'LiteRT-LM returned an empty reply.';
          this.lastError = errMsg;
          this.log(
            'warn',
            'LLM',
            `[TEST LLM] FAIL · LiteRT-LM (${activeBackendLabel}) · ${this.lastLatencyMs}ms · npuLibs=${testRes.npuLibsFound} · ${errMsg}`,
          );
        }
        this.emit();
        return {
          ok,
          httpStatus: null,
          latencyMs: this.lastLatencyMs,
          attemptUsed: 1,
          modelLabel: formatNativeModelBadgeName(modelLabel),
          reply: cleanedReply || null,
          rawSnippet: (testRes.rawText ?? '').slice(0, 160) || null,
          rawText: testRes.rawText ?? null,
          activeBackend: activeBackendLabel,
          npuLibsFound: Boolean(testRes.npuLibsFound),
          error: ok ? null : testRes.error || 'LiteRT-LM returned an empty reply.',
        };
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.lastError = msg;
        this.log('warn', 'LLM', `[TEST LLM] LiteRT-LM testLlm error: ${msg}`);
        this.emit();
        return {
          ok: false,
          httpStatus: null,
          latencyMs: 0,
          attemptUsed: 1,
          modelLabel: formatNativeModelBadgeName(modelLabel),
          reply: null,
          rawSnippet: null,
          rawText: null,
          activeBackend: this.activeBackendDisplay ?? this.activeBackend,
          npuLibsFound: this.npuLibsFound,
          error: msg,
        };
      } finally {
        miNativeSenses.setLlmBusy(false);
      }
    }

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
   * Executes a stateless background one-shot LLM call for Reflection, Mailbox Letters,
   * or Autonomous Idle Decisions WITHOUT polluting the persistent user-chat KV-cache.
   *
   * Chat always wins: if user chat or model loading is active, immediately returns
   * `{ ok: false, skipped: true, reason: 'busy', text: '' }`.
   */
  public async runNativeLlmOneShot(
    options: LiteRtLlmOneShotOptions,
  ): Promise<NativeLlmOneShotResult> {
    const modelLabel = this.getActiveModelLabel();
    if (!this.isReady()) {
      return {
        ok: false,
        skipped: true,
        reason: 'not_ready',
        text: '',
        latencyMs: 0,
        backend: null,
        activeBackend: null,
        engine: null,
        modelLabel: null,
      };
    }

    if (this.chatInProgress || this.oneShotInProgress || this.isBusy()) {
      return {
        ok: false,
        skipped: true,
        reason: 'busy',
        text: '',
        latencyMs: 0,
        backend: this.activeBackend,
        activeBackend: this.activeBackendDisplay,
        engine: this.activeEngine,
        modelLabel,
      };
    }

    const cleanPrompt = String(options.prompt ?? '').trim();
    if (!cleanPrompt) {
      return {
        ok: false,
        skipped: true,
        reason: 'empty_prompt',
        text: '',
        latencyMs: 0,
        backend: this.activeBackend,
        activeBackend: this.activeBackendDisplay,
        engine: this.activeEngine,
        modelLabel,
      };
    }

    const temperature =
      typeof options.temperature === 'number' && Number.isFinite(options.temperature)
        ? Math.max(0.05, Math.min(1.5, options.temperature))
        : 0.65;
    const maxTokens =
      typeof options.maxTokens === 'number' && Number.isFinite(options.maxTokens)
        ? Math.max(24, Math.min(320, Math.round(options.maxTokens)))
        : 128;

    this.oneShotInProgress = true;
    miNativeSenses.setLlmBusy(true);
    try {
      if (this.activeEngine === 'litertlm') {
        this.log(
          'info',
          'LLM',
          `[BG ONE-SHOT REQ] engine=litertlm temp=${temperature} maxTok=${maxTokens} sysLen=${(options.systemPrompt ?? '').length}ch prompt="${cleanPrompt.slice(0, 260)}${cleanPrompt.length > 260 ? '…' : ''}"`,
        );
        const t0 = performance.now();
        const res = await MiLiteRtLlm.generateOneShot({
          systemPrompt: options.systemPrompt ?? '',
          prompt: cleanPrompt,
          temperature,
          maxTokens,
        });
        const latencyMs = Math.max(1, Math.round(res.latencyMs || performance.now() - t0));
        const resolvedBackend =
          normalizeSlot1ActiveBackend(res.backend ?? res.activeBackend) ??
          this.activeBackend ??
          'GPU';
        if (resolvedBackend) this.activeBackend = resolvedBackend;
        if (res.activeBackend) this.activeBackendDisplay = res.activeBackend;
        if (res.skipped) {
          this.log('warn', 'LLM', `[BG ONE-SHOT SKIP] reason=${res.reason ?? 'busy'} latency=${latencyMs}ms`);
          return {
            ok: false,
            skipped: true,
            reason: res.reason ?? 'busy',
            text: '',
            latencyMs,
            backend: resolvedBackend,
            activeBackend: res.activeBackend ?? this.activeBackendDisplay,
            engine: 'litertlm',
            modelLabel,
          };
        }
        const cleaned = stripLiteRtThoughtPreserveLines(String(res.text ?? res.rawText ?? '')).trim();
        this.log(
          res.ok && cleaned.length > 0 ? 'info' : 'warn',
          'LLM',
          `[BG ONE-SHOT RES] ok=${Boolean(res.ok)} backend=${res.activeBackend ?? resolvedBackend} latency=${latencyMs}ms reason=${res.reason ?? 'none'} out="${cleaned.slice(0, 320)}"`,
        );
        return {
          ok: Boolean(res.ok && cleaned.length > 0),
          skipped: false,
          reason: res.ok && cleaned.length > 0 ? undefined : res.reason ?? 'empty_output',
          text: cleaned,
          latencyMs,
          backend: resolvedBackend,
          activeBackend: res.activeBackend ?? this.activeBackendDisplay,
          engine: 'litertlm',
          modelLabel,
        };
      }

      // Graceful llama.cpp fallback (`cache_prompt: false`, plain text, zero JSON-schema overhead)
      const messages: VoiceChatMessage[] = [];
      if (options.systemPrompt && options.systemPrompt.trim()) {
        messages.push({ role: 'system', content: options.systemPrompt.trim() });
      }
      messages.push({ role: 'user', content: cleanPrompt });

      const payload = buildChatCompletionsRequestBody(messages, {
        maxTokens,
        cachePrompt: false,
        temperature,
        useCognitiveJsonSchema: false,
        includeChatTemplateKwargs: false,
      });
      const t0 = performance.now();
      const resp = await MiLlamaServer.httpRequest({
        port: this.port,
        path: '/v1/chat/completions',
        method: 'POST',
        body: JSON.stringify(payload),
        timeoutMs: 25_000,
      });
      const latencyMs = Math.max(1, Math.round(performance.now() - t0));
      if (resp.status < 200 || resp.status >= 300) {
        return {
          ok: false,
          skipped: false,
          reason: `http_${resp.status}`,
          text: '',
          latencyMs,
          backend: 'CPU',
          activeBackend: 'CPU',
          engine: 'llamacpp',
          modelLabel,
        };
      }
      const parsed = parseChatCompletionsResponse(resp.body);
      const cleaned = stripLiteRtThoughtPreserveLines(parsed?.content ?? '').trim();
      return {
        ok: cleaned.length > 0,
        skipped: false,
        reason: cleaned.length > 0 ? undefined : 'empty_output',
        text: cleaned,
        latencyMs,
        backend: 'CPU',
        activeBackend: 'CPU',
        engine: 'llamacpp',
        modelLabel,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.log('warn', 'LLM', `[ONE-SHOT] Background inference error: ${msg}`);
      return {
        ok: false,
        skipped: false,
        reason: msg,
        text: '',
        latencyMs: 0,
        backend: this.activeBackend,
        activeBackend: this.activeBackendDisplay,
        engine: this.activeEngine,
        modelLabel,
      };
    } finally {
      this.oneShotInProgress = false;
      miNativeSenses.setLlmBusy(false);
    }
  }

  /**
   * Short private inner reflection generation for Deep Inner Reflection when Native LLM is loaded.
   * Uses `runNativeLlmOneShot` so the persistent user-chat KV-cache is never reset or polluted.
   */
  public async generateShortReflection(
    systemPrompt: string,
    userPrompt: string,
    maxTokens = 64,
  ): Promise<{ text: string; model: string } | null> {
    const res = await this.runNativeLlmOneShot({
      systemPrompt,
      prompt: userPrompt,
      temperature: 0.62,
      maxTokens,
    });
    if (!res.ok || !res.text) return null;
    const cleaned = res.text.replace(/^["']|["']$/g, '').trim();
    if (!cleaned) return null;
    return { text: cleaned, model: res.modelLabel ?? 'Native LLM' };
  }
}

export const miNativeLlm = new MiNativeLlmManager();

export function runNativeLlmOneShot(
  options: LiteRtLlmOneShotOptions,
): Promise<NativeLlmOneShotResult> {
  return miNativeLlm.runNativeLlmOneShot(options);
}

export function useNativeLlmSnapshot(): NativeLlmSnapshot {
  return useSyncExternalStore(
    (cb) => miNativeLlm.subscribe(cb),
    () => miNativeLlm.getSnapshot(),
    () => miNativeLlm.getSnapshot(),
  );
}
