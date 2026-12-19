/**
 * Native Capacitor Bridge for Google AI Edge LiteRT-LM EmbeddingEngine (`miLiteRtSensesBridge.ts`)
 * ------------------------------------------------------------------------------------------------
 * TypeScript bridge to `MiLiteRtSensesPlugin.java` (`com.google.ai.edge.litertlm.EmbeddingEngine`),
 * plus pure, unit-tested helpers for:
 *   - `.litertlm` / `.gguf` native model filename validation & classification
 *   - Generic vs Qualcomm SM8750 NPU bundle backend guards
 *   - Exact EmbeddingGemma 2 text prefixes (and raw byte helpers for images/audio)
 *   - Live Slot 2 accelerator badge formatting (`LiteRT · NPU · 12ms`, `llama.cpp · CPU · 45ms`)
 */

import { registerPlugin } from '@capacitor/core';
import { l2NormalizeStrict, UNIFIED_EMBED_DIM } from './unifiedSensesUtils';

export type Slot2EngineMode = 'litert' | 'llamacpp';
export type LiteRtPreferredBackend = 'auto' | 'npu' | 'gpu' | 'cpu';
export type Slot2ActiveBackend = 'NPU' | 'GPU' | 'CPU';

export const SLOT2_MIN_VALID_BUNDLE_BYTES = 50_000_000;
export const SLOT2_MAX_INPUT_LENGTH = 512;
export const SLOT2_STAGE_READY = 'stage_6_ready';
export const GENERIC_NPU_REFUSAL_ERROR =
  'Generic 485 MB bundle runs on CPU/GPU only; use CPU or import the SM8750 NPU bundle.';

export interface LiteRtLoadModelOptions {
  modelPath: string;
  preferredBackend?: LiteRtPreferredBackend;
  multimodalTowers?: boolean;
}

export interface LiteRtLoadModelResult {
  ok: boolean;
  error?: string | null;
  backend?: Slot2ActiveBackend | null;
  dim?: number;
  loadMs?: number;
  modelName?: string | null;
  multimodalTowers?: boolean;
  maxInputLength?: number;
  cacheDir?: string | null;
}

export interface LiteRtEmbedResult {
  ok?: boolean;
  error?: string | null;
  embedding?: number[];
  dim?: number;
  latencyMs?: number;
  backend?: Slot2ActiveBackend | null;
}

export interface LiteRtStatusResult {
  ok?: boolean;
  error?: string | null;
  loaded: boolean;
  backend: Slot2ActiveBackend | null;
  modelName: string | null;
  multimodalTowers?: boolean;
  lastError: string | null;
}

export interface LiteRtExitInfo {
  reason: number;
  reasonName?: string | null;
  status: number;
  description?: string | null;
  timestamp?: number;
  trace?: string | null;
}

export interface LiteRtLastCrashInfoResult {
  ok?: boolean;
  error?: string | null;
  stage: string;
  modelName?: string | null;
  fileBytes?: number;
  backend?: string | null;
  multimodalTowers?: boolean;
  detail?: string | null;
  timestamp?: number;
  crashedBeforeReady?: boolean;
  exitInfo?: LiteRtExitInfo | null;
  exitInfoError?: string | null;
}

export interface MiLiteRtSensesPlugin {
  loadModel(options: LiteRtLoadModelOptions): Promise<LiteRtLoadModelResult>;
  unloadModel(): Promise<{ ok: boolean; error?: string | null }>;
  unload?(): Promise<{ ok: boolean; error?: string | null }>;
  embedText(options: {
    text: string;
    purpose?: 'query' | 'document' | 'memory' | 'raw';
  }): Promise<LiteRtEmbedResult>;
  embedImage(options: { base64Jpeg: string }): Promise<LiteRtEmbedResult>;
  embedAudio(options: { base64Audio: string }): Promise<LiteRtEmbedResult>;
  getStatus(): Promise<LiteRtStatusResult>;
  getLastCrashInfo(): Promise<LiteRtLastCrashInfoResult>;
}

export const MiLiteRtSenses = registerPlugin<MiLiteRtSensesPlugin>('MiLiteRtSenses');

export interface LiteRtSensesCatalogEntry {
  readonly id: string;
  readonly displayName: string;
  readonly shortLabel: string;
  readonly url: string;
  readonly filename: string;
  readonly minValidBytes: number;
  readonly approxSizeMb: number;
}

/**
 * Official ungated EmbeddingGemma 2 Text+Vision 440M `.litertlm` catalog entry
 * hosted by Google AI Edge (`litert-community`).
 */
export const LITERT_SENSES_CATALOG: LiteRtSensesCatalogEntry = {
  id: 'embeddinggemma-2-text-vision-440m-litertlm',
  displayName: 'EmbeddingGemma 2 Text+Vision 440M (LiteRT Hardware · 388 MB · Recommended)',
  shortLabel: 'EmbeddingGemma 2 440M · LiteRT',
  url: 'https://huggingface.co/litert-community/embeddinggemma-2-text-vision-440m-litert-lm/resolve/main/embeddinggemma-2-text-vision-440m.litertlm',
  filename: 'embeddinggemma-2-text-vision-440m.litertlm',
  minValidBytes: 360_000_000,
  approxSizeMb: 388,
};

/**
 * Pure helper: returns true if a filename is a safe, supported `.litertlm` bundle
 * (accepts official catalog, `embeddinggemma-2-740m.litertlm`, & Qualcomm-compiled
 * `*_sm8750*.litertlm` / `*_Qualcomm_*.litertlm` bundles; rejects path traversal).
 */
export function isLiteRtModelFilename(filename: string): boolean {
  const trimmed = filename.trim();
  if (!trimmed || trimmed.includes('..') || trimmed.includes('/') || trimmed.includes('\\')) {
    return false;
  }
  return trimmed.toLowerCase().endsWith('.litertlm');
}

/**
 * Pure helper: returns true only when a `.litertlm` bundle is explicitly compiled for
 * Qualcomm Hexagon NPU (filename contains `sm8750` or `qualcomm`).
 */
export function isQualcommNpuSensesFilename(filename: string): boolean {
  const trimmed = filename.trim().toLowerCase();
  if (!trimmed.endsWith('.litertlm')) return false;
  return trimmed.includes('sm8750') || trimmed.includes('qualcomm');
}

export interface Slot2BackendGuardResult {
  ok: boolean;
  effectiveBackend: LiteRtPreferredBackend;
  error: string | null;
}

/**
 * Pure helper: guards Slot 2 backend selection before calling native `EmbeddingEngine`.
 * - Generic bundles (e.g. `embeddinggemma-2-740m.litertlm`):
 *   - Refuse explicit `npu` with `GENERIC_NPU_REFUSAL_ERROR`.
 *   - Default `auto` / `cpu` safely to `cpu` (only allow `gpu` when explicitly selected).
 * - Qualcomm SM8750 NPU bundles (`sm8750` / `qualcomm` in filename):
 *   - Permit `npu`, `auto`, `gpu`, or `cpu`.
 */
export function validateSlot2BackendForFile(
  filename: string,
  preferredBackend: LiteRtPreferredBackend,
): Slot2BackendGuardResult {
  const normalizedPref = normalizeLiteRtPreferredBackend(preferredBackend);
  const isQualcommBundle = isQualcommNpuSensesFilename(filename);

  if (!isQualcommBundle) {
    if (normalizedPref === 'npu') {
      return {
        ok: false,
        effectiveBackend: 'cpu',
        error: GENERIC_NPU_REFUSAL_ERROR,
      };
    }
    return {
      ok: true,
      effectiveBackend: normalizedPref === 'gpu' ? 'gpu' : 'cpu',
      error: null,
    };
  }

  return {
    ok: true,
    effectiveBackend: normalizedPref,
    error: null,
  };
}

/**
 * Pure helper: applies exact EmbeddingGemma 2 task prefixes for Slot 2 text inputs
 * while staying idempotent if already prefixed (`task:` / `title:`).
 * Never used for raw image or audio bytes.
 */
export function formatSlot2TextInput(
  text: string,
  mode: 'query' | 'memory' = 'query',
): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (!clean) return '';
  const lower = clean.toLowerCase();
  if (lower.startsWith('task:') || lower.startsWith('title:')) {
    return clean;
  }
  if (mode === 'memory') {
    return `title: none | text: ${clean}`;
  }
  return `task: search result | query: ${clean}`;
}

/**
 * Pure helper: returns true if a filename is a safe native model file (`.gguf` OR `.litertlm`).
 */
export function isSupportedNativeModelFilename(filename: string): boolean {
  const trimmed = filename.trim();
  if (!trimmed || trimmed.includes('..') || trimmed.includes('/') || trimmed.includes('\\')) {
    return false;
  }
  const lower = trimmed.toLowerCase();
  return lower.endsWith('.gguf') || lower.endsWith('.litertlm');
}

export function normalizeSlot2EngineMode(raw: string | null | undefined): Slot2EngineMode {
  return raw === 'llamacpp' ? 'llamacpp' : 'litert';
}

export function normalizeLiteRtPreferredBackend(
  raw: string | null | undefined,
): LiteRtPreferredBackend {
  switch ((raw || '').trim().toLowerCase()) {
    case 'npu':
      return 'npu';
    case 'gpu':
      return 'gpu';
    case 'cpu':
      return 'cpu';
    case 'auto':
    default:
      return 'auto';
  }
}

export function normalizeActiveBackend(
  raw: string | null | undefined,
): Slot2ActiveBackend | null {
  switch ((raw || '').trim().toUpperCase()) {
    case 'NPU':
      return 'NPU';
    case 'GPU':
      return 'GPU';
    case 'CPU':
      return 'CPU';
    default:
      return null;
  }
}

/**
 * Pure helper: strips any `data:image/jpeg;base64,` or `data:audio/wav;base64,` prefix
 * so `MiLiteRtSenses.embedImage` / `embedAudio` receives clean raw base64 bytes.
 */
export function extractBase64FromDataUrl(dataUrlOrBase64: string): string {
  const trimmed = dataUrlOrBase64.trim();
  if (!trimmed.startsWith('data:')) return trimmed;
  const commaIdx = trimmed.indexOf(',');
  return commaIdx >= 0 ? trimmed.slice(commaIdx + 1) : trimmed;
}

/**
 * Pure helper: validates & L2-normalizes a float array returned by `MiLiteRtSenses`.
 */
export function parseLiteRtEmbeddingVector(
  raw: ReadonlyArray<number> | null | undefined,
  targetDim = UNIFIED_EMBED_DIM,
): Float32Array | null {
  if (!Array.isArray(raw) || raw.length === 0) return null;
  return l2NormalizeStrict(raw, targetDim);
}

/**
 * Pure helper: formats the live Slot 2 hardware accelerator badge shown across
 * Settings -> Engines, MiBrainObservatory -> Engines, and Runtime Log:
 *   e.g. `LiteRT · NPU · 12ms`, `LiteRT · GPU · 18ms`, or `llama.cpp · CPU · 45ms`.
 */
export function formatSlot2AcceleratorBadge(params: {
  activeEngine: Slot2EngineMode | null;
  activeBackend: Slot2ActiveBackend | null;
  latencyMs?: number | null;
}): string | null {
  if (!params.activeEngine) return null;
  const engineLabel = params.activeEngine === 'litert' ? 'LiteRT' : 'llama.cpp';
  const backendLabel =
    params.activeBackend ?? (params.activeEngine === 'llamacpp' ? 'CPU' : 'CPU');
  const ms =
    typeof params.latencyMs === 'number' && Number.isFinite(params.latencyMs) && params.latencyMs > 0
      ? Math.round(params.latencyMs)
      : null;
  return ms !== null
    ? `${engineLabel} · ${backendLabel} · ${ms}ms`
    : `${engineLabel} · ${backendLabel}`;
}

/**
 * Pure helper: resolves a friendly label for any `.litertlm` filename on disk
 * (including generic `embeddinggemma-2-740m.litertlm` and Qualcomm-compiled SM8750 NPU bundles).
 */
export function formatLiteRtModelDisplayName(filename: string): string {
  const lower = filename.toLowerCase();
  if (lower === LITERT_SENSES_CATALOG.filename.toLowerCase()) {
    return LITERT_SENSES_CATALOG.shortLabel;
  }
  if (lower === 'embeddinggemma-2-740m.litertlm') {
    return 'EmbeddingGemma 2 740M (Generic CPU/GPU)';
  }
  if (lower.includes('qualcomm') || lower.includes('sm8750')) {
    return `${filename.replace(/\.litertlm$/i, '')} (Qualcomm NPU)`;
  }
  return filename.replace(/\.litertlm$/i, '');
}

/**
 * Pure helper: returns true when the last Slot 2 native load died or failed before
 * reaching `stage_6_ready`, so Settings -> Engines displays the compact diagnostic box.
 */
export function shouldShowSlot2CrashDiagnostic(
  info: LiteRtLastCrashInfoResult | null | undefined,
): boolean {
  if (!info) return false;
  const stage = (info.stage || '').trim();
  if (!stage) return false;
  return stage !== SLOT2_STAGE_READY;
}

/**
 * Pure helper: formats a concise one-line summary of the last Slot 2 load diagnostic.
 */
export function formatSlot2DiagnosticSummary(info: LiteRtLastCrashInfoResult): string {
  const parts: string[] = [`stage=${info.stage || 'unknown'}`];
  if (info.modelName) parts.push(info.modelName);
  if (typeof info.fileBytes === 'number' && info.fileBytes > 0) {
    parts.push(`${Math.round(info.fileBytes / (1024 * 1024))} MB`);
  }
  if (info.backend) parts.push(info.backend);
  parts.push(info.multimodalTowers ? 'Text+Vision+Audio' : 'Text-Only');
  return parts.join(' · ');
}
