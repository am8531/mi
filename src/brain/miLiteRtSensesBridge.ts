/**
 * Native Capacitor Bridge for Google AI Edge LiteRT UniversalEmbedder (`miLiteRtSensesBridge.ts`)
 * -----------------------------------------------------------------------------------------------
 * TypeScript bridge to `MiLiteRtSensesPlugin.java` (`com.google.mediapipe:tasks-retrieval`),
 * plus pure, unit-tested helpers for:
 *   - `.litertlm` / `.gguf` native model filename validation & classification
 *   - Hardware backend normalization (`auto` -> `NPU -> GPU -> CPU`)
 *   - Live Slot 2 accelerator badge formatting (`LiteRT · NPU · 12ms`, `llama.cpp · CPU · 45ms`)
 *   - Raw base64 JPEG payload extraction & strict L2 vector normalization
 */

import { registerPlugin } from '@capacitor/core';
import { l2NormalizeStrict, UNIFIED_EMBED_DIM } from './unifiedSensesUtils';

export type Slot2EngineMode = 'litert' | 'llamacpp';
export type LiteRtPreferredBackend = 'auto' | 'npu' | 'gpu' | 'cpu';
export type Slot2ActiveBackend = 'NPU' | 'GPU' | 'CPU';

export interface LiteRtLoadModelOptions {
  modelPath: string;
  preferredBackend?: LiteRtPreferredBackend;
}

export interface LiteRtLoadModelResult {
  ok: boolean;
  backend: Slot2ActiveBackend;
  dim: number;
  loadMs: number;
}

export interface LiteRtEmbedResult {
  embedding: number[];
  latencyMs: number;
  backend: Slot2ActiveBackend;
}

export interface LiteRtStatusResult {
  loaded: boolean;
  backend: Slot2ActiveBackend | null;
  modelName: string | null;
  lastError: string | null;
}

export interface MiLiteRtSensesPlugin {
  loadModel(options: LiteRtLoadModelOptions): Promise<LiteRtLoadModelResult>;
  unloadModel(): Promise<{ ok: boolean }>;
  embedText(options: { text: string }): Promise<LiteRtEmbedResult>;
  embedImage(options: { base64Jpeg: string }): Promise<LiteRtEmbedResult>;
  getStatus(): Promise<LiteRtStatusResult>;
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
 * (accepts official catalog & Qualcomm-compiled `*_Qualcomm_*.litertlm` bundles; rejects path traversal).
 */
export function isLiteRtModelFilename(filename: string): boolean {
  const trimmed = filename.trim();
  if (!trimmed || trimmed.includes('..') || trimmed.includes('/') || trimmed.includes('\\')) {
    return false;
  }
  return trimmed.toLowerCase().endsWith('.litertlm');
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
 * Pure helper: strips any `data:image/jpeg;base64,` prefix so `MiLiteRtSenses.embedImage`
 * receives clean base64 bytes.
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
 * Settings -> Mind, MiBrainObservatory -> Engines, and Runtime Log:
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
    params.activeBackend ?? (params.activeEngine === 'llamacpp' ? 'CPU' : 'AUTO');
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
 * (including Qualcomm-compiled NPU bundles like `embeddinggemma-2-text-vision-440m_Qualcomm_*.litertlm`).
 */
export function formatLiteRtModelDisplayName(filename: string): string {
  if (filename.toLowerCase() === LITERT_SENSES_CATALOG.filename.toLowerCase()) {
    return LITERT_SENSES_CATALOG.shortLabel;
  }
  const lower = filename.toLowerCase();
  if (lower.includes('qualcomm')) {
    return `${filename.replace(/\.litertlm$/i, '')} (Qualcomm NPU)`;
  }
  return filename.replace(/\.litertlm$/i, '');
}
