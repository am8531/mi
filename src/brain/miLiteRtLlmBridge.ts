/**
 * Native Capacitor Bridge for Google AI Edge LiteRT-LM Slot 1 Brain LLM (`miLiteRtLlmBridge.ts`)
 * ----------------------------------------------------------------------------------------------
 * Pure-Java Capacitor plugin bridge to `MiLiteRtLlmPlugin.java` (`litertlm-android:0.20.1`),
 * plus unit-tested helpers for:
 *   - Slot 1 engine mode (`llamacpp` default vs `litertlm` experimental GPU/CPU)
 *   - LiteRT-LM backend preference (`gpu` | `auto` | `cpu`)
 *   - Official Gemma 3 1B IT (`ekv4096`) `.litertlm` catalog entry
 *   - Filtering `.litertlm` LLM files in `models/` (excluding EmbeddingGemma / embedding models)
 *   - Formatting Slot 1 active engine telemetry badge (`LiteRT-LM · GPU · 120ms`, `llama.cpp · CPU`)
 *   - Building a clean compact prompt string from Cognitive JSON chat messages
 */

import { registerPlugin } from '@capacitor/core';
import type { VoiceChatMessage } from './voicePromptAndParser';

export type Slot1EngineMode = 'llamacpp' | 'litertlm';
export type LiteRtLlmPreferredBackend = 'gpu' | 'auto' | 'cpu';
export type Slot1ActiveBackend = 'GPU' | 'CPU';

export interface LiteRtLlmLoadModelOptions {
  modelPath: string;
  preferredBackend?: LiteRtLlmPreferredBackend;
}

export interface LiteRtLlmLoadModelResult {
  ok: boolean;
  backend: Slot1ActiveBackend;
  loadMs: number;
  modelName: string;
}

export interface LiteRtLlmGenerateOptions {
  prompt: string;
  resetConversation?: boolean;
}

export interface LiteRtLlmGenerateResult {
  text: string;
  latencyMs: number;
  backend: Slot1ActiveBackend;
}

export interface LiteRtLlmStatusResult {
  loaded: boolean;
  backend: Slot1ActiveBackend | null;
  modelName: string | null;
  lastError: string | null;
}

export interface MiLiteRtLlmPlugin {
  loadModel(options: LiteRtLlmLoadModelOptions): Promise<LiteRtLlmLoadModelResult>;
  generate(options: LiteRtLlmGenerateOptions): Promise<LiteRtLlmGenerateResult>;
  resetConversation(): Promise<{ ok: boolean }>;
  unloadModel(): Promise<{ ok: boolean }>;
  getStatus(): Promise<LiteRtLlmStatusResult>;
}

export const MiLiteRtLlm = registerPlugin<MiLiteRtLlmPlugin>('MiLiteRtLlm');

export interface LiteRtLlmCatalogEntry {
  readonly id: string;
  readonly displayName: string;
  readonly shortLabel: string;
  readonly url: string;
  readonly filename: string;
  readonly minBytes: number;
  readonly approxSizeMb: number;
  readonly requiresHfToken: boolean;
  readonly badge: string;
  readonly description: string;
}

/**
 * Official Google AI Edge Gemma 3 1B IT (`ekv4096`) `.litertlm` catalog entry
 * for experimental Slot 1 GPU/CPU inference via `litertlm-android:0.20.1`.
 */
export const LITERT_LLM_CATALOG: ReadonlyArray<LiteRtLlmCatalogEntry> = [
  {
    id: 'gemma3_1b_litert_gpu',
    displayName: 'Gemma 3 1B IT — LiteRT GPU/CPU (4K Context · ~584 MB)',
    shortLabel: 'Gemma 3 1B LiteRT',
    url: 'https://huggingface.co/litert-community/Gemma3-1B-IT/resolve/main/Gemma3-1B-IT_multi-prefill-seq_q4_ekv4096.litertlm',
    filename: 'Gemma3-1B-IT_multi-prefill-seq_q4_ekv4096.litertlm',
    minBytes: 520_000_000,
    approxSizeMb: 584,
    requiresHfToken: true,
    badge: 'Experimental · GPU (OpenCL) / CPU · 4K Context',
    description:
      'Gemma 3 1B Instruct compiled for LiteRT-LM with 4096-token KV cache. Requires an optional Hugging Face token (with Gemma license accepted) for direct download, or import offline via Settings → Files.',
  },
];

export const PRIMARY_LITERT_LLM_ENTRY: LiteRtLlmCatalogEntry = LITERT_LLM_CATALOG[0];

/**
 * Pure helper: returns true for safe `.litertlm` Brain LLM files in `models/`,
 * strictly excluding embedding models (such as `embeddinggemma*` or `mmproj*`) and path traversal.
 */
export function isLiteRtLlmFilename(filename: string): boolean {
  const trimmed = filename.trim();
  if (!trimmed || trimmed.includes('..') || trimmed.includes('/') || trimmed.includes('\\')) {
    return false;
  }
  const lower = trimmed.toLowerCase();
  if (!lower.endsWith('.litertlm')) {
    return false;
  }
  if (lower.includes('embeddinggemma') || lower.includes('embed') || lower.startsWith('mmproj')) {
    return false;
  }
  return true;
}

export function normalizeSlot1EngineMode(raw: string | null | undefined): Slot1EngineMode {
  return raw === 'litertlm' ? 'litertlm' : 'llamacpp';
}

export function normalizeLiteRtLlmBackend(
  raw: string | null | undefined,
): LiteRtLlmPreferredBackend {
  switch ((raw || '').trim().toLowerCase()) {
    case 'auto':
      return 'auto';
    case 'cpu':
      return 'cpu';
    case 'gpu':
    default:
      return 'gpu';
  }
}

export function normalizeSlot1ActiveBackend(
  raw: string | null | undefined,
): Slot1ActiveBackend | null {
  switch ((raw || '').trim().toUpperCase()) {
    case 'GPU':
      return 'GPU';
    case 'CPU':
      return 'CPU';
    default:
      return null;
  }
}

/**
 * Pure helper: formats a clean short display name for any `.litertlm` LLM filename on disk.
 */
export function formatLiteRtLlmLabel(filename: string): string {
  const matched = LITERT_LLM_CATALOG.find(
    (entry) => entry.filename.toLowerCase() === filename.trim().toLowerCase(),
  );
  if (matched) return matched.shortLabel;
  return filename.replace(/\.litertlm$/i, '').slice(0, 34);
}

/**
 * Pure helper: formats the live Slot 1 engine badge shown in Settings -> Mind
 * and MiBrainObservatory -> Engines:
 *   - `LiteRT-LM · GPU · 120ms`
 *   - `LiteRT-LM · CPU · 280ms`
 *   - `llama.cpp · CPU`
 */
export function formatSlot1AcceleratorBadge(params: {
  activeEngine: Slot1EngineMode | null;
  activeBackend: Slot1ActiveBackend | null;
  latencyMs?: number | null;
}): string | null {
  if (!params.activeEngine) return null;
  if (params.activeEngine === 'litertlm') {
    const backendLabel = params.activeBackend ?? 'GPU';
    const ms =
      typeof params.latencyMs === 'number' &&
      Number.isFinite(params.latencyMs) &&
      params.latencyMs > 0
        ? Math.round(params.latencyMs)
        : null;
    return ms !== null
      ? `LiteRT-LM · ${backendLabel} · ${ms}ms`
      : `LiteRT-LM · ${backendLabel}`;
  }
  return 'llama.cpp · CPU';
}

/**
 * Pure helper: serializes Cognitive JSON chat messages into a clean, compact prompt
 * for LiteRT-LM `Conversation.sendMessage(prompt)` with strict JSON output reminder.
 */
export function buildLiteRtPromptFromMessages(
  messages: ReadonlyArray<VoiceChatMessage>,
): string {
  const parts: string[] = [];
  for (const msg of messages) {
    const content = (msg.content ?? '').trim();
    if (!content) continue;
    if (msg.role === 'system') {
      parts.push(`[SYSTEM]\n${content}`);
    } else if (msg.role === 'assistant') {
      parts.push(`[ASSISTANT]\n${content}`);
    } else {
      parts.push(`[USER]\n${content}`);
    }
  }
  parts.push(
    'Reply with ONLY one valid compact JSON object containing keys "th","m","a","t","mem","r" and nothing else.',
  );
  return parts.join('\n\n');
}
