import type { CompanionMood } from '../types';

export type OpenChatRoute =
  | 'gemini_cloud'
  | 'local_voice_llm'
  | 'builtin_neural_voice';

export interface OpenChatRouteInput {
  /** True when browser is offline (`navigator.onLine === false`). */
  isOffline: boolean;
  /** True when a valid Gemini Cloud API key is configured on the server. */
  hasValidGeminiKey: boolean;
  /** True when an on-device Local Voice LLM (LFM2.5 / Qwen2.5 / SmolLM2 / etc.) is loaded and ready. */
  isLocalLlmReady: boolean;
  /** True when user explicitly clicked "ask Gemini instead". */
  forceCloudGemini: boolean;
}

/**
 * Pure 4-tier open-chat routing decision (after Tier 1 deterministic local commands):
 *   Tier 2: Gemini Cloud API (when online AND valid API key is set)
 *   Tier 3: Loaded Offline Local Voice LLM (ALWAYS used when loaded and Gemini is unavailable/bypassed)
 *   Tier 4: Built-In Fast Neural Voice (instant fallback when no local LLM is loaded)
 *
 * Notice: `offlineFirstRouting` only governs Tier 1 local commands vs. Gemini escalation —
 * it NEVER traps open chat in Tier 4 when a Local Voice LLM is loaded.
 */
export function decideOpenChatRoute(input: OpenChatRouteInput): OpenChatRoute {
  if (input.forceCloudGemini && !input.isOffline) {
    return 'gemini_cloud';
  }
  if (!input.isOffline && input.hasValidGeminiKey) {
    return 'gemini_cloud';
  }
  if (input.isLocalLlmReady) {
    return 'local_voice_llm';
  }
  return 'builtin_neural_voice';
}

export interface CompactChatFactInput {
  mood: CompanionMood;
  facingOrNearSummary: string;
  topClipLabel?: string | null;
  activeDrawingLabel?: string | null;
  activeDrawingSurface?: 'easel' | 'floor' | null;
  recalledMemoryText?: string | null;
}

/**
 * Builds a compact single-line factual grounding summary injected into EVERY
 * local LLM chat turn so tiny models (<= 0.6B) stay anchored in Mi's live world state
 * and BGE-recalled memories (> 0.62 cosine similarity).
 */
export function buildCompactChatFactLine(input: CompactChatFactInput): string {
  const parts: string[] = [
    `Mood: ${input.mood}`,
    `Near: ${input.facingOrNearSummary.trim() || 'quiet paper courtyard'}`,
  ];

  const clip = input.topClipLabel?.trim();
  if (clip) {
    parts.push(`Eyes see: ${clip}`);
  }

  const drawLabel = input.activeDrawingLabel?.trim();
  if (drawLabel) {
    const surfaceName = input.activeDrawingSurface === 'easel' ? 'easel' : 'ground';
    parts.push(`Active ${surfaceName} drawing: ${drawLabel}`);
  }

  const mem = input.recalledMemoryText?.trim();
  if (mem) {
    let clippedMem = mem;
    if (mem.length > 96) {
      const sliced = mem.slice(0, 95);
      const lastSpace = sliced.lastIndexOf(' ');
      const cut = lastSpace >= 56 ? sliced.slice(0, lastSpace) : sliced;
      clippedMem = `${cut.replace(/[,;:\-–—]+$/, '').trim()}…`;
    }
    parts.push(`Memory: ${clippedMem}`);
  }

  return `${parts.join('. ')}.`;
}
