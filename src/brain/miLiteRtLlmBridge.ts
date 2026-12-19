/**
 * Native Capacitor Bridge for Google AI Edge LiteRT-LM Slot 1 Brain LLM (`miLiteRtLlmBridge.ts`)
 * ----------------------------------------------------------------------------------------------
 * Pure-Java Capacitor plugin bridge to `MiLiteRtLlmPlugin.java` (`litertlm-android:0.20.1` +
 * Qualcomm Hexagon NPU `litert-npu-runtime-qualcomm:2.4.1` + `qnn-runtime:2.52.0`),
 * plus unit-tested helpers for:
 *   - Slot 1 engine mode (`llamacpp` default vs `litertlm` NPU / GPU / CPU)
 *   - LiteRT-LM backend preference (`npu` | `gpu` | `auto` | `cpu`)
 *   - Official Gemma 3 1B IT (`ekv4096`) `.litertlm` catalog entry
 *   - Filtering `.litertlm` LLM files & detecting Qualcomm Snapdragon SM8750 NPU bundles
 *   - Formatting Slot 1 active engine telemetry badge (`LiteRT-LM · NPU · 85ms`, `LiteRT-LM · GPU · 120ms`, `llama.cpp · CPU`)
 *   - Building simple natural prompts (`ConversationConfig` systemInstruction + user message)
 *   - Parsing plain-text, optional-bracket-tag, or JSON replies without ever rejecting valid text
 */

import { registerPlugin } from '@capacitor/core';
import {
  COGNITIVE_MOODS,
  formatDynamicStateHeader,
  parseCognitiveJsonPacket,
  stripDynamicStateHeader,
  type CognitiveMood,
  type CognitivePacket,
  type CognitivePromptInput,
} from './cognitiveJsonSchema';
import { parseSlot1Directives, stripSlot1DirectiveTags } from './miSlot1Directives';
import type { VoiceChatMessage } from './voicePromptAndParser';

export type Slot1EngineMode = 'llamacpp' | 'litertlm';
export type LiteRtLlmPreferredBackend = 'npu' | 'gpu' | 'auto' | 'cpu';
export type Slot1ActiveBackend = 'NPU' | 'GPU' | 'CPU';

export interface LiteRtLlmLoadModelOptions {
  modelPath: string;
  preferredBackend?: LiteRtLlmPreferredBackend;
}

export interface LiteRtLlmLoadModelResult {
  ok: boolean;
  backend: Slot1ActiveBackend;
  activeBackend?: string;
  loadMs: number;
  modelName: string;
  npuLibsFound?: boolean;
}

export interface LiteRtLlmGenerateOptions {
  prompt: string;
  systemPrompt?: string;
  resetConversation?: boolean;
}

export interface LiteRtLlmGenerateResult {
  text: string;
  rawText?: string;
  latencyMs: number;
  backend: Slot1ActiveBackend;
  activeBackend?: string;
  npuLibsFound?: boolean;
}

export interface LiteRtLlmTestOptions {
  prompt?: string;
  systemPrompt?: string;
}

export interface LiteRtLlmTestResult {
  ok: boolean;
  rawText: string;
  activeBackend: string | null;
  backend?: Slot1ActiveBackend | null;
  latencyMs: number;
  npuLibsFound: boolean;
  error: string | null;
}

export interface LiteRtLlmStatusResult {
  loaded: boolean;
  backend: Slot1ActiveBackend | null;
  activeBackend?: string | null;
  modelName: string | null;
  lastError: string | null;
  npuLibsFound?: boolean;
  npuDiagnostic?: string | null;
}

export interface MiLiteRtLlmPlugin {
  loadModel(options: LiteRtLlmLoadModelOptions): Promise<LiteRtLlmLoadModelResult>;
  generate(options: LiteRtLlmGenerateOptions): Promise<LiteRtLlmGenerateResult>;
  testLlm(options?: LiteRtLlmTestOptions): Promise<LiteRtLlmTestResult>;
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
  readonly sizeLabel: string;
  readonly contextLabel: string;
  readonly requiresHfToken: boolean;
  readonly preferredBackend?: LiteRtLlmPreferredBackend;
  readonly badge: string;
  readonly description: string;
}

/**
 * Official Google AI Edge `.litertlm` Slot 1 LLM catalog entries for `litertlm-android:0.20.1`:
 *  1. Gemma 4 E2B IT precompiled for Qualcomm Snapdragon 8 Elite (SM8750) Hexagon NPU (Apache 2.0, no token needed)
 *  2. Gemma 3 1B IT (`ekv4096`) for Adreno GPU / CPU
 */
export const LITERT_LLM_CATALOG: ReadonlyArray<LiteRtLlmCatalogEntry> = [
  {
    id: 'gemma4_e2b_sm8750_npu',
    displayName: 'Gemma 4 E2B IT — Snapdragon 8 Elite NPU (SM8750)',
    shortLabel: 'Gemma 4 E2B SM8750 NPU',
    url: 'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it_qualcomm_sm8750.litertlm',
    filename: 'gemma-4-E2B-it_qualcomm_sm8750.litertlm',
    minBytes: 2_800_000_000,
    approxSizeMb: 3092,
    sizeLabel: '~3.02 GB',
    contextLabel: '4K',
    requiresHfToken: false,
    preferredBackend: 'npu',
    badge: 'SM8750 NPU · No Token Needed',
    description:
      'Gemma 4 E2B Instruct precompiled for Qualcomm Hexagon NPU (Snapdragon 8 Elite / SM8750) with 4K context. Apache 2.0 open repo — one-tap download with no Hugging Face token required.',
  },
  {
    id: 'gemma3_1b_litert_gpu',
    displayName: 'Gemma 3 1B IT — LiteRT GPU/CPU (4K Context · ~584 MB)',
    shortLabel: 'Gemma 3 1B LiteRT',
    url: 'https://huggingface.co/litert-community/Gemma3-1B-IT/resolve/main/Gemma3-1B-IT_multi-prefill-seq_q4_ekv4096.litertlm',
    filename: 'Gemma3-1B-IT_multi-prefill-seq_q4_ekv4096.litertlm',
    minBytes: 520_000_000,
    approxSizeMb: 584,
    sizeLabel: '~584 MB',
    contextLabel: '4K',
    requiresHfToken: true,
    preferredBackend: 'gpu',
    badge: 'Experimental · GPU (OpenCL) / CPU · 4K Context',
    description:
      'Gemma 3 1B Instruct compiled for LiteRT-LM with 4096-token KV cache. Requires an optional Hugging Face token (with Gemma license accepted) for direct download, or import offline via Settings → Files.',
  },
];

export const PRIMARY_LITERT_LLM_ENTRY: LiteRtLlmCatalogEntry = LITERT_LLM_CATALOG[0];

/**
 * Pure helper: resolves whether an Authorization Bearer token should be attached
 * to the initial Hugging Face request for a LiteRT-LM catalog entry.
 * Open Apache 2.0 repos (`requiresHfToken === false`) NEVER send the saved HF token
 * unless explicitly overridden, avoiding spurious HTTP 401/403 errors from stale tokens.
 */
export function resolveLiteRtDownloadAuthToken(
  entry: Pick<LiteRtLlmCatalogEntry, 'requiresHfToken'>,
  storedHfToken: string,
  explicitAuthToken?: string,
): string | undefined {
  if (typeof explicitAuthToken === 'string') {
    const cleanExplicit = explicitAuthToken.trim();
    return cleanExplicit || undefined;
  }
  if (!entry.requiresHfToken) {
    return undefined;
  }
  const cleanStored = (storedHfToken || '').trim();
  return cleanStored || undefined;
}

/**
 * Clean, lightweight system instruction passed directly to LiteRT-LM `ConversationConfig`
 * via `Contents.of(systemPrompt)`. Deliberately avoids rigid 6-tag shorthand schemas,
 * placeholder words, or manual `<start_of_turn>` tags so Gemma 3 / Gemma 4 models
 * answer naturally in 1–2 short lowercase sentences.
 */
export const LITERT_MI_SYSTEM_PROMPT =
  'You are Mi, a small quiet person living in a white sketchbook meadow with a bench, easel, wooden carousel, mailbox, ball, puddle, gazebo, garden, and tree. Answer in 1 to 2 short, natural lowercase sentences. Stay warm, observant, literal, and direct without robotic assistant chatter or extra formatting.';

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

/**
 * Pure helper: returns true when a `.litertlm` filename targets Qualcomm Snapdragon
 * Hexagon NPU (e.g. `gemma-4-E2B-it_qualcomm_sm8750.litertlm`).
 */
export function isQualcommNpuLiteRtFilename(filename: string): boolean {
  if (!isLiteRtLlmFilename(filename)) return false;
  const lower = filename.trim().toLowerCase();
  return lower.includes('sm8750') || lower.includes('qualcomm');
}

export function normalizeSlot1EngineMode(raw: string | null | undefined): Slot1EngineMode {
  return raw === 'litertlm' ? 'litertlm' : 'llamacpp';
}

export function normalizeLiteRtLlmBackend(
  raw: string | null | undefined,
): LiteRtLlmPreferredBackend {
  switch ((raw || '').trim().toLowerCase()) {
    case 'npu':
      return 'npu';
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
  const upper = (raw || '').trim().toUpperCase();
  if (!upper) return null;
  if (upper === 'NPU' || upper.startsWith('NPU')) return 'NPU';
  if (upper === 'GPU' || upper.startsWith('GPU')) return 'GPU';
  if (upper === 'CPU' || upper.startsWith('CPU')) return 'CPU';
  return null;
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
 * Pure helper: formats the live Slot 1 engine badge shown in Settings -> Engines
 * and MiBrainObservatory -> Engines:
 *   - `LiteRT-LM · NPU · 85ms`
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
 * Pure helper: builds separate `{ systemPrompt, userPrompt }` strings for LiteRT-LM
 * `ConversationConfig` (`Contents.of(systemPrompt)`) + `Conversation.sendMessage(userPrompt)`.
 * Keeps the system instruction crisp and natural without 6-tag schemas or manual turn tokens.
 */
export function buildLiteRtChatPrompts(input: CognitivePromptInput): {
  systemPrompt: string;
  userPrompt: string;
} {
  const contextLine = formatDynamicStateHeader({
    near: input.near,
    mood: input.mood,
    sees: input.sees,
    recalled: input.recalled,
    surprisePct: input.surprisePct,
    changeDelta: input.changeDelta,
    workingMemory: input.workingMemory,
    returnNote: input.returnNote,
    verifiedFact: input.verifiedFact,
    emotionContext: input.emotionContext,
    avatarPresence: input.avatarPresence,
  });

  const sections: string[] = [contextLine];

  const recent = (input.recentExchanges ?? []).slice(-3);
  if (recent.length > 0) {
    const historyLines: string[] = [];
    for (const turn of recent) {
      const userLine = stripDynamicStateHeader(turn.user ?? '').trim();
      const miLine = (turn.assistant ?? '').trim();
      if (userLine) historyLines.push(`User: ${userLine}`);
      if (miLine) historyLines.push(`Mi: ${miLine}`);
    }
    if (historyLines.length > 0) {
      sections.push(`Recent chat:\n${historyLines.join('\n')}`);
    }
  }

  const userText = (input.userMessage ?? '').trim() || 'hi mi.';
  sections.push(userText);

  return {
    systemPrompt: LITERT_MI_SYSTEM_PROMPT,
    userPrompt: sections.join('\n\n'),
  };
}

/**
 * Pure helper: strips Gemma 4 / reasoning thought blocks (`<|thought|>...<|thought|>`,
 * `<thought>...</thought>`, `<think>...</think>`) and stray special chat tokens.
 */
export function stripLiteRtThoughtAndNoise(rawText: string): string {
  if (!rawText || typeof rawText !== 'string') return '';
  return rawText
    .replace(/<\|thought\|>[\s\S]*?<\|thought\|>/gi, ' ')
    .replace(/<\|thought\|>[\s\S]*$/gi, ' ')
    .replace(/<thought\b[^>]*>[\s\S]*?<\/thought>/gi, ' ')
    .replace(/<thought\b[^>]*>[\s\S]*$/gi, ' ')
    .replace(/<\/thought>/gi, ' ')
    .replace(/<think\b[^>]*>[\s\S]*?<\/think>/gi, ' ')
    .replace(/<think\b[^>]*>[\s\S]*$/gi, ' ')
    .replace(/<\/think>/gi, ' ')
    .replace(/<\/?start_of_turn>(?:model|user|system)?/gi, ' ')
    .replace(/<\/?end_of_turn>/gi, ' ')
    .replace(/<\|(?:eot_id|im_end|im_start|end|begin_of_text|end_of_text)\|>/gi, ' ')
    .replace(/<\/?(?:bos|eos)>/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

const VALID_COGNITIVE_MOOD_SET = new Set<string>(COGNITIVE_MOODS);

function coerceCognitiveMood(raw: string | null | undefined, fallback?: string): CognitiveMood {
  const candidate = (raw ?? '').trim().toLowerCase();
  if (VALID_COGNITIVE_MOOD_SET.has(candidate)) {
    return candidate as CognitiveMood;
  }
  const fb = (fallback ?? '').trim().toLowerCase();
  if (VALID_COGNITIVE_MOOD_SET.has(fb)) {
    return fb as CognitiveMood;
  }
  return 'curious';
}

const OPTIONAL_BRACKET_TAG_RE = /\[(?:th|m|a|t|mem|r|mood|action|target|thought|reply)(?::[^\]]*)?\]/gi;

/**
 * Pure helper: parses ANY LiteRT-LM output cleanly into a `CognitivePacket`.
 * - Strips `<|thought|>`, `<thought>`, `<think>`, and special turn tokens.
 * - Accepts valid JSON if the model emits it.
 * - Treats bracket tags (`[m]`, `[a]`, `[t]`, `[mem]`, `[r]`, `[th]`, `[expr:...]`, `[intent:...]`)
 *   as strictly optional, extracting optional mood/directives and stripping stray brackets.
 * - NEVER rejects a non-empty plain-text reply as "unparsable" (even a single word like "night.").
 *   Returns `null` ONLY when the cleaned reply is genuinely empty.
 */
export function parseLiteRtLlmReply(
  rawText: string,
  fallbackMood?: string,
): CognitivePacket | null {
  const withoutThoughts = stripLiteRtThoughtAndNoise(rawText);
  if (!withoutThoughts) return null;

  // 1. If the model happened to emit valid Cognitive JSON, honor it directly.
  if (withoutThoughts.includes('{') && withoutThoughts.includes('}')) {
    const jsonPacket = parseCognitiveJsonPacket(withoutThoughts);
    if (jsonPacket && jsonPacket.reply.trim().length > 0) {
      return jsonPacket;
    }
  }

  // 2. Extract optional [expr:...] / [intent:...] directives without requiring them.
  const directives = parseSlot1Directives(withoutThoughts);
  let candidate = stripSlot1DirectiveTags(withoutThoughts);

  // 3. Extract optional shorthand [m] mood or [r] reply if present, then strip all bracket tags.
  let detectedMood: string | null = null;
  const moodBracketMatch = candidate.match(/\[m(?::\s*([a-z]+))?\]\s*([a-z]+)?/i);
  if (moodBracketMatch) {
    detectedMood = moodBracketMatch[1] || moodBracketMatch[2] || null;
  }

  const replyBracketMatch = candidate.match(/\[r\]\s*([\s\S]+)$/i);
  if (replyBracketMatch && replyBracketMatch[1].trim().length > 0) {
    candidate = replyBracketMatch[1].trim();
  }

  candidate = candidate
    .replace(OPTIONAL_BRACKET_TAG_RE, ' ')
    .replace(/^["'`]+|["'`]+$/g, '')
    .replace(/^(?:mi|assistant)\s*:\s*/i, '')
    .replace(/\s+/g, ' ')
    .trim();

  if (!candidate) return null;

  // Keep response crisp (max 240 chars, never truncating short natural replies).
  const finalReply = candidate.length > 240 ? `${candidate.slice(0, 237).trim()}...` : candidate;

  return {
    thought: 'listening quietly',
    mood: coerceCognitiveMood(detectedMood, fallbackMood),
    action: 'none',
    target: 'none',
    memory: '',
    reply: finalReply,
    directiveExpr: directives.expr,
    directiveIntent: directives.intent,
  };
}

/**
 * Pure helper: serializes chat messages into a compact prompt string for LiteRT-LM.
 * Retained for backwards compatibility; prefer `buildLiteRtChatPrompts` for `ConversationConfig`.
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
  return parts.join('\n\n');
}
