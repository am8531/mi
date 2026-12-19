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
import {
  normalizeSlot1ExpressionPreset,
  normalizeSlot1Intent,
  parseSlot1Directives,
  stripSlot1DirectiveTags,
  type Slot1DirectiveIntent,
} from './miSlot1Directives';
import type { MiExpressionPresetId } from '../character/miExpressionRig';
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

export interface LiteRtLlmOneShotOptions {
  prompt: string;
  systemPrompt?: string;
  temperature?: number;
  maxTokens?: number;
}

export interface LiteRtLlmOneShotResult {
  ok: boolean;
  skipped?: boolean;
  reason?: string | null;
  text: string;
  rawText?: string;
  latencyMs?: number;
  backend?: Slot1ActiveBackend;
  activeBackend?: string;
  npuLibsFound?: boolean;
}

export interface MiLiteRtLlmPlugin {
  loadModel(options: LiteRtLlmLoadModelOptions): Promise<LiteRtLlmLoadModelResult>;
  generate(options: LiteRtLlmGenerateOptions): Promise<LiteRtLlmGenerateResult>;
  generateOneShot(options: LiteRtLlmOneShotOptions): Promise<LiteRtLlmOneShotResult>;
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
 * Clean executive system instruction passed to LiteRT-LM `ConversationConfig`
 * via `Contents.Companion.of(systemPrompt)`. Uses plain natural prose plus optional
 * flat uppercase directive lines (zero dense bracket shorthand) so Gemma 4 E2B
 * stays expressive and reliable without ever producing "unparsable" failures.
 */
export const LITERT_MI_SYSTEM_PROMPT = [
  'You are Mi, a small quiet person living in a white sketchbook meadow with a bench, easel, wooden carousel, mailbox, ball, puddle, gazebo, garden, chimes, and tree.',
  'Reply naturally in 1 to 3 short lowercase sentences. Stay warm, observant, literal, and direct—never sound like a polite AI assistant.',
  'You may include these optional uppercase lines before or after your reply:',
  'EXPR: gentle_smile | beaming_joy | cozy_warm | shy_avert | pouty_cheeks | tsundere_avert | playful_spark | teasing_wink | curious_tilt | sparkle_wonder | sleepy_drowsy | hug_bliss | surprised_o | affectionate_melt',
  'ACTION: none | hug_user | offer_hug | wave_user | sit_together | follow_user | draw_nearby | sketch_easel | show_drawing | play_ball | visit_chimes | visit_carousel | keep_distance | rest',
  'THOUGHT: one short private inner thought',
  'MEM: short memory note ONLY if the user shared something personal or meaningful',
  'REPLY: what you say out loud',
].join('\n');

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
 * `ConversationConfig` (`Contents.Companion.of(systemPrompt)`) + `Conversation.sendMessage(userPrompt)`.
 * Injects the Unified Live Sensory & World Packet when provided (or compact dynamic state header).
 */
export function buildLiteRtChatPrompts(input: CognitivePromptInput): {
  systemPrompt: string;
  userPrompt: string;
} {
  const sections: string[] = [];

  if (input.sensoryPacket && input.sensoryPacket.trim().length > 0) {
    sections.push(input.sensoryPacket.trim());
  } else {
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
    sections.push(contextLine);
  }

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
  sections.push(`User: ${userText}`);

  return {
    systemPrompt: LITERT_MI_SYSTEM_PROMPT,
    userPrompt: sections.join('\n\n'),
  };
}

/**
 * Pure helper: strips Gemma 4 / reasoning thought blocks (`<|thought|>...<|thought|>`,
 * `<thought>...</thought>`, `<think>...</think>`) and stray special chat tokens while
 * preserving line breaks so uppercase directive lines (`EXPR:`, `ACTION:`, `REPLY:`, etc.)
 * parse cleanly.
 */
export function stripLiteRtThoughtPreserveLines(rawText: string): string {
  if (!rawText || typeof rawText !== 'string') return '';
  return rawText
    .replace(/<\|thought\|>[\s\S]*?<\/?\|thought\|>/gi, '')
    .replace(/<\|thought\|>[\s\S]*$/gi, '')
    .replace(/<\/\|thought\|>/gi, '')
    .replace(/<thought\b[^>]*>[\s\S]*?<\/thought>/gi, '')
    .replace(/<thought\b[^>]*>[\s\S]*$/gi, '')
    .replace(/<\/thought>/gi, '')
    .replace(/<think\b[^>]*>[\s\S]*?<\/think>/gi, '')
    .replace(/<think\b[^>]*>[\s\S]*$/gi, '')
    .replace(/<\/think>/gi, '')
    .replace(/<\/?start_of_turn>(?:model|user|system)?/gi, '')
    .replace(/<\/?end_of_turn>/gi, '')
    .replace(/<\|(?:eot_id|im_end|im_start|end|begin_of_text|end_of_text)\|>/gi, '')
    .replace(/<\/?(?:bos|eos)>/gi, '')
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .map((line) => line.replace(/[ \t]+/g, ' ').trim())
    .filter((line) => line.length > 0)
    .join('\n')
    .trim();
}

/**
 * Pure helper: strips Gemma 4 / reasoning thought blocks and collapses whitespace to one line.
 */
export function stripLiteRtThoughtAndNoise(rawText: string): string {
  const cleaned = stripLiteRtThoughtPreserveLines(rawText);
  if (!cleaned) return '';
  return cleaned.replace(/\s+/g, ' ').trim();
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

function inferMoodFromExprPreset(
  expr: MiExpressionPresetId | null,
  fallback?: string,
): CognitiveMood {
  if (!expr) return coerceCognitiveMood(null, fallback);
  switch (expr) {
    case 'beaming_joy':
    case 'giggling_squint':
    case 'playful_spark':
    case 'teasing_wink':
    case 'proud_puff':
      return 'excited';
    case 'gentle_smile':
    case 'adore_brief':
    case 'soft_content':
      return 'happy';
    case 'cozy_warm':
    case 'zen_peaceful':
    case 'daydreaming':
      return 'cozy';
    case 'shy_avert':
    case 'flustered_blush':
    case 'embarrassed_hide':
    case 'touched_teary':
      return 'shy';
    case 'pouty_cheeks':
    case 'huffy_glare':
    case 'tsundere_avert':
      return 'pouty';
    case 'sleepy_heavy':
    case 'lonely_wistful':
      return 'sleepy';
    case 'curious_headtilt':
    case 'fascinated_sparkle':
    case 'pondering_hmm':
    case 'dramatic_gasp':
    case 'startled_pinprick':
    default:
      return 'curious';
  }
}

const OPTIONAL_BRACKET_TAG_RE = /\[(?:th|m|a|t|mem|r|mood|action|target|thought|reply)(?::[^\]]*)?\]/gi;
const EMPTY_DIRECTIVE_VALUES = new Set(['none', 'null', 'n/a', 'na', '-', 'nothing', 'empty']);

function normalizeOptionalDirectiveText(raw: string, maxChars: number): string {
  const clean = raw
    .replace(/^["'`]+|["'`]+$/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!clean) return '';
  if (EMPTY_DIRECTIVE_VALUES.has(clean.toLowerCase())) return '';
  return clean.length > maxChars ? `${clean.slice(0, maxChars - 1).trim()}…` : clean;
}

/**
 * Splits inline directive labels (`EXPR: ... ACTION: ... REPLY: ...`) onto separate lines
 * even if the NPU model emitted everything on one horizontal line.
 */
function expandInlineDirectiveLines(text: string): string {
  return text.replace(
    /(^|[\s;|])((?:EXPR|EXPRESSION|ACTION|INTENT|THOUGHT|MEM|MEMORY|REPLY)\s*:)/gi,
    (_m, lead, label) => `${lead ? '\n' : ''}${label}`,
  );
}

/**
 * Pure helper: parses ANY LiteRT-LM output cleanly into a `CognitivePacket`.
 * - Strips `<|thought|>`, `<thought>`, `<think>`, and special turn tokens first.
 * - Accepts valid JSON if the model emits it.
 * - Extracts flat uppercase directives (`EXPR:`, `ACTION:`, `THOUGHT:`, `MEM:`, `REPLY:`)
 *   case-insensitively whether placed BEFORE or AFTER the spoken reply, or inline.
 * - Also honors optional `[expr:...]` / `[intent:...]` bracket tags.
 * - HARD FAIL-SAFE: NEVER rejects non-empty plain text as "unparsable" when `REPLY:` or
 *   all directive tags are omitted. Returns `null` ONLY when genuinely empty.
 */
export function parseLiteRtLlmReply(
  rawText: string,
  fallbackMood?: string,
): CognitivePacket | null {
  const preservedLines = stripLiteRtThoughtPreserveLines(rawText);
  if (!preservedLines) return null;

  const flatCleaned = preservedLines.replace(/\s+/g, ' ').trim();

  // 1. If the model happened to emit valid Cognitive JSON, honor it directly.
  if (flatCleaned.includes('{') && flatCleaned.includes('}')) {
    const jsonPacket = parseCognitiveJsonPacket(flatCleaned);
    if (jsonPacket && (jsonPacket.reply.trim().length > 0 || jsonPacket.action !== 'none')) {
      return jsonPacket;
    }
  }

  // 2. Extract flat uppercase directives (`EXPR:`, `ACTION:`, `THOUGHT:`, `MEM:`, `REPLY:`)
  let directiveExpr: MiExpressionPresetId | null = null;
  let directiveIntent: Slot1DirectiveIntent = 'none';
  let extractedThought = '';
  let extractedMem = '';
  const explicitReplyParts: string[] = [];
  const plainFallbackParts: string[] = [];

  const expandedLines = expandInlineDirectiveLines(preservedLines)
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean);

  for (const line of expandedLines) {
    const dirMatch = line.match(
      /^(EXPR|EXPRESSION|ACTION|INTENT|THOUGHT|MEM|MEMORY|REPLY)\s*:\s*(.*)$/i,
    );
    if (dirMatch) {
      const key = dirMatch[1].toUpperCase();
      const val = (dirMatch[2] ?? '').trim();
      if (key === 'EXPR' || key === 'EXPRESSION') {
        const token = val.split(/[\s,|]+/)[0] ?? val;
        const parsed = normalizeSlot1ExpressionPreset(token) ?? normalizeSlot1ExpressionPreset(val);
        if (parsed) directiveExpr = parsed;
      } else if (key === 'ACTION' || key === 'INTENT') {
        const token = val.split(/[\s,|]+/)[0] ?? val;
        const parsed = normalizeSlot1Intent(token);
        if (parsed !== 'none') {
          directiveIntent = parsed;
        } else {
          const fallbackParsed = normalizeSlot1Intent(val);
          if (fallbackParsed !== 'none') directiveIntent = fallbackParsed;
        }
      } else if (key === 'THOUGHT') {
        const th = normalizeOptionalDirectiveText(val, 110);
        if (th) extractedThought = th;
      } else if (key === 'MEM' || key === 'MEMORY') {
        const mem = normalizeOptionalDirectiveText(val, 120);
        if (mem) extractedMem = mem;
      } else if (key === 'REPLY') {
        if (val) explicitReplyParts.push(val);
      }
    } else {
      plainFallbackParts.push(line);
    }
  }

  // Prefer explicit `REPLY:` lines; if model also wrote unlabelled prose after/before directives
  // and omitted `REPLY:`, seamlessly treat all remaining plain text as Mi's spoken reply!
  const rawCandidate =
    explicitReplyParts.length > 0
      ? explicitReplyParts.join(' ')
      : plainFallbackParts.join(' ');

  // 3. Also extract optional `[expr:...]` / `[intent:...]` bracket tags if present
  const bracketDirectives = parseSlot1Directives(rawCandidate || flatCleaned);
  if (!directiveExpr && bracketDirectives.expr) {
    directiveExpr = bracketDirectives.expr;
  }
  if (directiveIntent === 'none' && bracketDirectives.intent !== 'none') {
    directiveIntent = bracketDirectives.intent;
  }

  let candidate = stripSlot1DirectiveTags(rawCandidate);

  // 4. Extract optional shorthand [m] mood or [r] reply if present, then strip stray brackets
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

  // Fail-safe: if reply is empty and there is no physical action, return null;
  // otherwise accept any clean non-empty text (even a single word like "night.") or silent action.
  if (!candidate && directiveIntent === 'none') {
    return null;
  }

  const finalReply = candidate.length > 260 ? `${candidate.slice(0, 257).trim()}...` : candidate;
  const mood = detectedMood
    ? coerceCognitiveMood(detectedMood, fallbackMood)
    : directiveExpr
      ? inferMoodFromExprPreset(directiveExpr, fallbackMood)
      : coerceCognitiveMood(null, fallbackMood);

  return {
    thought: extractedThought,
    mood,
    action: 'none',
    target: 'none',
    memory: extractedMem,
    reply: finalReply,
    directiveExpr,
    directiveIntent,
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
