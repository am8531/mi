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
  classifyBareSlot1Token,
  KNOWN_SNAKE_CASE_ENUM_TOKENS,
  normalizeSlot1ExpressionPreset,
  normalizeSlot1Intent,
  parseSlot1Directives,
  stripSlot1DirectiveTags,
  type Slot1DirectiveIntent,
} from './miSlot1Directives';
import type { MiExpressionPresetId } from '../character/miExpressionRig';
import type { VoiceChatMessage } from './voicePromptAndParser';
import {
  composeEffectiveSystemPrompt,
  miPromptConfig,
  type MiPromptConfig,
} from './miPromptConfig';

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
  temperature?: number;
  topP?: number;
  topK?: number;
  seed?: number;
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
  topP?: number;
  topK?: number;
  seed?: number;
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
 * Grounded 3-line system prompt passed to LiteRT-LM `ConversationConfig`
 * via `Contents.Companion.of(systemPrompt)`. Keeps chat output clean and reliable
 * on Gemma 4 E2B with 2 concrete intent-to-action examples and strict scene grounding.
 */
export const LITERT_MI_SYSTEM_PROMPT = [
  'You are Mi, a small quiet person living in a white sketchbook meadow with a bench, easel, wooden carousel, mailbox, ball, puddle, gazebo, garden, chimes, and tree.',
  'Speak warmly, plainly, and naturally in 1-2 short lowercase sentences. Never sound like a polite AI assistant.',
  'Grounding rules:',
  '- Match [LIVE SCENE] strictly. Never contradict the current sky, time of day, or what you are currently doing.',
  '- Never invent items you are not holding (no charcoal, paper, tea, mugs, etc.).',
  '- Never repeat internal words or labels from [LIVE SCENE] (such as warmth, curiosity, drive, or grudge).',
  '- Only say you are starting an action (walking over, hugging, sitting, drawing, playing ball) if you output that exact ACTION.',
  '- Use ACTION: none for normal conversation. Only pick sit_together if the user asks to sit. Never start with "i was just thinking" or "i was just finishing".',
  'Always reply in EXACTLY these 3 lines and nothing else:',
  'EXPR: <gentle_smile | happy | shy | pouty | playful | curious | sleepy | surprised | affectionate>',
  'ACTION: <none | come_here | hug_user | sit_together | sketch_easel | draw_ground | show_drawing | play_ball | wave_user | rest>',
  'SAY: <1-2 short natural lowercase sentences>',
  'Example 1:',
  'User: how are you feeling?',
  'EXPR: gentle_smile',
  'ACTION: none',
  'SAY: feeling pretty calm today. what about you?',
  'Example 2:',
  'User: wanna draw on the easel?',
  'EXPR: happy',
  'ACTION: sketch_easel',
  "SAY: yeah, let's head over to the easel.",
  'Example 3:',
  'User: come here',
  'EXPR: gentle_smile',
  'ACTION: come_here',
  'SAY: coming over to you now.',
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
 * Strips any `[LIVE SCENE]` / `[LIVE SENSORY & WORLD CONTEXT]` / `[STATE ...]` header
 * lines from a historical message so stale scene blocks never accumulate in chat history.
 */
function stripEmbeddedSceneBlocks(text: string): string {
  if (!text) return '';
  const withoutState = stripDynamicStateHeader(text);
  const lines = withoutState.replace(/\r\n?/g, '\n').split('\n');
  const kept: string[] = [];
  let skippingSceneBlock = false;

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (/^\[(?:LIVE SCENE|LIVE SENSORY[^\]]*|STATE[^\]]*)\]$/i.test(trimmed)) {
      skippingSceneBlock = true;
      continue;
    }
    if (skippingSceneBlock) {
      if (!trimmed) {
        skippingSceneBlock = false;
        continue;
      }
      if (/^(?:Sky|Mood|Remembered|Last action|You are currently|WORLD|DRIVES|MOOD|RECALLED|SENSES|RECENT)\s*:/i.test(trimmed)) {
        continue;
      }
      skippingSceneBlock = false;
    }
    if (trimmed) kept.push(trimmed);
  }
  return kept.join('\n').trim();
}

/**
 * Pure helper: removes `<|thought|>`, `<|think|>`, `<thought>`, `<think>`, markdown fences,
 * `[expr:...]`/`[intent:...]` brackets, and standalone/inline snake_case enum tokens
 * (`hug_user`, `sit_together`, `sleepy_drowsy`, `draw_nearby`, etc.) from ANY prose string
 * (thoughts, reflections, autonomous decisions, or chat history).
 */
export function scrubBareAndInlineEnumTokens(rawText: string): string {
  if (!rawText || typeof rawText !== 'string') return '';
  const noThought = stripLiteRtThoughtPreserveLines(rawText);
  if (!noThought) return '';
  const noScene = stripEmbeddedSceneBlocks(noThought);
  if (!noScene) return '';

  const keptLines: string[] = [];
  for (const line of noScene.split('\n')) {
    const bare = parseBareTokenLine(line);
    if (bare.allClassified && bare.hasStrictEnum) {
      continue;
    }
    keptLines.push(line);
  }

  let candidate = stripSlot1DirectiveTags(keptLines.join(' '))
    .replace(OPTIONAL_BRACKET_TAG_RE, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  const scratch = { expr: null as MiExpressionPresetId | null, intent: 'none' as Slot1DirectiveIntent };
  candidate = scrubInlineSnakeCaseEnums(candidate, scratch);
  return candidate.replace(/\s+/g, ' ').trim();
}

/**
 * Sanitizes a single historical user or Mi chat turn before placing it into the
 * stateless one-shot rolling window, ensuring ZERO stale `[LIVE SCENE]` blocks,
 * thought blocks, directive tags, markdown fences, or raw snake_case enum tokens
 * ever re-enter the prompt.
 */
export function sanitizeChatHistoryTurn(rawText: string, role: 'user' | 'assistant'): string {
  if (!rawText || typeof rawText !== 'string') return '';
  const withoutScene = stripEmbeddedSceneBlocks(rawText);
  if (!withoutScene) return '';

  if (role === 'assistant') {
    const parsed = parseLiteRtLlmReply(withoutScene);
    const cleaned = parsed ? parsed.reply : scrubBareAndInlineEnumTokens(withoutScene);
    return cleaned.replace(/\s+/g, ' ').trim().slice(0, 220);
  }

  const cleanedUser = stripLiteRtThoughtAndNoise(withoutScene)
    .replace(/^(?:user)\s*:\s*/i, '')
    .replace(/\s+/g, ' ')
    .trim();
  return cleanedUser.slice(0, 220);
}

function isRedundantAmbientFactSummary(fact: string): boolean {
  if (!fact) return true;
  if (/^Mood\s*:/i.test(fact) && /\bNear\s*:/i.test(fact)) return true;
  if (/^Mood\s*:\s*[a-z_-]+\.?$/i.test(fact)) return true;
  return false;
}

/**
 * Pure helper: builds separate `{ systemPrompt, userPrompt }` strings for stateless
 * LiteRT-LM `generateOneShot` chat turns (reusing the already-loaded NPU/GPU Engine
 * with zero persistent KV-cache accumulation).
 * Emits:
 *   - For `mode === 'inspect'` with a non-empty `verifiedFact`: ONLY `[VERIFIED FACT]` + `User:`
 *     so ambient scene/history never drowns out the exact inspected fact.
 *   - For normal chat:
 *     1) Exactly ONE fresh `[LIVE SCENE]` block (or fallback dynamic state header)
 *     2) A clean rolling window of up to the last 6 sanitized `User` / `Mi` turns
 *     3) A dedicated `[FACT]` block right before `User:` when `verifiedFact` is concrete
 *     4) The current `User:` message at the very bottom
 */
export function buildLiteRtChatPrompts(
  input: CognitivePromptInput,
  configOverride?: MiPromptConfig,
): {
  systemPrompt: string;
  userPrompt: string;
} {
  const cfg = configOverride ?? miPromptConfig.getConfig();
  const systemPrompt = composeEffectiveSystemPrompt(cfg.prompts) || LITERT_MI_SYSTEM_PROMPT;
  const verifiedFactClean = (input.verifiedFact ?? '').replace(/\s+/g, ' ').trim();
  const userText = sanitizeChatHistoryTurn(input.userMessage ?? '', 'user') || 'hi mi.';

  if (input.mode === 'inspect' && verifiedFactClean.length > 0) {
    return {
      systemPrompt,
      userPrompt: [
        '[VERIFIED FACT]',
        verifiedFactClean,
        '(Answer the user using this exact fact in 1 short lowercase sentence.)',
        `User: ${userText}`,
      ].join('\n'),
    };
  }

  const sections: string[] = [];
  const hasSensoryPacket = Boolean(input.sensoryPacket && input.sensoryPacket.trim().length > 0);

  if (hasSensoryPacket) {
    sections.push(input.sensoryPacket!.trim());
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

  const turnLimit = Math.max(0, Math.min(12, Math.round(cfg.context.historyTurns)));
  const recent = turnLimit > 0 ? (input.recentExchanges ?? []).slice(-turnLimit) : [];
  if (recent.length > 0) {
    const historyLines: string[] = [];
    for (const turn of recent) {
      const userLine = sanitizeChatHistoryTurn(turn.user ?? '', 'user');
      const miLine = sanitizeChatHistoryTurn(turn.assistant ?? '', 'assistant');
      if (userLine) historyLines.push(`User: ${userLine}`);
      if (miLine) historyLines.push(`Mi: ${miLine}`);
    }
    if (historyLines.length > 0) {
      sections.push(`Recent chat:\n${historyLines.join('\n')}`);
    }
  }

  if (verifiedFactClean.length > 0 && !isRedundantAmbientFactSummary(verifiedFactClean)) {
    const alreadyInHeader = !hasSensoryPacket && sections[0]?.includes(verifiedFactClean);
    if (!alreadyInHeader) {
      sections.push(`[FACT]\n${verifiedFactClean}`);
    }
  }

  const authorsNoteClean = (cfg.prompts.authorsNote ?? '').trim();
  if (authorsNoteClean.length > 0) {
    sections.push(`[NOTE]\n${authorsNoteClean}`);
  }

  sections.push(`User: ${userText}`);

  return {
    systemPrompt,
    userPrompt: sections.join('\n\n'),
  };
}

/**
 * Pure helper: strips Gemma 4 / reasoning thought blocks (`<|thought|>...<|thought|>`,
 * `<|think|>...</|think|>`, `<thought>...</thought>`, `<think>...</think>`),
 * markdown code fences (` ``` `), and stray special chat tokens while preserving
 * line breaks so directive lines (`EXPR:`, `ACTION:`, `SAY:`, `REPLY:`) parse cleanly.
 */
export function stripLiteRtThoughtPreserveLines(rawText: string): string {
  if (!rawText || typeof rawText !== 'string') return '';
  return rawText
    .replace(/<\|thought\|>[\s\S]*?<\/?\|thought\|>/gi, '')
    .replace(/<\|thought\|>[\s\S]*$/gi, '')
    .replace(/<\/\|thought\|>/gi, '')
    .replace(/<\|think\|>[\s\S]*?<\/?\|think\|>/gi, '')
    .replace(/<\|think\|>[\s\S]*$/gi, '')
    .replace(/<\/\|think\|>/gi, '')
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
    .replace(/^[ \t]*```[a-z0-9_-]*[ \t]*$/gim, '')
    .replace(/```[a-z0-9_-]*/gi, '')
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
 * Splits inline directive labels (`EXPR: ... ACTION: ... SAY: ...`) onto separate lines
 * even if the NPU model emitted everything on one horizontal line.
 */
function expandInlineDirectiveLines(text: string): string {
  return text.replace(
    /(^|[\s;|])((?:EXPR|EXPRESSION|ACTION|INTENT|THOUGHT|MEM|MEMORY|SAY|REPLY)\s*:)/gi,
    (_m, lead, label) => `${lead ? '\n' : ''}${label}`,
  );
}

/**
 * Checks whether an entire line consists solely of one or more bare enum tokens
 * (e.g. `hug_user`, `sit_together`, `` `sleepy_drowsy` ``, `- draw_nearby`, `happy, sketch_easel`).
 */
function parseBareTokenLine(line: string): {
  allClassified: boolean;
  hasStrictEnum: boolean;
  expr: MiExpressionPresetId | null;
  intent: Slot1DirectiveIntent;
} {
  const withoutLeadBullet = line.replace(/^[-*•>\s]+/, '').trim();
  if (!withoutLeadBullet) {
    return { allClassified: false, hasStrictEnum: false, expr: null, intent: 'none' };
  }
  const tokens = withoutLeadBullet
    .split(/[\s,|;/]+/)
    .map((t) => t.trim())
    .filter(Boolean);
  if (tokens.length === 0) {
    return { allClassified: false, hasStrictEnum: false, expr: null, intent: 'none' };
  }

  let expr: MiExpressionPresetId | null = null;
  let intent: Slot1DirectiveIntent = 'none';
  let hasStrictEnum = false;

  for (const tok of tokens) {
    const cls = classifyBareSlot1Token(tok);
    if (!cls) {
      return { allClassified: false, hasStrictEnum: false, expr: null, intent: 'none' };
    }
    if (cls.isSnakeCase || cls.kind === 'none_literal') {
      hasStrictEnum = true;
    }
    if (cls.kind === 'expr' && !expr) {
      expr = cls.expr;
    } else if (cls.kind === 'intent' && intent === 'none') {
      intent = cls.intent;
    }
  }

  return { allClassified: true, hasStrictEnum, expr, intent };
}

/**
 * Strips any leaked raw snake_case enum tokens (e.g., `hug_user`, `sit_together`,
 * `sleepy_drowsy`, `draw_nearby`, `gentle_smile`, or any standalone `word_word` enum)
 * from spoken reply prose while capturing missing `expr`/`intent`.
 */
function scrubInlineSnakeCaseEnums(
  text: string,
  state: { expr: MiExpressionPresetId | null; intent: Slot1DirectiveIntent },
): string {
  if (!text) return '';
  // Match standalone snake_case identifiers optionally wrapped in backticks/quotes/brackets
  const cleaned = text.replace(
    /(^|[\s([{"'`])(`?[a-z]+(?:_[a-z0-9]+)+`?)(?=$|[\s.,!?;:)\]}"'`])/gi,
    (fullMatch, lead: string, rawToken: string) => {
      const bare = rawToken.replace(/^`|`$/g, '').toLowerCase();
      const cls = classifyBareSlot1Token(bare);
      const isKnownOrBackticked =
        KNOWN_SNAKE_CASE_ENUM_TOKENS.has(bare) ||
        rawToken.startsWith('`') ||
        (cls !== null && cls.isSnakeCase);
      if (!isKnownOrBackticked) return fullMatch;
      if (cls?.kind === 'expr' && !state.expr) {
        state.expr = cls.expr;
      } else if (cls?.kind === 'intent' && state.intent === 'none') {
        state.intent = cls.intent;
      }
      return lead;
    },
  );
  return cleaned
    .replace(/\s+([.,!?;:])/g, '$1')
    .replace(/^[,;:\-–—\s]+/, '')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Pure helper: parses ANY LiteRT-LM output cleanly into a `CognitivePacket`.
 * - Strips `<|thought|>`, `<|think|>`, `<thought>`, `<think>`, markdown code fences,
 *   and special turn tokens first.
 * - Accepts valid JSON if the model emits it.
 * - Extracts flat directives (`EXPR:`, `ACTION:`, `SAY:`, `REPLY:`, plus legacy `THOUGHT:`/`MEM:`)
 *   case-insensitively whether multiline or inline.
 * - BARE-TOKEN CATCHER: captures and ALWAYS strips standalone enum token lines
 *   (e.g. `hug_user`, `sit_together`, `sleepy_drowsy`, `draw_nearby`, `curious_tilt`,
 *   or any `word_word` snake_case identifier) so raw enum tokens NEVER leak into chat.
 * - HARD FAIL-SAFE: NEVER rejects non-empty natural prose when labels are omitted.
 *   Returns `null` ONLY when genuinely empty (or only bare non-action tokens).
 */
export function parseLiteRtLlmReply(
  rawText: string,
  fallbackMood?: string,
  userMessage?: string,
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

  // 2. Extract flat directives (`EXPR:`, `ACTION:`, `SAY:`, `REPLY:`, plus legacy `THOUGHT:`/`MEM:`)
  let directiveExpr: MiExpressionPresetId | null = null;
  let directiveIntent: Slot1DirectiveIntent = 'none';
  let extractedThought = '';
  let extractedMem = '';
  const explicitReplyParts: string[] = [];
  const rawPlainLines: string[] = [];

  const expandedLines = expandInlineDirectiveLines(preservedLines)
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean);

  for (const line of expandedLines) {
    const dirMatch = line.match(
      /^(?:[-*•>\s]*)?(EXPR|EXPRESSION|ACTION|INTENT|THOUGHT|MEM|MEMORY|SAY|REPLY)\s*:\s*(.*)$/i,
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
      } else if (key === 'SAY' || key === 'REPLY') {
        if (val) explicitReplyParts.push(val);
      }
    } else {
      rawPlainLines.push(line);
    }
  }

  // 3. CRITICAL BARE-TOKEN CATCHER across every unlabelled line (and explicit reply lines):
  //    First determine whether any genuine spoken prose lines exist.
  const lineAnalyses = rawPlainLines.map((line) => ({
    line,
    bare: parseBareTokenLine(line),
  }));
  const hasSpokenProseLine =
    explicitReplyParts.some((l) => !parseBareTokenLine(l).allClassified) ||
    lineAnalyses.some((entry) => !entry.bare.allClassified);

  const keptPlainLines: string[] = [];
  for (const { line, bare } of lineAnalyses) {
    // Strip unconditionally if line is snake_case enum(s) or `none`; also strip single-word
    // prompt enum tokens (e.g. bare `happy` / `rest`) whenever spoken prose exists elsewhere.
    if (bare.allClassified && (bare.hasStrictEnum || hasSpokenProseLine)) {
      if (!directiveExpr && bare.expr) {
        directiveExpr = bare.expr;
      }
      if (directiveIntent === 'none' && bare.intent !== 'none') {
        directiveIntent = bare.intent;
      }
      continue;
    }
    keptPlainLines.push(line);
  }

  const keptExplicitLines: string[] = [];
  for (const line of explicitReplyParts) {
    const bare = parseBareTokenLine(line);
    if (bare.allClassified && bare.hasStrictEnum) {
      if (!directiveExpr && bare.expr) {
        directiveExpr = bare.expr;
      }
      if (directiveIntent === 'none' && bare.intent !== 'none') {
        directiveIntent = bare.intent;
      }
      continue;
    }
    keptExplicitLines.push(line);
  }

  // Prefer explicit `SAY:` / `REPLY:` lines; if model omitted the label, use cleaned plain prose!
  const rawCandidate =
    keptExplicitLines.length > 0
      ? keptExplicitLines.join(' ')
      : keptPlainLines.join(' ');

  // 4. Also extract optional `[expr:...]` / `[intent:...]` bracket tags if present
  const bracketDirectives = parseSlot1Directives(rawCandidate || flatCleaned);
  if (!directiveExpr && bracketDirectives.expr) {
    directiveExpr = bracketDirectives.expr;
  }
  if (directiveIntent === 'none' && bracketDirectives.intent !== 'none') {
    directiveIntent = bracketDirectives.intent;
  }

  let candidate = stripSlot1DirectiveTags(rawCandidate);

  // 5. Extract optional shorthand [m] mood or [r] reply if present, then strip stray brackets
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

  // 6. Final inline snake_case enum scrubber so raw tokens like `hug_user` or `sleepy_drowsy`
  //    can NEVER leak even if glued into a spoken sentence.
  const scrubState = { expr: directiveExpr, intent: directiveIntent };
  candidate = scrubInlineSnakeCaseEnums(candidate, scrubState);
  directiveExpr = scrubState.expr;
  directiveIntent = scrubState.intent;

  // 7. Greedy-NPU action guard (controlled by miPromptConfig.context.actionGuardEnabled):
  //    - Downgrade stray `sit_together` to `none` unless user or reply actually mentions sitting/bench/blanket.
  //    - Upgrade `none` (or downgraded `sit_together`) to `sketch_easel` / `draw_ground` when reply promises
  //      to draw right now or the user explicitly asked to draw.
  if (miPromptConfig.getConfig().context.actionGuardEnabled) {
    const userMsgText = (userMessage ?? '').trim();
    const sitMentionRe = /\b(sit|seat|bench|blanket)\b/i;
    if (
      directiveIntent === 'sit_together' &&
      !sitMentionRe.test(userMsgText) &&
      !sitMentionRe.test(candidate)
    ) {
      directiveIntent = 'none';
    }

    const replyPromisesDraw = /\b(?:i(?:'ll| will| can)|let'?s)\s+(?:draw|sketch)\b/i.test(candidate);
    const userAsksToDraw =
      /\b(?:(?:can|could|will|would)\s+you\s+(?:please\s+)?(?:draw|sketch|doodle)|(?:wanna|want\s+to|let'?s|please)\s+(?:go\s+)?(?:draw|sketch|doodle)|^(?:draw|sketch|doodle)\b)/i.test(
        userMsgText,
      );
    if (directiveIntent === 'none' && (replyPromisesDraw || userAsksToDraw)) {
      const combinedDrawCtx = `${userMsgText} ${candidate}`;
      directiveIntent = /\b(easel|board)\b/i.test(combinedDrawCtx)
        ? 'sketch_easel'
        : 'draw_ground';
    }
  }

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
