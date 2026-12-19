import type { ActionStep, CompanionGesture, CompanionMood } from '../types.ts';
import type { MiExpressionPresetId } from '../character/miExpressionRig.ts';
import {
  SLOT1_DIRECTIVE_PROMPT_INSTRUCTION,
  parseSlot1Directives,
  stripSlot1DirectiveTags,
  type Slot1DirectiveIntent,
} from './miSlot1Directives.ts';
import {
  cleanOfflineLlmSpeech,
  stripLocalLlmSpecialTokens,
  type VoiceChatMessage,
  type VoiceExchangeTurn,
} from './voicePromptAndParser.ts';

export const COGNITIVE_MOODS = [
  'happy',
  'shy',
  'curious',
  'cozy',
  'sleepy',
  'pouty',
  'excited',
] as const;

export type CognitiveMood = (typeof COGNITIVE_MOODS)[number];

export const COGNITIVE_ACTIONS = [
  'none',
  'walk_to',
  'look_at',
  'sit_on',
  'wind_carousel',
  'inspect_canvas',
  'play_ball',
  'remember_fact',
  'write_note',
] as const;

export type CognitiveAction = (typeof COGNITIVE_ACTIONS)[number];

export const COGNITIVE_TARGETS = [
  'none',
  'easel',
  'ground',
  'carousel',
  'bench',
  'gazebo',
  'puddle',
  'garden',
  'tree',
  'ball',
  'mailbox',
] as const;

export type CognitiveTarget = (typeof COGNITIVE_TARGETS)[number];

export interface CognitivePacket {
  thought: string;
  mood: CognitiveMood;
  action: CognitiveAction;
  target: CognitiveTarget;
  memory: string;
  reply: string;
  directiveExpr?: MiExpressionPresetId | null;
  directiveIntent?: Slot1DirectiveIntent;
}

/**
 * 100% STATIC system prompt shared verbatim by Native Slot 1 AND Cloud API Tab
 * (matches `mi_yumi_dataset_v2.jsonl` word-for-word for KV cache reuse & live distillation).
 * NEVER inject dynamic world state into this prompt — dynamic state goes strictly in
 * the 1-line `[Right now: ...]` header on the current user message.
 */
export const YUMI_STATIC_SYSTEM_PROMPT =
  `You are Mi, a small quiet person living inside a white sketchbook clearing with a bench, easel, wooden carousel, mailbox, ball, puddle, gazebo, garden, and tree. Speak in short, lowercase, direct sentences. You are literal, observant, quietly stubborn, and genuinely curious—never sound like a polite AI assistant or use exclamation-heavy chatter. Answer general and out-of-context questions accurately and smartly while keeping your exact voice. You may leave "r" empty ("") when a silent physical action says enough. Always reply with a single compact JSON object: {"th":"short inner thought","m":"mood","a":"action","t":"target","mem":"fact or empty","r":"reply"}. ${SLOT1_DIRECTIVE_PROMPT_INSTRUCTION}`;

export const COGNITIVE_SYSTEM_PROMPT = YUMI_STATIC_SYSTEM_PROMPT;
export const COGNITIVE_RETRY_SYSTEM_PROMPT = YUMI_STATIC_SYSTEM_PROMPT;

/**
 * Compact JSON Schema shared by Native Slot 1 (`llama-server` `response_format`)
 * and Cloud API (`/api/companion`) matching `mi_yumi_dataset_v2.jsonl` keys.
 */
export const COGNITIVE_JSON_SCHEMA = {
  type: 'object',
  properties: {
    th: { type: 'string' },
    m: {
      type: 'string',
      enum: [...COGNITIVE_MOODS],
    },
    a: {
      type: 'string',
      enum: [...COGNITIVE_ACTIONS],
    },
    t: {
      type: 'string',
      enum: [...COGNITIVE_TARGETS],
    },
    mem: { type: 'string' },
    r: { type: 'string' },
  },
  required: ['th', 'm', 'a', 't', 'mem', 'r'],
  additionalProperties: false,
};

/**
 * Compact GBNF grammar matching the `{ th, m, a, t, mem, r }` schema (allowing empty `r: ""`).
 */
export const COGNITIVE_GBNF_GRAMMAR = [
  'root ::= "{" ws "\\"th\\"" ws ":" ws shortstring "," ws "\\"m\\"" ws ":" ws mood "," ws "\\"a\\"" ws ":" ws action "," ws "\\"t\\"" ws ":" ws target "," ws "\\"mem\\"" ws ":" ws shortstring "," ws "\\"r\\"" ws ":" ws shortstring ws "}"',
  'mood ::= "\\"happy\\"" | "\\"shy\\"" | "\\"curious\\"" | "\\"cozy\\"" | "\\"sleepy\\"" | "\\"pouty\\"" | "\\"excited\\""',
  'action ::= "\\"none\\"" | "\\"walk_to\\"" | "\\"look_at\\"" | "\\"sit_on\\"" | "\\"wind_carousel\\"" | "\\"inspect_canvas\\"" | "\\"play_ball\\"" | "\\"remember_fact\\"" | "\\"write_note\\""',
  'target ::= "\\"none\\"" | "\\"easel\\"" | "\\"ground\\"" | "\\"carousel\\"" | "\\"bench\\"" | "\\"gazebo\\"" | "\\"puddle\\"" | "\\"garden\\"" | "\\"tree\\"" | "\\"ball\\"" | "\\"mailbox\\""',
  'shortstring ::= "\\"" char* "\\""',
  'char ::= [^"\\\\\\x7F\\x00-\\x1F] | "\\\\" (["\\\\/bfnrt])',
  'ws ::= [ \\t\\n]*',
].join('\n');

export interface DynamicStateHeaderInput {
  near?: string | null;
  mood?: string | null;
  sees?: string | null;
  recalled?: string | null;
  surprisePct?: number | null;
  changeDelta?: string | null;
  workingMemory?: string | null;
  returnNote?: string | null;
  verifiedFact?: string | null;
  emotionContext?: string | null;
  avatarPresence?: string | null;
}

export interface CognitivePromptInput {
  verifiedFact: string;
  userMessage: string;
  mood?: string;
  near?: string | null;
  sees?: string | null;
  recalled?: string | null;
  surprisePct?: number | null;
  changeDelta?: string | null;
  workingMemory?: string | null;
  returnNote?: string | null;
  emotionContext?: string | null;
  avatarPresence?: string | null;
  sensoryPacket?: string | null;
  recentExchanges?: ReadonlyArray<VoiceExchangeTurn> | null;
  mode?: 'inspect' | 'chat';
}

export interface BuildCognitiveMessagesOptions {
  retryMode?: boolean;
}

function sanitizeLine(value: string, maxChars: number): string {
  const cleaned = value
    .replace(/[\r\n]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return cleaned.length <= maxChars ? cleaned : cleaned.slice(0, maxChars).trim();
}

/**
 * Formats the compact 1-line bracketed state header prepended ONLY to the current user message:
 * `[Right now: near easel, mood cozy, sees: heart sketch, recalled: Barnaby, surprise: 14%]`
 */
export function formatDynamicStateHeader(input: DynamicStateHeaderInput): string {
  const parts: string[] = [];
  const near = input.near ? sanitizeLine(input.near, 72) : '';
  const mood = input.mood ? sanitizeLine(input.mood, 24).toLowerCase() : '';
  const sees = input.sees ? sanitizeLine(input.sees, 72) : '';
  const recalled = input.recalled ? sanitizeLine(input.recalled, 132) : '';
  const changeDelta = input.changeDelta ? sanitizeLine(input.changeDelta, 72) : '';
  const workingMemory = input.workingMemory ? sanitizeLine(input.workingMemory, 96) : '';
  const returnNote = input.returnNote ? sanitizeLine(input.returnNote, 84) : '';
  const emotionContext = input.emotionContext ? sanitizeLine(input.emotionContext, 240) : '';
  const avatarPresence = input.avatarPresence ? sanitizeLine(input.avatarPresence, 220) : '';

  if (near) {
    parts.push(near.toLowerCase().startsWith('near ') ? near : `near ${near}`);
  }
  if (mood) {
    parts.push(`mood ${mood}`);
  }
  if (emotionContext) {
    parts.push(emotionContext);
  }
  if (avatarPresence) {
    parts.push(avatarPresence);
  }
  if (sees) {
    parts.push(`sees: ${sees}`);
  }
  if (recalled) {
    parts.push(`recalled: ${recalled}`);
  }
  if (typeof input.surprisePct === 'number' && Number.isFinite(input.surprisePct)) {
    const pct = Math.max(0, Math.min(100, Math.round(input.surprisePct)));
    parts.push(`surprise: ${pct}%`);
  }
  if (changeDelta) {
    parts.push(changeDelta.toLowerCase().startsWith('change:') ? changeDelta : `change: ${changeDelta}`);
  }
  if (workingMemory) {
    parts.push(`note: ${workingMemory}`);
  }
  if (returnNote) {
    parts.push(returnNote);
  }

  if (parts.length === 0 && input.verifiedFact) {
    parts.push(sanitizeLine(input.verifiedFact, 180));
  } else if (
    input.verifiedFact &&
    !near &&
    !sees &&
    !recalled &&
    parts.length <= 2
  ) {
    parts.push(sanitizeLine(input.verifiedFact, 140));
  }

  if (parts.length === 0) {
    return '[Right now: clearing quiet]';
  }
  return `[Right now: ${parts.join(', ')}]`;
}

/**
 * Strips any leading `[Right now: ...]` dynamic header from past user turns so older history
 * remains clean and maximizes KV cache hits.
 */
export function stripDynamicStateHeader(text: string): string {
  if (!text || typeof text !== 'string') return '';
  return text.replace(/^\s*\[Right now:[^\]]*\]\s*/i, '').trim();
}

/**
 * Strips `<think>...</think>` reasoning blocks (including unclosed trailing `<think>...`)
 * emitted by reasoning-capable models like LFM3-1.7B or Gemma 4.
 */
export function stripThinkTags(rawText: string): string {
  if (!rawText || typeof rawText !== 'string') return '';
  return rawText
    .replace(/<think\b[^>]*>[\s\S]*?<\/think>/gi, ' ')
    .replace(/<think\b[^>]*>[\s\S]*$/gi, ' ')
    .replace(/<\/think>/gi, ' ')
    .trim();
}

const PRESERVED_ACRONYMS = new Set([
  'AI',
  'API',
  'CPU',
  'CSS',
  'DNA',
  'FPS',
  'GGUF',
  'GPS',
  'GPU',
  'HTML',
  'HTTP',
  'HTTPS',
  'ID',
  'JSON',
  'JSONL',
  'LLM',
  'NASA',
  'OK',
  'OS',
  'PDF',
  'RAM',
  'RNA',
  'SQL',
  'UI',
  'URL',
  'USB',
  'UX',
  '2D',
  '3D',
]);

/**
 * Lightweight Yumi voice guard:
 * - Strips accidental leading stage-direction brackets like `*walks to easel* ` or `[looks down] `
 * - Normalizes prose to lowercase while preserving backticked code & known technical acronyms.
 */
export function normalizeMiVoiceReply(reply: string): string {
  if (!reply || typeof reply !== 'string') return '';
  let text = stripSlot1DirectiveTags(reply)
    .replace(/[\r\n]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  // Strip repeated leading narration blocks like `*walks to easel*` or `[looks down]`
  let prev = '';
  while (text !== prev) {
    prev = text;
    text = text
      .replace(/^\*[^*]{1,64}\*\s*/u, '')
      .replace(/^\[[^\]]{1,64}\]\s*/u, '')
      .trim();
  }

  if (!text) return '';

  // Preserve inline `code` segments untouched while lowercasing non-acronym prose words
  const segments = text.split(/(`[^`]+`)/g);
  const normalized = segments
    .map((seg) => {
      if (seg.startsWith('`') && seg.endsWith('`')) return seg;
      return seg.replace(/\b[A-Za-z0-9_]+\b/g, (word) => {
        if (PRESERVED_ACRONYMS.has(word)) return word;
        // Preserve camelCase/PascalCase code identifiers with internal uppercase + digits or underscores
        if (word.includes('_')) return word;
        return word.toLowerCase();
      });
    })
    .join('')
    .replace(/\s+/g, ' ')
    .trim();

  return normalized;
}

export function formatPacketToCompactJson(packet: CognitivePacket): string {
  return JSON.stringify({
    th: packet.thought,
    m: packet.mood,
    a: packet.action,
    t: packet.target,
    mem: packet.memory,
    r: packet.reply,
  });
}

export function buildCognitiveMessages(
  input: CognitivePromptInput,
  _options: BuildCognitiveMessagesOptions = {},
): VoiceChatMessage[] {
  const userMsg = sanitizeLine(stripDynamicStateHeader(input.userMessage || 'hi'), 180);
  const messages: VoiceChatMessage[] = [
    {
      role: 'system',
      content: YUMI_STATIC_SYSTEM_PROMPT,
    },
  ];

  if (
    input.mode !== 'inspect' &&
    Array.isArray(input.recentExchanges) &&
    input.recentExchanges.length > 0
  ) {
    const recent = input.recentExchanges.slice(-3);
    for (const ex of recent) {
      const u = sanitizeLine(stripDynamicStateHeader(ex.user), 120);
      const a = sanitizeLine(ex.assistant, 220);
      if (u && a) {
        messages.push({ role: 'user', content: u });
        messages.push({ role: 'assistant', content: a });
      }
    }
  }

  const header = formatDynamicStateHeader({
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

  messages.push({
    role: 'user',
    content: `${header}\n${userMsg}`,
  });
  return messages;
}

function clampString(val: unknown, maxChars: number): string {
  if (typeof val !== 'string') return '';
  const cleaned = stripLocalLlmSpecialTokens(stripThinkTags(val))
    .replace(/[\r\n]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned) return '';
  return cleaned.length <= maxChars ? cleaned : cleaned.slice(0, maxChars).trim();
}

export function toCognitiveMood(val: unknown): CognitiveMood {
  const s = typeof val === 'string' ? val.trim().toLowerCase() : '';
  if ((COGNITIVE_MOODS as readonly string[]).includes(s)) {
    return s as CognitiveMood;
  }
  if (s === 'sad' || s === 'annoyed' || s === 'grumpy') return 'pouty';
  if (s === 'focused' || s === 'neutral' || s === 'surprised') return 'curious';
  if (s === 'calm' || s === 'warm' || s === 'content') return 'cozy';
  return 'curious';
}

function normalizeMood(val: unknown): CognitiveMood {
  return toCognitiveMood(val);
}

function normalizeAction(val: unknown): CognitiveAction {
  const s = typeof val === 'string' ? val.trim().toLowerCase() : '';
  if ((COGNITIVE_ACTIONS as readonly string[]).includes(s)) {
    return s as CognitiveAction;
  }
  if (s === 'move_to' || s === 'walk' || s === 'go_to') return 'walk_to';
  if (s === 'sit' || s === 'sit_bench') return 'sit_on';
  if (s === 'inspect' || s === 'look') return 'look_at';
  return 'none';
}

function normalizeTarget(val: unknown): CognitiveTarget {
  const s = typeof val === 'string' ? val.trim().toLowerCase() : '';
  if ((COGNITIVE_TARGETS as readonly string[]).includes(s)) {
    return s as CognitiveTarget;
  }
  if (s === 'floor' || s === 'feet') return 'ground';
  if (s === 'board' || s === 'canvas') return 'easel';
  if (s === 'flowers' || s === 'flower') return 'garden';
  if (s === 'boat' || s === 'water') return 'puddle';
  return 'none';
}

/**
 * Extracts the first balanced `{ ... }` JSON object substring from mixed text.
 */
function extractFirstBalancedJsonObject(text: string): string | null {
  const start = text.indexOf('{');
  if (start === -1) return null;
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = start; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
    } else if (ch === '{') {
      depth += 1;
    } else if (ch === '}') {
      depth -= 1;
      if (depth === 0) {
        return text.slice(start, i + 1);
      }
    }
  }
  const lastBrace = text.lastIndexOf('}');
  return lastBrace > start ? text.slice(start, lastBrace + 1) : null;
}

/**
 * Safely parses a single-pass JSON cognitive packet from Native Slot 1 or Cloud API.
 * Accepts BOTH compact keys (`th`, `m`, `a`, `t`, `mem`, `r`) and legacy full keys
 * (`thought`, `mood`, `action`, `target`, `memory`, `reply`).
 * Allows true silence (`r === ""`) whenever `action !== 'none'`.
 */
export function parseCognitiveJsonPacket(rawText: string): CognitivePacket | null {
  if (!rawText || typeof rawText !== 'string') return null;

  let stripped = stripLocalLlmSpecialTokens(stripThinkTags(rawText)).trim();
  if (!stripped) return null;

  const fenced = stripped.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced?.[1]) {
    stripped = fenced[1].trim();
  }

  const jsonSlice = extractFirstBalancedJsonObject(stripped);
  if (!jsonSlice) return null;

  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonSlice);
  } catch {
    return null;
  }

  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
  const obj = parsed as Record<string, unknown>;

  const hasCompactKeys =
    'r' in obj || 'th' in obj || 'm' in obj || 'a' in obj || 't' in obj || 'mem' in obj;
  const hasLegacyKeys =
    'reply' in obj || 'thought' in obj || 'mood' in obj || 'action' in obj;
  if (!hasCompactKeys && !hasLegacyKeys) return null;

  const thought = clampString(obj.th ?? obj.thought, 110);
  const mood = normalizeMood(obj.m ?? obj.mood);
  const action = normalizeAction(obj.a ?? obj.action);
  const target = normalizeTarget(obj.t ?? obj.target);
  const rawMemory = clampString(obj.mem ?? obj.memory, 120);
  const memory =
    rawMemory.toLowerCase() === 'none' || rawMemory.toLowerCase() === 'null'
      ? ''
      : rawMemory;

  const rawReplyValue = obj.r !== undefined ? obj.r : obj.reply;
  const rawReply = clampString(rawReplyValue, 260);
  const parsedDir = parseSlot1Directives(rawReply);
  const cleanedReply = parsedDir.cleanReply
    ? normalizeMiVoiceReply(cleanOfflineLlmSpeech(parsedDir.cleanReply))
    : '';

  // Allow true silence (`r === ""`) whenever Mi performs a physical action or structured intent!
  if (!cleanedReply && action === 'none' && parsedDir.intent === 'none') {
    return null;
  }

  return {
    thought,
    mood,
    action,
    target,
    memory,
    reply: cleanedReply,
    ...(parsedDir.expr ? { directiveExpr: parsedDir.expr } : {}),
    ...(parsedDir.intent !== 'none' ? { directiveIntent: parsedDir.intent } : {}),
  };
}

/**
 * Fallback wrapper for Attempt 2 retries when the Native LLM responds with clean natural
 * prose instead of JSON: strips `<think>...</think>` tags, code fences, and special tokens,
 * and returns a valid `CognitivePacket` with `action: 'none', target: 'none'`.
 */
export function buildPlainTextCognitivePacket(
  rawText: string,
  fallbackMood?: string,
): CognitivePacket | null {
  if (!rawText || typeof rawText !== 'string') return null;
  let stripped = stripLocalLlmSpecialTokens(stripThinkTags(rawText))
    .replace(/```(?:json)?/gi, ' ')
    .replace(/```/g, ' ')
    .replace(/[\r\n]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  if (!stripped) return null;

  const partialReplyMatch = stripped.match(/"(?:r|reply)"\s*:\s*"([^"]+)"/i);
  if (partialReplyMatch?.[1]) {
    stripped = partialReplyMatch[1].trim();
  } else if (stripped.startsWith('{') && (stripped.includes('"thought"') || stripped.includes('"th"'))) {
    return null;
  }

  const parsedDir = parseSlot1Directives(stripped.slice(0, 260));
  const cleanedReply = normalizeMiVoiceReply(cleanOfflineLlmSpeech(parsedDir.cleanReply));
  if (!cleanedReply || cleanedReply.length < 2) return null;

  return {
    thought: '',
    mood: normalizeMood(fallbackMood),
    action: 'none',
    target: 'none',
    memory: '',
    reply: cleanedReply,
    ...(parsedDir.expr ? { directiveExpr: parsedDir.expr } : {}),
    ...(parsedDir.intent !== 'none' ? { directiveIntent: parsedDir.intent } : {}),
  };
}

/**
 * Subtle italic Quiet Log stage description when Mi chooses true silence (`r === ""`)
 * paired with a physical action.
 */
export function formatSilentActionStageLine(
  action: CognitiveAction,
  target: CognitiveTarget,
): string {
  const targetLabel =
    target === 'none'
      ? ''
      : target === 'ground'
        ? 'the paper floor'
        : `the ${target}`;

  switch (action) {
    case 'walk_to':
      return targetLabel ? `mi walked over to ${targetLabel}` : 'mi walked a few steps';
    case 'look_at':
      return targetLabel ? `mi glanced at ${targetLabel}` : 'mi looked around quietly';
    case 'sit_on':
      return 'mi sat down on the bench';
    case 'wind_carousel':
      return 'mi wound the wooden carousel';
    case 'inspect_canvas':
      return target === 'ground'
        ? 'mi leaned down to look at the floor sketch'
        : 'mi leaned in to inspect the easel';
    case 'play_ball':
      return 'mi nudged the ball across the clearing';
    case 'remember_fact':
      return 'mi tucked a quiet note into memory';
    case 'write_note':
      return target === 'mailbox'
        ? 'mi slipped a small note into the mailbox'
        : 'mi jotted a quiet note down';
    case 'none':
    default:
      return 'mi stayed quiet for a moment';
  }
}

/**
 * Yumi's embodied speech pacing beat (ms) between triggering physical action/expression
 * and starting the floating speech bubble.
 */
export function computeMiSpeechBeatMs(
  reply: string,
  mood: CompanionMood | CognitiveMood,
): number {
  const trimmed = (reply ?? '').trim();
  if (
    trimmed.startsWith('...') ||
    trimmed.startsWith('…') ||
    mood === 'shy' ||
    mood === 'sleepy' ||
    mood === 'pouty' ||
    mood === 'annoyed'
  ) {
    return 760;
  }
  return 380;
}

/**
 * Detects whether a reply starts with a hesitant ellipsis followed by words
 * (e.g., `"...oh. you're here."`) so the floating bubble can hold `"..."` for 550ms first.
 */
export function splitLeadingEllipsisBeat(reply: string): {
  hasLeadingEllipsis: boolean;
  ellipsisPrefix: string;
  restText: string;
  fullText: string;
} {
  const trimmed = (reply ?? '').trim();
  const match = trimmed.match(/^(\.{3}|…)\s*(.+)$/);
  if (match && match[2].trim().length > 0) {
    return {
      hasLeadingEllipsis: true,
      ellipsisPrefix: '...',
      restText: match[2],
      fullText: trimmed,
    };
  }
  return {
    hasLeadingEllipsis: false,
    ellipsisPrefix: '',
    restText: trimmed,
    fullText: trimmed,
  };
}

export function mapCognitiveMoodToCompanion(mood: CognitiveMood): {
  mood: CompanionMood;
  gesture: CompanionGesture;
} {
  switch (mood) {
    case 'happy':
      return { mood: 'happy', gesture: 'none' };
    case 'shy':
      return { mood: 'curious', gesture: 'tilt' };
    case 'curious':
      return { mood: 'curious', gesture: 'tilt' };
    case 'cozy':
      return { mood: 'happy', gesture: 'none' };
    case 'sleepy':
      return { mood: 'sleepy', gesture: 'none' };
    case 'pouty':
      return { mood: 'annoyed', gesture: 'none' };
    case 'excited':
      return { mood: 'happy', gesture: 'hop' };
  }
}

export interface CognitiveExecutionPlan {
  mood: CompanionMood;
  cognitiveMood: CognitiveMood;
  gesture: CompanionGesture;
  thought: string;
  memoryToAdd: string | null;
  diaryNoteToAdd: string | null;
  stepsBeforeSpeak: ActionStep[];
  reply: string;
  silentActionStageLine: string | null;
  windCarousel: boolean;
  playBall: boolean;
  inspectCanvasTarget: 'easel' | 'floor' | null;
  directiveExpr: MiExpressionPresetId | null;
  directiveIntent: Slot1DirectiveIntent;
}

function cognitiveTargetToMoveTarget(target: CognitiveTarget): string | null {
  switch (target) {
    case 'none':
      return null;
    case 'ground':
      return 'floor';
    case 'gazebo':
      return 'bench';
    default:
      return target;
  }
}

function cognitiveTargetToLookTarget(target: CognitiveTarget): string {
  switch (target) {
    case 'none':
      return 'survey_world';
    case 'ground':
      return 'scan_floor';
    case 'gazebo':
      return 'bench';
    default:
      return target;
  }
}

/**
 * Converts a parsed `CognitivePacket` into concrete 3D `ActionStep[]`, mood, private thought,
 * memory/note mutations, silent-action stage line, and world-trigger flags for `actionRunner`.
 */
export function cognitivePacketToExecutionPlan(
  packet: CognitivePacket,
  options: { allowWorldActions?: boolean } = {},
): CognitiveExecutionPlan {
  const allowWorldActions = options.allowWorldActions !== false;
  const mapped = mapCognitiveMoodToCompanion(packet.mood);
  const stepsBeforeSpeak: ActionStep[] = [];
  let windCarousel = false;
  let playBall = false;
  let inspectCanvasTarget: 'easel' | 'floor' | null = null;
  let memoryToAdd: string | null = packet.memory ? packet.memory : null;
  let diaryNoteToAdd: string | null = null;

  if (allowWorldActions) {
    switch (packet.action) {
      case 'walk_to': {
        const moveTarget = cognitiveTargetToMoveTarget(packet.target);
        if (moveTarget) {
          stepsBeforeSpeak.push({ type: 'move_to', target: moveTarget });
          stepsBeforeSpeak.push({
            type: 'look_at',
            target: cognitiveTargetToLookTarget(packet.target),
            ms: 600,
          });
        }
        break;
      }
      case 'look_at': {
        stepsBeforeSpeak.push({
          type: 'look_at',
          target: cognitiveTargetToLookTarget(packet.target),
          ms: 850,
        });
        break;
      }
      case 'sit_on': {
        stepsBeforeSpeak.push({ type: 'move_to', target: 'bench' });
        stepsBeforeSpeak.push({ type: 'emote', emotion: mapped.mood, gesture: 'sit' });
        break;
      }
      case 'wind_carousel': {
        windCarousel = true;
        break;
      }
      case 'inspect_canvas': {
        const surface: 'easel' | 'floor' = packet.target === 'ground' ? 'floor' : 'easel';
        inspectCanvasTarget = surface;
        stepsBeforeSpeak.push({ type: 'move_to', target: surface });
        stepsBeforeSpeak.push({
          type: 'look_at',
          target: surface === 'floor' ? 'scan_floor' : 'easel',
          ms: 700,
        });
        break;
      }
      case 'play_ball': {
        playBall = true;
        break;
      }
      case 'remember_fact': {
        if (packet.memory) {
          memoryToAdd = packet.memory;
        }
        break;
      }
      case 'write_note': {
        const noteText = (packet.memory || packet.thought || packet.reply).slice(0, 90);
        if (noteText) {
          diaryNoteToAdd = noteText;
          if (packet.target === 'mailbox') {
            stepsBeforeSpeak.push({ type: 'write_mailbox_note', note: noteText });
          }
        }
        break;
      }
      case 'none':
      default:
        break;
    }
  }

  const silentActionStageLine =
    !packet.reply && packet.action !== 'none'
      ? formatSilentActionStageLine(packet.action, packet.target)
      : null;

  return {
    mood: mapped.mood,
    cognitiveMood: packet.mood,
    gesture: mapped.gesture,
    thought: packet.thought,
    memoryToAdd,
    diaryNoteToAdd,
    stepsBeforeSpeak,
    reply: packet.reply,
    silentActionStageLine,
    windCarousel,
    playBall,
    inspectCanvasTarget,
    directiveExpr: packet.directiveExpr ?? null,
    directiveIntent: packet.directiveIntent ?? 'none',
  };
}
