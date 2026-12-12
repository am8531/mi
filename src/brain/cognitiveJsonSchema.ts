import type { ActionStep, CompanionGesture, CompanionMood } from '../types';
import {
  cleanOfflineLlmSpeech,
  stripLocalLlmSpecialTokens,
  type VoiceChatMessage,
  type VoiceExchangeTurn,
} from './voicePromptAndParser';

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
}

/**
 * Strict JSON Schema used by `@huggingface/transformers-structured-output` in Web Preview
 * and documented for single-pass structured cognition.
 */
export const COGNITIVE_JSON_SCHEMA = {
  type: 'object',
  properties: {
    thought: { type: 'string' },
    mood: {
      type: 'string',
      enum: [...COGNITIVE_MOODS],
    },
    action: {
      type: 'string',
      enum: [...COGNITIVE_ACTIONS],
    },
    target: {
      type: 'string',
      enum: [...COGNITIVE_TARGETS],
    },
    memory: { type: 'string' },
    reply: { type: 'string' },
  },
  required: ['thought', 'mood', 'action', 'target', 'memory', 'reply'],
  additionalProperties: false,
};

/**
 * Strict, universally compatible GBNF grammar for native `llama.cpp` inference.
 * Guarantees 100% valid single-pass JSON with exact keys and enum values (zero prose or code fences).
 */
export const COGNITIVE_GBNF_GRAMMAR = [
  'root ::= "{" ws "\\"thought\\"" ws ":" ws shortstring "," ws "\\"mood\\"" ws ":" ws mood "," ws "\\"action\\"" ws ":" ws action "," ws "\\"target\\"" ws ":" ws target "," ws "\\"memory\\"" ws ":" ws shortstring "," ws "\\"reply\\"" ws ":" ws replystring ws "}"',
  'mood ::= "\\"happy\\"" | "\\"shy\\"" | "\\"curious\\"" | "\\"cozy\\"" | "\\"sleepy\\"" | "\\"pouty\\"" | "\\"excited\\""',
  'action ::= "\\"none\\"" | "\\"walk_to\\"" | "\\"look_at\\"" | "\\"sit_on\\"" | "\\"wind_carousel\\"" | "\\"inspect_canvas\\"" | "\\"play_ball\\"" | "\\"remember_fact\\"" | "\\"write_note\\""',
  'target ::= "\\"none\\"" | "\\"easel\\"" | "\\"ground\\"" | "\\"carousel\\"" | "\\"bench\\"" | "\\"gazebo\\"" | "\\"puddle\\"" | "\\"garden\\"" | "\\"tree\\"" | "\\"ball\\"" | "\\"mailbox\\""',
  'shortstring ::= "\\"" char* "\\""',
  'replystring ::= "\\"" char+ "\\""',
  'char ::= [^"\\\\\\x7F\\x00-\\x1F] | "\\\\" (["\\\\/bfnrt])',
  'ws ::= [ \\t\\n]*',
].join('\n');

export const COGNITIVE_SYSTEM_PROMPT = [
  'You are Mi, a cute, shy girl living on a cozy paper sketchbook island.',
  'Reply with ONE strict JSON object with keys: thought, mood, action, target, memory, reply.',
  'Rules:',
  '- thought: short private inner thought (under 15 words).',
  '- mood: happy | shy | curious | cozy | sleepy | pouty | excited.',
  '- action: none | walk_to | look_at | sit_on | wind_carousel | inspect_canvas | play_ball | remember_fact | write_note.',
  '- target: none | easel | ground | carousel | bench | gazebo | puddle | garden | tree | ball | mailbox.',
  '- memory: 1 short fact to remember, or "" if nothing new.',
  '- reply: 1 short warm in-character sentence (under 18 words) grounded ONLY in Fact. Never invent objects or introduce yourself.',
].join('\n');

export interface CognitivePromptInput {
  verifiedFact: string;
  userMessage: string;
  mood?: string;
  recentExchanges?: ReadonlyArray<VoiceExchangeTurn> | null;
  mode?: 'inspect' | 'chat';
}

function sanitizeLine(value: string, maxChars: number): string {
  const cleaned = value
    .replace(/[\r\n]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return cleaned.length <= maxChars ? cleaned : cleaned.slice(0, maxChars).trim();
}

export function buildCognitiveMessages(input: CognitivePromptInput): VoiceChatMessage[] {
  const fact = sanitizeLine(
    input.verifiedFact || 'The quiet paper courtyard is around me right now.',
    260,
  );
  const userMsg = sanitizeLine(input.userMessage || 'hi', 140);
  const messages: VoiceChatMessage[] = [
    { role: 'system', content: COGNITIVE_SYSTEM_PROMPT },
  ];

  if (input.mode !== 'inspect' && Array.isArray(input.recentExchanges) && input.recentExchanges.length > 0) {
    const recent = input.recentExchanges.slice(-2);
    for (const ex of recent) {
      const u = sanitizeLine(ex.user, 80);
      const a = sanitizeLine(ex.assistant, 90);
      if (u && a) {
        messages.push({ role: 'user', content: u });
        messages.push({ role: 'assistant', content: a });
      }
    }
  }

  const moodHint = input.mood ? `\nCurrent mood: ${sanitizeLine(input.mood, 24)}` : '';
  messages.push({
    role: 'user',
    content: `Fact: ${fact}${moodHint}\nUser: ${userMsg}\nReturn JSON only:`,
  });
  return messages;
}

function clampString(val: unknown, maxChars: number): string {
  if (typeof val !== 'string') return '';
  const cleaned = stripLocalLlmSpecialTokens(val)
    .replace(/[\r\n]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned) return '';
  return cleaned.length <= maxChars ? cleaned : cleaned.slice(0, maxChars).trim();
}

function normalizeMood(val: unknown): CognitiveMood {
  const s = typeof val === 'string' ? val.trim().toLowerCase() : '';
  if ((COGNITIVE_MOODS as readonly string[]).includes(s)) {
    return s as CognitiveMood;
  }
  if (s === 'sad' || s === 'annoyed' || s === 'grumpy') return 'pouty';
  if (s === 'focused' || s === 'neutral' || s === 'surprised') return 'curious';
  if (s === 'calm' || s === 'warm' || s === 'content') return 'cozy';
  return 'curious';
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
 * Safely parses a single-pass JSON cognitive packet from native llama.cpp or Web structured output.
 * Handles markdown fences, special tokens, and trailing text, returning `null` if no valid packet
 * with a non-empty reply can be recovered.
 */
export function parseCognitiveJsonPacket(rawText: string): CognitivePacket | null {
  if (!rawText || typeof rawText !== 'string') return null;

  let stripped = stripLocalLlmSpecialTokens(rawText).trim();
  if (!stripped) return null;

  // Strip optional markdown code fences
  const fenced = stripped.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced?.[1]) {
    stripped = fenced[1].trim();
  }

  const firstBrace = stripped.indexOf('{');
  const lastBrace = stripped.lastIndexOf('}');
  if (firstBrace === -1 || lastBrace <= firstBrace) return null;

  const jsonSlice = stripped.slice(firstBrace, lastBrace + 1);
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonSlice);
  } catch {
    return null;
  }

  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
  const obj = parsed as Record<string, unknown>;

  const rawReply = clampString(obj.reply, 160);
  const cleanedReply = cleanOfflineLlmSpeech(rawReply);
  if (!cleanedReply) return null;

  const thought = clampString(obj.thought, 110);
  const mood = normalizeMood(obj.mood);
  const action = normalizeAction(obj.action);
  const target = normalizeTarget(obj.target);
  const rawMemory = clampString(obj.memory, 120);
  const memory =
    rawMemory.toLowerCase() === 'none' || rawMemory.toLowerCase() === 'null'
      ? ''
      : rawMemory;

  return {
    thought,
    mood,
    action,
    target,
    memory,
    reply: cleanedReply,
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
  windCarousel: boolean;
  playBall: boolean;
  inspectCanvasTarget: 'easel' | 'floor' | null;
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
 * memory/note mutations, and world-trigger flags for `actionRunner`.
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

  return {
    mood: mapped.mood,
    cognitiveMood: packet.mood,
    gesture: mapped.gesture,
    thought: packet.thought,
    memoryToAdd,
    diaryNoteToAdd,
    stepsBeforeSpeak,
    reply: packet.reply,
    windCarousel,
    playBall,
    inspectCanvasTarget,
  };
}
