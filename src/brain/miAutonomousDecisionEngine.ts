/**
 * LLM-Driven Autonomous Decision Engine (`miAutonomousDecisionEngine.ts`)
 * -----------------------------------------------------------------------
 * Every 30–60s when Mi is idle and Slot 1 LLM is loaded & free (never during
 * user chat, typing, active hugs, or dialog prompts), runs a compact stateless
 * one-shot decision tick (`runNativeLlmOneShot`) grounded in the Live Sensory
 * & World Packet.
 *
 * Pure helpers (`parseAutonomousDecisionOutput`, `buildAutonomousDecisionPrompts`,
 * `shouldAllowProactiveSpeech`) are DOM-free and unit-tested.
 */

import { miConfigRef } from '../config/miTuneConfig';
import type { MiExpressionPresetId } from '../character/miExpressionRig';
import {
  scrubBareAndInlineEnumTokens,
  stripLiteRtThoughtPreserveLines,
} from './miLiteRtLlmBridge';
import { miNativeLlm, runNativeLlmOneShot } from './miNativeLlm';
import {
  POST_CHAT_REFLECTION_PAUSE_MS,
  shouldPauseBackgroundAfterChat,
} from './miReflectionEngine';
import { collectLiveSensoryPacket } from './miSensoryCollector';
import { normalizeSlot1ExpressionPreset } from './miSlot1Directives';

export const AUTONOMOUS_DECISION_ACTIONS = [
  'roam',
  'sketch_ground',
  'sketch_easel',
  'offer_hug',
  'invite_ball',
  'sit_bench',
  'sit_picnic',
  'admire_user_drawing',
  'visit_chimes',
  'visit_carousel',
  'wave_user',
  'rest_sleep',
  'keep_distance',
  'stay_quiet',
] as const;

export type AutonomousDecisionAction = (typeof AUTONOMOUS_DECISION_ACTIONS)[number];

export interface ParsedAutonomousDecision {
  action: AutonomousDecisionAction;
  expr: MiExpressionPresetId | null;
  thought: string | null;
  say: string | null;
}

export const PROACTIVE_SPEECH_COOLDOWN_MS = 60_000;
export const POST_CHAT_DECISION_PAUSE_MS = POST_CHAT_REFLECTION_PAUSE_MS;

const ACTION_ALIASES: Record<string, AutonomousDecisionAction> = {
  roam: 'roam',
  wander: 'roam',
  walk: 'roam',
  explore: 'roam',
  sketch_ground: 'sketch_ground',
  draw_ground: 'sketch_ground',
  draw_floor: 'sketch_ground',
  draw_nearby: 'sketch_ground',
  sketch_easel: 'sketch_easel',
  draw_easel: 'sketch_easel',
  easel: 'sketch_easel',
  offer_hug: 'offer_hug',
  hug: 'offer_hug',
  hug_user: 'offer_hug',
  invite_ball: 'invite_ball',
  play_ball: 'invite_ball',
  ball: 'invite_ball',
  kick_ball: 'invite_ball',
  sit_bench: 'sit_bench',
  bench: 'sit_bench',
  sit_picnic: 'sit_picnic',
  picnic: 'sit_picnic',
  sit_together: 'sit_picnic',
  admire_user_drawing: 'admire_user_drawing',
  show_drawing: 'admire_user_drawing',
  admire_drawing: 'admire_user_drawing',
  visit_chimes: 'visit_chimes',
  chimes: 'visit_chimes',
  wind_chimes: 'visit_chimes',
  visit_carousel: 'visit_carousel',
  carousel: 'visit_carousel',
  wave_user: 'wave_user',
  wave: 'wave_user',
  rest_sleep: 'rest_sleep',
  rest: 'rest_sleep',
  sleep: 'rest_sleep',
  nap: 'rest_sleep',
  keep_distance: 'keep_distance',
  step_back: 'keep_distance',
  avoid: 'keep_distance',
  stay_quiet: 'stay_quiet',
  quiet: 'stay_quiet',
  idle: 'stay_quiet',
  none: 'stay_quiet',
};

export function normalizeAutonomousDecisionAction(raw: string): AutonomousDecisionAction | null {
  const key = raw
    .trim()
    .toLowerCase()
    .replace(/^["'`[\]()]+|["'`[\]().,!?]+$/g, '')
    .replace(/[\s-]+/g, '_');
  if (!key) return null;
  if (ACTION_ALIASES[key]) return ACTION_ALIASES[key];
  for (const candidate of AUTONOMOUS_DECISION_ACTIONS) {
    if (key.includes(candidate)) return candidate;
  }
  return null;
}

function cleanOptionalText(raw: string, maxLen: number): string | null {
  const scrubbed = scrubBareAndInlineEnumTokens(raw);
  const cleaned = scrubbed
    .replace(/^["'`]+|["'`]+$/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned) return null;
  if (/^(none|null|n\/a|skip|silent|quiet|-)$/i.test(cleaned)) return null;
  return cleaned.length > maxLen ? `${cleaned.slice(0, maxLen - 1)}…` : cleaned;
}

/**
 * Pure parser for Slot 1 Autonomous Decision Tick output:
 *   ACTION: sketch_easel
 *   EXPR: sparkle_wonder
 *   THOUGHT: the golden light makes me want to paint a tiny cloud
 *   SAY: none
 */
export function parseAutonomousDecisionOutput(rawText: string): ParsedAutonomousDecision | null {
  const cleaned = stripLiteRtThoughtPreserveLines(String(rawText ?? '')).trim();
  if (!cleaned) return null;

  let action: AutonomousDecisionAction | null = null;
  let expr: MiExpressionPresetId | null = null;
  let thought: string | null = null;
  let say: string | null = null;

  for (const rawLine of cleaned.split('\n')) {
    const line = rawLine.trim();
    if (!line) continue;

    const actionMatch = line.match(/^ACTION\s*:\s*(.*)$/i);
    if (actionMatch) {
      const normalized = normalizeAutonomousDecisionAction(actionMatch[1]);
      if (normalized) action = normalized;
      continue;
    }

    const exprMatch = line.match(/^EXPR\s*:\s*(.*)$/i);
    if (exprMatch) {
      const normalized = normalizeSlot1ExpressionPreset(exprMatch[1]);
      if (normalized) expr = normalized;
      continue;
    }

    const thoughtMatch = line.match(/^THOUGHT\s*:\s*(.*)$/i);
    if (thoughtMatch) {
      const val = cleanOptionalText(thoughtMatch[1], 140);
      if (val) thought = val;
      continue;
    }

    const sayMatch = line.match(/^SAY\s*:\s*(.*)$/i);
    if (sayMatch) {
      const val = cleanOptionalText(sayMatch[1], 110);
      if (val) say = val;
      continue;
    }
  }

  if (!action) {
    // Soft fallback: scan raw text for any recognizable action keyword; default to stay_quiet if thought exists
    const inferred = normalizeAutonomousDecisionAction(cleaned);
    if (inferred) {
      action = inferred;
    } else if (thought) {
      action = 'stay_quiet';
    } else {
      return null;
    }
  }

  return { action, expr, thought, say };
}

/**
 * Strict cooldown gate so autonomous idle speech stays natural and never chatty.
 */
export function shouldAllowProactiveSpeech(
  lastProactiveSpeechAtMs: number,
  nowMs: number,
  cooldownMs = PROACTIVE_SPEECH_COOLDOWN_MS,
): boolean {
  if (lastProactiveSpeechAtMs <= 0) return true;
  return nowMs - lastProactiveSpeechAtMs >= cooldownMs;
}

export const AUTONOMOUS_DECISION_SYSTEM_PROMPT = [
  'You are Mi choosing what to do next by yourself in your 30m paper sketchbook meadow.',
  'Pick ONE natural action grounded in your live mood, nearby props, and friend presence.',
  'Reply ONLY with these 4 flat lines (no markdown, no JSON):',
  'ACTION: roam | sketch_ground | sketch_easel | offer_hug | invite_ball | sit_bench | sit_picnic | admire_user_drawing | visit_chimes | visit_carousel | wave_user | rest_sleep | keep_distance | stay_quiet',
  'EXPR: gentle_smile | happy | shy | pouty | playful | curious | sleepy | surprised | affectionate',
  'THOUGHT: <short private reason, max 14 words>',
  'SAY: <optional brief lowercase remark max 14 words, or none>',
].join('\n');

export function buildAutonomousDecisionPrompts(sensoryPacketText: string): {
  systemPrompt: string;
  prompt: string;
} {
  return {
    systemPrompt: AUTONOMOUS_DECISION_SYSTEM_PROMPT,
    prompt: `${sensoryPacketText}\nChoose your next meadow action now.`,
  };
}

/**
 * Runs a single non-blocking stateless Slot 1 one-shot autonomous decision tick.
 * Pauses for at least 25s after any user chat turn (`POST_CHAT_DECISION_PAUSE_MS`) and
 * returns `null` if the toggle is off, Slot 1 is unloaded, NPU is busy/skipped, or output is empty,
 * allowing `miAutonomousLife` to fall back seamlessly to the rule/GRU `miAgencyEngine`.
 */
export async function requestLlmAutonomousDecision(
  nowMs = Date.now(),
  lastUserChatAtMs = 0,
): Promise<{ decision: ParsedAutonomousDecision; backend: string } | null> {
  if (!miConfigRef.current.brain.llmAutonomousDecisions) return null;
  if (shouldPauseBackgroundAfterChat(lastUserChatAtMs, nowMs, POST_CHAT_DECISION_PAUSE_MS)) {
    return null;
  }
  if (!miNativeLlm.isReady() || miNativeLlm.isChatInProgress() || miNativeLlm.isBusy()) {
    return null;
  }

  const sensory = collectLiveSensoryPacket({
    queryText: 'what should i do next in the meadow',
    nowMs,
  });
  const prompts = buildAutonomousDecisionPrompts(sensory.text);

  const res = await runNativeLlmOneShot({
    systemPrompt: prompts.systemPrompt,
    prompt: prompts.prompt,
    temperature: 0.72,
    maxTokens: 96,
  });
  if (!res.ok || res.skipped || !res.text) return null;

  const decision = parseAutonomousDecisionOutput(res.text);
  if (!decision) return null;

  return {
    decision,
    backend: res.backend ?? miNativeLlm.getActiveBackendLabel(),
  };
}
