/**
 * Structured Action & Expression Directives for Slot 1 (`miSlot1Directives.ts`)
 * -----------------------------------------------------------------------------
 * Allows Slot 1 LLM to emit optional compact inline directive tags at the start
 * of her reply:
 *   `[expr:<preset>] [intent:<none|hug_user|wave_user|sit_together|follow_user|show_drawing|draw_nearby|play_ball|keep_distance>]`
 *
 * Parses and ALWAYS strips all `[expr:...]` / `[intent:...]` brackets cleanly
 * before displaying text in Mi's speech bubble or Quiet Log.
 */

import type { MiExpressionPresetId } from '../character/miExpressionRig';

export const SLOT1_INTENTS = [
  'none',
  'hug_user',
  'offer_hug',
  'wave_user',
  'sit_together',
  'follow_user',
  'show_drawing',
  'draw_nearby',
  'sketch_easel',
  'play_ball',
  'visit_chimes',
  'visit_carousel',
  'keep_distance',
  'rest',
] as const;

export type Slot1DirectiveIntent = (typeof SLOT1_INTENTS)[number];

export interface ParsedSlot1Directives {
  expr: MiExpressionPresetId | null;
  intent: Slot1DirectiveIntent;
  cleanReply: string;
  hadDirectives: boolean;
}

/**
 * Concise Slot 1 prompt addendum instructing optional inline directive tags.
 */
export const SLOT1_DIRECTIVE_PROMPT_INSTRUCTION =
  'Optional compact tags at start of "r": [expr:<preset>] [intent:<none|hug_user|offer_hug|wave_user|sit_together|follow_user|show_drawing|draw_nearby|sketch_easel|play_ball|visit_chimes|visit_carousel|keep_distance|rest>].';

const VALID_EXPRESSION_PRESETS: ReadonlySet<MiExpressionPresetId> = new Set([
  'neutral',
  'gentle_smile',
  'soft_content',
  'cozy_warm',
  'beaming_joy',
  'giggling_squint',
  'adore_brief',
  'curious_headtilt',
  'fascinated_sparkle',
  'pondering_hmm',
  'teasing_wink',
  'playful_spark',
  'scheming_grin',
  'smug_cat',
  'cheeky_blep',
  'dramatic_gasp',
  'shy_avert',
  'flustered_blush',
  'embarrassed_hide',
  'pouty_cheeks',
  'huffy_glare',
  'tsundere_avert',
  'startled_pinprick',
  'awkward_sweat',
  'sleepy_heavy',
  'daydreaming',
  'lonely_wistful',
  'touched_teary',
  'proud_puff',
  'zen_peaceful',
]);

// Friendly aliases Slot 1 models may emit (e.g. EXPR: curious_tilt, EXPR: hug_bliss, [expr:playful_wink])
const EXPR_ALIASES: Record<string, MiExpressionPresetId> = {
  neutral_calm: 'neutral',
  calm: 'neutral',
  smile: 'gentle_smile',
  happy: 'gentle_smile',
  joy: 'beaming_joy',
  joyful: 'beaming_joy',
  warm: 'cozy_warm',
  cozy: 'cozy_warm',
  affectionate_melt: 'cozy_warm',
  hug_bliss: 'adore_brief',
  curious: 'curious_headtilt',
  curious_tilt: 'curious_headtilt',
  sparkle: 'fascinated_sparkle',
  sparkle_wonder: 'fascinated_sparkle',
  thinking: 'pondering_hmm',
  wink: 'teasing_wink',
  playful_wink: 'teasing_wink',
  smug: 'smug_cat',
  teasing_smug: 'smug_cat',
  mischievous: 'scheming_grin',
  mischievous_grin: 'scheming_grin',
  shy: 'shy_avert',
  blush: 'flustered_blush',
  blush_shy: 'flustered_blush',
  flustered: 'flustered_blush',
  embarrassed: 'embarrassed_hide',
  embarrassed_squint: 'embarrassed_hide',
  pouty: 'pouty_cheeks',
  annoyed: 'huffy_glare',
  mild_annoyed: 'huffy_glare',
  tsundere: 'tsundere_avert',
  grumpy: 'huffy_glare',
  grumpy_glare: 'huffy_glare',
  mad: 'huffy_glare',
  startled: 'startled_pinprick',
  startled_wide: 'startled_pinprick',
  surprised: 'dramatic_gasp',
  surprised_o: 'dramatic_gasp',
  sleepy: 'sleepy_heavy',
  sleepy_drowsy: 'sleepy_heavy',
  sleepy_blink: 'sleepy_heavy',
  tired: 'sleepy_heavy',
  dreamy: 'daydreaming',
  lonely: 'lonely_wistful',
  wistful: 'lonely_wistful',
  teary: 'touched_teary',
  touched: 'touched_teary',
  proud: 'proud_puff',
  proud_beam: 'proud_puff',
  peaceful: 'zen_peaceful',
};

const VALID_INTENTS_SET: ReadonlySet<string> = new Set(SLOT1_INTENTS);

const INTENT_ALIASES: Record<string, Slot1DirectiveIntent> = {
  hug: 'hug_user',
  embrace: 'hug_user',
  ask_hug: 'offer_hug',
  open_arms: 'offer_hug',
  wave: 'wave_user',
  greet: 'wave_user',
  sit: 'sit_together',
  sit_bench: 'sit_together',
  sit_picnic: 'sit_together',
  follow: 'follow_user',
  walk_with: 'follow_user',
  show_sketch: 'show_drawing',
  admire_user_drawing: 'show_drawing',
  draw: 'draw_nearby',
  sketch_here: 'draw_nearby',
  sketch_ground: 'draw_nearby',
  easel: 'sketch_easel',
  draw_easel: 'sketch_easel',
  ball: 'play_ball',
  kick_ball: 'play_ball',
  invite_ball: 'play_ball',
  chimes: 'visit_chimes',
  play_chimes: 'visit_chimes',
  carousel: 'visit_carousel',
  wind_carousel: 'visit_carousel',
  back_off: 'keep_distance',
  distance: 'keep_distance',
  rest_sleep: 'rest',
  nap: 'rest',
  sleep: 'rest',
};

export function normalizeSlot1ExpressionPreset(raw: string | null | undefined): MiExpressionPresetId | null {
  if (!raw) return null;
  const key = raw
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '_')
    .replace(/[^a-z_]/g, '');
  if (!key) return null;
  if (VALID_EXPRESSION_PRESETS.has(key as MiExpressionPresetId)) {
    return key as MiExpressionPresetId;
  }
  return EXPR_ALIASES[key] ?? null;
}

export function normalizeSlot1Intent(raw: string | null | undefined): Slot1DirectiveIntent {
  if (!raw) return 'none';
  const key = raw
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '_')
    .replace(/[^a-z_]/g, '');
  if (!key) return 'none';
  if (VALID_INTENTS_SET.has(key)) {
    return key as Slot1DirectiveIntent;
  }
  return INTENT_ALIASES[key] ?? 'none';
}

const DIRECTIVE_TAG_REGEX = /\[\s*(expr|expression|intent|action)\s*[:=]\s*([^\]]+?)\s*\]/gi;

/**
 * Strips any `[expr:...]` / `[intent:...]` tags from raw reply text without leaking brackets.
 */
export function stripSlot1DirectiveTags(rawReply: string): string {
  if (!rawReply || typeof rawReply !== 'string') return '';
  return rawReply
    .replace(DIRECTIVE_TAG_REGEX, ' ')
    .replace(/^\s*[,;:-]+\s*/, '')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Extracts structured `expr` and `intent` directives and returns bracket-free `cleanReply`.
 */
export function parseSlot1Directives(rawReply: string): ParsedSlot1Directives {
  if (!rawReply || typeof rawReply !== 'string') {
    return {
      expr: null,
      intent: 'none',
      cleanReply: '',
      hadDirectives: false,
    };
  }

  let expr: MiExpressionPresetId | null = null;
  let intent: Slot1DirectiveIntent = 'none';
  let hadDirectives = false;

  DIRECTIVE_TAG_REGEX.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = DIRECTIVE_TAG_REGEX.exec(rawReply)) !== null) {
    hadDirectives = true;
    const tag = match[1].toLowerCase();
    const val = match[2];
    if (tag === 'expr' || tag === 'expression') {
      const parsedExpr = normalizeSlot1ExpressionPreset(val);
      if (parsedExpr) expr = parsedExpr;
    } else if (tag === 'intent' || tag === 'action') {
      const parsedIntent = normalizeSlot1Intent(val);
      if (parsedIntent !== 'none') intent = parsedIntent;
    }
  }

  const cleanReply = stripSlot1DirectiveTags(rawReply);
  return {
    expr,
    intent,
    cleanReply,
    hadDirectives,
  };
}
