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
  'come_here',
  'hug_user',
  'offer_hug',
  'wave_user',
  'sit_together',
  'follow_user',
  'show_drawing',
  'draw_nearby',
  'draw_ground',
  'sketch_easel',
  'play_ball',
  'visit_chimes',
  'visit_carousel',
  'water_flowers',
  'look_mirror',
  'check_mailbox',
  'play_cups',
  'play_blocks',
  'keep_distance',
  'rest',
] as const;

export type Slot1DirectiveIntent = (typeof SLOT1_INTENTS)[number];

/**
 * Exact 16 actions advertised in `LITERT_MI_SYSTEM_PROMPT` — every entry MUST map 1-to-1
 * to an executable branch in `miAutonomousLife.executeSlot1DirectiveIntent`.
 */
export const SLOT1_PROMPT_ACTIONS = [
  'none',
  'come_here',
  'hug_user',
  'sit_together',
  'sketch_easel',
  'draw_ground',
  'show_drawing',
  'play_ball',
  'visit_carousel',
  'water_flowers',
  'look_mirror',
  'check_mailbox',
  'play_cups',
  'play_blocks',
  'wave_user',
  'rest',
] as const;

export type Slot1PromptAction = (typeof SLOT1_PROMPT_ACTIONS)[number];

export const SLOT1_ACTION_EXECUTION_PARITY: Record<
  Slot1PromptAction,
  { handler: string; label: string; interruptsIdle: boolean }
> = {
  none: { handler: 'noop', label: 'staying nearby', interruptsIdle: false },
  come_here: { handler: 'runWalkAlongsideUser|runComeToCamera', label: 'coming over to you', interruptsIdle: true },
  hug_user: { handler: 'requestAvatarHug|mi_offer_hug|runComeToCamera', label: 'hugging you', interruptsIdle: true },
  sit_together: { handler: 'mi_join_sit|sit_bench', label: 'sitting together', interruptsIdle: true },
  sketch_easel: { handler: 'auto_draw_easel', label: 'drawing at the easel', interruptsIdle: true },
  draw_ground: { handler: 'auto_draw_floor', label: 'drawing on the ground', interruptsIdle: true },
  show_drawing: { handler: 'mi_show_drawing', label: 'showing drawing', interruptsIdle: true },
  play_ball: { handler: 'mi_invite_ball', label: 'playing with the ball', interruptsIdle: true },
  visit_carousel: { handler: 'spin_carousel_watch', label: 'winding the carousel', interruptsIdle: true },
  water_flowers: { handler: 'executeCarouselAction(admire_crayon_garden)|triggerWaterFlowers', label: 'watering the flowers', interruptsIdle: true },
  look_mirror: { handler: 'executeCarouselAction(inspect_mirror)', label: 'checking the mirror', interruptsIdle: true },
  check_mailbox: { handler: 'executeCarouselAction(check_mailbox)', label: 'checking the mailbox', interruptsIdle: true },
  play_cups: { handler: 'executeCarouselAction(play_shell_cups)', label: 'playing the shell cups', interruptsIdle: true },
  play_blocks: { handler: 'executeCarouselAction(count_blocks)', label: 'playing with the blocks', interruptsIdle: true },
  wave_user: { handler: 'mi_greet_wave', label: 'waving hello', interruptsIdle: true },
  rest: { handler: 'rest_picnic_blanket|sit_bench', label: 'resting quietly', interruptsIdle: true },
};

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
  'Optional compact tags at start of "r": [expr:<preset>] [intent:<none|come_here|hug_user|offer_hug|wave_user|sit_together|follow_user|show_drawing|draw_nearby|draw_ground|sketch_easel|play_ball|visit_chimes|visit_carousel|keep_distance|rest>].';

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

// Friendly aliases Slot 1 models may emit (e.g. EXPR: happy, EXPR: playful, EXPR: affectionate, EXPR: curious_tilt)
const EXPR_ALIASES: Record<string, MiExpressionPresetId> = {
  neutral_calm: 'neutral',
  calm: 'neutral',
  gentle: 'gentle_smile',
  smile: 'gentle_smile',
  happy: 'gentle_smile',
  joy: 'beaming_joy',
  joyful: 'beaming_joy',
  warm: 'cozy_warm',
  cozy: 'cozy_warm',
  affectionate: 'cozy_warm',
  affectionate_melt: 'cozy_warm',
  hug_bliss: 'adore_brief',
  curious: 'curious_headtilt',
  curious_tilt: 'curious_headtilt',
  sparkle: 'fascinated_sparkle',
  sparkle_wonder: 'fascinated_sparkle',
  thinking: 'pondering_hmm',
  playful: 'playful_spark',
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
  drowsy: 'sleepy_heavy',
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
  come: 'come_here',
  come_over: 'come_here',
  walk_here: 'come_here',
  walk_over: 'come_here',
  approach_user: 'come_here',
  hug: 'hug_user',
  embrace: 'hug_user',
  ask_hug: 'offer_hug',
  open_arms: 'offer_hug',
  wave: 'wave_user',
  wave_hello: 'wave_user',
  greet: 'wave_user',
  sit: 'sit_together',
  sit_down: 'sit_together',
  sit_with_user: 'sit_together',
  sit_bench: 'sit_together',
  sit_picnic: 'sit_together',
  follow: 'follow_user',
  walk_with: 'follow_user',
  show_sketch: 'show_drawing',
  admire_user_drawing: 'show_drawing',
  draw: 'draw_ground',
  draw_floor: 'draw_ground',
  draw_on_ground: 'draw_ground',
  sketch_here: 'draw_ground',
  sketch_ground: 'draw_ground',
  sketch_floor: 'draw_ground',
  easel: 'sketch_easel',
  draw_easel: 'sketch_easel',
  draw_on_easel: 'sketch_easel',
  use_easel: 'sketch_easel',
  look_at_easel: 'sketch_easel',
  paint_easel: 'sketch_easel',
  ball: 'play_ball',
  kick_ball: 'play_ball',
  kick_the_ball: 'play_ball',
  roll_ball: 'play_ball',
  look_at_ball: 'play_ball',
  invite_ball: 'play_ball',
  chimes: 'visit_chimes',
  play_chimes: 'visit_chimes',
  carousel: 'visit_carousel',
  wind_carousel: 'visit_carousel',
  spin_carousel: 'visit_carousel',
  play_carousel: 'visit_carousel',
  look_at_carousel: 'visit_carousel',
  watch_carousel: 'visit_carousel',
  turn_carousel: 'visit_carousel',
  start_carousel: 'visit_carousel',
  carousel_music: 'visit_carousel',
  music_box: 'visit_carousel',
  water: 'water_flowers',
  water_flower: 'water_flowers',
  water_the_flowers: 'water_flowers',
  water_garden: 'water_flowers',
  flowers: 'water_flowers',
  garden: 'water_flowers',
  admire_flowers: 'water_flowers',
  mirror: 'look_mirror',
  check_mirror: 'look_mirror',
  inspect_mirror: 'look_mirror',
  use_mirror: 'look_mirror',
  mailbox: 'check_mailbox',
  open_mailbox: 'check_mailbox',
  read_mail: 'check_mailbox',
  check_mail: 'check_mailbox',
  cups: 'play_cups',
  shell_cups: 'play_cups',
  play_shell_cups: 'play_cups',
  shell_game: 'play_cups',
  blocks: 'play_blocks',
  stack_blocks: 'play_blocks',
  knock_blocks: 'play_blocks',
  count_blocks: 'play_blocks',
  back_off: 'keep_distance',
  distance: 'keep_distance',
  rest_sleep: 'rest',
  nap: 'rest',
  sleep: 'rest',
  stay_quiet: 'none',
};

/**
 * Set of every known snake_case enum identifier (expressions, actions, and aliases)
 * so parsers can reliably detect and strip leaked raw enum tokens.
 */
export const KNOWN_SNAKE_CASE_ENUM_TOKENS: ReadonlySet<string> = new Set([
  ...Array.from(VALID_EXPRESSION_PRESETS).filter((k) => k.includes('_')),
  ...Object.keys(EXPR_ALIASES).filter((k) => k.includes('_')),
  ...Array.from(VALID_INTENTS_SET).filter((k) => k.includes('_')),
  ...Object.keys(INTENT_ALIASES).filter((k) => k.includes('_')),
]);

export type BareTokenClassification =
  | { kind: 'expr'; expr: MiExpressionPresetId; isSnakeCase: boolean }
  | { kind: 'intent'; intent: Slot1DirectiveIntent; isSnakeCase: boolean }
  | { kind: 'none_literal'; isSnakeCase: boolean }
  | { kind: 'snake_enum'; isSnakeCase: true };

/**
 * Classifies a single trimmed token (ignoring bullets, backticks, and outer punctuation)
 * as a known expression preset, action intent, `none` literal, or generic `word_word`
 * snake_case enum identifier.
 */
export function classifyBareSlot1Token(raw: string): BareTokenClassification | null {
  if (!raw || typeof raw !== 'string') return null;
  const cleaned = raw
    .trim()
    .replace(/^[-*•>\s]+/, '')
    .replace(/^[`"'*_([{<]+|[`"'*_)\]}>.,!?;:]+$/g, '')
    .trim()
    .toLowerCase();

  if (!cleaned || /\s/.test(cleaned)) return null;

  const isSnakeCase = /^[a-z]+(?:_[a-z0-9]+)+$/.test(cleaned);
  if (cleaned === 'none') {
    return { kind: 'none_literal', isSnakeCase: false };
  }

  const intent = VALID_INTENTS_SET.has(cleaned)
    ? (cleaned as Slot1DirectiveIntent)
    : INTENT_ALIASES[cleaned];
  if (intent) {
    return intent === 'none'
      ? { kind: 'none_literal', isSnakeCase }
      : { kind: 'intent', intent, isSnakeCase };
  }

  const expr = VALID_EXPRESSION_PRESETS.has(cleaned as MiExpressionPresetId)
    ? (cleaned as MiExpressionPresetId)
    : EXPR_ALIASES[cleaned];
  if (expr) {
    return { kind: 'expr', expr, isSnakeCase };
  }

  if (isSnakeCase) {
    return { kind: 'snake_enum', isSnakeCase: true };
  }

  return null;
}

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
