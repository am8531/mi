import type { CompanionMood } from '../types';
import {
  EMOTION_METADATA,
  MI_EMOTIONS,
  type MiAttitudeStance,
  type MiEmotionId,
} from './miEmotions';
import type { MiExpressionPresetId } from '../character/miExpressionRig';

const VALID_EMOTION_SET: ReadonlySet<string> = new Set(MI_EMOTIONS);

export interface EmotionPairResult {
  dominant: MiEmotionId;
  secondary: MiEmotionId;
  secondaryWeight: number; // 0..0.42 blend strength for the secondary undertone
  secondaryPreset: MiExpressionPresetId | null;
}

export interface LiveSyncedMoodSnapshot {
  /** Exact 39-preset expression currently driving Yumi's 3D face */
  facePreset: string;
  /** Primary emotion in the 30-emotion model */
  dominant: MiEmotionId;
  /** Secondary nuanced undertone blended into her face & micro-behavior */
  secondary: MiEmotionId;
  /** Blend weight (0..0.42) of the secondary undertone */
  secondaryWeight: number;
  /** Coarse CompanionMood mapped cleanly from dominant (never left stale!) */
  legacyMood: CompanionMood;
  /** Precise, evocative compound label shown on the Ep 1 Status Card & Observatory */
  compoundLabel: string;
  /** Short layer indicator */
  layer: 'spike' | 'lingering' | 'calm';
  /** Normalized intensity 0..1 */
  intensity: number;
  /** Accent hex color synced from the dominant emotion */
  color: string;
  /** Attitude stance from Brain Observatory */
  attitude: MiAttitudeStance;
  /** Live timestamp */
  updatedAt: number;
}

const PRESET_TO_PAIR: Readonly<
  Record<
    string,
    {
      dom: MiEmotionId;
      sec: MiEmotionId;
      weight: number;
      secPreset: MiExpressionPresetId | null;
    }
  >
> = {
  // Calm / Contemplative
  neutral: { dom: 'curious', sec: 'cozy', weight: 0.16, secPreset: null },
  soft_content: { dom: 'cozy', sec: 'tender', weight: 0.30, secPreset: 'gentle_smile' },
  cozy_warm: { dom: 'cozy', sec: 'tender', weight: 0.34, secPreset: 'soft_content' },
  zen_peaceful: { dom: 'cozy', sec: 'tender', weight: 0.22, secPreset: 'soft_content' },
  daydreaming: { dom: 'wistful', sec: 'cozy', weight: 0.26, secPreset: 'soft_content' },
  listening_intently: { dom: 'curious', sec: 'cozy', weight: 0.26, secPreset: 'soft_content' },
  spacing_out: { dom: 'wistful', sec: 'sleepy_drowsy', weight: 0.26, secPreset: 'daydreaming' },
  sleepy_heavy: { dom: 'sleepy_drowsy', sec: 'cozy', weight: 0.24, secPreset: 'cozy_warm' },
  sleepy: { dom: 'sleepy_drowsy', sec: 'cozy', weight: 0.20, secPreset: 'cozy_warm' },
  sleepy_drowsy: { dom: 'sleepy_drowsy', sec: 'wistful', weight: 0.22, secPreset: 'daydreaming' },

  // Curious / Cognitive
  curious_headtilt: { dom: 'curious', sec: 'cozy', weight: 0.20, secPreset: 'soft_content' },
  curious: { dom: 'curious', sec: 'cozy', weight: 0.18, secPreset: null },
  quizzical_onebrow: { dom: 'curious', sec: 'restless', weight: 0.28, secPreset: 'skeptical_squint' },
  pondering_hmm: { dom: 'curious', sec: 'wistful', weight: 0.24, secPreset: 'listening_intently' },
  focused: { dom: 'curious', sec: 'cozy', weight: 0.22, secPreset: 'listening_intently' },
  fascinated_sparkle: { dom: 'awe_struck', sec: 'joyful_giddy', weight: 0.34, secPreset: 'beaming_joy' },
  eureka_aha: { dom: 'awe_struck', sec: 'smug', weight: 0.30, secPreset: 'proud_puff' },
  skeptical_squint: { dom: 'curious', sec: 'smug', weight: 0.34, secPreset: 'smug_cat' },
  detective_peer: { dom: 'curious', sec: 'mischievous', weight: 0.30, secPreset: 'skeptical_squint' },
  confused_tilt: { dom: 'curious', sec: 'restless', weight: 0.30, secPreset: 'quizzical_onebrow' },
  confused: { dom: 'curious', sec: 'restless', weight: 0.30, secPreset: 'quizzical_onebrow' },

  // Warm / Shy / Vulnerable
  gentle_smile: { dom: 'happy', sec: 'tender', weight: 0.32, secPreset: 'soft_content' },
  happy: { dom: 'happy', sec: 'tender', weight: 0.26, secPreset: 'gentle_smile' },
  tender: { dom: 'tender', sec: 'happy', weight: 0.30, secPreset: 'gentle_smile' },
  cozy: { dom: 'cozy', sec: 'tender', weight: 0.28, secPreset: 'soft_content' },
  shy: { dom: 'shy', sec: 'curious', weight: 0.26, secPreset: 'curious_headtilt' },
  shy_avert: { dom: 'shy', sec: 'tender', weight: 0.28, secPreset: 'soft_content' },
  flustered_blush: { dom: 'bashful_flustered', sec: 'shy', weight: 0.36, secPreset: 'shy_avert' },
  bashful_flustered: { dom: 'bashful_flustered', sec: 'shy', weight: 0.36, secPreset: 'shy_avert' },
  embarrassed_hide: { dom: 'bashful_flustered', sec: 'pouty', weight: 0.32, secPreset: 'pouty_cheeks' },
  beaming_joy: { dom: 'joyful_giddy', sec: 'happy', weight: 0.32, secPreset: 'gentle_smile' },
  joyful_giddy: { dom: 'joyful_giddy', sec: 'happy', weight: 0.30, secPreset: 'beaming_joy' },
  giggling_squint: { dom: 'joyful_giddy', sec: 'mischievous', weight: 0.28, secPreset: 'playful_spark' },
  touched_teary: { dom: 'tender', sec: 'wistful', weight: 0.38, secPreset: 'lonely_wistful' },
  adore_brief: { dom: 'tender', sec: 'joyful_giddy', weight: 0.32, secPreset: 'gentle_smile' },
  proud_puff: { dom: 'smug', sec: 'happy', weight: 0.30, secPreset: 'gentle_smile' },

  // Playful / Mischievous
  smug: { dom: 'smug', sec: 'mischievous', weight: 0.32, secPreset: 'scheming_grin' },
  smug_cat: { dom: 'smug', sec: 'mischievous', weight: 0.34, secPreset: 'playful_spark' },
  teasing_wink: { dom: 'mischievous', sec: 'joyful_giddy', weight: 0.30, secPreset: 'playful_spark' },
  scheming_grin: { dom: 'mischievous', sec: 'smug', weight: 0.34, secPreset: 'smug_cat' },
  cheeky_blep: { dom: 'mischievous', sec: 'joyful_giddy', weight: 0.30, secPreset: 'teasing_wink' },
  playful_spark: { dom: 'joyful_giddy', sec: 'mischievous', weight: 0.32, secPreset: 'teasing_wink' },
  playful_wink: { dom: 'mischievous', sec: 'joyful_giddy', weight: 0.30, secPreset: 'playful_spark' },
  dramatic_gasp: { dom: 'startled', sec: 'awe_struck', weight: 0.38, secPreset: 'fascinated_sparkle' },

  // Grumpy / Startled / Melancholy
  annoyed: { dom: 'pouty', sec: 'sulky', weight: 0.28, secPreset: 'huffy_glare' },
  pouty: { dom: 'pouty', sec: 'shy', weight: 0.26, secPreset: 'shy_avert' },
  pouty_cheeks: { dom: 'pouty', sec: 'shy', weight: 0.30, secPreset: 'shy_avert' },
  huffy_glare: { dom: 'pouty', sec: 'sulky', weight: 0.36, secPreset: 'tsundere_avert' },
  sulky: { dom: 'sulky', sec: 'pouty', weight: 0.34, secPreset: 'huffy_glare' },
  tsundere_avert: { dom: 'sulky', sec: 'shy', weight: 0.40, secPreset: 'shy_avert' },
  startled: { dom: 'startled', sec: 'curious', weight: 0.26, secPreset: 'curious_headtilt' },
  surprised: { dom: 'awe_struck', sec: 'startled', weight: 0.32, secPreset: 'startled_pinprick' },
  startled_pinprick: { dom: 'startled', sec: 'shy', weight: 0.34, secPreset: 'shy_avert' },
  awe_struck: { dom: 'awe_struck', sec: 'curious', weight: 0.30, secPreset: 'fascinated_sparkle' },
  awkward_sweat: { dom: 'shy', sec: 'restless', weight: 0.34, secPreset: 'confused_tilt' },
  lonely: { dom: 'lonely', sec: 'wistful', weight: 0.34, secPreset: 'lonely_wistful' },
  wistful: { dom: 'wistful', sec: 'lonely', weight: 0.30, secPreset: 'lonely_wistful' },
  lonely_wistful: { dom: 'lonely', sec: 'wistful', weight: 0.36, secPreset: 'daydreaming' },
  sad: { dom: 'sad', sec: 'lonely', weight: 0.34, secPreset: 'lonely_wistful' },
  gloomy_shadow: { dom: 'sad', sec: 'sulky', weight: 0.34, secPreset: 'lonely_wistful' },
  dizzy_overwhelmed: { dom: 'startled', sec: 'restless', weight: 0.38, secPreset: 'awkward_sweat' },
  restless: { dom: 'restless', sec: 'curious', weight: 0.28, secPreset: 'confused_tilt' },
  blush_shy: { dom: 'shy', sec: 'tender', weight: 0.32, secPreset: 'flustered_blush' },
  // Direct 12 new emotions
  proud: { dom: 'proud', sec: 'happy', weight: 0.30, secPreset: 'proud_puff' },
  affectionate: { dom: 'affectionate', sec: 'tender', weight: 0.34, secPreset: 'adore_brief' },
  relieved: { dom: 'relieved', sec: 'cozy', weight: 0.28, secPreset: 'cozy_warm' },
  playful_cheeky: { dom: 'playful_cheeky', sec: 'mischievous', weight: 0.32, secPreset: 'cheeky_blep' },
  giggling: { dom: 'giggling', sec: 'joyful_giddy', weight: 0.30, secPreset: 'giggling_squint' },
  nostalgic: { dom: 'nostalgic', sec: 'wistful', weight: 0.32, secPreset: 'daydreaming' },
  melancholy: { dom: 'melancholy', sec: 'sad', weight: 0.34, secPreset: 'gloomy_shadow' },
  skeptical: { dom: 'skeptical', sec: 'curious', weight: 0.32, secPreset: 'skeptical_squint' },
  tsundere: { dom: 'tsundere', sec: 'shy', weight: 0.38, secPreset: 'tsundere_avert' },
  vulnerable_teary: { dom: 'vulnerable_teary', sec: 'tender', weight: 0.36, secPreset: 'touched_teary' },
  serene: { dom: 'serene', sec: 'cozy', weight: 0.26, secPreset: 'zen_peaceful' },
  starry_eyed: { dom: 'starry_eyed', sec: 'awe_struck', weight: 0.34, secPreset: 'fascinated_sparkle' },
};

const COMPOUND_LABELS: Readonly<Record<string, string>> = {
  // Startled / Surprised / Awe nuances
  'startled|shy': 'flustered startle',
  'startled|awe_struck': 'wide-eyed gasp',
  'startled|curious': 'caught off guard',
  'startled|restless': 'dizzy & startled',
  'startled|pouty': 'startled huff',
  'awe_struck|startled': 'sudden wonder',
  'awe_struck|curious': 'quiet wonder',
  'awe_struck|joyful_giddy': 'sparkling awe',
  'awe_struck|smug': 'aha moment',
  'awe_struck|tender': 'soft amazement',

  // Shy / Flustered nuances
  'bashful_flustered|shy': 'bashful blush',
  'bashful_flustered|pouty': 'flustered & hiding',
  'bashful_flustered|tender': 'shyly overwhelmed',
  'shy|tender': 'shy affection',
  'shy|curious': 'shyly curious',
  'shy|restless': 'awkwardly shy',
  'shy|wistful': 'quietly timid',

  // Warm / Joyful nuances
  'happy|tender': 'soft fondness',
  'happy|cozy': 'warm & calm',
  'happy|curious': 'pleased & curious',
  'happy|mischievous': 'brightly cheeky',
  'joyful_giddy|happy': 'bright joy',
  'joyful_giddy|mischievous': 'giddy mischief',
  'tender|happy': 'warm fondness',
  'tender|wistful': 'bittersweet warmth',
  'tender|joyful_giddy': 'beaming warmth',
  'cozy|tender': 'quietly content',
  'cozy|sleepy_drowsy': 'drowsy calm',
  'cozy|curious': 'peacefully curious',

  // Playful / Smug nuances
  'smug|mischievous': 'cheeky smug',
  'smug|happy': 'proud & smug',
  'smug|curious': 'know-it-all tilt',
  'mischievous|smug': 'scheming grin',
  'mischievous|joyful_giddy': 'playful tease',
  'mischievous|curious': 'sly curiosity',

  // Curious / Cognitive nuances
  'curious|cozy': 'calmly attentive',
  'curious|smug': 'skeptical stare',
  'curious|mischievous': 'snooping closely',
  'curious|restless': 'puzzled tilt',
  'curious|wistful': 'thoughtful pause',
  'curious|shy': 'wary curiosity',
  'restless|curious': 'fidgety & curious',

  // Grumpy / Sulky nuances
  'pouty|shy': 'flustered pout',
  'pouty|sulky': 'huffy glare',
  'pouty|restless': 'irritated huff',
  'sulky|shy': 'tsundere sulk',
  'sulky|pouty': 'deep sulk',
  'sulky|lonely': 'hurt & guarded',

  // Lonely / Sad / Wistful / Sleepy nuances
  'lonely|wistful': 'quiet longing',
  'lonely|sad': 'aching solitude',
  'lonely|shy': 'lonely & hesitant',
  'wistful|lonely': 'soft melancholy',
  'wistful|sleepy_drowsy': 'drift & daydream',
  'wistful|cozy': 'quiet nostalgia',
  'sad|lonely': 'heavy solitude',
  'sad|sulky': 'gloomy shadow',
  'sad|wistful': 'downcast sigh',
  'sleepy_drowsy|cozy': 'softly drowsy',
  'sleepy_drowsy|wistful': 'dreamy drift',

  // Expanded 12-emotion nuances
  'proud|happy': 'proud little puff',
  'proud|smug': 'triumphant grin',
  'affectionate|tender': 'warm adoration',
  'affectionate|happy': 'fond & glowing',
  'relieved|cozy': 'soft relief',
  'relieved|serene': 'quiet exhale',
  'playful_cheeky|mischievous': 'cheeky tease',
  'playful_cheeky|joyful_giddy': 'playful blep',
  'giggling|joyful_giddy': 'bright giggle',
  'giggling|happy': 'soft laughter',
  'nostalgic|wistful': 'quiet nostalgia',
  'nostalgic|cozy': 'warm memory',
  'melancholy|sad': 'deep melancholy',
  'melancholy|lonely': 'heavy stillness',
  'skeptical|curious': 'skeptical stare',
  'skeptical|smug': 'narrowed doubt',
  'tsundere|shy': 'tsundere pout',
  'tsundere|pouty': 'flustered glare',
  'vulnerable_teary|tender': 'touched & teary',
  'vulnerable_teary|wistful': 'soft glistening eyes',
  'serene|cozy': 'serene stillness',
  'serene|curious': 'calm & clear',
  'starry_eyed|awe_struck': 'starry wonder',
  'starry_eyed|joyful_giddy': 'sparkling delight',
};

/**
 * Resolves a live 39-preset face expression into a precise (dominant, secondary)
 * emotion pair for 1:1 sync across the 3D Face, Ep 1 Status Card, and Brain Observatory.
 */
export function mapPresetToEmotionPair(
  presetId: string | null | undefined,
  fallbackDominant: MiEmotionId,
  fallbackSecondary: MiEmotionId,
  grudgeScore = 0,
): EmotionPairResult {
  const clean = (presetId || '').trim().toLowerCase();

  // At true resting 'neutral', preserve the Brain Observatory's nuanced affective blend
  if (!clean || clean === 'neutral') {
    if (grudgeScore >= 0.45) {
      return {
        dominant: grudgeScore >= 0.72 ? 'sulky' : 'pouty',
        secondary: grudgeScore >= 0.72 ? 'shy' : 'sulky',
        secondaryWeight: Math.min(0.4, 0.2 + grudgeScore * 0.2),
        secondaryPreset: grudgeScore >= 0.72 ? 'shy_avert' : 'huffy_glare',
      };
    }
    return {
      dominant: fallbackDominant,
      secondary: fallbackSecondary === fallbackDominant ? 'cozy' : fallbackSecondary,
      secondaryWeight: 0.24,
      secondaryPreset: null,
    };
  }

  const mapped = PRESET_TO_PAIR[clean];
  if (mapped) {
    // Allow live grudge to deepen warm/neutral states slightly for emotional continuity
    if (
      grudgeScore >= 0.35 &&
      mapped.dom !== 'pouty' &&
      mapped.dom !== 'sulky' &&
      mapped.dom !== 'startled' &&
      mapped.dom !== 'bashful_flustered'
    ) {
      return {
        dominant: mapped.dom,
        secondary: 'pouty',
        secondaryWeight: Math.min(0.4, 0.22 + grudgeScore * 0.18),
        secondaryPreset: 'pouty_cheeks',
      };
    }
    return {
      dominant: mapped.dom,
      secondary: mapped.sec,
      secondaryWeight: mapped.weight,
      secondaryPreset: mapped.secPreset,
    };
  }

  if (VALID_EMOTION_SET.has(clean)) {
    const dom = clean as MiEmotionId;
    return {
      dominant: dom,
      secondary: fallbackSecondary === dom ? 'cozy' : fallbackSecondary,
      secondaryWeight: 0.24,
      secondaryPreset: null,
    };
  }

  return {
    dominant: fallbackDominant,
    secondary: fallbackSecondary === fallbackDominant ? 'cozy' : fallbackSecondary,
    secondaryWeight: 0.22,
    secondaryPreset: null,
  };
}

/**
 * Formats an exact, nuanced compound mood description (e.g. "flustered startle",
 * "tsundere sulk", "quiet wonder", "bittersweet warmth") from a live emotion pair.
 */
export function formatCompoundEmotionLabel(
  dominant: MiEmotionId,
  secondary: MiEmotionId,
  facePreset?: string | null,
): string {
  const preset = (facePreset || '').trim().toLowerCase();
  if (preset === 'dizzy_overwhelmed') return 'dizzy & startled';
  if (preset === 'eureka_aha') return 'aha moment';
  if (preset === 'dramatic_gasp') return 'wide-eyed gasp';
  if (preset === 'awkward_sweat') return 'awkwardly shy';
  if (preset === 'touched_teary') return 'bittersweet warmth';
  if (preset === 'gloomy_shadow') return 'gloomy shadow';
  if (preset === 'tsundere_avert') return 'tsundere sulk';
  if (preset === 'pouty_cheeks') return 'puffed-cheek pout';
  if (preset === 'huffy_glare') return 'huffy glare';
  if (preset === 'detective_peer') return 'narrowed scrutiny';
  if (preset === 'skeptical_squint') return 'skeptical stare';
  if (preset === 'cheeky_blep') return 'cheeky blep';
  if (preset === 'teasing_wink') return 'playful wink';
  if (preset === 'proud_puff') return 'proud little puff';
  if (preset === 'giggling_squint') return 'soft giggle';
  if (preset === 'adore_brief') return 'warm adoration';
  if (preset === 'embarrassed_hide') return 'shyly hiding';
  if (preset === 'flustered_blush') return 'rosy fluster';
  if (preset === 'fascinated_sparkle') return 'starry wonder';
  if (preset === 'sleepy_heavy') return 'deeply drowsy';
  if (preset === 'daydreaming') return 'quiet daydream';
  if (preset === 'listening_intently') return 'listening closely';

  const key = `${dominant}|${secondary}`;
  const exact = COMPOUND_LABELS[key];
  if (exact) return exact;

  const dShort = EMOTION_METADATA[dominant]?.shortLabel ?? dominant;
  const sShort = EMOTION_METADATA[secondary]?.shortLabel ?? secondary;
  if (!sShort || sShort === dShort) return dShort;
  return `${dShort} · ${sShort}`;
}

export function buildLiveSyncedMood(params: {
  facePreset: string;
  brainDominant: MiEmotionId;
  brainSecondary: MiEmotionId;
  attitude: MiAttitudeStance;
  rawLayer: 'acute' | 'lingering' | 'resting';
  lingeringIntensity: number;
  grudgeScore: number;
  arousal: number;
  valence: number;
  nowMs: number;
}): LiveSyncedMoodSnapshot {
  const pair = mapPresetToEmotionPair(
    params.facePreset,
    params.brainDominant,
    params.brainSecondary,
    params.grudgeScore,
  );
  const layer: 'spike' | 'lingering' | 'calm' =
    params.rawLayer === 'acute'
      ? 'spike'
      : params.rawLayer === 'lingering'
        ? 'lingering'
        : 'calm';

  const baseStrength =
    layer === 'spike'
      ? Math.max(0.72, Math.min(1.0, 0.72 + Math.abs(params.valence) * 0.14 + params.arousal * 0.16))
      : layer === 'lingering'
        ? Math.max(0.28, Math.min(0.95, Math.max(params.lingeringIntensity, params.grudgeScore)))
        : Math.max(0.22, Math.min(0.68, 0.26 + Math.abs(params.valence) * 0.25 + params.arousal * 0.22));

  const meta = EMOTION_METADATA[pair.dominant];
  return {
    facePreset: params.facePreset || 'neutral',
    dominant: pair.dominant,
    secondary: pair.secondary,
    secondaryWeight: pair.secondaryWeight,
    legacyMood: meta?.legacyMood ?? 'neutral',
    compoundLabel: formatCompoundEmotionLabel(pair.dominant, pair.secondary, params.facePreset),
    layer,
    intensity: Math.round(baseStrength * 100) / 100,
    color: meta?.color ?? '#313466',
    attitude: params.attitude,
    updatedAt: params.nowMs,
  };
}

export type EmotionCoherenceBand =
  | 'warm'
  | 'attentive'
  | 'shy'
  | 'sleepy'
  | 'melancholy'
  | 'grumpy';

export function getEmotionCoherenceBand(id: MiEmotionId): EmotionCoherenceBand {
  switch (id) {
    case 'happy':
    case 'joyful_giddy':
    case 'tender':
    case 'cozy':
    case 'proud':
    case 'affectionate':
    case 'relieved':
    case 'giggling':
    case 'serene':
    case 'vulnerable_teary':
      return 'warm';
    case 'sleepy_drowsy':
      return 'sleepy';
    case 'wistful':
    case 'lonely':
    case 'sad':
    case 'nostalgic':
    case 'melancholy':
      return 'melancholy';
    case 'pouty':
    case 'sulky':
    case 'startled':
    case 'tsundere':
      return 'grumpy';
    case 'shy':
    case 'bashful_flustered':
      return 'shy';
    default:
      return 'attentive';
  }
}

/**
 * Returns true when two emotions sit in contradictory emotional bands
 * (e.g. warm/content vs. heavy solitude/sad, warm vs. deeply drowsy, sleepy vs. sad/grumpy)
 * so resting transitions require strong sustained drive shifts and secondary undertones stay coherent.
 */
export function areEmotionsParadoxical(a: MiEmotionId, b: MiEmotionId): boolean {
  if (a === b) return false;
  const ba = getEmotionCoherenceBand(a);
  const bb = getEmotionCoherenceBand(b);
  if (ba === bb) return false;
  if (
    (ba === 'warm' && (bb === 'melancholy' || bb === 'grumpy' || bb === 'sleepy')) ||
    (bb === 'warm' && (ba === 'melancholy' || ba === 'grumpy' || ba === 'sleepy'))
  ) {
    return true;
  }
  if (
    (ba === 'sleepy' && (bb === 'melancholy' || bb === 'grumpy')) ||
    (bb === 'sleepy' && (ba === 'melancholy' || ba === 'grumpy'))
  ) {
    return true;
  }
  if (
    (ba === 'attentive' && (bb === 'sleepy' || bb === 'grumpy')) ||
    (bb === 'attentive' && (ba === 'sleepy' || ba === 'grumpy'))
  ) {
    return true;
  }
  return false;
}

export interface RestingEmotionStabilizerState {
  dominant: MiEmotionId;
  secondary: MiEmotionId;
  dominantSinceMs: number;
  pendingDominant: MiEmotionId | null;
  pendingSinceMs: number;
}

export function createRestingEmotionStabilizer(
  initialDominant: MiEmotionId = 'curious',
  initialSecondary: MiEmotionId = 'cozy',
): RestingEmotionStabilizerState {
  return {
    dominant: initialDominant,
    secondary: initialSecondary,
    dominantSinceMs: 0,
    pendingDominant: null,
    pendingSinceMs: 0,
  };
}

export interface RestingStabilizerInput {
  scores: Record<MiEmotionId, number>;
  nowMs: number;
  allowSleepy: boolean;
  allowDeepSad: boolean;
  allowStartled?: boolean;
}

function isRestingCandidateEligible(
  id: MiEmotionId,
  input: RestingStabilizerInput,
): boolean {
  if (id === 'sleepy_drowsy' && !input.allowSleepy) return false;
  if ((id === 'sad' || id === 'melancholy') && !input.allowDeepSad) return false;
  if (id === 'startled' && !input.allowStartled) return false;
  return true;
}

function pickCoherentSecondary(
  dominant: MiEmotionId,
  currentSecondary: MiEmotionId,
  input: RestingStabilizerInput,
): MiEmotionId {
  let bestId: MiEmotionId = dominant === 'cozy' ? 'curious' : 'cozy';
  let bestScore = -Infinity;
  const curValid =
    currentSecondary !== dominant &&
    isRestingCandidateEligible(currentSecondary, input) &&
    !areEmotionsParadoxical(dominant, currentSecondary);
  const curScore = curValid ? (input.scores[currentSecondary] ?? -Infinity) : -Infinity;

  for (let i = 0; i < MI_EMOTIONS.length; i++) {
    const id = MI_EMOTIONS[i];
    if (id === dominant) continue;
    if (!isRestingCandidateEligible(id, input)) continue;
    if (areEmotionsParadoxical(dominant, id)) continue;
    const s = input.scores[id];
    if (Number.isFinite(s) && s > bestScore) {
      bestScore = s;
      bestId = id;
    }
  }

  // Keep current coherent secondary unless a challenger wins cleanly (prevents 1s secondary jitter)
  if (curValid && bestId !== currentSecondary && bestScore - curScore < 0.16) {
    return currentSecondary;
  }
  return bestId;
}

/**
 * Stabilizes calm resting 18-emotion resolution against OU noise and paradoxical flip-flops
 * (e.g. "quietly content" -> "deeply drowsy" -> "heavy solitude" every second).
 * Zero allocations; mutates `state` in place and returns the stabilized (dominant, secondary) pair.
 */
export function stepRestingEmotionStabilizer(
  state: RestingEmotionStabilizerState,
  input: RestingStabilizerInput,
): { dominant: MiEmotionId; secondary: MiEmotionId } {
  let bestEligible: MiEmotionId = 'curious';
  let bestEligibleScore = -Infinity;

  for (let i = 0; i < MI_EMOTIONS.length; i++) {
    const id = MI_EMOTIONS[i];
    if (!isRestingCandidateEligible(id, input)) continue;
    const s = input.scores[id];
    if (Number.isFinite(s) && s > bestEligibleScore) {
      bestEligibleScore = s;
      bestEligible = id;
    }
  }

  // First tick or current resting dominant is no longer eligible (e.g., woke up from nap)
  if (state.dominantSinceMs === 0 || !isRestingCandidateEligible(state.dominant, input)) {
    state.dominant = bestEligible;
    state.dominantSinceMs = input.nowMs;
    state.pendingDominant = null;
    state.pendingSinceMs = 0;
    state.secondary = pickCoherentSecondary(state.dominant, state.secondary, input);
    return { dominant: state.dominant, secondary: state.secondary };
  }

  if (bestEligible === state.dominant) {
    state.pendingDominant = null;
    state.pendingSinceMs = 0;
    state.secondary = pickCoherentSecondary(state.dominant, state.secondary, input);
    return { dominant: state.dominant, secondary: state.secondary };
  }

  const currentScore = input.scores[state.dominant] ?? -Infinity;
  const margin = bestEligibleScore - currentScore;
  const paradoxical = areEmotionsParadoxical(state.dominant, bestEligible);

  const requiredMargin = paradoxical ? 0.42 : 0.18;
  const requiredDwellMs = paradoxical ? 8500 : 4500;
  const requiredSustainMs = paradoxical ? 1800 : 900;

  if (margin < requiredMargin) {
    state.pendingDominant = null;
    state.pendingSinceMs = 0;
    state.secondary = pickCoherentSecondary(state.dominant, state.secondary, input);
    return { dominant: state.dominant, secondary: state.secondary };
  }

  if (state.pendingDominant !== bestEligible) {
    state.pendingDominant = bestEligible;
    state.pendingSinceMs = input.nowMs;
  }

  const dwellMs = input.nowMs - state.dominantSinceMs;
  const sustainMs = input.nowMs - state.pendingSinceMs;
  if (dwellMs >= requiredDwellMs && sustainMs >= requiredSustainMs) {
    state.dominant = bestEligible;
    state.dominantSinceMs = input.nowMs;
    state.pendingDominant = null;
    state.pendingSinceMs = 0;
  }

  state.secondary = pickCoherentSecondary(state.dominant, state.secondary, input);
  return { dominant: state.dominant, secondary: state.secondary };
}
