/**
 * Mi Continuous Asymmetric 28-Channel Procedural Facial Rig,
 * 39 Nuanced Expression Presets, Living Micro-Expressions,
 * Speech-Synced Lip/Brow Cadence, 14 Orb-Hand Choreographies,
 * and Smart Neural/Dialogue Expression Router.
 *
 * Performance guarantee:
 * - All 28 channels, spring velocities, targets, and dirty-check snapshots live in
 *   pre-allocated `Float32Array(28)` buffers (ZERO per-frame heap allocations).
 * - Epsilon change detector (`> 0.002`) avoids redundant 512x512 canvas redraws
 *   and GPU `texture.needsUpdate` uploads.
 * - Strictly preserves the 2-tier expression priority stack: all peak expressions,
 *   face FX, raised hand poses, and event-only hearts decay smoothly back to a calm
 *   open-eyed resting pose (`neutral` / `curious` / gentle `sleepy_heavy` at night).
 */

import type { MiEmoteGlyphKind } from '../components/MiCharacterModel';

// ============================================================================
// 1. 28 Continuous Facial Channel Indices (Zero-Allocation Float32Array Layout)
// ============================================================================
export const EXPRESSION_CHANNEL_COUNT = 28;
export const EXPRESSION_DIRTY_EPSILON = 0.002;

export const CH_EYE_OPEN_L = 0;         // 0 closed -> 1 normal -> 1.35 wide startled
export const CH_EYE_OPEN_R = 1;         // 0 closed -> 1 normal -> 1.35 wide startled
export const CH_UPPER_LID_CURVE_L = 2;  // -1 stern/slanted down, 0 neutral oval, +1 soft happy arc
export const CH_UPPER_LID_CURVE_R = 3;
export const CH_LOWER_LID_RAISE_L = 4;  // 0 relaxed -> 1 warm cheek squint / smug / teary push
export const CH_LOWER_LID_RAISE_R = 5;
export const CH_PUPIL_SCALE = 6;        // 0.55 pinprick shock -> 1.0 normal -> 1.35 dilated wonder
export const CH_EYE_SPARKLE = 7;        // 0 matte -> 0.5 soft highlight -> 1.0 double-catchlight/star
export const CH_EYE_TREMBLE = 8;        // 0..1 nervous / teary / flustered micro-vibration
export const CH_BROW_HEIGHT_L = 9;      // -1 low/furrowed -> +1 high/surprised
export const CH_BROW_HEIGHT_R = 10;
export const CH_BROW_TILT_L = 11;       // -1 angry inner-down -> +1 worried inner-up
export const CH_BROW_TILT_R = 12;
export const CH_BROW_CURVE = 13;        // -1 sharp/stern -> +1 soft curved
export const CH_MOUTH_SMILE = 14;       // -1 frown -> +1 wide smile
export const CH_MOUTH_OPEN = 15;        // 0 closed -> 1 gasp / laugh / yawn / talking
export const CH_MOUTH_WIDTH = 16;       // 0.3 tiny o/pout -> 1.35 broad grin
export const CH_MOUTH_SKEW = 17;        // -1..+1 asymmetric smirk / uncertain / cheeky crooked grin
export const CH_BLUSH = 18;             // 0..1 coral glow + diagonal /// ink hatch above 0.55
export const CH_GLOOM_SHADOW = 19;      // 0..1 soft indigo cross-hatch tint across upper forehead
export const CH_TEAR_GLINT = 20;        // 0..1 delicate shimmering tear pool on lower rim
export const CH_SWEAT_DROP = 21;        // 0..1 single crisp hand-drawn ink sweat bead on temple
export const CH_CHEEK_PUFF = 22;        // 0..1 tiny curved ink puff marks on cheeks
export const CH_GAZE_BIAS_X = 23;       // -1..+1 expressive eye avert / tsundere sideways glance
export const CH_GAZE_BIAS_Y = 24;       // -1..+1 expressive eye lift / shy downward glance
export const CH_HEAD_TILT_BIAS = 25;    // -1..+1 subtle expressive head roll cue
export const CH_HEAD_PITCH_BIAS = 26;   // -1..+1 subtle expressive nod / droop cue
export const CH_BROW_VISIBLE = 27;      // 0 clean matte resting -> 1 crisp ink brow strokes

export type MiEyeGlyphKind =
  | 'normal'
  | 'arc_happy'
  | 'crescent_smug'
  | 'star_awe'
  | 'spiral_dizzy'
  | 'dot_blank'
  | 'squiggly_fluster'
  | 'gentle_closed'
  | 'wink_arc';

export type MiMouthStyleKind =
  | 'clean_curve'
  | 'cat_w'
  | 'pout_puff'
  | 'wavy_fluster'
  | 'oval_o'
  | 'tiny_dot'
  | 'happy_D'
  | 'blep_tongue'
  | 'lip_bite';

export type MiHandPoseId =
  | 'hands_rest'
  | 'hands_chin_think'
  | 'hands_shy_fidget'
  | 'hands_embarrassed_peek'
  | 'hands_hips_pout'
  | 'hands_wave_greet'
  | 'hands_point_prop'
  | 'hands_startled_flinch'
  | 'hands_happy_clap'
  | 'hands_shrug_idk'
  | 'hands_scheming_rub'
  | 'hands_yawn_rub'
  | 'hands_wistful_clutch'
  | 'hands_tsundere_turn'
  | 'hands_hug_embrace';

export const MI_HAND_POSES: readonly MiHandPoseId[] = [
  'hands_rest',
  'hands_chin_think',
  'hands_shy_fidget',
  'hands_embarrassed_peek',
  'hands_hips_pout',
  'hands_wave_greet',
  'hands_point_prop',
  'hands_startled_flinch',
  'hands_happy_clap',
  'hands_shrug_idk',
  'hands_scheming_rub',
  'hands_yawn_rub',
  'hands_wistful_clutch',
  'hands_tsundere_turn',
  'hands_hug_embrace',
] as const;

export type MiExpressionFamily =
  | 'calm'
  | 'curious'
  | 'warm_shy'
  | 'playful'
  | 'grumpy_melancholy';

export type MiExpressionPresetId =
  // Calm / Contemplative (8)
  | 'neutral'
  | 'soft_content'
  | 'daydreaming'
  | 'listening_intently'
  | 'spacing_out'
  | 'sleepy_heavy'
  | 'cozy_warm'
  | 'zen_peaceful'
  // Curious / Cognitive (8)
  | 'curious_headtilt'
  | 'quizzical_onebrow'
  | 'pondering_hmm'
  | 'fascinated_sparkle'
  | 'eureka_aha'
  | 'skeptical_squint'
  | 'detective_peer'
  | 'confused_tilt'
  // Warm / Shy / Vulnerable (9)
  | 'gentle_smile'
  | 'shy_avert'
  | 'flustered_blush'
  | 'beaming_joy'
  | 'giggling_squint'
  | 'touched_teary'
  | 'adore_brief'
  | 'proud_puff'
  | 'embarrassed_hide'
  // Playful / Mischievous (6)
  | 'smug_cat'
  | 'teasing_wink'
  | 'scheming_grin'
  | 'cheeky_blep'
  | 'playful_spark'
  | 'dramatic_gasp'
  // Grumpy / Startled / Melancholy (8)
  | 'pouty_cheeks'
  | 'huffy_glare'
  | 'tsundere_avert'
  | 'startled_pinprick'
  | 'awkward_sweat'
  | 'lonely_wistful'
  | 'gloomy_shadow'
  | 'dizzy_overwhelmed';

export type IdleMicroHabitsFreq = 'off' | 'subtle' | 'lively';

export interface MiExpressionPreset {
  id: MiExpressionPresetId;
  label: string;
  family: MiExpressionFamily;
  color: string;
  isRestingSafe: boolean;
  channels: Float32Array;
  eyeGlyphL: MiEyeGlyphKind;
  eyeGlyphR: MiEyeGlyphKind;
  mouthStyle: MiMouthStyleKind;
  handPose: MiHandPoseId;
  emoteCue: MiEmoteGlyphKind;
  /** Optional max duration in ms for peak poses like happy clap (<= 2200ms) */
  maxPoseMs?: number;
}

export const EXPRESSION_FAMILY_META: Record<
  MiExpressionFamily,
  { label: string; shortLabel: string; accent: string }
> = {
  calm: { label: 'Calm & Contemplative', shortLabel: 'Calm', accent: '#4d556e' },
  curious: { label: 'Curious & Cognitive', shortLabel: 'Curious', accent: '#314478' },
  warm_shy: { label: 'Warm, Shy & Vulnerable', shortLabel: 'Warm / Shy', accent: '#a84f6c' },
  playful: { label: 'Playful & Mischievous', shortLabel: 'Playful', accent: '#6d417a' },
  grumpy_melancholy: { label: 'Grumpy, Startled & Melancholy', shortLabel: 'Grumpy / Sad', accent: '#8c3c3c' },
};

// Default calm neutral 28-channel vector (signature Project Carousel matte-ink resting face)
export const NEUTRAL_CHANNELS = new Float32Array([
  1.0,  // 0: eyeOpenL
  1.0,  // 1: eyeOpenR
  0.0,  // 2: upperLidCurveL
  0.0,  // 3: upperLidCurveR
  0.0,  // 4: lowerLidRaiseL
  0.0,  // 5: lowerLidRaiseR
  1.0,  // 6: pupilScale
  0.0,  // 7: eyeSparkle (matte-ink calm at neutral)
  0.0,  // 8: eyeTremble
  0.0,  // 9: browHeightL
  0.0,  // 10: browHeightR
  0.0,  // 11: browTiltL
  0.0,  // 12: browTiltR
  0.2,  // 13: browCurve
  0.0,  // 14: mouthSmile
  0.0,  // 15: mouthOpen
  0.75, // 16: mouthWidth
  0.0,  // 17: mouthSkew
  0.24, // 18: blushIntensity
  0.0,  // 19: gloomShadow
  0.0,  // 20: tearGlint
  0.0,  // 21: sweatDrop
  0.0,  // 22: cheekPuff
  0.0,  // 23: gazeBiasX
  0.0,  // 24: gazeBiasY
  0.0,  // 25: headTiltBias
  0.0,  // 26: headPitchBias
  0.0,  // 27: browVisible
]);

interface PresetPartial {
  eyeOpenL?: number;
  eyeOpenR?: number;
  upperLidCurveL?: number;
  upperLidCurveR?: number;
  lowerLidRaiseL?: number;
  lowerLidRaiseR?: number;
  pupilScale?: number;
  eyeSparkle?: number;
  eyeTremble?: number;
  browHeightL?: number;
  browHeightR?: number;
  browTiltL?: number;
  browTiltR?: number;
  browCurve?: number;
  mouthSmile?: number;
  mouthOpen?: number;
  mouthWidth?: number;
  mouthSkew?: number;
  blush?: number;
  gloom?: number;
  tear?: number;
  sweat?: number;
  cheekPuff?: number;
  gazeX?: number;
  gazeY?: number;
  headTilt?: number;
  headPitch?: number;
  browVisible?: number;
}

function buildChannels(p: PresetPartial): Float32Array {
  const c = new Float32Array(NEUTRAL_CHANNELS);
  if (p.eyeOpenL !== undefined) c[CH_EYE_OPEN_L] = p.eyeOpenL;
  if (p.eyeOpenR !== undefined) c[CH_EYE_OPEN_R] = p.eyeOpenR;
  if (p.upperLidCurveL !== undefined) c[CH_UPPER_LID_CURVE_L] = p.upperLidCurveL;
  if (p.upperLidCurveR !== undefined) c[CH_UPPER_LID_CURVE_R] = p.upperLidCurveR;
  if (p.lowerLidRaiseL !== undefined) c[CH_LOWER_LID_RAISE_L] = p.lowerLidRaiseL;
  if (p.lowerLidRaiseR !== undefined) c[CH_LOWER_LID_RAISE_R] = p.lowerLidRaiseR;
  if (p.pupilScale !== undefined) c[CH_PUPIL_SCALE] = p.pupilScale;
  if (p.eyeSparkle !== undefined) c[CH_EYE_SPARKLE] = p.eyeSparkle;
  if (p.eyeTremble !== undefined) c[CH_EYE_TREMBLE] = p.eyeTremble;
  if (p.browHeightL !== undefined) c[CH_BROW_HEIGHT_L] = p.browHeightL;
  if (p.browHeightR !== undefined) c[CH_BROW_HEIGHT_R] = p.browHeightR;
  if (p.browTiltL !== undefined) c[CH_BROW_TILT_L] = p.browTiltL;
  if (p.browTiltR !== undefined) c[CH_BROW_TILT_R] = p.browTiltR;
  if (p.browCurve !== undefined) c[CH_BROW_CURVE] = p.browCurve;
  if (p.mouthSmile !== undefined) c[CH_MOUTH_SMILE] = p.mouthSmile;
  if (p.mouthOpen !== undefined) c[CH_MOUTH_OPEN] = p.mouthOpen;
  if (p.mouthWidth !== undefined) c[CH_MOUTH_WIDTH] = p.mouthWidth;
  if (p.mouthSkew !== undefined) c[CH_MOUTH_SKEW] = p.mouthSkew;
  if (p.blush !== undefined) c[CH_BLUSH] = p.blush;
  if (p.gloom !== undefined) c[CH_GLOOM_SHADOW] = p.gloom;
  if (p.tear !== undefined) c[CH_TEAR_GLINT] = p.tear;
  if (p.sweat !== undefined) c[CH_SWEAT_DROP] = p.sweat;
  if (p.cheekPuff !== undefined) c[CH_CHEEK_PUFF] = p.cheekPuff;
  if (p.gazeX !== undefined) c[CH_GAZE_BIAS_X] = p.gazeX;
  if (p.gazeY !== undefined) c[CH_GAZE_BIAS_Y] = p.gazeY;
  if (p.headTilt !== undefined) c[CH_HEAD_TILT_BIAS] = p.headTilt;
  if (p.headPitch !== undefined) c[CH_HEAD_PITCH_BIAS] = p.headPitch;
  if (p.browVisible !== undefined) c[CH_BROW_VISIBLE] = p.browVisible;
  return c;
}

function defPreset(
  id: MiExpressionPresetId,
  label: string,
  family: MiExpressionFamily,
  color: string,
  isRestingSafe: boolean,
  p: PresetPartial,
  opts?: {
    eyeGlyphL?: MiEyeGlyphKind;
    eyeGlyphR?: MiEyeGlyphKind;
    mouthStyle?: MiMouthStyleKind;
    handPose?: MiHandPoseId;
    emoteCue?: MiEmoteGlyphKind;
    maxPoseMs?: number;
  },
): MiExpressionPreset {
  return {
    id,
    label,
    family,
    color,
    isRestingSafe,
    channels: buildChannels(p),
    eyeGlyphL: opts?.eyeGlyphL ?? 'normal',
    eyeGlyphR: opts?.eyeGlyphR ?? opts?.eyeGlyphL ?? 'normal',
    mouthStyle: opts?.mouthStyle ?? 'clean_curve',
    handPose: opts?.handPose ?? 'hands_rest',
    emoteCue: opts?.emoteCue ?? 'none',
    maxPoseMs: opts?.maxPoseMs,
  };
}

// ============================================================================
// 2. 39 Finely Crafted Expression Presets Across 5 Families
// ============================================================================
export const MI_EXPRESSION_PRESETS: Record<MiExpressionPresetId, MiExpressionPreset> = {
  // ---- Family 1: Calm / Contemplative (8) ----
  neutral: defPreset('neutral', 'Neutral', 'calm', '#5c5a66', true, {}),

  soft_content: defPreset('soft_content', 'Soft Content', 'calm', '#4c6b58', true, {
    eyeOpenL: 0.96,
    eyeOpenR: 0.96,
    lowerLidRaiseL: 0.16,
    lowerLidRaiseR: 0.16,
    eyeSparkle: 0.25,
    mouthSmile: 0.34,
    mouthWidth: 0.8,
    blush: 0.32,
    browHeightL: 0.08,
    browHeightR: 0.08,
    browCurve: 0.5,
    browVisible: 0.35,
  }),

  daydreaming: defPreset('daydreaming', 'Daydreaming', 'calm', '#5a6187', true, {
    eyeOpenL: 0.86,
    eyeOpenR: 0.88,
    upperLidCurveL: 0.12,
    upperLidCurveR: 0.12,
    eyeSparkle: 0.36,
    gazeX: 0.34,
    gazeY: -0.45,
    headTilt: 0.28,
    headPitch: -0.25,
    browHeightL: 0.22,
    browHeightR: 0.18,
    browCurve: 0.6,
    browVisible: 0.55,
    mouthSmile: 0.18,
    mouthWidth: 0.65,
  }),

  listening_intently: defPreset('listening_intently', 'Listening', 'calm', '#3b5075', true, {
    eyeOpenL: 1.04,
    eyeOpenR: 1.04,
    pupilScale: 1.08,
    eyeSparkle: 0.45,
    browHeightL: 0.16,
    browHeightR: 0.22,
    browTiltL: 0.1,
    browTiltR: 0.12,
    browVisible: 0.55,
    headTilt: 0.22,
    mouthSmile: 0.14,
    mouthWidth: 0.62,
  }),

  spacing_out: defPreset(
    'spacing_out',
    'Spacing Out',
    'calm',
    '#747687',
    true,
    {
      eyeOpenL: 0.9,
      eyeOpenR: 0.9,
      pupilScale: 0.82,
      eyeSparkle: 0.0,
      browHeightL: 0.15,
      browHeightR: 0.15,
      browVisible: 0.45,
      mouthOpen: 0.18,
      mouthWidth: 0.42,
      blush: 0.16,
      gazeX: -0.18,
      gazeY: -0.1,
    },
    { eyeGlyphL: 'dot_blank', mouthStyle: 'tiny_dot', emoteCue: 'ellipsis' },
  ),

  sleepy_heavy: defPreset(
    'sleepy_heavy',
    'Sleepy Heavy',
    'calm',
    '#646a87',
    true,
    {
      eyeOpenL: 0.42,
      eyeOpenR: 0.38,
      upperLidCurveL: -0.12,
      upperLidCurveR: -0.12,
      browHeightL: -0.22,
      browHeightR: -0.22,
      browTiltL: 0.24,
      browTiltR: 0.24,
      browCurve: 0.5,
      browVisible: 0.65,
      mouthOpen: 0.14,
      mouthWidth: 0.48,
      headPitch: 0.38,
      blush: 0.24,
    },
    { handPose: 'hands_yawn_rub', emoteCue: 'sleep' },
  ),

  cozy_warm: defPreset(
    'cozy_warm',
    'Cozy Warm',
    'calm',
    '#855e3d',
    false,
    {
      eyeOpenL: 0.82,
      eyeOpenR: 0.82,
      upperLidCurveL: 0.32,
      upperLidCurveR: 0.32,
      lowerLidRaiseL: 0.36,
      lowerLidRaiseR: 0.36,
      eyeSparkle: 0.45,
      browHeightL: 0.05,
      browHeightR: 0.05,
      browTiltL: 0.18,
      browTiltR: 0.18,
      browCurve: 0.75,
      browVisible: 0.55,
      mouthSmile: 0.56,
      mouthWidth: 0.86,
      blush: 0.48,
      headTilt: 0.18,
    },
    { handPose: 'hands_rest' },
  ),

  zen_peaceful: defPreset(
    'zen_peaceful',
    'Zen Peaceful',
    'calm',
    '#4d7369',
    true,
    {
      eyeOpenL: 0.06,
      eyeOpenR: 0.06,
      upperLidCurveL: 0.35,
      upperLidCurveR: 0.35,
      browHeightL: 0.08,
      browHeightR: 0.08,
      browCurve: 0.8,
      browVisible: 0.45,
      mouthSmile: 0.35,
      mouthWidth: 0.78,
      blush: 0.28,
    },
    { eyeGlyphL: 'gentle_closed', handPose: 'hands_rest' },
  ),

  // ---- Family 2: Curious / Cognitive (8) ----
  curious_headtilt: defPreset(
    'curious_headtilt',
    'Curious Tilt',
    'curious',
    '#314678',
    true,
    {
      eyeOpenL: 1.05,
      eyeOpenR: 1.02,
      pupilScale: 1.08,
      eyeSparkle: 0.55,
      browHeightL: 0.25,
      browHeightR: 0.38,
      browTiltL: 0.05,
      browTiltR: 0.15,
      browCurve: 0.55,
      browVisible: 0.72,
      mouthSmile: 0.1,
      mouthWidth: 0.56,
      headTilt: 0.46,
    },
    { handPose: 'hands_rest' },
  ),

  quizzical_onebrow: defPreset(
    'quizzical_onebrow',
    'One-Brow Quiz',
    'curious',
    '#3c4a82',
    false,
    {
      eyeOpenL: 0.84,
      eyeOpenR: 1.12,
      upperLidCurveL: -0.15,
      upperLidCurveR: 0.12,
      pupilScale: 1.0,
      eyeSparkle: 0.42,
      browHeightL: -0.25,
      browHeightR: 0.68,
      browTiltL: -0.22,
      browTiltR: 0.28,
      browCurve: 0.4,
      browVisible: 0.95,
      mouthSmile: -0.05,
      mouthWidth: 0.68,
      mouthSkew: 0.42,
      headTilt: 0.35,
    },
    { handPose: 'hands_chin_think', emoteCue: 'question' },
  ),

  pondering_hmm: defPreset(
    'pondering_hmm',
    'Pondering Hmm',
    'curious',
    '#465070',
    true,
    {
      eyeOpenL: 0.86,
      eyeOpenR: 0.92,
      lowerLidRaiseL: 0.18,
      lowerLidRaiseR: 0.12,
      gazeX: -0.36,
      gazeY: -0.28,
      browHeightL: -0.15,
      browHeightR: 0.24,
      browTiltL: -0.15,
      browTiltR: 0.12,
      browVisible: 0.82,
      mouthSmile: -0.08,
      mouthWidth: 0.6,
      mouthSkew: -0.35,
      headTilt: -0.24,
    },
    { handPose: 'hands_chin_think', emoteCue: 'ellipsis' },
  ),

  fascinated_sparkle: defPreset(
    'fascinated_sparkle',
    'Fascinated',
    'curious',
    '#2f5d8f',
    false,
    {
      eyeOpenL: 1.16,
      eyeOpenR: 1.16,
      pupilScale: 1.24,
      eyeSparkle: 1.0,
      browHeightL: 0.54,
      browHeightR: 0.54,
      browCurve: 0.72,
      browVisible: 0.85,
      mouthSmile: 0.5,
      mouthOpen: 0.28,
      mouthWidth: 0.78,
      blush: 0.42,
      headPitch: -0.14,
    },
    { eyeGlyphL: 'star_awe', mouthStyle: 'oval_o', handPose: 'hands_point_prop', emoteCue: 'sparkle' },
  ),

  eureka_aha: defPreset(
    'eureka_aha',
    'Eureka Aha!',
    'curious',
    '#346b87',
    false,
    {
      eyeOpenL: 1.2,
      eyeOpenR: 1.2,
      pupilScale: 1.14,
      eyeSparkle: 0.95,
      browHeightL: 0.75,
      browHeightR: 0.78,
      browCurve: 0.68,
      browVisible: 0.95,
      mouthSmile: 0.72,
      mouthOpen: 0.48,
      mouthWidth: 0.96,
      blush: 0.36,
    },
    { mouthStyle: 'happy_D', handPose: 'hands_point_prop', emoteCue: 'exclaim' },
  ),

  skeptical_squint: defPreset(
    'skeptical_squint',
    'Skeptical',
    'curious',
    '#524c6b',
    false,
    {
      eyeOpenL: 0.54,
      eyeOpenR: 0.68,
      upperLidCurveL: -0.45,
      upperLidCurveR: -0.25,
      lowerLidRaiseL: 0.34,
      lowerLidRaiseR: 0.22,
      gazeX: 0.36,
      browHeightL: -0.42,
      browHeightR: 0.28,
      browTiltL: -0.35,
      browTiltR: 0.05,
      browCurve: -0.35,
      browVisible: 0.95,
      mouthSmile: -0.22,
      mouthWidth: 0.72,
      mouthSkew: -0.45,
    },
    { handPose: 'hands_chin_think' },
  ),

  detective_peer: defPreset(
    'detective_peer',
    'Detective Peer',
    'curious',
    '#394e63',
    false,
    {
      eyeOpenL: 0.72,
      eyeOpenR: 0.74,
      upperLidCurveL: -0.32,
      upperLidCurveR: -0.28,
      lowerLidRaiseL: 0.42,
      lowerLidRaiseR: 0.4,
      pupilScale: 0.92,
      eyeSparkle: 0.55,
      browHeightL: -0.32,
      browHeightR: -0.12,
      browTiltL: -0.38,
      browTiltR: -0.22,
      browCurve: -0.2,
      browVisible: 0.92,
      mouthSmile: 0.04,
      mouthWidth: 0.56,
      mouthSkew: 0.22,
      headPitch: 0.22,
    },
    { handPose: 'hands_point_prop' },
  ),

  confused_tilt: defPreset(
    'confused_tilt',
    'Confused Tilt',
    'curious',
    '#5e5280',
    false,
    {
      eyeOpenL: 1.06,
      eyeOpenR: 0.78,
      upperLidCurveL: 0.08,
      upperLidCurveR: -0.22,
      browHeightL: 0.42,
      browHeightR: -0.24,
      browTiltL: 0.38,
      browTiltR: -0.18,
      browCurve: 0.35,
      browVisible: 0.92,
      mouthSmile: -0.12,
      mouthWidth: 0.72,
      mouthSkew: 0.25,
      headTilt: 0.52,
    },
    { mouthStyle: 'wavy_fluster', handPose: 'hands_shrug_idk', emoteCue: 'question' },
  ),

  // ---- Family 3: Warm / Shy / Vulnerable (9) ----
  gentle_smile: defPreset(
    'gentle_smile',
    'Gentle Smile',
    'warm_shy',
    '#437356',
    false,
    {
      eyeOpenL: 0.94,
      eyeOpenR: 0.94,
      upperLidCurveL: 0.22,
      upperLidCurveR: 0.22,
      lowerLidRaiseL: 0.34,
      lowerLidRaiseR: 0.34,
      pupilScale: 1.1,
      eyeSparkle: 0.62,
      browHeightL: 0.16,
      browHeightR: 0.16,
      browTiltL: 0.14,
      browTiltR: 0.14,
      browCurve: 0.7,
      browVisible: 0.62,
      mouthSmile: 0.68,
      mouthWidth: 0.92,
      blush: 0.44,
    },
    { handPose: 'hands_rest' },
  ),

  shy_avert: defPreset(
    'shy_avert',
    'Shy Avert',
    'warm_shy',
    '#8f5c78',
    false,
    {
      eyeOpenL: 0.92,
      eyeOpenR: 0.92,
      lowerLidRaiseL: 0.18,
      lowerLidRaiseR: 0.18,
      eyeSparkle: 0.42,
      gazeX: 0.56,
      gazeY: 0.28,
      browHeightL: 0.18,
      browHeightR: 0.14,
      browTiltL: 0.42,
      browTiltR: 0.42,
      browCurve: 0.68,
      browVisible: 0.78,
      mouthSmile: 0.16,
      mouthWidth: 0.62,
      mouthSkew: -0.18,
      blush: 0.64,
      headTilt: -0.22,
      headPitch: 0.18,
    },
    { handPose: 'hands_shy_fidget' },
  ),

  flustered_blush: defPreset(
    'flustered_blush',
    'Flustered',
    'warm_shy',
    '#b84868',
    false,
    {
      eyeOpenL: 1.05,
      eyeOpenR: 0.98,
      pupilScale: 1.04,
      eyeSparkle: 0.68,
      eyeTremble: 0.65,
      gazeX: 0.42,
      gazeY: 0.16,
      browHeightL: 0.38,
      browHeightR: 0.46,
      browTiltL: 0.58,
      browTiltR: 0.52,
      browCurve: 0.7,
      browVisible: 0.95,
      mouthSmile: -0.05,
      mouthWidth: 0.78,
      blush: 0.92,
      sweat: 0.42,
      headTilt: -0.18,
    },
    { eyeGlyphL: 'squiggly_fluster', mouthStyle: 'wavy_fluster', handPose: 'hands_shy_fidget' },
  ),

  beaming_joy: defPreset(
    'beaming_joy',
    'Beaming Joy',
    'warm_shy',
    '#2f8258',
    false,
    {
      eyeOpenL: 0.9,
      eyeOpenR: 0.9,
      upperLidCurveL: 0.85,
      upperLidCurveR: 0.85,
      lowerLidRaiseL: 0.78,
      lowerLidRaiseR: 0.78,
      eyeSparkle: 0.92,
      browHeightL: 0.45,
      browHeightR: 0.45,
      browCurve: 0.8,
      browVisible: 0.78,
      mouthSmile: 0.95,
      mouthOpen: 0.58,
      mouthWidth: 1.15,
      blush: 0.58,
    },
    {
      eyeGlyphL: 'arc_happy',
      mouthStyle: 'happy_D',
      handPose: 'hands_happy_clap',
      emoteCue: 'sparkle',
      maxPoseMs: 2100,
    },
  ),

  giggling_squint: defPreset(
    'giggling_squint',
    'Giggling',
    'warm_shy',
    '#3e8569',
    false,
    {
      eyeOpenL: 0.7,
      eyeOpenR: 0.7,
      upperLidCurveL: 0.75,
      upperLidCurveR: 0.75,
      lowerLidRaiseL: 0.7,
      lowerLidRaiseR: 0.7,
      browHeightL: 0.25,
      browHeightR: 0.34,
      browCurve: 0.75,
      browVisible: 0.68,
      mouthSmile: 0.82,
      mouthOpen: 0.25,
      mouthWidth: 0.96,
      mouthSkew: 0.16,
      blush: 0.54,
      headTilt: 0.28,
    },
    { eyeGlyphL: 'arc_happy', mouthStyle: 'cat_w', handPose: 'hands_shy_fidget', emoteCue: 'music' },
  ),

  touched_teary: defPreset(
    'touched_teary',
    'Touched Teary',
    'warm_shy',
    '#66548a',
    false,
    {
      eyeOpenL: 1.06,
      eyeOpenR: 1.06,
      lowerLidRaiseL: 0.42,
      lowerLidRaiseR: 0.42,
      pupilScale: 1.24,
      eyeSparkle: 0.92,
      eyeTremble: 0.55,
      browHeightL: 0.24,
      browHeightR: 0.24,
      browTiltL: 0.64,
      browTiltR: 0.64,
      browCurve: 0.78,
      browVisible: 0.88,
      mouthSmile: 0.42,
      mouthWidth: 0.74,
      blush: 0.62,
      tear: 0.92,
    },
    { handPose: 'hands_wistful_clutch' },
  ),

  adore_brief: defPreset(
    'adore_brief',
    'Adore Brief',
    'warm_shy',
    '#b55373',
    false,
    {
      eyeOpenL: 0.98,
      eyeOpenR: 0.98,
      upperLidCurveL: 0.32,
      upperLidCurveR: 0.32,
      lowerLidRaiseL: 0.52,
      lowerLidRaiseR: 0.52,
      pupilScale: 1.28,
      eyeSparkle: 0.95,
      browHeightL: 0.24,
      browHeightR: 0.24,
      browTiltL: 0.36,
      browTiltR: 0.36,
      browCurve: 0.85,
      browVisible: 0.75,
      mouthSmile: 0.72,
      mouthWidth: 0.94,
      blush: 0.74,
      headTilt: 0.24,
    },
    { handPose: 'hands_shy_fidget', maxPoseMs: 2200 },
  ),

  proud_puff: defPreset(
    'proud_puff',
    'Proud Puff',
    'warm_shy',
    '#7c5e32',
    false,
    {
      eyeOpenL: 0.85,
      eyeOpenR: 0.85,
      upperLidCurveL: 0.55,
      upperLidCurveR: 0.55,
      lowerLidRaiseL: 0.5,
      lowerLidRaiseR: 0.5,
      browHeightL: 0.44,
      browHeightR: 0.44,
      browTiltL: -0.12,
      browTiltR: -0.12,
      browCurve: 0.4,
      browVisible: 0.88,
      mouthSmile: 0.76,
      mouthWidth: 0.95,
      blush: 0.46,
      headPitch: -0.26,
    },
    { eyeGlyphL: 'arc_happy', mouthStyle: 'cat_w', handPose: 'hands_hips_pout', emoteCue: 'sparkle' },
  ),

  embarrassed_hide: defPreset(
    'embarrassed_hide',
    'Embarrassed',
    'warm_shy',
    '#a8425e',
    false,
    {
      eyeOpenL: 0.96,
      eyeOpenR: 0.96,
      pupilScale: 0.94,
      eyeSparkle: 0.55,
      eyeTremble: 0.75,
      gazeX: -0.34,
      gazeY: -0.18,
      browHeightL: 0.34,
      browHeightR: 0.38,
      browTiltL: 0.62,
      browTiltR: 0.62,
      browVisible: 0.92,
      mouthSmile: -0.15,
      mouthWidth: 0.64,
      blush: 0.96,
      sweat: 0.55,
      headPitch: 0.26,
    },
    { mouthStyle: 'lip_bite', handPose: 'hands_embarrassed_peek' },
  ),

  // ---- Family 4: Playful / Mischievous (6) ----
  smug_cat: defPreset(
    'smug_cat',
    'Smug Cat',
    'playful',
    '#673b73',
    false,
    {
      eyeOpenL: 0.62,
      eyeOpenR: 0.66,
      upperLidCurveL: -0.12,
      upperLidCurveR: -0.04,
      lowerLidRaiseL: 0.46,
      lowerLidRaiseR: 0.42,
      gazeX: 0.24,
      browHeightL: -0.16,
      browHeightR: 0.34,
      browTiltL: -0.22,
      browTiltR: 0.14,
      browCurve: 0.3,
      browVisible: 0.92,
      mouthSmile: 0.62,
      mouthWidth: 0.98,
      mouthSkew: 0.36,
      blush: 0.34,
      headTilt: -0.22,
    },
    { eyeGlyphL: 'crescent_smug', mouthStyle: 'cat_w', handPose: 'hands_hips_pout' },
  ),

  teasing_wink: defPreset(
    'teasing_wink',
    'Teasing Wink',
    'playful',
    '#7d4282',
    false,
    {
      eyeOpenL: 1.06,
      eyeOpenR: 0.12,
      upperLidCurveL: 0.16,
      upperLidCurveR: 0.75,
      lowerLidRaiseL: 0.22,
      lowerLidRaiseR: 0.65,
      eyeSparkle: 0.78,
      browHeightL: 0.36,
      browHeightR: -0.1,
      browTiltL: 0.08,
      browTiltR: 0.14,
      browCurve: 0.65,
      browVisible: 0.85,
      mouthSmile: 0.78,
      mouthWidth: 0.98,
      mouthSkew: 0.34,
      blush: 0.45,
      headTilt: 0.32,
    },
    { eyeGlyphL: 'normal', eyeGlyphR: 'wink_arc', mouthStyle: 'cat_w', handPose: 'hands_wave_greet' },
  ),

  scheming_grin: defPreset(
    'scheming_grin',
    'Scheming',
    'playful',
    '#573469',
    false,
    {
      eyeOpenL: 0.68,
      eyeOpenR: 0.6,
      upperLidCurveL: -0.42,
      upperLidCurveR: -0.52,
      lowerLidRaiseL: 0.52,
      lowerLidRaiseR: 0.52,
      pupilScale: 0.86,
      eyeSparkle: 0.62,
      browHeightL: -0.35,
      browHeightR: -0.1,
      browTiltL: -0.55,
      browTiltR: -0.45,
      browCurve: -0.3,
      browVisible: 0.98,
      mouthSmile: 0.82,
      mouthWidth: 1.16,
      mouthSkew: 0.48,
      gloom: 0.52,
      headPitch: 0.18,
    },
    { eyeGlyphL: 'crescent_smug', mouthStyle: 'cat_w', handPose: 'hands_scheming_rub' },
  ),

  cheeky_blep: defPreset(
    'cheeky_blep',
    'Cheeky Blep',
    'playful',
    '#8f497c',
    false,
    {
      eyeOpenL: 1.04,
      eyeOpenR: 0.16,
      upperLidCurveR: 0.7,
      lowerLidRaiseL: 0.25,
      lowerLidRaiseR: 0.6,
      eyeSparkle: 0.72,
      browHeightL: 0.32,
      browHeightR: 0.06,
      browCurve: 0.65,
      browVisible: 0.8,
      mouthSmile: 0.65,
      mouthOpen: 0.26,
      mouthWidth: 0.88,
      mouthSkew: 0.24,
      blush: 0.48,
      headTilt: 0.38,
    },
    { eyeGlyphL: 'normal', eyeGlyphR: 'wink_arc', mouthStyle: 'blep_tongue', handPose: 'hands_shrug_idk' },
  ),

  playful_spark: defPreset(
    'playful_spark',
    'Playful Spark',
    'playful',
    '#387a68',
    false,
    {
      eyeOpenL: 1.12,
      eyeOpenR: 1.08,
      pupilScale: 1.16,
      eyeSparkle: 0.9,
      browHeightL: 0.42,
      browHeightR: 0.52,
      browCurve: 0.72,
      browVisible: 0.82,
      mouthSmile: 0.84,
      mouthOpen: 0.38,
      mouthWidth: 1.05,
      blush: 0.46,
      headTilt: 0.22,
    },
    { mouthStyle: 'happy_D', handPose: 'hands_happy_clap', emoteCue: 'sparkle', maxPoseMs: 2000 },
  ),

  dramatic_gasp: defPreset(
    'dramatic_gasp',
    'Dramatic Gasp',
    'playful',
    '#4c5e99',
    false,
    {
      eyeOpenL: 1.32,
      eyeOpenR: 1.32,
      pupilScale: 0.78,
      eyeSparkle: 0.78,
      browHeightL: 0.92,
      browHeightR: 0.92,
      browTiltL: 0.22,
      browTiltR: 0.22,
      browCurve: 0.7,
      browVisible: 1.0,
      mouthSmile: -0.1,
      mouthOpen: 0.76,
      mouthWidth: 0.58,
      blush: 0.36,
    },
    { mouthStyle: 'oval_o', handPose: 'hands_startled_flinch', emoteCue: 'exclaim' },
  ),

  // ---- Family 5: Grumpy / Startled / Melancholy (8) ----
  pouty_cheeks: defPreset(
    'pouty_cheeks',
    'Pouty Cheeks',
    'grumpy_melancholy',
    '#944040',
    false,
    {
      eyeOpenL: 0.76,
      eyeOpenR: 0.76,
      upperLidCurveL: -0.48,
      upperLidCurveR: -0.48,
      lowerLidRaiseL: 0.32,
      lowerLidRaiseR: 0.32,
      gazeX: -0.22,
      browHeightL: -0.38,
      browHeightR: -0.38,
      browTiltL: -0.62,
      browTiltR: -0.62,
      browCurve: -0.35,
      browVisible: 0.98,
      mouthSmile: -0.48,
      mouthWidth: 0.58,
      mouthSkew: 0.22,
      blush: 0.5,
      cheekPuff: 0.95,
      headTilt: -0.24,
    },
    { mouthStyle: 'pout_puff', handPose: 'hands_hips_pout', emoteCue: 'anger' },
  ),

  huffy_glare: defPreset(
    'huffy_glare',
    'Huffy Glare',
    'grumpy_melancholy',
    '#8c2d2d',
    false,
    {
      eyeOpenL: 0.62,
      eyeOpenR: 0.62,
      upperLidCurveL: -0.78,
      upperLidCurveR: -0.78,
      lowerLidRaiseL: 0.28,
      lowerLidRaiseR: 0.28,
      pupilScale: 0.84,
      browHeightL: -0.58,
      browHeightR: -0.58,
      browTiltL: -0.88,
      browTiltR: -0.88,
      browCurve: -0.65,
      browVisible: 1.0,
      mouthSmile: -0.62,
      mouthWidth: 0.82,
      blush: 0.38,
      gloom: 0.35,
      cheekPuff: 0.45,
    },
    { mouthStyle: 'clean_curve', handPose: 'hands_hips_pout', emoteCue: 'anger' },
  ),

  tsundere_avert: defPreset(
    'tsundere_avert',
    'Tsundere Avert',
    'grumpy_melancholy',
    '#a3455c',
    false,
    {
      eyeOpenL: 0.82,
      eyeOpenR: 0.78,
      upperLidCurveL: -0.44,
      upperLidCurveR: -0.52,
      lowerLidRaiseL: 0.24,
      lowerLidRaiseR: 0.24,
      gazeX: -0.66,
      gazeY: 0.08,
      browHeightL: -0.24,
      browHeightR: -0.36,
      browTiltL: -0.52,
      browTiltR: -0.66,
      browCurve: -0.25,
      browVisible: 0.96,
      mouthSmile: -0.34,
      mouthWidth: 0.68,
      mouthSkew: -0.38,
      blush: 0.8,
      cheekPuff: 0.65,
      headTilt: 0.24,
    },
    { mouthStyle: 'pout_puff', handPose: 'hands_tsundere_turn' },
  ),

  startled_pinprick: defPreset(
    'startled_pinprick',
    'Startled!',
    'grumpy_melancholy',
    '#9e5a2b',
    false,
    {
      eyeOpenL: 1.34,
      eyeOpenR: 1.34,
      pupilScale: 0.56,
      eyeSparkle: 0.4,
      eyeTremble: 0.55,
      browHeightL: 0.95,
      browHeightR: 0.95,
      browTiltL: 0.28,
      browTiltR: 0.28,
      browCurve: 0.45,
      browVisible: 1.0,
      mouthSmile: -0.2,
      mouthOpen: 0.56,
      mouthWidth: 0.52,
      blush: 0.34,
    },
    { mouthStyle: 'oval_o', handPose: 'hands_startled_flinch', emoteCue: 'exclaim_question' },
  ),

  awkward_sweat: defPreset(
    'awkward_sweat',
    'Awkward Sweat',
    'grumpy_melancholy',
    '#4f6b8a',
    false,
    {
      eyeOpenL: 0.88,
      eyeOpenR: 0.94,
      gazeX: 0.46,
      gazeY: 0.1,
      browHeightL: 0.26,
      browHeightR: 0.08,
      browTiltL: 0.48,
      browTiltR: 0.42,
      browCurve: 0.55,
      browVisible: 0.92,
      mouthSmile: 0.24,
      mouthWidth: 0.82,
      mouthSkew: -0.32,
      blush: 0.4,
      sweat: 0.98,
    },
    { mouthStyle: 'wavy_fluster', handPose: 'hands_shrug_idk', emoteCue: 'sweat' },
  ),

  lonely_wistful: defPreset(
    'lonely_wistful',
    'Lonely Wistful',
    'grumpy_melancholy',
    '#4f4469',
    false,
    {
      eyeOpenL: 0.72,
      eyeOpenR: 0.72,
      upperLidCurveL: 0.1,
      upperLidCurveR: 0.1,
      lowerLidRaiseL: 0.22,
      lowerLidRaiseR: 0.22,
      eyeSparkle: 0.35,
      gazeY: 0.28,
      browHeightL: 0.08,
      browHeightR: 0.08,
      browTiltL: 0.68,
      browTiltR: 0.68,
      browCurve: 0.65,
      browVisible: 0.88,
      mouthSmile: -0.36,
      mouthWidth: 0.62,
      tear: 0.62,
      headPitch: 0.34,
      blush: 0.22,
    },
    { handPose: 'hands_wistful_clutch' },
  ),

  gloomy_shadow: defPreset(
    'gloomy_shadow',
    'Gloomy Shadow',
    'grumpy_melancholy',
    '#343852',
    false,
    {
      eyeOpenL: 0.58,
      eyeOpenR: 0.58,
      upperLidCurveL: -0.3,
      upperLidCurveR: -0.3,
      pupilScale: 0.82,
      eyeSparkle: 0.0,
      gazeY: 0.36,
      browHeightL: -0.34,
      browHeightR: -0.34,
      browTiltL: 0.56,
      browTiltR: 0.56,
      browCurve: 0.1,
      browVisible: 0.92,
      mouthSmile: -0.58,
      mouthWidth: 0.74,
      gloom: 0.98,
      tear: 0.35,
      headPitch: 0.44,
      blush: 0.12,
    },
    { handPose: 'hands_wistful_clutch', emoteCue: 'ellipsis' },
  ),

  dizzy_overwhelmed: defPreset(
    'dizzy_overwhelmed',
    'Dizzy Spiral',
    'grumpy_melancholy',
    '#735478',
    false,
    {
      eyeOpenL: 1.04,
      eyeOpenR: 1.04,
      eyeTremble: 0.8,
      browHeightL: 0.44,
      browHeightR: 0.28,
      browTiltL: 0.58,
      browTiltR: 0.52,
      browCurve: 0.5,
      browVisible: 0.92,
      mouthSmile: -0.12,
      mouthOpen: 0.34,
      mouthWidth: 0.78,
      blush: 0.62,
      sweat: 0.72,
      headTilt: 0.32,
    },
    { eyeGlyphL: 'spiral_dizzy', mouthStyle: 'wavy_fluster', handPose: 'hands_embarrassed_peek', emoteCue: 'sweat' },
  ),
};

export const MI_EXPRESSION_PRESET_LIST: readonly MiExpressionPreset[] = Object.values(
  MI_EXPRESSION_PRESETS,
);

export const MI_EXPRESSION_PRESET_IDS: readonly MiExpressionPresetId[] = Object.keys(
  MI_EXPRESSION_PRESETS,
) as MiExpressionPresetId[];

// Legacy & neural alias mapping so every existing emotion string resolves cleanly to one of the 39 presets
const LEGACY_EXPRESSION_ALIASES: Record<string, MiExpressionPresetId> = {
  neutral: 'neutral',
  content: 'soft_content',
  cozy: 'cozy_warm',
  focused: 'listening_intently',
  exploring: 'curious_headtilt',
  investigating: 'detective_peer',
  curious: 'curious_headtilt',
  happy: 'gentle_smile',
  joyful_giddy: 'beaming_joy',
  tender: 'adore_brief',
  awe_struck: 'fascinated_sparkle',
  surprised: 'dramatic_gasp',
  startled: 'startled_pinprick',
  confused: 'confused_tilt',
  restless: 'pondering_hmm',
  shy: 'shy_avert',
  bashful_flustered: 'flustered_blush',
  smug: 'smug_cat',
  mischievous: 'scheming_grin',
  annoyed: 'huffy_glare',
  pouty: 'pouty_cheeks',
  sulky: 'tsundere_avert',
  wistful: 'lonely_wistful',
  lonely: 'lonely_wistful',
  sad: 'gloomy_shadow',
  sleepy: 'sleepy_heavy',
  sleepy_drowsy: 'zen_peaceful',
};

export function resolveExpressionPresetId(raw: string | null | undefined): MiExpressionPresetId {
  if (!raw) return 'neutral';
  const clean = raw.trim().toLowerCase();
  if (clean in MI_EXPRESSION_PRESETS) {
    return clean as MiExpressionPresetId;
  }
  return LEGACY_EXPRESSION_ALIASES[clean] ?? 'neutral';
}

export function getExpressionPreset(raw: string | null | undefined): MiExpressionPreset {
  return MI_EXPRESSION_PRESETS[resolveExpressionPresetId(raw)];
}

// ============================================================================
// 3. Zero-GC 28-Channel Spring Rig Engine + Micro-Habits + Blink + Lip-Sync
// ============================================================================
export interface ExpressionRigUpdateInput {
  dt: number;
  elapsed: number;
  baseExpression: string;
  primaryReaction: string | null;
  secondaryTint: string | null;
  /** Weight of secondaryTint (0..0.48; clamped <= 0.30 for autonomous MoE traits) */
  secondaryWeight: number;
  /** Live 6-trait MoE weights [playful, shy, lonely, mischievous, dreamy, quirky] */
  moeWeights?: Float32Array | number[] | null;
  /** Gaze look offsets (-1..1) for gaze-coupled lids & brows */
  gazeX: number;
  gazeY: number;
  isWalking: boolean;
  isInspecting: boolean;
  isThinking: boolean;
  isNapping: boolean;
  isLateNight: boolean;
  /** Speech bubble typewriter character lip-sync */
  isSpeaking: boolean;
  speechChar: string;
  speechCharIndex: number;
  /** Live tuning parameters (read from miConfigRef.current.bodyAudio) */
  expressionIntensity: number;
  asymmetricBrowsEyes: boolean;
  idleMicroHabitsFreq: IdleMicroHabitsFreq;
  speechLipSyncEnabled: boolean;
  sketchbookFaceFxEnabled: boolean;
  blinkIntervalSec: number;
  blinkRateScale: number;
  /** Optional focus change sequence to trigger organic double-blink */
  focusChangeSeq?: number;
  /** Explicit pose override (e.g., wave/shrug/hop gesture) */
  handPoseOverride?: MiHandPoseId | null;
  /** Emotional continuity spring smoothing (0=Snappy, 0.55=Natural 0.45-0.70s, 1=Silky) */
  transitionSmoothing?: number;
  /** Suppresses idle micro-habits while lingeringIntensity >= 0.25 or grudgeScore >= 0.2 */
  allowMicroHabits?: boolean;
  /** True only for sharp flinches (startled_pinprick / dramatic_gasp) to stay snappy (~0.15s) */
  isSharpFlinch?: boolean;
}

export interface ExpressionRigRenderView {
  channels: Float32Array;
  eyeGlyphL: MiEyeGlyphKind;
  eyeGlyphR: MiEyeGlyphKind;
  mouthStyle: MiMouthStyleKind;
  handPose: MiHandPoseId;
  emoteCue: MiEmoteGlyphKind;
  blinkClosed: number;
  microSaccadeX: number;
  microSaccadeY: number;
  activePresetId: MiExpressionPresetId;
  activeMicroHabit: MiExpressionPresetId | null;
  tremblePhase: number;
  dirty: boolean;
}

const RESTING_MICRO_HABITS_DAY: readonly MiExpressionPresetId[] = [
  'curious_headtilt',
  'daydreaming',
  'zen_peaceful',
  'shy_avert',
  'pondering_hmm',
  'soft_content',
];

const RESTING_MICRO_HABITS_NIGHT: readonly MiExpressionPresetId[] = [
  'sleepy_heavy',
  'daydreaming',
  'zen_peaceful',
  'soft_content',
];

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function deterministicRand01(seed: number): number {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return x - Math.floor(x);
}

/**
 * Computes lip-sync mouth openness, width modifier, and subtle brow emphasis pulse
 * directly from the current typewriter character being spoken.
 */
export function sampleSpeechLipSync(
  isSpeaking: boolean,
  speechChar: string,
  speechCharIndex: number,
  elapsed: number,
): { open: number; widthAdd: number; browPulse: number } {
  if (!isSpeaking) {
    return { open: 0, widthAdd: 0, browPulse: 0 };
  }
  const ch = (speechChar || '').toLowerCase();
  if (!ch || ch === ' ' || ch === '.' || ch === ',' || ch === '…' || ch === '-' || ch === '\n') {
    return { open: 0.02, widthAdd: -0.05, browPulse: 0 };
  }
  if (ch === '!' || ch === '?') {
    return { open: 0.36, widthAdd: 0.04, browPulse: 0.24 };
  }
  const pulse = 0.85 + 0.15 * Math.sin(elapsed * 18.0 + speechCharIndex * 1.3);
  if ('aáàä'.includes(ch)) {
    return { open: 0.82 * pulse, widthAdd: 0.14, browPulse: 0.14 };
  }
  if ('eéèiíì'.includes(ch)) {
    return { open: 0.52 * pulse, widthAdd: 0.2, browPulse: 0.1 };
  }
  if ('oóòuúùw'.includes(ch)) {
    return { open: 0.56 * pulse, widthAdd: -0.22, browPulse: 0.08 };
  }
  if ('mbp'.includes(ch)) {
    return { open: 0.08, widthAdd: -0.08, browPulse: 0.04 };
  }
  return { open: 0.36 * pulse, widthAdd: 0.04, browPulse: 0.06 };
}

/**
 * Picks a gentle contextual MoE trait tint preset (always clamped <= 0.30 weight)
 * so Mi's face subtly carries her living personality without locking into peak poses.
 */
export function pickMoETraitTint(
  moeWeights: Float32Array | number[] | null | undefined,
  activePreset: MiExpressionPresetId,
): { preset: MiExpressionPresetId | null; weight: number } {
  if (!moeWeights || moeWeights.length < 6) {
    return { preset: null, weight: 0 };
  }
  const playful = moeWeights[0] ?? 0;
  const shy = moeWeights[1] ?? 0;
  const lonely = moeWeights[2] ?? 0;
  const mischievous = moeWeights[3] ?? 0;
  const dreamy = moeWeights[4] ?? 0;
  const quirky = moeWeights[5] ?? 0;

  // Classic nuanced personality synergy: pouty + high Shy => tsundere blush/avert hint!
  if (activePreset === 'pouty_cheeks' && shy > 0.24) {
    return { preset: 'tsundere_avert', weight: clamp((shy - 0.18) * 0.65, 0, 0.28) };
  }
  // Curious + high Mischievous => slight one-brow arch!
  if ((activePreset === 'curious_headtilt' || activePreset === 'neutral') && mischievous > 0.26) {
    return { preset: 'quizzical_onebrow', weight: clamp((mischievous - 0.2) * 0.55, 0, 0.25) };
  }
  // Calm resting + dreamy => gentle daydreaming softness
  if (activePreset === 'neutral' && dreamy > 0.32) {
    return { preset: 'daydreaming', weight: clamp((dreamy - 0.25) * 0.5, 0, 0.22) };
  }
  if (activePreset === 'neutral' && shy > 0.34) {
    return { preset: 'shy_avert', weight: clamp((shy - 0.26) * 0.42, 0, 0.2) };
  }
  if (activePreset === 'neutral' && lonely > 0.38) {
    return { preset: 'lonely_wistful', weight: clamp((lonely - 0.32) * 0.42, 0, 0.2) };
  }
  if (activePreset === 'neutral' && (playful > 0.34 || quirky > 0.34)) {
    return { preset: 'soft_content', weight: clamp((Math.max(playful, quirky) - 0.28) * 0.5, 0, 0.24) };
  }
  return { preset: null, weight: 0 };
}

export class MiExpressionRigEngine {
  public readonly current = new Float32Array(NEUTRAL_CHANNELS);
  public readonly velocity = new Float32Array(EXPRESSION_CHANNEL_COUNT);
  public readonly target = new Float32Array(NEUTRAL_CHANNELS);
  private readonly lastDrawn = new Float32Array(EXPRESSION_CHANNEL_COUNT);
  private hasDrawnOnce = false;

  // Multi-pattern organic blink state
  private blinkTimer = 2.6;
  private blinkElapsed = 0;
  private blinkPhase: 'open' | 'closing' | 'double_gap' | 'double_closing' = 'open';
  private blinkDuration = 0.11;
  private blinkClosed = 0;
  private lastFocusSeq = -1;

  // Micro-saccade state (0.4° - 1.2° subtle pupil shifts every 1.2s - 3.5s)
  private saccadeTimer = 1.6;
  private saccadeTargetX = 0;
  private saccadeTargetY = 0;
  private saccadeX = 0;
  private saccadeY = 0;
  private randCounter = 1;

  // Quiet idle micro-habits (every 8s - 20s, brief 1.2s - 2.6s duration, zero hearts)
  private nextMicroHabitInSec = 10.5;
  private microHabitRemainingSec = 0;
  private activeMicroHabit: MiExpressionPresetId | null = null;
  private microHabitCursor = 0;

  // Pose TTL safeguard (e.g. hands_happy_clap strictly <= 2.2s)
  private currentHandPose: MiHandPoseId = 'hands_rest';
  private currentHandPoseAgeSec = 0;

  // Discrete last-drawn tracking for epsilon dirty check
  private lastGlyphL: MiEyeGlyphKind = 'normal';
  private lastGlyphR: MiEyeGlyphKind = 'normal';
  private lastMouthStyle: MiMouthStyleKind = 'clean_curve';
  private lastBlinkQuant = 0;
  private lastGazeQuantX = 0;
  private lastGazeQuantY = 0;
  private lastTrembleBucket = 0;

  // Pre-allocated output view (zero per-frame allocations!)
  private readonly view: ExpressionRigRenderView = {
    channels: this.current,
    eyeGlyphL: 'normal',
    eyeGlyphR: 'normal',
    mouthStyle: 'clean_curve',
    handPose: 'hands_rest',
    emoteCue: 'none',
    blinkClosed: 0,
    microSaccadeX: 0,
    microSaccadeY: 0,
    activePresetId: 'neutral',
    activeMicroHabit: null,
    tremblePhase: 0,
    dirty: true,
  };

  private nextRand(): number {
    this.randCounter += 1;
    return deterministicRand01(this.randCounter * 3.17);
  }

  public step(input: ExpressionRigUpdateInput): ExpressionRigRenderView {
    const dt = clamp(Number.isFinite(input.dt) ? input.dt : 0.016, 0.001, 0.05);
    const hasPrimaryReaction = Boolean(input.primaryReaction && input.primaryReaction.trim().length > 0);

    // 1. Update Quiet Idle Micro-Habits (ONLY when calm resting & not sulking/lingering)
    if (
      hasPrimaryReaction ||
      input.isNapping ||
      input.isSpeaking ||
      input.idleMicroHabitsFreq === 'off' ||
      input.allowMicroHabits === false
    ) {
      this.microHabitRemainingSec = 0;
      this.activeMicroHabit = null;
    } else if (this.microHabitRemainingSec > 0) {
      this.microHabitRemainingSec -= dt;
      if (this.microHabitRemainingSec <= 0) {
        this.microHabitRemainingSec = 0;
        this.activeMicroHabit = null;
      }
    } else {
      this.nextMicroHabitInSec -= dt;
      if (this.nextMicroHabitInSec <= 0) {
        const pool = input.isLateNight ? RESTING_MICRO_HABITS_NIGHT : RESTING_MICRO_HABITS_DAY;
        this.activeMicroHabit = pool[this.microHabitCursor % pool.length];
        this.microHabitCursor += 1;
        this.microHabitRemainingSec = 1.3 + this.nextRand() * 1.25; // 1.3s - 2.55s brief beat
        const minGap = input.idleMicroHabitsFreq === 'lively' ? 7.5 : 11.0;
        const span = input.idleMicroHabitsFreq === 'lively' ? 7.0 : 9.0;
        this.nextMicroHabitInSec = minGap + this.nextRand() * span; // 8s - 20s
      }
    }

    // 2. Resolve Base + Primary Reaction + Secondary Tint presets
    const baseId = resolveExpressionPresetId(input.baseExpression);
    const activeId: MiExpressionPresetId = hasPrimaryReaction
      ? resolveExpressionPresetId(input.primaryReaction)
      : this.activeMicroHabit ?? baseId;
    const activePreset = MI_EXPRESSION_PRESETS[activeId];

    // Secondary tint: explicit Developer Lab picker OR live MoE trait flavor (clamped <= 0.30!)
    let secPreset: MiExpressionPreset | null = null;
    let secWeight = 0;
    if (input.secondaryTint && input.secondaryTint.trim().length > 0) {
      const secId = resolveExpressionPresetId(input.secondaryTint);
      if (secId !== activeId) {
        secPreset = MI_EXPRESSION_PRESETS[secId];
        secWeight = clamp(input.secondaryWeight, 0, 0.48);
      }
    } else if (!input.isNapping) {
      const moeTint = pickMoETraitTint(input.moeWeights, activeId);
      if (moeTint.preset && moeTint.preset !== activeId && moeTint.weight > 0.01) {
        secPreset = MI_EXPRESSION_PRESETS[moeTint.preset];
        secWeight = Math.min(0.3, moeTint.weight);
      }
    }

    // 3. Assemble Blended 28-Channel Target in-place (zero allocations)
    const intensity = clamp(input.expressionIntensity, 0.4, 1.5);
    const actCh = activePreset.channels;
    const secCh = secPreset ? secPreset.channels : null;
    const tArr = this.target;

    for (let i = 0; i < EXPRESSION_CHANNEL_COUNT; i++) {
      let raw = actCh[i];
      if (secCh && secWeight > 0) {
        raw = raw * (1 - secWeight) + secCh[i] * secWeight;
      }
      // Scale expression intensity around the neutral baseline
      const neut = NEUTRAL_CHANNELS[i];
      tArr[i] = neut + (raw - neut) * intensity;
    }

    // 4. Optional Symmetry Enforcement when "Asymmetric Brows & Eyes" is toggled OFF
    if (!input.asymmetricBrowsEyes) {
      const avgOpen = 0.5 * (tArr[CH_EYE_OPEN_L] + tArr[CH_EYE_OPEN_R]);
      tArr[CH_EYE_OPEN_L] = avgOpen;
      tArr[CH_EYE_OPEN_R] = avgOpen;
      const avgUpper = 0.5 * (tArr[CH_UPPER_LID_CURVE_L] + tArr[CH_UPPER_LID_CURVE_R]);
      tArr[CH_UPPER_LID_CURVE_L] = avgUpper;
      tArr[CH_UPPER_LID_CURVE_R] = avgUpper;
      const avgLower = 0.5 * (tArr[CH_LOWER_LID_RAISE_L] + tArr[CH_LOWER_LID_RAISE_R]);
      tArr[CH_LOWER_LID_RAISE_L] = avgLower;
      tArr[CH_LOWER_LID_RAISE_R] = avgLower;
      const avgBrowH = 0.5 * (tArr[CH_BROW_HEIGHT_L] + tArr[CH_BROW_HEIGHT_R]);
      tArr[CH_BROW_HEIGHT_L] = avgBrowH;
      tArr[CH_BROW_HEIGHT_R] = avgBrowH;
      const avgBrowT = 0.5 * (tArr[CH_BROW_TILT_L] + tArr[CH_BROW_TILT_R]);
      tArr[CH_BROW_TILT_L] = avgBrowT;
      tArr[CH_BROW_TILT_R] = avgBrowT;
      tArr[CH_MOUTH_SKEW] *= 0.2;
    }

    // 5. Gaze-Coupled Eyelids & Brows (natural life even at calm resting states)
    const gx = clamp(input.gazeX, -1, 1);
    const gy = clamp(input.gazeY, -1, 1);
    // Looking down (+gy) gently lowers upper lid & relaxes brows; looking up (-gy) opens slightly
    const gazeLidShift = -gy * 0.085;
    const sideSquint = Math.max(0, Math.abs(gx) - 0.45) * 0.14;
    tArr[CH_EYE_OPEN_L] = clamp(tArr[CH_EYE_OPEN_L] + gazeLidShift - sideSquint * 0.4, 0.02, 1.35);
    tArr[CH_EYE_OPEN_R] = clamp(tArr[CH_EYE_OPEN_R] + gazeLidShift - sideSquint * 0.4, 0.02, 1.35);
    tArr[CH_LOWER_LID_RAISE_L] = clamp(tArr[CH_LOWER_LID_RAISE_L] + sideSquint, 0, 1);
    tArr[CH_LOWER_LID_RAISE_R] = clamp(tArr[CH_LOWER_LID_RAISE_R] + sideSquint, 0, 1);
    tArr[CH_BROW_HEIGHT_L] = clamp(tArr[CH_BROW_HEIGHT_L] - gy * 0.14, -1, 1);
    tArr[CH_BROW_HEIGHT_R] = clamp(tArr[CH_BROW_HEIGHT_R] - gy * 0.14, -1, 1);

    // 6. Micro-Saccades (0.4° - 1.2° pupil shifts every 1.2s - 3.5s when inspecting or thinking)
    this.saccadeTimer -= dt;
    if (this.saccadeTimer <= 0) {
      const amp = input.isInspecting || input.isThinking ? 0.095 : 0.045;
      this.saccadeTargetX = (this.nextRand() * 2 - 1) * amp;
      this.saccadeTargetY = (this.nextRand() * 2 - 1) * (amp * 0.65);
      this.saccadeTimer = 1.2 + this.nextRand() * 2.3;
    }
    const sacLerp = 1 - Math.exp(-18 * dt);
    this.saccadeX += (this.saccadeTargetX - this.saccadeX) * sacLerp;
    this.saccadeY += (this.saccadeTargetY - this.saccadeY) * sacLerp;

    // 7. Speech-Bubble Character-Synced Lip & Brow Animation
    if (input.speechLipSyncEnabled && input.isSpeaking) {
      const lip = sampleSpeechLipSync(true, input.speechChar, input.speechCharIndex, input.elapsed);
      tArr[CH_MOUTH_OPEN] = clamp(Math.max(tArr[CH_MOUTH_OPEN] * 0.35, lip.open), 0, 1);
      tArr[CH_MOUTH_WIDTH] = clamp(tArr[CH_MOUTH_WIDTH] + lip.widthAdd, 0.3, 1.35);
      tArr[CH_BROW_HEIGHT_L] = clamp(tArr[CH_BROW_HEIGHT_L] + lip.browPulse, -1, 1);
      tArr[CH_BROW_HEIGHT_R] = clamp(tArr[CH_BROW_HEIGHT_R] + lip.browPulse, -1, 1);
    }

    // 8. Sketchbook Face FX Toggle (cleanly gates blush hatch/gloom/tears/sweat/cheek-puff)
    if (!input.sketchbookFaceFxEnabled) {
      tArr[CH_BLUSH] = Math.min(tArr[CH_BLUSH], 0.34);
      tArr[CH_GLOOM_SHADOW] = 0;
      tArr[CH_TEAR_GLINT] = 0;
      tArr[CH_SWEAT_DROP] = 0;
      tArr[CH_CHEEK_PUFF] = 0;
    }

    // Clamp all channel targets to safe physical ranges
    tArr[CH_PUPIL_SCALE] = clamp(tArr[CH_PUPIL_SCALE], 0.55, 1.35);
    tArr[CH_EYE_SPARKLE] = clamp(tArr[CH_EYE_SPARKLE], 0, 1);
    tArr[CH_EYE_TREMBLE] = clamp(tArr[CH_EYE_TREMBLE], 0, 1);
    tArr[CH_BROW_TILT_L] = clamp(tArr[CH_BROW_TILT_L], -1, 1);
    tArr[CH_BROW_TILT_R] = clamp(tArr[CH_BROW_TILT_R], -1, 1);
    tArr[CH_BROW_CURVE] = clamp(tArr[CH_BROW_CURVE], -1, 1);
    tArr[CH_MOUTH_SMILE] = clamp(tArr[CH_MOUTH_SMILE], -1, 1);
    tArr[CH_MOUTH_OPEN] = clamp(tArr[CH_MOUTH_OPEN], 0, 1);
    tArr[CH_MOUTH_WIDTH] = clamp(tArr[CH_MOUTH_WIDTH], 0.3, 1.35);
    tArr[CH_MOUTH_SKEW] = clamp(tArr[CH_MOUTH_SKEW], -1, 1);
    tArr[CH_BLUSH] = clamp(tArr[CH_BLUSH], 0, 1);
    tArr[CH_GLOOM_SHADOW] = clamp(tArr[CH_GLOOM_SHADOW], 0, 1);
    tArr[CH_TEAR_GLINT] = clamp(tArr[CH_TEAR_GLINT], 0, 1);
    tArr[CH_SWEAT_DROP] = clamp(tArr[CH_SWEAT_DROP], 0, 1);
    tArr[CH_CHEEK_PUFF] = clamp(tArr[CH_CHEEK_PUFF], 0, 1);
    tArr[CH_BROW_VISIBLE] = clamp(tArr[CH_BROW_VISIBLE], 0, 1);

    // 9. Critically-Damped Spring Integration across all 28 channels (zero allocations!)
    // Mood transitions blend smoothly over ~0.45s-0.70s (scaled by transitionSmoothing),
    // while sharp flinches (startled_pinprick / dramatic_gasp) snap crisply (~0.15s).
    const smoothNorm = clamp(input.transitionSmoothing ?? 0.55, 0, 1);
    const sharpNow =
      Boolean(input.isSharpFlinch) ||
      activeId === 'startled_pinprick' ||
      activeId === 'dramatic_gasp';
    const baseMoodOmega = 10.2 - smoothNorm * 4.2; // 10.2 (Snappy) -> ~7.9 (Natural 0.55s) -> 6.0 (Silky 0.72s)
    const omega = sharpNow ? 22.0 : hasPrimaryReaction ? baseMoodOmega * 1.18 : baseMoodOmega;
    const cArr = this.current;
    const vArr = this.velocity;
    const expTerm = Math.exp(-omega * dt);

    for (let i = 0; i < EXPRESSION_CHANNEL_COUNT; i++) {
      // Speech mouth channels track even snappier for crisp lip-sync
      const w = input.isSpeaking && (i === CH_MOUTH_OPEN || i === CH_MOUTH_WIDTH) ? 26.0 : omega;
      const e = w === omega ? expTerm : Math.exp(-w * dt);
      const diff = cArr[i] - tArr[i];
      const temp = (vArr[i] + w * diff) * dt;
      vArr[i] = (vArr[i] - w * temp) * e;
      cArr[i] = tArr[i] + (diff + temp) * e;
    }

    // 10. Organic Multi-Pattern Blinking (normal, quick double-blink on focus shift, slow heavy at night)
    this.stepOrganicBlink(dt, input, activeId);

    // 11. Resolve Discrete Glyphs & Coordinated Orb-Hand Pose (with <= 2.2s clap safeguard)
    let glyphL = activePreset.eyeGlyphL;
    let glyphR = activePreset.eyeGlyphR;
    if (!input.asymmetricBrowsEyes && glyphL !== glyphR) {
      glyphR = glyphL;
    }

    let resolvedPose: MiHandPoseId = input.handPoseOverride ?? activePreset.handPose;
    // Calm resting state ALWAYS uses hands_rest (except brief quiet micro-habit chin/yawn)
    if (!hasPrimaryReaction && !input.handPoseOverride && !this.activeMicroHabit) {
      resolvedPose = 'hands_rest';
    }
    if (resolvedPose !== this.currentHandPose) {
      this.currentHandPose = resolvedPose;
      this.currentHandPoseAgeSec = 0;
    } else {
      this.currentHandPoseAgeSec += dt;
    }
    const maxPoseSec =
      resolvedPose === 'hands_happy_clap'
        ? 2.2
        : activePreset.maxPoseMs
          ? activePreset.maxPoseMs / 1000
          : 99;
    if (this.currentHandPoseAgeSec > maxPoseSec) {
      resolvedPose = 'hands_rest';
    }

    // 12. Epsilon Dirty Check (> 0.002) so MiFaceCanvas only redraws when visibly changed!
    let dirty = !this.hasDrawnOnce;
    if (!dirty) {
      for (let i = 0; i < EXPRESSION_CHANNEL_COUNT; i++) {
        if (Math.abs(cArr[i] - this.lastDrawn[i]) > EXPRESSION_DIRTY_EPSILON) {
          dirty = true;
          break;
        }
      }
    }
    const blinkQuant = Math.round(this.blinkClosed * 50);
    const gazeQuantX = Math.round((gx + this.saccadeX) * 80);
    const gazeQuantY = Math.round((gy + this.saccadeY) * 80);
    const trembleBucket = cArr[CH_EYE_TREMBLE] > 0.06 ? Math.floor(input.elapsed * 24) : 0;

    if (
      !dirty &&
      (glyphL !== this.lastGlyphL ||
        glyphR !== this.lastGlyphR ||
        activePreset.mouthStyle !== this.lastMouthStyle ||
        blinkQuant !== this.lastBlinkQuant ||
        gazeQuantX !== this.lastGazeQuantX ||
        gazeQuantY !== this.lastGazeQuantY ||
        trembleBucket !== this.lastTrembleBucket)
    ) {
      dirty = true;
    }

    if (dirty) {
      this.hasDrawnOnce = true;
      this.lastDrawn.set(cArr);
      this.lastGlyphL = glyphL;
      this.lastGlyphR = glyphR;
      this.lastMouthStyle = activePreset.mouthStyle;
      this.lastBlinkQuant = blinkQuant;
      this.lastGazeQuantX = gazeQuantX;
      this.lastGazeQuantY = gazeQuantY;
      this.lastTrembleBucket = trembleBucket;
    }

    this.view.eyeGlyphL = glyphL;
    this.view.eyeGlyphR = glyphR;
    this.view.mouthStyle = activePreset.mouthStyle;
    this.view.handPose = resolvedPose;
    this.view.emoteCue = activePreset.emoteCue;
    this.view.blinkClosed = this.blinkClosed;
    this.view.microSaccadeX = this.saccadeX;
    this.view.microSaccadeY = this.saccadeY;
    this.view.activePresetId = activeId;
    this.view.activeMicroHabit = this.activeMicroHabit;
    this.view.tremblePhase = input.elapsed * 32.0;
    this.view.dirty = dirty;
    return this.view;
  }

  private stepOrganicBlink(
    dt: number,
    input: ExpressionRigUpdateInput,
    activeId: MiExpressionPresetId,
  ): void {
    const isSleepy =
      input.isNapping || input.isLateNight || activeId === 'sleepy_heavy' || activeId === 'zen_peaceful';
    const focusSeq = input.focusChangeSeq ?? -1;
    const focusChanged = focusSeq >= 0 && this.lastFocusSeq >= 0 && focusSeq !== this.lastFocusSeq;
    this.lastFocusSeq = focusSeq;

    // Trigger an occasional quick double-blink when changing focus
    if (focusChanged && this.blinkPhase === 'open' && !isSleepy && this.nextRand() < 0.45) {
      this.blinkPhase = 'closing';
      this.blinkElapsed = 0;
      this.blinkDuration = 0.09;
      this.blinkTimer = -1; // flag for double blink follow-up
    }

    if (this.blinkPhase === 'open') {
      const rate = clamp(input.blinkRateScale, 0.3, 2.2);
      const baseInterval = clamp(input.blinkIntervalSec, 1.5, 8.0);
      this.blinkTimer -= dt * rate;
      this.blinkClosed = 0;
      if (this.blinkTimer <= 0) {
        this.blinkPhase = 'closing';
        this.blinkElapsed = 0;
        const roll = this.nextRand();
        if (isSleepy) {
          this.blinkDuration = 0.24; // slow heavy sleepy blink
          this.blinkTimer = baseInterval * (0.7 + this.nextRand() * 0.65);
        } else if (roll < 0.18) {
          this.blinkDuration = 0.088; // quick double-blink first half
          this.blinkTimer = -1;
        } else {
          this.blinkDuration = 0.11; // crisp normal blink
          this.blinkTimer = baseInterval * (0.65 + this.nextRand() * 0.7);
        }
      }
      return;
    }

    this.blinkElapsed += dt;
    if (this.blinkPhase === 'closing') {
      const p = clamp(this.blinkElapsed / this.blinkDuration, 0, 1);
      this.blinkClosed = Math.sin(p * Math.PI);
      if (p >= 1) {
        this.blinkClosed = 0;
        if (this.blinkTimer < 0) {
          this.blinkPhase = 'double_gap';
          this.blinkElapsed = 0;
        } else {
          this.blinkPhase = 'open';
        }
      }
      return;
    }

    if (this.blinkPhase === 'double_gap') {
      this.blinkClosed = 0;
      if (this.blinkElapsed >= 0.075) {
        this.blinkPhase = 'double_closing';
        this.blinkElapsed = 0;
        this.blinkDuration = 0.092;
      }
      return;
    }

    // double_closing
    const p = clamp(this.blinkElapsed / this.blinkDuration, 0, 1);
    this.blinkClosed = Math.sin(p * Math.PI);
    if (p >= 1) {
      this.blinkClosed = 0;
      this.blinkPhase = 'open';
      const baseInterval = clamp(input.blinkIntervalSec, 1.5, 8.0);
      this.blinkTimer = baseInterval * (0.75 + this.nextRand() * 0.65);
    }
  }
}

// ============================================================================
// 4. Smart Dialogue & Neural Expression Router + Poke/Caress Escalation
// ============================================================================
export interface DialogueExpressionCue {
  preset: MiExpressionPresetId;
  handPose: MiHandPoseId;
  emoteCue: MiEmoteGlyphKind;
  heartsAllowed: boolean;
}

/**
 * Escalates poke reactions organically across consecutive taps:
 * 1 -> startled_pinprick, 2 -> pouty_cheeks, 3 -> huffy_glare, 4+ -> tsundere_avert.
 * Strictly ZERO hearts!
 */
export function selectEscalatingPokeExpression(pokeStreak: number): {
  preset: MiExpressionPresetId;
  emoteGlyph: 'exclaim' | 'anger';
  handPose: MiHandPoseId;
} {
  if (pokeStreak <= 1) {
    return {
      preset: 'startled_pinprick',
      emoteGlyph: 'exclaim',
      handPose: 'hands_startled_flinch',
    };
  }
  if (pokeStreak === 2) {
    return {
      preset: 'pouty_cheeks',
      emoteGlyph: 'anger',
      handPose: 'hands_hips_pout',
    };
  }
  if (pokeStreak === 3) {
    return {
      preset: 'huffy_glare',
      emoteGlyph: 'anger',
      handPose: 'hands_hips_pout',
    };
  }
  return {
    preset: 'tsundere_avert',
    emoteGlyph: 'anger',
    handPose: 'hands_tsundere_turn',
  };
}

/**
 * Progresses gentle caress expressions gracefully:
 * 0 -> shy_avert, 1 -> gentle_smile, 2 -> cozy_warm, 3+ -> brief flustered_blush.
 */
export function selectProgressingCaressExpression(
  caressCount: number,
  emotionHint?: 'shy' | 'sleepy' | null,
): {
  preset: MiExpressionPresetId;
  handPose: MiHandPoseId;
} {
  if (emotionHint === 'sleepy') {
    return { preset: 'sleepy_heavy', handPose: 'hands_rest' };
  }
  const step = Math.max(0, caressCount) % 4;
  if (step === 0 || (emotionHint === 'shy' && step === 1)) {
    return { preset: 'shy_avert', handPose: 'hands_shy_fidget' };
  }
  if (step === 1) {
    return { preset: 'gentle_smile', handPose: 'hands_rest' };
  }
  if (step === 2) {
    return { preset: 'cozy_warm', handPose: 'hands_rest' };
  }
  return { preset: 'flustered_blush', handPose: 'hands_shy_fidget' };
}

/**
 * Maps subtle user/Mi dialogue cues, punctuation, and active 6-trait MoE weights
 * across all 39 nuanced expression presets + matching hand choreography + brief head-emote.
 */
export function routeDialogueExpression(params: {
  userText?: string;
  replyText?: string;
  baseMood?: string;
  moeWeights?: {
    playful?: number;
    shy?: number;
    lonely?: number;
    mischievous?: number;
    dreamy?: number;
    quirky?: number;
  };
  timeOfDay?: string;
}): DialogueExpressionCue {
  const combined = `${params.userText ?? ''} ${params.replyText ?? ''}`.toLowerCase();
  const reply = (params.replyText ?? '').toLowerCase();
  const user = (params.userText ?? '').toLowerCase();
  const moe = params.moeWeights ?? {};

  const make = (preset: MiExpressionPresetId, heartsAllowed = false): DialogueExpressionCue => {
    const def = MI_EXPRESSION_PRESETS[preset];
    return {
      preset,
      handPose: def.handPose,
      emoteCue: def.emoteCue,
      heartsAllowed,
    };
  };

  // Explicit high-nuance dialogue patterns
  if (/\b(goodnight|good night|sleepy|yawn|tired|bedtime|nap)\b/.test(combined)) {
    return make('sleepy_heavy');
  }
  if (/\b(miss you|missed you|lonely|all alone|come back soon)\b/.test(combined)) {
    return make('lonely_wistful');
  }
  if (/\b(sorry|apologize|my fault|oops|uh oh|awkward)\b/.test(combined)) {
    return make('awkward_sweat');
  }
  if (/\b(hehe|heh|blep|gotcha|sneaky|scheme|secret plan)\b/.test(reply)) {
    return (moe.mischievous ?? 0) > 0.24 ? make('scheming_grin') : make('smug_cat');
  }
  if (/\b(hmph|hmpf|mph|stop poking|hey!|don't tease|not fair)\b/.test(reply)) {
    return (moe.shy ?? 0) > 0.24 ? make('tsundere_avert') : make('pouty_cheeks');
  }
  if (/\b(woah|whoa|amazing|sparkl|magic|incredible|ooh)\b/.test(combined)) {
    return make('fascinated_sparkle');
  }
  if (/\b(aha!|eureka|figured it out|i know!|got it!)\b/.test(reply)) {
    return make('eureka_aha');
  }
  if (/\b(wait\b|hold on|what\?!|huh\?!|no way)\b/.test(combined)) {
    return make('dramatic_gasp');
  }
  if (/\b(cute|pretty|adorable|love you|best friend|sweetheart|good girl)\b/.test(user)) {
    if ((moe.shy ?? 0) > 0.22) return make('flustered_blush', true);
    if ((moe.dreamy ?? 0) > 0.25) return make('touched_teary', true);
    return make('adore_brief', true);
  }
  if (/\b(proud|nailed it|did it|masterpiece|great job)\b/.test(combined)) {
    return make('proud_puff');
  }
  if (/\b(teas|wink|cheeky|silly|prank|bet you)\b/.test(combined)) {
    return (moe.playful ?? 0) > 0.24 ? make('cheeky_blep') : make('teasing_wink');
  }
  if (/\b(dizzy|overwhelm|too much|spinning|brain full)\b/.test(combined)) {
    return make('dizzy_overwhelmed');
  }
  if (/\b(draw|sketch|paint|chalk|easel|butterfly|flower|garden|rain|drizzle|clouds)\b/.test(combined)) {
    if (reply.includes('?')) return make('curious_headtilt');
    return /\b(sparkl|pretty|love|yay)\b/.test(reply) ? make('fascinated_sparkle') : make('detective_peer');
  }
  if (/\b(really\?|are you sure|suspicious|doubt|hmm)\b/.test(combined)) {
    return reply.includes('hmm') ? make('pondering_hmm') : make('skeptical_squint');
  }
  if (reply.includes('?') || user.includes('?')) {
    return (moe.quirky ?? 0) > 0.22 || (moe.mischievous ?? 0) > 0.22
      ? make('quizzical_onebrow')
      : make('curious_headtilt');
  }
  if (reply.includes('...') && !reply.includes('!')) {
    if ((moe.dreamy ?? 0) > 0.24 || params.timeOfDay === 'twilight') return make('daydreaming');
    if ((moe.shy ?? 0) > 0.24) return make('shy_avert');
    return make('pondering_hmm');
  }
  if (reply.includes('!')) {
    return (moe.playful ?? 0) > 0.24 ? make('playful_spark') : make('beaming_joy');
  }

  // Fallback to clean baseMood mapping
  const mapped = resolveExpressionPresetId(params.baseMood);
  return make(mapped, mapped === 'adore_brief' || mapped === 'touched_teary');
}
