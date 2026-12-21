import type { HairColorId, TouchZone } from '../types';
import { resolveMouthViseme } from './miFaceRenderer';

export type MiRigHitboxZone = 'head' | 'face' | 'beret' | 'hands' | 'body';

export const HAIR_COLOR_HEX_MAP: Record<HairColorId, string> = {
  midnight: '#363063',
  espresso: '#2a2530',
  walnut: '#4c383d',
  auburn: '#693640',
  honey: '#968065',
};

export function mapHairColorToHex(hairColor: HairColorId): string {
  return HAIR_COLOR_HEX_MAP[hairColor] ?? HAIR_COLOR_HEX_MAP.midnight;
}

export function mapRigZoneToTouchZone(zone: MiRigHitboxZone): TouchZone {
  switch (zone) {
    case 'face':
      return 'cheek';
    case 'hands':
      return 'hand';
    case 'beret':
      return 'beret';
    case 'head':
      return 'head';
    case 'body':
    default:
      return 'body';
  }
}

export function getRigZoneHoverLabel(zone: MiRigHitboxZone): string {
  switch (zone) {
    case 'head':
      return 'mi’s head · drag to pat · tap to poke';
    case 'face':
      return 'mi’s cheeks · gently rub or tap';
    case 'beret':
      return 'mi’s beret · tap to toggle';
    case 'hands':
      return 'mi’s hand · tap to hold';
    case 'body':
    default:
      return 'mi · hold to comfort · tap to poke';
  }
}

export function computeSpeakOpenPulse(
  isTypingSpeech: boolean,
  speechChar: string,
  speechCharIndex: number,
): number {
  if (!isTypingSpeech) return 0;
  const viseme = resolveMouthViseme(speechChar, speechCharIndex);
  switch (viseme) {
    case 'open_D':
      return 0.94;
    case 'half_open':
      return 0.62;
    case 'small_o':
      return 0.36;
    case 'closed':
    default:
      return 0.04;
  }
}

export function computeNightFactor(ambientLightLevel: number): number {
  if (!Number.isFinite(ambientLightLevel)) return 0;
  return Math.max(0, Math.min(1, (0.82 - ambientLightLevel) / 0.65));
}

const ZONE_PRIORITY: Record<MiRigHitboxZone, number> = {
  beret: 5,
  hands: 4,
  face: 3,
  head: 2,
  body: 1,
};

export interface HitboxCandidate {
  zone: MiRigHitboxZone;
  distance: number;
  visible: boolean;
}

/**
 * Picks the best hitbox zone from raycaster intersections against MiCharacterRig's hitboxes,
 * ignoring hidden hitboxes (like the beret when wearHat is false) and preferring specific zones
 * when two hitboxes are at nearly the same distance.
 */
export function selectBestRigHitbox(candidates: HitboxCandidate[]): MiRigHitboxZone | null {
  const active = candidates.filter((c) => c.visible);
  if (active.length === 0) return null;

  active.sort((a, b) => {
    const distDiff = a.distance - b.distance;
    if (Math.abs(distDiff) > 0.22) return distDiff;
    return ZONE_PRIORITY[b.zone] - ZONE_PRIORITY[a.zone];
  });
  return active[0].zone;
}

export const RESTING_FACE_EMOTIONS = new Set<string>([
  'neutral',
  'content',
  'cozy',
  'focused',
  'exploring',
  'investigating',
]);

const URGENT_FACE_EMOTIONS = new Set<string>([
  'startled',
  'surprised',
  'awe_struck',
  'pouty',
  'sulky',
  'annoyed',
  'sleepy_drowsy',
]);

const HAPPY_SQUINT_EMOTIONS = new Set<string>([
  'happy',
  'tender',
  'joyful_giddy',
]);

export interface EmotionRoutingInput {
  manualOverride: string | null;
  isNapping: boolean;
  isDrawing: boolean;
  isThinking: boolean;
  isWindingCarousel: boolean;
  isSwingingNet: boolean;
  butterflyPerchOnMi: string;
  isWalking: boolean;
  dominantEmotion: string;
  mood: string;
}

/**
 * Routes Mi's live neural emotion + embodied activity + manual preview override
 * into the exact canonical emotion string expected by MiFaceCanvas.
 */
export function resolveTargetRigEmotion(input: EmotionRoutingInput): string {
  const manual = input.manualOverride?.trim().toLowerCase();
  if (manual) return manual;

  if (input.isNapping) return 'sleepy_drowsy';
  if (input.butterflyPerchOnMi && input.butterflyPerchOnMi !== 'none') return 'curious';
  if (input.isDrawing) return 'focused';
  if (input.isSwingingNet) return 'curious';
  if (input.isWindingCarousel) return 'happy';
  if (input.isThinking) return 'focused';

  const dom = (input.dominantEmotion || '').trim().toLowerCase();
  const mood = (input.mood || '').trim().toLowerCase();

  if (mood === 'confused') return 'confused';
  if (mood === 'annoyed' && dom !== 'pouty' && dom !== 'sulky' && dom !== 'annoyed') {
    return 'annoyed';
  }
  if (mood === 'surprised' && dom !== 'startled' && dom !== 'awe_struck' && dom !== 'surprised') {
    return 'surprised';
  }
  if (mood === 'sleepy' && dom !== 'sleepy_drowsy') {
    return 'sleepy';
  }

  if (input.isWalking && (dom === 'cozy' || dom === 'neutral')) {
    return 'exploring';
  }

  return dom || mood || 'neutral';
}

export interface EmotionTransitionState {
  currentEmotion: string;
  heldSec: number;
  pendingEmotion: string | null;
  pendingSec: number;
}

export function createEmotionTransitionState(initial = 'neutral'): EmotionTransitionState {
  return {
    currentEmotion: initial,
    heldSec: 1.0,
    pendingEmotion: null,
    pendingSec: 0,
  };
}

/**
 * Hysteresis transition controller for automatic facial emotions:
 * - Manual overrides and urgent reactions (startled, surprised, pouty, sulky, sleep, etc.) switch immediately.
 * - Calm automatic emotions require brief stability (0.26s) and minimum dwell (0.65s) so boundary noise never flickers Mi's eyes.
 */
export function stepEmotionTransition(
  state: EmotionTransitionState,
  targetEmotion: string,
  dt: number,
  immediate: boolean,
  minHoldSec = 0.65,
): { emotion: string; changed: boolean } {
  const safeDt = Number.isFinite(dt) && dt > 0 ? Math.min(dt, 0.25) : 0;
  const target = (targetEmotion || 'neutral').trim().toLowerCase();

  if (target === state.currentEmotion) {
    state.heldSec += safeDt;
    state.pendingEmotion = null;
    state.pendingSec = 0;
    return { emotion: state.currentEmotion, changed: false };
  }

  if (immediate || URGENT_FACE_EMOTIONS.has(target)) {
    state.currentEmotion = target;
    state.heldSec = 0;
    state.pendingEmotion = null;
    state.pendingSec = 0;
    return { emotion: state.currentEmotion, changed: true };
  }

  state.heldSec += safeDt;
  if (state.pendingEmotion === target) {
    state.pendingSec += safeDt;
  } else {
    state.pendingEmotion = target;
    state.pendingSec = safeDt;
  }

  const MIN_HOLD_SEC = Number.isFinite(minHoldSec) ? Math.max(0.4, minHoldSec) : 0.65;
  const STABILITY_SEC = 0.26;
  if (state.heldSec >= MIN_HOLD_SEC && state.pendingSec >= STABILITY_SEC) {
    state.currentEmotion = target;
    state.heldSec = 0;
    state.pendingEmotion = null;
    state.pendingSec = 0;
    return { emotion: state.currentEmotion, changed: true };
  }

  return { emotion: state.currentEmotion, changed: false };
}

export interface RawFaceChannels {
  eyelidDroop?: number;
  eyeSquintHappy?: number;
  browTilt?: number;
  mouthCurve?: number;
  mouthOpen?: number;
  blushIntensity?: number;
  blinkRateScale?: number;
}

export interface ResolvedFaceChannels {
  eyelidDroop: number;
  eyeSquintHappy: number;
  browTilt: number;
  mouthCurve: number;
  mouthOpen: number;
  blushIntensity: number;
  blinkRateScale: number;
}

function clamp01(v: number | undefined, fallback: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clampRange(v: number | undefined, fallback: number, lo: number, hi: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return v < lo ? lo : v > hi ? hi : v;
}

function manualBlushPreset(emotion: string): number {
  if (emotion === 'bashful_flustered') return 0.82;
  if (emotion === 'shy') return 0.64;
  if (emotion === 'joyful_giddy') return 0.56;
  if (emotion === 'happy' || emotion === 'tender') return 0.48;
  if (emotion === 'pouty' || emotion === 'sulky') return 0.42;
  return 0.26;
}

/**
 * Sanitizes continuous MoE facial outputs before feeding MiCharacterRig / MiFaceCanvas:
 * - Suppresses neural baseline mouthOpen leakage when silent so resting & expressive mouths never accidentally turn into a speaking 'o'.
 * - Gates eyeSquintHappy below 0.86 for non-happy emotions so curious/shy/smug/etc. are never hijacked into happy crescents.
 * - Isolates manual preview overrides so every single expression renders 1:1 cleanly.
 */
export function resolveRigFaceChannels(params: {
  emotion: string;
  manualOverride: boolean;
  isTypingSpeech: boolean;
  isNapping: boolean;
  rawExpr: RawFaceChannels;
}): ResolvedFaceChannels {
  const emo = (params.emotion || 'neutral').trim().toLowerCase();
  const isHappySquint = HAPPY_SQUINT_EMOTIONS.has(emo);
  const isResting = RESTING_FACE_EMOTIONS.has(emo);

  if (params.manualOverride) {
    return {
      eyelidDroop: emo === 'sleepy_drowsy' ? 1 : emo === 'sleepy' ? 0.72 : 0,
      eyeSquintHappy: isHappySquint ? 0.92 : 0,
      browTilt: 0,
      mouthCurve: 0,
      mouthOpen: 0,
      blushIntensity: manualBlushPreset(emo),
      blinkRateScale: emo === 'sleepy_drowsy' || emo === 'sleepy' ? 0.55 : 1.0,
    };
  }

  const rawSquint = clamp01(params.rawExpr.eyeSquintHappy, 0);
  const rawBlush = clamp01(params.rawExpr.blushIntensity, 0.24);

  return {
    eyelidDroop: params.isNapping ? 1 : clamp01(params.rawExpr.eyelidDroop, 0),
    eyeSquintHappy: isHappySquint ? rawSquint : Math.min(0.72, rawSquint),
    browTilt: clampRange(params.rawExpr.browTilt, 0, -1, 1),
    mouthCurve: clampRange(params.rawExpr.mouthCurve, 0, -1, 1),
    // Keep mouthOpen at 0 while silent so neural rest bias never triggers MiFaceCanvas's openAmt > 0.16 speaking branch;
    // while speaking, speakOpen drives crisp typewriter lip-sync directly.
    mouthOpen: 0,
    blushIntensity: isResting ? Math.min(0.68, rawBlush) : rawBlush,
    blinkRateScale: clampRange(params.rawExpr.blinkRateScale, 1, 0.45, 1.85),
  };
}

// ---------------------------------------------------------------------------
// Live "Thinking" Tell (Zero-Allocation Procedural Micro-Behavior)
// ---------------------------------------------------------------------------

export const THINKING_HEAD_ROLL_RAD = (9 * Math.PI) / 180; // ±9° gentle head roll
export const THINKING_HEAD_PITCH_UP_RAD = -(4 * Math.PI) / 180; // +4° upward pitch (negative X = chin up)

export interface ThinkingTellState {
  blend: number;
  elapsedSec: number;
  rollSign: number;
  wasThinking: boolean;
}

export interface ThinkingTellOutput {
  blend: number;
  headRollRad: number;
  headPitchRad: number;
  eyeYawBiasRad: number;
  eyePitchBiasRad: number;
  torsoShiftRollRad: number;
  handHeightOffset: number;
  handAsymmetry: number;
}

export function createThinkingTellState(): ThinkingTellState {
  return {
    blend: 0,
    elapsedSec: 0,
    rollSign: 1,
    wasThinking: false,
  };
}

/**
 * Steps Mi's live "Thinking" physical tell while `isThinking` is true:
 * - Gentle head roll (±9°) + slight upward pitch (+4°)
 * - Eyes glance up-and-away ("finding words")
 * - Subtle hip/torso weight shift + low-amplitude hand/arm fidget
 * - Smoothly blends back to 0 (eyes returning to user) as reply starts speaking.
 */
export function stepThinkingTell(
  state: ThinkingTellState,
  isThinking: boolean,
  isSpeaking: boolean,
  dt: number,
  out: ThinkingTellOutput = {
    blend: 0,
    headRollRad: 0,
    headPitchRad: 0,
    eyeYawBiasRad: 0,
    eyePitchBiasRad: 0,
    torsoShiftRollRad: 0,
    handHeightOffset: 0,
    handAsymmetry: 0,
  },
): ThinkingTellOutput {
  const safeDt = Number.isFinite(dt) && dt > 0 ? Math.min(dt, 0.08) : 0;

  if (isThinking && !state.wasThinking) {
    state.rollSign = -state.rollSign;
    state.elapsedSec = 0;
  }
  state.wasThinking = isThinking;

  const targetBlend = isThinking ? 1 : 0;
  const dampRate = isThinking ? 5.2 : isSpeaking ? 9.5 : 6.5;
  state.blend += (targetBlend - state.blend) * (1 - Math.exp(-dampRate * safeDt));
  if (state.blend < 0.001 && !isThinking) {
    state.blend = 0;
  }

  if (state.blend > 0) {
    state.elapsedSec += safeDt;
  }

  const b = state.blend;
  const sway = Math.sin(state.elapsedSec * 1.45);
  const fidget = Math.sin(state.elapsedSec * 2.65 + 0.7);
  const eyeDrift = Math.sin(state.elapsedSec * 0.95);

  out.blend = b;
  out.headRollRad = b * state.rollSign * THINKING_HEAD_ROLL_RAD * (0.88 + 0.12 * sway);
  out.headPitchRad = b * THINKING_HEAD_PITCH_UP_RAD;
  out.eyeYawBiasRad = b * state.rollSign * (0.24 + 0.08 * eyeDrift);
  out.eyePitchBiasRad = b * -0.19; // Upward eye drift on 2D face canvas (negative Y = up)
  out.torsoShiftRollRad = b * state.rollSign * 0.028 * (0.65 + 0.35 * sway);
  out.handHeightOffset = b * (0.032 + 0.014 * fidget);
  out.handAsymmetry = b * state.rollSign * (0.22 + 0.12 * Math.cos(state.elapsedSec * 1.9));
  return out;
}

