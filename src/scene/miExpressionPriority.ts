/**
 * Strict 2-Tier Expression Priority Resolver & Calm Resting Homeostasis
 *
 * Eliminates expression lock-in where high baseline affection/valence/trust or
 * butterfly watching kept Mi permanently stuck in `joyful_giddy` / `tender` / `happy`
 * (`^ ^` eyes, both orb hands raised, continuous floating pink hearts).
 *
 * Priority 1 — Active Timed Reaction (discrete events ONLY):
 *   - Developer Lab manual override (`manualOverride`, ~5.0s timer)
 *   - Bonk (`isBonkedNow`) -> 'annoyed' (zero hearts)
 *   - Poke (`isPokeReactionNow`, ~2.5s) -> pokeEmotionKind ('pouty' | 'annoyed' | 'surprised', zero hearts)
 *   - Active Caress (`isCaressReactionNow`, active stroke + 1.5s afterglow) -> caressEmotionKind ('happy' | 'shy' | 'sleepy')
 *   - Startle (`isStartledNow`) -> 'startled' (zero hearts)
 *   - Timed Chat / Gift / Drawing Reaction (`reactionEmotion` while nowMs < reactionExpiresAt, ~3.0-4.0s)
 *
 * Priority 2 — Calm Resting State (whenever NO timed reaction is active):
 *   - Napping -> 'sleepy_drowsy'
 *   - Drawing / Thinking -> 'focused' (matte-ink open eyes)
 *   - Watching butterflies, inspecting props, watching user draw, swinging net, winding carousel -> 'curious' (matte-ink open eyes)
 *   - Late night with low energy -> 'sleepy' (gentle)
 *   - Idle, listening, walking -> 'neutral' (matte-ink open eyes, orb hands resting at sides)
 *   - NEVER 'joyful_giddy', 'tender', 'happy' (`^ ^` eyes), raised cheering hands, or floating hearts at rest!
 */

import type { MiEmoteGlyphKind } from '../components/MiCharacterModel';

export const CALM_RESTING_VALENCE = 0.08;
export const CALM_RESTING_AROUSAL = 0.22;

export const POKE_REACTION_TTL_MS = 2500;
export const CARESS_AFTERGLOW_TTL_MS = 1500;
export const CARESS_HEART_GLYPH_TTL_MS = 1100;
export const DEFAULT_TIMED_REACTION_TTL_MS = 3500;
export const LLM_CHAT_EXPRESSION_TTL_MS = 7000;
export const DEV_LAB_MANUAL_EMOTION_TTL_MS = 5000;

export interface ExpressionPriorityInput {
  nowMs: number;
  // Priority 1: discrete active timed reactions
  manualOverride: string | null;
  isBonkedNow: boolean;
  isPokeReactionNow: boolean;
  pokeEmotionKind: string;
  pokeEmoteKind: 'exclaim' | 'anger';
  isCaressReactionNow: boolean;
  caressEmotionKind: string;
  isCaressHeartActive: boolean;
  isStartledNow: boolean;
  reactionEmotion: string | null;
  reactionExpiresAt: number;
  reactionEmoteGlyph: MiEmoteGlyphKind | null;
  // Explicit transient glyphs
  isQuestionEmoteNow: boolean;
  showEmoteGlyphs: boolean;
  // Layer B: optional lingering emotional state (grudge, warm afterglow, smug, wistful)
  lingeringEmotion?: string | null;
  // Soft non-overriding micro-expressions (shy gaze aversion, post-drawing check-in)
  microExpression?: string | null;
  // Crisp 350ms fast-touch startled_pinprick flash before settling into shy/pouty
  isStartleFlashNow?: boolean;
  // Priority 2: calm resting context
  isNapping: boolean;
  isDrawing: boolean;
  isThinking: boolean;
  isWindingCarousel: boolean;
  isSwingingNet: boolean;
  isWatchingButterfly: boolean;
  isWatchingDrawing: boolean;
  isInspecting: boolean;
  isLateNightLowEnergy: boolean;
  isWalking: boolean;
}

export interface ExpressionPriorityResult {
  emotion: string;
  tier: 'reaction' | 'resting';
  immediate: boolean;
  emoteOverride: MiEmoteGlyphKind | undefined;
  reactionExpired: boolean;
  wantStormCloud: boolean;
}

/**
 * Pure, zero-allocation-friendly (when passed an optional `out` object) 2-tier resolver.
 */
export function resolveExpressionPriority(
  input: ExpressionPriorityInput,
  out?: ExpressionPriorityResult,
): ExpressionPriorityResult {
  const res: ExpressionPriorityResult = out ?? {
    emotion: 'neutral',
    tier: 'resting',
    immediate: false,
    emoteOverride: undefined,
    reactionExpired: false,
    wantStormCloud: false,
  };

  const hasReaction =
    input.reactionEmotion !== null &&
    input.reactionEmotion.trim().length > 0 &&
    input.nowMs < input.reactionExpiresAt;
  const reactionExpired =
    input.reactionEmotion !== null && input.nowMs >= input.reactionExpiresAt;

  res.reactionExpired = reactionExpired;
  res.wantStormCloud = false;

  // ============================================================================
  // PRIORITY 1: Active Timed Reactions (discrete events ONLY)
  // ============================================================================
  const manual = input.manualOverride?.trim().toLowerCase();
  if (manual) {
    res.emotion = manual;
    res.tier = 'reaction';
    res.immediate = true;
    res.emoteOverride = undefined;
    res.wantStormCloud = input.showEmoteGlyphs && manual === 'sad';
    return res;
  }

  if (input.isBonkedNow) {
    res.emotion = 'annoyed';
    res.tier = 'reaction';
    res.immediate = true;
    res.emoteOverride = 'bonked';
    return res;
  }

  if (input.isStartleFlashNow) {
    res.emotion = 'startled_pinprick';
    res.tier = 'reaction';
    res.immediate = true;
    res.emoteOverride = 'exclaim';
    return res;
  }

  if (input.isPokeReactionNow) {
    res.emotion = input.pokeEmotionKind;
    res.tier = 'reaction';
    res.immediate = true;
    res.emoteOverride = input.pokeEmoteKind;
    return res;
  }

  if (input.isCaressReactionNow) {
    res.emotion = input.caressEmotionKind;
    res.tier = 'reaction';
    res.immediate = true;
    // Floating heart glyph ONLY during active stroke tick, never stuck on afterglow/idle
    res.emoteOverride = input.isCaressHeartActive ? 'heart' : 'none';
    return res;
  }

  if (input.isStartledNow) {
    res.emotion = 'startled';
    res.tier = 'reaction';
    res.immediate = true;
    res.emoteOverride = 'exclaim';
    return res;
  }

  if (hasReaction) {
    const reactEmo = input.reactionEmotion!.trim().toLowerCase();
    res.emotion = reactEmo;
    res.tier = 'reaction';
    res.immediate = true;
    const isSadStorm = input.showEmoteGlyphs && reactEmo === 'sad';
    res.wantStormCloud = isSadStorm;
    if (input.reactionEmoteGlyph) {
      res.emoteOverride = input.reactionEmoteGlyph;
    } else if (isSadStorm) {
      res.emoteOverride = 'none';
    } else if (input.isQuestionEmoteNow) {
      res.emoteOverride = 'question';
    } else {
      res.emoteOverride = undefined;
    }
    return res;
  }

  // ============================================================================
  // LAYER B: Lingering Emotional State (grudge sulk, warm afterglow, smug, wistful)
  // Decays naturally over 25s–100s; NEVER spawns looping hearts.
  // ============================================================================
  const lingering = input.lingeringEmotion?.trim().toLowerCase();
  if (lingering && lingering !== 'neutral' && !input.isNapping) {
    res.emotion = lingering;
    res.tier = 'resting';
    res.immediate = false;
    res.emoteOverride = input.isQuestionEmoteNow ? 'question' : undefined;
    return res;
  }

  // Soft non-overriding micro-expression (e.g. shy gaze aversion / post-drawing check-in)
  const micro = input.microExpression?.trim().toLowerCase();
  if (micro && micro !== 'neutral' && !input.isNapping && !input.isThinking && !input.isDrawing) {
    res.emotion = micro;
    res.tier = 'resting';
    res.immediate = false;
    res.emoteOverride = input.isQuestionEmoteNow ? 'question' : undefined;
    return res;
  }

  // ============================================================================
  // PRIORITY 2: Calm Resting State (default whenever no timed reaction is active)
  // Matte-ink open eyes & orb hands resting naturally at her sides.
  // NEVER joyful_giddy, tender, happy (^ ^ eyes), or floating hearts at rest!
  // ============================================================================
  res.tier = 'resting';
  res.immediate = false;
  res.emoteOverride = input.isQuestionEmoteNow ? 'question' : undefined;

  if (input.isNapping) {
    res.emotion = 'sleepy_drowsy';
    return res;
  }
  if (input.isDrawing || input.isThinking) {
    res.emotion = 'focused';
    return res;
  }
  if (
    input.isWatchingButterfly ||
    input.isWatchingDrawing ||
    input.isInspecting ||
    input.isSwingingNet ||
    input.isWindingCarousel
  ) {
    res.emotion = 'curious';
    return res;
  }
  if (input.isLateNightLowEnergy) {
    res.emotion = 'sleepy';
    return res;
  }

  res.emotion = 'neutral';
  return res;
}

/**
 * Computes calm homeostatic relaxation of resting valence & arousal toward neutral
 * (`valence ~ 0.08`, `arousal ~ 0.22`) whenever `moodBaselineLock` is OFF and no active
 * interaction/nudge is keeping mood elevated.
 */
export function decayRestingAffectiveCore(
  valence: number,
  arousal: number,
  dtSec: number,
  moodDriftSpeed: number,
  moodBaselineLock: boolean,
  hasActiveStimulus: boolean,
): { valence: number; arousal: number } {
  if (moodBaselineLock || hasActiveStimulus || dtSec <= 0) {
    return { valence, arousal };
  }
  const safeRate = Math.max(0.2, Math.min(2.5, Number.isFinite(moodDriftSpeed) ? moodDriftSpeed : 1));
  // Smooth ~6.5s exponential time-constant back toward calm neutral baseline
  const alpha = 1 - Math.exp((-dtSec * safeRate) / 6.5);
  return {
    valence: valence + (CALM_RESTING_VALENCE - valence) * alpha,
    arousal: arousal + (CALM_RESTING_AROUSAL - arousal) * alpha,
  };
}

/**
 * Sanitizes persisted `localStorage` resting valence/arousal on startup so an old
 * stuck session never boots Mi into a saturated peak state.
 */
export function clampBootAffectiveState(
  valence: number,
  arousal: number,
): { valence: number; arousal: number } {
  const safeV = Number.isFinite(valence) ? valence : CALM_RESTING_VALENCE;
  const safeA = Number.isFinite(arousal) ? arousal : CALM_RESTING_AROUSAL;
  return {
    valence: Math.max(-0.22, Math.min(0.24, safeV)),
    arousal: Math.max(0.14, Math.min(0.36, safeA)),
  };
}
