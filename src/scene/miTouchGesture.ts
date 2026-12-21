/**
 * Mutually Exclusive Mi Touch Gesture State Machine & Reaction Pools (`miTouchGesture.ts`)
 * ---------------------------------------------------------------------------------------
 * Pure, zero-allocation state machine separating quick pokes from deliberate head/body caresses.
 *
 * Strict invariants:
 * 1. `pointerdown` on Mi NEVER immediately triggers poke, caress, hearts, or speech.
 * 2. Tiny touch jitter (< 24px) is ignored while in `'pending_mi'`.
 * 3. `'pending_mi' -> 'caressing'` requires ALL of:
 *    - pointer still on/near Mi,
 *    - cumulativeStrokePx >= 28px, AND
 *    - elapsedMs >= 160ms.
 * 4. Once `'caressing'` starts, `didCaressThisGesture` becomes `true` permanently for the gesture,
 *    camera orbit is locked, caress particles are throttled (>= 450ms), and caress speech is
 *    throttled (>= 3500ms). Releasing NEVER fires a poke.
 * 5. `'poke'` fires ONLY on `pointerup` when `phase === 'pending_mi'`, `didCaressThisGesture === false`,
 *    `elapsedMs <= 300ms`, AND `cumulativeStrokePx < 16px`.
 */

import type { CompanionMood } from '../types';
import type { MiEmotionName, MiEmoteGlyphKind } from '../components/MiCharacterModel';

export type MiTouchState = 'idle' | 'pending_mi' | 'caressing' | 'orbiting';
export type MiTouchZoneKind = 'head' | 'cheek' | 'beret' | 'hand' | 'body';
export type MiInteractionType = 'none' | 'poke' | 'caress';

export const MI_TOUCH_JITTER_IGNORE_PX = 24;
export const MI_CARESS_MIN_STROKE_PX = 28;
export const MI_CARESS_MIN_ELAPSED_MS = 160;
export const MI_POKE_MAX_ELAPSED_MS = 300;
export const MI_POKE_MAX_STROKE_PX = 16;
export const MI_CARESS_PARTICLE_THROTTLE_MS = 450;
export const MI_CARESS_SPEECH_COOLDOWN_MS = 3500;

export interface MiTouchMachineState {
  phase: MiTouchState;
  zone: MiTouchZoneKind;
  downTime: number;
  downX: number;
  downY: number;
  lastX: number;
  lastY: number;
  cumulativeStrokePx: number;
  didCaressThisGesture: boolean;
  lastCaressParticleAt: number;
  lastCaressSpeechAt: number;
  lastStrokeDirX: number;
}

export interface MiTouchMoveOutcome {
  phase: MiTouchState;
  lockOrbit: boolean;
  emitCaressParticle: boolean;
  emitCaressSpeech: boolean;
  leanDir: number;
}

export interface MiTouchReleaseOutcome {
  action: 'none' | 'poke' | 'beret_tap' | 'caress_end';
  lockOrbit: false;
}

export function createMiTouchMachineState(): MiTouchMachineState {
  return {
    phase: 'idle',
    zone: 'body',
    downTime: 0,
    downX: 0,
    downY: 0,
    lastX: 0,
    lastY: 0,
    cumulativeStrokePx: 0,
    didCaressThisGesture: false,
    lastCaressParticleAt: -10_000,
    lastCaressSpeechAt: -10_000,
    lastStrokeDirX: 1,
  };
}

/**
 * Step 1: Pointer pressed on Mi. Never fires poke, caress, hearts, or speech here.
 */
export function onMiPointerDown(
  state: MiTouchMachineState,
  nowMs: number,
  x: number,
  y: number,
  zone: MiTouchZoneKind,
): void {
  state.phase = 'pending_mi';
  state.zone = zone;
  state.downTime = nowMs;
  state.downX = x;
  state.downY = y;
  state.lastX = x;
  state.lastY = y;
  state.cumulativeStrokePx = 0;
  state.didCaressThisGesture = false;
  state.lastCaressParticleAt = -10_000;
}

/**
 * Step 2: Pointer moved while tracking an active Mi touch gesture.
 * Mutates `state` in place (zero allocations when reusing `out`).
 */
export function onMiPointerMove(
  state: MiTouchMachineState,
  nowMs: number,
  x: number,
  y: number,
  isNearMi: boolean,
  out: MiTouchMoveOutcome = {
    phase: 'idle',
    lockOrbit: false,
    emitCaressParticle: false,
    emitCaressSpeech: false,
    leanDir: 1,
  },
): MiTouchMoveOutcome {
  out.emitCaressParticle = false;
  out.emitCaressSpeech = false;
  out.lockOrbit = state.phase === 'caressing';
  out.leanDir = state.lastStrokeDirX;

  if (state.phase === 'idle' || state.phase === 'orbiting') {
    out.phase = state.phase;
    out.lockOrbit = false;
    return out;
  }

  const dx = x - state.lastX;
  const dy = y - state.lastY;
  const stepPx = Math.hypot(dx, dy);
  state.lastX = x;
  state.lastY = y;

  if (Math.abs(dx) > 0.5) {
    state.lastStrokeDirX = dx >= 0 ? 1 : -1;
    out.leanDir = state.lastStrokeDirX;
  }

  state.cumulativeStrokePx += stepPx;
  const elapsedMs = nowMs - state.downTime;

  if (state.phase === 'pending_mi') {
    // Ignore tiny mobile touch jitter (< 24px)
    if (state.cumulativeStrokePx < MI_TOUCH_JITTER_IGNORE_PX) {
      out.phase = 'pending_mi';
      out.lockOrbit = false;
      return out;
    }

    // If the user dragged far off Mi, hand off cleanly to camera orbit (never poke on release)
    if (!isNearMi && state.cumulativeStrokePx >= MI_CARESS_MIN_STROKE_PX) {
      state.phase = 'orbiting';
      out.phase = 'orbiting';
      out.lockOrbit = false;
      return out;
    }

    // Transition pending_mi -> caressing ONLY when ALL 3 criteria hold
    if (
      isNearMi &&
      state.cumulativeStrokePx >= MI_CARESS_MIN_STROKE_PX &&
      elapsedMs >= MI_CARESS_MIN_ELAPSED_MS
    ) {
      state.phase = 'caressing';
      state.didCaressThisGesture = true;
      state.lastCaressParticleAt = nowMs;
      out.phase = 'caressing';
      out.lockOrbit = true;
      out.emitCaressParticle = true;
      if (nowMs - state.lastCaressSpeechAt >= MI_CARESS_SPEECH_COOLDOWN_MS) {
        state.lastCaressSpeechAt = nowMs;
        out.emitCaressSpeech = true;
      }
      return out;
    }

    out.phase = 'pending_mi';
    out.lockOrbit = false;
    return out;
  }

  // Already in `'caressing'`
  state.didCaressThisGesture = true;
  out.phase = 'caressing';
  out.lockOrbit = true;

  if (isNearMi && stepPx >= 1.5) {
    if (nowMs - state.lastCaressParticleAt >= MI_CARESS_PARTICLE_THROTTLE_MS) {
      state.lastCaressParticleAt = nowMs;
      out.emitCaressParticle = true;
    }
    if (nowMs - state.lastCaressSpeechAt >= MI_CARESS_SPEECH_COOLDOWN_MS) {
      state.lastCaressSpeechAt = nowMs;
      out.emitCaressSpeech = true;
    }
  }

  return out;
}

/**
 * Step 3: Pointer released or cancelled.
 * Enforces strict mutual exclusion: caresses NEVER fire poke on release.
 */
export function onMiPointerUpOrCancel(
  state: MiTouchMachineState,
  nowMs: number,
  isCancel = false,
): MiTouchReleaseOutcome {
  const prevPhase = state.phase;
  const didCaress = state.didCaressThisGesture;
  const elapsedMs = nowMs - state.downTime;
  const strokePx = state.cumulativeStrokePx;
  const zone = state.zone;

  // Always reset back to idle cleanly
  state.phase = 'idle';
  state.didCaressThisGesture = false;
  state.cumulativeStrokePx = 0;

  if (prevPhase === 'idle') {
    return { action: 'none', lockOrbit: false };
  }

  if (prevPhase === 'caressing' || didCaress) {
    return { action: 'caress_end', lockOrbit: false };
  }

  if (
    !isCancel &&
    prevPhase === 'pending_mi' &&
    !didCaress &&
    elapsedMs <= MI_POKE_MAX_ELAPSED_MS &&
    strokePx < MI_POKE_MAX_STROKE_PX
  ) {
    if (zone === 'beret') {
      return { action: 'beret_tap', lockOrbit: false };
    }
    return { action: 'poke', lockOrbit: false };
  }

  return { action: 'none', lockOrbit: false };
}

// ---------------------------------------------------------------------------
// Strictly Separated Reaction Pools: POKE vs. CARESS
// ---------------------------------------------------------------------------

export const MI_POKE_LINES: readonly string[] = [
  '...hey.',
  "...don't poke.",
  '...what?',
  '...ow.',
  '...stop that.',
];

export const MI_CARESS_LINES: readonly string[] = [
  '...warm.',
  '...nice.',
  '...mm.',
  '...stay.',
];

export interface MiPokeReactionSpec {
  interactionType: 'poke';
  text: string;
  mood: Extract<CompanionMood, 'annoyed' | 'surprised'>;
  rigEmotion: Extract<MiEmotionName, 'surprised' | 'pouty' | 'annoyed'>;
  emoteGlyph: Extract<MiEmoteGlyphKind, 'exclaim' | 'anger'>;
  hearts: false;
}

export interface MiCaressReactionSpec {
  interactionType: 'caress';
  text: string;
  mood: Extract<CompanionMood, 'happy' | 'sleepy'>;
  rigEmotion: Extract<MiEmotionName, 'happy' | 'shy' | 'sleepy'>;
  emoteGlyph: 'heart';
  hearts: true;
}

/**
 * Pure poke reaction selector:
 * - Strictly NO hearts (`hearts: false`)
 * - Strictly annoyed/pouty/surprised expression (NEVER happy/sleepy)
 * - Strictly short poke-only lines (NEVER warm/squishy/affectionate lines)
 */
export function selectMiPokeReaction(
  streak: number,
  cursorIndex: number,
): MiPokeReactionSpec {
  const safeIdx = Math.abs(Math.floor(cursorIndex)) % MI_POKE_LINES.length;
  const text = MI_POKE_LINES[safeIdx];
  const isRepeated = streak >= 2;
  return {
    interactionType: 'poke',
    text,
    mood: isRepeated ? 'annoyed' : 'surprised',
    rigEmotion: streak >= 3 ? 'annoyed' : isRepeated ? 'pouty' : 'surprised',
    emoteGlyph: isRepeated ? 'anger' : 'exclaim',
    hearts: false,
  };
}

/**
 * Pure caress reaction selector:
 * - Always spawns soft hearts (`hearts: true`)
 * - Strictly warm expression (`happy` / `shy` / `sleepy`, NEVER `annoyed` / `pouty`)
 * - Strictly warm affection lines (`"...warm."`, `"...nice."`, `"...mm."`, `"...stay."`)
 */
export function selectMiCaressReaction(
  tickIndex: number,
  isShyOrSleepy?: 'shy' | 'sleepy' | null,
): MiCaressReactionSpec {
  const safeIdx = Math.abs(Math.floor(tickIndex)) % MI_CARESS_LINES.length;
  const text = MI_CARESS_LINES[safeIdx];
  const rigEmotion: Extract<MiEmotionName, 'happy' | 'shy' | 'sleepy'> =
    isShyOrSleepy === 'sleepy'
      ? 'sleepy'
      : isShyOrSleepy === 'shy'
        ? 'shy'
        : safeIdx % 3 === 1
          ? 'shy'
          : safeIdx % 3 === 2
            ? 'sleepy'
            : 'happy';
  return {
    interactionType: 'caress',
    text,
    mood: rigEmotion === 'sleepy' ? 'sleepy' : 'happy',
    rigEmotion,
    emoteGlyph: 'heart',
    hearts: true,
  };
}

export const POKE_STARTLE_SHOULDER_HIKE_MS = 90;
export const POKE_STARTLE_FLASH_MS = 350;

export interface MiPokeStartleFlinchSpec {
  shoulderHikeMs: number;
  startleFlashMs: number;
  flashExpression: 'startled_pinprick';
  settlesInto: 'shy' | 'pouty';
}

export function getPokeStartleFlinchSpec(streak = 1): MiPokeStartleFlinchSpec {
  return {
    shoulderHikeMs: POKE_STARTLE_SHOULDER_HIKE_MS,
    startleFlashMs: POKE_STARTLE_FLASH_MS,
    flashExpression: 'startled_pinprick',
    settlesInto: streak >= 2 ? 'pouty' : 'shy',
  };
}

