/**
 * Pure, zero-allocation second-order damped spring solver, head-first look
 * controller, pout turn-away state machine, impulse hop / squash-stretch,
 * and lightweight stackable block physics for Mi (Project Carousel Yumi rig).
 */

export interface Spring1D {
  pos: number;
  vel: number;
}

export interface Spring3D {
  x: Spring1D;
  y: Spring1D;
  z: Spring1D;
}

export interface PoutTurnAwayState {
  active: boolean;
  elapsedSec: number;
  awayBodyYaw: number;
  peekSign: number;
}

export interface HopSquashState {
  y: number;
  vy: number;
  scaleY: Spring1D;
  scaleXZ: Spring1D;
}

export interface PhysicsBlock {
  id: string;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  rotY: number;
  size: number;
  grounded: boolean;
  hasTriggeredBonk: boolean;
  hasTriggeredStartle: boolean;
  carriedByMi: boolean;
}

export interface BlockStepEvents {
  bonkedMi: boolean;
  startledMi: boolean;
  landedCount: number;
}

// Project Carousel Yumi spring tuning constants
export const HEAD_SPRING_STIFFNESS = 160;
export const HEAD_SPRING_DAMPING = 18;
export const BODY_YAW_SPRING_STIFFNESS = 42;
export const BODY_YAW_SPRING_DAMPING = 11;
export const LEAN_SPRING_STIFFNESS = 78;
export const LEAN_SPRING_DAMPING = 12;
export const HAND_SPRING_STIFFNESS = 115;
export const HAND_SPRING_DAMPING = 15;
export const SQUASH_SPRING_STIFFNESS = 185;
export const SQUASH_SPRING_DAMPING = 16;

export const HEAD_YAW_MAX_RAD = (65 * Math.PI) / 180; // ±65°
export const HEAD_PITCH_MAX_RAD = (28 * Math.PI) / 180; // ±28°
export const BODY_FOLLOW_DEADZONE_RAD = (35 * Math.PI) / 180; // 35°
export const POUT_HOLD_SEC = 1.2;
export const POUT_PEEK_END_SEC = 3.5;
export const POUT_PEEK_ANGLE_RAD = (45 * Math.PI) / 180; // ~45° peek over shoulder

// Strict Yumi bell-cloak posture & hop bounds (never tip >11°, never levitate)
export const CLOAK_PITCH_MIN_RAD = -0.12; // -6.9°
export const CLOAK_PITCH_MAX_RAD = 0.19; // +10.9°
export const CLOAK_ROLL_MAX_RAD = 0.11; // ±6.3°
export const CLOAK_INSPECT_PITCH_MAX_RAD = 0.14; // +8.0° max torso lean on inspect
export const WALK_BOUNCE_MAX_Y = 0.04;
export const IMPULSE_HOP_MAX_Y = 0.14;
export const ORB_HAND_MIN_Y = 0.16;

// Single-slot 2D comic emote auto-expire timings (strict 2.0s auto-fade)
export const EMOTE_DEFAULT_TTL_SEC = 2.0;
export const EMOTE_FADE_OUT_SEC = 0.32;

// Calm gaze lock, speech auto-fade / ambient cooldown, and '?' emote gating constants
export const GAZE_LOCK_COOLDOWN_SEC = 2.2;
export const SPEECH_AUTO_FADE_MS = 4500;
export const AMBIENT_SPEECH_COOLDOWN_MS = 45_000;
export const QUESTION_EMOTE_COOLDOWN_MS = 15_000;
export const QUESTION_EMOTE_TTL_MS = 2000;

const TWO_PI = Math.PI * 2;

export function createSpring1D(initial = 0): Spring1D {
  return { pos: initial, vel: 0 };
}

export function createSpring3D(x = 0, y = 0, z = 0): Spring3D {
  return {
    x: createSpring1D(x),
    y: createSpring1D(y),
    z: createSpring1D(z),
  };
}

export function createPoutTurnAwayState(): PoutTurnAwayState {
  return {
    active: false,
    elapsedSec: 0,
    awayBodyYaw: 0,
    peekSign: 1,
  };
}

export function createHopSquashState(): HopSquashState {
  return {
    y: 0,
    vy: 0,
    scaleY: createSpring1D(1),
    scaleXZ: createSpring1D(1),
  };
}

export function normalizeAngle(rad: number): number {
  let a = rad % TWO_PI;
  if (a > Math.PI) a -= TWO_PI;
  if (a < -Math.PI) a += TWO_PI;
  return a;
}

export function clampNumber(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Second-order damped spring integrator with safe substepping so high stiffness
 * (e.g. 160-190) never overshoots or explodes on low-FPS software WebGL frames.
 */
export function stepSpring1D(
  state: Spring1D,
  target: number,
  stiffness: number,
  damping: number,
  dt: number,
): number {
  const safeDt = clampNumber(dt, 0, 0.08);
  if (safeDt <= 0) return state.pos;
  const substeps = safeDt > 0.025 ? 2 : 1;
  const h = safeDt / substeps;
  for (let i = 0; i < substeps; i++) {
    const accel = (target - state.pos) * stiffness - state.vel * damping;
    state.vel += accel * h;
    state.pos += state.vel * h;
  }
  return state.pos;
}

export function stepAngleSpring(
  state: Spring1D,
  targetAngle: number,
  stiffness: number,
  damping: number,
  dt: number,
): number {
  const safeDt = clampNumber(dt, 0, 0.08);
  if (safeDt <= 0) return state.pos;
  const substeps = safeDt > 0.025 ? 2 : 1;
  const h = safeDt / substeps;
  for (let i = 0; i < substeps; i++) {
    const diff = normalizeAngle(targetAngle - state.pos);
    const accel = diff * stiffness - state.vel * damping;
    state.vel += accel * h;
    state.pos = normalizeAngle(state.pos + state.vel * h);
  }
  return state.pos;
}

export function stepSpring3D(
  state: Spring3D,
  tx: number,
  ty: number,
  tz: number,
  stiffness: number,
  damping: number,
  dt: number,
): void {
  stepSpring1D(state.x, tx, stiffness, damping, dt);
  stepSpring1D(state.y, ty, stiffness, damping, dt);
  stepSpring1D(state.z, tz, stiffness, damping, dt);
}

/**
 * Decoupled Head-First Look solver:
 * - Head tracks up to ±65° relative yaw independently.
 * - Body only rotates to follow once relative yaw exceeds 35° (or when walking/speaking).
 */
export function solveHeadFirstYaw(
  desiredWorldYaw: number,
  currentBodyYaw: number,
  forceBodyFollow: boolean,
  out: { targetBodyYaw: number; targetHeadLocalYaw: number } = {
    targetBodyYaw: 0,
    targetHeadLocalYaw: 0,
  },
): { targetBodyYaw: number; targetHeadLocalYaw: number } {
  const relYaw = normalizeAngle(desiredWorldYaw - currentBodyYaw);
  if (forceBodyFollow) {
    out.targetBodyYaw = normalizeAngle(desiredWorldYaw);
    out.targetHeadLocalYaw = clampNumber(relYaw * 0.55, -HEAD_YAW_MAX_RAD, HEAD_YAW_MAX_RAD);
    return out;
  }
  if (Math.abs(relYaw) > BODY_FOLLOW_DEADZONE_RAD) {
    const excess = relYaw - Math.sign(relYaw) * BODY_FOLLOW_DEADZONE_RAD;
    out.targetBodyYaw = normalizeAngle(currentBodyYaw + excess);
    out.targetHeadLocalYaw = clampNumber(
      normalizeAngle(desiredWorldYaw - out.targetBodyYaw),
      -HEAD_YAW_MAX_RAD,
      HEAD_YAW_MAX_RAD,
    );
    return out;
  }
  out.targetBodyYaw = normalizeAngle(currentBodyYaw);
  out.targetHeadLocalYaw = clampNumber(relYaw, -HEAD_YAW_MAX_RAD, HEAD_YAW_MAX_RAD);
  return out;
}

const SHORT_REFUSAL_RE =
  /^(?:\.{0,3}\s*)?(?:no+|nope|nah|shut up|hmph+|hmpf+|whatever|fine|leave me alone|go away|stop|don'?t wanna|not talking|ugh+)(?:[!.,?\s]*)$/i;

/**
 * Detects short pouty refusals ("no", "shut up", "hmph", "whatever", "fine", "leave me alone").
 */
export function isShortRefusalText(text: string): boolean {
  const trimmed = text.trim();
  if (!trimmed || trimmed.length > 36) return false;
  return SHORT_REFUSAL_RE.test(trimmed);
}

/**
 * Snaps bodyRoot 150°–180° away from camera, holds 1.2s, then peeks just headPivot ~45° back.
 */
export function triggerPoutTurnAway(
  state: PoutTurnAwayState,
  cameraWorldYaw: number,
  peekSign = 1,
): void {
  const sign = peekSign >= 0 ? 1 : -1;
  // 162° away from camera (within 150°–180° stubborn turn-away band)
  const turnOffset = ((162 * Math.PI) / 180) * sign;
  state.active = true;
  state.elapsedSec = 0;
  state.awayBodyYaw = normalizeAngle(cameraWorldYaw + turnOffset);
  state.peekSign = -sign; // peek back toward the camera side over her shoulder
}

export function samplePoutTurnAway(
  state: PoutTurnAwayState,
  dt: number,
  out: { active: boolean; targetBodyYaw: number; targetHeadLocalYaw: number } = {
    active: false,
    targetBodyYaw: 0,
    targetHeadLocalYaw: 0,
  },
): { active: boolean; targetBodyYaw: number; targetHeadLocalYaw: number } {
  if (!state.active) {
    out.active = false;
    return out;
  }
  state.elapsedSec += Math.max(0, dt);
  if (state.elapsedSec >= POUT_PEEK_END_SEC) {
    state.active = false;
    out.active = false;
    return out;
  }
  out.active = true;
  out.targetBodyYaw = state.awayBodyYaw;
  if (state.elapsedSec < POUT_HOLD_SEC) {
    out.targetHeadLocalYaw = 0;
  } else {
    out.targetHeadLocalYaw = POUT_PEEK_ANGLE_RAD * state.peekSign;
  }
  return out;
}

/**
 * Triggers a crisp, compact upward impulse hop (capped at 0.10–0.14 units max)
 * + initial squash-and-stretch kick (1.14 -> 0.88 -> 1.0).
 */
export function triggerImpulseHop(state: HopSquashState, strength = 1.0): void {
  const s = clampNumber(strength, 0.72, 1.12);
  // With gravity = 16.5, v = 2.02 gives apex = v^2/(2g) ≈ 0.123 units (0.10–0.14 band)
  const launchVy = clampNumber(2.02 * s, 1.82, 2.15);
  state.vy = Math.max(state.vy, launchVy);
  state.scaleY.pos = 1.0 + 0.14 * Math.min(1.1, s);
  state.scaleY.vel = 0.65 * s;
  state.scaleXZ.pos = 1.0 - 0.07 * Math.min(1.1, s);
  state.scaleXZ.vel = -0.32 * s;
}

export function stepHopSquash(
  state: HopSquashState,
  dt: number,
  baseScaleY = 1.0,
  baseScaleXZ = 1.0,
  out: { y: number; scaleY: number; scaleXZ: number } = { y: 0, scaleY: 1, scaleXZ: 1 },
): { y: number; scaleY: number; scaleXZ: number } {
  const safeDt = clampNumber(dt, 0, 0.08);
  if (state.y > 0 || state.vy > 0) {
    const prevVy = state.vy;
    state.vy -= 16.5 * safeDt;
    state.y += state.vy * safeDt;
    if (state.y > IMPULSE_HOP_MAX_Y) {
      state.y = IMPULSE_HOP_MAX_Y;
      if (state.vy > 0) state.vy = 0;
    }
    if (state.y <= 0) {
      state.y = 0;
      if (prevVy < -0.35) {
        // Crisp landing squash (0.88 Y / 1.08 XZ)
        state.scaleY.pos = Math.min(state.scaleY.pos, baseScaleY * 0.88);
        state.scaleY.vel = -0.55;
        state.scaleXZ.pos = Math.max(state.scaleXZ.pos, baseScaleXZ * 1.08);
        state.scaleXZ.vel = 0.32;
      }
      state.vy = 0;
    }
  }
  stepSpring1D(
    state.scaleY,
    baseScaleY,
    SQUASH_SPRING_STIFFNESS,
    SQUASH_SPRING_DAMPING,
    safeDt,
  );
  stepSpring1D(
    state.scaleXZ,
    baseScaleXZ,
    SQUASH_SPRING_STIFFNESS,
    SQUASH_SPRING_DAMPING,
    safeDt,
  );
  out.y = state.y;
  out.scaleY = state.scaleY.pos;
  out.scaleXZ = state.scaleXZ.pos;
  return out;
}

/**
 * Keeps floating orb hands strictly above ground (y >= 0.16) and outside Mi's
 * bell-cloak silhouette (cloakRadiusAtY + 0.08 + orb radius clearance) so white
 * orb hands NEVER sink into or clip through the blue cloak while turning or holding props.
 */
export function clampOrbHandPosition(
  x: number,
  y: number,
  z: number,
  out: { x: number; y: number; z: number } = { x: 0, y: 0, z: 0 },
): { x: number; y: number; z: number } {
  const safeY = clampNumber(y, ORB_HAND_MIN_Y, 0.92);
  // Outer cloak + ink outline radius tapers from ~0.512 near hem to ~0.242 at collar
  const u = clampNumber(safeY / 0.75, 0, 1);
  const cloakR = 0.512 + (0.242 - 0.512) * Math.pow(u, 0.92);
  const minRadial = cloakR + 0.105;
  const r = Math.hypot(x, z);
  let safeX = x;
  let safeZ = z;
  if (r < minRadial) {
    if (r > 0.001) {
      const s = minRadial / r;
      safeX = x * s;
      safeZ = z * s;
    } else {
      safeZ = minRadial;
    }
  }
  out.x = safeX;
  out.y = safeY;
  out.z = safeZ;
  return out;
}

export interface GazeHysteresisState {
  activeTarget: [number, number, number] | null;
  targetBuf: [number, number, number];
  activeTilt: number;
  lockedForSec: number;
}

export function createGazeHysteresisState(): GazeHysteresisState {
  return {
    activeTarget: null,
    targetBuf: [0, 0, 0],
    activeTilt: 0,
    lockedForSec: GAZE_LOCK_COOLDOWN_SEC,
  };
}

/**
 * Enforces a minimum 2.2s gaze-lock cooldown on autonomous target switching
 * (butterflies, props, carousels) so Mi holds her look calmly instead of whipping
 * back and forth between nearby objects. Explicit user/action targets pass immediate=true.
 * Zero per-frame heap allocations (reuses `state.targetBuf`).
 */
export function stepGazeHysteresis(
  state: GazeHysteresisState,
  desiredTarget: [number, number, number] | null,
  desiredTilt: number,
  dt: number,
  immediate = false,
): { target: [number, number, number] | null; tilt: number } {
  const safeDt = clampNumber(dt, 0, 0.1);
  state.lockedForSec += safeDt;

  if (immediate) {
    if (desiredTarget) {
      state.targetBuf[0] = desiredTarget[0];
      state.targetBuf[1] = desiredTarget[1];
      state.targetBuf[2] = desiredTarget[2];
      state.activeTarget = state.targetBuf;
    } else {
      state.activeTarget = null;
    }
    state.activeTilt = desiredTilt;
    state.lockedForSec = 0;
    return { target: state.activeTarget, tilt: state.activeTilt };
  }

  // If currently holding an autonomous target inside the 2.2s lock window:
  if (state.activeTarget !== null && state.lockedForSec < GAZE_LOCK_COOLDOWN_SEC) {
    if (desiredTarget !== null) {
      const dist = Math.hypot(
        desiredTarget[0] - state.activeTarget[0],
        desiredTarget[1] - state.activeTarget[1],
        desiredTarget[2] - state.activeTarget[2],
      );
      // Smoothly track the same moving butterfly without breaking the lock
      if (dist <= 0.75) {
        state.activeTarget[0] = desiredTarget[0];
        state.activeTarget[1] = desiredTarget[1];
        state.activeTarget[2] = desiredTarget[2];
        state.activeTilt = desiredTilt;
      }
    }
    return { target: state.activeTarget, tilt: state.activeTilt };
  }

  // Cooldown elapsed or currently unlocked -> adopt desired target
  if (desiredTarget === null) {
    state.activeTarget = null;
    state.activeTilt = 0;
  } else {
    const movedTarget =
      state.activeTarget === null ||
      Math.hypot(
        desiredTarget[0] - state.activeTarget[0],
        desiredTarget[1] - state.activeTarget[1],
        desiredTarget[2] - state.activeTarget[2],
      ) > 0.35;
    state.targetBuf[0] = desiredTarget[0];
    state.targetBuf[1] = desiredTarget[1];
    state.targetBuf[2] = desiredTarget[2];
    state.activeTarget = state.targetBuf;
    state.activeTilt = desiredTilt;
    if (movedTarget) {
      state.lockedForSec = 0;
    }
  }
  return { target: state.activeTarget, tilt: state.activeTilt };
}

export type SpeechPriority = 'user' | 'ambient';

export interface SpeechQueueState {
  isTyping: boolean;
  lastFinishedAt: number;
  lastAmbientAt: number;
}

export function createSpeechQueueState(nowMs = 0): SpeechQueueState {
  return {
    isTyping: false,
    lastFinishedAt: nowMs,
    lastAmbientAt: nowMs,
  };
}

/**
 * Speech bubble queue & global 45s ambient cooldown gate:
 * - 'user' replies / direct user taps may always interrupt cleanly.
 * - 'ambient' (unprompted whispers, butterfly perches, brain beats) are silently
 *   dropped while a bubble is typing, within 4.5s of the previous bubble finishing,
 *   or within 45s of the previous ambient speech trigger.
 */
export function canAcceptSpeechTrigger(
  state: SpeechQueueState,
  priority: SpeechPriority,
  nowMs: number,
): boolean {
  if (priority === 'user') return true;
  if (state.isTyping) return false;
  if (state.lastFinishedAt > 0 && nowMs - state.lastFinishedAt < SPEECH_AUTO_FADE_MS) {
    return false;
  }
  if (state.lastAmbientAt > 0 && nowMs - state.lastAmbientAt < AMBIENT_SPEECH_COOLDOWN_MS) {
    return false;
  }
  return true;
}

export function markSpeechStarted(
  state: SpeechQueueState,
  priority: SpeechPriority,
  nowMs: number,
): void {
  state.isTyping = true;
  if (priority === 'ambient') {
    state.lastAmbientAt = nowMs;
  }
}

export function markSpeechFinished(state: SpeechQueueState, nowMs: number): void {
  state.isTyping = false;
  state.lastFinishedAt = nowMs;
}

/**
 * Strictly gates '?' emote triggers to at most once every 15 seconds.
 */
export function canTriggerQuestionEmote(lastTriggeredAt: number, nowMs: number): boolean {
  if (lastTriggeredAt <= 0) return true;
  return nowMs - lastTriggeredAt >= QUESTION_EMOTE_COOLDOWN_MS;
}

export interface EmoteSlotState {
  activeKind: string;
  lastRequestedKind: string;
  lastTriggerSeq: number;
  ageSec: number;
  ttlSec: number;
  expiredForRequested: boolean;
}

export interface EmoteSlotOutput {
  visibleKind: string;
  opacity: number;
  freshPop: boolean;
}

export function createEmoteSlotState(): EmoteSlotState {
  return {
    activeKind: 'none',
    lastRequestedKind: 'none',
    lastTriggerSeq: -1,
    ageSec: 0,
    ttlSec: EMOTE_DEFAULT_TTL_SEC,
    expiredForRequested: false,
  };
}

/**
 * Single-slot 2D comic emote TTL manager:
 * - 'thought' shows ONLY while isThinking === true and clears immediately when false.
 * - Every other emote (?, !, !?, bonked, anger, heart, pink_hearts, sweat, music, sleep)
 *   auto-expires after 1.8s–2.4s (default 2.1s) with a smooth 0.32s fade-out and NEVER stays
 *   permanently stuck while an idle emotion persists.
 * - Triggering a new emote immediately replaces the previous slot.
 */
export function stepEmoteSlot(
  state: EmoteSlotState,
  requestedKind: string,
  isThinking: boolean,
  dt: number,
  triggerSeq = 0,
  ttlSec = EMOTE_DEFAULT_TTL_SEC,
  out: EmoteSlotOutput = { visibleKind: 'none', opacity: 0, freshPop: false },
): EmoteSlotOutput {
  const safeDt = clampNumber(dt, 0, 0.1);
  out.freshPop = false;

  // Thought cloud strictly tracks isThinking
  if (isThinking) {
    if (state.activeKind !== 'thought') {
      state.activeKind = 'thought';
      state.ageSec = 0;
      out.freshPop = true;
    } else {
      state.ageSec += safeDt;
    }
    state.lastRequestedKind = 'thought';
    state.expiredForRequested = false;
    out.visibleKind = 'thought';
    out.opacity = 1;
    return out;
  }

  // Clear thought immediately the instant isThinking turns false
  if (state.activeKind === 'thought' && requestedKind === 'thought') {
    state.activeKind = 'none';
    state.lastRequestedKind = 'none';
    state.ageSec = 0;
    state.expiredForRequested = false;
    out.visibleKind = 'none';
    out.opacity = 0;
    return out;
  }

  if (requestedKind === 'none' || requestedKind === 'thought') {
    state.activeKind = 'none';
    state.lastRequestedKind = 'none';
    state.ageSec = 0;
    state.expiredForRequested = false;
    out.visibleKind = 'none';
    out.opacity = 0;
    return out;
  }

  const seqChanged = triggerSeq !== state.lastTriggerSeq && triggerSeq > 0;
  const kindChanged = requestedKind !== state.lastRequestedKind;

  if (kindChanged || seqChanged) {
    state.activeKind = requestedKind;
    state.lastRequestedKind = requestedKind;
    state.lastTriggerSeq = triggerSeq;
    state.ageSec = 0;
    state.ttlSec = clampNumber(ttlSec, 1.8, 2.4);
    state.expiredForRequested = false;
    out.freshPop = true;
  } else if (state.expiredForRequested || state.activeKind === 'none') {
    out.visibleKind = 'none';
    out.opacity = 0;
    return out;
  } else {
    state.ageSec += safeDt;
  }

  if (state.ageSec >= state.ttlSec) {
    state.activeKind = 'none';
    state.expiredForRequested = true;
    out.visibleKind = 'none';
    out.opacity = 0;
    return out;
  }

  const remaining = state.ttlSec - state.ageSec;
  const opacity = remaining < EMOTE_FADE_OUT_SEC ? clampNumber(remaining / EMOTE_FADE_OUT_SEC, 0, 1) : 1;
  out.visibleKind = state.activeKind;
  out.opacity = opacity;
  return out;
}

/**
 * Lightweight vertical gravity, stacking, and Mi head-bonk / proximity startle
 * physics for up to 4 interactive sketchbook stone blocks.
 */
export function stepPhysicsBlocks(
  blocks: PhysicsBlock[],
  miX: number,
  miZ: number,
  miHeadY: number,
  dt: number,
  outEvents: BlockStepEvents = { bonkedMi: false, startledMi: false, landedCount: 0 },
): BlockStepEvents {
  outEvents.bonkedMi = false;
  outEvents.startledMi = false;
  outEvents.landedCount = 0;

  const safeDt = clampNumber(dt, 0, 0.05);
  if (safeDt <= 0 || blocks.length === 0) return outEvents;

  for (let i = 0; i < blocks.length; i++) {
    const b = blocks[i];
    if (b.carriedByMi) continue;

    const half = b.size * 0.5;
    const prevY = b.y;
    const wasGrounded = b.grounded;

    // Horizontal drag
    b.x += b.vx * safeDt;
    b.z += b.vz * safeDt;
    const drag = Math.exp(-5.5 * safeDt);
    b.vx *= drag;
    b.vz *= drag;
    if (Math.abs(b.vx) < 0.01) b.vx = 0;
    if (Math.abs(b.vz) < 0.01) b.vz = 0;

    // Clamp to clearing radius
    const r = Math.hypot(b.x, b.z);
    if (r > 7.4) {
      const s = 7.4 / r;
      b.x *= s;
      b.z *= s;
      b.vx *= -0.35;
      b.vz *= -0.35;
    }

    // Gravity
    b.vy -= 11.8 * safeDt;
    b.y += b.vy * safeDt;

    // Head-bonk detection when falling onto Mi's head!
    const distToMi = Math.hypot(b.x - miX, b.z - miZ);
    if (
      !b.hasTriggeredBonk &&
      b.vy < -0.5 &&
      distToMi < 0.58 &&
      prevY >= miHeadY - 0.15 &&
      b.y <= miHeadY + 0.36
    ) {
      b.hasTriggeredBonk = true;
      b.hasTriggeredStartle = true;
      outEvents.bonkedMi = true;
      // Bounce block playfully off Mi's head onto the paper floor
      const pushAngle = distToMi > 0.04 ? Math.atan2(b.z - miZ, b.x - miX) : (i * 1.7 + 0.5);
      b.vx = Math.cos(pushAngle) * 1.75;
      b.vz = Math.sin(pushAngle) * 1.75;
      b.vy = 2.15;
      b.y = miHeadY + 0.38;
      b.grounded = false;
      continue;
    }

    // Compute supporting surface height (floor or stacked lower block)
    let supportY = half;
    for (let j = 0; j < blocks.length; j++) {
      if (i === j) continue;
      const other = blocks[j];
      if (other.carriedByMi) continue;
      const overlap = (b.size + other.size) * 0.42;
      if (
        Math.abs(b.x - other.x) < overlap &&
        Math.abs(b.z - other.z) < overlap &&
        other.y < prevY
      ) {
        const topOfOther = other.y + other.size * 0.5 + half;
        if (topOfOther > supportY) {
          supportY = topOfOther;
        }
      }
    }

    if (b.y <= supportY) {
      b.y = supportY;
      if (!wasGrounded && b.vy < -0.85) {
        outEvents.landedCount += 1;
        // Near-Mi startle check (only if not bonked)
        if (!b.hasTriggeredStartle && !b.hasTriggeredBonk && distToMi < 1.85) {
          b.hasTriggeredStartle = true;
          outEvents.startledMi = true;
        }
      }
      if (b.vy < -1.1) {
        b.vy = -b.vy * 0.22;
        b.grounded = false;
      } else {
        b.vy = 0;
        b.grounded = true;
      }
    } else {
      b.grounded = false;
    }
  }

  return outEvents;
}

// ============================================================================
// Pre-Walk Anticipation & Stop Settle, Fast-Touch Startle Flinch & Mood Physics
// ============================================================================

export const WALK_ANTICIPATION_MIN_SEC = 0.22;
export const WALK_ANTICIPATION_MAX_SEC = 0.36;
export const WALK_ANTICIPATION_RELUCTANT_MIN_SEC = 0.5;
export const WALK_ANTICIPATION_RELUCTANT_MAX_SEC = 0.65;
export const WALK_ANTICIPATION_LEAN_RAD = (4 * Math.PI) / 180; // +4° forward lean

export type WalkMotionPhase = 'idle' | 'anticipating' | 'walking';

export interface WalkMotionPolishState {
  phase: WalkMotionPhase;
  anticipationElapsedSec: number;
  anticipationDurationSec: number;
  reluctant: boolean;
  sideGlanceSign: number;
  settlePitchSpring: Spring1D;
  settleSquashSpring: Spring1D;
  wasMoving: boolean;
  peakSpeed: number;
}

export interface WalkMotionPolishInput {
  dt: number;
  wantsMove: boolean;
  isKeyWalking: boolean;
  grudgeScore: number;
  shyness: number;
  currentSpeed: number;
  rng?: () => number;
}

export interface WalkMotionPolishOutput {
  phase: WalkMotionPhase;
  holdStride: boolean;
  anticipationLeanRad: number;
  sideGlanceYawRad: number;
  settleForwardPitchRad: number;
  settleScaleYOffset: number;
}

export function createWalkMotionPolishState(): WalkMotionPolishState {
  return {
    phase: 'idle',
    anticipationElapsedSec: 0,
    anticipationDurationSec: 0.28,
    reluctant: false,
    sideGlanceSign: 1,
    settlePitchSpring: createSpring1D(0),
    settleSquashSpring: createSpring1D(0),
    wasMoving: false,
    peakSpeed: 0,
  };
}

/**
 * Pre-Walk Anticipation & Stop Settle:
 * - Starting a walk from idle enters a 220–360ms anticipation beat (extended to
 *   500–650ms with a small side-glance when grudge >= 0.4 or shyness >= 0.7) with
 *   a subtle +4° forward lean before full stride begins.
 * - Direct WASD key walking skips the hold so keyboard control remains immediate.
 * - On arrival (`wasMoving` true -> false), injects a damped forward-and-back
 *   settle impulse into second-order springs.
 */
export function stepWalkMotionPolish(
  state: WalkMotionPolishState,
  input: WalkMotionPolishInput,
  out: WalkMotionPolishOutput = {
    phase: 'idle',
    holdStride: false,
    anticipationLeanRad: 0,
    sideGlanceYawRad: 0,
    settleForwardPitchRad: 0,
    settleScaleYOffset: 0,
  },
): WalkMotionPolishOutput {
  const safeDt = clampNumber(input.dt, 0, 0.08);
  const rng = input.rng ?? Math.random;

  if (input.wantsMove) {
    if (input.isKeyWalking) {
      state.phase = 'walking';
      state.anticipationElapsedSec = 0;
      state.reluctant = false;
    } else if (state.phase === 'idle') {
      const isReluctant = input.grudgeScore >= 0.4 || input.shyness >= 0.7;
      state.phase = 'anticipating';
      state.anticipationElapsedSec = 0;
      state.reluctant = isReluctant;
      state.sideGlanceSign = -state.sideGlanceSign;
      const u = clampNumber(rng(), 0, 1);
      state.anticipationDurationSec = isReluctant
        ? WALK_ANTICIPATION_RELUCTANT_MIN_SEC +
          u * (WALK_ANTICIPATION_RELUCTANT_MAX_SEC - WALK_ANTICIPATION_RELUCTANT_MIN_SEC)
        : WALK_ANTICIPATION_MIN_SEC +
          u * (WALK_ANTICIPATION_MAX_SEC - WALK_ANTICIPATION_MIN_SEC);
    } else if (state.phase === 'anticipating') {
      state.anticipationElapsedSec += safeDt;
      if (state.anticipationElapsedSec >= state.anticipationDurationSec) {
        state.phase = 'walking';
      }
    }
    if (state.phase === 'walking') {
      state.peakSpeed = Math.max(state.peakSpeed, Math.max(0, input.currentSpeed));
    }
  } else {
    // Arrival transition: inject damped forward-and-back settle impulse
    if (state.wasMoving && state.phase === 'walking') {
      const speedFactor = clampNumber(Math.max(0.55, state.peakSpeed / 1.8), 0.55, 1.35);
      state.settlePitchSpring.vel += 1.45 * speedFactor;
      state.settleSquashSpring.vel -= 0.42 * speedFactor;
    }
    state.phase = 'idle';
    state.anticipationElapsedSec = 0;
    state.reluctant = false;
    state.peakSpeed = 0;
  }

  state.wasMoving = input.wantsMove && state.phase === 'walking';

  // Step stop-settle springs back toward 0
  stepSpring1D(state.settlePitchSpring, 0, 118, 13.5, safeDt);
  stepSpring1D(state.settleSquashSpring, 0, 165, 16.0, safeDt);

  let anticipationLeanRad = 0;
  let sideGlanceYawRad = 0;
  if (state.phase === 'anticipating') {
    const p = clampNumber(
      state.anticipationElapsedSec / Math.max(0.05, state.anticipationDurationSec),
      0,
      1,
    );
    // Smooth ramp into +4° forward lean before first stride
    anticipationLeanRad = WALK_ANTICIPATION_LEAN_RAD * Math.sin(p * Math.PI * 0.5);
    if (state.reluctant) {
      sideGlanceYawRad = state.sideGlanceSign * 0.26 * Math.sin(p * Math.PI);
    }
  }

  out.phase = state.phase;
  out.holdStride = state.phase === 'anticipating';
  out.anticipationLeanRad = anticipationLeanRad;
  out.sideGlanceYawRad = sideGlanceYawRad;
  out.settleForwardPitchRad = clampNumber(state.settlePitchSpring.pos, -0.09, 0.11);
  out.settleScaleYOffset = clampNumber(state.settleSquashSpring.pos, -0.06, 0.05);
  return out;
}

export const STARTLE_FLINCH_HIKE_SEC = 0.09; // 90ms upward shoulder hike
export const STARTLE_FLINCH_FLASH_SEC = 0.35; // 350ms startled_pinprick micro-flash

export interface StartleFlinchState {
  active: boolean;
  elapsedSec: number;
  shoulderHikeSpring: Spring1D;
  recoilPitchSpring: Spring1D;
}

export interface StartleFlinchOutput {
  active: boolean;
  isStartleFlashNow: boolean;
  shoulderHikeOffset: number;
  torsoRecoilPitchRad: number;
}

export function createStartleFlinchState(): StartleFlinchState {
  return {
    active: false,
    elapsedSec: 0,
    shoulderHikeSpring: createSpring1D(0),
    recoilPitchSpring: createSpring1D(0),
  };
}

/**
 * Triggers a crisp 90ms upward shoulder hike + slight torso recoil impulse
 * paired with a 350ms `startled_pinprick` micro-flash before settling.
 */
export function triggerStartleFlinch(state: StartleFlinchState): void {
  state.active = true;
  state.elapsedSec = 0;
  state.shoulderHikeSpring.vel = Math.max(state.shoulderHikeSpring.vel, 2.65);
  state.recoilPitchSpring.vel = Math.min(state.recoilPitchSpring.vel, -1.85);
}

export function stepStartleFlinch(
  state: StartleFlinchState,
  dt: number,
  out: StartleFlinchOutput = {
    active: false,
    isStartleFlashNow: false,
    shoulderHikeOffset: 0,
    torsoRecoilPitchRad: 0,
  },
): StartleFlinchOutput {
  const safeDt = clampNumber(dt, 0, 0.08);
  if (state.active) {
    state.elapsedSec += safeDt;
    const hikeTarget = state.elapsedSec < STARTLE_FLINCH_HIKE_SEC ? 0.14 : 0;
    const recoilTarget = state.elapsedSec < STARTLE_FLINCH_HIKE_SEC ? -0.075 : 0;
    stepSpring1D(state.shoulderHikeSpring, hikeTarget, 340, 24, safeDt);
    stepSpring1D(state.recoilPitchSpring, recoilTarget, 220, 18, safeDt);
    if (
      state.elapsedSec > 0.7 &&
      Math.abs(state.shoulderHikeSpring.pos) < 0.002 &&
      Math.abs(state.recoilPitchSpring.pos) < 0.002
    ) {
      state.active = false;
      state.shoulderHikeSpring.pos = 0;
      state.shoulderHikeSpring.vel = 0;
      state.recoilPitchSpring.pos = 0;
      state.recoilPitchSpring.vel = 0;
    }
  }

  out.active = state.active;
  out.isStartleFlashNow = state.active && state.elapsedSec < STARTLE_FLINCH_FLASH_SEC;
  out.shoulderHikeOffset = clampNumber(state.shoulderHikeSpring.pos, -0.02, 0.18);
  out.torsoRecoilPitchRad = clampNumber(state.recoilPitchSpring.pos, -0.11, 0.04);
  return out;
}

export const MOOD_LOW_ENERGY_BREATH_SCALE = 0.72;
export const MOOD_LOW_ENERGY_CHIN_DIP_RAD = (6 * Math.PI) / 180; // -6° chin dip (+X pitch dips chin)
export const MOOD_BRIGHT_BOUNCE_SCALE = 1.12;

export interface MoodMotionPhysicsInput {
  mood: string;
  dominantEmotion: string;
  isTwilightOrNight: boolean;
  isLonely: boolean;
}

export interface MoodMotionPhysics {
  breathRateScale: number;
  springStiffnessScale: number;
  springDampingScale: number;
  baselineChinDipRad: number;
  bounceScale: number;
  postureSlumpOffset: number;
}

/**
 * Smoothly modulates breathing rate, spring stiffness/damping, baseline chin pitch,
 * and walk/idle bounce by mood and ambient lighting:
 * - lonely / sleepy / twilight -> 0.72x breathing, softer damping, -6° chin dip
 * - happy / playful / excited -> 1.12x bounce & brighter upright posture
 */
export function computeMoodMotionPhysics(
  input: MoodMotionPhysicsInput,
  out: MoodMotionPhysics = {
    breathRateScale: 1,
    springStiffnessScale: 1,
    springDampingScale: 1,
    baselineChinDipRad: 0,
    bounceScale: 1,
    postureSlumpOffset: 0,
  },
): MoodMotionPhysics {
  const m = (input.mood || '').toLowerCase();
  const d = (input.dominantEmotion || '').toLowerCase();

  const isLowEnergy =
    input.isTwilightOrNight ||
    input.isLonely ||
    m === 'sleepy' ||
    m === 'sad' ||
    d === 'sleepy' ||
    d === 'sleepy_drowsy' ||
    d === 'sleepy_heavy' ||
    d === 'lonely' ||
    d === 'melancholy';

  const isBright =
    !isLowEnergy &&
    (m === 'happy' ||
      m === 'playful' ||
      m === 'excited' ||
      d === 'happy' ||
      d === 'playful' ||
      d === 'playful_wink' ||
      d === 'joyful_giddy' ||
      d === 'excited' ||
      d === 'fascinated_sparkle');

  if (isLowEnergy) {
    out.breathRateScale = MOOD_LOW_ENERGY_BREATH_SCALE;
    out.springStiffnessScale = 0.78;
    out.springDampingScale = 0.84;
    out.baselineChinDipRad = MOOD_LOW_ENERGY_CHIN_DIP_RAD;
    out.bounceScale = 0.85;
    out.postureSlumpOffset = 0.055;
    return out;
  }

  if (isBright) {
    out.breathRateScale = 1.08;
    out.springStiffnessScale = 1.12;
    out.springDampingScale = 0.96;
    out.baselineChinDipRad = -(2.2 * Math.PI) / 180; // brighter lifted chin
    out.bounceScale = MOOD_BRIGHT_BOUNCE_SCALE;
    out.postureSlumpOffset = -0.04;
    return out;
  }

  out.breathRateScale = 1.0;
  out.springStiffnessScale = 1.0;
  out.springDampingScale = 1.0;
  out.baselineChinDipRad = 0;
  out.bounceScale = 1.0;
  out.postureSlumpOffset = 0;
  return out;
}

// ============================================================================
// Unified Activity Posture Transition Solver & Natural Respiratory Wave
// ============================================================================

export type YumiPostureActivity =
  | 'standing'
  | 'walking'
  | 'crouching'
  | 'drawing_floor'
  | 'drawing_easel'
  | 'sitting_bench'
  | 'sitting_ground'
  | 'squat_grab'
  | 'windup_throw'
  | 'napping';

export interface PostureTransitionState {
  currentActivity: YumiPostureActivity;
  dropYSpring: Spring1D;
  squashYSpring: Spring1D;
  pitchSpring: Spring1D;
  crouchBlendSpring: Spring1D;
  transitionElapsedSec: number;
}

export interface PostureTransitionInput {
  dt: number;
  isWalking: boolean;
  isSitting: boolean;
  isSittingOnGround: boolean;
  isCrouching: boolean;
  isDrawing: boolean;
  drawingCanvas?: 'floor' | 'easel' | null;
  isNapping: boolean;
  carryWeight: number;
  carryEffortPhase: 'none' | 'squat_grab' | 'holding' | 'windup_throw';
  hasCarriedObject: boolean;
}

export interface PostureTransitionOutput {
  activity: YumiPostureActivity;
  /** Critically-damped vertical posture drop (meters, <= 0). */
  dropY: number;
  /** Critically-damped vertical squash/compression offset. */
  squashY: number;
  /** Critically-damped torso posture pitch (radians). */
  pitchRad: number;
  /** Smooth 0..1 crouch/kneel blend for grounded shadow & stance cues. */
  crouchBlend: number;
  /** One-shot anticipation/settle pop impulse emitted only on the transition frame (0 otherwise). */
  impulsePop: number;
}

export function createPostureTransitionState(): PostureTransitionState {
  return {
    currentActivity: 'standing',
    dropYSpring: createSpring1D(0),
    squashYSpring: createSpring1D(0),
    pitchSpring: createSpring1D(0),
    crouchBlendSpring: createSpring1D(0),
    transitionElapsedSec: 1.0,
  };
}

function classifyPostureActivity(input: PostureTransitionInput): YumiPostureActivity {
  if (input.carryEffortPhase === 'squat_grab') return 'squat_grab';
  if (input.carryEffortPhase === 'windup_throw') return 'windup_throw';
  if (input.isWalking) return 'walking';
  if (input.isNapping) return 'napping';
  if (input.isSitting) {
    return input.isSittingOnGround ? 'sitting_ground' : 'sitting_bench';
  }
  if (input.isDrawing) {
    return input.drawingCanvas === 'easel' ? 'drawing_easel' : 'drawing_floor';
  }
  if (input.isCrouching) return 'crouching';
  return 'standing';
}

function isLowPosture(a: YumiPostureActivity): boolean {
  return (
    a === 'crouching' ||
    a === 'drawing_floor' ||
    a === 'sitting_bench' ||
    a === 'sitting_ground' ||
    a === 'squat_grab' ||
    a === 'napping'
  );
}

/**
 * Smoothly blends Yumi between standing, walking, crouching, drawing, sitting,
 * and lifting/throwing with damped anticipation/settle impulses (zero allocations).
 */
export function stepPostureTransition(
  state: PostureTransitionState,
  input: PostureTransitionInput,
  out: PostureTransitionOutput = {
    activity: 'standing',
    dropY: 0,
    squashY: 0,
    pitchRad: 0,
    crouchBlend: 0,
    impulsePop: 0,
  },
): PostureTransitionOutput {
  const safeDt = clampNumber(input.dt, 0, 0.08);
  const nextActivity = classifyPostureActivity(input);
  const weight = clampNumber(input.carryWeight, 0, 1);
  let impulsePop = 0;

  if (nextActivity !== state.currentActivity) {
    const prev = state.currentActivity;
    const prevLow = isLowPosture(prev);
    const nextLow = isLowPosture(nextActivity);

    if (!prevLow && nextLow) {
      // Soft downward settle anticipation into crouch / sit / floor-draw / grab
      impulsePop = nextActivity === 'squat_grab' ? -0.052 : -0.036;
      state.dropYSpring.vel -= 0.16;
    } else if (prevLow && !nextLow) {
      // Crisp upward spring rise when standing back up from crouch / sit / grab
      impulsePop = nextActivity === 'windup_throw' ? 0.064 : 0.048;
      state.dropYSpring.vel += 0.22;
    } else if (prev === 'walking' && nextActivity === 'standing') {
      // Grounded brake settle when coming to a halt
      impulsePop = -0.026;
    } else if (nextActivity === 'windup_throw') {
      impulsePop = 0.055;
    }

    state.currentActivity = nextActivity;
    state.transitionElapsedSec = 0;
  } else {
    state.transitionElapsedSec += safeDt;
  }

  let targetDropY = 0;
  let targetSquashY = -weight * 0.026;
  let targetPitch = input.hasCarriedObject ? -0.072 * weight : 0;
  let targetCrouch = 0;

  switch (nextActivity) {
    case 'squat_grab':
      targetDropY = -0.078;
      targetSquashY = -0.082;
      targetPitch = 0.21;
      targetCrouch = 1.0;
      break;
    case 'windup_throw':
      targetDropY = -0.014;
      targetSquashY = 0.028;
      targetPitch = 0.17;
      targetCrouch = 0.15;
      break;
    case 'drawing_floor':
      targetDropY = -0.072;
      targetSquashY = -0.052;
      targetPitch = 0.165;
      targetCrouch = 0.92;
      break;
    case 'drawing_easel':
      targetDropY = -0.012;
      targetSquashY = -0.012;
      targetPitch = 0.048;
      targetCrouch = 0.12;
      break;
    case 'crouching':
      targetDropY = -0.068;
      targetSquashY = -0.056;
      targetPitch = 0.135;
      targetCrouch = 0.9;
      break;
    case 'sitting_bench':
      targetDropY = -0.042;
      targetSquashY = -0.024;
      targetPitch = 0.025;
      targetCrouch = 0.35;
      break;
    case 'sitting_ground':
      targetDropY = -0.088;
      targetSquashY = -0.058;
      targetPitch = 0.055;
      targetCrouch = 1.0;
      break;
    case 'napping':
      targetDropY = -0.032;
      targetSquashY = -0.035;
      targetPitch = 0.115;
      targetCrouch = 0.45;
      break;
    case 'walking':
    case 'standing':
    default:
      break;
  }

  // Stiffer springs for snappy grab/throw, gentler organic easing for sit/crouch/stand
  const isAthletic = nextActivity === 'squat_grab' || nextActivity === 'windup_throw';
  const k = isAthletic ? 115 : 58;
  const d = isAthletic ? 18.5 : 13.8;

  stepSpring1D(state.dropYSpring, targetDropY, k, d, safeDt);
  stepSpring1D(state.squashYSpring, targetSquashY, k * 1.08, d * 1.04, safeDt);
  stepSpring1D(state.pitchSpring, targetPitch, k * 0.95, d * 0.98, safeDt);
  stepSpring1D(state.crouchBlendSpring, targetCrouch, 54, 13.5, safeDt);

  out.activity = nextActivity;
  out.dropY = clampNumber(state.dropYSpring.pos, -0.11, 0.025);
  out.squashY = clampNumber(state.squashYSpring.pos, -0.10, 0.05);
  out.pitchRad = clampNumber(state.pitchSpring.pos, -0.14, 0.26);
  out.crouchBlend = clampNumber(state.crouchBlendSpring.pos, 0, 1);
  out.impulsePop = impulsePop;
  return out;
}

/**
 * Natural asymmetric respiratory curve (42% soft inhale rise -> gentle crest ->
 * 58% relaxed exhale with a subtle stillness pause at the bottom of the breath).
 * Returns `chestRise` in [0..1] and centered `wave` in [-1..1].
 */
export function sampleOrganicBreath(
  phaseRad: number,
  out: { chestRise: number; wave: number } = { chestRise: 0.5, wave: 0 },
): { chestRise: number; wave: number } {
  const twoPi = Math.PI * 2;
  const u = (((phaseRad % twoPi) + twoPi) % twoPi) / twoPi; // [0..1)
  let rise: number;
  if (u < 0.42) {
    // Smooth cosine inhale (0 -> 1)
    const t = u / 0.42;
    rise = 0.5 - 0.5 * Math.cos(t * Math.PI);
  } else if (u < 0.88) {
    // Slightly slower, relaxed exhale (1 -> 0)
    const t = (u - 0.42) / 0.46;
    const eased = 0.5 + 0.5 * Math.cos(t * Math.PI);
    rise = eased * eased * (1.25 - 0.25 * eased);
  } else {
    // Gentle stillness pause at the bottom of exhale
    rise = 0;
  }
  out.chestRise = clampNumber(rise, 0, 1);
  out.wave = out.chestRise * 2 - 1;
  return out;
}

// =============================================================================
// Phase 4 Embodied Presence Helpers (100% Zero-Allocation for 60 FPS useFrame)
// =============================================================================

export interface ListeningBodyState {
  blend: Spring1D;
  nodPhase: number;
  lastTypingAtMs: number;
  nodImpulse: Spring1D;
}

export interface ListeningBodyOutput {
  blend: number;
  leanFwdRad: number;
  nodPitchRad: number;
  handClaspHeight: number;
  handSpreadDelta: number;
  blinkRateScale: number;
}

export function createListeningBodyState(): ListeningBodyState {
  return {
    blend: createSpring1D(0),
    nodPhase: 0,
    lastTypingAtMs: 0,
    nodImpulse: createSpring1D(0),
  };
}

/**
 * Attentive conversational listening micro-choreography:
 * While the user is focused on chat or typing, Mi leans in gently, breathes calmer,
 * blinks slower, lifts her puff hands slightly inward in an attentive clasp, and gives
 * tiny soft listening nods on fresh keystroke bursts.
 */
export function stepListeningBodyLanguage(
  state: ListeningBodyState,
  chatFocused: boolean,
  userTypingAtMs: number,
  nowPerfMs: number,
  isBusyOrWalking: boolean,
  dt: number,
  out: ListeningBodyOutput,
): ListeningBodyOutput {
  const safeDt = clampNumber(dt, 0, 0.08);
  const typingAgeMs = userTypingAtMs > 0 ? Math.max(0, nowPerfMs - userTypingAtMs) : 99_999;
  const activelyTyping = typingAgeMs < 2_600;
  const targetBlend = !isBusyOrWalking && (chatFocused || activelyTyping) ? 1 : 0;

  if (activelyTyping && userTypingAtMs > state.lastTypingAtMs + 950) {
    state.lastTypingAtMs = userTypingAtMs;
    state.nodImpulse.vel += 0.55;
  }

  stepSpring1D(state.blend, targetBlend, 44, 12.5, safeDt);
  stepSpring1D(state.nodImpulse, 0, 72, 14, safeDt);
  state.nodPhase += safeDt * (activelyTyping ? 2.4 : 1.15);

  const b = clampNumber(state.blend.pos, 0, 1);
  const gentleNod = Math.sin(state.nodPhase) * 0.018 + clampNumber(state.nodImpulse.pos, -0.04, 0.075);

  out.blend = b;
  out.leanFwdRad = b * (activelyTyping ? 0.044 : 0.026);
  out.nodPitchRad = b * gentleNod;
  out.handClaspHeight = b * 0.032;
  out.handSpreadDelta = b * -0.045;
  out.blinkRateScale = 1 - b * 0.28;
  return out;
}

export interface SnowflakeCatchState {
  active: boolean;
  elapsedSec: number;
  durationSec: number;
  cooldownSec: number;
  blend: Spring1D;
}

export interface SnowflakeCatchOutput {
  blend: number;
  headPitchUpRad: number;
  headRollRad: number;
  handHeightOffset: number;
  handAsymmetry: number;
}

export function createSnowflakeCatchState(initialCooldown = 14): SnowflakeCatchState {
  return {
    active: false,
    elapsedSec: 0,
    durationSec: 2.65,
    cooldownSec: initialCooldown,
    blend: createSpring1D(0),
  };
}

/**
 * Winter snow micro-gesture (`ep12_winter`):
 * Occasionally pauses while standing outdoors to gaze gently up at a drifting snowflake
 * and hold out one white puff hand to catch it before softly lowering it.
 */
export function stepSnowflakeCatchGesture(
  state: SnowflakeCatchState,
  canCatchSnow: boolean,
  dt: number,
  out: SnowflakeCatchOutput,
): SnowflakeCatchOutput {
  const safeDt = clampNumber(dt, 0, 0.08);
  if (!canCatchSnow) {
    state.active = false;
    state.elapsedSec = 0;
  } else if (state.active) {
    state.elapsedSec += safeDt;
    if (state.elapsedSec >= state.durationSec) {
      state.active = false;
      state.elapsedSec = 0;
      state.cooldownSec = 22 + ((state.durationSec * 17.3) % 14);
    }
  } else {
    state.cooldownSec -= safeDt;
    if (state.cooldownSec <= 0) {
      state.active = true;
      state.elapsedSec = 0;
      state.durationSec = 2.55;
    }
  }

  const targetBlend = state.active
    ? Math.sin(clampNumber(state.elapsedSec / Math.max(0.1, state.durationSec), 0, 1) * Math.PI)
    : 0;
  stepSpring1D(state.blend, targetBlend, 48, 12, safeDt);
  const b = clampNumber(state.blend.pos, 0, 1);

  out.blend = b;
  out.headPitchUpRad = -0.22 * b;
  out.headRollRad = 0.095 * b;
  out.handHeightOffset = 0.095 * b;
  out.handAsymmetry = 0.65 * b;
  return out;
}

export interface BallRecoilState {
  prevBallX: number;
  prevBallZ: number;
  hasPrev: boolean;
  recoilUntilMs: number;
  cooldownUntilMs: number;
  blend: Spring1D;
}

export interface BallRecoilOutput {
  justTriggered: boolean;
  blend: number;
  pitchDownRad: number;
  hopBoost: number;
}

export function createBallRecoilState(): BallRecoilState {
  return {
    prevBallX: 0,
    prevBallZ: 0,
    hasPrev: false,
    recoilUntilMs: 0,
    cooldownUntilMs: 0,
    blend: createSpring1D(0),
  };
}

/**
 * Physical ball-proximity micro-recoil:
 * When the rolling 3D ball whizzes near Mi's feet while she isn't carrying it,
 * triggers a tiny startled hop & downward glance (6s cooldown so it never spams).
 */
export function stepBallProximityRecoil(
  state: BallRecoilState,
  miX: number,
  miZ: number,
  ballX: number,
  ballZ: number,
  isCarryingBall: boolean,
  nowMs: number,
  dt: number,
  out: BallRecoilOutput,
): BallRecoilOutput {
  const safeDt = clampNumber(dt, 0.001, 0.08);
  let justTriggered = false;

  if (state.hasPrev && !isCarryingBall && nowMs >= state.cooldownUntilMs) {
    const ballSpeed = Math.hypot(ballX - state.prevBallX, ballZ - state.prevBallZ) / safeDt;
    const dist = Math.hypot(ballX - miX, ballZ - miZ);
    if (dist < 1.15 && ballSpeed > 1.35) {
      justTriggered = true;
      state.recoilUntilMs = nowMs + 680;
      state.cooldownUntilMs = nowMs + 6000;
    }
  }
  state.prevBallX = ballX;
  state.prevBallZ = ballZ;
  state.hasPrev = true;

  const target = nowMs < state.recoilUntilMs ? 1 : 0;
  stepSpring1D(state.blend, target, 140, 17, safeDt);
  const b = clampNumber(state.blend.pos, 0, 1);

  out.justTriggered = justTriggered;
  out.blend = b;
  out.pitchDownRad = b * 0.24;
  out.hopBoost = justTriggered ? 0.065 : 0;
  return out;
}


