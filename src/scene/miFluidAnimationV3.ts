/**
 * Fluid Animation, Living Eyes & Kinematic Weight Engine (`miFluidAnimationV3.ts`)
 * -------------------------------------------------------------------------------
 * 100% pure, zero-DOM, zero-WebGL, zero-per-frame-allocation kinematic solvers for Mi:
 *  1. Ballistic Ocular Kinematics (fast saccades with subtle micro-overshoot,
 *     rock-steady micro-fixations, smooth pursuit lock on moving targets,
 *     Vestibulo-Ocular Reflex counter-lead, gaze-coupled eyelid drop/lift,
 *     and perspective horizontal eye foreshortening).
 *  2. Continuous Liquid Blink Curtain & Rebound Lash Bounce (0..1 continuous
 *     asymmetric eyelid motion instead of 3-step snapped blinks).
 *  3. Continuous Carousel Face Morph State (smooth spring-damped transitions
 *     between neutral, curious, mad, sad, drowsy, deadpan, surprised, and smug,
 *     plus continuous smooth pupil glide inside smug side-glance).
 *  4. Speech-Synced Micro-Choreography (tasteful syllable micro-pulse, `?` / `!`
 *     lash/head accents, gentle cadence nods, and natural conversational glances).
 *  5. 3-Axis Hair-Bob, 2-Axis Burgundy Bow Flutter, Cloak Skirt Inertial Twist,
 *     3/4 Carousel Waltz Wave, and Curved Non-Linear Hand Transition Arcs.
 */

import { clampNumber, stepSpring1D, type Spring1D, createSpring1D } from './yumiSpringRig';

// ============================================================================
// 1. Ballistic Ocular Kinematics, Micro-Fixations, Smooth Pursuit & VOR
// ============================================================================

export interface OcularKinematicsState {
  gazeX: Spring1D;
  gazeY: Spring1D;
  prevTargetX: number;
  prevTargetY: number;
  hasPrevTarget: boolean;
  /** Rock-steady micro-fixation offset + hold timer (replaces mushy sine wander). */
  fixationX: number;
  fixationY: number;
  fixationTimerSec: number;
  /** Short saccade-active flag when a ballistic jump was just fired. */
  saccadeBoostRemainingSec: number;
  /** Smooth pursuit engagement blend [0..1] when tracking a moving target. */
  pursuitBlend: number;
  /** Deterministic pseudo-random seed for repeatable micro-fixations in tests. */
  rngState: number;
}

export interface OcularKinematicsInput {
  dt: number;
  targetGazeX: number;
  targetGazeY: number;
  /** Live head angular velocities (rad/s) for Vestibulo-Ocular Reflex counter-lead. */
  headYawVel: number;
  headPitchVel: number;
  /** True when user is actively chatting or Mi is speaking (tighter eye-to-eye micro-fixations). */
  isConversing: boolean;
  /** True when tracking a moving object (rolling ball, fluttering butterfly, cursor drag). */
  isTrackingMovingTarget: boolean;
  /** True when sleepy/lonely/drowsy (calmer, slightly slower saccades). */
  isLowEnergy: boolean;
  /** Multiplier for micro-fixations (0 disables micro-saccades when locked on tiny detail). */
  microFixationScale?: number;
}

export interface OcularKinematicsOutput {
  gazeX: number;
  gazeY: number;
  /** Natural upper-eyelid droop [0..0.24] when gazing downward at props/mail/floor. */
  gazeLidDrop: number;
  /** Natural upper-lash lift [-5.5..0] px when gazing upward at snow/tree/sky. */
  gazeLashLiftPx: number;
  /** Subtle vertical oval stretch [0.96..1.05] when gazing up vs down. */
  gazeEyeScaleY: number;
  /** Perspective horizontal foreshortening for left & right eyes during side glances. */
  leftRxScale: number;
  rightRxScale: number;
  /** True while executing a ballistic saccade (>0.08 jump). */
  isSaccading: boolean;
  /** Smooth pursuit blend [0..1]. */
  pursuitBlend: number;
}

function nextLcg(state: OcularKinematicsState): number {
  state.rngState = (state.rngState * 1664525 + 1013904223) >>> 0;
  return state.rngState / 4294967296;
}

export function createOcularKinematicsState(seed = 0x4d495f45): OcularKinematicsState {
  return {
    gazeX: createSpring1D(0),
    gazeY: createSpring1D(0),
    prevTargetX: 0,
    prevTargetY: 0,
    hasPrevTarget: false,
    fixationX: 0,
    fixationY: 0,
    fixationTimerSec: 1.9,
    saccadeBoostRemainingSec: 0,
    pursuitBlend: 0,
    rngState: seed >>> 0 || 1337,
  };
}

export function createOcularKinematicsOutput(): OcularKinematicsOutput {
  return {
    gazeX: 0,
    gazeY: 0,
    gazeLidDrop: 0,
    gazeLashLiftPx: 0,
    gazeEyeScaleY: 1,
    leftRxScale: 1,
    rightRxScale: 1,
    isSaccading: false,
    pursuitBlend: 0,
  };
}

/**
 * Steps Mi's ocular kinematics in place (ZERO allocations):
 * - Fires snappy ballistic saccades (with tiny organic overshoot) on large gaze jumps
 * - Smoothly pursues moving 3D objects (rolling ball, butterflies, user avatar)
 * - Holds rock-steady micro-fixations for 1.8–4.2s before crisp micro-shifts
 * - Applies Vestibulo-Ocular Reflex (VOR) counter-lead during head rotation
 * - Outputs natural gaze-coupled eyelid drop (looking down) & lash lift (looking up)
 */
export function stepOcularKinematics(
  state: OcularKinematicsState,
  input: OcularKinematicsInput,
  out: OcularKinematicsOutput,
): OcularKinematicsOutput {
  const dt = clampNumber(input.dt, 0.0005, 0.08);
  const tx = clampNumber(input.targetGazeX, -1, 1);
  const ty = clampNumber(input.targetGazeY, -1, 1);

  let targetSpeed = 0;
  let targetJump = 0;
  if (state.hasPrevTarget) {
    targetJump = Math.hypot(tx - state.prevTargetX, ty - state.prevTargetY);
    targetSpeed = targetJump / dt;
  }
  state.prevTargetX = tx;
  state.prevTargetY = ty;
  state.hasPrevTarget = true;

  // Detect ballistic saccade trigger (> 0.11 instant target jump)
  if (targetJump > 0.11) {
    state.saccadeBoostRemainingSec = 0.125;
  } else {
    state.saccadeBoostRemainingSec = Math.max(0, state.saccadeBoostRemainingSec - dt);
  }

  // Smooth pursuit engagement when target moves steadily across her visual field
  const pursuingNow =
    input.isTrackingMovingTarget || (targetSpeed > 0.14 && targetSpeed < 3.4 && targetJump <= 0.18);
  const pursuitTarget = pursuingNow ? 1 : 0;
  state.pursuitBlend += (pursuitTarget - state.pursuitBlend) * (1 - Math.exp(-8.5 * dt));

  // Rock-steady micro-fixations (tiny natural eye-to-eye or environmental fixation jumps)
  const microScale = clampNumber(input.microFixationScale ?? 1, 0, 1.4);
  state.fixationTimerSec -= dt;
  if (state.fixationTimerSec <= 0) {
    const r1 = nextLcg(state);
    const r2 = nextLcg(state);
    const r3 = nextLcg(state);
    if (input.isConversing) {
      // Gentle eye-to-eye micro-scanning while listening/speaking (stays locked on friend!)
      state.fixationTimerSec = 1.6 + r1 * 2.2;
      state.fixationX = (r2 - 0.5) * 0.11;
      state.fixationY = (r3 - 0.5) * 0.06;
    } else if (input.isLowEnergy) {
      state.fixationTimerSec = 3.0 + r1 * 2.8;
      state.fixationX = (r2 - 0.5) * 0.10;
      state.fixationY = (r3 - 0.42) * 0.08;
    } else {
      state.fixationTimerSec = 1.8 + r1 * 2.6;
      state.fixationX = (r2 - 0.5) * 0.18;
      state.fixationY = (r3 - 0.5) * 0.12;
    }
  }
  const activeMicro = microScale * (1 - state.pursuitBlend * 0.72);

  // Vestibulo-Ocular Reflex (VOR): while head accelerates in yaw/pitch, eyes counter-stabilize briefly
  const vorX = clampNumber(-input.headYawVel * 0.058, -0.20, 0.20);
  const vorY = clampNumber(-input.headPitchVel * 0.048, -0.15, 0.15);

  const desiredX = clampNumber(tx + state.fixationX * activeMicro + vorX, -1.05, 1.05);
  const desiredY = clampNumber(ty + state.fixationY * activeMicro + vorY, -1.0, 1.0);

  // Choose spring tuning: crisp slightly-underdamped ballistic saccade vs silky smooth pursuit vs calm fixation
  const energyScale = input.isLowEnergy ? 0.76 : 1.0;
  let kEye: number;
  let dEye: number;
  if (state.saccadeBoostRemainingSec > 0) {
    // Fast ballistic saccade (~75ms rise + subtle 4% organic overshoot & lock!)
    kEye = 490 * energyScale;
    dEye = 33.5 * Math.sqrt(energyScale);
  } else if (state.pursuitBlend > 0.35) {
    // Tight critically-damped smooth pursuit tracking
    kEye = 340 * energyScale;
    dEye = 36.5 * Math.sqrt(energyScale);
  } else {
    // Crisp micro-fixation hold
    kEye = 295 * energyScale;
    dEye = 32.0 * Math.sqrt(energyScale);
  }

  stepSpring1D(state.gazeX, desiredX, kEye, dEye, dt);
  stepSpring1D(state.gazeY, desiredY, kEye * 0.94, dEye * 0.96, dt);

  const gx = clampNumber(state.gazeX.pos, -1.05, 1.05);
  const gy = clampNumber(state.gazeY.pos, -1.0, 1.0);

  // Gaze-coupled upper eyelid kinematics (looking down droops upper lids naturally; looking up lifts lashes!)
  const downAmt = clampNumber((gy - 0.14) / 0.86, 0, 1);
  const upAmt = clampNumber((-gy - 0.14) / 0.86, 0, 1);

  // Subtle horizontal perspective foreshortening as eyes glance toward face edges
  const rightBias = clampNumber(gx, 0, 1);
  const leftBias = clampNumber(-gx, 0, 1);

  out.gazeX = gx;
  out.gazeY = gy;
  out.gazeLidDrop = downAmt * 0.21;
  out.gazeLashLiftPx = -upAmt * 5.2;
  out.gazeEyeScaleY = 1.0 + upAmt * 0.045 - downAmt * 0.03;
  out.leftRxScale = 1.0 - leftBias * 0.075 + rightBias * 0.02;
  out.rightRxScale = 1.0 - rightBias * 0.075 + leftBias * 0.02;
  out.isSaccading = state.saccadeBoostRemainingSec > 0;
  out.pursuitBlend = state.pursuitBlend;
  return out;
}

// ============================================================================
// 2. Continuous Liquid Blink Rebound & Carousel Face Expression Morphing
// ============================================================================

export interface CarouselFaceMorphState {
  lidDropL: Spring1D;
  lidDropR: Spring1D;
  lidTiltL: Spring1D;
  lidTiltR: Spring1D;
  lashLiftL: Spring1D;
  lashLiftR: Spring1D;
  eyeScaleY: Spring1D;
  smugPupilX: Spring1D;
  speakMouthOpen: Spring1D;
  /** Subtle elastic lash rebound when opening from a full blink. */
  blinkRebound: Spring1D;
  prevBlinkClosed: number;
  blushAlpha: number;
}

export interface CarouselFaceMorphTargets {
  lidDropL: number;
  lidDropR: number;
  lidTiltL: number;
  lidTiltR: number;
  lashLiftL: number;
  lashLiftR: number;
  eyeScaleY: number;
  smugPupilX: number;
  speakMouthOpen: number;
  blushAlpha: number;
  blinkClosed: number;
  isSharpTransition?: boolean;
}

export function createCarouselFaceMorphState(): CarouselFaceMorphState {
  return {
    lidDropL: createSpring1D(0),
    lidDropR: createSpring1D(0),
    lidTiltL: createSpring1D(0),
    lidTiltR: createSpring1D(0),
    lashLiftL: createSpring1D(0),
    lashLiftR: createSpring1D(0),
    eyeScaleY: createSpring1D(1),
    smugPupilX: createSpring1D(1),
    speakMouthOpen: createSpring1D(0),
    blinkRebound: createSpring1D(0),
    prevBlinkClosed: 0,
    blushAlpha: 0.58,
  };
}

/**
 * Steps smooth spring-damped eyelid/pupil/mouth morph parameters in place (ZERO allocations).
 * Eliminates harsh 1-frame snaps between neutral, curious, mad, sad, drowsy, deadpan & smug,
 * and adds delicate elastic upper-lash rebound as eyelids open from a blink.
 */
export function stepCarouselFaceMorph(
  state: CarouselFaceMorphState,
  targets: CarouselFaceMorphTargets,
  dtRaw: number,
): void {
  const dt = clampNumber(dtRaw, 0.001, 0.06);
  const k = targets.isSharpTransition ? 250 : 155;
  const d = targets.isSharpTransition ? 26 : 21.5;

  stepSpring1D(state.lidDropL, clampNumber(targets.lidDropL, 0, 0.85), k, d, dt);
  stepSpring1D(state.lidDropR, clampNumber(targets.lidDropR, 0, 0.85), k, d, dt);
  stepSpring1D(state.lidTiltL, clampNumber(targets.lidTiltL, -0.45, 0.45), k, d, dt);
  stepSpring1D(state.lidTiltR, clampNumber(targets.lidTiltR, -0.45, 0.45), k, d, dt);
  stepSpring1D(state.lashLiftL, clampNumber(targets.lashLiftL, -10, 8), k, d, dt);
  stepSpring1D(state.lashLiftR, clampNumber(targets.lashLiftR, -10, 8), k, d, dt);
  stepSpring1D(state.eyeScaleY, clampNumber(targets.eyeScaleY, 0.78, 1.18), k, d, dt);
  // Silky smooth pupil glide inside smug side-glance (no binary jump!)
  stepSpring1D(state.smugPupilX, clampNumber(targets.smugPupilX, -1, 1), 220, 24, dt);
  // Crisp but liquid lip-sync micro-pulse (opens briskly, closes gently)
  const mouthK = targets.speakMouthOpen > state.speakMouthOpen.pos ? 340 : 210;
  const mouthD = targets.speakMouthOpen > state.speakMouthOpen.pos ? 28 : 24;
  stepSpring1D(state.speakMouthOpen, clampNumber(targets.speakMouthOpen, 0, 1), mouthK, mouthD, dt);

  // Detect blink re-opening transition (>0.55 -> <0.45) to fire a soft ~2.8px upper-lash rebound!
  const bNow = clampNumber(targets.blinkClosed, 0, 1);
  if (state.prevBlinkClosed >= 0.55 && bNow < 0.45) {
    state.blinkRebound.vel -= 22.0;
  }
  state.prevBlinkClosed = bNow;
  stepSpring1D(state.blinkRebound, 0, 210, 19, dt);

  state.blushAlpha +=
    (clampNumber(targets.blushAlpha, 0.22, 0.92) - state.blushAlpha) * (1 - Math.exp(-7.5 * dt));
}

// ============================================================================
// 3. Speech-Synced Micro-Choreography (Punctuation Accents & Natural Glances)
// ============================================================================

export interface SpeakingMicroState {
  lashAccent: Spring1D;
  nodPitch: Spring1D;
  tiltAccent: Spring1D;
  lastSpeechCharIndex: number;
  glanceTimerSec: number;
  glanceOffsetX: Spring1D;
  glanceOffsetY: Spring1D;
  glanceTargetX: number;
  glanceTargetY: number;
  glanceHoldSec: number;
}

export interface SpeakingMicroOutput {
  lashLiftPx: number;
  headNodPitchRad: number;
  headTiltRollRad: number;
  eyeGlanceX: number;
  eyeGlanceY: number;
}

export function createSpeakingMicroState(): SpeakingMicroState {
  return {
    lashAccent: createSpring1D(0),
    nodPitch: createSpring1D(0),
    tiltAccent: createSpring1D(0),
    lastSpeechCharIndex: -1,
    glanceTimerSec: 2.2,
    glanceOffsetX: createSpring1D(0),
    glanceOffsetY: createSpring1D(0),
    glanceTargetX: 0,
    glanceTargetY: 0,
    glanceHoldSec: 0,
  };
}

export function createSpeakingMicroOutput(): SpeakingMicroOutput {
  return {
    lashLiftPx: 0,
    headNodPitchRad: 0,
    headTiltRollRad: 0,
    eyeGlanceX: 0,
    eyeGlanceY: 0,
  };
}

/**
 * Adds living vocal cadence to Mi's head, lashes, and eyes during typewriter speech:
 * - `?` triggers a bright curious lash lift + gentle head tilt
 * - `!` triggers a crisp energetic nod + lash pop
 * - Word-initial syllables drive soft subtle speaking head nods
 * - Longer sentences include brief natural conversational think-glances away & back
 */
export function stepSpeakingMicroChoreography(
  state: SpeakingMicroState,
  isSpeaking: boolean,
  speechChar: string,
  speechCharIndex: number,
  dtRaw: number,
  out: SpeakingMicroOutput,
): SpeakingMicroOutput {
  const dt = clampNumber(dtRaw, 0.001, 0.08);

  if (isSpeaking && speechCharIndex !== state.lastSpeechCharIndex) {
    state.lastSpeechCharIndex = speechCharIndex;
    if (speechChar === '?') {
      state.lashAccent.vel -= 42;
      state.tiltAccent.vel += speechCharIndex % 2 === 0 ? 0.58 : -0.58;
      state.nodPitch.vel -= 0.25;
    } else if (speechChar === '!') {
      state.lashAccent.vel -= 52;
      state.nodPitch.vel += 0.52;
    } else if (speechChar === ',' || speechChar === '—' || speechChar === '.') {
      state.nodPitch.vel += 0.22;
    } else if (speechCharIndex > 0 && speechCharIndex % 11 === 0 && /[a-z]/i.test(speechChar)) {
      state.nodPitch.vel += 0.26;
    }
  } else if (!isSpeaking) {
    state.lastSpeechCharIndex = -1;
  }

  // Brief natural conversational think-glance during longer phrases (locks back cleanly!)
  if (isSpeaking && speechCharIndex >= 14) {
    if (state.glanceHoldSec > 0) {
      state.glanceHoldSec -= dt;
      if (state.glanceHoldSec <= 0) {
        state.glanceTargetX = 0;
        state.glanceTargetY = 0;
        state.glanceTimerSec = 3.2;
      }
    } else {
      state.glanceTimerSec -= dt;
      if (state.glanceTimerSec <= 0) {
        const dir = speechCharIndex % 2 === 0 ? 1 : -1;
        state.glanceTargetX = dir * 0.28;
        state.glanceTargetY = -0.14;
        state.glanceHoldSec = 0.52;
      }
    }
  } else {
    state.glanceHoldSec = 0;
    state.glanceTargetX = 0;
    state.glanceTargetY = 0;
    state.glanceTimerSec = 2.0;
  }

  stepSpring1D(state.lashAccent, 0, 165, 18, dt);
  stepSpring1D(state.nodPitch, 0, 95, 13.5, dt);
  stepSpring1D(state.tiltAccent, 0, 72, 12, dt);
  stepSpring1D(state.glanceOffsetX, state.glanceTargetX, 240, 24, dt);
  stepSpring1D(state.glanceOffsetY, state.glanceTargetY, 240, 24, dt);

  out.lashLiftPx = clampNumber(state.lashAccent.pos, -6.5, 2.5);
  out.headNodPitchRad = clampNumber(state.nodPitch.pos, -0.06, 0.085);
  out.headTiltRollRad = clampNumber(state.tiltAccent.pos, -0.085, 0.085);
  out.eyeGlanceX = clampNumber(state.glanceOffsetX.pos, -0.35, 0.35);
  out.eyeGlanceY = clampNumber(state.glanceOffsetY.pos, -0.22, 0.22);
  return out;
}

// ============================================================================
// 4. Secondary Motion (3-Axis Hair Bob, 2-Axis Bow Ribbon, Cloak Twist & Waltz)
// ============================================================================

export interface SecondaryMotionV3State {
  hairYaw: Spring1D;
  bowRoll: Spring1D;
  cloakTwistY: Spring1D;
  cloakSwayZ: Spring1D;
  waltzPhase: number;
}

export interface SecondaryMotionV3Input {
  dt: number;
  headYawVel: number;
  headRollVel: number;
  bodyYawRate: number;
  walkWaddle: number;
  walkBlend: number;
  hopVel: number;
  elapsed: number;
  isCarouselWaltzing: boolean;
  isWinterBreeze: boolean;
}

export interface SecondaryMotionV3Output {
  hairYawRad: number;
  bowRollRad: number;
  cloakTwistYRad: number;
  cloakSwayZRad: number;
  waltzRollRad: number;
  waltzPitchRad: number;
  waltzLiftY: number;
}

export function createSecondaryMotionV3State(): SecondaryMotionV3State {
  return {
    hairYaw: createSpring1D(0),
    bowRoll: createSpring1D(0),
    cloakTwistY: createSpring1D(0),
    cloakSwayZ: createSpring1D(0),
    waltzPhase: 0,
  };
}

export function createSecondaryMotionV3Output(): SecondaryMotionV3Output {
  return {
    hairYawRad: 0,
    bowRollRad: 0,
    cloakTwistYRad: 0,
    cloakSwayZRad: 0,
    waltzRollRad: 0,
    waltzPitchRad: 0,
    waltzLiftY: 0,
  };
}

/**
 * Computes fluid 3-axis hair yaw lag, 2-axis burgundy bow ribbon flutter,
 * inertial bell-cloak skirt twist/sway, and authentic 3/4 Carousel waltz rhythm.
 */
export function stepSecondaryMotionV3(
  state: SecondaryMotionV3State,
  input: SecondaryMotionV3Input,
  out: SecondaryMotionV3Output,
): SecondaryMotionV3Output {
  const dt = clampNumber(input.dt, 0.001, 0.06);

  // Subtle winter breeze micro-flutter on bow & hair
  const breeze = input.isWinterBreeze
    ? Math.sin(input.elapsed * 1.45) * 0.012 + Math.sin(input.elapsed * 2.9 + 1.1) * 0.006
    : 0;

  // Hair yaw inertial follow-through (trails head turns softly without cheek clipping)
  const hairYawTarget = clampNumber(-input.headYawVel * 0.018 - input.bodyYawRate * 0.014, -0.052, 0.052);
  stepSpring1D(state.hairYaw, hairYawTarget, 132, 13.5, dt);

  // Burgundy chest bow lateral flutter (reacts to turns, waddle, hops & gentle winter breeze)
  const bowRollTarget = clampNumber(
    -input.bodyYawRate * 0.042 - input.walkWaddle * 0.85 - input.headRollVel * 0.014 + breeze * 1.4,
    -0.13,
    0.13,
  );
  stepSpring1D(state.bowRoll, bowRollTarget, 118, 11.2, dt);

  // Bell-cloak skirt subtle inertial turn lag & lateral swing
  const cloakTwistTarget = clampNumber(-input.bodyYawRate * 0.052, -0.095, 0.095);
  const cloakSwayTarget = clampNumber(
    -input.walkWaddle * 0.34 - input.bodyYawRate * 0.022 + breeze * 0.5,
    -0.055,
    0.055,
  );
  stepSpring1D(state.cloakTwistY, cloakTwistTarget, 92, 11.4, dt);
  stepSpring1D(state.cloakSwayZ, cloakSwayTarget, 88, 11.8, dt);

  // Authentic 3/4 Carousel Waltz rhythm (accented beat 1 dip + airy beats 2-3 float)
  if (input.isCarouselWaltzing) {
    // ~112 BPM waltz -> 1 measure = ~1.60s -> 2π per 2 measures (left-right sway)
    state.waltzPhase += dt * 1.96;
    const sway = Math.sin(state.waltzPhase);
    // 3/4 triple-meter pulse (strong 1, gentle 2-3)
    const tripleBeat = Math.sin(state.waltzPhase * 3.0);
    out.waltzRollRad = sway * 0.072;
    out.waltzPitchRad = (0.5 - 0.5 * Math.cos(state.waltzPhase * 3.0)) * 0.024;
    out.waltzLiftY = Math.max(0, tripleBeat) * 0.0085;
  } else {
    out.waltzRollRad = 0;
    out.waltzPitchRad = 0;
    out.waltzLiftY = 0;
  }

  out.hairYawRad = clampNumber(state.hairYaw.pos, -0.052, 0.052);
  out.bowRollRad = clampNumber(state.bowRoll.pos, -0.14, 0.14);
  out.cloakTwistYRad = clampNumber(state.cloakTwistY.pos, -0.095, 0.095);
  out.cloakSwayZRad = clampNumber(state.cloakSwayZ.pos, -0.058, 0.058);
  return out;
}

// ============================================================================
// 5. Curved Non-Linear Hand Transition Arcs
// ============================================================================

export interface CurvedHandArcOutput {
  arcOffsetX: number;
  arcOffsetY: number;
  arcOffsetZ: number;
  rollZ: number;
}

/**
 * Computes a graceful curved arc offset & velocity-coupled roll tilt when a floating
 * orb hand transitions between resting, waving, thinking, carrying, or expressive poses
 * (eliminates stiff straight-line interpolation; zero heap allocations).
 */
export function computeCurvedHandArc(
  curX: number,
  curY: number,
  curZ: number,
  targetX: number,
  targetY: number,
  targetZ: number,
  velX: number,
  sideSign: -1 | 1,
  out: CurvedHandArcOutput,
): CurvedHandArcOutput {
  const dx = targetX - curX;
  const dy = targetY - curY;
  const dz = targetZ - curZ;
  const dist = Math.hypot(dx, dy, dz);

  // Smooth bell curve that peaks mid-travel and vanishes cleanly at rest (dist -> 0)
  const travelAmt = clampNumber((dist - 0.03) / 0.28, 0, 1);
  const bell = travelAmt * (1 - travelAmt * 0.45);

  out.arcOffsetX = sideSign * bell * 0.036;
  out.arcOffsetY = bell * 0.044;
  out.arcOffsetZ = bell * 0.026;
  out.rollZ = clampNumber(-velX * 0.26, -0.35, 0.35);
  return out;
}
