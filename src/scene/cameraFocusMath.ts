import type { CameraFocusMode, FocusTargetInfo } from '../types';
import { LANDMARKS } from '../utils/navigation';

/**
 * Pure, zero-allocation math helpers for Mi's critically-damped 3D camera rig,
 * UI-safe vertical framing, two-shot smart director, prop focus catalog, and
 * atmospheric depth cues.
 */

export const CAMERA_UI_SAFE_Y_OFFSET = 0.15;
export const CAMERA_MIN_GROUND_Y = 0.35;
export const CAMERA_MAX_DT_SEC = 0.05;
export const CAMERA_MI_PORTRAIT_FOV = 38;
export const CAMERA_PROP_FOCUS_FOV = 40;
export const CAMERA_AUTO_DEFAULT_FOV = 46;

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

export interface Spring1DState {
  value: number;
  velocity: number;
}

/**
 * Steps a 1D second-order damped spring in-place with strict dt clamping (<= 0.05s).
 * Uses semi-implicit symplectic Euler sub-stepping (2 substeps) so high stiffness
 * never explodes even on dropped frames, with zero heap allocations.
 */
export function stepDampedSpring1D(
  state: Spring1DState,
  target: number,
  stiffness: number,
  dampingRatio: number,
  rawDt: number,
): number {
  const dt = Math.min(Math.max(rawDt, 0), CAMERA_MAX_DT_SEC);
  if (dt <= 0) return state.value;

  const omega = Math.sqrt(Math.max(0.01, stiffness));
  const c = 2 * Math.max(0.1, dampingRatio) * omega;
  const subDt = dt * 0.5;

  for (let i = 0; i < 2; i++) {
    const displacement = state.value - target;
    const accel = -stiffness * displacement - c * state.velocity;
    state.velocity += accel * subDt;
    state.value += state.velocity * subDt;
  }

  if (Math.abs(state.value - target) < 1e-5 && Math.abs(state.velocity) < 1e-5) {
    state.value = target;
    state.velocity = 0;
  }

  return state.value;
}

/**
 * Steps a 3D second-order damped spring in-place (zero allocations).
 */
export function stepDampedSpring3D(
  pos: Vec3Like,
  vel: Vec3Like,
  target: Vec3Like,
  stiffness: number,
  dampingRatio: number,
  rawDt: number,
): void {
  const dt = Math.min(Math.max(rawDt, 0), CAMERA_MAX_DT_SEC);
  if (dt <= 0) return;

  const omega = Math.sqrt(Math.max(0.01, stiffness));
  const c = 2 * Math.max(0.1, dampingRatio) * omega;
  const subDt = dt * 0.5;

  for (let i = 0; i < 2; i++) {
    const ax = -stiffness * (pos.x - target.x) - c * vel.x;
    const ay = -stiffness * (pos.y - target.y) - c * vel.y;
    const az = -stiffness * (pos.z - target.z) - c * vel.z;
    vel.x += ax * subDt;
    vel.y += ay * subDt;
    vel.z += az * subDt;
    pos.x += vel.x * subDt;
    pos.y += vel.y * subDt;
    pos.z += vel.z * subDt;
  }
}

/**
 * Canonical 3D focus metadata for every permanent landmark in the sketchbook clearing.
 */
export const FOCUS_LANDMARK_SPECS: Record<string, FocusTargetInfo> = {
  easel: {
    id: 'easel',
    label: 'Easel',
    position: [LANDMARKS.easelCenter.x, 0, LANDMARKS.easelCenter.z],
    lookHeight: 1.52,
    footprintRadius: 1.02,
    inspected: false,
  },
  carousel: {
    id: 'carousel',
    label: 'Carousel',
    position: [LANDMARKS.carousel.x, 0, LANDMARKS.carousel.z],
    lookHeight: 0.62,
    footprintRadius: 0.78,
    inspected: false,
  },
  bench: {
    id: 'bench',
    label: 'Bench',
    position: [4.75, 0, -3.9],
    lookHeight: 0.68,
    footprintRadius: 1.18,
    inspected: false,
  },
  mailbox: {
    id: 'mailbox',
    label: 'Mailbox',
    position: [LANDMARKS.mailbox.x, 0, LANDMARKS.mailbox.z],
    lookHeight: 0.96,
    footprintRadius: 0.66,
    inspected: false,
  },
  puddle: {
    id: 'puddle',
    label: 'Paper Boat',
    position: [LANDMARKS.puddle.x, 0, LANDMARKS.puddle.z],
    lookHeight: 0.24,
    footprintRadius: 0.96,
    inspected: false,
  },
  tree: {
    id: 'tree',
    label: 'Ink Tree',
    position: [LANDMARKS.tree.x, 0, LANDMARKS.tree.z],
    lookHeight: 1.75,
    footprintRadius: 1.25,
    inspected: false,
  },
  lamp: {
    id: 'lamp',
    label: 'Streetlamp',
    position: [LANDMARKS.lamp.x, 0, LANDMARKS.lamp.z],
    lookHeight: 1.85,
    footprintRadius: 0.74,
    inspected: false,
  },
  garden: {
    id: 'garden',
    label: 'Flower Garden',
    position: [LANDMARKS.garden.x, 0, LANDMARKS.garden.z],
    lookHeight: 0.34,
    footprintRadius: 1.05,
    inspected: false,
  },
  sprout: {
    id: 'sprout',
    label: 'Potted Sprout',
    position: [-2.55, 0, -2.55],
    lookHeight: 0.42,
    footprintRadius: 0.56,
    inspected: false,
  },
  books: {
    id: 'books',
    label: 'Sketchbooks',
    position: [2.95, 0, 1.55],
    lookHeight: 0.34,
    footprintRadius: 0.68,
    inspected: false,
  },
  chimes: {
    id: 'chimes',
    label: 'Meadow Chimes',
    position: [LANDMARKS.chimes.x, 0, LANDMARKS.chimes.z],
    lookHeight: 0.92,
    footprintRadius: 0.78,
    inspected: false,
  },
  pinwheel: {
    id: 'pinwheel',
    label: 'Paper Pinwheels',
    position: [LANDMARKS.pinwheel.x, 0, LANDMARKS.pinwheel.z],
    lookHeight: 0.72,
    footprintRadius: 0.68,
    inspected: false,
  },
  telescope: {
    id: 'telescope',
    label: 'Telescope',
    position: [LANDMARKS.telescope.x, 0, LANDMARKS.telescope.z],
    lookHeight: 1.05,
    footprintRadius: 0.72,
    inspected: false,
  },
  picnic: {
    id: 'picnic',
    label: 'Picnic Blanket',
    position: [LANDMARKS.picnic.x, 0, LANDMARKS.picnic.z],
    lookHeight: 0.25,
    footprintRadius: 1.18,
    inspected: false,
  },
  blocks_pile: {
    id: 'blocks_pile',
    label: 'Toy Blocks',
    position: [LANDMARKS.blocks_pile.x, 0, LANDMARKS.blocks_pile.z],
    lookHeight: 0.36,
    footprintRadius: 0.64,
    inspected: false,
  },
};

export function createFocusTargetFromLandmark(
  key: keyof typeof FOCUS_LANDMARK_SPECS,
  inspected = false,
): FocusTargetInfo {
  const spec = FOCUS_LANDMARK_SPECS[key] ?? FOCUS_LANDMARK_SPECS.carousel;
  return {
    ...spec,
    position: [spec.position[0], spec.position[1], spec.position[2]],
    inspected,
  };
}

/**
 * Resolves the exact 3D world center of a FocusTargetInfo into `out` (zero allocations).
 */
export function resolveFocusWorldCenter(target: FocusTargetInfo, out: Vec3Like): Vec3Like {
  out.x = target.position[0];
  out.y = target.position[1] + target.lookHeight;
  out.z = target.position[2];
  return out;
}

/**
 * Clamps camera height strictly above the ground plane (`y >= 0.35`).
 */
export function clampCameraGroundClearance(pos: Vec3Like): Vec3Like {
  if (pos.y < CAMERA_MIN_GROUND_Y) {
    pos.y = CAMERA_MIN_GROUND_Y;
  }
  return pos;
}

/**
 * Smart Director (`Auto` mode):
 * - When Mi has an active 3D target (walking to, inspecting, or user tapped a prop),
 *   frames a balanced two-shot using the weighted midpoint between Mi and the target,
 *   dynamically pulling distance back so both stay comfortably inside the viewport.
 * - When idle or chatting, frames Mi in a warm medium shot with UI-safe vertical bias.
 * Returns the desired FOV in degrees.
 */
export function computeAutoTwoShotFrame(
  miPos: readonly [number, number, number],
  activeTarget: readonly [number, number, number] | null,
  targetLookHeight: number,
  baseFov: number,
  isPortrait: boolean,
  isConversing: boolean,
  outCamPos: Vec3Like,
  outLookAt: Vec3Like,
): number {
  const distScale = isPortrait ? 1.16 : 1.0;

  if (activeTarget) {
    const dx = activeTarget[0] - miPos[0];
    const dz = activeTarget[2] - miPos[2];
    const sep = Math.hypot(dx, dz);

    // Weighted midpoint: 0.45 Mi + 0.55 target so both share center stage cleanly
    const midX = miPos[0] * 0.45 + activeTarget[0] * 0.55;
    const midZ = miPos[2] * 0.45 + activeTarget[2] * 0.55;
    const midY = (0.88 * 0.48 + Math.max(0.32, targetLookHeight) * 0.52) + CAMERA_UI_SAFE_Y_OFFSET;

    outLookAt.x = midX * 0.84;
    outLookAt.y = Math.max(0.72, Math.min(1.65, midY));
    outLookAt.z = midZ * 0.84;

    // Distance grows smoothly with separation so neither Mi nor prop clips off-screen
    const radialDist = (4.35 + Math.min(sep * 0.72, 3.6)) * distScale;
    const elevY = Math.max(2.15, 2.25 + sep * 0.24) * (isPortrait ? 1.08 : 1.0);

    // Subtle viewing angle bias away from the direct line connecting Mi & target so both read in silhouette
    const sideAngle = Math.max(-0.55, Math.min(0.55, (midX - miPos[0]) * 0.14));
    outCamPos.x = outLookAt.x + Math.sin(sideAngle) * radialDist * 0.52;
    outCamPos.y = elevY;
    outCamPos.z = outLookAt.z + Math.cos(sideAngle) * radialDist;
    clampCameraGroundClearance(outCamPos);

    return Math.max(41, Math.min(54, baseFov - 1.5 + Math.min(sep * 0.65, 4)));
  }

  // Warm medium shot centered on Mi when idle or talking
  const talkPull = isConversing ? 0.86 : 1.0;
  outLookAt.x = miPos[0] * 0.72;
  outLookAt.y = 0.86 + CAMERA_UI_SAFE_Y_OFFSET;
  outLookAt.z = miPos[2] * 0.72;

  outCamPos.x = outLookAt.x * 0.62 + 0.14;
  outCamPos.y = (isPortrait ? 2.55 : 2.38) * talkPull;
  outCamPos.z = outLookAt.z + (isPortrait ? 6.65 : 5.65) * talkPull;
  clampCameraGroundClearance(outCamPos);

  return isConversing ? Math.max(40, baseFov - 3) : baseFov;
}

/**
 * `Mi` (Portrait Close-Up) mode:
 * Smoothly zooms into a crisp, intimate front-3/4 portrait close-up on Mi (`fov: 38`),
 * tracking her head/body position with subtle breathing drift while keeping her full
 * silhouette and speech/emote space comfortably clear of the floating bottom dock.
 */
export function computeMiPortraitFrame(
  miPos: readonly [number, number, number],
  facingAngle: number,
  elapsedTimeSec: number,
  isPortrait: boolean,
  outCamPos: Vec3Like,
  outLookAt: Vec3Like,
): number {
  const breathY = Math.sin(elapsedTimeSec * 1.45) * 0.018;
  const driftAng = Math.sin(elapsedTimeSec * 0.55) * 0.035;

  // Frame slightly below Mi's midpoint + UI-safe lift so her whole cloak hem sits
  // cleanly above the floating bottom chat dock while leaving headroom for emotes/speech
  outLookAt.x = miPos[0];
  outLookAt.y = 0.62 + CAMERA_UI_SAFE_Y_OFFSET + breathY;
  outLookAt.z = miPos[2];

  // Orbit gently to a warm front-3/4 portrait angle aligned with Mi's facing direction
  const portraitAngle = facingAngle + 0.24 + driftAng;
  const dist = isPortrait ? 4.35 : 3.72;

  outCamPos.x = miPos[0] + Math.sin(portraitAngle) * dist;
  outCamPos.y = 1.42 + breathY * 0.8;
  outCamPos.z = miPos[2] + Math.cos(portraitAngle) * dist;
  clampCameraGroundClearance(outCamPos);

  return CAMERA_MI_PORTRAIT_FOV;
}

/**
 * `Focus` (Target / Prop Lock) mode:
 * Locks directly onto the currently focused 3D prop at an optimal inspection angle,
 * leaving generous clearance above the floating bottom dock for the ground focus reticle.
 */
export function computePropFocusFrame(
  target: FocusTargetInfo,
  isPortrait: boolean,
  outCamPos: Vec3Like,
  outLookAt: Vec3Like,
): number {
  const [tx, ty, tz] = target.position;
  const radius = Math.max(0.48, target.footprintRadius);

  outLookAt.x = tx;
  outLookAt.y = ty + Math.max(0.24, target.lookHeight * 0.56) + CAMERA_UI_SAFE_Y_OFFSET;
  outLookAt.z = tz;

  // Compute an inviting front-3/4 inspection angle pointing gently back toward the clearing center
  const toCenterX = -tx;
  const toCenterZ = 4.2 - tz;
  const len = Math.hypot(toCenterX, toCenterZ) || 1;
  const dirX = toCenterX / len;
  const dirZ = toCenterZ / len;

  const inspectDist = (2.65 + radius * 1.78) * (isPortrait ? 1.18 : 1.0);
  outCamPos.x = tx + dirX * inspectDist + (tx < 0 ? 0.35 : -0.35);
  outCamPos.y = Math.max(1.38, ty + target.lookHeight * 0.92 + 0.98);
  outCamPos.z = tz + dirZ * inspectDist;
  clampCameraGroundClearance(outCamPos);

  return CAMERA_PROP_FOCUS_FOV;
}

/**
 * `Wide` (Clearing Overview) mode:
 * Pulls back cleanly to frame the entire circular sketchbook clearing.
 */
export function computeWideClearingFrame(
  isPortrait: boolean,
  baseFov: number,
  outCamPos: Vec3Like,
  outLookAt: Vec3Like,
  clearingRadius = 13.0,
): number {
  const safeR = Math.max(6.0, Math.min(30.0, Number.isFinite(clearingRadius) ? clearingRadius : 13.0));
  const scale = safeR / 10.5;
  outLookAt.x = 0;
  outLookAt.y = 0.62 + CAMERA_UI_SAFE_Y_OFFSET;
  outLookAt.z = -0.55;

  outCamPos.x = 0;
  outCamPos.y = (isPortrait ? 5.65 : 4.75) * Math.max(0.8, Math.pow(scale, 0.86));
  outCamPos.z = (isPortrait ? 13.8 : 11.4) * Math.max(0.8, Math.pow(scale, 0.92));
  clampCameraGroundClearance(outCamPos);

  return Math.max(46, Math.min(54, baseFov + 2));
}

/**
 * Returns the subtle radial focus vignette opacity (`0.14` wide/auto, `0.26` close-up/prop focus).
 */
export function resolveFocusVignetteOpacity(mode: CameraFocusMode): number {
  if (mode === 'mi' || mode === 'focus' || mode === 'easel') {
    return 0.26;
  }
  return 0.14;
}

/**
 * Resolves exponential atmospheric fog (`THREE.FogExp2`) density matched to the active sky/circadian mode.
 */
export function resolveFogExp2Density(opts: {
  isNight: boolean;
  weatherMode?: 'clear' | 'overcast' | 'dream' | string;
}): number {
  if (opts.isNight) return 0.029;
  if (opts.weatherMode === 'overcast') return 0.027;
  if (opts.weatherMode === 'dream') return 0.025;
  return 0.021;
}

/**
 * `Avatar` (Third-Person Walk) initial framing:
 * Smoothly frames behind the user's avatar looking forward across the meadow.
 */
export function computeAvatarThirdPersonFrame(
  avatarPos: readonly [number, number, number],
  avatarHeading: number,
  isPortrait: boolean,
  baseFov: number,
  outCamPos: Vec3Like,
  outLookAt: Vec3Like,
): number {
  const [ax, ay, az] = avatarPos;
  const dist = isPortrait ? 5.95 : 4.95;
  const height = isPortrait ? 2.55 : 2.28;
  const backX = -Math.sin(avatarHeading);
  const backZ = -Math.cos(avatarHeading);

  outLookAt.x = ax;
  outLookAt.y = ay + 1.04 + CAMERA_UI_SAFE_Y_OFFSET * 0.7;
  outLookAt.z = az;

  outCamPos.x = ax + backX * dist;
  outCamPos.y = ay + height;
  outCamPos.z = az + backZ * dist;
  clampCameraGroundClearance(outCamPos);

  return Math.max(42, Math.min(54, baseFov));
}

/**
 * `Together` (Avatar + Mi Side-by-Side) framing:
 * Smoothly centers the midpoint between the user's avatar and Mi and pulls back
 * dynamically with their separation so both stay comfortably in frame.
 */
export function computeTogetherFrame(
  avatarPos: readonly [number, number, number],
  miPos: readonly [number, number, number],
  baseFov: number,
  isPortrait: boolean,
  outCamPos: Vec3Like,
  outLookAt: Vec3Like,
): number {
  const [ax, ay, az] = avatarPos;
  const [mx, my, mz] = miPos;
  const midX = (ax + mx) * 0.5;
  const midY = (ay + my) * 0.5;
  const midZ = (az + mz) * 0.5;

  const dx = mx - ax;
  const dz = mz - az;
  const sep = Math.hypot(dx, dz);

  // Choose a perpendicular camera direction favoring the +Z (front-of-meadow) side so both are side-by-side
  let sideX = 0;
  let sideZ = 1;
  if (sep > 0.25) {
    let perpX = -dz / sep;
    let perpZ = dx / sep;
    if (perpZ < 0) {
      perpX = -perpX;
      perpZ = -perpZ;
    }
    sideX = perpX * 0.72;
    sideZ = perpZ * 0.72 + 0.28;
    const norm = Math.hypot(sideX, sideZ) || 1;
    sideX /= norm;
    sideZ /= norm;
  }

  const dist = (isPortrait ? 5.9 : 4.75) + Math.min(sep, 16) * (isPortrait ? 0.92 : 0.74);
  const height = (isPortrait ? 2.65 : 2.25) + Math.min(sep, 16) * 0.16;

  outLookAt.x = midX;
  outLookAt.y = midY + 0.96 + CAMERA_UI_SAFE_Y_OFFSET * 0.75;
  outLookAt.z = midZ;

  outCamPos.x = midX + sideX * dist;
  outCamPos.y = midY + height;
  outCamPos.z = midZ + sideZ * dist;
  clampCameraGroundClearance(outCamPos);

  return Math.max(44, Math.min(54, baseFov + (sep > 5 ? 2 : 0)));
}

/**
 * Cycles the primary user-facing camera focus modes in order:
 * Standard: Auto -> Mi -> Focus -> Wide -> Auto.
 * Avatar Mode: Avatar -> Together -> 1st Person -> Mi -> Wide -> Avatar.
 */
export const USER_CAMERA_FOCUS_ORDER: readonly CameraFocusMode[] = [
  'auto',
  'mi',
  'focus',
  'wide',
] as const;

export const AVATAR_CAMERA_FOCUS_ORDER: readonly CameraFocusMode[] = [
  'avatar',
  'together',
  'first_person',
  'mi',
  'wide',
] as const;

export function nextUserCameraFocusMode(
  current: CameraFocusMode,
  avatarEnabled = false,
): CameraFocusMode {
  const order = avatarEnabled ? AVATAR_CAMERA_FOCUS_ORDER : USER_CAMERA_FOCUS_ORDER;
  const idx = order.indexOf(current);
  if (idx < 0) return order[0];
  return order[(idx + 1) % order.length];
}

export interface DynamicUiFramingInput {
  isPortrait: boolean;
  zenMode: boolean;
  drawMode: boolean;
  cameraFocus: CameraFocusMode;
  avatarControlsOpen: boolean;
  chatFocused: boolean;
  /** Fraction of viewport height occluded by a mobile virtual keyboard (0..0.6). */
  keyboardInsetRatio: number;
  creatorDrawerOpen: boolean;
  mailCardOpen: boolean;
}

export interface DynamicUiFramingOutput {
  /** Vertical target.y offset (negative shifts Yumi gently upward into clear upper-middle space). */
  targetYOffset: number;
  /** Horizontal screen-right target offset (positive shifts Yumi gently left away from right drawers). */
  targetScreenRightOffset: number;
}

/**
 * Pure, zero-allocation framing offsets keeping Yumi comfortably unobstructed when mobile keyboards,
 * Avatar joystick/action controls, Creator Tools drawers, or !mail postcards are open.
 */
export function computeDynamicUiFramingOffsets(
  input: DynamicUiFramingInput,
  out: DynamicUiFramingOutput = { targetYOffset: 0, targetScreenRightOffset: 0 },
): DynamicUiFramingOutput {
  if (input.zenMode || input.drawMode || input.cameraFocus === 'first_person') {
    out.targetYOffset = 0;
    out.targetScreenRightOffset = 0;
    return out;
  }

  const kbRatio = Math.max(0, Math.min(0.55, Number.isFinite(input.keyboardInsetRatio) ? input.keyboardInsetRatio : 0));
  let yOff = 0;
  if (input.chatFocused || kbRatio > 0.14) {
    yOff = (input.isPortrait ? -0.22 : -0.11) - kbRatio * (input.isPortrait ? 0.55 : 0.25);
  } else if (input.avatarControlsOpen) {
    yOff = input.isPortrait ? -0.17 : -0.10;
  }

  let rightOff = 0;
  if (!input.isPortrait) {
    if (input.creatorDrawerOpen) {
      rightOff = 0.36;
    } else if (input.mailCardOpen) {
      rightOff = 0.22;
    }
  }

  out.targetYOffset = Math.max(-0.48, Math.min(0.25, yOff));
  out.targetScreenRightOffset = Math.max(-0.45, Math.min(0.45, rightOff));
  return out;
}

/**
 * Smooth ease-out spring stiffness boost right after switching camera modes so transitions
 * between Default, Close-Up, Focus, Wide, Avatar, and First-Person glide decisively without overshoot.
 */
export function computeModeTransitionSpringBoost(
  elapsedSinceSwitchSec: number,
  baseStiffness: number,
): number {
  const safeBase = Math.max(6, Number.isFinite(baseStiffness) ? baseStiffness : 20);
  if (elapsedSinceSwitchSec < 0 || elapsedSinceSwitchSec >= 0.65) {
    return safeBase;
  }
  const u = elapsedSinceSwitchSec / 0.65;
  const boost = 1.0 + 0.34 * (1 - u) * (1 - u);
  return safeBase * boost;
}
