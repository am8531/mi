/**
 * Shared 60 FPS mutable state + pure movement/co-play math for the playable 3D User Avatar.
 * Zero React dependencies; unit-testable directly via node:test.
 */

export type AvatarPosture =
  | 'idle'
  | 'walk'
  | 'sit'
  | 'wave'
  | 'clap'
  | 'nod'
  | 'spin'
  | 'beckon'
  | 'hug';
export type AvatarGestureKind = 'none' | 'wave' | 'clap' | 'nod' | 'spin' | 'beckon' | 'hug';
export type AvatarLookChangeKind = 'coat' | 'hair' | 'scarf' | 'height' | null;
export type AvatarSitSurface = 'none' | 'grass' | 'bench' | 'picnic';

export interface StaticColliderCircle {
  x: number;
  z: number;
  radius?: number;
  r?: number;
}

export interface UserAvatarRuntimeState {
  active: boolean;
  firstPerson: boolean;
  fpYaw: number;
  fpPitch: number;
  fpEyeY: number;
  fpBobPhase: number;
  x: number;
  y: number;
  z: number;
  heading: number;
  speed: number;
  vx: number;
  vz: number;
  posture: AvatarPosture;
  sitSurface: AvatarSitSurface;
  sitStartedAt: number;
  waveUntil: number;
  waveSeq: number;
  activeGesture: AvatarGestureKind;
  gestureStartedAt: number;
  gestureUntil: number;
  clapSeq: number;
  nodSeq: number;
  spinSeq: number;
  beckonSeq: number;
  callMiSeq: number;
  followMeActive: boolean;
  sitTogetherSeq: number;
  lookChangedSeq: number;
  lookChangedKind: AvatarLookChangeKind;
  avatarSpawnSeq: number;
  avatarDespawnSeq: number;
  hugBlend: number;
  lastMovedAt: number;
  walkTarget: { x: number; z: number } | null;
  headPos: [number, number, number];
  spawnRingSeq: number;
  spawnRingPos: [number, number, number];
  lastBallKickAt: number;
  lastBallKickSeq: number;
}

export interface AvatarUiSnapshot {
  active: boolean;
  isSitting: boolean;
  sitSurface: AvatarSitSurface;
  followMeActive: boolean;
  activeGesture: AvatarGestureKind;
}

export const FP_PITCH_MIN = -(60 * Math.PI) / 180;
export const FP_PITCH_MAX = (65 * Math.PI) / 180;

export const userAvatarState: UserAvatarRuntimeState = {
  active: false,
  firstPerson: false,
  fpYaw: Math.PI,
  fpPitch: 0,
  fpEyeY: 1.06,
  fpBobPhase: 0,
  x: 0,
  y: 0,
  z: 2.2,
  heading: Math.PI,
  speed: 0,
  vx: 0,
  vz: 0,
  posture: 'idle',
  sitSurface: 'none',
  sitStartedAt: 0,
  waveUntil: 0,
  waveSeq: 0,
  activeGesture: 'none',
  gestureStartedAt: 0,
  gestureUntil: 0,
  clapSeq: 0,
  nodSeq: 0,
  spinSeq: 0,
  beckonSeq: 0,
  callMiSeq: 0,
  followMeActive: false,
  sitTogetherSeq: 0,
  lookChangedSeq: 0,
  lookChangedKind: null,
  avatarSpawnSeq: 0,
  avatarDespawnSeq: 0,
  hugBlend: 0,
  lastMovedAt: 0,
  walkTarget: null,
  headPos: [0, 1.19, 2.2],
  spawnRingSeq: 0,
  spawnRingPos: [0, 0.02, 2.2],
  lastBallKickAt: 0,
  lastBallKickSeq: 0,
};

let uiSnapshot: AvatarUiSnapshot = {
  active: false,
  isSitting: false,
  sitSurface: 'none',
  followMeActive: false,
  activeGesture: 'none',
};

const uiListeners = new Set<() => void>();

function emitUiSnapshot(): void {
  const nextActive = userAvatarState.active;
  const nextSitting = userAvatarState.posture === 'sit';
  const nextSurface = userAvatarState.sitSurface;
  const nextFollow = userAvatarState.followMeActive;
  const nextGesture = userAvatarState.activeGesture;
  if (
    uiSnapshot.active === nextActive &&
    uiSnapshot.isSitting === nextSitting &&
    uiSnapshot.sitSurface === nextSurface &&
    uiSnapshot.followMeActive === nextFollow &&
    uiSnapshot.activeGesture === nextGesture
  ) {
    return;
  }
  uiSnapshot = {
    active: nextActive,
    isSitting: nextSitting,
    sitSurface: nextSurface,
    followMeActive: nextFollow,
    activeGesture: nextGesture,
  };
  uiListeners.forEach((fn) => fn());
}

export function subscribeAvatarUi(listener: () => void): () => void {
  uiListeners.add(listener);
  return () => {
    uiListeners.delete(listener);
  };
}

export function getAvatarUiSnapshot(): AvatarUiSnapshot {
  return uiSnapshot;
}

export function normalizeAngleDelta(delta: number): number {
  let d = delta;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  return d;
}

/**
 * Extracts initial First-Person yaw & clamped pitch directly from the live camera
 * world forward vector so entering 1st Person never snaps or disorients the user.
 */
export function initFirstPersonYawPitch(
  camFwdX: number,
  camFwdY: number,
  camFwdZ: number,
): { yaw: number; pitch: number } {
  const horiz = Math.hypot(camFwdX, camFwdZ);
  const yaw = horiz > 1e-5 ? Math.atan2(camFwdX, camFwdZ) : Math.PI;
  const clampedY = Math.max(-1, Math.min(1, camFwdY));
  const rawPitch = Math.asin(clampedY);
  const pitch = Math.max(FP_PITCH_MIN, Math.min(FP_PITCH_MAX, rawPitch));
  return { yaw, pitch };
}

/**
 * Applies screen-space look drag delta (pixels) to unlimited 360° yaw and
 * strictly clamped [-60°, +65°] pitch.
 */
export function applyFirstPersonLookDelta(
  state: Pick<UserAvatarRuntimeState, 'fpYaw' | 'fpPitch'>,
  deltaPxX: number,
  deltaPxY: number,
  sensitivity = 1.0,
): void {
  const sens = Math.max(0.35, Math.min(2.4, Number.isFinite(sensitivity) ? sensitivity : 1.0));
  state.fpYaw -= deltaPxX * 0.0042 * sens;
  const nextPitch = state.fpPitch - deltaPxY * 0.0036 * sens;
  state.fpPitch = Math.max(FP_PITCH_MIN, Math.min(FP_PITCH_MAX, nextPitch));
}

/**
 * Computes the smooth target First-Person eye elevation (standing, bench-seated,
 * or picnic/grass-seated) plus an optional subtle ±0.022m sinusoidal walk head-bob.
 */
export function computeFirstPersonEyeY(
  posture: AvatarPosture,
  sitSurface: AvatarSitSurface,
  avatarScale: number,
  bobPhase: number,
  speed: number,
  headBobEnabled: boolean,
): number {
  const scale = Math.max(0.9, Math.min(1.3, Number.isFinite(avatarScale) ? avatarScale : 1.08));
  let baseEyeY = 0.98 * scale;
  if (posture === 'sit') {
    baseEyeY = sitSurface === 'bench' ? 0.92 * scale : 0.56 * scale;
  }
  const bobAmp =
    headBobEnabled && posture !== 'sit' && speed > 0.15
      ? Math.min(1, speed / 2.6) * 0.022
      : 0;
  return baseEyeY + Math.sin(bobPhase) * bobAmp;
}

export function clampXZToMeadow(
  x: number,
  z: number,
  clearingRadius: number,
  margin = 0.9,
): { x: number; z: number } {
  const maxR = Math.max(2.0, clearingRadius - margin);
  const dist = Math.hypot(x, z);
  if (dist <= maxR || dist < 1e-6) {
    return { x, z };
  }
  const s = maxR / dist;
  return { x: x * s, z: z * s };
}

/**
 * Spawns the user's avatar ~2.2m ahead-and-sideways of Mi (+33° offset so the avatar
 * never spawns directly on the camera-to-Mi sightline blocking her), facing back toward Mi.
 */
export function computeAvatarSpawnPoint(
  miX: number,
  miZ: number,
  miHeading: number,
  clearingRadius: number,
): { x: number; z: number; heading: number } {
  const spawnDist = 2.2;
  const sideOffsetAngle = miHeading + 0.58;
  const rawX = miX + Math.sin(sideOffsetAngle) * spawnDist;
  const rawZ = miZ + Math.cos(sideOffsetAngle) * spawnDist;
  let clamped = clampXZToMeadow(rawX, rawZ, clearingRadius, 1.15);

  // If Mi is standing near the perimeter facing outward, spawn toward meadow center instead.
  const distToMi = Math.hypot(clamped.x - miX, clamped.z - miZ);
  if (distToMi < 1.65) {
    const toCenterAngle = Math.atan2(-miX, -miZ) + 0.35;
    clamped = clampXZToMeadow(
      miX + Math.sin(toCenterAngle) * spawnDist,
      miZ + Math.cos(toCenterAngle) * spawnDist,
      clearingRadius,
      1.15,
    );
  }

  const facingMi = Math.atan2(miX - clamped.x, miZ - clamped.z);
  return { x: clamped.x, z: clamped.z, heading: facingMi };
}

export function activateUserAvatar(
  miX: number,
  miZ: number,
  miHeading: number,
  clearingRadius: number,
  avatarScale = 1.08,
  nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now(),
): void {
  const spawn = computeAvatarSpawnPoint(miX, miZ, miHeading, clearingRadius);
  userAvatarState.active = true;
  userAvatarState.x = spawn.x;
  userAvatarState.y = 0;
  userAvatarState.z = spawn.z;
  userAvatarState.heading = spawn.heading;
  userAvatarState.fpYaw = spawn.heading;
  userAvatarState.fpPitch = -0.04;
  userAvatarState.fpEyeY = 0.98 * avatarScale;
  userAvatarState.fpBobPhase = 0;
  userAvatarState.speed = 0;
  userAvatarState.vx = 0;
  userAvatarState.vz = 0;
  userAvatarState.posture = 'idle';
  userAvatarState.sitSurface = 'none';
  userAvatarState.sitStartedAt = 0;
  userAvatarState.waveUntil = 0;
  userAvatarState.activeGesture = 'none';
  userAvatarState.gestureStartedAt = 0;
  userAvatarState.gestureUntil = 0;
  userAvatarState.hugBlend = 0;
  userAvatarState.lastMovedAt = nowMs;
  userAvatarState.walkTarget = null;
  userAvatarState.headPos[0] = spawn.x;
  userAvatarState.headPos[1] = 1.12 * avatarScale;
  userAvatarState.headPos[2] = spawn.z;
  userAvatarState.spawnRingSeq += 1;
  userAvatarState.avatarSpawnSeq += 1;
  userAvatarState.spawnRingPos[0] = spawn.x;
  userAvatarState.spawnRingPos[1] = 0.025;
  userAvatarState.spawnRingPos[2] = spawn.z;
  emitUiSnapshot();
}

export function deactivateUserAvatar(): void {
  const wasActive = userAvatarState.active;
  userAvatarState.active = false;
  userAvatarState.firstPerson = false;
  userAvatarState.followMeActive = false;
  userAvatarState.speed = 0;
  userAvatarState.vx = 0;
  userAvatarState.vz = 0;
  userAvatarState.posture = 'idle';
  userAvatarState.sitSurface = 'none';
  userAvatarState.sitStartedAt = 0;
  userAvatarState.waveUntil = 0;
  userAvatarState.activeGesture = 'none';
  userAvatarState.gestureStartedAt = 0;
  userAvatarState.gestureUntil = 0;
  userAvatarState.hugBlend = 0;
  userAvatarState.walkTarget = null;
  if (wasActive) {
    userAvatarState.avatarDespawnSeq += 1;
  }
  emitUiSnapshot();
}

export function triggerAvatarGesture(
  kind: 'wave' | 'clap' | 'nod' | 'spin' | 'beckon',
  nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now(),
): void {
  if (!userAvatarState.active) return;
  const durations: Record<'wave' | 'clap' | 'nod' | 'spin' | 'beckon', number> = {
    wave: 1850,
    clap: 1650,
    nod: 1150,
    spin: 1200,
    beckon: 1350,
  };
  const dur = durations[kind];
  userAvatarState.activeGesture = kind;
  userAvatarState.gestureStartedAt = nowMs;
  userAvatarState.gestureUntil = nowMs + dur;
  if (kind === 'wave') {
    userAvatarState.waveUntil = nowMs + dur;
    userAvatarState.waveSeq += 1;
  } else if (kind === 'clap') {
    userAvatarState.clapSeq += 1;
  } else if (kind === 'nod') {
    userAvatarState.nodSeq += 1;
  } else if (kind === 'spin') {
    userAvatarState.spinSeq += 1;
  } else if (kind === 'beckon') {
    userAvatarState.beckonSeq += 1;
  }
  if (userAvatarState.posture !== 'sit' && userAvatarState.posture !== 'hug') {
    userAvatarState.posture = kind;
  }
  emitUiSnapshot();
}

export function triggerAvatarWave(
  nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now(),
): void {
  triggerAvatarGesture('wave', nowMs);
}

export function triggerAvatarCallMi(
  nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now(),
): void {
  if (!userAvatarState.active) return;
  userAvatarState.callMiSeq += 1;
  triggerAvatarGesture('beckon', nowMs);
}

export function setAvatarFollowMe(enabled: boolean): void {
  if (!userAvatarState.active && enabled) return;
  if (userAvatarState.followMeActive === enabled) return;
  userAvatarState.followMeActive = enabled;
  emitUiSnapshot();
}

export function toggleAvatarFollowMe(): boolean {
  const next = !userAvatarState.followMeActive;
  setAvatarFollowMe(next);
  return userAvatarState.followMeActive;
}

export function triggerAvatarSitTogether(
  benchPos: [number, number, number] | null,
  picnicPos: [number, number, number] | null,
  nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now(),
): void {
  if (!userAvatarState.active) return;
  if (userAvatarState.posture !== 'sit') {
    toggleAvatarSit(benchPos, picnicPos, nowMs);
  }
  userAvatarState.sitTogetherSeq += 1;
}

export function notifyAvatarLookChanged(kind: Exclude<AvatarLookChangeKind, null>): void {
  if (!userAvatarState.active) return;
  userAvatarState.lookChangedKind = kind;
  userAvatarState.lookChangedSeq += 1;
}

export function standUpUserAvatarIfSitting(): boolean {
  if (userAvatarState.posture !== 'sit') return false;
  userAvatarState.posture = 'idle';
  userAvatarState.sitSurface = 'none';
  userAvatarState.sitStartedAt = 0;
  userAvatarState.y = 0;
  emitUiSnapshot();
  return true;
}

export function setAvatarWalkTarget(
  x: number,
  z: number,
  clearingRadius: number,
): { x: number; z: number } {
  const clamped = clampXZToMeadow(x, z, clearingRadius, 0.9);
  userAvatarState.walkTarget = clamped;
  if (userAvatarState.posture === 'sit') {
    userAvatarState.posture = 'idle';
    userAvatarState.sitSurface = 'none';
    userAvatarState.sitStartedAt = 0;
    emitUiSnapshot();
  }
  return clamped;
}

export interface SitTargetResolution {
  surface: AvatarSitSurface;
  x: number;
  z: number;
  heading: number;
  seatY: number;
}

/**
 * Resolves where the user's avatar sits:
 * - Snaps cleanly onto the park bench or picnic blanket if within 2.0m (leaving room for Mi beside them!).
 * - Otherwise sits peacefully on the grass right where the avatar stands.
 */
export function resolveAvatarSitTarget(
  avatarX: number,
  avatarZ: number,
  avatarHeading: number,
  benchPos: [number, number, number] | null,
  picnicPos: [number, number, number] | null,
): SitTargetResolution {
  const snapRadius = 2.0;
  const dBench = benchPos ? Math.hypot(avatarX - benchPos[0], avatarZ - benchPos[2]) : Infinity;
  const dPicnic = picnicPos ? Math.hypot(avatarX - picnicPos[0], avatarZ - picnicPos[2]) : Infinity;

  if (benchPos && dBench <= snapRadius && dBench <= dPicnic) {
    // Sit slightly left of bench center so Mi can sit cleanly on the right side
    return {
      surface: 'bench',
      x: benchPos[0] - 0.42,
      z: benchPos[2] + 0.08,
      heading: 0.08,
      seatY: 0.42,
    };
  }

  if (picnicPos && dPicnic <= snapRadius) {
    // Sit on the left side of the blanket facing slightly inward so Mi has space beside you
    return {
      surface: 'picnic',
      x: picnicPos[0] - 0.48,
      z: picnicPos[2] + 0.14,
      heading: 0.42,
      seatY: 0.04,
    };
  }

  return {
    surface: 'grass',
    x: avatarX,
    z: avatarZ,
    heading: avatarHeading,
    seatY: 0,
  };
}

export function toggleAvatarSit(
  benchPos: [number, number, number] | null,
  picnicPos: [number, number, number] | null,
  nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now(),
): boolean {
  if (!userAvatarState.active) return false;
  if (userAvatarState.posture === 'sit') {
    userAvatarState.posture = 'idle';
    userAvatarState.sitSurface = 'none';
    userAvatarState.sitStartedAt = 0;
    userAvatarState.y = 0;
    emitUiSnapshot();
    return false;
  }

  const target = resolveAvatarSitTarget(
    userAvatarState.x,
    userAvatarState.z,
    userAvatarState.heading,
    benchPos,
    picnicPos,
  );
  userAvatarState.walkTarget = null;
  userAvatarState.speed = 0;
  userAvatarState.vx = 0;
  userAvatarState.vz = 0;
  userAvatarState.x = target.x;
  userAvatarState.z = target.z;
  userAvatarState.y = target.seatY;
  userAvatarState.heading = target.heading;
  userAvatarState.posture = 'sit';
  userAvatarState.sitSurface = target.surface;
  userAvatarState.sitStartedAt = nowMs;
  emitUiSnapshot();
  return true;
}

/**
 * Computes Mi's companion walking target beside the user's avatar:
 * - Friendly (`grudgeScore < 0.45`): trots to a ~1.35m side offset right beside the avatar.
 * - Sulky (`grudgeScore >= 0.45`): stubbornly keeps a ~3.5m distance behind/aside.
 */
export function computeMiSideCompanionTarget(
  avatarX: number,
  avatarZ: number,
  avatarHeading: number,
  grudgeScore: number,
  clearingRadius: number,
): { x: number; z: number; sulky: boolean } {
  const sulky = grudgeScore >= 0.45;
  if (sulky) {
    const behindAngle = avatarHeading + Math.PI * 0.78;
    const clamped = clampXZToMeadow(
      avatarX + Math.sin(behindAngle) * 3.5,
      avatarZ + Math.cos(behindAngle) * 3.5,
      clearingRadius,
      1.0,
    );
    return { x: clamped.x, z: clamped.z, sulky: true };
  }

  // Right-side shoulder offset (~1.35m) with tiny trailing lag so Mi walks naturally alongside
  const sideAngle = avatarHeading - Math.PI * 0.56;
  const clamped = clampXZToMeadow(
    avatarX + Math.sin(sideAngle) * 1.35,
    avatarZ + Math.cos(sideAngle) * 1.35,
    clearingRadius,
    1.0,
  );
  return { x: clamped.x, z: clamped.z, sulky: false };
}

export interface AvatarStepInput {
  joyX: number;
  joyY: number;
  camForwardX: number;
  camForwardZ: number;
  camRightX: number;
  camRightZ: number;
  dt: number;
  clearingRadius: number;
  miX: number;
  miZ: number;
  colliders: readonly StaticColliderCircle[];
  moveSpeedScale: number;
  avatarScale: number;
  nowMs: number;
  /** Optional safe collision radius override (used during active Hug so characters can embrace without jittering). */
  minMiDistOverride?: number | null;
  /** Optional explicit facing yaw lock (e.g. keep facing Mi while stepping backward out of a hug). */
  facingYawOverride?: number | null;
}

/**
 * Explicitly commits a persisted facing yaw to `userAvatarState` (e.g. on hug exit)
 * and clears residual movement velocity/walk target so the avatar holds a natural
 * face-to-face orientation smoothly until the user inputs a new move or action.
 */
export function commitAvatarFacingYaw(
  state: UserAvatarRuntimeState,
  yaw: number,
  clearMovement = true,
): void {
  if (Number.isFinite(yaw)) {
    if (!state.firstPerson) {
      state.heading = yaw;
      state.fpYaw = yaw;
    } else {
      state.heading = state.fpYaw;
    }
  }
  if (clearMovement) {
    state.walkTarget = null;
    state.vx = 0;
    state.vz = 0;
    state.speed = 0;
    state.activeGesture = 'none';
    if (state.posture !== 'sit') {
      state.posture = 'idle';
    }
  }
}

export interface AvatarStepResult {
  dx: number;
  dz: number;
  moving: boolean;
}

const AVATAR_BASE_WALK_SPEED = 3.25;
const AVATAR_RADIUS = 0.42;
const MI_COLLISION_DIST = 0.92;

/**
 * Pure per-frame avatar locomotion step with camera-relative joystick input,
 * tap-to-walk target pursuit (immediately cancelled on joystick touch),
 * smooth collision sliding around static landmarks AND Mi (never clips through Mi),
 * and meadow boundary clamping.
 */
export function stepAvatarMovement(
  state: UserAvatarRuntimeState,
  input: AvatarStepInput,
): AvatarStepResult {
  if (!state.active) {
    return { dx: 0, dz: 0, moving: false };
  }

  const dt = Math.min(Math.max(input.dt, 0.001), 0.1);
  const prevX = state.x;
  const prevZ = state.z;
  const prevPosture = state.posture;

  const joyMag = Math.hypot(input.joyX, input.joyY);
  const hasJoy = joyMag > 0.06;

  let desiredDirX = 0;
  let desiredDirZ = 0;
  let desiredSpeed = 0;

  if (hasJoy) {
    // Joystick touch immediately cancels tap-to-walk and wakes from sitting
    state.walkTarget = null;
    const clampedMag = Math.min(1, joyMag);
    const nx = input.joyX / joyMag;
    const ny = input.joyY / joyMag;
    // Standardized joystick basis: joyY = +1 (thumb UP) moves along camForward,
    // joyY = -1 (thumb DOWN) moves opposite camForward, joyX = +1 moves along camRight.
    desiredDirX = input.camRightX * nx + input.camForwardX * ny;
    desiredDirZ = input.camRightZ * nx + input.camForwardZ * ny;
    const dirLen = Math.hypot(desiredDirX, desiredDirZ);
    if (dirLen > 1e-5) {
      desiredDirX /= dirLen;
      desiredDirZ /= dirLen;
    }
    desiredSpeed = AVATAR_BASE_WALK_SPEED * Math.max(0.45, input.moveSpeedScale) * clampedMag;
  } else if (state.walkTarget) {
    const tx = state.walkTarget.x - state.x;
    const tz = state.walkTarget.z - state.z;
    const dist = Math.hypot(tx, tz);
    if (dist <= 0.16) {
      state.walkTarget = null;
    } else {
      desiredDirX = tx / dist;
      desiredDirZ = tz / dist;
      const slowDown = dist < 0.85 ? Math.max(0.32, dist / 0.85) : 1.0;
      desiredSpeed = AVATAR_BASE_WALK_SPEED * Math.max(0.45, input.moveSpeedScale) * slowDown;
    }
  }

  const isTryingToMove = desiredSpeed > 0.05;
  if (isTryingToMove && state.posture === 'sit') {
    state.posture = 'walk';
    state.sitSurface = 'none';
    state.sitStartedAt = 0;
    state.y = 0;
  }

  // Smooth acceleration / deceleration
  const targetVx = desiredDirX * desiredSpeed;
  const targetVz = desiredDirZ * desiredSpeed;
  const accelAlpha = 1 - Math.exp(-(isTryingToMove ? 11.5 : 14.0) * dt);
  state.vx += (targetVx - state.vx) * accelAlpha;
  state.vz += (targetVz - state.vz) * accelAlpha;

  let nextX = state.x + state.vx * dt;
  let nextZ = state.z + state.vz * dt;

  // Slide cleanly around static world landmarks/props
  for (let i = 0; i < input.colliders.length; i++) {
    const c = input.colliders[i];
    const colR = c.radius ?? c.r ?? 0;
    const minDist = colR + AVATAR_RADIUS;
    const ox = nextX - c.x;
    const oz = nextZ - c.z;
    const dSq = ox * ox + oz * oz;
    if (dSq < minDist * minDist) {
      const d = Math.sqrt(dSq);
      if (d > 1e-5) {
        const push = minDist - d;
        nextX += (ox / d) * push;
        nextZ += (oz / d) * push;
      } else {
        nextZ += minDist;
      }
    }
  }

  // Never clip through Mi — gentle collision slide (with safe hug distance override when hugging)
  const effectiveMiDist =
    typeof input.minMiDistOverride === 'number' && input.minMiDistOverride > 0.35
      ? input.minMiDistOverride
      : MI_COLLISION_DIST;
  const mx = nextX - input.miX;
  const mz = nextZ - input.miZ;
  const mDistSq = mx * mx + mz * mz;
  if (mDistSq < effectiveMiDist * effectiveMiDist) {
    const mDist = Math.sqrt(mDistSq);
    if (mDist > 1e-5) {
      const push = effectiveMiDist - mDist;
      nextX += (mx / mDist) * push;
      nextZ += (mz / mDist) * push;
    } else {
      nextZ += effectiveMiDist;
    }
    // If tap-to-walk destination was literally inside Mi, stop politely beside her
    if (state.walkTarget && typeof input.minMiDistOverride !== 'number') {
      const targetToMi = Math.hypot(
        state.walkTarget.x - input.miX,
        state.walkTarget.z - input.miZ,
      );
      if (targetToMi < effectiveMiDist + 0.15) {
        state.walkTarget = null;
      }
    }
  }

  // Clamp cleanly inside meadow boundary
  const clamped = clampXZToMeadow(nextX, nextZ, input.clearingRadius, 0.9);
  state.x = clamped.x;
  state.z = clamped.z;

  const actualDx = state.x - prevX;
  const actualDz = state.z - prevZ;
  const actualSpeed = Math.hypot(actualDx, actualDz) / dt;
  state.speed = actualSpeed;

  const prevGesture = state.activeGesture;
  if (state.activeGesture !== 'none' && state.activeGesture !== 'hug' && input.nowMs >= state.gestureUntil) {
    state.activeGesture = 'none';
  }

  const hasFacingOverride =
    typeof input.facingYawOverride === 'number' && Number.isFinite(input.facingYawOverride);

  const moving = actualSpeed > 0.12 && (isTryingToMove || hasJoy || state.walkTarget !== null);
  if (moving) {
    state.lastMovedAt = input.nowMs;
    if (state.firstPerson) {
      state.heading = state.fpYaw;
    } else if (hasFacingOverride) {
      // Explicitly hold facing target (e.g. facing Mi while stepping back after a hug)
      // instead of spinning 180° into the reverse step-back velocity vector.
      const diff = normalizeAngleDelta(input.facingYawOverride! - state.heading);
      const turnAlpha = 1 - Math.exp(-13.5 * dt);
      state.heading += diff * turnAlpha;
    } else {
      const targetHeading = Math.atan2(actualDx, actualDz);
      const diff = normalizeAngleDelta(targetHeading - state.heading);
      const turnAlpha = 1 - Math.exp(-13.5 * dt);
      state.heading += diff * turnAlpha;
    }
    state.y = 0;
    if (state.activeGesture !== 'hug') {
      state.posture = 'walk';
    }
  } else {
    if (state.firstPerson) {
      state.heading = state.fpYaw;
    } else if (hasFacingOverride) {
      const diff = normalizeAngleDelta(input.facingYawOverride! - state.heading);
      const turnAlpha = 1 - Math.exp(-12.0 * dt);
      state.heading += diff * turnAlpha;
    }
    if (state.activeGesture === 'hug') {
      state.y = 0;
      state.posture = 'hug';
    } else if (state.posture !== 'sit') {
      state.y = 0;
      if (state.activeGesture !== 'none' && input.nowMs < state.gestureUntil) {
        state.posture = state.activeGesture;
      } else {
        state.posture = input.nowMs < state.waveUntil ? 'wave' : 'idle';
      }
    }
  }

  // Update live 3D head world position so Mi makes real 3D eye contact
  if (state.firstPerson) {
    state.headPos[0] = state.x;
    state.headPos[1] = state.fpEyeY;
    state.headPos[2] = state.z;
  } else {
    const sitHeadDrop =
      state.posture === 'sit'
        ? state.sitSurface === 'bench'
          ? -0.05
          : -0.34
        : 0;
    state.headPos[0] = state.x;
    state.headPos[1] = Math.max(0.62, state.y + 1.12 * input.avatarScale + sitHeadDrop);
    state.headPos[2] = state.z;
  }

  if ((prevPosture === 'sit' && state.posture !== 'sit') || prevGesture !== state.activeGesture) {
    emitUiSnapshot();
  }

  return { dx: actualDx, dz: actualDz, moving };
}
