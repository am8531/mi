/**
 * Pure, zero-allocation 3D gaze alignment, body follow-through, and canvas ink
 * stroke centroid math helpers shared by ChibiCharacter, FloorCanvas, EaselProp,
 * and MiWorldModel.
 */

export const HEAD_YAW_CLAMP_RAD = 0.95; // ±54°
export const HEAD_PITCH_MIN_RAD = -0.32;
export const HEAD_PITCH_MAX_RAD = 0.36;
export const BODY_FOLLOW_YAW_THRESHOLD_RAD = 0.42; // ~24°

export interface Vec3Coords {
  x: number;
  y: number;
  z: number;
}

export interface LocalHeadLookResult {
  rawYaw: number;
  rawPitch: number;
  targetHeadYaw: number;
  targetHeadPitch: number;
  shouldTurnBody: boolean;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Given a target point already transformed into `bodyRoot` local coordinates
 * (`bodyRoot.worldToLocal(_localTarget)`) and `headGroup.position`, computes
 * exact local yaw & pitch so Mi's local `+Z` forward axis points dead-center
 * at the 3D world target. Mutates `out` in place (zero allocations).
 */
export function computeLocalHeadLookAngles(
  localTarget: Vec3Coords,
  headLocalPos: Vec3Coords,
  out: LocalHeadLookResult,
): LocalHeadLookResult {
  const dx = localTarget.x - headLocalPos.x;
  const dy = localTarget.y - headLocalPos.y;
  const dz = localTarget.z - headLocalPos.z;
  const horiz = Math.max(0.001, Math.hypot(dx, dz));

  const rawYaw = Math.atan2(dx, dz);
  const rawPitch = -Math.atan2(dy, horiz);

  out.rawYaw = rawYaw;
  out.rawPitch = rawPitch;
  out.targetHeadYaw = clamp(rawYaw, -HEAD_YAW_CLAMP_RAD, HEAD_YAW_CLAMP_RAD);
  out.targetHeadPitch = clamp(rawPitch, HEAD_PITCH_MIN_RAD, HEAD_PITCH_MAX_RAD);
  out.shouldTurnBody = Math.abs(rawYaw) > BODY_FOLLOW_YAW_THRESHOLD_RAD;
  return out;
}

/**
 * Returns true strictly when a canvas has non-empty ink content (user strokes,
 * an active stamp, or verified non-empty raster ink pixels).
 */
export function hasActiveCanvasInk(
  strokeCount: number,
  hasStamp: boolean,
  hasInkPixels: boolean,
): boolean {
  return strokeCount > 0 || hasStamp || hasInkPixels;
}

/**
 * Computes the normalized [0..1, 0..1] centroid of all recorded ink strokes.
 * Returns null if there are no stroke vertices.
 */
export function computeInkStrokeCentroidNormalized(
  strokes: readonly (readonly [number, number][])[],
): [number, number] | null {
  let sumX = 0;
  let sumY = 0;
  let count = 0;
  for (let i = 0; i < strokes.length; i++) {
    const stroke = strokes[i];
    for (let j = 0; j < stroke.length; j++) {
      const pt = stroke[j];
      if (Number.isFinite(pt[0]) && Number.isFinite(pt[1])) {
        sumX += pt[0];
        sumY += pt[1];
        count++;
      }
    }
  }
  if (count === 0) return null;
  return [clamp(sumX / count, 0, 1), clamp(sumY / count, 0, 1)];
}

/**
 * Scans an RGBA ImageData buffer at a coarse stride to detect whether any non-transparent
 * ink exists and compute its normalized [0..1, 0..1] centroid.
 * Returns null when the canvas is completely blank.
 */
export function computeRasterInkCentroidNormalized(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  step = 8,
): { centroid: [number, number]; inkSamples: number } | null {
  if (width <= 0 || height <= 0 || rgba.length < width * height * 4) return null;
  let sumX = 0;
  let sumY = 0;
  let count = 0;
  const stride = Math.max(1, step);
  for (let y = 0; y < height; y += stride) {
    const rowOff = y * width;
    for (let x = 0; x < width; x += stride) {
      const alpha = rgba[(rowOff + x) * 4 + 3];
      if (alpha > 24) {
        sumX += x / width;
        sumY += y / height;
        count++;
      }
    }
  }
  if (count === 0) return null;
  return {
    centroid: [clamp(sumX / count, 0, 1), clamp(sumY / count, 0, 1)],
    inkSamples: count,
  };
}

/**
 * Maps floor canvas normalized coordinates (nx, ny in [0..1]) to 3D world space.
 * FloorCanvas plane sits at [0, 0.015, 2.35], size 5.0 x 5.0, rotated [-PI/2, 0, 0].
 */
export function mapFloorCanvasNormalizedToWorld(
  nx: number,
  ny: number,
  worldSize = 5.0,
  centerZ = 2.35,
): [number, number, number] {
  const x = (clamp(nx, 0, 1) - 0.5) * worldSize;
  const z = centerZ + (clamp(ny, 0, 1) - 0.5) * worldSize;
  return [x, 0.04, z];
}

/**
 * Maps easel canvas normalized coordinates (nx, ny in [0..1]) to 3D world space.
 * EaselProp sits at [-3.85, 0, -2.1], rotationY = 0.52, canvas center at local
 * (0, 1.65, 0.145) tilted rotationX = -0.1, plane size 1.46 x 1.46 at local z = 0.032.
 */
export function mapEaselCanvasNormalizedToWorld(
  nx: number,
  ny: number,
): [number, number, number] {
  const planeSize = 1.46;
  const localX = (clamp(nx, 0, 1) - 0.5) * planeSize;
  const localYOnPlane = (0.5 - clamp(ny, 0, 1)) * planeSize;
  const localZOnPlane = 0.032;

  // Tilt by rotationX = -0.1 around board center (0, 1.65, 0.145)
  const cosTilt = Math.cos(-0.1);
  const sinTilt = Math.sin(-0.1);
  const tiltedY = localYOnPlane * cosTilt - localZOnPlane * sinTilt;
  const tiltedZ = localYOnPlane * sinTilt + localZOnPlane * cosTilt;

  const easelLocalX = localX;
  const easelLocalY = 1.65 + tiltedY;
  const easelLocalZ = 0.145 + tiltedZ;

  // Rotate around Y by 0.62 (matching EaselProp group rotation) and translate by [-3.85, 0, -2.1]
  const cosY = Math.cos(0.62);
  const sinY = Math.sin(0.62);
  const worldX = -3.85 + easelLocalX * cosY + easelLocalZ * sinY;
  const worldY = easelLocalY;
  const worldZ = -2.1 - easelLocalX * sinY + easelLocalZ * cosY;

  return [worldX, worldY, worldZ];
}

export const POINT_FOCUS_RETICLE_RADIUS = 0.28;

export interface FocusIndicatorInput {
  show3DFocus: boolean;
  drawMode: boolean;
  focusTargetPos: readonly [number, number, number] | null;
  focusTargetLookHeight: number;
  focusTargetFootprintRadius: number;
  isPointTarget: boolean;
  activeGazeWorldTarget: readonly [number, number, number] | null;
}

export interface FocusIndicatorResolved {
  visible: boolean;
  groundX: number;
  groundZ: number;
  targetX: number;
  targetY: number;
  targetZ: number;
  radius: number;
}

/**
 * Resolves the exact 3D ground reticle + sightline endpoint in place (zero allocations).
 * Strictly hides both when `show3DFocus` is false or during Draw Mode.
 */
export function resolveFocusIndicatorState(
  input: FocusIndicatorInput,
  out: FocusIndicatorResolved,
): FocusIndicatorResolved {
  if (!input.show3DFocus || input.drawMode) {
    out.visible = false;
    return out;
  }

  if (input.focusTargetPos) {
    const gx = input.focusTargetPos[0];
    const gz = input.focusTargetPos[2];
    const ty = Math.max(0.05, input.focusTargetLookHeight);
    out.visible = true;
    out.groundX = gx;
    out.groundZ = gz;
    out.targetX = gx;
    out.targetY = ty;
    out.targetZ = gz;
    out.radius = input.isPointTarget
      ? POINT_FOCUS_RETICLE_RADIUS
      : clamp(input.focusTargetFootprintRadius, POINT_FOCUS_RETICLE_RADIUS, 2.2);
    return out;
  }

  if (input.activeGazeWorldTarget) {
    out.visible = true;
    out.groundX = input.activeGazeWorldTarget[0];
    out.groundZ = input.activeGazeWorldTarget[2];
    out.targetX = input.activeGazeWorldTarget[0];
    out.targetY = Math.max(0.05, input.activeGazeWorldTarget[1]);
    out.targetZ = input.activeGazeWorldTarget[2];
    out.radius = POINT_FOCUS_RETICLE_RADIUS;
    return out;
  }

  out.visible = false;
  return out;
}

/**
 * Fills a pre-allocated Float32Array with `(segmentCount + 1)` 3D points forming
 * a subtle sketchbook parabolic ink sightline arc from Mi's head gaze origin to
 * the exact 3D world focus coordinate (zero per-frame heap allocations).
 */
export function fillParabolicSightlinePoints(
  originX: number,
  originY: number,
  originZ: number,
  targetX: number,
  targetY: number,
  targetZ: number,
  outPositions: Float32Array,
  segmentCount: number,
): number {
  const segs = Math.max(1, segmentCount);
  const dx = targetX - originX;
  const dy = targetY - originY;
  const dz = targetZ - originZ;
  const dist = Math.hypot(dx, dy, dz);
  const archLift = clamp(dist * 0.08, 0.04, 0.36);

  for (let i = 0; i <= segs; i++) {
    const u = i / segs;
    const lift = 4 * u * (1 - u) * archLift;
    const idx = i * 3;
    outPositions[idx] = originX + dx * u;
    outPositions[idx + 1] = Math.max(0.02, originY + dy * u + lift);
    outPositions[idx + 2] = originZ + dz * u;
  }
  return segs + 1;
}

/**
 * Resolves lantern / fairy-light glow intensity factor [0..1] from the
 * `Draped String Fairy Lights` setting ('auto' | 'on' | 'off'), manual streetlamp boost,
 * and continuous circadian dusk/night glow.
 */
export function resolveLanternGlowFactor(
  stringLightsMode: 'auto' | 'on' | 'off',
  lanternBoosted: boolean,
  circadianAutoGlow: number,
): number {
  if (stringLightsMode === 'on') return 1.0;
  if (stringLightsMode === 'off') return 0.0;
  return lanternBoosted ? 1.0 : clamp(circadianAutoGlow, 0, 1);
}

/**
 * Resolves the active circadian sky hour, honoring manual sun-height altitude override
 * when set (0..1 -> 6:30..13:00), otherwise returning the continuous circadian hour.
 */
export function resolveEffectiveCircadianHour(
  circadianHour: number,
  sunHeight: number | null,
): number {
  if (sunHeight === null) return circadianHour;
  return 6.5 + clamp(sunHeight, 0, 1) * 6.5;
}

// ============================================================================
// Yumi-Inspired Eyes-First Saccades, Shy Gaze Aversion & Blink Coupling
// ============================================================================

export const EYE_SACCADE_STIFFNESS = 460;
export const EYE_SACCADE_DAMPING = 42;
export const HEAD_GAZE_STIFFNESS = 72;
export const HEAD_GAZE_DAMPING = 15.5;
export const TORSO_GAZE_STIFFNESS = 22;
export const TORSO_GAZE_DAMPING = 9.5;

export const SHY_STARE_MAX_DIST_M = 2.2;
export const SHY_AVERT_YAW_RAD = (18 * Math.PI) / 180; // ±18°
export const SHY_AVERT_PITCH_RAD = (12 * Math.PI) / 180; // 12° downward eye offset
export const SHY_AVERT_CHIN_DIP_RAD = (6 * Math.PI) / 180; // -6° chin dip (positive X pitch dips chin)
export const BLINK_GAZE_JUMP_THRESHOLD_RAD = (25 * Math.PI) / 180; // > 25° triggers natural blink

export interface EyesFirstGazeState {
  eyeYaw: number;
  eyeYawVel: number;
  eyePitch: number;
  eyePitchVel: number;
  headYaw: number;
  headYawVel: number;
  headPitch: number;
  headPitchVel: number;
  torsoYaw: number;
  torsoYawVel: number;
}

export interface EyesFirstGazeOutput {
  eyeYaw: number;
  eyePitch: number;
  headYaw: number;
  headPitch: number;
  torsoYaw: number;
  /** Normalized [-1..1] horizontal eye dart (includes eye-lead offset ahead of head turn). */
  eyeGazeX: number;
  /** Normalized [-1..1] vertical eye dart (positive = looking down on 2D face canvas). */
  eyeGazeY: number;
}

export function createEyesFirstGazeState(): EyesFirstGazeState {
  return {
    eyeYaw: 0,
    eyeYawVel: 0,
    eyePitch: 0,
    eyePitchVel: 0,
    headYaw: 0,
    headYawVel: 0,
    headPitch: 0,
    headPitchVel: 0,
    torsoYaw: 0,
    torsoYawVel: 0,
  };
}

function stepDampedAxis(
  pos: number,
  vel: number,
  target: number,
  stiffness: number,
  damping: number,
  dt: number,
): [number, number] {
  const safeDt = clamp(dt, 0, 0.08);
  if (safeDt <= 0) return [pos, vel];
  const substeps = safeDt > 0.025 ? 2 : 1;
  const h = safeDt / substeps;
  let p = pos;
  let v = vel;
  for (let i = 0; i < substeps; i++) {
    const accel = (target - p) * stiffness - v * damping;
    v += accel * h;
    p += v * h;
  }
  return [p, v];
}

/**
 * Decouples eye gaze spring speed from head/neck rotation and slow torso follow
 * so eyes lead head turns by ~120–180ms with zero per-frame allocations.
 */
export function stepEyesFirstGaze(
  state: EyesFirstGazeState,
  targetYawRad: number,
  targetPitchRad: number,
  dt: number,
  stiffnessScale = 1.0,
  dampingScale = 1.0,
  eyeYawBiasRad = 0,
  eyePitchBiasRad = 0,
  out: EyesFirstGazeOutput = {
    eyeYaw: 0,
    eyePitch: 0,
    headYaw: 0,
    headPitch: 0,
    torsoYaw: 0,
    eyeGazeX: 0,
    eyeGazeY: 0,
  },
): EyesFirstGazeOutput {
  const kScale = clamp(stiffnessScale, 0.55, 1.5);
  const dScale = clamp(dampingScale, 0.65, 1.5);

  const clampedTargetYaw = clamp(targetYawRad, -HEAD_YAW_CLAMP_RAD, HEAD_YAW_CLAMP_RAD);
  const clampedTargetPitch = clamp(targetPitchRad, HEAD_PITCH_MIN_RAD, 0.52);

  // 1. Fast eye spring (settles ~120–180ms ahead of head)
  const desiredEyeYaw = clamp(clampedTargetYaw + eyeYawBiasRad, -1.15, 1.15);
  const desiredEyePitch = clamp(clampedTargetPitch + eyePitchBiasRad, -0.58, 0.68);
  const [ey, eyv] = stepDampedAxis(
    state.eyeYaw,
    state.eyeYawVel,
    desiredEyeYaw,
    EYE_SACCADE_STIFFNESS,
    EYE_SACCADE_DAMPING,
    dt,
  );
  state.eyeYaw = ey;
  state.eyeYawVel = eyv;

  const [ep, epv] = stepDampedAxis(
    state.eyePitch,
    state.eyePitchVel,
    desiredEyePitch,
    EYE_SACCADE_STIFFNESS * 0.92,
    EYE_SACCADE_DAMPING * 0.96,
    dt,
  );
  state.eyePitch = ep;
  state.eyePitchVel = epv;

  // 2. Medium head/neck spring (trails eye saccade smoothly)
  const [hy, hyv] = stepDampedAxis(
    state.headYaw,
    state.headYawVel,
    clampedTargetYaw,
    HEAD_GAZE_STIFFNESS * kScale,
    HEAD_GAZE_DAMPING * dScale,
    dt,
  );
  state.headYaw = hy;
  state.headYawVel = hyv;

  const [hp, hpv] = stepDampedAxis(
    state.headPitch,
    state.headPitchVel,
    clampedTargetPitch,
    HEAD_GAZE_STIFFNESS * 0.95 * kScale,
    HEAD_GAZE_DAMPING * dScale,
    dt,
  );
  state.headPitch = hp;
  state.headPitchVel = hpv;

  // 3. Slow subtle torso yaw follow (~22% of head target)
  const [ty, tyv] = stepDampedAxis(
    state.torsoYaw,
    state.torsoYawVel,
    clampedTargetYaw * 0.22,
    TORSO_GAZE_STIFFNESS * kScale,
    TORSO_GAZE_DAMPING * dScale,
    dt,
  );
  state.torsoYaw = ty;
  state.torsoYawVel = tyv;

  // Eye lead offset (eye - head) visually drives pupils ahead of head turn
  const leadYaw = state.eyeYaw - state.headYaw;
  const leadPitch = state.eyePitch - state.headPitch;

  out.eyeYaw = state.eyeYaw;
  out.eyePitch = state.eyePitch;
  out.headYaw = state.headYaw;
  out.headPitch = state.headPitch;
  out.torsoYaw = state.torsoYaw;
  out.eyeGazeX = clamp(state.headYaw * 0.42 + leadYaw * 1.45, -1, 1);
  out.eyeGazeY = clamp(state.headPitch * 0.48 + leadPitch * 1.35, -0.88, 0.92);
  return out;
}

export type ShyGazePhase = 'watching' | 'avert' | 'peek_back';

export interface ShyGazeAversionState {
  phase: ShyGazePhase;
  stareDurationSec: number;
  phaseElapsedSec: number;
  triggerThresholdSec: number;
  avertDurationSec: number;
  peekBackDurationSec: number;
  avertSign: number;
}

export interface ShyGazeAversionInput {
  dt: number;
  userDistM: number;
  userInFront: boolean;
  isIdleStanding: boolean;
  isWalking: boolean;
  isHugging: boolean;
  shyness: number;
  isBlushing: boolean;
  hasActiveChatReaction: boolean;
  rng?: () => number;
}

export interface ShyGazeAversionOutput {
  phase: ShyGazePhase;
  eyeYawOffsetRad: number;
  eyePitchOffsetRad: number;
  chinDipPitchRad: number;
  shoulderTuck: number;
  requestShyMicroExpression: boolean;
}

function sampleRange(lo: number, hi: number, rng: () => number): number {
  return lo + clamp(rng(), 0, 1) * (hi - lo);
}

export function createShyGazeAversionState(seed = 0.35): ShyGazeAversionState {
  const s = clamp(seed, 0, 1);
  return {
    phase: 'watching',
    stareDurationSec: 0,
    phaseElapsedSec: 0,
    triggerThresholdSec: 2.4 + s * 1.4, // 2.4–3.8s
    avertDurationSec: 1.4 + s * 1.0, // 1.4–2.4s
    peekBackDurationSec: 0.7 + s * 0.5, // 0.7–1.2s
    avertSign: 1,
  };
}

/**
 * Shy Gaze Aversion state machine:
 * - Tracks `stareDurationSec` when user is within 2.2m and roughly in front while idle/standing.
 * - After 2.4–3.8s (shorter when shy/blushing), enters `avert` for 1.4–2.4s:
 *   offsets eyes ±18° yaw and 12° down, dips chin 6°, tucks shoulders subtly,
 *   and requests a soft shy micro-expression (never overriding active chat expressions).
 * - Transitions cleanly into `peek_back` (0.7–1.2s) where eyes flick back up to check the user,
 *   then resets with jittered timings.
 */
export function stepShyGazeAversion(
  state: ShyGazeAversionState,
  input: ShyGazeAversionInput,
  out: ShyGazeAversionOutput = {
    phase: 'watching',
    eyeYawOffsetRad: 0,
    eyePitchOffsetRad: 0,
    chinDipPitchRad: 0,
    shoulderTuck: 0,
    requestShyMicroExpression: false,
  },
): ShyGazeAversionOutput {
  const dt = clamp(input.dt, 0, 0.1);
  const rng = input.rng ?? Math.random;

  const eligible =
    input.isIdleStanding &&
    !input.isWalking &&
    !input.isHugging &&
    input.userInFront &&
    input.userDistM <= SHY_STARE_MAX_DIST_M;

  if (!eligible) {
    state.stareDurationSec = Math.max(0, state.stareDurationSec - dt * 1.8);
    if (state.phase !== 'watching') {
      state.phase = 'watching';
      state.phaseElapsedSec = 0;
    }
    out.phase = 'watching';
    out.eyeYawOffsetRad = 0;
    out.eyePitchOffsetRad = 0;
    out.chinDipPitchRad = 0;
    out.shoulderTuck = 0;
    out.requestShyMicroExpression = false;
    return out;
  }

  if (state.phase === 'watching') {
    state.stareDurationSec += dt;
    // Shyness or active blush shortens the sustained stare threshold cleanly inside [2.4, 3.8]s
    const shyFactor = input.isBlushing ? 1.0 : clamp(input.shyness, 0, 1);
    const effectiveThreshold = clamp(
      state.triggerThresholdSec - shyFactor * 0.75,
      2.4,
      3.8,
    );

    if (state.stareDurationSec >= effectiveThreshold) {
      state.phase = 'avert';
      state.phaseElapsedSec = 0;
      state.avertDurationSec = sampleRange(1.4, 2.4, rng);
      state.peekBackDurationSec = sampleRange(0.7, 1.2, rng);
    } else {
      out.phase = 'watching';
      out.eyeYawOffsetRad = 0;
      out.eyePitchOffsetRad = 0;
      out.chinDipPitchRad = 0;
      out.shoulderTuck = 0;
      out.requestShyMicroExpression = false;
      return out;
    }
  }

  if (state.phase === 'avert') {
    state.phaseElapsedSec += dt;
    if (state.phaseElapsedSec >= state.avertDurationSec) {
      state.phase = 'peek_back';
      state.phaseElapsedSec = 0;
    } else {
      const rampIn = clamp(state.phaseElapsedSec / 0.22, 0, 1);
      out.phase = 'avert';
      out.eyeYawOffsetRad = state.avertSign * SHY_AVERT_YAW_RAD * rampIn;
      // Positive pitch rotates face/eyes downward in Mi's +Z forward coordinate convention
      out.eyePitchOffsetRad = SHY_AVERT_PITCH_RAD * rampIn;
      out.chinDipPitchRad = SHY_AVERT_CHIN_DIP_RAD * rampIn;
      out.shoulderTuck = 0.85 * rampIn;
      out.requestShyMicroExpression = !input.hasActiveChatReaction;
      return out;
    }
  }

  // `peek_back`: eyes flick back up to check the user before resetting with jitter
  state.phaseElapsedSec += dt;
  if (state.phaseElapsedSec >= state.peekBackDurationSec) {
    state.phase = 'watching';
    state.phaseElapsedSec = 0;
    state.stareDurationSec = 0;
    state.avertSign = -state.avertSign;
    state.triggerThresholdSec = sampleRange(2.4, 3.8, rng);
    out.phase = 'watching';
    out.eyeYawOffsetRad = 0;
    out.eyePitchOffsetRad = 0;
    out.chinDipPitchRad = 0;
    out.shoulderTuck = 0;
    out.requestShyMicroExpression = false;
    return out;
  }

  const settle = 1 - clamp(state.phaseElapsedSec / state.peekBackDurationSec, 0, 1);
  out.phase = 'peek_back';
  out.eyeYawOffsetRad = 0; // eyes already flicked back to user!
  out.eyePitchOffsetRad = 0;
  out.chinDipPitchRad = SHY_AVERT_CHIN_DIP_RAD * 0.35 * settle;
  out.shoulderTuck = 0.4 * settle;
  out.requestShyMicroExpression = !input.hasActiveChatReaction;
  return out;
}

export type BlinkPhase = 'open' | 'closing' | 'double_gap' | 'double_closing';

export interface BlinkCadenceState {
  phase: BlinkPhase;
  nextBlinkInSec: number;
  phaseElapsedSec: number;
  activeBlinkDurationSec: number;
  pendingDoubleBlink: boolean;
  lastTargetYaw: number;
  lastTargetPitch: number;
  hasPrevTarget: boolean;
  gazeBlinkCooldownSec: number;
}

export interface BlinkCadenceInput {
  dt: number;
  targetYawRad: number;
  targetPitchRad: number;
  isSleepyOrLonelyOrTwilight: boolean;
  isCuriousOrStartled: boolean;
  isNapping: boolean;
  blinkRateScale?: number;
  /** Optional distance from user/camera in meters (softly calms blink rate up close). */
  userDistM?: number;
  rng?: () => number;
}

export interface BlinkCadenceOutput {
  blinkAmount: number;
  phase: BlinkPhase;
  triggeredByGazeShift: boolean;
  isDoubleBlink: boolean;
  blinkDurationSec: number;
}

export const BASE_BLINK_DURATION_SEC = 0.115;
export const SLEEPY_BLINK_DURATION_MULT = 1.4;

export function createBlinkCadenceState(initialIntervalSec = 3.2): BlinkCadenceState {
  return {
    phase: 'open',
    nextBlinkInSec: clamp(initialIntervalSec, 2.4, 5.8),
    phaseElapsedSec: 0,
    activeBlinkDurationSec: BASE_BLINK_DURATION_SEC,
    pendingDoubleBlink: false,
    lastTargetYaw: 0,
    lastTargetPitch: 0,
    hasPrevTarget: false,
    gazeBlinkCooldownSec: 0,
  };
}

function evalWeightedBlinkEnvelope(p: number): number {
  const u = clamp(p, 0, 1);
  // Crisp 28% eyelid close -> calm 24% closed hold -> softer 48% relaxed open
  if (u < 0.28) {
    const t = u / 0.28;
    return 0.5 - 0.5 * Math.cos(t * Math.PI);
  }
  if (u < 0.52) {
    return 1.0;
  }
  const t = (u - 0.52) / 0.48;
  return 0.5 + 0.5 * Math.cos(t * Math.PI);
}

/**
 * Blink Coupling & Irregular Blink Cadence:
 * - Triggers a natural blink whenever the gaze target jumps by > 25°.
 * - Uses jittered 2.4–5.8s intervals (never fixed-interval).
 * - ~15% double-blink chance at rest, boosted to ~32% when curious/startled.
 * - 1.4x slower blink duration when sleepy, lonely, or twilight.
 * - Softly calms blink rate when user/camera leans close (< 2.4m).
 */
export function stepBlinkCadence(
  state: BlinkCadenceState,
  input: BlinkCadenceInput,
  out: BlinkCadenceOutput = {
    blinkAmount: 0,
    phase: 'open',
    triggeredByGazeShift: false,
    isDoubleBlink: false,
    blinkDurationSec: BASE_BLINK_DURATION_SEC,
  },
): BlinkCadenceOutput {
  const dt = clamp(input.dt, 0, 0.1);
  const rng = input.rng ?? Math.random;
  out.triggeredByGazeShift = false;

  if (input.isNapping) {
    out.blinkAmount = 1;
    out.phase = 'closing';
    out.isDoubleBlink = false;
    out.blinkDurationSec = BASE_BLINK_DURATION_SEC * SLEEPY_BLINK_DURATION_MULT;
    return out;
  }

  state.gazeBlinkCooldownSec = Math.max(0, state.gazeBlinkCooldownSec - dt);

  let gazeJumpRad = 0;
  if (state.hasPrevTarget) {
    gazeJumpRad = Math.hypot(
      input.targetYawRad - state.lastTargetYaw,
      input.targetPitchRad - state.lastTargetPitch,
    );
  }
  state.lastTargetYaw = input.targetYawRad;
  state.lastTargetPitch = input.targetPitchRad;
  state.hasPrevTarget = true;

  const durationScale = input.isSleepyOrLonelyOrTwilight ? SLEEPY_BLINK_DURATION_MULT : 1.0;
  const doubleBlinkChance = input.isCuriousOrStartled ? 0.32 : 0.15;
  const closeCalmScale =
    input.userDistM !== undefined &&
    Number.isFinite(input.userDistM) &&
    input.userDistM < 2.4 &&
    !input.isCuriousOrStartled
      ? 0.86
      : 1.0;

  const startBlink = (fromGazeShift: boolean) => {
    state.phase = 'closing';
    state.phaseElapsedSec = 0;
    state.pendingDoubleBlink = !input.isSleepyOrLonelyOrTwilight && rng() < doubleBlinkChance;
    state.activeBlinkDurationSec =
      (state.pendingDoubleBlink ? 0.095 : BASE_BLINK_DURATION_SEC) * durationScale;
    state.nextBlinkInSec = sampleRange(2.4, 5.8, rng);
    if (fromGazeShift) {
      state.gazeBlinkCooldownSec = 0.35;
      out.triggeredByGazeShift = true;
    }
  };

  // Trigger natural saccade-coupled blink on gaze target jump > 25°
  if (
    state.phase === 'open' &&
    state.gazeBlinkCooldownSec <= 0 &&
    gazeJumpRad > BLINK_GAZE_JUMP_THRESHOLD_RAD
  ) {
    startBlink(true);
  } else if (state.phase === 'open') {
    const rate = clamp((input.blinkRateScale ?? 1.0) * closeCalmScale, 0.4, 1.9);
    state.nextBlinkInSec -= dt * rate;
    if (state.nextBlinkInSec <= 0) {
      startBlink(false);
    } else {
      out.blinkAmount = 0;
      out.phase = 'open';
      out.isDoubleBlink = false;
      out.blinkDurationSec = BASE_BLINK_DURATION_SEC * durationScale;
      return out;
    }
  }

  // Advance active blink envelope (weighted 3-phase close -> hold -> relaxed open)
  if (state.phase === 'closing') {
    state.phaseElapsedSec += dt;
    const p = clamp(state.phaseElapsedSec / Math.max(0.04, state.activeBlinkDurationSec), 0, 1);
    out.blinkAmount = p >= 1 ? 0 : evalWeightedBlinkEnvelope(p);
    out.phase = 'closing';
    out.isDoubleBlink = state.pendingDoubleBlink;
    out.blinkDurationSec = state.activeBlinkDurationSec;
    if (p >= 1) {
      out.blinkAmount = 0;
      if (state.pendingDoubleBlink) {
        state.phase = 'double_gap';
        state.phaseElapsedSec = 0;
      } else {
        state.phase = 'open';
        state.phaseElapsedSec = 0;
      }
    }
    return out;
  }

  if (state.phase === 'double_gap') {
    state.phaseElapsedSec += dt;
    out.blinkAmount = 0;
    out.phase = 'double_gap';
    out.isDoubleBlink = true;
    out.blinkDurationSec = state.activeBlinkDurationSec;
    if (state.phaseElapsedSec >= 0.075) {
      state.phase = 'double_closing';
      state.phaseElapsedSec = 0;
      state.activeBlinkDurationSec = 0.095 * durationScale;
    }
    return out;
  }

  // double_closing
  state.phaseElapsedSec += dt;
  const p = clamp(state.phaseElapsedSec / Math.max(0.04, state.activeBlinkDurationSec), 0, 1);
  out.blinkAmount = p >= 1 ? 0 : evalWeightedBlinkEnvelope(p);
  out.phase = 'double_closing';
  out.isDoubleBlink = true;
  out.blinkDurationSec = state.activeBlinkDurationSec;
  if (p >= 1) {
    out.blinkAmount = 0;
    state.phase = 'open';
    state.phaseElapsedSec = 0;
    state.pendingDoubleBlink = false;
  }
  return out;
}

// ============================================================================
// Gaze Continuity: Post-Focus Linger & Deliberate Camera-Orbit Notice
// ============================================================================

export const GAZE_LINGER_HOLD_SEC = 1.15;
export const CAMERA_ORBIT_NOTICE_THRESHOLD_RAD = 0.30; // ~17 deg deliberate orbit
export const CAMERA_ORBIT_NOTICE_HOLD_SEC = 2.35;

export interface GazeContinuityState {
  hasPrevCameraAz: boolean;
  prevCameraAz: number;
  accumulatedOrbitRad: number;
  cameraNoticeRemainingSec: number;
  hasLingerTarget: boolean;
  lingerBuf: [number, number, number];
  lingerTilt: number;
  lingerRemainingSec: number;
}

export interface GazeContinuityInput {
  dt: number;
  cameraAzimuthRad: number;
  cameraPos: readonly [number, number, number];
  canNoticeCameraOrbit: boolean;
  explicitTarget: readonly [number, number, number] | null;
  explicitTilt: number;
  shouldLingerOnRelease: boolean;
}

export interface GazeContinuityOutput {
  target: [number, number, number] | null;
  tilt: number;
  isLingering: boolean;
  isNoticingCamera: boolean;
}

export function createGazeContinuityState(): GazeContinuityState {
  return {
    hasPrevCameraAz: false,
    prevCameraAz: 0,
    accumulatedOrbitRad: 0,
    cameraNoticeRemainingSec: 0,
    hasLingerTarget: false,
    lingerBuf: [0, 0, 0],
    lingerTilt: 0,
    lingerRemainingSec: 0,
  };
}

/**
 * Gives Yumi natural gaze continuity with zero per-frame heap allocations:
 * - When an explicit look target (tapped object, mail card, etc.) ends, lingers calmly
 *   on that spot for ~1.15s instead of jerking abruptly back to forward center.
 * - When the user deliberately drags/orbits the camera around her (>17 deg) while she is
 *   idle and calm, she glances gently toward the camera for ~2.35s so she feels present.
 */
export function stepGazeContinuity(
  state: GazeContinuityState,
  input: GazeContinuityInput,
  out: GazeContinuityOutput = {
    target: null,
    tilt: 0,
    isLingering: false,
    isNoticingCamera: false,
  },
): GazeContinuityOutput {
  const dt = clamp(input.dt, 0, 0.1);

  // 1. Track deliberate user camera orbit delta (shortest angular arc)
  if (!state.hasPrevCameraAz) {
    state.prevCameraAz = input.cameraAzimuthRad;
    state.hasPrevCameraAz = true;
  } else {
    let dAz = input.cameraAzimuthRad - state.prevCameraAz;
    while (dAz > Math.PI) dAz -= Math.PI * 2;
    while (dAz < -Math.PI) dAz += Math.PI * 2;
    state.prevCameraAz = input.cameraAzimuthRad;

    state.accumulatedOrbitRad = Math.max(0, state.accumulatedOrbitRad * Math.exp(-dt * 2.4) + Math.abs(dAz));
    if (
      input.canNoticeCameraOrbit &&
      !input.explicitTarget &&
      state.accumulatedOrbitRad >= CAMERA_ORBIT_NOTICE_THRESHOLD_RAD
    ) {
      state.cameraNoticeRemainingSec = CAMERA_ORBIT_NOTICE_HOLD_SEC;
      state.accumulatedOrbitRad = 0;
    }
  }

  // 2. Explicit target takes top priority and refreshes linger memory
  if (input.explicitTarget) {
    state.cameraNoticeRemainingSec = 0;
    if (input.shouldLingerOnRelease) {
      state.lingerBuf[0] = input.explicitTarget[0];
      state.lingerBuf[1] = input.explicitTarget[1];
      state.lingerBuf[2] = input.explicitTarget[2];
      state.lingerTilt = input.explicitTilt;
      state.hasLingerTarget = true;
      state.lingerRemainingSec = GAZE_LINGER_HOLD_SEC;
    } else {
      state.hasLingerTarget = false;
      state.lingerRemainingSec = 0;
    }
    // Copy into lingerBuf or return input directly? Return lingerBuf when populated to guarantee tuple safety.
    state.lingerBuf[0] = input.explicitTarget[0];
    state.lingerBuf[1] = input.explicitTarget[1];
    state.lingerBuf[2] = input.explicitTarget[2];
    out.target = state.lingerBuf;
    out.tilt = input.explicitTilt;
    out.isLingering = false;
    out.isNoticingCamera = false;
    return out;
  }

  // 3. Post-release linger hold (smoothly lingers for 1.15s instead of instant snap)
  if (state.hasLingerTarget && state.lingerRemainingSec > 0) {
    state.lingerRemainingSec = Math.max(0, state.lingerRemainingSec - dt);
    if (state.lingerRemainingSec > 0) {
      const fade = clamp(state.lingerRemainingSec / GAZE_LINGER_HOLD_SEC, 0, 1);
      out.target = state.lingerBuf;
      out.tilt = state.lingerTilt * fade;
      out.isLingering = true;
      out.isNoticingCamera = false;
      return out;
    }
    state.hasLingerTarget = false;
  }

  // 4. Gentle camera-orbit notice when idle & calm
  if (state.cameraNoticeRemainingSec > 0 && input.canNoticeCameraOrbit) {
    state.cameraNoticeRemainingSec = Math.max(0, state.cameraNoticeRemainingSec - dt);
    if (state.cameraNoticeRemainingSec > 0) {
      state.lingerBuf[0] = input.cameraPos[0];
      state.lingerBuf[1] = Math.max(0.82, input.cameraPos[1]);
      state.lingerBuf[2] = input.cameraPos[2];
      out.target = state.lingerBuf;
      out.tilt = 0.045;
      out.isLingering = false;
      out.isNoticingCamera = true;
      return out;
    }
  } else if (!input.canNoticeCameraOrbit) {
    state.cameraNoticeRemainingSec = 0;
  }

  out.target = null;
  out.tilt = 0;
  out.isLingering = false;
  out.isNoticingCamera = false;
  return out;
}


