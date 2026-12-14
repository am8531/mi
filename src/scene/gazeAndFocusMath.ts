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

