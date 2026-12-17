/**
 * Pure, zero-allocation math and shared mutable input state for
 * camera-relative digital joystick navigation and two-finger touch panning.
 *
 * Kept strictly React-free so pointer events and useFrame() run at locked
 * 60 FPS on Android WebView with zero React re-renders or GC allocations.
 */

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

export interface Point2D {
  x: number;
  y: number;
}

export interface CameraJoystickMutableState {
  /** Normalized horizontal deflection: -1 (left) to +1 (right). */
  x: number;
  /** Normalized forward/back deflection: -1 (backward/down) to +1 (forward/up). */
  y: number;
  /** True while the user is actively holding/dragging the joystick nub. */
  active: boolean;
  /** True while a 2+ finger pan/pinch gesture is active on the 3D canvas. */
  multiTouchPanning: boolean;
  /** Timestamp (performance.now()) until which 1-finger orbit/tap is suppressed after 2->1 lift. */
  multiTouchGraceUntil: number;
}

/** Anti-spin grace window (ms) after lifting from 2 fingers down to 1 finger. */
export const TWO_FINGER_LIFT_GRACE_MS = 140;

/** Cumulative pinch distance delta (px) before pinch-to-zoom engages during a 2-finger gesture. */
export const TWO_FINGER_PINCH_UNLOCK_PX = 12;

/**
 * Shared mutable navigation state updated directly by DOM pointer handlers
 * and consumed inside CameraRig's useFrame() without React setState.
 */
export const cameraJoystickState: CameraJoystickMutableState = {
  x: 0,
  y: 0,
  active: false,
  multiTouchPanning: false,
  multiTouchGraceUntil: 0,
};

/**
 * Returns true if a two-finger pan/pinch is currently active OR within the
 * post-lift anti-spin grace window.
 */
export function isMultiTouchNavigationActive(nowPerf: number = performance.now()): boolean {
  return cameraJoystickState.multiTouchPanning || nowPerf < cameraJoystickState.multiTouchGraceUntil;
}

/** Resets joystick vector to neutral (0, 0). */
export function resetCameraJoystick(): void {
  cameraJoystickState.x = 0;
  cameraJoystickState.y = 0;
  cameraJoystickState.active = false;
}

export interface JoystickVectorResult {
  /** Normalized right axis (-1..+1), deadzone-adjusted. */
  x: number;
  /** Normalized forward axis (-1..+1), deadzone-adjusted (screen up = +1). */
  y: number;
  /** Clamped thumb visual X offset in pixels. */
  clampedDx: number;
  /** Clamped thumb visual Y offset in pixels. */
  clampedDy: number;
  /** Effective radial magnitude after deadzone (0..1). */
  magnitude: number;
}

/**
 * Computes normalized camera-relative joystick deflection and clamped pixel
 * nub offset from a raw pointer offset (dx, dy) relative to the joystick center.
 */
export function computeJoystickVector(
  dx: number,
  dy: number,
  maxRadius: number,
  deadzoneRatio: number = 0.1,
): JoystickVectorResult {
  const safeMax = Math.max(1, maxRadius);
  const safeDeadzone = Math.max(0, Math.min(0.85, deadzoneRatio));
  const dist = Math.hypot(dx, dy);
  const clampedDist = Math.min(dist, safeMax);
  const clampScale = dist > 1e-6 ? clampedDist / dist : 0;
  const clampedDx = dx * clampScale;
  const clampedDy = dy * clampScale;

  const normMag = clampedDist / safeMax;
  if (normMag <= safeDeadzone || dist <= 1e-6) {
    return { x: 0, y: 0, clampedDx, clampedDy, magnitude: 0 };
  }

  const rescaled = Math.min(1, (normMag - safeDeadzone) / Math.max(1e-6, 1 - safeDeadzone));
  const invDist = 1 / dist;
  return {
    x: dx * invDist * rescaled,
    y: -dy * invDist * rescaled,
    clampedDx,
    clampedDy,
    magnitude: rescaled,
  };
}

/**
 * Projects camera forward direction onto the XZ ground plane and computes an
 * orthonormal horizontal basis (outForward, outRight) with zero allocations.
 *
 * Right vector is forward × (0, 1, 0) = (-fwdZ, 0, fwdX).
 */
export function computeCameraXZBasis(
  camDirX: number,
  camDirZ: number,
  outForward: Vec3Like,
  outRight: Vec3Like,
): void {
  const len = Math.hypot(camDirX, camDirZ);
  if (len < 1e-5) {
    outForward.x = 0;
    outForward.y = 0;
    outForward.z = -1;
  } else {
    const inv = 1 / len;
    outForward.x = camDirX * inv;
    outForward.y = 0;
    outForward.z = camDirZ * inv;
  }
  outRight.x = -outForward.z;
  outRight.y = 0;
  outRight.z = outForward.x;
}

/**
 * Translates camera target and camera position together across the XZ ground
 * plane along the camera-relative basis, clamped radially to `maxRadius` so
 * the camera-to-target offset and viewing angle never drift at boundaries.
 *
 * Returns true if a non-zero translation was applied.
 */
export function applyCameraGroundTranslation(
  camPos: Vec3Like,
  targetPos: Vec3Like,
  moveRight: number,
  moveForward: number,
  basisForward: Readonly<Vec3Like>,
  basisRight: Readonly<Vec3Like>,
  maxRadius: number,
): boolean {
  const desiredX = targetPos.x + basisRight.x * moveRight + basisForward.x * moveForward;
  const desiredZ = targetPos.z + basisRight.z * moveRight + basisForward.z * moveForward;

  const safeMax = Math.max(0.5, maxRadius);
  let clampedX = desiredX;
  let clampedZ = desiredZ;
  const dist = Math.hypot(clampedX, clampedZ);
  if (dist > safeMax) {
    const scale = safeMax / dist;
    clampedX *= scale;
    clampedZ *= scale;
  }

  const actualDx = clampedX - targetPos.x;
  const actualDz = clampedZ - targetPos.z;
  targetPos.x = clampedX;
  targetPos.z = clampedZ;
  camPos.x += actualDx;
  camPos.z += actualDz;

  return Math.hypot(actualDx, actualDz) > 1e-6;
}

/** Elevation bounds (meters) for the 3D free-roam camera target. */
export const FREE_TARGET_MIN_Y = 0.25;
export const FREE_TARGET_MAX_Y = 14.0;
/** Minimum world Y clearance (meters) for the camera itself during free-roam panning. */
export const FREE_CAMERA_MIN_GROUND_Y = 0.3;

/**
 * Translates camera and 3D target together in true camera screen space along
 * `_camRight` and `_camUp` (both 90° perpendicular to the view ray, so distance
 * to the scene never changes during a two-finger swipe).
 *
 * Clamps `(target.x, target.z)` radially inside `maxRadius`, clamps `target.y`
 * cleanly within `[minTargetY, maxTargetY]`, and keeps `camPos.y >= minCamY`.
 */
export function applyCameraScreenSpacePan(
  camPos: Vec3Like,
  targetPos: Vec3Like,
  panRight: number,
  panUp: number,
  camRightAxis: Readonly<Vec3Like>,
  camUpAxis: Readonly<Vec3Like>,
  maxRadius: number,
  minTargetY: number = FREE_TARGET_MIN_Y,
  maxTargetY: number = FREE_TARGET_MAX_Y,
  minCamY: number = FREE_CAMERA_MIN_GROUND_Y,
): boolean {
  // Clamp vertical pan component along camUpAxis before combining so ceiling/floor
  // limits stop cleanly without leaking horizontal forward/back drift.
  let effPanUp = panUp;
  const upY = camUpAxis.y;
  if (Math.abs(upY) > 1e-4 && Math.abs(effPanUp) > 1e-7) {
    const rawUpDy = upY * effPanUp;
    let allowedDy = rawUpDy;
    const nextTargetY = targetPos.y + allowedDy;
    if (nextTargetY < minTargetY) {
      allowedDy = minTargetY - targetPos.y;
    } else if (nextTargetY > maxTargetY) {
      allowedDy = maxTargetY - targetPos.y;
    }
    if (camPos.y + allowedDy < minCamY) {
      allowedDy = Math.max(allowedDy, minCamY - camPos.y);
    }
    effPanUp = allowedDy / upY;
  }

  const rawDx = camRightAxis.x * panRight + camUpAxis.x * effPanUp;
  const rawDy = camRightAxis.y * panRight + camUpAxis.y * effPanUp;
  const rawDz = camRightAxis.z * panRight + camUpAxis.z * effPanUp;

  const safeMaxRadius = Math.max(0.5, maxRadius);
  let clampedX = targetPos.x + rawDx;
  let clampedZ = targetPos.z + rawDz;
  const radialDist = Math.hypot(clampedX, clampedZ);
  if (radialDist > safeMaxRadius) {
    const scale = safeMaxRadius / radialDist;
    clampedX *= scale;
    clampedZ *= scale;
  }

  const clampedY = Math.max(minTargetY, Math.min(maxTargetY, targetPos.y + rawDy));

  const actualDx = clampedX - targetPos.x;
  let actualDy = clampedY - targetPos.y;
  const actualDz = clampedZ - targetPos.z;

  if (camPos.y + actualDy < minCamY) {
    actualDy = Math.max(actualDy, minCamY - camPos.y);
  }

  targetPos.x = clampedX;
  targetPos.y = Math.max(minTargetY, Math.min(maxTargetY, targetPos.y + actualDy));
  targetPos.z = clampedZ;

  camPos.x += actualDx;
  camPos.y = Math.max(minCamY, camPos.y + actualDy);
  camPos.z += actualDz;

  return Math.hypot(actualDx, actualDy, actualDz) > 1e-6;
}

export interface TwoFingerGestureOptions {
  zoomDist: number;
  viewportHeight: number;
  panSensitivity: number;
  invertPan: boolean;
  /** True once cumulative finger spread delta exceeded the pinch unlock threshold. */
  pinchUnlocked: boolean;
  /** Small per-frame deadzone (px) when pinch is not yet unlocked. */
  pinchDeadzonePx?: number;
}

export interface TwoFingerGestureDelta {
  /** World-space translation along camera local screen-right axis `_camRight` (meters). */
  panRight: number;
  /** World-space translation along camera local screen-up axis `_camUp` (meters). */
  panUp: number;
  /** Multiplicative scale for camera-to-target distance (>1 zooms out, <1 zooms in, 1 = no zoom). */
  zoomScale: number;
  /** Screen midpoint pixel delta magnitude. */
  midDeltaPx: number;
  /** Finger distance delta in pixels (positive = fingers spread apart = zoom in). */
  pinchDeltaPx: number;
}

/**
 * Computes simultaneous two-finger orthogonal screen-space pan and pinch-to-zoom
 * deltas from previous and current two-finger screen coordinates.
 *
 * Natural drag-the-world feel (`invertPan = false`):
 *  - Dragging fingers right (`dMidX > 0`) moves camera left (`-_camRight`).
 *  - Dragging fingers down (`dMidY > 0`) raises camera (`+_camUp`), pulling the sky down into view.
 *  - Dragging fingers up (`dMidY < 0`) lowers camera (`-_camUp`), pulling the ground up into view.
 *  - Pinch-to-zoom (`zoomScale`) depends strictly on finger-to-finger separation, never `dMidY`.
 */
export function computeTwoFingerPanAndPinch(
  prevA: Readonly<Point2D>,
  prevB: Readonly<Point2D>,
  currA: Readonly<Point2D>,
  currB: Readonly<Point2D>,
  opts: TwoFingerGestureOptions,
): TwoFingerGestureDelta {
  const prevMidX = (prevA.x + prevB.x) * 0.5;
  const prevMidY = (prevA.y + prevB.y) * 0.5;
  const currMidX = (currA.x + currB.x) * 0.5;
  const currMidY = (currA.y + currB.y) * 0.5;

  const dMidX = currMidX - prevMidX;
  const dMidY = currMidY - prevMidY;
  const midDeltaPx = Math.hypot(dMidX, dMidY);

  const safeHeight = Math.max(240, opts.viewportHeight);
  const safeZoom = Math.max(1.8, opts.zoomDist);
  const sens = Math.max(0.2, Math.min(3.5, opts.panSensitivity));
  const worldPerPx = ((0.95 * safeZoom) / safeHeight) * sens;
  const invertSign = opts.invertPan ? -1 : 1;

  const panRight = -dMidX * worldPerPx * invertSign;
  const panUp = dMidY * worldPerPx * invertSign;

  const prevDist = Math.hypot(prevB.x - prevA.x, prevB.y - prevA.y);
  const currDist = Math.hypot(currB.x - currA.x, currB.y - currA.y);
  const pinchDeltaPx = currDist - prevDist;
  const deadzone = opts.pinchDeadzonePx ?? 2.5;

  let zoomScale = 1;
  if (
    prevDist > 12 &&
    currDist > 12 &&
    (opts.pinchUnlocked || Math.abs(pinchDeltaPx) > deadzone)
  ) {
    // Fingers moving apart (currDist > prevDist) zooms in (zoomScale < 1).
    const rawScale = prevDist / currDist;
    zoomScale = Math.max(0.84, Math.min(1.18, rawScale));
  }

  return {
    panRight,
    panUp,
    zoomScale,
    midDeltaPx,
    pinchDeltaPx,
  };
}
