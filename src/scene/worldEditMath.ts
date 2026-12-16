export const GRID_SNAP_STEP = 0.25;
export const TAP_DRAG_THRESHOLD_PX = 8;
export const WORLD_EDIT_MAX_UNDO = 25;

export const PROP_Y_MIN = -0.25;
export const PROP_Y_MAX = 2.0;
export const PROP_SCALE_MIN = 0.35;
export const PROP_SCALE_MAX = 2.25;

export interface EditableTransform {
  x: number;
  y: number;
  z: number;
  rotY: number; // radians
  scale: number;
  hidden: boolean;
  locked: boolean;
}

export function snapValueToGrid(val: number, enabled: boolean, step = GRID_SNAP_STEP): number {
  if (!enabled || !Number.isFinite(step) || step <= 0) return val;
  return Math.round(val / step) * step;
}

export function normalizeAngleRad(rad: number): number {
  if (!Number.isFinite(rad)) return 0;
  let a = rad % (Math.PI * 2);
  if (a < 0) a += Math.PI * 2;
  return a;
}

export function radToDegNormalized(rad: number): number {
  const deg = (normalizeAngleRad(rad) * 180) / Math.PI;
  return Math.round(deg) % 360;
}

export function degToRadNormalized(deg: number): number {
  if (!Number.isFinite(deg)) return 0;
  const wrapped = ((deg % 360) + 360) % 360;
  return (wrapped * Math.PI) / 180;
}

export function clampCoordToClearing(
  x: number,
  z: number,
  clearingRadius: number,
): { x: number; z: number } {
  const safeR = Math.max(2.8, Number.isFinite(clearingRadius) ? clearingRadius : 13.0);
  const maxR = Math.max(2.0, safeR - 0.8);
  const sx = Number.isFinite(x) ? x : 0;
  const sz = Number.isFinite(z) ? z : 0;
  const dist = Math.hypot(sx, sz);
  if (dist <= maxR || dist === 0) {
    return { x: Number(sx.toFixed(3)), z: Number(sz.toFixed(3)) };
  }
  const factor = maxR / dist;
  return {
    x: Number((sx * factor).toFixed(3)),
    z: Number((sz * factor).toFixed(3)),
  };
}

export function clampEditableTransform(
  t: EditableTransform,
  clearingRadius: number,
): EditableTransform {
  const xz = clampCoordToClearing(t.x, t.z, clearingRadius);
  const y = Math.max(PROP_Y_MIN, Math.min(PROP_Y_MAX, Number.isFinite(t.y) ? t.y : 0));
  const scale = Math.max(
    PROP_SCALE_MIN,
    Math.min(PROP_SCALE_MAX, Number.isFinite(t.scale) ? t.scale : 1),
  );
  return {
    x: xz.x,
    y: Number(y.toFixed(3)),
    z: xz.z,
    rotY: normalizeAngleRad(t.rotY),
    scale: Number(scale.toFixed(3)),
    hidden: Boolean(t.hidden),
    locked: Boolean(t.locked),
  };
}

/**
 * Returns true if pointer movement is strictly below the tap threshold (`< 8px`),
 * preventing orbit swipes from accidentally selecting or moving props.
 */
export function shouldTreatPointerAsTap(
  dxPx: number,
  dyPx: number,
  thresholdPx = TAP_DRAG_THRESHOLD_PX,
): boolean {
  return Math.hypot(dxPx, dyPx) < thresholdPx;
}

/**
 * Computes a clean ground spawn coordinate directly in front of the active camera.
 */
export function computeSpawnInFrontOfCamera(
  camPos: readonly [number, number, number],
  camForward: readonly [number, number, number],
  clearingRadius: number,
  distance = 3.2,
  gridSnap = false,
): [number, number, number] {
  const fx = camForward[0];
  const fz = camForward[2];
  const fLen = Math.hypot(fx, fz);
  const dirX = fLen > 0.001 ? fx / fLen : 0;
  const dirZ = fLen > 0.001 ? fz / fLen : -1;

  const rawX = camPos[0] + dirX * distance;
  const rawZ = camPos[2] + dirZ * distance;
  const snappedX = snapValueToGrid(rawX, gridSnap);
  const snappedZ = snapValueToGrid(rawZ, gridSnap);
  const clamped = clampCoordToClearing(snappedX, snappedZ, clearingRadius);
  return [clamped.x, 0, clamped.z];
}

export function computeDuplicateOffset(
  x: number,
  z: number,
  clearingRadius: number,
  gridSnap = false,
): { x: number; z: number } {
  const rawX = snapValueToGrid(x + 0.75, gridSnap);
  const rawZ = snapValueToGrid(z + 0.45, gridSnap);
  return clampCoordToClearing(rawX, rawZ, clearingRadius);
}

/**
 * Pure bounded undo stack helper (keeps at least 20-25 snapshots).
 */
export function pushUndoHistory<T>(stack: readonly T[], entry: T, maxSize = WORLD_EDIT_MAX_UNDO): T[] {
  const next = [...stack, entry];
  if (next.length > maxSize) {
    return next.slice(next.length - maxSize);
  }
  return next;
}
