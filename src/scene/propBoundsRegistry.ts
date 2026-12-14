import * as THREE from 'three';

/**
 * Zero-allocation 3D Prop Bounding-Box Center Registry.
 * Caches true `THREE.Box3().setFromObject(mesh).getCenter(...)` and base footprint
 * radii for every permanent landmark and dynamic prop so both the camera focus rig,
 * hand-drawn ground ink ring, and Mi's gaze controller lock dead-center onto the actual 3D mesh.
 */

export interface CachedPropBounds {
  id: string;
  center: [number, number, number];
  groundCenter: [number, number, number];
  footprintRadius: number;
  lookHeight: number;
}

const _scratchBox = new THREE.Box3();
const _scratchCenter = new THREE.Vector3();
const _scratchSize = new THREE.Vector3();

const boundsMap = new Map<string, CachedPropBounds>();

/**
 * Measures an Object3D's world-space bounding box once (on mount or when moved)
 * and caches its exact 3D center and ground footprint radius.
 */
export function registerPropObjectBounds(
  id: string,
  obj: THREE.Object3D | null,
  opts?: { minRadius?: number; maxRadius?: number; yBias?: number },
): CachedPropBounds | null {
  if (!obj) {
    boundsMap.delete(id);
    return null;
  }
  obj.updateWorldMatrix(true, true);
  _scratchBox.setFromObject(obj);
  if (_scratchBox.isEmpty()) return null;

  _scratchBox.getCenter(_scratchCenter);
  _scratchBox.getSize(_scratchSize);

  const rawRadius = Math.max(_scratchSize.x, _scratchSize.z) * 0.54;
  const footprintRadius = Math.max(
    opts?.minRadius ?? 0.36,
    Math.min(opts?.maxRadius ?? 1.45, rawRadius),
  );
  const centerY = Math.max(0.16, _scratchCenter.y + (opts?.yBias ?? 0));

  const existing = boundsMap.get(id);
  if (existing) {
    existing.center[0] = _scratchCenter.x;
    existing.center[1] = centerY;
    existing.center[2] = _scratchCenter.z;
    existing.groundCenter[0] = _scratchCenter.x;
    existing.groundCenter[1] = 0;
    existing.groundCenter[2] = _scratchCenter.z;
    existing.footprintRadius = footprintRadius;
    existing.lookHeight = centerY;
    return existing;
  }

  const entry: CachedPropBounds = {
    id,
    center: [_scratchCenter.x, centerY, _scratchCenter.z],
    groundCenter: [_scratchCenter.x, 0, _scratchCenter.z],
    footprintRadius,
    lookHeight: centerY,
  };
  boundsMap.set(id, entry);
  return entry;
}

export function unregisterPropObjectBounds(id: string): void {
  boundsMap.delete(id);
}

export function getCachedPropBounds(id: string): CachedPropBounds | null {
  return boundsMap.get(id) ?? null;
}
