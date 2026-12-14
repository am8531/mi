import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BODY_FOLLOW_YAW_THRESHOLD_RAD,
  HEAD_PITCH_MAX_RAD,
  HEAD_PITCH_MIN_RAD,
  HEAD_YAW_CLAMP_RAD,
  computeInkStrokeCentroidNormalized,
  computeLocalHeadLookAngles,
  computeRasterInkCentroidNormalized,
  hasActiveCanvasInk,
  mapEaselCanvasNormalizedToWorld,
  mapFloorCanvasNormalizedToWorld,
} from './gazeAndFocusMath.ts';

test('computeLocalHeadLookAngles aligns +Z forward dead-center with zero offset and triggers body follow-through past 0.42 rad', () => {
  const out = {
    rawYaw: 0,
    rawPitch: 0,
    targetHeadYaw: 0,
    targetHeadPitch: 0,
    shouldTurnBody: false,
  };
  const headLocal = { x: 0, y: 0.77, z: 0 };

  // Directly ahead along +Z at eye height -> yaw 0, pitch 0, no body turn
  computeLocalHeadLookAngles({ x: 0, y: 0.77, z: 3.0 }, headLocal, out);
  assert.ok(Math.abs(out.targetHeadYaw) < 1e-6);
  assert.ok(Math.abs(out.targetHeadPitch) < 1e-6);
  assert.equal(out.shouldTurnBody, false);

  // Target 15 deg to the right (+X, +Z) -> positive yaw, stays inside 0.42 rad body deadzone
  computeLocalHeadLookAngles({ x: Math.sin(0.26) * 3, y: 0.77, z: Math.cos(0.26) * 3 }, headLocal, out);
  assert.ok(Math.abs(out.targetHeadYaw - 0.26) < 1e-4);
  assert.equal(out.shouldTurnBody, false);

  // Target 45 deg to the left (-X, +Z) -> yaw = -PI/4, exceeds 0.42 rad -> body follows through!
  computeLocalHeadLookAngles({ x: -2.0, y: 0.77, z: 2.0 }, headLocal, out);
  assert.ok(Math.abs(out.targetHeadYaw - -Math.PI / 4) < 1e-4);
  assert.equal(out.shouldTurnBody, true);
  assert.ok(Math.abs(out.rawYaw) > BODY_FOLLOW_YAW_THRESHOLD_RAD);

  // Extreme off-axis target (behind Mi) clamps yaw cleanly to +/- 0.95 rad
  computeLocalHeadLookAngles({ x: 1.0, y: 0.77, z: -3.0 }, headLocal, out);
  assert.equal(out.targetHeadYaw, HEAD_YAW_CLAMP_RAD);
  assert.equal(out.shouldTurnBody, true);

  // Looking UP (target higher than head) produces negative pitch (lifts +Z up); clamped to [-0.32, +0.36]
  computeLocalHeadLookAngles({ x: 0, y: 4.0, z: 2.0 }, headLocal, out);
  assert.equal(out.targetHeadPitch, HEAD_PITCH_MIN_RAD);

  // Looking DOWN (target below head) produces positive pitch; clamped to +0.36
  computeLocalHeadLookAngles({ x: 0, y: -3.0, z: 2.0 }, headLocal, out);
  assert.equal(out.targetHeadPitch, HEAD_PITCH_MAX_RAD);
});

test('hasActiveCanvasInk rejects blank canvases and detects strokes/stamps/pixels', () => {
  assert.equal(hasActiveCanvasInk(0, false, false), false);
  assert.equal(hasActiveCanvasInk(1, false, false), true);
  assert.equal(hasActiveCanvasInk(0, true, false), true);
  assert.equal(hasActiveCanvasInk(0, false, true), true);
});

test('computeInkStrokeCentroidNormalized and computeRasterInkCentroidNormalized return true ink center or null when blank', () => {
  assert.equal(computeInkStrokeCentroidNormalized([]), null);
  const c = computeInkStrokeCentroidNormalized([
    [
      [0.2, 0.4],
      [0.4, 0.4],
    ],
    [
      [0.2, 0.8],
      [0.4, 0.8],
    ],
  ]);
  assert.ok(c);
  assert.ok(Math.abs(c[0] - 0.3) < 1e-6);
  assert.ok(Math.abs(c[1] - 0.6) < 1e-6);

  // Blank raster returns null
  const blank = new Uint8ClampedArray(16 * 16 * 4);
  assert.equal(computeRasterInkCentroidNormalized(blank, 16, 16, 2), null);

  // Single inked pixel at (12, 4) -> centroid near (0.75, 0.25)
  blank[(4 * 16 + 12) * 4 + 3] = 255;
  const r = computeRasterInkCentroidNormalized(blank, 16, 16, 2);
  assert.ok(r);
  assert.ok(Math.abs(r.centroid[0] - 0.75) < 1e-6);
  assert.ok(Math.abs(r.centroid[1] - 0.25) < 1e-6);
});

test('floor and easel normalized-to-world mappers place center ink accurately in 3D space', () => {
  const floorCenter = mapFloorCanvasNormalizedToWorld(0.5, 0.5);
  assert.deepEqual(floorCenter, [0, 0.04, 2.35]);

  const floorCorner = mapFloorCanvasNormalizedToWorld(1.0, 0.0);
  assert.ok(Math.abs(floorCorner[0] - 2.5) < 1e-6);
  assert.ok(Math.abs(floorCorner[2] - -0.15) < 1e-6);

  const easelCenter = mapEaselCanvasNormalizedToWorld(0.5, 0.5);
  assert.ok(Math.abs(easelCenter[0] - (-3.85 + 0.177 * Math.sin(0.62))) < 0.05);
  assert.ok(Math.abs(easelCenter[1] - 1.65) < 0.05);
});
