import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  applyCameraGroundTranslation,
  applyCameraScreenSpacePan,
  computeCameraXZBasis,
  computeJoystickVector,
  computeTwoFingerPanAndPinch,
  FREE_CAMERA_MIN_GROUND_Y,
  FREE_TARGET_MAX_Y,
  FREE_TARGET_MIN_Y,
} from './cameraNavMath';
import { nextUserCameraFocusMode } from './cameraFocusMath';
import { DEFAULT_MI_TUNE_CONFIG, sanitizeMiTuneConfig } from '../config/miTuneConfig';

describe('cameraNavMath — digital joystick & two-finger screen-space pan', () => {
  it('applies radial deadzone and clamps diagonal joystick deflection onto the unit circle', () => {
    const insideDeadzone = computeJoystickVector(2, -2, 32, 0.1);
    assert.equal(insideDeadzone.x, 0);
    assert.equal(insideDeadzone.y, 0);
    assert.equal(insideDeadzone.magnitude, 0);

    const up = computeJoystickVector(0, -32, 32, 0.1);
    assert.ok(Math.abs(up.x) < 1e-6);
    assert.ok(Math.abs(up.y - 1) < 1e-6, `expected forward +1, got ${up.y}`);
    assert.equal(up.clampedDy, -32);

    const right = computeJoystickVector(32, 0, 32, 0.1);
    assert.ok(Math.abs(right.x - 1) < 1e-6);
    assert.ok(Math.abs(right.y) < 1e-6);

    const diag = computeJoystickVector(120, -120, 32, 0.1);
    const vecLen = Math.hypot(diag.x, diag.y);
    const pixelLen = Math.hypot(diag.clampedDx, diag.clampedDy);
    assert.ok(Math.abs(vecLen - 1) < 1e-5, `expected unit vector, got ${vecLen}`);
    assert.ok(Math.abs(pixelLen - 32) < 1e-5, `expected clamped radius 32, got ${pixelLen}`);
    assert.ok(diag.x > 0 && diag.y > 0);
  });

  it('computes an orthonormal camera-relative XZ basis with straight-down fallback', () => {
    const fwd = { x: 0, y: 0, z: 0 };
    const right = { x: 0, y: 0, z: 0 };

    // Facing -Z -> right is +X
    computeCameraXZBasis(0, -1, fwd, right);
    assert.deepEqual(fwd, { x: 0, y: 0, z: -1 });
    assert.deepEqual(right, { x: 1, y: 0, z: 0 });

    // Facing +X -> right is +Z
    computeCameraXZBasis(3.5, 0, fwd, right);
    assert.ok(Math.abs(fwd.x - 1) < 1e-6 && Math.abs(fwd.z) < 1e-6);
    assert.ok(Math.abs(right.x) < 1e-6 && Math.abs(right.z - 1) < 1e-6);

    // Arbitrary diagonal -> orthogonal & unit length
    computeCameraXZBasis(-2.4, -1.8, fwd, right);
    const dot = fwd.x * right.x + fwd.z * right.z;
    assert.ok(Math.abs(dot) < 1e-6);
    assert.ok(Math.abs(Math.hypot(fwd.x, fwd.z) - 1) < 1e-6);
    assert.ok(Math.abs(Math.hypot(right.x, right.z) - 1) < 1e-6);

    // Straight-down degenerate camera direction -> safe fallback
    computeCameraXZBasis(0, 0, fwd, right);
    assert.deepEqual(fwd, { x: 0, y: 0, z: -1 });
    assert.deepEqual(right, { x: 1, y: 0, z: 0 });
  });

  it('translates camera and target identically along XZ and preserves viewing offset at boundary clamp', () => {
    const cam = { x: 0, y: 3.2, z: 6.0 };
    const target = { x: 0, y: 2.4, z: 0 };
    const fwd = { x: 0, y: 0, z: -1 };
    const right = { x: 1, y: 0, z: 0 };

    const moved = applyCameraGroundTranslation(cam, target, 2.5, 4.0, fwd, right, 33.6);
    assert.equal(moved, true);
    assert.ok(Math.abs(target.x - 2.5) < 1e-6);
    assert.ok(Math.abs(target.z - -4.0) < 1e-6);
    assert.equal(target.y, 2.4, 'joystick ground roaming must preserve chosen target elevation');
    assert.ok(Math.abs(cam.x - 2.5) < 1e-6);
    assert.ok(Math.abs(cam.z - 2.0) < 1e-6);
    assert.equal(cam.y, 3.2);

    // Push past boundary radius -> clamped smoothly while keeping exact (cam - target) offset
    applyCameraGroundTranslation(cam, target, 100, 0, fwd, right, 33.6);
    const radial = Math.hypot(target.x, target.z);
    assert.ok(radial <= 33.6 + 1e-5, `expected radial <= 33.6, got ${radial}`);
    assert.ok(Math.abs((cam.x - target.x) - 0) < 1e-5);
    assert.ok(Math.abs((cam.z - target.z) - 6.0) < 1e-5);
  });

  it('pans two-finger swipes strictly orthogonal to the view ray with zero zoom/dolly drift and clamps elevation', () => {
    // Camera tilted down 30°: looking along viewDir = (0, -0.5, -0.8660254)
    const pitch = Math.PI / 6;
    const viewDir = { x: 0, y: -Math.sin(pitch), z: -Math.cos(pitch) };
    const camRight = { x: 1, y: 0, z: 0 };
    const camUp = { x: 0, y: Math.cos(pitch), z: -Math.sin(pitch) };

    const target = { x: 0, y: 1.5, z: 0 };
    const cam = {
      x: target.x - viewDir.x * 8,
      y: target.y - viewDir.y * 8,
      z: target.z - viewDir.z * 8,
    };
    const startCamX = cam.x;
    const startCamY = cam.y;
    const startCamZ = cam.z;
    const startOrbitDist = Math.hypot(cam.x - target.x, cam.y - target.y, cam.z - target.z);

    // Drag two fingers straight DOWN (+80px) -> raises view along +camUp (pulls sky down into view)
    const swipeDown = computeTwoFingerPanAndPinch(
      { x: 200, y: 300 },
      { x: 320, y: 300 },
      { x: 200, y: 380 },
      { x: 320, y: 380 },
      {
        zoomDist: startOrbitDist,
        viewportHeight: 800,
        panSensitivity: 1.0,
        invertPan: false,
        pinchUnlocked: false,
        pinchDeadzonePx: 3.0,
      },
    );
    assert.ok(swipeDown.panUp > 0, 'dragging fingers down should translate along +camUp');
    assert.equal(swipeDown.zoomScale, 1, 'pure vertical swipe must have zero zoom effect');

    applyCameraScreenSpacePan(
      cam,
      target,
      swipeDown.panRight,
      swipeDown.panUp,
      camRight,
      camUp,
      33.6,
    );

    // Displacement MUST be strictly orthogonal (dot == 0) to viewDir -> ZERO forward/back zoom!
    const dispX = cam.x - startCamX;
    const dispY = cam.y - startCamY;
    const dispZ = cam.z - startCamZ;
    const alongViewRay = dispX * viewDir.x + dispY * viewDir.y + dispZ * viewDir.z;
    assert.ok(Math.abs(alongViewRay) < 1e-6, `expected zero dolly along view ray, got ${alongViewRay}`);
    assert.ok(target.y > 1.5, 'target elevation Y must increase when dragging down');

    const endOrbitDist = Math.hypot(cam.x - target.x, cam.y - target.y, cam.z - target.z);
    assert.ok(Math.abs(endOrbitDist - startOrbitDist) < 1e-6, 'orbit distance must remain invariant');

    // Ceiling clamp at 14.0m stops cleanly with no leaked Z drift
    applyCameraScreenSpacePan(cam, target, 0, 50, camRight, camUp, 33.6);
    assert.ok(Math.abs(target.y - FREE_TARGET_MAX_Y) < 1e-6);

    // Floor clamp keeps target.y >= 0.25 and camera.y >= 0.30
    applyCameraScreenSpacePan(cam, target, 0, -50, camRight, camUp, 33.6);
    assert.ok(target.y >= FREE_TARGET_MIN_Y - 1e-6);
    assert.ok(cam.y >= FREE_CAMERA_MIN_GROUND_Y - 1e-6);
  });

  it('computes natural two-finger pan with pinch deadzone, inversion, and simultaneous pinch zoom', () => {
    const parallel = computeTwoFingerPanAndPinch(
      { x: 200, y: 300 },
      { x: 320, y: 300 },
      { x: 260, y: 340 },
      { x: 381, y: 340 },
      {
        zoomDist: 8,
        viewportHeight: 800,
        panSensitivity: 1.0,
        invertPan: false,
        pinchUnlocked: false,
        pinchDeadzonePx: 3.0,
      },
    );
    assert.ok(parallel.panRight < 0, 'natural drag right should pan camera left (-camRight)');
    assert.ok(parallel.panUp > 0, 'natural drag down should pan camera up (+camUp)');
    assert.equal(parallel.zoomScale, 1, 'pure parallel swipe must not jitter zoom');

    const inverted = computeTwoFingerPanAndPinch(
      { x: 200, y: 300 },
      { x: 320, y: 300 },
      { x: 260, y: 340 },
      { x: 381, y: 340 },
      {
        zoomDist: 8,
        viewportHeight: 800,
        panSensitivity: 1.0,
        invertPan: true,
        pinchUnlocked: false,
        pinchDeadzonePx: 3.0,
      },
    );
    assert.ok(Math.abs(inverted.panRight + parallel.panRight) < 1e-6);
    assert.ok(Math.abs(inverted.panUp + parallel.panUp) < 1e-6);

    const pinchOut = computeTwoFingerPanAndPinch(
      { x: 200, y: 300 },
      { x: 300, y: 300 },
      { x: 185, y: 300 },
      { x: 315, y: 300 },
      {
        zoomDist: 8,
        viewportHeight: 800,
        panSensitivity: 1.0,
        invertPan: false,
        pinchUnlocked: true,
      },
    );
    assert.ok(pinchOut.zoomScale < 1, `expected zoom in (<1), got ${pinchOut.zoomScale}`);
    assert.ok(Math.abs(pinchOut.panRight) < 1e-6);
    assert.ok(Math.abs(pinchOut.panUp) < 1e-6);
  });

  it('returns to auto mode when cycling out of free camera mode', () => {
    assert.equal(nextUserCameraFocusMode('free'), 'auto');
  });

  it('defaults and clamps all five camera navigation tuning parameters', () => {
    assert.equal(DEFAULT_MI_TUNE_CONFIG.camera.showCameraJoystick, false);
    assert.equal(DEFAULT_MI_TUNE_CONFIG.camera.joystickMoveSpeed, 1.1);
    assert.equal(DEFAULT_MI_TUNE_CONFIG.camera.twoFingerSwipePan, true);
    assert.equal(DEFAULT_MI_TUNE_CONFIG.camera.twoFingerPanSensitivity, 1.0);
    assert.equal(DEFAULT_MI_TUNE_CONFIG.camera.invertPanDirection, false);

    const sanitized = sanitizeMiTuneConfig({
      camera: {
        showCameraJoystick: true,
        joystickMoveSpeed: 9.9,
        twoFingerSwipePan: false,
        twoFingerPanSensitivity: 0.05,
        invertPanDirection: true,
      },
    });
    assert.equal(sanitized.camera.showCameraJoystick, true);
    assert.equal(sanitized.camera.joystickMoveSpeed, 2.5);
    assert.equal(sanitized.camera.twoFingerSwipePan, false);
    assert.equal(sanitized.camera.twoFingerPanSensitivity, 0.4);
    assert.equal(sanitized.camera.invertPanDirection, true);
  });
});
