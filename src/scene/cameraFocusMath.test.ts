import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CAMERA_MI_PORTRAIT_FOV,
  CAMERA_MIN_GROUND_Y,
  CAMERA_PROP_FOCUS_FOV,
  CAMERA_UI_SAFE_Y_OFFSET,
  computeAutoTwoShotFrame,
  computeDynamicUiFramingOffsets,
  computeMiPortraitFrame,
  computeModeTransitionSpringBoost,
  computePropFocusFrame,
  computeWideClearingFrame,
  createFocusTargetFromLandmark,
  nextUserCameraFocusMode,
  resolveFocusVignetteOpacity,
  resolveFogExp2Density,
  stepDampedSpring1D,
  stepDampedSpring3D,
} from './cameraFocusMath.ts';
import {
  UNIFIED_HALFTONE_DOT_SCALE,
  computeDynamicContactShadow,
} from './carouselMaterials.ts';

test('stepDampedSpring1D converges smoothly without overshoot when critically damped and clamps huge dt', () => {
  const state = { value: 48, velocity: 0 };
  // Large dropped frame dt (0.5s) should be safely clamped to <= 0.05s and never explode
  stepDampedSpring1D(state, 38, 36, 1.0, 0.5);
  assert.ok(Number.isFinite(state.value));
  assert.ok(state.value < 48 && state.value > 38, `expected smooth start, got ${state.value}`);

  for (let i = 0; i < 120; i++) {
    stepDampedSpring1D(state, 38, 36, 1.0, 1 / 60);
  }
  assert.ok(Math.abs(state.value - 38) < 0.05, `expected convergence to 38, got ${state.value}`);
});

test('stepDampedSpring3D moves smoothly toward 3D target in-place', () => {
  const pos = { x: 0, y: 2, z: 8 };
  const vel = { x: 0, y: 0, z: 0 };
  const target = { x: -3.2, y: 1.5, z: 2.4 };

  for (let i = 0; i < 140; i++) {
    stepDampedSpring3D(pos, vel, target, 28, 1.0, 1 / 60);
  }
  assert.ok(Math.abs(pos.x - target.x) < 0.02);
  assert.ok(Math.abs(pos.y - target.y) < 0.02);
  assert.ok(Math.abs(pos.z - target.z) < 0.02);
});

test('computeAutoTwoShotFrame frames weighted midpoint and expands distance with separation', () => {
  const camNear = { x: 0, y: 0, z: 0 };
  const lookNear = { x: 0, y: 0, z: 0 };
  const camFar = { x: 0, y: 0, z: 0 };
  const lookFar = { x: 0, y: 0, z: 0 };

  computeAutoTwoShotFrame([0, 0, 0], [0.8, 0, -0.4], 0.6, 46, false, false, camNear, lookNear);
  computeAutoTwoShotFrame([0, 0, 0], [4.5, 0, -3.5], 0.6, 46, false, false, camFar, lookFar);

  const distNear = Math.hypot(camNear.x - lookNear.x, camNear.z - lookNear.z);
  const distFar = Math.hypot(camFar.x - lookFar.x, camFar.z - lookFar.z);
  assert.ok(distFar > distNear + 1.5, `expected wider framing for farther prop (${distFar} vs ${distNear})`);
  assert.ok(camNear.y >= CAMERA_MIN_GROUND_Y);
  assert.ok(camFar.y >= CAMERA_MIN_GROUND_Y);
  // LookAt includes upward UI-safe bias
  assert.ok(lookNear.y > 0.72);
});

test('computeMiPortraitFrame uses FOV 38, UI-safe vertical clearance, front-3/4 face framing, and ground clearance', () => {
  const cam = { x: 0, y: 0, z: 0 };
  const look = { x: 0, y: 0, z: 0 };
  const fov = computeMiPortraitFrame([0.5, 0, -0.2], 0.1, 1.0, false, cam, look);
  assert.equal(fov, CAMERA_MI_PORTRAIT_FOV);
  assert.ok(look.y >= 0.62 + CAMERA_UI_SAFE_Y_OFFSET - 0.05);
  assert.ok(cam.y >= CAMERA_MIN_GROUND_Y);
  // Camera sits in front of Mi's facing direction
  assert.ok(cam.z > -0.2);
});

test('computePropFocusFrame frames tapped landmark at inspection angle with FOV 40', () => {
  const target = createFocusTargetFromLandmark('carousel', true);
  const cam = { x: 0, y: 0, z: 0 };
  const look = { x: 0, y: 0, z: 0 };
  const fov = computePropFocusFrame(target, false, cam, look);
  assert.equal(fov, CAMERA_PROP_FOCUS_FOV);
  assert.equal(look.x, target.position[0]);
  assert.equal(look.z, target.position[2]);
  assert.ok(cam.y >= CAMERA_MIN_GROUND_Y);
});

test('computeWideClearingFrame pulls back cleanly above ground plane and scales with clearingRadius', () => {
  const cam = { x: 0, y: 0, z: 0 };
  const look = { x: 0, y: 0, z: 0 };
  computeWideClearingFrame(false, 46, cam, look, 13.0);
  assert.ok(cam.z >= 10);
  assert.ok(cam.y >= 4);

  const camVast = { x: 0, y: 0, z: 0 };
  const lookVast = { x: 0, y: 0, z: 0 };
  computeWideClearingFrame(false, 46, camVast, lookVast, 28.0);
  assert.ok(camVast.z > cam.z + 8);
  assert.ok(camVast.y > cam.y + 3);
});

test('camera mode cycle, vignette opacity, and fog density helpers match spec', () => {
  assert.equal(nextUserCameraFocusMode('auto'), 'mi');
  assert.equal(nextUserCameraFocusMode('mi'), 'focus');
  assert.equal(nextUserCameraFocusMode('focus'), 'wide');
  assert.equal(nextUserCameraFocusMode('wide'), 'auto');
  assert.equal(nextUserCameraFocusMode('easel'), 'auto');

  assert.equal(resolveFocusVignetteOpacity('auto'), 0.14);
  assert.equal(resolveFocusVignetteOpacity('wide'), 0.14);
  assert.equal(resolveFocusVignetteOpacity('mi'), 0.26);
  assert.equal(resolveFocusVignetteOpacity('focus'), 0.26);

  assert.ok(resolveFogExp2Density({ isNight: true }) > resolveFogExp2Density({ isNight: false }));
});

test('computeDynamicUiFramingOffsets frames Yumi cleanly above mobile keyboard/avatar HUD and away from drawers', () => {
  // Zen / Cinema mode zeroes all framing offsets cleanly
  const zen = computeDynamicUiFramingOffsets({
    isPortrait: true,
    zenMode: true,
    drawMode: false,
    cameraFocus: 'auto',
    avatarControlsOpen: true,
    chatFocused: true,
    keyboardInsetRatio: 0.4,
    creatorDrawerOpen: true,
    mailCardOpen: true,
  });
  assert.equal(zen.targetYOffset, 0);
  assert.equal(zen.targetScreenRightOffset, 0);

  // Mobile portrait with chat keyboard shifts targetY negative (moves Yumi into upper clear area)
  const kb = computeDynamicUiFramingOffsets({
    isPortrait: true,
    zenMode: false,
    drawMode: false,
    cameraFocus: 'auto',
    avatarControlsOpen: false,
    chatFocused: true,
    keyboardInsetRatio: 0.35,
    creatorDrawerOpen: false,
    mailCardOpen: false,
  });
  assert.ok(kb.targetYOffset < -0.35, `expected strong portrait keyboard offset, got ${kb.targetYOffset}`);
  assert.equal(kb.targetScreenRightOffset, 0);

  // Desktop landscape with Creator Drawer shifts targetScreenRight positive (moves Yumi left out from drawer)
  const drawer = computeDynamicUiFramingOffsets({
    isPortrait: false,
    zenMode: false,
    drawMode: false,
    cameraFocus: 'auto',
    avatarControlsOpen: true,
    chatFocused: false,
    keyboardInsetRatio: 0,
    creatorDrawerOpen: true,
    mailCardOpen: false,
  });
  assert.ok(drawer.targetYOffset < 0);
  assert.ok(drawer.targetScreenRightOffset > 0.3);

  // Mode transition spring boost eases cleanly back to base stiffness after 0.65s
  const startBoost = computeModeTransitionSpringBoost(0.0, 20);
  const midBoost = computeModeTransitionSpringBoost(0.3, 20);
  const settled = computeModeTransitionSpringBoost(0.7, 20);
  assert.ok(startBoost > midBoost && midBoost > settled);
  assert.equal(settled, 20);
});

test('computeDynamicContactShadow softens opacity and tightens scale smoothly with lift height', () => {
  assert.ok(UNIFIED_HALFTONE_DOT_SCALE >= 4.0);
  const grounded = computeDynamicContactShadow(0, 0.36);
  assert.equal(grounded.scale, 1.0);
  assert.ok(Math.abs(grounded.opacity - 0.36) < 1e-6);
  assert.equal(grounded.visible, true);

  const lifted = computeDynamicContactShadow(0.65, 0.36);
  assert.ok(lifted.scale < grounded.scale && lifted.scale >= 0.42);
  assert.ok(lifted.opacity < grounded.opacity * 0.55 && lifted.opacity > 0.05);
  assert.equal(lifted.visible, true);

  const veryHigh = computeDynamicContactShadow(4.0, 0.36);
  assert.equal(veryHigh.visible, false);
  assert.equal(veryHigh.opacity, 0);
});
