import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyFirstPersonLookDelta,
  computeAvatarSpawnPoint,
  computeFirstPersonEyeY,
  computeMiSideCompanionTarget,
  FP_PITCH_MAX,
  FP_PITCH_MIN,
  initFirstPersonYawPitch,
  normalizeAngleDelta,
  resolveAvatarSitTarget,
  stepAvatarMovement,
  type UserAvatarRuntimeState,
} from './userAvatarState';
import { computeCameraXZBasis, computeJoystickVector } from '../scene/cameraNavMath';
import {
  computeAvatarThirdPersonFrame,
  computeTogetherFrame,
  nextUserCameraFocusMode,
} from '../scene/cameraFocusMath';
import { DEFAULT_MI_TUNE_CONFIG, sanitizeMiTuneConfig } from '../config/miTuneConfig';

function makeState(overrides?: Partial<UserAvatarRuntimeState>): UserAvatarRuntimeState {
  return {
    active: true,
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
    spawnRingSeq: 1,
    spawnRingPos: [0, 0.02, 2.2],
    lastBallKickAt: 0,
    lastBallKickSeq: 0,
    ...overrides,
  };
}

test('computeAvatarSpawnPoint spawns ~2.2m in front of Mi and stays inside meadow', () => {
  const spawn = computeAvatarSpawnPoint(0, 0, 0, 30);
  const dist = Math.hypot(spawn.x, spawn.z);
  assert.ok(Math.abs(dist - 2.2) < 0.05, `expected ~2.2m spawn dist, got ${dist}`);

  // When Mi is near the 30m perimeter facing outward, avatar still spawns safely inside clearing
  const edgeSpawn = computeAvatarSpawnPoint(0, 29.0, 0, 30);
  const edgeR = Math.hypot(edgeSpawn.x, edgeSpawn.z);
  assert.ok(edgeR <= 28.9, `expected spawn clamped inside meadow, got r=${edgeR}`);
  const distToMi = Math.hypot(edgeSpawn.x - 0, edgeSpawn.z - 29.0);
  assert.ok(distToMi >= 1.35, `expected avatar not overlapping Mi, got ${distToMi}`);
});

test('end-to-end joystick UP/DOWN/LEFT/RIGHT moves avatar in exact camera-relative screen direction and faces walk heading', () => {
  // 1) Camera facing -Z (default): screen UP (dy < 0) -> -Z, DOWN (dy > 0) -> +Z, RIGHT (dx > 0) -> +X, LEFT (dx < 0) -> -X
  const fwd = { x: 0, y: 0, z: 0 };
  const right = { x: 0, y: 0, z: 0 };
  computeCameraXZBasis(0, -1, fwd, right);

  const joyUp = computeJoystickVector(0, -32, 32, 0.1);
  assert.ok(joyUp.y > 0.95, `expected thumb UP to produce joyY=+1, got ${joyUp.y}`);

  const stUp = makeState({ x: 0, z: 4.0, heading: 0, walkTarget: { x: 8, z: 8 } });
  for (let i = 0; i < 30; i++) {
    stepAvatarMovement(stUp, {
      joyX: joyUp.x,
      joyY: joyUp.y,
      camForwardX: fwd.x,
      camForwardZ: fwd.z,
      camRightX: right.x,
      camRightZ: right.z,
      dt: 0.033,
      clearingRadius: 30,
      miX: 10,
      miZ: 10,
      colliders: [],
      moveSpeedScale: 1.0,
      avatarScale: 1.08,
      nowMs: 1000 + i * 33,
    });
  }
  assert.equal(stUp.walkTarget, null);
  assert.ok(stUp.z < 2.0, `pushing UP with camera facing -Z must decrease Z, got z=${stUp.z}`);
  assert.ok(
    Math.abs(normalizeAngleDelta(stUp.heading - Math.atan2(0, -1))) < 0.12,
    `avatar must smoothly face -Z (PI), got heading=${stUp.heading}`,
  );

  // Pushing DOWN (dy > 0) must move toward +Z (toward camera) and face +Z (0)
  const joyDown = computeJoystickVector(0, 32, 32, 0.1);
  assert.ok(joyDown.y < -0.95, `expected thumb DOWN to produce joyY=-1, got ${joyDown.y}`);
  const stDown = makeState({ x: 0, z: 4.0, heading: Math.PI });
  for (let i = 0; i < 30; i++) {
    stepAvatarMovement(stDown, {
      joyX: joyDown.x,
      joyY: joyDown.y,
      camForwardX: fwd.x,
      camForwardZ: fwd.z,
      camRightX: right.x,
      camRightZ: right.z,
      dt: 0.033,
      clearingRadius: 30,
      miX: 10,
      miZ: 10,
      colliders: [],
      moveSpeedScale: 1.0,
      avatarScale: 1.08,
      nowMs: 2000 + i * 33,
    });
  }
  assert.ok(stDown.z > 6.0, `pushing DOWN with camera facing -Z must increase Z, got z=${stDown.z}`);
  assert.ok(
    Math.abs(normalizeAngleDelta(stDown.heading - 0)) < 0.12,
    `avatar must smoothly face +Z (0), got heading=${stDown.heading}`,
  );

  // 2) Camera rotated 90° facing +X (camForward=(+1,0), camRight=(0,+1)):
  //    UP -> +X, RIGHT -> +Z
  computeCameraXZBasis(1, 0, fwd, right);
  const joyRight = computeJoystickVector(32, 0, 32, 0.1);
  const stRotUp = makeState({ x: 0, z: 0, heading: 0 });
  const stRotRight = makeState({ x: 0, z: 0, heading: 0 });
  for (let i = 0; i < 30; i++) {
    stepAvatarMovement(stRotUp, {
      joyX: joyUp.x,
      joyY: joyUp.y,
      camForwardX: fwd.x,
      camForwardZ: fwd.z,
      camRightX: right.x,
      camRightZ: right.z,
      dt: 0.033,
      clearingRadius: 30,
      miX: 10,
      miZ: 10,
      colliders: [],
      moveSpeedScale: 1.0,
      avatarScale: 1.08,
      nowMs: 3000 + i * 33,
    });
    stepAvatarMovement(stRotRight, {
      joyX: joyRight.x,
      joyY: joyRight.y,
      camForwardX: fwd.x,
      camForwardZ: fwd.z,
      camRightX: right.x,
      camRightZ: right.z,
      dt: 0.033,
      clearingRadius: 30,
      miX: 10,
      miZ: 10,
      colliders: [],
      moveSpeedScale: 1.0,
      avatarScale: 1.08,
      nowMs: 3000 + i * 33,
    });
  }
  assert.ok(stRotUp.x > 2.0 && Math.abs(stRotUp.z) < 0.05, `rotated UP must move +X, got (${stRotUp.x}, ${stRotUp.z})`);
  assert.ok(
    Math.abs(normalizeAngleDelta(stRotUp.heading - Math.atan2(1, 0))) < 0.12,
    `rotated UP heading should be +PI/2, got ${stRotUp.heading}`,
  );
  assert.ok(stRotRight.z > 2.0 && Math.abs(stRotRight.x) < 0.05, `rotated RIGHT must move +Z, got (${stRotRight.x}, ${stRotRight.z})`);
});

test('stepAvatarMovement never clips through Mi when walking directly toward her', () => {
  const st = makeState({
    x: 0,
    z: 2.0,
    walkTarget: { x: 8, z: 8 },
  });

  // Pushing stick UP (joyY = +1) with camera looking -Z walks straight toward Mi at (0, 0)
  for (let i = 0; i < 60; i++) {
    stepAvatarMovement(st, {
      joyX: 0,
      joyY: 1,
      camForwardX: 0,
      camForwardZ: -1,
      camRightX: 1,
      camRightZ: 0,
      dt: 0.033,
      clearingRadius: 30,
      miX: 0,
      miZ: 0,
      colliders: [],
      moveSpeedScale: 1.0,
      avatarScale: 1.08,
      nowMs: 1000 + i * 33,
    });
  }

  assert.equal(st.walkTarget, null);
  const distToMi = Math.hypot(st.x - 0, st.z - 0);
  assert.ok(distToMi >= 0.9, `avatar clipped too close to Mi: ${distToMi}`);
  assert.equal(st.headPos[0], st.x);
  assert.equal(st.headPos[2], st.z);
  assert.ok(st.headPos[1] > 1.05, `expected live headPos Y > 1.05, got ${st.headPos[1]}`);
});

test('First-Person POV math initializes without snap, clamps pitch strictly, and adjusts eye height for stand/sit/head-bob', () => {
  // Zero-snap initialization from camera looking toward -Z slightly down
  const init = initFirstPersonYawPitch(0, -0.1, -0.995);
  assert.ok(Math.abs(normalizeAngleDelta(init.yaw - Math.PI)) < 0.02);
  assert.ok(init.pitch < 0 && init.pitch > -0.2);

  // Unlimited 360° yaw & strict [-60°, +65°] pitch clamping
  const lookState = { fpYaw: Math.PI, fpPitch: 0 };
  applyFirstPersonLookDelta(lookState, 100, 0, 1.0);
  assert.ok(lookState.fpYaw < Math.PI, 'dragging right turns fpYaw toward screen right');

  applyFirstPersonLookDelta(lookState, 0, -5000, 1.0);
  assert.equal(lookState.fpPitch, FP_PITCH_MAX, 'pitch must clamp strictly at +65°');
  applyFirstPersonLookDelta(lookState, 0, 5000, 1.0);
  assert.equal(lookState.fpPitch, FP_PITCH_MIN, 'pitch must clamp strictly at -60°');

  // Eye height standing vs bench vs grass/picnic + optional ±0.022m head-bob
  const standStill = computeFirstPersonEyeY('idle', 'none', 1.08, 0, 0, true);
  const benchSit = computeFirstPersonEyeY('sit', 'bench', 1.08, 0, 0, true);
  const grassSit = computeFirstPersonEyeY('sit', 'grass', 1.08, 0, 0, true);
  const walkPeak = computeFirstPersonEyeY('walk', 'none', 1.08, Math.PI * 0.5, 3.0, true);
  const walkNoBob = computeFirstPersonEyeY('walk', 'none', 1.08, Math.PI * 0.5, 3.0, false);

  assert.ok(Math.abs(standStill - 0.98 * 1.08) < 1e-4);
  assert.ok(benchSit < standStill && benchSit > grassSit);
  assert.ok(Math.abs(grassSit - 0.56 * 1.08) < 1e-4);
  assert.ok(Math.abs(walkPeak - (standStill + 0.022)) < 1e-4);
  assert.equal(walkNoBob, standStill);

  // First-person locomotion keeps heading locked to fpYaw and headPos synced to fpEyeY
  const fpSt = makeState({ firstPerson: true, fpYaw: Math.PI * 0.5, fpEyeY: 1.05 });
  stepAvatarMovement(fpSt, {
    joyX: 1,
    joyY: 0,
    camForwardX: 1,
    camForwardZ: 0,
    camRightX: 0,
    camRightZ: 1,
    dt: 0.033,
    clearingRadius: 30,
    miX: 10,
    miZ: 10,
    colliders: [],
    moveSpeedScale: 1.0,
    avatarScale: 1.08,
    nowMs: 5000,
  });
  assert.equal(fpSt.heading, Math.PI * 0.5);
  assert.equal(fpSt.headPos[1], 1.05);
});

test('resolveAvatarSitTarget snaps to bench or picnic within 2.0m and falls back to grass', () => {
  const benchPos: [number, number, number] = [-4.0, 0, -2.0];
  const picnicPos: [number, number, number] = [5.0, 0, 3.0];

  const onBench = resolveAvatarSitTarget(-3.2, -1.6, 0, benchPos, picnicPos);
  assert.equal(onBench.surface, 'bench');
  assert.ok(onBench.seatY > 0.3);

  const onPicnic = resolveAvatarSitTarget(4.5, 2.6, 0, benchPos, picnicPos);
  assert.equal(onPicnic.surface, 'picnic');

  const onGrass = resolveAvatarSitTarget(0, 6.0, 1.2, benchPos, picnicPos);
  assert.equal(onGrass.surface, 'grass');
  assert.equal(onGrass.x, 0);
  assert.equal(onGrass.z, 6.0);
});

test('computeMiSideCompanionTarget keeps ~1.35m side offset when friendly and ~3.5m when sulky', () => {
  const friendly = computeMiSideCompanionTarget(0, 0, 0, 0.1, 30);
  assert.equal(friendly.sulky, false);
  const dFriendly = Math.hypot(friendly.x, friendly.z);
  assert.ok(Math.abs(dFriendly - 1.35) < 0.08, `expected ~1.35m side offset, got ${dFriendly}`);

  const sulky = computeMiSideCompanionTarget(0, 0, 0, 0.72, 30);
  assert.equal(sulky.sulky, true);
  const dSulky = Math.hypot(sulky.x, sulky.z);
  assert.ok(Math.abs(dSulky - 3.5) < 0.1, `expected ~3.5m sulky offset, got ${dSulky}`);
});

test('avatar camera cycling includes first_person and Together framing scales cleanly with separation', () => {
  // Standard mode unchanged
  assert.equal(nextUserCameraFocusMode('auto', false), 'mi');
  assert.equal(nextUserCameraFocusMode('wide', false), 'auto');

  // Avatar mode cycles Avatar -> Together -> 1st Person -> Mi -> Wide -> Avatar
  assert.equal(nextUserCameraFocusMode('avatar', true), 'together');
  assert.equal(nextUserCameraFocusMode('together', true), 'first_person');
  assert.equal(nextUserCameraFocusMode('first_person', true), 'mi');
  assert.equal(nextUserCameraFocusMode('mi', true), 'wide');
  assert.equal(nextUserCameraFocusMode('wide', true), 'avatar');

  const camNear = { x: 0, y: 0, z: 0 };
  const lookNear = { x: 0, y: 0, z: 0 };
  computeTogetherFrame([0, 0, 0], [1.5, 0, 0], 46, false, camNear, lookNear);

  const camFar = { x: 0, y: 0, z: 0 };
  const lookFar = { x: 0, y: 0, z: 0 };
  computeTogetherFrame([-4, 0, 0], [4, 0, 0], 46, false, camFar, lookFar);

  const distNear = Math.hypot(camNear.x - lookNear.x, camNear.z - lookNear.z);
  const distFar = Math.hypot(camFar.x - lookFar.x, camFar.z - lookFar.z);
  assert.ok(distFar > distNear + 3.0, `Together camera should pull back when separated (${distNear} vs ${distFar})`);

  const avCam = { x: 0, y: 0, z: 0 };
  const avLook = { x: 0, y: 0, z: 0 };
  computeAvatarThirdPersonFrame([2, 0, 3], 0, false, 46, avCam, avLook);
  assert.ok(avCam.y >= 1.5 && avCam.z < 0, 'third-person camera frames behind avatar heading');
});

test('sanitizeMiTuneConfig preserves avatar + First-Person defaults and clamps invalid values', () => {
  const def = sanitizeMiTuneConfig({});
  assert.equal(def.avatar.avatarEnabled, false);
  assert.equal(def.avatar.avatarScale, 1.08);
  assert.equal(def.avatar.hairStyle, 'messy_bob');
  assert.equal(def.avatar.firstPersonEnabled, false);
  assert.equal(def.avatar.firstPersonLookSensitivity, 1.0);
  assert.equal(def.avatar.firstPersonHeadBob, true);

  const clamped = sanitizeMiTuneConfig({
    avatar: {
      avatarEnabled: true,
      coatColor: 'not-a-hex',
      hairStyle: 'ponytail',
      hairColor: '#7A4B32',
      scarfEnabled: false,
      scarfColor: '#d4a253',
      avatarScale: 9.9,
      firstPersonEnabled: true,
      firstPersonLookSensitivity: 9.5,
      firstPersonHeadBob: false,
    },
  });
  assert.equal(clamped.avatar.avatarEnabled, true);
  assert.equal(clamped.avatar.coatColor, DEFAULT_MI_TUNE_CONFIG.avatar.coatColor);
  assert.equal(clamped.avatar.hairStyle, 'ponytail');
  assert.equal(clamped.avatar.hairColor, '#7a4b32');
  assert.equal(clamped.avatar.scarfEnabled, false);
  assert.equal(clamped.avatar.avatarScale, 1.25);
  assert.equal(clamped.avatar.firstPersonEnabled, true);
  assert.equal(clamped.avatar.firstPersonLookSensitivity, 2.2);
  assert.equal(clamped.avatar.firstPersonHeadBob, false);
});

test('facingYawOverride prevents reverse step-back auto-facing and commitAvatarFacingYaw holds orientation in idle', async () => {
  const { commitAvatarFacingYaw } = await import('./userAvatarState');
  const faceMiYaw = Math.atan2(0 - 0, 0 - 1.0); // PI (facing -Z toward Mi at origin)
  const st = makeState({
    x: 0,
    z: 0.65,
    heading: faceMiYaw,
    walkTarget: { x: 0, z: 1.25 }, // moving backward (+Z, away from Mi)
  });

  // Step backward toward +Z while locked to faceMiYaw (-Z)
  for (let i = 0; i < 15; i++) {
    stepAvatarMovement(st, {
      joyX: 0,
      joyY: 0,
      camForwardX: 0,
      camForwardZ: -1,
      camRightX: 1,
      camRightZ: 0,
      dt: 0.033,
      clearingRadius: 30,
      miX: 0,
      miZ: 0,
      colliders: [],
      moveSpeedScale: 1.0,
      avatarScale: 1.08,
      nowMs: 1000 + i * 33,
      minMiDistOverride: 0.56,
      facingYawOverride: faceMiYaw,
    });
  }
  assert.ok(st.z > 0.9, `expected avatar to step backward toward +Z, got z=${st.z}`);
  assert.ok(
    Math.abs(normalizeAngleDelta(st.heading - faceMiYaw)) < 0.05,
    `expected heading to stay locked to faceMiYaw while backing up, got ${st.heading}`,
  );

  // Commit final yaw on exit: clears velocity/target and holds heading across subsequent idle frames
  commitAvatarFacingYaw(st, faceMiYaw, true);
  assert.equal(st.walkTarget, null);
  assert.equal(st.vx, 0);
  assert.equal(st.vz, 0);
  assert.equal(st.speed, 0);

  for (let i = 0; i < 10; i++) {
    stepAvatarMovement(st, {
      joyX: 0,
      joyY: 0,
      camForwardX: 0,
      camForwardZ: -1,
      camRightX: 1,
      camRightZ: 0,
      dt: 0.033,
      clearingRadius: 30,
      miX: 0,
      miZ: 0,
      colliders: [],
      moveSpeedScale: 1.0,
      avatarScale: 1.08,
      nowMs: 2000 + i * 33,
    });
  }
  assert.ok(
    Math.abs(normalizeAngleDelta(st.heading - faceMiYaw)) < 0.01,
    `expected committed heading to hold steady on idle frames, got ${st.heading}`,
  );
});
