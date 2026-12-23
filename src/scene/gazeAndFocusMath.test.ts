import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BASE_BLINK_DURATION_SEC,
  BODY_FOLLOW_YAW_THRESHOLD_RAD,
  CAMERA_ORBIT_NOTICE_HOLD_SEC,
  GAZE_LINGER_HOLD_SEC,
  HEAD_PITCH_MAX_RAD,
  HEAD_PITCH_MIN_RAD,
  HEAD_YAW_CLAMP_RAD,
  POINT_FOCUS_RETICLE_RADIUS,
  SHY_AVERT_CHIN_DIP_RAD,
  SHY_AVERT_YAW_RAD,
  SLEEPY_BLINK_DURATION_MULT,
  computeInkStrokeCentroidNormalized,
  computeLocalHeadLookAngles,
  computeRasterInkCentroidNormalized,
  createBlinkCadenceState,
  createEyesFirstGazeState,
  createGazeContinuityState,
  createShyGazeAversionState,
  fillParabolicSightlinePoints,
  hasActiveCanvasInk,
  mapEaselCanvasNormalizedToWorld,
  mapFloorCanvasNormalizedToWorld,
  resolveEffectiveCircadianHour,
  resolveFocusIndicatorState,
  resolveLanternGlowFactor,
  stepBlinkCadence,
  stepEyesFirstGaze,
  stepGazeContinuity,
  stepShyGazeAversion,
  type BlinkCadenceOutput,
  type ShyGazeAversionOutput,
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

test('resolveFocusIndicatorState strictly hides when show3DFocus is false and matches prop/point radius when true', () => {
  const out = {
    visible: false,
    groundX: 0,
    groundZ: 0,
    targetX: 0,
    targetY: 0,
    targetZ: 0,
    radius: 0,
  };

  // Toggle OFF -> always hidden even with a focus target
  resolveFocusIndicatorState(
    {
      show3DFocus: false,
      drawMode: false,
      focusTargetPos: [2.35, 0, -3.25],
      focusTargetLookHeight: 0.72,
      focusTargetFootprintRadius: 0.88,
      isPointTarget: false,
      activeGazeWorldTarget: [2.35, 0.72, -3.25],
    },
    out,
  );
  assert.equal(out.visible, false);

  // Toggle ON on a discrete prop -> uses cached footprint radius
  resolveFocusIndicatorState(
    {
      show3DFocus: true,
      drawMode: false,
      focusTargetPos: [2.35, 0, -3.25],
      focusTargetLookHeight: 0.72,
      focusTargetFootprintRadius: 0.88,
      isPointTarget: false,
      activeGazeWorldTarget: null,
    },
    out,
  );
  assert.equal(out.visible, true);
  assert.equal(out.groundX, 2.35);
  assert.equal(out.groundZ, -3.25);
  assert.equal(out.targetY, 0.72);
  assert.equal(out.radius, 0.88);

  // Toggle ON on a point target -> uses 0.28 point radius
  resolveFocusIndicatorState(
    {
      show3DFocus: true,
      drawMode: false,
      focusTargetPos: [1.0, 0, 1.0],
      focusTargetLookHeight: 0.3,
      focusTargetFootprintRadius: 0.9,
      isPointTarget: true,
      activeGazeWorldTarget: null,
    },
    out,
  );
  assert.equal(out.visible, true);
  assert.equal(out.radius, POINT_FOCUS_RETICLE_RADIUS);

  // Toggle ON with no discrete prop -> falls back to live gaze world target at 0.28 radius
  resolveFocusIndicatorState(
    {
      show3DFocus: true,
      drawMode: false,
      focusTargetPos: null,
      focusTargetLookHeight: 0.5,
      focusTargetFootprintRadius: 0.5,
      isPointTarget: false,
      activeGazeWorldTarget: [-1.5, 0.8, 0.4],
    },
    out,
  );
  assert.equal(out.visible, true);
  assert.equal(out.targetX, -1.5);
  assert.equal(out.radius, POINT_FOCUS_RETICLE_RADIUS);
});

test('fillParabolicSightlinePoints builds a clean arched curve from head origin to focus target in place', () => {
  const segs = 16;
  const buf = new Float32Array((segs + 1) * 3);
  const count = fillParabolicSightlinePoints(0, 1.05, 0, 3.0, 0.65, -2.0, buf, segs);
  assert.equal(count, segs + 1);
  // Start point matches origin
  assert.ok(Math.abs(buf[0] - 0) < 1e-5);
  assert.ok(Math.abs(buf[1] - 1.05) < 1e-5);
  assert.ok(Math.abs(buf[2] - 0) < 1e-5);
  // End point matches target
  const last = segs * 3;
  assert.ok(Math.abs(buf[last] - 3.0) < 1e-5);
  assert.ok(Math.abs(buf[last + 1] - 0.65) < 1e-5);
  assert.ok(Math.abs(buf[last + 2] - -2.0) < 1e-5);
  // Midpoint arches cleanly above linear midpoint (0.85)
  const mid = (segs / 2) * 3;
  assert.ok(buf[mid + 1] > 0.85 + 0.05);
});

test('resolveLanternGlowFactor and resolveEffectiveCircadianHour honor all toggle modes', () => {
  assert.equal(resolveLanternGlowFactor('on', false, 0.0), 1.0);
  assert.equal(resolveLanternGlowFactor('off', true, 1.0), 0.0);
  assert.equal(resolveLanternGlowFactor('auto', true, 0.1), 1.0);
  assert.equal(resolveLanternGlowFactor('auto', false, 0.42), 0.42);

  assert.equal(resolveEffectiveCircadianHour(21.5, null), 21.5);
  assert.equal(resolveEffectiveCircadianHour(21.5, 0), 6.5);
  assert.equal(resolveEffectiveCircadianHour(21.5, 1), 13.0);
});

test('stepEyesFirstGaze leads head yaw by ~120-180ms while torso trails slowly behind', () => {
  const state = createEyesFirstGazeState();
  const out = {
    eyeYaw: 0,
    eyePitch: 0,
    headYaw: 0,
    headPitch: 0,
    torsoYaw: 0,
    eyeGazeX: 0,
    eyeGazeY: 0,
  };

  // Step 80ms toward a 0.65 rad target: eyes should have moved significantly further than head, and torso barely started
  for (let i = 0; i < 5; i++) {
    stepEyesFirstGaze(state, 0.65, 0.1, 0.016, 1, 1, 0, 0, out);
  }
  assert.ok(out.eyeYaw > out.headYaw + 0.12, `expected eyeYaw (${out.eyeYaw}) to lead headYaw (${out.headYaw})`);
  assert.ok(out.headYaw > out.torsoYaw, `expected headYaw (${out.headYaw}) to lead torsoYaw (${out.torsoYaw})`);
  assert.ok(out.eyeGazeX > 0.35, `expected strong leading eyeGazeX, got ${out.eyeGazeX}`);

  // After 1.2s, both eye and head converge smoothly to target
  for (let i = 0; i < 75; i++) {
    stepEyesFirstGaze(state, 0.65, 0.1, 0.016, 1, 1, 0, 0, out);
  }
  assert.ok(Math.abs(out.eyeYaw - 0.65) < 0.02);
  assert.ok(Math.abs(out.headYaw - 0.65) < 0.03);
});

test('stepShyGazeAversion triggers on sustained close stare (<= 2.2m), transitions watching -> avert -> peek_back -> watching, and respects active chat expressions', () => {
  const state = createShyGazeAversionState(0.5); // base threshold 3.1s
  const out: ShyGazeAversionOutput = {
    phase: 'watching',
    eyeYawOffsetRad: 0,
    eyePitchOffsetRad: 0,
    chinDipPitchRad: 0,
    shoulderTuck: 0,
    requestShyMicroExpression: false,
  };
  const fixedRng = () => 0.5; // avert 1.9s, peek_back 0.95s

  // Far away (3.5m) never triggers shy aversion
  for (let i = 0; i < 60; i++) {
    stepShyGazeAversion(
      state,
      {
        dt: 0.1,
        userDistM: 3.5,
        userInFront: true,
        isIdleStanding: true,
        isWalking: false,
        isHugging: false,
        shyness: 0.8,
        isBlushing: true,
        hasActiveChatReaction: false,
        rng: fixedRng,
      },
      out,
    );
  }
  assert.equal(out.phase, 'watching');

  // Sustained close stare (1.5m) while blushing triggers avert within 2.4-3.0s
  let sawAvert = false;
  let sawPeekBack = false;
  let returnedToWatching = false;
  for (let i = 0; i < 90; i++) {
    const res = stepShyGazeAversion(
      state,
      {
        dt: 0.1,
        userDistM: 1.5,
        userInFront: true,
        isIdleStanding: true,
        isWalking: false,
        isHugging: false,
        shyness: 0.7,
        isBlushing: true,
        hasActiveChatReaction: false,
        rng: fixedRng,
      },
      out,
    );
    if (res.phase === 'avert') {
      sawAvert = true;
      if (state.phaseElapsedSec >= 0.3) {
        assert.ok(Math.abs(Math.abs(res.eyeYawOffsetRad) - SHY_AVERT_YAW_RAD) < 0.02);
        assert.ok(Math.abs(res.chinDipPitchRad - SHY_AVERT_CHIN_DIP_RAD) < 0.01);
        assert.equal(res.requestShyMicroExpression, true);
      }
    } else if (sawAvert && res.phase === 'peek_back') {
      sawPeekBack = true;
      assert.equal(res.eyeYawOffsetRad, 0);
    } else if (sawPeekBack && res.phase === 'watching') {
      returnedToWatching = true;
      break;
    }
  }
  assert.equal(sawAvert, true, 'expected shy avert phase');
  assert.equal(sawPeekBack, true, 'expected peek_back phase');
  assert.equal(returnedToWatching, true, 'expected clean return to watching');

  // Active chat reaction suppresses shy micro-expression override
  const chatState = createShyGazeAversionState(0.0);
  for (let i = 0; i < 30; i++) {
    stepShyGazeAversion(
      chatState,
      {
        dt: 0.1,
        userDistM: 1.4,
        userInFront: true,
        isIdleStanding: true,
        isWalking: false,
        isHugging: false,
        shyness: 0.9,
        isBlushing: true,
        hasActiveChatReaction: true,
        rng: fixedRng,
      },
      out,
    );
  }
  assert.equal(out.phase, 'avert');
  assert.equal(out.requestShyMicroExpression, false);
});

test('stepBlinkCadence triggers natural blink on gaze shift > 25 deg, uses jittered intervals, and slows 1.4x in sleepy/lonely/twilight', () => {
  const state = createBlinkCadenceState(4.5);
  const out: BlinkCadenceOutput = {
    blinkAmount: 0,
    phase: 'open',
    triggeredByGazeShift: false,
    isDoubleBlink: false,
    blinkDurationSec: BASE_BLINK_DURATION_SEC,
  };

  // Seed initial gaze at 0 rad
  stepBlinkCadence(
    state,
    {
      dt: 0.016,
      targetYawRad: 0,
      targetPitchRad: 0,
      isSleepyOrLonelyOrTwilight: false,
      isCuriousOrStartled: false,
      isNapping: false,
      rng: () => 0.8,
    },
    out,
  );
  assert.equal(out.triggeredByGazeShift, false);

  // Jump gaze by 35 degrees (~0.61 rad > 25 deg) -> immediate saccade-coupled blink
  stepBlinkCadence(
    state,
    {
      dt: 0.016,
      targetYawRad: 0.61,
      targetPitchRad: 0,
      isSleepyOrLonelyOrTwilight: false,
      isCuriousOrStartled: false,
      isNapping: false,
      rng: () => 0.8,
    },
    out,
  );
  assert.equal(out.triggeredByGazeShift, true);
  assert.ok(out.blinkAmount > 0);
  assert.ok(state.nextBlinkInSec >= 2.4 && state.nextBlinkInSec <= 5.8);

  // Sleepy/lonely/twilight blink duration is 1.4x slower
  const sleepyState = createBlinkCadenceState(2.4);
  stepBlinkCadence(
    sleepyState,
    {
      dt: 0.016,
      targetYawRad: 0,
      targetPitchRad: 0,
      isSleepyOrLonelyOrTwilight: true,
      isCuriousOrStartled: false,
      isNapping: false,
      rng: () => 0.5,
    },
    out,
  );
  stepBlinkCadence(
    sleepyState,
    {
      dt: 0.016,
      targetYawRad: 0.65,
      targetPitchRad: 0,
      isSleepyOrLonelyOrTwilight: true,
      isCuriousOrStartled: false,
      isNapping: false,
      rng: () => 0.5,
    },
    out,
  );
  assert.ok(
    Math.abs(out.blinkDurationSec - BASE_BLINK_DURATION_SEC * SLEEPY_BLINK_DURATION_MULT) < 1e-5,
  );
});

test('stepGazeContinuity lingers calmly after focus release and glances toward deliberate camera orbits', () => {
  const state = createGazeContinuityState();
  const focusPos: [number, number, number] = [2.2, 0.85, -1.4];
  const camPos: [number, number, number] = [0, 1.3, 4.0];

  // Focus on an explicit object with linger enabled
  const focused = stepGazeContinuity(state, {
    dt: 0.05,
    cameraAzimuthRad: 0,
    cameraPos: camPos,
    canNoticeCameraOrbit: true,
    explicitTarget: focusPos,
    explicitTilt: 0.12,
    shouldLingerOnRelease: true,
  });
  assert.deepEqual(focused.target, focusPos);
  assert.equal(focused.isLingering, false);

  // Release explicit target -> lingers cleanly on focusPos for ~GAZE_LINGER_HOLD_SEC
  const lingering = stepGazeContinuity(state, {
    dt: 0.35,
    cameraAzimuthRad: 0,
    cameraPos: camPos,
    canNoticeCameraOrbit: true,
    explicitTarget: null,
    explicitTilt: 0,
    shouldLingerOnRelease: false,
  });
  assert.equal(lingering.isLingering, true);
  assert.deepEqual(lingering.target, focusPos);

  // Advance past GAZE_LINGER_HOLD_SEC -> releases smoothly to null
  let released = lingering;
  for (let i = 0; i < 12; i++) {
    released = stepGazeContinuity(state, {
      dt: 0.1,
      cameraAzimuthRad: 0,
      cameraPos: camPos,
      canNoticeCameraOrbit: true,
      explicitTarget: null,
      explicitTilt: 0,
      shouldLingerOnRelease: false,
    });
  }
  assert.ok(GAZE_LINGER_HOLD_SEC >= 1.0);
  assert.equal(released.target, null);

  // Deliberate camera orbit (> 17 deg) while calm idle triggers camera notice glance
  const movedCamPos: [number, number, number] = [2.4, 1.35, 3.2];
  const noticed = stepGazeContinuity(state, {
    dt: 0.05,
    cameraAzimuthRad: 0.45,
    cameraPos: movedCamPos,
    canNoticeCameraOrbit: true,
    explicitTarget: null,
    explicitTilt: 0,
    shouldLingerOnRelease: false,
  });
  assert.equal(noticed.isNoticingCamera, true);
  assert.deepEqual(noticed.target, movedCamPos);

  // Eventually settles cleanly after CAMERA_ORBIT_NOTICE_HOLD_SEC
  let settled = noticed;
  const steps = Math.ceil(CAMERA_ORBIT_NOTICE_HOLD_SEC / 0.1) + 2;
  for (let i = 0; i < steps; i++) {
    settled = stepGazeContinuity(state, {
      dt: 0.1,
      cameraAzimuthRad: 0.45,
      cameraPos: movedCamPos,
      canNoticeCameraOrbit: true,
      explicitTarget: null,
      explicitTilt: 0,
      shouldLingerOnRelease: false,
    });
  }
  assert.equal(settled.isNoticingCamera, false);
  assert.equal(settled.target, null);
});
