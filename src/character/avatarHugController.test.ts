import test from 'node:test';
import assert from 'node:assert/strict';
import {
  HUG_COOLDOWN_MS,
  HUG_NORMAL_EMBRACE_MS,
  HUG_RELEASE_DIST_1P,
  HUG_RELEASE_DIST_3P,
  HUG_RESIST_MS,
  HUG_SOFTEN_EMBRACE_MS,
  HUG_TARGET_DIST_1P,
  HUG_TARGET_DIST_3P,
  createInitialHugState,
  getHugCooldownRemainingMs,
  getRecentHugCount,
  startAvatarHug,
  stepAvatarHugState,
} from './avatarHugController';

const CALM_MOOD = {
  grudgeScore: 0,
  loneliness: 0.2,
  shyness: 0.2,
  isFirstPerson: false,
  isNightOrSleepy: false,
  recentHugCount: 0,
};

test('3rd-Person Hug runs approach -> embrace -> release with safe 0.62m embrace & 0.95m release, single heart burst, and 3.5s cooldown', () => {
  const s = createInitialHugState();
  const startRes = startAvatarHug(s, 1000, CALM_MOOD, 2.4);
  assert.equal(startRes.started, true);
  assert.equal(s.phase, 'approach');

  // Approach step computes avatar target at HUG_TARGET_DIST_3P (0.62m)
  const step1 = stepAvatarHugState(s, {
    nowMs: 1100,
    avatarX: 0,
    avatarZ: 2.4,
    miX: 0,
    miZ: 0,
    isFirstPerson: false,
    joystickMagnitude: 0,
    mood: CALM_MOOD,
  });
  assert.equal(step1.phase, 'approach');
  assert.ok(step1.avatarMoveTarget);
  assert.ok(Math.abs(step1.avatarMoveTarget[1] - HUG_TARGET_DIST_3P) < 0.01);
  assert.ok(step1.miMoveTarget, 'Friendly Mi meets you halfway');

  // Once avatar arrives within hug distance -> transitions to embrace & fires ONE heart burst + dialogue
  const step2 = stepAvatarHugState(s, {
    nowMs: 1800,
    avatarX: 0,
    avatarZ: HUG_TARGET_DIST_3P,
    miX: 0,
    miZ: 0,
    isFirstPerson: false,
    joystickMagnitude: 0,
    mood: CALM_MOOD,
  });
  assert.equal(step2.phase, 'embrace');
  assert.equal(step2.fireHeartBurstNow, true);
  assert.equal(step2.fireHugReactionNow, true);
  assert.equal(step2.hudLabel, 'Hugging you');

  // Second frame of embrace must NOT fire another heart burst
  const step3 = stepAvatarHugState(s, {
    nowMs: 2500,
    avatarX: 0,
    avatarZ: HUG_TARGET_DIST_3P,
    miX: 0,
    miZ: 0,
    isFirstPerson: false,
    joystickMagnitude: 0,
    mood: CALM_MOOD,
  });
  assert.equal(step3.phase, 'embrace');
  assert.equal(step3.fireHeartBurstNow, false);
  assert.equal(step3.fireHugReactionNow, false);

  // After full embrace duration -> release back to 0.95m & enforce 3.5s cooldown
  const releaseTime = 1800 + HUG_NORMAL_EMBRACE_MS + 10;
  const step4 = stepAvatarHugState(s, {
    nowMs: releaseTime,
    avatarX: 0,
    avatarZ: HUG_TARGET_DIST_3P,
    miX: 0,
    miZ: 0,
    isFirstPerson: false,
    joystickMagnitude: 0,
    mood: CALM_MOOD,
  });
  assert.equal(step4.phase, 'release');
  assert.equal(step4.fireAfterglowNow, true);
  assert.ok(step4.avatarMoveTarget);
  assert.ok(Math.abs(step4.avatarMoveTarget[1] - HUG_RELEASE_DIST_3P) < 0.01);

  // Finish release
  const step5 = stepAvatarHugState(s, {
    nowMs: releaseTime + 1000,
    avatarX: 0,
    avatarZ: HUG_RELEASE_DIST_3P,
    miX: 0,
    miZ: 0,
    isFirstPerson: false,
    joystickMagnitude: 0,
    mood: CALM_MOOD,
  });
  assert.equal(step5.phase, 'none');
  assert.equal(getRecentHugCount(s, releaseTime + 1000), 1);
  assert.ok(getHugCooldownRemainingMs(s, releaseTime + 1000) > 0);
  const blocked = startAvatarHug(s, releaseTime + 1000, CALM_MOOD, 0.8);
  assert.equal(blocked.started, false);
  assert.equal(blocked.reason, 'cooldown');

  // After 3.5s cooldown elapses -> second hug works and sees recentHugCount === 1
  const secondStart = startAvatarHug(s, releaseTime + HUG_COOLDOWN_MS + 50, CALM_MOOD, 0.75);
  assert.equal(secondStart.started, true);
  assert.equal(s.recentHugCount, 1);
});

test('1st-Person POV Hug keeps safe 0.76m non-clipping distance and releases to 1.25m', () => {
  const s = createInitialHugState();
  const fpMood = { ...CALM_MOOD, isFirstPerson: true };
  startAvatarHug(s, 1000, fpMood, 2.0);
  const approach = stepAvatarHugState(s, {
    nowMs: 1100,
    avatarX: 0,
    avatarZ: 2.0,
    miX: 0,
    miZ: 0,
    isFirstPerson: true,
    joystickMagnitude: 0,
    mood: fpMood,
  });
  assert.ok(approach.avatarMoveTarget);
  assert.ok(Math.abs(approach.avatarMoveTarget[1] - HUG_TARGET_DIST_1P) < 0.01);

  const embrace = stepAvatarHugState(s, {
    nowMs: 1600,
    avatarX: 0,
    avatarZ: HUG_TARGET_DIST_1P,
    miX: 0,
    miZ: 0,
    isFirstPerson: true,
    joystickMagnitude: 0,
    mood: fpMood,
  });
  assert.equal(embrace.phase, 'embrace');
  assert.equal(embrace.hudLabel, 'Blushing in your arms');

  const release = stepAvatarHugState(s, {
    nowMs: 1600 + HUG_NORMAL_EMBRACE_MS + 5,
    avatarX: 0,
    avatarZ: HUG_TARGET_DIST_1P,
    miX: 0,
    miZ: 0,
    isFirstPerson: true,
    joystickMagnitude: 0,
    mood: fpMood,
  });
  assert.equal(release.phase, 'release');
  assert.ok(release.avatarMoveTarget);
  assert.ok(Math.abs(release.avatarMoveTarget[1] - HUG_RELEASE_DIST_1P) < 0.01);
});

test('Grudge Hug resists stubbornly for 1.0s without hearts, then softens grudge and emits one heart burst', () => {
  const s = createInitialHugState();
  const grudgeMood = { ...CALM_MOOD, grudgeScore: 0.72 };
  startAvatarHug(s, 1000, grudgeMood, 1.8);

  const approach = stepAvatarHugState(s, {
    nowMs: 1100,
    avatarX: 0,
    avatarZ: 1.8,
    miX: 0,
    miZ: 0,
    isFirstPerson: false,
    joystickMagnitude: 0,
    mood: grudgeMood,
  });
  assert.equal(approach.miMoveTarget, null, 'Grudging Mi stands stubbornly in place');

  const resist = stepAvatarHugState(s, {
    nowMs: 1500,
    avatarX: 0,
    avatarZ: HUG_TARGET_DIST_3P,
    miX: 0,
    miZ: 0,
    isFirstPerson: false,
    joystickMagnitude: 0,
    mood: grudgeMood,
  });
  assert.equal(resist.phase, 'embrace_resist');
  assert.equal(resist.miEmbraceBlend, 0);
  assert.equal(resist.fireHeartBurstNow, false);
  assert.equal(resist.fireHugReactionNow, true);

  // After 1.0s resist -> softens into embrace and fires ONE heart burst + grudge soften event
  const soften = stepAvatarHugState(s, {
    nowMs: 1500 + HUG_RESIST_MS + 10,
    avatarX: 0,
    avatarZ: HUG_TARGET_DIST_3P,
    miX: 0,
    miZ: 0,
    isFirstPerson: false,
    joystickMagnitude: 0,
    mood: grudgeMood,
  });
  assert.equal(soften.phase, 'embrace');
  assert.equal(soften.fireGrudgeSoftenNow, true);
  assert.equal(soften.fireHeartBurstNow, true);
  assert.equal(soften.hudLabel, 'Softening in your hug');

  // Releases after softened embrace duration
  const release = stepAvatarHugState(s, {
    nowMs: 1500 + HUG_RESIST_MS + 10 + HUG_SOFTEN_EMBRACE_MS + 10,
    avatarX: 0,
    avatarZ: HUG_TARGET_DIST_3P,
    miX: 0,
    miZ: 0,
    isFirstPerson: false,
    joystickMagnitude: 0,
    mood: grudgeMood,
  });
  assert.equal(release.phase, 'release');
});

test('Joystick push cancels active Hug immediately without getting stuck', () => {
  const s = createInitialHugState();
  startAvatarHug(s, 1000, CALM_MOOD, 0.7);
  assert.equal(s.phase, 'embrace');

  const cancelled = stepAvatarHugState(s, {
    nowMs: 1400,
    avatarX: 0,
    avatarZ: 0.7,
    miX: 0,
    miZ: 0,
    isFirstPerson: false,
    joystickMagnitude: 0.5,
    mood: CALM_MOOD,
  });
  assert.equal(cancelled.cancelledByJoystick, true);
  assert.equal(cancelled.phase, 'none');
  assert.equal(s.phase, 'none');
});

test('Post-hug step-back separation keeps avatar facing Mi and commits face-Mi yaw cleanly on hug exit', async () => {
  const {
    commitAvatarFacingYaw,
    normalizeAngleDelta,
    stepAvatarMovement,
  } = await import('./userAvatarState');

  // Position Mi at (1.5, -1.0) and avatar off-axis so face-Mi yaw is non-zero & distinct from pre-hug yaw (0.2)
  const miX = 1.5;
  const miZ = -1.0;
  const startAngle = 0.65; // avatar starts in +X/+Z direction from Mi
  const avatarState = {
    active: true,
    firstPerson: false,
    fpYaw: 0.2,
    fpPitch: 0,
    fpEyeY: 1.06,
    fpBobPhase: 0,
    x: miX + Math.sin(startAngle) * HUG_TARGET_DIST_3P,
    y: 0,
    z: miZ + Math.cos(startAngle) * HUG_TARGET_DIST_3P,
    heading: 0.2, // deliberately different pre-hug yaw
    speed: 0,
    vx: 0,
    vz: 0,
    posture: 'idle' as const,
    sitSurface: 'none' as const,
    sitStartedAt: 0,
    waveUntil: 0,
    waveSeq: 0,
    activeGesture: 'none' as const,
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
    walkTarget: null as { x: number; z: number } | null,
    headPos: [0, 1.19, 0] as [number, number, number],
    spawnRingSeq: 1,
    spawnRingPos: [0, 0.02, 0] as [number, number, number],
    lastBallKickAt: 0,
    lastBallKickSeq: 0,
  };

  const hug = createInitialHugState();
  startAvatarHug(hug, 1000, CALM_MOOD, HUG_TARGET_DIST_3P);
  assert.equal(hug.phase, 'embrace');

  const expectedFaceMiYaw = Math.atan2(miX - avatarState.x, miZ - avatarState.z);
  const expectedMiFaceAvatarYaw = Math.atan2(avatarState.x - miX, avatarState.z - miZ);

  // Run embrace frames so avatar converges to face Mi
  let now = 1000;
  for (let i = 0; i < 40; i++) {
    now += 33;
    const out = stepAvatarHugState(hug, {
      nowMs: now,
      avatarX: avatarState.x,
      avatarZ: avatarState.z,
      miX,
      miZ,
      isFirstPerson: false,
      joystickMagnitude: 0,
      mood: CALM_MOOD,
    });
    assert.ok(out.avatarFacingYawOverride !== null);
    stepAvatarMovement(avatarState, {
      joyX: 0,
      joyY: 0,
      camForwardX: 0,
      camForwardZ: -1,
      camRightX: 1,
      camRightZ: 0,
      dt: 0.033,
      clearingRadius: 30,
      miX,
      miZ,
      colliders: [],
      moveSpeedScale: 1,
      avatarScale: 1.08,
      nowMs: now,
      minMiDistOverride: out.collisionDistOverride,
      facingYawOverride: out.avatarFacingYawOverride,
    });
  }

  // Trigger release phase (step-back away from Mi)
  now = 1000 + HUG_NORMAL_EMBRACE_MS + 40;
  let sawStepBackMovement = false;
  let sawCommitOnExit = false;
  let finalCommittedMiYaw: number | null = null;

  for (let i = 0; i < 45; i++) {
    now += 33;
    const out = stepAvatarHugState(hug, {
      nowMs: now,
      avatarX: avatarState.x,
      avatarZ: avatarState.z,
      miX,
      miZ,
      isFirstPerson: false,
      joystickMagnitude: 0,
      mood: CALM_MOOD,
    });

    if (out.phase === 'release') {
      avatarState.walkTarget = out.avatarMoveTarget
        ? { x: out.avatarMoveTarget[0], z: out.avatarMoveTarget[1] }
        : null;
      assert.ok(out.avatarFacingYawOverride !== null, 'release must override avatar facing toward Mi');
      assert.ok(out.miFacingYawOverride !== null, 'release must keep Mi facing avatar');

      const moveRes = stepAvatarMovement(avatarState, {
        joyX: 0,
        joyY: 0,
        camForwardX: 0,
        camForwardZ: -1,
        camRightX: 1,
        camRightZ: 0,
        dt: 0.033,
        clearingRadius: 30,
        miX,
        miZ,
        colliders: [],
        moveSpeedScale: 1,
        avatarScale: 1.08,
        nowMs: now,
        minMiDistOverride: out.collisionDistOverride,
        facingYawOverride: out.avatarFacingYawOverride,
      });

      if (moveRes.moving) {
        sawStepBackMovement = true;
      }

      const liveFaceMiYaw = Math.atan2(miX - avatarState.x, miZ - avatarState.z);
      const yawErr = Math.abs(normalizeAngleDelta(avatarState.heading - liveFaceMiYaw));
      assert.ok(
        yawErr < 0.08,
        `avatar must stay facing Mi during step-back release (err=${yawErr.toFixed(3)} rad)`,
      );
    } else if (out.phase === 'none' && out.commitFacingOnExit) {
      sawCommitOnExit = true;
      finalCommittedMiYaw = out.miFacingYawOverride;
      commitAvatarFacingYaw(avatarState, out.avatarFacingYawOverride!, true);
      break;
    }
  }

  assert.equal(sawStepBackMovement, true, 'expected avatar to actually step backward during release');
  assert.equal(sawCommitOnExit, true, 'expected commitFacingOnExit on release -> none transition');
  assert.ok(finalCommittedMiYaw !== null);
  assert.ok(
    Math.abs(normalizeAngleDelta(finalCommittedMiYaw - expectedMiFaceAvatarYaw)) < 0.1,
    'Mi exit yaw must remain facing user avatar',
  );

  // Simulate 15 idle frames immediately after hug finishes with zero player input:
  // avatar must preserve face-Mi yaw and NOT snap back to pre-hug yaw (0.2) or flip ~180 deg!
  for (let i = 0; i < 15; i++) {
    now += 33;
    stepAvatarMovement(avatarState, {
      joyX: 0,
      joyY: 0,
      camForwardX: 0,
      camForwardZ: -1,
      camRightX: 1,
      camRightZ: 0,
      dt: 0.033,
      clearingRadius: 30,
      miX,
      miZ,
      colliders: [],
      moveSpeedScale: 1,
      avatarScale: 1.08,
      nowMs: now,
    });
    const postHugErr = Math.abs(normalizeAngleDelta(avatarState.heading - expectedFaceMiYaw));
    assert.ok(
      postHugErr < 0.08,
      `post-hug idle frame ${i} must preserve face-Mi yaw (err=${postHugErr.toFixed(3)} rad)`,
    );
  }
  assert.equal(avatarState.walkTarget, null);
  assert.equal(avatarState.posture, 'idle');
});
