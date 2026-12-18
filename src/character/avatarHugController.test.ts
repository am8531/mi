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
