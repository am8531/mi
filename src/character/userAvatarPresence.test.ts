import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeUserAvatarPresenceSnapshot,
  formatAvatarPresenceForLlm,
  resolveSocialThoughtLabel,
} from './userAvatarPresence';

test('computeUserAvatarPresenceSnapshot accurately detects 1st-Person direct eye contact', () => {
  const snap = computeUserAvatarPresenceSnapshot({
    avatarActive: true,
    avatarX: 0,
    avatarZ: 1.8,
    avatarFacingYaw: Math.PI, // facing -Z toward Mi at (0, 0)
    avatarSpeed: 0,
    isUserSitting: false,
    isFirstPerson: true,
    fpYaw: Math.PI,
    miX: 0,
    miZ: 0,
    miFacingYaw: 0, // facing +Z toward user at (0, 1.8)
    miGazeAtUser: true,
    isMiSitting: false,
    isMiMoving: false,
    activeUserGesture: 'idle',
    hugPhase: 'none',
    hugHudLabel: '',
    sharedPropNearby: null,
    followMeActive: false,
    isMiDrawing: false,
    isNightSky: false,
    recentHugCount: 0,
    lastHugAtMs: 0,
    nowMs: 5000,
  });

  assert.equal(snap.active, true);
  assert.equal(snap.distanceToMi, 1.8);
  assert.equal(snap.isUserLookingAtMi, true);
  assert.equal(snap.isMiLookingAtUser, true);

  const thought = resolveSocialThoughtLabel(snap, { grudgeScore: 0, shyness: 0.3 });
  assert.ok(thought);
  assert.equal(thought.label, 'Making eye contact');

  const llmLine = formatAvatarPresenceForLlm(snap, 5000);
  assert.ok(llmLine);
  assert.match(llmLine, /1st-person eye-level POV/);
  assert.match(llmLine, /holding direct eye contact/);
});

test('resolveSocialThoughtLabel prioritizes Hug, Grudge sideways glance, Walking alongside, and Sitting beside you', () => {
  const base = computeUserAvatarPresenceSnapshot({
    avatarActive: true,
    avatarX: 0,
    avatarZ: 2.0,
    avatarFacingYaw: Math.PI,
    avatarSpeed: 0,
    isUserSitting: false,
    isFirstPerson: false,
    fpYaw: Math.PI,
    miX: 0,
    miZ: 0,
    miFacingYaw: 0,
    miGazeAtUser: true,
    isMiSitting: false,
    isMiMoving: false,
    activeUserGesture: 'idle',
    hugPhase: 'none',
    hugHudLabel: '',
    sharedPropNearby: null,
    followMeActive: false,
    isMiDrawing: false,
    isNightSky: false,
    recentHugCount: 0,
    lastHugAtMs: 0,
    nowMs: 5000,
  });

  assert.equal(resolveSocialThoughtLabel(base, { grudgeScore: 0 })?.label, 'Looking at you');
  assert.equal(resolveSocialThoughtLabel(base, { grudgeScore: 0.65 })?.label, 'Glancing at you sideways');

  const hugging = { ...base, hugPhase: 'embrace' as const, hugHudLabel: 'Hugging you' };
  assert.equal(resolveSocialThoughtLabel(hugging, { grudgeScore: 0 })?.label, 'Hugging you');

  const sittingBoth = { ...base, isUserSitting: true, isMiSitting: true };
  assert.equal(resolveSocialThoughtLabel(sittingBoth, { grudgeScore: 0 })?.label, 'Sitting beside you');

  const walkingBoth = { ...base, isUserMoving: true, isMiMoving: true, followMeActive: true };
  assert.equal(resolveSocialThoughtLabel(walkingBoth, { grudgeScore: 0 })?.label, 'Walking alongside you');

  const drawingWatch = { ...base, isMiDrawing: true, distanceToMi: 2.1 };
  assert.equal(resolveSocialThoughtLabel(drawingWatch, { grudgeScore: 0 })?.label, 'Watching you look at her sketch');
});

test('formatAvatarPresenceForLlm includes recent hug memory within 90s', () => {
  const snap = computeUserAvatarPresenceSnapshot({
    avatarActive: true,
    avatarX: 0,
    avatarZ: 1.5,
    avatarFacingYaw: Math.PI,
    avatarSpeed: 0,
    isUserSitting: false,
    isFirstPerson: false,
    fpYaw: Math.PI,
    miX: 0,
    miZ: 0,
    miFacingYaw: 0,
    miGazeAtUser: true,
    isMiSitting: false,
    isMiMoving: false,
    activeUserGesture: 'idle',
    hugPhase: 'none',
    hugHudLabel: '',
    sharedPropNearby: 'picnic',
    followMeActive: true,
    isMiDrawing: false,
    isNightSky: false,
    recentHugCount: 1,
    lastHugAtMs: 10_000,
    nowMs: 25_000,
  });

  const line = formatAvatarPresenceForLlm(snap, 25_000);
  assert.ok(line);
  assert.match(line, /just shared a warm hug 15s ago/);
  assert.match(line, /Follow-Me is ON/);
  assert.match(line, /near the picnic/);
});
