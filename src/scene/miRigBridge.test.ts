import test from 'node:test';
import assert from 'node:assert/strict';
import { MI_EMOTIONS } from '../brain/miEmotions';
import {
  computeNightFactor,
  computeSpeakOpenPulse,
  createEmotionTransitionState,
  getRigZoneHoverLabel,
  mapHairColorToHex,
  mapRigZoneToTouchZone,
  resolveRigFaceChannels,
  resolveTargetRigEmotion,
  selectBestRigHitbox,
  stepEmotionTransition,
} from './miRigBridge';

test('mapRigZoneToTouchZone maps all 5 MiCharacterRig hitbox zones accurately', () => {
  assert.equal(mapRigZoneToTouchZone('head'), 'head');
  assert.equal(mapRigZoneToTouchZone('face'), 'cheek');
  assert.equal(mapRigZoneToTouchZone('beret'), 'beret');
  assert.equal(mapRigZoneToTouchZone('hands'), 'hand');
  assert.equal(mapRigZoneToTouchZone('body'), 'body');
});

test('getRigZoneHoverLabel returns descriptive hover copy for every hitbox zone', () => {
  assert.match(getRigZoneHoverLabel('head'), /pat/i);
  assert.match(getRigZoneHoverLabel('face'), /cheek/i);
  assert.match(getRigZoneHoverLabel('beret'), /beret/i);
  assert.match(getRigZoneHoverLabel('hands'), /hand/i);
  assert.match(getRigZoneHoverLabel('body'), /comfort/i);
});

test('computeSpeakOpenPulse syncs typewriter characters to mouth openness 0..1', () => {
  assert.equal(computeSpeakOpenPulse(false, 'a', 0), 0);
  assert.ok(computeSpeakOpenPulse(true, 'a', 1) > 0.8);
  assert.ok(computeSpeakOpenPulse(true, 'o', 2) > 0.25 && computeSpeakOpenPulse(true, 'o', 2) < 0.5);
  assert.ok(computeSpeakOpenPulse(true, ' ', 3) < 0.1);
});

test('computeNightFactor maps ambientLightLevel cleanly to 0..1', () => {
  assert.equal(computeNightFactor(1.0), 0);
  assert.equal(computeNightFactor(0.82), 0);
  assert.ok(computeNightFactor(0.5) > 0.4 && computeNightFactor(0.5) < 0.6);
  assert.equal(computeNightFactor(0.1), 1);
});

test('mapHairColorToHex resolves all HairColorId values', () => {
  assert.equal(mapHairColorToHex('midnight'), '#363063');
  assert.equal(mapHairColorToHex('honey'), '#968065');
});

test('selectBestRigHitbox skips hidden beret and prioritizes face over overlapping head', () => {
  assert.equal(
    selectBestRigHitbox([
      { zone: 'beret', distance: 2.0, visible: false },
      { zone: 'head', distance: 2.1, visible: true },
      { zone: 'face', distance: 2.15, visible: true },
    ]),
    'face',
  );
  assert.equal(
    selectBestRigHitbox([
      { zone: 'beret', distance: 2.0, visible: true },
      { zone: 'head', distance: 2.08, visible: true },
    ]),
    'beret',
  );
  assert.equal(
    selectBestRigHitbox([
      { zone: 'body', distance: 2.0, visible: true },
      { zone: 'head', distance: 2.8, visible: true },
    ]),
    'body',
  );
});

test('resolveTargetRigEmotion routes all 18 MoE emotions and prioritizes manual override and embodied activities', () => {
  const base = {
    manualOverride: null,
    isNapping: false,
    isDrawing: false,
    isThinking: false,
    isWindingCarousel: false,
    isSwingingNet: false,
    butterflyPerchOnMi: 'none',
    isWalking: false,
    dominantEmotion: 'cozy',
    mood: 'neutral',
  };

  for (const emo of MI_EMOTIONS) {
    assert.equal(resolveTargetRigEmotion({ ...base, dominantEmotion: emo }), emo);
  }

  assert.equal(resolveTargetRigEmotion({ ...base, manualOverride: 'mischievous', isNapping: true }), 'mischievous');
  assert.equal(resolveTargetRigEmotion({ ...base, isNapping: true }), 'sleepy_drowsy');
  assert.equal(resolveTargetRigEmotion({ ...base, butterflyPerchOnMi: 'hand' }), 'curious');
  assert.equal(resolveTargetRigEmotion({ ...base, isDrawing: true }), 'focused');
  assert.equal(resolveTargetRigEmotion({ ...base, isThinking: true }), 'focused');
  assert.equal(resolveTargetRigEmotion({ ...base, isWindingCarousel: true }), 'happy');
  assert.equal(resolveTargetRigEmotion({ ...base, isWalking: true, dominantEmotion: 'cozy' }), 'exploring');
});

test('stepEmotionTransition prevents rapid boundary flicker while snapping urgent and manual emotions immediately', () => {
  const state = createEmotionTransitionState('cozy');

  // Brief 0.1s jitter to curious should NOT flicker immediately
  let res = stepEmotionTransition(state, 'curious', 0.1, false);
  assert.equal(res.emotion, 'cozy');
  assert.equal(res.changed, false);

  // Sustained target for >= 0.26s after dwell transitions cleanly
  res = stepEmotionTransition(state, 'curious', 0.2, false);
  assert.equal(res.emotion, 'curious');
  assert.equal(res.changed, true);

  // Immediately after switching (heldSec = 0), another calm emotion waits for minimum dwell
  res = stepEmotionTransition(state, 'shy', 0.25, false);
  assert.equal(res.emotion, 'curious');

  // Urgent startled reaction snaps immediately with zero lag
  res = stepEmotionTransition(state, 'startled', 0.016, false);
  assert.equal(res.emotion, 'startled');
  assert.equal(res.changed, true);

  // Manual override snaps immediately
  res = stepEmotionTransition(state, 'neutral', 0.016, true);
  assert.equal(res.emotion, 'neutral');
  assert.equal(res.changed, true);
});

test('resolveRigFaceChannels prevents silent mouthOpen leakage and eyeSquintHappy hijacking on non-happy emotions', () => {
  const noisyExpr = {
    eyelidDroop: 0.4,
    eyeSquintHappy: 0.95,
    browTilt: 0.2,
    mouthCurve: 0.3,
    mouthOpen: 0.45, // raw neural rest bias that would otherwise trigger openAmt > 0.16!
    blushIntensity: 0.85,
    blinkRateScale: 1.1,
  };

  // Resting neutral must NEVER leak mouthOpen or high blush hatch lines or happy squint
  const neutralFace = resolveRigFaceChannels({
    emotion: 'neutral',
    manualOverride: false,
    isTypingSpeech: false,
    isNapping: false,
    rawExpr: noisyExpr,
  });
  assert.equal(neutralFace.mouthOpen, 0);
  assert.ok(neutralFace.eyeSquintHappy < 0.86);
  assert.ok(neutralFace.blushIntensity <= 0.68);

  // Curious / shy / smug must never be hijacked into isHappyArc (> 0.86)
  for (const emo of ['curious', 'shy', 'smug', 'mischievous', 'pouty', 'sad', 'confused']) {
    const ch = resolveRigFaceChannels({
      emotion: emo,
      manualOverride: false,
      isTypingSpeech: false,
      isNapping: false,
      rawExpr: noisyExpr,
    });
    assert.equal(ch.mouthOpen, 0);
    assert.ok(ch.eyeSquintHappy < 0.86, `expected eyeSquintHappy < 0.86 for ${emo}`);
  }

  // Happy / tender / joyful_giddy preserve high happy squint
  const happyFace = resolveRigFaceChannels({
    emotion: 'happy',
    manualOverride: false,
    isTypingSpeech: false,
    isNapping: false,
    rawExpr: noisyExpr,
  });
  assert.ok(happyFace.eyeSquintHappy >= 0.9);

  // Manual override isolates cleanly
  const manualFlustered = resolveRigFaceChannels({
    emotion: 'bashful_flustered',
    manualOverride: true,
    isTypingSpeech: false,
    isNapping: false,
    rawExpr: noisyExpr,
  });
  assert.equal(manualFlustered.mouthOpen, 0);
  assert.equal(manualFlustered.eyeSquintHappy, 0);
  assert.ok(manualFlustered.blushIntensity >= 0.78);
});
