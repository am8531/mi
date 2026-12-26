import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createBallRecoilState,
  createListeningBodyState,
  createSnowflakeCatchState,
  stepBallProximityRecoil,
  stepListeningBodyLanguage,
  stepSnowflakeCatchGesture,
} from './yumiSpringRig';

test('Phase 4 zero-GC embodied motion helpers (listening, snowflake catch, ball recoil) evolve smoothly', () => {
  // 1. Listening body language leans in & slows blink while user types
  const listenSt = createListeningBodyState();
  const listenOut = {
    blend: 0,
    leanFwdRad: 0,
    nodPitchRad: 0,
    handClaspHeight: 0,
    handSpreadDelta: 0,
    blinkRateScale: 1,
  };
  for (let i = 0; i < 30; i += 1) {
    stepListeningBodyLanguage(listenSt, true, 1000, 1100 + i * 16, false, 0.016, listenOut);
  }
  assert.ok(listenOut.blend > 0.5, `expected listening blend > 0.5, got ${listenOut.blend}`);
  assert.ok(listenOut.leanFwdRad > 0.015);
  assert.ok(listenOut.blinkRateScale < 0.9);

  // 2. Snowflake catch gesture activates after cooldown in winter & raises hand
  const snowSt = createSnowflakeCatchState(0.05);
  const snowOut = {
    blend: 0,
    headPitchUpRad: 0,
    headRollRad: 0,
    handHeightOffset: 0,
    handAsymmetry: 0,
  };
  for (let i = 0; i < 40; i += 1) {
    stepSnowflakeCatchGesture(snowSt, true, 0.032, snowOut);
  }
  assert.ok(snowOut.blend > 0.3, `expected snow catch blend > 0.3, got ${snowOut.blend}`);
  assert.ok(snowOut.headPitchUpRad < -0.05);
  assert.ok(snowOut.handHeightOffset > 0.02);

  // 3. Fast ball passing near feet triggers recoil once then respects 6s cooldown
  const recoilSt = createBallRecoilState();
  const recoilOut = { justTriggered: false, blend: 0, pitchDownRad: 0, hopBoost: 0 };
  stepBallProximityRecoil(recoilSt, 0, 0, 1.5, 0, false, 10_000, 0.016, recoilOut);
  assert.equal(recoilOut.justTriggered, false);
  stepBallProximityRecoil(recoilSt, 0, 0, 0.8, 0, false, 10_016, 0.016, recoilOut);
  assert.equal(recoilOut.justTriggered, true);
  assert.ok(recoilOut.hopBoost > 0);
  // Immediately next frame does NOT re-trigger due to 6s cooldown
  stepBallProximityRecoil(recoilSt, 0, 0, 0.5, 0, false, 10_032, 0.016, recoilOut);
  assert.equal(recoilOut.justTriggered, false);
});
