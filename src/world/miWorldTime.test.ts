import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  computeDistantSkyArcPosition,
  computeSkyArcRadius,
} from './miWorldTime';
import { computeCameraFar } from '../scene/worldSpaceMath';

describe('miWorldTime distant sky arc', () => {
  it('places Sun and Moon far beyond the clearing horizon (>= 90m) and inside camera.far', () => {
    for (const clearingRadius of [7.0, 13.0, 20.0, 30.0]) {
      const skyR = computeSkyArcRadius(clearingRadius);
      assert.ok(skyR >= 90.0, `sky radius must be >= 90m, got ${skyR}`);
      assert.ok(skyR >= clearingRadius * 3.0, `sky radius must be >= 3x clearingRadius`);
      assert.ok(
        computeCameraFar(clearingRadius) > skyR * 1.35,
        `camera far must stay well past distant sky dome at r=${clearingRadius}`,
      );

      const noon = computeDistantSkyArcPosition(13.0, clearingRadius, null);
      const sunDist = Math.hypot(noon.sunPos[0], noon.sunPos[1], noon.sunPos[2]);
      assert.ok(Math.abs(sunDist - skyR) < 0.05, `sun distance ${sunDist} should match ${skyR}`);
      assert.ok(noon.sunPos[2] < -clearingRadius * 2.0, 'sun must sit far behind clearing horizon');
      assert.ok(noon.sunPos[1] > 7.5, 'noon sun must sit clearly above horizon');
      assert.ok(noon.sunOpacity > 0.85);
      assert.equal(noon.moonOpacity, 0);
      assert.ok(noon.sunGlowScale > noon.sunScale * 2.0);
    }
  });

  it('transitions smoothly from daytime sun to nighttime crescent moon', () => {
    const midnight = computeDistantSkyArcPosition(1.5, 30.0, null);
    assert.equal(midnight.sunOpacity, 0);
    assert.ok(midnight.moonOpacity > 0.7);
    const moonDist = Math.hypot(midnight.moonPos[0], midnight.moonPos[1], midnight.moonPos[2]);
    assert.ok(moonDist >= 89.9);
    assert.ok(midnight.moonPos[2] < -60);

    const dawn = computeDistantSkyArcPosition(6.5, 30.0, null);
    const dusk = computeDistantSkyArcPosition(18.0, 30.0, null);
    assert.ok(dawn.sunPos[0] < 0, 'morning sun should sit toward eastern side');
    assert.ok(dusk.sunPos[0] > 0, 'dusk sun should sit toward western side');
  });

  it('respects manualSunHeight override cleanly', () => {
    const low = computeDistantSkyArcPosition(22.0, 30.0, 0.1);
    const high = computeDistantSkyArcPosition(22.0, 30.0, 0.95);
    assert.ok(low.sunOpacity > 0.9);
    assert.equal(low.moonOpacity, 0);
    assert.ok(high.sunPos[1] > low.sunPos[1], 'higher manual sun height raises sun elevation');
  });
});
