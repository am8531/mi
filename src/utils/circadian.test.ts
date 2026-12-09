import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ACCELERATED_DAY_SECONDS,
  computeCircadianHour,
  formatClockHour,
  sampleCircadianVisuals,
} from './circadian';

test('computes continuous circadian hours across realtime, accelerated, and manual modes', () => {
  assert.equal(computeCircadianHour('manual', 18.5, 999), 18.5);
  assert.equal(
    computeCircadianHour('accelerated', 12, ACCELERATED_DAY_SECONDS / 2),
    0,
  );
  assert.equal(
    computeCircadianHour('accelerated', 6, ACCELERATED_DAY_SECONDS / 4),
    12,
  );
  const fakeDate = new Date(2026, 5, 1, 15, 30, 0);
  const rt = computeCircadianHour('realtime', 0, 0, fakeDate);
  assert.ok(Math.abs(rt - 15.5) < 0.001);
});

test('samples smooth 24-hour lighting, sun/moon arcs, and formatted time', () => {
  const noon = sampleCircadianVisuals(13.0);
  const dusk = sampleCircadianVisuals(18.4);
  const night = sampleCircadianVisuals(23.5);

  assert.equal(noon.formattedTime, '13:00');
  assert.equal(noon.isNight, false);
  assert.ok(noon.ambientLightLevel > 0.9);
  assert.ok(noon.sunOpacity > 0.8);
  assert.equal(noon.moonOpacity, 0);
  assert.equal(noon.lanternAutoGlow, 0);

  assert.equal(dusk.isDusk, true);
  assert.ok(dusk.lanternAutoGlow > 0.5);

  assert.equal(night.isNight, true);
  assert.ok(night.ambientLightLevel < 0.25);
  assert.equal(night.sunOpacity, 0);
  assert.ok(night.moonOpacity > 0.5);
  assert.ok(night.starOpacity > 0.8);
  assert.ok(night.lanternAutoGlow > 0.9);

  assert.equal(formatClockHour(5.25), '05:15');
});
