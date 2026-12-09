import test from 'node:test';
import assert from 'node:assert/strict';
import {
  advanceGazeQueue,
  buildFloorScanSequence,
  buildPropDoubleTakeSequence,
  buildWorldSurveySequence,
  sampleAperiodicWave,
  sampleMicroShift,
  stepSpring,
} from './organicMotion';

test('sampleAperiodicWave stays bounded and is non-periodic across intervals', () => {
  const samples: number[] = [];
  for (let i = 0; i < 40; i++) {
    const v = sampleAperiodicWave(i * 0.5, 1.2);
    assert.ok(v >= -1.2 && v <= 1.2, `sample out of range: ${v}`);
    samples.push(v);
  }
  // Should not repeat with a simple 2*pi period
  const diff = Math.abs(sampleAperiodicWave(1.0, 1.2) - sampleAperiodicWave(1.0 + Math.PI * 2, 1.2));
  assert.ok(diff > 0.01, 'wave should be aperiodic, not a simple 2*pi loop');
});

test('sampleMicroShift has calm pauses and occasional peaks', () => {
  let zeroCount = 0;
  let activeCount = 0;
  for (let i = 0; i < 120; i++) {
    const v = sampleMicroShift(i * 0.25, 0.7);
    if (v === 0) zeroCount++;
    else activeCount++;
  }
  assert.ok(zeroCount > 20, 'should have calm pauses between shifts');
  assert.ok(activeCount > 10, 'should produce occasional dynamic shifts');
});

test('stepSpring moves smoothly toward target with overshoot/damping', () => {
  let s = { value: 0, velocity: 0 };
  for (let i = 0; i < 120; i++) {
    s = stepSpring(s, 1.0, 28, 7.5, 0.016);
  }
  assert.ok(Math.abs(s.value - 1.0) < 0.02, `expected convergence near 1.0, got ${s.value}`);
});

test('buildFloorScanSequence creates back-and-forth left/right gaze targets ending on user', () => {
  const seq = buildFloorScanSequence(2.35, true);
  assert.ok(seq.length >= 5);
  assert.ok((seq[0].target?.[0] ?? 0) < 0);
  assert.ok((seq[1].target?.[0] ?? 0) > 0);
  assert.equal(seq[seq.length - 1].target, null);
});

test('advanceGazeQueue steps through waypoints and drains cleanly', () => {
  const seq = buildPropDoubleTakeSequence([1.5, 0.4, 1.2], false);
  const firstTarget = seq[0].target;
  let res = advanceGazeQueue(seq, 0, 0.2);
  assert.deepEqual(res.active?.target, firstTarget);

  // Advance past first waypoint holdSec
  res = advanceGazeQueue(seq, res.nextElapsed, 0.85);
  assert.equal(res.active?.target, null);

  // Drain all remaining
  res = advanceGazeQueue(seq, res.nextElapsed, 10);
  assert.equal(res.active, null);
  assert.equal(seq.length, 0);
});

test('buildWorldSurveySequence returns distinct points and ends back at user', () => {
  const seq = buildWorldSurveySequence([[2, 0, 1]], 3.7);
  assert.equal(seq.length, 3);
  assert.ok(seq[0].target !== null);
  assert.ok(seq[1].target !== null);
  assert.equal(seq[2].target, null);
});
