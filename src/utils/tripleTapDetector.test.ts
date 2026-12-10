import test from 'node:test';
import assert from 'node:assert/strict';
import { createTripleTapDetector } from './tripleTapDetector';

test('triple-tap fires on 3 crisp taps within 2000ms and 48px', () => {
  const det = createTripleTapDetector();
  det.onPointerDown(200, 200, 1, 100);
  assert.equal(det.onPointerUp(202, 201, 1, 140).triggered, false);

  det.onPointerDown(210, 205, 1, 500);
  assert.equal(det.onPointerUp(211, 206, 1, 540).triggered, false);

  det.onPointerDown(206, 204, 1, 1100);
  const hit = det.onPointerUp(207, 204, 1, 1150);
  assert.equal(hit.triggered, true, 'Expected triple-tap to fire on 3rd tap');
  assert.equal(hit.x, 207);
  assert.equal(hit.y, 204);

  // Immediately after firing, history resets so a 4th tap does not double-fire
  det.onPointerDown(207, 204, 1, 1300);
  assert.equal(det.onPointerUp(207, 204, 1, 1340).triggered, false);
});

test('triple-tap ignores drags exceeding 12px', () => {
  const det = createTripleTapDetector();
  det.onPointerDown(100, 100, 1, 100);
  assert.equal(det.onPointerUp(101, 100, 1, 140).triggered, false);

  // Camera orbit drag (>= 12px) should reset tap streak
  det.onPointerDown(100, 100, 1, 300);
  assert.equal(det.onPointerUp(135, 100, 1, 380).triggered, false);

  det.onPointerDown(102, 102, 1, 500);
  assert.equal(det.onPointerUp(102, 103, 1, 540).triggered, false);
});

test('triple-tap ignores taps spread farther than 48px or older than 2000ms', () => {
  const det = createTripleTapDetector();
  det.onPointerDown(100, 100, 1, 0);
  det.onPointerUp(100, 100, 1, 20);

  // Too far away (> 48px) resets cluster
  det.onPointerDown(180, 100, 1, 300);
  det.onPointerUp(180, 100, 1, 320);

  det.onPointerDown(182, 101, 1, 600);
  assert.equal(det.onPointerUp(182, 101, 1, 620).triggered, false);

  // 3rd tap near 180,100 within 2s fires!
  det.onPointerDown(184, 102, 1, 900);
  assert.equal(det.onPointerUp(184, 102, 1, 920).triggered, true);

  // Expired window (> 2000ms)
  det.onPointerDown(50, 50, 1, 5000);
  det.onPointerUp(50, 50, 1, 5020);
  det.onPointerDown(51, 51, 1, 5400);
  det.onPointerUp(51, 51, 1, 5420);
  det.onPointerDown(52, 52, 1, 7500); // > 2000ms after first tap at 5020
  assert.equal(det.onPointerUp(52, 52, 1, 7520).triggered, false);
});
