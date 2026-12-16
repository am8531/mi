import test from 'node:test';
import assert from 'node:assert/strict';
import {
  clampToIsland,
  computeAvoidanceStep,
  resolveMoveTarget,
  canvasNormToWorld,
  pickPropDropPosition,
  getLiveWalkableRadius,
} from './navigation';
import { miTuneStore } from '../config/miTuneConfig';
import type { WorldProp } from '../types';

test('clampToIsland keeps coordinates strictly within live clearingRadius - 0.8 boundary', () => {
  miTuneStore.resetAll();
  const far = clampToIsland(40, -40);
  assert.ok(Math.hypot(far.x, far.z) <= getLiveWalkableRadius() + 0.001);
  assert.ok(Math.hypot(far.x, far.z) > 11.5); // Spacious default 13m -> 12.2m walkable

  miTuneStore.updateParam('world', 'clearingRadius', 28.0);
  const vastFar = clampToIsland(40, 0);
  assert.ok(Math.abs(vastFar.x - 27.2) < 0.01);
  miTuneStore.resetAll();

  const inside = clampToIsland(1.5, -2.0);
  assert.equal(inside.x, 1.5);
  assert.equal(inside.z, -2.0);
});

test('resolveMoveTarget maps landmarks and props accurately', () => {
  const sampleProp: WorldProp = {
    id: 'music_box_1',
    kind: 'music_box',
    name: 'music box',
    position: [3, 0, 2],
    rotationY: 0,
    colorBloom: 0,
    active: false,
    createdAt: 1,
  };
  const bench = resolveMoveTarget('bench', undefined, undefined, []);
  assert.equal(bench.sitOnBench, true);

  const mailbox = resolveMoveTarget('mailbox', undefined, undefined, []);
  assert.equal(mailbox.sitOnBench, false);
  assert.ok(mailbox.dest.x > 2.2 && mailbox.dest.x < 3.2);
  assert.ok(mailbox.lookAt && mailbox.lookAt[0] > 3.2);

  const propTarget = resolveMoveTarget('music_box_1', undefined, undefined, [sampleProp]);
  assert.equal(propTarget.sitOnBench, false);
  assert.deepEqual(propTarget.lookAt, [3, 0.4, 2]);
  assert.ok(Math.hypot(propTarget.dest.x - 3, propTarget.dest.z - 2) >= 0.7);
});

test('computeAvoidanceStep approaches open destination and avoids obstacles', () => {
  const step = computeAvoidanceStep({ x: 0, z: 0 }, { x: 0, z: 2 }, 0.5, []);
  assert.equal(step.arrived, false);
  assert.ok(step.next.z > 0.4);
});

test('canvasNormToWorld maps floor center (0.5, 0.5) to floor world center', () => {
  const [x, y, z] = canvasNormToWorld('floor', 0.5, 0.5);
  assert.equal(x, 0);
  assert.ok(y > 0);
  assert.equal(z, 2.35);
});

test('pickPropDropPosition avoids stacking props on identical spots', () => {
  const first = pickPropDropPosition([]);
  const existing: WorldProp = {
    id: 'p1',
    kind: 'dice',
    name: 'dice',
    position: first,
    rotationY: 0,
    colorBloom: 0,
    active: false,
    createdAt: 1,
  };
  const second = pickPropDropPosition([existing]);
  assert.ok(Math.hypot(second[0] - first[0], second[2] - first[2]) > 0.9);
});
