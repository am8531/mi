import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  GRID_SNAP_STEP,
  WORLD_EDIT_MAX_UNDO,
  clampCoordToClearing,
  clampEditableTransform,
  computeDuplicateOffset,
  computeSpawnInFrontOfCamera,
  degToRadNormalized,
  pushUndoHistory,
  radToDegNormalized,
  shouldTreatPointerAsTap,
  snapValueToGrid,
} from './worldEditMath';

describe('worldEditMath', () => {
  it('snaps coordinates to 0.25 grid increments when enabled and passes through when disabled', () => {
    assert.equal(snapValueToGrid(1.13, true), 1.25);
    assert.equal(snapValueToGrid(-0.37, true), -0.25);
    assert.equal(snapValueToGrid(1.13, false), 1.13);
    assert.equal(GRID_SNAP_STEP, 0.25);
  });

  it('distinguishes <8px taps from camera orbit drags', () => {
    assert.equal(shouldTreatPointerAsTap(0, 0), true);
    assert.equal(shouldTreatPointerAsTap(5, 5), true); // ~7.07px < 8px
    assert.equal(shouldTreatPointerAsTap(6, 6), false); // ~8.49px >= 8px
    assert.equal(shouldTreatPointerAsTap(8, 0), false);
  });

  it('clamps coordinates and transforms cleanly within clearing radius, Y elevation, and scale bounds', () => {
    const inside = clampCoordToClearing(2.0, -3.0, 8.6);
    assert.deepEqual(inside, { x: 2, z: -3 });

    const outside = clampCoordToClearing(20, 0, 8.6);
    assert.ok(Math.hypot(outside.x, outside.z) <= 8.6 - 0.8 + 0.002);

    const clamped = clampEditableTransform(
      { x: 50, y: 12, z: 0, rotY: -Math.PI / 2, scale: 9, hidden: false, locked: true },
      8.6,
    );
    assert.equal(clamped.y, 2.0);
    assert.equal(clamped.scale, 2.25);
    assert.equal(clamped.locked, true);
    assert.equal(radToDegNormalized(clamped.rotY), 270);
    assert.equal(radToDegNormalized(degToRadNormalized(450)), 90);
  });

  it('spawns in front of camera and offsets duplicates inside clearing bounds', () => {
    const spawn = computeSpawnInFrontOfCamera([0, 2, 5], [0, -0.2, -1], 8.6, 3.0, true);
    assert.deepEqual(spawn, [0, 0, 2]);

    const dup = computeDuplicateOffset(8.0, 0, 8.6, false);
    assert.ok(Math.hypot(dup.x, dup.z) <= 8.6 - 0.8 + 0.002);
  });

  it('caps undo history stack at WORLD_EDIT_MAX_UNDO entries (FIFO)', () => {
    let stack: number[] = [];
    for (let i = 1; i <= 35; i++) {
      stack = pushUndoHistory(stack, i);
    }
    assert.equal(stack.length, WORLD_EDIT_MAX_UNDO);
    assert.equal(stack[0], 35 - WORLD_EDIT_MAX_UNDO + 1);
    assert.equal(stack[stack.length - 1], 35);
  });
});
