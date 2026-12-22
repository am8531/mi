import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  GROUND_PATCH_WORLD_SIZE,
  MAX_GROUND_SKETCH_PATCHES,
  computeGroundPatchStandPoint,
  groundPatchNormToWorld,
  groundPatchPoolStore,
  pickFreshMeadowSketchSpot,
  selectGroundPatchSlotIndex,
  type MeadowObstacleFootprint,
} from './miGroundCanvasPool';
import {
  CAROUSEL_ANCHORS,
  CAROUSEL_WALKABLE_RADIUS,
  carouselLiveRef,
} from '../store/carouselStore';
import {
  isPropPositionClearOfStaticObstacles,
  pickPropDropPosition,
  relocatePropsAwayFromStaticObstacles,
} from '../utils/navigation';
import type { WorldProp } from '../types';

describe('miGroundCanvasPool whole-meadow multi-spot ground drawing', () => {
  const sampleObstacles: MeadowObstacleFootprint[] = [
    { x: 0, z: 0, radius: 1.5 },
    { x: -4.2, z: -2.0, radius: 1.4 },
    { x: 5.5, z: 3.0, radius: 1.4 },
    { x: 0, z: -6.5, radius: 1.6 },
  ];

  it('picks fresh clear meadow spots across 2.5m–22m avoiding obstacles and existing patches', () => {
    const activePatches: { x: number; z: number; active: boolean }[] = [];

    for (let i = 1; i <= 8; i++) {
      const picked = pickFreshMeadowSketchSpot({
        clearingRadius: 30.0,
        obstacles: sampleObstacles,
        existingPatches: activePatches,
        seed: i,
      });
      const radial = Math.hypot(picked.x, picked.z);
      assert.ok(radial >= 2.4 && radial <= 22.1, `spot ${i} radial ${radial} out of meadow bounds`);

      for (const obs of sampleObstacles) {
        const d = Math.hypot(picked.x - obs.x, picked.z - obs.z);
        assert.ok(d >= obs.radius + 0.8, `spot ${i} too close to obstacle: ${d}`);
      }
      for (const prev of activePatches) {
        const d = Math.hypot(picked.x - prev.x, picked.z - prev.z);
        assert.ok(d >= 2.3, `spot ${i} overlaps previous patch: ${d}`);
      }

      activePatches.push({ x: picked.x, z: picked.z, active: true });
    }
  });

  it('supports preferNear targeting for Draw Here and reuses an overlapping active patch', () => {
    const first = pickFreshMeadowSketchSpot({
      clearingRadius: 30.0,
      obstacles: sampleObstacles,
      existingPatches: [],
      preferNear: [8.0, 6.0],
      seed: 3,
    });
    assert.ok(Math.hypot(first.x - 8.0, first.z - 6.0) < 1.5);
    assert.equal(first.reusedExistingIndex, null);

    const nearSame = pickFreshMeadowSketchSpot({
      clearingRadius: 30.0,
      obstacles: sampleObstacles,
      existingPatches: [{ x: first.x, z: first.z, active: true }],
      preferNear: [first.x + 0.4, first.z - 0.3],
      seed: 4,
    });
    assert.equal(nearSame.reusedExistingIndex, 0);
  });

  it('caps the pool at 8 slots and cleanly recycles the oldest non-protected slot', () => {
    groundPatchPoolStore.resetAll();
    const recycledSlots: number[] = [];
    const unsub = groundPatchPoolStore.onSlotRecycle((idx) => recycledSlots.push(idx));

    try {
      for (let i = 0; i < MAX_GROUND_SKETCH_PATCHES + 3; i++) {
        const angle = (i / (MAX_GROUND_SKETCH_PATCHES + 3)) * Math.PI * 2;
        const r = 6.0 + (i % 3) * 4.0;
        const res = groundPatchPoolStore.allocatePatchAt({
          x: Math.cos(angle) * r,
          z: Math.sin(angle) * r,
          owner: i % 2 === 0 ? 'mi' : 'user',
          forceFresh: true,
        });
        groundPatchPoolStore.markSlotInked(res.slot.slotIndex, true, i % 2 === 1);
      }

      const snap = groundPatchPoolStore.getSnapshot();
      assert.equal(snap.slots.length, MAX_GROUND_SKETCH_PATCHES);
      assert.equal(snap.activeCount, MAX_GROUND_SKETCH_PATCHES);
      assert.ok(recycledSlots.length >= 3, 'oldest slots must recycle cleanly past 8 patches');

      // Direct unit test of LRU user-protection priority
      const now = 1_000_000;
      const slots = snap.slots.map((s, idx) => ({
        ...s,
        active: true,
        updatedAt: now - (8 - idx) * 1000,
        lastUserDrawAt: idx === 0 ? now - 5_000 : 0, // slot 0 is oldest overall but drawn by user 5s ago
      }));
      const picked = selectGroundPatchSlotIndex(slots, now, 60_000);
      assert.equal(picked.evictedOldest, true);
      assert.equal(picked.slotIndex, 1, 'must protect recently user-drawn slot 0 and evict slot 1');
    } finally {
      unsub();
      groundPatchPoolStore.resetAll();
    }
  });

  it('maps normalized patch coordinates to 3D world space and computes rim stand point', () => {
    const patch = { x: 10.0, z: -7.5, size: GROUND_PATCH_WORLD_SIZE };
    const center = groundPatchNormToWorld(patch, 0.5, 0.5);
    assert.deepEqual(center, [10.0, 0.08, -7.5]);

    const corner = groundPatchNormToWorld(patch, 1.0, 0.0);
    assert.ok(corner[0] > patch.x + 1.0);
    assert.ok(corner[2] < patch.z - 1.0);

    const stand = computeGroundPatchStandPoint(patch, 4.0, -7.5);
    const rimDist = Math.hypot(stand.standX - patch.x, stand.standZ - patch.z);
    assert.ok(rimDist >= patch.size * 0.5 + 0.45);
    assert.deepEqual(stand.lookAt, [10.0, 0.06, -7.5]);
  });

  it('respects forceFresh near existing patches and keeps Carousel spawned props (paper_plane) clear of 3-cup shell game', () => {
    // 1. forceFresh should pick a distinct non-overlapping spot instead of reusing the same patch
    const first = pickFreshMeadowSketchSpot({
      clearingRadius: CAROUSEL_WALKABLE_RADIUS,
      obstacles: [{ x: CAROUSEL_ANCHORS.shellCups[0], z: CAROUSEL_ANCHORS.shellCups[2], radius: 1.5 }],
      existingPatches: [{ x: 0, z: 2.35, active: true }],
      preferNear: [0.1, 2.4],
      seed: 2,
      forceFresh: true,
    });
    assert.equal(first.reusedExistingIndex, null);
    assert.ok(Math.hypot(first.x - 0, first.z - 2.35) >= 1.5, 'forceFresh must move away from occupied patch');

    // 2. Spawned and saved paper_plane props must stay well clear of the 3-cup shell game
    const prevEnabled = carouselLiveRef.enabled;
    carouselLiveRef.enabled = true;
    try {
      const dropPos = pickPropDropPosition([], 2);
      assert.ok(
        isPropPositionClearOfStaticObstacles(dropPos[0], dropPos[2]),
        'new prop drop must be clear of all Carousel static obstacles',
      );
      const distFromCups = Math.hypot(
        dropPos[0] - CAROUSEL_ANCHORS.shellCups[0],
        dropPos[2] - CAROUSEL_ANCHORS.shellCups[2],
      );
      assert.ok(distFromCups >= 1.7, `expected prop >= 1.7m from shell cups, got ${distFromCups}`);

      const stuckPaperPlane: WorldProp = {
        id: 'paper_plane_stuck',
        kind: 'paper_plane',
        name: 'paper plane',
        position: [2.6, 0, 2.5], // legacy candidate right inside Cup #3!
        rotationY: 0,
        colorBloom: 0,
        active: false,
        createdAt: 1,
      };
      const relocated = relocatePropsAwayFromStaticObstacles([stuckPaperPlane]);
      assert.equal(relocated.changed, true);
      const newPos = relocated.props[0].position;
      const newDist = Math.hypot(
        newPos[0] - CAROUSEL_ANCHORS.shellCups[0],
        newPos[2] - CAROUSEL_ANCHORS.shellCups[2],
      );
      assert.ok(newDist >= 1.7, `relocated paper plane still too close to cups: ${newDist}`);
    } finally {
      carouselLiveRef.enabled = prevEnabled;
    }
  });
});
