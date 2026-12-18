import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  SPACE_SIZE_PRESETS,
  WORLD_SPACE_DEFAULTS,
  computeAdaptiveFogDensity,
  computeCameraFar,
  computeCombinedSpaceScaleFactor,
  computeDynamicPropSpreadPosition,
  computeFenceLayout,
  computeGroundUvRepeat,
  computeOrbitMaxDistance,
  computeScenicSpreadLayout,
  computeShadowCameraFar,
  computeShadowFrustumHalfSize,
  computeWalkableRadius,
  generateMeadowDetailInstances,
  matchSpaceSizePreset,
  resolveVisibleFoliageCount,
  scaleUnlockedPropPosition,
} from './worldSpaceMath';

describe('worldSpaceMath', () => {
  it('exposes the 4 space size presets with 30m Vast Meadow default', () => {
    assert.equal(WORLD_SPACE_DEFAULTS.CLEARING_RADIUS_DEFAULT, 30.0);
    assert.equal(WORLD_SPACE_DEFAULTS.PROP_SPREAD_DEFAULT, 1.65);
    assert.equal(WORLD_SPACE_DEFAULTS.CLEARING_RADIUS_MIN, 6.0);
    assert.equal(WORLD_SPACE_DEFAULTS.CLEARING_RADIUS_MAX, 30.0);
    assert.deepEqual(
      SPACE_SIZE_PRESETS.map((p) => [p.id, p.radius]),
      [
        ['cozy', 7.0],
        ['spacious', 13.0],
        ['meadow', 20.0],
        ['vast', 30.0],
      ],
    );
    assert.equal(matchSpaceSizePreset(13.0), 'spacious');
    assert.equal(matchSpaceSizePreset(30.0), 'vast');
    assert.equal(matchSpaceSizePreset(16.5), null);
  });

  it('scales shadow frustum, camera far, orbit distance, UV repeat, and adaptive fog cleanly across 6m–30m', () => {
    assert.equal(computeWalkableRadius(13.0), 12.2);
    assert.equal(computeWalkableRadius(30.0), 29.2);

    assert.equal(computeShadowFrustumHalfSize(13.0), 16.0);
    assert.equal(computeShadowFrustumHalfSize(30.0), 33.0);
    assert.ok(computeShadowCameraFar(30.0) >= 105);

    assert.equal(computeCameraFar(13.0), 260.0);
    assert.equal(computeCameraFar(30.0), 300.0);

    assert.ok(computeOrbitMaxDistance(30.0, 18.5) >= 63.0);
    assert.ok(computeGroundUvRepeat(30.0) > computeGroundUvRepeat(13.0));

    // Fog must decrease (become clearer) as clearingRadius grows so far edge stays visible
    const fogCozy = computeAdaptiveFogDensity(0.014, 7.0);
    const fogSpacious = computeAdaptiveFogDensity(0.014, 13.0);
    const fogVast = computeAdaptiveFogDensity(0.014, 30.0);
    assert.ok(fogCozy > fogSpacious);
    assert.ok(fogSpacious > fogVast);
    assert.equal(computeAdaptiveFogDensity(0, 20.0), 0);
  });

  it('scales unlocked props radially while preserving center courtyard clearance and outer margin', () => {
    const shrunk = scaleUnlockedPropPosition(2.0, 0.0, 0.4, 7.0);
    assert.ok(Math.hypot(shrunk.x, shrunk.z) >= WORLD_SPACE_DEFAULTS.CENTER_COURTYARD_MIN_RADIUS - 0.001);

    const expanded = scaleUnlockedPropPosition(5.0, -5.0, 2.5, 20.0);
    assert.ok(Math.hypot(expanded.x, expanded.z) <= computeWalkableRadius(20.0) + 0.001);

    const ratio = computeCombinedSpaceScaleFactor(20.0, 1.7, 13.0, 1.35);
    assert.ok(ratio > 1.5);
  });

  it('arranges scenic spread layout inside walkable bounds including all 5 new meadow props', () => {
    for (const radius of [7.0, 13.0, 20.0, 30.0]) {
      const layout = computeScenicSpreadLayout(radius, 1.65);
      const maxR = computeWalkableRadius(radius);
      for (const reqId of ['chimes', 'pinwheel', 'telescope', 'picnic', 'blocks_pile'] as const) {
        assert.ok(layout[reqId], `missing ${reqId} in scenic layout`);
      }
      for (const [id, coord] of Object.entries(layout)) {
        const d = Math.hypot(coord.x, coord.z);
        assert.ok(d >= 1.6, `${id} too close to center at r=${radius}: ${d}`);
        assert.ok(d <= maxR + 0.01, `${id} outside walkable edge at r=${radius}: ${d} > ${maxR}`);
      }
      // Gazebo stays aligned over bench
      assert.equal(layout.gazebo.x, layout.bench.x);
      assert.equal(layout.gazebo.z, layout.bench.z);
    }

    const dyn = computeDynamicPropSpreadPosition(0, 3, 20.0, 1.7);
    assert.ok(Math.hypot(dyn.x, dyn.z) >= 2.0);
    assert.ok(Math.hypot(dyn.x, dyn.z) <= computeWalkableRadius(20.0));
  });

  it('computes dynamic perimeter fence hugging clearingRadius * 0.88 across all 3 styles', () => {
    const open = computeFenceLayout(20.0, 'open_horizon');
    assert.equal(open.posts.length, 0);
    assert.equal(open.rails.length, 0);

    const back = computeFenceLayout(20.0, 'partial_back');
    const ring = computeFenceLayout(20.0, 'full_ring');
    assert.ok(back.posts.length >= 6);
    assert.ok(ring.posts.length > back.posts.length);
    assert.ok(ring.posts.length <= WORLD_SPACE_DEFAULTS.FENCE_MAX_POSTS);
    assert.equal(ring.rails.length, ring.posts.length - 1);

    const expectedR = 20.0 * WORLD_SPACE_DEFAULTS.FENCE_RADIUS_RATIO;
    for (const p of ring.posts) {
      assert.ok(Math.abs(Math.hypot(p.x, p.z) - expectedR) < 0.05);
    }
  });

  it('generates instanced meadow details avoiding center courtyard, floor canvas, and prop footprints', () => {
    const avoid = [{ x: -4.2, z: 0.9, radius: 1.3 }];
    const detail = generateMeadowDetailInstances(16.0, avoid, 120, 60, 30);
    assert.ok(detail.grass.length > 60);
    assert.ok(detail.flowers.length > 30);
    assert.ok(detail.stones.length > 10);

    for (const item of [...detail.grass, ...detail.flowers, ...detail.stones]) {
      assert.ok(Math.hypot(item.x, item.z) >= 1.84, 'must keep center courtyard open');
      assert.ok(Math.hypot(item.x, item.z - 2.35) >= 2.84, 'must keep floor canvas clear');
      assert.ok(Math.hypot(item.x - -4.2, item.z - 0.9) >= 1.3, 'must avoid prop footprint');
    }

    assert.equal(resolveVisibleFoliageCount(0, 200), 0);
    assert.equal(resolveVisibleFoliageCount(50, 200), 100);
    assert.equal(resolveVisibleFoliageCount(100, 200), 200);
  });
});
