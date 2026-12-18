import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  FOOTSTEP_PUFF_POOL_SIZE,
  FootstepPuffBus,
  MEADOW_GRASS_MAX_BLADES,
  MEADOW_WILDFLOWER_MAX_TUFTS,
  computeVelocityTiltAndBank,
  dampSpring,
  dampSpringAngle,
  generateMeadowGrassLayout,
  generateWildflowerClusterLayout,
  resolveMeadowAtmospherePalette,
  resolveMeadowGrassBladeCount,
  resolveMeadowWildflowerCount,
} from './miMeadowPolish';
import { DEFAULT_MI_TUNE_CONFIG, sanitizeMiTuneConfig } from '../config/miTuneConfig';

describe('miMeadowPolish critically-damped springs', () => {
  it('converges identically at 60 Hz and 120 Hz without overshoot', () => {
    let val60 = 0;
    const vel60 = { value: 0 };
    for (let i = 0; i < 30; i++) {
      val60 = dampSpring(val60, 1.0, vel60, 0.25, 1 / 60);
      assert.ok(val60 <= 1.0001, `60Hz should not overshoot, got ${val60}`);
    }

    let val120 = 0;
    const vel120 = { value: 0 };
    for (let i = 0; i < 60; i++) {
      val120 = dampSpring(val120, 1.0, vel120, 0.25, 1 / 120);
      assert.ok(val120 <= 1.0001, `120Hz should not overshoot, got ${val120}`);
    }

    assert.ok(
      Math.abs(val60 - val120) < 0.005,
      `Expected frame-rate independence (<0.005 diff), got 60Hz=${val60.toFixed(5)} vs 120Hz=${val120.toFixed(5)}`,
    );
    assert.ok(val60 > 0.75 && val60 < 0.99, `Expected smooth midpoint convergence at 0.5s, got ${val60}`);
  });

  it('takes the shortest angular path across the ±π wrap seam', () => {
    let angle = Math.PI - 0.15;
    const vel = { value: 0 };
    const target = -Math.PI + 0.15;
    for (let i = 0; i < 40; i++) {
      angle = dampSpringAngle(angle, target, vel, 0.14, 1 / 60);
    }
    // Should wrap smoothly past +π rather than swinging backwards through 0
    assert.ok(angle > Math.PI - 0.2 && angle < Math.PI + 0.2, `Expected shortest arc near +π, got ${angle}`);
  });

  it('bounds velocity forward lean and turn bank strictly within ±4°', () => {
    const max4Deg = (4.01 * Math.PI) / 180;
    const idle = computeVelocityTiltAndBank(0, 3.0, 0);
    assert.equal(idle.forwardLeanRad, 0);
    assert.equal(idle.bankRollRad, 0);

    const fastTurn = computeVelocityTiltAndBank(10.0, 3.0, 18.0);
    assert.ok(fastTurn.forwardLeanRad > 0 && fastTurn.forwardLeanRad <= max4Deg);
    assert.ok(Math.abs(fastTurn.bankRollRad) > 0 && Math.abs(fastTurn.bankRollRad) <= max4Deg);

    const oppTurn = computeVelocityTiltAndBank(3.0, 3.0, -8.0);
    assert.ok(Math.sign(oppTurn.bankRollRad) === -Math.sign(fastTurn.bankRollRad));
  });
});

describe('miMeadowPolish grass & wildflower layouts', () => {
  it('resolves grass and wildflower counts for Off, Cozy, and Lush presets', () => {
    assert.equal(resolveMeadowGrassBladeCount('off'), 0);
    assert.equal(resolveMeadowGrassBladeCount('cozy'), 900);
    assert.equal(resolveMeadowGrassBladeCount('lush'), MEADOW_GRASS_MAX_BLADES);

    assert.equal(resolveMeadowWildflowerCount('off'), 0);
    assert.equal(resolveMeadowWildflowerCount('cozy'), 54);
    assert.equal(resolveMeadowWildflowerCount('lush'), MEADOW_WILDFLOWER_MAX_TUFTS);
  });

  it('scatters 1,800 grass blades across 30m meadow while clearing center hub and prop footprints', () => {
    const avoid = [
      { x: 4.5, z: -2.0, radius: 1.6 },
      { x: -3.2, z: 3.8, radius: 1.4 },
    ];
    const blades = generateMeadowGrassLayout(30.0, MEADOW_GRASS_MAX_BLADES, avoid);
    assert.equal(blades.length, MEADOW_GRASS_MAX_BLADES);

    let insideCenterCore = 0;
    for (const b of blades) {
      const r = Math.hypot(b.x, b.z);
      assert.ok(r <= 30.0 * 0.94 + 0.01, `Blade exceeded outer fence radius: r=${r}`);
      if (r < 1.55) insideCenterCore++;
    }
    assert.equal(insideCenterCore, 0, 'Center footpath core should stay clear of grass blades');

    // Verify no tuft seed spawned directly inside the avoid footprint centers
    const deepClip = blades.filter((b) => Math.hypot(b.x - 4.5, b.z + 2.0) < 1.35);
    assert.equal(deepClip.length, 0, 'Grass blades should avoid prop footprints');
  });

  it('scatters clustered wildflowers outside footprints with valid palette indices', () => {
    const avoid = [{ x: 6.0, z: 0.0, radius: 1.8 }];
    const flowers = generateWildflowerClusterLayout(30.0, MEADOW_WILDFLOWER_MAX_TUFTS, avoid);
    assert.equal(flowers.length, MEADOW_WILDFLOWER_MAX_TUFTS);
    for (const f of flowers) {
      assert.ok(f.paletteIndex >= 0 && f.paletteIndex <= 2);
      assert.ok(Math.hypot(f.x - 6.0, f.z) >= 1.79);
    }
  });
});

describe('miMeadowPolish atmosphere palette, footstep pool & config', () => {
  it('returns distinct harmonious grass palettes across circadian phases & sky presets', () => {
    const dawn = resolveMeadowAtmospherePalette(6.5, 'paper_daylight');
    const day = resolveMeadowAtmospherePalette(12.5, 'paper_daylight');
    const sunset = resolveMeadowAtmospherePalette(17.8, 'paper_daylight');
    const twilight = resolveMeadowAtmospherePalette(19.8, 'paper_daylight');
    const night = resolveMeadowAtmospherePalette(23.0, 'paper_daylight');
    const dream = resolveMeadowAtmospherePalette(12.0, 'dream');

    assert.notEqual(day.tipHex, night.tipHex);
    assert.notEqual(sunset.skyTintHex, day.skyTintHex);
    assert.notEqual(dawn.skyTintHex, twilight.skyTintHex);
    assert.notEqual(dream.skyTintHex, night.skyTintHex);
    assert.ok(night.sunMoteOpacity > 0.25);
  });

  it('caps pooled footstep dust puffs at 12 slots and expires them cleanly', () => {
    const bus = new FootstepPuffBus(FOOTSTEP_PUFF_POOL_SIZE);
    for (let i = 0; i < 20; i++) {
      bus.emit(i * 0.2, 0, 1.2, 0, 1.5);
    }
    assert.equal(bus.slots.length, 12);
    assert.equal(bus.slots.filter((s) => s.active).length, 12);

    // Step forward 1.2 seconds — all puffs should expire and deactivate
    for (let i = 0; i < 30; i++) {
      bus.step(0.04);
    }
    assert.equal(bus.slots.filter((s) => s.active).length, 0);
  });

  it('defaults and sanitizes meadowGrassDensity and warmPaperVignette cleanly', () => {
    assert.equal(DEFAULT_MI_TUNE_CONFIG.world.meadowGrassDensity, 'lush');
    assert.equal(DEFAULT_MI_TUNE_CONFIG.world.warmPaperVignette, true);

    const cozy = sanitizeMiTuneConfig({
      world: { meadowGrassDensity: 'cozy', warmPaperVignette: false },
    });
    assert.equal(cozy.world.meadowGrassDensity, 'cozy');
    assert.equal(cozy.world.warmPaperVignette, false);

    const invalid = sanitizeMiTuneConfig({
      world: { meadowGrassDensity: 'ultra_bogus' as unknown as 'lush', warmPaperVignette: 'yes' as unknown as boolean },
    });
    assert.equal(invalid.world.meadowGrassDensity, 'lush');
    assert.equal(invalid.world.warmPaperVignette, true);
  });
});
