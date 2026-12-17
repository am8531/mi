import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_MI_TUNE_CONFIG,
  miConfigRef,
  miTuneStore,
  migrateLegacyVastMeadowConfig,
  sanitizeMiTuneConfig,
} from './miTuneConfig';

describe('miTuneConfig', () => {
  it('sanitizes out-of-range numeric and enum values safely', () => {
    const clean = sanitizeMiTuneConfig({
      world: {
        clearingRadius: 999,
        propSpread: 9.5,
        fenceStyle: 'invalid_fence',
        foliageDensity: 250,
        skyPreset: 'invalid_sky',
        butterflyCount: -5,
        fogDensity: 0.9,
      },
      camera: {
        defaultMode: 'bogus',
        minZoomDist: 4.8,
        maxZoomDist: 5.0, // must remain >= minZoomDist + 2.0
        baseFov: 120,
      },
      brain: {
        surpriseThresholdPct: 2,
        idlePauseMinSec: 20,
        idlePauseMaxSec: 5, // must remain >= idlePauseMinSec + 1
        llmTemperature: -3,
      },
      senses: {
        activeScanIntervalMs: 2500,
        idleScanIntervalMs: 1000, // must remain >= activeScanIntervalMs
      },
      bodyAudio: {
        maxCloakTiltDeg: 85,
        baseVoicePitchHz: 10,
      },
    });

    assert.equal(clean.world.clearingRadius, 30.0);
    assert.equal(clean.world.propSpread, 2.2);
    assert.equal(clean.world.fenceStyle, DEFAULT_MI_TUNE_CONFIG.world.fenceStyle);
    assert.equal(clean.world.foliageDensity, 100);
    assert.equal(clean.world.skyPreset, DEFAULT_MI_TUNE_CONFIG.world.skyPreset);
    assert.equal(clean.world.butterflyCount, 0);
    assert.equal(clean.world.fogDensity, 0.08);

    assert.equal(clean.camera.defaultMode, 'auto');
    assert.equal(clean.camera.minZoomDist, 4.8);
    assert.ok(clean.camera.maxZoomDist >= clean.camera.minZoomDist + 2.0);
    assert.equal(clean.camera.baseFov, 65);

    assert.equal(clean.brain.surpriseThresholdPct, 15);
    assert.ok(clean.brain.idlePauseMaxSec >= clean.brain.idlePauseMinSec + 1);
    assert.equal(clean.brain.llmTemperature, 0.1);

    assert.equal(clean.senses.activeScanIntervalMs, 2500);
    assert.ok(clean.senses.idleScanIntervalMs >= 2500);

    assert.equal(clean.bodyAudio.maxCloakTiltDeg, 12.0);
    assert.equal(clean.bodyAudio.baseVoicePitchHz, 340);
  });

  it('updates miConfigRef in place without reallocating section references', () => {
    miTuneStore.resetAll();
    const worldSectionRef = miConfigRef.current.world;
    const bodySectionRef = miConfigRef.current.bodyAudio;

    miTuneStore.updateParam('world', 'clearingRadius', 11.4);
    miTuneStore.updateParam('bodyAudio', 'walkSpeedScale', 1.65);

    assert.strictEqual(miConfigRef.current.world, worldSectionRef);
    assert.strictEqual(miConfigRef.current.bodyAudio, bodySectionRef);
    assert.equal(miConfigRef.current.world.clearingRadius, 11.4);
    assert.equal(miConfigRef.current.bodyAudio.walkSpeedScale, 1.65);

    miTuneStore.resetCategory('world');
    assert.equal(miConfigRef.current.world.clearingRadius, DEFAULT_MI_TUNE_CONFIG.world.clearingRadius);
    assert.equal(miConfigRef.current.bodyAudio.walkSpeedScale, 1.65);

    miTuneStore.resetAll();
  });

  it('supports JSON export/import round-trip and rejects invalid JSON', () => {
    miTuneStore.resetAll();
    miTuneStore.updateParam('brain', 'surpriseThresholdPct', 64);
    miTuneStore.updateParam('memory', 'topKRecall', 8);

    const exported = miTuneStore.exportJson();
    miTuneStore.resetAll();
    assert.equal(miTuneStore.getSnapshot().brain.surpriseThresholdPct, 42);

    const okRes = miTuneStore.importJson(exported);
    assert.equal(okRes.ok, true);
    assert.equal(miTuneStore.getSnapshot().brain.surpriseThresholdPct, 64);
    assert.equal(miTuneStore.getSnapshot().memory.topKRecall, 8);

    const badSyntax = miTuneStore.importJson('{not valid json');
    assert.equal(badSyntax.ok, false);

    const unrelatedObj = miTuneStore.importJson(JSON.stringify({ hello: 'world' }));
    assert.equal(unrelatedObj.ok, false);

    miTuneStore.resetAll();
  });

  it('defaults to 30m Vast Meadow and migrates legacy <=13.5m configs once without overriding custom radii', () => {
    assert.equal(DEFAULT_MI_TUNE_CONFIG.world.clearingRadius, 30.0);
    assert.equal(DEFAULT_MI_TUNE_CONFIG.world.propSpread, 1.65);
    assert.equal(DEFAULT_MI_TUNE_CONFIG.camera.maxZoomDist, 63.0);
    assert.equal(DEFAULT_MI_TUNE_CONFIG.vastMeadowMigrated, true);

    // Legacy default (13.0m, no migration flag) -> upgraded once to 30.0m Vast Meadow
    const migratedLegacy = migrateLegacyVastMeadowConfig({
      world: { clearingRadius: 13.0, propSpread: 1.35 },
      camera: { maxZoomDist: 30.0 },
    });
    assert.equal(migratedLegacy.migrated, true);
    assert.equal(migratedLegacy.config.world.clearingRadius, 30.0);
    assert.equal(migratedLegacy.config.world.propSpread, 1.65);
    assert.equal(migratedLegacy.config.camera.maxZoomDist, 63.0);
    assert.equal(migratedLegacy.config.vastMeadowMigrated, true);

    // Legacy custom larger radius (18.5m, no migration flag) -> preserved as-is
    const preservedCustom = migrateLegacyVastMeadowConfig({
      world: { clearingRadius: 18.5, propSpread: 1.4 },
    });
    assert.equal(preservedCustom.migrated, false);
    assert.equal(preservedCustom.config.world.clearingRadius, 18.5);
    assert.equal(preservedCustom.config.vastMeadowMigrated, true);

    // Post-migration intentional shrink to Cozy 7.0m -> preserved (never re-upgraded)
    const preservedShrink = migrateLegacyVastMeadowConfig({
      vastMeadowMigrated: true,
      world: { clearingRadius: 7.0, propSpread: 0.9 },
    });
    assert.equal(preservedShrink.migrated, false);
    assert.equal(preservedShrink.config.world.clearingRadius, 7.0);
    assert.equal(preservedShrink.config.vastMeadowMigrated, true);
  });
});
