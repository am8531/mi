import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_MI_TUNE_CONFIG,
  miConfigRef,
  miTuneStore,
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
});
