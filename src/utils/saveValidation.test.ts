import test from 'node:test';
import assert from 'node:assert/strict';
import {
  sanitizeAiStudioModelSlug,
  validatePersistedWorldData,
} from './saveValidation';

test('rejects non-object save payloads', () => {
  const res = validatePersistedWorldData(null);
  assert.equal(res.ok, false);
});

test('sanitizes props, rejects disallowed models, validates circadian clock & timeOfDay, and strips malicious standee SVGs', () => {
  const res = validatePersistedWorldData({
    version: 1,
    mood: 'smug',
    props: [
      {
        id: 's1',
        kind: 'standee',
        name: 'frog',
        position: [1, 0, 2],
        svg: '<svg viewBox="0 0 200 200"><script>bad()</script><circle cx="100" cy="100" r="30" fill="#7fa67a"/></svg>',
        accentColor: '#7fa67a',
      },
      {
        id: 'invalid_prop',
        kind: 'nuke',
        name: 'bad',
        position: [0, 0, 0],
      },
    ],
    settings: {
      model: 'invalid-model-xyz',
      customAiStudioModel: 'gemini-1.5-flash',
      clockMode: 'manual',
      manualHour: 19.25,
      neuralAutonomyEnabled: false,
      timeOfDay: 'twilight',
      muted: true,
    },
  });

  assert.equal(res.ok, true);
  if (res.ok) {
    assert.equal(res.data.mood, 'smug');
    assert.equal(res.data.props.length, 1);
    assert.equal(res.data.props[0].svg?.includes('script'), false);
    assert.equal(res.data.settings.model, 'gemini-4-hydrogen');
    assert.equal(res.data.settings.customAiStudioModel, '');
    assert.equal(res.data.settings.clockMode, 'manual');
    assert.equal(res.data.settings.manualHour, 19.25);
    assert.equal(res.data.settings.neuralAutonomyEnabled, false);
    assert.equal(res.data.settings.timeOfDay, 'twilight');
    assert.equal(res.data.settings.muted, true);
  }
});

test('falls back invalid timeOfDay and clockMode values cleanly', () => {
  const res = validatePersistedWorldData({
    version: 1,
    settings: { timeOfDay: 'midnight-disco', clockMode: 'warp', manualHour: 99 },
  });
  assert.equal(res.ok, true);
  if (res.ok) {
    assert.equal(res.data.settings.timeOfDay, 'golden');
    assert.equal(res.data.settings.clockMode, 'accelerated');
    assert.equal(res.data.settings.manualHour, 24);
  }
});

test('migrates legacy routing tiers cleanly without dropping transcript messages', () => {
  const res = validatePersistedWorldData({
    version: 1,
    transcript: [
      { id: 'm1', role: 'companion', text: 'hi', tier: 'offline', timestamp: 1 },
      { id: 'm2', role: 'companion', text: 'hello', tier: 'big_llm', timestamp: 2 },
      { id: 'm3', role: 'companion', text: 'hmm', tier: 'local_270m', timestamp: 3 },
    ],
  });
  assert.equal(res.ok, true);
  if (res.ok) {
    assert.equal(res.data.transcript[0].tier, 'mi_brain');
    assert.equal(res.data.transcript[1].tier, 'cloud_llm');
    assert.equal(res.data.transcript[2].tier, undefined);
  }
});

test('blocks deprecated Gemini model slugs while allowing valid modern ones', () => {
  assert.equal(sanitizeAiStudioModelSlug('gemini-1.5-pro'), '');
  assert.equal(sanitizeAiStudioModelSlug('gemini-2.0-flash'), '');
  assert.equal(sanitizeAiStudioModelSlug('gemini-2.5-flash'), 'gemini-2.5-flash');
  assert.equal(sanitizeAiStudioModelSlug('gemini-4-hydrogen'), 'gemini-4-hydrogen');
});

test('defaults wearHat to false and validates wardrobe, weather, camera, and new toy kinds', () => {
  const res = validatePersistedWorldData({
    version: 1,
    props: [
      { id: 'u1', kind: 'ukulele', name: 'cedar ukulele', position: [1, 0, 1] },
      { id: 'b1', kind: 'bubble_wand', name: 'soap bubble wand', position: [-1, 0, 1] },
      { id: 'c1', kind: 'camera', name: 'studio rangefinder', position: [0, 0, 2] },
    ],
    settings: {
      hairColor: 'auburn',
      outfitTheme: 'cobalt',
      weather: 'drizzle',
      stringLights: 'on',
      walkSpeed: 'lively',
      voicePitch: 'bright',
      exposure: 9.5,
      cameraFov: 12,
    },
  });

  assert.equal(res.ok, true);
  if (res.ok) {
    assert.equal(res.data.props.length, 3);
    assert.equal(res.data.settings.wearHat, false);
    assert.equal(res.data.settings.wearScarf, true);
    assert.equal(res.data.settings.wearHairpin, true);
    assert.equal(res.data.settings.hairColor, 'auburn');
    assert.equal(res.data.settings.outfitTheme, 'cobalt');
    assert.equal(res.data.settings.weather, 'drizzle');
    assert.equal(res.data.settings.stringLights, 'on');
    assert.equal(res.data.settings.walkSpeed, 'lively');
    assert.equal(res.data.settings.voicePitch, 'bright');
    assert.equal(res.data.settings.exposure, 1.35);
    assert.equal(res.data.settings.cameraFov, 32);
    assert.equal(res.data.settings.cursorTracking, true);
    assert.equal(res.data.settings.ambientMusic, true);
    assert.equal(res.data.settings.hatStyle, 'sunhat');
    assert.equal(res.data.settings.halftoneEnabled, true);
    assert.equal(res.data.settings.showEmoteGlyphs, true);
    assert.equal(res.data.settings.autoCameraFollow, false);
  }
});

test('validates hatStyle, halftoneEnabled, and showEmoteGlyphs with safe fallbacks', () => {
  const custom = validatePersistedWorldData({
    version: 1,
    settings: {
      hatStyle: 'beret',
      halftoneEnabled: false,
      showEmoteGlyphs: false,
    },
  });
  assert.equal(custom.ok, true);
  if (custom.ok) {
    assert.equal(custom.data.settings.hatStyle, 'beret');
    assert.equal(custom.data.settings.halftoneEnabled, false);
    assert.equal(custom.data.settings.showEmoteGlyphs, false);
  }

  const invalid = validatePersistedWorldData({
    version: 1,
    settings: {
      hatStyle: 'tophat',
      halftoneEnabled: 'yes',
      showEmoteGlyphs: 0,
    },
  });
  assert.equal(invalid.ok, true);
  if (invalid.ok) {
    assert.equal(invalid.data.settings.hatStyle, 'sunhat');
    assert.equal(invalid.data.settings.halftoneEnabled, true);
    assert.equal(invalid.data.settings.showEmoteGlyphs, true);
  }
});
