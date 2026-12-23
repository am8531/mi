import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  buildLiveSyncedMood,
  formatCompoundEmotionLabel,
  mapPresetToEmotionPair,
} from './emotionSync.ts';
import { MiEmotionStateEngine } from './miEmotionState.ts';

describe('emotionSync — single-source-of-truth precise & compound emotions', () => {
  it('maps nuanced presets to distinct (dominant, secondary) pairs instead of collapsing to surprised/happy', () => {
    const pin = mapPresetToEmotionPair('startled_pinprick', 'curious', 'cozy', 0);
    assert.equal(pin.dominant, 'startled');
    assert.equal(pin.secondary, 'shy');

    const awe = mapPresetToEmotionPair('awe_struck', 'curious', 'cozy', 0);
    assert.equal(awe.dominant, 'awe_struck');
    assert.equal(awe.secondary, 'curious');

    const gasp = mapPresetToEmotionPair('dramatic_gasp', 'curious', 'cozy', 0);
    assert.equal(gasp.dominant, 'startled');
    assert.equal(gasp.secondary, 'awe_struck');

    const tsundere = mapPresetToEmotionPair('tsundere_avert', 'curious', 'cozy', 0.8);
    assert.equal(tsundere.dominant, 'sulky');
    assert.equal(tsundere.secondary, 'shy');

    const skeptical = mapPresetToEmotionPair('skeptical_squint', 'curious', 'cozy', 0);
    assert.equal(skeptical.dominant, 'curious');
    assert.equal(skeptical.secondary, 'smug');

    // Neutral preserves Brain Observatory's nuanced resting pair
    const resting = mapPresetToEmotionPair('neutral', 'wistful', 'lonely', 0);
    assert.equal(resting.dominant, 'wistful');
    assert.equal(resting.secondary, 'lonely');

    // Residual grudge infuses pouty undertone into calm/happy reactions
    const grudgy = mapPresetToEmotionPair('gentle_smile', 'happy', 'tender', 0.55);
    assert.equal(grudgy.dominant, 'happy');
    assert.equal(grudgy.secondary, 'pouty');
  });

  it('produces rich compound mood labels matching each nuanced state', () => {
    assert.equal(formatCompoundEmotionLabel('startled', 'shy', 'startled_pinprick'), 'flustered startle');
    assert.equal(formatCompoundEmotionLabel('startled', 'awe_struck', 'dramatic_gasp'), 'wide-eyed gasp');
    assert.equal(formatCompoundEmotionLabel('awe_struck', 'curious', 'awe_struck'), 'quiet wonder');
    assert.equal(formatCompoundEmotionLabel('sulky', 'shy', 'tsundere_avert'), 'tsundere sulk');
    assert.equal(formatCompoundEmotionLabel('tender', 'wistful', 'touched_teary'), 'bittersweet warmth');
    assert.equal(formatCompoundEmotionLabel('curious', 'smug', 'skeptical_squint'), 'skeptical stare');
    assert.equal(formatCompoundEmotionLabel('lonely', 'wistful', 'lonely_wistful'), 'quiet longing');
  });

  it('publishes live synced moods and never stays stuck on surprised after a spike ends', () => {
    const engine = new MiEmotionStateEngine();
    let notifications = 0;
    const unsub = engine.subscribeLiveMood(() => {
      notifications++;
    });

    const spike = engine.publishLiveSyncedMood({
      facePreset: 'dramatic_gasp',
      brainDominant: 'startled',
      brainSecondary: 'awe_struck',
      attitude: 'avoidant',
      rawLayer: 'acute',
      arousal: 0.9,
      valence: 0.1,
      nowMs: 1000,
    });
    assert.equal(spike.compoundLabel, 'wide-eyed gasp');
    assert.equal(spike.layer, 'spike');
    assert.ok(spike.intensity >= 0.72);
    assert.equal(notifications, 1);

    const calm = engine.publishLiveSyncedMood({
      facePreset: 'neutral',
      brainDominant: 'lonely',
      brainSecondary: 'wistful',
      attitude: 'seeking_closeness',
      rawLayer: 'resting',
      arousal: 0.25,
      valence: -0.35,
      nowMs: 1200,
    });
    assert.equal(calm.compoundLabel, 'quiet longing');
    assert.equal(calm.layer, 'calm');
    assert.equal(calm.legacyMood, 'sad');
    assert.equal(notifications, 2);

    const snap = buildLiveSyncedMood({
      facePreset: 'pouty_cheeks',
      brainDominant: 'pouty',
      brainSecondary: 'shy',
      attitude: 'sulky',
      rawLayer: 'lingering',
      lingeringIntensity: 0.62,
      grudgeScore: 0.58,
      arousal: 0.55,
      valence: -0.3,
      nowMs: 2000,
    });
    assert.equal(snap.compoundLabel, 'puffed-cheek pout');
    assert.equal(snap.layer, 'lingering');
    assert.ok(snap.intensity >= 0.58);

    unsub();
  });

  it('computes live secondaryTint blends inside MiEmotionStateEngine.tick() for mixed emotional states', () => {
    const engine = new MiEmotionStateEngine();
    let t = 50_000;
    // Build grudge, then warm up with a caress to create conflicted tsundere/shy tension
    for (let i = 0; i < 6; i++) {
      t += 200;
      engine.recordPoke(t);
    }
    engine.recordCaress(t + 400);
    engine.recordCaress(t + 1200);
    const out = engine.tick(0.1, t + 5000, 'neutral', false);
    assert.equal(out.layer, 'lingering');
    assert.ok(out.secondaryTint !== null && out.secondaryWeight > 0, 'expected live secondary emotional blend');
  });
});
