import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  areEmotionsParadoxical,
  buildLiveSyncedMood,
  createRestingEmotionStabilizer,
  formatCompoundEmotionLabel,
  mapPresetToEmotionPair,
  stepRestingEmotionStabilizer,
} from './emotionSync.ts';
import { MI_EMOTIONS, type MiEmotionId } from './miEmotions.ts';
import { MiEmotionStateEngine } from './miEmotionState.ts';
import { worldStore } from '../store/worldStore.ts';
import {
  buildBobHairOutlineGeometry,
  buildHuggingBobHairGeometry,
} from '../components/MiCharacterModel.ts';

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

  it('syncRestingMoodSilently updates legacy mood without triggering timed reactions', () => {
    worldStore.anim.reactionEmotion = null;
    worldStore.anim.reactionExpiresAt = 0;

    worldStore.syncRestingMoodSilently('happy');
    assert.equal(worldStore.getState().mood, 'happy');
    assert.equal(worldStore.anim.reactionEmotion, null);

    worldStore.syncRestingMoodSilently('sad');
    assert.equal(worldStore.getState().mood, 'sad');
    assert.equal(worldStore.anim.reactionEmotion, null);

    worldStore.syncRestingMoodSilently('sleepy');
    assert.equal(worldStore.getState().mood, 'sleepy');
    assert.equal(worldStore.anim.reactionEmotion, null);

    worldStore.syncRestingMoodSilently('neutral');
    assert.equal(worldStore.getState().mood, 'neutral');
    assert.equal(worldStore.anim.reactionEmotion, null);
  });

  it('stepRestingEmotionStabilizer blocks 1-second paradoxical cycling across cozy, sleepy_drowsy, and sad', () => {
    const makeScores = (overrides: Partial<Record<MiEmotionId, number>>): Record<MiEmotionId, number> => {
      const out = {} as Record<MiEmotionId, number>;
      for (const id of MI_EMOTIONS) out[id] = -1.5;
      return Object.assign(out, overrides);
    };

    const st = createRestingEmotionStabilizer('cozy', 'tender');

    // t=1000: calm cozy wins cleanly
    const s0 = stepRestingEmotionStabilizer(st, {
      scores: makeScores({ cozy: 0.4, tender: 0.25, sleepy_drowsy: 0.9, sad: 0.95 }),
      nowMs: 1000,
      allowSleepy: false,
      allowDeepSad: false,
    });
    assert.equal(s0.dominant, 'cozy');
    assert.equal(areEmotionsParadoxical(s0.dominant, s0.secondary), false);

    // t=2000 (1s later): noisy spike toward wistful/lonely/sleepy must NOT flip her paradoxically!
    const s1 = stepRestingEmotionStabilizer(st, {
      scores: makeScores({ cozy: 0.1, wistful: 0.35, lonely: 0.32, sleepy_drowsy: 0.85, sad: 0.95 }),
      nowMs: 2000,
      allowSleepy: true,
      allowDeepSad: true,
    });
    assert.equal(s1.dominant, 'cozy', 'paradoxical flip must be blocked within 1s');
    assert.equal(areEmotionsParadoxical(s1.dominant, s1.secondary), false);

    // t=3500: even with large margin, dwell < 8.5s still prevents paradoxical whiplash
    const s2 = stepRestingEmotionStabilizer(st, {
      scores: makeScores({ cozy: -0.2, sad: 0.65, lonely: 0.45 }),
      nowMs: 3500,
      allowSleepy: false,
      allowDeepSad: true,
    });
    assert.equal(s2.dominant, 'cozy');

    // Genuine sustained sadness after >= 8.5s dwell and >= 1.8s sustained lead transitions smoothly
    stepRestingEmotionStabilizer(st, {
      scores: makeScores({ cozy: -0.3, sad: 0.55, lonely: 0.45 }),
      nowMs: 9000,
      allowSleepy: false,
      allowDeepSad: true,
    });
    const s3 = stepRestingEmotionStabilizer(st, {
      scores: makeScores({ cozy: -0.3, sad: 0.55, lonely: 0.45 }),
      nowMs: 11_000,
      allowSleepy: false,
      allowDeepSad: true,
    });
    assert.equal(s3.dominant, 'sad');
    assert.equal(s3.secondary, 'lonely');
  });

  it('late-night calm lingering uses quiet daydreaming instead of forcing sleepy_heavy', () => {
    const engine = new MiEmotionStateEngine();
    const res = engine.tick(0.1, 10_000, 'neutral', true);
    assert.equal(res.preset, 'daydreaming');
    assert.notEqual(res.preset, 'sleepy_heavy');
  });

  it('seals the hair crown pole completely in both hair and outline geometries with upward +Y cap normals', () => {
    for (const [label, geo] of [
      ['hair', buildHuggingBobHairGeometry()],
      ['hairOutline', buildBobHairOutlineGeometry()],
    ] as const) {
      const pos = geo.getAttribute('position');
      const norm = geo.getAttribute('normal');
      const idx = geo.getIndex();
      assert.ok(pos && norm && idx, `${label} must have position, normal, and index attributes`);

      // Find the outer crown apex vertex at x=0, z=0, y > 0.67
      let apexIdx = -1;
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const y = pos.getY(i);
        const z = pos.getZ(i);
        if (Math.abs(x) < 1e-6 && Math.abs(z) < 1e-6 && y > 0.67) {
          apexIdx = i;
          break;
        }
      }
      assert.notEqual(apexIdx, -1, `${label} must include a central outer crown apex vertex (0, crownY, 0)`);
      assert.ok(norm.getY(apexIdx) > 0.95, `${label} crown apex normal must point straight upward (+Y)`);

      // Count cap triangles touching the crown apex (must equal BOB_PHI_SAMPLES.length - 1 = 22)
      let capTris = 0;
      for (let t = 0; t < idx.count; t += 3) {
        if (idx.getX(t) === apexIdx || idx.getY(t) === apexIdx || idx.getZ(t) === apexIdx) {
          capTris++;
        }
      }
      assert.equal(capTris, 22, `${label} crown apex must seal all 22 top-ring segments with zero hole`);
    }
  });
});
