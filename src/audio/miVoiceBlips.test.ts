import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  VOICE_BASE_REGISTER_HZ,
  computeKeyClickParams,
  computeVoiceBlipParams,
} from './miVoiceBlips.ts';

describe('miVoiceBlips — higher-pitched, emotion-diverse Yumi voice', () => {
  it('uses a brighter ~610Hz base register with distinct pitch contours, harmonics, and tempos per feeling', () => {
    const neutral = computeVoiceBlipParams('neutral', 97, 'warm');
    const happy = computeVoiceBlipParams('happy', 97, 'warm');
    const giddy = computeVoiceBlipParams('happy', 97, 'warm', 'joyful_giddy');
    const surprised = computeVoiceBlipParams('surprised', 97, 'warm');
    const curious = computeVoiceBlipParams('curious', 97, 'warm');
    const sad = computeVoiceBlipParams('sad', 97, 'warm');
    const sleepy = computeVoiceBlipParams('sleepy', 97, 'warm');
    const annoyed = computeVoiceBlipParams('annoyed', 97, 'warm');
    const smug = computeVoiceBlipParams('smug', 97, 'warm');
    const shy = computeVoiceBlipParams('curious', 97, 'warm', 'shy_avert');

    // All voices stay pure sine fundamentals with soft bounded gain
    for (const p of [neutral, happy, giddy, surprised, curious, sad, sleepy, annoyed, smug, shy]) {
      assert.equal(p.waveform, 'sine', 'fundamental must stay pure sine');
      assert.ok(p.gain <= 0.05, `expected soft peak gain <= 0.05, got ${p.gain}`);
      assert.ok(Number.isFinite(p.freqHz) && Number.isFinite(p.midFreqHz) && Number.isFinite(p.endFreqHz));
    }

    // Brighter register than legacy 470Hz
    assert.ok(VOICE_BASE_REGISTER_HZ >= 580 && VOICE_BASE_REGISTER_HZ <= 650);
    assert.ok(neutral.freqHz >= 545 && neutral.freqHz <= 675);

    // Distinct pitch hierarchy & contours across feelings
    assert.ok(surprised.freqHz > happy.freqHz);
    assert.ok(happy.freqHz > neutral.freqHz + 60);
    assert.ok(giddy.freqHz > happy.freqHz + 25);
    assert.ok(sad.freqHz < neutral.freqHz - 70);
    assert.ok(sleepy.freqHz < sad.freqHz);
    assert.ok(curious.endFreqHz > curious.freqHz * 1.08, 'curious rises gently like a question');
    assert.ok(sad.endFreqHz < sad.freqHz * 0.92, 'sad droops downward softly');
    assert.ok(annoyed.durationSec < neutral.durationSec, 'annoyed is crisp and clipped');
    assert.ok(sleepy.durationSec > neutral.durationSec * 1.4, 'sleepy lingers softly');
    assert.equal(smug.contour, 'bounce');
    assert.equal(shy.contour, 'arc');
    assert.ok(shy.gain < neutral.gain, 'shy voice is softer');
    assert.ok(giddy.harmonicMix > neutral.harmonicMix && sad.harmonicMix === 0);
  });

  it('scales pitch cleanly with VoicePitchOption', () => {
    const low = computeVoiceBlipParams('neutral', 101, 'low');
    const bright = computeVoiceBlipParams('neutral', 101, 'bright');
    assert.ok(bright.freqHz > low.freqHz * 1.14 && bright.freqHz < low.freqHz * 1.22);
  });

  it('produces short subtle key click parameters', () => {
    const click = computeKeyClickParams(104);
    assert.ok(click.durationSec <= 0.025);
    assert.ok(click.gain > 0 && click.gain <= 0.04);
    assert.ok(click.endFreqHz < click.freqHz);
  });
});
