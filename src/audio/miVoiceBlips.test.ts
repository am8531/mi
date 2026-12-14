import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { computeKeyClickParams, computeVoiceBlipParams } from './miVoiceBlips.ts';

describe('miVoiceBlips', () => {
  it('uses pure sine waves in a tight warm register with subtle mood pitch nudges and soft gain', () => {
    const neutralA = computeVoiceBlipParams('neutral', 97, 'warm');
    const neutralB = computeVoiceBlipParams('neutral', 102, 'warm');
    const happy = computeVoiceBlipParams('happy', 97, 'warm');
    const sleepy = computeVoiceBlipParams('sleepy', 97, 'warm');
    const annoyed = computeVoiceBlipParams('annoyed', 97, 'warm');

    for (const p of [neutralA, neutralB, happy, sleepy, annoyed]) {
      assert.equal(p.waveform, 'sine', 'all voice blips must use pure sine waveform');
      assert.ok(p.gain <= 0.045, `expected peak gain <= 0.045, got ${p.gain}`);
    }

    assert.ok(neutralA.freqHz >= 430 && neutralA.freqHz <= 510);
    assert.ok(Math.abs(neutralA.freqHz - neutralB.freqHz) <= 44, 'per-letter variation should stay within ±22Hz');
    assert.ok(Math.abs(happy.freqHz - neutralA.freqHz - 30) < 1, 'happy should nudge +30Hz');
    assert.ok(Math.abs(neutralA.freqHz - sleepy.freqHz - 35) < 1, 'sleepy should nudge -35Hz');
    assert.ok(annoyed.durationSec < neutralA.durationSec, 'annoyed should decay slightly faster');
    assert.ok(annoyed.durationSec <= 0.032, `expected pouty/annoyed duration <= 32ms, got ${annoyed.durationSec}`);
  });

  it('scales pitch gently with VoicePitchOption', () => {
    const low = computeVoiceBlipParams('neutral', 101, 'low');
    const bright = computeVoiceBlipParams('neutral', 101, 'bright');
    assert.ok(bright.freqHz > low.freqHz * 1.1 && bright.freqHz < low.freqHz * 1.2);
  });

  it('produces short subtle key click parameters', () => {
    const click = computeKeyClickParams(104);
    assert.ok(click.durationSec <= 0.025);
    assert.ok(click.gain > 0 && click.gain <= 0.04);
    assert.ok(click.endFreqHz < click.freqHz);
  });
});
