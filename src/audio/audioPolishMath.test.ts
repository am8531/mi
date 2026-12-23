import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  computeBgmDuckTarget,
  computeEraAudioProfile,
  computeFoleyVariation,
  isQuietBgmEmotion,
} from './audioPolishMath.ts';

describe('audioPolishMath — BGM ducking, era crossfades & foley variation', () => {
  it('ducks BGM smoothly when speaking, reading mail, or in quiet emotional states', () => {
    const calmDay = computeBgmDuckTarget({
      isSpeaking: false,
      mailOpen: false,
      quietEmotion: false,
      era: 'daylight_void',
    });
    const speaking = computeBgmDuckTarget({
      isSpeaking: true,
      mailOpen: false,
      quietEmotion: false,
      era: 'daylight_void',
    });
    const mail = computeBgmDuckTarget({
      isSpeaking: false,
      mailOpen: true,
      quietEmotion: false,
      era: 'daylight_void',
    });
    const quiet = computeBgmDuckTarget({
      isSpeaking: false,
      mailOpen: false,
      quietEmotion: true,
      era: 'daylight_void',
    });

    assert.equal(calmDay.gainScale, 1.0);
    assert.ok(speaking.gainScale < 0.65 && speaking.timeConstantSec < calmDay.timeConstantSec);
    assert.ok(mail.gainScale < speaking.gainScale);
    assert.ok(quiet.gainScale < calmDay.gainScale && quiet.lowpassHz < calmDay.lowpassHz);

    assert.equal(isQuietBgmEmotion('lonely'), true);
    assert.equal(isQuietBgmEmotion('wistful'), true);
    assert.equal(isQuietBgmEmotion('happy'), false);
  });

  it('gives each Project Carousel era a distinct acoustic profile for smooth crossfades', () => {
    const winter = computeEraAudioProfile('ep12_winter');
    const day = computeEraAudioProfile('daylight_void');
    const twilight = computeEraAudioProfile('twilight');
    const whiteVoid = computeEraAudioProfile('white_void');

    assert.ok(day.lowpassHz > winter.lowpassHz);
    assert.ok(winter.lowpassHz > twilight.lowpassHz);
    assert.ok(twilight.lowpassHz > whiteVoid.lowpassHz);
    assert.ok(whiteVoid.gainMul < twilight.gainMul && twilight.gainMul < day.gainMul);
    // Soft snow crunch in winter is quieter/lower-pass than dry paper steps
    assert.ok(winter.footstepFilterHz < day.footstepFilterHz);
  });

  it('varies pitch, velocity, filter, and duration naturally across repeated foley hits', () => {
    const stepEven = computeFoleyVariation('footstep', 0, 0.25);
    const stepOdd = computeFoleyVariation('footstep', 1, 0.75);
    assert.notEqual(stepEven.pitchMul, stepOdd.pitchMul);
    assert.ok(stepOdd.pitchMul > stepEven.pitchMul);

    for (const kind of ['footstep', 'paper', 'pen', 'crank', 'latch'] as const) {
      const lo = computeFoleyVariation(kind, 2, 0.0);
      const hi = computeFoleyVariation(kind, 2, 1.0);
      assert.ok(hi.pitchMul > lo.pitchMul, `${kind} pitch should scale across rand01`);
      assert.ok(hi.gainMul > lo.gainMul, `${kind} gain should scale across rand01`);
      assert.ok(lo.gainMul >= 0.78 && hi.gainMul <= 1.2, `${kind} gain stays tasteful`);
    }
  });
});
