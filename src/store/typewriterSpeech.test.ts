import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  computeTypewriterStepDelayMs,
  computeTypewriterTiming,
  worldStore,
} from './worldStore';

describe('Premade dialogue slow typewriter & mood-paced blips', () => {
  it('scales character pacing, leading ellipsis beats, and blip strides by mood', () => {
    const sleepy = computeTypewriterTiming('sleepy', 'sleepy_heavy', 32);
    const neutral = computeTypewriterTiming('curious', 'curious_headtilt', 32);
    const annoyed = computeTypewriterTiming('annoyed', 'huffy_glare', 32);
    const shy = computeTypewriterTiming('happy', 'shy_avert', 32);

    assert.ok(sleepy.baseCharMs > neutral.baseCharMs, 'sleepy pacing should be slower than neutral');
    assert.ok(shy.baseCharMs > annoyed.baseCharMs, 'shy pacing should be slower than clipped annoyed');
    assert.ok(sleepy.leadBeatMs > neutral.leadBeatMs, 'sleepy leading ellipsis beat should linger longer');
    assert.ok(annoyed.blipStride <= neutral.blipStride, 'clipped moods should blip at least as tightly');
  });

  it('pauses noticeably longer on sentence punctuation, dashes, commas, and mid-ellipsis', () => {
    const timing = computeTypewriterTiming('curious', 'gentle_smile', 32);
    const charDelay = computeTypewriterStepDelayMs('a', 'b', timing);
    const commaDelay = computeTypewriterStepDelayMs(',', ' ', timing);
    const dashDelay = computeTypewriterStepDelayMs('—', ' ', timing);
    const periodDelay = computeTypewriterStepDelayMs('.', ' ', timing);
    const ellipsisDelay = computeTypewriterStepDelayMs('.', '.', timing);

    assert.ok(commaDelay > charDelay);
    assert.ok(ellipsisDelay > commaDelay);
    assert.ok(dashDelay > commaDelay);
    assert.ok(periodDelay > dashDelay);
  });

  it('typeSpeech sets full text cleanly in headless mode and increments speechSeq', () => {
    const beforeSeq = worldStore.getState().speechSeq;
    const ok = worldStore.typeSpeech('...oh, quiet paper today.', 'sleepy', {
      autoHideMs: 4200,
      priority: 'user',
      skipQueueCheck: true,
    });
    assert.equal(ok, true);
    const after = worldStore.getState();
    assert.equal(after.speechFullText, '...oh, quiet paper today.');
    assert.equal(after.speechVisible, true);
    assert.equal(after.speechSeq, beforeSeq + 1);
  });
});
