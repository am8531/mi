import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  MI_CARESS_LINES,
  MI_CARESS_PARTICLE_THROTTLE_MS,
  MI_CARESS_SPEECH_COOLDOWN_MS,
  MI_POKE_LINES,
  createMiTouchMachineState,
  onMiPointerDown,
  onMiPointerMove,
  onMiPointerUpOrCancel,
  selectMiCaressReaction,
  selectMiPokeReaction,
} from './miTouchGesture';

describe('miTouchGesture state machine (strict poke vs. caress mutual exclusion)', () => {
  it('enters pending_mi on pointerdown without triggering poke or caress immediately', () => {
    const st = createMiTouchMachineState();
    onMiPointerDown(st, 1000, 200, 300, 'head');

    assert.equal(st.phase, 'pending_mi');
    assert.equal(st.cumulativeStrokePx, 0);
    assert.equal(st.didCaressThisGesture, false);
  });

  it('fires ONLY poke on a quick clean tap (<= 300ms and < 16px stroke)', () => {
    const st = createMiTouchMachineState();
    onMiPointerDown(st, 1000, 200, 300, 'cheek');
    const moveOut = onMiPointerMove(st, 1060, 204, 303, true);
    assert.equal(moveOut.phase, 'pending_mi');
    assert.equal(moveOut.emitCaressParticle, false);
    assert.equal(moveOut.emitCaressSpeech, false);
    assert.equal(moveOut.lockOrbit, false);

    const rel = onMiPointerUpOrCancel(st, 1140);
    assert.equal(rel.action, 'poke');
    assert.equal(st.phase, 'idle');
    assert.equal(st.didCaressThisGesture, false);
  });

  it('preserves beret_tap when quick-tapping Mi beret', () => {
    const st = createMiTouchMachineState();
    onMiPointerDown(st, 1000, 200, 240, 'beret');
    const rel = onMiPointerUpOrCancel(st, 1120);
    assert.equal(rel.action, 'beret_tap');
  });

  it('ignores tiny mobile touch jitter (< 24px) and does not fire poke if stroke >= 16px', () => {
    const st = createMiTouchMachineState();
    onMiPointerDown(st, 1000, 200, 300, 'head');
    const m1 = onMiPointerMove(st, 1200, 210, 300, true); // 10px
    assert.equal(m1.phase, 'pending_mi');
    assert.equal(m1.emitCaressParticle, false);

    const m2 = onMiPointerMove(st, 1250, 220, 300, true); // 20px (< 24px)
    assert.equal(m2.phase, 'pending_mi');
    assert.equal(m2.emitCaressParticle, false);

    // Release with 20px (>= 16px) -> neither caress nor poke
    const rel = onMiPointerUpOrCancel(st, 1280);
    assert.equal(rel.action, 'none');
  });

  it('requires BOTH >= 28px stroke AND >= 160ms elapsed AND near Mi to enter caressing, locks orbit, and NEVER fires poke on release', () => {
    const st = createMiTouchMachineState();
    onMiPointerDown(st, 1000, 200, 300, 'head');

    // Fast swipe >= 30px at only 80ms -> must NOT enter caressing yet
    const fastSwipe = onMiPointerMove(st, 1080, 232, 300, true);
    assert.equal(fastSwipe.phase, 'pending_mi');
    assert.equal(fastSwipe.emitCaressParticle, false);
    assert.equal(fastSwipe.lockOrbit, false);

    // Deliberate continuation at 180ms still near Mi -> enters caressing!
    const rubStart = onMiPointerMove(st, 1180, 224, 300, true);
    assert.equal(rubStart.phase, 'caressing');
    assert.equal(rubStart.lockOrbit, true);
    assert.equal(rubStart.emitCaressParticle, true);
    assert.equal(rubStart.emitCaressSpeech, true);
    assert.equal(st.didCaressThisGesture, true);

    // Throttling: 200ms later -> no particle, no speech
    const rubTooSoon = onMiPointerMove(st, 1380, 240, 300, true);
    assert.equal(rubTooSoon.emitCaressParticle, false);
    assert.equal(rubTooSoon.emitCaressSpeech, false);
    assert.equal(rubTooSoon.lockOrbit, true);

    // 460ms after rubStart -> particle emits, speech still on 3.5s cooldown
    const rubParticleOnly = onMiPointerMove(
      st,
      1180 + MI_CARESS_PARTICLE_THROTTLE_MS + 10,
      220,
      300,
      true,
    );
    assert.equal(rubParticleOnly.emitCaressParticle, true);
    assert.equal(rubParticleOnly.emitCaressSpeech, false);

    // 3600ms after rubStart -> speech allowed again
    const rubSpeechAgain = onMiPointerMove(
      st,
      1180 + MI_CARESS_SPEECH_COOLDOWN_MS + 100,
      245,
      300,
      true,
    );
    assert.equal(rubSpeechAgain.emitCaressParticle, true);
    assert.equal(rubSpeechAgain.emitCaressSpeech, true);

    // Release after caressing -> NEVER fires poke!
    const rel = onMiPointerUpOrCancel(st, 1180 + MI_CARESS_SPEECH_COOLDOWN_MS + 150);
    assert.equal(rel.action, 'caress_end');
    assert.equal(rel.lockOrbit, false);
    assert.equal(st.phase, 'idle');
    assert.equal(st.didCaressThisGesture, false);
  });

  it('transitions to orbiting when user drags far off Mi and never pokes on release', () => {
    const st = createMiTouchMachineState();
    onMiPointerDown(st, 1000, 200, 300, 'body');
    const dragAway = onMiPointerMove(st, 1090, 250, 300, false);
    assert.equal(dragAway.phase, 'orbiting');
    assert.equal(dragAway.lockOrbit, false);
    assert.equal(dragAway.emitCaressParticle, false);

    const rel = onMiPointerUpOrCancel(st, 1120);
    assert.equal(rel.action, 'none');
  });
});

describe('poke vs. caress reaction pool strict separation', () => {
  it('poke reactions NEVER spawn hearts, NEVER use happy/sleepy mood, and NEVER speak warm/squishy lines', () => {
    for (let streak = 1; streak <= 5; streak++) {
      for (let i = 0; i < MI_POKE_LINES.length; i++) {
        const r = selectMiPokeReaction(streak, i);
        assert.equal(r.interactionType, 'poke');
        assert.equal(r.hearts, false);
        assert.notEqual(r.mood, 'happy');
        assert.notEqual(r.mood, 'sleepy');
        assert.notEqual(r.rigEmotion, 'happy');
        assert.notEqual(r.rigEmotion, 'sleepy');
        assert.ok(['exclaim', 'anger'].includes(r.emoteGlyph));
        assert.ok(!/warm|squishy|nice|stay/i.test(r.text), `Unexpected affection word in poke line: ${r.text}`);
      }
    }
  });

  it('caress reactions ALWAYS spawn hearts, NEVER use annoyed/pouty mood, and ONLY speak warm lines', () => {
    for (let i = 0; i < MI_CARESS_LINES.length * 2; i++) {
      const r = selectMiCaressReaction(i);
      assert.equal(r.interactionType, 'caress');
      assert.equal(r.hearts, true);
      assert.ok(r.mood === 'happy' || r.mood === 'sleepy');
      assert.ok(['happy', 'shy', 'sleepy'].includes(r.rigEmotion));
      assert.equal(r.emoteGlyph, 'heart');
      assert.ok(MI_CARESS_LINES.includes(r.text));
      assert.ok(!/poke|ow|stop|what/i.test(r.text), `Unexpected poke word in caress line: ${r.text}`);
    }
  });
});
