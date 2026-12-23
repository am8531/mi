import test from 'node:test';
import assert from 'node:assert/strict';
import {
  detectUserOffenseSeverity,
  detectUserWarmthKind,
  MiEmotionStateEngine,
  type EffectiveEmotionResolution,
} from './miEmotionState';
import { miConfigRef } from '../config/miTuneConfig';

function makeRes(): EffectiveEmotionResolution {
  return {
    preset: 'neutral',
    layer: 'resting',
    urgent: false,
    handPose: null,
    emoteGlyph: null,
    secondaryTint: null,
    secondaryWeight: 0,
    allowMicroHabits: true,
    isSharpFlinch: false,
  };
}

test('4-stage poke escalation builds grudge and lingers past 2.5s without instant reset', () => {
  const prevPersistence = miConfigRef.current.brain.emotionalPersistenceSec;
  const prevDwell = miConfigRef.current.brain.minDwellHysteresisSec;
  miConfigRef.current.brain.emotionalPersistenceSec = 65;
  miConfigRef.current.brain.minDwellHysteresisSec = 2.4;

  try {
    const engine = new MiEmotionStateEngine();
    const res = makeRes();
    let t = 10_000;

    // Tier 1 (1 poke): brief startled_pinprick, grudge = 0, ZERO hearts
    const p1 = engine.recordPoke(t);
    assert.equal(p1.tier, 1);
    assert.equal(p1.acutePreset, 'startled_pinprick');
    assert.equal(p1.grudgeScore, 0);
    assert.equal(p1.heartsAllowed, false);

    // Tier 2 (2nd poke): pouty_cheeks, grudge > 0.25
    t += 500;
    const p2 = engine.recordPoke(t);
    assert.equal(p2.tier, 2);
    assert.equal(p2.acutePreset, 'pouty_cheeks');
    assert.ok(p2.grudgeScore >= 0.28);
    assert.equal(p2.heartsAllowed, false);

    // Tier 3 (pokes 3, 4, 5): 5th poke enters huffy_glare with hands_hips_pout
    for (let i = 0; i < 3; i += 1) {
      t += 400;
      engine.recordPoke(t);
    }
    assert.equal(engine.getRecentPokeCount(), 5);
    assert.ok(engine.getGrudgeScore() >= 0.56);

    // 4.5s later (past old 2.5s reset AND past 4.0s acute TTL): MUST still be grudging!
    for (let step = 0; step < 45; step += 1) {
      t += 100;
      engine.tick(0.1, t, 'neutral', false, res);
    }
    assert.ok(engine.getGrudgeScore() > 0.45, 'grudge must linger past 4.5s');
    assert.equal(res.layer, 'lingering');
    assert.notEqual(res.preset, 'neutral');
    assert.equal(res.allowMicroHabits, false, 'idle micro-habits suppressed while grudging');

    // Tier 4 (4 more pokes -> 9 total): tsundere_avert / gloomy_shadow + hands_tsundere_turn
    let p9 = engine.recordPoke((t += 300));
    for (let i = 0; i < 3; i += 1) {
      p9 = engine.recordPoke((t += 300));
    }
    assert.equal(p9.tier, 4);
    assert.equal(p9.handPose, 'hands_tsundere_turn');
    assert.ok(p9.grudgeScore >= 0.84);
  } finally {
    miConfigRef.current.brain.emotionalPersistenceSec = prevPersistence;
    miConfigRef.current.brain.minDwellHysteresisSec = prevDwell;
  }
});

test('Deep Tier-4 grudge decays gradually through natural stages and never permanently locks', () => {
  const prevPersistence = miConfigRef.current.brain.emotionalPersistenceSec;
  const prevDwell = miConfigRef.current.brain.minDwellHysteresisSec;
  miConfigRef.current.brain.emotionalPersistenceSec = 65;
  miConfigRef.current.brain.minDwellHysteresisSec = 2.4;

  try {
    const engine = new MiEmotionStateEngine();
    const res = makeRes();
    let t = 50_000;

    for (let i = 0; i < 9; i += 1) {
      t += 250;
      engine.recordPoke(t);
    }
    assert.ok(engine.getGrudgeScore() >= 0.84);

    const observedStages = new Set<string>();
    // Simulate 110 seconds in 0.25s steps
    for (let step = 0; step < 440; step += 1) {
      t += 250;
      engine.tick(0.25, t, 'neutral', false, res);
      observedStages.add(res.preset);
    }

    assert.ok(observedStages.has('tsundere_avert'), 'visits tsundere_avert');
    assert.ok(observedStages.has('huffy_glare'), 'steps down to huffy_glare');
    assert.ok(observedStages.has('pouty_cheeks'), 'steps down to pouty_cheeks');
    assert.ok(observedStages.has('skeptical_squint'), 'steps down to skeptical_squint');
    assert.equal(engine.getGrudgeScore(), 0, 'grudge fully decays to 0 (no permanent lock-in)');
    assert.equal(res.preset, 'neutral', 'eventually returns cleanly to neutral');
    assert.equal(res.allowMicroHabits, true, 'idle micro-habits re-enabled once calm');
  } finally {
    miConfigRef.current.brain.emotionalPersistenceSec = prevPersistence;
    miConfigRef.current.brain.minDwellHysteresisSec = prevDwell;
  }
});

test('High-grudge first caress meets tsundere resistance before second caress reconciles', () => {
  const engine = new MiEmotionStateEngine();
  let t = 20_000;
  for (let i = 0; i < 7; i += 1) {
    t += 200;
    engine.recordPoke(t);
  }
  assert.ok(engine.getGrudgeScore() > 0.65);

  // First caress while grudge > 0.6 -> tsundere resistance, ZERO hearts
  const c1 = engine.recordCaress((t += 500));
  assert.equal(c1.resisted, true);
  assert.equal(c1.reconciled, false);
  assert.equal(c1.acutePreset, 'tsundere_avert');
  assert.equal(c1.heartsAllowed, false);

  // Second caress -> softens & reconciles!
  const c2 = engine.recordCaress((t += 1500));
  assert.equal(c2.resisted, false);
  assert.equal(c2.reconciled, true);
  assert.equal(c2.heartsAllowed, true);
  assert.ok(c2.grudgeScore < c1.grudgeScore);
});

test('Apology and Pocket gift melt grudge and shift to warm/shy lingering state', () => {
  const engine = new MiEmotionStateEngine();
  let t = 30_000;
  for (let i = 0; i < 6; i += 1) {
    t += 200;
    engine.recordPoke(t);
  }
  const beforeApology = engine.getGrudgeScore();
  assert.ok(beforeApology >= 0.56);

  const apology = engine.recordApology((t += 500));
  assert.equal(apology.wasGrudging, true);
  assert.equal(apology.fullyForgiven, true);
  assert.equal(engine.getGrudgeScore(), 0);
  assert.equal(engine.getRecentPokeCount(), 0);

  // Build grudge again and verify Pocket gift melts it
  for (let i = 0; i < 5; i += 1) {
    t += 200;
    engine.recordPoke(t);
  }
  const beforeGift = engine.getGrudgeScore();
  const gift = engine.recordGift((t += 500));
  assert.equal(gift.wasGrudging, true);
  assert.ok(gift.remainingGrudge < beforeGift);
});

test('Anti-jitter dwell hysteresis blocks rapid non-urgent expression flapping', () => {
  const prevDwell = miConfigRef.current.brain.minDwellHysteresisSec;
  miConfigRef.current.brain.minDwellHysteresisSec = 2.4;
  try {
    const engine = new MiEmotionStateEngine();
    const res = makeRes();
    let t = 1000;

    // Initial tick adopts resting base immediately
    engine.tick(0.016, t, 'neutral', false, res);
    assert.equal(res.preset, 'neutral');

    // Attempt to switch resting base after only 1.0s -> held at neutral due to 2.4s min dwell
    t += 1000;
    engine.tick(0.016, t, 'curious_headtilt', false, res);
    assert.equal(res.preset, 'neutral');

    // After minDwell (2.4s) + stability window (220ms), non-urgent switch commits cleanly
    t += 1600;
    engine.tick(0.016, t, 'curious_headtilt', false, res);
    assert.equal(res.preset, 'curious_headtilt');
  } finally {
    miConfigRef.current.brain.minDwellHysteresisSec = prevDwell;
  }
});

test('formatSlot1EmotionHeader includes full live state and sulky directive during grudge', () => {
  const engine = new MiEmotionStateEngine();
  let t = 40_000;
  for (let i = 0; i < 6; i += 1) {
    t += 200;
    engine.recordPoke(t);
  }
  engine.tick(0.05, t + 50, 'neutral', false);

  const header = engine.formatSlot1EmotionHeader({
    affection: 0.42,
    focusTarget: 'lantern',
    weather: 'drizzle',
  });
  assert.match(header, /Current mood:/);
  assert.match(header, /Face:/);
  assert.match(header, /Grudge\/Pokes:/);
  assert.match(header, /6 recent pokes/);
  assert.match(header, /Affection: 0\.42/);
  assert.match(header, /Looking at: lantern/);
  assert.match(header, /Weather: drizzle/);
  assert.match(header, /pouty\/tsundere\/guarded/i);
});

test('detectUserOffenseSeverity and recordChatOffense escalate grudge on insults without false positives', () => {
  assert.equal(detectUserOffenseSeverity('you are so cute'), null);
  assert.equal(detectUserOffenseSeverity("you're not stupid"), null);
  assert.equal(detectUserOffenseSeverity('i hate rain'), null);
  assert.equal(detectUserOffenseSeverity('the blocks are mean'), null);
  assert.equal(detectUserOffenseSeverity('sorry i was rude'), null);

  assert.equal(detectUserOffenseSeverity("well look behind you, you can play the carousel then it won't be quiet anymore"), null);
  assert.equal(detectUserOffenseSeverity('annoying'), 'mild');
  assert.equal(detectUserOffenseSeverity("you're dumb"), 'moderate');
  assert.equal(detectUserOffenseSeverity('i hate you'), 'strong');

  const engine = new MiEmotionStateEngine();
  const res = makeRes();
  let t = 60_000;

  const first = engine.recordChatOffense('moderate', t);
  assert.ok(first.grudgeScore >= 0.38);
  assert.equal(first.heartsAllowed, false);
  assert.equal(first.emoteGlyph, 'anger');

  const second = engine.recordChatOffense('strong', (t += 1000));
  assert.ok(second.grudgeScore >= 0.85, 'repeated insults stack grudge upward');
  assert.equal(second.handPose, 'hands_tsundere_turn');

  engine.tick(0.2, (t += 200), 'neutral', false, res);
  assert.ok(engine.getGrudgeScore() > 0.8);
  assert.equal(res.allowMicroHabits, false);
});

test('recordDialogueTurn grudge escalates across repeated annoyed turns when escalateGrudge is true', () => {
  const engine = new MiEmotionStateEngine();
  engine.recordDialogueTurn({
    acutePreset: 'pouty_cheeks',
    category: 'grudge',
    intensity: 0.45,
    escalateGrudge: true,
    nowMs: 1000,
  });
  const g1 = engine.getGrudgeScore();
  engine.recordDialogueTurn({
    acutePreset: 'huffy_glare',
    category: 'grudge',
    intensity: 0.45,
    escalateGrudge: true,
    nowMs: 2500,
  });
  const g2 = engine.getGrudgeScore();
  assert.ok(g2 > g1, `expected grudge to escalate (${g1} -> ${g2})`);
  assert.ok(g2 >= 0.45, `expected accumulated grudge >= 0.45, got ${g2}`);
});

test('detectUserWarmthKind and recordWarmMoment build emotional bond and select distinct warm expressions', () => {
  assert.equal(detectUserWarmthKind("you're not cute"), null);
  assert.equal(detectUserWarmthKind("you're dumb"), null);
  assert.equal(detectUserWarmthKind("you're so cute"), 'compliment');
  assert.equal(detectUserWarmthKind('good job on that sketch'), 'praise_work');
  assert.equal(detectUserWarmthKind('i love you'), 'love_affection');
  assert.equal(detectUserWarmthKind('i missed you'), 'miss_you');
  assert.equal(detectUserWarmthKind("it's okay, i'm right here"), 'comfort');

  const engine = new MiEmotionStateEngine();
  const initialBond = engine.getBondLevel();
  const praise = engine.recordWarmMoment('praise_work', 1000);
  assert.equal(praise.acutePreset, 'proud_puff');
  assert.ok(praise.bondLevel > initialBond);
  assert.equal(engine.getSharedMomentsCount(), 1);

  const comp = engine.recordWarmMoment('compliment', 2000);
  assert.ok(
    comp.acutePreset === 'flustered_blush' || comp.acutePreset === 'embarrassed_hide',
    `expected flustered_blush or embarrassed_hide, got ${comp.acutePreset}`,
  );
  assert.ok(comp.bondLevel > praise.bondLevel);

  const comfort = engine.recordWarmMoment('comfort', 3000);
  assert.equal(comfort.acutePreset, 'touched_teary');
  assert.equal(engine.getSharedMomentsCount(), 3);
  assert.match(engine.formatSlot1EmotionHeader({ affection: 0.7 }), /Bond:/);
});
