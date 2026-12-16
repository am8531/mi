import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CH_BLUSH,
  CH_BROW_HEIGHT_L,
  CH_BROW_HEIGHT_R,
  CH_BROW_TILT_L,
  CH_BROW_TILT_R,
  CH_CHEEK_PUFF,
  CH_EYE_OPEN_L,
  CH_EYE_OPEN_R,
  CH_GLOOM_SHADOW,
  CH_MOUTH_OPEN,
  CH_SWEAT_DROP,
  CH_TEAR_GLINT,
  EXPRESSION_CHANNEL_COUNT,
  MI_EXPRESSION_PRESET_IDS,
  MI_EXPRESSION_PRESET_LIST,
  MI_EXPRESSION_PRESETS,
  MI_HAND_POSES,
  MiExpressionRigEngine,
  pickMoETraitTint,
  resolveExpressionPresetId,
  routeDialogueExpression,
  sampleSpeechLipSync,
  selectEscalatingPokeExpression,
  selectProgressingCaressExpression,
  type ExpressionRigUpdateInput,
} from './miExpressionRig';

function makeBaseInput(overrides: Partial<ExpressionRigUpdateInput> = {}): ExpressionRigUpdateInput {
  return {
    dt: 0.016,
    elapsed: 0,
    baseExpression: 'neutral',
    primaryReaction: null,
    secondaryTint: null,
    secondaryWeight: 0,
    moeWeights: null,
    gazeX: 0,
    gazeY: 0,
    isWalking: false,
    isInspecting: false,
    isThinking: false,
    isNapping: false,
    isLateNight: false,
    isSpeaking: false,
    speechChar: '',
    speechCharIndex: 0,
    expressionIntensity: 1.0,
    asymmetricBrowsEyes: true,
    idleMicroHabitsFreq: 'off',
    speechLipSyncEnabled: true,
    sketchbookFaceFxEnabled: true,
    blinkIntervalSec: 4.0,
    blinkRateScale: 1.0,
    focusChangeSeq: 0,
    handPoseOverride: null,
    ...overrides,
  };
}

test('contains 39 distinct expression presets across 5 families with valid 28-channel Float32Arrays', () => {
  assert.equal(MI_EXPRESSION_PRESET_IDS.length, 39);
  assert.equal(MI_EXPRESSION_PRESET_LIST.length, 39);
  assert.equal(MI_HAND_POSES.length, 14);

  const familyCounts: Record<string, number> = {};
  for (const preset of MI_EXPRESSION_PRESET_LIST) {
    assert.ok(preset.channels instanceof Float32Array);
    assert.equal(preset.channels.length, EXPRESSION_CHANNEL_COUNT);
    for (let i = 0; i < EXPRESSION_CHANNEL_COUNT; i++) {
      assert.ok(Number.isFinite(preset.channels[i]), `${preset.id} channel ${i} must be finite`);
    }
    assert.ok(MI_HAND_POSES.includes(preset.handPose), `${preset.id} handPose must be valid`);
    familyCounts[preset.family] = (familyCounts[preset.family] ?? 0) + 1;
  }

  assert.equal(familyCounts.calm, 8);
  assert.equal(familyCounts.curious, 8);
  assert.equal(familyCounts.warm_shy, 9);
  assert.equal(familyCounts.playful, 6);
  assert.equal(familyCounts.grumpy_melancholy, 8);
});

test('resolves legacy emotion aliases and unknown strings safely', () => {
  assert.equal(resolveExpressionPresetId('joyful_giddy'), 'beaming_joy');
  assert.equal(resolveExpressionPresetId('bashful_flustered'), 'flustered_blush');
  assert.equal(resolveExpressionPresetId('pouty'), 'pouty_cheeks');
  assert.equal(resolveExpressionPresetId('quizzical_onebrow'), 'quizzical_onebrow');
  assert.equal(resolveExpressionPresetId('unknown_gibberish'), 'neutral');
  assert.equal(resolveExpressionPresetId(null), 'neutral');
});

test('critically-damped springs converge smoothly and epsilon dirty gate drops to false once settled', () => {
  const rig = new MiExpressionRigEngine();
  let view = rig.step(makeBaseInput({ dt: 0.016, elapsed: 0.016, primaryReaction: 'quizzical_onebrow' }));
  assert.equal(view.dirty, true);

  // Step ~2.5s of frames until springs settle
  let elapsed = 0.016;
  for (let i = 0; i < 160; i++) {
    elapsed += 0.016;
    view = rig.step(
      makeBaseInput({
        dt: 0.016,
        elapsed,
        primaryReaction: 'quizzical_onebrow',
        blinkIntervalSec: 8.0,
      }),
    );
  }

  // Asymmetric quizzical brows should have distinct L vs R brow heights
  const browDiff = Math.abs(view.channels[CH_BROW_HEIGHT_L] - view.channels[CH_BROW_HEIGHT_R]);
  assert.ok(browDiff > 0.35, `Expected asymmetric brow delta > 0.35, got ${browDiff}`);

  // Once settled (between blinks/saccades), dirty should become false on consecutive steady frames
  let cleanFrames = 0;
  for (let i = 0; i < 15; i++) {
    elapsed += 0.016;
    view = rig.step(
      makeBaseInput({
        dt: 0.016,
        elapsed,
        primaryReaction: 'quizzical_onebrow',
        blinkIntervalSec: 8.0,
      }),
    );
    if (!view.dirty) cleanFrames++;
  }
  assert.ok(cleanFrames >= 5, `Expected settled frames to skip redraws, got ${cleanFrames} clean frames`);
});

test('asymmetricBrowsEyes=false equalizes L/R eye and brow channels and glyphs cleanly', () => {
  const rig = new MiExpressionRigEngine();
  let view = rig.step(makeBaseInput());
  let elapsed = 0;
  for (let i = 0; i < 120; i++) {
    elapsed += 0.016;
    view = rig.step(
      makeBaseInput({
        dt: 0.016,
        elapsed,
        primaryReaction: 'teasing_wink',
        asymmetricBrowsEyes: false,
      }),
    );
  }
  assert.equal(view.eyeGlyphL, view.eyeGlyphR);
  assert.ok(Math.abs(view.channels[CH_EYE_OPEN_L] - view.channels[CH_EYE_OPEN_R]) < 0.01);
  assert.ok(Math.abs(view.channels[CH_BROW_HEIGHT_L] - view.channels[CH_BROW_HEIGHT_R]) < 0.01);
  assert.ok(Math.abs(view.channels[CH_BROW_TILT_L] - view.channels[CH_BROW_TILT_R]) < 0.01);
});

test('sketchbookFaceFxEnabled=false zeroes gloom, tears, sweat, cheek puff and caps blush', () => {
  const rig = new MiExpressionRigEngine();
  let view = rig.step(makeBaseInput());
  let elapsed = 0;
  for (let i = 0; i < 120; i++) {
    elapsed += 0.016;
    view = rig.step(
      makeBaseInput({
        dt: 0.016,
        elapsed,
        primaryReaction: 'gloomy_shadow',
        secondaryTint: 'flustered_blush',
        secondaryWeight: 0.45,
        sketchbookFaceFxEnabled: false,
      }),
    );
  }
  assert.ok(view.channels[CH_GLOOM_SHADOW] < 0.01);
  assert.ok(view.channels[CH_TEAR_GLINT] < 0.01);
  assert.ok(view.channels[CH_SWEAT_DROP] < 0.01);
  assert.ok(view.channels[CH_CHEEK_PUFF] < 0.01);
  assert.ok(view.channels[CH_BLUSH] <= 0.35);
});

test('MoE trait tint stays clamped <= 0.30 and blends shy blush into pouty cheeks', () => {
  const highShyWeights = new Float32Array([0.08, 0.52, 0.1, 0.1, 0.1, 0.1]);
  const tint = pickMoETraitTint(highShyWeights, 'pouty_cheeks');
  assert.equal(tint.preset, 'tsundere_avert');
  assert.ok(tint.weight > 0 && tint.weight <= 0.3);

  const rig = new MiExpressionRigEngine();
  let viewNoShy = rig.step(makeBaseInput());
  let t = 0;
  for (let i = 0; i < 100; i++) {
    t += 0.016;
    viewNoShy = rig.step(makeBaseInput({ dt: 0.016, elapsed: t, primaryReaction: 'pouty_cheeks' }));
  }
  const blushPlain = viewNoShy.channels[CH_BLUSH];

  const rigShy = new MiExpressionRigEngine();
  let viewWithShy = rigShy.step(makeBaseInput());
  t = 0;
  for (let i = 0; i < 100; i++) {
    t += 0.016;
    viewWithShy = rigShy.step(
      makeBaseInput({
        dt: 0.016,
        elapsed: t,
        primaryReaction: 'pouty_cheeks',
        moeWeights: highShyWeights,
      }),
    );
  }
  assert.ok(viewWithShy.channels[CH_BLUSH] > blushPlain + 0.03);
});

test('gaze-coupled lids lower slightly when looking down and raise brows slightly when looking up', () => {
  const rigDown = new MiExpressionRigEngine();
  const rigUp = new MiExpressionRigEngine();
  let vDown = rigDown.step(makeBaseInput());
  let vUp = rigUp.step(makeBaseInput());
  let t = 0;
  for (let i = 0; i < 100; i++) {
    t += 0.016;
    vDown = rigDown.step(makeBaseInput({ dt: 0.016, elapsed: t, gazeY: 0.9 }));
    vUp = rigUp.step(makeBaseInput({ dt: 0.016, elapsed: t, gazeY: -0.9 }));
  }
  assert.ok(vDown.channels[CH_EYE_OPEN_L] < vUp.channels[CH_EYE_OPEN_L]);
  assert.ok(vUp.channels[CH_BROW_HEIGHT_L] > vDown.channels[CH_BROW_HEIGHT_L]);
});

test('speech lip-sync opens on vowels, closes on spaces/punctuation, and pulses brows on !/?', () => {
  const vowelA = sampleSpeechLipSync(true, 'a', 1, 0.5);
  const space = sampleSpeechLipSync(true, ' ', 2, 0.6);
  const period = sampleSpeechLipSync(true, '.', 3, 0.7);
  const exclaim = sampleSpeechLipSync(true, '!', 4, 0.8);
  const silent = sampleSpeechLipSync(false, 'a', 1, 0.5);

  assert.ok(vowelA.open > 0.6);
  assert.ok(space.open < 0.05);
  assert.ok(period.open < 0.05);
  assert.ok(exclaim.browPulse > 0.2);
  assert.equal(silent.open, 0);

  const rig = new MiExpressionRigEngine();
  let view = rig.step(makeBaseInput());
  for (let i = 0; i < 20; i++) {
    view = rig.step(
      makeBaseInput({
        dt: 0.016,
        elapsed: i * 0.016,
        isSpeaking: true,
        speechChar: 'a',
        speechCharIndex: i,
        speechLipSyncEnabled: true,
      }),
    );
  }
  assert.ok(view.channels[CH_MOUTH_OPEN] > 0.45);
});

test('hands_happy_clap auto-returns to hands_rest after <= 2.2s and calm rest stays hands_rest', () => {
  const rig = new MiExpressionRigEngine();
  let view = rig.step(makeBaseInput({ dt: 0.016, elapsed: 0.016, primaryReaction: 'beaming_joy' }));
  assert.equal(view.handPose, 'hands_happy_clap');

  let t = 0.016;
  for (let i = 0; i < 155; i++) {
    t += 0.016; // ~2.48s total
    view = rig.step(makeBaseInput({ dt: 0.016, elapsed: t, primaryReaction: 'beaming_joy' }));
  }
  assert.equal(view.handPose, 'hands_rest', 'Clap pose must auto-return to hands_rest after 2.2s');

  // Calm resting state has hands_rest
  const calmView = rig.step(makeBaseInput({ dt: 0.016, elapsed: t + 0.016, primaryReaction: null }));
  assert.equal(calmView.handPose, 'hands_rest');
});

test('idle micro-habits fire briefly and NEVER emit hearts or locked peak poses', () => {
  const rig = new MiExpressionRigEngine();
  let sawHabit = false;
  let endedHabit = false;
  let t = 0;
  for (let i = 0; i < 1200; i++) {
    t += 0.025; // 30 seconds simulated
    const v = rig.step(
      makeBaseInput({
        dt: 0.025,
        elapsed: t,
        idleMicroHabitsFreq: 'lively',
      }),
    );
    assert.notEqual(v.emoteCue, 'heart');
    assert.notEqual(v.emoteCue, 'pink_hearts');
    assert.notEqual(v.handPose, 'hands_happy_clap');
    if (v.activeMicroHabit) {
      sawHabit = true;
    } else if (sawHabit) {
      endedHabit = true;
    }
  }
  assert.ok(sawHabit, 'Expected at least one brief idle micro-habit over 30s');
  assert.ok(endedHabit, 'Expected idle micro-habit to finish cleanly back to neutral');
});

test('poke escalation and caress progression sequences match spec with zero cross-contamination', () => {
  assert.equal(selectEscalatingPokeExpression(1).preset, 'startled_pinprick');
  assert.equal(selectEscalatingPokeExpression(2).preset, 'pouty_cheeks');
  assert.equal(selectEscalatingPokeExpression(3).preset, 'huffy_glare');
  assert.equal(selectEscalatingPokeExpression(4).preset, 'tsundere_avert');
  assert.equal(selectEscalatingPokeExpression(4).handPose, 'hands_tsundere_turn');

  assert.equal(selectProgressingCaressExpression(0).preset, 'shy_avert');
  assert.equal(selectProgressingCaressExpression(1).preset, 'gentle_smile');
  assert.equal(selectProgressingCaressExpression(2).preset, 'cozy_warm');
  assert.equal(selectProgressingCaressExpression(3).preset, 'flustered_blush');
  assert.equal(selectProgressingCaressExpression(1, 'sleepy').preset, 'sleepy_heavy');
});

test('routeDialogueExpression maps diverse conversational cues across all 5 families', () => {
  assert.equal(routeDialogueExpression({ replyText: 'goodnight, sleep well' }).preset, 'sleepy_heavy');
  assert.equal(routeDialogueExpression({ replyText: 'i missed you so much' }).preset, 'lonely_wistful');
  assert.equal(routeDialogueExpression({ replyText: 'oops, sorry about that' }).preset, 'awkward_sweat');
  assert.equal(routeDialogueExpression({ replyText: 'hehe gotcha' }).preset, 'smug_cat');
  assert.equal(routeDialogueExpression({ replyText: 'aha! i figured it out!' }).preset, 'eureka_aha');
  assert.equal(routeDialogueExpression({ replyText: 'woah that sparkles!' }).preset, 'fascinated_sparkle');

  const complimentShy = routeDialogueExpression({
    userText: 'you are so cute',
    replyText: 'h-hey...',
    moeWeights: { shy: 0.35 },
  });
  assert.equal(complimentShy.preset, 'flustered_blush');
  assert.equal(complimentShy.heartsAllowed, true);

  const quizzical = routeDialogueExpression({
    replyText: 'what is that?',
    moeWeights: { quirky: 0.35 },
  });
  assert.equal(quizzical.preset, 'quizzical_onebrow');
  assert.equal(quizzical.heartsAllowed, false);

  // Check preset definition integrity for pouty_cheeks
  assert.ok(MI_EXPRESSION_PRESETS.pouty_cheeks.channels[CH_CHEEK_PUFF] > 0.7);
});
