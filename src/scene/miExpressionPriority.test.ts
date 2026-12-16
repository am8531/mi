import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CALM_RESTING_AROUSAL,
  CALM_RESTING_VALENCE,
  CARESS_AFTERGLOW_TTL_MS,
  CARESS_HEART_GLYPH_TTL_MS,
  clampBootAffectiveState,
  decayRestingAffectiveCore,
  DEFAULT_TIMED_REACTION_TTL_MS,
  DEV_LAB_MANUAL_EMOTION_TTL_MS,
  POKE_REACTION_TTL_MS,
  resolveExpressionPriority,
  type ExpressionPriorityInput,
} from './miExpressionPriority';

function makeBaseInput(
  overrides: Partial<ExpressionPriorityInput> = {},
): ExpressionPriorityInput {
  return {
    nowMs: 10_000,
    manualOverride: null,
    isBonkedNow: false,
    isPokeReactionNow: false,
    pokeEmotionKind: 'pouty',
    pokeEmoteKind: 'exclaim',
    isCaressReactionNow: false,
    caressEmotionKind: 'happy',
    isCaressHeartActive: false,
    isStartledNow: false,
    reactionEmotion: null,
    reactionExpiresAt: 0,
    reactionEmoteGlyph: null,
    isQuestionEmoteNow: false,
    showEmoteGlyphs: true,
    isNapping: false,
    isDrawing: false,
    isThinking: false,
    isWindingCarousel: false,
    isSwingingNet: false,
    isWatchingButterfly: false,
    isWatchingDrawing: false,
    isInspecting: false,
    isLateNightLowEnergy: false,
    isWalking: false,
    ...overrides,
  };
}

test('Priority 2 calm resting state NEVER resolves to joyful_giddy, tender, happy, or hearts at idle or walking', () => {
  const idleRes = resolveExpressionPriority(makeBaseInput());
  assert.equal(idleRes.tier, 'resting');
  assert.equal(idleRes.emotion, 'neutral');
  assert.equal(idleRes.emoteOverride, undefined);

  const walkRes = resolveExpressionPriority(makeBaseInput({ isWalking: true }));
  assert.equal(walkRes.tier, 'resting');
  assert.equal(walkRes.emotion, 'neutral');
  assert.equal(walkRes.emoteOverride, undefined);
});

test('Watching butterflies or inspecting props resolves to calm curious with ZERO hearts', () => {
  const bflyRes = resolveExpressionPriority(
    makeBaseInput({ isWatchingButterfly: true }),
  );
  assert.equal(bflyRes.tier, 'resting');
  assert.equal(bflyRes.emotion, 'curious');
  assert.equal(bflyRes.emoteOverride, undefined);

  const inspectRes = resolveExpressionPriority(
    makeBaseInput({ isInspecting: true }),
  );
  assert.equal(inspectRes.tier, 'resting');
  assert.equal(inspectRes.emotion, 'curious');
  assert.equal(inspectRes.emoteOverride, undefined);

  const lateNightRes = resolveExpressionPriority(
    makeBaseInput({ isLateNightLowEnergy: true }),
  );
  assert.equal(lateNightRes.tier, 'resting');
  assert.equal(lateNightRes.emotion, 'sleepy');
});

test('Poke overrides cleanly for ~2.5s with zero hearts and returns to calm neutral/curious afterwards', () => {
  assert.equal(POKE_REACTION_TTL_MS, 2500);

  const activePoke = resolveExpressionPriority(
    makeBaseInput({
      isPokeReactionNow: true,
      pokeEmotionKind: 'pouty',
      pokeEmoteKind: 'anger',
      isWatchingButterfly: true,
    }),
  );
  assert.equal(activePoke.tier, 'reaction');
  assert.equal(activePoke.emotion, 'pouty');
  assert.equal(activePoke.emoteOverride, 'anger');
  assert.equal(activePoke.immediate, true);

  // Once poke expires, Mi returns cleanly to calm curious (watching butterfly) or neutral — NOT happy/joyful_giddy!
  const afterPoke = resolveExpressionPriority(
    makeBaseInput({
      isPokeReactionNow: false,
      isWatchingButterfly: true,
    }),
  );
  assert.equal(afterPoke.tier, 'resting');
  assert.equal(afterPoke.emotion, 'curious');
  assert.equal(afterPoke.emoteOverride, undefined);
});

test('Active caress shows heart ONLY during active stroke tick, keeps 1.5s afterglow, then returns cleanly to calm rest', () => {
  assert.equal(CARESS_AFTERGLOW_TTL_MS, 1500);
  assert.ok(CARESS_HEART_GLYPH_TTL_MS < CARESS_AFTERGLOW_TTL_MS);

  const activeStroke = resolveExpressionPriority(
    makeBaseInput({
      isCaressReactionNow: true,
      caressEmotionKind: 'happy',
      isCaressHeartActive: true,
    }),
  );
  assert.equal(activeStroke.tier, 'reaction');
  assert.equal(activeStroke.emotion, 'happy');
  assert.equal(activeStroke.emoteOverride, 'heart');

  const afterglowOnly = resolveExpressionPriority(
    makeBaseInput({
      isCaressReactionNow: true,
      caressEmotionKind: 'shy',
      isCaressHeartActive: false,
    }),
  );
  assert.equal(afterglowOnly.tier, 'reaction');
  assert.equal(afterglowOnly.emotion, 'shy');
  assert.equal(afterglowOnly.emoteOverride, 'none');

  const afterCaress = resolveExpressionPriority(
    makeBaseInput({ isCaressReactionNow: false }),
  );
  assert.equal(afterCaress.tier, 'resting');
  assert.equal(afterCaress.emotion, 'neutral');
});

test('Chat reply / gift / drawing timed reaction lasts ~3.5s and signals reactionExpired cleanly', () => {
  assert.ok(DEFAULT_TIMED_REACTION_TTL_MS >= 3000 && DEFAULT_TIMED_REACTION_TTL_MS <= 4000);
  assert.equal(DEV_LAB_MANUAL_EMOTION_TTL_MS, 5000);

  const duringReply = resolveExpressionPriority(
    makeBaseInput({
      nowMs: 12_000,
      reactionEmotion: 'joyful_giddy',
      reactionExpiresAt: 13_500,
    }),
  );
  assert.equal(duringReply.tier, 'reaction');
  assert.equal(duringReply.emotion, 'joyful_giddy');
  assert.equal(duringReply.reactionExpired, false);
  // Even during joyful_giddy timed reaction, emoteOverride is NOT automatically pink_hearts
  assert.equal(duringReply.emoteOverride, undefined);

  const afterReply = resolveExpressionPriority(
    makeBaseInput({
      nowMs: 13_600,
      reactionEmotion: 'joyful_giddy',
      reactionExpiresAt: 13_500,
    }),
  );
  assert.equal(afterReply.tier, 'resting');
  assert.equal(afterReply.emotion, 'neutral');
  assert.equal(afterReply.reactionExpired, true);
});

test('Developer Lab manual override takes top priority and returns cleanly when cleared', () => {
  const manual = resolveExpressionPriority(
    makeBaseInput({
      manualOverride: 'tender',
      isPokeReactionNow: true,
    }),
  );
  assert.equal(manual.tier, 'reaction');
  assert.equal(manual.emotion, 'tender');
  assert.equal(manual.immediate, true);

  const cleared = resolveExpressionPriority(makeBaseInput({ manualOverride: null }));
  assert.equal(cleared.tier, 'resting');
  assert.equal(cleared.emotion, 'neutral');
});

test('Resting valence and arousal relax cleanly toward calm neutral unless moodBaselineLock is ON', () => {
  let v = 0.92;
  let a = 0.88;
  for (let i = 0; i < 60; i++) {
    const next = decayRestingAffectiveCore(v, a, 0.5, 1.0, false, false);
    v = next.valence;
    a = next.arousal;
  }
  assert.ok(
    Math.abs(v - CALM_RESTING_VALENCE) < 0.03,
    `expected valence ~${CALM_RESTING_VALENCE}, got ${v}`,
  );
  assert.ok(
    Math.abs(a - CALM_RESTING_AROUSAL) < 0.03,
    `expected arousal ~${CALM_RESTING_AROUSAL}, got ${a}`,
  );

  // When moodBaselineLock is ON, values hold steady
  const locked = decayRestingAffectiveCore(0.85, 0.75, 5.0, 1.0, true, false);
  assert.equal(locked.valence, 0.85);
  assert.equal(locked.arousal, 0.75);

  // Startup boot clamping prevents sticky localStorage saturation
  const boot = clampBootAffectiveState(0.95, 0.92);
  assert.ok(boot.valence <= 0.25 && boot.valence >= -0.25);
  assert.ok(boot.arousal <= 0.38 && boot.arousal >= 0.14);
});
