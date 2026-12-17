import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  ALL_AUTONOMOUS_ACTIVITIES,
  pickNextAutonomousActivity,
  scoreAutonomousActivities,
  type AutonomousScoringContext,
} from './miAutonomousLife';

function baseCtx(overrides: Partial<AutonomousScoringContext> = {}): AutonomousScoringContext {
  return {
    moeTraits: {
      playful: 0.2,
      quirky: 0.2,
      dreamy: 0.2,
      shy: 0.15,
      mischievous: 0.15,
      lonely: 0.1,
    },
    gruValence: 0.15,
    gruArousal: 0.35,
    grudgeScore: 0,
    weather: 'breeze',
    timeOfDay: 'morning',
    autonomousDrawingEnabled: true,
    autoDrawFrequency: 1.0,
    hasBall: true,
    butterflyCount: 4,
    hiddenBuiltInProps: new Set(),
    recentActivities: [],
    ...overrides,
  };
}

function weightOf(scores: ReturnType<typeof scoreAutonomousActivities>, id: string): number {
  return scores.find((s) => s.id === id)?.weight ?? 0;
}

describe('miAutonomousLife utility scheduler', () => {
  it('scores all 14 solo activities with positive weights when everything is available', () => {
    assert.equal(ALL_AUTONOMOUS_ACTIVITIES.length, 14);
    const scores = scoreAutonomousActivities(baseCtx());
    assert.equal(scores.length, 14);
    for (const entry of scores) {
      assert.ok(entry.weight > 0, `expected positive weight for ${entry.id}`);
    }
  });

  it('keeps follow_butterfly share at or below 20% in sunny daytime so Mi explores props & draws', () => {
    const scores = scoreAutonomousActivities(baseCtx());
    const total = scores.reduce((acc, s) => acc + s.weight, 0);
    const butterflyProb = weightOf(scores, 'follow_butterfly') / total;
    assert.ok(
      butterflyProb <= 0.2,
      `follow_butterfly probability too high: ${(butterflyProb * 100).toFixed(1)}%`,
    );
  });

  it('boosts peer_telescope and rest_picnic_blanket at night / twilight', () => {
    const dayScores = scoreAutonomousActivities(baseCtx({ timeOfDay: 'morning' }));
    const nightScores = scoreAutonomousActivities(baseCtx({ timeOfDay: 'twilight' }));
    assert.ok(
      weightOf(nightScores, 'peer_telescope') > weightOf(dayScores, 'peer_telescope') * 1.4,
    );
    assert.ok(
      weightOf(nightScores, 'rest_picnic_blanket') > weightOf(dayScores, 'rest_picnic_blanket'),
    );
  });

  it('boosts sail_paper_boat during drizzle rain', () => {
    const sunnyScores = scoreAutonomousActivities(baseCtx({ weather: 'breeze' }));
    const rainScores = scoreAutonomousActivities(baseCtx({ weather: 'drizzle' }));
    assert.ok(
      weightOf(rainScores, 'sail_paper_boat') > weightOf(sunnyScores, 'sail_paper_boat') * 1.5,
    );
  });

  it('suppresses cheerful play and boosts sulky activities when grudgeScore > 0.45', () => {
    const calm = scoreAutonomousActivities(baseCtx({ grudgeScore: 0 }));
    const grumpy = scoreAutonomousActivities(baseCtx({ grudgeScore: 0.72 }));

    assert.ok(weightOf(grumpy, 'kick_and_chase_ball') < weightOf(calm, 'kick_and_chase_ball'));
    assert.ok(weightOf(grumpy, 'spin_pinwheel') < weightOf(calm, 'spin_pinwheel'));
    assert.ok(weightOf(grumpy, 'sit_bench') > weightOf(calm, 'sit_bench'));
    assert.ok(weightOf(grumpy, 'play_toy_blocks') > weightOf(calm, 'play_toy_blocks'));
    assert.ok(weightOf(grumpy, 'auto_draw_floor') > weightOf(calm, 'auto_draw_floor'));
  });

  it('filters out recent-3 activities and props hidden in Ground Edit Mode', () => {
    const scores = scoreAutonomousActivities(
      baseCtx({
        hiddenBuiltInProps: new Set(['chimes', 'telescope', 'easel']),
        recentActivities: ['spin_pinwheel', 'play_toy_blocks', 'sit_bench'],
        hasBall: false,
      }),
    );

    assert.equal(weightOf(scores, 'play_chimes_melody'), 0);
    assert.equal(weightOf(scores, 'peer_telescope'), 0);
    assert.equal(weightOf(scores, 'auto_draw_easel'), 0);
    assert.equal(weightOf(scores, 'kick_and_chase_ball'), 0);

    // Recent-3 should be excluded from top picks
    assert.equal(weightOf(scores, 'spin_pinwheel'), 0);
    assert.equal(weightOf(scores, 'play_toy_blocks'), 0);
    assert.equal(weightOf(scores, 'sit_bench'), 0);

    const picked = pickNextAutonomousActivity(
      baseCtx({
        hiddenBuiltInProps: new Set(['chimes', 'telescope']),
        recentActivities: ['spin_pinwheel', 'play_toy_blocks', 'sit_bench'],
      }),
      () => 0.35,
    );
    assert.ok(picked !== null);
    assert.notEqual(picked, 'play_chimes_melody');
    assert.notEqual(picked, 'peer_telescope');
    assert.notEqual(picked, 'spin_pinwheel');
  });

  it('respects autonomousDrawingEnabled=false by excluding both drawing activities', () => {
    const scores = scoreAutonomousActivities(
      baseCtx({ autonomousDrawingEnabled: false }),
    );
    assert.equal(weightOf(scores, 'auto_draw_easel'), 0);
    assert.equal(weightOf(scores, 'auto_draw_floor'), 0);
  });
});
