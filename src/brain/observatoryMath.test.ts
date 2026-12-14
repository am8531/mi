import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  CONSTELLATION_NODES,
  CONSTELLATION_EDGES,
  computeBezierControlPoint,
  sampleQuadBezier,
  mapValenceArousalToPlot,
  computeSurpriseArcGeometry,
  buildNamedLandmarkExpectations,
  isQuickTeachChipVisible,
  QUICK_TEACH_CHIP_TTL_MS,
} from './observatoryMath';
import { formatMinimalStatusPill, type GroundedPillInput } from './miMindStream';
import type { WorldExpectationSummary } from './miActiveInference';

function makePillInput(overrides: Partial<GroundedPillInput> = {}): GroundedPillInput {
  return {
    isThinking: false,
    isDrawing: false,
    isWindingCarousel: false,
    isSwingingNet: false,
    carouselSpinning: false,
    carouselTimeLeftSec: 0,
    isSitting: false,
    isWalking: false,
    isNapping: false,
    heldProp: 'none',
    butterflyPerchOnMi: 'none',
    hasCaughtButterfly: false,
    caughtButterflyGrey: 0,
    mood: 'happy',
    primaryFocus: null,
    topClip: null,
    perceivedObjects: [],
    recentTaughtLabel: null,
    ...overrides,
  };
}

describe('Observatory pure math & minimal status pill', () => {
  it('defines all 6 living constellation nodes and valid edge references', () => {
    const ids = new Set(CONSTELLATION_NODES.map((n) => n.id));
    assert.deepEqual(
      [...ids].sort(),
      ['ears', 'eyes', 'inference', 'memory', 'moe', 'voice'],
    );
    for (const edge of CONSTELLATION_EDGES) {
      assert.ok(ids.has(edge.from), `missing from node ${edge.from}`);
      assert.ok(ids.has(edge.to), `missing to node ${edge.to}`);
    }
  });

  it('samples quadratic Bezier filaments smoothly from start to end', () => {
    const p0 = { x: 20, y: 40 };
    const p1 = { x: 220, y: 120 };
    const cp = computeBezierControlPoint(p0, p1, 0.1, 200);
    const start = sampleQuadBezier(p0, cp, p1, 0);
    const mid = sampleQuadBezier(p0, cp, p1, 0.5);
    const end = sampleQuadBezier(p0, cp, p1, 1);
    assert.deepEqual(start, p0);
    assert.deepEqual(end, p1);
    assert.ok(Math.hypot(mid.x - 120, mid.y - 80) > 4, 'curve midpoint should bend away from chord');
  });

  it('maps 2D valence and arousal cleanly into clamped plot coordinates', () => {
    const center = mapValenceArousalToPlot(0, 0.5, 200, 120, 10);
    assert.equal(center.x, 100);
    assert.equal(center.y, 60);

    const highPos = mapValenceArousalToPlot(2.5, 1.8, 200, 120, 10);
    assert.equal(highPos.x, 190);
    assert.equal(highPos.y, 10);

    const lowNeg = mapValenceArousalToPlot(-2.5, -0.5, 200, 120, 10);
    assert.equal(lowNeg.x, 10);
    assert.equal(lowNeg.y, 110);
  });

  it('computes semicircular Surprise Arc Gauge geometry and status tones', () => {
    const calm = computeSurpriseArcGeometry(8, 34);
    assert.equal(calm.tone, 'calm');
    assert.equal(calm.clampedPct, 8);
    assert.ok(calm.dashOffset > calm.arcLength * 0.85);

    const surprised = computeSurpriseArcGeometry(74, 34);
    assert.equal(surprised.tone, 'surprised');
    assert.ok(surprised.dashOffset < surprised.arcLength * 0.35);
  });

  it('filters world expectations strictly to the 7 named landmarks with zero sector coordinates', () => {
    const mockExpectations: WorldExpectationSummary[] = [
      {
        target: 'sector_3_-2',
        displayName: 'world sector (3, -2)',
        encoderId: 'slot2',
        observationCount: 4,
        lastSurprisePct: 55,
        lastLabel: 'sector',
        updatedAt: 1000,
        status: 'surprised',
      },
      {
        target: 'easel',
        displayName: 'wooden easel',
        encoderId: 'slot2',
        observationCount: 5,
        lastSurprisePct: 48,
        lastLabel: 'cat sketch',
        updatedAt: 2000,
        status: 'surprised',
      },
      {
        target: 'carousel',
        displayName: 'carousel',
        encoderId: 'slot2',
        observationCount: 3,
        lastSurprisePct: 26,
        lastLabel: 'carousel',
        updatedAt: 2100,
        status: 'updating',
      },
    ];

    const list = buildNamedLandmarkExpectations(mockExpectations);
    assert.equal(list.length, 7);
    assert.deepEqual(
      list.map((l) => l.key),
      ['easel', 'carousel', 'bench', 'mailbox', 'puddle', 'streetlamp', 'tree'],
    );
    assert.equal(list[0].status, 'surprised');
    assert.equal(list[1].status, 'updating');
    assert.equal(list[2].status, 'familiar');
    for (const item of list) {
      assert.ok(!item.displayName.toLowerCase().includes('sector'));
    }
  });

  it('controls 8-second quick-teach chip visibility strictly after finishing a drawing', () => {
    const t0 = 100_000;
    assert.equal(isQuickTeachChipVisible(null, null, t0), false);
    assert.equal(isQuickTeachChipVisible(t0, null, t0 + 500), true);
    assert.equal(isQuickTeachChipVisible(t0, null, t0 + QUICK_TEACH_CHIP_TTL_MS - 1), true);
    assert.equal(isQuickTeachChipVisible(t0, null, t0 + QUICK_TEACH_CHIP_TTL_MS), false);
    assert.equal(isQuickTeachChipVisible(t0, t0 + 1200, t0 + 1500), false);
  });

  it('formats whisper-soft minimal status pills with zero raw meter distances', () => {
    const bfly = formatMinimalStatusPill(
      makePillInput({
        primaryFocus: {
          objectId: 'butterflies',
          label: 'Butterflies',
          canonicalName: 'butterflies',
          taughtNickname: null,
          category: 'creature',
          worldPos: [0, 1, 2],
          distance: 2.0,
          relativeDir: 'ahead',
          liveState: 'fluttering',
          saliencePct: 80,
          isTaught: false,
        },
      }),
    );
    assert.equal(bfly.label, 'Watching the butterflies');
    assert.ok(!/\d+\.\d+m/.test(bfly.label));

    const perched = formatMinimalStatusPill(
      makePillInput({ butterflyPerchOnMi: 'hat' }),
    );
    assert.equal(perched.label, 'Butterfly resting on her head');

    const carousel = formatMinimalStatusPill(
      makePillInput({ carouselSpinning: true, carouselTimeLeftSec: 17 }),
    );
    assert.equal(carousel.label, 'Listening to the carousel');
    assert.ok(!carousel.label.includes('17s'));
  });
});
