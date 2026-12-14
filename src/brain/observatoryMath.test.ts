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
  createIcosahedronGeometry,
  CORTICAL_NODES_3D,
  CORTICAL_SYNAPSE_EDGES,
  projectPoint3D,
  computeCubicSynapseControls,
  sampleCubicBezier,
  downsampleEmbeddingToSpectrum,
  formatLandmarkTacticalStatus,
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

  it('builds a valid unit-sphere icosahedron with 12 vertices and 30 unique edges', () => {
    const ico = createIcosahedronGeometry();
    assert.equal(ico.vertices.length, 12);
    assert.equal(ico.edges.length, 30);
    for (const [x, y, z] of ico.vertices) {
      assert.ok(Math.abs(Math.hypot(x, y, z) - 1) < 1e-6);
    }
    const edgeKeys = new Set(ico.edges.map(([a, b]) => `${Math.min(a, b)}-${Math.max(a, b)}`));
    assert.equal(edgeKeys.size, 30);
  });

  it('defines 5 orbiting 3D cortical nodes and projects depth + perspective scale cleanly', () => {
    assert.equal(CORTICAL_NODES_3D.length, 5);
    const validIds = new Set(['inference', ...CORTICAL_NODES_3D.map((n) => n.id)]);
    for (const edge of CORTICAL_SYNAPSE_EDGES) {
      assert.ok(validIds.has(edge.from));
      assert.ok(validIds.has(edge.to));
    }

    const front = { sx: 0, sy: 0, depth: 0, scale: 0 };
    const back = { sx: 0, sy: 0, depth: 0, scale: 0 };
    projectPoint3D(0, 0, 1, 0, 0, 200, 150, 4.5, 50, front);
    projectPoint3D(0, 0, -1, 0, 0, 200, 150, 4.5, 50, back);
    assert.ok(front.scale > back.scale, 'closer point should project with larger scale');
    assert.ok(front.depth > back.depth);
  });

  it('samples cubic-Bezier plasma synapses accurately into pre-allocated scratch points', () => {
    const p0 = { x: 40, y: 60 };
    const p3 = { x: 260, y: 140 };
    const cp1 = { x: 0, y: 0 };
    const cp2 = { x: 0, y: 0 };
    computeCubicSynapseControls(p0, p3, 0.2, 180, cp1, cp2);

    const out = { x: 0, y: 0 };
    sampleCubicBezier(p0, cp1, cp2, p3, 0, out);
    assert.ok(Math.hypot(out.x - p0.x, out.y - p0.y) < 1e-6);

    sampleCubicBezier(p0, cp1, cp2, p3, 1, out);
    assert.ok(Math.hypot(out.x - p3.x, out.y - p3.y) < 1e-6);

    sampleCubicBezier(p0, cp1, cp2, p3, 0.5, out);
    assert.ok(Math.hypot(out.x - 150, out.y - 100) > 8);
  });

  it('downsamples a 768-dim embedding vector into normalized [-1, +1] spectrum bins', () => {
    const vec = new Float32Array(768);
    for (let i = 0; i < 768; i++) {
      vec[i] = Math.sin(i * 0.09) * 3.5;
    }
    const bins = new Float32Array(64);
    downsampleEmbeddingToSpectrum(vec, bins);

    let maxAbs = 0;
    for (let i = 0; i < bins.length; i++) {
      assert.ok(bins[i] >= -1 && bins[i] <= 1);
      maxAbs = Math.max(maxAbs, Math.abs(bins[i]));
    }
    assert.ok(maxAbs > 0.95, 'normalized peak should reach ~1.0');
  });

  it('maps landmark statuses to tactical LOCKED / UPDATING / ANOMALY codes', () => {
    assert.equal(formatLandmarkTacticalStatus('familiar'), 'LOCKED');
    assert.equal(formatLandmarkTacticalStatus('updating'), 'UPDATING');
    assert.equal(formatLandmarkTacticalStatus('surprised'), 'ANOMALY');
  });
});

