import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MiActiveInferenceEngine,
  SURPRISE_DELTA_THRESHOLD,
  SURPRISE_HISTORY_LIMIT,
  UNSEEN_SURPRISE_PCT,
  canonicalizeSurpriseTarget,
  computeSurpriseMetrics,
  formatExpectationTargetName,
  formatSurpriseChangeDelta,
  formatSurpriseContextForLlm,
  normalizeVectorSafe,
  predictExpectedEmbedding,
  updateExpectationVector,
} from './miActiveInference';

function makeBasisVec(dim: number, index: number): Float32Array {
  const v = new Float32Array(dim);
  v[index % dim] = 1;
  return v;
}

function makeMixedVec(dim: number, aIdx: number, aWeight: number, bIdx: number, bWeight: number): Float32Array {
  const v = new Float32Array(dim);
  v[aIdx % dim] = aWeight;
  v[bIdx % dim] = bWeight;
  return normalizeVectorSafe(v)!;
}

test('canonicalizeSurpriseTarget maps known world props and coordinates to human landmarks (never world sectors)', () => {
  assert.equal(canonicalizeSurpriseTarget('easel'), 'easel');
  assert.equal(canonicalizeSurpriseTarget('sketch_floor'), 'ground');
  assert.equal(canonicalizeSurpriseTarget('carousel'), 'carousel');
  assert.equal(canonicalizeSurpriseTarget('flower_garden'), 'garden');
  assert.equal(canonicalizeSurpriseTarget('chime_tree'), 'tree');
  assert.equal(canonicalizeSurpriseTarget('unknown', { x: 3.9, z: -2.1 }), 'bench');
  assert.equal(canonicalizeSurpriseTarget('unknown', { x: 0, z: -4.2 }), 'clearing');
  assert.equal(canonicalizeSurpriseTarget('sector_1_-2'), 'streetlamp');
  assert.equal(formatExpectationTargetName('ground'), 'sketch floor');
  assert.equal(formatExpectationTargetName('sector_2_-1'), 'bench');
});

test('unseen target starts at 65% epistemic surprise', () => {
  const obs = makeBasisVec(16, 0);
  const res = computeSurpriseMetrics(obs, null, true);
  assert.equal(res.isUnseen, true);
  assert.equal(res.surprisePct, UNSEEN_SURPRISE_PCT);
});

test('repeated observations of a dramatically changed drawing decay surprise smoothly', () => {
  const engine = new MiActiveInferenceEngine();
  const oldDrawing = makeBasisVec(32, 0);
  const newDrawing = makeBasisVec(32, 1);

  // Establish strong familiar prior on easel
  engine.observe({ target: 'easel', embedding: oldDrawing, encoderId: 'clip', label: 'blank easel', nowMs: 1_000 });
  const calm = engine.observe({ target: 'easel', embedding: oldDrawing, encoderId: 'clip', label: 'blank easel', nowMs: 2_000 });
  assert.equal(calm.isUnseen, false);
  assert.ok(calm.surprisePct <= 5, `familiar target should have near-zero surprise, got ${calm.surprisePct}`);

  // Suddenly a totally different drawing appears!
  const glance1 = engine.observe({
    target: 'easel',
    embedding: newDrawing,
    encoderId: 'clip',
    confidence: 0.35,
    label: 'cat',
    nowMs: 30_000,
  });
  assert.ok(glance1.surprisePct >= 65, `first view of novel drawing should spike surprise >=65%, got ${glance1.surprisePct}`);
  assert.equal(glance1.shouldInvestigate, true);
  assert.equal(glance1.shouldAskUser, true, 'confidence < 0.52 should hand off to Active Learning');
  assert.ok(glance1.thoughtText?.includes('[SURPRISE'), 'should format surprise thought');
  assert.ok(glance1.llmContextLine?.includes('Surprise:'), 'should provide grounded LLM surprise line');

  // Second and third glances decay smoothly via Bayesian belief update (0.72 / 0.28)
  const glance2 = engine.observe({
    target: 'easel',
    embedding: newDrawing,
    encoderId: 'clip',
    confidence: 0.7,
    label: 'cat',
    nowMs: 35_000,
  });
  const glance3 = engine.observe({
    target: 'easel',
    embedding: newDrawing,
    encoderId: 'clip',
    confidence: 0.85,
    label: 'cat',
    nowMs: 40_000,
  });
  const glance4 = engine.observe({
    target: 'easel',
    embedding: newDrawing,
    encoderId: 'clip',
    confidence: 0.9,
    label: 'cat',
    nowMs: 45_000,
  });

  assert.ok(glance2.surprisePct < glance1.surprisePct, `glance2 (${glance2.surprisePct}) < glance1 (${glance1.surprisePct})`);
  assert.ok(glance3.surprisePct < glance2.surprisePct, `glance3 (${glance3.surprisePct}) < glance2 (${glance2.surprisePct})`);
  assert.ok(glance4.surprisePct < glance3.surprisePct, `glance4 (${glance4.surprisePct}) < glance3 (${glance3.surprisePct})`);
  assert.ok(glance4.surprisePct < 20, `by 3 calm follow-up glances surprise should settle < 20% (Familiar), got ${glance4.surprisePct}`);
  assert.ok(glance1.changeDelta && glance1.changeDelta.startsWith('change:'), `>=${SURPRISE_DELTA_THRESHOLD}% surprise should emit crisp change delta, got ${glance1.changeDelta}`);
});

test('switching landmarks does not pollute priors and emits crisp change delta at >=45%', () => {
  const engine = new MiActiveInferenceEngine();
  const easelVec = makeBasisVec(16, 0);
  const benchVec = makeBasisVec(16, 1);

  engine.observe({ target: 'easel', embedding: easelVec, encoderId: 'unified', label: 'easel', nowMs: 1_000 });
  engine.observe({ target: 'bench', embedding: benchVec, encoderId: 'unified', label: 'bench', nowMs: 2_000 });
  // Looking back at easel with identical embedding should stay Familiar (< 20%) despite viewing bench in between
  const backAtEasel = engine.observe({ target: 'easel', embedding: easelVec, encoderId: 'unified', label: 'easel', nowMs: 3_000 });
  assert.ok(backAtEasel.surprisePct < 20, `returning to familiar easel should stay < 20%, got ${backAtEasel.surprisePct}`);

  assert.equal(
    formatSurpriseChangeDelta({ target: 'easel', label: 'cat', prevLabel: 'blank easel', isUnseen: false }),
    'change: new cat sketch on easel',
  );
  assert.equal(
    formatSurpriseChangeDelta({ target: 'ground', label: 'star', prevLabel: 'blank', isUnseen: false }),
    'change: new star on sketch floor',
  );
});

test('25s per-target cooldown prevents spammy investigation triggers', () => {
  const engine = new MiActiveInferenceEngine();
  const a = makeBasisVec(16, 0);
  const b = makeBasisVec(16, 1);
  const c = makeBasisVec(16, 2);
  const d = makeBasisVec(16, 3);

  engine.observe({ target: 'carousel', embedding: a, encoderId: 'unified', nowMs: 10_000 });
  const trig1 = engine.observe({ target: 'carousel', embedding: b, encoderId: 'unified', nowMs: 40_000 });
  assert.equal(trig1.shouldInvestigate, true);

  // 10s later (inside 25s cooldown): still surprised, but investigation suppressed
  const suppressed = engine.observe({ target: 'carousel', embedding: c, encoderId: 'unified', nowMs: 50_000 });
  assert.ok(suppressed.surprisePct >= 42);
  assert.equal(suppressed.shouldInvestigate, false);

  // 26s after trig1: cooldown expired, novel stimulus triggers investigation again
  const trig2 = engine.observe({ target: 'carousel', embedding: d, encoderId: 'unified', nowMs: 66_000 });
  assert.equal(trig2.shouldInvestigate, true);
});

test('user-taught confirmation updates expectation faster (0.55 / 0.45) than passive glance (0.72 / 0.28)', () => {
  const prior = makeBasisVec(16, 0);
  const taught = makeBasisVec(16, 1);

  const passiveNext = updateExpectationVector(prior, taught, false);
  const taughtNext = updateExpectationVector(prior, taught, true);

  // Closer alignment to `taught` means larger component at index 1
  assert.ok(taughtNext[1] > passiveNext[1], 'fastLearn should move belief closer to taught embedding');
});

test('predictExpectedEmbedding blends 0.75 prior + 0.25 lastEmbedding and normalizes', () => {
  const prior = makeBasisVec(8, 0);
  const last = makeBasisVec(8, 1);
  const pred = predictExpectedEmbedding(prior, last);
  let normSq = 0;
  for (let i = 0; i < pred.length; i++) normSq += pred[i] * pred[i];
  assert.ok(Math.abs(normSq - 1) < 1e-4);
  assert.ok(pred[0] > pred[1] * 2.5);
});

test('history buffer stays capped at 20 samples and formatSurpriseContextForLlm gates at 30%', () => {
  const engine = new MiActiveInferenceEngine();
  for (let i = 0; i < 28; i++) {
    const vec = makeMixedVec(16, 0, 1, 1, i * 0.05);
    engine.observe({ target: 'garden', embedding: vec, encoderId: 'unified', nowMs: 1000 + i * 500 });
  }
  const snap = engine.getSnapshot();
  assert.equal(snap.history.length, SURPRISE_HISTORY_LIMIT);

  assert.equal(
    formatSurpriseContextForLlm({
      currentSurprisePct: 29,
      currentTargetLabel: 'easel',
      currentIsUnseen: false,
      lastObservedAt: 1000,
      lastSeenLabel: 'cat',
    }, 2000),
    null,
  );
  const line = formatSurpriseContextForLlm({
    currentSurprisePct: 64,
    currentTargetLabel: 'easel',
    currentIsUnseen: false,
    lastObservedAt: 1000,
    lastSeenLabel: 'cat',
  }, 2000);
  assert.ok(line && line.includes('Surprise: 64%') && line.includes('easel'));
});
