import test from 'node:test';
import assert from 'node:assert/strict';
import {
  classifyStrokeShapeHint,
  describeInkColorName,
  formatLiveSketchSceneLine,
  miLiveSketchObserver,
} from './miLiveSketchObserver';
import {
  createInitialArcRuntime,
  formatInterruptedActivityLine,
  nextMiniArcStep,
  recordInterruptedActivity,
} from './miAutonomousArcs';

test('miLiveSketchObserver classifies stroke geometry, boots proximity, and peek triggers', () => {
  miLiveSketchObserver.reset();
  assert.equal(describeInkColorName('#3c4080'), 'cobalt blue');
  assert.equal(describeInkColorName('#1e1d20'), 'dark ink');

  // Closed circle stroke
  const circle: [number, number][] = Array.from({ length: 16 }, (_, i) => {
    const a = (i / 15) * Math.PI * 2;
    return [0.5 + Math.cos(a) * 0.2, 0.5 + Math.sin(a) * 0.2];
  });
  assert.match(classifyStrokeShapeHint([circle]) ?? '', /round loop|circle/i);

  // Near boots detection (< 0.98m)
  const s1 = miLiveSketchObserver.onStrokeStart('floor', [0.3, 0, 0.2], '#3c4080', false, [0, 0, 0]);
  assert.equal(s1.nearMiBoots, true);

  // 3rd stroke far away (> 2.25m) triggers walk-to-peek
  miLiveSketchObserver.onStrokeStart('floor', [4.0, 0, 0], '#3c4080', false, [0, 0, 0]);
  miLiveSketchObserver.onStrokeStart('floor', [4.1, 0, 0.1], '#3c4080', false, [0, 0, 0]);
  const fin = miLiveSketchObserver.onStrokeFinish('floor', [circle, circle, circle], [4.0, 0, 0], [0, 0, 0], false);
  assert.equal(fin.shouldWalkToPeek, true);
  assert.ok(fin.peekPoint);

  const line = formatLiveSketchSceneLine(miLiveSketchObserver.getSnapshot());
  assert.ok(line);
  assert.match(line, /cobalt blue/);
  assert.match(line, /sketchbook floor/);
  miLiveSketchObserver.reset();
});

test('miAutonomousArcs sequences multi-step mini-arcs, respects white_void, and tracks interruptions', () => {
  let st = createInitialArcRuntime();

  // First step starts an arc; second step advances within the same arc
  const r1 = nextMiniArcStep(st, 'ep12_winter', () => 0.05);
  assert.equal(r1.startedNewArc, true);
  assert.equal(r1.nextState.stepIndex, 0);
  const r2 = nextMiniArcStep(r1.nextState, 'ep12_winter', () => 0.05);
  assert.equal(r2.startedNewArc, false);
  assert.equal(r2.nextState.stepIndex, 1);

  // white_void strictly restricts to gaze_disc_edge
  const wv = nextMiniArcStep(r2.nextState, 'white_void', () => 0.5);
  assert.equal(wv.action, 'gaze_disc_edge');

  // Interrupted activity formatting
  const now = 5_000_000;
  st = recordInterruptedActivity(r1.nextState, 'Winding the carousel', now);
  const line = formatInterruptedActivityLine(st, now + 5000);
  assert.ok(line);
  assert.match(line, /winding the carousel/i);
  assert.match(line, /was about to/i);
  // Expires cleanly after 50s
  assert.equal(formatInterruptedActivityLine(st, now + 60_000), null);
});
