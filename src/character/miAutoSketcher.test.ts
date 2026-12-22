import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  AUTO_DOODLE_CATALOG,
  buildDoodleStrokesInRegion,
  resolveAutoSketchPlacement,
  selectAutonomousDoodle,
} from './miAutoSketcher';
import { composeBuiltInReply } from '../brain/miBuiltInResponder';

describe('miAutoSketcher procedural doodles & protection rules', () => {
  it('defines 19 sketchbook doodles whose strokes stay cleanly inside normalized [0..1] bounds', () => {
    assert.equal(AUTO_DOODLE_CATALOG.length, 19);
    const region = { x0: 0.1, y0: 0.1, size: 0.8 };
    for (const def of AUTO_DOODLE_CATALOG) {
      const strokes = buildDoodleStrokesInRegion(def.id, region, 42);
      assert.ok(strokes.length >= 1, `${def.id} must produce at least 1 stroke`);
      for (const s of strokes) {
        assert.ok(s.points.length >= 2, `${def.id} stroke must have >= 2 points`);
        for (const [nx, ny] of s.points) {
          assert.ok(nx >= 0 && nx <= 1, `${def.id} nx out of bounds: ${nx}`);
          assert.ok(ny >= 0 && ny <= 1, `${def.id} ny out of bounds: ${ny}`);
        }
      }
    }
  });

  it('selects grumpy_spiral_cloud under high grudge and blocks tiny_heart_doodle unless warm with zero grudge', () => {
    const grumpyPick = selectAutonomousDoodle({
      grudgeScore: 0.75,
      affection: 0.8,
      timeOfDay: 'morning',
      weather: 'breeze',
      recentDoodleIds: [],
      rng: () => 0.1,
    });
    assert.equal(grumpyPick.id, 'grumpy_spiral_cloud');

    // Never select tiny_heart_doodle when grudgeScore > 0 or affection < 0.55
    for (let i = 0; i < 40; i++) {
      const r = i / 40;
      const pickWithGrudge = selectAutonomousDoodle({
        grudgeScore: 0.15,
        affection: 0.9,
        timeOfDay: 'morning',
        weather: 'breeze',
        dominantTrait: 'tender',
        recentDoodleIds: [],
        rng: () => r,
      });
      assert.notEqual(pickWithGrudge.id, 'tiny_heart_doodle');

      const pickLowAffection = selectAutonomousDoodle({
        grudgeScore: 0,
        affection: 0.3,
        timeOfDay: 'morning',
        weather: 'breeze',
        dominantTrait: 'tender',
        recentDoodleIds: [],
        rng: () => r,
      });
      assert.notEqual(pickLowAffection.id, 'tiny_heart_doodle');
    }
  });

  it('protects fresh user artwork (<90s) by switching canvases and never clearing', () => {
    const now = 500_000;
    const switched = resolveAutoSketchPlacement({
      preferredCanvas: 'easel',
      easelHidden: false,
      easelHasInk: true,
      floorHasInk: false,
      easelLastUserDrawAt: now - 12_000, // 12s ago
      floorLastUserDrawAt: 0,
      allowMiClearOldSketches: true,
      quadrantCursor: 0,
      nowMs: now,
    });
    assert.equal(switched.canvas, 'floor');
    assert.equal(switched.clearFirst, false);

    // Even if BOTH canvases have recent user ink & allowMiClearOldSketches is ON, NEVER clear!
    const bothRecent = resolveAutoSketchPlacement({
      preferredCanvas: 'easel',
      easelHidden: false,
      easelHasInk: true,
      floorHasInk: true,
      easelLastUserDrawAt: now - 15_000,
      floorLastUserDrawAt: now - 25_000,
      allowMiClearOldSketches: true,
      quadrantCursor: 1,
      nowMs: now,
    });
    assert.equal(bothRecent.clearFirst, false);
    assert.ok(bothRecent.region.size < 0.6);
  });

  it('uses open sub-quadrants without clearing when allowMiClearOldSketches is OFF', () => {
    const now = 500_000;
    const p1 = resolveAutoSketchPlacement({
      preferredCanvas: 'easel',
      easelHidden: false,
      easelHasInk: true,
      floorHasInk: false,
      easelLastUserDrawAt: 0,
      floorLastUserDrawAt: 0,
      allowMiClearOldSketches: false,
      quadrantCursor: 0,
      nowMs: now,
    });
    assert.equal(p1.canvas, 'easel');
    assert.equal(p1.clearFirst, false);
    assert.ok(p1.region.size < 0.6);
    assert.equal(p1.nextQuadrantCursor, 1);

    const p2 = resolveAutoSketchPlacement({
      preferredCanvas: 'easel',
      easelHidden: false,
      easelHasInk: true,
      floorHasInk: false,
      easelLastUserDrawAt: 0,
      floorLastUserDrawAt: 0,
      allowMiClearOldSketches: true,
      quadrantCursor: 0,
      nowMs: now,
    });
    assert.equal(p2.clearFirst, true);
  });

  it('answers "what did you draw?" accurately using lastAutoDoodle working memory', () => {
    const res = composeBuiltInReply({
      userText: 'what did you draw?',
      timeOfDay: 'morning',
      weather: 'breeze',
      grudgeScore: 0,
      lastAutoDoodle: {
        label: 'a little curled-up cat',
        canvas: 'easel',
        at: Date.now(),
      },
    });
    assert.ok(
      res.reply.toLowerCase().includes('cat'),
      `expected reply to mention cat, got: "${res.reply}"`,
    );
    assert.ok(
      res.reply.toLowerCase().includes('easel'),
      `expected reply to mention easel, got: "${res.reply}"`,
    );
  });

  it('switches to floor when autonomous sketching has no preferredCanvas and easel already has ink', () => {
    const now = 500_000;
    const placed = resolveAutoSketchPlacement({
      easelHidden: false,
      easelHasInk: true,
      floorHasInk: false,
      easelLastUserDrawAt: 0,
      floorLastUserDrawAt: 0,
      allowMiClearOldSketches: false,
      quadrantCursor: 0,
      nowMs: now,
    });
    assert.equal(placed.canvas, 'floor');
    assert.equal(placed.clearFirst, false);
  });
});
