import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeFallbackImageEmbedding,
  computeFallbackTextEmbedding,
  EARS_EMBED_DIM,
  EYES_EMBED_DIM,
} from './onnxSenses';
import { EARS_INTENTS, MiEarsBrain } from './miEarsBrain';
import {
  buildFusedVisualFeature,
  buildSyntheticDoodleStrokes,
  extractStrokeFeatures,
  MiVisionBrain,
  VISION_FUSED_DIM,
} from './miVisionBrain';
import { MiSketchNet } from './miSketchNet';
import {
  checkTicTacToeWinner,
  MiGameNet,
  readTicTacToeBoardFromInkGrid,
  type CellMark,
} from './miGameNet';
import type { AffectiveCore4D } from './miEmotions';

const NEUTRAL_AFFECT: AffectiveCore4D = {
  valence: 0.2,
  arousal: 0.45,
  socialOpenness: 0.3,
  mischief: 0.25,
};

function l2Norm(vec: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) sum += vec[i] * vec[i];
  return Math.sqrt(sum);
}

test('Fallback embeddings return unit-normalized deterministic vectors with expected dimensions', () => {
  const e1 = computeFallbackTextEmbedding("it's getting kind of dim in here");
  const e2 = computeFallbackTextEmbedding("it's getting kind of dim in here");
  assert.equal(e1.length, EARS_EMBED_DIM);
  assert.ok(Math.abs(l2Norm(e1) - 1.0) < 1e-3, `text norm=${l2Norm(e1)}`);
  for (let i = 0; i < e1.length; i++) assert.equal(e1[i], e2[i]);

  const star = extractStrokeFeatures(buildSyntheticDoodleStrokes('star', 0));
  const imgEmb = computeFallbackImageEmbedding(star.grid20x20, star.geom8);
  assert.equal(imgEmb.length, EYES_EMBED_DIM);
  assert.ok(Math.abs(l2Norm(imgEmb) - 1.0) < 1e-3, `image norm=${l2Norm(imgEmb)}`);
});

test('MiEarsBrain classifies indirect commands, Sentiment Bridge detects praise/scold, and teachPhrase learns online', () => {
  const ears = new MiEarsBrain(42107);
  ears.bootstrapFromAnchors(4, 0.08);

  assert.ok(ears.getParamCount() > 20_000, `ears params=${ears.getParamCount()}`);
  assert.equal(EARS_INTENTS.length, 31);

  // Indirect natural phrasing -> lamp
  const dimPhrase = "it's getting kind of dim in here";
  const dimRes = ears.classify(dimPhrase, computeFallbackTextEmbedding(dimPhrase));
  assert.equal(dimRes.intent, 'landmark_lamp', `got ${dimRes.intent} (${dimRes.confidence.toFixed(2)})`);
  assert.ok(dimRes.confidence >= 0.45, `dim confidence=${dimRes.confidence}`);

  // Sketch doodle & Tic-Tac-Toe & Open conversation
  const drawPhrase = 'draw a little star for me';
  const drawRes = ears.classify(drawPhrase, computeFallbackTextEmbedding(drawPhrase));
  assert.equal(drawRes.intent, 'sketch_doodle', `got ${drawRes.intent}`);

  const tttPhrase = "let's play tic tac toe";
  const tttRes = ears.classify(tttPhrase, computeFallbackTextEmbedding(tttPhrase));
  assert.equal(tttRes.intent, 'play_tictactoe', `got ${tttRes.intent}`);

  const chatPhrase = 'tell me a story about why the sky is made of paper';
  const chatRes = ears.classify(chatPhrase, computeFallbackTextEmbedding(chatPhrase));
  assert.equal(chatRes.intent, 'open_conversation', `got ${chatRes.intent}`);

  // Sentiment Bridge: praise vs rule scold
  const praiseText = 'good job mi, you are so sweet and adorable!';
  const praisePulse = ears.analyzeSentiment(praiseText, computeFallbackTextEmbedding(praiseText));
  assert.ok(praisePulse.valenceDelta > 0, `praise valence=${praisePulse.valenceDelta}`);
  assert.ok(praisePulse.rewardDelta > 0, `praise reward=${praisePulse.rewardDelta}`);

  const scoldText = 'hey no cheating, stay inside the box and play fair!';
  const scoldPulse = ears.analyzeSentiment(scoldText, computeFallbackTextEmbedding(scoldText));
  assert.equal(scoldPulse.isRuleScold, true, 'should detect rule scold');
  assert.ok(scoldPulse.mischiefDelta < 0, `scold mischief=${scoldPulse.mischiefDelta}`);

  // Online teachPhrase + serialization + frozen layer protection
  const slang = 'boop the glowy stick';
  const slangEmb = computeFallbackTextEmbedding(slang);
  const taught = ears.teachPhrase(slang, slangEmb, 'landmark_lamp', 'fallback');
  assert.equal(taught.intent, 'landmark_lamp');
  assert.ok(ears.learningUpdates > 0);
  const slangRes = ears.classify(slang, slangEmb);
  assert.equal(slangRes.intent, 'landmark_lamp');
  assert.ok(slangRes.confidence >= 0.7, `taught slang confidence=${slangRes.confidence}`);

  // Serialize & deserialize preserves taught slang and weights
  const snap = ears.serialize();
  const restored = new MiEarsBrain(1);
  assert.equal(restored.deserialize(snap), true);
  assert.equal(restored.taughtPrototypes.length, 1);
  assert.equal(restored.classify(slang, slangEmb).intent, 'landmark_lamp');

  // Frozen layer lock prevents mutating ears_w2 during teachPhrase
  ears.frozenLayers.add('ears_w2');
  const w2Before = Float32Array.from(ears.getLayerSlice('ears_w2')!);
  const slang2 = 'zing the rain petals';
  ears.teachPhrase(slang2, computeFallbackTextEmbedding(slang2), 'landmark_sprout', 'fallback');
  const w2After = ears.getLayerSlice('ears_w2')!;
  for (let i = 0; i < w2Before.length; i++) {
    assert.equal(w2After[i], w2Before[i], 'Frozen ears_w2 must not change');
  }
});

test('MiVisionBrain recognizes built-in doodles, learns few-shot concepts, and deletes prototypes cleanly', () => {
  const vision = new MiVisionBrain(55319);
  vision.bootstrapClassifier(12, 0.1);
  assert.ok(vision.getParamCount() > 9_000, `vision params=${vision.getParamCount()}`);

  const conceptsToVerify = ['star', 'heart', 'house', 'boat', 'spiral'] as const;
  let hits = 0;
  for (const concept of conceptsToVerify) {
    const strokes = buildSyntheticDoodleStrokes(concept, 1);
    const extracted = extractStrokeFeatures(strokes);
    const imgEmb = computeFallbackImageEmbedding(extracted.grid20x20, extracted.geom8);
    const fused = buildFusedVisualFeature(imgEmb, extracted.grid20x20, extracted.geom8);
    assert.equal(fused.length, VISION_FUSED_DIM);
    const pred = vision.predict(fused);
    if (pred.label === concept) hits += 1;
  }
  assert.ok(hits >= 4, `Expected at least 4/5 built-in concepts recognized, got ${hits}/5`);

  // Few-shot custom concept ("frog")
  const frogStrokes: [number, number][][] = [
    [
      [0.2, 0.6],
      [0.35, 0.42],
      [0.65, 0.42],
      [0.8, 0.6],
      [0.68, 0.78],
      [0.32, 0.78],
      [0.2, 0.6],
    ],
    [
      [0.32, 0.4],
      [0.32, 0.28],
      [0.42, 0.28],
      [0.42, 0.4],
    ],
    [
      [0.58, 0.4],
      [0.58, 0.28],
      [0.68, 0.28],
      [0.68, 0.4],
    ],
  ];
  const frogExt = extractStrokeFeatures(frogStrokes);
  const frogFused = buildFusedVisualFeature(
    computeFallbackImageEmbedding(frogExt.grid20x20, frogExt.geom8),
    frogExt.grid20x20,
    frogExt.geom8,
  );
  const proto = vision.teachConcept('frog', frogFused, frogStrokes, null);
  assert.equal(proto.label, 'frog');
  assert.ok(vision.conceptLabels.includes('frog'));

  const frogPred = vision.predict(frogFused);
  assert.equal(frogPred.label, 'frog', `got ${frogPred.label}`);
  assert.ok(frogPred.confidence >= 0.55);

  // Serialize / deserialize round-trip
  const snap = vision.serialize();
  const restored = new MiVisionBrain(2);
  assert.equal(restored.deserialize(snap), true);
  assert.equal(restored.taughtPrototypes.length, 1);
  assert.equal(restored.predict(frogFused).label, 'frog');

  // Delete prototype
  restored.deleteTaughtPrototype(proto.id);
  assert.equal(restored.taughtPrototypes.length, 0);
});

test('MiSketchNet generates emotion-modulated strokes, learns custom shapes, and draws Tic-Tac-Toe marks', () => {
  const sketch = new MiSketchNet(77123);
  sketch.runBootstrapSync(2);
  const params = sketch.getParamCount();
  assert.ok(params >= 25_000 && params <= 45_000, `sketch params=${params}`);

  const joyful = sketch.generateSketchOperations(
    'star',
    'joyful_giddy',
    { valence: 0.85, arousal: 0.8, socialOpenness: 0.8, mischief: 0.2 },
    [0.1, -0.1, 0.05, 0.0, 0.02, -0.05],
  );
  assert.ok(joyful.operations.length > 0);
  for (const op of joyful.operations) {
    assert.equal(op.op, 'polyline');
    assert.ok(op.points && op.points.length >= 2);
    for (const [x, y] of op.points) {
      assert.ok(Number.isFinite(x) && Number.isFinite(y));
      assert.ok(x >= 0 && x <= 1 && y >= 0 && y <= 1);
    }
  }

  // Shy emotion draws smaller / tucked toward corner than joyful_giddy
  const shy = sketch.generateSketchOperations(
    'star',
    'shy',
    { valence: 0.1, arousal: 0.2, socialOpenness: -0.6, mischief: 0.05 },
    [0.1, -0.1, 0.05, 0.0, 0.02, -0.05],
  );
  const bboxArea = (ops: typeof joyful.operations) => {
    let minX = 1;
    let maxX = 0;
    let minY = 1;
    let maxY = 0;
    for (const op of ops) {
      if (op.op !== 'polyline' || !op.points) continue;
      for (const [x, y] of op.points) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    return Math.max(0, maxX - minX) * Math.max(0, maxY - minY);
  };
  assert.ok(
    bboxArea(shy.operations) < bboxArea(joyful.operations),
    `Expected shy area (${bboxArea(shy.operations).toFixed(4)}) < joyful (${bboxArea(joyful.operations).toFixed(4)})`,
  );

  // Mischievous emotion adds extra cheeky doodle ops
  const mischievous = sketch.generateSketchOperations(
    'heart',
    'mischievous',
    { valence: 0.5, arousal: 0.7, socialOpenness: 0.5, mischief: 0.9 },
    [0.1, 0.2, -0.1, 0.05, 0.1, -0.05],
  );
  assert.ok(mischievous.operations.length >= 2);

  // Few-shot imitation of custom user concept
  const learned = sketch.learnUserConcept('lightning', [
    [
      [0.55, 0.15],
      [0.35, 0.52],
      [0.54, 0.52],
      [0.42, 0.88],
    ],
  ]);
  assert.equal(learned.label, 'lightning');
  assert.ok(sketch.getAvailableConcepts().includes('lightning'));
  const imitated = sketch.generateSketchOperations('lightning', 'curious', NEUTRAL_AFFECT, [0, 0, 0, 0, 0, 0]);
  assert.ok(imitated.operations.length > 0);

  // Tic-Tac-Toe O stroke inside cell & cheat outside grid
  const insideOps = sketch.generateTicTacToeMarkOps(4, 'O', NEUTRAL_AFFECT, [0, 0, 0, 0, 0, 0], false);
  const cheatOps = sketch.generateTicTacToeMarkOps(4, 'O', NEUTRAL_AFFECT, [0, 0, 0, 0, 0, 0], true);
  assert.ok(insideOps.length >= 1);
  assert.ok(cheatOps.length >= 1);

  // Serialization preserves learned concepts
  const snap = sketch.serialize();
  const restored = new MiSketchNet(5);
  assert.equal(restored.deserialize(snap), true);
  assert.ok(restored.getAvailableConcepts().includes('lightning'));
});

test('MiGameNet wins/blocks tactically, scans synthetic 3x3 ink grids, and learns from outcomes & rule scolds', () => {
  const game = new MiGameNet(91337);
  game.bootstrapSelfPlay(320);
  const params = game.getParamCount();
  assert.ok(params >= 15_000 && params <= 25_000, `game params=${params}`);

  // Immediate winning move for O (row 0 has O, O, empty -> cell 2)
  const winBoard: CellMark[] = [
    'O', 'O', 'empty',
    'X', 'X', 'empty',
    'empty', 'empty', 'empty',
  ];
  const winMove = game.chooseMove(winBoard, 0.1, false);
  assert.equal(winMove.cellIndex, 2, `Expected winning cell 2, got ${winMove.cellIndex}`);
  assert.equal(winMove.policyProbs.length, 9);

  // Immediate block of X (col 0 has X, empty, X -> cell 3)
  const blockBoard: CellMark[] = [
    'X', 'O', 'empty',
    'empty', 'empty', 'empty',
    'X', 'empty', 'empty',
  ];
  const blockMove = game.chooseMove(blockBoard, 0.1, false);
  assert.equal(blockMove.cellIndex, 3, `Expected blocking cell 3, got ${blockMove.cellIndex}`);

  // Winner detection
  assert.equal(
    checkTicTacToeWinner(['X', 'X', 'X', 'O', 'O', 'empty', 'empty', 'empty', 'empty']),
    'X',
  );
  assert.equal(
    checkTicTacToeWinner(['X', 'O', 'X', 'X', 'O', 'O', 'O', 'X', 'X']),
    'draw',
  );

  // Synthetic 60x60 ink grid scanner: draw an X in cell 0 and an O in cell 4
  const size = 60;
  const grid = new Float32Array(size * size);
  const drawSeg = (x0: number, y0: number, x1: number, y1: number) => {
    for (let s = 0; s <= 40; s++) {
      const t = s / 40;
      const gx = Math.round((x0 + (x1 - x0) * t) * (size - 1));
      const gy = Math.round((y0 + (y1 - y0) * t) * (size - 1));
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const px = gx + dx;
          const py = gy + dy;
          if (px >= 0 && px < size && py >= 0 && py < size) {
            grid[py * size + px] = 1;
          }
        }
      }
    }
  };
  // Cell 0 center (0.22, 0.22): draw X
  drawSeg(0.16, 0.16, 0.28, 0.28);
  drawSeg(0.28, 0.16, 0.16, 0.28);
  // Cell 4 center (0.5, 0.5): draw O ring
  for (let i = 0; i < 24; i++) {
    const a0 = (i / 24) * Math.PI * 2;
    const a1 = ((i + 1) / 24) * Math.PI * 2;
    drawSeg(
      0.5 + Math.cos(a0) * 0.065,
      0.5 + Math.sin(a0) * 0.065,
      0.5 + Math.cos(a1) * 0.065,
      0.5 + Math.sin(a1) * 0.065,
    );
  }
  const scanned = readTicTacToeBoardFromInkGrid(grid, size, new Set([4]));
  assert.equal(scanned[0], 'X', `cell 0=${scanned[0]}`);
  assert.equal(scanned[4], 'O', `cell 4=${scanned[4]}`);
  assert.equal(scanned[8], 'empty', `cell 8=${scanned[8]}`);

  // Outcome learning & rule-scold adaptation
  const updatesBefore = game.stats.learningUpdates;
  const ruleBefore = game.stats.ruleAbidingScore;
  game.learnFromGameOutcome(
    [{ board: blockBoard, mischief: 0.1, chosenCell: 3 }],
    'O',
  );
  assert.equal(game.stats.wins, 1);
  assert.ok(game.stats.learningUpdates > updatesBefore);

  game.recordRuleScold();
  assert.ok(game.stats.ruleAbidingScore > ruleBefore);

  // Serialize / deserialize round-trip
  const snap = game.serialize();
  const restored = new MiGameNet(9);
  assert.equal(restored.deserialize(snap), true);
  assert.equal(restored.stats.wins, 1);
  assert.ok(Math.abs(restored.stats.ruleAbidingScore - game.stats.ruleAbidingScore) < 1e-6);
});
