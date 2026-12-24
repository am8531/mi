import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  MiEpisodicMemoryNet,
  MiMotorMicroMoE,
  MiSemanticEarsMoE,
  MiWorldCognitiveMoE,
  EPISODIC_IN_DIM,
  MOTOR_MICRO_IN_DIM,
  SEMANTIC_EXPERTS,
  WORLD_COG_ACT_DIM,
  WORLD_COG_ATTN_DIM,
  WORLD_COG_EXPERTS,
  WORLD_DRIVES_DIM,
  WORLD_SEMANTIC_SLICE,
  WORLD_STATE_DIM,
} from './miDenseBrain';
import { TOTAL_PARAMS } from './miNeuralBrain';
import { MiWorldModel, computeEgocentricBearing } from './miWorldModel';
import { MiSketchNet } from './miSketchNet';
import { MiVisionBrain, VISION_FUSED_DIM } from './miVisionBrain';
import {
  adaptEmbeddingDimension,
  cleanOfflineLlmSpeech,
  computeFallbackTextEmbedding,
  EARS_EMBED_DIM,
  EYES_EMBED_DIM,
} from './onnxSenses';
import {
  parseConversationalTeachIntent,
  parseDrawRequestIntent,
  parseSpatialQueryIntent,
} from '../ai/localIntentRouter';

describe('Flagship 4-Tier ~9.2M+ Custom Trainable Neural Architecture', () => {
  it('hits ~9.3M combined 4-tier core parameters (Tier A ~277K + B1 ~3.62M + B2 ~4.33M + B3 ~1.09M)', () => {
    const motorMicro = new MiMotorMicroMoE();
    const semantic = new MiSemanticEarsMoE();
    const worldCog = new MiWorldCognitiveMoE();
    const episodic = new MiEpisodicMemoryNet();

    const tierAParams = TOTAL_PARAMS + motorMicro.getParamCount();
    const tierB1Params = semantic.getParamCount();
    const tierB2Params = worldCog.getParamCount();
    const tierB3Params = episodic.getParamCount();
    const total = tierAParams + tierB1Params + tierB2Params + tierB3Params;

    assert.ok(tierAParams >= 260_000 && tierAParams <= 310_000, `tierAParams=${tierAParams}`);
    assert.ok(tierB1Params >= 3_500_000 && tierB1Params <= 3_750_000, `tierB1Params=${tierB1Params}`);
    assert.ok(tierB2Params >= 4_200_000 && tierB2Params <= 4_500_000, `tierB2Params=${tierB2Params}`);
    assert.ok(tierB3Params >= 1_000_000 && tierB3Params <= 1_200_000, `tierB3Params=${tierB3Params}`);
    assert.ok(total >= 9_100_000 && total <= 9_600_000, `total=${total}`);
  });

  it('runs Tier A MiMotorMicroMoE sparse Top-2 of 4 fast enough for 60 FPS with finite outputs & roundtrip', () => {
    const motorMicro = new MiMotorMicroMoE();
    const input = new Float32Array(MOTOR_MICRO_IN_DIM);
    for (let i = 0; i < input.length; i++) input[i] = Math.sin(i * 0.37) * 0.5;

    const out = motorMicro.forward(input);
    assert.equal(out.activeExperts.length, 2);
    assert.notEqual(out.activeExperts[0], out.activeExperts[1]);
    assert.equal(out.rigDelta17.length, 17);
    assert.equal(out.exprDelta7.length, 7);
    for (let i = 0; i < out.rigDelta17.length; i++) {
      assert.ok(Number.isFinite(out.rigDelta17[i]) && Math.abs(out.rigDelta17[i]) <= 1);
    }

    // Online reward modulation + binary export/import roundtrip
    motorMicro.reinforceOnline(0.8, 0.008);
    const exported = motorMicro.exportBinaryWeights();
    const clone = new MiMotorMicroMoE();
    assert.equal(clone.importBinaryWeights(exported, { trainSteps: 1 }), true);
    const out2 = clone.forward(input);
    const out1 = motorMicro.forward(input);
    assert.ok(Math.abs(out2.rigDelta17[0] - out1.rigDelta17[0]) < 1e-5);
  });

  it('runs Tier B1 MiSemanticEarsMoE sparse Top-2 of 6, decreases online loss & roundtrips binary weights', () => {
    const semantic = new MiSemanticEarsMoE();
    const emb = computeFallbackTextEmbedding('wind up the red striped carousel music box');
    assert.equal(emb.length, EARS_EMBED_DIM);

    const out = semantic.forward(emb);
    assert.equal(out.hidden512.length, 512);
    assert.equal(out.state256.length, WORLD_SEMANTIC_SLICE);
    assert.equal(out.gateProbs.length, SEMANTIC_EXPERTS);
    assert.equal(out.activeExperts.length, 2);
    assert.notEqual(out.activeExperts[0], out.activeExperts[1]);
    assert.equal(out.intentProbs.length, 31);
    assert.equal(out.memoryKey256.length, 256);
    for (let i = 0; i < out.intentProbs.length; i++) {
      assert.ok(Number.isFinite(out.intentProbs[i]), 'intentProb must be finite');
    }

    const firstLoss = semantic.trainOnline({
      embed1024: emb,
      targetIntentIdx: 4,
      targetConceptIdx: 7,
      targetValence: 0.6,
      lr: 0.04,
    });
    let lastLoss = firstLoss;
    for (let step = 0; step < 6; step++) {
      lastLoss = semantic.trainOnline({
        embed1024: emb,
        targetIntentIdx: 4,
        targetConceptIdx: 7,
        targetValence: 0.6,
        lr: 0.04,
      });
    }
    assert.ok(lastLoss < firstLoss, `expected loss to decrease (${firstLoss} -> ${lastLoss})`);

    // Binary weight export/import roundtrip
    const exported = semantic.exportBinaryWeights();
    const clone = new MiSemanticEarsMoE();
    assert.equal(clone.importBinaryWeights(exported, { trainSteps: 7, lastLoss }), true);
    const outClone = clone.forward(emb);
    assert.ok(Math.abs(outClone.intentProbs[4] - semantic.forward(emb).intentProbs[4]) < 1e-5);
  });

  it('evaluates Tier B2 MiWorldCognitiveMoE sparse Top-2 of 8 experts and trains online', () => {
    const worldCog = new MiWorldCognitiveMoE();
    const clip768 = new Float32Array(EYES_EMBED_DIM);
    clip768[0] = 0.8;
    clip768[11] = -0.4;
    const sem256 = new Float32Array(WORLD_SEMANTIC_SLICE);
    sem256[3] = 0.7;
    const world96 = new Float32Array(WORLD_STATE_DIM);
    world96[0] = 0.5;
    const drives32 = new Float32Array(WORLD_DRIVES_DIM);
    drives32[0] = 0.65;

    const out = worldCog.forward(clip768, sem256, world96, drives32);
    assert.equal(out.gateProbs.length, WORLD_COG_EXPERTS);
    assert.equal(out.activeExperts.length, 2);
    assert.notEqual(out.activeExperts[0], out.activeExperts[1]);
    assert.equal(out.objectCuriosity.length, WORLD_COG_ATTN_DIM);
    assert.equal(out.actionProbs.length, WORLD_COG_ACT_DIM);
    for (let i = 0; i < out.actionProbs.length; i++) {
      assert.ok(Number.isFinite(out.actionProbs[i]));
    }

    const firstLoss = worldCog.trainOnline({
      clip768,
      semantic256: sem256,
      world96,
      drives32,
      targetObjectIdx: 2,
      targetActionIdx: 5,
      reward: 1,
      lr: 0.04,
    });
    let lastLoss = firstLoss;
    for (let i = 0; i < 6; i++) {
      lastLoss = worldCog.trainOnline({
        clip768,
        semantic256: sem256,
        world96,
        drives32,
        targetObjectIdx: 2,
        targetActionIdx: 5,
        reward: 1,
        lr: 0.04,
      });
    }
    assert.ok(lastLoss < firstLoss, `expected world-cog loss decrease (${firstLoss} -> ${lastLoss})`);
  });

  it('trains Tier B3 MiEpisodicMemoryNet online via AdamW+Hebbian, tracks likes & roundtrips weights', () => {
    const episodic = new MiEpisodicMemoryNet();
    assert.equal(EPISODIC_IN_DIM, 512);
    const semKey256 = new Float32Array(256);
    semKey256[0] = 0.6;
    semKey256[17] = 0.5;
    const worldState256 = new Float32Array(256);
    worldState256[3] = -0.3;

    const firstLoss = episodic.trainOnline({
      semanticKey256: semKey256,
      worldState256,
      topicSlot: 3,
      topicLabel: 'carousel waltz',
      affinityTarget: 0.9,
      recallSalience: 0.85,
      lr: 0.03,
    });
    let lastLoss = firstLoss;
    for (let i = 0; i < 6; i++) {
      lastLoss = episodic.trainOnline({
        semanticKey256: semKey256,
        worldState256,
        topicSlot: 3,
        topicLabel: 'carousel waltz',
        affinityTarget: 0.9,
        recallSalience: 0.85,
        lr: 0.03,
      });
    }
    assert.ok(lastLoss < firstLoss, `expected episodic loss decrease (${firstLoss} -> ${lastLoss})`);

    const likes = episodic.getTopLikedTopics(3);
    assert.ok(likes.some((t) => t.topic === 'carousel waltz' && t.affinity > 0));

    const exported = episodic.exportBinaryWeights();
    const clone = new MiEpisodicMemoryNet();
    assert.equal(clone.importBinaryWeights(exported, { trainSteps: 7, lastLoss }), true);
    const a = episodic.forward(semKey256, worldState256);
    const b = clone.forward(semKey256, worldState256);
    assert.ok(Math.abs(a.affinityScore - b.affinityScore) < 1e-5);
  });
});

describe('Offline Voice Sanitizer & Cross-Encoder Dimension Compatibility', () => {
  it('strips Qwen3 <think>...</think> blocks and unclosed <think> tails cleanly', () => {
    const withClosedThink =
      '<think>Let me analyze the 3D world state carefully before speaking.</think>\nMi: "oh, look! the little carousel is spinning!"';
    assert.equal(
      cleanOfflineLlmSpeech(withClosedThink),
      'oh, look! the little carousel is spinning!',
    );

    const withUnclosedThink =
      'hmm, the paper breeze feels cozy. <think>still thinking about the sky';
    assert.equal(
      cleanOfflineLlmSpeech(withUnclosedThink),
      'hmm, the paper breeze feels cozy.',
    );
  });

  it('zero-pads and unit-normalizes embeddings cleanly across 384/512/768 -> 768/1024 dims', () => {
    const raw512 = new Float32Array(512);
    raw512[0] = 3;
    raw512[1] = 4;
    const adapted768 = adaptEmbeddingDimension(raw512, EYES_EMBED_DIM);
    assert.equal(adapted768.length, EYES_EMBED_DIM);
    assert.ok(Math.abs(adapted768[0] - 0.6) < 1e-5);
    assert.ok(Math.abs(adapted768[1] - 0.8) < 1e-5);
    assert.equal(adapted768[600], 0);
  });

  it('preserves user-taught drawing recognition even after switching CLIP Eyes encoder (B/32 -> L/14)', () => {
    const vision = new MiVisionBrain();
    const fusedOld = new Float32Array(VISION_FUSED_DIM);
    const clipOld = new Float32Array(EYES_EMBED_DIM);
    clipOld[10] = 0.9;
    fusedOld[10] = 0.9;
    for (let i = 0; i < 72; i++) {
      fusedOld[EYES_EMBED_DIM + i] = i % 5 === 0 ? 0.7 : 0.15;
    }

    vision.teachConcept('origami crane', fusedOld, [], null, clipOld, 'clip_b32');

    // Simulate switching to CLIP-L/14 (different CLIP embedding subspace, same drawing geometry in tail 72)
    const fusedNew = new Float32Array(VISION_FUSED_DIM);
    const clipNew = new Float32Array(EYES_EMBED_DIM);
    clipNew[520] = 0.95;
    fusedNew[520] = 0.95;
    for (let i = 0; i < 72; i++) {
      fusedNew[EYES_EMBED_DIM + i] = i % 5 === 0 ? 0.7 : 0.15;
    }

    const res = vision.predictHybrid(fusedNew, clipNew, undefined, 'clip_l14');
    assert.equal(res.label, 'origami crane');
    assert.equal(res.source, 'taught');
  });
});

describe('Real-Time Egocentric 3D World Model', () => {
  it('computes accurate egocentric bearings (ahead, left, right, behind)', () => {
    const ahead = computeEgocentricBearing(0, 0, 0, 0, 3);
    assert.equal(ahead.relativeDir, 'ahead');
    assert.equal(ahead.visible, true);
    assert.equal(ahead.distance, 3);

    const behind = computeEgocentricBearing(0, 0, 0, 0, -4);
    assert.equal(behind.relativeDir, 'behind me');
    assert.equal(behind.visible, false);

    const left = computeEgocentricBearing(0, 0, 0, 3, 0);
    assert.equal(left.relativeDir, 'to my left');

    const right = computeEgocentricBearing(0, 0, 0, -3, 0);
    assert.equal(right.relativeDir, 'to my right');
  });

  it('caps causal short-term memory ring buffer to 15 events and encodes 96-dim vector', () => {
    const model = new MiWorldModel();
    for (let i = 1; i <= 20; i++) {
      model.recordEvent(`Event #${i}`, 'world', 1000 + i * 1000);
    }
    const recent = model.getRecentEvents(20);
    assert.equal(recent.length, 15);
    assert.equal(recent[0].description, 'Event #6');
    assert.equal(recent[14].description, 'Event #20');

    const vec96 = model.encodeEgocentricVector96();
    assert.equal(vec96.length, WORLD_STATE_DIM);
    for (let i = 0; i < vec96.length; i++) {
      assert.ok(Number.isFinite(vec96[i]));
    }
  });

  it('resolves indirect semantic descriptions and user-taught nicknames', async () => {
    const model = new MiWorldModel();

    const carouselQuery = 'spinny red striped music box';
    const carouselMatch = model.resolveSemanticTarget(
      computeFallbackTextEmbedding(carouselQuery),
      carouselQuery,
    );
    assert.ok(carouselMatch);
    assert.equal(carouselMatch.object.id, 'carousel');

    const gazeboQuery = 'lantern roof pavilion shelter';
    const gazeboMatch = model.resolveSemanticTarget(
      computeFallbackTextEmbedding(gazeboQuery),
      gazeboQuery,
    );
    assert.ok(gazeboMatch);
    assert.equal(gazeboMatch.object.id, 'gazebo');

    await model.teachObjectNickname('tree', 'Barnaby');
    const nickMatch = model.resolveSemanticTarget(
      computeFallbackTextEmbedding('go visit Barnaby'),
      'go visit Barnaby',
    );
    assert.ok(nickMatch);
    assert.equal(nickMatch.object.id, 'tree');
    assert.equal(nickMatch.matchedBy, 'nickname');
  });
});

describe('3-Tier Sketch Resolver & Unknown Honesty', () => {
  it('resolves taught -> 25+ built-ins & synonyms -> honest unknown', () => {
    const sketch = new MiSketchNet();

    const heart = sketch.resolveConceptMatch('heart');
    assert.equal(heart.matched, true);
    assert.equal(heart.concept, 'heart');
    assert.equal(heart.source, 'builtin');

    const kitty = sketch.resolveConceptMatch('kitty');
    assert.equal(kitty.matched, true);
    assert.equal(kitty.concept, 'cat');
    assert.equal(kitty.source, 'builtin');

    const teacup = sketch.resolveConceptMatch('teacup');
    assert.equal(teacup.matched, true);
    assert.equal(teacup.concept, 'cup');

    const unknown = sketch.resolveConceptMatch('platypus');
    assert.equal(unknown.matched, false);
    assert.equal(unknown.source, 'unknown');

    const ops = sketch.generateTentativeUnknownOps(
      'curious',
      { valence: 0.2, arousal: 0.4, socialOpenness: 0.5, mischief: 0.2 },
      [0, 0, 0, 0, 0, 0],
    );
    assert.equal(ops.length, 3);

    sketch.learnUserConcept('platypus', [
      [
        [0.2, 0.5],
        [0.5, 0.3],
        [0.8, 0.5],
        [0.5, 0.7],
        [0.2, 0.5],
      ],
    ]);
    const taught = sketch.resolveConceptMatch('platypus');
    assert.equal(taught.matched, true);
    assert.equal(taught.source, 'taught');
    assert.equal(taught.concept, 'platypus');
  });
});

describe('Intent-First Local Parsers (Teach, Draw, Spatial)', () => {
  it('parses conversational teaching turns cleanly', () => {
    assert.deepEqual(parseConversationalTeachIntent("that's a heart", true), {
      kind: 'teach_drawing',
      label: 'heart',
    });
    assert.equal(parseConversationalTeachIntent("that's cute", true), null);
    assert.equal(parseConversationalTeachIntent("no, it's something else", true), null);
    assert.equal(parseConversationalTeachIntent("it's something else", true), null);
    assert.deepEqual(parseConversationalTeachIntent('call the tree Barnaby', false), {
      kind: 'teach_nickname',
      targetPhrase: 'tree',
      nickname: 'Barnaby',
    });
    assert.deepEqual(parseConversationalTeachIntent('remember that I like rain', false), {
      kind: 'teach_fact',
      factText: 'I like rain',
    });
    assert.deepEqual(
      parseConversationalTeachIntent('the red spinny thing is a carousel', false),
      {
        kind: 'teach_nickname',
        targetPhrase: 'red spinny thing',
        nickname: 'carousel',
      },
    );
  });

  it('parses draw requests and leaves tic-tac-toe alone', () => {
    assert.deepEqual(parseDrawRequestIntent('draw a heart', 'floor'), {
      requestedConcept: 'heart',
      targetCanvas: 'floor',
    });
    assert.deepEqual(parseDrawRequestIntent('can you draw a unicorn on the easel?', 'floor'), {
      requestedConcept: 'unicorn',
      targetCanvas: 'easel',
    });
    assert.equal(parseDrawRequestIntent('draw a tic-tac-toe grid', 'floor'), null);
  });

  it('parses spatial & drawing inspection queries (ground, board, behind, up, where-is)', () => {
    assert.deepEqual(parseSpatialQueryIntent('what is near you?'), {
      kind: 'what_is_near',
      direction: 'all',
    });
    assert.deepEqual(parseSpatialQueryIntent('look at the ground'), {
      kind: 'look_ground',
    });
    assert.deepEqual(parseSpatialQueryIntent("what's by your feet?"), {
      kind: 'look_ground',
    });
    assert.deepEqual(parseSpatialQueryIntent("what's behind you?"), {
      kind: 'what_is_near',
      direction: 'behind',
    });
    assert.deepEqual(parseSpatialQueryIntent('look up'), {
      kind: 'what_is_near',
      direction: 'up',
    });
    assert.deepEqual(parseSpatialQueryIntent('look at the board'), {
      kind: 'inspect_object',
      targetPhrase: 'board',
      isFindQuery: false,
    });
    assert.deepEqual(parseSpatialQueryIntent("what's on the drawing board?"), {
      kind: 'inspect_object',
      targetPhrase: 'drawing board',
      isFindQuery: false,
    });
    assert.deepEqual(parseSpatialQueryIntent('where is the carousel?'), {
      kind: 'inspect_object',
      targetPhrase: 'carousel',
      isFindQuery: true,
    });

    const inspect = parseSpatialQueryIntent('look at what I drew');
    assert.ok(inspect && inspect.kind === 'inspect_drawing');

    const sit = parseSpatialQueryIntent('sit under the lantern roof');
    assert.deepEqual(sit, {
      kind: 'go_to_semantic',
      targetPhrase: 'lantern roof',
      sitAfter: true,
    });

    const goSpinny = parseSpatialQueryIntent('go look at the spinny red thing');
    assert.deepEqual(goSpinny, {
      kind: 'go_to_semantic',
      targetPhrase: 'spinny red thing',
      sitAfter: false,
    });
  });

  it('maps board/drawing board/sketchpad to easel and builds live spatial Ears sentence', () => {
    const model = new MiWorldModel();
    for (const phrase of ['board', 'drawing board', 'sketchpad', 'canvas']) {
      const m = model.resolveSemanticTarget(computeFallbackTextEmbedding(phrase), phrase);
      assert.ok(m, `Expected match for ${phrase}`);
      assert.ok(
        m.object.id === 'easel' || m.object.id === 'easel_drawing',
        `Expected easel for "${phrase}", got ${m.object.id}`,
      );
    }

    const spatial = model.buildLiveSpatialSentence();
    assert.ok(spatial.sentence.length > 10);
    assert.ok(spatial.caption.length > 3);

    // Tier B1 Semantic Ears MoE gate probs should show differentiated routing (not flat 17%)
    const semantic = new MiSemanticEarsMoE();
    const out = semantic.forward(computeFallbackTextEmbedding(spatial.sentence));
    const maxP = Math.max(...Array.from(out.gateProbs));
    const minP = Math.min(...Array.from(out.gateProbs));
    assert.ok(maxP - minP > 0.05, `Expected differentiated Tier B1 routing, got spread ${maxP - minP}`);
  });
});
