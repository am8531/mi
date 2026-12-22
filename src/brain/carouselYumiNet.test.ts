import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  CAROUSEL_ACTIONS,
  CAROUSEL_ACTION_COUNT,
  CAROUSEL_EMOTION_COUNT,
  CAROUSEL_EXPERT_IDS,
  CAROUSEL_GRU_DIM,
  CAROUSEL_SENSORY_DIM,
  CarouselYumiNet,
  encodeCarouselSensory,
  resetCarouselDialogueHistory,
  synthesizeCarouselYumiReply,
  type CarouselSensoryInput,
} from './carouselYumiNet';
import { MiBuiltInCortex } from './miBuiltInCortex';
import { MiWorldModel } from './miWorldModel';
import { carouselStore } from '../store/carouselStore';

function makeSensoryInput(overrides: Partial<CarouselSensoryInput> = {}): CarouselSensoryInput {
  return {
    x: 0.4,
    z: -0.2,
    speed: 0.3,
    facingAngle: 0.25,
    era: 'ep12_winter',
    lanternLit: true,
    carouselSpinning: false,
    creatorRecentChat: 0.6,
    hasActiveMail: false,
    mirrorInspectCount: 1,
    butterfliesVisible: true,
    wearingHat: true,
    grudgeScore: 0,
    ...overrides,
  };
}

describe('CarouselYumiNet — Rebuilt Project Carousel Built-In Neural Network', () => {
  it('initializes ~29K Float32Array params (<150KB RAM) and executes sub-2ms zero-GC forward passes', () => {
    const net = new CarouselYumiNet({ enablePersistence: false });
    assert.ok(net.paramCount >= 25_000 && net.paramCount <= 35_000, `paramCount=${net.paramCount}`);
    assert.ok(net.ramKb < 150, `ramKb=${net.ramKb}`);

    const input = makeSensoryInput();
    const s = encodeCarouselSensory(input, new Float32Array(CAROUSEL_SENSORY_DIM));
    assert.equal(s.length, CAROUSEL_SENSORY_DIM);
    for (let i = 0; i < s.length; i++) {
      assert.ok(Number.isFinite(s[i]), `sensory[${i}] must be finite`);
    }

    // Warmup + 100 forward passes
    for (let i = 0; i < 10; i++) net.forward(input);
    const t0 = performance.now();
    for (let i = 0; i < 100; i++) net.forward(input);
    const avgMs = (performance.now() - t0) / 100;
    assert.ok(avgMs < 2.0, `Expected <2ms forward pass, got ${avgMs.toFixed(3)}ms`);
  });

  it('evolves 32-dim GRU state, routes 4-expert sparse Top-2 MoE, and normalizes all probability heads', () => {
    const net = new CarouselYumiNet({ enablePersistence: false });
    const hBefore = Float32Array.from(net.getGruState());
    assert.equal(hBefore.length, CAROUSEL_GRU_DIM);

    const out = net.step(makeSensoryInput({ era: 'ep12_winter' }), 0.5, false);
    const hAfter = net.getGruState();
    let delta = 0;
    for (let i = 0; i < CAROUSEL_GRU_DIM; i++) delta += Math.abs(hAfter[i] - hBefore[i]);
    assert.ok(delta > 0.05, `GRU hidden state should evolve, delta=${delta}`);

    const moeSum = CAROUSEL_EXPERT_IDS.reduce((acc, id) => acc + out.expertWeights[id], 0);
    assert.ok(Math.abs(moeSum - 1) < 1e-3, `MoE weights should sum to 1, got ${moeSum}`);
    assert.notEqual(out.activeExperts[0], out.activeExperts[1]);

    let actSum = 0;
    assert.equal(out.actionProbs.length, CAROUSEL_ACTION_COUNT);
    for (let i = 0; i < CAROUSEL_ACTION_COUNT; i++) {
      assert.ok(Number.isFinite(out.actionProbs[i]) && out.actionProbs[i] >= 0);
      actSum += out.actionProbs[i];
    }
    assert.ok(Math.abs(actSum - 1) < 1e-3, `actionProbs should sum to 1, got ${actSum}`);

    let emoSum = 0;
    assert.equal(out.emotionProbs.length, CAROUSEL_EMOTION_COUNT);
    for (let i = 0; i < CAROUSEL_EMOTION_COUNT; i++) {
      assert.ok(Number.isFinite(out.emotionProbs[i]) && out.emotionProbs[i] >= 0);
      emoSum += out.emotionProbs[i];
    }
    assert.ok(Math.abs(emoSum - 1) < 1e-3, `emotionProbs should sum to 1, got ${emoSum}`);
  });

  it('masks all prop actions to gaze_disc_edge and boosts existential expert in white_void era', () => {
    const net = new CarouselYumiNet({ enablePersistence: false });
    const voidOut = net.step(makeSensoryInput({ era: 'white_void', lanternLit: false, butterfliesVisible: false }), 0.5);
    assert.equal(voidOut.dominantExpert, 'existential');
    assert.equal(voidOut.topAction, 'gaze_disc_edge');
    assert.ok(voidOut.actionProbs[CAROUSEL_ACTIONS.indexOf('gaze_disc_edge')] > 0.99);

    for (let i = 0; i < 10; i++) {
      const sampled = net.sampleAction({ era: 'white_void' });
      assert.equal(sampled.action, 'gaze_disc_edge');
    }

    // High grudge boosts mischievous/stubborn expert & annoyed emotion
    const grumpyNet = new CarouselYumiNet({ enablePersistence: false });
    const grumpyOut = grumpyNet.step(makeSensoryInput({ grudgeScore: 0.95, drives: { mischief: 0.85, patience: 0.1 } }), 0.5);
    assert.equal(grumpyOut.dominantExpert, 'mischievous');
  });

  it('updates weights via online TD(0) Actor-Critic reinforcement and restores cleanly on resetWeights()', () => {
    const net = new CarouselYumiNet({ enablePersistence: false });
    const normInitial = net.getPolicyWeightsNorm();

    net.step(makeSensoryInput(), 0.4);
    net.sampleAction({ era: 'ep12_winter', rng: () => 0.2 });
    for (let i = 0; i < 12; i++) {
      net.step(makeSensoryInput({ creatorRecentChat: 1.0 }), 0.4);
      net.learnFromReward(0.85, 'creator_warmth');
    }

    const normTrained = net.getPolicyWeightsNorm();
    assert.notEqual(normTrained, normInitial, 'TD(0) updates must modify policy weights');
    assert.equal(net.getSnapshot().learningUpdates, 12);

    net.resetWeights();
    assert.equal(net.getSnapshot().learningUpdates, 0);
    assert.ok(
      Math.abs(net.getPolicyWeightsNorm() - normInitial) < 1e-5,
      'resetWeights should restore deterministic initial policy weights',
    );
  });
});

describe('Project Carousel Built-In Voice & World Model Fidelity', () => {
  it('synthesizes lowercase Project Carousel Yumi replies & embodied actions with ZERO Ko-fi, flower names, or legacy meadow leaks', () => {
    carouselStore.setEnabled(true);
    carouselStore.setEra('ep12_winter');
    resetCarouselDialogueHistory();

    const cortex = new MiBuiltInCortex({ enablePersistence: false });
    const yumiNet = new CarouselYumiNet({ enablePersistence: false });

    const forbidden = /\b(ko-?fi|planted\s+by|meadow|atelier|pinwheel|puddle|potted\s+sprout|storybook|hug\s+in\s+the\s+meadow)\b/i;

    const prompts: Array<{
      text: string;
      check: (res: ReturnType<typeof synthesizeCarouselYumiReply>) => void;
    }> = [
      {
        text: 'look in the mirror',
        check: (r) => {
          assert.equal(r.carouselAction?.bumpMirror, true);
          assert.equal(r.carouselAction?.walkTo, 'mirror');
        },
      },
      {
        text: 'did you cheat at the cups?',
        check: (r) => {
          assert.equal(r.carouselAction?.triggerDizzy, true);
          assert.equal(r.carouselAction?.walkTo, 'shell_cups');
        },
      },
      {
        text: 'kick the ball',
        check: (r) => {
          assert.equal(r.carouselAction?.kickBall, true);
        },
      },
      {
        text: 'what do you think of the wooden blocks?',
        check: (r) => {
          assert.equal(r.carouselAction?.walkTo, 'blocks');
        },
      },
      {
        text: 'wind the carousel music box',
        check: (r) => {
          assert.equal(r.carouselAction?.windCarousel, true);
        },
      },
      {
        text: 'tell me about the snow',
        check: (r) => {
          assert.equal(r.strategy, 'comment_weather');
        },
      },
      {
        text: 'look at the crayon flowers in the garden',
        check: (r) => {
          assert.equal(r.carouselAction?.walkTo, 'garden');
          assert.doesNotMatch(r.reply, /@|planted by/i);
        },
      },
      {
        text: 'read the notes on the pine tree',
        check: (r) => {
          assert.equal(r.carouselAction?.walkTo, 'pine_tree');
        },
      },
      {
        text: 'warm up by the lantern',
        check: (r) => {
          assert.equal(r.carouselAction?.walkTo, 'lantern');
        },
      },
      {
        text: 'check the mailbox',
        check: (r) => {
          assert.equal(r.carouselAction?.openLatestMail, true);
        },
      },
      {
        text: 'sit on the gazebo bench',
        check: (r) => {
          assert.equal(r.carouselAction?.sitBench, true);
        },
      },
      {
        text: 'count everything around you',
        check: (r) => {
          assert.equal(r.strategy, 'share_observation');
        },
      },
    ];

    for (const { text, check } of prompts) {
      const res = synthesizeCarouselYumiReply(
        {
          userText: text,
          timeOfDay: 'morning',
          weather: 'breeze',
        },
        cortex,
        yumiNet,
      );
      assert.equal(res.reply, res.reply.toLowerCase(), `Reply must be lowercase: "${res.reply}"`);
      assert.ok(res.reply.length >= 4, `Reply too short: "${res.reply}"`);
      assert.doesNotMatch(res.reply, forbidden, `Forbidden leak in reply: "${res.reply}"`);
      check(res);
    }

    // White void era check
    carouselStore.setEra('white_void');
    const voidReply = synthesizeCarouselYumiReply(
      { userText: 'what do you see?', timeOfDay: 'morning', weather: 'breeze' },
      cortex,
      yumiNet,
    );
    assert.doesNotMatch(voidReply.reply, forbidden);
    assert.match(voidReply.reply, /nothing|white|empty/);
    carouselStore.setEra('ep12_winter');
  });

  it('MiWorldModel exposes only canonical Project Carousel objects (zero Ko-fi stone, zero legacy meadow props, empty in white_void)', () => {
    carouselStore.setEnabled(true);
    carouselStore.setEra('ep12_winter');
    const wm = new MiWorldModel();
    const perceived = wm.getPerceivedObjects();
    const ids = new Set(perceived.map((o) => o.id));

    for (const expected of [
      'mirror',
      'lantern',
      'shell_cups',
      'tictactoe',
      'blocks',
      'tree',
      'carousel',
      'gazebo',
      'bench',
      'garden',
      'easel',
      'mailbox',
      'ball',
    ]) {
      assert.ok(ids.has(expected), `Expected Project Carousel object "${expected}" in world model`);
    }

    for (const forbiddenId of ['puddle', 'sprout', 'books', 'chimes', 'pinwheel', 'telescope', 'picnic', 'kofi', 'kofi_stone']) {
      assert.ok(!ids.has(forbiddenId), `Forbidden legacy/kofi object "${forbiddenId}" leaked into Project Carousel world model`);
    }

    const gardenObj = perceived.find((o) => o.id === 'garden');
    assert.ok(gardenObj && !/planted by|@/i.test(gardenObj.liveState));

    // White void has zero objects
    carouselStore.setEra('white_void');
    assert.equal(wm.getPerceivedObjects().length, 0);
    carouselStore.setEra('ep12_winter');
  });
});
