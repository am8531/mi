import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  BUILTIN_EMBED_DIM,
  BUILTIN_HOPFIELD_CAP,
  BUILTIN_PLASTICITY_CLAMP,
  CORTEX_ACTION_POLICIES,
  CORTEX_DIALOGUE_STRATEGIES,
  CORTEX_RIG_EMOTIONS,
  MiBuiltInCortex,
  encodeBuiltInText128,
  formatCortexParamBadge,
  fuseSlot2IntoBuiltIn128,
} from './miBuiltInCortex';
import {
  composeBuiltInReply,
  formatBuiltInCortexContextForLlm,
  resetBuiltInResponderHistory,
} from './miBuiltInResponder';
import { miConfigRef, sanitizeMiTuneConfig } from '../config/miTuneConfig';

function dot(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

describe('MiBuiltInCortex — Pure Float32Array Neural Cortex', () => {
  it('stays within 35K–55K Float32Array parameters and < 250 KB RAM', () => {
    const cortex = new MiBuiltInCortex({ enablePersistence: false });
    assert.ok(
      cortex.paramCount >= 35_000 && cortex.paramCount <= 55_000,
      `Expected paramCount in [35000, 55000], got ${cortex.paramCount}`,
    );
    assert.ok(cortex.ramKb < 250, `Expected ramKb < 250 KB, got ${cortex.ramKb}`);
    assert.match(formatCortexParamBadge(cortex.paramCount), /^\d+K params$/);
  });

  it('produces L2-normalized 128-dim vectors with semantic separation and Slot 2 fusion', () => {
    const vGreet1 = encodeBuiltInText128('hey mi, good morning!', new Float32Array(BUILTIN_EMBED_DIM));
    const vGreet2 = encodeBuiltInText128('hi mi morning', new Float32Array(BUILTIN_EMBED_DIM));
    const vSad = encodeBuiltInText128('i had a really rough sad lonely day', new Float32Array(BUILTIN_EMBED_DIM));

    const norm = Math.sqrt(dot(vGreet1, vGreet1));
    assert.ok(Math.abs(norm - 1) < 1e-4, `Expected unit L2 norm, got ${norm}`);

    const simSame = dot(vGreet1, vGreet2);
    const simDiff = dot(vGreet1, vSad);
    assert.ok(
      simSame > simDiff + 0.15,
      `Expected greeting similarity (${simSame.toFixed(3)}) > greeting-vs-sad (${simDiff.toFixed(3)})`,
    );

    // Slot 2 768-dim fusion preserves unit normalization
    const fakeSlot2 = new Float32Array(768);
    for (let i = 0; i < 768; i++) fakeSlot2[i] = Math.sin(i * 0.17);
    fuseSlot2IntoBuiltIn128(vGreet1, fakeSlot2, 0.35);
    const fusedNorm = Math.sqrt(dot(vGreet1, vGreet1));
    assert.ok(Math.abs(fusedNorm - 1) < 1e-4, `Expected unit norm after Slot 2 fusion, got ${fusedNorm}`);
  });

  it('maintains 64-dim GRU temporal state inertia and runs forward pass in < 2ms', () => {
    const cortex = new MiBuiltInCortex({ enablePersistence: false });
    const hBefore = Float32Array.from(cortex.getGruState());

    const res = cortex.processEvent({
      text: 'i love watching the paper butterflies near the lantern',
      eventLabel: 'test_turn',
    });
    const hAfter = cortex.getGruState();
    let diff = 0;
    for (let i = 0; i < hAfter.length; i++) diff += Math.abs(hAfter[i] - hBefore[i]);
    assert.ok(diff > 0.05, `Expected GRU state to evolve on event, delta=${diff}`);
    assert.ok(res.output.gruNorm > 0.05, 'GRU hidden norm should be positive');

    // Verify head probability sums & finite outputs
    const moeSum = Object.values(res.output.moeWeights).reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(moeSum - 1) < 1e-3, `MoE weights should sum to 1, got ${moeSum}`);
    assert.equal(res.output.rigScores.length, CORTEX_RIG_EMOTIONS.length);
    assert.equal(res.output.actionScores.length, CORTEX_ACTION_POLICIES.length);
    assert.equal(res.output.strategyScores.length, CORTEX_DIALOGUE_STRATEGIES.length);
    assert.ok(CORTEX_RIG_EMOTIONS.includes(res.output.topRigEmotion));

    // Warm up JIT and benchmark 100 forward passes — must average well under 2ms
    for (let i = 0; i < 8; i++) {
      cortex.stepAmbient({ curiosity: 0.6, energy: 0.7 }, true);
    }
    const t0 = performance.now();
    for (let i = 0; i < 100; i++) {
      cortex.stepAmbient({ curiosity: 0.6, energy: 0.7 }, true);
    }
    const avgMs = (performance.now() - t0) / 100;
    assert.ok(avgMs < 2.0, `Expected sub-2ms forward pass, got ${avgMs.toFixed(3)}ms`);
  });

  it('retrieves Modern Hopfield memories with softmax attention controlled by beta and caps at 256 slots', () => {
    const cortex = new MiBuiltInCortex({ enablePersistence: false });
    cortex.storeHopfieldMemory('we painted a silver crescent moon on the easel', {
      topic: 'silver crescent moon',
      emotionTag: 'awe_struck',
      landmark: 'easel',
      snippet: 'painted a silver crescent moon together on the easel',
      rewardValence: 0.85,
    });

    const query = encodeBuiltInText128('do you remember the silver moon we painted on the easel?', new Float32Array(BUILTIN_EMBED_DIM));
    const lowBeta = cortex.retrieveHopfield(query, 2.0, 4);
    const highBeta = cortex.retrieveHopfield(query, 14.0, 4);

    assert.equal(highBeta[0].meta.topic, 'silver crescent moon');
    assert.ok(
      highBeta[0].attentionWeight > lowBeta[0].attentionWeight,
      `Expected higher beta (${highBeta[0].attentionWeight.toFixed(3)}) to sharpen attention over low beta (${lowBeta[0].attentionWeight.toFixed(3)})`,
    );

    // Capacity cap check (256 max)
    for (let i = 0; i < 270; i++) {
      cortex.storeHopfieldMemory(`unique episodic note number ${i} lantern tree`, {
        topic: `note_${i}`,
        emotionTag: 'curious',
        landmark: 'tree',
        snippet: `unique note ${i}`,
        rewardValence: 0.2,
      });
    }
    assert.equal(cortex.getHopfieldCount(), BUILTIN_HOPFIELD_CAP);
  });

  it('bounds online Hebbian plasticity strictly in [-0.35, +0.35] and resets cleanly without wiping memories', () => {
    const cortex = new MiBuiltInCortex({ enablePersistence: false });
    cortex.storeHopfieldMemory('favorite chamomile tea by the bench', {
      topic: 'chamomile tea',
      emotionTag: 'cozy',
      landmark: 'bench',
      snippet: 'drank warm chamomile tea together',
      rewardValence: 0.8,
    });
    const memCountBefore = cortex.getHopfieldCount();

    miConfigRef.current.brain.builtInPlasticityEnabled = true;
    miConfigRef.current.brain.builtInLearningRate = 1.0;

    cortex.processEvent({ text: 'you are so sweet and gentle mi', eventLabel: 'compliment' });
    for (let i = 0; i < 40; i++) {
      cortex.applyPlasticityReward({
        reward: 1.0,
        traitHint: 'shy',
        strategyHint: 'warm_reciprocate',
        reason: 'repeated caress',
      });
    }

    const { deltaW, deltaB } = cortex.getDeltaWeightsView();
    let maxAbs = 0;
    for (let i = 0; i < deltaW.length; i++) maxAbs = Math.max(maxAbs, Math.abs(deltaW[i]));
    for (let i = 0; i < deltaB.length; i++) maxAbs = Math.max(maxAbs, Math.abs(deltaB[i]));
    assert.ok(maxAbs > 0.01, 'Expected plasticity weights to become non-zero');
    assert.ok(
      maxAbs <= BUILTIN_PLASTICITY_CLAMP + 1e-6,
      `Plasticity weight exceeded clamp ${BUILTIN_PLASTICITY_CLAMP}: ${maxAbs}`,
    );
    assert.equal(cortex.getSnapshot().plasticityUpdates, 40);

    // Reset clears learned weights only, keeping Hopfield memories intact
    cortex.resetLearnedWeights();
    assert.equal(cortex.getSnapshot().plasticityUpdates, 0);
    assert.equal(cortex.getPlasticityWeightNorm(), 0);
    assert.equal(cortex.getHopfieldCount(), memCountBefore);
  });

  it('sanitizes new Built-In Cortex brain tuning parameters cleanly', () => {
    const cfg = sanitizeMiTuneConfig({
      brain: {
        builtInPlasticityEnabled: false,
        builtInLearningRate: 5.0,
        builtInGruMomentum: 0.05,
        builtInHopfieldBeta: 99,
        builtInCortexInfluence: -2,
      },
    });
    assert.equal(cfg.brain.builtInPlasticityEnabled, false);
    assert.equal(cfg.brain.builtInLearningRate, 1.0);
    assert.equal(cfg.brain.builtInGruMomentum, 0.2);
    assert.equal(cfg.brain.builtInHopfieldBeta, 16.0);
    assert.equal(cfg.brain.builtInCortexInfluence, 0.0);
  });
});

describe('miBuiltInResponder — Stateful Zero-LLM Conversational Synthesizer', () => {
  it('handles multi-turn name, observation, feeling, rain, and Hopfield recall naturally', () => {
    resetBuiltInResponderHistory();
    const cortex = new MiBuiltInCortex({ enablePersistence: false });

    const r1 = composeBuiltInReply(
      {
        userText: 'my name is Alex',
        timeOfDay: 'dusk',
        weather: 'breeze',
        focusedObject: 'streetlamp',
      },
      cortex,
    );
    assert.equal(r1.strategy, 'remember_name');
    assert.match(r1.reply.toLowerCase(), /alex/);

    const r2 = composeBuiltInReply(
      {
        userText: "what's my name?",
        userName: 'Alex',
        timeOfDay: 'dusk',
        weather: 'breeze',
        focusedObject: 'streetlamp',
      },
      cortex,
    );
    assert.equal(r2.strategy, 'remember_name');
    assert.match(r2.reply.toLowerCase(), /alex/);

    const r3 = composeBuiltInReply(
      {
        userText: 'what are you looking at?',
        userName: 'Alex',
        timeOfDay: 'dusk',
        weather: 'drizzle',
        focusedObject: 'wooden carousel',
      },
      cortex,
    );
    assert.equal(r3.strategy, 'share_observation');
    assert.match(r3.reply.toLowerCase(), /carousel/);

    const r4 = composeBuiltInReply(
      {
        userText: 'how do you feel?',
        userName: 'Alex',
        timeOfDay: 'dusk',
        weather: 'drizzle',
        sulkyActive: true,
        recentTouch: 'poke',
      },
      cortex,
    );
    assert.equal(r4.strategy, 'answer_feeling');
    assert.equal(r4.rigEmotion, 'pouty');

    const llmCtx = formatBuiltInCortexContextForLlm(r3.cortexOutput, r3.hopfieldHits);
    assert.match(llmCtx, /\[Subconscious cortex:/);
  });
});
