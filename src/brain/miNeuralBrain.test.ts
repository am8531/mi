import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ACTION_COUNT,
  EMBODIED_ACTIONS,
  EXPERT_COUNT,
  EXPR_CHANNEL_NAMES,
  MiNeuralBrain,
  NEURAL_LAYERS,
  OU_CHANNELS,
  OU_OFFSET,
  RIG_CHANNEL_NAMES,
  SENSORY_DIM,
  TOTAL_PARAMS,
} from './miNeuralBrain';

function makeSensoryInput(overrides: Partial<Record<number, number>> = {}): Float32Array {
  const arr = new Float32Array(SENSORY_DIM);
  // Default midday calm state
  arr[46] = Math.sin((13 / 24) * Math.PI * 2);
  arr[47] = Math.cos((13 / 24) * Math.PI * 2);
  arr[48] = 0.95; // ambientLight
  arr[49] = 1; // breeze
  arr[53] = 0.6; // bloom
  arr[62] = 0.75; // energy
  arr[63] = 0.55; // curiosity
  arr[64] = 0.3; // loneliness
  arr[65] = 0.45; // trust
  arr[66] = 0.45; // shyness
  arr[67] = 0.5; // playfulness
  arr[68] = 0.85; // patience
  arr[69] = 0.4; // attachment
  arr[70] = 0.1; // overstimulation
  arr[71] = 0.25; // valence
  arr[72] = 0.48; // arousal
  arr[73] = 0.2; // socialOpenness
  arr[74] = 0.25; // mischief
  for (const [k, v] of Object.entries(overrides)) {
    if (v !== undefined) arr[Number(k)] = v;
  }
  return arr;
}

test('12-expert MoE has ~66k Float32 params, 84 sensory inputs, 30 emotions, 24 continuous channels, and runs < 3ms/tick', () => {
  const brain = new MiNeuralBrain(42);
  assert.equal(SENSORY_DIM, 84);
  assert.equal(EXPERT_COUNT, 12);
  assert.equal(ACTION_COUNT, 24);
  assert.equal(RIG_CHANNEL_NAMES.length, 17);
  assert.equal(EXPR_CHANNEL_NAMES.length, 7);
  assert.ok(TOTAL_PARAMS >= 55_000 && TOTAL_PARAMS <= 95_000, `params=${TOTAL_PARAMS}`);
  assert.equal(brain.weights.length, TOTAL_PARAMS);
  assert.ok(NEURAL_LAYERS.length >= 32, `layers=${NEURAL_LAYERS.length}`);

  const input = makeSensoryInput();
  // Warm up JIT
  for (let i = 0; i < 12; i++) brain.forward(input, false, false);

  const t0 = performance.now();
  const runs = 50;
  for (let i = 0; i < runs; i++) {
    const out = brain.forward(input, false, false);
    assert.equal(out.actionProbs.length, 24);
    assert.equal(out.expertWeights.length, 12);
    assert.equal(out.emotionLogits.length, 30);
    // All 24 continuous channels must be finite (no NaNs)
    for (const k of RIG_CHANNEL_NAMES) {
      assert.ok(Number.isFinite(out.rig[k]), `rig.${k} is finite`);
    }
    for (const k of EXPR_CHANNEL_NAMES) {
      assert.ok(Number.isFinite(out.expr[k]), `expr.${k} is finite`);
    }
  }
  const avgMs = (performance.now() - t0) / runs;
  assert.ok(avgMs < 3.0, `Expected < 3ms per tick, got ${avgMs.toFixed(3)}ms`);
});

test('6-channel Ornstein-Uhlenbeck smooth noise drifts organically and respects amplitude', () => {
  const brain = new MiNeuralBrain(101);
  brain.moeConfig.ouAmplitude = 1.0;
  brain.moeConfig.ouDriftSpeed = 1.2;

  const prev = Float32Array.from(brain.ouNoise);
  let maxStepJump = 0;
  let movedCount = 0;
  for (let step = 0; step < 80; step++) {
    brain.stepOuNoise(0.033);
    for (let k = 0; k < OU_CHANNELS; k++) {
      const v = brain.ouNoise[k];
      assert.ok(Number.isFinite(v) && Math.abs(v) <= 1.85, `OU[${k}]=${v}`);
      const jump = Math.abs(v - prev[k]);
      if (jump > maxStepJump) maxStepJump = jump;
      if (Math.abs(v) > 0.02) movedCount += 1;
      prev[k] = v;
    }
  }
  assert.ok(movedCount > 20, 'OU noise should drift away from zero');
  assert.ok(maxStepJump < 0.75, `OU noise should be smooth, maxJump=${maxStepJump}`);

  // Amplitude 0 pulls OU channels smoothly back toward 0
  brain.moeConfig.ouAmplitude = 0;
  for (let i = 0; i < 60; i++) brain.stepOuNoise(0.1);
  for (let k = 0; k < OU_CHANNELS; k++) {
    assert.ok(Math.abs(brain.ouNoise[k]) < 0.15, `OU[${k}] should decay to ~0`);
  }
});

test('newborn bootstrap teaches baseline instincts and distinct 12-expert MoE routing + rig signatures', () => {
  const brain = new MiNeuralBrain(777);
  brain.runNewbornBootstrap(4400, 12345);
  assert.equal(brain.bootstrapped, true);

  // 1. Dusk dark + lamp off -> prefers interact_lamp
  const duskOut = brain.forward(
    makeSensoryInput({
      46: Math.sin((20 / 24) * Math.PI * 2),
      47: Math.cos((20 / 24) * Math.PI * 2),
      48: 0.18,
      52: 0,
    }),
    false,
    false,
  );
  const lampIdx = EMBODIED_ACTIONS.indexOf('interact_lamp');
  assert.ok(duskOut.actionProbs[lampIdx] > 0.18, `dusk lamp=${duskOut.actionProbs[lampIdx]}`);

  // 2. Drizzle + no beret -> prefers toggle_beret
  const drizzleOut = brain.forward(makeSensoryInput({ 49: 0, 51: 1, 54: 0 }), false, false);
  const beretIdx = EMBODIED_ACTIONS.indexOf('toggle_beret');
  assert.ok(drizzleOut.actionProbs[beretIdx] > 0.18, `drizzle beret=${drizzleOut.actionProbs[beretIdx]}`);

  // 3. Gentle head pat -> prefers emote_affection
  const patOut = brain.forward(makeSensoryInput({ 37: 0.95 }), false, false);
  const affectionIdx = EMBODIED_ACTIONS.indexOf('emote_affection');
  assert.ok(patOut.actionProbs[affectionIdx] > 0.18, `pat affection=${patOut.actionProbs[affectionIdx]}`);

  // 4. Rapid poke -> prefers emote_pout
  const pokeOut = brain.forward(makeSensoryInput({ 43: 0.95, 68: 0.2 }), false, false);
  const poutIdx = EMBODIED_ACTIONS.indexOf('emote_pout');
  assert.ok(pokeOut.actionProbs[poutIdx] > 0.18, `poke pout=${pokeOut.actionProbs[poutIdx]}`);

  // 5. User drawing -> prefers watch_user_drawing
  const drawOut = brain.forward(makeSensoryInput({ 58: 1.0, 63: 0.85 }), false, false);
  const watchIdx = EMBODIED_ACTIONS.indexOf('watch_user_drawing');
  assert.ok(drawOut.actionProbs[watchIdx] > 0.2, `draw watch=${drawOut.actionProbs[watchIdx]}`);

  // 6. Distinct Solo expert rig & expression signatures!
  const neutralInput = makeSensoryInput();
  brain.moeConfig.soloExpert = 0; // E0 Playful
  const playfulOut = brain.forward(neutralInput, false, false);
  assert.ok(playfulOut.expertWeights[0] > 0.99);

  brain.moeConfig.soloExpert = 1; // E1 Shy
  const shyOut = brain.forward(neutralInput, false, false);
  assert.ok(shyOut.expertWeights[1] > 0.99);

  brain.moeConfig.soloExpert = 4; // E4 Dreamy
  const dreamyOut = brain.forward(neutralInput, false, false);
  assert.ok(dreamyOut.expertWeights[4] > 0.99);

  // Shy should have noticeably more blush & gazeAvoidance than Playful; Dreamy should have higher eyelidDroop
  assert.ok(
    shyOut.expr.blushIntensity > playfulOut.expr.blushIntensity + 0.1,
    `Shy blush (${shyOut.expr.blushIntensity}) should exceed Playful (${playfulOut.expr.blushIntensity})`,
  );
  assert.ok(
    shyOut.rig.gazeAvoidance > playfulOut.rig.gazeAvoidance + 0.1,
    `Shy gazeAvoidance (${shyOut.rig.gazeAvoidance}) should exceed Playful (${playfulOut.rig.gazeAvoidance})`,
  );
  assert.ok(
    dreamyOut.expr.eyelidDroop > playfulOut.expr.eyelidDroop + 0.15,
    `Dreamy droop (${dreamyOut.expr.eyelidDroop}) should exceed Playful (${playfulOut.expr.eyelidDroop})`,
  );

  // Restore auto-gating and confirm Shy sensory input routes strongly to E1 (Shy)
  brain.moeConfig.soloExpert = null;
  const shyCtxOut = brain.forward(
    makeSensoryInput({ 30: 0.9, 66: 0.92, 65: 0.2, 73: -0.7 }),
    false,
    false,
  );
  assert.ok(
    shyCtxOut.expertWeights[1] > shyCtxOut.expertWeights[0],
    `Auto-gate should favor E1 Shy (${shyCtxOut.expertWeights[1]}) over E0 Playful (${shyCtxOut.expertWeights[0]})`,
  );
});

test('Named Synapse editor directly alters continuous rig/expression outputs and resets cleanly', () => {
  const brain = new MiNeuralBrain(2026);
  brain.runNewbornBootstrap(900, 4444);

  const input = makeSensoryInput({ 66: 0.95, [OU_OFFSET]: 0.8 });
  const baseWeight = brain.getNamedSynapseWeight(66, 'rig:headTiltRollZ');
  const baseOut = brain.forward(input, false, false);

  brain.setNamedSynapseWeight(66, 'rig:headTiltRollZ', 4.5, true);
  assert.ok(Math.abs(brain.getNamedSynapseWeight(66, 'rig:headTiltRollZ') - 4.5) < 1e-4);
  const boostedOut = brain.forward(input, false, false);

  brain.setNamedSynapseWeight(66, 'rig:headTiltRollZ', -4.5, true);
  const invertedOut = brain.forward(input, false, false);

  assert.ok(
    boostedOut.rig.headTiltRollZ > invertedOut.rig.headTiltRollZ + 0.2,
    `headTiltRollZ should swing sharply (${boostedOut.rig.headTiltRollZ} vs ${invertedOut.rig.headTiltRollZ})`,
  );

  brain.resetNamedSynapseWeight(66, 'rig:headTiltRollZ');
  assert.ok(Math.abs(brain.getNamedSynapseWeight(66, 'rig:headTiltRollZ') - baseWeight) < 1e-4);
  const restoredOut = brain.forward(input, false, false);
  assert.ok(Math.abs(restoredOut.rig.headTiltRollZ - baseOut.rig.headTiltRollZ) < 1e-3);
});

test('Weights Lab tensor editor: stats, cell edit, noise, scale, prune, 5-step undo & layer freeze protection', () => {
  const brain = new MiNeuralBrain(555);
  brain.runNewbornBootstrap(800, 5555);

  const origVal = brain.getLayerWeight('direct_rig', 2, 66);
  brain.setLayerWeight('direct_rig', 2, 66, 2.345, true);
  assert.ok(Math.abs(brain.getLayerWeight('direct_rig', 2, 66) - 2.345) < 1e-4);
  assert.equal(brain.getUndoDepth(), 1);

  // Undo restores exact original weight
  assert.equal(brain.undoLastWeightEdit(), true);
  assert.ok(Math.abs(brain.getLayerWeight('direct_rig', 2, 66) - origVal) < 1e-4);

  // Scale, noise & prune update stats & push undo stack (capped at 5)
  const beforeStats = brain.getLayerStats('expert_0_w2');
  assert.ok(beforeStats && beforeStats.count === 24 * 32);

  brain.scaleLayerWeights('expert_0_w2', 1.25);
  const scaledStats = brain.getLayerStats('expert_0_w2')!;
  assert.ok(scaledStats.std > beforeStats.std * 1.15);

  brain.injectLayerNoise('expert_0_w2', 0.2);
  brain.pruneSmallLayerWeights('expert_0_w2', 0.5);
  const prunedStats = brain.getLayerStats('expert_0_w2')!;
  assert.ok(prunedStats.activePct <= 55, `Pruned 50% activePct=${prunedStats.activePct}`);

  // Push >5 edits and verify undo cap is 5
  brain.scaleLayerWeights('expert_0_w2', 0.5);
  brain.scaleLayerWeights('expert_0_w2', -1);
  brain.scaleLayerWeights('expert_0_w2', 1.25);
  assert.equal(brain.getUndoDepth(), 5);

  // Layer Freeze Lock protects policy_head & direct_policy from online RL updates!
  brain.toggleLayerFrozen('policy_head');
  brain.toggleLayerFrozen('direct_policy');
  const policyBefore = Float32Array.from(brain.getLayerSlice('policy_head')!);
  const directBefore = Float32Array.from(brain.getLayerSlice('direct_policy')!);

  const inp = makeSensoryInput({ 63: 0.85 });
  const treeIdx = EMBODIED_ACTIONS.indexOf('interact_tree');
  for (let i = 0; i < 4; i++) {
    const out = brain.forward(inp, true, false);
    brain.recordEligibilityTrace(treeIdx, out.actionProbs, out.value);
    brain.applyReward(1.0, 'interact_tree');
  }

  const policyAfter = brain.getLayerSlice('policy_head')!;
  const directAfter = brain.getLayerSlice('direct_policy')!;
  for (let i = 0; i < policyBefore.length; i++) {
    assert.equal(policyAfter[i], policyBefore[i], 'Frozen policy_head must not mutate under RL');
  }
  for (let i = 0; i < directBefore.length; i++) {
    assert.equal(directAfter[i], directBefore[i], 'Frozen direct_policy must not mutate under RL');
  }
});

test('online Actor-Critic RL updates policy & trust and v3 serialize/deserialize preserves MoE config & frozen layers', () => {
  const brain = new MiNeuralBrain(9001);
  brain.runNewbornBootstrap(1000, 3333);

  const input = makeSensoryInput({ 63: 0.8 });
  const before = brain.forward(input, true, false);
  const treeIdx = EMBODIED_ACTIONS.indexOf('interact_tree');
  const probBefore = before.actionProbs[treeIdx];
  const trustBefore = brain.drives.trust;

  for (let i = 0; i < 6; i++) {
    const out = brain.forward(input, true, false);
    brain.recordEligibilityTrace(treeIdx, out.actionProbs, out.value);
    brain.applyReward(1.0, 'interact_tree');
  }

  const after = brain.forward(input, false, false);
  assert.ok(
    after.actionProbs[treeIdx] > probBefore,
    `Expected interact_tree prob to rise (${probBefore} -> ${after.actionProbs[treeIdx]})`,
  );
  assert.ok(brain.drives.trust > trustBefore);
  assert.equal(brain.totalLearningUpdates, 6);

  // Customize MoE config & freeze a layer before serializing v4 snapshot
  brain.moeConfig.ouAmplitude = 1.35;
  brain.moeConfig.bodyExpressionScale = 1.4;
  brain.toggleLayerFrozen('expert_11_w2');

  const snapshot = brain.serializeMind();
  assert.equal(snapshot.version, 4);

  const restored = new MiNeuralBrain(1);
  assert.equal(restored.deserializeMind(snapshot), true);
  assert.equal(restored.totalLearningUpdates, 6);
  assert.ok(Math.abs(restored.drives.trust - brain.drives.trust) < 1e-6);
  assert.ok(Math.abs(restored.weights[100] - brain.weights[100]) < 1e-6);
  assert.ok(Math.abs(restored.moeConfig.ouAmplitude - 1.35) < 1e-6);
  assert.ok(Math.abs(restored.moeConfig.bodyExpressionScale - 1.4) < 1e-6);
  assert.equal(restored.frozenLayers.has('expert_11_w2'), true);
});
