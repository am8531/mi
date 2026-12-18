import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  MiBrainWorkerKernel,
  handleBrainWorkerRequest,
} from './miBrainWorkerKernel';
import { MiBrainWorkerBridge } from './miBrainWorker';

describe('miBrainWorker off-thread kernel & graceful fallback bridge', () => {
  it('ticks 64-dim GRU and 7 homeostatic drives smoothly with sensory pulses', () => {
    const kernel = new MiBrainWorkerKernel('off_thread_active');
    const startSnap = kernel.getSnapshot();
    assert.equal(startSnap.statusLabel, 'Off-Thread Active');
    assert.ok(startSnap.gruNorm >= 0);

    // Alone for 10 seconds -> loneliness drifts up gently
    let snap = startSnap;
    for (let i = 0; i < 20; i++) {
      snap = kernel.stepHomeostasis(0.5, { userPresent: false, isNight: false });
    }
    assert.ok(
      snap.drives.loneliness > startSnap.drives.loneliness,
      'loneliness should drift upward when user is absent',
    );
    assert.equal(snap.tickCount, 20);

    // User arrives close -> loneliness melts and warmth rises
    const lonelyBefore = snap.drives.loneliness;
    const warmBefore = snap.drives.warmth;
    for (let i = 0; i < 20; i++) {
      snap = kernel.stepHomeostasis(0.5, { userPresent: true, avatarDistanceM: 2.0 });
    }
    assert.ok(snap.drives.loneliness < lonelyBefore);
    assert.ok(snap.drives.warmth > warmBefore);
  });

  it('handles typed RPC messages for plasticity, semantic recall, and dream consolidation', () => {
    const kernel = new MiBrainWorkerKernel('off_thread_active');
    handleBrainWorkerRequest(kernel, {
      id: 1,
      type: 'sync_memories',
      records: [
        {
          id: 'r1',
          text: 'warm hug by the blossom tree under starlight',
          tier: 'core',
          salience: 0.9,
          createdAt: Date.now() - 1000,
        },
      ],
    });

    const queryRes = handleBrainWorkerRequest(kernel, {
      id: 2,
      type: 'process_event',
      text: 'i want a cozy cuddle right now',
      valenceHint: 0.7,
    });
    assert.equal(queryRes.type, 'query_result');
    assert.ok(queryRes.hits.length >= 1);
    assert.equal(queryRes.hits[0].record.id, 'r1');

    const plastRes = handleBrainWorkerRequest(kernel, {
      id: 3,
      type: 'apply_plasticity',
      reward: 0.8,
      reason: 'warm_hug',
    });
    assert.equal(plastRes.snapshot.plasticityUpdates, 1);
    assert.ok(Math.abs(plastRes.snapshot.plasticityBias) <= 0.35);

    const dreamRes = handleBrainWorkerRequest(kernel, {
      id: 4,
      type: 'consolidate_dreams',
    });
    assert.equal(dreamRes.type, 'dream_result');
    assert.ok(dreamRes.result.mailboxLetter.includes('dear you,'));
  });

  it('transparently falls back to main thread when Web Worker API is unavailable', async () => {
    const bridge = new MiBrainWorkerBridge({ allowRealWorker: false });
    bridge.start();
    const snap = bridge.getSnapshot();
    assert.equal(snap.mode, 'main_thread_fallback');
    assert.equal(snap.statusLabel, 'Main-Thread Fallback');

    bridge.syncMemories([
      {
        id: 'fb1',
        text: 'sketched a bright star on the meadow grass together',
        tier: 'episodic',
        salience: 0.7,
        createdAt: Date.now(),
      },
    ]);
    const res = await bridge.queryMemoriesAsync('doodle drawing on the floor');
    assert.ok(res.hits.length >= 1);
    assert.equal(res.hits[0].record.id, 'fb1');
    bridge.stop();
  });
});
