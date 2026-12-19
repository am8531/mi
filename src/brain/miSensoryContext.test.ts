import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildSensoryWorldPacket,
  miSensoryContext,
  resolveDominantMoeFacet,
  resolveSkyPhaseLabel,
  summarizeDrivesReadable,
} from './miSensoryContext';

test('buildSensoryWorldPacket stays strictly within ~180-280 token NPU budget', () => {
  const now = 1_700_000_000_000;
  const pkt = buildSensoryWorldPacket({
    nowMs: now,
    skyPhase: 'Sunset',
    miActivity: 'sketching clouds at the easel',
    nearbyPropsWithin5m: ['wooden easel (1.2m)', 'wind chimes (3.4m)'],
    avatar: {
      present: true,
      distanceM: 2.3,
      posture: 'standing',
      recentGesture: 'wave',
    },
    recalledMemories: [
      'Friend loves drawing starry constellations in the paper meadow after golden hour',
      'We built a tiny paper boat together by the puddle and listened to the wind chimes',
      'Mi promised to keep a warm sketch in the meadow mailbox whenever it rains softly',
      'Extra fourth memory that should also stay compact inside the token ceiling',
    ],
    slot2Impressions: ['wooden easel with pastel cloud sketch'],
    recentSensoryEvents: [
      { id: 1, kind: 'touch_caress', description: 'user gently caressed Mi', ts: now - 8_000 },
      { id: 2, kind: 'avatar_gesture', description: 'user waved hello from 2m away', ts: now - 22_000 },
      { id: 3, kind: 'touch_poke', description: 'stale poke from 90s ago', ts: now - 90_000 },
    ],
    drives: {
      loneliness: 0.25,
      warmth: 0.82,
      curiosity: 0.74,
      playfulness: 0.52,
      energy: 0.65,
      trust: 0.85,
      grudge: 0.05,
    },
    moeTraits: {
      quirky: 0.18,
      shy: 0.12,
      playful: 0.44,
      mischievous: 0.14,
      dreamy: 0.07,
      lonely: 0.05,
    },
  });

  assert.ok(pkt.approxTokens <= 280, `expected <= 280 tokens, got ${pkt.approxTokens}`);
  assert.ok(pkt.text.length <= 1040, `expected <= 1040 chars, got ${pkt.text.length}`);
  assert.match(pkt.text, /Sunset/i);
  assert.match(pkt.text, /wooden easel/);
  assert.doesNotMatch(pkt.text, /stale poke from 90s ago/);
  assert.match(pkt.text, /user gently caressed Mi/);
  assert.equal(pkt.dominantFacet, 'playful_artistic');
  assert.equal(pkt.recentEvents.length, 2);
});

test('miSensoryContext ring buffer filters out events older than 60 seconds', () => {
  miSensoryContext.clearForTests();
  const base = 2_000_000;
  miSensoryContext.recordSensoryEvent('touch_poke', 'old poke', base);
  miSensoryContext.recordSensoryEvent('chimes', 'fresh chime melody', base + 50_000);

  const recent = miSensoryContext.getRecentSensoryEvents(base + 65_000);
  assert.equal(recent.length, 1);
  assert.equal(recent[0].description, 'fresh chime melody');
  miSensoryContext.clearForTests();
});

test('helper mappers produce readable drives, dominant MoE facets, and sky phase labels', () => {
  const drivesLine = summarizeDrivesReadable(
    {
      loneliness: 0.72,
      warmth: 0.81,
      curiosity: 0.66,
      playfulness: 0.3,
      energy: 0.22,
      trust: 0.7,
      grudge: 0.55,
    },
    0.55,
  );
  assert.ok(drivesLine.length > 10);
  assert.match(drivesLine, /warm|affectionate|cozy/i);
  assert.match(drivesLine, /grudge|grumpy|pouty/i);

  assert.equal(resolveDominantMoeFacet({ shy: 0.8, mischievous: 0.3 }, { grudge: 0.45 }, 0.45), 'shy_tsundere');
  assert.equal(resolveDominantMoeFacet({ dreamy: 0.75, lonely: 0.45 }), 'dreamy_reflective');
  assert.equal(resolveDominantMoeFacet({ playful: 0.1, shy: 0.1, dreamy: 0.1 }, { warmth: 0.85, trust: 0.8 }), 'cozy_gentle');
  assert.equal(resolveSkyPhaseLabel('twilight', 'drizzle'), 'Rain');
  assert.equal(resolveSkyPhaseLabel('golden', 'breeze'), 'Sunset');
});
