import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildSensoryWorldPacket,
  describeMiActivityPlainEnglish,
  miSensoryContext,
  resolveDominantMoeFacet,
  resolveSkyPhaseLabel,
  summarizeDrivesReadable,
} from './miSensoryContext';

test('buildSensoryWorldPacket emits compact plain-English [LIVE SCENE] with zero raw variable names, single closest prop, and thresholded memories', () => {
  const now = 1_700_000_000_000;
  const pkt = buildSensoryWorldPacket({
    nowMs: now,
    skyPhase: 'bright daylight',
    includeSky: true,
    miActivity: 'roaming',
    nearbyPropsWithin5m: ['wooden easel', 'flower garden patch', 'wind chimes'],
    avatar: {
      present: true,
      distanceM: 2.3,
      posture: 'standing',
      recentGesture: 'waved',
    },
    recalledMemories: [],
    scoredMemories: [
      { text: 'Friend loves drawing constellations together', score: 0.78 },
      { text: 'We listened to the wind chimes after rain', score: 0.56 },
      { text: 'Noisy unrelated low-score memory that must be filtered out', score: 0.18 },
    ],
    recentSensoryEvents: [
      { id: 1, kind: 'touch_caress', description: 'user gently stroked Mi', ts: now - 8_000 },
      { id: 2, kind: 'avatar_gesture', description: 'user waved hello from 2m away', ts: now - 22_000 },
      { id: 3, kind: 'touch_poke', description: 'stale poke from 90s ago', ts: now - 90_000 },
    ],
    drives: {
      loneliness: 0.25,
      warmth: 0.72,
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

  assert.ok(pkt.approxTokens <= 240, `expected <= 240 tokens, got ${pkt.approxTokens}`);
  assert.ok(pkt.text.length <= 920, `expected <= 920 chars, got ${pkt.text.length}`);
  assert.match(pkt.text, /^\[LIVE SCENE\]/);
  assert.match(pkt.text, /Sky: bright daylight/);
  assert.match(pkt.text, /You are currently: standing in the meadow/);
  assert.doesNotMatch(describeMiActivityPlainEnglish('idle'), /drawing/i);
  assert.doesNotMatch(describeMiActivityPlainEnglish('walking'), /drawing/i);
  assert.doesNotMatch(describeMiActivityPlainEnglish('walking_to_easel'), /drawing/i);
  assert.match(pkt.text, /2\.3m away/);
  // Capped to at most 1 closest prop (never floods with flower garden patch / wind chimes)
  assert.match(pkt.text, /near wooden easel/);
  assert.doesNotMatch(pkt.text, /flower garden patch/);
  assert.doesNotMatch(pkt.text, /stale poke from 90s ago/);
  assert.match(pkt.text, /user gently stroked Mi/);
  assert.match(pkt.text, /Friend loves drawing constellations/);
  assert.doesNotMatch(pkt.text, /Noisy unrelated low-score memory/);
  // Baseline mood does NOT emit 'fond of the user'
  assert.doesNotMatch(pkt.driveSummary, /fond of the user/i);
  // Must NOT leak raw internal variable names
  assert.doesNotMatch(pkt.text, /\b(warmth|curiosity|loneliness|playfulness|grudge|drive|facet)\b/i);
  assert.equal(pkt.dominantFacet, 'playful_artistic');
  assert.equal(pkt.recentEvents.length, 2);
  assert.equal(pkt.recalledMemories.length, 2);

  // Includes live last-action status cleanly when present
  const walkingPkt = buildSensoryWorldPacket({
    nowMs: now,
    skyPhase: 'bright daylight',
    miActivity: 'walking_to_easel',
    lastActionSummary: 'walking to drawing at the easel',
    nearbyPropsWithin5m: ['wooden easel'],
    avatar: { present: true, distanceM: 3.1, posture: 'standing', recentGesture: null },
    recalledMemories: [],
    recentSensoryEvents: [],
    drives: { energy: 0.7, warmth: 0.7 },
  });
  assert.match(walkingPkt.text, /You are currently: walking to the easel/);
  assert.match(walkingPkt.text, /Last action: walking to drawing at the easel/);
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

test('helper mappers produce natural mood words, dominant MoE facets, and accurate live sky descriptions', () => {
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
  assert.ok(drivesLine.length > 8);
  assert.match(drivesLine, /sleepy/i);
  assert.match(drivesLine, /pouty|grumpy/i);
  assert.doesNotMatch(drivesLine, /\b(warmth|curiosity|loneliness|playfulness|energy|trust|grudge)\b/i);

  // Neutral baseline warmth (< 0.85) stays calm/relaxed; warmth >= 0.85 becomes 'warm and close'
  const baselineMood = summarizeDrivesReadable({ energy: 0.6, warmth: 0.75, trust: 0.8 });
  assert.doesNotMatch(baselineMood, /fond of the user|warm and close/i);
  assert.match(baselineMood, /calm/i);
  const highWarmthMood = summarizeDrivesReadable({ energy: 0.6, warmth: 0.88, trust: 0.8 });
  assert.match(highWarmthMood, /warm and close/i);

  assert.equal(resolveDominantMoeFacet({ shy: 0.8, mischievous: 0.3 }, { grudge: 0.45 }, 0.45), 'shy_tsundere');
  assert.equal(resolveDominantMoeFacet({ dreamy: 0.75, lonely: 0.45 }), 'dreamy_reflective');
  assert.equal(resolveDominantMoeFacet({ playful: 0.1, shy: 0.1, dreamy: 0.1 }, { warmth: 0.85, trust: 0.8 }), 'cozy_gentle');

  // Active paper_daylight scene preset NEVER reports "golden sunset" even if real-world clock is 18:24!
  assert.equal(resolveSkyPhaseLabel('golden', 'breeze', 'paper_daylight', 13.5, 'manual'), 'bright daylight');
  assert.equal(resolveSkyPhaseLabel('golden', 'breeze', 'paper_daylight', 18.4, 'realtime'), 'bright daylight');
  assert.equal(resolveSkyPhaseLabel('golden', 'breeze', 'paper_daylight'), 'bright daylight');
  assert.equal(resolveSkyPhaseLabel('golden', 'breeze', 'overcast', 18.4, 'realtime'), 'overcast daylight');
  // Only when NO explicit scene sky preset overrides it AND clockMode === 'realtime' does circadianHour apply
  assert.equal(resolveSkyPhaseLabel('golden', 'breeze', 'auto', 18.4, 'realtime'), 'golden sunset');
  assert.equal(resolveSkyPhaseLabel('twilight', 'drizzle', 'night'), 'starry night, light rain');
});
