import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  mergeCoreAndEpisodicRecall,
  rankSemanticMemories,
  runDreamConsolidation,
  type SemanticMemoryRecord,
} from './miSemanticMemory';

describe('miSemanticMemory hybrid concept-cluster & TF-IDF recall', () => {
  const now = 1_700_000_000_000;
  const sampleRecords: SemanticMemoryRecord[] = [
    {
      id: 'm_hug',
      text: 'we shared a long warm embrace near the wooden bench when it got chilly',
      tier: 'core',
      salience: 0.9,
      createdAt: now - 3 * 3_600_000,
      emotionTag: 'warm',
    },
    {
      id: 'm_draw',
      text: 'you sketched a tiny sleeping cat with chalk on the easel canvas',
      tier: 'episodic',
      salience: 0.72,
      createdAt: now - 1 * 3_600_000,
      emotionTag: 'curious',
    },
    {
      id: 'm_sky',
      text: 'fireflies floated under the twilight stars while soft drizzle tapped the lantern',
      tier: 'episodic',
      salience: 0.65,
      createdAt: now - 8 * 3_600_000,
      emotionTag: 'wistful',
    },
    {
      id: 'm_ball',
      text: 'we kicked the bouncy ball back and forth across the meadow grass',
      tier: 'episodic',
      salience: 0.58,
      createdAt: now - 2 * 3_600_000,
      emotionTag: 'playful',
    },
    {
      id: 'm_poke',
      text: 'you apologized sincerely after poking my cheek too many times',
      tier: 'episodic',
      salience: 0.75,
      createdAt: now - 5 * 3_600_000,
      emotionTag: 'sorry',
    },
  ];

  it('recalls paraphrased affection memories via semantic concept clusters without exact word match', () => {
    // Query uses "cuddle / cozy / comfort" while memory uses "warm / embrace"
    const hits = rankSemanticMemories('can we cuddle for some cozy comfort', sampleRecords, {
      topK: 3,
      nowMs: now,
    });
    assert.ok(hits.length >= 1, 'should find semantically related affection memory');
    assert.equal(hits[0].record.id, 'm_hug');
    assert.ok(hits[0].matchedClusters.includes('affection'));
    assert.ok(hits[0].semanticSimilarity > 0.35);
  });

  it('recalls paraphrased art and sky queries into their exact matching memories', () => {
    const artHits = rankSemanticMemories('what doodle or ink illustration did we paint?', sampleRecords, {
      topK: 2,
      nowMs: now,
    });
    assert.equal(artHits[0].record.id, 'm_draw');
    assert.ok(artHits[0].matchedClusters.includes('art'));

    const skyHits = rankSemanticMemories('the moon and rain at night looked pretty', sampleRecords, {
      topK: 2,
      nowMs: now,
    });
    assert.equal(skyHits[0].record.id, 'm_sky');
    assert.ok(skyHits[0].matchedClusters.includes('sky'));
  });

  it('strictly obeys 0.55*semantic + 0.25*salience + 0.20*recency ranking formula', () => {
    const hits = rankSemanticMemories('warm embrace bench', sampleRecords, {
      topK: 2,
      nowMs: now,
    });
    assert.ok(hits.length > 0);
    const top = hits[0];
    const expected =
      0.55 * top.semanticSimilarity + 0.25 * top.emotionalSalience + 0.2 * top.recencyDecay;
    assert.ok(
      Math.abs(top.score - expected) < 0.001,
      `expected weighted score ${expected.toFixed(4)}, got ${top.score.toFixed(4)}`,
    );
  });

  it('merges Core + Episodic memories and produces Dream Consolidation mailbox letters', () => {
    const merged = mergeCoreAndEpisodicRecall('cozy warm sketch in the meadow', sampleRecords, {
      limit: 3,
      nowMs: now,
    });
    assert.ok(merged.hits.length >= 2);
    assert.ok(merged.hits.some((h) => h.record.tier === 'core'));
    assert.ok(merged.formattedHeader && merged.formattedHeader.length > 10);

    const dream = runDreamConsolidation(sampleRecords, now);
    assert.ok(dream.coreInsights.length >= 2);
    assert.ok(dream.mailboxLetter.startsWith('dear you,'));
    assert.ok(dream.mailboxLetter.endsWith('— mi'));
  });
});
