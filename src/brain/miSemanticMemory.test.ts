import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  isStaticSeedLoreMemory,
  mergeCoreAndEpisodicRecall,
  rankSemanticMemories,
  resetSemanticMemoryCooldownForTests,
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
    resetSemanticMemoryCooldownForTests();
    const merged = mergeCoreAndEpisodicRecall('warm embrace bench sketch easel canvas', sampleRecords, {
      limit: 3,
      nowMs: now,
      ignoreCooldown: true,
    });
    assert.ok(merged.hits.length >= 2);
    assert.ok(merged.hits.some((h) => h.record.tier === 'core'));
    assert.ok(merged.formattedHeader && merged.formattedHeader.length > 10);

    const dream = runDreamConsolidation(sampleRecords, now);
    assert.ok(dream.coreInsights.length >= 2);
    assert.ok(dream.mailboxLetter.startsWith('dear you,'));
    assert.ok(dream.mailboxLetter.endsWith('— mi'));
  });

  it('skips starter seed lore memories, drops off-topic casual chat, and enforces 5-turn per-memory cooldown', () => {
    resetSemanticMemoryCooldownForTests();
    assert.equal(
      isStaticSeedLoreMemory('she lives in a quiet white paper world with an easel and a ball'),
      true,
    );
    assert.equal(
      isStaticSeedLoreMemory('sunlight filtering through the pale sky feels calm'),
      true,
    );
    assert.equal(isStaticSeedLoreMemory('anything else', 'seed_carousel'), true);
    assert.equal(isStaticSeedLoreMemory('you sketched a tiny sleeping cat on the easel'), false);

    const onlyStarterLore: SemanticMemoryRecord[] = [
      {
        id: 'mem_init_1',
        text: 'she lives in a quiet white paper world with an easel, a bench, and a ball.',
        tier: 'core',
        salience: 0.9,
        createdAt: now,
      },
      {
        id: 'seed_sunlight',
        text: 'sunlight filtering through the soft paper meadow makes the afternoon glow',
        tier: 'core',
        salience: 0.9,
        createdAt: now,
      },
    ];
    const loreRecords: SemanticMemoryRecord[] = [
      ...onlyStarterLore,
      {
        id: 'user_cat_sketch',
        text: 'you sketched a tiny sleeping cat with chalk on the easel canvas',
        tier: 'episodic',
        salience: 0.78,
        createdAt: now - 1000,
      },
    ];

    // Starter lore entries are excluded by default even on exact direct query
    const loreOnlyQuery = mergeCoreAndEpisodicRecall(
      'quiet white paper world sunlight filtering through',
      onlyStarterLore,
      { nowMs: now, ignoreCooldown: true },
    );
    assert.equal(loreOnlyQuery.hits.length, 0);
    assert.equal(loreOnlyQuery.formattedHeader, null);

    const mixedLoreQuery = mergeCoreAndEpisodicRecall(
      'quiet white paper world sunlight filtering through',
      loreRecords,
      { nowMs: now, ignoreCooldown: true },
    );
    assert.equal(
      mixedLoreQuery.hits.some((h) => h.record.id === 'mem_init_1' || h.record.id === 'seed_sunlight'),
      false,
    );

    // Unrelated casual message returns empty instead of forcing off-topic memory
    const casual = mergeCoreAndEpisodicRecall('hey how are you doing today?', loreRecords, {
      nowMs: now,
      ignoreCooldown: true,
    });
    assert.equal(casual.hits.length, 0);
    assert.equal(casual.formattedHeader, null);

    // 5-turn cooldown prevents the same memory from repeating on consecutive turns
    const turn1 = mergeCoreAndEpisodicRecall('sleeping cat sketch on the easel', loreRecords, {
      nowMs: now,
    });
    assert.equal(turn1.hits.length, 1);
    assert.equal(turn1.hits[0].record.id, 'user_cat_sketch');

    for (let i = 0; i < 5; i++) {
      const cooled = mergeCoreAndEpisodicRecall('sleeping cat sketch on the easel', loreRecords, {
        nowMs: now,
      });
      assert.equal(cooled.hits.length, 0, `expected cooldown skip on follow-up call ${i + 1}`);
    }

    // After 5 intermediate calls, the memory becomes eligible again
    const turn7 = mergeCoreAndEpisodicRecall('sleeping cat sketch on the easel', loreRecords, {
      nowMs: now,
    });
    assert.equal(turn7.hits.length, 1);
    assert.equal(turn7.hits[0].record.id, 'user_cat_sketch');

    // ignoreCooldown: true bypasses the active cooldown cleanly
    const bypassed = mergeCoreAndEpisodicRecall('sleeping cat sketch on the easel', loreRecords, {
      nowMs: now,
      ignoreCooldown: true,
    });
    assert.equal(bypassed.hits.length, 1);
    resetSemanticMemoryCooldownForTests();
  });
});
