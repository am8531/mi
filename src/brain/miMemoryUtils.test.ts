import test from 'node:test';
import assert from 'node:assert/strict';
import type { MemoryItem } from '../types';
import {
  clipAtWordBoundary,
  MEMORY_DEDUP_THRESHOLD,
  computeCosineSimilarity,
  computeMemorySimilarity,
  deduplicateMemoryList,
  formatTopMemoriesForHeader,
  isLegacyMeadowMemoryText,
  selectTopRelevantMemories,
  upsertDeduplicatedMemory,
} from './miMemoryUtils';

test('computeMemorySimilarity catches hyphenated & near-duplicate heart-face entries above 0.85', () => {
  const sim1 = computeMemorySimilarity('heart-face', 'heart face');
  assert.equal(sim1, 1);

  const sim2 = computeMemorySimilarity('user drew a heart-face', 'drew a heart face on easel');
  assert.ok(sim2 >= MEMORY_DEDUP_THRESHOLD, `expected >= 0.85, got ${sim2}`);

  const simDifferent = computeMemorySimilarity('user likes rain and tea', 'carousel music box');
  assert.ok(simDifferent < 0.4, `unrelated memories should be low similarity, got ${simDifferent}`);

  const cos = computeCosineSimilarity(new Float32Array([1, 0, 0]), new Float32Array([0.95, 0.31, 0]));
  assert.ok(cos > 0.94);
});

test('upsertDeduplicatedMemory reinforces existing memory instead of inserting duplicates', () => {
  let list: MemoryItem[] = [];
  const r1 = upsertDeduplicatedMemory(list, { text: 'user drew a heart-face', kind: 'fact' }, 1000);
  list = r1.items;
  assert.equal(list.length, 1);
  assert.equal(r1.merged, false);
  assert.equal(list[0].strength, 1);

  const r2 = upsertDeduplicatedMemory(list, { text: 'heart face', kind: 'fact' }, 2000);
  list = r2.items;
  assert.equal(r2.merged, true);
  assert.equal(list.length, 1);
  assert.equal(list[0].strength, 2);
  assert.equal(list[0].createdAt, 2000);

  // Distinct memory inserts cleanly
  const r3 = upsertDeduplicatedMemory(list, { text: 'never draw outside the 3x3 grid', kind: 'rule' }, 3000);
  list = r3.items;
  assert.equal(r3.merged, false);
  assert.equal(list.length, 2);
});

test('deduplicateMemoryList collapses legacy duplicate saves and sums strength', () => {
  const dirty: MemoryItem[] = [
    { id: '1', text: 'user drew a heart-face', kind: 'fact', createdAt: 1000 },
    { id: '2', text: 'user drew a heart face', kind: 'fact', createdAt: 2000 },
    { id: '3', text: 'heart-face', kind: 'fact', createdAt: 3000 },
    { id: '4', text: 'likes warm chamomile tea', kind: 'fact', createdAt: 1500 },
  ];
  const cleaned = deduplicateMemoryList(dirty);
  assert.equal(cleaned.length, 2);
  const heartMem = cleaned.find((m) => m.text.includes('heart'));
  assert.ok(heartMem);
  assert.equal(heartMem.strength, 3);
  assert.equal(heartMem.createdAt, 3000);
});

test('selectTopRelevantMemories and formatTopMemoriesForHeader cap strictly at top 3 relevant items', () => {
  const now = 10_000_000;
  const items: MemoryItem[] = [
    { id: '1', text: 'likes rain and puddle boats', kind: 'fact', createdAt: now - 1000 },
    { id: '2', text: 'favorite flower is bluebell', kind: 'fact', createdAt: now - 2000 },
    { id: '3', text: 'calls the tree Barnaby', kind: 'fact', createdAt: now - 3000 },
    { id: '4', text: 'loves spinning the carousel in drizzle', kind: 'fact', createdAt: now - 4000 },
    { id: '5', text: 'plays tic-tac-toe on the floor', kind: 'fact', createdAt: now - 5000 },
  ];
  const top = selectTopRelevantMemories(items, 'tell me about rain and the puddle', 3, now);
  assert.equal(top.length, 3);
  assert.equal(top[0].id, '1');

  const formatted = formatTopMemoriesForHeader(items, 'tell me about rain and the puddle', null, 3);
  assert.ok(formatted);
  assert.ok(formatted.includes('likes rain'));
  assert.ok(formatted.split(' / ').length <= 3);
});

test('clipAtWordBoundary avoids mid-word chops and excludeLegacyMeadow filters clover/chimes memories', () => {
  const clipped = clipAtWordBoundary(
    'the way the light caught the dew on the clover near the stream',
    44,
  );
  assert.ok(!clipped.endsWith('clov'), `should not chop mid-word: ${clipped}`);
  assert.ok(clipped.length <= 44);

  assert.equal(isLegacyMeadowMemoryText('the way the light caught the dew on the clover'), true);
  assert.equal(isLegacyMeadowMemoryText('she wound the mini carousel beside the easel'), false);

  const mixed: MemoryItem[] = [
    { id: '1', text: 'the way the light caught the dew on the clover', kind: 'fact', createdAt: 2000 },
    { id: '2', text: 'she wound the mini carousel beside the gazebo bench', kind: 'fact', createdAt: 1000 },
  ];
  const filtered = formatTopMemoriesForHeader(mixed, 'tell me about the light', null, 3, {
    excludeLegacyMeadow: true,
  });
  assert.ok(filtered);
  assert.match(filtered, /mini carousel/);
  assert.doesNotMatch(filtered, /clover/);
});
