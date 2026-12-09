import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DialogueDeck,
  getGroundPokeReaction,
  getIdleMusing,
  getLandmarkReaction,
  getMovePropReaction,
  getPetReaction,
  getPropReaction,
  getSpawnPropReaction,
  getStudioActionReaction,
  type LandmarkEventKey,
  type StudioActionKey,
} from './pipDialogue';
import type { BuiltInPropKind } from '../types';

test('DialogueDeck cycles through every candidate before repeating and avoids boundary duplicates', () => {
  const deck = new DialogueDeck();
  const pool = ['line a', 'line b', 'line c', 'line d'];
  const firstCycle = new Set<string>();
  let last = '';

  for (let i = 0; i < pool.length; i++) {
    const picked = deck.pick('test_bucket', pool);
    firstCycle.add(picked);
    last = picked;
  }
  assert.equal(firstCycle.size, pool.length);

  // Immediately next pick after reshuffle must not duplicate last
  const nextAfterReshuffle = deck.pick('test_bucket', pool);
  assert.notEqual(nextAfterReshuffle, last);
});

test('getPetReaction produces escalating streak tiers and diverse unique lines', () => {
  const deck = new DialogueDeck();
  const seen = new Set<string>();

  for (let streak = 1; streak <= 8; streak++) {
    const r = getPetReaction(
      {
        streak,
        wearHat: streak % 2 === 1,
        timeOfDay: 'golden',
        weather: 'breeze',
        isSitting: false,
      },
      deck,
    );
    assert.ok(r.text.length > 4);
    assert.ok(!seen.has(r.text), `Duplicate line on streak ${streak}: ${r.text}`);
    seen.add(r.text);
  }
  assert.equal(seen.size, 8);

  // Sitting context triggers bench-aware lines when rng < 0.55
  const benchReaction = getPetReaction(
    {
      streak: 1,
      wearHat: true,
      timeOfDay: 'golden',
      weather: 'breeze',
      isSitting: true,
    },
    new DialogueDeck(),
    () => 0.1,
  );
  assert.ok(benchReaction.text.length > 6);
  assert.equal(benchReaction.mood, 'happy');
});

test('getGroundPokeReaction returns dry non-repeating reactions without empty text', () => {
  const deck = new DialogueDeck();
  const seen = new Set<string>();
  for (let i = 1; i <= 8; i++) {
    const r = getGroundPokeReaction(i, deck);
    assert.ok(r.text.length > 6);
    seen.add(r.text);
  }
  assert.equal(seen.size, 8);
});

test('getLandmarkReaction covers every garden landmark and atmosphere event', () => {
  const deck = new DialogueDeck();
  const keys: LandmarkEventKey[] = [
    'tree',
    'wind_chime',
    'birdbath',
    'butterflies',
    'watering_1',
    'watering_2',
    'watering_3',
    'lantern_on',
    'lantern_off',
    'bench',
    'mailbox_open',
    'mailbox_close',
    'mailbox_new_letter',
    'fairy_jar',
    'toadstool',
    'hat_on',
    'hat_off',
    'time_morning',
    'time_golden',
    'time_twilight',
    'weather_breeze',
    'weather_petals',
    'weather_drizzle',
    'wardrobe_hair',
    'wardrobe_outfit',
  ];

  for (const key of keys) {
    const r1 = getLandmarkReaction(key, deck);
    const r2 = getLandmarkReaction(key, deck);
    assert.ok(r1.text.length > 4, `Empty text for ${key}`);
    assert.notEqual(r1.text, r2.text, `Repeated immediately for ${key}`);
  }
});

test('getPropReaction covers all 12 built-in props, dice edge rolls, telescope times, and standees', () => {
  const deck = new DialogueDeck();
  const kinds: BuiltInPropKind[] = [
    'music_box',
    'dice',
    'ball',
    'paper_plane',
    'teacup',
    'sticky_note',
    'pinwheel',
    'bell',
    'telescope',
    'bubble_wand',
    'ukulele',
    'camera',
  ];

  for (const kind of kinds) {
    const r = getPropReaction(
      {
        kind,
        name: `Test ${kind}`,
        active: true,
        diceValue: 4,
        noteText: 'hello pip',
        timeOfDay: 'golden',
      },
      deck,
    );
    assert.ok(r.text.length > 4, `Empty reaction for prop ${kind}`);
    assert.ok(!r.text.includes('{n}') && !r.text.includes('{name}'));
  }

  // Dice 1 -> annoyed, Dice 6 -> smug
  const d1 = getPropReaction(
    { kind: 'dice', name: 'Studio Die', diceValue: 1, timeOfDay: 'morning' },
    deck,
  );
  assert.equal(d1.mood, 'annoyed');
  const d6 = getPropReaction(
    { kind: 'dice', name: 'Studio Die', diceValue: 6, timeOfDay: 'morning' },
    deck,
  );
  assert.equal(d6.mood, 'smug');

  // Standee weaves name in
  const standee = getPropReaction(
    { kind: 'standee', name: 'Sleepy Fox', timeOfDay: 'twilight' },
    deck,
  );
  assert.ok(standee.text.length > 4);
  assert.ok(!standee.text.includes('{name}'));

  const spawned = getSpawnPropReaction('Ceramic Frog', deck);
  assert.ok(spawned.text.includes('ceramic frog'));
  const moved = getMovePropReaction('Matcha Cup', deck);
  assert.ok(moved.text.includes('matcha cup'));
});

test('getStudioActionReaction and getIdleMusing return lively non-empty text', () => {
  const deck = new DialogueDeck();
  const actions: StudioActionKey[] = [
    'save_sketch',
    'clear_canvas',
    'stamp_grid',
    'stamp_hangman',
    'stamp_star',
    'emote_wave',
    'emote_twirl',
  ];
  for (const a of actions) {
    const r = getStudioActionReaction(a, deck);
    assert.ok(r.text.length > 4);
  }

  const idle1 = getIdleMusing(
    { timeOfDay: 'twilight', weather: 'drizzle', isSitting: true },
    deck,
  );
  const idle2 = getIdleMusing(
    { timeOfDay: 'twilight', weather: 'drizzle', isSitting: true },
    deck,
  );
  assert.ok(idle1.length > 4);
  assert.notEqual(idle1, idle2);
});
