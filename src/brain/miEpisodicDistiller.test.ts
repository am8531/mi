import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createDefaultBondProfile,
  extractEpisodicFactsFromTurn,
  formatBondSummaryForPrompt,
  resolveBondTier,
} from './miEpisodicDistiller';

test('extractEpisodicFactsFromTurn ignores short noise and accurately distills personal facts', () => {
  // Zero memory spam on short conversational replies
  for (const noisy of ['yes', 'no', 'what?', 'okay, start', 'guess more', "no, it's something else", 'lol']) {
    assert.deepEqual(extractEpisodicFactsFromTurn(noisy, { excludeLegacyMeadow: true }), []);
  }

  // Captures name + preferences cleanly
  const f1 = extractEpisodicFactsFromTurn('my name is Ali and my favorite season is winter', {
    excludeLegacyMeadow: true,
  });
  assert.ok(f1.some((f) => f.userName === 'Ali' && f.text === "friend's name is Ali"));
  assert.ok(f1.some((f) => f.text === "friend's favorite season is winter"));

  // Captures pets & hobbies without capturing vague "i have a word in my mind"
  const f2 = extractEpisodicFactsFromTurn('i have a black cat and i love jazz music', {
    excludeLegacyMeadow: true,
  });
  assert.ok(f2.some((f) => f.text === 'friend has a black cat'));
  assert.ok(f2.some((f) => f.text === 'friend likes jazz music'));

  const fGame = extractEpisodicFactsFromTurn("i have a word in my mind. you should guess it", {
    excludeLegacyMeadow: true,
  });
  assert.equal(fGame.length, 0);

  // Filters legacy meadow text when excludeLegacyMeadow=true
  const fLegacy = extractEpisodicFactsFromTurn('i love dew on the clover and wind chimes', {
    excludeLegacyMeadow: true,
  });
  assert.equal(fLegacy.length, 0);
});

test('Bond profile tiers and prompt summary evolve cleanly', () => {
  const fresh = createDefaultBondProfile(1000);
  assert.equal(resolveBondTier(fresh).id, 'new_friend');
  assert.equal(formatBondSummaryForPrompt(fresh), null);

  const warm = {
    ...fresh,
    userName: 'Ali',
    turnsTogether: 22,
    gamesPlayed: 3,
    trustScore: 0.74,
    favoriteThings: ['winter snow', 'jazz music'],
  };
  assert.equal(resolveBondTier(warm).id, 'close_companion');
  const line = formatBondSummaryForPrompt(warm);
  assert.ok(line);
  assert.match(line, /name=Ali/);
  assert.match(line, /comfortable & cheeky friend/);
  assert.match(line, /winter snow/);
});
