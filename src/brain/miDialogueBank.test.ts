import test from 'node:test';
import assert from 'node:assert/strict';
import {
  getTotalDialogueTemplateCount,
  pickAmbientWhisperBundle,
  pickGrudgeChatBundle,
  pickMoodChatBundle,
  pickPokeDialogueBundle,
  resetDialogueHistory,
} from './miDialogueBank';
import { composeBuiltInReply } from './miBuiltInResponder';
import { miEmotionState } from './miEmotionState';
import { computeVoiceBlipParams } from '../audio/miVoiceBlips';

test('miDialogueBank provides >= 250 distinct Mi voice templates', () => {
  const count = getTotalDialogueTemplateCount();
  assert.ok(count >= 250, `Expected >= 250 dialogue templates, got ${count}`);
});

test('30-line anti-repetition ring buffer avoids consecutive duplicates across repeated draws', () => {
  resetDialogueHistory();
  const seen: string[] = [];
  for (let i = 0; i < 16; i += 1) {
    const bundle = pickMoodChatBundle('soft_content', { prop: 'lantern', weather: 'breeze', timeOfDay: 'day' });
    assert.ok(bundle.text.length >= 2);
    if (seen.length > 0) {
      assert.notEqual(bundle.text, seen[seen.length - 1], 'must never repeat back-to-back');
    }
    seen.push(bundle.text);
  }
  const unique = new Set(seen);
  assert.ok(unique.size >= 14, `Expected high diversity across 16 draws, got ${unique.size} unique`);
});

test('poke bundles lock face, hands, emote, and zero hearts across all 4 tiers', () => {
  resetDialogueHistory();
  const b1 = pickPokeDialogueBundle(1, 1);
  assert.equal(b1.expression, 'startled_pinprick');
  assert.equal(b1.heartsAllowed, false);

  const b2 = pickPokeDialogueBundle(2, 3);
  assert.equal(b2.expression, 'pouty_cheeks');
  assert.equal(b2.posture, 'hands_hips_pout');
  assert.equal(b2.heartsAllowed, false);

  const b3 = pickPokeDialogueBundle(3, 6);
  assert.equal(b3.expression, 'huffy_glare');
  assert.equal(b3.posture, 'hands_hips_pout');
  assert.equal(b3.heartsAllowed, false);

  const b4 = pickPokeDialogueBundle(4, 10);
  assert.ok(b4.expression === 'tsundere_avert' || b4.expression === 'gloomy_shadow');
  assert.equal(b4.posture, 'hands_tsundere_turn');
  assert.equal(b4.heartsAllowed, false);
});

test('grudge-aware chat overrides greetings and status checks with sulky replies and zero hearts', () => {
  resetDialogueHistory();
  miEmotionState.reset(1000);
  let t = 2000;
  for (let i = 0; i < 6; i += 1) {
    t += 200;
    miEmotionState.recordPoke(t);
  }
  assert.ok(miEmotionState.getGrudgeScore() >= 0.55);

  const hiRes = composeBuiltInReply({
    userText: 'hi',
    timeOfDay: 'day',
    weather: 'breeze',
  });
  assert.equal(hiRes.mood, 'annoyed');
  assert.equal(hiRes.heartsAllowed, false);
  assert.ok(
    hiRes.expressionPreset === 'huffy_glare' ||
      hiRes.expressionPreset === 'tsundere_avert' ||
      hiRes.expressionPreset === 'pouty_cheeks',
    `Expected sulky expression on 'hi' during grudge, got ${hiRes.expressionPreset}`,
  );

  const howRes = composeBuiltInReply({
    userText: 'how are you?',
    timeOfDay: 'day',
    weather: 'breeze',
  });
  assert.equal(howRes.mood, 'annoyed');
  assert.equal(howRes.heartsAllowed, false);

  // Grudge ambient whisper also stays sulky
  const ambient = pickAmbientWhisperBundle('grudge', 0.65, 6);
  assert.equal(ambient.mood, 'annoyed');
  assert.equal(ambient.heartsAllowed, false);

  // Now apologize -> triggers apology_forgive, melts grudge, softens face!
  const sorryRes = composeBuiltInReply({
    userText: "i'm really sorry, i won't do it again",
    timeOfDay: 'day',
    weather: 'breeze',
  });
  assert.equal(sorryRes.strategy, 'apology_forgive');
  assert.equal(miEmotionState.getGrudgeScore(), 0);
  assert.ok(
    sorryRes.expressionPreset === 'shy_avert' || sorryRes.expressionPreset === 'soft_content',
    `Expected softened expression after apology, got ${sorryRes.expressionPreset}`,
  );

  // Grudge chat picker directly also respects pokeCount interpolation
  const directGrudge = pickGrudgeChatBundle('greeting', 0.8, 7);
  assert.equal(directGrudge.expression, 'tsundere_avert');
  assert.equal(directGrudge.heartsAllowed, false);
});

test('voice blip emotion shading preserves pure sine waveform and distinct tonal profiles', () => {
  const huffy = computeVoiceBlipParams('annoyed', 0, 'warm', 'huffy_glare');
  const sleepy = computeVoiceBlipParams('sleepy', 0, 'warm', 'sleepy_heavy');
  const shy = computeVoiceBlipParams('happy', 0, 'warm', 'flustered_blush');
  const smug = computeVoiceBlipParams('smug', 0, 'warm', 'smug_cat');

  assert.equal(huffy.waveform, 'sine');
  assert.equal(sleepy.waveform, 'sine');
  assert.equal(shy.waveform, 'sine');
  assert.equal(smug.waveform, 'sine');

  // Huffy is crisper/shorter than sleepy; shy is softer/higher than sleepy
  assert.ok(huffy.durationSec < sleepy.durationSec, 'huffy blip is crisper than sleepy');
  assert.ok(shy.freqHz > sleepy.freqHz, 'shy blip is higher-pitched than sleepy');
  assert.ok(smug.endFreqHz > smug.freqHz, 'smug blip glides upward');
});
