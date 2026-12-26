import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildAutonomousDecisionPrompts,
  parseAutonomousDecisionOutput,
} from './miAutonomousDecisionEngine';
import {
  buildLocalPersonalMailboxLetter,
  buildMailboxLetterPrompts,
  buildReflectionPrompts,
} from './miReflectionEngine';
import { buildWelcomeBackGreeting, PROACTIVE_WELCOME_THRESHOLD_MS } from './miPresence';
import { buildSensoryWorldPacket } from './miSensoryContext';
import {
  createInitialRivalryScoreboard,
  createInitialTwentyQ,
  formatActiveGamePromptLine,
  miGameStateEngine,
  updateTwentyQFromUserTurn,
} from './miGameStateEngine';
import { computeVoiceBlipParams } from '../audio/miVoiceBlips';
import {
  createInitialPropContinuityState,
  formatPropContinuityClause,
  FRESH_WATER_WINDOW_MS,
  RECENT_BALL_WINDOW_MS,
} from './miWorldContinuity';
import { detectStiffOrRoboticReply } from './miLiteRtLlmBridge';
import { miBondStore } from './miEpisodicDistiller';

test('Phase 1: Carousel autonomous decisions, reflection & personal mailbox letters stay 100% Carousel-native', () => {
  const dec = buildAutonomousDecisionPrompts('[LIVE SCENE]\nSky: winter snow', { carouselMode: true });
  assert.match(dec.systemPrompt, /water_flowers/);
  assert.match(dec.systemPrompt, /look_mirror/);
  assert.match(dec.systemPrompt, /play_cups/);
  assert.match(dec.systemPrompt, /warm_lantern/);
  assert.doesNotMatch(dec.systemPrompt, /sit_picnic|visit_chimes|30m paper sketchbook meadow/i);

  const parsed1 = parseAutonomousDecisionOutput(
    'ACTION: water_flowers\nEXPR: happy\nTHOUGHT: the crayon petals look thirsty\nSAY: none',
  );
  assert.equal(parsed1?.action, 'water_flowers');

  const parsed2 = parseAutonomousDecisionOutput(
    'ACTION: inspect_mirror\nEXPR: curious\nTHOUGHT: checking my bangs\nSAY: none',
  );
  assert.equal(parsed2?.action, 'look_mirror');

  const parsed3 = parseAutonomousDecisionOutput(
    'ACTION: pine_notes\nEXPR: gentle_smile\nTHOUGHT: reading notes on the tree\nSAY: none',
  );
  assert.equal(parsed3?.action, 'read_pine_notes');

  const refl = buildReflectionPrompts({
    sensoryPacketText: '[LIVE SCENE]',
    carouselMode: true,
  });
  assert.match(refl.systemPrompt, /white sketchbook disc/i);
  assert.doesNotMatch(refl.systemPrompt, /30m paper sketchbook meadow/i);

  const mailPrompt = buildMailboxLetterPrompts({
    sensoryPacketText: '[LIVE SCENE]',
    bondSummary: 'name=Amir · likes jazz',
    carouselMode: true,
  });
  assert.match(mailPrompt.systemPrompt, /tin mailbox/i);
  assert.match(mailPrompt.prompt, /FRIEND PROFILE: name=Amir/);

  const localLetter = buildLocalPersonalMailboxLetter({
    userName: 'Amir',
    favoriteThing: 'jazz',
    gamesPlayed: 2,
    era: 'ep12_winter',
  });
  assert.match(localLetter, /amir/i);
  assert.match(localLetter, /jazz/i);
  assert.doesNotMatch(localLetter, /\b(meadow|clover|dew|chimes|puddle)\b/i);
});

test('Phase 2: Absence return greetings scale by duration, name, carousel state, and surface in [LIVE SCENE]', () => {
  assert.equal(buildWelcomeBackGreeting(PROACTIVE_WELCOME_THRESHOLD_MS - 60_000), null);

  const shortRet = buildWelcomeBackGreeting(15 * 60_000, { userName: 'Amir', era: 'twilight' });
  assert.ok(shortRet);
  assert.match(shortRet.line, /amir/i);
  assert.match(shortRet.line, /lantern/i);

  const medCarousel = buildWelcomeBackGreeting(3 * 3_600_000, {
    userName: 'Amir',
    leftWhileCarouselPlaying: true,
  });
  assert.ok(medCarousel);
  assert.match(medCarousel.line, /carousel/i);

  const longRet = buildWelcomeBackGreeting(18 * 3_600_000, { userName: 'Amir' });
  assert.ok(longRet);
  assert.equal(longRet.expr, 'surprised');
  assert.match(longRet.line, /18h/);

  const pkt = buildSensoryWorldPacket({
    skyPhase: 'bright white winter sky with soft snow gently falling',
    miActivity: 'standing_idle',
    nearbyPropsWithin5m: ['mini carousel'],
    avatar: { present: false, distanceM: null, posture: 'standing', recentGesture: null },
    recalledMemories: [],
    recentSensoryEvents: [],
    drives: { energy: 0.7, curiosity: 0.6 },
    returnNote: 'user returned after 3h (left while carousel was playing)',
    excludeLegacyMeadow: true,
  });
  assert.match(pkt.text, /Return: user returned after 3h/);
});

test('Phase 3: Both-ways 20Q, Sketch Pictionary noun matching, and persistent Rivalry Scoreboard', () => {
  const t0 = 2_000_000;
  let tq = createInitialTwentyQ();
  tq = updateTwentyQFromUserTurn(tq, 'your turn to think of a word and let me guess!', t0);
  assert.equal(tq.active, true);
  assert.equal(tq.role, 'user_guesses');
  assert.ok(tq.secretWord);
  const secret = tq.secretWord!;

  // Honest yes/no evaluation against secret word's attributes
  tq = updateTwentyQFromUserTurn(tq, 'is it alive?', t0 + 1000);
  assert.equal(tq.lastUserGuessOutcome, secret.alive ? 'yes' : 'no');

  tq = updateTwentyQFromUserTurn(tq, 'give me a hint please', t0 + 2000);
  assert.equal(tq.lastUserGuessOutcome, 'hint');

  const promptLine = formatActiveGamePromptLine(tq, null, t0 + 2500);
  assert.ok(promptLine);
  assert.match(promptLine, /SECRET WORD=/);
  assert.match(promptLine, /NEVER say/);

  // Exact win ends game cleanly
  tq = updateTwentyQFromUserTurn(tq, `is it ${secret.word}?`, t0 + 3000);
  assert.equal(tq.active, false);
  assert.equal(tq.lastUserGuessOutcome, 'won');

  // Sketch Pictionary + Rivalry scoreboard through singleton
  miGameStateEngine.reset();
  miGameStateEngine.startSketchPictionary('little cat', 'easel', t0);
  const miss = miGameStateEngine.onUserTurn('is that a frog?', t0 + 1000);
  assert.equal(miss.solvedPictionary, false);
  assert.equal(miGameStateEngine.getSnapshot().pictionary.guesses.length, 1);

  const hit = miGameStateEngine.onUserTurn('ooh wait, is that a cat?', t0 + 2000);
  assert.equal(hit.solvedPictionary, true);
  assert.equal(miGameStateEngine.getSnapshot().rivalry.pictionaryWins, 1);

  const riv = createInitialRivalryScoreboard();
  riv.tttMiWins = 2;
  riv.tttFriendWins = 1;
  riv.tttCheats = 1;
  const worldLine = formatActiveGamePromptLine(
    createInitialTwentyQ(),
    { tttMovesCount: 5, tttWinner: 'O', tttUpdatedAt: t0, tttCheatedRecently: true, tttCheatKind: 'outside_o' },
    t0 + 1000,
    null,
    riv,
  );
  assert.ok(worldLine);
  assert.match(worldLine, /\[Score: TTT Mi 2-1 Friend \(1 cheat\)\]/);
  miGameStateEngine.reset();
});

test('Phase 4: Tactile voice prosody lifts pitch on ? and bounces crisply on !', () => {
  const normal = computeVoiceBlipParams('curious', 'a'.charCodeAt(0), 'warm');
  const question = computeVoiceBlipParams('curious', '?'.charCodeAt(0), 'warm');
  const exclaim = computeVoiceBlipParams('happy', '!'.charCodeAt(0), 'warm');

  assert.equal(question.contour, 'rise');
  assert.ok(question.endFreqHz > question.freqHz * 1.2, 'question mark should have clear rising inflection');
  assert.ok(question.endFreqHz > normal.endFreqHz, 'question mark should rise higher than normal letters');

  assert.equal(exclaim.contour, 'bounce');
  assert.ok(exclaim.gain >= 0.044, 'exclamation mark should carry crisp tactile pop');
});

test('Phase 5: Spatial prop-state continuity formats active changes and expires stale events', () => {
  const t0 = 5_000_000;
  const blank = createInitialPropContinuityState();
  assert.equal(formatPropContinuityClause(blank, t0), null);

  const active = {
    ...blank,
    blocksState: 'toppled' as const,
    blocksChangedAt: t0,
    wearingSunHat: true,
    flowersWateredAt: t0 - 30_000,
    flowersWateredBy: 'mi' as const,
    lastBallActor: 'user' as const,
    lastBallMovedAt: t0 - 15_000,
  };
  const clause = formatPropContinuityClause(active, t0);
  assert.ok(clause);
  assert.match(clause, /blocks are toppled/);
  assert.match(clause, /plum sun hat/);
  // Capped to 3 cues so prompt stays lean
  assert.equal(clause.split('; ').length, 3);

  // Stale watering & ball movement expire cleanly
  const staleOnly = {
    ...blank,
    flowersWateredAt: t0 - FRESH_WATER_WINDOW_MS - 1000,
    flowersWateredBy: 'user' as const,
    lastBallActor: 'mi' as const,
    lastBallMovedAt: t0 - RECENT_BALL_WINDOW_MS - 1000,
  };
  assert.equal(formatPropContinuityClause(staleOnly, t0), null);
});

test('Phase 6: Voice quality guardrails catch stiff/robotic AI replies and Bond Store supports live editing', () => {
  const stiffCases = [
    "okay, i'm ready. hit me with your first query.",
    'as an ai language model, i cannot feel cold.',
    'the light is nice, but the stillness is heavy.',
    'the air feels strangely empty without someone else around.',
    'we can just share the quiet together.',
    'using the mailbox as a visual anchor.',
  ];
  for (const line of stiffCases) {
    const res = detectStiffOrRoboticReply(line);
    assert.equal(res.stiff, true, `expected stiff detection for: "${line}"`);
    assert.ok(res.matchedPhrase);
  }

  const naturalCases = [
    'ooh okay, game on! is it something alive?',
    'pretty steady today. wanna spin the carousel?',
    "yep, it's snowing! wanna catch a flake or draw?",
    'wait—did you just kick the ball right past my feet?',
  ];
  for (const line of naturalCases) {
    const res = detectStiffOrRoboticReply(line);
    assert.equal(res.stiff, false, `did not expect stiff detection for natural Mi line: "${line}"`);
  }

  // Live bond profile editing
  miBondStore.recordChatTurn('my name is Amir and i love jazz', 'praise', { excludeLegacyMeadow: true });
  assert.equal(miBondStore.getSnapshot().userName, 'Amir');
  assert.ok(miBondStore.getSnapshot().favoriteThings.includes('jazz'));
  miBondStore.removeFavoriteThing('jazz');
  assert.ok(!miBondStore.getSnapshot().favoriteThings.includes('jazz'));
  miBondStore.setUserName(null);
  assert.equal(miBondStore.getSnapshot().userName, null);
});
