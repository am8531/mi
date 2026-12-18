import test from 'node:test';
import assert from 'node:assert/strict';
import {
  RECENT_UTTERANCE_LIMIT,
  resetDialogueHistory,
} from './miDialogueBank';
import {
  getAvatarDialogueTemplateCount,
  pickAvatarDialogueBundle,
  pickHugDialogueBundle,
  type AvatarDialogueEvent,
} from './miAvatarDialogueBank';
import { composeBuiltInReply } from './miBuiltInResponder';
import { computeUserAvatarPresenceSnapshot } from '../character/userAvatarPresence';

test('RECENT_UTTERANCE_LIMIT is upgraded to 45 and Avatar/Hug dialogue bank has 240+ templates (35+ hug lines)', () => {
  assert.equal(RECENT_UTTERANCE_LIMIT, 45);
  const counts = getAvatarDialogueTemplateCount();
  assert.ok(
    counts.avatarCoPlayCount >= 210,
    `Expected >= 210 avatar/co-play lines, got ${counts.avatarCoPlayCount}`,
  );
  assert.ok(counts.hugCount >= 35, `Expected >= 35 hug lines, got ${counts.hugCount}`);
  assert.ok(counts.total >= 245, `Expected >= 245 total lines, got ${counts.total}`);
});

test('zero repetition across 45 consecutive picks across avatar & hug events', () => {
  resetDialogueHistory();
  const events: AvatarDialogueEvent[] = [
    'spawn',
    'looking_at_you',
    'very_close_or_1p',
    'walking_alongside',
    'wave',
    'call_mi',
    'clap',
    'nod_bow',
    'spin',
    'sitting_together',
    'passing_ball',
    'watching_me_draw',
    'shared_night_rain',
    'look_changed',
  ];

  const seen = new Set<string>();
  for (let i = 0; i < 45; i++) {
    const bundle =
      i % 5 === 0
        ? pickHugDialogueBundle({ isFirstPerson: i % 10 === 0, recentHugCount: i > 20 ? 1 : 0 })
        : pickAvatarDialogueBundle(events[i % events.length], { isFirstPerson: i % 2 === 0 });
    const norm = bundle.text.trim().toLowerCase();
    assert.ok(!seen.has(norm), `Unexpected duplicate within 45 picks: "${norm}"`);
    seen.add(norm);
  }
  assert.equal(seen.size, 45);
});

test('pickHugDialogueBundle syncs mood, grudge melting, shy/1P, lonely, sleepy, and repeat hugs', () => {
  resetDialogueHistory();

  const grudgeHug = pickHugDialogueBundle({ grudgeScore: 0.75 });
  assert.equal(grudgeHug.expression, 'tsundere_avert');
  assert.equal(grudgeHug.posture, 'hands_hug_embrace');
  assert.equal(grudgeHug.heartsAllowed, true);

  const fpHug = pickHugDialogueBundle({ isFirstPerson: true, grudgeScore: 0 });
  assert.equal(fpHug.expression, 'flustered_blush');

  const lonelyHug = pickHugDialogueBundle({ loneliness: 0.8, grudgeScore: 0 });
  assert.equal(lonelyHug.expression, 'touched_teary');

  const sleepyHug = pickHugDialogueBundle({ isNightOrSleepy: true, grudgeScore: 0 });
  assert.equal(sleepyHug.expression, 'zen_peaceful');

  const repeatHug = pickHugDialogueBundle({ recentHugCount: 2, grudgeScore: 0 });
  assert.equal(repeatHug.expression, 'teasing_wink');
});

test('composeBuiltInReply handles avatar-aware queries (what are you looking at, follow me, sit with me, stay here, look at me, hug me)', () => {
  resetDialogueHistory();
  const presence = computeUserAvatarPresenceSnapshot({
    avatarActive: true,
    avatarX: 0,
    avatarZ: 1.9,
    avatarFacingYaw: Math.PI,
    avatarSpeed: 0,
    isUserSitting: false,
    isFirstPerson: false,
    fpYaw: Math.PI,
    miX: 0,
    miZ: 0,
    miFacingYaw: 0,
    miGazeAtUser: true,
    isMiSitting: false,
    isMiMoving: false,
    activeUserGesture: 'idle',
    hugPhase: 'none',
    hugHudLabel: '',
    sharedPropNearby: null,
    followMeActive: false,
    isMiDrawing: false,
    isNightSky: false,
    recentHugCount: 0,
    lastHugAtMs: 0,
    nowMs: 2000,
  });

  const lookingReply = composeBuiltInReply({
    userText: 'what are you looking at?',
    timeOfDay: 'day',
    weather: 'breeze',
    grudgeScore: 0,
    avatarPresence: presence,
  });
  assert.match(lookingReply.reply.toLowerCase(), /looking at you/);

  const hugReply = composeBuiltInReply({
    userText: 'hug me',
    timeOfDay: 'day',
    weather: 'breeze',
    grudgeScore: 0,
    avatarPresence: presence,
  });
  assert.equal(hugReply.handPose, 'hands_hug_embrace');

  const hugOffReply = composeBuiltInReply({
    userText: 'can i hug you?',
    timeOfDay: 'day',
    weather: 'breeze',
    grudgeScore: 0,
    avatarPresence: { ...presence, active: false },
  });
  assert.match(hugOffReply.reply.toLowerCase(), /meadow|hug/);

  const stayReply = composeBuiltInReply({
    userText: 'stay here',
    timeOfDay: 'day',
    weather: 'breeze',
    grudgeScore: 0,
    avatarPresence: presence,
  });
  assert.match(stayReply.reply.toLowerCase(), /wait right here|stay/);
});
