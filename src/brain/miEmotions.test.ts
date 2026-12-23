import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createDefaultAffective4D,
  createDefaultDrives,
  EMOTION_COUNT,
  EMOTION_METADATA,
  emotionToCompanionMood,
  MI_EMOTIONS,
  resolveEmotionState,
  stepAffectiveCore4D,
  type EmotionSensoryContext,
} from './miEmotions';
import {
  EMOTION_MURMURS,
  pickAttitudeActionMurmur,
  pickMailboxNote,
  pickSulkyFloorTapRefusal,
  pickTouchReactionLine,
  SULKY_FLOOR_TAP_REFUSALS,
  WISTFUL_LONELY_NOTES,
} from '../ai/miLocalSpeech';

function makeContext(overrides: Partial<EmotionSensoryContext> = {}): EmotionSensoryContext {
  return {
    cameraClose: 0,
    cameraStareSec: 0,
    cameraShake: 0,
    headPat: 0,
    cheekRub: 0,
    bodyHold: 0,
    rapidPoke: 0,
    isNapping: false,
    isLateNight: false,
    isUserDrawing: false,
    sulkyTimerSec: 0,
    startledTimerSec: 0,
    recentUndoCount: 0,
    ...overrides,
  };
}

test('defines all 30 discrete emotions with 12-gate expert bias metadata and local speech murmurs', () => {
  assert.equal(EMOTION_COUNT, 30);
  assert.equal(MI_EMOTIONS.length, 30);
  for (const id of MI_EMOTIONS) {
    const meta = EMOTION_METADATA[id];
    assert.ok(meta, `missing metadata for ${id}`);
    assert.equal(meta.expertBias.length, 12);
    assert.equal(meta.proto4D.length, 4);
    assert.ok(emotionToCompanionMood(id).length > 0);
    assert.ok(EMOTION_MURMURS[id].length >= 3, `expected >= 3 murmurs for ${id}`);
  }
});

test('high shyness + close zoom produces shy/bashful_flustered emotion and avoidant attitude; high trust melts it to warm_attached', () => {
  const shyDrives = {
    ...createDefaultDrives(),
    shyness: 0.9,
    trust: 0.25,
    attachment: 0.2,
  };
  const closeCtx = makeContext({ cameraClose: 0.9, cameraStareSec: 3.0 });
  let affect = createDefaultAffective4D();
  for (let i = 0; i < 15; i++) {
    affect = stepAffectiveCore4D(affect, shyDrives, closeCtx, 0.25);
  }
  const shyRes = resolveEmotionState(affect, shyDrives, closeCtx);
  assert.ok(
    shyRes.dominant === 'bashful_flustered' || shyRes.dominant === 'shy',
    `Expected shy/bashful_flustered, got ${shyRes.dominant}`,
  );
  assert.equal(shyRes.attitude, 'avoidant');

  // Now test high trust + attachment on close zoom -> warm_attached instead of avoidant!
  const warmDrives = {
    ...createDefaultDrives(),
    shyness: 0.25,
    trust: 0.88,
    attachment: 0.85,
  };
  let warmAffect = createDefaultAffective4D();
  for (let i = 0; i < 15; i++) {
    warmAffect = stepAffectiveCore4D(warmAffect, warmDrives, closeCtx, 0.25);
  }
  const warmRes = resolveEmotionState(warmAffect, warmDrives, closeCtx);
  assert.equal(warmRes.attitude, 'warm_attached');
  assert.ok(
    warmRes.dominant === 'tender' ||
      warmRes.dominant === 'affectionate' ||
      warmRes.dominant === 'happy' ||
      warmRes.dominant === 'cozy',
    `Expected tender/affectionate/happy/cozy, got ${warmRes.dominant}`,
  );
});

test('high loneliness drives seeking_closeness attitude and lonely/wistful/sad emotions', () => {
  const lonelyDrives = {
    ...createDefaultDrives(),
    loneliness: 0.9,
    playfulness: 0.2,
    energy: 0.45,
  };
  const ctx = makeContext();
  let affect = createDefaultAffective4D();
  for (let i = 0; i < 15; i++) {
    affect = stepAffectiveCore4D(affect, lonelyDrives, ctx, 0.25);
  }
  const res = resolveEmotionState(affect, lonelyDrives, ctx);
  assert.ok(
    res.dominant === 'lonely' ||
      res.dominant === 'wistful' ||
      res.dominant === 'sad' ||
      res.dominant === 'melancholy',
    `Expected lonely/wistful/sad/melancholy, got ${res.dominant}`,
  );
  assert.equal(res.attitude, 'seeking_closeness');
});

test('rapid poking & low patience drive sulky/pouty emotion and sulky attitude', () => {
  const sulkyDrives = {
    ...createDefaultDrives(),
    patience: 0.15,
    overstimulation: 0.75,
  };
  const ctx = makeContext({ rapidPoke: 0.9, sulkyTimerSec: 15, recentUndoCount: 2 });
  let affect = createDefaultAffective4D();
  for (let i = 0; i < 12; i++) {
    affect = stepAffectiveCore4D(affect, sulkyDrives, ctx, 0.25);
  }
  const res = resolveEmotionState(affect, sulkyDrives, ctx);
  assert.ok(
    res.dominant === 'sulky' || res.dominant === 'pouty' || res.dominant === 'tsundere',
    `Expected sulky/pouty/tsundere, got ${res.dominant}`,
  );
  assert.equal(res.attitude, 'sulky');
});

test('high playfulness & low shyness produce mischievous/playful/giddy attitude; low energy late night produces sleepy_drowsy', () => {
  const playfulDrives = {
    ...createDefaultDrives(),
    playfulness: 0.94,
    energy: 0.85,
    shyness: 0.12,
    loneliness: 0.15,
    trust: 0.65,
  };
  const ctx = makeContext();
  let playAffect = createDefaultAffective4D();
  for (let i = 0; i < 15; i++) {
    playAffect = stepAffectiveCore4D(playAffect, playfulDrives, ctx, 0.25);
  }
  const playRes = resolveEmotionState(playAffect, playfulDrives, ctx);
  assert.equal(playRes.attitude, 'playful');
  assert.ok(
    playRes.dominant === 'mischievous' ||
      playRes.dominant === 'joyful_giddy' ||
      playRes.dominant === 'smug' ||
      playRes.dominant === 'playful_cheeky' ||
      playRes.dominant === 'giggling' ||
      playRes.dominant === 'proud',
    `Expected playful/mischievous/giddy/smug/proud, got ${playRes.dominant}`,
  );

  const sleepyDrives = { ...createDefaultDrives(), energy: 0.12 };
  const nightCtx = makeContext({ isLateNight: true, isNapping: true });
  let sleepAffect = createDefaultAffective4D();
  for (let i = 0; i < 12; i++) {
    sleepAffect = stepAffectiveCore4D(sleepAffect, sleepyDrives, nightCtx, 0.25);
  }
  const sleepRes = resolveEmotionState(sleepAffect, sleepyDrives, nightCtx);
  assert.equal(sleepRes.dominant, 'sleepy_drowsy');
});

test('miLocalSpeech produces attitude-specific lines, melt reactions, sulky floor-tap refusal, and wistful mailbox notes', () => {
  const refusal = pickSulkyFloorTapRefusal();
  assert.ok(SULKY_FLOOR_TAP_REFUSALS.includes(refusal));

  const wistfulNote = pickMailboxNote('seeking_closeness');
  assert.ok(WISTFUL_LONELY_NOTES.includes(wistfulNote));

  const meltedLine = pickTouchReactionLine('head_pat', 'lonely', 'seeking_closeness', true);
  assert.ok(meltedLine && meltedLine.length > 0);

  const shyActionLine = pickAttitudeActionMurmur('step_back_shy', 'bashful_flustered', 'avoidant', 1.0);
  assert.ok(shyActionLine && shyActionLine.length > 0);
});

test('fast camera movement never startles or triggers motion-sickness emotions', () => {
  const drives = createDefaultDrives();
  const calmCtx = makeContext({ cameraShake: 0 });
  const fastOrbitCtx = makeContext({ cameraShake: 1.0 });

  let calmAffect = createDefaultAffective4D();
  let orbitAffect = createDefaultAffective4D();
  for (let i = 0; i < 12; i++) {
    calmAffect = stepAffectiveCore4D(calmAffect, drives, calmCtx, 0.25);
    orbitAffect = stepAffectiveCore4D(orbitAffect, drives, fastOrbitCtx, 0.25);
  }
  const calmRes = resolveEmotionState(calmAffect, drives, calmCtx);
  const orbitRes = resolveEmotionState(orbitAffect, drives, fastOrbitCtx);

  assert.equal(orbitAffect.arousal, calmAffect.arousal);
  assert.equal(orbitRes.dominant, calmRes.dominant);
  assert.notEqual(orbitRes.dominant, 'startled');
});

test('warm bonded play and calm exploring never get stuck on smug or mischievous', () => {
  const bondedDrives = {
    ...createDefaultDrives(),
    trust: 0.85,
    attachment: 0.85,
    shyness: 0.08,
    playfulness: 0.80,
    curiosity: 0.78,
    loneliness: 0.06,
  };
  const ctx = makeContext();
  let affect = createDefaultAffective4D();
  for (let i = 0; i < 30; i++) {
    affect = stepAffectiveCore4D(affect, bondedDrives, ctx, 0.2);
  }
  const res = resolveEmotionState(affect, bondedDrives, ctx);
  assert.notEqual(res.dominant, 'smug');
  assert.notEqual(res.dominant, 'mischievous');
});

