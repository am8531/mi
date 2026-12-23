import test from 'node:test';
import assert from 'node:assert/strict';
import {
  extractDirectionalGazeCue,
  isConversationalSpatialSentence,
  parseSpatialQueryIntent,
  tryResolveLocalIntent,
  type LocalRouterContext,
} from './localIntentRouter';

const baseCtx: LocalRouterContext = {
  props: [
    {
      id: 'ball_welcome',
      kind: 'ball',
      name: 'gray ball',
      position: [2.45, 0, -1.65],
      rotationY: 0,
      colorBloom: 0,
      active: false,
      createdAt: 1,
    },
  ],
  wearHat: false,
  timeOfDay: 'golden',
  weather: 'breeze',
  lanternBoosted: false,
  gardenBloomLevel: 1,
  mailboxLetters: ['note to self: ask what the shiny tubes are.'],
  activeCanvas: 'floor',
};

test('local router handles landmarks without calling LLM', () => {
  const lamp = tryResolveLocalIntent('turn on the lamp', baseCtx);
  assert.ok(lamp);
  assert.equal(lamp.steps[0].type, 'interact_landmark');
  if (lamp.steps[0].type === 'interact_landmark') {
    assert.equal(lamp.steps[0].landmark, 'lamp');
  }

  const puddle = tryResolveLocalIntent('splash the paper boat', baseCtx);
  assert.ok(puddle);
  assert.equal(puddle.steps[0].type, 'interact_landmark');
  if (puddle.steps[0].type === 'interact_landmark') {
    assert.equal(puddle.steps[0].landmark, 'puddle');
  }

  const sprout = tryResolveLocalIntent('water the sprout', baseCtx);
  assert.ok(sprout);
  assert.equal(sprout.steps[0].type, 'interact_landmark');
  if (sprout.steps[0].type === 'interact_landmark') {
    assert.equal(sprout.steps[0].landmark, 'sprout');
  }
});

test('local router handles atmosphere, weather, wardrobe, and mailbox notes', () => {
  const dusk = tryResolveLocalIntent('make it dusk', baseCtx);
  assert.ok(dusk);
  assert.ok(
    dusk.steps.some(
      (s) => s.type === 'set_atmosphere' && s.timeOfDay === 'twilight',
    ),
  );

  const rain = tryResolveLocalIntent('make it rain', baseCtx);
  assert.ok(rain);
  assert.ok(
    rain.steps.some(
      (s) => s.type === 'set_atmosphere' && s.weather === 'drizzle',
    ),
  );

  const hat = tryResolveLocalIntent('put on your hat', baseCtx);
  assert.ok(hat);
  assert.ok(
    hat.steps.some(
      (s) => s.type === 'change_appearance' && s.wearHat === true,
    ),
  );

  const note = tryResolveLocalIntent('leave a note saying hello mi', baseCtx);
  assert.ok(note);
  assert.equal(note.steps[0].type, 'write_mailbox_note');
  if (note.steps[0].type === 'write_mailbox_note') {
    assert.equal(note.steps[0].note, 'hello mi');
  }
});

test('local router interacts with existing toys and spawns missing ones', () => {
  const kickBall = tryResolveLocalIntent('kick the ball', baseCtx);
  assert.ok(kickBall);
  assert.equal(kickBall.steps[0].type, 'move_to');
  assert.equal(kickBall.steps[1].type, 'interact_prop');
  if (kickBall.steps[1].type === 'interact_prop') {
    assert.equal(kickBall.steps[1].propId, 'ball_welcome');
    assert.equal(kickBall.steps[1].interaction, 'kick');
  }

  const spawnMusic = tryResolveLocalIntent('bring out the music box', baseCtx);
  assert.ok(spawnMusic);
  assert.equal(spawnMusic.steps[0].type, 'spawn_prop');
  if (spawnMusic.steps[0].type === 'spawn_prop') {
    assert.equal(spawnMusic.steps[0].propKind, 'music_box');
  }
});

test('local router stamps templates and passes open-ended/creative prompts through to LLM', () => {
  const grid = tryResolveLocalIntent('set up a tic tac toe grid', baseCtx);
  assert.ok(grid);
  assert.equal(grid.steps[0].type, 'stamp_template');

  // Open-ended chat, creative drawing, game turns, and rule teaching MUST return null
  assert.equal(tryResolveLocalIntent('draw me a sleepy fox on the easel', baseCtx), null);
  assert.equal(tryResolveLocalIntent('let’s play tic-tac-toe on the floor. your move.', baseCtx), null);
  assert.equal(tryResolveLocalIntent('why do you think the paper world is so quiet?', baseCtx), null);
  assert.equal(tryResolveLocalIntent('remember that you cannot draw outside the lines', baseCtx), null);
  assert.equal(tryResolveLocalIntent('here, i made a small paper gift: ceramic frog', baseCtx), null);
});

test('parseSpatialQueryIntent does NOT hijack conversational look sentences away from LLM, while extractDirectionalGazeCue still captures the head turn', () => {
  const conv = "well look behind you, you can play the carousel then it won't be quiet anymore";
  assert.equal(isConversationalSpatialSentence(conv), true);
  assert.equal(parseSpatialQueryIntent(conv), null);
  assert.deepEqual(extractDirectionalGazeCue(conv), { direction: 'behind' });

  // Bare short spatial commands still resolve cleanly when no LLM is loaded
  assert.deepEqual(parseSpatialQueryIntent('look behind you'), {
    kind: 'what_is_near',
    direction: 'behind',
  });
  assert.deepEqual(parseSpatialQueryIntent("what's behind you?"), {
    kind: 'what_is_near',
    direction: 'behind',
  });
  // Drawing inspection still works cleanly
  const drawCheck = parseSpatialQueryIntent('look at what i drew on the easel');
  assert.equal(drawCheck?.kind, 'inspect_drawing');
});
