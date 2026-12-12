import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildCognitiveMessages,
  COGNITIVE_ACTIONS,
  COGNITIVE_GBNF_GRAMMAR,
  COGNITIVE_JSON_SCHEMA,
  COGNITIVE_MOODS,
  COGNITIVE_TARGETS,
  cognitivePacketToExecutionPlan,
  mapCognitiveMoodToCompanion,
  parseCognitiveJsonPacket,
} from './cognitiveJsonSchema';

test('COGNITIVE_JSON_SCHEMA and GBNF grammar include all required 6 fields and enums', () => {
  assert.deepEqual(COGNITIVE_JSON_SCHEMA.required, [
    'thought',
    'mood',
    'action',
    'target',
    'memory',
    'reply',
  ]);
  assert.equal(COGNITIVE_JSON_SCHEMA.additionalProperties, false);

  for (const field of ['thought', 'mood', 'action', 'target', 'memory', 'reply']) {
    assert.ok(COGNITIVE_GBNF_GRAMMAR.includes(`\\"${field}\\"`), `GBNF missing key ${field}`);
  }
  for (const mood of COGNITIVE_MOODS) {
    assert.ok(COGNITIVE_GBNF_GRAMMAR.includes(`\\"${mood}\\"`), `GBNF missing mood ${mood}`);
  }
  for (const action of COGNITIVE_ACTIONS) {
    assert.ok(COGNITIVE_GBNF_GRAMMAR.includes(`\\"${action}\\"`), `GBNF missing action ${action}`);
  }
  for (const target of COGNITIVE_TARGETS) {
    assert.ok(COGNITIVE_GBNF_GRAMMAR.includes(`\\"${target}\\"`), `GBNF missing target ${target}`);
  }
});

test('parseCognitiveJsonPacket parses clean, fenced, and special-token wrapped JSON', () => {
  const valid = parseCognitiveJsonPacket(
    JSON.stringify({
      thought: 'oh, they want to sit together by the bench',
      mood: 'cozy',
      action: 'sit_on',
      target: 'bench',
      memory: 'user likes cozy bench chats',
      reply: 'sure! let me hop onto the bench with you.',
    }),
  );
  assert.ok(valid);
  assert.equal(valid.thought, 'oh, they want to sit together by the bench');
  assert.equal(valid.mood, 'cozy');
  assert.equal(valid.action, 'sit_on');
  assert.equal(valid.target, 'bench');
  assert.equal(valid.memory, 'user likes cozy bench chats');
  assert.equal(valid.reply, 'sure! let me hop onto the bench with you.');

  const fenced = parseCognitiveJsonPacket(
    '<|im_start|>assistant\n```json\n{"thought":"ooh carousel!","mood":"excited","action":"wind_carousel","target":"carousel","memory":"","reply":"winding up the striped carousel now!"}\n```<|im_end|>',
  );
  assert.ok(fenced);
  assert.equal(fenced.mood, 'excited');
  assert.equal(fenced.action, 'wind_carousel');
  assert.equal(fenced.target, 'carousel');
  assert.equal(fenced.memory, '');
  assert.equal(fenced.reply, 'winding up the striped carousel now!');
});

test('parseCognitiveJsonPacket clamps invalid enums and returns null on malformed/empty JSON', () => {
  const clamped = parseCognitiveJsonPacket(
    JSON.stringify({
      thought: 'checking the board',
      mood: 'grumpy',
      action: 'move_to',
      target: 'board',
      memory: 'none',
      reply: 'walking over to look at the board!',
    }),
  );
  assert.ok(clamped);
  assert.equal(clamped.mood, 'pouty');
  assert.equal(clamped.action, 'walk_to');
  assert.equal(clamped.target, 'easel');
  assert.equal(clamped.memory, '');

  assert.equal(parseCognitiveJsonPacket('not json at all'), null);
  assert.equal(parseCognitiveJsonPacket('{"thought":"x","reply":""}'), null);
  assert.equal(parseCognitiveJsonPacket('{broken json'), null);
});

test('cognitivePacketToExecutionPlan maps all actions cleanly to 3D steps and memory hooks', () => {
  const walkPlan = cognitivePacketToExecutionPlan({
    thought: 'going to the garden',
    mood: 'excited',
    action: 'walk_to',
    target: 'garden',
    memory: 'user loves flowers',
    reply: 'heading to the flower garden!',
  });
  assert.equal(walkPlan.mood, 'happy');
  assert.equal(walkPlan.gesture, 'hop');
  assert.equal(walkPlan.memoryToAdd, 'user loves flowers');
  assert.deepEqual(walkPlan.stepsBeforeSpeak, [
    { type: 'move_to', target: 'garden' },
    { type: 'look_at', target: 'garden', ms: 600 },
  ]);

  const carouselPlan = cognitivePacketToExecutionPlan({
    thought: 'music time',
    mood: 'happy',
    action: 'wind_carousel',
    target: 'carousel',
    memory: '',
    reply: 'winding the little carousel!',
  });
  assert.equal(carouselPlan.windCarousel, true);

  const notePlan = cognitivePacketToExecutionPlan({
    thought: 'tucking a note away',
    mood: 'shy',
    action: 'write_note',
    target: 'mailbox',
    memory: 'meet by the sakura tree',
    reply: 'left a little note in the mailbox!',
  });
  assert.equal(notePlan.diaryNoteToAdd, 'meet by the sakura tree');
  assert.deepEqual(notePlan.stepsBeforeSpeak, [
    { type: 'write_mailbox_note', note: 'meet by the sakura tree' },
  ]);

  const ballPlan = cognitivePacketToExecutionPlan({
    thought: 'bouncy ball!',
    mood: 'excited',
    action: 'play_ball',
    target: 'ball',
    memory: '',
    reply: 'boop! kicking the ball!',
  });
  assert.equal(ballPlan.playBall, true);

  const inspectDisabled = cognitivePacketToExecutionPlan(
    {
      thought: 'looking at easel',
      mood: 'curious',
      action: 'walk_to',
      target: 'easel',
      memory: '',
      reply: 'the board has a heart!',
    },
    { allowWorldActions: false },
  );
  assert.equal(inspectDisabled.stepsBeforeSpeak.length, 0);
});

test('mapCognitiveMoodToCompanion and buildCognitiveMessages work cleanly', () => {
  assert.deepEqual(mapCognitiveMoodToCompanion('pouty'), { mood: 'annoyed', gesture: 'none' });
  assert.deepEqual(mapCognitiveMoodToCompanion('sleepy'), { mood: 'sleepy', gesture: 'none' });

  const inspectMsgs = buildCognitiveMessages({
    verifiedFact: 'The drawing board has a heart.',
    userMessage: 'what is on the board?',
    mode: 'inspect',
    recentExchanges: [{ user: 'hi', assistant: 'hello!' }],
  });
  assert.equal(inspectMsgs.length, 2); // 0 history in inspect mode

  const chatMsgs = buildCognitiveMessages({
    verifiedFact: 'Standing near the bench.',
    userMessage: 'how are you?',
    mode: 'chat',
    recentExchanges: [{ user: 'hi', assistant: 'hello!' }],
  });
  assert.equal(chatMsgs.length, 4); // system + 1 prior exchange + current user
});
