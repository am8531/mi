import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildCognitiveMessages,
  buildPlainTextCognitivePacket,
  COGNITIVE_ACTIONS,
  COGNITIVE_GBNF_GRAMMAR,
  COGNITIVE_JSON_SCHEMA,
  COGNITIVE_MOODS,
  COGNITIVE_TARGETS,
  cognitivePacketToExecutionPlan,
  computeMiSpeechBeatMs,
  formatDynamicStateHeader,
  formatPacketToCompactJson,
  formatSilentActionStageLine,
  mapCognitiveMoodToCompanion,
  normalizeMiVoiceReply,
  parseCognitiveJsonPacket,
  splitLeadingEllipsisBeat,
  stripDynamicStateHeader,
  stripThinkTags,
  YUMI_STATIC_SYSTEM_PROMPT,
} from './cognitiveJsonSchema';
import {
  isExplicitFarewell,
  isExplicitGreeting,
  MiEarsBrain,
  passesStrictOfflineIntentGate,
} from './miEarsBrain';
import { computeFallbackTextEmbedding } from './onnxSenses';

test('COGNITIVE_JSON_SCHEMA and GBNF grammar use compact keys (th, m, a, t, mem, r) with strict enums', () => {
  assert.deepEqual(COGNITIVE_JSON_SCHEMA.required, ['th', 'm', 'a', 't', 'mem', 'r']);
  assert.equal(COGNITIVE_JSON_SCHEMA.additionalProperties, false);

  for (const field of ['th', 'm', 'a', 't', 'mem', 'r']) {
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

test('parseCognitiveJsonPacket parses compact keys, legacy keys, fenced output, and true silence with action', () => {
  const compact = parseCognitiveJsonPacket(
    JSON.stringify({
      th: 'quiet by the bench',
      m: 'cozy',
      a: 'sit_on',
      t: 'bench',
      mem: 'user likes quiet bench sits',
      r: '...okay. sitting here too.',
    }),
  );
  assert.ok(compact);
  assert.equal(compact.thought, 'quiet by the bench');
  assert.equal(compact.mood, 'cozy');
  assert.equal(compact.action, 'sit_on');
  assert.equal(compact.target, 'bench');
  assert.equal(compact.memory, 'user likes quiet bench sits');
  assert.equal(compact.reply, '...okay. sitting here too.');

  const legacy = parseCognitiveJsonPacket(
    '<|im_start|>assistant\n```json\n{"thought":"ooh carousel","mood":"excited","action":"wind_carousel","target":"carousel","memory":null,"reply":"winding it."}\n```<|im_end|>',
  );
  assert.ok(legacy);
  assert.equal(legacy.mood, 'excited');
  assert.equal(legacy.action, 'wind_carousel');
  assert.equal(legacy.target, 'carousel');
  assert.equal(legacy.memory, '');
  assert.equal(legacy.reply, 'winding it.');

  // True silence allowed when action !== 'none'
  const silentWalk = parseCognitiveJsonPacket(
    JSON.stringify({
      th: 'just walking over quietly',
      m: 'curious',
      a: 'walk_to',
      t: 'carousel',
      mem: null,
      r: '',
    }),
  );
  assert.ok(silentWalk);
  assert.equal(silentWalk.reply, '');
  assert.equal(silentWalk.action, 'walk_to');
  assert.equal(silentWalk.target, 'carousel');

  const silentPlan = cognitivePacketToExecutionPlan(silentWalk, { allowWorldActions: true });
  assert.equal(silentPlan.reply, '');
  assert.equal(silentPlan.silentActionStageLine, 'mi walked over to the carousel');
  assert.equal(formatSilentActionStageLine('wind_carousel', 'carousel'), 'mi wound the wooden carousel');

  // Empty reply with action === 'none' is still rejected
  assert.equal(
    parseCognitiveJsonPacket(JSON.stringify({ th: '', m: 'neutral', a: 'none', t: null, mem: null, r: '' })),
    null,
  );
});

test('parseCognitiveJsonPacket clamps invalid enums and rejects malformed JSON', () => {
  const clamped = parseCognitiveJsonPacket(
    JSON.stringify({
      th: 'checking the board',
      m: 'grumpy',
      a: 'move_to',
      t: 'board',
      mem: 'none',
      r: 'walking over to the easel.',
    }),
  );
  assert.ok(clamped);
  assert.equal(clamped.mood, 'pouty');
  assert.equal(clamped.action, 'walk_to');
  assert.equal(clamped.target, 'easel');
  assert.equal(clamped.memory, '');

  assert.equal(parseCognitiveJsonPacket('not json at all'), null);
  assert.equal(parseCognitiveJsonPacket('{broken json'), null);
});

test('Static KV-cached system prompt + 1-line [Right now: ...] header only on current user turn', () => {
  const msgs = buildCognitiveMessages({
    verifiedFact: 'Standing near the bench.',
    near: 'bench',
    mood: 'curious',
    sees: 'carousel',
    recalled: 'user likes twilight',
    surprisePct: 18,
    returnNote: 'user returned after 15m',
    userMessage: 'hey mi',
    mode: 'chat',
    recentExchanges: [
      {
        user: '[Right now: near easel | mood cozy]\ndo you like drawing?',
        assistant: 'yeah. mostly quiet things.',
      },
    ],
  });

  // System prompt is 100% verbatim static YUMI_STATIC_SYSTEM_PROMPT
  assert.equal(msgs[0].role, 'system');
  assert.equal(msgs[0].content, YUMI_STATIC_SYSTEM_PROMPT);

  // Prior history user turn has [Right now: ...] stripped
  assert.equal(msgs[1].role, 'user');
  assert.equal(msgs[1].content, 'do you like drawing?');

  // Current user turn starts with 1-line [Right now: ...] header
  const currentUser = msgs[msgs.length - 1];
  assert.equal(currentUser.role, 'user');
  assert.ok(currentUser.content.startsWith('[Right now: '));
  assert.match(currentUser.content, /near bench/);
  assert.match(currentUser.content, /sees: carousel/);
  assert.match(currentUser.content, /user returned after 15m/);
  assert.ok(currentUser.content.endsWith('\nhey mi'));

  assert.equal(
    stripDynamicStateHeader('[Right now: near bench, mood cozy]\nhello there'),
    'hello there',
  );

  const header = formatDynamicStateHeader({
    near: 'tree',
    mood: 'cozy',
    surprisePct: 45,
    changeDelta: 'change: rain started',
    workingMemory: 'user:Sam, game:tic-tac-toe',
  });
  assert.equal(
    header,
    '[Right now: near tree, mood cozy, surprise: 45%, change: rain started, note: user:Sam, game:tic-tac-toe]',
  );
});

test('Yumi pacing helpers, ellipsis beat split, and voice normalization work cleanly', () => {
  assert.equal(computeMiSpeechBeatMs('yeah, okay.', 'neutral'), 380);
  assert.equal(computeMiSpeechBeatMs('...oh. hi.', 'neutral'), 760);
  assert.equal(computeMiSpeechBeatMs('maybe later.', 'sleepy'), 760);
  assert.equal(computeMiSpeechBeatMs('fine.', 'annoyed'), 760);

  assert.deepEqual(splitLeadingEllipsisBeat('...oh. you came back.'), {
    hasLeadingEllipsis: true,
    ellipsisPrefix: '...',
    restText: 'oh. you came back.',
    fullText: '...oh. you came back.',
  });
  assert.deepEqual(splitLeadingEllipsisBeat('...'), {
    hasLeadingEllipsis: false,
    ellipsisPrefix: '',
    restText: '...',
    fullText: '...',
  });
  assert.deepEqual(splitLeadingEllipsisBeat('hi.'), {
    hasLeadingEllipsis: false,
    ellipsisPrefix: '',
    restText: 'hi.',
    fullText: 'hi.',
  });

  assert.equal(normalizeMiVoiceReply('*walks to easel* Here is API'), 'here is API');
  assert.equal(normalizeMiVoiceReply('...quiet today.'), '...quiet today.');
  assert.equal(
    formatPacketToCompactJson({
      thought: 'hmm',
      mood: 'cozy',
      action: 'none',
      target: 'none',
      memory: '',
      reply: 'still here.',
    }),
    '{"th":"hmm","m":"cozy","a":"none","t":"none","mem":"","r":"still here."}',
  );
});

test('cognitivePacketToExecutionPlan maps all actions cleanly to 3D steps and memory hooks', () => {
  const walkPlan = cognitivePacketToExecutionPlan({
    thought: 'going to the garden',
    mood: 'excited',
    action: 'walk_to',
    target: 'garden',
    memory: 'user loves flowers',
    reply: 'heading to the garden.',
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
    reply: 'winding it.',
  });
  assert.equal(carouselPlan.windCarousel, true);

  const notePlan = cognitivePacketToExecutionPlan({
    thought: 'tucking a note away',
    mood: 'shy',
    action: 'write_note',
    target: 'mailbox',
    memory: 'meet by the tree',
    reply: 'left a note.',
  });
  assert.equal(notePlan.diaryNoteToAdd, 'meet by the tree');
  assert.deepEqual(notePlan.stepsBeforeSpeak, [
    { type: 'write_mailbox_note', note: 'meet by the tree' },
  ]);

  const ballPlan = cognitivePacketToExecutionPlan({
    thought: 'ball',
    mood: 'excited',
    action: 'play_ball',
    target: 'ball',
    memory: '',
    reply: 'here.',
  });
  assert.equal(ballPlan.playBall, true);

  assert.deepEqual(mapCognitiveMoodToCompanion('pouty'), { mood: 'annoyed', gesture: 'none' });
  assert.deepEqual(mapCognitiveMoodToCompanion('sleepy'), { mood: 'sleepy', gesture: 'none' });
});

test('stripThinkTags and buildPlainTextCognitivePacket handle LFM3 reasoning & plain fallback', () => {
  assert.equal(stripThinkTags('<think>hmm let me think</think>hello.'), 'hello.');
  assert.equal(stripThinkTags('<think>unclosed reasoning'), '');

  const plain = buildPlainTextCognitivePacket(
    '<think>hmm</think> i like twilight when the lights come on.',
    'happy',
  );
  assert.ok(plain);
  assert.equal(plain.action, 'none');
  assert.equal(plain.target, 'none');
  assert.equal(plain.mood, 'happy');
  assert.match(plain.reply, /twilight/i);
});

test('offline farewell guard, explicit greeting check, and strict >=0.76 + >=0.08 margin gate prevent chat hijacking', () => {
  assert.equal(isExplicitGreeting('hi mi!'), true);
  assert.equal(isExplicitGreeting('Good morning Mi'), true);
  assert.equal(isExplicitFarewell('hi mi!'), false);
  assert.equal(isExplicitFarewell('do you like night or day'), false);
  assert.equal(isExplicitFarewell('bye mi, see you later!'), true);
  assert.equal(isExplicitFarewell('good night mi'), true);

  const ears = new MiEarsBrain();
  for (const phrase of ['hi mi!', 'do you like night or day', 'what is your favorite color?']) {
    const emb = computeFallbackTextEmbedding(phrase);
    const pulse = ears.analyzeSentiment(phrase, emb);
    assert.notEqual(pulse.dominantSentiment, 'farewell', `"${phrase}" must not trigger farewell`);
  }
  const byePulse = ears.analyzeSentiment(
    'bye mi, gotta go!',
    computeFallbackTextEmbedding('bye mi, gotta go!'),
  );
  assert.equal(byePulse.dominantSentiment, 'farewell');

  assert.equal(
    passesStrictOfflineIntentGate({
      intent: 'landmark_lamp',
      confidence: 0.82,
      margin: 0.12,
      matchedTaughtPhrase: null,
    }),
    true,
  );
  assert.equal(
    passesStrictOfflineIntentGate({
      intent: 'landmark_lamp',
      confidence: 0.74,
      margin: 0.14,
      matchedTaughtPhrase: null,
    }),
    false,
  );
  assert.equal(
    passesStrictOfflineIntentGate({
      intent: 'landmark_lamp',
      confidence: 0.84,
      margin: 0.05,
      matchedTaughtPhrase: null,
    }),
    false,
  );
  assert.equal(
    passesStrictOfflineIntentGate({
      intent: 'open_conversation',
      confidence: 0.99,
      margin: 0.5,
      matchedTaughtPhrase: null,
    }),
    false,
  );
  assert.equal(
    passesStrictOfflineIntentGate({
      intent: 'landmark_lamp',
      confidence: 0.6,
      margin: 0.02,
      matchedTaughtPhrase: 'lights up!',
    }),
    true,
  );
});
