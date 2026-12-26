import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  BUILT_IN_PROMPT_PRESETS,
  composeEffectiveSystemPrompt,
  miPromptConfig,
  PROJECT_CAROUSEL_WORLD_LINE,
  sanitizeMiPromptConfig,
  sanitizeSamplingConfig,
} from './miPromptConfig';
import {
  buildLiteRtChatPrompts,
  isRepetitiveAssistantReply,
  parseLiteRtLlmReply,
} from './miLiteRtLlmBridge';
import { buildSensoryWorldPacket } from './miSensoryContext';
import { buildChatCompletionsRequestBody } from './miLlamaServerBridge';

test('miPromptConfig defaults to quiet_yumi and switches across all 4 built-in presets cleanly', () => {
  miPromptConfig.resetAllIncludingPresets();
  const def = miPromptConfig.getConfig();
  assert.equal(BUILT_IN_PROMPT_PRESETS.length, 4);
  assert.equal(def.activePresetId, 'quiet_yumi');
  assert.equal(def.sampling.temperature, 0.82);
  assert.equal(def.sampling.topP, 0.94);
  assert.equal(def.sampling.topK, 48);
  assert.equal(def.sampling.minP, 0.06);
  assert.equal(def.sampling.repeatPenalty, 1.15);
  assert.equal(def.sampling.maxTokens, 140);
  assert.equal(def.sampling.seed, -1);
  assert.equal(def.context.includeSky, false);
  assert.equal(def.context.historyTurns, 5);
  assert.equal(def.prompts.outputMode, 'directives_3line');

  assert.equal(miPromptConfig.loadPreset('cheeky_game_partner'), true);
  assert.equal(miPromptConfig.getConfig().sampling.temperature, 0.78);
  assert.match(miPromptConfig.getConfig().prompts.systemPrompt, /20 Questions/i);

  assert.equal(miPromptConfig.loadPreset('gentle_default'), true);
  assert.equal(miPromptConfig.getConfig().context.includeSky, true);

  assert.equal(miPromptConfig.loadPreset('freeform_chat'), true);
  const free = miPromptConfig.getConfig();
  assert.equal(free.prompts.outputMode, 'freeform');
  assert.equal(free.sampling.temperature, 0.85);
  assert.equal(free.context.actionGuardEnabled, false);

  const freeSys = composeEffectiveSystemPrompt(free.prompts);
  assert.doesNotMatch(freeSys, /EXPR:\s*</);
  assert.doesNotMatch(freeSys, /ACTION:\s*</);

  miPromptConfig.resetAllIncludingPresets();
});

test('miPromptConfig custom preset save, reload, and delete lifecycle works and protects built-ins', () => {
  miPromptConfig.resetAllIncludingPresets();
  miPromptConfig.updateSampling({ temperature: 1.05, seed: 1234 });
  miPromptConfig.updatePrompts({ authorsNote: 'keep answers very dry and concise.' });

  const saved = miPromptConfig.saveCustomPreset('Dry Sketchbook Mi', 'Custom test preset');
  assert.equal(saved.name, 'Dry Sketchbook Mi');
  assert.equal(miPromptConfig.getConfig().activePresetId, saved.id);
  assert.equal(miPromptConfig.getConfig().customPresets.length, 1);

  // Switch away, then load custom preset back
  miPromptConfig.loadPreset('gentle_default');
  assert.equal(miPromptConfig.getConfig().prompts.authorsNote, '');
  assert.equal(miPromptConfig.loadPreset(saved.id), true);
  assert.equal(miPromptConfig.getConfig().sampling.temperature, 1.05);
  assert.equal(miPromptConfig.getConfig().sampling.seed, 1234);
  assert.equal(miPromptConfig.getConfig().prompts.authorsNote, 'keep answers very dry and concise.');

  // Cannot delete built-in preset
  assert.equal(miPromptConfig.deleteCustomPreset('quiet_yumi'), false);
  // Deleting custom preset removes it cleanly
  assert.equal(miPromptConfig.deleteCustomPreset(saved.id), true);
  assert.equal(miPromptConfig.getConfig().customPresets.length, 0);
  miPromptConfig.resetAllIncludingPresets();
});

test('miPromptConfig JSON export/import validation and sampling parameter clamping work safely', () => {
  miPromptConfig.resetAllIncludingPresets();

  const clamped = sanitizeSamplingConfig({
    temperature: 9.5,
    topP: 0.001,
    topK: 999,
    minP: -0.4,
    repeatPenalty: 2.8,
    maxTokens: 12,
    seed: -55,
  });
  assert.equal(clamped.temperature, 2.0);
  assert.equal(clamped.topP, 0.05);
  assert.equal(clamped.topK, 128);
  assert.equal(clamped.minP, 0.0);
  assert.equal(clamped.repeatPenalty, 1.5);
  assert.equal(clamped.maxTokens, 32);
  assert.equal(clamped.seed, -1);

  miPromptConfig.updateSampling({ temperature: 0.65, topK: 64, seed: 777 });
  miPromptConfig.updateContext({ includeSky: true, historyTurns: 4 });
  const exported = miPromptConfig.exportConfigJson();

  miPromptConfig.resetAllIncludingPresets();
  assert.equal(miPromptConfig.getConfig().sampling.seed, -1);

  const okRes = miPromptConfig.importConfigJson(exported);
  assert.equal(okRes.ok, true);
  assert.equal(miPromptConfig.getConfig().sampling.temperature, 0.65);
  assert.equal(miPromptConfig.getConfig().sampling.topK, 64);
  assert.equal(miPromptConfig.getConfig().sampling.seed, 777);
  assert.equal(miPromptConfig.getConfig().context.includeSky, true);
  assert.equal(miPromptConfig.getConfig().context.historyTurns, 4);

  // Reject malformed / empty JSON
  assert.equal(miPromptConfig.importConfigJson('').ok, false);
  assert.equal(miPromptConfig.importConfigJson('{broken').ok, false);
  assert.equal(miPromptConfig.importConfigJson('{"unrelated": 1}').ok, false);

  // llama.cpp request payload forwards top_k and omits seed when < 0
  const bodyRandomSeed = buildChatCompletionsRequestBody(
    [{ role: 'user', content: 'hi' }],
    { topK: 48, seed: -1 },
  );
  assert.equal(bodyRandomSeed.top_k, 48);
  assert.equal('seed' in bodyRandomSeed, false);

  const bodyFixedSeed = buildChatCompletionsRequestBody(
    [{ role: 'user', content: 'hi' }],
    { topK: 48, seed: 1337 },
  );
  assert.equal(bodyFixedSeed.top_k, 48);
  assert.equal(bodyFixedSeed.seed, 1337);

  miPromptConfig.resetAllIncludingPresets();
});

test('includeSky: false omits Sky unless user asks about sky/weather, and authorsNote injects right before User:', () => {
  miPromptConfig.resetAllIncludingPresets();

  const basePacketInput = {
    skyPhase: 'bright daylight',
    miActivity: 'standing_idle',
    nearbyPropsWithin5m: ['wooden easel'],
    avatar: { present: true, distanceM: 2.0, posture: 'standing' as const, recentGesture: null },
    recalledMemories: ['we sketched a star together'],
    recentSensoryEvents: [],
    drives: { energy: 0.65, warmth: 0.7 },
  };

  // Default quiet_yumi has includeSky: false -> Sky line omitted on casual chat
  const noSky = buildSensoryWorldPacket({
    ...basePacketInput,
    userMessage: 'how are you feeling?',
  });
  assert.doesNotMatch(noSky.text, /^Sky:/m);

  // Asking about weather/sky surfaces Sky line even when includeSky is false
  const askedSky = buildSensoryWorldPacket({
    ...basePacketInput,
    userMessage: 'is it raining outside right now?',
  });
  assert.match(askedSky.text, /Sky: bright daylight/);

  // Context toggles omit Mood / Memories / Nearby Props when toggled off
  const stripped = buildSensoryWorldPacket({
    ...basePacketInput,
    includeSky: false,
    includeNearbyProps: false,
    includeMood: false,
    includeMemories: false,
  });
  assert.doesNotMatch(stripped.text, /wooden easel|Mood:|Remembered:/);

  // authorsNote injects [NOTE] right before User: and historyTurns limits exchanges
  miPromptConfig.updatePrompts({
    authorsNote: 'be playfully brief and stay grounded.',
  });
  miPromptConfig.updateContext({ historyTurns: 2 });

  const built = buildLiteRtChatPrompts({
    mode: 'chat',
    sensoryPacket: noSky.text,
    verifiedFact: '',
    recentExchanges: [
      { user: 'msg 1', assistant: 'rep 1' },
      { user: 'msg 2', assistant: 'rep 2' },
      { user: 'msg 3', assistant: 'rep 3' },
    ],
    userMessage: 'what are you up to?',
  });
  assert.doesNotMatch(built.userPrompt, /msg 1/);
  assert.match(built.userPrompt, /msg 2/);
  assert.match(built.userPrompt, /msg 3/);
  assert.match(
    built.userPrompt,
    /\[NOTE\]\nbe playfully brief and stay grounded\.\n\nUser: what are you up to\?$/,
  );

  // inspect mode STILL isolates [VERIFIED FACT] without [NOTE] or ambient noise
  const inspectBuilt = buildLiteRtChatPrompts({
    mode: 'inspect',
    sensoryPacket: noSky.text,
    verifiedFact: 'The drawing board is blank.',
    userMessage: 'what is on the board?',
  });
  assert.doesNotMatch(inspectBuilt.userPrompt, /\[NOTE\]|\[LIVE SCENE\]/);
  assert.match(inspectBuilt.userPrompt, /^\[VERIFIED FACT\]\nThe drawing board is blank\./);

  // actionGuardEnabled: false respects raw sit_together without downgrading
  miPromptConfig.updateContext({ actionGuardEnabled: false });
  const unguarded = parseLiteRtLlmReply(
    'EXPR: gentle_smile\nACTION: sit_together\nSAY: feeling calm.',
    'cozy',
    'how are you?',
  );
  assert.equal(unguarded?.directiveIntent, 'sit_together');

  miPromptConfig.resetAllIncludingPresets();
});

test('MiLiteRtLlmPlugin.java plumbs topK, topP, temperature, and random/fixed seed in generateOneShot', () => {
  const javaPath = path.resolve(process.cwd(), 'native/android/MiLiteRtLlmPlugin.java');
  const src = fs.readFileSync(javaPath, 'utf8');
  assert.match(src, /buildConversationConfig\(\s*String systemPrompt,\s*int topK,\s*float topP,\s*float temperature,\s*int seed\s*\)/);
  assert.match(src, /new SamplerConfig\(safeTopK,\s*safeTopP,\s*safeTemp,\s*safeSeed\)/);
  assert.match(src, /new java\.util\.Random\(\)\.nextInt\(Integer\.MAX_VALUE - 1\) \+ 1/);
  assert.match(src, /call\.getInt\("topK",\s*40\)/);
  assert.match(src, /call\.getFloat\("topP",\s*0\.95f\)/);
  assert.match(src, /call\.getInt\("seed",\s*-1\)/);
});

test('S25 Ultra log regressions: carousel routing, anti-stuck-shy, repetition detection, and legacy prompt migration', () => {
  miPromptConfig.resetAllIncludingPresets();

  // 1. Legacy persisted quiet_yumi config auto-migrates off Legacy Meadow props (puddle/chimes)
  const migrated = sanitizeMiPromptConfig({
    version: 1,
    activePresetId: 'quiet_yumi',
    prompts: {
      systemPrompt:
        'You are Mi, a small quiet girl living in a white sketchbook meadow with a bench, easel, wooden carousel, mailbox, ball, puddle, gazebo, garden, chimes, and tree.',
      exampleDialogue: 'Example 1:\nUser: hi\nEXPR: shy',
      outputMode: 'directives_3line',
      authorsNote: '',
    },
    sampling: { temperature: 0.75, topP: 0.92, topK: 40, repeatPenalty: 1.12 },
  });
  assert.match(migrated.prompts.systemPrompt, /mini carousel/);
  assert.doesNotMatch(migrated.prompts.systemPrompt, /puddle, gazebo, garden, chimes/);

  // 2. composeEffectiveSystemPrompt adapts Legacy Meadow line when carouselMode is true
  const adapted = composeEffectiveSystemPrompt(
    {
      systemPrompt:
        'You are Mi, a small quiet person living in a white sketchbook meadow with a bench, easel, wooden carousel, mailbox, ball, puddle, gazebo, garden, chimes, and tree.\nSpeak gently.',
      exampleDialogue: '',
      outputMode: 'directives_3line',
      authorsNote: '',
    },
    { carouselMode: true },
  );
  assert.ok(adapted.includes(PROJECT_CAROUSEL_WORLD_LINE));
  assert.ok(adapted.includes('visit_carousel'));

  // 3. ACTION: look_at_carousel maps to visit_carousel and stray play_ball on carousel chat upgrades to visit_carousel
  const lookCarousel = parseLiteRtLlmReply(
    'EXPR: curious\nACTION: look_at_carousel\nSAY: it spins slowly. maybe that will change things a little.',
    'curious',
    'look at the carousel',
  );
  assert.equal(lookCarousel?.directiveIntent, 'visit_carousel');

  const misroutedBall = parseLiteRtLlmReply(
    'EXPR: shy\nACTION: play_ball\nSAY: it spins slow. maybe we can wind the carousel.',
    'curious',
    'can you play the carousel music?',
  );
  assert.equal(misroutedBall?.directiveIntent, 'visit_carousel');

  // 4. Degenerate EXPR: shy on non-shy mood without shy cues refines to mood/dialogue expression
  const stuckShy = parseLiteRtLlmReply(
    'EXPR: shy\nACTION: none\nSAY: the light is soft now. i can draw at the easel.',
    'happy',
    'want to draw something?',
  );
  assert.notEqual(stuckShy?.directiveExpr, 'shy_avert');

  // Genuine shy compliment still allows shy_avert
  const genuineShy = parseLiteRtLlmReply(
    'EXPR: shy\nACTION: none\nSAY: ...stop calling me cute.',
    'happy',
    'you are so cute mi',
  );
  assert.equal(genuineShy?.directiveExpr, 'shy_avert');

  // 5. Repetition detector catches S25 Ultra 2B NPU echo loops
  assert.equal(
    isRepetitiveAssistantReply(
      'it just feels too much to touch. i watch it spin. i wish i could just stay still.',
      [
        {
          user: 'try spinning it',
          assistant: 'it just feels too much to touch. i watch it spin.',
        },
      ],
    ),
    true,
  );
  assert.equal(
    isRepetitiveAssistantReply('sure, let me wind up the carousel and listen for a minute.', [
      {
        user: 'how are you?',
        assistant: 'pretty calm today, just watching the shadows.',
      },
    ]),
    false,
  );

  // 6. buildLiteRtChatPrompts deduplicates echoing assistant turns & strips legacy meadow memories
  const dedupBuilt = buildLiteRtChatPrompts({
    mode: 'chat',
    sensoryPacket: '[LIVE SCENE]\nYou are currently: standing idle.',
    verifiedFact: '',
    recentExchanges: [
      { user: 'try it', assistant: 'it just feels too much to touch. i watch it spin.' },
      { user: 'come on', assistant: 'it just feels too much to touch. i watch it spin. i wish i could stay still.' },
      { user: 'lets draw', assistant: 'okay, heading to the easel now.' },
    ],
    userMessage: 'what will you draw?',
  });
  const touchMatches = dedupBuilt.userPrompt.match(/feels too much to touch/gi) ?? [];
  assert.equal(touchMatches.length, 1);

  // 7. Refusing a draw request does NOT force draw_ground
  const refusedDraw = parseLiteRtLlmReply(
    "EXPR: pouty\nACTION: none\nSAY: smiling feels a bit forced right now. i'll just keep watching.",
    'curious',
    'can you draw something funny?',
  );
  assert.equal(refusedDraw?.directiveIntent, 'none');

  // 8. Agreeing to water flowers routes to water_flowers
  const waterAgree = parseLiteRtLlmReply(
    "EXPR: happy\nACTION: none\nSAY: the colors look thirsty. i'll check on those crayon flowers for you.",
    'curious',
    'i think they do, go water them',
  );
  assert.equal(waterAgree?.directiveIntent, 'water_flowers');

  // 9. Degenerate EXPR: wistful during lively chat does NOT lock into lonely_wistful or mood=sleepy
  const antiMope = parseLiteRtLlmReply(
    "EXPR: wistful\nACTION: none\nSAY: a question game sounds fun, is it alive?",
    'curious',
    "let's play question game",
  );
  assert.notEqual(antiMope?.directiveExpr, 'lonely_wistful');
  assert.notEqual(antiMope?.mood, 'sleepy');

  // 10. Active user chat NEVER emits "missing company" in [LIVE SCENE] and includes snow/sceneFacts
  const activeScene = buildSensoryWorldPacket({
    skyPhase: 'bright white winter sky with soft snow gently falling',
    sceneFacts: 'soft snow is falling from the sky',
    miActivity: 'standing_idle',
    nearbyPropsWithin5m: ['three shell cups'],
    avatar: { present: false, distanceM: null, posture: 'standing', recentGesture: null },
    recalledMemories: [],
    recentSensoryEvents: [],
    drives: { energy: 0.75, warmth: 0.6, loneliness: 0.92, curiosity: 0.6 },
    userMessage: 'no, the snow',
    excludeLegacyMeadow: true,
  });
  assert.doesNotMatch(activeScene.text, /missing company/i);
  assert.match(activeScene.text, /your friend is right here talking with you/i);
  assert.match(activeScene.text, /Sky: bright white winter sky with soft snow gently falling/i);
  assert.match(activeScene.text, /Around you: soft snow is falling from the sky/i);
  assert.match(activeScene.text, /white sketchbook disc/i);

  // 11. NPU token budget trimmer keeps prompt compact by trimming oldest long history turns while keeping latest 2
  const longHistory = Array.from({ length: 6 }, (_, i) => ({
    user: `turn ${i + 1} `.padEnd(180, 'a'),
    assistant: `reply ${i + 1} `.padEnd(180, 'b'),
  }));
  const budgetBuilt = buildLiteRtChatPrompts({
    mode: 'chat',
    sensoryPacket: activeScene.text,
    verifiedFact: '',
    recentExchanges: longHistory,
    userMessage: 'next question!',
  });
  assert.match(budgetBuilt.userPrompt, /turn 6/);
  assert.match(budgetBuilt.userPrompt, /turn 5/);
  assert.doesNotMatch(budgetBuilt.userPrompt, /turn 1 /);

  miPromptConfig.resetAllIncludingPresets();
});
