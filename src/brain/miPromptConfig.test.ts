import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  BUILT_IN_PROMPT_PRESETS,
  composeEffectiveSystemPrompt,
  miPromptConfig,
  sanitizeSamplingConfig,
} from './miPromptConfig';
import { buildLiteRtChatPrompts, parseLiteRtLlmReply } from './miLiteRtLlmBridge';
import { buildSensoryWorldPacket } from './miSensoryContext';
import { buildChatCompletionsRequestBody } from './miLlamaServerBridge';

test('miPromptConfig defaults to quiet_yumi and switches across all 3 built-in presets cleanly', () => {
  miPromptConfig.resetAllIncludingPresets();
  const def = miPromptConfig.getConfig();
  assert.equal(BUILT_IN_PROMPT_PRESETS.length, 3);
  assert.equal(def.activePresetId, 'quiet_yumi');
  assert.equal(def.sampling.temperature, 0.75);
  assert.equal(def.sampling.topP, 0.92);
  assert.equal(def.sampling.topK, 40);
  assert.equal(def.sampling.minP, 0.06);
  assert.equal(def.sampling.repeatPenalty, 1.12);
  assert.equal(def.sampling.maxTokens, 140);
  assert.equal(def.sampling.seed, -1);
  assert.equal(def.context.includeSky, false);
  assert.equal(def.context.historyTurns, 6);
  assert.equal(def.prompts.outputMode, 'directives_3line');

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
