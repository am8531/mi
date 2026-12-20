import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildChatCompletionsRequestBody,
  LLAMA_LLM_PORT,
  parseChatCompletionsResponse,
} from './miLlamaServerBridge';
import {
  buildLiteRtChatPrompts,
  buildLiteRtPromptFromMessages,
  formatLiteRtLlmLabel,
  formatSlot1AcceleratorBadge,
  isLiteRtLlmFilename,
  isQualcommNpuLiteRtFilename,
  LITERT_LLM_CATALOG,
  normalizeLiteRtLlmBackend,
  normalizeSlot1ActiveBackend,
  normalizeSlot1EngineMode,
  parseLiteRtLlmReply,
  resolveLiteRtDownloadAuthToken,
} from './miLiteRtLlmBridge';
import {
  buildHfGgufUrl,
  formatGgufProgress,
  formatGgufSize,
  formatNativeModelBadgeName,
  getRecommendedNativeThreads,
  miNativeLlm,
  NATIVE_GGUF_MODELS,
  stripFileUriScheme,
} from './miNativeLlm';

test('NATIVE_GGUF_MODELS contains all 6 verified Slot 1 Android APK GGUF entries with byte floors and thinking flags', () => {
  assert.equal(NATIVE_GGUF_MODELS.length, 6);

  const byId = Object.fromEntries(NATIVE_GGUF_MODELS.map((m) => [m.id, m]));

  assert.equal(byId.lfm3_1_7b.filename, 'LFM3-1.7B-Q4_K_M.gguf');
  assert.equal(byId.lfm3_1_7b.supportsThinking, true);
  assert.ok(byId.lfm3_1_7b.minBytes >= 900 * 1024 * 1024);

  assert.equal(byId.gemma3_1b.filename, 'gemma-3-1b-it-Q4_K_M.gguf');
  assert.equal(byId.gemma3_1b.supportsThinking, false);
  assert.ok(byId.gemma3_1b.minBytes >= 650 * 1024 * 1024);

  assert.equal(byId.llama32_3b.filename, 'Llama-3.2-3B-Instruct-Q4_K_M.gguf');
  assert.equal(byId.llama32_3b.supportsThinking, false);
  assert.ok(byId.llama32_3b.minBytes >= 1800 * 1024 * 1024);

  assert.equal(byId.gemma4_e2b.filename, 'gemma-4-E2B-it-Q4_K_M.gguf');
  assert.equal(byId.gemma4_e2b.supportsThinking, true);
  assert.ok(byId.gemma4_e2b.minBytes >= 2500 * 1024 * 1024);

  assert.equal(byId.lfm25_1_2b.filename, 'LFM2.5-1.2B-Instruct-Q4_K_M.gguf');
  assert.equal(byId.lfm25_1_2b.supportsThinking, false);

  assert.equal(byId.lfm25_2_6b.filename, 'LFM2.5-2.6B-Q4_K_M.gguf');
  assert.equal(byId.lfm25_2_6b.supportsThinking, false);
});

test('buildChatCompletionsRequestBody enables KV cache_prompt, natural Yumi sampling, compact schema, and NEVER mixes chat_template_kwargs with response_format', () => {
  const body1 = buildChatCompletionsRequestBody([
    { role: 'system', content: 'You are Mi.' },
    { role: 'user', content: 'Hello!' },
  ]);

  assert.equal(body1.cache_prompt, true);
  assert.equal(body1.temperature, 0.72);
  assert.equal(body1.top_p, 0.9);
  assert.equal(body1.min_p, 0.06);
  assert.equal(body1.repeat_penalty, 1.12);
  assert.equal(body1.max_tokens, 130);
  assert.equal(body1.stream, false);
  assert.equal('chat_template_kwargs' in body1, false);

  const rf = body1.response_format as {
    type: string;
    json_schema: { name: string; strict: boolean; schema: { required: string[] } };
  };
  assert.equal(rf.type, 'json_schema');
  assert.equal(rf.json_schema.name, 'mi_cognitive_packet');
  assert.equal(rf.json_schema.strict, true);
  assert.deepEqual(rf.json_schema.schema.required, ['th', 'm', 'a', 't', 'mem', 'r']);

  // Attempt 2 omits response_format cleanly while preserving cache_prompt
  const body2 = buildChatCompletionsRequestBody(
    [{ role: 'user', content: 'Hi Mi!' }],
    { useCognitiveJsonSchema: false },
  );
  assert.equal(body2.cache_prompt, true);
  assert.equal('response_format' in body2, false);
  assert.equal('chat_template_kwargs' in body2, false);
});

test('parseChatCompletionsResponse extracts content, promptMs, completionTokens, and tokensPerSec', () => {
  const raw = JSON.stringify({
    choices: [
      {
        message: {
          content:
            '<think>deciding</think>{"th":"cozy twilight","m":"cozy","a":"none","t":null,"mem":null,"r":"i like twilight."}',
        },
      },
    ],
    usage: { completion_tokens: 24 },
    timings: { prompt_ms: 142.4, predicted_per_second: 38.62 },
  });

  const parsed = parseChatCompletionsResponse(raw);
  assert.ok(parsed);
  assert.equal(parsed.completionTokens, 24);
  assert.equal(parsed.tokensPerSec, 38.6);
  assert.equal(parsed.promptMs, 142);
  assert.doesNotMatch(parsed.content, /<think>/i);
  assert.match(parsed.content, /"r":"i like twilight\."/);

  const thinkOnly = JSON.stringify({
    choices: [{ message: { content: '<think>burning all tokens without closing' } }],
  });
  assert.equal(parseChatCompletionsResponse(thinkOnly), null);
});

test('URL builder, file URI stripper, badge name formatter, size & progress formatters, and 6-thread picker work cleanly', () => {
  assert.equal(
    buildHfGgufUrl('LiquidAI/LFM3-1.7B-GGUF', 'LFM3-1.7B-Q4_K_M.gguf'),
    'https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q4_K_M.gguf',
  );
  assert.equal(
    stripFileUriScheme('file:///data/user/0/com.am8531.mi/files/models/test.gguf'),
    '/data/user/0/com.am8531.mi/files/models/test.gguf',
  );
  assert.equal(stripFileUriScheme('/data/local/test.gguf'), '/data/local/test.gguf');

  assert.equal(formatNativeModelBadgeName('LFM3-1.7B Native'), 'LFM3-1.7B');
  assert.equal(formatNativeModelBadgeName('Gemma 3 1B Native'), 'Gemma 3 1B');

  assert.equal(formatGgufSize(730 * 1024 * 1024), '730.0 MB');
  assert.equal(formatGgufSize(1.6 * 1024 * 1024 * 1024), '1.60 GB');

  const prog = formatGgufProgress(365 * 1024 * 1024, 730 * 1024 * 1024);
  assert.equal(prog.percent, 50);
  assert.equal(prog.label, '365.0 MB / 730.0 MB (50%)');

  assert.equal(getRecommendedNativeThreads(4), 4);
  assert.equal(getRecommendedNativeThreads(6), 6);
  assert.equal(getRecommendedNativeThreads(8), 6);
});

test('miNativeLlm stays safely inert in non-native Web/Node environment with 2048 ctx, port 18081, and clean diagnostic test', async () => {
  const snap = miNativeLlm.getSnapshot();
  assert.equal(snap.isNativePlatform, false);
  assert.equal(miNativeLlm.isReady(), false);
  assert.equal(snap.nCtx, 2048);
  assert.equal(snap.port, LLAMA_LLM_PORT);

  const files = await miNativeLlm.scanDiskModels();
  assert.deepEqual(files, []);

  const gen = await miNativeLlm.generateCognitivePacket({
    verifiedFact: 'The drawing board is blank.',
    userMessage: 'what is on the board?',
  });
  assert.equal(gen, null);

  const diag = await miNativeLlm.runDiagnosticTest();
  assert.equal(diag.ok, false);
  assert.match(diag.error ?? '', /Web Preview/i);
});

test('LiteRT-LM Slot 1 catalog, filename filter, badge formatter, and prompt serializer work cleanly', () => {
  assert.equal(LITERT_LLM_CATALOG.length, 2);

  const gemma4Npu = LITERT_LLM_CATALOG[0];
  assert.equal(gemma4Npu.id, 'gemma4_e2b_sm8750_npu');
  assert.equal(gemma4Npu.displayName, 'Gemma 4 E2B IT — Snapdragon 8 Elite NPU (SM8750)');
  assert.equal(gemma4Npu.filename, 'gemma-4-E2B-it_qualcomm_sm8750.litertlm');
  assert.equal(
    gemma4Npu.url,
    'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it_qualcomm_sm8750.litertlm',
  );
  assert.equal(gemma4Npu.sizeLabel, '~3.02 GB');
  assert.equal(gemma4Npu.contextLabel, '4K');
  assert.equal(gemma4Npu.badge, 'SM8750 NPU · No Token Needed');
  assert.equal(gemma4Npu.requiresHfToken, false);
  assert.equal(gemma4Npu.preferredBackend, 'npu');

  // Open Apache 2.0 repo NEVER forwards a stored HF token
  assert.equal(resolveLiteRtDownloadAuthToken(gemma4Npu, 'hf_saved_token_xyz'), undefined);

  const gemma = LITERT_LLM_CATALOG[1];
  assert.equal(
    gemma.url,
    'https://huggingface.co/litert-community/Gemma3-1B-IT/resolve/main/Gemma3-1B-IT_multi-prefill-seq_q4_ekv4096.litertlm',
  );
  assert.equal(gemma.filename, 'Gemma3-1B-IT_multi-prefill-seq_q4_ekv4096.litertlm');
  assert.equal(gemma.minBytes, 520_000_000);
  assert.equal(gemma.requiresHfToken, true);
  assert.equal(resolveLiteRtDownloadAuthToken(gemma, 'hf_saved_token_xyz'), 'hf_saved_token_xyz');

  // Accepts LLM .litertlm bundles and rejects embedding models, GGUFs, and traversal paths
  assert.equal(isLiteRtLlmFilename(gemma4Npu.filename), true);
  assert.equal(isLiteRtLlmFilename(gemma.filename), true);
  assert.equal(isLiteRtLlmFilename('Qwen2.5-1.5B-Instruct.litertlm'), true);
  assert.equal(isLiteRtLlmFilename('embeddinggemma-300m.litertlm'), false);
  assert.equal(isLiteRtLlmFilename('my-embed-v2.litertlm'), false);
  assert.equal(isLiteRtLlmFilename('mmproj-f16.litertlm'), false);
  assert.equal(isLiteRtLlmFilename('gemma-3-1b-it-Q4_K_M.gguf'), false);
  assert.equal(isLiteRtLlmFilename('../escape.litertlm'), false);

  assert.equal(formatLiteRtLlmLabel(gemma4Npu.filename), 'Gemma 4 E2B SM8750 NPU');
  assert.equal(formatLiteRtLlmLabel(gemma.filename), 'Gemma 3 1B LiteRT');
  assert.equal(formatLiteRtLlmLabel('Custom-Model.litertlm'), 'Custom-Model');

  assert.equal(normalizeSlot1EngineMode('litertlm'), 'litertlm');
  assert.equal(normalizeSlot1EngineMode('llamacpp'), 'llamacpp');
  assert.equal(normalizeSlot1EngineMode('anything-else'), 'llamacpp');

  assert.equal(normalizeLiteRtLlmBackend('npu'), 'npu');
  assert.equal(normalizeLiteRtLlmBackend('gpu'), 'gpu');
  assert.equal(normalizeLiteRtLlmBackend('auto'), 'auto');
  assert.equal(normalizeLiteRtLlmBackend('cpu'), 'cpu');
  assert.equal(normalizeLiteRtLlmBackend('invalid'), 'gpu');

  assert.equal(normalizeSlot1ActiveBackend('NPU'), 'NPU');
  assert.equal(normalizeSlot1ActiveBackend('NPU (Hexagon SM8750)'), 'NPU');
  assert.equal(normalizeSlot1ActiveBackend('GPU (Adreno)'), 'GPU');
  assert.equal(normalizeSlot1ActiveBackend('CPU'), 'CPU');

  assert.equal(isQualcommNpuLiteRtFilename('gemma-4-E2B-it_qualcomm_sm8750.litertlm'), true);
  assert.equal(isQualcommNpuLiteRtFilename('Gemma3-1B-SM8750-int4.litertlm'), true);
  assert.equal(isQualcommNpuLiteRtFilename(gemma.filename), false);
  assert.equal(isQualcommNpuLiteRtFilename('embeddinggemma_qualcomm_sm8750.litertlm'), false);

  assert.equal(
    formatSlot1AcceleratorBadge({
      activeEngine: 'litertlm',
      activeBackend: 'NPU',
      latencyMs: 84.6,
    }),
    'LiteRT-LM · NPU · 85ms',
  );
  assert.equal(
    formatSlot1AcceleratorBadge({
      activeEngine: 'litertlm',
      activeBackend: 'GPU',
      latencyMs: 120.4,
    }),
    'LiteRT-LM · GPU · 120ms',
  );
  assert.equal(
    formatSlot1AcceleratorBadge({
      activeEngine: 'litertlm',
      activeBackend: 'CPU',
      latencyMs: null,
    }),
    'LiteRT-LM · CPU',
  );
  assert.equal(
    formatSlot1AcceleratorBadge({
      activeEngine: 'llamacpp',
      activeBackend: 'CPU',
    }),
    'llama.cpp · CPU',
  );
  assert.equal(
    formatSlot1AcceleratorBadge({
      activeEngine: null,
      activeBackend: null,
    }),
    null,
  );

  const prompt = buildLiteRtPromptFromMessages([
    { role: 'system', content: 'You are Mi.' },
    { role: 'user', content: 'Hi Mi!' },
  ]);
  assert.match(prompt, /\[SYSTEM\]\nYou are Mi\./);
  assert.match(prompt, /\[USER\]\nHi Mi!/);
});

test('LiteRT-LM simplified prompts and forgiving plain-text parser never reject valid text or leak thought blocks', () => {
  const { systemPrompt, userPrompt } = buildLiteRtChatPrompts({
    verifiedFact: 'quiet paper clearing',
    near: 'bench',
    mood: 'cozy',
    userMessage: 'Hi Mi! Do you like night or day?',
  });

  // Grounded 3-line system prompt: no rigid JSON schema, no <start_of_turn>, no THOUGHT/MEM clutter
  assert.match(systemPrompt, /1-2 short lowercase sentences/i);
  assert.match(systemPrompt, /EXPR:/);
  assert.match(systemPrompt, /ACTION:/);
  assert.match(systemPrompt, /SAY:/);
  assert.equal(systemPrompt.includes('"th"'), false);
  assert.equal(systemPrompt.includes('<start_of_turn>'), false);
  assert.match(userPrompt, /Hi Mi! Do you like night or day\?/);

  // Plain-text replies (even 1 word) are NEVER rejected as unparsable
  const oneWord = parseLiteRtLlmReply('night.', 'cozy');
  assert.ok(oneWord);
  assert.equal(oneWord.reply, 'night.');
  assert.equal(oneWord.mood, 'cozy');

  const plainNatural = parseLiteRtLlmReply('i like twilight best. the paper looks softer then.', 'curious');
  assert.ok(plainNatural);
  assert.equal(plainNatural.reply, 'i like twilight best. the paper looks softer then.');

  // Strips Gemma 4 <|thought|> and <thought> blocks cleanly
  const withThoughts = parseLiteRtLlmReply(
    '<|thought|>User asked about night vs day.<|thought|>i like night. the lanterns stay quiet.',
    'curious',
  );
  assert.ok(withThoughts);
  assert.equal(withThoughts.reply, 'i like night. the lanterns stay quiet.');

  // Treats optional bracket tags & directives as optional and strips stray tags cleanly
  const withOptionalTags = parseLiteRtLlmReply(
    '[m] sleepy [expr:gentle_smile] [r] night is quieter by the easel.',
    'curious',
  );
  assert.ok(withOptionalTags);
  assert.equal(withOptionalTags.mood, 'sleepy');
  assert.equal(withOptionalTags.directiveExpr, 'gentle_smile');
  assert.equal(withOptionalTags.reply, 'night is quieter by the easel.');

  // Still supports valid JSON if a model outputs it
  const jsonReply = parseLiteRtLlmReply(
    '{"th":"soft light","m":"cozy","a":"none","t":"none","mem":"","r":"i like dusk."}',
    'curious',
  );
  assert.ok(jsonReply);
  assert.equal(jsonReply.reply, 'i like dusk.');
  assert.equal(jsonReply.mood, 'cozy');

  // Truly empty / thought-only outputs return null
  assert.equal(parseLiteRtLlmReply('   '), null);
  assert.equal(parseLiteRtLlmReply('<|thought|>only thinking nothing else<|thought|>'), null);
});

test('buildLiteRtChatPrompts preserves verifiedFact alongside sensoryPacket, isolates inspect mode, and guards greedy-NPU actions', () => {
  // 1. Concrete verifiedFact is preserved in [FACT] right before User: even when sensoryPacket is provided
  const withFact = buildLiteRtChatPrompts({
    mode: 'chat',
    sensoryPacket: '[LIVE SCENE]\nSky: bright daylight\nYou are currently: standing in the meadow.\nMood: relaxed, calm, awake',
    verifiedFact: 'The drawing board has a tiny sleeping cat sketched on it.',
    recentExchanges: [{ user: 'hi mi', assistant: 'hey there.' }],
    userMessage: 'what is on the board?',
  });
  assert.match(withFact.systemPrompt, /Use ACTION: none for normal conversation/i);
  assert.match(withFact.systemPrompt, /Example 1:\nUser: how are you feeling\?\nEXPR: gentle_smile\nACTION: none/);
  assert.match(withFact.userPrompt, /\[LIVE SCENE\]/);
  assert.match(withFact.userPrompt, /\[FACT\]\nThe drawing board has a tiny sleeping cat sketched on it\.\n\nUser: what is on the board\?/);

  // Redundant ambient "Mood: ... Near: ..." summary is NOT duplicated as [FACT]
  const redundantFact = buildLiteRtChatPrompts({
    mode: 'chat',
    sensoryPacket: '[LIVE SCENE]\nSky: bright daylight\nYou are currently: standing in the meadow.\nMood: relaxed, calm, awake',
    verifiedFact: 'Mood: cozy. Near: wooden easel.',
    userMessage: 'how are you?',
  });
  assert.doesNotMatch(redundantFact.userPrompt, /\[FACT\]/);

  // 2. mode: 'inspect' strips ambient sensoryPacket & Recent chat noise and emits ONLY [VERIFIED FACT] + User
  const inspectPrompt = buildLiteRtChatPrompts({
    mode: 'inspect',
    sensoryPacket: '[LIVE SCENE]\nSky: bright daylight\nnear flower garden patch',
    verifiedFact: 'The drawing board is completely blank.',
    recentExchanges: [{ user: 'older chat noise', assistant: 'older reply noise' }],
    userMessage: 'what do you see on the easel?',
  });
  assert.doesNotMatch(inspectPrompt.userPrompt, /\[LIVE SCENE\]|Recent chat:|flower garden patch|older chat noise/);
  assert.equal(
    inspectPrompt.userPrompt,
    [
      '[VERIFIED FACT]',
      'The drawing board is completely blank.',
      '(Answer the user using this exact fact in 1 short lowercase sentence.)',
      'User: what do you see on the easel?',
    ].join('\n'),
  );

  // 3. Greedy-NPU guard: downgrades stray ACTION: sit_together to none on normal chat
  const straySit = parseLiteRtLlmReply(
    'EXPR: affectionate\nACTION: sit_together\nSAY: feeling pretty calm today.',
    'cozy',
    'how are you feeling?',
  );
  assert.ok(straySit);
  assert.equal(straySit.directiveIntent, 'none');

  // Keeps sit_together when user actually asks to sit
  const realSit = parseLiteRtLlmReply(
    'EXPR: gentle_smile\nACTION: sit_together\nSAY: sure, coming over.',
    'cozy',
    'wanna sit on the bench?',
  );
  assert.ok(realSit);
  assert.equal(realSit.directiveIntent, 'sit_together');

  // Upgrades reply promising to draw right now to draw_ground (even if NPU emitted sit_together or none)
  const drawPromiseFromNone = parseLiteRtLlmReply(
    'EXPR: happy\nACTION: none\nSAY: i can draw a heart for you right now.',
    'happy',
    'can you draw something?',
  );
  assert.ok(drawPromiseFromNone);
  assert.equal(drawPromiseFromNone.directiveIntent, 'draw_ground');

  const drawPromiseFromStraySit = parseLiteRtLlmReply(
    'EXPR: happy\nACTION: sit_together\nSAY: i can draw a heart for you right now.',
    'happy',
    'draw a heart',
  );
  assert.ok(drawPromiseFromStraySit);
  assert.equal(drawPromiseFromStraySit.directiveIntent, 'draw_ground');

  // Upgrades to sketch_easel when easel/board is mentioned
  const drawEaselPromise = parseLiteRtLlmReply(
    'EXPR: happy\nACTION: none\nSAY: sure, i will sketch a star on the easel!',
    'happy',
    'draw a star on the easel',
  );
  assert.ok(drawEaselPromise);
  assert.equal(drawEaselPromise.directiveIntent, 'sketch_easel');
});

test('miNativeLlm Slot 1 engine mode, LiteRT backend preference (including npu), and local HF token transitions work cleanly', () => {
  const initial = miNativeLlm.getSnapshot();
  assert.equal(initial.slot1EngineMode, 'llamacpp');
  assert.equal(initial.liteRtPreferredBackend, 'gpu');

  miNativeLlm.setSlot1EngineMode('litertlm');
  miNativeLlm.setLiteRtPreferredBackend('npu');
  miNativeLlm.setHfToken('  hf_test_token_123  ');

  const updated = miNativeLlm.getSnapshot();
  assert.equal(updated.slot1EngineMode, 'litertlm');
  assert.equal(updated.liteRtPreferredBackend, 'npu');
  assert.equal(updated.hfToken, 'hf_test_token_123');

  miNativeLlm.setLiteRtPreferredBackend('auto');
  assert.equal(miNativeLlm.getSnapshot().liteRtPreferredBackend, 'auto');

  // Selecting Gemma 4 E2B SM8750 NPU automatically switches backend to NPU (Snapdragon)
  miNativeLlm.selectLiteRtCatalogModel(LITERT_LLM_CATALOG[0]);
  assert.equal(miNativeLlm.getSnapshot().liteRtPreferredBackend, 'npu');

  // Reset back to defaults so tests stay clean
  miNativeLlm.setSlot1EngineMode('llamacpp');
  miNativeLlm.setLiteRtPreferredBackend('gpu');
  miNativeLlm.setHfToken('');
  assert.equal(miNativeLlm.getSnapshot().slot1EngineMode, 'llamacpp');
  assert.equal(miNativeLlm.getSnapshot().hfToken, '');
});
