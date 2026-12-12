import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildChatCompletionsRequestBody,
  LLAMA_LLM_PORT,
  parseChatCompletionsResponse,
} from './miLlamaServerBridge';
import {
  buildHfGgufUrl,
  formatGgufProgress,
  formatGgufSize,
  getRecommendedNativeThreads,
  miNativeLlm,
  NATIVE_GGUF_MODELS,
  stripFileUriScheme,
} from './miNativeLlm';

test('NATIVE_GGUF_MODELS contains the exact 3 verified LiquidAI Android APK GGUF entries', () => {
  assert.equal(NATIVE_GGUF_MODELS.length, 3);

  assert.equal(NATIVE_GGUF_MODELS[0].id, 'lfm3_1_7b');
  assert.equal(NATIVE_GGUF_MODELS[0].repo, 'LiquidAI/LFM3-1.7B-GGUF');
  assert.equal(NATIVE_GGUF_MODELS[0].filename, 'LFM3-1.7B-Q4_K_M.gguf');
  assert.equal(NATIVE_GGUF_MODELS[0].approxSizeMb, 1050);
  assert.match(NATIVE_GGUF_MODELS[0].badge, /Recommended/i);

  assert.equal(NATIVE_GGUF_MODELS[1].id, 'lfm25_1_2b');
  assert.equal(NATIVE_GGUF_MODELS[1].repo, 'LiquidAI/LFM2.5-1.2B-Instruct-GGUF');
  assert.equal(NATIVE_GGUF_MODELS[1].filename, 'LFM2.5-1.2B-Instruct-Q4_K_M.gguf');
  assert.equal(NATIVE_GGUF_MODELS[1].approxSizeMb, 730);
  assert.match(NATIVE_GGUF_MODELS[1].badge, /Fast & Lightweight/i);

  assert.equal(NATIVE_GGUF_MODELS[2].id, 'lfm25_2_6b');
  assert.equal(NATIVE_GGUF_MODELS[2].repo, 'LiquidAI/LFM2.5-2.6B-GGUF');
  assert.equal(NATIVE_GGUF_MODELS[2].filename, 'LFM2.5-2.6B-Q4_K_M.gguf');
  assert.equal(NATIVE_GGUF_MODELS[2].approxSizeMb, 1600);
  assert.match(NATIVE_GGUF_MODELS[2].badge, /Max Reasoning/i);
});

test('buildChatCompletionsRequestBody includes strict Cognitive JSON Schema & sampling params', () => {
  const body = buildChatCompletionsRequestBody(
    [
      { role: 'system', content: 'You are Mi.' },
      { role: 'user', content: 'Hello!' },
    ],
    { maxTokens: 130 },
  );

  assert.equal(body.temperature, 0.15);
  assert.equal(body.top_k, 50);
  assert.equal(body.repeat_penalty, 1.08);
  assert.equal(body.max_tokens, 130);
  assert.equal(body.stream, false);

  const rf = body.response_format as {
    type: string;
    json_schema: { name: string; strict: boolean; schema: { required: string[] } };
  };
  assert.equal(rf.type, 'json_schema');
  assert.equal(rf.json_schema.name, 'mi_cognitive_packet');
  assert.equal(rf.json_schema.strict, true);
  assert.deepEqual(rf.json_schema.schema.required, [
    'thought',
    'mood',
    'action',
    'target',
    'memory',
    'reply',
  ]);
});

test('parseChatCompletionsResponse extracts OpenAI message content, token counts, and tok/s', () => {
  const raw = JSON.stringify({
    choices: [
      {
        message: {
          content:
            '{"thought":"I see a sun.","mood":"happy","action":"wave","target":"user","memory":null,"reply":"Hi!"}',
        },
      },
    ],
    usage: { completion_tokens: 26 },
    timings: { predicted_per_second: 34.82 },
  });

  const parsed = parseChatCompletionsResponse(raw);
  assert.ok(parsed);
  assert.equal(parsed.completionTokens, 26);
  assert.equal(parsed.tokensPerSec, 34.8);
  assert.match(parsed.content, /"reply":"Hi!"/);
});

test('URL builder, file URI stripper, size & progress formatters, and thread picker work cleanly', () => {
  assert.equal(
    buildHfGgufUrl('LiquidAI/LFM3-1.7B-GGUF', 'LFM3-1.7B-Q4_K_M.gguf'),
    'https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q4_K_M.gguf',
  );
  assert.equal(
    stripFileUriScheme('file:///data/user/0/com.am8531.mi/files/models/test.gguf'),
    '/data/user/0/com.am8531.mi/files/models/test.gguf',
  );
  assert.equal(stripFileUriScheme('/data/local/test.gguf'), '/data/local/test.gguf');

  assert.equal(formatGgufSize(730 * 1024 * 1024), '730.0 MB');
  assert.equal(formatGgufSize(1.6 * 1024 * 1024 * 1024), '1.60 GB');

  const prog = formatGgufProgress(365 * 1024 * 1024, 730 * 1024 * 1024);
  assert.equal(prog.percent, 50);
  assert.equal(prog.label, '365.0 MB / 730.0 MB (50%)');

  assert.equal(getRecommendedNativeThreads(4), 4);
  assert.equal(getRecommendedNativeThreads(8), 4);
});

test('miNativeLlm stays safely inert in non-native Web/Node environment with 4096 ctx and port 18081', async () => {
  const snap = miNativeLlm.getSnapshot();
  assert.equal(snap.isNativePlatform, false);
  assert.equal(miNativeLlm.isReady(), false);
  assert.equal(snap.nCtx, 4096);
  assert.equal(snap.port, LLAMA_LLM_PORT);

  const files = await miNativeLlm.scanDiskModels();
  assert.deepEqual(files, []);

  const gen = await miNativeLlm.generateCognitivePacket({
    verifiedFact: 'The drawing board is blank.',
    userMessage: 'what is on the board?',
  });
  assert.equal(gen, null);
});
