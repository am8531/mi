import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildHfGgufUrl,
  formatGgufProgress,
  formatGgufSize,
  getRecommendedNativeThreads,
  miNativeLlm,
  NATIVE_GGUF_MODELS,
  stripFileUriScheme,
} from './miNativeLlm';

test('NATIVE_GGUF_MODELS contains the exact 3 LiquidAI Android APK GGUF entries', () => {
  assert.equal(NATIVE_GGUF_MODELS.length, 3);

  assert.equal(NATIVE_GGUF_MODELS[0].repo, 'LiquidAI/LFM2.5-1.2B-Instruct-GGUF');
  assert.equal(NATIVE_GGUF_MODELS[0].filename, 'LFM2.5-1.2B-Instruct-Q4_K_M.gguf');
  assert.equal(NATIVE_GGUF_MODELS[0].approxSizeMb, 730);
  assert.match(NATIVE_GGUF_MODELS[0].badge, /Recommended for S25 Ultra APK/i);

  assert.equal(NATIVE_GGUF_MODELS[1].repo, 'LiquidAI/LFM2.5-2.6B-GGUF');
  assert.equal(NATIVE_GGUF_MODELS[1].filename, 'LFM2.5-2.6B-Q4_K_M.gguf');
  assert.equal(NATIVE_GGUF_MODELS[1].approxSizeMb, 1600);
  assert.match(NATIVE_GGUF_MODELS[1].badge, /Flagship APK Brain/i);

  assert.equal(NATIVE_GGUF_MODELS[2].repo, 'LiquidAI/LFM3-1.7B-GGUF');
  assert.equal(NATIVE_GGUF_MODELS[2].filename, 'LFM3-1.7B-QAD-Q4_0.gguf');
  assert.equal(NATIVE_GGUF_MODELS[2].approxSizeMb, 1050);
  assert.match(NATIVE_GGUF_MODELS[2].badge, /Experimental/i);
});

test('URL builder, file URI stripper, size & progress formatters, and thread picker work cleanly', () => {
  assert.equal(
    buildHfGgufUrl('LiquidAI/LFM2.5-1.2B-Instruct-GGUF', 'LFM2.5-1.2B-Instruct-Q4_K_M.gguf'),
    'https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-Q4_K_M.gguf',
  );
  assert.equal(
    stripFileUriScheme('file:///data/user/0/com.mi/files/models/test.gguf'),
    '/data/user/0/com.mi/files/models/test.gguf',
  );
  assert.equal(stripFileUriScheme('/data/local/test.gguf'), '/data/local/test.gguf');

  assert.equal(formatGgufSize(730 * 1024 * 1024), '730.0 MB');
  assert.equal(formatGgufSize(1.6 * 1024 * 1024 * 1024), '1.60 GB');

  const prog = formatGgufProgress(365 * 1024 * 1024, 730 * 1024 * 1024);
  assert.equal(prog.percent, 50);
  assert.equal(prog.label, '365.0 MB / 730.0 MB (50%)');

  assert.equal(getRecommendedNativeThreads(4), 4);
  assert.equal(getRecommendedNativeThreads(6), 4);
  assert.equal(getRecommendedNativeThreads(8), 6);
  assert.equal(getRecommendedNativeThreads(12), 6);
});

test('miNativeLlm stays safely inert in non-native Web/Node environment', async () => {
  const snap = miNativeLlm.getSnapshot();
  assert.equal(snap.isNativePlatform, false);
  assert.equal(miNativeLlm.isReady(), false);
  assert.equal(snap.nCtx, 2048);

  const files = await miNativeLlm.scanDiskModels();
  assert.deepEqual(files, []);

  const gen = await miNativeLlm.generateCognitivePacket({
    verifiedFact: 'The drawing board is blank.',
    userMessage: 'what is on the board?',
  });
  assert.equal(gen, null);
});
