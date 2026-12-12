import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildEmbeddingImageRequestBody,
  buildEmbeddingTextRequestBody,
  classifyGgufFilename,
  LLAMA_EMBED_PORT,
  parseOpenAiEmbeddingResponse,
} from './miLlamaServerBridge';
import {
  computeCombinedSensesProgress,
  LIVE_EYES_CAPTURE_SIZE,
  LIVE_EYES_INTERVAL_MS,
  LIVE_EYES_JPEG_QUALITY,
  miNativeSenses,
  NATIVE_SENSES_FILES,
  NATIVE_SENSES_REPO,
} from './miNativeSenses';
import { buildHfGgufUrl } from './miNativeLlm';
import { formatTransferProgressLabel } from './miNativeModelTransfer';
import {
  computeNeuralLaneTarget,
  computePacketsPerSec,
  smoothWaveformLevel,
} from './neuralWaveformMath';

test('NATIVE_SENSES_FILES contains both EmbeddingGemma 2 GGUF & Vision mmproj files (zero audio)', () => {
  assert.equal(NATIVE_SENSES_REPO, 'ggml-org/embeddinggemma-2-GGUF');
  assert.equal(NATIVE_SENSES_FILES.length, 2);

  const modelUrl = buildHfGgufUrl(NATIVE_SENSES_FILES[0].repo, NATIVE_SENSES_FILES[0].filename);
  const mmprojUrl = buildHfGgufUrl(NATIVE_SENSES_FILES[1].repo, NATIVE_SENSES_FILES[1].filename);

  assert.equal(
    modelUrl,
    'https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main/embeddinggemma-2-Q8_0.gguf',
  );
  assert.equal(
    mmprojUrl,
    'https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main/mmproj-embeddinggemma-2-Q8_0.gguf',
  );
  assert.equal(
    NATIVE_SENSES_FILES.some((f) => f.filename.toLowerCase().includes('audio')),
    false,
  );
});

test('EmbeddingGemma 2 text payloads use OpenAI string-array input & exact task prefixes while image payloads use nested content[] with ZERO text prefix', () => {
  const q = buildEmbeddingTextRequestBody('purple heart sketch', 'query');
  assert.deepEqual(q, { input: ['task: search result | query: purple heart sketch'] });

  const doc = buildEmbeddingTextRequestBody('We drew a star together', 'document', 'diary');
  assert.deepEqual(doc, { input: ['title: diary | text: We drew a star together'] });

  const cls = buildEmbeddingTextRequestBody('paper boat');
  assert.deepEqual(cls, { input: ['task: search result | query: paper boat'] });

  const clsExplicit = buildEmbeddingTextRequestBody('paper boat', 'classification');
  assert.deepEqual(clsExplicit, { input: ['task: classification | query: paper boat'] });

  // Exact upstream llama-server /v1/embeddings multimodal image payload
  const img = buildEmbeddingImageRequestBody('data:image/jpeg;base64,ABC123');
  assert.deepEqual(img, {
    input: [
      {
        content: [
          {
            type: 'image_url',
            image_url: {
              url: 'data:image/jpeg;base64,ABC123',
            },
          },
        ],
      },
    ],
  });
  assert.equal(JSON.stringify(img).includes('task:'), false);
  assert.equal(JSON.stringify(img).includes('title:'), false);
});

test('parseOpenAiEmbeddingResponse L2-normalizes 768d vectors and rejects NaN / zero vectors', () => {
  const rawVec = new Array(768).fill(0);
  rawVec[0] = 3;
  rawVec[1] = 4;

  const parsed = parseOpenAiEmbeddingResponse(
    JSON.stringify({ data: [{ embedding: rawVec }] }),
    768,
  );
  assert.ok(parsed);
  assert.equal(parsed.length, 768);
  assert.ok(Math.abs(parsed[0] - 0.6) < 1e-5);
  assert.ok(Math.abs(parsed[1] - 0.8) < 1e-5);

  const nestedParsed = parseOpenAiEmbeddingResponse(
    JSON.stringify({ embedding: [rawVec] }),
    768,
  );
  assert.ok(nestedParsed);
  assert.ok(Math.abs(nestedParsed[0] - 0.6) < 1e-5);

  const badParsed = parseOpenAiEmbeddingResponse(
    JSON.stringify({ data: [{ embedding: [0, 0, 0] }] }),
    768,
  );
  assert.equal(badParsed, null);
});

test('classifyGgufFilename distinguishes catalog LLMs, catalog Senses, and custom imported .gguf models', () => {
  assert.equal(classifyGgufFilename('LFM3-1.7B-Q4_K_M.gguf'), 'catalog_llm');
  assert.equal(classifyGgufFilename('lfm2.5-1.2b-instruct-q4_k_m.gguf'), 'catalog_llm');
  assert.equal(classifyGgufFilename('embeddinggemma-2-Q8_0.gguf'), 'catalog_senses');
  assert.equal(classifyGgufFilename('mmproj-embeddinggemma-2-Q8_0.gguf'), 'catalog_senses');
  assert.equal(classifyGgufFilename('Qwen3-1.7B-Q4_K_M.gguf'), 'custom_llm');
  assert.equal(classifyGgufFilename('notes.txt'), 'unknown');
});

test('neuralWaveformMath applies 0.88/0.12 exponential smoothing, computes pkt/s, and produces living baseline + spikes', () => {
  const smoothed = smoothWaveformLevel(0.2, 1.0);
  assert.ok(Math.abs(smoothed - (0.88 * 0.2 + 0.12 * 1.0)) < 1e-9);

  const pps = computePacketsPerSec([1000, 3000, 5000, 9000], 10_000, 10_000);
  assert.equal(pps, 0.4);
  assert.equal(computePacketsPerSec([], 10_000, 10_000), 0);

  const idleTarget = computeNeuralLaneTarget({
    connected: true,
    nowMs: 20_000,
    lastPulseAt: 0,
    phaseRad: 0,
  });
  assert.ok(idleTarget > 0.15 && idleTarget < 0.35);

  const spikeTarget = computeNeuralLaneTarget({
    connected: true,
    nowMs: 20_050,
    lastPulseAt: 20_000,
    phaseRad: 0,
  });
  assert.ok(spikeTarget > idleTarget + 0.4);

  const disconnectedTarget = computeNeuralLaneTarget({
    connected: false,
    nowMs: 20_000,
    lastPulseAt: 0,
    phaseRad: 0,
  });
  assert.ok(disconnectedTarget < idleTarget);
});

test('formatTransferProgressLabel formats 1MB streaming copy/import progress cleanly', () => {
  const expLabel = formatTransferProgressLabel({
    mode: 'export',
    fileName: 'LFM3-1.7B-Q4_K_M.gguf',
    bytesCopied: 420 * 1024 * 1024,
    totalBytes: 1050 * 1024 * 1024,
    percent: 40,
  });
  assert.equal(expLabel, 'Copying LFM3-1.7B-Q4_K_M.gguf · 420 / 1050 MB');

  const impLabel = formatTransferProgressLabel({
    mode: 'import',
    fileName: 'MyCustom-2B.gguf',
    bytesCopied: 128 * 1024 * 1024,
    totalBytes: 512 * 1024 * 1024,
    percent: 25,
  });
  assert.equal(impLabel, 'Importing MyCustom-2B.gguf · 128 / 512 MB');
});

test('computeCombinedSensesProgress computes smooth combined percentage across both files', () => {
  const midFirst = computeCombinedSensesProgress({
    completedBytesBeforeCurrent: 0,
    currentFileDownloadedBytes: 155 * 1024 * 1024,
    currentFileTotalBytes: 310 * 1024 * 1024,
    remainingApproxBytes: 109 * 1024 * 1024,
  });
  assert.equal(midFirst.percent, 37);

  const midSecond = computeCombinedSensesProgress({
    completedBytesBeforeCurrent: 310 * 1024 * 1024,
    currentFileDownloadedBytes: 54.5 * 1024 * 1024,
    currentFileTotalBytes: 109 * 1024 * 1024,
    remainingApproxBytes: 0,
  });
  assert.equal(midSecond.percent, 87);
});

test('miNativeSenses defaults Live Eyes to On (2.5s @ 192px q0.65) and stays safely inert on Web/Node', async () => {
  assert.equal(LIVE_EYES_CAPTURE_SIZE, 192);
  assert.equal(LIVE_EYES_JPEG_QUALITY, 0.65);
  assert.equal(LIVE_EYES_INTERVAL_MS, 2500);

  const snap = miNativeSenses.getSnapshot();
  assert.equal(snap.isNativePlatform, false);
  assert.equal(snap.port, LLAMA_EMBED_PORT);
  assert.equal(snap.liveEyesEnabled, true);
  assert.equal(miNativeSenses.isReady(), false);

  const emb = await miNativeSenses.embedText('hello');
  assert.equal(emb, null);
});
