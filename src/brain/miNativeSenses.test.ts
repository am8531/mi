import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildEmbeddingImageRequestBody,
  buildEmbeddingTextRequestBody,
  LLAMA_EMBED_PORT,
  parseOpenAiEmbeddingResponse,
} from './miLlamaServerBridge';
import {
  computeCombinedSensesProgress,
  miNativeSenses,
  NATIVE_SENSES_FILES,
  NATIVE_SENSES_REPO,
} from './miNativeSenses';
import { buildHfGgufUrl } from './miNativeLlm';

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

test('EmbeddingGemma 2 text payloads use exact task prefixes while image payloads have ZERO text prefix', () => {
  const q = buildEmbeddingTextRequestBody('purple heart sketch', 'query');
  assert.equal(q.input, 'task: search result | query: purple heart sketch');

  const doc = buildEmbeddingTextRequestBody('We drew a star together', 'document', 'diary');
  assert.equal(doc.input, 'title: diary | text: We drew a star together');

  const cls = buildEmbeddingTextRequestBody('paper boat');
  assert.equal(cls.input, 'task: search result | query: paper boat');

  const clsExplicit = buildEmbeddingTextRequestBody('paper boat', 'classification');
  assert.equal(clsExplicit.input, 'task: classification | query: paper boat');

  const img = buildEmbeddingImageRequestBody('data:image/jpeg;base64,ABC123');
  assert.deepEqual(img, {
    input: [
      {
        type: 'image_url',
        image_url: {
          url: 'data:image/jpeg;base64,ABC123',
        },
      },
    ],
  });
  assert.equal(JSON.stringify(img).includes('task:'), false);
  assert.equal(JSON.stringify(img).includes('title:'), false);
});

test('parseOpenAiEmbeddingResponse L2-normalizes 768d vectors and rejects NaN', () => {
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

test('miNativeSenses stays safely inert on Web/Node environment on port 18082', async () => {
  const snap = miNativeSenses.getSnapshot();
  assert.equal(snap.isNativePlatform, false);
  assert.equal(snap.port, LLAMA_EMBED_PORT);
  assert.equal(miNativeSenses.isReady(), false);

  const emb = await miNativeSenses.embedText('hello');
  assert.equal(emb, null);
});
