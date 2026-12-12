import test from 'node:test';
import assert from 'node:assert/strict';
import {
  coerceUnifiedDtype,
  dotProductSafe,
  formatUnifiedClassificationText,
  formatUnifiedDocumentText,
  formatUnifiedQueryText,
  formatUnifiedTextForPurpose,
  isSafeUnifiedDtype,
  isUnifiedModelId,
  l2NormalizeStrict,
  matchCrossModalMemories,
  PROGRESS_THROTTLE_MS,
  scoreUnifiedImageAgainstLabels,
  shouldEmitThrottledProgress,
  UNIFIED_ALLOWED_DTYPES,
  UNIFIED_EMBEDDING_MODEL_ID,
} from './unifiedSensesUtils';

test('EmbeddingGemma 2 task prefix helpers match exact spec', () => {
  assert.equal(
    formatUnifiedQueryText('where is the carousel?'),
    'task: search result | query: where is the carousel?',
  );
  assert.equal(
    formatUnifiedDocumentText('Mi loves spinning the striped carousel.', 'carousel note'),
    'title: carousel note | text: Mi loves spinning the striped carousel.',
  );
  assert.equal(
    formatUnifiedDocumentText('User likes rain on paper.'),
    'title: none | text: User likes rain on paper.',
  );
  assert.equal(
    formatUnifiedClassificationText('wooden drawing easel'),
    'task: classification | query: wooden drawing easel',
  );
  assert.equal(
    formatUnifiedTextForPurpose('heart', 'classification'),
    'task: classification | query: heart',
  );
  assert.equal(
    formatUnifiedTextForPurpose('rainy afternoon', 'document', 'diary'),
    'title: diary | text: rainy afternoon',
  );
});

test('EmbeddingGemma 2 quantization guard strictly blocks fp16 and q4f16', () => {
  assert.deepEqual([...UNIFIED_ALLOWED_DTYPES], ['q4', 'q8']);
  assert.equal(isSafeUnifiedDtype('q4'), true);
  assert.equal(isSafeUnifiedDtype('q8'), true);
  assert.equal(isSafeUnifiedDtype('fp16'), false);
  assert.equal(isSafeUnifiedDtype('q4f16'), false);
  assert.equal(isSafeUnifiedDtype('fp32'), false);
  assert.equal(coerceUnifiedDtype('fp16'), 'q4');
  assert.equal(coerceUnifiedDtype('q4f16'), 'q4');
  assert.equal(coerceUnifiedDtype('q8'), 'q8');
  assert.equal(isUnifiedModelId(UNIFIED_EMBEDDING_MODEL_ID), true);
  assert.equal(isUnifiedModelId('Xenova/bge-base-en-v1.5'), false);
});

test('l2NormalizeStrict rejects NaN, Infinity, and zero vectors, and normalizes clean 768d vectors', () => {
  assert.equal(l2NormalizeStrict([NaN, 1, 2], 4), null);
  assert.equal(l2NormalizeStrict([Infinity, 0, 1], 4), null);
  assert.equal(l2NormalizeStrict([0, 0, 0, 0], 4), null);

  const norm = l2NormalizeStrict([3, 4], 4);
  assert.ok(norm);
  assert.equal(norm.length, 4);
  assert.ok(Math.abs(norm[0] - 0.6) < 1e-5);
  assert.ok(Math.abs(norm[1] - 0.8) < 1e-5);
  assert.equal(norm[2], 0);
  assert.ok(Math.abs(dotProductSafe(norm, norm) - 1) < 1e-5);
});

test('scoreUnifiedImageAgainstLabels ranks highest dot product first with valid softmax scores', () => {
  const img = l2NormalizeStrict([1, 0, 0, 0], 4)!;
  const labels = [
    { label: 'bench', vector: l2NormalizeStrict([0, 1, 0, 0], 4)! },
    { label: 'easel', vector: l2NormalizeStrict([0.95, 0.3, 0, 0], 4)! },
    { label: 'puddle', vector: l2NormalizeStrict([-0.5, 0.5, 0, 0], 4)! },
  ];
  const scored = scoreUnifiedImageAgainstLabels(img, labels);
  assert.equal(scored[0].label, 'easel');
  assert.ok(scored[0].score > 0.85);
  const totalProb = scored.reduce((acc, s) => acc + s.score, 0);
  assert.ok(Math.abs(totalProb - 1) < 1e-5);
});

test('matchCrossModalMemories retrieves matching diary/mailbox memories directly from visual vector', () => {
  const img = l2NormalizeStrict([0.8, 0.6, 0, 0], 4)!;
  const matches = matchCrossModalMemories(
    img,
    [
      {
        id: 'm1',
        kind: 'diary',
        label: 'flower sketch',
        text: 'we drew a sunny flower together on the easel',
        embedding: l2NormalizeStrict([0.78, 0.62, 0, 0], 4)!,
      },
      {
        id: 'm2',
        kind: 'mailbox',
        label: 'tea note',
        text: 'left a teacup note by the mailbox',
        embedding: l2NormalizeStrict([0, 0, 1, 0], 4)!,
      },
      {
        id: 'm3',
        kind: 'fact',
        label: 'Barnaby',
        text: 'the tree is named Barnaby',
        embedding: l2NormalizeStrict([0.6, 0.4, 0.5, 0], 4)!,
      },
    ],
    2,
    0.25,
  );
  assert.equal(matches.length, 2);
  assert.equal(matches[0].id, 'm1');
  assert.ok(matches[0].similarity > 0.99);
  assert.equal(matches[1].id, 'm3');
});

test('shouldEmitThrottledProgress caps worker progress posts at 250ms while passing terminal/compiling events immediately', () => {
  assert.equal(PROGRESS_THROTTLE_MS, 250);
  const lastEmitByKey = new Map<string, number>();
  // First event always emits
  assert.equal(shouldEmitThrottledProgress({ key: 'unified', nowMs: 1000, lastEmitByKey, status: 'downloading', progress: 12 }), true);
  // Sub-250ms intermediate downloading updates are throttled
  assert.equal(shouldEmitThrottledProgress({ key: 'unified', nowMs: 1120, lastEmitByKey, status: 'downloading', progress: 15 }), false);
  // Once 250ms passes, intermediate update emits
  assert.equal(shouldEmitThrottledProgress({ key: 'unified', nowMs: 1250, lastEmitByKey, status: 'downloading', progress: 22 }), true);
  // Compiling, ready, done, error, >=100%, and force:true always pass immediately even at +10ms
  assert.equal(shouldEmitThrottledProgress({ key: 'unified', nowMs: 1260, lastEmitByKey, phase: 'compiling', progress: 99 }), true);
  assert.equal(shouldEmitThrottledProgress({ key: 'unified', nowMs: 1260, lastEmitByKey, status: 'done', progress: 100 }), true);
  assert.equal(shouldEmitThrottledProgress({ key: 'unified', nowMs: 1260, lastEmitByKey, status: 'ready', progress: 100 }), true);
  assert.equal(shouldEmitThrottledProgress({ key: 'unified', nowMs: 1260, lastEmitByKey, status: 'error', progress: 30 }), true);
  assert.equal(shouldEmitThrottledProgress({ key: 'unified', nowMs: 1260, lastEmitByKey, status: 'downloading', progress: 100 }), true);
  assert.equal(shouldEmitThrottledProgress({ key: 'unified', nowMs: 1260, lastEmitByKey, status: 'downloading', progress: 5, force: true }), true);
});
