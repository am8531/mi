import assert from 'node:assert/strict';
import test from 'node:test';
import {
  formatFileDownloadDisplay,
  isMissingExternalDataError,
  isOnnxExternalDataFile,
  isOnnxGraphFile,
  MultiFileDownloadTracker,
} from './multiFileDownloadTracker';

const MB = 1024 * 1024;

test('file classifiers recognize .onnx graphs, .onnx_data, and numbered .onnx_data_* shards', () => {
  assert.equal(isOnnxGraphFile('onnx/model_q4.onnx'), true);
  assert.equal(isOnnxGraphFile('onnx/model_q4.onnx_data'), false);
  assert.equal(isOnnxExternalDataFile('onnx/model_q4.onnx_data'), true);
  assert.equal(isOnnxExternalDataFile('onnx/model_q4f16.onnx_data_0'), true);
  assert.equal(isOnnxExternalDataFile('onnx/model_q4f16.onnx_data_1'), true);
  assert.equal(isOnnxExternalDataFile('onnx/model_q4.onnx'), false);
  assert.equal(isOnnxExternalDataFile('tokenizer.json'), false);
});

test('LFM2.5 split download NEVER enters Compiling when tiny 140KB .onnx graph finishes before .onnx_data', () => {
  const tracker = new MultiFileDownloadTracker({
    isLlm: true,
    fromCache: false,
    logPrefix: '[VOICE DL]',
  });

  // 1. Config + tokenizer finish
  const rCfg = tracker.onProgress({
    status: 'done',
    file: 'config.json',
    loaded: 2048,
    total: 2048,
  });
  assert.equal(rCfg.readyToCompile, false);

  // 2. Tiny 140 KB model_q4.onnx graph downloads and finishes FIRST
  const rGraphProg = tracker.onProgress({
    status: 'progress',
    file: 'onnx/model_q4.onnx',
    loaded: 140 * 1024,
    total: 140 * 1024,
  });
  assert.equal(rGraphProg.readyToCompile, false);
  assert.ok(rGraphProg.logs.some((l) => l.message.includes('[VOICE DL] Fetching onnx/model_q4.onnx')));

  const rGraphDone = tracker.onProgress({
    status: 'done',
    file: 'onnx/model_q4.onnx',
    loaded: 140 * 1024,
    total: 140 * 1024,
  });
  // CRITICAL: MUST NOT trigger Compiling after only 140 KB graph!
  assert.equal(rGraphDone.readyToCompile, false);
  assert.ok(rGraphDone.logs.some((l) => l.message.includes('[VOICE DL] Done onnx/model_q4.onnx')));
  assert.equal(tracker.shouldRetryWithExternalDataFormat(), true);

  // 3. Real 255 MB external weight file starts streaming
  const rDataStart = tracker.onProgress({
    status: 'progress',
    file: 'onnx/model_q4.onnx_data',
    loaded: Math.round(64.2 * MB),
    total: 255 * MB,
  });
  assert.equal(rDataStart.readyToCompile, false);
  assert.equal(rDataStart.activeFile, 'onnx/model_q4.onnx_data');
  assert.equal(
    rDataStart.displayLine,
    'onnx/model_q4.onnx_data · 64.2 / 255.0 MB (25%)',
  );
  assert.ok(
    rDataStart.logs.some((l) =>
      l.message.includes('[VOICE DL] Fetching onnx/model_q4.onnx_data (255.0 MB)...'),
    ),
  );

  // 4. Only once .onnx_data finishes does readyToCompile become true!
  const rDataDone = tracker.onProgress({
    status: 'done',
    file: 'onnx/model_q4.onnx_data',
    loaded: 255 * MB,
    total: 255 * MB,
  });
  assert.equal(rDataDone.readyToCompile, true);
  assert.equal(tracker.shouldRetryWithExternalDataFormat(), false);
  assert.ok(
    rDataDone.logs.some((l) =>
      l.message.includes('[VOICE DL] Done onnx/model_q4.onnx_data (255.0 MB)'),
    ),
  );
});

test('multi-shard .onnx_data_0 + .onnx_data_1 waits until ALL shards complete before compiling', () => {
  const tracker = new MultiFileDownloadTracker({
    isLlm: true,
    fromCache: false,
  });

  tracker.onProgress({ status: 'done', file: 'onnx/model_q4f16.onnx', loaded: 180 * 1024, total: 180 * 1024 });
  tracker.onProgress({ status: 'progress', file: 'onnx/model_q4f16.onnx_data_0', loaded: 50 * MB, total: 120 * MB });
  tracker.onProgress({ status: 'progress', file: 'onnx/model_q4f16.onnx_data_1', loaded: 10 * MB, total: 135 * MB });

  // Shard 0 completes, shard 1 still in progress -> MUST NOT compile yet
  const rShard0Done = tracker.onProgress({
    status: 'done',
    file: 'onnx/model_q4f16.onnx_data_0',
    loaded: 120 * MB,
    total: 120 * MB,
  });
  assert.equal(rShard0Done.readyToCompile, false);
  assert.equal(rShard0Done.activeFile, 'onnx/model_q4f16.onnx_data_1');

  // Shard 1 completes -> NOW readyToCompile is true
  const rShard1Done = tracker.onProgress({
    status: 'done',
    file: 'onnx/model_q4f16.onnx_data_1',
    loaded: 135 * MB,
    total: 135 * MB,
  });
  assert.equal(rShard1Done.readyToCompile, true);
});

test('cached LLM load never triggers unnecessary external-data retry', () => {
  const tracker = new MultiFileDownloadTracker({
    isLlm: true,
    fromCache: true,
  });
  tracker.onProgress({ status: 'done', file: 'onnx/model_q4.onnx', loaded: 140 * 1024, total: 140 * 1024 });
  assert.equal(tracker.shouldRetryWithExternalDataFormat(), false);
});

test('formatFileDownloadDisplay and isMissingExternalDataError handle edge cases cleanly', () => {
  assert.equal(
    formatFileDownloadDisplay('onnx/model_q4.onnx_data', 64.2 * MB, 255 * MB, 25.17),
    'onnx/model_q4.onnx_data · 64.2 / 255.0 MB (25%)',
  );
  assert.equal(
    isMissingExternalDataError(new Error('Failed to Deserialize tensor: external data model_q4.onnx_data missing')),
    true,
  );
  assert.equal(
    isMissingExternalDataError(new Error('MountedFiles does not contain model_q4f16.onnx_data')),
    true,
  );
  assert.equal(isMissingExternalDataError(new Error('HTTP 500 Internal Server Error')), false);
});
