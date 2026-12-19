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
  computeAdaptiveLiveEyesDelayMs,
  computeCombinedSensesProgress,
  computeLuma16x16DiffRatio,
  LIVE_EYES_ACTIVE_INTERVAL_MS,
  LIVE_EYES_CAPTURE_SIZE,
  LIVE_EYES_DIFF_THRESHOLD,
  LIVE_EYES_IDLE_INTERVAL_MS,
  LIVE_EYES_INTERVAL_MS,
  LIVE_EYES_JPEG_QUALITY,
  LIVE_EYES_MAX_INTERVAL_MS,
  LIVE_EYES_STATIC_SKIP_MAX_MS,
  miNativeSenses,
  NATIVE_SENSES_APPROX_TOTAL_MB,
  NATIVE_SENSES_FILES,
  NATIVE_SENSES_REPO,
  shouldSkipStaticLiveEyesFrame,
  verifyDownloadedFileBytes,
} from './miNativeSenses';
import { buildHfGgufUrl } from './miNativeLlm';
import { formatTransferProgressLabel } from './miNativeModelTransfer';
import {
  computeNeuralLaneTarget,
  computePacketsPerSec,
  smoothWaveformLevel,
} from './neuralWaveformMath';
import {
  extractBase64FromDataUrl,
  formatLiteRtModelDisplayName,
  formatSlot2AcceleratorBadge,
  formatSlot2DiagnosticSummary,
  formatSlot2TextInput,
  GENERIC_NPU_REFUSAL_ERROR,
  isLiteRtModelFilename,
  isQualcommNpuSensesFilename,
  isSupportedNativeModelFilename,
  LITERT_SENSES_CATALOG,
  parseLiteRtEmbeddingVector,
  shouldShowSlot2CrashDiagnostic,
  validateSlot2BackendForFile,
} from './miLiteRtSensesBridge';

test('NATIVE_SENSES_FILES contains both EmbeddingGemma 2 GGUF & Vision mmproj files with exact byte floors (290 MB & 520 MB)', () => {
  assert.equal(NATIVE_SENSES_REPO, 'ggml-org/embeddinggemma-2-GGUF');
  assert.equal(NATIVE_SENSES_FILES.length, 2);
  assert.equal(NATIVE_SENSES_FILES[0].minValidBytes, 290 * 1024 * 1024);
  assert.equal(NATIVE_SENSES_FILES[1].minValidBytes, 520 * 1024 * 1024);
  assert.equal(NATIVE_SENSES_APPROX_TOTAL_MB, 855);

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

test('verifyDownloadedFileBytes catches truncated .part downloads against minBytes and expectedContentLength', () => {
  const minBytes = 520 * 1024 * 1024;
  const fullBytes = 545 * 1024 * 1024;

  // Truncated below min floor (e.g. 58 MB corrupted partial file)
  const tiny = verifyDownloadedFileBytes(58 * 1024 * 1024, minBytes, fullBytes);
  assert.equal(tiny.ok, false);
  assert.match(tiny.reason ?? '', /truncated/i);

  // Above min floor, yet shorter than Content-Length
  const shortVsHeader = verifyDownloadedFileBytes(530 * 1024 * 1024, minBytes, fullBytes);
  assert.equal(shortVsHeader.ok, false);
  assert.match(shortVsHeader.reason ?? '', /incomplete/i);

  // Exact match passes
  const okExact = verifyDownloadedFileBytes(fullBytes, minBytes, fullBytes);
  assert.equal(okExact.ok, true);

  // Unknown contentLength (0) still passes if >= minBytes
  const okNoHeader = verifyDownloadedFileBytes(525 * 1024 * 1024, minBytes, 0);
  assert.equal(okNoHeader.ok, true);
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

test('classifyGgufFilename distinguishes all 6 catalog LLMs, catalog Senses, custom .gguf models, and ignores .part files', () => {
  assert.equal(classifyGgufFilename('LFM3-1.7B-Q4_K_M.gguf'), 'catalog_llm');
  assert.equal(classifyGgufFilename('gemma-3-1b-it-Q4_K_M.gguf'), 'catalog_llm');
  assert.equal(classifyGgufFilename('Llama-3.2-3B-Instruct-Q4_K_M.gguf'), 'catalog_llm');
  assert.equal(classifyGgufFilename('gemma-4-E2B-it-Q4_K_M.gguf'), 'catalog_llm');
  assert.equal(classifyGgufFilename('lfm2.5-1.2b-instruct-q4_k_m.gguf'), 'catalog_llm');
  assert.equal(classifyGgufFilename('embeddinggemma-2-Q8_0.gguf'), 'catalog_senses');
  assert.equal(classifyGgufFilename('mmproj-embeddinggemma-2-Q8_0.gguf'), 'catalog_senses');
  assert.equal(classifyGgufFilename('Qwen3-1.7B-Q4_K_M.gguf'), 'custom_llm');
  assert.equal(classifyGgufFilename('LFM3-1.7B-Q4_K_M.gguf.part'), 'unknown');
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
    remainingApproxBytes: 545 * 1024 * 1024,
  });
  assert.equal(midFirst.percent, 18);

  const midSecond = computeCombinedSensesProgress({
    completedBytesBeforeCurrent: 310 * 1024 * 1024,
    currentFileDownloadedBytes: 272.5 * 1024 * 1024,
    currentFileTotalBytes: 545 * 1024 * 1024,
    remainingApproxBytes: 0,
  });
  assert.equal(midSecond.percent, 68);
});

test('miNativeSenses supports setLlmBusy pause gate, defaults Live Eyes On, and stays inert on Web/Node', async () => {
  assert.equal(LIVE_EYES_CAPTURE_SIZE, 192);
  assert.equal(LIVE_EYES_JPEG_QUALITY, 0.68);
  assert.equal(LIVE_EYES_ACTIVE_INTERVAL_MS, 350);
  assert.equal(LIVE_EYES_IDLE_INTERVAL_MS, 1000);
  assert.equal(LIVE_EYES_INTERVAL_MS, 350);
  assert.equal(LIVE_EYES_MAX_INTERVAL_MS, 2000);
  assert.equal(LIVE_EYES_STATIC_SKIP_MAX_MS, 2500);
  assert.equal(LIVE_EYES_DIFF_THRESHOLD, 0.006);

  assert.equal(miNativeSenses.isLlmBusy(), false);
  miNativeSenses.setLlmBusy(true);
  assert.equal(miNativeSenses.isLlmBusy(), true);
  miNativeSenses.setLlmBusy(false);
  assert.equal(miNativeSenses.isLlmBusy(), false);

  const snap = miNativeSenses.getSnapshot();
  assert.equal(snap.isNativePlatform, false);
  assert.equal(snap.port, LLAMA_EMBED_PORT);
  assert.equal(snap.liveEyesEnabled, true);
  assert.equal(miNativeSenses.isReady(), false);

  const emb = await miNativeSenses.embedText('hello');
  assert.equal(emb, null);
});

test('computeAdaptiveLiveEyesDelayMs enforces 350ms active, 1000ms idle, 3x latency duty floor, and 2000ms cap', () => {
  assert.equal(computeAdaptiveLiveEyesDelayMs(true, 80), 350);
  assert.equal(computeAdaptiveLiveEyesDelayMs(false, 80), 1000);
  // Duty-cycle floor: 220ms * 3 = 660ms > 350ms active target
  assert.equal(computeAdaptiveLiveEyesDelayMs(true, 220), 660);
  // Duty-cycle floor: 450ms * 3 = 1350ms > 1000ms idle target
  assert.equal(computeAdaptiveLiveEyesDelayMs(false, 450), 1350);
  // Strict cap at 2000ms even if a slow embed took 900ms
  assert.equal(computeAdaptiveLiveEyesDelayMs(true, 900), 2000);
});

test('computeLuma16x16DiffRatio and shouldSkipStaticLiveEyesFrame skip static frames under 0.6% within 2.5s', () => {
  const w = 32;
  const h = 32;
  const frameA = new Uint8Array(w * h * 4);
  const frameB = new Uint8Array(w * h * 4);
  frameA.fill(180);
  frameB.fill(180);
  const prev = new Uint8Array(256);
  const curr = new Uint8Array(256);

  // First frame always reports diff 1.0
  const firstDiff = computeLuma16x16DiffRatio(frameA, w, h, prev, curr, false);
  assert.equal(firstDiff, 1.0);
  prev.set(curr);

  // Identical frame yields 0 diff -> skipped while under 2.5s
  const staticDiff = computeLuma16x16DiffRatio(frameB, w, h, prev, curr, true);
  assert.equal(staticDiff, 0);
  assert.equal(shouldSkipStaticLiveEyesFrame(staticDiff, 1200), true);
  // Heartbeat forces embed once 2.5s elapses
  assert.equal(shouldSkipStaticLiveEyesFrame(staticDiff, 2600), false);

  // Meaningful change (> 0.6%) is never skipped
  frameB.fill(210);
  const movedDiff = computeLuma16x16DiffRatio(frameB, w, h, prev, curr, true);
  assert.ok(movedDiff > 0.05);
  assert.equal(shouldSkipStaticLiveEyesFrame(movedDiff, 400), false);
});

test('LITERT_SENSES_CATALOG points to official ungated EmbeddingGemma 2 440M .litertlm with 360 MB floor', () => {
  assert.equal(
    LITERT_SENSES_CATALOG.url,
    'https://huggingface.co/litert-community/embeddinggemma-2-text-vision-440m-litert-lm/resolve/main/embeddinggemma-2-text-vision-440m.litertlm',
  );
  assert.equal(LITERT_SENSES_CATALOG.filename, 'embeddinggemma-2-text-vision-440m.litertlm');
  assert.equal(LITERT_SENSES_CATALOG.minValidBytes, 360_000_000);
  assert.equal(LITERT_SENSES_CATALOG.approxSizeMb, 388);

  // Verify byte floor catches truncated .litertlm downloads and accepts full ~388 MB file
  assert.equal(verifyDownloadedFileBytes(120_000_000, LITERT_SENSES_CATALOG.minValidBytes).ok, false);
  assert.equal(verifyDownloadedFileBytes(388_000_000, LITERT_SENSES_CATALOG.minValidBytes).ok, true);
});

test('isLiteRtModelFilename and isSupportedNativeModelFilename accept .litertlm/.gguf case-insensitively and block traversal', () => {
  assert.equal(isLiteRtModelFilename('embeddinggemma-2-text-vision-440m.litertlm'), true);
  assert.equal(
    isLiteRtModelFilename('embeddinggemma-2-text-vision-440m_Qualcomm_SM8750.LITERTLM'),
    true,
  );
  assert.equal(isLiteRtModelFilename('LFM3-1.7B-Q4_K_M.gguf'), false);
  assert.equal(isLiteRtModelFilename('../evil.litertlm'), false);
  assert.equal(isLiteRtModelFilename('sub/model.litertlm'), false);

  assert.equal(isSupportedNativeModelFilename('LFM3-1.7B-Q4_K_M.gguf'), true);
  assert.equal(isSupportedNativeModelFilename('embeddinggemma-2-text-vision-440m.litertlm'), true);
  assert.equal(isSupportedNativeModelFilename('model.litertlm.part'), false);
  assert.equal(isSupportedNativeModelFilename('notes.txt'), false);

  assert.match(
    formatLiteRtModelDisplayName('embeddinggemma-2-text-vision-440m_Qualcomm_SM8750.litertlm'),
    /Qualcomm NPU/i,
  );
});

test('formatSlot2AcceleratorBadge, extractBase64FromDataUrl, and parseLiteRtEmbeddingVector handle LiteRT & llama.cpp outputs', () => {
  assert.equal(
    formatSlot2AcceleratorBadge({ activeEngine: 'litert', activeBackend: 'NPU', latencyMs: 12 }),
    'LiteRT · NPU · 12ms',
  );
  assert.equal(
    formatSlot2AcceleratorBadge({ activeEngine: 'litert', activeBackend: 'GPU', latencyMs: 18 }),
    'LiteRT · GPU · 18ms',
  );
  assert.equal(
    formatSlot2AcceleratorBadge({ activeEngine: 'llamacpp', activeBackend: 'CPU', latencyMs: 45 }),
    'llama.cpp · CPU · 45ms',
  );
  assert.equal(
    formatSlot2AcceleratorBadge({ activeEngine: null, activeBackend: null, latencyMs: 0 }),
    null,
  );

  assert.equal(extractBase64FromDataUrl('data:image/jpeg;base64,QUJDMTIz'), 'QUJDMTIz');
  assert.equal(extractBase64FromDataUrl('QUJDMTIz'), 'QUJDMTIz');

  const raw = new Array(768).fill(0);
  raw[0] = 6;
  raw[1] = 8;
  const vec = parseLiteRtEmbeddingVector(raw, 768);
  assert.ok(vec);
  assert.equal(vec.length, 768);
  assert.ok(Math.abs(vec[0] - 0.6) < 1e-5);
  assert.ok(Math.abs(vec[1] - 0.8) < 1e-5);
  assert.equal(parseLiteRtEmbeddingVector([0, 0, 0], 768), null);
});

test('miNativeSenses switches engineMode & preferredBackend cleanly on Web/Node without crashing', () => {
  miNativeSenses.setEngineMode('llamacpp');
  assert.equal(miNativeSenses.getSnapshot().engineMode, 'llamacpp');
  miNativeSenses.setEngineMode('litert');
  assert.equal(miNativeSenses.getSnapshot().engineMode, 'litert');

  miNativeSenses.setPreferredBackend('npu');
  assert.equal(miNativeSenses.getSnapshot().preferredBackend, 'npu');
  miNativeSenses.setPreferredBackend('auto');
  assert.equal(miNativeSenses.getSnapshot().preferredBackend, 'auto');

  miNativeSenses.selectLiteRtFile('embeddinggemma-2-text-vision-440m_Qualcomm_SM8750.litertlm');
  assert.equal(
    miNativeSenses.getSnapshot().selectedLiteRtFilename,
    'embeddinggemma-2-text-vision-440m_Qualcomm_SM8750.litertlm',
  );
  miNativeSenses.selectLiteRtFile(LITERT_SENSES_CATALOG.filename);
});

test('validateSlot2BackendForFile refuses NPU on generic embeddinggemma-2-740m.litertlm and allows SM8750 NPU bundles', () => {
  assert.equal(isQualcommNpuSensesFilename('embeddinggemma-2-740m.litertlm'), false);
  assert.equal(isQualcommNpuSensesFilename('embeddinggemma-2-740m_qualcomm_sm8750.litertlm'), true);
  assert.equal(isQualcommNpuSensesFilename('embeddinggemma-2-text-vision-440m_Qualcomm.litertlm'), true);
  assert.equal(
    formatLiteRtModelDisplayName('embeddinggemma-2-740m.litertlm'),
    'EmbeddingGemma 2 740M (Generic CPU/GPU)',
  );

  const genericNpu = validateSlot2BackendForFile('embeddinggemma-2-740m.litertlm', 'npu');
  assert.equal(genericNpu.ok, false);
  assert.equal(genericNpu.error, GENERIC_NPU_REFUSAL_ERROR);

  const genericAuto = validateSlot2BackendForFile('embeddinggemma-2-740m.litertlm', 'auto');
  assert.equal(genericAuto.ok, true);
  assert.equal(genericAuto.effectiveBackend, 'cpu');

  const genericGpu = validateSlot2BackendForFile('embeddinggemma-2-740m.litertlm', 'gpu');
  assert.equal(genericGpu.ok, true);
  assert.equal(genericGpu.effectiveBackend, 'gpu');

  const sm8750Npu = validateSlot2BackendForFile('embeddinggemma-2-740m_qualcomm_sm8750.litertlm', 'npu');
  assert.equal(sm8750Npu.ok, true);
  assert.equal(sm8750Npu.effectiveBackend, 'npu');
  assert.equal(sm8750Npu.error, null);
});

test('formatSlot2TextInput applies exact EmbeddingGemma 2 prefixes idempotently without double-prefixing', () => {
  assert.equal(
    formatSlot2TextInput('hello meadow', 'query'),
    'task: search result | query: hello meadow',
  );
  assert.equal(
    formatSlot2TextInput('we played with the blue ball', 'memory'),
    'title: none | text: we played with the blue ball',
  );
  assert.equal(
    formatSlot2TextInput('task: search result | query: already prefixed', 'query'),
    'task: search result | query: already prefixed',
  );
  assert.equal(
    formatSlot2TextInput('title: none | text: already stored', 'memory'),
    'title: none | text: already stored',
  );
});

test('miNativeSenses surfaces exact generic-bundle NPU refusal error and clears it when switching back to CPU', () => {
  miNativeSenses.selectLiteRtFile('embeddinggemma-2-740m.litertlm');
  miNativeSenses.setPreferredBackend('npu');
  assert.equal(miNativeSenses.getSnapshot().lastError, GENERIC_NPU_REFUSAL_ERROR);

  miNativeSenses.setPreferredBackend('cpu');
  assert.equal(miNativeSenses.getSnapshot().lastError, null);
  miNativeSenses.selectLiteRtFile(LITERT_SENSES_CATALOG.filename);
});

test('shouldShowSlot2CrashDiagnostic and multimodalTowersEnabled safe text-only boot work cleanly', () => {
  assert.equal(shouldShowSlot2CrashDiagnostic(null), false);
  assert.equal(shouldShowSlot2CrashDiagnostic({ stage: '' }), false);
  assert.equal(shouldShowSlot2CrashDiagnostic({ stage: 'stage_6_ready' }), false);
  assert.equal(
    shouldShowSlot2CrashDiagnostic({
      stage: 'stage_4_initialize',
      modelName: 'embeddinggemma-2-740m.litertlm',
      fileBytes: 485 * 1024 * 1024,
      backend: 'CPU',
      multimodalTowers: false,
    }),
    true,
  );
  assert.equal(
    formatSlot2DiagnosticSummary({
      stage: 'stage_4_initialize',
      modelName: 'embeddinggemma-2-740m.litertlm',
      fileBytes: 485 * 1024 * 1024,
      backend: 'CPU',
      multimodalTowers: false,
    }),
    'stage=stage_4_initialize · embeddinggemma-2-740m.litertlm · 485 MB · CPU · Text-Only',
  );

  // Defaults to safe text-only boot (false) and toggles cleanly
  assert.equal(miNativeSenses.getSnapshot().multimodalTowersEnabled, false);
  miNativeSenses.setMultimodalTowersEnabled(true);
  assert.equal(miNativeSenses.getSnapshot().multimodalTowersEnabled, true);
  miNativeSenses.setMultimodalTowersEnabled(false);
  assert.equal(miNativeSenses.getSnapshot().multimodalTowersEnabled, false);
});




