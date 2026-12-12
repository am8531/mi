import assert from 'node:assert/strict';
import test from 'node:test';
import {
  detectDtypeFromFilePath,
  getDefaultQuantizationForModel,
  getFriendlyModelName,
  getValidQuantizationsForModel,
  isDtypeCompatibleWithBackend,
  isModelDtypeCached,
  isWebGpuRuntimeError,
  parseHfCacheUrl,
  planBackendsForSingleQuantization,
  readCachedResponseSizeHeaderOnly,
  selectSafeDtypes,
  selectUrlsToDeleteForOtherQuantizations,
  summarizeCacheEntries,
} from './onnxCacheInspector';

test('parseHfCacheUrl parses HF weights, configs, dtypes, and runtime WASM assets', () => {
  const bgeWeight = parseHfCacheUrl(
    'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/onnx/model_fp16.onnx',
    218 * 1024 * 1024,
  );
  assert.equal(bgeWeight.modelId, 'Xenova/bge-base-en-v1.5');
  assert.equal(bgeWeight.filePath, 'onnx/model_fp16.onnx');
  assert.equal(bgeWeight.isOnnxWeight, true);
  assert.equal(bgeWeight.isConfigOrTokenizer, false);
  assert.equal(bgeWeight.detectedDtype, 'fp16');
  assert.equal(bgeWeight.isRuntimeAsset, false);

  const bgeCfg = parseHfCacheUrl(
    'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/config.json',
    1024,
  );
  assert.equal(bgeCfg.modelId, 'Xenova/bge-base-en-v1.5');
  assert.equal(bgeCfg.isOnnxWeight, false);
  assert.equal(bgeCfg.isConfigOrTokenizer, true);

  const gemmaQ4 = parseHfCacheUrl(
    'https://huggingface.co/onnx-community/gemma-3-1b-it-ONNX-GQA/resolve/main/onnx/model_q4.onnx',
    840 * 1024 * 1024,
  );
  assert.equal(gemmaQ4.modelId, 'onnx-community/gemma-3-1b-it-ONNX-GQA');
  assert.equal(gemmaQ4.detectedDtype, 'q4');

  const ortWasm = parseHfCacheUrl(
    'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm',
    18 * 1024 * 1024,
  );
  assert.equal(ortWasm.isRuntimeAsset, true);
  assert.equal(ortWasm.modelId, null);

  assert.equal(detectDtypeFromFilePath('onnx/model_quantized.onnx'), 'q8');
  assert.equal(detectDtypeFromFilePath('onnx/model_q4f16.onnx_data'), 'q4f16');
  assert.equal(detectDtypeFromFilePath('onnx/vision_model.onnx'), 'fp32');
});

test('summarizeCacheEntries groups complete, partial, unselected models, runtime WASM, and orphans', () => {
  const MB = 1024 * 1024;
  const report = summarizeCacheEntries([
    // Complete BGE-Base (fp16)
    {
      url: 'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/onnx/model_fp16.onnx',
      sizeBytes: 210 * MB,
    },
    {
      url: 'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/config.json',
      sizeBytes: 2048,
    },
    {
      url: 'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/tokenizer.json',
      sizeBytes: 1 * MB,
    },
    // Complete older/unselected Gemma 3 1B (q4)
    {
      url: 'https://huggingface.co/onnx-community/gemma-3-1b-it-ONNX-GQA/resolve/main/onnx/model_q4.onnx',
      sizeBytes: 842 * MB,
    },
    {
      url: 'https://huggingface.co/onnx-community/gemma-3-1b-it-ONNX-GQA/resolve/main/config.json',
      sizeBytes: 4096,
    },
    // Partial CLIP-Large (only config, missing .onnx weights)
    {
      url: 'https://huggingface.co/Xenova/clip-vit-large-patch14/resolve/main/config.json',
      sizeBytes: 4096,
    },
    // Cached WASM runtime asset
    {
      url: 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm',
      sizeBytes: 14 * MB,
    },
    // Orphaned non-HF entry
    {
      url: 'https://example.invalid/stale/junk.bin',
      sizeBytes: 1234,
    },
  ]);

  assert.equal(report.models.length, 3);
  // Sorted largest first: Gemma 3 -> BGE-Base -> CLIP-Large
  assert.equal(report.models[0].modelId, 'onnx-community/gemma-3-1b-it-ONNX-GQA');
  assert.equal(report.models[0].status, 'cached');
  assert.deepEqual(report.models[0].dtypes, ['q4']);
  assert.equal(report.models[0].sizeMb, 842);

  assert.equal(report.models[1].modelId, 'Xenova/bge-base-en-v1.5');
  assert.equal(report.models[1].status, 'cached');
  assert.deepEqual(report.models[1].dtypes, ['fp16']);
  assert.equal(report.models[1].fileCount, 3);

  assert.equal(report.models[2].modelId, 'Xenova/clip-vit-large-patch14');
  assert.equal(report.models[2].status, 'partial');
  assert.deepEqual(report.partialModelIds, ['Xenova/clip-vit-large-patch14']);
  assert.equal(report.runtimeMb, 14);
  assert.deepEqual(report.orphanedUrls, ['https://example.invalid/stale/junk.bin']);
});

test('selectSafeDtypes enforces safe WebGPU dtypes and reuses compatible cached dtypes first', () => {
  // 1. Gemma 3 1B MUST ALWAYS use q4 on WebGPU (NEVER q4f16, even if shaderF16=true or q4f16 was cached)
  const gemmaWebGpu = selectSafeDtypes({
    kind: 'llm',
    modelId: 'onnx-community/gemma-3-1b-it-ONNX-GQA',
    device: 'webgpu',
    shaderF16: true,
    cachedDtypes: ['q4f16'],
  });
  assert.deepEqual(gemmaWebGpu, ['q4']);
  assert.equal(
    isDtypeCompatibleWithBackend({
      kind: 'llm',
      modelId: 'onnx-community/gemma-3-1b-it-ONNX-GQA',
      device: 'webgpu',
      dtype: 'q4f16',
      shaderF16: true,
    }),
    false,
  );

  // 2. CLIP & BGE MUST NEVER use q8 on WebGPU
  const bgeWebGpuF16 = selectSafeDtypes({
    kind: 'ears',
    modelId: 'Xenova/bge-base-en-v1.5',
    device: 'webgpu',
    shaderF16: true,
    cachedDtypes: ['q8'],
  });
  assert.equal(bgeWebGpuF16.includes('q8'), false);
  assert.deepEqual(bgeWebGpuF16, ['fp16', 'fp32']);

  const clipWebGpuNoF16 = selectSafeDtypes({
    kind: 'eyes',
    modelId: 'Xenova/clip-vit-base-patch16',
    device: 'webgpu',
    shaderF16: false,
    cachedDtypes: ['fp16', 'q8'],
  });
  assert.deepEqual(clipWebGpuNoF16, ['fp32']);

  // 3. Reuses already-cached compatible dtype FIRST (prevents duplicate 500MB download!)
  const bgeReuseFp32 = selectSafeDtypes({
    kind: 'ears',
    modelId: 'Xenova/bge-base-en-v1.5',
    device: 'webgpu',
    shaderF16: true,
    cachedDtypes: ['fp32'],
  });
  assert.equal(bgeReuseFp32[0], 'fp32');

  const qwenReuseQ4 = selectSafeDtypes({
    kind: 'llm',
    modelId: 'onnx-community/Qwen3-0.6B-ONNX',
    device: 'webgpu',
    shaderF16: true,
    cachedDtypes: ['q4'],
  });
  assert.equal(qwenReuseQ4[0], 'q4');

  // 4. Qwen3 on WebGPU uses q4f16 when shaderF16=true, else q4; on WASM uses q4
  assert.deepEqual(
    selectSafeDtypes({
      kind: 'llm',
      modelId: 'onnx-community/Qwen3-0.6B-ONNX',
      device: 'webgpu',
      shaderF16: true,
    }),
    ['q4f16', 'q4'],
  );
  assert.deepEqual(
    selectSafeDtypes({
      kind: 'llm',
      modelId: 'onnx-community/Qwen3-0.6B-ONNX',
      device: 'webgpu',
      shaderF16: false,
    }),
    ['q4'],
  );
  assert.deepEqual(
    selectSafeDtypes({
      kind: 'llm',
      modelId: 'onnx-community/Qwen3-0.6B-ONNX',
      device: 'wasm',
      shaderF16: true,
    }),
    ['q4'],
  );

  // 5. BGE & CLIP on WASM prefer q8
  assert.deepEqual(
    selectSafeDtypes({
      kind: 'ears',
      modelId: 'Xenova/bge-base-en-v1.5',
      device: 'wasm',
      shaderF16: false,
    }),
    ['q8', 'fp32'],
  );
});

test('getValidQuantizationsForModel & getDefaultQuantizationForModel respect Gemma 3 guard and hardware defaults', () => {
  // Gemma 3 hides q4f16 completely, even if probed list includes it
  assert.deepEqual(
    getValidQuantizationsForModel('llm', 'onnx-community/gemma-3-1b-it-ONNX-GQA', [
      'q4f16',
      'q4',
      'q8',
    ]),
    ['q4', 'q8'],
  );
  // Qwen3 allows q4f16/q4/q8 and intersects with probed list
  assert.deepEqual(
    getValidQuantizationsForModel('llm', 'onnx-community/Qwen3-0.6B-ONNX', ['q4f16', 'q4']),
    ['q4f16', 'q4'],
  );
  // Ears/Eyes default curated list includes q8, q4, fp32, fp16
  assert.deepEqual(getValidQuantizationsForModel('ears', 'Xenova/bge-base-en-v1.5'), [
    'q8',
    'q4',
    'fp32',
    'fp16',
  ]);
  // Intersects with probed list when valid dtypes match
  assert.deepEqual(
    getValidQuantizationsForModel('eyes', 'Xenova/clip-vit-base-patch16', ['fp32']),
    ['fp32'],
  );
  // Fallback to curated list if probe returns nothing matching
  assert.deepEqual(
    getValidQuantizationsForModel('eyes', 'Xenova/clip-vit-base-patch16', ['bnb4']),
    ['q8', 'q4', 'fp32', 'fp16'],
  );

  // Defaults
  assert.equal(getDefaultQuantizationForModel('ears', 'Xenova/bge-base-en-v1.5', true, true), 'q8');
  assert.equal(
    getDefaultQuantizationForModel('eyes', 'Xenova/clip-vit-base-patch16', true, true),
    'q8',
  );
  assert.equal(
    getDefaultQuantizationForModel('llm', 'onnx-community/gemma-3-1b-it-ONNX-GQA', true, true),
    'q4',
  );
  assert.equal(
    getDefaultQuantizationForModel('llm', 'onnx-community/Qwen3-0.6B-ONNX', true, true),
    'q4f16',
  );
  assert.equal(
    getDefaultQuantizationForModel('llm', 'onnx-community/Qwen3-0.6B-ONNX', true, false),
    'q4',
  );

  // LFM2.5-350M-ONNX (Recommended Android APK Voice): friendly name, q4f16/q4/q8 options, q4f16 default on WebGPU+f16 else q4
  assert.equal(getFriendlyModelName('onnx-community/LFM2.5-350M-ONNX'), 'LFM2.5-350M Voice');
  assert.deepEqual(
    getValidQuantizationsForModel('llm', 'onnx-community/LFM2.5-350M-ONNX'),
    ['q4f16', 'q4', 'q8'],
  );
  assert.equal(
    getDefaultQuantizationForModel('llm', 'onnx-community/LFM2.5-350M-ONNX', true, true),
    'q4f16',
  );
  assert.equal(
    getDefaultQuantizationForModel('llm', 'onnx-community/LFM2.5-350M-ONNX', true, false),
    'q4',
  );
  assert.deepEqual(
    selectSafeDtypes({
      kind: 'llm',
      modelId: 'onnx-community/LFM2.5-350M-ONNX',
      device: 'webgpu',
      shaderF16: true,
    }),
    ['q4f16', 'q4'],
  );
});

test('planBackendsForSingleQuantization enforces single-quant lock and smart WASM/WebGPU routing', () => {
  // Ears q8 in Auto -> directly on locally-bundled WASM only
  const earsQ8 = planBackendsForSingleQuantization({
    kind: 'ears',
    modelId: 'Xenova/bge-base-en-v1.5',
    dtype: 'q8',
    computeBackend: 'auto',
    webgpuAvailable: true,
    shaderF16: true,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(earsQ8.chain, ['wasm']);
  assert.equal(earsQ8.canFallbackToWasmSameFile, true);
  assert.equal(earsQ8.blockedReason, null);

  // Eyes q8 in Auto -> directly on locally-bundled WASM only
  const eyesQ8 = planBackendsForSingleQuantization({
    kind: 'eyes',
    modelId: 'Xenova/clip-vit-base-patch16',
    dtype: 'q8',
    computeBackend: 'auto',
    webgpuAvailable: true,
    shaderF16: true,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(eyesQ8.chain, ['wasm']);
  assert.equal(eyesQ8.canFallbackToWasmSameFile, true);
  assert.equal(eyesQ8.blockedReason, null);

  // Ears fp32 with WebGPU Ready -> WebGPU first, automatic WASM fallback
  const earsFp32Gpu = planBackendsForSingleQuantization({
    kind: 'ears',
    modelId: 'Xenova/bge-base-en-v1.5',
    dtype: 'fp32',
    computeBackend: 'auto',
    webgpuAvailable: true,
    shaderF16: false,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(earsFp32Gpu.chain, ['webgpu', 'wasm']);
  assert.equal(earsFp32Gpu.canFallbackToWasmSameFile, true);
  assert.equal(earsFp32Gpu.blockedReason, null);

  // Eyes q4 with WebGPU Ready -> WebGPU first, automatic WASM fallback
  const eyesQ4Gpu = planBackendsForSingleQuantization({
    kind: 'eyes',
    modelId: 'Xenova/clip-vit-base-patch16',
    dtype: 'q4',
    computeBackend: 'auto',
    webgpuAvailable: true,
    shaderF16: true,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(eyesQ4Gpu.chain, ['webgpu', 'wasm']);
  assert.equal(eyesQ4Gpu.canFallbackToWasmSameFile, true);
  assert.equal(eyesQ4Gpu.blockedReason, null);

  // Ears fp32 when WebGPU unavailable -> WASM fallback directly
  const earsFp32Cpu = planBackendsForSingleQuantization({
    kind: 'ears',
    modelId: 'Xenova/bge-base-en-v1.5',
    dtype: 'fp32',
    computeBackend: 'auto',
    webgpuAvailable: false,
    shaderF16: false,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(earsFp32Cpu.chain, ['wasm']);
  assert.equal(earsFp32Cpu.canFallbackToWasmSameFile, true);
  assert.equal(earsFp32Cpu.blockedReason, null);

  // Ears fp16 without shader-f16 -> blocked with 1-tap switch suggestion to q8 (NEVER silent swap!)
  const earsFp16Blocked = planBackendsForSingleQuantization({
    kind: 'ears',
    modelId: 'Xenova/bge-base-en-v1.5',
    dtype: 'fp16',
    computeBackend: 'auto',
    webgpuAvailable: true,
    shaderF16: false,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(earsFp16Blocked.chain, []);
  assert.equal(earsFp16Blocked.suggestedSwitchDtype, 'q8');
  assert.ok(earsFp16Blocked.blockedReason);

  // Gemma 3 q4f16 -> ALWAYS blocked with switch suggestion to q4
  const gemmaBlocked = planBackendsForSingleQuantization({
    kind: 'llm',
    modelId: 'onnx-community/gemma-3-1b-it-ONNX-GQA',
    dtype: 'q4f16',
    computeBackend: 'auto',
    webgpuAvailable: true,
    shaderF16: true,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(gemmaBlocked.chain, []);
  assert.equal(gemmaBlocked.suggestedSwitchDtype, 'q4');
  assert.ok(gemmaBlocked.blockedReason?.includes('Gemma 3'));

  // Qwen3 q4 in Auto with WebGPU -> WebGPU first, same-file WASM fallback allowed
  const qwenQ4 = planBackendsForSingleQuantization({
    kind: 'llm',
    modelId: 'onnx-community/Qwen3-0.6B-ONNX',
    dtype: 'q4',
    computeBackend: 'auto',
    webgpuAvailable: true,
    shaderF16: true,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(qwenQ4.chain, ['webgpu', 'wasm']);
  assert.equal(qwenQ4.canFallbackToWasmSameFile, true);
  assert.equal(qwenQ4.blockedReason, null);

  // Qwen3 q4f16 in Auto with WebGPU+f16 -> WebGPU only, no silent WASM download, suggests q4 on failure
  const qwenQ4f16 = planBackendsForSingleQuantization({
    kind: 'llm',
    modelId: 'onnx-community/Qwen3-0.6B-ONNX',
    dtype: 'q4f16',
    computeBackend: 'auto',
    webgpuAvailable: true,
    shaderF16: true,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(qwenQ4f16.chain, ['webgpu']);
  assert.equal(qwenQ4f16.canFallbackToWasmSameFile, false);
  assert.equal(qwenQ4f16.suggestedSwitchDtype, 'q4');
  assert.equal(qwenQ4f16.blockedReason, null);

  // WASM preference blocks WebGPU-only q4f16 cleanly
  const wasmBlocksQ4f16 = planBackendsForSingleQuantization({
    kind: 'llm',
    modelId: 'onnx-community/Qwen3-0.6B-ONNX',
    dtype: 'q4f16',
    computeBackend: 'wasm',
    webgpuAvailable: true,
    shaderF16: true,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(wasmBlocksQ4f16.chain, []);
  assert.equal(wasmBlocksQ4f16.suggestedSwitchDtype, 'q4');
  assert.ok(wasmBlocksQ4f16.blockedReason);

  // EmbeddingGemma 2 defaults to WASM even when WebGPU is available so Three.js stays at 60 FPS
  const unifiedDefaultWasm = planBackendsForSingleQuantization({
    kind: 'unified',
    modelId: 'onnx-community/embeddinggemma-2-ONNX',
    dtype: 'q4',
    computeBackend: 'auto',
    webgpuAvailable: true,
    shaderF16: true,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(unifiedDefaultWasm.chain, ['wasm']);
  assert.equal(unifiedDefaultWasm.blockedReason, null);

  // Explicit unifiedBackend: 'webgpu' routes EmbeddingGemma 2 to WebGPU with WASM fallback in Auto
  const unifiedOptInWebgpu = planBackendsForSingleQuantization({
    kind: 'unified',
    modelId: 'onnx-community/embeddinggemma-2-ONNX',
    dtype: 'q4',
    computeBackend: 'auto',
    unifiedBackend: 'webgpu',
    webgpuAvailable: true,
    shaderF16: true,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(unifiedOptInWebgpu.chain, ['webgpu', 'wasm']);
  assert.equal(unifiedOptInWebgpu.blockedReason, null);
});

test('isModelDtypeCached & selectUrlsToDeleteForOtherQuantizations preserve configs and other models', () => {
  const MB = 1024 * 1024;
  const urls = [
    'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/onnx/model_quantized.onnx',
    'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/onnx/model_fp16.onnx',
    'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/onnx/model_fp16.onnx_data',
    'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/config.json',
    'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/tokenizer.json',
    'https://huggingface.co/Xenova/clip-vit-base-patch16/resolve/main/onnx/model_fp16.onnx',
    'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm',
  ];

  const report = summarizeCacheEntries(
    urls.map((url) => ({ url, sizeBytes: 10 * MB })),
  );
  assert.equal(isModelDtypeCached(report, 'Xenova/bge-base-en-v1.5', 'q8'), true);
  assert.equal(isModelDtypeCached(report, 'Xenova/bge-base-en-v1.5', 'fp16'), true);
  assert.equal(isModelDtypeCached(report, 'Xenova/bge-base-en-v1.5', 'q4'), false);
  // CLIP has no config.json in this fixture -> partial -> NOT cached
  assert.equal(isModelDtypeCached(report, 'Xenova/clip-vit-base-patch16', 'fp16'), false);

  const toDelete = selectUrlsToDeleteForOtherQuantizations(
    urls,
    'Xenova/bge-base-en-v1.5',
    'q8',
  );
  assert.deepEqual(toDelete, [
    'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/onnx/model_fp16.onnx',
    'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/onnx/model_fp16.onnx_data',
  ]);
});

test('isWebGpuRuntimeError identifies WebGPU pipeline/buffer/OOM/timeout crashes without false positives', () => {
  assert.equal(
    isWebGpuRuntimeError(
      new TypeError(
        "Failed to execute 'setPipeline' on 'GPUComputePassEncoder': parameter 1 is not of type 'GPUComputePipeline'.",
      ),
    ),
    true,
  );
  assert.equal(isWebGpuRuntimeError(new Error('GPUBuffer allocation failed: Out of Memory')), true);
  assert.equal(isWebGpuRuntimeError(new Error('GPUDeviceLostInfo: Device is lost')), true);
  assert.equal(
    isWebGpuRuntimeError(new Error('ONNX WebGPU compile timed out after 25s')),
    true,
  );
  assert.equal(isWebGpuRuntimeError(new Error('HTTP 404 Not Found fetching config.json')), false);
  assert.equal(isWebGpuRuntimeError(new Error('Failed to fetch')), false);
});

test('split .onnx_data and .onnx_data_* shards are paired for size, deletion, and partial LLM detection', () => {
  const MB = 1024 * 1024;
  assert.equal(detectDtypeFromFilePath('onnx/model_q4f16.onnx_data'), 'q4f16');
  assert.equal(detectDtypeFromFilePath('onnx/model_q4f16.onnx_data_0'), 'q4f16');
  assert.equal(detectDtypeFromFilePath('onnx/model_q4.onnx_data_1'), 'q4');
  assert.equal(detectDtypeFromFilePath('onnx/model_fp16.onnx_data_0'), 'fp16');

  const urls = [
    {
      url: 'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/config.json',
      sizeBytes: 2048,
    },
    {
      url: 'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/onnx/model_fp16.onnx',
      sizeBytes: 200 * 1024,
    },
    {
      url: 'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/onnx/model_fp16.onnx_data_0',
      sizeBytes: 220 * MB,
    },
    {
      url: 'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/onnx/model_q4.onnx',
      sizeBytes: 140 * 1024,
    },
    {
      url: 'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/onnx/model_q4.onnx_data',
      sizeBytes: 276 * MB,
    },
  ];

  const report = summarizeCacheEntries(urls);
  assert.equal(report.models.length, 1);
  assert.equal(report.models[0].status, 'cached');
  // Exact total MB includes BOTH .onnx_data and .onnx_data_0 external weights
  assert.ok(report.models[0].sizeMb >= 496);
  assert.deepEqual(report.models[0].dtypes, ['fp16', 'q4']);

  // Replacing fp16 -> q4 deletes BOTH model_fp16.onnx AND model_fp16.onnx_data_0 (zero 200MB+ orphans!)
  const toDelete = selectUrlsToDeleteForOtherQuantizations(
    urls.map((u) => u.url),
    'onnx-community/LFM2.5-350M-ONNX',
    'q4',
  );
  assert.deepEqual(toDelete, [
    'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/onnx/model_fp16.onnx',
    'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/onnx/model_fp16.onnx_data_0',
  ]);

  // Interrupted LFM2.5 cache with ONLY 140 KB graph and NO .onnx_data* is flagged as `partial`
  const partialReport = summarizeCacheEntries([
    {
      url: 'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/config.json',
      sizeBytes: 2048,
    },
    {
      url: 'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/onnx/model_q4.onnx',
      sizeBytes: 140 * 1024,
    },
  ]);
  assert.equal(partialReport.models[0].status, 'partial');
  assert.deepEqual(partialReport.partialModelIds, ['onnx-community/LFM2.5-350M-ONNX']);
});

test('EmbeddingGemma 2 enforces q4/q8-only guard, blocks fp16/q4f16, and tracks split .onnx_data weights', () => {
  const modelId = 'onnx-community/embeddinggemma-2-ONNX';
  assert.equal(getFriendlyModelName(modelId), 'EmbeddingGemma 2 (Unified 768d)');
  assert.deepEqual(
    getValidQuantizationsForModel('unified', modelId, ['fp16', 'q4f16', 'q4', 'q8']),
    ['q4', 'q8'],
  );
  assert.equal(getDefaultQuantizationForModel('unified', modelId, true, true), 'q4');

  // Strictly blocks fp16 and q4f16 (NaN overflow guard)
  assert.equal(
    isDtypeCompatibleWithBackend({
      kind: 'unified',
      modelId,
      device: 'webgpu',
      dtype: 'fp16',
      shaderF16: true,
    }),
    false,
  );
  const fp16Plan = planBackendsForSingleQuantization({
    kind: 'unified',
    modelId,
    dtype: 'fp16',
    computeBackend: 'auto',
    webgpuAvailable: true,
    shaderF16: true,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(fp16Plan.chain, []);
  assert.equal(fp16Plan.suggestedSwitchDtype, 'q4');
  assert.ok(fp16Plan.blockedReason?.includes('NaN'));

  // q4 and q8 default to WASM (Adreno-free 60 FPS), with explicit WebGPU opt-in
  const q4DefaultPlan = planBackendsForSingleQuantization({
    kind: 'unified',
    modelId,
    dtype: 'q4',
    computeBackend: 'auto',
    webgpuAvailable: true,
    shaderF16: true,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(q4DefaultPlan.chain, ['wasm']);
  assert.equal(q4DefaultPlan.blockedReason, null);

  const q4WebGpuPlan = planBackendsForSingleQuantization({
    kind: 'unified',
    modelId,
    dtype: 'q4',
    computeBackend: 'auto',
    unifiedBackend: 'webgpu',
    webgpuAvailable: true,
    shaderF16: true,
    webnnNpuAvailable: false,
    webnnGpuAvailable: false,
  });
  assert.deepEqual(q4WebGpuPlan.chain, ['webgpu', 'wasm']);
  assert.equal(q4WebGpuPlan.blockedReason, null);

  // Split weights tracking (text + vision .onnx_data)
  const MB = 1024 * 1024;
  const fullReport = summarizeCacheEntries([
    { url: `https://huggingface.co/${modelId}/resolve/main/config.json`, sizeBytes: 4096 },
    { url: `https://huggingface.co/${modelId}/resolve/main/onnx/model_q4.onnx`, sizeBytes: 512 * 1024 },
    { url: `https://huggingface.co/${modelId}/resolve/main/onnx/model_q4.onnx_data`, sizeBytes: 175 * MB },
    { url: `https://huggingface.co/${modelId}/resolve/main/onnx/vision_encoder_q4.onnx`, sizeBytes: 400 * 1024 },
    { url: `https://huggingface.co/${modelId}/resolve/main/onnx/vision_encoder_q4.onnx_data`, sizeBytes: 109 * MB },
  ]);
  assert.equal(fullReport.models[0].status, 'cached');
  assert.ok(fullReport.models[0].sizeMb >= 284);
  assert.deepEqual(fullReport.models[0].dtypes, ['q4']);
});

test('readCachedResponseSizeHeaderOnly reads Content-Length or manifest without ever calling blob()/arrayBuffer()', () => {
  const manifest: Record<string, number> = {
    'https://huggingface.co/cached/no-header.onnx': 42_000_000,
  };
  let blobTouched = false;
  const fakeWithHeader = {
    headers: new Headers({ 'content-length': '123456789' }),
    blob: () => {
      blobTouched = true;
      throw new Error('must not call blob()');
    },
  };
  const fakeWithoutHeader = {
    headers: new Headers(),
    blob: () => {
      blobTouched = true;
      throw new Error('must not call blob()');
    },
  };

  assert.equal(
    readCachedResponseSizeHeaderOnly(
      'https://huggingface.co/cached/with-header.onnx',
      fakeWithHeader,
      manifest,
    ),
    123456789,
  );
  assert.equal(manifest['https://huggingface.co/cached/with-header.onnx'], 123456789);
  assert.equal(
    readCachedResponseSizeHeaderOnly(
      'https://huggingface.co/cached/no-header.onnx',
      fakeWithoutHeader,
      manifest,
    ),
    42_000_000,
  );
  assert.equal(
    readCachedResponseSizeHeaderOnly(
      'https://huggingface.co/cached/unknown.onnx',
      fakeWithoutHeader,
      manifest,
    ),
    0,
  );
  assert.equal(blobTouched, false);
});




