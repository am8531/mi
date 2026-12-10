import assert from 'node:assert/strict';
import test from 'node:test';
import {
  detectDtypeFromFilePath,
  isDtypeCompatibleWithBackend,
  isWebGpuRuntimeError,
  parseHfCacheUrl,
  selectSafeDtypes,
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

test('isWebGpuRuntimeError identifies WebGPU pipeline/buffer/OOM crashes without false positives', () => {
  assert.equal(
    isWebGpuRuntimeError(
      new TypeError("Failed to execute 'setPipeline' on 'GPUComputePassEncoder': parameter 1 is not of type 'GPUComputePipeline'."),
    ),
    true,
  );
  assert.equal(isWebGpuRuntimeError(new Error('GPUBuffer allocation failed: Out of Memory')), true);
  assert.equal(isWebGpuRuntimeError(new Error('GPUDeviceLostInfo: Device is lost')), true);
  assert.equal(isWebGpuRuntimeError(new Error('HTTP 404 Not Found fetching config.json')), false);
  assert.equal(isWebGpuRuntimeError(new Error('Failed to fetch')), false);
});
