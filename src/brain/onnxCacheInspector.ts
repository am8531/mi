/**
 * True Disk-Cache Inspection, Safe WebGPU Dtype Selection & Storage Manager (`onnxCacheInspector.ts`)
 * ---------------------------------------------------------------------------------------------------
 * Shared between the ONNX Web Worker and the main-thread `onnxSenses` manager.
 * Performs ZERO network calls when inspecting `transformers-cache`.
 */

export const TRANSFORMERS_CACHE_NAME = 'transformers-cache';

export type ModelSenseKind = 'ears' | 'eyes' | 'llm';
export type CacheIntegrityStatus = 'cached' | 'partial';

export interface ParsedCacheEntry {
  url: string;
  sizeBytes: number;
  modelId: string | null;
  filePath: string;
  isOnnxWeight: boolean;
  isConfigOrTokenizer: boolean;
  detectedDtype: string | null;
  isRuntimeAsset: boolean;
}

export interface CachedModelSummary {
  modelId: string;
  friendlyName: string;
  sizeBytes: number;
  sizeMb: number;
  fileCount: number;
  files: string[];
  dtypes: string[];
  hasOnnxWeight: boolean;
  hasConfigOrTokenizer: boolean;
  status: CacheIntegrityStatus;
}

export interface StorageEstimateInfo {
  usageBytes: number;
  quotaBytes: number;
  usageMb: number;
  quotaMb: number;
  supported: boolean;
}

export interface TransformersCacheReport {
  inspectedAt: number;
  cacheAvailable: boolean;
  models: CachedModelSummary[];
  totalModelBytes: number;
  totalModelMb: number;
  runtimeBytes: number;
  runtimeMb: number;
  totalCacheBytes: number;
  totalCacheMb: number;
  partialModelIds: string[];
  orphanedUrls: string[];
  storageEstimate: StorageEstimateInfo;
}

const KNOWN_FRIENDLY_NAMES: Record<string, string> = {
  'Xenova/all-MiniLM-L6-v2': 'MiniLM 22M (Light Ears)',
  'Xenova/bge-base-en-v1.5': 'BGE-Base 109M (Dense Ears)',
  'Xenova/bge-large-en-v1.5': 'BGE-Large 335M (Flagship Ears)',
  'Xenova/clip-vit-base-patch32': 'CLIP-B/32 151M (Standard Eyes)',
  'Xenova/clip-vit-base-patch16': 'CLIP-B/16 150M (Sharp Eyes)',
  'Xenova/clip-vit-large-patch14': 'CLIP-L/14 428M (Flagship Eyes)',
  'HuggingFaceTB/SmolLM2-360M-Instruct': 'SmolLM2-360M Voice',
  'onnx-community/Qwen2.5-0.5B-Instruct': 'Qwen2.5-0.5B Voice',
  'onnx-community/Qwen3-0.6B-ONNX': 'Qwen3-0.6B Voice',
  'onnx-community/gemma-3-1b-it-ONNX-GQA': 'Gemma 3 1B Voice',
};

export function getFriendlyModelName(modelId: string): string {
  if (KNOWN_FRIENDLY_NAMES[modelId]) return KNOWN_FRIENDLY_NAMES[modelId];
  const parts = modelId.split('/');
  return parts[parts.length - 1] || modelId;
}

/**
 * Detects quantized/precision variant from an ONNX filename.
 */
export function detectDtypeFromFilePath(filePath: string): string | null {
  const lower = filePath.toLowerCase();
  if (!lower.endsWith('.onnx') && !lower.endsWith('.onnx_data')) return null;

  // Strip .onnx_data or .onnx suffix before checking variant suffix
  const stem = lower.replace(/\.onnx(?:_data)?$/, '');
  if (stem.endsWith('_q4f16') || stem.includes('q4f16')) return 'q4f16';
  if (stem.endsWith('_q4') || stem.includes('_q4_') || stem.includes('int4')) return 'q4';
  if (stem.endsWith('_bnb4') || stem.includes('bnb4')) return 'bnb4';
  if (stem.endsWith('_fp16') || stem.includes('fp16')) return 'fp16';
  if (
    stem.endsWith('_quantized') ||
    stem.endsWith('_q8') ||
    stem.endsWith('_int8') ||
    stem.endsWith('_uint8') ||
    stem.includes('_q8_')
  ) {
    return 'q8';
  }
  // Base unsuffixed `model.onnx` / `vision_model.onnx` / `text_model.onnx` is fp32
  if (stem.endsWith('model') || stem.endsWith('_fp32') || stem.includes('fp32')) {
    return 'fp32';
  }
  return 'fp32';
}

/**
 * Parses a cached request URL from `transformers-cache` into modelId + metadata.
 */
export function parseHfCacheUrl(url: string, sizeBytes = 0): ParsedCacheEntry {
  const cleanUrl = url.split('?')[0].split('#')[0];

  // ONNX Runtime WASM / MJS runtime files cached by env.useWasmCache = true
  if (/\.(wasm|mjs)$/i.test(cleanUrl) || cleanUrl.includes('ort-wasm')) {
    const filePath = cleanUrl.split('/').pop() ?? cleanUrl;
    return {
      url,
      sizeBytes,
      modelId: null,
      filePath,
      isOnnxWeight: false,
      isConfigOrTokenizer: false,
      detectedDtype: null,
      isRuntimeAsset: true,
    };
  }

  // Standard Hugging Face Hub URL: https://huggingface.co/{org}/{repo}/resolve/{rev}/{filePath}
  let modelId: string | null = null;
  let filePath = '';

  const resolveMatch = cleanUrl.match(
    /https?:\/\/[^/]+\/([^/]+\/[^/]+)\/resolve\/[^/]+\/(.+)$/i,
  );
  if (resolveMatch) {
    modelId = `${decodeURIComponent(resolveMatch[1])}`;
    filePath = decodeURIComponent(resolveMatch[2]);
  } else {
    // Fallback for local/mirror paths like /models/{org}/{repo}/{filePath}
    const modelsMatch = cleanUrl.match(/\/models\/([^/]+\/[^/]+)\/(.+)$/i);
    if (modelsMatch) {
      modelId = decodeURIComponent(modelsMatch[1]);
      filePath = decodeURIComponent(modelsMatch[2]);
    }
  }

  const lowerPath = filePath.toLowerCase();
  const isOnnxWeight = lowerPath.endsWith('.onnx') || lowerPath.endsWith('.onnx_data');
  const isConfigOrTokenizer =
    /(?:^|\/)(?:config|tokenizer|tokenizer_config|preprocessor_config|generation_config|vocab|sentencepiece\.bpe)\.(?:json|txt|model)$/i.test(
      lowerPath,
    );
  const detectedDtype = isOnnxWeight ? detectDtypeFromFilePath(filePath) : null;

  return {
    url,
    sizeBytes,
    modelId,
    filePath,
    isOnnxWeight,
    isConfigOrTokenizer,
    detectedDtype,
    isRuntimeAsset: false,
  };
}

/**
 * Pure aggregator: turns raw cache entries into exact per-model summaries,
 * integrity flags (`cached` vs `partial`), and orphaned URL lists.
 */
export function summarizeCacheEntries(
  rawEntries: ReadonlyArray<{ url: string; sizeBytes: number }>,
  storageEstimate?: StorageEstimateInfo,
  cacheAvailable = true,
): TransformersCacheReport {
  const grouped = new Map<
    string,
    {
      sizeBytes: number;
      files: string[];
      dtypes: Set<string>;
      hasOnnxWeight: boolean;
      hasConfigOrTokenizer: boolean;
      urls: string[];
    }
  >();

  let runtimeBytes = 0;
  const orphanedUrls: string[] = [];

  for (const item of rawEntries) {
    const parsed = parseHfCacheUrl(item.url, Math.max(0, item.sizeBytes));
    if (parsed.isRuntimeAsset) {
      runtimeBytes += parsed.sizeBytes;
      continue;
    }
    if (!parsed.modelId) {
      orphanedUrls.push(parsed.url);
      continue;
    }

    let bucket = grouped.get(parsed.modelId);
    if (!bucket) {
      bucket = {
        sizeBytes: 0,
        files: [],
        dtypes: new Set<string>(),
        hasOnnxWeight: false,
        hasConfigOrTokenizer: false,
        urls: [],
      };
      grouped.set(parsed.modelId, bucket);
    }

    bucket.sizeBytes += parsed.sizeBytes;
    bucket.files.push(parsed.filePath);
    bucket.urls.push(parsed.url);
    if (parsed.isOnnxWeight) bucket.hasOnnxWeight = true;
    if (parsed.isConfigOrTokenizer) bucket.hasConfigOrTokenizer = true;
    if (parsed.detectedDtype) bucket.dtypes.add(parsed.detectedDtype);
  }

  const models: CachedModelSummary[] = [];
  const partialModelIds: string[] = [];
  let totalModelBytes = 0;

  grouped.forEach((b, modelId) => {
    totalModelBytes += b.sizeBytes;
    // Complete ONLY when at least one .onnx weight file AND config/tokenizer metadata exist
    const isComplete = b.hasOnnxWeight && b.hasConfigOrTokenizer;
    const status: CacheIntegrityStatus = isComplete ? 'cached' : 'partial';
    if (!isComplete) {
      partialModelIds.push(modelId);
    }
    models.push({
      modelId,
      friendlyName: getFriendlyModelName(modelId),
      sizeBytes: b.sizeBytes,
      sizeMb: Number((b.sizeBytes / (1024 * 1024)).toFixed(1)),
      fileCount: b.files.length,
      files: b.files.sort(),
      dtypes: Array.from(b.dtypes).sort(),
      hasOnnxWeight: b.hasOnnxWeight,
      hasConfigOrTokenizer: b.hasConfigOrTokenizer,
      status,
    });
  });

  // Sort largest cached models first
  models.sort((a, b) => b.sizeBytes - a.sizeBytes);

  const totalCacheBytes = totalModelBytes + runtimeBytes;

  return {
    inspectedAt: Date.now(),
    cacheAvailable,
    models,
    totalModelBytes,
    totalModelMb: Number((totalModelBytes / (1024 * 1024)).toFixed(1)),
    runtimeBytes,
    runtimeMb: Number((runtimeBytes / (1024 * 1024)).toFixed(1)),
    totalCacheBytes,
    totalCacheMb: Number((totalCacheBytes / (1024 * 1024)).toFixed(1)),
    partialModelIds,
    orphanedUrls,
    storageEstimate: storageEstimate ?? {
      usageBytes: 0,
      quotaBytes: 0,
      usageMb: 0,
      quotaMb: 0,
      supported: false,
    },
  };
}

/**
 * Checks if a cached dtype is safe and compatible with the requested model + backend.
 */
export function isDtypeCompatibleWithBackend(params: {
  kind: ModelSenseKind;
  modelId: string;
  device: 'webgpu' | 'webnn-npu' | 'webnn-gpu' | 'wasm';
  dtype: string;
  shaderF16: boolean;
}): boolean {
  const { kind, modelId, device, dtype, shaderF16 } = params;
  const lowerId = modelId.toLowerCase();

  // Gemma 3 1B MUST NEVER use q4f16 (bf16 weight overflow on WebGPU)
  if (lowerId.includes('gemma-3') && dtype === 'q4f16') {
    return false;
  }

  // CLIP & BGE MUST NEVER use q8 on WebGPU (causes setPipeline / MatMulNBits/QLinear errors)
  if ((kind === 'ears' || kind === 'eyes') && device === 'webgpu' && dtype === 'q8') {
    return false;
  }

  // f16 variants on WebGPU require shader-f16 adapter support
  if (device === 'webgpu' && (dtype === 'fp16' || dtype === 'q4f16') && !shaderF16) {
    return false;
  }

  // On WASM, fp16/q4f16 are unsupported or slower/fragile — prefer q4 / q8 / fp32
  if (device === 'wasm' && (dtype === 'fp16' || dtype === 'q4f16')) {
    return false;
  }

  return true;
}

/**
 * Selects ordered, safe dtypes for a model + backend.
 * Checks `cachedDtypes` FIRST so we reuse an already-cached compatible dtype
 * instead of silently downloading a second 500MB+ copy!
 */
export function selectSafeDtypes(params: {
  kind: ModelSenseKind;
  modelId: string;
  device: 'webgpu' | 'webnn-npu' | 'webnn-gpu' | 'wasm';
  shaderF16: boolean;
  cachedDtypes?: ReadonlyArray<string>;
}): string[] {
  const { kind, modelId, device, shaderF16, cachedDtypes = [] } = params;
  const lowerId = modelId.toLowerCase();

  // Base safe preference list for this (kind, modelId, device, shaderF16)
  let base: string[];
  if (kind === 'llm') {
    if (lowerId.includes('gemma-3')) {
      // Gemma 3 1B: ALWAYS q4 (never q4f16 due to bf16 overflow on WebGPU)
      base = ['q4'];
    } else if (lowerId.includes('smollm2')) {
      base = ['q4'];
    } else if (device === 'webgpu') {
      base = shaderF16 ? ['q4f16', 'q4'] : ['q4'];
    } else if (device === 'webnn-npu' || device === 'webnn-gpu') {
      base = ['q4f16', 'q4'];
    } else {
      base = ['q4'];
    }
  } else {
    // Semantic Ears (BGE / MiniLM) & Visual Eyes (CLIP)
    if (device === 'webgpu') {
      // NEVER q8 on WebGPU! Use fp16 (when shader-f16 supported) or fp32
      base = shaderF16 ? ['fp16', 'fp32'] : ['fp32'];
    } else if (device === 'webnn-npu' || device === 'webnn-gpu') {
      base = shaderF16 ? ['fp16', 'fp32', 'q8'] : ['fp32', 'q8'];
    } else {
      base = ['q8', 'fp32'];
    }
  }

  // Promote any already-cached compatible dtype to the VERY FRONT (prevents redundant redownloads!)
  const prioritized: string[] = [];
  for (const cached of cachedDtypes) {
    if (
      isDtypeCompatibleWithBackend({
        kind,
        modelId,
        device,
        dtype: cached,
        shaderF16,
      }) &&
      !prioritized.includes(cached)
    ) {
      prioritized.push(cached);
    }
  }

  for (const d of base) {
    if (!prioritized.includes(d)) {
      prioritized.push(d);
    }
  }

  return prioritized;
}

/**
 * Detects WebGPU pipeline/device/OOM failures that should trigger automatic per-model WASM fallback.
 */
export function isWebGpuRuntimeError(err: unknown): boolean {
  const msg = (err instanceof Error ? `${err.name} ${err.message}` : String(err ?? '')).toLowerCase();
  return (
    msg.includes('setpipeline') ||
    msg.includes('gpucomputepipeline') ||
    msg.includes('createcomputepipeline') ||
    msg.includes('gpubuffer') ||
    msg.includes('devicelost') ||
    msg.includes('device is lost') ||
    msg.includes('out of memory') ||
    msg.includes('oom') ||
    msg.includes('webgpu') ||
    msg.includes('wgsl') ||
    msg.includes('shader-f16') ||
    msg.includes('validation error')
  );
}

/**
 * Read-only inspection of `transformers-cache` (ZERO network calls!).
 * Computes exact cached sizes from `Content-Length` headers (or blob fallback)
 * plus browser `navigator.storage.estimate()`.
 */
export async function inspectTransformersCache(): Promise<TransformersCacheReport> {
  const storageEstimate: StorageEstimateInfo = {
    usageBytes: 0,
    quotaBytes: 0,
    usageMb: 0,
    quotaMb: 0,
    supported: false,
  };

  if (typeof navigator !== 'undefined' && navigator.storage?.estimate) {
    try {
      const est = await navigator.storage.estimate();
      const usage = Number(est.usage) || 0;
      const quota = Number(est.quota) || 0;
      storageEstimate.usageBytes = usage;
      storageEstimate.quotaBytes = quota;
      storageEstimate.usageMb = Number((usage / (1024 * 1024)).toFixed(1));
      storageEstimate.quotaMb = Number((quota / (1024 * 1024)).toFixed(1));
      storageEstimate.supported = true;
    } catch {
      /* ignore estimate restrictions */
    }
  }

  if (typeof caches === 'undefined') {
    return summarizeCacheEntries([], storageEstimate, false);
  }

  try {
    const cacheNames = await caches.keys();
    if (!cacheNames.includes(TRANSFORMERS_CACHE_NAME)) {
      return summarizeCacheEntries([], storageEstimate, true);
    }
    const cache = await caches.open(TRANSFORMERS_CACHE_NAME);
    const keys = await cache.keys();
    const rawEntries: Array<{ url: string; sizeBytes: number }> = [];

    for (const req of keys) {
      let sizeBytes = 0;
      try {
        const resp = await cache.match(req);
        if (resp) {
          const cl = resp.headers.get('content-length');
          const parsedLen = cl ? Number(cl) : NaN;
          if (Number.isFinite(parsedLen) && parsedLen > 0) {
            sizeBytes = parsedLen;
          } else {
            const blob = await resp.clone().blob();
            sizeBytes = blob.size;
          }
        }
      } catch {
        sizeBytes = 0;
      }
      rawEntries.push({ url: req.url, sizeBytes });
    }

    return summarizeCacheEntries(rawEntries, storageEstimate, true);
  } catch {
    return summarizeCacheEntries([], storageEstimate, false);
  }
}

/**
 * Deletes ONLY the `transformers-cache` entries belonging to a specific `modelId`.
 */
export async function deleteModelFromTransformersCache(
  modelId: string,
): Promise<{ deletedCount: number; freedBytes: number }> {
  if (typeof caches === 'undefined' || !modelId) {
    return { deletedCount: 0, freedBytes: 0 };
  }
  try {
    const cacheNames = await caches.keys();
    if (!cacheNames.includes(TRANSFORMERS_CACHE_NAME)) {
      return { deletedCount: 0, freedBytes: 0 };
    }
    const cache = await caches.open(TRANSFORMERS_CACHE_NAME);
    const keys = await cache.keys();
    let deletedCount = 0;
    let freedBytes = 0;
    const encodedId = modelId.split('/').map(encodeURIComponent).join('/');

    for (const req of keys) {
      const parsed = parseHfCacheUrl(req.url);
      if (
        parsed.modelId === modelId ||
        req.url.includes(modelId) ||
        req.url.includes(encodedId)
      ) {
        try {
          const resp = await cache.match(req);
          if (resp) {
            const cl = Number(resp.headers.get('content-length'));
            if (Number.isFinite(cl) && cl > 0) {
              freedBytes += cl;
            } else {
              const blob = await resp.clone().blob();
              freedBytes += blob.size;
            }
          }
        } catch {
          /* ignore size measurement error */
        }
        const ok = await cache.delete(req);
        if (ok) deletedCount += 1;
      }
    }
    return { deletedCount, freedBytes };
  } catch {
    return { deletedCount: 0, freedBytes: 0 };
  }
}

/**
 * Removes ONLY partial/interrupted model downloads and orphaned non-runtime files
 * from `transformers-cache`, preserving all complete cached models and WASM runtime files.
 */
export async function cleanPartialOrphanedCache(): Promise<{
  deletedCount: number;
  removedModels: string[];
}> {
  if (typeof caches === 'undefined') {
    return { deletedCount: 0, removedModels: [] };
  }
  const report = await inspectTransformersCache();
  let deletedCount = 0;
  const removedModels: string[] = [];

  for (const partialId of report.partialModelIds) {
    const res = await deleteModelFromTransformersCache(partialId);
    if (res.deletedCount > 0) {
      deletedCount += res.deletedCount;
      removedModels.push(partialId);
    }
  }

  if (report.orphanedUrls.length > 0) {
    try {
      const cache = await caches.open(TRANSFORMERS_CACHE_NAME);
      for (const url of report.orphanedUrls) {
        const ok = await cache.delete(url);
        if (ok) deletedCount += 1;
      }
    } catch {
      /* ignore */
    }
  }

  return { deletedCount, removedModels };
}
