/**
 * True Disk-Cache Inspection, Safe WebGPU Dtype Selection & Storage Manager (`onnxCacheInspector.ts`)
 * ---------------------------------------------------------------------------------------------------
 * Shared between the ONNX Web Worker and the main-thread `onnxSenses` manager.
 * Performs ZERO network calls when inspecting `transformers-cache`.
 */

export const TRANSFORMERS_CACHE_NAME = 'transformers-cache';
export const CACHE_SIZE_MANIFEST_KEY = 'mi_onnx_cache_size_manifest_v1';

export type ModelSenseKind = 'ears' | 'eyes' | 'llm' | 'unified';
export type CacheIntegrityStatus = 'cached' | 'partial';

function readSizeManifest(): Record<string, number> {
  if (typeof window === 'undefined' || !window.localStorage) return {};
  try {
    const raw = window.localStorage.getItem(CACHE_SIZE_MANIFEST_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const out: Record<string, number> = {};
    for (const [k, v] of Object.entries(parsed)) {
      const n = Number(v);
      if (Number.isFinite(n) && n > 0) out[k] = n;
    }
    return out;
  } catch {
    return {};
  }
}

function writeSizeManifest(manifest: Record<string, number>): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(CACHE_SIZE_MANIFEST_KEY, JSON.stringify(manifest));
  } catch {
    /* ignore storage quota */
  }
}

/**
 * Pure, zero-allocation cached response size reader:
 * Reads ONLY `content-length` header or falls back to the lightweight stored manifest.
 * NEVER calls `response.blob()` or `response.arrayBuffer()` (which would read 300MB–1GB into RAM!).
 */
export function readCachedResponseSizeHeaderOnly(
  url: string,
  response: Pick<Response, 'headers'> | null | undefined,
  manifest: Record<string, number>,
): number {
  const cl = response?.headers?.get?.('content-length');
  const parsed = cl ? Number(cl) : NaN;
  if (Number.isFinite(parsed) && parsed > 0) {
    manifest[url] = parsed;
    return parsed;
  }
  const fromManifest = manifest[url];
  return Number.isFinite(fromManifest) && fromManifest > 0 ? fromManifest : 0;
}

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
  'onnx-community/LFM2.5-350M-ONNX': 'LFM2.5-350M Voice',
  'HuggingFaceTB/SmolLM2-135M-Instruct': 'SmolLM2-135M Voice',
  'HuggingFaceTB/SmolLM2-360M-Instruct': 'SmolLM2-360M Voice',
  'onnx-community/Qwen2.5-0.5B-Instruct': 'Qwen2.5-0.5B Voice',
  'onnx-community/Qwen3-0.6B-ONNX': 'Qwen3-0.6B Voice',
  'onnx-community/gemma-3-1b-it-ONNX-GQA': 'Gemma 3 1B Voice',
  'onnx-community/embeddinggemma-2-ONNX': 'EmbeddingGemma 2 (Unified 768d)',
};

export function getFriendlyModelName(modelId: string): string {
  if (KNOWN_FRIENDLY_NAMES[modelId]) return KNOWN_FRIENDLY_NAMES[modelId];
  const parts = modelId.split('/');
  return parts[parts.length - 1] || modelId;
}

/**
 * Matches `.onnx`, `.onnx_data`, and numbered external weight shards `.onnx_data_0`, `.onnx_data_1`, etc.
 */
const ONNX_WEIGHT_FILE_RE = /\.onnx(?:_data(?:_\d+)?)?$/i;
const ONNX_EXTERNAL_DATA_RE = /\.onnx_data(?:_\d+)?$/i;

/**
 * Detects quantized/precision variant from an ONNX graph or external `.onnx_data*` filename.
 */
export function detectDtypeFromFilePath(filePath: string): string | null {
  const lower = filePath.toLowerCase();
  if (!ONNX_WEIGHT_FILE_RE.test(lower)) return null;

  // Strip .onnx_data_N, .onnx_data, or .onnx suffix before checking variant suffix
  const stem = lower.replace(ONNX_WEIGHT_FILE_RE, '');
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
  const isOnnxWeight = ONNX_WEIGHT_FILE_RE.test(lowerPath);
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
      onnxWeightBytes: number;
      files: string[];
      dtypes: Set<string>;
      hasOnnxWeight: boolean;
      hasExternalDataFile: boolean;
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
        onnxWeightBytes: 0,
        files: [],
        dtypes: new Set<string>(),
        hasOnnxWeight: false,
        hasExternalDataFile: false,
        hasConfigOrTokenizer: false,
        urls: [],
      };
      grouped.set(parsed.modelId, bucket);
    }

    bucket.sizeBytes += parsed.sizeBytes;
    bucket.files.push(parsed.filePath);
    bucket.urls.push(parsed.url);
    if (parsed.isOnnxWeight) {
      bucket.hasOnnxWeight = true;
      bucket.onnxWeightBytes += parsed.sizeBytes;
      if (ONNX_EXTERNAL_DATA_RE.test(parsed.filePath)) {
        bucket.hasExternalDataFile = true;
      }
    }
    if (parsed.isConfigOrTokenizer) bucket.hasConfigOrTokenizer = true;
    if (parsed.detectedDtype) bucket.dtypes.add(parsed.detectedDtype);
  }

  const models: CachedModelSummary[] = [];
  const partialModelIds: string[] = [];
  let totalModelBytes = 0;

  grouped.forEach((b, modelId) => {
    totalModelBytes += b.sizeBytes;
    const lowerId = modelId.toLowerCase();
    const isKnownSplitWeights =
      lowerId.includes('lfm2.5') ||
      lowerId.includes('lfm25') ||
      lowerId.includes('qwen') ||
      lowerId.includes('smollm') ||
      lowerId.includes('gemma-3') ||
      lowerId.includes('embeddinggemma-2');
    // If a split-weight model only cached a tiny < 5 MB `.onnx` graph without its companion `.onnx_data*`
    // weights (e.g. interrupted LFM2.5 or EmbeddingGemma 2 download), flag it as `partial` so Clean Partial catches it!
    const missingLlmExternalData =
      isKnownSplitWeights &&
      b.hasOnnxWeight &&
      !b.hasExternalDataFile &&
      b.onnxWeightBytes > 0 &&
      b.onnxWeightBytes < 5 * 1024 * 1024;
    // Complete ONLY when at least one .onnx weight file AND config/tokenizer metadata exist
    // (and split LLM weights are not missing their .onnx_data companion).
    const isComplete = b.hasOnnxWeight && b.hasConfigOrTokenizer && !missingLlmExternalData;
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

  // EmbeddingGemma 2 overflows FP16 into NaN — strictly allow q4 and q8 ONLY!
  if (kind === 'unified' || lowerId.includes('embeddinggemma-2')) {
    return dtype === 'q4' || dtype === 'q8';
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
  if (kind === 'unified' || lowerId.includes('embeddinggemma-2')) {
    // EmbeddingGemma 2: strictly q4 or q8 ONLY (never fp16/q4f16 which overflow to NaN)
    base = ['q4', 'q8'];
  } else if (kind === 'llm') {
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

export type QuantizationDtype = 'q8' | 'q4' | 'fp32' | 'q4f16' | 'fp16';

export interface QuantizationMeta {
  id: QuantizationDtype;
  shortLabel: string;
  label: string;
  description: string;
  runsOnWasm: boolean;
  requiresWebGpuF16: boolean;
}

export const QUANTIZATION_META: Record<QuantizationDtype, QuantizationMeta> = {
  q8: {
    id: 'q8',
    shortLabel: 'q8',
    label: 'q8 (8-bit · Recommended for Ears & Eyes)',
    description:
      '~25% size, high accuracy; runs directly on locally-bundled single-thread WASM (/ort/).',
    runsOnWasm: true,
    requiresWebGpuF16: false,
  },
  q4: {
    id: 'q4',
    shortLabel: 'q4',
    label: 'q4 (4-bit · Fast WebGPU + WASM Fallback)',
    description:
      '~12% size, lowest RAM; uses WebGPU when Ready with automatic bundled WASM fallback.',
    runsOnWasm: true,
    requiresWebGpuF16: false,
  },
  fp32: {
    id: 'fp32',
    shortLabel: 'fp32',
    label: 'fp32 (32-bit · Full Precision WebGPU / WASM)',
    description:
      'Full precision; initializes fast on WebGPU (~4s on S25 Ultra) with automatic WASM fallback.',
    runsOnWasm: true,
    requiresWebGpuF16: false,
  },
  q4f16: {
    id: 'q4f16',
    shortLabel: 'q4f16',
    label: 'q4f16 (4-bit + FP16 · Fast WebGPU LLMs)',
    description:
      '~12% size, fastest on Adreno WebGPU (LFM2.5 / Qwen2.5 / Qwen3), requires shader-f16 (WebGPU only).',
    runsOnWasm: false,
    requiresWebGpuF16: true,
  },
  fp16: {
    id: 'fp16',
    shortLabel: 'fp16',
    label: 'fp16 (16-bit · GPU Half-Precision)',
    description:
      '~50% size, high GPU precision, larger download (may stall on older Xenova BERT exports).',
    runsOnWasm: false,
    requiresWebGpuF16: true,
  },
};

export function isQuantizationDtype(val: string): val is QuantizationDtype {
  return val === 'q8' || val === 'q4' || val === 'fp32' || val === 'q4f16' || val === 'fp16';
}

/**
 * Curated valid quantization options per model (optionally intersected with
 * online `ModelRegistry.get_available_dtypes(modelId)` results).
 */
export function getValidQuantizationsForModel(
  kind: ModelSenseKind,
  modelId: string,
  probedDtypes?: ReadonlyArray<string>,
): QuantizationDtype[] {
  const lowerId = modelId.toLowerCase();
  let curated: QuantizationDtype[];
  if (kind === 'unified' || lowerId.includes('embeddinggemma-2')) {
    // EmbeddingGemma 2 overflows fp16/q4f16 into NaN — strictly q4 and q8 ONLY!
    curated = ['q4', 'q8'];
  } else if (kind === 'llm') {
    if (lowerId.includes('gemma-3')) {
      // Gemma 3 overflows fp16 on WebGPU; keep clean q4 & q8
      curated = ['q4', 'q8'];
    } else {
      // LFM2.5-350M-ONNX, Qwen2.5, Qwen3, SmolLM2: allow q4f16 (Adreno WebGPU), q4 (WebGPU/WASM), q8
      curated = ['q4f16', 'q4', 'q8'];
    }
  } else {
    curated = ['q8', 'q4', 'fp32', 'fp16'];
  }

  if (probedDtypes && probedDtypes.length > 0) {
    const normalized = new Set(probedDtypes.map((d) => d.toLowerCase()));
    const filtered = curated.filter((d) => normalized.has(d));
    if (filtered.length > 0) return filtered;
  }
  return curated;
}

/**
 * Smart default quantization per model based on role & detected WebGPU shader-f16 support.
 */
export function getDefaultQuantizationForModel(
  kind: ModelSenseKind,
  modelId: string,
  webgpuAvailable: boolean,
  shaderF16: boolean,
): QuantizationDtype {
  const lowerId = modelId.toLowerCase();
  if (kind === 'unified' || lowerId.includes('embeddinggemma-2')) {
    return 'q4';
  }
  if (kind === 'ears' || kind === 'eyes') {
    return 'q8';
  }
  if (lowerId.includes('gemma-3') || lowerId.includes('smollm2')) {
    return 'q4';
  }
  return webgpuAvailable && shaderF16 ? 'q4f16' : 'q4';
}

export interface SingleQuantBackendPlan {
  chain: Array<'webgpu' | 'webnn-npu' | 'webnn-gpu' | 'wasm'>;
  skippedReasons: string[];
  canFallbackToWasmSameFile: boolean;
  suggestedSwitchDtype: QuantizationDtype | null;
  blockedReason: string | null;
}

/**
 * Plans hang-free backends strictly for the user's chosen quantization (`dtype`).
 * NEVER substitutes a second quantization behind the user's back!
 */
export function planBackendsForSingleQuantization(params: {
  kind: ModelSenseKind;
  modelId: string;
  dtype: QuantizationDtype;
  computeBackend:
    | 'auto'
    | 'experimental_webnn'
    | 'webgpu'
    | 'webnn_npu'
    | 'webnn_gpu'
    | 'wasm';
  webgpuAvailable: boolean;
  shaderF16: boolean;
  webnnNpuAvailable: boolean;
  webnnGpuAvailable: boolean;
  forceWasm?: boolean;
  unifiedBackend?: 'wasm' | 'webgpu';
}): SingleQuantBackendPlan {
  const {
    kind,
    modelId,
    dtype,
    computeBackend,
    webgpuAvailable,
    shaderF16,
    webnnNpuAvailable,
    webnnGpuAvailable,
    forceWasm = false,
    unifiedBackend = 'wasm',
  } = params;

  const meta = QUANTIZATION_META[dtype];
  const canFallbackToWasmSameFile = meta.runsOnWasm;
  const suggestedSwitchDtype: QuantizationDtype | null = canFallbackToWasmSameFile
    ? null
    : kind === 'llm'
      ? 'q4'
      : 'q8';
  const skippedReasons: string[] = [];
  const lowerId = modelId.toLowerCase();

  // Block Gemma 3 q4f16 outright (bf16 overflow on WebGPU)
  if (lowerId.includes('gemma-3') && dtype === 'q4f16') {
    return {
      chain: [],
      skippedReasons,
      canFallbackToWasmSameFile: false,
      suggestedSwitchDtype: 'q4',
      blockedReason:
        'Gemma 3 overflows fp16 on WebGPU — switch quantization to q4.',
    };
  }

  // Block EmbeddingGemma 2 fp16/q4f16 outright (fp16 NaN overflow)
  if ((kind === 'unified' || lowerId.includes('embeddinggemma-2')) && (dtype === 'fp16' || dtype === 'q4f16' || dtype === 'fp32')) {
    return {
      chain: [],
      skippedReasons,
      canFallbackToWasmSameFile: false,
      suggestedSwitchDtype: 'q4',
      blockedReason:
        'EmbeddingGemma 2 overflows FP16 into NaN — use q4 (~284 MB) or q8 (~500 MB+) only.',
    };
  }

  // If forced to WASM (either user preference or runtime quarantine)
  if (forceWasm || computeBackend === 'wasm') {
    if (!canFallbackToWasmSameFile) {
      return {
        chain: [],
        skippedReasons,
        canFallbackToWasmSameFile: false,
        suggestedSwitchDtype,
        blockedReason: `${dtype} is WebGPU-only and cannot run on WASM CPU — switch quantization to ${suggestedSwitchDtype ?? 'q4'} for CPU?`,
      };
    }
    return {
      chain: ['wasm'],
      skippedReasons: forceWasm
        ? ['quarantined to wasm after WebGPU failure (same cached file)']
        : [],
      canFallbackToWasmSameFile: true,
      suggestedSwitchDtype: null,
      blockedReason: null,
    };
  }

  // Dedicated EmbeddingGemma 2 routing: defaults to bundled WASM (/ort/, 1-thread, non-proxied)
  // so Android Adreno GPU stays 100% free for Three.js 60 FPS unless the user selects WebGPU.
  if (kind === 'unified' || lowerId.includes('embeddinggemma-2')) {
    if (unifiedBackend === 'wasm') {
      return {
        chain: ['wasm'],
        skippedReasons: [
          'EmbeddingGemma 2 defaulted to bundled /ort/ WASM (1-thread, smooth 60 FPS).',
        ],
        canFallbackToWasmSameFile: true,
        suggestedSwitchDtype: null,
        blockedReason: null,
      };
    }
    if (!webgpuAvailable) {
      if (computeBackend === 'webgpu') {
        return {
          chain: [],
          skippedReasons,
          canFallbackToWasmSameFile: true,
          suggestedSwitchDtype: null,
          blockedReason:
            'WebGPU adapter unavailable. Switch EmbeddingGemma 2 backend to WASM CPU.',
        };
      }
      return {
        chain: ['wasm'],
        skippedReasons: [
          'WebGPU unavailable — running EmbeddingGemma 2 on bundled /ort/ WASM.',
        ],
        canFallbackToWasmSameFile: true,
        suggestedSwitchDtype: null,
        blockedReason: null,
      };
    }
    return {
      chain: computeBackend === 'webgpu' ? ['webgpu'] : ['webgpu', 'wasm'],
      skippedReasons,
      canFallbackToWasmSameFile: computeBackend !== 'webgpu',
      suggestedSwitchDtype: null,
      blockedReason: null,
    };
  }

  // Forced WebGPU Only
  if (computeBackend === 'webgpu') {
    if (!webgpuAvailable) {
      return {
        chain: [],
        skippedReasons,
        canFallbackToWasmSameFile,
        suggestedSwitchDtype,
        blockedReason:
          'WebGPU adapter unavailable. Switch Compute Backend to Auto or WASM.',
      };
    }
    if ((kind === 'ears' || kind === 'eyes') && dtype === 'q8') {
      return {
        chain: ['wasm'],
        skippedReasons: [
          `Routed ${kind} (q8) to locally-bundled WASM (/ort/) to avoid WebGPU q8 kernel crashes.`,
        ],
        canFallbackToWasmSameFile: true,
        suggestedSwitchDtype: null,
        blockedReason: null,
      };
    }
    if (meta.requiresWebGpuF16 && !shaderF16) {
      return {
        chain: [],
        skippedReasons,
        canFallbackToWasmSameFile: false,
        suggestedSwitchDtype,
        blockedReason: `${dtype} requires WebGPU shader-f16 (unsupported on this GPU) — switch quantization to ${suggestedSwitchDtype ?? 'q4'}?`,
      };
    }
    return {
      chain: ['webgpu'],
      skippedReasons,
      canFallbackToWasmSameFile: false,
      suggestedSwitchDtype,
      blockedReason: null,
    };
  }

  // Auto Mode: smart hang-free default backends
  if (computeBackend === 'auto') {
    if (kind === 'ears' || kind === 'eyes') {
      // q8 on Ears & Eyes loads directly on locally-bundled WASM (/ort/, numThreads=1, proxy=false)
      if (dtype === 'q8') {
        skippedReasons.push(
          `Auto mode routes ${kind} (q8) directly to locally-bundled WASM (/ort/, 1-thread).`,
        );
        return {
          chain: ['wasm'],
          skippedReasons,
          canFallbackToWasmSameFile: true,
          suggestedSwitchDtype: null,
          blockedReason: null,
        };
      }
      // fp32 / q4 on Ears & Eyes use WebGPU when Ready, with automatic fallback to bundled WASM
      if (dtype === 'fp32' || dtype === 'q4') {
        if (webgpuAvailable) {
          skippedReasons.push(
            `Auto mode routes ${kind} (${dtype}) to WebGPU with automatic bundled WASM fallback.`,
          );
          return {
            chain: ['webgpu', 'wasm'],
            skippedReasons,
            canFallbackToWasmSameFile: true,
            suggestedSwitchDtype: null,
            blockedReason: null,
          };
        }
        skippedReasons.push(
          `WebGPU unavailable — routing ${kind} (${dtype}) to locally-bundled WASM (/ort/).`,
        );
        return {
          chain: ['wasm'],
          skippedReasons,
          canFallbackToWasmSameFile: true,
          suggestedSwitchDtype: null,
          blockedReason: null,
        };
      }
      // fp16 on Ears/Eyes explicitly targets WebGPU (never silently switches to q8)
      if (!webgpuAvailable || !shaderF16) {
        return {
          chain: [],
          skippedReasons,
          canFallbackToWasmSameFile: false,
          suggestedSwitchDtype: 'q8',
          blockedReason: !webgpuAvailable
            ? 'WebGPU unavailable for fp16 — switch quantization to q8 for CPU?'
            : 'WebGPU shader-f16 unavailable for fp16 — switch quantization to q8 for CPU?',
        };
      }
      return {
        chain: ['webgpu'],
        skippedReasons,
        canFallbackToWasmSameFile: false,
        suggestedSwitchDtype: 'q8',
        blockedReason: null,
      };
    }

    // Offline Voice LLMs in Auto Mode: WebGPU first, same-file WASM fallback ONLY if dtype supports WASM
    const chain: Array<'webgpu' | 'webnn-npu' | 'webnn-gpu' | 'wasm'> = [];
    if (webgpuAvailable && (!meta.requiresWebGpuF16 || shaderF16)) {
      chain.push('webgpu');
    } else if (!webgpuAvailable) {
      skippedReasons.push('WebGPU unavailable');
    } else if (meta.requiresWebGpuF16 && !shaderF16) {
      skippedReasons.push(`WebGPU shader-f16 unavailable for ${dtype}`);
    }
    if (canFallbackToWasmSameFile) {
      chain.push('wasm');
    }
    if (chain.length === 0) {
      return {
        chain: [],
        skippedReasons,
        canFallbackToWasmSameFile: false,
        suggestedSwitchDtype: 'q4',
        blockedReason: `WebGPU unavailable for ${dtype} — switch quantization to q4 for CPU?`,
      };
    }
    return {
      chain,
      skippedReasons,
      canFallbackToWasmSameFile,
      suggestedSwitchDtype,
      blockedReason: null,
    };
  }

  // WebNN modes (`experimental_webnn`, `webnn_npu`, `webnn_gpu`)
  const ordered: Array<'webgpu' | 'webnn-npu' | 'webnn-gpu' | 'wasm'> =
    computeBackend === 'webnn_gpu'
      ? ['webnn-gpu', 'webgpu', 'wasm']
      : ['webnn-npu', 'webnn-gpu', 'webgpu', 'wasm'];

  const chain: Array<'webgpu' | 'webnn-npu' | 'webnn-gpu' | 'wasm'> = [];
  for (const dev of ordered) {
    if (dev === 'webnn-npu') {
      if (webnnNpuAvailable) chain.push(dev);
      else skippedReasons.push('skipped webnn-npu: unavailable');
    } else if (dev === 'webnn-gpu') {
      if (webnnGpuAvailable) chain.push(dev);
      else skippedReasons.push('skipped webnn-gpu: unavailable');
    } else if (dev === 'webgpu') {
      if (webgpuAvailable && (!meta.requiresWebGpuF16 || shaderF16)) {
        if (!((kind === 'ears' || kind === 'eyes') && dtype === 'q8')) {
          chain.push(dev);
        } else {
          skippedReasons.push('skipped webgpu for q8 ears/eyes (WASM faster & safer)');
        }
      } else {
        skippedReasons.push('skipped webgpu: unavailable or missing shader-f16');
      }
    } else if (dev === 'wasm') {
      if (canFallbackToWasmSameFile) chain.push('wasm');
    }
  }

  if (chain.length === 0) {
    return {
      chain: [],
      skippedReasons,
      canFallbackToWasmSameFile,
      suggestedSwitchDtype,
      blockedReason: `No compatible accelerator for ${dtype} — switch quantization to ${suggestedSwitchDtype ?? 'q4'} for CPU?`,
    };
  }

  return {
    chain,
    skippedReasons,
    canFallbackToWasmSameFile,
    suggestedSwitchDtype,
    blockedReason: null,
  };
}

/**
 * Checks whether a specific `(modelId, dtype)` combination is completely cached on disk.
 */
export function isModelDtypeCached(
  report: TransformersCacheReport,
  modelId: string,
  dtype: string,
): boolean {
  const entry = report.models.find((m) => m.modelId === modelId);
  if (!entry || entry.status !== 'cached') return false;
  if (entry.dtypes.length === 0) return true;
  return entry.dtypes.includes(dtype);
}

/**
 * Pure helper: identifies ONLY `.onnx` / `.onnx_data` URLs for `modelId` that belong
 * to a DIFFERENT quantization than `keepDtype` (preserving config/tokenizer & `keepDtype`).
 */
export function selectUrlsToDeleteForOtherQuantizations(
  urls: ReadonlyArray<string>,
  modelId: string,
  keepDtype: string,
): string[] {
  const out: string[] = [];
  for (const url of urls) {
    const parsed = parseHfCacheUrl(url);
    if (parsed.modelId !== modelId) continue;
    if (!parsed.isOnnxWeight) continue;
    if (parsed.detectedDtype && parsed.detectedDtype !== keepDtype) {
      out.push(url);
    }
  }
  return out;
}

/**
 * Deletes older/other `.onnx` quantization files for `modelId` while keeping `keepDtype`
 * and shared config/tokenizer metadata intact.
 */
export async function deleteOtherQuantizationsFromCache(
  modelId: string,
  keepDtype: string,
): Promise<{ deletedCount: number; freedBytes: number }> {
  if (typeof caches === 'undefined' || !modelId || !keepDtype) {
    return { deletedCount: 0, freedBytes: 0 };
  }
  try {
    const names = await caches.keys();
    if (!names.includes(TRANSFORMERS_CACHE_NAME)) {
      return { deletedCount: 0, freedBytes: 0 };
    }
    const cache = await caches.open(TRANSFORMERS_CACHE_NAME);
    const keys = await cache.keys();
    const toDelete = new Set(
      selectUrlsToDeleteForOtherQuantizations(
        keys.map((k) => k.url),
        modelId,
        keepDtype,
      ),
    );
    let deletedCount = 0;
    let freedBytes = 0;
    const manifest = readSizeManifest();
    for (const req of keys) {
      if (!toDelete.has(req.url)) continue;
      try {
        const resp = await cache.match(req);
        freedBytes += readCachedResponseSizeHeaderOnly(req.url, resp, manifest);
      } catch {
        /* ignore */
      }
      if (await cache.delete(req)) {
        delete manifest[req.url];
        deletedCount += 1;
      }
    }
    writeSizeManifest(manifest);
    return { deletedCount, freedBytes };
  } catch {
    return { deletedCount: 0, freedBytes: 0 };
  }
}

/**
 * Deletes ONLY a single quantization's `.onnx` files for `modelId` (or the whole model
 * if no other quantization remains cached for `modelId`).
 */
export async function deleteSingleQuantizationFromCache(
  modelId: string,
  targetDtype: string,
): Promise<{ deletedCount: number; freedBytes: number }> {
  if (typeof caches === 'undefined' || !modelId || !targetDtype) {
    return { deletedCount: 0, freedBytes: 0 };
  }
  const report = await inspectTransformersCache();
  const entry = report.models.find((m) => m.modelId === modelId);
  if (!entry) return { deletedCount: 0, freedBytes: 0 };
  // If this is the ONLY cached dtype for the model, delete the whole model entry cleanly
  if (entry.dtypes.length <= 1) {
    return deleteModelFromTransformersCache(modelId);
  }
  try {
    const cache = await caches.open(TRANSFORMERS_CACHE_NAME);
    const keys = await cache.keys();
    let deletedCount = 0;
    let freedBytes = 0;
    const manifest = readSizeManifest();
    for (const req of keys) {
      const parsed = parseHfCacheUrl(req.url);
      if (
        parsed.modelId === modelId &&
        parsed.isOnnxWeight &&
        parsed.detectedDtype === targetDtype
      ) {
        try {
          const resp = await cache.match(req);
          freedBytes += readCachedResponseSizeHeaderOnly(req.url, resp, manifest);
        } catch {
          /* ignore */
        }
        if (await cache.delete(req)) {
          delete manifest[req.url];
          deletedCount += 1;
        }
      }
    }
    writeSizeManifest(manifest);
    return { deletedCount, freedBytes };
  } catch {
    return { deletedCount: 0, freedBytes: 0 };
  }
}

/**
 * Detects WebGPU pipeline/device/OOM/timeout failures that should trigger automatic per-model WASM fallback.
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
    msg.includes('validation error') ||
    msg.includes('compile timed out')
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
    const manifest = readSizeManifest();
    const seenUrls = new Set<string>();

    for (const req of keys) {
      seenUrls.add(req.url);
      let sizeBytes = 0;
      try {
        const resp = await cache.match(req);
        sizeBytes = readCachedResponseSizeHeaderOnly(req.url, resp, manifest);
      } catch {
        sizeBytes = manifest[req.url] ?? 0;
      }
      rawEntries.push({ url: req.url, sizeBytes });
    }

    // Prune stale manifest keys that are no longer in transformers-cache
    for (const key of Object.keys(manifest)) {
      if (!seenUrls.has(key)) delete manifest[key];
    }
    writeSizeManifest(manifest);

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
    const manifest = readSizeManifest();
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
          freedBytes += readCachedResponseSizeHeaderOnly(req.url, resp, manifest);
        } catch {
          /* ignore size measurement error */
        }
        const ok = await cache.delete(req);
        if (ok) {
          delete manifest[req.url];
          deletedCount += 1;
        }
      }
    }
    writeSizeManifest(manifest);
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
