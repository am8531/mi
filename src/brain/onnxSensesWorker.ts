/// <reference lib="webworker" />

import {
  AutoConfig,
  AutoModel,
  AutoProcessor,
  env,
  ModelRegistry,
  pipeline,
  RawImage,
} from '@huggingface/transformers';
import {
  coerceUnifiedDtype,
  DEFAULT_UNIFIED_BACKEND,
  formatUnifiedClassificationText,
  formatUnifiedTextForPurpose,
  l2NormalizeStrict,
  PROGRESS_THROTTLE_MS,
  scoreUnifiedImageAgainstLabels,
  shouldEmitThrottledProgress,
  UNIFIED_EMBED_DIM,
  UNIFIED_EMBEDDING_MODEL_ID,
  type UnifiedBackendPref,
  type UnifiedTextPurpose,
} from './unifiedSensesUtils';
import {
  cleanPartialOrphanedCache,
  deleteModelFromTransformersCache,
  deleteOtherQuantizationsFromCache,
  deleteSingleQuantizationFromCache,
  getDefaultQuantizationForModel,
  getValidQuantizationsForModel,
  inspectTransformersCache,
  isModelDtypeCached,
  isQuantizationDtype,
  isWebGpuRuntimeError,
  planBackendsForSingleQuantization,
  QUANTIZATION_META,
  TRANSFORMERS_CACHE_NAME,
  type ModelSenseKind,
  type QuantizationDtype,
} from './onnxCacheInspector';
import {
  configureLocalOrtWasm,
  fetchWithStallGuard,
  formatSessionInitStage,
  formatWarmupCompleteStage,
  formatWeightsReadyStage,
  HEADER_REDIRECT_TIMEOUT_MS,
  STREAM_CHUNK_STALL_TIMEOUT_MS,
} from './ortLoadGuard';
import { MultiFileDownloadTracker } from './multiFileDownloadTracker';

// Enable full offline caching in Transformers.js v4 (model weights + local /ort/ WASM runtime)
// NEVER pair `allowLocalModels = false` with `local_files_only: true` (throws invalid config error).
env.useBrowserCache = true;
env.useWasmCache = true;
env.allowLocalModels = false;
env.cacheKey = TRANSFORMERS_CACHE_NAME;

// Point ONNX Runtime Web strictly at locally-bundled /ort/ assets with single-thread,
// non-proxied execution (zero CDN fetches in APK, zero nested sub-worker deadlocks in Android WebView).
configureLocalOrtWasm(
  env as unknown as Parameters<typeof configureLocalOrtWasm>[0],
  typeof self !== 'undefined' ? self.location?.origin : undefined,
);

export const EARS_MODEL_IDS = {
  minilm: 'Xenova/all-MiniLM-L6-v2',
  bge_base: 'Xenova/bge-base-en-v1.5',
  bge_large: 'Xenova/bge-large-en-v1.5',
} as const;

export const EYES_MODEL_IDS = {
  clip_b32: 'Xenova/clip-vit-base-patch32',
  clip_b16: 'Xenova/clip-vit-base-patch16',
  clip_l14: 'Xenova/clip-vit-large-patch14',
} as const;

export type OnnxDevice = 'webgpu' | 'webnn-npu' | 'webnn-gpu' | 'wasm';
export type ComputeBackendPref =
  | 'auto'
  | 'experimental_webnn'
  | 'webgpu'
  | 'webnn_npu'
  | 'webnn_gpu'
  | 'wasm';
export type EarsModelVariant = keyof typeof EARS_MODEL_IDS;
export type EyesModelVariant = keyof typeof EYES_MODEL_IDS;

const WORKER_EARS_TARGET_DIM = 1024;
const WORKER_EYES_TARGET_DIM = 768;

interface WebGpuProbeInfo {
  available: boolean;
  vendor: string;
  architecture: string;
  device: string;
  description: string;
  adapterName: string;
  isFallbackAdapter: boolean;
  shaderF16: boolean;
  error: string | null;
}

interface WebNnDeviceProbe {
  available: boolean;
  error: string | null;
}

interface WebNnProbeInfo {
  supported: boolean;
  npu: WebNnDeviceProbe;
  gpu: WebNnDeviceProbe;
  cpu: WebNnDeviceProbe;
  androidLiteRtNote: boolean;
}

interface HardwareProbeReport {
  probedAt: number;
  webgpu: WebGpuProbeInfo;
  webnn: WebNnProbeInfo;
  userAgent: string;
}

interface WorkerRequest {
  id: number;
  type:
    | 'probe_hardware'
    | 'inspect_cache'
    | 'probe_available_dtypes'
    | 'load_ears'
    | 'load_eyes'
    | 'load_unified'
    | 'embed_text'
    | 'embed_image'
    | 'score_clip_sketch'
    | 'dispose_ears'
    | 'dispose_eyes'
    | 'dispose_unified'
    | 'cancel_load'
    | 'delete_model_cache'
    | 'delete_model_dtype'
    | 'clean_partial_cache'
    | 'clear_cache';
  sense?: ModelSenseKind;
  kind?: ModelSenseKind;
  modelId?: string;
  dtype?: QuantizationDtype;
  replaceOlderQuantization?: boolean;
  computeBackend?: ComputeBackendPref;
  earsVariant?: EarsModelVariant;
  eyesVariant?: EyesModelVariant;
  useUnified?: boolean;
  unifiedBackend?: UnifiedBackendPref;
  textPurpose?: UnifiedTextPurpose;
  textTitle?: string;
  text?: string;
  rgba?: Uint8ClampedArray;
  width?: number;
  height?: number;
  labels?: string[];
  mode?: 'sketch' | 'world_scene';
}

type DisposableObj = {
  dispose?: () => Promise<void> | void;
  model?: { dispose?: () => Promise<void> | void };
};
type GenericPipeline = ((
  input: unknown,
  options?: Record<string, unknown> | string[],
) => Promise<unknown>) &
  DisposableObj & {
    tokenizer?: {
      apply_chat_template?: (
        messages: Array<{ role: string; content: string }>,
        options?: Record<string, unknown>,
      ) => unknown;
    };
  };

type ClipZeroShotPipeline = ((
  image: unknown,
  candidateLabels: string[],
  options?: Record<string, unknown>,
) => Promise<Array<{ label: string; score: number }>>) &
  DisposableObj & {
    processor?: (images: unknown) => Promise<{ pixel_values: unknown }>;
    tokenizer?: (
      texts: string[],
      options?: Record<string, unknown>,
    ) => Record<string, unknown>;
    model?: ((inputs: Record<string, unknown>) => Promise<{
      image_embeds?: { data?: ArrayLike<number>; dims?: number[] };
      text_embeds?: { data?: ArrayLike<number>; dims?: number[] };
      logits_per_image?: unknown;
    }>) & {
      get_image_features?: (inputs: { pixel_values: unknown }) => Promise<unknown>;
      dispose?: () => Promise<void> | void;
      config?: { model_type?: string };
    };
  };

class SuggestedSwitchError extends Error {
  public readonly suggestedSwitchDtype: QuantizationDtype | null;
  constructor(message: string, suggestedSwitchDtype: QuantizationDtype | null) {
    super(message);
    this.name = 'SuggestedSwitchError';
    this.suggestedSwitchDtype = suggestedSwitchDtype;
  }
}

let cachedHardwareReport: HardwareProbeReport | null = null;

// Per-(role, modelId, dtype) WebGPU fault quarantine
const forcedWasmModels = new Set<string>();

let earsPipe: GenericPipeline | null = null;
let loadedEarsVariant: EarsModelVariant | null = null;
let earsDevice: OnnxDevice = 'wasm';
let earsDtype: QuantizationDtype = 'q8';
let earsBackendUsed: ComputeBackendPref = 'auto';

// Single CLIP zero-shot pipeline + cached normalized text-prompt embeddings (zero Dual-CLIP double loading!)
let clipZeroShotPipe: ClipZeroShotPipeline | null = null;
let clipDummyPixelValues: unknown | null = null;
let clipDummyTextInputs: Record<string, unknown> | null = null;
let loadedEyesVariant: EyesModelVariant | null = null;
let eyesDevice: OnnxDevice = 'wasm';
let eyesDtype: QuantizationDtype = 'q8';
let eyesBackendUsed: ComputeBackendPref = 'auto';
let loggedRealClipEmbedDim = false;
const clipTextCache = new Map<string, { native: Float32Array; adapted768: Float32Array }>();

// Unified Multimodal Senses (`onnx-community/embeddinggemma-2-ONNX`, Text + Vision ONLY, 768d shared space)
type UnifiedEmbeddingModel = ((inputs: Record<string, unknown>) => Promise<{
  sentence_embedding?: { data?: ArrayLike<number>; dims?: number[] };
  last_hidden_state?: { data?: ArrayLike<number>; dims?: number[] };
}>) &
  DisposableObj;
type UnifiedEmbeddingProcessor = (
  text: string | string[] | null,
  images?: RawImage | RawImage[] | null,
) => Promise<Record<string, unknown>>;

let unifiedModel: UnifiedEmbeddingModel | null = null;
let unifiedProcessor: UnifiedEmbeddingProcessor | null = null;
let unifiedDevice: OnnxDevice = 'wasm';
let unifiedDtype: QuantizationDtype = 'q4';
let unifiedBackendUsed: ComputeBackendPref = 'auto';
let unifiedBackendPrefUsed: UnifiedBackendPref = DEFAULT_UNIFIED_BACKEND;
let loggedUnifiedActive = false;
const unifiedLabelCache = new Map<string, Float32Array>();

// Per-role URL-matched AbortController plumbing so Ears, Eyes & Unified download AND cancel independently!
const activeModelIds: Record<ModelSenseKind, string | null> = {
  ears: null,
  eyes: null,
  llm: null,
  unified: null,
};
const abortControllers: Record<ModelSenseKind, AbortController | null> = {
  ears: null,
  eyes: null,
  llm: null,
  unified: null,
};

function matchSenseForUrl(url: string): ModelSenseKind | null {
  for (const role of ['ears', 'eyes', 'llm', 'unified'] as const) {
    const modelId = activeModelIds[role];
    if (!modelId) continue;
    const encoded = modelId.split('/').map(encodeURIComponent).join('/');
    if (url.includes(modelId) || url.includes(encoded)) {
      return role;
    }
  }
  return null;
}

const nativeFetch = globalThis.fetch.bind(globalThis);
env.fetch = (input: string | URL, init?: RequestInit) => {
  const urlStr = typeof input === 'string' ? input : input.toString();
  const matchedSense = matchSenseForUrl(urlStr);
  const ctrl = matchedSense ? abortControllers[matchedSense] : null;
  return fetchWithStallGuard(nativeFetch, input, init, {
    userSignal: ctrl?.signal ?? null,
    headerTimeoutMs: HEADER_REDIRECT_TIMEOUT_MS,
    stallTimeoutMs: STREAM_CHUNK_STALL_TIMEOUT_MS,
    origin: typeof self !== 'undefined' ? self.location?.origin : undefined,
  });
};

// Short WebGPU-only mutex: serializes ONLY WebGPU shader compilation / WebGPU session.run()
// NEVER wraps network downloads or WASM loads so Ears, Eyes, and Voice never deadlock each other!
let gpuOpQueue: Promise<unknown> = Promise.resolve();
function enqueueGpuOp<T>(fn: () => Promise<T>): Promise<T> {
  const next = gpuOpQueue.then(fn, fn);
  gpuOpQueue = next.then(
    () => undefined,
    () => undefined,
  );
  return next;
}

function postLog(
  level: 'info' | 'ok' | 'warn' | 'error',
  category: 'HW' | 'EARS' | 'EYES' | 'UNIFIED' | 'LLM' | 'CACHE',
  message: string,
) {
  self.postMessage({
    type: 'runtime_log',
    ts: Date.now(),
    level,
    category,
    message,
  });
}

function isAbortError(err: unknown): boolean {
  if (!err) return false;
  if (err instanceof DOMException && err.name === 'AbortError') return true;
  const msg = (err instanceof Error ? `${err.name} ${err.message}` : String(err)).toLowerCase();
  return msg.includes('aborterror') || msg.includes('cancelled') || msg.includes('aborted');
}

function getSuggestedSwitchFromError(err: unknown): QuantizationDtype | null {
  if (err instanceof SuggestedSwitchError) return err.suggestedSwitchDtype;
  if (err && typeof err === 'object' && 'suggestedSwitchDtype' in err) {
    const val = (err as { suggestedSwitchDtype?: unknown }).suggestedSwitchDtype;
    if (typeof val === 'string' && isQuantizationDtype(val)) return val;
  }
  return null;
}

async function safeDispose(obj: unknown): Promise<void> {
  if (!obj || typeof obj !== 'object') return;
  const d = obj as DisposableObj;
  try {
    if (typeof d.dispose === 'function') {
      await d.dispose();
    } else if (d.model && typeof d.model.dispose === 'function') {
      await d.model.dispose();
    }
  } catch {
    // Ignore benign disposal errors on already-released ORT sessions
  }
}

async function disposeEars(): Promise<void> {
  const old = earsPipe;
  earsPipe = null;
  loadedEarsVariant = null;
  await safeDispose(old);
}

async function disposeEyes(): Promise<void> {
  const oldZs = clipZeroShotPipe;
  clipZeroShotPipe = null;
  clipDummyPixelValues = null;
  clipDummyTextInputs = null;
  loadedEyesVariant = null;
  loggedRealClipEmbedDim = false;
  clipTextCache.clear();
  await safeDispose(oldZs);
}

async function disposeUnified(): Promise<void> {
  const oldModel = unifiedModel;
  unifiedModel = null;
  unifiedProcessor = null;
  loggedUnifiedActive = false;
  unifiedLabelCache.clear();
  await safeDispose(oldModel);
}

async function probeWebGPU(): Promise<WebGpuProbeInfo> {
  const empty: WebGpuProbeInfo = {
    available: false,
    vendor: '',
    architecture: '',
    device: '',
    description: '',
    adapterName: '',
    isFallbackAdapter: false,
    shaderF16: false,
    error: null,
  };
  try {
    const nav = globalThis.navigator as Navigator & {
      gpu?: {
        requestAdapter?: () => Promise<{
          info?: {
            vendor?: string;
            architecture?: string;
            device?: string;
            description?: string;
          };
          isFallbackAdapter?: boolean;
          features?: { has?: (feat: string) => boolean };
        } | null>;
      };
    };
    if (typeof nav === 'undefined' || !('gpu' in nav) || !nav.gpu?.requestAdapter) {
      return { ...empty, error: 'navigator.gpu unavailable in this browser/context' };
    }
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) {
      return { ...empty, error: 'navigator.gpu.requestAdapter() returned null' };
    }
    const info = adapter.info ?? {};
    const vendor = typeof info.vendor === 'string' ? info.vendor.trim() : '';
    const architecture = typeof info.architecture === 'string' ? info.architecture.trim() : '';
    const device = typeof info.device === 'string' ? info.device.trim() : '';
    const description = typeof info.description === 'string' ? info.description.trim() : '';
    const adapterName = [vendor, architecture, device, description]
      .filter((s) => s.length > 0)
      .filter((s, idx, arr) => arr.indexOf(s) === idx)
      .join(' · ');
    const isFallbackAdapter = Boolean(
      (adapter as unknown as { isFallbackAdapter?: boolean }).isFallbackAdapter,
    );
    const shaderF16 = Boolean(adapter.features?.has?.('shader-f16'));
    return {
      available: true,
      vendor,
      architecture,
      device,
      description,
      adapterName: adapterName || 'WebGPU Adapter',
      isFallbackAdapter,
      shaderF16,
      error: null,
    };
  } catch (err) {
    return {
      ...empty,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

async function probeWebNN(): Promise<WebNnProbeInfo> {
  const ua = typeof globalThis.navigator !== 'undefined' ? globalThis.navigator.userAgent ?? '' : '';
  const isAndroid = /android/i.test(ua);
  const nav = globalThis.navigator as Navigator & {
    ml?: {
      createContext?: (opts: { deviceType: 'npu' | 'gpu' | 'cpu' }) => Promise<{
        destroy?: () => void;
      } | null>;
    };
  };

  if (typeof nav === 'undefined' || !('ml' in nav) || typeof nav.ml?.createContext !== 'function') {
    const msg = 'navigator.ml (WebNN API) not exposed by browser runtime';
    return {
      supported: false,
      npu: { available: false, error: msg },
      gpu: { available: false, error: msg },
      cpu: { available: false, error: msg },
      androidLiteRtNote: isAndroid,
    };
  }

  const testDevice = async (deviceType: 'npu' | 'gpu' | 'cpu'): Promise<WebNnDeviceProbe> => {
    try {
      const ctx = await nav.ml!.createContext!({ deviceType });
      if (!ctx) {
        return { available: false, error: `createContext(${deviceType}) returned null` };
      }
      if (typeof ctx.destroy === 'function') {
        try {
          ctx.destroy();
        } catch {
          /* ignore */
        }
      }
      return { available: true, error: null };
    } catch (err) {
      return {
        available: false,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  };

  const [npu, gpu, cpu] = await Promise.all([
    testDevice('npu'),
    testDevice('gpu'),
    testDevice('cpu'),
  ]);

  return {
    supported: true,
    npu,
    gpu,
    cpu,
    androidLiteRtNote: isAndroid,
  };
}

async function probeHardware(emitLogs = true): Promise<HardwareProbeReport> {
  const [webgpu, webnn] = await Promise.all([probeWebGPU(), probeWebNN()]);
  const ua = typeof globalThis.navigator !== 'undefined' ? globalThis.navigator.userAgent ?? '' : '';
  const report: HardwareProbeReport = {
    probedAt: Date.now(),
    webgpu,
    webnn,
    userAgent: ua,
  };
  cachedHardwareReport = report;
  forcedWasmModels.clear();

  if (emitLogs) {
    if (webgpu.available) {
      postLog(
        'ok',
        'HW',
        `WebGPU ready: ${webgpu.adapterName} (shader-f16=${webgpu.shaderF16 ? 'yes' : 'no'}, fallback=${webgpu.isFallbackAdapter ? 'yes' : 'no'})`,
      );
    } else {
      postLog('warn', 'HW', `WebGPU unavailable: ${webgpu.error ?? 'no adapter'}`);
    }

    if (webnn.supported) {
      postLog(
        webnn.npu.available || webnn.gpu.available ? 'ok' : 'info',
        'HW',
        `WebNN probed: npu=${webnn.npu.available ? '✓' : '✗'} · gpu=${webnn.gpu.available ? '✓' : '✗'} · cpu=${webnn.cpu.available ? '✓' : '✗'}`,
      );
      if (webnn.androidLiteRtNote) {
        postLog(
          'info',
          'HW',
          'Android note: WebNN npu may route via in-process LiteRT when enabled in WebView/Chrome.',
        );
      }
    } else {
      postLog('info', 'HW', `WebNN unavailable: ${webnn.npu.error ?? 'navigator.ml not exposed'}`);
    }
  }

  return report;
}

const lastProgressEmitBySense = new Map<string, number>();

function postProgress(params: {
  sense: ModelSenseKind;
  phase: 'loading_cache' | 'downloading' | 'compiling';
  progress: number;
  loadedBytes?: number;
  totalBytes?: number;
  file?: string;
  statusText?: string;
  rawStatus?: string;
  force?: boolean;
}) {
  const clamped = Math.max(0, Math.min(100, Math.round(params.progress)));
  const nowMs = Date.now();
  if (
    !shouldEmitThrottledProgress({
      key: params.sense,
      nowMs,
      lastEmitByKey: lastProgressEmitBySense,
      force: params.force,
      phase: params.phase,
      progress: clamped,
      status: params.rawStatus,
      minIntervalMs: PROGRESS_THROTTLE_MS,
    })
  ) {
    return;
  }
  self.postMessage({
    type: 'progress',
    sense: params.sense,
    phase: params.phase,
    progress: clamped,
    loadedBytes: params.loadedBytes ?? 0,
    totalBytes: params.totalBytes ?? 0,
    file: params.file ?? '',
    statusText: params.statusText ?? '',
  });
}

/**
 * Races an in-flight ONNX load against explicit user cancellation ONLY.
 * Local WASM/WebGPU session initialization is NEVER prematurely killed by a fixed compile timer;
 * network stalls are handled strictly inside `fetchWithStallGuard` (20s zero-bytes guard).
 */
function raceWithUserAbort<T>(ctrl: AbortController, promise: Promise<T>): Promise<T> {
  if (ctrl.signal.aborted) {
    return Promise.reject(new DOMException('Download cancelled by user', 'AbortError'));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => {
      reject(new DOMException('Download cancelled by user', 'AbortError'));
    };
    ctrl.signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (val) => {
        ctrl.signal.removeEventListener('abort', onAbort);
        resolve(val);
      },
      (err) => {
        ctrl.signal.removeEventListener('abort', onAbort);
        reject(err);
      },
    );
  });
}

function createProgressCallback(
  sense: ModelSenseKind,
  initialPhase: 'loading_cache' | 'downloading',
  onCompileStageEntered: () => void,
) {
  let phase: 'loading_cache' | 'downloading' | 'compiling' = initialPhase;
  let enteredCompile = false;
  const tracker = new MultiFileDownloadTracker({
    isLlm: false,
    fromCache: initialPhase === 'loading_cache',
    logPrefix:
      sense === 'ears' ? '[EARS DL]' : sense === 'unified' ? '[UNIFIED DL]' : '[EYES DL]',
  });

  const enterCompiling = (fileLabel = '') => {
    if (!enteredCompile) {
      enteredCompile = true;
      phase = 'compiling';
      onCompileStageEntered();
    }
    const totalBytes = tracker.getTotalDownloadedBytes();
    postProgress({
      sense,
      phase: 'compiling',
      progress: 100,
      loadedBytes: totalBytes,
      totalBytes,
      file: fileLabel,
      statusText: 'Compiling / Initializing...',
      rawStatus: 'done',
      force: true,
    });
  };

  const cb = (evt: Record<string, unknown>) => {
    const status = typeof evt.status === 'string' ? evt.status : '';
    const file = typeof evt.file === 'string' ? evt.file : '';

    // Handle Transformers.js v4 `progress_total` when present (still guarding against tiny graphs)
    if (status === 'progress_total') {
      if (enteredCompile) return;
      const loaded = typeof evt.loaded === 'number' && Number.isFinite(evt.loaded) ? evt.loaded : 0;
      const total = typeof evt.total === 'number' && Number.isFinite(evt.total) ? evt.total : 0;
      const rawPct =
        typeof evt.progress === 'number' && Number.isFinite(evt.progress)
          ? evt.progress
          : total > 0
            ? (loaded / total) * 100
            : 0;
      postProgress({
        sense,
        phase: initialPhase === 'loading_cache' ? 'loading_cache' : 'downloading',
        progress: Math.min(99, rawPct),
        loadedBytes: loaded,
        totalBytes: total,
        file,
        rawStatus: status,
        statusText:
          initialPhase === 'loading_cache' ? 'Loading from local cache...' : 'Downloading...',
      });
      return;
    }

    const res = tracker.onProgress({
      status,
      file,
      progress: typeof evt.progress === 'number' ? evt.progress : undefined,
      loaded: typeof evt.loaded === 'number' ? evt.loaded : undefined,
      total: typeof evt.total === 'number' ? evt.total : undefined,
    });

    if (enteredCompile) return;

    if (res.readyToCompile) {
      enterCompiling(res.activeFile || file);
      return;
    }

    postProgress({
      sense,
      phase,
      progress: Math.min(99, res.percent),
      loadedBytes: res.displayLoadedBytes,
      totalBytes: res.displayTotalBytes,
      file: res.activeFile || file,
      rawStatus: status,
      statusText:
        phase === 'loading_cache'
          ? 'Loading from local cache...'
          : res.displayLine || status || 'Downloading...',
    });
  };

  return { callback: cb, enterCompiling };
}

function l2Normalize(vec: Float32Array): Float32Array {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) normSq += vec[i] * vec[i];
  const inv = normSq > 1e-10 ? 1 / Math.sqrt(normSq) : 0;
  if (inv > 0) {
    for (let i = 0; i < vec.length; i++) vec[i] *= inv;
  }
  return vec;
}

function adaptToFixedDim(raw: ArrayLike<number>, targetDim: number, zeroPadSmaller = true): Float32Array {
  const out = new Float32Array(targetDim);
  const n = raw.length;
  if (n === 0) return out;
  if (n === targetDim) {
    for (let i = 0; i < targetDim; i++) out[i] = Number(raw[i]) || 0;
  } else if (n < targetDim && zeroPadSmaller) {
    for (let i = 0; i < n; i++) out[i] = Number(raw[i]) || 0;
  } else {
    for (let i = 0; i < n; i++) {
      const val = Number(raw[i]) || 0;
      const b1 = i % targetDim;
      const b2 = (i * 31 + 7) % targetDim;
      const sign = (i & 1) === 0 ? 1 : -1;
      out[b1] += val;
      out[b2] += val * 0.35 * sign;
    }
  }
  return l2Normalize(out);
}

function extractFlatVector(tensorOut: unknown): Float32Array {
  if (!tensorOut) return new Float32Array(0);
  if (tensorOut instanceof Float32Array) return tensorOut;
  const obj = tensorOut as {
    data?: ArrayLike<number>;
    image_embeds?: { data?: ArrayLike<number> };
    text_embeds?: { data?: ArrayLike<number> };
  };
  const dataSource = obj.image_embeds?.data ?? obj.text_embeds?.data ?? obj.data;
  if (dataSource && typeof dataSource.length === 'number') {
    const arr = new Float32Array(dataSource.length);
    for (let i = 0; i < dataSource.length; i++) arr[i] = Number(dataSource[i]) || 0;
    return arr;
  }
  if (Array.isArray(tensorOut)) {
    const flat: number[] = [];
    const walk = (x: unknown) => {
      if (typeof x === 'number') flat.push(x);
      else if (Array.isArray(x)) x.forEach(walk);
    };
    walk(tensorOut);
    return Float32Array.from(flat);
  }
  return new Float32Array(0);
}

function stripThinkingAndFormat(raw: string): string {
  let s = raw
    .replace(/<think>[\s\S]*?<\/think>/gi, ' ')
    .replace(/<think>[\s\S]*$/gi, ' ')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/^(?:mi|assistant|model)\s*:\s*/i, '')
    .trim();
  if (s.startsWith('"') && s.endsWith('"') && s.length > 2) {
    s = s.slice(1, -1).trim();
  }
  return s.slice(0, 220);
}

async function isCachedOnDiskForDtype(
  task: 'feature-extraction' | 'zero-shot-image-classification' | 'text-generation',
  modelId: string,
  dtype: QuantizationDtype,
): Promise<boolean> {
  const report = await inspectTransformersCache();
  if (isModelDtypeCached(report, modelId, dtype)) return true;
  // Best-effort check via Transformers.js v4 ModelRegistry (never throws)
  try {
    if (typeof ModelRegistry?.is_pipeline_cached === 'function') {
      const ok = await ModelRegistry.is_pipeline_cached(task, modelId, { dtype });
      if (ok) return true;
    }
  } catch {
    /* ignore */
  }
  return false;
}

async function maybeReplaceOlderQuantizations(
  category: 'EARS' | 'EYES' | 'UNIFIED' | 'LLM' | 'CACHE',
  modelId: string,
  keepDtype: QuantizationDtype,
  replaceOlder: boolean,
): Promise<void> {
  if (!replaceOlder) return;
  const cleaned = await deleteOtherQuantizationsFromCache(modelId, keepDtype);
  if (cleaned.deletedCount > 0) {
    postLog(
      'info',
      category,
      `Replaced older quantization for ${modelId} (${cleaned.deletedCount} file(s), ${(cleaned.freedBytes / (1024 * 1024)).toFixed(1)} MB freed).`,
    );
  }
}

/**
 * Loads Semantic Ears strictly using the user-selected quantization (`dtype`).
 * - NEVER passes `local_files_only: true`
 * - NEVER silently switches quantization behind the user's back
 * - Runs independently from Eyes & Voice (only WebGPU compile/warmup uses `enqueueGpuOp`)
 */
async function ensureEarsLoaded(
  variant: EarsModelVariant = 'bge_base',
  backendPref: ComputeBackendPref = 'auto',
  requestedDtype?: QuantizationDtype,
  replaceOlderQuantization = true,
  forceWasm = false,
): Promise<{ device: OnnxDevice; dtype: QuantizationDtype; loadTimeMs: number; fromCache: boolean }> {
  const hw = cachedHardwareReport ?? (await probeHardware(true));
  const modelId = EARS_MODEL_IDS[variant];
  const dtype: QuantizationDtype =
    requestedDtype ??
    getDefaultQuantizationForModel('ears', modelId, hw.webgpu.available, hw.webgpu.shaderF16);

  if (
    !forceWasm &&
    earsPipe &&
    loadedEarsVariant === variant &&
    earsBackendUsed === backendPref &&
    earsDtype === dtype
  ) {
    return { device: earsDevice, dtype: earsDtype, loadTimeMs: 0, fromCache: true };
  }

  await disposeEars();

  const quarantineKey = `ears:${modelId}:${dtype}`;
  const useForceWasm = forceWasm || forcedWasmModels.has(quarantineKey);
  const plan = planBackendsForSingleQuantization({
    kind: 'ears',
    modelId,
    dtype,
    computeBackend: backendPref,
    webgpuAvailable: hw.webgpu.available,
    shaderF16: hw.webgpu.shaderF16,
    webnnNpuAvailable: hw.webnn.supported && hw.webnn.npu.available,
    webnnGpuAvailable: hw.webnn.supported && hw.webnn.gpu.available,
    forceWasm: useForceWasm,
  });
  for (const r of plan.skippedReasons) postLog('info', 'EARS', r);

  if (plan.chain.length === 0) {
    const msg = plan.blockedReason ?? `No compatible backend for Ears (${dtype}).`;
    postLog('warn', 'EARS', msg);
    throw new SuggestedSwitchError(msg, plan.suggestedSwitchDtype);
  }

  const fromCache = await isCachedOnDiskForDtype('feature-extraction', modelId, dtype);
  const ctrl = new AbortController();
  abortControllers.ears = ctrl;
  activeModelIds.ears = modelId;

  let lastErr: unknown = null;
  try {
    for (const device of plan.chain) {
      if (ctrl.signal.aborted) {
        throw new DOMException('Download cancelled by user', 'AbortError');
      }

      const t0 = performance.now();
      const initialPhase = fromCache ? 'loading_cache' : 'downloading';
      let stage1And2Logged = false;
      const logInitStagesOnce = () => {
        if (stage1And2Logged) return;
        stage1And2Logged = true;
        postLog('info', 'EARS', formatWeightsReadyStage(fromCache));
        postLog('info', 'EARS', formatSessionInitStage(device, dtype));
      };
      const prog = createProgressCallback('ears', initialPhase, () => {
        logInitStagesOnce();
      });

      postProgress({
        sense: 'ears',
        phase: initialPhase,
        progress: fromCache ? 18 : 4,
        statusText: fromCache
          ? 'Loading from local cache...'
          : 'Downloading from Hugging Face...',
        force: true,
      });
      postLog(
        'info',
        'EARS',
        `${fromCache ? 'Loading from local cache' : 'Downloading'} ${modelId} on ${device} (dtype=${dtype})...`,
      );
      if (fromCache) {
        logInitStagesOnce();
      }

      let partial: GenericPipeline | null = null;
      try {
        const initAndWarmup = async () => {
          const pipe = (await pipeline('feature-extraction', modelId, {
            device,
            dtype,
            progress_callback: prog.callback,
          } as Record<string, unknown>)) as unknown as GenericPipeline;

          prog.enterCompiling();
          logInitStagesOnce();
          const tWarm0 = performance.now();
          await pipe('hi', {
            pooling: variant === 'minilm' ? 'mean' : 'cls',
            normalize: true,
          });
          const warmupMs = Math.max(1, Math.round(performance.now() - tWarm0));
          postLog('info', 'EARS', formatWarmupCompleteStage(warmupMs));
          return pipe;
        };

        partial = await raceWithUserAbort(
          ctrl,
          device === 'webgpu' ? enqueueGpuOp(initAndWarmup) : initAndWarmup(),
        );

        earsPipe = partial;
        loadedEarsVariant = variant;
        earsDevice = device;
        earsDtype = dtype;
        earsBackendUsed = backendPref;
        const loadTimeMs = Math.max(1, Math.round(performance.now() - t0));
        postLog(
          'ok',
          'EARS',
          `Confirmed ${modelId} on ${device} (${dtype})${fromCache ? ' [local cache]' : ''} in ${loadTimeMs}ms`,
        );
        await maybeReplaceOlderQuantizations('EARS', modelId, dtype, replaceOlderQuantization);
        return { device, dtype, loadTimeMs, fromCache };
      } catch (err) {
        lastErr = err;
        await safeDispose(partial);
        if (isAbortError(err)) {
          postLog('warn', 'EARS', 'Load cancelled by user.');
          throw err;
        }
        const msg = err instanceof Error ? err.message : String(err);
        if (device === 'webgpu' && isWebGpuRuntimeError(err)) {
          forcedWasmModels.add(quarantineKey);
          if (plan.canFallbackToWasmSameFile) {
            postLog(
              'warn',
              'EARS',
              `WebGPU failed on ${dtype} (${msg}) — retrying exact cached file on WASM CPU`,
            );
            continue;
          }
          const promptMsg = `WebGPU failed on ${dtype} (${msg}) — switch quantization to ${plan.suggestedSwitchDtype ?? 'q8'} for CPU?`;
          postLog('error', 'EARS', promptMsg);
          throw new SuggestedSwitchError(promptMsg, plan.suggestedSwitchDtype ?? 'q8');
        }
        postLog('warn', 'EARS', `${device} (${dtype}) failed: ${msg}`);
      }
    }

    const finalMsg = lastErr instanceof Error ? lastErr.message : 'Failed to load Semantic Ears';
    postLog('error', 'EARS', `Load failed: ${finalMsg}`);
    throw new SuggestedSwitchError(
      finalMsg,
      plan.canFallbackToWasmSameFile ? null : plan.suggestedSwitchDtype,
    );
  } finally {
    if (abortControllers.ears === ctrl) abortControllers.ears = null;
    if (activeModelIds.ears === modelId) activeModelIds.ears = null;
  }
}

function extractBatchNormalizedVectors(
  tensor: { data?: ArrayLike<number>; dims?: number[] } | undefined,
  expectedCount: number,
): Float32Array[] {
  if (!tensor?.data || expectedCount <= 0) return [];
  const data = tensor.data;
  const totalLen = data.length;
  if (totalLen === 0) return [];
  const dim =
    Array.isArray(tensor.dims) && tensor.dims.length >= 2
      ? Number(tensor.dims[tensor.dims.length - 1])
      : Math.floor(totalLen / expectedCount);
  if (!Number.isFinite(dim) || dim <= 0 || dim * expectedCount > totalLen) {
    return [];
  }
  const out: Float32Array[] = [];
  for (let row = 0; row < expectedCount; row++) {
    const vec = new Float32Array(dim);
    const offset = row * dim;
    for (let j = 0; j < dim; j++) {
      vec[j] = Number(data[offset + j]) || 0;
    }
    out.push(l2Normalize(vec));
  }
  return out;
}

async function ensureClipTextEmbeddings(
  pipe: ClipZeroShotPipeline,
  prompts: string[],
): Promise<boolean> {
  if (!pipe.model || !pipe.tokenizer || !clipDummyPixelValues) {
    return false;
  }
  const missing: string[] = [];
  const seen = new Set<string>();
  for (const p of prompts) {
    if (!clipTextCache.has(p) && !seen.has(p)) {
      seen.add(p);
      missing.push(p);
    }
  }
  if (missing.length === 0) return true;

  const isSiglip = pipe.model.config?.model_type === 'siglip';
  const textInputs = pipe.tokenizer(missing, {
    padding: isSiglip ? 'max_length' : true,
    truncation: true,
  });
  const out = await pipe.model({
    ...textInputs,
    pixel_values: clipDummyPixelValues,
  });
  const rows = extractBatchNormalizedVectors(out.text_embeds, missing.length);
  if (rows.length !== missing.length) {
    return false;
  }
  for (let i = 0; i < missing.length; i++) {
    const native = rows[i];
    const adapted768 = new Float32Array(adaptToFixedDim(native, WORKER_EYES_TARGET_DIM, true));
    clipTextCache.set(missing[i], { native, adapted768 });
  }
  return true;
}

function logRealClipEmbeddingOnce(nativeDim: number): void {
  if (loggedRealClipEmbedDim || nativeDim <= 0) return;
  loggedRealClipEmbedDim = true;
  postLog('ok', 'EYES', `Real CLIP embedding active (dim=${nativeDim})`);
}

async function runClipImageTower(
  pipe: ClipZeroShotPipeline,
  rawImg: RawImage,
): Promise<{ native: Float32Array; adapted768: Float32Array } | null> {
  if (!pipe.model || !pipe.processor) {
    return null;
  }
  const { pixel_values } = await pipe.processor(rawImg);

  // Prefer dedicated `model.get_image_features({ pixel_values })` when available so no dummy
  // text inputs are needed; otherwise ALWAYS pass pre-tokenized `input_ids` / `attention_mask`
  // alongside `pixel_values` into `pipe.model(...)` so CLIP never throws missing text input errors.
  let flat: Float32Array = new Float32Array(0);
  if (typeof pipe.model.get_image_features === 'function') {
    try {
      const featuresOut = await pipe.model.get_image_features({ pixel_values });
      flat = extractFlatVector(featuresOut);
    } catch {
      flat = new Float32Array(0);
    }
  }

  if (flat.length === 0) {
    let textInputs = clipDummyTextInputs;
    if (!textInputs && pipe.tokenizer) {
      const isSiglip = pipe.model.config?.model_type === 'siglip';
      textInputs = pipe.tokenizer(['.'], {
        padding: isSiglip ? 'max_length' : true,
        truncation: true,
      });
      clipDummyTextInputs = textInputs;
    }
    if (!textInputs) {
      return null;
    }
    const out = await pipe.model({
      ...textInputs,
      pixel_values,
    });
    flat = extractFlatVector(out.image_embeds ?? out);
  }

  if (flat.length === 0) return null;
  const native = l2Normalize(new Float32Array(flat));
  logRealClipEmbeddingOnce(native.length);
  const adapted768 = new Float32Array(adaptToFixedDim(native, WORKER_EYES_TARGET_DIM, true));
  return { native, adapted768 };
}

/**
 * Loads CLIP Visual Eyes using ONE single `zero-shot-image-classification` pipeline
 * strictly at the user-selected quantization (`dtype`), caching normalized text-prompt
 * embeddings once so subsequent glances only encode the image tower in ~20-40ms.
 */
async function ensureEyesLoaded(
  variant: EyesModelVariant = 'clip_b16',
  backendPref: ComputeBackendPref = 'auto',
  requestedDtype?: QuantizationDtype,
  replaceOlderQuantization = true,
  forceWasm = false,
): Promise<{ device: OnnxDevice; dtype: QuantizationDtype; loadTimeMs: number; fromCache: boolean }> {
  const hw = cachedHardwareReport ?? (await probeHardware(true));
  const modelId = EYES_MODEL_IDS[variant];
  const dtype: QuantizationDtype =
    requestedDtype ??
    getDefaultQuantizationForModel('eyes', modelId, hw.webgpu.available, hw.webgpu.shaderF16);

  if (
    !forceWasm &&
    clipZeroShotPipe &&
    loadedEyesVariant === variant &&
    eyesBackendUsed === backendPref &&
    eyesDtype === dtype
  ) {
    return { device: eyesDevice, dtype: eyesDtype, loadTimeMs: 0, fromCache: true };
  }

  await disposeEyes();

  const quarantineKey = `eyes:${modelId}:${dtype}`;
  const useForceWasm = forceWasm || forcedWasmModels.has(quarantineKey);
  const plan = planBackendsForSingleQuantization({
    kind: 'eyes',
    modelId,
    dtype,
    computeBackend: backendPref,
    webgpuAvailable: hw.webgpu.available,
    shaderF16: hw.webgpu.shaderF16,
    webnnNpuAvailable: hw.webnn.supported && hw.webnn.npu.available,
    webnnGpuAvailable: hw.webnn.supported && hw.webnn.gpu.available,
    forceWasm: useForceWasm,
  });
  for (const r of plan.skippedReasons) postLog('info', 'EYES', r);

  if (plan.chain.length === 0) {
    const msg = plan.blockedReason ?? `No compatible backend for Eyes (${dtype}).`;
    postLog('warn', 'EYES', msg);
    throw new SuggestedSwitchError(msg, plan.suggestedSwitchDtype);
  }

  const fromCache = await isCachedOnDiskForDtype('zero-shot-image-classification', modelId, dtype);
  const ctrl = new AbortController();
  abortControllers.eyes = ctrl;
  activeModelIds.eyes = modelId;
  const dummyImg = new RawImage(new Uint8ClampedArray(16).fill(240), 2, 2, 4);

  let lastErr: unknown = null;
  try {
    for (const device of plan.chain) {
      if (ctrl.signal.aborted) {
        throw new DOMException('Download cancelled by user', 'AbortError');
      }

      const t0 = performance.now();
      const initialPhase = fromCache ? 'loading_cache' : 'downloading';
      let stage1And2Logged = false;
      const logInitStagesOnce = () => {
        if (stage1And2Logged) return;
        stage1And2Logged = true;
        postLog('info', 'EYES', formatWeightsReadyStage(fromCache));
        postLog('info', 'EYES', formatSessionInitStage(device, dtype));
      };
      const prog = createProgressCallback('eyes', initialPhase, () => {
        logInitStagesOnce();
      });

      postProgress({
        sense: 'eyes',
        phase: initialPhase,
        progress: fromCache ? 18 : 4,
        statusText: fromCache
          ? 'Loading from local cache...'
          : 'Downloading from Hugging Face...',
        force: true,
      });
      postLog(
        'info',
        'EYES',
        `${fromCache ? 'Loading from local cache' : 'Downloading'} ${modelId} on ${device} (dtype=${dtype})...`,
      );
      if (fromCache) {
        logInitStagesOnce();
      }

      let zsPartial: ClipZeroShotPipeline | null = null;
      try {
        const initSingleClipAndWarmup = async () => {
          const pipe = (await pipeline('zero-shot-image-classification', modelId, {
            device,
            dtype,
            progress_callback: prog.callback,
          } as Record<string, unknown>)) as unknown as ClipZeroShotPipeline;

          prog.enterCompiling();
          logInitStagesOnce();

          const tWarm0 = performance.now();
          let dummyPixels: unknown | null = null;
          let dummyText: Record<string, unknown> | null = null;
          if (pipe.processor && pipe.tokenizer && pipe.model) {
            const isSiglip = pipe.model.config?.model_type === 'siglip';
            const procOut = await pipe.processor(dummyImg);
            dummyPixels = procOut.pixel_values;
            dummyText = pipe.tokenizer(['.'], {
              padding: isSiglip ? 'max_length' : true,
              truncation: true,
            });
            await pipe.model({ ...dummyText, pixel_values: dummyPixels });
          } else {
            await pipe(dummyImg, ['dot']);
          }
          const warmupMs = Math.max(1, Math.round(performance.now() - tWarm0));
          postLog('info', 'EYES', formatWarmupCompleteStage(warmupMs));
          return { pipe, dummyPixels, dummyText };
        };

        const built = await raceWithUserAbort(
          ctrl,
          device === 'webgpu' ? enqueueGpuOp(initSingleClipAndWarmup) : initSingleClipAndWarmup(),
        );
        zsPartial = built.pipe;

        clipZeroShotPipe = built.pipe;
        clipDummyPixelValues = built.dummyPixels;
        clipDummyTextInputs = built.dummyText;
        loadedEyesVariant = variant;
        eyesDevice = device;
        eyesDtype = dtype;
        eyesBackendUsed = backendPref;
        loggedRealClipEmbedDim = false;
        clipTextCache.clear();
        const loadTimeMs = Math.max(1, Math.round(performance.now() - t0));
        postLog(
          'ok',
          'EYES',
          `Confirmed CLIP ${modelId} on ${device} (${dtype})${fromCache ? ' [local cache]' : ''} in ${loadTimeMs}ms`,
        );
        await maybeReplaceOlderQuantizations('EYES', modelId, dtype, replaceOlderQuantization);
        return { device, dtype, loadTimeMs, fromCache };
      } catch (err) {
        lastErr = err;
        await safeDispose(zsPartial);
        if (isAbortError(err)) {
          postLog('warn', 'EYES', 'Load cancelled by user.');
          throw err;
        }
        const msg = err instanceof Error ? err.message : String(err);
        if (device === 'webgpu' && isWebGpuRuntimeError(err)) {
          forcedWasmModels.add(quarantineKey);
          if (plan.canFallbackToWasmSameFile) {
            postLog(
              'warn',
              'EYES',
              `WebGPU failed on ${dtype} (${msg}) — retrying exact cached file on WASM CPU`,
            );
            continue;
          }
          const promptMsg = `WebGPU failed on ${dtype} (${msg}) — switch quantization to ${plan.suggestedSwitchDtype ?? 'q8'} for CPU?`;
          postLog('error', 'EYES', promptMsg);
          throw new SuggestedSwitchError(promptMsg, plan.suggestedSwitchDtype ?? 'q8');
        }
        postLog('warn', 'EYES', `${device} (${dtype}) failed: ${msg}`);
      }
    }

    const finalMsg = lastErr instanceof Error ? lastErr.message : 'Failed to load CLIP Visual Eyes';
    postLog('error', 'EYES', `Load failed: ${finalMsg}`);
    throw new SuggestedSwitchError(
      finalMsg,
      plan.canFallbackToWasmSameFile ? null : plan.suggestedSwitchDtype,
    );
  } finally {
    if (abortControllers.eyes === ctrl) abortControllers.eyes = null;
    if (activeModelIds.eyes === modelId) activeModelIds.eyes = null;
  }
}

async function runUnifiedTextVectors(
  texts: string[],
): Promise<Float32Array[]> {
  if (!unifiedModel || !unifiedProcessor || texts.length === 0) return [];
  const outVecs: Float32Array[] = [];
  // Batch cleanly (or process small groups) and validate zero NaN values on every vector
  const batchSize = 8;
  for (let i = 0; i < texts.length; i += batchSize) {
    const slice = texts.slice(i, i + batchSize);
    const inputs = await unifiedProcessor(slice);
    const out = await unifiedModel(inputs);
    const tensor = out.sentence_embedding ?? out.last_hidden_state;
    const rawData = tensor?.data;
    const dims = tensor?.dims;
    if (!rawData || rawData.length === 0) {
      throw new Error('EmbeddingGemma 2 returned empty sentence_embedding for text');
    }
    const dim =
      Array.isArray(dims) && dims.length >= 2
        ? dims[dims.length - 1]
        : Math.floor(rawData.length / slice.length);
    for (let r = 0; r < slice.length; r++) {
      const start = r * dim;
      const row = new Float32Array(dim);
      for (let k = 0; k < dim; k++) row[k] = Number(rawData[start + k]);
      const norm = l2NormalizeStrict(row, UNIFIED_EMBED_DIM);
      if (!norm) {
        throw new Error('EmbeddingGemma 2 produced NaN/zero text embedding (FP16 overflow guard)');
      }
      outVecs.push(norm);
    }
  }
  return outVecs;
}

async function runUnifiedImageVector(rawImg: RawImage): Promise<Float32Array> {
  if (!unifiedModel || !unifiedProcessor) {
    throw new Error('EmbeddingGemma 2 is not loaded');
  }
  // CRITICAL: NEVER pass text prefixes for images! Passing `null` lets EmbeddingGemma2Processor
  // auto-insert the exact `<|image|>` soft-token placeholder for the vision encoder.
  const inputs = await unifiedProcessor(null, [rawImg]);
  const out = await unifiedModel(inputs);
  const tensor = out.sentence_embedding ?? out.last_hidden_state;
  const flat = extractFlatVector(tensor);
  const norm = l2NormalizeStrict(flat, UNIFIED_EMBED_DIM);
  if (!norm) {
    throw new Error('EmbeddingGemma 2 produced NaN/zero vision embedding (FP16 overflow guard)');
  }
  if (!loggedUnifiedActive) {
    loggedUnifiedActive = true;
    postLog('ok', 'UNIFIED', `Real EmbeddingGemma 2 shared 768d vision+text active (${unifiedDevice}/${unifiedDtype})`);
  }
  return norm;
}

async function ensureUnifiedLabelVectors(
  labels: string[],
): Promise<Array<{ label: string; vector: Float32Array }>> {
  const missingLabels: string[] = [];
  const missingPrompts: string[] = [];
  for (const label of labels) {
    const key = label.trim().toLowerCase();
    if (!key) continue;
    if (!unifiedLabelCache.has(key) && !missingLabels.includes(key)) {
      missingLabels.push(key);
      missingPrompts.push(formatUnifiedClassificationText(label));
    }
  }
  if (missingPrompts.length > 0) {
    const encoded = await runUnifiedTextVectors(missingPrompts);
    for (let i = 0; i < missingLabels.length; i++) {
      if (encoded[i]) {
        unifiedLabelCache.set(missingLabels[i], encoded[i]);
      }
    }
  }
  const results: Array<{ label: string; vector: Float32Array }> = [];
  for (const label of labels) {
    const key = label.trim().toLowerCase();
    const vec = unifiedLabelCache.get(key);
    if (vec) results.push({ label, vector: vec });
  }
  return results;
}

async function ensureUnifiedLoaded(
  backendPref: ComputeBackendPref,
  requestedDtype?: QuantizationDtype,
  replaceOlderQuantization = true,
  forceWasmOverride = false,
  unifiedBackendPref: UnifiedBackendPref = DEFAULT_UNIFIED_BACKEND,
): Promise<{ device: OnnxDevice; dtype: QuantizationDtype; loadTimeMs: number; fromCache: boolean }> {
  const modelId = UNIFIED_EMBEDDING_MODEL_ID;
  const dtype: QuantizationDtype = coerceUnifiedDtype(requestedDtype);

  if (
    unifiedModel &&
    unifiedProcessor &&
    unifiedDtype === dtype &&
    unifiedBackendUsed === backendPref &&
    unifiedBackendPrefUsed === unifiedBackendPref &&
    (!forceWasmOverride || unifiedDevice === 'wasm')
  ) {
    return { device: unifiedDevice, dtype: unifiedDtype, loadTimeMs: 0, fromCache: true };
  }

  // RAM Guard: ALWAYS dispose standalone BGE + CLIP BEFORE loading Unified EmbeddingGemma 2
  // so Android WebView never holds both stacks in RAM simultaneously!
  if (earsPipe || clipZeroShotPipe) {
    postLog('info', 'UNIFIED', 'RAM Guard: disposing standalone BGE + CLIP before loading EmbeddingGemma 2.');
    await Promise.all([disposeEars(), disposeEyes()]);
  }

  await disposeUnified();
  const hw = await probeHardware();
  const cacheReport = await inspectTransformersCache();
  const fromCache = isModelDtypeCached(cacheReport, modelId, dtype);
  const quarantineKey = `unified:${modelId}:${dtype}`;

  const plan = planBackendsForSingleQuantization({
    kind: 'unified',
    modelId,
    dtype,
    computeBackend: backendPref,
    webgpuAvailable: hw.webgpu.available,
    shaderF16: hw.webgpu.shaderF16,
    webnnNpuAvailable: hw.webnn.npu.available,
    webnnGpuAvailable: hw.webnn.gpu.available,
    forceWasm: forceWasmOverride || forcedWasmModels.has(quarantineKey),
    unifiedBackend: unifiedBackendPref,
  });

  if (plan.blockedReason || plan.chain.length === 0) {
    const reason = plan.blockedReason ?? `No compatible backend for EmbeddingGemma 2 (${dtype}).`;
    postLog('error', 'UNIFIED', reason);
    throw new SuggestedSwitchError(reason, plan.suggestedSwitchDtype);
  }

  const ctrl = new AbortController();
  abortControllers.unified = ctrl;
  activeModelIds.unified = modelId;
  const t0 = performance.now();
  let lastErr: unknown = null;

  try {
    const dummyImg = new RawImage(new Uint8ClampedArray(32 * 32 * 4).fill(240), 32, 32, 4);

    for (const device of plan.chain) {
      if (ctrl.signal.aborted) throw new DOMException('Load cancelled by user', 'AbortError');
      if (device === 'wasm') {
        configureLocalOrtWasm(
          env as unknown as Parameters<typeof configureLocalOrtWasm>[0],
          typeof self !== 'undefined' ? self.location?.origin : undefined,
        );
      }
      const initialPhase = fromCache ? 'loading_cache' : 'downloading';
      let loggedInitStage = false;
      const logInitStagesOnce = () => {
        if (loggedInitStage) return;
        loggedInitStage = true;
        postLog('info', 'UNIFIED', formatWeightsReadyStage(fromCache));
        postLog('info', 'UNIFIED', formatSessionInitStage(device, dtype));
      };
      const prog = createProgressCallback('unified', initialPhase, () => {
        logInitStagesOnce();
      });
      postProgress({
        sense: 'unified',
        phase: initialPhase,
        progress: fromCache ? 18 : 4,
        statusText: fromCache
          ? 'Loading EmbeddingGemma 2 from local cache...'
          : 'Downloading EmbeddingGemma 2...',
        force: true,
      });
      postLog(
        'info',
        'UNIFIED',
        `Loading EmbeddingGemma 2 (Text+Vision ONLY, audio_config=null) on ${device} (${dtype}${device === 'wasm' ? ', /ort/ 1-thread' : ''})${fromCache ? ' [local cache]' : ''}...`,
      );
      if (fromCache) {
        logInitStagesOnce();
      }

      let modelPartial: UnifiedEmbeddingModel | null = null;
      try {
        const initUnifiedAndWarmup = async () => {
          // Selective Modality Loading: strip 300M audio encoder completely (`audio_config = null`)
          const config = await AutoConfig.from_pretrained(modelId);
          (config as unknown as Record<string, unknown>).audio_config = null;

          const processor = (await AutoProcessor.from_pretrained(modelId, {
            progress_callback: prog.callback,
          } as Record<string, unknown>)) as unknown as UnifiedEmbeddingProcessor;

          const model = (await AutoModel.from_pretrained(modelId, {
            config,
            device,
            dtype,
            progress_callback: prog.callback,
          } as Record<string, unknown>)) as unknown as UnifiedEmbeddingModel;

          prog.enterCompiling();
          logInitStagesOnce();

          const tWarm0 = performance.now();
          // Warmup BOTH text & vision towers and assert zero NaN values in 768d output
          const textInputs = await processor([formatUnifiedTextForPurpose('paper island', 'query')]);
          const textOut = await model(textInputs);
          const textVec = l2NormalizeStrict(
            extractFlatVector(textOut.sentence_embedding ?? textOut.last_hidden_state),
            UNIFIED_EMBED_DIM,
          );
          if (!textVec) {
            throw new Error('EmbeddingGemma 2 text warmup produced NaN/empty embedding');
          }

          const imgInputs = await processor(null, [dummyImg]);
          const imgOut = await model(imgInputs);
          const imgVec = l2NormalizeStrict(
            extractFlatVector(imgOut.sentence_embedding ?? imgOut.last_hidden_state),
            UNIFIED_EMBED_DIM,
          );
          if (!imgVec) {
            throw new Error('EmbeddingGemma 2 vision warmup produced NaN/empty embedding');
          }

          const warmupMs = Math.max(1, Math.round(performance.now() - tWarm0));
          postLog('info', 'UNIFIED', formatWarmupCompleteStage(warmupMs));
          return { model, processor };
        };

        const built = await raceWithUserAbort(
          ctrl,
          device === 'webgpu' ? enqueueGpuOp(initUnifiedAndWarmup) : initUnifiedAndWarmup(),
        );
        modelPartial = built.model;

        unifiedModel = built.model;
        unifiedProcessor = built.processor;
        unifiedDevice = device;
        unifiedDtype = dtype;
        unifiedBackendUsed = backendPref;
        unifiedBackendPrefUsed = unifiedBackendPref;
        loggedUnifiedActive = false;
        unifiedLabelCache.clear();
        const loadTimeMs = Math.max(1, Math.round(performance.now() - t0));
        postLog(
          'ok',
          'UNIFIED',
          `Confirmed EmbeddingGemma 2 (Text+Vision 768d, audio skipped) on ${device} (${dtype})${fromCache ? ' [local cache]' : ''} in ${loadTimeMs}ms`,
        );
        await maybeReplaceOlderQuantizations('UNIFIED', modelId, dtype, replaceOlderQuantization);
        return { device, dtype, loadTimeMs, fromCache };
      } catch (err) {
        lastErr = err;
        await safeDispose(modelPartial);
        if (isAbortError(err)) {
          postLog('warn', 'UNIFIED', 'Load cancelled by user.');
          throw err;
        }
        const msg = err instanceof Error ? err.message : String(err);
        if (device === 'webgpu' && (isWebGpuRuntimeError(err) || /nan/i.test(msg))) {
          forcedWasmModels.add(quarantineKey);
          postLog(
            'warn',
            'UNIFIED',
            `WebGPU failed on EmbeddingGemma 2 ${dtype} (${msg}) — retrying on bundled /ort/ WASM`,
          );
          continue;
        }
        postLog('warn', 'UNIFIED', `${device} (${dtype}) failed: ${msg}`);
      }
    }

    const finalMsg = lastErr instanceof Error ? lastErr.message : 'Failed to load EmbeddingGemma 2';
    postLog('error', 'UNIFIED', `Load failed: ${finalMsg}`);
    throw new SuggestedSwitchError(finalMsg, null);
  } finally {
    if (abortControllers.unified === ctrl) abortControllers.unified = null;
    if (activeModelIds.unified === modelId) activeModelIds.unified = null;
  }
}

async function clearTransformersCache(): Promise<void> {
  await Promise.all([disposeEars(), disposeEyes(), disposeUnified()]);
  if (typeof caches !== 'undefined') {
    try {
      const names = await caches.keys();
      await Promise.all(
        names
          .filter((n) => n.toLowerCase().includes('transformers'))
          .map((n) => caches.delete(n)),
      );
      postLog('info', 'CACHE', 'Cleared all cached ONNX models from transformers-cache.');
    } catch {
      // ignore Cache API restrictions
    }
  }
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
    // Immediate out-of-band cancellation (never queued!)
    if (req.type === 'cancel_load') {
      const targetSense = req.sense;
      if (targetSense && abortControllers[targetSense]) {
        abortControllers[targetSense]?.abort();
        postLog(
          'warn',
          targetSense === 'ears'
            ? 'EARS'
            : targetSense === 'eyes'
              ? 'EYES'
              : targetSense === 'unified'
                ? 'UNIFIED'
                : 'LLM',
          'Cancelled in-flight load.',
        );
      } else {
        (['ears', 'eyes', 'llm', 'unified'] as const).forEach((s) => abortControllers[s]?.abort());
      }
      self.postMessage({ id: req.id, ok: true });
      return;
    }

    if (req.type === 'probe_hardware') {
      const report = await probeHardware(true);
      self.postMessage({
        id: req.id,
        ok: true,
        hardware: report,
        webgpuAvailable: report.webgpu.available,
        adapterName: report.webgpu.adapterName,
      });
      return;
    }

    if (req.type === 'inspect_cache') {
      const cacheReport = await inspectTransformersCache();
      self.postMessage({ id: req.id, ok: true, cacheReport });
      return;
    }

    if (req.type === 'probe_available_dtypes') {
      const modelId = req.modelId ?? '';
      const kind: ModelSenseKind = req.kind ?? 'ears';
      let probed: string[] | undefined;
      try {
        if (modelId && typeof ModelRegistry?.get_available_dtypes === 'function') {
          const list = await ModelRegistry.get_available_dtypes(modelId);
          if (Array.isArray(list) && list.length > 0) {
            probed = list.map((d) => String(d));
          }
        }
      } catch {
        // Offline or hub unreachable: fall back gracefully to curated list
      }
      const dtypes = getValidQuantizationsForModel(kind, modelId, probed);
      self.postMessage({ id: req.id, ok: true, modelId, dtypes });
      return;
    }

    if (req.type === 'load_ears') {
      if (unifiedModel) {
        postLog('info', 'EARS', 'RAM Guard: disposing Unified EmbeddingGemma 2 before loading classic BGE.');
        await disposeUnified();
      }
      const variant = req.earsVariant ?? 'bge_base';
      const loaded = await ensureEarsLoaded(
        variant,
        req.computeBackend ?? 'auto',
        req.dtype,
        req.replaceOlderQuantization ?? true,
      );
      self.postMessage({
        id: req.id,
        ok: true,
        device: loaded.device,
        dtype: loaded.dtype,
        loadTimeMs: loaded.loadTimeMs,
        latencyMs: loaded.loadTimeMs,
        fromCache: loaded.fromCache,
        earsVariant: variant,
      });
      return;
    }

    if (req.type === 'load_eyes') {
      if (unifiedModel) {
        postLog('info', 'EYES', 'RAM Guard: disposing Unified EmbeddingGemma 2 before loading classic CLIP.');
        await disposeUnified();
      }
      const variant = req.eyesVariant ?? 'clip_b16';
      const loaded = await ensureEyesLoaded(
        variant,
        req.computeBackend ?? 'auto',
        req.dtype,
        req.replaceOlderQuantization ?? true,
      );
      self.postMessage({
        id: req.id,
        ok: true,
        device: loaded.device,
        dtype: loaded.dtype,
        loadTimeMs: loaded.loadTimeMs,
        latencyMs: loaded.loadTimeMs,
        fromCache: loaded.fromCache,
        eyesVariant: variant,
      });
      return;
    }

    if (req.type === 'load_unified') {
      const loaded = await ensureUnifiedLoaded(
        req.computeBackend ?? 'auto',
        req.dtype,
        req.replaceOlderQuantization ?? true,
        false,
        req.unifiedBackend ?? unifiedBackendPrefUsed,
      );
      self.postMessage({
        id: req.id,
        ok: true,
        device: loaded.device,
        dtype: loaded.dtype,
        loadTimeMs: loaded.loadTimeMs,
        latencyMs: loaded.loadTimeMs,
        fromCache: loaded.fromCache,
        modelId: UNIFIED_EMBEDDING_MODEL_ID,
      });
      return;
    }

    if (req.type === 'embed_text') {
      const t0 = performance.now();
      if (req.useUnified || (unifiedModel && !earsPipe)) {
        const pref = req.computeBackend ?? unifiedBackendUsed;
        const unifiedPref = req.unifiedBackend ?? unifiedBackendPrefUsed;
        const targetDtype = coerceUnifiedDtype(req.dtype ?? unifiedDtype);
        let loaded = await ensureUnifiedLoaded(pref, targetDtype, false, false, unifiedPref);
        const formatted = formatUnifiedTextForPurpose(
          req.text ?? '',
          req.textPurpose ?? 'query',
          req.textTitle,
        );
        const runUnified = async () => (await runUnifiedTextVectors([formatted]))[0];
        let vec768: Float32Array;
        try {
          vec768 = await (loaded.device === 'webgpu' ? enqueueGpuOp(runUnified) : runUnified());
        } catch (err) {
          if (loaded.device === 'webgpu' && (isWebGpuRuntimeError(err) || /nan/i.test(String(err)))) {
            forcedWasmModels.add(`unified:${UNIFIED_EMBEDDING_MODEL_ID}:${loaded.dtype}`);
            loaded = await ensureUnifiedLoaded(pref, loaded.dtype, false, true, unifiedPref);
            vec768 = await runUnified();
          } else {
            throw err;
          }
        }
        // Preserve exact L2-normalized 768d vector in dims [0..767] of 1024d buffer (zero-padded tail)
        const fixed = new Float32Array(WORKER_EARS_TARGET_DIM);
        fixed.set(vec768.subarray(0, Math.min(vec768.length, WORKER_EARS_TARGET_DIM)));
        const ms = Math.max(1, Math.round(performance.now() - t0));
        self.postMessage(
          {
            id: req.id,
            ok: true,
            device: loaded.device,
            dtype: loaded.dtype,
            latencyMs: ms,
            vector: fixed,
            nativeDim: UNIFIED_EMBED_DIM,
            encoderId: UNIFIED_EMBEDDING_MODEL_ID,
          },
          [fixed.buffer],
        );
        return;
      }

      const variant = req.earsVariant ?? loadedEarsVariant ?? 'bge_base';
      const pref = req.computeBackend ?? earsBackendUsed;
      const targetDtype = req.dtype ?? earsDtype;
      let loaded = await ensureEarsLoaded(variant, pref, targetDtype, false);

      const runEmbed = async () =>
        earsPipe!(req.text ?? '', {
          pooling: variant === 'minilm' ? 'mean' : 'cls',
          normalize: true,
        });

      let out: unknown;
      try {
        out = await (loaded.device === 'webgpu' ? enqueueGpuOp(runEmbed) : runEmbed());
      } catch (err) {
        if (
          loaded.device === 'webgpu' &&
          isWebGpuRuntimeError(err) &&
          QUANTIZATION_META[loaded.dtype]?.runsOnWasm
        ) {
          const msg = err instanceof Error ? err.message : String(err);
          postLog(
            'warn',
            'EARS',
            `WebGPU inference crash (${msg}) — retrying exact ${loaded.dtype} file on WASM`,
          );
          forcedWasmModels.add(`ears:${EARS_MODEL_IDS[variant]}:${loaded.dtype}`);
          loaded = await ensureEarsLoaded(variant, pref, loaded.dtype, false, true);
          out = await runEmbed();
        } else {
          throw err;
        }
      }

      const vec = extractFlatVector(out);
      const fixed = new Float32Array(adaptToFixedDim(vec, WORKER_EARS_TARGET_DIM, true));
      const ms = Math.max(1, Math.round(performance.now() - t0));
      self.postMessage(
        {
          id: req.id,
          ok: true,
          device: loaded.device,
          dtype: loaded.dtype,
          latencyMs: ms,
          vector: fixed,
          nativeDim: vec.length,
        },
        [fixed.buffer],
      );
      return;
    }

    if (req.type === 'embed_image') {
      const t0 = performance.now();
      const w = req.width ?? 224;
      const h = req.height ?? 224;
      const rgba = req.rgba ?? new Uint8ClampedArray(w * h * 4);
      const rawImg = new RawImage(rgba, w, h, 4);

      if (req.useUnified || (unifiedModel && !clipZeroShotPipe)) {
        const pref = req.computeBackend ?? unifiedBackendUsed;
        const unifiedPref = req.unifiedBackend ?? unifiedBackendPrefUsed;
        const targetDtype = coerceUnifiedDtype(req.dtype ?? unifiedDtype);
        let loaded = await ensureUnifiedLoaded(pref, targetDtype, false, false, unifiedPref);
        const runImg = async () => runUnifiedImageVector(rawImg);
        let vec768: Float32Array;
        try {
          vec768 = await (loaded.device === 'webgpu' ? enqueueGpuOp(runImg) : runImg());
        } catch (err) {
          if (loaded.device === 'webgpu' && (isWebGpuRuntimeError(err) || /nan/i.test(String(err)))) {
            forcedWasmModels.add(`unified:${UNIFIED_EMBEDDING_MODEL_ID}:${loaded.dtype}`);
            loaded = await ensureUnifiedLoaded(pref, loaded.dtype, false, true, unifiedPref);
            vec768 = await runImg();
          } else {
            throw err;
          }
        }
        const fixed = new Float32Array(vec768);
        const ms = Math.max(1, Math.round(performance.now() - t0));
        self.postMessage(
          {
            id: req.id,
            ok: true,
            device: loaded.device,
            dtype: loaded.dtype,
            latencyMs: ms,
            vector: fixed,
            nativeDim: UNIFIED_EMBED_DIM,
            encoderId: UNIFIED_EMBEDDING_MODEL_ID,
          },
          [fixed.buffer],
        );
        return;
      }

      const variant = req.eyesVariant ?? loadedEyesVariant ?? 'clip_b16';
      const pref = req.computeBackend ?? eyesBackendUsed;
      const targetDtype = req.dtype ?? eyesDtype;
      let loaded = await ensureEyesLoaded(variant, pref, targetDtype, false);

      const runEmbedImg = async (): Promise<{ fixed: Float32Array; nativeDim: number }> => {
        if (clipZeroShotPipe) {
          const imgEmbed = await runClipImageTower(clipZeroShotPipe, rawImg);
          if (imgEmbed) {
            return {
              nativeDim: imgEmbed.native.length || 512,
              fixed: imgEmbed.adapted768,
            };
          }
          const probeLabels = ['heart', 'star', 'flower', 'sun', 'house', 'cat', 'tree', 'cloud'];
          const res = await clipZeroShotPipe(rawImg, probeLabels);
          const rawVec = new Float32Array(WORKER_EYES_TARGET_DIM);
          if (Array.isArray(res)) {
            res.forEach((r, idx) => {
              rawVec[idx % WORKER_EYES_TARGET_DIM] = Number(r.score) || 0;
            });
          }
          return { nativeDim: 512, fixed: new Float32Array(l2Normalize(rawVec)) };
        }
        return { nativeDim: 512, fixed: new Float32Array(WORKER_EYES_TARGET_DIM) };
      };

      let result: { fixed: Float32Array; nativeDim: number };
      try {
        result = await (loaded.device === 'webgpu' ? enqueueGpuOp(runEmbedImg) : runEmbedImg());
      } catch (err) {
        if (
          loaded.device === 'webgpu' &&
          isWebGpuRuntimeError(err) &&
          QUANTIZATION_META[loaded.dtype]?.runsOnWasm
        ) {
          const msg = err instanceof Error ? err.message : String(err);
          postLog(
            'warn',
            'EYES',
            `WebGPU inference crash (${msg}) — retrying exact ${loaded.dtype} file on WASM`,
          );
          forcedWasmModels.add(`eyes:${EYES_MODEL_IDS[variant]}:${loaded.dtype}`);
          loaded = await ensureEyesLoaded(variant, pref, loaded.dtype, false, true);
          result = await runEmbedImg();
        } else {
          throw err;
        }
      }

      const ms = Math.max(1, Math.round(performance.now() - t0));
      self.postMessage(
        {
          id: req.id,
          ok: true,
          device: loaded.device,
          dtype: loaded.dtype,
          latencyMs: ms,
          vector: result.fixed,
          nativeDim: result.nativeDim,
        },
        [result.fixed.buffer],
      );
      return;
    }

    if (req.type === 'score_clip_sketch') {
      const t0 = performance.now();
      const w = req.width ?? 224;
      const h = req.height ?? 224;
      const rgba = req.rgba ?? new Uint8ClampedArray(w * h * 4);
      const labels = (req.labels ?? []).slice(0, 64);
      const mode = req.mode ?? 'sketch';
      const rawImg = new RawImage(rgba, w, h, 4);

      if (req.useUnified || (unifiedModel && !clipZeroShotPipe)) {
        const pref = req.computeBackend ?? unifiedBackendUsed;
        const unifiedPref = req.unifiedBackend ?? unifiedBackendPrefUsed;
        const targetDtype = coerceUnifiedDtype(req.dtype ?? unifiedDtype);
        let loaded = await ensureUnifiedLoaded(pref, targetDtype, false, false, unifiedPref);

        const runUnifiedScore = async () => {
          const labelVecs = await ensureUnifiedLabelVectors(labels);
          const imgVec = await runUnifiedImageVector(rawImg);
          const ranked = scoreUnifiedImageAgainstLabels(imgVec, labelVecs, 14).map((r) => ({
            label: r.label,
            score: r.score,
          }));
          return { imageVec: new Float32Array(imgVec), scores: ranked };
        };

        let scored: { imageVec: Float32Array; scores: Array<{ label: string; score: number }> };
        try {
          scored = await (loaded.device === 'webgpu' ? enqueueGpuOp(runUnifiedScore) : runUnifiedScore());
        } catch (err) {
          if (loaded.device === 'webgpu' && (isWebGpuRuntimeError(err) || /nan/i.test(String(err)))) {
            forcedWasmModels.add(`unified:${UNIFIED_EMBEDDING_MODEL_ID}:${loaded.dtype}`);
            loaded = await ensureUnifiedLoaded(pref, loaded.dtype, false, true, unifiedPref);
            scored = await runUnifiedScore();
          } else {
            throw err;
          }
        }

        const ms = Math.max(1, Math.round(performance.now() - t0));
        if (mode === 'world_scene' && scored.scores.length > 0) {
          postLog(
            'info',
            'UNIFIED',
            `Unified 768d glance (${loaded.device}/${loaded.dtype}): top "${scored.scores[0].label}" (${Math.round(scored.scores[0].score * 100)}%) in ${ms}ms`,
          );
        }
        self.postMessage(
          {
            id: req.id,
            ok: true,
            device: loaded.device,
            dtype: loaded.dtype,
            latencyMs: ms,
            vector: scored.imageVec,
            scores: scored.scores,
            encoderId: UNIFIED_EMBEDDING_MODEL_ID,
          },
          [scored.imageVec.buffer],
        );
        return;
      }

      const variant = req.eyesVariant ?? loadedEyesVariant ?? 'clip_b16';
      const pref = req.computeBackend ?? eyesBackendUsed;
      const targetDtype = req.dtype ?? eyesDtype;
      let loaded = await ensureEyesLoaded(variant, pref, targetDtype, false);
      const promptPrefix =
        mode === 'world_scene'
          ? 'a paper sketchbook 3D scene with '
          : 'a minimalist black and white line drawing of a ';

      const runScore = async (): Promise<{
        imageVec: Float32Array;
        scores: Array<{ label: string; score: number }>;
      }> => {
        let imageVec = new Float32Array(WORKER_EYES_TARGET_DIM);
        const scores: Array<{ label: string; score: number }> = [];

        if (clipZeroShotPipe) {
          const prompts = labels.map((l) => `${promptPrefix}${l}`);
          // Fast path: cache normalized text-prompt embeddings once so every subsequent glance
          // only runs the image tower in ~20-40ms using the single loaded CLIP session!
          const textReady = await ensureClipTextEmbeddings(clipZeroShotPipe, prompts);
          const imgEmbed = await runClipImageTower(clipZeroShotPipe, rawImg);

          if (imgEmbed) {
            imageVec = new Float32Array(imgEmbed.adapted768);
          }

          if (textReady && imgEmbed) {
            const imgNative = imgEmbed.native;
            const logits: number[] = [];
            for (let i = 0; i < prompts.length; i++) {
              const tEntry = clipTextCache.get(prompts[i]);
              const tVec = tEntry?.native;
              let dot = 0;
              if (tVec) {
                const len = Math.min(imgNative.length, tVec.length);
                for (let k = 0; k < len; k++) dot += imgNative[k] * tVec[k];
              }
              logits.push(dot * 22.0);
            }
            let maxL = -Infinity;
            for (const l of logits) if (l > maxL) maxL = l;
            let expSum = 0;
            const exps = logits.map((l) => {
              const e = Math.exp(Math.max(-25, Math.min(25, l - maxL)));
              expSum += e;
              return e;
            });
            const inv = expSum > 1e-10 ? 1 / expSum : 1 / Math.max(1, labels.length);
            for (let i = 0; i < labels.length; i++) {
              scores.push({ label: labels[i], score: exps[i] * inv });
            }
            scores.sort((a, b) => b.score - a.score);
          } else if (
            clipZeroShotPipe.model &&
            clipZeroShotPipe.processor &&
            clipZeroShotPipe.tokenizer
          ) {
            // Single-session direct forward pass: returns BOTH real image_embeds AND logits_per_image
            // without loading a second CLIP session or downloading any extra model file.
            const isSiglip = clipZeroShotPipe.model.config?.model_type === 'siglip';
            const imageInputs = await clipZeroShotPipe.processor(rawImg);
            const textInputs = clipZeroShotPipe.tokenizer(prompts, {
              padding: isSiglip ? 'max_length' : true,
              truncation: true,
            });
            const out = await clipZeroShotPipe.model({
              ...imageInputs,
              ...textInputs,
            });
            const flatImg = extractFlatVector(out.image_embeds ?? out);
            if (flatImg.length > 0) {
              const native = l2Normalize(new Float32Array(flatImg));
              logRealClipEmbeddingOnce(native.length);
              imageVec = new Float32Array(adaptToFixedDim(native, WORKER_EYES_TARGET_DIM, true));
            }
            const rawLogits = extractFlatVector(out.logits_per_image);
            if (rawLogits.length >= labels.length) {
              let maxL = -Infinity;
              for (let i = 0; i < labels.length; i++) {
                if (rawLogits[i] > maxL) maxL = rawLogits[i];
              }
              let expSum = 0;
              const exps: number[] = [];
              for (let i = 0; i < labels.length; i++) {
                const e = Math.exp(Math.max(-25, Math.min(25, rawLogits[i] - maxL)));
                exps.push(e);
                expSum += e;
              }
              const inv = expSum > 1e-10 ? 1 / expSum : 1 / Math.max(1, labels.length);
              for (let i = 0; i < labels.length; i++) {
                scores.push({ label: labels[i], score: exps[i] * inv });
              }
              scores.sort((a, b) => b.score - a.score);
            }
          } else {
            const res = await clipZeroShotPipe(rawImg, prompts);
            if (Array.isArray(res)) {
              for (const item of res) {
                const cleanLabel = String(item.label ?? '')
                  .replace(/^a minimalist black and white line drawing of a\s+/i, '')
                  .replace(/^a paper sketchbook 3D scene with\s+/i, '')
                  .trim();
                scores.push({ label: cleanLabel, score: Number(item.score) || 0 });
              }
              scores.sort((a, b) => b.score - a.score);
            }
          }
        }
        return { imageVec, scores };
      };

      let scored: { imageVec: Float32Array; scores: Array<{ label: string; score: number }> };
      try {
        scored = await (loaded.device === 'webgpu' ? enqueueGpuOp(runScore) : runScore());
      } catch (err) {
        if (
          loaded.device === 'webgpu' &&
          isWebGpuRuntimeError(err) &&
          QUANTIZATION_META[loaded.dtype]?.runsOnWasm
        ) {
          const msg = err instanceof Error ? err.message : String(err);
          postLog(
            'warn',
            'EYES',
            `WebGPU score crash (${msg}) — retrying exact ${loaded.dtype} file on WASM`,
          );
          forcedWasmModels.add(`eyes:${EYES_MODEL_IDS[variant]}:${loaded.dtype}`);
          loaded = await ensureEyesLoaded(variant, pref, loaded.dtype, false, true);
          scored = await runScore();
        } else {
          throw err;
        }
      }

      const ms = Math.max(1, Math.round(performance.now() - t0));
      if (mode === 'world_scene' && scored.scores.length > 0) {
        postLog(
          'info',
          'EYES',
          `POV glance (${loaded.device}/${loaded.dtype}): top "${scored.scores[0].label}" (${Math.round(scored.scores[0].score * 100)}%) in ${ms}ms`,
        );
      }
      self.postMessage(
        {
          id: req.id,
          ok: true,
          device: loaded.device,
          dtype: loaded.dtype,
          latencyMs: ms,
          vector: scored.imageVec,
          scores: scored.scores,
        },
        [scored.imageVec.buffer],
      );
      return;
    }

    if (req.type === 'dispose_ears') {
      await disposeEars();
      postLog('info', 'EARS', 'Unloaded Semantic Ears from RAM/GPU (disk cache preserved).');
      self.postMessage({ id: req.id, ok: true });
      return;
    }

    if (req.type === 'dispose_eyes') {
      await disposeEyes();
      postLog('info', 'EYES', 'Unloaded Visual Eyes from RAM/GPU (disk cache preserved).');
      self.postMessage({ id: req.id, ok: true });
      return;
    }

    if (req.type === 'dispose_unified') {
      await disposeUnified();
      postLog('info', 'UNIFIED', 'Unloaded EmbeddingGemma 2 from RAM/GPU (disk cache preserved).');
      self.postMessage({ id: req.id, ok: true });
      return;
    }

    if (req.type === 'delete_model_cache') {
      const targetId = req.modelId ?? '';
      if (loadedEarsVariant && EARS_MODEL_IDS[loadedEarsVariant] === targetId) {
        await disposeEars();
      }
      if (loadedEyesVariant && EYES_MODEL_IDS[loadedEyesVariant] === targetId) {
        await disposeEyes();
      }
      if (unifiedModel && targetId === UNIFIED_EMBEDDING_MODEL_ID) {
        await disposeUnified();
      }
      const del = await deleteModelFromTransformersCache(targetId);
      const cacheReport = await inspectTransformersCache();
      postLog(
        'info',
        'CACHE',
        `Deleted "${targetId}" (${del.deletedCount} files, ${(del.freedBytes / (1024 * 1024)).toFixed(1)} MB freed).`,
      );
      self.postMessage({ id: req.id, ok: true, deleted: del, cacheReport });
      return;
    }

    if (req.type === 'delete_model_dtype') {
      const targetId = req.modelId ?? '';
      const targetDtype = req.dtype;
      if (!targetId || !targetDtype) {
        throw new Error('Missing modelId or dtype');
      }
      if (loadedEarsVariant && EARS_MODEL_IDS[loadedEarsVariant] === targetId && earsDtype === targetDtype) {
        await disposeEars();
      }
      if (loadedEyesVariant && EYES_MODEL_IDS[loadedEyesVariant] === targetId && eyesDtype === targetDtype) {
        await disposeEyes();
      }
      if (unifiedModel && targetId === UNIFIED_EMBEDDING_MODEL_ID && unifiedDtype === targetDtype) {
        await disposeUnified();
      }
      const del = await deleteSingleQuantizationFromCache(targetId, targetDtype);
      const cacheReport = await inspectTransformersCache();
      postLog(
        'info',
        'CACHE',
        `Deleted ${targetDtype} weights for "${targetId}" (${del.deletedCount} files, ${(del.freedBytes / (1024 * 1024)).toFixed(1)} MB freed).`,
      );
      self.postMessage({ id: req.id, ok: true, deleted: del, cacheReport });
      return;
    }

    if (req.type === 'clean_partial_cache') {
      const cleaned = await cleanPartialOrphanedCache();
      const cacheReport = await inspectTransformersCache();
      postLog(
        'info',
        'CACHE',
        cleaned.deletedCount > 0
          ? `Cleaned ${cleaned.deletedCount} partial/orphaned file(s).`
          : 'No partial or orphaned files found in transformers-cache.',
      );
      self.postMessage({ id: req.id, ok: true, cleaned, cacheReport });
      return;
    }

    if (req.type === 'clear_cache') {
      await clearTransformersCache();
      const cacheReport = await inspectTransformersCache();
      self.postMessage({ id: req.id, ok: true, cacheReport });
      return;
    }

    self.postMessage({ id: req.id, ok: false, error: 'Unknown worker request' });
  } catch (err) {
    self.postMessage({
      id: req.id,
      ok: false,
      aborted: isAbortError(err),
      suggestedSwitchDtype: getSuggestedSwitchFromError(err),
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
