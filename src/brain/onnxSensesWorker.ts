/// <reference lib="webworker" />

import {
  AutoProcessor,
  AutoTokenizer,
  CLIPTextModelWithProjection,
  CLIPVisionModelWithProjection,
  env,
  ModelRegistry,
  pipeline,
  RawImage,
} from '@huggingface/transformers';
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

// Enable full offline caching in Transformers.js v4 (model weights + WASM/MJS runtime binaries)
// NEVER pair `allowLocalModels = false` with `local_files_only: true` (throws invalid config error).
env.useBrowserCache = true;
env.useWasmCache = true;
env.allowLocalModels = false;
env.cacheKey = TRANSFORMERS_CACHE_NAME;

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

export const LOCAL_LLM_MODEL_CONFIGS = {
  smollm2: {
    modelId: 'HuggingFaceTB/SmolLM2-360M-Instruct',
    disableThinking: false,
  },
  qwen25: {
    modelId: 'onnx-community/Qwen2.5-0.5B-Instruct',
    disableThinking: false,
  },
  qwen3: {
    modelId: 'onnx-community/Qwen3-0.6B-ONNX',
    disableThinking: true,
  },
  gemma3: {
    modelId: 'onnx-community/gemma-3-1b-it-ONNX-GQA',
    disableThinking: false,
  },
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
export type LocalLlmModelId = 'none' | keyof typeof LOCAL_LLM_MODEL_CONFIGS;

const WORKER_EARS_TARGET_DIM = 1024;
const WORKER_EYES_TARGET_DIM = 768;
const COMPILE_WATCHDOG_MS = 25_000;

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
    | 'embed_text'
    | 'embed_image'
    | 'score_clip_sketch'
    | 'load_llm'
    | 'generate_llm'
    | 'dispose_ears'
    | 'dispose_eyes'
    | 'unload_llm'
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
  text?: string;
  rgba?: Uint8ClampedArray;
  width?: number;
  height?: number;
  labels?: string[];
  mode?: 'sketch' | 'world_scene';
  llmModel?: Exclude<LocalLlmModelId, 'none'>;
  systemPrompt?: string;
  userPrompt?: string;
  maxNewTokens?: number;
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

// CLIP Vision + Text dual encoders
let clipProcessor: Awaited<ReturnType<typeof AutoProcessor.from_pretrained>> | null = null;
let clipVisionModel: Awaited<ReturnType<typeof CLIPVisionModelWithProjection.from_pretrained>> | null = null;
let clipTokenizer: Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>> | null = null;
let clipTextModel: Awaited<ReturnType<typeof CLIPTextModelWithProjection.from_pretrained>> | null = null;
let clipZeroShotPipe: GenericPipeline | null = null;
let loadedEyesVariant: EyesModelVariant | null = null;
let clipMode: 'dual' | 'zero_shot' = 'dual';
let eyesDevice: OnnxDevice = 'wasm';
let eyesDtype: QuantizationDtype = 'q8';
let eyesBackendUsed: ComputeBackendPref = 'auto';
const clipTextCache = new Map<string, Float32Array>();

// Optional frozen local small LLM
let llmPipe: GenericPipeline | null = null;
let loadedLlmModel: Exclude<LocalLlmModelId, 'none'> | null = null;
let llmDevice: OnnxDevice = 'wasm';
let llmDtype: QuantizationDtype = 'q4';
let llmBackendUsed: ComputeBackendPref = 'auto';

// Per-role URL-matched AbortController plumbing so Ears, Eyes & Voice download AND cancel independently!
const activeModelIds: Record<ModelSenseKind, string | null> = {
  ears: null,
  eyes: null,
  llm: null,
};
const abortControllers: Record<ModelSenseKind, AbortController | null> = {
  ears: null,
  eyes: null,
  llm: null,
};

function matchSenseForUrl(url: string): ModelSenseKind | null {
  for (const role of ['ears', 'eyes', 'llm'] as const) {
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
  if (!ctrl) {
    return nativeFetch(input, init);
  }
  if (ctrl.signal.aborted) {
    return Promise.reject(new DOMException('Download cancelled by user', 'AbortError'));
  }
  const mergedInit: RequestInit = { ...init };
  if (mergedInit.signal && typeof AbortSignal !== 'undefined' && 'any' in AbortSignal) {
    mergedInit.signal = (
      AbortSignal as unknown as { any: (signals: AbortSignal[]) => AbortSignal }
    ).any([mergedInit.signal, ctrl.signal]);
  } else {
    mergedInit.signal = ctrl.signal;
  }
  return nativeFetch(input, mergedInit);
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
  category: 'HW' | 'EARS' | 'EYES' | 'LLM' | 'CACHE',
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
  const oldVis = clipVisionModel;
  const oldTxt = clipTextModel;
  const oldZs = clipZeroShotPipe;
  clipProcessor = null;
  clipVisionModel = null;
  clipTokenizer = null;
  clipTextModel = null;
  clipZeroShotPipe = null;
  loadedEyesVariant = null;
  clipTextCache.clear();
  await Promise.all([safeDispose(oldVis), safeDispose(oldTxt), safeDispose(oldZs)]);
}

async function disposeLlm(): Promise<void> {
  const old = llmPipe;
  llmPipe = null;
  loadedLlmModel = null;
  await safeDispose(old);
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

function postProgress(params: {
  sense: ModelSenseKind;
  phase: 'loading_cache' | 'downloading' | 'compiling';
  progress: number;
  loadedBytes?: number;
  totalBytes?: number;
  file?: string;
  statusText?: string;
}) {
  self.postMessage({
    type: 'progress',
    sense: params.sense,
    phase: params.phase,
    progress: Math.max(0, Math.min(100, Math.round(params.progress))),
    loadedBytes: params.loadedBytes ?? 0,
    totalBytes: params.totalBytes ?? 0,
    file: params.file ?? '',
    statusText: params.statusText ?? '',
  });
}

/**
 * Compile Watchdog (25 seconds): starts counting ONLY once `arm()` is triggered
 * (when file downloads hit 100% / enter ONNX session compilation, or immediately when
 * loading from local disk cache). Slow network downloads never trip this timer!
 */
interface CompileWatchdog {
  arm: () => void;
  disarm: () => void;
  race: <T>(promise: Promise<T>) => Promise<T>;
}

function createCompileWatchdog(
  ctrl: AbortController,
  label: string,
  timeoutMs = COMPILE_WATCHDOG_MS,
): CompileWatchdog {
  let timer: ReturnType<typeof setTimeout> | null = null;
  let armed = false;
  let settled = false;
  let rejectFn: ((err: Error) => void) | null = null;

  const onAbort = () => {
    if (settled) return;
    settled = true;
    if (timer) clearTimeout(timer);
    rejectFn?.(new DOMException('Download cancelled by user', 'AbortError'));
  };
  ctrl.signal.addEventListener('abort', onAbort, { once: true });

  const arm = () => {
    if (armed || settled) return;
    armed = true;
    timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      rejectFn?.(
        new Error(
          `${label} compile timed out after ${Math.round(timeoutMs / 1000)}s (ONNX session init stalled).`,
        ),
      );
    }, timeoutMs);
  };

  const disarm = () => {
    settled = true;
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    ctrl.signal.removeEventListener('abort', onAbort);
  };

  const race = <T>(promise: Promise<T>): Promise<T> => {
    const guard = new Promise<never>((_, reject) => {
      rejectFn = reject;
      if (ctrl.signal.aborted) {
        onAbort();
      }
    });
    return Promise.race([promise, guard]);
  };

  return { arm, disarm, race };
}

function createProgressCallback(
  sense: ModelSenseKind,
  initialPhase: 'loading_cache' | 'downloading',
  onCompileStageEntered: () => void,
) {
  let phase: 'loading_cache' | 'downloading' | 'compiling' = initialPhase;
  let enteredCompile = false;
  const fileProgress = new Map<string, number>();
  const fileLoaded = new Map<string, number>();
  const fileTotal = new Map<string, number>();

  const enterCompiling = (fileLabel = '') => {
    if (!enteredCompile) {
      enteredCompile = true;
      phase = 'compiling';
      onCompileStageEntered();
    }
    let sumLoaded = 0;
    let sumTotal = 0;
    fileLoaded.forEach((v) => {
      sumLoaded += v;
    });
    fileTotal.forEach((v) => {
      sumTotal += v;
    });
    postProgress({
      sense,
      phase: 'compiling',
      progress: 100,
      loadedBytes: sumLoaded,
      totalBytes: sumTotal,
      file: fileLabel,
      statusText: 'Compiling / Initializing...',
    });
  };

  const cb = (evt: Record<string, unknown>) => {
    const status = typeof evt.status === 'string' ? evt.status : '';
    const file = typeof evt.file === 'string' ? evt.file : '';
    const isOnnxFile = /\.onnx(?:_data)?$/i.test(file);

    // Handle Transformers.js v4 `progress_total` or per-file `progress` events
    if (status === 'progress_total') {
      const loaded = typeof evt.loaded === 'number' && Number.isFinite(evt.loaded) ? evt.loaded : 0;
      const total = typeof evt.total === 'number' && Number.isFinite(evt.total) ? evt.total : 0;
      const rawPct =
        typeof evt.progress === 'number' && Number.isFinite(evt.progress)
          ? evt.progress
          : total > 0
            ? (loaded / total) * 100
            : 0;
      if (rawPct >= 99.9) {
        enterCompiling(file);
        return;
      }
      postProgress({
        sense,
        phase: initialPhase === 'loading_cache' ? 'loading_cache' : 'downloading',
        progress: Math.min(99, rawPct),
        loadedBytes: loaded,
        totalBytes: total,
        file,
        statusText:
          initialPhase === 'loading_cache' ? 'Loading from local cache...' : 'Downloading...',
      });
      return;
    }

    const loaded = typeof evt.loaded === 'number' && Number.isFinite(evt.loaded) ? evt.loaded : null;
    const total =
      typeof evt.total === 'number' && Number.isFinite(evt.total) && evt.total > 0 ? evt.total : null;

    if (file) {
      if (loaded !== null) fileLoaded.set(file, loaded);
      if (total !== null) fileTotal.set(file, total);
    }

    const rawProg =
      typeof evt.progress === 'number' && Number.isFinite(evt.progress)
        ? evt.progress
        : loaded !== null && total !== null
          ? (loaded / total) * 100
          : null;

    if (file) {
      if (rawProg !== null) {
        fileProgress.set(file, Math.max(0, Math.min(100, rawProg)));
      } else if (status === 'done' || status === 'ready') {
        fileProgress.set(file, 100);
        if (fileTotal.has(file)) {
          fileLoaded.set(file, fileTotal.get(file)!);
        }
      }
    }

    // As soon as an ONNX weight file finishes downloading (100% / done), transition to Compiling!
    if ((status === 'done' || (rawProg !== null && rawProg >= 100)) && isOnnxFile) {
      enterCompiling(file);
      return;
    }
    if (status === 'ready') {
      enterCompiling(file);
      return;
    }

    if (enteredCompile) return;

    let sumLoaded = 0;
    let sumTotal = 0;
    fileLoaded.forEach((v) => {
      sumLoaded += v;
    });
    fileTotal.forEach((v) => {
      sumTotal += v;
    });

    let pct = 0;
    if (sumTotal > 0) {
      pct = (sumLoaded / sumTotal) * 100;
    } else if (fileProgress.size > 0) {
      let sum = 0;
      fileProgress.forEach((v) => {
        sum += v;
      });
      pct = sum / fileProgress.size;
    }

    // Keep download phase at 0..99% so 100% clearly belongs to Compiling / Initializing
    if (pct >= 99.9 && fileLoaded.size > 0 && Array.from(fileLoaded.keys()).some((f) => /\.onnx/i.test(f))) {
      enterCompiling(file);
      return;
    }

    postProgress({
      sense,
      phase,
      progress: Math.min(99, pct),
      loadedBytes: sumLoaded,
      totalBytes: sumTotal,
      file,
      statusText:
        phase === 'loading_cache'
          ? 'Loading from local cache...'
          : status || 'Downloading...',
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
  category: 'EARS' | 'EYES' | 'LLM',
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
      const watchdog = createCompileWatchdog(ctrl, `Ears (${device}/${dtype})`);
      const initialPhase = fromCache ? 'loading_cache' : 'downloading';
      const prog = createProgressCallback('ears', initialPhase, () => watchdog.arm());

      postProgress({
        sense: 'ears',
        phase: initialPhase,
        progress: fromCache ? 18 : 4,
        statusText: fromCache
          ? 'Loading from local cache...'
          : 'Downloading from Hugging Face...',
      });
      postLog(
        'info',
        'EARS',
        `${fromCache ? 'Loading from local cache' : 'Downloading'} ${modelId} on ${device} (dtype=${dtype})...`,
      );
      if (fromCache) {
        watchdog.arm();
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
          await pipe('hi', {
            pooling: variant === 'minilm' ? 'mean' : 'cls',
            normalize: true,
          });
          return pipe;
        };

        partial = await watchdog.race(
          device === 'webgpu' ? enqueueGpuOp(initAndWarmup) : initAndWarmup(),
        );
        watchdog.disarm();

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
        watchdog.disarm();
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

/**
 * Loads CLIP Visual Eyes strictly using the user-selected quantization (`dtype`).
 * - NEVER passes `local_files_only: true`
 * - NEVER silently switches quantization behind the user's back
 * - Runs independently from Ears & Voice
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
    ((clipVisionModel && clipProcessor) || clipZeroShotPipe) &&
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
      const watchdog = createCompileWatchdog(ctrl, `Eyes (${device}/${dtype})`);
      const initialPhase = fromCache ? 'loading_cache' : 'downloading';
      const prog = createProgressCallback('eyes', initialPhase, () => watchdog.arm());

      postProgress({
        sense: 'eyes',
        phase: initialPhase,
        progress: fromCache ? 18 : 4,
        statusText: fromCache
          ? 'Loading from local cache...'
          : 'Downloading from Hugging Face...',
      });
      postLog(
        'info',
        'EYES',
        `${fromCache ? 'Loading from local cache' : 'Downloading'} ${modelId} on ${device} (dtype=${dtype})...`,
      );
      if (fromCache) {
        watchdog.arm();
      }

      let vis: Awaited<ReturnType<typeof CLIPVisionModelWithProjection.from_pretrained>> | null =
        null;
      let txt: Awaited<ReturnType<typeof CLIPTextModelWithProjection.from_pretrained>> | null =
        null;
      try {
        const baseOpts = { progress_callback: prog.callback } as Record<string, unknown>;
        const modelOpts = {
          device,
          dtype,
          progress_callback: prog.callback,
        } as Record<string, unknown>;

        const initDualAndWarmup = async () => {
          const proc = await AutoProcessor.from_pretrained(modelId, baseOpts);
          vis = await CLIPVisionModelWithProjection.from_pretrained(modelId, modelOpts);
          const tok = await AutoTokenizer.from_pretrained(modelId, baseOpts);
          txt = await CLIPTextModelWithProjection.from_pretrained(modelId, modelOpts);

          prog.enterCompiling();
          const warmVisIn = await proc(dummyImg);
          await vis(warmVisIn);
          const warmTxtIn = tok(['dot'], { padding: true, truncation: true });
          await txt(warmTxtIn);
          return { proc, vis, tok, txt };
        };

        const built = await watchdog.race(
          device === 'webgpu' ? enqueueGpuOp(initDualAndWarmup) : initDualAndWarmup(),
        );
        watchdog.disarm();

        clipProcessor = built.proc;
        clipVisionModel = built.vis;
        clipTokenizer = built.tok;
        clipTextModel = built.txt;
        clipMode = 'dual';
        loadedEyesVariant = variant;
        eyesDevice = device;
        eyesDtype = dtype;
        eyesBackendUsed = backendPref;
        clipTextCache.clear();
        const loadTimeMs = Math.max(1, Math.round(performance.now() - t0));
        postLog(
          'ok',
          'EYES',
          `Confirmed dual CLIP ${modelId} on ${device} (${dtype})${fromCache ? ' [local cache]' : ''} in ${loadTimeMs}ms`,
        );
        await maybeReplaceOlderQuantizations('EYES', modelId, dtype, replaceOlderQuantization);
        return { device, dtype, loadTimeMs, fromCache };
      } catch (err) {
        watchdog.disarm();
        lastErr = err;
        await Promise.all([safeDispose(vis), safeDispose(txt)]);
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

        // Secondary zero-shot fallback on same device & exact same dtype
        postLog(
          'warn',
          'EYES',
          `Dual CLIP on ${device} (${dtype}) failed (${msg}), trying zero-shot...`,
        );
        const zsWatchdog = createCompileWatchdog(ctrl, `Eyes zero-shot (${device}/${dtype})`);
        let zsPartial: GenericPipeline | null = null;
        try {
          const initZs = async () => {
            const p = (await pipeline('zero-shot-image-classification', modelId, {
              device,
              dtype,
              progress_callback: prog.callback,
            } as Record<string, unknown>)) as unknown as GenericPipeline;
            prog.enterCompiling();
            await p(dummyImg, ['dot']);
            return p;
          };
          zsWatchdog.arm();
          zsPartial = await zsWatchdog.race(device === 'webgpu' ? enqueueGpuOp(initZs) : initZs());
          zsWatchdog.disarm();

          clipZeroShotPipe = zsPartial;
          clipMode = 'zero_shot';
          loadedEyesVariant = variant;
          eyesDevice = device;
          eyesDtype = dtype;
          eyesBackendUsed = backendPref;
          const loadTimeMs = Math.max(1, Math.round(performance.now() - t0));
          postLog(
            'ok',
            'EYES',
            `Confirmed zero-shot CLIP ${modelId} on ${device} (${dtype}) in ${loadTimeMs}ms`,
          );
          await maybeReplaceOlderQuantizations('EYES', modelId, dtype, replaceOlderQuantization);
          return { device, dtype, loadTimeMs, fromCache };
        } catch (err2) {
          zsWatchdog.disarm();
          lastErr = err2;
          await safeDispose(zsPartial);
          if (isAbortError(err2)) throw err2;
          const msg2 = err2 instanceof Error ? err2.message : String(err2);
          if (device === 'webgpu' && isWebGpuRuntimeError(err2)) {
            forcedWasmModels.add(quarantineKey);
            if (!plan.canFallbackToWasmSameFile) {
              const promptMsg = `WebGPU failed on ${dtype} (${msg2}) — switch quantization to ${plan.suggestedSwitchDtype ?? 'q8'} for CPU?`;
              postLog('error', 'EYES', promptMsg);
              throw new SuggestedSwitchError(promptMsg, plan.suggestedSwitchDtype ?? 'q8');
            }
          }
          postLog('warn', 'EYES', `${device} (${dtype}) failed: ${msg2}`);
        }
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

async function getClipTextEmbedding(prompt: string): Promise<Float32Array> {
  const cached = clipTextCache.get(prompt);
  if (cached) return cached;
  if (!clipTokenizer || !clipTextModel) return new Float32Array(WORKER_EYES_TARGET_DIM);
  const textInputs = clipTokenizer([prompt], { padding: true, truncation: true });
  const out = await clipTextModel(textInputs);
  const vec = new Float32Array(
    adaptToFixedDim(extractFlatVector(out), WORKER_EYES_TARGET_DIM, true),
  );
  clipTextCache.set(prompt, vec);
  return vec;
}

/**
 * Loads Offline Voice LLM strictly using the user-selected quantization (`dtype`).
 * - NEVER passes `local_files_only: true`
 * - NEVER silently switches quantization behind the user's back
 * - WebGPU-first with same-file WASM fallback if compatible (e.g. `q4`/`q8`),
 *   or clean 1-tap switch prompt for WebGPU-only `q4f16`.
 */
async function ensureLlmLoaded(
  modelKey: Exclude<LocalLlmModelId, 'none'>,
  backendPref: ComputeBackendPref = 'auto',
  requestedDtype?: QuantizationDtype,
  replaceOlderQuantization = true,
  forceWasm = false,
): Promise<{ device: OnnxDevice; dtype: QuantizationDtype; loadTimeMs: number; fromCache: boolean }> {
  const hw = cachedHardwareReport ?? (await probeHardware(true));
  const cfg = LOCAL_LLM_MODEL_CONFIGS[modelKey];
  const dtype: QuantizationDtype =
    requestedDtype ??
    getDefaultQuantizationForModel('llm', cfg.modelId, hw.webgpu.available, hw.webgpu.shaderF16);

  if (
    !forceWasm &&
    llmPipe &&
    loadedLlmModel === modelKey &&
    llmBackendUsed === backendPref &&
    llmDtype === dtype
  ) {
    return { device: llmDevice, dtype: llmDtype, loadTimeMs: 0, fromCache: true };
  }

  await disposeLlm();

  const quarantineKey = `llm:${cfg.modelId}:${dtype}`;
  const useForceWasm = forceWasm || forcedWasmModels.has(quarantineKey);
  const plan = planBackendsForSingleQuantization({
    kind: 'llm',
    modelId: cfg.modelId,
    dtype,
    computeBackend: backendPref,
    webgpuAvailable: hw.webgpu.available,
    shaderF16: hw.webgpu.shaderF16,
    webnnNpuAvailable: hw.webnn.supported && hw.webnn.npu.available,
    webnnGpuAvailable: hw.webnn.supported && hw.webnn.gpu.available,
    forceWasm: useForceWasm,
  });
  for (const r of plan.skippedReasons) postLog('info', 'LLM', r);

  if (plan.chain.length === 0) {
    const msg = plan.blockedReason ?? `No compatible backend for Offline Voice (${dtype}).`;
    postLog('warn', 'LLM', msg);
    throw new SuggestedSwitchError(msg, plan.suggestedSwitchDtype);
  }

  const fromCache = await isCachedOnDiskForDtype('text-generation', cfg.modelId, dtype);
  const ctrl = new AbortController();
  abortControllers.llm = ctrl;
  activeModelIds.llm = cfg.modelId;

  let lastErr: unknown = null;
  try {
    for (const device of plan.chain) {
      if (ctrl.signal.aborted) {
        throw new DOMException('Download cancelled by user', 'AbortError');
      }

      const t0 = performance.now();
      const watchdog = createCompileWatchdog(ctrl, `Offline Voice (${device}/${dtype})`);
      const initialPhase = fromCache ? 'loading_cache' : 'downloading';
      const prog = createProgressCallback('llm', initialPhase, () => watchdog.arm());

      postProgress({
        sense: 'llm',
        phase: initialPhase,
        progress: fromCache ? 18 : 4,
        statusText: fromCache
          ? 'Loading from local cache...'
          : 'Downloading from Hugging Face...',
      });
      postLog(
        'info',
        'LLM',
        `${fromCache ? 'Loading from local cache' : 'Downloading'} ${cfg.modelId} on ${device} (dtype=${dtype})...`,
      );
      if (fromCache) {
        watchdog.arm();
      }

      let partial: GenericPipeline | null = null;
      try {
        const initAndWarmup = async () => {
          const pipe = (await pipeline('text-generation', cfg.modelId, {
            device,
            dtype,
            progress_callback: prog.callback,
          } as Record<string, unknown>)) as unknown as GenericPipeline;

          prog.enterCompiling();
          await pipe('hi', {
            max_new_tokens: 1,
            do_sample: false,
            return_full_text: false,
          });
          return pipe;
        };

        partial = await watchdog.race(
          device === 'webgpu' ? enqueueGpuOp(initAndWarmup) : initAndWarmup(),
        );
        watchdog.disarm();

        llmPipe = partial;
        loadedLlmModel = modelKey;
        llmDevice = device;
        llmDtype = dtype;
        llmBackendUsed = backendPref;
        const loadTimeMs = Math.max(1, Math.round(performance.now() - t0));
        postLog(
          'ok',
          'LLM',
          `Confirmed ${cfg.modelId} on ${device} (${dtype})${fromCache ? ' [local cache]' : ''} in ${loadTimeMs}ms`,
        );
        await maybeReplaceOlderQuantizations('LLM', cfg.modelId, dtype, replaceOlderQuantization);
        return { device, dtype, loadTimeMs, fromCache };
      } catch (err) {
        watchdog.disarm();
        lastErr = err;
        await safeDispose(partial);
        if (isAbortError(err)) {
          postLog('warn', 'LLM', 'Load cancelled by user.');
          throw err;
        }
        const msg = err instanceof Error ? err.message : String(err);
        if (device === 'webgpu' && isWebGpuRuntimeError(err)) {
          forcedWasmModels.add(quarantineKey);
          if (plan.canFallbackToWasmSameFile) {
            postLog(
              'warn',
              'LLM',
              `WebGPU failed on ${dtype} (${msg}) — retrying exact cached file on WASM CPU`,
            );
            continue;
          }
          const promptMsg = `WebGPU failed on ${dtype} (${msg}) — switch quantization to ${plan.suggestedSwitchDtype ?? 'q4'} for CPU?`;
          postLog('error', 'LLM', promptMsg);
          throw new SuggestedSwitchError(promptMsg, plan.suggestedSwitchDtype ?? 'q4');
        }
        postLog('warn', 'LLM', `${device} (${dtype}) failed: ${msg}`);
      }
    }

    const finalMsg = lastErr instanceof Error ? lastErr.message : 'Failed to load Offline Voice LLM';
    postLog('error', 'LLM', `Load failed: ${finalMsg}`);
    throw new SuggestedSwitchError(
      finalMsg,
      plan.canFallbackToWasmSameFile ? null : plan.suggestedSwitchDtype,
    );
  } finally {
    if (abortControllers.llm === ctrl) abortControllers.llm = null;
    if (activeModelIds.llm === cfg.modelId) activeModelIds.llm = null;
  }
}

async function clearTransformersCache(): Promise<void> {
  await Promise.all([disposeEars(), disposeEyes(), disposeLlm()]);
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
          targetSense === 'ears' ? 'EARS' : targetSense === 'eyes' ? 'EYES' : 'LLM',
          'Cancelled in-flight load.',
        );
      } else {
        (['ears', 'eyes', 'llm'] as const).forEach((s) => abortControllers[s]?.abort());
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

    if (req.type === 'embed_text') {
      const t0 = performance.now();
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
      const variant = req.eyesVariant ?? loadedEyesVariant ?? 'clip_b16';
      const pref = req.computeBackend ?? eyesBackendUsed;
      const targetDtype = req.dtype ?? eyesDtype;
      let loaded = await ensureEyesLoaded(variant, pref, targetDtype, false);
      const w = req.width ?? 224;
      const h = req.height ?? 224;
      const rgba = req.rgba ?? new Uint8ClampedArray(w * h * 4);
      const rawImg = new RawImage(rgba, w, h, 4);

      const runEmbedImg = async (): Promise<{ fixed: Float32Array; nativeDim: number }> => {
        if (clipMode === 'dual' && clipProcessor && clipVisionModel) {
          const inputs = await clipProcessor(rawImg);
          const out = await clipVisionModel(inputs);
          const flat = extractFlatVector(out);
          return {
            nativeDim: flat.length || 512,
            fixed: new Float32Array(adaptToFixedDim(flat, WORKER_EYES_TARGET_DIM, true)),
          };
        }
        const probeLabels = ['heart', 'star', 'flower', 'sun', 'house', 'cat', 'tree', 'cloud'];
        const res = await (
          clipZeroShotPipe as unknown as (
            img: unknown,
            labels: string[],
          ) => Promise<Array<{ label: string; score: number }>>
        )(rawImg, probeLabels);
        const rawVec = new Float32Array(WORKER_EYES_TARGET_DIM);
        if (Array.isArray(res)) {
          res.forEach((r, idx) => {
            rawVec[idx % WORKER_EYES_TARGET_DIM] = Number(r.score) || 0;
          });
        }
        return { nativeDim: 512, fixed: new Float32Array(l2Normalize(rawVec)) };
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
      const variant = req.eyesVariant ?? loadedEyesVariant ?? 'clip_b16';
      const pref = req.computeBackend ?? eyesBackendUsed;
      const targetDtype = req.dtype ?? eyesDtype;
      let loaded = await ensureEyesLoaded(variant, pref, targetDtype, false);
      const w = req.width ?? 224;
      const h = req.height ?? 224;
      const rgba = req.rgba ?? new Uint8ClampedArray(w * h * 4);
      const labels = (req.labels ?? []).slice(0, 64);
      const mode = req.mode ?? 'sketch';
      const promptPrefix =
        mode === 'world_scene'
          ? 'a paper sketchbook 3D scene with '
          : 'a minimalist black and white line drawing of a ';
      const rawImg = new RawImage(rgba, w, h, 4);

      const runScore = async (): Promise<{
        imageVec: Float32Array;
        scores: Array<{ label: string; score: number }>;
      }> => {
        let imageVec = new Float32Array(WORKER_EYES_TARGET_DIM);
        const scores: Array<{ label: string; score: number }> = [];

        if (clipMode === 'dual' && clipProcessor && clipVisionModel && clipTokenizer && clipTextModel) {
          const imgInputs = await clipProcessor(rawImg);
          const imgOut = await clipVisionModel(imgInputs);
          imageVec = new Float32Array(
            adaptToFixedDim(extractFlatVector(imgOut), WORKER_EYES_TARGET_DIM, true),
          );

          const logits: number[] = [];
          for (const label of labels) {
            const prompt = `${promptPrefix}${label}`;
            const tVec = await getClipTextEmbedding(prompt);
            let dot = 0;
            for (let i = 0; i < WORKER_EYES_TARGET_DIM; i++) dot += imageVec[i] * tVec[i];
            logits.push(dot * 18.0);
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
        } else if (clipZeroShotPipe) {
          const prompts = labels.map((l) => `${promptPrefix}${l}`);
          const res = await (
            clipZeroShotPipe as unknown as (
              img: unknown,
              labels: string[],
            ) => Promise<Array<{ label: string; score: number }>>
          )(rawImg, prompts);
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

    if (req.type === 'load_llm') {
      if (!req.llmModel) throw new Error('Missing llmModel');
      const loaded = await ensureLlmLoaded(
        req.llmModel,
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
        llmModel: req.llmModel,
      });
      return;
    }

    if (req.type === 'generate_llm') {
      if (!req.llmModel) throw new Error('Missing llmModel');
      const t0 = performance.now();
      const pref = req.computeBackend ?? llmBackendUsed;
      const targetDtype = req.dtype ?? llmDtype;
      let loaded = await ensureLlmLoaded(req.llmModel, pref, targetDtype, false);
      const cfg = LOCAL_LLM_MODEL_CONFIGS[req.llmModel];
      const messages = [
        {
          role: 'system',
          content:
            req.systemPrompt ??
            'You are Mi, a gentle minimalist character living in a quiet paper world. Reply briefly in 1-2 short cozy lowercase sentences.',
        },
        { role: 'user', content: req.userPrompt ?? '' },
      ];

      const runGen = async () => {
        let inputPayload: unknown = messages;
        if (cfg.disableThinking && llmPipe?.tokenizer?.apply_chat_template) {
          try {
            const templated = llmPipe.tokenizer.apply_chat_template(messages, {
              tokenize: false,
              add_generation_prompt: true,
              enable_thinking: false,
            });
            if (typeof templated === 'string' && templated.length > 0) {
              inputPayload = templated;
            }
          } catch {
            // Fallback to passing messages directly
          }
        }
        return (await llmPipe!(inputPayload, {
          max_new_tokens: req.maxNewTokens ?? 56,
          temperature: 0.7,
          do_sample: true,
          return_full_text: false,
        })) as Array<{ generated_text?: unknown }>;
      };

      let out: Array<{ generated_text?: unknown }>;
      try {
        out = await (loaded.device === 'webgpu' ? enqueueGpuOp(runGen) : runGen());
      } catch (err) {
        if (
          loaded.device === 'webgpu' &&
          isWebGpuRuntimeError(err) &&
          QUANTIZATION_META[loaded.dtype]?.runsOnWasm
        ) {
          const msg = err instanceof Error ? err.message : String(err);
          postLog(
            'warn',
            'LLM',
            `WebGPU generation crash (${msg}) — retrying exact ${loaded.dtype} file on WASM`,
          );
          forcedWasmModels.add(`llm:${cfg.modelId}:${loaded.dtype}`);
          loaded = await ensureLlmLoaded(req.llmModel, pref, loaded.dtype, false, true);
          out = await runGen();
        } else {
          throw err;
        }
      }

      let replyText = '';
      const gen = out?.[0]?.generated_text;
      if (typeof gen === 'string') {
        replyText = gen;
      } else if (Array.isArray(gen)) {
        const last = gen[gen.length - 1] as { content?: string } | undefined;
        replyText = String(last?.content ?? '');
      }
      const cleanText = stripThinkingAndFormat(replyText);
      const ms = Math.max(1, Math.round(performance.now() - t0));
      const estTokens = Math.max(1, Math.round(cleanText.split(/\s+/).filter(Boolean).length * 1.35));
      const tokensPerSec = Number(((estTokens / ms) * 1000).toFixed(1));
      postLog(
        'info',
        'LLM',
        `Generated ${estTokens} tok on ${loaded.device}/${loaded.dtype} (${tokensPerSec} tok/s, ${ms}ms)`,
      );
      self.postMessage({
        id: req.id,
        ok: true,
        device: loaded.device,
        dtype: loaded.dtype,
        latencyMs: ms,
        tokensPerSec,
        text: cleanText,
      });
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

    if (req.type === 'unload_llm') {
      await disposeLlm();
      postLog('info', 'LLM', 'Unloaded Offline Voice LLM from RAM/GPU (disk cache preserved).');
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
      if (loadedLlmModel && LOCAL_LLM_MODEL_CONFIGS[loadedLlmModel].modelId === targetId) {
        await disposeLlm();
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
      if (
        loadedLlmModel &&
        LOCAL_LLM_MODEL_CONFIGS[loadedLlmModel].modelId === targetId &&
        llmDtype === targetDtype
      ) {
        await disposeLlm();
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
