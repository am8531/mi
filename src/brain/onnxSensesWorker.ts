/// <reference lib="webworker" />

import {
  AutoProcessor,
  AutoTokenizer,
  CLIPTextModelWithProjection,
  CLIPVisionModelWithProjection,
  env,
  pipeline,
  RawImage,
} from '@huggingface/transformers';
import {
  cleanPartialOrphanedCache,
  deleteModelFromTransformersCache,
  inspectTransformersCache,
  isWebGpuRuntimeError,
  selectSafeDtypes,
  TRANSFORMERS_CACHE_NAME,
} from './onnxCacheInspector';

// Enable full offline caching in Transformers.js v4 (model weights + WASM/MJS runtime binaries)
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
    gpuDtype: 'q4',
    wasmDtype: 'q4',
    disableThinking: false,
  },
  qwen25: {
    modelId: 'onnx-community/Qwen2.5-0.5B-Instruct',
    gpuDtype: 'q4f16',
    wasmDtype: 'q4',
    disableThinking: false,
  },
  qwen3: {
    modelId: 'onnx-community/Qwen3-0.6B-ONNX',
    gpuDtype: 'q4f16',
    wasmDtype: 'q4',
    disableThinking: true,
  },
  gemma3: {
    modelId: 'onnx-community/gemma-3-1b-it-ONNX-GQA',
    // Safe WebGPU dtype: q4 (NEVER q4f16 which overflows Gemma 3 bf16 weights on WebGPU)
    gpuDtype: 'q4',
    wasmDtype: 'q4',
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
    | 'clean_partial_cache'
    | 'clear_cache';
  sense?: 'ears' | 'eyes' | 'llm';
  modelId?: string;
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

let cachedHardwareReport: HardwareProbeReport | null = null;

// Per-model WebGPU fault quarantine: if ONLY one model breaks on WebGPU, only that model falls back to WASM
const forcedWasmModels = new Set<string>();

let earsPipe: GenericPipeline | null = null;
let loadedEarsVariant: EarsModelVariant | null = null;
let earsDevice: OnnxDevice = 'wasm';
let earsDtype = 'q8';
let earsBackendUsed: ComputeBackendPref = 'auto';

// CLIP Vision + Text dual encoders (512-dim -> 768-dim zero-padded, or native 768-dim CLIP-Large)
let clipProcessor: Awaited<ReturnType<typeof AutoProcessor.from_pretrained>> | null = null;
let clipVisionModel: Awaited<ReturnType<typeof CLIPVisionModelWithProjection.from_pretrained>> | null = null;
let clipTokenizer: Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>> | null = null;
let clipTextModel: Awaited<ReturnType<typeof CLIPTextModelWithProjection.from_pretrained>> | null = null;
let clipZeroShotPipe: GenericPipeline | null = null;
let loadedEyesVariant: EyesModelVariant | null = null;
let clipMode: 'dual' | 'zero_shot' = 'dual';
let eyesDevice: OnnxDevice = 'wasm';
let eyesDtype = 'q8';
let eyesBackendUsed: ComputeBackendPref = 'auto';
const clipTextCache = new Map<string, Float32Array>();

// Optional frozen local small LLM (loaded sequentially & lazily only when requested)
let llmPipe: GenericPipeline | null = null;
let loadedLlmModel: Exclude<LocalLlmModelId, 'none'> | null = null;
let llmDevice: OnnxDevice = 'wasm';
let llmDtype = 'q4';
let llmBackendUsed: ComputeBackendPref = 'auto';

// AbortController plumbing so active network downloads can be cancelled cleanly
let currentLoadingSense: 'ears' | 'eyes' | 'llm' | null = null;
const abortControllers: Record<'ears' | 'eyes' | 'llm', AbortController | null> = {
  ears: null,
  eyes: null,
  llm: null,
};

const nativeFetch = globalThis.fetch.bind(globalThis);
env.fetch = (input: string | URL, init?: RequestInit) => {
  const sense = currentLoadingSense;
  const ctrl = sense ? abortControllers[sense] : null;
  if (!ctrl) {
    return nativeFetch(input, init);
  }
  if (ctrl.signal.aborted) {
    return Promise.reject(new DOMException('Download cancelled by user', 'AbortError'));
  }
  const mergedInit: RequestInit = { ...init };
  if (mergedInit.signal && typeof AbortSignal !== 'undefined' && 'any' in AbortSignal) {
    mergedInit.signal = (AbortSignal as unknown as { any: (signals: AbortSignal[]) => AbortSignal }).any([
      mergedInit.signal,
      ctrl.signal,
    ]);
  } else {
    mergedInit.signal = ctrl.signal;
  }
  return nativeFetch(input, mergedInit);
};

// Single STRICT FIFO Async Queue: serializes EVERY model load, 1-step warmup, dispose,
// cache mutation, AND inference call so two ONNX sessions NEVER touch GPUDevice concurrently!
let onnxTaskQueue: Promise<unknown> = Promise.resolve();
function enqueueOnnxTask<T>(fn: () => Promise<T>): Promise<T> {
  const next = onnxTaskQueue.then(fn, fn);
  onnxTaskQueue = next.then(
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

function isCacheMissError(err: unknown): boolean {
  const msg = (err instanceof Error ? err.message : String(err ?? '')).toLowerCase();
  return (
    msg.includes('local_files_only') ||
    msg.includes('not found in cache') ||
    msg.includes('could not locate file') ||
    msg.includes('unable to get file') ||
    msg.includes('404') ||
    msg.includes('offline')
  );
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

async function disposeEarsLocked(): Promise<void> {
  const old = earsPipe;
  earsPipe = null;
  loadedEarsVariant = null;
  await safeDispose(old);
}

async function disposeEyesLocked(): Promise<void> {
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

async function disposeLlmLocked(): Promise<void> {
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
      if (!webnn.npu.available && webnn.npu.error) {
        postLog('info', 'HW', `WebNN npu: ${webnn.npu.error}`);
      }
      if (!webnn.gpu.available && webnn.gpu.error) {
        postLog('info', 'HW', `WebNN gpu: ${webnn.gpu.error}`);
      }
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

function buildWorkerFallbackChain(
  pref: ComputeBackendPref,
  hw: HardwareProbeReport,
  forceWasm = false,
): { chain: OnnxDevice[]; skippedReasons: string[] } {
  const skippedReasons: string[] = [];
  if (forceWasm) {
    return { chain: ['wasm'], skippedReasons: ['model quarantined to wasm after WebGPU failure'] };
  }

  const checkAvail = (dev: OnnxDevice): boolean => {
    if (dev === 'wasm') return true;
    if (dev === 'webgpu') return hw.webgpu.available;
    if (dev === 'webnn-npu') return hw.webnn.supported && hw.webnn.npu.available;
    if (dev === 'webnn-gpu') return hw.webnn.supported && hw.webnn.gpu.available;
    return false;
  };

  if (pref === 'wasm') return { chain: ['wasm'], skippedReasons };

  if (pref === 'webgpu') {
    if (!hw.webgpu.available) {
      throw new Error(
        `WebGPU adapter unavailable (${hw.webgpu.error ?? 'no adapter'}). Switch Compute Backend to Auto or WASM.`,
      );
    }
    return { chain: ['webgpu'], skippedReasons };
  }

  const ordered: OnnxDevice[] =
    pref === 'experimental_webnn'
      ? ['webnn-npu', 'webnn-gpu', 'webgpu', 'wasm']
      : pref === 'webnn_npu'
        ? ['webnn-npu', 'webnn-gpu', 'webgpu', 'wasm']
        : pref === 'webnn_gpu'
          ? ['webnn-gpu', 'webgpu', 'wasm']
          : ['webgpu', 'webnn-gpu', 'wasm']; // auto

  const forcedFirst = pref === 'webnn_npu' ? 'webnn-npu' : pref === 'webnn_gpu' ? 'webnn-gpu' : null;
  const chain: OnnxDevice[] = [];
  for (const dev of ordered) {
    if (checkAvail(dev)) {
      chain.push(dev);
    } else if (dev === forcedFirst) {
      const reason =
        dev === 'webnn-npu'
          ? hw.webnn.npu.error ?? 'WebNN NPU unavailable'
          : hw.webnn.gpu.error ?? 'WebNN GPU unavailable';
      skippedReasons.push(`${dev} unavailable (${reason}) → falling back`);
    } else {
      const reason =
        dev === 'webgpu'
          ? hw.webgpu.error ?? 'WebGPU unavailable'
          : dev === 'webnn-npu'
            ? hw.webnn.npu.error ?? 'WebNN NPU unavailable'
            : hw.webnn.gpu.error ?? 'WebNN GPU unavailable';
      skippedReasons.push(`skipped ${dev}: ${reason}`);
    }
  }
  if (chain.length === 0) chain.push('wasm');
  return { chain, skippedReasons };
}

function postProgress(params: {
  sense: 'ears' | 'eyes' | 'llm';
  phase: 'loading_cache' | 'downloading';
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

function createProgressCallback(
  sense: 'ears' | 'eyes' | 'llm',
  initialPhase: 'loading_cache' | 'downloading',
) {
  let phase: 'loading_cache' | 'downloading' = initialPhase;
  const fileProgress = new Map<string, number>();
  const fileLoaded = new Map<string, number>();
  const fileTotal = new Map<string, number>();

  const cb = (evt: Record<string, unknown>) => {
    const file = typeof evt.file === 'string' ? evt.file : 'model';
    const loaded = typeof evt.loaded === 'number' && Number.isFinite(evt.loaded) ? evt.loaded : null;
    const total = typeof evt.total === 'number' && Number.isFinite(evt.total) && evt.total > 0 ? evt.total : null;

    if (loaded !== null) fileLoaded.set(file, loaded);
    if (total !== null) fileTotal.set(file, total);

    const rawProg =
      typeof evt.progress === 'number' && Number.isFinite(evt.progress)
        ? evt.progress
        : loaded !== null && total !== null
          ? (loaded / total) * 100
          : null;

    if (rawProg !== null) {
      fileProgress.set(file, Math.max(0, Math.min(100, rawProg)));
    } else if (evt.status === 'done' || evt.status === 'ready') {
      fileProgress.set(file, 100);
      if (fileTotal.has(file)) {
        fileLoaded.set(file, fileTotal.get(file)!);
      }
    }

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

    postProgress({
      sense,
      phase,
      progress: pct,
      loadedBytes: sumLoaded,
      totalBytes: sumTotal,
      file,
      statusText:
        phase === 'loading_cache'
          ? 'Loading from local cache...'
          : typeof evt.status === 'string'
            ? evt.status
            : 'downloading',
    });
  };

  return {
    callback: cb,
    setPhase(next: 'loading_cache' | 'downloading') {
      phase = next;
    },
  };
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

async function getCachedInfoForModel(modelId: string): Promise<{
  isComplete: boolean;
  cachedDtypes: string[];
}> {
  const report = await inspectTransformersCache();
  const entry = report.models.find((m) => m.modelId === modelId);
  if (!entry) return { isComplete: false, cachedDtypes: [] };
  return {
    isComplete: entry.status === 'cached',
    cachedDtypes: entry.dtypes,
  };
}

/**
 * Loads Semantic Ears (BGE/MiniLM) inside the single FIFO queue with:
 * - Cache-first `local_files_only: true` when cached on disk
 * - Safe WebGPU dtypes (`fp16` / `fp32` on WebGPU, NEVER `q8` on WebGPU; `q8` on WASM)
 * - 1-step warmup verification so WebGPU `setPipeline` crashes are caught & self-healed to WASM
 */
async function ensureEarsLoadedLocked(
  variant: EarsModelVariant = 'bge_base',
  backendPref: ComputeBackendPref = 'auto',
  forceWasm = false,
): Promise<{ device: OnnxDevice; dtype: string; loadTimeMs: number; fromCache: boolean }> {
  if (
    !forceWasm &&
    earsPipe &&
    loadedEarsVariant === variant &&
    earsBackendUsed === backendPref
  ) {
    return { device: earsDevice, dtype: earsDtype, loadTimeMs: 0, fromCache: true };
  }

  await disposeEarsLocked();

  const hw = cachedHardwareReport ?? (await probeHardware(true));
  const modelId = EARS_MODEL_IDS[variant];
  const quarantineKey = `ears:${modelId}`;
  const useForceWasm = forceWasm || forcedWasmModels.has(quarantineKey);
  const { chain, skippedReasons } = buildWorkerFallbackChain(backendPref, hw, useForceWasm);
  for (const r of skippedReasons) postLog('info', 'EARS', r);

  const cachedInfo = await getCachedInfoForModel(modelId);
  const ctrl = new AbortController();
  abortControllers.ears = ctrl;
  currentLoadingSense = 'ears';

  let lastErr: unknown = null;
  try {
    for (const device of chain) {
      const dtypes = selectSafeDtypes({
        kind: 'ears',
        modelId,
        device,
        shaderF16: hw.webgpu.shaderF16,
        cachedDtypes: cachedInfo.cachedDtypes,
      });

      for (const dtype of dtypes) {
        if (ctrl.signal.aborted) {
          throw new DOMException('Download cancelled by user', 'AbortError');
        }
        const canTryCacheFirst =
          cachedInfo.isComplete &&
          (cachedInfo.cachedDtypes.includes(dtype) || cachedInfo.cachedDtypes.length === 0);

        const attempts: Array<{ localOnly: boolean; phase: 'loading_cache' | 'downloading' }> =
          canTryCacheFirst
            ? [
                { localOnly: true, phase: 'loading_cache' },
                { localOnly: false, phase: 'downloading' },
              ]
            : [{ localOnly: false, phase: 'downloading' }];

        for (const attempt of attempts) {
          const t0 = performance.now();
          const prog = createProgressCallback('ears', attempt.phase);
          postProgress({
            sense: 'ears',
            phase: attempt.phase,
            progress: attempt.phase === 'loading_cache' ? 18 : 4,
            statusText:
              attempt.phase === 'loading_cache'
                ? 'Loading from local cache...'
                : 'Downloading from Hugging Face...',
          });
          postLog(
            'info',
            'EARS',
            `${attempt.localOnly ? 'Loading from local cache' : 'Loading'} ${modelId} on ${device} (dtype=${dtype})...`,
          );

          let partial: GenericPipeline | null = null;
          try {
            partial = (await pipeline('feature-extraction', modelId, {
              device,
              dtype,
              local_files_only: attempt.localOnly,
              progress_callback: prog.callback,
            } as Record<string, unknown>)) as unknown as GenericPipeline;

            // Mandatory 1-step warmup inside loader to verify WebGPU compute pipeline compilation!
            await partial('hi', {
              pooling: variant === 'minilm' ? 'mean' : 'cls',
              normalize: true,
            });

            earsPipe = partial;
            loadedEarsVariant = variant;
            earsDevice = device;
            earsDtype = dtype;
            earsBackendUsed = backendPref;
            const loadTimeMs = Math.max(1, Math.round(performance.now() - t0));
            postLog(
              'ok',
              'EARS',
              `Confirmed ${modelId} on ${device} (${dtype})${attempt.localOnly ? ' [local cache]' : ''} in ${loadTimeMs}ms`,
            );
            return { device, dtype, loadTimeMs, fromCache: attempt.localOnly };
          } catch (err) {
            lastErr = err;
            await safeDispose(partial);
            if (isAbortError(err)) {
              postLog('warn', 'EARS', 'Load cancelled by user.');
              throw err;
            }
            const msg = err instanceof Error ? err.message : String(err);
            if (attempt.localOnly && isCacheMissError(err)) {
              postLog('info', 'EARS', `Missing file in local cache (${msg}) — fetching missing file over network`);
              continue; // fall through to localOnly: false attempt for same device/dtype
            }
            if (device === 'webgpu' && isWebGpuRuntimeError(err)) {
              postLog('warn', 'EARS', `WebGPU pipeline/warmup error (${dtype}): ${msg} — self-healing fallback`);
              forcedWasmModels.add(quarantineKey);
            } else {
              postLog('warn', 'EARS', `${device} (${dtype}) failed: ${msg} — trying next`);
            }
            break; // skip network retry if backend itself failed
          }
        }
      }
    }
    const finalMsg = lastErr instanceof Error ? lastErr.message : 'Failed to load Semantic Ears';
    postLog('error', 'EARS', `All backends failed: ${finalMsg}`);
    throw new Error(finalMsg);
  } finally {
    if (currentLoadingSense === 'ears') currentLoadingSense = null;
    abortControllers.ears = null;
  }
}

/**
 * Loads CLIP Visual Eyes inside the single FIFO queue with:
 * - Cache-first `local_files_only: true` when cached on disk
 * - Safe WebGPU dtypes (`fp16` / `fp32` on WebGPU, NEVER `q8` on WebGPU; `q8` on WASM)
 * - 1-step dummy warmup verification to catch WebGPU `setPipeline` issues & self-heal to WASM
 */
async function ensureEyesLoadedLocked(
  variant: EyesModelVariant = 'clip_b16',
  backendPref: ComputeBackendPref = 'auto',
  forceWasm = false,
): Promise<{ device: OnnxDevice; dtype: string; loadTimeMs: number; fromCache: boolean }> {
  if (
    !forceWasm &&
    ((clipVisionModel && clipProcessor) || clipZeroShotPipe) &&
    loadedEyesVariant === variant &&
    eyesBackendUsed === backendPref
  ) {
    return { device: eyesDevice, dtype: eyesDtype, loadTimeMs: 0, fromCache: true };
  }

  await disposeEyesLocked();

  const hw = cachedHardwareReport ?? (await probeHardware(true));
  const modelId = EYES_MODEL_IDS[variant];
  const quarantineKey = `eyes:${modelId}`;
  const useForceWasm = forceWasm || forcedWasmModels.has(quarantineKey);
  const { chain, skippedReasons } = buildWorkerFallbackChain(backendPref, hw, useForceWasm);
  for (const r of skippedReasons) postLog('info', 'EYES', r);

  const cachedInfo = await getCachedInfoForModel(modelId);
  const ctrl = new AbortController();
  abortControllers.eyes = ctrl;
  currentLoadingSense = 'eyes';

  let lastErr: unknown = null;
  const dummyImg = new RawImage(new Uint8ClampedArray(16).fill(240), 2, 2, 4);

  try {
    for (const device of chain) {
      const dtypes = selectSafeDtypes({
        kind: 'eyes',
        modelId,
        device,
        shaderF16: hw.webgpu.shaderF16,
        cachedDtypes: cachedInfo.cachedDtypes,
      });

      for (const dtype of dtypes) {
        if (ctrl.signal.aborted) {
          throw new DOMException('Download cancelled by user', 'AbortError');
        }
        const canTryCacheFirst =
          cachedInfo.isComplete &&
          (cachedInfo.cachedDtypes.includes(dtype) || cachedInfo.cachedDtypes.length === 0);

        const attempts: Array<{ localOnly: boolean; phase: 'loading_cache' | 'downloading' }> =
          canTryCacheFirst
            ? [
                { localOnly: true, phase: 'loading_cache' },
                { localOnly: false, phase: 'downloading' },
              ]
            : [{ localOnly: false, phase: 'downloading' }];

        for (const attempt of attempts) {
          const t0 = performance.now();
          const prog = createProgressCallback('eyes', attempt.phase);
          postProgress({
            sense: 'eyes',
            phase: attempt.phase,
            progress: attempt.phase === 'loading_cache' ? 18 : 4,
            statusText:
              attempt.phase === 'loading_cache'
                ? 'Loading from local cache...'
                : 'Downloading from Hugging Face...',
          });
          postLog(
            'info',
            'EYES',
            `${attempt.localOnly ? 'Loading from local cache' : 'Loading'} ${modelId} on ${device} (dtype=${dtype})...`,
          );

          let vis: Awaited<ReturnType<typeof CLIPVisionModelWithProjection.from_pretrained>> | null = null;
          let txt: Awaited<ReturnType<typeof CLIPTextModelWithProjection.from_pretrained>> | null = null;
          try {
            const baseOpts = {
              local_files_only: attempt.localOnly,
              progress_callback: prog.callback,
            } as Record<string, unknown>;
            const modelOpts = {
              device,
              dtype,
              local_files_only: attempt.localOnly,
              progress_callback: prog.callback,
            } as Record<string, unknown>;

            // Load sequentially inside worker so vision & text models never compile WebGPU shaders concurrently!
            const proc = await AutoProcessor.from_pretrained(modelId, baseOpts);
            vis = await CLIPVisionModelWithProjection.from_pretrained(modelId, modelOpts);
            const tok = await AutoTokenizer.from_pretrained(modelId, baseOpts);
            txt = await CLIPTextModelWithProjection.from_pretrained(modelId, modelOpts);

            // Mandatory 1-step warmup verification for BOTH vision and text CLIP towers
            const warmVisIn = await proc(dummyImg);
            await vis(warmVisIn);
            const warmTxtIn = tok(['dot'], { padding: true, truncation: true });
            await txt(warmTxtIn);

            clipProcessor = proc;
            clipVisionModel = vis;
            clipTokenizer = tok;
            clipTextModel = txt;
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
              `Confirmed dual CLIP ${modelId} on ${device} (${dtype})${attempt.localOnly ? ' [local cache]' : ''} in ${loadTimeMs}ms`,
            );
            return { device, dtype, loadTimeMs, fromCache: attempt.localOnly };
          } catch (err) {
            lastErr = err;
            await Promise.all([safeDispose(vis), safeDispose(txt)]);
            if (isAbortError(err)) {
              postLog('warn', 'EYES', 'Load cancelled by user.');
              throw err;
            }
            const msg = err instanceof Error ? err.message : String(err);
            if (attempt.localOnly && isCacheMissError(err)) {
              postLog('info', 'EYES', `Missing file in local cache (${msg}) — fetching missing file over network`);
              continue;
            }
            if (device === 'webgpu' && isWebGpuRuntimeError(err)) {
              postLog('warn', 'EYES', `WebGPU pipeline/warmup error (${dtype}): ${msg} — self-healing fallback`);
              forcedWasmModels.add(quarantineKey);
              break;
            }

            // Secondary zero-shot fallback on same device/dtype
            postLog('warn', 'EYES', `Dual CLIP on ${device} (${dtype}) failed (${msg}), trying zero-shot...`);
            let zsPartial: GenericPipeline | null = null;
            try {
              zsPartial = (await pipeline('zero-shot-image-classification', modelId, {
                device,
                dtype,
                local_files_only: attempt.localOnly,
                progress_callback: prog.callback,
              } as Record<string, unknown>)) as unknown as GenericPipeline;
              await zsPartial(dummyImg, ['dot']);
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
              return { device, dtype, loadTimeMs, fromCache: attempt.localOnly };
            } catch (err2) {
              lastErr = err2;
              await safeDispose(zsPartial);
              if (isAbortError(err2)) throw err2;
              const msg2 = err2 instanceof Error ? err2.message : String(err2);
              if (device === 'webgpu' && isWebGpuRuntimeError(err2)) {
                forcedWasmModels.add(quarantineKey);
              }
              postLog('warn', 'EYES', `${device} (${dtype}) failed: ${msg2} — trying next`);
              break;
            }
          }
        }
      }
    }
    const finalMsg = lastErr instanceof Error ? lastErr.message : 'Failed to load CLIP Visual Eyes';
    postLog('error', 'EYES', `All backends failed: ${finalMsg}`);
    throw new Error(finalMsg);
  } finally {
    if (currentLoadingSense === 'eyes') currentLoadingSense = null;
    abortControllers.eyes = null;
  }
}

async function getClipTextEmbedding(prompt: string): Promise<Float32Array> {
  const cached = clipTextCache.get(prompt);
  if (cached) return cached;
  if (!clipTokenizer || !clipTextModel) return new Float32Array(WORKER_EYES_TARGET_DIM);
  const textInputs = clipTokenizer([prompt], { padding: true, truncation: true });
  const out = await clipTextModel(textInputs);
  const vec = new Float32Array(adaptToFixedDim(extractFlatVector(out), WORKER_EYES_TARGET_DIM, true));
  clipTextCache.set(prompt, vec);
  return vec;
}

/**
 * Loads Offline Voice LLM inside the single FIFO queue with:
 * - Gemma 3 1B safe `q4` dtype (NEVER `q4f16`)
 * - Cache-first `local_files_only: true` + reuse of compatible cached dtype
 * - 1-step warmup (`max_new_tokens: 1`) + automatic per-model WASM self-healing
 */
async function ensureLlmLoadedLocked(
  modelKey: Exclude<LocalLlmModelId, 'none'>,
  backendPref: ComputeBackendPref = 'auto',
  forceWasm = false,
): Promise<{ device: OnnxDevice; dtype: string; loadTimeMs: number; fromCache: boolean }> {
  if (
    !forceWasm &&
    llmPipe &&
    loadedLlmModel === modelKey &&
    llmBackendUsed === backendPref
  ) {
    return { device: llmDevice, dtype: llmDtype, loadTimeMs: 0, fromCache: true };
  }

  await disposeLlmLocked();

  const hw = cachedHardwareReport ?? (await probeHardware(true));
  const cfg = LOCAL_LLM_MODEL_CONFIGS[modelKey];
  const quarantineKey = `llm:${cfg.modelId}`;
  const useForceWasm = forceWasm || forcedWasmModels.has(quarantineKey);
  const { chain, skippedReasons } = buildWorkerFallbackChain(backendPref, hw, useForceWasm);
  for (const r of skippedReasons) postLog('info', 'LLM', r);

  const cachedInfo = await getCachedInfoForModel(cfg.modelId);
  const ctrl = new AbortController();
  abortControllers.llm = ctrl;
  currentLoadingSense = 'llm';

  let lastErr: unknown = null;
  try {
    for (const device of chain) {
      const dtypes = selectSafeDtypes({
        kind: 'llm',
        modelId: cfg.modelId,
        device,
        shaderF16: hw.webgpu.shaderF16,
        cachedDtypes: cachedInfo.cachedDtypes,
      });

      for (const dtype of dtypes) {
        if (ctrl.signal.aborted) {
          throw new DOMException('Download cancelled by user', 'AbortError');
        }
        const canTryCacheFirst =
          cachedInfo.isComplete &&
          (cachedInfo.cachedDtypes.includes(dtype) || cachedInfo.cachedDtypes.length === 0);

        const attempts: Array<{ localOnly: boolean; phase: 'loading_cache' | 'downloading' }> =
          canTryCacheFirst
            ? [
                { localOnly: true, phase: 'loading_cache' },
                { localOnly: false, phase: 'downloading' },
              ]
            : [{ localOnly: false, phase: 'downloading' }];

        for (const attempt of attempts) {
          const t0 = performance.now();
          const prog = createProgressCallback('llm', attempt.phase);
          postProgress({
            sense: 'llm',
            phase: attempt.phase,
            progress: attempt.phase === 'loading_cache' ? 18 : 4,
            statusText:
              attempt.phase === 'loading_cache'
                ? 'Loading from local cache...'
                : 'Downloading from Hugging Face...',
          });
          postLog(
            'info',
            'LLM',
            `${attempt.localOnly ? 'Loading from local cache' : 'Loading'} ${cfg.modelId} on ${device} (dtype=${dtype})...`,
          );

          let partial: GenericPipeline | null = null;
          try {
            partial = (await pipeline('text-generation', cfg.modelId, {
              device,
              dtype,
              local_files_only: attempt.localOnly,
              progress_callback: prog.callback,
            } as Record<string, unknown>)) as unknown as GenericPipeline;

            // Mandatory 1-step warmup to verify WebGPU compute shaders before marking model Active
            await partial('hi', {
              max_new_tokens: 1,
              do_sample: false,
              return_full_text: false,
            });

            llmPipe = partial;
            loadedLlmModel = modelKey;
            llmDevice = device;
            llmDtype = dtype;
            llmBackendUsed = backendPref;
            const loadTimeMs = Math.max(1, Math.round(performance.now() - t0));
            postLog(
              'ok',
              'LLM',
              `Confirmed ${cfg.modelId} on ${device} (${dtype})${attempt.localOnly ? ' [local cache]' : ''} in ${loadTimeMs}ms`,
            );
            return { device, dtype, loadTimeMs, fromCache: attempt.localOnly };
          } catch (err) {
            lastErr = err;
            await safeDispose(partial);
            if (isAbortError(err)) {
              postLog('warn', 'LLM', 'Load cancelled by user.');
              throw err;
            }
            const msg = err instanceof Error ? err.message : String(err);
            if (attempt.localOnly && isCacheMissError(err)) {
              postLog('info', 'LLM', `Missing file in local cache (${msg}) — fetching missing file over network`);
              continue;
            }
            if (device === 'webgpu' && isWebGpuRuntimeError(err)) {
              postLog('warn', 'LLM', `WebGPU pipeline/warmup error (${dtype}): ${msg} — self-healing fallback`);
              forcedWasmModels.add(quarantineKey);
            } else {
              postLog('warn', 'LLM', `${device} (${dtype}) failed: ${msg} — trying next`);
            }
            break;
          }
        }
      }
    }
    const finalMsg = lastErr instanceof Error ? lastErr.message : 'Failed to load Offline Voice LLM';
    postLog('error', 'LLM', `All backends failed: ${finalMsg}`);
    throw new Error(finalMsg);
  } finally {
    if (currentLoadingSense === 'llm') currentLoadingSense = null;
    abortControllers.llm = null;
  }
}

async function clearTransformersCacheLocked(): Promise<void> {
  await Promise.all([disposeEarsLocked(), disposeEyesLocked(), disposeLlmLocked()]);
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
    // Immediate out-of-band cancellation (never blocked behind the FIFO queue!)
    if (req.type === 'cancel_load') {
      const targetSense = req.sense;
      if (targetSense && abortControllers[targetSense]) {
        abortControllers[targetSense]?.abort();
        postLog('warn', targetSense === 'ears' ? 'EARS' : targetSense === 'eyes' ? 'EYES' : 'LLM', 'Cancelled in-flight download.');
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

    // All model loads, warmups, disposes, cache deletions, and inferences run strictly in ONE FIFO queue!
    await enqueueOnnxTask(async () => {
      if (req.type === 'load_ears') {
        const variant = req.earsVariant ?? 'bge_base';
        const loaded = await ensureEarsLoadedLocked(variant, req.computeBackend ?? 'auto');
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
        const loaded = await ensureEyesLoadedLocked(variant, req.computeBackend ?? 'auto');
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
        let loaded = await ensureEarsLoadedLocked(variant, pref);

        const runEmbed = async () =>
          earsPipe!(req.text ?? '', {
            pooling: variant === 'minilm' ? 'mean' : 'cls',
            normalize: true,
          });

        let out: unknown;
        try {
          out = await runEmbed();
        } catch (err) {
          if (loaded.device === 'webgpu' && isWebGpuRuntimeError(err)) {
            const msg = err instanceof Error ? err.message : String(err);
            postLog('warn', 'EARS', `WebGPU inference crash (${msg}) — self-healing ONLY Ears to WASM`);
            forcedWasmModels.add(`ears:${EARS_MODEL_IDS[variant]}`);
            loaded = await ensureEarsLoadedLocked(variant, pref, true);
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
        let loaded = await ensureEyesLoadedLocked(variant, pref);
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
          result = await runEmbedImg();
        } catch (err) {
          if (loaded.device === 'webgpu' && isWebGpuRuntimeError(err)) {
            const msg = err instanceof Error ? err.message : String(err);
            postLog('warn', 'EYES', `WebGPU inference crash (${msg}) — self-healing ONLY Eyes to WASM`);
            forcedWasmModels.add(`eyes:${EYES_MODEL_IDS[variant]}`);
            loaded = await ensureEyesLoadedLocked(variant, pref, true);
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
        let loaded = await ensureEyesLoadedLocked(variant, pref);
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
          scored = await runScore();
        } catch (err) {
          if (loaded.device === 'webgpu' && isWebGpuRuntimeError(err)) {
            const msg = err instanceof Error ? err.message : String(err);
            postLog('warn', 'EYES', `WebGPU score crash (${msg}) — self-healing ONLY Eyes to WASM`);
            forcedWasmModels.add(`eyes:${EYES_MODEL_IDS[variant]}`);
            loaded = await ensureEyesLoadedLocked(variant, pref, true);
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
        const loaded = await ensureLlmLoadedLocked(req.llmModel, req.computeBackend ?? 'auto');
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
        let loaded = await ensureLlmLoadedLocked(req.llmModel, pref);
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
          out = await runGen();
        } catch (err) {
          if (loaded.device === 'webgpu' && isWebGpuRuntimeError(err)) {
            const msg = err instanceof Error ? err.message : String(err);
            postLog('warn', 'LLM', `WebGPU generation crash (${msg}) — self-healing ONLY Voice LLM to WASM`);
            forcedWasmModels.add(`llm:${cfg.modelId}`);
            loaded = await ensureLlmLoadedLocked(req.llmModel, pref, true);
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
        await disposeEarsLocked();
        postLog('info', 'EARS', 'Unloaded Semantic Ears from RAM/GPU (disk cache preserved).');
        self.postMessage({ id: req.id, ok: true });
        return;
      }

      if (req.type === 'dispose_eyes') {
        await disposeEyesLocked();
        postLog('info', 'EYES', 'Unloaded Visual Eyes from RAM/GPU (disk cache preserved).');
        self.postMessage({ id: req.id, ok: true });
        return;
      }

      if (req.type === 'unload_llm') {
        await disposeLlmLocked();
        postLog('info', 'LLM', 'Unloaded Offline Voice LLM from RAM/GPU (disk cache preserved).');
        self.postMessage({ id: req.id, ok: true });
        return;
      }

      if (req.type === 'delete_model_cache') {
        const targetId = req.modelId ?? '';
        if (loadedEarsVariant && EARS_MODEL_IDS[loadedEarsVariant] === targetId) {
          await disposeEarsLocked();
        }
        if (loadedEyesVariant && EYES_MODEL_IDS[loadedEyesVariant] === targetId) {
          await disposeEyesLocked();
        }
        if (loadedLlmModel && LOCAL_LLM_MODEL_CONFIGS[loadedLlmModel].modelId === targetId) {
          await disposeLlmLocked();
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
        await clearTransformersCacheLocked();
        const cacheReport = await inspectTransformersCache();
        self.postMessage({ id: req.id, ok: true, cacheReport });
        return;
      }

      self.postMessage({ id: req.id, ok: false, error: 'Unknown worker request' });
    });
  } catch (err) {
    self.postMessage({
      id: req.id,
      ok: false,
      aborted: isAbortError(err),
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
