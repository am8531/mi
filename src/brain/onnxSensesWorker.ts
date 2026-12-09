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

// Always download once from Hugging Face and cache persistently in browser Cache API
env.allowLocalModels = false;
env.useBrowserCache = true;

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
    gpuDtype: 'q4f16',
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
    | 'clear_cache';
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
  options?: Record<string, unknown>,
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

// Sequential task queue so heavy ONNX model loads never contend for memory simultaneously
let loadQueue: Promise<unknown> = Promise.resolve();
function enqueueLoad<T>(fn: () => Promise<T>): Promise<T> {
  const next = loadQueue.then(fn, fn);
  loadQueue = next.then(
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
): { chain: OnnxDevice[]; skippedReasons: string[] } {
  const skippedReasons: string[] = [];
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
      // Forced backend: log explicit probe failure reason before falling back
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

function postProgress(
  sense: 'ears' | 'eyes' | 'llm',
  progress: number,
  file?: string,
  statusText?: string,
) {
  self.postMessage({
    type: 'progress',
    sense,
    progress: Math.max(0, Math.min(100, Math.round(progress))),
    file: file ?? '',
    statusText: statusText ?? '',
  });
}

function createProgressCallback(sense: 'ears' | 'eyes' | 'llm') {
  const fileProgress = new Map<string, number>();
  return (evt: Record<string, unknown>) => {
    const file = typeof evt.file === 'string' ? evt.file : 'model';
    const rawProg =
      typeof evt.progress === 'number'
        ? evt.progress
        : typeof evt.loaded === 'number' && typeof evt.total === 'number' && evt.total > 0
          ? (evt.loaded / evt.total) * 100
          : null;
    if (rawProg !== null) {
      fileProgress.set(file, Math.max(0, Math.min(100, rawProg)));
    } else if (evt.status === 'done' || evt.status === 'ready') {
      fileProgress.set(file, 100);
    }
    if (fileProgress.size > 0) {
      let sum = 0;
      fileProgress.forEach((v) => {
        sum += v;
      });
      postProgress(
        sense,
        sum / fileProgress.size,
        file,
        typeof evt.status === 'string' ? evt.status : '',
      );
    }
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

async function ensureEarsLoaded(
  variant: EarsModelVariant = 'bge_base',
  backendPref: ComputeBackendPref = 'auto',
): Promise<{ device: OnnxDevice; dtype: string; loadTimeMs: number }> {
  if (earsPipe && loadedEarsVariant === variant && earsBackendUsed === backendPref) {
    return { device: earsDevice, dtype: earsDtype, loadTimeMs: 0 };
  }
  return enqueueLoad(async () => {
    if (earsPipe && loadedEarsVariant === variant && earsBackendUsed === backendPref) {
      return { device: earsDevice, dtype: earsDtype, loadTimeMs: 0 };
    }
    await disposeEars();

    const hw = cachedHardwareReport ?? (await probeHardware(true));
    const modelId = EARS_MODEL_IDS[variant];
    const { chain, skippedReasons } = buildWorkerFallbackChain(backendPref, hw);
    for (const r of skippedReasons) postLog('info', 'EARS', r);

    const progress_callback = createProgressCallback('ears');
    let lastErr: unknown = null;

    for (const device of chain) {
      const dtype = 'q8';
      const t0 = performance.now();
      postLog('info', 'EARS', `Loading ${modelId} on ${device} (dtype=${dtype})...`);
      let partial: unknown = null;
      try {
        partial = await pipeline('feature-extraction', modelId, {
          device,
          dtype,
          progress_callback,
        } as Record<string, unknown>);
        earsPipe = partial as GenericPipeline;
        loadedEarsVariant = variant;
        earsDevice = device;
        earsDtype = dtype;
        earsBackendUsed = backendPref;
        const loadTimeMs = Math.max(1, Math.round(performance.now() - t0));
        postLog('ok', 'EARS', `Confirmed ${modelId} on ${device} (${dtype}) in ${loadTimeMs}ms`);
        return { device, dtype, loadTimeMs };
      } catch (err) {
        lastErr = err;
        await safeDispose(partial);
        const msg = err instanceof Error ? err.message : String(err);
        postLog('warn', 'EARS', `${device} (${dtype}) failed: ${msg} — trying next backend`);
      }
    }
    const finalMsg = lastErr instanceof Error ? lastErr.message : 'Failed to load Semantic Ears';
    postLog('error', 'EARS', `All backends failed: ${finalMsg}`);
    throw new Error(finalMsg);
  });
}

async function ensureEyesLoaded(
  variant: EyesModelVariant = 'clip_b16',
  backendPref: ComputeBackendPref = 'auto',
): Promise<{ device: OnnxDevice; dtype: string; loadTimeMs: number }> {
  if (
    ((clipVisionModel && clipProcessor) || clipZeroShotPipe) &&
    loadedEyesVariant === variant &&
    eyesBackendUsed === backendPref
  ) {
    return { device: eyesDevice, dtype: eyesDtype, loadTimeMs: 0 };
  }
  return enqueueLoad(async () => {
    if (
      ((clipVisionModel && clipProcessor) || clipZeroShotPipe) &&
      loadedEyesVariant === variant &&
      eyesBackendUsed === backendPref
    ) {
      return { device: eyesDevice, dtype: eyesDtype, loadTimeMs: 0 };
    }
    await disposeEyes();

    const hw = cachedHardwareReport ?? (await probeHardware(true));
    const modelId = EYES_MODEL_IDS[variant];
    const { chain, skippedReasons } = buildWorkerFallbackChain(backendPref, hw);
    for (const r of skippedReasons) postLog('info', 'EYES', r);

    const progress_callback = createProgressCallback('eyes');
    let lastErr: unknown = null;

    for (const device of chain) {
      const dtype = 'q8';
      const t0 = performance.now();
      postLog('info', 'EYES', `Loading ${modelId} on ${device} (dtype=${dtype})...`);
      let vis: Awaited<ReturnType<typeof CLIPVisionModelWithProjection.from_pretrained>> | null = null;
      let txt: Awaited<ReturnType<typeof CLIPTextModelWithProjection.from_pretrained>> | null = null;
      try {
        const opts = { device, dtype, progress_callback } as Record<string, unknown>;
        const [proc, vModel, tok, tModel] = await Promise.all([
          AutoProcessor.from_pretrained(modelId, { progress_callback } as Record<string, unknown>),
          CLIPVisionModelWithProjection.from_pretrained(modelId, opts),
          AutoTokenizer.from_pretrained(modelId, { progress_callback } as Record<string, unknown>),
          CLIPTextModelWithProjection.from_pretrained(modelId, opts),
        ]);
        vis = vModel;
        txt = tModel;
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
        postLog('ok', 'EYES', `Confirmed dual CLIP ${modelId} on ${device} (${dtype}) in ${loadTimeMs}ms`);
        return { device, dtype, loadTimeMs };
      } catch (err) {
        lastErr = err;
        await Promise.all([safeDispose(vis), safeDispose(txt)]);
        const msg = err instanceof Error ? err.message : String(err);
        postLog('warn', 'EYES', `Dual CLIP on ${device} failed (${msg}), trying zero-shot pipeline...`);
        let zsPartial: unknown = null;
        try {
          zsPartial = await pipeline('zero-shot-image-classification', modelId, {
            device,
            dtype,
            progress_callback,
          } as Record<string, unknown>);
          clipZeroShotPipe = zsPartial as GenericPipeline;
          clipMode = 'zero_shot';
          loadedEyesVariant = variant;
          eyesDevice = device;
          eyesDtype = dtype;
          eyesBackendUsed = backendPref;
          const loadTimeMs = Math.max(1, Math.round(performance.now() - t0));
          postLog('ok', 'EYES', `Confirmed zero-shot CLIP ${modelId} on ${device} (${dtype}) in ${loadTimeMs}ms`);
          return { device, dtype, loadTimeMs };
        } catch (err2) {
          lastErr = err2;
          await safeDispose(zsPartial);
          const msg2 = err2 instanceof Error ? err2.message : String(err2);
          postLog('warn', 'EYES', `${device} (${dtype}) failed: ${msg2} — trying next backend`);
        }
      }
    }
    const finalMsg = lastErr instanceof Error ? lastErr.message : 'Failed to load CLIP Visual Eyes';
    postLog('error', 'EYES', `All backends failed: ${finalMsg}`);
    throw new Error(finalMsg);
  });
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

async function ensureLlmLoaded(
  modelKey: Exclude<LocalLlmModelId, 'none'>,
  backendPref: ComputeBackendPref = 'auto',
): Promise<{ device: OnnxDevice; dtype: string; loadTimeMs: number }> {
  if (llmPipe && loadedLlmModel === modelKey && llmBackendUsed === backendPref) {
    return { device: llmDevice, dtype: llmDtype, loadTimeMs: 0 };
  }
  return enqueueLoad(async () => {
    if (llmPipe && loadedLlmModel === modelKey && llmBackendUsed === backendPref) {
      return { device: llmDevice, dtype: llmDtype, loadTimeMs: 0 };
    }
    await disposeLlm();

    const hw = cachedHardwareReport ?? (await probeHardware(true));
    const cfg = LOCAL_LLM_MODEL_CONFIGS[modelKey];
    const { chain, skippedReasons } = buildWorkerFallbackChain(backendPref, hw);
    for (const r of skippedReasons) postLog('info', 'LLM', r);

    const progress_callback = createProgressCallback('llm');
    let lastErr: unknown = null;

    for (const device of chain) {
      const preferF16 =
        device === 'webgpu'
          ? hw.webgpu.shaderF16 && cfg.gpuDtype !== cfg.wasmDtype
          : device === 'webnn-npu' || device === 'webnn-gpu'
            ? cfg.gpuDtype !== cfg.wasmDtype
            : false;
      const dtypes = preferF16 ? [cfg.gpuDtype, cfg.wasmDtype] : [cfg.wasmDtype];

      for (const dtype of dtypes) {
        const t0 = performance.now();
        postLog('info', 'LLM', `Loading ${cfg.modelId} on ${device} (dtype=${dtype})...`);
        let partial: unknown = null;
        try {
          partial = await pipeline('text-generation', cfg.modelId, {
            device,
            dtype,
            progress_callback,
          } as Record<string, unknown>);
          llmPipe = partial as GenericPipeline;
          loadedLlmModel = modelKey;
          llmDevice = device;
          llmDtype = dtype;
          llmBackendUsed = backendPref;
          const loadTimeMs = Math.max(1, Math.round(performance.now() - t0));
          postLog('ok', 'LLM', `Confirmed ${cfg.modelId} on ${device} (${dtype}) in ${loadTimeMs}ms`);
          return { device, dtype, loadTimeMs };
        } catch (err) {
          lastErr = err;
          await safeDispose(partial);
          const msg = err instanceof Error ? err.message : String(err);
          postLog('warn', 'LLM', `${device} (${dtype}) failed: ${msg} — trying next`);
        }
      }
    }
    const finalMsg = lastErr instanceof Error ? lastErr.message : 'Failed to load Offline Voice LLM';
    postLog('error', 'LLM', `All backends failed: ${finalMsg}`);
    throw new Error(finalMsg);
  });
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
      postLog('info', 'CACHE', 'Cleared cached ONNX models from browser Cache API.');
    } catch {
      // ignore Cache API restrictions
    }
  }
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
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

    if (req.type === 'load_ears') {
      const variant = req.earsVariant ?? 'bge_base';
      const loaded = await ensureEarsLoaded(variant, req.computeBackend ?? 'auto');
      self.postMessage({
        id: req.id,
        ok: true,
        device: loaded.device,
        dtype: loaded.dtype,
        loadTimeMs: loaded.loadTimeMs,
        latencyMs: loaded.loadTimeMs,
        earsVariant: variant,
      });
      return;
    }

    if (req.type === 'load_eyes') {
      const variant = req.eyesVariant ?? 'clip_b16';
      const loaded = await ensureEyesLoaded(variant, req.computeBackend ?? 'auto');
      self.postMessage({
        id: req.id,
        ok: true,
        device: loaded.device,
        dtype: loaded.dtype,
        loadTimeMs: loaded.loadTimeMs,
        latencyMs: loaded.loadTimeMs,
        eyesVariant: variant,
      });
      return;
    }

    if (req.type === 'embed_text') {
      const t0 = performance.now();
      const variant = req.earsVariant ?? loadedEarsVariant ?? 'bge_base';
      const loaded = await ensureEarsLoaded(variant, req.computeBackend ?? earsBackendUsed);
      const out = await earsPipe!(req.text ?? '', {
        pooling: variant === 'minilm' ? 'mean' : 'cls',
        normalize: true,
      });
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
      const loaded = await ensureEyesLoaded(variant, req.computeBackend ?? eyesBackendUsed);
      const w = req.width ?? 224;
      const h = req.height ?? 224;
      const rgba = req.rgba ?? new Uint8ClampedArray(w * h * 4);
      const rawImg = new RawImage(rgba, w, h, 4);
      let fixed: Float32Array;
      let nativeDim = 512;

      if (clipMode === 'dual' && clipProcessor && clipVisionModel) {
        const inputs = await clipProcessor(rawImg);
        const out = await clipVisionModel(inputs);
        const flat = extractFlatVector(out);
        nativeDim = flat.length || 512;
        fixed = new Float32Array(adaptToFixedDim(flat, WORKER_EYES_TARGET_DIM, true));
      } else {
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
        fixed = new Float32Array(l2Normalize(rawVec));
      }

      const ms = Math.max(1, Math.round(performance.now() - t0));
      self.postMessage(
        {
          id: req.id,
          ok: true,
          device: loaded.device,
          dtype: loaded.dtype,
          latencyMs: ms,
          vector: fixed,
          nativeDim,
        },
        [fixed.buffer],
      );
      return;
    }

    if (req.type === 'score_clip_sketch') {
      const t0 = performance.now();
      const variant = req.eyesVariant ?? loadedEyesVariant ?? 'clip_b16';
      const loaded = await ensureEyesLoaded(variant, req.computeBackend ?? eyesBackendUsed);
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

      const ms = Math.max(1, Math.round(performance.now() - t0));
      if (mode === 'world_scene' && scores.length > 0) {
        postLog(
          'info',
          'EYES',
          `POV glance (${loaded.device}/${loaded.dtype}): top "${scores[0].label}" (${Math.round(scores[0].score * 100)}%) in ${ms}ms`,
        );
      }
      self.postMessage(
        {
          id: req.id,
          ok: true,
          device: loaded.device,
          dtype: loaded.dtype,
          latencyMs: ms,
          vector: imageVec,
          scores,
        },
        [imageVec.buffer],
      );
      return;
    }

    if (req.type === 'load_llm') {
      if (!req.llmModel) throw new Error('Missing llmModel');
      const loaded = await ensureLlmLoaded(req.llmModel, req.computeBackend ?? 'auto');
      self.postMessage({
        id: req.id,
        ok: true,
        device: loaded.device,
        dtype: loaded.dtype,
        loadTimeMs: loaded.loadTimeMs,
        latencyMs: loaded.loadTimeMs,
        llmModel: req.llmModel,
      });
      return;
    }

    if (req.type === 'generate_llm') {
      if (!req.llmModel) throw new Error('Missing llmModel');
      const t0 = performance.now();
      const loaded = await ensureLlmLoaded(req.llmModel, req.computeBackend ?? llmBackendUsed);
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

      const out = (await llmPipe!(inputPayload, {
        max_new_tokens: req.maxNewTokens ?? 56,
        temperature: 0.7,
        do_sample: true,
        return_full_text: false,
      })) as Array<{ generated_text?: unknown }>;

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
      postLog('info', 'EARS', 'Disposed Semantic Ears session.');
      self.postMessage({ id: req.id, ok: true });
      return;
    }

    if (req.type === 'dispose_eyes') {
      await disposeEyes();
      postLog('info', 'EYES', 'Disposed Visual Eyes session.');
      self.postMessage({ id: req.id, ok: true });
      return;
    }

    if (req.type === 'unload_llm') {
      await disposeLlm();
      postLog('info', 'LLM', 'Unloaded Offline Voice LLM session.');
      self.postMessage({ id: req.id, ok: true });
      return;
    }

    if (req.type === 'clear_cache') {
      await clearTransformersCache();
      self.postMessage({ id: req.id, ok: true });
      return;
    }

    self.postMessage({ id: req.id, ok: false, error: 'Unknown worker request' });
  } catch (err) {
    self.postMessage({
      id: req.id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
