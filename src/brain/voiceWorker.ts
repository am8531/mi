/// <reference lib="webworker" />

import { env, ModelRegistry, pipeline } from '@huggingface/transformers';
import { StructuredOutputProcessor } from '@huggingface/transformers-structured-output';
import { COGNITIVE_JSON_SCHEMA } from './cognitiveJsonSchema';
import {
  deleteOtherQuantizationsFromCache,
  getDefaultQuantizationForModel,
  getValidQuantizationsForModel,
  inspectTransformersCache,
  isModelDtypeCached,
  isQuantizationDtype,
  isWebGpuRuntimeError,
  planBackendsForSingleQuantization,
  QUANTIZATION_META,
  TRANSFORMERS_CACHE_NAME,
  type QuantizationDtype,
} from './onnxCacheInspector';
import {
  cleanOfflineLlmSpeech,
  estimateTokenCount,
  extractLocalLlmReplyText,
  type VoiceChatMessage,
} from './voicePromptAndParser';
import {
  configureLocalOrtWasm,
  fetchWithStallGuard,
  formatSessionInitStage,
  formatWarmupCompleteStage,
  formatWeightsReadyStage,
  HEADER_REDIRECT_TIMEOUT_MS,
  STREAM_CHUNK_STALL_TIMEOUT_MS,
} from './ortLoadGuard';
import {
  isMissingExternalDataError,
  MultiFileDownloadTracker,
} from './multiFileDownloadTracker';
import {
  PROGRESS_THROTTLE_MS,
  shouldEmitThrottledProgress,
} from './unifiedSensesUtils';

// Dedicated, isolated Offline Voice LLM Web Worker.
// Keeps heavy LLM weights, KV caches, and WebAssembly heaps 100% isolated from Ears (BGE) & Eyes (CLIP)
// so cancelling, unloading, or OOMing an LLM never crashes Mi's senses!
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

const WORKER_UA =
  typeof globalThis.navigator !== 'undefined' ? (globalThis.navigator.userAgent ?? '') : '';
const IS_MOBILE_WEBVIEW = /android|iphone|ipad|mobile/i.test(WORKER_UA);

export const VOICE_LLM_MODEL_CONFIGS = {
  lfm25_350m: {
    modelId: 'onnx-community/LFM2.5-350M-ONNX',
    disableThinking: false,
    isTiny: true,
  },
  smollm2_135m: {
    modelId: 'HuggingFaceTB/SmolLM2-135M-Instruct',
    disableThinking: false,
    isTiny: true,
  },
  smollm2: {
    modelId: 'HuggingFaceTB/SmolLM2-360M-Instruct',
    disableThinking: false,
    isTiny: true,
  },
  qwen25: {
    modelId: 'onnx-community/Qwen2.5-0.5B-Instruct',
    disableThinking: false,
    isTiny: true,
  },
  qwen3: {
    modelId: 'onnx-community/Qwen3-0.6B-ONNX',
    disableThinking: true,
    isTiny: true,
  },
  gemma3: {
    modelId: 'onnx-community/gemma-3-1b-it-ONNX-GQA',
    disableThinking: false,
    isTiny: false,
  },
} as const;

type VoiceLlmKey = keyof typeof VOICE_LLM_MODEL_CONFIGS;
type OnnxDevice = 'webgpu' | 'webnn-npu' | 'webnn-gpu' | 'wasm';
type ComputeBackendPref =
  | 'auto'
  | 'experimental_webnn'
  | 'webgpu'
  | 'webnn_npu'
  | 'webnn_gpu'
  | 'wasm';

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

interface VoiceWorkerRequest {
  id: number;
  type:
    | 'probe_hardware'
    | 'probe_available_dtypes'
    | 'load_llm'
    | 'generate_llm'
    | 'unload_llm'
    | 'cancel_load';
  modelId?: string;
  dtype?: QuantizationDtype;
  replaceOlderQuantization?: boolean;
  computeBackend?: ComputeBackendPref;
  llmModel?: VoiceLlmKey;
  messages?: VoiceChatMessage[];
  systemPrompt?: string;
  userPrompt?: string;
  maxNewTokens?: number;
  mode?: 'inspect' | 'chat';
  structuredCognitive?: boolean;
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

class SuggestedSwitchError extends Error {
  public readonly suggestedSwitchDtype: QuantizationDtype | null;
  constructor(message: string, suggestedSwitchDtype: QuantizationDtype | null) {
    super(message);
    this.name = 'SuggestedSwitchError';
    this.suggestedSwitchDtype = suggestedSwitchDtype;
  }
}

let cachedHardwareReport: HardwareProbeReport | null = null;
const forcedWasmModels = new Set<string>();

let llmPipe: GenericPipeline | null = null;
let loadedLlmModel: VoiceLlmKey | null = null;
let llmDevice: OnnxDevice = 'wasm';
let llmDtype: QuantizationDtype = 'q4';
let llmBackendUsed: ComputeBackendPref = 'auto';

let activeAbortController: AbortController | null = null;
let activeModelId: string | null = null;

const nativeFetch = globalThis.fetch.bind(globalThis);
env.fetch = (input: string | URL, init?: RequestInit) => {
  return fetchWithStallGuard(nativeFetch, input, init, {
    userSignal: activeAbortController?.signal ?? null,
    headerTimeoutMs: HEADER_REDIRECT_TIMEOUT_MS,
    stallTimeoutMs: STREAM_CHUNK_STALL_TIMEOUT_MS,
    origin: typeof self !== 'undefined' ? self.location?.origin : undefined,
    onFetchError: ({ fileName, status, error }) => {
      const statusPart = status !== null ? `HTTP ${status}` : 'Network error';
      postLog('error', 'LLM', `[VOICE ERR] Failed ${fileName}: ${statusPart} / ${error}`);
    },
  });
};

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
  category: 'HW' | 'LLM' | 'CACHE',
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

const lastVoiceProgressEmit = new Map<string, number>();

function postProgress(payload: {
  phase: 'loading_cache' | 'downloading' | 'compiling';
  progress: number;
  loadedBytes?: number;
  totalBytes?: number;
  file?: string;
  statusText?: string;
  rawStatus?: string;
  force?: boolean;
}) {
  const { rawStatus, force, ...rest } = payload;
  if (
    !shouldEmitThrottledProgress({
      key: 'llm',
      nowMs: Date.now(),
      lastEmitByKey: lastVoiceProgressEmit,
      force,
      phase: payload.phase,
      progress: payload.progress,
      status: rawStatus,
      minIntervalMs: PROGRESS_THROTTLE_MS,
    })
  ) {
    return;
  }
  self.postMessage({
    type: 'progress',
    sense: 'llm',
    ...rest,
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
    /* ignore benign disposal errors */
  }
}

async function disposeLlm(): Promise<void> {
  const old = llmPipe;
  llmPipe = null;
  loadedLlmModel = null;
  await safeDispose(old);
}

async function probeHardware(forceRefresh = false): Promise<HardwareProbeReport> {
  if (cachedHardwareReport && !forceRefresh) return cachedHardwareReport;

  const emptyGpu: WebGpuProbeInfo = {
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
  let webgpu: WebGpuProbeInfo = emptyGpu;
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
    if (typeof nav !== 'undefined' && 'gpu' in nav && nav.gpu?.requestAdapter) {
      const adapter = await nav.gpu.requestAdapter();
      if (adapter) {
        const info = adapter.info ?? {};
        const vendor = typeof info.vendor === 'string' ? info.vendor.trim() : '';
        const architecture = typeof info.architecture === 'string' ? info.architecture.trim() : '';
        const device = typeof info.device === 'string' ? info.device.trim() : '';
        const description = typeof info.description === 'string' ? info.description.trim() : '';
        const adapterName = [vendor, architecture, device, description]
          .filter(Boolean)
          .filter((s, idx, arr) => arr.indexOf(s) === idx)
          .join(' · ');
        webgpu = {
          available: true,
          vendor,
          architecture,
          device,
          description,
          adapterName: adapterName || 'WebGPU Adapter',
          isFallbackAdapter: Boolean(
            (adapter as unknown as { isFallbackAdapter?: boolean }).isFallbackAdapter,
          ),
          shaderF16: Boolean(adapter.features?.has?.('shader-f16')),
          error: null,
        };
      } else {
        webgpu = { ...emptyGpu, error: 'requestAdapter() returned null' };
      }
    } else {
      webgpu = { ...emptyGpu, error: 'navigator.gpu unavailable' };
    }
  } catch (err) {
    webgpu = { ...emptyGpu, error: err instanceof Error ? err.message : String(err) };
  }

  const isAndroid = /android/i.test(WORKER_UA);
  const webnn: WebNnProbeInfo = {
    supported: false,
    npu: { available: false, error: 'navigator.ml unavailable' },
    gpu: { available: false, error: 'navigator.ml unavailable' },
    cpu: { available: false, error: 'navigator.ml unavailable' },
    androidLiteRtNote: isAndroid,
  };
  const navMl = globalThis.navigator as Navigator & {
    ml?: {
      createContext?: (opts: { deviceType: 'npu' | 'gpu' | 'cpu' }) => Promise<{
        destroy?: () => void;
      } | null>;
    };
  };
  if (typeof navMl !== 'undefined' && 'ml' in navMl && typeof navMl.ml?.createContext === 'function') {
    webnn.supported = true;
    const testNn = async (deviceType: 'npu' | 'gpu' | 'cpu'): Promise<WebNnDeviceProbe> => {
      try {
        const ctx = await navMl.ml!.createContext!({ deviceType });
        if (!ctx) return { available: false, error: `createContext(${deviceType}) returned null` };
        try {
          ctx.destroy?.();
        } catch {
          /* ignore */
        }
        return { available: true, error: null };
      } catch (err) {
        return { available: false, error: err instanceof Error ? err.message : String(err) };
      }
    };
    const [npu, gpu, cpu] = await Promise.all([testNn('npu'), testNn('gpu'), testNn('cpu')]);
    webnn.npu = npu;
    webnn.gpu = gpu;
    webnn.cpu = cpu;
  }

  cachedHardwareReport = {
    probedAt: Date.now(),
    webgpu,
    webnn,
    userAgent: WORKER_UA,
  };
  return cachedHardwareReport;
}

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
  initialPhase: 'loading_cache' | 'downloading',
  fromCache: boolean,
  onEnterCompiling: () => void,
) {
  let tracker = new MultiFileDownloadTracker({
    isLlm: true,
    fromCache,
    logPrefix: '[VOICE DL]',
  });
  let phase: 'loading_cache' | 'downloading' | 'compiling' = initialPhase;
  let enteredCompiling = false;

  const enterCompiling = () => {
    if (enteredCompiling) return;
    enteredCompiling = true;
    phase = 'compiling';
    onEnterCompiling();
    postProgress({
      phase: 'compiling',
      progress: 100,
      statusText: 'Compiling / Initializing...',
      rawStatus: 'done',
      force: true,
    });
  };

  const resetForRetry = () => {
    tracker = new MultiFileDownloadTracker({
      isLlm: true,
      fromCache: false,
      logPrefix: '[VOICE DL]',
    });
    enteredCompiling = false;
    phase = 'downloading';
    postProgress({
      phase: 'downloading',
      progress: 4,
      loadedBytes: 0,
      totalBytes: 0,
      file: '',
      statusText: 'Retrying with external weights...',
      force: true,
    });
  };

  const callback = (info: {
    status?: string;
    file?: string;
    progress?: number;
    loaded?: number;
    total?: number;
  }) => {
    const res = tracker.onProgress(info);
    for (const notice of res.logs) {
      postLog('info', 'LLM', notice.message);
    }

    if (enteredCompiling) return;

    if (res.readyToCompile) {
      enterCompiling();
      return;
    }

    postProgress({
      phase,
      progress: Math.max(phase === 'loading_cache' ? 12 : 4, Math.round(res.percent)),
      loadedBytes: res.displayLoadedBytes,
      totalBytes: res.displayTotalBytes,
      file: res.activeFile,
      rawStatus: info.status,
      statusText:
        phase === 'loading_cache'
          ? 'Loading from local cache...'
          : res.displayLine || res.activeFile || 'Downloading...',
    });
  };

  return {
    callback,
    enterCompiling,
    resetForRetry,
    shouldRetryWithExternalDataFormat: () => tracker.shouldRetryWithExternalDataFormat(),
  };
}

async function ensureLlmLoaded(
  modelKey: VoiceLlmKey,
  backendPref: ComputeBackendPref = 'auto',
  requestedDtype?: QuantizationDtype,
  replaceOlderQuantization = true,
  forceWasm = false,
): Promise<{ device: OnnxDevice; dtype: QuantizationDtype; loadTimeMs: number; fromCache: boolean }> {
  const hw = cachedHardwareReport ?? (await probeHardware(true));
  const cfg = VOICE_LLM_MODEL_CONFIGS[modelKey];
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

  const cacheReport = await inspectTransformersCache();
  const fromCache = isModelDtypeCached(cacheReport, cfg.modelId, dtype);
  const ctrl = new AbortController();
  activeAbortController = ctrl;
  activeModelId = cfg.modelId;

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
        postLog('info', 'LLM', formatWeightsReadyStage(fromCache));
        postLog('info', 'LLM', formatSessionInitStage(device, dtype));
      };
      const prog = createProgressCallback(initialPhase, fromCache, () => {
        logInitStagesOnce();
      });

      postProgress({
        phase: initialPhase,
        progress: fromCache ? 18 : 4,
        statusText: fromCache
          ? 'Loading from local cache...'
          : 'Downloading from Hugging Face...',
        force: true,
      });
      postLog(
        'info',
        'LLM',
        `${fromCache ? 'Loading from local cache' : 'Downloading'} ${cfg.modelId} in isolated Voice Worker on ${device} (dtype=${dtype}${IS_MOBILE_WEBVIEW ? ', 1-thread mobile WASM' : ''})...`,
      );
      if (fromCache) {
        logInitStagesOnce();
      }

      let partial: GenericPipeline | null = null;
      try {
        const initAndWarmup = async () => {
          const loadPipeline = async (forceExternalData: boolean): Promise<GenericPipeline> => {
            const opts: Record<string, unknown> = {
              device,
              dtype,
              progress_callback: prog.callback,
            };
            if (forceExternalData) {
              opts.use_external_data_format = true;
            }
            return (await pipeline(
              'text-generation',
              cfg.modelId,
              opts,
            )) as unknown as GenericPipeline;
          };

          let pipe: GenericPipeline | null = null;
          try {
            pipe = await loadPipeline(false);
          } catch (firstErr) {
            if (isAbortError(firstErr) || !isMissingExternalDataError(firstErr)) {
              throw firstErr;
            }
            postLog(
              'warn',
              'LLM',
              '[VOICE] External data missing — retrying with use_external_data_format: true',
            );
            prog.resetForRetry();
            pipe = await loadPipeline(true);
          }

          if (prog.shouldRetryWithExternalDataFormat()) {
            await safeDispose(pipe);
            pipe = null;
            postLog(
              'warn',
              'LLM',
              '[VOICE] External data missing — retrying with use_external_data_format: true',
            );
            prog.resetForRetry();
            pipe = await loadPipeline(true);
          }

          prog.enterCompiling();
          logInitStagesOnce();
          const tWarm0 = performance.now();
          await pipe('hi', {
            max_new_tokens: 1,
            do_sample: false,
            return_full_text: false,
          });
          const warmupMs = Math.max(1, Math.round(performance.now() - tWarm0));
          postLog('info', 'LLM', formatWarmupCompleteStage(warmupMs));
          if (pipe.tokenizer) {
            try {
              StructuredOutputProcessor.warmup(pipe.tokenizer);
            } catch {
              /* optional structured-output vocab cache warmup */
            }
          }
          return pipe;
        };

        partial = await raceWithUserAbort(
          ctrl,
          device === 'webgpu' ? enqueueGpuOp(initAndWarmup) : initAndWarmup(),
        );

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

        if (replaceOlderQuantization) {
          const del = await deleteOtherQuantizationsFromCache(cfg.modelId, dtype);
          if (del.deletedCount > 0) {
            postLog(
              'info',
              'CACHE',
              `Replaced older quantizations for ${cfg.modelId} (${(del.freedBytes / (1024 * 1024)).toFixed(1)} MB freed).`,
            );
          }
        }
        return { device, dtype, loadTimeMs, fromCache };
      } catch (err) {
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
    if (activeAbortController === ctrl) activeAbortController = null;
    if (activeModelId === cfg.modelId) activeModelId = null;
  }
}

self.onmessage = async (event: MessageEvent<VoiceWorkerRequest>) => {
  const req = event.data;
  try {
    if (req.type === 'cancel_load') {
      if (activeAbortController) {
        activeAbortController.abort();
        postLog('warn', 'LLM', 'Cancelled in-flight Voice LLM load.');
      }
      self.postMessage({ id: req.id, ok: true });
      return;
    }

    if (req.type === 'probe_hardware') {
      const report = await probeHardware(true);
      self.postMessage({ id: req.id, ok: true, hardware: report });
      return;
    }

    if (req.type === 'probe_available_dtypes') {
      const modelId = req.modelId ?? '';
      let probed: string[] | undefined;
      try {
        if (modelId && typeof ModelRegistry?.get_available_dtypes === 'function') {
          const list = await ModelRegistry.get_available_dtypes(modelId);
          if (Array.isArray(list) && list.length > 0) {
            probed = list.map((d) => String(d));
          }
        }
      } catch {
        /* offline fallback to curated list */
      }
      const dtypes = getValidQuantizationsForModel('llm', modelId, probed);
      self.postMessage({ id: req.id, ok: true, modelId, dtypes });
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
      const cfg = VOICE_LLM_MODEL_CONFIGS[req.llmModel];

      const messages: VoiceChatMessage[] =
        Array.isArray(req.messages) && req.messages.length > 0
          ? req.messages
          : [
              {
                role: 'system',
                content:
                  req.systemPrompt ??
                  'You are a cute, shy girl replying in 1 short sentence (max 14 words). State ONLY the Fact below. Do not invent anything else. Never introduce yourself.',
              },
              { role: 'user', content: req.userPrompt ?? '' },
            ];

      let templatedPromptPrefix: string | undefined;
      let structuredUsed = false;
      const runGen = async () => {
        let inputPayload: unknown = messages;
        if (llmPipe?.tokenizer?.apply_chat_template) {
          try {
            const templateOpts: Record<string, unknown> = {
              tokenize: false,
              add_generation_prompt: true,
            };
            if (cfg.disableThinking) {
              templateOpts.enable_thinking = false;
            }
            const templated = llmPipe.tokenizer.apply_chat_template(messages, templateOpts);
            if (typeof templated === 'string' && templated.length > 0) {
              inputPayload = templated;
              templatedPromptPrefix = templated;
            }
          } catch {
            // Fallback to passing chat messages array directly to pipeline
            inputPayload = messages;
            templatedPromptPrefix = undefined;
          }
        }
        const genMode: 'inspect' | 'chat' = req.mode ?? 'inspect';

        if (req.structuredCognitive) {
          let processor: StructuredOutputProcessor | null = null;
          if (llmPipe?.tokenizer) {
            try {
              processor = new StructuredOutputProcessor(llmPipe.tokenizer, {
                type: 'json_schema',
                json_schema: COGNITIVE_JSON_SCHEMA,
              });
            } catch (procErr) {
              postLog(
                'warn',
                'LLM',
                `StructuredOutputProcessor unavailable for ${cfg.modelId}: ${procErr instanceof Error ? procErr.message : String(procErr)}`,
              );
              processor = null;
            }
          }
          const structuredOpts: Record<string, unknown> = {
            max_new_tokens: req.maxNewTokens ?? 112,
            do_sample: false,
            repetition_penalty: 1.05,
            return_full_text: false,
          };
          if (processor) {
            structuredOpts.logits_processor = processor;
            structuredUsed = true;
            try {
              return await llmPipe!(inputPayload, structuredOpts);
            } catch (structRunErr) {
              structuredUsed = false;
              postLog(
                'warn',
                'LLM',
                `Structured JSON decoding fallback (${structRunErr instanceof Error ? structRunErr.message : String(structRunErr)})`,
              );
              delete structuredOpts.logits_processor;
            }
          }
          return await llmPipe!(inputPayload, structuredOpts);
        }

        // Deterministic decoding for factual inspection queries (zero topic drift);
        // ultra-low-temperature sampling for normal chat so replies feel warm yet grounded.
        const genOpts: Record<string, unknown> =
          genMode === 'chat'
            ? {
                max_new_tokens: req.maxNewTokens ?? 32,
                do_sample: true,
                temperature: 0.1,
                top_k: 50,
                repetition_penalty: 1.05,
                return_full_text: false,
              }
            : {
                max_new_tokens: req.maxNewTokens ?? 28,
                do_sample: false,
                repetition_penalty: 1.05,
                return_full_text: false,
              };
        return await llmPipe!(inputPayload, genOpts);
      };

      let out: unknown;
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

      const rawReply = extractLocalLlmReplyText(out, templatedPromptPrefix);
      const cleanText = req.structuredCognitive ? rawReply : cleanOfflineLlmSpeech(rawReply);
      const ms = Math.max(1, Math.round(performance.now() - t0));
      const tokenCount = Math.max(1, estimateTokenCount(cleanText || rawReply));
      const tokensPerSec = Number(((tokenCount / ms) * 1000).toFixed(1));
      postLog(
        cleanText ? 'info' : 'warn',
        'LLM',
        cleanText
          ? `Generated ${tokenCount} tok on ${loaded.device}/${loaded.dtype}${structuredUsed ? ' [JSON schema]' : ''} (${tokensPerSec} tok/s, ${ms}ms)`
          : `Empty/filtered output after ${ms}ms — falling back to Built-In Fast Neural Voice`,
      );
      self.postMessage({
        id: req.id,
        ok: true,
        device: loaded.device,
        dtype: loaded.dtype,
        latencyMs: ms,
        tokenCount,
        tokensPerSec,
        structuredUsed,
        rawText: rawReply,
        text: cleanText,
      });
      return;
    }

    if (req.type === 'unload_llm') {
      await disposeLlm();
      postLog('info', 'LLM', 'Unloaded Offline Voice LLM from isolated worker RAM/GPU (disk cache preserved).');
      self.postMessage({ id: req.id, ok: true });
      return;
    }

    self.postMessage({ id: req.id, ok: false, error: 'Unknown voice worker request' });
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
