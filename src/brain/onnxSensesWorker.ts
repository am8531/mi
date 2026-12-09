/// <reference lib="webworker" />

import { env, pipeline, RawImage } from '@huggingface/transformers';

// Always download once from Hugging Face and cache persistently in browser Cache API
env.allowLocalModels = false;
env.useBrowserCache = true;

const EARS_MODEL_ID = 'Xenova/all-MiniLM-L6-v2';
const EYES_MODEL_ID = 'onnx-community/mobilenetv4_conv_small.e2400_r224_in1k';

export type OnnxDevice = 'webgpu' | 'wasm';

interface WorkerRequest {
  id: number;
  type:
    | 'load_ears'
    | 'load_eyes'
    | 'embed_text'
    | 'embed_image'
    | 'clear_cache';
  text?: string;
  rgba?: Uint8ClampedArray;
  width?: number;
  height?: number;
}

type FeaturePipeline = (input: unknown, options?: Record<string, unknown>) => Promise<unknown>;

let earsPipe: FeaturePipeline | null = null;
let eyesPipe: FeaturePipeline | null = null;
let eyesTaskMode: 'feature' | 'classification' = 'feature';
let earsDevice: OnnxDevice = 'wasm';
let eyesDevice: OnnxDevice = 'wasm';

async function detectWebGPU(): Promise<boolean> {
  try {
    const nav = globalThis.navigator as Navigator & {
      gpu?: { requestAdapter?: () => Promise<unknown> };
    };
    if (!nav?.gpu?.requestAdapter) return false;
    const adapter = await nav.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

function postProgress(
  sense: 'ears' | 'eyes',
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

function createProgressCallback(sense: 'ears' | 'eyes') {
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

/**
 * Projects any visual tensor (e.g. MobileNetV4 960/1000/1280-dim pooled features)
 * into a deterministic L2-normalized 128-dim Float32Array.
 */
function projectToFixedDim(raw: ArrayLike<number>, targetDim: number): Float32Array {
  const out = new Float32Array(targetDim);
  const n = raw.length;
  if (n === 0) return out;
  if (n === targetDim) {
    for (let i = 0; i < targetDim; i++) out[i] = Number(raw[i]) || 0;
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
  let normSq = 0;
  for (let i = 0; i < targetDim; i++) normSq += out[i] * out[i];
  const inv = normSq > 1e-10 ? 1 / Math.sqrt(normSq) : 0;
  if (inv > 0) {
    for (let i = 0; i < targetDim; i++) out[i] *= inv;
  }
  return out;
}

function extractFlatVector(tensorOut: unknown): Float32Array {
  if (!tensorOut) return new Float32Array(0);
  if (tensorOut instanceof Float32Array) return tensorOut;
  const obj = tensorOut as { data?: ArrayLike<number>; dims?: number[] };
  if (obj.data && typeof obj.data.length === 'number') {
    const arr = new Float32Array(obj.data.length);
    for (let i = 0; i < obj.data.length; i++) arr[i] = Number(obj.data[i]) || 0;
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

async function ensureEarsLoaded(): Promise<OnnxDevice> {
  if (earsPipe) return earsDevice;
  const hasWebGPU = await detectWebGPU();
  const progress_callback = createProgressCallback('ears');

  const tryLoad = async (device: OnnxDevice) => {
    const pipe = await pipeline('feature-extraction', EARS_MODEL_ID, {
      device,
      dtype: 'q8',
      progress_callback,
    } as Record<string, unknown>);
    earsPipe = pipe as unknown as FeaturePipeline;
    earsDevice = device;
  };

  if (hasWebGPU) {
    try {
      await tryLoad('webgpu');
      return earsDevice;
    } catch {
      // Clean automatic fallback to WASM
    }
  }
  await tryLoad('wasm');
  return earsDevice;
}

async function ensureEyesLoaded(): Promise<OnnxDevice> {
  if (eyesPipe) return eyesDevice;
  const hasWebGPU = await detectWebGPU();
  const progress_callback = createProgressCallback('eyes');

  const tryTask = async (
    task: 'image-feature-extraction' | 'image-classification',
    device: OnnxDevice,
  ) => {
    const pipe = await pipeline(task, EYES_MODEL_ID, {
      device,
      dtype: 'q8',
      progress_callback,
    } as Record<string, unknown>);
    eyesPipe = pipe as unknown as FeaturePipeline;
    eyesTaskMode = task === 'image-feature-extraction' ? 'feature' : 'classification';
    eyesDevice = device;
  };

  const devices: OnnxDevice[] = hasWebGPU ? ['webgpu', 'wasm'] : ['wasm'];
  let lastErr: unknown = null;
  for (const device of devices) {
    try {
      await tryTask('image-feature-extraction', device);
      return eyesDevice;
    } catch (err) {
      lastErr = err;
      try {
        await tryTask('image-classification', device);
        return eyesDevice;
      } catch (err2) {
        lastErr = err2;
      }
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error('Failed to load ONNX Eyes');
}

async function clearTransformersCache(): Promise<void> {
  earsPipe = null;
  eyesPipe = null;
  if (typeof caches !== 'undefined') {
    try {
      const names = await caches.keys();
      await Promise.all(
        names
          .filter((n) => n.toLowerCase().includes('transformers'))
          .map((n) => caches.delete(n)),
      );
    } catch {
      // ignore Cache API restrictions
    }
  }
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
    if (req.type === 'load_ears') {
      const t0 = performance.now();
      const device = await ensureEarsLoaded();
      const ms = Math.round(performance.now() - t0);
      self.postMessage({ id: req.id, ok: true, device, latencyMs: ms });
      return;
    }

    if (req.type === 'load_eyes') {
      const t0 = performance.now();
      const device = await ensureEyesLoaded();
      const ms = Math.round(performance.now() - t0);
      self.postMessage({ id: req.id, ok: true, device, latencyMs: ms });
      return;
    }

    if (req.type === 'embed_text') {
      const t0 = performance.now();
      const device = await ensureEarsLoaded();
      const out = await earsPipe!(req.text ?? '', {
        pooling: 'mean',
        normalize: true,
      });
      const vec = extractFlatVector(out);
      const fixed = projectToFixedDim(vec, 384);
      const ms = Math.max(1, Math.round(performance.now() - t0));
      self.postMessage(
        { id: req.id, ok: true, device, latencyMs: ms, vector: fixed },
        [fixed.buffer],
      );
      return;
    }

    if (req.type === 'embed_image') {
      const t0 = performance.now();
      const device = await ensureEyesLoaded();
      const w = req.width ?? 224;
      const h = req.height ?? 224;
      const rgba = req.rgba ?? new Uint8ClampedArray(w * h * 4);
      const rawImg = new RawImage(rgba, w, h, 4);
      let fixed: Float32Array;
      if (eyesTaskMode === 'feature') {
        const out = await eyesPipe!(rawImg);
        const vec = extractFlatVector(out);
        fixed = projectToFixedDim(vec, 128);
      } else {
        const out = (await eyesPipe!(rawImg, { top_k: 64 })) as Array<{
          label: string;
          score: number;
        }>;
        const vec = new Float32Array(128);
        if (Array.isArray(out)) {
          for (const item of out) {
            let hVal = 2166136261;
            const s = String(item.label ?? '').toLowerCase();
            for (let i = 0; i < s.length; i++) {
              hVal ^= s.charCodeAt(i);
              hVal = Math.imul(hVal, 16777619);
            }
            vec[Math.abs(hVal) % 128] += Number(item.score) || 0;
          }
        }
        fixed = projectToFixedDim(vec, 128);
      }
      const ms = Math.max(1, Math.round(performance.now() - t0));
      self.postMessage(
        { id: req.id, ok: true, device, latencyMs: ms, vector: fixed },
        [fixed.buffer],
      );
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
